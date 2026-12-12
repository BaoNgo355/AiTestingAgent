"""Agent Orchestrator: Điều phối vòng lặp tự động gen -> run -> fix -> mutation -> eval -> improve và chế độ --baseline (SRS v4.0.0 §6.2, §6.3, §7 FR-06, §12.5, AC-13, AC-24)."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from aitest import __version__
from aitest.analyzer import analyze_test_code
from aitest.config import AitestConfig
from aitest.context import build_improve_prompts
from aitest.evaluator import _display_rel_path, evaluate_test_suite
from aitest.fixer import extract_failing_test_names, fix_test_file
from aitest.generator import SafeAppendError, generate_tests, safe_merge_and_append
from aitest.llm.client import AntigravityClient
from aitest.progress import NullProgressReporter, ProgressReporter
from aitest.quality_guard import check_quality_guard
from aitest.runner import run_tests
from aitest.schemas import (
    AgentIterationLog,
    ErrorCategory,
    EvalReport,
    LLMAssessment,
    Meta,
    RunResult,
    build_eval_report,
)
from aitest.utils import (
    atomic_write_text,
    backup_file,
    compute_config_hash,
    discover_project_root,
    generate_run_id,
    resolve_test_file_path,
    restore_backup,
    sanitize_code_block,
    utc_now_iso,
    validate_single_python_file,
)


class AgentRunResult(BaseModel):
    """Kết quả tổng hợp của một phiên chạy `aitest agent` (hoặc `aitest agent --baseline`)."""

    run_id: str
    target_file: str
    test_file: str
    baseline_mode: bool = False
    stop_reason: str
    iterations_completed: int = 0
    total_llm_calls: int = 0
    total_tokens: int = 0
    runtime_sec: float = 0.0
    quality_guard_rejections: int = 0
    history_file: str | None = None
    history: list[AgentIterationLog] = Field(default_factory=list)
    final_report: EvalReport


def _filter_failing_new_tests(
    raw_new_code: str,
    failing_final_names: set[str],
    renamed_tests: list[tuple[str, str]],
) -> str | None:
    """Lọc bỏ các hàm test mới bị fail khỏi đoạn code improve để giữ lại phần hàm test pass."""
    cleaned = sanitize_code_block(raw_new_code)
    try:
        tree = ast.parse(cleaned)
    except SyntaxError:
        return None

    final_to_orig = {new_n: old_n for old_n, new_n in renamed_tests}
    drop_orig_names = {final_to_orig.get(fn, fn) for fn in failing_final_names}

    kept_body: list[ast.stmt] = []
    remaining_tests = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            if node.name in drop_orig_names or node.name in failing_final_names:
                continue
            remaining_tests += 1
            kept_body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            kept_cls_body: list[ast.stmt] = []
            cls_tests = 0
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    qname = f"{node.name}.{item.name}"
                    if qname in drop_orig_names or qname in failing_final_names:
                        continue
                    cls_tests += 1
                    remaining_tests += 1
                    kept_cls_body.append(item)
                else:
                    kept_cls_body.append(item)
            if cls_tests > 0:
                node.body = kept_cls_body
                kept_body.append(node)
        else:
            kept_body.append(node)

    if remaining_tests == 0:
        return None

    tree.body = kept_body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _snapshot_metrics(run_res: RunResult | None, eval_rep: EvalReport | None = None) -> dict[str, Any]:
    if run_res is None:
        return {}
    mut_pct = (
        run_res.mutation.mutation_score_pct
        if (run_res.mutation and run_res.mutation.mutation_available)
        else None
    )
    snap: dict[str, Any] = {
        "all_tests_passed": run_res.all_tests_passed,
        "tests_passed": run_res.tests_passed,
        "tests_failed": run_res.tests_failed,
        "test_count": run_res.test_count,
        "line_coverage_pct": run_res.line_coverage_pct,
        "mutation_score_pct": mut_pct,
    }
    if eval_rep is not None:
        snap["weighted_score"] = eval_rep.weighted_score
        snap["passed_eval"] = eval_rep.passed_eval
    return snap


def run_agent_loop(
    target_file: Path | str,
    config: AitestConfig,
    *,
    test_file: Path | str | None = None,
    max_iters: int | None = None,
    threshold_pass: float | None = None,
    max_llm_calls: int | None = None,
    max_total_tokens: int | None = None,
    max_runtime_sec: int | None = None,
    baseline: bool = False,
    llm_client: AntigravityClient | None = None,
    run_id: str | None = None,
    project_root: Path | str | None = None,
    reporter: ProgressReporter | None = None,
) -> AgentRunResult:
    """Thực thi vòng lặp Agent tự động theo đúng quy trình FR-06 & thứ tự ưu tiên điều kiện dừng §6.3.

    Thứ tự ưu tiên điều kiện dừng (§6.3, AC-13):
    1. Lỗi không thể sửa bằng test (`ENVIRONMENT_ERROR`, `SOURCE_ERROR`, `TIMEOUT`, `UNKNOWN_ERROR`, `COLLECTION_ERROR`).
    2. Vượt ngân sách tài nguyên (`max_llm_calls`, `max_total_tokens`, `max_runtime_sec`).
    3. Đạt điều kiện thành công (`all_tests_passed == True` và `weighted_score >= threshold_pass` và mutation score không giảm).
    4. Đạt số vòng tối đa (`max_iters`).
    5. Không còn cải thiện sau `early_stop_patience` vòng liên tiếp (early stop) hoặc đạt 100% mutation & coverage.
    """
    rep = reporter or NullProgressReporter()
    validated_target = validate_single_python_file(target_file)
    root_dir = (
        Path(project_root).resolve()
        if project_root
        else discover_project_root(validated_target)
    )
    if test_file is not None:
        resolved_test = Path(test_file)
        if not resolved_test.is_absolute() and not resolved_test.exists():
            resolved_test = root_dir / resolved_test
    else:
        resolved_test = resolve_test_file_path(
            validated_target, config.paths.tests_dir, project_root=root_dir
        )
        if not resolved_test.is_absolute():
            resolved_test = root_dir / resolved_test
    resolved_test = resolved_test.resolve()

    effective_run_id = run_id or generate_run_id()
    eff_max_iters = max_iters if max_iters is not None else config.agent.max_iters
    eff_threshold = threshold_pass if threshold_pass is not None else config.eval.threshold_pass
    eff_max_calls = max_llm_calls if max_llm_calls is not None else config.agent.max_llm_calls
    eff_max_tokens = (
        max_total_tokens if max_total_tokens is not None else config.agent.max_total_tokens
    )
    eff_max_runtime = (
        max_runtime_sec if max_runtime_sec is not None else config.agent.max_runtime_sec
    )
    patience = config.agent.early_stop_patience

    # Đồng bộ toàn bộ thông số hiệu dụng vào bản sao config cho evaluator và config_hash
    work_config = config.model_copy(deep=True)
    work_config.eval.threshold_pass = eff_threshold
    work_config.agent.max_iters = eff_max_iters
    work_config.agent.max_llm_calls = eff_max_calls
    work_config.agent.max_total_tokens = eff_max_tokens
    work_config.agent.max_runtime_sec = eff_max_runtime

    start_ns = time.perf_counter_ns()
    owns_client = llm_client is None
    client = llm_client or AntigravityClient(work_config)

    history: list[AgentIterationLog] = []
    stop_reason = "max_iters_reached"
    guard_rejections = 0
    last_eval_report: EvalReport | None = None
    last_run_result: RunResult | None = None

    def _elapsed_sec() -> float:
        return (time.perf_counter_ns() - start_ns) / 1_000_000_000

    def _budget_exceeded_reason() -> str | None:
        if client.total_calls >= eff_max_calls:
            return f"budget_exceeded:max_llm_calls({client.total_calls}/{eff_max_calls})"
        if client.total_tokens >= eff_max_tokens:
            return f"budget_exceeded:max_total_tokens({client.total_tokens}/{eff_max_tokens})"
        if _elapsed_sec() >= float(eff_max_runtime):
            return f"budget_exceeded:max_runtime_sec({_elapsed_sec():.1f}s/{eff_max_runtime}s)"
        return None

    try:
        # Bước 2: Nếu chưa có file test -> gọi bước gen (FR-02) để sinh bộ test ban đầu
        if not resolved_test.is_file():
            rep.info(
                f"\n[bold cyan]━━━ Pha Khởi tạo: Sinh bộ Unit Test ban đầu cho '{validated_target.name}' ━━━[/bold cyan]"
            )
            calls_before = client.total_calls
            tokens_before = client.total_tokens
            gen_res = generate_tests(
                target_file=validated_target,
                config=work_config,
                mode="overwrite",
                test_file=resolved_test,
                llm_client=client,
                run_id=effective_run_id,
                project_root=root_dir,
                reporter=rep,
            )
            history.append(
                AgentIterationLog(
                    iteration=0,
                    action="gen",
                    metrics_before={"test_count": 0},
                    metrics_after={"test_count": len(gen_res.added_tests)},
                    llm_calls=client.total_calls - calls_before,
                    tokens_used=client.total_tokens - tokens_before,
                    accepted=True,
                    reason=f"Sinh bộ test khởi đầu ({len(gen_res.added_tests)} hàm test)",
                )
            )

        best_weighted_score: float = -1.0
        best_mutation_score: float = -1.0
        prev_mutation_score: float | None = None
        no_improve_streak: int = 0
        iterations_completed = 0
        pending_verified_run: RunResult | None = None
        pending_verified_eval: EvalReport | None = None
        eval_stale = False

        # Bước 3: Vòng lặp Agent (iteration = 1 .. eff_max_iters)
        for iteration in range(1, eff_max_iters + 1):
            iterations_completed = iteration
            rep.on_agent_iteration_start(
                iteration=iteration,
                max_iters=eff_max_iters,
                baseline=baseline,
            )

            # 3a. Tái sử dụng kết quả verify_run từ cuối pha improve vòng trước (tránh chạy lặp mutation)
            if pending_verified_run is not None:
                curr_run = pending_verified_run
                pending_verified_run = None
            else:
                curr_run = run_tests(
                    target_file=validated_target,
                    config=work_config,
                    test_file=resolved_test,
                    project_root=root_dir,
                    enable_coverage=work_config.coverage.enabled,
                    enable_mutation=work_config.mutation.enabled,
                    reporter=rep,
                )
            last_run_result = curr_run

            # 3b. Nếu all_tests_passed == False -> Phân loại lỗi & gọi Fix có kiểm soát
            if not curr_run.all_tests_passed:
                # Ưu tiên dừng (1): Lỗi không thể sửa bằng test
                if not curr_run.error_category.is_fixable_by_llm:
                    stop_reason = f"unfixable_error:{curr_run.error_category.value}"
                    rep.warn(
                        f"  [red]✗ Dừng ngay do gặp lỗi không được phép sửa bằng test:[/red] {stop_reason}"
                    )
                    history.append(
                        AgentIterationLog(
                            iteration=iteration,
                            action="fix",
                            metrics_before=_snapshot_metrics(curr_run),
                            metrics_after=_snapshot_metrics(curr_run),
                            llm_calls=0,
                            tokens_used=0,
                            accepted=False,
                            reason=f"Dừng ngay do gặp lỗi không được phép sửa bằng test: {stop_reason}",
                        )
                    )
                    break

                # Ưu tiên dừng (2): Kiểm tra ngân sách trước khi gọi fix
                b_reason = _budget_exceeded_reason()
                if b_reason:
                    stop_reason = b_reason
                    rep.warn(f"  [yellow]⚠ Dừng trước khi fix do vượt ngân sách:[/yellow] {stop_reason}")
                    history.append(
                        AgentIterationLog(
                            iteration=iteration,
                            action="fix",
                            metrics_before=_snapshot_metrics(curr_run),
                            metrics_after=_snapshot_metrics(curr_run),
                            llm_calls=0,
                            tokens_used=0,
                            accepted=False,
                            reason=f"Dừng trước khi fix do vượt ngân sách: {stop_reason}",
                        )
                    )
                    break

                calls_before = client.total_calls
                tokens_before = client.total_tokens
                metrics_before_fix = _snapshot_metrics(curr_run)

                remaining_call_budget = max(1, eff_max_calls - client.total_calls)
                fix_iters = min(work_config.fix.max_iters, remaining_call_budget)

                fix_res = fix_test_file(
                    target_file=validated_target,
                    config=work_config,
                    test_file=resolved_test,
                    max_iters=fix_iters,
                    initial_run_result=curr_run,
                    baseline_mutation_score=prev_mutation_score,
                    llm_client=client,
                    run_id=effective_run_id,
                    project_root=root_dir,
                    reporter=rep,
                )
                guard_rejections += sum(1 for r in fix_res.records if not r.accepted)
                curr_run = fix_res.final_run_result
                last_run_result = curr_run

                history.append(
                    AgentIterationLog(
                        iteration=iteration,
                        action="fix",
                        metrics_before=metrics_before_fix,
                        metrics_after=_snapshot_metrics(curr_run),
                        llm_calls=client.total_calls - calls_before,
                        tokens_used=client.total_tokens - tokens_before,
                        accepted=fix_res.fixed,
                        reason=f"Fix kết thúc với trạng thái: {fix_res.stop_reason}",
                    )
                )

                if not curr_run.all_tests_passed:
                    if not curr_run.error_category.is_fixable_by_llm:
                        stop_reason = f"unfixable_error:{curr_run.error_category.value}"
                    else:
                        stop_reason = f"fix_failed:{fix_res.stop_reason}"
                    break

            # 3c. Khi all_tests_passed == True -> Đánh giá 2 tầng (eval) hoặc tái sử dụng khi improve bị rollback
            calls_before_eval = client.total_calls
            tokens_before_eval = client.total_tokens
            if pending_verified_eval is not None:
                eval_report = pending_verified_eval
                pending_verified_eval = None
            else:
                b_reason = _budget_exceeded_reason()
                if b_reason:
                    stop_reason = b_reason
                    break
                eval_report = evaluate_test_suite(
                    target_file=validated_target,
                    config=work_config,
                    test_file=resolved_test,
                    run_result=curr_run,
                    llm_client=client,
                    run_id=effective_run_id,
                    project_root=root_dir,
                    reporter=rep,
                )
            last_eval_report = eval_report
            eval_stale = False

            curr_mut_pct = eval_report.objective_metrics.mutation_score_pct
            curr_cov_pct = eval_report.objective_metrics.line_coverage_pct
            curr_weighted = eval_report.weighted_score

            rep.on_agent_iteration_summary(
                iteration=iteration,
                max_iters=eff_max_iters,
                cov_pct=curr_cov_pct,
                mut_pct=curr_mut_pct,
                weighted_score=curr_weighted,
                threshold=eff_threshold,
                total_tokens=client.total_tokens,
                elapsed_sec=_elapsed_sec(),
            )

            # Kiểm tra mức cải thiện để tính early_stop_patience
            improved = False
            if curr_weighted > best_weighted_score + 1e-6:
                best_weighted_score = curr_weighted
                improved = True
            if curr_mut_pct is not None and curr_mut_pct > best_mutation_score + 1e-6:
                best_mutation_score = curr_mut_pct
                improved = True

            if iteration == 1 or improved:
                no_improve_streak = 0
            else:
                no_improve_streak += 1

            mutation_did_not_drop = (
                prev_mutation_score is None
                or curr_mut_pct is None
                or curr_mut_pct >= prev_mutation_score - 1e-6
            )
            if curr_mut_pct is not None:
                prev_mutation_score = max(prev_mutation_score or 0.0, curr_mut_pct)

            history.append(
                AgentIterationLog(
                    iteration=iteration,
                    action="eval",
                    metrics_before=_snapshot_metrics(curr_run),
                    metrics_after=_snapshot_metrics(curr_run, eval_report),
                    llm_calls=client.total_calls - calls_before_eval,
                    tokens_used=client.total_tokens - tokens_before_eval,
                    accepted=True,
                    reason=(
                        f"weighted_score={curr_weighted:.2f} (threshold={eff_threshold:.2f}), "
                        f"coverage={curr_cov_pct}%, mutation={curr_mut_pct}%"
                    ),
                )
            )

            # Nếu chạy chế độ --baseline (Baseline A, §6.2 & §16.2, AC-24) -> Dừng ngay sau lần eval đầu tiên
            if baseline:
                stop_reason = "baseline_completed"
                break

            # Kiểm tra điều kiện dừng theo ĐÚNG thứ tự ưu tiên ở SRS §6.3 (AC-13):
            # (1) Lỗi không sửa được (đã chặn ở 3b)
            # (2) Vượt ngân sách tài nguyên
            b_reason = _budget_exceeded_reason()
            if b_reason:
                stop_reason = b_reason
                break

            # (3) Đạt điều kiện thành công: all_tests_passed và weighted_score >= threshold_pass và mutation không giảm
            if (
                eval_report.execution.all_tests_passed
                and curr_weighted >= eff_threshold
                and mutation_did_not_drop
            ):
                stop_reason = "threshold_reached"
                break

            if curr_mut_pct == 100.0 and (curr_cov_pct is None or curr_cov_pct == 100.0):
                stop_reason = "max_objective_metrics_reached"
                break

            # (4) Đạt số vòng tối đa (max_iters)
            if iteration >= eff_max_iters:
                stop_reason = "max_iters_reached"
                break

            # (5) Không còn cải thiện (Early stop) hoặc không còn survived mutant / missing line nào để cải thiện
            survived_list = eval_report.objective_metrics.survived_mutants
            if no_improve_streak >= patience:
                stop_reason = f"early_stop_no_improvement(streak={no_improve_streak})"
                break

            if not survived_list and not curr_run.missing_lines:
                stop_reason = "early_stop_no_remaining_targets"
                break

            # Pha Improve: Bổ sung hàm test_* mới nhắm trực tiếp vào survived_mutants & missing_lines
            metrics_before_improve = _snapshot_metrics(curr_run, eval_report)
            bak_improve = backup_file(
                resolved_test,
                backup_root=root_dir / work_config.output.backup_dir,
                run_id=effective_run_id,
                subdir=f"improve_iter_{iteration}",
            )

            source_code = validated_target.read_text(encoding="utf-8-sig")
            current_test_code = resolved_test.read_text(encoding="utf-8-sig")
            existing_fixtures: list[str] = []
            existing_helpers: list[str] = []
            try:
                t_ana = analyze_test_code(current_test_code, file_path=resolved_test)
                existing_names = t_ana.test_names
                existing_fixtures = [f.source_code for f in t_ana.fixtures if f.source_code]
                existing_helpers = [h.source_code for h in t_ana.helpers if h.source_code]
            except SyntaxError:
                existing_names = []

            sys_imp, usr_imp = build_improve_prompts(
                target_file=validated_target,
                source_code=source_code,
                existing_test_names=existing_names,
                survived_mutants=survived_list,
                missing_lines=curr_run.missing_lines,
                existing_fixtures=existing_fixtures,
                existing_helpers=existing_helpers,
                project_root=root_dir,
            )

            calls_before_imp = client.total_calls
            tokens_before_imp = client.total_tokens
            with rep.step(
                f"[Improve vòng {iteration}] Đang gọi Antigravity ({work_config.effective_model_label}) viết thêm test diệt {len(survived_list)} survived mutants",
                done_message=f"[Improve vòng {iteration}] Antigravity đã sinh xong các hàm test bổ sung",
            ):
                imp_resp = client.chat(system_prompt=sys_imp, user_prompt=usr_imp)
            rep.on_llm_call_end(
                task_name=f"improve#{iteration}",
                model=imp_resp.model_actual or work_config.effective_model_label,
                prompt_tokens=imp_resp.prompt_tokens,
                completion_tokens=imp_resp.completion_tokens,
                thinking_tokens=imp_resp.thinking_tokens,
                latency_ms=imp_resp.latency_ms,
            )

            try:
                append_res = safe_merge_and_append(
                    test_file=resolved_test,
                    new_code=imp_resp.content,
                    mode="append",
                    backup_dir=root_dir / work_config.output.backup_dir,
                    log_dir=root_dir / work_config.output.log_dir,
                    run_id=effective_run_id,
                )
            except SafeAppendError as exc:
                guard_rejections += 1
                rep.warn(f"  [red]✗ Safe Append từ chối đoạn test improve:[/red] {exc}")
                if bak_improve:
                    restore_backup(bak_improve, resolved_test)
                pending_verified_run = curr_run
                pending_verified_eval = eval_report
                history.append(
                    AgentIterationLog(
                        iteration=iteration,
                        action="improve",
                        metrics_before=metrics_before_improve,
                        metrics_after=metrics_before_improve,
                        llm_calls=client.total_calls - calls_before_imp,
                        tokens_used=client.total_tokens - tokens_before_imp,
                        accepted=False,
                        reason=f"Safe Append từ chối đoạn test improve: {exc}",
                    )
                )
                continue

            if not append_res.added_tests:
                if bak_improve:
                    restore_backup(bak_improve, resolved_test)
                pending_verified_run = curr_run
                pending_verified_eval = eval_report
                history.append(
                    AgentIterationLog(
                        iteration=iteration,
                        action="improve",
                        metrics_before=metrics_before_improve,
                        metrics_after=metrics_before_improve,
                        llm_calls=client.total_calls - calls_before_imp,
                        tokens_used=client.total_tokens - tokens_before_imp,
                        accepted=False,
                        reason="Không có hàm test mới nào được thêm (toàn bộ bị trùng lặp)",
                    )
                )
                continue

            # Kiểm tra Quality Guard (chặn @pytest.mark.skip / xfail / tautology mới trong pha improve)
            post_append_code = resolved_test.read_text(encoding="utf-8-sig")
            guard_imp = check_quality_guard(
                current_test_code,
                post_append_code,
                guard_config=work_config.fix.quality_guard,
                allow_skip=work_config.fix.allow_skip,
            )
            if not guard_imp.passed:
                guard_rejections += 1
                reason_msg = "; ".join(guard_imp.reasons)
                rep.warn(f"  [red]✗ Quality Guard từ chối đoạn test improve:[/red] {reason_msg}")
                if bak_improve:
                    restore_backup(bak_improve, resolved_test)
                pending_verified_run = curr_run
                pending_verified_eval = eval_report
                history.append(
                    AgentIterationLog(
                        iteration=iteration,
                        action="improve",
                        metrics_before=metrics_before_improve,
                        metrics_after=metrics_before_improve,
                        llm_calls=client.total_calls - calls_before_imp,
                        tokens_used=client.total_tokens - tokens_before_imp,
                        accepted=False,
                        reason=f"Quality Guard từ chối đoạn test improve: {reason_msg}",
                    )
                )
                continue

            rep.info(
                f"  [green]✓[/green] Đã ghép {len(append_res.added_tests)} hàm test mới qua Safe Append, đang kiểm chứng lại..."
            )
            # Chạy thử file test sau khi append để đảm bảo không làm hỏng bộ test hoặc làm giảm mutation score
            verify_run = run_tests(
                target_file=validated_target,
                config=work_config,
                test_file=resolved_test,
                project_root=root_dir,
                enable_coverage=work_config.coverage.enabled,
                enable_mutation=work_config.mutation.enabled,
                reporter=rep,
            )
            verify_mut_pct = (
                verify_run.mutation.mutation_score_pct
                if (verify_run.mutation and verify_run.mutation.mutation_available)
                else None
            )

            mut_dropped = (
                curr_mut_pct is not None
                and verify_mut_pct is not None
                and verify_mut_pct < curr_mut_pct - 1e-6
            )

            # Selective Per-Function Acceptance: nếu thêm >= 2 hàm mới mà chỉ một phần hàm mới bị TEST_FAILURE,
            # lọc bỏ hàm bị fail và giữ lại các hàm mới đã pass thay vì rollback trắng cả vòng improve
            selective_used = False
            if (
                not verify_run.all_tests_passed
                and len(append_res.added_tests) >= 2
                and verify_run.error_category == ErrorCategory.TEST_FAILURE
            ):
                failing_names = set(
                    extract_failing_test_names(f"{verify_run.stdout}\n{verify_run.stderr}")
                )
                added_set = set(append_res.added_tests)
                if failing_names and failing_names.issubset(added_set) and len(added_set - failing_names) >= 1:
                    filtered_code = _filter_failing_new_tests(
                        imp_resp.content,
                        failing_names,
                        append_res.renamed_tests,
                    )
                    if filtered_code:
                        if bak_improve:
                            restore_backup(bak_improve, resolved_test)
                        try:
                            filtered_append = safe_merge_and_append(
                                test_file=resolved_test,
                                new_code=filtered_code,
                                mode="append",
                                backup_dir=root_dir / work_config.output.backup_dir,
                                log_dir=root_dir / work_config.output.log_dir,
                                run_id=effective_run_id,
                            )
                            if filtered_append.added_tests:
                                filtered_guard = check_quality_guard(
                                    current_test_code,
                                    resolved_test.read_text(encoding="utf-8-sig"),
                                    guard_config=work_config.fix.quality_guard,
                                    allow_skip=work_config.fix.allow_skip,
                                )
                                if filtered_guard.passed:
                                    filtered_run = run_tests(
                                        target_file=validated_target,
                                        config=work_config,
                                        test_file=resolved_test,
                                        project_root=root_dir,
                                        enable_coverage=work_config.coverage.enabled,
                                        enable_mutation=work_config.mutation.enabled,
                                        reporter=rep,
                                    )
                                    filtered_mut_pct = (
                                        filtered_run.mutation.mutation_score_pct
                                        if (filtered_run.mutation and filtered_run.mutation.mutation_available)
                                        else None
                                    )
                                    filtered_mut_dropped = (
                                        curr_mut_pct is not None
                                        and filtered_mut_pct is not None
                                        and filtered_mut_pct < curr_mut_pct - 1e-6
                                    )
                                    if filtered_run.all_tests_passed and not filtered_mut_dropped:
                                        append_res = filtered_append
                                        verify_run = filtered_run
                                        mut_dropped = False
                                        selective_used = True
                        except SafeAppendError:
                            pass

            if not verify_run.all_tests_passed or mut_dropped:
                guard_rejections += 1
                if bak_improve:
                    restore_backup(bak_improve, resolved_test)
                pending_verified_run = curr_run
                pending_verified_eval = eval_report
                rb_reason = (
                    "Bộ test bị fail sau khi append hàm test mới"
                    if not verify_run.all_tests_passed
                    else f"Mutation score bị giảm ({verify_mut_pct}% < {curr_mut_pct}%)"
                )
                rep.warn(f"  [yellow]⚠ Đã rollback pha improve:[/yellow] {rb_reason}")
                history.append(
                    AgentIterationLog(
                        iteration=iteration,
                        action="improve",
                        metrics_before=metrics_before_improve,
                        metrics_after=metrics_before_improve,
                        llm_calls=client.total_calls - calls_before_imp,
                        tokens_used=client.total_tokens - tokens_before_imp,
                        accepted=False,
                        reason=f"Đã rollback pha improve: {rb_reason}",
                    )
                )
            else:
                last_run_result = verify_run
                pending_verified_run = verify_run
                eval_stale = True
                ok_reason = (
                    f"Selective Accept: giữ lại {len(append_res.added_tests)} hàm test mới pass qua Safe Append"
                    if selective_used
                    else f"Đã bổ sung {len(append_res.added_tests)} hàm test mới qua Safe Append"
                )
                history.append(
                    AgentIterationLog(
                        iteration=iteration,
                        action="improve",
                        metrics_before=metrics_before_improve,
                        metrics_after=_snapshot_metrics(verify_run),
                        llm_calls=client.total_calls - calls_before_imp,
                        tokens_used=client.total_tokens - tokens_before_imp,
                        accepted=True,
                        reason=ok_reason,
                    )
                )

        # Nếu dừng sớm trước khi có last_eval_report hoặc pha improve mới đã chấp nhận nhưng chưa kịp eval
        if last_eval_report is None or eval_stale:
            final_run = last_run_result or run_tests(
                target_file=validated_target,
                config=work_config,
                test_file=resolved_test,
                project_root=root_dir,
                enable_mutation=False,
                reporter=rep,
            )
            if stop_reason.startswith("budget_exceeded:") or _budget_exceeded_reason() is not None:
                judge_req = work_config.eval.judge_model or work_config.effective_model_label
                meta_fb = Meta(
                    tool="aitest",
                    version=__version__,
                    generated_at=utc_now_iso(),
                    target_file=_display_rel_path(validated_target, root_dir),
                    test_file=_display_rel_path(resolved_test, root_dir),
                    provider="antigravity",
                    model_requested=work_config.effective_model_label,
                    model_actual=client.last_model_actual,
                    judge_model_requested=judge_req,
                    judge_model_actual=None,
                    vertex=work_config.llm.vertex,
                    conversation_id=client.last_conversation_id,
                    config_hash=compute_config_hash(work_config),
                    run_id=effective_run_id,
                )
                llm_fb = (
                    last_eval_report.llm_assessment
                    if last_eval_report is not None
                    else LLMAssessment(
                        correctness=0.0,
                        readability=0.0,
                        maintainability=0.0,
                        isolation=0.0,
                        robustness=0.0,
                        determinism=0.0,
                        issues=[],
                        summary=f"Bỏ qua bước chấm điểm LLM Judge do đã chạm trần ngân sách tài nguyên ({stop_reason}).",
                    )
                )
                last_eval_report = build_eval_report(
                    meta=meta_fb,
                    execution=final_run.to_execution(),
                    objective_metrics=final_run.to_objective_metrics(),
                    llm_assessment=llm_fb,
                    weights=work_config.eval.rubric.to_dict(),
                    threshold_pass=work_config.eval.threshold_pass,
                    correctness_cap_offset=work_config.eval.correctness_cap_offset,
                )
            else:
                last_eval_report = evaluate_test_suite(
                    target_file=validated_target,
                    config=work_config,
                    test_file=resolved_test,
                    run_result=final_run,
                    llm_client=client,
                    run_id=effective_run_id,
                    project_root=root_dir,
                    reporter=rep,
                )

        # Ghi lý do dừng cuối cùng vào phần tử cuối của history[] (§6.3)
        if history:
            history[-1].reason = f"{history[-1].reason} | [stop_reason={stop_reason}]"

        runtime_sec = round(_elapsed_sec(), 3)
        log_dir_path = root_dir / work_config.output.log_dir
        log_dir_path.mkdir(parents=True, exist_ok=True)
        history_file_path = log_dir_path / f"agent_history_{effective_run_id}.json"

        history_payload = {
            "run_id": effective_run_id,
            "target_file": str(target_file),
            "test_file": str(resolved_test),
            "baseline_mode": baseline,
            "stop_reason": stop_reason,
            "iterations_completed": iterations_completed,
            "total_llm_calls": client.total_calls,
            "total_tokens": client.total_tokens,
            "runtime_sec": runtime_sec,
            "quality_guard_rejections": guard_rejections,
            "history": [item.model_dump() for item in history],
        }
        atomic_write_text(
            history_file_path,
            json.dumps(history_payload, indent=2, ensure_ascii=False) + "\n",
        )

        return AgentRunResult(
            run_id=effective_run_id,
            target_file=str(target_file),
            test_file=str(resolved_test),
            baseline_mode=baseline,
            stop_reason=stop_reason,
            iterations_completed=iterations_completed,
            total_llm_calls=client.total_calls,
            total_tokens=client.total_tokens,
            runtime_sec=runtime_sec,
            quality_guard_rejections=guard_rejections,
            history_file=str(history_file_path),
            history=history,
            final_report=last_eval_report,
        )
    finally:
        if owns_client:
            client.close()
