"""Sửa test tự động có kiểm soát (Fixer) kèm Quality Guard và Rollback (SRS v4.0.0 §7 FR-04, §12.3, AC-06..AC-08)."""

from __future__ import annotations

import ast
import copy
import difflib
import io
import re
import tokenize
from pathlib import Path

from pydantic import BaseModel, Field

from aitest.analyzer import analyze_test_code
from aitest.config import AitestConfig
from aitest.context import build_fix_prompts, build_targeted_fix_prompts
from aitest.generator import _hoist_future_imports
from aitest.llm.client import AntigravityClient
from aitest.progress import NullProgressReporter, ProgressReporter
from aitest.quality_guard import check_quality_guard
from aitest.runner import run_tests
from aitest.schemas import AssertionDiffEntry, ErrorCategory, GuardResult, RunResult
from aitest.utils import (
    atomic_write_text,
    backup_file,
    discover_project_root,
    ensure_pytest_imported,
    generate_run_id,
    resolve_test_file_path,
    restore_backup,
    sanitize_code_block,
    save_raw_log,
    validate_single_python_file,
)


class FixIterationRecord(BaseModel):
    """Bản ghi chi tiết một vòng lặp sửa lỗi test."""

    iteration: int
    error_category_before: ErrorCategory
    guard_result: GuardResult | None = None
    accepted: bool = False
    all_tests_passed_after: bool = False
    mutation_score_after: float | None = None
    backup_path: str | None = None
    reason: str = ""
    diff_preview: str = ""


class FixResult(BaseModel):
    """Kết quả tổng hợp của lệnh `aitest fix` (hoặc pha `fix` trong Agent Loop)."""

    target_file: str
    test_file: str
    fixed: bool
    dry_run: bool = False
    iterations_run: int = 0
    stop_reason: str
    initial_error_category: ErrorCategory = ErrorCategory.NONE
    initial_run_result: RunResult | None = None
    final_run_result: RunResult
    last_guard_result: GuardResult | None = None
    assertion_diffs: list[AssertionDiffEntry] = Field(default_factory=list)
    diff_preview: str = ""
    records: list[FixIterationRecord] = Field(default_factory=list)


_FAILED_NODEID_RE = re.compile(r"^FAILED\s+\S+?::([^\s\[]+)", re.MULTILINE)
_FAILURE_HEADER_RE = re.compile(r"^_{3,}\s+((?:[\w.]+\.)?test_[^\s\[]+)(?:\[[^\]]*\])?\s+_{3,}$", re.MULTILINE)


def extract_failing_test_names(pytest_output: str) -> list[str]:
    """Trích xuất danh sách tên hàm `test_*` bị fail từ output của `pytest`."""
    names: list[str] = []

    def _add(raw_name: str) -> None:
        cleaned = raw_name.split("[", 1)[0].replace("::", ".").strip()
        if cleaned and cleaned not in names:
            names.append(cleaned)

    for m in _FAILED_NODEID_RE.finditer(pytest_output):
        _add(m.group(1))
    for m in _FAILURE_HEADER_RE.finditer(pytest_output):
        _add(m.group(1))
    return names


def _node_span(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
    """Trả về `(start_lineno, end_lineno)` 1-based bao gồm cả các decorator phía trên hàm."""
    dec_lines = [getattr(d, "lineno", node.lineno) for d in node.decorator_list]
    start_line = min([node.lineno, *dec_lines])
    end_line = getattr(node, "end_lineno", None) or node.lineno
    return start_line, end_line


def _extract_targeted_test_context(
    test_code: str,
    failing_names: list[str],
) -> tuple[str, str, list[str]] | None:
    """Trích xuất phần header (imports, fixtures, helpers) và mã nguồn của các hàm đang fail.

    Trả về `(header_context, failing_tests_code, matched_names)` hoặc `None` nếu không tách được an toàn.
    """
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return None

    target_set = set(failing_names)
    lines = test_code.splitlines()
    header_parts: list[str] = []
    failing_parts: list[str] = []
    matched_names: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            src = ast.unparse(node).strip()
            if src:
                header_parts.append(src)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            src = ast.unparse(node).strip()
            if src and "pytestmark" not in src:
                header_parts.append(src)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in target_set:
                s_ln, e_ln = _node_span(node)
                failing_parts.append("\n".join(lines[s_ln - 1 : e_ln]))
                matched_names.append(node.name)
            elif not node.name.startswith("test_"):
                src = ast.unparse(node).strip()
                if src:
                    header_parts.append(src)
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("Test"):
                kept_cls_body: list[ast.stmt] = []
                cls_matched: list[str] = []
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                        qname = f"{node.name}.{item.name}"
                        if qname in target_set:
                            kept_cls_body.append(item)
                            cls_matched.append(qname)
                    else:
                        kept_cls_body.append(item)
                if cls_matched:
                    cls_copy = copy.deepcopy(node)
                    cls_copy.body = kept_cls_body
                    failing_parts.append(ast.unparse(cls_copy).strip())
                    matched_names.extend(cls_matched)
            else:
                src = ast.unparse(node).strip()
                if src:
                    header_parts.append(src)

    if not failing_parts or set(matched_names) != target_set:
        return None

    return "\n\n".join(header_parts), "\n\n".join(failing_parts), matched_names


def _indent_python_block(code: str, indent: str) -> str:
    """Thụt lề một khối hàm Python mà không làm hỏng các dòng tiếp nối của chuỗi/f-string multiline."""
    skip_lines: set[int] = set()
    fstring_start_t = getattr(tokenize, "FSTRING_START", None)
    fstring_mid_t = getattr(tokenize, "FSTRING_MIDDLE", None)
    fstring_end_t = getattr(tokenize, "FSTRING_END", None)
    try:
        fstring_depth = 0
        fstring_open_line = 0
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]:
                skip_lines.update(range(tok.start[0] + 1, tok.end[0] + 1))
            elif fstring_start_t is not None and tok.type == fstring_start_t:
                if fstring_depth == 0:
                    fstring_open_line = tok.start[0]
                fstring_depth += 1
            elif fstring_mid_t is not None and tok.type == fstring_mid_t and tok.end[0] > tok.start[0]:
                skip_lines.update(range(tok.start[0] + 1, tok.end[0] + 1))
            elif fstring_end_t is not None and tok.type == fstring_end_t:
                fstring_depth = max(0, fstring_depth - 1)
                if fstring_depth == 0 and tok.end[0] > fstring_open_line:
                    skip_lines.update(range(fstring_open_line + 1, tok.end[0] + 1))
    except tokenize.TokenError:
        pass

    out_lines: list[str] = []
    for idx, ln in enumerate(code.splitlines(), start=1):
        if idx in skip_lines:
            out_lines.append(ln)
        elif ln.strip():
            out_lines.append(f"{indent}{ln}")
        else:
            out_lines.append("")
    return "\n".join(out_lines)


def splice_fixed_test_functions(
    original_test_code: str,
    llm_patch_code: str,
    target_names: set[str],
) -> str:
    """Ghép các hàm `test_*` đã được LLM sửa vào đúng vị trí trong `original_test_code`.

    Giữ nguyên 100% các hàm test đang pass, fixtures và helpers hiện có; đồng thời hợp nhất
    các câu lệnh import mới nếu LLM có bổ sung (ví dụ `import math`).
    """
    try:
        orig_tree = ast.parse(original_test_code)
        patch_tree = ast.parse(llm_patch_code)
    except SyntaxError:
        return llm_patch_code

    orig_imports = {
        ast.unparse(n).strip()
        for n in orig_tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    }
    new_imports: list[str] = []
    last_import_end = 0
    for idx, n in enumerate(orig_tree.body):
        if (
            idx == 0
            and isinstance(n, ast.Expr)
            and isinstance(getattr(n, "value", None), ast.Constant)
            and isinstance(n.value.value, str)
        ):
            last_import_end = max(last_import_end, getattr(n, "end_lineno", n.lineno))
            continue
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            last_import_end = max(last_import_end, getattr(n, "end_lineno", n.lineno))
        else:
            break

    for n in patch_tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            imp_src = ast.unparse(n).strip()
            if imp_src and imp_src not in orig_imports and imp_src not in new_imports:
                new_imports.append(imp_src)

    # Thu thập các hàm thay thế từ patch của LLM (cấp module và method trong class Test*)
    patch_funcs: dict[str, str] = {}
    patch_lines = llm_patch_code.splitlines()
    for n in patch_tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_"):
            ps, pe = _node_span(n)
            patch_funcs[n.name] = "\n".join(patch_lines[ps - 1 : pe])
        elif isinstance(n, ast.ClassDef) and n.name.startswith("Test"):
            for item in n.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    qname = f"{n.name}.{item.name}"
                    patch_funcs[qname] = ast.unparse(item).strip()

    # Áp dụng thay thế ngược từ cuối file lên đầu để không làm lệch chỉ số dòng
    target_set = set(target_names)
    lines = original_test_code.splitlines()
    replacements: list[tuple[int, int, str]] = []
    replaced_names: set[str] = set()

    for n in orig_tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in target_set:
            if n.name in patch_funcs:
                s_ln, e_ln = _node_span(n)
                replacements.append((s_ln, e_ln, patch_funcs[n.name]))
                replaced_names.add(n.name)
        elif isinstance(n, ast.ClassDef) and n.name.startswith("Test"):
            for item in n.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{n.name}.{item.name}"
                    if qname in target_set and qname in patch_funcs:
                        s_ln, e_ln = _node_span(item)
                        indent = " " * item.col_offset
                        indented = _indent_python_block(patch_funcs[qname], indent)
                        replacements.append((s_ln, e_ln, indented))
                        replaced_names.add(qname)

    for s_ln, e_ln, replacement_block in sorted(replacements, key=lambda r: r[0], reverse=True):
        lines[s_ln - 1 : e_ln] = replacement_block.splitlines()

    future_imports = [imp for imp in new_imports if imp.startswith("from __future__ import ")]
    regular_imports = [imp for imp in new_imports if not imp.startswith("from __future__ import ")]
    if regular_imports:
        insert_idx = last_import_end
        lines[insert_idx:insert_idx] = regular_imports

    # Nếu LLM sinh thêm hàm test mới ngoài danh sách hàm cũ, nối thêm vào cuối file
    orig_test_names = {
        n.name
        for n in orig_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
    }
    extra_blocks = [
        src
        for fname, src in patch_funcs.items()
        if "." not in fname and fname not in orig_test_names and fname not in replaced_names
    ]
    result = "\n".join(lines).rstrip() + "\n"
    if future_imports:
        result = _hoist_future_imports(result, future_imports)
    if extra_blocks:
        result += "\n\n" + "\n\n".join(extra_blocks) + "\n"
    return result


def _make_unified_diff(old_text: str, new_text: str, filename: str) -> str:
    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(diff_lines)


def _is_same_ast(code_a: str, code_b: str) -> bool:
    if code_a.strip() == code_b.strip():
        return True
    try:
        tree_a = ast.parse(code_a)
        tree_b = ast.parse(code_b)
        return ast.dump(tree_a, include_attributes=False) == ast.dump(tree_b, include_attributes=False)
    except SyntaxError:
        return False


def fix_test_file(
    target_file: Path | str,
    config: AitestConfig,
    *,
    test_file: Path | str | None = None,
    max_iters: int | None = None,
    dry_run: bool = False,
    initial_run_result: RunResult | None = None,
    baseline_mutation_score: float | None = None,
    llm_client: AntigravityClient | None = None,
    run_id: str | None = None,
    project_root: Path | str | None = None,
    reporter: ProgressReporter | None = None,
) -> FixResult:
    """Thực thi quy trình sửa lỗi test có kiểm soát (FR-04 & §12.3).

    Nguyên tắc bất biến:
    - Chỉ sửa file test, tuyệt đối không sửa file mã nguồn.
    - Bắt buộc phân loại lỗi trước khi gọi LLM: chỉ `TEST_FAILURE` và `TEST_SYNTAX` mới được phép sửa.
    - Luôn backup trước mỗi lần ghi.
    - Kiểm tra Quality Guard (AST Assertion Diff) và mutation score; vi phạm -> rollback ngay từ backup.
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

    if not resolved_test.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file test '{resolved_test}'. Hãy chạy `aitest gen {target_file}` trước."
        )

    effective_run_id = run_id or generate_run_id()
    effective_max_iters = max_iters if max_iters is not None else config.fix.max_iters

    curr_run = initial_run_result or run_tests(
        target_file=validated_target,
        config=config,
        test_file=resolved_test,
        project_root=root_dir,
        enable_mutation=False,
        reporter=rep,
    )
    initial_snapshot = curr_run

    if curr_run.all_tests_passed:
        return FixResult(
            target_file=str(target_file),
            test_file=str(resolved_test),
            fixed=True,
            dry_run=dry_run,
            iterations_run=0,
            stop_reason="already_passed",
            initial_error_category=ErrorCategory.NONE,
            initial_run_result=initial_snapshot,
            final_run_result=curr_run,
        )

    initial_cat = curr_run.error_category
    if not initial_cat.is_fixable_by_llm:
        return FixResult(
            target_file=str(target_file),
            test_file=str(resolved_test),
            fixed=False,
            dry_run=dry_run,
            iterations_run=0,
            stop_reason=f"unfixable_error:{initial_cat.value}",
            initial_error_category=initial_cat,
            initial_run_result=initial_snapshot,
            final_run_result=curr_run,
        )

    source_code = validated_target.read_text(encoding="utf-8-sig")
    owns_client = llm_client is None
    client = llm_client or AntigravityClient(config)

    records: list[FixIterationRecord] = []
    collected_diffs: list[AssertionDiffEntry] = []
    last_guard: GuardResult | None = None
    last_diff_preview = ""
    stop_reason = "max_iters_reached"
    extra_feedback = ""

    try:
        for iter_idx in range(1, effective_max_iters + 1):
            if not curr_run.error_category.is_fixable_by_llm:
                stop_reason = f"unfixable_error:{curr_run.error_category.value}"
                break

            current_test_code = resolved_test.read_text(encoding="utf-8-sig")
            bak_path = (
                backup_file(
                    resolved_test,
                    backup_root=root_dir / config.output.backup_dir,
                    run_id=effective_run_id,
                    subdir=f"iter_{iter_idx}",
                )
                if not dry_run
                else None
            )

            pytest_output = f"{curr_run.stdout}\n{curr_run.stderr}".strip()
            if extra_feedback:
                pytest_output = f"{pytest_output}\n\n[Previous Fix Attempt Rejected by Quality Guard]:\n{extra_feedback}"

            # Ưu tiên Targeted Function-level Fix khi lỗi là TEST_FAILURE và chỉ một phần hàm bị fail
            targeted_ctx: tuple[str, str, list[str]] | None = None
            use_targeted = False
            if curr_run.error_category == ErrorCategory.TEST_FAILURE:
                try:
                    t_analysis = analyze_test_code(current_test_code, file_path=resolved_test)
                    failing_names = extract_failing_test_names(pytest_output)
                    matched_failing = [fn for fn in failing_names if fn in set(t_analysis.test_names)]
                    if (
                        len(matched_failing) == len(failing_names)
                        and 0 < len(matched_failing) < t_analysis.test_count
                    ):
                        targeted_ctx = _extract_targeted_test_context(current_test_code, matched_failing)
                        if targeted_ctx is not None:
                            use_targeted = True
                except SyntaxError:
                    use_targeted = False

            if use_targeted and targeted_ctx is not None:
                header_ctx, failing_code, matched_failing_names = targeted_ctx
                sys_prompt, usr_prompt = build_targeted_fix_prompts(
                    target_file=validated_target,
                    test_file=resolved_test,
                    source_code=source_code,
                    header_context=header_ctx,
                    failing_tests_code=failing_code,
                    failing_test_names=matched_failing_names,
                    pytest_output=pytest_output,
                    error_category=curr_run.error_category,
                    project_root=root_dir,
                )
            else:
                sys_prompt, usr_prompt = build_fix_prompts(
                    target_file=validated_target,
                    test_file=resolved_test,
                    source_code=source_code,
                    current_test_code=current_test_code,
                    pytest_output=pytest_output,
                    error_category=curr_run.error_category,
                    project_root=root_dir,
                )

            with rep.step(
                f"[Fix {iter_idx}/{effective_max_iters}] Đang gọi Antigravity ({config.effective_model_label}) sửa lỗi {curr_run.error_category.value}",
                done_message=f"[Fix {iter_idx}/{effective_max_iters}] Antigravity đã trả về bản sửa cho '{resolved_test.name}'",
            ):
                llm_resp = client.chat(system_prompt=sys_prompt, user_prompt=usr_prompt)
            rep.on_llm_call_end(
                task_name=f"fix#{iter_idx}",
                model=llm_resp.model_actual or config.effective_model_label,
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
                thinking_tokens=llm_resp.thinking_tokens,
                latency_ms=llm_resp.latency_ms,
            )
            cleaned_patch = sanitize_code_block(llm_resp.content)
            if use_targeted and targeted_ctx is not None:
                spliced = splice_fixed_test_functions(
                    current_test_code,
                    cleaned_patch,
                    set(targeted_ctx[2]),
                )
                candidate_code = ensure_pytest_imported(spliced)
            else:
                candidate_code = ensure_pytest_imported(cleaned_patch)

            if not dry_run and _is_same_ast(current_test_code, candidate_code):
                no_change_msg = (
                    "LLM returned the exact same test file without making any changes! "
                    "You MUST modify the failing assertions or exception arguments shown in the Pytest Traceback."
                )
                rep.warn(
                    f"  [yellow]⚠ \\[Fix {iter_idx}/{effective_max_iters}] LLM trả về file test chưa thay đổi, yêu cầu sửa lại...[/yellow]"
                )
                records.append(
                    FixIterationRecord(
                        iteration=iter_idx,
                        error_category_before=curr_run.error_category,
                        guard_result=None,
                        accepted=False,
                        all_tests_passed_after=False,
                        backup_path=str(bak_path) if bak_path else None,
                        reason="LLM trả về mã test giống hệt bản đang lỗi (không có thay đổi)",
                        diff_preview="",
                    )
                )
                extra_feedback = no_change_msg
                stop_reason = "max_iters_reached"
                continue

            guard_res = check_quality_guard(
                current_test_code,
                candidate_code,
                guard_config=config.fix.quality_guard,
                allow_skip=config.fix.allow_skip,
            )
            last_guard = guard_res
            diff_str = _make_unified_diff(current_test_code, candidate_code, resolved_test.name)
            last_diff_preview = diff_str

            if dry_run:
                records.append(
                    FixIterationRecord(
                        iteration=iter_idx,
                        error_category_before=curr_run.error_category,
                        guard_result=guard_res,
                        accepted=guard_res.passed,
                        all_tests_passed_after=False,
                        backup_path=str(bak_path) if bak_path else None,
                        reason="Chế độ --dry-run (chỉ kiểm tra Quality Guard và tạo diff, không ghi đè file test)",
                        diff_preview=diff_str,
                    )
                )
                collected_diffs.extend(guard_res.assertion_diffs)
                stop_reason = "dry_run_completed"
                break

            if not guard_res.passed:
                reason_msg = "; ".join(guard_res.reasons)
                rep.warn(
                    f"  [red]✗ [Fix {iter_idx}/{effective_max_iters}] Bị chặn bởi Quality Guard:[/red] {reason_msg}"
                )
                save_raw_log(
                    root_dir / config.output.log_dir,
                    effective_run_id,
                    f"fix_guard_rejected_iter_{iter_idx}",
                    f"REASONS:\n{reason_msg}\n\nCANDIDATE CODE:\n{candidate_code}",
                )
                if bak_path:
                    restore_backup(bak_path, resolved_test)
                records.append(
                    FixIterationRecord(
                        iteration=iter_idx,
                        error_category_before=curr_run.error_category,
                        guard_result=guard_res,
                        accepted=False,
                        all_tests_passed_after=False,
                        backup_path=str(bak_path) if bak_path else None,
                        reason=f"Bị chặn bởi Quality Guard: {reason_msg}",
                        diff_preview=diff_str,
                    )
                )
                extra_feedback = reason_msg
                stop_reason = "quality_guard_rejected"
                continue

            # Quality Guard passed -> Ghi file bằng Atomic Write và chạy lại pytest (+ mutation nếu pass)
            rep.info(
                f"  [green]✓[/green] [Fix {iter_idx}/{effective_max_iters}] Vượt qua Quality Guard, đang chạy lại kiểm thử..."
            )
            atomic_write_text(resolved_test, candidate_code, verify_python_ast=True)
            new_run = run_tests(
                target_file=validated_target,
                config=config,
                test_file=resolved_test,
                project_root=root_dir,
                enable_mutation=config.mutation.enabled,
                reporter=rep,
            )

            # Kiểm tra hậu nghiệm mutation score (FR-04 bước 8): nếu giảm so với baseline -> rollback ngay
            new_mut_score = (
                new_run.mutation.mutation_score_pct
                if (new_run.mutation and new_run.mutation.mutation_available)
                else None
            )
            if (
                new_run.all_tests_passed
                and baseline_mutation_score is not None
                and new_mut_score is not None
                and config.fix.quality_guard.reject_on_mutation_drop
                and new_mut_score < baseline_mutation_score
            ):
                if bak_path:
                    restore_backup(bak_path, resolved_test)
                drop_msg = (
                    f"Mutation score bị giảm sau khi sửa ({new_mut_score:.2f}% < baseline {baseline_mutation_score:.2f}%). "
                    "Đã rollback về bản backup."
                )
                records.append(
                    FixIterationRecord(
                        iteration=iter_idx,
                        error_category_before=curr_run.error_category,
                        guard_result=guard_res,
                        accepted=False,
                        all_tests_passed_after=False,
                        mutation_score_after=new_mut_score,
                        backup_path=str(bak_path) if bak_path else None,
                        reason=drop_msg,
                        diff_preview=diff_str,
                    )
                )
                extra_feedback = drop_msg
                stop_reason = "mutation_score_dropped"
                continue

            cat_before = curr_run.error_category
            curr_run = new_run
            extra_feedback = ""
            collected_diffs.extend(guard_res.assertion_diffs)
            if curr_run.all_tests_passed:
                records.append(
                    FixIterationRecord(
                        iteration=iter_idx,
                        error_category_before=cat_before,
                        guard_result=guard_res,
                        accepted=True,
                        all_tests_passed_after=True,
                        mutation_score_after=new_mut_score,
                        backup_path=str(bak_path) if bak_path else None,
                        reason="Sửa test thành công, vượt qua Quality Guard và toàn bộ test đã pass",
                        diff_preview=diff_str,
                    )
                )
                stop_reason = "all_tests_passed"
                break

            records.append(
                FixIterationRecord(
                    iteration=iter_idx,
                    error_category_before=cat_before,
                    guard_result=guard_res,
                    accepted=True,
                    all_tests_passed_after=False,
                    mutation_score_after=new_mut_score,
                    backup_path=str(bak_path) if bak_path else None,
                    reason=f"Đạt Quality Guard nhưng test vẫn chưa pass hoàn toàn ({curr_run.tests_failed} failed)",
                    diff_preview=diff_str,
                )
            )
            stop_reason = "max_iters_reached"
    finally:
        if owns_client:
            client.close()

    return FixResult(
        target_file=str(target_file),
        test_file=str(resolved_test),
        fixed=curr_run.all_tests_passed and not dry_run,
        dry_run=dry_run,
        iterations_run=len(records),
        stop_reason=stop_reason,
        initial_error_category=initial_cat,
        initial_run_result=initial_snapshot,
        final_run_result=curr_run,
        last_guard_result=last_guard,
        assertion_diffs=collected_diffs,
        diff_preview=last_diff_preview,
        records=records,
    )
