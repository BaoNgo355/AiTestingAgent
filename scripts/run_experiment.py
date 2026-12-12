"""Kịch bản thực nghiệm tự động đối sánh Baseline A (`--baseline`) vs Agent B (`aitest agent`) theo SRS v4.0.0 §16.

Cách dùng:
    python scripts/run_experiment.py [--runs 3] [--max-iters 3] [--threshold 8.0] [--files examples/calculator.py ...]
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import tempfile
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table

from aitest.agent import AgentRunResult, run_agent_loop
from aitest.config import AitestConfig, load_config
from aitest.progress import RichProgressReporter
from aitest.reporting import render_experiment_csv, render_experiment_html
from aitest.utils import atomic_write_text, discover_project_root, utc_now_iso

DEFAULT_EXAMPLE_FILES: tuple[str, ...] = (
    "examples/calculator.py",
    "examples/string_utils.py",
    "examples/date_scheduler.py",
    "examples/inventory.py",
    "examples/bank_account.py",
)

console = Console()


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    """Tính giá trị Trung bình (Mean) và Độ lệch chuẩn mẫu (SD); trả về `(None, None)` nếu rỗng."""
    if not values:
        return None, None
    m = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) >= 2 else 0.0
    return round(m, 2), round(sd, 2)


def fmt_mean_sd(values: list[float], unit: str = "") -> str:
    if not values:
        return "N/A"
    m, sd = mean_std(values)
    assert m is not None and sd is not None
    return f"{m:.2f} ± {sd:.2f}{unit}"


def _metric_block(values: list[float], unit: str = "") -> dict[str, Any]:
    m, sd = mean_std(values)
    return {
        "mean": m,
        "sd": sd,
        "formatted": fmt_mean_sd(values, unit),
    }


def summarize_branch_runs(runs: list[AgentRunResult]) -> dict[str, Any]:
    """Tổng hợp thống kê Mean ± SD cho một nhánh thực nghiệm (Baseline A hoặc Agent B) theo SRS §16.4 & §16.5."""
    total_runs = len(runs)
    if total_runs == 0:
        empty_metric = {"mean": None, "sd": None, "formatted": "N/A"}
        return {
            "total_runs": 0,
            "comparable_runs": 0,
            "non_comparable_runs": 0,
            "used_non_comparable_fallback": False,
            "all_tests_passed_rate_pct": 0.0,
            "report_comparable_rate_pct": 0.0,
            "line_coverage_pct": dict(empty_metric),
            "mutation_score_pct": dict(empty_metric),
            "mutation_killed": dict(empty_metric),
            "mutation_survived": dict(empty_metric),
            "mutation_excluded": dict(empty_metric),
            "test_count": dict(empty_metric),
            "quality_guard_rejections": {"total": 0, "mean": None, "sd": None, "formatted": "N/A"},
            "weighted_score": dict(empty_metric),
            "llm_calls": dict(empty_metric),
            "total_tokens": dict(empty_metric),
            "runtime_sec": dict(empty_metric),
        }

    passed_runs = [r for r in runs if r.final_report.execution.all_tests_passed]
    # Chỉ đưa các lần chạy có report_comparable == True vào bảng so sánh chính (§16.5)
    comparable_runs = [r for r in runs if r.final_report.report_comparable]
    non_comparable_runs = [r for r in runs if not r.final_report.report_comparable]

    used_fallback = len(comparable_runs) == 0
    target_pool = comparable_runs if comparable_runs else runs

    cov_vals = [
        r.final_report.objective_metrics.line_coverage_pct
        for r in target_pool
        if r.final_report.objective_metrics.line_coverage_pct is not None
    ]
    mut_vals = [
        r.final_report.objective_metrics.mutation_score_pct
        for r in target_pool
        if r.final_report.objective_metrics.mutation_score_pct is not None
    ]
    killed_vals = [
        float(r.final_report.objective_metrics.mutation_killed or 0) for r in target_pool
    ]
    survived_vals = [
        float(r.final_report.objective_metrics.mutation_survived or 0) for r in target_pool
    ]
    excluded_vals = [
        float(r.final_report.objective_metrics.mutation_excluded or 0) for r in target_pool
    ]
    test_count_vals = [
        float(r.final_report.objective_metrics.test_count) for r in target_pool
    ]
    weighted_vals = [r.final_report.weighted_score for r in target_pool]
    llm_call_vals = [float(r.total_llm_calls) for r in target_pool]
    token_vals = [float(r.total_tokens) for r in target_pool]
    runtime_vals = [r.runtime_sec for r in target_pool]
    guard_reject_vals = [float(r.quality_guard_rejections) for r in runs]
    qgr_mean, qgr_sd = mean_std(guard_reject_vals)

    return {
        "total_runs": total_runs,
        "comparable_runs": len(comparable_runs),
        "non_comparable_runs": len(non_comparable_runs),
        "used_non_comparable_fallback": used_fallback,
        "all_tests_passed_rate_pct": round((len(passed_runs) / total_runs) * 100.0, 2),
        "report_comparable_rate_pct": round((len(comparable_runs) / total_runs) * 100.0, 2),
        "line_coverage_pct": _metric_block(cov_vals, "%"),
        "mutation_score_pct": _metric_block(mut_vals, "%"),
        "mutation_killed": _metric_block(killed_vals),
        "mutation_survived": _metric_block(survived_vals),
        "mutation_excluded": _metric_block(excluded_vals),
        "test_count": _metric_block(test_count_vals),
        "quality_guard_rejections": {
            "total": int(sum(guard_reject_vals)),
            "mean": qgr_mean,
            "sd": qgr_sd,
            "formatted": fmt_mean_sd(guard_reject_vals),
        },
        "weighted_score": _metric_block(weighted_vals),
        "llm_calls": _metric_block(llm_call_vals),
        "total_tokens": _metric_block(token_vals),
        "runtime_sec": _metric_block(runtime_vals, "s"),
    }


def compute_per_file_deltas(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tính chênh lệch Δ Mutation Score (Agent B - Baseline A) và tỷ lệ Win/Tie/Loss theo từng file (§16.5)."""
    grouped: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        t_file = str(rec.get("target_file", ""))
        b_a = rec.get("baseline_a", {})
        b_b = rec.get("agent_b", {})
        if not b_a.get("report_comparable") or not b_b.get("report_comparable"):
            continue
        mut_a = b_a.get("mutation_score_pct")
        mut_b = b_b.get("mutation_score_pct")
        if mut_a is None or mut_b is None:
            continue
        entry = grouped.setdefault(t_file, {"a": [], "b": []})
        entry["a"].append(float(mut_a))
        entry["b"].append(float(mut_b))

    per_file: list[dict[str, Any]] = []
    wins = 0
    ties = 0
    losses = 0
    for t_file, vals in grouped.items():
        mean_a = round(statistics.mean(vals["a"]), 2)
        mean_b = round(statistics.mean(vals["b"]), 2)
        delta = round(mean_b - mean_a, 2)
        if delta > 1e-6:
            outcome = "Win"
            wins += 1
        elif delta < -1e-6:
            outcome = "Loss"
            losses += 1
        else:
            outcome = "Tie"
            ties += 1
        per_file.append(
            {
                "target_file": t_file,
                "baseline_a_mean_mut_pct": mean_a,
                "agent_b_mean_mut_pct": mean_b,
                "delta_mut_pct": delta,
                "outcome": outcome,
            }
        )

    return {
        "per_file": per_file,
        "win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
    }


def render_markdown_comparison_report(summary_data: dict[str, Any]) -> str:
    """Sinh báo cáo đối sánh dạng Markdown bảng Mean ± SD và Δ Mutation Score giữa Baseline A và Agent B."""
    b_a = summary_data["baseline_a_summary"]
    b_b = summary_data["agent_b_summary"]
    meta = summary_data["meta"]

    provider_str = meta.get("provider", "antigravity")
    judge_str = meta.get("judge_model") or meta.get("model")
    endpoint_str = "Vertex AI" if meta.get("vertex") else "Gemini API"

    lines: list[str] = [
        "# Báo cáo Thực nghiệm Đối sánh: Baseline A vs Agent B (`aitest`)",
        "",
        f"- **Thời gian thực hiện:** `{meta['generated_at']}`",
        f"- **Provider:** `{provider_str}` | **Model:** `{meta['model']}` | **Judge Model:** `{judge_str}` | **Endpoint:** `{endpoint_str}`",
        f"- **Số lần chạy lặp mỗi file (`runs`):** `{meta['runs_per_file']}`",
        f"- **Số vòng lặp tối đa (`max_iters`):** `{meta['max_iters']}` | **Ngưỡng đạt (`threshold_pass`):** `{meta['threshold_pass']}`",
        f"- **Cấu hình hệ thống:** `{meta['platform']}` (Python `{meta['python_version']}`)",
        "",
        "## 1. Bảng Đối sánh Tổng hợp (Mean ± SD trên các lần chạy `report_comparable == true`)",
        "",
        "| Nhóm | Chỉ số | Nhánh Baseline A (`--baseline`) | Nhánh Agent B (`aitest agent`) |",
        "|---|---|---|---|",
        f"| **Hiệu quả kiểm thử** | Line Coverage (%) | {b_a['line_coverage_pct']['formatted']} | {b_b['line_coverage_pct']['formatted']} |",
        f"| | **Mutation Score (%)** | **{b_a['mutation_score_pct']['formatted']}** | **{b_b['mutation_score_pct']['formatted']}** |",
        f"| | Số mutant Killed | {b_a['mutation_killed']['formatted']} | {b_b['mutation_killed']['formatted']} |",
        f"| | Số mutant Survived | {b_a['mutation_survived']['formatted']} | {b_b['mutation_survived']['formatted']} |",
        f"| | Số lượng hàm test (`test_count`) | {b_a['test_count']['formatted']} | {b_b['test_count']['formatted']} |",
        f"| **Độ tin cậy** | Tỷ lệ `all_tests_passed == true` | {b_a['all_tests_passed_rate_pct']:.2f}% | {b_b['all_tests_passed_rate_pct']:.2f}% |",
        f"| | Tỷ lệ `report_comparable == true` | {b_a['report_comparable_rate_pct']:.2f}% ({b_a['comparable_runs']}/{b_a['total_runs']}) | {b_b['report_comparable_rate_pct']:.2f}% ({b_b['comparable_runs']}/{b_b['total_runs']}) |",
        f"| | Số lần Quality Guard reject | {b_a['quality_guard_rejections']['total']} ({b_a['quality_guard_rejections']['formatted']}) | {b_b['quality_guard_rejections']['total']} ({b_b['quality_guard_rejections']['formatted']}) |",
        f"| **Đánh giá tổng hợp** | **Điểm tổng hợp (`weighted_score`)** | **{b_a['weighted_score']['formatted']}** | **{b_b['weighted_score']['formatted']}** |",
        f"| **Chi phí tài nguyên** | Số lần gọi LLM (`llm_calls`) | {b_a['llm_calls']['formatted']} | {b_b['llm_calls']['formatted']} |",
        f"| | Tổng số token (`total_tokens`) | {b_a['total_tokens']['formatted']} | {b_b['total_tokens']['formatted']} |",
        f"| | Thời gian thực thi (`runtime_sec`) | {b_a['runtime_sec']['formatted']} | {b_b['runtime_sec']['formatted']} |",
        "",
    ]

    if b_a.get("used_non_comparable_fallback") or b_b.get("used_non_comparable_fallback"):
        lines.append(
            "> **Lưu ý:** Một hoặc cả hai nhánh không có lần chạy nào đạt `report_comparable == true`; bảng trên đang tổng hợp trên toàn bộ các lần chạy hiện có."
        )
        lines.append("")

    delta_summary = summary_data.get("delta_analysis")
    if delta_summary and delta_summary.get("per_file"):
        wtl = delta_summary["win_tie_loss"]
        lines.extend(
            [
                "## 2. Phân tích Mức cải thiện theo File (Δ Mutation Score & Win/Tie/Loss)",
                "",
                f"- **Win / Tie / Loss (Agent B vs Baseline A):** `{wtl['win']} / {wtl['tie']} / {wtl['loss']}`",
                "",
                "| File nguồn | Baseline A (%) | Agent B (%) | Δ Mutation Score | Kết quả |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for row in delta_summary["per_file"]:
            sign = "+" if row["delta_mut_pct"] > 0 else ""
            lines.append(
                f"| `{row['target_file']}` | {row['baseline_a_mean_mut_pct']:.2f}% | "
                f"{row['agent_b_mean_mut_pct']:.2f}% | {sign}{row['delta_mut_pct']:.2f}% | **{row['outcome']}** |"
            )
        lines.append("")

    return "\n".join(lines)


def run_experiment(
    *,
    target_files: list[str],
    runs_per_file: int = 3,
    max_iters: int = 3,
    threshold_pass: float = 8.0,
    model_override: str | None = None,
    judge_model: str | None = None,
    output_json: Path | str = ".aitest_logs/experiment_report.json",
    output_md: Path | str = ".aitest_logs/experiment_report.md",
    output_html: Path | str = ".aitest_logs/experiment_report.html",
    output_csv: Path | str = ".aitest_logs/experiment_summary.csv",
    project_root: Path | str | None = None,
    quiet: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Thực thi kịch bản đối sánh thực nghiệm Baseline A và Agent B trên tập file mẫu."""
    if not target_files:
        raise ValueError("Danh sách `target_files` không được rỗng.")
    if runs_per_file < 1:
        raise ValueError("`runs_per_file` phải >= 1.")

    root_dir = Path(project_root).resolve() if project_root else discover_project_root()
    cli_overrides: dict[str, Any] = {
        "agent": {"max_iters": max_iters},
        "eval": {"threshold_pass": threshold_pass},
    }
    if model_override:
        cli_overrides["model"] = model_override
    if judge_model:
        cli_overrides["eval"]["judge_model"] = judge_model

    cfg: AitestConfig = load_config(
        config_path=(root_dir / "aitest.yaml") if project_root else None,
        dotenv_path=(root_dir / ".env") if project_root else None,
        cli_overrides=cli_overrides,
    )
    reporter = RichProgressReporter(console=console, quiet=quiet, verbose=verbose)

    baseline_results: list[AgentRunResult] = []
    agent_results: list[AgentRunResult] = []
    per_file_records: list[dict[str, Any]] = []

    work_sandbox = Path(tempfile.mkdtemp(prefix="aitest_exp_tests_"))
    try:
        for file_idx, file_rel in enumerate(target_files, start=1):
            target_path = root_dir / file_rel
            stem = target_path.stem
            for run_idx in range(1, runs_per_file + 1):
                if not quiet:
                    console.print(
                        f"\n[bold cyan]>>> File: {escape_markup(file_rel)} | Run {run_idx}/{runs_per_file}[/bold cyan]"
                    )

                # 1. Nhánh Baseline A (--baseline)
                test_file_a = work_sandbox / f"f{file_idx}_baseline_run_{run_idx}" / f"test_{stem}.py"
                res_a = run_agent_loop(
                    target_file=target_path,
                    config=cfg,
                    test_file=test_file_a,
                    max_iters=max_iters,
                    threshold_pass=threshold_pass,
                    baseline=True,
                    project_root=root_dir,
                    reporter=reporter,
                )
                baseline_results.append(res_a)

                # 2. Nhánh Agent B (Feedback-driven Agent Loop)
                test_file_b = work_sandbox / f"f{file_idx}_agent_run_{run_idx}" / f"test_{stem}.py"
                res_b = run_agent_loop(
                    target_file=target_path,
                    config=cfg,
                    test_file=test_file_b,
                    max_iters=max_iters,
                    threshold_pass=threshold_pass,
                    baseline=False,
                    project_root=root_dir,
                    reporter=reporter,
                )
                agent_results.append(res_b)

                per_file_records.append(
                    {
                        "target_file": file_rel,
                        "run_index": run_idx,
                        "baseline_a": {
                            "run_id": res_a.run_id,
                            "stop_reason": res_a.stop_reason,
                            "all_tests_passed": res_a.final_report.execution.all_tests_passed,
                            "report_comparable": res_a.final_report.report_comparable,
                            "line_coverage_pct": res_a.final_report.objective_metrics.line_coverage_pct,
                            "mutation_score_pct": res_a.final_report.objective_metrics.mutation_score_pct,
                            "mutation_killed": res_a.final_report.objective_metrics.mutation_killed,
                            "mutation_survived": res_a.final_report.objective_metrics.mutation_survived,
                            "test_count": res_a.final_report.objective_metrics.test_count,
                            "weighted_score": res_a.final_report.weighted_score,
                            "llm_calls": res_a.total_llm_calls,
                            "total_tokens": res_a.total_tokens,
                            "runtime_sec": res_a.runtime_sec,
                            "quality_guard_rejections": res_a.quality_guard_rejections,
                        },
                        "agent_b": {
                            "run_id": res_b.run_id,
                            "stop_reason": res_b.stop_reason,
                            "iterations_completed": res_b.iterations_completed,
                            "all_tests_passed": res_b.final_report.execution.all_tests_passed,
                            "report_comparable": res_b.final_report.report_comparable,
                            "line_coverage_pct": res_b.final_report.objective_metrics.line_coverage_pct,
                            "mutation_score_pct": res_b.final_report.objective_metrics.mutation_score_pct,
                            "mutation_killed": res_b.final_report.objective_metrics.mutation_killed,
                            "mutation_survived": res_b.final_report.objective_metrics.mutation_survived,
                            "test_count": res_b.final_report.objective_metrics.test_count,
                            "weighted_score": res_b.final_report.weighted_score,
                            "llm_calls": res_b.total_llm_calls,
                            "total_tokens": res_b.total_tokens,
                            "runtime_sec": res_b.runtime_sec,
                            "quality_guard_rejections": res_b.quality_guard_rejections,
                        },
                    }
                )
    finally:
        reporter.close_active_bars()
        shutil.rmtree(str(work_sandbox), ignore_errors=True)

    summary_a = summarize_branch_runs(baseline_results)
    summary_b = summarize_branch_runs(agent_results)
    delta_analysis = compute_per_file_deltas(per_file_records)

    payload: dict[str, Any] = {
        "meta": {
            "generated_at": utc_now_iso(),
            "provider": cfg.provider,
            "model": cfg.effective_model_label,
            "judge_model": cfg.eval.judge_model,
            "vertex": cfg.llm.vertex,
            "runs_per_file": runs_per_file,
            "max_iters": max_iters,
            "threshold_pass": threshold_pass,
            "target_files": target_files,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        },
        "baseline_a_summary": summary_a,
        "agent_b_summary": summary_b,
        "delta_analysis": delta_analysis,
        "runs": per_file_records,
    }

    out_json_path = root_dir / output_json
    out_md_path = root_dir / output_md
    out_html_path = root_dir / output_html
    out_csv_path = root_dir / output_csv
    atomic_write_text(out_json_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    md_content = render_markdown_comparison_report(payload)
    atomic_write_text(out_md_path, md_content)
    atomic_write_text(out_html_path, render_experiment_html(payload))
    atomic_write_text(out_csv_path, "\ufeff" + render_experiment_csv(payload))

    # Hiển thị bảng đối sánh ra terminal bằng Rich
    table = Table(
        title="Kết quả Thực nghiệm Đối sánh: Baseline A vs Agent B (Mean ± SD)",
        show_header=True,
    )
    table.add_column("Chỉ số", style="cyan")
    table.add_column("Baseline A (--baseline)", style="yellow")
    table.add_column("Agent B (Feedback-driven)", style="green")

    table.add_row("Line Coverage (%)", summary_a["line_coverage_pct"]["formatted"], summary_b["line_coverage_pct"]["formatted"])
    table.add_row("Mutation Score (%)", summary_a["mutation_score_pct"]["formatted"], summary_b["mutation_score_pct"]["formatted"])
    table.add_row("Mutants Killed", summary_a["mutation_killed"]["formatted"], summary_b["mutation_killed"]["formatted"])
    table.add_row("Mutants Survived", summary_a["mutation_survived"]["formatted"], summary_b["mutation_survived"]["formatted"])
    table.add_row("Số lượng hàm test", summary_a["test_count"]["formatted"], summary_b["test_count"]["formatted"])
    table.add_row("Tỷ lệ Pass 100%", f"{summary_a['all_tests_passed_rate_pct']:.2f}%", f"{summary_b['all_tests_passed_rate_pct']:.2f}%")
    table.add_row("Điểm tổng hợp (weighted_score)", summary_a["weighted_score"]["formatted"], summary_b["weighted_score"]["formatted"])
    table.add_row("Số lần gọi LLM", summary_a["llm_calls"]["formatted"], summary_b["llm_calls"]["formatted"])
    table.add_row("Tổng số Tokens", summary_a["total_tokens"]["formatted"], summary_b["total_tokens"]["formatted"])
    table.add_row("Thời gian chạy (s)", summary_a["runtime_sec"]["formatted"], summary_b["runtime_sec"]["formatted"])

    console.print(table)
    console.print(
        Panel(
            f"Đã lưu báo cáo JSON: [bold]{escape_markup(str(out_json_path))}[/bold]\n"
            f"Đã lưu báo cáo Markdown: [bold]{escape_markup(str(out_md_path))}[/bold]\n"
            f"Đã lưu báo cáo HTML (SVG): [bold]{escape_markup(str(out_html_path))}[/bold]\n"
            f"Đã lưu bảng CSV (Excel UTF-8 BOM): [bold]{escape_markup(str(out_csv_path))}[/bold]",
            title="Hoàn tất Thực nghiệm",
            border_style="green",
        )
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy kịch bản thực nghiệm đối sánh Baseline A vs Agent B cho aitest (Google Antigravity)."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=list(DEFAULT_EXAMPLE_FILES),
        help="Danh sách các file Python mục tiêu trong examples/.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Số lần chạy lặp lại trên mỗi file (mặc định: 3).",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=3,
        help="Số vòng lặp tối đa của Agent B (mặc định: 3).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=8.0,
        help="Ngưỡng điểm weighted_score dừng sớm (mặc định: 8.0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ghi đè model ID của Google Antigravity SDK (mặc định dùng gemini-4-hydrogen).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Chỉ định model riêng cho bước chấm điểm eval (tùy chọn).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=".aitest_logs/experiment_report.json",
        help="Đường dẫn file xuất kết quả JSON.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=".aitest_logs/experiment_report.md",
        help="Đường dẫn file xuất bảng đối sánh Markdown.",
    )
    parser.add_argument(
        "--output-html",
        type=str,
        default=".aitest_logs/experiment_report.html",
        help="Đường dẫn file xuất báo cáo đối sánh HTML (kèm biểu đồ SVG).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=".aitest_logs/experiment_summary.csv",
        help="Đường dẫn file xuất bảng tổng hợp CSV cho Excel.",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Tắt hiển thị tiến độ trực quan trung gian.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Hiển thị thêm chi tiết token, latency và từng mutant.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(
        target_files=args.files,
        runs_per_file=args.runs,
        max_iters=args.max_iters,
        threshold_pass=args.threshold,
        model_override=args.model,
        judge_model=args.judge_model,
        output_json=args.output_json,
        output_md=args.output_md,
        output_html=args.output_html,
        output_csv=args.output_csv,
        quiet=args.quiet,
        verbose=args.verbose,
    )
