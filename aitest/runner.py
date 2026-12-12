"""Thực thi pytest + pytest-cov, trích xuất coverage riêng của file nguồn mục tiêu và phân loại lỗi 7 nhóm (SRS v4.0.0 §7 FR-03, FR-04, AC-05, AC-06, AC-15, AC-20)."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from aitest.analyzer import (
    analyze_test_file,
    extract_explicit_raise_lines,
    infer_module_import_path,
)
from aitest.config import AitestConfig
from aitest.mutation import run_mutation_testing
from aitest.progress import NullProgressReporter, ProgressReporter
from aitest.schemas import ErrorCategory, MutationResult, RunResult
from aitest.utils import (
    discover_project_root,
    kill_process_tree as _kill_process_tree,
    resolve_test_file_path,
    validate_single_python_file,
)

_SUMMARY_COUNT_RE = re.compile(
    r"\b(\d+)[ \t]+(passed|failed|skipped|error|errors|xfailed|xpassed)\b"
)
_SUMMARY_TIME_LINE_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?s\b")
_PURE_SUMMARY_LINE_RE = re.compile(
    r"^=*\s*\d+\s+(?:passed|failed|skipped|error|errors|xfailed|xpassed)"
    r"(?:\s*,\s*\d+\s+(?:passed|failed|skipped|error|errors|xfailed|xpassed|warnings?))*"
    r"(?:\s+in\s+\d+(?:\.\d+)?s)?\s*=*$",
    re.IGNORECASE,
)


def parse_pytest_summary(output: str, exit_code: int) -> tuple[int, int, int, int]:
    """Trích xuất `(tests_passed, tests_failed, tests_skipped, errors)` từ đầu ra của pytest."""
    passed = 0
    failed = 0
    skipped = 0
    errors = 0

    # Ưu tiên quét từ các dòng cuối cùng có định dạng summary chuẩn của pytest
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    summary_matches: list[tuple[str, str]] = []
    for line in reversed(lines[-15:]):
        if _SUMMARY_TIME_LINE_RE.search(line):
            found = _SUMMARY_COUNT_RE.findall(line)
            if found:
                summary_matches = found
                break

    if not summary_matches:
        for line in reversed(lines[-3:]):
            if _PURE_SUMMARY_LINE_RE.match(line):
                found = _SUMMARY_COUNT_RE.findall(line)
                if found:
                    summary_matches = found
                    break

    for count_str, label in summary_matches:
        cnt = int(count_str)
        low = label.lower()
        if low == "passed":
            passed += cnt
        elif low == "failed":
            failed += cnt
        elif low in ("skipped", "xfailed", "xpassed"):
            skipped += cnt
        elif low in ("error", "errors"):
            errors += cnt

    # Fallback: đếm từ ký tự rút gọn `.FEs` của pytest -q nếu không có dòng chữ summary
    if passed == 0 and failed == 0 and skipped == 0 and errors == 0 and exit_code in (0, 1):
        for line in lines:
            m = re.match(r"^(?:\S+\s+)?([.FEskxX]+)\s+\[\s*\d+%\]$", line)
            if m:
                chars = m.group(1)
                passed += chars.count(".")
                failed += chars.count("F")
                errors += chars.count("E")
                skipped += chars.count("s") + chars.count("x") + chars.count("X")

    return passed, failed, skipped, errors


def _extract_target_file_coverage_full(
    cov_json_path: Path | str,
    target_file: Path | str,
    *,
    include_branch: bool = False,
    project_root: Path | None = None,
) -> tuple[float | None, float | None, list[int], list[int]]:
    """Đọc file JSON của pytest-cov và lọc đúng entry của file nguồn mục tiêu `<file.py>`.

    Trả về `(line_coverage_pct, branch_coverage_pct, missing_lines, executed_lines)`.
    """
    c_path = Path(cov_json_path)
    if not c_path.is_file():
        return None, None, [], []

    try:
        data = json.loads(c_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None, [], []

    files_map = data.get("files", {})
    if not isinstance(files_map, dict):
        return None, None, [], []

    target_abs = Path(target_file).resolve()
    target_norm = os.path.normcase(str(target_abs))
    target_parts = [p.lower() for p in target_abs.parts]
    target_name = target_abs.name.lower()

    matched_entry: dict | None = None
    for recorded_path, entry in files_map.items():
        rec_p = Path(recorded_path)
        if project_root is not None and not rec_p.is_absolute():
            rec_abs = (project_root / rec_p).resolve()
        else:
            rec_abs = Path(os.path.abspath(recorded_path))
        if os.path.normcase(str(rec_abs)) == target_norm:
            matched_entry = entry
            break

    # Fallback: so khớp hậu tố đường dẫn dài nhất (>= 2 phần tử), tránh nhầm tên file giữa các package
    if matched_entry is None and len(target_parts) >= 2:
        best_len = 1
        for recorded_path, entry in files_map.items():
            rec_parts = [p.lower() for p in Path(recorded_path).parts]
            common_len = 0
            for rp, tp in zip(reversed(rec_parts), reversed(target_parts)):
                if rp == tp:
                    common_len += 1
                else:
                    break
            if common_len > best_len:
                best_len = common_len
                matched_entry = entry

    # Fallback cuối cùng: chỉ dùng basename nếu duy nhất 1 file non-test trùng tên
    if matched_entry is None:
        basename_matches = [
            entry
            for recorded_path, entry in files_map.items()
            if Path(recorded_path).name.lower() == target_name
            and not Path(recorded_path).name.lower().startswith("test_")
        ]
        if len(basename_matches) == 1:
            matched_entry = basename_matches[0]

    if not isinstance(matched_entry, dict):
        return None, None, [], []

    summary = matched_entry.get("summary", {})
    if not isinstance(summary, dict):
        return None, None, [], []

    num_statements = int(summary.get("num_statements", 0))
    covered_lines = int(summary.get("covered_lines", 0))
    if num_statements > 0:
        line_cov = round((covered_lines / num_statements) * 100.0, 2)
    elif "percent_covered" in summary:
        line_cov = round(float(summary["percent_covered"]), 2)
    else:
        line_cov = 100.0

    branch_cov: float | None = None
    if include_branch:
        num_branches = int(summary.get("num_branches", 0))
        covered_branches = int(summary.get("covered_branches", 0))
        if num_branches > 0:
            branch_cov = round((covered_branches / num_branches) * 100.0, 2)
        else:
            branch_cov = 100.0

    missing_lines_raw = matched_entry.get("missing_lines", [])
    missing_lines = (
        sorted(int(x) for x in missing_lines_raw if isinstance(x, int))
        if isinstance(missing_lines_raw, list)
        else []
    )
    executed_lines_raw = matched_entry.get("executed_lines", [])
    executed_lines = (
        sorted(int(x) for x in executed_lines_raw if isinstance(x, int))
        if isinstance(executed_lines_raw, list)
        else []
    )
    return line_cov, branch_cov, missing_lines, executed_lines


def extract_target_file_coverage(
    cov_json_path: Path | str,
    target_file: Path | str,
    *,
    include_branch: bool = False,
    project_root: Path | None = None,
) -> tuple[float | None, float | None, list[int]]:
    """Đọc file JSON của pytest-cov và lọc đúng entry của file nguồn mục tiêu `<file.py>` (FR-03, AC-05).

    Tuyệt đối không lấy tổng `totals` bao gồm cả file test.
    """
    line_cov, branch_cov, missing_lines, _ = _extract_target_file_coverage_full(
        cov_json_path,
        target_file,
        include_branch=include_branch,
        project_root=project_root,
    )
    return line_cov, branch_cov, missing_lines


def _is_explicit_raise_at_frame(
    combined_output: str,
    target_path: Path,
    last_lineno: int,
) -> bool:
    """Kiểm tra xem frame cuối tại `target_path:last_lineno` có phải lệnh `raise` tường minh của mã nguồn không."""
    if target_path.is_file():
        try:
            raise_lines = extract_explicit_raise_lines(
                target_path.read_text(encoding="utf-8-sig")
            )
            if last_lineno in raise_lines:
                return True
        except OSError:
            pass

    pattern = re.compile(
        rf"{re.escape(target_path.name)}:{last_lineno}:[^\r\n]*\r?\n\s*raise\b"
    )
    return bool(pattern.search(combined_output))


_FAILURE_SECTION_SPLIT_RE = re.compile(r"(?m)^_{3,}\s+.*?\s+_{3,}$")
_PYTEST_FOOTER_BANNER_RE = re.compile(
    r"(?m)^={3,}\s+(?:short test summary info|warnings summary|\d+\s+(?:failed|passed|error|errors|skipped|xfailed|xpassed)\b.*)\s*=*$",
    re.IGNORECASE,
)
_ANY_EXC_RE = re.compile(
    r"(?m)^E\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)|StopIteration|StopAsyncIteration|GeneratorExit)(?:\s*:\s*([^\r\n]*))?$"
)
_ANCHORED_SYNTAX_ERR_RE = re.compile(r"(?m)^(?:E\s+)?(SyntaxError|IndentationError|TabError)\s*:")
_ANCHORED_IMPORT_ERR_RE = re.compile(r"(?m)^(?:E\s+)?(ModuleNotFoundError|ImportError)\s*:\s*(.+)")


def _classify_single_traceback_section(
    section_text: str,
    target_path: Path,
    test_path: Path,
) -> tuple[ErrorCategory, str | None] | None:
    """Phân loại một khối failure traceback đơn lẻ."""
    tb_frames = re.findall(r"([^\s:<>\"'|?*]+\.py):(\d+):", section_text)
    has_assertion_error = bool(re.search(r"\bAssertionError\b", section_text))
    has_failed_did_not_raise = "DID NOT RAISE" in section_text.upper()

    if has_assertion_error or has_failed_did_not_raise:
        return ErrorCategory.TEST_FAILURE, "AssertionError hoặc kiểm tra ngoại lệ thất bại trong hàm test"

    if not tb_frames:
        return None

    last_frame_file = Path(tb_frames[-1][0]).name.lower()
    last_lineno = int(tb_frames[-1][1])
    target_name_low = target_path.name.lower()
    test_name_low = test_path.name.lower()

    # Nếu TypeError phát sinh ở frame cuối bên trong thân hàm nguồn (không phải do test truyền sai số lượng argument ở dòng gọi hàm)
    type_err_match = re.search(r"\bTypeError\s*:\s*(.*)", section_text)
    if type_err_match:
        err_msg = type_err_match.group(1).strip()
        is_call_signature_mismatch = any(
            phrase in err_msg
            for phrase in (
                "positional argument",
                "keyword argument",
                "required argument",
                "takes ",
                "got an unexpected",
            )
        )
        if last_frame_file == target_name_low and not is_call_signature_mismatch:
            if _is_explicit_raise_at_frame(section_text, target_path, last_lineno):
                return (
                    ErrorCategory.TEST_FAILURE,
                    f"Hàm test kích hoạt TypeError tường minh từ '{target_path.name}' dòng {last_lineno}: {err_msg}",
                )
            return (
                ErrorCategory.SOURCE_ERROR,
                f"TypeError nội tại trong file mã nguồn '{target_path.name}': {err_msg}",
            )
        if last_frame_file == test_name_low or is_call_signature_mismatch:
            return (
                ErrorCategory.TEST_FAILURE,
                f"Hàm test gọi sai chữ ký hàm nguồn (TypeError: {err_msg})",
            )

    if last_frame_file == target_name_low:
        exc_matches = [
            m
            for m in _ANY_EXC_RE.finditer(section_text)
            if m.group(1) not in ("AssertionError", "SyntaxError", "IndentationError", "TabError")
        ]
        if exc_matches:
            last_exc = exc_matches[-1]
            exc_name = last_exc.group(1)
            exc_msg = (last_exc.group(2) or "").strip()
            if _is_explicit_raise_at_frame(section_text, target_path, last_lineno):
                return (
                    ErrorCategory.TEST_FAILURE,
                    f"Hàm test kích hoạt ngoại lệ nghiệp vụ tường minh từ '{target_path.name}' dòng {last_lineno} ({exc_name}: {exc_msg})",
                )
            return (
                ErrorCategory.SOURCE_ERROR,
                f"Lỗi nội tại phát sinh từ file mã nguồn '{target_path.name}' ({exc_name}: {exc_msg})",
            )

    if last_frame_file == test_name_low:
        return ErrorCategory.TEST_FAILURE, "Lỗi phát sinh tại frame của file test"

    return None


def classify_pytest_error(
    *,
    exit_code: int,
    stdout: str,
    stderr: str,
    target_file: Path | str,
    test_file: Path | str,
    timed_out: bool = False,
    tests_passed: int | None = None,
) -> tuple[ErrorCategory, str | None]:
    """Phân loại lỗi thực thi pytest thành 7 nhóm trước khi gọi LLM sửa test (FR-04, AC-06).

    1. `TIMEOUT`: Quá thời gian thực thi.
    2. `TEST_SYNTAX`: SyntaxError / IndentationError trong file test.
    3. `ENVIRONMENT_ERROR`: ImportError / ModuleNotFoundError / thiếu thư viện.
    4. `SOURCE_ERROR`: Bug runtime nội tại nằm ở frame cuối của file nguồn mục tiêu (không phải AssertionError).
    5. `TEST_FAILURE`: AssertionError hoặc lỗi gọi hàm/kỳ vọng sai từ phía file test.
    6. `COLLECTION_ERROR`: Lỗi collect test khác (exit code 2 hoặc 4).
    7. `UNKNOWN_ERROR`: Không khớp các mẫu trên.
    """
    if timed_out:
        return ErrorCategory.TIMEOUT, "Quá thời gian thực thi bộ test (TimeoutExpired)"

    if exit_code == 0:
        if tests_passed == 0:
            return (
                ErrorCategory.TEST_FAILURE,
                "Không có hàm test nào chạy pass (toàn bộ bị skip/xfail)",
            )
        return ErrorCategory.NONE, None

    combined = f"{stdout}\n{stderr}"
    test_path = Path(test_file)
    target_path = Path(target_file)

    # 1. Kiểm tra trực tiếp cú pháp AST của file test và file nguồn
    test_ast_ok = False
    target_ast_ok = False
    if test_path.is_file():
        try:
            ast.parse(test_path.read_text(encoding="utf-8-sig"), filename=str(test_path))
            test_ast_ok = True
        except (SyntaxError, IndentationError) as exc:
            return ErrorCategory.TEST_SYNTAX, f"Lỗi cú pháp trong file test '{test_path.name}': {exc}"

    if target_path.is_file():
        try:
            ast.parse(target_path.read_text(encoding="utf-8-sig"), filename=str(target_path))
            target_ast_ok = True
        except (SyntaxError, IndentationError) as exc:
            return ErrorCategory.SOURCE_ERROR, f"Lỗi cú pháp trong file nguồn '{target_path.name}': {exc}"

    # 2. Kiểm tra SyntaxError / IndentationError trong output pytest (chỉ khi dòng lỗi neo ở đầu dòng, tránh nhầm DID NOT RAISE <class 'SyntaxError'>)
    if (not (test_ast_ok and target_ast_ok) or exit_code == 2) and _ANCHORED_SYNTAX_ERR_RE.search(combined):
        if target_path.name in combined and test_path.name not in combined:
            return ErrorCategory.SOURCE_ERROR, f"Lỗi cú pháp trong file nguồn '{target_path.name}'"
        return ErrorCategory.TEST_SYNTAX, "Phát hiện SyntaxError / IndentationError trong file test"

    # 3. Kiểm tra ImportError / ModuleNotFoundError -> phân biệt lỗi symbol trong module mục tiêu vs ENVIRONMENT_ERROR
    import_match = _ANCHORED_IMPORT_ERR_RE.search(combined)
    if import_match:
        err_kind = import_match.group(1)
        err_detail = import_match.group(2).strip()
        if err_kind == "ImportError":
            from_mod_m = re.search(r"cannot import name\s+['\"][^'\"]+['\"]\s+from\s+['\"]([^'\"]+)['\"]", err_detail)
            if from_mod_m:
                imported_mod = from_mod_m.group(1).strip()
                target_stem = target_path.stem
                target_mod = infer_module_import_path(target_path)
                if (
                    imported_mod == target_stem
                    or imported_mod == target_mod
                    or imported_mod.endswith(f".{target_stem}")
                ):
                    return ErrorCategory.TEST_FAILURE, f"ImportError từ module mục tiêu: {err_detail}"
        return ErrorCategory.ENVIRONMENT_ERROR, f"{err_kind}: {err_detail}"

    # 4. Phân tích traceback theo từng section failure (cắt bỏ footer `=== short test summary info ===` / `warnings summary`)
    sections = _FAILURE_SECTION_SPLIT_RE.split(combined)
    raw_sections = [s for s in sections[1:] if s.strip()] if len(sections) > 1 else [combined]
    failure_sections: list[str] = []
    for raw_sec in raw_sections:
        cleaned_sec = _PYTEST_FOOTER_BANNER_RE.split(raw_sec, maxsplit=1)[0].strip()
        if cleaned_sec:
            failure_sections.append(cleaned_sec)

    classified_results: list[tuple[ErrorCategory, str | None]] = []
    for sec in failure_sections:
        res = _classify_single_traceback_section(sec, target_path, test_path)
        if res is not None:
            classified_results.append(res)

    if classified_results:
        for cat, det in classified_results:
            if cat in (ErrorCategory.SOURCE_ERROR, ErrorCategory.ENVIRONMENT_ERROR):
                return cat, det
        return classified_results[0]

    if exit_code in (2, 4):
        return ErrorCategory.COLLECTION_ERROR, f"Pytest không thể thu thập test (exit_code={exit_code})"

    if exit_code == 5:
        return ErrorCategory.TEST_FAILURE, "Không có hàm test nào được thu thập (exit_code=5)"

    return ErrorCategory.UNKNOWN_ERROR, f"Lỗi không xác định khi chạy pytest (exit_code={exit_code})"


def run_tests(
    target_file: Path | str,
    config: AitestConfig,
    *,
    test_file: Path | str | None = None,
    project_root: Path | str | None = None,
    enable_coverage: bool | None = None,
    enable_mutation: bool | None = None,
    timeout_sec: int | None = None,
    reporter: ProgressReporter | None = None,
) -> RunResult:
    """Thực thi bộ unit test cho `<target_file>`, thu thập chỉ số khách quan, coverage và mutation (FR-03)."""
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

    # Đếm số hàm test_* bằng AST (nếu file test hợp lệ cú pháp)
    test_count = 0
    try:
        t_analysis = analyze_test_file(resolved_test)
        test_count = t_analysis.test_count
    except SyntaxError:
        test_count = 0

    use_cov = config.coverage.enabled if enable_coverage is None else enable_coverage
    use_mut = config.mutation.enabled if enable_mutation is None else enable_mutation
    effective_timeout = timeout_sec if timeout_sec is not None else config.timeout_sec

    # Thiết lập PYTHONPATH gồm project_root và thư mục chứa file nguồn (FR-03)
    env = os.environ.copy()
    pythonpath_entries: list[str] = [
        str(root_dir),
        str(validated_target.resolve().parent),
    ]
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pythonpath_entries))

    tmp_cov_path: Path | None = None
    cmd: list[str] = [
        sys.executable,
        "-m",
        "pytest",
        str(resolved_test),
        "-o",
        "addopts=",
        "--tb=short",
        "-q",
    ]
    if use_cov:
        tmp_cov_fd, tmp_cov_name = tempfile.mkstemp(prefix=".aitest_cov_", suffix=".json")
        os.close(tmp_cov_fd)
        tmp_cov_path = Path(tmp_cov_name)
        cov_target_dir = str(validated_target.resolve().parent)
        cmd.extend(
            [
                f"--cov={cov_target_dir}",
                f"--cov-report=json:{tmp_cov_path}",
            ]
        )
        if config.coverage.branch:
            cmd.append("--cov-branch")
    else:
        cmd.extend(["-p", "no:cov"])

    start_ns = time.perf_counter_ns()
    timed_out = False
    stdout_str = ""
    stderr_str = ""
    exit_code = -1
    duration_ms = 0

    line_cov: float | None = None
    branch_cov: float | None = None
    missing_lines: list[int] = []
    executed_lines: list[int] = []
    passed = failed = skipped = errors = 0
    all_tests_passed = False
    pass_rate: float | None = None

    proc: subprocess.Popen[str] | None = None
    step_label = (
        f"Chạy pytest + line coverage cho '{resolved_test.name}'"
        if use_cov
        else f"Chạy pytest cho '{resolved_test.name}'"
    )
    try:
        with rep.step(step_label):
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(root_dir),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=(os.name != "nt"),
                )
                try:
                    stdout_str, stderr_str = proc.communicate(timeout=float(effective_timeout))
                    exit_code = proc.returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_process_tree(proc.pid)
                    try:
                        out_rem, err_rem = proc.communicate(timeout=3.0)
                        stdout_str = out_rem or ""
                        stderr_str = err_rem or ""
                    except Exception:
                        pass
                    exit_code = 124
            except BaseException:
                if proc is not None and proc.poll() is None:
                    _kill_process_tree(proc.pid)
                    try:
                        proc.communicate(timeout=1.5)
                    except Exception:
                        pass
                raise
            finally:
                duration_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))

        passed, failed, skipped, errors = (
            (0, 0, 0, 0)
            if timed_out
            else parse_pytest_summary(f"{stdout_str}\n{stderr_str}", exit_code)
        )

        total_executed = passed + failed
        pass_rate = round(passed / total_executed, 4) if total_executed > 0 else None
        all_tests_passed = (
            not timed_out
            and exit_code == 0
            and passed > 0
            and failed == 0
            and errors == 0
        )

        if use_cov and not timed_out and tmp_cov_path is not None:
            line_cov, branch_cov, missing_lines, executed_lines = _extract_target_file_coverage_full(
                tmp_cov_path,
                validated_target,
                include_branch=config.coverage.branch,
                project_root=root_dir,
            )
    finally:
        if tmp_cov_path is not None and tmp_cov_path.exists():
            try:
                tmp_cov_path.unlink()
            except OSError:
                pass

    error_cat = ErrorCategory.NONE
    error_detail: str | None = None
    if not all_tests_passed:
        error_cat, error_detail = classify_pytest_error(
            exit_code=exit_code,
            stdout=stdout_str,
            stderr=stderr_str,
            target_file=validated_target,
            test_file=resolved_test,
            timed_out=timed_out,
            tests_passed=passed,
        )

    # Chạy Mutation Testing khi và chỉ khi all_tests_passed == True (FR-03 & FR-07)
    mutation_res: MutationResult
    if not use_mut:
        mutation_res = MutationResult(
            mutation_status="disabled",
            mutation_available=False,
            mutation_unavailable_reason="Mutation testing bị tắt qua cấu hình hoặc cờ --no-mutation",
        )
    elif not all_tests_passed:
        mutation_res = MutationResult(
            mutation_status="disabled",
            mutation_available=False,
            mutation_unavailable_reason="Không chạy mutation testing vì bộ test hiện tại chưa pass 100%",
        )
    else:
        mutation_res = run_mutation_testing(
            target_file=validated_target,
            test_file=resolved_test,
            config=config,
            project_root=root_dir,
            executed_lines=(set(executed_lines) if executed_lines else None),
            missing_lines=(set(missing_lines) if use_cov and not timed_out else None),
            reporter=rep,
        )

    return RunResult(
        target_file=str(target_file),
        test_file=str(resolved_test),
        exit_code=exit_code,
        stdout=stdout_str,
        stderr=stderr_str,
        duration_ms=duration_ms,
        all_tests_passed=all_tests_passed,
        tests_passed=passed,
        tests_failed=failed,
        tests_skipped=skipped,
        errors=errors,
        pass_rate=pass_rate,
        line_coverage_pct=line_cov,
        branch_coverage_pct=branch_cov,
        missing_lines=missing_lines,
        executed_lines=executed_lines,
        test_count=test_count,
        error_category=error_cat,
        error_detail=error_detail,
        mutation=mutation_res,
    )
