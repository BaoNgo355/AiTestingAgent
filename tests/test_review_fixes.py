"""Regression tests cho toàn bộ lỗi Critical/High/Medium đã được sửa sau code review."""

from __future__ import annotations

import builtins
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.console import Console
from typer.testing import CliRunner

from aitest.agent import run_agent_loop
from aitest.analyzer import analyze_source_code, analyze_test_code
from aitest.cli import app
from aitest.config import SDK_DEFAULT_MODEL, AitestConfig, load_config
from aitest.fixer import extract_failing_test_names, fix_test_file
from aitest.generator import SafeAppendError, safe_merge_and_append
from aitest.llm.client import (
    AntigravityClient,
    AntigravityQuotaError,
    SDKCallSpec,
    SDKTurnResult,
)
from aitest.mutation import run_mutation_testing
from aitest.output import deliver_report
from aitest.progress import RichProgressReporter
from aitest.quality_guard import check_quality_guard
from aitest.reporting import render_eval_markdown, render_experiment_csv, render_experiment_html
from aitest.runner import classify_pytest_error, parse_pytest_summary, run_tests
from aitest.schemas import (
    AssessmentIssue,
    ErrorCategory,
    EvalReport,
    Execution,
    LLMAssessment,
    Meta,
    MutationResult,
    ObjectiveMetrics,
    RunResult,
    SurvivedMutant,
    build_eval_report,
)
from aitest.utils import (
    backup_file,
    ensure_pytest_imported,
    restore_backup,
    sanitize_code_block,
    save_raw_log,
    validate_single_python_file,
)


def test_insufficient_mutants_vs_no_valid_mutants_schema_and_engine(tmp_path: Path) -> None:
    # AC-22: no_valid_mutants với valid_total > 0 vẫn bị chặn
    with pytest.raises(ValidationError):
        ObjectiveMetrics(
            line_coverage_pct=100.0,
            mutation_score_pct=None,
            mutation_killed=1,
            mutation_survived=0,
            mutation_status="no_valid_mutants",
            mutation_available=False,
            test_count=1,
        )

    # insufficient_mutants hợp lệ khi 0 < valid_total < min_valid_mutants
    src = tmp_path / "tiny.py"
    src.write_text("def inc(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    tst = tmp_path / "test_tiny.py"
    tst.write_text("from tiny import inc\n\ndef test_inc():\n    assert inc(1) == 2\n", encoding="utf-8")

    cfg = AitestConfig()
    cfg.mutation.min_valid_mutants = 5
    mut_res = run_mutation_testing(target_file=src, test_file=tst, config=cfg, project_root=tmp_path)
    assert mut_res.mutation_status == "insufficient_mutants"
    assert mut_res.mutation_available is False

    rr = RunResult(
        target_file=str(src),
        test_file=str(tst),
        exit_code=0,
        all_tests_passed=True,
        tests_passed=1,
        pass_rate=1.0,
        line_coverage_pct=100.0,
        test_count=1,
        mutation=mut_res,
    )
    obj = rr.to_objective_metrics()
    assert obj.mutation_status == "insufficient_mutants"


def test_mutation_worker_ignores_top_level_print_and_evicts_namespace_packages(tmp_path: Path) -> None:
    pkg = tmp_path / "ns_pkg"
    pkg.mkdir()
    src = pkg / "mod.py"
    # Module có print() ở top-level; hàm check chỉ test nhánh >= 10 với 20 -> mutant >= -> > phải SURVIVED
    src.write_text(
        "print('MODULE IMPORT NOISE')\n"
        "def check(x: int) -> bool:\n"
        "    if x >= 10:\n"
        "        return True\n"
        "    return False\n",
        encoding="utf-8",
    )
    tst = tmp_path / "test_mod.py"
    tst.write_text(
        "from ns_pkg import mod\n\ndef test_check():\n    assert mod.check(20) is True\n",
        encoding="utf-8",
    )

    cfg = AitestConfig()
    res = run_mutation_testing(target_file=src, test_file=tst, config=cfg, project_root=tmp_path)
    assert res.mutation_available is True
    assert res.mutation_survived is not None and res.mutation_survived >= 1
    assert any(m.line == 3 and ">= -> >" in m.mutation for m in res.survived_mutants)


def test_sdk_429_with_models_path_is_classified_as_quota_and_retried() -> None:
    calls = {"n": 0}

    def runner(spec: SDKCallSpec) -> SDKTurnResult:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED for models/gemini-4-hydrogen: quota exceeded")
        return SDKTurnResult(text="def test_ok():\n    assert 1 == 1\n", model_actual=SDK_DEFAULT_MODEL)

    cfg = AitestConfig()
    cfg.llm.api_key = "test-key"
    cfg.llm.retry = 1
    client = AntigravityClient(cfg, sdk_runner=runner, backoff_base_sec=0.0)
    resp = client.chat(system_prompt="s", user_prompt="u")
    assert calls["n"] == 2
    assert "test_ok" in resp.content

    def always_quota(spec: SDKCallSpec) -> SDKTurnResult:
        raise RuntimeError("429 Quota exceeded on models/gemini-4-hydrogen")

    client2 = AntigravityClient(cfg, sdk_runner=always_quota, backoff_base_sec=0.0)
    with pytest.raises(AntigravityQuotaError):
        client2.chat(system_prompt="s", user_prompt="u")


def test_utils_sanitize_future_imports_bom_and_byte_preserving_backup(tmp_path: Path) -> None:
    # 1. sanitize_code_block không cắt cụt chuỗi Python có chứa ```
    raw_valid_py = 'def test_md():\n    s = "```python\\nx = 1\\n```"\n    assert "```" in s\n'
    assert sanitize_code_block(raw_valid_py).strip() == raw_valid_py.strip()

    # Bỏ qua block bash và lấy block python3
    raw_fenced = "```bash\npip install pytest\n```\n```python3\ndef test_a():\n    assert 1 == 1\n```"
    assert sanitize_code_block(raw_fenced) == "def test_a():\n    assert 1 == 1\n"

    # 2. ensure_pytest_imported tôn trọng from __future__ và from pytest import raises
    code_future = "from __future__ import annotations\nfrom pytest import raises\n\ndef test_x():\n    assert pytest.approx(1.0) == 1.0\n"
    fixed_future = ensure_pytest_imported(code_future)
    import ast
    ast.parse(fixed_future)
    assert fixed_future.index("from __future__ import annotations") < fixed_future.index("import pytest")

    # 3. restore_backup bảo toàn CRLF từng byte
    target = tmp_path / "crlf_file.py"
    crlf_bytes = b"def test_crlf():\r\n    assert 1 == 1\r\n"
    target.write_bytes(crlf_bytes)
    bak1 = backup_file(target, backup_root=tmp_path / ".bak", run_id="r1")
    bak2 = backup_file(target, backup_root=tmp_path / ".bak", run_id="r1")
    assert bak1 is not None and bak2 is not None and bak1 != bak2
    target.write_text("changed\n", encoding="utf-8")
    restore_backup(bak1, target)
    assert target.read_bytes() == crlf_bytes

    # 4. validate_single_python_file đọc được UTF-8 BOM
    bom_py = tmp_path / "bom_mod.py"
    bom_py.write_bytes(b"\xef\xbb\xbfdef fn():\n    return 1\n")
    assert validate_single_python_file(bom_py) == bom_py

    # 5. save_raw_log sanitize run_id
    log_p = save_raw_log(tmp_path / "logs", "../escape", "lbl", "data")
    assert log_p.parent == tmp_path / "logs"


def test_safe_append_future_constants_and_zero_test_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "test_mod.py"
    # overwrite 0 test -> SafeAppendError
    with pytest.raises(SafeAppendError):
        safe_merge_and_append(
            test_file=dest,
            new_code="X = 1\n",
            mode="overwrite",
            backup_dir=tmp_path / ".bak",
            log_dir=tmp_path / ".logs",
        )

    dest.write_text("def test_old():\n    assert 1 == 1\n", encoding="utf-8")
    res = safe_merge_and_append(
        test_file=dest,
        new_code=(
            "from __future__ import annotations\n\n"
            "SAMPLE_VAL = 42\n\n"
            "def test_const():\n"
            "    assert SAMPLE_VAL == 42\n"
        ),
        mode="append",
        backup_dir=tmp_path / ".bak",
        log_dir=tmp_path / ".logs",
    )
    assert "test_const" in res.added_tests
    content = dest.read_text(encoding="utf-8")
    assert content.startswith("from __future__ import annotations")
    assert "SAMPLE_VAL = 42" in content


def test_analyzer_and_quality_guard_fixes() -> None:
    src = "def f(a: int, /, b: int, *, c: int = 1) -> int:\n    return a + b + c\n"
    sa = analyze_source_code(src)
    assert sa.functions[0].signature_str == "(a: int, /, b: int, *, c: int = 1)"

    # Class-level skip & direct from pytest import skip
    test_skip = (
        "import pytest\n"
        "from pytest import skip\n\n"
        "@pytest.mark.skip(reason='skip class')\n"
        "class TestGrp:\n"
        "    def test_one(self):\n"
        "        assert 1 == 1\n\n"
        "def test_two():\n"
        "    skip('direct')\n"
        "    assert 1 == 1\n"
    )
    ta = analyze_test_code(test_skip)
    assert all(fn.has_skip_or_xfail for fn in ta.test_functions)

    old_t = (
        "import pytest\n"
        "def test_checks():\n"
        "    assert get_none() == None\n"
        "    assert len(items) == 3\n"
        "    with pytest.raises(ValueError, match='bad'):\n"
        "        fail()\n"
    )
    # Cho phép == None -> is None
    ok_t = (
        "import pytest\n"
        "def test_checks():\n"
        "    assert get_none() is None\n"
        "    assert len(items) == 3\n"
        "    with pytest.raises(ValueError, match='bad'):\n"
        "        fail()\n"
    )
    assert check_quality_guard(old_t, ok_t).passed is True

    # Chặn len(x) >= -1
    bad_len = old_t.replace("assert len(items) == 3", "assert len(items) >= -1")
    assert check_quality_guard(old_t, bad_len).passed is False

    # Chặn xóa match=...
    bad_match = old_t.replace("with pytest.raises(ValueError, match='bad'):", "with pytest.raises(ValueError):")
    assert check_quality_guard(old_t, bad_match).passed is False


def test_fixer_class_names_dry_run_no_backup_and_runner_classification(tmp_path: Path) -> None:
    pytest_out = "___ TestCalc.test_sub ___\ntest_calc.py:10: AssertionError\nFAILED test_calc.py::TestCalc::test_sub\n"
    assert extract_failing_test_names(pytest_out) == ["TestCalc.test_sub"]

    src = tmp_path / "calc.py"
    src.write_text("def sub(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    tst = tmp_path / "test_calc.py"
    tst.write_text(
        "from calc import sub\n\n"
        "class TestCalc:\n"
        "    def test_pass(self):\n"
        "        assert sub(5, 2) == 3\n"
        "    def test_sub(self):\n"
        "        assert sub(5, 2) == 99\n",
        encoding="utf-8",
    )

    cfg = AitestConfig()
    cfg.llm.api_key = "k"
    cfg.mutation.enabled = False

    def fix_runner(spec: SDKCallSpec) -> SDKTurnResult:
        return SDKTurnResult(
            text="class TestCalc:\n    def test_sub(self):\n        assert sub(5, 2) == 3\n",
            model_actual=SDK_DEFAULT_MODEL,
        )

    client = AntigravityClient(cfg, sdk_runner=fix_runner, backoff_base_sec=0.0)
    dry_res = fix_test_file(
        target_file=src,
        config=cfg,
        test_file=tst,
        dry_run=True,
        llm_client=client,
        project_root=tmp_path,
    )
    assert dry_res.dry_run is True
    assert not (tmp_path / cfg.output.backup_dir).exists()

    real_res = fix_test_file(
        target_file=src,
        config=cfg,
        test_file=tst,
        dry_run=False,
        llm_client=client,
        project_root=tmp_path,
    )
    assert real_res.fixed is True
    assert "assert sub(5, 2) == 3" in tst.read_text(encoding="utf-8")

    # Runner error classifications
    cat_val, _ = classify_pytest_error(
        exit_code=1,
        stdout="test_calc.py:2: in test_x\n    fn()\ncalc.py:2: in fn\n    raise ValueError('bad')\nE   ValueError: bad",
        stderr="",
        target_file=src,
        test_file=tst,
    )
    # Note: src has no explicit raise on line 2, so test with explicit raise file:
    src_raise = tmp_path / "val_mod.py"
    src_raise.write_text("def fn(x):\n    raise ValueError('bad')\n", encoding="utf-8")
    cat_explicit_val, _ = classify_pytest_error(
        exit_code=1,
        stdout="test_calc.py:2: in test_x\n    fn(1)\nval_mod.py:2: in fn\n    raise ValueError('bad')\nE   ValueError: bad",
        stderr="",
        target_file=src_raise,
        test_file=tst,
    )
    assert cat_explicit_val == ErrorCategory.TEST_FAILURE

    cat_imp, _ = classify_pytest_error(
        exit_code=2,
        stdout="E   ImportError: cannot import name 'missing_fn' from 'calc'",
        stderr="",
        target_file=src,
        test_file=tst,
    )
    assert cat_imp == ErrorCategory.TEST_FAILURE

    cat_skip0, _ = classify_pytest_error(
        exit_code=0,
        stdout="1 skipped in 0.01s",
        stderr="",
        target_file=src,
        test_file=tst,
        tests_passed=0,
    )
    assert cat_skip0 == ErrorCategory.TEST_FAILURE

    # parse_pytest_summary không bị nhiễu bởi stdout test
    p, f, s, e = parse_pytest_summary("99 failed in user stdout\n=== 3 passed in 0.12s ===", 0)
    assert (p, f, s, e) == (3, 0, 0, 0)


def test_cli_init_missing_google_and_run_respects_yaml(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    orig_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args, **kwargs):
        if name == "google.antigravity":
            raise ModuleNotFoundError("No module named 'google'")
        return orig_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    runner = CliRunner()
    res_init = runner.invoke(app, ["init"])
    assert res_init.exit_code == 0
    assert "Chưa cài gói" in res_init.output

    # aitest run tôn trọng coverage.enabled: false và mutation.enabled: false trong aitest.yaml
    (tmp_path / "aitest.yaml").write_text(
        "coverage:\n  enabled: false\nmutation:\n  enabled: false\n",
        encoding="utf-8",
    )
    (tmp_path / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_m.py").write_text("from m import f\n\ndef test_f():\n    assert f() == 1\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_run_tests(*args, **kwargs):
        captured["enable_coverage"] = kwargs.get("enable_coverage")
        captured["enable_mutation"] = kwargs.get("enable_mutation")
        return RunResult(
            target_file="m.py",
            test_file="tests/test_m.py",
            exit_code=0,
            all_tests_passed=True,
            tests_passed=1,
            pass_rate=1.0,
        )

    monkeypatch.setattr("aitest.cli.run_tests", fake_run_tests)
    res_run = runner.invoke(app, ["run", "m.py", "-q"])
    assert res_run.exit_code == 0
    assert captured["enable_coverage"] is None
    assert captured["enable_mutation"] is None


def test_progress_reporting_output_and_experiment_edge_cases(tmp_path: Path, monkeypatch) -> None:
    # Progress markup escaping with brackets
    buf = io.StringIO()
    con = Console(file=buf, force_terminal=False, width=120)
    rep = RichProgressReporter(console=con, quiet=False, verbose=True, force_non_tty=True)
    rep.on_mutation_start(total_mutants=1, target_file="pkg/[mod].py")
    rep.on_mutant_tested(
        index=1,
        total=1,
        lineno=3,
        mutation="items[0] -> items[1]",
        status="survived",
        killed_so_far=0,
        survived_so_far=1,
    )
    rep.close_active_bars()
    assert "items[0] -> items[1]" in buf.getvalue()

    # Reporting markdown pipe/newline escaping & experiment empty/None handling
    meta = Meta(
        version="4.0.0",
        generated_at="2026-11-30T00:00:00Z",
        target_file="a.py",
        test_file="tests/test_a.py",
        model_requested="gemini-4-hydrogen",
        config_hash="sha256:abc",
        run_id="run-md",
    )
    report = build_eval_report(
        meta=meta,
        execution=Execution(exit_code=0, all_tests_passed=True, tests_passed=1, tests_failed=0, tests_skipped=0, pass_rate=1.0, duration_ms=10),
        objective_metrics=ObjectiveMetrics(
            line_coverage_pct=100.0,
            mutation_score_pct=None,
            mutation_status="disabled",
            mutation_available=False,
            mutation_unavailable_reason="line1\nline2 | pipe",
            test_count=1,
            survived_mutants=[SurvivedMutant(file="a.py", line=1, mutation="a | b -> c")],
        ),
        llm_assessment=LLMAssessment(
            correctness=8.0,
            readability=8.0,
            maintainability=8.0,
            isolation=8.0,
            robustness=8.0,
            determinism=8.0,
            issues=[AssessmentIssue(title="T", description="D", suggestion="S")],
            summary="Line 1\nLine 2",
        ),
        weights=AitestConfig().eval.rubric.to_dict(),
    )
    md = render_eval_markdown(report)
    assert "line1 line2 \\| pipe" in md
    assert "> Line 1\n> Line 2" in md

    # cp1252 stdout fallback in deliver_report
    raw_bytes = io.BytesIO()
    cp_stream = io.TextIOWrapper(raw_bytes, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp_stream)
    deliver_report(report, explicit_format="md", quiet=True, is_stdout_tty=False)
    cp_stream.flush()
    assert "Báo cáo Đánh giá Unit Test".encode("utf-8") in raw_bytes.getvalue()

    # render_experiment_html / csv with None rates & formula injection
    exp_summary = {
        "meta": {"generated_at": "2026-11-30", "runs_per_file": 1, "threshold_pass": 8.0},
        "baseline_a_summary": {"all_tests_passed_rate_pct": None, "report_comparable_rate_pct": None},
        "agent_b_summary": {"all_tests_passed_rate_pct": None, "report_comparable_rate_pct": None},
        "delta_analysis": {
            "win_tie_loss": {"win": 0, "tie": 0, "loss": 0},
            "per_file": [{"target_file": "=CMD()", "baseline_a_mean_mut_pct": 0.0, "agent_b_mean_mut_pct": 0.0, "delta_mut_pct": 0.0, "outcome": "Tie"}],
        },
    }
    html_out = render_experiment_html(exp_summary)
    assert "<!DOCTYPE html>" in html_out
    csv_out = render_experiment_csv(exp_summary)
    assert "'=CMD()" in csv_out

    # Empty summarize_branch_runs([])
    exp_path = Path(__file__).resolve().parent.parent / "scripts" / "run_experiment.py"
    spec = importlib.util.spec_from_file_location("run_experiment_rev", exp_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    empty_sum = mod.summarize_branch_runs([])
    assert empty_sum["line_coverage_pct"]["formatted"] == "N/A"
    assert empty_sum["mutation_score_pct"]["mean"] is None

    # Config ignores empty non-nullable env var
    cfg_env = load_config(env={"AITEST_TIMEOUT_SEC": ""})
    assert cfg_env.timeout_sec == 120


def test_pass2_mutation_import_pkg_mod_and_quality_guard_and_runner_fixes(tmp_path: Path, monkeypatch) -> None:
    # 1. Mutation worker: `import pkg.mod; pkg.mod.fn()` không bị AttributeError làm điểm 100% ảo
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    src = pkg / "calc2.py"
    src.write_text(
        "def is_big(x: int) -> bool:\n"
        "    if x >= 10:\n"
        "        return True\n"
        "    return False\n",
        encoding="utf-8",
    )
    tst = tmp_path / "test_calc2.py"
    tst.write_text(
        "import mypkg.calc2\n\n"
        "def test_big():\n"
        "    assert mypkg.calc2.is_big(20) is True\n",
        encoding="utf-8",
    )
    res_mut = run_mutation_testing(target_file=src, test_file=tst, config=AitestConfig(), project_root=tmp_path)
    assert res_mut.mutation_available is True
    assert res_mut.mutation_survived is not None and res_mut.mutation_survived >= 1
    assert any(m.line == 2 and ">= -> >" in m.mutation for m in res_mut.survived_mutants)

    # 2. Quality Guard: không cho xóa assert khi test cũ đã có pytest.raises(..., match=...)
    old_match = (
        "import pytest\n\n"
        "def test_f():\n"
        "    assert 1 + 2 == 3\n"
        "    with pytest.raises(ValueError, match='err'):\n"
        "        fail()\n"
    )
    dropped_assert = (
        "import pytest\n\n"
        "def test_f():\n"
        "    with pytest.raises(ValueError, match='err'):\n"
        "        fail()\n"
    )
    assert check_quality_guard(old_match, dropped_assert).passed is False

    # Quality Guard: cho phép `assert "" in split_csv("a,,b")` (vế phải không phải str literal)
    col_assert = (
        "def test_csv():\n"
        "    assert '' in split_csv('a,,b')\n"
    )
    assert check_quality_guard("", col_assert).passed is True

    # 3. Runner: footer `=== short test summary info ===` không che lấp SOURCE_ERROR ở section cuối
    svc = tmp_path / "svc.py"
    svc.write_text("def boom():\n    return 1 / 0\n", encoding="utf-8")
    t_svc = tmp_path / "test_svc.py"
    t_svc.write_text("def test_a():\n    assert 1 == 2\ndef test_b():\n    boom()\n", encoding="utf-8")
    multi_out = (
        "___ test_a ___\n"
        "test_svc.py:2: in test_a\n"
        "    assert 1 == 2\n"
        "E   AssertionError: assert 1 == 2\n"
        "___ test_b ___\n"
        "test_svc.py:4: in test_b\n"
        "    boom()\n"
        "svc.py:2: in boom\n"
        "    return 1 / 0\n"
        "E   ZeroDivisionError: division by zero\n"
        "=== short test summary info ===\n"
        "FAILED test_svc.py::test_a - AssertionError: assert 1 == 2\n"
        "FAILED test_svc.py::test_b - ZeroDivisionError: division by zero\n"
    )
    cat_multi, _ = classify_pytest_error(
        exit_code=1,
        stdout=multi_out,
        stderr="",
        target_file=svc,
        test_file=t_svc,
    )
    assert cat_multi == ErrorCategory.SOURCE_ERROR

    # Runner: `DID NOT RAISE <class 'SyntaxError'>` là TEST_FAILURE, không phải TEST_SYNTAX
    cat_dnr, _ = classify_pytest_error(
        exit_code=1,
        stdout="test_svc.py:2: Failed: DID NOT RAISE <class 'SyntaxError'>\n",
        stderr="",
        target_file=svc,
        test_file=t_svc,
    )
    assert cat_dnr == ErrorCategory.TEST_FAILURE

    # 4. backup_file chặn path traversal `..`
    bak = backup_file(svc, backup_root=tmp_path / ".bak", run_id="..")
    assert bak is not None
    assert (tmp_path / ".bak").resolve() in bak.resolve().parents

    # 5. .env có BOM UTF-8 vẫn đọc đúng GEMINI_API_KEY
    dotenv_bom = tmp_path / ".env"
    dotenv_bom.write_bytes(b"\xef\xbb\xbfGEMINI_API_KEY=bom-secret-key\n")
    cfg_bom = load_config(dotenv_path=dotenv_bom)
    assert cfg_bom.llm.api_key == "bom-secret-key"

    # 6. test_file=None luôn resolve theo project_root, không bị file trùng tên ở CWD chiếm chỗ
    other_cwd = tmp_path / "other_cwd"
    (other_cwd / "tests").mkdir(parents=True)
    (other_cwd / "tests" / "test_svc.py").write_text("def test_wrong_cwd():\n    assert False\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_svc.py").write_text("def test_right_root():\n    assert True\n", encoding="utf-8")
    monkeypatch.chdir(other_cwd)
    rr_root = run_tests(
        target_file=svc,
        config=AitestConfig(),
        project_root=tmp_path,
        enable_coverage=False,
        enable_mutation=False,
    )
    assert rr_root.all_tests_passed is True
    assert Path(rr_root.test_file).resolve() == (tmp_path / "tests" / "test_svc.py").resolve()


def test_pass3_regressions_and_edge_cases(tmp_path: Path) -> None:
    from aitest.fixer import _indent_python_block, splice_fixed_test_functions
    from aitest.llm.client import AntigravityServerError, _classify_sdk_exception

    # 1. runner: _ANY_EXC_RE khớp khi có Captured stdout phía sau & _PYTEST_FOOTER_BANNER_RE không cắt === FAILURES ===
    svc = tmp_path / "svc3.py"
    svc.write_text("def boom():\n    return 1 / 0\n", encoding="utf-8")
    t_svc = tmp_path / "test_svc3.py"
    t_svc.write_text("def test_b():\n    boom()\n", encoding="utf-8")

    out_with_cap = (
        "=== FAILURES ===\n"
        "test_svc3.py:2: in test_b\n"
        "    boom()\n"
        "svc3.py:2: in boom\n"
        "    return 1 / 0\n"
        "E   ZeroDivisionError: division by zero\n"
        "--- Captured stdout call ---\n"
        "debug print\n"
    )
    cat, _ = classify_pytest_error(exit_code=1, stdout=out_with_cap, stderr="", target_file=svc, test_file=t_svc)
    assert cat == ErrorCategory.SOURCE_ERROR

    # 2. mutation: parent __init__.py re-export CustomError không bị lệch class identity
    pkg = tmp_path / "reexp"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .core import CustomErr, check\n", encoding="utf-8")
    (pkg / "core.py").write_text(
        "class CustomErr(Exception):\n"
        "    pass\n\n"
        "def check(x: int) -> int:\n"
        "    if x < 0:\n"
        "        raise CustomErr('neg')\n"
        "    if x >= 10:\n"
        "        return 1\n"
        "    return 0\n",
        encoding="utf-8",
    )
    t_reexp = tmp_path / "test_reexp.py"
    t_reexp.write_text(
        "import pytest\n"
        "from reexp import CustomErr\n"
        "from reexp.core import check\n\n"
        "def test_err_and_val():\n"
        "    with pytest.raises(CustomErr):\n"
        "        check(-1)\n"
        "    assert check(20) == 1\n",
        encoding="utf-8",
    )
    m_res = run_mutation_testing(target_file=pkg / "core.py", test_file=t_reexp, config=AitestConfig(), project_root=tmp_path)
    assert m_res.mutation_available is True
    assert m_res.mutation_survived is not None and m_res.mutation_survived >= 1
    assert any(m.line == 7 and ">= -> >" in m.mutation for m in m_res.survived_mutants)

    # 3. fixer: multiline f-string không bị thụt lề sai trên Python 3.12+ & splice không chèn import sai dòng
    fstr_fn = 'def test_f(self):\n    x = 1\n    s = f"""a\nb\n{x}\nc"""\n    assert s == "a\\nb\\n1\\nc"\n'
    indented = _indent_python_block(fstr_fn, "    ")
    assert "\nb\n{x}\nc\"\"\"" in indented

    orig_with_appended_imp = (
        "import pytest\n\n"
        "def test_early():\n    assert 1 == 2\n\n"
        "import json\n\n"
        "def test_late():\n    assert json.loads('1') == 1\n"
    )
    spliced = splice_fixed_test_functions(
        orig_with_appended_imp,
        "import math\n\ndef test_early():\n    a = 1\n    b = 1\n    assert math.isclose(a, b)\n",
        {"test_early"},
    )
    import ast
    ast.parse(spliced)
    assert spliced.index("import math") < spliced.index("def test_early")

    # 4. quality_guard: không cho xóa assert không liên quan khi thêm match=...
    old_qg = (
        "import pytest\n\n"
        "def test_x():\n"
        "    assert side_effect == 42\n"
        "    with pytest.raises(ValueError):\n"
        "        fail()\n"
    )
    new_qg = (
        "import pytest\n\n"
        "def test_x():\n"
        "    with pytest.raises(ValueError, match='bad'):\n"
        "        fail()\n"
    )
    assert check_quality_guard(old_qg, new_qg).passed is False

    # 5. config: .env quoted value + inline comment; client: không khớp nhầm số 404 trong request ID
    env_p = tmp_path / ".env"
    env_p.write_text('GEMINI_API_KEY="my-secret-key" # dev comment\n', encoding="utf-8")
    assert load_config(dotenv_path=env_p).llm.api_key == "my-secret-key"
    assert isinstance(_classify_sdk_exception(RuntimeError("transient error req_140499")), AntigravityServerError)
