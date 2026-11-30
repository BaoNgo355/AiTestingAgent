"""Các hàm tiện ích cốt lõi của aitest: backup, atomic write, code sanitizer, hash, UUID, timestamp."""

from __future__ import annotations

import ast
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

SINGLE_PY_FILE_ERROR_MSG = "MVP chỉ hỗ trợ một file Python (.py) đơn lẻ"

_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,})([a-zA-Z0-9_+-]*)\s*$")
_PYTHON_FENCE_TAGS = frozenset({"python", "py", "python3"})


def kill_process_tree(pid: int) -> None:
    """Hủy toàn bộ cây tiến trình con khi subprocess vượt quá timeout hoặc bị ngắt."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def generate_run_id() -> str:
    """Sinh UUID4 định danh duy nhất cho mỗi phiên chạy."""
    return str(uuid.uuid4())


def utc_now_iso() -> str:
    """Trả về chuỗi thời gian UTC theo chuẩn ISO 8601 (ví dụ: 2026-11-21T04:45:00Z)."""
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def compute_config_hash(config: BaseModel | dict[str, Any]) -> str:
    """Tính mã băm SHA-256 chuẩn hóa của cấu hình."""
    if isinstance(config, BaseModel):
        if hasattr(config, "safe_dump"):
            data = config.safe_dump()
        else:
            data = config.model_dump()
    else:
        data = dict(config)

    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def compute_file_hash(file_path: Path | str) -> str:
    """Tính mã băm SHA-256 của một file trên đĩa."""
    path = Path(file_path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Tách các khối markdown fence theo từng dòng, tôn trọng số lượng backtick mở/đóng."""
    blocks: list[tuple[str, str]] = []
    lines = text.splitlines()
    in_block = False
    open_ticks = 0
    open_tag = ""
    buf: list[str] = []

    for line in lines:
        if not in_block:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                in_block = True
                open_ticks = len(m.group(1))
                open_tag = m.group(2).strip().lower()
                buf = []
        else:
            stripped = line.strip()
            if stripped.startswith("`") and set(stripped) == {"`"} and len(stripped) >= open_ticks:
                blocks.append((open_tag, "\n".join(buf)))
                in_block = False
                open_ticks = 0
                open_tag = ""
                buf = []
            else:
                buf.append(line)

    if in_block and buf:
        blocks.append((open_tag, "\n".join(buf)))
    return blocks


def sanitize_code_block(raw_text: str) -> str:
    """Làm sạch đầu ra từ LLM để lấy mã nguồn Python thuần túy (AC-04, NFR-08).

    - Nếu chuỗi là mã Python hợp lệ (không mở đầu bằng markdown fence), giữ nguyên
      để tránh regex cắt cụt chuỗi literal có chứa ```` ``` ```` bên trong.
    - Nếu chuỗi chứa các khối markdown fence, ưu tiên trích xuất các khối ``python``/``py``/``python3``;
      nếu chỉ có khối không gắn nhãn, giữ các khối Python hợp lệ và bỏ qua khối ngôn ngữ khác.
    """
    if not raw_text or not raw_text.strip():
        return ""

    text = raw_text.strip()

    # Nếu bản thân text không bắt đầu bằng fence và parse được thành Python hợp lệ -> giữ nguyên
    if not text.startswith("```"):
        try:
            ast.parse(text)
            return text + "\n"
        except SyntaxError:
            pass

    # Trường hợp 1: Tách các khối fence theo dòng
    blocks = _extract_fenced_blocks(text)
    if blocks:
        py_tagged = [body.strip() for tag, body in blocks if tag in _PYTHON_FENCE_TAGS and body.strip()]
        if py_tagged:
            return "\n\n".join(py_tagged) + "\n"

        untagged = [body.strip() for tag, body in blocks if tag == "" and body.strip()]
        if untagged:
            valid_untagged: list[str] = []
            for blk in untagged:
                try:
                    ast.parse(blk)
                    valid_untagged.append(blk)
                except SyntaxError:
                    pass
            chosen = valid_untagged if valid_untagged else untagged
            return "\n\n".join(chosen) + "\n"

    # Trường hợp 2: Có dòng ``` ở đầu hoặc cuối (ví dụ thiếu newline hoặc đóng không khớp)
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]

    result = "\n".join(lines).strip()
    return (result + "\n") if result else ""


def atomic_write_text(
    target_path: Path | str,
    content: str,
    *,
    encoding: str = "utf-8",
    verify_python_ast: bool = False,
) -> Path:
    """Ghi nội dung vào file theo cơ chế Atomic Write (NFR-12).

    1. Nếu `verify_python_ast=True`, kiểm tra `ast.parse(content)` trước khi chạm vào đĩa.
    2. Ghi ra một file tạm nằm cùng thư mục với `target_path`.
    3. Flush + fsync dữ liệu xuống đĩa.
    4. Dùng `os.replace()` để thay thế nguyên tử.
    """
    if verify_python_ast:
        ast.parse(content, filename=str(target_path))

    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        fobj = os.fdopen(fd, "w", encoding=encoding, newline="\n")
        fd_owned = False
        with fobj as tmp_file:
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(dest))
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


def atomic_write_bytes(target_path: Path | str, data: bytes) -> Path:
    """Ghi dữ liệu nhị phân nguyên tử (bảo toàn 100% byte gốc như CRLF/BOM)."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        fobj = os.fdopen(fd, "wb")
        fd_owned = False
        with fobj as tmp_file:
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(dest))
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


def backup_file(
    file_path: Path | str,
    backup_root: Path | str = ".aitest_backup",
    run_id: str | None = None,
    subdir: str | None = None,
) -> Path | None:
    """Sao lưu file hiện có vào `.aitest_backup/<run_id>/[subdir/]<filename>.bak`.

    Trả về đường dẫn file backup, hoặc `None` nếu `file_path` chưa tồn tại.
    """
    src = Path(file_path)
    if not src.is_file():
        return None

    raw_run_id = run_id or generate_run_id()
    effective_run_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_run_id).strip("_") or "run"
    dest_dir = Path(backup_root) / effective_run_id
    if subdir:
        safe_subdir = re.sub(r"[^a-zA-Z0-9_-]+", "_", subdir).strip("_") or "sub"
        dest_dir = dest_dir / safe_subdir
    dest_dir.mkdir(parents=True, exist_ok=True)

    backup_path = dest_dir / f"{src.name}.bak"
    counter = 2
    while backup_path.exists():
        backup_path = dest_dir / f"{src.name}.{counter}.bak"
        counter += 1
    shutil.copy2(str(src), str(backup_path))
    return backup_path


def restore_backup(backup_path: Path | str, target_path: Path | str) -> Path:
    """Khôi phục file từ bản backup bằng cơ chế Atomic Write (bảo toàn byte gốc)."""
    b_path = Path(backup_path)
    if not b_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file backup: {b_path}")
    data = b_path.read_bytes()
    return atomic_write_bytes(target_path, data)


def save_raw_log(
    log_dir: Path | str,
    run_id: str,
    label: str,
    content: str,
) -> Path:
    """Lưu raw response từ LLM hoặc thông tin lỗi vào `.aitest_logs/` (NFR-10)."""
    base = Path(log_dir)
    base.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^a-zA-Z0-9_.-]+", "_", label).strip("_") or "log"
    safe_run = re.sub(r"[^a-zA-Z0-9_-]+", "_", (run_id or "")[:8]).strip("_") or "run"
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    file_path = base / f"{timestamp}_{safe_run}_{safe_label}.log"
    atomic_write_text(file_path, content)
    return file_path


def discover_project_root(start_path: Path | str | None = None) -> Path:
    """Tìm thư mục gốc của dự án (nơi chứa `aitest.yaml`, `pyproject.toml` hoặc `.git`).

    Giúp người dùng dù đứng trong thư mục con (như `examples/`) vẫn tự động dùng chung
    `tests/`, `.aitest_logs/`, `.aitest_backup/` ở thư mục gốc dự án.
    """
    curr = Path(start_path).resolve() if start_path else Path.cwd().resolve()
    if curr.is_file():
        curr = curr.parent

    for directory in (curr, *curr.parents):
        if (
            (directory / "aitest.yaml").is_file()
            or (directory / "pyproject.toml").is_file()
            or (directory / ".git").exists()
        ):
            return directory
    return curr


def ensure_pytest_imported(code: str) -> str:
    """Đảm bảo `import pytest` luôn có mặt (sau docstring và `from __future__`) nếu mã test dùng `pytest`."""
    if not code.strip():
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    has_pytest_import = False
    insert_after_lineno = 0
    for idx, node in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(getattr(node, "value", None), ast.Constant)
            and isinstance(node.value.value, str)
        ):
            insert_after_lineno = max(insert_after_lineno, getattr(node, "end_lineno", node.lineno) or node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insert_after_lineno = max(insert_after_lineno, getattr(node, "end_lineno", node.lineno) or node.lineno)

        if isinstance(node, ast.Import):
            if any(alias.name == "pytest" and alias.asname is None for alias in node.names):
                has_pytest_import = True
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "pytest" and alias.asname is None for alias in node.names):
                has_pytest_import = True

    if has_pytest_import:
        return code

    uses_pytest_name = any(
        isinstance(sub, ast.Name) and sub.id == "pytest" for sub in ast.walk(tree)
    )
    if not uses_pytest_name:
        return code

    if insert_after_lineno <= 0:
        return f"import pytest\n{code}"

    lines = code.splitlines(keepends=True)
    if insert_after_lineno > len(lines):
        insert_after_lineno = len(lines)
    if lines and insert_after_lineno > 0 and not lines[insert_after_lineno - 1].endswith(("\n", "\r")):
        lines[insert_after_lineno - 1] += "\n"
    lines.insert(insert_after_lineno, "import pytest\n")
    return "".join(lines)


def validate_single_python_file(target_path: Path | str) -> Path:
    """Kiểm tra ràng buộc đầu vào: chỉ một file .py tồn tại và parse được bằng ast.parse (FR-02, AC-02)."""
    raw_str = str(target_path).strip()
    if any(ch in raw_str for ch in ("*", "?", "[")):
        raise ValueError(SINGLE_PY_FILE_ERROR_MSG)

    path = Path(raw_str)
    if not path.exists() and not path.is_absolute():
        # Nếu người dùng đứng ở thư mục con (ví dụ examples/) nhưng gõ `examples/calculator.py`
        proj_root = discover_project_root()
        candidate = proj_root / path
        if candidate.exists():
            path = candidate

    if path.exists() and path.is_dir():
        raise ValueError(SINGLE_PY_FILE_ERROR_MSG)
    if path.suffix.lower() != ".py":
        raise ValueError(SINGLE_PY_FILE_ERROR_MSG)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file mã nguồn: {path}")

    source = path.read_text(encoding="utf-8-sig")
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise SyntaxError(f"File mã nguồn '{path}' có lỗi cú pháp Python: {exc}") from exc

    return path


_STDLIB_AND_TEST_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "pytest",
        "unittest",
        "typing",
        "pathlib",
        "os",
        "sys",
        "re",
        "math",
        "json",
        "datetime",
        "collections",
        "dataclasses",
        "itertools",
        "functools",
        "time",
        "tempfile",
        "io",
        "enum",
        "decimal",
        "fractions",
        "random",
        "string",
        "copy",
    }
)


def _extract_non_stdlib_imports(test_file_path: Path) -> set[str]:
    """Trích xuất tập tên module không thuộc thư viện chuẩn/pytest được import trong file test."""
    try:
        tree = ast.parse(test_file_path.read_text(encoding="utf-8-sig"), filename=str(test_file_path))
    except (SyntaxError, OSError):
        return set()

    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in _STDLIB_AND_TEST_MODULES:
                    imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top not in _STDLIB_AND_TEST_MODULES:
                imported.add(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        imported.add(f"{node.module}.{alias.name}")
    return imported


def resolve_test_file_path(
    target_file: Path | str,
    tests_dir: Path | str = "tests",
    project_root: Path | str | None = None,
) -> Path:
    """Trả về đường dẫn file test tương ứng: `<tests_dir>/test_<stem>.py`.

    Collision Guard: Nếu `<tests_dir>/test_<stem>.py` đã tồn tại nhưng import một module
    hoàn toàn khác với file nguồn mục tiêu (ví dụ `tests/test_analyzer.py` của hệ thống `aitest`
    khi mục tiêu là `examples/analyzer.py`), tự động tách sang `<tests_dir>/test_<parent>_<stem>.py`.
    """
    target = Path(target_file)
    default_rel = Path(tests_dir) / f"test_{target.stem}.py"

    root = Path(project_root).resolve() if project_root else discover_project_root(target)
    check_path = (
        default_rel if default_rel.is_absolute() else (root / default_rel)
    )
    target_candidate = (
        target if target.is_absolute() else (target if target.exists() else (root / target))
    )

    if check_path.is_file() and target_candidate.is_file():
        target_abs = target_candidate.resolve()
        try:
            rel_parts = list(target_abs.relative_to(root).with_suffix("").parts)
        except ValueError:
            rel_parts = []

        if len(rel_parts) >= 2:
            full_mod = ".".join(rel_parts)
            parent_mod = ".".join(rel_parts[:-1])
            stem = target.stem
            imported = _extract_non_stdlib_imports(check_path)
            if imported:
                matches_target = any(
                    imp == full_mod
                    or imp.startswith(f"{full_mod}.")
                    or imp == stem
                    or imp.startswith(f"{stem}.")
                    or imp == f"{parent_mod}.{stem}"
                    for imp in imported
                )
                if not matches_target:
                    safe_prefix = "_".join(rel_parts[:-1])
                    return Path(tests_dir) / f"test_{safe_prefix}_{stem}.py"

    return default_rel
