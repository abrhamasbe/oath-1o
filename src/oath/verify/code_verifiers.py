"""Zero-Mock Static/AST Linter, Real Tree-Sitter Syntax Gate, Compiler Checks, & SQLite Restart Verifier."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

from oath.verify.sandbox import IsolatedSandbox


FORBIDDEN_MOCK_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("todo_comment", re.compile(r"(?://|#|\*)\s*(?:TODO|FIXME|HACK|XXX)\b", re.IGNORECASE)),
    ("lazy_truncation", re.compile(r"(?://|#)\s*\.\.\.\s*(?:rest of|existing|implement|remaining)", re.IGNORECASE)),
    ("implement_later", re.compile(r"(?://|#)\s*implement\s+later", re.IGNORECASE)),
    ("not_implemented_exc", re.compile(r"\bNotImplementedError\b|\bunimplemented!\s*\(|\btodo!\s*\(")),
    ("mock_identifier", re.compile(r"\b(?:mockData|mock_data|fakeDb|fake_db|dummyData|dummyResponse|placeholderData)\b")),
    ("fabricated_test_log", re.compile(r"All\s+\d+\s+tests\s+passed\s+successfully\s*\(simulated\)", re.IGNORECASE)),
]


@dataclass(frozen=True)
class CodeVerificationResult:
    """Detailed pass/fail verdict from static zero-mock, Tree-Sitter AST, & runtime execution checks."""

    passed: bool
    violations: list[str]
    stdout: str = ""
    stderr: str = ""


_TS_LANGUAGE_CACHE: dict[str, Any] = {}


def _get_treesitter_language(lang_norm: str) -> Any | None:
    if lang_norm in _TS_LANGUAGE_CACHE:
        return _TS_LANGUAGE_CACHE[lang_norm]
    try:
        import tree_sitter as ts

        if lang_norm in ("python", "py"):
            import tree_sitter_python

            lg = ts.Language(tree_sitter_python.language())
        elif lang_norm in ("typescript", "ts"):
            import tree_sitter_typescript

            lg = ts.Language(tree_sitter_typescript.language_typescript())
        elif lang_norm in ("tsx", "jsx", "javascript", "js"):
            import tree_sitter_typescript

            lg = ts.Language(tree_sitter_typescript.language_tsx())
        elif lang_norm in ("rust", "rs"):
            import tree_sitter_rust

            lg = ts.Language(tree_sitter_rust.language())
        elif lang_norm in ("cpp", "c++", "cc", "cxx", "hpp", "c"):
            import tree_sitter_cpp

            lg = ts.Language(tree_sitter_cpp.language())
        else:
            return None
        _TS_LANGUAGE_CACHE[lang_norm] = lg
        return lg
    except ImportError:
        return None


def verify_treesitter_syntax(code: str, language: str) -> list[str]:
    """Parse `code` with real `tree-sitter` grammar (when supported) and reject any syntax error nodes."""
    lang_norm = language.strip().lower()
    ts_lang = _get_treesitter_language(lang_norm)
    if ts_lang is None:
        return []
    import tree_sitter as ts

    parser = ts.Parser(ts_lang)
    tree = parser.parse(code.encode("utf-8"))
    if tree.root_node.has_error:
        return [f"treesitter_syntax_error:{lang_norm}"]
    return []


def _check_python_ast_stubs(source: str) -> list[str]:
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"python_syntax_error: line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorator_names = {
                (d.id if isinstance(d, ast.Name) else getattr(d, "attr", ""))
                for d in node.decorator_list
            }
            if "abstractmethod" in decorator_names or "overload" in decorator_names:
                continue

            body = [
                stmt
                for stmt in node.body
                if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
            ]
            if len(body) == 1:
                only = body[0]
                if isinstance(only, ast.Pass):
                    violations.append(f"stub_pass_function:{node.name}:line_{node.lineno}")
                elif isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis:
                    violations.append(f"stub_ellipsis_function:{node.name}:line_{node.lineno}")
    return violations


def verify_zero_mock_code(
    code: str,
    language: str = "python",
    require_persistence_storage: bool = False,
    check_syntax: bool = True,
) -> CodeVerificationResult:
    """Reject any code containing TODOs, truncated comments, mock identifiers, AST stubs, or syntax errors."""
    if not code or not code.strip():
        return CodeVerificationResult(passed=False, violations=["empty_code"])

    violations: list[str] = []
    for label, pattern in FORBIDDEN_MOCK_REGEXES:
        match = pattern.search(code)
        if match is not None:
            violations.append(f"{label}:{match.group(0)!r}")

    lang_norm = language.strip().lower()
    if lang_norm in ("python", "py"):
        violations.extend(_check_python_ast_stubs(code))
    elif check_syntax and not code.lstrip().lower().startswith(("<!doctype", "<html")):
        violations.extend(verify_treesitter_syntax(code, lang_norm))

    if require_persistence_storage:
        has_real_db = bool(
            re.search(r"\b(?:sqlite3|psycopg|asyncpg|sqlalchemy|CREATE\s+TABLE|INSERT\s+INTO)\b", code, re.IGNORECASE)
        )
        if not has_real_db:
            violations.append("missing_real_database_persistence")

    return CodeVerificationResult(passed=(len(violations) == 0), violations=violations)


def verify_python_code_and_tests(
    solution_code: str,
    test_code: str,
    timeout_sec: float = 15.0,
) -> CodeVerificationResult:
    """Verify zero-mock rules + run acceptance tests with the current Python interpreter."""
    lint = verify_zero_mock_code(solution_code, language="python")
    if not lint.passed:
        return lint

    sbx = IsolatedSandbox(timeout_sec=timeout_sec, max_memory_mb=2048)
    runner_script = (
        "import pytest, sys\n"
        "sys.exit(pytest.main(['-q', 'test_acceptance.py']))\n"
    )
    res = sbx.run(
        cmd=[sys.executable, "run_check.py"],
        files={
            "solution.py": solution_code,
            "test_acceptance.py": test_code,
            "run_check.py": runner_script,
        },
    )
    if not res.ok:
        return CodeVerificationResult(
            passed=False,
            violations=["pytest_acceptance_failed"],
            stdout=res.stdout,
            stderr=res.stderr,
        )
    return CodeVerificationResult(passed=True, violations=[], stdout=res.stdout, stderr=res.stderr)


def verify_cpp_gpp(
    cpp_source: str,
    test_harness_cpp: str | None = None,
    timeout_sec: float = 20.0,
) -> CodeVerificationResult:
    """Compile C++20 source with `g++ -std=c++20 -O2 -Wall -Wextra` and execute binary."""
    lint = verify_zero_mock_code(cpp_source, language="cpp")
    if not lint.passed:
        return lint

    gpp_bin = shutil.which("g++")
    if gpp_bin is None:
        return CodeVerificationResult(passed=False, violations=["gpp_compiler_missing"])

    combined = cpp_source if test_harness_cpp is None else f"{cpp_source}\n\n{test_harness_cpp}\n"
    sbx = IsolatedSandbox(timeout_sec=timeout_sec, max_memory_mb=2048)
    exe_name = "app_bin.exe" if os.name == "nt" else "./app_bin"
    runner_py = (
        "import subprocess, sys; "
        "subprocess.run([sys.argv[1], '-std=c++20', '-O2', '-Wall', '-Wextra', 'main.cpp', '-o', sys.argv[2]], check=True); "
        "subprocess.run([sys.argv[2]], check=True)"
    )
    res = sbx.run(
        cmd=[sys.executable, "-c", runner_py, gpp_bin, exe_name],
        files={"main.cpp": combined},
    )
    if not res.ok:
        return CodeVerificationResult(
            passed=False,
            violations=["cpp_compile_or_test_failed"],
            stdout=res.stdout,
            stderr=res.stderr,
        )
    return CodeVerificationResult(passed=True, violations=[], stdout=res.stdout, stderr=res.stderr)


def verify_typescript_tsc(
    ts_files: dict[str, str],
    timeout_sec: float = 25.0,
) -> CodeVerificationResult:
    """Verify zero-mock + Tree-Sitter TSX/TS syntax + strict `tsc --noEmit` when `tsc` is installed."""
    for rel_name, src in ts_files.items():
        lint = verify_zero_mock_code(src, language="tsx" if rel_name.endswith(".tsx") else "typescript")
        if not lint.passed:
            return CodeVerificationResult(
                passed=False,
                violations=[f"{rel_name}:{v}" for v in lint.violations],
            )

    tsc_bin = shutil.which("tsc")
    if tsc_bin is None:
        return CodeVerificationResult(passed=False, violations=["tsc_compiler_missing"])

    files_payload: dict[str, str | bytes] = dict(ts_files)
    if "tsconfig.json" not in files_payload:
        files_payload["tsconfig.json"] = json.dumps(
            {
                "compilerOptions": {
                    "target": "ES2022",
                    "module": "ESNext",
                    "moduleResolution": "bundler",
                    "jsx": "react-jsx",
                    "strict": True,
                    "noEmit": True,
                    "skipLibCheck": True,
                }
            },
            indent=2,
        )

    sbx = IsolatedSandbox(timeout_sec=timeout_sec, max_memory_mb=2048)
    res = sbx.run(cmd=[tsc_bin, "--noEmit", "--pretty", "false"], files=files_payload)
    if not res.ok:
        return CodeVerificationResult(
            passed=False,
            violations=["tsc_strict_typecheck_failed"],
            stdout=res.stdout,
            stderr=res.stderr,
        )
    return CodeVerificationResult(passed=True, violations=[], stdout=res.stdout, stderr=res.stderr)


def verify_rust_cargo(
    rust_main_rs: str,
    timeout_sec: float = 30.0,
) -> CodeVerificationResult:
    """Verify zero-mock + Tree-Sitter Rust AST + `rustc --edition 2021 --test` execution."""
    lint = verify_zero_mock_code(rust_main_rs, language="rust")
    if not lint.passed:
        return lint

    rustc_bin = shutil.which("rustc")
    if rustc_bin is None:
        return CodeVerificationResult(passed=False, violations=["rustc_compiler_missing"])

    sbx = IsolatedSandbox(timeout_sec=timeout_sec, max_memory_mb=2048)
    exe_name = "rust_tests.exe" if os.name == "nt" else "./rust_tests"
    runner_py = (
        "import subprocess, sys; "
        "subprocess.run([sys.argv[1], '--edition', '2021', '--test', 'lib.rs', '-o', sys.argv[2]], check=True); "
        "subprocess.run([sys.argv[2]], check=True)"
    )
    res = sbx.run(
        cmd=[sys.executable, "-c", runner_py, rustc_bin, exe_name],
        files={"lib.rs": rust_main_rs},
    )
    if not res.ok:
        return CodeVerificationResult(
            passed=False,
            violations=["rust_compile_or_test_failed"],
            stdout=res.stdout,
            stderr=res.stderr,
        )
    return CodeVerificationResult(passed=True, violations=[], stdout=res.stdout, stderr=res.stderr)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_http_ready(url: str, timeout_sec: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if 200 <= resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.08)
    return False


def verify_sqlite_persistence_across_restart(
    server_code: str,
    write_path: str = "/items",
    read_path: str = "/items",
    health_path: str = "/health",
    payload: dict[str, object] | None = None,
) -> CodeVerificationResult:
    """Prove real disk persistence by writing -> SIGKILLing server -> restarting -> reading back!"""
    lint = verify_zero_mock_code(server_code, language="python", require_persistence_storage=True)
    if not lint.passed:
        return lint

    test_payload = payload or {"key": "octanon_probe", "value": 42137}

    with tempfile.TemporaryDirectory(prefix="oath_sqlite_restart_") as tmp_str:
        workdir = Path(tmp_str)
        server_file = workdir / "server.py"
        db_file = workdir / "state.sqlite3"
        server_file.write_text(server_code, encoding="utf-8")

        port1 = _find_free_port()
        env1 = IsolatedSandbox.build_clean_env(
            workdir,
            extra_env={"PORT": str(port1), "DB_PATH": str(db_file)},
        )
        env1.pop("HTTP_PROXY", None)
        env1.pop("HTTPS_PROXY", None)

        proc1 = subprocess.Popen(
            [sys.executable, str(server_file)],
            cwd=str(workdir),
            env=env1,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            if not _wait_http_ready(f"http://127.0.0.1:{port1}{health_path}", timeout_sec=5.0):
                _, err1 = proc1.communicate(timeout=1.0) if proc1.poll() is not None else ("", "startup_timeout")
                return CodeVerificationResult(
                    passed=False,
                    violations=["server_boot_1_failed"],
                    stderr=err1,
                )

            req_data = json.dumps(test_payload).encode("utf-8")
            post_req = urllib.request.Request(
                f"http://127.0.0.1:{port1}{write_path}",
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(post_req, timeout=3.0) as post_resp:
                if post_resp.status not in (200, 201):
                    return CodeVerificationResult(
                        passed=False,
                        violations=[f"post_unexpected_status:{post_resp.status}"],
                    )
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return CodeVerificationResult(passed=False, violations=[f"phase1_write_error:{exc}"])
        finally:
            if proc1.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(os.getpgid(proc1.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc1.kill()
                proc1.wait(timeout=3.0)

        if not db_file.exists() or db_file.stat().st_size == 0:
            return CodeVerificationResult(passed=False, violations=["sqlite_db_file_not_written"])

        port2 = _find_free_port()
        env2 = IsolatedSandbox.build_clean_env(
            workdir,
            extra_env={"PORT": str(port2), "DB_PATH": str(db_file)},
        )
        env2.pop("HTTP_PROXY", None)
        env2.pop("HTTPS_PROXY", None)

        proc2 = subprocess.Popen(
            [sys.executable, str(server_file)],
            cwd=str(workdir),
            env=env2,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            if not _wait_http_ready(f"http://127.0.0.1:{port2}{health_path}", timeout_sec=5.0):
                return CodeVerificationResult(passed=False, violations=["server_boot_2_after_restart_failed"])

            with urllib.request.urlopen(f"http://127.0.0.1:{port2}{read_path}", timeout=3.0) as get_resp:
                body = get_resp.read().decode("utf-8")
                parsed = json.loads(body)

            serialized = json.dumps(parsed)
            expected_val = str(test_payload["value"])
            expected_key = str(test_payload["key"])
            if expected_key not in serialized or expected_val not in serialized:
                return CodeVerificationResult(
                    passed=False,
                    violations=["persisted_record_missing_after_restart"],
                    stdout=serialized,
                )
            return CodeVerificationResult(passed=True, violations=[], stdout=serialized)
        except Exception as exc:
            return CodeVerificationResult(passed=False, violations=[f"phase2_read_error:{exc}"])
        finally:
            if proc2.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(os.getpgid(proc2.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc2.kill()
                proc2.wait(timeout=3.0)
