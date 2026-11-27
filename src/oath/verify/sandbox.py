"""Resource-capped subprocess runner (`sandbox.py`) for deterministic verification.

The runner does not enforce filesystem or network isolation. Only run trusted fixtures here,
or run the entire verifier in a separately provisioned, disposable security boundary.
Uses an ephemeral working directory with:
- Stripped environment (zero API keys, tokens, or host user secrets).
- Process-group isolation (`start_new_session=True`) and hard SIGKILL on wall-clock timeout.
- POSIX resource limits (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_AS`) on Linux/Unix hosts.
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of an isolated command execution."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_sec: float

    @property
    def ok(self) -> bool:
        return (not self.timed_out) and self.returncode == 0


def _make_preexec_limiter(cpu_seconds: int, max_memory_mb: int, max_fsize_mb: int):
    def _apply_limits() -> None:
        os.setsid()
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 2))
            fsize_bytes = max_fsize_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
            if max_memory_mb > 0:
                mem_bytes = max_memory_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ImportError, ValueError, OSError):
            pass

    return _apply_limits


class IsolatedSandbox:
    """Deterministic temporary workspace + resource-capped command runner."""

    def __init__(
        self,
        timeout_sec: float = 15.0,
        max_memory_mb: int = 2048,
        max_fsize_mb: int = 64,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.max_memory_mb = max_memory_mb
        self.max_fsize_mb = max_fsize_mb

    @staticmethod
    def build_clean_env(workdir: Path, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
        safe_path = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        env: dict[str, str] = {
            "PATH": safe_path,
            "HOME": str(workdir),
            "TMPDIR": str(workdir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "NO_PROXY": "*",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "LC_ALL": "C.UTF-8",
        }
        if os.name == "nt":
            for win_key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT", "COMSPEC"):
                if win_key in os.environ:
                    env[win_key] = os.environ[win_key]
        if extra_env:
            env.update(extra_env)
        return env

    def run(
        self,
        cmd: list[str],
        files: Mapping[str, str | bytes] | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix="oath_sbx_") as tmp_str:
            workdir = Path(tmp_str)
            if files:
                for rel_path, content in files.items():
                    target = (workdir / rel_path).resolve()
                    if not target.is_relative_to(workdir.resolve()) or target == workdir.resolve():
                        raise ValueError(f"Sandbox path traversal rejected: {rel_path}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if isinstance(content, bytes):
                        target.write_bytes(content)
                    else:
                        target.write_text(content, encoding="utf-8")

            env = self.build_clean_env(workdir, extra_env=extra_env)
            t0 = time.monotonic()
            is_posix = os.name == "posix"
            preexec = (
                _make_preexec_limiter(
                    cpu_seconds=max(1, int(self.timeout_sec) + 2),
                    max_memory_mb=self.max_memory_mb,
                    max_fsize_mb=self.max_fsize_mb,
                )
                if is_posix
                else None
            )

            proc = subprocess.Popen(
                cmd,
                cwd=str(workdir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=preexec,
                start_new_session=not is_posix,
            )
            try:
                out, err = proc.communicate(timeout=self.timeout_sec)
                elapsed = time.monotonic() - t0
                return SandboxResult(
                    returncode=int(proc.returncode),
                    stdout=out[-16384:],
                    stderr=err[-16384:],
                    timed_out=False,
                    elapsed_sec=round(elapsed, 4),
                )
            except subprocess.TimeoutExpired:
                if is_posix:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                out, err = proc.communicate()
                elapsed = time.monotonic() - t0
                return SandboxResult(
                    returncode=-9,
                    stdout=(out or "")[-8192:],
                    stderr=((err or "") + "\n[SANDBOX TIMEOUT]")[-8192:],
                    timed_out=True,
                    elapsed_sec=round(elapsed, 4),
                )
