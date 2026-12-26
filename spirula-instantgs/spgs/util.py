"""Small shared helpers: process running, timing, hashing, json."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence


class SpgsError(RuntimeError):
    """User-facing failure with a clear, actionable message."""


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def human_seconds(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    return f"{int(seconds // 60)}m {seconds % 60:.1f}s"


@dataclass
class CommandResult:
    argv: list
    returncode: int
    seconds: float
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def run_command(
    argv: Sequence[str],
    *,
    cwd: Optional[str | Path] = None,
    env: Optional[dict] = None,
    log_path: Optional[str | Path] = None,
    echo: bool = True,
    echo_prefix: str = "  | ",
    timeout: Optional[float] = None,
    accepted_codes: Iterable[int] = (0,),
) -> CommandResult:
    """Run a child process, tee its combined output to stdout and a log file."""
    argv = [str(a) for a in argv]
    started = time.perf_counter()
    merged_env = os.environ.copy()
    merged_env.setdefault("PYTHONUNBUFFERED", "1")
    if env:
        merged_env.update({k: str(v) for k, v in env.items()})

    proc = subprocess.Popen(
        argv,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    chunks: list[str] = []
    log_fh = None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "w", encoding="utf-8")

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            chunks.append(line)
            if log_fh:
                log_fh.write(line)
                log_fh.flush()
            if echo:
                sys.stdout.write(echo_prefix + line if not line.endswith("\n") else echo_prefix + line)
                sys.stdout.flush()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        thread.join(timeout=2)
        if log_fh:
            log_fh.close()
        raise SpgsError(f"command timed out after {timeout}s: {' '.join(argv)}")
    thread.join(timeout=2)
    if log_fh:
        log_fh.close()
    seconds = time.perf_counter() - started
    result = CommandResult(argv, returncode, seconds, "".join(chunks), "")
    if returncode not in set(accepted_codes):
        raise SpgsError(
            f"command failed (exit {returncode}): {' '.join(argv)}\n"
            + (f"log: {log_path}\n" if log_path else "")
            + "--- last 20 lines ---\n"
            + "\n".join(result.stdout.splitlines()[-20:])
        )
    return result


def find_executable(explicit: Optional[str], env_var: str, candidates: Sequence[Path], names: Sequence[str]) -> Optional[Path]:
    """arg > env > explicit path candidates > PATH lookup."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p.resolve()
        found = shutil.which(explicit)
        if found:
            return Path(found)
        raise SpgsError(f"executable not found: {explicit}")
    env_value = os.environ.get(env_var)
    if env_value:
        p = Path(env_value).expanduser()
        if p.is_file():
            return p.resolve()
        found = shutil.which(env_value)
        if found:
            return Path(found)
        raise SpgsError(f"${env_var} points to a missing executable: {env_value}")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def git_commit(repo: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip()
        return out or None
    except Exception:
        return None


def sha256_file(path: Path, limit: Optional[int] = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1 << 20)
            if not block:
                break
            h.update(block)
            if limit is not None and fh.tell() > limit:
                break
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)