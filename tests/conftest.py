from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_BIN = str(PROJECT_ROOT / ".venv" / "bin" / "python")
UVICORN_BIN = str(PROJECT_ROOT / ".venv" / "bin" / "uvicorn")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    # Explicitly unset DeepSeek key for deterministic key-absent testing.
    env["DEEPSEEK_API_KEY"] = ""
    if extra:
        env.update(extra)
    return env


def start_uvicorn(
    extra_env: dict[str, str] | None = None,
    startup_timeout: float = 90.0,
    unset_deepseek: bool = True,
) -> tuple[subprocess.Popen[str], str]:
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        UVICORN_BIN if Path(UVICORN_BIN).exists() else sys.executable,
    ]
    if cmd[0].endswith("uvicorn"):
        cmd.extend(["app.main:app", "--host", "127.0.0.1", "--port", str(port)])
    else:
        cmd.extend(["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)])

    if unset_deepseek:
        env = base_env(extra_env)
    else:
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    deadline = time.monotonic() + startup_timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(
                f"uvicorn exited prematurely (code {proc.returncode}).\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                return proc, base_url
        except Exception as exc:  # pragma: no cover - polling loop
            last_err = exc
        time.sleep(0.3)

    proc.terminate()
    try:
        out, err = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
    raise RuntimeError(
        f"uvicorn did not become healthy within {startup_timeout}s (last error: {last_err}).\n"
        f"STDOUT:\n{out}\nSTDERR:\n{err}"
    )


def stop_uvicorn(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


@pytest.fixture(scope="session")
def ready_api_url() -> Iterator[str]:
    """Live uvicorn server pointed at the ingested production data/ directory, without DEEPSEEK_API_KEY."""
    proc, base_url = start_uvicorn()
    try:
        yield base_url
    finally:
        stop_uvicorn(proc)


@pytest.fixture(scope="session")
def unready_api_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Live uvicorn server pointed at an empty isolated data directory (no corpus/Chroma index)."""
    empty_data = tmp_path_factory.mktemp("empty_data")
    extra_env = {
        "DATA_DIR": str(empty_data),
        "RAW_DIR": str(empty_data / "raw"),
        "CHROMA_DIR": str(empty_data / "chroma"),
        "CHUNKS_PATH": str(empty_data / "chunks.jsonl"),
    }
    proc, base_url = start_uvicorn(extra_env=extra_env)
    try:
        yield base_url
    finally:
        stop_uvicorn(proc)
