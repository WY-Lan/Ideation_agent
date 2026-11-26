import asyncio
import json
import os
import signal
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from .backend import SYSTEM_PROMPT, JsonBackend, ModelError, aihubmix_settings
from .gateway import anthropic_gateway

WORKERS = Path(__file__).resolve().parent
PROCESS_ENV = (
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH",
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
    "https_proxy", "http_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
)


async def run_worker(command: list[str], operation: str, request: dict, env: dict[str, str]) -> str:
    child_env = {name: os.environ[name] for name in PROCESS_ENV if name in os.environ}
    child_env.update(env)
    with tempfile.TemporaryDirectory(prefix="coscientist-sdk-") as workspace:
        try:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=workspace, env=child_env, start_new_session=True,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError:
            raise ModelError(f"{operation} requires {command[0]} on this system.") from None

        try:
            async with asyncio.timeout(45 if operation == "probe" else 180):
                output, _ = await process.communicate(json.dumps(request).encode())
        except TimeoutError:
            raise ModelError(f"{operation} timed out.") from None
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()

    try:
        result = json.loads(output)
    except ValueError:
        raise ModelError(f"{operation} failed: SDK worker returned no valid response (exit {process.returncode}).") from None
    if isinstance(result, dict) and isinstance(result.get("error"), str):
        raise ModelError(f"{operation} failed: {result['error']}")
    if process.returncode or not isinstance(result, dict) or not isinstance(result.get("response"), str):
        raise ModelError(f"{operation} failed: SDK worker returned an invalid result.")
    return result["response"]


@dataclass(frozen=True)
class CodexBackend(JsonBackend):
    model: str
    base_url: str
    key: str = field(repr=False)

    @classmethod
    def from_env(cls, model: str | None = None):
        base_url, key = aihubmix_settings()
        return cls(model or os.getenv("COSCIENTIST_CODEX_MODEL") or "gpt-6-sol", base_url, key)

    async def _query(self, operation: str, request: str, output_schema: dict) -> str:
        return await run_worker(
            ["node", str(WORKERS / "codex_worker.mjs")], operation,
            {
                "prompt": request, "system_prompt": SYSTEM_PROMPT, "model": self.model,
                "schema": output_schema, "base_url": f"{self.base_url}/v1",
            },
            {"AIHUBMIX_API_KEY": self.key},
        )


@dataclass(frozen=True)
class DeepSeekBackend(JsonBackend):
    model: str
    base_url: str
    key: str = field(repr=False)

    @classmethod
    def from_env(cls, model: str | None = None):
        base_url, key = aihubmix_settings()
        return cls(
            model or os.getenv("COSCIENTIST_DEEPSEEK_MODEL") or "deepseek-v4-flash",
            base_url, key,
        )

    async def _query(self, operation: str, request: str, output_schema: dict) -> str:
        with anthropic_gateway(self.base_url, self.key) as (endpoint, local_key):
            return await run_worker(
                [sys.executable, str(WORKERS / "deepseek_worker.py")], operation,
                {
                    "prompt": request, "system_prompt": SYSTEM_PROMPT, "model": self.model,
                    "base_url": f"{endpoint}/v1",
                },
                {"DEEPSEEK_API_KEY": local_key},
            )
