import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from coscientist.__main__ import parser, select_backend
from coscientist.models import Comparison
from coscientist.sdk_backends import CodexBackend, DeepSeekBackend


class BackendTest(unittest.IsolatedAsyncioTestCase):
    def test_cli_and_checkpoint_backend_precedence(self):
        with patch.dict(os.environ, {"AIHUBMIX_API_KEY": "fixture", "COSCIENTIST_BACKEND": "deepseek"}, clear=True):
            name, backend = select_backend(parser().parse_args(["probe"]))
            self.assertEqual((name, backend.model), ("deepseek", "deepseek-v4-flash"))

            state = SimpleNamespace(backend="codex", backend_model="saved-codex-model")
            name, backend = select_backend(parser().parse_args(["resume", "--out", "run"]), state)
            self.assertEqual((name, backend.model), ("codex", "saved-codex-model"))

            args = parser().parse_args(["--backend", "claude", "resume", "--out", "run", "--model", "override"])
            name, backend = select_backend(args, state)
            self.assertEqual((name, backend.model), ("claude", "override"))

            args = parser().parse_args(["run", "--backend", "codex", "--goal", "test", "--out", "run"])
            self.assertEqual(select_backend(args)[0], "codex")

    async def test_sdk_workers_share_aihubmix_and_validate_results(self):
        settings = {"AIHUBMIX_API_KEY": "fixture", "COSCIENTIST_BASE_URL": "https://gateway.example/"}
        for backend_type, filename in (
            (CodexBackend, "codex_worker.mjs"),
            (DeepSeekBackend, "deepseek_worker.py"),
        ):
            with self.subTest(backend=backend_type.__name__):
                with patch.dict(os.environ, settings, clear=True):
                    backend = backend_type.from_env("test-model")
                worker = AsyncMock(side_effect=["invalid JSON", '{"winner": 1, "rationale": "reachable"}'])
                gateway = "coscientist.sdk_backends.anthropic_gateway"
                with (
                    patch("coscientist.sdk_backends.run_worker", worker),
                    patch(gateway, return_value=nullcontext(("http://127.0.0.1:1234", "temporary"))) as proxy,
                ):
                    result = await backend.ask("probe", "Check connectivity.", Comparison)
                self.assertEqual(result.winner, 1)
                self.assertEqual(worker.await_count, 2)
                command, operation, request, env = worker.call_args.args
                self.assertTrue(command[-1].endswith(filename))
                self.assertEqual(operation, "probe")
                self.assertEqual(request["model"], "test-model")
                self.assertIn("Correct these validation errors", request["prompt"])
                if backend_type is CodexBackend:
                    proxy.assert_not_called()
                    self.assertEqual(request["base_url"], "https://gateway.example/v1")
                    self.assertEqual(env, {"AIHUBMIX_API_KEY": "fixture"})
                    self.assertEqual(request["schema"], Comparison.model_json_schema())
                else:
                    proxy.assert_called_with("https://gateway.example", "fixture")
                    self.assertEqual(request["base_url"], "http://127.0.0.1:1234/v1")
                    self.assertEqual(env, {"DEEPSEEK_API_KEY": "temporary"})
