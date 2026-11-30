import asyncio
import fcntl
import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from pydantic import Field, ValidationError

from .agents import Agents
from .backend import Backend, ModelError
from .engine import Supervisor, ranked
from .literature import Literature
from .models import BackendName, Budget, Hypothesis, Idea, Record, ResearchInput, State
from .report import write_ideas, write_report
from .storage import RunStore, locked_run, write_json
from .survey_export import REPORT as SURVEY_REPORT, WORKBOOK as SURVEY_WORKBOOK
from .survey_export import SurveyExportError

ASSETS = Path(__file__).with_name("web_assets")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}
DELIVERABLES = {
    "research_overview.md": "text/plain; charset=utf-8",
    "result.json": "application/json; charset=utf-8",
    SURVEY_REPORT: "text/plain; charset=utf-8",
    SURVEY_WORKBOOK: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
RUN_PATH = re.compile(r"/api/runs/([a-f0-9]{32})(?:/([a-z_.]+))?")


class StartRequest(Record):
    prompt: str = Field(min_length=1, max_length=30_000)
    backend: BackendName | None = None


class RoundAction(Record):
    action: Literal["next", "propose", "retry"]
    round: int = Field(ge=0)
    selected: list[str] = Field(default_factory=list)
    edits: dict[str, Idea] = Field(default_factory=dict)
    feedback: str = Field(default="", max_length=2_000)


@dataclass
class Activity:
    busy: bool = True
    progress: str = ""
    error: str = ""


def idea_cards(candidates: list[Hypothesis]) -> list[dict]:
    return [
        {
            "id": candidate.id, "round": candidate.created_round, "parent_ids": candidate.parent_ids,
            **candidate.idea.model_dump(mode="json"),
        }
        for candidate in candidates if candidate.idea is not None
    ]


def run_is_locked(directory: Path) -> bool:
    try:
        with (directory / ".lock").open() as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False


class WebRuns:
    def __init__(self, directory: Path, select_backend: Callable[[str | None, State | None], tuple[str, Backend]]):
        self.directory = directory
        self.select_backend = select_backend
        self.lock = threading.Lock()
        self.activities: dict[str, Activity] = {}

    def existing(self, run_id: str) -> RunStore:
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise FileNotFoundError("研究会话不存在。")
        store = RunStore(self.directory / run_id)
        if not (store.directory / "request.json").is_file():
            raise FileNotFoundError("研究会话不存在。")
        return store

    def start(self, request: StartRequest) -> str:
        run_id = uuid4().hex
        directory = self.directory / run_id
        directory.mkdir(parents=True, mode=0o700)
        write_json(directory / "request.json", request.model_dump(mode="json"))
        with self.lock:
            self.launch(run_id, RunStore(directory))
        return run_id

    def action(self, run_id: str, request: RoundAction) -> None:
        store = self.existing(run_id)
        with self.lock:
            if self.activities.get(run_id, Activity(busy=False)).busy:
                raise ValueError("这一轮正在处理，请等待完成。")
            with locked_run(store.directory):
                state = store.load() if store.path.exists() else None
                if request.round != (state.round if state else 0):
                    raise ValueError("轮次已更新，请刷新后重试。")
                if request.action == "retry":
                    if state and state.stage in {"awaiting_selection", "complete"}:
                        raise ValueError("这一轮已经完成。")
                else:
                    if not state or state.stage != "awaiting_selection":
                        raise ValueError("请等本轮结束后再确认 Idea。")
                    if request.action == "next":
                        Supervisor.continue_ideation(state, request.selected, request.edits, request.feedback)
                    else:
                        Supervisor.approve(state, request.selected, request.edits)
                    store.save(state)
            self.launch(run_id, store)

    def launch(self, run_id: str, store: RunStore) -> None:
        activity = Activity(progress="正在准备研究任务")
        self.activities[run_id] = activity
        threading.Thread(target=self.work, args=(run_id, store, activity), daemon=True).start()

    def work(self, run_id: str, store: RunStore, activity: Activity) -> None:
        def progress(message: str) -> None:
            with self.lock:
                activity.progress = message

        try:
            with locked_run(store.directory):
                asyncio.run(self.run_workflow(store, progress))
        except (OSError, ValueError, ModelError, SurveyExportError, httpx.HTTPError) as error:
            with self.lock:
                activity.error = str(error)
        except Exception as error:
            with self.lock:
                activity.error = f"研究任务中断（{type(error).__name__}）。"
        finally:
            with self.lock:
                activity.busy = False
                if not activity.error:
                    self.activities.pop(run_id, None)

    async def run_workflow(self, store: RunStore, progress: Callable[[str], None]) -> None:
        request = StartRequest.model_validate_json((store.directory / "request.json").read_bytes())
        state = store.load() if store.path.exists() else None
        name, model = self.select_backend(request.backend if state is None else None, state)
        async with httpx.AsyncClient(timeout=20.0) as client:
            agents = Agents(model, Literature(client, "online", []))
            supervisor = Supervisor(agents, store, progress)
            if state is None:
                research = ResearchInput(research_goal=request.prompt)
                budget = Budget(max_ideas=4, max_rounds=1, debate_turns=3, matches_per_round=2)
                state = await supervisor.start_ideation(
                    research, budget, name, model.model, review_each_round=True,
                )
            await supervisor.run(state)
        if state.stage == "awaiting_selection":
            write_ideas(state, store)
        else:
            write_report(state, store)

    def status(self, run_id: str) -> dict:
        store = self.existing(run_id)
        with self.lock:
            activity = self.activities.get(run_id, Activity(busy=False))
            status = {"busy": activity.busy, "error": activity.error, "progress": activity.progress}
        status["busy"] = status["busy"] or run_is_locked(store.directory)
        if not store.path.is_file():
            request = StartRequest.model_validate_json((store.directory / "request.json").read_bytes())
            return {
                **status, "stage": "planning", "round": 0, "title": "", "prompt": request.prompt,
                "ideas": [], "history": [], "proposals": [], "survey_available": False,
            }
        state = store.load()
        candidates = ranked(state) if state.stage in {"awaiting_selection", "proposals", "overview", "complete"} else [
            candidate for candidate in state.hypotheses.values() if candidate.created_round == state.round
        ]
        return {
            **status, "stage": state.stage, "round": state.round, "title": state.plan.research_title,
            "prompt": state.input.research_goal, "ideas": idea_cards(candidates),
            "survey_available": (store.directory / SURVEY_WORKBOOK).is_file(),
            "history": [round_.model_dump(mode="json") for round_ in state.idea_rounds],
            "proposals": [
                {"id": ref, **proposal.model_dump(mode="json")}
                for ref in state.approved_ideas
                if (proposal := state.hypotheses[ref].proposal) is not None
            ],
        }

    def list_runs(self) -> list[dict]:
        with self.lock:
            activity = {ref: (item.busy, bool(item.error)) for ref, item in self.activities.items()}
        history = []
        for request_path in self.directory.glob("*/request.json"):
            run_id = request_path.parent.name
            if not re.fullmatch(r"[a-f0-9]{32}", run_id):
                continue
            try:
                request = StartRequest.model_validate_json(request_path.read_bytes())
                store = RunStore(request_path.parent)
                state = store.load() if store.path.is_file() else None
                updated = (store.path if state else request_path).stat().st_mtime
            except (OSError, ValidationError):
                continue
            prompt = " ".join(request.prompt.split())
            preview = prompt[:160] + ("…" if len(prompt) > 160 else "")
            busy, failed = activity.get(run_id, (False, False))
            history.append({
                "id": run_id,
                "title": state.plan.research_title if state else "",
                "preview": preview,
                "round": state.round if state else 0,
                "stage": state.stage if state else "planning",
                "backend": state.backend if state else request.backend,
                "busy": busy or run_is_locked(store.directory),
                "failed": failed,
                "updated_at": datetime.fromtimestamp(updated, timezone.utc).isoformat(timespec="milliseconds"),
            })
        return sorted(history, key=lambda run: (run["updated_at"], run["id"]), reverse=True)


def serve(port: int, directory: Path, select_backend: Callable) -> None:
    runs = WebRuns(directory, select_backend)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def send_json(self, status: int, payload: dict) -> None:
            self.respond(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def local_request(self, write: bool = False) -> bool:
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or (write and origin and origin not in {f"http://{host}" for host in hosts}):
                self.send_json(403, {"error": "请从本机页面访问。"})
                return False
            return True

        def do_GET(self):
            if not self.local_request():
                return
            path = urlsplit(self.path).path
            if path in STATIC_FILES:
                name, kind = STATIC_FILES[path]
                self.respond(200, (ASSETS / name).read_bytes(), kind)
                return
            if path == "/api/runs":
                self.send_json(200, {"runs": runs.list_runs()})
                return
            match = RUN_PATH.fullmatch(path)
            try:
                if match and match[2] is None:
                    self.send_json(200, runs.status(match[1]))
                    return
                if match and match[2] in DELIVERABLES:
                    data = (runs.existing(match[1]).directory / match[2]).read_bytes()
                    self.respond(200, data, DELIVERABLES[match[2]])
                    return
            except FileNotFoundError:
                pass
            self.send_json(404, {"error": "找不到该页面或研究会话。"})

        do_HEAD = do_GET

        def do_POST(self):
            if not self.local_request(write=True):
                return
            path = urlsplit(self.path).path
            match = RUN_PATH.fullmatch(path)
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("需要 JSON 请求。")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 256_000:
                    raise ValueError("请求大小超出范围。")
                body = self.rfile.read(length)
                if path == "/api/runs":
                    run_id = runs.start(StartRequest.model_validate_json(body))
                elif match and match[2] == "action":
                    run_id = match[1]
                    runs.action(run_id, RoundAction.model_validate_json(body))
                else:
                    raise FileNotFoundError("找不到该接口。")
                self.send_json(202, {"id": run_id})
            except FileNotFoundError as error:
                self.send_json(404, {"error": str(error)})
            except ValueError as error:
                self.send_json(400, {"error": str(error)})

        def log_message(self, format, *args):
            return

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Co-Scientist · http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
