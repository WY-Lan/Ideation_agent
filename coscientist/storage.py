import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .models import Document, ResearchInput, State


def read_input(path: Path) -> ResearchInput:
    if path.suffix.lower() == ".json":
        data = ResearchInput.model_validate_json(path.read_text(encoding="utf-8"))
        data.attachments = [
            str((path.parent / attachment).resolve()) for attachment in data.attachments
        ]
        return data
    return ResearchInput(research_goal=path.read_text(encoding="utf-8"))


def read_document(path: Path) -> Document:
    if path.suffix.lower() == ".pdf":
        import fitz

        with fitz.open(path) as pdf:
            content = "\n\n".join(
                f"[Page {page.number + 1}]\n{text.strip()}"
                for page in pdf
                if (text := page.get_text()).strip()
            )
    else:
        content = path.read_text(encoding="utf-8")
    if not content.strip():
        raise ValueError(f"No extractable text in {path}")
    return Document(name=path.name, text=content)


def write_atomic(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as file:
        temp = Path(file.name)
        try:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


@contextmanager
def locked_run(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process is using {directory}") from error
        yield


class RunStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / "state.json"

    def load(self) -> State:
        return State.model_validate_json(self.path.read_text(encoding="utf-8"))

    def save(self, state: State) -> None:
        write_atomic(self.path, state.model_dump_json(indent=2) + "\n")
