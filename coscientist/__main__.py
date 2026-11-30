import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from pydantic import TypeAdapter

from .agents import Agents
from .backend import ClaudeBackend, ModelError
from .engine import Supervisor
from .literature import Literature
from .models import Budget, Comparison, Idea, Job, ResearchInput, State
from .report import write_ideas, write_report
from .sdk_backends import CodexBackend, DeepSeekBackend
from .storage import RunStore, locked_run, read_document, read_input

BACKENDS = {"claude": ClaudeBackend, "codex": CodexBackend, "deepseek": DeepSeekBackend}


def backend_options(cli: argparse.ArgumentParser, default=None) -> None:
    cli.add_argument("--backend", choices=BACKENDS, default=default, help="Coding agent SDK to use.")
    cli.add_argument("--model", default=default, help="Override the selected backend's model.")


def select_backend(args, state: State | None = None):
    name = args.backend or (state.backend if state else os.getenv("COSCIENTIST_BACKEND")) or "claude"
    if name not in BACKENDS:
        raise ValueError(f"Invalid COSCIENTIST_BACKEND. Choose from {', '.join(BACKENDS)}.")
    saved_model = state.backend_model if state and state.backend == name else None
    return name, BACKENDS[name].from_env(args.model or saved_model)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Reproduce the Co-Scientist paper workflow.")
    cli.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[1] / ".env")
    backend_options(cli)
    commands = cli.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Generate and iterate research ideas for human selection.")
    goals = run.add_mutually_exclusive_group(required=True)
    goals.add_argument("--goal", help="Research goal in natural language.")
    goals.add_argument("--input", type=Path, help="A UTF-8 text, Markdown or research input JSON file.")
    run.add_argument("--attach", type=Path, action="append", default=[])
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--literature", choices=("online", "corpus"), default="online")
    run.add_argument("--journal", action="append", default=[], help="Limit online search to a journal title or ISSN. Repeat to include multiple journals.")
    run.add_argument("--max-ideas", type=int, default=20)
    run.add_argument("--new-ideas-per-round", type=int, help="Cap new ideas in each round after the initial round.")
    run.add_argument("--max-matches-per-idea", type=int, default=5)
    run.add_argument("--matches-per-round", type=int, default=4)
    run.add_argument("--max-rounds", type=int, default=4)
    run.add_argument("--workers", type=int, default=3)
    run.add_argument("--debate-turns", type=int, default=4)

    resume = commands.add_parser("resume", help="Resume a checkpoint, submit feedback, or select ideas.")
    resume.add_argument("--out", type=Path, required=True)
    resume.add_argument("--feedback", action="append", default=[])
    resume.add_argument("--add-hypothesis", action="append", default=[])
    resume.add_argument("--goal", help="Refined scientist research goal.")
    resume.add_argument("--attach", type=Path, action="append", default=[])
    resume.add_argument("--additional-rounds", type=int, default=2)
    resume.add_argument("--additional-ideas", type=int, default=8)
    resume.add_argument("--select", action="append", default=[], metavar="ID", help="Approve an idea ID from ideas.md. Repeat to approve multiple ideas.")
    resume.add_argument("--edit-ideas", type=Path, help="JSON object mapping selected IDs to revised title, motivation, and main_idea fields.")

    probe = commands.add_parser("probe", help="Verify the selected agent SDK with one small request.")
    serve = commands.add_parser("serve", help="Open a local browser workspace for round-by-round ideation.")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--runs-dir", type=Path, default=Path("runs/web"))
    for command in (run, resume, probe, serve):
        backend_options(command, default=argparse.SUPPRESS)

    search = commands.add_parser("search", help="Search Europe PMC and Crossref without running the agents.")
    search.add_argument("query", nargs="+", help="One or more bibliographic queries.")
    search.add_argument("--journal", action="append", default=[], help="Journal title or ISSN. Repeat to include multiple journals.")

    paper = commands.add_parser("paper", help="Retrieve an article's introduction or abstract.")
    identifier = paper.add_mutually_exclusive_group(required=True)
    identifier.add_argument("--doi", default="", help="DOI or a doi.org URL.")
    identifier.add_argument("--pmid", default="", help="Numeric PubMed identifier.")
    return cli


def get_documents(research: ResearchInput, attachments: list[Path]):
    paths = list(dict.fromkeys(Path(path).resolve() for path in [*research.attachments, *attachments]))
    research.attachments = [str(path) for path in paths]
    return [read_document(path) for path in paths]


async def refine(args, state: State, agents: Agents, store: RunStore) -> None:
    if state.stage == "survey":
        raise ValueError("Resume the ongoing research survey before submitting ideation feedback.")
    if state.approved_ideas:
        raise ValueError("Submit ideation feedback before selecting ideas. Start a new run to revisit approved ideas.")
    if args.additional_rounds < 1 or args.additional_ideas < 1:
        raise ValueError("Continuation budgets must be positive.")
    research = state.input.model_copy(deep=True)
    if args.goal:
        research.research_goal = args.goal
    research.scientist_feedback.extend(args.feedback)
    research.scientist_hypotheses.extend(args.add_hypothesis)
    new_paths = list(dict.fromkeys(Path(path).resolve() for path in args.attach))
    new_paths = [path for path in new_paths if str(path) not in research.attachments]
    documents = state.documents + [read_document(path) for path in new_paths]
    research.attachments.extend(map(str, new_paths))
    plan = await agents.plan(research, documents)
    if not plan.scope_supported:
        raise ValueError(f"Research goal outside supported scope: {plan.scope_reason}")
    state.cycles.append({
        "plan": state.plan.model_dump(mode="json"),
        "through_round": state.round,
        "stage": state.stage,
        "pending": [job.model_dump(mode="json") for job in state.pending],
        "overview": state.overview.model_dump(mode="json") if state.overview else None,
        "hypotheses": {ref: idea.model_dump(mode="json") for ref, idea in state.hypotheses.items()},
    })
    state.input = research
    state.documents = documents
    state.plan = plan
    state.overview = None
    state.feedback = None
    state.proximity.clear()
    state.budget.max_rounds = state.round + args.additional_rounds
    state.budget.max_ideas = len(state.hypotheses) + args.additional_ideas
    state.round += 1
    state.stage = "candidates"
    state.pending.clear()

    for idea in state.hypotheses.values():
        idea.elo = None
        idea.matches = 0
        idea.reviews.clear()
        state.pending.append(Job(agent="Reflection", action="initial", ids=[idea.id]))
    new_jobs = [
        Job(agent="Generation", action="scientist", payload=idea)
        for idea in args.add_hypothesis
    ]
    new_jobs.append(Job(agent="Generation", action="research_expansion"))
    state.pending.extend(new_jobs[:args.additional_ideas])
    store.save(state)


def publish(state: State, store: RunStore) -> None:
    if state.stage == "awaiting_selection":
        write_ideas(state, store)
        print(store.directory / "ideas.md")
    else:
        write_report(state, store)
        print(store.directory / "research_overview.md")


async def process(args) -> None:
    if args.command in {"search", "paper"}:
        async with httpx.AsyncClient(timeout=20.0) as client:
            literature = Literature(client, "online", [], getattr(args, "journal", None))
            if args.command == "search":
                results = await literature.find(args.query)
                print(json.dumps([source.model_dump() for source in results], ensure_ascii=False, indent=2))
            else:
                article = await literature.get_article(doi=args.doi, pmid=args.pmid)
                print(article.model_dump_json(indent=2))
        return

    if args.command == "probe":
        backend, model = select_backend(args)
        answer = await model.ask(
            "probe", 'Return winner 1 with the rationale "gateway reachable".', Comparison
        )
        if answer.winner != 1:
            raise ModelError("Gateway probe returned an unexpected result.")
        sdk = {"claude": "Claude Agent SDK", "codex": "Codex SDK", "deepseek": "DeepSeek Harness SDK"}
        print(f"{sdk[backend]} gateway reachable ({model.model})")
        return

    store = RunStore(args.out.resolve())
    with locked_run(store.directory):
        if args.command == "run" and store.path.exists():
            raise ValueError(f"{store.path} already exists. Use resume or choose another output directory.")
        if args.command == "resume" and not store.path.exists():
            raise ValueError(f"No checkpoint in {store.directory}.")
        state = store.load() if args.command == "resume" else None
        has_feedback = args.command == "resume" and (
            args.feedback or args.add_hypothesis or args.goal or args.attach
        )
        if state:
            if args.edit_ideas and not args.select:
                raise ValueError("--edit-ideas requires at least one --select ID.")
            if args.select:
                if has_feedback:
                    raise ValueError("Submit feedback and select ideas in separate resume commands.")
                edits = (
                    TypeAdapter(dict[str, Idea]).validate_json(args.edit_ideas.read_bytes())
                    if args.edit_ideas else {}
                )
                Supervisor.approve(state, args.select, edits)
                store.save(state)
            elif not has_feedback and state.stage in {"awaiting_selection", "complete"}:
                publish(state, store)
                return
        backend, model = select_backend(args, state)
        def progress(message: str) -> None:
            print(message, file=sys.stderr, flush=True)

        async with httpx.AsyncClient(timeout=20.0) as client:
            if state is None:
                budget = Budget(
                    max_ideas=args.max_ideas, workers=args.workers, max_rounds=args.max_rounds,
                    matches_per_round=args.matches_per_round,
                    max_matches_per_idea=args.max_matches_per_idea, debate_turns=args.debate_turns,
                    new_ideas_per_round=args.new_ideas_per_round,
                )
                research = read_input(args.input) if args.input else ResearchInput(research_goal=args.goal)
                if args.journal:
                    research.journals = args.journal
                documents = get_documents(research, args.attach)
                if args.literature == "corpus" and not documents:
                    raise ValueError("Provide at least one attachment in corpus mode.")
                agents = Agents(model, Literature(client, args.literature, documents, research.journals))
                supervisor = Supervisor(agents, store, progress)
                state = await supervisor.start_ideation(research, budget, backend, model.model)
            else:
                agents = Agents(model, Literature(client, state.literature_mode, state.documents, state.input.journals))
                supervisor = Supervisor(agents, store, progress)
                changed_backend = (state.backend, state.backend_model) != (backend, model.model)
                state.backend, state.backend_model = backend, model.model
                if has_feedback:
                    await refine(args, state, agents, store)
                    agents.literature.documents = state.documents
                elif changed_backend:
                    store.save(state)
            await supervisor.run(state)
        publish(state, store)


def main() -> int:
    args = parser().parse_args()
    load_dotenv(args.env_file, override=False)
    try:
        if args.command == "serve":
            from .web import serve

            def web_backend(name, state):
                options = argparse.Namespace(
                    backend=name or (args.backend if state is None else None),
                    model=args.model if state is None else None,
                )
                return select_backend(options, state)

            serve(args.port, args.runs_dir.resolve(), web_backend)
            return 0
        asyncio.run(process(args))
    except (ModelError, OSError, RuntimeError, ValueError, httpx.HTTPError) as error:
        print(f"Co-Scientist: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if args.command != "serve":
            print("Co-Scientist interrupted. Resume from the saved checkpoint.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
