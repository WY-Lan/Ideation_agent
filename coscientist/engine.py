import asyncio
import hashlib
from collections import Counter
from itertools import combinations

from .agents import EVOLUTION, GENERATION, Agents
from .literature import merge_source
from .models import BackendName, Budget, GroundedIdeaDraft, Hypothesis, Idea, IdeaDraft, IdeaRound, Job, Match, ResearchInput, State, SurveySearch
from .storage import RunStore
from .survey import reading_sources
from .survey_export import write_survey

REVIEW_SEQUENCE = ("deep_verification", "observation", "simulation")
DUPLICATE_SIMILARITY = 0.97


def candidate_pair(ids) -> str:
    return "|".join(sorted(ids))


def ranked(state: State) -> list[Hypothesis]:
    return sorted(
        (idea for idea in state.hypotheses.values() if idea.elo is not None),
        key=lambda idea: (-idea.elo, -idea.matches, idea.id),
    )


def update_elo(first: float, second: float, first_wins: bool, k: float) -> tuple[float, float]:
    expected = 1 / (1 + 10 ** ((second - first) / 400))
    delta = k * (float(first_wins) - expected)
    return first + delta, second - delta


class Supervisor:
    def __init__(self, agents: Agents, store: RunStore, progress=lambda _: None):
        self.agents = agents
        self.store = store
        self.progress = progress

    async def start_ideation(
        self, research: ResearchInput, budget: Budget, backend: BackendName, model: str | None,
        *, review_each_round: bool = False,
    ) -> State:
        literature = self.agents.literature
        plan = await self.agents.plan(research, literature.documents)
        if not plan.scope_supported:
            raise ValueError(f"Research goal outside supported scope: {plan.scope_reason}")
        state = State(
            input=research, documents=literature.documents, plan=plan, budget=budget,
            literature_mode=literature.mode, backend=backend, backend_model=model,
            workflow="idea", review_each_round=review_each_round,
        )
        self.begin(state, include_survey=True)
        self.store.save(state)
        return state

    async def run(self, state: State) -> None:
        while state.stage not in {"awaiting_selection", "complete"}:
            if not state.pending:
                self.advance(state)
                self.store.save(state)
                continue

            jobs = state.pending[:state.budget.workers]
            results = await asyncio.gather(
                *(self.execute(state, job) for job in jobs), return_exceptions=True
            )
            failures = []
            for job, result in zip(jobs, results, strict=True):
                if isinstance(result, BaseException):
                    failures.append(result)
                    continue
                state.pending.remove(job)
                self.commit(state, job, result)
                self.store.save(state)
                self.progress(f"round {state.round} · {job.agent}/{job.action} completed")
            if failures:
                raise failures[0]

    async def execute(self, state: State, job: Job):
        ideas = [state.hypotheses[ref] for ref in job.ids]
        if job.agent == "Survey":
            if job.action == "scope":
                return await self.agents.survey.scope(state)
            if job.action == "search":
                return await self.agents.survey.search(state, job.payload)
            if job.action == "read":
                return await self.agents.survey.read_source(state, job.payload)
            return await self.agents.survey.synthesize(state)
        if job.agent == "Generation":
            return await self.agents.generate(state, job.action, job.payload)
        if job.agent == "Proposal":
            return await self.agents.propose(state, ideas[0])
        if job.agent == "Reflection":
            return await self.agents.review(state, ideas[0], job.action)
        if job.agent == "Ranking":
            return await self.agents.compare(state, *ideas, debate=job.action == "debate")
        if job.agent == "Evolution":
            return await self.agents.evolve(state, ideas, job.action)
        if job.agent == "Proximity":
            return await self.agents.proximity(state, *ideas)
        if job.action == "feedback":
            return await self.agents.feedback(state)
        return await self.agents.overview(state, ideas)

    def commit(self, state: State, job: Job, result) -> None:
        if job.agent == "Survey":
            if job.action == "scope":
                state.survey_scope = result
            elif job.action == "search":
                for source in result:
                    old_source = state.sources.get(source.id)
                    state.sources[source.id] = merge_source(old_source, source) if old_source else source
                state.survey_searches[job.payload] = SurveySearch(
                    source_ids=[source.id for source in result],
                    status="corpus" if state.literature_mode == "corpus" else "searched",
                )
            elif job.action == "read":
                state.survey_readings[job.payload] = result
            else:
                state.survey_report = result
                state.survey_venue_screened = True
        elif job.agent in {"Generation", "Evolution"}:
            content, sources, transcript = result
            is_idea = isinstance(content, IdeaDraft)
            identity = f"H{len(state.hypotheses) + 1:03d}"
            state.hypotheses[identity] = Hypothesis(
                id=identity,
                idea=Idea.model_validate(content.model_dump(include=set(Idea.model_fields))) if is_idea else None,
                proposal=None if is_idea else content,
                strategy=f"{job.agent}/{job.action}",
                created_round=state.round,
                parent_ids=job.ids,
                source_ids=content.source_ids.copy(),
                survey_gap_id=content.survey_gap_id if isinstance(content, GroundedIdeaDraft) else "",
                falsification=content.falsification if isinstance(content, GroundedIdeaDraft) else "",
                generation_debate=transcript,
            )
            for source in sources:
                state.sources[source.id] = source
            state.pending.append(Job(agent="Reflection", action="initial", ids=[identity]))
        elif job.agent == "Proposal":
            proposal, sources = result
            idea = state.hypotheses[job.ids[0]]
            idea.proposal = proposal
            idea.source_ids = list(dict.fromkeys(idea.source_ids + proposal.source_ids))
            for source in sources:
                state.sources[source.id] = source
        elif job.agent == "Reflection":
            review, sources = result
            idea = state.hypotheses[job.ids[0]]
            idea.reviews[job.action] = review
            for source in sources:
                state.sources[source.id] = source
            idea.source_ids = list(dict.fromkeys(idea.source_ids + review.source_ids))
            if job.action == "initial" and review.verdict != "reject":
                state.pending.append(Job(agent="Reflection", action="full", ids=job.ids))
            if state.workflow == "proposal" and job.action == "full" and review.verdict != "reject":
                state.pending.extend(Job(agent="Reflection", action=mode, ids=job.ids) for mode in REVIEW_SEQUENCE)
        elif job.agent == "Proximity":
            state.proximity[candidate_pair(job.ids)] = result
        elif job.agent == "Ranking":
            winner, transcript = result
            first, second = (state.hypotheses[ref] for ref in job.ids)
            before = (first.elo, second.elo)
            after = update_elo(*before, winner == 1, state.budget.elo_k)
            first.elo, second.elo = after
            first.matches += 1
            second.matches += 1
            state.matches.append(Match(
                hypothesis_ids=tuple(job.ids),
                winner_id=job.ids[winner - 1],
                round=state.round,
                mode=job.action,
                scores_before=before,
                scores_after=after,
                transcript=transcript,
            ))
        elif job.action == "feedback":
            state.feedback = result
            state.pending.extend(
                Job(agent="Reflection", action="recurrent", ids=[idea.id])
                for idea in ranked(state)[:2]
            )
        else:
            identifiers = set(job.ids)
            for direction in result.main_research_directions:
                for area in direction.areas_of_research:
                    area.hypothesis_ids = [ref for ref in area.hypothesis_ids if ref in identifiers]
            state.overview = result

    def advance(self, state: State) -> None:
        if state.stage == "survey":
            if state.survey_scope is None:
                state.pending.append(Job(agent="Survey", action="scope"))
                return
            remaining = [str(index) for index in range(len(state.survey_scope.topics))
                         if str(index) not in state.survey_searches]
            if remaining:
                state.pending.extend(Job(agent="Survey", action="search", payload=index) for index in remaining)
            else:
                unread = [ref for ref in reading_sources(state, local_only=self.agents.survey.literature.mode == "corpus")
                          if ref not in state.survey_readings or
                          (state.survey_readings[ref].notes and state.survey_readings[ref].paper is None)]
                if unread:
                    state.survey_report = None
                    state.pending.extend(Job(agent="Survey", action="read", payload=ref) for ref in unread[:state.budget.workers])
                elif state.survey_report is None:
                    state.pending.append(Job(agent="Survey", action="synthesize"))
                else:
                    write_survey(state, self.store)
                    state.stage = "candidates"
                    self.begin(state)
        elif state.stage == "candidates":
            state.stage = "proximity"
            eligible = self.eligible(state)
            state.pending.extend(
                Job(agent="Proximity", action="score", ids=[first.id, second.id])
                for first, second in combinations(eligible, 2)
                if candidate_pair((first.id, second.id)) not in state.proximity
            )
        elif state.stage == "proximity":
            self.admit(state)
            state.stage = "ranking"
        elif state.stage == "ranking":
            remaining = state.budget.matches_per_round - sum(match.round == state.round for match in state.matches)
            jobs = self.match_jobs(state, remaining)
            if jobs:
                state.pending.extend(jobs)
            else:
                state.stage = "feedback"
                if state.round % state.budget.meta_review_every == 0 or self.finished(state):
                    state.pending.append(Job(agent="Meta-review", action="feedback"))
        elif state.stage == "feedback":
            self.admit(state)
            top = ranked(state)
            state.round_summaries.append({
                "round": state.round,
                "ideas": len(state.hypotheses),
                "admitted": len(top),
                "matches": len(state.matches),
                "best_elo": top[0].elo if top else None,
                "top_ten_average_elo": sum(idea.elo for idea in top[:10]) / len(top[:10]) if top else None,
            })
            if state.workflow == "idea" and not state.review_each_round:
                state.idea_rounds.append(IdeaRound(
                    round=state.round,
                    ideas={
                        candidate.id: candidate.idea.model_copy(deep=True)
                        for candidate in state.hypotheses.values()
                        if candidate.created_round == state.round and candidate.idea is not None
                    },
                    selected={},
                    elo={candidate.id: candidate.elo for candidate in top},
                ))
            if state.review_each_round or self.finished(state):
                if state.workflow == "idea":
                    state.stage = "awaiting_selection"
                else:
                    self.schedule_overview(state, [idea.id for idea in top[:state.budget.overview_top]])
            else:
                self.schedule_round(state)
        elif state.stage == "proposals":
            self.schedule_overview(state, list(state.approved_ideas))
        elif state.stage == "overview":
            state.stage = "complete"

    @staticmethod
    def schedule_overview(state: State, ids: list[str]) -> None:
        state.stage = "overview"
        if ids:
            state.pending.append(Job(agent="Meta-review", action="overview", ids=ids))

    @staticmethod
    def selected_ideas(state: State, selected: list[str], edits: dict[str, Idea]) -> tuple[dict[str, Idea], dict[str, Idea]]:
        if state.stage != "awaiting_selection":
            raise ValueError("This run is not awaiting idea selection.")
        available = {candidate.id: candidate.idea for candidate in ranked(state) if candidate.idea is not None}
        unknown = set(selected) - available.keys()
        if unknown:
            raise ValueError(f"Select IDs from ideas.md. Unavailable IDs: {', '.join(sorted(unknown))}.")
        unselected = edits.keys() - set(selected)
        if unselected:
            raise ValueError(f"Edits require selection of these IDs: {', '.join(sorted(unselected))}.")
        confirmed = {
            ref: edits.get(ref, available[ref]).model_copy(deep=True) for ref in dict.fromkeys(selected)
        }
        return available, confirmed

    @classmethod
    def approve(cls, state: State, selected: list[str], edits: dict[str, Idea]) -> None:
        if not selected:
            raise ValueError("Select at least one idea ID.")
        available, state.approved_ideas = cls.selected_ideas(state, selected, edits)
        if state.review_each_round:
            state.idea_rounds.append(IdeaRound(round=state.round, ideas=available, selected=state.approved_ideas))
        state.stage = "proposals"
        state.pending = [Job(agent="Proposal", action="expand", ids=[ref]) for ref in state.approved_ideas]

    @classmethod
    def continue_ideation(cls, state: State, selected: list[str], edits: dict[str, Idea], feedback: str) -> None:
        if not state.review_each_round:
            raise ValueError("This run does not use per-round review.")
        available, confirmed = cls.selected_ideas(state, selected, edits)
        if available and not confirmed:
            raise ValueError("Select at least one idea to carry into the next round.")
        state.idea_rounds.append(IdeaRound(round=state.round, ideas=available, selected=confirmed))
        state.round += 1
        state.stage = "candidates"
        if feedback:
            state.input.scientist_feedback.append(feedback)

        revised = {ref for ref, idea in confirmed.items() if idea != available[ref]}
        for ref in revised:
            candidate = state.hypotheses[ref]
            candidate.idea = confirmed[ref]
            candidate.elo = None
            candidate.matches = 0
            candidate.reviews.clear()
            candidate.source_ids.clear()
            candidate.survey_gap_id = ""
            candidate.falsification = ""
        state.proximity = {
            pair: score for pair, score in state.proximity.items() if revised.isdisjoint(pair.split("|"))
        }
        new_jobs = [Job(agent="Evolution", action="grounding", ids=[ref]) for ref in confirmed]
        new_jobs.append(Job(agent="Generation", action="research_expansion"))
        if not confirmed:
            new_jobs.extend(Job(agent="Generation", action=kind) for kind in GENERATION if kind != "research_expansion")
        state.pending = [
            Job(agent="Reflection", action="initial", ids=[ref]) for ref in confirmed if ref in revised
        ] + new_jobs
        state.budget.max_rounds = state.round
        state.budget.max_ideas = len(state.hypotheses) + len(new_jobs)

    @staticmethod
    def eligible(state: State) -> list[Hypothesis]:
        required = {"initial", "full"}
        if state.workflow == "proposal":
            required.update(REVIEW_SEQUENCE)
        return [
            idea for idea in state.hypotheses.values()
            if required <= idea.reviews.keys()
            and all(idea.reviews[kind].verdict != "reject" for kind in required)
            and (not idea.reviews.get("recurrent") or idea.reviews["recurrent"].verdict != "reject")
        ]

    def admit(self, state: State) -> None:
        eligible = self.eligible(state)
        allowed = {idea.id for idea in eligible}
        admitted = [idea for idea in ranked(state) if idea.id in allowed]
        for idea in state.hypotheses.values():
            if idea.id not in allowed:
                idea.elo = None
        for idea in eligible:
            if idea.elo is not None:
                continue
            similar = (
                state.proximity.get(candidate_pair((idea.id, incumbent.id)), 0)
                for incumbent in admitted
            )
            if max(similar, default=0.0) < DUPLICATE_SIMILARITY:
                idea.elo = 1200.0
                admitted.append(idea)

    @staticmethod
    def match_jobs(state: State, remaining: int) -> list[Job]:
        if remaining <= 0:
            return []
        top = ranked(state)
        leading = {idea.id for idea in top[:max(2, min(5, len(top) // 2))]}
        available = [idea for idea in top if idea.matches < state.budget.max_matches_per_idea]
        prior = Counter(candidate_pair(match.hypothesis_ids) for match in state.matches)
        current = {candidate_pair(match.hypothesis_ids) for match in state.matches if match.round == state.round}

        def priority(pair):
            first, second = pair
            pair_id = candidate_pair((first.id, second.id))
            return (
                prior[pair_id], min(first.matches, second.matches),
                -sum(idea.id in leading for idea in pair),
                -state.proximity.get(pair_id, 0.0), abs(first.elo - second.elo), pair_id,
            )

        jobs = []
        used = set()
        for first, second in sorted(combinations(available, 2), key=priority):
            pair_id = candidate_pair((first.id, second.id))
            if pair_id in current or first.id in used or second.id in used:
                continue
            used.update((first.id, second.id))
            order = [first.id, second.id]
            coin = hashlib.sha256(pair_id.encode()).digest()[0] + prior[pair_id]
            if coin % 2:
                order.reverse()
            mode = "debate" if first.id in leading and second.id in leading else "comparison"
            jobs.append(Job(agent="Ranking", action=mode, ids=order))
            if len(jobs) >= min(remaining, state.budget.workers):
                break
        return jobs

    @staticmethod
    def finished(state: State) -> bool:
        competing = ranked(state)
        below_limit = sum(idea.matches < state.budget.max_matches_per_idea for idea in competing)
        return (
            len(state.hypotheses) >= state.budget.max_ideas
            or state.round >= state.budget.max_rounds
            or (len(competing) >= 2 and below_limit < 2)
        )

    @staticmethod
    def begin(state: State, include_survey: bool = False) -> None:
        if include_survey:
            state.survey_goal = state.input.research_goal
            state.survey_comparison_only = True
            state.stage = "survey"
            state.pending = [Job(agent="Survey", action="scope")]
            return
        jobs = [
            Job(agent="Generation", action="scientist", payload=idea)
            for idea in state.input.scientist_hypotheses
        ]
        jobs.extend(Job(agent="Generation", action=strategy) for strategy in GENERATION)
        state.pending = jobs[:state.budget.max_ideas]

    @staticmethod
    def schedule_round(state: State) -> None:
        top = ranked(state)[:state.budget.evolution_top]
        current = state.round_summaries[-1]["best_elo"]
        earlier = state.round_summaries[-2]["best_elo"] if len(state.round_summaries) > 1 else None
        stagnated = current is not None and earlier is not None and current <= earlier + 1
        state.stage = "candidates"
        state.round += 1
        jobs: list[Job] = []
        if top:
            for index, strategy in enumerate(EVOLUTION):
                if strategy == "combination" and len(top) < 2:
                    continue
                if strategy == "combination":
                    parents = top[:2]
                elif strategy == "analogy":
                    parents = top[:3]
                else:
                    parents = [top[index % len(top)]]
                jobs.append(Job(agent="Evolution", action=strategy, ids=[idea.id for idea in parents]))
        jobs.insert(1, Job(agent="Generation", action="research_expansion"))
        if not top or not stagnated:
            jobs.insert(2, Job(agent="Generation", action="assumptions"))
        slots = state.budget.max_ideas - len(state.hypotheses)
        if state.budget.new_ideas_per_round is not None:
            slots = min(slots, state.budget.new_ideas_per_round)
        state.pending.extend(jobs[:slots])
