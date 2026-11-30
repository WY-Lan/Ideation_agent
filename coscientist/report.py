from .engine import ranked
from .models import Hypothesis, State
from .storage import RunStore, write_atomic, write_json


def proposal_candidates(state: State) -> list[Hypothesis]:
    if state.workflow == "idea":
        return [state.hypotheses[ref] for ref in state.approved_ideas]
    return ranked(state)


def write_ideas(state: State, store: RunStore) -> None:
    ideas = []
    lines = [f"# {state.plan.research_title}", ""]
    for candidate in ranked(state):
        if candidate.idea is not None:
            idea = candidate.idea
            ideas.append({"id": candidate.id, **idea.model_dump(mode="json")})
            lines.extend([
                f"## {candidate.id}", "",
                f"**Title:** {idea.title}", "",
                f"**Motivation:** {idea.motivation}", "",
                f"**Main Idea:** {idea.main_idea}", "",
            ])
    if ideas:
        lines.extend(["Select one or more IDs with `resume --select ID` to generate proposals.", ""])
    else:
        lines.append("No ideas passed review. Use `resume --feedback` to continue ideation.")
    if state.idea_rounds and not state.review_each_round:
        rounds = [f"# {state.plan.research_title}", "", "## Research Prompt", "", state.input.research_goal, ""]
        for snapshot in state.idea_rounds:
            rounds.extend([f"## Round {snapshot.round}", ""])
            for ref, idea in snapshot.ideas.items():
                score = snapshot.elo.get(ref)
                elo = f"{score:.2f}" if score is not None else "—"
                rounds.extend([
                    f"### {ref}", "",
                    f"**Title:** {idea.title}", "",
                    f"**Motivation:** {idea.motivation}", "",
                    f"**Main Idea:** {idea.main_idea}", "",
                    f"**End-of-round Elo:** {elo}", "",
                ])
        write_atomic(store.directory / "idea_rounds.md", "\n".join(rounds).rstrip() + "\n")
        lines.extend(["", "[Ideas generated in each round](idea_rounds.md)"])
    write_json(store.directory / "ideas.json", {
        "research_goal": state.input.research_goal,
        "ideas": ideas,
        "rounds": [snapshot.model_dump(mode="json") for snapshot in state.idea_rounds],
    })
    write_atomic(store.directory / "ideas.md", "\n".join(lines).rstrip() + "\n")


def markdown(state: State) -> str:
    lines = [f"# {state.plan.research_title}", "", "## Scientist research goal", "", state.input.research_goal]
    plan_fields = [
        ("Preferences", state.plan.preferences),
        ("Attributes", state.plan.attributes),
        ("Constraints", state.plan.constraints),
        ("Evaluation criteria", state.plan.evaluation_criteria),
    ]
    lines.extend(["", "## Parsed research plan configuration", ""])
    for label, values in plan_fields:
        lines.append(f"- **{label}** · {', '.join(values) or '—'}")
    if state.input.journals:
        lines.append(f"- **Literature journals** · {', '.join(state.input.journals)}")

    lines.extend(["", "## Main Research Directions", ""])
    if state.overview:
        for direction in state.overview.main_research_directions:
            lines.append(f"- **{direction.title}** · {direction.summary}")
        for direction in state.overview.main_research_directions:
            lines.extend([
                "", f"### {direction.title}", "",
                f"- **Rationale** · {direction.rationale}",
                f"- **Recent Findings** · {direction.recent_findings}",
                "- **Areas of Research**",
            ])
            for area in direction.areas_of_research:
                lines.extend([
                    f"  - **{area.title}**",
                    f"    - **Why Research?** {area.why_research}",
                    f"    - **What to Research?** {area.what_to_research}",
                    f"    - **Example Idea** · {area.example_idea}",
                ])
                if area.hypothesis_ids:
                    lines.append(f"    - **Hypotheses** · {', '.join(area.hypothesis_ids)}")
        if state.overview.limitations:
            lines.extend(["", "### Limitations", ""])
            lines.extend(f"- {item}" for item in state.overview.limitations)
        if state.overview.research_contacts:
            lines.extend(["", "### Research contacts", ""])
            for contact in state.overview.research_contacts:
                lines.append(
                    f"- **{contact.research_direction}** · {contact.name}. "
                    f"{contact.rationale} ({', '.join(contact.source_ids)})"
                )
    else:
        lines.append("No hypothesis passed the reviews. See state.json for the individual assessments.")

    heading = "Selected ideas and proposals" if state.workflow == "idea" else "Ranked hypotheses and proposals"
    lines.extend(["", f"## {heading}", ""])
    sections = (
        ("Introduction", "introduction"),
        ("Recent findings and related research", "recent_findings_and_related_research"),
        ("Hypothesis", "hypothesis"),
        ("Rationale and specificity", "rationale_and_specificity"),
        ("Experimental design and validation", "experimental_design_and_validation"),
    )
    candidates = proposal_candidates(state)
    for index, idea in enumerate(candidates, 1):
        proposal = idea.proposal
        if proposal is None:
            continue
        lines.extend([
            f"### {index}. {proposal.title} ({idea.id})", "",
            f"Elo {idea.elo:.1f} · {idea.matches} matches", "",
        ])
        for heading, field in sections:
            lines.extend([f"#### {heading}", "", getattr(proposal, field), ""])
        if idea.source_ids:
            lines.extend([f"Evidence · {', '.join(idea.source_ids)}", ""])

    lines.extend(["## Sources", ""])
    source_ids = list(dict.fromkeys(source for idea in candidates for source in idea.source_ids))
    for ref in source_ids:
        source = state.sources[ref]
        title = " ".join(source.title.split())
        citation = f"[{title}]({source.url})" if source.url else title
        evidence = source.evidence_type
        if source.evidence_url and source.evidence_url != source.url:
            evidence = f"[{evidence}]({source.evidence_url})"
        fields = [ref, citation, source.journal, evidence]
        lines.append("- " + " · ".join(field for field in fields if field))

    return "\n".join(lines).rstrip() + "\n"


def write_report(state: State, store: RunStore) -> None:
    candidates = proposal_candidates(state)
    source_ids = list(dict.fromkeys(ref for idea in candidates for ref in idea.source_ids))
    excluded = {"idea"}
    if state.survey_report is None:
        excluded.update(("survey_gap_id", "falsification"))
    result = {
        "scientist_research_goal": state.input.research_goal,
        "backend": state.backend,
        "backend_model": state.backend_model,
        "literature_journals": state.input.journals,
        "research_plan_configuration": state.plan.model_dump(mode="json"),
        "research_overview": state.overview.model_dump(mode="json") if state.overview else None,
        "ranked_hypotheses": [candidate.model_dump(mode="json", exclude=excluded) for candidate in candidates],
        "sources": [state.sources[ref].model_dump(mode="json") for ref in source_ids],
        "tournament_summary": state.round_summaries,
    }
    if state.workflow == "idea":
        result["approved_ideas"] = {ref: idea.model_dump(mode="json") for ref, idea in state.approved_ideas.items()}
    write_json(store.directory / "result.json", result)
    write_atomic(store.directory / "research_overview.md", markdown(state))
