from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BackendName = Literal["claude", "codex", "deepseek"]
SURVEY_PAPER_COUNT = 15


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Document(Record):
    name: str
    text: str


class ResearchInput(Record):
    research_goal: str = Field(min_length=1)
    preferences: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    scientist_hypotheses: list[str] = Field(default_factory=list)
    scientist_feedback: list[str] = Field(default_factory=list)
    attachments: list[str] = Field(default_factory=list)
    journals: list[str] = Field(default_factory=list)


class Plan(Record):
    research_title: str
    research_goal: str
    preferences: list[str]
    attributes: list[str]
    constraints: list[str]
    evaluation_criteria: list[str]
    scope_supported: bool
    scope_reason: str


class Source(Record):
    id: str
    title: str
    authors: str = ""
    year: str = ""
    publication_date: str = ""
    doi: str = ""
    pmid: str = ""
    pmcid: str = ""
    journal: str = ""
    journal_abbreviation: str = ""
    issns: list[str] = Field(default_factory=list)
    publication_type: str = ""
    pages: str = ""
    arxiv_id: str = ""
    url: str = ""
    evidence: str = ""
    evidence_type: Literal["metadata", "abstract", "introduction", "full_text", "user_document"]
    evidence_url: str = ""


class Queries(Record):
    queries: list[str] = Field(min_length=1, max_length=4)


class LiteratureReview(Record):
    synthesis: str
    source_ids: list[str]


class SurveyTopic(Record):
    question: str = Field(min_length=1)
    queries: list[str] = Field(min_length=1, max_length=3)


class SurveyScope(Record):
    broad_field: str = Field(min_length=1)
    subfield: str = Field(min_length=1)
    technical_paradigms: list[str] = Field(min_length=1, max_length=6)
    comparison_dimensions: list[str] = Field(min_length=2, max_length=12)
    topics: list[SurveyTopic] = Field(min_length=3, max_length=5)


class SurveySearch(Record):
    source_ids: list[str]
    status: Literal["searched", "corpus"]


class FullTextNote(Record):
    notes: str = Field(min_length=1, max_length=1100)


class SurveyObservation(Record):
    dimension: str
    observation: str = Field(max_length=700)


class SurveyPaper(Record):
    relevant: bool
    observations: list[SurveyObservation] = Field(max_length=12)


class SurveyReading(Record):
    status: Literal["full_text", "user_document", "unavailable"]
    url: str = ""
    notes: list[str] = Field(default_factory=list)
    paper: SurveyPaper | None = None


class SurveyFinding(Record):
    claim: str
    evidence_type: Literal["finding", "conflict", "limitation"]
    source_ids: list[str]


class SurveyGap(Record):
    question: str = Field(min_length=1)
    rationale: str
    source_ids: list[str]
    counterevidence_source_ids: list[str]
    falsification: str = Field(min_length=1)


class SurveyCell(Record):
    subject: str
    observation: str
    source_ids: list[str]


class SurveyDimension(Record):
    dimension: str
    cells: list[SurveyCell] = Field(max_length=SURVEY_PAPER_COUNT)


class SurveySynthesis(Record):
    summary: str
    findings: list[SurveyFinding] = Field(max_length=18)
    gaps: list[SurveyGap] = Field(max_length=12)
    limitations: list[str]


class SurveyReport(SurveySynthesis):
    subjects: list[str] = Field(max_length=SURVEY_PAPER_COUNT)
    comparison: list[SurveyDimension] = Field(max_length=12)


class Idea(Record):
    title: str = Field(min_length=1, max_length=120)
    motivation: str = Field(min_length=1, max_length=350)
    main_idea: str = Field(min_length=1, max_length=600)


class IdeaDraft(Idea):
    source_ids: list[str]


class GroundedIdeaDraft(IdeaDraft):
    survey_gap_id: str
    falsification: str = Field(min_length=1, max_length=420)


class IdeaRound(Record):
    round: int
    ideas: dict[str, Idea]
    selected: dict[str, Idea]
    elo: dict[str, float] = Field(default_factory=dict)


class Proposal(Record):
    title: str = Field(min_length=1)
    introduction: str
    recent_findings_and_related_research: str
    hypothesis: str = Field(min_length=1)
    rationale_and_specificity: str
    experimental_design_and_validation: str
    source_ids: list[str]


class Review(Record):
    summary: str
    strengths: list[str]
    concerns: list[str]
    assumptions: list[str]
    source_ids: list[str]
    verdict: Literal["advance", "revise", "reject"]


class Turn(Record):
    contribution: str
    final_hypothesis: str | None = None
    winner: Literal[1, 2] | None = None


class Comparison(Record):
    rationale: str
    winner: Literal[1, 2]


class Similarity(Record):
    score: float = Field(ge=0, le=1)


class Feedback(Record):
    common_strengths: list[str]
    recurring_issues: list[str]
    guidance: list[str]
    unexplored_directions: list[str]


class ResearchArea(Record):
    title: str
    why_research: str
    what_to_research: str
    example_idea: str
    hypothesis_ids: list[str]


class Direction(Record):
    title: str
    summary: str
    rationale: str
    recent_findings: str
    areas_of_research: list[ResearchArea]


class ResearchContact(Record):
    research_direction: str
    name: str
    rationale: str
    source_ids: list[str]


class Overview(Record):
    main_research_directions: list[Direction]
    limitations: list[str]
    research_contacts: list[ResearchContact] = Field(default_factory=list)


class Hypothesis(Record):
    id: str
    proposal: Proposal | None = None
    idea: Idea | None = None
    strategy: str
    created_round: int
    parent_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    survey_gap_id: str = ""
    falsification: str = ""
    generation_debate: list[str] = Field(default_factory=list)
    reviews: dict[str, Review] = Field(default_factory=dict)
    elo: float | None = None
    matches: int = 0

    @model_validator(mode="after")
    def require_content(self):
        if self.idea is None and self.proposal is None:
            raise ValueError("A candidate requires an idea or a proposal.")
        return self

    @property
    def content(self) -> Idea | Proposal:
        if self.idea is not None:
            return self.idea
        assert self.proposal is not None
        return self.proposal

    @property
    def claim(self) -> str:
        content = self.content
        return content.main_idea if isinstance(content, Idea) else content.hypothesis


class Match(Record):
    hypothesis_ids: tuple[str, str]
    winner_id: str
    round: int
    mode: Literal["comparison", "debate"]
    scores_before: tuple[float, float]
    scores_after: tuple[float, float]
    transcript: list[str]


class Budget(Record):
    max_ideas: int = Field(default=20, ge=4)
    new_ideas_per_round: int | None = Field(default=None, ge=1)
    max_matches_per_idea: int = Field(default=5, ge=1)
    matches_per_round: int = Field(default=4, ge=1)
    max_rounds: int = Field(default=4, ge=1)
    workers: int = Field(default=3, ge=1)
    debate_turns: int = Field(default=4, ge=3, le=10)
    elo_k: float = Field(default=32.0, gt=0)
    meta_review_every: int = Field(default=1, ge=1)
    evolution_top: int = Field(default=5, ge=2)
    overview_top: int = Field(default=10, ge=1)


class Job(Record):
    agent: Literal["Survey", "Generation", "Reflection", "Ranking", "Evolution", "Proximity", "Meta-review", "Proposal"]
    action: str
    ids: list[str] = Field(default_factory=list)
    payload: str = ""


class State(Record):
    schema_version: Literal[1] = 1
    input: ResearchInput
    documents: list[Document]
    plan: Plan
    budget: Budget
    literature_mode: Literal["online", "corpus"]
    backend: BackendName = "claude"
    backend_model: str | None = None
    round: int = 1
    workflow: Literal["proposal", "idea"] = "proposal"
    review_each_round: bool = False
    stage: Literal[
        "survey", "candidates", "proximity", "ranking", "feedback", "awaiting_selection", "proposals", "overview", "complete",
    ] = "candidates"
    survey_goal: str = ""
    survey_venue_screened: bool = False
    survey_comparison_only: bool = False
    survey_scope: SurveyScope | None = None
    survey_searches: dict[str, SurveySearch] = Field(default_factory=dict)
    survey_readings: dict[str, SurveyReading] = Field(default_factory=dict)
    survey_report: SurveyReport | None = None
    hypotheses: dict[str, Hypothesis] = Field(default_factory=dict)
    approved_ideas: dict[str, Idea] = Field(default_factory=dict)
    idea_rounds: list[IdeaRound] = Field(default_factory=list)
    sources: dict[str, Source] = Field(default_factory=dict)
    proximity: dict[str, float] = Field(default_factory=dict)
    matches: list[Match] = Field(default_factory=list)
    feedback: Feedback | None = None
    pending: list[Job] = Field(default_factory=list)
    overview: Overview | None = None
    round_summaries: list[dict] = Field(default_factory=list)
    cycles: list[dict] = Field(default_factory=list)
