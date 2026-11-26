import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from coscientist.__main__ import refine
from coscientist.agents import Agents
from coscientist.backend import ClaudeBackend, ModelError
from coscientist.engine import Supervisor, ranked, update_elo
from coscientist.literature import CROSSREF, Literature, PMC
from coscientist.models import Budget, Comparison, Document, State
from coscientist.report import write_report
from coscientist.storage import RunStore, read_input


class ScriptedBackend:
    def __init__(self):
        self.operations = []
        self.fail_once = ""
        self.proposals = 0

    async def ask(self, operation, prompt, schema):
        self.operations.append(operation)
        if operation == self.fail_once:
            self.fail_once = ""
            raise ModelError("injected interruption")
        values = {
            "Plan": {
                "research_title": "ALS and nucleoporin phosphorylation",
                "research_goal": "Explain the role of phosphorylation in ALS.",
                "preferences": ["Detailed mechanism"], "attributes": ["Novelty", "Feasibility"],
                "constraints": ["Include a feasible experiment"],
                "evaluation_criteria": ["Plausibility", "Novelty", "Testability"],
                "scope_supported": True, "scope_reason": "",
            },
            "Queries": {"queries": ["ALS nucleoporin phosphorylation"]},
            "LiteratureReview": {"synthesis": "Supplied source summary.", "source_ids": []},
            "Review": {
                "summary": "Fixture review", "strengths": ["testability"], "concerns": [],
                "assumptions": [], "source_ids": ["fake-source"], "verdict": "advance",
            },
            "Turn": {"contribution": "Fixture expert turn", "winner": 1},
            "Similarity": {"score": 0.25},
            "Comparison": {"rationale": "Fixture rationale", "winner": 1},
            "Feedback": {
                "common_strengths": ["testability"], "recurring_issues": ["validation"],
                "guidance": ["include negative controls"], "unexplored_directions": ["alternative mechanism"],
            },
            "Overview": {
                "main_research_directions": [{
                    "title": "Fixture direction", "summary": "Fixture summary", "rationale": "Fixture rationale",
                    "recent_findings": "Fixture findings",
                    "areas_of_research": [{
                        "title": "Fixture area", "why_research": "Fixture why",
                        "what_to_research": "Fixture what", "example_idea": "Fixture test",
                        "hypothesis_ids": ["H001", "nonexistent"],
                    }],
                }],
                "limitations": ["Scripted model response"],
            },
        }
        if schema.__name__ == "Proposal":
            self.proposals += 1
            return schema(
                title=f"Fixture hypothesis {self.proposals}", introduction="Introduction.",
                recent_findings_and_related_research="Prior findings.", hypothesis="A synthetic hypothesis.",
                rationale_and_specificity="Testable mechanism.", experimental_design_and_validation="Validation.",
                source_ids=["fake-source"],
            )
        if operation == "generation.debate_turn":
            return schema(contribution="Fixture generation turn", final_hypothesis="Fixture draft")
        return schema.model_validate(values[schema.__name__])


class CoScientistWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_paper_workflow_checkpoint_and_input_output_contract(self):
        backend = ScriptedBackend()
        research = read_input(Path("examples/supplement-10.1.json"))
        documents = [Document(name="fixture.md", text="A fixture for local literature retrieval.")]
        budget = Budget(max_ideas=11, max_rounds=2, max_matches_per_idea=3, matches_per_round=4)
        async with httpx.AsyncClient() as client, tempfile_context() as directory:
            agents = Agents(backend, Literature(client, "corpus", documents))
            state = State(
                input=research, documents=documents, plan=await agents.plan(research, documents),
                budget=budget, literature_mode="corpus",
            )
            store = RunStore(directory)
            Supervisor.begin(state)
            store.save(state)
            backend.fail_once = "reflection.full"
            with self.assertRaises(ModelError):
                await Supervisor(agents, store).run(state)
            recovered = store.load()
            self.assertEqual(len(recovered.hypotheses), 4)
            self.assertTrue(any(job.action == "full" for job in recovered.pending))

            await Supervisor(agents, store).run(recovered)
            self.assertEqual(recovered.stage, "complete")
            self.assertEqual(backend.operations.count("generation.literature"), 1)
            self.assertEqual(len(recovered.round_summaries), 2)
            self.assertIn("evolution.combination", backend.operations)
            self.assertIn("reflection.deep_verification", backend.operations)
            self.assertIn("reflection.observation", backend.operations)
            self.assertIn("reflection.recurrent", backend.operations)
            self.assertIn("ranking.debate_turn", backend.operations)
            self.assertIn("ranking.comparison", backend.operations)
            self.assertTrue(recovered.proximity)
            self.assertEqual(backend.proposals, len(recovered.hypotheses))
            self.assertTrue(any(idea.parent_ids for idea in recovered.hypotheses.values()))
            self.assertTrue(all(idea.matches <= 3 for idea in ranked(recovered)))
            self.assertNotIn("fake-source", {ref for idea in ranked(recovered) for ref in idea.source_ids})
            for match in recovered.matches:
                self.assertAlmostEqual(sum(match.scores_before), sum(match.scores_after))

            write_report(recovered, store)
            markdown = (directory / "research_overview.md").read_text()
            output = json.loads((directory / "result.json").read_text())
            for heading in (
                "Scientist research goal", "Parsed research plan configuration", "Hypothesis",
                "Main Research Directions", "Why Research?", "What to Research?", "Example Idea",
                "Experimental design and validation",
            ):
                self.assertIn(heading, markdown)
            self.assertEqual(output["scientist_research_goal"], research.research_goal)
            area = output["research_overview"]["main_research_directions"][0]["areas_of_research"][0]
            self.assertNotIn("nonexistent", area["hypothesis_ids"])

            await refine(
                Namespace(
                    additional_rounds=1, additional_ideas=2, goal=None, attach=[],
                    feedback=["Include a negative control."],
                    add_hypothesis=["A scientist-supplied fixture claim."],
                ),
                recovered, agents, store,
            )
            continuation = store.load()
            self.assertEqual(continuation.input.scientist_feedback, ["Include a negative control."])
            self.assertEqual(continuation.cycles[0]["through_round"], 2)
            await Supervisor(agents, store).run(continuation)
            self.assertIn("generation.scientist", backend.operations)
            self.assertEqual(continuation.stage, "complete")

    async def test_online_literature_reconciles_crossref_and_europe_pmc(self):
        def route(request):
            if str(request.url).startswith(f"{PMC}/search"):
                return httpx.Response(200, json={"resultList": {"result": [{
                    "source": "MED", "id": "123", "doi": "10.1/demo",
                    "title": "Retrieved study", "abstractText": "<b>Evidence</b> excerpt.",
                }]}})
            if str(request.url).startswith(CROSSREF):
                return httpx.Response(200, json={"message": {"items": [{
                    "DOI": "10.1/demo", "title": ["Retrieved study"],
                }]}})
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(route)) as client:
            sources = await Literature(client, "online", []).find(["ALS nucleoporin"])
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].evidence, "Evidence excerpt.")
        self.assertEqual(sources[0].evidence_type, "abstract")

    def test_initial_elo_update(self):
        self.assertEqual(update_elo(1200, 1200, True, 32), (1216, 1184))

    async def test_model_json_accepts_padded_keys_and_retries_ambiguous_keys(self):
        backend = ClaudeBackend("test-model", "https://example.com", "test-key")
        responses = AsyncMock(side_effect=[
            '{"winner": 1, " winner": 2, "rationale": "ambiguous"}',
            '{" winner ": 1, "rationale": "valid"}',
        ])
        with patch.object(ClaudeBackend, "_query", responses):
            result = await backend.ask("ranking.comparison", "Compare the candidates.", Comparison)
        self.assertEqual(result.winner, 1)
        self.assertIn("ambiguous field names", responses.call_args.args[1])


class tempfile_context:
    def __init__(self):
        self.directory = tempfile.TemporaryDirectory()

    async def __aenter__(self):
        return Path(self.directory.name)

    async def __aexit__(self, *exception):
        self.directory.cleanup()


if __name__ == "__main__":
    unittest.main()
