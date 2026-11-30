import asyncio
import json
import os
import re
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from coscientist.__main__ import parser, process, refine
from coscientist.agents import Agents
from coscientist.backend import ClaudeBackend, ModelError
from coscientist.engine import Supervisor, ranked, update_elo
from coscientist.literature import CROSSREF, Literature, PMC
from coscientist.models import Budget, Comparison, Document, State
from coscientist.report import write_report
from coscientist.storage import RunStore, locked_run, read_input
from coscientist.survey_export import SurveyExportError
from coscientist.web import RoundAction, StartRequest, WebRuns


class ScriptedBackend:
    def __init__(self):
        self.operations = []
        self.fail_once = ""
        self.proposals = 0
        self.proposal_prompts = []
        self.model = "scripted"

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
            "FullTextNote": {"notes": "Fixture reading notes. Matched controls inform the result."},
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
            "SurveyScope": {
                "broad_field": "Fixture science", "subfield": "Fixture subfield",
                "technical_paradigms": ["Measurements", "Comparisons"],
                "comparison_dimensions": ["Data", "Controls"],
                "topics": [
                    {"question": topic, "queries": [topic]}
                    for topic in ("Foundational work", "Related methods", "Conflicting evidence")
                ],
            },
        }
        if schema.__name__ == "Proposal":
            self.proposals += 1
            self.proposal_prompts.append(prompt)
            return schema(
                title=f"Fixture hypothesis {self.proposals}", introduction="Introduction.",
                recent_findings_and_related_research="Prior findings.", hypothesis="A synthetic hypothesis.",
                rationale_and_specificity="Testable mechanism.", experimental_design_and_validation="Validation.",
                source_ids=["fake-source"],
            )
        if schema.__name__ == "SurveyPaper":
            return schema(relevant=True, observations=[{"dimension": "Controls", "observation": "Known control"}])
        if schema.__name__ in {"SurveySynthesis", "GroundedIdeaDraft"}:
            source = re.search(r'"id"\s*:\s*"(doc-[a-z0-9]+)"', prompt)
            references = [source[1]] if source else []
            if schema.__name__ == "SurveySynthesis":
                return schema.model_validate({
                    "summary": "Reviewed the recorded evidence.",
                    "findings": [{"claim": "Fixture finding", "evidence_type": "finding", "source_ids": references}],
                    "gaps": [{
                        "question": "Can the control explain the result?", "rationale": "Control effects need testing.",
                        "source_ids": references, "counterevidence_source_ids": [],
                        "falsification": "The effect vanishes in a matched control.",
                    }],
                    "limitations": [],
                })
            return schema(
                title=f"Idea from {operation}", motivation="An unaddressed research gap.",
                main_idea=f"Test a distinct mechanism using {operation}.", source_ids=references,
                survey_gap_id="G01", falsification="The effect vanishes in a matched control.",
            )
        if schema.__name__ == "IdeaDraft":
            return schema(
                title=f"Idea from {operation}", motivation="An unaddressed research gap.",
                main_idea=f"Test a distinct mechanism using {operation}.",
                source_ids=["fake-source"],
            )
        if operation == "generation.debate_turn":
            return schema(contribution="Fixture generation turn", final_hypothesis="Fixture draft")
        return schema.model_validate(values[schema.__name__])


class CoScientistWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_web_rounds_use_confirmed_edits_and_wait_for_each_decision(self):
        backend = ScriptedBackend()
        document = Document(name="fixture.md", text="A synthetic source. " + "methods " * 1800 + "Final appendix marker.")
        async with tempfile_context() as directory:
            web = WebRuns(directory, lambda name, state: ("claude", backend))

            def retry_export(data, path):
                if exporter.call_count == 1:
                    raise SurveyExportError("injected Excel export failure")
                self.assertEqual(data["comparison_matrix"][:3], [
                    ["文献标题", document.name], ["发表时间", "未核实"], ["发表场所", "未核实"],
                ])
                self.assertEqual(data["comparison_matrix"][3], ["Data", "原文未提供可用结果"])
                self.assertEqual(data["comparison_matrix"][4], ["Controls", "Known control"])
                path.touch()

            async def settled(run_id, expected_error=""):
                for _ in range(250):
                    status = web.status(run_id)
                    if not status["busy"]:
                        self.assertEqual(status["error"], expected_error)
                        return status
                    await asyncio.sleep(0.02)
                self.fail("Web run did not pause.")

            with (
                patch("coscientist.web.Literature", side_effect=lambda client, *_: Literature(client, "corpus", [document])),
                patch.object(backend, "ask", wraps=backend.ask) as ask,
                patch("coscientist.survey_export.export_workbook", side_effect=retry_export) as exporter,
            ):
                run_id = web.start(StartRequest(prompt="Explore a synthetic research question."))
                failed = await settled(run_id, expected_error="injected Excel export failure")
                self.assertEqual(failed["stage"], "survey")
                self.assertFalse(failed["survey_available"])
                self.assertFalse(any(operation.startswith("generation.") for operation in backend.operations))
                self.assertIsNotNone(web.existing(run_id).load().survey_report)
                web.action(run_id, RoundAction(action="retry", round=1))
                first = await settled(run_id)
                self.assertEqual((first["round"], first["stage"]), (1, "awaiting_selection"))
                self.assertEqual(len(first["ideas"]), 4)
                self.assertTrue(first["survey_available"])
                self.assertLess(backend.operations.index("survey.synthesize"), backend.operations.index("generation.literature"))
                state = web.existing(run_id).load()
                self.assertEqual(len(state.survey_searches), 3)
                self.assertEqual(len(next(iter(state.survey_readings.values())).notes), 2)
                full_read_calls = [call.args[1] for call in ask.await_args_list if call.args[0] == "survey.read_full_text"]
                self.assertEqual(len(full_read_calls), 2)
                self.assertIn("Final appendix marker.", full_read_calls[-1])
                self.assertLess(backend.operations.index("survey.read_full_text"), backend.operations.index("survey.synthesize"))
                self.assertEqual({idea.survey_gap_id for idea in state.hypotheses.values()}, {"G01"})
                self.assertTrue(all(idea.falsification for idea in state.hypotheses.values()))
                self.assertEqual(backend.proposals, 0)
                parent = first["ideas"][0]
                revised = {
                    "title": "Human edited title", "motivation": "A clearer gap.",
                    "main_idea": "A core mechanism revised in the browser.",
                }
                web.action(run_id, RoundAction(
                    action="next", round=1, selected=[parent["id"]], edits={parent["id"]: revised},
                    feedback="Use existing measurements.",
                ))
                second = await settled(run_id)
                self.assertEqual((second["round"], second["stage"]), (2, "awaiting_selection"))
                self.assertEqual(second["history"][0]["ideas"][parent["id"]]["title"], parent["title"])
                self.assertEqual(second["history"][0]["selected"][parent["id"]], revised)
                grounded = next(
                    item for item in second["ideas"] if item["round"] == 2 and item["parent_ids"] == [parent["id"]]
                )
                evolution_prompt = next(call.args[1] for call in ask.await_args_list if call.args[0] == "evolution.grounding")
                self.assertIn(revised["main_idea"], evolution_prompt)
                self.assertIn("Use existing measurements.", evolution_prompt)
                self.assertIn("Research survey", evolution_prompt)
                self.assertEqual(backend.operations.count("survey.synthesize"), 1)
                self.assertEqual(backend.proposals, 0)
                with self.assertRaisesRegex(ValueError, "轮次已更新"):
                    web.action(run_id, RoundAction(action="next", round=1, selected=[parent["id"]]))

                web.action(run_id, RoundAction(action="propose", round=2, selected=[grounded["id"]]))
                complete = await settled(run_id)
                self.assertEqual(complete["stage"], "complete")
                self.assertEqual([item["id"] for item in complete["proposals"]], [grounded["id"]])
                self.assertTrue((directory / run_id / "research_overview.md").exists())

            older_id = "0" * 32
            older_directory = directory / older_id
            older_directory.mkdir()
            older_request = older_directory / "request.json"
            older_request.write_text(StartRequest(prompt="An earlier exploration.", backend="codex").model_dump_json())
            os.utime(older_request, (1, 1))
            invalid_directory = directory / ("1" * 32)
            invalid_directory.mkdir()
            (invalid_directory / "request.json").write_text("malformed")

            restored = WebRuns(directory, lambda *_: self.fail("Opening history must not start a model."))
            history = restored.list_runs()
            self.assertEqual([task["id"] for task in history], [run_id, older_id])
            self.assertEqual((history[0]["stage"], history[0]["round"]), ("complete", 2))
            self.assertEqual(history[0]["title"], complete["title"])
            self.assertEqual(history[0]["preview"], first["prompt"])
            self.assertEqual((history[1]["stage"], history[1]["backend"]), ("planning", "codex"))
            self.assertFalse(history[1]["busy"])
            self.assertEqual(restored.status(history[0]["id"])["proposals"], complete["proposals"])
            with locked_run(older_directory):
                self.assertTrue(restored.list_runs()[1]["busy"])

    async def test_ideation_waits_for_selection_and_resumes_only_approved_proposals(self):
        backend = ScriptedBackend()
        async with tempfile_context() as directory:
            attachment = directory / "fixture.md"
            attachment.write_text("A synthetic source for the workflow test.", encoding="utf-8")
            out = directory / "run"
            store = RunStore(out)
            resume = ["resume", "--out", str(out)]
            with (
                patch("coscientist.__main__.select_backend", return_value=("claude", backend)) as select_backend,
                patch("coscientist.survey_export.export_workbook", side_effect=lambda data, path: path.touch()),
                redirect_stdout(StringIO()), redirect_stderr(StringIO()),
            ):
                await process(parser().parse_args([
                    "run", "--goal", "Investigate a synthetic research question.", "--out", str(out),
                    "--literature", "corpus", "--attach", str(attachment), "--max-ideas", "6",
                    "--max-rounds", "2", "--new-ideas-per-round", "2", "--workers", "2",
                ]))
                waiting = store.load()
                self.assertEqual(waiting.stage, "awaiting_selection")
                self.assertIn("evolution.feasibility", backend.operations)
                self.assertIn("ranking.comparison", backend.operations)
                self.assertEqual(backend.proposals, 0)
                self.assertTrue(all(item.idea and item.proposal is None for item in waiting.hypotheses.values()))
                self.assertFalse((out / "result.json").exists())
                export = json.loads((out / "ideas.json").read_text(encoding="utf-8"))
                cards = export["ideas"]
                self.assertEqual(len(cards), 6)
                self.assertEqual(set(cards[0]), {"id", "title", "motivation", "main_idea"})
                self.assertEqual([snapshot["round"] for snapshot in export["rounds"]], [1, 2])
                self.assertEqual([len(snapshot["ideas"]) for snapshot in export["rounds"]], [4, 2])
                self.assertTrue(all(not snapshot["selected"] for snapshot in export["rounds"]))
                self.assertEqual(export["rounds"][-1]["elo"], {
                    candidate.id: candidate.elo for candidate in ranked(waiting)
                })
                rounds = (out / "idea_rounds.md").read_text(encoding="utf-8")
                self.assertIn("## Round 2", rounds)
                self.assertIn("### H006", rounds)
                markdown = (out / "ideas.md").read_text(encoding="utf-8")
                self.assertIn("**Title:**", markdown)
                self.assertIn("**Motivation:**", markdown)
                self.assertIn("**Main Idea:**", markdown)

                select_backend.reset_mock()
                await process(parser().parse_args(resume))
                with self.assertRaisesRegex(ValueError, "Unavailable IDs"):
                    await process(parser().parse_args(resume + ["--select", "H999"]))
                select_backend.assert_not_called()
                self.assertEqual(store.load().stage, "awaiting_selection")

                await process(parser().parse_args(resume + [
                    "--feedback", "Explore another mechanism.", "--additional-rounds", "1", "--additional-ideas", "1",
                ]))
                waiting = store.load()
                self.assertEqual((waiting.stage, waiting.round), ("awaiting_selection", 3))
                self.assertIn("H007", waiting.hypotheses)
                self.assertEqual(backend.proposals, 0)

                edits = directory / "edits.json"
                revised = {
                    "title": "Scientist-edited title", "motivation": "A narrower research gap.",
                    "main_idea": "Scientist-edited core mechanism.",
                }
                edits.write_text(json.dumps({"H003": revised}), encoding="utf-8")
                backend.fail_once = "proposal.expand"
                with self.assertRaisesRegex(ModelError, "injected interruption"):
                    await process(parser().parse_args(resume + [
                        "--select", "H003", "--select", "H001", "--edit-ideas", str(edits),
                    ]))
                expanding = store.load()
                self.assertEqual(expanding.stage, "proposals")
                self.assertEqual(list(expanding.approved_ideas), ["H003", "H001"])
                self.assertEqual(expanding.approved_ideas["H003"].model_dump(), revised)
                self.assertEqual([job.ids for job in expanding.pending], [["H003"]])
                self.assertEqual(backend.proposals, 1)

                await process(parser().parse_args(resume))
                completed = store.load()
                self.assertEqual(completed.stage, "complete")
                self.assertEqual(backend.proposals, 2)
                self.assertIn(revised["main_idea"], backend.proposal_prompts[-1])
                self.assertEqual(
                    {ref for ref, item in completed.hypotheses.items() if item.proposal}, {"H001", "H003"},
                )
                result = json.loads((out / "result.json").read_text(encoding="utf-8"))
                self.assertEqual([row["id"] for row in result["ranked_hypotheses"]], ["H003", "H001"])
                self.assertEqual(result["approved_ideas"]["H003"], revised)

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
