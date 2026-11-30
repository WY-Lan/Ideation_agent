import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .models import State
from .storage import RunStore, write_atomic, write_json
from .survey import gap_id, search_log, survey_source_ids
from .survey_venues import publication_screen

WORKER = Path(__file__).with_name("survey_workbook.mjs")
WORKBOOK = "research_survey.xlsx"
REPORT = "research_survey.md"


class SurveyExportError(RuntimeError):
    pass


def survey_data(state: State) -> dict:
    assert state.survey_scope is not None and state.survey_report is not None
    report = state.survey_report.model_dump(mode="json")
    report["gaps"] = [{"id": gap_id(index), **gap} for index, gap in enumerate(report["gaps"])]
    source_ids = survey_source_ids(state)
    sources = [state.sources[ref].model_dump(mode="json", exclude={"evidence"}) for ref in source_ids]
    if state.survey_venue_screened:
        for source in sources:
            eligibility, rank, basis = publication_screen(state.sources[source["id"]])
            source.update(eligibility=eligibility, rank=rank, rank_basis=basis)
    data = {
        "title": state.plan.research_title,
        "goal": state.survey_goal,
        "comparison_only": state.survey_comparison_only,
        "scope": state.survey_scope.model_dump(mode="json"),
        "searches": search_log(state),
        "report": report,
        "sources": sources,
        "readings": {ref: result.model_dump(mode="json") for ref, result in state.survey_readings.items()},
    }
    data["comparison_matrix"] = comparison_matrix(data)
    return data


def comparison_matrix(data: dict) -> list[list[str]]:
    sources = {source["id"]: source for source in data["sources"] if data["readings"].get(source["id"], {}).get("notes")}
    cells = {
        (row["dimension"], cell["subject"]): cell
        for row in data["report"]["comparison"]
        for cell in row["cells"]
    }
    columns = {}
    for subject in data["report"]["subjects"]:
        ref = subject
        if ref not in sources:
            # Older reports use descriptive labels. Only map those with a single unambiguous source.
            refs = {ref for cell in cells.values() if cell["subject"] == subject and cell["observation"] for ref in cell["source_ids"]}
            if len(refs) != 1:
                continue
            ref = next(iter(refs))
        if ref in sources:
            columns.setdefault(ref, subject)

    books = [sources[ref] for ref in columns]
    matrix = [
        ["文献标题", *(source["title"] for source in books)],
        ["发表时间", *(source.get("publication_date") or source["year"] or "未核实" for source in books)],
        ["发表场所", *("arXiv（预印本）" if source.get("publication_type") == "posted-content" and source.get("arxiv_id")
                    else source["journal"] or source["journal_abbreviation"] or "未核实" for source in books)],
    ]
    for dimension in data["scope"]["comparison_dimensions"]:
        row = [dimension.partition("：")[0] if data.get("comparison_only") else dimension]
        for ref, subject in columns.items():
            cell = cells.get((dimension, subject))
            if not cell or not cell["observation"] or set(cell["source_ids"]) != {ref}:
                row.append("原文未提供可用结果")
            elif data.get("comparison_only"):
                row.append(cell["observation"])
            else:
                row.append(f"{cell['observation']} [{ref}]")
        matrix.append(row)
    if data.get("comparison_only"):
        matrix.extend([
            ["发表分级", *(source.get("rank") or "待核验" for source in books)],
            ["分级依据", *(source.get("rank_basis") or "待核验" for source in books)],
            ["全文研读记录", *(f"全文已读 · {len(data['readings'][ref]['notes'])} 段" for ref in columns)],
            ["原始全文链接", *(data["readings"][ref].get("url") or sources[ref].get("url", "") for ref in columns)],
            ["DOI / 公开记录", *(f"https://doi.org/{source['doi']}" if source["doi"] else source["url"] for source in books)],
        ])
    return matrix


def survey_markdown(data: dict) -> str:
    scope, report = data["scope"], data["report"]
    lines = [
        f"# {data['title']} · 调研报告", "", data["goal"], "",
        f"**大领域**  {scope['broad_field']}", f"**小领域**  {scope['subfield']}",
        f"**技术范式**  {'、'.join(scope['technical_paradigms'])}", "",
        "## 文献横向对比", "",
    ]
    matrix = data["comparison_matrix"]
    if len(matrix[0]) > 1:
        for index, row in enumerate(matrix):
            values = [value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>") for value in row]
            lines.append("| " + " | ".join(values) + " |")
            if index == 0:
                lines.append("| " + " | ".join(["---"] * len(row)) + " |")
    else:
        lines.append("本次没有可纳入横向对比的文献。")
    lines.extend(["", "## 综合结论", "", report["summary"], "", "## 发现、分歧与局限", ""])
    families = {"finding": "发现", "conflict": "分歧", "limitation": "局限"}
    for finding in report["findings"]:
        lines.append(f"- **{families[finding['evidence_type']]}**  {finding['claim']} ({', '.join(finding['source_ids'])})")
    lines.extend(["", "## 研究缺口", ""])
    for gap in report["gaps"]:
        lines.extend([
            f"### {gap['id']} · {gap['question']}", "", gap["rationale"], "",
            f"- 支持来源  {', '.join(gap['source_ids']) or '证据待补充'}",
            f"- 反证或相反结果  {', '.join(gap['counterevidence_source_ids']) or '本次调研未确认'}",
            f"- 可证伪条件  {gap['falsification']}", "",
        ])
    lines.extend(["## 检索范围与局限", ""])
    for entry in data["searches"]:
        lines.append(f"- {entry['question']} · {' / '.join(entry['queries'])} · {len(entry['source_ids'])} 条来源")
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    lines.extend(["", "## 来源", ""])
    states = {"full_text": "全文研读", "user_document": "随附文档研读", "unavailable": "未取得全文"}
    for source in data["sources"]:
        reading = data["readings"].get(source["id"], {})
        status = states.get(reading.get("status"), "仅检索初筛")
        if reading.get("notes"):
            status += f"（{len(reading['notes'])} 段）"
        link = reading.get("url") or source["evidence_url"] or source["url"]
        title = source["title"]
        label = f"[{title}]({link})" if link else title
        rank = source.get("rank", "")
        if rank and source.get("rank_basis", "").startswith("https://"):
            rank = f"[{rank}]({source['rank_basis']})"
        lines.append("- " + " · ".join(value for value in (source["id"], status, label, rank) if value))
    return "\n".join(lines).rstrip() + "\n"


def spreadsheet_runtime() -> Path:
    default = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"
    return Path(os.getenv("COSCIENTIST_SPREADSHEET_RUNTIME", str(default))).expanduser()


def export_workbook(data: dict, destination: Path) -> None:
    runtime = spreadsheet_runtime()
    node = runtime / "node/bin/node"
    modules = runtime / "node/node_modules"
    if not node.is_file() or not (modules / "@oai/artifact-tool").is_dir():
        raise SurveyExportError("Excel export requires the Codex spreadsheet runtime. Set COSCIENTIST_SPREADSHEET_RUNTIME.")
    with tempfile.TemporaryDirectory(prefix=".survey-", dir=destination.parent) as temporary:
        directory = Path(temporary)
        (directory / "node_modules").symlink_to(modules.resolve(), target_is_directory=True)
        script = directory / WORKER.name
        output = directory / WORKBOOK
        shutil.copyfile(WORKER, script)
        try:
            subprocess.run(
                [str(node.resolve()), str(script), str(output)],
                input=json.dumps(data, ensure_ascii=False), encoding="utf-8",
                capture_output=True, timeout=60, check=True,
                env={key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR") if key in os.environ},
            )
        except subprocess.SubprocessError as error:
            raise SurveyExportError(f"Excel export failed ({type(error).__name__}). Resume to retry.") from error
        output.chmod(0o600)
        output.replace(destination)


def write_survey(state: State, store: RunStore) -> None:
    data = survey_data(state)
    write_json(store.directory / "research_survey.json", data)
    write_atomic(store.directory / REPORT, survey_markdown(data))
    export_workbook(data, store.directory / WORKBOOK)
