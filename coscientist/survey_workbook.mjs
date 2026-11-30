import { readFileSync } from "node:fs";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const data = JSON.parse(readFileSync(0, "utf8"));
const workbook = Workbook.create();
const { scope, report } = data;
const colors = { header: "#234466", ink: "#1D2C3F", soft: "#EFF4F9", accent: "#305D8A" };
const font = { name: "Arial", size: 11, color: colors.ink };
const evidenceKinds = { finding: "已有发现", conflict: "结果分歧", limitation: "证据局限" };
const sourceKinds = {
  metadata: "书目信息", abstract: "摘要", introduction: "引言",
  full_text: "正文摘录", user_document: "随附材料",
};
const readingStates = { full_text: "全文研读", user_document: "随附文档研读", unavailable: "未取得全文" };

function literal(value) {
  return typeof value === "string" && value.startsWith("=") ? "'" + value : value;
}

function addSheet(name, widths, title) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  sheet.tabColor = colors.accent;
  if (title) {
    const cell = sheet.getRange("A2");
    cell.values = [[literal(title)]];
    cell.format.font = { ...font, size: 15, bold: true };
    cell.format.rowHeight = 26;
  }
  for (const [index, width] of widths.entries()) {
    sheet.getCell(1, index).format.columnWidthPx = width;
  }
  return sheet;
}

function rowHeight(row, widths) {
  const lines = Math.max(...row.map((value, column) => String(value ?? "").split("\n")
    .reduce((count, line) => {
      const width = [...line].reduce((sum, character) => sum + (character.codePointAt(0) > 255 ? 2 : 1), 0);
      return count + Math.max(1, Math.ceil(width / Math.floor((widths[column] - 12) / 8)));
    }, 0)));
  return Math.min(380, Math.max(23, lines * 15 + 10));
}

function table(sheet, start, header, rows, widths) {
  const matrix = [header, ...rows].map((row) => row.map(literal));
  const range = sheet.getRangeByIndexes(start - 1, 0, matrix.length, header.length);
  range.values = matrix;
  range.format.font = font;
  range.format.wrapText = true;
  range.format.verticalAlignment = "top";
  const heading = sheet.getRangeByIndexes(start - 1, 0, 1, header.length);
  heading.format.fill = colors.header;
  heading.format.font = { ...font, bold: true, color: "#FFFFFF" };
  heading.format.horizontalAlignment = "center";
  heading.format.verticalAlignment = "center";
  heading.format.rowHeight = rowHeight(header, widths);
  for (const [index, row] of rows.entries()) {
    const cells = sheet.getRangeByIndexes(start + index, 0, 1, header.length);
    if (index % 2 === 0) cells.format.fill = colors.soft;
    cells.format.rowHeight = rowHeight(row, widths);
  }
  return start + matrix.length + 1;
}

const [titles, ...comparisonRows] = data.comparison_matrix;
const matrixWidths = [190, ...titles.slice(1).map(() => 300)];
const comparison = addSheet("横向对比", matrixWidths);
table(comparison, 1, titles, comparisonRows, matrixWidths);
comparison.freezePanes.freezeRows(3);
comparison.freezePanes.freezeColumns(1);

if (!data.comparison_only) {
  const summaryWidths = [150, 460, 280, 240];
  const summary = addSheet("调研摘要", summaryWidths, data.title);
  let row = table(summary, 4, ["范围", "内容"], [
    ["研究目标", data.goal],
    ["大领域", scope.broad_field],
    ["小领域", scope.subfield],
    ["技术范式", scope.technical_paradigms.join("、")],
    ["综合结论", report.summary],
    ["检索与证据局限", report.limitations.join("\n")],
  ], summaryWidths);
  row = table(summary, row, ["证据类型", "主要发现", "来源 ID"], report.findings.map((item) => [
    evidenceKinds[item.evidence_type], item.claim, item.source_ids.join("、"),
  ]), summaryWidths);
  table(summary, row, ["研究缺口", "问题与依据", "可证伪条件", "支持证据 / 反证"], report.gaps.map((gap) => [
    gap.id, [gap.question, gap.rationale].join("\n"), gap.falsification,
    "支持 " + (gap.source_ids.join("、") || "证据待补充") + "\n反证 " + (gap.counterevidence_source_ids.join("、") || "本次未确认"),
  ]), summaryWidths);

  const sourcesWidths = [170, 350, 100, 155, 150, 95, 360, 255, 210, 330];
  const sources = addSheet("检索与来源", sourcesWidths, "检索记录和文献来源");
  row = table(sources, 4, ["检索主题", "检索词", "范围", "来源数", "来源 ID"], data.searches.map((search) => [
    search.question, search.queries.join("\n"), search.status === "corpus" ? "本地资料" : "在线文献库",
    search.source_ids.length, search.source_ids.join("、"),
  ]), sourcesWidths);
  table(sources, row, ["来源 ID", "文献", "年份", "初筛材料", "全文状态", "研读分段数", "原文 / 证据链接", "文献标识", "分级结果", "分级依据"], data.sources.map((source) => {
    const reading = data.readings[source.id];
    return [
      source.id, source.title, /^\d{4}$/.test(source.year) ? Number(source.year) : source.year,
      sourceKinds[source.evidence_type], readingStates[reading?.status] ?? "仅检索初筛",
      reading?.notes.length ?? 0, reading?.url || source.evidence_url || source.url,
      [source.doi, source.pmid && "PMID " + source.pmid, source.pmcid].filter(Boolean).join(" · "),
      source.rank ?? "", source.rank_basis ?? "",
    ];
  }), sourcesWidths);
}

workbook.recalculate();
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(process.argv[2]);
