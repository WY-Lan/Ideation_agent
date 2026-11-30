"use strict";

const get = (id) => document.getElementById(id);
const fields = ["title", "motivation", "main_idea"];
const stages = {
  planning: "规划研究目标",
  survey: "正在进行综合调研",
  candidates: "生成和审查 Idea",
  proximity: "比较相似度",
  ranking: "排列候选 Idea",
  feedback: "汇总本轮反馈",
  awaiting_selection: "等待人工确认",
  proposals: "展开所选 Proposal",
  overview: "整理研究报告",
  complete: "研究报告已生成",
};
const backendNames = { claude: "Claude", codex: "Codex", deepseek: "DeepSeek Harness" };
const updatedTime = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" });

let runId = null;
let snapshot = null;
let pending = false;
let pollTimer;
const edits = new Map();
const selected = new Set();

function fitTextarea(input) {
  if (!input.clientWidth) return;
  input.style.height = "";
  const borderHeight = input.offsetHeight - input.clientHeight;
  input.style.height = `${input.scrollHeight + borderHeight}px`;
}

function fitTextareas() {
  document.querySelectorAll("textarea").forEach(fitTextarea);
}

function errorMessage(message = "") {
  get("error").textContent = message;
  get("error").hidden = !message;
}

async function request(url, body) {
  const options = body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {};
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败。");
  return result;
}

function showRun(id) {
  clearTimeout(pollTimer);
  runId = id;
  snapshot = null;
  edits.clear();
  selected.clear();
  errorMessage();
  get("feedback").value = "";
  get("start-view").hidden = Boolean(id);
  get("new-run").hidden = !id;
  get("past-runs-link").hidden = !id;
  get("run-view").hidden = true;
  get("history").replaceChildren();
  fitTextareas();
  if (id) loadRun(id);
  else loadTaskHistory();
}

function openRun(id) {
  const url = new URL(window.location.href);
  if (id) url.searchParams.set("run", id);
  else url.searchParams.delete("run");
  url.hash = "";
  window.history.pushState({}, "", url);
  showRun(id);
  window.scrollTo(0, 0);
}

function taskStatus(task) {
  if (task.busy) return ["进行中", "active"];
  if (task.failed) return ["已中断", "failed"];
  if (task.stage === "complete") return ["已完成", "complete"];
  if (task.stage === "awaiting_selection") return ["等待确认", "waiting"];
  return ["可继续", "waiting"];
}

function taskEntry(task) {
  const entry = get("task-template").content.firstElementChild.cloneNode(true);
  const link = entry.querySelector(".task-link");
  link.href = `/?run=${encodeURIComponent(task.id)}`;
  link.addEventListener("click", (event) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    openRun(task.id);
  });
  entry.querySelector(".task-title").textContent = task.title || task.preview;
  const preview = entry.querySelector(".task-preview");
  preview.textContent = task.preview;
  preview.hidden = !task.title || task.title === task.preview;
  const [label, tone] = taskStatus(task);
  const status = entry.querySelector(".task-status");
  status.textContent = label;
  status.classList.add(tone);
  const metadata = [task.round ? `第 ${task.round} 轮` : "规划阶段", backendNames[task.backend]];
  entry.querySelector(".task-meta span").textContent = metadata.filter(Boolean).join(" · ");
  const time = entry.querySelector("time");
  time.dateTime = task.updated_at;
  time.textContent = updatedTime.format(new Date(task.updated_at));
  return entry;
}

async function loadTaskHistory() {
  const message = get("task-history-message");
  const retry = get("task-history-retry");
  retry.hidden = true;
  try {
    const { runs } = await request("/api/runs");
    if (runId) return;
    get("task-list").replaceChildren(...runs.map(taskEntry));
    message.textContent = runs.length ? "" : "暂无历史任务。开始研究后，任务会出现在这里。";
    message.hidden = Boolean(runs.length);
    clearTimeout(pollTimer);
    if (runs.some((task) => task.busy)) pollTimer = setTimeout(loadTaskHistory, 2500);
  } catch {
    if (runId) return;
    message.textContent = "暂时无法读取历史任务。";
    message.hidden = false;
    retry.hidden = false;
  }
}

async function loadRun(id) {
  try {
    const result = await request(`/api/runs/${encodeURIComponent(id)}`);
    if (id !== runId) return;
    render(result);
    if (result.busy) pollTimer = setTimeout(() => loadRun(id), 1100);
  } catch (error) {
    if (id === runId) errorMessage(error.message);
  }
}

function updateSelection() {
  const count = selected.size;
  get("selection-count").textContent = `已选 ${count} 条`;
  get("proposal-button").disabled = pending || !count;
  get("next-button").disabled = pending || (!count && Boolean(snapshot?.ideas.length));
  get("next-button").textContent = snapshot?.ideas.length ? "确认并开始下一轮" : "再探索一轮";
}

function renderIdeas(ideas, editable) {
  const container = get("ideas");
  const template = get("idea-template");
  const cards = ideas.map((idea) => {
    const article = template.content.firstElementChild.cloneNode(true);
    const choose = article.querySelector("input");
    const parents = idea.parent_ids.length ? ` · 演化自 ${idea.parent_ids.join("、")}` : "";
    article.querySelector(".idea-meta").textContent = `${idea.id} · 第 ${idea.round} 轮${parents}`;
    choose.parentElement.hidden = !editable;
    choose.checked = selected.has(idea.id);
    choose.addEventListener("change", () => {
      if (choose.checked) selected.add(idea.id);
      else selected.delete(idea.id);
      updateSelection();
    });
    article.querySelectorAll("textarea").forEach((input) => {
      const field = input.dataset.field;
      input.value = edits.get(idea.id)?.[field] ?? idea[field];
      input.readOnly = !editable;
      input.addEventListener("input", () => {
        const draft = Object.fromEntries(fields.map((key) => [key, idea[key]]));
        const edit = edits.get(idea.id) || draft;
        edit[field] = input.value;
        edits.set(idea.id, edit);
      });
    });
    return article;
  });
  container.replaceChildren(...cards);
}

function addParagraph(element, content) {
  const paragraph = document.createElement("p");
  paragraph.textContent = content;
  element.append(paragraph);
}

function renderHistory(rounds) {
  const entries = rounds.map((round) => {
    const entry = document.createElement("details");
    const label = document.createElement("summary");
    const count = Object.keys(round.selected).length;
    label.textContent = `第 ${round.round} 轮 · 确认 ${count} 条`;
    entry.append(label);
    for (const [id, idea] of Object.entries(round.ideas)) {
      const item = document.createElement("div");
      item.className = "history-item";
      const title = document.createElement("strong");
      title.textContent = `${id} · ${idea.title}`;
      item.append(title);
      addParagraph(item, `Motivation · ${idea.motivation}`);
      addParagraph(item, `Main Idea · ${idea.main_idea}`);
      const confirmed = round.selected[id];
      if (confirmed && fields.some((field) => confirmed[field] !== idea[field])) {
        addParagraph(item, `确认版本 · ${confirmed.title} / ${confirmed.motivation} / ${confirmed.main_idea}`);
      }
      entry.append(item);
    }
    return entry;
  });
  get("history").replaceChildren(...entries.reverse());
}

function renderProposals(proposals) {
  const sections = [
    ["引言", "introduction"],
    ["相关研究", "recent_findings_and_related_research"],
    ["研究假设", "hypothesis"],
    ["论证", "rationale_and_specificity"],
    ["实验设计与验证", "experimental_design_and_validation"],
  ];
  const cards = proposals.map((proposal) => {
    const entry = document.createElement("details");
    entry.className = "surface idea proposal-content";
    entry.open = proposals.length === 1;
    const title = document.createElement("summary");
    title.textContent = `${proposal.id} · ${proposal.title}`;
    entry.append(title);
    for (const [label, field] of sections) {
      const heading = document.createElement("h3");
      heading.textContent = label;
      entry.append(heading);
      addParagraph(entry, proposal[field]);
    }
    return entry;
  });
  get("proposals").replaceChildren(...cards);
}

function render(state) {
  if (snapshot?.round !== state.round) {
    selected.clear();
    edits.clear();
    get("feedback").value = "";
  }
  if (snapshot?.history.length !== state.history.length) renderHistory(state.history);
  snapshot = state;

  const waiting = state.stage === "awaiting_selection" && !state.busy;
  const complete = state.stage === "complete" && !state.busy && !state.error;
  get("run-view").hidden = false;
  get("round-label").textContent = state.round ? `第 ${state.round} 轮` : "";
  get("research-title").textContent = state.title || "正在规划研究";
  get("run-prompt").textContent = state.prompt;
  get("survey-files").hidden = !state.survey_available;
  if (state.survey_available) {
    get("survey-workbook-link").href = `/api/runs/${runId}/research_survey.xlsx`;
  }
  get("status").textContent = state.error ? "处理已中断" : stages[state.stage] || "研究进行中";
  get("progress").hidden = !state.busy;
  get("progress").textContent = state.progress || "正在处理…";
  errorMessage(state.error);
  get("retry").hidden = state.busy || (waiting && !state.error) || complete;
  get("history-view").hidden = !state.history.length;

  get("ideas-view").hidden = complete || (!waiting && !state.ideas.length);
  get("idea-count").textContent = `${state.ideas.length} 条`;
  get("idea-instruction").textContent = waiting && !state.ideas.length
    ? "本轮没有候选通过审查，可以给出反馈后重新探索。"
    : "勾选要保留的 Idea，再按需修改三个字段。";
  renderIdeas(complete ? [] : state.ideas, waiting);
  get("decision").hidden = !waiting;
  updateSelection();

  get("proposal-view").hidden = !complete;
  if (complete) {
    get("report-link").href = `/api/runs/${runId}/research_overview.md`;
    renderProposals(state.proposals);
  }
  fitTextareas();
}

async function submitAction(action) {
  if (!snapshot || !runId || pending) return;
  const id = runId;
  const selection = action === "retry" ? [] : [...selected];
  const selectedEdits = Object.fromEntries(
    selection.filter((ref) => edits.has(ref)).map((ref) => [ref, edits.get(ref)]),
  );
  if (Object.values(selectedEdits).some((idea) => fields.some((field) => !idea[field].trim()))) {
    errorMessage("请为选中的 Idea 填写完整的 Title、Motivation 和 Main Idea。");
    return;
  }
  pending = true;
  updateSelection();
  get("retry").disabled = true;
  errorMessage();
  try {
    await request(`/api/runs/${id}/action`, {
      action, round: snapshot.round, selected: selection, edits: selectedEdits,
      feedback: action === "next" ? get("feedback").value : "",
    });
    if (id === runId) {
      selected.clear();
      edits.clear();
      get("feedback").value = "";
      get("decision").hidden = true;
      await loadRun(id);
    }
  } catch (error) {
    if (id === runId) errorMessage(error.message);
  } finally {
    pending = false;
    get("retry").disabled = false;
    updateSelection();
  }
}

get("start-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = get("prompt").value.trim();
  if (!prompt) {
    errorMessage("请输入研究 Prompt。");
    return;
  }
  get("start-button").disabled = true;
  errorMessage();
  try {
    const result = await request("/api/runs", { prompt, backend: get("backend").value || null });
    openRun(result.id);
  } catch (error) {
    errorMessage(error.message);
  } finally {
    get("start-button").disabled = false;
  }
});
get("new-run").addEventListener("click", () => openRun(null));
get("task-history-retry").addEventListener("click", loadTaskHistory);
get("next-button").addEventListener("click", () => submitAction("next"));
get("proposal-button").addEventListener("click", () => submitAction("propose"));
get("retry").addEventListener("click", () => submitAction("retry"));
document.addEventListener("input", (event) => {
  if (event.target instanceof HTMLTextAreaElement) fitTextarea(event.target);
});
window.addEventListener("resize", fitTextareas);
window.addEventListener("popstate", () => showRun(new URLSearchParams(location.search).get("run")));
showRun(new URLSearchParams(location.search).get("run"));
