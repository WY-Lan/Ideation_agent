# Co-Scientist 论文复现

依据 Gottweis 等发表于 Nature 的论文《Accelerating scientific discovery with Co-Scientist》和随附补充材料实现。Python 调度器在 Conda 的 `transformer` 环境运行，支持 Claude Agent SDK、OpenAI Codex SDK 和 DeepSeek Harness SDK。

## 运行

在项目根目录的 `.env` 中填入 `AIHUBMIX_API_KEY`。三种 SDK 共用这把密钥，并通过同一个 AIHubMix 服务根地址接入。`COSCIENTIST_BASE_URL` 默认是 `https://aihubmix.com`，填写时省略 `/v1`。同名进程环境变量优先于 `.env`。

| 后端 | AIHubMix 接口 | 模型配置 |
| --- | --- | --- |
| `claude`（默认） | `/v1/messages` | `COSCIENTIST_MODEL`（默认 `claude-sonnet-4-6`） |
| `codex` | `/v1/responses` | `COSCIENTIST_CODEX_MODEL`（默认 `gpt-6-sol`） |
| `deepseek` | `/v1/messages` | `COSCIENTIST_DEEPSEEK_MODEL`（默认 `deepseek-v4-flash`） |

```sh
# 基础 Python 依赖
conda run -n transformer python -m pip install --target .deps -r requirements.txt

# Codex SDK（需要 Node.js 18+）
npm ci

# DeepSeek Harness Python SDK 和配套运行时
conda run -n transformer python -m pip install --target .deps -r requirements-deepseek.txt

./run-coscientist probe --backend claude
./run-coscientist probe --backend codex
./run-coscientist probe --backend deepseek
```

用 `--backend` 为 `run`、`resume` 或 `probe` 指定 SDK，用 `--model` 覆盖该 SDK 的模型配置。也可以用 `COSCIENTIST_BACKEND` 为新运行和探测设置默认后端。续跑默认使用检查点保存的后端和模型，旧检查点按 Claude 处理。每次模型调用使用独立的临时工作目录，科研智能体通过结构化 JSON 交接，文献检索由 Python 调度器执行。 [Codex SDK](https://github.com/openai/codex/tree/main/sdk/typescript) · [DeepSeek Harness SDK](https://github.com/deepseek-ai/deepseek-harness/tree/master/python/sdk)

### 本地网页

```sh
./run-coscientist serve --port 8765
```

在浏览器打开 [研究构想工作台](http://127.0.0.1:8765)。输入研究 Prompt 后开始第一轮。每轮结束会停下来，供你勾选和编辑 Idea。点击「确认并开始下一轮」后，选中的版本会作为下一轮的演化输入。确定最终方向后，点击「生成 Proposal」。

新任务首轮生成前，调研 Agent 会拆解大领域、小领域和技术范式，按子问题检索文献。它沿用该任务选择的 Coding Agent SDK。网页「综合调研」区提供单工作表的 `research_survey.xlsx`。在线结果固定 16 列，第一列是比较维度，其余每列一篇文献。前三行依次是原文标题、发表时间、发表场所，第四行起是按研究领域设计的比较维度。结构化证据保存在检查点，供 Idea Generation 使用。

在线调研检索 Europe PMC、Crossref 和 arXiv。Crossref 会额外检索 `journal-article` 类型，利用期刊名、ISSN 和已核验的分级优先选取期刊论文。系统分批补读，每篇逐段研读并提取比较维度，累计 15 篇相关全文才导出。候选用尽时，工作台报告缺口。仅使用指定文档的本地模式按实际文档数量导出。Excel 记录全文链接、研读分段数和分级依据。

筛选优先考虑 CCF A/B 的正式长文和 JCR Q1/Q2 期刊论文。期刊分区可通过 `COSCIENTIST_JCR_FILE` 导入获授权的本地 CSV，列为 `issn,quartile,year,category`。在线对比可补充直接相关的其他全文，表中会标记预印本、发表类型和待核验分区。

Excel 导出使用 Codex 的 Spreadsheets 运行时。桌面环境默认使用应用缓存中的运行时，在其他环境中可用 `COSCIENTIST_SPREADSHEET_RUNTIME` 指定包含 `node/bin/node` 和 `node/node_modules/@oai/artifact-tool` 的依赖目录。导出失败时，已完成的调研留在检查点，恢复后可以重试导出。

页面保留每轮候选和人工确认的版本。首页「历史探索」按最近更新时间显示网页任务、轮次和状态，点击任务即可查看和恢复。会话存放在 `runs/web/`，也可以用原来的页面地址重新打开。可用 `--runs-dir` 更改存储位置。服务只在本机监听，推理沿用项目的 AIHubMix 配置。

### 生成和选择 Idea

从补充材料第 10.1 节的示例开始。以下预算适合短程验证，去掉预算参数即可使用默认设置。

```sh
./run-coscientist run --backend codex --input examples/supplement-10.1.json \
  --out runs/als-codex --max-ideas 5 --max-rounds 2 \
  --matches-per-round 2 --debate-turns 3 --workers 2
```

使用 DeepSeek Harness 时，将 `--backend` 改为 `deepseek` 并使用独立的输出目录。

自然语言目标也可直接传入 `--goal`。 `--input` 接受 UTF-8 文本、Markdown 或 JSON。JSON 的必填字段是 `research_goal`，可补充 `preferences`、`attributes`、`constraints`、`scientist_hypotheses`、`scientist_feedback` 和 `attachments`。附件可以用 JSON 中相对输入文件的路径声明，也可以多次传入 `--attach`。PDF 支持抽取文本层。在线模式检索 Europe PMC 和 Crossref；需要限定证据范围时，用 `--literature corpus --attach PATH`。附带文档的相关摘录会随提示词发给配置的模型网关。

`run` 生成短 Idea，并完成审查、去重、Elo 排序和多轮演化。运行在人工选择处暂停，输出 `ideas.md` 和 `ideas.json`。每个候选只有一个用于选择的 ID 和三个内容字段。

- **Title** 一行概括核心创新。
- **Motivation** 用一到两句话说明研究缺口。
- **Main Idea** 用两到三句话说明核心做法、新意和预期改善。

```sh
# 如需继续迭代，先提交反馈再查看新候选
./run-coscientist resume --out runs/als-codex --feedback '找一个更容易验证的机制。'

# 确定方向后，按 ideas.md 里的 ID 选一个或多个
./run-coscientist resume --out runs/als-codex --select H001 --select H003

# 从最近的检查点继续。等待选择时会重新输出候选清单
./run-coscientist resume --out runs/als-codex
```

反馈在选择前提交。如果想先改写再确认，可以在选择命令中加上 `--edit-ideas edits.json`。文件是以所选 ID 为键的 JSON 对象。每个修改项都填写完整的三个字段。

```json
{
  "H001": {
    "title": "修改后的标题",
    "motivation": "收窄后的研究缺口。",
    "main_idea": "人类确认的核心创新。"
  }
}
```

确认后，系统只为选中的 Idea 补充相关文献、论证和实验验证设计，生成 `research_overview.md` 与 `result.json`。结果中保留人工确认的 Idea 原文。状态文件保存任务队列、审查记录、候选谱系、Elo 和已确认的 Idea。写 Proposal 时中断，可以直接 `resume` 继续未完成的任务。已有检查点继续使用创建时的工作流。

### 文献检索与单篇原文

```sh
# 按刊名检索。可改为 ISSN，例如 2052-4463
./run-coscientist search "clinical trial prediction" --journal "Scientific Data"

# 按 DOI 或 PMID 获取原文引言，缺少可获取的引言时回退到原始摘要
./run-coscientist paper --doi 10.1371/journal.pbio.3002815
./run-coscientist paper --pmid 41006354
```

`paper` 通过 PubMed 和 Crossref 查找书目信息与摘要，通过 Europe PMC 或 PubMed Central 获取开放正文 XML。输出 JSON 的 `evidence` 是引言或摘要，`evidence_type` 标记正文部分的类型，`evidence_url` 记录文字来源。两段内容均不可用时会返回 `metadata`。正文覆盖范围取决于开放全文库。

`run` 同样支持 `--journal`，也可在研究输入 JSON 里设置 `"journals": ["Scientific Data"]`。可重复传 `--journal` 以匹配多个期刊。筛选用于在线检索并随运行保存，生成假设、审查和演化使用同一期刊范围。手动提供的文档仍作为研究资料使用。

## 与论文对应

| 论文与补充材料 | 本项目 |
| --- | --- |
| 图 1、Methods 和第 8 节 | Supervisor 将自然语言转换为结构化计划，异步工作队列调度 Generation、Reflection、Ranking、Evolution、Proximity 和 Meta-review。每项任务提交后保存状态。 |
| 第 9.1 节、Methods | 文献探索、模拟辩论、逐层验证假设前提、拓展研究方向。 |
| 第 9.2 节、Methods | 短 Idea 经过初审、文献核查和基于锦标赛反馈的复审。已有的直接 Proposal 检查点继续使用原审查流程。 |
| 第 9.3 节、第 10.9 节 | 候选初始 Elo 1200。优先考虑较新、语义接近和高排名的候选，高排名对手进行多轮辩论。 |
| 第 9.4–9.5 节 | 新版本作为独立假设回到审查与锦标赛。综合评审的反馈进入后续提示词。 |
| 第 10.1–10.2 节、第 10.11 节 | 原问题与解析出的计划、供人选择的短 Idea、所选 Idea 对应的五章节提案，以及按研究方向展开的综述。 |

论文原系统的底层模型是 Gemini 2.0，官方完整实现和运行参数未公开。本项目使用可选的模型 SDK、Europe PMC/Crossref、模型评分的假设相似度和本地调度参数。Elo 更新系数设为 32，相似度达到 0.97 的新候选保留在状态记录中。应用的验收范围是计算工作流及公开示例的输入输出结构。论文的实验室验证、系统原分数和官方界面不在本地复现范围内。

论文第 9 节提示词来自 Gottweis 等的补充材料，已整理 PDF 换行、保留提示词正文并适配结构化输出。论文和补充材料由 Springer Nature 按 CC BY 4.0 发布。 [论文及补充材料](https://www.nature.com/articles/s41586-026-10644-y#MOESM1) · [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) · [AIHubMix 接入文档](https://docs.aihubmix.com/cn/api/Anthropic-Compatible)

## 验证

```sh
conda run -n transformer python -m unittest discover -s tests -v
```

测试使用可重复的模型响应和文献 API 响应，覆盖多轮 Idea 生成、Elo、人工反馈、选择和修改后的展开、断点恢复，以及第 10 节报告结构。真实网关由 `probe` 单独验证。
