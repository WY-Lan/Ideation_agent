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

从补充材料第 10.1 节的示例开始。以下预算适合短程验证，去掉预算参数即可使用默认设置。

```sh
./run-coscientist run --backend codex --input examples/supplement-10.1.json \
  --out runs/als-codex --max-ideas 5 --max-rounds 2 \
  --matches-per-round 2 --debate-turns 3 --workers 2
```

使用 DeepSeek Harness 时，将 `--backend` 改为 `deepseek` 并使用独立的输出目录。

自然语言目标也可直接传入 `--goal`。 `--input` 接受 UTF-8 文本、Markdown 或 JSON。JSON 的必填字段是 `research_goal`，可补充 `preferences`、`attributes`、`constraints`、`scientist_hypotheses`、`scientist_feedback` 和 `attachments`。附件可以用 JSON 中相对输入文件的路径声明，也可以多次传入 `--attach`。PDF 支持抽取文本层。在线模式检索 Europe PMC 和 Crossref；需要限定证据范围时，用 `--literature corpus --attach PATH`。附带文档的相关摘录会随提示词发给配置的模型网关。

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

```sh
# 从最近一次保存的任务继续
./run-coscientist resume --out runs/als-example

# 对已有研究补充反馈、新假设或实验限制并启动一轮新评估
./run-coscientist resume --out runs/als-example \
  --feedback '请提出能区分相关性与因果性的阴性对照。'
```

运行目录包含 `research_overview.md`、`result.json` 和 `state.json`。报告包含研究计划、研究综述、排序后的假设和可追溯来源。状态文件保存任务队列、各类审查、辩论记录、假设谱系、相似度和逐轮 Elo。运行中可以用 Ctrl+C 暂停，再从检查点提交反馈或恢复。第 10 节的输入输出按公开示例映射为本地 Markdown 和 JSON。

## 与论文对应

| 论文与补充材料 | 本项目 |
| --- | --- |
| 图 1、Methods 和第 8 节 | Supervisor 将自然语言转换为结构化计划，异步工作队列调度 Generation、Reflection、Ranking、Evolution、Proximity 和 Meta-review。每项任务提交后保存状态。 |
| 第 9.1 节、Methods | 文献探索、模拟辩论、逐层验证假设前提、拓展研究方向。 |
| 第 9.2 节、Methods | 初审、联网完整审查、深度验证、观察解释、模拟审查和基于锦标赛反馈的复审。 |
| 第 9.3 节、第 10.9 节 | 候选初始 Elo 1200。优先考虑较新、语义接近和高排名的候选，高排名对手进行多轮辩论。 |
| 第 9.4–9.5 节 | 新版本作为独立假设回到审查与锦标赛。综合评审的反馈进入后续提示词。 |
| 第 10.1–10.2 节、第 10.11 节 | 原问题与解析出的计划、单条假设的五个章节，以及按研究方向展开的综述。 |

论文原系统的底层模型是 Gemini 2.0，官方完整实现和运行参数未公开。本项目使用可选的模型 SDK、Europe PMC/Crossref、模型评分的假设相似度和本地调度参数。Elo 更新系数设为 32，相似度达到 0.97 的新候选保留在状态记录中。应用的验收范围是计算工作流及公开示例的输入输出结构。论文的实验室验证、系统原分数和官方界面不在本地复现范围内。

论文第 9 节提示词来自 Gottweis 等的补充材料，已整理 PDF 换行、保留提示词正文并适配结构化输出。论文和补充材料由 Springer Nature 按 CC BY 4.0 发布。 [论文及补充材料](https://www.nature.com/articles/s41586-026-10644-y#MOESM1) · [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) · [AIHubMix 接入文档](https://docs.aihubmix.com/cn/api/Anthropic-Compatible)

## 验证

```sh
conda run -n transformer python -m unittest discover -s tests -v
```

测试使用可重复的模型响应和文献 API 响应，覆盖两轮工作流、Elo、断点恢复、人工反馈，以及第 10 节报告结构。真实网关由 `probe` 单独验证。
