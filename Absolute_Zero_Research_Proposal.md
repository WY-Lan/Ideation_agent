# Research Proposal: Absolute Zero

**英文题目：** Absolute Zero: Reinforced Self-play Reasoning with Zero Data  
**中文题目：** 基于零外部训练数据的自博弈强化学习推理框架  
**版本：** v1.0  
**研究方向：** LLM Reasoning / Reinforcement Learning / Self-play / Self-evolution  
**研究阶段：** 立项与预实验设计（待验证）

## 1. 大问题和背景（Research Problem & Background）

### 1.1 研究背景

近年来，基于可验证奖励的强化学习（Reinforcement Learning with Verifiable Rewards, RLVR）逐渐成为提升大语言模型数学推理、代码生成和复杂问题求解能力的重要方法。与监督微调（SFT）不同，RLVR 不要求模型模仿人工标注的中间推理过程，而是利用答案正确性等结果反馈优化模型自主生成的推理轨迹。

以 DeepSeek-R1-Zero [1] 为代表的 Zero RLVR 研究表明，强化学习可以直接作用于预训练基础模型，而不依赖冷启动思维链监督数据。然而，这类方法仍然依赖预先构建的任务集合及可验证答案或验证规则。人类不再规定模型如何推理，却仍然在很大程度上规定模型应当学习什么。

随着模型能力的增强，持续构建高质量、高难度且具有学习价值的训练数据可能成为重要瓶颈。固定任务集合也难以充分适应模型不断变化的能力边界。如果未来 AI 在特定领域超越人类，人类定义的任务可能不再能够充分促进其学习。这一长期愿景尚需验证，不能视作已经实现的事实。

| 训练范式 | 问题来源 | 推理过程来源 | 正确答案或反馈来源 |
| --- | --- | --- | --- |
| SFT | 外部数据 | 人类或教师模型 | 外部数据 |
| Zero RLVR | 预先构建的任务集 | 模型自主生成 | 外部答案或验证规则 |
| Absolute Zero（拟提出） | 模型自主生成 | 模型自主生成 | 可执行环境 |

### 1.2 研究缺口（Research Gap）

| 问题 | 描述 |
| --- | --- |
| Data Dependency | 现有 Zero RLVR 仍依赖外部整理的训练问题与答案。 |
| Data Scalability | 高质量训练任务的人工构造成本随难度和规模增加。 |
| Static Curriculum | 固定训练任务分布难以适应模型当前能力。 |
| Human-defined Task Space | 人类预先确定学习任务，限制自主探索的范围。 |
| Feedback Reliability | 若完全依赖模型自身评价，可能产生评价偏差、错误累积与奖励投机。 |
| Limited Generalization | 自主生成的单一领域任务是否能促进跨领域推理能力，尚需验证。 |

### 1.3 核心研究问题（Research Question）

**在不依赖外部人工整理训练数据的情况下，大语言模型能否自主生成具有学习价值的任务，并通过自博弈及可验证环境反馈，持续提升自身的通用推理能力？**

> Can large language models autonomously generate learnable tasks and continuously improve their general reasoning capabilities through self-play with verifiable environmental feedback, without relying on externally curated training data?

本研究拟将任务生成从固定的外部输入转变为可学习的策略，使模型同时学习应该学习什么（What to Learn）和如何解决问题（How to Solve）。

### 1.4 研究假设（Research Hypotheses）

| ID | 研究假设 | 可检验内容 |
| --- | --- | --- |
| H1 | Autonomous Task Generation | 基础 LLM 能够自主生成大量有效、多样且具有学习潜力的任务。 |
| H2 | Self-play Improvement | 仅利用自主生成任务进行强化学习，可以提升独立评测上的推理性能。 |
| H3 | Adaptive Curriculum | 根据当前求解能力动态优化任务生成，比固定任务或冻结生成器更有效。 |
| H4 | Cross-domain Generalization | 代码推理训练能够带来数学等其他推理领域的正向迁移。 |
| H5 | Scaling Potential | 更强或更大的基础模型可能获得更大的自主学习收益。 |

H1、H2 是研究成立的基础；H3 验证核心方法机制；H4、H5 用于探索更广泛的科学意义和可扩展性。

## 2. 参考工作（Related Work）

以下参考工作均在 Absolute Zero 首次公开之前已有论文或预印本。它们提供研究出发点，而非本研究的实验结论。

| ID | 代表工作 | 核心贡献 | 可借鉴内容 | 与本研究的区别 |
| --- | --- | --- | --- | --- |
| [1] | DeepSeek-R1（2025） | 通过强化学习激发推理能力 | Zero RLVR、规则奖励 | 仍依赖预先构建的任务分布 |
| [2] | AlphaZero（2018） | 在明确游戏规则下通过自博弈学习 | 自博弈、环境反馈 | 游戏规则与任务边界固定 |
| [3] | Asymmetric Self-Play（2017/2018） | 两种角色协作形成自动探索课程 | Proposer–Solver、动态课程 | 主要针对特定交互环境 |
| [4] | SPIN（2024） | 利用模型自身生成的响应迭代微调 | 自生成数据、自博弈 | 以既有示范数据及 SFT 模型为基础 |
| [5] | Self-Rewarding Language Models（2024） | 模型兼任生成者与评价者 | 共享模型、多角色学习 | 依赖 LLM-as-a-Judge 的评价可靠性 |
| [6] | AceCoder（2025 预印本） | 自动合成测试用例，支持代码强化学习 | 代码执行、测试用例 | 仍依赖种子任务数据等外部资源 |
| [7] | REINFORCE++（2025 预印本） | 提供轻量化强化学习优化方法 | 奖励归一化、优势估计 | 需进一步适配多任务、多角色奖励分布 |
| [8] | DeepSeekMath（2024） | 提出 GRPO 等数学推理训练方法 | 分组相对优势、无独立 critic 的训练 | 未以自主构建训练任务为核心 |

### 2.1 研究定位

已有工作已经分别验证或提出了自博弈、课程学习、自生成数据及可验证奖励等思想。因此，本研究不应将这些组件单独宣称为全新的概念。拟研究的增量是将它们组织为面向 LLM 推理的统一学习框架：由共享参数的出题与解题策略联合演化，通过具备较大表达空间的可执行代码环境构建任务、生成参考答案并提供客观反馈，不依赖外部整理的后训练任务集。

### 2.2 文献链接

1. DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. 2025. https://arxiv.org/abs/2501.12948
2. Silver et al. *A General Reinforcement Learning Algorithm that Masters Chess, Shogi, and Go through Self-play*. Science, 2018. https://doi.org/10.1126/science.aar6404
3. Sukhbaatar et al. *Intrinsic Motivation and Automatic Curricula via Asymmetric Self-Play*. ICLR, 2018. https://arxiv.org/abs/1703.05407
4. Chen et al. *Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models*. ICML, 2024. https://arxiv.org/abs/2401.01335
5. Yuan et al. *Self-Rewarding Language Models*. ICML, 2024. https://arxiv.org/abs/2401.10020
6. Zeng et al. *AceCoder: Acing Coder RL via Automated Test-Case Synthesis*. 2025 preprint. https://arxiv.org/abs/2502.01718
7. Hu. *REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models*. 2025 preprint. https://arxiv.org/abs/2501.03262
8. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. 2024. https://arxiv.org/abs/2402.03300

## 3. 创新增量（Novelty & Proposed Method）

### 3.1 总体设计

拟提出 Absolute Zero（AZ）训练范式，并以 Absolute Zero Reasoner（AZR）作为具体实现。同一个预训练语言模型扮演两种角色：Proposer 自主生成学习任务，Solver 自主解决任务。Python Executor 负责验证任务并提供奖励。两种角色共同更新同一套模型参数，形成在线学习闭环。

```mermaid
flowchart TD
    A[Pretrained Base LLM] --> B[Task Buffer]
    B --> C[Proposer: Generate Tasks]
    C --> D[Python Environment: Validate and Construct]
    D --> E[Solver: Generate Solutions]
    D --> B
    E --> F[Python Verifier]
    F --> G[Learnability Reward]
    F --> H[Accuracy Reward]
    G --> I[Joint RL Update: TRR++]
    H --> I
    I --> C
```

### 3.2 创新增量 N1：自主任务生成与自博弈强化学习

现有 RLVR 的训练任务分布 $D$ 由外部提供。本研究拟同时优化任务生成与问题求解，使训练分布随模型能力变化而演化。

设 $\pi_\theta$ 为共享参数的语言模型，$z$ 为历史任务等条件信息，$e$ 为可验证环境。出题策略生成任务 $\tau$，环境将其转化为有效问题 $x$ 及参考答案 $y^*$，求解策略生成答案 $y$：

$$
\tau \sim \pi_\theta^{\mathrm{propose}}(\cdot\mid z),\qquad
(x,y^*)\sim f_e(\cdot\mid\tau),\qquad
y\sim\pi_\theta^{\mathrm{solve}}(\cdot\mid x).
$$

总体目标为：

$$
\max_\theta\;\mathbb{E}\left[\lambda r_{\mathrm{propose}}(\tau,\pi_\theta)+r_{\mathrm{solve}}(y,y^*)\right].
$$

其中 $\lambda$ 用于平衡任务探索和求解能力。具体更新方式通过角色条件提示与多任务强化学习实现。

**预期贡献：** 从固定任务分布下的求解策略优化，扩展至任务分布生成策略与求解策略的联合优化。

### 3.3 创新增量 N2：基于代码执行的可验证推理环境

将推理任务抽象为程序、输入和输出三元组 $(P,I,O)$，其中 $O=P(I)$。

| 任务类型 | 已知条件 | 推断目标 | 验证方式 |
| --- | --- | --- | --- |
| Deduction（演绎） | 程序 P、输入 I | 输出 O | 与实际执行结果进行类型感知的值比较 |
| Abduction（溯因） | 程序 P、输出 O | 可行输入 I | 执行候选输入，验证 P(I') = O，不要求恢复唯一输入 |
| Induction（归纳） | 多组输入输出、自然语言描述 | 程序 P | 执行候选程序并检查测试用例，特别是隐藏样例 |

例如：

```python
def f(x):
    return x ** 2 + 1
```

演绎任务要求给定输入 3 预测输出 10；溯因任务要求在输出 10 时找出任一有效输入（如 3 或 -3）；归纳任务则根据输入输出样例及描述生成满足隐藏测试的程序。

出题与验证流程：

- 演绎、溯因任务：模型生成程序与输入，执行器计算输出并形成三元组。
- 归纳任务：从已有有效程序中采样，模型提出多个输入及任务描述，执行器计算对应输出。向 Solver 提供部分样例，其余作为隐藏测试。
- 验证程序语法、执行完整性、资源限制及输出稳定性；对随机程序进行过滤。重复执行只能近似检验确定性，不能构成严格证明。
- 对执行器使用隔离沙箱、禁网、资源限额和超时等防护；不将简单的模块黑名单视为充分的安全保证。

**预期贡献：** 将执行环境从单一的答案判定工具扩展为自主任务构建与验证的统一机制，并在同一环境中学习互补的推理能力。

### 3.4 创新增量 N3：基于可学习性的动态课程

若自主生成的任务过于简单，模型可能无法获得新的学习信号；若所有求解尝试均失败，则可验证正向反馈不足。本研究拟使用 Learnability Reward 鼓励生成困难但仍可解决的任务。

对同一个任务进行 $G$ 次随机采样求解：

$$
\bar r=\frac{1}{G}\sum_{i=1}^{G}r_i,\qquad r_i\in\{0,1\}.
$$

出题奖励：

$$
r_{\mathrm{propose}}=
\begin{cases}
0,&\bar r=0,\\
1-\bar r,&\bar r>0.
\end{cases}
$$

求解奖励：

$$
r_{\mathrm{solve}}=\mathbb{I}[\text{solution passes verification}].
$$

| Solver 成功率（示例 G=10） | 出题奖励 | 含义 |
| ---: | ---: | --- |
| 0% | 0 | 所有尝试失败 |
| 10% | 0.9 | 困难但至少一次成功 |
| 50% | 0.5 | 部分可解决 |
| 90% | 0.1 | 相对容易 |
| 100% | 0 | 已能稳定解决 |

此外，按任务有效性和输出格式设计惩罚，避免无效提案或无法解析的求解响应。对有效且正确格式的响应使用角色奖励；对格式正确但错误的响应可使用 -0.5，对格式错误可使用 -1。出题任务需通过执行验证才视为有效。

需要注意，成功率只是实际学习收益的代理变量。应通过独立实验验证该奖励与后续性能提升之间的关系，而非将二者直接等同。

**预期贡献：** 实现基于当前模型能力的自主课程生成，不需要人工指定任务难度演进路线。

### 3.5 创新增量 N4：多任务、多角色联合强化学习

三种推理任务与两种学习角色构成六类奖励分布。拟基于 REINFORCE++ 设计 Task-Relative REINFORCE++（TRR++），针对每个任务与角色组合分别计算奖励基线与标准差：

$$
A_{\mathrm{task,role}}=\frac{r-\mu_{\mathrm{task,role}}}{\sigma_{\mathrm{task,role}}+\epsilon}.
$$

其中 task ∈ {deduction, abduction, induction}，role ∈ {propose, solve}。$\epsilon$ 是实现时避免除零的数值稳定项。采用该设计是否比全局 REINFORCE++ 或 GRPO 更稳定、更有效，须通过公平消融验证。

**预期贡献：** 缓解不同任务及角色奖励尺度差异，支持共享参数的联合训练。

### 3.6 Task Buffer 与训练算法

初始化时只使用一个恒等函数作为简单种子，由基础模型生成并验证更多任务填充三个任务缓冲区。初始化阶段不更新模型权重。

```python
def f(x):
    return x

# Input:  "Hello World"
# Output: "Hello World"
```

正式训练每轮执行以下步骤：

1. 从历史 Task Buffer 采样参考任务，引导 Proposer 生成不同的新任务。
2. 利用 Python Executor 执行、过滤并构造有效训练问题和参考答案；将有效任务存入相应 Buffer。
3. 对三个任务类型构建 Solver 批次；若有效新任务不足，使用历史验证任务补齐。
4. 对任务进行多次求解采样，计算正确性奖励与可学习性奖励。
5. 对六类任务角色分别计算归一化优势，联合更新共享参数。
6. 重复上述过程，持续记录任务分布、奖励、独立评测与资源消耗。

### 3.7 创新增量总结

| ID | 创新 | 层次 | 预期贡献 |
| --- | --- | --- | --- |
| N1 | Absolute Zero Learning Paradigm | 范式 | 摆脱外部整理的后训练任务集 |
| N2 | Code-based Reasoning Environment | 框架 | 自主构建可验证的多类推理任务 |
| N3 | Learnability-driven Curriculum | 方法 | 动态优化具有学习潜力的任务分布 |
| N4 | Task-Relative REINFORCE++ | 算法 | 支持多角色、多任务联合训练 |

## 4. 预实验设计（Preliminary Experiment Design）

### 4.1 E1：自主任务生成的可行性

**目标：** 验证 H1，无需训练权重即可检查自主出题机制是否成立。

| 参数 | 建议配置 |
| --- | --- |
| 基础模型 | Qwen2.5-Coder-3B |
| 对照模型 | Qwen2.5-3B |
| 外部训练数据 | 无 |
| 初始种子 | 恒等函数 |
| 任务类型 | Deduction、Abduction、Induction |
| 候选数量 | 每种任务 1,000 个，先小批量调通 |
| 执行环境 | 隔离 Python Executor |
| 模型更新 | 无 |

**指标：** 有效任务率、执行成功率、重复执行一致率、去重后的任务比例、AST 多样性、程序复杂度、Solver Pass Rate 及任务难度分布。记录去重方法、异常类别和不同任务的筛选通过率。

**预期结果：** 模型能持续生成有效、多样、有学习潜力的任务，而非大量重复恒等函数或不可执行代码。

**失败处理：** 若任务质量不足，先调整历史任务采样、提示模板、过滤与去重机制，再启动正式强化学习。

### 4.2 E2：自博弈强化学习有效性

**目标：** 验证 H2，并区分合成数据、在线生成与 Proposer 优化各自的贡献。

| Group | 训练方式 | 任务来源 | Proposer 是否更新 |
| --- | --- | --- | --- |
| A | Base Model | 无后训练 | 否 |
| B | Static Synthetic RL | 初始模型一次性生成的固定数据 | 否 |
| C | Online Synthetic RL | 冻结初始模型在线生成任务 | 否 |
| D | Self-play RL | 当前模型在线生成任务 | 是 |

C 使用独立的冻结生成器副本，避免共享 Solver 权重更新导致所谓冻结 Proposer 实际发生变化。D 是拟提出的完整方案。

| 参数 | 建议初步配置 |
| --- | --- |
| Model | Qwen2.5-Coder-3B |
| Training Steps | 100–300 |
| Learning Rate | 1e-6，初始候选 |
| Rollout Number | 4–8 |
| Batch Size | 16–32，按每任务角色及实际显存明确统计口径 |
| Reward | Accuracy Reward + Learnability Reward |
| Evaluation Interval | 每 25–50 steps |
| Random Seeds | 初筛后关键组至少 3 个种子 |

上述配置为试验建议，不是已验证最优超参数。应记录有效批量、梯度累积、最大生成长度、采样温度及所有实际配置。

**评测：**

| 方向 | Benchmark |
| --- | --- |
| 输入推理 | CruxEval-I |
| 输出推理 | CruxEval-O |
| 代码生成 | HumanEval+、MBPP+ |
| 数学推理 | GSM8K、MATH500 |

所有评测集合仅用于评估，不作为出题参考样例、训练数据或奖励来源。预实验调参应使用单独开发集，保留最终测试集用于正式报告。各训练组对齐基础模型、有效更新 token、总生成 token 与计算预算；不能同时完全匹配时分别报告差异与预算归一化表现。记录生成器和求解器开销。

**预期结果：** D 优于 A 是自主学习有效的初步证据；D 优于 B、C 才能进一步支持在线联合优化的增量。如果 C 与 D 相当，则不能宣称学习型 Proposer 必然有效。

### 4.3 E3：动态课程学习与奖励函数验证

**目标：** 验证 H3，分析 Learnability Reward 是否提高学习效率。

| Group | Proposer 的任务奖励 | 目的 |
| --- | --- | --- |
| A | 无学习价值奖励 | 对照组 |
| B | $\bar p$ | 偏向容易任务 |
| C | $1-\bar p$ | 偏向困难任务（包括完全失败任务） |
| D | $\bar p(1-\bar p)$ | 偏向成功率适中的任务 |
| E | $\bar p=0$ 时为 0，否则为 $1-\bar p$ | 拟提出的可学习性奖励 |

控制任务类型、基础模型、格式奖励、验证规则和计算预算。对 A 明确不使用任务学习价值梯度；若共享模型参数，Solver 更新仍会改变出题行为，需与 E2 的冻结生成器对照区分。

**分析指标：** 任务难度分布、全对/全错任务比例、有效任务率、任务新颖性、固定独立评测集成绩、每百万生成 token 的性能增益及奖励与实际后续学习进步的相关性。

为避免动态任务分布导致误判，除当轮 Solver 成功率外，建议引入固定参考 Solver 和固定探针任务集衡量任务难度变化，并记录不同时期任务在不同检查点上的求解表现。

**预期结果：** E 在预算对齐下带来更高的学习效率，并保持一定比例困难但可解的任务。如果只是任务更难或奖励更高而独立评测没有提高，则不支持 H3。

### 4.4 E4：跨领域推理能力迁移

**目标：** 验证 H4，判断代码推理强化学习能否带来数学推理能力提升。

| Group | 训练数据来源 | 代码评测 | 数学评测 |
| --- | --- | --- | --- |
| A | Base Model，无后训练 | 是 | 是 |
| B | 人工整理的代码任务（仅外部对照） | 是 | 是 |
| C | 静态自主生成代码任务 | 是 | 是 |
| D | 自博弈代码推理任务 | 是 | 是 |

尽量复用 E2 的检查点。对照 B 单独使用外部数据，不计入拟提出方法的 Zero Data 设置。

代码评测：HumanEval+、MBPP+、LiveCodeBench。数学评测：MATH500、GSM8K、AIME、AMC 等；正式阶段可扩展至 Minerva 与 OlympiadBench。固定解码方式、最大输出长度和评测版本。

$$
\Delta_{\mathrm{math}}=S_{\mathrm{math}}^{\mathrm{after}}-S_{\mathrm{math}}^{\mathrm{before}}.
$$

**预期结果：** D 在多个独立数学评测中取得可重复的正向迁移，并与其他代码训练组比较迁移增益。若数学能力不提升，不否定 H2，但需缩小通用推理能力的结论范围。

注意：基础模型可能在预训练时已接触数学知识；需尽可能检测生成任务与评测题目的重合，不能将正向迁移解读为从零获得数学知识或完全排除预训练污染。

### 4.5 E5：关键组件消融与训练稳定性

| 实验组 | 修改 | 验证内容 |
| --- | --- | --- |
| Full Model | 完整方案 | 整体性能 |
| w/o Learnability Reward | 移除出题学习价值奖励 | 动态课程贡献 |
| w/o Proposer Training | 独立冻结生成器 | 联合出题优化贡献 |
| w/o History Buffer | 移除出题历史参考，明确是否保留补齐机制 | 历史任务引导贡献 |
| w/o Deduction | 移除演绎任务 | 演绎推理贡献 |
| w/o Abduction | 移除溯因任务 | 溯因推理贡献 |
| w/o Induction | 移除归纳任务 | 归纳推理贡献 |
| w/o TRR++ | 全局 REINFORCE++ | 分任务角色归一化贡献 |
| GRPO | 按问题分组的强化学习基线 | 不同优势估计方法的效果 |

消融任务类型时尽量重新分配剩余任务的训练预算，避免将数据量减少误认为任务类型的贡献。算法比较保持模型、奖励、任务分布和预算尽可能一致。记录训练损失、KL、奖励、梯度稳定性、无效任务率及检查点性能。

### 4.6 E6：模型规模与通用性扩展

**目标：** 验证 H5。仅在前期实验支持核心假设后扩大训练规模。

| 配置 | 目的 |
| --- | --- |
| Qwen2.5-Coder-3B / 7B / 14B | 观察同系列模型的收益随规模变化 |
| Qwen2.5-7B vs Qwen2.5-Coder-7B | 分析代码先验的影响 |
| Llama-3.1-8B | 检查跨模型家族的适用性 |

同时报告初始性能、绝对增益、相对增益与 GPU-hours / token 预算。区分固定训练步数、固定 token 预算和固定计算预算，不能仅凭有限模型规模的正向结果断言无限自我进化。

### 4.7 执行顺序及 Go/No-Go 标准

| 优先级 | 阶段 | 计算开销（相对） | 成功标准 |
| --- | --- | --- | --- |
| P0 | E1 自主任务生成 | 低 | 有效、多样任务可稳定生成 |
| P0 | E2 小规模 Self-play RL | 中 | 独立评测改善，并优于关键合成数据对照 |
| P1 | E3 奖励机制 | 中 | 学习效率及动态课程优于简单奖励 |
| P1 | E4 跨领域迁移 | 低（复用模型） | 多个数学评测观察到可重复正向迁移 |
| P2 | E5 消融 | 中至高 | 识别主要有效组件及训练稳定性 |
| P2 | E6 模型扩展 | 高 | 验证规模与模型家族适用性 |

具体数值阈值应依据小规模 E1/E2 的方差与预算事先设定，不能在查看最终测试结果后随意改变。建议关键比较报告多随机种子的均值与标准差、配对评测置信区间及效应量，避免仅报告最佳运行。

| 观察结果 | 后续决策 |
| --- | --- |
| 无法稳定生成有效任务 | 改进任务构建、过滤和去重，暂缓 RL |
| 可生成任务，但 RL 无法提升能力 | 检查奖励、训练稳定性及任务分布 |
| RL 有效，但不优于静态或冻结生成器 | 缩小创新结论或重新设计 Proposer 优化 |
| 自博弈有效，但无跨领域迁移 | 定位为自主代码推理学习，不宣称通用推理提升 |
| 自博弈有效且存在稳定跨领域迁移 | 进入完整实验、扩展和论文撰写 |

### 4.8 预期研究产物与正式论文结构

| RQ | 正式实验 | 论文产物 |
| --- | --- | --- |
| RQ1：无外部数据能否学习推理？ | 与 Zero RLVR、合成数据训练对照 | Main Results Table |
| RQ2：学习课程如何演化？ | 难度、多样性、成功率的动态分析 | Curriculum Evolution Figure |
| RQ3：是否具有跨领域迁移？ | 代码训练后数学评测 | Cross-domain Transfer Analysis |
| RQ4：哪些组件有效？ | 奖励、角色、任务类型及算法消融 | Ablation Table |
| RQ5：能否扩展？ | 不同规模及模型家族实验 | Scaling Analysis |
| RQ6：有哪些推理行为变化？ | 输出长度、枚举、试错、计划行为分析 | Qualitative Analysis |
| RQ7：有哪些风险和局限？ | 无效任务、奖励投机、安全及退化检查 | Limitations & Discussion |

预实验需保存以下可复现产物：

- [ ] 任务生成、校验、求解、奖励及强化学习代码。
- [ ] 三类任务的 JSONL 数据、验证日志与去重统计。
- [ ] 训练配置、模型版本、随机种子、代码版本和依赖锁定文件。
- [ ] 学习曲线、检查点、评测逐题结果及统计分析脚本。
- [ ] 生成 token 数、更新 token 数、GPU-hours 和运行成本记录。
- [ ] 预实验报告，注明假设是否得到支持、失败原因和下一阶段决策。

正式 Paper 建议组织为 Introduction → Related Work → Absolute Zero Paradigm → AZR Method → Experiments → Analysis → Limitations & Conclusion。任何结果表、学习曲线和科研结论均须依据真实运行的实验日志生成，不得把预期结果当作观测值。

### 4.9 主要风险与限制

| 风险 | 应对方案 |
| --- | --- |
| 任务退化或重复 | AST/语义去重，历史采样与固定探针分析 |
| Reward Hacking | 独立验证器、隐藏测试、异常样例审计 |
| 自主出题偏差 | 比较冻结生成器和动态生成器，跟踪任务覆盖范围 |
| 评测泄漏 | 隔离训练、开发及测试集合；对生成任务进行重合检查 |
| 执行安全 | 隔离沙箱、禁网、超时与内存/CPU 配额 |
| 计算成本 | 先进行无需训练的任务验证和 3B pilot，再按证据扩展 |
| 泛化边界 | 仅在实测领域下报告能力；不宣称从零学习或无限进化 |

---

**文档来源与边界（编制说明，不属于模拟立项时的先验参考工作）：**

本 Proposal 基于 Zhao et al., *Absolute Zero: Reinforced Self-play Reasoning with Zero Data*, arXiv:2505.03335v3（2025 年 10 月），尤其是 Section 2–3、Figure 2–5、Algorithm 1 和 Section 4 的评测设置。原始论文：https://arxiv.org/abs/2505.03335v3 。核心范式、三类任务、可学习性奖励和 TRR++ 来自该文；本文的实验分组、预算、风险控制、独立验证与 Go/No-Go 决策是立项阶段的建议补充。未执行任何训练或预实验。若用于盲测科研智能体，应根据评测目的删除此编制说明及目标论文标识，避免直接暴露待探索论文；同时注意预训练记忆可能造成污染。
