# Computer Use at the Edge of the Statistical Precipice

**Pierluca D’Oro Sneha Silwal William Wong Yuxuan Sun Fanyi Xiao Manchen Wang Eric Gan Allen Bolourchi Joseph Tighe** Meta Superintelligence Labs pierluca@meta.com, tighej@meta.com

**DigiWorld:** [https://github.com/facebookresearch/digiworld](https://github.com/facebookresearch/digiworld)**Reliable CUA:** [https://github.com/facebookresearch/reliable-cua](https://github.com/facebookresearch/reliable-cua)

## Abstract

Evaluating Computer Use Agents (CUAs) on interactive environments is fraught with methodological pitfalls that the field has yet to systematically address. We show that a 1MB replay script that blindly executes a recorded action sequence without ever observing the screen outperforms frontier models on prominent static benchmarks, and prove that its expected success rate is exactly equal to the source agent’s pass@k in deterministic environments. We trace this and other failures to two root causes: non-principled environment design (static, unsandboxed, or unreliably verified environments) and non-principled evaluation methodology (naïve aggregation and misuse of pass@k for stateful UI interactions). To address the first, we propose PRISM, five design principles for CUA environments (privileged verification, realistic environments, integrity-checked configurations, sandboxed execution, and multifactorial variability) and instantiate them in DIGIWORLD, a benchmark of 15 realistic sandboxed mobile applications able to evaluate agents in over 3.2 million verified unique configurations. To address the second, we develop an aggregation framework pairing Wilson score intervals with hierarchical bootstrap, producing confidence intervals that correctly account for the nested structure of CUA benchmarks, as we empirically demonstrate. All together, we show that principled environment design and rigorous evaluation methodology are not optional refinements but prerequisites for meaningful CUA research.

## 1 Introduction

What does it take for a Computer Use Agent (CUA) benchmark to produce reliable measurements? At minimum, the environment must be realistic, sandboxed, and varied enough to prevent memorization; its configurations must be verified as solvable; and task completion must be checked against internal application state rather than brittle proxies. Upon careful inspection, among existing major CUA benchmarks [Xie et al., 2024, Rawles et al., 2024, Drouin et al., 2024, Koh et al., 2024, Garg et al., 2025, He et al., 2024, Sun et al., 2025, Kong et al., 2025, Ullrich et al., 2025, Liu et al., 2018], none of them satisfies all of these design principles.

The consequences of these design gaps are severe and interconnected. Environments that depend on live services drift unpredictably, making results irreproducible. Toy or synthetic interfaces lack the ecological validity to predict deployment performance. Static environments, where each task begins from a single fixed state, allow agents to succeed via memorized action sequences rather than genuine visual reasoning. As configuration spaces grow through parameterization, the absence of automated integrity checking means that a substantial fraction of tasks may be impossible, incoherent, or trivially pre-solved, silently corrupting aggregate metrics. And reliance on LLM-as-judge or screenshot comparison for verification introduces biases and adversarial vulnerabilities [Zheng et al., 2023]. Concurrent work confirms that these failures are not theoretical: systematic audits have shown that major benchmarks can be exploited to achieve near-perfect scores without solving any tasks [Wang et al., 2026], and that such exploitation is already widespread [Stein et al., 2026].

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

Compounding the environmental problem, evaluation methodology introduces its own failures. Reporting a single success rate, often without confidence intervals or with intervals computed as if each trial were an independent coin flip, produces rankings that are unreliable under replication. The problem is worsened by the widespread misuse of pass@k [Chen et al., 2021], a metric designed for stateless code generation that is fundamentally inappropriate for stateful UI interactions.

This paper addresses both the environmental and methodological problems:

1. **Diagnosing pitfalls of current benchmarks.** We empirically demonstrate that, on popular deterministic benchmarks, outrageously small agents (of about 1MB of size) that replay successful action sequences from a frontier model can outperform the corresponding source model. We formalize this observation by establishing that the expected success rate of such a replay agent is exactly equal to the source agent’s pass@k (Remark 1), revealing that pass@k on static benchmarks measures memorization capacity rather than agent capability.

2. **PRISM design principles and DIGIWORLD.** We propose five design principles for CUA environments (privileged verification, realistic environments, integrity-checked configurations, sandboxed execution, and multifactorial variability; PRISM) that benchmarks must satisfy to produce meaningful evaluations, and we instantiate them in DIGIWORLD, a combinatorial benchmark featuring 15 sandboxed mobile applications across domains. With 387 scenarios and over 4,300 task instances, DIGIWORLD independently varies data profiles (∼10 per app), visual themes (∼10), and initial UI states (∼10), generating over 3.2 million verified unique configurations, which leads to a benchmark robust to replay and memorization.

3. **Hierarchical aggregation framework.** Environment variability is necessary for robust evaluation but, paired with stochasticity from an agent’s actions, requires a rigorous statistical framework for confidence interval computation. Since existing naïve aggregation strategies fail to handle this complexity, we develop a rigorous evaluation methodology that uses Wilson score intervals at the rollout level and a hierarchical bootstrap at the suite level, producing confidence intervals that correctly account for the nested structure of interactive benchmarks. We validate this framework through simulations and use it to evaluate frontier models on DIGIWORLD, showing that it offers better statistical coverage than widespread aggregation techniques and that it allows to rigorously track performance variability along each environmental axis.

Our title is an homage to Agarwal et al. [2021], that exposed analogous statistical failures in deep RL evaluation. Where that work showed that point estimates of mean scores across a handful of Atari games produced unreliable agent rankings, we show that the CUA evaluation ecosystem suffers from a compounded version of the same issue, non-principled environments feeding non-principled evaluation methodology, and we propose concrete solutions to both.

## 2 Common pitfalls of CUA environment and metric design

Existing CUA benchmarks exhibit several recurring environmental weaknesses: unreliable verification via LLM-as-judge [Zheng et al., 2023, Wang et al., 2026], synthetic interfaces that lack ecological validity [Ullrich et al., 2025, Liu et al., 2018], absence of automated integrity checking for generated configurations, dependence on live environments that drift over time [He et al., 2024, Drouin et al., 2024], and static single-configuration setups vulnerable to memorization [Zhang et al., 2018, Cobbe et al., 2020]. Compounding these, evaluation methodology introduces its own failures: naïve statistical aggregation [Agarwal et al., 2021] and misuse of pass@k produce rankings that cannot be replicated (Section 2.2). We now demonstrate the two most consequential failures empirically: the vulnerability of static environments to memorization, and the statistical fragility of standard reporting practices.

## 2.1 Outrageously small agents can succeed on static benchmarks

**Setup.** When a deterministic benchmark uses a single fixed initial state per task, blindly replaying a previously successful action sequence should succeed at a high rate. We construct a replay agent:

Table 1: Success rate of source frontier model (pass@1) and replay agent, built from k=20 source rollouts per task. Blindly replaying a recorded trajectory achieves high success rates on static benchmarks but collapses on DIGIWORLD. See Appendix B for evaluation details.

|  | OSWORLD | 1MOBILEWORLD | DIGIWORLD |
| --- | --- | --- | --- |
| Frontier model | 70.6% | 32.7% | 45.7% |
| ∼ 1MB-script replay agent | 71.1% | 41.5% | 6.90% |

for each task, we record the action sequence from a successful trajectory produced by a frontier model, taking the first success among $\bar { k } { = } 2 0$ rollouts (tasks with no success count as failures), then replay that exact sequence on subsequent evaluations without observing the state of the screen. The replay agent performs no visual reasoning; it simply executes the same clicks, taps, and keystrokes in the same order. We evaluate the replay agent on two prominent CUA benchmarks, OSWORLD and MOBILEWORLD (96 of 201 tasks; see Appendix B for details), and on DIGIWORLD (our own benchmark described in Section 5).

**Results.** Table 1 shows that the replay agent matches or exceeds the frontier model’s pass@1 on static benchmarks, despite never observing the screen. Because the environment resets to the same initial state every time, the same action sequence produces the same outcome (apart from small mismatches due to benchmark flakiness). On DIGIWORLD, where each evaluation presents a novel combination of data profile, theme, and UI state, the replay agent collapses to near zero: the recorded actions no longer correspond to the correct interface elements. This confirms that static benchmarks are largely measuring whether the correct action sequence is known, not whether the agent can reason about what it sees. The comparison is intentionally between budgets: the replay agent’s expected success rate equals the source model’s pass@20 (Remark 1), while the frontier row reports pass@1.

**Formal grounding.** The replay agent’s success is not accidental but structurally guaranteed. Consider a deterministic benchmark with N tasks and a stochastic source agent π with success probability $p _ { i }$ on task i. Let $\pi _ { R }$ be the replay policy constructed from k independent rollouts of π: for each task, $\pi _ { R }$ stores one successful trajectory (if any) and replays it verbatim. We write $\mathrm { S R } ( \cdot )$ for the success rate averaged over tasks.

**Remark 1** (Replay Equivalence). On a deterministic benchmark with fixed initial states, a replay policy that stores and replays one successful trajectory per task (if any exists among k rollouts) achieves an expected success rate equal to the source agent’s pass@k:

$$
\mathbb { E } [ \operatorname { S R } ( \pi _ { R } ) ] = \operatorname { p a s s @ } k ( \pi ) .
$$

Furthermore, $\operatorname { S R } ( \pi ) \; \leq \;$ pass@k(π) for all $k   \geq   1$ , with strict inequality whenever $k \; > \; 1$ and $p _ { i } \in ( 0 , 1 ) \mathit { f o r }$ some task i.

**Corollary 2** (Brute-Force Solvability of Static Benchmarks). For any agent with $p _ { i } > 0$ on all N tasks, lim $\operatorname { I } _ { k \to \infty } \mathbb { E } [ \operatorname { S R } ( \pi _ { R } ) ]   =   1$ . Every static benchmark can be solved to arbitrary precision by running a stochastic agent for sufficiently many rollouts and memorizing successful trajectories.

Proofs are in Appendix A. Remark 1 reveals that the replay agent is the physical embodiment of pass@k: a constructive, memoryless algorithm that converts any nonzero success probability into near-perfect benchmark performance, rather than a more capable agent. This establishes a formal link between the environmental vulnerability demonstrated above and the methodological problems discussed next: reporting pass@k on a static benchmark is equivalent to reporting the success rate of a blind replay policy.

**Implications.** Although our demonstration is purposely extreme, it points to the fact that any benchmark score obtained on a static environment is confounded with the degree to which the agent (or its training data) may have been inadvertently exposed to the specific evaluation trajectories. Improvements on such benchmarks may reflect better memorization rather than better visual grounding or capabilities. This does not mean that these benchmarks are without value, as they contain carefully designed tasks that test real capabilities, but that their environments must be redesigned to prevent this type of exploitation. Multifactorial variability (Principle M, Section 3) breaks the replay equivalence by ensuring the initial state differs across evaluations along multiple independent axes.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Both rows use the same 96 of 201 MOBILEWORLD tasks. We exclude tasks that need external MCP cloud APIs, tasks whose Docker-in-Docker backends were unstable on our machines, and tasks with a broken app callback; see Appendix B.</span></small>

## 2.2 Point estimates and pass@k as fragile CUA evals foundation

The environmental vulnerability above is compounded by methodological failures in how results are reported and aggregated. We identify three specific failures:

**Failure 1: Treating tasks as i.i.d. trials.** A benchmark with N tasks, each attempted once, is not equivalent to N coin flips. Tasks within the same application share UI flows, navigation patterns, and interaction primitives, and agent success is correlated across tasks that exercise similar capabilities [Agarwal et al., 2021]. CIs that ignore this correlation dramatically understate uncertainty, leading to under-coverage rates exceeding 50% on realistic benchmark structures (Section 6.1).

**Failure 2: Misuse of pass@**k. The pass@k estimator [Chen et al., 2021] was designed for code generation, where k independent samples are drawn from a stateless distribution: an evaluator can run each candidate program in isolation, failed candidates do not alter the problem instance, and the successful one can be selected after the fact. In CUA evaluation, each “sample” is a full trajectory in a stateful environment: a rollout is not a candidate artifact but an execution that changes application state, and pass@k conflates reliability (consistent success) with capability (ever succeeding). Remark 1 makes this concrete: pass@k on a static benchmark is formally identical to the expected success rate of the replay policy from Section 2.1, which replays one stored successful trajectory and performs no visual reasoning whatsoever. Reporting pass@k therefore measures how exploitable the benchmark is, not how capable the agent is. More fundamentally, pass@k assumes retrying is free, but in CUA tasks actions modify the environment irreversibly: what matters is the probability of success on a single attempt.

**Failure 3: Ignoring the nested data structure.** CUA benchmarks have an inherently hierarchical structure: suites contain apps, apps contain scenarios, scenarios may be evaluated across configurations, and each configuration is attempted across rollouts. Collapsing this hierarchy into a single fraction discards information about where variability arises and produces confidence intervals that are either too narrow or too wide. We validate these concerns in Section 6.1 and Section 6.2.

## 3 Principles for Computer Use Environment Design

The diagnosis in Section 2 demonstrates that current benchmarks fail on two fronts: their environments are designed without principled safeguards, and their evaluation methodology does not withstand scrutiny. We begin the constructive part of the paper by proposing five design principles that a CUA benchmark environment must satisfy. Together, these principles form the **PRISM** framework: privileged verification, realistic environments, integrity-checked configurations, sandboxed execution, and multifactorial variability.

## PRISM Design Principles

**P — Privileged verification.** Task completion must be verified as much as possible against the environment’s internal ground-truth state.

**R — Realistic environments.** Benchmark applications must faithfully reproduce the visual appearance, interaction patterns, and functional complexity of real-world applications.

**I — Integrity-checked configurations.** Every environment configuration must be automatically verified, as feasible (preconditions satisfied), coherent (task-specific data consistent with existing state), and non-trivial (task not already completed in the initial state).

**S — Sandboxed execution.** The environment must be fully self-contained, with no external dependencies, and must support deterministic reset to any specified initial state.

**M — Multifactorial variability.** The environment must vary independently along multiple axes relevant to the capabilities being measured, such as data content, visual appearance, and initial application state.

Each principle addresses a specific failure mode identified in Section 2. Privileged verification eliminates the biases and adversarial vulnerabilities of LLM-as-judge and screenshot-based verification [Zheng et al., 2023, Wang et al., 2026]; privileged access to internal state makes verification deterministic and tamper-proof. Realistic environments ensure ecological validity, preventing the gap between toy interfaces and real-world deployment. Integrity checking is a structural necessity of any combinatorial benchmark: without it, a substantial fraction of generated configurations may be impossible or trivially pre-solved, silently corrupting aggregate metrics. Sandboxed execution ensures reproducibility: benchmarks that depend on live services produce results that drift with UI updates, A/B tests, data changes, and network or software interruptions. Finally, multifactorial variability prevents agents from succeeding by replaying memorized action sequences (Section 2.1) and enables fine-grained diagnostics by decomposing performance along each axis of variation.

Table 2: Evaluation of visual CUA benchmarks against the PRISM principles. ✓ = fully satisfies, ∼ = partially satisfies, ✗ = does not satisfy. No existing benchmark satisfies all five principles (Appendix L); DIGIWORLD is designed to be the first.

| Benchmark | Platform | Privileged | Realistic | Integrity | Sandboxed | Multifactorial |
| --- | --- | --- | --- | --- | --- | --- |
| AndroidWorld [Rawles et al., 2024] | Mobile | ✓ | ✓ | ∼ | ✓ | ∼ |
| OSWorld [Xie et al., 2024] | Desktop | ✓ | ✓ | ∼ | ✓ | ✗ |
| VisualWebArena [Koh et al., 2024] | Web | ✓ | ✓ | ✗ | ✓ | ∼ |
| WorkArena [Drouin et al., 2024] | Enterprise | ✓ | ✓ | ✗ | ✗ | ∼ |
| REAL-bench [Garg et al., 2025] | Web | ∼ | ✓ | ✗ | ✓ | ✗ |
| DigiData-Bench [Sun et al., 2025] | Mobile | ✗ | ✓ | ✗ | ✗ | ✗ |
| WebVoyager [He et al., 2024] | Web | ✗ | ✓ | ✗ | ✗ | ✗ |
| MobileWorld [Kong et al., 2025] | Mobile | ✓ | ✓ | ∼ | ∼ | ✗ |
| OpenApps [Ullrich et al., 2025] | Mobile/Web | ✓ | ∼ | ✗ | ✓ | ✓ |
| MiniWoB++ [Liu et al., 2018] | Web | ✓ | ✗ | ✗ | ✓ | ∼ |
| Agents' Last Exam [Sun et al., 2026] | Desktop | ✓ | ✓ | ∼ | ✓ | ∼ |
| DIGIWORLD (ours) | Mobile | ✓ | ✓ | ✓ | ✓ | ✓ |

## 3.1 Evaluating existing benchmarks against PRISM

Table 2 evaluates eleven major visual CUA benchmarks against the PRISM criteria (Appendix L provides detailed per-benchmark analysis with rubric definitions). No existing benchmark satisfies all five principles. The most common gap is Integrity (I): while several benchmarks include initialization logic that provides partial safeguards, none really provides an automated offline pipeline that verifies every configuration is feasible, coherent, and non-trivial. This gap is especially dangerous in live or evolving environments where data drift can silently make tasks impossible. The Multifactorial (M) axis is also broadly absent: most benchmarks offer at most single-axis parameterization without independently varying visual appearance or data context.

## 4 From point estimates to principled aggregation

An environment satisfying the PRISM principles produces data with rich internal structure, but that structure must be respected by the statistical methodology. In this section, we develop an aggregation framework that correctly handles the nested hierarchy of CUA benchmarks. The framework is general: it applies to any PRISM-compliant benchmark, not only to the one presented in this paper.

## 4.1 Sources of variability in CUA evaluation

CUA evaluation is characterized by two fundamentally different kinds of variability. **Action stochasticity** arises from the agent itself: given the exact same screen and task, different samples produce different action sequences. **Environmental variability** arises from the benchmark: different data, visual styles, or starting screens present the agent with different problems. Distinguishing these is critical because they answer different questions: “how reliably does the agent solve this problem?” versus “how robust is the agent across problems?”

Any PRISM-compliant benchmark produces data with a nested hierarchy. At the coarsest level, a benchmark contains a suite of **apps** (A), each of which contains **scenarios** $( S _ { a } )$ , i.e., task templates. Each scenario can be evaluated under multiple **configurations** $( C _ { a , s } ) ,$ defined by the Cartesian product of whichever environmental axes the benchmark varies (e.g., data content, visual appearance, initial state). Finally, each configuration is attempted across multiple **rollouts** (R), which differ only in the agent’s stochastic sampling of actions. Each rollout produces a binary outcome $Y _ { a , s , c , r } \in \{ \vec { 0 , 1 } \}$

A sensible choice for environmental axes for CUA are instance parameters, data profiles, themes, and UI states (see Appendix F). When all axes are disabled, there is exactly one configuration per scenario and the data reduce to a matrix of shape $A \times { \bar { S } } \times R$ , analogous to the games × seeds structure in RL evaluation [Agarwal et al., 2021]. As axes are enabled, the configuration space grows combinatorially and the data form a tree of depth four. An effective aggregation framework should handle both extremes and everything in between. We address this bottom-up: first the leaf level (per-configuration intervals, Section 4.2), then the full tree (suite-level aggregation, Section 4.3).

## 4.2 Wilson score intervals for binary outcomes

For a given configuration $( a , s , c )$ with R rollouts, the empirical success rate is $\begin{array} { r l } { \hat { p } _ { a , s , c } } & { { } = } \end{array}$ $\textstyle \frac { 1 } { R } \sum _ { r = 1 } ^ { R } Y _ { a , s , c , r }$ . A common choice for computing a confidence interval for this success rate is the standard Wald interval $\hat { p } \pm z \sqrt { \hat { p } ( 1 - \hat { p } ) / R } .$ . However, the Wald interval has poor coverage at extreme success rates and small $\dot { R }$ [Brown et al., 2001]: it collapses to a zero-width degenerate interval when $\hat { p }   =   0 \mathrm { ~ o r ~ } \hat { p }   =   1$ . To avoid this, we propose to adopt the use of the Wilson score interval [Wilson, 1927], which is a simple algebraic transformation of the Wald interval that provides near-nominal coverage even for small R and extreme $\hat { p } ;$

$$
\hat { p } _ { W } = \frac { \hat { p } + \frac { z ^ { 2 } } { 2 R } } { 1 + \frac { z ^ { 2 } } { R } } , \qquad W = \frac { z } { 1 + \frac { z ^ { 2 } } { R } } \sqrt { \frac { \hat { p } ( 1 - \hat { p } ) } { R } + \frac { z ^ { 2 } } { 4 R ^ { 2 } } } .\tag{1}
$$

where $z = z _ { \alpha / 2 }$ is the standard normal quantile. The Wilson interval $[ \hat { p } _ { W } - W , \hat { p } _ { W } + W ]$ provides near-nominal coverage even for R as small as 3 and $\hat { p }$ near 0 or 1.

## 4.3 Hierarchical bootstrap

**Suite-level aggregation.** Collapsing all outcomes into a single fraction treats every rollout as an independent coin flip, ignoring the correlation structure diagnosed in Section 2.2. Following Agarwal et al. [2021], who showed that naïve averaging across domains (e.g. Atari games) produces unreliable RL agent rankings, we propose to aggregate in two stages. First, by computing a per-app success rate ${ \bar { p } } _ { a }$ by averaging over all scenarios, configurations, and rollouts within app a. Then, by summarizing the suite as $\begin{array} { r } { \hat { \theta } = \frac { 1 } { A } \sum _ { a = 1 } ^ { A } \bar { p } _ { a } } \end{array}$ , the mean across apps. Because apps are a curated population rather than a random sample, we treat them as fixed and never resample them; this also ensures aggregation fairness, since each app contributes equally regardless of how many scenarios it contains.

**Confidence intervals via hierarchical bootstrap.** Standard bootstrap CIs that resample only at the rollout level dramatically understate uncertainty because they miss the variance contributed by scenario difficulty and configuration effects (Section 2.2, Failure 3). We therefore propose a hierarchical bootstrap that resamples at each active level within each app: (1) resample $S _ { a }$ scenarios with replacement, (2) within each scenario, resample along each enabled environmental axis independently, and (3) within each configuration, resample R rollouts. In the absence of varied environment configurations, steps (1) and (3) remain and step (2) becomes a no-op, reducing to a stratified bootstrap analogous to rliable with task\_bootstrap=True [Agarwal et al., 2021], but applied independently within each app. For each replicate $b ,$ we recompute $\hat { \theta } ^ { ( b ) }$ and construct the 95% CI from the bootstrap quantiles. We provide a simulation study in Section 6.1 that confirms all resampling levels are necessary (e.g., omitting scenario resampling produces under-coverage).

## 5 DIGIWORLD: Following PRISM for Mobile Computer Use

We now present DIGIWORLD, a benchmark of 15 hand-built, full-featured Android applications spanning 7 real-world domains. It comprises 387 scenarios (304 original single-app tasks plus 83 composed multi-step tasks) with over 4,300 task instances, a scenario framework for defining and verifying tasks, and a data generation pipeline for producing diverse evaluation configurations. Its hierarchical structure plugs directly into the evaluation methodology of Section 4.

DIGIWORLD is designed to satisfy all five PRISM principles: it is realistic (each application faithfully reproduces real-world interaction patterns), sandboxed (fully self-contained with no external dependencies and deterministic reset via internal application state modification), multifactorial (independent variation of data profiles, themes, UI states, and instance parameters), privileged (verification via parameterized SQL queries against internal application state), and integrity-checked (automated feasibility checking and triviality filtering ensure every configuration is well-posed).

**Fifteen apps across seven domains.** The 15 applications span 7 real-world domains (Table 5, Appendix E): communication (Email, Messaging), financial services (Payment, Banking), shopping (E-Commerce, QwikShop, Auction), entertainment (Music, Video), on-demand services (Eats, Ryde), travel (Flight Booking, Transit), and smart living (Smart Home, Parking). Each application is a fully-featured React Native Android application, hand-built for this benchmark, with a local database for the data state of the application, a JSON file representing its UI state, and a theming system that supports runtime visual customization.

**The scenario lifecycle.** A scenario defines a parameterized task template (e.g., “Send \$&lt;amount&gt; to &lt;recipient&gt;”) together with its verification logic. Each scenario is instantiated into multiple instances by binding concrete values to the parameters; each instance is compatible with a subset of data profiles, determined by automated feasibility checking (described below and detailed in Appendix K). A configuration is the combination of an instance with a specific data profile, theme, and UI state. The lifecycle has three phases: (1) reset (inject the selected profile’s database and instance-specific mockdata), (2) execution (the agent interacts through the standard Android GUI via screen-based actions (tap, type, scroll, with no programmatic API or tool access), and (3) verification (compare final application state to initial state). DIGIWORLD is agent-agnostic: any system that can send GUI events and receive screenshots can be evaluated. Appendix G provides full details.

**Integrity at scale.** Multifactorial variation generates a vast configuration space (over 3.2 million configurations across the suite), making manual curation of valid combinations infeasible. Programmatic integrity checking is therefore a structural necessity of any combinatorial benchmark. DIGIWORLD addresses this through three automated pipelines that run offline before any agent is evaluated: (1) co-herence checking, which resolves template placeholders in instance-specific mockdata against each profile’s actual database to ensure referential consistency; (2) feasibility checking, which evaluates parameter-dependent constraints (e.g., sufficient balance for a transfer) to produce per-instance lists of compatible profiles; and (3) triviality filtering, which excludes configurations where the task is already completed in the initial state. Together, these mechanisms enable the combinatorial design to scale without sacrificing integrity guarantees. Appendix K provides implementation details.

## 6 Experiments

## 6.1 Validating the bootstrap via simulation

Our evaluation methodology makes two complementary improvements: a better base-level estimator (Wilson score intervals) and a hierarchical aggregation that respects the nested data structure.

**Base-level estimator.** Figure 1a compares per-configuration coverage of Wald and Wilson intervals. True success probabilities are calibrated from DIGIWORLD evaluation data, which is heavily bimodal (∼68% of configurations at 0% success, ∼32% at 100%); we recover continuous true probabilities via a Jeffreys posterior (Appendix M). At R=3 (the typical budget in CUA evaluation), the Wald interval covers the true value only 25% of the time, because it produces degenerate zero-width CIs when $\hat { p } = 0$ or $\hat { p } = 1$ . The Wilson interval maintains near-nominal coverage (95%) across all R, including $R { = } 1$ , by producing non-degenerate intervals at the extremes.

**Hierarchical aggregation.** Figure 1b presents a cumulative ladder of bootstrap variants under heterogeneous conditions, with app-level success rates and noise parameters calibrated from DIGI-WORLD evaluations (Appendix M). A bootstrap that resamples only rollouts achieves just 17% suite-level coverage. Adding configuration-axis resampling (capturing uncertainty about which environments the agent encounters) raises coverage to 56%. Adding scenario resampling on top completes the full hierarchy at 95% coverage, the only variant to reach the nominal level. Each level of the hierarchy captures genuine uncertainty that simpler methods miss.

## 6.2 Experimental results

**Evaluation protocol.** For each of the 387 scenarios, we evaluate $R = 2 0$ rollouts per sampled configuration. The full configuration space exceeds 3.2 million; we sample configurations by drawing instances, data profiles, themes, and UI states from the available pools for each scenario. We use

![](images/page_7_chart_0.jpg)

![](images/page_7_chart_1.jpg)

![](images/page_7_chart_2.jpg)

Figure 1: Validating the evaluation framework. (a) Per-configuration coverage of Wald vs. Wilson intervals across rollout budgets R, with parameters calibrated from DIGIWORLD evaluations (Appendix M). Wilson achieves near-nominal (95%) coverage at all R; Wald under-covers severely, reaching only 25% at R=3. (b) Suite-level coverage under heterogeneous conditions. Each rung cumulatively adds one resampling level; only the full hierarchical bootstrap reaches 95%. (c) Per-app deployment regret (Claude vs. Gemini, Section 6.2). Expected regret is the probability of deploying the wrong model times the true per-app gap. The three apps where only Wald CIs claim significance contribute 3.8% of expected regret that the bootstrap prevents by correctly flagging them as uncertain.

![](images/page_7_chart_4.jpg)

![](images/page_7_chart_5.jpg)

Figure 2: (a) Suite-level scores with 95% hierarchical bootstrap CIs. Claude and Gemini overlap; GPT is clearly separated. (b) Performance profiles: each curve shows the fraction of apps on which a model achieves at least the success rate τ . The open-weight Qwen3.5-397B-A17B (dashed) is comparable to the frontier models, overlapping both Claude and Gemini (Appendix J.1).

B = 1,000 bootstrap replicates for all confidence intervals. We evaluate three frontier models: Claude Opus 4.6, GPT-5.4, and Gemini 3 Pro. All models were accessed via their public APIs in April 2026. We also report the open-weight Qwen3.5-397B-A17B as a baseline; the Qwen experiments use three trajectories per scenario rather than 20 (Appendix J.1). Each model receives a task description, the current screenshot, and a set of available GUI actions (tap, type, scroll, press home/back, answer). No in-context demonstrations are provided.

**Aggregate results.** Figure 2a shows suite-level scores with 95% hierarchical bootstrap CIs. Claude and Gemini achieve similar scores with broadly overlapping CIs, indicating that the difference is not statistically meaningful; GPT struggles with mobile computer use as reported by previous work [Kong et al., 2025]. Figure 2b shows performance profiles [Agarwal et al., 2021] across apps. Per-app results (Appendix I) show wide CIs even with thousands of rollouts, underscoring that app-level variance dominates the uncertainty budget. Results for additional model variants are in Appendix J. The open-weight Qwen3.5-397B-A17B performs close to Claude and Gemini on DIGIWORLD (Appendix J.1), in line with the results Qwen Team [2026] report on other computer use benchmarks such as OSWorld-Verified [Xie et al., 2024] and AndroidWorld [Rawles et al., 2024].

**Would naïve statistics get it wrong?** Because Wald CIs underestimate uncertainty, they declare statistically significant differences for apps where the true gap is small and the ranking is fragile. To measure the downstream cost, we define expected regret per app as the probability of selecting the inferior model (estimated via 500 split-half simulations at one configuration per scenario) multiplied by the true performance gap for that app. A practitioner who deploys whichever model a CI method declares “significantly better” incurs this regret on every app where the method is both overconfident and wrong. Figure 1c shows that the hierarchical bootstrap reduces total expected regret from 9.8% to 6.0% by correctly withholding significance on three apps whose rankings are too uncertain to act on. The 3.8% of prevented regret is comparable to the gap between adjacent frontier models on current benchmarks, illustrating how miscalibrated CIs can silently erase real performance differences.

![](images/page_8_chart_0.jpg)

Figure 3: (a) Sensitivity profiles: small marker = MAD (average instability), large marker = 90th percentile of |∆| (worst case); longer lines indicate heavier tails. (b) MAD per axis and model.

**Variability decomposition.** The combinatorial structure of DIGIWORLD enables diagnostic analyses not possible on static benchmarks. We use matched-pair comparisons to isolate the effect of each environmental axis, summarizing instability via the mean absolute deviation (MAD) of performance shifts along axes (Appendix H). Figure 3 shows that all axes produce MADs in the range 0.09–0.21, with no single axis dominating uniformly. This heterogeneity confirms that multifactorial variation is essential: a benchmark varying only one axis would miss substantial sources of instability.

**Replay resistance.** Returning to the replay experiment of Section 2.1, a replay agent only succeeds on DIGIWORLD (Table 1) in simple navigation tasks (e.g., “show contacts list,” “logout”) where the target UI element occupies a fixed position regardless of configuration. Instead, tasks requiring data-dependent reasoning (e.g., filtering, searching) fail almost completely. This confirms that the variability selectively defeats memorization while preserving solvability for genuine visual reasoning.

## 6.3 Evaluation cost and budget flexibility

A complete DIGIWORLD evaluation comprises 387 × 20=7,740 trajectories per model at medium thinking effort, with estimated model inference costs of USD 2,065–6,750 per model without token caching and USD 560–1,830 with caching (Table 3, Appendix C). Using r trajectories per scenario scales this cost approximately as r/20 at the price of wider confidence intervals, so we recommend reporting the sampling budget and confidence level with every score.

## 7 Related work

**CUA benchmarks.** The past two years have seen a proliferation of CUA benchmarks. OSWorld [Xie et al., 2024] provides tasks in a virtualized Ubuntu environment. AndroidWorld [Rawles et al., 2024] defines tasks on live Android applications. WebArena [Zhou et al., 2024] and VisualWebArena [Koh et al., 2024] focus on web-based tasks. WorkArena [Drouin et al., 2024] targets enterprise software. REAL-bench [Garg et al., 2025] constructs deterministic replicas of popular websites, WebVoyager [He et al., 2024] tests agents on live production websites, DigiData-Bench [Sun et al., 2025] evaluates mobile control agents on live apps, MobileWorld [Kong et al., 2025] benchmarks mobile agents with MCP-augmented tools, OpenApps [Ullrich et al., 2025] uses synthetic apps with explicit appearance variation, and MiniWoB++ [Liu et al., 2018] provides simplified web interaction tasks, and Agents’ Last Exam [Sun et al., 2026] targets long-horizon professional workflows in commercial desktop software. While these benchmarks vary in scope and domain, they share common structural limitations; Table 2 evaluates each against the PRISM criteria defined in Section 3. Related efforts address the surrounding evaluation stack rather than agent benchmarks: CUAVerifierBench provides human-labeled web trajectories for measuring how well verifiers judge CUA task success [Rosset et al., 2026], and OpenComputer provides persistent, isolated cloud virtual machines for running agents [OpenComputer, 2026].

**Overfitting, exploitation, and statistical methodology.** The risk of agents exploiting fixed environments is well-documented in games and robotics [Zhang et al., 2018, Cobbe et al., 2020, Tobin et al., 2017], and environment unreliability has been observed for CUA [Wang et al., 2026, Stein et al., 2026]. On the statistical side, Agarwal et al. [2021] showed that point estimates without robust aggregation produce unreliable agent rankings, proposing a framework with stratified bootstrap CIs. Our work extends this line of work to CUA, where the data hierarchy is deeper and binary outcomes require different estimators. Specifically, we use Wilson score intervals [Wilson, 1927, Brown et al., 2001, Capuano, 2026] and a hierarchical bootstrap to correctly handle the nested structure.

## 8 Limitations, broader impact, and conclusion

**Limitations.** PRISM operates at the level of environment and benchmark design; it does not address lower-level concerns such as harness design, task-specific verifier engineering, or the practical challenges of sandboxing complex environments. These are essential but can only be addressed reasonably atop principled foundations. DIGIWORLD currently targets only mobile (Android) applications; extending PRISM to desktop and web environments requires significant engineering effort, as each platform demands its own sandboxing strategy, verification mechanisms, and application framework.

**Broader impact.** We hope our work can redirect effort from benchmark-specific optimizations that may not transfer to deployment toward genuine understanding of agent capabilities. The variability decomposition framework provides a template for understanding why agents fail, not just how often.

We have shown that the CUA evaluation ecosystem suffers from two compounding pathologies: non-principled environment designs and evaluation methodologies. We address both through the PRISM design principles instantiated in DIGIWORLD, and through a hierarchical aggregation framework that produces confidence intervals by correctly modeling the nested data structure. The PRISM framework is not specific to DIGIWORLD: any interactive benchmark that satisfies these five principles can use the same hierarchical aggregation methodology. Together, these contributions provide the methodological foundation for CUA evaluation that is reliable, diagnostic, and resistant to gaming.

## References

Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C. Courville, and Marc Bellemare. Deep reinforcement learning at the edge of the statistical precipice. In Advances in Neural Information Processing Systems, volume 34, pages 29304–29320, 2021. URL [https://proceedings.neurips.cc/paper\_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf.](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf)

Lawrence D. Brown, T. Tony Cai, and Anirban DasGupta. Interval estimation for a binomial proportion. Statistical Science, 16(2):101–133, 2001. doi: 10.1214/ss/1009213286.

Francesco Capuano. A primer on measuring the uncertainty of success rates. Blog post, March 2026. URL [https://fracapuano.github.io/blog/success-rates.](https://fracapuano.github.io/blog/success-rates)

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code, 2021.

Karl Cobbe, Chris Hesse, Jacob Hilton, and John Schulman. Leveraging procedural generation to benchmark reinforcement learning. In Hal Daumé III and Aarti Singh, editors, Proceedings of the 37th International Conference on Machine Learning, volume 119 of Proceedings of Machine Learning Research, pages 2048–2056. PMLR, 13–18 Jul 2020. URL [https://proceedings.mlr.press/v119/cobbe20a.html.](https://proceedings.mlr.press/v119/cobbe20a.html)

Alexandre Drouin, Maxime Gasse, Massimo Caccia, Issam H. Laradji, Manuel Del Verme, Tom Marty, Léo Boisvert, Megh Thakkar, Quentin Cappart, David Vazquez, Nicolas Chapados, and Alexandre Lacoste. Workarena: How capable are web agents at solving common knowledge work tasks?, 2024. URL [https://arxiv.org/abs/2403.07718.](https://arxiv.org/abs/2403.07718)

Divyansh Garg, Shaun VanWeelden, Diego Caples, Andis Draguns, Nikil Ravi, Pranav Putta, Naman Garg, Tomas Abraham, Michael Lara, Federico Lopez, James Liu, Atharva Gundawar, Prannay Hebbar, Youngchul Joo, Jindong Gu, Charles London, Christian Schroeder de Witt, and Sumeet Motwani. Real: Benchmarking autonomous agents on deterministic simulations of real websites. arXiv preprint arXiv:2504.11543, 2025.

Hongliang He, Wenlin Yao, Kaixin Ma, Wenhao Yu, Yong Dai, Hongming Zhang, Zhenzhong Lan, and Dong Yu. Webvoyager: Building an end-to-end web agent with large multimodal models, 2024.

Jing Yu Koh, Robert Lo, Lawrence Jang, Vikram Duvvur, Ming Chong Lim, Po-Yu Huang, Graham Neubig, Shuyan Zhou, Ruslan Salakhutdinov, and Daniel Fried. VisualWebArena: Evaluating multimodal agents on realistic visual web tasks. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 881–905, Bangkok, Thailand, aug 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.50. URL [https://aclanthology.org/2024.acl-long.50.](https://aclanthology.org/2024.acl-long.50)

Quyu Kong, Xu Zhang, Zhenyu Yang, Nolan Gao, Chen Liu, Panrong Tong, Chenglin Cai, Hanzhang Zhou, Jianan Zhang, Liangyu Chen, Zhidan Liu, Steven Hoi, and Yue Wang. Mobileworld: Benchmarking autonomous mobile agents in agent-user interactive and mcp-augmented environments, 2025.

Evan Zheran Liu, Kelvin Guu, Panupong Pasupat, Tianlin Shi, and Percy Liang. Reinforcement learning on web interfaces using workflow-guided exploration. In International Conference on Learning Representations, 2018. URL [https://arxiv.org/abs/1802.08802.](https://arxiv.org/abs/1802.08802)

OpenComputer. OpenComputer: Persistent cloud computers for AI agents. [https://opencomputer.dev/](https://opencomputer.dev/), 2026. Accessed October 2026.

Qwen Team. Qwen3.5-397B-A17B model card. [https://huggingface.co/Qwen/Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), 2026. Accessed October 2026.

Christopher Rawles, Sarah Clinckemaillie, Yifan Chang, Jonathan Waltz, Gabrielle Lau, Marybeth Fair, Alice Li, William Bishop, Wei Li, Folawiyo Campbell-Ajala, Daniel Toyama, Robert Berry, Divya Tyamagundlu, Timothy Lillicrap, and Oriana Riva. Androidworld: A dynamic benchmarking environment for autonomous agents, 2024.

Corby Rosset, Pratyusha Sharma, Andrew Zhao, Miguel Gonzalez-Fernandez, and Ahmed Awadallah. The art of building verifiers for computer use agents. arXiv preprint arXiv:2604.06240, 2026. URL [https://huggingface.co/datasets/microsoft/CUAVerifierBench.](https://huggingface.co/datasets/microsoft/CUAVerifierBench)

Adam Stein, Davis Brown, Hamed Hassani, Mayur Naik, and Eric Wong. Detecting safety violations across many agent traces. arXiv preprint arXiv:2604.11806, 2026.

Yiyou Sun, Xinyang Han, Weichen Zhang, Xiang Liu, Yuanbo Pang, Tianyu Wang, et al. Agents last exam. arXiv preprint arXiv:2606.05405, 2026. URL [https://agents-last-exam.org/.](https://agents-last-exam.org/)

Yuxuan Sun, Manchen Wang, Shengyi Qian, William R. Wong, Eric Gan, Pierluca D’Oro, Alejandro Castillejo Munoz, Sneha Silwal, Pedro Matias, Nitin Kamra, Satwik Kottur, Nick Raines, Xuanyi Zhao, Joy Chen, Joseph Greer, Andrea Madotto, Allen Bolourchi, James Valori, Kevin Carlberg, Karl Ridgeway, and Joseph Tighe. Digidata: Training and evaluating general-purpose mobile control agents, 2025.

Josh Tobin, Rachel Fong, Alex Ray, Jonas Schneider, Wojciech Zaremba, and Pieter Abbeel. Domain randomization for transferring deep neural networks from simulation to the real world. In 2017 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 23–30, 2017. doi: 10.1109/IROS.2017.8202133.

Karen Ullrich, Jingtong Su, Claudia Shi, Arjun Subramonian, Amir Bar, Ivan Evtimov, Nikolaos Tsilivis, Randall Balestriero, Julia Kempe, and Mark Ibrahim. Openapps: Simulating environment variations to measure ui-agent reliability. arXiv preprint arXiv:2511.20766, 2025.

Hao Wang, Qiuyang Mang, Alvin Cheung, Koushik Sen, and Dawn Song. How we broke top ai agent benchmarks: And what comes next. Blog post, April 2026. URL [https://rdi.berkeley.edu/blog/trustworthy-benchmarks-cont/.](https://rdi.berkeley.edu/blog/trustworthy-benchmarks-cont/) Accessed on 2026-04-16.

Edwin B. Wilson. Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22(158):209–212, 1927. doi: 10.1080/01621459.1927.10502953.

Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, Toh Jing Hua, Zhoujun Cheng, Dongchan Shin, Fangyu Lei, Yitao Liu, Yiheng Xu, Shuyan Zhou, Silvio Savarese, Caiming Xiong, Victor Zhong, and Tao Yu. Osworld: Benchmarking multimodal agents for open-ended tasks in real computer environments. In Advances in Neural Information Processing Systems, 2024.

Chiyuan Zhang, Oriol Vinyals, Remi Munos, and Samy Bengio. A study on overfitting in deep reinforcement learning, 2018. URL [https://arxiv.org/abs/1804.06893.](https://arxiv.org/abs/1804.06893)

Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. Judging llm-as-a-judge with mt-bench and chatbot arena, 2023.

Shuyan Zhou, Frank F. Xu, Hao Zhu, Xuhui Zhou, Robert Lo, Abishek Sridhar, Xianyi Cheng, Tianyue Ou, Yonatan Bisk, Daniel Fried, Uri Alon, and Graham Neubig. Webarena: A realistic web environment for building autonomous agents. In The Twelfth International Conference on Learning Representations, 2024. URL [https://openreview.net/forum?id=oKn9c6ytLx.](https://openreview.net/forum?id=oKn9c6ytLx)

## A Proof of Replay Equivalence

Proof of Remark 1. **Part** $\mathbf { 1 } \colon \mathbb { E } [ \mathrm { S R } ( \pi _ { R } ) ] = \mathrm { p a s s @ } k ( \pi )$ . Fix a task i. The k rollouts are independent Bernoulli trials with success probability $p _ { i }$ . The replay policy $\pi _ { R }$ succeeds on task i if and only if at least one rollout succeeded (i.e., a successful trajectory exists to replay). Because the benchmark is deterministic and initializes task i to the same state $s _ { i } ^ { 0 }$ every time, replaying a previously successful action sequence is guaranteed to succeed again. Therefore:

$$
P ( \pi _ { R } \; \mathsf { s u c c e e d s \; o n \; t a s k } \; i ) = 1 - ( 1 - p _ { i } ) ^ { k } .
$$

Averaging over all N tasks gives $\mathbb { E } [ \mathrm { S R } ( \pi _ { R } ) ] = \mathrm { p a s s @ } k ( \pi )$

**Part 2:** $\mathrm { S R } ( \pi ) \leq$ pass $\textcircled{o} k ( \pi )$ . It suffices to show $p _ { i } \leq 1 - ( 1 - p _ { i } ) ^ { k }$ for each task. Let $q = 1 - p _ { i } \in$ [0, 1]. We need $q ^ { k } \leq q .$ For $q \in [ 0 , 1 ]$ and $k \geq 1$ , this holds because $q ^ { k } = q \cdot q ^ { k - 1 } \leq q \cdot 1 = q ,$ with strict inequality when $q \in ( 0 , 1 )$ and $\left[ k \geq 2 \right.$ □

Proof of Corollary 2. For any $p _ { i } \; > \; 0 , \: ( 1 \: - \: p _ { i } ) ^ { k } \; \to \; 0 \mathrm {  ~ a s ~ } k \; \to \; \infty$ . Therefore $\mathbb { E } [ \mathrm { S R } ( \pi _ { R } ) ] \; = \;$ $\begin{array} { r } { \frac { 1 } { N } \sum _ { i = 1 } ^ { N } [ 1 - ( 1 - p _ { i } ) ^ { k } ] \rightarrow 1 } \end{array}$ □

## B Replay agent evaluation details

For each task in Table 1, we collect $k { = } 2 0$ rollouts from the source frontier model (Claude Opus 4.6 for OSWORLD and DIGIWORLD, and Gemini 3 Pro for MOBILEWORLD), storing the exact action sequence from the first successful trajectory, if one exists. During replay, the policy executes that sequence without observing the screen; tasks with no successful source trajectory count as failures. The source frontier-model row reports pass@1 for the same source model. In deterministic environments with fixed initial states, the replay policy’s expected success rate equals the source policy’s pass@20 by Remark 1, which exceeds pass@1 in expectation whenever at least one task has success probability strictly between zero and one. Observed replay rates are reported separately because nondeterministic execution and variation in initial configurations can break that equivalence.

## B.1 MobileWorld

Both the source-model and replay rows use the same subset of 96 of the 201 tasks in MOBILEWORLD. We exclude 105 tasks that our evaluation infrastructure cannot reliably support or that exhibit instrumentation failures. Specifically: (i) 40 tasks tagged agent-mcp require external MCP cloud APIs (Amap for maps/routing, Stockstar for financial data, arXiv/GitHub for information retrieval) for which we lack credentials; (ii) 41 Mastodon tasks and 16 Mattermost tasks rely on Docker-in-Docker backend services which were unstable on our virtual machines; and (iii) 8 mall shopping tasks fail deterministically across every run of every model with “No callback data found,” indicating a broken callback mechanism in the app. The retained tasks include Calendar, Mail, Messages, Maps, Chrome, Files/Docreader, Taodian, Camera/Gallery, Clock, Settings, and Contacts, including web-browsing tasks requiring live internet access. Scores apply to this supported subset; we do not infer full-benchmark performance from it.

## C Cost considerations

The combinatorial evaluation protocol we propose is substantially more expensive than evaluating on a static benchmark: over 8,000 configurations per scenario vs. 1. We argue that this cost is the price of meaningful evaluation. A cheap evaluation that does not measure what it claims to measure is not a bargain. Repeating rollouts on a single fixed configuration yields a tight confidence interval on that configuration’s success rate, but this is not the quantity of interest: what matters is the agent’s expected performance across the full space of realistic conditions. The combinatorial design measures this more meaningful quantity by sampling diverse configurations, at the cost of more total rollouts. In practice, random sampling of configurations (rather than exhaustive enumeration) keeps the cost tractable: 387 scenarios × R=20 rollouts = 7,740 rollouts per model, parallelizable across containers to a few hours of wall time.

At medium thinking effort, estimated model inference costs are USD 6,750 for Claude Opus 4.6, USD 5,410 for GPT-5.4, and USD 2,065 for Gemini 3 Pro without token caching; the corresponding cached estimates are USD 1,830, USD 1,115, and USD 560 (Table 3). These totals characterize the model inference component of evaluation. Token caching savings depend on the cacheable portion of requests and achieved cache hit rates.

Table 3: Estimated model inference cost in USD for a complete DIGIWORLD evaluation (7,740 trajectories per model, medium thinking effort). Totals are approximate; per-trajectory costs divide each total by 7,740. Statistical postprocessing is accounted for separately.

<table><tbody><tr><td></td><td colspan="2">Total (USD)</td><td colspan="2">Per trajectory (USD)</td></tr><tr><td>Model</td><td>Uncached</td><td>Cached</td><td>Uncached</td><td>Cached</td></tr><tr><td>Claude Opus 4.6</td><td>6,750</td><td>1,830</td><td>0.872</td><td>0.236</td></tr><tr><td>GPT-5.4</td><td>5,410</td><td>1,115</td><td>0.699</td><td>0.144</td></tr><tr><td>Gemini 3 Pro</td><td>2,065</td><td>560</td><td>0.267</td><td>0.072</td></tr></tbody></table>

**Budget selection.** Practitioners can reduce the number of trajectories per scenario and select a confidence level appropriate to their application. Lower trajectory budgets trade evaluation cost for statistical precision. Adjusting the confidence level changes the stated coverage target; it does not replace collecting representative configurations or respecting the hierarchy when computing intervals. Both the sampling budget and confidence level should be disclosed alongside results.

**Statistical pipeline accounting.** Statistical postprocessing reuses saved evaluation outcomes and requires no additional agent trajectories. Its runtime and compute cost should be reported separately from model inference, together with the hardware, number of CPU workers, number of bootstrap replicates (B=1,000 here), and analyses included. Compute cost can be obtained from measured wall time and the applicable hourly hardware rate.

## D Additional simulation results

## D.1 Full coverage tables

Table 4 reports the complete simulation results across all combinations of rollout counts and resampling strategies, including the heterogeneous within-app condition.

Table 4: Extended simulation results (S=10 scenarios/app, 3×3×3 configurations, 95% CI). Under heterogeneous within-app noise $( \sigma _ { \mathrm { s c e n } } = 0 . 0 8 ,   \sigma _ { \mathrm { c o n f i g } } = 0 . 0 3 )$ , rollout-only coverage collapses to 60%.

| Condition Resampling | Coverage | Width |
| --- | --- | --- |
| Scen + Config + Roll | 1.000 | 0.061 |
| Scen + Config | 1.000 | 0.046 |
| Homogeneous, R=3 |  |  |
| Scen + Roll | 1.000 | 0.024 |
| Roll only | 0.860 | 0.013 |
| Scen + Config + Roll | 1.000 | 0.065 |
| Heterogeneous, R=3 |  |  |
| Roll only | 0.600 | 0.013 |

## D.2 Sensitivity to number of bootstrap replicates

We test B ∈ {100, 300, 500, 1000, 2000} bootstrap replicates for the full hierarchical bootstrap with R = 3. Coverage remains at 100% for all values of $B \geq 1 0 0$ . CI width stabilizes at B = 300 (change $< 0 . 0 0 1$ for larger B), justifying our default choice of B = 300 for simulations and B = 1,000 for final evaluations.

## E Detailed DIGIWORLD statistics

Table 5: The DIGIWORLD application suite. 15 apps across 7 domains, each with ∼10 data profiles, ∼10 themes, and ∼10 UI states.

<table><tr><td>Domain</td><td>Applications</td><td>Task types</td><td>Scenarios</td></tr><tr><td>Communication</td><td>Email, Messaging</td><td>Send, search, organize</td><td>39</td></tr><tr><td>Financial</td><td>Payment, Banking</td><td>Transfer, check balance, manage accounts</td><td>64</td></tr><tr><td>Shopping</td><td>E-Commerce, QwikShop, Auction</td><td>Browse, purchase, bid, review</td><td>115</td></tr><tr><td>Entertainment</td><td>Music, Video</td><td>Play, search, manage playlists</td><td>42</td></tr><tr><td>On-Demand</td><td>Eats, Ryde</td><td>Order food, book rides</td><td>34</td></tr><tr><td>Travel</td><td>Flight Booking, Transit</td><td>Search flights, plan routes</td><td>49</td></tr><tr><td>Smart Living</td><td>Smart Home, Parking</td><td>Control devices, find parking</td><td>44 387</td></tr><tr><td colspan="4">Total (original + composed)</td></tr></table>

## F Sources of variability in DIGIWORLD

## G Scenario lifecycle details

A scenario in DIGIWORLD defines a parameterized task template (e.g., “Send \$&lt;amount&gt; to &lt;recipient&gt;”) together with its verification logic. Each scenario is instantiated into multiple instances by binding concrete values to the template parameters (e.g., “Send \$50 to Alice,” “Send \$200 to Bob”). Instance randomization (Table 7) controls whether a fixed default instance or a randomly selected instance is used at evaluation time. Each instance is compatible with a subset of the available data profiles, determined by automated feasibility checking (Section 5). A configuration is then the combination of an instance with a specific data profile, theme, and UI state drawn from whichever environmental axes are enabled. The scenario lifecycle proceeds in three phases:

Table 6: Per-app scenario counts and task type distribution in DIGIWORLD. Action tasks require the agent to modify application state; information retrieval (IR) tasks require the agent to extract and report information.

| Application | Action | IR | Total |
| --- | --- | --- | --- |
| Email | 12 | 7 | 19 |
| Messaging | 19 | 1 | 20 |
| Payment | 16 | 11 | 27 |
| Banking | 19 | 18 | 37 |
| E-Commerce | 18 | 40 | 58 |
| QwikShop | 22 | 2 | 24 |
| Auction | 27 | 6 | 33 |
| Music | 14 | 0 | 14 |
| Video | 12 | 16 | 28 |
| Eats | 9 | 5 | 14 |
| Ryde | 11 | 9 | 20 |
| Flight Booking | 7 | 10 | 17 |
| Transit | 13 | 19 | 32 |
| Smart Home | 21 | 6 | 27 |
| Parking | 17 | 0 | 17 |
| Total | 237 | 150 | 387 |

Table 7: The five sources of variability in DIGIWORLD. The four environmental axes are independently toggleable; rollout stochasticity is always present. When all environmental axes are disabled, the benchmark is deterministic and the only uncertainty comes from the agent’s sampling.

| Source | Type | What varies | Example |
| --- | --- | --- | --- |
| Instance params | Environmental | Task parameters (amounts, recipients, items) | "Send $50" vs. "Send $200" |
| Data profile | Environmental | Database content (accounts, messages, history) | 3 contacts vs. 50 contacts |
| Theme | Environmental | Visual styling (colors, fonts, layout density) | Light mode vs. dark mode |
| UI state | Environmental | Starting screen and navigation state | Home screen vs. settings page |
| Rollouts | Algorithmic | Agent's stochastic sampling (seed, temperature) | Same screen, different actions |

**1. Reset.** The framework selects a compatible profile, pushes the corresponding database and UI state files to the emulator via ADB, and injects instance-specific mockdata through a context extraction pipeline that resolves template placeholders against the profile’s database (Section 5).

**2. Execution.** The agent interacts with the application through the standard Android interface. DIGIWORLD is agent-agnostic: any system that can send touch/type events to an Android emulator and receive screenshots can be evaluated.

**3. Verification.** The framework captures the final application state and compares it to the initial state using parameterized SQL queries. For action tasks (e.g., sending an email), verification checks that the expected records were created or modified. For information retrieval tasks (e.g., “What is the account balance?”), the framework extracts the ground-truth answer from the database and compares it to the agent’s response using flexible matchers that handle numeric formats, date representations, durations, and Unicode normalization.

## H Variability decomposition: methodology and per-app details

For a given axis (e.g., theme), we construct matched pairs of configurations that differ only along that axis. Let $c _ { 1 } = ( i , d , t _ { 1 } , u )$ and $c _ { 2 } = ( i , d , t _ { 2 } , u )$ be two configurations with the same instance $i ,$ data profile d, and UI state u but different themes $t _ { 1 }$ and $t _ { 2 }$ . The performance difference $\Delta = \hat { p } _ { c _ { 1 } } - \hat { p } _ { c _ { 2 } }$ isolates the effect of the theme change. The same methodology applies symmetrically to all four environmental axes. We summarize the instability along each axis using the **Mean Absolute**

**Deviation (MAD)**:

$$
\operatorname { M A D } = \frac { 1 } { | \mathcal { P } | } \sum _ { ( c _ { 1 } , c _ { 2 } ) \in \mathcal { P } } | \Delta _ { c _ { 1 } , c _ { 2 } } | .\tag{2}
$$

which measures the average magnitude of performance shifts when a single axis changes, regardless of direction.

![](images/page_15_chart_3.jpg)

Figure 4: Exceedance curves for scenario-level performance shifts, per model and environmental axis. For each axis, we compute per-scenario success rates under each axis value (averaging across all other axes), take pairwise |∆|, and plot the fraction of pairs exceeding each threshold. Higher curves indicate greater sensitivity. The dashed red line marks $\lvert \Delta \lvert = \mathrel { 0 . 1 0 } .$

Table 8: Per-app MAD (Mean Absolute Deviation) for Claude across each variability axis.

| Application | Instance MAD | Data MAD | Theme MAD | UI State MAD |
| --- | --- | --- | --- | --- |
| Email | .200 | .190 | .138 | .170 |
| Messaging | .165 | .136 | .133 | .087 |
| Payment | .146 | .123 | .145 | .123 |
| Banking | .156 | .132 | .116 | .137 |
| E-Commerce | .233 | .222 | .224 | .211 |
| QwikShop | .112 | .073 | .051 | .061 |
| Auction | .083 | .133 | .144 | .129 |
| Music | .249 | .274 | .203 | .229 |
| Video | .346 | .300 | .308 | .244 |
| Eats | .109 | .104 | .090 | .065 |
| Ryde | .140 | .157 | .118 | .107 |
| Flight | .162 | .170 | .156 | .081 |
| Transit | .290 | .239 | .249 | .246 |
| Smart Home | .247 | .204 | .223 | .181 |
| Parking | .154 | .110 | .114 | .084 |
| Mean | .186 | .171 | .161 | .144 |

## I Per-app performance

## J Additional model results

We additionally evaluate two non-frontier model variants—Claude Sonnet 4.6 and Gemini 3 Flash— plus the open-weight Qwen3.5-397B-A17B (Appendix J.1) to provide a broader picture of performance across model tiers. Figure 6 shows suite-level scores and performance profiles for all six models.

## J.1 Open-weight baselines

We evaluate Qwen3.5-397B-A17B (FP8 weights, thinking enabled) served with vLLM on 8×A100 GPUs, using Qwen’s default sampling settings and 20 turns per episode. We collected three trajectories per scenario rather than 20, on 386 of the 387 scenarios. Table 9 reports suite-level scores computed with the same hierarchical bootstrap as Figure 2.

![](images/page_16_chart_0.jpg)

Figure 5: Per-app success rates for the three frontier models and Qwen3.5-397B-A17B, with 95% hierarchical bootstrap CIs. Apps are ordered by Claude’s performance. Qwen’s per-app CIs rest on three trajectories per scenario (Appendix J.1).

![](images/page_16_chart_2.jpg)

![](images/page_16_chart_3.jpg)

Figure 6: Suite-level scores and performance profiles for all six evaluated models. Solid lines in (b) denote the three frontier models from the main evaluation (Figure 2); dashed lines denote the additional non-frontier variants (Claude Sonnet 4.6 and Gemini 3 Flash) and the open-weight Qwen3.5-397B-A17B (Appendix J.1).

Three differences between the Qwen experiments and the main evaluation protocol limit direct comparison. First, the smaller trajectory budget: Qwen’s interval is nonetheless only slightly wider than the others’, because most of the uncertainty comes from the number of scenarios per app rather than from trajectories per scenario. Second, the harness’s text action parser was corrected to accept trailing optional arguments (a long\_press duration or a status reason), which the parser used for the other models rejected as unparsable. Third, with about one trajectory per configuration, Qwen’s per-configuration success rates are all 0 or 1, so we omit it from the sensitivity analysis (Figure 3). The Qwen score overlaps those of Claude Opus 4.6 and Claude Sonnet 4.6, and we do not claim a significant difference.

Table 9: Suite-level scores (10% trimmed mean over apps) with 95% hierarchical bootstrap CIs. Trajectories are the saved outcomes behind each score. The Qwen experiments use a different budget and harness version from the other models (see text).

| Model | Trajectories | Suite-level score [95% CI] |
| --- | --- | --- |
| Gemini 3 Pro | 7,740 | 0.525 [0.460-0.572] |
| Gemini 3 Flash | 7,740 | 0.503 [0.442-0.553] |
| Claude Opus 4.6 | 7,735 | 0.455 [0.390-0.505] |
| Qwen3.5-397B-A17B | 1,151 | 0.453 [0.380-0.511] |
| Claude Sonnet 4.6 | 7,721 | 0.437 [0.373-0.492] |
| GPT-5.4 | 7,494 | 0.106 [0.073-0.129] |

## K Integrity checking implementation details

This appendix provides the implementation details for the three integrity mechanisms described in Section 5.

## K.1 Context extraction and grounded data injection

Mockdata files use {{placeholder}} tokens that are resolved against the profile’s SQLite database at reset time. Placeholders fall into three categories:

• **Identity templates** extract values matching the profile’s user identity: {{current\_user\_email}}, {{current\_user\_id}}, {{current\_user\_name}}.

• **Relational templates** extract values from existing records to ensure referential consistency: {{first\_room\_id}} resolves to an actual room ID in the smart home database, {{context\_sender:work}} resolves to a contact classified as “work” in the email app.

• **Positioning templates** compute values relative to existing data: {{middle\_transaction\_time}} queries the transactions table, sorts by timestamp, and returns a time midway through the list. A positioning service implements strategies (Beginning, Middle, End) that place injected records at natural positions within the existing data distribution.

Each application defines its own template resolver that extends a base resolver with app-specific templates (e.g., {{safe\_amount}} in the payment app resolves to an amount guaranteed to be below the wallet balance). The resolver walks the mockdata structure recursively, resolving every placeholder before the data is merged into the profile’s database. The same mechanism resolves the scenario context, i.e., structured metadata (e.g., user PIN, account number) passed to the verification system for ground-truth comparison.

This design ensures that the same scenario instance produces different concrete tasks on different profiles: “find the most recent transaction” yields different amounts, dates, and descriptions depending on which profile’s transaction history is loaded.

## K.2 Constraint-based feasibility checking

The feasibility pipeline evaluates each profile–instance pair offline and produces a per-instance list of compatible profiles. Four constraint types cover the space of preconditions:

• EntityExists: the profile’s database must contain at least n rows in a table, optionally filtered by user or column value (e.g., “at least 1 account for the current user”).

• DataVolume: a stricter variant requiring at least n rows matching a compound filter (e.g., “at least 2 completed transactions”).

• Balance: a numeric field must meet a threshold that can depend on the instance parameters (e.g., “wallet balance ≥ the transfer amount &lt;amount&gt;”).

• MaxCount: the profile must have at most n rows in a table, for scenarios that add records to capacity-limited collections (e.g., “fewer than 3 saved addresses”).

Beyond explicit constraints, the framework **auto-derives** additional constraints from the mockdata templates. If mockdata references {{first\_room\_id}}, the system automatically adds an EntityExists constraint requiring at least one room in the database. This closes the gap between what the templates assume exists and what the constraints check exists.

## K.3 Triviality filtering

The framework executes the full verification logic against the initial state of each compatible profile, before the agent acts. Any profile where the task is already completed by coincidence (e.g., the “correct” database record happens to exist in the starting state) is excluded. This prevents inflated success rates from configurations where no agent action was needed.

## L Detailed PRISM evaluation of existing benchmarks

This appendix provides a detailed assessment of each benchmark evaluated in Table 2. We focus exclusively on environments where the agent operates from visual inputs (screenshots), excluding text-only DOM-based benchmarks. To ensure consistent and transparent ratings, we apply the following rubric for each PRISM criterion:

**Privileged (P):** ✓ = all tasks verified via programmatic state inspection; ∼ = mixed (some tasks use programmatic checks, others rely on LLM-as-judge); ✗ = no programmatic verification.

**Realistic (R):** ✓ = uses real-world or high-fidelity clone applications with production-grade complexity; ∼ = purpose-built applications that capture realistic interaction patterns and visual complexity but are not clones of real products; ✗ = toy or heavily simplified interfaces that lack real-world visual or functional complexity.

**Integrity (I):** ✓ = automated offline pipeline verifies every configuration is feasible, coherent, and non-trivial; ∼ = includes procedural initialization logic that sets up preconditions (e.g., clearing databases, injecting entities) but does not systematically verify feasibility, coherence, or non-triviality across all configurations; ✗ = no automated safeguards for configuration validity.

**Sandboxed (S):** ✓ = fully self-contained with deterministic reset; ∼ = mostly isolated but with partial external dependencies; ✗ = relies on live services or lacks deterministic reset.

**Multifactorial (M):** ✓ = systematically varies ≥2 independent environmental axes (e.g., data content and visual appearance); ∼ = single-axis parameterization (e.g., task parameters vary but UI and data context remain static); ✗ = completely static task set with no parameterization.

A critical, often overlooked dimension of Integrity is staleness: if an environment is live or its data is updated, tasks that reference specific entities, prices, or UI layouts may become impossible to complete. An integrity-checked benchmark must automatically verify that its tasks remain feasible and coherent against the current environment state.

## L.1 AndroidWorld

Developed by Google DeepMind, AndroidWorld is a comprehensive environment for evaluating agents on Android devices [Rawles et al., 2024].

• **Privileged (**✓**):** Task success is verified programmatically by inspecting the device’s internal system state via the Android Debug Bridge (ADB) and UI element validation.

• **Realistic (**✓**):** Uses 20 real-world, unmodified Android applications, including OS-level apps and open-source apps from F-Droid.

• **Integrity-checked (**∼**):** Tasks include dedicated initialization logic to set up preconditions (e.g., clearing databases, injecting required entities), providing procedural safeguards that reduce the chance of infeasible configurations. However, there is no automated offline pipeline that systematically verifies feasibility, coherence, and non-triviality across all randomly generated configurations before evaluation.

• **Sandboxed (**✓**):** Runs on a self-contained Pixel 6 emulator with a fixed Android 13 image, allowing deterministic resets of device state and time.

• **Multifactorial (**∼**):** Dynamically constructs parameterized tasks by randomly generating entity values (names, phone numbers, dates) within natural language instructions. However, this is single-axis parameterization (task instance); it does not systematically vary independent axes like UI themes or initial app data states.

## L.2 OSWorld

OSWorld tests multimodal agents on open-ended computer tasks across standard operating systems [Xie et al., 2024].

• **Privileged (**✓**):** Verification relies on custom execution-based evaluation scripts that programmatically check the internal system state (files, app state).

• **Realistic (**✓**):** Employs real, unmodified applications on standard operating systems (Ubuntu, Windows, macOS).

• **Integrity-checked (**∼**):** Each task includes an initial state setup configuration (e.g., pre-configured VM snapshots, file system state) that establishes preconditions, reducing the chance of infeasible starting states. However, there is no automated offline pipeline that systematically verifies feasibility, coherence, or non-triviality of the 369 task configurations.

• **Sandboxed (**✓**):** Utilizes virtualization and containerization (e.g., Docker) for deterministic resetting and reproducibility without relying on live internet access.

• **Multifactorial (**✗**):** Features a completely static test set of 369 fixed tasks. Each task has a fixed initial VM snapshot, a fixed goal, and a fixed evaluation script, with no parameterization or systematic variation.

## L.3 VisualWebArena

An extension of the text-based WebArena, VisualWebArena introduces visually grounded tasks [Koh et al., 2024].

• **Privileged (**✓**):** Executes JavaScript within the browser to inspect the DOM and internal application state for programmatic verification.

• **Realistic (**✓**):** The underlying web applications (Classifieds, Shopping, Reddit) are functional clones of real platforms that faithfully reproduce the structural, visual, and interaction complexity of their production counterparts, populated with real or realistic data.

• **Integrity-checked (**✗**):** Tasks are generated from curated templates without automated offline checks for feasibility, non-triviality, or staleness during generation.

• **Sandboxed (**✓**):** Fully sandboxed using Docker containers for each web application, enabling deterministic resets.

• **Multifactorial (**∼**):** Uses parameterized task templates to generate unique tasks, but variability is restricted to swapping parameters within the same static UI and data environment.

## L.4 WorkArena

WorkArena evaluates agents on enterprise software platforms [Drouin et al., 2024].

• **Privileged (**✓**):** Completion is verified programmatically using validation functions that check the internal state of the ServiceNow application.

• **Realistic (**✓**):** Uses the real, unmodified ServiceNow platform.

• **Integrity-checked (**✗**):** Lacks a comprehensive, automated integrity check for all task configurations, relying instead on manual curation and LLM generation without strict offline validation against the live platform state.

• **Sandboxed (**✗**):** The environment is remote-hosted and requires access to live ServiceNow instances, lacking deterministic reset or snapshotting capabilities.

• **Multifactorial (**∼**):** Features thousands of parameterized task instances, but variability is limited to single-axis parameterization (e.g., different questions or forms) rather than independent axes of UI or state variation.

## L.5 REAL-bench

REAL-bench tests agents on deterministic simulations of real-world websites [Garg et al., 2025].

• **Privileged (**∼**):** Uses a hybrid approach: action-based tasks are verified via programmatic state-diff mechanisms, but information-retrieval tasks rely entirely on an LLM-as-judge.

• **Realistic (**✓**):** Uses high-fidelity deterministic replicas of popular websites (e.g., Airbnb, Amazon, Gmail) that faithfully mirror the structural and functional complexity of the production sites.

• **Integrity-checked (**✗**):** Tasks are manually curated without automated verification for feasibility or coherence.

• **Sandboxed (**✓**):** A fully self-contained, controlled sandbox using deterministic simulations.

• **Multifactorial (**✗**):** Focuses on standardized simulations without systematic variation across factors like UI themes or initial data states; tasks are fixed single-instance scenarios.

## L.6 DigiData-Bench

DigiData-Bench evaluates general-purpose mobile control agents on complex real-world tasks [Sun et al., 2025].

• **Privileged (**✗**):** Task success is evaluated either by human operators or via an LLM-as-judge analyzing screenshots and UI trees. There is no programmatic verification of the internal system state.

• **Realistic (**✓**):** Uses real-world Android applications on actual Android devices.

• **Integrity-checked (**✗**):** Uses manual “state initialization instructions” for human operators to set up prerequisites, lacking an automated offline verification pipeline.

• **Sandboxed (**✗**):** Runs on live devices interacting with applications in the wild, requiring human operators to monitor and intervene to prevent unsafe actions.

• **Multifactorial (**✗**):** Consists of a fixed set of 309 goals without parameterized variation or independent axes of complexity.

## L.7 WebVoyager

WebVoyager evaluates end-to-end web agents on real-world websites [He et al., 2024].

• **Privileged (**✗**):** Relies entirely on GPT-4V as an LLM-judge to evaluate task success based on screenshots, with no programmatic state verification.

• **Realistic (**✓**):** Agents interact directly with live, real-world production websites (e.g., Apple, Booking.com, Google Flights).

• **Integrity-checked (**✗**):** Tasks are manually compiled without automated feasibility or coherence checks against the live, constantly drifting websites.

• **Sandboxed (**✗**):** Operates on the live internet, making the environment uncontrolled and susceptible to UI updates, A/B tests, and network latency.

• **Multifactorial (**✗**):** Features a static set of 643 tasks without systematic variation.

## L.8 MobileWorld

MobileWorld benchmarks autonomous mobile agents in agent-user interactive and MCP-augmented environments [Kong et al., 2025].

• **Privileged (**✓**):** Employs multiple deterministic verification methods, including textual answer verification, backend database queries (e.g., PostgreSQL for Mattermost), local storage inspection via ADB, and application callbacks, entirely avoiding LLM-as-judge for task success.

• **Realistic (**✓**):** Uses real Android applications, including a mix of stock apps and production-grade self-hosted open-source alternatives (Mattermost, Mastodon, Mall4Uni) that faithfully reproduce real-world functional complexity.

• **Integrity-checked (**∼**):** Uses snapshot-based state management to ensure reproducible starting conditions, providing deterministic preconditions for each task. However, there is no automated offline pipeline to verify the feasibility, coherence, or non-triviality of the 201 manually created tasks.

• **Sandboxed (**∼**):** Containerized using Docker-in-Docker with rooted Android Virtual Devices and self-hosted backends, with deterministic reset from snapshots. However, the 40 MCP-augmented tasks call external cloud APIs (e.g., maps, financial data, GitHub), so the full suite is not self-contained.

• **Multifactorial (**✗**):** Features a static set of 201 fixed tasks, each starting from a predetermined snapshot. It does not parameterize tasks or systematically vary independent axes like UI theme or initial data.

## L.9 OpenApps

OpenApps focuses on measuring UI-agent reliability by simulating environment variations [Ullrich et al., 2025].

• **Privileged (**✓**):** Reward and verification are based on programmatic checks of the full underlying application state.

• **Realistic (**∼**):** Uses purpose-built synthetic applications (calendar, messenger, maps) that capture realistic interaction patterns and visual complexity, but are not clones of real-world products and lack the full functional depth of production applications.

• **Integrity-checked (**✗**):** Tasks are generated based on templates without a separate, automated validation step for integrity checking.

• **Sandboxed (**✓**):** A self-contained Python-based environment running on a single CPU, allowing for scalable, deterministic resets.

• **Multifactorial (**✓**):** Explicitly designed to systematically vary appearance (e.g., dark theme, font size) and content independently to test agent generalization across thousands of app versions.

## L.10 MiniWoB++

MiniWoB++ is a collection of simple web interaction environments [Liu et al., 2018].

• **Privileged (**✓**):** Controlled via Selenium WebDriver, providing full access to the DOM and page state for programmatic verification.

• **Realistic (**✗**):** Uses synthetic toy interfaces and heavily simplified clones of web applications with surrogate backends.

• **Integrity-checked (**✗**):** Tasks are manually created or templated without systematic integrity checks for each instance.

• **Sandboxed (**✓**):** Runs locally via Selenium without requiring internet access, ensuring deterministic resets.

• **Multifactorial (**∼**):** Incorporates parameter randomization for task goals, but lacks systematic variation of visual appearance or data context as independent axes.

## L.11 Agents’ Last Exam

Agents’ Last Exam evaluates agents on long-horizon professional workflows in commercial desktop software, built with industry experts [Sun et al., 2026]. Agents act through screenshots, mouse and keyboard, shell commands, and file edits.

• **Privileged (**✓**):** Tasks are scored primarily by deterministic checks on output artifacts and world state (exact values, numeric tolerances, geometric distances); vision-LLM judge probes are used only for a minority of checks.

• **Realistic (**✓**):** Tasks run in professional commercial software such as SolidWorks, Rhino, Moldex3D, and DaVinci Resolve.

• **Integrity-checked (**∼**):** Engineers dry-run tasks and a final quality-control stage checks expert reference outputs and evaluation bounds, but this review is manual rather than an automated pipeline that verifies every configuration.

• **Sandboxed (**✓**):** Each task provisions a virtual machine or container into a deterministic starting state.

• **Multifactorial (**∼**):** A workflow has several instances that differ in input data and reference output, a single axis of variation; visual appearance and UI state are not varied.

## M Simulation calibration from evaluation data

Both simulation studies in Figure 1 are calibrated from DIGIWORLD evaluation data to ensure realistic conditions.

## M.1 Base-level estimator calibration (Figure 1a)

We extract per-configuration success rates from all three frontier model evaluations on DIGIWORLD (∼19,500 configurations total). The observed distribution is heavily bimodal: ∼68% of configurations have a 0% success rate and ∼32% have a 100% success rate, reflecting that most configurations are either very hard or very easy for current models at R=3 rollouts.

The observed rates are discretized (only $\textstyle 0 ,   { \frac { 1 } { 3 } } ,   { \frac { 2 } { 3 } } ,$ , 1 are possible at $R { = } 3 )$ , so we recover continuous true probabilities via a Jeffreys posterior: for each observed k successes in R rollouts, we draw $\begin{array} { r } { \tilde { p _ { \mathrm { t r u e } } \sim \mathrm { B e t a } ( k + \frac { 1 } { 2 } , R - k + \frac { 1 } { 2 } ) } } \end{array}$ . This standard noninformative posterior converts the degenerate point masses at 0 and 1 into realistic continuous distributions (e.g., a 0/3 observation yields $p _ { \mathrm { t r u e } } \sim$ Beta(0.5, 3.5) with mean 0.125). We then simulate R fresh rollouts from each $p _ { \mathrm { t r u e } }$ and compute Wald and Wilson CIs.

## M.2 Hierarchical bootstrap calibration (Figure 1b)

The simulation uses A=15 apps, S=8 scenarios per app, 3×3×3 configurations per scenario, and R=3 rollouts. Three parameters are calibrated from evaluation data:

• **App-level success probabilities.** We use the observed per-app success rates from a representative mid-range model (ranging from 0.16 to 0.62, mean 0.41), rather than the synthetic linspace(0.05, 0.95) used in prior work.

• **Scenario noise** $( \sigma _ { \mathbf { s c e n } } )$ **.** We compute the standard deviation of per-scenario success rates within each app, averaged across apps and models. The raw observed value (∼0.39) is only slightly inflated by rollout sampling noise (the per-scenario rate averages over ∼57 binary outcomes), yielding a corrected $\sigma _ { \mathrm { s c e n } }$ ≈ 0.25. This large value reflects the genuine difficulty spread within apps: some scenarios (e.g., “send an email”) are much easier than others $( \mathbf { e . g . }$ , “find and forward a specific thread”).

• **Configuration noise** $( \sigma _ { \mathbf { c o n f i g } } ) .$ **.** The observed per-configuration standard deviation within scenarios (∼0.19) is almost entirely explained by rollout sampling noise at R=3 (expected $\sqrt { p ( 1   -   p ) / R }$ ≈ 0.28), leaving a corrected $\sigma _ { \mathrm { c o n f i g } } \approx 0 . 0 5$ This small value indicates that, at $R { = } \dot { 3 } ,$ the dominant source of between-configuration variation is rollout stochasticity rather than true environmental effects, a finding consistent with the relatively modest MADs observed in Section 6.2. Larger R would resolve finer true environmental effects.

We run 200 independent experiments with B=500 bootstrap replicates for each of five methods (Wald CI, and four cumulative bootstrap variants).

**Note on robust aggregation.** For benchmarks with a larger number of applications or where some applications may produce anomalous scores $( \mathbf { e . g . }$ , due to degenerate tasks or extreme difficulty mismatches), replacing the plain mean with a trimmed mean $\mathbf { T M } _ { \alpha }$ can improve robustness. In DIGIWORLD’s current setting (A=15 curated apps on a common 0–1 scale), the plain mean and 10% trimmed mean produce nearly identical results, so we use the simpler estimator. The hierarchical bootstrap framework supports any suite-level statistic, including trimmed means, medians, or interquartile means, as a drop-in replacement.

## N Application gallery

DIGIWORLD comprises 15 purpose-built Android applications spanning five domains: communication (Email, Messaging), finance (Payment, Banking), shopping (E-Commerce, QwikShop, Auction), entertainment (Music, Video), on-demand services (Eats, Ryde), travel (Flight Booking, Transit), and smart living (Smart Home, Parking). Each application is a fully functional React Native app with local SQLite storage, custom theming support, and deep-link–driven state management. Figure 7 shows the default home screen of each application.

![](images/page_23_image_2.jpg)

Figure 7: The 15 DIGIWORLD applications shown in their default configuration. Each app is a self-contained, sandboxed Android application with realistic UI and data.

## O Visual impact of variability axes

Figure 8 illustrates how each of the four environmental variability axes (Table 7) affects the visual appearance of four representative applications. For each app, we show the default configuration alongside variants produced by changing a single axis:

• **Instance**: different task parameters are bound to the scenario template, injecting different concrete data into the app (e.g., different email subjects and senders, different wallet balances, different restaurant and category names).

• **Data Profile**: loads an entirely different database profile, changing all visible content (e.g., different users, transaction histories, menu items).

• **Theme**: switches the visual styling to a dark palette, changing background colors, text contrast, and accent tones.

• **UI State**: starts the app on a different screen (e.g., Contacts, Transactions, Orders, Cards), altering the navigation context.

These visual differences are representative of the environmental variation that agents must handle robustly. All four axes are independently composable: a single evaluation configuration combines one instance, one data profile, one theme, and one UI state, yielding over 3.2 million verified unique configurations across the benchmark.

![](images/page_24_image_0.jpg)

Figure 8: Visual impact of each environmental variability axis on four representative applications. Each column corresponds to one of the four environmental axes in Table 7; the leftmost column shows the default configuration for reference. Rows correspond to Email, Payment, Eats, and Banking.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and introduction (Section 1) clearly state three contributions: (1) diagnosing pitfalls of current CUA benchmarks, (2) the PRISM design principles and DIGI-WORLD benchmark, and (3) a hierarchical aggregation framework. Each is substantiated by the corresponding sections (Sections 2, 3, 5, 4, 6). Limitations are discussed in Section 8.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes]

Justification: Section 8 explicitly discusses limitations, including that PRISM addresses environment/benchmark design but not lower-level concerns such as harness design or verifier engineering, and that DIGIWORLD currently targets only mobile (Android) applications.

Guidelines:

• The answer [N/A] means that the paper has no limitation while the answer [No] means that the paper has limitations, but those are not discussed in the paper.

• The authors are encouraged to create a separate “Limitations” section in their paper.

• The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

• The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

• The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

• The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

• If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

• While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes]

Justification: Remark 1 and Corollary 2 are stated with explicit assumptions (deterministic benchmark, fixed initial states, stochastic source agent). Complete proofs are provided in Appendix A. The Wilson score interval (Eq. 1) is a standard result cited from Wilson [1927], Brown et al. [2001].

Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

## Answer: [Yes]

Justification: The evaluation protocol is fully described in Section 6.2 (models used, rollout counts, bootstrap replicates, API access dates). Simulation calibration details are in Appendix M. The hierarchical bootstrap methodology is specified in Section 4.3. The benchmark design, scenario lifecycle, and integrity checking are detailed in Section 5 and Appendices G–K.

## Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• If the paper includes experiments, a [No] answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

• If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

• Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

• While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: The code, data, and evaluation framework are publicly available at [https://github.com/facebookresearch/digiworld](https://github.com/facebookresearch/digiworld) and [https://github.com/facebookresearch/reliable-cua.](https://github.com/facebookresearch/reliable-cua)

Guidelines:

• The answer [N/A] means that paper does not include experiments requiring code.

• Please see the NeurIPS code and data submission guidelines ([https://neurips.cc/public/guides/CodeSubmissionPolicy](https://neurips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• While we encourage the release of code and data, we understand that this might not be possible, so [No] is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

• The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines ([https://neurips.cc/public/guides/CodeSubmissionPolicy](https://neurips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

• The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

• At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

• Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

Answer: [Yes]

Justification: Section 6.2 specifies all evaluation details: models evaluated (Claude Opus 4.6, GPT-5.4, Gemini 3 Pro), API access dates (April 2026), number of rollouts (R=20), bootstrap replicates (B=1,000), and configuration sampling strategy. No training is performed. Simulation parameters are calibrated from evaluation data and detailed in Appendix M.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: Rigorous statistical methodology is a core contribution of this paper. All experimental results are reported with 95% confidence intervals computed via hierarchical bootstrap (Section 4.3). The method is validated through simulation (Section 6.1, Figure 1). The sources of variability captured by the CIs are explicitly described (Section 4.1). Wilson score intervals are used at the configuration level (Section 4.2).

## Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The authors should answer [Yes] if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.

• The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).

• The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)

• The assumptions made should be given (e.g., Normally distributed errors).

• It should be clear whether the error bar is the standard deviation or the standard error of the mean.

• It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified.

• For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g., negative error rates).

• If error bars are reported in tables or plots, the authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [No]

Justification: The paper does not report detailed compute resources (hardware types, wallclock times). Appendix C discusses cost considerations and notes that evaluations are parallelizable across containers to a few hours of wall time, but does not provide specific hardware specifications. Experiments use commercial model APIs rather than local compute.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The research conforms with the NeurIPS Code of Ethics. The work evaluates existing commercial AI models via their public APIs and introduces a benchmark with synthetic data; no human subjects, deception, or harmful applications are involved.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: Section 8 discusses broader impact. The paper aims to redirect effort from potentially illusory leaderboard improvements toward genuine understanding of agent capabilities, and provides tools for understanding why agents fail. The work is primarily methodological (improving evaluation rigor) and does not introduce capabilities that pose direct negative societal risks.

Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: The paper introduces a benchmark of synthetic mobile applications and an evaluation methodology. These do not pose risks for misuse: the benchmark contains no real user data, no pre-trained models, and no scraped datasets.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: All existing benchmarks used for comparison (OSWorld, MobileWorld, AndroidWorld, etc.) are properly cited with their original papers. The statistical methods used (Wilson score intervals, hierarchical bootstrap, rliable) are cited with their original references. Commercial model APIs are identified by name and version.

Guidelines:

• The answer [N/A] means that the paper does not use existing assets.

• The authors should cite the original paper that produced the code package or dataset.

• The authors should state which version of the asset is used and, if possible, include a URL.

• The name of the license (e.g., CC-BY 4.0) should be included for each asset.

• For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.

• If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, paperswithcode.com/datasets has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.

• For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.

• If this information is not available online, the authors are encouraged to reach out to the asset’s creators.

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [Yes]

Justification: DIGIWORLD is a new benchmark introduced in this paper. It is thoroughly documented: the application suite (Section 5, Table 5), scenario lifecycle (Appendix G), integrity checking pipelines (Appendix K), variability axes (Appendix F), and per-app statistics (Appendix E). The code, data, and evaluation framework are publicly available at [https://github.com/facebookresearch/digiworld](https://github.com/facebookresearch/digiworld) and [https://github.com/facebookresearch/reliable-cua.](https://github.com/facebookresearch/reliable-cua)

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing or research with human subjects. All benchmark data is synthetically generated and all evaluations use automated AI agents.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

## Answer: [N/A]

Justification: The paper does not involve human subjects research. All experiments use automated AI agents interacting with synthetic applications.

## Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [Yes]

Justification: LLMs are the primary subjects of evaluation in this paper. Section 6.2 identifies the three frontier models evaluated (Claude Opus 4.6, GPT-5.4, Gemini 3 Pro) and states they were accessed via their APIs in April 2026. Each model receives a task description, current screenshot, and available actions.

## Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.