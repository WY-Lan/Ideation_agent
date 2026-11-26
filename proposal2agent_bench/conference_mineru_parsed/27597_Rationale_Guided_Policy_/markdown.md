# Rationale-Guided Policy Optimization: Learning to Reason with Adaptive Rationale Scaffolding

**Hoang Phan** New York University hvp2011@nyu.edu

**Minh Pham** New York University mnpham@nyu.edu

**Chau Pham** University at Buffalo haichaup@buffalo.edu

**Chinmay Hegde** New York University chinmay.h@nyu.edu

**Trung Le** Monash University trunglm@monash.edu

**Qi Lei** New York University ql518@nyu.edu

## Abstract

On-policy reinforcement learning has become a central paradigm for improving the reasoning abilities of large language models. However, its effectiveness is often limited by reward sparsity: when a model fails to discover correct trajectories for difficult problems, the optimization process receives little useful signal and may stagnate. Existing approaches mitigate this issue by incorporating off-policy demonstrations, expert traces, or model-generated solutions, but they typically require the auxiliary data to match the format of the reinforcement-learning task, often relying on rejection sampling from stronger models to obtain suitable training trajectories. We introduce **Rationale-Guided Policy Optimization (RGPO)**, a framework that adaptively leverages ground-truth rationale information according to the model’s current capability while preserving its freedom to explore. Rather than treating reference solutions as fixed imitation targets, RGPO uses them as temporary scaffolds: rationales help the model generate improved responses, after which only higher-reward, model-generated solutions are transferred back to the original unguided setting. This design allows training to exploit available groundtruth information without requiring off-policy data to follow the same format as the RL task. Across both language-only and vision-language reasoning settings, RGPO consistently improves performance over RLVR baselines, and ablation studies show that adaptive rationale guidance is a key contributor to these gains. These results suggest that RGPO offers a practical and general approach for reducing reward sparsity, stabilizing reinforcement learning, and improving reasoning performance in both text-only and multimodal models. Our implementation is available at [https://github.com/VietHoang1512/rgpo.](https://github.com/VietHoang1512/rgpo)

## 1 Introduction

Recent advances in large language model reasoning have shown that reinforcement learning, particularly reinforcement learning with verifiable rewards (RLVR), can elicit long-horizon reasoning behaviors from pretrained models. Current frontier models, including GPT-6 Astra [1], Gemini 4 Argon [2], Claude Opus 5.5 [3], DeepSeek-V4.1-Flash [4], and Kimi K3 [5], have continued to advance performance in mathematical reasoning, coding, tool use, and long-horizon agentic tasks. Reinforcement learning has become an important component of post-training for frontier reasoning systems, enabling models to improve beyond supervised demonstrations through task-level feedback [6, 7, 1, 4]. Despite its effectiveness, on-policy reinforcement learning remains fundamentally constrained by the current capability of the policy model. When the model is trained on problems beyond its evolving reasoning ability, all sampled rollouts for a prompt may be incorrect. In such cases, rewards become sparse or uniform, and the resulting learning signal provides little information about how to reach a correct solution. This capacity–difficulty mismatch is especially severe for weak or small models, where standard on-policy RL may spend substantial computation sampling failed trajectories without obtaining positive examples for improvement [8, 9, 10]. Consequently, the training process can stagnate precisely on the hard examples that are most important for improving reasoning. A natural direction for mitigating reward sparsity is to incorporate external guidance, such as reference solutions or expert traces [8, 11]. Prior work has explored several forms of such guidance. However, directly using external rationales also introduces important challenges. Maximizing the likelihood of those reference solutions may force the model to imitate trajectories that are far from its own policy distribution, causing distribution mismatch, memorization, and limited generalization [12]. Off-policy expert traces can provide successful solutions, but they may not reflect the reasoning style or token-level decisions that the current model can naturally reproduce.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

![](images/page_1_image_0.jpg)

Figure 1: Overview of the proposed method: Inspired by how humans approach a problem, the model first tries to solve each problem without access to hints. When it succeeds, the correct response is directly reinforced. When it fails, progressively stronger rationales are introduced as temporary scaffolds to guide the model toward a correct solution.

Human learning research suggests that effective reasoning instruction requires a careful balance between independent problem solving and guided assistance. Since initial struggle can prepare learners to better recognize, organize, and internalize later guidance [13, 14], they can benefit from attempting a problem before receiving explicit instruction. At the same time, intelligent tutoring research identifies an “assistance dilemma”: too little help may leave learners stuck, whereas too much help may reduce effort, encourage shallow processing, and weaken transfer [15]. Motivated by this perspective, we propose **Rationale-Guided Policy Optimization (RGPO)**, a simple yet effective framework that builds on the standard RLVR training loop for improving reasoning by using reference rationales as temporary scaffolds for exploration rather than as direct imitation targets. For each prompt, the model first generates ordinary on-policy rollouts and receives rewards from the verifier. Then, for examples where guidance may be useful, RGPO constructs a second-round refinement prompt that includes the original problem together with a rationale, solution hint, or feedback derived from the training example. The model is asked to generate a new standalone solution to the original problem. If this yields a better response than the original rollout, RGPO applies a supervised update to maximize the likelihood of the refined response conditioned only on the original prompt, rather than on the hint-augmented prompt.

To further balance guidance and exploration, we introduce an adaptive hinting mechanism. Rather than always revealing the full reference solution, the scheduler adjusts the amount of guidance according to the model’s current success on each problem (see Figure 1). If the model repeatedly fails to solve a problem, RGPO reveals more of the rationale to help it reach a successful trajectory. If the model can already solve the problem, the scheduler reduces or removes the hint, encouraging independent reasoning and avoiding unnecessary simplification. This adaptive mechanism allows RGPO to concentrate guidance on difficult examples while preserving on-policy exploration for problems within the model’s current capability. Overall, our contributions are summarized as follows:

• We propose **RGPO**, a rationale-guided optimization framework that augments RLVR with hint-assisted refinement. In particular, we show how reference rationales can be used as temporary reasoning scaffolds rather than direct imitation targets, reducing reward sparsity without requiring the rationale to match the final-answer format used in RL rollouts.

• We introduce an adaptive hint mechanism that dynamically increases or decreases the amount of revealed solution guidance according to the model’s current ability.

• We conduct experiments on both language models and vision-language models, where RGPO consistently shows superior training sample efficiency over standard RLVR and outperforms other hybrid baselines that combine both on-policy and off-policy training.

## 2 Related Work

**RL with verifiable rewards.** PPO optimizes a clipped policy-gradient objective and is widely used for language-model post-training [6]. GRPO replaces value estimation with group-relative reward normalization, reducing training complexity for mathematical reasoning [7]. DeepSeek-R1 further demonstrated that large-scale RLVR can elicit sophisticated reasoning behaviors without relying entirely on supervised reasoning traces [16]. RGPO is compatible with either PPO or GRPO: it leaves the first-round RL update intact and adds a second-round reward-gated distillation term.

**Off-policy guidance and mixed SFT–RL training.** A major limitation of pure on-policy RL is that the policy can only learn from trajectories it already samples. LUFFY addresses this by incorporating off-policy reasoning traces while using policy shaping to avoid rigid imitation [8]. CHORD reframes SFT as a dynamically weighted auxiliary objective within RL [17]. Minimalist rejection-sampling and reinforce-style methods also show that filtering positive trajectories can be a strong baseline [18]. RGPO differs in that its auxiliary examples are generated online by the current policy under rationale-guided refinement, then trained under the original prompt distribution. GHPO adjusts the amount of guidance according to the model’s ability to solve the problem [9]. QuestA augments hard questions with partial solutions [19]. BREAD inserts expert prefixes and branches rollouts from them [10]. HINT supplies heuristic hints and argues that external guidance should preserve training affinity [11].

**Failure-conditioned guidance.** The design of RGPO is primarily motivated by cognitive studies on when and how guidance should be provided. Effective reasoning instruction depends on both the timing and form of guidance, as learners often benefit from attempting problems before receiving instruction, because initial struggle can help them notice relevant structures, activate prior knowledge, and better internalize subsequent explanations [13, 14]. Besides, active recall and testing improve long-term retention more effectively than passive study, motivating an initial phase of independent answer generation [20]. The “assistance dilemma” [15] states that too little help may leave learners stuck, while too much help may reduce effort, encourage shallow processing, and weaken transfer. Studies of help seeking also show that learners may engage in hint abuse, using assistance to obtain answers rather than to understand the underlying reasoning process [21]. Complementary work on worked examples demonstrates that examples can support schema acquisition, but their benefits depend on active engagement, such as self-explanation, rather than copying solution steps [22, 23]. Finally, fading worked-out steps helps learners transition from guided examples to independent problem solving, suggesting that explanations and hints are most useful as temporary scaffolds rather than permanent supports [24].

## 3 Background

## 3.1 Supervised Fine-Tuning

Supervised fine-tuning (SFT) is one of the most widely used post-training procedures for adapting a pretrained language model to a target task, domain, or response format. Given a dataset of prompt– response pairs $\widetilde { \mathcal { D } _ { \mathrm { s f t } } } \; = \; \{ ( x _ { i } , y _ { i } ) \} _ { i = 1 } ^ { \widetilde { N } }$ , SFT optimizes the model by maximizing the conditional likelihood of the reference response:

$$
\mathcal { L } _ { \operatorname { s f t } } ( \theta ) = - \mathbb { E } _ { ( x , y ) \sim \mathcal { D } _ { \operatorname { s f t } } } \left[ \sum _ { t = 1 } ^ { | y | } \operatorname { l o g } \pi _ { \theta } ( y _ { t } \mid x , y _ { < t } ) \right] .\tag{1}
$$

In instruction-following pipelines, SFT is commonly used to initialize the policy before preferencebased or reward-based optimization. For example, Ouyang et al. [25] first fine-tuned a language model on human-written demonstrations and then further optimized it using reinforcement learning from human feedback.

In reasoning tasks, SFT can teach the model answer formatting, step-by-step reasoning style, and task-specific conventions. However, human-written or oracle solutions may be concise or stylistically different from model-generated reasoning (i.e. outside the model’s current reasoning distribution). As a result, simply maximizing the likelihood of such demonstrations can lead to superficial imitation or memorization [12], rather than improving the model’s ability to independently discover correct reasoning trajectories. This limitation can be particularly pronounced for smaller models when expert traces impose a reasoning or output format that is difficult for the current policy to reproduce. Appendix D.5 shows that the 2B model struggles to optimize under the Mulberry-style [26] template.

## 3.2 Policy Optimization for Language Model Reasoning

Reinforcement learning (RL) provides an alternative post-training paradigm in which the model is optimized according to a reward signal rather than fixed demonstrations. For reasoning tasks, the reward can often be automatically verified, for example by checking whether the final answer matches the ground truth. Given a prompt x, the policy π<sub>θ</sub> samples a response y, and a reward function $R ( x , y )$ assigns a scalar score. The goal is to maximize expected reward:

$$
J ( \theta ) = \mathbb { E } _ { x \sim \mathcal { D } , \; y \sim \pi _ { \theta } ( \cdot | x ) } \left[ R ( x , y ) \right] .\tag{2}
$$

**Group Relative Policy Optimization (GRPO)** [7] estimates the baseline using a group of responses sampled for the same prompt. For each prompt x, the old policy samples a group of G responses:

$$
\{ y _ { 1 } , \ldots , y _ { G } \} \sim \pi _ { \theta _ { \operatorname { o l d } } } ( \cdot \mid x ) .\tag{3}
$$

Each response receives a reward $r _ { i } = R ( x , y _ { i } )$ . The group-relative advantage is then computed by normalizing rewards within the group:

$$
\hat { A } _ { i } = \frac { r _ { i } - \operatorname { m e a n } ( \{ r _ { j } \} _ { j = 1 } ^ { G } ) } { \operatorname { s t d } ( \{ r _ { j } \} _ { j = 1 } ^ { G } ) } .\tag{4}
$$

Using this relative advantage, GRPO optimizes a PPO-style clipped objective:

$$
- \mathbb { E } \left[ \frac { 1 } { G } \sum _ { i = 1 } ^ { G } \frac { 1 } { | y _ { i } | } \sum _ { t = 1 } ^ { | y _ { i } | } \operatorname* { m i n } \left( \rho _ { i , t } ( \theta ) \hat { A } _ { i } , \operatorname { c l i p } ( \rho _ { i , t } ( \theta ) , 1 - \epsilon , 1 + \epsilon ) \hat { A } _ { i } \right) \right] + \beta D _ { \operatorname { K L } } \left( \pi _ { \theta } \left\| \right. \pi _ { \operatorname { r e f } } \right) ,\tag{5}
$$

where we have defined

$$
\rho _ { i , t } ( \theta ) = \frac { \pi _ { \theta } ( y _ { i , t } \mid x , y _ { i , < t } ) } { \pi _ { \theta _ { \operatorname { o l d } } } ( y _ { i , t } \mid x , y _ { i , < t } ) } .\tag{6}
$$

**REINFORCE++** emphasizes global advantage normalization rather than prompt-local normalization [27]. If B denotes a global batch of sampled responses, the normalized advantage can be written as

$$
\hat { A } ( x , y ) = \frac { R ( x , y ) - \mu _ { \mathcal { B } } } { \sigma _ { \mathcal { B } } } ,\tag{7}
$$

where $\mu _ { B }$ and $\sigma _ { B }$ are the mean and standard deviation of rewards or advantages over the global batch. This design aims to produce more stable advantage estimates than small prompt-level groups. The resulting objective can be viewed as a critic-free policy-gradient objective:

$$
- \mathbb { E } _ { ( x , y ) \sim \mathcal { B } } \left[ \sum _ { t = 1 } ^ { | y | } \hat { A } ( x , y ) \operatorname { l o g } \pi _ { \theta } ( y _ { t } \mid x , y _ { < t } ) \right] + \beta D _ { \operatorname { K L } } \left( \pi _ { \theta } \left\| \right. \pi _ { \operatorname { r e f } } \right) .\tag{8}
$$

We follow recent reasoning-focused RL pipelines that reduce or remove $\mathrm { K L } \left( \beta = 0 \right)$ both to encourage exploration [28, 29] and for simplicity.

## 4 Methodology: Rationale-Guided Policy Optimization

## 4.1 Problem setup

Let $\mathcal { D } = \{ ( x _ { i } , s _ { i } , a _ { i } ) \} _ { i = 1 } ^ { M }$ denote the training set, where $x _ { i }$ is the original prompt, $s _ { i }$ is a reference rationale, and $a _ { i }$ is the ground-truth answer. We assume access to a verifiable reward function $r ( x , y , a ) \in \mathbb { R }$ , which assigns reward to a model response $y$ for prompt x given answer a.

We train the model for $N   +   1$ epochs with the first epoch fully unguided to estimate the model’s initial capability on each training example. The following N epochs adaptively reveal or hide increments of size $1 / N$ of the reference solution according to whether the current model can already solve the example. For each example, we partition the reference solution into N ordered segments,

$$
s _ { i } = [ s _ { i , 1 } ; s _ { i , 2 } ; \ldots ; s _ { i , N } ] ,
$$

where each segment contains approximately $1 / N$ of the solution. The partition may be defined by token count, sentence boundaries, reasoning steps, or another deterministic segmentation rule. We employ raw character counts for simplicity in our experiments. Let $g _ { i } ^ { ( t ) } \in \{ 0 , 1 , \ldots , N \}$ denote the number of revealed segments for example i at epoch t. The corresponding hint is the prefix

$$
h _ { i } ^ { ( t ) } = [ s _ { i , 1 } ; \ldots ; s _ { i , g _ { i } ^ { ( t ) } } ] ,
$$

with $h _ { i } ^ { ( t ) } = \emptyset$ when $g _ { i } ^ { ( t ) } = 0$ . We initialize $g _ { i } ^ { ( 0 ) } = 0$ for all examples, so the first epoch uses no hint. After each epoch, the hint level is updated adaptively: if the model produces no correct rollout for an example, then the next epoch reveals one additional segment; if the model produces at least one correct rollout, then the next epoch removes one segment. Formally, if $C _ { i } ^ { ( t ) }$ indicates whether any rollout for example i is correct at epoch $t ,$ then

$$
g _ { i } ^ { ( t + 1 ) } =  \begin{cases} { \operatorname* { m i n } ( g _ { i } ^ { ( t ) } + 1 , N ) , } & { \operatorname { i f } \: C _ { i } ^ { ( t ) } = 0 , } \\ { \operatorname* { m a x } ( g _ { i } ^ { ( t ) } - 1 , 0 ) , } & { \operatorname { i f } \: C _ { i } ^ { ( t ) } = 1 . } \\ \end{cases}
$$

This update rule creates a curriculum that automatically moves each example toward the smallest amount of hinting needed to keep the problem learnable. Hard examples gradually receive more of the reference solution until the model can discover a correct trajectory, while easier examples are annealed back toward the original no-hint setting. In this way, RGPO avoids a fixed hint schedule that may over-assist easy problems or under-assist hard ones.

## 4.2 Adaptive rationale-guided rollout

The first epoch is a standard on-policy RL epoch without any solution hint. For each prompt $x _ { i }$ , we sample K rollouts from the current policy,

$$
y _ { i , 1 } ^ { ( 0 ) } , \ldots , y _ { i , K } ^ { ( 0 ) } \sim \pi _ { \theta } ( \cdot \mid x _ { i } ) ,
$$

and compute their rewards $r _ { i , k } ^ { ( 0 ) } = r ( x _ { i } , y _ { i , k } ^ { ( 0 ) } , a _ { i } )$ . We estimate the initial solvability of each example under the current policy. We define

$$
C _ { i } ^ { ( 0 ) } = \mathbb { I } [ \operatorname* { m a x } _ { k } r _ { i , k } ^ { ( 0 ) } \geq \tau _ { \mathrm { c o r r e c t } } ]
$$

If $C _ { i } ^ { ( 0 ) } = 0$ , then none of the sampled unguided responses solved the problem, and RGPO reveals the first $1 / N$ of the reference solution for this example in the next epoch. If $C _ { i } ^ { ( 0 ) } = 1$ , then the example remains unguided in the next epoch because the model has already demonstrated that the problem is learnable without assistance.

For epoch $t \in \{ 1 , \ldots , N \}$ , each example is assigned a hint prefix $h _ { i } ^ { ( t ) }$ according to the previous epoch’s correctness. We then perform two rollout passes. The first pass is the ordinary unguided rollout from the original prompt,

$$
y _ { i , k } ^ { ( t ) } \sim \pi _ { \theta } ( \cdot \mid x _ { i } ) ,
$$

which is used for the main on-policy RL objective. The second pass is a guided revision rollout, used only when a nonempty hint is available or when feedback from the first pass is included. The guided prompt is constructed as

$$
\tilde { x } _ { i } ^ { ( t ) } = \operatorname { R e p r o m p t } ( x _ { i } , h _ { i } ^ { ( t ) } , f _ { i } ^ { ( t ) } ) ,
$$

where $f _ { i } ^ { ( t ) }$ includes verifier feedback and answer-level correctness, ... Note that $\tilde { x } _ { i } ^ { ( t ) }$ is used only to generate candidate improved trajectories. The guided rollout is sampled as

$$
\tilde { y } _ { i , k } ^ { ( t ) } \sim \pi _ { \theta } ( \cdot \mid \tilde { x } _ { i } ^ { ( t ) } ) ,
$$

and evaluated using the same reward function,

$$
\tilde { r } _ { i , k } ^ { ( t ) } = r ( x _ { i } , \tilde { y } _ { i , k } ^ { ( t ) } , a _ { i } ) .
$$

We compare the guided candidate to the unguided rollout distribution from the same epoch. A guided response is accepted into an auxiliary buffer only if it improves over the unguided attempts:

$$
\tilde { y } _ { i , k } ^ { ( t ) } \in \mathcal { B } _ { \mathrm { R G P O } } \quad \Longleftrightarrow \quad \tilde { r } _ { i , k } ^ { ( t ) } > \operatorname* { m a x } _ { j } r _ { i , j } ^ { ( t ) } + \delta ,
$$

where $\delta \geq 0$ is a margin. In the simplest exact-reward setting, $\delta = 0 ,$ so a guided response is accepted whenever it achieves a higher verifier reward than all unguided rollouts for the same example. This reward gate is crucial because the reference solution prefix may not always help the model reason correctly. Instead of assuming that every hint-conditioned response is useful, RGPO treats the guided pass as a proposal distribution and keeps only proposals that improve measured task reward.

## 4.3 Policy optimization objective

RGPO combines a main on-policy RL objective with an auxiliary reward-gated supervised objective. The RL objective is computed on the unguided rollouts sampled from $\pi _ { \theta } ( \cdot \mid x _ { i } )$ , so the policy is directly optimized for the deployment condition. The auxiliary supervised objective is computed on accepted guided responses, but conditioned on the original prompt:

$$
\mathcal { L } _ { \operatorname { S F T } } ( \theta ) = - \mathbb { E } _ { ( x _ { i } , \tilde { y } ) \in \mathcal { B } _ { \operatorname { R G P O } } } \left[ \operatorname { l o g } \pi _ { \theta } ( \tilde { y } \mid x _ { i } ) \right] .
$$

This objective intentionally maximizes $p _ { \theta } ( \tilde { y } \mid x _ { i } )$ rather than $p _ { \theta } ( \tilde { y } \mid \tilde { x } _ { i } ^ { ( t ) } )$ . The distinction is central to RGPO, because training on $\tilde { x } _ { i } ^ { ( t ) }$ would teach the model to rely on rationales at inference time. Training on $x _ { i }$ instead transfers the benefit of the guided revision back into the original task distribution. The full objective for each epoch is

$$
\mathcal { L } _ { \operatorname { t o t a l } } ( \theta ) = \mathcal { L } _ { \operatorname { R L } } ( \theta ) + \lambda _ { t } \mathcal { L } _ { \operatorname { S F T } } ( \theta )
$$

where $\mathcal { L } _ { \mathrm { R L } }$ is the main RLVR objective (e.g. with GRPO or REINFORCE++), and $\lambda _ { t }$ controls the weight of the auxiliary term. Algorithm 1 gives the complete training procedure.

## 4.4 Why RGPO helps under sparse rewards

Consider binary verifier reward and let $p \in [ 0 , 1 ]$ be the success probability of one unguided rollout. RGPO draws $\dot { K }$ unguided responses and, when guidance is active, $K _ { g }$ guided revisions. If all unguided responses fail, let s denote the success probability of one guided revision.

**Proposition 1.** At equal response budget $K + K _ { g } ,$ , the probabilities of discovering at least one successful trajectory are

$$
P _ { \operatorname { R G P O } } = 1 - ( 1 - p ) ^ { K } ( 1 - s ) ^ { K _ { g } } , \qquad P _ { \operatorname { p l a i n } } = 1 - ( 1 - p ) ^ { K + K _ { g } } .\tag{9}
$$

Hence $P _ { \mathrm { R G P O } }   >   P _ { \mathrm { p l a i n } } \; \mathit { i f f } \; s   >   p .$ In particular, on the all-failure event—where group-centered binary-reward GRPO has zero reward-advantage signal—RGPO obtains an accepted positive target with probability $( 1 - p ) ^ { K } [ 1 - ( 1 - s ) ^ { K _ { g } } ]$

Hence, at a fixed rollout budget, guidance improves the probability of finding a successful trajectory exactly when the guided success probability exceeds the unguided one. The scheduler reduces the hint level as the model becomes more likely to solve the problem without guidance. For $0 < g _ { t } < N$

$$
\mathbb { E } [ g _ { t + 1 } - g _ { t } \mid \mathcal { H } _ { t } ] = 2 ( 1 - p _ { t } ) ^ { K } - 1 ,\tag{10}
$$

so hints have negative drift once $p _ { t } > p _ { \star } : = 1 - 2 ^ { - 1 / K }$

**Theorem 2.** Under the assumptions of the two-response model, suppose sufficiently strong hints produce a guided success with probability bounded below by a constant $c > 0$ while $p _ { t } < \tau$ . Holding the model and hint-quality constants fixed, as $p _ { 0 } \downarrow 0 ,$

$$
\mathbb { E } [ T _ { \tau } ^ { \mathrm { R G P O } } ] = O \biggl ( \log \frac { 1 } { p _ { 0 } } \biggr )   , \qquad \mathbb { E } [ T _ { \tau } ^ { \mathrm { p l a i n } } ] = \Omega \biggl ( \frac { 1 } { p _ { 0 } } \biggr )   ,\tag{11}
$$

where plain GRPO uses the same total number of responses per visit.

## 5 Experiments

We begin with a controlled simulation designed to isolate two challenges that motivate RGPO: learning from hard problems for which on-policy sampling rarely discovers a correct solution, and using external rationales that are helpful but not perfectly reliable. We then evaluate RGPO in language-model and vision-language-model post-training to study whether these advantages translate to realistic reasoning tasks. All language- and vision-language-model experiments are conducted using the verl framework [30].

## 5.1 Controlled Simulation

**Setup.** Each synthetic problem requires the policy to make a short sequence of reasoning decisions before producing the final answer. Most decision types are easy: the initial policy already assigns high probability to a correct choice. A smaller set is hard: the initial policy has no preference for the correct choice. Easy problems contain only easy decisions, whereas hard problems contain four difficult decisions. The same decision types recur across different problems, so learning how to handle a difficult decision on one problem can transfer to other problems that require it. Each problem is paired with a reference rationale that can be revealed progressively. To model imperfect supervision, the reference is systematically incorrect for three of the eight hard decision types. Revealing the full rationale also exposes the final answer, creating a potential shortcut. We compare RGPO with unguided GRPO, RL performed in the hinted context, RL with supervised learning on the reference, and always-on full-rationale training, together with ablations of RGPO’s reward gate and adaptive hinting. All methods are evaluated on the original problems without hints.

![](images/page_6_chart_4.jpg)

Figure 2: Controlled simulation. Accuracy without hints on easy and hard problems, evaluated on both training and held-out problems (mean ± s.e. over 5 seeds). Unguided GRPO readily learns the easy problems but makes no progress on the hard ones.

Figure 2 highlights three aspects of how guidance affects learning. First, **guidance is most useful when ordinary on-policy exploration provides little signal**: GRPO reaches 99.1% test accuracy on easy problems but remains at 0.0% on hard problems after three epochs. On these problems, almost every group of sampled trajectories is incorrect, leaving little useful reward variation from which to learn. RGPO instead reaches 99.5% hard test accuracy while preserving performance on easy problems. Second, **more guidance is not always better**. Directly training on the imperfect reference plateaus at 12.8% hard test accuracy because its systematic errors are reinforced. Removing RGPO’s reward gate produces essentially the same behavior, because incorrect guided trajectories are then distilled together with correct ones. At the opposite extreme, training with the full rationale available allows the model to exploit the exposed final answer, yet performance falls to the 1% chance level when the rationale is removed at evaluation. Third, **RGPO uses the rationale as a search aid rather than as a training target**. Guided responses are distilled only when they are correct and improve over the unguided samples. In the main setting, only 7.4 guided responses are accepted per run on average, yet these few verified trajectories are sufficient to bootstrap learning because the same hard decisions recur across problems.

## 5.2 RGPO on Language Models

For the language-model experiments, we follow the training protocol of HINT [11] and use Qwen2.5-3B [31] as the base model. To ensure a consistent comparison across methods, we train on the DAPO-Math-27K split used by HINT, which is derived from the DAPO-Math170K dataset [32]. We optimize the model with GRPO [7]. Unlike HINT, which trains for 10 epochs, we train for 3 epochs, as we observe that the model already outperforms the compared baselines under this setting. We use a training batch size of 256, a maximum prompt length of 1024 tokens, and a maximum response length of 4096 tokens. For each prompt, the rollout engine samples eight responses, four with hints and four without hints to ensure a fair comparison. The base model is optimized with AdamW [33] using a learning rate of $1 \times 1 0 ^ { - 6 }$ . For efficient large-model training, we use FSDP2 [34], together with bfloat16 precision [35], fused kernels, and gradient checkpointing [36]. We do not enable parameter or optimizer offloading.

Table 1: Overall Performance Comparison of RGPO vs. Baselines. RGPO obtains the highest in-distribution average, improving over HINT by 5.0 points (26.8 vs. 21.8), and improves the out-of-distribution average by 2.3 points (32.2 vs. 29.9).

|  |  | In-D | istribution |  |  |  | Out-of-Distr | ibution |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Methods | AIME | Math | Olympiad | Minerva | Avg | ARC | GPQA-D | MMLU-Pro | Avg |
| Vanilla | 2.9 | 39.8 | 12.0 | 9.8 | 16.1 | 44.8 | 11.4 | 28.8 | 28.3 |
| GRPO | 4.3 | 44.0 | 18.2 | 12.2 | 19.7 | 45.0 | 11.8 | 28.0 | 28.3 |
| CHORD | 4.5 | 46.6 | 20.2 | 13.0 | 21.1 | 40.0 | 11.0 | 26.4 | 25.8 |
| LUFFY | 3.3 | 40.0 | 18.0 | 13.2 | 18.6 | 40.8 | 11.2 | 24.0 | 25.3 |
| GHPO | 4.0 | 42.2 | 19.6 | 12.8 | 19.7 | 45.5 | 12.0 | 28.2 | 28.6 |
| QuestA | 3.9 | 42.0 | 19.6 | 12.4 | 19.5 | 44.8 | 12.0 | 29.0 | 28.6 |
| BREAD | 4.1 | 44.4 | 20.4 | 13.4 | 20.6 | 45.5 | 11.8 | 29.2 | 28.8 |
| HINT | 4.9 | 48.6 | 20.2 | 13.4 | 21.8 | 48.8 | 11.8 | 30.2 | 29.9 |
| RGPO | 5.1 | 55.2 | 24.9 | 22.1 | 26.8 | 51.2 | 14.7 | 30.8 | 32.2 |

We benchmark against the base model, vanilla GRPO, PPO where applicable, and representative approaches for improving rollout quality or efficiency in reinforcement learning with verifiable rewards such as LUFFY [8], CHORD [17], GHPO [9], QuestA [19], BREAD [10], and HINT [11]. We consider both in-distribution and out-of-distribution settings. For mathematical reasoning, we use AIME24, MATH-500 [37], OlympiadBench [38] and Minerva Math [39]. Because AIME24 contains a relatively small number of test items, we report avg@32 on this benchmark, while pass@1 is used for the remaining datasets. To examine broader reasoning transfer, we also evaluate on ARC-Challenge [40], GPQA-Diamond [41], and MMLU-Pro [42].

Table 1 reports the overall performance of RGPO against the vanilla model, standard GRPO, and other hybrid RL training baselines. Overall, RGPO achieves the best result on every in-distribution benchmark, improving the average score from 19.7 with GRPO to 26.8, and outperforming the strongest prior baseline, HINT, by 5.0 points. The gains are especially pronounced on MATH-500 and Minerva Math, where RGPO improves over HINT by 6.6 and 8.7 points, respectively, suggesting that rationale-guided optimization is particularly effective on problems requiring longer or more structured reasoning. RGPO also generalizes well beyond the training distribution, achieving the highest scores on ARC, GPQA, and MMLU, with an out-of-distribution average of 32.2 compared with 29.9 for the best baseline.

## 5.3 RGPO on Vision-Language Models

For vision-language experiments, we follow the experimental protocol of MINT-CoT [43] and use Qwen2-VL-Instruct [44] as the base multimodal model. Similar to the language model experiment, we train each model for 3 epochs with adaptive hinting. We use a training batch size of 512, a maximum prompt length of 768 tokens, and a maximum response length of 1024 tokens.

**Evaluation.** We follow MINT-CoT and evaluate on multimodal mathematical reasoning benchmarks: MathVista-Math [45] and MMStar-Math [46]. For reference, we report results from contemporary VLMs, including R1-VL-7B [47, 48], Open-R1-Multimodal [49], Mulberry [26], MM-Eureka [50], LLaVA-OneVision-Qwen2-7B-OV [51], InternVL2-8B [52], InternVL2-8B-MPO [53], DeepSeek-VL2 [54], and Qwen2.5-VL-7B-Instruct [55]. We compare RGPO primarily with contemporary VLMs evaluated under comparable conditions. We report later-released stateof-the-art VLMs only as reference points because they often use stronger post-training pipelines. Our goal is to evaluate whether RGPO improves reasoning when applied to a fixed backbone and compared with contemporaneous models and controlled training baselines.

![](images/page_8_chart_0.jpg)

![](images/page_8_chart_1.jpg)

![](images/page_8_chart_2.jpg)

Figure 3: RGPO accelerates and improves RLVR training. Across Qwen2-VL-2B and Qwen2-VL-7B models, RGPO reaches the final performance of RLVR baselines substantially faster and achieves higher final accuracy. The gains are especially pronounced for weaker models and less stable RLVR algorithms (e.g. REINFORCE++).

Figure 3 compares RGPO against standard RLVR algorithms, including GRPO and REINFORCE++, on Qwen2-VL-2B-Instruct and Qwen2-VL-7B-Instruct. We report accuracy over training steps to evaluate both final reasoning performance and learning efficiency. Across all settings, RGPO improves the data efficiency over the corresponding RLVR baseline. On Qwen2-VL-2B with GRPO, RGPO reaches the baseline performance in 2.95× fewer training steps and achieves a higher final accuracy. The improvement is even larger when compared with REINFORCE++, where the baseline struggles to learn effectively, while RGPO continues to improve and obtains a substantial final gain. On the stronger Qwen2-VL-7B model, both methods improve during training, but RGPO still converges more efficiently and reaches a higher final accuracy.

Table 2: Performance comparison on MMStar-Math and the mathematical subset of MathVista We compare RGPO with the base Qwen2-VL-7B-Instruct model, CoT supervised fine-tuning variants, and representative open-source multimodal reasoning models. Dashes indicate unavailable results.

<table><tr><td rowspan="2">Model</td><td rowspan="2">MMStar-Math</td><td colspan="5">MathVista-Math</td></tr><tr><td>All</td><td>GEO</td><td>ALG</td><td>GPS</td><td>TQA</td></tr><tr><td>LLaVA-OneVision-Qwen2-7b-ov [51]</td><td></td><td>67.04</td><td>69.34</td><td>67.04</td><td>69.71</td><td>58.06</td></tr><tr><td>InternVL2-8B [52]</td><td>66.8</td><td>62.59</td><td>62.26</td><td>62.92</td><td>62.50</td><td>62.90</td></tr><tr><td>InternVL2-8B-MPO [53]</td><td></td><td>68.52</td><td>68.87</td><td>68.91</td><td>69.71</td><td>64.52</td></tr><tr><td>DeepSeek-VL2 [54]</td><td></td><td>65.56</td><td>63.68</td><td>65.54</td><td>63.94</td><td>70.97</td></tr><tr><td>Qwen2.5-VL-7B-Instruct [55]</td><td>66.8</td><td>66.66</td><td>65.56</td><td>66.29</td><td>65.87</td><td>69.35</td></tr><tr><td>Open-R1-Multimodal [49]</td><td>59.2</td><td>54.81</td><td>52.36</td><td>54.68</td><td>53.37</td><td>59.68</td></tr><tr><td>R1-VL-7B [48]</td><td>68.4</td><td>69.63</td><td>68.87</td><td>69.66</td><td>69.71</td><td>69.35</td></tr><tr><td>Mulberry [26]</td><td>66.8</td><td>68.52</td><td>67.92</td><td>68.54</td><td>68.75</td><td>67.74</td></tr><tr><td>MM-Eureka [50]</td><td></td><td>72.59</td><td>71.22</td><td>72.66</td><td>72.60</td><td>72.58</td></tr><tr><td>Qwen2-VL-7B-Instruct [56]</td><td>46.4</td><td>41.11</td><td>35.85</td><td>41.57</td><td>36.54</td><td>56.45</td></tr><tr><td>Original Image CoT SFT</td><td></td><td>40.37</td><td>38.68</td><td>40.82</td><td>39.42</td><td>43.54</td></tr><tr><td>Bounding Box CoT SFT</td><td></td><td>65.56</td><td>63.21</td><td>65.54</td><td>63.94</td><td>70.97</td></tr><tr><td>Text-only CoT SFT</td><td>67.6</td><td>64.07</td><td>64.15</td><td>64.04</td><td>64.42</td><td>62.90</td></tr><tr><td>RGPO</td><td>70.1</td><td>73.65</td><td>73.47</td><td>73.62</td><td>73.89</td><td>70.35</td></tr></table>

As shown in Table 2, RGPO delivers the strongest overall performance among the compared methods. On MMStar-Math, RGPO reaches 70.1, outperforming the base Qwen2-VL-7B-Instruct model by 23.7 points and surpassing other open-source multimodal reasoning models such as R1-VL-7B and Mulberry. On MathVista-Math, RGPO achieves the highest overall score of 73.65, improving substantially over the base model’s 41.11 and also outperforming strong reasoning-oriented baselines such as MM-Eureka. The gains are especially clear in the GEO, ALG, and GPS subsets, where RGPO obtains the best scores of 73.47, 73.62, and 73.89, respectively. In contrast, the gain on the Textbook Question Answering subset is relatively modest. This may be due to a small degree of domain overlap between the MINT-CoT [43] training set and this subset of MathVista, which leaves less room for additional improvement on this category.

Figure 4 compares RGPO with a full-hint setting, where the model is given the complete hint during training. Although the full-hint model quickly obtains high training reward, this improvement is misleading: the model can simply use the provided hint to output the correct answer with only a few tokens, without learning to perform the reasoning process independently. This behavior indicates

![](images/page_9_chart_0.jpg)

![](images/page_9_chart_1.jpg)

![](images/page_9_chart_2.jpg)

![](images/page_9_chart_3.jpg)

Figure 4: Effect of failure-conditioned hinting versus always-on full hints: Training (solid lines) and validation (dashed lines) rewards. Full hints rapidly inflate training reward but generalize poorly, while RGPO learns more gradually and achieves stronger no-hint validation performance. shortcut behavior, where the policy exploits the availability of the hint rather than developing robust reasoning ability. The full-hint model initially produces extremely short outputs while still receiving high reward, indicating that it can bypass reasoning and directly answer from the hint. Moreover, the policy-gradient loss and gradient-norm curves show that full-hint training is less stable, with large early spikes and sharp fluctuations. In contrast, RGPO achieves more gradual reward improvement, maintains longer reasoning responses, and exhibits smoother optimization dynamics.

![](images/page_9_chart_5.jpg)

Figure 5 highlights how RGPO can yield a strong reasoning model even when the rationale format is poorly matched to the policy. Unlike methods that directly optimize likelihood on the reference rationale, RGPO does not require the policy to reproduce the rationale format and is therefore compatible with different response templates. With the concise DeepSeek-R1-style prompt, both RGPO and GRPO begin improving rapidly once the model discovers the correct answer format, but RGPO reaches a consistently higher reward plateau. At the same time, its entropy decreases smoothly and remains close to GRPO, suggesting that the performance gain does not come from simply collapsing the policy into a narrow set of outputs. In contrast, when using the more structured Mulberry-style prompt, AHPO [57], which combines off-policy expert SFT loss with RLVR, shows a delayed reward increase but undergoes a sharp entropy collapse shortly afterward. This suggests that AHPO learns to satisfy the complex template by concentrating probability mass on a limited response pattern, reducing exploration once the formatting objective is acquired. We therefore use the simpler DeepSeek-R1-style format in our main experiments: it makes the reward signal easier to optimize while allowing RGPO to improve reasoning performance without prematurely sacrificing policy diversity.

![](images/page_9_chart_7.jpg)

![](images/page_9_chart_8.jpg)

![](images/page_9_chart_9.jpg)

Figure 5: Training dynamics under different reasoning prompt formats. Left: using the concise DeepSeek-R1-style format, RGPO achieves higher reward than GRPO while maintaining a comparable entropy trajectory throughout training. Right: under the original Mulberry-style template, AHPO eventually improves reward after learning the required output structure, but this improvement is accompanied by a sharp entropy collapse, indicating reduced exploration and more deterministic generation behavior.

## 6 Conclusion

In this paper, we introduced Rationale-Guided Policy Optimization, an RL framework that improves reasoning by using rationales as temporary scaffolds rather than direct imitation targets. RGPO’s design reduces hint dependence by preventing the model from relying on rationales for every example, and reduces rationale memorization by avoiding direct training on the rationale text itself. Motivated by cognitive principles, RGPO treats rationales as instructional interventions that help convert failed attempts into useful learning signals. Empirically, RGPO consistently shows superior performance on post-training of both language and vision-language models.

## Acknowledgments

QL acknowledges support of NSF DMS-2523382 and DOE Office of Science under Award #DESC0024721.

## References

[1] OpenAI. Gpt-6 astra: A new generation of intelligence. [https://openai.com/index/gpt-6-astra/](https://openai.com/index/gpt-6-astra/), 2026. Accessed: 2026-10-04.

[2] Google DeepMind. Gemini 4 argon: Our next era of frontier intelligence, September 2026. Company announcement and technical overview accessed October 2026.

[3] Anthropic. Claude opus 5.5 system card, September 2026. Technical report / system card released September 22, 2026.

[4] DeepSeek-AI. Deepseek-v4.1-flash: Pushing the limits of kv cache compression, 2026.

[5] Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, Jianfeng Cai, Xinyuan Cai, Peizhou Cao, Yuxuan Cao, Ziwei Chai, Y Charles, et al. Kimi k3: Open frontier intelligence, 2026.

[6] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. CoRR, abs/1707.06347, 2017.

[7] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. CoRR, abs/2402.03300, 2024.

[8] Jianhao Yan, Yafu Li, Zican Hu, Zhi Wang, Ganqu Cui, Xiaoye Qu, Yu Cheng, and Yue Zhang. Learning to reason under off-policy guidance. CoRR, abs/2504.14945, 2025.

[9] Ziru Liu, Cheng Gong, Xinyu Fu, Yaofang Liu, Ran Chen, Shoubo Hu, Suiyun Zhang, Rui Liu, Qingfu Zhang, and Dandan Tu. GHPO: adaptive guidance for stable and efficient LLM reinforcement learning. CoRR, abs/2507.10628, 2025.

[10] Xuechen Zhang, Zijian Huang, Yingcong Li, Chenshun Ni, Jiasi Chen, and Samet Oymak. Bread: Branched rollouts from expert anchors bridge sft & rl for reasoning. volume 38, pages 96726–96752, 2026.

[11] Xinyi Wang, Jinyi Han, Zishang Jiang, Tingyun Li, Jiaqing Liang, Sihang Jiang, Zhaoqian Dai, Shuguang Ma, Fei Yu, and Yanghua Xiao. HINT: helping ineffective rollouts navigate towards effectiveness. CoRR, abs/2510.09388, 2025.

[12] Tianzhe Chu, Yuexiang Zhai, Jihan Yang, Shengbang Tong, Saining Xie, Dale Schuurmans, Quoc V. Le, Sergey Levine, and Yi Ma. SFT memorizes, RL generalizes: A comparative study of foundation model post-training. In Forty-second International Conference on Machine Learning, 2025.

[13] Manu Kapur. Productive failure. Cognition and instruction, 26(3):379–424, 2008.

[14] Daniel L Schwartz and John D Bransford. A time for telling. Cognition and instruction, 16(4):475–5223, 1998.

[15] Kenneth R Koedinger and Vincent Aleven. Exploring the assistance dilemma in experiments with cognitive tutors. Educational psychology review, 19(3):239–264, 2007.

[16] DeepSeek-AI. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. CoRR, abs/2501.12948, 2025.

[17] Wenhao Zhang, Yuexiang Xie, Yuchang Sun, Yanxi Chen, Guoyin Wang, Yaliang Li, Bolin Ding, and Jingren Zhou. On-policy RL meets off-policy experts: Harmonizing supervised fine-tuning and reinforcement learning via dynamic weighting. CoRR, abs/2508.11408, 2025.

[18] Wei Xiong, Jiarui Yao, Yuhui Xu, Bo Pang, Lei Wang, Doyen Sahoo, Junnan Li, Nan Jiang, Tong Zhang, Caiming Xiong, and Hanze Dong. A minimalist approach to LLM reasoning: from rejection sampling to reinforce. CoRR, abs/2504.11343, 2025.

[19] Jiazheng Li, Hong Lu, Kaiyue Wen, Zaiwen Yang, Jiaxuan Gao, Hongzhou Lin, Yi Wu, and Jingzhao Zhang. Questa: Expanding reasoning capacity in llms via question augmentation. CoRR, abs/2507.13266, 2025.

[20] Henry L Roediger III and Jeffrey D Karpicke. Test-enhanced learning: Taking memory tests improves long-term retention. Psychological science, 17(3):249–255, 2006.

[21] Vincent Aleven, Bruce McLaren, Ido Roll, and Kenneth Koedinger. Toward tutoring help seeking: Applying cognitive modeling to meta-cognitive skills. In International conference on intelligent tutoring systems, pages 227–239. Springer, 2004.

[22] John Sweller and Graham A Cooper. The use of worked examples as a substitute for problem solving in learning algebra. Cognition and instruction, 2(1):59–89, 1985.

[23] Michelene TH Chi, Miriam Bassok, Matthew W Lewis, Peter Reimann, and Robert Glaser. Self-explanations: How students study and use examples in learning to solve problems. Cognitive science, 13(2):145–182, 1989.

[24] Robert K Atkinson, Alexander Renkl, and Mary Margaret Merrill. Transitioning from studying examples to solving problems: Effects of self-explanation prompts and fading worked-out steps. Journal of educational psychology, 95(4):774, 2003.

[25] Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul F. Christiano, Jan Leike, and Ryan Lowe. Training language models to follow instructions with human feedback. CoRR, abs/2203.02155, 2022.

[26] Huanjin Yao, Jiaxing Huang, Wenhao Wu, Jingyi Zhang, Yibo Wang, Shunyu Liu, Yingjie Wang, Yuxin Song, Haocheng Feng, Li Shen, and Dacheng Tao. Mulberry: Empowering MLLM with o1-like reasoning and reflection via collective monte carlo tree search. CoRR, abs/2412.18319, 2024.

[27] Jian Hu, Jason Klein Liu, Haotian Xu, and Wei Shen. REINFORCE++: stabilizing critic-free policy optimization with global advantage normalization. CoRR, abs/2501.03262, 2025.

[28] Jingcheng Hu, Yinmin Zhang, Qi Han, Daxin Jiang, Xiangyu Zhang, and Heung-Yeung Shum. Open-reasoner-zero: An open source approach to scaling up reinforcement learning on the base model. arXiv preprint arXiv:2503.24290, 2025.

[29] Zhezheng Hao, Hong Wang, Haoyang Liu, Jian Luo, Jiarui Yu, Hande Dong, Qiang Lin, Can Wang, and Jiawei Chen. Rethinking entropy interventions in rlvr: An entropy change perspective. arXiv preprint arXiv:2510.10150, 2025.

[30] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridflow: A flexible and efficient RLHF framework. In Proceedings of the Twentieth European Conference on Computer Systems, 2025.

[31] Qwen Team. Qwen2.5 technical report. CoRR, abs/2412.15115, 2024.

[32] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, Lingjun Liu, Xin Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Guangming Sheng, Yuxuan Tong, Chi Zhang, Mofan Zhang, Wang Zhang, Hang Zhu, Jinhua Zhu, Jiaze Chen, Jiangjie Chen, Chengyi Wang, Hongli Yu, Weinan Dai, Yuxuan Song, Xiangpeng Wei, Hao Zhou, Jingjing Liu, Wei-Ying Ma, Ya-Qin Zhang, Lin Yan, Mu Qiao, Yonghui Wu, and Mingxuan Wang. DAPO: an open-source LLM reinforcement learning system at scale. CoRR, abs/2503.14476, 2025.

[33] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations, 2019.

[34] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, Alban Desmaison, Can Balioglu, Pritam Damania, Bernard Nguyen, Geeta Chauhan, Yuchen Hao, Ajit Mathews, and Shen Li. Pytorch FSDP: experiences on scaling fully sharded data parallel. Proc. VLDB Endow., 16(12):3848–3860, 2023.

[35] Dhiraj D. Kalamkar, Dheevatsa Mudigere, Naveen Mellempudi, Dipankar Das, Kunal Banerjee, Sasikanth Avancha, Dharma Teja Vooturi, Nataraj Jammalamadaka, Jianyu Huang, Hector Yuen, Jiyan Yang, Jongsoo Park, Alexander Heinecke, Evangelos Georganas, Sudarshan Srinivasan, Abhisek Kundu, Misha Smelyanskiy, Bharat Kaul, and Pradeep Dubey. A study of BFLOAT16 for deep learning training. CoRR, abs/1905.12322, 2019.

[36] Tianqi Chen, Bing Xu, Chiyuan Zhang, and Carlos Guestrin. Training deep nets with sublinear memory cost. CoRR, abs/1604.06174, 2016.

[37] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks, 2021.

[38] Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, Zhen Leng Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan Liu, and Maosong Sun. Olympiadbench: A challenging benchmark for promoting AGI with olympiad-level bilingual multimodal scientific problems. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics, 2024.

[39] Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay V. Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models. In Advances in Neural Information Processing Systems, 2022.

[40] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the AI2 reasoning challenge. CoRR, abs/1803.05457, 2018.

[41] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. CoRR, abs/2311.12022, 2023.

[42] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. In Advances in Neural Information Processing Systems, 2024.

[43] Xinyan Chen, Renrui Zhang, Dongzhi Jiang, Aojun Zhou, Shilin Yan, Weifeng Lin, and Hongsheng Li. Mint-cot: Enabling interleaved visual tokens in mathematical chain-of-thought reasoning. CoRR, abs/2506.05331, 2025.

[44] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing visionlanguage model’s perception of the world at any resolution. CoRR, abs/2409.12191, 2024.

[45] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. In International Conference on Learning Representations (ICLR), 2024.

[46] Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, and Feng Zhao. Are we on the right way for evaluating large vision-language models? In Advances in Neural Information Processing Systems, 2024.

[47] Liang Chen, Lei Li, Haozhe Zhao, Yifan Song, and Vinci. R1-v: Reinforcing super generalization ability in vision-language models with less than \$3. [https://github.com/Deep-Agent/R1-V](https://github.com/Deep-Agent/R1-V), 2025. Accessed: 2026-05-02.

[48] Jingyi Zhang, Jiaxing Huang, Huanjin Yao, Shunyu Liu, Xikun Zhang, Shijian Lu, and Dacheng Tao. R1-VL: learning to reason with multimodal large language models via step-wise group relative policy optimization. CoRR, abs/2503.12937, 2025.

[49] EvolvingLMMs-Lab. open-r1-multimodal: A fork to add multimodal model training to open-r1. [https://github.com/EvolvingLMMs-Lab/open-r1-multimodal](https://github.com/EvolvingLMMs-Lab/open-r1-multimodal), 2025. Accessed: 2026-05-2.

[50] Fanqing Meng, Lingxiao Du, Zongkai Liu, Zhixiang Zhou, Quanfeng Lu, Daocheng Fu, Botian Shi, Wenhai Wang, Junjun He, Kaipeng Zhang, Ping Luo, Yu Qiao, Qiaosheng Zhang, and Wenqi Shao. Mm-eureka: Exploring visual aha moment with rule-based large-scale reinforcement learning. CoRR, abs/2503.07365, 2025.

[51] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. Llava-onevision: Easy visual task transfer. Trans. Mach. Learn. Res., 2025, 2025.

[52] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, Bin Li, Ping Luo, Tong Lu, Yu Qiao, and Jifeng Dai. Intern VL: scaling up vision foundation models and aligning for generic visual-linguistic tasks. In Conference on Computer Vision and Pattern Recognition, 2024.

[53] Weiyun Wang, Zhe Chen, Wenhai Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Jinguo Zhu, Xizhou Zhu, Lewei Lu, Yu Qiao, and Jifeng Dai. Enhancing the reasoning ability of multimodal large language models via mixed preference optimization. CoRR, abs/2411.10442, 2024.

[54] Zhiyu Wu, Xiaokang Chen, Zizheng Pan, Xingchao Liu, Wen Liu, Damai Dai, Huazuo Gao, Yiyang Ma, Chengyue Wu, Bingxuan Wang, Zhenda Xie, Yu Wu, Kai Hu, Jiawei Wang, Yaofeng Sun, Yukun Li, Yishi Piao, Kang Guan, Aixin Liu, Xin Xie, Yuxiang You, Kai Dong, Xingkai Yu, Haowei Zhang, Liang Zhao, Yisong Wang, and Chong Ruan. Deepseek-vl2: Mixture-of-experts vision-language models for advanced multimodal understanding. CoRR, abs/2412.10302, 2024.

[55] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Ming-Hsuan Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. CoRR, abs/2502.13923, 2025.

[56] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing visionlanguage model’s perception of the world at any resolution. CoRR, abs/2409.12191, 2024.

[57] Xiangyu Zhao, Junming Lin, Tianhao Liang, Yifan Zhou, Wenhao Chai, Yuzhe Gu, Weiyun Wang, Kai Chen, Gen Luo, Wenwei Zhang, et al. Mm-helix: Boosting multimodal long-chain reflective reasoning with holistic platform and adaptive hybrid policy optimization. arXiv preprint arXiv:2510.08540, 2025.

[58] Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos Garea, Matthieu Geist, and Olivier Bachem. On-policy distillation of language models: Learning from self-generated mistakes. In International Conference on Learning Representations, volume 2024, pages 21246–21263, 2024.

[59] Siyan Zhao, Zhihui Xie, Mengchen Liu, Jing Huang, Guan Pang, Feiyu Chen, and Aditya Grover. Self-distilled reasoner: On-policy self-distillation for large language models. arXiv preprint arXiv:2601.18734, 2026.

[60] Idan Shenfeld, Mehul Damani, Jonas Hübotter, and Pulkit Agrawal. Self-distillation enables continual learning. arXiv preprint arXiv:2601.19897, 2026.

[61] Kai Sun, Yushi Bai, Ji Qi, Lei Hou, and Juanzi Li. Mm-math: Advancing multimodal math evaluation with process evaluation and fine-grained classification. In Findings of the Association for Computational Linguistics: EMNLP 2024, pages 1358–1375, 2024.

[62] Chenxu Yang, Chuanyu Qin, Qingyi Si, Minghui Chen, Naibin Gu, Dingyu Yao, Zheng Lin, Weiping Wang, Jiaqi Wang, and Nan Duan. Self-distilled rlvr. arXiv preprint arXiv:2604.03128, 2026.

[63] Shawn Li, Chenxiao Yu, Han Wang, Wei Yang, Ryan Rossi, Franck Dernoncourt, Xiyang Hu, Philip Yu, Chaowei Xiao, Huan Zhang, et al. Fortis: Benchmarking over-privilege in agent skills. arXiv preprint arXiv:2605.09163, 2026.

Due to space constraints, some implementation details, additional analyses, and supplementary results are omitted from the main paper. In this appendix, we provide a more complete description of the RGPO training procedure, including the prompt templates, algorithmic details, and hyperparameter settings. We also include additional experimental results and ablation studies to better understand the effects of rationale guidance, prompt format, and failure-conditioned hinting on model learning and final performance.

## A Method Details

This section provides implementation details for Rationale-Guided Policy Optimization (RGPO) that are omitted from the main text. We first give the complete training procedure and then clarify several design choices that are important in practice.

## A.1 Training Procedure

Algorithm 1 summarizes Rationale-Guided Policy Optimization. In our experiments, we set the correctness threshold to $\tau _ { \mathrm { c o r r e c t } } = 1 . 0 ,$ , requiring an unguided rollout to be perfectly correct in order to be considered solved. We set the acceptance margin to $\delta   =   0 ,$ so a rationale-guided revision is added to the auxiliary buffer whenever it achieves a strictly higher verifier reward than the best unguided rollout. The rationale-guided loss coefficient $\lambda _ { t }$ is tuned over $1 0 ^ { - 2 } , 1 0 ^ { - 3 } , 1 0 ^ { - 4 }$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Rationale-Guided Policy Optimization
Require: Training set $\mathcal { D } = \{ ( x _ { i } , s _ { i } , a _ { i } ) \} _ { i = 1 } ^ { M } ,$ policy $\pi _ { \theta } ,$ verifier reward $r ,$ number of hint segments
$N ,$ rollouts per prompt $K .$ , acceptance margin δ
1: Partition each solution $s _ { i }$ into $\dot { N }$ segments $\left[ \left[ s _ { i , 1 } ; \ldots ; s _ { i , N } \right] \right.$
2: Initialize hint level $g _ { i } ^ { ( 0 ) } \gets 0$ for all examples
3: for $t = 0$ to N do
4: Clear auxiliary buffer $\mathcal { B } _ { \mathrm { R G P O } }$
5: for each minibatch of examples do
6: Sample unguided rollouts $y _ { i , 1 } ^ { ( t ) } , \ldots , y _ { i , K } ^ { ( t ) } \sim \pi _ { \theta } ( \cdot \mid x _ { i } )$
7: Compute rewards $r _ { i , k } ^ { ( t ) } = r ( x _ { i } , y _ { i , k } ^ { ( t ) } , a _ { i } )$ and advantages for the main RL objective
8: if $t &gt; 0$ and $\overline { { g _ { i } ^ { ( t ) } } } &gt; 0$ then
9: Construct hint prefix $h _ { i } ^ { ( t ) } = [ s _ { i , 1 } ; \dots ; s _ { i , g _ { i } ^ { ( t ) } } ]$
10: Construct guided prompt $\tilde { x } _ { i } ^ { ( t ) } = \mathrm { R }$ eprompt $: ( x _ { i } , h _ { i } ^ { ( t ) } , f _ { i } ^ { ( t ) } )$
11: Sample guided revisions $\tilde { y } _ { i , 1 } ^ { ( t ) } , \ldots , \tilde { y } _ { i , K } ^ { ( t ) } \sim \pi _ { \theta } ( \cdot \mid \tilde { x } _ { i } ^ { ( t ) } )$
12: Compute guided rewards $\tilde { r } _ { i , k } ^ { ( t ) } = r ( x _ { i } , \tilde { y } _ { i , k } ^ { ( t ) } , a _ { i } )$
13: Add $( x _ { i } , \tilde { y } _ { i , k } ^ { ( t ) } )$ to BRGPO if $\dot { \tilde { r } } _ { i , k } ^ { ( t ) } &gt; \operatorname { m a x } _ { j } \dot { r } _ { i , j } ^ { ( t ) } + \delta .$
14: end if
15: Update $\pi _ { \theta }$ using $\mathcal { L } _ { \mathrm { R L } } + \lambda _ { t } \mathcal { L } _ { \mathfrak { f } }$ SFT
16: end for
17: for each example i do
18: Set $C _ { i } ^ { ( t ) }$ = I[maxk $r _ { i , k } ^ { ( t ) } \geq \tau _ { \mathrm { c o r r e c t } } ]$ using unguided rollouts
19: if $C _ { i } ^ { ( t ) } = 0$ then
20: $g _ { i } ^ { ( t + 1 ) } \leftarrow \operatorname* { m i n } ( g _ { i } ^ { ( t ) } + 1 , N )$
21: else
22: $\left[ g _ { i } ^ { ( t + 1 ) } \leftarrow \operatorname* { m a x } ( g _ { i } ^ { ( t ) } - 1 , 0 ) \right.$
23: end if
24: end for
25: end for
</div>

**On-Policy Self-Distillation (OPSD)** Compared to RGPO, exact on-policy distillation [58, 59, 60] would require access to the teacher’s token-level probabilities or logits for the actions taken under the student’s rollout distribution. Even when the teacher is open, computing this KL term introduces substantial memory and compute overhead because training must run an additional teacher forward pass and retain token-level probability information, often over large vocabularies and long reasoning trajectories. Treating teacher-sampled completions as ordinary SFT targets avoids the logit requirement, but becomes only an off-policy approximation and can reintroduce the distributionmismatch and format-imitation issues discussed in the main paper. RGPO avoids these dependencies by using external rationales only as prompt-level scaffolds: the refined candidate is generated by the trainable policy itself, accepted only when it improves verifier reward, and then distilled back under the original no-hint prompt. Consequently, RGPO can exploit black-box, human-written, or dataset-provided rationales without requiring teacher logits or an additional teacher model during training, while still optimizing the deployed policy for the original inference condition.

Below, we provide three qualitative examples illustrating how partial rationales, together with the model’s verifier-judged response, can guide the model toward the correct solution. In these examples, attempting to answer the question directly can lead to an incorrect answer; after receiving auxiliary information, the model is steered toward a correct refined response. The model is then trained to reproduce such corrected response without relying on the auxiliary context.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Example 1: The question for generating the refined answer consists of the following sections,
indicated by their corresponding colors: original question, partial solution,
previous response, previous judge feedback, and further instructions.
System prompt: You are a helpful AI assistant. A conversation takes place between the User
and the Assistant. The User asks a question, and the Assistant solves it. Please help me solve
this question. Wrap only the final answer in \boxed{}
Question: Human beings have discovered a habitable planet and soon after, they find 10
more habitable planets. Of these 11, only 5 are deemed “Earth-like” in their resources and
the rest are deemed “Mars-like” since they lack many important resources. Assume that
planets like Earth take up 2 units of colonization, while those like Mars take up only 1. If
humanity mobilizes 12 total units of colonies, how many different combinations of planets
can be occupied if the planets are all different from each other?
This is the (partial) solution without formatting, you can leverage it to check your answer:
Think about combinations and constraints. How might you use the fact that Earth-like planets
take up 2 units and Mars-like planets take up 1 unit to de
Previous response: To solve this problem, we need to consider the constraints and find
combinations that meet them. Here’s a step-by-step breakdown:
1. **Earth-like Planets**: Each Earth-like planet requires 2 units of colonization. 2. **Mars-
like Planets**: Each Mars-like planet requires 1 unit of colonization. 3. **Total Units of
Colonization**: There are 12 units available.
We need to find combinations of Earth-like and Mars-like planets such that their total units
add up to 12. Let’s denote the number of Earth-like planets by e and the number of Mars-like
planets by m. We then have:
2e + m = 12
We also need to consider that the planets are distinct, so we need to count the number of ways
to choose these combinations. Specifically, we need to count the valid pairs (e, m) where
both e and m are integers between 0 and a maximum that keeps the total units within the
limit.
Let’s solve for different values of m:
* If m = 0:
2e = 12 ⇒ e = 6
(This means 6 Earth-like planets and 0 Mars-like planets). The number of ways to choose 6
Earth-like planets out of 5 is:
$\binom{5}{6} = 0$
* If m = 1:
$2 e + 1 = 1 2 \Rightarrow 2 e = 1 1 \Rightarrow e = 5 . 5$
(This is not an integer, so not feasible).
* If m = 2:
$2e+2=12 \Rightarrow 2e=10 \Rightarrow e=5$
</div>

(This means 5 Earth-like planets and 2 Mars-like planets). The number of ways to choose 5 Earth-like planets out of 5 is:

$$
\binom{5}{5} \cdot \binom{6}{2} = 1 \cdot \binom{6}{2} = 1 \cdot 15 = 15
$$

$$
\text{" }  If   m = 3;
$$

$$
2e+3=12 \Rightarrow 2e=9 \Rightarrow e=4.5
$$

(This is not an integer, so not feasible).

$$
{ \stackrel { \circ } { \ast } } \operatorname { I f } m = 4 ;
$$

$$
2 e + 4 = 1 2 \Rightarrow 2 e = 8 \Rightarrow e = 4
$$

(This means 4 Earth-like planets and 4 Mars-like planets). The number of ways to choose 4 Earth-like planets out of 5 is:

$$
\binom{5}{4} \cdot \binom{6}{4} = 5 \cdot 15 = 75
$$

$$
\text{" }  If   m = 5;
$$

$$
2 e + 5 = 1 2 \Rightarrow 2 e = 7 \Rightarrow e = 3 . 5
$$

(This is not an integer, so not feasible).

$$
\text{" }  If   m = 6;
$$

$$
2e+6=12 \Rightarrow 2e=6 \Rightarrow e=3
$$

(This means 3 Earth-like planets and 6 Mars-like planets). The number of ways to choose 3 Earth-like planets out of 5 is:

$$
\binom{5}{3} \cdot \binom{6}{6} = 10 \cdot 1 = 10
$$

$$
\text{" }  If   m = 7;
$$

$$
2e+7=12 \Rightarrow 2e=5 \Rightarrow e=2.5
$$

(This is not an integer, so not feasible).

$$
\text{" }  If   m = 8 \text{: }
$$

$$
2e+8=12 \Rightarrow 2e=4 \Rightarrow e=2
$$

(This means 2 Earth-like planets and 8 Mars-like planets). The number of ways to choose 2 Earth-like planets out of 5 is:

$$
\binom{5}{2} \cdot \binom{6}{8} = 10 \cdot 1 = 10
$$

$$
\text{" }  If   m = 9;
$$

$$
2e+9=12 \Rightarrow 2e=3 \Rightarrow e=1.5
$$

(This is not an integer, so not feasible).

$$
\text{" }  If   m = 10;
$$

$$
2e+10=12 \Rightarrow 2e=2 \Rightarrow e=1
$$

(This means 1 Earth-like planet and 10 Mars-like planets). The number of ways to choose 1 Earth-like planet out of 5 is:

$$
\binom{5}{1} \cdot \binom{6}{10} = 5 \cdot 0 = 0
$$

$$
2 e + 1 1 = 1 2 \Rightarrow 2 e = 1 \Rightarrow e = 0 . 5
$$

(This is not an integer, so not feasible).

Adding up all feasible cases, we get:

$$
0+15+75+10+10+0=110
$$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Thus, the number of different combinations of planets that can be occupied is \boxed{110}.
Feedback for your previous response:
Format score: 1.0/1.0
Accuracy score: 0/1.0
Overall score: 0.1/1.0
You should maximize the overall score by improving both the format and accuracy of your
answer.
Write a new standalone solution to the original question without mentioning the previous
responses or feedback. You first think through the reasoning process as an internal monologue.
Then, provide your final answer enclosed within \boxed{}. Please strictly follow the format.
Answer: We are trying to find different combinations of Earth-like (2 units) and Mars-like (1
unit) planets. There are 12 units of colonization available, and we have 5 Earth-like and 6
Mars-like planets.
Here’s a step-by-step approach:
1. **Define Variables**: Let e be the number of Earth-like planets and m be the number of
Mars-like planets. The total units of colonization constraint can be written as $2 e + m = 1 2 .$
2. **Constraints on e and $m^{ 宋咏 } ;$ Since we have 5 Earth-like planets and 6 Mars-like planets,
the values of e and m must satisfy $0 \leq e \leq 5$ and $0 \leq m \leq { \bar { 6 } } .$
3. **Possible Solutions**: We need to find all possible valid pairs $( e , m )$ that satisfy the
equation $2 e + m = 1 2$ within the given constraints.
Let’s enumerate these pairs:
$- \operatorname { F o r } e = 0 { \mathrel { \mathop : } } 2 ( 0 ) + m \stackrel { \cdot } { = } 1 2 \Rightarrow m = 1 2$ (not possible since $m \leq 6 ) .$
- For e = 1: 2(1) + m = 12 ⇒ m = 10 (not possible since $m \leq 6 ) .$
- For e = 2: 2(2) + m = 12 ⇒ m = 8 (not possible since $m \leq 6 ) .$
- For e = 3: 2(3) + m = 12 ⇒ m = 6 (possible).
- For e = 4: 2(4) + m = 12 ⇒ m = 4 (possible).
- For e = 5: 2(5) + m = 12 ⇒ m = 2 (possible).
From these valid pairs, we count the number of ways to choose the required number of
Earth-like and Mars-like planets.
4. **Calculate Combinations**:
- For (3, 6): We need to choose 3 out of 5 Earth-like planets and 6 out of 6 Mars-like planets.
The number of ways is ${ \textstyle { \binom { 5 } { 3 } } \times { \binom { 6 } { 6 } } = 1 0 \times 1 = 1 0 . }$
- For (4, 4): We need to choose 4 out of 5 Earth-like planets and 4 out of 6 Mars-like planets.
The number of ways is ${ 5 \choose 4 } \times { 6 \choose 4 } = 5 \times 15 = 75.$
- For (5, 2): We need to choose 5 out of 5 Earth-like planets and 2 out of 6 Mars-like planets.
The number of ways is ${ \binom { 5 } { 5 } } \times { \binom { 6 } { 2 } } = 1 \times 1 5 = 1 5 .$
Adding these together gives us the total number of combinations: $10+75+15=100.$
Therefore, the number of different combinations of planets that can be occupied is
\boxed{100}.
Judge:
Solution: 100
Ground truth: 100
Format score: 1.0
Accuracy score: 1.0
Overall score: 1.0
</div>

In Example A.1, the model leverages the partial solution to identify the correct counting strategy and formulate the constraint (2e+m=12). It then uses the previous response to retain the valid setup while correcting its main error: allowing more than the six available Mars-like planets. By enforcing the bounds $\bar { ( e \leq 5 ) }$ and $( m \leq 6 )$ , the model considers only the valid cases ((3,6)), ((4,4)), and ((5,2)), counts the distinct planet selections with combinations, and obtains the correct total of (100).

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Example 2: The question for generating the refined answer consists of the following sections,
indicated by their corresponding colors: original question, partial solution,
previous response, previous judge feedback, and further instructions.
System prompt: You are a helpful AI assistant. A conversation takes place between the User
and the Assistant. The User asks a question, and the Assistant solves it. Please help me solve
this question. Wrap only the final answer in \boxed{}
Question: Each corner of a rectangular prism is cut off. Two (of the eight) cuts are shown.
How many edges does the new figure have?
This is the (partial) solution without formatting, you can leverage it to check your answer:
Think about the original number of edges on a rectangular prism. How does cutting of
Previous response: acing its corners, we need to determine how many vertices it has. Since
each cut off a vertex adds one new edge and removes two, the net increase in edges is
$2 \times 4 = 8 .$ . So, the number of edges is \boxed{24}.
Feedback for your previous response:
Format score: 1.0/1.0
Accuracy score: 0/1.0
Overall score: 0.1/1.0
You should maximize the overall score by improving both the format and accuracy of your
answer.
Write a new standalone solution to the original question without mentioning the previous
responses or feedback. You first think through the reasoning process as an internal monologue.
Then, provide your final answer enclosed within \boxed{}. Please strictly follow the format.
Answer: To determine the number of edges in the new figure after cutting off the corners of
a rectangular prism, we’ll first understand the initial properties and then consider the effects
of cutting off the corners.
### Initial Number of Edges
A rectangular prism has 8 vertices, 12 edges, and 6 faces. However, since we are asked to
count the edges created by cutting off the corners, it’s more efficient to consider the total
vertices and faces first.
### Basic Structure Before Cutting
1. **Vertices**: 8 2. **Edges**: 12 3. **Faces**: 6 (2 pairs of identical faces)
Now, let’s think about the effect of cutting off corners:
- Each corner cut off removes one vertex and creates 3 new edges (one for each edge of the
faces that used to meet at the vertex).
### Analysis After Cutting Off Corners When we cut off each corner, we effectively: -
Remove 1 vertex from the original 8 vertices. - Add 3 new edges.
Since we are cutting off all 8 corners of the rectangular prism: - **Total number of edges
added by cutting off corners $^{***}:8 \times 3 = 24$
### Calculation of Final Edge Count Initially, the rectangular prism has 12 edges. After
cutting off the corners, these initial 12 edges plus the additional 24 edges give us:
12 + 24 = 36
Thus, the new figure has \boxed{36}.
Judge:
Solution: 36
Ground truth: 36
Format score: 1.0
Accuracy score: 1.0
Overall score: 1.0
</div>

Leveraging the previous response and the partial solution in Example A.1 helped the model identify the correct structure of the problem: begin with the rectangular prism’s 12 original edges and then account for the effect of cutting off all 8 corners. The earlier incorrect response highlighted that the edge change needed to be reconsidered, while the partial solution directed attention to how each cut modifies the prism. Using these cues, the model correctly determined that each corner cut creates 3 new edges, resulting in $( \tilde { 1 } 2 + 8 \cdot 3 = 3 6 )$ edges.

| Example 3: The question for generating the refined answer consists of the following sections, indicated by their corresponding colors: original question, partial solution, previous response, previous judge feedback, and further instructions. |
| --- |
| System prompt: You are a helpful AI assistant. A conversation takes place between the User and the Assistant. The User asks a question, and the Assistant solves it. Please help me solve this question. Wrap only the final answer in \\boxed{} Question: Each corner of a rectangular prism is cut off. Two (of the eight) cuts are shown. How many edges does the new figure have? This is the (partial) solution without formatting, you can leverage it to check your answer: Think about the original number of edges on a rectangular prism. How does cutting of |
| To find the smallest perfect square larger than 1 with a perfect square number of positive integer factors, we can consider perfect squares of factors of perfect numbers. Here's an explanation: A perfect square number of positive integer factors means that the number of factors of the perfect square is itself a perfect square. |
| We can start by considering the perfect numbers, which are integers equal to the sum of their proper positive factors. Examples include 6 (1 + 2 + 3) and 28 (1 + 2 + 4 + 7 + 14). The smallest relative prime pair (ignoring multiples of 2) that gives a perfect number is (4, 9). When we multiply these, we get a perfect square, 36, which has (1, 4, 9, and 36) perfect factors, all of which are perfect squares. |
| Therefore, the smallest perfect square larger than 1 with a perfect square number of positive integer factors is 36. Feedback for your previous response: Format score: 0.0/1.0 Accuracy score: 0/1.0 Overall score: 0.0/1.0 |
| You should maximize the overall score by improving both the format and accuracy of your answer. Write a new standalone solution to the original question without mentioning the previous responses or feedback. You first think through the reasoning process as an internal monologue. Then, provide your final answer enclosed within \\boxed{}. Please strictly follow the format. |
| Answer: To find the smallest perfect square larger than 1 with a perfect square number of positive integer factors, we can start by considering the prime factorization of perfect squares. A perfect square can be expressed as the product of pairs of prime factors. If we denote a $n = p _ { 1 } ^ { 2 a _ { 1 } ^ { - 1 } } \cdot p _ { 2 } ^ { 2 a _ { 2 } } \cdots p _ { k } ^ { 2 a _ { k } }$ perfect square as are distinct prime numbers andare , where $p _ { i }$ $a _ { i }$ |

In Example A.1, the model uses the judge’s feedback to correct the formatting by placing only the final answer inside \boxed{} and to ensure that the answer is parsed properly. Although some unnecessary reasoning from the earlier response remains, these changes allow the refined response to receive full accuracy and format scores.

## B Theoretical Analysis of Rationale-Guided Learning

For a prompt x, let $R ( x , y )$ denote the verifier reward and $\pi _ { \theta } ( y \mid x )$ the policy likelihood of a complete response. We distinguish π<sub>θ</sub> from the decoding distribution $\rho _ { \theta } ( \cdot \mid x )$ used to generate rollouts. These coincide under ancestral sampling, but need not coincide under temperature scaling or truncation. Sampling and scheduler quantities are defined with respect to $\rho \rho$ , whereas likelihood-based quantities are defined with respect to $\pi _ { \theta }$

At a fixed policy $\theta ,$ sample K unguided responses independently as

$$
Y _ { 1 } , \ldots , Y _ { K } \sim \rho _ { \theta } ( \cdot \mid x ) , \qquad B = ( Y _ { 1 } , \ldots , Y _ { K } ) .
$$

When guidance is applied, $K _ { g }$ additional candidates $\widetilde { Y } _ { 1 } , \ldots , \widetilde { Y } _ { K _ { q } }$ are generated conditional on the unguided group B, the current rationale prefix, and verifier feedback. A candidate is accepted if

$$
R ( x , \widetilde { Y } _ { m } ) > \operatorname* { m a x } _ { 1 \leq j \leq K } R ( x , Y _ { j } ) + \delta , \qquad \delta \geq 0 .\tag{12}
$$

Let A denote the event that at least one guided candidate is accepted, and let $N _ { \mathrm { a c c } }$ denote the number of accepted candidates. For binary rewards, $R \in \{ 0 , 1 \}$ , define the unguided success probability

$$
p = \operatorname* { P r } _ { Y \sim \rho _ { \theta } ( \cdot | x ) } \bigl ( R ( x , Y ) = 1 \bigr ) ,
$$

and the all-failure event $F = \{ R ( x , Y _ { j } ) = 0 , \: \forall j = 1 , \ldots , K \}$ .. When $\rho _ { \theta } = \pi _ { \theta }$ , we write

$$
p _ { \theta } = \operatorname* { P r } _ { Y \sim \pi _ { \theta } ( \cdot | x ) } \bigl ( R ( x , Y ) = 1 \bigr ) ,
$$

and denote the policy conditioned on success by

$$
\pi _ { \theta } ^ { + } ( y \mid x ) = \pi _ { \theta } ( y \mid x , \: R ( x , Y ) = 1 )   .
$$

## B.1 Recovering supervision from failed unguided groups

**Proposition 3** (Guided supervision recovery). Fix x and a policy snapshot. Suppose $R \in \{ 0 , 1 \}$ $0 \leq \delta < 1$ , and $p < 1$ . Conditional on B, suppose the $K _ { g }$ guided candidates are independent and have common success probability $s _ { B }$ . Then

$$
\operatorname* { P r } ( A ) = ( 1 - p ) ^ { K } \mathop { \mathbb { E } } \bigl [ 1 - ( 1 - s _ { B } ) ^ { K _ { g } } \mid F \bigr ] \: ,\tag{13}
$$

$$
\begin{array} { r } { \mathbb { E } [ N _ { \mathrm { a c c } } ] = K _ { g } ( 1 - p ) ^ { K }   \mathbb { E } [ s _ { B } \mid F ] . } \end{array}\tag{14}
$$

$\mathit { I f }   p = 1$ , both quantities are zero.

Proof. If any unguided response succeeds, the right-hand side of the gate in Eq. (12) is at least 1 and no binary-reward candidate can be accepted. On F, the gate threshold is $\delta < 1$ , so a candidate is accepted if and only if it succeeds. Conditional on $B \in { \bar { F } }$ , therefore, $N _ { \mathrm { a c c } } \sim \mathrm { B i n o m i a l } ( K _ { g } , s _ { B } )$ Since $\operatorname* { P r } ( F ) = ( 1 - p ) ^ { K }$ , conditioning on F gives both identities. □

For standard group-centered GRPO with binary reward, an all-failure group has zero within-group reward variance and hence zero reward-advantage vector. The proposition therefore identifies a source of positive supervision precisely on an event on which this GRPO signal vanishes. The following proposition also quantifies how the expected correctness signal shrinks as success becomes rare.

**Proposition 4** (GRPO’s correctness signal vanishes linearly in the pass rate). Assume $\rho _ { \theta }   =   \pi _ { \theta }$ $0 < p < 1$ , and define the summed first-step GRPO score update

$$
\widehat { g } _ { \operatorname { G R P O } } = \sum _ { k = 1 } ^ { K } \widehat { A } _ { k } \nabla _ { \theta } \operatorname { l o g } \pi _ { \theta } ( Y _ { k } \mid x ) ,
$$

where the binary rewards are normalized by their group mean and population standard deviation and $\hat { A } _ { k } = 0$ when the group reward variance is zero. Let M ∼ Binomia $\mathbb { I } ( K , p )$ . Then

$$
\mathbb { E } [ \widehat { g } _ { \operatorname { G R P O } } ] = c _ { K } ( p ) \operatorname { \nabla } \operatorname { l o g } p , \qquad c _ { K } ( p ) = \frac { \mathbb { E } \sqrt { M ( K - M ) } } { 1 - p } \leq K \sqrt { K - 1 } \thinspace p .\tag{15}
$$

In particular $c _ { K } ( p ) = { \cal O } ( p )$ as $p \downarrow 0 ,$ , while the update is exactly zero on the all-failure event, whose probability is $( 1 - p ) ^ { K }$

Proof. Let $\pi _ { \theta } ^ { + }$ and $\pi _ { \theta } ^ { - }$ be the policy conditioned on success and failure, and set $\mu ^ { \pm } \quad = \quad$ $\mathbb { E } _ { \pi _ { \theta } ^ { \pm } } \nabla \log \pi _ { \theta } ( Y \mid x )$ . Conditioned on $\dot { M } = m$ with $0 < m < K$ , a successful sample has normalized advantage $\sqrt { ( K - m ) / m }$ and a failed sample has normalized advantage $- \sqrt { m / ( K - m ) }$ . Therefore

$$
\mathbb { E } [ \widehat { g } _ { \operatorname { G R P O } } \mid M = m ] = \sqrt { m ( K - m ) } ( \mu ^ { + } - \mu ^ { - } ) .
$$

Since $\nabla p   =   p \mu ^ { + }   =   - ( 1   -   p ) \mu ^ { - }$ , we have $\mu ^ { + }   -   \mu ^ { - }   =   \nabla p / [ p ( 1   -   p ) ]$ . Averaging over $M \sim$ Binomial $( K , p )$ gives the equality in Eq. (15). For $1   \leq   m   \leq   K   -   1,   \sqrt{m(K - m)}   \leq   m(K -$ $m ) / \sqrt { K - 1 }$ , while both sides vanish for $m \in \{ 0 , K \}$ . Hence

$$
\mathop { \mathbb { E } } \sqrt { M ( K - M ) } \leq \frac { \mathop { \mathbb { E } } [ M ( K - M ) ] } { \sqrt { K - 1 } } = K \sqrt { K - 1 } \mathop { p ( 1 - p ) } ,
$$

which proves the bound.

**Corollary 5** (Equal response budget). Suppose that, conditional on an all-failure unguided group, the $K _ { g }$ guided candidates are conditionally independent and each succeeds with probability s. Then the probability of discovering at least one successful response using K unguided and $K _ { g }$ guided samples is

$$
\begin{array} { r } { P _ { \mathrm { R G P O } } = 1 - ( 1 - p ) ^ { K } ( 1 - s ) ^ { K _ { g } } . } \end{array}\tag{16}
$$

If the same total budget of $K + K _ { g }$ responses is instead used entirely for unguided sampling, then

$$
P _ { \mathrm { G R P O } } = 1 - ( 1 - p ) ^ { K + K _ { g } } .\tag{17}
$$

For $K _ { g } \geq 1$ ,

$$
P _ { \operatorname { R G P O } } > P _ { \operatorname { G R P O } } \quad \Longleftrightarrow \quad s > p .\tag{18}
$$

Proof. Using Eqs. (16)–(17),

$$
P _ { \operatorname { R G P O } } > P _ { \operatorname { G R P O } } \iff ( 1 - s ) ^ { K _ { g } } < ( 1 - p ) ^ { K _ { g } } .
$$

Since $K _ { g } \geq 1$ , this is equivalent to $s > p .$

**Feedback-dependent proposals.** When $s _ { B }$ varies with the failed group, the exact equal-budget condition is

$$
\mathbb { E } [ ( 1 - s _ { B } ) ^ { K _ { g } } \mid F ] < ( 1 - p ) ^ { K _ { g } } .\tag{19}
$$

Thus, for $K _ { g } > 1$ , the comparison depends on the conditional failure probability of the guided group, rather than only on $\mathbb { E } [ s _ { B } \mid \bar { F } ]$

**General rewards.** For an arbitrary reward and possibly heterogeneous guided proposals, define

$$
a _ { m } ( B ) = \operatorname* { P r } \biggl ( R ( x , \widetilde { Y } _ { m } ) > \operatorname* { m a x } _ { j } R ( x , Y _ { j } ) + \delta \mid B \biggr ) \: .
$$

If the guided candidates are conditionally independent given $B ,$ then

$$
\operatorname* { P r } ( A ) = \mathbb { E } _ { B } \left[ 1 - \prod _ { m = 1 } ^ { K _ { g } } ( 1 - a _ { m } ( B ) ) \right] , \qquad \mathbb { E } [ N _ { \operatorname { a c c } } ] = \mathbb { E } _ { B } \sum _ { m = 1 } ^ { K _ { g } } a _ { m } ( B ) .\tag{20}
$$

The second identity follows by linearity even without candidate independence.

## B.2 Transfer to the original prompt

**Theorem 6** (Binary-reward transfer with target mismatch). Suppose $0 < p _ { \theta } < 1$ . Let $\mu$ be a fixed distribution supported on successful responses, and define

$$
L _ { \mu } ( \theta ) = - \mathbb { E } _ { Y \sim \mu } \operatorname { l o g } \pi _ { \theta } ( Y \mid x ) , \qquad D _ { \theta } = \operatorname { K L } \bigl ( \mu \mathbin \Vert \pi _ { \theta } ^ { + } ( \cdot \mid x ) \bigr ) \: .\tag{21}
$$

For any $\theta _ { 0 } , \theta _ { 1 }$ , let

$$
\Delta L = L _ { \mu } ( \theta _ { 0 } ) - L _ { \mu } ( \theta _ { 1 } ) .
$$

Then

$$
\operatorname { l o g } \frac { p _ { \theta _ { 1 } } } { p _ { \theta _ { 0 } } } = \Delta L + D _ { \theta _ { 1 } } - D _ { \theta _ { 0 } } \geq \Delta L - D _ { \theta _ { 0 } } .\tag{22}
$$

In particular, $p _ { \theta _ { 1 } } > p _ { \theta _ { 0 } }$ whenever $\Delta L > D _ { \theta _ { 0 } } . \; \mathit { I f }   \mu = \pi _ { \theta _ { 0 } } ^ { + } ( \cdot \mid x )$ , any strict decrease in $L _ { \mu }$ implies $p _ { \theta _ { 1 } } > p _ { \theta _ { 0 } }$

Proof. On the support of $\mu ,$

$$
\pi _ { \theta } ( y \mid x ) = p _ { \theta } \: \pi _ { \theta } ^ { + } ( y \mid x ) .
$$

Hence

$$
L _ { \mu } ( \theta ) = - \operatorname { l o g } p _ { \theta } - \mathbb { E } _ { Y \sim \mu } \operatorname { l o g } \pi _ { \theta } ^ { + } ( Y \mid x )\tag{23}
$$

$$
= - \log p _ { \theta } + H ( \mu ) + D _ { \theta } ,\tag{24}
$$

where $H ( \mu ) = - \mathbb { E } _ { Y \sim \mu }$ log $\mu ( Y )$ . Thus

$$
\operatorname { l o g } p _ { \theta } = H ( \mu ) + D _ { \theta } - L _ { \mu } ( \theta ) .
$$

Taking the difference between $\theta _ { 1 }$ and $\theta _ { 0 }$ gives the equality in (22); the inequality follows from $D _ { \theta _ { 1 } } \geq 0$ □

**Proposition 7** (Transfer under nonnegative rewards). Fix a prompt x and let $R ( x , y ) \geq 0 .$ . Define

$$
J _ { x } ( \theta ) = \mathbb { E } _ { Y \sim \pi _ { \theta } ( \cdot | x ) } [ R ( x , Y ) ] ,
$$

and assume $J _ { x } ( \theta _ { i } )   >   0   f o r   i   \in   \{ 0 , 1 \}$ . Let $\mu$ be a fixed distribution such that, for every y in its support,

$$
\pi _ { \theta _ { i } } ( y \mid x ) R ( x , y ) > 0 , \qquad i \in \{ 0 , 1 \} .
$$

Define the reward-weighted response distribution

$$
Q _ { \theta } ^ { R } ( y \mid x ) = \frac { \pi _ { \theta } ( y \mid x ) R ( x , y ) } { J _ { x } ( \theta ) } , \qquad D _ { \theta } ^ { R } = \operatorname { K L } \bigl ( \mu \mathbin \Vert Q _ { \theta } ^ { R } ( \cdot \mid x ) \bigr ) \: .\tag{25}
$$

For

we have

$$
\Delta L = L _ { \mu } ( \theta _ { 0 } ) - L _ { \mu } ( \theta _ { 1 } ) ,
$$

$$
\operatorname { l o g } \frac { J _ { x } ( \theta _ { 1 } ) } { J _ { x } ( \theta _ { 0 } ) } = \Delta L + D _ { \theta _ { 1 } } ^ { R } - D _ { \theta _ { 0 } } ^ { R } \geq \Delta L - D _ { \theta _ { 0 } } ^ { R } .\tag{26}
$$

Proof. Expanding the KL divergence,

$$
D _ { \theta } ^ { R } = \mathbb { E } _ { Y \sim \mu } \left[ \operatorname { l o g } \frac { \mu ( Y ) J _ { x } ( \theta ) } { \pi _ { \theta } ( Y \mid x ) R ( x , Y ) } \right]\tag{27}
$$

$$
= - H ( \mu ) + L _ { \mu } ( \theta ) - \mathbb { E } _ { Y \sim \mu } \operatorname { l o g } R ( x , Y ) + \operatorname { l o g } J _ { x } ( \theta ) .\tag{28}
$$

The first and third terms are independent of θ. Taking the difference between $\theta _ { 1 }$ and $\theta _ { 0 }$ therefore gives the equality in (26). The inequality follows from $D _ { \theta _ { 1 } } ^ { R } \geq 0$ □

**Corollary 8** (Local alignment when the mismatch is small). Let $f _ { \theta } ( y )   =   \nabla _ { \theta }$ log $\pi _ { \theta } ( y \mid x )$ and suppose $\| \dot { f } _ { \theta } ( y ) \| \leq G$ on the supports of µ and $Q _ { \theta } ^ { R }$ . Define $u = \nabla$ log $J _ { x } ( \theta )$ and $v = \mathbb{E}_{Y \sim \mu} \hat{f}_{\theta}(Y) =$ $- \nabla L _ { \mu } ( \hat { \theta } )$ . Then

$$
\| v - u \| \leq G \sqrt { 2 D _ { \theta } ^ { R } } .\tag{29}
$$

In particular, small reward-weighted proposal mismatch makes the auxiliary SFT direction close to the gradient of log expected reward.

Proof. Differentiating $J _ { x }$ gives $u = \mathbb { E } _ { Q _ { \theta } ^ { R } } f _ { \theta }$ . Hence

$$
\| v - u \| \leq 2 G \operatorname { T V } ( \mu , Q _ { \theta } ^ { R } ) \leq G \sqrt { 2 \operatorname { K L } ( \mu \| Q _ { \theta } ^ { R } ) } ,
$$

where the last step is Pinsker’s inequality.

## B.3 Adaptive assistance from unguided competence

With index repeated visits to one prompt by t, let $\mathcal { H } _ { t }$ contain the history before its unguided samples, including the current policy and hint level. Let $p _ { t }$ be its correctness probability under the unguided decoding law, and let $C _ { t }$ indicate at least one correct response among K conditionally independent unguided samples. The scheduler is

$$
g _ { t + 1 } = \operatorname { c l i p } ( g _ { t } + 1 - 2 C _ { t } , 0 , N ) .\tag{30}
$$

**Proposition 9** (Conditional drift of the hint level). For $0 < g _ { t } < N ,$

$$
\mathbb { E } [ g _ { t + 1 } - g _ { t } \mid \mathcal { H } _ { t } ] = 2 ( 1 - p _ { t } ) ^ { K } - 1 .\tag{31}
$$

At $g _ { t } = 0$ the drift equals $( 1 - p _ { t } ) ^ { K }$ , and at $g _ { t } = N \: { i t \: e q u a l s - } [ 1 - ( 1 - p _ { t } ) ^ { K } ]$ . Every positive hint level has negative drift whenever

$$
p _ { t } > p _ { \star } : = 1 - 2 ^ { - 1 / K } .\tag{32}
$$

Proof. The unguided group contains no successful rollout with probability $( 1 - p _ { t } ) ^ { K }$ . For $0 <$ $g _ { t } < N ,$ this event increases $g _ { t }$ by one, while its complement decreases $g _ { t }$ by one, giving (31). The boundary expressions follow from clipping. The threshold $p _ { \star }$ is obtained by solving $\tilde { 2 ( 1   -   p _ { t } ) ^ { K } }   -   1 <$ 0. □

**Corollary 10** (Expected time to remove assistance). Starting from $g _ { 0 } = g ,$ let $T _ { 0 } = \operatorname* { i n f } \{ t \geq 0 : g _ { t } =$ 0}. $\mathit { I f }   p _ { t } \geq \tau > p ,$ ⋆ almost surely for all $t < T _ { 0 }$ , then

$$
\mathbb { E } [ T _ { 0 } \mid \mathcal { H } _ { 0 } ] \leq \frac { g } { 1 - 2 ( 1 - \tau ) ^ { K } } .\tag{33}
$$

Proof. Set

$$
d = 1 - 2 ( 1 - \tau ) ^ { K } > 0 .
$$

By Proposition 9, for all $t < T _ { 0 }$

$$
\mathbb { E } [ g _ { t + 1 } - g _ { t } \mid \mathcal { H } _ { t } ] \leq - d .
$$

Applying this bound to the stopped process gives

$$
0 \leq \mathbb { E } [ g _ { T _ { 0 } \wedge n } \mid \mathcal { H } _ { 0 } ] \leq g - d \mathop { \mathbb { E } } [ T _ { 0 } \wedge n \mid \mathcal { H } _ { 0 } ] .
$$

Letting $n \to \infty$ and using monotone convergence yields (33).

## B.4 Learning time in a two-response model

**Policy and update.** This section analyzes a stylized two-response model intended to isolate the sparse-reward mechanism. Given one prompt with exactly two responses, one correct and one incorrect, the policy is parameterized by a scalar logit $z _ { t }$ with $p _ { t } = \sigma ( z _ { t } )$ . The rollout and likelihood laws coincide. At each visit, we draw

$$
n _ { t } \sim \operatorname { B i n o m i a l } ( K , p _ { t } ) , \qquad K \geq 2 ,
$$

where $n _ { t }$ is the number of correct unguided responses. Sampled advantages and accepted targets are held fixed during one fresh SGD step. For a population-standard-deviation group normalization with stabilizer $\epsilon \geq 0 ,$ define

$$
V _ { K } ( n ) = \frac { n } { K } \left( 1 - \frac { n } { K } \right) , \qquad b _ { K , \epsilon } ( n ) = \left\{ \begin{aligned} { } & { { } \frac { V _ { K } ( n ) } { \sqrt { V _ { K } ( n ) } + \epsilon } , } & { 0 < n < K , } \\ { } & { { } 0 , } & { n \in \{ 0 , K \} . } \\ \end{aligned} \right.\tag{34}
$$

With learning rate $\eta > 0$ , no KL penalty or momentum, and a mean auxiliary loss over accepted responses from the current visit, the scalar update is

$$
z _ { t + 1 } = z _ { t } + \eta \left[ b _ { K , \epsilon } ( n _ { t } ) + \lambda _ { t } \mathbf { 1 } _ { A _ { t } } ( 1 - p _ { t } ) \right] , \qquad \lambda _ { t } \geq \lambda _ { \operatorname* { m i n } } > 0 .\tag{35}
$$

For binary reward and $0 \leq \delta < 1 , A _ { t }$ occurs exactly when $n _ { t } = 0 , g _ { t } > 0 ,$ , and at least one guided response succeeds. We use the scheduler in Eq. (30) with $C_{t} = \mathbf{1} \{ n_{t} > 0 \}$ . Every increment in Eq. (35) is nonnegative, so $p _ { t }$ is nondecreasing in this model.

**Useful-hint condition.** Fix $0   <   p _ { 0 }   <   \tau   <   1$ . There exist a hint level $g _ { * }   \in   \{ 1 , \ldots , N \}$ and a constant $c > 0$ such that, whenever $p _ { t } < \tau$ and $g _ { t } \geq g _ { * }$ , conditional on an all-failure unguided group,

$$
\operatorname* { P r } ( A _ { t } \mid \mathcal { H } _ { t } , \operatorname { a l l - f a i l u r e } ) \geq c .\tag{36}
$$

If the $K _ { g }$ guided candidates are conditionally independent and each succeeds with probability at least $s _ { \mathrm { m i n } } > 0$ , then one may take $c = 1 - ( 1 - s _ { \mathrm { m i n } } ) ^ { K _ { g } }$

No condition is imposed for $g _ { t } < g _ { * }$ . In particular, $g _ { * } = N$ allows the condition to hold only when the full rationale is revealed.

Let

$$
T _ { \tau } = \operatorname* { i n f } \{ t \geq 0 : p _ { t } \geq \tau \} ,
$$

and define

$$
\ell = g _ { * } + 1 , \qquad \beta = ( 1 - \tau ) ^ { K \ell } c , \qquad m = \left\lceil \frac { \operatorname { l o g i t } ( \tau ) - \operatorname { l o g i t } ( p _ { 0 } ) } { \eta \lambda _ { \operatorname* { m i n } } ( 1 - \tau ) } \right\rceil .\tag{37}
$$

**Lemma 11** (Block progress). From any history prior to $T _ { \tau }$ , a block of ℓ consecutive visits contains either an accepted guided response or a visit at which $p _ { t } \geq \tau$ with conditional probability at least $\beta .$

Proof. While $t < T _ { \tau }$ , an unguided group fails with conditional probability at least

$$
f : = ( 1 - \tau ) ^ { K } .
$$

Consider a block in which the target is not reached and no guided response is accepted during its first $g _ { * }$ visits. If all of these unguided groups fail, the scheduler increases the hint level at each visit, so that the next visit has $g _ { t } \geq g _ { * }$ . An additional all-failure group then yields an accepted guided response with conditional probability at least c by Assumption B.4. Hence

$\operatorname* { P r } ( \mathsf { p r o g r e s s \; w i t h i n \; t h e \; b l o c k } \mid \mathcal { H } _ { t } ) \geq f ^ { g _ { * } + 1 } c = \beta .$

□

**Theorem 12** (Rare-success scaling). Under $E q .$ (35) and Assumption B.4,

$$
\mathbb { E } [ T _ { \tau } ] \leq \frac { \ell m } { \beta } ,\tag{38}
$$

$$
\operatorname* { P r } ( T _ { \tau } > \ell n ) \leq \operatorname* { P r } \{ \operatorname { B i n o m i a l } ( n , \beta ) < m \}\tag{39}
$$

$$
\leq \operatorname { e x p } \biggl ( - \frac { ( n \beta - m ) ^ { 2 } } { 2 n \beta } \biggr ) \: , \qquad n \beta > m .
$$

For group-centered GRPO using the same response budget $b = K + K _ { g }$ per visit and no auxiliary update,

$$
\mathbb { E } [ T _ { \tau } ^ { \operatorname { G R P O } } ] \geq \frac { 1 } { 1 - ( 1 - p _ { 0 } ) ^ { b } - p _ { 0 } ^ { b } } \geq \frac { 1 } { b p _ { 0 } } .\tag{40}
$$

Therefore, for fixed K, $K _ { g } , g _ { * } , \tau , \eta , \lambda _ { \operatorname* { m i n } }$ and c,

$$
\mathbb { E } [ T _ { \tau } ] = O \biggl ( \log \frac { 1 } { p _ { 0 } } \biggr )   , \qquad \mathbb { E } [ T _ { \tau } ^ { \mathrm { G R P O } } ] = \Omega \biggl ( \frac { 1 } { p _ { 0 } } \biggr ) \quad \mathit { a s } \: p _ { 0 } \downarrow 0 .\tag{41}
$$

Proof. For $t < T _ { \tau }$ , an accepted guided response increases the logit by at least

$$
d : = \eta \lambda _ { \operatorname* { m i n } } ( 1 - \tau ) ,
$$

while all other terms in Eq. (35) are nonnegative. Thus m accepted responses suffice to increase the logit from logit(p<sub>0</sub>) to logit(τ ).

Partition the visits into blocks of length ℓ. By Lemma 11, before $T _ { \tau }$ each block has conditional probability at least $\beta$ of producing an accepted response or reaching the target. The resulting block indicators stochastically dominate i.i.d. Bernoulli(β) variables. On the event $\{ T _ { \tau } > \ell n \}$ , no block can reach the target, and therefore fewer than m blocks can contain an acceptance. This gives (39). The expectation bound follows by comparison with a negative-binomial random variable with parameters $( m , \beta )$

For GRPO, the policy does not change until the first group containing both a successful and an unsuccessful response. Prior to this event, the success probability remains $p _ { 0 }$ . Its waiting time is geometric with parameter

$$
q = 1 - ( 1 - p _ { 0 } ) ^ { b } - p _ { 0 } ^ { b } .
$$

Since reaching $\tau > p _ { 0 }$ requires at least one nonzero update, $\mathbb { E } [ T _ { \tau } ^ { \mathrm { G R P O } } ] \geq q ^ { - 1 }$ . Moreover, $q \leq b p _ { 0 }$ which gives (40). Finally,

$$
\operatorname { l o g i t } ( \tau ) - \operatorname { l o g i t } ( p _ { 0 } ) = \operatorname { l o g } \frac { 1 } { p _ { 0 } } + O ( 1 ) ,
$$

and hence $m = O ( \log ( 1 / p _ { 0 } ) )$ as $p _ { 0 } \downarrow 0 .$

**Corollary 13** (Time to competence without guidance). Under the conditions of Theorem 12, suppose $\tau > p _ { \star } = 1 - 2 ^ { - 1 / K }$ , and define

$$
T _ { \mathrm { z e r o } } = \operatorname* { i n f } \{ t \geq 0 : p _ { t } \geq \tau , \: g _ { t } = 0 \} .
$$

Then

$$
\mathbb { E } [ T _ { \operatorname { z e r o } } ] \leq \frac { \ell m } { \beta } + \frac { N } { 1 - 2 ( 1 - \tau ) ^ { K } } .\tag{42}
$$

Proof. Equation (35) implies that $p _ { t }$ is nondecreasing, so $p _ { t } \geq \tau$ for all $t \; \geq \; T _ { \tau }$ . Applying Corollary 10 at $T _ { \tau }$ and using $g _ { T _ { \tau } } \leq N$ gives the result. □

## C Experimental Setup

## C.1 Language-Model Experiments

We implement all language-model post-training experiments in verl using the GRPO advantage estimator and vLLM for rollout generation. Training uses a global batch size of 256 prompts. For each prompt, we sample four on-policy responses. Responses are allowed up to 4,096 tokens, while reference hints are truncated to at most 512 tokens. Because guided generation appends additional context to the original problem, we allow a maximum re-prompted sequence length of 6,000 tokens. Prompts longer than the configured 1,024-token input limit are filtered before training rather than silently truncated.

Table 3: Training configuration for the language-model and vision-language-model experiments. We report the optimization and sequence-length settings shared across RGPO and its corresponding baselines.

| Hyperparameter | LM | VLM |
| --- | --- | --- |
| Training epochs | 3 | 3 |
| Batch size | 256 | 512 |
| Rollouts per prompt | 4 | 4 |
| Learning rate | 1 × 10<sup>-6</sup> | 1 × 10<sup>-6</sup> |
| Max. prompt length | 1,024 | 768 |
| Max. response length | 4,096 | 1,024 |
| Max. hint length | 512 | 512 |
| Max. guided prompt length | 6,000 | 2,560 |
| Entropy coefficient | 1 × 10<sup>-3</sup> | 0 |
| KL regularization | None | None |
| Precision | BF16 | BF16 |
| Rollout samples K | 4 + 4 | 4 + 4 |

We optimize the actor with a learning rate of $1 \times 1 0 ^ { - 6 }$ for three epochs. The PPO minibatch size is 256, corresponding to one optimizer minibatch per global training batch, with gradient accumulation through smaller per-GPU microbatches. Training uses bfloat16 parameters, FSDP2 sharding, gradient checkpointing, and fused model kernels. We do not use a KL penalty either in the actor objective or as part of the reward. We use a small entropy coefficient of $1 0 ^ { - 3 }$ for the language-model experiments. Rollouts are generated with tensor-parallel size 1 and four samples per prompt. We use an actor microbatch size of 8 and a rollout log-probability microbatch size of 16 per GPU.

## C.2 Vision-Language Training

The vision-language experiments use the same GRPO/RGPO implementation, with multimodal inputs enabled throughout rollout and optimization. As in the language-model experiments, we disable a learned reward model and use a programmatic verifier to determine response correctness. We use a larger global batch of 512 prompts and sample four responses per prompt. The maximum text prompt length is 768 tokens, the generated response length is 1,024 tokens, and at most 512 tokens of the reference rationale are exposed as guidance. Guided re-prompting is allowed up to 2,560 tokens to accommodate the original multimodal prompt, partial rationale, and refinement instruction. Over-length input prompts are filtered rather than truncated.

The actor is optimized for three epochs with learning rate $1 \times 1 0 ^ { - 6 }$ and PPO minibatch size 512. Training uses FSDP2, bfloat16 precision, gradient checkpointing, and fused kernels. We use neither KL regularization nor an entropy bonus in the vision-language experiments. Rollouts are generated with vLLM using tensor-parallel size 1 and four samples per prompt. Chunked prefill is enabled for the VLM rollout engine. The actor microbatch size is 32 per GPU and the rollout log-probability microbatch size is 64 per GPU.

## C.3 Baselines

**On-policy RLVR.** Our primary on-policy baseline is **GRPO** [7], which estimates advantages by comparing rewards among multiple responses sampled for the same prompt and avoids training a separate value model. We also evaluate **REINFORCE++** [27] in the learning-efficiency experiments. REINFORCE++ is a critic-free REINFORCE variant that uses global advantage normalization together with PPO-style stabilization techniques. Comparing RGPO against both objectives tests whether its gains arise from rationale-guided exploration rather than from a particular underlying RLVR optimizer.

**Off-policy supervision and guided exploration.** We compare against several recent methods that address sparse or uninformative on-policy rewards by introducing external reasoning signals. **LUFFY** [8] mixes off-policy expert reasoning traces with on-policy rollouts and uses policy shaping to control the influence of demonstrations. **CHORD** [17] incorporates expert solutions as a dynamically weighted supervised objective within on-policy RL, gradually balancing imitation and exploration. These methods directly optimize toward externally provided expert trajectories.

A second family instead uses external information to make difficult rollouts more tractable. **GHPO** [9] adaptively adjusts the amount of guidance according to the model’s current ability and combines imitation-oriented learning on difficult examples with RL on more accessible ones. **QuestA** [19] augments difficult questions with partial solutions during RL, effectively reducing their difficulty and increasing the probability of obtaining informative rollouts. **BREAD** [10] introduces short expert prefixes when self-generated trajectories fail and branches new rollouts from these expert-provided intermediate states. **HINT** [11] supplies heuristic guidance to ineffective rollouts while explicitly seeking to keep the guided trajectories close to the current policy. For the additional prompt-format analysis, we also compare with **AHPO** from MM-HELIX [57], which combines adaptive off-policy supervision with online RL.

**Multimodal reasoning baselines.** For controlled multimodal comparisons, we include the supervised reasoning variants from MINT-CoT [43]: **Original Image CoT SFT**, **Bounding-Box CoT SFT**, and **Text-only CoT SFT**. These baselines use the same Qwen2-VL backbone family and directly supervise the model with different forms of multimodal reasoning traces, providing a comparison between rationale supervision and rationale-guided RL. We further report representative open multimodal reasoning systems. **R1-VL** [48] improves multimodal reasoning through StepGRPO with step-wise rule-based rewards; **Open-R1-Multimodal** [49] provides an open implementation of GRPO-style multimodal RL; **Mulberry** [26] constructs explicit multimodal reasoning trajectories using collective Monte Carlo tree search and trains on them with supervised learning; and **MM-Eureka** [50] applies large-scale rule-based reinforcement learning to multimodal reasoning.

Finally, we include strong general-purpose VLMs as reference points: **LLaVA-OneVision-Qwen2-7B-OV** [51], **InternVL2-8B** [52], **InternVL2-8B-MPO** [53], **DeepSeek-VL2** [54], and **Qwen2.5- VL-7B-Instruct** [55]. We report these systems to place RGPO’s multimodal reasoning performance in the broader landscape rather than as strictly matched baselines, since they use different backbones, training corpora, and post-training recipes.

**MM-HELIX experiment.** To examine whether RGPO requires a high-quality expert chain-of-thought, we additionally train Qwen2.5-VL-7B-Instruct on the 24-Points subset of MM-HELIX-100K [57]. MM-HELIX constructs these problems using a deterministic solver and converts intermediate solver states into programmatically generated reasoning traces. In our RGPO experiment, we use only these solver-derived traces as rationale scaffolds; we do not use the longer naturallanguage rationales rewritten by Qwen3-235B. We further consider a feedback-only variant, **RGPO w/o CoT**, in which no solution rationale is provided. Instead, unsuccessful responses are refined using diagnostic feedback from the deterministic 24-Points evaluator, which checks output format, use of the required numbers, arithmetic correctness, and evaluability. This setting tests whether RGPO can benefit from weaker forms of structured guidance that do not require an expert-generated reasoning trajectory.

## C.4 Controlled Simulation Setup

**Synthetic reasoning problems.** Each problem consists of a short sequence of reasoning decisions followed by a final answer. Decision types are shared across problems, so improving the policy on a particular type of decision can transfer to other problems in which the same decision recurs. The simulator contains 40 such decision types and 16 possible actions for each decision. We divide the decision types into 32 easy and 8 hard types. For an easy decision, one or two actions are valid and the policy is initialized to assign substantially higher probability to these actions. Its initial probability of making a valid easy decision is therefore approximately 0.78–0.89. For a hard decision, only one of the 16 actions is valid and the policy is initialized uniformly, giving an initial success probability of 1/16. Easy problems contain two to five easy decisions. Hard problems contain five to seven decisions, four of which are hard. Because a reasoned response is correct only when every decision is valid, obtaining a complete solution to a hard problem by unguided sampling is unlikely at initialization. Hard decision types do not occur in easy problems, preventing the easy subset from implicitly teaching the difficult decisions. We independently sample 512 training problems and 256 held-out test problems for each random seed, with hard problems comprising 25% of both splits.

**Responses and reward.** The policy can either produce a reasoning trajectory or answer the problem directly. In reasoning mode, it samples one action for each decision in the problem, and the response receives reward 1 only if every sampled action is valid. In direct-answer mode, it chooses among 100 possible answers and receives reward 1 only for the gold answer. The initial probability of choosing the direct-answer mode is 0.2; the answer distribution itself is initially uniform. The direct-answer path serves two purposes. First, it provides a weak alternative to multi-step reasoning, analogous to guessing an answer without constructing a valid solution. Second, when the complete reference is revealed, the gold answer becomes visible, allowing us to study whether a method learns to rely on the additional information rather than improving its unguided reasoning policy.

**Reference rationales and hints.** Each problem is paired with a reference rationale containing one recommended action for every reasoning decision. To represent an informative but imperfect rationale, we systematically corrupt the reference for three of the eight hard decision types: whenever one of these types occurs, the reference recommends the same fixed invalid action. The remaining reference steps are correct. The reference can be revealed at three levels, $g \in \{ 0 , 1 , 2 \}$ $\operatorname { A t } g = 0 ,$ no rationale is provided. $\operatorname { A t } g = 1$ , the first half of the reference reasoning trajectory is available, and at $g = 2 ,$ the complete trajectory and final answer are visible. At a revealed reasoning step, the generated trajectory follows the reference action with probability $\rho = 0 . 7 ;$ otherwise, the policy generates the step from its own action distribution. This construction allows guidance to influence generation without completely determining the resulting trajectory.

**Training strategies.** All methods use the same policy, training problems, reward function, and optimization budget as described in Table 4. Training proceeds for three epochs with minibatches of 32 problems, corresponding to 16 parameter updates per epoch. We use plain gradient ascent with learning rate 64 and no KL regularization. Each unguided group contains $K = 4$ responses. **GRPO** uses only the four unguided responses. Advantages are computed by normalizing rewards within each group; when every response receives the same reward, the group contributes no policy-gradient update.

Table 4: Controlled simulation configuration. We construct the environment so that hard problems rarely yield a correct unguided trajectory at initialization, while the reference rationale provides useful but imperfect guidance.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Parameter Value
Decision types 40 total: 32 easy and 8 hard
Actions per decision 16
Problem composition Easy: 2–5 easy decisions; hard: 5–7 decisions with 4 hard decisions
Train / test problems $\dot { 5 1 2 / 2 5 6 } ,$ with 25% hard problems
Reference corruption 3 of the 8 hard decision types have systematically incorrect reference actions
Hint levels $g \in \{ 0 , 1 , 2 \} ;$ : no hint, partial rationale, or full rationale
Hint-following probability $\rho = 0 . 7$
Unguided / guided rollouts $\stackrel { \cdot } { K } = 4   /   K ^ { \prime } = 4$
Initial direct-answer probability 0.2
Acceptance margin $\delta = 0$
Auxiliary-loss weight $\lambda = 1 . 0$
Batch size 32 problems
Training 3 epochs (16 updates per epoch)
Learning rate 64
Evaluation 5 random seeds; all methods evaluated without hints
</div>

**RGPO** begins with the same unguided GRPO update. All problems start with $g = 0$ . After each epoch, the hint level of a problem is increased by one if none of its unguided responses was correct during that epoch and decreased by one otherwise, subject to $0 \leq g \leq 2$ . For a problem with $g > 0$ we sample an additional $K ^ { \prime } = 4$ guided responses. A guided response is retained only if it is correct while all corresponding unguided responses are incorrect. Accepted responses are then optimized under the original problem without the hint. The auxiliary supervised loss is averaged over accepted guided responses in the current minibatch and weighted by $\bar { \lambda } = 1$

We include several variants to isolate how the same reference information is used. **RGPO w/o gate** distills every guided response rather than retaining only verified improvements. **RGPO, full hint always** follows the RGPO procedure but provides the complete reference for every problem throughout training. **RL + SFT(ref)** combines unguided GRPO with supervised learning directly on the reference rationale for every problem, while **RL + SFT(ref) on failure** applies the reference-SFT objective only when all unguided responses for a problem fail. **Hint-conditioned RL** applies an additional GRPO update to responses generated in the adaptively hinted context rather than distilling them under the original problem. Finally, **Full hint** performs GRPO entirely on responses generated with the complete reference available.

All methods are evaluated on the original problems without hints. Thus, performance measures what has transferred to the unguided policy rather than what the model can accomplish while the reference remains available.

$$
p _ { \theta } ( x ) = P ( \mathsf { r e a s o n } ) \prod _ { j = 1 } ^ { L _ { x } } \pi _ { \theta } \big ( A ( k ( x , j ) ) \big ) + P ( \mathsf { d i r e c t } ) \operatorname { s o f t m a x } ( \psi _ { x } ) _ { a _ { x } } ,
$$

where $A ( k )$ denotes the set of valid actions for decision type k and $a _ { x }$ is the gold answer. We report the mean of $p _ { \theta } ( x )$ over a split as accuracy and the mean $\mathbf { o f } - \log p _ { \theta } ( x )$ as negative log-likelihood (NLL). This removes sampling noise from evaluation and makes it possible to examine changes in the policy even when the probability of completing an entire hard problem remains small.

## C.5 Hardware configuration

All experiments were conducted on high-performance machines equipped with Intel Xeon CPUs and NVIDIA GPUs. Specifically, we utilized two machine configurations: (1) INTEL(R) XEON(R) PLATINUM 8592+ with 2.0Ti RAM and H200 SXM 141GB GPUs and (2) Intel(R) Xeon(R) Platinum 8358 CPU @ 2.60GHz with 503Gi RAM and NVIDIA A100 SXM4 80GB GPUs. Although different

GPU types were used to balance workload priorities, we ensured that all comparisons across methods were performed on the same hardware configuration for a given model and dataset to eliminate hardware-induced variability and maintain consistency and fairness in evaluation.

## C.6 Prompt templates

RGPO uses rationales as temporary scaffolds to elicit an improved response. To implement this idea, we design a refinement prompt that conditions the model on three pieces of information: the original problem, a partial solution prefix, and feedback on its previous attempt. The partial solution provides a rationale guide, while the feedback signal indicates whether the previous answer failed due to formatting, accuracy, or both. Importantly, the model is instructed to generate a new standalone solution to the original question, rather than to comment on or revise the previous response. This prevents the model from learning a conversational repair pattern and instead encourages it to internalize the reasoning needed to solve the original task.

```txt
Refinement prompt
{prompt}
This is the (partial) solution without formatting, you can leverage
it to check your answer:
{solution}
Previous response:
{response}
Feedback for your previous response:
Format score: {format_score}/1.0
Accuracy score: {accuracy_score}/1.0
Overall score: {score}/1.0
You should maximize the overall score by improving both the format
and accuracy of your answer.
Write a new standalone solution to the original question without
mentioning the previous responses or feedback. You first think
through the reasoning process as an internal monologue, enclosed
within <think> </think> tags. Then, provide your final answer
enclosed within \boxed{}. Please strictly follow the format.
```

The refinement prompt is shown above. Here, {prompt} denotes the original question, {solution} denotes the currently revealed rationale segment, {response} denotes the model’s previous unguided response, and the feedback fields are obtained from the verifier reward. The instruction explicitly asks the model to maximize both format and accuracy, while enforcing the same answer format used during training and evaluation. This is because we found in practice that the model can sometimes respond with the correct option but in the wrong format due to the long refinement-instruction prompt.

For the language-only experiments, we use the following prompt, closely following [11].

## DAPO’s system prompt

You are a helpful AI assistant. A conversation takes place between the User and the Assistant. The User asks a question, and the Assistant solves it. Please help me solve this question. Wrap only the final answer in \boxed{}.

For training vision-language models, we adopt a concise reasoning format inspired by DeepSeek-R1. The model is instructed to place its reasoning inside &lt;think&gt; and &lt;/think&gt; tags and to wrap the final answer in \boxed{}. Compared with the Mulberry prompt used in MINT-CoT, this format is simpler and imposes fewer structural constraints on the model output. In the appendix, we further analyze how this prompt design affects learning dynamics and final performance.

| Generate an image description based on the question. Then, provide a rationale to analyze the question. |
| --- |
| Next, generate a step-by-step reasoning process to solve the problem. Ensure the steps are |
| logical and concise. Finally, provide a concise summary of the final answer in the following format: The final |
| answer is: xxx. |
| Format your response with the following sections, separated by ###: ### Image Description: |
| ### Rationales: |
| ### Let's think step by step. |
| ### Step 1: ### Step 2: |
| . |
| ### The final answer is: |

## DeepSeek-R1’s system prompt

You first think through the reasoning process as an internal monologue, enclosed within &lt;think&gt; &lt;/think&gt; tags. Then, provide your final answer enclosed within \boxed{}.

This prompt is more concise and straightforward than the Mulberry-style prompt used in the MINT-CoT dataset, which decomposes the response into multiple explicit sections, including image description, rationale, step-by-step reasoning, and final answer. While such a structured format may encourage detailed multimodal reasoning, it also imposes a more complex output schema.

## Mulberry’s system prompt

## D Additional experimental results

## D.1 Controlled Simulation

Figure 6 shows both no-hint accuracy and NLL on the complete training and test sets and separately on easy and hard problems. GRPO rapidly learns the easy subset, reaching 99.1% test accuracy, but remains at 0.0% on hard problems after three epochs. The NLL curves in Figure 6 make the underlying behavior more visible. Once direct answering is suppressed, solving a hard problem requires producing all four difficult decisions correctly in the same trajectory. Almost all hardproblem groups therefore contain only failures, yielding no relative reward signal for GRPO. The easy decisions continue to improve, but the hard decisions remain close to their initialization. Hintconditioned RL receives more information than GRPO, but transfers it inefficiently in this short training horizon. Its hard-problem NLL decreases even though final hard accuracy remains only 0.4%, indicating that the policy is beginning to improve individual decisions without yet assigning enough probability to a completely correct multi-step trajectory.

![](images/page_32_chart_3.jpg)

Figure 6: Full learning dynamics in the controlled simulation. Accuracy without hints and corresponding negative log-likelihood on training and held-out problems, shown for all, hard, and easy examples. Curves report mean ± s.e. over five seeds. All methods are evaluated on the original problems without access to the reference rationale.

Both reference-SFT variants reach 12.8% hard test accuracy. Their improvement over GRPO comes from directly supervising the difficult decisions for which the reference is correct. However, the same objective repeatedly reinforces an invalid action for the three hard decision types whose references are systematically corrupted. Problems involving these decisions therefore remain unsolved. The same behavior appears in **RGPO w/o gate**. Although its guided trajectories are generated by the policy rather than copied directly from the reference, removing the verifier-based acceptance criterion allows incorrect guided responses to enter the supervised objective. Its hard test accuracy consequently matches the reference-SFT baselines at 12.8%. This comparison isolates the role of verification: guidance is useful only when the resulting trajectory is checked before it becomes a training target.

Table 5 reports the corresponding final accuracies after three epochs. The **Full hint** baseline illustrates a different failure mode. Because the complete reference exposes the gold answer, the policy can obtain perfect reward in the guided context by relying on that information. When the reference is removed for evaluation, however, accuracy falls to 1%, exactly the chance rate of selecting among 100 answers. A related effect appears for **RGPO, full hint always**. Distilling full-hint responses allows the policy to fit many of the training answers, reaching 71.2% accuracy on hard training problems, but this behavior does not transfer to held-out problems: hard test accuracy remains at 1%. Thus, high reward under guidance does not by itself imply that the policy has learned a reasoning strategy that can be executed from the original input.

Table 5: Final no-hint accuracy (%) in the controlled simulation after three training epochs. Values are mean ± standard deviation over five seeds. The hard test split is the primary diagnostic: it contains problems for which successful unguided reasoning trajectories are initially extremely unlikely.

| Method | Test | Test (hard) | Test (easy) | Train (hard) |
| --- | --- | --- | --- | --- |
| GRPO | 74.2 ± 1.5 | 0.0 ± 0.0 | 99.1 ± 0.1 | 0.0 ± 0.0 |
| Full hint | 1.0 ± 0.0 | 1.0 ± 0.0 | 1.0 ± 0.0 | 1.0 ± 0.0 |
| Hint-conditioned RL | 74.4 ± 1.4 | 0.4 ± 0.8 | 99.3 ± 0.1 | 0.4 ± 0.9 |
| RL + SFT(ref) | 77.9 ± 0.7 | 12.8 ± 5.6 | 99.7 ± 0.0 | 18.7 ± 1.6 |
| RL + SFT(ref) on failure | 77.8 ± 0.8 | 12.8 ± 5.6 | 99.6 ± 0.1 | 18.7 ± 1.6 |
| RGPO w/o gate | 77.8 ± 0.8 | 12.8 ± 5.6 | 99.5 ± 0.1 | 18.7 ± 1.6 |
| RGPO, full hint always | 1.0 ± 0.0 | 1.0 ± 0.0 | 1.0 ± 0.0 | 71.2 ± 0.5 |
| RGPO | 99.4 ± 0.1 | 99.5 ± 0.2 | 99.3 ± 0.1 | 99.5 ± 0.1 |

RGPO behaves differently because the rationale determines where the policy searches, but not which trajectory is ultimately trusted. A guided response contributes to the auxiliary objective only when it passes the verifier and improves over all unguided responses for the same problem. The accepted response is then optimized under the original problem without the rationale. This produces a rapid change in the hard-problem learning dynamics. Once a verified guided trajectory improves one of the difficult decision types, that improvement transfers to other problems containing the same type. These problems in turn become more likely to produce successful unguided rollouts, allowing the ordinary RL objective to begin contributing useful signal. After three epochs, RGPO reaches 99.5% hard test accuracy and 99.4% overall test accuracy while retaining 99.3% performance on easy problems.

## D.2 Fine-Grained Benchmark Results

Figure 7 presents a category-level comparison of the base model, GRPO, and RGPO on MathVista. RGPO achieves the highest overall accuracy, improving from 36.7 for the base model and 39.6 for

![](images/page_33_chart_6.jpg)

Figure 7: Category-wise performance comparison of Qwen2-VL-2B on MathVista. We compare the base model, GRPO, and RGPO across different mathematical reasoning categories. RGPO achieves the best overall accuracy and consistently improves over both the base model and GRPO on most categories, with the largest gain observed on textbook question answering.

GRPO to 40.7. The gains are consistent across several reasoning categories, including geometry reasoning, algebraic reasoning, geometry problem solving, and textbook question answering. The improvement is especially pronounced on textbook question answering, where RGPO reaches 53.2, outperforming GRPO by 6.4 points and the base model by 8.0 points.

This suggests that rationale-guided refinement is particularly helpful for problems requiring structured interpretation and multi-step reasoning. On statistical reasoning, all methods achieve perfect accuracy, while on arithmetic reasoning both GRPO and RGPO improve over the base model. Overall, these results show that RGPO provides a stronger optimization signal than standard RLVR-style training, leading to better no-hint reasoning performance across most MathVista categories.

![](images/page_34_chart_2.jpg)

Figure 8: Category-wise performance comparison of Qwen2-VL-2B on MMStar: We compare the base model, GRPO, and RGPO across the mathematical reasoning categories in MMStar. RGPO achieves the highest overall accuracy and improves over both baselines on geometry and numeric commonsense/calculation tasks, while matching GRPO on statistical reasoning.

Figure 8 reports the category-wise performance of the base model, GRPO, and RGPO on MMStar. RGPO achieves the best overall accuracy, improving from 36.8 for the base model and 41.2 for GRPO to 45.2. The largest gain appears in geometry, where RGPO reaches 34.5, outperforming GRPO by 7.8 points and the base model by 10.4 points. RGPO also improves numeric commonsense and calculation accuracy to 58.3, compared with 56.2 for GRPO and 50.0 for the base model. On statistical reasoning, RGPO matches GRPO at 52.3, with both methods outperforming the base model. These results show that RGPO provides consistent benefits on MMStar, especially for visually grounded and calculation-heavy reasoning tasks where rationale-guided refinement can help convert failed attempts into more informative training signals.

## D.3 Dynamics of Adaptive Rationale Guidance

Figure 9 illustrates how RGPO adaptively controls the use of rationale guidance during training. In the first epoch, no hints are provided, allowing the algorithm to estimate the model’s unguided problem-solving ability. Once rationale-guided refinement is activated in the second epoch, the non-empty hint fraction rises to around 20%, indicating that only a minority of examples require scaffolded assistance. By the third epoch, this fraction drops to roughly 15%, suggesting that many examples that previously required guidance can now be solved without hints. This behavior supports the central design of RGPO: rationales are not used as always-on supervision, but as temporary scaffolds for difficult examples. As training progresses, the model becomes less dependent on external rationale guidance, making full-solution exposure for every sample unnecessary.

![](images/page_35_image_0.jpg)

![](images/page_35_chart_1.jpg)

Figure 9: Fraction of training examples receiving rationale guidance: The hint rate remains zero during the probing epoch, rises when RGPO begins guided refinement, and decreases as the model learns to solve more examples independently.

## D.4 Beyond Expert Rationale Scaffolds

The experiments above use reference solutions as a convenient source of rationale scaffolds. We next ask whether RGPO fundamentally depends on such expert-written reasoning traces. To separate the benefit of scaffolding from the quality of the rationale source, we evaluate RGPO on the 24-Points task from MM-HELIX [57], where guidance can be obtained directly from the underlying programmatic solver. Samples from this dataset are visually presented in Figure 10.

![](images/page_35_image_5.jpg)

Figure 10: Representative 24-Points examples used in our MM-HELIX experiment. Each problem presents four numbers and requires constructing an arithmetic expression that uses every number exactly once and evaluates to 24.

For **RGPO-7B**, we use the mechanical solver traces provided by the MM-HELIX data-generation pipeline as rationale scaffolds. These traces encode valid intermediate reasoning states but are substantially shorter and less natural than the Qwen3-235B-rewritten trajectories used by MM-HELIX-7B. We therefore deliberately give RGPO the less polished source of supervision rather than the expert-rewritten chain-of-thought. We also evaluate **RGPO-7B w/o CoT**, which removes the solution trace entirely. When an unguided response fails, this variant receives only diagnostic feedback from the deterministic task verifier and uses that feedback to refine its response.

Table 6: Programmatic feedback used by RGPO-7B (w/o CoT). The judge supplies diagnostic information about the model’s current attempt without revealing a correct solution. The example uses the input numbers [2, 5, 10, 12].

| # | Error category | Trigger condition | Feedback returned to the model (example, numbers [2, 5, 10, 12]) |
| --- | --- | --- | --- |
| 1 | format | No expression / No arithmetic operator found in the extracted answer | "No arithmetic expression was found in your answer. Combine [2, 5, 10, 12], using each number exactly once, with +, -, ×, ÷ and parentheses to make 24 |
|  | 2 Number-usage (missing) | Used numbers ≠ given numbers (multiset) | "Number-usage error: you did not use 2. You must use each of [2, 5, 10, 12] exactly once and use no other numbers." |
| 3 | Number-usage (wrong count / diagnosis extra) | Same, with per-number | "you used 2 2x but only 1 is available; you used 9, which is not one of the given numbers." |
| 4 | too small | Wrong value Correct numbers, result &lt; 24 | "You used the right numbers, but your expression (12 − 10) × 5 + 2 equals 12, which is 12 short of 24 — make the result larger." |
|  | 5 Wrong value — too large | Correct numbers, result > 24 | ".. . equals 48, which is 24 above 24 — make the result smaller." |
| 6 | Division by zero 7 Unevaluable | Expression divides by zero Malformed / invalid | "Your expression divides by zero. Rearrange it so that no division by zero occurs. .. "Your expression could not be evaluated. Use only [2, |
|  |  | characters / unbalanced parens | 5, 10, 12] with +, -, ×, ÷ and balanced parentheses, and nothing else." |
|  | 8 Correct | Right numbers and value = 24 | "Correct — your expression equals 24 using each of [2, 5, 10, 12] exactly once." |

We further remove solution rationales entirely in **RGPO-7B (w/o CoT)**. In this setting, failed responses receive only diagnostic feedback from the deterministic task judge. The judge does not reveal a correct expression or a solution trajectory. Instead, it identifies why the current attempt fails, and the policy uses this feedback to generate a revised candidate response. As in standard RGPO, the resulting candidate must satisfy the task verifier before it can provide a learning signal. For 24-Points, the judge first extracts and normalizes the arithmetic expression in the model response and then applies a deterministic sequence of checks. Rather than returning only a binary correctness signal, it produces a short diagnosis of the first detected failure. Table 6 summarizes the feedback used by RGPO-7B (w/o CoT). This feedback is intentionally weaker than a solution rationale. For example, when an expression evaluates to 12, the judge tells the model that the result is 12 below the target and should be increased; it does not specify which operation to change or provide a correct expression. Similarly, number-usage errors identify the violated constraint without suggesting a solution. The refinement step must therefore remain policy-generated.

Table 7: RGPO without expert solution rationales on the MM-HELIX 24-Points task. RGPO-7B uses only programmatically generated solver traces, whereas RGPO-7B (w/o CoT) receives no solution rationale and refines failed attempts using only deterministic verifier feedback.

| Model | Accuracy | Response length |
| --- | --- | --- |
| Qwen2.5-VL-32B-Instruct | 36.67 | 2226.5 |
| WeThink-7B | 16.67 | 3054.0 |
| VLAA-Thinker-7B | 10.00 | 3431.1 |
| Llama-3.2-11B-Vision | 3.33 | 1349.7 |
| MM-HELIX-7B | 33.33 | 12667.1 |
| RGPO-7B | 40.00 | 9584.9 |
| RGPO-7B (w/o CoT) | 36.67 | 10592.8 |

Despite receiving no expert-written rationale, RGPO-7B achieves the highest accuracy in this comparison at 40.00% (Table 7) using only the mechanical solver traces, outperforming MM-HELIX-7B (33.33%). More strikingly, **RGPO-7B (w/o CoT) reaches** 36.67% **without any solution rationale**, outperforming MM-HELIX-7B and matching the substantially larger Qwen2.5-VL-32B-Instruct model in this evaluation. These results suggest that the useful abstraction in RGPO is broader than rationale-prefix supervision. What the refinement stage requires is a scaffold that makes an improved trajectory easier to discover; that scaffold can be a partial solution, a mechanically generated trace, or structured feedback describing why the current attempt failed. The final training signal still comes from the policy’s own verifier-approved response rather than from directly imitating the guidance source.

## D.5 Effect of Prompt Format

In Figure 11, we show that prompt format has a significant effect on both optimization and efficiency. The Mulberry-style prompt requires image descriptions, rationales, step-by-step sections, additional delimiters, and line breaks, produces much longer responses throughout training, typically around 380–400 tokens. Despite this higher generation cost, its reward remains nearly flat, suggesting that the complex output schema makes the format difficult to learn and does not translate into better task performance without additional supervision (e.g. from SFT loss in the AHPO baseline in the main paper). In contrast, the DeepSeek-R1-style prompt shows a clear reward increase after training begins to improve, while its response length drops sharply to below 100 tokens, indicating that the model learns a more concise and effective reasoning format. This reduction in response length also lowers the runtime per step, making training more efficient. These results motivate our use of the simpler DeepSeek-R1-style prompt: it reduces formatting burden, avoids unnecessary verbosity, and enables more stable learning without requiring extra supervised fine-tuning to enforce the response structure.

![](images/page_37_chart_5.jpg)

![](images/page_37_chart_6.jpg)

![](images/page_37_chart_7.jpg)

Figure 11: Effect of prompt format on training dynamics and efficiency. We compare the Mulberry-style structured prompt with the simpler DeepSeek-R1-style prompt in terms of reward, response length, and runtime per training step. The DeepSeek-R1-style prompt leads to substantially better learning while producing shorter responses and reducing training time.

## D.6 Robustness to Rationale Quality

Figure 12 evaluates whether training with rationale guidance leads to improved no-hint performance or merely teaches the model to rely on hints. On the left, both methods are evaluated with the correct CoT appended to the question as a rationale hint. The full-hint baseline achieves the highest accuracy, 95.2, slightly outperforming RGPO at 93.8, which is expected because the baseline is optimized to maximally exploit the provided hint. However, this advantage disappears in the original no-hint setting, where RGPO improves over the full-hint baseline from 33.6 to 38.4. The difference becomes more pronounced under noisy hints, where the CoT is shuffled and appended with an instruction that the model may use it if helpful. In this setting, the full-hint baseline drops to 20.4, suggesting that it tends to trust and follow the misleading rationale rather than solve the problem independently. RGPO achieves a higher score of 25.5, indicating better resistance to corrupted guidance. These results support the motivation of RGPO: rationales should serve as temporary scaffolds during training, not as permanent dependencies.

![](images/page_38_chart_2.jpg)

Figure 12: Robustness to helpful and noisy rationale hints on MMMath: We compare RGPO with a full-hint baseline under three evaluation settings: correct rationale hints, the original no-hint benchmark, and shuffled noisy hints. While the full-hint baseline performs slightly better when the correct CoT is provided, RGPO achieves higher accuracy in the original and noisy-hint settings, indicating stronger robustness and less dependence on external rationales.

By selectively using hints only after failure and optimizing for refined solutions, RGPO improves no-hint reasoning while reducing over-reliance on potentially noisy rationales from MMMath [61]. This aligns with recent concerns about over-privileging where they can leak rationales and degrade validation performance, while trained models may overuse unnecessary rationales [62, 63]. Always exposing a full or noisy CoT creates a similar shortcut, encouraging the model to rely on the rationale rather than solve independently. RGPO mitigates this risk by providing hints only after unguided failure, verifier-filtering guided outputs, and distilling accepted responses back to the no-hint prompt.

## D.7 Qualitative Analysis

We provide qualitative examples comparing the responses generated by the base model, GRPO, and RGPO in Figure 13 and Figure 14. Compared with the base model, GRPO and RGPO often yield more focused reasoning processes. Moreover, by using rationales as temporary scaffolds, RGPO is able to identify the relevant solution path and answer questions more concisely.

![](images/page_39_image_0.jpg)

Figure 13: Qualitative comparison of model responses: Example outputs from the base model, GRPO, and RGPO.

<table><tr><td colspan="2">Question:</td><td colspan="2">As shown in the figure, AB is the diameter of ®O, point D is on the extended line of AB, passing point D is the tangent of ©O, and the tangent point is C, if ZA = 25.0, then ∠D = () Choices:</td></tr><tr><td colspan="2"></td><td>(A) 25° (B) 40° (©) 50° (D) 65° Base model:</td><td>&lt;think&gt; To solve this problem, we need to find the measure of ∠D. We know that AB is the diameter of the circle, so, ∠ACB is a right</td></tr><tr><td colspan="3"><img src="images/page_40_table_image_0_1.jpg"/></td><td>angle (90°). Since CD is a tangent to the circle, ∠D is an inscribed angle that subtends the same arc as ∠ACB. Therefore, ∠D = 1/2 ∠ÅCB. We can use the given angle ∠A = 25° to find ∠D. &lt;/think&gt; &lt;answer&gt; C &lt;/answer&gt; &lt;think&gt; To find ∠D, we need to use the properties of tangents and the fact that AB is the diameter of the circle. Since AB is the diameter, ACB is a</td></tr><tr><td colspan="3">Correct answer: B RGPO:</td><td>right angle (90°). Given that ∠A = 25°, we can find ∠ACB by subtracting ZA from 90°. Then, we can use the fact that the sum of angles in a triangle is 180° to find ∠D. &lt;/think&gt; \boxed{C} &lt;think&gt; To find ∠D, we need to use the properties of tangents and the fact that AB is the diameter of the circle. Since AB is the diameter, ACB is a right angle (90°). Given that ∠A = 25°, we can find ∠ACB by subtracting</td></tr><tr><td colspan="3">unsae Pdod   es  o s  e er   er t   i. unue as oa e at ed Sr og Sssa 0 2 res tpohe 02 200 0 8 0 2 80 Per %) re</td><td>ZA from 90°. Then, we can use the fact that the sum of angles in a triangle is 180° to find ∠D. &lt;/think&gt; \boxed{B} In which of the following value ranges of λ2 does the percentage of Attack Effectiveness begin to be lower than that of Diversity?</td></tr></table>

Figure 14: Qualitative comparison of model responses: Example outputs from the base model, GRPO, and RGPO.

![](images/page_41_image_0.jpg)

Figure 15: Qualitative comparison of model responses: Example outputs from the base model, GRPO, and RGPO.

## E Limitations

In its standard form, RGPO assumes a reference rationale or another informative guidance source, and its effectiveness depends on the quality and granularity of that guidance. The feedback-only MM-HELIX variant relaxes the need for a solution rationale, but requires task-specific diagnostic verifier feedback. If the revealed prefix contains too much answer-specific information, the method may encourage shortcut learning or memorization rather than transferable reasoning; if it contains too little or is stylistically far from the model’s own reasoning distribution, it may fail to rescue hard examples from sparse-reward collapse. Moreover, the reward-gated acceptance rule only guarantees improvement under the available verifier, not genuine reasoning quality, so RGPO can still inherit verifier bias, reward hacking, or spurious formatting gains. The adaptive schedule also introduces additional compute from guided rollouts and auxiliary SFT updates, making the method more expensive than a single-pass PPO or GRPO baseline. However, we keep the number of rollouts per prompt the same as in the GRPO baseline to ensure a fair comparison.

## F Broader Impacts

RGPO aims to make reasoning-oriented post-training more sample-efficient by using reference rationales as adaptive training-time scaffolds, which may help smaller language and vision-language models learn from sparse verifiable rewards without relying as heavily on large teacher models, rejection sampling, or fully formatted supervised traces; this could benefit education, scientific analysis, software assistance, mathematical problem solving, and multimodal question answering. However, stronger reasoning ability is inherently dual-use: the same improvements that help benign problem solving may also assist harmful planning, automated persuasion, misinformation generation, cyber misuse, or other strategic tasks. RGPO also improves verifier reward rather than guaranteeing faithful reasoning, so generated rationales may remain incomplete, misleading, or optimized for the reward function rather than for truth, especially when verifiers or reference solutions contain biases, shortcuts, or annotation artifacts. These risks suggest that RGPO should be paired with careful verifier design, dataset auditing, robustness and out-of-distribution evaluation, and appropriate deployment safeguards for high-capability models. The method also adds compute overhead through guided rollouts and auxiliary distillation, although this cost may be offset in some settings if adaptive hinting improves sample efficiency or enables smaller models to reach competitive reasoning performance.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: Sections 1 and 5 describe the proposed adaptive rationale-guided policy optimization method and its language-only and vision-language experiments. The main claims correspond to the reported results, with qualifications discussed in Appendix E.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: Appendix E discusses dependence on the availability and quality of guidance, possible shortcut learning and verifier bias, and the extra compute cost of guided rollouts and distillation.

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

Justification: Section 4.4 states Proposition 1 and Theorem 2 under stated modeling conditions, and Appendix B provides detailed assumptions, formal propositions, lemmas, theorems, and proofs. These are conditional analyses rather than unconditional guarantees for all language-model training settings.

Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: The experimental section specifies the base models, detailed setups. Full hyperparameters, prompt templates, and the implementation are described in the appendix and Github repository.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• If the paper includes experiments, a [No] answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

• If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

• While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: Our implementation is available at [https://github.com/VietHoang1512/rgpo](https://github.com/VietHoang1512/rgpo).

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

Answer:[Yes]

Justification: Section 5 describes the language-only and vision-language settings, base models, baselines, and evaluation protocol. Full hyperparameters, prompt templates, and the implementation are described in the appendix and Github repository.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [No]

Justification: Due to the high computational cost of RL training for language and visionlanguage reasoning models, we follow common practice in closely related work and report single-run results for each main setting. To reduce the risk of overstating results, we do not extensively tune hyperparameters beyond the reported configurations, and we present the results as empirical evidence under these fixed settings rather than as statistically conclusive estimates.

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

Answer: [Yes]

Justification: The paper reports the GPU type, number of GPUs, approximate wall-clock time, model sizes, and total compute budget used for our experiments.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

## Answer:[Yes]

Justification: The work uses public models, public or standard reasoning benchmarks, and automatic verifiable rewards, and does not involve private user data, deception, or humansubject experiments. The paper discusses potential misuse and limitations of improving reasoning-capable models.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The broader impact discussion notes that improved reasoning training may benefit education, scientific problem solving, software assistance, and multimodal decision support. It also acknowledges that stronger reasoning models may increase misuse risks, including more capable automated persuasion, code generation for harmful purposes, or overreliance on incorrect reasoning traces.

## Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: The paper does not release a new pretrained foundation model, image generator, or scraped dataset. If model checkpoints are released later, they will inherit the usage restrictions and safety policies of the corresponding base models and will be accompanied by documentation describing intended use and limitations.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: The paper cites the original creators of the base models and the benchmark or experimental setups used in our experiments. The appendix lists the model versions, dataset sources, and licenses or terms of use where available.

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

Answer: [N/A]

Justification: The paper introduces a training method rather than a new dataset, benchmark, or released model asset. Any generated rollouts used during training are internal experimental artifacts and are not presented as a new public dataset in this submission.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing, human annotation, user studies, or research with human subjects. All evaluations are based on existing benchmarks and automatic verifiable rewards.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper does not involve human subjects research, so IRB or equivalent approval is not applicable. No participants were recruited, compensated, observed, or surveyed.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [Yes]

Justification: LLMs and vision-language models are the core objects being trained and evaluated in this work, and the method uses model-generated rollouts, guided revisions, and reward-gated distillation as central components. The paper describes these uses in Section 5.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.