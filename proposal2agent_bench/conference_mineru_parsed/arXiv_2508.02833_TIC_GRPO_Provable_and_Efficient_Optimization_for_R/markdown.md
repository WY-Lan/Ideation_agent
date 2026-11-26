# TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback

**Lei Pang** Peking University Beijing, China

**Jun Luo** The Ohio State University Columbus, USA

**Ruinan Jin**<sup>∗</sup> Mohamed bin Zayed University of Artificial Intelligence Abu Dhabi, UAE jinruinan3@gmail.com

## Abstract

Group Relative Policy Optimization (GRPO) trains language models without a value critic using rewards centered within sampled response groups. We study how importance weighting, clipping, and length normalization affect its stochastic updates and propose Trajectory-level Importance-Corrected GRPO (TIC-GRPO), combining an upper importance-ratio cap with a full-trajectory likelihood ratio. Under common maximum-length normalization, a trajectory change of measure gives a score second moment proportional to the response horizon. We propagate this estimate through the actual empirical baseline and all inner updates. With separately optimized constant steps, the sampling term in TIC’s stationarity bound has a linear horizon coefficient, versus order three halves for token-level GRPO<sub>2</sub>. Matching upper and lower bounds separate the capped methods’ worst-case response-level variances by a factor T. The bounds track prompt count, response-group size, vocabulary size, reward scale, and score regularity; per-response-normalized GRPO also retains a length-covariance term. Experiments at two Qwen3 scales on four reasoning and coding benchmarks evaluate both mechanisms in sampled-tokennormalized training.

## 1 Introduction

Reinforcement learning from human feedback (RLHF) aligns language-model outputs with task rewards and human preferences [Zhu et al., 2023, Bai et al., 2022]. Standard actor–critic Proximal Policy Optimization (PPO) [Schulman et al., 2017] uses a value critic; Group Relative Policy Optimization (GRPO) [Shao et al., 2024] constructs advantages from same-prompt response comparisons, enabling critic-free optimization of reasoning models.

Long responses sampled from an earlier policy make the update’s stochastic structure important. Usual GRPO clipping can retain large upward importance ratios on negative-advantage samples. Capping controls this contribution, but clipped token scores generally have nonzero conditional means under the sampling policy. A full-trajectory likelihood ratio changes the entire response law, allowing the raw trajectory-score martingale to control the second moment.

We propose TIC-GRPO, which combines up-only clipping with trajectory-level importance correction and retains empirical group advantages. Its theoretical update uses the maximum response length T as a deterministic denominator. GRPO<sub>2</sub> provides a token-level comparator with the same upper cap and denominator. For both methods, the analysis retains the empirical baseline and the dependence of the reward on the entire response.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author. Most of this work was completed while Ruinan Jin was affiliated with Shugu Yuntai Technology Co., Ltd.</span></small>

The trajectory likelihood ratio transfers the TIC score second moment to the current policy, where the trajectory-score martingale gives a factor proportional to $T .$ Direct Cauchy–Schwarz across the capped token scores gives a factor proportional to $T ^ { 2 }$ for $\mathrm{GRPO_{2}}$ . Our block ascent argument preserves this difference through separate step-size optimization and includes every inner iterate. With fixed reward scale, <u>score regularity, cap, an</u>d vocabulary size, the resulting TIC bound is $\mathcal { O } ( T / ( N - 1 ) ) + \mathcal { O } ( T \sqrt { ( B ^ { - 1 } + | G | ^ { - 1 } ) / ( N - 1 ) } )$ . The corresponding token-level bound has $T ^ { 3 / 2 }$ in place of T in its square-root term. For original GRPO, normalization by each response’s own length introduces an individual-length variance term without an explicit $1 / | \dot { G } |$ factor.

**Contributions.** We establish matching horizon orders for the response-level variance upper and lower bounds of $\mathrm{GRPO_{2}}$ and TIC-GRPO, and an upper-tail instance with growing variance for original GRPO. We connect score moments of the actual empirical-baseline updates to averaged stationarity, accounting for clipping tails and all inner iterates under the specified conditional sampling protocol. We compare TIC-GRPO with DAPO-style GRPO [Yu et al., 2025] and GSPO [Zheng et al., 2025]. GSPO uses a length-normalized sequence importance ratio; TIC-GRPO uses the full trajectory ratio with an upper cap. Section 4.6 explains how these differences yield TIC-GRPO’s moment-control advantage and compares their empirical update magnitudes. Experiments on Qwen3-1.7B and Qwen3-8B show improved scores on four mathematical-reasoning and coding benchmarks; ablations evaluate both algorithmic components.

**Related work.** Analyses of vanilla policy gradients establish sample-complexity guarantees under moment conditions [Yuan et al., 2022] and study convergence to stationary and locally optimal policies [Zhang et al., 2020]. PPO-Clip theory includes stationary-point convergence with potentially unbounded score functions [Jin et al., 2024a] and global convergence for deterministic, divergenceregularized algorithms with softmax policies [Dai et al., 2025b]. Heavy-tailed policy search relates stationarity and metastability to the policy’s tail behavior [Bedi et al., 2024]. Related adaptiveoptimization analyses study Adam [Kingma and Ba, 2014], establishing tight iteration-complexity bounds under smoothness and bounded variance [Wang et al., 2023] and convergence under moment conditions used for stochastic gradient descent [Jin et al., 2024b].

Research on language-model post-training examines alignment faking [Greenblatt et al., 2024], adaptive batch-wise sample scheduling for Direct Preference Optimization [Huang et al., 2025], and reward models that use evolving policy representations [Huang et al., 2026b]. Reasoning efficiency is addressed through sampling that exploits implicit stopping signals [Huang et al., 2026a] and hierarchical reinforcement learning that learns sampling temperatures from hidden states [Zhou et al., 2026]. Model efficiency is also studied through retraining-free expert pruning and neuron recombination in sparse mixture-of-experts language models [Zhou et al., 2025]. For group-relative methods, related analyses study advantage-estimation bias conditional on groups with mixed rewards [Yang et al., 2026], while work on diversity preservation in reinforcement learning with verifiable rewards investigates the divergence used for regularization [Li et al., 2025].

Applications include dual-clip PPO for complex control in multiplayer online battle arena games [Ye et al., 2020], PPO with self-generated rewards for Chinese spelling correction [Lin et al., 2026], and medical visual reasoning optimized with dual-stream GRPO [Zhu et al., 2025a]. Heterogeneous agents can share verified rollouts during training and act independently at inference [Zhang et al., 2026]. Multimodal modeling also develops dual implicit semantic and spatial memory for visionlanguage navigation [Zeng et al., 2025b], visual spatio-temporal chains of thought for autonomous driving [Zeng et al., 2025a], and language-guided prototype modulation for diabetic-retinopathy grading [Zhu et al., 2025b]. Mathematical-reasoning resources include the NuminaMath collection of competition problems and solutions [Li et al., 2024].

## 2 Preliminaries and the GRPO surrogate

## 2.1 Reinforcement learning setup

The policy parameter ranges over $\theta \in \mathbb { R } ^ { l }$ . The prompt set is $C ;$ the prompt law $p$ and terminal reward function are independent of this parameter. Responses use a finite vocabulary V and a positive integer horizon $T .$ Let c be a prompt and let $a _ { t } \in \mathcal { V }$ denote the t-th non-padding response token before termination. We write $s _ { t } = ( c , a _ { \leq t } )$ for the prefix state conditioned on the prompt. For notational convenience, variable-length responses are embedded in a fixed-horizon representation by appending a distinguished padding symbol PAD, which is masked out in all token-level sums:

$$
s _ { T } = ( c , a _ { 1 } , \ldots , a _ { t } , \underbrace { \mathtt { P A D } , \ldots , \mathtt { P A D } } _ { T - t \; \mathtt { p o s i t i o n s } } ) , \qquad | s _ { T } | = t .
$$

Here $\mathcal { S } _ { T }$ is the set of padded terminal responses and $| s _ { T } |$ counts active response tokens. Padding after termination is deterministic, not a random action: its transition probability is one and its score is zero. Sums up to $T$ are therefore masked over active tokens. Active transitions satisfy $\mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) = \pi _ { \theta } ( a _ { t } \mid s _ { t - 1 } )$ , and terminal response probabilities factorize as

$$
\mathbb { P } _ { \theta } ( s _ { T } \mid c ) = \prod _ { t = 1 } ^ { | s _ { T } | } \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) = \prod _ { t = 1 } ^ { T } \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) ,
$$

where the second product includes only unit-probability padding factors after termination. Rewards satisfy $| r ( s _ { T } ) | \leq R$ . The objective and policy gradient are

$$
J ( \theta ) : = \mathbb { E } _ { c \sim p , \: s _ { T } \sim \mathbb { P } _ { \theta } ( \cdot | c ) } [ r ( s _ { T } ) ] , \qquad J ^ { * } : = \operatorname* { s u p } _ { \theta } J ( \theta ) < \infty ,\tag{1}
$$

$$
\nabla J ( \theta ) = \mathbb { E } _ { c \sim p , \: s _ { T } \sim \mathbb { P } _ { \theta } ( \cdot \mid c ) } [ \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { T } \mid c ) \: r ( s _ { T } ) ] \: .\tag{2}
$$

Throughout, ∇ denotes gradients with respect to $\theta ,$ unless stated otherwise.

## 2.2 Review of group relative policy optimization

This subsection fixes the GRPO-style token-level surrogate whose second moment will be analyzed later. Under a fixed old policy $\pi _ { \theta _ { \mathrm { o l d } } }$ , each inner batch contains $B$ prompt occurrences drawn independently from $p ,$ conditional on the preceding iterates. Each occurrence of prompt c is assigned a group $G _ { c }$ of |G| responses that are conditionally independent given the sampled prompts and the preceding iterates, with law $\mathbb { P } _ { \theta _ { \mathrm { o l d } } } ( \cdot \mid c )$ . These prompt and response samples are fresh at each inner update. Let $\xi _ { c }$ be the empirical measure on $\mathcal { S } _ { T }$ : if $s _ { T }$ appears w times in $G _ { c }$ , then

$$
\xi _ { c } ( s _ { T } ) = w / | G | ,\tag{3}
$$

where the group size is common across prompts. The group-relative advantage is

$$
A _ { c } ( s _ { T } ) = r ( s _ { T } ) - \mu _ { c } , \qquad \mu _ { c } = \sum _ { s _ { T } \in \mathcal { S } _ { T } } \xi _ { c } ( s _ { T } ) r ( s _ { T } ) .
$$

Following recent GRPO-style implementations [Liu et al., 2025, Chu et al., 2025, Dai et al., 2025a, DeepSeek-AI et al., 2025], we omit standard-deviation normalization of group-relative advantages: it can introduce additional bias [Liu et al., 2025, Chu et al., 2025] and is unnecessary for our variance comparison.

The response batch size is the total number of sampled responses per inner mini-batch: $B | G | ,$ from $B$ prompts with |G| responses each. For prompt-only functions, the empirical prompt measure $\zeta _ { k } ( c )$ is the prompt’s occurrence count divided by $B .$ Each occurrence, including repeated prompts, retains its own $G _ { c } , \xi _ { c } ,$ , and $\mu _ { c } .$ In occurrence sums, c denotes that occurrence’s prompt; its group quantities are evaluated before averaging the $B$ contributions. GRPO maximizes the group-relative surrogate

$$
\begin{aligned} { \operatorname { C l i p M i n } ( s _ { t } , \theta , \theta _ { \mathsf { o l d } } ) : = \operatorname* { m i n } \Bigg \{ } & { { } \frac { \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) } { \mathbb { P } _ { \theta _ { \mathsf { o l d } } } ( s _ { t } \mid s _ { t - 1 } ) } A _ { c } ( s _ { T } ) , } \\ { } & { { } \operatorname { C l i p } \biggl ( \frac { \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) } { \mathbb { P } _ { \theta _ { \mathsf { o l d } } } ( s _ { t } \mid s _ { t - 1 } ) } , \epsilon _ { \mathsf { l o w } } , \epsilon _ { \mathsf { h i g h } } \biggr ) A _ { c } ( s _ { T } ) \Bigg \} , } \\ \end{aligned}\tag{4}
$$

where $\mathrm { C l i p } ( x , \epsilon _ { \mathrm { l o w } } , \epsilon _ { \mathrm { h i g h } } ) : = \operatorname* { m i n } \{ \operatorname* { m a x } \{ x , 1 - \epsilon _ { \mathrm { l o w } } \} , 1 + \epsilon _ { \mathrm { h i g h } } \}$ . The corresponding inner objective is

$$
\mathcal { L } _ { \operatorname { G R P O } } ^ { ( k ) } ( \theta , \theta _ { \operatorname { o l d } } ) : = \frac { 1 } { B } \sum _ { \operatorname { p r o m p t } \operatorname { o c c u r r e n c e s } } \sum _ { s _ { T } \in \mathcal { S } _ { T } } \xi _ { c } ( s _ { T } ) \frac { 1 } { | s _ { T } | } \sum _ { t = 1 } ^ { T } \operatorname { C l i p M i n } ( s _ { t } , \theta , \theta _ { \operatorname { o l d } } ) .\tag{5}
$$

The score-form GRPO direction is $\hat { G } _ { \mathrm { G R P O } } ^ { ( k ) } = \nabla \mathcal { L } _ { \mathrm { G R P O } } ^ { ( k ) }$ , with any subgradient between the one-sided values at clipping thresholds. The sampled rewards and empirical advantages are held fixed in this differentiation. The old policy is held fixed during the inner loop and refreshed after K updates. The sampled termination action retains its score when its probability depends on the parameter. Only the subsequent deterministic padding coordinates have zero score, so the sum to $\hat { T }$ is equivalent to summing over active tokens.

DAPO uses asymmetric clipping thresholds and omits the reference-policy KL penalty [Yu et al., 2025]. These choices are orthogonal to the variance mechanism: the surrogate remains token-level, with no uniform upper-tail cap on the negative-advantage branch. When $A _ { c } ( s _ { T } ) < 0 , \mathrm { E q . } ( 4 )$ can select the unclipped ratio, admitting large upward ratios into the gradient. This incomplete upper-tail control is the first variance bottleneck addressed below. We use $\mathrm{^{\circ}G}\mathrm{RPO}$ for the critic-free token-level mechanism shared by GRPO and DAPO in the theory.

## 2.3 Stochastic update structure

The empirical baseline, clipping multiplier, and response length are functions of the same sampled data. Their dependence is retained in the update analysis. $\mathrm { T } \bar { \mathrm { I } } \bar { \mathrm { C } }$ uses the trajectory-score martingale under its own policy law, together with a full-trajectory change of measure. $\mathrm { \tilde { G } R P O _ { 2 } }$ uses single-token conditional moments and Cauchy–Schwarz across the token positions.

## 3 Trajectory-level importance-corrected GRPO (TIC-GRPO)

GRPO combines token-level importance weighting with clipping. TIC-GRPO first caps upper-tail weights by up-only clipping, then replaces token-level weights by the full trajectory likelihood ratio. The intermediate comparator $\mathrm{GRPO_{2}}$ retains token-level weighting with the same up-only cap and maximum-length denominator as TIC-GRPO.

**Up-only clipping.** For a token $s _ { t }$ on a trajectory $s _ { T }$ , define the one-step ratio $\rho _ { t } ( \theta , \theta _ { \mathrm { o l d } } ) : =$ $\textstyle \frac { \mathbb { P } _ { \theta } ( s _ { t } | s _ { t - 1 } ) } { \mathbb { P } _ { \theta _ { \mathsf { o l d } } } ( s _ { t } | s _ { t - 1 } ) }$ . The standard GRPO clipping rule does not uniformly cap upper-tail ratios. Indeed, when $A _ { c } ( s _ { T } )   <   0$ and $\rho _ { t } ( \theta , \theta _ { \mathrm { o l d } } )   >   1   +   \epsilon _ { \mathrm { h i g h } }$ , the minimum in the GRPO surrogate can select the unclipped term $\rho _ { t } ( \theta , \theta _ { \operatorname { o l d } } ) A _ { c } ( s _ { T } )$ . We therefore use the up-only clipped ratio $\bar { \rho } _ { t } ( \theta , \theta _ { \mathrm { o l d } } ) \: : =$ min $\mathrm { a } \{ \rho _ { t } ( \theta , \theta _ { \mathrm { o l d } } ) , 1 + \epsilon _ { \mathrm { h i g h } } \}$ . This clipping rule caps large upward ratios regardless of the sign of the advantage.

Intermediate comparator: $\mathbf { G R P O _ { 2 } }$ $\mathrm{GRPO_{2}}$ uses up-only clipped token ratios and maximumlength normalization. Its k-th inner score-form update is

$$
\widehat { G } _ { \operatorname { G R P O } _ { 2 } } ^ { ( k ) } ( \theta , \theta _ { \mathsf { o l d } } ) : = \frac { 1 } { T } \frac { 1 } { B } \sum _ { \mathsf { p e o m p t } \: \mathsf { o c c u r v e n c e s } } \sum _ { s _ { T } \in \mathcal { S } _ { T } } \xi _ { c } ( s _ { T } ) \sum _ { t = 1 } ^ { T } \bar { \rho } _ { t } ( \theta , \theta _ { \mathsf { o l d } } ) A _ { c } ( s _ { T } ) \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) ,\tag{6}
$$

where token sums are masked after termination and $T$ is the maximum response length. The common cap and denominator isolate the effect of trajectory-level importance correction when comparing $\mathrm{GRPO_{2}}$ with TIC-GRPO.

**Token-score aggregation.** The $\mathrm{GRPO_{2}}$ feature sums capped token scores. Changing the next-token distribution bounds each token’s conditional second moment under its old-policy prefix law. Cauchy– Schwarz across the $T$ positions controls the complete feature, including all cross terms, yielding the moment estimate used in the convergence comparison.

**Trajectory-level importance correction.** TIC-GRPO replaces the token-level ratios by the trajectory likelihood ratio $\begin{array} { r } { \rho _ { 0 : T } ( \theta , \theta _ { \mathrm { o l d } } ) : = \frac { \mathbb { P } _ { \theta } ( s _ { T } | c ) } { \mathbb { P } _ { \theta _ { \mathrm { o l d } } } ( s _ { T } | c ) } } \end{array}$ . The untruncated ratio $\rho _ { 0 : T }$ is the Radon–Nikodym derivative for changing measure from old-policy trajectories to current-policy trajectories, and it pairs with the full trajectory score

$$
G _ { T } ^ { \theta } : = \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { T } \mid c ) = \sum _ { t = 1 } ^ { T } \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) .
$$

TIC-GRPO applies the same up-only clipping principle at the trajectory level: $\bar { \rho } _ { 0 : T } ( \theta , \theta _ { \mathrm { o l d } } )$ := min $\{ \rho _ { 0 : T } ( \theta , \widetilde { \theta _ { \mathrm { o l d } } } ) , 1 + \epsilon _ { \mathrm { h i g h } } \}$ . The clipped ratio is no longer an exact Radon–Nikodym derivative, but retains the needed likelihood structure: one copy of $\rho _ { 0 : T }$ changes measure while the cap controls the remaining weight. The second moment thus reduces to a current-policy trajectory-score second moment, where martingale cancellation applies.

**TIC-GRPO update.** The k-th inner TIC-GRPO score-form direction is

$$
\widehat { G } _ { \operatorname { T I C } } ^ { ( k ) } ( \theta , \theta _ { \operatorname { o b d } } ) : = \frac { 1 } { T } \frac { 1 } { B } \sum _ { \operatorname { \mathsf { p r o m p t } } \operatorname { \mathsf { o c c u r r e n c e s } } } \sum _ { s _ { T } \in \mathcal { S } _ { T } } \xi _ { c } ( s _ { T } ) \bar { \rho } _ { 0 : T } ( \theta , \theta _ { \operatorname { o b d } } ) A _ { c } ( s _ { T } ) \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { T } \mid c ) .\tag{7}
$$

The parameter update is $\theta _ { k + 1 }   =   \theta _ { k } + \eta   \widehat { G } _ { \mathrm { T I C } } ^ { ( k ) } ( \theta _ { k } , \theta _ { \mathrm { o l d } } )$ , with the old policy held fixed during the inner loop and refreshed after $K$ updates, as in GRPO. Adam is widely used in practice [Kingma and Ba, 2014, Jin et al., 2026]; our analysis uses stochastic gradient ascent to isolate the RL update mechanisms.

Both capped updates use the maximum-length denominator $T ;$ responses may terminate earlier, and only active scores enter the numerator. Defined directly by (6) and (7), both score-form directions retain the capped multiplier at every ratio, including above the cap.

## 4 Variance analysis and martingale structure

We bound response-level variance cores above and below, then combine batch variances with meanupdate stability. The upper bounds isolate clipping and trajectory-level importance weighting; binary constructions determine attainable horizon dependence.

Fix an arbitrary initial parameter $\theta _ { 1 , 0 }   \in \mathbb { R } ^ { l }$ We use the following outer–inner notation. The old policy is refreshed at the beginning of each subsequent outer iteration, $\theta _ { n , 0 } = \theta _ { n - 1 , K } , \qquad n \geq 2 ,$ and $\vec { k } = 0 , \dots , K - 1$ indexes the inner updates performed under the fixed old policy $\theta _ { n , 0 }$ . For an algorithm $\left[ \mathsf{A} \in \left\{ \mathrm{GRPO}, \mathrm{GRPO_2}, \mathrm{TIC} \right\} \right.$ , we write the update in the common score-form notation $\theta _ { n , k + 1 }   =   \theta _ { n , k } + \eta   \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) }$ . Here $\widehat { G } _ { \mathsf { A } } ^ { ( n , k ) }$ is the corresponding stochastic update direction: original GRPO uses its clipping-threshold subgradient, and the two capped methods use the score-form multipliers in Section 3. All mean and moment estimates retain the empirical baseline. The outer and within-block information fields are

$$
\mathcal { F } _ { n } = \sigma ( \theta _ { 1 , 0 } , \ldots , \theta _ { n , 0 } ) , \qquad \mathcal { F } _ { n , k } = \sigma ( \mathcal { F } _ { n } , \theta _ { n , 1 } , \ldots , \theta _ { n , k } ) .
$$

We use the following assumptions throughout the variance and convergence analysis.

**Assumption 4.1** (**Lipschitz score in** $\theta ) .$ . There exists $L > 0$ such that for every active token transition $s _ { t - 1 } \to s _ { t }$ and all $\bar { \theta , \theta ^ { \prime } } \in \mathbb { R } ^ { l }$

$$
\left\| \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) - \nabla \operatorname { l o g } \mathbb { P } _ { \theta ^ { \prime } } ( s _ { t } \mid s _ { t - 1 } ) \right\| \leq L \| \theta - \theta ^ { \prime } \| .
$$

The deterministic padding transitions have zero score and satisfy this condition trivially.

**Assumption 4.2** (**Bounded rewards and common support**). There exists $R > 0$ such that $| r ( s _ { T } ) | \leq$ R for all terminal states $s _ { T }$ . Moreover, all likelihood ratios and logarithms appearing in the analysis are evaluated on a common positive support: for every active transition on this support and every $\theta \in \mathbb { R } ^ { l }$

$$
\mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) > 0 , \qquad \mathbb { P } _ { \theta _ { n , 0 } } ( s _ { t } \mid s _ { t - 1 } ) > 0 .
$$

Transitions after termination are deterministic and have zero score; a sampled termination action is included in the likelihood. All response lengths satisfy $1 \leq | s _ { T } | \leq T$

Related policy-gradient analyses impose regularity on log policies and their scores [Zhang et al., 2023, Xiong et al., 2021, Ding et al., 2021, Suk and Duan, 2025]. Here the score itself need not be uniformly bounded. Common support ensures that the ratios and logarithms are well defined.

The theoretical sampling protocol is specified as follows. Conditional on $\mathcal { F } _ { n , k }$ , the $B \geq 1$ prompt occurrences in an inner batch are independent draws from $p ,$ each contributing weight $1 / B$ . Thus the empirical prompt measure satisfies $\mathbb { E } [ \zeta _ { k } ( c ) \mid \mathcal { F } _ { n , k } ] = \widetilde { p ( c ) }$ . Given the sampled prompts and $\mathcal { F } _ { n , k } ,$ the |G| responses within each occurrence are independent draws from $\mathbb { P } _ { \theta _ { n , 0 } } ^ { \textbf { \tiny { 1 } } } ( \cdot \; \dot { \mid } \; c )$ . The response groups are freshly sampled at each inner update. Dependence between different response groups is allowed. Each empirical baseline and sampled response length belong to the same group. This conditional sampling protocol is used throughout the stationarity analysis. We use $\mathbb { E } _ { \theta }$ for the joint expectation over $c \sim p$ and $s _ { T } \sim \mathbb { P } _ { \theta } ( \cdot \mid c ) ;$ a displayed conditioning on c retains only the response expectation. The prompt reward mean is $\dot { \mu _ { \theta , c } } = \mathbb { E } _ { \theta } [ r ( s _ { T } ) \mid c ]$ . The cap satisfies $\epsilon _ { \mathrm { h i g h } } \geq 0 ;$ the GRPO drift bound with reciprocal clipping margins is stated for positive margins.

## 4.1 Trajectory scores and martingale cancellation

Fix a prompt c and a policy parameter θ. Define the one-step score and the full trajectory score as

$$
g _ { t } ^ { \theta } : = \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) , \qquad G _ { T } ^ { \theta } : = \nabla \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { T } \mid c ) = \sum _ { t = 1 } ^ { T } g _ { t } ^ { \theta } ,
$$

where the sum is masked after termination. Under the current-policy trajectory law $\mathbb { P } _ { \theta } ( \cdot \mid c )$ , the one-step score terms form a martingale-difference sequence: $\mathbb { E } _ { \theta } [ g _ { t } ^ { \theta } \mid s _ { t - 1 } ] = 0$ . Consequently, the cross terms vanish in the squared trajectory score.

**Property 4.1** (Trajectory-score second moment). For any prompt c and any $\theta ,$

$$
\mathbb { E } _ { s _ { T } \sim \mathbb { P } _ { \theta } ( \cdot | c ) } \bigl [ \| G _ { T } ^ { \theta } \| ^ { 2 } \bigr ] = \mathbb { E } _ { s _ { T } \sim \mathbb { P } _ { \theta } ( \cdot | c ) } \Biggl [ \sum _ { t = 1 } ^ { T } \| g _ { t } ^ { \theta } \| ^ { 2 } \Biggr ] \: .
$$

For TIC, the full-trajectory likelihood ratio changes the sampling law before this identity is applied. For $\mathrm{GRPO_{2}},$ the update core is bounded by Cauchy–Schwarz across token positions and a separate next-token change of measure at each prefix.

## 4.2 Variance cores for GRPO, $\mathbf{G}\mathbf{R}\mathbf{P}\mathbf{O}_{2},$ and TIC-GRPO

Let

$$
\rho _ { t } : = \frac { \mathbb { P } _ { \theta _ { n , k } } ( s _ { t } \mid s _ { t - 1 } ) } { \mathbb { P } _ { \theta _ { n , 0 } } ( s _ { t } \mid s _ { t - 1 } ) } , \qquad \rho _ { 0 : T } : = \frac { \mathbb { P } _ { \theta _ { n , k } } ( s _ { T } \mid c ) } { \mathbb { P } _ { \theta _ { n , 0 } } ( s _ { T } \mid c ) } , \qquad c _ { + } : = 1 + \epsilon _ { \mathsf { h i g h } } .
$$

We write the up-only clipped token and trajectory ratios as $\rho _ { t } ^ { + } \; : = \; \operatorname* { m i n } \{ \rho _ { t } , c _ { + } \} , \qquad \rho _ { 0 : T } ^ { + } \; : =$ min $\{ \rho _ { 0 : T } , c _ { + } \}$ . For original GRPO, let $m _ { t } ^ { \mathrm { G R P O } }$ denote the multiplier that appears in the score-form core of the original clipped token-level update. Away from the clipping thresholds, this multiplier is either zero or the active token ratio selected by the GRPO clipping rule; at a threshold, we take any subgradient in the closed interval between the two one-sided limits. Because the negative-advantage branch can select an unclipped upper-tail ratio, the multiplier is controlled on the sampled old-policy support only through

$$
| m _ { t } ^ { \operatorname { G R P O } } | \leq \mathcal { M } _ { n } , \qquad \mathcal { M } _ { n } : = \operatorname* { m a x } _ { s _ { T } \in \mathcal { S } _ { T } ^ { ( n ) } } \operatorname* { m a x } _ { 1 \leq t \leq | s _ { T } | } \frac { 1 } { \mathbb { P } _ { \theta _ { n , 0 } } ( s _ { t } \mid s _ { t - 1 } ) } .\tag{8}
$$

Here $S _ { T } ^ { ( n ) }$ contains the responses sampled during outer iteration $n ,$ including their prompt labels. The factor $\bar { \mathcal { M } } _ { n }$ is a random maximum over their active transitions and controls the upper-tail contribution in GRPO.

We compare the following stochastic update cores:

$$
\begin{aligned} { Z _ { \operatorname { G R P O } } : = \frac { A _ { c } ( s _ { T } ) } { | s _ { T } | } \sum _ { t = 1 } ^ { | s _ { T } | } m _ { t } ^ { \operatorname { G R P O } } g _ { t } ^ { \theta _ { n , k } } , \qquad Z _ { \operatorname { G R P O _ { 2 } } } } & { { } : = \frac { A _ { c } ( s _ { T } ) } { T } \sum _ { t = 1 } ^ { T } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } , } \\ { Z _ { \operatorname { T I C } } : = \frac { A _ { c } ( s _ { T } ) } { T } \rho _ { 0 : T } ^ { + } G _ { T } ^ { \theta _ { n , k } } } & { { } . } \\ \end{aligned}\tag{9}
$$

Each core is a single response’s contribution to the batch update direction. Empirical averaging over prompts and responses gives $\widehat { G } _ { \mathsf { A } } ^ { ( n , k ) }$ . The direct score-form update therefore satisfies $\| \theta _ { n , k + 1 } -$ $\begin{array} { r } { \| \theta _ { n , k } \| _ { 2 } ^ { 2 } = \eta ^ { 2 } \| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \| _ { 2 } ^ { 2 } , } \end{array}$ , the squared Euclidean distance between consecutive parameter iterates. By

Jensen’s inequality, each conditional core second-moment upper bound, multiplied by $\eta ^ { 2 }$ , also bounds the corresponding conditional expected squared distance.

These three cores isolate the variance mechanisms of interest: original GRPO may retain uncontrolled upper-tail multipliers, $\mathrm{GRPO_{2}}$ caps upper-tail ratios but remains token-level, and TIC-GRPO applies the same upper-tail cap at the trajectory level.

## 4.3 Upper bounds for the three variance cores

**Proposition 4.1** (Core update moments, informal). Under Assumptions 4 $\wr I { - } 4 . 2$ and the stated sampling protocol, the conditional second moments of ZGRPO, $Z _ { \mathrm { G R P O _ { 2 } } } ,$ , and ZTIC, given $\mathcal { F } _ { n , k } ,$ are respectively

$$
\mathcal { O } \big ( R ^ { 2 } L \: \mathbb { E } [ \mathcal { M } _ { n } ^ { 2 } \mid \mathcal { F } _ { n , k } ] \big ) \: , \qquad \mathcal { O } ( R ^ { 2 } L c _ { + } \operatorname { l o g } | \mathcal { V } | ) , \qquad \mathcal { O } \bigg ( \frac { R ^ { 2 } L c _ { + } \operatorname { l o g } | \mathcal { V } | } { T } \bigg ) \: .
$$

The constants are universal; the first bound is interpreted in the extended real sense. The distinguished response uses the empirical prompt and response weights, and the same bounds apply to the empirical average update by Jensen’s inequality.

Proposition E.1 in Appendix E gives the full statement with explicit constants and its proof.

Each displayed second-moment bound also bounds the corresponding conditional variance, since subtracting the conditional mean reduces the second moment. With $R , L , c _ { + }$ and $| \mathcal { V } |$ fixed, the capped response-level cores therefore have variance upper bounds of order 1 for $\mathrm { G R P \dot { O } _ { 2 } }$ and $1 / T$ for TIC-GRPO. For original GRPO, the dependence on the old-policy inverse probabilities remains explicit through $\mathcal { M } _ { n }$

For TIC-GRPO the key inequality is $( \rho _ { 0 : T } ^ { + } ) ^ { 2 } \leq c _ { + } \rho _ { 0 : T }$ . The trajectory ratio changes the law to the current policy, under which Property 4.1 applies. These bounds describe the two importance-weighting mechanisms under a common denominator. The convergence analysis additionally separates the prompt and response contributions to the batch variance and controls the complete mean update within each outer block.

## 4.4 Lower bounds and tightness of the variance scaling

The horizon dependence of the capped response-level bounds is attained by binary policies with bounded rewards. The constructions retain the empirical group baseline and the normalizations in the three expressions of $\operatorname { E q . } { ( 9 ) }$

Proposition 4.2 (Response-level variance lower bounds, informal). For every R, $L > 0 ,   c _ { + } \geq 1$ $T \geq 2 ,$ and $| G | \geq 2 ,$ , separate one-dimensional binary policy instances satisfying Assumptions 4.1–4.2, with one prompt, independent responses, and deterministic length T, attain conditional responsecore variances

$$
\operatorname { G R P O } _ { 2 } : \quad \Omega \bigg ( R ^ { 2 } L \left( 1 - \frac { 1 } { | G | } \right) \bigg ) , \qquad \operatorname { T I C } : \quad \Omega \bigg ( \frac { R ^ { 2 } L } { T } \left( 1 - \frac { 1 } { | G | } \right) \bigg ) \thinspace .
$$

Original GRPO has a binary instance with variance $\Omega ( R ^ { 2 } L T )$ when $| G | \; = \; 2 , \; T \; \geq \; 6 4 ,$ and $T ^ { 2 } \stackrel { \circ } { > } 2 c _ { + }$ . The constants are universal. All cores are evaluated at fixed old/current parameter pairs before sampling. The old-policy success probabilities are $T ^ { - 2 }$ for original GRPO and $1 / ( 4 c _ { \pm } ) \mathit { f o r }$ $G R P O _ { 2 }$

Proposition F.1 in Appendix F gives the explicit lower bounds and their complete constructions.

Together, Propositions 4.1 and $4 . 2$ give matching horizon orders 1 and $1 / T$ for the worst-case response-level variances of $\mathrm{GRPO_{2}}$ and TIC-GRPO, respectively, with fixed $| G | \geq 2$ and a binary vocabulary. Equivalently, the second moments of their unnormalized numerators have orders $T ^ { 2 }$ and T. Original GRPO admits a variance of order at least $T$ as its old-policy upper-tail ratios grow, and the same construction gives an unnormalized second moment of order at least $T ^ { 3 }$ . These statements concern the individual response cores; the empirical batch averages and the iterates generated by the algorithms are analyzed in Section 5.

![](images/page_7_chart_0.jpg)

(a) Qwen3-0.6B.

![](images/page_7_chart_2.jpg)

(b) Qwen3-1.7B.

Figure 1: Squared Euclidean distances between consecutive parameter iterates, $\| \theta _ { k + 1 } - \theta _ { k } \| _ { 2 } ^ { 2 }$ . TIC-GRPO has the lowest and most stable values in these runs.

## 4.5 Empirical update magnitudes

To examine update magnitudes in practical LLM fine-tuning, we track $\| \theta _ { k + 1 } - \theta _ { k } \| _ { 2 } ^ { 2 } ,$ , the squared Euclidean distance between consecutive parameter iterates, on Qwen3-0.6B and Qwen3-1.7B. For a fixed learning rate and a direct stochastic-gradient update, its expectation equals the batch update direction’s second moment multiplied by the squared learning rate. In the experiments, this distance is computed from the actual parameter iterates produced by the optimizer. All compared methods use the same data and optimizer settings from Appendix A.1.

The curves measure realized update sizes under the experimental optimizer and provide an empirical comparison of the three training rules.

## 4.6 Comparison with GSPO

GSPO applies PPO-style minimum clipping to the root-normalized sequence ratio $\rho _ { 0 : T } ^ { 1 / | s _ { T } | }$ . Negative advantages can retain arbitrarily large root ratios above the upper clipping threshold. TIC-GRPO instead satisfies $( \rho _ { 0 : T } ^ { + } ) ^ { 2 } \leq c _ { + } \dot { \rho _ { 0 : T } }$ regardless of the advantage’s sign: the cap controls one weight factor, and the exact trajectory ratio transfers the remaining score moment to the current policy, where Property 4.1 applies. GSPO’s root ratio generally differs from this density ratio. Even if the root ratio were capped, applying the same rescaling-and-transfer argument would leave $\rho _ { 0 : T } ^ { 1 / | s _ { T } | - 1 }$ inside the current-policy expectation, which is unbounded as $\rho _ { 0 : T } \rightarrow 0$ for $| s _ { T } | > 1$ . TIC combines the two properties supporting the uniform moment reduction in Proposition 4.1.

Matched runs with the same data, optimizer, and training settings over steps 1–200 on Qwen3-0.6B and Qwen3-1.7B give TIC-GRPO about 21% and 26% lower temporal means of the realized squared update norm than GSPO, respectively. The corresponding standard deviations across training steps are about 69% and 76% lower, indicating smaller and more stable realized updates. Appendix A.4 reports the protocol and interval-level results in Table 3.

## 5 Convergence guarantees

Stationarity is averaged over all pre-update parameters, including the initial parameter and excluding the final post-update parameter. Both capped methods use the common maximum response length T as their deterministic denominator. Expectations are along the run of the algorithm under consideration.

## 5.1 Convergence with independent prompt sampling

Independent prompt draws and empirical group covariance yield separate B and |G| contributions, with explicit coefficients from the directional score second moment and its trace, respectively. Dependence between response groups is permitted, so response batch size $B [ G ]$ cannot replace both sample counts in the variance bound.

**Theorem 5.1** (TIC-GRPO and $\mathrm{GRPO_{2}}$ convergence, informal). Under Assumptions 4.1–4.2 and the conditional sampling protocol, let $N \geq 2 ,   K \geq 1 ,   B \geq 1 ,   | G | \geq 2 ,$ , and $| { \mathcal { V } } | ^ { \bar { } } \geq 2 .$ . With separately selected admissible constant steps and fixed $R , L , c _ { + } , | \mathcal { V } |$ , the average squared gradient norm

$$
\frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 }
$$

is bounded by the following respective orders:

$$
\operatorname { T I C } : \quad \mathcal { O } \bigg ( \frac { T } { N - 1 } \bigg ) + \mathcal { O } \Bigg ( T \sqrt { \frac { B ^ { - 1 } + | G | ^ { - 1 } } { N - 1 } } \Bigg ) \: ,\tag{10}
$$

$$
\operatorname { G R P O } _ { 2 } : \quad \mathcal { O } \bigg ( \frac { T } { N - 1 } \bigg ) + \mathcal { O } \Bigg ( T ^ { 3 / 2 } \sqrt { \frac { B ^ { - 1 } + | G | ^ { - 1 } } { N - 1 } } \Bigg ) \: .\tag{11}
$$

The constants are independent of T, N, K, B, and |G|. Expectations follow each algorithm’s own run, and both guarantees include a zero initial gap.

Theorem C.1 in Appendix C gives the finite-step inequalities, full parameter dependence, admissible step-size interval, and separate step choices.

After separate step-size optimization, the sampling-term horizon coefficients are $T$ for TIC and $T ^ { 3 / 2 }$ for the token-level guarantee, a $\sqrt { T }$ improvement; the common finite-iteration term is linear in $T$ . This compares upper guarantees, not performance lower bounds. It holds for the same $R , L , c _ { + } , K , B , | \check { G } | , | \mathcal { V } |$ and an initial gap bounded independently of $T .$ , with $J ^ { * } - J ( \theta _ { 1 , 0 } ) \leq 2 R$ The explicit bounds track all dependencies; any variation of batch or vocabulary size with T must also be included.

The square-root term determines the horizon comparison when it dominates the common finiteiteration term. Both methods have the same update at $K = 1$ , because every update is on policy; the two displayed bounds therefore represent different upper guarantees for that case. They also coincide at $T = \bar { 1 }$ . For $| G | = 1$ , all empirical advantages vanish and the universal bound $R ^ { 2 } L { \dot { T } }$ applies. The cases $R = 0 , \dot { L } \stackrel { \cdot } { = } 0 , \mathrm { o r } \left| \mathcal { V } \right| = 1$ have zero objective gradient. The step-size interval in Theorem C.1 is sufficient for the block ascent argument.

## 5.2 Per-response normalization

For original GRPO, the joint old-policy response-length variance is

$$
\sigma _ { \theta _ { n , 0 } } ^ { 2 } : = \operatorname { V a r } _ { c \sim p , \; s _ { T } \sim \mathbb { P } _ { \theta _ { n , 0 } } ( \cdot | c ) } ( | s _ { T } | ) .\tag{12}
$$

Its per-response denominator introduces a length-covariance contribution to the population update. **Theorem 5.2** (GRPO convergence, informal). Under the same sampling protocol and regularity assumptions, let $N \geq 2 ,   K \geq 1 ,   | G | \geq 2 ,   \eta > 0 ,$ , and $\epsilon _ { l o w } , \epsilon _ { h i g h } > 0 .$ . For $K \geq 2 ,$ , original GRPO satisfies

$$
\frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } \leq \mathcal { O } \bigg ( \frac { T } { \eta ( N - 1 ) } \bigg ) + \mathcal { O } \Bigg ( \frac { \eta T ^ { 2 } } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } [ \mathcal { M } _ { n } ^ { 2 } ] \Bigg )
$$

$$
\begin{aligned} { } & { { } + \mathcal { O } \Bigg ( \eta T ^ { 5 / 2 } \sqrt { \frac { 1 } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } [ \mathcal { M } _ { n } ^ { 2 } ] } \Bigg ) + \mathcal { O } \Bigg ( \frac { T } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \Bigg [ \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } \Bigg ] \Bigg ) . } \\ \end{aligned}\tag{13}
$$

Constants depend only on $R , L , K , \epsilon _ { \mathit { l o w } } , \epsilon _ { \mathit { h i g h } } , | \mathcal { V } |$ and $J ^ { * } - J ( \theta _ { 1 , 0 } )$ . For $K = 1 ,$ , suitable constant steps, including when the initial gap is zero, give

$$
\frac { 1 } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , 0 } ) \right\| ^ { 2 } \leq \mathcal { O } \bigg ( \frac { T ^ { 3 / 2 } } { \sqrt { N - 1 } } \bigg ) + \mathcal { O } \Bigg ( \frac { T } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \Bigg [ \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } \Bigg ] \Bigg ) \thinspace .\tag{14}
$$

Theorem D.1 in Appendix D gives the explicit inequalities and step choices. For a positive initial gap, the $K = 1$ choice minimizes the two explicit optimization terms; the length term remains evaluated along the resulting run.

The individual-length term from per-response normalization is at most a constant times $T ( { \sqrt { T } } - 1 ) ^ { 2 }$ without a $B ^ { - 1 } \; \mathrm { o r } \; \tilde { | G | } ^ { - 1 }$ factor. For general K, the inverse-probability moments in (13) describe the original clipping rule’s upper tail; they remain inside expectations along the run at the selected step size. For $K = 1$ , all updates are on policy, giving (14) directly from the score moment. All bounds can be capped by $R ^ { 2 } \bar { L } T$ , including when a clipping margin is zero and the ratio-one subgradient is unspecified.

## 6 Experiments

We evaluate TIC-GRPO on Qwen3-1.7B and Qwen3-8B [Yang et al., 2025] against GSPO [Zheng et al., 2025] and a DAPO implementation of the critic-free group-relative GRPO baseline [Yu et al., 2025]. Table 1 shows that TIC-GRPO is best on all four benchmarks; Appendix A.1–A.3 reports setup details, learning curves, and evaluations of the component variants.

Table 1: Main results. Avg@1 uses greedy decoding and Avg@32 uses 32 samples; parentheses are gains over GRPO.

| Method | AIME24(Avg@32) | AIME25(Avg@32) | MATH500(Avg@1) | Live-CodeBench(Avg@1) |
| --- | --- | --- | --- | --- |
|  |  | Qwen3-1.7B |  |  |
| GRPO | 9.17 | 5.31 | 66.6 | 10.67 |
| GSPO | 10.31 (+1.14) | 6.24 (+0.93) | 69.0 (+2.4) | 11.23 (+0.56) |
| TIC-GRPO | 11.77 (+2.60) | 6.98 (+1.67)Qwen3-8B | 69.8 (+3.2) | 12.11 (+1.44) |
| GRPO | 31.35 | 22.9 | 88.6 | 19.88 |
| GSPO | 30.21 (-1.14) | 22.5 (-0.4) | 88.4 (-0.2) | 20.00 (+0.12) |
| TIC-GRPO | 33.34 (+1.99) | 24.12 (+1.22) | 90.0 (+1.4) | 21.00 (+1.12) |

## 7 Conclusion

TIC-GRPO combines upper-tail clipping with trajectory-level importance correction in a critic-free group-relative update. Under common maximum-length normalization, matching upper and lower bounds give worst-case response-level variance orders 1 for $\mathrm { G R P O _ { 2 } }$ and $1 / T$ for TIC-GRPO. A fulltrajectory change of measure preserves the score-martingale second moment through the empiricalbaseline and block-convergence analysis. With separately optimized step sizes, the sampling term in $\mathrm { T I C ^ { \circ } s }$ stationarity bound has a linear horizon coefficient, improving by $\sqrt { T }$ over the displayed token-level $\mathrm { G R P O _ { 2 } }$ guarantee. The bounds separate prompt and within-group sampling. Experiments and ablations evaluate both mechanisms in sampled-token-normalized training on reasoning and coding benchmarks.

## Acknowledgments and Disclosure of Funding

The authors received no third-party funding or in-kind support for this work. The authors declare no competing financial interests.

## References

Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback. arXiv preprint arXiv:2204.05862, 2022.

Amrit Singh Bedi, Anjaly Parayil, Junyu Zhang, Mengdi Wang, and Alec Koppel. On the sample complexity and metastability of heavy-tailed policy search in continuous control. Journal of Machine Learning Research, 25(39):1–58, 2024.

Xiangxiang Chu, Hailang Huang, Xiao Zhang, Fei Wei, and Yong Wang. GPG: A Simple and Strong Reinforcement Learning Baseline for Model Reasoning. arXiv preprint arXiv:2504.02546, 2025.

Muzhi Dai, Chenxu Yang, and Qingyi Si. S-GRPO: Early Exit via Reinforcement Learning in Reasoning Models. arXiv preprint arXiv:2505.07686, 2025a.

Qiming Dai, Yin Liu, Junyu Zhang, and Zaiwen Wen. Non-Asymptotic Global Convergence of PPO-Clip. arXiv preprint arXiv:2512.16565, 2025b.

DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, et al. DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. arXiv preprint arXiv:2512.02556, 2025.

Yuhao Ding, Junzi Zhang, and Javad Lavaei. On the Global Optimum Convergence of Momentumbased Policy Gradient. arXiv preprint arXiv:2110.10116, 2021.

Ryan Greenblatt, Carson Denison, Benjamin Wright, Fabien Roger, Monte MacDiarmid, Sam Marks, Johannes Treutlein, Tim Belonax, Jack Chen, David Duvenaud, et al. Alignment faking in large language models. arXiv preprint arXiv:2412.14093, 2024.

Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring Mathematical Problem Solving With the MATH Dataset. arXiv preprint arXiv:2103.03874, 2021.

Zixuan Huang, Yikun Ban, Lean Fu, Xiaojie Li, Zhongxiang Dai, Jianxin Li, and Deqing Wang. Adaptive Batch-Wise Sample Scheduling for Direct Preference Optimization. arXiv preprint arXiv:2506.17252, 2025.

Zixuan Huang, Xin Xia, Yuxi Ren, Jianbin Zheng, Xuanda Wang, Zhixia Zhang, Hongyan Xie, Songshi Liang, Zehao Chen, Xuefeng Xiao, Fuzhen Zhuang, Jianxin Li, Deqing Wang, and Yikun Ban. Does Your Reasoning Model Implicitly Know When to Stop Thinking? arXiv preprint arXiv:2602.08354, 2026a.

Zixuan Huang, Xin Xia, Yuxi Ren, Jianbin Zheng, Xuefeng Xiao, Hongyan Xie, Li Huaqiu, Songshi Liang, Zhongxiang Dai, Fuzhen Zhuang, Jianxin Li, Yikun Ban, and Deqing Wang. Real-Time Aligned Reward Model beyond Semantics. arXiv preprint arXiv:2601.22664, 2026b.

Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code. arXiv preprint arXiv:2403.07974, 2024.

Ruinan Jin, Shuai Li, and Baoxiang Wang. On Stationary Point Convergence of PPO-Clip. In International Conference on Learning Representations, 2024a.

Ruinan Jin, Xiao Li, Yaoliang Yu, and Baoxiang Wang. A Comprehensive Framework for Analyzing the Convergence of Adam: Bridging the Gap with SGD. arXiv preprint arXiv:2410.04458, 2024b.

Ruinan Jin, Difei Cheng, Ling Chen, Jun Luo, Hao Zhou, and Youzhi Zhang. Adam under Generalized Smoothness with Second-Moment-Type Stochastic Gradients. arXiv preprint arXiv:2609.37787, 2026.

Diederik P. Kingma and Jimmy Ba. Adam: A Method for Stochastic Optimization. arXiv preprint arXiv:1412.6980, 2014.

Jia Li, Edward Beeching, Lewis Tunstall, Ben Lipkin, Roman Soletskyi, Shengyi Huang, Kashif Rasul, Longhui Yu, Albert Q. Jiang, Ziju Shen, Zihan Qin, Bin Dong, Li Zhou, Yann Fleureau, Guillaume Lample, and Stanislas Polu. NuminaMath: The Largest Public Dataset in AI4Maths with 860K Pairs of Competition Math Problems and Solutions. Technical report, Project Numina, 2024.

Long Li, Zhijian Zhou, Jiaran Hao, Jason Klein Liu, Yanting Miao, Wei Pang, Xiaoyu Tan, Wei Chu, Zhe Wang, Shirui Pan, Chao Qu, and Yuan Qi. The Choice of Divergence: A Neglected Key to Mitigating Diversity Collapse in Reinforcement Learning with Verifiable Reward. arXiv preprint arXiv:2509.07430, 2025.

Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s Verify Step by Step. arXiv preprint arXiv:2305.20050, 2023.

Zhiming Lin, Kai Zhao, Sophie Zhang, Peilai Yu, and Canran Xiao. CEC-Zero: Zero-supervision character error correction with self-generated rewards. Proceedings of the AAAI Conference on Artificial Intelligence, 40(28):23612–23620, 2026. doi: 10.1609/aaai.v40i28.39534.

Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. Understanding R1-Zero-Like Training: A Critical Perspective. arXiv preprint arXiv:2503.20783, 2025.

Mathematical Association of America. American Invitational Mathematics Examination (AIME). MAA Invitational Competitions, n.d. Accessed September 20, 2026.

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal Policy Optimization Algorithms. arXiv preprint arXiv:1707.06347, 2017.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv preprint arXiv:2402.03300, 2024.

Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. HybridFlow: A Flexible and Efficient RLHF Framework. arXiv preprint arXiv:2409.19256, 2024.

Joe Suk and Yaqi Duan. On the optimization dynamics of RLVR: Gradient gap and step size thresholds. arXiv preprint arXiv:2510.08539, 2025.

Bohan Wang, Jingwen Fu, Huishuai Zhang, Nanning Zheng, and Wei Chen. Closing the gap between the upper bound and lower bound of Adam’s iteration complexity. In Advances in Neural Information Processing Systems, volume 36, pages 39006–39032, 2023.

Huaqing Xiong, Tengyu Xu, Yingbin Liang, and Wei Zhang. Non-asymptotic Convergence of Adamtype Reinforcement Learning Algorithms under Markovian Sampling. Proceedings of the AAAI Conference on Artificial Intelligence, 35(12):10460–10468, 2021. doi: 10.1609/aaai.v35i12.17252.

An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 Technical Report. arXiv preprint arXiv:2505.09388, 2025.

Fengkai Yang, Zherui Chen, Xiaohan Wang, Xiaodong Lu, Jiajun Chai, Guojun Yin, Wei Lin, Shuai Ma, Fuzhen Zhuang, Deqing Wang, Yaodong Yang, Jianxin Li, and Yikun Ban. Your Group-Relative Advantage Is Biased. arXiv preprint arXiv:2601.08521, 2026.

Deheng Ye, Zhao Liu, Mingfei Sun, Bei Shi, Peilin Zhao, Hao Wu, Hongsheng Yu, Shaojie Yang, Xipeng Wu, Qingwei Guo, et al. Mastering Complex Control in MOBA Games with Deep Reinforcement Learning. Proceedings of the AAAI Conference on Artificial Intelligence, 34(04): 6672–6679, 2020. doi: 10.1609/aaai.v34i04.6144.

Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv preprint arXiv:2503.14476, 2025.

Rui Yuan, Robert M Gower, and Alessandro Lazaric. A general sample complexity analysis of vanilla policy gradient. In International Conference on Artificial Intelligence and Statistics, volume 151 of Proceedings of Machine Learning Research, pages 3332–3380. PMLR, 2022.

Shuang Zeng, Xinyuan Chang, Mengwei Xie, Xinran Liu, Yifan Bai, Zheng Pan, Mu Xu, Xing Wei, and Ning Guo. FutureSightDrive: Thinking Visually with Spatio-Temporal CoT for Autonomous Driving. arXiv preprint arXiv:2505.17685, 2025a.

Shuang Zeng, Dekang Qi, Xinyuan Chang, Feng Xiong, Shichao Xie, Xiaolong Wu, Shiyi Liang, Mu Xu, Xing Wei, and Ning Guo. JanusVLN: Decoupling Semantics and Spatiality with Dual Implicit Memory for Vision-Language Navigation. arXiv preprint arXiv:2509.22548, 2025b.

Kaiqing Zhang, Alec Koppel, Hao Zhu, and Tamer Basar. Global convergence of policy gradient methods to (almost) locally optimal policies. SIAM Journal on Control and Optimization, 58(6): 3586–3612, 2020. doi: 10.1137/19M1288012.

Shenao Zhang, Boyi Liu, Zhaoran Wang, and Tuo Zhao. Model-based reparameterization policy gradient methods: Theory and practical algorithms. In Advances in Neural Information Processing Systems, volume 36, pages 68391–68419, 2023.

Zhixia Zhang, Zixuan Huang, Gongxun Li, Huaiyang Wang, Chengyi Yuan, Xin Xia, Deqing Wang, Fuzhen Zhuang, Shuai Ma, Ning Ding, Yaodong Yang, Jianxin Li, and Yikun Ban. Heterogeneous Agent Collaborative Reinforcement Learning. arXiv preprint arXiv:2603.02604, 2026.

Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, Jingren Zhou, and Junyang Lin. Group Sequence Policy Optimization. arXiv preprint arXiv:2507.18071, 2025.

Yixiao Zhou, Ziyu Zhao, Dongzhou Cheng, Zhiliang Wu, Jie Gui, Yi Yang, Fei Wu, Yu Cheng, and Hehe Fan. Dropping Experts, Recombining Neurons: Retraining-Free Pruning for Sparse Mixture-of-Experts LLMs. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng, editors, Findings of the Association for Computational Linguistics: EMNLP 2025, pages 15169–15186, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-335-7. doi: 10.18653/v1/2025.findings-emnlp.820.

Yixiao Zhou, Yang Li, Dongzhou Cheng, Hehe Fan, and Yu Cheng. Look Inward to Explore Outward: Learning Temperature Policy from LLM Internal States via Hierarchical RL. arXiv preprint arXiv:2602.13035, 2026.

Banghua Zhu, Michael Jordan, and Jiantao Jiao. Principled reinforcement learning with human feedback from pairwise or k-wise comparisons. In International Conference on Machine Learning, volume 202 of Proceedings of Machine Learning Research, pages 43037–43067. PMLR, 2023.

Chunzheng Zhu, Yangfang Lin, Shen Chen, Yijun Wang, and Jianxin Lin. MedEyes: Learning Dynamic Visual Focus for Medical Progressive Diagnosis. arXiv preprint arXiv:2511.22018, 2025a.

Chunzheng Zhu, Yangfang Lin, Jialin Shao, Jianxin Lin, and Yijun Wang. Pathology-Aware Prototype Evolution via LLM-Driven Semantic Disambiguation for Multicenter Diabetic Retinopathy Diagnosis. In Proceedings of the 33rd ACM International Conference on Multimedia, pages 9196–9205, 2025b. doi: 10.1145/3746027.3754562.

## A Experiments

## A.1 Experimental setup

**Models and Training Data.** We conduct all experiments using the Qwen3 [Yang et al., 2025] family of models, including Qwen3-0.6B, Qwen3-1.7B, and Qwen3-8B. The training data consist of a hybrid dataset that combines the full DAPO-Math-17K [Yu et al., 2025] corpus with a subset of the AIME benchmark (1983–2022), resulting in several hundred additional high-difficulty mathematical reasoning problems. All RL training is conducted within the VeRL [Sheng et al., 2024] framework, and all models are trained for a single epoch, ensuring that each prompt is used exactly once during training. We use a DAPO-style implementation as the experimental GRPO baseline and implement the proposed variants within the same training framework. DAPO combines the criticfree group-relative update with asymmetric clipping and a token-level loss [Yu et al., 2025]. The experimental implementation divides the capped update numerator by the sampled mean number of active response tokens. The theoretical results concern the maximum-length-normalized updates and fresh conditional sampling; the experiments evaluate the clipping and trajectory-correction mechanisms with sampled-token normalization and trajectory reuse.

**Evaluation.** We evaluate on three mathematical reasoning benchmarks and one coding benchmark: MATH500, the 500-problem subset of MATH introduced by Lightman et al. [2023] from the dataset of Hendrycks et al. [2021]; the 2024 and 2025 American Invitational Mathematics Examinations (AIME24 and AIME25) [Mathematical Association of America, n.d.]; and LiveCodeBench [Jain et al., 2024]. We report Avg@1 on MATH500 and LiveCodeBench. For AIME24 and AIME25, which each contain 30 problems, we report Avg@32.

• **Avg@1:** Standard accuracy computed using greedy decoding, measuring deterministic single-response performance.

• **Avg@32:** Average accuracy over 32 sampled responses per problem, obtained with a temperature of 1.0 and top-p of 1.0. This metric estimates mean accuracy under the specified sampling distribution.

**Training Configuration.** We adopt a total batch size of 128 with a mini-batch size of 32. Each sampled trajectory is reused for four gradient updates before the old policy is refreshed. This configuration enables efficient reuse of collected samples while maintaining stable optimization. Training of Qwen3-1.7B is performed on a single H200 GPU for approximately 24 hours, whereas Qwen3-8B is trained on two H200 nodes for 48 hours. For the larger model, gradient accumulation is applied to ensure that the effective global batch size remains consistent with that of Qwen3-1.7B. Furthermore, to eliminate confounding factors introduced by stochastic data processing, we disable both Dynamic Sampling and Soft Overlong Punishment in all experiments. Unless otherwise specified, all reported results follow this unified experimental configuration.

## A.2 Primary empirical results of TIC-GRPO

As concluded in Sec. 6, our proposed TIC-GRPO consistently outperforms recent advanced GRPO-style baselines [Yu et al., 2025, Zheng et al., 2025] across different model scales. In this section, we further present the training reward and accuracy curves corresponding to the results in Table 1, together with additional experimental evidence that provides a more comprehensive evaluation of TIC-GRPO.

Figure 2 summarizes the primary empirical results on both Qwen3-1.7B and Qwen3-8B models, where each row corresponds to a different model size. For each model, we report the AIME24 Avg@32 accuracy curve (left) alongside the corresponding training reward curve (right), showing the evolution of evaluation accuracy and training reward.

TIC-GRPO attains the largest reported AIME24 scores in Table 1 at both model scales. Figure 2 shows its evaluation accuracy and training reward over the course of optimization. The accuracy curves cross during training, and the relative ordering of training rewards can differ from that of evaluation accuracy.

![](images/page_14_chart_0.jpg)

(a) AIME24 Avg@32 accuracy on Qwen3-1.7B.

![](images/page_14_chart_2.jpg)

(b) Training reward curves on Qwen3-1.7B.

![](images/page_14_chart_4.jpg)

(c) AIME24 Avg@32 accuracy on Qwen3-8B.

![](images/page_14_chart_6.jpg)

(d) Training reward curves on Qwen3-8B.

Figure 2: Training dynamics of different GRPO variants on Qwen3-1.7B and Qwen3-8B models. Left panels show the AIME24 Avg@32 accuracy curves, while right panels report the corresponding training reward curves. Each panel compares the three methods at the recorded training steps.

## A.3 Ablation study

We evaluate component variants of TIC-GRPO on Qwen3-1.7B, using the experimental GRPO baseline for comparison. The variants use the mechanisms introduced in Section 3:

• **GRPO+UB\_Clip**: uses the proposed **up-only clipping mechanism** with sampled-token normalization. It retains separate token-level importance weights and caps their upper tails for either sign of the group-relative advantage. This variant evaluates upper-tail control while retaining token-level weighting.

• **GRPO+Traj\_IS**: replaces the token-level importance sampling used in GRPO with **trajectory-level importance sampling**, while keeping the original optimization procedure unchanged. The full-response likelihood ratio supplies a shared importance weight to the active-token scores within a response, allowing us to assess trajectory-level correction separately from up-only clipping.

• **TIC-GRPO**: combines up-only clipping with trajectory-level importance sampling. The upper cap acts on the shared trajectory weight, so this variant brings both components into the same update. Its comparison with each individual variant measures the empirical benefit of their combination.

Table 2: Ablation study of TIC-GRPO on Qwen3-1.7B. We compare the GRPO baseline with two component variants—up-only clipping (GRPO+UB\_Clip) and trajectory-level importance sampling (GRPO+Traj\_IS)—as well as their combination (TIC-GRPO).

| Method | AIME24(Avg@32) | AIME25(Avg@32) | MATH500(Avg@1) | Live-CodeBench(Avg@1) |
| --- | --- | --- | --- | --- |
|  |  | Qwen3-1.7B |  |  |
| GRPO | 9.17 | 5.31 | 66.6 | 10.67 |
| GRPO+UB_Clip | 10.31 (+1.14) | 6.64 (+1.33) | 67.4 (+0.8) | 11.34 (+0.67) |
| GRPO+Traj_IS | 10.62 (+1.45) | 6.77 (+1.46) | 68.0 (+1.4) | 11.44 (+0.77) |
| TIC-GRPO | 11.77 (+2.60) | 6.98 (+1.67) | 69.8 (+3.2) | 12.11 (+1.44) |

![](images/page_15_chart_2.jpg)

(a) AIME24 Avg@32 accuracy curves during training.

![](images/page_15_chart_4.jpg)

(b) Corresponding training reward curves.

Figure 3: Ablation analysis of TIC-GRPO on Qwen3-1.7B.

Table 2 reports the benchmark scores, and Figure 3 shows the corresponding AIME24 accuracy and training reward curves. Both component variants improve on the GRPO baseline across all four benchmarks. The trajectory-level variant exceeds the up-only clipping variant, attaining scores of 10.62, 6.77, 68.0, and 11.44 on AIME24, AIME25, MATH500, and LiveCodeBench, respectively. Combining the two components raises these scores to 11.77, 6.98, 69.8, and 12.11. Relative to the stronger individual variant, TIC-GRPO therefore gains 1.15 points on AIME24, 0.21 on AIME25, 1.8 on MATH500, and 0.67 on LiveCodeBench. The combined method leads on both mathematical reasoning and coding evaluations, supporting the complementary practical effects of upper-tail clipping and trajectory-level importance correction.

## A.4 Update magnitudes including GSPO

We compare the DAPO-style GRPO baseline, $\mathrm{GRPO_{2}}$ GSPO, and TIC-GRPO on Qwen3-0.6B and Qwen3-1.7B using matched data, optimizer, and training settings as described in Appendix A.1. At each of the first 200 optimizer steps, we record $\lVert \boldsymbol { \theta } _ { k + 1 } - \boldsymbol { \theta } _ { k } \rVert _ { 2 } ^ { 2 }$ , the squared Euclidean distance between the parameter iterates immediately before and after that step. Table 3 reports its mean within each of eight consecutive 25-step intervals, followed by its mean and temporal standard deviation across all 200 steps. The standard deviation summarizes variation across optimizer steps within a run.

The interval summaries follow the optimization process: the first row captures initial updates, while successive rows track how update magnitudes evolve as the policy changes. Because all intervals contain the same number of steps, they contribute equally to the overall mean. The overall temporal standard deviation is computed from individual steps and therefore also reflects fluctuations within each interval. We compare methods within each model scale under the matched setup. Together, the mean and standard deviation describe the typical squared parameter displacement and the stability of its magnitude over the training window.

Table 3: Squared Euclidean distances between consecutive parameter iterates, in units of $1 0 ^ { 6 }$ . Interval rows report temporal means; each overall row reports the mean ± temporal standard deviation across optimizer steps 1–200.

<table><tr><td>Optimizer steps</td><td>GRPO</td><td> $\mathrm { G R P O _ { 2 } }$ </td><td>GSPO</td><td>TIC-GRPO</td></tr><tr><td colspan="5">Qwen3-0.6B</td></tr><tr><td>1-25</td><td>26.33</td><td>31.63</td><td>26.93</td><td>23.54</td></tr><tr><td>26-50</td><td>45.29</td><td>52.39</td><td>45.02</td><td>29.09</td></tr><tr><td>51-75</td><td>48.37</td><td>40.25</td><td>41.40</td><td>28.02</td></tr><tr><td>76-100</td><td>32.09</td><td>31.88</td><td>31.81</td><td>26.54</td></tr><tr><td>101-125</td><td>30.70</td><td>30.42</td><td>28.91</td><td>25.50</td></tr><tr><td>126-150</td><td>32.51</td><td>25.96</td><td>33.17</td><td>25.63</td></tr><tr><td>151-175</td><td>25.46</td><td>25.76</td><td>28.77</td><td>26.06</td></tr><tr><td>176-200</td><td>29.73</td><td>30.17</td><td>30.39</td><td>25.97</td></tr><tr><td>Overall</td><td> $3 3 . 8 1 \pm 1 1 . 1 4$ </td><td> $3 3 . 5 6 \pm 1 0 . 6 6$ </td><td> $3 3 . 3 0 \pm 9 . 0 3$ </td><td> $2 6 . 2 9 \pm 2 . 7 8$ </td></tr><tr><td colspan="5">Qwen3-1.7B</td></tr><tr><td>1-25</td><td>88.29</td><td>85.75</td><td>98.23</td><td>78.71</td></tr><tr><td>26-50</td><td>143.71</td><td>172.75</td><td>150.52</td><td>91.61</td></tr><tr><td>51-75</td><td>139.63</td><td>163.99</td><td>168.42</td><td>84.64</td></tr><tr><td>76-100</td><td>128.41</td><td>118.50</td><td>117.31</td><td>81.83</td></tr><tr><td>101-125</td><td>117.28</td><td>88.70</td><td>88.94</td><td>77.17</td></tr><tr><td>126-150</td><td>102.50</td><td>87.26</td><td>81.86</td><td>78.69</td></tr><tr><td>151-175</td><td>94.98</td><td>95.76</td><td>76.61</td><td>76.94</td></tr><tr><td>176-200</td><td>94.46</td><td>86.62</td><td>92.60</td><td>75.63</td></tr><tr><td>Overall</td><td> $1 1 3 . 6 6 \pm 2 6 . 5 7$ </td><td> $1 1 2 . 4 1 \pm 3 7 . 9 0$ </td><td> $1 0 9 . 3 1 \pm 3 7 . 1 8$ </td><td> $8 0 . 6 5 \pm 8 . 8 6$ </td></tr></table>

TIC-GRPO has the smallest overall mean and temporal standard deviation among the four methods at both model scales. Relative to GSPO, its mean is lower by about 21% on Qwen3-0.6B and 26% on Qwen3-1.7B, while its temporal standard deviation is lower by about 69% and 76%, respectively. The interval means also show the smaller update magnitudes during steps 26–75: GSPO reaches 45.02 and 41.40 on Qwen3-0.6B, versus 29.09 and 28.02 for TIC-GRPO; on Qwen3-1.7B, the corresponding values are 150.52 and 168.42 for GSPO, versus 91.61 and 84.64 for TIC-GRPO.

## B Score moments and objective geometry

**Lemma B.1** (Score moments). Under Assumption 4.1, at every active prefix,

$$
\| g _ { t } ^ { \theta } \| ^ { 2 } \leq - 2 L \operatorname { l o g } \mathbb { P } _ { \theta } ( s _ { t } \mid s _ { t - 1 } ) ,\tag{15}
$$

$$
\left\| \mathbb { E } _ { \theta } [ g _ { t } ^ { \theta } ( g _ { t } ^ { \theta } ) ^ { \top } \mid s _ { t - 1 } ] \right\| _ { \operatorname { o p } } \leq L , \qquad \mathbb { E } _ { \theta } [ \| g _ { t } ^ { \theta } \| ^ { 2 } \mid s _ { t - 1 } ] \leq 2 L \operatorname { l o g } | \mathcal { V } | .\tag{16}
$$

Consequently, for each prompt,

$$
\left\| \mathbb { E } _ { \theta } [ G _ { T } ^ { \theta } ( G _ { T } ^ { \theta } ) ^ { \top } \mid c ] \right\| _ { \operatorname { o p } } \leq L \: \mathbb { E } _ { \theta } [ | s _ { T } | \mid c ] , \qquad \mathbb { E } _ { \theta } [ \| G _ { T } ^ { \theta } \| ^ { 2 } \mid c ] \leq 2 L \operatorname { l o g } \left| \mathcal { V } \right| \mathbb { E } _ { \theta } [ \left| s _ { T } \right| \mid c ] .\tag{17}
$$

Proof. The negative log probability is nonnegative and has an L-Lipschitz gradient on the parameter space. The descent inequality evaluated one gradient step of length 1/L away gives (15) when $L > 0$ If $L = 0$ , a globally affine nonnegative negative log probability has zero gradient, so every asserted inequality is immediate.

For the directional Fisher estimate, restrict the finite next-token probability vector to any line in parameter space. Its log derivatives are Lipschitz. Differentiating the normalization identity twice at the almost-everywhere points of second differentiability shows that the expected squared directional score is the negative expected directional second derivative of the log probability. The latter is bounded by L times the squared norm of the direction. Continuity of the finite sum of squared scores extends this bound to every point of the line. This proves the operator-norm assertion. Taking the expectation in (15) and using the entropy bound for a distribution on $| \mathcal { V } |$ symbols proves the trace assertion.

The conditional mean of $g _ { t } ^ { \theta }$ is zero, since the derivatives of the next-token probabilities sum to zero. For $i < j , g _ { i } ^ { \theta }$ is measurable before token $j ,$ so conditioning on that prefix gives

$$
\mathbb { E } _ { \theta } [ g _ { i } ^ { \theta } ( g _ { j } ^ { \theta } ) ^ { \top } \mid c ] = 0 .
$$

The active-token indicator is determined by the preceding prefix. Thus the diagonal terms in the second moment of the stopped sum are bounded by the one-token estimates times the expected number of active transitions. This proves both inequalities in Eq. (17) and Property 4.1. The action that terminates the response is included; only subsequent padding transitions have zero score.

**Lemma B.2** (Stopped normalized score). For each prompt,

$$
\left\| \mathbb { E } _ { \theta } \left[ \frac { G _ { T } ^ { \theta } ( G _ { T } ^ { \theta } ) ^ { \top } } { | s _ { T } | ^ { 2 } } \right| c \right] \biggr \| _ { \operatorname { o p } } \leq L \sum _ { t = 1 } ^ { T } \frac { 1 } { t ^ { 2 } } .\tag{18}
$$

Its trace is at most 2L log $\begin{array} { r } { | \mathcal { V } | \sum _ { t = 1 } ^ { T } t ^ { - 2 } } \end{array}$

Proof. Telescope the squared projection of the partial score sum divided by the square of its time index, stopping at $| s _ { T } |$ . The mixed term with the next increment has zero conditional mean. The coefficient of the preceding squared projection is $t ^ { - 2 } - ( t - 1 ) ^ { - 2 } \leq 0$ for $t \geq 2$ . After treating $t = 1$ separately, the directional conditional bound (16) gives (18). The event that token t is active is measurable before that token is sampled, so the stopping indicators preserve the conditional calculation. The same telescoping argument applied to the squared norm and the trace bound proves the trace assertion. □

**Lemma B.3** (Reward geometry). For all parameters $\theta , \theta ^ { \prime } ,$

$$
\begin{aligned} { \| \nabla J ( \theta ) \| ^ { 2 } \leq R ^ { 2 } L \mathop { \mathbb { E } _ { \theta } } [ | s _ { T } | ] \leq R ^ { 2 } L T , \qquad \| \nabla J ( \theta ^ { \prime } ) - \nabla J ( \theta ) \| \leq 2 R L T \| \theta ^ { \prime } - \theta \| . } \\ \end{aligned}\tag{19}
$$

Proof. The policy-gradient identity and the directional form of the first inequality in Eq. (17) give the first bound in Eq. (19) by Cauchy–Schwarz, using $| r | \leq R$ and then averaging over prompts.

The trajectory score is $L | s _ { T } |$ -Lipschitz. Along any line segment, differentiating the reward gradient almost everywhere gives the expected reward times the trajectory-score derivative plus the expected reward times the outer product of the trajectory score applied to the parameter direction. Their expected absolute projections onto a unit direction are bounded, respectively, by RL E<sub>θ</sub> |s<sub>T</sub> | and $\bar { R L }   \mathbb { E } _ { \theta } \left| s _ { T } \right|$ , times the norm of the parameter direction. The first uses score Lipschitzness; the second uses directional Fisher and Cauchy–Schwarz. Integration proves the second bound in Eq. (19). Finite response supports justify the calculation for each prompt, and the uniform bound 2RLT permits averaging over prompts. Derivatives along the segment suffice; ambient second differentiability at every point is not required. □

## C Empirical covariance and block convergence

**Theorem C.1** (TIC-GRPO and GRPO<sub>2</sub> convergence). Under Assumptions 4.1 and 4.2 and the conditional sampling protocol, let $N   \geq   2 ,   K   \geq   1 ,   B   \geq   1 ,   | G |   \geq   2 ,$ , and $| \mathcal { V } | \geq 2 .$ . For $0 < \eta \leq$ $( 1 2 8 R L K ) ^ { - 1 }$ , TIC-GRPO satisfies

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 2 4 T [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { \eta K ( N - 1 ) } } \\ { } & { { } \quad + \left( 1 - \frac { 1 } { | G | } \right) ^ { 2 } R ^ { 2 } L c _ { + } T \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) \left[ 4 8 R L K \eta + 3 9 2 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 } \right] . } \\ \end{aligned}\tag{20}
$$

Under the same conditions, $G R P O _ { 2 }$ satisfies

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 2 4 T [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { \eta K ( N - 1 ) } } \\ { } & { { } \quad + \left( 1 - \frac { 1 } { | G | } \right) ^ { 2 } R ^ { 2 } L c _ { + } T ^ { 2 } \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) \left[ 4 8 R L K \eta + 3 9 2 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 } \right] . } \\ \end{aligned}\tag{21}
$$

Each method selects its own constant step size. For a positive initial gap, minimizing its respective displayed bound over $0 < \eta \leq ( 1 2 8 R L K ) ^ { - 1 }$ yields, for TIC-GRPO,

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 6 1 4 4 R ^ { 2 } L T } { N - 1 } + 1 0 2 \left( 1 - \frac { 1 } { | G | } \right) R ^ { 2 } L T \sqrt { \frac { c _ { + } } { N - 1 } \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) } , } \\ \end{aligned}\tag{22}
$$

and, for $G R P O _ { 2 }$

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 6 1 4 4 R ^ { 2 } L T } { N - 1 } + 1 0 2 \left( 1 - \frac { 1 } { | G | } \right) R ^ { 2 } L T \sqrt { \frac { c _ { + } T } { N - 1 } \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) } . } \\ \end{aligned}\tag{23}
$$

The same two bounds hold for a zero initial gap with the explicit positive step choices given below.

All inner-step conditional expectations in this appendix are given $\mathcal { F } _ { n , k }$ . In particular, the current and old parameters are fixed before drawing the next batch. Token sums include only active transitions, and the normalizing denominator is the deterministic maximum length T.

## C.1 Moments of the capped score features

For the TIC feature, the inequality $( \rho _ { 0 : T } ^ { + } ) ^ { 2 } \leq c _ { + } \rho _ { 0 : T }$ changes the entire response law. Lemma B.1 then gives, for every prompt,

$$
\begin{aligned} { } & { { } \left\| \mathbb { E } _ { \theta _ { n , 0 } } \Big [ ( \rho _ { 0 : T } ^ { + } ) ^ { 2 } G _ { T } ^ { \theta _ { n , k } } ( G _ { T } ^ { \theta _ { n , k } } ) ^ { \top } \mid c \Big ] \right\| _ { \operatorname { o p } } \leq c _ { + } L T , } \\ { } & { { } \mathbb { E } _ { \theta _ { n , 0 } } \Big [ ( \rho _ { 0 : T } ^ { + } ) ^ { 2 } \| G _ { T } ^ { \theta _ { n , k } } \| ^ { 2 } \mid c \Big ] \leq 2 c _ { + } L T \operatorname { l o g } | \mathcal { V } | . } \\ \end{aligned}\tag{24}
$$

The current-policy trajectory-score identity is applied after the change of measure. It applies to the score before multiplication by the reward or the empirical advantage.

For $\mathrm{GRPO_{2}}$ , Cauchy–Schwarz for the $T$ token positions gives the positive-semidefinite matrix inequality

$$
\left( \sum _ { t = 1 } ^ { T } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } \right) \left( \sum _ { t = 1 } ^ { T } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } \right) ^ { \top } \preceq T \sum _ { t = 1 } ^ { T } ( \rho _ { t } ^ { + } ) ^ { 2 } g _ { t } ^ { \theta _ { n , k } } ( g _ { t } ^ { \theta _ { n , k } } ) ^ { \top } .
$$

At an active old-policy prefix, $( \rho _ { t } ^ { + } ) ^ { 2 } \leq c _ { + } \rho _ { t }$ changes only the next-token law. The directional bound in (16) gives an operator norm at most $c _ { \pm } L$ for each term; its trace is at most $2 c _ { + } L \log | \mathcal { V } |$ . Summing the T positions proves

$$
\left\| \mathbb { E } _ { \theta _ { n , 0 } } \left[ \left( \sum _ { t = 1 } ^ { T } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } \right) \left( \sum _ { t = 1 } ^ { T } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } \right) ^ { \top } \mid c \right] \right\| _ { \operatorname { o p } } \leq c _ { + } L T ^ { 2 } ,
$$

$$
\mathbb { E } _ { \theta _ { n , 0 } } \Bigg [ \Bigg \| { \sum _ { t = 1 } ^ { T } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } } \Bigg \| ^ { 2 } \mid c \Bigg ] \leq 2 c _ { + } L T ^ { 2 } \operatorname { l o g } | \mathcal { V } | .\tag{25}
$$

This calculation bounds the complete token sum, including its cross terms, by a sum of single-token second moments.

## C.2 The empirical baseline and the batch variance

The empirical covariance in a response group has expectation $1 - | G | ^ { - 1 }$ times the population rewardfeature covariance. To verify this, expand the empirical reward mean: among its $| G | ^ { 2 }$ products, |G| contain a reward and feature from the same response, while the other $| G | ( | G | \stackrel { \cdot } { - } 1 )$ contain independent responses from that prompt. Consequently,

$$
\begin{aligned} { \mathbb { E } [ \widehat { G } _ { \operatorname { T I C } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] } & { { } = \frac { 1 - | G | ^ { - 1 } } { T } \mathop { \mathbb { E } _ { \theta _ { n , 0 } } } \Bigl [ ( r ( s _ { T } ) - \mu _ { \theta _ { n , 0 } , c } ) \rho _ { 0 : T } ^ { + } G _ { T } ^ { \theta _ { n , k } } \Bigr ] \: , } \\ { \mathbb { E } [ \widehat { G } _ { \operatorname { G R P O _ { 2 } } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] } & { { } = \frac { 1 - | G | ^ { - 1 } } { T } \mathop { \mathbb { E } _ { \theta _ { n , 0 } } } \left[ ( r ( s _ { T } ) - \mu _ { \theta _ { n , 0 } , c } ) \sum _ { t = 1 } ^ { T } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } \right] . } \\ \end{aligned}\tag{26}
$$

The expectation on the right includes the prompt draw.

Here is a finite-sample variance calculation retaining the same-group baseline. Write the empirical covariance as $1 - | \dot { G } | ^ { - 1 }$ times the average over unordered pairs of distinct responses of the product of the reward difference and the feature difference, divided by two. Each pair term has squared-norm expectation at most $4 R ^ { 2 }$ times the single-response feature second moment: the reward difference is at most $2 R ,$ and the expected squared feature difference is at most four times that moment. Disjoint pairs are independent. For a fixed pair, precisely $2 | G | - 3$ pairs, including itself, intersect it. Cauchy–Schwarz for the covariance of intersecting pairs and

$$
\frac { 2 | G | - 3 } { \binom { | G | } { 2 } } \leq \frac { 4 } { | G | }
$$

therefore bound the group variance by $1 6 ( 1 - | G | ^ { - 1 } ) ^ { 2 } R ^ { 2 } / | G |$ times the single-response feature second moment. This also covers $| G | \stackrel { \cdot } { = } 2$

The squared norm of each population reward-feature covariance is at most $R ^ { 2 }$ times the operator norm of the feature second-moment matrix. Indeed, project onto an arbitrary unit direction, apply Cauchy–Schwarz to the centered reward and the projected feature, and use $\mathrm { \tilde { V a r } } ( r \mid c ) \leq R ^ { 2 }$ . The bound is uniform over directions, so it bounds the norm of the mean vector without a trace factor.

Condition on the complete list of sampled prompt occurrences. The conditional mean of the batch is the average of the corresponding population group means. Independence of the $B$ prompt draws bounds the variance of that average by $B ^ { - 1 }$ times the preceding squared-mean bound. For the remaining within-group fluctuations, Jensen’s inequality across the B groups bounds the conditional squared norm of their average by the average of their conditional squared norms. The latter step permits arbitrary dependence between groups. The two fluctuations are orthogonal in expectation because the second has conditional mean zero given the prompt list. Applying the group calculation and (24)–(25), and dividing by $T ^ { 2 }$ , yields

$$
\mathbb { E } \bigg [ \Big \| \widehat { G } _ { \operatorname { T I C } } ^ { ( n , k ) } - \mathbb { E } [ \widehat { G } _ { \operatorname { T I C } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \Big \| ^ { 2 } \bigg | \mathcal { F } _ { n , k } \bigg ] \leq \frac { ( 1 - | G | ^ { - 1 } ) ^ { 2 } R ^ { 2 } c _ { + } L } { T } \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) ,\tag{27}
$$

$$
\mathbb { E } \bigg [ \Big \| \widehat { G } _ { \operatorname { G R P O } _ { 2 } } ^ { ( n , k ) } - \mathbb { E } [ \widehat { G } _ { \operatorname { G R P O } _ { 2 } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \Big \| ^ { 2 } \bigg | \mathcal { F } _ { n , k } \bigg ] \leq ( 1 - | G | ^ { - 1 } ) ^ { 2 } R ^ { 2 } c _ { + } L \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) .\tag{28}
$$

## C.3 Stability of the actual mean update

At $\theta _ { n , k } = \theta _ { n , 0 }$ , both ratios equal one, so both expectations in (26) equal $( 1 - | G | ^ { - 1 } ) \nabla J ( \theta _ { n , 0 } ) / T$ We bound the change of these complete population means along the parameter segment from $\theta _ { n , 0 }$ to $\theta _ { n , k }$ , with the old response law and its reward mean held fixed.

For TIC, the derivative of the capped score feature has two terms: the capped ratio times the directional derivative of the trajectory score, and, where the ratio is below the cap, the ratio times the trajectory-score outer product applied to the parameter direction. For each fixed unit projection direction, the old-law expected absolute projection of the first term is bounded by $L T$ times the norm of the parameter direction. This uses the trajectory-score Lipschitz constant $\dot { L } | s _ { T } |$ , the inequality $\rho _ { 0 : T } ^ { + }   \leq   \rho _ { 0 : T }$ , and a full change of measure. The second term has the same bound, by the first inequality in Eq. (17) and Cauchy–Schwarz under the current response law.

For $\mathrm{GRPO_{2}}$ apply this derivative calculation separately at every active old-policy prefix. The first term, the capped ratio times the token-score derivative, has expected absolute projection at most L times the norm of the parameter direction. In the second term, the ratio derivative is zero above the cap; below the cap, a next-token change of measure and (16) give the same bound. Summing at most $T$ active tokens bounds the expected absolute projection of the complete feature derivative by 2LT times that norm. Multiplication by $\lvert r - \mu _ { \theta _ { n , 0 } , c } \rvert \leq 2 R$ is valid even though the reward depends on the entire response.

These derivative calculations hold almost everywhere along the segment. Lipschitz scores are absolutely continuous there; each probability and its capped ratio are locally absolutely continuous. On a level set where the ratio equals the cap, its segment derivative vanishes almost everywhere. Finite next-token and response supports justify each conditional differentiation. The bounds just obtained are uniform over prompts and along the segment, so integration and prompt averaging are legitimate. For either $\mathsf { A } \in \widetilde { \{ \mathrm { T I C } , \mathrm { G R P O _ { 2 } } \} }$ they prove

$$
\left\| \mathbb { E } [ \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] - \frac { 1 - | G | ^ { - 1 } } { T } \nabla J ( \theta _ { n , 0 } ) \right\| \leq 4 R L \| \theta _ { n , k } - \theta _ { n , 0 } \| .\tag{29}
$$

This estimate holds also at $c _ { + } = 1$

Decomposing a second moment into variance and squared mean, applying (29), and using $( 1 -$ $| G | ^ { - 1 } ) ^ { \hat { 2 } } \leq 1$ gives

$$
\begin{aligned} { \mathop { { T } } \mathbb { E } [ \| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \| ^ { 2 } \mid \mathcal { F } _ { n , k } ] } & { { } \leq \frac { 4 } { T } \| \nabla J ( \theta _ { n , 0 } ) \| ^ { 2 } + 3 2 R ^ { 2 } L ^ { 2 } T \| \theta _ { n , k } - \theta _ { n , 0 } \| ^ { 2 } } \\ { } & { { } \quad + \mathop { { T } } \mathbb { E } \biggl [ \left\| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } - \mathbb { E } [ \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \right\| ^ { 2 } \biggr | \mathcal { F } _ { n , k } \biggr ] \: . } \\ \end{aligned}\tag{30}
$$

## C.4 Block ascent and all inner iterates

For either method, the update recursion implies the pathwise bound

$$
T \| \theta _ { n , k } - \theta _ { n , 0 } \| ^ { 2 } \leq \eta ^ { 2 } k \sum _ { j = 0 } ^ { k - 1 } T \| \widehat { G } _ { \mathsf { A } } ^ { ( n , j ) } \| ^ { 2 } .
$$

Summing over $k$ and noting that each earlier moment has coefficient at most $K ( K - 1 ) / 2$ gives

$$
\sum _ { k = 0 } ^ { K - 1 } \mathbb { E } [ T \| \theta _ { n , k } - \theta _ { n , 0 } \| ^ { 2 } ] \leq \eta ^ { 2 } \frac { K ( K - 1 ) } { 2 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } [ T \| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \| ^ { 2 } ] .\tag{31}
$$

Since $R L K \eta \leq 1 / 1 2 8$ the coefficient $3 2 R ^ { 2 } L ^ { 2 } \eta ^ { 2 } K ( K - 1 ) / 2$ is at most $1 / 1 0 2 4$ . Substitute (31) into the sum of (30) and absorb the displacement contribution on the left. The coefficient remaining on the left is at least $1 - 1 / 1 0 2 4$ , whose reciprocal is at most two. The result is

$$
\begin{aligned} { } & { { } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } [ T \| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \| ^ { 2 } ] \leq \frac { 8 K } { T } \mathop { \mathbb { E } } \| \nabla J ( \theta _ { n , 0 } ) \| ^ { 2 } } \\ { } & { { } \quad + 2 T \sum _ { k = 0 } ^ { K - 1 } \mathop { \mathbb { E } } \left\| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } - \mathop { \mathbb { E } } [ \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \right\| ^ { 2 } . } \\ \end{aligned}\tag{32}
$$

These quantities are finite by the uniform feature second moments and the finite update recursion.

For $| G | \geq 2 ,$ , Young’s inequality and (29) give

$$
\begin{aligned} { } & { { } \left\langle \nabla J ( \theta _ { n , 0 } ) , \mathbb { E } [ \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \right\rangle } \\ { } & { { } \quad \geq \frac { \| \nabla J ( \theta _ { n , 0 } ) \| ^ { 2 } } { 4 T } - 1 6 R ^ { 2 } L ^ { 2 } T \| \theta _ { n , k } - \theta _ { n , 0 } \| ^ { 2 } . } \\ \end{aligned}\tag{33}
$$

In detail, the leading coefficient is at least $1 / ( 2 T )$ , and $4 R L \| \nabla J ( \theta _ { n , 0 } ) \| \| \theta _ { n , k } - \theta _ { n , 0 } \|$ is at most $\| \nabla J ( \theta _ { n , 0 } ) \| ^ { 2 } / \bar { ( 4 T ) + 1 6 R ^ { 2 } L ^ { 2 } T } \| \theta _ { n , k } - \theta _ { n , 0 } \dot { } \| ^ { 2 }$

Apply the 2RLT smoothness of J to the complete block update. Cauchy–Schwarz across its K steps, followed by (33) and (31), yields

$$
\begin{aligned} { } & { { } \mathbb { E } [ J ( \theta _ { n + 1 , 0 } ) - J ( \theta _ { n , 0 } ) ] } \\ { } & { { } \geq \frac { \eta K } { 4 T } \operatorname { \mathbb { E } } \| \nabla J ( \theta _ { n , 0 } ) \| ^ { 2 } - \eta \left[ R L K \eta + 8 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 } \right] \sum _ { k = 0 } ^ { K - 1 } \operatorname { \mathbb { E } } [ T \| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \| ^ { 2 } ] . } \\ \end{aligned}\tag{34}
$$

The bracket is at most $1 / 6 4$ . Inserting (32) leaves a gradient coefficient at least $\eta K / ( 8 T )$ . Sum over outer blocks and telescope J, using $J ( \theta _ { N , 0 } ) \leq J ^ { * }$ . This proves

$$
\begin{aligned} { } & { { } \frac { 1 } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \frac { \mathbb { E } \left\| \nabla J ( \theta _ { n , 0 } ) \right\| ^ { 2 } } { T } \leq \frac { 8 [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { \eta K ( N - 1 ) } } \\ { } & { { } \quad + \frac { 1 6 T [ R L K \eta + 8 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 } ] } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } - \mathbb { E } [ \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \right\| ^ { 2 } . } \\ \end{aligned}\tag{35}
$$

Finally, objective-gradient Lipschitzness implies

$$
\begin{aligned} { \| \nabla J ( \theta _ { n , k } ) \| ^ { 2 } \leq 2 \| \nabla J ( \theta _ { n , 0 } ) \| ^ { 2 } + 8 R ^ { 2 } L ^ { 2 } T ^ { 2 } \| \theta _ { n , k } - \theta _ { n , 0 } \| ^ { 2 } . } \\ \end{aligned}
$$

Using (31) and (32) to sum the second term gives

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 2 + 3 2 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 } } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , 0 } ) \right\| ^ { 2 } } \\ { } & { { } \quad + \frac { 8 R ^ { 2 } L ^ { 2 } T ^ { 2 } K ( K - 1 ) \eta ^ { 2 } } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } - \mathbb { E } [ \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \right\| ^ { 2 } . } \\ \end{aligned}
$$

The anchor-gradient coefficient $2 + 3 2 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 }$ is at most three. Substitution of (35) therefore gives

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 2 4 T [ J ^ { \ast } - J ( \theta _ { 1 , 0 } ) ] } { \eta K ( N - 1 ) } } \\ { } & { { } \quad + \frac { T ^ { 2 } [ 4 8 R L K \eta + 3 9 2 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 } ] } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } - \mathbb { E } [ \widehat { G } _ { \mathsf { A } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \right\| ^ { 2 } . } \\ \end{aligned}\tag{36}
$$

The coefficient 392 equals $3 \cdot 1 6 \cdot 8 + 8$ . Inserting (27) proves (20), and inserting (28) proves (21).

## C.5 Separate step-size optimization

For a positive initial gap, each right-hand side in (20) and (21) is strictly convex in $\eta > 0$ , being a positive multiple of $1 / \eta$ plus a positive linear term and a nonnegative quadratic term. It diverges at both ends of this interval. For TIC, its unique positive stationary point solves

$$
\begin{aligned} { \frac { 2 4 [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { K ( N - 1 ) } } & { { } = \left( 1 - \frac { 1 } { | G | } \right) ^ { 2 } R ^ { 2 } L c _ { + } \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) } \\ { } & { { } \quad \times \left[ 4 8 R L K \eta ^ { 2 } + 7 8 4 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 3 } \right] . } \\ \end{aligned}
$$

The $\mathrm{GRPO_{2}}$ equation has one additional factor $T$ on the right. For each algorithm, the minimizer over the sufficient step interval is its own stationary point capped at $( 1 2 8 R \tilde { L K } ) ^ { - 1 }$

To obtain closed bounds with explicit parameter dependence, observe on this interval that

$$
4 8 R L K \eta + 3 9 2 R ^ { 2 } L ^ { 2 } K ( K - 1 ) \eta ^ { 2 } \leq 5 2 R L K \eta .
$$

For TIC choose the admissible witness

$$
\eta = \frac { 1 } { R L K } \operatorname* { m i n } \left\{ \frac { 1 } { 1 2 8 } , \sqrt { \frac { 2 4 [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { 5 2 R ( N - 1 ) ( 1 - | G | ^ { - 1 } ) ^ { 2 } c _ { + } ( B ^ { - 1 } + 3 2 \operatorname { l o g } | \mathcal { V } | / | G | ) } } \right\} .
$$

For $\mathrm{GRPO_{2}}$ , insert an additional factor $T$ in the denominator inside the square root. If the square-root choice is admissible, the inverse-step and linear terms are equal. If the cap is active, the linear term at the cap is at most the geometric mean of their two coefficients. These two cases show that the respective minimized bounds are at most

$$
\begin{aligned} { } & { { } \frac { 3 0 7 2 R L T [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { N - 1 } } \\ { } & { { } \quad + 7 2 \left( 1 - \frac { 1 } { | G | } \right) R ^ { 3 / 2 } L T \sqrt { \frac { c _ { + } [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { N - 1 } \left( \frac { 1 } { B } + \frac { 3 2 \operatorname { l o g } | \mathcal { V } | } { | G | } \right) } . } \\ \end{aligned}
$$

for <u>TIC, a</u>nd the same expression with one additional T inside the square root for $\mathrm{GRPO_{2}}$ . Here $2 { \sqrt { 2 4 \cdot 5 2 } } < 7 2$ . Using $J ^ { * } - J ( \theta _ { 1 , 0 } ) \leq 2 R$ and $7 2 { \sqrt { 2 } } < 1 0 2$ proves (22)–(23). For a zero initial gap, replace the gap by 2R in the witness step choices. They are then strictly positive and give the same uniform bounds directly. All step choices refer to the respective algorithm’s own run and deterministic bound.

## D Per-response normalization and GRPO

**Theorem D.1** (GRPO convergence). Under Assumptions 4. $. I { - } 4 . 2$ and the conditional sampling protocol, let $N \geq 2 ,   B \geq 1 ,   | \tilde { G | } \geq 2 ,   \eta > 0 ,$ , and $\epsilon _ { l o w } , \epsilon _ { h i g h } > 0 .$ . For $K \geq 2 ,$ , original GRPO satisfies

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , k } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 4 T \big ( J ^ { * } - J ( \theta _ { 1 , 0 } ) \big ) } { \eta ( N - 1 ) K } + \frac { 1 6 R ^ { 3 } L ^ { 2 } T ^ { 2 } \eta } { \operatorname { e } ( N - 1 ) } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } [ \mathcal { M } _ { n } ^ { 2 } ] } \\ { } & { { } \quad + 8 T R ^ { 2 } ( L T ) ^ { 3 / 2 } \eta \left( 3 + \operatorname* { m a x } \left\{ 1 , \frac { 3 } { 2 \operatorname* { m i n } \{ \epsilon _ { { l o w } } , \epsilon _ { { h i g h } } \} } \right\} \right) \sqrt { \frac { ( K - 1 ) ( 2 K - 1 ) } { 6 } } } \\ { } & { { } \quad \times \sqrt { \frac { 4 R ^ { 2 } L } { \operatorname { e } ( N - 1 ) } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } [ \mathcal { M } _ { n } ^ { 2 } ] } } \\ { } & { { } \quad + \frac { 8 R ^ { 2 } L T } { N - 1 } \left( \sum _ { t = 1 } ^ { T } \frac { 1 } { t ^ { 2 } } \right) \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \left[ \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } [ | S _ { T } | ] } } \right] . } \\ \end{aligned}\tag{37}
$$

The inverse-probability moments are evaluated along the run at step size η. The bound is interpreted in the extended real sense, allowing infinite inverse-probability moments. For $K = 1 ,$ , every update is on policy and

$$
\begin{aligned} { } & { { } \frac { 1 } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , 0 } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 4 T [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { \eta ( N - 1 ) } + 8 R ^ { 3 } L ^ { 2 } T ^ { 2 } \eta \operatorname { l o g } | \mathcal { V } | \sum _ { t = 1 } ^ { T } t ^ { - 2 } } \\ { } & { { } \quad + \frac { 8 R ^ { 2 } L T } { N - 1 } \left( \sum _ { t = 1 } ^ { T } t ^ { - 2 } \right) \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \Bigg [ \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } \Bigg ] . } \\ \end{aligned}\tag{38}
$$

For a positive initial gap, the step size

$$
\eta = \sqrt { \frac { J ^ { * } - J ( \theta _ { 1 , 0 } ) } { 2 R ^ { 3 } L ^ { 2 } T ( N - 1 ) \operatorname { l o g } | \mathcal { V } | \sum _ { t = 1 } ^ { T } t ^ { - 2 } } } ,
$$

minimizes the first two terms of (38), giving

$$
\begin{aligned} { } & { { } \frac { 1 } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , 0 } ) \right\| ^ { 2 } } \\ { } & { { } \leq 8 \sqrt { 2 } \thinspace R ^ { 3 / 2 } L T ^ { 3 / 2 } \sqrt { \frac { [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] \operatorname { l o g } | \mathcal { V } | \sum _ { t = 1 } ^ { T } t ^ { - 2 } } { N - 1 } } } \\ { } & { { } \quad + \frac { 8 R ^ { 2 } L T } { N - 1 } \left( \sum _ { t = 1 } ^ { T } t ^ { - 2 } \right) \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \left[ \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } \right] . } \\ \end{aligned}\tag{39}
$$

For zero initial gap, $\eta = 1 / \sqrt { T ( N - 1 ) }$ gives

$$
\begin{aligned} { } & { { } \frac { 1 } { N - 1 } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \left\| \nabla J ( \theta _ { n , 0 } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 8 R ^ { 3 } L ^ { 2 } T ^ { 3 / 2 } \operatorname { l o g } | \mathcal { V } | } { \sqrt { N - 1 } } \sum _ { t = 1 } ^ { T } t ^ { - 2 } } \\ { } & { { } \quad + \frac { 8 R ^ { 2 } L T } { N - 1 } \left( \sum _ { t = 1 } ^ { T } t ^ { - 2 } \right) \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \Bigg [ \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } \Bigg ] \: . } \\ \end{aligned}\tag{40}
$$

Each length term is evaluated along the run generated by its respective step choice. $\mathit { I f } \left| \mathcal { V } \right| = 1$ , the objective gradient and initial gap are zero, so only the zero-gap branch applies.

Away from a clipping threshold, the multiplier in the first expression of Eq. (9) is

$$
m _ { t } ^ { \operatorname { G R P O } } = \left\{ \begin{matrix} { \rho _ { t } \operatorname { \mathbf { 1 } } \{ \rho _ { t } \leq 1 + \epsilon _ { \operatorname { h i g h } } \} , } & { A _ { c } ( s _ { T } ) \geq 0 , } \\ { \rho _ { t } \operatorname { \mathbf { 1 } } \{ \rho _ { t } \geq 1 - \epsilon _ { \operatorname { l o w } } \} , } & { A _ { c } ( s _ { T } ) < 0 . } \\ \end{matrix} \right.
$$

At a threshold the multiplier is any value between the adjacent one-sided values. Thus $0 \leq m _ { t } ^ { \mathrm { G R P O } } \leq$ $\rho _ { t } ,$ , including thresholds. The algorithm averages $Z _ { \mathrm { G R P O } }$ over the actual prompt and response weights.

**Lemma D.1** (The old-policy GRPO mean). For positive clipping margins,

$$
\begin{aligned} { } & { { } \mathbb { E } \left[ \widehat { G } _ { \operatorname { G R P O } } ^ { ( k ) } ( \theta _ { n , 0 } , \theta _ { n , 0 } ) \bigg | \mathcal { F } _ { n , k } \right] } \\ { } & { { } = \left( 1 - \frac { 1 } { | G | } \right) \frac { \nabla J ( \theta _ { n , 0 } ) } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } } \\ { } & { { } \quad + \left( 1 - \frac { 1 } { | G | } \right) \mathbb { E } _ { \theta _ { n , 0 } } \left[ \left( \frac { 1 } { | s _ { T } | } - \frac { 1 } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } \right) ( r ( s _ { T } ) - \mu _ { \theta _ { n , 0 } , c } ) G _ { T } ^ { \theta _ { n , 0 } } \right] . } \\ \end{aligned}\tag{41}
$$

The squared norm of the last expectation, including its prefactor, is at most

$$
4 \left( 1 - \frac { 1 } { | G | } \right) ^ { 2 } R ^ { 2 } L \left( \sum _ { t = 1 } ^ { T } \frac { 1 } { t ^ { 2 } } \right) \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { ( \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] ) ^ { 2 } } .\tag{42}
$$

Proof. At the old parameter every ratio equals one and lies in the interior of each active clipping branch. Expand the empirical reward mean in each group’s update. Among the $| G | ^ { 2 }$ pairs of a reward and a trajectory score divided by length, |G| pairs use the same response and $\widetilde { | G | } ( | G | - 1 )$ use independent responses from the same prompt. This gives exactly

$$
\left( 1 - \frac { 1 } { | G | } \right) \mathbb { E } _ { \theta _ { n , 0 } } \left[ ( r ( s _ { T } ) - \mu _ { \theta _ { n , 0 } , c } ) \frac { G _ { T } ^ { \theta _ { n , 0 } } } { | s _ { T } | } \right] .
$$

Adding and subtracting the reciprocal joint mean length gives (41), because the old trajectory score has conditional mean zero given its prompt. For the remainder, write the reciprocal difference as

$$
\frac { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] - | s _ { T } | } { \left| s _ { T } \right| \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } .
$$

In any direction, Cauchy–Schwarz, $| r - \mu _ { \theta _ { n , 0 } , c } | \leq 2 R ,$ and (18) give (42). Both the expectation and the variance are taken jointly over prompts and responses. □

**Lemma D.2** (GRPO drift and second moment). For the same empirical group and positive clipping margins,

$$
\begin{aligned} & \left\| \mathbb{E} \left[ \widehat{G}_{\mathrm{GRPO}}^{(k)} (\theta_{n,k}, \theta_{n,0}) - \widehat{G}_{\mathrm{GRPO}}^{(k)} (\theta_{n,0}, \theta_{n,0}) \Big| \mathcal{F}_{n,k} \right] \right\| \\& \leq 2 R L T \left( 2 + \max \left\{ 1, \frac{3}{2 \min \left\{ \epsilon_{low}, \epsilon_{high} \right\}} \right\} \right) \| \theta_{n,k} - \theta_{n,0} \|, \\& \left\| \widehat{G}_{\mathrm{GRPO}}^{(n,k)} \right\|^2 \leq \frac{4 R^2 L}{\mathrm{e}} \mathcal{M}_n^2.\end{aligned}\tag{43}
$$

(44)

Proof. At a fixed active prefix, integrate the ratio-score product along the segment from $\theta _ { n , 0 }$ to $\theta _ { n , k }$ Its derivative is the sum of the ratio times the score derivative and the ratio times the outer product of the score applied to the parameter displacement. In the conditional old-policy expectation of the absolute projection onto any direction, change the next-action law using the ratio. The Lipschitz score bound controls the first term by $\tilde { L \| \theta _ { n , k } - \theta _ { n , 0 } \| }$ , and the directional Fisher bound controls the second by the same quantity. Hence

$$
\operatorname* { s u p } _ { \| \theta ^ { \prime } - \theta \| = 1 } \mathbb { E } _ { \theta _ { n , 0 } } \left[ \left| \left\langle \theta ^ { \prime } - \theta , \rho _ { t } g _ { t } ^ { \theta _ { n , k } } - g _ { t } ^ { \theta _ { n , 0 } } \right\rangle \right| \middle | s _ { t - 1 } \right] \leq 2 L \| \theta _ { n , k } - \theta _ { n , 0 } \| .
$$

On an inactive branch, including a threshold with a fractional active coefficient, the ratio differs from one by at least min $\{ \epsilon _ { \mathrm { l o w } } , \epsilon _ { \mathrm { h i g h } } \}$ . Express the ratio difference as the integral of its derivative along the same segment. Markov’s inequality applied pointwise to this absolute integral, followed by a next-action change of measure, Cauchy–Schwarz, and score Lipschitzness, bounds the expected absolute old-score projection on that event by

$$
\frac { L \| \theta _ { n , k } - \theta _ { n , 0 } \| } { \operatorname* { m i n } \{ \epsilon _ { \operatorname { l o w } } , \epsilon _ { \operatorname { h i g h } } \} } \left( 1 + \frac { \sqrt { L } \| \theta _ { n , k } - \theta _ { n , 0 } \| } { 2 } \right) .
$$

When $\sqrt { L } \| \theta _ { n , k } - \theta _ { n , 0 } \| \leq 1$ , this is at most the factor $3 / ( 2 \operatorname* { m i n } \{ \epsilon _ { \mathrm { l o w } } , \epsilon _ { \mathrm { h i g h } } \} )$ times $L \| \theta _ { n , k } - \theta _ { n , 0 } \|$ Otherwise the unconditional old-score first-moment bound $\sqrt { L }$ is at most $L \| \theta _ { n , k } - \theta _ { n , 0 } \|$ . These two bounds control the inactive part globally. The active part is bounded by the preceding ratio-score estimate. Finally use $| A _ { c } | \leq \widetilde { 2 R } , \widetilde { | s _ { T } | ^ { - 1 } } \leq 1$ , and at most $T$ active tokens, before taking expectations. The branch-event inclusion and reward bounds hold pathwise, so the conditional estimates permit dependence of the active branch on the same $\mathtt { g r o u p ^ { \prime } s }$ empirical advantage. They prove (43).

For (44), self-bounding gives

$$
\begin{aligned} { \| \nabla \mathop { \mathbb { P } _ { \theta } } ( s _ { t } \mid s _ { t - 1 } ) \| ^ { 2 } } & { { } \leq - 2 L \mathop { \mathbb { P } _ { \theta } } ( s _ { t } \mid s _ { t - 1 } ) ^ { 2 } \operatorname { l o g } \mathop { \mathbb { P } _ { \theta } } ( s _ { t } \mid s _ { t - 1 } ) \leq L / \operatorname { e } . } \\ \end{aligned}
$$

The last inequality follows by maximizing the scalar function $- x ^ { 2 } \log x$ on $( 0 , 1 ] ,$ whose maximum is $1 / ( 2 \mathrm { e } )$ . Use $0 \stackrel { \circ } { \leq } m _ { t } ^ { \mathrm { G R P O } } \stackrel { \circ } { \leq } \rho _ { t }$ and Jensen’s inequality for the per-response token average and the empirical response and prompt averages. This yields the stated pathwise bound with the maximum over the sampled transitions. The resulting moment bound retains this random maximum inside the expectation. □

## D.1 Proof of Theorem D.1

Proof. First let $K \geq 2$ . If the displayed inverse-probability moment is infinite, (37) holds in the extended real sense. Otherwise, the moment is finite and the following estimates apply. Pair the old-policy identity (41) with the current gradient. Young’s inequality assigns half of the coefficient $\widehat { ( 1 - | G | ^ { - 1 } ) } / \mathop { \mathbb { E } _ { \theta _ { n , 0 } } } \widehat { | s _ { T } | }$ to the length remainder. Use (42), (43), and the second bound in Eq. (19). Since $| G | \geq 2$ and the mean length is at most T, this gives

$$
\begin{aligned} { } & { { } \left\langle \nabla J ( \theta _ { n , k } ) , \mathbb { E } [ \widehat { G } _ { \operatorname { G R P O } } ^ { ( n , k ) } \mid \mathcal { F } _ { n , k } ] \right\rangle \geq \frac { \| \nabla J ( \theta _ { n , k } ) \| ^ { 2 } } { 4 T } } \\ { } & { { } \quad - 2 R ^ { 2 } ( L T ) ^ { 3 / 2 } \left( 3 + \operatorname* { m a x } \left\{ 1 , \frac { 3 } { 2 \operatorname* { m i n } \{ \epsilon _ { \operatorname { l o w } } , \epsilon _ { \operatorname { h i g h } } \} } \right\} \right) \| \theta _ { n , k } - \theta _ { n , 0 } \| } \\ { } & { { } \quad - 2 R ^ { 2 } L \left( \sum _ { t = 1 } ^ { T } \frac { 1 } { t ^ { 2 } } \right) \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } . } \\ \end{aligned}
$$

Here the first bound in Eq. (19) controls the current-gradient norm when pairing it with the drift. The objective ascent inequality adds a cost at most $R L T \eta ^ { 2 }   \mathbb { E } [ \| \widehat { G } _ { \mathrm { G R P O } } ^ { ( n , k ) } \| ^ { 2 } \mid \mathcal { F } _ { n , k } ]$

Summing the inner-update displacements and applying Cauchy–Schwarz gives

$$
\begin{aligned} { } & { { } \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \theta _ { n , k } - \theta _ { n , 0 } \right\| } \\ { } & { { } \leq \eta \sqrt { \frac { ( K - 1 ) ( 2 K - 1 ) } { 6 } } \sqrt { \frac { 1 } { ( N - 1 ) K } \sum _ { n = 1 } ^ { N - 1 } \sum _ { k = 0 } ^ { K - 1 } \mathbb { E } \left\| \widehat { G } _ { \operatorname { G R P O } } ^ { ( n , k ) } \right\| ^ { 2 } } } \\ { } & { { } \leq \eta \sqrt { \frac { ( K - 1 ) ( 2 K - 1 ) } { 6 } } \sqrt { \frac { 4 R ^ { 2 } L } { \operatorname { e } ( N - 1 ) } \sum _ { n = 1 } ^ { N - 1 } \mathbb { E } \operatorname { \mathcal { M } } _ { n } ^ { 2 } } . } \\ \end{aligned}
$$

For the first inequality, each update with index $j$ appears in the later displacements $K - 1 - j$ times; the average of the squares of these coefficients is $\widetilde { ( K - 1 ) } ( 2 K - 1 ) / 6 !$ . Sum the ascent inequalities over all $( N - 1 ) K$ updates, telescope $J ,$ bound the total increase by $J ^ { * } - J ( \theta _ { 1 , 0 } )$ , and multiply by $4 T / \eta$ . Substitution of (44) proves (37).

When $K = 1$ , every update is on policy. Empirical covariance Cauchy–Schwarz gives, pathwise,

$$
\left\| \widehat { G } _ { \operatorname { G R P O } } ^ { ( n , 0 ) } \right\| ^ { 2 } \leq R ^ { 2 } \frac { 1 } { B } \sum _ { \operatorname { \mathsf { p r o m p t } } \operatorname { \mathsf { o c c u r r e n c e s } } } \sum _ { s _ { T } \in \mathcal { S } _ { T } } \xi _ { c } ( s _ { T } ) \frac { \| G _ { T } ^ { \theta _ { n , 0 } } \| ^ { 2 } } { | s _ { T } | ^ { 2 } } .
$$

The trace form of (18) bounds its expectation by $\begin{array} { r } { 2 R ^ { 2 } L \log | \mathcal { V } | \sum _ { t = 1 } ^ { T } t ^ { - 2 } } \end{array}$ . Substitution into the same ascent argument proves (38).

The sum $\textstyle \sum _ { t = 1 } ^ { T } t ^ { - 2 }$ is at most 2, by comparison of its terms after the first with the integral of $x ^ { - 2 }$ over $[ 1 , \infty )$ . Absorbing only $R , L , K$ , the clipping margins, and the initial gap into constants in (37) proves (13). For $K = 1$ , its step-dependent part is

$$
\frac { 4 T [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] } { \eta ( N - 1 ) } + 8 R ^ { 3 } L ^ { 2 } T ^ { 2 } \eta \operatorname { l o g } | \mathcal { V } | \sum _ { t = 1 } ^ { T } \frac { 1 } { t ^ { 2 } } .
$$

For positive initial gap, differentiation or the arithmetic–geometric mean inequality gives the step size in Theorem D.1. Its value is

$$
8 \sqrt { 2 } \thinspace R ^ { 3 / 2 } L T ^ { 3 / 2 } \sqrt { \frac { [ J ^ { * } - J ( \theta _ { 1 , 0 } ) ] \operatorname { l o g } | \mathcal { V } | \sum _ { t = 1 } ^ { T } t ^ { - 2 } } { N - 1 } } .
$$

Adding the length term proves (39); that term r<u>emains ev</u>aluated along the run at the selected step size. For zero initial gap, substituting $\eta = 1 / \sqrt { T ( N - 1 ) }$ into (38) proves (40). Both step choices imply (14).

Finally, averaging $( | s _ { T } | - 1 ) ( T - | s _ { T } | ) \geq 0$ under the joint old law gives

$$
\begin{aligned} { \frac { \sigma _ { \theta _ { n , 0 } } ^ { 2 } } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } } & { { } \leq T + 1 - \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] - \frac { T } { \mathbb { E } _ { \theta _ { n , 0 } } [ | s _ { T } | ] } } \\ { } & { { } \leq ( \sqrt { T } - 1 ) ^ { 2 } . } \\ \end{aligned}
$$

The second inequality is the arithmetic–geometric mean inequality. Thus the individual-length contribution in (37) is at most $1 6 R ^ { 2 } L T ( \bar { \sqrt { T } } - 1 ) ^ { 2 }$ , as stated in the main text. □

## E Conditional core moments

**Proposition E.1** (Core update moments). Under the stated sampling protocol and Assumptions 4.1–4.2,

$$
\begin{aligned} { } & { { } \mathbb { E } [ ( \| Z _ { \operatorname { G R P O } } \| ^ { 2 } , \| Z _ { \operatorname { G R P O } _ { 2 } } \| ^ { 2 } , \| Z _ { \operatorname { T I C } } \| ^ { 2 } ) \mid \mathcal { F } _ { n , k } ] } \\ { } & { { } \qquad \leq 4 R ^ { 2 } L \left( \frac { \mathbb { E } [ \mathcal { M } _ { n } ^ { 2 } \mid \mathcal { F } _ { n , k } ] } { \operatorname { e } } , 2 c _ { + } \operatorname { l o g } | \mathcal { V } | , \frac { 2 c _ { + } \operatorname { l o g } | \mathcal { V } | } { T } \right) . } \\ \end{aligned}\tag{45}
$$

Expectation and inequality are interpreted componentwise, in the extended real sense for the first component. Here the distinguished response is sampled using the empirical prompt and response weights. The same upper bounds apply to the empirical average update by Jensen’s inequality.

Proof of Proposition E.1. For GRPO, $| A _ { c } | \; \leq \; 2 R ,$ , the inequality $0 \; \leq \; m _ { t } ^ { \mathrm { G R P O } } \; \leq \; \rho _ { t } ,$ , and the probability-gradient bound in Lemma D.2 give the pathwise estimate

$$
\| Z _ { \operatorname { G R P O } } \| ^ { 2 } \leq \frac { 4 R ^ { 2 } } { | s _ { T } | } \sum _ { t = 1 } ^ { | s _ { T } | } \frac { L } { \operatorname { e } \mathbb { P } _ { \theta _ { n , 0 } } ( s _ { t } \mid s _ { t - 1 } ) ^ { 2 } } \leq \frac { 4 R ^ { 2 } L } { \operatorname { e } } \mathcal { M } _ { n } ^ { 2 } .
$$

Take conditional expectations to obtain the first componentwise inequality in Eq. (45).

For $\mathrm{GRPO_{2}},$ the bound $| A _ { c } | \leq 2 R$ and (25) give

$$
\mathbb { E } [ \| Z _ { \operatorname { G R P O } _ { 2 } } \| ^ { 2 } \mid \mathcal { F } _ { n , k } ] \leq \frac { 4 R ^ { 2 } } { T ^ { 2 } } \thinspace 2 c _ { + } L T ^ { 2 } \operatorname { l o g } | \mathcal { V } | = 8 R ^ { 2 } c _ { + } L \operatorname { l o g } | \mathcal { V } | .
$$

This is the second componentwise inequality in Eq. (45). For TIC, (24) similarly gives

$$
\mathbb { E } [ \| Z _ { \operatorname { T I C } } \| ^ { 2 } \mid \mathcal { F } _ { n , k } ] \leq \frac { 4 R ^ { 2 } } { T ^ { 2 } } \thinspace 2 c _ { + } L T \operatorname { l o g } | \mathcal { V } | = \frac { 8 R ^ { 2 } c _ { + } L \operatorname { l o g } | \mathcal { V } | } { T } .
$$

This is the third componentwise inequality in Eq. (45). The empirical advantage is bounded pathwise before taking expectations, so it need not be independent of the score. Jensen’s inequality for the nonnegative empirical weights extends the bounds to the averaged updates. □

## F Hard-instance proofs for the variance bounds

**Proposition F.1** (Response-level variance lower bounds). Fix $R , L > 0$ and $c _ { + } \geq 1$ . For every $T \geq 2$ and $\left| \left| G \right| \geq 2 \right|$ , there are separate one-dimensional binary policy instances satisfying Assumptions $4 . I -$ 4.2, with one prompt, independent responses, and deterministic response length T, for which

$$
\mathbb { E } \Big [ { \| Z _ { \operatorname { G R P O _ { 2 } } } - \mathbb { E } [ Z _ { \operatorname { G R P O _ { 2 } } } \mid \mathcal { F } _ { n , k } ] \| } ^ { 2 } \mid \mathcal { F } _ { n , k } \Big ] \geq \frac { R ^ { 2 } L ( | G | - 1 ) } { 2 5 6 | G | } ,\tag{46}
$$

$$
\mathbb { E } \Big [ { \| Z _ { \operatorname { T I C } } - \mathbb { E } [ Z _ { \operatorname { T I C } } \mid \mathcal { F } _ { n , k } ] \| } ^ { 2 } \mid \mathcal { F } _ { n , k } \Big ] \geq \frac { R ^ { 2 } L ( | G | - 1 ) } { 8 | G | T } .\tag{47}
$$

For original GRPO, a binary instance with $| G | = 2$ satisfies, whenever $T \geq$ 64 and $T ^ { 2 } > 2 c _ { + }$

$$
\mathbb { E } \Big [ { \| Z _ { \operatorname { G R P O } } - \mathbb { E } [ Z _ { \operatorname { G R P O } } \mid \mathcal { F } _ { n , k } ] \| } ^ { 2 } \mid \mathcal { F } _ { n , k } \Big ] \geq \frac { R ^ { 2 } L T } { 2 5 6 } .\tag{48}
$$

Here the cores are evaluated pointwise at fixed old/current parameter pairs before sampling. In the original-GRPO construction, the old-policy success probability is $T ^ { - \vec { 2 } } ;$ in the $G R P O _ { 2 }$ construction it is $1 / ( 4 c _ { \pm } )$ , independently of T.

Proof of Proposition F.1. Use one prompt and a scalar parameter. At every parameter-dependent transition, let the probability of token 1 be

$$
{ \frac { \exp ( 2 { \sqrt { L } }   \theta ) } { 1 + \exp ( 2 { \sqrt { L } }   \theta ) } } .
$$

Its score is $2 \sqrt { L }$ times the difference between the observed binary token and its success probability. The derivative of this score has absolute value

$$
4 L \frac { \operatorname { e x p } ( 2 \sqrt { L } \thinspace \theta ) } { ( 1 + \operatorname { e x p } ( 2 \sqrt { L } \thinspace \theta ) ) ^ { 2 } } \leq L .
$$

Thus the score is globally L-Lipschitz, and both token probabilities are positive for every finite parameter. Responses have exactly T tokens. All groups consist of independent responses, and the parameter pairs below are fixed before sampling.

$\mathbf { G R P O _ { 2 } } .$ . Let the first $T   -   1$ tokens follow this policy independently. The last token is an independent, parameter-independent fair binary token, and the terminal reward is R times that token. This reward lies in [0, R] and the last score is zero. Set

$$
\theta _ { n , k } = 0 , \qquad \theta _ { n , 0 } = - \frac { \operatorname { l o g } ( 4 c _ { + } - 1 ) } { 2 \sqrt { L } } .
$$

The current success probability is $1 / 2$ , while the old success probability is $1 / ( 4 c _ { + } )$ . For $t \leq T - 1$ the score at the current parameter is $\sqrt { L }$ on token 1 and $- { \sqrt { L } }$ on token 0. The clipped ratio is $c _ { + }$ on token 1 and $2 c _ { + } / ( 4 c _ { + } \stackrel { \cdot } { - } 1 )$ on token 0. Hence, directly under the old response law,

$$
\mathbb { E } [ \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } \mid \mathcal { F } _ { n , k } ] = \frac { c _ { + } \sqrt { L } } { 4 c _ { + } } - \left( 1 - \frac { 1 } { 4 c _ { + } } \right) \frac { 2 c _ { + } \sqrt { L } } { 4 c _ { + } - 1 } = - \frac { \sqrt { L } } { 4 } .
$$

The empirical advantage of a distinguished response depends only on the group’s last tokens. It is independent of that response’s first $\tilde { T } - 1$ tokens and has moments

$$
\begin{aligned} { \mathbb { E } [ A _ { c } ( s _ { T } ) \mid \mathcal { F } _ { n , k } ] } & { { } = 0 , } \\ { \mathbb { E } [ A _ { c } ( s _ { T } ) ^ { 2 } \mid \mathcal { F } _ { n , k } ] } & { { } = \frac { R ^ { 2 } } { 4 } \left[ \left( 1 - \frac { 1 } { | G | } \right) ^ { 2 } + \frac { | G | - 1 } { | G | ^ { 2 } } \right] = \frac { R ^ { 2 } ( | G | - 1 ) } { 4 | G | } . } \\ \end{aligned}
$$

Consequently $\mathbb { E } [ Z _ { \mathrm { G R P O } _ { 2 } } \mid \mathcal { F } _ { n , k } ] = 0$ . Jensen’s inequality applied to the full token sum gives

$$
\begin{aligned} { \mathbb { E } [ \| Z _ { \operatorname { G R P O } _ { 2 } } \| ^ { 2 } \mid \mathcal { F } _ { n , k } ] } & { { } = \frac { R ^ { 2 } ( | G | - 1 ) } { 4 | G | T ^ { 2 } } \operatorname { \mathbb { E } } \left[ \left( \sum _ { t = 1 } ^ { T - 1 } \rho _ { t } ^ { + } g _ { t } ^ { \theta _ { n , k } } \right) ^ { 2 } \mid \mathcal { F } _ { n , k } \right] } \\ { } & { { } \geq \frac { R ^ { 2 } L ( | G | - 1 ) ( T - 1 ) ^ { 2 } } { 6 4 | G | T ^ { 2 } } \geq \frac { R ^ { 2 } L ( | G | - 1 ) } { 2 5 6 | G | } . } \\ \end{aligned}
$$

This proves (46) for every $T \geq 2$

**TIC-GRPO.** Keep the same independent reward token and empirical baseline, and set $\theta _ { n , k } =$ $\theta _ { n , 0 } = 0$ . All likelihood ratios equal one. The first $T - 1$ scores are independent, have mean zero, and have second moment L. The empirical advantage remains independent of their sum. Therefore the core has mean zero and

$$
\mathbb { E } [ \| Z _ { \operatorname { T I C } } \| ^ { 2 } \mid \mathcal { F } _ { n , k } ] = \frac { R ^ { 2 } L ( | G | - 1 ) ( T - 1 ) } { 4 | G | T ^ { 2 } } \geq \frac { R ^ { 2 } L ( | G | - 1 ) } { 8 | G | T } ,
$$

which is (47).

**Original GRPO.** Let all $T$ tokens follow the parameter-dependent policy independently and let $r ( s _ { T } ) = R$ for the all-zero response and zero otherwise. Use $\left| G \right| = 2$ and set

$$
\theta _ { n , k } = 0 , \qquad \theta _ { n , 0 } = - \frac { \operatorname { l o g } ( T ^ { 2 } - 1 ) } { 2 \sqrt { L } } .
$$

The old success probability is $T ^ { - 2 }$ . Consider the event that the distinguished response has exactly one token 1 and the other response is all zeros. Its probability is

$$
\frac { 1 } { T } ( 1 - T ^ { - 2 } ) ^ { 2 T - 1 } \geq \frac { 1 } { T } \left( 1 - \frac { 2 T - 1 } { T ^ { 2 } } \right) \geq \frac { 1 } { 2 T } \qquad ( T \geq 4 ) .
$$

On this event the distinguished advantage equals $- R / 2$ . Its token 1 has ratio $T ^ { 2 } / 2   >   c _ { + }$ and score $\sqrt { L }$ , so the negative-advantage branch retains that ratio. Each zero token has score $- { \sqrt { L } }$ and multiplier between zero and $1 / [ 2 ( \tilde { 1 } - T ^ { - 2 } ) ]$ ]. Thus

$$
\sum _ { t = 1 } ^ { T } m _ { t } ^ { \operatorname { G R P O } } g _ { t } ^ { \theta _ { n , k } } \geq \sqrt { L } \left( \frac { T ^ { 2 } } { 2 } - \frac { T - 1 } { 2 ( 1 - T ^ { - 2 } ) } \right) = \frac { \sqrt { L } \thinspace T ^ { 3 } } { 2 ( T + 1 ) } \geq \frac { \sqrt { L } \thinspace T ^ { 2 } } { 4 } .
$$

It follows that the squared core norm on this event is at least $R ^ { 2 } L T ^ { 2 } / 6 4$ , and hence

$$
\mathbb { E } [ \| Z _ { \operatorname { G R P O } } \| ^ { 2 } \mid \mathcal { F } _ { n , k } ] \geq \frac { R ^ { 2 } L T } { 1 2 8 } .
$$

To bound the mean, use $| A _ { c } | \leq R / 2$ for this two-response group, $0 \leq m _ { t } ^ { \mathrm { G R P O } } \leq \rho _ { t }$ , and $| g _ { t } ^ { \theta _ { n , k } } | =$ $\sqrt { L }$ . Each old-policy token ratio has expectation one, so

$$
| \mathbb { E } [ Z _ { \operatorname { G R P O } } \mid \mathcal { F } _ { n , k } ] | \leq \frac { R } { 2 T } \sum _ { t = 1 } ^ { T } \mathbb { E } [ \rho _ { t } | g _ { t } ^ { \theta _ { n , k } } | \mid \mathcal { F } _ { n , k } ] = \frac { R \sqrt { L } } { 2 } .
$$

Subtracting the squared mean yields

$$
\begin{aligned} { } & { { } \mathbb { E } \Big [ \| Z _ { \operatorname { G R P O } } - \mathbb { E } [ Z _ { \operatorname { G R P O } } \mid \mathcal { F } _ { n , k } ] \| ^ { 2 } \mid \mathcal { F } _ { n , k } \Big ] } \\ { } & { { } \qquad \geq R ^ { 2 } L \left( \frac { T } { 1 2 8 } - \frac { 1 } { 4 } \right) \geq \frac { R ^ { 2 } L T } { 2 5 6 } \qquad ( T \geq 6 4 ) . } \\ \end{aligned}
$$

This proves (48).

□

## AI use statement

All mathematical proofs and derivations were independently developed and verified by the authors. AI assistance with mathematical verification was limited to generating Lean code and running Lean checks for selected components of the analysis. Generative AI tools (OpenAI ChatGPT and Codex) also assisted with literature discovery and reference verification, manuscript drafting, and LATEX preparation. The authors take full responsibility for the correctness, originality, and integrity of the paper, including all AI-assisted content.

## Ethics statement

This work studies the optimization of reward-based language-model training and evaluates public models on mathematical reasoning and coding benchmarks. The mathematical guarantees concern optimization and update variance; their scope does not include the safety or fairness of deployed language models.

## Reproducibility statement

Section 4 specifies the regularity assumptions and conditional sampling protocol. The update rules appear in Sections 2.2 and 3, and the appendices provide complete mathematical proofs and variance constructions. Appendix A describes the models, datasets, training configuration, evaluation metrics, and component ablations, including the normalization and sampling conventions used in the experiments.