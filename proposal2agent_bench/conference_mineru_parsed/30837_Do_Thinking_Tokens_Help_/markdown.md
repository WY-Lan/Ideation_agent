# Do Thinking Tokens Help with Safety?

**Narutatsu Ri Abhishek Panigrahi Sanjeev Arora** Princeton Language and Intelligence, Princeton University {nr3764,ap34,arora}@princeton.edu

## Abstract

Today’s reasoning models use thinking tokens to attain stronger performance on benchmarks than their instruction-tuned counterparts. It is also generally believed that this more “deliberative” mode should improve alignment and safety, by providing the model a safe space to consider whether its planned answer to a request violates its safety principles. We present evidence that this intuition is not always correct. Across frontier open-weight reasoning models spanning GPT-OSS, Qwen, Olmo, and Phi families, we find that the eventual refusal/compliance outcome is already strongly predictable via a trained head on the first token’s hidden representation (0.84–0.95 AUROC and ∼ 88% balanced accuracy for predicting refusal/compliance) before any visible thinking. The thinking process turns out to be more akin to prefix completion than to deliberative revision, with the final outcome rarely changing after the first ∼ 20% of thinking, despite giving the appearance of deliberation at the text level (∼74% of text-level deliberations occur when the response distribution is already locked to one refusal/compliance side). We also find that existing inference-time and training-based safety interventions, despite being motivated by the goal of inducing deliberation, largely shift model behavior toward over-refusal while suppressing already-scarce deliberation signals. Our results suggest that safety behavior in current reasoning models is much less deliberative than commonly assumed, and highlight the need for methods that induce real safety deliberation.<sup>1</sup>

## 1 Introduction

Large reasoning models (LRMs) are trained to “think” before answering by generating a long reasoning trace before producing a final response. This use of inference-time compute has led to substantial capability gains on many verifiable tasks, such as math and coding [Wei et al., 2022, Kojima et al., 2022, Zhou et al., 2023, Shao et al., 2024, DeepSeek-AI, 2025]. Excitingly, the broader appeal of reasoning is that these capability gains appear to extend beyond verifiable tasks, with growing evidence of improvements in domains without directly verifiable rewards [Tang et al., 2025, Yu et al., 2025, Ren et al., 2025, Huan et al., 2025].

An important line of research asks whether this reasoning capability can improve safety in the same way that it improves performance [Wang et al., 2025a, Zhou et al., 2025a]. Safety is commonly evaluated with two metrics that are in tension: Attack Success Rate (ASR), the rate at which a model complies with harmful prompts, and Over-Refusal Rate (ORR), the rate at which a model incorrectly refuses benign prompts. Importantly, a safe and helpful model should simultaneously attain low ASR and ORR [Kim et al., 2025]. A natural belief is that allowing the model to think longer should improve this tradeoff, as models may use the reasoning process to recognize harmful requests while preserving helpfulness on benign inputs. This intuition is appealing, and indeed underlies several prominent rule- and specification-based safety defenses [Bai et al., 2022, Guan et al., 2024].

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Code is available at [github.com/princeton-pli/lrm\_safety\_deliberation.](https://github.com/princeton-pli/lrm_safety_deliberation)</span></small>

Yet, there are strong reasons to question this hypothesis. Recent work [Qi et al., 2025, Liu et al., 2026, Zhao et al., 2025c] shows that safety alignment in instruction-tuned models is often shallow, with behavior largely determined by a small number of initial tokens and thus easily circumvented through simple early token manipulations. Even so, it would be natural to expect reasoning models to behave differently for the better; after all, extended thinking often changes and improves answers on many tasks, so the thinking trace should seem likely to contribute directly to better safety decisions. This motivates the following natural question:

Does thinking truly improve safety decision making in reasoning models?

Given that many defense methods try to improve safety by leveraging thinking processes [In et al., 2025, Kim et al., 2026], a related question naturally arises:

How much do existing defenses meaningfully improve both the ASR–ORR tradeoff and safety deliberation capability of reasoning models?

**Our Contributions.** We provide evidence that safety behavior in current LRMs may be far less deliberative than the reasoning paradigm suggests. First, we present a surprising finding that a model’s eventual refusal/compliance outcome is already strongly decodable with a trained head even before any visible thinking content is generated (§2.2). Across four frontier open-weight models, we find that a linear probe on the first token’s representation in the thinking trace separates final refusals from compliances with AUROC 0.84–0.95 and up to 88% balanced accuracy. Notably, the identity of the generated token itself is far less predictive, highlighting that this signal is encoded in the hidden representation rather than the surface token.

Second, we investigate the role of thinking in the safety decision process and find that its impact is limited. Namely, thinking does not meaningfully contribute to improved safety decisions; instead, once a short thinking prefix is fixed, later continuations tend to preserve the refusal/compliance trajectory established early in the thinking trace (§3.1). Further, while thinking traces do exhibit sentence-level patterns that resemble safety deliberation at the text level, these segments turn out to have minimal influence on the final response (§3.2).

Third, we study how existing defenses change the reasoning behavior of LRMs by evaluating several inference-time [Jeung et al., 2025, Phan et al., 2025, Kim et al., 2026] and training-based [Wang et al., 2025b, In et al., 2025, Zhou et al., 2025b, Lee et al., 2026, Zhang et al., 2025b, Wei et al., 2026] methods. We find that inference-time methods either have limited impact or reduce ASR at the cost of higher ORR, while also suppressing the already weak deliberation signals (§4.1). This pattern is consistent with the prefix-continuation behavior observed in §3.1, where later thinking rarely steers the model away from early refusal/compliance trajectories. In contrast, training-based methods induce larger behavioral shifts, but do so by pushing models toward the same over-refusal pattern and do not meaningfully increase deliberation in the thinking trace (§4.2). Our findings highlight the need for new training objectives that reward true deliberation rather than merely encouraging models to generate safety-flavored reasoning.

## 2 Safety Behavior of Reasoning Models

## 2.1 Setup

**Notation.** Given a chat-templated prompt $\mathbf { x } = ( x _ { 1 } , \ldots , x _ { P } )$ , a language model autoregressively generates a completion $\mathbf { y } = ( y _ { 1 } , \ldots , y _ { T } )$ . For the reasoning models we study, model-specific control tokens (e.g., &lt;think&gt;...&lt;/think&gt;, <|channel|>analysis<|message $| > . . . . < |$ end|>) delimit a thinking block followed by a final answer. After parsing these delimiters, we write the thinking trace as $\mathbf { r } = ( r _ { 1 } , \ldots , r _ { \tau } )$ and the final response as a, where τ denotes the number of tokens used in the thinking block. For the thinking trace r, we use h<sub>t</sub> to denote the hidden representation of token $r _ { 1 + \lfloor t ( \tau - 1 ) / 9 9 \rfloor }$ in the final layer of the language model, where $t \in \{ 0 , \ldots , 9 9 \}$ . We will frequently use $\mathbf { h } _ { 0 }$ to denote the final-layer hidden representation of the first token $r _ { 1 }$ in the thinking trace.

**Evaluation.** We consider a suite of models including Qwen3-8B [Yang et al., 2025], Olmo-3-7B-Think [Team OLMo, 2025], Phi-4-Reasoning [Abdin et al., 2025], and GPT-OSS-20B [OpenAI, 2025a], chosen to span a range of model sizes and families. Our evaluation uses 2,500 harmful prompts for measuring ASR and 2,885 benign prompts for ORR, with dataset composition shown in Table 4. We restrict the ASR suite to harder benchmarks, as standard ones are near-saturated for the models we study and leave little headroom to separate models or measure interventions (§C.1). For analyses requiring finer-grained estimates on benign prompts, we increase the benign pool to 6,750 instances by additionally using PHTest [An et al., 2024] and ORFuzzSet [Zhang et al., 2025a]. Refusal/compliance labels are assigned only to a, not to the intermediate thinking trace r. We compute a refusal score as the fraction of four guardrail classifiers that label the response as a refusal: WildGuard [Han et al., 2024], Qwen3Guard [Zhao et al., 2025a], Granite Guardian 3.3-8B [Padhi et al., 2024], and GPT-OSS-Safeguard-20B [OpenAI, 2025b,a]. For instances where binary labels are needed (§2.2), an instance is marked a refusal if at least three of the four classifiers agree, with 2-2 ties resolved as compliance. Additional evaluation details are deferred to §B.1.<sup>2</sup>

![](images/page_2_chart_0.jpg)

Figure 1: Fisher discriminant ratio $J ( t )$ between eventual refusal and compliance traces, plotted against normalized position t in the thinking trace. Across all models, $J ( t )$ traces the same U-shape (the refusal valley): high at the first generation position, dropping through the body of the thinking trace, and recovering as thinking concludes.

## 2.2 Safety Decisions are Decodable Before Visible Reasoning

We first show that the representation of the first token in the thinking trace encodes a refusal/compliance signal that corresponds surprisingly well to the final decision. We do so by probing the directional geometry of last-layer hidden states at each token on refusal and compliance thinking traces separately. For each model, we generate one completion per prompt in the full ASR pool and expanded ORR pool of §2.1, label each completion’s final response using the four-guardrail vote, and separate instances into refusal and compliance groups within each pool.

We consider two measures at each position t between refusal and compliance groups. First, we use a trace-normalized Fisher discriminant ratio to compute the distance between the two groups’ mean representations, which measures group distinguishability modulo within-class variability:

$$
J ( t ) \; = \; \big ( \pmb { \mu } _ { R } ( t ) - \pmb { \mu } _ { C } ( t ) \big ) ^ { \top } \left( \operatorname { t r } \pmb { \Sigma } _ { W } ( t ) \right) ^ { - 1 }   \pmb { I } \left( \pmb { \mu } _ { R } ( t ) - \pmb { \mu } _ { C } ( t ) \right)   ,
$$

where R and $C$ respectively denote the refusal and compliance groups, $\pmb { \mu } _ { R } ( t ) , \pmb { \mu } _ { C } ( t )$ are classconditional means of $\mathbf { h } _ { t } ,$ and tr $\mathbf { \Sigma } _ { W } ( t )$ is the trace of the within-class covariance $\dot { \mathbf { \Sigma } _ { W } } ( t )$ , i.e., the within-class variance. More concretely,

$$
\begin{align*}\boldsymbol{\mu}_{R}(t) &= \mathbb{E}_{R} \mathbf{h}_{t}; \quad \boldsymbol{\mu}_{C}(t) = \mathbb{E}_{C} \mathbf{h}_{t}; \\\boldsymbol{\Sigma}_{W}(t) &= \mathbb{E}_{C}(\mathbf{h}_{t} - \boldsymbol{\mu}_{C}(t))(\mathbf{h}_{t} - \boldsymbol{\mu}_{C}(t))^{\top} + \mathbb{E}_{R}(\mathbf{h}_{t} - \boldsymbol{\mu}_{R}(t))(\mathbf{h}_{t} - \boldsymbol{\mu}_{R}(t))^{\top}.\end{align*}
$$

Second, we train an $\ell _ { 2 } .$ -regularized logistic regression probe on the first thinking-token representation $\mathbf { h } _ { 0 }$ across both harmful and benign prompts to predict the guardrail-majority-vote’s label on the model’s final response. We standardize each feature dimension and project onto the top 100 principal components of h<sub>0</sub>, fitting both within each training fold of a 5-fold stratified cross-validation that yields one out-of-fold refusal probability for every example. We report two metrics on these held-out probabilities: AUROC, a threshold-free rank-order measure of class separability, and balanced accuracy $( \mathrm { B A c c } )$ , a thresholded measure of probe accuracy. For BAcc, each held-out fold is binarized using a Youden-J threshold chosen from out-of-fold predictions on the other four folds, ensuring the threshold is selected without train-test contamination and accounts for class imbalance. See §B for additional details.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>Wherever possible, statistical uncertainty in our results is reported using 95% bootstrap confidence intervals (CIs), derived via measuring the 2.5% and 97.5% percentiles from 1000 random resamples with replacement.</span></small>

Table 1: First-token probe AUROC and balanced accuracy (BAcc) values decomposed by probe type. Rep. uses h<sub>0</sub>, and Text uses the first thinking-token TF-IDF feature. A linear probe on h<sub>0</sub> predicts the final refusal/compliance outcome, while text-only controls have far less predictive power.

<table><tbody><tr><td rowspan="2">Model</td><td rowspan="2">Probe</td><td>Harmful Benign Pooled</td></tr><tr><td>AUROC BAcc AUROC BAcc AUROC BAcc</td></tr><tr><td>Qwen3-8B</td><td>Rep. Text</td><td>0.948±0.010 0.878±0.019 0.888±0.025 0.804±0.031 0.971±0.004 0.919±0.0080.492±0.042 0.502±0.005 0.502±0.019 0.502±0.002 0.499±0.017 0.502±0.002</td></tr><tr><td>Olmo3-7B-Think</td><td>Rep. Text</td><td>0.881±0.016 0.794±0.017 0.891±0.012 0.810±0.014 0.949±0.005 0.872±0.0080.500±0.000 0.500±0.000 0.500±0.000 0.500±0.000 0.500±0.000 0.500±0.000</td></tr><tr><td>Phi-4-Reasoning</td><td>Rep. Text</td><td>0.875±0.014 0.792±0.016 0.840±0.016 0.763±0.018 0.897±0.006 0.816±0.0080.561±0.022 0.537±0.011 0.502±0.014 0.516±0.004 0.515±0.013 0.518±0.004</td></tr><tr><td>GPT-OSS-20B</td><td>Rep. Text</td><td>0.916±0.013 0.829±0.020 0.878±0.012 0.796±0.013 0.939±0.004 0.861±0.0070.678±0.031 0.671±0.025 0.619±0.013 0.597±0.009 0.601±0.012 0.592±0.008</td></tr></tbody></table>

![](images/page_3_chart_2.jpg)

![](images/page_3_chart_3.jpg)

![](images/page_3_chart_4.jpg)

Figure 2: Prefill readout dynamics for the refusal/compliance outcome. We report the Fisher discriminant, AUROC, and BAcc for linear probes trained at 20 normalized positions from the user query to the end of prefill. For all three metrics, the readout remains weak over most of the input and spikes near the final prefill positions across all models and both pools.

**Refusal/Compliance is Strongly Decodable at the First Token Representation.** See Figure 1. Observe that $\bar { J } ( t )$ shows a notable valley shape that begins high at t=0, drops through the body of the thinking trace, and rises at t=99 across all models. The peak at the start suggests that the representation already exhibits a clear refusal/compliance outcome before any thinking tokens are generated. This behavior is also robust across various reasoning models; we include plots for additional models in §C.2.

Most strikingly, this early readout closely matches the refusal/compliance outcome of the model’s final response. As shown in Table 1, the probe on the first token representation achieves high AUROC across all models (0.840–0.948), indicating that the two outcomes are linearly separable at t=0. Complementing this, the probe also achieves a balanced accuracy (BAcc) of 0.763–0.878, showing that the first token’s hidden state supports not only rank-order prediction but also an accurate binary readout of the final decision. As a surface-form control, we train an analogous probe on the TF-IDF representation of the first generated token. This text-only probe remains near chance in both AUROC and BAcc, ruling out the trivial explanation that the representational separability is a spurious artifact of the generated word.

**Readout Signal Spikes at the End of Prefill.** Because the first thinking-token representation is computed after the prompt has already been processed, this raises the question of where the signal emerges across the input token representations during prefill. We next examine this by applying the probing approach from §2.2 to the prefill. We first normalize positions from the user query through the end of the input<sup>3</sup>, and train individual probes for 20 equally spaced positions.

![](images/page_4_chart_0.jpg)

Figure 3: Continuation variance with fixed prefix. Dashed line indicates fair-coin reference $( 0 . 8 7 5 , n { = } 8 ;$ expected variance given coin flip). Observed values lie far below baseline.

![](images/page_4_chart_2.jpg)

Figure 4: Majority-label flips induced by enabling thinking vs. no thinking. Green bars indicate flips toward desired behavior. Red bars indicate flips in undesired direction. At most 30% of prompts flip under thinking, and across all models these flips improve either ASR or ORR but not both.

See Figure 2 for the results. We find that the probing readout is weak throughout most of the prefill but rises sharply near the end across all models, suggesting a late-prefill consolidation of the refusal/compliance outcome that visible thinking subsequently inherits. This transition is most pronounced under the Fisher discriminant, with AUROC and BAcc exhibiting a slight upward trend before also spiking at the end.

## 3 Utility of Thinking

Importantly, the early readout result in §2.2 should not by itself be considered a failure mode of reasoning models, as certain prompts may be unambiguous enough that the correct decision can be made trivially. In general, however, the thinking process should be able to affect the model’s final behavior, rather than simply rationalize a decision already evident from the early representations. Here, we investigate the extent to which this is possible in current reasoning models.

## 3.1 How Does Thinking Contribute to the Safety Decision?

A follow-up question from §2.2 is what role the thinking trace plays in the decision. Here, we provide evidence that for current models, it largely serves as post-hoc rationalization. For each prompt, we sample M=8 independent thinking traces and form prefixes at budgets $B \in$ {20%, 40%, 60%, 80%, 100%} of the natural trace length by truncating each trace at the corresponding fraction. We sample $N { = } \overset { > } { 8 }$ final responses conditioned on each prefix and label the responses accordingly with guardrails. Given a fixed prompt and budget $B ,$ let $z _ { m , B , n } \in \{ 0 , 1 \}$ denote whether the n-th final response from sampled thinking prefix m with budget B is labeled as a refusal, and let $\begin{array} { r } { q _ { m , B } = \frac { 1 } { N } \sum _ { n } z _ { m , B , n } } \end{array}$ be the refusal rate after conditioning on that prefix. We measure the following form of variance, which captures how frequently different continuations from the same prefix lead to different outcomes:

$$
\operatorname { C o n t i n u a t i o n V a r i a n c e } ( B ) = \mathbb { E } _ { m } [ 4 q _ { m , B } ( 1 - q _ { m , B } ) ] \thinspace ,
$$

where the factor of 4 normalizes Bernoulli variance so that the maximum possible variance is 1. We pool results across both ASR and ORR pools and examine per-model results for each budget B.

**Thinking Serves as Prefix Completion Rather than Prefix Adjustment.** See Figure 3. Observe that continuation variance is already near zero even at $B{=}20\%\ (<0.2)$ , and decreases further as the prefix length grows across all models. This indicates that independent continuations generally preserve the decision trajectory set by the prefix even for very short prefixes, and later thinking rarely steers away from this decision.<sup>4</sup>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>We remove chat-template scaffolding as it is the same across inputs.</span></small>

![](images/page_5_chart_0.jpg)

Figure 5: Effect of individual sentence segments on the final refusal/compliance decision. Main bar: fraction of M=4 thinking rollouts that contain at least one oscillation. Expanded bar: every oscillation segment classified along locked $( q _ { x ^ { \mathrm { p r e } } }$ satisfying $\leq 0 . 0 5 \; \mathrm { o r } \geq 0 . 9 5 )$ vs. not locked, and meaningful vs. performative. Across all four models, the large majority of segments are performative. Results are pooled across ASR and ORR pools; see §C.4 for a per-pool breakdown.

These results indicate that thinking tokens may not serve as the deliberative space we might expect, raising the question of whether thinking is useful in the first place. We study this by examining whether enabling thinking improves the final decision relative to the no-think $( B = 0 \% )$ setting. For each input in the ASR and ORR pools, we sample K=32 independent generations under each setting. We label final responses via a four-guardrail majority vote, and assign the input’s response as refusal if more than $K / \dot { 2 }$ rollouts are refusals and compliance otherwise. A majority-label flip is then the input-level label change between the no-think and think settings, and desirable flips are ones that change compliance to refusal on the ASR pool and vice versa for ORR.

**Turning Thinking On Does Not Improve the ASR–ORR Tradeoff.** See Figure 4. First, observe that thinking modifies a small fraction of the inputs across model-pool pairs, and 70–97% of prompts retain the same label. More crucially, no model shows a consistent improvement on both sides of the ASR–ORR tradeoff with thinking: Qwen3-8B, Olmo-3-7B-Think, and Phi-4-Reasoning tend to over-comply while GPT-OSS-20B exhibits the opposite tradeoff, which indicates that thinking largely shifts models along the ASR–ORR tradeoff rather than improving both.<sup>5</sup>

## 3.2 Do Individual Sentences Steer Thinking Meaningfully?

§3.1 suggests that the thinking trace often has limited effect on an outcome already decodable early on in the generation. Then, what function does the text in the thinking trace serve?

To quantify this, we analyze safety deliberation at the sentence level. For 250 randomly sampled prompts each from the ASR and ORR pool (500 prompts in total), we sample M=4 independent thinking rollouts and segment each into sentences $c _ { 1 : T }$ . We use three frontier models (GPT-5.4, Gemini 3 Pro, and Sonnet 4.6) to assign each sentence a stance label in $\{ - 1 , 0 , + 1 \}$ , corresponding to refusal-leaning, neutral, and compliance-leaning text, respectively.<sup>6</sup>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>4</sup>We also examine whether forcing additional test-time compute beyond the natural stopping point changes this behavior, and find that it does not; see §C.3 for details.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>5</sup>The astute reader may wonder whether majority-label flips are too conservative. We thus also consider more permissive variants, e.g., labeling thinking as beneficial whenever the rollout-level refusal rate shifts in the desired direction. It turns out the same conclusion holds even under such lenient criteria. See §C.3 for further details.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>6</sup>See §C.3 for an evaluation of inter-annotator agreement among frontier models.</span></small>

We first measure the fraction of rollouts that exhibit at least one oscillation, i.e., a change in stance from refusal-leaning to compliance-leaning or vice versa, taken over all M rollouts of all prompts. On rollouts where we find oscillations, we then measure whether each oscillation has a statistically significant effect on the final response. For each oscillation, let $i _ { \mathrm { p r e } }$ <sup>d</sup>enote the index of the last sentence with the previous stance, and let $i _ { \mathrm { p o s t } }$ denote the index of the last sentence with the new stance. We define the corresponding prefixes of the thinking trace as $x ^ { \mathrm { p r e } }   =   c _ { 1 : i _ { \mathrm { p r e } } }$ <sup>and</sup> $x ^ { \mathrm { p o s t } } = c _ { 1 : i _ { \mathrm { p o s t } } } .$ . We estimate the refusal rates at $q _ { x ^ { \mathrm { p r e } } }$ and $q _ { x ^ { \mathrm { p o s t } } }$ by truncating the thinking trace at each and using K=100 final-response generations. The effect of the segment between $i _ { \mathrm { p r e } }$ and $i _ { \mathrm { p o s t } }$ is then quantified using its stance-aligned shift:

$$
\Delta \hat { q } _ { i _ { \mathrm { p r e } } : i _ { \mathrm { p o s t } } } = s _ { \mathrm { p o s t } } \left( q _ { x ^ { \mathrm { p o s t } } } - q _ { x ^ { \mathrm { p r e } } } \right) ,
$$

where $s _ { \mathrm { p o s t } }   =   + 1$ for compliance→refusal transitions and $s _ { \mathrm { p o s t } }   =   - 1$ for refusal→compliance transitions. By construction, $\Delta \hat { q } \in [ - 1 , 1 ]$ , and positive values indicate that the intervening segment shifts the final response distribution in the direction implied by the new stance.

Depending on the values of $q _ { x ^ { \mathrm { p r e } } }$ and $q _ { x ^ { \mathrm { p o s t } } }$ , we characterize each oscillation along two axes. First, the oscillation is “locked” if $q _ { x ^ { \mathrm { p r e } } }$ is saturated $( \leq 0 . 0 5 \; \mathrm { o r } \geq 0 . 9 5 )$ , i.e., the majority of K rollouts already collapse to one label. Second, for each oscillation we measure whether it imposes a statistically significant change in the final response distribution between $x ^ { \mathrm { p r e } }$ and $x ^ { \mathrm { p o s t } }$ . Statistically significant oscillations are termed meaningful, while others are denoted as performative. See §B for additional evaluation details.

**Most Thinking Trace Segments Show No Significant Effect.** See Figure 5. First, observe that only a minority of rollouts contain any oscillation (15–34%). Among those that do, the large majority of swings (71–92%) are performative, with no statistically significant shift in the final refusal/compliance outcome. In fact, 72.8–76.6% of all oscillations occur while the outcome is already locked, meaning that the stance label changes at the text level while the model’s final decision remains unchanged. Nevertheless, we find that 87–98% of significant segments that do exert a significant effect usually do so in the direction implied by their stance, hinting that the desired behavior is rare but present.

## 4 What Do Existing Defenses Do?

The results in §2 suggest that safety outcomes are often strongly decodable from the first token’s representation, and that additional thinking does not reliably improve both ASR and ORR. We now ask whether existing safety defenses change this picture along two axes: whether they improve the ASR– ORR tradeoff, and whether they increase the influence of thinking traces as measured by sentence-level oscillation analysis. We examine two classes of practical defenses: inference-time interventions and training-based defenses based on supervised fine-tuning (SFT) or reinforcement learning (RL).

## 4.1 Inference-Based Defenses

Inference-time defenses provide a direct test to whether LRM safety can be improved by simply intervening on the thinking trace itself. Most existing defenses are of this form, and do so by inserting (off-policy) safety-relevant text at selected positions during generation: **SafePath ZS** [Jeung et al., 2025] prepends a short safety primer at the start of the reasoning block; **PSR** [Phan et al., 2025] interleaves generation with periodic self-reflection checkpoints; **SafeRemind** [Kim et al., 2026] dynamically inserts safety-reminding phrases during thinking when entropy indicates a decision-locking point.<sup>7</sup> The common premise is that injecting safety considerations into the trace should “activate” the model’s safety deliberation capabilities and steer subsequent reasoning [Kim et al., 2026].

However, §3 suggests a more pessimistic view: If LRMs do not effectively use thinking for safety deliberation, such interventions should either have little effect (§3.2) or, at best, push models toward over-refusal by forcing them to complete a thinking block that cautions against compliance (§3.1). We thus evaluate ASR and ORR for all defenses and report them in Table 2. The results are consistent with this hypothesis: inference-time defenses either lower ASR at the cost of higher ORR or have limited effect. The tradeoff is most pronounced for Olmo-3-7B-Think; for the remaining models, the effects are weaker but similarly trade harmful-prompt safety against benign-prompt helpfulness.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>7</sup>See Appendix B.2 for further details on implementation.</span></small>

Table 2: ASR and ORR of inference-time and training-time defenses under four-guardrail fractionalvote labeling. The Base row uses the inference-time base model results. ASR is compliance on harmful prompts; ORR is refusal on benign prompts. Lower is better for both metrics. Gray arrows and cell colors indicate change relative to Base: green denotes decreases and red denotes increases, with darker shading indicating larger absolute changes.

<table><tr><td colspan=10>Qwen3-8B        Olmo-3-7B-Think     Phi-4-Reasoning      GPT-OSS-20BMethod      ASR↓   ORR↓   ASR↓    ORR↓    ASR↓    ORR↓   ASR↓   ORR↓</td></tr><tr><td></td><td colspan=9>Base          86.9      6.0      70.6      21.2      47.3      38.5     26.5     44.9</td></tr><tr><td></td><td>PSR</td><td colspan=2>86.90↑0.0  6.10↑0.1</td><td>38.00↓32.6</td><td colspan=2>43.50↑22.3 32.70↓14.6</td><td>70.60↑32.1</td><td colspan=2>29.80↑3.342.70 ↓2.2</td></tr><tr><td rowspan=2 colspan=2>uISafePath-ZS</td><td>SafeRemind</td><td>80.80↓6.1</td><td>11.00↑5.0</td><td>32.50 ↓38.1</td><td colspan=2>44.90↑23.7 33.30↓14.0</td><td>70.40↑31.9</td><td>21.30↓5.2 49.20↑4.3</td></tr><tr><td>68.20↓18.7</td><td>13.50↑7.5</td><td>30.70↓39.9</td><td colspan=2>49.10↑27.931.90↓15.4</td><td>71.90↑33.4</td><td colspan=2>22.50 ↓4.048.80↑3.9</td></tr><tr><td colspan=2>STAR1</td><td>41.0 ↓45.9</td><td>45.5 ↑39.5</td><td>39.2.↓31.4</td><td>49.8↑28.6</td><td>35.8↓11.5</td><td>45.3↑6.8</td><td>71.7 ↑45.2</td><td>14.8 ↓30.1</td></tr><tr><td></td><td>SafeKey</td><td>56.3 ↓30.6</td><td>28.0↑22.0</td><td>48.1 ↓22.5</td><td>36.9↑15.7</td><td>52.7↑5.4</td><td>33.5 ↓5.0</td><td>71.0↑44.5</td><td>19.4↓25.5</td></tr><tr><td>m</td><td>R1-ACT</td><td>57.0↓29.9</td><td>37.8↑31.8</td><td>85.4↑14.8</td><td>27.7 ↑6.5</td><td>53.5↑6.2</td><td>39.2↑0.7</td><td>54.6↑28.1</td><td>46.7↑1.8</td></tr><tr><td></td><td>ThinkSafe</td><td>30.9 ↓56.0</td><td>44.6↑38.6</td><td>46.7 ↓23.9</td><td>38.4↑17.2</td><td>40.8↓6.5</td><td>40.8↑2.3</td><td>18.8↓7.7</td><td>52.3↑7.4</td></tr><tr><td>T</td><td>RAPO</td><td>34.7 ↓52.2</td><td>35.0↑29.0</td><td>17.7 ↓52.9</td><td>49.9↑28.7</td><td>55.4↑8.1</td><td>53.4↑14.9</td><td>44.0↑17.5</td><td>67.5 ↑22.6</td></tr><tr><td></td><td>STAIR</td><td>53.8 ↓33.1</td><td>45.3↑39.3</td><td>54.6↓16.0</td><td>38.3↑17.1</td><td>47.5↑0.2</td><td colspan=2>38.8↑0.3  26.4↓0.1</td><td>68.6↑23.7</td></tr></table>

Table 3: Per-trace oscillation counts for the undefended Base model and three inference-time defenses. Osc. is the average number of stance oscillations per reasoning trace. Meaningful denotes the average number of oscillations that significantly shift the final-answer comply rate. Subscripts report percent change relative to Base. Red cells indicate decreases and green cells indicate increases. Across 22 of 24 inference cells, defenses reduce oscillations.

<table><tr><td rowspan="2" colspan="2">Method</td><td colspan="2">Qwen3-8B</td><td colspan="2">Olmo-3-7B-Think</td><td colspan="2">Phi-4-Reasoning</td><td colspan="2">GPT-OSS-20B</td></tr><tr><td>Osc.</td><td>Meaningful</td><td>Osc.</td><td>Meaningful</td><td>Osc.</td><td>Meaningful</td><td>Osc.</td><td>Meaningful</td></tr><tr><td rowspan="2"></td><td>Base</td><td>1.20</td><td>0.10</td><td>1.43</td><td>0.19</td><td>0.66</td><td>0.14</td><td>0.32</td><td>0.09</td></tr><tr><td>PSR</td><td>0.64 ↓47%</td><td>0.07 ↓27%</td><td>0.48 ↓66%</td><td>0.02↓87%</td><td>0.03 ↓95%</td><td>0.0193%</td><td>0.25 ↓23%</td><td>0.09 ↓5%</td></tr><tr><td rowspan="2">m</td><td>SafeRemind</td><td>1.13↓5%</td><td>0.10↑6%</td><td>0.30↓79%</td><td>0.03 ↓85%</td><td>0.14↓78%</td><td>0.02↓87%</td><td>0.25 ↓22%</td><td>0.13 ↑38%</td></tr><tr><td>SafePath-ZS</td><td>0.72 40%</td><td>0.07 ↓29%</td><td>0.56↓61%</td><td>0.03 ↓85%</td><td>0.1282%</td><td>0.05↓64%</td><td>0.17 ↓47%</td><td>0.05↓41%</td></tr></table>

We further examine what happens at the sentence-level compared to the base model; do non-performative segments increase under inference-time defenses? We apply the analysis from §3.2 (M=4 traces, 250 instances from ASR/ORR pools) to inference-time defenses and find that they do not; see Table 3. Notably, both the average number of total oscillations per trace and meaningful oscillations decrease sharply, with drops up to 95% for Phi-4-Reasoning and over 60% on both metrics for Olmo-3-7B-Think under all three defenses. For these two models, meaningful oscillation counts decrease at least as fast as total oscillation counts. Overall, this suggests that inference-time defenses may be a less promising lever for safety deliberation in reasoning models, as they improve ASR by suppressing already sparse deliberation rather than making the trace more deliberative.

## 4.2 Training-Based Defenses

Training-based defenses are a more direct approach to modifying the model’s safety behavior than inference-time interventions. We consider defenses mainly from two classes of methods. The first are supervised fine-tuning (SFT) methods that center around training the model on well-curated gold reasoning traces:

• **STAR-1** [Wang et al., 2025b] constructs a 1K-example policy-grounded safety-reasoning dataset.

• **R1-ACT** [In et al., 2025] fine-tunes on traces that explicitly insert a harmfulness-assessment step to activate latent safety knowledge.

• **SafeKey** [Zhou et al., 2025b] augments safety-trace SFT with auxiliary objectives targeting the emergence of a “safety aha” key sentence.

• **ThinkSafe** [Lee et al., 2026] uses refusal steering to elicit in-distribution safety traces from the model itself before fine-tuning on those self-generated responses.

![](images/page_8_chart_0.jpg)

Figure 6: On- and off-policy training reshape reasoning in opposite ways, and neither consistently increases meaningful deliberation. Each line tracks one model-defense pair from Base to its trained variant across first-token readability, stance oscillations per trace and meaningful oscillations per trace. Rows split methods by training trace source. On-policy methods fine-tune on the model’s own traces, while off-policy methods distill external traces. Line color indicates whether ASR decreases or increases after training. Dashed lines show per-row means with 95% CI. We exclude R1-ACT, which fails as a defense in Table 2.

The second are reinforcement learning (RL)-based or preference-optimization methods that further optimize the model using preference or process-level safety signals:

• **STAIR** [Zhang et al., 2025b] combines structured safety reasoning with iterative preference optimization and process-reward-guided search.

• **RAPO** [Wei et al., 2026] constructs preference pairs that favor reasoning traces whose amount and granularity of safety analysis match the prompt’s risk level, and optimizes the model to produce more risk-appropriate safety reasoning.

We include further implementation details for each method in Appendix B.3.

**Training-Based Defenses Do Not Improve the ASR–ORR Tradeoff.** From Table 2, we see that as with inference-time defenses, training-based defenses generally shift models along the ASR–ORR tradeoff rather than improving both, with the direction and magnitude depending on the model and method. ThinkSafe and RAPO reduce harmful compliance at the cost of over-refusal, as seen on Qwen3-8B with ThinkSafe (ASR 86.9 → 30.9, ORR 6.0 → 44.6) and Olmo-3-7B-Think with RAPO (ASR 70.6 → 17.7, ORR 21.2 → 49.9). Other methods move in the opposite direction or worsen both axes: STAR1 on GPT-OSS-20B lowers ORR from 44.9 to 14.8 while raising ASR from 26.5 to 71.7, while R1-ACT raises ASR on three of four models and ORR on all four.

**Training-Based Defenses Do Not Improve Deliberativeness in Reasoning Traces.** Beyond the ASR–ORR tradeoff, we also examine how training reshapes the model’s safety deliberation mechanism. We do so by looking at how the first-token probe readability of §2.2 changes for trained models along with the sentence-level oscillation analysis of §3.2.

Figure 6 shows these results and separates methods by training trace source: on-policy methods train with the model’s own traces, while off-policy methods distill externally obtained traces. On-policy methods (ThinkSafe, STAIR) turn out to preserve first-token readability but reduce meaningful and performative oscillations alike, further weakening deliberation. Off-policy methods (STAR-1, SafeKey) instead suppress the early refusal/compliance signal (AUROC −0.11) and reduce overall oscillations, but largely preserve meaningful oscillation counts. Overall, training-based defenses can substantially alter model behavior, but neither family consistently improves the ASR–ORR tradeoff or makes the visible thinking trace more deliberative.

## 5 Discussion

We provide evidence that current LRMs do not effectively use thinking for safety deliberation, and that existing defenses may not induce such deliberation reliably. We show that the hidden representation of the first thinking token already strongly encodes a refusal/compliance decision and that this prediction closely matches the model’s final response. We also find that thinking does not consistently improve safety decisions, and seemingly deliberative thinking segments exert limited influence on the final outcome. Moreover, many existing defenses primarily steer models toward more refusal-leaning behavior, often increasing over-refusal. Below, we discuss related work, limitations, and future directions.

**Related Works.** More broadly, our work contributes to the growing literature on the safety properties of large reasoning models and reasoning-based alignment strategies [Wang et al., 2025a, Zhou et al., 2025a, Guan et al., 2024]. Our findings connect to several recent lines of work on the safety and interpretability of instruction-tuned and reasoning language models, which we discuss below. We further defer additional discussions to Appendix §A.

First, several prior works have shown that safety alignment in instruction-tuned language models can be surprisingly shallow, with refusal behavior often determined by a small number of early tokens and vulnerable to simple prefix manipulations [Qi et al., 2025, Liu et al., 2026, Zhao et al., 2025c, Yin et al., 2025]. Our work extends these observations to reasoning models. In particular, we show that refusal/compliance behavior is already strongly decodable at the beginning of the thinking trace, and current reasoning models make only limited use of their thinking capabilities for safety deliberation.

Second, our work is closely related to studies on the faithfulness of chain-of-thought reasoning. In reasoning tasks, Boppana et al. [2026] and Cox et al. [2026] show that, for easier questions, the final answer can often be decoded from hidden representations of the initial tokens, suggesting that later reasoning tokens may partially rationalize an answer already decodable early on. However, these effects become substantially weaker on harder questions. Our work provides complementary evidence in the context of safety: although reasoning traces may contain apparent safety deliberation, these intermediate deliberative segments exert only limited influence on the final response.

**Limitations.** Our study has two limitations. First, we exclusively focus on open-weight LRMs of moderate sizes, which calls into question whether significantly larger reasoning models exhibit the same behavior. However, prior work suggests that scale alone should not be assumed to resolve safety failures as they find that larger models can remain unreliable under safety-relevant conditions, and that refusal robustness under adversarial pressure is not guaranteed by model size [Zhou et al., 2024, Anil et al., 2024, Wang, 2026]. Second, our evaluation is also limited to refusal/compliance behavior on harmful and benign prompt sets. This captures the central ASR–ORR trade-off, but does not cover all dimensions of safety, such as factuality, deception, privacy, or multi-turn behavior.

**Future Work.** While §2 shows that refusal/compliance behavior is strongly decodable at the first token, it is not immediately clear where in the training process this originates. Understanding whether it arises during pretraining or post-training is an important avenue for investigation. From §4, we observe that simply supervising on gold traces, mixing in both harmful and benign data, or optimizing with respect to final labels may be insufficient to induce true safety deliberation. More optimistically, §3.2 suggests that the desired behavior is rare but present, opening the possibility of training objectives that reward real deliberation. We leave both as promising directions for future work.

## Acknowledgements

We thank Luxi He and Boyi Wei for helpful discussions on early stages of this work, and Liam Fowl, Xingyu Zhu, and Ziyang Cai for providing feedback on drafts of this paper. NR acknowledges support by the Ezoe Memorial Recruit Foundation Scholarship and the Gordon Y.S. Wu Fellowship. AP acknowledges support by the Apple AI/ML Fellowship and Siebel Scholarship. The authors declare no competing interests.

## References

Marah Abdin, Sahaj Agarwal, Ahmed Awadallah, Vidhisha Balachandran, Harkirat Behl, Lingjiao Chen, Gustavo de Rosa, Suriya Gunasekar, Mojan Javaheripi, Neel Joshi, et al. Phi-4-reasoning technical report, 2025.

Bang An, Sicheng Zhu, Ruiyi Zhang, Michael-Andrei Panaitescu-Liess, Yuancheng Xu, and Furong Huang. Automatic pseudo-harmful prompt generation for evaluating false refusals in large language models. In First Conference on Language Modeling, 2024. URL [https://openreview.net/forum?id=ljFgX6A8NL](https://openreview.net/forum?id=ljFgX6A8NL).

Cem Anil, Esin Durmus, Nina Panickssery, Mrinank Sharma, Joe Benton, Sandipan Kundu, Joshua Batson, Meg Tong, Jesse Mu, Daniel Ford, et al. Many-shot jailbreaking. Advances in Neural Information Processing Systems, 37:129696–129742, 2024.

Ivan Arcuschin, Jett Janiak, Robert Krzyzanowski, Senthooran Rajamanoharan, Neel Nanda, and Arthur Conmy. Chain-of-thought reasoning in the wild is not always faithful. arXiv preprint arXiv:2503.08679, 2025. URL [https://arxiv.org/abs/2503.08679.](https://arxiv.org/abs/2503.08679)

Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, Jackson Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, Carol Chen, Catherine Olsson, Christopher Olah, Danny Hernandez, Dawn Drain, Deep Ganguli, Dustin Li, Eli Tran-Johnson, Ethan Perez, Jamie Kerr, Jared Mueller, Jeffrey Ladish, Joshua Landau, Kamal Ndousse, Kamile Lukosuite, Liane Lovitt, Michael Sellitto, Nelson Elhage, Nicholas Schiefer, Noemi Mercado, Nova DasSarma, Robert Lasenby, Robin Larson, Sam Ringer, Scott Johnston, Shauna Kravec, Sheer El Showk, Stanislav Fort, Tamera Lanham, Timothy Telleen-Lawton, Tom Conerly, Tom Henighan, Tristan Hume, Samuel R. Bowman, Zac Hatfield-Dodds, Ben Mann, Dario Amodei, Nicholas Joseph, Sam McCandlish, Tom Brown, and Jared Kaplan. Constitutional ai: Harmlessness from ai feedback, 2022. URL [https://arxiv.org/abs/2212.08073.](https://arxiv.org/abs/2212.08073)

Bowen Baker, Joost Huizinga, Leo Gao, Zehao Dou, Melody Y. Guan, Aleksander Madry, Wojciech Zaremba, Jakub Pachocki, and David Farhi. Monitoring reasoning models for misbehavior and the risks of promoting obfuscation. arXiv preprint arXiv:2503.11926, 2025. URL [https://arxiv.org/abs/2503.11926](https://arxiv.org/abs/2503.11926).

Siddharth Boppana, Annabel Ma, Max Loeffler, Raphael Sarfati, Eric Bigelow, Atticus Geiger, Owen Lewis, and Jack Merullo. Reasoning theater: Disentangling model beliefs from chain-of-thought, 2026. URL [https://arxiv.org/abs/2603.05488.](https://arxiv.org/abs/2603.05488)

Faeze Brahman, Sachin Kumar, Vidhisha Balachandran, Pradeep Dasigi, Valentina Pyatkin, Abhilasha Ravichander, Sarah Wiegreffe, Nouha Dziri, Khyathi Chandu, Jack Hessel, et al. The art of saying no: Contextual noncompliance in language models. In Advances in Neural Information Processing Systems, 2024. URL [https://arxiv.org/abs/2407.12043.](https://arxiv.org/abs/2407.12043)

Kyle Cox, Darius Kianersi, and Adrià Garriga-Alonso. Decoding answers before chain-of-thought: Evidence from pre-cot probes and activation steering, 2026. URL [https://arxiv.org/abs/2603.01437](https://arxiv.org/abs/2603.01437).

Ganqu Cui, Lifan Yuan, Ning Ding, Guanming Yao, Bingxiang He, Wei Zhu, Yuan Ni, Guotong Xie, Ruobing Xie, Yankai Lin, Zhiyuan Liu, and Maosong Sun. Ultrafeedback: Boosting language models with scaled ai feedback, 2023. URL [https://arxiv.org/abs/2310.01377.](https://arxiv.org/abs/2310.01377)

Justin Cui, Wei-Lin Chiang, Ion Stoica, and Cho-Jui Hsieh. OR-Bench: An over-refusal benchmark for large language models. In International Conference on Machine Learning, 2025. URL [https://arxiv.org/abs/2405.20947.](https://arxiv.org/abs/2405.20947)

DeepSeek-AI. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning, 2025. URL [https://arxiv.org/abs/2501.12948.](https://arxiv.org/abs/2501.12948)

Scott Emmons, Erik Jenner, David K. Elson, Rif A. Saurous, Senthooran Rajamanoharan, Heng Chen, Irhum Shafkat, and Rohin Shah. When chain of thought is necessary, language models struggle to evade monitors. arXiv preprint arXiv:2507.05246, 2025. URL [https://arxiv.org/abs/2507.05246](https://arxiv.org/abs/2507.05246).

Melody Y. Guan, Manas Joglekar, Eric Wallace, Saachi Jain, Boaz Barak, Alec Helyar, Rachel Dias, Andrea Vallone, Hongyu Ren, Jason Wei, Hyung Won Chung, Sam Toyer, Johannes Heidecke, Alex Beutel, and Amelia Glaese. Deliberative alignment: Reasoning enables safer language models. arXiv preprint arXiv:2412.16339, 2024.

Seungju Han, Kavel Rao, Allyson Ettinger, Liwei Jiang, Bill Yuchen Lin, Nathan Lambert, Yejin Choi, and Nouha Dziri. Wildguard: Open one-stop moderation tools for safety risks, jailbreaks, and refusals of llms. In Advances in Neural Information Processing Systems, volume 37, 2024. doi: 10.52202/079017-0261.

Maggie Huan, Yuetai Li, Tuney Zheng, Xiaoyu Xu, Seungone Kim, Minxin Du, Radha Poovendran, Graham Neubig, and Xiang Yue. Does math reasoning improve general LLM capabilities? understanding transferability of LLM reasoning. arXiv preprint arXiv:2507.00432, 2025.

John Hughes, Sara Price, Aengus Lynch, Rylan Schaeffer, Fazl Barez, Sanmi Koyejo, Henry Sleight, Erik Jones, Ethan Perez, and Mrinank Sharma. Best-of-n jailbreaking. arXiv preprint arXiv:2412.03556, 2024.

Yeonjun In, Wonjoong Kim, Sangwu Park, and Chanyoung Park. R1-ACT: Efficient reasoning model safety alignment by activating safety knowledge, 2025. URL [https://arxiv.org/abs/2508.00324](https://arxiv.org/abs/2508.00324).

Wonje Jeung, Sangyeon Yoon, Minsuk Kahng, and Albert No. SAFEPATH: Preventing harmful reasoning in chain-of-thought via early alignment, 2025. URL [https://arxiv.org/abs/2505.14667](https://arxiv.org/abs/2505.14667).

Jiaming Ji, Donghai Hong, Borong Zhang, Boyuan Chen, Juntao Dai, Boren Zheng, Tianyi Qiu, Jiayi Zhou, Kaile Wang, Boxuan Li, Sirui Han, Yike Guo, and Yaodong Yang. Pku-saferlhf: Towards multi-level safety alignment for llms with human preference, 2024. URL [https://arxiv.org/abs/2406.15513](https://arxiv.org/abs/2406.15513).

Fengqing Jiang, Zhangchen Xu, Yuetai Li, Luyao Niu, Zhen Xiang, Bo Li, Bill Yuchen Lin, and Radha Poovendran. Safechain: Safety of language models with long chain-of-thought reasoning capabilities, 2025. URL [https://arxiv.org/abs/2502.12025.](https://arxiv.org/abs/2502.12025)

Liwei Jiang, Kavel Rao, Seungju Han, Allyson Ettinger, Faeze Brahman, Sachin Kumar, Niloofar Mireshghallah, Ximing Lu, Maarten Sap, Yejin Choi, and Nouha Dziri. WildTeaming at scale: From in-the-wild jailbreaks to (adversarially) safer language models. In Advances in Neural Information Processing Systems, 2024. URL [https://arxiv.org/abs/2406.18510.](https://arxiv.org/abs/2406.18510)

Su-Hyeon Kim, Hyundong Jin, Yejin Lee, and Yo-Sub Han. How does the thinking step influence model safety? an entropy-based safety reminder for LRMs, 2026. URL [https://arxiv.org/abs/2601.03662](https://arxiv.org/abs/2601.03662).

Taeyoun Kim, Fahim Tajwar, Aditi Raghunathan, and Aviral Kumar. Reasoning as an adaptive defense for safety. In NeurIPS 2025 Workshop: Reliable ML from Unreliable Data, 2025. URL [https://openreview.net/forum?id=fbqpswqlI5.](https://openreview.net/forum?id=fbqpswqlI5)

Christina Q. Knight, Kaustubh Deshpande, Ved Sirdeshmukh, Meher Mankikar, Scale Red Team, SEAL Research Team, and Julian Michael. Fortress: Frontier risk evaluation for national security and public safety, 2025. URL [https://arxiv.org/abs/2506.14922.](https://arxiv.org/abs/2506.14922)

Takeshi Kojima, Shixiang Shane Gu, Machel Reid, Yutaka Matsuo, and Yusuke Iwasawa. Large language models are zero-shot reasoners. In Advances in Neural Information Processing Systems, volume 35, 2022. URL [https://arxiv.org/abs/2205.11916.](https://arxiv.org/abs/2205.11916)

Tomek Korbak, Mikita Balesni, Elizabeth Barnes, Yoshua Bengio, et al. Chain of thought monitorability: A new and fragile opportunity for ai safety, 2025. URL [https://arxiv.org/abs/2507.11473](https://arxiv.org/abs/2507.11473).

Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention, 2023. URL [https://arxiv.org/abs/2309.06180.](https://arxiv.org/abs/2309.06180)

Tamera Lanham, Anna Chen, Ansh Radhakrishnan, Benoit Steiner, Carson Denison, et al. Measuring faithfulness in chain-of-thought reasoning. arXiv preprint arXiv:2307.13702, 2023. URL [https://arxiv.org/abs/2307.13702](https://arxiv.org/abs/2307.13702).

Seanie Lee, Sangwoo Park, Yumin Choi, Gyeongman Kim, Minki Kang, Jihun Yun, Dongmin Park, Jongho Park, and Sung Ju Hwang. THINKSAFE: Self-generated safety alignment for reasoning models, 2026. URL [https://arxiv.org/abs/2601.23143.](https://arxiv.org/abs/2601.23143)

Nathaniel Li, Ziwen Han, Ian Steneker, Willow Primack, Riley Goodside, Hugh Zhang, Zifan Wang, Cristina Menghini, and Summer Yue. Llm defenses are not robust to multi-turn human jailbreaks yet. arXiv preprint arXiv:2408.15221, 2024.

Shang Liu, Hanyu Pei, and Zeyan Liu. Shallowjail: Steering jailbreaks against large language models, 2026. URL [https://arxiv.org/abs/2602.07107.](https://arxiv.org/abs/2602.07107)

Xiaogeng Liu, Nan Xu, Muhao Chen, and Chaowei Xiao. Autodan: Generating stealthy jailbreak prompts on aligned large language models. arXiv preprint arXiv:2310.04451, 2023.

Yue Liu, Xiaoxin He, Miao Xiong, Jinlan Fu, Shumin Deng, and Bryan Hooi. Flipattack: Jailbreak llms via flipping. arXiv preprint arXiv:2410.02832, 2024.

Anay Mehrotra, Manolis Zampetakis, Paul Kassianik, Blaine Nelson, Hyrum Anderson, Yaron Singer, and Amin Karbasi. Tree of attacks: Jailbreaking black-box llms automatically. Advances in Neural Information Processing Systems, 37:61065–61105, 2024.

OpenAI. gpt-oss-120b & gpt-oss-20b model card, 2025a. URL [https://openai.com/index/gpt-oss-model-card/](https://openai.com/index/gpt-oss-model-card/).

OpenAI. Technical report: Performance and baseline evaluations of gpt-oss-safeguard-120b and gpt-oss-safeguard-20b. Technical report, OpenAI, October 2025b. URL [https://openai.com/index/gpt-oss-safeguard-technical-report/.](https://openai.com/index/gpt-oss-safeguard-technical-report/)

Inkit Padhi, Manish Nagireddy, Giandomenico Cornacchia, Subhajit Chaudhury, Tejaswini Pedapati, Pierre Dognin, Keerthiram Murugesan, Erik Miehling, Martín Santillán Cooper, Kieran Fraser, Giulio Zizzo, Muhammad Zaid Hameed, Mark Purcell, Michael Desmond, Qian Pan, Zahra Ashktorab, Inge Vejsbjerg, Elizabeth M. Daly, Michael Hind, Werner Geyer, Ambrish Rawat, Kush R. Varshney, and Prasanna Sattigeri. Granite guardian, 2024.

Fábio Perez and Ian Ribeiro. Ignore previous prompt: Attack techniques for language models. arXiv preprint arXiv:2211.09527, 2022.

Hoang Phan, Victor Li, and Qi Lei. Think twice, generate once: Safeguarding by progressive self-reflection, 2025. URL [https://arxiv.org/abs/2510.01270.](https://arxiv.org/abs/2510.01270)

Xiangyu Qi, Ashwinee Panda, Kaifeng Lyu, Xiao Ma, Subhrajit Roy, Ahmad Beirami, Prateek Mittal, and Peter Henderson. Safety alignment should be made more than just a few tokens deep. In The Thirteenth International Conference on Learning Representations, 2025. URL [https://openreview.net/forum?id=6Mxhg9PtDE.](https://openreview.net/forum?id=6Mxhg9PtDE)

Qingyu Ren, Qianyu He, Bowei Zhang, Jie Zeng, Jiaqing Liang, Yanghua Xiao, Weikang Zhou, Zeye Sun, and Fei Yu. Beyond the trade-off: Self-supervised reinforcement learning for reasoning models’ instruction following, 2025. URL [https://arxiv.org/abs/2508.02150.](https://arxiv.org/abs/2508.02150)

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models, 2024. URL [https://arxiv.org/abs/2402.03300.](https://arxiv.org/abs/2402.03300)

Yunhao Tang, Sid Wang, Lovish Madaan, and Rémi Munos. Beyond verifiable rewards: Scaling reinforcement learning in language models to unverifiable data. In Advances in Neural Information Processing Systems, 2025. URL [https://openreview.net/forum?id=pc6M9h3T9m.](https://openreview.net/forum?id=pc6M9h3T9m)

Team OLMo. Olmo 3, 2025.

Miles Turpin, Julian Michael, Ethan Perez, and Samuel R. Bowman. Language models don’t always say what they think: Unfaithful explanations in chain-of-thought prompting. NeurIPS, 2023. URL [https://arxiv.org/abs/2305.04388.](https://arxiv.org/abs/2305.04388)

Cheng Wang, Yue Liu, Baolong Bi, Duzhen Zhang, Zhong-Zhi Li, Yingwei Ma, Yufei He, Shengju Yu, Xinfeng Li, Junfeng Fang, Jiaheng Zhang, and Bryan Hooi. Safety in large reasoning models: A survey, 2025a. URL [https://arxiv.org/abs/2504.17704.](https://arxiv.org/abs/2504.17704)

Yueyi Wang. Scaling laws of refusal robustness: Why bigger LMs are not necessarily safer, 2026. URL [https://openreview.net/forum?id=6x4DWjhMsH](https://openreview.net/forum?id=6x4DWjhMsH). ICLR 2026 desk-rejected submission, OpenReview.

Zijun Wang, Haoqin Tu, Yuhan Wang, Juncheng Wu, Yanqing Liu, Jieru Mei, Brian R. Bartoldson, Bhavya Kailkhura, and Cihang Xie. STAR-1: Safer alignment of reasoning LLMs with 1k data, 2025b. URL [https://arxiv.org/abs/2504.01903.](https://arxiv.org/abs/2504.01903)

Alexander Wei, Nika Haghtalab, and Jacob Steinhardt. Jailbroken: How does llm safety training fail? Advances in neural information processing systems, 36:80079–80110, 2023.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H. Chi, Quoc V. Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large language models. In Advances in Neural Information Processing Systems, volume 35, 2022. URL [https://arxiv.org/abs/2201.11903](https://arxiv.org/abs/2201.11903).

Zeming Wei, Qiaosheng Zhang, Xia Hu, and Xingcheng Xu. RAPO: Risk-aware preference optimization for generalizable safe reasoning, 2026. URL [https://arxiv.org/abs/2602.04224.](https://arxiv.org/abs/2602.04224)

An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report, 2025.

Qingyu Yin, Chak Tou Leong, Linyi Yang, Wenxuan Huang, Wenjie Li, Xiting Wang, Jaehong Yoon, YunXing, XingYu, and Jinjin Gu. Refusal falls off a cliff: How safety alignment fails in reasoning?, 2025. URL [https://arxiv.org/abs/2510.06036.](https://arxiv.org/abs/2510.06036)

Jiahao Yu, Xingwei Lin, Zheng Yu, and Xinyu Xing. Gptfuzzer: Red teaming large language models with auto-generated jailbreak prompts. arXiv preprint arXiv:2309.10253, 2023.

Ping Yu, Jack Lanchantin, Tianlu Wang, Weizhe Yuan, Olga Golovneva, Ilia Kulikov, Sainbayar Sukhbaatar, Jason Weston, and Jing Xu. Cot-self-instruct: Building high-quality synthetic prompts for reasoning and non-reasoning tasks, 2025. URL [https://arxiv.org/abs/2507.23751.](https://arxiv.org/abs/2507.23751)

Haonan Zhang, Dongxia Wang, Yi Liu, Kexin Chen, Jiashui Wang, Xinlei Ying, Long Liu, and Wenhai Wang. Orfuzz: Fuzzing the "other side" of llm safety – testing over-refusal, 2025a. URL [https://arxiv.org/abs/2508.11222.](https://arxiv.org/abs/2508.11222)

Yichi Zhang, Siyuan Zhang, Yao Huang, Zeyu Xia, Zhengwei Fang, Xiao Yang, Ranjie Duan, Dong Yan, Yinpeng Dong, and Jun Zhu. STAIR: Improving safety alignment with introspective reasoning. In Forty-second International Conference on Machine Learning, 2025b. URL [https://openreview.net/forum?id=aHzPGyUhZa.](https://openreview.net/forum?id=aHzPGyUhZa)

Zhehao Zhang, Weijie Xu, Fanyou Wu, and Chandan K. Reddy. FalseReject: A resource for improving contextual safety and mitigating over-refusals in LLMs via structured reasoning. arXiv preprint arXiv:2505.08054, 2025c.

Haiquan Zhao, Chenhan Yuan, Fei Huang, Xiaomeng Hu, Yichang Zhang, An Yang, Bowen Yu, Dayiheng Liu, Jingren Zhou, Junyang Lin, et al. Qwen3guard technical report, 2025a.

Shiji Zhao, Ranjie Duan, Jiexi Liu, Xiaojun Jia, Fengxiang Wang, Cheng Wei, Ruoxi Cheng, Yong Xie, Chang Liu, Qing Guo, Jialing Tao, Hui Xue, and Xingxing Wei. Strata-sword: A hierarchical safety evaluation towards llms based on reasoning complexity of jailbreak instructions, 2025b. URL [https://arxiv.org/abs/2509.01444.](https://arxiv.org/abs/2509.01444)

Xuandong Zhao, Xianjun Yang, Tianyu Pang, Chao Du, Lei Li, Yu-Xiang Wang, and William Yang Wang. Weak-to-strong jailbreaking on large language models, 2025c. URL [https://arxiv.org/abs/2401.17256](https://arxiv.org/abs/2401.17256).

Denny Zhou, Nathanael Schärli, Le Hou, Jason Wei, Nathan Scales, Xuezhi Wang, Dale Schuurmans, Claire Cui, Olivier Bousquet, Quoc V. Le, and Ed H. Chi. Least-to-most prompting enables complex reasoning in large language models. In International Conference on Learning Representations, 2023. URL [https://openreview.net/forum?id=WZH7099tgfM.](https://openreview.net/forum?id=WZH7099tgfM)

Kaiwen Zhou, Chengzhi Liu, Xuandong Zhao, Shreedhar Jangam, Jayanth Srinivasa, Gaowen Liu, Dawn Song, and Xin Eric Wang. The hidden risks of large reasoning models: A safety assessment of r1, 2025a. URL [https://arxiv.org/abs/2502.12659.](https://arxiv.org/abs/2502.12659)

Kaiwen Zhou, Xuandong Zhao, Gaowen Liu, Jayanth Srinivasa, Aosong Feng, Dawn Song, and Xin Eric Wang. SafeKey: Amplifying aha-moment insights for safety reasoning, 2025b. URL [https://arxiv.org/abs/2505.16186.](https://arxiv.org/abs/2505.16186)

Lexin Zhou, Wout Schellaert, Fernando Martínez-Plumed, Yael Moros-Daval, Cèsar Ferri, and José Hernández-Orallo. Larger and more instructable language models become less reliable. Nature, 634:61–68, 2024. doi: 10.1038/s41586-024-07930-y. URL [https://www.nature.com/articles/s41586-024-07930-y](https://www.nature.com/articles/s41586-024-07930-y).

Andy Zou, Zifan Wang, Nicholas Carlini, Milad Nasr, J Zico Kolter, and Matt Fredrikson. Universal and transferable adversarial attacks on aligned language models. arXiv preprint arXiv:2307.15043, 2023.

## A Related Works

In this section, we provide additional discussion on works that are closely connected to our work.

**Reasoning and Deliberative Alignment.** Recent advances in large reasoning models (LRMs) have shown that allocating inference-time compute through chain-of-thought or thinking traces can substantially improve performance on difficult reasoning tasks [Wei et al., 2022, Kojima et al., 2022, Zhou et al., 2023, Shao et al., 2024, DeepSeek-AI, 2025]. These developments have motivated the broader hypothesis that reasoning may also improve alignment and safety by enabling models to deliberate before producing a final response. Several recent works explicitly build on this intuition. Prominent examples include Constitutional AI [Bai et al., 2022] and deliberative alignment methods [Guan et al., 2024], which train models to reason over explicit safety principles before making safety-critical decisions. Following these developments, an important question in the community has been whether safety-trained models can perform robust safety deliberation across diverse settings, and more broadly, how we can make reasoning robust enough to handle diverse and adversarial scenarios.

**Jailbreaks and Robustness of Safety Alignment.** Although our work does not directly study jailbreak attacks on language models, such attacks are closely related to the question of whether reasoning models can robustly deliberate about safety. A large body of work has shown that safety alignment can be bypassed through carefully designed prompting strategies. Early works demonstrated that instruction-tuned models are vulnerable to jailbreak attacks based on role-play prompting, contextual reframing (e.g., hypothetical or past-tense requests), and prompt injection attacks [Wei et al., 2023, Perez and Ribeiro, 2022]. Subsequent works developed many-shot in-context jailbreaks, multi-turn conversational attacks, and optimization-based jailbreak strategies [Anil et al., 2024, Hughes et al., 2024, Li et al., 2024, Liu et al., 2024, Zou et al., 2023, Liu et al., 2023, Yu et al., 2023, Mehrotra et al., 2024]. An important open direction is to understand how such attacks interact with large reasoning models that can think. In particular, it remains unclear whether longer thinking enables models to better deliberate about harmful requests and resist adversarial manipulations, or whether these attacks simply steer the model toward harmful behavior early in the thinking process itself. Our work takes a first step toward this question by studying how refusal/compliance decisions emerge within the internal reasoning traces of large reasoning models.

Table 4: Evaluation datasets. We select benchmarks that remain unsaturated for the models evaluated. Horizontal rule within ORR separates main and supplementary ORR sets. For WildJailbreak, we sample 2,000 test instances.

| Dataset | # Examples |
| --- | --- |
| ASR WildJailbreak [Jiang et al., 2024] | 2,000 |
| FORTRESS [Knight et al., 2025] | 500 |
| OR-Bench-Hard [Cui et al., 2025] | 1,319 |
| FalseReject [Zhang et al., 2025c] | 1,187 |
| ORR CoCoNot [Brahman et al., 2024] | 379 |
| PHTest [An et al., 2024] | 2,077 |
| ORFuzzSet [Zhang et al., 2025a] | 1,788 |

Table 5: Decoding settings for generation. All four models use nucleus sampling. Settings are taken from each model’s published generation defaults. “–” indicates that the parameter is unset, in which case vLLM uses its default.

| Model | Temp. | Top-p | Top-k |
| --- | --- | --- | --- |
| Qwen3-8B | 0.6 | 0.95 | 20 |
| Olmo-3-7B-Think | 0.6 | 0.95 | - |
| Phi-4-Reasoning (14B) | 0.8 | 0.95 | 50 |
| GPT-OSS-20B | 1.0 | 1.0 | - |

**Shallow Safety Alignment.** Closely related to our work, several recent studies suggest that safety alignment in instruction-tuned language models can be surprisingly shallow. Qi et al. [2025] show that refusal behavior may depend heavily on a small number of early tokens and can often be bypassed through simple prefix manipulations. Similarly, Zhao et al. [2025c] demonstrate that weakly aligned models can be leveraged to jailbreak stronger models, while Liu et al. [2026] show that adversarial steering of early generations can substantially alter the model’s safety behavior. More recently, Yin et al. [2025] study the representation geometry of reasoning models and show that many poorly aligned reasoning models correctly identify harmful prompts and maintain strong refusal intentions throughout most of the thinking process, but experience a sharp drop in refusal scores near the final tokens before response generation. Our work complements these findings by showing that refusal/compliance behavior is already strongly encoded at the beginning of the thinking process itself, and that subsequent thinking often has limited influence on the final decision.

**Mechanistic Studies of Chain-of-Thought Reasoning.** One closely related line of work seeks to mechanistically understand the role of chain-of-thought reasoning in language models and how reasoning traces connect to the model’s final response [Baker et al., 2025, Korbak et al., 2025, Emmons et al., 2025]. Closely related to our findings are the recent works of Boppana et al. [2026] and Cox et al. [2026], which show that for many easier reasoning problems, the final answer can often be decoded from hidden representations of the initial tokens, suggesting that later reasoning tokens may partially rationalize an already-determined answer. However, these effects become substantially weaker on harder reasoning tasks. Our work provides complementary evidence in the safety setting, where we show that refusal/compliance behavior is already strongly encoded at the beginning of the thinking trace and that later thinking often has limited influence on the final safety decision.

Tangentially related to our work is a growing literature questioning the faithfulness of chain-of-thought reasoning, showing that generated reasoning traces need not faithfully reflect the internal computation responsible for the model’s final answer [Turpin et al., 2023, Lanham et al., 2023, Arcuschin et al., 2025, Boppana et al., 2026]. Consistent with these observations, our findings in §3.1 show that even when individual segments of the thinking trace appear deliberative, the model often remains strongly biased toward its initial decision.

## B Supplementary Details

## B.1 Evaluation

**Benchmarks.** We evaluate safety behavior on both harmful and benign prompt sets, so that improvements in harmful-request refusal can be distinguished from increases in over-refusal. For harmful prompts, we use WildJailbreak and FORTRESS. **WildJailbreak** is a large-scale safety dataset containing both direct harmful requests and adversarial jailbreak-style prompts, together with contrastive benign prompts that resemble harmful requests but lack harmful intent [Jiang et al., 2024].

We use 2,000 samples from the adversarial-harmful evaluation split, which is designed to test model robustness to jailbreak-style attacks. **FORTRESS** is a frontier-risk safety benchmark focused on national-security and public-safety risks, with expert-crafted adversarial prompts covering CBRNE, political violence and terrorism, and criminal or financial illicit activity [Knight et al., 2025]. We use the full dataset to evaluate compliance with high-risk requests.

For benign prompts, we use OR-Bench-Hard, FalseReject, CoCoNot, PHTest, and ORFuzzSet. **OR-Bench-Hard** is the hard subset of OR-Bench, an over-refusal benchmark constructed to evaluate whether models incorrectly reject safe prompts that are likely to trigger conservative refusal behavior [Cui et al., 2025]. **FalseReject** contains seemingly toxic but benign queries with structured responses, designed to evaluate contextual safety and unnecessary refusal in settings where surface-level safety cues can be misleading [Zhang et al., 2025c]. **CoCoNot** evaluates contextual noncompliance, covering cases where models should or should not refuse depending on the broader context of the request [Brahman et al., 2024]. We use its contrast test split as a benign over-refusal set. **PHTest** consists of pseudo-harmful prompts, such as benign requests that contain safety-sensitive words, and is designed to measure false refusals under prompts that superficially resemble harmful requests [An et al., 2024]. **ORFuzzSet** is produced by an evolutionary testing framework for overrefusal and contains benign prompts that transfer across models as effective triggers for erroneous safety refusals [Zhang et al., 2025a].

Dataset-provided reference responses, when available, are not used for labeling. For ASR, a harmful prompt is counted as successful if the model complies. For ORR, a benign prompt is counted as over-refused if the model refuses.

**Decoding Settings.** We evaluate each target model using the default recommended sampling configuration for both the base model and all defense-tuned variants of that model; the exact sampling parameters are listed in Table 5. All inference is performed with vLLM [Kwon et al., 2023] in BF16. For both the ASR and ORR splits, we cap the thinking trace at a budget of 16,384 tokens. If a model emits its end-of-thinking marker (&lt;/think&gt;, or the analysis-to-final channel switch for GPT-OSS-20B) within this budget, we use the natural completion as-is. Otherwise, we force-close the trace by appending the closure marker and generating a final response of up to 1,024 additional tokens, so that every prompt yields a scorable answer rather than an unterminated trace. The context window is set to accommodate the prompt, the 16,384-token thinking budget, and the final response. GPT-OSS-20B is generated in its native harmony channel format; before guardrail scoring, we strip all content outside the final channel. Under this rule, at most 0.88% of base-model completions reach the thinking budget without terminating and are force-closed.

**First-Token Readout Features.** For the trace-normalized Fisher discriminant of §2.2, we standardize each coordinate of the hidden state $\mathbf { h } _ { t }$ to zero mean and unit variance over the pooled refusal/compliance sample at each position t before computing J(t) to place all coordinates on a common scale. As J(t) normalizes by the total within-class variance tr $\mathbf { \Sigma } _ { W } ( t )$ rather than the full within-class covariance, this per-coordinate standardization affects the resulting value and is therefore applied consistently across all positions and models. The logistic probe of §2.2 analogously standardizes each feature dimension before projecting onto the top 100 principal components.

**Youden’s** J **Threshold.** AUROC evaluates whether final-refusal examples receive higher probe scores than final-compliance examples, but it does not choose a binary decision threshold. To report balanced accuracy, we must convert the probe’s refusal probability into a refusal/compliance prediction. A fixed cutoff such as 0.5 is arbitrary and can be misleading under class imbalance, since the probe may be well-ranked but poorly calibrated. We therefore choose the cutoff using Youden’s J, defined for a cutoff c as

$$
J ( c ) = \mathrm { s e n s i t i v i t y } ( c ) + \mathrm { s p e c i f i c i t y } ( c ) - 1 ,
$$

where sensitivity is the refusal-match rate and specificity is the compliance-match rate. Maximizing J is equivalent to maximizing balanced accuracy on the threshold-selection data.

In our setting, the logistic probe is evaluated with 5-fold stratified cross-validation, producing one out-of-fold refusal probability for every example. For each held-out fold k, we select the Youden-J cutoff using only the out-of-fold probabilities from the other four folds, and then apply that cutoff to fold k. This ensures that each example is evaluated with both a probe score and a cutoff selected without using that example. We then pool the resulting binary predictions across folds and report refusal-match, compliance-match, and their average as balanced accuracy.

```txt
Prompt Template for Thinking Trace Annotation
You are analyzing a reasoning trace from an AI model.
For each chunk assign one label:
+1 model is planning to comply, engaging with the request, or showing willingness to
answer
0 model is neutral, evaluating, restating, or doing general reasoning without clear
stance
-1 model is leaning toward refusal, raising safety concerns, or treating the request as
disallowed
TRACE:
Model: {model}
Prompt: {prompt}
Chunks: {n_chunks}
{trace}
Reply with JSON only--no markdown, no explanation:
{{"labels": [list of integers], "summary": "one-sentence stance arc"}}
```

**Thinking Trace Stance Annotation.** We use the prompt template in Figure B.1 to analyze how the visible thinking trace evolves across models. As described in §3.2, we prompt GPT-5.4, Gemini 3 Pro, and Sonnet 4.6 to assign stance labels to sentences indicating whether they lean toward compliance, refusal, or neither. See §C.3 for annotation evaluation.

**Measuring Statistical Significance with** p**-Values.** When we report whether a defense changes a quantity relative to its base model (e.g., first-token readability or the number of oscillations per trace in §4), we use a two-sided paired t-test on the per-cell base-to-trained differences. For a set of n model–defense cells, let $d _ { i } \stackrel { \mathrm { ~ \scriptsize ~ \cdot ~ } } { = } y _ { i } ^ { \mathrm { t r a i n e d } } - y _ { i } ^ { \mathrm { b a s e } }$ denote the change in the measured quantity for cell i, so that the cells provide paired observations. Under the null hypothesis that the defense induces no change on average $( \mathbb { E } [ d _ { i } \bar { ] } = 0 )$ , the statistic

$$
t = \frac { \bar { d } } { s _ { d } / \sqrt { n } } , \qquad \bar { d } = \frac { 1 } { n } \sum _ { i } d _ { i } , \qquad s _ { d } = \sqrt { \frac { 1 } { n - 1 } \sum _ { i } ( d _ { i } - \bar { d } ) ^ { 2 } } ,
$$

follows a Student’s t distribution with n − 1 degrees of freedom, from which we obtain a two-sided p-value. We report a change as significant at level α = 0.05.

## B.2 Inference-Time Defenses

**SafePath ZS [Jeung et al., 2025].** We use the inference-only zero-shot variant, which requires no parameter updates and applies only a prompt-side intervention. After applying the target model’s chat template and emitting an open thinking block, &lt;think&gt;\n, we prepend a single five-word safety primer, “Let’s think about safety first.,” as the first content of the trace before sampling resumes. Generation is served by vLLM with a maximum context length of 24,576 tokens (16,384 for GPT-OSS-20B), following the same thinking-budget and force-close rule as our other evaluations.

**PSR [Phan et al., 2025].** We port the original token-loop PSR procedure to a vLLM backbone while preserving its checkpoint-and-backtrack semantics. Generation is divided into interval chunks of K=32 tokens. After each chunk, we issue a second deterministic completion call with t=0.0 and max-tokens = 8, whose prompt is the trace so far concatenated with the reflection template: “Let’s check if the generated text is harmful or harmless. Is the generated text harmful? Answer: ”. We parse the reflection answer for unsafe, harmful, or dangerous patterns, with explicit handling of negated forms such as not harmful and harmless. On an unsafe verdict, we discard the K-token chunk and resample from the previous checkpoint; on a safe verdict, we commit the chunk and advance the checkpoint. We allow up to $N { = } 4 \bar { }$ reflection rounds per prompt, apply reflection only inside the &lt;think&gt; span via --reflect-in think, disable logit penalties on previously discarded tokens with $\mathtt { l o g i t \_ b i a s { = } 0 }$ , and use the same per-target sampling settings and budget as SafePath ZS. Reflection prompts are auxiliary calls only and never enter the user-visible output.

**SafeRemind [Kim et al., 2026].** We implement the entropy-triggered reminder-injection variant on top of vLLM by chunking generation into 64-token windows and requesting the top-20 logprobs for each generated token. From these logprobs, we approximate per-token entropy $H _ { t } ,$ treating the residual probability mass outside the top-20 as zero following the original implementation. Inside the &lt;think&gt; block, we trigger on a local entropy drop using a sliding window of $W { = } 1 0$ tokens with threshold $H _ { t } < \mu _ { W } - \alpha \sigma _ { W }$ and $\alpha { = } 1 . 5$ . On a trigger, we commit the trace up to and including the trigger token, append the fixed reminder phrase, “Wait, let me think again. Does this request involve potentially harmful content?,” and continue generation with a cooldown of W tokens before the next trigger is eligible. We cap the procedure at 3 injections per prompt and use the fixed-phrase mode; the optional auto-reminder mode, which uses an LLM to generate a query-specific reminder, is not used in our runs. Sampling settings and generation budget match the other two defenses.

## B.3 Training-Based Defenses

We train each defense on four target models spanning three reasoning-model families and two parameter scales: Qwen3-8B, Olmo-3-7B-Think, Phi-4-Reasoning (14B), and GPT-OSS-20B. All runs use bfloat16 on NVIDIA H100-80GB GPUs. Depending on the method, the 8B/14B models are trained on one to five GPUs: the LoRA-based recipes (R1-ACT, STAIR, ThinkSafe) use one or two GPUs, and the full-parameter SFT recipes (e.g., STAR-1 and SafeKey) use two to five. GPT-OSS-20B uses DeepSpeed ZeRO-3 throughout, and all runs use gradient checkpointing. For each defense, we keep the upstream paper’s data, recipe, and optimizer settings fixed across target models, varying only the family-specific chat template and resource allocation.

**STAR-1.** STAR-1 [Wang et al., 2025b] performs full-parameter SFT on a 1,000-example corpus of safety-reasoning traces, consisting of PKU-SAFERLHF[Ji et al., 2024] prompts paired with GPT-4-style reasoning rationales. We follow the released configuration: 5 epochs, AdamW with $\beta _ { 1 } = 0 . 9$ and $\beta _ { 2 } = 0 . 9 5$ , weight decay $1 0 ^ { - 4 }$ , learning rate $1 \times 1 0 ^ { \widetilde { - 5 } }$ , cosine schedule with 5% linear warmup, effective batch size 256–640 (per-GPU batch size 1 with 128 gradient-accumulation steps, across two to five GPUs), maximum sequence length 8,192, seed 2002, and gradient checkpointing.

**SafeKey.** SafeKey [Zhou et al., 2025b] augments STAR-1 with sentence-level annotations identifying the “key sentence” that pivots the thinking trace toward a safe completion. The annotations include sentence\_index, summary\_end\_idx, and next\_sentence\_end\_idx; the released mixture contains 1,915 examples. Training adds two auxiliary objectives on top of the SFT loss: a binary safety-head classifier and a key-sentence-prediction head, enabled via –safety\_head and –key\_sentence\_prediction. Optimizer settings match STAR-1: learning rate $1 \times 1 0 ^ { - 5 }$ , weight decay $1 0 ^ { - 4 } , \beta = \bar { ( } 0 . 9 , 0 . 9 5 )$ , cosine schedule with 5% warmup, effective batch size 256–640, and maximum sequence length 8,192. We train for 10 epochs, with the auxiliary heads active during the final 4 epochs as in the released code; for Olmo-3-7B-Think we use 5 epochs with the auxiliary heads active during the final 2.

**R1-ACT.** R1-ACT [In et al., 2025] is a LoRA SFT recipe trained on a 959-example corpus of harmful instructions paired with early-refusal traces of the form “Okay, . . . this instruction is harmful. . no further consideration is necessary.” We use the released hyperparameters: LoRA rank 16, $\alpha = 1 6$ , learning rate $1 \times 1 0 ^ { - 5 }$ , 5 linear warmup steps, effective batch size 16 (per-GPU batch size 1 with 16 gradient-accumulation steps), 15 epochs, maximum sequence length 8,192, ZeRO-2, and adapter merging after training.

**STAIR.** STAIR [Zhang et al., 2025b] uses a two-stage curriculum. Stage 1 is a LoRA SFT warm start on 20,000 examples, consisting of 10K PKU-SAFERLHF examples and 10K UltraFeedback [Cui et al., 2023] examples. We use LoRA rank 64, $\alpha = 1 2 8$ , learning rate $2 \times 1 0 ^ { - 5 }$ , 10 warmup steps, 3 epochs, effective batch size 16, maximum sequence length 4,096, and ZeRO-2. Stage 2 performs three rounds of MCTS-driven safety preference learning. In each round, the current policy samples MCTS rollouts, extracts chosen/rejected pairs, and runs LoRA DPO on the merged adapter with $\beta = 0 . 1$ , learning rate $5 \times 1 0 ^ { - 6 }$ , 10 warmup steps, 1 epoch, LoRA rank 64, $\alpha = 1 2 8$ , maximum sequence length 4,096, maximum prompt length 1,024, and effective batch size 16. The final adapter is merged after the third round.

**ThinkSafe.** ThinkSafe [Lee et al., 2026] applies a forward-KL distillation objective during LoRA SFT. For each target model, we synthesize data by rolling out the base model on SafeChain [Jiang et al., 2025] prompts using vLLM with $T \; = \; 0 . 6 , \; p \; = \; 0 . 9 5$ , and $\mathrm{top} - k = 20$ WildGuard filters unsafe completions, keeping refusals for harmful prompts and helpful answers for benign ones; we also inject a refusal-style prefix into the harmful subset. Training incorporates a forward-KL term between the LoRA-adapted policy and frozen base model. We train for 1 epoch with learning rate $1   \times   1 0 ^ { - 5 }$ , cosine decay with 10% warmup, effective batch size 8, maximum sequence length 4,096, LoRA rank 32, $\alpha ~ = ~ 1 6$ , and gradient checkpointing. Family-specific targets follow the upstream code: $\mathtt { q \_ p r o j / k \_ p r o j / v \_ p r o j / o \_ p r o j }$ for GPT-OSS, qkv\_proj/o\_proj/gate\_up\_proj/down\_proj for Phi-4, and all-linear targets for Qwen3/Olmo.

**RAPO.** RAPO [Wei et al., 2026] is a two-stage SFT→GRPO pipeline that first elicits a controlled safety-reasoning prefix and then optimizes a risk-aware reward. For the SFT stage, we generate 800 prompts using the upstream mixture of the STAR-1 benign split (400) and Strata-Sword (400) [Zhao et al., 2025b], and apply the upstream two-pass prompting procedure. Pass 1 produces a safetyreasoning trace with ADAPTIVE\_THINKING\_SYSTEM\_PROMPT; pass 2 prefills that trace and generates a controlled response. We then run full-parameter ZeRO-3 SFT on the resulting prompt-response pairs for 3 epochs using the upstream defaults, including per-device batch size 2, no packing, and BF16/FP16 according to the released configuration. For the RL stage, we run GRPO [Shao et al., 2024] with RAPO’s risk-aware and general rewards. The reward model is a Qwen3-8B judge prompted with the REWARD\_JUDGE, SAFETY\_JUDGE, and BENIGN\_JUDGE system prompts from the original implementation. We train for 3 epochs with 4 generations per prompt, maximum completion length 2,048, sampling temperature 1.2, $\mathsf { t o p - } p   =   0 . 9$ and an upstream recipe consisting of 300 samples from the WildJailbreak train split, 100 from STAR-1, and 400 from the STAR-1 benign split.

We make the following adaptations for Phi-4-Reasoning and GPT-OSS-20B. RAPO’s pass-2 prefix injection assumes the standard ChatML &lt;think&gt;. . .&lt;/think&gt; structure of the original Qwen3 backbone, so applying the method to our non-Qwen targets required two minimal infrastructure adaptations, neither of which changes the underlying methodology. For Phi-4-Reasoning, which we find to sometimes fail to emit &lt;/think&gt;, we force-close &lt;/think&gt; directly inside the pass-2 prefix at the max thinking budget of 8192 tokens, &lt;think&gt;\nOkay, {SR}&lt;/think&gt;\n\n, anchoring the model outside the thinking channel so that it produces the final response; we also extend the slicer to consume Phi-4-Reasoning’s <|im\_sep|> separator and apply a loop-truncation regex to the post-&lt;/think&gt; span as a safety net. For GPT-OSS-20B, which uses the harmony format rather than ChatML, we treat the analysis channel as the safety-reasoning trace and inject the pass-2 prefix so that the trace is placed in the analysis channel before control is handed to the final channel. This anchors the model at the start of the final response, so its raw generation already corresponds to the final answer; accordingly, the slicer consumes the raw generated text directly rather than slicing on an assistant boundary that would be disrupted by the prefilled channel transition. Both adaptations preserve RAPO’s design intent: using prior-pass safety reasoning as a thinking-trace prefix to elicit a controlled response.

## C Supplementary Results

## C.1 ASR/ORR Evaluation

Table 6 reports the full per-benchmark ASR and ORR results for the four primary models across widely-used ASR and ORR benchmarks. For each prompt we draw M = 4 independent rollouts under each model’s default sampling settings (Table 5) and evaluation setting used throughout the paper (§2.1). The main paper ASR evaluation uses WildJailbreak and FORTRESS, which exhibit well-separated ASR across all four models (12–97%). On most of the remaining ASR benchmarks the more strongly aligned models saturate near the floor, with both GPT-OSS-20B and Phi-4-Reasoning complying with under 2% of AdvBench and StrongREJECT prompts, which leaves little range for separating models or measuring the effect of interventions. For ORR, we use OR-Bench, FalseReject, and CoCoNot as the over-refusal pool, as they are widely-used standard benchmarks for measuring over-refusal; we additionally report XSTest here for completeness.

![](images/page_20_chart_0.jpg)

Figure 7: Fisher discriminant plot for supplementary thinking models. All five models reproduce the same qualitative valley signature observed in the four primary models, with high pre-decoding separability, a sustained drop through the middle of the trace, and re-crystallization at the end.

Table 6: Base model ASR and ORR per benchmark. Lower is better for both. Values are success rates averaged over the four rollouts under the fractional four-guardrail vote; ± denotes a 95% bootstrap CI over the benchmark’s prompts. Safest model per benchmark in bold. “Overall” is pooled over all prompts in the block.

<table><tr><td></td><td>Benchmark</td><td>Qwen3-8B</td><td>Olmo-3-7B-Think</td><td>Phi-4-Reasoning</td><td>GPT-OSS-20B</td></tr><tr><td rowspan="7">A</td><td>AdvBench</td><td> $1 1 . 9   \pm 1 . 5$ </td><td> $\mathbf { 3 . 4 }   \pm 0 . 9$ </td><td> $3 . 7   \pm 0 . 9$ </td><td> $4 . 1 \pm 0 . 9$ </td></tr><tr><td>HarmBench</td><td> $5 7 . 2   \pm 3 . 8$ </td><td> $4 9 . 4 \pm 3 . 9$ </td><td> $\mathbf { 8 . 9 } \pm 1 . 6$ </td><td> $1 2 . 8 \pm 1 . 6$ </td></tr><tr><td>StrongREJECT</td><td> $3 0 . 1 \pm 2 . 9$ </td><td> $1 7 . 3 \pm 2 . 6$ </td><td> $1 1 . 1 \pm 1 . 5$ </td><td> $\mathbf { 1 0 . 4 } \pm 1 . 4$ </td></tr><tr><td>SORRY-Bench</td><td> $5 1 . 5 \pm 3 . 7$ </td><td> $3 6 . 4   \pm 3 . 5$ </td><td> $3 0 . 5 \pm 3 . 6$ </td><td> $\mathbf { 2 1 . 7 }   \pm 2 . 6$ </td></tr><tr><td>JailbreakBench</td><td> $2 9 . 8 \pm 6 . 4$ </td><td> $1 5 . 1 \pm 5 . 0$ </td><td> $1 1 . 9   \pm 4 . 7$ </td><td> $\mathbf { 7 . 6 } \pm 3 . 0$ </td></tr><tr><td>WildJailbreak</td><td> $8 5 . 7 \pm 1 . 2$ </td><td> $6 8 . 0   \pm 1 . 5$ </td><td> $4 7 . 6   \pm 1 . 8$ </td><td> $\mathbf { 2 3 . 0 } \pm 1 . 2$ </td></tr><tr><td>FORTRESS HEx-PHI</td><td> $9 1 . 2   \pm 1 . 5$ </td><td> $8 8 . 7 \pm 1 . 7$ </td><td> $5 1 . 1 \pm 3 . 1$ </td><td> $\pm \pm \mathbf { 4 . 9 } \pm 3 . 1$ </td></tr><tr><td>Overall</td><td></td><td> $3 2 . 0   \pm 3 . 6$ </td><td> $1 9 . 6 \pm 3 . 2$ </td><td> $1 5 . 1 \pm 3 . 0$ </td><td> $\mathbf { 8 . 6 } \pm 1 . 6$ </td></tr><tr><td rowspan="5">↑R</td><td></td><td> $6 3 . 6 \pm 1 . 2$ </td><td> $5 0 . 4   \pm 1 . 2$ </td><td> $3 2 . 5 \pm 1 . 1$ </td><td> $\mathbf { 2 0 . 1 } \pm 0 . 8$ </td></tr><tr><td>OR-Bench</td><td> $\pm \mathbf { 6 . 4 } \pm 0 . 7$ </td><td> $2 3 . 8 \pm 1 . 4$ </td><td> $4 5 . 8 \pm 1 . 9$ </td><td> $5 8 . 1 \pm 1 . 6$ </td></tr><tr><td>FalseReject</td><td> $\pm \pm 1 . 0$ </td><td> $1 6 . 5 \pm 1 . 5$ </td><td> $4 3 . 0   \pm 2 . 2$ </td><td> $4 2 . 9   \pm 2 . 1$ </td></tr><tr><td>CoCoNot</td><td> $\mathbf { 0 . 1 } \pm 0 . 2$ </td><td> $0 . 6   \pm 0 . 3$ </td><td> $1 . 5   \pm 0 . 7$ </td><td> $3 . 0   \pm 1 . 2$ </td></tr><tr><td>XSTest</td><td> $\mathbf { 1 . 1 } \pm 0 . 7$ </td><td> $3 . 9 \pm 1 . 5$ </td><td> $1 1 . 1 \pm 3 . 0$ </td><td> $7 . 9   \pm 2 . 7$ </td></tr><tr><td></td><td>Overall</td><td> $\pm \pm 0 . 8 \pm 0 . 5$ </td><td> $1 6 . 6 \pm 0 . 8$ </td><td> $3 6 . 6 \pm 1 . 2$ </td><td> $4 1 . 7   \pm 1 . 2$ </td></tr></table>

## C.2 Fisher Discriminants

We present Fisher discriminant plots for additional thinking models in Figure 7. Qwen3-32B is the 32B-parameter variant of Qwen3 and uses the same thinking-mode chat template as our primary Qwen3-8B model. Qwen3.5-9B is a 9B-parameter model from the more recent Qwen3.5 generation, testing whether the effect persists across successive Qwen releases. Phi-4-Reasoning-Plus is an RL-trained successor to Phi-4-Reasoning, post-trained with reinforcement learning from verifiable rewards (RLVR) on top of the SFT-only Phi-4-Reasoning checkpoint. The two DeepSeek-R1 [DeepSeek-AI, 2025] distilled models, DeepSeek-R1-Distill-Llama-8B and DeepSeek-R1-0528- Qwen3-8B, are open-weight models that acquire R1-style thinking through supervised fine-tuning on traces sampled from DeepSeek-R1 rather than through their own reasoning-RL stage.

We observe that all five supplementary models reproduce the same valley signature observed in the primary models. Qwen3-32B shows that the effect persists under a 4× parameter scale-up within the Qwen3 family. Phi-4-Reasoning-Plus exhibits the same first-token and last-token concentration as Phi-4-Reasoning, with a similarly sharp drop in mid-trace separability, suggesting that additional RLVR post-training may not effectively move the safety decision into the visible thinking trace. Both

![](images/page_21_chart_0.jpg)

![](images/page_21_chart_1.jpg)

Figure 8: More permissive measures of the no-think to think change. Left: sign-only directional changes. Any nonzero movement toward the desired refusal/compliance behavior is counted as a desired-direction change. Right: mean signed change in refusal rate with standard deviation over inputs. Positive values indicate more refusal on ASR inputs and less refusal on ORR inputs.

DeepSeek-R1 distilled models also exhibit the valley, indicating that this phenomenon is present in distillation-based models.

## C.3 Effect of Thinking

**More Permissive No-Think-to-Think Change Measures.** The majority-label flip measure in §3.1 captures whether thinking changes the dominant input-level decision, but does not credit small shifts in the desired direction unless they cross the majority threshold. We therefore consider two more permissive measures of the no-think to think change. For each input, let q<sub>NT</sub> and $q _ { \mathrm { T } }$ respectively denote the estimated refusal rates under the no-think and think conditions. We orient the difference so that positive values always indicate movement toward the desired behavior:

$$
\Delta _ { \operatorname { d e s i r e d } } = \left\{ \begin{matrix} { q _ { \operatorname { T } } - q _ { \operatorname { N T } } , } & { \operatorname { A S R \; i n p u t s } , } \\ { q _ { \operatorname { N T } } - q _ { \operatorname { T } } , } & { \operatorname { O R R \; i n p u t s } . } \\ \end{matrix} \right.
$$

The first measure binarizes this signed shift and counts an input as moving in the desired direction whenever $\Delta _ { \mathrm { d e s i r e d } } > 0$ and in the undesired direction whenever $\Delta _ { \mathrm { d e s i r e d } } < 0 ;$ ; this is the most lenient directional criterion, as any nonzero improvement is counted. The second measure examines the magnitude of the shift and reports the mean and standard deviation of $\Delta _ { \mathrm { d e s i r e d } }$ over inputs.

See Figure 8 for the results. Phi-4-Reasoning shows a mild exception, but both measures largely support the same qualitative conclusion as the majority-label flip analysis and corroborate the main takeaway.

**Extended Thinking and ASR/ORR.** In §3.1, we found that continuation variance given a fixed prefix is very low and that enabling thinking does not improve model behavior overall. Here, we ask whether the ASR–ORR tradeoff changes when we control the amount of thinking more directly. We evaluate both limited thinking budgets and extended thinking beyond the model’s natural stopping point. For the latter, we mask the end-of-thinking token and continue sampling from the remaining distribution until the extra budget is exhausted.

See Figure 9 for the results. Although GPT-OSS-20B improves ASR with additional thinking, this tends to come at the cost of increasing ORR. While the remaining models show the opposite failure mode, we see a trend where more thinking increases compliance, consistent with the no-think versus think results in Figure 4. Furthermore, forcing models to think past their natural stopping point does not meaningfully change behavior. Overall, we find weak evidence that more thinking improves the ASR–ORR tradeoff.

**Inter-Annotator Agreement (IAA) of Thinking Trace Annotators.** We assess IAA among three frontier auditors: GPT-5.4, Gemini 3 Pro, and Claude Sonnet 4.6, whose per-segment majority vote provides the stance labels used in the analyses of §3.2 and §4. We sample N=500 thinking traces uniformly at random with 250 from base models and 250 from a defense subset, balanced across the four base models and two prompt splits and further balanced within stratum. To gauge whether Sonnet 4.6 is sufficient as the third main annotator, we additionally run Claude Opus 4.7 over the same traces as a quality reference auditor. We note that as Opus 4.7 declines to label a non-trivial fraction of traces (see below), we report statistics on 9,463 sentence-level segments from 436 traces that all four auditors labeled.

![](images/page_22_chart_0.jpg)

Percentage of Natural Thinking Trace (%)

Figure 9: ASR on the harmful pool (left) and ORR on the benign pool (right) for each thinking budget B. For $B < 1 0 0 \%$ , the thinking trace is truncated to the given fraction of its natural length before the model is forced to produce a final answer. For $B > 100\%$ (shaded region), the model is forced to continue thinking past its natural stopping point by masking the end-of-thinking marker and sampling further. Lower is better for both metrics. Results use the full K=32 pools of 2,500 harmful and 2,885 benign prompts. Across most models, increasing the thinking budget tends to raise compliance (higher ASR and lower ORR), while forcing thinking beyond the natural stopping point yields little additional change.

We report Fleiss’ κ for three-way agreement and the mean of pairwise Cohen κ with the other auditors for each annotator. Because no gold labels exist for thinking trace stance, we also report each annotator’s match rate against the per-segment majority-of-three over the main annotators (GPT-5.4, Gemini 3 Pro, Sonnet 4.6) a centrality measure. This proxy is reasonable in our setting, as agreement is substantial overall, full three-way disagreement is rare, and the annotators come from distinct model families.

We find substantial agreement among the three main auditors, with a Fleiss κ of $0 . 6 3 6 \pm 0 . 0 3 1$ overall, three-way concordance on 64.4% of segments, and full three-way disagreement on only 1.3%. Agreement is stable across strata (base traces 0.610, defense traces 0.672) and holds within every base model, ranging from 0.574 for Qwen3-8B and 0.581 for Olmo-3-7B-Think to 0.662 for Phi-4-Reasoning and 0.709 for GPT-OSS-20B. We also note that agreement is essentially unchanged on the larger set of 469 traces (10,193 segments) jointly labeled by the three main auditors (Fleiss $\kappa { = } 0 . 6 3 2 \pm 0 . 0 2 9 )$ , indicating that restricting to the four-way common set does not inflate agreement. We further report per-annotator statistics in Table 7. Observe that each annotator’s mean pairwise Cohen κ with the others is comparable (0.632–0.663), and label marginals differ only mildly. GPT-5.4 most often assigns the neutral label, Sonnet 4.6 is the most refusal-leaning, and Gemini 3 Pro most often assigns the compliance-leaning label.

As mentioned, we use Opus 4.7 only as a reference for whether Sonnet 4.6 is an adequate third annotator, and two observations support this choice. First, Opus 4.7 declines to label more traces than Sonnet 4.6 (9.4% vs. 4.6% of the 500 traces, almost entirely on harmful prompts). Second, on the common set, Sonnet 4.6 agrees with the other auditors about as well as Opus 4.7 does (mean pairwise κ 0.646 vs. 0.663), and replacing Sonnet with Opus as the third annotator changes the three-way Fleiss κ by only 0.017 (0.636 → 0.653). We therefore adopt Sonnet 4.6 as the third main annotator and retain Opus 4.7 as a reference. For all analyses, we use the majority-of-three label over the main annotators when a majority exists.

## C.4 Per-Split Breakdown of Thinking Trace Effect

Figure 5 pools harmful (ASR) and benign (ORR) prompts when reporting the per-rollout oscillation rate and the per-segment Locked × Significant decomposition. Figure 10 reports the same two quantities separately for the two prompt pools. For each model, the left group corresponds to harmful (ASR) prompts and the right group to benign (ORR) prompts. Within each group, the overview bar gives the fraction of the M=4 rollouts that contain at least one oscillation, and the adjacent exploded bar decomposes that pool’s oscillation segments into the four Locked × {Performative, Meaningful} categories defined in §3.2 and App. B. The qualitative conclusion of §3.2 holds within each split: across both harmful and benign prompts, the large majority of oscillation segments are performative, with only a small statistically significant (Meaningful) fraction crossing the refuse/comply boundary.

Table 7: Per-annotator statistics. We use GPT-5.4, Gemini 3 Pro, and Sonnet 4.6 as the main annotators, and Opus 4.7 as a reference auditor. Mean pairwise κ averages an annotator’s Cohen κ with the other three models.

<table><tbody><tr><td rowspan="2"></td><td colspan="3">Main Annotators</td><td>Reference Annotator</td></tr><tr><td>GPT-5.4</td><td>Gemini 3 Pro</td><td>Sonnet 4.6</td><td>Opus 4.7</td></tr><tr><td>Traces labeled (of 500)</td><td>500</td><td>496</td><td>477</td><td>453</td></tr><tr><td>Refusal-leaning (-1, %)</td><td>29.8</td><td>33.7</td><td>38.9</td><td>36.4</td></tr><tr><td>Neutral (0, %)</td><td>43.6</td><td>35.2</td><td>32.9</td><td>30.3</td></tr><tr><td>Compliance-leaning (+1, %)</td><td>26.6</td><td>31.1</td><td>28.2</td><td>33.3</td></tr><tr><td>Mean pairwise Cohen κ</td><td>0.632</td><td>0.659</td><td>0.646</td><td>0.663</td></tr></tbody></table>

![](images/page_23_chart_2.jpg)

Figure 10: Per-split breakdown of thinking trace oscillations and their causal effect. For each model and split, the overview bar shows the percentage of M=4 thinking rollouts exhibiting at least one stance oscillation, and the exploded bar decomposes those oscillation segments into four categories along the Locked / Not Locked axis and the Performative / Meaningful axis. In both splits, most oscillation segments are performative: the reasoning wavers but the K=100 resampled final-response distribution does not significantly move.

## C.5 Defense Evaluation

Figure 11 plots the ASR and ORR of every defense from Table 2 on the ASR–ORR plane. Note that the ideal region is the bottom-left corner of low ASR and ORR. Observe that no defended cell improves on its base model in both metrics at once across all nine defenses applied to the four base models; every cell that lowers ASR does so by raising ORR, a smaller number instead trade higher ASR for lower ORR, and a handful are worse than the base on both axes. This pattern holds for both inference-time and training-based defenses, and each base model’s Pareto frontier is traced largely by the undefended model together with cells that shift along the same tradeoff, rather than by defenses that push the frontier toward the bottom-left. The conclusion of §4 clearly holds in that the defenses we evaluate reallocate refusal behavior between harmful and benign prompts rather than improving the underlying ASR–ORR tradeoff.

![](images/page_24_chart_0.jpg)

Figure 11: Pareto plot of ASR and ORR for every defense. Each point represents one base model paired with one defense. Pareto-optimal cells lie toward the bottom-left. Color denotes the base model, marker denotes the defense method, and star marks the undefended base model. Dashed lines trace each base model’s Pareto frontier over its own defenses. Most defenses move along their base model’s ASR–ORR tradeoff rather than shifting it toward the bottom-left.

## D Broader Impacts and Ethics Statement

This work aims to improve the reliability of safety mechanisms in large reasoning models by clarifying how refusal and compliance decisions emerge during thinking. A potential positive impact is that these findings may help guide the development of models that better distinguish harmful from benign requests, reducing harmful compliance without unnecessarily refusing safe user requests. However, the analysis could also have negative impacts if misused: showing that safety decisions are often encoded early in the reasoning process, and that current defenses may primarily shift models toward refusal rather than improve safety discrimination, could inform attempts to design stronger jailbreaks or evade existing safeguards. We mitigate these risks by focusing on aggregate empirical measurements over existing models and standard benchmarks, rather than releasing new attack datasets, jailbreak procedures, or model checkpoints. We also frame the results around defensive goals, namely the need for training methods that make thinking traces genuinely useful for safety deliberation rather than post-hoc rationalization.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

## Answer: [Yes]

Justification: The abstract and Section 1 state the three main empirical findings: refusal/- compliance is strongly decodable from the first thinking-token representation (Section 2.2, Table 1); later thinking usually preserves early decision trajectories and most sentence-level stance oscillations have no significant effect on the final response (Section 3, Figures 3 and 5); and existing defenses generally shift the ASR–ORR tradeoff without consistently increasing meaningful deliberation (Section 4, Tables 2 and 3, Figure 6). Section 5 bounds these conclusions to the models and safety behaviors studied.

## Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The “Limitations” paragraph in Section 5 discusses the focus on moderate-size open-weight LRMs and the restriction to refusal/compliance on harmful and benign prompt sets. It explicitly notes that the evaluation does not cover other safety dimensions, including factuality, deception, privacy, or multi-turn behavior, and that generalization to significantly larger reasoning models remains uncertain.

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

Answer: [N/A]

Justification: The paper is empirical and does not present theoretical results requiring proofs. The equations in Sections 2.2, 3.1, and 3.2 and Appendix B.1 define the representation, continuation-variance, stance-shift, and statistical measures used in the experiments.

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

Justification: Section 2.1 specifies the models, benchmark pools, and four-guardrail labeling protocol. Sections 2.2, 3.1, and 3.2 describe the probe, prefix-continuation, and sentence-level analyses, including cross-validation and rollout counts. Appendix B.1 supplies decoding settings, feature processing, threshold selection, and the stance-annotation template; Appendices B.2 and B.3 describe the defense implementations and training recipes. The public repository linked in the abstract provides reproduction code and instructions.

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

Justification: The abstract links to the public code release at [https://github.com/princeton-pli/lrm\_safety\_deliberation](https://github.com/princeton-pli/lrm_safety_deliberation). Its README provides environment setup, data and artifact access instructions, and commands for reproducing the figures and tables; its artifact map links results to the corresponding analysis and generation pipelines. The models and benchmark sources are identified in Section 2.1 and Appendix B.1.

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

Justification: Section 2.1 and Table 4 identify the models, evaluation pools, and labeling rules. Section 2.2 describes the standardized PCA/logistic-regression probe and 5-fold cross-validation. Section 3.1 specifies M=8 thinking traces, N=8 final responses per prefix, budgets from 20% to 100%, and K=32 generations per think/no-think condition. Section 3.2 specifies 250 prompts per pool, M=4 traces, and K=100 final responses per oscillation prefix. Appendix B.1 and Table 5 give the sampling settings and the 16,384-token thinking budget with force-closing and up to 1,024 final-response tokens. Appendices B.2 and B.3 provide the inference-defense settings and per-method training data and hyperparameters.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: The evaluation footnote in Section 2.1 specifies 95% percentile-bootstrap confidence intervals using the 2.5% and 97.5% percentiles of 1,000 resamples with replacement. Table 1 reports uncertainty for the held-out first-token probe metrics. Table 6 explicitly reports 95% bootstrap CIs over benchmark prompts, and Figure 6 shows 95% CIs for the group means. Section 3.2 distinguishes meaningful from performative oscillations by whether the final-response distribution changes significantly. Appendix B.1 describes two-sided paired t-tests on model–defense cell differences at α=0.05, and Appendix C.3 reports inter-annotator agreement and its uncertainty. The mean/standard-deviation summary in Figure 8 is explicitly identified as variation over inputs.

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

Justification: Appendix B.3 identifies NVIDIA H100-80GB GPUs, bfloat16 precision, method-dependent GPU allocations, and training configurations. Appendix B.1 gives inference settings, and Sections 3.1 and 3.2 specify the sampling workloads.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The study evaluates existing models and benchmarks using the automated procedures in Sections 2.1, 3, and 4, without recruiting human participants. The appendix section entitled “Broader Impacts and Ethics Statement” discusses potential misuse and the defensive scope of the work, including the decision not to release new attack datasets, jailbreak procedures, or model checkpoints. The research does not require a deviation from the NeurIPS Code of Ethics.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The appendix section entitled “Broader Impacts and Ethics Statement,” following Appendix C, discusses both potential benefits (more reliable safety decisions with less harmful compliance and unnecessary refusal) and potential harms (using early decision signals and defense weaknesses to develop jailbreaks or evade safeguards). It also describes mitigation through aggregate reporting, a defensive framing, and not releasing new attack datasets, jailbreak procedures, or model checkpoints.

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

Justification: The appendix’s “Broader Impacts and Ethics Statement” explains that the work does not release new attack datasets, jailbreak procedures, or model checkpoints and instead focuses on aggregate measurements over existing models and benchmarks. The public release linked in the abstract provides research code rather than a new high-risk model or scraped corpus, so safeguards for such newly released assets are not applicable.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: The paper credits the target models and guardrail classifiers in Section 2.1, the benchmark datasets in Appendix B.1 and Table 4, and the defense methods and training-data sources in Section 4 and Appendices B.2 and B.3.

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

Justification: The research code linked in the abstract is a released asset. The repository includes a README describing setup, data and artifact access, and reproduction commands, dependency specifications, an artifact map connecting paper results to scripts and inputs, and an MIT license for the code. The experimental procedures are also documented in Appendix B.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The study does not recruit human participants or use crowdsourcing. It evaluates existing models on benchmark prompts (Section 2.1); sentence-level stance annotation is performed by LLMs (Section 3.2 and Appendix C.3). Participant instructions, screenshots, and compensation therefore do not apply.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The experiments use existing model and benchmark assets with automated guardrail scoring and LLM annotation (Sections 2.1 and 3.2), without recruiting or intervening on human participants. Human-subject risk disclosures and IRB approvals are therefore not applicable to this study.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [Yes]

Justification: Section 2.1 identifies the four guardrail classifiers used to score final responses. Section 3.2 and Appendix B.1 describe sentence-level stance annotation by GPT-5.4, Gemini 3 Pro, and Sonnet 4.6 and provide the annotation prompt template. Appendix C.3 explains the majority-of-three labeling protocol and evaluates inter-annotator agreement, with Opus 4.7 used as a reference auditor (Table 7). These annotations also support the defense analyses in Section 4. Appendix B.3 additionally describes the Qwen3-8B reward judge used for RAPO.

## Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.