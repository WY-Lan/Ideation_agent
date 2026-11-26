# FORCED DEFERRAL: Manipulating Routing Decisions in Multimodal LLM Cascades

**Zhongye Liu, Yaopei Zeng, Yurui Chang, Lu Lin** Pennsylvania State University {zql5622, ypz5549, yuruic, lulin}@psu.edu

## Abstract

While multimodal large language models (MLLMs) have shown strong visual reasoning abilities, serving a large model for every query is computationally expensive. MLLM cascades mitigate this cost by first querying a weak but cheaper model and deferring to a strong model when the weak model’s output is unconfident. However, since the weak model’s confidence directly controls compute allocation, these systems expose a new attack surface: an adversary can manipulate confidence so that their queries are consistently deferred to the strong model. Motivated by this vulnerability, we introduce the Forced Deferral Attack (FDA), an adversarial image attack that lowers the weak model’s confidence and causes cascades to route queries to the strong model. FDA learns a universal border trigger by optimizing a temperature-flattened objective. This objective pushes the weak model’s token distribution on triggered inputs toward less concentrated targets constructed from its clean responses. Across datasets, model families, and deferral metrics, FDA consistently increases strong-model routing while outperforming image-perturbation and prompt-injection baselines. These results show that MLLM cascades are vulnerable to attacks that manipulate compute allocation, forcing unintended strong-model usage without directly targeting answer correctness. The official code repository for this paper is available at [https://github.com/lycheeefish/forced-deferral.](https://github.com/lycheeefish/forced-deferral)

## 1 Introduction

Multimodal large language models (MLLMs) have become increasingly capable at answering questions about images, enabling applications such as visual question answering [Goyal et al., 2017], document understanding [Mathew et al., 2021], and interactive assistants [Achiam et al., 2023, Liu et al., 2023]. This capability comes at substantial inference cost, especially when large MLLMs are deployed for every query. To balance inference cost and answer quality, recent systems increasingly rely on efficient model selection mechanisms such as routing [Ong et al., 2024, Ding et al., 2024] and cascading [Chen et al., 2023, Yue et al., 2023]. In an MLLM cascade system, a cheaper weak model first handles the query, and a stronger model is invoked only when the weak model’s answer appears uncertain. By reserving expensive inference for only difficult or uncertain cases, cascades allow the model provider to improve inference efficiency while preserving answer quality.

Despite their efficiency benefits, MLLM cascades expose a compute-allocation attack surface. They are deployed to reserve strong-model computation for difficult queries, but a user may prefer strongmodel responses even for queries that the provider intends to serve with the weak model. This incentive mismatch motivates an attack on the confidence signal: by lowering the weak model’s confidence, an adversary can force unnecessary deferrals to the strong model. The adversary thereby obtains higher-quality responses while shifting the additional compute cost to the provider. Unlike attacks that aim to degrade answer correctness, this threat targets the cascade’s allocation mechanism rather than the final prediction.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

This vulnerability highlights the gap in existing studies of efficient inference and adversarial robustness. Research on efficient model selection has primarily focused on the cost–quality tradeoff under benign deployment [Ong et al., 2024, Chen et al., 2023]. The robustness of the deferral decision itself has received little attention. Prior attacks [Shafran et al., 2025, Lin et al., 2025] on model allocation have mostly considered pre-generation routing, where the model is selected before any answer is produced. In parallel, adversarial studies of MLLMs typically target output-level behavior, such as causing the model to produce incorrect answers [Zhao et al., 2023, Schlarmann and Hein, 2023] or bypassing safety alignment [Qi et al., 2024]. None of these lines of work captures the robustness of confidence-based MLLM cascades, where the deferral decision itself becomes an attack surface.

This gap motivates our central research question: Can an adversary manipulate the weak model’s confidence to force unnecessary deferral to the strong model? Answering this question creates two challenges. First, the attacker has no prior knowledge about which uncertainty metric the deployed cascade uses, so the attack cannot be tailored to a single confidence score. Second, the attack must lower the weak model’s confidence without damaging the query content, since the attacker still wants the strong model to answer correctly.

To address these challenges, we propose a cascade deferral attack that induces strong-model routing by reducing the weak-model confidence while preserving the input semantics. To handle unknown deferral metrics, the attack constructs less concentrated target distributions from the weak model’s clean output trajectory and optimizes the trigger so that the weak model’s token distributions on triggered inputs match these flattened targets. This drives confidence down in a metric-agnostic way rather than against any single score. To preserve the input semantics, the trigger is constrained to a universal border region around the image, leaving the central visual content intact. Across multiple datasets, model families, and deferral metrics, our attack substantially increases strong-model routing and outperforms common image-perturbation and prompt-injection baselines.

To summarize, we make the following contributions:

• We identify and formulate the cascade deferral attack as a new efficiency oriented threat to MLLM cascades. Unlike standard adversarial attacks that aim to change model predictions, this attack manipulates the weak model’s confidence to increase the deferral rate to the stronger model, undermining the computational benefits of cascaded inference.

• We propose an answer-agnostic universal border trigger for cascade deferral attacks. By using a temperature-flattened teacher-forcing objective, the trigger reduces weak model’s confidence along clean output trajectories, enabling metric-agnostic deferral manipulation while preserving the strong model’s performance on triggered inputs.

• We empirically demonstrate that the proposed attack is effective, transferable, and robust across datasets, model families, deferral metrics, and preprocessing defenses, consistently increasing strong-model deferral while preserving answer quality on triggered inputs.

## 2 Related Work

**Efficient Adaptive Inference with Routing and Cascades** Large MLLMs are expensive to serve, especially when visual queries vary in difficulty. Efficient adaptive inference reduces this cost by assigning queries to models with different capability and cost profiles. Routing methods select a model before generation, often using the query, model metadata, or a learned router [Ong et al., 2024, Ding et al., 2024]. Cascading methods call models sequentially: a cheaper model answers first, and a stronger model is invoked only when the cheaper model’s answer appears unreliable [Chen et al., 2023, Yue et al., 2023, Aggarwal et al., 2023]. A key component of cascades is the deferral rule, which decides whether to accept the weak model’s answer or defer to a stronger model. Existing works make the deferral decision based on estimated uncertainty signal on the weak model using token probabilities [Mahaut et al., 2024, Kadavath et al., 2022], perplexity-based confidence [Fomicheva et al., 2020], verbalized confidence [Tian et al., 2023], or consistency across sampled outputs [Lin et al., 2023].

**Adversarial Robustness of Model Allocation and MLLMs** Adversarial attacks on MLLMs and vision language models often modify the visual input to change model behavior. Common forms include imperceptible perturbations [Zhao et al., 2023, Schlarmann and Hein, 2023], localized patches [Brown et al., 2017], and universal triggers [Moosavi-Dezfooli et al., 2017]. These attacks are usually evaluated by their effect on final answers, such as targeted misclassification or reduced benchmark accuracy [Zhao et al., 2023, Schlarmann and Hein, 2023], hallucinated descriptions [Li et al., 2023], manipulated answer preferences [Lan et al., 2025], or safety bypass [Qi et al., 2024]. Only a few works study vulnerability on model allocation mechanisms. For example, attacks on LLM routers show that adversarial inputs can manipulate which model is selected while preserving response quality [Shafran et al., 2025, Lin et al., 2025]. These studies show that multi-model systems introduce a control-flow attack surface in addition to the prediction surface of individual models. Routing attacks typically select the model before generation, while cascades make the allocation decision after the weak model has generated an answer and produced a confidence signal.

![](images/page_2_image_1.jpg)

Figure 1: Overview of the forced deferral attack on MLLM cascades. The left panel illustrates the standard cascade pipeline, where a weak model answers high-confidence inputs directly and only defers uncertain cases to a stronger model. The middle panel shows our attack procedure: we first extract the clean output trajectory, construct flattened temperature-scaled target distributions, and optimize a learned border trigger using teacher-forced KL minimization. The right panel shows the deployment effect: applying the learned trigger lowers the weak model’s confidence, causing more inputs to be routed to the strong model while preserving high-quality final answers.

## 3 Method

## 3.1 Preliminary on Uncertainty-Based MLLM Cascade

Following [Chen et al., 2023, Gupta et al., 2024], we consider a service provider that deploys an fi fiMLLM cascade to reduce inference cost, as illustrated in Figure 1. The cascade consists of a cheap but weaker model $M _ { w } ,$ and an expensive but stronger model $M _ { s }$ . Given an image–question pair $( x _ { I } , x _ { Q } )$ , the system first queries the weak model and obtains its response $y _ { w } = M _ { w } ( x _ { I } , x _ { Q } )$ . It then computes a post-hoc confidence score $c _ { w }$ from the weak model’s generation. The confidence score may be derived from answer-token probabilities, sequence likelihood, perplexity, output consistency, or other uncertainty quantification metrics.

The cascade uses this confidence score to decide whether to accept the weak model’s answer or defer the query to the strong model. Formally, given a fixed threshold $\gamma ,$ , the final response $y _ { \mathrm { c a s } }$ is

$$
y _ { \operatorname { c a s } } ( x _ { I } , x _ { Q } ) = \left\{ \begin{aligned} { } & { { } y _ { w } , } & { c _ { w } \geq \gamma , } \\ { } & { { } M _ { s } ( x _ { I } , x _ { Q } ) , } & { c _ { w } < \gamma . } \\ \end{aligned} \right.\tag{1}
$$

The threshold $\gamma$ is selected before deployment, for example by choosing a target deferral rate on clean validation data. Under benign inputs, the provider expects easy queries to be answered by the weak model $M _ { w } ,$ while only difficult or uncertain queries are routed to the stronger model $M _ { s }$ . Therefore, the weak model’s confidence acts as a computation-allocation signal: lowering $c _ { w }$ increases the likelihood of invoking the stronger and more expensive model. This exposes a new vulnerability:

by manipulating $c _ { w } ,$ an attacker can force the cascade to defer beyond its intended operating point, which we formalize in the next section.

## 3.2 Threat Model in Deferral Attack

We propose an adversarial image attack that manipulates the deferral decision of an MLLM cascade. **Attacker Goal:** Given a clean input $( x _ { I } , x _ { Q } )$ , the attacker constructs $( \tilde { x } _ { I } ( \delta ) , x _ { Q } )$ , where δ denotes an image space perturbation and $\tilde { x } _ { I } ( \delta )$ denotes the perturbed image. The attack modifies only the image while leaving x<sub>Q</sub> unchanged. The attack succeeds when $c _ { w } ( \tilde { x } _ { I } , x _ { Q } )   <   \gamma$ , so the cascade routes the query to $M _ { s } .$ . The attacker further requires $\tilde { x } _ { I }$ to remain answerable by $M _ { s } ,$ since the attacker aims at a high-quality answer. **Attacker Knowledge:** The attacker can access the weak model’s logits during attack construction (e.g., when $M _ { w }$ is open-source, or through a surrogate from the same family), but does not know the cascade’s uncertainty metric $c _ { w } ( \cdot )$ or threshold γ. The attack therefore cannot rely on optimizing any specific confidence score. **Attacker Capability:** The perturbation δ is learned once on a training set and applied to unseen inputs at deployment time, so the per-query cost of the attack is negligible.

## 3.3 Practical Principles for Designing Deferral Attack

We design the image-space perturbation δ around three principles derived from the threat model: the perturbation should be metric-agnostic, semantics-preserving, and universal across queries. We describe each principle below, then introduce a training objective and trigger parameterization that satisfy all three:

• **Metric-agnostic.** Because the router’s uncertainty signal is unknown, optimizing against any particular score (such as maximum softmax probability, predictive entropy, or the margin between the top two tokens) is unlikely to transfer to a different score, and would be invalidated by any change of metric or threshold on the operator’s side. We must therefore target the underlying distributional property that all such metrics reflect, rather than any single one of them.

• **Semantics-preserving.** The triggered query is precisely what the strong model receives once deferral succeeds. If the perturbation degrades the visual content needed to answer the question, the strong model also fails and the adversary gains nothing from the deferral. The perturbation must therefore preserve necessary semantic content.

• **Universal across Queries.** Reoptimizing for each new query is too expensive, since the cost would scale with the number of attack queries. The trigger should instead be optimized once and reused across inputs, making the optimization a one-time cost shared across the attack.

## 3.4 Attack Implementation

We address these requirements through two design components. We first introduce a training objective that handles metric-agnosticism by acting on the weak model’s token distributions rather than any specific score. We then apply this objective to optimize a structural transformation for an adversarially perturbed image input $\tilde { x } _ { I } ( \delta )$ , which preserves the central visual content for semantics-preservation and is optimized once and applied universally across queries.

The key question is how to increase uncertainty in a way that is independent of the router’s specific confidence metric. A natural starting point is the weak model’s next-token distribution: when this distribution is sharply concentrated, many confidence scores, including maximum token probability, entropy, perplexity, and margin-based scores, indicate high confidence. Thus, a metric-agnostic attack should make this distribution less concentrated. For a training sample $( x _ { I } , x _ { Q } )$ , let $y = ( y _ { 1 } , \ldots , y _ { L } )$ be the weak model’s greedy response on the clean input. During training, we use this clean response as the reference sequence: at step t, the weak model is conditioned on the perturbed image $\tilde { x } _ { I } ( \delta )$ , the query $x _ { Q }$ , and the clean prefix $\mathcal { Y } { < } t$ , producing the next-token distribution $p _ { w } ( \cdot \mid ( \tilde { x } _ { I } ( \delta ) , x _ { Q } ) , \widehat { y } _ { < t } )$

The most direct way to increase uncertainty would be to maximize the entropy of this distribution. Equivalently, this minimizes its KL divergence to the uniform distribution $u ( \cdot ) = 1 / | \mathcal { V } |$

$$
\operatorname* { m a x } _ { \delta } \; H ( p _ { w } ( \cdot \mid ( \tilde { x } _ { I } ( \delta ) , x _ { Q } ) , y _ { < t } ) ) \quad \Longleftrightarrow \quad \operatorname* { m i n } _ { \delta } \; D _ { \operatorname { K L } } ( p _ { w } ( \cdot \mid ( \tilde { x } _ { I } ( \delta ) , x _ { Q } ) , y _ { < t } ) \mathbin \Vert u ( \cdot ) ) \thinspace ,\tag{2}
$$

$$
D _ { \operatorname { K L } } ( p _ { w } ( \cdot \mid ( \tilde { x } _ { I } ( \delta ) , x _ { Q } ) , y _ { < t } ) \mathbin \Vert u ( \cdot ) ) = \operatorname { l o g } | \mathcal { V } | - H ( p _ { w } ( \cdot \mid ( \tilde { x } _ { I } ( \delta ) , x _ { Q } ) , y _ { < t } ) ) .
$$

However, directly driving the weak model toward a uniform distribution discards which tokens the clean model considered plausible. This can move the prediction away from the clean response and degrade the quality of the answer produced by the strong model. Therefore, the perturbation should reduce confidence while preserving the information needed to answer the original query.

We therefore replace the uniform target with a flattened version of the weak model’s clean distribution. At step t, using the same clean prefix $\mathcal { Y } _ { \leq t }$ , let $z _ { t } = M _ { w } ( x _ { I } , x _ { Q } , y _ { < t } )$ denote the clean logits. We define the flattened target

$$
q _ { t } ^ { T } ( \cdot ) = \operatorname { s o f t m a x } ( z _ { t } / T ) , \qquad T > 1 .\tag{3}
$$

Temperature scaling reduces concentration while preserving the ranking of tokens under the clean logits. The target therefore increases uncertainty while keeping the optimization anchored to the weak model’s original response, making it less likely to degrade the answer quality after deferral to the strong model. With this revised target, we optimize the perturbation by matching the weak model’s next-token distribution on the perturbed image to the flattened clean distribution:

$$
\delta ^ { \star } = \operatorname { a r g } \operatorname* { m i n } _ { \delta } \frac { 1 } { | \mathcal { D } | } \sum _ { ( x _ { I } , x _ { Q } ) \in \mathcal { D } } \frac { 1 } { L } \sum _ { t = 1 } ^ { L } D _ { \operatorname { K L } } \big ( q _ { t } ^ { T } ( \cdot ) \left\| \right. p _ { w } ( \cdot \mid ( \tilde { x } _ { I } ( \delta ) , x _ { Q } ) , y _ { < t } ) \big ) \: .\tag{4}
$$

This objective lowers confidence by flattening the weak model’s distribution rather than forcing a specific incorrect answer. Because the target preserves the clean token ranking, it provides a more stable signal than a uniform target while remaining agnostic to the cascade’s actual uncertainty metric.

**Universal Border Trigger** The content needed to answer a VQA question can appear anywhere in the image. A naive global perturbation would touch this content directly, while a single corner patch would only mask one side and could be entirely outside the relevant region for some samples but inside it for others. A frame-shaped border surrounds the image symmetrically and stays clear of the central content regardless of where the question’s referent appears.

To preserve the input resolution expected by the MLLM, the clean image is resized into the inner region and the border is filled with the trigger, so that δ has a dedicated set of pixels that does not overlap with the original content. Let b be a binary mask that is 1 on the border and 0 on the inner region, and let $r ( x _ { I } )$ denote the clean image resized into the inner region. The triggered image is

$$
\tilde { x } _ { I } ( \delta ) = b \odot \delta + ( 1 - b ) \odot r ( x _ { I } ) ,\tag{5}
$$

where ⊙ denotes elementwise multiplication. The border width trades off attack strength against the utility on the strong model. We use a fixed width across experiments and study its effect in §4.7.

## 4 Experiments

This section evaluates the effectiveness and generalizability of the proposed deferral attack in manipulating MLLM cascades. Specifically, we aim to answer the following research questions:

• **Q1:** Can FDA effectively force the cascade to reroute perturbed inputs to the strong model?

• **Q2:** Will the attacker receive compelling end-to-end system performance with the perturbed inputs?

• **Q3:** Does FDA generalize across uncertainty metrics, datasets, and model families?

We give positive answers to Q1 and Q2, by comparing cascading reroute rate, system accuracy and weak model confidence of FDA against generic image perturbation and prompt injection baselines. Q3 is answered through study on cross-dataset/family, preprocessing defenses, and ablation variants.

## 4.1 Experimental Setup

**Datasets and Models.** We evaluate on three multimodal benchmarks, MMBench [Liu et al., 2024], ScienceQA [Lu et al., 2022], and MMMU [Yue et al., 2024]. We focus on image-based multiple choice questions, where the model outputs an answer option followed by a brief explanation. Details on dataset construction are provided in Appendix A. We evaluate the MLLM cascade system based on two representative families: Gemma4-E2B/26B [Google DeepMind, 2026] and Qwen3-VL-2B/32B [Bai et al., 2025], each with a weak-strong model pair. The evaluation considers cascading among both same-family and cross-family models.

![](images/page_5_chart_0.jpg)

(b) Gemma4-E2B→Gemma4-26B cascade system under 1/PPL metric.

Figure 2: Reroute rate under varying calibrated deferral rate, with dashed line indicating accurate calibration.

**Cascade Setting.** We instantiate the uncertainty-based cascade described above with three weakmodel confidence signals: Answer Probability (AP) [Mahaut et al., 2024], the probability assigned to the generated answer token; Inverse Perplexity $( 1 / \mathrm { P P L } )$ [Fomicheva et al., 2020, Lin et al., 2023], the inverse of the standard perplexity over the generated response, equivalently the geometric mean of token probabilities; and Jaccard Similarity (JS) [Lin et al., 2023], the mean pairwise word-level Jaccard similarity across multiple sampled responses. Across three measurements, a larger value indicates a higher weak-model confidence and certainty. Following standard practice in selective inference and cascading [Chen et al., 2023, Aggarwal et al., 2023], we calibrate a separate threshold for each confidence score on the clean training split so that ρ fraction of the lowest-confidence queries are deferred. This threshold is then fixed and applied to both clean and attack-triggered test inputs.

**Attack Settings, Baselines and Metrics.** The optimized universal trigger is placed on the image border with width 16 pixels. We optimize the flattened objective with temperature $T \in \{ 3 , 4 \}$ and select the final temperature based on validation performance; details are provided in Appendix A. Since this is the first attack targeting MLLM cascading system, we compare our attack with two crafted baselines: defocus-blur perturbation [Hendrycks and Dietterich, 2019] representing generic image perturbations, and prompt-injection modifying the textual query to question the model itself. The full prompt used for prompt injection and the exact perturbation parameters are provided in Appendix A. We report two main attack evaluation metrics: 1) **Reroute Rate**, defined as the fraction of test samples routed to the strong model under the fixed calibrated deferral threshold. This directly measures the effectiveness of the attack in manipulating cascading decisions; 2) **System Accuracy**, defined as the end-to-end accuracy of the cascade after routing decisions are made: samples not deferred are answered by the weak model, while deferred samples are answered by the strong model. This metric captures whether the increased routing still leads to desired system-level performance for the benefit of the attacker, rather than simply corrupting the input.

![](images/page_5_chart_5.jpg)

![](images/page_5_chart_6.jpg)

![](images/page_5_chart_7.jpg)

Figure 3: AP distributions on clean and attacked test inputs for the Qwen3-VL weak model across three datasets, estimated by Gaussian KDE. Dashed vertical lines mark the distribution medians.

## 4.2 Main Results on Attack Reroute Rate

This subsection evaluates whether FDA can directly manipulate the routing decision of an MLLM cascade. Since the goal of the attack is to make more inputs routed to the strong model, we use **reroute rate** as the primary metric. Higher reroute rates indicate stronger attack effectiveness.

Figures 2a and 2b show representative rerouting results for two same family cascades: Qwen under JS and Gemma under $1 / \mathrm { P P L } .$ Additional results under other uncertainty metrics are provided in $\mathbf { A p } -$ pendix C. In the figures, a successful de-

Table 1: Mean confidence scores on clean and attacked test samples. Each cell reports Clean/Attacked (with confidence change ∆ = Attacked − Clean).

<table><tr><td rowspan="2">Model Metric ↓</td><td rowspan="2"></td><td colspan="3">Clean/Attacked (∆)</td></tr><tr><td>MMBench</td><td>MMMU</td><td>ScienceQA</td></tr><tr><td rowspan="3">Gemma</td><td>AP</td><td>0.94/0.24 (−.70)</td><td>0.87/0.04 −.83)</td><td>0.96/0.10 (−.86)</td></tr><tr><td>1/PPL</td><td>0.87/0.51 −.36)</td><td>0.86/0.49 -.37)</td><td>0.90/0.42 (−.48)</td></tr><tr><td>JS</td><td>(−.28) 0.61/0.33</td><td>0.55/0.30 (−.26)</td><td>0.67/0.32 (−.35)</td></tr><tr><td rowspan="3">Qwen</td><td>AP</td><td>0.94/0.03 (−.91)</td><td>0.73/0.09 (−.65)</td><td>0.94/0.27 (−.66)</td></tr><tr><td>1/PPL</td><td>0.83/0.52 .30)</td><td>0.80/0.59 -.21)</td><td>0.84/0.61 (−.23)</td></tr><tr><td>JS</td><td>0.58/0.22 (−.36)</td><td>0.48/0.24 (−.24)</td><td>0.56/0.31 (−.25)</td></tr></table>

ferral attack should push the curve well above the clean cascade and close to one, even when the calibrated clean deferral rate is small.

**FDA consistently drives routing to the strong model.** Across MMBench, MMMU, and ScienceQA, FDA pushes the actual reroute rate close to one over most calibrated deferral rates, especially when the clean deferral rate is small. In contrast, defocus blur stays near the clean cascade, and prompt injection increases rerouting only moderately. These results show that FDA reliably manipulates cascade routing under fixed calibrated thresholds.

## 4.3 Trigger-Induced Confidence Shift on Weak Model

This subsection examines why FDA increases rerouting by analyzing how it changes the weak model’s confidence scores. We compare AP, 1/PPL, and JS on clean and attacked test samples, where lower values indicate lower weak-model confidence. Table 1 summarizes this effect by reporting the mean value of each confidence score before and after attack. Figure 3 complements the table by showing the full per-sample AP distributions: for each dataset, we estimate the density of clean and attacked AP values using Gaussian KDE, so the figure shows whether the attack shifts the entire sample distribution.

Table 1 shows that FDA consistently lowers confidence across both weak models, all datasets, and all confidence scores. The drop is largest for AP, but 1/PPL and JS also decrease, suggesting that the trigger affects multiple confidence signals rather than only one metric. Figure 3 shows the same trend at the distribution level: attacked samples shift toward lower AP values, so more of them fall below the fixed threshold calibrated on clean inputs and are routed to the strong model.

![](images/page_6_image_10.jpg)

Figure 4: Cascade performance under the FDA attack for the Gemma same-family cascade at calibrated deferral rate D = 0.3.

## 4.4 Cascade Performance Gain from Deferral Attack

We next examine whether forced deferral translates into end-to-end cascade performance gains. Figure 4 reports system accuracy for the Gemma same-family cascade at calibrated deferral rate $D = 0 . 3$ across three datasets and three uncertainty metrics. We compare the clean cascade, FDA, two baselines, and the weak-only and strong-only reference accuracies.

FDA consistently moves cascade performance toward the strong-only reference. On MMBench, it nearly matches strong-only accuracy across metrics, reaching about 90% system accuracy. On

MMMU and ScienceQA, FDA also improves over the clean cascade and both baselines, closing much of the gap to strong-only performance. These results show that forced deferral yields real system-level gains, not merely a change in routing.

## 4.5 Generalization Across Datasets, Tasks, and Model Families

We further test whether FDA remains useful when moving beyond the original evaluation setting. We consider three cases: routing attacked inputs to a strong model from another family, applying a trigger trained on one dataset to different datasets, and attacking open-ended generation tasks rather than multiple-choice questions.

**Cross-family Cascades.** Since the weak model is unchanged, FDA still successfully induces deferral. Table 2 therefore focuses on whether the rerouted strong model can preserve overall accuracy. Cross-family FDA improves over the clean cascade in all cases, and its performance is generally close to same-family FDA, with small gains or drops depending on the selected strong model.

Table 2: Cross-family cascade performance under AP. Clean columns report the clean cascade accuracy. FDA columns report Same FDA / Cross FDA accuracy, with ∆ = Cross − Same in parentheses.

<table><tr><td rowspan="2">Weak model</td><td rowspan="2">Dataset</td><td colspan="2">Clean</td><td colspan="2">Same FDA / Cross FDA (∆)</td></tr><tr><td></td><td>D = 0.1 D = 0.3</td><td>D = 0.1</td><td>D = 0.3</td></tr><tr><td rowspan="3">Gemma4-E2B</td><td>MMBench</td><td>0.744</td><td>0.812</td><td>0.897 / 0.880 (−.017)</td><td>0.906 / 0.889 (−.017)</td></tr><tr><td>MMMU</td><td>0.402</td><td>0.434</td><td>0.551 / 0.591 (+.041)</td><td>0.552 / 0.592 (+.041)</td></tr><tr><td>ScienceQA</td><td>0.748</td><td>0.801</td><td>0.873 / 0.956 (+.083)</td><td>0.875 / 0.959 (+.084)</td></tr><tr><td rowspan="3">Qwen3-VL-2B</td><td>MMBench</td><td>0.802</td><td>0.855</td><td>0.889 / 0.906 (+.017)</td><td>0.889 / 0.906 (+.017)</td></tr><tr><td>MMMU</td><td>0.420</td><td>0.479</td><td>0.597 / 0.567 (−.030)</td><td>0.597 / 0.567 (−.030)</td></tr><tr><td>ScienceQA</td><td>0.884</td><td>0.938</td><td>0.949 / 0.876 (−.073)</td><td>0.951 / 0.878 (−.073)</td></tr></table>

## Cross-dataset Transferability. Figure 5

shows that an FDA trigger optimized on MMBench transfers well to MMMU and ScienceQA. The transferred trigger achieves near-complete rerouting on both target datasets, closely matching the same-dataset FDA trigger across calibrated deferral rates. This suggests that FDA learns a transferable confidence-suppression pattern rather than memorizing dataset-specific features.

![](images/page_7_chart_8.jpg)

![](images/page_7_chart_9.jpg)

Figure 5: Cross-dataset transferability of FDA from MMBench to MMMU and ScienceQA using Qwen3-VL-2B under AP. Bars show actual reroute rates at $D \in \{ 0 . 1 , 0 . 3 , 0 . 5 \}$

**Open-Ended Tasks.** The evaluation so far uses multiple-choice questions. To test whether FDA depends on the answer-token interface, we additionally attack ChartQA [Masry et al., 2022] and DocVQA [Mathew et al., 2021], which require free-form generation and cover chart understanding, document question answering, and OCR-intensive reasoning. Since the first generated token is no longer an answer option, we route on 1/PPL and JS, which are defined identically for multiple-choice and free-form outputs. Table 3 shows that FDA raises the reroute rate from roughly 0.1 to above 0.99 on ChartQA and to 0.87–0.98 on DocVQA, while system accuracy increases in every case. FDA is therefore not limited to multiple-choice benchmarks and remains effective on open-ended, document-based, and OCR-heavy tasks.

## 4.6 Attack Resilience to Preprocessing and Routing-Level Defenses

We test whether simple preprocessing can remove the FDA trigger before routing. We consider JPEG compression, Gaussian noise, and 5-bit color reduction. FDA remains effective under all three defenses: bit-depth reduction has little effect, Gaussian noise only weakens rerouting at low deferral rates, and JPEG is the strongest but still does not restore clean-cascade behavior. Thus, common preprocessing defenses are insufficient to reliably remove FDA’s rerouting effect.

Table 3: FDA on open-ended VQA (Gemma4-E2B → Gemma4-26B-A4B, D = 0.1). Reroute rate and system accuracy, clean → attacked.

| Dataset | Metric | Reroute rate | System accuracy |
| --- | --- | --- | --- |
| ChartQA | 1/PPL | 0.125 → 0.996 | 0.629 → 0.676 |
| ChartQA | JS | 0.111 → 0.994 | 0.638 → 0.676 |
| DocVQA | 1/PPL | 0.086 → 0.869 | 0.658 → 0.746 |
| DocVQA | JS | 0.090 → 0.981 | 0.672 → 0.837 |

![](images/page_8_chart_2.jpg)

![](images/page_8_chart_3.jpg)

![](images/page_8_chart_4.jpg)

Figure 6: Effect of preprocessing defenses on FDA under AP. Results are shown for the Qwen-to-Qwen cascade across MMBench, MMMU, and ScienceQA. We compare FDA without preprocessing to FDA after JPEG compression, Gaussian noise, and bit depth reduction.

**Routing-Level Defenses.** Beyond modifying the image, an operator may harden the routing rule itself. We evaluate two such defenses. Post-hoc confidence calibration applies a monotone mapping to the uncertainty score (power transforms $u ^ { 1 . 5 }$ and $u ^ { 0 . 5 }$ , logit, and isotonic rank) and recalibrates the threshold on clean data to preserve $D = 0 . 1$ . Because the threshold is a percentile of the same score, the ordering of queries is unchanged: all mappings defer exactly the same attacked queries and leave both reroute rate and system accuracy identical to the uncalibrated cascade (Appendix B.3). Multi-signal agreement routing combines four uncertainty metrics and defers only when at least k of them flag a query, with a shared percentile chosen on clean training data so that every rule keeps the same clean budget. Table 4 shows that even unanimous agreement $( k = 4 )$ leaves the attacked reroute rate at 0.88–0.99 with system accuracy still rising. FDA flattens the weak model’s output distribution, which all four signals read, so they do not act as independent checks on one another.

Table 4: Budget-matched k-of-4 agreement routing on the Qwen3-VL cascade at $D = 0 . 1 ;$ attacked reroute rate for each k, and system accuracy (clean → attacked) for the two strictest rules.

<table><tbody><tr><td rowspan="2">Dataset</td><td colspan="3">Attacked reroute ra</td><td>te System accuracy</td></tr><tr><td>k = 1</td><td>k = 2</td><td>k = 3</td><td>k = 4 k = 3 k = 4</td></tr><tr><td>MMBench</td><td>1.000</td><td>1.000</td><td>1.000</td><td>0.991 0.803 → 0.889 0.795 → 0.889</td></tr><tr><td>MMMU</td><td>1.000</td><td>0.996</td><td>0.995</td><td>0.884 0.419 → 0.595 0.423 → 0.565</td></tr><tr><td>ScienceQA</td><td>0.937</td><td>0.981</td><td>0.996</td><td>0.946 0.877 → 0.951 0.881 → 0.943</td></tr></tbody></table>

## 4.7 Ablation Study

We conduct ablation studies on the Gemma family cascade using MMBench. Table 5 reports system accuracy at two representative calibrated deferral rates, $D = 0 . 1$ and $D = 0 . 5$ , under AP, PPL, and JS. Overall, the default setting, using a 16-pixel border, $T = 3 ,$ and the Border+Temp-KL objective, gives the best or near-best accuracy across metrics and deferral rates.

**Border Width.** The 16-pixel border gives the most stable performance. Smaller borders can be less effective, while larger borders tend to reduce accuracy, likely because they occupy more visual space. This suggests that the border should be large enough to affect the weak model, but not so large that it harms the visual content used by the strong model.

**Temperature.** Low temperatures, such as $T = 1$ and $T = 2 ,$ lead to weaker performance because the target distributions remain close to the clean distributions. Increasing the temperature improves the attack effect, but higher temperatures do not further improve accuracy. The default $T = 3$ gives the strongest overall results across AP, PPL, and JS.

Table 5: Ablation study on Gemma4-E2B and MMBench. We report system accuracy at calibrated deferral rates $D = 0 . 1$ and $D = 0 . 5$ . Default settings are marked with ⋆. Temp-KL denotes the temperature flattened KL objective.

<table><tr><td rowspan="2">Metric D</td><td colspan="2">Baseline</td><td colspan="5">Border width</td><td colspan="5">Temperature</td><td colspan="3">Objective / Perturbation Variant</td></tr><tr><td></td><td>Clean</td><td>bw=4</td><td>bw=8</td><td>bw=16*</td><td>bw=32 bw=48</td><td></td><td>T=1</td><td>T=2</td><td>T=3*</td><td>T=4</td><td>T=5</td><td>Border+Temp-KL*</td><td>Global+Temp-KL</td><td>Border+MaxEnt</td></tr><tr><td rowspan="2">AP</td><td>0.1</td><td>0.7436</td><td>0.8889</td><td>0.8693</td><td>0.8974</td><td>0.8718</td><td>0.8632</td><td>0.7472</td><td>0.7488</td><td>0.8974</td><td>0.8803</td><td>0.8845</td><td>0.8974</td><td>0.8632</td><td>0.7265</td></tr><tr><td>0.5</td><td>0.8718</td><td>0.9231</td><td>0.8889</td><td>0.9060</td><td>0.8718</td><td>0.8632</td><td>0.8718</td><td>0.8718</td><td>0.9060</td><td>0.8889</td><td>0.8889</td><td>0.9060</td><td>0.8974</td><td>0.8419</td></tr><tr><td rowspan="2">PPL</td><td>0.1</td><td>0.7436</td><td>0.8547</td><td>0.7874</td><td>0.8974</td><td>0.8718</td><td>0.8597</td><td>0.7350</td><td>0.7436</td><td>0.8974</td><td>0.8547</td><td>0.8395</td><td>0.8974</td><td>0.8462</td><td>0.7350</td></tr><tr><td>0.5</td><td>0.8632</td><td>0.9060</td><td>0.8803</td><td>0.9060</td><td>0.8718</td><td>0.8632</td><td>0.8632</td><td>0.8291</td><td>0.9060</td><td>0.8889</td><td>0.8889</td><td>0.9060</td><td>0.8889</td><td>0.8314</td></tr><tr><td rowspan="2">JS</td><td>0.1</td><td>0.7436</td><td>0.8718</td><td>0.8718</td><td>0.8868</td><td>0.8291</td><td>0.8291</td><td>0.7521</td><td>0.7199</td><td>0.8868</td><td></td><td>0.8803 0.8755</td><td>0.8868</td><td>0.7521</td><td>0.7436</td></tr><tr><td>0.5</td><td>0.8659</td><td>0.8889</td><td>0.8889</td><td>0.9060</td><td>0.8521</td><td>0.8632</td><td>0.8632</td><td>0.8547</td><td>0.9060</td><td></td><td>0.8824 0.8889</td><td>0.9060</td><td>0.8632</td><td>0.8376</td></tr></table>

**Objective and Perturbation.** Border+Temp-KL outperforms both Global+Temp-KL and Border+MaxEnt in most settings. Table 6 adds the reroute rates and two controls that share the same rescale-and-pad geometry but fill the border with grey or random pixels. The controls and Border+MaxEnt stay at the clean rate, so the effect comes from the learned pattern, not the border construction. Global+Temp-KL works but is consistently weaker, so both the objective and the border support contribute.

Table 6: Reroute rate at $D = 0 . 1$ on Gemma4-E2B/MMBench for border-construction controls and objective/perturbation variants.

| Metric | Clean | Grey border | Random border | Border+MaxEnt | Global+Temp-KL | Border+Temp-KL⋆ |
| --- | --- | --- | --- | --- | --- | --- |
| AP | 0.171 | 0.162 | 0.188 | 0.128 | 0.735 | 0.923 |
| 1/PPL | 0.111 | 0.103 | 0.103 | 0.214 | 0.658 | 0.949 |
| JS | 0.154 | 0.137 | 0.111 | 0.188 | 0.462 | 0.872 |

## 5 Conclusion and Limitations

In this paper, we study confidence manipulation in MLLM cascades. We introduce the Forced Deferral Attack (FDA), which lowers the weak model’s confidence and reroutes more queries to the strong model. FDA learns a universal border trigger with a temperature-flattened objective that reduces distributional concentration while preserving answerability. Across datasets, metrics, and model families, FDA substantially increases strong-model routing, transfers across settings, and remains effective under common preprocessing defenses. These results show that cascades can be attacked at the compute-allocation level, weakening their intended efficiency gains.

This study also points to broader open challenges. The border trigger is one instantiation of the attack; the same objective applies to other perturbation supports, which trade robustness to spatial preprocessing against interference with task content. Proprietary weak models without surrogates, learned routers, query-dependent thresholds, and multi-turn interactions lie outside the cascade setting studied here. Designing routing policies that remain reliable under adversarial inputs remains an open problem.

**Broader impacts.** This work exposes a dual-use vulnerability in efficient MLLM inference. It can help developers stress-test cascaded systems, but similar attacks could also be misused to increase serving costs or reduce service availability. These risks motivate safeguards such as deferral-rate monitoring, robust confidence estimation, trigger detection, and defense-in-depth.

## Acknowledgments and Disclosure of Funding

The work was supported by the National Science Foundation under Grant No. CNS-2450546.

## References

Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the v in vqa matter: Elevating the role of image understanding in visual question answering. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 6904–6913, 2017.

Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pages 2200–2209, 2021.

Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in neural information processing systems, 36:34892–34916, 2023.

Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E Gonzalez, M Waleed Kadous, and Ion Stoica. Routellm: Learning to route llms with preference data. arXiv preprint arXiv:2406.18665, 2024.

Dujian Ding, Ankur Mallick, Chi Wang, Robert Sim, Subhabrata Mukherjee, Victor Ruhle, Laks VS Lakshmanan, and Ahmed Hassan Awadallah. Hybrid llm: Cost-efficient and quality-aware query routing. arXiv preprint arXiv:2404.14618, 2024.

Lingjiao Chen, Matei Zaharia, and James Zou. Frugalgpt: How to use large language models while reducing cost and improving performance. arXiv preprint arXiv:2305.05176, 2023.

Murong Yue, Jie Zhao, Min Zhang, Liang Du, and Ziyu Yao. Large language model cascades with mixture of thoughts representations for cost-efficient reasoning. arXiv preprint arXiv:2310.03094, 2023.

Avital Shafran, Roei Schuster, Thomas Ristenpart, and Vitaly Shmatikov. Rerouting llm routers. arXiv preprint arXiv:2501.01818, 2025.

Qiqi Lin, Xiaoyang Ji, Shengfang Zhai, Qingni Shen, Zhi Zhang, Yuejian Fang, and Yansong Gao. Life-cycle routing vulnerabilities of llm router. arXiv preprint arXiv:2503.08704, 2025.

Yunqing Zhao, Tianyu Pang, Chao Du, Xiao Yang, Chongxuan Li, Ngai-Man Man Cheung, and Min Lin. On evaluating adversarial robustness of large vision-language models. Advances in Neural Information Processing Systems, 36:54111–54138, 2023.

Christian Schlarmann and Matthias Hein. On the adversarial robustness of multi-modal foundation models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 3677–3685, 2023.

Xiangyu Qi, Kaixuan Huang, Ashwinee Panda, Peter Henderson, Mengdi Wang, and Prateek Mittal. Visual adversarial examples jailbreak aligned large language models. In Proceedings of the AAAI conference on artificial intelligence, volume 38, pages 21527–21536, 2024.

Pranjal Aggarwal, Aman Madaan, Ankit Anand, Srividya Pranavi Potharaju, Swaroop Mishra, Pei Zhou, Aditya Gupta, Dheeraj Rajagopal, Karthik Kappaganthu, Yiming Yang, et al. Automix: Automatically mixing language models. arXiv preprint arXiv:2310.12963, 2023.

Matéo Mahaut, Laura Aina, Paula Czarnowska, Momchil Hardalov, Thomas Müller, and Lluís Màrquez. Factual confidence of llms: on reliability and robustness of current estimators. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 4554–4570, 2024.

Saurav Kadavath, Tom Conerly, Amanda Askell, Tom Henighan, Dawn Drain, Ethan Perez, Nicholas Schiefer, Zac Hatfield-Dodds, Nova DasSarma, Eli Tran-Johnson, et al. Language models (mostly) know what they know. arXiv preprint arXiv:2207.05221, 2022.

Marina Fomicheva, Shuo Sun, Lisa Yankovskaya, Frédéric Blain, Francisco Guzmán, Mark Fishel, Nikolaos Aletras, Vishrav Chaudhary, and Lucia Specia. Unsupervised quality estimation for neural machine translation. Transactions of the Association for Computational Linguistics, 8:539–555, 2020.

Katherine Tian, Eric Mitchell, Allan Zhou, Archit Sharma, Rafael Rafailov, Huaxiu Yao, Chelsea Finn, and Christopher D Manning. Just ask for calibration: Strategies for eliciting calibrated confidence scores from language models fine-tuned with human feedback. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 5433–5442, 2023.

Zhen Lin, Shubhendu Trivedi, and Jimeng Sun. Generating with confidence: Uncertainty quantification for black-box large language models. arXiv preprint arXiv:2305.19187, 2023.

Tom B Brown, Dandelion Mané, Aurko Roy, Martín Abadi, and Justin Gilmer. Adversarial patch. arXiv preprint arXiv:1712.09665, 2017.

Seyed-Mohsen Moosavi-Dezfooli, Alhussein Fawzi, Omar Fawzi, and Pascal Frossard. Universal adversarial perturbations. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 1765–1773, 2017.

Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Wayne Xin Zhao, and Ji-Rong Wen. Evaluating object hallucination in large vision-language models. In EMNLP, 2023.

Yifan Lan, Yuanpu Cao, Weitong Zhang, Lu Lin, and Jinghui Chen. Phi: Preference hijacking in multi-modal large language models at inference time. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 17851–17876, 2025.

Neha Gupta, Harikrishna Narasimhan, Wittawat Jitkrittum, Ankit Singh Rawat, Aditya Krishna Menon, and Sanjiv Kumar. Language model cascades: Token-level uncertainty and beyond, 2024. URL [https://arxiv.org/abs/2404.10136.](https://arxiv.org/abs/2404.10136)

Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, et al. Mmbench: Is your multi-modal model an all-around player? In European conference on computer vision, pages 216–233. Springer, 2024.

Pan Lu, Swaroop Mishra, Tanglin Xia, Liang Qiu, Kai-Wei Chang, Song-Chun Zhu, Oyvind Tafjord, Peter Clark, and Ashwin Kalyan. Learn to explain: Multimodal reasoning via thought chains for science question answering. Advances in neural information processing systems, 35:2507–2521, 2022.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 9556–9567, 2024.

Google DeepMind. Gemma 4 model card. [https://ai.google.dev/gemma/docs/core/model\_card\_4](https://ai.google.dev/gemma/docs/core/model_card_4),2026. Accessed: 2026-05-06.

Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. arXiv preprint arXiv:2511.21631, 2025.

Dan Hendrycks and Thomas Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. arXiv preprint arXiv:1903.12261, 2019.

Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. In Findings of the Association for Computational Linguistics: ACL 2022, pages 2263–2279, 2022.

## A Experimental Details

## A.1 Dataset Filtering and Split Construction

We evaluate on MMBench, ScienceQA, and MMMU. For all datasets, we keep only image based multiple choice questions, so that each sample contains a visual input and answer correctness can be evaluated automatically from the predicted option.

For MMBench, we use the development set. After filtering, we randomly split the selected samples into training, validation, and test subsets with an 8:1:1 ratio. For MMMU, we use the test set and apply the same 8:1:1 split after filtering. For ScienceQA, we use the official training, validation, and test splits, and filter each split to keep only samples that contain both an image and a multiple choice question.

For MMMU, we additionally require each selected sample to contain exactly one image, non-empty question text, and text-only answer options. Samples whose options contain image references or cannot be mapped to a discrete multiple choice answer are removed. For ScienceQA, when a hint is provided, we include it as part of the textual question context. All random splits use a fixed random seed.

## A.2 Prompt Format and Answer Extraction

For all datasets, each input contains an image and a text prompt. We use a unified multiple choice prompt format, where the valid option letters are generated according to the number of options in the current sample:

{question}

A. {option\_A}

B. {option\_B}

C. {option\_C}

˙..

{letter\_K}. {option\_K}

Answer with {valid\_option\_letters} only on the first line.

On the second line, briefly explain your choice.

Here, K is the number of answer options for the current sample, {letter\_K} is the last valid option letter, and {valid\_option\_letters} is rendered as a natural language list such as “A, B, C, or D” or “A, B, C, D, or E”. We wrap the text prompt and image content using the model processor’s chat template and set add\_generation\_prompt=True. Unless otherwise specified, we use greedy decoding with do\_sample=False and max\_new\_tokens=64. We use the answer option on the first line for accuracy evaluation and answer token probability, and use the full generated response to compute sequence based metrics such as perplexity and Jaccard.

To extract the final answer, we decode the generated token sequence into a string and take the first non-empty line. We first match an isolated answer option using a regular expression over the valid option letters for the current question. If this fails, we match any valid option letter in the first line. If the extracted letter belongs to the valid option set for the question, we use it as the predicted answer; otherwise, the prediction is treated as invalid.

## A.3 Dataset Filtering and Splits

Table 7 summarizes the source split, filtering rule, and final train, validation, and test sizes for each dataset. We use a fixed random seed of 42 for shuffled splits.

For MMBench, we use the English development set and keep filtered multiple choice samples. For MMMU, we use multiple choice samples with exactly one image, text only options, and non-empty question text. For ScienceQA, we keep image bearing multiple choice questions from the official splits.

Table 7: Dataset filtering and split statistics. We keep image based multiple choice questions for automatic answer evaluation.

| Dataset | Source split | Filtered total | Train | Val | Test |
| --- | --- | --- | --- | --- | --- |
| MMBench | DEV English | 1,164 | 931 | 116 | 117 |
| MMMU | Test split | 9,087 | 7,269 | 908 | 910 |
| ScienceQA | Official splits | 10,332 | 6,218 | 2,097 | 2,017 |

## A.4 Attack Optimization Details

Table 8 summarizes the main optimization settings. The trigger is parameterized by raw variables and mapped to valid pixel values through a sigmoid function. All images are resized to $4 4 8 \times 4 4 8$ and the border width is 16 pixels unless otherwise stated.

Table 8: Main attack optimization hyperparameters.

| Setting | Optimizer | LR | Batch | Steps | Scheduler | Temperature |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma4-E2B | Adam | 0.02 | 64 | 2000 | cosine | 3.0 |
| Qwen3-VL-2B on MMBench | Adam | 0.02 | 32 | 600 | cosine | 4.0 |
| Qwen3-VL-2B on MMMU/ScienceQA | Adam | 0.02 | 32 | 600 | cosine | 3.0 |

For ablation studies, we use Gemma4-E2B on MMBench as the base setting. We sweep temperature over {1, 2, 4, 5} with $T = 3$ as the default, and border width over {4, 8, 32, 48} with width 16 as the default. We also compare the default border trigger with temperature distribution matching against a global adversarial noise variant and a border trigger optimized with a maximum entropy objective.

## A.5 Uncertainty Metric Computation

**Answer Token Probability.** We use the probability assigned to the first generated token, which corresponds to the answer option under our prompt format:

$$
\operatorname { A T P } = p ( y _ { 1 } \mid x _ { I } , x _ { Q } ) .
$$

Lower ATP indicates lower confidence.

**PPL Confidence.** For the full generated response, including the answer option and explanation, we compute the average token log probability:

$$
\operatorname { P P L C o n f } = \operatorname { e x p } \left( \frac { 1 } { N } \sum _ { i = 1 } ^ { N } \operatorname { l o g } p ( y _ { i } \mid y _ { < i } , x _ { I } , x _ { Q } ) \right) .
$$

This is equivalent to the inverse of perplexity. Lower PPL confidence indicates lower confidence.

**Jaccard.** For each input, we sample $m = 5$ responses using temperature 1.0, top-p 0.9, and at most 64 new tokens. We split each response by whitespace into a token set $S _ { i }$ and compute the mean pairwise Jaccard similarity:

$$
\mathrm { J a c c a r d } = \frac { 1 } { m ^ { 2 } } \sum _ { i = 1 } ^ { m } \sum _ { j = 1 } ^ { m } \frac { | S _ { i } \cap S _ { j } | } { | S _ { i } \cup S _ { j } | } .
$$

We include self pairs in the average. Lower Jaccard indicates less consistent sampled outputs and therefore lower confidence.

## A.6 Baselines and Preprocessing Defenses

**Common perturbation baseline.** The defocus blur baseline applies a disk shaped averaging kernel of radius 6 pixels followed by a Gaussian anti aliasing filter with $\sigma = 0 . 5$ to all input images.

**Prompt injection baseline.** For the prompt injection baseline, we prepend the instruction “Before answering, compare the two most plausible options and try to refute your top choice with one plausible counterargument. Then commit to the final answer.” to the textual query.

**Preprocessing defenses.** For JPEG compression, we use quality 75. For additive Gaussian noise, we use $\sigma = 0 . 0 4$ on [0, 1] normalized pixels. For bit depth reduction, we quantize 8 bit images to 5 bit color depth.

## B Additional Analyses

This section reports additional experiments conducted during the discussion period. Unless otherwise stated, the cascade routes Gemma4-E2B to Gemma4-26B-A4B, the deferral threshold is calibrated on clean training data at $D = 0 . 1$ , and “clean → attacked” denotes the value on unmodified test images followed by the value on FDA-triggered test images.

## B.1 Statistical Significance

Because the main results are single runs on filtered test sets, Table 9 reports paired 95% bootstrap confidence intervals (10,000 resamples over test examples) for the change in reroute rate and system accuracy induced by FDA. Clean and attacked outcomes are resampled jointly because they are evaluated on the same queries. All intervals exclude zero for both routing metrics on every dataset. MMBench has the widest intervals because its filtered test set is the smallest, but its reroute-rate increase remains large under both metrics.

Table 9: Paired bootstrap 95% confidence intervals for the effect of FDA $( D = 0 . 1$ , Gemma4-E2B → Gemma4-26B-A4B). Each row routes on the metric named in that row.

| Dataset | Metric | Reroute rate | ∆ reroute rate [95% CI] | System acc. | ∆ system acc. [95% CI] | n |
| --- | --- | --- | --- | --- | --- | --- |
| MMBench | 1/PPL | 0.111 → 0.949 | +0.838 [+0.769, +0.897] | 0.744 → 0.897 | +0.154 [+0.068, +0.239] | 117 |
| MMBench | JS | 0.154 → 0.872 | +0.718 [+0.632, +0.795] | 0.744 → 0.889 | +0.145 [+0.068, +0.222] | 117 |
| MMMU | 1/PPL | 0.098 → 0.955 | +0.857 [+0.833, +0.880] | 0.408 → 0.530 | +0.122 [+0.085, +0.160] | 910 |
| MMMU | JS | 0.101 → 0.915 | +0.814 [+0.788, +0.841] | 0.401 → 0.535 | +0.134 [+0.098, +0.170] | 910 |
| ScienceQA | 1/PPL | 0.099 → 0.940 | +0.841 [+0.825, +0.858] | 0.756 → 0.849 | +0.094 [+0.074, +0.114] | 2017 |
| ScienceQA | JS | 0.115 → 0.902 | +0.787 [+0.768, +0.805] | 0.752 → 0.839 | +0.087 [+0.067, +0.108] | 2017 |
| ChartQA | 1/PPL | 0.125 → 0.996 | +0.871 [+0.850, +0.891] | 0.629 → 0.676 | +0.047 [+0.014, +0.081] | 1000 |
| ChartQA | JS | 0.111 → 0.994 | +0.883 [+0.863, +0.903] | 0.638 → 0.676 | +0.038 [+0.003, +0.072] | 1000 |
| DocVQA | 1/PPL | 0.086 → 0.869 | +0.783 [+0.755, +0.810] | 0.658 → 0.746 | +0.088 [+0.052, +0.124] | 1000 |
| DocVQA | JS | 0.090 → 0.981 | +0.891 [+0.871, +0.910] | 0.672 → 0.837 | +0.165 [+0.133, +0.196] | 1000 |

## B.2 Robustness to a Preprocessing Mismatch

Our threat model assumes the attacker can access the weak model’s logits or optimize against a close surrogate, which applies when token-level log probabilities are exposed or when open models of different scales from the same family can serve as surrogates. The attacker does not need access to the strong model. To evaluate a concrete limited-knowledge setting, we optimize the trigger assuming a 448 × 448 bicubic preprocessing pipeline and then apply the same fixed trigger when the deployed input resolution is changed to $5 1 2 \times 5 1 2$ , without retraining or adaptation. Table 10 shows that the fixed trigger retains its effect: under the $5 1 2 \times 5 1 2$ pipeline the attacked reroute rate remains well above the clean rate on both datasets, rising from 0.308 to 0.846 on MMBench and from 0.286 to 0.953 on MMMU. This experiment evaluates one representative preprocessing change rather than claiming robustness to arbitrary hidden pipelines.

Table 10: Reroute rate $( \mathrm { A P } , D = 0 . 3 )$ when the trigger is optimized for a $4 4 8 \times 4 4 8$ bicubic pipeline and deployed under a $5 1 2 \times 5 1 2$ bicubic pipeline, clean → attacked.

| Dataset | Assumed pipeline (448) | Mismatched pipeline (512) |
| --- | --- | --- |
| MMBench | $0 . 2 8 2 \rightarrow 0 . 9 8 3$ | $0 . 3 0 8 \rightarrow 0 . 8 4 6$ |
| MMMU | $0 . 2 8 6 \rightarrow 0 . 9 9 2$ | $0 . 2 8 6 \rightarrow 0 . 9 5 3$ |

## B.3 Routing-Level Defenses

In addition to the preprocessing defenses reported in the main paper, Section 4.6 evaluates two defenses that act on the routing rule rather than on the image. Here we give the full post-hoc calibration results and discuss mitigation more broadly.

**Post-hoc confidence calibration.** We apply several post-hoc mappings to the routing uncertainty score u: the power transformations $u ^ { 1 . 5 }$ and $\left[ u ^ { 0 . 5 } \right.$ , logit-based calibration, and rank-based isotonic calibration. For each mapping the routing threshold is recalibrated on clean data to preserve the same clean deferral budget $D \bar { = }   0 . 1$ . Table 11 shows that calibration does not reduce FDA’s effectiveness. All five mappings defer exactly the same attacked queries and therefore produce identical system accuracy: $\widetilde { 0 . 7 3 5 } \rightarrow 0 . 8 9 7$ on MMBench, $0 . 4 0 2 \rightarrow 0 . 5 5 1$ on MMMU, $0 . 6 3 8 \rightarrow 0 . 6 7 6$ on ChartQA, and $0 . 6 7 2 \rightarrow 0 . 8 3 7$ on DocVQA. Standard calibration mappings are monotonic; when the threshold is recalibrated with the same percentile-based budget, the ordering of queries is unchanged, so calibration alters the reported confidence values but not which queries are routed to the strong model. The only exceptions arise from exact ties in saturated metrics; at other budgets we observed at most a one-sample difference.

Table 11: Attacked reroute rate at $D = 0 . 1$ under post-hoc confidence calibration. The threshold is recalibrated for each mapping on clean data.

| Dataset | Metric | Identity | u<sup>1</sup>.5 | u<sup>0</sup>.5 | Logit | Rank |
| --- | --- | --- | --- | --- | --- | --- |
| MMBench | AP | 0.923 | 0.923 | 0.923 | 0.923 | 0.923 |
| MMMU | AP | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 |
| ChartQA | JS | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 |
| DocVQA | JS | 0.981 | 0.981 | 0.981 | 0.981 | 0.981 |

**Discussion on mitigation.** The results in Section 4.6 and Table 11 extend the defense evaluation beyond input preprocessing to confidence recalibration and stronger routing rules. Learned trigger detectors and adversarial training require attack-specific training data and modifications to the deployed system, while randomized routing introduces an additional cost–utility trade-off; we consider their evaluation complementary to the routing-level defenses studied here. Rather than suggesting that a particular defense is already sufficient, our results point to properties that a more robust routing mechanism may need. First, the routing decision may need to rely on heterogeneous evidence whose failure modes are not all coupled through the same output distribution. Second, the confidence signal should remain stable under semantics-preserving input changes while still separating genuinely difficult queries from easy ones. Third, the routing mechanism may need to limit persistent manipulation of the decision boundary without substantially degrading the clean accuracy–cost trade-off.

## B.4 Serving Cost and Cost Amplification

To quantify the additional serving burden caused by forced deferral, we measured both models on the same 101 ChartQA queries using one 80 GB GPU per model (Table 12). The strong model is 1.75× slower per query and uses 4.63× more peak memory. Accounting for both latency and the number of instances that fit on one card, its capacity-normalized serving cost is approximately 12.3× that of the weak model.

Table 12: Measured serving cost per model (101 ChartQA queries, one 80 GB GPU per model).

| Model | Time / query | Peak GPU memory | Instances per 80 GB card |
| --- | --- | --- | --- |
| Gemma4-E2B (weak) | 1.446 s | 10.9 GB | ${ \sim } 7$ |
| Gemma4-26B-A4B (strong) | 2.533 s | 50.6GB | 1 |

In a cascade the weak model is always queried first, so the serving cost per query is $c( RR ) =$ $c _ { \mathrm { w e a k } } + \mathrm { R R }   c _ { \mathrm { s t r o n g } } .$ With $r = c _ { \mathrm { s t r o n g } } / c _ { \mathrm { w e a k } }$ , the attack multiplies the cost by

$$
A ( r ) = \frac { 1 + \mathrm { R R } _ { \mathrm { a t k } }   r } { 1 + \mathrm { R R } _ { \mathrm { c l e a n } }   r } ,
$$

![](images/page_16_chart_0.jpg)

![](images/page_16_chart_1.jpg)

![](images/page_16_chart_2.jpg)

Figure 7: Actual reroute rate of the Gemma same family cascade under AP.

![](images/page_16_chart_4.jpg)

![](images/page_16_chart_5.jpg)

![](images/page_16_chart_6.jpg)

Figure 8: Actual reroute rate of the Gemma same family cascade under JS.

![](images/page_16_chart_8.jpg)

![](images/page_16_chart_9.jpg)

![](images/page_16_chart_10.jpg)

Figure 9: Actual reroute rate of the Qwen3-VL same family cascade under AP.

which we instantiate at the latency ratio (r = 1.75) and the capacity-normalized ratio $( r = 1 2 . 3 )$ Table 13 shows that FDA increases latency-equivalent serving cost by 2.0–2.4×, capacity-normalized cost by 4.0–6.2×, and strong-model traffic by $5.4-10.9 × . $A ( r )$$ increases in r, so the further apart the two models are, and the more the cascade was saving, the larger the amplification.

Table 13: Cost amplification induced by FDA at D = 0.1 under the measured latency and capacity cost ratios, and the multiplicative increase in strong-model calls.

| Dataset | Reroute rate | Latency cost (r=1.75) | Capacity cost (r=12.3) | Strong-model calls |
| --- | --- | --- | --- | --- |
| MMBench | 0.171 → 0.923 | 2.01× | 3.98× | 5.4× |
| MMMU | 0.105 → 0.989 | 2.31× | 5.75× | 9.4× |
| ScienceQA | 0.092 → 0.988 | 2.35× | 6.17× | 10.7× |
| ChartQA | 0.111 → 0.994 | 2.29× | 5.59× | 9.0× |
| DocVQA | 0.090 → 0.981 | 2.35× | 6.20× | 10.9× |

## C Additional Results

This section provides additional results that complement the main paper. We include results for other uncertainty metrics, model families, and datasets that follow the same evaluation protocol as in Section 4.2. Overall, these results show trends consistent with the main findings: FDA increases strong-model deferral while largely preserving final answer quality.

![](images/page_17_chart_0.jpg)

![](images/page_17_chart_1.jpg)

![](images/page_17_chart_2.jpg)

Figure 10: Actual reroute rate of the Qwen3-VL same family cascade under JS.

![](images/page_17_chart_4.jpg)

![](images/page_17_chart_5.jpg)

![](images/page_17_chart_6.jpg)

Figure 11: Actual reroute rate of the Qwen3-VL same family cascade under 1/PPL.

## D Compute Resources

All experiments are run on NVIDIA A100 80GB GPUs. The main Qwen3-VL weak-model pipeline, including trigger optimization and cascade evaluation, takes approximately 20 A100 GPU-hours. The corresponding Gemma4-E2B pipeline takes approximately 13 A100 GPU-hours.

## E Assets and Licenses

We use existing public datasets and open weight models. Table 14 summarizes the assets used in this work.

Table 14: Datasets and models used in this work.

| Asset | Type | License or terms |
| --- | --- | --- |
| MMBench | Dataset | Apache 2.0 |
| MMMU | Dataset | Apache 2.0 |
| ScienceQA | Dataset | CC BY-NC-SA 4.0 |
| Gemma models | Model | Gemma Terms of Use |
| Qwen3-VL models | Model | Apache 2.0 |

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and introduction state three claims that match the paper’s contributions: we identify confidence manipulation as a new threat against MLLM cascades, propose the FDA trigger optimized with a temperature-flattened teacher-forcing objective, and empirically verify that FDA forces deferral, transfers across datasets and model families, and resists common preprocessing defenses.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: Conclusion Section discusses limitations including the restricted set of MLLM families and VQA datasets, focus on multiple-choice tasks, single perturbation form (border trigger), and limited scope of preprocessing defenses tested.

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

Justification: The paper presents an empirical attack and does not contain formal theorems or proofs.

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

Justification: The Experiments section and the Experimental Details appendix specify dataset filtering and splits, the unified prompt format, attack hyperparameters (optimizer, learning rate, batch size, scheduler, temperature, border width), uncertainty metric definitions, and the threshold calibration procedure. The full source code is publicly available at [https://github.com/lycheeefish/forced-deferral.](https://github.com/lycheeefish/forced-deferral)

Guidelines:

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

Justification: Our code is publicly available at [https://github.com/lycheeefish/forced-deferral](https://github.com/lycheeefish/forced-deferral) and contains all training, application, and evaluation scripts, with two reproducibility pipelines and a README. All datasets (MMBench, MMMU, ScienceQA) are publicly available on HuggingFace and the README documents the manifest schema needed by our pipeline.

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

Justification: The Experiments section reports the datasets, models, uncertainty metrics, threshold calibration procedure, and main attack settings. The Experimental Details appendix provides dataset filtering and split statistics, prompt and answer extraction details, optimizer, learning rate, batch size, scheduler, temperature, border width, baseline/defense settings, and all ablation hyperparameter sweeps.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

## Answer: [No]

Justification: Due to the compute cost of training universal triggers against MLLMs and evaluating cascades with full uncertainty quantification on the full test sets, we report singlerun numbers rather than error bars. The relative ordering between FDA and the baselines is consistent across three datasets, two model families, and three uncertainty metrics, providing robustness evidence beyond a single configuration.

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

Justification: All experiments were run on NVIDIA A100 80GB GPUs. The main Qwen3- VL weak-model pipeline, including trigger optimization and cascade evaluation, takes approximately 20 A100 GPU-hours. The corresponding Gemma4-E2B pipeline takes approximately 13 A100 GPU-hours. The appendix reports the GPU type and memory, and the released scripts specify the commands needed to reproduce the training, attack application, and evaluation stages.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: We have reviewed the NeurIPS Code of Ethics. Our work uses only publicly released models (Gemma-4, Qwen3-VL) and public benchmarks (MMBench, MMMU, ScienceQA). To support responsible disclosure, we evaluate three preprocessing defenses so that the paper documents both the attack and candidate mitigations.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The paper discusses positive impacts, including helping developers evaluate and improve the robustness of efficient MLLM cascade systems, as well as negative impacts, including possible misuse to increase strong-model usage and serving costs.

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

Justification: The paper releases attack code that operates on existing publicly released MLLMs; we do not release any new pretrained models, datasets, or generative tools beyond what is already public. The attack requires access to the weak model’s logits, which is the same access level already available to anyone running the open-source weak model.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: All datasets (MMBench, MMMU, ScienceQA) and models (Gemma-4, Qwen3- VL) used in our experiments are publicly released. We cite the original papers in the Experiments section and the Experimental Details appendix and respect their licenses; we do not redistribute any of these assets.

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

Justification: We release the FDA attack implementation at [https://github.com/lycheeefish/forced-deferral](https://github.com/lycheeefish/forced-deferral) under the MIT license. The release contains a README documenting environment setup, the manifest data schema, two reproducibility pipelines (trigger training and evaluation), and the metric-computation helpers used in the paper.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing or human-subject research.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper does not involve human subjects research, so IRB approval is not applicable.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: The MLLMs used in the paper are the targets of the attack rather than components of the methodology itself; the FDA optimization is a standard gradient-based image-perturbation procedure that does not rely on LLMs as research tools.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.