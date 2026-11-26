# Existence Precedes Value: Joint Modeling of Observational Existence and Evolving States in Time Series Forecasting

**Yifan Hu**1,2,∗**, Hongzhou Chen**1,∗**, Peiyuan Liu**2,∗**, Yiding Liu**1, **Zewei Dong**<sup>1,†</sup>**, Jiang-Ming Yang**<sup>1</sup>

1 Ant International 2 Tsinghua University {hyf476357, hongzhou.chz, zewei.dong}@ant-intl.com

## Abstract

Real-world time series are often highly incomplete and irregular due to sensor dormancy, transmission delays, and event-driven sampling, making reliable forecasting fundamentally challenging. Existing methods have evolved from imputethen-forecast pipelines to continuous-time models such as Neural ODEs and continuous-time graph networks. While these approaches improve the modeling of historical irregularity, they still rely on an implicit oracle assumption at inference time: the timestamps of future valid observations are presumed to be known in advance. This assumption limits practical relevance, since in many real systems the more fundamental question is not only what the future value will be, but also whether a valid observation will occur at all. In this paper, we propose **Timeflies**, a unified framework that reformulates forecasting as a joint problem of future observability inference and value estimation. To explicitly model the interaction between observation dynamics and state evolution, **Timeflies** adopts an observation stream and a value stream, coupled through three dedicated modules for reliability-aware embedding, observation-guided dependency modeling, and joint prediction. We further construct **Shadow**, a benchmark that combines natural missingness from public datasets with real-world industrial data, and introduce the Observation-Value Joint Entropy (OVJE) metric to comprehensively evaluate this coupled predictability. Extensive experiments show strong joint forecasting performance and competitive value accuracy. The additional valueforecasting benefit depends on the observation mechanism and is not guaranteed under random or value-independent missingness. Code and dataset are available in [https://github.com/ant-intl/Timeflies.](https://github.com/ant-intl/Timeflies)

## 1 Introduction

“Time flies over us, but leaves its shadow behind.” — Nathaniel Hawthorne

In real-world time series systems, the generation of observations is often characterized by significant incompleteness and non-uniformity, due to factors such as sensor dormancy, transmission latencies, and event-driven selective sampling [1, 2, 3]. Despite these inherent irregularities, achieving precise forecasting remains mission-critical in these areas. To this end, time series forecasting (TSF) has evolved through two major paradigms as shown in Fig. 1. The first generation treated missing data as a defect to be eliminated, using “impute-then-forecast” strategies that forced data onto a rigid, uniform grid [4, 5]. To overcome these limitations, a second generation of models has emerged, including Neural Ordinary Differential Equations (Neural ODEs) and continuous-time graph networks. These frameworks treat time as a continuous variable, enabling state estimation at arbitrary timestamps and significantly improving the modeling of non-uniform historical sequences [6, 7].

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Equal contribution. † Corresponding author.</span></small>

![](images/page_1_chart_0.jpg)

(a) [Gen. I] Grid-Restricted Paradigm

Raw Observation Missing Point

![](images/page_1_chart_3.jpg)

(b) [Gen. II] Irregular-Aware Paradigm

Predicted TargetPredict

![](images/page_1_chart_6.jpg)

(c) [Gen. III] Ours

Observational Existence decides whether to predict; Evolving States determine what to predict.

Predicted Missing Target Predicted Observed Target

Figure 1: Evolution of Forecasting Paradigms for Time Series. (a) Grid-Restricted Paradigm: Treats missingness as a defect and employs a rigid impute-then-forecast approach for aligned time slots. (b) Irregular-Aware Paradigm: Models continuous latent trajectories from irregular historical observations. However, it requires prior knowledge of future valid timestamps during inference. (c) Observation-State Joint Paradigm (Ours): Elevates forecasting to a cascaded dual-track task. It explicitly decodes historical observational regularity to jointly predict future observability and value evolution. This formulation provides complementary information for downstream decisions.

However, a critical yet overlooked limitation remains: while second-generation models excel at fitting historical irregularities, they operate under the assumption of **perfect foresight** during inference. Specifically, these models assume that the timestamps of future valid observations are known in advance [8, 9]. In real-world systems, however, it is often unclear whether a valid observation will even occur at a specific future moment, as this depends on the underlying logic of the system [10, 11, 12]. Predicting a numerical value alone does not indicate whether a future measurement will be available to verify it; jointly predicting observability can therefore inform sensing and decision-making.

Missingness can provide a temporal signal reflecting the system’s behavioral patterns. Fundamentally, real-world time series are driven by two coupled processes: ❶ **Observational Existence**, which determine whether that state is captured as valid data, and ❷ **Evolving States**, which dictate the evolution of physical or logical attributes. Over time, the value of observational existence has been underestimated [13, 14, 15, 16]. However, the physical manifestation of these dynamics, or the trajectory of historical missingness, is rarely random. Rather, it encodes structural priors such as periodic sensor cycles, load-driven sparsity, or state-triggered sampling. Consequently, historical missing patterns provide vital context for predicting the future observability of the system [17, 18, 19].

We therefore formulate forecasting as joint prediction of values and future observability. These complementary outputs address two questions:

① **Future Observational Existence.** Based on historical missing trajectories, the model transforms missingness from a noise factor into a structured prior for predicting future observations.

② **Observation-Aware Evolving States.** The model predicts future values using the available history, while the observation forecast characterizes whether those values will be measured.

By explicitly modeling the dependency between historical missingness and future observational states, the captured observational regularity can provide additional context for numerical regression when it carries state-relevant information [20, 21].

Based on the above motivation, we propose **Timeflies**, a unified forecasting framework that reformulates time series prediction as a joint process of existence inference and value estimation. To operationalize this dual-dynamic paradigm, our architecture explicitly captures these coupled processes through a symmetric design: a dedicated value stream and an observation stream. Specifically, the architecture is driven by three synergistic modules. Reliability-Gated Patch Embedding calculates a deterministic reliability score based on the observation ratio and missing intervals. It then explicitly attenuates sparse, noise-dominated patches, ensuring robust semantic-rich representations enter the subsequent network. Cross-track Conditioned Transformer introduces an observation-conditioned attention mechanism that explicitly incorporates learned historical missing patterns from the observation stream as a structural prior to guide the value stream. Bifurcated Observation-Evolution Head simultaneously determines future observability probabilities and regresses expected state values under a joint optimized objective, aligning with our “existence precedes value” philosophy.

Furthermore, to rigorously validate the capability of our framework in realistic deployments, we curate **Shadow**, a benchmark combining natural missing gaps from open-source datasets with realworld industrial data. Crucially, moving beyond traditional marginal error metrics, we argue that a holistic evaluation must be grounded in a joint probability perspective. Therefore, we introduce the Observation-Value Joint Entropy (OVJE) metric, designed to explicitly quantify the synergy between accurate existence inference and precise state estimation. Evaluated under this unified criterion on the **Shadow** benchmark, **Timeflies** achieves strong aggregate joint performance, supporting future observability as an explicit forecasting target.

In a nutshell, our contributions are as follows:

• **Joint Forecasting Formulation.** We treat future observational existence as an explicit forecasting target alongside value prediction, relaxing the assumption that future valid timestamps are supplied. The observation forecast provides additional information; improvements in value accuracy depend on the observation mechanism.

• **Technical advancement.** We propose **Timeflies**, a framework that explicitly decomposes the time series into two interactive streams: observation stream and value stream. By extracting historical observation rhythms as dynamic context, the architecture enables the existence patterns to explicitly guide and refine the state predictions. The contribution is their task-specific coupling within a joint prediction formulation; attention, focal loss, and residual fusion are not individually new components.

• **Empirical and Practical Utility.** To bridge the evaluation gap in realistic scenarios, we construct **Shadow**, a rigorous benchmark combining open-source and real-world industrial datasets with natural missing patterns. Moreover, we propose the Observation-Value Joint Entropy (OVJE) metric to holistically evaluate the coupled capability of existence inference and value estimation. Experiments support strong aggregate joint performance, with data-dependent gains in value forecasting.

## 2 Related Work

For time series forecasting with missing values, one line of research follows a typical grid-restricted paradigm, which first aligns irregular or incomplete sequences onto a unified time grid and then performs forecasting on the reconstructed series [4, 22, 23]. In this setting, missing values are treated as defects to be removed (typically through interpolation or zero imputation), while the main effort is devoted to developing stronger forecasting architectures [24], including RNN-based [25, 26], CNN-based [27, 28, 29], MLP-based [30, 31, 32, 33, 34], GNN-based [35, 36, 37], and Transformerbased [4, 38, 39, 40, 41] models. While effective under regular sampling or mild missingness, these methods retain the same underlying assumption: missingness is treated only as a source of input degradation rather than as part of the forecasting target itself [4]. As a result, they still predict values for all future time steps and evaluate only on positions with available labels, effectively treating the future as a fully predictable uniform grid and leaving future observability unmodeled [42].

Beyond explicit imputation, another line of research moves away from discrete reconstruction and instead models irregular sequences directly in continuous-time or weakly aligned spaces [43], corresponding to the irregular-aware paradigm. A representative direction is based on Neural ODEs [44, 45, 46, 47], which are naturally suited to irregular sampling because they model hidden-state evolution as a continuous-time dynamical system and can propagate states over arbitrary time intervals without requiring observations to lie on a fixed grid. Other methods build on continuous-time graph networks [48, 49] and combine them with patch-based alignment [6, 7], where each patch covers the same time span but may contain a different number of valid observations, thereby relaxing strict point-wise alignment while preserving local temporal semantics. Although these methods substantially improve the modeling of historical irregularity, they still assume that the timestamps of valid future observations are known at inference time and evaluate prediction performance only on those pre-specified positions [48]. Therefore, while they move beyond the impute-then-forecast pipeline, they still do not model the generation of future observations themselves. In contrast, we explicitly treat future observability as a prediction target and jointly model whether a future observation will occur and what value it will take.

![](images/page_3_image_0.jpg)

Figure 2: The overall architecture of Timeflies. (1) Reliability-Aware Patch Embedding refines value tokens by incorporating patch-level reliability based on observed patterns and missingness intervals. (2) Observation-Guided Value Attention integrates historical observation regularities into the attention mechanism to enhance value predictions. (3) Dual Prediction Head jointly predicts both future values and observation probabilities.

## 3 Methodology

In this section, we present **Timeflies** for jointly forecasting future values and their observability. We first formalize the problem by specifying the historical inputs, prediction targets, and probability conventions. We then introduce the dual-stream architecture and describe how its embedding, attention, and prediction modules are trained under a joint objective.

Conventional time series forecasting predicts a future sequence $Y   \in   \mathbb { R } ^ { H }$ from a historical input $X   \in   \mathbb { R } ^ { L }$ , where L and H denote the input and prediction lengths, respectively. However, this formulation is incomplete for real-world settings with missing observations. Therefore, we move beyond the previous forecasting paradigm by jointly modeling future observability and future value. Specifically, in addition to the future value sequence Y , we introduce a future observation indicator sequence $\hat { O } \in \{ 0 , 1 \} ^ { H }$ , where $O _ { t } = 1$ indicates that a valid observation exists at time step $t ,$ and $O _ { t }   =   0$ otherwise. To infer future observability from historical missingness patterns, we further introduce two auxiliary inputs: a missing mask $M \; \in \; \{ 0 , 1 \} ^ { L }$ and a missing interval sequence $I \in \mathbb { R } ^ { L }$ . Here, $M _ { t } = 0$ indicates that the value at position t is missing, and $\tilde { M _ { t } } = 1$ indicates that it is observed. The missing interval is defined as $\bar { I } _ { t }   =   \log ( 1 + \delta _ { t } )$ , where $\delta _ { t }$ denotes the distance from the current position to the most recent missing event; the logarithm is used to reduce scale variation and improve numerical stability. In summary, our model takes the triplet $( X , M , I )$ as input and jointly predicts future values and observation probabilities $( \hat { Y } , \hat { p } _ { \mathrm { o b s } } )$ . Throughout, $\hat { O } _ { t }$ is an observation logit, $\hat { p } _ { \mathrm { o b s } , t } = \sigma ( \hat { O } _ { t } )$ is the probability of being observed, and $\hat { p } _ { \mathrm { m i s s } , t } = 1 - \hat { p } _ { \mathrm { o b s } , t }$ is the probability of missingness.

## 3.1 Pipeline Overview

As shown in Fig. 2, **Timeflies** processes the inputs through two parallel streams. The value stream takes the historical value sequence X and learns its temporal evolution, generating the future value prediction $\hat { Y }   \in   \mathbb { R } ^ { H }$ In parallel, the observation stream processes the missingness mask M and missing intervals I to capture observation regularities, producing the future observation probability $\stackrel { \circ } { \hat { p } _ { \mathrm { o b s } } } \in [ 0 , 1 ] ^ { H }$ , where each element represents the probability of a valid observation at each time step. The entire framework consists of three key modules: (1) **Reliability-Aware Patch Embedding** divides (X, M, I) into patch tokens, extracting local observation patterns and generating value tokens enhanced with patch reliability information; (2) **Observation-Guided Value Attention** models long-range dependencies within each stream and modulates the attention mechanism of value stream using the patterns learned from the observation stream, ensuring that value predictions are informed by observation regularities; (3) **Dual Prediction Head** maps the high-level representations from both streams to the future horizon, predicting both future values and observation probabilities, and incorporates observation information back into the value prediction through a gating mechanism.

## 3.2 Reliability-Aware Patch Embedding

In this stage, we first apply mask-aware normalization to $X \in \mathbb { R } ^ { L }$ , using only the observed entries to compute the normalization statistics, which prevents distortion from missing values. We then divide X, M, and I into non-overlapping patches and map them to embeddings of the same dimensionality:

$$
\hat { X } , \hat { M } , \hat { I } = \mathsf { P a t c h \_ E m b e d d i n g } ( X , M , I ) ,\tag{1}
$$

where $\hat { X } , \hat { M } , \hat { I } \in \mathbb { R } ^ { N \times D }$ , with N denoting the number of patches and D the embedding dimension.

For the observation stream, we encode missing positions and intervals using a gated fusion mechanism, which helps mitigate the challenge of directly combining features with different properties. The gated mechanism ensures that the information from missingness and intervals is appropriately modulated before integration, producing the observed token $\hat { X } _ { \mathrm { o b s } } \in \mathbb { R } ^ { N \times D }$

$$
h _ { \mathsf { o b s } } = \mathsf { L i n e a r } ( [ \hat { M } ; \hat { I } ] ) , \quad \hat { X } _ { \mathsf { o b s } } = h _ { \mathsf { o b s } } + \sigma ( h _ { \mathsf { o b s } } ) \odot \hat { I } ,\tag{2}
$$

where $[ \cdot ; \cdot ]$ denotes concatenation, $\sigma ( \cdot )$ is the Sigmoid function, and ⊙ is element-wise product.

Directly fusing $\hat { X } _ { \mathrm { o b s } }$ into $\hat { X }$ may inject noisy cues from highly sparse patches, where limited observations provide weak and unstable evidence for value modeling. To address this, we compute a patch-level reliability score $\rho \in \mathbb { R } ^ { N \times 1 }$ based on observation sufficiency:

$$
\rho = \mathbf { L i n e a r } ( [ \mathbf { M e a n } ( \hat { M } ) ; \mathbf { M e a n } ( \hat { I } ) ] ) ,\tag{3}
$$

where $\operatorname { M e a n } ( { \hat { M } } )$ and $\operatorname { M e a n } ( { \hat { I } } )$ represent the missingness ratio and missing interval duration, respectively. The reliability score $\rho$ reflects the trustworthiness of each patch’s observation information. This score is then used to modulate the injection of observation information into the value embedding, resulting in the enhanced value token $\hat { X } _ { \mathrm { v a l } } \in \mathbb { R } ^ { N \times D }$

$$
\hat { X } _ { \mathsf { v a l } } = \hat { X } + \operatorname { L i n e a r } ( \rho \odot \hat { X } _ { \mathsf { o b s } } ) .\tag{4}
$$

As a result, $\hat { X } _ { \mathrm { v a l } }$ retains the core semantics of the original value tokens while incorporating observation patterns in a reliability-aware manner.

## 3.3 Observation-Guided Value Attention

After obtaining $\hat { X } _ { \mathrm { v a l } }$ and $\hat { X } _ { \mathrm { o b s } }$ , we first apply self-attention within each stream to capture long-range dependencies across patches:

$$
\hat { X } _ { \mathsf { v a l } } = \mathsf { A t t e n t i o n } ( \hat { X } _ { \mathsf { v a l } } , \hat { X } _ { \mathsf { v a l } } , \hat { X } _ { \mathsf { v a l } } ) , \quad \hat { X } _ { \mathsf { o b s } } = \mathsf { A t t e n t i o n } ( \hat { X } _ { \mathsf { o b s } } , \hat { X } _ { \mathsf { o b s } } , \hat { X } _ { \mathsf { o b s } } ) ,\tag{5}
$$

where the value stream $\hat { X } _ { \mathrm { v a l } }$ models temporal dependencies in the value sequence, while the observation stream $\hat { X } _ { \mathrm { o b s } }$ captures long-range observation patterns.

However, modeling each stream independently is insufficient, as the reliability of future value pre-dictions depends on historical observation patterns. Thus, the observation stream should not just be a supplementary branch but should influence the value stream’s dependencies in a higher-level semantic space. To achieve this, we construct three attention maps:

$$
A _ { \operatorname { v a l } } = \frac { Q _ { \operatorname { v a l } } \cdot K _ { \operatorname { v a l } } ^ { \top } } { \sqrt { D } } , \quad A _ { \operatorname { o b s } } = \frac { Q _ { \operatorname { o b s } } \cdot K _ { \operatorname { o b s } } ^ { \top } } { \sqrt { D } } , \quad A _ { \operatorname { r e l } } = \sqrt { \rho \cdot \rho ^ { \top } } ,\tag{6}
$$

where $Q _ { \mathrm { v a l } } , K _ { \mathrm { v a l } } \in \mathbb { R } ^ { N \times D }$ are derived from $\hat { X } _ { \mathrm { v a l } } ,$ and $Q _ { \mathrm { o b s } } , K _ { \mathrm { o b s } } \in \mathbb { R } ^ { N \times D }$ are derived from $\hat { X } _ { \mathrm { o b s } } .$ Accordingly, $A _ { \mathrm { v a l } }   \in   \mathbb { R } ^ { N \times N }$ captures semantic correlations between value tokens, $A _ { \mathrm { o b s } }   \in   \mathbb { R } ^ { N \widetilde { \times N } }$ captures structural correlations between observation tokens, and $A _ { \mathrm { r e l } } \in \mathbb { R } ^ { N \times N }$ modulates the contribution of observation patterns according to patch reliability. We then combine these three maps into an observation-aware attention map:

$$
A = \mathsf { S o f t m a x } ( A _ { \mathsf { v a l } } ) + A _ { \mathsf { r e l } } \odot \mathsf { S o f t m a x } ( A _ { \mathsf { o b s } } ) .\tag{7}
$$

This fusion retains the value dependencies as the primary structure while injecting observation patterns learned from the observation stream into the value attention. Moreover, the influence of the observation stream is amplified for patches with higher reliability and suppressed for sparse patches, thus preventing over-interference with value modeling while effectively leveraging historical missingness patterns in more reliable regions.

Finally, we update the value stream using the fused attention map:

$$
Z _ { \mathrm { v a l } } = A \cdot V _ { \mathrm { v a l } } + \hat { X } _ { \mathrm { v a l } } , \quad Z _ { \mathrm { o b s } } = \hat { X } _ { \mathrm { o b s } } ,\tag{8}
$$

where $V _ { \mathrm { v a l } }$ represents the value tokens derived from $\hat { X } _ { \mathrm { v a l } }$ . Semantically, $Z _ { \mathrm { v a l } } \in \mathbb { R } ^ { N \times D }$ encodes value dynamics enhanced by historical observation patterns, while $Z _ { \mathrm { o b s } } \in \mathbb { R } ^ { \hat { N \times D } }$ preserves observation information for future observability prediction.

## 3.4 Dual Prediction Head

This module takes $Z _ { \mathrm { v a l } }$ and $Z _ { \mathrm { o b s } }$ as the input and maps these representations from both streams to the prediction horizon. Specifically, we first apply a linear Flatten Head to obtain $\hat { Z } _ { \mathrm { v a l } }$ and $\hat { Z } _ { \mathrm { o b s } } \in \mathbb { R } ^ { H }$

$$
\hat { Z } _ { \mathsf { v a l } } = \mathsf { F l a t t e n \_ H e a d } ( Z _ { \mathsf { v a l } } ) , \quad \hat { Z } _ { \mathsf { o b s } } = \mathsf { F l a t t e n \_ H e a d } ( Z _ { \mathsf { o b s } } ) .\tag{9}
$$

Based on these two representations, we first produce observation logits $\hat { O } \in \mathbb { R } ^ { H }$ and probabilities:

$$
\hat { O } = \operatorname { L i n e a r } ( [ \hat { Z } _ { \mathsf { v a l } } ; \hat { Z } _ { \mathsf { o b s } } ] ) , \quad \hat { p } _ { \operatorname { o b s } } = \sigma ( \hat { O } ) .\tag{10}
$$

Both streams are used here because future observability is governed by not only historical observation patterns but also the underlying value dynamics. The predicted observability is then used to modulate the final value prediction $\hat { Y } \in \mathbb { R } ^ { H }$

$$
\hat { Y } = \hat { Z } _ { \mathrm { v a l } } + \hat { p } _ { \mathrm { o b s } } \odot \hat { Z } _ { \mathrm { o b s } } .\tag{11}
$$

In this way, future observability serves as a soft gate on the contribution of observation features to value prediction, amplifying their effect on likely observed steps and attenuating it elsewhere.

## 3.5 Training Loss

The training objective consists of two components: the value prediction loss $\mathcal { L } _ { \mathrm { v a l } }$ and the observation prediction loss $\mathcal { L } _ { \mathrm { o b s } }$ . Specifically, we compute the regression loss only at positions with valid future observations and the classification loss over all prediction steps:

$$
\mathcal { L } _ { \mathsf { v a l } } = \operatorname { M S E } ( \hat { Y } , Y ) , \quad \mathcal { L } _ { \mathsf { o b s } } = \operatorname { F o c a l B C E } ( \hat { p } _ { \operatorname { o b s } } , O ) .\tag{12}
$$

Here, $\mathcal { L } _ { \mathrm { v a l } }$ is only evaluated on time steps $O _ { t } = 1$ , while $\mathcal { L } _ { \mathrm { o b s } }$ uses Focal BCE Loss to address the class imbalance between observed and missing positions. The total loss function is expressed as:

$$
\mathcal { L } = \mathcal { L } _ { \mathrm { v a l } } + \eta \cdot \mathcal { L } _ { \mathrm { o b s } } ,\tag{13}
$$

where $\eta$ is a hyperparameter that balances the two tasks. By jointly optimizing these two objectives, the model learns to predict both the likelihood of future observations and, under the condition of valid observations, the corresponding future state values.

## 4 Experiments

## 4.1 Shadow Benchmark

**Datasets Construction.** To ensure comprehensive and realistic evaluation, **Shadow** contains 31 datasets collected from both public sources and real-world industrial systems. It includes 15 public datasets from GIFT-Eval [50], covering diverse domains with frequencies ranging from 5 minutes to 1 month, and 16 proprietary e-commerce datasets from a production online-retail platform, each recording hourly transaction volumes across different global regions.

Notably, the proprietary datasets contain strictly natural missing values without artificial masking. Their missingness is highly non-random and encodes structural patterns, such as regional off-peak inactivity, holiday effects, and pipeline outages. With missing ratios ranging from below $0 . 1 \bar { \% }$ to above 89%, the full benchmark spans 6 domains and 16 geographical regions, providing a rigorous testbed for irregular time series forecasting. Table 1 summarizes all 31 dataset-frequency units; per-split missingness statistics are provided in App. A.1.

Table 1: Overview of all Shadow datasets. Freq.: sampling frequency; #Var: target variates; Pred Len (S/M/L): short/medium/long prediction lengths; # Obs: total observations. BB-FS/BB-rnd abbreviate Bitbrains-Fast Storage/Bitbrains-rnd; E-com. denotes E-commerce. Missing Regimes follows Table 5.

<table><tr><td colspan="4">Shadow</td><td colspan="3">Series Length</td><td></td><td></td><td></td><td colspan="3">Missing Regimes</td></tr><tr><td>Dataset</td><td>Domain</td><td>Freq.</td><td>Series</td><td>Avg</td><td>Min</td><td>Max</td><td># Obs</td><td>#Var</td><td>Pred Len (S/M/L)</td><td></td><td></td><td>No Low Med High</td></tr><tr><td colspan="9">GIFT-Eval public datasets</td><td></td><td></td><td></td><td></td></tr><tr><td>Electricity</td><td>Energy</td><td>1H</td><td>370</td><td>35,064</td><td>35,064 35,064</td><td>12,973,680</td><td></td><td>[48 / 480 / 720]</td><td>√</td><td>√</td><td>√</td><td>√</td></tr><tr><td>Electricity</td><td>Energy</td><td>1D</td><td>370</td><td>1,461</td><td>1,461 1,461</td><td>540,570</td><td>1</td><td>[30/-/-]</td><td>√</td><td>√</td><td></td><td></td></tr><tr><td>Electricity</td><td>Energy</td><td>1W</td><td>370</td><td>208</td><td>208 208</td><td>76,960</td><td></td><td>[8/-/-]</td><td>√</td><td></td><td></td><td></td></tr><tr><td>BB-FS</td><td>Cloud</td><td>5min</td><td>1,250</td><td>8,640</td><td>8,640</td><td>8,640 10,800,000</td><td></td><td>[48 / 480 / 720]</td><td>√</td><td>√√</td><td></td><td></td></tr><tr><td>BB-FS</td><td>Cloud</td><td>1H</td><td>1,250</td><td>721</td><td>721</td><td>721</td><td>901,250</td><td>[48 / 480 / 720]</td><td>√</td><td></td><td></td><td></td></tr><tr><td>BB-rnd</td><td>Cloud</td><td>5min</td><td>500</td><td>8,640</td><td>8,640</td><td>8,640</td><td>4,320,000</td><td>[48 / 480 / 720]</td><td>1</td><td>VV√</td><td></td><td></td></tr><tr><td>BB-rnd</td><td>Cloud</td><td>1H</td><td>500</td><td>720</td><td>720</td><td>720</td><td>360,000</td><td>[48/-/-]</td><td>√</td><td></td><td></td><td></td></tr><tr><td>Car Parts</td><td>Retail</td><td>1M</td><td>2,674</td><td>51</td><td>51</td><td>51</td><td>136,374</td><td>[12 /-/-]</td><td>√</td><td></td><td>-√</td><td></td></tr><tr><td>KDD Cup 2018</td><td>Air Qual.</td><td>1H</td><td>270</td><td>10,898</td><td>9,504</td><td>10,920</td><td>2,942,364</td><td>[48 / 480 / 720]</td><td></td><td>-√</td><td></td><td></td></tr><tr><td>KDD Cup 2018</td><td>Air Qual.</td><td>1D</td><td>270</td><td>455</td><td>396</td><td>455</td><td>122,791</td><td>[30/-/-]</td><td>√</td><td>√</td><td>√</td><td></td></tr><tr><td>Restaurant</td><td>Commerce</td><td>1D</td><td>807</td><td>358</td><td>67</td><td>478</td><td>289,303</td><td>[30/-/-]</td><td></td><td>√</td><td></td><td></td></tr><tr><td>Jena Weather</td><td>Weather</td><td>10min</td><td>1</td><td>52,704</td><td>52,704</td><td>52,704</td><td>52,704</td><td>[48 / 480 / 720]</td><td></td><td>√</td><td></td><td></td></tr><tr><td>Jena Weather</td><td>Weather</td><td>1H</td><td>1</td><td>8,784</td><td>8,784</td><td>8,784 8,784</td><td>21</td><td>[48 / 480 / 720]</td><td></td><td>√</td><td></td><td></td></tr><tr><td>Hierarchical Sales</td><td>Retail</td><td>1D</td><td>118</td><td>1,825</td><td>1,825</td><td>1,825 215,350</td><td>21</td><td>[30/-/-]</td><td></td><td>√</td><td></td><td></td></tr><tr><td>Temperature Rain</td><td>Weather</td><td>1D</td><td>32,072</td><td>725</td><td>725</td><td>725 23,252,200</td><td></td><td>[30/-/-]</td><td>√</td><td>√</td><td></td><td></td></tr><tr><td colspan="9">Proprietary e-commerce datasets</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_AD</td><td>E-com.</td><td>1H</td><td>26</td><td>11,838</td><td>9,769</td><td>19,968</td><td>307,793</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_AI</td><td>E-com.</td><td>1H</td><td>9</td><td>11,096</td><td>10,910</td><td>12,582</td><td>99,862</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_BB</td><td>E-com.</td><td>1H</td><td>8</td><td>6,022</td><td>6,022</td><td>6,022</td><td>48,176</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_BM</td><td>E-com.</td><td>1H</td><td>8</td><td>10,667</td><td>9,767</td><td>13,366</td><td>85,334</td><td>[48 /  480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_BY</td><td>E-com.</td><td>1H</td><td>10</td><td>13,384</td><td>9,768</td><td>19,968</td><td>133,836</td><td>[48 /  480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_HN</td><td>E-com.</td><td>1H</td><td>16</td><td>7,316</td><td>7,316</td><td>7,316</td><td>117,056</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_HR</td><td>E-com.</td><td>1H</td><td>1</td><td>19,956</td><td>19,956</td><td>19,956</td><td>19,956</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_JP</td><td>E-com.</td><td>1H</td><td>8</td><td>11,953</td><td>11,184</td><td>17,333</td><td>95,621</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_ME</td><td>E-com.</td><td>1H</td><td>9</td><td>10,223</td><td>9,927</td><td>12,593</td><td>92,009</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_NG</td><td>E-com.</td><td>1H</td><td>6</td><td>12,920</td><td>12,920</td><td>12,920</td><td>77,520</td><td>[48 /  480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_NO</td><td>E-com.</td><td>1H</td><td>16</td><td>6,024</td><td>6,016</td><td>6,032</td><td>96,384</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_NR</td><td>E-com.</td><td>1H</td><td>8</td><td>6,032</td><td>6,032</td><td>6,032</td><td>48,256</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_PL</td><td>E-com.</td><td>1H</td><td>8</td><td>12,266</td><td>11,182</td><td>19,856</td><td>98,130</td><td>[48 / 480 / 720]</td><td></td><td></td><td></td><td></td></tr><tr><td>ecom_SB</td><td>E-com.</td><td>1H</td><td>24</td><td>12,262</td><td>11,141</td><td>19,968</td><td>294,287</td><td>[48 / 480 / 720]</td><td></td><td>√ √</td><td></td><td></td></tr><tr><td>ecom_TA ecom_VN</td><td>E-com. E-com.</td><td>1H 1H</td><td>8 16</td><td>6,032 11,842</td><td>6,032 9,769</td><td>6,032 13,370</td><td>48,256 189,474</td><td>[48 / 480 / 720] [48 / 480 / 720]</td><td></td></table>

**Evaluation Protocol.** To assess the performance of models under varying degrees of sparsity and predictive difficulty, we establish a multi-dimensional evaluation protocol along two main criteria:

• **Forecasting Horizon.** Aligning with GIFT-Eval [50], we evaluate models across short-, medium-, and long-term forecasting horizons, with dataset-specific prediction lengths detailed in App. A.1.

• **Sparsity Regime.** To decouple the impact of missingness from general forecasting complexity, we categorize the series into four distinct sparsity regimes based on their overall missing ratios: **no missing** (0%), **low** ((0, 10%]), **medium** ((10%, 40%]), and **high** ((40%, 100%]).

Combining the dataset-frequency units and prediction horizons in Table 1 with the missingness groups in Table 5 defines a benchmark grid of 149 dataset-frequency–horizon–regime combinations. Regime labels refer to overall missingness; the missing ratios of individual splits may differ.

## 4.2 Experimental Setup

**Baselines.** We compare **Timeflies** against a comprehensive set of baselines, including Transformer-based methods: PatchTST [40], iTransformer [41], Crossformer [51] and FED-former [38]; Linear-based methods: OLinear [32], WPMixer [52], TimeMixer [31] and DLinear [30]; CNN-based methods: FACT [29] and MICN [28]. All baselines are adapted to the missingaware setting by receiving **zero-filled** inputs with accompanying observation masks.

**Metrics.** To evaluate the dual-stream pipeline, we report task-specific metrics and a joint criterion. For the observation stream, **ROC-AUC** measures discrimination, with observed positions (O<sub>t</sub> = 1) as the positive class; it is undefined for single-class targets. For the value stream, **MSE** and **MAE** are computed only on ground-truth observed positions. We additionally report the Observation-Value Joint Entropy (**OVJE**) as a sample-aligned score of both outputs.

Table 2: Forecasting results on Shadow benchmark. For each missing-ratio regime, we first calculate the average of the test metrics across forecasting horizons for each dataset, and then report the arithmetic mean of these scores for all datasets within the same regime. See Tab. 7 for full results.

<table><tr><td rowspan="2">Shadow Method</td><td colspan="4">High Missing</td><td colspan="4">Medium Missing</td><td colspan="4">Low Missing</td><td colspan="3">No Missing</td></tr><tr><td></td><td>MSE↓ MAE↓</td><td>AUC↑</td><td></td><td>OVJE↓ MSE↓</td><td>MAE↓</td><td>AUC↑</td><td>OVJE↓ MSE↓</td><td></td><td>MAE↓</td><td>AUC↑</td><td>OVJE↓</td><td></td><td>MSE↓ MAE↓ OVJE↓</td><td></td></tr><tr><td>FEDformer</td><td>1.666</td><td>0.429</td><td>0.614</td><td>1.307</td><td>0.648</td><td>0.395</td><td>0.558</td><td>1.277</td><td>1.490</td><td>0.438</td><td>0.525</td><td>1.136</td><td>0.420</td><td>0.314</td><td>0.862</td></tr><tr><td>PatchTST</td><td>1.687</td><td>0.350</td><td>0.719</td><td>0.872</td><td>0.634</td><td>0.360</td><td>0.614</td><td>1.215</td><td>1.439</td><td>0.380</td><td>0.541</td><td>0.924</td><td>0.340</td><td>0.255</td><td>0.708</td></tr><tr><td>Crossformer</td><td>1.852</td><td>0.369</td><td>0.654</td><td>0.944</td><td>0.655</td><td>0.380</td><td>0.553</td><td>1.243</td><td>1.458</td><td>0.400</td><td>0.497</td><td>0.990</td><td>0.436</td><td>0.287</td><td>0.780</td></tr><tr><td>iTransformer</td><td>1.590</td><td>0.354</td><td>0.680</td><td>0.846</td><td>0.638</td><td>0.367</td><td>0.566</td><td>1.263</td><td>1.452</td><td>0.387</td><td>0.524</td><td>1.017</td><td>0.324</td><td>0.251</td><td>0.730</td></tr><tr><td>DLinear</td><td>1.714</td><td>0.383</td><td>0.638</td><td>1.069</td><td>0.611</td><td>0.367</td><td>0.528</td><td>1.328</td><td>1.433</td><td>0.387</td><td>0.507</td><td>1.245</td><td>0.371</td><td>0.286</td><td>1.020</td></tr><tr><td>TimeMixer</td><td>4.490</td><td>0.730</td><td>0.706</td><td>1.118</td><td>0.638</td><td>0.372</td><td>0.621</td><td>1.344</td><td>1.485</td><td>0.400</td><td>0.546</td><td>1.021</td><td>0.410</td><td>0.289</td><td>0.741</td></tr><tr><td>OLinear</td><td>1.622</td><td>0.328</td><td>0.740</td><td>0.762</td><td>0.608</td><td>0.352</td><td>0.623</td><td>1.475</td><td>1.438</td><td>0.376</td><td>0.525</td><td>0.958</td><td>0.317</td><td>0.247</td><td>0.695</td></tr><tr><td>WPMixer</td><td>1.601</td><td>0.342</td><td>0.578</td><td>0.930</td><td>0.615</td><td>0.349</td><td>0.536</td><td>1.202</td><td>1.442</td><td>0.377</td><td>0.500</td><td>1.255</td><td>0.331</td><td>0.253</td><td>0.947</td></tr><tr><td>MICN</td><td>8.191</td><td>0.888</td><td>0.676</td><td>1.472</td><td>7.253</td><td>1.190</td><td>0.657</td><td>1.468</td><td>13.961</td><td>1.399</td><td>0.561</td><td>1.194</td><td>17.814</td><td>1.685</td><td>0.984</td></tr><tr><td>FACT</td><td>1.644</td><td>0.334</td><td>0.730</td><td>0.823</td><td>0.617</td><td>0.352</td><td>0.581</td><td>1.176</td><td>1.461</td><td>0.383</td><td>0.551</td><td>0.927</td><td>0.307</td><td>0.240</td><td>0.639</td></tr><tr><td>Timeflies (Ours)</td><td>1.546</td><td>0.303</td><td>0.805</td><td>0.611</td><td>0.555</td><td>0.285</td><td>0.704</td><td>0.914</td><td>1.362</td><td>0.349</td><td>0.588</td><td>0.762</td><td>0.296</td><td>0.229</td><td>0.477</td></tr></table>

Table 3: Value forecasting performance across missingness regimes without the missingness classification head. Results are reported as two-stage arithmetic means, aggregated first over forecasting horizons within each dataset and then over datasets within each regime. See Tab. 8 for full results.

| Shadow | High | Missing | Medium | Missing | Low M | issing | No M | issing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Method | MSE↓ | MAE↓ | MSE↓ | MAE↓ | MSE↓ | MAE↓ | MSE↓ | MAE↓ |
| FEDformer | 1.688 | 0.408 | 0.657 | 0.384 | 1.496 | 0.443 | 0.423 | 0.316 |
| PatchTST | 1.766 | 0.337 | 0.650 | 0.354 | 1.446 | 0.372 | 0.351 | 0.259 |
| Crossformer | 1.909 | 0.369 | 0.659 | 0.368 | 1.587 | 0.440 | 0.434 | 0.291 |
| iTransformer | 1.611 | 0.348 | 0.634 | 0.353 | 1.462 | 0.379 | 0.326 | 0.251 |
| DLinear | 1.716 | 0.369 | 0.614 | 0.354 | 1.438 | 0.380 | 0.367 | 0.283 |
| TimeMixer | 1.935 | 0.452 | 0.636 | 0.354 | 1.456 | 0.381 | 0.396 | 0.283 |
| OLinear | 1.586 | 0.311 | 0.596 | 0.333 | 1.427 | 0.364 | 0.301 | 0.240 |
| WPMixer | 1.633 | 0.327 | 0.637 | 0.345 | 1.434 | 0.369 | 0.303 | 0.241 |
| MICN | 9.151 | 0.925 | 88.328 | 2.585 | 16.245 | 1.611 | 19.409 | 1.737 |
| FACT | 1.683 | 0.340 | 0.627 | 0.348 | 1.447 | 0.371 | 0.293 | 0.234 |
| Timeflies (Ours) | 1.501 | 0.294 | 0.557 | 0.276 | 1.403 | 0.355 | 0.284 | 0.226 |

Let $o _ { t }   =   O _ { t }   \in   \{ 0 , 1 \}$ and $\hat { p } _ { t }   =   \hat { p } _ { \mathrm { o b s } , t }$ denote the target observation indicator and its predicted probability. The implementation uses a symmetric relative error (sMAPE, without a factor of 100):

$$
e _ { t } = \frac { 2 | y _ { t } - \hat { y } _ { t } | } { | y _ { t } | + | \hat { y } _ { t } | + \epsilon } , \qquad q _ { t } = \operatorname { e x p } ( - e _ { t } ) , \qquad \epsilon = 1 0 ^ { - 8 } .\tag{14}
$$

Here $q _ { t }$ is a value-quality factor, not a normalized predictive density over $y _ { t }$ . We clip $\hat { p } _ { t } \; \mathrm { t o } \; [ \epsilon , 1 - \epsilon ]$ before taking logarithms. The joint score is

$$
\begin{aligned} { \operatorname { O V J E } } & { { } = - \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \left[ o _ { t } \operatorname { l o g } ( \hat { p } _ { t } q _ { t } ) + ( 1 - o _ { t } ) \operatorname { l o g } ( 1 - \hat { p } _ { t } ) \right] } \\ { } & { { } = \underbrace { - \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \left[ o _ { t } \operatorname { l o g } \hat { p } _ { t } + ( 1 - o _ { t } ) \operatorname { l o g } ( 1 - \hat { p } _ { t } ) \right] } _ { \operatorname { B e m o d i l \: N L L } } \qquad } & { + \underbrace { \frac { 1 } { T } \sum _ { t : o _ { t } = 1 } e _ { t } } _ { \operatorname { o b s e r v e d \: p o s i o n \: u M A P E \: c o n t i b u i o n } } . } \\ \end{aligned}\tag{15}
$$

Both terms are averaged over all evaluated positions, not only observed targets. Missing targets contribute only observation NLL. Lower OVJE is better: it complements separate metrics through a sample-aligned, confidence-sensitive score, while decomposing exactly into the two terms above. An example with equal AUC/MAE but different OVJE appears in App. A.3.

## 4.3 Main Results

To distinguish joint prediction from value-only forecasting, we evaluate **Timeflies** under two settings: joint forecasting (with the classification head) and pure value regression (without it).

Table 4: Ablation studies of Timeflies. Within each missing-ratio regime, performance is summarized using the same two-stage arithmetic averaging procedure as in Tab. 2.

<table><tr><td rowspan="2">Shadow Variant</td><td colspan="4">High Missing</td><td colspan="4">Medium Missing</td><td colspan="4">Low Missing</td></tr><tr><td>MSE↓</td><td>MAE↓</td><td>AUC↑</td><td>OVJE↓</td><td>MSE↓</td><td>MAE↓</td><td>AUC↑</td><td>OVJE↓</td><td>MSE↓</td><td>MAE↓</td><td>AUC↑</td><td>OVJE↓</td></tr><tr><td>w/o Missing Interval</td><td>1.580</td><td>0.321</td><td>0.744</td><td>0.733</td><td>0.586</td><td>0.289</td><td>0.663</td><td>0.977</td><td>1.522</td><td>0.372</td><td>0.544</td><td>0.836</td></tr><tr><td>w/o Focal Loss</td><td>1.509</td><td>0.322</td><td>0.760</td><td>0.691</td><td>0.584</td><td>0.291</td><td>0.686</td><td>1.042</td><td>1.522</td><td>0.375</td><td>0.557</td><td>0.777</td></tr><tr><td>w/o Mask-Aware Norm</td><td>1.549</td><td>0.367</td><td>0.745</td><td>0.731</td><td>0.617</td><td>0.333</td><td>0.684</td><td>0.945</td><td>1.517</td><td>0.379</td><td>0.549</td><td>0.801</td></tr><tr><td>w/o Obs-Conditioned Attn</td><td>1.538</td><td>0.326</td><td>0.732</td><td>0.724</td><td>0.585</td><td>0.287</td><td>0.673</td><td>0.943</td><td>1.518</td><td>0.374</td><td>0.530</td><td>0.799</td></tr><tr><td>w/o Patch Reliability</td><td>1.500</td><td>0.321</td><td>0.751</td><td>0.708</td><td>0.583</td><td>0.286</td><td>0.683</td><td>0.958</td><td>1.522</td><td>0.377</td><td>0.553</td><td>0.801</td></tr><tr><td>w/o Residual Fusion</td><td>1.491</td><td>0.318</td><td>0.751</td><td>0.697</td><td>0.585</td><td>0.285</td><td>0.672</td><td>0.967</td><td>1.526</td><td>0.372</td><td>0.542</td><td>0.808</td></tr><tr><td>Timeflies (Full)</td><td>1.546</td><td>0.303</td><td>0.805</td><td>0.611</td><td>0.555</td><td>0.285</td><td>0.704</td><td>0.914</td><td>1.362</td><td>0.349</td><td>0.588</td><td>0.762</td></tr></table>

(a) Visualization of a sample from e\_com\_BM

![](images/page_8_chart_3.jpg)

Figure 3: Visualization of Timeflies on a medium-irregular sample from ecom\_BM. (a) Forecasting trajectory: Filled and hollow circles denote valid and missing observations. Despite historical sparsity, the model closely follows the ground truth (green) with predictions (red). (b)–(e) Attention dynamics: Construction of the observation-conditioned routing mechanism, including (b) value attention, (c) observed attention, (d) reliability attention, and (e) fused attention. (f) Existence inference: The complementary missingness probability $\hat { p } _ { \mathrm { m i s s } } = 1 - \hat { p } _ { \mathrm { o b s } }$ over the forecast horizon. × denotes actual missing events, and the horizontal line denotes the 0.5 threshold, indicating accurate future observability prediction.

**Joint Forecasting of Observability and Value.** In Tab. 2, **Timeflies** achieves the lowest OVJE in every sparsity regime. Averaging OVJE equally across the four regimes, it improves over the strongest baseline, FACT [29], by approximately **22.5%**. The aggregate joint-score gains are particularly pronounced in sparse regimes. They support predicting observability as an additional output, but do not establish that future-observability supervision universally improves MAE or MSE. Its incremental value benefit depends on the observation mechanism, as examined by the controlled experiments in App. C.

**Historical Missing Patterns as Vital Context.** To verify our claim that historical missing patterns provide vital context for understanding the system’s underlying dynamics, Tab. 3 evaluates **Timeflies** tasked solely with value regression (without the classification head). Even without explicit observability supervision, **Timeflies** consistently yields the lowest MSE and MAE. The improvements peak under medium missingness (**17.1%** MAE vs. OLinear), where irregular distribution shifts heavily disrupt standard attention mechanisms. This supports the use of historical observation information. Under IID missingness, such information identifies valid inputs; learning state-related observation dynamics requires a structured, state-relevant observation process.

## 4.4 Ablation Studies

To validate the effectiveness of **Timeflies**, we evaluate several variants in Tab. 4. The results characterize each component’s contribution, whose magnitude and direction can vary across metrics and missingness regimes.

• **Mask-Aware Normalization:** Removing this component causes the largest drop, especially under High Missing, showing that excluding NaN-filled zeros is crucial for stable normalization.

![](images/page_9_chart_0.jpg)

![](images/page_9_chart_1.jpg)

Car Parts (no) - Hierarchical Sales (low) - e\_com\_AD (medium) e\_com\_PL (medium) → KDD Cup 2018 (medium)  - Restaurant (high) - e\_com\_SB (high)

![](images/page_9_chart_3.jpg)

![](images/page_9_chart_4.jpg)

Figure 4: (a) Sensitivity of Timeflies to the missingness loss weight η across datasets spanning four missing-ratio regimes. Parenthesized labels denote the missingness regime. (b) Model efficiency comparison under Bitbrains-FastStorage 1H dataset with high missing.

• **Obs-Conditioned Attn & Patch Reliability:** Without these modules, the model fails to adapt its attention to observation quality. This confirms that explicitly differentiating informative patches and routing attention based on missingness priors is critical for sparse representation learning.

• **Missing Interval:** Removing the time-since-last-observation features degrades predictive accuracy, validating its role in capturing the irregular temporal gaps between valid signals.

• **Focal Loss:** Replacing the focal loss diminishes the existence inference capability (AUC), supporting its use for imbalanced observation targets, without implying better probability calibration.

• **Residual Fusion:** Removing this component worsens MAE, AUC, and OVJE under High Missing, but improves MSE from 1.546 to 1.491, indicating a metric-dependent contribution.

**Controlled missingness and contribution analysis.** On five complete datasets, IID masks yield near-chance observation AUC; BLOCK-50 reaches 0.930, but does not improve value accuracy over the matched backbone. Under SHIFT-10-50, a simpler mask-aware baseline performs better. M/V0– V3 controls attribute No-Missing gains to architecture and auxiliary optimization, and IID gains to input-validity awareness. Experimental settings and both result tables appear in App. C.

## 4.5 Model Analysis

**Case study on Observation-Guided Value Attention.** Figure 3(a)–(e) illustrates trend recovery from fragmented history and attention that emphasizes informative patches. The detailed interpretation is retained in App. B.4. Panel (f) shows missingness probability $\hat { p } _ { \mathrm { m i s s } }   =   1 - \hat { p } _ { \mathrm { o b s } } ;$ higher plotted values indicate future missing events. Training and OVJE instead use $\hat { p } _ { \mathrm { o b s } }   =   \sigma ( \hat { O } )$ , with observed positions as the positive class.

**Influence of Loss Weight** η As shown in Fig. 4(a), sensitivity to the loss weight η depends strongly on dataset missingness. In the fully observed setting (Car Parts Dataset), MAE is nearly unaffected by η. Under moderate-to-high missingness, the effect on MAE is dataset-dependent: some datasets improve as η increases, while others change little or degrade. The improvements in OVJE and ROC-AUC on several datasets when $\eta > 0$ support explicit mask supervision. ROC-AUC is unchanged when both observation labels and probabilities are complemented, as in the missingness visualization. The range $\eta \in [ 1 . 0 , 3 . 0 ]$ can serve as a starting point for dataset-specific tuning.

**Efficiency Analysis.** We comprehensively compare the forecasting performance (OVJE), training speed, and memory footprint of **Timeflies** and other baselines, using the official model configurations and the same batch size. As shown in Fig. 4(b), the efficiency of **Timeflies** exceeds other Transformer-based and CNN-based methods.

## 5 Conclusion

In this work, we challenge the conventional **perfect foresight** assumption in time series forecasting, arguing that predicting whether an observation occurs is as critical as predicting its value. We propose **Timeflies** to jointly model observational existence and state evolution, the **Shadow** benchmark with natural missingness, and the Observation-Value Joint Entropy (OVJE) score to evaluate both outputs. Experiments show strong aggregate joint performance and competitive value forecasting. Additional value gains are data- and mechanism-dependent: predictable observability alone is insufficient when it contains no state-relevant information. Overall, by bridging observability and numerical regression, we open a new avenue for time series forecasting in irregular settings.

## References

[1] Wenjie Du, David Côté, and Yan Liu. Saits: Self-attention-based imputation for time series. Expert Systems with Applications, 219:119619, 2023.

[2] Jie Yang, Yifan Hu, Kexin Zhang, Luyang Niu, Philip S Yu, and Kaize Ding. Revisiting multivariate time series forecasting with missing values. arXiv preprint arXiv:2509.23494, 2025.

[3] Tong Nie, Guoyang Qin, Wei Ma, Yuewen Mei, and Jian Sun. Imputeformer: Low ranknessinduced transformers for generalizable spatiotemporal imputation. In Proceedings of the 30th ACM SIGKDD conference on knowledge discovery and data mining, pages 2260–2271, 2024.

[4] Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, Hui Xiong, and Wancai Zhang. Informer: Beyond efficient transformer for long sequence time-series forecasting. In Proceedings of the AAAI conference on artificial intelligence, volume 35, pages 11106–11115, 2021.

[5] Tao Dai, Beiliang Wu, Peiyuan Liu, Naiqi Li, Jigang Bao, Yong Jiang, and Shu-Tao Xia. Periodicity decoupling framework for long-term series forecasting. In International Conference on Learning Representations, 2024.

[6] Weijia Zhang, Chenlong Yin, Hao Liu, Xiaofang Zhou, and Hui Xiong. Irregular multivariate time series forecasting: A transformable patching graph neural networks approach. In The International Conference on Machine Learning, 2024.

[7] Yicheng Luo, Bowen Zhang, Zhen Liu, and Qianli Ma. Hi-patch: Hierarchical patch GNN for irregular multivariate time series. In The International Conference on Machine Learning, 2025.

[8] Timothée Hornek, Youngsub Lee, Sergio Potenciano Menci, and Ivan Pavic. The value of bat- ´ tery energy storage in the continuous intraday market: Forecast vs. perfect foresight strategies. In 2025 IEEE Kiel PowerTech, pages 1–7. IEEE, 2025.

[9] Xvyuan Liu, Xiangfei Qiu, Xingjian Wu, Zhengyu Li, Chenjuan Guo, Jilin Hu, and Bin Yang. Rethinking irregular time series forecasting: A simple yet effective baseline. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 23873–23881, 2026.

[10] Zahra Karevan and Johan AK Suykens. Transductive lstm for time-series prediction: An application to weather forecasting. Neural Networks, 125:1–9, 2020.

[11] Yifan Hu, Yuante Li, Peiyuan Liu, Yuxia Zhu, Naiqi Li, Tao Dai, Shu-tao Xia, Dawei Cheng, and Changjun Jiang. Fintsb: A comprehensive and practical benchmark for financial time series forecasting. arXiv preprint arXiv:2502.18834, 2025.

[12] Wanneng Shu, Ken Cai, and Neal Naixue Xiong. A short-term traffic flow prediction model based on an improved gate recurrent unit neural network. IEEE Transactions on Intelligent Transportation Systems, 23(9):16654–16665, 2021.

[13] Caizheng Liu, Zhengyu Zhu, Wanming Hao, and Gangcan Sun. Heterogeneous multivariate time series imputation by transformer model with missing position encoding. Expert Systems with Applications, 271:126435, 2025.

[14] Chengqing Yu, Fei Wang, Zezhi Shao, Tangwen Qian, Zhao Zhang, Wei Wei, Zhulin An, Qi Wang, and Yongjun Xu. Ginar+: A robust end-to-end framework for multivariate time series forecasting with missing values. IEEE Transactions on Knowledge and Data Engineering, 2025.

[15] Jie Yang, Yifan Hu, Yuante Li, Kexin Zhang, Kaize Ding, and Philip S. Yu. From observations to states: Latent time series forecasting. In Forty-third International Conference on Machine Learning, 2026.

[16] Yixin Wang, Yifan Hu, Peiyuan Liu, Naiqi Li, Tao Dai, and Shu-Tao Xia. Forecasting as rendering: A 2d gaussian splatting framework for time series forecasting. In Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2, KDD ’26. Association for Computing Machinery, 2026.

[17] Alireza Zamanian, Henrik von Kleist, Octavia-Andreea Ciora, Marta Piperno, Gino Lancho, and Narges Ahmidi. Analysis of missingness scenarios for observational health data. Journal of Personalized Medicine, 14(5):514, 2024.

[18] Yiding Liu, Yifan Hu, Hongjie Xia, Peiyuan Liu, Hongzhou Chen, Xilin Dai, Zewei Dong, and Jiang-Ming Yang. Falcon-x: A time series foundation model for heterogeneous multivariate modeling. arXiv preprint arXiv:2605.27286, 2026.

[19] Hongjie Xia, Yiding Liu, Yifan Hu, Peiyuan Liu, and Zewei Dong. Into the orbit for time series: Training regimes for foundation models. arXiv preprint arXiv:2608.13262, 2026.

[20] Alex Eric Yuan and Wenying Shou. Data-driven causal analysis of observational biological time series. Elife, 11:e72518, 2022.

[21] Yifan Hu, Xilin Dai, Zhiyuan Qu, Yiding Liu, Zewei Dong, Jiang-ming Yang, and Qiang Xu. When tomorrow becomes today: Self-evolving policies for agentic time-series forecasting. arXiv preprint arXiv:2609.24862, 2026.

[22] Shiyang Li, Xiaoyong Jin, Yao Xuan, Xiyou Zhou, Wenhu Chen, Yu-Xiang Wang, and Xifeng Yan. Enhancing the locality and breaking the memory bottleneck of transformer on time series forecasting. In Advances in Neural Information Processing Systems, volume 32, 2019.

[23] Haixu Wu, Jiehui Xu, Jianmin Wang, and Mingsheng Long. Autoformer: Decomposition transformers with auto-correlation for long-term series forecasting. In Advances in Neural Information Processing Systems, volume 34, pages 22419–22430, 2021.

[24] Xiangjie Kong, Zhenghao Chen, Weiyao Liu, Kaili Ning, Lechao Zhang, Syauqie Muhammad Marier, Yichen Liu, Yuhao Chen, and Feng Xia. Deep learning for time series forecasting: a survey. International Journal of Machine Learning and Cybernetics, 16(7):5079–5112, 2025.

[25] Shengsheng Lin, Weiwei Lin, Wentai Wu, Feiyu Zhao, Ruichao Mo, and Haotong Zhang. Seg-RNN: Segment recurrent neural network for long-term time series forecasting. IEEE Internet of Things Journal, 2025.

[26] Yixuan Tan, Liyan Xie, and Xiuyuan Cheng. Neural differential recurrent neural network with adaptive time steps. arXiv preprint arXiv:2306.01674, 2023.

[27] Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, and Mingsheng Long. TimesNet: Temporal 2d-variation modeling for general time series analysis. In International Conference on Learning Representations, 2023.

[28] Huiqiang Wang, Jian Peng, Feihu Huang, Jince Wang, Junhui Chen, and Yifei Xiao. MICN: Multi-scale local and global context modeling for long-term series forecasting. In International Conference on Learning Representations, 2022.

[29] Huiqiang Wang, Jieming Shi, and Li Qing. FACT: Fine-grained across-variable convolution for multivariate time series forecasting. In The International Conference on Learning Representations, 2026.

[30] Ailing Zeng, Muxi Chen, Lei Zhang, and Qiang Xu. Are transformers effective for time series forecasting? In Proceedings of the AAAI conference on artificial intelligence, volume 37, pages 11121–11128, 2023.

[31] Shiyu Wang, Haixu Wu, Xiaoming Shi, Tengge Hu, Huakun Luo, Lintao Ma, James Y Zhang, and Jun Zhou. TimeMixer: Decomposable multiscale mixing for time series forecasting. In International Conference on Learning Representations, 2024.

[32] Wenzhen Yue, Yong Liu, Hao Wang, Haoxuan Li, Xianghua Ying, Ruohao Guo, Bowei Xing, and Ji Shi. OLinear: A linear model for time series forecasting in orthogonally transformed domain. In Neural Information Processing Systems, 2026.

[33] Yifan Hu, Peiyuan Liu, Peng Zhu, Dawei Cheng, and Tao Dai. Adaptive multi-scale decomposition framework for time series forecasting. Proceedings of the AAAI Conference on Artificial Intelligence, 39(16):17359–17367, 2025.

[34] Yifan Hu, Jie Yang, Tian Zhou, Peiyuan Liu, Yujin Tang, Rong Jin, and Liang Sun. Bridging past and future: Distribution-aware alignment for time series forecasting. In The Fourteenth International Conference on Learning Representations, 2026.

[35] Yifan Hu, Guibin Zhang, Peiyuan Liu, Disen Lan, Naiqi Li, Dawei Cheng, Tao Dai, Shu-Tao Xia, and Shirui Pan. TimeFilter: Patch-specific spatial-temporal graph filtration for time series forecasting. In International Conference on Machine Learning, 2025.

[36] Zonghan Wu, Shirui Pan, Guodong Long, Jing Jiang, Xiaojun Chang, and Chengqi Zhang. Connecting the dots: Multivariate time series forecasting with graph neural networks. In Proceedings of the 26th ACM SIGKDD international conference on knowledge discovery & data mining, pages 753–763, 2020.

[37] Wanlin Cai, Yuxuan Liang, Xianggen Liu, Jianshuai Feng, and Yuankai Wu. Msgnet: Learning multi-scale inter-series correlations for multivariate time series forecasting. Proceedings of the AAAI Conference on Artificial Intelligence, 2024.

[38] Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, and Rong Jin. FEDformer: Frequency enhanced decomposed transformer for long-term series forecasting. In International Conference on Machine Learning, pages 27268–27286. PMLR, 2022.

[39] Peiyuan Liu, Beiliang Wu, Yifan Hu, Naiqi Li, Tao Dai, Jigang Bao, and Shu-tao Xia. Time-Bridge: Non-stationarity matters for long-term time series forecasting. In International Conference on Machine Learning, 2024.

[40] Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam. A time series is worth 64 words: Long-term forecasting with transformers. In International Conference on Learning Representations, 2023.

[41] Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, and Mingsheng Long. iTransformer: Inverted transformers are effective for time series forecasting. In International Conference on Learning Representations, 2024.

[42] Yifan Hu, Jie Yang, Xilin Dai, Wanxu Cai, Kuiye Ding, Yuante Li, Qinghua Liu, Enze Ma, Zhiyuan Qu, Yixin Wang, Binyan Xu, Kexin Zhang, Peiyuan Liu, Zhijian Xu, Guibin Zhang, Yujin Tang, Yanwei Yue, Kening Zheng, Chengze Li, Hanrong Zhang, Haoyan Xu, Naiqi Li, Tao Dai, Dawei Cheng, John Paparrizos, Kaize Ding, Tian Zhou, Qiang Xu, Shu-tao Xia, Shirui Pan, and Philip S. Yu. The landscape of agentic time series systems: Architectures, reliability, and frontiers. Preprint, 2026.

[43] Xuanying Li, Sha Xiang, and Cheng Dai. A survey of forecasting methods for irregular time series. In IEEE International Conferences on Internet of Things, pages 83–90, 2025.

[44] Edward De Brouwer, Jaak Simm, Adam Arany, and Yves Moreau. Gru-ode-bayes: Continuous modeling of sporadically-observed time series. Advances in neural information processing systems, 32, 2019.

[45] Yulia Rubanova, Ricky TQ Chen, and David K Duvenaud. Latent ordinary differential equations for irregularly-sampled time series. Advances in neural information processing systems, 32, 2019.

[46] Mona Schirmer, Mazin Eltayeb, Stefan Lessmann, and Maja Rudolph. Modeling irregular time series with continuous recurrent units. In International conference on machine learning, pages 19388–19405. PMLR, 2022.

[47] Christian Klötergens, Vijaya Krishna Yalavarthi, Randolf Scholz, Maximilian Stubbemann, Stefan Born, and Lars Schmidt-Thieme. Physiome-ode: A benchmark for irregularly sampled multivariate time series forecasting based on biological odes. arXiv preprint arXiv:2502.07489, 2025.

[48] Xiaodan Chen, Xiucheng Li, Bo Liu, and Zhijun Li. Biased temporal convolution graph network for time series forecasting with missing values. In International Conference on Learning Representations, 2024.

[49] Vijaya Krishna Yalavarthi, Kiran Madhusudhanan, Randolf Scholz, Nourhan Ahmed, Johannes Burchert, Shayan Jawed, Stefan Born, and Lars Schmidt-Thieme. Grafiti: Graphs for forecasting irregularly sampled time series. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 16255–16263, 2024.

[50] Taha Aksu, Gerald Woo, Juncheng Liu, Xu Liu, Chenghao Liu, Silvio Savarese, Caiming Xiong, and Doyen Sahoo. Gift-EVAL: A benchmark for general time series forecasting model evaluation. arXiv preprint arXiv:2410.10393, 2024.

[51] Yunhao Zhang and Junchi Yan. Crossformer: Transformer utilizing cross-dimension dependency for multivariate time series forecasting. In International Conference on Learning Representations, 2023.

[52] Md Mahmuddun Nabi Murad, Mehmet Aktukmak, and Yasin Yilmaz. WPMixer: Efficient multi-resolution mixing for long-term time series forecasting. In Proceedings of the AAAI conference on artificial intelligence, volume 39, pages 19581–19588, 2025.

[53] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. Pytorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems, volume 32, 2019.

[54] Diederik P Kingma. Adam: A method for stochastic optimization. In International Conference on Learning Representations, 2015.

[55] Yifan Hu, Peiyuan Liu, Yuante Li, Dawei Cheng, Naiqi Li, Tao Dai, Jigang Bao, and Shu-Tao Xia. Finmamba: Market-aware graph enhanced multi-level mamba for stock movement prediction. arXiv preprint arXiv:2502.06707, 2025.

## A Additional Experimental Details

## A.1 Dataset Details

Tab. 1 provides a detailed characterization of the **Shadow** benchmark, which integrates 15 public datasets from GIFT-Eval with 16 proprietary e-commerce datasets spanning domains such as energy, cloud computing, and retail. For each dataset, we report key temporal statistics—including sampling frequency, series count, and sequence length distributions—alongside the number of target variates and multi-horizon prediction lengths (S/M/L).

To evaluate model robustness under varying data sparsity, we stratify the series into four missingness regimes: None (0%), Low ((0, 10%]), Medium ((10%, 40%]), and High ((40%, 100%]). While public datasets exhibit heterogeneous patterns—with some, like Electricity, spanning all regimes and others localized to specific subsets—the proprietary datasets are predominantly hourly and characterized by higher missing ratios. This distribution reflects the inherent sparsity of real-world transactional data.

Collectively, **Shadow** offers a broad spectrum of missingness severities, facilitating a rigorous evaluation of forecasting models across controlled and realistic scenarios.

Table 5 details the per-split missingness ratios across all dataset–frequency–regime configurations under the GIFT-Eval 80/10/10 protocol. Car Parts in the High regime has no observed validation or test targets; observed-target MAE/MSE are therefore undefined for this group. While most datasets exhibit “front-loaded” missingness (higher sparsity in training than in evaluation), the e-commerce datasets (ecom\_NG and ecom\_VN) present a more challenging inverse pattern. Specifically, in the Medium regime, ecom\_NG’s missing ratio escalates from 0.15% in training to 94.43% in testing; ecom\_VN follows a similar trajectory, rising from 1.13% to 93.03%. High missingness is already present during validation (54.33% for ecom\_NG and 83.48% for ecom\_VN). These natural regime changes therefore differ from the previously unseen test-only shift in App. C; they are stress tests rather than general robustness guarantees.

Table 5: Missing-ratio statistics for each dataset under different frequencies and missing regimes. We report the overall missing ratio, together with the missing ratios in the training, validation, and test splits. Missing regimes are abbreviated as High, Medium, Low, and No.

| Dataset Freq. Missing Ratio | Overall | Train | Val | Test |
| --- | --- | --- | --- | --- |
| GIFT-Eval public datasets |  |  |  |  |
| Bitbrains-Fast Storage 5T High | 77.14% | 83.57% | 54.60% | 48.25% |
| Low | 0.26% | 0.16% | 1.00% | 0.27% |
| Medium | 19.51% | 22.74% | 7.25% | 5.89% |
| No | 0.00% | 0.00% | 0.00% | 0.00% |
| H High | 77.00% | 83.50% | 54.12% | 48.26% |
| Low | 3.81% | 2.70% | 0.00% | 16.35% |
| Medium | 19.25% | 22.62% | 5.88% | 5.88% |
| No | 0.00% | 0.00% | 0.00% | 0.00% |
| Bitbrains-rnd 5T High | 69.45% | 81.75% | 26.21% | 14.29% |
| Low | 4.15% | 5.15% | 0.30% | 0.03% |
| Medium | 33.98% | 42.44% | 0.23% | 0.02% |
| H High | 69.68% | 82.04% | 26.15% | 14.32% |
| Low | 4.13% | 5.16% | 0.00% | 0.00% |
| Medium | 34.52% | 43.15% | 0.00% | 0.00% |
| No | 0.00% | 0.00% | 0.00% | 0.00% |
| Car Parts M High | 72.75% | 65.26% | 100.00% | 100.00% |
| No | 0.00% | 0.00% | 0.00% | 0.00% |
| Electricity D High | 67.03% | 83.59% | 2.05% | 0.00% |
| Low | 5.07% | 6.34% | 0.00% | 0.00% |
| Medium | 25.44% | 31.82% | 0.00% | 0.00% |
| No | 0.00% | 0.00% | 0.00% | 0.00% |
| H High | 67.04% | 83.55% | 2.04% | 0.00% |
| Low | 5.08% | 6.35% | 0.00% | 0.00% |
| Medium | 25.44% | 31.80% | 0.00% | 0.00% |
| No | 0.00% | 0.00% | 0.00% | 0.00% |
| 1W High | 66.99% | 83.68% | 2.14% | 0.00% |
| Low | 4.81% | 6.02% | 0.00% | 0.00% |
| Medium | 25.45% | 31.89% | 0.00% | 0.00% |

Continued on next page

Table 5 – continued from previous page

<table><tr><td>Dataset</td><td>Freq.</td><td>Missing Ratio</td><td>Overall</td><td>Train</td><td>Val</td><td>Test</td></tr><tr><td></td><td></td><td>No</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>Hierarchical Sales</td><td>D</td><td>Low</td><td>1.48%</td><td>1.16%</td><td>2.75%</td><td>2.73%</td></tr><tr><td>Jena Weather</td><td>10T</td><td>Low</td><td>0.02%</td><td>0.02%</td><td>0.00%</td><td>0.00%</td></tr><tr><td></td><td>H</td><td>Low</td><td>0.01%</td><td>0.01%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>KDD Cup 2018</td><td>D</td><td>High</td><td>64.79%</td><td>60.93%</td><td>80.00%</td><td>80.43%</td></tr><tr><td></td><td></td><td>Low Medium</td><td>4.59%</td><td>5.50%</td><td>0.67%</td><td>1.15%</td></tr><tr><td></td><td></td><td></td><td>19.48%</td><td>19.80%</td><td>16.44%</td><td>19.93%</td></tr><tr><td></td><td>H</td><td>No</td><td>0.00% 56.68%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr><tr><td></td><td></td><td>High</td><td>6.91%</td><td>53.35%</td><td>67.20%</td><td>72.83%</td></tr><tr><td></td><td></td><td>Low</td><td>18.18%</td><td>7.87%</td><td>3.14%</td><td>3.03% 10.45%</td></tr><tr><td>Restaurant</td><td></td><td>Medium</td><td></td><td>20.42%</td><td>7.93%</td><td></td></tr><tr><td></td><td>D</td><td>High</td><td>44.19%</td><td>45.08%</td><td>43.07%</td><td>38.35%</td></tr><tr><td></td><td></td><td>Low</td><td>4.03%</td><td>4.27%</td><td>2.91%</td><td>3.24%</td></tr><tr><td></td><td></td><td>Medium</td><td>19.50% 0.00%</td><td>20.05%</td><td>17.71%</td><td>17.02%</td></tr><tr><td></td><td></td><td>No</td><td></td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>Temperature Rain</td><td>D</td><td>Low</td><td>2.67%</td><td>3.32%</td><td>0.04%</td><td>0.03%</td></tr><tr><td></td><td></td><td>Medium</td><td>17.74%</td><td>22.17%</td><td>0.00%</td><td>0.00%</td></tr><tr><td></td><td></td><td>No</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr><tr><td colspan="7">Proprietary e-commerce datasets</td></tr><tr><td>ecom_AD</td><td>1H</td><td>Low</td><td>0.10%</td><td>0.09%</td><td>0.00%</td><td>0.29%</td></tr><tr><td></td><td></td><td>Medium</td><td>17.32%</td><td>10.85%</td><td>27.79%</td><td>58.53%</td></tr><tr><td>ecom_AI</td><td>1H</td><td>High</td><td>56.01%</td><td>58.55%</td><td>30.08%</td><td>61.62%</td></tr><tr><td>ecom_BB</td><td>1H</td><td>Medium</td><td>22.52%</td><td>20.24%</td><td>34.05%</td><td>29.19%</td></tr><tr><td>ecom_BM</td><td>1H</td><td>Medium</td><td>27.21%</td><td>22.34%</td><td>47.84%</td><td>45.48%</td></tr><tr><td>ecom_BY</td><td>1H</td><td>Medium</td><td>24.43%</td><td>16.52%</td><td>49.27%</td><td>62.91%</td></tr><tr><td>ecom_HN</td><td>1H</td><td>High</td><td>83.50%</td><td>86.74%</td><td>72.23%</td><td>68.83%</td></tr><tr><td>ecom_HR</td><td>1H</td><td>Medium</td><td>24.40%</td><td>30.50%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>ecom_JP</td><td>1H</td><td>Low</td><td>0.24%</td><td>0.30%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>ecom_ME</td><td>1H</td><td>High</td><td>63.33%</td><td>67.23%</td><td>48.69%</td><td>46.78%</td></tr><tr><td></td><td></td><td>Medium</td><td>24.40%</td><td>29.63%</td><td>4.53%</td><td>2.46%</td></tr><tr><td>ecom_NG</td><td>1H</td><td>Medium</td><td>14.99%</td><td>0.15%</td><td>54.33%</td><td>94.43%</td></tr><tr><td>ecom_NO</td><td>1H</td><td>Low</td><td>5.40%</td><td>6.42%</td><td>1.16%</td><td>1.49%</td></tr><tr><td></td><td></td><td>Medium</td><td>36.32%</td><td>39.34%</td><td>25.62%</td><td>22.89%</td></tr><tr><td>ecom_NR</td><td>1H</td><td>Low</td><td>6.68%</td><td>5.76%</td><td>9.95%</td><td>10.76%</td></tr><tr><td>ecom_PL</td><td>1H</td><td>Medium</td><td>17.02%</td><td>19.39%</td><td>11.06%</td><td>3.99%</td></tr><tr><td>ecom_SB</td><td>1H</td><td>High</td><td>79.16%</td><td>81.14%</td><td>73.67%</td><td>68.82%</td></tr><tr><td></td><td></td><td>Low</td><td>0.08%</td><td>0.10%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>ecom_TA</td><td>1H</td><td>Low</td><td>0.13%</td><td>0.17%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>ecom_VN</td><td>1H</td><td>Low</td><td>0.13%</td><td>0.06%</td><td>0.05%</td><td>0.80%</td></tr><tr><td></td><td></td><td>Medium</td><td>18.56%</td><td>1.13%</td><td>83.48%</td><td>93.03%</td></tr></table>

## A.2 Experiment Details

All models are implemented in PyTorch [53] and trained on a single NVIDIA B200 (180GB) GPU. We use the Adam optimizer [54], with the learning rate selected from $\{ 1 0 ^ { - 3 } , 1 0 ^ { - 4 } , \dot { 5 } \times \dot { 1 0 ^ { - 5 } } \}$ via grid search. Across all experiments, the dropout rate is set to 0.2, training runs for at most 20 epochs with an early stopping patience of 3, η is fixed to 1.0 for $\mathcal { L } _ { \mathrm { v a l } }$ , and focal loss is used for $\mathcal { L } _ { \mathrm { o b s } }$

Table 6 summarizes the dataset-specific hyperparameter settings of **Timeflies**. We set the input context length (L) and prediction horizon (H) according to the temporal granularity of each dataset. High-frequency datasets (5T, 10T, 1H) use a longer window $( L = \bar { 7 2 0 } , \bar { H } = 3 3 6 )$ , whereas lower-frequency datasets (1D, 1W, 1M) use shorter ranges $( L \in [ 1 2 , 1 8 0 ] , H \in [ 4 , 3 0 ] )$ . The default architecture uses $d _ { \mathrm { m o d e l } } = 1 2 8 ,   d _ { \mathrm { f f } } = 2 5 6$ , and $\tilde { N _ { \mathrm { l a y e r s } } = 2 }$ . For fully observed settings, we increase the model capacity up to $d _ { \mathrm { m o d e l } } = 2 5 6 ,   d _ { \mathrm { f f } } = 1 0 2 4$ , and $N _ { \mathrm { l a y e r s } } = 4$ to better capture dense temporal dependencies.

Table 6: Dataset-specific hyperparameter settings of Timeflies for missing-aware forecasting. Datasets and frequencies are presented hierarchically, and rows are merged when multiple missingness settings share the same configuration. Shared hyperparameters are given in the note.

| Dataset Bitbrains-FastStorage | Freq.5T1H | Missingness low / medium / high / none low / medium / high none | d<sub>model</sub>128128256 | nheads888 | nlayers224 | d<sub>ff</sub>2562561024 | L720336336 | H3364848 | Batch1024256256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bitbrains-Rnd | 5T1H | low / high medium low / medium / high / none | 256128128 | 1688 | 422 | 1024256256 | 720720336 | 33633648 | 10241024256 |
| Car Parts | 1M | high / none | 128 | 8 | 2 | 256 | 12 | 12 | 256 |
| Electricity | 1D1H1W | low / medium / none high low medium / high low medium / high / none | 128256128128128128 | 888888 | 222222 | 2561024256256256256 | 180967207209696 | 8833633644 | 256256256102464256 |
| Hierarchical Sales | 1D | low | 256 | 8 | 2 | 1024 | 96 | 96 | 256 |
| Jena Weather | 10T1H | low low | 128128 | 88 | 22 | 256256 | 720720 | 336336 | 256256 |
| KDD Cup 2018 | 1H1D | low / medium / high low / medium / none high | 12812864 | 884 | 221 | 256256128 | 7209696 | 3363030 | 25625632 |
| Restaurant | 1D | low / medium / high / none | 128 | 8 | 2 | 256 | 48 | 7 | 256 |
| Temperature Rain | 1D | low medium none | 25664128 | 888 | 412 | 1024256256 | 336336336 | 303030 | 256256256 |
| e_com_SB | 1H | low / high | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_HN | 1H | high | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_AI | 1H | high | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_BY | 1H | medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_BB | 1H | medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_NR | 1H | low | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_NO | 1H | low / medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_VN | 1H | low / medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_JP | 1H | low | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_HR | 1H | medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_TA | 1H | low | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_ME | 1H | medium / high | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_AD | 1H | low / medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_PL | 1H | medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_NG | 1H | medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |
| e_com_BM | 1H | medium | 128 | 8 | 2 | 256 | 720 | 336 | 256 |

Note. Shared hyperparameters across all experiments: dropout = 0.2, learning $\mathrm { r a t e } = 1 0 ^ { - 4 }$ , epochs = 20, patience = 3, $\eta = 1$ , and $\mathcal { L } _ { \mathrm { o b s } } = \mathrm { f o c a l }$

## A.3 Metric Details

The proposed Observation-Value Joint Entropy (OVJE) metric represents a mathematical formalization of our “existence precedes value” philosophy, evaluating observation forecasts together with value estimates at observed positions. To project the regression accuracy into a value-quality scale that can be jointly evaluated with classification, we map the symmetric relative estimation error (sMAPE) $e _ { t }$ to a bounded state quality score $q _ { t } \in ( 0 , 1 ]$

$$
e _ { t } = \frac { 2 | y _ { t } - \hat { y } _ { t } | } { | y _ { t } | + | \hat { y } _ { t } | + \epsilon } , \quad q _ { t } = \operatorname { e x p } ( - e _ { t } ) ,\tag{16}
$$

where $\epsilon   =   1 0 ^ { - 8 }$ and $\hat { p } _ { t }   =   \hat { p } _ { \mathrm { o b s } , t }$ is clipped to $[ \epsilon , 1 - \epsilon ] .$ Here $o _ { t } = O _ { t }$ and $q _ { t }$ is a quality factor rather than a normalized density. The joint quality score $\bar { P } _ { t }$ is formulated piecewise:

$$
P _ { t } = \left\{ \begin{aligned} { } & { { } \hat { p } _ { t } \cdot q _ { t } , } & { o _ { t } = 1 , } \\ { } & { { } 1 - \hat { p } _ { t } , } & { o _ { t } = 0 , } \\ \end{aligned} \right.\tag{17}
$$

This explicitly unifies the two streams: if the point naturally exists $( o _ { t } = 1 )$ , the score accounts for the probability assigned to its existence $( \hat { p } _ { t } )$ and the accuracy of its estimated value $( q _ { t } )$ . Conversely, if the point is missing $( o _ { t } = 0 )$ , correctness relies solely on predicting its absence $( 1 - \hat { p } _ { t } )$ . This logic compactly reduces to:

$$
P _ { t } = ( \hat { p } _ { t } \cdot q _ { t } ) ^ { o _ { t } } \cdot ( 1 - \hat { p } _ { t } ) ^ { 1 - o _ { t } } .\tag{18}
$$

Taking the negative logarithm of this joint quality score over all $T$ evaluated positions yields the final OVJE metric:

$$
\operatorname { O V J E } = - \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \operatorname { l o g } P _ { t } = - \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \left[ o _ { t } \cdot \operatorname { l o g } ( \hat { p } _ { t } \cdot q _ { t } ) + ( 1 - o _ { t } ) \cdot \operatorname { l o g } ( 1 - \hat { p } _ { t } ) \right] .\tag{19}
$$

As shown in $\operatorname { E q . }$ (15), this score is exactly the sum of Bernoulli NLL and the observed-position sMAPE contribution, both normalized by the total number of evaluated positions. It cannot replace reporting these components separately, and its value term depends on the observed fraction. Comparisons should therefore use the same evaluation positions and missingness regime.

Unlike AUC, OVJE is sensitive to probability confidence. For example, take $\boldsymbol { o }   =   ( 1 , 1 , 0 , 0 )$ and exact value predictions at the two observed positions. Probability vectors $( 0 . 9 , 0 . 8 \dot { , } 0 . 2 , 0 . 1 \dot { ) }$ and (0.02, 0.01, 0.009, 0.008) both yield AUC = 1 and $\mathbf { M A E } = 0 .$ , but their OVJE scores are 0.164 and 2.134, respectively: the latter assigns very low probability to observations that actually occur. This example illustrates the NLL contribution; the score still decomposes exactly as in Eq. (15).

## B Full Results

## B.1 Full Missingness Prediction Results

Tab. 7 summarizes the dataset-level results, using the arithmetic mean to aggregate forecasting (MAE, MSE), classification (AUC), and joint (OVJE) metrics. **Timeflies** consistently outperforms baselines, particularly in high-sparsity environments. Notably, on ecom\_NG and ecom\_VN, our model maintains performance despite a massive missingness shift (e.g., from 0.15% during training to 94.43% at test time), whereas competing models prove brittle. These cases suggest sensitivity to observation density in some baselines. High missingness is already visible during validation, however, so they do not establish robustness to an entirely unseen observation process.

Table 7: Full missingness prediction Results. Abbreviations: BB-FS = Bitbrains Fast Storage, BB-rnd = Bitbrains Random, Hier. Sales = Hierarchical Sales, Jena Wea. = Jena Weather, KDD Cup = KDD Cup 2018, Temp. Rain = Temperature Rain. Datasets with the same name appearing in multiple row groups differ in sampling frequency. Single-class evaluations use the implementation fallback $\mathrm { A U C } = 0 . 5 0 0$ , for which AUC is mathematically undefined.

<table><tr><td>Dataset Missing Ratio</td><td></td><td>Metric</td><td>Timeflies</td><td>Crossformer</td><td>DLinear</td><td>FACT</td><td>FEDformer</td><td>MICN</td><td></td><td>OLinear PatchTST</td><td>TimeMixer</td><td>WPMixer</td><td>iTransformer</td></tr><tr><td rowspan="10">B-FS</td><td rowspan="4">High</td><td>MAE↓ MSE↓</td><td>0.092 0.702</td><td>0.255 2.904</td><td>0.190 1.202</td><td>0.105 0.773</td><td>0.147 0.738</td><td>0.184 0.860</td><td>0.104 0.717</td><td>0.102 0.747</td><td>0.113 0.721</td><td>0.099 0.727</td><td>0.095 0.709</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>AUC↑</td><td>0.995</td><td>0.860</td><td>0.853</td><td>0.954</td><td>0.830</td><td>0.943</td><td>0.956</td><td>0.954</td><td>0.951</td><td>0.809</td><td>0.957</td></tr><tr><td>OVJE↓</td><td>0.378</td><td>0.803</td><td>0.919</td><td>0.487</td><td>1.179</td><td>0.835</td><td>0.462</td><td>0.485</td><td>0.495</td><td>0.710</td><td>0.505</td></tr><tr><td rowspan="5">Medium</td><td>MAE↓</td><td>0.554</td><td>0.561</td><td>0.624</td><td>0.560</td><td>0.694</td><td>0.644</td><td>0.589</td><td>0.555</td><td>0.652</td><td>0.590</td><td>0.650</td></tr><tr><td>MSE↓</td><td>0.668</td><td>0.769</td><td>0.647</td><td>0.766</td><td>0.788</td><td>0.996</td><td>0.730</td><td>0.729</td><td>0.945</td><td>0.819</td><td>0.962</td></tr><tr><td>AUC↑</td><td>0.995</td><td>0.820</td><td>0.783</td><td>0.932</td><td>0.384</td><td>0.826</td><td>0.906</td><td>0.939</td><td>0.973</td><td>0.440</td><td>0.931</td></tr><tr><td>OVJE↓</td><td>0.796</td><td>1.037</td><td>1.324</td><td>0.823</td><td>1.309</td><td>0.970</td><td>0.919</td><td>1.039</td><td>0.907</td><td>1.349</td><td>0.981</td></tr><tr><td>MAE↓</td><td>0.120</td><td>0.134</td><td>0.135</td><td>0.128</td><td>0.166</td><td>0.207</td><td>0.122</td><td>0.134</td><td>0.205</td><td>0.137</td><td>0.129</td></tr><tr><td rowspan="3">Low</td><td>MSE↓</td><td>0.223</td><td>0.234</td><td>0.217</td><td>0.229</td><td>0.226</td><td>0.372</td><td>0.221</td><td>0.247</td><td>0.753</td><td>0.252</td><td>0.249</td></tr><tr><td>AUC↑</td><td>0.625</td><td>0.483</td><td>0.589</td><td>0.559</td><td>0.515</td><td>0.409</td><td>0.577</td><td>0.469</td><td>0.407</td><td>0.482</td><td>0.520</td></tr><tr><td>OVJE↓</td><td>0.182</td><td>0.271</td><td>0.287</td><td>0.184</td><td>0.294</td><td>0.363</td><td>0.173</td><td>0.249</td><td>0.225</td><td>0.580</td><td>0.222</td></tr><tr><td rowspan="4">No</td><td>MAE↓</td><td>0.077</td><td>0.081</td><td>0.079</td><td>0.085</td><td>0.126</td><td>0.088</td><td>0.080</td><td>0.079</td><td>0.086</td><td>0.094</td><td>0.081</td></tr><tr><td>MSE↓</td><td>0.062</td><td>0.069</td><td>0.063</td><td>0.063</td><td>0.109</td><td>0.062</td><td>0.063</td><td>0.063</td><td>0.066</td><td>0.065</td><td>0.057</td></tr><tr><td>AUC↑</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td></tr><tr><td>OVJE↓</td><td>0.162</td><td>0.171</td><td>0.172</td><td>0.192</td><td>0.277</td><td>0.186</td><td>0.170</td><td>0.170</td><td>0.188</td><td>0.534</td><td>0.193</td></tr><tr><td rowspan="8">High B-FS</td><td rowspan="4"></td><td>MAE↓</td><td>0.097</td><td>0.353</td><td>0.306</td><td>0.125</td><td>0.237</td><td>0.409</td><td>0.107</td><td>0.110</td><td>0.148</td><td>0.152</td><td>0.151</td></tr><tr><td>MSE↓</td><td>0.674</td><td>2.781</td><td>1.771</td><td>0.771</td><td>1.120</td><td>1.671</td><td>0.706</td><td>0.696</td><td>0.855</td><td>0.830</td><td>0.865</td></tr><tr><td>AUC↑</td><td>0.921</td><td>0.629</td><td>0.563</td><td>0.985</td><td>0.524</td><td>0.568</td><td>0.973</td><td>0.958</td><td>0.826</td><td>0.534</td><td>0.910</td></tr><tr><td>OVJE↓</td><td>0.523</td><td>1.143</td><td>1.146</td><td>0.611</td><td>1.267</td><td>1.890</td><td>0.607</td><td>0.640</td><td>0.872</td><td>0.882</td><td>0.723</td></tr><tr><td rowspan="3"></td><td>MAE↓</td><td>0.596</td><td>0.580</td><td>0.570</td><td>0.592</td><td>0.590</td><td>0.645</td><td>0.644</td><td>0.630</td><td>0.618</td><td>0.595</td><td>0.637</td></tr><tr><td>MSE↓</td><td>0.723</td><td>0.609</td><td>0.563</td><td>0.785</td><td>0.586</td><td>0.689</td><td>0.813</td><td>0.858</td><td>0.760</td><td>0.693</td><td>0.807</td></tr><tr><td>AUC↑</td><td>1.000</td><td>0.596</td><td>0.328</td><td>0.539</td><td>0.484</td><td>0.799</td><td>0.951</td><td>0.631</td><td>0.762</td><td>0.477</td><td>0.598</td></tr><tr><td>Medium</td><td>OVJE↓</td><td>0.954</td><td>1.161</td><td>1.632</td><td>1.070</td><td>1.634</td><td>1.159</td><td>1.165</td><td>1.124</td><td>1.126</td><td>1.722</td><td>1.566</td></tr></table>

Continued on next page

Table 7 – Continued from previous page

<table><tr><td colspan=15>DLinearFACTFEDformer      OLinearPatchTSTTimeMixerWPMixeriTransformer</td></tr><tr><td></td><td colspan=2>MAE↓</td><td colspan=5>0.910    1.008   0.9680.952</td><td>0.993</td><td>1.853</td><td rowspan=2 colspan=5>0.942  0.907   0.907   0.928   0.93018.173 17.869  17.773  18.101   17.953</td></tr><tr><td rowspan=6>B-FS</td><td rowspan=2 colspan=2>Low      MSE↓AUC↑</td><td colspan=3>17.040   17.974</td><td>18.117</td><td>18.225</td><td>18.063</td><td>18.818</td></tr><tr><td colspan=3>0.810   0.546</td><td>0.472</td><td>0.578</td><td>0.491</td><td>0.462</td><td colspan=5>0.269  0.217   0.760   0.500   0.349</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=3>0.788    0.843</td><td>1.098</td><td>0.980</td><td>1.114</td><td>1.441</td><td colspan=5>0.937  0.815   0.675   1.145   0.936</td></tr><tr><td rowspan=2 colspan=2>MSE↓No</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>AUC</td><td colspan=3>0.500    0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td colspan=4>0.500   0.500   0.500   0.500</td></tr><tr><td></td><td>OVJE↓</td><td colspan=3>0.241    0.278</td><td>0.416</td><td>0.252</td><td>0.405</td><td>0.300</td><td>0.255</td><td colspan=4>0.247   0.256   0.838   0.305</td></tr><tr><td></td><td colspan=2>MAE↓</td><td colspan=4>0.472    0.480   0.533</td><td>0.460</td><td colspan=2>0.541  0.515</td><td colspan=5>0.493  0.482   0.499   0.453   0.465</td></tr><tr><td rowspan=2></td><td rowspan=2 colspan=2>MSE↓HighAUC↑</td><td colspan=4>8.445    7.836   8.121</td><td>8.690</td><td colspan=2>8.022  8.030</td><td colspan=5>8.910  9.384   8.678   8.310   8.136</td></tr><tr><td colspan=3>0.988    0.962</td><td>0.865</td><td>0.978</td><td>0.957</td><td>0.953</td><td>0.969</td><td colspan=4>0.971   0.955   0.676   0.986</td></tr><tr><td></td><td colspan=2>OVJE↓</td><td colspan=3>0.585    0.619</td><td>1.011</td><td>0.603</td><td>1.346</td><td>1.153</td><td>0.642</td><td colspan=4>0.681   0.908   0.976   0.617</td></tr><tr><td rowspan=4>B-md</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=2>MSE↓MediumAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=3>0.700    0.359</td><td>0.492</td><td>0.228</td><td>0.583</td><td>0.656</td><td>0.488</td><td colspan=4>0.665   0.455   0.477    0.570</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=3>0.598    0.838</td><td>1.105</td><td>0.755</td><td>1.068</td><td>1.060</td><td>0.829</td><td colspan=4>0.792  0.481   1.031    0.756</td></tr><tr><td rowspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=2>MSE↓Low      AUC↑</td><td colspan=3>0.483    0.577</td><td>0.473</td><td>0.791</td><td>0.493</td><td>0.526</td><td>0.565</td><td>0.570</td><td></td><td>0.810   0.612</td><td>0.717</td></tr><tr><td colspan=3>0.680   0.493</td><td>0.442</td><td>0.665</td><td>0.524</td><td>0.515</td><td>0.514</td><td>0.554</td><td></td><td>0.625   0.464</td><td>0.646</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=3>0.430    0.504</td><td>0.649</td><td>0.452</td><td>0.495</td><td>0.684</td><td colspan=5>0.452  0.516   1.096   0.822   0.521</td></tr><tr><td rowspan=3></td><td colspan=2>MAE↓</td><td colspan=3>0.546    0.709</td><td>0.744</td><td>0.686</td><td>0.939</td><td>2.539</td><td>0.557</td><td colspan=4>0.722   0.821   0.684   0.637</td></tr><tr><td colspan=2>MSE↓HighAUC↑</td><td colspan=2>6.366   6.528</td><td></td><td>6.671</td><td>6.816</td><td>6.823</td><td>13.335</td><td>6.445</td><td>6.581</td><td></td><td colspan=2>6.826   6.521    6.391</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=2>0.784    1.242</td><td></td><td>1.599</td><td>1.612</td><td>1.704</td><td>2.121</td><td>0.945</td><td>1.193</td><td></td><td colspan=2>1.442   1.199    1.218</td></tr><tr><td rowspan=11>B-md</td><td rowspan=3 colspan=2>MAE↓Medium    MSE↓</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=2>0.087    0.194</td><td rowspan=2></td><td rowspan=2>0.087</td><td rowspan=2>0.116</td><td rowspan=2>0.256</td><td rowspan=2>19.761</td><td rowspan=2>0.087</td><td rowspan=2>0.118</td><td rowspan=2></td><td rowspan=2>0.125   0.085</td><td></td></tr><tr><td>0.2310.152</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=2>0.417    1.178</td><td></td><td>1.020</td><td>1.051</td><td>1.416</td><td>1.716</td><td>0.950</td><td>0.723</td><td></td><td colspan=2>1.051   0.943    1.126</td></tr><tr><td rowspan=2 colspan=2>MSE↓LowAUC↑</td><td colspan=3>0.521    0.701</td><td>0.594</td><td>0.609</td><td>0.515</td><td>0.679</td><td>0.547</td><td>0.707</td><td></td><td colspan=2>0.646   0.661    0.599</td></tr><tr><td colspan=3>0.500    0.500</td><td>0.500</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=2>OVJE↓</td><td colspan=3>0.505    0.650</td><td>1.101</td><td>0.562</td><td>0.658</td><td>0.617</td><td>0.723</td><td>0.721</td><td></td><td colspan=2>0.599   0.972   0.665</td></tr><tr><td rowspan=2 colspan=2>MAE↓MSE↓</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=3>0.046    0.078</td><td>0.054</td><td>0.068</td><td>0.083</td><td>5.492</td><td>0.069</td><td>0.047</td><td></td><td>0.069   0.048</td><td>0.062</td></tr><tr><td colspan=2>AUC↑</td><td colspan=2>0.500    0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500   0.500</td><td>0.500</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=2>0.182    0.447</td><td></td><td>0.933</td><td>0.407</td><td>0.961</td><td>1.152</td><td>0.422</td><td colspan=3>0.210   0.275   0.839</td><td>0.596</td></tr><tr><td rowspan=4>Car Dts</td><td colspan=2>MAE↓</td><td colspan=2>0.358    0.440</td><td></td><td>0.493</td><td>0.363</td><td>0.426</td><td>0.441</td><td>0.361</td><td colspan=3>0.426   0.467   0.397</td><td>0.366</td></tr><tr><td rowspan=2 colspan=2>MSE↓No       AUC↑</td><td colspan=2>0.665    0.683</td><td></td><td>0.707</td><td>0.671</td><td>0.682</td><td>0.682</td><td>0.669</td><td>0.671</td><td></td><td>0.820   0.670</td><td>0.688</td></tr><tr><td colspan=2>0.500    0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500   0.500</td><td>0.500</td></tr><tr><td colspan=2>OVJE</td><td colspan=2>↓  0.835    1.520</td><td></td><td>1.883</td><td>0.915</td><td>1.636</td><td>1.073</td><td>0.940</td><td>1.655</td><td></td><td>1.450   1.518</td><td>1.008</td></tr><tr><td></td><td colspan=2>MAE↓</td><td colspan=3>0.020    0.038</td><td>0.060</td><td>0.020</td><td>0.084</td><td>0.675</td><td>0.019</td><td>0.022</td><td></td><td>0.024   0.024</td><td>0.019</td></tr><tr><td rowspan=2></td><td rowspan=2 colspan=2>MSE↓High      AUC↑</td><td colspan=2>0.016    0.015</td><td></td><td>0.023</td><td>0.016</td><td>0.035</td><td>22.089</td><td>0.014</td><td>0.018</td><td></td><td>0.019   0.020</td><td>0.013</td></tr><tr><td>0.833</td><td>0.658</td><td></td><td>0.601</td><td>0.832</td><td>0.549</td><td>0.663</td><td>0.833</td><td>0.824</td><td></td><td>0.833   0.563</td><td>0.829</td></tr><tr><td></td><td colspan=2>OVJE↓</td><td>0.078</td><td>0.854</td><td></td><td>0.932</td><td>0.523</td><td>2.043</td><td>2.560</td><td>0.143</td><td>1.315</td><td></td><td>0.245   0.612</td><td>0.431</td></tr><tr><td rowspan=7>Eliiy</td><td colspan=2>MAE↓MSE↓Medium</td><td></td><td></td><td></td><td></td><td></td><td>0.409</td><td>6.612</td><td>0.320</td><td>0.268</td><td></td><td>0.329   0.299</td><td>0.324</td></tr><tr><td colspan=2>AUC↑</td><td colspan=2>0.500    0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500   0.500</td><td>0.500</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=2>0.318    0.838</td><td></td><td>1.065</td><td>0.960</td><td>1.102</td><td>1.149</td><td>0.926</td><td>0.502</td><td></td><td>1.035   0.872</td><td>1.034</td></tr><tr><td rowspan=2 colspan=2>MAE↓MSE↓LowAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=2>0.500    0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td colspan=2>0.500   0.500   0.500</td></tr><tr><td colspan=2>OVJE</td><td colspan=2>0.318    0.838</td><td></td><td>1.065</td><td>0.960</td><td>1.102</td><td>1.149</td><td>0.926</td><td>0.502</td><td></td><td colspan=2>1.035   0.872    1.034</td></tr><tr><td colspan=2>MAE↓</td><td colspan=2>0.025    0.034</td><td></td><td>0.034</td><td>0.025</td><td>0.046</td><td>0.072</td><td>0.025</td><td>0.026</td><td></td><td>0.026   0.029</td><td>0.023</td></tr><tr><td rowspan=3></td><td rowspan=2 colspan=2>MSE↓NoAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=2>0.500    0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500   0.500</td><td>0.500</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=2>0.124    0.190</td><td></td><td>0.343</td><td>0.129</td><td>0.207</td><td>0.372</td><td>0.127</td><td>0.133</td><td></td><td colspan=2>0.141   0.503    0.169</td></tr><tr><td rowspan=3></td><td colspan=2>MAE↓</td><td colspan=3>0.022    0.029</td><td>0.028</td><td>0.023</td><td>0.039</td><td>0.041</td><td>0.024</td><td colspan=2>0.023</td><td colspan=2>0.025   0.029    0.023</td></tr><tr><td rowspan=2 colspan=2>MSE↓HighAUC↑</td><td colspan=3>0.020    0.022</td><td>0.024</td><td>0.021</td><td>0.025</td><td>0.032</td><td>0.023</td><td colspan=2>0.021</td><td colspan=2>0.024   0.023   0.020</td></tr><tr><td colspan=2>0.500   0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td colspan=2>0.500   0.500   0.500</td></tr><tr><td></td><td colspan=2>OVJE↓</td><td colspan=2>0.045    0.155</td><td></td><td>0.577</td><td>0.052</td><td>1.000</td><td>0.540</td><td>0.049</td><td>0.140</td><td></td><td colspan=2>0.058   0.599    0.101</td></tr><tr><td rowspan=4>Eleiciy</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=2>MSE↓MediumAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=2>0.500    0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500   0.500</td><td>0.500</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=3>0.123    0.349</td><td>0.261</td><td>0.148</td><td>0.347</td><td>0.522</td><td colspan=3>0.156  0.170</td><td>0.154   0.568</td><td>0.210</td></tr><tr><td rowspan=4></td><td rowspan=3 colspan=2>MAE↓MSE↓LowAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td>0.076</td><td>0.096</td><td>0.207</td><td>0.079</td><td colspan=3>0.086  0.076</td><td>0.094   0.072</td><td>0.096</td></tr><tr><td colspan=3>0.500   0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td colspan=3>0.500  0.500</td><td>0.500   0.500</td><td>0.500</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=4>0.409    0.508   0.684</td><td>0.442</td><td>0.891</td><td>0.412</td><td colspan=5>0.482  0.484   0.459   1.130   0.537</td></tr><tr><td></td><td colspan=2>MAE↓</td><td colspan=4>0.017    0.053   0.071</td><td>0.018</td><td>0.056</td><td>1.290</td><td colspan=5>0.025  0.019   0.027   0.035   0.025</td></tr><tr><td rowspan=11>Eleicity</td><td rowspan=2 colspan=2>MSE↓MediumAUC↑</td><td colspan=3>0.029    0.331</td><td>0.155</td><td>0.035</td><td>0.058</td><td>79.755</td><td>0.073</td><td>0.037</td><td colspan=3>0.093   0.155   0.065</td></tr><tr><td colspan=3>0.500    0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td colspan=2>0.500   0.500   0.500</td></tr><tr><td colspan=2>OVJE↓</td><td colspan=3>0.096    0.291</td><td>1.115</td><td>0.144</td><td>0.411</td><td>1.210</td><td>0.278</td><td>0.163</td><td></td><td colspan=2>0.136   0.468   0.744</td></tr><tr><td rowspan=2 colspan=2>MAE↓MSE↓</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=3>0.070    0.392</td><td>0.063</td><td>0.071</td><td>0.205</td><td>117.859</td><td>0.065</td><td>0.072</td><td></td><td colspan=2>0.070   0.064   0.066</td></tr><tr><td colspan=2>AUC↑</td><td colspan=3>0.500    0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td>0.500</td><td></td><td></td><td></td><td></td></tr><tr><td colspan=2>OVJE↓</td><td colspan=3>0.546    1.389</td><td>0.985</td><td colspan=2>0.865  1.143</td><td>2.162</td><td colspan=2>0.862  0.875</td><td colspan=3>0.977   0.666   0.962</td></tr><tr><td rowspan=3 colspan=2>MAE↓MSE↓NoAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=3>0.006    0.040</td><td rowspan=2>0.031</td><td rowspan=2 colspan=2>0.008  0.008</td><td rowspan=2>75.830</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=5>0.033  0.022   0.027   0.026   0.0190.017  0.007   0.012   0.010   0.006</td></tr><tr><td colspan=2>OVJE</td><td colspan=4>↓  0.114   0.329  0.999</td><td colspan=2>0.110  0.194</td><td>1.296</td><td colspan=5>0.492  0.206   0.121   0.408   0.230</td></tr></table>

Continued on next page

Table 7 – Continued from previous page

<table><tr><td colspan=13>Dataset Missing Ratio Metric Timeflies Crossformer DLinear FACTFEDformerMICNOLinear PatchTST TimeMixer WPMixer iTransformer</td></tr><tr><td colspan=13>Eleiciy            MAE↓  0.015    0.127   0.0840.029  0.181   1.822 0.034  0.031   0.037   0.025   0.033MSE↓0.0050.1450.0360.0260.07454.3680.0280.0270.0430.0170.029HighAUC↑0.5000.5000.5000.5000.5000.5000.5000.5000.5000.5000.500OVJE↓0.1770.9190.9710.5141.9332.4040.5400.4680.8150.2520.648</td></tr><tr><td rowspan=3 colspan=2>Hiet Ses            MAE↓MSE↓LowAUC↑OVJE</td><td rowspan=2 colspan=2>0.331   0.341   0.3660.532    0.518  0.562</td><td colspan=9>0.338  0.368  0.636 0.355  0.371  0.372   0.366   0.376</td></tr><tr><td colspan=9>0.537  0.556  0.994 0.572  0.588   0.581   0.581   0.593</td></tr><tr><td colspan=2>0.507    0.528  0.471↓  1.043   1.109  1.659</td><td colspan=9>0.573  0.547  0.514 0.399  0.528   0.507   0.510   0.5911.046 1.167  1.5071.089 1.113  1.104  1.302   1.141</td></tr><tr><td rowspan=4 colspan=2>ena We.            MAE↓MSE↓LowAUC↑OVJE</td><td colspan=2>0.308    0.329   0.361</td><td colspan=4>0.326  0.406  0.365</td><td colspan=5>0.328  0.322   0.314   0.321   0.330</td></tr><tr><td colspan=2>0.309    0.295   0.349</td><td colspan=4>0.332  0.417  0.353</td><td colspan=5>0.337  0.327   0.316  0.333   0.336</td></tr><tr><td colspan=2>0.500    0.500  0.500</td><td colspan=4>0.500  0.500  0.500</td><td colspan=5>0.500  0.500   0.500  0.500   0.500</td></tr><tr><td colspan=2>↓  0.615    0.872   1.116</td><td colspan=4>0.662  1.205  0.809</td><td colspan=5>0.663  0.694   0.611   1.258   0.879</td></tr><tr><td rowspan=3>ena Wea.</td><td rowspan=2>MAE↓MSE↓LowAUC↑</td><td colspan=2>0.380    0.488  0.416</td><td colspan=4>0.407  0.544  1.526</td><td colspan=5>0.385  0.374   0.398   0.386   0.4160.389  0.383   0.405  0.386   0.429</td></tr><tr><td>0.500</td><td>0.500   0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500</td><td colspan=2>0.500  0.500</td><td colspan=3>0.500  0.500   0.500</td></tr><tr><td>OVJE</td><td>↓  0.770</td><td>1.212   1.573</td><td>1.269</td><td>1.728</td><td></td><td>1.590</td><td colspan=2>0.788  0.760</td><td colspan=3>1.214   1.473   1.356</td></tr><tr><td rowspan=3></td><td>MAE↓</td><td colspan=2>0.457    0.494   0.469</td><td>0.503</td><td>0.500</td><td colspan=2>1.962</td><td colspan=2>0.470  0.533</td><td colspan=3>0.520   0.468   0.467</td></tr><tr><td rowspan=2>MSE↓HighAUC↑</td><td colspan=2>0.551    0.636   0.586</td><td>0.702</td><td>0.670</td><td colspan=2>5.292</td><td colspan=2>0.608  0.748</td><td colspan=3>0.642   0.596   0.696</td></tr><tr><td>0.997</td><td>0.468  0.546</td><td>0.860</td><td>0.669</td><td></td><td>0.601</td><td>0.823</td><td>0.703</td><td colspan=2>0.515</td><td>0.663   0.605</td></tr><tr><td></td><td>OVJE↓</td><td>0.424</td><td>0.873   0.875</td><td>0.762</td><td>0.726</td><td></td><td>0.787</td><td>0.713</td><td>0.770</td><td colspan=2>0.875</td><td>1.149   0.787</td></tr><tr><td rowspan=3></td><td>MAE↓</td><td>0.435</td><td>0.450   0.450</td><td>0.448</td><td>0.458</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>MSE↓Medium    AUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>OVJE↓</td><td>0.822</td><td>1.046  1.235</td><td>0.905</td><td>1.066</td><td></td><td>1.690</td><td>1.016</td><td>0.972</td><td colspan=2>0.946</td><td>0.995   1.095</td></tr><tr><td rowspan=6></td><td rowspan=3>MAE↓MSE↓LowAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>1.367</td><td>1.446   1.461</td><td>1.474</td><td>1.540</td><td></td><td>5.897</td><td>1.447</td><td>1.452</td><td colspan=2>1.442</td><td>1.430   1.513</td></tr><tr><td>0.420</td><td>0.342   0.490</td><td>0.612</td><td>0.470</td><td></td><td>0.473</td><td>0.552</td><td>0.450</td><td colspan=2>0.588</td><td>0.460   0.455</td></tr><tr><td>OVJE↓</td><td>0.759</td><td>0.935   1.348</td><td>0.814</td><td>0.905</td><td></td><td>1.718</td><td>0.785</td><td>0.865</td><td colspan=2>0.806</td><td>1.035   0.910</td></tr><tr><td>MAE↓MSE↓</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>AUC↑</td><td>0.500</td><td>0.500  0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td colspan=2>0.500</td><td>0.500   0.500</td></tr><tr><td></td><td>OVJE</td><td>↓  1.065</td><td>1.910   1.587</td><td>1.604</td><td>1.783</td><td></td><td>2.467</td><td>1.622</td><td>1.604</td><td colspan=2>1.721</td><td>1.249   1.809</td></tr><tr><td></td><td>MAE↓</td><td>0.612</td><td>0.631   0.667</td><td>0.679</td><td>0.646</td><td></td><td>0.688</td><td>0.660</td><td>0.682</td><td colspan=2>0.779</td><td>0.695   0.686</td></tr><tr><td rowspan=3></td><td rowspan=2>MSE↓HighAUC↑</td><td>2.578</td><td>2.629   2.791</td><td>2.769</td><td>2.749</td><td></td><td>2.815</td><td>2.754</td><td>2.850</td><td colspan=2>3.158</td><td>2.804   2.768</td></tr><tr><td>0.958</td><td>0.891   0.906</td><td>0.933</td><td>0.815</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>OVJE↓</td><td>0.533</td><td>0.880   0.958</td><td>0.547</td><td>0.798</td><td></td><td>0.535</td><td>0.545</td><td>0.556</td><td></td><td>0.550</td><td>0.915   0.742</td></tr><tr><td rowspan=3>KDD CuP</td><td>MAE↓MSE↓</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>MediumAUC↑</td><td>0.576</td><td>0.564  0.503</td><td>0.626</td><td>0.506</td><td></td><td>0.537</td><td>0.540</td><td>0.556</td><td colspan=2>0.563</td><td>0.482   0.567</td></tr><tr><td>OVJE↓</td><td>1.069</td><td>1.138   1.142</td><td>1.072</td><td>1.116</td><td></td><td>1.137</td><td>1.085</td><td>1.083</td><td colspan=2>1.081</td><td>1.390   1.128</td></tr><tr><td rowspan=4></td><td rowspan=3>MAE↓Low      MSE↓AUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>0.709</td><td>0.721   0.704</td><td>0.716</td><td>0.737</td><td></td><td>0.754</td><td>0.713</td><td>0.720</td><td colspan=2>0.790</td><td>0.732   0.740</td></tr><tr><td>0.566</td><td>0.502   0.545</td><td>0.481</td><td>0.451</td><td></td><td>0.490</td><td>0.524</td><td>0.540</td><td colspan=2>0.495</td><td>0.556   0.498</td></tr><tr><td>OVJE</td><td>↓  1.050</td><td>1.141   1.156</td><td>1.069</td><td>1.112</td><td></td><td>1.087</td><td>1.080</td><td>1.134</td><td colspan=2>1.077</td><td>1.492   1.192</td></tr><tr><td rowspan=7>Resant</td><td>MAE↓</td><td>0.466</td><td>0.546  0.577</td><td>0.502</td><td>0.559</td><td></td><td>1.406</td><td>0.518</td><td>0.495</td><td colspan=2>0.515</td><td>0.516   0.507</td></tr><tr><td>MSE↓</td><td>0.460</td><td>0.581   0.758</td><td>0.532</td><td>0.592</td><td></td><td>3.061</td><td>0.606</td><td>0.502</td><td colspan=2>0.557</td><td>0.592   0.539</td></tr><tr><td>AUC↑</td><td>0.696</td><td>0.444   0.552</td><td>0.608</td><td>0.492</td><td></td><td>0.623</td><td>0.668</td><td>0.639</td><td colspan=2>0.581</td><td>0.517</td></tr><tr><td>OVJE↓</td><td>1.049</td><td>1.331   1.378</td><td>1.280</td><td>1.389</td><td></td><td>1.514</td><td>1.257</td><td>1.241</td><td colspan=2>1.326</td><td>1.318</td></tr><tr><td rowspan=2>MAE↓MSE↓MediumAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>0.916</td><td>0.886  0.603</td><td>0.909</td><td>0.891</td><td></td><td>0.903</td><td>0.904</td><td>0.895</td><td colspan=2>0.897</td><td>0.884</td></tr><tr><td>OVJE↓</td><td>0.843</td><td>1.026   1.278</td><td>0.876</td><td>0.894</td><td></td><td>0.955</td><td>0.886</td><td>0.969</td><td colspan=2>0.886</td><td>0.982</td></tr><tr><td rowspan=7>Resrant</td><td rowspan=2>MAE↓MSE↓LowAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>0.795</td><td>0.725   0.617</td><td>0.770</td><td>0.756</td><td></td><td>0.762</td><td>0.772</td><td>0.708</td><td colspan=2>0.637</td><td>0.776   0.698</td></tr><tr><td>OVJE↓</td><td>0.987</td><td>1.054   1.446</td><td>0.963</td><td>0.990</td><td></td><td>1.301</td><td>0.973</td><td>1.016</td><td colspan=2>0.977</td><td>1.346   1.034</td></tr><tr><td rowspan=2>MAE↓MSE↓No</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>0.451</td><td>0.728   0.804</td><td>0.492</td><td>0.775</td><td></td><td>6.032</td><td>0.585</td><td>0.562</td><td colspan=2>1.199</td><td>0.563   0.594</td></tr><tr><td>AUC↑</td><td>0.500</td><td>0.500  0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td colspan=2>0.500</td><td>0.500   0.500</td></tr><tr><td>OVJE</td><td>↓  1.082</td><td>1.691   2.049</td><td>1.655</td><td>1.600</td><td></td><td>1.487</td><td>1.733</td><td>1.651</td><td colspan=2>2.005</td><td>1.721    1.709</td></tr><tr><td></td><td>MAE↓</td><td>0.302</td><td>0.362  0.359</td><td>0.305</td><td>0.463</td><td></td><td>3.358</td><td colspan=2>0.337  0.319</td><td colspan=2>0.317</td><td>0.306   0.319</td></tr><tr><td rowspan=2></td><td rowspan=2>MSE↓Medium    AUC↑</td><td>0.283</td><td>0.328  0.315</td><td>0.298</td><td>0.445</td><td></td><td>12.191</td><td>0.299</td><td>0.321</td><td colspan=2>0.299</td><td>0.300   0.300</td></tr><tr><td>0.500</td><td>0.500  0.500</td><td>0.500</td><td>0.500</td><td></td><td>0.500</td><td>0.500</td><td>0.500</td><td colspan=2>0.500</td><td>0.500   0.500</td></tr><tr><td rowspan=8>TLem.  aen</td><td>OVJE↓</td><td>0.827</td><td>0.986   1.417</td><td>1.095</td><td>1.278</td><td></td><td>2.364</td><td>1.189</td><td>0.763</td><td colspan=2>1.250</td><td>1.308   1.314</td></tr><tr><td rowspan=3>MAE↓MSE↓LowAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td>0.805   0.747</td><td>0.809</td><td>0.828</td><td></td><td>0.799</td><td>0.775</td><td>0.783</td><td colspan=2>0.882</td><td>0.775   0.809</td></tr><tr><td>0.674</td><td>0.362   0.353</td><td>0.540</td><td>0.468</td><td></td><td>0.492</td><td>0.422</td><td>0.667</td><td colspan=2>0.455</td><td>0.457   0.544</td></tr><tr><td>OVJE↓</td><td>0.798</td><td>0.853   0.972</td><td>0.778</td><td>0.911</td><td></td><td>0.848</td><td>0.821</td><td>0.920</td><td colspan=2>0.875</td><td>1.213   0.881</td></tr><tr><td rowspan=3>MAE↓MSE↓NoAUC↑</td><td>0.260</td><td>0.264   0.280</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.570</td><td colspan=2>0.560</td><td>0.560   0.566</td></tr><tr><td>0.500</td><td>0.500  0.500</td><td>0.500</td><td>0.500</td><td colspan=2>0.500</td><td colspan=2>0.500  0.500</td><td colspan=2>0.500</td><td>0.500   0.500</td></tr><tr><td></td><td>OVJE</td><td>↓  0.485</td><td>0.490  0.796</td><td>0.490</td><td>0.692</td><td colspan=2>0.518</td><td colspan=2>0.494  0.492</td><td colspan=3>0.509   0.910   0.550</td></tr><tr><td rowspan=7>eB</td><td>MAE↓</td><td>0.431</td><td>0.460  0.497</td><td>0.464</td><td>0.559</td><td colspan=2>0.658</td><td colspan=2>0.468  0.483</td><td colspan=3>0.559   0.471   0.509</td></tr><tr><td rowspan=2>MSE↓High      AUC↑</td><td>0.606</td><td>0.620   0.656</td><td>0.624</td><td>0.749</td><td colspan=2>1.120</td><td colspan=2>0.612  0.638</td><td colspan=2>0.818</td><td>0.618   0.681</td></tr><tr><td>0.822</td><td>0.675   0.674</td><td>0.591</td><td>0.476</td><td colspan=2>0.684</td><td colspan=2>0.555  0.524</td><td colspan=2>0.720</td><td>0.525   0.565</td></tr><tr><td>OVJE↓</td><td>0.764</td><td>0.915  0.979</td><td>0.915</td><td>0.958</td><td colspan=2>1.041</td><td colspan=2>0.959  0.953</td><td colspan=3>0.854  0.936   0.943</td></tr><tr><td>MAE↓MSE↓</td><td>0.2250.233</td><td>0.232   0.2530.247   0.254</td><td>0.2540.246</td><td colspan=3>0.325  0.3660.311   0.640</td><td colspan=2>0.230  0.2300.233  0.237</td><td colspan=3>0.239   0.228   0.2370.239   0.244   0.240</td></tr><tr><td>Low      AUC↑</td><td>0.500</td><td>0.500   0.500</td><td>0.500</td><td>0.500</td><td colspan=2>0.500</td><td colspan=2>0.500  0.500</td><td colspan=3>0.500   0.500   0.500</td></tr><tr><td>OVJE↓</td><td>0.774</td><td>0.829   1.159</td><td>0.826</td><td>1.093</td><td colspan=2>1.227</td><td colspan=2>0.774  0.800</td><td colspan=3>0.824   1.503   0.824</td></tr></table>

Continued on next page

Table 7 – Continued from previous page

<table><tr><td colspan=13>Dataset Missing Ratio Metric Timeflies Crossformer DLinearFACT FEDformerMICNOLinear PatchTST TimeMixer WPMixer iTransformer</td></tr><tr><td colspan=13>o&quot;N            MAE↓  0.382    0.398  0.500 0.427  0.531  0.532 0.428  0.511   4.017   0.466   0.432MSE↓0.2990.2980.4100.3420.6060.5130.3290.41734.5710.3850.338HighAUC↑0.7560.6150.6570.7100.6030.6780.6870.6980.6800.5880.615OVJE↓0.8110.9140.9630.9490.8911.5660.9750.9642.8520.9610.909</td></tr><tr><td rowspan=5 colspan=3>oAI            MAE↓MSE↓HighAUC↑OVJE↓</td><td rowspan=2 colspan=3>0.309    0.325  0.3740.337    0.338   0.345</td><td colspan=4>0.335  0.518  0.505</td><td rowspan=2 colspan=3>0.372  0.330   0.341   0.360   0.5100.357  0.341   0.343  0.356   0.466</td></tr><tr><td colspan=4>0.336  0.453  0.594</td></tr><tr><td rowspan=3 colspan=3>0.728   0.559  0.4291.135    1.266   1.312</td><td colspan=4>0.463  0.562  0.647</td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=4>1.339  1.395  1.863</td><td></td><td></td><td></td></tr><tr><td colspan=3>0.493 0.433  0.654  0.479   0.5261.450  1.453   1.671   1.195   1.376</td></tr><tr><td rowspan=3 colspan=3>~oY            MAE↓MSE↓MediumAUC↑OVJE↓</td><td colspan=3>0.394    0.432   0.422</td><td colspan=4>0.439  0.482  0.467</td><td colspan=3>0.428  0.429  0.421   0.428   0.4470.604  0.638  0.609  0.619   0.624</td></tr><tr><td colspan=3>0.918    0.566  0.467</td><td colspan=4>0.874 0.687  0.899</td><td colspan=3>0.713  0.747  0.879  0.555</td></tr><tr><td colspan=3>0.911    1.408   1.314</td><td colspan=4>1.104  1.228  0.864</td><td colspan=3>1.442  1.108  0.848   1.108</td></tr><tr><td rowspan=3 colspan=3>eoBB            MAE↓MSE↓MediumAUC↑OVJE↓</td><td colspan=3>0.323    0.345  0.347</td><td colspan=4>0.323  0.326  0.448</td><td colspan=3>0.318  0.338   0.348  0.323   0.3440.299  0.321   0.321   0.305   0.320</td></tr><tr><td colspan=3>0.761    0.518   0.524</td><td colspan=4>0.531  0.614  0.721</td><td colspan=3>0.616  0.608   0.661   0.500   0.531</td></tr><tr><td colspan=3>1.504    1.835  1.836</td><td colspan=4>1.620  1.609  1.749</td><td colspan=3>1.666  1.521   1.548  1.679   1.784</td></tr><tr><td rowspan=4 colspan=3>eEC-NR            MAE↓LowMSE↓AUC↑OVJE</td><td colspan=3>0.550    0.581   0.621</td><td colspan=7>0.557  0.576  0.719 0.563  0.586   0.595  0.551   0.562</td></tr><tr><td colspan=3>0.911    0.925   0.929</td><td colspan=7>0.920  0.948  1.212 0.916  0.974   0.936  0.925   0.906</td></tr><tr><td colspan=3>0.866    0.562   0.715</td><td colspan=2>0.822  0.639</td><td colspan=2>0.860</td><td colspan=3>0.824  0.782   0.760  0.396   0.767</td></tr><tr><td colspan=3>↓  1.331    1.519   1.987</td><td colspan=2>1.365  1.517</td><td colspan=2>1.532</td><td colspan=3>1.367  1.344   1.453  1.764   1.493</td></tr><tr><td rowspan=4 colspan=3>MAE↓MSE↓MediumAUC↑OVJE↓</td><td colspan=3>0.487    0.489   0.496</td><td colspan=2>0.493  0.495</td><td colspan=2>0.682</td><td colspan=3>0.489  0.539   0.670   0.496   0.516</td></tr><tr><td colspan=3>3.235    3.235   3.235</td><td colspan=2>3.240  3.220</td><td colspan=2>3.532</td><td colspan=3>3.236  3.281   3.308   3.259   3.275</td></tr><tr><td>0.767</td><td colspan=2>0.483  0.479</td><td colspan=2>0.544  0.631</td><td colspan=2>0.707</td><td>0.702</td><td>0.686</td><td>0.601  0.508   0.503</td></tr><tr><td>1.573</td><td colspan=2>1.915   1.966</td><td colspan=2>1.751   1.821</td><td colspan=2>1.843</td><td>1.707</td><td>1.612</td><td>1.852   1.913   1.718</td></tr><tr><td rowspan=3 colspan=3>MAE↓MSE↓LowAUC↑</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=3>1.171    1.175   1.155</td><td colspan=2>1.172  1.264</td><td colspan=2>1.346</td><td colspan=2>1.170  1.229</td><td>1.364  1.174   1.163</td></tr><tr><td colspan=3>0.662    0.502   0.458</td><td colspan=2>0.517  0.583</td><td colspan=2>0.891</td><td colspan=2>0.589  0.634</td><td>0.569  0.353   0.605</td></tr><tr><td colspan=3>OVJE↓</td><td>1.329</td><td colspan=2>1.357   1.742</td><td colspan=2>1.243  1.642</td><td colspan=2>1.211</td><td colspan=2>1.229  1.284</td><td>1.462   1.899   1.408</td></tr><tr><td colspan=3>MAE↓</td><td>0.002</td><td colspan=2>0.223  0.228</td><td colspan=2>0.247  0.255</td><td colspan=2>0.167</td><td colspan=2>0.245  0.233</td><td>0.188  0.240   0.241</td></tr><tr><td rowspan=7 colspan=3>Medium   MSE↓eco−N            AUC↑OVJE↓MAE↓MSE↓LowAUC↑OVJE</td><td>0.0004</td><td colspan=2>0.051   0.053</td><td colspan=2>0.061  0.070</td><td colspan=2>0.038</td><td colspan=2>0.060  0.055</td><td>0.039  0.058   0.059</td></tr><tr><td>0.560</td><td colspan=2>0.477   0.542</td><td colspan=2>0.462  0.505</td><td colspan=2>0.646</td><td colspan=2>0.482  0.526</td><td>0.472  0.676   0.517</td></tr><tr><td>0.404</td><td colspan=2>1.704   1.626</td><td colspan=2>1.933  1.752</td><td colspan=2>1.911</td><td colspan=2>3.012  2.230</td><td>2.885  0.757   1.649</td></tr><tr><td>0.071</td><td colspan=2>0.070   0.090</td><td colspan=2>0.077  0.100</td><td></td><td>0.092</td><td colspan=2>0.075  0.075</td><td>0.075   0.081</td></tr><tr><td>0.158</td><td colspan=2>0.158   0.161</td><td colspan=2>0.159  0.167</td><td></td><td>0.161</td><td colspan=2>0.158  0.158</td><td>0.159   0.160</td></tr><tr><td colspan=3>0.764    0.510  0.668</td><td colspan=2>0.693  0.618</td><td></td><td>0.499</td><td colspan=2>0.646  0.730</td><td>0.222   0.401</td></tr><tr><td colspan=3>↓  0.573   0.596  0.825</td><td colspan=2>0.605 0.749</td><td colspan=2>0.839</td><td colspan=2>0.607  0.622</td><td>0.609   1.310   0.662</td></tr><tr><td rowspan=3 colspan=3>eomm−p            MAE↓MSE↓LowAUC↑OVJE</td><td>0.438</td><td colspan=2>0.440  0.453</td><td colspan=2>0.456  0.473</td><td colspan=2>0.499</td><td colspan=2>0.444  0.470</td><td>0.453  0.445   0.460</td></tr><tr><td>0.975</td><td colspan=2>0.983  0.986</td><td colspan=2>1.030  1.104</td><td colspan=2>1.038</td><td colspan=2>1.001  0.978</td><td>1.025  0.981    1.030</td></tr><tr><td>↓  1.167</td><td colspan=2>1.295   1.635</td><td>1.231</td><td>1.507</td><td colspan=2>1.452</td><td colspan=2>1.150  1.196</td><td>1.248   1.861   1.376</td></tr><tr><td rowspan=4 colspan=3>~o            MAE↓MediumMSE↓AUC↑OVJE↓</td><td>0.346</td><td colspan=2>0.417   0.364</td><td colspan=2>0.441  0.522</td><td colspan=2>0.399</td><td colspan=2>0.363  0.358</td><td>0.418  0.338   0.436</td></tr><tr><td>0.573</td><td colspan=2>0.729  0.634</td><td colspan=2>0.701  0.979</td><td colspan=2>0.586</td><td colspan=2>0.595  0.595</td><td>0.663  0.584   0.697</td></tr><tr><td>0.500</td><td colspan=2>0.500  0.500</td><td colspan=2>0.500  0.500</td><td colspan=2>0.500</td><td colspan=2>0.500  0.500</td><td>0.500  0.500   0.500</td></tr><tr><td>1.030</td><td colspan=2>1.377  1.560</td><td colspan=2>1.371  1.956</td><td colspan=2>1.160</td><td colspan=2>1.241  1.293</td><td>1.370   1.616   1.482</td></tr><tr><td rowspan=3 colspan=3>MAE↓MSE↓Low      AUC↑</td><td>0.443</td><td colspan=2>0.488  0.469</td><td colspan=2>0.453  0.532</td><td colspan=2>0.492</td><td colspan=2>0.451  0.492</td><td>0.474  0.447   0.455</td></tr><tr><td>0.378</td><td colspan=2>0.437  0.401</td><td colspan=2>0.398 0.491</td><td colspan=2>0.448</td><td colspan=2>0.383  0.437</td><td>0.415  0.387   0.393</td></tr><tr><td>0.500</td><td>0.500</td><td>0.500</td><td colspan=2>0.500  0.500</td><td colspan=2>0.500</td><td colspan=2>0.500  0.500</td><td>0.500  0.500   0.500</td></tr><tr><td colspan=3>OVJE↓</td><td>0.979</td><td>1.085</td><td>1.646</td><td colspan=2>0.956  1.347</td><td colspan=2>0.975</td><td colspan=2>0.981  1.029</td><td>0.978   1.727   1.368</td></tr><tr><td colspan=3>MAE↓</td><td>0.320</td><td colspan=2>0.318  0.332</td><td colspan=2>0.320  0.524</td><td colspan=2>0.500</td><td colspan=2>0.341  0.380</td><td>1.819   0.341   0.417</td></tr><tr><td rowspan=2 colspan=3>MSE↓High</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>AUC</td><td>0.603</td><td>0.494</td><td>0.480</td><td colspan=2>0.505  0.551</td><td></td><td>0.589</td><td>0.518</td><td>0.522</td><td>0.528  0.504   0.501</td></tr><tr><td rowspan=3 colspan=3>EMM3E            MAE↓MSE↓MediumAUC↑</td><td colspan=2>OVJE</td><td>1.273</td><td>1.304</td><td>1.348</td><td>1.329</td><td>1.662</td><td></td><td>1.803</td><td>1.384</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.502   0.498   0.5120.740  0.739   0.755</td></tr><tr><td>0.831</td><td>0.486</td><td>0.689</td><td>0.508</td><td>0.616</td><td colspan=2>0.795</td><td>0.834</td><td>0.769</td><td>0.614  0.364   0.582</td></tr><tr><td colspan=3>OVJE↓</td><td>1.425</td><td colspan=2>1.810   1.947</td><td colspan=2>1.451  1.952</td><td colspan=2>1.454</td><td>1.460</td><td>1.746</td><td>1.477   2.019   1.746</td></tr><tr><td rowspan=6 colspan=3>MAE↓MSE↓oa Medium    AUC↑OVJE↓MAE↓MSE↓Low      AUC↑</td><td>0.324</td><td colspan=2>0.420   0.442</td><td colspan=2>0.401  0.466</td><td colspan=2>0.494</td><td colspan=2>0.393  0.371</td><td>0.394   0.378   0.398</td></tr><tr><td>0.953</td><td colspan=2>1.011   0.995</td><td colspan=2>1.007  1.069</td><td colspan=2>1.050</td><td colspan=2>0.978  0.967</td><td>0.992  0.967   1.018</td></tr><tr><td>0.799</td><td colspan=2>0.579   0.589</td><td colspan=2>0.361  0.595</td><td colspan=2>0.672</td><td colspan=2>0.340  0.386</td><td>0.514  0.528   0.428</td></tr><tr><td>1.030</td><td colspan=2>1.448   1.411</td><td colspan=2>3.532  1.643</td><td colspan=2>1.639</td><td colspan=2>3.519  2.571</td><td>2.320   1.121    1.418</td></tr><tr><td>1.477</td><td colspan=2>1.488   1.506</td><td colspan=2>1.514  1.572</td><td colspan=2>1.571</td><td colspan=2>1.505  1.504</td><td>1.530   1.490   1.568</td></tr><tr><td colspan=3>0.684    0.412   0.453</td><td colspan=4>0.491  0.575  0.764</td><td colspan=2>0.609  0.795</td><td>0.690  0.377   0.314</td></tr><tr><td colspan=3>OVJE↓</td><td colspan=3>0.814    0.829   1.210</td><td colspan=2>0.876  1.282</td><td colspan=2>1.071</td><td colspan=3>0.862  0.865   0.865   1.546   0.963</td></tr><tr><td colspan=3>MAE↓</td><td colspan=3>0.173    0.190  0.182</td><td colspan=2>0.184  0.229</td><td colspan=2>0.354</td><td colspan=3>0.178  0.179   0.184  0.170   0.182</td></tr><tr><td rowspan=3 colspan=3>om&quot;P            MSE↓MediumAUC↑OVJE</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=3>0.804    0.638  0.763</td><td colspan=2>0.716  0.568</td><td colspan=2>0.714</td><td colspan=2>0.685  0.690</td><td>0.678  0.448   0.789</td></tr><tr><td colspan=3>↓  0.996    1.161   1.212</td><td colspan=2>1.110  1.539</td><td colspan=2>1.826</td><td colspan=3>1.130  1.153   1.183   1.498   1.137</td></tr><tr><td rowspan=3 colspan=3>MAE↓Medium    MSE↓AUC↑OVJE</td><td colspan=3>0.026    1.021  0.895</td><td colspan=2>0.694  0.638</td><td colspan=2>1.279</td><td colspan=3>0.783  0.968   0.875   0.828   0.777</td></tr><tr><td colspan=3>0.482    0.431   0.436</td><td colspan=2>0.430  0.486</td><td colspan=2>0.559</td><td colspan=3>0.591  0.435   0.440  0.492   0.545</td></tr><tr><td colspan=3>↓  2.596    2.609   1.176</td><td colspan=4>0.936  0.713  3.512</td><td colspan=3>5.435  2.926   4.763   0.755   2.179</td></tr><tr><td rowspan=2 colspan=3>MAE↓Medium    MSE↓AUC↑</td><td colspan=3>0.115    0.119   0.190</td><td colspan=7>0.148  0.137  0.175 0.147  0.153   0.129   0.142   0.152</td></tr><tr><td colspan=3>0.054    0.057   0.068</td><td colspan=2>0.055  0.060</td><td colspan=5>0.059 0.056  0.061   0.057   0.057   0.056</td></tr><tr><td colspan=3>OVJE</td><td colspan=3>↓  0.866    0.957   1.236</td><td colspan=2>0.991  0.964</td><td colspan=5>0.944 0.960  1.066   0.930   1.022    1.132</td></tr></table>

## B.2 Full Value Prediction Results

Table 8 presents dataset-level forecasting performance in the absence of the classification head, with MAE and MSE aggregated via the arithmetic mean. **Timeflies** consistently achieves state-of-the-art or competitive results across all regimes. Notably, the catastrophic failure of baseline models on ecom\_NG and ecom\_VN (Medium) persists in this isolated forecasting setting. This recurrence indicates that the value-only architecture contributes to these results, independently of the auxiliary classification objective; it does not imply uniform robustness to arbitrary observation shifts.

Table 8: Value Prediction Results. Abbreviations: BB-FS = Bitbrains Fast Storage, BB-rnd = Bitbrains Random, Hier. Sales = Hierarchical Sales, Jena Wea. = Jena Weather, Temp. Rain = Temperature Rain. Datasets with the same name appearing in multiple row groups differ in sampling frequency.

| Dataset Frequency Missing Ratio Metric | Timeflies | Crossforme | r DLinear FACT F | EDforme | r MICN | OLinear | PatchTST | TimeMixer | WPMixer i | Transformer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAE↓ | 0.100 | 0.288 | 0.183 0.097 | 0.158 | 0.206 | 0.100 | 0.102 | 0.102 | 0.096 | 0.098 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.700 | 3.165 | 1.082 0.720 | 0.751 | 1.156 | 0.734 | 0.741 | 0.725 | 0.729 | 0.731 |
| MAE↓ | 0.535 | 0.563 | 0.619 0.561 | 0.664 | 0.607 | 0.574 | 0.574 | 0.663 | 0.601 | 0.602 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.611 | 0.705 | 0.650 0.731 | 0.754 | 0.830 | 0.699 | 0.777 | 0.951 | 0.872 | 0.847 |
| BB-FS 5T |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.128 | 0.138 | 0.143 0.137 | 0.227 | 0.160 | 0.141 | 0.139 | 0.131 | 0.147 | 0.138 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.281 | 0.323 | 0.245 0.295 | 0.308 | 0.339 | 0.292 | 0.277 | 0.263 | 0.322 | 0.300 |
| MAE↓ | 0.077 | 0.087 | 0.082 0.082 | 0.129 | 0.088 | 0.082 | 0.079 | 0.081 | 0.081 | 0.083 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.060 | 0.075 | 0.063 0.058 | 0.108 | 0.071 | 0.063 | 0.065 | 0.057 | 0.064 | 0.059 |
| MAE↓ | 0.100 | 0.406 | 0.340 0.149 | 0.337 | 0.864 | 0.095 | 0.124 | 0.129 | 0.152 | 0.199 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.675 | 3.189 | 2.077 0.825 | 1.927 | 2.864 | 0.683 | 0.714 | 0.738 | 0.837 | 1.096 |
| MAE↓ | 0.636 | 0.634 | 0.584 0.689 | 0.644 | 1.647 | 0.583 | 0.734 | 0.682 | 0.743 | 0.658 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.844 | 0.768 | 0.630 1.021 | 0.730 | 4.246 | 0.688 | 1.263 | 0.990 | 1.157 | 0.927 |
| BB-FS 1H |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.966 | 1.105 | 1.002 0.947 | 1.100 | 4.165 | 0.931 | 0.940 | 0.953 | 0.943 | 0.956 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 17.631 | 17.898 | 18.183 17.985 | 17.881 | 32.882 | 17.883 | 18.104 | 17.813 | 17.574 | 18.100 |
| MAE↓ | 0.167 | 0.283 | 0.236 0.145 | 0.293 | 0.286 | 0.164 | 0.218 | 0.151 | 0.167 | 0.163 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.270 | 1.034 | 0.547 0.255 | 0.748 | 0.523 | 0.293 | 0.580 | 0.275 | 0.312 | 0.275 |
| MAE↓ | 0.428 | 0.418 | 0.535 0.430 | 0.524 | 0.555 | 0.403 | 0.533 | 0.463 | 0.452 | 0.387 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 7.813 | 7.832 | 8.077 9.025 | 8.019 | 8.060 | 8.529 | 10.642 | 8.686 | 8.677 | 8.147 |
| MAE↓ | 0.167 | 0.213 | 0.189 0.175 | 0.200 | 0.453 | 0.175 | 0.179 | 0.170 | 0.161 | 0.177 |
| BB-rnd 5T Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.149 | 0.168 | 0.159 0.157 | 0.163 | 0.394 | 0.154 | 0.164 | 0.155 | 0.151 | 0.158 |
| MAE↓ | 0.185 | 0.185 | 0.198 0.213 | 0.248 | 0.193 | 0.200 | 0.192 | 0.233 | 0.242 | 0.213 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.499 | 0.594 | 0.470 0.681 | 0.512 | 0.537 | 0.561 | 0.512 | 0.905 | 0.922 | 0.734 |
| MAE↓ | 0.626 | 0.740 | 0.771 0.890 | 0.743 | 2.759 | 0.590 | 0.736 | 0.774 | 0.699 | 0.664 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 6.346 | 6.623 | 6.712 6.984 | 6.547 | 16.075 | 6.398 | 6.667 | 6.708 | 6.657 | 6.375 |
| MAE↓ | 0.152 | 0.347 | 0.148 0.184 | 0.393 | 3.542 | 0.143 | 0.203 | 0.223 | 0.142 | 0.231 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.085 | 0.202 | 0.085 0.114 | 0.258 | 19.916 | 0.088 | 0.124 | 0.130 | 0.086 | 0.152 |
| BB-rnd 1H |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.211 | 0.215 | 0.251 0.250 | 0.252 | 0.322 | 0.223 | 0.267 | 0.258 | 0.243 | 0.248 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.548 | 0.456 | 0.589 0.659 | 0.535 | 0.622 | 0.530 | 0.715 | 0.651 | 0.624 | 0.599 |
| MAE↓ | 0.080 | 0.134 | 0.107 0.091 | 0.158 | 1.321 | 0.093 | 0.082 | 0.096 | 0.083 | 0.097 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.046 | 0.081 | 0.055 0.054 | 0.087 | 7.745 | 0.053 | 0.046 | 0.057 | 0.046 | 0.057 |
| MAE↓ | 0.357 | 0.450 | 0.493 0.367 | 0.426 | 0.519 | 0.369 | 0.438 | 0.486 | 0.393 | 0.357 |
| Car Parts 1M No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.666 | 0.660 | 0.707 0.667 | 0.683 | 0.722 | 0.658 | 0.678 | 0.851 | 0.657 | 0.687 |
| MAE↓ | 0.021 | 0.039 | 0.058 0.020 | 0.087 | 0.827 | 0.020 | 0.023 | 0.021 | 0.022 | 0.020 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.015 | 0.017 | 0.024 0.015 | 0.037 | 31.692 | 0.016 | 0.020 | 0.017 | 0.018 | 0.014 |
| MAE↓ | 0.018 | 0.029 | 0.038 0.017 | 0.086 | 0.236 | 0.029 | 0.025 | 0.020 | 0.027 | 0.022 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.020 | 0.066 | 0.141 0.019 | 0.245 | 1.817 | 0.107 | 0.056 | 0.030 | 0.093 | 0.047 |
| Electricity 1D |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.245 | 0.333 | 0.319 0.303 | 0.407 | 6.578 | 0.308 | 0.282 | 0.328 | 0.300 | 0.323 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.105 | 0.165 | 0.146 0.136 | 0.258 | 131.788 | 0.140 | 0.125 | 0.156 | 0.136 | 0.152 |
| MAE↓ | 0.024 | 0.034 | 0.034 0.023 | 0.046 | 0.218 | 0.026 | 0.024 | 0.024 | 0.026 | 0.023 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.008 | 0.015 | 0.018 0.009 | 0.022 | 0.553 | 0.013 | 0.010 | 0.010 | 0.012 | 0.009 |
| MAE↓ | 0.022 | 0.029 | 0.027 0.022 | 0.047 | 0.032 | 0.023 | 0.024 | 0.023 | 0.024 | 0.023 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.020 | 0.022 | 0.025 0.022 | 0.028 | 0.029 | 0.024 | 0.021 | 0.021 | 0.024 | 0.020 |
| MAE↓ | 0.018 | 0.020 | 0.017 0.021 | 0.040 | 0.030 | 0.021 | 0.020 | 0.028 | 0.029 | 0.016 |
| Electricity 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.032 | 0.038 | 0.036 0.059 | 0.060 | 0.041 | 0.042 | 0.035 | 0.055 | 0.049 | 0.023 |
| MAE↓ | 0.191 | 0.229 | 0.190 0.209 | 0.330 | 0.428 | 0.218 | 0.196 | 0.210 | 0.185 | 0.224 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.074 | 0.108 | 0.078 0.091 | 0.187 | 0.393 | 0.085 | 0.075 | 0.092 | 0.077 | 0.098 |
| MAE↓ | 0.017 | 0.226 | 0.084 0.028 | 0.178 | 1.675 | 0.029 | 0.032 | 0.037 | 0.027 | 0.032 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.009 | 0.253 | 0.037 0.024 | 0.071 | 53.552 | 0.021 | 0.026 | 0.041 | 0.017 | 0.029 |
| MAE↓ | 0.015 | 0.073 | 0.069 0.021 | 0.082 | 1.857 | 0.019 | 0.025 | 0.027 | 0.034 | 0.022 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.018 | 0.484 | 0.144 0.047 | 0.086 | 95.215 | 0.038 | 0.064 | 0.088 | 0.142 | 0.042 |
| Electricity 1W |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.208 | 1.448 | 0.220 0.225 | 0.482 | 10.794 | 0.214 | 0.256 | 0.227 | 0.220 | 0.248 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.060 | 3.273 | 0.063 0.068 | 0.333 | 120.225 | 0.058 | 0.089 | 0.074 | 0.060 | 0.081 |
| MAE↓ | 0.018 | 0.061 | 0.064 0.017 | 0.055 | 2.679 | 0.021 | 0.021 | 0.022 | 0.024 | 0.021 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.005 | 0.092 | 0.026 0.004 | 0.012 | 86.802 | 0.007 | 0.007 | 0.008 | 0.009 | 0.008 |
| MAE↓ | 0.359 | 0.340 | 0.376 0.364 | 0.382 | 2.066 | 0.344 | 0.371 | 0.369 | 0.374 | 0.373 |
| Hier. Sales 1D Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.552 | 0.517 | 0.581 0.583 | 0.574 | 29.797 | 0.561 | 0.578 | 0.574 | 0.592 | 0.599 |
| MAE↓ | 0.254 | 0.265 | 0.287 0.248 | 0.380 | 0.307 | 0.251 | 0.251 | 0.272 | 0.257 | 0.263 |
| Jena Wea. 10T Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.227 | 0.223 | 0.251 0.225 | 0.387 | 0.273 | 0.230 | 0.226 | 0.255 | 0.233 | 0.242 |
| MAE↓ | 0.378 | 0.498 | 0.411 0.399 | 0.546 | 1.723 | 0.382 | 0.378 | 0.393 | 0.382 | 0.416 |
| Jena Wea. 1H Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.384 | 0.511 | 0.396 0.400 | 0.586 | 8.300 | 0.386 | 0.388 | 0.401 | 0.385 | 0.428 |

Continued on next page

Table 8 – Continued from previous page

| Dataset Frequency Missing Ratio Metric | Timeflies | Crossforme | r DLinear FACT F | EDforme | r MICN | OLinear | PatchTST | TimeMixer | WPMixer i | Transformer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAE↓ | 0.462 | 0.490 | 0.468 0.500 | 0.562 | 1.958 | 0.469 | 0.529 | 0.521 | 0.467 | 0.466 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.641 | 0.664 | 0.586 0.691 | 0.725 | 5.238 | 0.606 | 0.682 | 0.644 | 0.608 | 0.695 |
| MAE↓ | 0.436 | 0.445 | 0.444 0.451 | 0.463 | 2.709 | 0.445 | 0.450 | 0.441 | 0.434 | 0.450 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 1.140 | 1.166 | 1.188 1.181 | 1.200 | 15.020 | 1.177 | 1.158 | 1.126 | 1.106 | 1.187 |
| KDD Cup 2018 1D |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.440 | 0.447 | 0.440 0.453 | 0.479 | 1.497 | 0.446 | 0.444 | 0.443 | 0.434 | 0.459 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 1.474 | 1.423 | 1.461 1.473 | 1.555 | 4.945 | 1.456 | 1.449 | 1.457 | 1.414 | 1.509 |
| MAE↓ | 0.525 | 0.595 | 0.529 0.567 | 0.688 | 8.134 | 0.535 | 0.611 | 0.558 | 0.523 | 0.628 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.489 | 0.598 | 0.520 0.577 | 0.726 | 71.655 | 0.521 | 0.648 | 0.532 | 0.508 | 0.675 |
| MAE↓ | 0.616 | 0.633 | 0.668 0.683 | 0.651 | 0.668 | 0.673 | 0.685 | 0.794 | 0.703 | 0.696 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 2.577 | 2.614 | 2.801 2.857 | 2.797 | 2.837 | 2.774 | 2.847 | 3.275 | 2.866 | 2.792 |
| MAE↓ | 0.442 | 0.436 | 0.451 0.477 | 0.470 | 0.467 | 0.456 | 0.446 | 0.465 | 0.494 | 0.488 |
| KDD Cup 2018 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 1.605 | 1.631 | 1.634 1.719 | 1.646 | 1.651 | 1.658 | 1.653 | 1.654 | 1.731 | 1.723 |
| MAE↓ | 0.498 | 0.484 | 0.491 0.511 | 0.515 | 0.527 | 0.507 | 0.509 | 0.523 | 0.530 | 0.514 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.697 | 0.697 | 0.679 0.694 | 0.728 | 0.788 | 0.710 | 0.725 | 0.733 | 0.754 | 0.713 |
| MAE↓ | 0.465 | 0.556 | 0.577 0.503 | 0.564 | 1.423 | 0.511 | 0.495 | 0.523 | 0.516 | 0.510 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.462 | 0.583 | 0.759 0.531 | 0.601 | 3.132 | 0.590 | 0.497 | 0.580 | 0.590 | 0.552 |
| MAE↓ | 0.386 | 0.402 | 0.396 0.392 | 0.399 | 0.759 | 0.399 | 0.391 | 0.403 | 0.404 | 0.394 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.294 | 0.325 | 0.314 0.301 | 0.311 | 1.045 | 0.319 | 0.307 | 0.321 | 0.328 | 0.307 |
| Restaurant 1D |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.449 | 0.454 | 0.461 0.455 | 0.463 | 1.125 | 0.461 | 0.452 | 0.458 | 0.457 | 0.446 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.886 | 0.899 | 0.901 0.889 | 0.905 | 2.504 | 0.902 | 0.890 | 0.909 | 0.898 | 0.880 |
| MAE↓ | 0.526 | 0.713 | 0.723 0.535 | 0.672 | 1.969 | 0.601 | 0.589 | 0.858 | 0.605 | 0.608 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.457 | 0.800 | 0.803 0.453 | 0.787 | 5.937 | 0.549 | 0.570 | 1.212 | 0.565 | 0.599 |
| MAE↓ | 0.294 | 0.390 | 0.372 0.305 | 0.464 | 36.365 | 0.314 | 0.316 | 0.316 | 0.300 | 0.317 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.274 | 0.347 | 0.332 0.256 | 0.446 | 1702.501 | 0.275 | 0.314 | 0.297 | 0.281 | 0.299 |
| MAE↓ | 0.454 | 0.447 | 0.471 0.494 | 0.524 | 0.483 | 0.477 | 0.488 | 0.463 | 0.478 | 0.469 |
| Temp. Rain 1D Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.761 | 0.800 | 0.747 0.822 | 0.849 | 0.824 | 0.773 | 0.767 | 0.830 | 0.775 | 0.812 |
| MAE↓ | 0.262 | 0.263 | 0.282 0.276 | 0.375 | 0.418 | 0.265 | 0.266 | 0.275 | 0.268 | 0.279 |
| No |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.556 | 0.549 | 0.567 0.560 | 0.638 | 0.677 | 0.554 | 0.554 | 0.559 | 0.556 | 0.563 |
| MAE↓ | 0.415 | 0.452 | 0.499 0.489 | 0.559 | 0.657 | 0.470 | 0.478 | 0.544 | 0.479 | 0.506 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.584 | 0.597 | 0.661 0.643 | 0.758 | 1.202 | 0.615 | 0.630 | 0.763 | 0.627 | 0.681 |
| e_com_SB 1H |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.225 | 0.233 | 0.251 0.231 | 0.324 | 0.361 | 0.231 | 0.229 | 0.241 | 0.227 | 0.237 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.234 | 0.247 | 0.255 0.239 | 0.314 | 0.894 | 0.233 | 0.237 | 0.242 | 0.244 | 0.241 |
| MAE↓ | 0.225 | 0.233 | 0.251 0.231 | 0.324 | 0.361 | 0.231 | 0.229 | 0.241 | 0.227 | 0.237 |
| e_com_HN 1H High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.234 | 0.247 | 0.255 0.239 | 0.314 | 0.894 | 0.233 | 0.237 | 0.242 | 0.244 | 0.241 |
| MAE↓ | 0.310 | 0.345 | 0.377 0.407 | 0.502 | 0.478 | 0.392 | 0.348 | 0.498 | 0.364 | 0.503 |
| e_com_AI 1H High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.341 | 0.333 | 0.347 0.386 | 0.436 | 0.512 | 0.377 | 0.348 | 0.466 | 0.357 | 0.457 |
| MAE↓ | 0.404 | 0.430 | 0.423 0.427 | 0.480 | 0.473 | 0.427 | 0.431 | 0.423 | 0.429 | 0.451 |
| e_com_BY 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.597 | 0.650 | 0.607 0.601 | 0.667 | 0.686 | 0.604 | 0.647 | 0.604 | 0.623 | 0.626 |
| MAE↓ | 0.315 | 0.351 | 0.348 0.322 | 0.328 | 0.446 | 0.323 | 0.331 | 0.332 | 0.321 | 0.343 |
| e_com_BB 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.296 | 0.304 | 0.302 0.302 | 0.303 | 0.488 | 0.302 | 0.317 | 0.300 | 0.304 | 0.320 |
| MAE↓ | 0.549 | 0.580 | 0.632 0.564 | 0.573 | 0.750 | 0.558 | 0.587 | 0.593 | 0.552 | 0.564 |
| e_com_NR 1H Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.895 | 0.929 | 0.938 0.921 | 0.944 | 1.262 | 0.919 | 0.973 | 0.922 | 0.914 | 0.902 |
| MAE↓ | 0.492 | 0.483 | 0.496 0.501 | 0.493 | 0.678 | 0.492 | 0.541 | 0.512 | 0.504 | 0.519 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 3.272 | 3.228 | 3.235 3.249 | 3.222 | 3.545 | 3.238 | 3.305 | 3.238 | 3.254 | 3.283 |
| e_com_NO 1H |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.520 | 0.562 | 0.534 0.535 | 0.592 | 0.785 | 0.517 | 0.561 | 0.580 | 0.535 | 0.533 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 1.176 | 1.171 | 1.156 1.172 | 1.247 | 1.539 | 1.170 | 1.228 | 1.189 | 1.173 | 1.160 |
| MAE↓ | 0.003 | 0.216 | 0.225 0.245 | 0.253 | 0.328 | 0.243 | 0.237 | 0.222 | 0.240 | 0.243 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.000 | 0.047 | 0.051 0.060 | 0.067 | 0.226 | 0.059 | 0.057 | 0.050 | 0.058 | 0.060 |
| e_com_VN 1H |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.071 | 0.068 | 0.088 0.074 | 0.099 | 0.133 | 0.073 | 0.074 | 0.072 | 0.074 | 0.080 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.158 | 0.157 | 0.160 0.158 | 0.165 | 0.162 | 0.158 | 0.158 | 0.156 | 0.157 | 0.160 |
| MAE↓ | 0.437 | 0.463 | 0.452 0.452 | 0.464 | 0.504 | 0.450 | 0.461 | 0.494 | 0.443 | 0.468 |
| e_com_JP 1H Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.972 | 1.013 | 0.984 1.004 | 1.078 | 1.254 | 1.022 | 0.971 | 1.022 | 0.978 | 1.030 |
| MAE↓ | 0.346 | 0.422 | 0.365 0.441 | 0.525 | 0.496 | 0.358 | 0.357 | 0.391 | 0.341 | 0.439 |
| e_com_HR 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.575 | 0.737 | 0.632 0.688 | 0.973 | 0.720 | 0.584 | 0.560 | 0.598 | 0.548 | 0.697 |
| MAE↓ | 0.439 | 0.490 | 0.473 0.460 | 0.531 | 0.630 | 0.449 | 0.463 | 0.480 | 0.451 | 0.460 |
| e_com_TA 1H Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.375 | 0.439 | 0.406 0.406 | 0.491 | 0.648 | 0.385 | 0.398 | 0.423 | 0.389 | 0.396 |
| MAE↓ | 0.315 | 0.314 | 0.332 0.317 | 0.472 | 0.483 | 0.343 | 0.380 | 1.657 | 0.345 | 0.533 |
| High |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.592 | 0.579 | 0.585 0.595 | 0.626 | 0.875 | 0.597 | 0.649 | 4.186 | 0.613 | 0.719 |
| e_com_ME 1H |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.496 | 0.591 | 0.529 0.520 | 0.555 | 0.657 | 0.492 | 0.515 | 0.490 | 0.489 | 0.510 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.737 | 0.824 | 0.737 0.766 | 0.815 | 0.996 | 0.725 | 0.766 | 0.721 | 0.724 | 0.754 |
| MAE↓ | 0.317 | 0.415 | 0.442 0.406 | 0.465 | 0.521 | 0.401 | 0.373 | 0.415 | 0.385 | 0.394 |
| Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.956 | 1.006 | 0.994 1.009 | 1.065 | 1.087 | 0.976 | 0.968 | 1.009 | 0.965 | 1.000 |
| e_com_AD 1H |  |  |  |  |  |  |  |  |  |  |
| MAE↓ | 0.258 | 0.254 | 0.285 0.275 | 0.376 | 0.292 | 0.270 | 0.262 | 0.282 | 0.277 | 0.332 |
| Low |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 1.482 | 1.484 | 1.506 1.495 | 1.582 | 1.173 | 1.507 | 1.472 | 1.507 | 1.484 | 1.570 |
| MAE↓ | 0.170 | 0.189 | 0.181 0.183 | 0.225 | 0.324 | 0.178 | 0.176 | 0.184 | 0.171 | 0.181 |
| e_com_PL 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.133 | 0.141 | 0.129 0.132 | 0.163 | 0.564 | 0.131 | 0.131 | 0.129 | 0.128 | 0.134 |
| MAE↓ | 0.029 | 0.966 | 0.901 0.827 | 0.708 | 1.522 | 0.762 | 0.947 | 0.883 | 0.842 | 0.790 |
| e_com_NG 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.002 | 0.943 | 0.819 0.699 | 0.556 | 3.839 | 0.594 | 0.928 | 0.854 | 0.719 | 0.668 |
| MAE↓ | 0.115 | 0.124 | 0.189 0.151 | 0.134 | 0.176 | 0.154 | 0.154 | 0.145 | 0.152 | 0.152 |
| e_com_BM 1H Medium |  |  |  |  |  |  |  |  |  |  |
| MSE↓ | 0.055 | 0.057 | 0.067 0.057 | 0.060 | 0.063 | 0.058 | 0.061 | 0.061 | 0.058 | 0.056 |

## B.3 Ablation Analysis of Mask-Aware Normalization

Tab. 9 examines the impact of integrating Mask-Aware Normalization (MAN) into observationaware forecasting baselines. We evaluate three representative models across four missingness regimes. For iTransformer and DLinear, MAN yields negligible performance shifts (e.g., iTransformer stays near 0.325/0.250 under zero missingness). This consistency aligns with our theoretical expectation: when the observation mask is all-ones, MAN reduces to standard Instance Normalization, rendering the forward pass mathematically equivalent. Conversely, OLinear suffers consistent degradation (e.g., MSE increases from 0.301 to 0.367). This is because MAN replaces OLinear’s default RevIN module—which utilizes learnable affine parameters—with a purely statistical normalization that lacks sufficient representational capacity. These results underscore that simply swapping normalization layers is insufficient; effective exploitation of missingness patterns requires the dedicated architectural innovations proposed in our method.

Table 9: Effect of Mask Aware Normalization on value forecasting performance. We compare models without and with mask aware normalization across different missingness regimes. Lower MSE and MAE are better.

| Method | High M w/o MAN | issing w/ MAN | Medium w/o MAN | Missing w/ MAN | Low M w/o MAN | issing w/ MAN | No M w/o MAN | issing w/ MAN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DLinear | 1.716 / 0.369 | 1.724 / 0.387 | 0.614 / 0.354 | 0.612 / 0.354 | 1.438 / 0.380 | 1.439 / 0.380 | 0.367 / 0.283 | 0.367 / 0.282 |
| OLinear | 1.586 / 0.311 | 1.959 / 0.406 | 0.596 / 0.333 | 0.684 / 0.378 | 1.427 / 0.364 | 1.500 / 0.440 | 0.301 / 0.240 | 0.367 / 0.311 |
| iTransformer | 1.611 / 0.348 | 1.614 / 0.358 | 0.634 / 0.353 | 0.638 / 0.354 | 1.462 / 0.379 | 1.465 / 0.380 | 0.326 / 0.251 | 0.325 / 0.250 |

Tab. 10 presents an ablation study of Mask-Aware Normalization (MAN) within our missing-aware framework. We observe several key insights. First, for iTransformer under the zero-missingness regime, MAN and standard instance normalization yield nearly identical results (MSE: 0.324 vs. 0.326), validating our theoretical assertion that MAN reduces to standard normalization when the observation mask is all-ones. Second, under non-trivial missingness, MAN consistently enhances MAE and OVJE for iTransformer (e.g., MAE decreases from 0.354 to 0.338 under high missingness). This suggests that restricting statistics to observed entries provides a more robust, unbiased normalization signal. Third, OLinear reveals a trade-off between learnability and missingnessawareness: while MAN improves MAE under high missingness (0.328 vs. 0.315), it degrades MSE in the no-missing case (0.317 vs. 0.377) by replacing RevIN’s learnable affine parameters with purely statistical normalization. Finally, DLinear shows mixed, metric-dependent effects: under high missingness, MSE improves from 1.714 to 1.614 while OVJE worsens from 1.069 to 1.124; under medium missingness, MAE improves from 0.367 to 0.346 while MSE worsens from 0.611 to 0.634. Under no missingness, changes are small. Thus, MAN does not improve every metric or regime.

## B.4 Additional interpretation of observation-guided attention

To analyze how **Timeflies** handles irregular missingness, we visualize its internal attention dynamics on a real-world sample. As shown in Fig. 3(a), the model accurately recovers and extrapolates the underlying trend despite severe discontinuity in the historical context, demonstrating its ability to extract coherent temporal structure from highly fragmented inputs. Fig. 3(b)–(e) further reveal how the conditioned attention is formed. The value attention in Fig. 3(b) shows broad activation over the timeline, capturing general temporal dependencies but remaining vulnerable to noisy missing patches. In contrast, the observation-aware bias in Fig. 3(c) and the pairwise reliability attention in Fig. 3(d) encode structured patterns aligned with the missingness distribution. Their fusion in Fig. 3(e) yields selective routing, suppressing unreliable sparse keys while emphasizing informative patches. This reliability-aware filtering limits the propagation of missing-induced noise and explains the stable trend recovery in Fig. 3(a). Fig. 3(f) visualizes the complementary missingness probabilities $\hat { p } _ { \mathrm { m i s s } } = 1   -   \hat { p } _ { \mathrm { o b s } }$ . Higher plotted probabilities correspond to future missing events; $\hat { p } _ { \mathrm { o b s } } = \sigma ( \hat { O } )$ instead denotes observation probability. This distinction is used consistently in the loss and OVJE, with observed positions as the positive class.

Table 10: Effect of Mask-Aware Normalization (MAN) on missing-aware forecasting. We compare three baselines with and without MAN across four missingness regimes. Metrics: MSE↓ and MAE↓ evaluate value prediction accuracy; AUC↑ measures observation classification quality (observed=1); OVJE↓ (Obs-Value Joint sMAPE Log Loss) captures joint forecasting performance. "–" indicates AUC is undefined when no missing values exist. Results are averaged across all datasets and prediction horizons.

| Method Setting | MSE↓ | High MAE↓ | Missing AUC↑ | OVJE↓ | MSE↓ | Medium MAE↓ | Missing AUC↑ | OVJE↓ | MSE↓ | Low M MAE↓ | issing AUC↑ | OVJE↓ | MSE↓ | No Mi MAE↓ | ssing AUC↑ | OVJE↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w/o MAN | 1.714 | 0.383 | 0.638 | 1.069 | 0.611 | 0.367 | 0.528 | 1.328 | 1.433 | 0.387 | 0.507 | 1.245 | 0.371 | 0.286 | - | 1.020 |
| DLinear |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| w/ MAN | 1.614 | 0.324 | 0.527 | 1.124 | 0.634 | 0.346 | 0.539 | 1.271 | 1.443 | 0.368 | 0.505 | 1.082 | 0.372 | 0.289 | - | 1.014 |
| w/o MAN | 1.622 | 0.328 | 0.740 | 0.762 | 0.608 | 0.352 | 0.623 | 1.475 | 1.438 | 0.376 | 0.525 | 0.958 | 0.317 | 0.247 | - | 0.695 |
| OLinear |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| w/ MAN | 1.609 | 0.315 | 0.760 | 0.751 | 0.633 | 0.350 | 0.614 | 1.329 | 1.445 | 0.366 | 0.537 | 0.827 | 0.377 | 0.267 | - | 0.664 |
| w/o MAN | 1.590 | 0.354 | 0.680 | 0.846 | 0.638 | 0.367 | 0.566 | 1.263 | 1.452 | 0.387 | 0.524 | 1.017 | 0.324 | 0.251 | - | 0.730 |
| iTransformer |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| w/ MAN | 1.655 | 0.338 | 0.742 | 0.816 | 0.652 | 0.356 | 0.591 | 1.088 | 1.458 | 0.379 | 0.494 | 0.880 | 0.326 | 0.251 | - | 0.737 |

## C Controlled Missingness and Contribution Analysis

## C.1 Random, structured, and shifted missingness

We use five complete datasets: Electricity H, Bitbrains FS, Restaurant, US Births, and Saugeen Day. Identical masks are shared across variants within each dataset, with the same splits and training protocol; underlying complete evaluation targets are retained for value-error evaluation. IID-10 and IID-50 independently mask 10% and 50% of positions in all splits. BLOCK-50 uses periodic missing blocks at a 50% rate, constructed independently of the underlying values. SHIFT-10-50 uses 10% IID missingness in training/validation and 50% at test time. Each result is an equalweight arithmetic average of dataset-level metrics; these controlled results use a different evaluation protocol from naturally missing targets in **Shadow**.

Variant A is value-only PatchTST; B adds mask-aware normalization; D incorporates historicalobservation modeling and residual fusion; E additionally uses future-observation supervision. Table 11 reports their MAE/MSE and the full model’s observation AUC/Brier.

Table 11: Controlled missingness on five complete datasets. Value cells report MAE/MSE; the final column reports E’s observation ROC-AUC/Brier. Lower MAE, MSE, and Brier are better; higher AUC is better.

| Setting | Train/Val/Test | A: PatchTST | B: Mask-aware | D: Hist-Obs E: Full | E AUC/Brier |
| --- | --- | --- | --- | --- | --- |
| IID-10 | 10%/10%/10% | 0.542/1.165 | 0.543/1.169 | 0.524/1.144 0.521/1.142 | 0.494/0.113 |
| IID-50 | 50%/50%/50% | 0.570/1.156 | 0.562/1.146 | 0.539/1.111 0.538/1.110 | 0.507/0.266 |
| BLOCK-50 | 50% periodic | 0.812/2.517 | 0.705/2.316 | 0.706/2.317 0.704/2.323 | 0.930/0.079 |
| SHIFT-10-50 | 10%/10%/50% | 0.632/1.282 | 0.612/1.252 | 0.650/1.327 0.652/1.331 | 0.504/0.335 |

Under IID masks, E improves average value accuracy over A while observation AUC remains near chance. The historical mask identifies valid inputs rather than encoding predictable observation dynamics. BLOCK-50 makes observation prediction learnable (AUC 0.930), but E’s MSE is slightly worse than B’s (2.323 versus 2.316). Under SHIFT-10-50, B performs best and E is worse than both A and B in MAE/MSE. Thus, the in-distribution results do not imply robustness to a previously unseen observation process.

## C.2 Separating architecture, historical inputs, and future supervision

Using the same five datasets and controlled protocol, we add No-Missing as a negative control. All variants share masks, initialization of shared components, and training budgets. We compare:

• **M:** a parameter-matched value-only backbone with no observation stream or future-observation supervision.

• **V0 (Neutral-O):** the generic Timeflies architecture with a constant neutral observation representation. The true historical mask is retained only for observed-entry normalization; futureobservation supervision is disabled.

• **V1 (Hist-O only):** V0 with true historical masks, intervals, and patch reliability, still without future-observation supervision.

• **V2 (Shuffled Aux-O):** V1 with the full auxiliary head, trained on shuffled future-observation labels preserving the marginal observation rate.

• **V3 (Full):** the same architecture and auxiliary head with correctly aligned future-observation labels.

The comparisons distinguish generic architecture (M to V0), historical input-validity information (V0 to V1), non-informative auxiliary supervision (V1 to V2), and label alignment (V2 to V3).

Table 12: Controlled contribution analysis. M and V0–V3 cells report MAE/MSE, averaged arithmetically with equal weight across the five datasets. AUC uses observed=1; it is undefined (N/A) under No-Missing.

| Regime | M | V0 | V1 | V2 | V3 | V2 AUC/Brier | V3 AUC/Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No-Missing | 0.535/1.140 | 0.520/1.115 | 0.520/1.115 | 0.519/1.113 | 0.519/1.113 | N/A/0.000 | N/A/0.000 |
| IID-10 | 0.543/1.169 | 0.532/1.156 | 0.524/1.144 | 0.523/1.143 | 0.521/1.142 | 0.501/0.114 | 0.494/0.113 |
| IID-50 | 0.562/1.146 | 0.550/1.129 | 0.539/1.111 | 0.539/1.111 | 0.538/1.110 | 0.499/0.267 | 0.507/0.266 |
| BLOCK-50 | 0.705/2.316 | 0.709/2.324 | 0.706/2.317 | 0.711/2.340 | 0.704/2.323 | 0.501/0.249 | 0.930/0.079 |

Under No-Missing, V0=V1 and V2=V3: constant masks contain no nontrivial observability information. The M-to-V0 improvement therefore reflects generic architecture, with a small auxiliary optimization effect thereafter. Under IID-10/50, V0-to-V1 gains reflect input-validity awareness under MCAR, not state-related observation dynamics. Under BLOCK-50, correct instead of shuffled labels raise AUC from 0.501 to 0.930 and lower Brier from 0.249 to 0.079, establishing that the model learns the structured observation process. Yet V3 and M have nearly identical value accuracy (0.704/2.323 versus 0.705/2.316 MAE/MSE). Predictable observability alone is therefore insufficient to improve state estimation when missingness is value-independent. Joint modeling supplies an additional observation forecast; its incremental value-forecasting benefit is data- and mechanismdependent, rather than guaranteed under MCAR or value-independent masks.

## D Limitations

1. **Constant overhead:** The observation-aware modules incur computational overhead even when all data is observed. An adaptive gating mechanism that bypasses these modules when missingness is negligible could improve efficiency.

2. **Channel independence assumption:** Following PatchTST, **Timeflies** processes each channel independently. Cross-channel missing patterns (e.g., correlated sensor failures) are not explicitly modeled, though the observation mask implicitly captures some of this information.

3. **Observation-process transferability:** Historical observation information must remain useful at test time. IID masks can provide input-validity cues without predictable observation dynamics; predictable but value-independent masks need not improve value accuracy. Previously unseen shifts in the marginal missing rate or conditional observation mechanism can degrade performance (App. C), so the natural-shift results are not general robustness guarantees.

4. **Evaluation scope:** We focus on **Shadow** with natural missingness, supplemented by controlled masks on five complete datasets. Evaluation on additional domains (e.g., clinical time series, financial time series [55]) would strengthen generalizability claims.

## E Broader Impact

Missing-aware time series forecasting has broad applications in domains where sensor failures, communication dropouts, or irregular sampling create incomplete observations—including energy grid management, environmental monitoring, healthcare, and cloud infrastructure management. By providing both value forecasts and observation-probability estimates, **Timeflies** enables downstream decision-making systems to incorporate observation uncertainty. We do not foresee negative societal impacts specific to this work beyond those inherent to time series forecasting in general.

## NeurIPS Paper Checklist

The checklist is designed to encourage best practices for responsible machine learning research, addressing issues of reproducibility, transparency, research ethics, and societal impact. Do not remove the checklist: **The papers not including the checklist will be desk rejected.** The checklist should follow the references and follow the (optional) supplemental material. The checklist does NOT count towards the page limit.

Please read the checklist guidelines carefully for information on how to answer these questions. For each question in the checklist:

• You should answer [Yes], [No], or [N/A].

• [N/A] means either that the question is Not Applicable for that particular paper or the relevant information is Not Available.

• Please provide a short (1–2 sentence) justification right after your answer (even for [N/A]).

**The checklist answers are an integral part of your paper submission.** They are visible to the reviewers, area chairs, senior area chairs, and ethics reviewers. You will also be asked to include it (after eventual revisions) with the final version of your paper, and its final version will be published with the paper.

The reviewers of your paper will be asked to use the checklist as one of the factors in their evaluation. While [Yes] is generally preferable to [No], it is perfectly acceptable to answer [No] provided a proper justification is given (e.g., error bars are not reported because it would be too computationally expensive” or “we were unable to find the license for the dataset we used”). In general, answering [No] or [N/A] is not grounds for rejection. While the questions are phrased in a binary way, we acknowledge that the true answer is often more nuanced, so please just use your best judgment and write a justification to elaborate. All supporting evidence can appear either in the main paper or the supplemental material, provided in appendix. If you answer [Yes] to a question, in the justification please point to the section(s) where related material for the question can be found.

IMPORTANT, please:

• **Delete this instruction block, but keep the section heading “NeurIPS Paper Checklist"**,

• **Keep the checklist subsection headings, questions/answers and guidelines below.**

• **Do not modify the questions and only use the provided macros for your answers**.

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The main claims are clearly stated and match the method, benchmark, and experimental results.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: See Section “Limitations” in the Appendix.

## Guidelines:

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

Justification: The paper does not present theoretical results; all findings are empirical.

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

Justification: The appendix provides the hyperparameter settings. The implementation code and datasets are included in the supplementary material.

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

Justification: See implementation details and supplementary material.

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

Justification: See “Experimental Setup”.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: The paper provides probabilistic predictions for future observability, which serve as uncertainty estimates for the classification branch alongside the reported forecasting metrics.

Guidelines:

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

Justification: See “Experiment Details”.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: This paper complies with standard ethical guidelines for academic research.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: See Section “Broader Impacts” in the Appendix.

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

Justification: This paper poses no such risks.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: All used datasets and codebases are properly cited, and their licenses and terms of use are respected.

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

Justification: The new benchmark and code are documented and provided in the supplementary material.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: This paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: This paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: The core method development in this research does not involve LLMs as any important, original, or non-standard components.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.