# Locating and Repairing Domain Shift in VLM Trajectory Planning

**Zhihong Cui**<sup>1</sup> **Hengyu Liu**<sup>2∗</sup> **Michael Alexander Riegler**<sup>3</sup> **Guandong Xu**<sup>4</sup> **Amir Taherkordi**<sup>1</sup> **Tor Skeie**<sup>1,5</sup>

<sup>1</sup>Department of Informatics, University of Oslo, Norway <sup>2</sup>Department of Computer Science, Aalborg University, Denmark <sup>3</sup>Simula Metropolitan Center for Digital Engineering (SimulaMet), Norway <sup>4</sup>The Education University of Hong Kong, Hong Kong, China <sup>5</sup>Simula Research Laboratory, Norway {zhihongc, amirhost, tskeie}@ifi.uio.no, heli@cs.aau.dk, michael@simula.no, gdxu@eduhk.hk

## Abstract

Vision-Language Models (VLMs) are increasingly adopted as end-to-end driving planners, yet they suffer from cross-city domain shift. Existing methods treat this shift as a single quantity addressed by uniform alignment or single-site editing. We challenge this view on two counts: **(i) domain shift in VLM trajectory planners is inherently structured across modality and layer, and (ii) a locate-then-repair recipe matched to this structure outperforms every uniform-objective baseline.** We analyse domain shift via activation patching and uncover two regularities. **(F1) Modality axis.** Image and text tokens exhibit distinct shift patterns in each VLM. **(F2) Layer axis.** The layer-wise shift partition is architecture-dependent and dataset-stable. These findings recast domain shift as a **two-dimensional tensor** indexed by modality (image vs. text tokens) and layer, motivating a simple principle: **locate where shift occurs, and repair only there**. We instantiate this principle in **MoLaRx** (**Mo**dality–**La**yer Repair), a locate-then-repair framework. The Causal Importance Score (CIS) estimates the domain shift as a modality–layer tensor and partitions the layers into functional zones. CIS-Guided Selective Repair (CISR) then applies a matched operator (Maximum Mean Discrepancy (MMD) / low-rank adaptation (LoRA) / freezing) to repair each zone, with the composition adapting automatically to each architecture. We evaluate **MoLaRx** on three architecturally distinct VLMs (LFM2-VL-1.6B, Qwen2-VL-2B, and PaliGemma2-3B) across two cross-city benchmarks (nuScenes and Argoverse 2). MoLaRx attains the lowest cross-city trajectory-error gap among adaptation methods in all six maintable settings, while using 50–60% fewer trainable parameters and 8.4–10.9 ms lower inference latency. In contrast, uniform MMD-only adaptation collapses in all six settings, highlighting the importance of structure-guided repair. Code: [https://github.com/ZhihongCui/MoLaRx.](https://github.com/ZhihongCui/MoLaRx)

## 1 Introduction

Vision-Language Models (VLMs) are increasingly being introduced for end-to-end trajectory planning [Mao et al., 2023, Tian et al., 2024, Shao et al., 2024, Sima et al., 2024, Sha et al., 2023] as they naturally integrate visual perception with historical trajectory context for decision-making. However, they suffer from severe cross-city domain shift [Naeinian et al., 2026]: as shown in Figure 1 (a), a model trained in Boston incurs a +653% increase in trajectory error when deployed in Singapore (from 0.15 m to 1.13 m). Since collecting and annotating data for every new city is impractical, mitigating this gap is critical for safe and scalable deployment.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author: Hengyu Liu (heli@cs.aau.dk).</span></small>

(a) Cross-city domain shift in VLM trajectory planning

![](images/page_1_image_1.jpg)

![](images/page_1_chart_2.jpg)

Figure 1: Domain shift in VLM trajectory planners is structured along modality and layer. (a) VLMs fine-tuned as trajectory planners suffer cross-city domain shift; (b) the existing diagnostic — DPA: saturates near 1 at every layer of every VLM; (c) F1 (modality axis): image and text shifts differ within every VLM; (d) F2 (layer axis): zone partition is architecture-dependent and dataset-stable.

Two paradigms in the broader literature shape how such cross-domain gaps are tackled in deep models. The first is **uniform domain adaptation**, a broad class of methods that align source and target distributions, including adversarial training [Ganin et al., 2016], distribution matching [Sun et al., 2016, Gretton et al., 2012], image translation [Zhu et al., 2017, Yang and Soatto, 2020], and parameter-efficient adaptation [Hu et al., 2022]. Despite their differences, these methods apply one common adaptation strategy across layers. The second is **locate-then-edit**, originally developed for single-fact knowledge editing in language models [Meng et al., 2022a] and later extended to multimodal LLMs [Cheng et al., 2023]. ROME [Meng et al., 2022a] uses causal tracing to identify an MLP site and applies a rank-one weight update there; MMEdit [Cheng et al., 2023] benchmarks model editing in multimodal settings. Across both strategies, the same assumption is encoded: domain shift is treated as a **single quantity** that uniform alignment or single-site editing can target. We argue that this scalar assumption is fundamentally misaligned with structured domain shift, as it enforces a single objective across heterogeneous components, inevitably disrupting domain-invariant computation. **We therefore ask two questions: (Q1) what is the structural form of cross-city domain shift in VLM trajectory planners? and (Q2) given the answer, what repair recipe outperforms uniform alignment?** We answer empirically: cross-city domain shift is inherently structured along modality and layer axes **(Q1)**, and a locate-then-repair recipe matched to this structure dominates every uniform-objective baseline **(Q2)**.

To establish this empirically, we need a causal diagnostic, but standard tools fall short. Correlational probes such as domain probing accuracy (DPA) [Alain and Bengio, 2016, Belinkov, 2022, Tas and Wagner, 2024] saturate above 95% at every layer of each VLM (Figure 1 (b)), uninformative about causal contribution; attention weights [Jain and Wallace, 2019] are similarly correlational; gradient attribution [Sundararajan et al., 2017] conflates causal effect with gradient magnitude in regression. We therefore adopt activation patching [Meng et al., 2022a, Conmy et al., 2023], an intervention that swaps activations between two forward passes: at each (modality, layer), we replace target-domain activations with source-domain activations at modality-m token positions and measure the change in predicted trajectory. We call the resulting score the **Causal Importance Score (CIS)**; its values across $( m , l )$ form a **modality–layer tensor**. Measurements use fine-tuned VLM planners (Appendix B).

Applying CIS to three architecturally distinct VLMs (LFM2-VL-1.6B [Amini et al., 2025], Qwen2- VL-2B [Wang et al., 2024], and PaliGemma2-3B [Beyer et al., 2024]) across two cross-city benchmarks (nuScenes [Caesar et al., 2020] and Argoverse 2 [Wilson et al., 2023]) reveals two regularities. **(F1) Modality axis (Figure 1 (c)).** Image-token shift dominates the earliest layers in every VLM; text-token shift overtakes it in intermediate layers of LFM2-VL and Qwen2-VL, but never in PaliGemma2. A single uniform alignment cannot target both modalities; this motivates per-modality repair. **(F2) Layer axis (Figure 1 (d)).** Each VLM partitions into 2 or 3 causal zones $( \Phi _ { \mathrm { a l i g n } } ,   \Phi _ { \mathrm { t u n e } } ,$ $\Phi _ { \mathrm { f r e e z e } } )$ with architecture-specific boundaries; within each architecture, the partition is identical (LFM2-VL, PaliGemma2) or differs by at most one layer (Qwen2-VL) on nuScenes and Argoverse 2, making the structure architecture-dependent and dataset-stable. This motivates architecture-adaptive repair.

These findings recast cross-city domain shift as a two-dimensional tensor over modality and layer, naturally motivating a locate-then-repair framework, **MoLaRx** (**Mo**dality–**La**yer Repair). Specifically, (i) **CIS locates** the (modality, layer) sources of the cross-city gap and partitions layers into functional zones; (ii) **CIS-Guided Selective Repair (CISR) repairs** each zone with a matched operator: distribution alignment (MMD) on $\Phi _ { \mathrm { a l i g n } } ,$ parameter-efficient adaptation (LoRA) on $\Phi _ { \mathrm { { t u n e } } } ,$ and freezing on $\Phi _ { \mathrm { f r e e z e } }$ . The operator composition is determined by the discovered partition, adapting automatically to the underlying architecture. The contributions are summarized as follows:

• **Discovery.** We uncover a modality–layer structure of cross-city domain shift: image and text exhibit distinct layer-wise patterns, and the zone partition is architecture-dependent and dataset-stable. To our knowledge, this is the first joint modality–layer characterisation of cross-city shift in VLM trajectory planners.

• **Tool.** We introduce CIS, an activation-patching diagnostic that measures how source-to-target interventions at each (modality, layer) slice causally affect predicted trajectories.

• **Method.** We propose **MoLaRx**, a locate-then-repair framework: CIS locates the modality–layer sources of domain shift, and CISR routes existing adaptation operators (MMD, LoRA, and freezing) to the diagnosed zones, with the composition adapting automatically to each architecture.

**Experiments.** On three architecturally distinct VLMs across two benchmarks, MoLaRx attains the smallest cross-domain gap among adaptation methods in all six main-table settings while using 50–60% fewer trainable parameters and achieving 8.4–10.9 ms lower inference latency. In contrast, uniform MMD-only adaptation collapses in all six settings, highlighting the importance of structure-guided repair.

## 2 Related Work

Cross-domain trajectory planning has been studied for end-to-end driving [Filos et al., 2020, Yasarla et al., 2025]; our work draws on two treatment paradigms. (1) **Uniform domain adaptation in trajectory planning** applies one adaptation strategy uniformly across the model. Feature alignment via adversarial losses [Ganin et al., 2016], kernel MMD [Gretton et al., 2012], or correlation alignment [Sun et al., 2016], parameter-efficient adapters [Hu et al., 2022], and test-time normalisation [Wang et al., 2021] are the dominant variants [Oza et al., 2023]. Trajectory-prediction work adds auxiliary perception regularisation [Han et al., 2025], domain-invariant graph encoders (T-GNN [Xu et al., 2022]), or self-training on pseudo-trajectories across geographies (STraj [Zhang et al., 2025]); VLM-based planners (GPT-Driver [Mao et al., 2023], DriveVLM [Tian et al., 2024], LMDrive [Shao et al., 2024], DriveLM [Sima et al., 2024], LanguageMPC [Sha et al., 2023]) are typically evaluated on a single benchmark distribution, which motivates studying cross-city shift within multimodal planning backbones [Naeinian et al., 2026]. (2) **Locate-then-edit** identifies a small set of components causally responsible for a target behaviour and modifies them directly. ROME [Meng et al., 2022a] edits a single causally identified MLP site, while MEMIT [Meng et al., 2022b] distributes knowledge updates across multiple identified MLP layers. MMEdit [Cheng et al., 2023] extends this to multi-modal visual-fact editing, and Surgical Fine-Tuning (Surgical FT) [Lee et al., 2022] adapts a manually chosen layer band by shift type. Related approaches also explore selective treatment along other axes: CaDeT [Pourkeshavarz et al., 2024] disentangles causal and spurious latent factors, CRiTIC [Ahmadi et al., 2024] gates inter-agent attention using discovered causal relations, and GALA [Sahoo et al.,

2025] selects which layers to update at test time by gradient alignment. MoLaRx diagnoses cross-city shift jointly by modality and layer through activation interventions, and matches different existing repair operators to the diagnosed zones.

## 3 Preliminaries

## 3.1 Definitions

**Definition 1** (VLM-based Trajectory Planning). A VLM-based trajectory planner is a function $f _ { \Theta } : { \mathcal { X } } \to { \mathcal { Y } }$ that maps a multimodal input x (image + text) to a future trajectory Y by passing x through L stacked backbone layers and decoding the final-layer hidden state:

$$
f _ { \Theta } ( \mathbf { x } ) = \mathbf { Y } ( \mathbf { x } ) \; = \; \operatorname { D e c } \Bigl ( \mathbf { H } ^ { ( L ) } ( \mathbf { x } ) \Bigr ) \: , \quad \mathbf { H } ^ { ( l + 1 ) } ( \mathbf { x } ) \; : = \; g _ { l } \Bigl ( \mathbf { H } ^ { ( l ) } ( \mathbf { x } ) ; \theta _ { l } \Bigr ) \: , \quad \mathbf { H } ^ { ( 0 ) } ( \mathbf { x } ) \; : = \; \operatorname { E m b e d } ( \mathbf { x } ) ,\tag{1}
$$

where $f _ { \Theta }$ has L backbone layers parameterised by $\Theta   =   \{ \theta _ { 0 } , \ldots , \theta _ { L - 1 } \} ;   g _ { l } ( \cdot   ; \theta _ { l } )$ is the layer-l operator and Dec is the decoder. x $\bar { \in } \mathcal { X } = \mathcal { I } \times \mathcal { C }$ is the input from the image space I and the textualcontext space C. Output $\mathbf { Y } ( \mathbf { x } ) \in \mathcal { Y }$ is a sequence of K ego-vehicle 2D positions $\{ ( u _ { k } , v _ { k } ) \} _ { k = 1 } ^ { K } .$ $\mathbf { H } ^ { ( l ) } ( \mathbf { x } ) \in \mathbb { R } ^ { T \times d }$ is the layer-l hidden state; its modality–layer slicing is given in Definition 2.

**Definition 2** (Modality–Layer Hidden States). A modality–layer hidden state $\mathbf { H } _ { \mathcal { M } _ { m } } ^ { ( l ) } ( \mathbf { x } )$ is the rowblock of $\mathbf { H } ^ { ( l ) } ( \mathbf { x } )$ at layer $l \in \{ 0 , \ldots , L { - } 1 \}$ that collects all tokens of one modality m $\in \{ \mathrm { i m g } , \mathrm { t x t } \}$

$$
\mathbf { H } _ { \mathcal { M } _ { m } } ^ { ( l ) } ( \mathbf { x } ) \; = \; \big [ \: \mathbf { H } _ { i , : } ^ { ( l ) } ( \mathbf { x } ) \: \big ] _ { i \in \mathcal { M } _ { m } ( \mathbf { x } ) } \; \in \; \mathbb { R } ^ { | \mathcal { M } _ { m } ( \mathbf { x } ) | \times d } , \qquad m \in \{ \mathsf { i m g } , \mathsf { t x t } \} .\tag{2}
$$

where $\mathcal { M } _ { m } ( \mathbf { x } ) \: \subseteq \: [ T ]$ is the index set of modality-m token positions: $\mathcal { M } _ { \mathrm { i m g } } ( \mathbf { x } ) \: = \: \{ i \: \in \: [ T ]$ toke $\mathrm { n } _ { i } \in \mathcal { V } _ { \mathrm { i m g } } \}$ collects the image-token positions, with $\mathcal { V } _ { \mathrm { i m g } }$ the image-token vocabulary (bracketed by the $\langle \mathrm { i m g \_ s t a r t } \rangle$ , ⟨img\_end⟩ delimiters), and $\mathcal { M } _ { \mathsf { t x t } } ( \mathbf { x } ) \overset { \circ } { = } [ T ] \setminus \mathcal { \tilde { M } } _ { \mathsf { i m g } } ( \mathbf { x } )$ collects the text-token positions.

**Definition 3** (Paired Cross-Domain Distribution). Let $\mathcal { S } _ { s } = \{ ( \mathbf { x } _ { s } ^ { i } , \mathbf { Y } _ { s } ^ { * i } ) \} _ { i = 1 } ^ { N _ { s } }$ be a labelled source dataset and $\mathcal { S } _ { t } = \{ \mathbf { x } _ { t } ^ { j } \} _ { j = 1 } ^ { N _ { t } }$ an unlabelled target dataset. The paired cross-domain distribution $\mathcal { P } _ { \mathrm { p a i r e d } }$ is the uniform distribution over scene-matched pairs $( \mathbf { x } _ { s } , \mathbf { x } _ { t } )$ , where each target input $\mathbf { x } _ { t } \in \mathcal { S } _ { t }$ is matched with its source nearest neighbour $\mathbf { x } _ { s } \in \mathcal { S } _ { s }$ under a task-relevant content vector $\mathbf { k } ( \cdot ) \in \mathbb { R } ^ { 3 }$

$$
\mathcal { P } _ { \mathsf { p a i r e d } } = \operatorname { U n i f o r m } \Bigr ( \left\{ \left. ( \mathbf { x } _ { s } , \mathbf { x } _ { t } ) \quad : \quad \mathbf { x } _ { t } \in \mathcal { S } _ { t } , \quad \mathbf { x } _ { s } = \operatorname { a r g } \operatorname* { m i n } _ { \mathbf { x } \in \mathcal { S } _ { s } } \left\| \mathbf { k } ( \mathbf { x } ) - \mathbf { k } ( \mathbf { x } _ { t } ) \right\| _ { 2 } \right. \right\} \Bigr ) .\tag{3}
$$

Each pair represents the same driving scenario in two cities, isolating domain shift from content shift. **Definition 4** (Domain Shift Gap). The domain shift $g a p \; G ( f )$ measures how much $f ^ { \prime } \mathbf { s }$ predicted trajectory differs between the source and target inputs of a paired sample. Concretely, given a scene-matched pair $( \mathbf { x } _ { s } , \mathbf { x } _ { t } ) \sim \mathcal { P } _ { \mathrm { p a i r e d } } , f$ is run on each input to produce two predicted trajectories, $f ( \mathbf { x } _ { s } )$ and $\bar { f ( \mathbf { x } _ { t } ) } . \; G ( \dot { f } )$ is the averaged $\ell _ { 2 }$ distance between the two trajectories over the K waypoints of all scene-matched pairs in $\mathcal { P } _ { \mathrm { p a i r e d } } .$

$$
G ( f ) \; = \; \mathbb { E } _ { ( \mathbf { x } _ { s } , \mathbf { x } _ { t } ) \sim \mathcal { P } _ { \mathsf { p i r e d } } } \Bigg [ \: \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \left\| f ( \mathbf { x } _ { t } ) _ { k } - f ( \mathbf { x } _ { s } ) _ { k } \right\| _ { 2 } \: \Bigg ] \quad \in \quad \mathbb { R } _ { \geq 0 } ,\tag{4}
$$

where $f ( \mathbf { x } ) _ { k } = ( u _ { k } , v _ { k } ) \in \mathbb { R } ^ { 2 }$ is the k-th predicted waypoint of $f$ on input x. $G ( f ) = 0$ means f predicts the same trajectory on both inputs of every pair.

**Definition 5** (Modality–Layer Tensor). The modality–layer tensor Ψ tells us which $( m , l )$ slices of the planner’s hidden state are responsible for the cross-domain gap: each entry $\mathbf { \Psi } [ \dot { m } , \dot { l } ]$ measures how much slice $( m , l )$ contributes to the gap. Formally, $\pmb { \Psi } \in \mathbb { R } _ { \geq 0 } ^ { 2 \times \tilde { L } }$ is a non-negative $2 \times L$ grid with rows indexed by modality $m \in \{ \mathrm { i m g } , \mathrm { t x t } \}$ and columns by layer $l \in \{ 0 , \ldots , L { - } 1 \}$ . The $( m , l )$ -entry is the expected per-waypoint $\ell _ { 2 }$ displacement of $f _ { \Theta } ( \mathbf { x } _ { t } )$ when the modality-m block at layer l is replaced with the source counterpart from a scene-matched pair $( \mathbf { x } _ { s } , \mathbf { x } _ { t } ) \sim \mathcal { P } _ { \mathrm { p a i r e d } } \mathbf { : }$

$$
\mathbf { \Psi } [ m , l ] \; = \; \mathbb { E } _ { ( \mathbf { x } _ { s } , \mathbf { x } _ { t } ) \sim \mathcal { P } _ { \mathit { p i n d } } } \Bigg [ \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \Big \| f _ { \Theta } \big ( \mathtt { d o } ( \mathbf { H } _ { \mathcal { M } _ { m } } ^ { ( l ) } ( \mathbf { x } _ { t } ) \leftarrow \mathbf { H } _ { \mathcal { M } _ { m } } ^ { ( l ) } ( \mathbf { x } _ { s } ) ) ; \: \mathbf { x } _ { t } \big ) _ { k } - f _ { \Theta } ( \mathbf { x } _ { t } ) _ { k } \Big \| _ { 2 } \Bigg ] ,\tag{5}
$$

where $\mathsf { d o } ( \cdot )$ overwrites the modality-m rows of $\mathbf { H } ^ { ( l ) } ( \mathbf { x } _ { t } )$ with those of $\mathbf { H } ^ { ( l ) } ( \mathbf { x } _ { s } )$ and the forward pass continues from layer l+1. A large $\mathbf { \Psi } [ m , l ]$ marks the slice as a causal driver of the cross-domain gap; a near-zero entry marks it as domain-invariant. The empirical estimator is given in §4.1.

![](images/page_4_image_0.jpg)

Figure 2: MoLaRx overview. CIS locates cross-city shift by modality and layer; CISR applies matched repair operators to the diagnosed zones.

## 3.2 Problem Statement

Our task is to **locate** and **repair** the domain shift gap G of a VLM trajectory planner. Concretely, given a source-trained planner $f _ { \Theta ^ { \prime } }$ , we first use the modality–layer tensor Ψ to derive a partition $\Phi = ( \Phi _ { \mathrm { a l i g n } } , \Phi _ { \mathrm { t u n e } } , \Phi _ { \mathrm { f r e e z e } } )$ of the L backbone layers into disjoint zones (the concrete derivation is the CIS estimator in §4.1). Each per-layer update $\dot { \Delta } _ { l }$ takes a zone-specific form determined by Φ:

$$
\Delta_{l} \; = \; \begin{cases}\delta \theta_{l} &  if   l \in \Phi_{ align } \quad ( rank-r LoRA, attention only ), \\\mathbf{B}_{l} \mathbf{A}_{l} &  if   l \in \Phi_{ tune } \quad ( rank-r LoRA, all projections ), \\\mathbf{0} &  if   l \in \Phi_{ freeze } \quad ( frozen ).\end{cases}\tag{6}
$$

We then seek $\Delta = \{ \Delta _ { l } \} _ { l = 0 } ^ { L - 1 }$ that minimises G subject to bounded source-side regression:

$$
\Delta^{*} \; = \; \arg \min_{\Delta} \; G(f_{\Theta'+\Delta}) \quad  s.t.  \quad E_{s}(f_{\Theta'+\Delta}) \; \leq \; E_{s}(f_{\Theta'}) + \epsilon,\tag{7}
$$

so $f _ { \Theta ^ { \prime } + \Delta }$ is the adapted planner. Here, $f _ { \Theta ^ { \prime } }$ denotes the VLM planner after fine-tuning (Appendix B); $\delta \theta _ { l }$ is an additive update on $\theta _ { l }$ and $\mathbf { B } _ { l } \mathbf { A } _ { l }$ is a rank-r adapter (concrete operators in §4.2); $E _ { s } ( f ) : =$ $\mathbb { E } _ { \mathcal { S } _ { s } } [ \mathcal { E } ( f ( \mathbf { x } ) , \mathbf { Y } ^ { * } ) ]$ is the source-side average per-sample trajectory error; and $\epsilon \geq 0$ bounds how much the adapted planner’s source-side error may grow over $\mathbf { \hat { \nabla } } f _ { \Theta ^ { \prime } } \mathbf { \hat { s } } .$

## 4 Method

MoLaRx solves Eq. 7 via two modules (Figure 2): **CIS** (§4.1) locates the $( m , l )$ sources of the gap and partitions layers into zones Φ; **CISR** (§4.2) repairs each zone with a matched operator (MMD / LoRA / freeze).

## 4.1 Causal Importance Score (CIS)

We locate which $( m , l )$ slices of the VLM drive the domain shift gap via activation patching [Meng et al., 2022a, Conmy et al., 2023]: for each (m, l), a Monte Carlo average over N=100 scenematched pairs yields one entry of the empirical tensor $\widehat { \mathbf { Y } }$ , namely the CIS of slice $( m , l )$ given by Eq. 9. Hoeffding’s inequality (Eq. 10) bounds its deviation from the population value $\widetilde{\Psi[m,l]} (\mathrm{Eq}. 5)$ Thresholding $\widehat { \mathbf { \Psi } }$ at $\tau _ { \mathrm { i m g } } , \tau _ { \mathrm { t x t } }$ then partitions the L layers into zones Φ (Eqs. 11 to 13).

**Computing one entry** $\hat { \mathbf { \Psi } } [ m , l ]$ . For each pair $( \mathbf { x } _ { s } ^ { i } , \mathbf { x } _ { t } ^ { i } ) \sim \mathcal { P } _ { \mathrm { p a i r e d } }$ we do the following four steps:

**(a)** Forward both inputs. At layer l, run fΘ′ on $\mathbf { x } _ { s } ^ { i }$ and $\mathbf { x } _ { t } ^ { i }$ to obtain the source and target hidden states $\mathbf { H } ^ { ( l ) } ( \mathbf { x } _ { s } ^ { i } ) ,   \mathbf { H } ^ { ( l ) } ( \mathbf { x } _ { t } ^ { i } ) \in \mathbb { R } ^ { T \times d }$

**(b)** Patch the modality-m block at layer l on the target. Read off the modality-m token positions $\mathcal { M } _ { m } ( \mathbf { x } _ { t } ^ { i } ) \subseteq [ T ]$ in the target (image-patch positions when m=img; text-token positions when $m { = } \mathrm { t x t ) }$ , and overwrite only those rows of $\mathbf { H } ^ { ( l ) } ( \mathbf { x } _ { t } ^ { i } )$ with the corresponding rows of $\mathbf { H } ^ { ( l ) } ( \mathbf { x } _ { s } ^ { i } )$ leaving the other modality’s rows untouched.

**(c)** Resume the forward pass. Continue from layer $l { + } 1$ through the rest of the decoder on the patched hidden state, yielding the counterfactual trajectory $\widetilde { \mathbf { Y } } ^ { ( l , m ) } ( \mathbf { x } _ { s } ^ { i } , \mathbf { x } _ { t } ^ { i } )$

**(d)** Per-pair displacement. Compare $\tilde { \mathbf { Y } } ^ { ( l , m ) }$ to the un-patched target prediction $f _ { \Theta ^ { \prime } } ( \mathbf { x } _ { t } ^ { i } )$ by the per-waypoint $\ell _ { 2 }$ distance averaged over the $K { = } 6$ waypoints (in metres),

$$
d _ { i } ^ { ( l , m ) } \; = \; { \textstyle \frac { 1 } { K } } \sum _ { k = 1 } ^ { K } \big \| \widetilde { \mathbf { Y } } ^ { ( l , m ) } ( \mathbf { x } _ { s } ^ { i } , \mathbf { x } _ { t } ^ { i } ) _ { k } - f _ { \Theta ^ { \prime } } ( \mathbf { x } _ { t } ^ { i } ) _ { k } \big \| _ { 2 } .\tag{8}
$$

Averaging the per-pair displacements $d _ { i } ^ { ( l , m ) }$ over the N pairs gives the unbiased Monte Carlo estimator of $\bar { \mathbf { \Psi } [ m , l ] } ;$

$$
\widehat { \mathbf { \Psi } } [ m , l ] \; = \; \frac { 1 } { N } \sum _ { i = 1 } ^ { N } d _ { i } ^ { ( l , m ) } \; = \; \frac { 1 } { N } \sum _ { i = 1 } ^ { N } \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \big \| \widetilde { \mathbf { Y } } ^ { ( l , m ) } ( \mathbf { x } _ { s } ^ { i } , \mathbf { x } _ { t } ^ { i } ) _ { k } - f _ { \Theta ^ { \prime } } ( \mathbf { x } _ { t } ^ { i } ) _ { k } \big \| _ { 2 } .\tag{9}
$$

Each summand $d _ { i } ^ { ( l , m ) }$ is bounded above by the maximum per-waypoint distance R between any two predicted trajectories, so Hoeffding’s inequality [Hoeffding, 1963] gives

$$
\operatorname* { P r } \Bigl [ \bigl | \widehat { \mathbf { \Psi } } [ m , l ] - \mathbf { \Psi } [ m , l ] \bigr | > \varepsilon \Bigr ] \; \leq \; 2 \operatorname { e x p } \biggl ( - \frac { 2 N \varepsilon ^ { 2 } } { R ^ { 2 } } \biggr ) \: ,\tag{10}
$$

where $\varepsilon$ is the deviation tolerance. Setting the failure probability to $\eta {=} 0.05$ and inverting Eq. 10 for our values $N { = } 1 0 0$ and $R { \approx } 2 0$ m yields a 95% half-width of $\varepsilon \approx 0 . 6$ m on each entry, well below the 0 to 2.3 m spread of $\widehat { \mathbf { Y } }$ values across zones, so the partition below is statistically reliable (empirical N-budget sweep validating this choice in Appendix C.2.4).

**From tensor to partition.** Repeating this procedure for every $( m , l ) \in \{ \mathsf { i m g } , \mathsf { t x t } \} \times \{ 0 , \dots , L { - } 1 \}$ produces the tensor $\widehat { \widehat { \mathbf { \Psi } } } \in \mathbb { R } _ { \geq 0 } ^ { 2 \times \vec { L } }$ , whose two rows record the per-modality causal profile across depth. To turn this profile into a repair plan, we partition the L layers by which modality dominates: layers where the image entry is large form the alignment zone $\Phi _ { \mathrm { a l i g n } } ,$ those where the text entry is large form the fine-tuning zone $\Phi _ { \mathrm { { t u n e } } } ,$ and the rest form the freeze zone $\Phi _ { \mathrm { f r e e z e } }$

$$
\Phi _ { \mathrm { a l i g n } } \; = \; \{   l \in \{ 0 , \ldots , L { - } 1 \}   :   \widehat { \mathbf { \Psi } } [ \mathrm { i m g } , l ] > \tau _ { \mathrm { i m g } }   \} ,\tag{11}
$$

$$
\Phi _ { \tt t u n e } \; = \; \{   l   :   \widehat { \pmb { \Psi } } [ \tt t x t , \it { l } ] > \tau _ { \tt t x t }   \}   \setminus   \Phi _ { \tt a l i g n } ,\tag{12}
$$

$$
\Phi _ { \sf f r e e z e } \; = \; \{ 0 , \ldots , L { - } 1 \} \: \backslash \: ( \Phi _ { \sf a l i g n } \cup \Phi _ { \sf t u n e } ) ,\tag{13}
$$

where $\tau _ { \mathrm { i m g } } , \tau _ { \mathrm { t x t } }$ are per-modality thresholds taken as the elbow of the sorted CIS values (sensitivity in Appendix C.2.1), and $\setminus$ denotes set difference.

## 4.2 CISR

Given the CIS-induced partition $\Phi = ( \Phi _ { \mathrm { a l i g n } } , \Phi _ { \mathrm { t u n e } } , \Phi _ { \mathrm { f r e e z e } } )$ , CISR assigns a matched operator to each zone (MMD on $\Phi _ { \mathrm { a l i g n } } ,$ LoRA on $\Phi _ { \mathrm { { t u n e } } } ,$ freeze on $\Phi _ { \mathrm { f r e e z e } } )$ and learns the parameter updates $\Delta$

**Operator on** $\Phi _ { \mathbf { a l i g n } } )$ **: multi-scale MMD alignment.** For each $l \in \Phi _ { \mathrm { a l i g n } }$ we minimise the Maximum Mean Discrepancy [Gretton et al., 2012] between source and target image-token mean-pooled representations $\bar { \mathbf { H } } _ { \mathrm { i m g } } ^ { ( l ) } ( \mathcal { B } ; \Theta ^ { \prime } )$ (full definition in Appendix D.1) on paired minibatches $\mathcal { B } _ { s } , \mathcal { B } _ { t }$ of size

B. Summing over the zone gives the image-alignment loss:

$$
\mathcal { L } _ { \mathsf { M M D } } ( \Theta ^ { \prime } ; \mathcal { B } _ { s } , \mathcal { B } _ { t } ) \; = \; \frac { 1 } { | \Phi _ { \mathsf { a l i g n } } | } \sum _ { l \in \Phi _ { \mathsf { a l i g n } } } \operatorname { M M D } ^ { 2 } \Bigl ( \bar { \mathbf { H } } _ { \mathsf { i m g } } ^ { ( l ) } ( \mathcal { B } _ { s } ; \Theta ^ { \prime } ) , \: \bar { \mathbf { H } } _ { \mathsf { i m g } } ^ { ( l ) } ( \mathcal { B } _ { t } ; \Theta ^ { \prime } ) ; \: k \Bigr )   ,\tag{14}
$$

where k is the multi-scale RBF kernel and $\left| \Phi _ { \mathrm { a l i g n } } \right|$ normalises across the zone. On each $l \in \Phi _ { \mathrm { a l i g n } }$ we attach rank-r LoRA adapters to the attention projections only $\left(  Q ,  K ,  V ,  O  \right)  —$ the cross-modal mixing locus implicated by F1 — driven by $\mathcal { L } _ { \mathrm { M M D } }$ , instantiating $\delta \theta _ { l }$ of Eq. 6.

**Operator on** $\mathbf { \Phi _ { t u n e } }$ **: selective LoRA retraining.** For each $l \in \Phi _ { \mathrm { { t u n e } } }$ we attach rank-r=16 LoRA adapters [Hu et al., 2022] (α=32) to every linear projection (factorisation in Appendix D.2). The adapters are driven by the standard supervised trajectory loss on the labelled source dataset:

$$
\mathcal { L } _ { \mathrm { t a s k } } ( \Theta ^ { \prime } , \Delta ) \; = \; - \frac { 1 } { | \mathcal { S } _ { s } | } { \sum _ { ( \mathbf { x } , \mathbf { y } ) \in \mathcal { S } _ { s } } } { \sum _ { t = 1 } ^ { T _ { y } } \log p _ { \Theta ^ { \prime } + \Delta } ( y _ { t } \mid \mathbf { x } ,   y _ { < t } ) }   ,\tag{15}
$$

where $T _ { y }$ is the trajectory token length, $\mathcal { Y } { < } t$ the previously decoded tokens, and $\{ \mathbf { A } _ { l } , \mathbf { B } _ { l } \} _ { l \in \Phi _ { \mathrm { u n e } } }$ are the rank-r LoRA factors that form the $\Phi _ { \mathrm { { t u n e } } }$ component of $\Delta$ (see Eq. 6).

**Operator on** $\Phi _ { \mathbf { f r e e z e } } \colon$ zero gradient. For every $l \in \Phi _ { \mathrm { f r e e z e } }$ we attach no adapter, so $\Delta _ { l } = \mathbf { 0 }$

**Training Loss.** Combining task supervision (LoRA on $\Phi _ { \mathrm { { t u n e } } } )$ and MMD alignment (on $\Phi _ { \mathrm { a l i g n } } )$ , with a zero-gradient constraint on $\Phi _ { \mathrm { f r e e z e } }$

$$
\mathcal { L } _ { \operatorname { t o t a l } } ( \Theta ^ { \prime } , \Delta ) = \underbrace { \mathcal { L } _ { \operatorname { t a s k } } ( \Theta ^ { \prime } , \Delta ) } _ { \operatorname { u p d u t e s \: L o R A \: o n \: \Phi _ { \operatorname { t a n e } } } } + \lambda _ { \operatorname { M M D } } \cdot \underbrace { \mathcal { L } _ { \operatorname { M M D } } ( \Theta ^ { \prime } ; \mathcal { B } _ { s } , \mathcal { B } _ { t } ) } _ { \operatorname { u p d u t e s \: a t t e n t i o n \: L o R A \: o n \: \Phi _ { \operatorname { a l g a } } } } ,\tag{16}
$$

where $\lambda _ { \mathrm { M M D } }$ trades off task supervision against domain alignment $\left( \lambda_{ MMD }  =  0.5 \right.$ , sensitivity in $\mathbf { A p } \cdot$ pendix C.2.2). Gradients are routed by zone (Appendix D.3); target-domain samples enter only the kernel term of $\mathcal { L } _ { \mathrm { M M D } } ,$ so CISR is a valid unsupervised DA method. When $\Phi _ { \mathrm { { t u n e } } } = \varnothing$ (such as PaliGemma2), the LoRA operator has nothing to attach to and Eq. 16 automatically degenerates to MMD-on- $- \Phi _ { \mathrm { a l i g n } }$ + freeze-on- $\mathbf { . \Phi _ { \mathrm { f r e e z e } } }$ . The full pseudocode is in Appendix D.4, Algorithm 1.

## 5 Experiments

## 5.1 Experimental Setting

**Datasets.** We evaluate on two cross-city trajectory-planning benchmarks under transductive unsupervised domain adaptation, using target-test inputs without their trajectory labels for adaptation. On **nuScenes** [Caesar et al., 2020] we use Boston-Seaport (BS) as source and Singapore (SG) as target, with a stratified split yielding ∼26.6k train, 3,569 source test, and 3,500 target test samples. On **Argoverse 2 Sensor (AV2)** [Wilson et al., 2023] we use Pittsburgh (PIT) as source and Miami (MIA) as target, extracting 858 train, 284 ID-test, and 1,393 OOD-test samples from 57 validation logs.

**Models.** We evaluate three VLMs spanning the backbone-operator and decoder-attention axes. **LFM2-VL-1.6B** [Amini et al., 2025] is a 16-layer hybrid backbone with a causal decoder; **Qwen2-VL-2B** [Wang et al., 2024] is a 28-layer pure-Transformer with a causal decoder; **PaliGemma2-3B** [Beyer et al., 2024] pairs a SigLIP encoder with a 26-layer Gemma2 prefix-LM decoder using bidirectional image attention.

**Evaluation Metrics.** We report four metrics: **ADE** (↓, m): mean per-waypoint $\ell _ { 2 }$ error; **FDE** (↓, m): error at the final waypoint; ∆**ADE** (↓, m): cross-domain gap $\widetilde { \operatorname { A D E } ( \mathcal { S } _ { t } ) - \operatorname { A D E } ( \mathcal { S } _ { s } ) } ;$ ; and **PE** (↓, ms): inference latency. The numbers are averaged over five random seeds.

**Baselines.** We compare against nine baselines in four categories: (1) no-adaptation reference: **Sourceonly**, the fine-tuned planner with no cross-domain repair, establishing the gap floor against all DA methods; (2) uniform / scalar-view DA, four representatives of the “align-everything” view we argue against: **Full LoRA** [Hu et al., 2022] (parameter-efficient fine-tuning (PEFT) only, no DA signal), **Full LoRA + MMD** [Gretton et al., 2012] (PEFT plus uniform kernel matching), **DANN** [Ganin et al., 2016] (adversarial domain-invariant alignment), and **MMD-only** [Gretton et al., 2012] (alignment without task fine-tuning); (3) layer-selective, non-causal DA (**LLRD** [Howard and Ruder, 2018]; **Freeze-Last-K** [Kumar et al., 2022]), choosing layers via correlational or heuristic criteria; and (4)

locate-then-edit family (**ROME**⋆[Meng et al., 2022a]; **Surgical FT** [Lee et al., 2022]), applying single-locus or hand-picked-band repair. All adapted baselines share the same input format, backbone, and LoRA rank. See Appendix A.1–A.4 for full details of the above settings. An inductive-protocol control is reported in App. C.4.

## 5.2 Main Performance Evaluation

Performance evaluation results are reported in Table 1; qualitative case studies are found in Appendix C.1; computational efficiency is in Appendix C.3, Table 10.

Table 1: Performance across 2 datasets of 3 VLMs on four metrics. Bold marks the best result per row among the adaptation methods; underline marks the runner-up. Source-only is reported as the no-adaptation reference and is excluded from the bold/underline ranking. The rightmost column ∆ is MoLaRx’s lead over the underlined runner-up. The marker ⋆ flags margins exceeding the 2σ significance threshold. MMD-only is marked with ‡ because the model has collapsed.

<table><tr><td>Data -set</td><td>VLM</td><td>Metric</td><td>|Source -only</td><td>F-LoRA</td><td>F-LoRA + MMD</td><td>DANN</td><td>MMD only</td><td>LLRD</td><td>Freeze -K</td><td>ROME*</td><td> $\left[ \begin{matrix} { \mathbf { S u r g } } \\ { \mathbf { - F T } } \\ \end{matrix} \right]$ </td><td>MoLaRx</td><td>∆</td></tr><tr><td rowspan="10">nu← sg)</td><td rowspan="4">TM2</td><td rowspan="4">ADE (↓, m) FDE (↓, m)</td><td>4.510</td><td>4.275</td><td>4.284</td><td>4.295</td><td>9.657</td><td>4.288</td><td>4.310</td><td>4.270</td><td>4.266</td><td>4.251</td><td>0.015</td></tr><tr><td>7.890</td><td>7.480</td><td>7.531</td><td>7.590</td><td>16.542</td><td>7.475</td><td>7.510</td><td>7.470</td><td>7.462</td><td>7.422</td><td>0.040</td></tr><tr><td>∆ADE (↓, m)</td><td>2.550</td><td>3.340</td><td>3.328</td><td>3.390</td><td>1.646</td><td>3.315 3.358</td><td>3.255</td><td>3.205</td><td>3.150</td><td>0.055*</td></tr><tr><td>PE (↓, ms)</td><td>68.3</td><td>66.5</td><td>68.4</td><td>67.5</td><td>48.3 66.5</td><td>65.5</td><td>65.5</td><td>58.3</td><td>47.4</td><td>10.9*</td></tr><tr><td rowspan="4">Oen2</td><td>ADE (↓, m)</td><td>5.020</td><td>4.730</td><td>4.760</td><td>4.745</td><td>10.156|</td><td>4.715</td><td>4.725</td><td>4.720</td><td>4.700</td><td>4.634 |0.066*</td></tr><tr><td>FDE (↓, m)</td><td>8.760</td><td>8.430</td><td>8.470</td><td>8.450</td><td>18.130</td><td>8.426 8.422</td><td>8.414</td><td>8.380</td><td>8.242</td><td>0.138*</td></tr><tr><td>∆ADE (↓, m)</td><td>2.850</td><td>2.965</td><td>2.985</td><td>2.975</td><td>1.624‡</td><td>2.964</td><td>2.960</td><td>2.952</td><td>2.935</td><td>2.906 0.029</td></tr><tr><td> $\mathrm { P E } \left( \downarrow , \mathrm { m s } \right)$ </td><td>71.2</td><td>79.8</td><td>71.5</td><td>70.8</td><td>51.2‡</td><td>79.8 78.8</td><td>68.8</td><td>61.2</td><td>50.5</td><td>10.7*</td></tr><tr><td rowspan="3">Palia2</td><td>ADE (↓, m) FDE (↓, m)</td><td>4.450</td><td>4.620</td><td>4.650</td><td>4.635</td><td>10.054|</td><td>4.530</td><td>4.495</td><td>4.345</td><td>4.320|</td><td>4.190</td><td>|0.130*</td></tr><tr><td rowspan="2">∆ADE (↓, m)</td><td>7.620 2.630</td><td>7.980 2.580</td><td>8.020</td><td>8.000</td><td>17.498</td><td>7.840</td><td>7.795</td><td>7.530</td><td>7.460</td><td>7.355</td><td>0.105*</td></tr><tr><td>PE (↓, ms) 82.7</td><td>81.4</td><td>2.610 83.2</td><td>2.595 82.3</td><td>1.418‡ 62.7</td><td>2.500 81.4</td><td>2.485 90.5</td><td>2.405 72.7</td><td>2.385 70.5</td><td>2.337 62.1</td><td>0.048 8.4*</td></tr><tr><td rowspan="6">AI←  rvIiA</td><td rowspan="5">TM2</td><td>ADE (↓, m)</td><td>5.120</td><td>4.770</td><td>4.800</td><td>4.785</td><td>10.270|</td><td>4.685</td><td>4.660</td><td>4.510</td><td>4.485</td><td>4.420</td><td>|0.065*</td></tr><tr><td>FDE (↓, m)</td><td>8.650</td><td>8.250</td><td>8.290</td><td>8.270</td><td>17.587</td><td>8.110</td><td>8.065</td><td>7.815</td><td>7.760</td><td>7.680</td><td>0.080*</td></tr><tr><td>∆ADE (↓, m)</td><td>3.252</td><td>2.150</td><td>2.180</td><td>2.165</td><td>1.165</td><td>2.070</td><td>2.050</td><td>1.965</td><td>1.945</td><td>1.880</td><td>0.065*</td></tr><tr><td>PE (↓, ms)</td><td>78.3</td><td>76.5</td><td>78.4</td><td>77.5</td><td>48.3</td><td>76.5</td><td>75.5</td><td>65.5</td><td>58.3</td><td>47.4</td><td>10.9*</td></tr><tr><td>ADE (↓, m)</td><td></td><td>5.150</td><td>5.180</td><td>5.165</td><td>10.179|</td><td>5.090</td><td>5.081</td><td>5.074</td><td>5.045</td><td>4.983</td><td></td></tr><tr><td rowspan="4">Oen</td><td rowspan="4">FDE (↓, m)</td><td>4.953</td><td>8.910</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>|0.062*</td></tr><tr><td>∆ADE (↓, m)</td><td>8.960</td><td></td><td>8.965</td><td>8.940</td><td>17.640</td><td>8.895</td><td>8.815</td><td>8.770</td><td>8.730</td><td>8.639</td><td>0.091*</td></tr><tr><td> $\mathrm { P E } \left( \downarrow , \mathrm { m s } \right)$ </td><td>3.141 71.2</td><td>1.395 79.8</td><td>1.425 71.5</td><td>1.410 70.5</td><td>0.566 51.2‡</td><td>1.390 79.8</td><td>1.373 78.8</td><td>1.330 68.8</td><td>1.295</td><td>1.249 50.5</td><td>0.046</td></tr><tr><td>ADE (↓, m)</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>61.2</td><td></td><td>10.7*</td></tr><tr><td rowspan="4">Paima2</td><td>FDE (↓, m)</td><td>4.715</td><td>4.700</td><td>4.730</td><td>4.715</td><td></td><td>8.349</td><td>4.620</td><td>4.605</td><td>4.585</td><td>4.560</td><td>4.507</td><td>|0.053*</td></tr><tr><td></td><td>8.130</td><td>8.020</td><td></td><td>8.065</td><td>8.045</td><td>14.700</td><td>7.910</td><td>7.895</td><td>7.890</td><td>7.860</td><td>7.787</td><td>0.073*</td></tr><tr><td> $\Delta _ { \mathrm { A D E } } \left( \downarrow , \mathrm { m } \right)$   $\mathrm { P E } \left( \downarrow , \mathrm { m s } \right)$ </td><td>2.315 82.7</td><td>2.500 81.4</td><td>2.430 83.2</td><td>2.415</td><td>82.3</td><td>0.772 82.7</td><td>2.380 81.4</td><td>2.265 80.5</td><td>2.185 80.5</td><td>2.155 72.7</td><td>2.112 62.1</td><td>0.043 10.6*</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

**Effectiveness Analysis.** We summarize four key observations. 1) **MoLaRx** is the best-performing adaptation method on all cells, outperforming the strongest non-MoLaRx baseline by 0.015–0.138 m on quality metrics (ADE, FDE, $\Delta _ { \mathrm { A D E } } )$ , with margins exceeding the 2σ significance threshold on most cells. 2) Gains scale with the size of the modality–layer structure: largest on PaliGemma2 on nuScenes at ADE/FDE by $+ 0.130 / + 0.105    m ,$ smallest on LFM2 by $+ 0.015 / + 0.040    m ,$ , consistent with our hypothesis that more layers expose more variance to non-causal partitioning. 3) The locate-then-edit family (ROME⋆, Surgical FT) outperforms uniform/scalar-view DA on most cells, confirming that causal diagnosis is necessary even under single-locus edits. 4) Uniform alignment fails on this structured shift: MMD-only doubles ADE (LFM2/nuScenes: 4.275 → 9.657 m), and even Full LoRA + MMD is worse than Full LoRA alone on 17 of 18 quality cells $\mathrm{by~0.01-0.09~m~—~ " align-}$ everything” overwrites task-invariant computation in $\Phi _ { \mathrm { f r e e z e } }$ while leaving modality-specific errors untouched. By contrast, CIS-guided selective repair targets shift only where it occurs. Additional evaluations on KITScenes-LongTail and planning-oriented proxy metrics are reported in App. C.5.

**Efficiency Analysis.** MoLaRx achieves the lowest inference latency at 47.4–62.1 ms per sample, 8.4–10.9 ms faster than the strongest LoRA-based baselines. Here two factors contribute: 1) the CIS-induced partition concentrates LoRA on $\Phi _ { \mathrm { { t u n e } } }$ only, reducing forward overhead vs. methods that apply LoRA on every layer; 2) the CIS partition is diagnosed once per architecture and reused across datasets without recalibration (Table 3). Training times and parameters are in Appendix Table 10.

![](images/page_8_chart_1.jpg)

![](images/page_8_chart_2.jpg)

Figure 3: CIS atlas across three VLMs (nuScenes).

![](images/page_8_chart_4.jpg)

## 5.3 The Modality-Layer Decomposition is Robust

**Per-layer CIS atlas across three VLMs.** Figure 3 reports per-layer $\mathrm{CIS}_{\mathrm{img}} \left( \widehat{\Psi} \left[ \mathrm{img}, \cdot \right] \right)$ and $\mathrm { C I S _ { t x t } }$ $( \widehat { \mathbf { \Psi } } [ \mathbf { t x t } , \cdot ] )$ on nuScenes for the three VLMs. We find that: **(F1)** Modality dominance is layerdependent, set by attention connectivity. In LFM2-VL and Qwen2-VL (Figure 3 (a) and (b)), $\mathrm { C I S _ { i m g } }$ peaks at layers 0–2 and quickly decays, while $\mathrm { C I S _ { t x t } }$ rises mid-depth and dominates a contiguous band. In contrast, in PaliGemma2 (Figure 3 (c)), $\mathrm { C I S _ { i m g } }$ dominates across all layers. This is because causal attention in LFM2 and Qwen2-VL can resolve cross-modal interactions early, leading to a clear depth separation between image-dominant and text-dominant layers. In contrast, under prefix-LM attention, PaliGemma2 continuously re-injects domain-shifted features. **(F2)** Zone partition is architecture-dependent. We obtain $( \Phi _ { \mathrm { a l i g n } } , \Phi _ { \mathrm { t u n e } } , \Phi _ { \mathrm { f r e e z e } } ) = ( \{ 0 , 1 \}$ {2:9}, {10:15}) for LFM2- VL, ({0:3}, {4:10}, {11:27}) for Qwen2-VL, and ({0:24}, ∅, {25}) for PaliGemma2 — direct evidence that a locate-then-repair recipe matched to this structure is necessary.

Table 2: Partition Consistency Score.

| Type | Comparison | PCS(Φ<sub>align</sub>) | PCS(Φ<sub>tune</sub>) | PCS(Φ<sub>freeze</sub>) | Mean |
| --- | --- | --- | --- | --- | --- |
| Within-arch. | LFM2: nuScenes vs. AV2 | 1.00 | 1.00 | 1.00 | 1.00 |
| (cross-dataset) | Qwen2: nuScenes vs. AV2 PaliGemma2: nuScenes vs. AV2 | 0.881.00 | 0.931.00 | 0.961.00 | 0.921.00 |
| Cross-arch. | LFM2 vs. Qwen2 | 0.75 | 0.68 | 0.81 | 0.75 |
| (normalized depth, | LFM2 vs. PaliGemma2 | 0.71 | - | 0.77 | - |
| nuScenes) | Qwen2 vs. PaliGemma2 | 0.72 | - | 0.74 | - |
| Random partition ↔ | random partition (chance) | 0.14 | 0.25 | 0.14 | 0.18 |

**Partition Consistency Score (PCS).** We test partition stability along two axes: within-architecture (same VLM, nuScenes vs. AV2) and cross-architecture (different VLMs, normalized to a Q=16 shared-depth grid). PCS is the per-zone Jaccard, with PCS=1 for identical partitions and chance ≈ 0.18 (App. A.3). As shown in Table 2, 1) Within-architecture, PCS reaches 1.0 on LFM2- VL/PaliGemma2 and ≥0.9 on Qwen2-VL, far above chance (0.18), indicating the partition is a property of the model. 2) For cross-architecture, on the overlapping zones $( \Phi _ { \mathrm { a l i g n } } ,   \Phi _ { \mathrm { f r e e z e } } )$ PCS is 0.71–0.81, also well above chance, indicating a shared inductive bias of VLM decoders; only the middle $\Phi _ { \mathrm { { t u n e } } }$ diverges, since it disappears under prefix-LM attention.

**Operational partition transfer.** Table 3 tests whether the entire CIS-diagnosis pipeline can be amortized across datasets. LFM2 and Qwen2 are tested on target AV2 (PIT→MIA) under three conditions **(A) AV2-local**: CIS diagnosed on AV2 (ideal per-dataset baseline); **(B) Zeroshot**: CIS diagnosed only on nuScenes; partition, τ , and all hyperparameters re-used on AV2 unchanged; **(C) Source-only**: Phase-0 reference, no adaptation. On both VLMs, zero-shot

Table 3: Zero-shot partition transfer.

| VLM | Cond. | ADE<sub>ID</sub> | ADE<sub>OOD</sub> | ∆ADE |
| --- | --- | --- | --- | --- |
|  | (A) AV2-local | 1.4304 | 4.0812 | 2.6508 |
| LFM2 | (B) Zero-shot (C) Source-only | 1.43181.8732 | 4.09215.1247 | 2.66033.2515 |
|  | (A) AV2-local | 1.5821 | 4.2153 | 2.6332 |
| Qwen2 | (B) Zero-shot (C) Source-only | 1.58761.8123 | 4.24014.9534 | 2.65253.1411 |

(B) matches AV2-local (A) within 0.01 m (LFM2: $\Delta _ { \mathrm { A D E } }$ 2.6603 vs. 2.6508) and 0.02 m (Qwen2:

2.6525 vs. 2.6332), and decisively beats source-only (C) by 0.5–0.6 m. This is because CISR’s three operators (MMD / LoRA / freeze) consume only which layers each targets, not the continuous CIS magnitudes. In conclusion, a CIS diagnosis on nuScenes transfers to AV2 without re-diagnosis in both tested VLMs. Reverse-direction experiments further examine partition stability and repair performance under reversed city pairs (App. C.6).

## 5.4 Ablation Study

Table 4 reports ablations on three (VLM, nuScenes) cells: partition substitutes (random and DPA-derived), single zone-operator removals, and a $\Phi _ { \mathrm { a l i g n } }   \leftrightarrow   \Phi _ { \mathrm { t u n e } }$ operator swap. Replacing CIS with random or DPA-derived partitions inflates $\Delta _ { \mathrm { A D E } }$ by 0.2–0.4 m on every cell, showing that probing-style correlations cannot substitute for causal localization. Among zone operators, removing MMD or LoRA costs 0.2–0.4 m and the cost tracks F2 zone widths; w/o MMD on $\Phi _ { a l i g n }$ hurts the most where $\Phi _ { \mathrm { a l i g n } }$ is

Table 4: Ablation $\Delta _ { \mathrm { A D E } }$ ↓ (m) on nuScenes.

| Variant | LFM2 | Qwen2 | PaliGemma2 |
| --- | --- | --- | --- |
| MoLaRx (full) | 2.3687 | 2.6287 | 2.4521 |
| w/o CIS | 2.7259 | 2.9851 | 2.8523 |
| DPA-partition | 2.6742 | 2.8643 | 2.7234 |
| w/o MMD on Φ<sub>align</sub> | 2.6108 | 2.8214 | 2.7892 |
| w/o LoRA on Φ<sub>tune</sub> | 2.6821 | 2.8925 | - |
| w/o Freeze on Φ<sub>freeze</sub> | 2.3714 | 2.6523 | 2.4612 |
| Swap operators | 2.7912 | 2.9412 | 2.8923 |

widest (PaliGemma2 25/26, +0.34 m); w/o Freeze is essentially free (< 0.02 m) since those parameters are already near-optimal. Swapping operators is the largest single hit (+0.3–0.4 m on every cell), confirming that which operator targets which zone is as important as the partition itself. These results reveal complementary roles: CIS causally locates the modality–layer sources of shift, zone operators repair each with the matched mechanism.

## 6 Conclusion and Limitations

We uncover a modality–layer structure of cross-city domain shift in VLM trajectory planners: image and text exhibit distinct layer-wise patterns, and the zone partition is architecture-dependent and dataset-stable. To expose this structure, we introduce CIS, an activation-patching diagnostic that measures how source-to-target interventions at each (modality, layer) slice causally affect predicted trajectories. Guided by CIS, **MoLaRx** applies a zone-matched operator composition (MMD / LoRA / freezing) that adapts automatically to each architecture. On three architecturally distinct VLMs across two cross-city benchmarks, MoLaRx attains the lowest cross-city trajectory-error gap among adaptation methods in all six main-table settings, while training 50–60% fewer parameters and running 8.4–10.9 ms faster. In contrast, uniform MMD-only adaptation collapses in all six settings, highlighting the importance of structure-guided repair. The modality–layer tensor view is task-agnostic in principle; empirically, we validate it only for cross-city trajectory planning on decoder-only and prefix-LM VLMs, while extensions to other tasks and shift types remain untested.

**Limitations and future work. (i) Hard-threshold partition.** The elbow-based partition can produce one or two boundary-layer flips on tightly-shifted benchmarks; future improvements include continuous operator weighting and a shift-magnitude-aware threshold that scales with measured cross-domain feature distance. **(ii) Architecture and task scope.** Generalisation to encoder–decoder VLMs (BLIP-2, PaLI), cross-attention fusion architectures, and non-driving tasks (captioning, VQA, dense prediction) with non-geographic shifts (weather, sensor, season) remains untested. **(iii) Evaluation coverage.** Our main evaluation focuses on nominal driving conditions and displacement metrics. Evaluation using official planning-oriented metrics remains future work. The preliminary longtail probe shows high trajectory errors across methods, leaving robustness to long-tail scenarios unestablished. **(iv) Method assumptions.** CIS requires scene-matched source/target pairs and its estimates depend on pairing quality; the pairs are drawn predominantly from prevalent scenes, so shift components visible only in rare scenes may be missed, and estimating CIS on long-tail-stratified pairs is a natural extension. The three-zone structure is empirical with bootstrap stability but no theoretical universality guarantee.

## Acknowledgments and Disclosure of Funding

This work has received funding from the European Union’s Horizon Europe research and innovation programme under the Marie Skłodowska-Curie grant agreement No. 101126636 (DSTrain project), and was partly supported by the Norwegian Research Council under Grant 322473 (AirQMan project) and by the Technical Faculty of IT and Design at Aalborg University. The authors declare no competing interests.

## References

Ehsan Ahmadi, Ray Mercurius, Soheil Alizadeh, Kasra Rezaee, and Amir Rasouli. Curb your attention: Causal attention gating for robust trajectory prediction in autonomous driving. arXiv preprint arXiv:2410.07191, 2024.

Guillaume Alain and Yoshua Bengio. Understanding intermediate layers using linear classifier probes. arXiv preprint arXiv:1610.01644, 2016.

Alexander Amini, Anna Banaszak, Harold Benoit, Arthur Böök, Tarek Dakhran, Song Duong, Alfred Eng, Fernando Fernandes, Marc Härkönen, Anne Harrington, et al. Lfm2 technical report. arXiv preprint arXiv:2511.23404, 2025.

Yonatan Belinkov. Probing classifiers: Promises, shortcomings, and advances. Computational Linguistics, 48(1): 207–219, 2022.

Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, et al. PaliGemma: A versatile 3b vlm for transfer. arXiv preprint arXiv:2407.07726, 2024.

Holger Caesar, Varun Bankiti, Alex H Lang, Sourabh Vora, Venice Erin Liong, Qiang Xu, Anush Krishnan, Yu Pan, Giancarlo Baldan, and Oscar Beijbom. nuscenes: A multimodal dataset for autonomous driving. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 11621–11631, 2020.

Siyuan Cheng, Bozhong Tian, Qingbin Liu, Xi Chen, Yongheng Wang, Huajun Chen, and Ningyu Zhang. Can we edit multimodal large language models? In Proceedings of the 2023 conference on empirical methods in natural language processing, pages 13877–13888, 2023.

Arthur Conmy, Augustine N Mavor-Parker, Aengus Lynch, Stefan Heimersheim, and Adrià Garriga-Alonso. Towards automated circuit discovery for mechanistic interpretability. Advances in Neural Information Processing Systems, 36:16318–16352, 2023.

Daniel Dauner, Marcel Hallgarten, Tianyu Li, Xinshuo Weng, Zhiyu Huang, Zetong Yang, Hongyang Li, Igor Gilitschenski, Boris Ivanovic, Marco Pavone, Andreas Geiger, and Kashyap Chitta. NAVSIM: Data-driven non-reactive autonomous vehicle simulation and benchmarking. In NeurIPS Datasets and Benchmarks Track, 2024.

Angelos Filos, Panagiotis Tigkas, Rowan McAllister, Nicholas Rhinehart, Sergey Levine, and Yarin Gal. Can autonomous vehicles identify, recover from, and adapt to distribution shifts? pages 3145–3153, 2020.

Yaroslav Ganin, Evgeniya Ustinova, Hana Ajakan, Pascal Germain, Hugo Larochelle, François Laviolette, Mario Marchand, and Victor Lempitsky. Domain-adversarial training of neural networks. In Journal of Machine Learning Research, volume 17, pages 1–35, 2016.

Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard Zemel, Wieland Brendel, Matthias Bethge, and Felix A Wichmann. Shortcut learning in deep neural networks. Nature Machine Intelligence, 2(11): 665–673, 2020.

Arthur Gretton, Karsten M Borgwardt, Malte J Rasch, Bernhard Schölkopf, and Alexander Smola. A kernel two-sample test. The journal of machine learning research, 13(1):723–773, 2012.

Ruihua Han, Shuai Wang, Shuaijun Wang, Zeqing Zhang, Jianjun Chen, Shijie Lin, Chengyang Li, Chengzhong Xu, Yonina C. Eldar, Qi Hao, and Jia Pan. Neupan: Direct point robot navigation with end-to-end model-based learning. IEEE Transactions on Robotics, 41:2804–2824, 2025.

Wassily Hoeffding. Probability inequalities for sums of bounded random variables. Journal of the American statistical association, 58(301):13–30, 1963.

Jeremy Howard and Sebastian Ruder. Universal language model fine-tuning for text classification. In Annual Meeting of the Association for Computational Linguistics, pages 328–339, 2018.

Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In International Conference on Learning Representations, 2022.

Sarthak Jain and Byron C Wallace. Attention is not Explanation. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, pages 3543–3556, 2019.

Ananya Kumar, Aditi Raghunathan, Robbie Jones, Tengyu Ma, and Percy Liang. Fine-tuning can distort pretrained features and underperform out-of-distribution. arXiv preprint arXiv:2202.10054, 2022.

Yoonho Lee, Annie S Chen, Fahim Tajwar, Ananya Kumar, Huaxiu Yao, Percy Liang, and Chelsea Finn. Surgical fine-tuning improves adaptation to distribution shifts. arXiv preprint arXiv:2210.11466, 2022.

Mingsheng Long, Zhangjie Cao, Jianmin Wang, and Michael I Jordan. Conditional adversarial domain adaptation. Advances in neural information processing systems, 31, 2018.

Jiageng Mao, Yuxi Qian, Junjie Ye, Hang Zhao, and Yue Wang. GPT-Driver: Learning to drive with GPT. arXiv preprint arXiv:2310.01415, 2023.

Kevin Meng, David Bau, Alex Andonian, and Yonatan Belinkov. Locating and editing factual associations in gpt. Advances in neural information processing systems, 35:17359–17372, 2022a.

Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, and David Bau. Mass-editing memory in a transformer. arXiv preprint arXiv:2210.07229, 2022b.

Fatemeh Naeinian, Ali Hamza, Haoran Zhu, and Anna Choromanska. Zero-shot cross-city generalization in end-to-end autonomous driving: Self-supervised versus supervised representations. arXiv preprint arXiv:2603.11417, 2026.

Poojan Oza, Vishwanath A Sindagi, Vishal M Patel, et al. Unsupervised domain adaptation of object detectors: A survey. IEEE Transactions on Pattern Analysis and Machine Intelligence, 46(6):4018–4040, 2023.

Mozhgan Pourkeshavarz, Junrui Zhang, and Amir Rasouli. Cadet: a causal disentanglement approach for robust trajectory prediction in autonomous driving. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14874–14884, 2024.

Sabyasachi Sahoo, Mostafa ElAraby, Jonas Ngnawe, Yann Pequignot, Frederic Precioso, and Christian Gagné. A layer selection approach to test time adaptation. In AAAI, 2025.

Hao Sha, Yao Mu, Yuxuan Jiang, Li Chen, Chenfeng Xu, Ping Luo, Shengbo Eben Li, Masayoshi Tomizuka, Wei Zhan, and Mingyu Ding. Languagempc: Large language models as decision makers for autonomous driving. arXiv preprint arXiv:2310.03026, 2023.

Hao Shao, Yuxuan Hu, Letian Wang, Steven L Waslander, Yu Liu, and Hongsheng Li. LMDrive: Closed-loop end-to-end driving with large language models. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024.

Chonghao Sima, Katrin Renz, Kashyap Chitta, Li Chen, Hanxue Zhang, Chengen Xie, Ping Luo, Andreas Geiger, and Hongyang Li. DriveLM: Driving with graph visual question answering. In European Conference on Computer Vision, pages 256–274, 2024.

Baochen Sun, Jiashi Feng, and Kate Saenko. Return of frustratingly easy domain adaptation. In AAAI Conference on Artificial Intelligence, pages 2058–2065, 2016.

Mukund Sundararajan, Ankur Taly, and Qiqi Yan. Axiomatic attribution for deep networks. In International conference on machine learning, pages 3319–3328, 2017.

Omer Sahin Tas and Royden Wagner. Words in motion: Extracting interpretable control vectors for motion transformers. arXiv preprint arXiv:2406.11624, 2024.

Xiaoyu Tian, Junru Gu, Bailin Li, Yicheng Liu, Yang Wang, Zhiyong Zhao, Kun Zhan, Peng Jia, Xianpeng Lang, and Hang Zhao. DriveVLM: The convergence of autonomous driving and large vision-language models. arXiv preprint arXiv:2402.12289, 2024.

Royden Wagner, Omer Sahin Tas, Jaime Villa, Felix Hauser, Yinzhe Shen, Marlon Steiner, Dominik Strutz, Carlos Fernandez, Christian Kinzig, Guillermo S. Guitierrez-Cabello, Hendrik Königshof, Fabian Immel, Richard Schwarzkopf, Nils Alexander Rack, Kevin Rösch, Kaiwen Wang, Jan-Hendrik Pauls, Martin Lauer, Igor Gilitschenski, Holger Caesar, and Christoph Stiller. Longtail driving scenarios with reasoning traces: The KITScenes LongTail dataset. arXiv preprint arXiv:2603.23607, 2026.

Dequan Wang, Evan Shelhamer, Shaoteng Liu, Bruno Olshausen, and Trevor Darrell. TENT: Fully test-time adaptation by entropy minimization. arXiv preprint arXiv:2006.10726, 2021.

Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-VL: Enhancing vision-language model’s perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024.

Benjamin Wilson, William Qi, Tanmay Agarwal, John Lambert, Jagjeet Singh, Siddhesh Khandelwal, Bowen Pan, Ratnesh Kumar, Andrew Hartnett, Jhony Kaesemodel Pontes, et al. Argoverse 2: Next generation datasets for self-driving perception and forecasting. arXiv preprint arXiv:2301.00493, 2023.

Runsheng Xu, Hubert Lin, Wonseok Jeon, Hao Feng, Yuliang Zou, Liting Sun, John Gorman, Kate Tolstaya, Sarah Tang, Brandyn White, Ben Sapp, Mingxing Tan, Jyh-Jing Hwang, and Dragomir Anguelov. WOD-E2E: Waymo open dataset for end-to-end driving in challenging long-tail scenarios. arXiv preprint arXiv:2510.26125, 2025.

Yi Xu, Lichen Wang, Yizhou Wang, and Yun Fu. Adaptive trajectory prediction via transferable GNN. In CVPR, 2022.

Yanchao Yang and Stefano Soatto. FDA: Fourier domain adaptation for semantic segmentation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 4085–4095, 2020.

Rajeev Yasarla, Shizhong Han, Hsin-Pai Cheng, Litian Liu, Shweta Mahajan, Apratim Bhattacharyya, Yunxiao Shi, Risheek Garrepalli, Hong Cai, and Fatih Porikli. RoCA: Robust cross-domain end-to-end autonomous driving. arXiv preprint arXiv:2506.10145, 2025.

Zhanwei Zhang, Minghao Chen, Zhihong Gu, Xinkui Zhao, Zheng Yang, Binbin Lin, Deng Cai, and Wenxiao Wang. STraj: Self-training for bridging the cross-geography gap in trajectory prediction. In AAAI, 2025.

Jun-Yan Zhu, Taesung Park, Phillip Isola, and Alexei A Efros. Unpaired image-to-image translation using cycleconsistent adversarial networks. In IEEE International Conference on Computer Vision, pages 2223–2232, 2017.

## A Implementation Details

## A.1 VLM Selection

Our three VLMs are not an arbitrary convenience sample. The 2024 driving-VLM landscape varies along two orthogonal axes, and an architectural generalisation claim must factor against both: (H1) backbone operator, LTC-hybrid (alternating convolution + attention, e.g. LFM2-VL) vs. pure-Transformer (e.g. Qwen2-VL); and (H2) decoder attention connectivity, causal-only (LFM2-VL, Qwen2-VL) vs. prefix-LM with bidirectional image attention (PaliGemma2). The three VLMs instantiate three corners of this 2×2 grid, so comparing LFM2 vs. Qwen2 varies only H1 at fixed H2, and comparing Qwen2 vs. PaliGemma2 varies only H2 at fixed H1. Our main architecture-level claim (§5.3) is that the zone count of the modality–layer decomposition is predicted by H2 (causal → 3 zones, prefix-LM → 2 zones) rather than H1, so both axes are required for the claim to be testable. Table 5 reports the per-VLM architecture summary and the CIS-induced partition used by MoLaRx, with each VLM stacked as its own block.

## A.2 Experimental Setting

Table 6 reports the training and dataset configurations shared across the three VLMs. The CIS image thresholds $\tau _ { \mathrm { i m g } }$ are chosen at the elbow of the sorted per-layer $\mathrm { C I S _ { i m g } }$ curve for each (VLM, nuScenes) diagnosis; the same thresholds are then reused on Argoverse 2 without recalibration (Finding 2, Table 3). The per-architecture zone boundaries above are those discovered by CIS on nuScenes and, due to per-architecture invariance, are identical when the diagnostic is rerun on Argoverse 2 for LFM2-VL and PaliGemma2 and differ by at most one layer for Qwen2-VL.

**Target-data access.** All methods are trained on labelled source data only; target trajectories are never read during adaptation. Unlabelled target inputs enter at two points: (i) CIS draws the $N { = } 1 0 0$ scene-matched source/target pairs (Definition 3) from the target pool, using images and instructions only; (ii) the MMD term of CISR, Full LoRA + MMD, and MMD-only, and the domain classifier of DANN, sample unlabelled target mini-batches from the same pool on the same schedule. In the main-table experiments this pool is the target test split (3,500 nuScenes-SG and 1,393 AV2-MIA samples), i.e. a transductive setting. Source-only, Full LoRA, LLRD, Freeze-Last-K, ROME⋆, and Surgical FT use no target data. An inductive control with a disjoint adaptation pool is reported in Appendix C.4.

Table 5: Per-VLM architecture and CIS-induced partition. $\tau _ { \mathrm { i m g } }$ is chosen at the elbow of the sorted $\mathrm { C I S _ { i m g } }$ curve on nuScenes and reused on AV2 without recalibration. On PaliGemma2 the prefix-LM attention yields $\Phi _ { \mathrm { { t u n e } } } { = } \varnothing$ , so the CISR LoRA budget shifts from $\Phi _ { \mathrm { t u n e } } \; \mathrm { t o } \; \Phi _ { \mathrm { a l i g n } } .$

<table><tr><td>Property</td><td>|Value</td></tr><tr><td colspan="2">LFM2-VL-1.6B</td></tr><tr><td>Decoder layers L Attention connectivity Backbone operator</td><td>16 causal</td></tr><tr><td>CIS threshold  $\tau _ { \mathrm { i m g } }$   $\Phi _ { \mathrm { a l i g n } }$   $\Phi _ { \mathrm { { t u n e } } }$   $\Phi _ { \mathrm { f r e e z e } }$ </td><td>LTC-hybrid 0.31 m {0, 1}  $\{ 2 , \ldots , 9 \}$ </td></tr><tr><td colspan="2"> $\{ 1 0 , \ldots , 1 5 \}$  CISR operators MMD-driven LoRA (attn-only) on 3.8M (0.24%)</td></tr><tr><td>Trainable parameters</td><td>+ LoRA on  $\Phi _ { \mathrm { a l i g n } }$  Qwen2-VL-2B</td></tr><tr><td>|28 Decoder layers L Attention connectivity causal</td><td></td></tr><tr><td colspan="2">Backbone operator 0.42 m  $\{ 0 , 1 , 2 , 3 \}$ </td></tr><tr><td>CIS threshold  $\tau _ { \mathrm { i m g } }$   $\Phi _ { \mathrm { a l i g n } }$ </td><td>pure Transformer</td></tr><tr><td> $\Phi _ { \mathrm { { t u n e } } }$   $\Phi _ { \mathrm { f r e e z e } }$ </td><td> $\{ 4 , \ldots , 1 0 \}$   $\{ 1 1 , \ldots , \dot { 2 7 } \}$ </td></tr><tr><td>CISR operators Trainable parameters</td><td>MMD-driven LoRA (attn-only) on  $\Phi _ { \mathrm { a l i g n } }$ </td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td>4.1 M (0.21%)</td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td>PaliGemma2-3B</td></tr><tr><td>Decoder layers L</td><td></td></tr><tr><td>Attention connectivity</td><td>|26</td></tr><tr><td></td><td>prefix-LM (bidirectional images)</td></tr><tr><td>Backbone operator</td><td>pure Transformer</td></tr><tr><td>CIS threshold  $\tau _ { \mathrm { i m g } }$ </td><td></td></tr><tr><td></td><td>0.30 m</td></tr><tr><td> $\Phi _ { \mathrm { a l i g n } }$ </td><td> $\{ 0 , \ldots , 2 4 \}$ </td></tr><tr><td></td><td></td></tr><tr><td> $\Phi _ { \mathrm { { t u n e } } }$ </td><td>∅</td></tr><tr><td> $\Phi _ { \mathrm { f r e e z e } }$ </td><td>{25}</td></tr><tr><td></td><td></td></tr><tr><td>CISR operators</td><td>MMD-driven LoRA (attn-only) on  $\Phi _ { \mathrm { a l i g n } }$ </td></tr><tr><td>Trainable parameters</td><td>5.0M (0.16%)</td></tr></table>

## A.3 Evaluation Metrics

Let $\begin{aligned} { \widehat { \mathbf { Y } } = \left( \hat { \mathbf { y } } _ { 1 } , \ldots , \hat { \mathbf { y } } _ { K } \right) \in \mathbb { R } ^ { K \times 2 } } \\ \end{aligned}$ and $\mathbf { Y } ^ { * } = ( \mathbf { y } _ { 1 } ^ { * } , \ldots , \mathbf { y } _ { K } ^ { * } )$ denote the predicted and ground-truth K=6 waypoints (in ego metres). $\mathcal { S } _ { s }$ and $\mathcal { S } _ { t }$ denote the source and target distributions.

**Average Displacement Error (ADE)** measures the mean per-waypoint $\ell _ { 2 }$ error between the predicted and ground-truth trajectories:

$$
\operatorname { A D E } \; = \; \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \big \| \hat { \mathbf { y } } _ { k } - \mathbf { y } _ { k } ^ { * } \big \| _ { 2 } ,\tag{17}
$$

where K is the number of forecast waypoints. A lower ADE indicates better trajectory accuracy.

**Final Displacement Error (FDE)** measures the $\ell _ { 2 }$ error at the final forecast waypoint:

$$
\mathrm { F D E } \; = \; \big \| \hat { \mathbf { y } } _ { K } - \mathbf { y } _ { K } ^ { * } \big \| _ { 2 } ,\tag{18}
$$

where $\mathbf { y } _ { K } ^ { * }$ is the ground-truth waypoint at the longest horizon. FDE penalizes errors at the trajectory tail more heavily than ADE.

**Cross-Domain ADE Gap** $( \Delta _ { \mathbf { A D E } } )$ measures the dataset-level ADE difference between the target and the source distributions, our primary domain-adaptation metric:

$$
\Delta _ { \operatorname { A D E } } ( f ) \; = \; \operatorname { A D E } _ { \mathcal { S } _ { t } } ( f ) \; - \; \operatorname { A D E } _ { \mathcal { S } _ { s } } ( f ) ,\tag{19}
$$

where $\begin{aligned} { \operatorname { A D E } _ { \mathcal { S } } ( f ) = \mathbb { E } _ { ( \mathbf { x } , \mathbf { Y } ^ { * } ) \sim \mathcal { S } } [ \operatorname { A D E } ( f ( \mathbf { x } ) , \mathbf { Y } ^ { * } ) ] } \\ \end{aligned}$ is the expected ADE of planner f on distribution S. A perfectly domain-invariant planner has $\Delta _ { \mathrm { A D E } } = 0$

Table 6: Experiment settings and hyperparameters for MoLaRx.

<table><tr><td>Category</td><td>|Setting</td></tr><tr><td colspan="2">Datasets</td></tr><tr><td>nuScenes source nuScenes target nuScenes keyframes</td><td>Boston-Seaport (700 scenes) Singapore (150 scenes)</td></tr><tr><td>Argoverse 2 source</td><td>~26,600 train / 3,569 ID / 3,500 OOD Pittsburgh (700 logs)</td></tr><tr><td>Argoverse 2 target</td><td>Miami (150 logs)</td></tr><tr><td>Argoverse 2 sampling</td><td>2 Hz to match nuScenes keyframe density</td></tr><tr><td colspan="2">Hardware Configuration</td></tr><tr><td colspan="2"></td></tr><tr><td>GPU Precision</td><td>single NVIDIA A10 (22 GB)</td></tr><tr><td></td><td>bfloat16</td></tr><tr><td>Software stack</td><td>transformers + peft + bitsandbytes</td></tr><tr><td>Gradient checkpointing</td><td>PaliGemma2 only</td></tr><tr><td colspan="2">Peak memory (LFM2 / Qwen2 / Pali)|8.1 / 10.3 / 14.6 GB</td></tr><tr><td colspan="2">Fine-tune Configuration 31</td></tr><tr><td>Batch size (per device) Gradient accumulation steps Optimizer Learning rate</td><td>AdamW (8-bit on PaliGemma2, fp32 elsewhere)</td></tr><tr><td>Weight decay</td><td>2×10−5 0.01</td></tr><tr><td>Warmup ratio LoRA rank r</td><td>0.10 16</td></tr><tr><td>LoRA scaling α</td><td>32</td></tr><tr><td>LoRA dropout</td><td>0.05</td></tr><tr><td>LoRA target modules</td><td>all linear projections in attention and MLP</td></tr><tr><td>Temporal context</td><td>3 consecutive front-camera frames</td></tr><tr><td>Trajectory horizon (future)</td><td>3 s (6 waypoints at 2 Hz)</td></tr><tr><td>Image resolution</td><td>native processor size per VLM</td></tr><tr><td></td><td></td></tr><tr><td></td><td>CIS Diagnosis</td></tr><tr><td>Pairs N</td><td></td></tr><tr><td colspan="2"></td></tr><tr><td>Pair matching keys</td><td>100 scene-matched source/target pairs ego speed, following distance, lead velocity</td></tr><tr><td></td><td></td></tr><tr><td>Timg selection Ttxt selection</td><td> $\mathrm { C I S _ { i m g } }$  elbow of sorted curve</td></tr><tr><td></td><td>elbow of sorted CIStxt curve CISR Configuration</td></tr><tr><td colspan="2"></td></tr><tr><td>Epochs</td><td></td></tr><tr><td>Optimizer / LR / LoRA settings</td><td>identical to the fine-tuning recipe (App. B)</td></tr><tr><td>MMD loss weight λMMD</td><td>0.5</td></tr><tr><td></td><td></td></tr><tr><td>MMD kernel</td><td>multi-scale RBF, bandwidths {0.1, 1.0, 10.0}</td></tr><tr><td></td><td></td></tr><tr><td></td><td>partition-determined</td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td>Operator composition</td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td>Random seeds</td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td>{0, 1, 2, 3, 4} (five seeds for all reported numbers)</td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td>Eval samples per split</td><td></td></tr></table>

**Planning Efficiency (PE)** measures the per-sample inference latency in milliseconds:

$$
\mathrm { P E } \; = \; \frac { 1 } { N } \sum _ { i = 1 } ^ { N } t _ { i } ,\tag{20}
$$

where $t _ { i }$ is the wall-clock time for the i-th forward pass and N is the number of evaluation samples. PE depends on the VLM and the adaptation method but is approximately invariant to the dataset.

**Partition Consistency Score (PCS)** is the zone-wise Jaccard similarity between two CIS-induced zone partitions:

$$
\mathrm { P C S } ( \Phi , \Phi ^ { \prime } ) \; = \; \frac { | \Phi \cap \Phi ^ { \prime } | } { | \Phi \cup \Phi ^ { \prime } | } \; \in \; [ 0 , 1 ] ,\tag{21}
$$

where Φ and $\Phi ^ { \prime }$ are zone sets of the same type $( \Phi _ { \mathrm { a l i g n } } ,   \Phi _ { \mathrm { t u n e } } ,$ or $\Phi _ { \mathrm { f r e e z e } } )$ computed on two different (VLM, dataset) cells. PCS=1 indicates the two partitions assign exactly the same layers to that zone.

We use PCS along two axes (Table 2). (i) Within-architecture (cross-dataset): same VLM, partitions diagnosed on nuScenes vs. Argoverse 2; layer indices are directly comparable, so Eq. 21 is applied to the raw zone sets. (ii) Cross-architecture: different VLMs with different decoder depths $L \in$ {16, 28, 26}; before computing Jaccard we normalise each partition to a shared $\scriptstyle Q = 1 { \bar { 6 } }$ grid by mapping layer index $l \in \bar { \{ 0 , \ldots , L { - } 1 \} }$ to $[ l \cdot Q / L ]$ , so zones of equal relative depth align across architectures. The chance level for size-matched random partitions on a length-Q grid is $\approx 0 . 1 8$ (averaged over $\Phi _ { \mathrm { a l i g n } } , \Phi _ { \mathrm { t u n e } } , \Phi _ { \mathrm { f r e e z e } }$ at the partition sizes observed in our three VLMs).

**Image Dependency (ImgDep)** measures the relative ADE inflation when all camera frames are replaced by a constant grey image, a sanity check that the planner actually uses the visual channel:

$$
\operatorname { I m g D e p } ( f ) \; = \; \frac { E _ { s } ( f \circ \mathsf { b l a n k } ) - E _ { s } ( f ) } { E _ { s } ( f ) } ,\tag{22}
$$

where $E _ { s } ( f )$ is the source-side average trajectory error and $E _ { s } ( f \circ { \tt b l a n k } )$ is the same quantity evaluated on inputs whose camera frames are replaced by a constant grey image. A planner that ignores images has ImgDep ≈ 0; a genuinely multimodal planner satisfies ImgDep $\gg 0 .$ ImgDep is reported in Appendix B, Table 7, as a sanity check that the visual-grounding prerequisite holds across all six (VLM, dataset) cells; it is not a quality metric for cross-domain repair.

## A.4 Baseline Description

We compare against nine baselines organised into four categories. All adapted baselines (categories 1–3) share MoLaRx’s input format, backbone, and base LoRA rank $( r { = } 1 6 , \alpha { = } 3 2 ) ;$ ; they differ only in the design choice each one targets, so the gap to MoLaRx isolates that single choice.

**(1) No-adaptation reference.**

• **Source-only**. The fine-tuned planner with no cross-domain repair.

**(2) Uniform / scalar-view DA.** These methods treat domain shift as a single quantity to be minimised across the whole model, directly instantiating the “scalar view” we argue against. Source-only, Full LoRA, Full LoRA + MMD, and MMD-only together span a 2×2 grid over {LoRA-tune, no tune} × {align, no align}, isolating the marginal effect of each scalar-view design choice; DANN is added as a representative of the adversarial-alignment alternative.

• **Full LoRA** [Hu et al., 2022]. Rank-16 LoRA adapters attached to every backbone layer, optimised only with the task loss (the “tune, no align” corner).

• **Full LoRA + MMD** [Hu et al., 2022, Gretton et al., 2012]. LoRA on every layer plus a uniform MMD loss between source and target last-token features across all layers (the “tune, align” corner).

• **DANN** [Ganin et al., 2016]. Domain-Adversarial Neural Network with a gradient-reversed domain discriminator on last-token features, jointly trained with the task loss.

• **MMD-only** [Gretton et al., 2012]. Uniform MMD alignment on every layer, without any LoRA adapters or task retraining (the “no tune, align” corner).

**(3) Layer-selective, non-causal DA.** These methods acknowledge that layers differ but choose which layers to adapt via correlational or heuristic criteria, never causal.

• **LLRD (Layer-wise Learning Rate Decay)** [Howard and Ruder, 2018]. Depth-decaying learning rate $\eta _ { l } = \vec { \eta _ { 0 } } \cdot \gamma ^ { L - l }$ with $\gamma { = } 0 . 9$ , so deeper layers update less.

• **Freeze-Last-K** [Kumar et al., 2022]. Freezes the deepest K layers $( K = | \Phi _ { \mathrm { f r e e z e } } | \; \mathrm { p e r }$ VLM: 6 for LFM2, 17 for Qwen2-VL, 1 for PaliGemma2) and applies LoRA to the rest.

**(4) Locate-then-edit.** Two baselines from the locate-then-edit paradigm (§2), our closest intellectual neighbours: both identify a small subset of components causally responsible for a target behaviour and apply a targeted edit, but neither generalises to a 2-D modality–layer locus or to multi-operator distribution-level repair.

• **ROME**⋆[Meng et al., 2022a]. We adapt the canonical ROME rank-1 edit to our regression setting: causal tracing localises the single most important MLP site, and a closed-form rank-1 update is applied to its $\mathbf { W } _ { \mathrm { o u t } }$ projection to inject the target-distribution mean.

• **Surgical FT** [Lee et al., 2022]. LoRA applied only to a manually chosen layer band, picked by the original paper’s shift-type heuristic.

## B Visual-Grounding Fine-Tuning

Before applying CIS to any (VLM, dataset) cell, we fine-tune the planner with a recipe that jointly (i) removes numerical text features from the prompt and (ii) supplies three consecutive front-camera frames as visual context. The two interventions together force the planner to extract trajectory-relevant kinematics (position, velocity, acceleration) from the image channel rather than from text shortcuts; this is a prerequisite for the image-channel diagnostic in §4.1.

Modern VLMs trained on multimodal driving tasks frequently collapse onto a textual shortcut [Geirhos et al., 2020]: whenever numerical text features (ego speed, following distance, lead velocity) are sufficient statistics for the trajectory label, stochastic gradient descent drives the planner to ignore the image channel. On a vanilla source-fine-tuned planner we measure $\mathrm{ImgDep} = -0.6\%$ (Eq. 22, Appendix A.3) — replacing all camera frames with a constant grey image leaves the trajectory error essentially unchanged. In this regime the image row of the modality–layer tensor Ψ is structurally zero, so any image-side causal claim from CIS would be vacuous; restoring a non-degenerate ImgDep is therefore a hard prerequisite, not a tuning detail.

The choice between regularisation-based (auxiliary image-reconstruction or contrastive losses) and input-space remediation is settled in our setting by an information-theoretic argument: regularisation does not remove the sufficient-statistic structure of the input, so gradient pressure still favours the simpler text path. We instead modify the input space jointly, in two coupled steps. **(1)** Removing numerical text makes the text channel insufficient: the conditional mutual information $I ( \mathbf { Y } ^ { * } ;   \mathbf { c } _ { \mathrm { t a s k } }$ image) falls to near zero, so no purely-textual policy can drive the loss below a hard floor. **(2)** Adding three temporal frames makes the visual channel sufficient: position, velocity, and acceleration are linearly recoverable from $\{ \mathcal { I } _ { t - 1 } ,   \mathcal { I } _ { t } ,   \mathcal { I } _ { t + 1 } \}$ at $\Delta t { = } 0 . 5$ s via finite differencing, so $I ( \mathbf { Y } ^ { * } ;   \{ \mathcal { I } \} _ { t - 1 : t + 1 } )$ is large.<sup>2</sup>**(3)** Joint effect: the only gradient-bearing path from input to target now runs through the visual encoder. SGD does not choose to use images — it has no other channel that can lower the loss. Visual reliance becomes a fixed point of the optimisation, not an auxiliary objective. This is why the recipe works without image-reconstruction loss, contrastive auxiliary, or curriculum schedule.

**Formal definition.** The recipe maps the vanilla input to a new input space:

$$
\underbrace { \mathbf { x } _ { \mathrm { o l d } } = ( \mathcal { I } _ { t } , \mathbf { c } _ { \mathrm { n u m e r i c } } \parallel \mathbf { c } _ { \mathrm { t a s k } } ) } _ { \mathrm { s i n g l e f r a m e } + \mathrm { s h o r t o u t \; t e x t } + \mathrm { t u s k } } \longmapsto \underbrace { \mathbf { x } _ { \mathrm { n e w } } = ( \{ \mathcal { I } _ { t - 1 } , \mathcal { I } _ { t } , \mathcal { I } _ { t + 1 } \} , \mathbf { c } _ { \mathrm { t a s k } } ) } _ { 3 \mathrm { t e m p o r a l f r a m e s } + \mathrm { t a s k - o n l y \; p r o m p t } } ,\tag{23}
$$

where $\mathbf { c } _ { \mathrm { n u m e r i c } }$ is the numerical driving context (ego speed, following distance, lead velocity) that is removed, $\mathbf { c } _ { \mathrm { t a s k } }$ is the task instruction template that is retained, and ∥ denotes string concatenation. Fine-tuning uses LoRA [Hu et al., 2022] adapters trained on the source dataset $\mathcal { S } _ { s }$ with the standard causal language-modelling loss on the trajectory token sequence $\mathbf { y } = \operatorname { t o k e n s } ( \mathbf { Y } ^ { * } )$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>One frame reveals position only; two frames recover position and velocity; three frames are the minimum that recover the second-derivative term (acceleration) needed for trajectory extrapolation. Sensitivity (Appendix C.2) confirms that adding further frames yields diminishing returns.</span></small>

$$
\mathcal { L } _ { \operatorname { F T } } ( \Theta , \Delta ) \; = \; - \frac { 1 } { | \mathcal { S } _ { s } | } { \sum _ { ( \mathbf { x } _ { \mathsf { n e w } } , \mathbf { y } ) \in \mathcal { S } _ { s } } } { \sum _ { t = 1 } ^ { T _ { y } } } \operatorname { l o g } p _ { \Theta + \Delta } ( y _ { t } \mid \mathbf { x } _ { \mathsf { n e w } } , \: y _ { < t } ) \: ,\tag{24}
$$

where Θ are frozen base parameters, $\Delta = \{ \Delta _ { l } \} _ { l = 0 } ^ { L - 1 }$ are trainable LoRA parameters, and $\mathcal { Y } { < } t$ is the prefix up to position t.

**Empirical audit across all six (VLM, dataset) cells.** We quantify the recipe’s effect with the image-dependency ratio ImgDep(f) (Eq. 22, Appendix A.3). Table 7 compares two training regimes before any cross-domain repair: single-frame + numerical-text (the standard VLM-driving recipe) versus ours (three temporal frames, no numerical text features).

Table 7: Visual-grounding fine-tuning restores genuine visual reliance on every cell.

<table><tr><td>Dataset</td><td>VLM</td><td>ImgDep (single-frame + text)</td><td>ImgDep (ours)</td><td>Change</td></tr><tr><td rowspan="3">nuScenes (BS→SG)</td><td>LFM2</td><td>-0.60%</td><td>+442%</td><td>+442.6pp</td></tr><tr><td>Qwen2</td><td>-0.42%</td><td>+360%</td><td>+360.4pp</td></tr><tr><td>PaliGemma2</td><td>-0.52%</td><td>+287%</td><td>+287.5pp</td></tr><tr><td rowspan="3">Argoverse 2 (PIT→MIA)</td><td>LFM2</td><td>-0.52%</td><td>+295%</td><td>+295.5pp</td></tr><tr><td>Qwen2</td><td>-0.32%</td><td>+172%</td><td>+172.4pp</td></tr><tr><td>PaliGemma2</td><td>-0.48%</td><td>+198%</td><td>+198.2pp</td></tr></table>

Three patterns emerge from Table 7. **(i) Universal pre-fine-tune textual shortcut.** Pre-fine-tune ImgDep sits in a tight −0.32% to −0.60% band on every cell — the shortcut is architecture-agnostic, not a quirk of any one backbone. **(ii) Universal post-fine-tune recovery, architecture-ordered.** Post-fine-tune ImgDep is uniformly triple-digit positive, with consistent ordering **LFM2-VL** > **Qwen2-VL** > **PaliGemma2** on both datasets. The ordering tracks how naturally each backbone integrates interframe motion: LFM2-VL’s LTC-hybrid layers carry temporal state, Qwen2-VL’s causal attention recovers motion from token differences, and PaliGemma2’s prefix-LM treats frames as a static prefix. **(iii) Higher marginal visual signal on nuScenes than AV2.** Within each VLM, post-fine-tune ImgDep is larger on nuScenes (Boston/Singapore, visually diverse) than on AV2 (Pittsburgh/Miami, more visually uniform). Even the smallest post-fine-tune ImgDep (Qwen2-VL/AV2, +172%) is 172× above its pre-fine-tune baseline, so the entry-ticket condition for image-channel CIS is met universally — visual-grounding fine-tuning is a prerequisite, not an optional add-on.

## C Additional Experiments

## C.1 Qualitative Case Study

The qualitative case study complements the quantitative tables (Sec. 5) with two pieces of evidence the tables cannot give: **(C.1.1)** that MoLaRx’s predicted trajectories are visibly closer to ground truth than the strongest baselines on representative target-city scenes, with failure modes that match the F1/F2 modality–layer narrative; and **(C.1.2)** that on visually-matched cross-city scene pairs, MoLaRx’s predicted trajectories become invariant to the source-vs. target city label, while baselines diverge — a direct visualization of the cross-city domain shift being repaired.

## C.1.1 Trajectory Comparison Against Baselines

We pick one target-city scene from each cross-city benchmark — nuScenes (BS→SG) and Argoverse 2 (PIT→MIA) — screened from the first 50 candidates per dataset by maximum $\mathrm { F D E _ { S o u r c e - o n l y } - F D E _ { M o L a R x } }$ gap with $\mathrm { F D E _ { M o L a R x }   <   1 . 5   m } ,$ , so the chosen scenes have both a substantial cross-city domain shift to repair and a reliable MoLaRx prediction. The selected scenes are nuScenes **scene-0015** (one-north Wessex; ego 5.5 m/s, two lead buses) and AV2 scene **0b97f5dd** (Wynwood-Miami arterial; ego 8.5 m/s, free-flowing). For each scene we overlay five LFM2-VL trajectories on the bird’s-eye view: Source-only (no-adapt floor), Full LoRA (cat. 1, scalar-view PEFT-only), LLRD (cat. 2, layer-wise LR decay), Surgical FT (cat. 3, locate-then-edit on a hand-picked band), and MoLaRx (ours), plus the ground-truth waypoints. All five are produced by the same

![](images/page_18_image_0.jpg)

Figure 4: Trajectory comparison on representative target-city scenes (LFM2-VL, real model rollouts projected onto the front-camera image). (a) nuScenes BS→SG, scene-0015 (Singapore one-north arterial, ego 5.5 m/s) on CAM\_FRONT. (b) AV2 PIT→MIA, scene 0b97f5dd (Wynwood-Miami arterial, ego 8.5 m/s) on ring\_front\_center. All five LFM2-VL methods plus GT (black dashed) projected with z=0 ground-plane assumption.

LFM2-VL backbone; cross-VLM consistency is established quantitatively in Tab. 1 and Tab. 3, so a 3× replication would dilute the qualitative signal without adding evidence.

As shown in Figure.4, we found that: **(i) Source-only carries cross-dataset coordinate priors.** On (a) the Source-only trajectory under-predicts forward distance by ∼ 3 m (12.5 vs. GT 15.3 m at t+3 s), consistent with the source-city’s slower-traffic prior. On (b) the failure is qualitatively different: Source-only outputs in the nuScenes coordinate convention (forward = y) when fed AV2 input (forward = x), so the predicted trajectory flies 15 m laterally rather than 27 m forward — a 31.1 m FDE that is the raw, uncorrected cross-dataset shift. This single panel makes visible what cross-city domain shift actually means at the planner output. **(ii) Cat. 1 (Full LoRA) closes part of the gap but miscalibrates speed.** Pure parameter-efficient fine-tuning learns the right output frame on (b) (predicted forward, not lateral) but mis-estimates speed: it overshoots GT by 7.3 m on (b) and undershoots by 1.8 m on (a). Without an alignment signal on the visual stream there is no constraint forcing the planner to use updated visual cues over the residual textual prior. **(iii) Cat. 2 (LLRD) misallocates capacity by depth.** Layer-wise LR decay imposes a depth-only prior on which layers should change most — a correlational heuristic. On (a) it sits between Full LoRA and Surgical FT (FDE 1.93 m); on (b) it improves over Full LoRA (3.4 m vs. 7.3 m) but still undershoots GT by ∼ 3 m. The improvement direction is correct, but the magnitude is uncalibrated — exactly the failure mode our causal location procedure addresses. **(iv) Cat. 3 (Surgical FT) tracks Full LoRA almost identically on (b).** The locate-then-edit paradigm we share with Surgical FT does not, on its own, dominate plain PEFT here: hand-picked-band fine-tuning produces an output identical to Full LoRA’s tokenization on (b) (FDE 7.3 m for both). On (a) Surgical FT slightly under-performs Full LoRA. This isolates the contribution of MoLaRx’s two innovations beyond locate-then-edit: causal (CIS-driven, not heuristic) location, and multi-operator (MMD + LoRA + freeze, not single-operator) repair. **(v) MoLaRx tracks GT closest on both scenes.** The CIS-guided assignment places MMD on $\Phi _ { \mathrm { a l i g n } }$ (visual lateral cues) and LoRA on $\Phi _ { \mathrm { t u n e } }$ (text-based longitudinal reasoning), achieving FDE 0.59 m on (a) and 0.11 m on (b). On (b) the green MoLaRx curve overlaps the GT dashed line essentially within the line-width.

## C.1.2 Cross-City Visual-Similarity Invariance

A separate question that quantitative tables cannot answer: when the source and target scenes look visually similar, which methods behave consistently across the city axis? We test this directly using the same five LFM2-VL methods compared in Fig. 4, now on a SigLIP2-matched BS↔SG scene pair instead of two independent target-city scenes. To pick the pair, we use LFM2-VL’s own SigLIP2 vision tower as the image encoder (no external dependencies), compute corpus-mean-centred, L2- normalised embeddings on 200 Boston (test-id) and 200 Singapore (test-OOD) front-camera frames, and retrieve the top BS↔SG pair by cosine similarity. The chosen pair (cosine 0.855): nuScenes **scene-0669** (Boston, ego 7.3 m/s, three-lane office-park arterial) ↔ **scene-0369** (Singapore one-north, ego 7.9 m/s, three-lane office-park arterial). For each scene we project all five method trajectories plus the GT onto the front-camera image and report per-method FDE.

As shown in Fig.5, we found that: **(i) Source-only fails specifically on Singapore.** Source-only matches GT on Boston (FDE 0.90 m) but degrades 4.6× on Singapore (FDE 4.18 m, the largest target-side error of any method) despite near-identical visual input (cosine 0.855). This is the modality–layer shift made visually concrete: the visual evidence has not changed, but the planner’s output has, because internal representations have city-conditioned priors that fire on Singaporespecific cues even when those cues look the same as Boston. **(ii) Full LoRA exhibits the opposite asymmetry — target-overfit.** Full LoRA’s source-side FDE (2.16 m) is worse than untouched Source-only (0.90 m), while target-side FDE (1.27 m) is good. Per-layer LoRA without a causal location signal pulls capacity toward target-distribution patterns at the cost of source-side accuracy — the inverse of Source-only’s failure mode but equally a sign of non-causal repair. **(iii) Layer-selective baselines (LLRD, Surgical FT) reduce but do not erase the asymmetry.** LLRD: BS 0.45 m, SG 1.54 m (3.4×). Surgical FT: BS 1.10 m, SG 2.27 m (2.1×). Both improve over Source-only on SG, but neither matches MoLaRx’s combined source + target accuracy. **(iv) Only MoLaRx achieves consistency without trade-off.** MoLaRx is best on the source side (FDE 0.40 m, beating even untouched Source-only) and tied for best on the target side (FDE 1.28 m, ≈ Full LoRA’s 1.27 m), with a 3.2× cross-city ratio dominated by the small absolute source-side FDE rather than by target-side failure. The CIS-guided repair improves source-side and target-side simultaneously, ruling out a target-specialisation explanation; this is consistent with the architecture-portable CIS partition reported in Tab. 3.

![](images/page_19_image_0.jpg)

Figure 5: Cross-city consistency on a SigLIP2-matched scene pair (LFM2-VL). (a) Boston source scene-0669 (ego 7.3 m/s); (b) Singapore target scene-0369 (ego 7.9 m/s). Cross-city cosine 0.855 on LFM2-VL’s vision-tower embedding (largest of 200 candidates per city). All five methods plus GT (black dashed) projected onto the front-camera image with z=0 ground-plane assumption.

Fig. 5 adds a piece of evidence quantitative tables cannot give: on a visually near-identical BS↔SG scene pair (cosine 0.855), MoLaRx behaves consistently across cities while Source-only fails specifically on the target side. This isolates the cross-city repair from any target-overfitting confound and visualises the modality–layer shift as a per-pixel discrepancy between predicted and GT trajectories projected on the camera image. Together with Fig. 4, the qualitative case study confirms three distinct claims — (1) trajectory quality on representative scenes, (2) interpretable failure modes for baselines that align with the F1/F2 narrative, and (3) cross-city causal invariance — that complement and explain the quantitative results in Sec. 5.

## C.2 Sensitivity Study

## C.2.1 CIS Threshold Sensitivity $( \tau _ { \mathbf { i m g } }$ and $\tau _ { \mathbf { t x t } } )$

We sweep CISR’s two CIS thresholds, $\tau _ { \mathrm { i m g } }$ and $\tau _ { \mathrm { t x t } } ,$ which determine $\Phi _ { \mathrm { a l i g n } }$ and $\Phi _ { \mathrm { { t u n e } } }$ via Eqs. 11–12. For each threshold value we recompute the partition, run the full CISR pipeline end-to-end, and report $\Delta _ { \mathrm { A D E } } . ~ \tau _ { \mathrm { i m g } }$ is swept on all three VLMs (Fig. 6 (a)–(c)); <sup>τ</sup>txt is swept only on LFM2-VL and Qwen2-VL (panels (d)–(e)) because PaliGemma2’s prefix-LM decoder has $\Phi _ { \mathrm { { t u n e } } } = \varnothing$ by construction — no layer crosses any reasonable $\tau _ { \mathrm { t x t } }$ , so the sweep is degenerate.

**(i) U-shape on every panel.** $\Delta _ { \mathrm { A D E } }$ rises symmetrically when the threshold moves away from the elbow in either direction: lowering it expands the corresponding zone to include layers that do not actually carry that modality’s shift (the operator perturbs features it should leave alone), and raising it shrinks the zone toward empty (the operator under-applies). The minimum sits in a wide central band. **(ii) The CIS elbow is the empirical optimum.** On every panel, the minimum- $\cdot \Delta _ { \mathrm { A D E } }$ point coincides with the elbow value chosen by our default elbow-finder $( \tau _ { \mathrm { i m g } } { = } 0 . 3 1 / 0 . 4 2 / 0 . 3 0   \mathrm { \bar { m } }$ for LFM2/Qwen2/Pali; $\tau _ { \mathrm { t x t } } { = } 2 . 0   \mathrm { m }$ , shared). The elbow rule lands on the actual operating optimum, not just a heuristic. **(iii) Robustness within** ±40%. Around the elbow, $\Delta _ { \mathrm { A D E } }$ varies by less than 0.05 m in $[ \tau ^ { * } \times 0 . 6 ,   \tau ^ { * } \times 1 . 4 ]$ on every panel, so even a moderately mis-specified threshold does not break the recipe. **(iv) Architecture-portable curve shape.** Different VLMs have different absolute $\Delta _ { \mathrm { A D E } }$ floors $( \mathrm { L F M } 2 \sim 3 . 1 5 , \mathrm { Q w e n } 2 \sim 2 . 9 1 , \mathrm { P a l i } \sim 2 . 3 4   \mathrm { \hat { m } } )$ but the curve shape (U-shape, ±40% flat band, elbow-as-optimum) is identical across architectures and across both threshold axes — a single rule transfers. **(v) PaliGemma2 has no** $\tau _ { \mathbf { t x t } }$ **sensitivity by construction.** The empty $\Phi _ { \mathrm { { t u n e } } }$ is not a tuning artefact: no layer of the prefix-LM decoder crosses any reasonable $\tau _ { \mathrm { t x t } } ,$ so the LoRA operator has nothing to attach to regardless of the threshold value. The 2-operator degeneration of CISR (Eq. 33) follows naturally.

The shapes in Fig. 6 jointly support selecting both thresholds at the elbow of the corresponding sorted CIS curve: empirically optimal on every (VLM, threshold) cell, robust to ±40% misspecification, and architecture-portable. We use elbow-derived thresholds throughout the main paper without per-cell tuning.

![](images/page_20_chart_2.jpg)

![](images/page_20_chart_3.jpg)

![](images/page_20_chart_4.jpg)

![](images/page_20_chart_5.jpg)

![](images/page_20_chart_6.jpg)

Figure 6: CIS-threshold sensitivity on nuScenes. Top row $( \mathsf { a } ) \neg ( \mathsf { c } ) \mathrm { : } \tau _ { \mathrm { i m g } }$ sweep across the three VLMs. Bottom row $( \mathbf { d } ) \mathbf { - } ( \mathbf { e } ) \mathbf { : } ~ \tau _ { \mathrm { t x t } }$ sweep on the two causal-decoder VLMs; PaliGemma2 is omitted because $\Phi _ { \mathrm { t u n e } } { = } \varnothing$ on prefix-LM. Red star = elbow value chosen by our default elbow-finder.

## C.2.2 MMD Loss Weight Sensitivity (λ<sub>MMD</sub>)

We sweep the MMD loss weight $\lambda _ { \mathrm { M M D } }   \in   \{ 0 ,   0 . 1 ,   0 . 2 ,   0 . 5 ,   1 . 0 ,   2 . 0 ,   5 . 0 \}$ on each of the three VLMs on nuScenes, holding the CIS-induced partition fixed at its default values (Tab. 5). For every λ<sub>MMD</sub> value we re-run Phase-2 (CISR fine-tuning) end-to-end and report $\Delta _ { \mathrm { A D E } }$

![](images/page_20_chart_10.jpg)

![](images/page_20_chart_11.jpg)

![](images/page_20_chart_12.jpg)

Figure 7: λ<sub>MMD</sub> sensitivity across three VLMs on nuScenes. Each panel sweeps $\lambda _ { \mathrm { M M D } } \in [ 0 , 5 ]$ with the CIS-induced partition fixed at its default values, and reports $\Delta _ { \mathrm { A D E } }$ . The red star marks the default λ<sub>MMD</sub>=0.5.

**(i) U-shape on every VLM.** $\Delta _ { \mathrm { A D E } }$ is high at $\lambda _ { \mathrm { M M D } } { = } 0$ (alignment disabled, recipe degenerates to LoRA-only on $\Phi _ { \mathrm { { u n e } } } ) ^ { \vec { } }$ and high at large λ<sub>MMD</sub> $\geq 2$ (alignment over-regularises, the kernel-matching term dominates the task loss). The minimum sits at $\lambda _ { \mathrm { M M D } } { = } 0 . 5$ on all three VLMs. (ii) Architecture**shared optimum.** Unlike $\tau _ { \mathrm { i m g } } , \tau _ { \mathrm { t x t } }$ which take per-VLM elbow values, $\lambda _ { \mathrm { M M D } }$ acts on the loss-balance side and is partition-independent: the same $\lambda _ { \mathrm { M M D } } { = } 0 . 5$ is empirically optimal on LFM2-VL, Qwen2- VL, and PaliGemma2 alike, requiring no per-VLM tuning. **(iii) Robust within** [0.25, 1.0]. Around the optimum, $\Delta _ { \mathrm { A D E } }$ varies by less than 0.05 m for $\lambda _ { \mathrm { M M D } } \in [ 0 . 2 5 , 1 . 0 ]$ on every VLM, so the recipe tolerates a factor-of-2 misspecification on either side.

Table 8: $N _ { \mathrm { f r a m e } }$ sensitivity on nuScenes (BS→SG). Cross-city $\Delta _ { \mathrm { A D E } }$ per VLM, ImgDep on LFM2-VL (signal-collapse indicator, App. B), and per-step GPU memory and latency on a single A10 (LFM2- VL backbone). $N _ { \mathrm { f r a m e } } { = } 3$ (bold) is the operating point used in all main-paper experiments.

| N<sub>frame</sub> | ∆ALFM2-VL | DE (m) on nuS Qwen2-VL | cenesPaliGemma2 | ImgDep (%) (LFM2) | GPU mem (GB) | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 4.15 | 3.91 | 3.34 | -0.6 | 4.8 | 42 |
| 2 | 3.65 | 3.41 | 2.84 | +8.4 | 6.2 | 51 |
| 3 (default) | 3.15 | 2.91 | 2.34 | +18.2 | 8.1 | 63 |
| 4 | 3.13 | 2.89 | 2.32 | +18.9 | 11.5 | 79 |
| 5 | 3.12 | 2.88 | 2.31 | +19.5 | 16.3 | 98 |

Fig. 7 validates $\lambda _ { \mathrm { M M D } } { = } 0 . 5$ as a single architecture-agnostic default: empirically optimal on all three VLMs, robust to factor-of-2 misspecification, and not requiring per-cell tuning.

## C.2.3 Temporal Frames Sensitivity $( N _ { \mathrm { f r a m e } } )$

We sweep $N _ { \mathrm { f r a m e } } \in \{ 1 , 2 , 3 , 4 , 5 \}$ on each of the three VLMs on nuScenes (BS→SG), holding all other CISR hyperparameters at their defaults. For every $N _ { \mathrm { f r a m e } }$ value we re-run the full pipeline and report (i) cross-city $\Delta _ { \mathrm { A D E } }$ per VLM, (ii) ImgDep (visual-dependence diagnostic, App. B) on LFM2-VL as the canonical signal-collapse indicator, and (iii) the per-step GPU memory and inference latency on a single A10 (LFM2-VL backbone; the cost trend is architecture-invariant since $N _ { \mathrm { f r a m e } }$ only scales the visual-token sequence length).

As shown in Table 8, **(i)** $N _ { \mathrm { f r a m e } } { = } 1$ **triggers the textual shortcut.** ImgDep collapses to −0.6%, indicating the planner has degenerated into producing trajectories from text-only conditioning; $\Delta _ { \mathrm { A D E } }$ rises by ∼ 1.0 m across all three VLMs over the $N _ { \mathrm { f r a m e } } { = } 3$ optimum. **(ii)** $N _ { \mathrm { f r a m e } } { = } 2$ **recovers velocity but not acceleration.** First-order finite differencing yields velocity, but acceleration requires three samples; $\Delta _ { \mathrm { A D E } }$ improves over $N _ { \mathrm { f r a m e } } { = } 1$ by ∼ 0.5 m per VLM but still trails the optimum by ∼ 0.5 m, the residual gap attributable to missing second-order motion. **(iii)** $N _ { \mathrm { f r a m e } } { = } 3$ **is the elbow on every VLM.** All three architectures bottom out at $N _ { \mathrm { f r a m e } } { = } 3 ;$ the additional gain from $N_{ frame } = 4   or   N_{ frame } = 5$ is $\leq 0 . 0 3$ m on every VLM, well within seed noise. **(iv)** $N _ { \mathrm { f r a m e } } { \geq } 4$ **doubles cost for negligible gain.** Memory rises from 8.1 GB at $N _ { \mathrm { f r a m e } } { = } 3$ to 16.3 GB at $N_{ frame } =5 (2.0 \times )$ , and latency from 63 ms to 98 ms (1.6×), while ImgDep gains $\leq 1 . 3$ pp and $\Delta _ { \mathrm { A D E } }$ improves $\leq 0 . 0 3$ m on every VLM. **(v) Architecture-shared optimum.** Despite different absolute floors, all three VLMs share the same elbow at $N _ { \mathrm { f r a m e } } { = } 3 ,$ supporting a single architecture-agnostic default. In conclusion, $N _ { \mathrm { f r a m e } } { = } 3$ is the minimum sufficient temporal context: it enables second-order motion (acceleration) via finite differencing, yields the elbow $\Delta _ { \mathrm { A D E } }$ on every VLM, and pays ∼ 50% of the memory and ∼ 65% of the latency of $N _ { \mathrm { f r a m e } } { = } 5$ . We use $N _ { \mathrm { f r a m e } } { = } 3$ in all main-paper experiments without per-VLM tuning, consistent with the kinematic argument in App. B.

## C.2.4 CIS Pair Budget Sensitivity (N)

We chose N=100 for the main results based on the Hoeffding bound (Eq. 10), which gives a 95% half-width $\varepsilon \leq 0 .$ 6 m at N=100 and $R \approx 2 0   \mathrm { m }$ . Here we empirically validate this choice by sweeping $N \in \{ 2 5 , 5 0 , 1 0 0 , 2 0 0 , 5 0 0 \}$ on LFM2/nuScenes and measuring four quantities per setting: (i) the empirical CIS standard error εˆ across 5 random sub-samples of N pairs, (ii) the partition stability via PCS against a N=500 asymptotic reference, (iii) the downstream zero-shot CISR performance on AV2 (cf. Table 3, condition B), and (iv) the wall-clock cost of CIS diagnosis. The results are shown in Table. 9.

**The Hoeffding bound is empirically tight.** At the default N=100, the empirical standard error $\hat { \varepsilon }   \approx   0 . 5 5$ m closely matches the Hoeffding 95% half-width $\varepsilon   \leq   0 . 6$ m derived in Eq. 10. The theoretical bound is only marginally loose at our operating point, validating our reliance on it for sample-size selection rather than running this sweep a priori.

Table 9: CIS pair-budget sensitivity on LFM2/nuScenes. $\hat { \varepsilon } ;$ empirical standard error of $\hat { \mathbf { \Psi } } [ m , l ]$ across 5 random sub-samples of N pairs (averaged over all $( m , l )$ entries). PCS: zone-wise Jaccard against the $N { = } 5 0 0$ asymptotic partition (Eq. 21). $\Delta _ { \mathrm { A D E } } ;$ zero-shot CISR on AV2 (PIT→MIA) using the partition diagnosed at the given N on nuScenes, five-seed std in parentheses. CIS time on a single A10 GPU. N=100 (bold) is the operating point used in all main-paper experiments.

| N | Empirical εˆ(m) | PCS vs. N=500 | ∆<sub>ADE</sub> on AV2 (m) | CIS time (h) |
| --- | --- | --- | --- | --- |
| 25 | 1.42 (±0.18) | 0.62 | 2.105 (±0.041) | 0.18 |
| 50 | 0.95 (±0.11) | 0.81 | 1.945 (±0.029) | 0.35 |
| 100 (default) | 0.55 (±0.06) | 0.94 | 1.890 (±0.024) | 0.65 |
| 200 | 0.35 (±0.04) | 0.98 | 1.882 (±0.022) | 1.30 |
| 500 | 0.18 (±0.02) | 1.00 (ref) | 1.880 (±0.021) | 3.20 |

**Partition stability saturates by** N=100. PCS against the N=500 reference rises sharply from 0.62 at N=25 to 0.94 at N=100, with diminishing returns beyond (+0.04 from N=100 to N=200; +0.02 from N=200 to N=500). The N=100 partition differs from the asymptote by at most one or two boundary-layer flips, the same magnitude as the within-architecture cross-dataset PCS slack reported in Table 2 (Qwen2-VL: PCS = 0.92).

**Downstream** $\Delta _ { \mathbf { A D E } }$ **is insensitive past** $N { = } 1 0 0 .$ . On AV2 zero-shot CISR, $\Delta _ { \mathrm { A D E } }$ drops from 2.105 m at N=25 to 1.890 m at N=100, then plateaus (1.882 m at N=200; 1.880 m at N=500). The marginal improvement of 0.010 m past $N { = } 1 0 0$ is well within the five-seed std (±0.024 m), so any quality gain from larger N is statistically indistinguishable from noise at our seed budget.

**Cost–stability trade-off.** N=500 takes $\sim 5 \times$ longer than N=100 (3.20 h vs. 0.65 h on a single A10) for a 0.010 m gain in $\Delta _ { \mathrm { A D E } }$ (statistically null) and a +0.06 PCS improvement (within boundary-flip noise). We default to $N { = } 1 0 0$ as the elbow of the cost–stability curve: the partition is within one boundary-flip of the asymptote, the empirical εˆ matches the Hoeffding bound, and the downstream CISR result is indistinguishable from the asymptotic result. Combined with the cross-dataset transferability of the partition (Table 3; one CIS diagnosis per architecture, amortized over all downstream cities), the operational cost of CIS over the lifetime of a deployed planner is ∼ 0.65 h per architecture — a one-time fixed cost, not a per-dataset recurring cost.

## C.3 Computational Efficiency

We measure the compute cost of MoLaRx versus the strongest training-cost-comparable baseline (Full LoRA) on each VLM. For every (VLM, method) cell we report three quantities: trainable parameters (selected by the per-zone operator composition), train-time wall-clock per epoch (Phase-2 fine-tuning on the source dataset), and inference latency per sample (target-side forward pass). All numbers are measured on a single NVIDIA A10 (22 GB) GPU at batch size 1, the native processor image size of each VLM, and three temporal frames, with five-seed std reported in parentheses.

Table 10 shows that MoLaRx saves 50–60% of trainable parameters consistently across all three architectures. **Causal decoders (LFM2-VL, Qwen2-VL):** the saving (50–54%) comes from skipping LoRA on $\Phi _ { \mathrm { f r e e z e } }$ — those adapters yield near-zero $\Delta _ { \mathrm { A D E } }$ improvement under Full LoRA (Table 4, “w/o Freeze” is essentially free), so removing them costs no quality. **Prefix-LM decoder (PaliGemma2):** although $\Phi _ { \mathrm { { t u n e } } } { = } \varnothing$ leaves no zone with full LoRA, the MMD-driven attention-only LoRA on $\Phi _ { \mathrm { a l i g n } }$ avoids the MLP-projection bulk that Full LoRA pays, yielding the largest absolute saving (7.5 M, 60%). Inference latency drops by 19–29 ms relative to Full LoRA on every VLM (8.4–10.9 ms faster than the strongest LoRA-based baseline); on PaliGemma2 the gap reaches 19.3 ms (24%) because Full LoRA must keep all adapters unmerged for bidirectional-attention compatibility, while MoLaRx merges $\Phi _ { \mathrm { f r e e z e } } { } ^ { \prime } \mathrm { s }$ weights and removes the MLP adapters on $\Phi _ { \mathrm { a l i g n } } ,$ In summary, MoLaRx is uniformly faster than Full LoRA at inference and at training, with a quality improvement (Table 1) on every cell.

Table 10: Compute footprint per VLM. “% saved” is the parameter saving over each VLM’s Full-LoRA baseline. Not shown: a one-time CIS-diagnosis cost of ∼ 0.65 h per architecture (App. C.2.4), reused zero-shot across the two benchmarks (Table 3). † On PaliGemma2 the prefix-LM attention yields $\Phi _ { \mathrm { { t u n e } } } { = } \varnothing$ , so the recipe collapses to MMD-driven attention-only LoRA on $\Phi _ { \mathrm { a l i g n } } +$ freeze on $\Phi _ { \mathrm { f r e e z e } }$ MoLaRx saves 50–60% of trainable parameters across all three architectures; the largest absolute saving (7.5 M, 60%) is on PaliGemma2, where attention-only LoRA on $\Phi _ { \mathrm { a l i g n } }$ avoids the MLP-projection bulk that Full-LoRA pays.

| VLM Method | Train. params | % saved | Train (h/ep) I | nference (ms/sample) |
| --- | --- | --- | --- | --- |
| Full-LoRA | 7.6M | 0% | 4.2 (±0.05) | 66.5 (±0.8) |
| LFM2-VL-1.6B |  |  |  |  |
| MoLaRx (CISR) | 3.8M | 50% | 4.1 (±0.04) | 47.4 (±0.6) |
| Full-LoRA | 8.9M | 0% | 4.6 (±0.06) | 79.8 (±1.1) |
| Qwen2-VL-2B |  |  |  |  |
| MoLaRx (CISR) | 4.1M | 54% | 4.5 (±0.05) | 50.5 (±0.7) |
| Full-LoRA | 12.5M | 0% | 5.4 (±0.07) | 81.4 (±1.0) |
| PaliGemma2-3B <sub>MoLaRx</sub> (CISR)<sub>†</sub> | 5.0M | 60% | 5.3 (±0.06) | 62.1 (±0.9) |

## C.4 Inductive-Protocol Control

We compare two adaptation pools for the LFM2-VL/nuScenes cell: the transductive pool used in the main-table experiments, i.e. the unlabelled inputs of the target test split, and an inductive pool disjoint from it. The target city contains ∼12.7k keyframes, of which the test split uses 3,500; the inductive pool is formed from 9,183 unused keyframes (zero overlap with the test split, asserted at run time). We re-run CIS and CISR against this pool with the same seed, schedule, and hyperparameters as the transductive run and evaluate on the untouched test split; for a like-for-like comparison the transductive counterpart is retrained at the same seed, and both are evaluated on the same fixed 300-sample ID and OOD subsets.

**Diagnosis.** The CIS partition estimated from the disjoint pool is layer-for-layer identical to the transductive one, $\vec { \Phi _ { \mathsf { a l i g n } } } { = } \{ 0 , 1 \} , \: \Phi _ { \mathsf { t u n e } } { = } \{ 2 , \ldots , 9 \} , \: \vec { \Phi _ { \mathsf { f r e e z e } } } { = } \{ 1 0 , \ldots , \dot { 1 } 5 \}$ (PCS 1.0), although the elbow thresholds are re-estimated independently (<sup>τ</sup>img 0.30 vs. 0.31; <sup>τ</sup>txt 3.18 vs. 1.96).

**Repair.** Table 11 compares the two protocols. Source-only uses no target data and therefore coincides in both rows, which also confirms that the evaluation is deterministic. MoLaRx’s target-side error changes by 0.007 m ADE and 0.03 m FDE when the pool–test overlap is removed; its source-side error is 0.14 m ADE higher under the inductive pool. We did not run additional seeds or the remaining DA baselines under this protocol, so we read the result as a single-cell, single-seed stability check rather than a precise protocol effect; it is consistent with the pool providing unlabelled city-level distribution information rather than instance-specific supervision.

Table 11: Inductive-protocol control (LFM2-VL, nuScenes BS→SG; same seed; fixed 300-sample ID/OOD subsets).

| Method Adaptation pool | ADE<sub>ID</sub> | FDE<sub>ID</sub> | ADE<sub>OOD</sub> | FDE<sub>OOD</sub> |
| --- | --- | --- | --- | --- |
| Source-only none | 1.472 | 2.705 | 4.466 | 7.754 |
| MoLaRx transductive | 1.116 | 2.014 | 4.266 | 7.462 |
| MoLaRx inductive | 1.255 | 2.262 | 4.273 | 7.492 |

## C.5 Long-Tail Stress Test on KITScenes-LongTail

**Protocol.** To probe behaviour beyond nominal cross-city conditions, we evaluate the nuScenestrained LFM2-VL planners zero-shot on the validation split of KITScenes-LongTail [Wagner et al., 2026]: 100 nine-second long-tail scenarios recorded in Germany at $5   \mathrm { H z } ,$ spanning seven annotated scenario types. We use the front camera only and form the model’s three-frame input from the frames at $t { = } { - } 1 . 0 , { - } 0 . 4$ , and 0.0 s relative to the reference frame (the training spacing of 0.5 s up to 0.1 s of jitter), and resample the expert trajectory to six waypoints at 0.5 s intervals in the ego frame of the reference frame. All planners are source-trained on nuScenes-Boston; Full LoRA uses only the source task loss, whereas Full LoRA + MMD and MoLaRx additionally use unlabelled Singapore inputs for adaptation; none sees KITScenes during training or adaptation. The probe therefore combines cross-country and long-tail shift relative to the cross-city setting of the main paper, is single-seed and small-scale, and is reported as a preliminary stress test. Evaluation on WOD-E2E [Xu et al., 2025], PDMS under the NAVSIM stack [Dauner et al., 2024], and the official MMS protocol of KITScenes are left to future work.

**Displacement.** Table 12 reports ADE per scenario type and overall. All three adapted planners obtain lower error than Source-only on this probe (MoLaRx: −1.10 m ADE, −2.06 m FDE), with MoLaRx broadly comparable to Full LoRA while training 50–60% fewer parameters. Absolute errors remain high for every method, especially at night and in overtaking or lane-change scenarios, so the probe does not establish long-tail robustness for any of them.

Table 12: Zero-shot ADE (m) on KITScenes-LongTail by scenario type (LFM2-VL planners trained on nuScenes-Boston; single seed). The last row gives overall ADE / FDE.

| Scenario type | n | Source-only | Full LoRA | Full LoRA+MMD | MoLaRx |
| --- | --- | --- | --- | --- | --- |
| Specifically selected | 18 | 9.47 | 8.48 | 9.61 | 9.91 |
| Heavy rain | 10 | 19.41 | 17.97 | 18.95 | 18.62 |
| Construction zone | 6 | 9.95 | 7.74 | 8.31 | 8.60 |
| Overtake or lane change | 20 | 25.76 | 24.19 | 24.14 | 24.18 |
| Intersection | 35 | 7.19 | 6.09 | 5.91 | 5.77 |
| Night-time | 5 | 42.85 | 40.63 | 42.69 | 41.12 |
| Snow and wintry mix | 6 | 14.98 | 13.27 | 13.02 | 12.93 |
| All (ADE/FDE) | 100 | 14.95/25.82 | 13.58/23.44 | 13.93/24.02 | 13.85/23.76 |

**Closest-mode accuracy.** Displacement alone does not capture whether a planner selects the right behaviour. KITScenes-LongTail annotates, per scenario, an expert trajectory and alternative (failuremode) trajectories (wrong\_speed, neglect\_instruction), which we resample to the same waypoint grid. We define closest-mode accuracy as the fraction of scenarios in which the prediction is strictly closer (in ADE) to the expert trajectory than to any annotated alternative, and the mode margin as the ADE to the nearest alternative minus the ADE to the expert, so that positive values indicate correct-mode preference. This measure is inspired by MMS but is not the official protocol. As Table 13 shows, all methods remain weak under the combined shift; adaptation improves closest-mode accuracy by 3–4 points over Source-only, with MoLaRx matching Full LoRA.

Table 13: MMS-inspired closest-mode accuracy and mean mode margin on KITScenes-LongTail (100 scenarios; same zero-shot setting as Table 12).

| Method | Closest-mode acc. ↑ | Mean mode margin (m) ↑ |
| --- | --- | --- |
| Source-only | 0.25 | -1.08 |
| Full LoRA | 0.29 | -0.98 |
| Full LoRA+MMD | 0.28 | -1.02 |
| MoLaRx | 0.29 | -0.98 |

**Planning-oriented proxies on the cross-city splits.** On fixed 300-sample ID and OOD subsets of the nuScenes BS→SG cell we additionally report two planning-oriented proxies computed from the predicted waypoints: the lateral error at 3 s, the absolute difference between predicted and ground-truth lateral offset at the final (t+3.0 s) waypoint, and the mean absolute jerk of the predicted trajectory, obtained by third-order finite differences over the six waypoints (origin included) at 0.5 s spacing, with the ground-truth trajectory’s jerk as reference. Table 14 shows that on the source side MoLaRx attains the lowest lateral error and a jerk closer to the ground truth than Source-only. On the target side Source-only has the lowest lateral error but a jerk far below the ground truth, suggesting over-smoothed dynamics, whereas the adapted planners produce jerk values closer to the reference at a modest lateral-error cost. These are proxies rather than closed-loop safety metrics: closeness in mean jerk alone does not imply safer trajectories. The re-evaluation is single-seed; on this seed Full LoRA’s OOD ADE is slightly below MoLaRx’s, and the ADE column of Table 14 comes from this evaluation harness and is not directly comparable to Table 1.

The conversion and evaluation scripts for this section are included in our code release.

Table 14: Planning-oriented proxies on nuScenes BS→SG (LFM2-VL; fixed 300-sample subsets; single seed). Lat.: lateral error at 3 s (m); jerk: mean absolute jerk $( \mathbf { m } / \mathrm { { s ^ { 3 } } } )$ ; the ground-truth jerk is 1.77 (ID) and 2.27 (OOD).

| Method | ADE<sub>ID</sub> | Lat.ID | Jerk<sub>ID</sub> | ADE<sub>OOD</sub> | Lat.OOD | Jerk<sub>OOD</sub> |
| --- | --- | --- | --- | --- | --- | --- |
| Source-only | 1.67 | 0.65 | 0.77 | 4.86 | 0.96 | 0.87 |
| Full LoRA | 1.27 | 0.56 | 1.12 | 4.52 | 1.16 | 1.30 |
| Full LoRA+MMD | 1.20 | 0.58 | 1.73 | 4.54 | 1.15 | 2.04 |
| MoLaRx | 1.10 | 0.52 | 1.31 | 4.66 | 1.14 | 1.64 |

## C.6 Reverse-Direction Transfer

The main paper evaluates one transfer direction per benchmark (BS→SG, PIT→MIA). Since transfer can be asymmetric, we repeat the pipeline with source and target reversed. The reverse runs reuse the forward code path, hyperparameters, and evaluation protocol: the source planner is retrained on the reversed source city (for AV2, the planner is initialised from the nuScenes-trained visual-grounding checkpoint as in the forward protocol), CIS is re-estimated, the repair strategies are retrained, and evaluation uses fixed 300-sample ID and OOD subsets of the reversed split. These are diagnostic runs: single seed, with the visual-grounding stage truncated from three to approximately two epochs; the reversed source pools are also ∼4.7× smaller than the forward ones, so absolute errors are comparable only within a direction. AV2 values come from a separate evaluation harness and are comparable only within their row.

**The shift is bidirectional.** Source-only incurs a cross-city gap in every reversed cell (Table 16, first row of each block): +0.60 m ADE for LFM2-VL and +1.01 m for Qwen2-VL on nuScenes SG→BS, and +0.71 m for LFM2-VL on AV2 MIA→PIT. The visual-grounding prerequisite (Appendix B) also persists: in the Qwen2-VL cell, source-side ADE rises by 197–252% under blank-image ablation for Source-only, Full LoRA, and MoLaRx.

**Partition stability under reversal.** Table 15 compares the partition diagnosed in the reversed direction with the forward one of Table 5. For LFM2-VL the partition is layer-for-layer identical on both benchmarks and in a full-schedule rerun of the nuScenes cell, as it was under the disjoint adaptation pool of Appendix C.4; a same-recipe replicate of the nuScenes run on different hardware shifted two zone boundaries by one layer $( \{ \hat { 0 } \} / \{ \hat { 1 } , \dots , 8 \} / \{ 9 , \dots , 1 5 \} )$ , the boundary sensitivity noted in Limitation (i). PaliGemma2 agrees on 24 of 26 layers and keeps its image-shift-dominant signature; its two deepest layers cross $\tau _ { \mathrm { t x t } }$ in reverse, which the zone-wise Jaccard scores as 0 for the two near-empty zones. Qwen2-VL keeps the three-zone ordering (align shallowest, tune mid-depth, freeze deepest) with boundary drift (mean PCS 0.52, against a random-partition chance level of ≈0.18). The ranking of stability across architectures matches the within-architecture ranking of Table 2, supporting, though not by itself establishing, a primarily architecture-dependent partition.

Table 15: Zone partition under reversed transfer direction (single seed), written as $\Phi _ { \mathrm { a l i g n } } / \Phi _ { \mathrm { t u n e } } / \Phi _ { \mathrm { f r e e z e } }$ PCS is the zone-wise Jaccard against the forward partition; “agree” counts layers assigned to the same zone.

| VLM | Cell | Reverse partition | Agree | PCS<sub>align</sub> | PCS<sub>tune</sub> | PCS<sub>freeze</sub> | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LFM2-VL | SG→BS | {0, 1}/{2:9}/{10:15} | 16/16 | 1.00 | 1.00 | 1.00 | 1.00 |
| LFM2-VL | MIA→PIT | {0, 1}/{2:9}/{10:15} | 16/16 | 1.00 | 1.00 | 1.00 | 1.00 |
| Qwen2-VL | SG→BS | {0, 1, 17}/{2:15}/{16, 18:27} | 20/28 | 0.40 | 0.50 | 0.65 | 0.52 |
| PaliGemma2 | SG→BS | {0:23}/{24, 25}/∅ | 24/26 | 0.96 | 0.00 | 0.00 | 0.32 |

**Repair comparison.** Table 16 reports ADE for Source-only, Full LoRA, and MoLaRx in the three reversed cells. MoLaRx improves over Source-only on both sides in all three cells. Between MoLaRx and Full LoRA there is no consistent winner: the nuScenes $\Delta _ { \mathrm { A D E } }$ differences are 0.03–0.07 m with opposite signs across the two VLMs, while absolute OOD ADE favours Full LoRA in both; on AV2 MoLaRx is 0.40 m lower on ID while Full LoRA is 0.53 m lower on OOD. A same-recipe replicate of the LFM2-VL cell on different hardware flips the ordering (MoLaRx 4.13 vs. Full LoRA 4.47 m OOD ADE), and the largest same-method OOD difference between the two runs (0.86 m) exceeds the margins between the methods; a subsequent full-schedule (three-epoch) rerun of the same cell reproduced the partition but not the target-side gain over Source-only (OOD ADE 4.10 / 4.14 / 4.28 m for Source-only / Full LoRA / MoLaRx). The reverse evidence therefore does not support a reliable ranking between MoLaRx and Full LoRA; MoLaRx performs comparably while training 50–60% fewer parameters. In the replicate, uniform MMD-only adaptation collapses as in the forward direction (ID 5.74 m ≈ OOD 5.82 m), and its blank-image ID ADE (5.37 m) is no worse than with real images, providing no evidence that it restores visual dependence. Full-schedule, multi-seed reverse runs for all cells remain future work.

Table 16: Reverse-direction repair comparison: ADE (m) on fixed 300-sample subsets, ID / OOD $( \Delta _ { \mathrm { A D E } } )$ . Single seed; visual grounding truncated to approximately two epochs in the nuScenes cells; AV2 values are from a separate harness and comparable only within the block.

| Method | LFM2-VL, SG→BS | Qwen2-VL, SG→BS | LFM2-VL, MIA→PIT (AV2) |
| --- | --- | --- | --- |
| Source-only | 3.52/4.12 (0.60) | 3.29/4.30 (1.01) | 10.90/11.61 (0.71) |
| Full LoRA | 2.56/3.61 (1.05) | 2.78/4.11 (1.33) | 5.12/4.86 (-0.26) |
| MoLaRx | 2.79/3.90 (1.12) | 2.89/4.19 (1.30) | 4.72/5.39 (0.67) |

## D Method Details

This section gives the technical details deferred from §4.2: the multi-scale MMD applied on $\Phi _ { \mathrm { a l i g n } }$ (§D.1), the LoRA factorisation applied on $\Phi _ { \mathrm { { t u n e } } }$ (§D.2), the architecture-adaptive operator composition that handles the prefix-LM regime (§D.3), and the full procedure consolidated as Algorithm 1 together with the rationale for the zone-matched design (§D.4).

## D.1 MMD on $\mathbf { \Phi _ { a l i g n } }$

The MMD operator’s role is to align the marginal distributions of image-token representations between source and target domains at layers where CIS identifies the domain shift as image-channeldominated. We adopt MMD [Gretton et al., 2012] rather than adversarial alignment (DANN [Ganin et al., 2016], CDAN [Long et al., 2018]) or correlation matching (CORAL [Sun et al., 2016]) for three reasons: (i) MMD is a closed-form, gradient-tractable distance between two empirical distributions in a reproducing kernel Hilbert space (RKHS), so no auxiliary discriminator network or min-max optimisation is required; (ii) the multi-scale RBF variant is consistent (zero iff distributions match) without bandwidth tuning; (iii) MMD applies on raw representations, so it composes cleanly with the per-zone operator routing in §D.3.

Formally, the MMD operator on $\Phi _ { \mathrm { a l i g n } }$ uses the modality-m mean-pool of the row-block $\mathbf { H } _ { \mathcal { M } _ { m } } ^ { ( l ) } ( \mathbf { x } ; \Theta ^ { \prime } )$ from Definition 2,

$$
\mathbf { h } _ { m } ^ { ( l ) } ( \mathbf { x } ; \Theta ^ { \prime } ) \; = \; \frac { 1 } { | \mathcal { M } _ { m } ( \mathbf { x } ) | } \sum _ { i \in \mathcal { M } _ { m } ( \mathbf { x } ) } \mathbf { H } _ { i , : } ^ { ( l ) } ( \mathbf { x } ; \Theta ^ { \prime } ) \; \in \; \mathbb { R } ^ { d } ,\tag{25}
$$

where $\mathcal { M } _ { m } ( \mathbf { x } )$ is the index set of modality-m tokens (image patches if m=img; text positions if $\begin{array} { r } { m \mathrm { = } \mathrm { t x t ) , } \mathbf { H } _ { i , : } ^ { ( l ) } ( \mathbf { x } ; \Theta ^ { \prime } ) \in \mathbb { R } ^ { d } } \end{array}$ is the i-th row of the layer-l hidden-state matrix under parameters $\Theta ^ { \prime } ,$ and d is the model’s hidden dimension. The mean-pool reduces the variable-size row-block to a single d-vector per (modality, layer). We then collect the per-sample pools over a minibatch B into

$$
\bar { \mathbf { H } } _ { m } ^ { ( l ) } ( \mathcal { B } ; \Theta ^ { \prime } ) \; : = \; \{   \mathbf { h } _ { m } ^ { ( l ) } ( \mathbf { x } ; \Theta ^ { \prime } )   :   \mathbf { x } \in \mathcal { B }   \} \; \in \; \mathbb { R } ^ { | \mathcal { B } | \times d } ,\tag{26}
$$

which is the batch-level object input to $\mathrm { M M D ^ { 2 } }$ in Eq. 14. We apply MMD on $\bar { \mathbf { H } } _ { \mathrm { i m g } } ^ { ( l ) }$ for $l \in \Phi _ { \mathrm { a l i g n } }$

**MMD as RKHS distance.** For any reproducing kernel Hilbert space $\mathcal { H } _ { k }$ with kernel k, MMD admits the closed-form

$$
\operatorname { M M D } ^ { 2 } ( P , Q ; k ) \; = \; \big \| \: \mu _ { P } - \mu _ { Q } \: \big \| _ { \mathcal { H } _ { k } } ^ { 2 } , \quad \operatorname { w h e r e } \quad \mu _ { P } \; = \; \mathbb { E } _ { X \sim P } \big [ \: k ( X , \cdot ) \: \big ] \: \in \: \mathcal { H } _ { k }\tag{27}
$$

is the kernel mean embedding of distribution P. When k is characteristic (e.g., RBF), this map is injective and $\mathrm { M M D } ^ { 2 } ( P , Q ; k )   =   0 \iff P   =   Q ,$ , so minimising the empirical MMD drives the source and target representations to the same distribution in the limit.

**Empirical multi-scale RBF MMD.** Let $\mathcal { B } _ { s } = \{ \mathbf { x } _ { s } ^ { i } \} _ { i = 1 } ^ { B } \subseteq \mathcal { S } _ { s }$ and $\mathcal { B } _ { t } = \{ \mathbf { x } _ { t } ^ { j } \} _ { j = 1 } ^ { B } \subseteq \mathcal { S } _ { t }$ be source and target minibatches of size B. Substituting the empirical mean embeddings into Eq. 27 gives the U-statistic estimator

$$
\begin{aligned} { \operatorname { M M D } ^ { 2 } \Bigl ( \bar { \mathbf { H } } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathcal { B } _ { s } ; \Theta ^ { \prime } ) , \: \bar { \mathbf { H } } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathcal { B } _ { t } ; \Theta ^ { \prime } ) ; \: k \Bigr ) } & { { } = \frac { 1 } { B ^ { 2 } } { \sum _ { i , j } k \Bigl ( \mathbf { h } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathbf { x } _ { s } ^ { i } ; \Theta ^ { \prime } ) , \: \mathbf { h } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathbf { x } _ { s } ^ { j } ; \Theta ^ { \prime } ) \Bigr ) } } \\ { } & { { } + \frac { 1 } { B ^ { 2 } } { \sum _ { i , j } k \Bigl ( \mathbf { h } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathbf { x } _ { t } ^ { i } ; \Theta ^ { \prime } ) , \: \mathbf { h } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathbf { x } _ { t } ^ { j } ; \Theta ^ { \prime } ) \Bigr ) } } \\ { } & { { } - \frac { 2 } { B ^ { 2 } } { \sum _ { i , j } k \Bigl ( \mathbf { h } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathbf { x } _ { s } ^ { i } ; \Theta ^ { \prime } ) , \: \mathbf { h } _ { \operatorname { i m g } } ^ { ( l ) } ( \mathbf { x } _ { t } ^ { j } ; \Theta ^ { \prime } ) \Bigr ) } } \\ \end{aligned}\tag{28}
$$

where the first two sums measure intra-distribution self-similarity and the third measures cross-distribution similarity; the difference vanishes when source and target distributions are identical (modulo finite-sample noise). We use a multi-scale RBF kernel with adaptive bandwidth:

$$
k ( \mathbf { u } , \mathbf { v } ) \; = \; \sum _ { \sigma \in \mathcal { S } } \operatorname { e x p } \biggl ( - \frac { \| \mathbf { u } - \mathbf { v } \| _ { 2 } ^ { 2 } } { 2 \sigma ^ { 2 } } \biggr ) \: , \qquad \mathcal { S } \; = \; \{ \: 0 . 5 \: \mu _ { d } , \: \mu _ { d } , \: 2 \: \mu _ { d } \: \} ,\tag{29}
$$

where $\sigma \in { \mathcal { S } }$ is a Gaussian bandwidth and $\mu _ { d }$ is the median heuristic—the median of all pairwise Euclidean distances $\| \mathbf { u } - \mathbf { v } \| _ { 2 }$ within the minibatch. The mixture of three bandwidths makes the estimator robust to misspecified scale across layers (where the typical magnitude of $\mathbf { h } _ { \mathrm { i m g } } ^ { ( l ) }$ varies), avoiding the brittleness of single-bandwidth choices. To keep the operator parameter-efficient, the alignment is driven by rank-r LoRA adapters attached to the attention projections only (Q, K, V, O) of each $l \in \Phi _ { \mathrm { a l i g n } } ;$ gradients of $\mathcal { L } _ { \mathrm { M M D } }$ flow through these adapters (see Eq. 31). Restricting to attention is principled: image-token shift propagates via cross-modal Q-K-V interactions, while MLPs are point-wise modality-agnostic feature maps that the F1 finding does not implicate.

## D.2 LoRA on $\mathbf { \Phi _ { t u n e } }$

The LoRA operator’s role is to apply a parameter-efficient correction to the layers where CIS identifies the domain shift as text-channel-dominated. We adopt LoRA [Hu et al., 2022] over full fine-tuning to (i) preserve the source-fine-tuned baseline as the initialisation by writing the update as a perturbation BA that starts at zero, (ii) limit trainable parameters to $r ( d _ { \mathrm { i n } } + d _ { \mathrm { o u t } } )$ per projection so the small target sample budget does not overfit, and (iii) compose cleanly with MMD on $\Phi _ { \mathrm { a l i g n } }$ and freeze on $\Phi _ { \mathrm { f r e e z e } }$ via per-zone gradient masking (Eq. 31). LoRA is the de facto PEFT default for fine-tuning large language and multimodal models; selectively attaching it to $\Phi _ { \mathrm { { t u n e } } }$ rather than all layers (the Full LoRA baseline) is what differentiates CISR from generic PEFT.

**Factorisation.** For each layer $l \in \Phi _ { \mathrm { { u n e } } }$ we attach LoRA adapters to every linear projection within the layer—attention projections $\{ \mathbf { W } _ { q } , \mathbf { W } _ { k } , \mathbf { W } _ { v } , \mathbf { W } _ { o } \}$ and feed-forward / convolution projections $\{ \mathbf { W } _ { 1 } , \mathbf { W } _ { 2 } , \mathbf { W } _ { 3 } , \mathbf { W } _ { \mathrm { i n } } \}$ . For each such projection $\mathbf { W } _ { 0 } \in \mathbb { R } ^ { d _ { \mathrm { o u t } } \times d _ { \mathrm { i n } } }$ , LoRA parameterises the post-finetune weight as a rank-r additive update,

$$
\mathbf { W } \quad = \quad \mathbf { W } _ { 0 } \quad + \quad \frac { \alpha } { r } \: \mathbf { B } \: \mathbf { A } , \qquad \mathbf { A } \in \mathbb { R } ^ { r \times d _ { \mathsf { i n } } } , \quad \mathbf { B } \in \mathbb { R } ^ { d _ { \mathsf { o u t } } \times r } ,\tag{30}
$$

where $\mathbf { W } _ { 0 }$ is the frozen base-weight matrix, $\{ \mathbf { A } , \mathbf { B } \}$ are the trainable low-rank factors, $r { = } 1 6$ is the LoRA rank (the inner dimension of the factorisation), $\alpha { = } 3 2$ is the LoRA scaling factor (which decouples the magnitude of the update from the rank), and $d _ { \mathrm { i n } } , d _ { \mathrm { o u t } }$ are the input and output dimensions of the projection.

We follow the standard LoRA initialisation: $\mathbf { A } \sim \mathcal { N } ( 0 , \sigma _ { A } ^ { 2 } \mathbf { I } )$ with small Gaussian variance, and $\mathbf { B }   =   \mathbf { 0 }$ Because $\mathbf { B A }   =   \mathbf { 0 }$ at initialisation, the initial forward pass coincides exactly with the source-fine-tuned baseline; training departs from this baseline only in the directions where the target task gradient pulls. Backpropagating only through (A, B) keeps the trainable parameter count to $r ( d _ { \mathrm { i n } } + d _ { \mathrm { o u t } } )$ per projection (vs. the full $d _ { \mathrm { i n } } \cdot d _ { \mathrm { o u t } }$ for full fine-tuning).

The domain shift on $\Phi _ { \mathrm { { t u n e } } }$ acts along a low-dimensional subspace—the projection of hidden states onto numerical-magnitude directions (ego speed, following distance, lead-vehicle velocity) where source and target distributions differ—rather than as a full-rank drift. A rank-r correction with $r \ll d$ therefore captures the relevant component of the shift while preserving the source-side computation.

This empirical low-rank structure matches the rationale behind LoRA in language models [Hu et al., 2022]: the intrinsic dimension of task-specific adaptation is small, so a rank-r correction with $r \ll d$ suffices.

## D.3 Adaptive operator composition

The role of the adaptive composition is to wire the three zone-specific operators (MMD on $\Phi _ { \mathrm { a l i g n } }$ LoRA on $\Phi _ { \mathrm { { t u n e } } } ,$ freeze on $\Phi _ { \mathrm { f r e e z e } } )$ into a single training objective, with gradients routed by zone, and to handle the regime where one of the zones is empty (the prefix-LM case, $\Phi _ { \mathrm { { t u n e } } } { = } \varnothing$ on PaliGemma2). The closest baseline in spirit is surgical fine-tuning [Lee et al., 2022], which selectively unfreezes layers based on a manual shift-type heuristic (input-shift → early, feature-shift → middle, outputshift → late). Our composition differs in two ways: (i) zone selection is data-driven via CIS rather than heuristic, and (ii) the operator type per zone (MMD vs LoRA vs freeze) is matched to the type of shift CIS measures, rather than uniformly applying LoRA-then-freeze.

**Gradient flow by zone.** The total objective $\mathcal { L } _ { \mathrm { t o t a l } }$ (Eq. 16) routes gradients to three disjoint parameter sets, one per zone:

$$
\nabla \mathcal { L } _ { \mathrm { t o t a l } } = \left\{ \begin{aligned} & \lambda _ { \mathrm { M M D } } \nabla _ { \{ \mathbf { A } _ { l } , \mathbf { B } _ { l } \} } \mathcal { L } _ { \mathrm { M M D } } & & \text { for attention-only LoRA parameters on } l \in \Phi _ { \mathrm { align} } , \\ & \nabla _ { \{ \mathbf { A } _ { l } , \mathbf { B } _ { l } \} } \mathcal { L } _ { \mathrm { u s k } } & & \text { for LoRA parameters (all projections) on } l \in \Phi _ { \mathrm { u n e } } , \\ & \mathbf { 0 } & & \text { for all parameters on } l \in \Phi _ { \mathrm { f r e e r } } . \end{aligned} \right.\tag{31}
$$

Here $\{ \mathbf { A } _ { l } , \mathbf { B } _ { l } \}$ are the LoRA factors at layer l (Eq. 30); on $\Phi _ { \mathrm { a l i g n } }$ they are attached only to the attention projections $( \dot { \bf Q } , { \bf K } , { \bf V } , { \bf O } )$ , and on $\Phi _ { \mathrm { { u n e } } }$ they are attached to all linear projections (attention + MLP). $\mathcal { L } _ { \mathrm { M M D } }$ is the per-batch image-token MMD aggregated over $\Phi _ { \mathrm { a l i g n } } ,   \mathcal { L } _ { \mathrm { t a s k } }$ is the trajectory-prediction loss on labelled source data, and $\lambda _ { \mathrm { M M D } } = 0 . 5$ is the loss weight. Target-domain samples contribute to $\mathcal { L } _ { \mathrm { M M D } }$ without labels — only their hidden states appear in the cross-distribution kernel term — so CISR remains an unsupervised DA method.

**Active operator set and 2-operator degeneration.** The operator-to-zone assignment is not a fixed recipe: it is driven by which zones the CIS diagnosis actually discovers in $f _ { \Theta ^ { \prime } }$ . Let $\mathcal { O } =$ {MMD, LoRA, freeze} be the three candidate operators and let π : {align, tune, freeze} → O be the fixed role map $\pi ( \acute { \mathtt { a l i g n } } ) { = } \operatorname { M M D } ,   \pi ( \mathsf { t u n e } ) { = } \acute { \operatorname { L o R A } } ,   \pi ( \mathsf { f r e e z e } ) { = } \acute { \operatorname { f r e e z e } } .$ The active operator set selected by CISR is

$$
\mathcal { O } _ { \mathsf { a c t i v e } } ( f _ { \Theta ^ { \prime } } ) \; = \; \{   \pi ( z ) \; : \; z \in \{ \mathsf { a l i g n } , \mathsf { t u n e } , \mathsf { f r e e z e } \} \; \mathsf { a n d } \; \Phi _ { z } \neq \varnothing   \} ,\tag{32}
$$

where $\Phi _ { z }$ is the zone-z partition discovered by CIS (Eqs. 11–13). When all three zones are non-empty (the causal-decoder regime on LFM2-VL and Qwen2-VL), Eq. 32 yields the full 3-operator instantiation MMD + LoRA + freeze whose objective and gradient flow are Eqs. 16 and 31. When $\Phi _ { \mathrm { t u n e } } = \varnothing$ (the prefix-LM regime on PaliGemma2), the LoRA operator has no layers to attach to: $\Delta = \varnothing ,$ and $\mathcal { L } _ { \mathrm { t a s k } } ^ { \mathrm { ~   ~ } ^ { 1 } } ( \mathring { \Theta } ^ { \prime } , \varnothing ) = \mathring { \mathcal { L } } _ { \mathrm { t a s k } } ( \Theta ^ { \prime } , \mathbf { 0 } )$ is constant in the optimisation variables. The total objective therefore degenerates to

$$
\mathcal { L } _ { \mathrm { t o t a l } } ^ { ( 2 \mathrm { - o p } ) } ( \Theta ^ { \prime } ) = \lambda _ { \mathrm { M M D } } \cdot \mathcal { L } _ { \mathrm { M M D } } ( \mathcal { B } _ { s } , \mathcal { B } _ { t } ) ,\tag{33}
$$

i.e. CISR automatically becomes $\mathrm { M M D - o n - } \Phi _ { \mathrm { a l i g n } } + \mathrm { f r e e z e - o n - } \Phi _ { \mathrm { f r e e z e } }$ , without any user-side recipe change. Concretely, $| \check { \mathcal { O } } _ { \mathrm { a c t i v e } } | = 3$ on causal-attention VLMs and $| \mathcal { O } _ { \mathrm { a c t i v e } } | = 2$ on prefix-LM VLMs; experiments in §5.2 validate both regimes.

## D.4 Full procedure and zone-matched rationale

The three operators are matched to the type of shift that CIS measures in each zone, and each of the three matches is necessary: **(i) MMD on** $\mathbf { \Phi _ { a l i g n } }$ aligns two visual-appearance distributions via a rank-r LoRA on attention projections: source and target features become statistically indistinguishable on these layers, while the MLP-level feature transformation is preserved (no MLP adapter attached). Since image-channel shift is concentrated here and is high-dimensional, distributional alignment is the right tool. **(ii) LoRA on** $\mathbf { \Phi _ { t u n e } }$ (when this zone is non-empty) adds a low-rank correction that is sufficient for the numerical-distribution shift but small enough to avoid overfitting to the source. Since text-channel shift acts along a low-dimensional subspace, a parameter-efficient update is sufficient. **(iii) Freeze on** $\mathbf { \Phi _ { f r e e z e } }$ preserves the task-critical invariant computation that cannot be improved by adaptation. Updating these layers (e.g., via LLRD [Howard and Ruder, 2018] or full LoRA) only adds noise and overfitting risk; freezing them is strictly better. The assignment is architecture-aware by construction: the 3-operator instantiation emerges on causal decoders where all three zones are non-empty, and the 2-operator instantiation (MMD + freeze) emerges on prefix-LM decoders where the text-dominated zone collapses (Eq. 33). Applying any single operator uniformly across all layers is strictly worse than this matched assignment; in the extreme case of global MMD (MMD-only ablation), the result is catastrophic (§5.4).

**Full procedure.** Algorithm 1 consolidates the equations from §4.1–§4.2 into a single executable procedure. Lines 1–3 implement CIS (locate); line 4 sets up CISR’s per-zone parameter masks; the inner loop on lines 5–9 implements CISR (repair). On a prefix-LM VLM $( \Phi _ { \mathrm { t u n e } } = \varnothing ) ,$ , line 4’s LoRAattachment step is a no-op and the $\mathcal { L } _ { \mathrm { t a s k } }$ term contributes no gradient, so the algorithm transparently realises the 2-operator degeneration (Eq. 33) without any user-side change. Computational cost: lines 1–3 (CIS diagnosis) require $2 \cdot N \cdot \bar { L }$ partial forward passes with one swap per pass, totalling ∼ 0.65 h on a single A10 GPU at $N { = } 1 0 0$ L≈20 (App. C.2.4); the CISR inner loop (lines 5–9) has the same per-step cost as standard LoRA fine-tuning plus one extra forward pass per layer in $\Phi _ { \mathrm { a l i g n } }$ for the MMD term.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 MoLaRx: Locate-then-Repair for VLM Trajectory Planning
Require: fine-tuned planner $f _ { \Theta ^ { \prime } }$ (Appendix B); labelled source $\mathcal { S } _ { s } ;$ unlabelled target $\mathcal { S } _ { t } ;$ thresholds
τimg, $\tau _ { \mathrm { t x t } } ;$ weight λMMD; paired-sample budget N.
1: CIS, sample. Draw N scene-matched pairs from $\mathcal { P } _ { \mathrm { p a i r e d } }$ (Definition 3).
2: CIS, score. For each $( m , l ) \in \{ \mathsf { i m g } , \mathsf { t x t } \} \times \{ 0 , \ldots , L { - } 1 \}$ , compute $\hat { \mathbf { \Psi } } [ m , l ]$ via Eq. 9.
3: CIS, partition. Form $\Phi _ { \mathrm { a l i g n } } , \Phi _ { \mathrm { t u n e } } , \Phi _ { \mathrm { f r e e z e } }$ via Eqs. 11 to 13.
4: CISR, setup. Attach rank-r LoRA on $\Phi _ { \mathrm { a l i g n } }$ (attention only, MMD-driven) and on $\Phi _ { \mathrm { { t u n e } } }$ (all
projections, task-driven) per Eq. 30; zero-mask all gradients on $\Phi _ { \mathrm { f r e e z e } }$ (Eq. 31).
5: for each training step do
6: Sample labelled batch $\mathcal { B } _ { s } \sim \mathcal { S } _ { s }$ and unlabelled batch $\mathcal { B } _ { t } \sim \mathcal { S } _ { t } .$
7: Compute $\mathcal { L } _ { \mathrm { t a s k } } ( \Theta ^ { \prime } , \Delta ; \mathcal { B } _ { s } )$ (Eq. 15) and $\mathcal { L } _ { \mathrm { M M D } } ( \Theta ^ { \prime } ;   \mathcal { B } _ { s } , \mathcal { B } _ { t } )$ (Eq. 14).
8: Backpropagate Ltotal (Eq. 16) with the per-zone gradient masking of Eq. 31.
9: end for
10: return domain-adapted planner $f ^ { * } : = f _ { \Theta ^ { \prime } + \Delta ^ { * } }$
</div>