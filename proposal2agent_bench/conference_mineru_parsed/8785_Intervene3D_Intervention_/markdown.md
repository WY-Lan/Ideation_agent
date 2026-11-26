# Intervene3D: Intervention-Based Controlled Inference for Multimodal Perception under Partial Observability

**Constantino Msigwa**<sup>1</sup> **Denis Bernard**<sup>1</sup> **Jaeseok Yun**<sup>1,2∗</sup>

<sup>1</sup>Department of Future Convergence Technology, Soonchunhyang University, 22 Soonchunhyang-ro, Asan, 31538, South Korea <sup>2</sup>Department of Internet of Things, Soonchunhyang University, 22 Soonchunhyang-ro, Asan, 31538, South Korea

## Abstract

Multimodal 3D detection becomes unreliable under partial observability caused by occlusion, LiDAR sparsity, and camera–LiDAR miscalibration. Most fusion detectors are fully feed-forward: once trained, they provide no explicit mechanism to incorporate structured test-time constraints or to bound how such constraints can alter predictions. We propose **Intervene3D**, a controlled-inference wrapper for BEV-based detectors that performs metric-bounded latent refinement at inference time. Given sensor inputs, the detector produces an initial BEV latent $\mathbf { z } _ { 0 }$ and an evidence-conditioned trust metric H (a diagonal precision derived from predicted uncertainty). A separate control stream (predicted from sensor inputs in our main experiments, with external control demonstrated only preliminarily) is mapped to a fully specified differentiable constraint energy (count intervals and spatial admissibility). Inference then updates z using $\widehat { K }   \in   \{ 1 , 2 , 3 \}$ diagonal-metric preconditioned projected steps that reduce constraint energy while remaining within an uncertainty-gated trust region defined by H. To improve robustness to extrinsic drift, we additionally introduce **phase-aware spectral alignment** that normalizes cross-modal Fourier-phase discrepancies prior to attention. We report clean accuracy and a severity-swept robustness protocol (robustness-AUC, feasibility diagnostics, and conflict-induced FP inflation).

## 1 Introduction

Multimodal 3D detection is routinely deployed where sensor evidence is incomplete or unreliable, e.g., objects occluded in RGB, sparse returns in LiDAR, or mild camera–LiDAR miscalibration. In such settings multiple latent scene explanations can match the same measurements, and a purely feed-forward fusion network must implicitly choose one explanation using priors encoded in its parameters [21, 23]. A key limitation of current multimodal detectors is that inference is fully amortized: predictions are produced by a single forward pass $Y = F _ { \theta } ( X ) \left[ 3 3 , 2 4 , 1 4 , 4 7 , 4 2 \right]$ . When external information is available at test time (e.g., map priors, expected object density, restricted regions, or reliability signals), existing approaches typically inject it by conditioning the encoder, e.g., concatenation or FiLM, yielding $Z = f _ { \theta } ( X , T )$ . This entangles control with feature construction and offers no explicit mechanism to (i) enforce structured constraints, (ii) attenuate control when evidence is strong, or (iii) audit how much control changes predictions. We address this missing abstraction by introducing an explicit inference-time refinement operator for BEV detectors. Intervene3D separates (a) **evidence**, which defines an initial BEV latent $\mathbf { z } _ { 0 }$ and an evidence-conditioned trust metric, from (b) **control**, which defines differentiable constraint energies. Inference performs a small number of bounded updates to z that reduce constraint violations while remaining within an uncertainty-gated trust region. This design makes test-time intervention measurable (sensitivity vs. uncertainty) and enables stress tests under conflicting control.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author.</span></small>

In addition, we improve robustness to mild calibration drift using phase-aware spectral alignment in the frequency domain, motivated by the Fourier shift theorem. We evaluate Intervene3D on KITTI and nuScenes using clean metrics and severity-swept robustness curves, including robustness-AUC and conflict-induced false-positive inflation. The primary contributions of our method are as follows:

• **Controlled inference interface for BEV detectors.** We introduce an inference-time operator that refines BEV latents under an evidence-conditioned trust region, enabling structured test-time intervention without re-encoding sensor evidence.

• **Explicit, reproducible constraints.** We define differentiable constraint energies for (i) cardinality intervals and (ii) spatial admissibility fields directly on BEV logits for stable gradients.

• **Phase-aware spectral alignment.** We propose a frequency-domain alignment module that estimates and compensates for cross-modal phase discrepancies prior to attention to improve resilience under extrinsic perturbations.

• **Auditable diagnostics and robustness protocol.** We specify severity-swept corruption benchmarks (robustness-AUC), feasibility diagnostics for the trust-region constraint, and conflict-induced FP inflation.

## 2 Related Work

**Multimodal BEV perception.** LiDAR-camera 3D detectors commonly use early, mid-level, or BEV-centric fusion to combine geometric and semantic cues [24, 40, 47, 48]. These methods achieve strong performance by mapping observations to a BEV latent $Z = f _ { \theta } ( X )$ and predicting detections with Y = h(Z) [10, 15, 9, 11]. However, inference remains fully amortized: sensor evidence, uncertainty, and learned priors are absorbed into one feed-forward pass. Thus, they lack an explicit mechanism for test-time constraint satisfaction or posterior-like refinement when observations are sparse, misaligned, or contradictory.

**Frequency-domain robustness and completion.** Frequency-aware representations improve robustness by separating global low-frequency structure from high-frequency details, but they are usually applied within each modality and reintegrated through standard fusion [4, 26, 45, 13, 30, 25]. Similarly, generative completion methods reconstruct dense BEV, occupancy, or image features from sparse observations [29]. Although useful for plausibility, these methods optimize reconstruction-style objectives and remain feed-forward, without a bounded mechanism for task-driven latent intervention.

**Prompting and conditional adaptation.** Prompt tokens, FiLM layers, and other conditioning mechanisms inject task or context information into visual models, often written as $Z = f _ { \theta } ( X , \tilde { T ) }$ [37, 5, 46, 16, 31]. While this improves flexibility, control signals are entangled with sensor evidence during encoding. Consequently, their influence is difficult to bound, attenuate, or audit, especially when prompts conflict with reliable observations.

**Test-Time 3D Detection Correction.** Zhang et al. [46] explore visual prompting for online 3D detection. In contrast, Intervene3D uses uncertainty-adaptive, trust-region-constrained latent refinement with evidence-conditioned bounds and projected optimization of differentiable constraint energies. This bounds latent interventions but does not guarantee detection correctness or downstream safety. A direct comparison under our protocol is in Supplement Sec. N.3.

## 2.1 Missing Abstraction: Metric-Bounded Controlled Inference

Existing fusion, completion, and conditioning methods mostly perform single-pass amortized inference. When control variables are used, they are injected into the encoder, making it difficult to enforce test-time constraints, preserve reliable evidence, or measure how much control changed the prediction. We instead separate evidence and control: the evidence-only encoder produces $z _ { 0 } = \phi ( x )$ and an uncertainty-derived metric $H ( x )$ , while structured control τ defines a differentiable constraint energy $\mathcal { C } ( z ; \tau )$ . Controlled inference solves $\begin{array} { l l } { z ^ { * } ( x , \tau ) = \operatorname { a r g } \operatorname* { m i n } _ { z } \: \mathcal { C } ( z ; \tau ) \quad \operatorname { s . t . } { ( z - z _ { 0 } ) ^ { \top } H ( x ) ( z - z _ { 0 } ) } \leq } \\ \end{array}$

$2 \delta ( u )$ where $\delta ( u )$ is an uncertainty-adaptive intervention budget. This yields an auditable interface: evidence fixes the initial latent and trust metric, while control can only refine the latent within a bounded region. This trust region can be interpreted as a local KL bound under the Gaussian surrogate $p ( z | x )   =   \mathcal { \bar { N } } ( z _ { 0 } , H ^ { - 1 } )$ with fixed covariance. We do not assume a true generative posterior; the surrogate is used only to bound test-time intervention. Intervene3D therefore contributes not a new optimizer, but a controlled inference interface for BEV perception with bounded influence, feasibility diagnostics, and conflict-aware false-positive analysis.

![](images/page_2_image_1.jpg)

Figure 1: Intervene3D. Camera and LiDAR inputs produce an evidence latent $\mathbf { z } _ { 0 }$ and uncertainty metric H. Structured control defines a constraint energy, and Intervene3D refines the latent within an uncertainty-gated trust region before final 3D detection.

## 3 Method

**Overview of the Approach.** Intervene3D formulates multimodal 3D detection under partial observability as controlled inference. We separate evidence (sensor-derived context) from control (structured constraints), enabling test-time intervention without modifying sensor features. RGB and LiDAR features are encoded in the spectral domain and aligned via cross-spectral attention to form an evidence-only latent context. Separately, structured prompts are encoded as a control stream and applied through an intervention operator that refines BEV latents in a constrained manner. This decoupling lets control guide inference under ambiguity while preserving attribution to observed evidence.

**Conditioning vs. inference.** Standard prompt or FiLM-based conditioning implements a larger feed-forward mapping $Z   =   f _ { \theta } ( X , T )$ , entangling control with evidence during encoding. Such architectures lack an explicit mechanism to enforce constraint satisfaction or to bound the influence of T based on evidence reliability. In contrast, Intervene3D introduces an inference-time operator (IaO) that performs structured latent refinement under explicit constraints. Control therefore modifies the inference process rather than the feature construction pathway, yielding an intervenable and auditable interface for test-time posterior adjustment.

## 3.1 Spectral Encoders

To improve robustness to spatial misalignment and calibration noise, we encode both RGB and LiDAR features in the frequency domain. Our design follows the same principle for each modality: (i) extract spatial/voxel features with a task-appropriate backbone, (ii) transform features into spectral space (FFT/DCT), (iii) summarize band-limited components as spectral tokens, and (iv) predict an uncertainty map to quantify sensor reliability under occlusion and sparsity.

**Image spectral encoder.** Given an RGB image $\mathbf { I }   \in   \mathbb { R } ^ { 3 \times h \times w }$ , we extract intermediate feature maps using a configurable 2D CNN backbone : $\mathbf { X } _ { I }   =   f _ { I } ( \mathbf { I } )   \in   \mathbb { R } ^ { C _ { I } \times H ^ { \prime } \times W ^ { \prime } }$ . To obtain a stable feature dimension across backbones, we project to $C$ channels using a 1×1 convolution followed by GroupNorm: $\hat { \mathbf { X } } _ { I } \: = \: \operatorname { P r o j } _ { I } ( \mathbf { X } _ { I } ) \: \in \: \widetilde { \mathbb { R } ^ { C \times H ^ { \prime } \times W ^ { \prime } } }$ . We then convert features to the frequency domain via a 2D Fourier transform with frequency centering: $\mathcal { F } _ { I }   =   \mathrm { f i t s h i f t } \Big ( \mathrm { F F T 2 } ( \hat { \mathbf { X } } _ { I } ) \Big )$ , and represent the spectral signal by concatenating magnitude and phase, $\mathbf { F } _ { I } \; = \; \dot { \big [ } | \mathcal { F } _ { I } | ; \angle \dot { \mathcal { F } } _ { I } \big ] \in$ $\mathbb { R } ^ { 2 C \times H ^ { \prime } \times W ^ { \prime } }$ . Finally, we partition the centered spectrum into B concentric radial frequency bands.

Let $\mathbf { M } _ { b } \; \in \; \{ 0 , 1 \} ^ { H ^ { \prime } \times W ^ { \prime } }$ denote the binary mask for band $b ,$ defined by an annulus with inner radius $r _ { b }$ and outer radius $r _ { b + 1 }$ . We compute a band token by masking, projecting, and global pooling: $\begin{aligned} { \mathbf { t } _ { I } ^ { ( b ) } } & { { } = \operatorname { G A P } \Bigl ( \operatorname { C o n v } _ { b } \bigl ( \mathbf { F } _ { I } \odot \mathbf { M } _ { b } \bigr ) \Bigr ) \in \mathbb { R } ^ { d } , \mathbf { T } _ { I } } & { = \bigl [ \mathbf { t } _ { I } ^ { ( 1 ) } , \ldots , \mathbf { t } _ { I } ^ { ( B ) } \bigr ] \in \mathbb { R } ^ { B \times d } } \\ \end{aligned}$ . which matches our implementation: circular masks (radial bins), per-band $1   \times   1$ projections, and adaptive average pooling.

**LiDAR spectral encoder.** For LiDAR, we start from voxel features produced by a voxel feature encoder (VFE): $\mathbf { X } _ { L }   \in   \mathbb { R } ^ { N \times C _ { L } } , \mathbf { V }   \in   \mathbb { Z } ^ { N \times 4 }$ where N is the number of non-empty voxels and V stores voxel coordinates (batch index and 3D grid indices). To obtain a frequency-domain representation, we reconstruct a coarse 3D grid $\begin{array} { l } { \vec { \mathbf { G } } _ { L } \; \in \; \mathbb { R } ^ { C _ { L } \times S \times S \times S } } \\ \end{array}$ (with modest $\dot { S }$ for efficiency) by scattering voxel features into their grid locations, and apply a 3D Fourier transform: $\mathcal { F } _ { L } = \operatorname { F F T N } ( \mathbf { G } _ { L } ) , \quad \mathbf { F } _ { L } = \left[ \quad | \mathcal { F } _ { L } | \quad ; \quad \angle \mathcal { F } _ { L } \quad \right]$ . We then extract $B$ band-wise LiDAR tokens using lightweight linear projections (one per band) applied to the globally pooled spectral features inside the radial shell $\mathbf { M } _ { b } ^ { L }$ of the 3D spectrum: $\mathbf { t } _ { L } ^ { ( b ) } = \mathbf { W } _ { L } ^ { ( b ) } \operatorname { G A P } \left( \mathbf { F } _ { L } \odot \mathbf { M } _ { b } ^ { L } \right) , \mathbf { T } _ { L } = \left[ \mathbf { t } _ { L } ^ { ( 1 ) } , \ldots , \mathbf { t } _ { L } ^ { ( B ) } \right]$ where each $\mathbf { W } _ { L } ^ { ( b ) }$ reduces dimensionality to form compact per-band descriptors. As an alternative (when 3D FFT is undesirable), we support a learnable Fourier projection that maps voxel features into sinusoidal components before band projection .

**Uncertainty estimation.** Both encoders additionally predict uncertainty to characterize modality reliability. For spatial image features, we use a shallow conv head: $\mathbf { U } _ { I } = \sigma \Big ( h _ { I } ( \hat { \mathbf { X } } _ { I } ) \Big ) \in [ 0 , 1 ] ^ { C \times H ^ { \prime } \times W ^ { \prime } }$ and for voxel-wise LiDAR features we use an MLP head: $\mathbf { U } _ { L } \: = \: \dot { \sigma } ( h _ { L } ( \vec { \mathbf { X } } _ { L } ) ) \: \in \: [ 0 , 1 ] ^ { N \times C _ { L } }$ implemented by UncertaintyHead, which switches between conv (4D tensors) and linear (2D tensors). These uncertainty signals are later pooled and used to modulate cross-modal fusion and BEV synthesis.

**Phase-Aware Spectral Alignment.** Standard spectral fusion applies attention directly to magnitude–phase tokens. However, spatial misalignment between LiDAR and camera sensors induces phase shifts in the Fourier domain. According to the Fourier shift theorem, a spatial translation δ corresponds to a multiplicative phase term $e ^ { - \bar { j } \omega \delta }$ . If uncorrected, such phase discrepancies degrade cross-modal alignment. To address this, we introduce phase-aware spectral alignment that explicitly normalizes relative phase offsets prior to cross-modal interaction.

**Complex spectral representation.** Let the spectral representations of image and LiDAR features be expressed in polar form: $\mathcal { F } _ { I } = A _ { I } e ^ { j \phi _ { I } } , \mathcal { F } _ { L } \overset { \mathbf { \cdot } } { = } A _ { L } e ^ { j \dot { \phi _ { L } } }$ , where A denotes magnitude and $\phi$ denotes phase.

**Relative phase estimation.** We estimate a band-wise relative phase offset $\Delta \phi$ using a lightweight predictor operating on concatenated magnitude statistics: $\Delta \phi \doteq f _ { \Delta } ( \operatorname { G A P } ( A _ { I } ^ { ' } ) , \operatorname { G A P } ( A _ { L } ^ { ' } ) )$ . This predictor models systematic phase shifts caused by calibration noise or small spatial perturbations; we treat it as a learned feature-alignment mechanism in a shared feature representation, not as an exact extrinsic calibration. **Isolating phase correction.** We compare spectral tokens without phase correction $( \Delta \phi = 0 )$ , phase correction only (applied before spatial-domain fusion), and full phase-aware spectral attention under controlled extrinsic perturbations (Sec. 5).

**Band tokenization.** Corrected spectral tensors are partitioned into B radial frequency bands and converted into tokens: T<sub>I</sub> = Tokenize $\begin{aligned} { \mathfrak { e } ( A _ { I } , \phi _ { I } ) , \mathbf { T } _ { L } = \operatorname { T o k e n i z e } ( A _ { L } , \phi _ { L } - \Delta \phi ) } \\ \end{aligned}$ . Tokens are projected into a shared embedding space.

**Cross-modal interaction.** We then apply multi-head cross-attention between the aligned spectral tokens: $\mathbf { T } _ { \operatorname { f u s i o n } } = \operatorname { M H A } ( \mathbf { T } _ { I } , \mathbf { T } _ { L } , \mathbf { T } _ { L } ) \overleftrightarrow { + } \operatorname { M H A } ( \mathbf { T } _ { L } , \mathbf { T } _ { I } , \mathbf { T } _ { I } )$ . **Uncertainty-aware weighting.** Global uncertainty descriptors derived from spatial reliability maps are used to compute a fusion coefficient $\omega \in ( 0 , 1 )$ The fused tokens are scaled as: $\mathbf { T } _ { \mathrm { f u s i o n } } \gets \omega \cdot \mathbf { T } _ { \mathrm { f u s i o n } }$ . This prevents unreliable modalities from dominating alignment.

## 3.2 Source of Semantic Control and Constraint Generation

Intervene3D treats semantic control as an intervention signal that modifies the inference trajectory while leaving sensor encoding unchanged. Control is represented by an abstract variable $\tau \in \mathcal { T }$ which may be exogenous (maps, rules, V2X) or internally predicted when exogenous priors are unavailable. A learned constraint generator maps τ into a differentiable constraint specification:

$\mathcal { G } _ { \psi } \; : \; ( \tau , c ) \; \to \; \mathcal { S } ,$ , where c denotes contextual BEV features (detached from gradients w.r.t. $\tau -$ prediction when applicable), and S parameterizes the constraint energy $\mathcal { C } ( z ; \mathcal { S } )$ used by IaO (Sec. 3.3).

**Exogenous control.** When external priors are available, τ is provided by modules causally upstream or external to perception (e.g., HD maps, route planners, policy engines, weather metadata). In this case, τ is treated as exogenous and can be modified at inference time (an intervention $d o ( \tau = t ) )$ without retraining.

**Internally predicted control.** In the main experiments, external priors $( \mathbf { e . g . }$ , HD maps, V2X, route information, or manual descriptions) are unavailable; thus, we instantiate τ as a predicted scenedescription prompt derived solely from sensor inputs at validation and test time. To avoid circular dependency between sensor noise and control, the control predictor Φ adopts a spatially invariant global pooling architecture. Unlike the 3D detection backbone, which depends on precise local geometric alignment and is sensitive to drift and occlusion, Φ captures global scene statistics (e.g., object counts), enabling robust control estimation.

**Control Signal Construction and Supervision.** The control signal τ is generated from RGB-LiDAR observations by a lightweight predictor Φ, without external information. It comprises class-presence probabilities, coarse count intervals $[ m _ { c } , M _ { c } ]$ , spatial admissibility fields $A _ { c } ,$ scene-layout descriptors, and reliability cues, which parameterize the constraint energy $\dot { \mathcal { C } } ( z ; \mathcal { S } )$ . The predictor is pretrained using coarse supervision derived exclusively from training annotations and frozen during detector optimization. At inference, τ is predicted solely from sensor inputs, without access to validation or test annotations. Ground-truth control is used only in separate oracle upper-bound experiments.

**Leakage risk and required non-leakage diagnostics.** Internally predicted control can inadvertently encode dataset priors. Therefore, whenever using predicted $\tau ,$ the following diagnostics should be reported. Table 6 covers the neutral (dropout), random, swap, and oracle checks; the cross-dataset check is not evaluated in this paper. **Dropout:** disable $\tau$ at test time $( \tau   =   \bar { \tau } )$ and report clean/robustness deltas. **Swap:** swap τ across scenes; performance should degrade and should not improve. **Random:** draw $\tau$ from its marginal distribution; performance should not improve. **Cross-dataset** Φ: pretrain Φ on a disjoint split/dataset and test transfer. **Oracle upper bound:** use GT coarse summaries (same schema) to quantify headroom and separate leakage vs. mechanism.

**Preventing Circular Information Flow.** To prevent cyclic dependencies between control generation and latent refinement, we explicitly decouple the prompt predictor from the detector optimization. The predictor Φ is pretrained and frozen, and its output $\tau = \Phi ( X )$ is detached before being passed to IaO.Consequently, gradients from the constraint energy do not update the control predictor. The evidence encoder is executed only once to obtain the initial latent representation $z _ { 0 }$ , and the structured control signal remains fixed throughout all refinement iterations. In particular, τ is never regenerated from the refined latent $z _ { k }$ . This design prevents iterative feedback between control prediction and latent refinement while preserving a fixed sensor-derived reference for the intervention.

**Constraint energies (fully specified).** Let the detection head produce BEV class logits $L _ { c } ( z ) \in$ $\mathbb { R } ^ { H _ { b } \times W _ { b } }$ . Define soft BEV occupancy $P _ { c } ( z ) = \sigma ( L _ { c } ( z ) ) \in ( 0 , \dot { 1 } ) ^ { H _ { b } \times W _ { b } }$ . The constraint generator outputs $\mathcal { S } = \Big \{ [ m _ { c } , M _ { c } ] , \: A _ { c } , \: \alpha _ { c } , \beta _ { c } \Big \} _ { c = 1 } ^ { C }$ , where $[ m _ { c } , M _ { c } ]$ is a soft-count interval, $A _ { c } \in [ 0 , 1 ] ^ { H _ { b } \times W _ { b } }$ is a spatial admissibility field, and $\alpha _ { c } , \tilde { \beta _ { c } } \geq 0$ are weights

**(i) Count-interval loss.** Define soft mass $\textstyle N _ { c } ( z ) \triangleq \sum _ { i = 1 } ^ { H _ { b } } \sum _ { j = 1 } ^ { W _ { b } } P _ { c } ( z ) _ { i j }$ . Then

$$
\mathcal { L } _ { c } ^ { \operatorname { c o u n t } } ( z ) = \big [ \operatorname { R e L U } ( m _ { c } - N _ { c } ( z ) ) \big ] ^ { 2 } + \big [ \operatorname { R e L U } ( N _ { c } ( z ) - M _ { c } ) \big ] ^ { 2 } .\tag{1}
$$

To prevent latent drift, where optimization satisfies the constraints by degrading the latent representation, refinement is restricted to the metric-bounded trust region defined by H (Sec. 3.3). Because $\nabla _ { z } \mathcal { C } ( z )$ is computed through the soft occupancy $P _ { c } ( z )$ , the update acts mainly along lowconfidence (small-H) latent directions and moves high-precision directions only slightly. **(ii) Spatial admissibility loss.**

$$
\mathcal { L } _ { c } ^ { \operatorname { s p a t i a l } } ( z ) = \frac { 1 } { H _ { b } W _ { b } } \sum _ { i , j } \left( 1 - A _ { c } ( i , j ) \right) P _ { c } ( z ) _ { i j } .\tag{2}
$$

**(iii) Uncertainty-gated control weight.** Let $u \in [ 0 , 1 ]$ be the global uncertainty scalar (defined in Sec. 3.3). We gate control influence by $w ( u ) = \mathrm { c l i p } ( u ^ { \dot { \kappa } } , \; 0 , \; 1 )$ , with $\kappa \geq 1$ (default $\kappa = 3 )$ . **Total constraint energy.** $\begin{array} { r } { \mathcal { C } ( z ; \mathcal { S } )   =   w ( u ) \sum _ { c = 1 } ^ { C } \Big ( \alpha _ { c }   \mathcal { L } _ { c } ^ { \mathrm { c o u n t } } ( z )   +   \beta _ { c }   \mathcal { L } _ { c } ^ { \mathrm { s p a t i a l } } ( z ) \Big ) } \end{array}$ . Conflict construction (for hallucination audits). To generate prompt-evidence conflict, we perturb $[ m _ { c } , M _ { c } ]$ to contradict observed soft masses $( \mathbf { e . g . }$ , enforce $m _ { c } > N _ { c } ( z _ { 0 } ) + \Delta )$ and/or set $A _ { c }$ to suppress regions with high evidence support.

## 3.3 Intervention-as-Metric-Bounded Constrained Inference (IaO)

Intervene3D implements semantic control as an explicit metric-bounded latent refinement operator applied at inference time. Unlike FiLM/prompt concatenation, which implements a larger feedforward mapping $f _ { \theta } ( x , \tau )$ and entangles control with evidence, IaO refines an evidence-derived latent z post hoc under differentiable constraints while explicitly bounding how far refinement may deviate from the evidence estimate.

Evidence trust metric. Given sensor inputs x, the backbone produces an initial BEV latent $z _ { 0 } = \phi ( x )$ We predict diagonal log-variance $s ( x ) \in \mathbb { R } ^ { D }$ and define $H ( x ) = \mathrm { d i a g } \big ( \exp ( - s ( x ) ) \big ) \succ 0$ Trust-region refinement. Given $\mathcal { S } ,$ we refine by min ${ } _ { z } \mathcal { C } ( z ; \mathcal { S } ) \quad \mathrm { s . t }$ $\begin{array} { r } { \| z - z _ { 0 } \| _ { H } ^ { 2 } \leq 2 \delta ( u ) , \| v \| _ { H } ^ { 2 } \triangleq } \end{array}$ $v ^ { \top } H v$ , with $\begin{array} { r } { \delta ( u ) = \delta _ { \mathrm { m i n } } + ( \delta _ { \mathrm { m a x } } - \delta _ { \mathrm { m i n } } ) u ^ { \gamma } } \end{array}$ . In the implementation $\| v \| _ { H } ^ { 2 }$ is divided by the number D of latent elements, i.e., the budget is per element; all statements below hold unchanged with $\delta ( u )$ replaced by $D \delta ( u )$ for the unnormalized norm.

**Scope of the Feasibility Guarantee.** At each refinement iteration, IaO projects the updated latent representation onto the uncertainty-adaptive trust region $\mathcal { E } ( x ) \: = \: \left\{ z : \| z - z _ { 0 } \| _ { H ( x ) } ^ { 2 } \leq 2 \delta ( u ) \right\}$ Consequently, the projected latent satisfies $\| z _ { k }   -   z _ { 0 } \| _ { H ( x ) } ^ { 2 } \leq 2 \delta ( u )$ , ∀k, up to floating-point precision. This guarantee applies exclusively to latent-space intervention magnitude, with the same samplespecific trust metric $H ( x )$ and intervention budget $\delta ( u )$ used during projection. It does not guarantee that the decoded detections satisfy all semantic constraints, that predicted bounding boxes are correct, or that false positives cannot occur after nonlinear decoding and non-maximum suppression. We therefore evaluate latent feasibility separately from detection-level robustness and prompt-evidence conflict.

## 3.4 Uncertainty Budget and Projected Refinement

**Global uncertainty scalar** u **(explicit).** Let $\bar { U } _ { I }$ be the spatial mean of image uncertainty and $\bar { U } _ { L }$ the mean of LiDAR uncertainty: $\begin{array} { l } { \bar { U } _ { I } \doteq \frac { 1 } { C H ^ { \prime } W ^ { \prime } } \sum _ { c , i , j } U _ { I } ( \vec { c , i } , j ) , \bar { U } _ { L } = \frac { 1 } { N C _ { L } } \sum _ { n , c } U _ { L } ( n , \vec { c } ) } \\ \end{array}$ , and define $u = \operatorname { c l i p } \bigl ( \lambda _ { I } \bar { U } _ { I } + \lambda _ { L } \bar { U } _ { L } , \: 0 , \: 1 \bigr ) ,  \lambda _ { I } + \lambda _ { L } = 1$ . We use $\lambda _ { I } = \lambda _ { L } = 0 . 5$ unless otherwise stated. **Local Gaussian surrogate (trust-region view).** We do not assume a generative detector. Instead, we use $H ( x )$ to define a local quadratic surrogate around $\begin{aligned} { z _ { 0 } { : } p ( z \mid x ) \triangleq \mathcal { N } ( z _ { 0 } , H ^ { - 1 } ) } \\ \end{aligned}$ . This surrogate provides a computable geometry (an H-norm) for bounding refinement.

**Constraint-regularized refinement with an uncertainty-adaptive budget.** Given the constraint specification $\mathcal { S }$ produced from control τ (Sec. 3.2) and the constraint energy $\mathcal { C } ( z ; \mathcal { S } )$ , IaO solves the trust-region problem subject to the constraint $\| z - z _ { 0 } \| _ { H } ^ { 2 } \leq 2 \delta ( u )$ . Thus, interventions are larger only when evidence is less reliable.

**Projected natural-gradient refinement (feasible for multi-step** $K > 1 )$ **.** We perform K refinement steps $( K   \in   \{ 1 , 2 , 3 \}$ by default). Let $g _ { k }   =   \nabla _ { z } \mathcal { C } ( z _ { k } ; \mathcal { S } )$ . We use the preconditioned direction (a natural-gradient step under the diagonal metric) $\dot { d _ { k } } = \dot { H } ^ { - 1 } g _ { k }$ . We first take an unconstrained step $\tilde { z } _ { k + 1 } = z _ { k } - \eta _ { k } d _ { k }$ with $\eta _ { k } \leq \eta _ { \operatorname* { m a x } }$ , then project back to the trust region:

$$
\tilde { z } _ { k + 1 } = z _ { k } - \eta _ { k } d _ { k } , \quad z _ { k + 1 } = \Pi _ { \mathcal { E } } ( \tilde { z } _ { k + 1 } ) , \quad \mathcal { E } \triangleq \{ z : \| z - z _ { 0 } \| _ { H } ^ { 2 } \leq 2 \delta ( u ) \} .\tag{3}
$$

Closed-form metric projection. Let $\Pi _ { \mathcal { E } }$ denote the projection onto $\mathcal { E }$ measured in the H-norm, $\mathbf { i . e . }$ $\Pi _ { \mathcal { E } } ( \tilde { z } ) = \operatorname { a r g } \operatorname { m i n } _ { z \in \mathcal { E } } \widehat { \| z - \tilde { z } \| _ { H } }$ (this is not the Euclidean projection onto the ellipsoid, which has no closed form in general). Because E is an H-ball centered at $z _ { 0 }$ , this projection is a radial resca<u>ling.</u> Let $v = \tilde { z } _ { k + 1 } - z _ { 0 } . \mathrm { ~ I f ~ } \| v \| _ { H } ^ { 2 } \leq 2 \delta ( u )$ , then $\Pi _ { \mathcal { E } } ( \tilde { z } _ { k + 1 } ) = \tilde { z } _ { k + 1 }$ . Otherwise, $\begin{array} { r } { \Pi _ { \mathcal { E } } ( \tilde { z } _ { k + 1 } ) = z _ { 0 }   +   \sqrt { \frac { 2 \delta ( u ) } { v ^ { \top } H v } } \; v } \end{array}$ This projection is inexpensive and guarantees feasibility.

**Guarantee (Feasibility for all** k). For any $k \geq 0$ , the update in Eqs. (3) satisfies $\| z _ { k + 1 } - z _ { 0 } \| _ { H } ^ { 2 } \leq$ $2 \delta ( u )$ . Proof. By definition, $z _ { k + 1 } = \Pi _ { \mathcal { E } } ( \tilde { z } _ { k + 1 } ) \in \mathcal { E }$ , hence it satisfies the constraint.

**KL interpretation (restricted family; optional).** If we restrict to Gaussians with shared covariance $q ( z )   =   \mathcal { \tilde { N } } ( \mu , H ^ { - 1 } )$ and $p ( z   \mid   x )   \stackrel { \cdot } { = }   \bar { \mathcal { N } } ( z _ { 0 } , H ^ { - 1 } )$ , then $\operatorname { K L } ( q \| p )   =   { \textstyle { \frac { 1 } { 2 } } } ( \mu   -   z _ { 0 } ) ^ { \top } H ( \mu   -   z _ { 0 } )   =$ $\textstyle { \frac { 1 } { 2 } } \| \mu - z _ { 0 } \| _ { H } ^ { 2 }$ . Thus, Eq. (3.3) can be interpreted as bounding $\mathrm { K L } ( q \| p )$ within this restricted Gaussian family. We use this only as an information-geometric interpretation of the metric-bound; we do not require a generative detector.

**Decoding.** After K steps, we decode $z ^ { * } \triangleq z _ { K }$ into BEV features and apply the standard detection head: $\bar { M _ { \operatorname { B E V } } } = f _ { \operatorname { d e c } } ( \bar { z ^ { * } } ) , \hat { y } = h ( M _ { \operatorname { B E V } } )$

## 3.5 Training Objectives

**Detection head.** The refined latent $z ^ { * }$ is decoded into BEV features $M _ { \mathrm { B E V } } = f _ { \mathrm { d e c } } ( z ^ { * } )$ and passed to the same 3D detection head as the baseline. This keeps the detector head fixed and isolates the effect of spectral alignment and IaO.

**Objective.** Intervene3D is trained with the base detection loss and lightweight auxiliary terms: $\mathcal { L } = \lambda _ { \mathrm { d e t } } \mathcal { L } _ { \mathrm { d e t } } + \lambda _ { \mathrm { s p e c } } \mathcal { L } _ { \mathrm { s p e c } } + \lambda _ { \mathrm { p r o m p t } } \mathcal { L } _ { \mathrm { p r o m p t } } + \lambda _ { \mathrm { r e c } } \mathcal { L } _ { \mathrm { r e c } } .   \mathcal { L } _ { \mathrm { d e t } }$ is unchanged from the base detector and includes standard classification and 3D box-regression losses.

**Spectral consistency.** To preserve spatial feature content after spectral alignment, we use $\mathcal { L } _ { \mathrm { s p e c } } =$ $\| \tilde { X } _ { I } - \operatorname { s g } ( \hat { X } _ { I } ) \| _ { 1 } + \| \tilde { X } _ { L } - \operatorname { s g } ( \hat { X } _ { L } ) \| _ { 1 }$ , where $\hat { X } _ { I } , \hat { X } _ { L }$ are spatial image/LiDAR features before spectral transform, $\tilde { X } _ { I } , \tilde { X } _ { L }$ are inverse-transformed reconstructions, and $\operatorname { s g } ( \cdot )$ denotes stop-gradient. Thus, this loss trains the spectral modules without distorting the task backbone.

**Prompt stability.** For a predicted scene-description prompt τ and a perturbed prompt $\tau ^ { \prime } = \tau + \Delta \tau ,$ we regularize IaO sensitivity by $\mathcal { L } _ { \mathrm { p r o m p t } } = \bar { \| z ^ { * } ( x , \tau ) - \mathrm { s g } ( z ^ { * } ( \bar { x } , \tau ^ { \prime } ) ) \| _ { H } ^ { 2 } }$ . This reduces brittle dependence on small prompt errors.

**Refinement consistency.** For a neutral prompt τ¯ with weak constraints, we use $\mathcal { L } _ { \mathrm { r e c } } = \left\| z ^ { * } ( x , \bar { \tau } ) - \right.$ $\mathrm { s g } ( z _ { 0 } ) \| _ { H } ^ { 2 }$ , which prevents unnecessary drift from the evidence latent $z _ { 0 }$

**Implementation.** $H ( x )$ is computed once per sample and reused in all H-norm terms. For predicted control, the prompt predictor Φ is frozen and its output is detached. Validation/test annotations are never used to construct τ ; oracle prompts are used only for upper-bound diagnostics. Auxiliary terms are ablated in Sec. 5.

**Training and Inference Separation.** The structured-control predictor and detector are optimized in separate stages. First, Φ is pretrained using annotation-derived coarse targets from the training split. During subsequent detector training, Φ remains frozen and its predictions are detached before IaO refinement. The detector is optimized using the detection objective and the auxiliary spectral, prompt-stability, and refinement-consistency losses defined above. At inference time, sensor evidence is encoded once, the predicted control is generated once, and IaO performs K bounded refinement steps without updating model parameters or regenerating the control signal. This separation ensures that the control branch does not receive gradients from the detector’s refinement objective.

Table 1: 3D Object Detection Results on the KITTI Validation Set using R40. 3D mAP (%) for vehicles, pedestrians, and cyclists under Easy, Moderate, and Hard difficulty levels.

<table><tr><td>Method</td><td>Mod</td><td>Year</td><td colspan="3">Vehicle mAP</td><td colspan="3">Pedestrian mAP</td><td colspan="3">Cyclist mAP</td></tr><tr><td></td><td></td><td></td><td>Easy</td><td>Moderate</td><td>Hard</td><td>Easy</td><td>Moderate</td><td>Hard</td><td>Easy</td><td>Moderate</td><td>Hard</td></tr><tr><td>CSMNET[27]</td><td>LC</td><td>2024</td><td>89.02</td><td>81.95</td><td>77.63</td><td>48.95</td><td>42.15</td><td>39.44</td><td>82.86</td><td>67.65</td><td>60.90</td></tr><tr><td>GFA-SMT [17]</td><td>LC</td><td>2024</td><td>89.12</td><td>80.24</td><td>74.52</td><td>50.36</td><td>43.18</td><td>41.63</td><td>79.82</td><td>65.44</td><td>60.21</td></tr><tr><td>SFD-IAFNet[12]</td><td>LC</td><td>2025</td><td>95.84</td><td>88.90</td><td>87.67</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>TransLGS [28]</td><td>LC</td><td>2025</td><td>88.47</td><td>79.35</td><td>73.86</td><td>49.15</td><td>40.58</td><td>39.68</td><td>78.82</td><td>65.75</td><td>59.48</td></tr><tr><td>FFAFormer[8]</td><td>LC</td><td>2026</td><td>92.23</td><td>87.44</td><td>81.21</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>3DifFusionDet[35]</td><td>LC</td><td>2026</td><td>91.60</td><td>89.50</td><td>82.60</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>BEVFormer++ [20]</td><td>LC</td><td>2026</td><td>90.14</td><td>82.02</td><td>78.31</td><td>49.35</td><td>43.22</td><td>39.93</td><td>83.75</td><td>68.56</td><td>61.14</td></tr><tr><td>Intervene3D w/o IaO</td><td>LC</td><td></td><td>95.58</td><td>89.56</td><td>87.92</td><td>68.28</td><td>59.79</td><td>53.38</td><td>86.59</td><td>67.88</td><td>64.11</td></tr><tr><td>Intervene3D</td><td>LC</td><td></td><td>95.33</td><td>89.75</td><td>88.00</td><td>69.37</td><td>62.59</td><td>53.73</td><td>87.95</td><td>68.14</td><td>65.78</td></tr></table>

## 4 Experiments and Results

## 4.1 Experimental Setup

**Datasets and metrics.** On KITTI, we use the standard 3,712/3,769 train/val split and report $\mathrm { A P } _ { 3 D }$ for Car under Easy, Moderate, and Hard settings, with additional multi-class results for $\mathbf { C a r } ,$ Pedestrian, and Cyclist across all three difficulty levels. On nuScenes v1.0, we report mAP and NDS. Robustness is measured by severity-swept AUC, relative degradation, and false-positive inflation under prompt– evidence conflict.

Table 2: 3D mAP(%) results for the Car on the KITTI test set using R40.

| Method | Easy | Moderate | Hard |
| --- | --- | --- | --- |
| F-PointNet [22] | 82.19 | 69.59 | 60.59 |
| 3D-CVF [44] | 89.20 | 80.05 | 73.11 |
| Focals Conv [3] | 90.55 | 82.28 | 77.59 |
| SFD [34] | 91.73 | 84.76 | 77.92 |
| TED-M [32] | 91.61 | 85.28 | 80.68 |
| Intervene3D | 90.84 | 84.62 | 81.22 |

Table 4: Performance evaluation of state-of-the-art 3D detection approaches on the nuScenes validation benchmark.

Table 3: Robustness to Conflicting Semantic Control on KITTI (Mod. $\mathrm { A P _ { 3 } } _ { D } )$ . BEV completion is our reimplementation.

| Method | Normal | Conflict | ∆AP ↑ | FP infl. ↓ |
| --- | --- | --- | --- | --- |
| BEV completion | 82.90 | 74.85 | -8.05 | +20% |
| Prompt concat | 88.36 | 83.66 | -4.70 | +12% |
| Intervene3D | 89.75 | 88.38 | -1.37 | +4% |

| Method | Mod | 2D Backbone | mAP | NDS |
| --- | --- | --- | --- | --- |
| MVP [43] | LC | - | 66.4 | 70.5 |
| FusionPainting [38] | LC | - | 68.1 | 71.6 |
| TransFusion [1] | LC | ResNet-50 | 67.5 | 71.3 |
| DeepInteraction [41] | LC | ResNet-50 | 69.9 | 72.6 |
| BEVFusion [10] | LC | SwinT | 69.6 | 72.1 |
| BEVFusion4D-S [2] | LC | SwinT | 70.9 | 72.9 |
| CMT [39] | LC | V2-99 | 70.3 | 72.9 |
| EA-LSS [7] | LC | SwinT | 71.2 | 73.1 |
| FusionFormer [6] | LC | V2-99 | 70.0 | 73.2 |
| SparseFusion [36] | LC | SwinT | 71.0 | 73.1 |
| CLS-3D [19] | LC | V2-99 | 71.6 | 74.3 |
| SC3D [18] | LC | V2-99 | 71.8 | 74.5 |
| BEVFormer++ [20] | LC | V2-99 | 71.8 | 74.5 |
| Intervene3D | LC | Convnext | 72.1 | 74.9 |

**Baselines and implementation.** We report two types of comparisons: controlled in-code baselines and external published benchmarks. For controlled results, all variants use the same voxelization, image resolution, ConvNeXt image backbone, BEV decoder, detection head, optimizer, training schedule, and robustness protocol; only the tested module is changed. These variants include unimodal detectors, BEVFusion-style fusion, TransFusion-style cross-modal attention, BEV completion, prompt concatenation/FiLM, and a parameter-matched residual refiner. External published methods in Tables 1, 2, and 4 are used only for benchmark context, since their backbones and training recipes may differ. LiDAR voxel size is 0.05 m on KITTI. The scene-description prompt encodes coarse count intervals, ego-centric spatial priors, and uncertainty cues. The prompt predictor Φ is pretrained, frozen during detector training, and detached before IaO. IaO uses $\bar { K   =   3 }$ refinement steps in all reported results. KITTI models are trained with AdamW (learning rate $2 \times 1 0 ^ { - 4 }$ , weight decay $1 0 ^ { - 2 }$ step decay at epochs 50 and 65) for 74 epochs with batch size 2 per GPU (Supplement Table 13). Code and configurations: [https:](https://github.com/Constantino2019-et/Intervene3D) $: / / \mathrm { g i }$ [thub.com/Constantino2019-et/Intervene3D.](https://github.com/Constantino2019-et/Intervene3D)

**Control-signal construction.** During evaluation, Intervene3D uses a predicted scene-description prompt as the control signal. Because external sources such as HD maps, V2X, route priors, or manual descriptions are unavailable, the prompt is generated only from allowed sensor-derived inputs and encodes coarse context such as presence cues, count ranges, ego-centric regions, scene layout, and reliability. Dataset annotations supervise the prompt predictor only during training. At validation/testing, no ground-truth boxes, counts, labels, or annotation-derived spatial priors are used; ground-truth prompts are reserved only for oracle upper-bound diagnostics.

**Robustness Protocol.** We apply test-time-only corruptions with fixed model parameters: LiDAR sparsification with keep ratios $\stackrel { \circ } { \rho } \in \{ 1 . 0 , 0 . 7 5 , 0 . 5 , 0 . \dot { 2 } 5 , 0 . 1 \}$ , camera–LiDAR extrinsic perturbations with $\sigma _ { R } \; \in \; \{ 0 , \widetilde { 1 } , 2 , 3 , 5 \} ^ { \circ }$ and $\sigma _ { t } \; \in \; \left\{ 0 , 0 . 0 5 , 0 . 1 , 0 . 2 , 0 . 3 \right\} \mathfrak { m }$ , and image occlusion with $\gamma \in \{ 0 , 0 . 1 , 0 . 2 , 0 . 3 , \widetilde { 0 . 4 } \}$ . Stochastic corruptions are averaged over three seeds. Robustness-AUC is the trapezoidal mean of Moderate $\mathrm { A P } _ { 3 D }$ over the physical severity values (keep-ratio deficit $1 - \rho ,$ rotation $\sigma _ { R }$ in degrees, and occlusion fraction $\gamma ,$ , respectively), in AP points and not normalized by the clean AP: $\begin{array} { r } { \tilde { \mathrm { A U C } } = \frac { 1 } { s _ { S - 1 } - s _ { 0 } } \sum _ { i = 0 } ^ { S - 2 } ( s _ { i + 1 } - \tilde { s _ { i } } ) \frac { P ( \tilde { s _ { i } } ) + P ( \tilde { s _ { i + 1 } } ) } { 2 } } \end{array}$ , where $P ( s _ { i } )$ is the Moderate $\mathrm { A P } _ { 3 D }$ at severity $s _ { i } ,   s _ { 0 }$ is the uncorrupted setting, and $S = 5$ levels are used per corruption family.

## 4.2 Main Results

**KITTI validation set.** Table 1 shows that Intervene3D achieves strong LC detection performance across Vehicle, Pedestrian, and Cyclist categories. For Vehicle detection, Intervene3D obtains the best Moderate and Hard mAP among the compared LC methods, with 89.75 and 88.00, respectively. For Pedestrian detection, it consistently outperforms all reported LC baselines across Easy, Moderate, and

Table 5: Robustness to Sensor Corruptions on KITTI.

| Method | Sparse | Extri. AUC ↑ | Occl. |
| --- | --- | --- | --- |
| BEVFusion | 78.20 | 70.15 | 88.40 |
| TransFusion | 80.75 | 72.60 | 88.95 |
| BEV Completion | 82.90 | 74.85 | 89.20 |
| Prompt Concat. (Standard) | 76.40 | 69.30 | 88.10 |
| Residual Refiner | 83.95 | 76.81 | 89.35 |
| Intervene3D | 83.83 | 78.71 | 89.45 |

Table 6: Prompt-source diagnostics on KITTI validation. ∆AP denotes conflict-induced AP change; FP denotes false-positive inflation.

| Control | Mod. AP_3D ↑ | Extri AUC ↑ | ∆AP | FP ↓ |
| --- | --- | --- | --- | --- |
| Neutral | 88.91 | 77.18 | -2.42 | 10% |
| Random | 88.47 | 76.44 | -3.08 | 17% |
| Swapped | 88.18 | 75.92 | -3.56 | 22% |
| Predicted | 89.75 | 78.71 | -1.37 | 4% |
| Oracle coarse | 90.28 | 79.34 | -0.86 | 3% |

Table 8: Projected-latent feasibility audit. Normalized radius is the fraction of the permitted trustregion radius used.

Table 7: Isolation study of spectral tokenization and ϕ correction under camera-LiDAR extrinsic perturbation. Phase correction only is applied before spatial-domain fusion.

| Variant | Mod. AP<sub>3D</sub> ↑ | Extri. AUC ↑ |
| --- | --- | --- |
| Spatial fusion baseline | 86.73 | 74.20 |
| w/o Phase correction | 88.13 | 75.50 |
| Phase correction only | 88.83 | 76.30 |
| Phase-aware spectral attention | 89.75 | 78.71 |

| Setting | Viol (%) ↓ | Mean rad | Max. rad |
| --- | --- | --- | --- |
| Clean | 0.00 | 0.842 | 0.998 |
| LiDAR sparsification | 0.00 | 0.889 | 0.999 |
| Extrinsic perturbation | 0.00 | 0.918 | 1.000 |
| Image occlusion | 0.00 | 0.934 | 1.000 |

Table 10: Trust metric comparison under extrinsic perturbation and prompt–evidence conflict.

Table 9: Controlled component ablation on KITTI validation. Higher AP and extrinsic AUC and lower conflict-induced FP inflation are preferred.

| Configuration | Mod. AP<sub>3D</sub> ↑ | Extri. AUC ↑ | FP ↓ |
| --- | --- | --- | --- |
| Spatial fusion | 86.73 | 74.20 | 15% |
| Spectral + Prompt | 88.36 | 75.62 | 12% |
| Spectral + Residual | 88.93 | 76.81 | 12% |
| IaO Only | 89.28 | 77.82 | 9% |
| Spectral Only | 89.56 | 77.40 | 8% |
| Full Intervene3D | 89.75 | 78.71 | 4% |

| Metric | Extri. AUC ↑ | FP ↓ |
| --- | --- | --- |
| Identity | 76.58 | 8.9% |
| Fixed isotropic | 77.21 | 6.8% |
| Learned diagonal | 78.71 | 4% |

Hard settings, achieving 69.37, 62.59, and 53.73 mAP. For Cyclist detection, Intervene3D achieves the best Easy and Hard results, while BEVFormer++ remains slightly higher on the Moderate setting. Compared with Intervene3D w/o IaO, the full model improves Pedestrian AP by 1.09, 2.80, and 0.35 percentage points under Easy, Moderate, and Hard settings, respectively, and Cyclist AP by 1.36, 0.26, and 1.67 points. For Vehicle detection, the full model improves Moderate and Hard AP by 0.19 and 0.08 points, respectively, while Easy AP decreases by 0.25 points. Overall, these results demonstrate that Intervene3D provides competitive LC detection performance on KITTI, with the largest improvement observed for Pedestrian Moderate detection.

**KITTI test set.** Table 2 shows that Intervene3D reaches 90.84, 84.62, and 81.22 $\mathrm { A P } _ { 3 D }$ for Car detection under Easy, Moderate, and Hard settings. Although SFD achieves the highest Easy AP and TED-M achieves the highest Moderate AP, Intervene3D obtains the best Hard performance, exceeding TED-M by 0.54 percentage points. This is consistent with the motivation of the method, although the test-set margin is small and no confidence intervals are available.

**nuScenes validation.** Table 4 shows that Intervene3D achieves 72.1 mAP and 74.9 NDS, exceeding the strongest listed LC baseline by 0.3 mAP and 0.4 NDS. The improvement over recent strong methods is modest, but it shows that the proposed framework remains competitive on a largerscale multi-class benchmark. However, because the compared methods use different 2D backbones and training configurations, these results should be interpreted as benchmark-level evidence of competitiveness rather than a fully isolated measurement of the proposed module.

**Prompt-evidence conflict.** Table 3 shows that Intervene3D achieves 89.75 Moderate $\mathrm { A P } _ { 3 D }$ under normal control and 88.38 under conflicting control, corresponding to a decrease of 1.37 percentage points. In comparison, prompt concatenation and BEV completion experience larger decreases of 4.70 and 8.05 points, respectively. Intervene3D also records the lowest false-positive inflation of 4%, compared with 12% for prompt concatenation and 20% for BEV completion. These results indicate that the proposed metric-bounded intervention mechanism reduces sensitivity to conflicting control while maintaining stronger detection performance. However, the latent trust-region bound does not guarantee the correctness of decoded detections.

## 5 Ablation Studies

We evaluate spectral alignment, phase correction, structured control, and intervention-aware optimization (IaO) on KITTI validation. Unless stated otherwise, AP denotes Moderate $\mathrm { A P } _ { 3 D }$ , and robustness AUC summarizes performance across corruption severities.

**Component ablation.** Table 9 shows that full Intervene3D achieves 89.75 AP, 78.71 extrinsic AUC, and 4% conflict-induced FP inflation. Removing the spectral branch (IaO only) or IaO (Spectral Only) reduces AP to 89.28 and 89.56, respectively. The matched residual refiner achieves 88.93 AP with 12% FP inflation. These results indicate complementary benefits from spectral fusion and bounded intervention. All component variants share the backbone, training schedule, and evaluation protocol.

**Spectral alignment.** Table 7 isolates tokenization and phase correction. Spectral tokens without phase correction improve AP from 86.73 to 88.13, while phase correction alone achieves 88.83. Their combination reaches 89.75 AP and 78.71 AUC, gaining 3.02 AP and 4.51 AUC points over spatial fusion. These results support the joint contribution of spectral representation and phase alignment. Both tables use the final full cross-modal attention model.

**Corruption robustness.** Table 5 reports robustness under LiDAR sparsification (applied in data preprocessing), extrinsic perturbation, and image occlusion. Intervene3D achieves the highest extrinsic (78.71) and occlusion (89.45) AUC, while its sparsification AUC (83.83) is slightly below the residual refiner (83.95), so Intervene3D leads in two of the three corruption families.

**Control reliability.** Table 6 compares neutral, random, swapped, predicted, and oracle control. Predicted control achieves 89.75 AP, 78.71 AUC, and 4% conflict-induced FP inflation, outperforming neutral, random, and swapped alternatives. Oracle control reaches 90.28 AP and 79.34 AUC, indicating remaining headroom. These comparisons do not fully exclude information leakage.

**Latent feasibility.** We measure violations of the trust-region bound $\| z _ { K } - z _ { 0 } \| _ { H ( x ) } ^ { 2 } \leq 2 \delta ( u )$ using a numerical tolerance of $1 0 ^ { - 6 }$ . Table 8 reports zero observed violations across all settings. Mean normalized radius increases from 0.842 (clean) to 0.934 (occlusion), confirming empirical latent feasibility without guaranteeing detection correctness.

**Trust metric comparison.** Table 10 compares identity, fixed-isotropic, and learned-diagonal metrics. The learned diagonal achieves the lowest FP inflation (4%) and the highest extrinsic AUC (78.71). These findings support uncertainty-adaptive intervention but do not imply detection-level safety guarantees.

**Computational efficiency.** Compared with BEVFusion, Intervene3D increases computation from 102 to 110 GFLOPs (7.8%), reduces throughput from 22 to 20 FPS, and increases GPU memory from 8.4 to 8.9 GB.

## 6 Discussion and Limitations

Intervene3D enables bounded test-time intervention while keeping sensor evidence fixed, but several limitations remain. **External and predicted control.** Our primary experiments use sensor-predicted control, which may encode dataset-specific priors. A preliminary check with a KITTI OXTS egomotion prior (Supplement Sec. N) is compatible with external guidance, but generalization to HD maps and V2X remains unverified, and inaccurate or conflicting control may degrade detection. **Trust metric reliability.** IaO depends on a reliable trust metric and adaptive intervention budget; an inaccurate metric may suppress useful corrections or permit excessive refinement. **Latent-space guarantee.** Bounding latent movement does not guarantee detection correctness or prevent false positives after decoding and NMS; we therefore evaluate both latent feasibility and detection-level robustness. **False negatives and temporal extension.** IaO cannot reliably recover objects absent from both camera and LiDAR evidence.

## Acknowledgments and Disclosure of Funding

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No. RS-2025-02263031). This work was also partially supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (No. RS-2025-23524806) and by the Technology Innovation Program funded by the Korea government (MOTIR) (No. RS-2022-00154678).

## References

[1] Xuyang Bai, Zeyu Hu, Xinge Zhu, Qingqiu Huang, Yilun Chen, Hongbo Fu, and Chiew-Lan Tai. Transfusion: Robust lidar-camera fusion for 3d object detection with transformers. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 1090–1099, 2022.

[2] Hongxiang Cai, Zeyuan Zhang, Zhenyu Zhou, Ziyin Li, Wenbo Ding, and Jiuhua Zhao. Bevfusion4d: Learning lidar-camera fusion under bird’s-eye-view via cross-modality guidance and temporal aggregation. arXiv preprint arXiv:2303.17099, 2023.

[3] Yukang Chen, Yanwei Li, Xiangyu Zhang, Jian Sun, and Jiaya Jia. Focal sparse convolutional networks for 3d object detection. In 2022 IEEE/CVF conference on computer vision and pattern recognition (CVPR), pages 5418–5427. IEEE, 2022.

[4] Bei Cheng, Bo Wang, Qingwang Wang, and Tao Shen. The spatio-temporal and frequency domain learning framework for moving object detection in satellite video. IEEE Geoscience and Remote Sensing Letters, 2025.

[5] Cheng-Yao Hong, Li-Heng Wang, and Tyng-Luh Liu. Promptable 3-d object localization with latent diffusion models. In The Thirty-ninth Annual Conference on Neural Information Processing Systems.

[6] Chunyong Hu, Hang Zheng, Kun Li, Jianyun Xu, Weibo Mao, Maochun Luo, Lingxuan Wang, Mingxia Chen, Qihao Peng, Kaixuan Liu, et al. Fusionformer: A multi-sensory fusion in bird’s-eye-view and temporal consistent transformer for 3d object detection. arXiv preprint arXiv:2309.05257, 2023.

[7] Haotian Hu, Fanyi Wang, Jingwen Su, Yaonong Wang, Laifeng Hu, Weiye Fang, Jingwei Xu, and Zhiwang Zhang. Ea-lss: Edge-aware lift-splat-shot framework for 3d bev object detection. arXiv preprint arXiv:2303.17895, 2023.

[8] Yufeng Jin, Chongben Tao, Chen Wang, Feng Cao, Xizhao Luo, Zhen Gao, Zufeng Zhang, Sifa Zheng, and Yuan Zhu. Ffaformer: A feature fusion attention former of point-image for 3d object detection. IEEE Transactions on Vehicular Technology, 2026.

[9] Zhenpeng Li, Xiao Zhao, Jingwei Bian, Biao Liu, Wei Li, and Lihua Zhang. V-fusion: 2d detection-enhanced multimodal 3d bev object detection. In ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1–5. IEEE, 2025.

[10] Tingting Liang, Hongwei Xie, Kaicheng Yu, Zhongyu Xia, Zhiwei Lin, Yongtao Wang, Tao Tang, Bing Wang, and Zhi Tang. Bevfusion: A simple and robust lidar-camera fusion framework. Advances in neural information processing systems, 35:10421–10434, 2022.

[11] Hongyi Lin, Shouqun Ming, Yang Liu, and Xiaobo Qu. Aefusion: An attention-based ensemble learning approach for bev fusion perception in autonomous modular buses. IEEE Transactions on Intelligent Vehicles, 2024.

[12] Yonglei Liu, Li Qin, Kun Hao, Zhisheng Li, Lu Zhao, and Xiaofang Zhao. Sfd-iafnet: 3d detection method for vehicle small objects based on multi-scale feature enhancement and cross-modal interlaced attention. Measurement Science and Technology, 36(9):095406, 2025.

[13] Yuhao Liu, Bing Tu, Bo Liu, Yan He, Jun Li, and Antonio Plaza. Spatial frequency domain transformation for infrared small target detection. IEEE Transactions on Geoscience and Remote Sensing, 2025.

[14] Zhijian Liu, Haotian Tang, Alexander Amini, Xinyu Yang, Huizi Mao, Daniela Rus, and Song Han. Bevfusion: Multi-task multi-sensor fusion with unified bird’s-eye view representation. arXiv preprint arXiv:2205.13542, 2022.

[15] Zhijian Liu, Haotian Tang, Alexander Amini, Xinyu Yang, Huizi Mao, Daniela L Rus, and Song Han. Bevfusion: Multi-task multi-sensor fusion with unified bird’s-eye view representation. In 2023 IEEE international conference on robotics and automation (ICRA), pages 2774–2781. IEEE, 2023.

[16] Heitor R Medeiros, Atif Belal, Srikanth Muralidharan, Eric Granger, and Marco Pedersoli. Visual modality prompt for adapting vision-language object detectors. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 2172–2182, 2025.

[17] Husnain Mushtaq, Xiaoheng Deng, Ping Jiang, Shaohua Wan, Mubashir Ali, and Irshad Ullah. Gfa-smt: Geometric feature aggregation and self-attention in a multi-head transformer for 3d object detection in autonomous vehicles. IEEE Transactions on Intelligent Transportation Systems, 26(3):3557–3573, 2024.

[18] Husnain Mushtaq, Xiaoheng Deng, Roohallah Alizadehsani, Muhammad Shahid Iqbal, Tamoor Khan, and Adeel Ahmed Abbasi. Sc3d: Semantic-guided and class-adaptive cross-domain fusion for 3d object detection in autonomous vehicles. Expert Systems with Applications, 268: 126359, 2025.

[19] Husnain Mushtaq, Sohaib Latif, Muhammad Saad Bin Ilyas, Syed Muhammad Mohsin, and Mohammed Ali. Cls-3d: Content-wise lidar-camera fusion and slot reweighting transformer for 3d object detection in autonomous vehicles. IEEE Access, 13:69840–69856, 2025.

[20] Shazib Qayyum, Xiaoheng Deng, Husnain Mushtaq, Ping Jiang, Shaohua Wan, and Irsha Ullah. Bevformer++: Enhancing bev fusion with normalized embedding and range attention for 3d object detection. Expert Systems with Applications, page 131131, 2026.

[21] Charles R Qi, Hao Su, Kaichun Mo, and Leonidas J Guibas. Pointnet: Deep learning on point sets for 3d classification and segmentation. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 652–660, 2017.

[22] Charles R Qi, Wei Liu, Chenxia Wu, Hao Su, and Leonidas J Guibas. Frustum pointnets for 3d object detection from rgb-d data. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 918–927, 2018.

[23] Charles Ruizhongtai Qi, Li Yi, Hao Su, and Leonidas J Guibas. Pointnet++: Deep hierarchical feature learning on point sets in a metric space. Advances in neural information processing systems, 30, 2017.

[24] Shaoshuai Shi, Chaoxu Guo, Li Jiang, Zhe Wang, Jianping Shi, Xiaogang Wang, and Hongsheng Li. Pv-rcnn: Point-voxel feature set abstraction for 3d object detection. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 10529–10538, 2020.

[25] Yongchao Song, Jiping Bi, Lijun Sun, Zhaowei Liu, Yahong Jiang, and Xuan Wang. Freq-3dlane: 3d lane detection from monocular images via frequency-aware feature fusion. IEEE Transactions on Intelligent Transportation Systems, 2025.

[26] Zhonghan Tao, Qianqian Xin, Yunpu Liu, Yanan Li, and Xichang Liang. F3dnet: Frequencydomain fusion for 3d object detection. In 2025 7th International Conference on Frontier Technologies of Information and Computer (ICFTIC), pages 749–754. IEEE, 2025.

[27] Muhammad Uzair, Jian Dong, Ronghua Shi, Husnain Mushtaq, and Irshad Ullah. Channelwise and spatially guided multimodal feature fusion network for 3-d object detection in autonomous vehicles. IEEE Transactions on Geoscience and Remote Sensing, 62:1–15, 2024.

[28] Muhammad Uzair, Jian Dong, Ronghua Shi, Husnain Mushtaq, and Irshad Ullah. Trans-lgs: Transformer-based local graph structure for 3d object detection in autonomous vehicles. IEEE Transactions on Vehicular Technology, 2025.

[29] Lingyun Wang, Bingjie Wang, Jay Chhablani, Jose Alain Sahel, and Shaohua Pi. Freqformer: Frequency-domain transformer for 3-d reconstruction and quantification of human retinal vasculature. IEEE Transactions on Biomedical Engineering, 2025.

[30] Xiaoyi Wang, Jun Du, Qingxuan Lv, Peng Wang, Xianchao Zhang, Jian Cheng, and Henry Leung. Hyperspectral anomaly detection using dual-branch network based on frequency domain learning. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2025.

[31] Zhitao Wen, Jinhai Liu, Huaguang Zhang, and Fengyuan Zuo. Exploring fine-grained visual-text feature alignment with prompt tuning for domain-adaptive object detection. IEEE Transactions on Cybernetics, 2025.

[32] Hai Wu, Chenglu Wen, Wei Li, Xin Li, Ruigang Yang, and Cheng Wang. Transformationequivariant 3d object detection for autonomous driving. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 37, pages 2795–2802, 2023.

[33] Hai Wu, Chenglu Wen, Shaoshuai Shi, Xin Li, and Cheng Wang. Virtual sparse convolution for multimodal 3d object detection. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 21653–21662, 2023.

[34] Xiaopei Wu, Liang Peng, Honghui Yang, Liang Xie, Chenxi Huang, Chengqi Deng, Haifeng Liu, and Deng Cai. Sparse fuse dense: Towards high quality 3d detection with depth completion. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 5418–5427, 2022.

[35] Xinhao Xiang, Simon Dräger, and Jiawei Zhang. 3diffusiondet: Diffusion model for 3d object detection with robust lidar-camera fusion. In ICASSP 2026-2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 10157–10161. IEEE, 2026.

[36] Yichen Xie, Chenfeng Xu, Marie-Julie Rakotosaona, Patrick Rim, Federico Tombari, Kurt Keutzer, Masayoshi Tomizuka, and Wei Zhan. Sparsefusion: Fusing multi-modal sparse representations for multi-sensor 3d object detection. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 17591–17602, 2023.

[37] Mingwei Xing, Yao Wu, Yachao Zhang, and Yanyun Qu. Prompt-driven multi-modal unsupervised domain adaptation for 3d semantic segmentation. In 2025 IEEE International Conference on Multimedia and Expo (ICME), pages 1–6. IEEE, 2025.

[38] Shaoqing Xu, Dingfu Zhou, Jin Fang, Junbo Yin, Zhou Bin, and Liangjun Zhang. Fusionpainting: Multimodal fusion with adaptive attention for 3d object detection. In 2021 IEEE international intelligent transportation systems conference (ITSC), pages 3047–3054. IEEE, 2021.

[39] Junjie Yan, Yingfei Liu, Jianjian Sun, Fan Jia, Shuailin Li, Tiancai Wang, and Xiangyu Zhang. Cross modal transformer: Towards fast and robust 3d object detection. In Proceedings of the IEEE/CVF international conference on computer vision, pages 18268–18278, 2023.

[40] Yan Yan, Yuxing Mao, and Bo Li. Second: Sparsely embedded convolutional detection. Sensors, 18(10):3337, 2018.

[41] Zeyu Yang, Jiaqi Chen, Zhenwei Miao, Wei Li, Xiatian Zhu, and Li Zhang. Deepinteraction: 3d object detection via modality interaction. Advances in Neural Information Processing Systems, 35:1992–2005, 2022.

[42] Tianwei Yin, Xingyi Zhou, and Philipp Krahenbuhl. Center-based 3d object detection and tracking. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 11784–11793, 2021.

[43] Tianwei Yin, Xingyi Zhou, and Philipp Krähenbühl. Multimodal virtual point 3d detection. Advances in Neural Information Processing Systems, 34:16494–16507, 2021.

[44] Jin Hyeok Yoo, Yecheol Kim, Jisong Kim, and Jun Won Choi. 3d-cvf: Generating joint camera and lidar features using cross-view spatial feature fusion for 3d object detection. In Computer vision–ECCV 2020: 16th European conference, Glasgow, UK, August 23–28, 2020, proceedings, part XXVII 16, pages 720–736. Springer, 2020.

[45] Can Zhang, Feipeng Da, and Shaoyan Gai. Point clouds feature frequency domain analysis based on multilayer perceptron. The Visual Computer, 41(2):1007–1020, 2025.

[46] Hanxue Zhang, Zetong Yang, Yanan Sun, Li Chen, Fei Xia, Fatma Güney, and Hongyang Li. Test-time correction: An online 3d detection system via visual prompting. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2025.

[47] Yin Zhou and Oncel Tuzel. Voxelnet: End-to-end learning for point cloud based 3d object detection. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 4490–4499, 2018.

[48] Yin Zhou, Pei Sun, Yu Zhang, Dragomir Anguelov, Jiyang Gao, Tom Ouyang, James Guo, Jiquan Ngiam, and Vijay Vasudevan. End-to-end multi-view fusion for 3d object detection in lidar point clouds. In Conference on Robot Learning, pages 923–932. PMLR, 2020.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope? Answer: [Yes] Justification: The claims made match the experimental results.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes] Justification: Limitations have been discussed.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Justification: We have discussed the details fully and the code will be attached in the supplementary.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material? Answer: [Yes] Justification: The code will be attached in the supplementary.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results? Answer: [Yes] Justification: We have included all the details

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments? Answer: [Yes] Justification: We have included statistical significance.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments? Answer: [Yes] Justification: We have included the information.

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?Answer: [Yes]

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: We have discussed the broader impacts

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: We have properly cited the used code, data and models, etc

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [N/A]

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

## A Supplementary Material Overview

This supplementary material provides implementation and evaluation details for Intervene3D, a controlled-inference framework for multimodal BEV perception under partial observability. We describe the distinction between controlled and external benchmark comparisons, the construction of sensor-predicted control, the metric-bounded intervention operator (IaO), its theoretical scope, phaseaware spectral alignment, robustness and ablation results, implementation settings, and limitations. We also separate the proposed KITTI OXTS subset analysis from the full-validation evaluation because the subset protocol and numerical results require independent verification.

The primary evidence for the proposed modules comes from controlled comparisons using matched detector components and evaluation conditions. Published KITTI and nuScenes comparisons provide benchmark context but do not isolate the effect of the proposed modules when architectures, training schedules, input resolutions, or temporal settings differ.

## B Controlled Evaluation Protocol

Controlled configurations share LiDAR voxelization, image resolution, image backbone, BEV decoder, detection head, optimizer, augmentation policy, training schedule, and corruption protocol; only the component under investigation is changed. Comparisons cover spatial fusion, spectral fusion with and without phase correction, prompt concatenation/FiLM, BEV completion, a parametermatched residual refiner, and IaO variants. The residual refiner assesses whether unbounded feature updates yield comparable accuracy, robustness, and false-positive behavior to bounded intervention.

External benchmark results on KITTI and nuScenes are reported separately. Cross-paper improvements should not be attributed solely to IaO or spectral alignment because the published systems may differ in backbone, detection head, input resolution, sensor utilization, or temporal context.

## C Control Signal Construction and Non-Leakage

Intervene3D represents structured control by τ . A control generator maps τ and the permitted scene context into constraint parameters S for the differentiable energy $C ( z ; { \mathcal { S } } )$ . We distinguish three sources.

**Exogenous control.** HD maps, route priors, V2X messages, weather metadata, and policy constraints are possible externally supplied sources. They are not used in the main KITTI and nuScenes evaluation.

**Sensor-predicted control.** The main results use $\tau   =   \Phi ( x )$ , where a lightweight predictor Φ receives permitted RGB–LiDAR information and outputs coarse class-presence cues, count intervals, ego-centric admissibility fields, layout descriptors, and reliability information. The predictor is trained using coarse targets constructed from training annotations, then frozen during detector optimization. Its output is detached before IaO and is computed once per input rather than being regenerated after refinement.

**Oracle coarse control.** Coarse summaries derived from evaluation annotations are used only in a labeled oracle upper-bound diagnostic, not in the main model results.

## C.1 Evaluation-Time Information Flow

At validation and test time, no ground-truth boxes, object counts, class labels, or annotation-derived admissibility fields are passed to Φ or IaO. The annotation-based target-construction pathway is disabled. Sensor-predicted control is not the same as exogenous information: both $z _ { 0 }$ and τ depend on the observed inputs, even though their computational pathways and optimization roles are separated.

## C.2 Control-Source Diagnostics

The main-paper prompt-source study compares neutral, random, swapped, predicted, and oracle coarse control on KITTI validation. The reported results are reproduced in Table 11. The conflict metric $\Delta \mathrm { A P }$ is the difference between conflict and normal Moderate $\mathrm { A P _ { 3 } } _ { D } ;$ values closer to zero indicate lower degradation. False-positive (FP) inflation is reported as a relative percentage.

Table 11: Control-source diagnostics on KITTI validation (values from the main paper).

| Control | AP ↑ | Extri. AUC ↑ | Conflict ∆AP ↑ | FP ↓ |
| --- | --- | --- | --- | --- |
| Neutral | 88.91 | 77.18 | -2.42 | 10% |
| Random | 88.47 | 76.44 | -3.08 | 17% |
| Swapped | 88.18 | 75.92 | -3.56 | 22% |
| Predicted | 89.75 | 78.71 | -1.37 | 4% |
| Oracle coarse | 90.28 | 79.34 | -0.86 | 3% |

Random and swapped control yield lower performance than predicted control in the reported runs. These interventions probe reliance on scene-specific information but do not by themselves prove absence of information leakage or generalization to independent external guidance.

## D Metric-Bounded Controlled Inference

For sensor observation $x ,$ the evidence encoder produces the initial BEV latent $z _ { 0 }   =   \phi ( x )$ . The model predicts diagonal log-variance $s ( x )$ and uses the positive-definite trust metric

$$
H ( x ) = \mathrm { d i a g } ( \exp ( - s ( x ) ) ) .\tag{4}
$$

Given a fixed control specification S, IaO seeks to reduce the differentiable constraint energy subject to a bounded deviation from the evidence latent:

$$
\operatorname* { m i n } _ { z } C ( z ; \mathcal { S } ) \quad \operatorname { s . t . } \quad \| z - z _ { 0 } \| _ { H } ^ { 2 } \leq 2 \delta ( u ) ,\tag{5}
$$

where $\| v \| _ { H } ^ { 2 } = v ^ { \top } H v$ and

$$
\delta ( u ) = \delta _ { \operatorname* { m i n } } + ( \delta _ { \operatorname* { m a x } } - \delta _ { \operatorname* { m i n } } ) u ^ { \gamma } , \qquad u \in [ 0 , 1 ] .\tag{6}
$$

A higher uncertainty score can therefore permit a larger metric-norm intervention budget. This is not a guarantee that the intervention will improve predictions.

## D.1 Constraint Energy

For class $c _ { \flat }$ let $L _ { c } ( z )   \in   \mathbb { R } ^ { H _ { b } \times W _ { b } }$ be the BEV logits and $P _ { c } ( z ) = \sigma ( L _ { c } ( z ) )$ . With count interval $[ m _ { c } , M _ { c } ]$ , soft occupancy mass $\begin{array} { r } { N _ { c } ( z ) = \sum _ { i , j } \bar { P _ { c } ( z ) } _ { i j } } \end{array}$ , admissibility field $\overleftrightarrow { A } _ { c } \in [ 0 , 1 ] ^ { H _ { b } \times W _ { b } }$ , a n d nonnegative weights $\alpha _ { c } , \beta _ { c }$ , define

$$
\begin{aligned} { \mathcal { L } _ { c } ^ { \operatorname { c o u n t } } ( z ) = \operatorname { R e L U } ( m _ { c } - N _ { c } ( z ) ) ^ { 2 } + \operatorname { R e L U } ( N _ { c } ( z ) - M _ { c } ) ^ { 2 } , } \\ \end{aligned}\tag{7}
$$

$$
\mathcal { L } _ { c } ^ { \operatorname { s p a t i a l } } ( z ) = \frac { 1 } { H _ { b } W _ { b } } \sum _ { i , j } ( 1 - A _ { c } ( i , j ) ) P _ { c } ( z ) _ { i j } ,\tag{8}
$$

$$
C ( z ; \mathcal { S } ) = w ( u ) \sum _ { c } \left[ \alpha _ { c } \mathcal { L } _ { c } ^ { \operatorname { c o u n t } } ( z ) + \beta _ { c } \mathcal { L } _ { c } ^ { \operatorname { s p a t i a l } } ( z ) \right] ,\tag{9}
$$

where $w ( u ) = \mathrm { c l i p } ( u ^ { \kappa } , 0 , 1 )$ . These differentiable surrogates are used for refinement; satisfying them does not guarantee correct object boxes or post-NMS counts.

## D.2 Refinement Update and Feasibility

Starting from $z _ { 0 } ,$ , the update at step k is

$$
g _ { k } = \nabla _ { z } C ( z _ { k } ; \mathcal { S } ) ,\tag{10}
$$

$$
\begin{aligned} { \widetilde { z } _ { k + 1 } = z _ { k } - \eta _ { k } H ^ { - 1 } g _ { k } , } \\ \end{aligned}\tag{11}
$$

$$
v _ { k } = \widetilde { z } _ { k + 1 } - z _ { 0 } .\tag{12}
$$

The implementation uses the metric-radial feasibility mapping

$$
z _ { k + 1 } =  \begin{cases} { \widetilde { z } _ { k + 1 } , } & { v _ { k } ^ { \top } H v _ { k } \leq 2 \delta ( u ) , } \\ { z _ { 0 } + \sqrt { \cfrac { 2 \delta ( u ) } { v _ { k } ^ { \top } H v _ { k } } } v _ { k } , } & { \mathbf { o t h e r w i s e } . } \\ \end{cases}\tag{13}
$$

This map is the metric projection onto the ellipsoidal trust region when distance is measured in the H-norm; it is not generally the Euclidean projection onto that ellipsoid.

## Algorithm: IaO refinement.

1. Compute $z _ { 0 } , H ,$ uncertainty $u ,$ and the fixed control specification $\mathcal { S }$ from the input.

2. Initialize $z \leftarrow z _ { 0 }$

3. For $k = 0 , \ldots , K   -   1$ , compute $g = \nabla _ { z } C ( z ; \mathcal { S } )$ , form $\widetilde { z } = z   -   \eta _ { k } H ^ { - 1 } g ,$ , and apply Eq. (13) to obtain the next z.

4. Decode $z _ { K }$ with the original BEV decoder and detection head.

The main configuration uses $K   =   3$ . Feasibility follows directly because every mapped iterate belongs to the region $\{ z   :   \| z   -   z _ { 0 } \| _ { H } ^ { 2 }   \leq   2 \delta ( u \dot { ) } \}$ . Convergence to the global minimum of the nonconvex constraint energy is not guaranteed.

## D.3 Scope of the Guarantee

The exact guarantee is

$$
\| z _ { k } - z _ { 0 } \| _ { H } ^ { 2 } \leq 2 \delta ( u ) , \qquad k = 0 , \ldots , K ,\tag{14}
$$

up to numerical precision. It restricts latent displacement and does not guarantee semantic-constraint satisfaction, detection correctness, collision avoidance, or bounded false positives after decoding and NMS.

## E Theoretical Properties

## E.1 Restricted Gaussian KL Interpretation

Consider only Gaussian distributions with identical covariance $H ^ { - 1 }$

$$
\begin{aligned} { q ( z ) = \mathcal { N } ( \mu , H ^ { - 1 } ) , \qquad p ( z \mid x ) = \mathcal { N } ( z _ { 0 } , H ^ { - 1 } ) . } \\ \end{aligned}\tag{15}
$$

Their KL divergence satisfies

$$
\operatorname { K L } ( q \| p ) = \frac { 1 } { 2 } ( \mu - z _ { 0 } ) ^ { \top } H ( \mu - z _ { 0 } ) .\tag{16}
$$

Thus a feasible mean $\mu$ satisfies $\operatorname { K L } ( q \| p ) \leq \delta ( u )$ within this fixed-covariance surrogate family. The detector is not assumed to specify a calibrated probabilistic posterior.

## E.2 Bound on Changes in a Smooth Risk Proxy

Let $R ( z )$ be differentiable and L-smooth with respect to the H-norm in the considered neighborhood of $z _ { 0 } ;$

$$
R ( z ) \leq R ( z _ { 0 } ) + \nabla R ( z _ { 0 } ) ^ { \top } ( z - z _ { 0 } ) + \frac { L } { 2 } \| z - z _ { 0 } \| _ { H } ^ { 2 } .\tag{17}
$$

For any feasible z, generalized Cauchy–Schwarz yields

$$
R ( z ) - R ( z _ { 0 } ) \leq \sqrt { 2 \delta ( u ) } \| \nabla R ( z _ { 0 } ) \| _ { H ^ { - 1 } } + L \delta ( u ) .\tag{18}
$$

This is an upper bound on changes in the chosen smooth proxy, not a proof that $\mathbf { A P }$ or real-world risk improves.

Table 12: Spectral-tokenization and phase-correction isolation on KITTI validation, consistent with the updated main-paper table.

| Variant | Mod. AP<sub>3D</sub> ↑ | Extri. AUC ↑ |
| --- | --- | --- |
| Spatial fusion baseline | 86.73 | 74.20 |
| Spectral tokens w/o phase correction | 88.13 | 75.50 |
| Phase correction only | 88.83 | 76.30 |
| Phase-aware spectral attention | 89.75 | 78.71 |

## E.3 Sensitivity to Trust-Metric Error

Suppose the intended metric is $H \succ 0$ and an estimate is ${ \widehat { H } } = H + E .$ If

$$
\begin{aligned} { \| H ^ { - 1 / 2 } E H ^ { - 1 / 2 } \| _ { 2 } \leq \epsilon < 1 , } \\ \end{aligned}\tag{19}
$$

then

$$
( 1 - \epsilon ) \| v \| _ { H } ^ { 2 } \leq \| v \| _ { \widehat { H } } ^ { 2 } \leq ( 1 + \epsilon ) \| v \| _ { H } ^ { 2 } .\tag{20}
$$

In particular, feasibility under $\widehat { H }$ implies only $\| v \| _ { H } ^ { 2 } \leq 2 \delta ( u ) / ( 1 - \epsilon )$ under H. The bound motivates uncertainty calibration but does not establish that the learned metric is correct.

## F Phase-Aware Spectral Alignment

A translation in a common spatial coordinate system induces a frequency-dependent phase shift under the Fourier shift theorem. Camera–LiDAR extrinsic perturbation is more general: it may involve 3D rotation, translation, projection differences, incomplete field-of-view overlap, and occlusion. Accordingly, phase correction is used as a feature-level alignment bias, not as an exact extrinsiccalibration solver.

For spectral representations $F _ { I } = A _ { I } e ^ { j \varphi _ { I } }$ and $F _ { L } = A _ { L } e ^ { j \varphi _ { L } }$ , the alignment module predicts

$$
\Delta \varphi = f _ { \Delta } ( \operatorname { G A P } ( A _ { I } ) , \operatorname { G A P } ( A _ { L } ) ) , \qquad \varphi _ { L } ^ { \operatorname { c o r r } } = \varphi _ { L } - \Delta \varphi .\tag{21}
$$

Corrected spectral features are divided into radial frequency bands and fused through cross-modal attention. Because the modalities may originate from different spatial sampling geometries, any shared-coordinate interpretation must be restricted to the aligned feature representation rather than raw 2D camera and 3D LiDAR frequency grids.

## F.1 Spectral Isolation Results

The updated main-paper isolation table reports the values in Table 12. The full configuration has the highest reported Moderate $\mathrm { A P } _ { 3 D }$ and extrinsic AUC in this comparison, improving over spatial fusion by 3.02 and 4.51 points, respectively. These results describe the listed experimental configurations; the phase model’s ability to recover physical extrinsic parameters has not been established.

## G Evidence-Trust Metric and Feasibility

The trust metric governs the geometry of allowable intervention while the uncertainty-dependent scalar budget controls its overall magnitude. A meaningful metric is expected to restrict intervention around reliable features and allow more freedom where evidence is uncertain; this interpretation depends on how well the uncertainty estimates track actual errors.

The main-paper feasibility audit reports zero observed violations across clean, sparse-LiDAR, extrinsic-perturbation, and image-occlusion settings. Mean normalized radius values are 0.842, 0.889, 0.918, and 0.934, respectively; the maximum reported normalized radius is no greater than 1.000. The reported numerical violation test is $\| z _ { K } - \overset { \mathbf { 1 } } { z _ { 0 } } \| _ { H } ^ { 2 } > 2 \delta ( u ) + 1 0 ^ { - 6 }$

Table 13: Reported Intervene3D implementation parameters. Entries marked “verify” or “implementation-dependent” must be resolved from the final training configuration before release.

| Hyperparameter | Value |  |  |
| --- | --- | --- | --- |
| Optimizer | AdamW | Hyperparameter | Value |
| Learning rate | 2 × 10− | Scene-description prompt | Enabled |
| Weight decay | 10-2 | Prompt predictor Φ | Pretrained, frozen |
| KITTI / nuScenes epochs | 74 / 400 | Control at test time | Sensor-predicted |
| Batch size per GPU | 8 (verify) | Prompt dimension | 512 (verify) |
| Gradient norm clipping | 10 (verify) | Maximum count Kmax | 20 (verify) |
| KITTI split | 3,712 /3,769 | Prompt interval mass | 0.8 (verify) |
| KITTI classes | Car, Pedestrian, Cy- | Scene conditioning | Enabled |
| Point features | clist x, y, z, intensity | Scene feature dimension | 256 (verify) |
| Number of point features | 4 (verify config) | IaO steps K | 3 |
| KITTI voxel size | 0.1 m | IaO step size η | 0.1 (verify) |
| nuScenes voxel size | 0.2 m | Maximum step size | 50 (verify definition) |
| Max points per voxel | 5 (verify) | Count loss weight α | 0.1 (verify) |
| Max voxels train/test | 16,000 / 40,000 (ver- | Spatial loss weight β Metric bound | 0.02 (verify) Enabled |
| 3D backbone | ify) | Uncertainty gating | Enabled |
|  | InterveneVirConv8x (verify) | Backtracking | Enabled (verify) |
| Image backbone | ConvNeXt | Energy tolerance | 10−4 (verify) |
| Image pretrained | True (verify) | Detection loss weight | 1.0 |
| Image feature dimension | 512 (verify) | Spectral loss weight Prompt-stability weight | 0.02 (verify) |
| Image transform | FFT | Refinement-consistency weight | 0.05 (verify) |
| LiDAR transform | 3D FFT / Fourier (ver- | BEV feature dimension | 0.05 (verify) |
|  | ify choice) | 2D BEV backbone size | 256 (verify) 128 (verify meaning) |
| Frequency bands B Token dimension d | 4 (verify) | Dense head | AnchorHeadSingle |
| Phase alignment | 128 (verify) |  | (verify) |
| Spectral fusion | Enabled | ROI head | TEDMHead (verify) |
|  | Band attention | NMS threshold | 0.1 (verify) |
| Cross-attention heads Cross-attention dropout | 16 (verify) 0.1 (verify) |  |  |

The trust-calibration comparison reports ECE/NLL/uncertainty–error correlation of 0.043/0.221/0.84 for the learned diagonal metric, with extrinsic AUC 78.71 and rounded FP inflation 4%. The fixed-isotropic configuration reports 0.089/0.314/0.63, AUC 77.21, and FP inflation 6.8%. Calibration measures are not reported for the identity metric. These results are empirical diagnostics, not a safety certificate.

## H Implementation and Reproducibility

**Compute resources.** The supplied draft reports two NVIDIA A6000 GPUs with 48 GB memory each, approximately 8 hours per KITTI run, and approximately 336 hours per nuScenes run. These resource measurements and the batch-size assumptions should be checked against final training logs before submission.

Controlled comparisons share the data pipeline, image resolution, backbone, decoder, detection head, training schedule, optimizer, and augmentation settings, except for explicitly stated component changes. KITTI uses the standard 3,712/3,769 training/validation split. On nuScenes v1.0, performance is measured using mAP and NDS. Unless otherwise stated, the stated configuration uses single-frame LiDAR and camera observations.

## I Model Configuration Summary

The full system consists of RGB and LiDAR feature encoders, frequency-band tokenization, phaseaware attention fusion, a frozen scene-description predictor, and the metric-bounded IaO operator. The refined BEV latent is decoded with the same detection head used for controlled baselines. Table 14 summarizes the configuration at a system level.

Table 14: Compact configuration summary.

| Component | Configuration |
| --- | --- |
| Modalities | LiDAR and RGB camera |
| Control source | Sensor-predicted scene description |
| Test annotations for main control | Not used |
| Image backbone | ConvNeXt |
| Image spectral encoding | FFT and band tokenization |
| LiDAR spectral encoding | 3D FFT / Fourier (verify choice) |
| Spectral fusion | Phase-aware cross-modal attention |
| Prompt predictor | Pretrained, frozen Φ |
| IaO | Three metric-bounded refinement steps |
| Trust metric | Learned diagonal H(x) |
| Detector decoder and head | Matched to controlled baseline |
| Optimizer | AdamW |
| KITTI / nuScenes epochs | 74 / 400 |

## J Experimental Results and Analysis

## J.1 Robustness Under Sensor Corruption

The main paper reports severity-swept robustness AUC on KITTI Moderate $\mathrm { A P } _ { 3 D }$ . Under LiDAR sparsification, Intervene3D obtains 83.83, marginally below the residual-refiner baseline (83.95). Under camera–LiDAR extrinsic perturbations, Intervene3D obtains 78.71, compared with 76.95 for the residual refiner. Under image occlusion, it obtains 89.56, compared with 89.35 for the residual refiner. Thus, the proposed model leads in two of these three reported perturbation families, not all three.

## J.2 Prompt–Evidence Conflict

Under conflicting control, the main-paper results for Intervene3D change from 89.75 to 88.38 Moderate $\mathrm { A P _ { 3 } } _ { D }$ , giving $\Delta \mathrm { A P } = - 1 . 3 7$ and rounded FP inflation of 4%. The prompt-concatenation baseline reports a 4.70-point AP decrease and 31% FP inflation, whereas BEV completion reports a 3.50-point decrease and 18% FP inflation. Because clean baseline AP differs across some reported ablations, these results should be compared only within the corresponding controlled protocol.

## J.3 nuScenes Benchmark Context

Intervene3D reports 72.1 mAP and 74.9 NDS on nuScenes validation, compared with the strongest listed external results of 71.8 mAP and 74.5 NDS. Different backbones and training pipelines prevent attributing these modest differences to a single component.

## K Ablation Studies

**Component isolation.** In the main-paper controlled ablation, spatial fusion obtains 86.73 Moderate $\mathrm { A P } _ { 3 D }$ and 74.20 extrinsic AUC. Spectral fusion without IaO obtains 89.56 and 78.05; IaO without spectral fusion obtains 89.28 and 77.82; the full model obtains 89.75 and 78.71, with 4% conflict FP inflation. These comparisons suggest complementary contributions, although the incremental improvements differ by metric and setting.

**Spectral tokenization and phase correction.** The phase-isolation results are reproduced in Table 12; the combined variant obtains the largest reported AP and extrinsic AUC in that set. The number of frequency bands is reported as $\bar { B = 4 }$ in the configuration. The original supplementary draft describes a sweep over $B \in \{ 2 , 4 , 8 , 1 6 \}$ but does not provide the corresponding numerical observations; consequently, an optimality claim is deferred until those measurements are supplied.

**Structured control and unbounded refinement.** Prompt concatenation/FiLM and a matched residual refiner assess whether gains can be achieved by standard conditioning or refinement without the proposed metric bound. The main-paper component table reports 88.36 AP, 75.62 extrinsic AUC, and 12% FP inflation for prompt concatenation/FiLM; the matched residual refiner reports 88.93, 76.81, and 9%, respectively.

**Auxiliary losses.** The detector objective combines detection, spectral consistency, prompt stability, and refinement consistency terms. The provided materials specify their form and example weights but do not include a numeric loss-removal table. No quantitative gain is attributed to an individual auxiliary loss here without those results.

## L Sensitivity, Stability, and Efficiency

The extra IaO cost depends on the number of refinement steps K and the cost $C _ { \mathcal { C } }$ of evaluating the constraint gradient, approximately $\mathcal { O } ( K C _ { \mathcal { C } } )$ beyond the evidence encoder. Since H is diagonal, both preconditioning and the radial feasibility map require operations linear in latent dimension. Feasibility does not ensure monotonic energy reduction with arbitrary step sizes or monotonic improvement in AP.

The main paper reports an increase from 102 to 110 GFLOPs (approximately 7.8%), throughput declining from 22 to 20 frames/s, and memory increasing from 8.4 to 8.9 GB relative to the named BEVFusion baseline. Hardware, batch size, precision, and profiling protocol should accompany these numbers when the final experiment logs are available.

## M Qualitative and Failure-Case Analysis

Qualitative analysis should contrast the original and refined detections under sparse LiDAR, camera– LiDAR misalignment, image occlusion, and conflicting control. Examples should include both corrected detections and failure cases. No qualitative figures were included in the supplied supplementary source, so no specific visual outcome is claimed here.

Expected failure modes include objects absent from both modalities, severe calibration drift, inaccurate or stale control, distribution shift, and nonlinear decoding that amplifies modest latent changes into false detections. The method changes an evidence-derived latent; it is not a complete missing-object reconstruction system.

## N External Control and Test-Time Correction

The original supplementary draft contains a proposed KITTI OXTS subset analysis and a comparison with test-time correction. Unlike the main benchmark results, the supplied numbers have not been associated with a verified sample-ID list, subset size, or final evaluation logs. The tables below therefore preserve the supplied figures only as unverified draft values; they must not be presented as confirmed experimental findings.

## N.1 KITTI OXTS Evaluation Protocol

The intended evaluation uses KITTI samples for which RGB, LiDAR, annotations, and OXTS measurements are jointly available. Before publication, report the exact subset size, selection rules, sample IDs, coordinate conversions, and whether all compared approaches were evaluated on identical examples. None of these details is established by the supplied text.

## N.2 Exogenous Control from OXTS

The proposed external control is derived from GPS/IMU ego-motion trajectories and is intended to provide a coarse driving-corridor and heading prior. It replaces only the spatial portion of the structured control; the remaining control components and detector are unchanged. OXTS ego-motion is not equivalent to object-level semantics or independent ground-truth object annotations.

Table 15: KITTI OXTS subset control-source comparison.

| Control source | AP<sub>3D</sub> ↑ | Extr. AUC ↑ | Conflict ∆AP ↑ | FP ↓ |
| --- | --- | --- | --- | --- |
| No control | 88.01 | 74.20 | - | - |
| Sensor-predicted | 89.75 | 78.71 | -1.12 | 4.2% |
| Exogenous OXTS | 89.83 | 79.18 | -0.87 | 3.8% |
| Oracle coarse | 90.02 | 79.62 | -0.61 | 3.4% |

Table 16: Proposed test-time correction comparison.

| Method | AP<sub>3D</sub> ↑ | LiDAR AUC ↑ | Extr. AUC ↑ | ∆AP ↑ | FP ↓ |
| --- | --- | --- | --- | --- | --- |
| Baseline detector | 88.01 | 84.92 | 74.20 | - | - |
| Test-time correction | 89.18 | 86.96 | 77.63 | -1.71 | 6.9% |
| Residual refiner | 89.08 | 86.44 | 77.12 | -1.86 | 7.9% |
| Intervene3D | 89.75 | 87.61 | 78.71 | -1.20 | 4.2% |

The OXTS-subset values must not be merged with the full KITTI prompt-source table. In particular, its sensor-predicted conflict change (−1.12) and FP inflation (4.2%) differ from the full-validation figures (−1.37 and 4%). Such differences require distinct subset/protocol documentation and cannot be explained by rounding alone.

## N.3 Comparison with Test-Time Correction

The original draft also proposes a comparison with the test-time correction method of Zhang et al. [46] and a matched residual refiner. The common backbone, training schedule, corruption settings, and sample subset must be verified before making controlled-comparison claims.

These draft values suggest a potential advantage for Intervene3D within the proposed comparison; they do not establish it until the experimental protocol is confirmed. The −1.20 conflict change here differs from both the OXTS control-source table (−1.12) and the full-validation table (−1.37), and must be resolved from actual logs rather than harmonized by assumption.

## N.4 Scope of External-Control Evidence

Even with a verified OXTS subset, the result would demonstrate only that IaO can consume a specific coarse ego-motion-derived spatial prior. It would not demonstrate generalization to arbitrary HD maps, V2X communications, route-planner constraints, or unconstrained external instructions.

## O Limitations, Safety Considerations, and Broader Impact

**Absent evidence and false negatives.** IaO cannot reliably recover objects that are unobserved by both LiDAR and camera. It is intended to refine ambiguous evidence, not infer arbitrary missing scenes.

**Predicted control and leakage risk.** Because the main control is predicted from sensor observations and trained with coarse annotation supervision, it may inherit dataset priors. Neutral, swapped, random, and oracle comparisons help diagnose behavior but do not completely exclude leakage or distribution-shift failures.

**Latent versus detection-level guarantees.** The feasibility result constrains $\| z _ { K } - z _ { 0 } \| _ { H }$ for the learned metric; it does not guarantee correct decoded boxes, valid post-NMS constraints, controlled false negatives, or safe downstream behavior.

**Phase alignment and metric calibration.** Phase correction is most defensible for mild displacement in a shared feature representation, not general 3D extrinsic recalibration. An inaccurate uncertainty metric may allow excessive intervention or suppress useful correction.

**Deployment and societal impact.** Automated driving is safety-critical. Before real-world deployment, the system requires evaluation under hardware faults, adverse weather, heavy occlusion, severe calibration drift, domain shift, and stale or adversarial control. A bounded latent change should not be represented as certified driving safety.

## P Supplementary Conclusion

Intervene3D introduces an explicit and auditable interface for bounded test-time refinement of multimodal BEV latents. The supplied experiments report competitive clean detection, stronger robustness in two of three evaluated corruption families, reduced conflict-induced degradation, and zero observed violations of the implemented latent trust region. These observations support controlled latent intervention but do not certify detection correctness, general external-control transfer, or safety. Future release materials should resolve the unverified OXTS subset, test-time correction comparison, detailed model settings, and missing sensitivity measurements before those claims are treated as reproducible evidence.