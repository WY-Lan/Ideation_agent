# Heavy-Tailed Flow Matching via Random Clocks

Zhouhao Yang<sup>\*</sup> Yezhen Wang† Kenji Kawaguchi† [zyang145@jhu.edu](mailto:zyang145@jhu.edu)[e1154541@u.nus.edu](mailto:e1154541@u.nus.edu)[kenji@comp.nus.edu.sg](mailto:kenji@comp.nus.edu.sg) Vladimir Braverman‡ Haoyang Cao<sup>\*</sup> [vova@cs.jhu.edu](mailto:vova@cs.jhu.edu) [hycao@jhu.edu](mailto:hycao@jhu.edu)

## Abstract

Heavy-tailed data arise in many domains where rare events carry disproportionate importance, such as imbalanced image datasets, financial returns, and weather extremes. Standard diffusion and flow-matching models typically begin from Gaussian noise or Gaussian source distributions, which yield tractable training targets but provide a poor inductive match for heavy-tailed data. We propose Heavy-Tailed Flow Matching via Random Clocks (HTFM), a framework that portrays heavy-tailed sources as mixtures of clock-conditioned Gaussian sources. Conditioning on a given clock path, the source distribution and flow are Gaussian; marginalizing over the clock gives a Gaussian scale mixture covering Gaussian, α-stable, and Student-t families. To make the clock-conditioned vector field practical, we encode the path-valued clock using truncated logsignature features, allowing the velocity field to adapt to the realized conditional space with negligible overhead. Empirically, on 2D imbalanced α-stable mixtures, CIFAR10-LT, and HRRR weather fields, HTFM improves mode coverage, sample quality, and tail-statistic recovery over Gaussian flow matching and competitive heavy-tailed baselines, while retaining the low-NFE sampling advantage of flow matching. Moreover, the random-clock formulation further provides a practical tail-control interface: by varying only the clock law or tail parameter, the same architecture can calibrate the “heaviness” of generated tails across different distribution families.

## 1 Introduction

In many real-world applications, rare or atypical observations carry disproportionately large impact relative to typical ones [8, 40]: hurricanes and heatwaves in operational weather and climate models [41, 12, 37, 15], the tail of asset returns in financial risk modeling [9, 13, 10], and minority classes in long-tailed image datasets [6, 32, 46]. A generative model is useful in such regimes only insofar as it reproduces these rare events with the right frequency and magnitude.

This requirement is difficult for two related reasons. First, extreme observations are rare by construction, so empirical training data contains few samples from the relevant tail regions [15]. Second, many deep generative modeling pipelines begin from simple light-tailed randomness: variational autoencoders and generative adversarial networks commonly use Gaussian or uniform latent priors [22, 14], while state-of-the-art diffusion and flow-matching models typically use Gaussian noising processes or Gaussian source distributions [18, 43, 29]. When the data distribution has substantially heavier tails, this light-tailed source is a poor inductive match: the model must learn tail behavior through the learned transport, which can make rare events difficult to reproduce accurately.

A natural response is to replace the Gaussian source or noise with a heavy-tailed alternative. In diffusion and score-based modeling, Lévy-Itô models [45, 39] use α-stable noise but require nonlocal fractional-score machinery and are tied to a particular stable family. Denoising Lévy probabilistic models (DLPM) [42] adapt the DDPM [18] construction to α-stable noise and use a denoising objective with robust aggregation over heavy-tailed randomness. Student-t-based diffusion and flow models [36] use Student-t kernels with a γ-divergence training loss and are restricted to the finite-variance regime $\nu > 2$ . Other constructions specialize the source or noise to heavy-tailed families such as Cauchy noise [28] or finite-activity jump diffusions [4]. Related tail limitations have also been studied for normalizing flows [19, 17]. These approaches demonstrate the value of heavy-tailed generative mechanisms, but they are typically built around a specific tail family and the corresponding score, kernel, sampler, or loss aggregation. In practice, the appropriate tail mechanism is rarely known in advance; a method built for one heavy-tailed family may be misspecified for another.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Department of Applied Mathematics and Statistics, Johns Hopkins University.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>†</sup>School of Computing, National University of Singapore.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">‡Department of Computer Science, Johns Hopkins University.</span></small>

This leaves a gap for flow matching [29, 31, 1]. Flow matching learns an ordinary differential equation (ODE) that transports a source distribution to the data distribution by regressing tractable velocity targets along prescribed probability paths, rather than simulating a long reverse diffusion chain. This often enables high-quality sampling with a substantially lower number of function evaluations (NFE), and rectified-flow and optimal-transport variants further sharpen this sample-efficiency advantage [30, 44, 38, 24]. A heavy-tailed analogue of flow matching should therefore preserve the low-NFE advantages of flow matching while allowing source laws with heavier tails than Gaussians. Existing heavy-tailed diffusion and flow constructions make important progress, but their targets or divergences are usually derived separately for each chosen heavy-tailed family.

In this paper, we propose Heavy-Tailed Flow Matching via Random Clock (HTFM). A random clock is a nondecreasing path-valued latent variable that controls the conditional covariance of the source distribution. Conditioning on a given clock path, the source distribution and the corresponding affine flow between source and data are Gaussian, so the endpoint-conditioned velocity target has the same algebraic form as in Gaussian conditional flow matching. After marginalizing over the clock, the source and flow can be heavy-tailed.

The random-clock viewpoint gives a unified construction for several representative tail mechanisms. A deterministic clock recovers vanilla Gaussian flow matching; an α-stable subordinator clock yields α-stable source marginals; and an inverse-gamma clock recovers Student-t marginals for any $\nu \; > \; 0$ , including the infinite-variance regime $\nu ~ \leq ~ 2$ not covered by finite-variance Student-t constructions [36]. Across these choices, the endpoint-conditioned target is derived in the same clock-conditioned Gaussian space, avoiding family-specific score formulas, direct use of generally unavailable α-stable densities, or Student-t-specific kernels.

The remaining difficulty is that the pathwise optimal vector field is determined by the realized clock path, an infinite-dimensional object. Passing the full path into the velocity field would amount to an operator-learning problem [25] and would undermine the practical simplicity of flow sampling. We instead characterize the clock path by a finite-dimensional truncated logsignature feature [33, 7]. Path signatures enable universal finite-dimensional representations of stream-valued data and have been used as kernels, feature maps, and differentiable neural components [27, 23, 20, 21, 35]. This lets the velocity field adapt to the realized clock at negligible training and sampling cost.

Empirically, our experiments support three findings about the random clock: (i) heavy-tailed clocks improve over the Gaussian-clock variant across benchmarks; (ii) different clock families behave differently even at matched polynomial tail-decay rates, indicating that the clock family is a meaningful design knob beyond tail heaviness; and (iii) explicit clock conditioning of the velocity field provides gains beyond simply sampling from a heavy-tailed source.

The contributions of our paper can be summarized as follows: 1. A random-clock framework for heavy-tailed flow matching. We introduce HTFM, a flow-matching framework in which a path-valued random clock controls the conditional source covariance. Conditioning on the realized clock gives a Gaussian conditional source and a tractable endpoint-conditioned affine target; marginalizing over clocks recovers Gaussian scale-mixture families, including Gaussian, α-stable, and Student-t sources. 2. Signature-based clock conditioning. We encode the path-valued clock using truncated logsignature features, allowing the neural velocity field to adapt to the realized conditional Gaussian space with negligible additional cost. This provides a finite-dimensional interface for clock-conditioned vector fields. 3. Empirical results. Experiments on 2D imbalanced α-stable mixtures, CIFAR10-LT, and HRRR weather fields show that heavy-tailed clock laws improve over the Gaussian-clock variant and that the clock family remains important even at matched polynomial tail-decay rates. On CIFAR10-LT, HTFM compares favorably with existing heavy-tailed diffusion and ODE-based baselines, especially at low NFE; ablations further show that signature conditioning improves over using a heavy-tailed source alone.

## 2 Preliminaries

## 2.1 Flow matching

Flow matching learns a time-dependent vector field whose ODE transports a source distribution p<sub>0</sub> to the data distribution $p _ { \mathrm { d a t a } }$ . Let $X _ { t } \in \mathbb { R } ^ { d }$ denote the state of the flow at time $t \in [ 0 , 1 ]$ a stochastic process with $X _ { 0 } \sim p _ { 0 }$ and marginal law $p _ { t }   =   \mathrm { L a w } ( X _ { t } )$ . Concretely, consider the ODE flow

$$
\frac { \mathrm { d } X _ { t } } { \mathrm { d } t } = u _ { t } ( X _ { t } ) , \qquad t \in [ 0 , 1 ] , \qquad X _ { 0 } \sim p _ { 0 } ,\tag{2.1}
$$

whose marginal density evolves according to the continuity equation. The goal is to choose $u _ { t }$ so that $p _ { 1 } = p _ { \mathrm { d a t a } }$ Given the probability flow $( p _ { t } ) _ { t \in [ 0 , 1 ] }$ and its marginal velocity field $u _ { t }$ , the ideal marginal flow-matching (FM) objective is

$$
\mathcal { L } _ { \operatorname { F M } } ( \theta ) = \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \mathbb { E } _ { X _ { t } \sim p _ { t } } \Big [ \big \| u _ { \theta } ( X _ { t } , t ) - u _ { t } ( X _ { t } ) \big \| _ { 2 } ^ { 2 } \Big ] .\tag{2.2}
$$

However, the marginal field $u _ { t }$ is usually intractable. Conditional flow matching (CFM) therefore conditions on a data endpoint $X _ { 1 } \sim p _ { \mathrm { d a t a } }$ and specifies an endpoint-conditioned path $p _ { t } ( \cdot \mid X _ { 1 } )$ with tractable conditional velocity $v _ { t } ( \cdot \mid X _ { 1 } )$ . The corresponding objective is

$$
\mathcal { L } _ { \operatorname { C F M } } ( \theta ) = \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \mathbb { E } _ { X _ { 1 } \sim p _ { \operatorname { d a t a } } } \mathbb { E } _ { X _ { t } \sim p _ { t } ( \cdot \mid X _ { 1 } ) } \Big [ \big \| u _ { \theta } ( X _ { t } , t ) - v _ { t } ( X _ { t } \mid X _ { 1 } ) \big \| _ { 2 } ^ { 2 } \Big ] .\tag{2.3}
$$

Under standard $L ^ { 2 } .$ -integrability and differentiability assumptions, the conditional and marginal objectives differ only by a θ-independent constant, so their gradients agree [29, 44]. This $L ^ { 2 } .$ projection principle is the basic mechanism we preserve in our framework proposed later in Section 3.

## 2.2 Heavy-tailed noises as Gaussian scale mixtures

Gaussian and heavy-tailed laws are primarily distinguished by their tail decay. Gaussian tails are exponentially small, whereas many heavy-tailed laws exhibit only polynomial decay. Such laws are often better suited to modeling rare but non-negligible large deviations.

A convenient latent-Gaussian framework for symmetric heavy-tailed modeling is provided by Gaussian scale mixtures. Let V be a latent scale variable and let $G \sim \mathcal { N } ( 0 , I _ { d } )$ be independent of V . A random vector $X \in \mathbb { R } ^ { d }$ is called a Gaussian scale mixture if it admits a representation of the form $X = L ( V ) G$ , where $L ( V ) \in \mathbb { R } ^ { d \times d }$ is a measurable random matrix. Equivalently,

$$
X \mid V \sim \mathcal { N } \big ( 0 , \Sigma ( V ) \big ) , \qquad \Sigma ( V ) : = L ( V ) L ( V ) ^ { \top } .\tag{2.4}
$$

Thus, conditioning on the latent variable V , the law remains Gaussian, whereas marginalizing over specific choices of V can recover a heavy-tailed marginal law. The mechanism is simple:

rare large values of the latent scale generate broad conditional Gaussians, and the mixture assigns non-negligible probability to large deviations even though every conditional component is light-tailed. Representative examples include symmetric α-stable laws and Student-t laws; their concrete scale-mixture forms are recalled in Appendix A.3.

This latent-Gaussian viewpoint suggests a natural strategy for flow matching. Rather than trying to regress directly against a heavy-tailed marginal flow, we condition on the latent mixing object so that the interpolation becomes conditionally Gaussian. We may then derive the conditional flow-matching target in this Gaussian regime and exploit the $L ^ { 2 }$ projection principle from Section 2.1. This conditional-Gaussian perspective is also closely related to [42], which uses a conditioned representation of α-stable noise to build tractable denoising targets for diffusion models.

The Gaussian scale-mixture viewpoint is already broad enough to cover many symmetric heavy-tailed laws and will be the focus of the main development in this paper. A broader latent-Gaussian framework, obtained by allowing a nonzero conditional mean in (2.4) and hence passing from Gaussian scale mixtures to Gaussian mean-variance mixtures, can also accommodate more general families of asymmetric heavy-tailed laws; we defer this extension to Appendix A.4.

## 3 Heavy-Tailed Flow Matching via Random Clocks

This section develops the random-clock framework for heavy-tailed flow matching; a related diffusion-model extension is given in Appendix B.

The latent-Gaussian representation in Section 2.2 suggests replacing the scalar mixing variable V by a path-valued latent object, if we want to work on flow matching. We call this object a random clock. Formally, let $\mathbb { D } ( [ 0 , 1 ] ; \mathbb { R } _ { + } ) : = \{ \tau : [ 0 , 1 ] \to \mathbb { R } _ { + } \bigm | \tau .$ is càdlàg and nondecreasing}, equipped with its Borel σ-field. A random clock is a random element on a probability space $( \Omega _ { T } , \mathcal { F } _ { T } , \mathbb { P } _ { T } ) , \thinspace T : \Omega _ { T } \to \mathbb { D } ( [ 0 , 1 ] ; \mathbb { R } _ { + } )$ , and we write $T _ { [ 0 , 1 ] } = ( T _ { t } ) _ { t \in [ 0 , 1 ] }$ for the full realized clock path. Throughout, $T _ { 0 } = 0$ almost surely.

The clock is sampled independently of the base randomness used to construct the source and target variables, such as a standard Gaussian G and $X _ { 1 } \sim p _ { \mathrm { d a t a } }$ . Clock-dependent sources are nevertheless allowed: for example, $X _ { 0 } = L ( T _ { [ 0 , 1 ] } ) G$ is conditionally Gaussian given the realized clock path but is not independent of the clock after it is formed.

## 3.1 Clock-conditioned dynamics and objectives

Motivated by Section 2.2, we formulate heavy-tailed flow matching pathwise, that is, conditioning on a realized clock path, and reserve the outer averaging over the random clock for the final objective.

Let $T   =   ( T _ { t } ) _ { t \in [ 0 , 1 ] }$ be a random clock<sup>1</sup>, and fix a realization of the full clock path $T _ { [ 0 , 1 ] }$ We write $X _ { t } ^ { T } , \; p _ { t } ^ { T }$ , and $u _ { t } ^ { T }$ for the clock-conditioned process, its law $p _ { t } ^ { T } : = \mathrm { L a w } ( X _ { t } ^ { T } )$ , and its velocity field under this realized clock path. Due to the independence of the data law and the random clock, we write $X _ { 1 } ^ { T } : = X _ { 1 }$ for the terminal data variable, and $p _ { \mathrm { d a t a } } ( \cdot | T _ { [ 0 , 1 ] } ) = p _ { \mathrm { d a t a } }$ We consider the clock-conditioned ODE

$$
\frac { \operatorname { d }  { X } _ { t } ^ { T } } { \operatorname { d }  { t } } =  { u } _ { t } ^ { T } (  { X } _ { t } ^ { T } ) , \qquad t \in [ 0 , 1 ] , \qquad  { X } _ { 0 } ^ { T } \sim p _ { 0 } ^ { T } : = p _ { 0 } ( \cdot \mid  { T } _ { [ 0 , 1 ] } ) ,\tag{3.1}
$$

whose conditional density satisfies the continuity equation $\partial _ { t } p _ { t } ^ { T } + \nabla \cdot ( p _ { t } ^ { T } u _ { t } ^ { T } ) = 0$ . Equivalently, one may view $u _ { t } ^ { T } ( \cdot )$ as the evaluation at $T _ { [ 0 , 1 ] }$ of a measurable map $u _ { t } : \mathbb { R } ^ { d } \times \mathbb { D } ( [ 0 , 1 ] ; \mathbb { R } _ { + } ) \to \mathbb { R } ^ { d }$ Our goal is to construct, for each realized $T _ { [ 0 , 1 ] }$ , a flow from $p _ { 0 } ^ { T }$ at time $t = 0$ to the terminal law $p _ { \mathrm { d a t a } }$ at time $t = 1$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>When appearing as a superscript, T indicates the clock path and is not an exponent or transpose.</span></small>

![](images/page_4_chart_0.jpg)

Figure 1: Overview of random-clock conditioning for heavy-tailed flow matching. The right column shows two realized clock paths: a large clock realization (top) and a small clock realization (bottom). For each fixed clock path $T ,$ the source distribution is conditionally Gaussian, and the model learns a clock-conditioned flow from this light-tailed conditional source to the data distribution. Larger clock realizations induce broader conditional source distributions, while smaller clock realizations induce more concentrated ones. After marginalizing over clock paths, the mixture of these conditional Gaussian sources yields a heavy-tailed marginal source distribution.

Intuitively, conditioning on a realized clock path locally stretches or compresses physical time. This conditioning moves the heavy-tailedness into the outer randomness of the clock, while the inner pathwise problem becomes conditionally Gaussian and therefore amenable to the usual L<sup>2</sup>-projection argument of flow matching. An illustration is provided in Figure 1.

Training objective. For brevity, after fixing $T _ { [ 0 , 1 ] }$ we write $\mathbb { E } _ { X _ { t } ^ { T } }$ for expectation under $p _ { t } ^ { T }$ and $\mathbb { E } _ { X _ { t } ^ { T } | X _ { 1 } ^ { T } }$ for expectation under La $\mathrm { w } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } , T _ { [ 0 , 1 ] } )$ . The pathwise marginal quadratic risk and the corresponding heavy-tailed flow-matching objective are

$$
\mathcal { L } _ { \operatorname { H T F M } } ( \theta ) : = \underset {} { \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } } { \mathbb { E } _ { T } } \underbrace { \left[ \mathbb { E } _ { X _ { t } ^ { T } } \big [ \| u _ { \theta } ( X _ { t } ^ { T } , t , T _ { [ 0 , 1 ] } ) - u _ { t } ^ { T } ( X _ { t } ^ { T } ) \| _ { 2 } ^ { 2 } \big ] \right] } _ { = : R _ { t } ^ { \operatorname { m a r g } } ( \theta ; T ) } .\tag{3.2}
$$

The risk $R _ { t } ^ { \mathrm { m a r g } } ( \theta ; T )$ is typically intractable because the pathwise marginal velocity $u _ { t } ^ { T }$ is unknown. As in [29, 31], we therefore introduce a tractable endpoint-conditioned formulation: for each fixed realized clock path $T _ { [ 0 , 1 ] }$ , denote a conditional path $p _ { t } ^ { T } ( \cdot \mid x _ { 1 } ) : = \operatorname { L a w } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } = x _ { 1 } )$ and a corresponding pathwise conditional velocity field $v _ { t } ^ { T } ( \cdot \mid x _ { 1 } ) : \mathbb { R } ^ { d } \rightarrow \mathbb { R } ^ { d }$ such that, for a.e. $t \in [ 0 , 1 ]$

$$
p _ { t } ^ { T } ( x ) = \int _ { \mathbb { R } ^ { d } } p _ { t } ^ { T } ( x \mid x _ { 1 } ) \thinspace p _ { \operatorname { d a t a } } ( \operatorname { d } x _ { 1 } ) , \quad p _ { t } ^ { T } ( x ) \thinspace u _ { t } ^ { T } ( x ) = \int _ { \mathbb { R } ^ { d } } p _ { t } ^ { T } ( x \mid x _ { 1 } ) \thinspace v _ { t } ^ { T } ( x \mid x _ { 1 } ) \thinspace p _ { \operatorname { d a t a } } ( \operatorname { d } x _ { 1 } ) .\tag{3.3}
$$

The corresponding endpoint-conditioned heavy-tailed flow-matching objective writes

$$
\mathcal { L } _ { \operatorname { C H T F M } } ( \theta ) : = \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \mathbb { E } _ { T , X _ { 1 } ^ { T } } \underbrace { \left[ \mathbb { E } _ { X _ { t } ^ { T } \mid X _ { 1 } ^ { T } } \big [ \| u _ { \theta } ( X _ { t } ^ { T } , t , T _ { [ 0 , 1 ] } ) - v _ { t } ^ { T } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } ) \| _ { 2 } ^ { 2 } \big ] \right] } _ { = : R _ { t } ^ { \operatorname { c o n d } } ( \theta ; X _ { 1 } ^ { T } , T ) } .\tag{3.4}
$$

The following proposition is the clock-conditioned analogue of the standard conditional– marginal equivalence [29, 31]. The standard identity requires a finite-second-moment marginal velocity and breaks down for heavy-tailed sources; recasting it pathwise in $T$ is what makes the equivalence available in our setting, as discussed after the proposition. Assumptions and proof are in Appendix C.3.

Proposition 3.1 (Pathwise conditional–marginal equivalence). Under the integrability and $d i f -$ ferentiability conditions in Appendix $C . \mathcal { I } , \; f _ { } { o r } \; a . e . \; t$ there exists a nonnegative $C _ { t } ( T )$ , independent of $\theta ,$ such that E $\left[ R _ { t } ^ { \mathrm { c o n d } } ( \theta ; X _ { 1 } ^ { T } , T )   \big |   T _ { [ 0 , 1 ] } \right]   =   R _ { t } ^ { \mathrm { m a r g } } ( \theta ; T )   +   C _ { t } ( T )$ . Consequently, whenever the risks and $C _ { t } ( T )$ are integrable over $( \dot { t } , T )$ with $t \sim \mathrm { U n i f } ( 0 , 1 )$

$$
\mathcal { L } _ { \operatorname { C H T F M } } ( \theta ) = \mathcal { L } _ { \operatorname { H T F M } } ( \theta ) + \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \mathbb { E } _ { T } [ C _ { t } ( T ) ] .\tag{3.5}
$$

Thus, whenever the additive constant is finite, the two objectives have the same minimizers; when differentiation may be exchanged with the expectations, their gradients in $\theta$ are also identical.

Why a clock-conditioned formulation? Without this conditioning, one would attempt to learn the unconditional marginal velocity $u _ { t } ^ { * }$ through an $L ^ { 2 } \mathrm { { - r i s k } }$ of the form $\mathbb { E } _ { X _ { t } } [ \| u _ { \theta } ( X _ { t } , t )$ $u _ { t } ^ { * } ( X _ { t } ) \| _ { 2 } ^ { 2 } ]$ , which may fail to be finite under heavy tails, since heavy-tailed laws need only admit moments of order $p < 2$ . In practice, this infinite-variance effect can appear as exploding or highly unstable quadratic training losses, as observed in Lévy-based models such as LIM and addressed explicitly by DLPM through robust aggregation [45, 42]. Replacing the $L ^ { 2 } \mathrm { - l o s s }$ by a generic $L ^ { p } -$ loss is not a satisfactory theoretical remedy either, because it destroys the $L ^ { 2 }$ projection structure underlying the conditional–marginal equivalence. HTFM instead fixes the realized clock path before applying flow matching. In this clock-conditioned space, the source is Gaussian and the standard conditional-flow-matching projection identity applies pathwise under Proposition 3.1. The heavy-tailedness is then pushed to the outer clock average, whose finiteness is handled by separate integrability assumptions.

## 3.2 Signature feature for path conditioning

The objective (3.4) fixes the inner conditional regression space through its dependence on the path-valued variable $T _ { [ 0 , 1 ] }$ . Because $T _ { [ 0 , 1 ] }$ is infinite-dimensional, it cannot be passed directly to a neural field; we therefore summarize the realized clock path by a finite-dimensional pathsignature feature, taking the truncated logsignature $\ell _ { m } ( T )$ defined below. Path signatures originate in rough path theory [33, 7] and have been widely used as universal finite-dimensional encodings of stream-valued data in machine learning, both as differentiable neural-network layers [20, 21] and as kernels and feature maps for sequential data [27, 23]; they are computationally cheap to evaluate yet expressive, separating paths up to tree-like equivalence on suitable compact families (Proposition D.1 in Appendix D.1).

Time-augmented signature. Let $\mathbf { T } _ { s }   : =   ( s , T _ { s } )   \in   \mathbb { R } ^ { 2 } , \; s   \in   [ 0 , 1 ]$ , be the time-augmented clock path. Its truncated signature of order m is the iterated-integral tensor

$$
\phi _ { m } ( T ) : = S ^ { ( \leq m ) } ( \mathbf { T } ) = \left( 1 , \: \left( \int _ { 0 < u _ { 1 } < \cdots < u _ { k } < 1 } \operatorname { d } \mathbf { T } _ { u _ { 1 } } \otimes \cdots \otimes \operatorname { d } \mathbf { T } _ { u _ { k } } \right) _ { k = 1 } ^ { m } \right) \in \mathbb { R } ^ { D _ { m } } .\tag{3.6}
$$

Time augmentation captures how clock mass is allocated in physical time. For càdlàg clocks observed on a discretization $0 = t _ { 0 } < t _ { 1 } < \cdots < t _ { N } = 1$ , we linearly interpolate the sampled time-augmented points $\left( ( t _ { i } , T _ { t _ { i } } ) \right) _ { i = 0 } ^ { N }$ and take the truncated signature of the resulting piecewise linear path; this is the operational meaning of $\phi _ { m } ( T )$ used throughout the paper. For a more compact representation we additionally use the truncated logsignature $\ell _ { m } ( T ) : = \operatorname { l o g } _ { \otimes } \bigl ( \phi _ { m } ( T ) \bigr )$ computed in the truncated tensor algebra. The dimension reduction is substantial: for $q = 2$ and $m   =   3$ , the raw signature has 15 coordinates whereas the nonconstant logsignature has only 5. Precise jump conventions, dimension formulas, and the lead–lag and piecewise-constant variants are deferred to Appendix D.

Network conditioning. The neural velocity field uses $\ell _ { m } ( T )$ as an auxiliary conditioning input alongside the scalar time t and the state $X _ { t } ^ { T }$ . In the experiments we use the concat-std variant: $\ell _ { m } ( T )$ is standardized using running statistics collected during training, projected to a fixed embedding size by a small learnable linear map, and concatenated with the time embedding before being injected into every residual block of the velocity-field backbone. Replacing the full path argument in (3.4) by $\ell _ { m } ( T )$ gives the practical signature-conditioned endpoint objective

$$
\mathcal { L } _ { \operatorname { C H T F M } } ^ { \operatorname { s i g } } ( \theta ) : = \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \mathbb { E } _ { T , X _ { 1 } ^ { T } } \left[ \mathbb { E } _ { X _ { t } ^ { T } \mid X _ { 1 } ^ { T } } \left[ \left\| u _ { \theta } ( X _ { t } ^ { T } , t , \ell _ { m } ( T ) ) - v _ { t } ^ { T } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } ) \right\| _ { 2 } ^ { 2 } \right] \right] .\tag{3.7}
$$

Computational overhead. The signature pipeline adds a one-shot logsignature computation of complexity $\mathcal { O } ( N q ^ { m } )$ (with N clock observation points and $q = 2 ,   m \leq 3$ in our experiments), plus a small linear projection of $\ell _ { m } ( T )$ concatenated with the time embedding. This cost is independent of the data dimension and negligible compared to a single forward pass of the velocity-field backbone on $X _ { t } ^ { T }$ ; no extra denoising or solver step is introduced.

## 3.3 Flow design and transport interpretation

We now specify the affine flow family used in this paper. Let $\Sigma   :   \mathbb { D } ( [ 0 , 1 ] ; \mathbb { R } _ { + } )   \to   \mathbb { S } _ { + } ^ { d }$ be a measurable map into the cone of symmetric positive semidefinite $d \times d$ matrices. Suppose that, conditioned on the realized clock path, $X _ { 0 } ^ { T } \sim \mathcal { N } \big ( 0 , \Sigma ( T _ { [ 0 , 1 ] } ) \big )$ , and that $X _ { 0 } ^ { T }$ and $X _ { 1 } ^ { T }$ are conditionally independent given $T _ { [ 0 , 1 ] }$ . Let $\alpha _ { t } ^ { T }$ and $\beta _ { t } ^ { T }$ be clock-dependent schedules such that, for almost every realized clock path, $\left[ t \mapsto \alpha _ { t } ^ { T } \right.$ and $t \mapsto \beta _ { t } ^ { T }$ are absolutely continuous and satisfy $\alpha_{0}^{T}=0,\ \beta_{0}^{T}=\overset{\circ}{1},\ \alpha_{1}^{T}=1,\ \beta_{1}^{T}=0,\ \beta_{t}^{T}>\overset{\circ}{0}$ for $t \in [ 0 , 1 )$ . The clock-conditioned affine path is then

$$
X _ { t } ^ { T } = \alpha _ { t } ^ { T } X _ { 1 } ^ { T } + \beta _ { t } ^ { T } X _ { 0 } ^ { T } , \qquad t \in [ 0 , 1 ] .\tag{3.8}
$$

Under (3.8), for each $x _ { 1 } \in \mathbb { R } ^ { d }$ and each realized clock path $T _ { [ 0 , 1 ] }$ , the conditional law of $X _ { t } ^ { T }$ is Gaussian (derivation in Appendix C.2):

$$
\begin{array} { l } { p _ { t } ^ { T } ( \cdot \mid x _ { 1 } ) = \operatorname { L a w } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } = x _ { 1 } ) = \mathcal { N } \big ( \alpha _ { t } ^ { T } x _ { 1 } , \; ( \beta _ { t } ^ { T } ) ^ { 2 } \Sigma ( T _ { [ 0 , 1 ] } ) \big ) . } \\ \end{array}\tag{3.9}
$$

The random clock thus influences the interpolation through the conditional source covariance $\Sigma ( T _ { [ 0 , 1 ] } )$ and through the schedule pair $( \alpha _ { t } ^ { T } , \beta _ { t } ^ { T } )$ ; in both cases the path remains conditionally Gaussian once the clock is fixed. For $a.e. $t \in [ 0 , 1 )$$ , differentiating (3.8) at fixed clock realization and substituting $X _ { 0 } ^ { T } = ( X _ { t } ^ { T } - \alpha _ { t } ^ { T } X _ { 1 } ^ { T } ) / \beta _ { t } ^ { T }$ yields the explicit endpoint-conditioned target

$$
v _ { t } ^ { T } ( x \mid x _ { 1 } ) : = \mathbb { E } \left[ \left. \frac { \mathrm { d } X _ { t } ^ { T } } { \mathrm { d } t } \right| X _ { t } ^ { T } = x , X _ { 1 } ^ { T } = x _ { 1 } \right] = \frac { \frac { \mathrm { d } \beta _ { t } ^ { T } } { \mathrm { d } t } } { \beta _ { t } ^ { T } }   x + \left( \frac { \mathrm { d } \alpha _ { t } ^ { T } } { \mathrm { d } t } - \frac { \frac { \mathrm { d } \beta _ { t } ^ { T } } { \mathrm { d } t } } { \beta _ { t } ^ { T } } \alpha _ { t } ^ { T } \right) x _ { 1 } .\tag{3.10}
$$

This is the same algebraic target as in Gaussian flow matching, with the deterministic schedules replaced by their clock-dependent versions. Training samples are generated by drawing $T$ and then $X _ { t } ^ { T }$ from $(3.8)$ ; the model regresses $u _ { \theta } ( X _ { t } ^ { T } , t , \ell _ { m } ( T ) )$ toward (3.10) in (3.7). For generation, we sample $T$ , compute $\ell _ { m } ( T )$ , draw $X _ { 0 } ^ { T } \sim \mathcal { N } ( 0 , \Sigma ( T _ { [ 0 , 1 ] } ) )$ , and use a numerical ODE solver on d $X _ { t } ^ { T } = u _ { \theta ^ { * } } ( X _ { t } ^ { T } , t , \ell _ { m } ( T ) )$ dt.

We now specialize to the straight-line flow used throughout our experiments; a more general signature-linear schedule family is deferred to Appendix D.1.

Straight-line flow. Set $\alpha _ { t } ^ { T } = t ,   \beta _ { t } ^ { T } = 1 - t$ Then (3.10) reduces to $\begin{array} { r } { v _ { t } ^ { T } ( x \mid x _ { 1 } ) = \frac { x _ { 1 } - x } { 1 - t } , t \in } \end{array}$ [0, 1), and the endpoint-conditioned target has no explicit clock dependence. The clock still enters through the conditional law (3.9) via the source covariance, and hence through the projection defining the pathwise marginal optimum $u _ { t } ^ { T } ( x )   =   \mathbb { E } [ v _ { t } ^ { T } ( X _ { t } ^ { T }   \mid   X _ { 1 } ^ { T } )   \mid   X _ { t } ^ { T }   \stackrel { \circ } { = }   x ]$ . A network that does not observe the clock can therefore only learn a clock-averaged field, whereas the clock-conditioned formulation learns the family of optima indexed by the realized clock path. This straight-line schedule cleanly recovers the heavy-tailed marginal source families used in our experiments, and additionally admits a pathwise $W _ { p } \mathrm { - g e o d e s i c }$ interpretation under a $p -$ optimal endpoint coupling that remains valid in the infinite-second-moment regime $p < 2$ . See Appendix C.4 for the additional theorem.

Heavy-tailed marginals from clock laws. With the straight-line schedule, choosing the clock law and source covariance recovers the named heavy-tailed marginal families used in our experiments. Throughout this paragraph, $X _ { t }$ denotes the clock-marginal variable obtained by first sampling T and then sampling $\bar { \boldsymbol X } _ { t } ^ { \bar { T } }$ in the corresponding clock-conditioned space. Equivalently, Law $( \dot { X } _ { t } \mid X _ { 1 } = x _ { 1 } ) = \mathbb { E } _ { T } \left[ \dot { \operatorname { L a w } } ( \dot { X } _ { t } ^ { T } \mid X _ { 1 } ^ { T } = x _ { 1 } , T _ { [ 0 , 1 ] } ) \right] . ^ { 2 }$ For the representative examples, we use the area-clock covariance $\Sigma _ { A } ( T _ { [ 0 , 1 ] } )   : =   2 A ( T ) I _ { d } ,$ , where $\begin{array} { r } { A ( T ) : = \int _ { 0 } ^ { 1 } T _ { s } } \end{array}$ ds. The following theorem states that the same clock-conditioned Gaussian construction can recover three commonly used source families: Gaussian, α-stable, and Student-t. The proof is deferred to Appendix C.5.

Theorem 3.2 (Recovered clock marginals). Assume the affine path (3.8), the clock-independent straight-line schedule, and the covariance map $\Sigma _ { A } ( T _ { [ 0 , 1 ] } )$ For notational brevity, write $p _ { t } ( \cdot \mid$ $x _ { 1 } ) : = \operatorname { L a w } ( X _ { t } \mid X _ { 1 } = x _ { 1 } )$ . For every $t \in [ 0 , 1 )$ and $x _ { 1 } \in \mathbb { R } ^ { d }$ , the following identities hold. $( i ) \; \mathit { I f } \; T _ { t } = t ,$ then $p _ { t } ( \cdot \mid x _ { 1 } ) = \mathcal { N } ( \alpha _ { t } x _ { 1 } , \beta _ { t } ^ { 2 } I _ { d } )$ , with sub-Gaussian tail decay. (ii) Let $\alpha   \in   ( 0 , 2 ) , \; \rho   =   \alpha / 2$ , and let T be a ρ-stable subordinator normalized by $\mathbb { E } [ e ^ { - s T _ { t } } ] =$ $\exp ( - ( \rho   +   1 ) t s ^ { \rho } / 2 )$ . Then $p _ { t } ( \cdot \mid x _ { 1 } )$ is a location-shifted isotropic α-stable law with location $\alpha _ { t } x _ { 1 }$ scale $\beta _ { t }$ . In particular, its radial tail satisfies P $( \| X _ { t } - \alpha _ { t } x _ { 1 } \| _ { 2 } > r \mid X _ { 1 } = x _ { 1 } ) = \Theta ( r ^ { - \alpha } )$ $r \rightarrow$ ∞. (iii) Let $\nu > 0$ . If $V _ { \nu } \sim$ InvGamma $( \nu / 2 , \nu / 2 )$ and $T _ { t } = t V _ { \nu }$ , then $p _ { t } ( \cdot \mid x _ { 1 } )$ is a multivariate Student-t law with location $\alpha _ { t } x _ { 1 } ,$ scale $\beta _ { t } ^ { 2 } I _ { d } ,   \nu$ degrees of freedom. In particular, its radial tail satisfies $\begin{aligned} { \mathbb { P } \left( \| X _ { t } - \alpha _ { t } x _ { 1 } \| _ { 2 } > r \mid X _ { 1 } = x _ { 1 } \right) = \Theta ( r ^ { - \nu } ) , ~ r \to \infty } \\ \end{aligned}$

Beyond clock-independent straight-line schedules. The schedules $\alpha _ { t } ^ { T } , \beta _ { t } ^ { T }$ may themselves depend on the realized clock path through its truncated signature; concrete signaturelinear and VE-type parameterizations and a near-linear boundary-corrected variant are collected in Appendices D.1, D.2, and A.5. Such clock-dependent schedules generally produce broader Gaussian-mixture sources rather than exact α-stable or Student-t laws, so the named recoveries of Theorem 3.2 are specific to the clock-independent case. A detailed comparison of the random-clock formulation with DLPM, LIM, and Student-t-based heavy-tailed diffusion families, together with a discussion of data-adaptive clock laws, is given in Appendix A.2.

## 4 Experiments

To assess the effectiveness and generality of the proposed heavy-tailed flow matching model via random clock, we conduct extensive experiments across three benchmarks of increasing dimension and distinct noise structure. Full experimental details are provided in Appendix E. Ablation studies on flow type, number of function evaluations (NFE), and ODE solver are deferred to Appendix F.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">2When ET is applied to laws, it denotes the clock mixture: $( \mathbb { E } _ { T } \mu ^ { T } ) ( B ) : = \textstyle \int \mu ^ { T } ( B ) \: \mathbb { P } _ { T } ( \operatorname { d } T )$ for every Borel set $B \subseteq \mathbb { R } ^ { d }$ . This does not require finite moments of the clock-marginal law.</span></small>

## 4.1 Experimental Setup

Datasets We use three benchmarks of increasing dimension and distinct heavy-tail structure. (i) 2D imbalanced α-stable mixture $[ 4 2 ] :$ : a 9-component isotropic α-stable mixture on a $3   \times   3$ grid with imbalanced weights, swept over per-component stability index $\alpha _ { D } \in \{ 1 . 5 , 1 . 8 \}$ (smaller $\alpha _ { D }$ gives heavier tails). (ii) CIFAR10-LT [6, 26]: a long-tailed subsample of CIFAR-10 at $3 2   \times   3 2$ with imbalance ratio $\rho { = } 0 . 0 1$ CIFAR10-LT also serves as the testbed for baseline comparison and ablations. (iii) HRRR VIL [5, 12, 36]: hourly Vertically Integrated Liquid (VIL) analyses from the High-Resolution Rapid Refresh archive, cropped to $1 2 8 { \times } 1 2 8$ over the Central US; VIL is a strongly right-tailed quantity tied to convective weather extremes, following [36]. Sample sizes, splits, augmentations, backbones, optimizers, and samplers are detailed in Appendix E.

Tasks and Metrics On 2D α-stable mixtures, we evaluate mode coverage ability across models using the precision–recall $f _ { 1 } ^ { \mathrm { p r } }$ score [42], computed between real and generated samples. On CIFAR10-LT, we report Fréchet Inception Distance [16] (FID), computed against the full longtailed training split. On HRRR VIL, we follow [37, 36] and evaluate unconditional generation of VIL fields. For quantitative tail analysis, we compare flattened generated and test-set intensity samples using three one-dimensional tail-aware statistics: the kurtosis ratio (KR), skewness ratio (SR), and a tail-restricted two-sample Kolmogorov–Smirnov statistic (KS). All results are averaged over 3 random seeds. Formal definitions and implementation details are provided in Appendix E.3.

Methods Following Theorem 3.2, different specifications of clock lead to different underlying source distribution for HTFM. In the following, we refer to the deterministic-clock variant $T _ { t } { = } t$ as HTFM-G, essentially recovering the standard Gaussian flow matching; the $\alpha / 2 \cdot$ -stable subordinator clock as HTFM-α; and the inverse-Gamma clock $T _ { t } { = } t V _ { \nu }$ for student-t, where $V _ { \nu } \sim \operatorname { I n v G a m m a } ( \nu / 2 , \nu / 2 )$ , as HTFM-t. Each variant is indexed by the polynomial tail-decay rate of its source: $p _ { \alpha }$ for α-stable, $p _ { \nu }$ for Student-t, and $p { = } \infty$ for Gaussian (since Gaussians essentially have exponential tail decay). Thus, the polynomial tail-decay rate serves as the tail-calibration parameter across clock families.

## 4.2 Cross-Domain Tail Calibration with Random Clocks

We first study whether HTFM can act as a single heavy-tailed flowmatching framework across different datasets. For each benchmark, we keep the training protocol fixed and vary only the random-clock law and its tail parameter, thereby comparing the Gaussian clock HTFM-G against the two heavy-tailed clock families HTFM-α and HTFM-t. We report one sampling budget per benchmark: $f _ { 1 } ^ { \mathrm { p r } }$ at $\mathrm { N F E { = } 1 0 }$ on the 2D mixture, FID at NFE=100 on CIFAR10-LT, and HRRR VIL tail t ti ti t s a s cs a $\mathrm { N F E { = } 5 0 }$ . See Appendix. See Appendix E for detailed information.

<table><tr><td colspan="2">Method</td><td colspan="2"> $( f _ { 1 } ^ { \mathrm { p r } } \uparrow )$  2D synthetic</td><td>CIFAR10-LT</td><td colspan="2">HRRR VIL</td></tr><tr><td>Variant</td><td>p</td><td> $\alpha _ { D } { = } 1 . 5$ </td><td> $\alpha _ { D } { = } 1 . 8$ </td><td>FID ↓</td><td>KR↓</td><td>KS↓ SR↓</td></tr><tr><td>HTFM-G</td><td></td><td>0.888</td><td>0.893</td><td>19.29</td><td>0.72</td><td>0.42 0.68</td></tr><tr><td rowspan="3">HTFM-α</td><td>1.6</td><td>0.943</td><td>0.934</td><td>16.19</td><td>0.04</td><td>0.11 0.11</td></tr><tr><td>1.7</td><td>0.941</td><td>0.923</td><td>16.10</td><td>0.47</td><td>0.06 0.04</td></tr><tr><td>1.8</td><td>0.931</td><td>0.921</td><td>15.89</td><td>0.06</td><td>0.31 0.03</td></tr><tr><td rowspan="3">HTFM-t</td><td>1.7</td><td>0.962</td><td>0.959</td><td>16.31</td><td>0.56</td><td>0.14 0.14</td></tr><tr><td>2.0</td><td>0.954</td><td>0.950</td><td>16.76</td><td>0.43</td><td>0.52 0.21</td></tr><tr><td>3.0</td><td>0.943</td><td>0.939</td><td>16.14</td><td>0.16</td><td>0.41 0.16</td></tr></table>

Table 1: HTFM main results across benchmarks. $p$ is the polynomial tail-decay exponent $( p _ { \alpha }$ for HTFM-α and $p _ { \nu }$ for HTFM-t). Bold indicates the best result in each column.

Table 1 reveals two patterns. (i) HTFM with a heavy-tailed clock consistently outperforms HTFM-G across three datasets, which indicates that the random clock provides a useful inductive bias for heavy-tailed generation. (ii) The tail-decay exponent alone does not determine the best source family. At the matched decay rate p=1.7, HTFM-t performs

<table><tbody><tr><td rowspan="2" colspan="4">Noise Support Polynomial Tail Decay Exponent Method NFEα-stable Student-t Gaussian p<sub>α</sub> = 1.6 p<sub>α</sub> = 1.7 p<sub>α</sub> = 1.8 p<sub>α</sub> = 1.9 p<sub>ν</sub> = 1.7 p<sub>ν</sub> = 2.0 p<sub>ν</sub> = 3.0 p = ∞</td></tr><tr></tr><tr><td rowspan="2" colspan="4">Baselines Heavy Tailed Gaussian20 135.9 130.2 126.8 132.5 - - - -LIM ✓ ✗ ✗ 100 34.70 34.11 32.40 34.10 - - - -500 20.22 19.18 18.23 20.60 - - - -</td></tr><tr></tr><tr><td>DLPM ✓ ✗ ✓</td><td>20100500</td><td>29.16 28.55 32.49 30.96 - - -18.18 18.23 18.29 18.74 - - -15.26 14.91 15.35 15.43 - - -</td><td>35.4922.2819.47</td></tr><tr><td>DLIM ✓ ✗ ✓</td><td>20100500</td><td>21.30 23.90 22.75 24.50 - - -19.69 20.38 18.46 19.60 - - -17.22 17.73 17.90 18.14 - - -</td><td>25.4521.6319.92</td></tr><tr><td>t-Flow ✗ ✓ ✗</td><td>20100500</td><td>- - - - - - 22.49- - - - - - 19.05- - - - - - 17.66</td><td>---</td></tr><tr><td>Our Framework HTFM ✓ ✓ ✓</td><td>20100500</td><td>Heavy Tailed17.52 17.13 16.91 16.76 19.91 20.48 19.3516.19 16.10 15.89 16.21 16.31 16.76 16.1415.27 15.04 14.99 15.67 15.97 16.51 15.38</td><td>Gaussian22.6719.2919.04</td></tr></tbody></table>

Table 2: Main CIFAR10-LT results. We report FID at each NFE while sweeping the polynomial tail-decay parameter p. A dash $a \_ 3$ marks method–tail pairs that are not applicable.

best on the 2D mixture, whereas HTFM-α performs better on CIFAR10-LT and HRRR VIL. Thus, the polynomial tail-decay rate captures only part of the modeling choice: the shape of the source beyond its asymptotic tail rate, such as the jump structure of α-stable clocks versus the scale-mixture geometry of Student-t clocks, also interacts with the data distribution. This suggests that the clock family is a meaningful design knob even after the nominal tail heaviness is fixed.

## 4.3 Comparison with Baselines

In Table 2, we compare HTFM against four heavy-tailed generative baselines on CIFAR10-LT under matched backbone and training budget: LIM [45, 39], DLPM/DLIM [42], and t-Flow [36]. Columns sweep the polynomial tail-decay rate across the union of the α-stable range $p _ { \alpha } \in \{ 1 . 6 , 1 . 7 , 1 . 8 , 1 . 9 \}$ , the Student-t range $p _ { \nu } \in \{ 1 . 7 , 2 . 0 , 3 . 0 \}$ , and the Gaussian limit $p = \infty$ Three observations can be made. (i) HTFM provides a versatile interface for tail calibration. LIM and DLPM/DLIM are tied to α-stable laws, while t-Flow is tied to the finitevariance Student-t regime. In contrast, HTFM recovers the Gaussian, α-stable, and Student-t regimes by changing only the random-clock law, while keeping the same backbone and training objective. (ii) HTFM inherits the low-NFE efficiency of flow matching. At low NFE, HTFM substantially improves over the α-stable diffusion baselines LIM and DLPM; at larger NFE, HTFM and DLPM become more comparable. (iii) HTFM outperforms the ODE-based heavy-tailed samplers. Compared with DLIM and t-Flow, HTFM achieves consistently lower FID across the reported NFE budgets.

## 4.4 Ablation: Signature Order for Clock Conditioning

This ablation tests whether HTFM’s gains come solely from using a heavy-tailed source, or whether the velocity field also benefits from observing the realized clock. On CIFAR10-LT, we report FID at NFE= 100 while varying the order m of the logsignature feature $\ell _ { m } ( T )$ supplied to the network (cf. (3.7)). The case $m = 0$ denotes no clock feature: the model is still trained with samples from the random-clock source, but only observes $( X _ { t } , t )$ . For $m \geq 1$ , the model additionally receives logsignature features of the realized clock path, allowing the vector field to adapt to the corresponding conditional Gaussian space. For HTFM-t, the affine clock $T _ { t } = t V _ { \nu }$ is already determined by first-order path information, so higher-order features are omitted.

Table 3 demonstrates the effectiveness of using signature features for clock-conditioning in HTFM. Across all reported $HTFM- \alpha$ and HTFM-t settings, using $m { = } 1$ improves over the clock-independent $m { = } 0$ variant. Meanwhile, increasing the order from m=1 to $m { = } 2$ does not provide a consistent additional gain, suggesting that first-order clock information already captures the dominant conditional-scale variation for this benchmark.

## 5 Conclusion

<table><tbody><tr><td colspan="2">Variant Tail exp. m = 0 m = 1 m = 2</td></tr><tr><td>p<sub>α</sub> = 1.6 16.78 16.19HTFM-α p<sub>α</sub> = 1.7 16.65 16.10p<sub>α</sub> = 1.8 16.49 15.89</td><td>16.2116.4615.94</td></tr><tr><td>p<sub>ν</sub> = 1.7 18.72 16.31</td><td>-</td></tr><tr><td>HTFM-t p<sub>ν</sub> = 2.0 17.30 16.75</td><td>-</td></tr><tr><td>p<sub>ν</sub> = 3.0 16.58 16.14</td><td>-</td></tr></tbody></table>

Table 3: Signature-order ablation on CIFAR10-LT. Bold indicates the best result in each row.

We introduced Heavy-Tailed Flow Matching via Random Clocks (HTFM), which represents different families of heavy-tailed sources as mixtures of clock-conditioned Gaussian sources within a single flow-matching objective. Using truncated logsignature features, HTFM conditions the velocity field on the realized clock with negligible overhead. Across 2D synthetic data, CIFAR10-LT, and HRRR weather fields, HTFM improves over the Gaussian-clock variant, enables controllable tail calibration, and achieves favorable low-NFE performance against heavy-tailed baselines.

## References

[1] Michael S Albergo and Eric Vanden-Eijnden. Building normalizing flows with stochastic interpolants. arXiv preprint arXiv:2209.15571, 2022.

[2] D. F. Andrews and C. L. Mallows. Scale mixtures of normal distributions. Journal of the Royal Statistical Society: Series B (Methodological), 36(1):99–102, 1974.

[3] O. Barndorff-Nielsen, J. Kent, and M. Sørensen. Normal variance-mean mixtures and z-distributions. International Statistical Review, 50(2):145–159, 1982.

[4] Adrian Baule. Generative modelling with jump-diffusions. arXiv preprint arXiv:2503.06558, 2025.

[5] Stanley G Benjamin, Stephen S Weygandt, John M Brown, and ... A north american hourly assimilation and model forecast cycle: The rapid refresh. Monthly Weather Review, 144(4):1669–1694, 2016.

[6] Kaidi Cao, Colin Wei, Adrien Gaidon, Nikos Arechiga, and Tengyu Ma. Learning imbalanced datasets with label-distribution-aware margin loss. In Advances in Neural Information Processing Systems, 2019.

[7] Ilya Chevyrev and Andrey Kormilitzin. A primer on the signature method in machine learning. In Signature Methods in Finance: An Introduction with Computational Applications, pages 3–64. Springer, 2025.

[8] Stuart Coles, Joanna Bawa, Lesley Trenner, and Pat Dorazio. An introduction to statistical modeling of extreme values, volume 208. Springer, 2001.

[9] Rama Cont. Empirical properties of asset returns: stylized facts and statistical issues. Quantitative Finance, 1(2):223–236, 2001.

[10] Rama Cont, Mihai Cucuringu, Renyuan Xu, and Chao Zhang. Tail-gan: Learning to simulate tail risk scenarios. Management Science, 72(4):2917–2936, 2026.

[11] Christa Cuchiero, Francesca Primavera, and Sara Svaluto-Ferro. Universal approximation theorems for continuous functions of càdlàg paths and lévy-type signature models. Finance and Stochastics, 29(2):289–342, 2025.

[12] David C Dowell, Curtis R Alexander, Eric P James, Stephen S Weygandt, Stanley G Benjamin, Geoffrey S Manikin, Benjamin T Blake, John M Brown, Joseph B Olson, Ming Hu, et al. The high-resolution rapid refresh (hrrr): An hourly updating convection-allowing forecast model. part i: Motivation and system description. Weather and Forecasting, 37(8):1371–1395, 2022.

[13] Paul Embrechts, Claudia Klüppelberg, and Thomas Mikosch. Modelling extremal events: for insurance and finance, volume 33. Springer Science & Business Media, 2013.

[14] Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and Yoshua Bengio. Generative adversarial nets. In Advances in Neural Information Processing Systems, volume 27, 2014.

[15] Gaby J Gründemann, Nick van de Giesen, Lukas Brunner, and Ruud van der Ent. Rarest rainfall events will see the greatest relative increase in magnitude under future climate change. Communications Earth & Environment, 3(1):235, 2022.

[16] Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler, and Sepp Hochreiter. Gans trained by a two time-scale update rule converge to a local nash equilibrium. In Advances in Neural Information Processing Systems, 2017.

[17] Tennessee Hickling and Dennis Prangle. Flexible tails for normalizing flows. In Proceedings of the 42nd International Conference on Machine Learning, volume 267 of Proceedings of Machine Learning Research, pages 23155–23178. PMLR, 2025.

[18] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances in neural information processing systems, 33:6840–6851, 2020.

[19] Priyank Jaini, Ivan Kobyzev, Yaoliang Yu, and Marcus Brubaker. Tails of Lipschitz triangular flows. In Proceedings of the 37th International Conference on Machine Learning, volume 119 of Proceedings of Machine Learning Research, pages 4673–4681. PMLR, 2020.

[20] Patrick Kidger, Patric Bonnier, Imanol Perez Arribas, Cristopher Salvi, and Terry Lyons. Deep signature transforms. Advances in neural information processing systems, 32, 2019.

[21] Patrick Kidger and Terry J. Lyons. Signatory: differentiable computations of the signature and logsignature transforms, on both CPU and GPU. In International Conference on Learning Representations, 2021.

[22] Diederik P. Kingma and Max Welling. Auto-encoding variational bayes. In International Conference on Learning Representations, 2014.

[23] Franz J. Kiraly and Harald Oberhauser. Kernels for sequentially ordered data. Journal of Machine Learning Research, 20(31):1–45, 2019.

[24] Nikita Kornilov, Petr Mokrov, Alexander Gasnikov, and Alexander Korotin. Optimal flow matching: Learning straight trajectories in just one step. Advances in Neural Information Processing Systems, 37:104180–104204, 2024.

[25] Nikola Kovachki, Zongyi Li, Burigede Liu, Kamyar Azizzadenesheli, Kaushik Bhattacharya, Andrew Stuart, and Anima Anandkumar. Neural operator: Learning maps between function spaces with applications to pdes. Journal of Machine Learning Research, 24(89):1–97, 2023.

[26] Alex Krizhevsky and Geoffrey Hinton. Learning multiple layers of features from tiny images. Technical report, University of Toronto, 2009.

[27] Daniel Levin, Terry Lyons, and Hao Ni. Learning from the past, predicting the statistics for the future, learning an evolving system. arXiv preprint arXiv:1309.0260, 2013.

[28] Qi Lian, Yu Qi, and Yueming Wang. Cauchy diffusion: A heavy-tailed denoising diffusion probabilistic model for speech synthesis. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 24549–24557, 2025.

[29] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022.

[30] Qiang Liu. Rectified flow: A marginal preserving approach to optimal transport. arXiv preprint arXiv:2209.14577, 2022.

[31] Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv preprint arXiv:2209.03003, 2022.

[32] Ziwei Liu, Zhongqi Miao, Xiaohang Zhan, Jiayun Wang, Boqing Gong, and Stella X Yu. Large-scale long-tailed recognition in an open world. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 2537–2546, 2019.

[33] Terry Lyons. Rough paths, signatures and the modelling of functions on streams. arXiv preprint arXiv:1405.4537, 2014.

[34] Frank J Massey Jr. The Kolmogorov–Smirnov test for goodness of fit. Journal of the American Statistical Association, 46(253):68–78, 1951.

[35] James Morrill, Cristopher Salvi, Patrick Kidger, and James Foster. Neural rough differential equations for long time series. In Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pages 7829–7838. PMLR, 2021.

[36] Kushagra Pandey, Jaideep Pathak, Yilun Xu, Stephan Mandt, Michael Pritchard, Arash Vahdat, and Morteza Mardani. Heavy-tailed diffusion models. arXiv preprint arXiv:2410.14171, 2024.

[37] Jaideep Pathak, Shashank Subramanian, Peter Harrington, Sanjeev Raja, Ashesh Chattopadhyay, Morteza Mardani, Thorsten Kurth, David Hall, Zongyi Li, Kamyar Azizzadenesheli, Pedram Hassanzadeh, Karthik Kashinath, and Animashree Anandkumar. Four-CastNet: A global data-driven high-resolution weather model using adaptive Fourier neural operators. arXiv preprint arXiv:2202.11214, 2022.

[38] Aram-Alexandre Pooladian, Heli Ben-Hamu, Carles Domingo-Enrich, Brandon Amos, Yaron Lipman, and Ricky TQ Chen. Multisample flow matching: Straightening flows with minibatch couplings. arXiv preprint arXiv:2304.14772, 2023.

[39] Vadim Popov, Assel Yermekova, Tasnima Sadekova, Artem Khrapov, and Mikhail Sergeevich Kudinov. Improved sampling algorithms for lévy-itô diffusion models. In The Thirteenth International Conference on Learning Representations.

[40] Sidney I Resnick. Heavy-tail phenomena: probabilistic and statistical modeling. Springer, 2007.

[41] Sonia I Seneviratne, Xuebin Zhang, Muhammad Adnan, Wafae Badi, Claudine Dereczynski, A Di Luca, Subimal Ghosh, Iskhaq Iskandar, James Kossin, Sophie Lewis, et al. Weather and climate extreme events in a changing climate. Climate change 2021: The physical science basis: Working group I contribution to the sixth assessment report of the intergovernmental panel on climate change, pages 1513–1766, 2021.

[42] Dario Shariatian, Umut Simsekli, and Alain Oliviero Durmus. Heavy-tailed diffusion with denoising levy probabilistic models. In The Thirteenth International Conference on Learning Representations.

[43] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. arXiv preprint arXiv:2011.13456, 2020.

[44] Alexander Tong, Kilian Fatras, Nikolay Malkin, Guillaume Huguet, Yanlei Zhang, Jarrid Rector-Brooks, Guy Wolf, and Yoshua Bengio. Improving and generalizing flow-based generative models with minibatch optimal transport. arXiv preprint arXiv:2302.00482, 2023.

[45] Eun Bi Yoon, Keehun Park, Sungwoong Kim, and Sungbin Lim. Score-based generative models with lévy processes. Advances in Neural Information Processing Systems, 36:40694–40707, 2023.

[46] Tianjiao Zhang, Huangjie Zheng, Jiangchao Yao, Xiangfeng Wang, Mingyuan Zhou, Ya Zhang, and Yanfeng Wang. Long-tailed diffusion models with oriented calibration. In The twelfth international conference on learning representations, 2024.

## Appendix Contents

- A Additional Discussions . . 16
- A.1 Related work . . . 16
- A.2 Detailed comparison with existing heavy-tailed models. . 17
- A.3 Representative Gaussian scale mixtures. . . 18
- A.4 Gaussian mean-variance mixtures and asymmetric extensions . 19
- A.5 Other admissible clock-conditioned paths . . 20
- B All-clock extension to diffusion models . 21
- C Additional results and proofs of main theorem 25
- C.1 A note on conditioning on the clock history. . 25
- C.2 Conditional Gaussian law of the affine path. . 25
- C.3 Detailed pathwise equivalence result and proof. . 26
- C.4 Clock-conditioned straight-line geodesic . 26
- C.5 Proof of Theorem 3.2. . . 27
- D Additional Information on Log-Signature 28
- D.1 Signature-linear schedules . . 29
- D.2 VE-type signature-linear schedule 31
- E Experimental Setup . 32
- E.1 Dataset . 32
- E.2 Baselines 33
- E.3 Evaluation . . 33
- E.4 Denoiser Architect 34
- E.5 Training. . 35
- E.6 Sampling . . 35
- F Ablation Studies . . 36
- F.1 Effect of Flow Type . 36
- F.2 Effect of Number of Function Evaluations (NFE) . 36
- F.3 Effect of ODE Solver . 37
- G Visualizations. . 3 7

## A Additional Discussions

## A.1 Related work

Heavy-tailed diffusion and flow models. Most diffusion and flow-matching generative models use Gaussian reference distributions or Gaussian perturbation kernels. Several recent works replace this Gaussian mechanism by heavy-tailed alternatives. Lévy score models use α-stable Lévy processes and replace the ordinary score by a fractional score, leading to nonlocal reverse-time dynamics and deterministic fractional probability-flow samplers [45, 39]. DLPM and DLIM instead build a discrete-time α-stable analogue of DDPM/DDIM; their key practical step is a Gaussian scale-mixture augmentation that makes the conditional reverse kernels Gaussian while the marginal noising law remains heavy-tailed [42]. Student-t-based diffusion and flow models replace Gaussian perturbation kernels with Student-t kernels and derive family-specific denoising posteriors and training divergences, including t-Flow as a heavy-tailed flow construction [36]. Cauchy Diffusion studies the Cauchy case in speech synthesis, using Cauchy noise and a ratio-of-Gaussians view to support stochastic and deterministic sampling in a DDPM-style vocoder [28]. Related jump-diffusion generative models consider finite-activity jumps and marginal-matching reverse dynamics [4]. Our random-clock formulation follows the same broad motivation of using heavy-tailed perturbation families, but differs in where the tractability is imposed: after conditioning on a realized clock path, the flow-matching problem is Gaussian and uses the ordinary conditional velocity target, while marginalizing the clock produces the heavy-tailed source or path family.

Latent Gaussian mixtures and random time changes. Gaussian scale mixtures provide a classical route from conditionally Gaussian models to heavy-tailed marginals [2]. More general normal variance-mean mixtures can also be interpreted as Brownian motions with drift stopped at independent random times, and include many skewed and heavy-tailed families [3]. This latent-Gaussian perspective is exactly the mechanism exploited by DLPM for α-stable noising [42]. Our construction extends this idea from a scalar mixing variable to a path-valued clock. The clock can determine the conditional source covariance, the interpolation schedule, or both. Thus, the model keeps a Gaussian conditional regression problem but allows the outer clock law to encode family choice, tail heaviness, and path-dependent allocation of noise.

Signature and logsignature transforms. Path signatures originate in rough path theory and give an order-sensitive sequence of iterated-integral features for streams [33, 7]. In statistics and machine learning, signature features have been used as universal, truncated representations for stream-valued inputs [27], as kernels for sequential data [23], and as differentiable neuralnetwork components [20, 21]. Logsignature features are especially relevant when one wants a compact nonredundant representation of path increments; for example, neural rough differential equations summarize long driving signals over subintervals by logsignatures [35]. Recent approximation results also justify signature-linear representations of path functionals on suitable compact path sets, including càdlàg settings [11]. Our use of signatures is narrower: the clock path is not the generated sample path, but a latent conditioning environment. We use low-order logsignature features to give the neural velocity field finite-dimensional access to the realized random clock, and, optionally, to parameterize clock-dependent affine schedules.

## A.2 Detailed comparison with existing heavy-tailed models

The related-work overview in Appendix A.1 surveys heavy-tailed diffusion and flow constructions. Here we elaborate on the technical contrast between the random-clock formulation and the closest prior families.

DLPM and Lévy-based diffusion. DLPM [42] obtains heavy-tailed diffusion transitions via α-stable innovations and a robust outer power applied to empirical losses. As shown in Theorem 3.2(ii), our stable-subordinator clock with the area-clock covariance reproduces the same α-stable marginal source family. The two constructions differ at two levels. At the flowmatching target level, DLPM averages over noise realizations and learns a clock-marginal vector field, whereas conditioning on the realized clock path turns the regression into a clock-indexed family of pathwise optima $u _ { t } ^ { T } ;$ ; a network with access to the clock can learn the appropriate optimum for each noise realization, and the random-clock view can therefore be read as a refinement of the DLPM stable-noise construction with the same marginal family but a betterspecified flow-matching target. We expect empirical gains when different clock realizations induce meaningfully different optima, and the formulation also avoids direct use of the generally unavailable α-stable density. At the loss level, the outer robust power $z \mapsto z ^ { r }$ with $0 < r < 1$ used by DLPM destroys the additive projection decomposition in Proposition 3.1; in contrast, the random-clock formulation keeps the inner problem in a conditionally Gaussian $L ^ { 2 } .$ -projection space and treats any robustification over sampled clocks as an estimator-level stabilization rather than a change of the population target. Compared with Lévy score and Lévy–Itô diffusion models [45, 39], the flow-matching construction further avoids a nonlocal fractional-score target: after conditioning on the clock, the endpoint-conditioned target remains the explicit affine expression (3.10).

Student-t diffusion and t-Flow. Student-t diffusion and t-Flow models replace Gaussian perturbations by Student-t heavy-tailed perturbations [36]. Their construction is tailored to the Student-t family: it derives Student-t-specific perturbation kernels and uses a γ-divergence objective, with the practical formulation restricted to the finite-variance regime $\nu > 2$ . Extending that derivation formally to $\nu \leq 2$ is mathematically problematic, rather than merely an implementation detail, because the covariance-based normalizations and finite-variance quantities used by the Student-t perturbation model cease to be well-defined. In contrast, the inversegamma clock in Theorem 3.2(iii) is well-defined for every $\nu > 0 .$ , so our pathwise construction covers the extremely heavy-tailed infinite-variance regime $\nu \leq 2$ without changing the conditional Gaussian target.

Toward data-adaptive clocks. The most general use of random clocks would not prescribe the clock law in advance. Instead, one could estimate a clock distribution from data, or infer a data-dependent posterior over clock paths with an amortized model, and then use the inferred clock as the conditioning variable in (3.7). This would turn the clock into a learned latent description of local tail behavior rather than a hand-chosen family such as a stable subordinator or inverse-gamma slope. Developing such data-adaptive clock inference requires additional identifiability and estimation assumptions, so we leave it as a future extension.

## A.3 Representative Gaussian scale mixtures

We recall two standard Gaussian scale-mixture examples that are only mentioned briefly in Section 2.2. For $\alpha \in ( 0 , 2 ]$ , a centered symmetric isotropic α-stable random vector $S _ { \alpha } \in \mathbb { R } ^ { d }$ is characterized by

$$
\mathbb { E } \left[ e ^ { i \langle \xi , S _ { \alpha } \rangle } \right] = \operatorname { e x p } \bigl ( - \| \xi \| _ { 2 } ^ { \alpha } / 2 \bigr ) , \qquad \xi \in \mathbb { R } ^ { d } .\tag{A.1}
$$

The case $\alpha = 2$ reduces to the Gaussian law, whereas for $\alpha < 2$ the law is heavy-tailed, with radial tail probability

$$
\mathbb { P } \left( \| S _ { \alpha } \| _ { 2 } > r \right) \asymp r ^ { - \alpha } , \qquad r \to \infty .
$$

With this normalization, $S _ { \alpha }$ admits the Gaussian scale-mixture representation

$$
S _ { \alpha } \stackrel { d } { = } \sqrt { V _ { \alpha } }   G ,
$$

where $G   \sim   \mathcal { N } ( 0 , I _ { d } )$ and $V _ { \alpha }$ is a positive $\alpha / 2 \cdot$ -stable mixing variable independent of $G ,$ with Laplace transform

$$
\mathbb { E } [ e ^ { - s V _ { \alpha } } ] = \exp \left( - 2 ^ { \alpha / 2 - 1 } s ^ { \alpha / 2 } \right) , \qquad s \geq 0 .
$$

Likewise, a centered d-dimensional Student-t random vector $Z _ { \nu }$ with $\nu ~ > ~ 0$ degrees of freedom and identity scale has density

$$
f _ { \nu , d } ( x ) = \frac { \Gamma \big ( ( \nu + d ) / 2 \big ) } { \Gamma ( \nu / 2 ) \: ( \nu \pi ) ^ { d / 2 } } \left( 1 + \frac { \| x \| _ { 2 } ^ { 2 } } { \nu } \right) ^ { - ( \nu + d ) / 2 } , \qquad x \in \mathbb { R } ^ { d } ,\tag{A.2}
$$

and satisfies

$$
\mathbb { P } \left( \| Z _ { \nu } \| _ { 2 } > r \right) \asymp r ^ { - \nu } , \qquad r \to \infty .
$$

It can be written as

$$
Z _ { \nu } \overset { d } { = } \sqrt { V _ { \nu } } \mathop { G } , \qquad V _ { \nu } \sim \operatorname { I n v G a m m a } ( \nu / 2 , \nu / 2 ) ,
$$

with $V _ { \nu }$ independent of G. These examples make explicit why conditioning on the latent scale leaves a Gaussian problem, while marginalizing the latent scale produces polynomial tails.

## A.4 Gaussian mean-variance mixtures and asymmetric extensions

The main text focuses on centered Gaussian scale mixtures, which already cover a broad class of symmetric heavy-tailed laws. A natural extension is to allow the latent variable to affect both the conditional mean and the conditional covariance, leading to the class of Gaussian mean-variance mixtures.

Let V be a latent random variable taking values in a measurable space V, and let $G \sim$ $\mathcal { N } ( 0 , I _ { d } )$ be independent of V . A random vector $X \in \mathbb { R } ^ { d }$ is called a Gaussian mean-variance mixture if it admits a representation of the form

$$
X = m ( V ) + L ( V ) G ,\tag{A.3}
$$

where $m : \mathsf { V } \to \mathbb { R } ^ { d }$ and $L : \mathsf { V } \to \mathbb { R } ^ { d \times d }$ are measurable. Equivalently,

$$
X \mid V \sim \mathcal { N } \bigl ( m ( V ) , \thinspace \Sigma ( V ) \bigr ) , \qquad \Sigma ( V ) : = L ( V ) L ( V ) ^ { \top } .\tag{A.4}
$$

The heavy-tailed or asymmetric nature of the marginal law is produced by marginalizing over the latent variable V , while conditional on V the distribution remains Gaussian.

The centered Gaussian scale-mixture subclass from the main text is recovered by setting $m ( V ) \equiv 0$ . When $m ( V ) \neq 0 ,$ , the latent variable affects not only the covariance but also the location, and the resulting marginal law may be asymmetric. Thus Gaussian mean-variance mixtures provide a natural route to skewed heavy-tailed extensions.

In the random-clock setting, the corresponding extension would be to replace the centered conditional source law

$$
X _ { 0 } ^ { T } \sim \mathcal { N } \big ( 0 , \Sigma ( T _ { [ 0 , 1 ] } ) \big )
$$

by the more general form

$$
X _ { 0 } ^ { T } \sim \mathcal { N } \big ( m ( T _ { [ 0 , 1 ] } ) , \thinspace \Sigma ( T _ { [ 0 , 1 ] } ) \big ) ,\tag{A.5}
$$

where m : $: \mathbb { D } ( [ 0 , 1 ] ; \mathbb { R } _ { + } ) \to \mathbb { R } ^ { d }$ is a measurable mean functional. Under the affine interpolation

$$
X _ { t } ^ { T } = \alpha _ { t } X _ { 1 } ^ { T } + \beta _ { t } X _ { 0 } ^ { T } ,
$$

we then have

$$
X _ { t } ^ { T } \mid X _ { 1 } ^ { T } = x _ { 1 } \sim \mathcal { N } \big ( \alpha _ { t } x _ { 1 } + \beta _ { t } m ( T _ { [ 0 , 1 ] } ) , \: \beta _ { t } ^ { 2 } \Sigma ( T _ { [ 0 , 1 ] } ) \big ) .\tag{A.6}
$$

Hence the path remains conditionally Gaussian after conditioning on the clock path, so the latent-Gaussian principle underlying the flow-matching construction continues to hold.

Moreover, the explicit affine target formula is unaffected by this extension. Indeed, for a.e. $t \in [ 0 , 1 )$ , the identity

$$
X _ { 0 } ^ { T } = \frac { X _ { t } ^ { T } - \alpha _ { t } X _ { 1 } ^ { T } } { \beta _ { t } }
$$

still holds pathwise, so substituting into

$$
\frac { \mathrm { d } X _ { t } ^ { T } } { \mathrm { d } t } = \frac { \mathrm { d } \alpha _ { t } } { \mathrm { d } t } X _ { 1 } ^ { T } + \frac { \mathrm { d } \beta _ { t } } { \mathrm { d } t } X _ { 0 } ^ { T } ,
$$

yields

$$
\mathbb { E } \left[ \left. \frac { \operatorname { d } X _ { t } ^ { T } } { \operatorname { d } t } \right| X _ { t } ^ { T } = x , X _ { 1 } ^ { T } = x _ { 1 } \right] = \frac { \frac { \operatorname { d } \beta _ { t } } { \operatorname { d } t } } { \beta _ { t } } x + \left( \frac { \operatorname { d } \alpha _ { t } } { \operatorname { d } t } - \frac { \frac { \operatorname { d } \beta _ { t } } { \operatorname { d } t } } { \beta _ { t } } \alpha _ { t } \right) x _ { 1 } .\tag{A.7}
$$

Thus, even in the more general mean-variance mixture setting, the affine clock-conditioned target retains the same closed-form expression as in the centered case. What changes is the induced marginal family after integrating out the clock, which may now be skewed as well as heavy-tailed.

This extension suggests that the random-clock framework is not limited to symmetric Gaussian scale mixtures. By allowing a nonzero conditional mean functional $m ( T _ { [ 0 , 1 ] } )$ , one can in principle accommodate a broader class of asymmetric heavy-tailed laws while preserving conditional Gaussianity. We do not pursue this direction further in the main text.

## A.5 Other admissible clock-conditioned paths

The main text focuses on the straight-line interpolation, which is the most common choice in conditional flow matching and already suffices for the heavy-tailed framework developed here. More generally, however, the same clock-conditioned construction applies to a broader class of affine paths.

Let $\alpha , \beta : [ 0 , 1 ] \to \mathbb { R }$ be absolutely continuous functions such that

$$
\alpha _ { 0 } = 0 , \qquad \beta _ { 0 } = 1 , \qquad \alpha _ { 1 } = 1 , \qquad \beta _ { 1 } = 0 ,
$$

and assume $\beta _ { t } > 0$ for all $t \in [ 0 , 1 )$ . Define

$$
X _ { t } ^ { T } = \alpha _ { t } X _ { 1 } ^ { T } + \beta _ { t } X _ { 0 } ^ { T } , \qquad t \in [ 0 , 1 ] .\tag{A.8}
$$

$\mathrm { A s }$ in Section 3.3, if $X _ { 0 } ^ { T } \sim \mathcal { N } ( 0 , \Sigma ( T _ { [ 0 , 1 ] } ) )$ and $X _ { 0 } ^ { T }$ and $X _ { 1 } ^ { T }$ are conditionally independent given $T _ { [ 0 , 1 ] }$ , then

$$
\begin{aligned} { p _ { t } ^ { T } ( \cdot \mid x _ { 1 } ) = \operatorname { L a w } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } = x _ { 1 } ) = \mathcal { N } \big ( \alpha _ { t } x _ { 1 } , \beta _ { t } ^ { 2 } \Sigma ( T _ { [ 0 , 1 ] } ) \big ) . } \\ \end{aligned}\tag{A.9}
$$

Moreover, for a.e. $t \in [ 0 , 1 )$ ,

$$
\frac { \mathrm { d } X _ { t } ^ { T } } { \mathrm { d } t } = \frac { \mathrm { d } \alpha _ { t } } { \mathrm { d } t } X _ { 1 } ^ { T } + \frac { \mathrm { d } \beta _ { t } } { \mathrm { d } t } X _ { 0 } ^ { T } , \qquad X _ { 0 } ^ { T } = \frac { X _ { t } ^ { T } - \alpha _ { t } X _ { 1 } ^ { T } } { \beta _ { t } } ,
$$

so the corresponding conditional flow-matching target is

$$
v _ { t } ^ { T } ( x \mid x _ { 1 } ) = \cfrac { \frac { \mathrm { d } \beta _ { t } } { \mathrm { d } t } } { \beta _ { t } } x + \left( \frac { \mathrm { d } \alpha _ { t } } { \mathrm { d } t } - \frac { \frac { \mathrm { d } \beta _ { t } } { \mathrm { d } t } } { \beta _ { t } } \alpha _ { t } \right) x _ { 1 } .\tag{A.10}
$$

Thus any admissible pair $( \alpha , \beta )$ yields an explicit clock-conditioned path/target pair.

VP-type path. A natural diffusion-inspired choice is the variance-preserving schedule. Let $\bar { \alpha } : [ 0 , 1 ] \rightarrow [ 0 , 1 ]$ be absolutely continuous with

$$
\bar { \alpha } _ { 0 } = 0 , \qquad \bar { \alpha } _ { 1 } = 1 ,
$$

and assume $\bar { \alpha } _ { t } < 1$ for $t \in [ 0 , 1 )$ . Define

$$
\alpha _ { t } = \bar { \alpha } _ { t } , \qquad \beta _ { t } = \sqrt { 1 - \bar { \alpha } _ { t } ^ { 2 } } .
$$

Then

$$
X _ { t } ^ { T } = \bar { \alpha } _ { t } X _ { 1 } ^ { T } + \sqrt { 1 - \bar { \alpha } _ { t } ^ { 2 } }   X _ { 0 } ^ { T } ,\tag{A.11}
$$

which is the analogue of a variance-preserving interpolation. In this case, (A.10) becomes

$$
v _ { t } ^ { T } ( x \mid x _ { 1 } ) = - \frac { \bar { \alpha } _ { t } \frac { \mathrm { d } \bar { \alpha } _ { t } } { \mathrm { d } t } } { 1 - \bar { \alpha } _ { t } ^ { 2 } }   x + \frac { \frac { \mathrm { d } \bar { \alpha } _ { t } } { \mathrm { d } t } } { 1 - \bar { \alpha } _ { t } ^ { 2 } }   x _ { 1 } .\tag{A.12}
$$

VE-type path. A variance-exploding analogue can also be accommodated within the affine framework. Let $\sigma : [ 0 , 1 ] \rightarrow [ 0 , 1 ]$ be an absolutely continuous schedule such that

$$
\sigma _ { 0 } = 1 , \qquad \sigma _ { 1 } = 0 , \qquad \sigma _ { t } > 0 \qquad { \operatorname { f o r } } t \in [ 0 , 1 ) .
$$

Set

$$
\alpha _ { t } = 1 - \sigma _ { t } , \qquad \beta _ { t } = \sigma _ { t } .
$$

Then the corresponding affine interpolation is

$$
X _ { t } ^ { T } = ( 1 - \sigma _ { t } ) X _ { 1 } ^ { T } + \sigma _ { t } X _ { 0 } ^ { T } , \qquad t \in [ 0 , 1 ] .\tag{A.13}
$$

Conditioning on $X _ { 1 } ^ { T } = x _ { 1 }$ and the realized clock path $T _ { [ 0 , 1 ] }$ , we have

$$
\begin{aligned} { p _ { t } ^ { T } ( \cdot \mid x _ { 1 } ) = \operatorname { L a w } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } = x _ { 1 } ) = \mathcal { N } \big ( ( 1 - \sigma _ { t } ) x _ { 1 } , \sigma _ { t } ^ { 2 } \Sigma ( T _ { [ 0 , 1 ] } ) \big ) . } \\ \end{aligned}\tag{A.14}
$$

Thus the conditional variance is directly controlled by the scale schedule $\sigma _ { t } ^ { 2 }$ . Although our interpolation is written in the generative direction from source to data, this corresponds to a variance-exploding schedule when viewed backward from $t = 1$ to $t = 0$

Differentiating (A.13) gives

$$
\frac { \mathrm { d } X _ { t } ^ { T } } { \mathrm { d } t } = - \frac { \mathrm { d } \sigma _ { t } } { \mathrm { d } t } X _ { 1 } ^ { T } + \frac { \mathrm { d } \sigma _ { t } } { \mathrm { d } t } X _ { 0 } ^ { T } , \qquad X _ { 0 } ^ { T } = \frac { X _ { t } ^ { T } - ( 1 - \sigma _ { t } ) X _ { 1 } ^ { T } } { \sigma _ { t } } .
$$

Substituting into (A.10), or directly into $\frac { \mathrm { d } X _ { t } ^ { T } } { \mathrm { d } t }$ , yields the conditional flow-matching target

$$
v _ { t } ^ { T } ( x \mid x _ { 1 } ) = \frac { \frac { \operatorname { d } \sigma _ { t } } { \operatorname { d } t } } { \sigma _ { t } } ( x - x _ { 1 } ) , \qquad t \in [ 0 , 1 ) .\tag{A.15}
$$

A simple concrete choice is the polynomial schedule

$$
\sigma _ { t } = ( 1 - t ) ^ { \gamma } , \qquad \gamma > 0 ,
$$

for which

$$
X _ { t } ^ { T } = \big ( 1 - ( 1 - t ) ^ { \gamma } \big ) X _ { 1 } ^ { T } + ( 1 - t ) ^ { \gamma } X _ { 0 } ^ { T } ,
$$

and

$$
v _ { t } ^ { T } ( x \mid x _ { 1 } ) = - \frac { \gamma } { 1 - t } ( x - x _ { 1 } ) .\tag{A.16}
$$

More generally, any absolutely continuous decreasing schedule $\sigma _ { t }$ with the above endpoint conditions yields an admissible VE-type path within the same clock-conditioned affine framework.

## B All-clock extension to diffusion models

In this appendix we record how the random-clock viewpoint extends to score-based diffusion models. The point of this subsection is slightly different from the flow-matching construction in the main text. Flow matching only needs a clock-conditioned interpolation and an explicit velocity target; it does not require reversing a stochastic process. Diffusion models do require a reverse-time dynamics, and for general càdlàg clocks this dynamics is not, in general, a purely local score SDE. The correct all-clock statement is a reverse-kernel formulation. The familiar local score SDE is recovered on the continuous part of the clock, and in particular for absolutely continuous clocks.

Let W be a standard d-dimensional Brownian motion independent of the clock $T .$ Given drift $f : [ 0 , 1 ] \times \mathbb { R } ^ { d } \to \mathbb { R } ^ { d }$ and deterministic diffusion matrix $G   :   [ 0 , 1 ]   \rightarrow   \mathbb { R } ^ { d \times d }$ , consider the clock-conditioned forward dynamics

$$
\operatorname { d }  X _ { t } = f _ { t } ( X _ { t } ) \operatorname { d }  t + G _ { t } \operatorname { d }  W _ { T _ { t } } , \qquad X _ { 0 } \sim p _ { 0 } ( \cdot \mid T _ { [ 0 , 1 ] } ) .\tag{B.1}
$$

For a fixed realized clock path, $W _ { T _ { t } }$ is a semimartingale with quadratic variation $T _ { t }$ . If $T$ is continuous, this is a continuous martingale; if T has jumps, then $W _ { T _ { t } }$ has Gaussian jumps with covariance proportional to the clock jump sizes. Write $a _ { t } : = G _ { t } G _ { t } ^ { \top }$ and $p _ { t } ^ { T } : = \operatorname { L a w } ( X _ { t } \mid T _ { [ 0 , 1 ] } )$ Whenever $p _ { t } ^ { T }$ has a density, we define the clock-conditioned score by

$$
s _ { t } ^ { T } ( x ) : = \nabla _ { x } \log p _ { t } ^ { T } ( x ) .\tag{B.2}
$$

As in the main text, the density is conditioned on the full clock path. This is the right object for clock-dependent initial laws such as $X _ { 0 }   =   L ( T _ { [ 0 , 1 ] } ) G ;$ in general it cannot be replaced by conditioning only on $T _ { [ 0 , t ] }$

We first state the reverse dynamics in a form that is valid for arbitrary realized càdlàg clock paths. For $0 \leq s < t \leq 1$ , let $P _ { s , t } ^ { T } ( x , \mathrm { d } y )$ denote the conditional forward transition kernel of (B.1) from time s to time t, given the full clock path. Thus $p _ { s } ^ { T } P _ { s , t } ^ { T } = p _ { t } ^ { T }$ . The reverse transition from t back to s is the Bayes kernel associated with this joint law.

Theorem B.1 (All-clock reverse dynamics in kernel form). Fix a realized clock path $T \in$ $\mathbb { D } ( [ 0 , 1 ] ; \mathbb { R } _ { + } )$ Assume that the forward equation (B.1) is well posed, that regular conditional transition kernels $P _ { s , t } ^ { T }$ exist, and that p<sup>T</sup>s ${ } ^ { l } P _ { s , t } ^ { \bar { T } } = p _ { t } ^ { T }$ $\mathit { f o r } \; 0 \leq s < t \leq 1$ . For $s < t ,$ define a reverse kernel $R _ { t , s } ^ { T } ( y , \mathrm { d } x )$ by the measure identity

$$
p _ { t } ^ { T } ( \mathrm { d } y )   R _ { t , s } ^ { T } ( y , \mathrm { d } x ) = p _ { s } ^ { T } ( \mathrm { d } x )   P _ { s , t } ^ { T } ( x , \mathrm { d } y )\tag{B.3}
$$

on $\mathbb { R } ^ { d } \times \mathbb { R } ^ { d }$ . Equivalently, when transition densities exist,

$$
R _ { t , s } ^ { T } ( y , \mathrm { d } x ) = \frac { p _ { s } ^ { T } ( x ) p _ { s , t } ^ { T } ( y \mid x ) } { p _ { t } ^ { T } ( y ) }   \mathrm { d } x .\tag{B.4}
$$

Let $( Y _ { r } ) _ { r \in [ 0 , 1 ] }$ be the reverse-time Markov process initialized by $Y _ { 0 } \sim p _ { 1 } ^ { T }$ and, for $0 \leq r < r ^ { \prime } \leq 1$ using the transition

$$
\mathrm { L a w } ( Y _ { r ^ { \prime } } \in \mathrm { d } x \mid Y _ { r } = y , T _ { [ 0 , 1 ] } ) = R _ { 1 - r , 1 - r ^ { \prime } } ^ { T } ( y , \mathrm { d } x ) .\tag{B.5}
$$

Then the reverse process is conditional marginal-matching:

$$
\operatorname { L a w } ( Y _ { r } \mid T _ { [ 0 , 1 ] } ) = p _ { 1 - r } ^ { T } , \qquad r \in [ 0 , 1 ] .\tag{B.6}
$$

Proof. Fix $0 \leq s < t \leq 1$ . Integrating (B.3) over $y \in \mathbb { R } ^ { d }$ gives, for every measurable set $A \subseteq \mathbb { R } ^ { d }$

$$
\int _ { \mathbb { R } ^ { d } } R _ { t , s } ^ { T } ( y , A )   p _ { t } ^ { T } ( \operatorname { d } y ) = \int _ { A } P _ { s , t } ^ { T } ( x , \mathbb { R } ^ { d } )   p _ { s } ^ { T } ( \operatorname { d } x ) = p _ { s } ^ { T } ( A ) .
$$

Thus a single reverse step transports $p _ { t } ^ { T }$ back to $p _ { s } ^ { T }$ . Taking $t   =   1 - r$ and $s   =   1 - r ^ { \prime }$ , this says that if $Y _ { r }   \sim   p _ { 1 - r } ^ { T } ,$ then the transition (B.5) gives $Y _ { r ^ { \prime } }   \sim   p _ { 1 - r ^ { \prime } } ^ { T }$ . Since $Y _ { 0 } \sim p _ { 1 } ^ { T }$ , iterating this identity over any finite partition of [0, 1] yields Law $( Y _ { r } \mid T _ { [ 0 , 1 ] } ) = p _ { 1 - r } ^ { T }$ for every $r \in [ 0 , 1 ]$ The Markov kernels are consistent because they are the regular conditional kernels of the same <sup>for</sup>ward Markov law read backward in time, so the corresponding reverse process exists by the usual extension construction. □

The theorem is deliberately stated without a score. A score is a local object, whereas a jump of the clock produces a finite, nonlocal update of the law. This can be seen explicitly. Let t be a jump time of the realized clock and set $h : = \Delta T _ { t } = T _ { t } - T _ { t - } > 0$ . Since the drift term has no atom in physical time, the forward jump is

$$
X _ { t } = X _ { t - } + G _ { t } Z _ { t } , \qquad Z _ { t } \sim \mathcal { N } ( 0 , h I _ { d } ) ,
$$

so the jump kernel is $Q _ { t } ^ { T } ( x , \mathrm { d } y ) = \mathcal { N } ( y ; x , h a _ { t } ) ( \mathrm { d } y )$ . Therefore

$$
p _ { t } ^ { T } ( \mathrm { d } y ) = \int Q _ { t } ^ { T } ( x , \mathrm { d } y )   p _ { t - } ^ { T } ( \mathrm { d } x ) ,
$$

and the reverse jump is the Bayes kernel characterized by

$$
p _ { t } ^ { T } ( \mathrm { d } y ) R _ { t , t - } ^ { T } ( y , \mathrm { d } x ) = p _ { t - } ^ { T } ( \mathrm { d } x ) Q _ { t } ^ { T } ( x , \mathrm { d } y ) .\tag{B.7}
$$

When $a _ { t }$ is nonsingular, this becomes the density formula

$$
R _ { t , t - } ^ { T } ( y , \mathrm { d } x ) = \frac { p _ { t - } ^ { T } ( x ) \varphi _ { h a _ { t } } ( y - x ) } { \int p _ { t - } ^ { T } ( z ) \varphi _ { h a _ { t } } ( y - z )   \mathrm { d } z }   \mathrm { d } x ,\tag{B.8}
$$

where $\varphi _ { h a _ { t } }$ is the Gaussian density with covariance $h a _ { t }$ . Thus reverse jumps are posterior sampling steps. They cannot be represented exactly by the local drift term $a _ { t } s _ { t } ^ { T }   \mathrm { d } T _ { t }$

We next recover the usual score-based formula from the kernel theorem on the continuous part of the clock. Write

$$
T _ { t } ^ { c } : = T _ { t } - \sum _ { 0 < s \leq t } \Delta T _ { s }
$$

for the continuous part of the realized clock, and define the reversed continuous clock $\widehat { T } _ { r } ^ { c } : =$ $T _ { 1 } ^ { c }   -   T _ { 1 - r } ^ { c }$ . At reverse times corresponding to jumps of $T ,$ the process uses the jump kernel (B.7); between these jumps, or if the clock is continuous, the reverse dynamics have the following local representation.

Corollary B.2 (Local score form on the continuous clock part). Assume the hypotheses of Theorem B.1. In addition, assume that the continuous part of the forward law admits strictly positive smooth densities, that the usual decay and integrability conditions for integration by parts hold, and that the local reverse equations below are well posed. On the continuous clock part, with $\tau = 1 - r$ , the reverse process has the local score representation

$$
\mathrm { d } Y _ { r } = - f _ { \tau } ( Y _ { r } )   \mathrm { d } r + a _ { \tau } s _ { \tau } ^ { T } ( Y _ { r } )   \mathrm { d } \widehat { T } _ { r } ^ { c } + G _ { \tau }   \mathrm { d } \bar { W } _ { \widehat { T } _ { r } ^ { c } } ,\tag{B.9}
$$

where W¯ is a standard Brownian motion. If T is continuous, this local equation alone gives Law $( Y _ { r } \mid T _ { [ 0 , 1 ] } ) = p _ { 1 - r } ^ { T }$ for all $r \in [ 0 , 1 ]$ $I f   T$ has jumps, it must be supplemented by the reverse jump kernels (B.7) at the corresponding reverse jump times.

For the continuous part, the deterministic probability-flow equation is

$$
\operatorname { d }  { Z } _ { r } = - f _ { \tau } ( { Z } _ { r } ) \operatorname { d }  { r } + \frac { 1 } { 2 } a _ { \tau } { s } _ { \tau } ^ { T } ( { Z } _ { r } ) \operatorname { d }  { \widehat { T } } _ { r } ^ { c } .\tag{B.10}
$$

When T has jumps, an exact deterministic flow across a jump additionally requires choosing a transport map from $p _ { t } ^ { T }$ to $p _ { t - } ^ { T }$ ; this choice is not canonical and is not determined by the score alone.

Proof. We prove the continuous part; the jump updates are already identified by Theorem B.1. Let $\psi   \in   C _ { c } ^ { \infty } ( \mathbb { R } ^ { d } )$ . Along the continuous part of the forward dynamics, the conditional law satisfies the weak equation

$$
\operatorname { d } \int \psi ( x ) p _ { t } ^ { T } ( x ) \operatorname { d } x = \int f _ { t } ( x ) \cdot \nabla \psi ( x ) p _ { t } ^ { T } ( x ) \operatorname { d } x \operatorname { d } t + \frac { 1 } { 2 } \int \operatorname { T r } ( a _ { t } \nabla ^ { 2 } \psi ( x ) ) p _ { t } ^ { T } ( x ) \operatorname { d } x \operatorname { d } T _ { t } ^ { c } .
$$

Set $q _ { r } = p _ { 1 - r } ^ { T }$ and $\tau = 1 - r$ . Since $\hat { T } _ { r } ^ { c } = T _ { 1 } ^ { c } - T _ { 1 - r } ^ { c }$ , this forward weak equation gives

$$
\operatorname { d }  \int \psi ( x ) q _ { r } ( x ) \operatorname { d }  x = - \int f _ { \tau } ( x ) \cdot \nabla \psi ( x ) q _ { r } ( x ) \operatorname { d }  x \operatorname { d }  r - \frac { 1 } { 2 } \int \operatorname { T r } ( a _ { \tau } \nabla ^ { 2 } \psi ( x ) ) q _ { r } ( x ) \operatorname { d }  x \operatorname { d }  \widehat { T } _ { r } ^ { c } .
$$

Now let $\rho _ { r } = \operatorname { L a w } ( Y _ { r } \mid T _ { [ 0 , 1 ] } )$ for the local SDE (B.9). Its weak equation is

$$
\begin{aligned} { \operatorname { d }  \int \psi ( x ) \rho _ { r } ( x ) \operatorname { d }  x } & { { } = - \int f _ { \tau } ( x ) \cdot \nabla \psi ( x ) \rho _ { r } ( x ) \operatorname { d }  x \operatorname { d }  r } \\ { } & { { } \quad + \int a _ { \tau } s _ { \tau } ^ { T } ( x ) \cdot \nabla \psi ( x ) \rho _ { r } ( x ) \operatorname { d }  x \operatorname { d }  \widehat { T } _ { r } ^ { c } } \\ { } & { { } \quad + \frac { 1 } { 2 } \int \operatorname { T r } ( a _ { \tau } \nabla ^ { 2 } \psi ( x ) ) \rho _ { r } ( x ) \operatorname { d }  x \operatorname { d }  \widehat { T } _ { r } ^ { c } . } \\ \end{aligned}
$$

Substituting $\rho _ { r } = q _ { r } = p _ { \tau } ^ { T }$ and using $p _ { \tau } ^ { T } s _ { \tau } ^ { T } = \nabla p _ { \tau } ^ { T }$ , integration by parts gives

$$
\int a _ { \tau } s _ { \tau } ^ { T } \cdot \nabla \psi \thinspace p _ { \tau } ^ { T } \operatorname { d } x = \int a _ { \tau } \nabla p _ { \tau } ^ { T } \cdot \nabla \psi \operatorname { d } x = - \int \operatorname { T r } ( a _ { \tau } \nabla ^ { 2 } \psi ) p _ { \tau } ^ { T } \operatorname { d } x .
$$

Therefore the two $\mathrm { d } \widehat { T } _ { r } ^ { c } \mathrm { - t e r m s }$ combine to $\begin{array} { r } { - \frac { 1 } { 2 } \int \mathrm { T r } ( a _ { \tau } \nabla ^ { 2 } \psi ) p _ { \tau } ^ { T } } \end{array}$ dx $\mathrm { d } \widehat { T } _ { r } ^ { c }$ , which matches the weak equation for $q _ { r }$ . With matching initial law at $r   =   0$ , uniqueness gives the stated marginal matching.

For the deterministic equation (B.10), the weak equation has the same drift term but only $\begin{array} { r } { \frac { 1 } { 2 } \int a _ { \tau } s _ { \tau } ^ { T } \cdot \nabla \psi   \zeta _ { r }   \mathrm { d } x   \mathrm { d } \widehat { T } _ { r } ^ { c } } \end{array}$ in the clock direction. Substituting $\zeta _ { r }   =   q _ { r }$ and applying the same integration by parts yields exactly the same weak equation for $q _ { r }$ . Hence Law $( Z _ { r } \mid \widehat { T _ { [ 0 , 1 ] } } ) = p _ { 1 - r } ^ { T }$ on the continuous part. □

If the clock is absolutely continuous, $\begin{array} { r } { T _ { t } = \int _ { 0 } ^ { t } \ell _ { s }   \mathrm { d } s } \end{array}$ , then $\mathrm { d } \widehat { T } _ { r } ^ { c } = \ell _ { \tau }$ dr, and (B.9) reduces to

$$
\operatorname { d }  { Y } _ { r } = \bigl [ - f _ { \tau } ( Y _ { r } ) + \ell _ { \tau } a _ { \tau } s _ { \tau } ^ { T } ( Y _ { r } ) \bigr ] \operatorname { d }  { r } + \sqrt { \ell _ { \tau } } \mathop { G _ { \tau } } \operatorname { d }  \bar { B } _ { r } , \qquad \tau = 1 - r ,
$$

while the probability flow becomes

$$
\textstyle { \operatorname { d } } Z _ { r } = \bigl [ - f _ { \tau } ( Z _ { r } ) + \frac { 1 } { 2 } \ell _ { \tau } a _ { \tau } s _ { \tau } ^ { T } ( Z _ { r } ) \bigr ] { \operatorname { d } } r .
$$

This is the classical reverse-SDE/probability-flow structure with the diffusion rate modulated by the realized clock rate.

The learning target associated with the local continuous dynamics is the clock-conditioned score $s _ { t } ^ { T }$ . Accordingly, for continuous-clock diffusion implementations, or for the continuous part of a jump-clock implementation, a pathwise score-matching objective is

$$
\mathcal { L } _ { \operatorname { D S M } } ( \theta ) : = \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \omega _ { t } \operatorname { \mathbb { E } } _ { T } \left[ \mathbb { E } _ { X _ { t } | T } \left[ \left\| s _ { \theta } ( X _ { t } , t , \eta _ { T } ) - s _ { t } ^ { T } ( X _ { t } ) \right\| _ { 2 } ^ { 2 } \right] \right] ,\tag{B.11}
$$

where $\omega _ { t } > 0$ is an optional weighting schedule. For clocks with jumps, this score objective does not by itself specify the reverse jump kernels in (B.7); exact reverse simulation for such clocks requires those nonlocal kernels, or an additional approximation to them.

In practice, the marginal score $s _ { t } ^ { T }$ is typically unavailable. One may therefore use a clockconditioned denoising score-matching objective whenever the forward transition kernel given $( X _ { 0 } , T _ { [ 0 , 1 ] } )$ is tractable:

$$
\begin{aligned} { } & { { } \mathcal { L } _ { \operatorname { C D S M } } ( \theta ) } \\ { : = } & { { } \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \omega _ { t } \operatorname { \mathbb { E } } _ { X _ { 0 } , T } \left[ \mathbb { E } _ { X _ { t } \mid X _ { 0 } , T } \left[ \left\| s _ { \theta } ( X _ { t } , t , \eta _ { T } ) - \nabla _ { x _ { t } } \operatorname { l o g } p _ { t } ( x _ { t } \mid X _ { 0 } , T _ { [ 0 , 1 ] } ) \big | _ { x _ { t } = X _ { t } } \right\| _ { 2 } ^ { 2 } \right] \right] . } \\ \end{aligned}\tag{B.12}
$$

Under the same square-integrability and projection conditions as standard denoising score matching, the conditional score in (B.12) projects onto the marginal score $s _ { t } ^ { T }$ after conditioning on $( X _ { t } , T _ { [ 0 , 1 ] } )$

For linear-Gaussian forward schedules, the conditional kernel is Gaussian. If

$$
X _ { t } \mid ( X _ { 0 } , T _ { [ 0 , 1 ] } ) \sim \mathcal { N } \big ( m _ { t } ( X _ { 0 } , T _ { [ 0 , 1 ] } ) , \thinspace Q _ { t } ( T _ { [ 0 , 1 ] } ) \big ) ,
$$

then

$$
\nabla _ { x _ { t } } \operatorname { l o g } p _ { t } ( x _ { t } \mid X _ { 0 } , T _ { [ 0 , 1 ] } ) = - \: Q _ { t } ( T _ { [ 0 , 1 ] } ) ^ { - 1 } \big ( x _ { t } - m _ { t } ( X _ { 0 } , T _ { [ 0 , 1 ] } ) \big ) ,
$$

and (B.12) becomes

L<sub>CDSM</sub>(θ)

$$
\begin{aligned} { : = } & { { } \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \omega _ { t } \operatorname { \mathbb { E } } _ { X _ { 0 } , T } \left[ \mathbb { E } _ { X _ { t } | X _ { 0 } , T } \left[ \left\| s _ { \theta } ( X _ { t } , t , \eta _ { T } ) + Q _ { t } ( T _ { [ 0 , 1 ] } ) ^ { - 1 } \big ( X _ { t } - m _ { t } ( X _ { 0 } , T _ { [ 0 , 1 ] } ) \big ) \right\| _ { 2 } ^ { 2 } \right] \right] . } \\ \end{aligned}\tag{B.13}
$$

## C Additional results and proofs of main theorems

## C.1 A note on conditioning on the clock history

The main construction conditions on the full realized clock path $T _ { [ 0 , 1 ] }$ . In general this conditioning cannot be replaced by conditioning only on the past clock history $T _ { [ 0 , t ] }$ , because the clock-conditioned source may itself depend on future clock values such as $T _ { 1 }$ . The following lemma records the additional non-anticipativity condition under which such a reduction is valid.

Lemma C.1 (Clock-history reduction under non-anticipative initialization). Consider the $f o r -$ ward construction (B.1). Assume that, for every $t \in [ 0 , 1 ]$ , the initial variable $X _ { 0 }$ is conditionally independent of $\sigma ( T _ { ( t , 1 ] } )$ given $\sigma ( T _ { [ 0 , t ] } )$ , and that the Brownian motion driving the SDE is independent of the clock and of the base randomness used to form $X _ { 0 }$ . Then, for every $t \in [ 0 , 1 ]$

$$
\operatorname { L a w } ( X _ { t } \mid T _ { [ 0 , 1 ] } ) = \operatorname { L a w } ( X _ { t } \mid T _ { [ 0 , t ] } ) \qquad { a . s . }
$$

Equivalently, whenever both sides admit conditional densities,

$$
p _ { t } ( \cdot \mid T _ { [ 0 , 1 ] } ) = p _ { t } ( \cdot \mid T _ { [ 0 , t ] } ) \qquad { a . s . }
$$

Proof. Fix $t \in [ 0 , 1 ]$ and set

$$
\mathcal { G } _ { t } : = \sigma ( X _ { 0 } , T _ { [ 0 , t ] } ) \vee \sigma ( W _ { u } : 0 \leq u \leq T _ { t } ) .
$$

$\mathrm { B y }$ non-anticipativity of the forward dynamics, $X _ { t }$ is measurable with respect to $\mathcal { G } _ { t }$ . Since $T _ { t }$ is $\sigma ( T _ { [ 0 , t ] } )$ -measurable and the Brownian motion W is independent of the entire clock, $\sigma ( W _ { u }$ $0 \leq u \leq \widetilde { T } _ { t } )$ is conditionally independent of $\sigma ( T _ { ( t , 1 ] } )$ given $\sigma ( T _ { [ 0 , t ] } )$ . By assumption the same is true for $X _ { 0 }$ . Hence $\mathcal { G } _ { t }$ , and therefore $X _ { t } ,$ is conditionally independent of $\sigma ( T _ { ( t , 1 ] } )$ given $\sigma ( T _ { [ 0 , t ] } )$ For any bounded measurable test function $\varphi _ { 1 }$ ,

$$
\mathbb { E } \left[ \varphi ( X _ { t } ) \: \big | \: \sigma ( T _ { [ 0 , 1 ] } ) \right] = \mathbb { E } \left[ \varphi ( X _ { t } ) \: \big | \: \sigma ( T _ { [ 0 , t ] } ) \right] \qquad \operatorname { a . s . } ,
$$

which proves the claim.

The non-anticipativity assumption in Lemma C.1 is essential. For example, if $X _ { 0 } \mid T _ { [ 0 , 1 ] } \sim$ $\mathcal { N } ( 0 , T _ { 1 } I _ { d } )$ , then already at $t   =   0$ the conditional law given $T _ { [ 0 , 1 ] }$ is $\mathcal { N } ( 0 , T _ { 1 } I _ { d } )$ , whereas the conditional law given $T _ { [ 0 , 0 ] }$ is the corresponding mixture over $T _ { 1 }$ . These laws are generally different. This is why the main flow-matching construction consistently uses $p _ { t } ^ { T } = \mathrm { L a w } ( X _ { t } ^ { T } ) =$ Law $\iota ( X _ { t } \mid T _ { [ 0 , 1 ] } )$ rather than replacing it by a past-clock conditional law.

## C.2 Conditional Gaussian law of the affine path

We verify the conditional Gaussian law (3.9) stated in the main text. Recall the assumptions: conditional on the realized clock path $\widehat { T _ { [ 0 , 1 ] } } , \thinspace \widehat { X _ { 0 } ^ { T } } \sim \mathcal { N } ( 0 , \Sigma ( T _ { [ 0 , 1 ] } ) ) ; \thinspace X _ { 0 } ^ { T }$ and $X _ { 1 } ^ { T }$ are conditionally independent given $T _ { [ 0 , 1 ] } !$ ; and the affine path is $X _ { t } ^ { T } = \alpha _ { t } ^ { T } X _ { 1 } ^ { T } \dot { + } \widetilde { \beta _ { t } ^ { T } } X _ { 0 } ^ { T }$ with deterministic schedules $\alpha _ { t } ^ { T } , \beta _ { t } ^ { T }$ given $T _ { [ 0 , 1 ] }$

Proof of (3.9). Fix $T _ { [ 0 , 1 ] }$ and $X _ { 1 } ^ { T } = x _ { 1 }$ . Under this conditioning, $\alpha _ { t } ^ { T }$ and $\beta _ { t } ^ { T }$ are deterministic, and the conditional independence assumption gives $X _ { 0 } ^ { T } \mid ( X _ { 1 } ^ { T } = x _ { 1 } ,   T _ { [ 0 , 1 ] } ) \sim \mathcal { N } ( 0 , \Sigma ( T _ { [ 0 , 1 ] } ) )$ Hence

$$
X _ { t } ^ { T } \mid ( X _ { 1 } ^ { T } = x _ { 1 } ,   T _ { [ 0 , 1 ] } ) = \alpha _ { t } ^ { T } x _ { 1 } + \beta _ { t } ^ { T }   X _ { 0 } ^ { T } \left|   ( X _ { 1 } ^ { T } = x _ { 1 } ,   T _ { [ 0 , 1 ] } ) \right.
$$

is an affine transformation of a Gaussian, with mean $\alpha _ { t } ^ { T } x _ { 1 }$ and covariance $( \beta _ { t } ^ { T } ) ^ { 2 } \Sigma ( T _ { [ 0 , 1 ] } )$ . Therefore

$$
\begin{array} { r } { X _ { t } ^ { T } \left| \right. ( X _ { 1 } ^ { T } = x _ { 1 } , \left. T _ { [ 0 , 1 ] } \right) \sim \mathcal { N } \big ( \alpha _ { t } ^ { T } x _ { 1 } , \left. ( \beta _ { t } ^ { T } ) ^ { 2 } \Sigma ( T _ { [ 0 , 1 ] } ) \right) , } \end{array}
$$

which is precisely (3.9).

## C.3 Detailed pathwise equivalence result and proof

Proposition C.2 (Detailed pathwise conditional–marginal equivalence). Assume (3.3) and suppose that, for every θ in the parameter class and for a.e. $t \in [ 0 , 1 ]$

$$
\mathbb { E } \left[ \| u _ { \theta } ( X _ { t } ^ { T } , t , T _ { [ 0 , 1 ] } ) \| _ { 2 } ^ { 2 } + \| v _ { t } ^ { T } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } ) \| _ { 2 } ^ { 2 } \right| T _ { [ 0 , 1 ] } \big ] < \infty \qquad { a . s . }
$$

Then, for a.e. t, there exists a nonnegative $\sigma ( T _ { [ 0 , 1 ] } )$ -measurable random variable $C _ { t } ( T )$ , independent of θ, such that

$$
\mathbb { E } \left[ R _ { t } ^ { \operatorname { c o n d } } ( \theta ; X _ { 1 } ^ { T } , T ) \: \middle | \: T _ { [ 0 , 1 ] } \right] = R _ { t } ^ { \operatorname { m a r g } } ( \theta ; T ) + C _ { t } ( T ) .
$$

Consequently, whenever the risks and $C _ { t } ( T )$ are integrable over $( t , T )$ with $t \sim \mathrm { U n i f } ( 0 , 1 )$

$$
\mathcal { L } _ { \operatorname { C H T F M } } ( \theta ) = \mathcal { L } _ { \operatorname { H T F M } } ( \theta ) + \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \mathbb { E } _ { T } \left[ C _ { t } ( T ) \right] .
$$

In particular, if the additive constant is finite, the two population objectives have the same minimizers. If u<sub>θ</sub> is differentiable in θ and differentiation may be exchanged with the conditional expectations, the clock expectation, and the uniform-time expectation, then

$$
\nabla _ { \theta } \mathcal { L } _ { \operatorname { C H T F M } } ( \theta ) = \nabla _ { \theta } \mathcal { L } _ { \operatorname { H T F M } } ( \theta ) .
$$

Proof of Propositions 3.1 and C.2. Fix a time t for which the assumptions hold. By (3.3),

$$
u _ { t } ^ { T } ( x ) = \mathbb { E } \left[ v _ { t } ^ { T } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } ) \: \middle | \: X _ { t } ^ { T } = x \right]
$$

for $p _ { t } ^ { T } \mathrm { - a . e . } x ,$ where expectations are taken in the fixed-clock conditional probability space. The same identity is understood in the weak sense when densities are not used. Thus, within the clock-conditioned environment indexed by $T ,   u _ { t } ^ { T } ( X _ { t } ^ { T } )$ is the $L ^ { 2 } .$ -projection of the pathwise conditional velocity $v _ { t } ^ { T } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } )$ onto the sigma-field $\sigma ( X _ { t } ^ { T } )$ . Applying the conditional Pythagorean identity gives

$$
\begin{aligned} { \mathbb { E } \left[ R _ { t } ^ { \operatorname { c o n d } } ( \theta ; X _ { 1 } ^ { T } , T ) \: \Big | \: T _ { [ 0 , 1 ] } \right] } & { { } = R _ { t } ^ { \operatorname { m a r g } } ( \theta ; T ) + \mathbb { E } \left[ \left\| v _ { t } ^ { T } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } ) - u _ { t } ^ { T } ( X _ { t } ^ { T } ) \right\| _ { 2 } ^ { 2 } \Big | \: T _ { [ 0 , 1 ] } \right] } \\ { } & { { } = R _ { t } ^ { \operatorname { m a r g } } ( \theta ; T ) + C _ { t } ( T ) , } \\ \end{aligned}
$$

where

$$
C _ { t } ( T ) : = \mathbb { E } \left[ \left\| v _ { t } ^ { T } ( X _ { t } ^ { T } \mid X _ { 1 } ^ { T } ) - u _ { t } ^ { T } ( X _ { t } ^ { T } ) \right\| _ { 2 } ^ { 2 } \Big | \thinspace T _ { [ 0 , 1 ] } \right] \geq 0 .
$$

If the risks and $C _ { t } ( T )$ are integrable over $( t , T )$ with $t \sim \mathrm { U n i f } ( 0 , 1 )$ , then Fubini’s theorem yields

$$
\mathcal { L } _ { \operatorname { C H T F M } } ( \theta ) = \mathcal { L } _ { \operatorname { H T F M } } ( \theta ) + \mathbb { E } _ { t \sim \operatorname { U n i f } ( 0 , 1 ) } \mathbb { E } _ { T } \left[ C _ { t } ( T ) \right] .\tag{C.1}
$$

The last term is independent of θ. Hence, whenever it is finite, the two population objectives have the same minimizers. If $u _ { \theta }$ is differentiable in θ and differentiation may be exchanged with the conditional expectations, the clock expectation, and the uniform-time expectation, then $\nabla _ { \theta } \mathcal { L } _ { \mathrm { C H T F M } } ( \theta ) = \nabla _ { \theta } \mathcal { L } _ { \mathrm { H T F M } } ( \theta )$ □

## C.4 Clock-conditioned straight-line geodesic

Theorem C.3 (Clock-conditioned straight-line geodesic). Fix $p \in [ 1 , \infty )$ . For a.e. realized clock path T, assume $\begin{aligned} { p _ { 0 } ( \cdot | T _ { [ 0 , 1 ] } ) , p _ { \operatorname { d a t a } } \in \mathcal { P } _ { p } ( \mathbb { R } ^ { d } ) } \\ \end{aligned}$ , and let $\pi ^ { T }$ be a p-optimal coupling between them. Then $\mu _ { t } ^ { T } : = \big ( ( 1 - t ) x _ { 0 } \overset { \frown } { + t x _ { 1 } } \big ) _ { \# } \pi ^ { T } , t \in [ 0 , 1 ]$ , is a constant-speed $W _ { p }$ -geodesic from $p _ { 0 } ( \cdot \mid T _ { [ 0 , 1 ] } )$ to $p _ { \mathrm { d a t a } }$

Proof. Fix a realized clock path $T$ for which $\begin{aligned} { p _ { 0 } ( \cdot \mid T _ { [ 0 , 1 ] } ) \in \mathcal { P } _ { p } ( \mathbb { R } ^ { d } ) } \\ \end{aligned}$ , and abbreviate

$$
\mu _ { 0 } : = p _ { 0 } ( \cdot \mid T _ { [ 0 , 1 ] } ) , \qquad \mu _ { 1 } : = p _ { \operatorname { d a t a } } , \qquad \mu _ { r } : = \big ( ( 1 - r ) x _ { 0 } + r x _ { 1 } \big ) _ { \# } \pi ^ { T } , \quad r \in [ 0 , 1 ] .
$$

Then $\mu _ { t } ^ { T }   =   \mu _ { t }$ . By assumption $\mu _ { 0 } , \mu _ { 1 } \in \mathcal { P } _ { p } ( \mathbb { R } ^ { d } )$ , so the p-optimal transport problem is well posed and $W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) < \infty$

For any $r , r ^ { \prime } \in [ 0 , 1 ]$ , the pushforward

$$
\big ( ( 1 - r ) x _ { 0 } + r x _ { 1 } , \: ( 1 - r ^ { \prime } ) x _ { 0 } + r ^ { \prime } x _ { 1 } \big ) _ { \# } \pi ^ { T }
$$

is a coupling of $\mu _ { r }$ and $\mu _ { r ^ { \prime } }$ . Hence, using the optimality of $\pi ^ { T }$ at the last step,

$$
W _ { p } ( \mu _ { r } , \mu _ { r ^ { \prime } } ) ^ { p } \leq \int \left\| { ( r - r ^ { \prime } ) ( x _ { 1 } - x _ { 0 } ) } \right\| ^ { p } d \pi ^ { T } = \left| { r - r ^ { \prime } } \right| ^ { p } W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) ^ { p } .\tag{C.2}
$$

Now fix $0 \leq r \leq r ^ { \prime } \leq 1$ . Applying (C.2) to the pairs $( 0 , r ) ,   ( r , r ^ { \prime } )$ , and $( r ^ { \prime } , 1 )$ , we obtain

$$
\begin{aligned} { } & { { } \quad W _ { p } ( \mu _ { 0 } , \mu _ { r } ) + W _ { p } ( \mu _ { r } , \mu _ { r ^ { \prime } } ) + W _ { p } ( \mu _ { r ^ { \prime } } , \mu _ { 1 } ) } \\ { } & { { } \leq r \thinspace W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) + \left( r ^ { \prime } - r \right) W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) + \left( 1 - r ^ { \prime } \right) W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) } \\ { } & { { } = W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) . } \\ \end{aligned}
$$

On the other hand, the triangle inequality yields

$$
W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) \leq W _ { p } ( \mu _ { 0 } , \mu _ { r } ) + W _ { p } ( \mu _ { r } , \mu _ { r ^ { \prime } } ) + W _ { p } ( \mu _ { r ^ { \prime } } , \mu _ { 1 } ) .
$$

Therefore equality holds throughout, and in particular,

$$
W _ { p } ( \mu _ { r } , \mu _ { r ^ { \prime } } ) = | r - r ^ { \prime } |   W _ { p } ( \mu _ { 0 } , \mu _ { 1 } ) \qquad { \mathrm { f o r ~ a l l ~ } } r , r ^ { \prime } \in [ 0 , 1 ] .
$$

Thus $( \mu _ { t } ^ { T } ) _ { t \in [ 0 , 1 ] }$ is a constant-speed W<sub>p</sub>-geodesic between $p _ { 0 } ( \cdot \mid T _ { [ 0 , 1 ] } )$ and $p _ { \mathrm { d a t a } }$

Remark C.4. For each fixed clock path with finite covariance matrix, $p _ { 0 } ( \cdot \mid T _ { [ 0 , 1 ] } ) = \mathcal { N } ( 0 , \Sigma ( T _ { [ 0 , 1 ] } ) )$ belongs to $\mathcal { P } _ { q } ( \mathbb { R } ^ { d } )$ for every $q \geq 1$ . Thus Theorem C.3 is pathwise in T: after conditioning on the clock, the source side does not restrict the choice of p, and the admissible p is governed by the data moment assumption. This does not imply that the clock-marginal source law has all moments; after integrating out T, stable or Student-t clock choices can again produce heavytailed sources with limited or infinite moments. The classical W<sub>2</sub>-statement is recovered when the data law has a finite second moment and the argument is applied pathwise.

## C.5 Proof of Theorem 3.2

Proof of Theorem 3.2. By (3.9) and the source covariance $\Sigma _ { A } ( T _ { [ 0 , 1 ] } ) : = 2 A ( T ) I _ { d }$ , where $A ( T ) : =$ $\textstyle \int _ { 0 } ^ { 1 } T _ { s }$ ds, for every fixed clock path and endpoint $X _ { 1 } ^ { T } = x _ { 1 }$

$$
X _ { t } ^ { T } \mid X _ { 1 } ^ { T } = x _ { 1 } \sim \mathcal { N } \big ( \alpha _ { t } x _ { 1 } , \thinspace 2 \beta _ { t } ^ { 2 } A ( T ) I _ { d } \big ) , \qquad A ( T ) = \int _ { 0 } ^ { 1 } T _ { s } \operatorname { d } s .
$$

Thus the clock-marginal conditional law is a Gaussian scale mixture.

For the deterministic clock $T _ { t } = t ,   A ( T ) = 1 / 2$ , so the covariance above is $\beta _ { t } ^ { 2 } I _ { d }$ . This proves the Gaussian case.

For the stable case, let $\alpha   \in   ( 0 , 2 ) , \rho   =   \alpha / 2$ , and let T be the ρ-stable subordinator in the theorem. With $\begin{array} { r } { A ( T )   =   \int _ { 0 } ^ { 1 } \dot { T _ { s } } \mathrm { d } s } \end{array}$ , the integration-by-parts identity for Lebesgue–Stieltjes integrals gives

$$
A ( T ) = \int _ { 0 } ^ { 1 } ( 1 - s )   \mathrm { d } T _ { s } .
$$

Using the independent increments of the subordinator, for any $\lambda \geq 0$

$$
\mathbb { E } \left[ e ^ { - \lambda A ( T ) } \right] = \operatorname { e x p } \left( - \frac { \rho + 1 } { 2 } \int _ { 0 } ^ { 1 } ( \lambda ( 1 - s ) ) ^ { \rho } \operatorname { d } s \right) = \operatorname { e x p } \left( - \frac { \lambda ^ { \rho } } { 2 } \right) .\tag{C.3}
$$

Therefore, for any $\xi \in \mathbb { R } ^ { d }$

$$
\begin{aligned} { \mathbb { E } \left[ e ^ { i \langle \xi , X _ { t } \rangle } \mid X _ { 1 } = x _ { 1 } \right] } & { { } = \operatorname { e x p } \bigl ( i \alpha _ { t } \langle \xi , x _ { 1 } \rangle \bigr ) \operatorname { \mathbb { E } } _ { T } \left[ \operatorname { e x p } \left( - \beta _ { t } ^ { 2 } A ( T ) \| \xi \| _ { 2 } ^ { 2 } \right) \right] } \\ { } & { { } = \operatorname { e x p } \bigl ( i \alpha _ { t } \langle \xi , x _ { 1 } \rangle \bigr ) \: \operatorname { e x p } \left( - \frac { \beta _ { t } ^ { \alpha } \| \xi \| _ { 2 } ^ { \alpha } } { 2 } \right) . } \\ \end{aligned}\tag{C.4}
$$

This is the characteristic function of a location-shifted isotropic α-stable law with location $\alpha _ { t } x _ { 1 }$ and scale $\beta _ { t }$ , under the normalization used in the main text. The radial tail asymptotics $\mathbb { P } ( \| X _ { t } - \alpha _ { t } x _ { 1 } \| _ { 2 } > r \mid X _ { 1 } = x _ { 1 } ) = \Theta ( r ^ { - \alpha } )$ as $r \to \infty$ then follow from the standard tail behavior of isotropic α-stable laws [40].

For the Student-t case, $T _ { t } = t V _ { \nu }$ gives $A ( T )   =   V _ { \nu } / 2$ , and hence $\Sigma _ { A } ( T _ { [ 0 , 1 ] } )   =   V _ { \nu } I _ { d }$ . Since $V _ { \nu } \sim$ InvGamma $( \nu / 2 , \nu / 2 )$ , marginalizing over $V _ { \nu }$ yields

$$
\begin{aligned} { p _ { X _ { t } | X _ { 1 } = x _ { 1 } } ( x ) } & { { } = \int _ { 0 } ^ { \infty } \frac { 1 } { ( 2 \pi \beta _ { t } ^ { 2 } v ) ^ { d / 2 } } \operatorname { e x p } \left( - \frac { \| x - \alpha _ { t } x _ { 1 } \| _ { 2 } ^ { 2 } } { 2 \beta _ { t } ^ { 2 } v } \right) \frac { ( \nu / 2 ) ^ { \nu / 2 } } { \Gamma ( \nu / 2 ) } v ^ { - \nu / 2 - 1 } e ^ { - \nu / ( 2 v ) } \operatorname { d }  v } \\ { } & { { } = \frac { \Gamma ( ( \nu + d ) / 2 ) } { \Gamma ( \nu / 2 ) ( \nu \pi ) ^ { d / 2 } \beta _ { t } ^ { d } } \left( 1 + \frac { \| x - \alpha _ { t } x _ { 1 } \| _ { 2 } ^ { 2 } } { \nu \beta _ { t } ^ { 2 } } \right) ^ { - ( \nu + d ) / 2 } . } \\ \end{aligned}\tag{C.5}
$$

This is the multivariate Student-t density with location $\alpha _ { t } x _ { 1 }$ , scale $\beta _ { t } ^ { 2 } I _ { d } ,$ and ν degrees of freedom, whose radial tail satisfies $\mathbb { P } ( \| X _ { t } - \alpha _ { t } x _ { 1 } \| _ { 2 } > r \mid X _ { 1 } = x _ { 1 } ) = \Theta ( r ^ { - \nu } )$ as $r \to \infty   [ 4 0 ]$ □

## D Additional Information on Log-Signature

This appendix fixes the signature-feature convention used in Section 3.2. The main paper specializes the clock feature to the truncated logsignature, $\eta _ { T } = \ell _ { m } ( T )$ . For completeness we keep the generic notation $\eta _ { T }$ throughout this appendix and discuss alternative choices (raw signatures, lead–lag transforms, or concatenations with simple summaries). The feature $\eta _ { T }$ has two roles: it conditions the learned vector field $u _ { \theta } ( X _ { t } ^ { T } , t , \eta _ { T } )$ , and, when a clock-dependent trajectory is used, it may also parameterize the interpolation schedules $\alpha _ { t } ^ { T }$ and $\beta _ { t } ^ { T }$ . Throughout this appendix, the feature is a summary of the full realized clock path $T _ { [ 0 , 1 ] }$ , sampled before drawing the clock-conditioned source and before solving the generation ODE.

Let $\mathbf { z } : [ 0 , 1 ] \rightarrow \mathbb { R } ^ { q }$ be a continuous path of bounded variation. Its signature is the tensor series

$$
S ( \mathbf { z } ) = \left( 1 , \int _ { 0 < u _ { 1 } < 1 } \operatorname { d } \mathbf { z } _ { u _ { 1 } } , \int _ { 0 < u _ { 1 } < u _ { 2 } < 1 } \operatorname { d } \mathbf { z } _ { u _ { 1 } } \otimes \operatorname { d } \mathbf { z } _ { u _ { 2 } } , \ldots \right) ,
$$

and its truncation to order $m$ is denoted by $S ^ { ( \leq m ) } ( \mathbf { z } )$ The truncated logsignature is

$$
\operatorname { L o g S i g } ^ { ( \leq m ) } ( \mathbf { z } ) : = \operatorname { l o g } _ { \otimes } \bigl ( S ^ { ( \leq m ) } ( \mathbf { z } ) \bigr ) ,
$$

where $\log _ { \otimes }$ is computed in the truncated tensor algebra. Unlike the raw signature, the logsignature lies in the truncated free Lie algebra and removes many algebraic redundancies among tensor coordinates.

In our application, $q = 2$ and the path is the time-augmented clock $\mathbf { T } _ { s } = ( s , T _ { s } )$ . Since the random clocks considered in the paper may be càdlàg and may have jumps, we do not rely on a canonical signature of the jump path itself. Instead, for a discretization $0 = t _ { 0 } < t _ { 1 } < \cdots <$ $t _ { N } = 1$ , we form the sampled time-augmented path

$$
\left( \mathbf { T } _ { t _ { 0 } } , \mathbf { T } _ { t _ { 1 } } , \ldots , \mathbf { T } _ { t _ { N } } \right) = \left( ( t _ { 0 } , T _ { t _ { 0 } } ) , ( t _ { 1 } , T _ { t _ { 1 } } ) , \ldots , ( t _ { N } , T _ { t _ { N } } ) \right)
$$

and compute signatures after linearly interpolating these sampled points. With this convention,

$$
\phi _ { m } ( T ) : = S ^ { ( \leq m ) } ( \mathbf { T } ^ { \operatorname* { l i n } } )
$$

is the truncated signature feature used in (3.6), where $\mathbf { T } ^ { \mathrm { l i n } }$ denotes the piecewise linear interpolation of the sampled time-augmented clock. A logsignature version of the same feature is

$$
\ell _ { m } ( T ) : = \operatorname { L o g S i g } ^ { ( \leq m ) } ( \mathbf { T } ^ { \operatorname { l i n } } ) .
$$

Thus the model feature $\eta _ { T }$ may be chosen as $\phi _ { m } ( T )$ , as $\ell _ { m } ( T )$ , or as a concatenation of either representation with simple clock summaries such as $T _ { 1 }$ or $\textstyle \int _ { 0 } ^ { 1 } T _ { s } \mathrm { d } s$ When invoking the signature-linear approximation result in Proposition D.1, one should take the raw signature coordinates $\phi _ { m } ( T )$ , because the proposition is stated for linear functionals of signatures. In neural-network conditioning, we often use the logsignature $\ell _ { m } ( T )$ , since it is more compact; using logsignature coordinates in the learned schedules should therefore be understood as a practical finite-dimensional parameterization, not as the literal raw-signature universality statement.

Under the piecewise linear convention, a jump in the sampled clock is represented by a steep linear segment between two consecutive observation times. Other conventions, such as inserting explicit vertical jump segments or using a lead–lag transform, would define different finite-dimensional features. They do not change the flow-matching identities in the main text: after conditioning on $T _ { [ 0 , 1 ] }$ , the path remains Gaussian as in (3.9), and the endpoint-conditioned target remains the affine expression (3.10). The feature $\eta _ { T }$ only summarizes the realized clock environment for the network and, when used, for the schedule parameterization.

The first logsignature level is the increment of the time-augmented path, so it records $( 1 , T _ { 1 } -$ $T _ { 0 } \Big )$ , which is $( 1 , T _ { 1 } )$ under the standing assumption $T _ { 0 } = 0$ . Higher levels encode how clock mass is allocated over physical time. For example, in two dimensions the second Lie level corresponds to the signed area between the physical-time coordinate and the clock coordinate; for monotone clocks this separates paths with the same terminal value $T _ { 1 }$ but different temporal allocations of their increments. This is why low-order signature information can represent path-dependent functionals such as the area-clock quantity $\textstyle \int _ { 0 } ^ { 1 } T _ { s } \mathrm { d } s$ used in Section 3.3.

The dimension reduction from signature to logsignature can be substantial. For a $q -$ dimensional path, the raw truncated signature has $\textstyle 1 + \sum _ { k = 1 } ^ { m } q ^ { k }$ coordinates including the constant coordinate, whereas the nonconstant truncated logsignature has dimension

$$
\sum _ { k = 1 } ^ { m } \ell _ { q } ( k ) , \qquad \ell _ { q } ( k ) : = \frac { 1 } { k } \sum _ { r | k } \mu ( r ) q ^ { k / r } ,
$$

where $\mu$ is the Möbius function. Thus, for the time-augmented clock $( q = 2 )$ and truncation order $m = 3$ , the raw nonconstant signature has dimension $2   +   4   +   8 = 1 4$ , while the logsignature has dimension $2 + 1 + 2 = 5$ This compactness is the main reason that the experiments use truncated logsignature features for $\eta _ { T }$ when conditioning the neural velocity field.

## D.1 Signature-linear schedules

This subsection gives the schedule details that are summarized in Section 3.3. The compactness assumption in Proposition D.1 below is the usual setting for uniform approximation. For heavytailed clocks, which need not live on a compact path set globally, the proposition should be read either on compact truncations of the clock space, on high-probability compact subsets, or after applying the feature normalizations used in training. The time augmentation is important: it records the order in which clock mass is accumulated, so path functionals such as $\textstyle \int _ { 0 } ^ { 1 } T _ { s } \mathrm { d } s$ can be represented by low-order signature information.

Proposition D.1 (Signature-linear approximation of clock functionals). Let K be a compact set of time-augmented, piecewise linear clock paths $\mathbf { T }   =   ( s , T _ { s } ) _ { s \in [ 0 , 1 ] }$ on which the signature separates paths up to tree-like equivalence. Let $F : [ 0 , 1 ] \times \mathcal { K } \rightarrow$ R be continuous. Then for every $\varepsilon > 0$ , there exist a truncation level m and a continuous coefficient curve $c : [ 0 , 1 ] \rightarrow \mathbb { R } ^ { D _ { m } }$ such that

$$
\operatorname* { s u p } _ { t \in [ 0 , 1 ] } \operatorname* { s u p } _ { T \in \mathcal { K } } | F ( t , T ) - \langle c ( t ) , \phi _ { m } ( T ) \rangle | < \varepsilon .\tag{D.1}
$$

In particular, clock-dependent schedule functionals such as $T \mapsto \alpha _ { t } ( T )$ and $T \mapsto \beta _ { t } ( T )$ can be represented, up to arbitrary uniform accuracy on compact clock families, by linear functionals of a sufficiently high-order truncated signature:

$$
\alpha _ { t } ( T ) \approx \langle a ( t ) , \phi _ { m } ( T ) \rangle , \qquad \beta _ { t } ( T ) \approx \langle b ( t ) , \phi _ { m } ( T ) \rangle .\tag{D.2}
$$

The proposition motivates representing clock-dependent interpolation coefficients by signaturelinear functions. A direct form is

$$
\alpha _ { t } ^ { T , m } = \langle a ( t ) , \phi _ { m } ( T ) \rangle , \qquad \beta _ { t } ^ { T , m } = \langle b ( t ) , \phi _ { m } ( T ) \rangle ,\tag{D.3}
$$

where $a ( t ) , b ( t )   \in   \mathbb { R } ^ { D _ { m } }$ are coefficient curves. If these curves are absolutely continuous in $t ,$ then for a fixed realized clock path the physical-time derivatives are explicit:

$$
\frac { \mathrm { d } \alpha _ { t } ^ { T , m } } { \mathrm { d } t } = \left\langle \frac { \mathrm { d } a ( t ) } { \mathrm { d } t } , \phi _ { m } ( T ) \right\rangle , \qquad \frac { \mathrm { d } \beta _ { t } ^ { T , m } } { \mathrm { d } t } = \left\langle \frac { \mathrm { d } b ( t ) } { \mathrm { d } t } , \phi _ { m } ( T ) \right\rangle .\tag{D.4}
$$

Thus the flow-matching target differentiates the scalar-time coefficient curves, not the clock path itself.

The direct form (D.3) does not automatically enforce the endpoint constraints $\alpha _ { 0 } ^ { T } = 0 , \; \beta _ { 0 } ^ { T } =$ $1 , \; \alpha _ { 1 } ^ { T } = 1 , \; \beta _ { 1 } ^ { T } = 0 , \; \beta _ { t } ^ { T } > 0 \; \mathrm { f o r } \; t \in [ 0 , 1 )$ . A boundary-corrected near-linear schedule is obtained as follows. Let $\lambda : [ 0 , 1 ] \rightarrow$ R be absolutely continuous with $\lambda _ { 0 } = 0$ , and set

$$
A _ { t } ( T ) : = \langle a ( t ) , \eta _ { T } \rangle , \qquad B _ { t } ( T ) : = \langle b ( t ) , \eta _ { T } \rangle .\tag{D.5}
$$

Then define

$$
\alpha _ { t } ^ { T } = t + \lambda _ { t } ( 1 - t ) A _ { t } ( T ) , \qquad \beta _ { t } ^ { T } = 1 - t + \lambda _ { t } ( 1 - t ) B _ { t } ( T ) = ( 1 - t ) \big ( 1 + \lambda _ { t } B _ { t } ( T ) \big ) .\tag{D.6}
$$

The endpoint constraints are automatic:

$$
\alpha _ { 0 } ^ { T } = 0 , \quad \alpha _ { 1 } ^ { T } = 1 , \quad \beta _ { 0 } ^ { T } = 1 , \quad \beta _ { 1 } ^ { T } = 0 .\tag{D.7}
$$

The path is admissible whenever

$$
1 + \lambda _ { t } B _ { t } ( T ) > 0 , \qquad t \in [ 0 , 1 ) .\tag{D.8}
$$

Writing

$$
\frac { \mathrm { d } A _ { t } ( T ) } { \mathrm { d } t } = \left\langle \frac { \mathrm { d } a ( t ) } { \mathrm { d } t } , \eta _ { T } \right\rangle , \qquad \frac { \mathrm { d } B _ { t } ( T ) } { \mathrm { d } t } = \left\langle \frac { \mathrm { d } b ( t ) } { \mathrm { d } t } , \eta _ { T } \right\rangle ,
$$

the required derivatives are

$$
\frac { \mathrm { d } \alpha _ { t } ^ { T } } { \mathrm { d } t } = 1 + \left( \frac { \mathrm { d } \lambda _ { t } } { \mathrm { d } t } ( 1 - t ) - \lambda _ { t } \right) A _ { t } ( T ) + \lambda _ { t } ( 1 - t ) \frac { \mathrm { d } A _ { t } ( T ) } { \mathrm { d } t } ,\tag{D.9}
$$

$$
\frac { \mathrm { d } \beta _ { t } ^ { T } } { \mathrm { d } t } = - \big ( 1 + \lambda _ { t } B _ { t } ( T ) \big ) + ( 1 - t ) \left( \frac { \mathrm { d } \lambda _ { t } } { \mathrm { d } t } B _ { t } ( T ) + \lambda _ { t } \frac { \mathrm { d } B _ { t } ( T ) } { \mathrm { d } t } \right) ,\tag{D.10}
$$

$$
\frac { \frac { \mathrm { d } \beta _ { t } ^ { T } } { \mathrm { d } t } } { \beta _ { t } ^ { T } } = - \frac { 1 } { 1 - t } + \frac { \frac { \mathrm { d } \lambda _ { t } } { \mathrm { d } t } B _ { t } ( T ) + \lambda _ { t } \frac { \mathrm { d } B _ { t } ( T ) } { \mathrm { d } t } } { 1 + \lambda _ { t } B _ { t } ( T ) } .\tag{D.11}
$$

The singularity at $t \; = \; 1$ is the same terminal singularity present in the straight-line flowmatching target and is irrelevant for the time-integrated objective, where $t = 1$ is not sampled.

A symmetric special case uses a single clock-dependent time warp. Let

$$
C _ { t } ( T ) : = \langle c ( t ) , \eta _ { T } \rangle , \qquad \gamma _ { t } ^ { T } : = t + \lambda _ { t } ( 1 - t ) C _ { t } ( T ) ,\tag{D.12}
$$

and set

$$
\alpha _ { t } ^ { T } = \gamma _ { t } ^ { T } , \qquad \beta _ { t } ^ { T } = 1 - \gamma _ { t } ^ { T } = ( 1 - t ) \big ( 1 - \lambda _ { t } C _ { t } ( T ) \big ) .\tag{D.13}
$$

This preserves the straight-line form $X _ { t } ^ { T } = \gamma _ { t } ^ { T } X _ { 1 } ^ { T } { + } ( 1 { - } \gamma _ { t } ^ { T } ) X _ { 0 } ^ { T }$ , while allowing the realized clock path to accelerate or decelerate the interpolation. The endpoint-conditioned target simplifies to

$$
v _ { t } ^ { T } ( x \mid x _ { 1 } ) = \frac { \frac { \operatorname { d } \gamma _ { t } ^ { T } } { \operatorname { d } t } } { 1 - \gamma _ { t } ^ { T } } ( x _ { 1 } - x ) , \qquad t \in [ 0 , 1 ) .\tag{D.14}
$$

## D.2 VE-type signature-linear schedule

For the clock-aware trajectory ablation, we use a variance-exploding (VE)-type affine path written in the signature-linear form (D.3). This is a deterministic affine flow path inspired by VE noise schedules, not an additional stochastic SDE. Since all clocks in this experiment satisfy $T _ { 1 }   >   0$ , define the normalized clock $\bar { T } _ { s } : = T _ { s } / T _ { 1 }$ and the normalized time-augmented path $\bar { \mathbf { T } } _ { s } = ( s , \bar { T } _ { s } )$ . Let $\phi _ { m } ( \bar { T } )$ denote the raw truncated signature of $\bar { \bf T } ,$ For $m \geq 2$ , let $e _ { \mathrm { c t } }$ and $e _ { \mathrm { t c } }$ be the unit vectors selecting the level-two signature coordinates with words $( \mathsf { c } , \mathsf { t } )$ and $( \mathtt { t } , \mathtt { c } )$ where t denotes physical time and c denotes the normalized clock coordinate. Then

$$
\left\langle e _ { \mathtt { c t } } , \phi _ { m } ( \bar { T } ) \right\rangle = \int _ { 0 < u < v < 1 } \operatorname { d } \bar { T } _ { u } \operatorname { d } v = \int _ { 0 } ^ { 1 } \bar { T } _ { u } \operatorname { d } u ,\tag{D.15}
$$

$$
\left\langle e _ { \mathtt { t c } } , \phi _ { m } ( \bar { T } ) \right\rangle = \int _ { 0 < u < v < 1 } \operatorname { d }  u \operatorname { d }  \bar { T } _ { v } = 1 - \int _ { 0 } ^ { 1 } \bar { T } _ { v } \operatorname { d }  v .\tag{D.16}
$$

Thus the signed clock-shape score

$$
R _ { m } ( T ) : = \left\langle r _ { m } , \phi _ { m } ( \bar { T } ) \right\rangle , \qquad r _ { m } : = e _ { \mathtt { c t } } - e _ { \mathtt { t c } } ,\tag{D.17}
$$

satisfies

$$
R _ { m } ( T ) = 2 \int _ { 0 } ^ { 1 } \bar { T } _ { s }   \mathrm { d } s - 1 .\tag{D.18}
$$

It is zero for a linear normalized clock, positive when clock mass accumulates early, negative when it accumulates late, and bounded by $[ - 1 , 1 ]$ for nondecreasing normalized clocks.

We use the normalized linear VE decay $\sigma _ { \mathrm { V E } } ( t ) = 1   -   t$ and introduce independent signaturelinear clock-shape corrections:

$$
\alpha _ { t } ^ { T , m } = t + \lambda _ { \alpha } t ( 1 - t ) R _ { m } ( T ) , \qquad \beta _ { t } ^ { T , m } = ( 1 - t ) \big ( 1 + \lambda _ { \beta } t R _ { m } ( T ) \big ) .\tag{D.19}
$$

Equivalently, with $e _ { \emptyset }$ denoting the constant signature coordinate,

$$
a _ { \mathrm { V E } } ( t ) = t e _ { \emptyset } + \lambda _ { \alpha } t ( 1 - t ) r _ { m } ,\tag{D.20}
$$

$$
b _ { \mathrm { V E } } ( t ) = ( 1 - t ) e _ { \emptyset } + \lambda _ { \beta } t ( 1 - t ) r _ { m } ,\tag{D.21}
$$

so that

$$
\alpha _ { t } ^ { T , m } = \left\langle a _ { \operatorname { V E } } ( t ) , \phi _ { m } ( \bar { T } ) \right\rangle , \qquad \beta _ { t } ^ { T , m } = \left\langle b _ { \operatorname { V E } } ( t ) , \phi _ { m } ( \bar { T } ) \right\rangle .\tag{D.22}
$$

In the experiments we use $\lambda _ { \alpha } = \lambda _ { \beta } = 1 / 4$ . More generally, since $| R _ { m } ( T ) | \leq 1$ , any $| \lambda _ { \beta } | < 1$ gives $\beta _ { t } ^ { T , m } \geq ( 1 - t ) ( 1 - | \lambda _ { \beta } | ) > 0$ for $t < 1$ , so the affine path is admissible.

Writing $R _ { m } = R _ { m } ( T )$ , the derivatives are

$$
\frac { \operatorname { d }  \alpha _ { t } ^ { T , m } } { \operatorname { d }  t } = 1 + \lambda _ { \alpha } ( 1 - 2 t ) R _ { m } , \qquad \frac { \operatorname { d }  \beta _ { t } ^ { T , m } } { \operatorname { d }  t } = - 1 + \lambda _ { \beta } ( 1 - 2 t ) R _ { m } ,\tag{D.23}
$$

and hence

$$
L _ { t } ^ { T , m } : = \frac { \frac { \mathrm { d } \beta _ { t } ^ { T , m } } { \mathrm { d } t } } { \beta _ { t } ^ { T , m } } = \frac { - 1 + \lambda _ { \beta } ( 1 - 2 t ) R _ { m } } { ( 1 - t ) \big ( 1 + \lambda _ { \beta } t R _ { m } \big ) } .\tag{D.24}
$$

Substituting these quantities into (3.10) gives

$$
\begin{aligned} { v _ { t } ^ { T , m } ( x \mid x _ { 1 } ) } & { { } = L _ { t } ^ { T , m } x + \left( \frac { \operatorname { d } \alpha _ { t } ^ { T , m } } { \operatorname { d } t } - L _ { t } ^ { T , m } \alpha _ { t } ^ { T , m } \right) x _ { 1 } } \\ { } & { { } = L _ { t } ^ { T , m } x + \left[ 1 + \lambda _ { \alpha } ( 1 - 2 t ) R _ { m } - L _ { t } ^ { T , m } \big ( t + \lambda _ { \alpha } t ( 1 - t ) R _ { m } \big ) \right] x _ { 1 } , \qquad t \in [ 0 , 1 ) . } \\ \end{aligned}\tag{D.25}
$$

When $\lambda _ { \alpha } = \lambda _ { \beta } = 0$ , this reduces to the linear VE path $\alpha _ { t } = t ,   \beta _ { t } = 1 - t$ . The one-warp path is recovered only in the special symmetric case $\lambda _ { \beta }   =   - \lambda _ { \alpha } ;$ the ablation above uses the more general affine form $X _ { t } ^ { T } = \alpha _ { t } ^ { T , m } X _ { 1 } ^ { T } + \beta _ { t } ^ { T , m } X _ { 0 } ^ { T }$

## E Experimental Setup

This section documents the full configuration shared across all reported HTFM and baseline runs. Unless explicitly noted, any HTFM clock variant (Gaussian, α-stable, Student-t) uses the same backbone and optimizer for a given dataset; the only differences are the random-clock law and the optional path-feature conditioning. All experiments are implemented in PyTorch.

## E.1 Dataset

We use three benchmarks at increasing scale.

2D imbalanced α-stable mixture. A 9-component isotropic α-stable mixture in $\mathbb { R } ^ { 2 }$ . Components sit on a uniformly spaced 3×3 grid with spacing 2.0, each component is a 2-D isotropic α-stable variable with scale 0.1, and the mixture weights are:

{0.18, 0.08, 0.14, 0.06, 0.09, 0.10, 0.16, 0.07, 0.12} (range 0.06–0.18). We sweep the per-component stability index $\alpha _ { D }   \in   \{ 1 . 5 , 1 . 8 \}$ and draw 32,000 training samples per setting; an additional 24,000-sample reference set is held out for evaluation.

CIFAR10-LT. The long-tailed CIFAR-10 split [6] of the original CIFAR-10 train set [26]. With imbalance ratio $\rho   =   0 . 0 1$ , head count 5000, and 10 classes, the per-class counts follow a geometric schedule and total ≈ 12,406 training images at $3 2   \times   3 2$ . A deterministic subset is precomputed and reused across all runs to keep the baselines identical at the dataset level. Random horizontal flips are the only augmentation.

HRRR VIL. Vertically Integrated Liquid (VIL) hourly analyses from the High-Resolution Rapid Refresh weather system [5], cropped to a 128×128 window over the Central US following the protocol of [36]. Train/test split mirrors theirs: years {2019, 2020} for training (≈ 17,400 valid hourly fields after dropping NaN slots) and year {2021} for test (≈ 8,700). Per-channel z-score statistics are computed on the training years and applied to both splits.

## E.2 Baselines

We compare HTFM against four heavy-tailed generative baselines, each run under the same backbone and training budget as HTFM (see Sections E.4 and E.5):

• LIM [45, 39]: Lévy-Itô stochastic differential equation with α-stable driving noise; trained with a fractional-score regression loss and sampled with the model’s α-stable reverse SDE solver at reverse-step budget 1000.

• DLPM [42]: discrete-time α-stable analogue of DDPM; uses 4000 training-time reverse steps with the Gaussian scale-mixture augmentation, sampling via its native stochastic predictor.

• DLIM [42]: deterministic α-stable sampler sharing the DLPM predictor backbone; We set η=0 for deterministic generation.

• t-Flow [36]: heavy-tailed flow with a finite-variance Student-t source; reported only on the Student-t parameter range $p _ { \nu } > 2$ where its construction is well-defined.

## E.3 Evaluation

Each benchmark uses the standard tail-aware metric for its scale.

2D mixture. We use the precision–recall $f _ { 1 } ^ { \mathrm { p r } }$ score of [42]. Let $\mathcal { X } _ { \mathrm { r e f } }   =   \{ x _ { i } \} _ { i = 1 } ^ { N }$ and $\mathcal { X } _ { \mathrm { g e n } } =$ $\{ y _ { j } \} _ { j = 1 } ^ { N }$ be the reference and generated sample sets $\left( N = 2 4 { \mathrm { , } } 0 0 0 { \mathrm { ~ h e r e } } \right)$ . For a set $\mathcal { X }$ and a point $z ,$ write $r _ { k } ( z ; \mathcal { X } )$ for the distance from z to its k-th nearest neighbor in $\mathcal { X } ,$ and define the k-NN manifold

$$
\mathcal { M } _ { k } ( \mathcal { X } ) \; = \; \bigcup _ { z \in \mathcal { X } } B \big ( z ,   r _ { k } ( z ; \mathcal { X } ) \big ) ,
$$

i.e. the union of ℓ<sub>2</sub>-balls around each sample with radius given by its own k-th nearest-neighbor distance. The precision and recall relative to this support estimate are

$$
\mathrm { P } \; = \; \frac { 1 } { | \mathcal { X } _ { \mathrm { g e n } } | } \sum _ { y \in \mathcal { X } _ { \mathrm { g e n } } } \mathbf { 1 } \big [ y \in \mathcal { M } _ { k } ( \mathcal { X } _ { \mathrm { r e f } } ) \big ] , \qquad \mathrm { R } \; = \; \frac { 1 } { | \mathcal { X } _ { \mathrm { r e f } } | } \sum _ { x \in \mathcal { X } _ { \mathrm { r e f } } } \mathbf { 1 } \big [ x \in \mathcal { M } _ { k } ( \mathcal { X } _ { \mathrm { g e n } } ) \big ] ,
$$

and the score is their harmonic mean

$$
f _ { 1 } ^ { \mathrm { p r } } \; = \; \frac { 2   \mathrm { P   R } } { \mathrm { P } + \mathrm { R } }   .
$$

Higher is better. We use k = 10 throughout.

CIFAR10-LT. We report Fréchet Inception Distance (FID) [16], the standard image-generation metric. Each 32×32 image (real and generated) is passed through a pre-trained Inception-V3 network and embedded as a 2048-dimensional feature vector at the final average-pooling layer. Letting $\left( \mu _ { \mathrm { d a t a } } , \Sigma _ { \mathrm { d a t a } } \right)$ and $( \mu _ { \mathrm { g e n } } , \Sigma _ { \mathrm { g e n } } )$ be the empirical mean and covariance of the two feature sets, FID is the squared 2-Wasserstein distance between the two fitted Gaussians,

$$
\mathrm { F I D } \; = \; \| \mu _ { \mathrm { d a t a } } - \mu _ { \mathrm { g e n } } \| _ { 2 } ^ { 2 } \; + \; \mathrm { T r } \big ( \Sigma _ { \mathrm { d a t a } } + \Sigma _ { \mathrm { g e n } } - 2 ( \Sigma _ { \mathrm { d a t a } } \Sigma _ { \mathrm { g e n } } ) ^ { 1 / 2 } \big ) .\tag{E.1}
$$

The reference set is the full long-tail train split (12,406 images at 32×32); the generated set is 12,406 images sampled from the EMA-averaged model copy at the listed NFE budget. Lower is better.

HRRR VIL. Following [36], we report three one-dimensional tail statistics aligned to the operational interest in HRRR extremes. We generate 20,000 samples from each model, flatten them together with the ≈ 8,760 test fields into 1-D intensity samples, and compute the metrics below. Lower is better for all three.

Kurtosis Ratio (KR). Sample kurtosis is the (normalized) fourth-order moment, characterizing how heavy the distribution’s tails are relative to the central mass. Let $k _ { \mathrm { d a t a } }$ and $k _ { \mathrm { s i m } }$ denote the empirical kurtosis of the reference and generated samples. The kurtosis ratio is

$$
\begin{array} { r } { \mathrm { K R } \; = \; \Big | 1 - \frac { k _ { \mathrm { s i m } } } { k _ { \mathrm { d a t a } } } \Big | . } \end{array}\tag{E.2}
$$

Skewness Ratio (SR). Sample skewness is the (normalized) third-order moment, characterizing the asymmetry of a tailed distribution. With $s _ { \mathrm { d a t a } } , s _ { \mathrm { s i m } }$ the empirical skewness on reference and generated,

$$
\begin{array} { r } { \mathrm { S R } \; = \; \Big | 1 - \frac { s _ { \mathrm { s i m } } } { s _ { \mathrm { d a t a } } } \Big | . } \end{array}\tag{E.3}
$$

Tail Kolmogorov–Smirnov (KS). The two-sample KS statistic [34] measures the supnorm distance between two empirical CDFs. For heavy-tailed distributions we evaluate it on the tails to focus the metric on the rare-extreme regime that both KR and SR weight only indirectly. We retain generated and reference samples lying above the 99.9-th percentile (right tail) or below the 0.1-th percentile (left tail), compute the two-sample KS statistic per side, and average over the two sides for an overall score. For the VIL channel the underlying distribution has no left tail, so we report the right-tail KS statistic only.

## E.4 Network Architecture

2D mixture. A small MLP with 4 residual blocks of width 64, SiLU activations, GroupNorm, and a learnable time embedding of size 32. The same backbone is shared across HTFM and the FM baselines.

CIFAR10-LT. The DDPM-style U-Net of [18]: 128 base channels, channel multipliers (1, 2, 2, 2), two residual blocks per scale, 4 attention heads, self-attention at resolution 16, dropout 0. The same U-Net is used by HTFM, LIM, DLPM, DLIM, and t-Flow so that any FID difference reflects the noising/clock formulation rather than backbone capacity. For HTFM, the U-Net is additionally equipped with the path-feature conditioning module described below.

HRRR VIL. The NCSN++ backbone of [43] on 128×128 single-channel inputs, with base channels 32, channel multipliers (1, 2, 2, 4, 4), four residual blocks per scale, 4 attention heads, self-attention at resolution 16, FIR (1, 3, 3, 1) up/down-sampling, swish nonlinearities, Group-Norm, and BigGAN-style residual blocks. Sigma range [0.01, 50] on 1000 noise scales when used with score-based baselines.

Path-feature conditioning (HTFM-specific). HTFM’s velocity network conditions on a clock-derived path feature $\phi$ that summarizes the realized clock trajectory of each sample. The feature source depends on the random clock:

• Student-t clock $T _ { t } { = } t V _ { \nu } ,   V _ { \nu } \sim \mathrm { I n v G a m m a } ( \nu / 2 , \nu / 2 )$ . The path is fully determined by the single scalar $V _ { \nu } ,$ so we take $\phi { = } \log V _ { \nu } \in \mathbb { R } ( d _ { \phi } { = } 1 )$ ; no signature is needed.

• α-stable subordinator clock. We discretize the time-augmented path $\{ ( t _ { i } , T _ { t _ { i } } ) \} _ { i = 0 } ^ { N }$ on a fixed N=200 grid, standardize each of the two channels along time, and take its truncated logsignature of order m (default m=1, i.e. $\phi \; \in \; \mathbb { R } ^ { 2 }$ collecting the increments of the two channels). The construction matches Section 3.2.

• Deterministic clock $$T _ { t } { = } t$ (HTFM-G, $p { = } \infty )$$ . No path feature; the conditioning module is omitted entirely and the network reduces to a standard time-conditioned velocity field.

The raw feature $\phi   \in   \mathbb { R } ^ { d _ { \phi } }$ is mapped through a shared two-layer MLP $\phi _ { \mathrm { p a t h } } \colon \mathbb { R } ^ { d _ { \phi } }   \to   \mathbb { R } ^ { 1 2 8 }$ with SiLU activations, dropout 0, and an internal hidden width of 128. The 128-dimensional path embedding is injected into the velocity network at every residual block by concatenation with the time embedding. In the original block the time embedding $t _ { \mathrm { e m b } } \in \mathbb { R } ^ { d _ { t } }$ is mapped to a per-channel scale/shift via a linear $W _ { t }   \in   \mathbb { R } ^ { C _ { \mathrm { o u t } } \times d _ { t } }$ ; with path conditioning this is replaced by a wider linear $\dot { W } _ { t , \phi } \in \mathbb { R } ^ { C _ { \mathrm { o u t } } \times ( d _ { t } + 1 2 8 ) }$ acting on the concatenation $\left[ t _ { \mathrm { e m b } } \right\| \phi _ { \mathrm { p a t h } } ]$ The same concatenation-at-every-block scheme is used identically by the DDPM U-Net (CIFAR10-LT), the NCSN++ U-Net (HRRR VIL), and the residual-MLP backbone (2D mixture); this keeps the comparison against LIM/DLPM/DLIM/t-Flow clean, since their backbones have no analogous trajectory-summary input and therefore see only the time embedding.

For completeness, our implementation also supports a zero-initialized FiLM modulation interface that produces a per-channel (scale, shift) from $\phi _ { \mathrm { p a t h } }$ and applies it at the middle block. All HTFM rows reported in the paper use only the concatenation interface; FiLM is left disabled.

## E.5 Training

All runs use AdamW with default $\beta ^ { \flat } \mathbf { s }$ . Per-dataset hyperparameters are listed below.

2D mixture. Learning rate $5   \times   1 0 ^ { - 3 }$ , batch size 1024, EMA decay 0.99, total number of epochs 100.

CIFAR10-LT. Learning rate $2   \times   1 0 ^ { - 4 }$ with 500 warmup steps and a step-LR schedule (decay factor 0.99 every 1000 steps); batch size 100; EMA decay 0.9999 used for evaluation; gradient clipping at $\ell _ { 2 }$ norm 1.0. Models are trained for 2000 epochs.

HRRR VIL. Learning rate $1 0 ^ { - 4 }$ with 1000 warmup steps and no LR decay; weight decay 0; batch size 128; EMA decay 0.9999; gradient clipping at 5.0. Models are trained for 1500 epochs.

HTFM-specific knobs. For HTFM the random clock is one of: deterministic $T _ { t } = t$ (Gaussian limit, HTFM-G), an α-stable subordinator with decay degree $p _ { \alpha }   \in   \{ 1 . 6 , 1 . 7 , 1 . 8 , 1 . 9 \}$ on CIFAR10-LT and $p _ { \alpha }   \in   \{ 1 . 6 , 1 . 7 , 1 . 8 \}$ on HRRR, or a Student-t random-slope clock $T _ { t } = t V _ { \nu }$ $V _ { \nu } \sim \operatorname { I n v G a m m a } ( \nu / 2 , \nu / 2 )$ , with decay degree $p _ { \nu } \in \{ 1 . 7 , 2 . 0 , 3 . 0 \}$ on CIFAR10-LT and HRRR (extended to $p _ { \nu }   =   1 . 5$ on the 2D mixture where a degenerate variance is acceptable). The training loss is the clock-conditioned $L ^ { 2 }$ flow-matching objective with velocity prediction.

## E.6 Sampling

All HTFM and FM-based variants integrate the learned velocity field with a fixed-step ODE solver; LIM, DLPM, and DLIM use their respective (stochastic) reverse processes.

2D mixture. Deterministic Euler ODE solver; 24,000 samples generated per setting and compared to a held-out 24,000-sample reference set.

CIFAR10-LT. Deterministic Euler ODE solver for HTFM and the baselines. DLPM uses its native predictor; DLIM uses the deterministic $( \eta { = } 0 )$ variant. Higher-order solvers are reported only in the solver ablation (Appendix F.3). Unless otherwise stated, all FID results use the final EMA checkpoint after the fixed training budget.

HRRR VIL. Heun’s second-order ODE solver at 25 reverse steps (NFE = 50 per sample), following [36]. Tail statistics are evaluated on 20,000 generated samples.

## E.7 Compute Resources

All experiments were conducted on a mix of NVIDIA L40S (48GB) and A100 (80GB) GPUs. CIFAR10-LT runs use up to 8 L40S GPUs in parallel, while HRRR VIL runs use A100 80G GPUs to accommodate the larger 128 × 128 single-channel inputs and the NCSN++ backbone. The total training budget is fixed by the per-dataset epoch counts reported in Appendix E.5 (100 epochs for the 2D mixture, 2000 epochs for CIFAR10-LT, and 1500 epochs for HRRR VIL). Sampling cost is dominated by the listed NFE budgets and the ODE/SDE solver choices in Appendix E.6.

## F Ablation Studies

Unless otherwise stated, ablations are conducted on CIFAR10-LT because it exposes both global generation quality and tail-class coverage while remaining more economical than the HRRR sweep. The same protocol can be repeated on 2D toy distributions for visualization and on HRRR for the final robustness check.

## F.1 Effect of Flow Type

We next ablate the interpolation schedule itself, holding the random clock and the source covariance fixed. We compare two flow types implemented in our codebase: (i) the standard straight-line interpolation $\widehat { X _ { t } ^ { T } } = t X _ { 1 } +$ $( 1 - t ) X _ { 0 } ^ { T }$ , which ignores the realized clock and moves linearly in physical time $t ;$ and (ii) a signature-linear VE schedule whose interpolation coefficients are convex combinations parameterized by truncated logsignature features of the clock path, with mixing weights $\lambda _ { \alpha } , \lambda _ { \beta }$ controlling how aggressively the schedule deviates from straight line. Comparing these two schedules under a matched signature feature isolates the value of clock-aware versus clock-blind interpolation. We run this Table 4: Flow-type ablation on CIFAR10-LT under HTFM-α at $p _ { \alpha } ~ = ~ 1 . 7$ We compare two clock-conditioned interpolation schedules in FID performance: the clock-blind straight line and a signature-linear VE schedule whose mixing weights depend on log-signature features of the realized clock path. Columns vary the signature order provided to the velocity network. Each cell reports the FID at sampling NFE= 100 using the Euler ODE solver.

| Flow type | Level 0 | Level 1 | Level 2 |
| --- | --- | --- | --- |
| Straight line | 16.65 | 16.10 | 16.46 |
| Signature-linear VE | 16.43 | 16.19 | 16.71 |

ablation on the HTFM-α family at $p _ { \alpha } = 1 . 7$ as a representative slice of the heavy-tailed regime.

## F.2 Effect of Number of Function Evaluations (NFE)

We next vary the number of function evaluations (NFE) used by the sampler, holding training fixed and changing only the sampling budget. This ablation measures each method’s quality– cost tradeoff: Figure 2 plots FID against NFE for HTFM-α, DLPM, and DLIM at three decay degrees $p _ { \alpha } \in \{ 1 . 6 , 1 . 7 , 1 . 8 \}$

Three trends are visible across all three panels. (i) HTFM-α dominates at low NFE. The red curve sits well below both baselines from the smallest sampling budget, and the gap to DLPM is largest precisely where compute is scarcest – consistent with HTFM inheriting the low-NFE sample efficiency of flow matching rather than the slow burn-in of α-stable diffusion. (ii) DLPM closes the gap only at high NFE. The blue curve falls steeply with more solver steps and crosses or matches HTFM-α near the right edge of the budget range, indicating that the two methods become broadly comparable at the asymptotic-quality end of the curve. The crossover happens later for heavier tails (smaller $\left| p _ { \alpha } \right\rangle$ , where the sampler has more high-frequency content to integrate through. (iii) DLIM plateaus. The green curve flattens early and stays above both other methods for the rest of the range, so its deterministic sampler does not scale further with extra NFE on this benchmark. Together these curves give the same message as the main-text CIFAR10-LT comparison: HTFM-α matches the asymptotic quality of the strongest α-stable diffusion baseline while strictly dominating it under tight NFE budgets.

![](images/page_36_chart_0.jpg)

Figure 2: NFE-vs-FID curves on CIFAR10-LT. One panel per decay degree $p _ { \alpha } \in \{ 1 . 6 , 1 . 7 , 1 . 8 \}$ lines compare HTFM-α (ours) with the DLPM and DLIM baselines. Lower FID is better.

| Solver | NFE = 20 | NFE = 50 | NFE = 100 |
| --- | --- | --- | --- |
| Euler (1st order) | 20.80 | 17.92 | 16.31 |
| Heun (2nd order) | 18.55 | 17.44 | 15.87 |
| Midpoint (2nd order) | 17.82 | 16.51 | 15.81 |
| AB2 (2nd order, multi-step) | 18.02 | 16.47 | 15.82 |

Table 5: ODE-solver ablation on CIFAR10-LT under HTFM-α at $p _ { \alpha } = 1 . 7$ . Each cell reports FID (12,406 generated vs 12,406 reference, EMA, lower is better) at the listed total NFE budget; for the higher-order solvers the number of integration steps is ⌊NFE/NFE-per-step⌋. Bold indicates per-column best.

## F.3 Effect of ODE Solver

This ablation compares the integration scheme used during sampling, holding the trained model fixed and varying only the solver and the matched NFE budget. We compare four fixed-step ODE solvers implemented in our codebase: explicit Euler (1st order), Heun and midpoint (2ndorder single-step Runge–Kutta), and Adams–Bashforth AB2 (2nd-order multi-step). Higherorder solvers reduce the per-step discretization error of the velocity integration, but each step costs more network evaluations: a step of Heun/midpoint/AB2 costs 2 NFE. At a matched total NFE budget the higher-order solvers therefore take fewer integration steps, so the ablation captures the per-NFE quality–accuracy tradeoff rather than a per-step comparison. We report HTFM-α at $p _ { \alpha } = 1 . 7$ as a representative slice.

## G Visualizations

This section collects qualitative visualizations that complement the quantitative results in the main text.

## G.1 2D toy distributions: clock-degree sweep

Figure 3 compares HTFM-α samples generated under clocks of different decay degrees (rows: $p = \infty ,   p _ { \alpha } = 1 . 8 ,   p _ { \alpha } = 1 . 5 )$ against ground-truth samples (top row) across five 2D toy targets (columns: checkerboard, two moons, swiss roll, rings, olympic rings). The same backbone, training schedule, and NFE budget are used for every cell; only the random-clock law is swept.

![](images/page_37_image_2.jpg)

Figure 3: HTFM-α samples on five 2D toy distributions (checkerboard, two moons, swiss roll, rings, olympic rings) under decay exponents $p   \in   \{ \infty , 1 . 8 , 1 . 5 \}$ (α in the figure denotes the α-stable stability index of the random clock; the top row is ground truth). Same backbone, training, and NFE across cells.

## G.2 2D SαS mixture: baseline comparison at NFE=20

Figure 4 compares HTFM against DLPM and DLIM on the 2D imbalanced α-stable mixture at NFE=20, on two stability indices $\alpha _ { d a t a } \in \{ 1 . 5 , 1 . 8 \}$ (rows). Each panel overlays generated samples (blue) on the corresponding real data (orange in the leftmost column). HTFM reproduces the imbalanced grid pattern more cleanly.

## G.3 CIFAR10-LT: generated samples

Figure 5 shows generated 32×32 samples from HTFM-α on CIFAR10-LT, organised so that each column collects samples from a single CIFAR-10 class.

![](images/page_38_image_0.jpg)

Figure 4: Generated samples on the 2D imbalanced α-stable mixture at $\mathrm { N F E { = } 2 0 . }$ Rows: $\alpha _ { d a t a }   =   1 . 8$ (top), $\alpha _ { d a t a }   =   1 . 5$ (bottom). Columns: real data, HTFM, DLPM, DLIM. $W _ { 1 }$ distances to the real data are reported below each generated panel.

![](images/page_39_image_0.jpg)

Figure 5: CIFAR10-LT generated samples from HTFM-α. Each column corresponds to one CIFAR-10 class; from left to right: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. This is also the CIFAR10-LT head-to-tail order, i.e. per-class training-sample counts decrease from the leftmost to the rightmost column. Sample fidelity broadly tracks the perclass training-set size: the head classes airplane and automobile (leftmost two columns) produce the sharpest, most coherent images, while progressively rarer classes (rightward) exhibit more artefacts and weaker class identity.