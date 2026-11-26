# The Neural Race Model

**Omar Ghezzi** University of Milan omar.ghezzi@unimi.it

**Alessandro D’Amelio** University of Milan alessandro.damelio@unimi.it

**Vittorio Cuculo** University of Modena and Reggio Emilia vittorio.cuculo@unimore.it

**Rita Cucchiara** University of Modena and Reggio Emilia rita.cucchiara@unimore.it

**Giuseppe Boccignone** University of Milan giuseppe.boccignone@unimi.it

## Abstract

Perceptual decisions unfold in time: noisy evidence is integrated until a commitment threshold is reached, jointly producing a choice and a reaction time. Classical race models capture this mechanism through simple parametric drift and diffusion, but cannot represent how rich, high-dimensional stimuli shape accumulation on individual trials. We introduce the **Neural Race Model** (NRM), a stimulusconditional neural stochastic differential equation in which one accumulator per alternative races towards a learnable, stimulus-dependent threshold. Drift, diffusion, and threshold are parameterised by neural networks conditioned on a stimulus embedding, allowing both accumulation dynamics and decision urgency to vary across trials. The model is trained end-to-end on the joint reaction-time-and-choice likelihood via a smooth surrogate for the discontinuous first-passage event, combined with Monte Carlo trajectory averaging and gradient propagation through the stochastic adjoint. The surrogate recovers the classical hard threshold in the appropriate limit and is removed at test time. Each component admits a natural correspondence with elements of the primate decision-making circuit, preserving the mechanistic interpretability of classical models. We evaluate the NRM on multiple perceptual decision-making benchmarks against classical sequential-sampling and image-computable reaction-time models. Across tasks and metrics, the NRM tracks the human noise ceiling more closely than all baselines, demonstrating that stimulus-conditional stochastic accumulation and end-to-end differentiability can be achieved within a single, principled framework. Code available at [https://github.com/phuselab/NRM.](https://github.com/phuselab/NRM)

## 1 Introduction

A perceptual decision (left or right, cat or dog, signal or noise) is rarely instantaneous, and the time taken to render it is not a nuisance variable: for over half a century, the joint distribution of choices and reaction times has remained the principal behavioural window onto the dynamics that produced them. From the drift-diffusion model [Ratcliff, 1978, Ratcliff and McKoon, 2008] to the race model [Bogacz et al., 2006, Rouder et al., 2015, Tillman et al., 2020] and the linear ballistic accumulator [Brown and Heathcote, 2008], the classical sequential-sampling tradition captures this through parametric stochastic dynamics with a first-passage threshold, and has earned its standing by being mechanistically transparent and aligned with primate electrophysiology and human EEG [Gold and Shadlen, 2007, Roitman and Shadlen, 2002, Steinemann et al., 2024]. The cost is severity: drift, diffusion and threshold are scalar, parametric, and stimulus-blind. Whatever the stimulus carries must be hand-summarised in advance into a coherence value or a low-dimensional covariate.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

Several lines of recent work have sought to bridge this gap. Some recent inference methods for sequential-sampling models either train a surrogate likelihood on forward simulations of a fixed generative model [Fengler et al., 2021, Boelts et al., 2022] or jointly fit a convolutional encoder and an accumulation model in a Bayesian framework [Jaffe et al., 2025], but in both cases the approaches are not end-to-end differentiable, the generative structure is fixed or stimulus-dependence must be appended post-hoc.

Explicitly image-computable response time (RT) models derive proxies for reaction times from estimated network prediction confidence [Rafiei et al., 2024] or entropy read-outs of recurrent networks [Goetschalckx et al., 2023], or from principled stopping rules on learned sensory encodings [Johnson et al., 2025, Wen et al., 2025], recovering stimulus sensitivity at the cost of the boundary-crossing architecture. In a different vein, anytime-prediction networks – cascaded, recurrent, or intermediate-classifier architectures [Spoerer et al., 2020, Iuzzolino et al., 2021, Huang et al., 2017, Zhang et al., 2019] – have been shown to capture the temporal flavour of the human speed–accuracy trade-off by treating FLOPs or recurrent steps as a loose proxy for time [Subramanian et al., 2025]. Notably, however, all such methods produce a discrete quantity correlated, to some extent, with RT rather than time itself. They require normalisation to recover empirical RT scales, and carry no continuous-time, stochastic accumulator-to-threshold commitment mechanism preserving the mechanistic link to parietal and basal-ganglia circuitry [Lo and Wang, 2006, Forstmann et al., 2008]. The most recent and most closely related work, RTify [Cheng et al., 2024], aligns the dynamics of a recurrent neural network with human RTs through a differentiable evidence-accumulation module that races a scalar trace to a learnable threshold. RTify is image-computable and can be directly supervised on the RT distribution. However, similarly to the above approaches, it is deterministic and operates in discrete recurrent time rather than as a continuous-time stochastic process.

Here, we ask whether one can have them all: arbitrary, learnable, stimulus-conditioned dynamics and the explicit continuous-time stochastic boundary-crossing architecture, trained end-to-end on the joint reaction-time-and-choice likelihood.

We introduce the **Neural Race Model** (NRM): a stimulus-conditional neural stochastic differential equation (SDE) in which one accumulator per alternative races towards a learnable, stimulusdependent threshold. The NRM rests on four key ideas, which the forthcoming sections operationalise. (i) Stimulus-conditional dynamics. Accumulation parameters are functions of a learned conditioning vector, enabling flexible, trial-wise dynamics. (ii) Learnable thresholds. Each alternative races to a stimulus-dependent boundary, yielding reaction time and choice via first passage. (iii) Differentiable surrogate. A smooth approximation to first passage enables joint likelihood training with Monte Carlo averaging and stochastic adjoints. (iv) Classical limit at test time. Removing the surrogate yields the standard hard race as a limiting case. The NRM retains the canonical race-to-threshold structure and its neuroscientific interpretability, while generalising beyond linear, scalar parametrisations and enabling fully image-computable, end-to-end differentiable inference.

The NRM’s structure allows to make the stimulus-to-decision mapping itself an object of experimental enquiry. Classical sequential-sampling models require stimulus content to be reduced to a prescribed axis, whilst image-computable predictors generally do not expose the stochastic dynamics of commitment. From the perceptual scientist point of view, the NRM brings these perspectives together: joint choice-and-RT fitting yields stimulus-conditioned estimates of drift, diffusion and threshold, within a common generative account. This opens stimulus-specific tests of whether prototypical stimuli induce stronger drift and shorter RTs, whether difficulty manipulations primarily affect accumulation whilst content changes at matched difficulty alter the commitment bound, and whether stimulus-dependent diffusion explains differences in RT spread, skew and error timing. This allows to extend the explanatory vocabulary of sequential sampling to naturalistic images and videos for which no hand-crafted evidence axis is available, while retaining an explicit mechanism that jointly generates choice and decision time.

**Contributions.** Overall, our work makes the following contributions: **(i)** We propose the Neural Race Model (NRM), a fully stimulus-computable neural stochastic differential equation framework for perceptual decision-making, in which stimulus-conditioned drift, diffusion, and decision boundaries are learned end-to-end. **(ii)** We introduce a differentiable soft first-passage-time surrogate with a

![](images/page_2_image_0.jpg)

Figure 1: NRM pipeline. Top (Training): Inputs are encoded by $h _ { \psi }$ into c, which parametrises drift $f _ { \theta } ,$ , diffusion $g _ { \phi } ,$ and threshold $h _ { \Theta }$ in a neural SDE racing to the threshold; a soft FPT surrogate with a finite-width “sticky” boundary enables differentiable estimation of FPT densities and choice probabilities, trained with an NLL loss. Bottom (Inference): The same encoding and simulation are used, but a hard arg max over first crossings yields predicted choice and reaction time.

Monte Carlo likelihood estimator, enabling gradient-based learning through stochastic continuoustime trajectories while preserving a mechanistic boundary-crossing interpretation. **(iii)** We show that the model recovers the standard hard race formulation in a well-defined limit, is identifiable up to a canonical scaling symmetry, and admits unbiased, concentration-guaranteed gradient and likelihood estimators. **(iv)** An empirical evaluation on three benchmarks (scene categorisation, random-dot motion, and a speed accuracy trade-off task) against classical sequential-sampling models, imagecomputable RT models, and anytime-prediction models. The NRM achieves the best average rank within each benchmark while keeping a neurobiologically principled formulation.

## 2 The Neural Race Model

The NRM is illustrated schematically in Figure 1; its key components are described below.

## 2.1 Evidence Accumulation

Let $N \geq 2$ denote the number of choice alternatives in a perceptual decision-making task, and let $X _ { t } \in \mathbb { R } ^ { N }$ be the evidence state, where ${ { X } _ { t } ^ { ( i ) } }$ represents the accumulated evidence for alternative i at time t. We model the joint evolution of all accumulators as a neural SDE [Li et al., 2020, Kidger et al., 2021], i.e., a SDE whose drift and diffusion are parameterised by neural networks:

$$
\begin{array} { r } { \mathrm { d } X _ { t } = f _ { \theta } \big ( t ,   X _ { t } ,   \mathbf { c } _ { t } \big )   \mathrm { d } t + g _ { \phi } \big ( t ,   X _ { t } ,   \mathbf { c } _ { t } \big )   \mathrm { d } W _ { t } , \qquad X _ { 0 } = \mathbf { x } _ { 0 } \in \mathbb { R } ^ { N } , } \end{array}\tag{1}
$$

where $W _ { t } \in \mathbb { R } ^ { N }$ is a standard Wiener process. Evidence accumulates continuously until the first accumulator reaches an absorbing threshold $\Theta > 0 ;$ the time at which this event occurs defines the reaction time, and the identity of the winning accumulator; the index $i ^ { * } =$ arg max<sub>i</sub> ${ { X } _ { t ^ { * } } ^ { ( i ) } }$ at the crossing time $t ^ { * }$ defines the choice. The threshold mechanism and its differentiable approximation are detailed in Section 2.3 and Section 2.4 respectively. In Equation 1, $\mathbf { c } \in \mathbb { R } ^ { D }$ is a stimulus-derived conditioning vector (defined in Section 2.2), $\left[ f _ { \theta } \in \mathbb { R } ^ { \dot { N } } \right.$ (drift network) and $g _ { \phi } \in \mathbb { R } ^ { N \times N }$ (diffusion network) are neural networks with learnable parameters θ and ϕ, respectively. The SDE is discretised on a uniform grid $\mathcal { T } = \{ t _ { j } \} _ { j = 1 } ^ { T } ,   t _ { j } = j   \Delta \dot { t } ,$ , over $[ 0 , t _ { \mathrm { m a x } } ]$ via the Euler–Maruyama scheme, and gradients with respect to all parameters are propagated through the solver using the stochastic adjoint method [Li et al., 2020]. Well-posedness of (1) and strong $\breve { L } ^ { 2 }$ convergence of the Euler–Maruyama iterates at rate $\sqrt { \Delta t }$ require Lipschitz and linear-growth conditions on $f _ { \theta }$ and $g _ { \phi }$ , which are standard in the neural-SDE literature [Tzen and Raginsky, 2019, Kidger, 2022]. Appendix A.1 states the regularity assumption under which these results apply to the NRM.

## 2.2 Stimulus Conditioning

In many perceptual paradigms the drift and diffusion should depend on the trial-specific stimulus, which may be a high-dimensional or heterogeneous object (an image, a set of scalar features, a categorical label, or any combination thereof). We handle this through a modular conditioning encoder $h _ { \psi }$ that maps a collection of $K$ covariates $\mathcal { S } = \{ s ^ { ( k ) } \} _ { k = 1 } ^ { K }$ to a latent vector $\mathbf { c } \in \mathbb { R } ^ { D }$ . Each covariate is first projected independently into a $d _ { k }$ -dimensional embedding $\mathbf { e } ^ { ( k ) }$ ; the conditioning vector is then the concatenation of all embeddings:

$$
\begin{array} { r } { \mathbf { c } = h _ { \psi } ( \mathcal { S } ) = \left[ \mathbf { e } ^ { ( 1 ) } \; \| \; \cdots \; \| \; \mathbf { e } ^ { ( K ) } \right] \; \in \; \mathbb { R } ^ { D } , \qquad D = \sum _ { k } d _ { k } . } \end{array}\tag{2}
$$

For static stimuli (e.g. a single image), c is computed once and held fixed throughout integration. For dynamic stimuli (e.g. a video), the encoder produces a time-varying sequence $\mathbf { c } _ { t } ,$ allowing the drift and diffusion to track the evolving sensory input at each integration step. The vector c (or $\mathbf { c } _ { t } )$ is broadcast to $f _ { \theta } ,   g _ { \phi } ,$ and the threshold network at every integration step, making the entire accumulation process stimulus-conditional.

## 2.3 Learnable Threshold

Each accumulator races towards a common absorbing threshold $\Theta > 0$ which is produced by a small network $h _ { \Theta }$ applied to the conditioning vector: $\Theta ( \mathbf { \tilde { c _ { t } } } ) = \operatorname { e x p } \big ( h _ { \Theta } ( \mathbf { c _ { t } } ) \big )$ . Conditioning the threshold on $\mathbf { c _ { t } }$ allows the model to represent stimulus-driven urgency modulation: a mechanism difficult to incorporate in classical parametric models. In the most trivial case and in the presence of static stimuli the threshold is constant along the time axis for each trial (flat boundary); collapsing or rising urgency signals are a straightforward extension. When $\mathbf { c } _ { t }$ is time-varying (e.g. a video), $\Theta ( \mathbf { c } _ { t } )$ varies over time, naturally giving rise to a dynamic, stimulus-driven boundary.

## 2.4 Differentiable First-Passage-Time Density

A decision occurs at the first-passage time (FPT), i.e. the first time any accumulator reaches Θ. In classical models with linear-constant drift and diffusion, the FPT distribution admits a closed-form expression via the Fokker–Planck equation [Bogacz et al., 2006]. For arbitrary drift and diffusion, no such solution exists. We resolve this in two steps: (i) we approximate the FPT distribution via Monte Carlo simulation of the SDE, and (ii) we replace the non-differentiable hard threshold crossing with a smooth surrogate, making the entire pipeline amenable to gradient-based optimisation.

**Monte Carlo approximation.** For each data point b in the mini-batch, we simulate M independent realisations of the SDE (1) under the same conditioning vector $\mathbf { c } _ { b } ,$ obtaining trajectories $\{ X _ { t _ { j } } ^ { ( b , m ) } \} _ { j = 1 ,  { m = 1 } } ^ { T ,  { M } }$ . The FPT distribution is then estimated empirically across these M realisations. Increasing M reduces the Monte Carlo variance of the estimate at the cost of M-fold more SDE integrations per gradient step; in practice we find $M   \approx   1 0 0$ to be sufficient for stable training. A Hoeffding-type concentration bound (Appendix A.6) gives a bin-wise standard deviation of $O ( 1 / \sqrt { M } )$ , matching this empirical observation. This Monte Carlo strategy is related to the forward simulation used in likelihood-free inference (LFI) [Gutmann and Corander, 2016, Cranmer et al., 2020], but here the simulator is differentiable and trained jointly with the rest of the model.

Like LFI methods, the NRM incurs a forward-simulation cost. However, it does not require offline simulation to train a likelihood surrogate, nor to query a non-differentiable simulator, but it learns by differentiating through the SDE solver directly. The M independent realisations can be batched on GPUs, while choosing between direct backpropagation and stochastic adjoints allows computational speed to be traded against memory requirements, depending on the hardware availability.

**Soft crossing probability.** For realisation m of data point $b ,$ define the soft crossing probability for accumulator i at time $t _ { j }$ as:

$$
P _ { \mathrm { c r o s s } } ^ { ( b , m , i ) } ( t _ { j } ) = \sigma \Big ( \kappa \left( \tilde { X } _ { t _ { j } } ^ { ( b , m , i ) } - \Theta ( \mathbf { c } _ { b , t } ) \right) \Big ) ,\tag{3}
$$

where $\sigma ( z ) = ( 1   +   e ^ { - z } ) ^ { - 1 } , \kappa > 0$ is a steepness hyperparameter. The overall soft crossing probability at $t _ { j }$ is:

$$
P _ { \mathrm { c r o s s } } ^ { ( b , m ) } ( t _ { j } ) = \operatorname* { m a x } _ { i = 1 , \ldots , N } \; P _ { \mathrm { c r o s s } } ^ { ( b , m , i ) } ( t _ { j } ) .\tag{4}
$$

As $\kappa \to \infty , ( 3 )$ converges to the hard indicator $\mathbf { 1 } [ \tilde { X } _ { t _ { j } } ^ { ( b , m , i ) } \geq \Theta ]$ , recovering the exact first-passage criterion. Finite κ introduces a deliberate smoothing that trades a small approximation bias for welldefined, non-vanishing gradients. The sharpness parameter κ trades bias $(   \sim   1 / \kappa   )$ against gradient variance $( \sim \kappa ^ { 2 } )$ , implying an optimal scaling $\kappa ^ { \star } \sim M ^ { 1 / 3 }$ for M Monte Carlo samples (constantcoefficient regime); $\kappa ^ { \star }   \sim   M ^ { 1 / ( 2 q + 3 ) } , q \leq 2 ,$ for state-dependent coefficients (cf. Appendix A.2).

**Soft First Passage Time Density.** Non-negative increments of $P _ { \mathrm { c r o s s } } ^ { ( b , m ) }$ along the time axis yield the unnormalised first-crossing mass for realisation m:

$$
\Delta P ^ { ( b , m ) } ( t _ { j } ) = \operatorname* { m a x } \bigl \{ P _ { \mathrm { c r o s s } } ^ { ( b , m ) } ( t _ { j } ) - P _ { \mathrm { c r o s s } } ^ { ( b , m ) } ( t _ { j - 1 } ) , \; 0 \bigr \} , \qquad P _ { \mathrm { c r o s s } } ^ { ( b , m ) } ( t _ { 0 } ) : = 0 ,\tag{5}
$$

After averaging over the M realisations, the soft FPT density for data point b is:

$$
p _ { \operatorname { F P T } } ^ { ( b ) } ( t _ { j } ) = \frac { \sum _ { m = 1 } ^ { M } \Delta P ^ { ( b , m ) } ( t _ { j } ) } { \sum _ { m = 1 } ^ { M } \sum _ { k = 1 } ^ { T } \Delta P ^ { ( b , m ) } ( t _ { k } ) + \varepsilon } ,\tag{6}
$$

The soft FPT density of Eq. (6) converges weakly to the true first-passage density in the joint limit $( \kappa , M , 1 / \Delta t ) \to \infty$ , with explicit rate $O ( \sqrt { \Delta t } + 1 / \kappa + 1 / \sqrt { M } )$ (cf. Appendix A.2).

## 2.5 Choice Probabilities

The soft FPT density $p _ { \mathrm { F P T } } ^ { ( b ) }$ serves as a temporal weight that identifies when the decision is most likely to have occurred. At that inferred decision time, the accumulator state determines which alternative is chosen. Concretely, the temporally-weighted mean evidence is:

$$
\bar { X } ^ { ( b ) } = { \sum } _ { j = 1 } ^ { T } p _ { \operatorname { F P T } } ^ { ( b ) } ( t _ { j } ) \cdot \frac { 1 } { M } \sum _ { m = 1 } ^ { M } X _ { t _ { j } } ^ { ( b , m ) } \; \in \; \mathbb { R } ^ { N } ,\tag{7}
$$

and choice probabilities are extracted via a temperature-scaled softmax:

$$
P _ { \mathrm { c h o i c e } } ^ { ( b ) } = \operatorname { s o f t m a x } \bigl ( \alpha   \bar { X } ^ { ( b ) } \bigr ) , \qquad \alpha > 0 .\tag{8}
$$

This can be read as a soft winner-take-all operation: the alternative with the highest average accumulator value at the inferred decision time receives the highest probability mass. The temperature α controls the sharpness of this competition; in the limit $\alpha \to \infty$ it recovers the hard arg max of classical race models. Equations $( 7 )  – ( 8 )$ are the training-time surrogate. Theoretical correctness follows from three steps. (i) Joint-limit recovery: a per-trajectory formulation (21) provably recovers the classical race-model choice distribution P(arg maxi $X _ { t ^ { * } } ^ { ( i ) } = i )$ as $( \kappa , M , 1 / \Delta t , \alpha ) \to \infty$ (Theorem 6). (ii) Finite-α bias: the training surrogate (7)–(8) differs from the per-trajectory expression by a controlled bias of order $\alpha ^ { 2 } \operatorname { V a r } ( \bar { X } _ { t ^ { * } } ^ { \mathrm { s t o p } } ) / 2 + O ( \alpha / \kappa + \alpha \sqrt { \Delta t } )$ , with $\operatorname { V a r } ( \cdot )$ being the trace of empirical covariance and matching gradient bias. (iii) Exact inference: at test time, the hard-arg max recovers the classical race-model choice exactly, so the bias affects only training (Appendix A.4).

## 2.6 Training Objective

Let $\mathcal { B } = \{ ( c _ { b } , t _ { b } ) \} _ { b = 1 } ^ { B }$ be a batch of observed (choice, RT) pairs. The model defines a joint distribution over decision times and choices by weighting the soft FPT density with the predicted choice probabilities. For each data point $b ,$ define the unnormalised joint mass $q ^ { ( b ) } ( t _ { j } , \thinspace i ) = p _ { \operatorname { F P T } } ^ { ( b ) } ( t _ { j } ) { \cdot } P _ { \operatorname { c h o i c e } } ^ { ( b ) } ( i ) \; \geq \; 0$ Normalising over all bins and alternatives yields the model joint distribution:

$$
p _ { \mathrm { m o d e l } } ^ { ( b ) } ( t _ { j } ,   i ) = \frac { q ^ { ( b ) } ( t _ { j } ,   i ) } { \sum _ { k = 1 } ^ { T } \sum _ { i ^ { \prime } = 1 } ^ { N } q ^ { ( b ) } ( t _ { k } ,   i ^ { \prime } ) + \varepsilon } .\tag{9}
$$

Each observed reaction time $t _ { b }$ is assigned to the bin index j<sub>b</sub> = max $\big \{ j \in \{ 1 , \ldots , T \} : t _ { j } \leq t _ { b } \big \}$ i.e. the index of the largest grid point not exceeding $t _ { b }$ . The training objective is the mean negative log-likelihood (NLL) of the observed (RT bin, choice) pair under the model joint:

$$
\mathcal { L } = - \frac { 1 } { B } et { } { ^ B } \sum _ { b = 1 } ^ { B } \operatorname { l o g } \big ( p _ { \operatorname { m o d e l } } ^ { ( b ) } ( t _ { j _ { b } } , \thinspace c _ { b } ) + \varepsilon \big ) .\tag{10}
$$

Because $p _ { \operatorname { m o d e l } } ^ { ( b ) } ( t _ { j } , i ) \propto p _ { \operatorname { F P T } } ^ { ( b ) } ( t _ { j } ) \cdot P _ { \operatorname { c h o i c e } } ^ { ( b ) } ( i )$ , equation (10) simultaneously penalises errors in the predicted choice distribution and in the predicted RT distribution. A model that correctly times its threshold crossing for the wrong alternative, or selects the correct alternative at the wrong time, incurs a full likelihood penalty. The resulting stochastic-adjoint gradient estimator is unbiased at any finite smoothing $\kappa ,$ with bias and variance contributions that scale explicitly in κ and M (Appendix A.5). As in the classical DDM, $( f _ { \theta } , g _ { \phi } , \Theta )$ is identifiable from the joint $( t , i )$ distribution only up to a oneparameter scaling symmetry $\widetilde { ( f _ { \theta } , g _ { \phi } , \Theta ) } \mapsto ( \lambda f _ { \theta } , \lambda g _ { \phi } , \lambda \Theta )$ , generalising $( v , \sigma , a ) \mapsto ( \lambda v , \lambda \sigma , \lambda a )$ (for state-dependent coefficients the orbit additionally pulls back the spatial argument by $1 / \lambda ) \dot { }$ We fix this gauge by imposing $g _ { \phi } ( 0 , { \bf x } _ { 0 } , { \bf c } _ { 0 } )   =   I _ { N }$ at a reference stimulus, selecting a canonical representative (cf Appendix A.3).

![](images/page_5_chart_0.jpg)

Figure 2: Top: Random-dot motion (RDM) task accuracy, median reaction time, and NLL as a function of motion coherence. Bottom: Scene categorisation (SC) task—corresponding metrics as a function of discriminability. Curves compare the NRM against other models and the human noise ceiling (NC), in terms of alignment in choice behaviour, chronometric trends, and RT distribution fit.

## 2.7 Hard Simulation at Test Time

After training, discrete choices and RTs are recovered by replacing the soft approximation with hard threshold crossings. For each trajectory the first-passage time is $t ^ { * } = \operatorname* { m i n } \{ t _ { j } \in \mathcal { T } : \exists \: i , \; X _ { t _ { j } } ^ { ( i ) } \geq \Theta \}$ with $t ^ { * }   =   t _ { \mathrm { m a x } }$ if no crossing occurs within the simulation horizon. The winning alternative is $\hat { c } = \operatorname { a r g } \operatorname { m a x } _ { i } X _ { t ^ { * } } ^ { ( i ) }$

## 3 Evaluation

The empirical evaluation comprises three benchmarks probing complementary facets of the NRM: the scene categorisation task (Section 3.1), the random-dot motion task (Section 3.2), and the speed– accuracy trade-off task (Section 3.3). Each benchmark is paired with task-appropriate comparators: classical sequential-sampling models (LBA [Brown and Heathcote, 2008], LNR [Rouder et al., 2015], DDM [Ratcliff, 1978]) and image-computable RT models (RTify [Cheng et al., 2024], cRNN [Goetschalckx et al., 2023]) on categorisation and motion, and anytime-prediction architectures [Subramanian et al., 2025] on the speed–accuracy task. For RTify and cRNN, which are otherwise deterministic at inference, RT distributions are obtained via bootstrapping across independently trained seeds. As cRNN does not directly produce RTs in physical units but rather a scalar quantity proportional to decision time, we additionally learn a linear mapping from this output to RTs (in seconds) using behavioural training data. For RTify, we follow the reaction-time normalisation procedure originally introduced by the authors. Model evaluation is based on metrics from two categories. Point metrics assess model behaviour independently of human data, either against benchmark ground truth or as standalone measures. For these metrics, the human noise ceiling (NC)

Table 1: Scene Categorisation. Choice performance is measured by Acc, AUC, and Cohen’s κ $( \kappa _ { \mathrm { a c c } } ) ;$ RT alignment by <sup>r</sup>RT (correlation of per-discriminability median RT); and RT distribution fit by NLL. Green $\mathrm { b o l d } = \mathrm { b e s t } ;$ blue underline = second best (relative to NC or absolute for $r _ { \mathrm { R T } }$ and NLL). Asymmetric 95% CIs (bootstrap, $B { = } 1 0 0 0 )$ shown as superscripts/subscripts; NLL reports ± Std. Error of the Mean. Average rank R¯ equally weights the metric ranks $( 1 = \mathrm { { \bf b e s t } } ;$ Human excluded): smallest |∆| from NC for Acc/AUC/κ, largest <sup>r</sup>RT, smallest NLL. Rank sorts models by R¯.

<table><tr><td></td><td colspan="3">Choice</td><td colspan="2">RT</td><td></td><td></td></tr><tr><td>Model</td><td> $\operatorname { A c c } \left( \left| \Delta \right| \downarrow \right)$ </td><td> $\mathrm { A U C } \left( \left| \Delta \right| \downarrow \right)$ </td><td> $\kappa _ { \mathrm { a c c } } \left( | \Delta | \downarrow \right)$ </td><td> $r _ { \mathrm { R T } } \; ( \uparrow )$ </td><td>NLL (↓)</td><td>R(↓)</td><td>Rank</td></tr><tr><td>Human (NC)</td><td>0.840</td><td>0.840</td><td>0.679</td><td>0.263</td><td>-1.413</td><td></td><td></td></tr><tr><td colspan="8">Classical Sequential Sampling Approaches</td></tr><tr><td>LNR [Rouder et al., 2015]</td><td> $0 . 4 9 1 _ { - . 0 2 5 } ^ { + . 0 2 7 }$ </td><td> $0 . 4 9 3 _ { - . 0 2 5 } ^ { + . 0 2 8 }$ </td><td> $- 0 . 0 1 5 _ { - . 0 4 9 } ^ { + . 0 5 4 }$ </td><td> $0 . 4 9 3 _ { - 1 . 1 8 1 } ^ { + . 3 6 6 }$ </td><td> $- 1 . 3 9 4 ^ { \pm . 0 1 8 }$ </td><td>4.60</td><td>6</td></tr><tr><td>LBA [Brown and Heathcote, 2008]</td><td> $0 . 5 1 3 _ { - . 0 2 4 } ^ { + . 0 2 6 }$ </td><td> $0 . 5 1 8 _ { - . 0 2 6 } ^ { + . 0 2 6 }$ </td><td> $0 . 0 3 3 _ { - . 0 5 0 } ^ { + . 0 5 0 }$ </td><td> $0 . 2 7 8 _ { - . 9 7 8 } ^ { + . 6 2 3 }$ </td><td> $- 1 . 3 5 4 ^ { \pm . 0 2 5 }$ </td><td>4.20</td><td>4</td></tr><tr><td>DDM [Ratcliff and McKoon, 2008]</td><td> $0 . 5 0 9 _ { - . 0 2 6 } ^ { + . 0 2 6 }$ </td><td> $0 . 5 0 7 _ { - . 0 2 7 } ^ { + . 0 2 8 }$ </td><td> $0 . 0 1 3 _ { - . 0 5 3 } ^ { + . 0 5 4 }$ </td><td> $0 . 3 5 7 _ { - 1 . 1 5 2 } ^ { + . 5 3 9 }$ </td><td> $\underline { { - 1 . 3 8 0 } } { } ^ { \pm . 0 2 3 }$ </td><td>4.40</td><td>5</td></tr><tr><td colspan="8">Image-Computable Approaches</td></tr><tr><td>RTify [Cheng et al., 2024]</td><td> $\underline { { 0 . 7 8 6 } } _ { - . 0 2 2 } ^ { + . 0 2 0 }$ </td><td> $0 . 8 7 3 _ { - . 0 1 6 } ^ { + . 0 1 8 }$ </td><td> $\underline { { 0 . 5 6 2 } } _ { - . 0 2 8 } ^ { + . 0 2 8 }$ </td><td> $0 . 7 9 1 _ { - 1 . 4 6 4 } ^ { + . 0 2 0 }$ </td><td> $- 0 . 0 4 2 ^ { \pm . 0 2 5 }$ </td><td>2.50</td><td>2</td></tr><tr><td>cRNN [Goetschalckx et al., 2023]</td><td> $0 . 6 1 1 _ { - . 0 2 6 } ^ { + . 0 2 5 }$ </td><td> $0 . 6 2 7 _ { - . 0 2 6 } ^ { + . 0 2 7 }$ </td><td> $0 . 2 4 0 _ { - . 0 4 1 } ^ { + . 0 4 3 }$ </td><td> $\underline { { 0 . 7 1 3 } } _ { - 1 . 1 5 1 } ^ { + . 2 4 1 }$ </td><td> $- 1 . 0 6 3 ^ { \pm . 0 1 3 }$ </td><td>3.20</td><td>3</td></tr><tr><td>NRM (ours)</td><td> $0 . 8 3 4 _ { - . 0 1 8 } ^ { + . 0 1 9 }$ </td><td> $\underline { { 0 . 9 1 6 } } _ { - . 0 1 5 } ^ { + . 0 1 6 }$ </td><td> $0 . 6 6 6 _ { -   . 0 3 7 } ^ { +   . 0 3 7 }$ </td><td> $0 . 7 9 1 _ { - 1 . 3 5 1 } ^ { + . 1 3 9 }$ </td><td> $- 0 . 3 0 1 ^ { \pm . 0 0 3 }$ </td><td>2.10</td><td>1</td></tr></table>

is the corresponding value computed on human responses and serves as a reference target; alignment is measured by the absolute difference $| \Delta |$ between the model’s value and the NC. Relational metrics directly quantify agreement between model and human data. For these metrics, alignment is assessed directly from the raw metric value, while the NC measures human-to-human reliability.

## 3.1 Scene Categorisation Task

The Scene Categorisation (SC) task [Sofer et al., 2015] operationalises rapid binary perceptual decision-making over natural images through a Two-Alternative Forced-Choice (2AFC) paradigm: observers classify briefly presented scenes as natural or manmade, producing a binary choice and a reaction time. Five discriminability levels (0.2–1.0) parametrise the visual evidence available, spanning ambiguous to prototypical images. Full dataset and evaluation details are given in Appendix B.1.

**NRM Setup.** Each stimulus image is encoded by a frozen DINOv2-small backbone [Oquab et al., 2023]. This serves as the sole covariate in the conditioning encoder $h _ { \psi } ,$ , producing a static conditioning vector c that modulates the drift, diffusion, and threshold of the SDE for the duration of each trial.

**Metrics.** All metrics are computed per discriminability level and aggregated into a global score. Point metrics: accuracy (Acc), $\bar { \mathrm { A U C } } ,$ and Cohen’s $\kappa ( \kappa _ { \mathrm { a c c } } )$ , computed against correct choices (alignment measured as |∆| from the human NC). Relational metrics: the negative log-likelihood (NLL) of human RTs under a KDE fitted to pooled model samples and the Pearson correlation (<sup>r</sup>RT) between per-discriminability model and human median RTs. Higher $r _ { \mathrm { R T } }$ and lower NLL indicate better model-human agreement. The NC is computed per metric: for point metrics, by evaluating human choices against ground truth; for <sup>r</sup>RT, via a split-half reliability procedure; and for NLL, via leave-one-trial-out KDE on human RTs. Full definitions are in Appendix B.1.

**Results.** Table 1 reports metrics averaged across discriminability levels, while Figure 2 (bottom) shows the corresponding trends across discriminability. NRM achieves the closest match to the human noise ceiling on choice behaviour, with near-ceiling accuracy (0.834 vs 0.840) and Cohen’s κ (0.666 vs 0.679), outperforming all competitors. It also matches the best chronometric alignment, tying with RTify on $r _ { \mathrm { R T } }$ (0.791). In contrast, classical models remain near chance on choice metrics, indicating their inability to capture image-level variability, whilst RTify and cRNN improve discriminability sensitivity but fall short of NRM in overall agreement with human decisions. On RT distributions, classical models achieve the best $\mathbf { N L L } ,$ whereas both NRM and RTify exhibit poorer calibration if compared to cRNN.

Table 2: RDM task. Choice performance is measured by Acc, AUC, and Cohen’s κ $( \kappa _ { \mathrm { a c c } } ) ;$ RT alignment by <sup>r</sup>RT; and RT distribution fit by NLL. Green bold = best; blue underline = second best (relative to NC or absolute for NLL and $r _ { \mathrm { R T } } )$ . Asymmetric 95% CIs (bootstrap, B=1000) shown as superscripts/subscripts; NLL reports ± Std. Error of the Mean. Average rank R¯ equally weights the metric ranks $( 1 = \mathbf { b e s t } ;$ Human excluded): smallest $| \Delta |$ from NC for Acc/AUC/κ, largest <sup>r</sup>RT, smallest NLL. Rank sorts models by R¯.

<table><tr><td></td><td colspan="3">Choice</td><td colspan="2">RT</td><td></td><td></td></tr><tr><td>Model</td><td> $\operatorname { A c c } \left( | \Delta | \downarrow \right)$ </td><td> $\mathrm { A U C } \left( \left| \Delta \right| \downarrow \right)$ </td><td> $\kappa _ { \mathrm { a c c } } \left( | \Delta | \downarrow \right)$ </td><td> $r _ { \mathrm { R T } } \; ( \uparrow )$ </td><td> $\mathrm { N L L } \left( \downarrow \right)$ </td><td> $\bar { R } \left( \downarrow \right)$ </td><td>Rank</td></tr><tr><td>Human (NC)</td><td>0.689</td><td>0.690</td><td>0.379</td><td>0.971</td><td>-0.204</td><td>1</td><td></td></tr><tr><td colspan="8">Classical Sequential Sampling Approaches</td></tr><tr><td>LNR [Rouder et al., 2015]</td><td> $0 . 4 8 2 _ { - . 0 1 3 } ^ { + . 0 1 3 }$ </td><td> $0 . 4 8 2 _ { - . 0 1 2 } ^ { + . 0 1 3 }$ </td><td> $- 0 . 0 3 6 _ { - . 0 2 5 } ^ { + . 0 2 6 }$ </td><td> $- 0 . 5 4 7 _ { - . 2 8 9 } ^ { + 1 . 0 7 6 }$ </td><td> $- 0 . 1 2 1 ^ { \pm . 0 1 0 }$ </td><td>4.20</td><td>5</td></tr><tr><td>LBA [Brown and Heathcote, 2008]</td><td> $0 . 5 0 5 _ { - . 0 1 3 } ^ { + . 0 1 3 }$ </td><td> $\underline { { 0 . 5 0 5 } } _ { - . 0 1 3 } ^ { + . 0 1 3 }$ </td><td> $0 . 0 1 0 _ { - . 0 2 6 } ^ { + . 0 2 7 }$ </td><td> $0 . 4 9 7 _ { - 1 . 0 1 5 } ^ { + . 3 3 6 }$ </td><td> $\cdot 0 . 1 1 7 ^ { \pm . 0 1 0 }$ </td><td>3.00</td><td>3</td></tr><tr><td>DDM [Ratcliff and McKoon, 2008]</td><td> $0 . 5 0 1 _ { - . 0 1 4 } ^ { + . 0 1 2 }$ </td><td> $0 . 5 0 2 _ { - . 0 1 4 } ^ { + . 0 1 2 }$ </td><td> $0 . 0 0 3 _ { - . 0 2 8 } ^ { + . 0 2 5 }$ </td><td> $- 0 . 7 2 0 _ { - . 1 7 2 } ^ { + . 8 3 0 }$ </td><td> $\underline { { \phantom { \pm } 0 . 1 2 2 } } ^ { \pm . 0 1 0 }$  二</td><td>3.60</td><td>4</td></tr><tr><td colspan="8">Video-Computable Approaches</td></tr><tr><td>RTify [Cheng et al., 2024]</td><td> $\underline { { 0 . 5 4 8 } } _ { - . 0 1 2 } ^ { + . 0 1 2 }$ </td><td> $0 . 5 4 8 _ { - . 0 1 3 } ^ { + . 0 1 3 }$ </td><td> $\underline { { 0 . 0 9 5 } } _ { - . 0 2 6 } ^ { + . 0 2 5 }$ </td><td> $\underline { { 0 . 8 2 1 } } _ { - . 1 8 6 } ^ { + . 1 0 7 }$ </td><td> $\phantom { - } 0 . 0 6 7 ^ { \pm . 0 1 0 }$ </td><td>2.40</td><td>2</td></tr><tr><td>NRM (ours)</td><td> $0 . 7 9 4 _ { - . 0 1 2 } ^ { + . 0 1 1 }$ </td><td> $0 . 9 2 4 _ { - . 0 0 7 } ^ { + . 0 0 7 }$ </td><td> $0 . 5 8 5 _ { - . 0 1 2 } ^ { + . 0 1 3 }$ </td><td> $0 . 9 8 9 _ { -   . 0 3 7 } ^ { +   . 0 0 7 }$ </td><td> $- 0 . 1 4 7 ^ { \pm . 0 0 8 }$ </td><td>1.80</td><td>1</td></tr></table>

## 3.2 Random-dot Motion Task

The random-dot motion (RDM) task [Green et al., 2010, Cochrane et al., 2023] is a canonical binary decision-making paradigm in which observers report the perceived direction of coherently moving dots embedded in noise. It operationalises evidence accumulation via a 2AFC design across seven coherence levels (0.8–51.2%), spanning near-chance to near-ceiling performance, and allows joint evaluation of the psychometric function (accuracy vs. coherence) and the chronometric function (reaction time vs. coherence). Full dataset and evaluation details are given in Appendix B.2.

**NRM Setup.** Each RDM video is represented by motion-energy features extracted via a bank of 3D spatiotemporal Gabor filters. These features serve as the sole covariate in the conditioning encoder $h _ { \psi }$ , producing a time-varying conditioning sequence c<sub>t</sub> that modulates the drift $f _ { \theta } ,$ diffusion $g _ { \phi } ,$ and threshold $h _ { \Theta }$ of the SDE at every integration step. This means that the instantaneous rate of evidence accumulation, the trial-to-trial variability, and the decision boundary all depend dynamically on the motion energy present in the video at each moment. We exclude cRNN from this comparison as its recurrent timesteps model internal spatial processing over a fixed feedforward drive rather than temporal evolution of a changing input, making it structurally incompatible with dynamic stimuli without non-trivial architectural modifications. We adopt the same set of metrics as in the SC task. An additional characterisation of how the learned SDE parameters (drift, diffusion, threshold) depend on the conditioning signal is provided in Appendix D.

**Results.** Table 2 reports metrics averaged across all coherence levels alongside a human noise ceiling (NC); trends across coherence levels are shown in Figure 2 (top). NRM achieves the best accuracy (0.794), $\kappa _ { \mathrm { a c c } }$ (0.585), and NLL (−0.147), and closely tracks the human chronometric function <sup>r</sup>RT (0.989). RTify provides competitive AUC (0.548) but substantially underperforms NRM on all RT metrics and on accuracy, whilst the three classical models fail to recover the psychometric shape and show near-flat chronometric curves. Although NRM overshoots human accuracy at high coherences its RT distributions closely match the human NLL noise ceiling, demonstrating that the model captures both the decisional and temporal structure of human behaviour.

## 3.3 Speed–Accuracy Trade-off Task

We adopt the Speed–Accuracy Trade-off benchmark (SATBench) proposed in Subramanian et al. [2025]. It probes the ability of observers to balance response speed and decision accuracy under externally imposed time constraints via a cueing mechanism (an auditory signal). The task operationalises this trade-off by requiring observers to perform multi-class object recognition at fixed reaction times, yielding SAT curves (accuracy vs. time) across multiple stimulus conditions. Stimuli are drawn from a 16-category subset of ImageNet and include multiple perturbation conditions (colour/greyscale, additive Gaussian noise, and blur). Following the SATBench setup we compare the NRM to a set of anytime prediction models. Models such as RTify and cRNN cannot naturally accommodate the SAT manipulation without non-trivial architectural modifications or fitting a separate model instance per cue timing; same consideration hold for classical models.

![](images/page_8_chart_0.jpg)

Figure 3: SATBench: speed–accuracy trade-off curves showing accuracy as a function of response cue time (beep latency). From left to right: Colour & Blur, Colour & Grey, Grey & Noise. Curves compare the NRM against other models and the human noise ceiling (NC), with chance level indicated. Insets report summary metrics (RMSE and Spearman correlation) capturing agreement with the average human in curve shape.

**NRM Setup.** Each stimulus image is encoded by a frozen DINOv2-small backbone and a task-related scalar input indicating the response cue timing. These are projected into the unified conditioning vector via $h _ { \psi } ,$ , which aggregates all modalities into a shared representation that conditions the drift and diffusion dynamics as well as the threshold.

**Metrics.** Following the SATBench protocol, performance is evaluated on SAT curves using three measures. The relational metrics are curve-fit error (RMSE), which quantifies the deviation between model and average-human accuracy across cue times, and category-wise Spearman correlation (r), which assesses agreement in category-level difficulty. The point metric is SAT-curve steepness (K), which captures how abruptly accuracy improves with time. For RMSE, human NC is the mean per-subject deviation from the population-average SAT curve; for r, the mean per-subject Spearman correlation with the population-average vector; and for K, the steepness of the average human SAT curve. Global metrics averaged across perturbation levels are reported here, with per-condition results provided in Appendix B.3.

**Results.** Figure 3 and Table 3 summarise the SAT performance across all experimental conditions. The NRM reproduces the characteristic monotonic increase of accuracy with reaction time, yielding smooth, sigmoidal SAT curves across colour, noise, and blur perturbations. Quantitatively, NRM achieves the lowest RMSE in all conditions, indicating the best overall fit to human accuracy–time profiles. Notably, it matches the human noise ceiling in terms of curve steepness (K), obtaining the closest values across two out of three settings, outperforming the neural baselines. However, NRM shows lower category-wise correlation (r) than the best baselines (notably CNet), indicating weaker alignment at the level of individual categories and perturbations despite capturing the global SAT structure. In contrast to dynamic neural networks, which often yield overly steep or irregular curves, NRM produces a smooth and stable accuracy progression over time, consistent with stochastic evidence accumulation reducing uncertainty as integration time increases.

## 4 Discussion and Conclusion

We introduce the **Neural Race Model** (NRM), a stimulus-conditioned neural-SDE in which one accumulator per alternative races to a learned, stimulus-dependent threshold. Drift, diffusion, and threshold are parameterised by neural functions of a learned conditioning vector, relaxing the parametric constraints of classical sequential-sampling models while preserving their continuoustime, boundary-crossing structure. A differentiable surrogate for first-passage events, combined with Monte Carlo trajectory averaging and stochastic-adjoint gradients, enables end-to-end training on joint RT and choice likelihoods; at test time, the surrogate is removed and a hard arg max recovers the classical race dynamics. We further establish well-posedness, identifiability up to a fixed scaling gauge, and explicit soft-to-hard convergence rates. Across three benchmarks the NRM achieves the best average rank relative to the task-specific classical, image-computable, and anytime-prediction baselines, demonstrating that a single model with a stimulus-conditioned threshold can account for speed–accuracy trade-offs without architectural modification or per-condition re-fitting.

Table 3: SATBench: Global comparison averaged across all perturbation levels. RMSE, Spearman’s correlation (r) and curve steepness (K) assess SAT alignment. Green bold and blue underline indicate the best and second-best performing models, respectively (for K, values are relative to NC). Asymmetric 95% confidence intervals, derived via bootstrapping $( B = 1 0 0 0 )$ , are reported as superscripts/subscripts. Average rank R¯ equally weights the ranks, 3 metrics per condition (1 = best; Human excluded): smallest RMSE, largest r, smallest $| \Delta \mathcal { K } |$ from NC. Rank sorts models by R¯.

<table><tr><td></td><td colspan="3">Colour &amp; Blur</td><td colspan="3">Colour &amp; Grey</td><td colspan="3">Grey &amp; Noise</td><td></td><td></td></tr><tr><td>Model</td><td>RMSE (↓)</td><td>r (↑)</td><td>κ (|∆|↓)</td><td>RMSE (↓)</td><td>r (↑)</td><td> $\mathcal { K } \left( \left| \Delta \right| \downarrow \right)$ </td><td>RMSE (↓)</td><td>r (↑)</td><td>κ (|∆|↓) R (↓) Rank</td><td></td><td></td></tr><tr><td>Human (NC)</td><td>24.34</td><td>0.601</td><td>0.574</td><td>21.62</td><td>0.599</td><td>0.726</td><td>23.08</td><td>0.551</td><td>0.424</td><td>一</td><td></td></tr><tr><td>CNet (par.) [Iuzzolino et al., 2021]</td><td> $\underline { { 3 1 . 7 2 } } _ { - 0 . 2 1 } ^ { + 4 . 6 6 }$ </td><td> $0 . 4 1 5 _ { - . 2 6 7 } ^ { + . 0 3 0 }$ </td><td>1.752</td><td></td><td> $2 7 . 1 8 _ { - 2 . 1 1 } ^ { + 6 . 4 5 } \underline { { 0 . 4 3 4 } } _ { - . 0 6 2 } ^ { + . 0 5 5 }$ </td><td>1.696</td><td> $3 5 . 4 8 _ { \mathrm { - 5 . 1 9 } } ^ { \mathrm { + 4 . 5 0 } }$ </td><td> $\underline { { 0 . 1 9 9 } } _ { - . 1 0 9 } ^ { + . 1 9 3 }$ </td><td>1.115</td><td>3.44</td><td>3</td></tr><tr><td></td><td></td><td> $0 . 3 3 7 _ { - . 1 2 9 } ^ { + . 0 5 5 }$ </td><td>1.494</td><td></td><td> $\underline { { 2 6 . 5 7 } } _ { - 3 . 2 1 } ^ { + 5 . 4 6 } 0 . 4 7 0 _ { - . 0 7 0 } ^ { + . 0 4 3 }$ </td><td>1.527</td><td> $\underline { { 3 0 . 8 4 } } _ { - 4 . 6 8 } ^ { + 3 . 0 0 }$ </td><td> $0 . 2 5 1 _ { - . 0 5 3 } ^ { + . 1 4 9 }$ </td><td>0.897</td><td>2.78</td><td>2</td></tr><tr><td>ConvRNN [Spoerer et al., 2020]</td><td> $5 0 . 3 8 _ { - 7 . 1 3 } ^ { + 5 . 3 7 }$ </td><td>0.205+.033 -.058</td><td>0.698</td><td></td><td> $5 0 . 7 2 _ { - 4 . 0 3 } ^ { + 7 . 4 3 } 0 . 0 8 4 _ { - . 1 1 9 } ^ { + . 0 7 4 }$ </td><td>1.254</td><td> $3 2 . 9 0 _ { - 3 . 9 1 } ^ { + 1 . 7 1 }$ </td><td> $0 . 1 6 7 _ { - . 0 8 2 } ^ { + . 1 9 0 }$ </td><td>0.373</td><td>4.00</td><td>5</td></tr><tr><td>MSDNet [Huang et al., 2017]</td><td></td><td> $5 7 . 7 4 _ { - 6 . 9 4 } ^ { + 4 . 7 1 } 0 . 0 0 1 _ { - . 0 0 0 } ^ { + . 0 0 0 }$ </td><td>1.642</td><td></td><td> $3 1 . 7 3 _ { - 3 . 7 0 } ^ { + 4 . 7 7 } 0 . 2 7 6 _ { - . 0 6 3 } ^ { + . 0 2 4 }$ </td><td>0.563</td><td> $6 5 . 9 6 _ { - 1 0 . 8 3 } ^ { + 4 . 7 5 }$ </td><td> $0 . 0 0 1 _ { - . 0 0 0 } ^ { + . 0 0 0 }$ </td><td>1.642</td><td>5.00</td><td>6</td></tr><tr><td>SCAN [Zhang et al., 2019]</td><td></td><td> $3 6 . 0 9 _ { - 5 . 0 7 } ^ { + 3 . 7 2 } \underline { { 0 . 3 7 1 } } _ { - . 1 3 9 } ^ { + . 0 1 3 }$ </td><td>0.514</td><td></td><td> $3 9 . 5 0 _ { - 3 . 9 6 } ^ { + 3 . 5 3 } 0 . 1 2 8 _ { - . 0 3 5 } ^ { + . 0 4 2 }$ </td><td>0.865</td><td> $4 7 . 5 1 _ { - 3 . 0 9 } ^ { + 6 . 1 5 }$ </td><td> $- 0 . 0 6 5 _ { - . 0 4 0 } ^ { + . 0 5 7 }$ </td><td>0.335</td><td>3.67</td><td>4</td></tr><tr><td>NRM (ours)</td><td> $3 0 . 6 7 _ { - 0 . 9 3 } ^ { + 3 . 8 0 } 0 . 2 8 2 _ { - . 1 6 8 } ^ { + . 0 2 0 }$ </td><td></td><td>0.722</td><td></td><td> $2 4 . 3 2 _ { - 6 . 1 8 } ^ { + 3 . 2 6 } 0 . 4 1 5 _ { - . 0 6 7 } ^ { + . 0 7 2 }$ </td><td>0.829</td><td> $2 9 . 7 4 _ { - 0 . 9 8 } ^ { + 4 . 8 2 }$ </td><td> $0 . 1 2 3 _ { - . 1 6 1 } ^ { + . 2 6 5 }$ </td><td>0.434</td><td>2.11</td><td>1</td></tr></table>

**Scientific implications.** The NRM extends the explanatory scope of sequential sampling from predefined stimulus dimensions to naturalistic sensory input. Classical models offer interpretable decision variables but require inputs to be summarised in advance, whilst image-computable approaches generally lack an explicit stochastic accumulation-to-threshold mechanism. By learning stimulus-conditioned drift, diffusion and threshold from joint choice-and-RT data, the NRM allows a perceptual scientist to examine how stimulus content shapes evidence accumulation, its variability and the criterion for commitment within a common generative account. This extends sequential sampling beyond descriptions of controlled stimulus conditions towards predictions and experimentally testable hypotheses about naturalistic perception, encompassing both what is chosen and the temporal structure of responses. The scientific opportunity is to ask how decision dynamics depend on sensory content without first prescribing a hand-crafted descriptive axis.

**Extensions.** Several extensions follow naturally from the NRM formulation. Currently, trials and choices are modelled as independent; choice dependence is a straightforward extension (e.g. via feedforward inhibition), while a recurrent history state could capture dependencies across trials and a temporal/cascaded encoder could model the gradual emergence of sensory evidence, even for static stimuli [Iuzzolino et al., 2021]. The NRM could be extended to address bistable perception, binocular rivalry and ambiguous figures (e.g. Necker cube) through switching dynamics involving competition, noise and slow adaptation [Shpiro et al., 2009]. The conditioning interface could further incorporate linguistic representations and neural signals (EEG/fMRI), enabling language-based decisions and neurally informed behavioural modelling [Ratcliff et al., 2004, Nunez et al., 2017, Turner et al., 2015]. Finally, dynamically conditioning accumulation on task goals, attention and sensory input could capture selective evidence sampling [Li et al., 2026] and support modelling of attentional control during visual exploration [Cartella et al., 2025, D’Amelio et al., 2026].

**Limitations and Broader impacts.** Although the NRM achieves the best average rank on each benchmark, our results show that some baselines may retain advantages on particular metrics. For instance, on the SC task, classical models achieve lower RT-distribution NLL and on SATBench, the NRM captures the overall speed–accuracy trade-off with moderate category-wise correlation. Human-like choice behaviour is also not perfectly reproduced: AUC exceeds human values on SC and RDM, as do accuracy and $\kappa _ { \mathrm { a c c } }$ on RDM. Moreover, the neural correspondences in Appendix E remain interpretive, and biological plausibility must be assessed separately for inference and learning as the training-only surrogate and global stochastic-adjoint backpropagation lack an established neural implementation. Reward-modulated three-factor plasticity, online eligibility traces, feedback-alignment or predictive-coding approximations are possible alternatives to the learning rule. Regarding broader impacts, the NRM serves primarily as a research tool. Its real-world influence is indirect and hinges on practical applications, such as designing user interfaces tailored to human cognitive constraints.

## Acknowledgements

This work was supported by the University of Milan. The authors declare no competing interests and received no third-party support in connection with this work.

## References

E. H. Adelson and J. R. Bergen. Spatiotemporal energy models for the perception of motion. Journal of the Optical Society of America A, 2(2):284–299, 1985.

J. Boelts, J.-M. Lueckmann, R. Gao, and J. H. Macke. Flexible and efficient simulation-based inference for models of decision-making. Elife, 11:e77220, 2022.

R. Bogacz, E. Brown, J. Moehlis, P. Holmes, and J. D. Cohen. The physics of optimal decision making: a formal analysis of models of performance in two-alternative forced-choice tasks. Psychological review, 113(4):700, 2006.

K. H. Britten, M. N. Shadlen, W. T. Newsome, and J. A. Movshon. Responses of neurons in macaque MT to stochastic motion signals. Visual Neuroscience, 10(6):1157–1169, 1993.

S. D. Brown and A. Heathcote. The simplest complete model of choice response time: Linear ballistic accumulation. Cognitive psychology, 57(3):153–178, 2008.

G. Cartella, V. Cuculo, A. D’Amelio, M. Cornia, G. Boccignone, and R. Cucchiara. Modeling human gaze behavior with diffusion models for unified scanpath prediction. In 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pages 16206–16216. IEEE, 2025.

Y.-A. Cheng, I. F. Rodriguez, S. Chen, K. Kar, T. Watanabe, and T. Serre. Rtify: Aligning deep neural networks with human behavioral decisions. Advances in Neural Information Processing Systems, 37:130485–130510, 2024.

A. Cochrane, C. R. Sims, V. R. Bejjanki, C. S. Green, and D. Bavelier. Multiple timescales of learning indicated by changes in evidence-accumulation processes during perceptual decision-making. npj Science of Learning, 8(1):19, 2023.

M. R. Cohen and A. Kohn. Measuring and interpreting neuronal correlations. Nature Neuroscience, 14(7):811–819, 2011.

F. C. Collins and G. E. Kimball. Diffusion-controlled reaction rates. Journal of Colloid Science, 4(4): 425–437, 1949.

K. Cranmer, J. Brehmer, and G. Louppe. The frontier of simulation-based inference. Proceedings of the National Academy of Sciences, 117(48):30055–30062, 2020.

L. Ding and J. I. Gold. Caudate encodes multiple computations for perceptual decisions. Journal of Neuroscience, 30(47):15747–15759, 2010.

J. S. Duffy, M. A. Bellgrove, P. R. Murphy, and R. G. O’Connell. Disentangling sources of variability in decision-making. Nature Reviews Neuroscience, 26(5):247–262, 2025.

A. D’Amelio, S. Patania, L. Annese, and G. Boccignone. Eyegent: Visual attention orchestration on concepts. International Journal of Computer Vision, 134(11):493, 2026. ISSN 1573-1405. doi: 10.1007/s11263-026-03042-4.

B. Efron and R. J. Tibshirani. An introduction to the bootstrap. Chapman and Hall/CRC, 1994.

A. Fengler, L. N. Govindarajan, T. Chen, and M. J. Frank. Likelihood approximation networks (lans) for fast inference of simulation models in cognitive neuroscience. Elife, 10:e65074, 2021.

B. U. Forstmann, G. Dutilh, S. Brown, J. Neumann, D. Y. von Cramon, K. R. Ridderinkhof, and E.-J. Wagenmakers. Striatum and pre-SMA facilitate decision-making under time pressure. Proceedings of the National Academy of Sciences, 105(45):17538–17542, 2008.

L. Goetschalckx, L. N. Govindarajan, A. Karkada Ashok, A. Ahuja, D. Sheinberg, and T. Serre. Computing a human-like reaction time metric from stable recurrent vision models. Advances in neural information processing systems, 36:14338–14365, 2023.

J. I. Gold and M. N. Shadlen. The neural basis of decision making. Annu. Rev. Neurosci., 30(1): 535–574, 2007.

R. L. T. Goris, J. A. Movshon, and E. P. Simoncelli. Partitioning neuronal variability. Nature Neuroscience, 17(6):858–865, 2014.

C. S. Green, A. Pouget, and D. Bavelier. Improved probabilistic inference as a general learning mechanism with action video games. Current Biology, 20(17):1573–1579, 2010.

V. Guan, J. Janssen, H. Rahmani, A. Warren, S. Zhang, E. Robeva, and G. Schiebinger. Identifying drift, diffusion, and causal structure from temporal snapshots. arXiv preprint arXiv:2410.22729, 2024.

A. Gupta, R. Bansal, H. Alashwal, A. S. Kacar, F. Balci, and A. A. Moustafa. Neural substrates of the drift-diffusion model in brain disorders. Frontiers in Computational Neuroscience, 15:678232, 2022.

M. U. Gutmann and J. Corander. Bayesian optimization for likelihood-free inference of simulatorbased statistical models. Journal of Machine Learning Research, 17(125):1–47, 2016.

D. P. Hanes and J. D. Schall. Neural control of voluntary movement initiation. Science, 274(5286): 427–430, 1996.

T. D. Hanks and C. Summerfield. Perceptual decision making in rodents, monkeys, and humans. Neuron, 93(1):15–31, 2017.

H. R. Heekeren, S. Marrett, and L. G. Ungerleider. The neural systems that mediate human perceptual decision making. Nature reviews neuroscience, 9(6):467–479, 2008.

W. Hoeffding. Probability inequalities for sums of bounded random variables. Journal of the American Statistical Association, 58(301):13–30, 1963.

G. Huang, D. Chen, T. Li, F. Wu, L. Van Der Maaten, and K. Q. Weinberger. Multi-scale dense networks for resource efficient image classification. arXiv preprint arXiv:1703.09844, 2017.

S. A. Isaacson, A. J. Mauro, and J. Newby. Uniform asymptotic approximation of diffusion to a small target: Generalized reaction models. Physical Review E, 94(4):042414, 2016.

M. Iuzzolino, M. C. Mozer, and S. Bengio. Improving anytime prediction with parallel cascaded networks and a temporal-difference loss. Advances in Neural Information Processing Systems, 34: 27631–27644, 2021.

P. I. Jaffe, G. X. Santiago-Reyes, R. J. Schafer, P. G. Bissett, and R. A. Poldrack. An imagecomputable model of speeded decision-making. Elife, 13:RP98351, 2025.

H. R. Johnson, A. N. Krouglova, H. Vafaii, J. L. Yates, and P. J. Gonçalves. Inferring response times of perceptual decisions with poisson variational autoencoders. arXiv preprint arXiv:2511.11480, 2025.

K. Kar, J. Kubilius, K. Schmidt, E. B. Issa, and J. J. DiCarlo. Evidence that recurrent circuits are critical to the ventral stream’s execution of core object recognition behavior. Nature Neuroscience, 22(6):974–983, 2019.

I. Karatzas and S. E. Shreve. Brownian Motion and Stochastic Calculus. Springer, 2nd edition, 1991.

P. Kidger. On neural differential equations. arXiv preprint arXiv:2202.02435, 2022.

P. Kidger, J. Foster, X. C. Li, and T. Lyons. Efficient and accurate gradients for neural sdes. In M. Ranzato, A. Beygelzimer, Y. Dauphin, P. Liang, and J. W. Vaughan, editors, Advances in Neural Information Processing Systems, volume 34, pages 18747–18761. Curran Associates, Inc., 2021.

P. E. Kloeden and E. Platen. Numerical Solution of Stochastic Differential Equations. Springer, 1992.

A. X. Li, B. Chan, S. Donets, S. E. Boettcher, and L. T. Hunt. Covert attention dynamically shapes decision making. eLife, 15, 2026.

X. Li, T.-K. L. Wong, R. T. Q. Chen, and D. Duvenaud. Scalable gradients for stochastic differential equations. International Conference on Artificial Intelligence and Statistics, 2020.

D. Linsley, J. Kim, V. Veerabadran, C. Windolf, and T. Serre. Learning long-range spatial dependencies with horizontal gated recurrent units. Advances in neural information processing systems, 31, 2018.

C.-C. Lo and X.-J. Wang. Cortico-basal ganglia circuit mechanism for a decision threshold in reaction time tasks. Nature Neuroscience, 9(7):956–963, 2006.

M. D. Nunez, J. Vandekerckhove, and R. Srinivasan. How attention influences perceptual decision making: Single-trial eeg correlates of drift-diffusion model parameters. Journal of mathematical psychology, 76:117–130, 2017.

R. G. O’Connell and S. P. Kelly. Neurophysiology of human perceptual decision-making. Annual Review of Neuroscience, 44:495–516, 2021.

R. G. O’Connell, P. M. Dockree, and S. P. Kelly. A supramodal accumulation-to-bound signal that determines perceptual decisions in humans. Nature Neuroscience, 15(12):1729–1735, 2012.

R. G. O’Connell, M. N. Shadlen, K. Wong-Lin, and S. P. Kelly. Bridging neural and computational viewpoints on perceptual decision-making. Trends in Neurosciences, 41(11):838–852, 2018.

Y. Oh, D.-Y. Lim, and S. Kim. Stable neural stochastic differential equations in analyzing irregular time series data. In International Conference on Learning Representations (ICLR), 2024.

M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov, P. Fernandez, D. Haziza, F. Massa, A. El-Nouby, et al. Dinov2: Learning robust visual features without supervision. arXiv preprint arXiv:2304.07193, 2023.

F. Rafiei, M. Shekhar, and D. Rahnev. The neural network rtnet exhibits the signatures of human perceptual decision-making. Nature Human Behaviour, 8(9):1752–1770, 2024.

R. Rajalingham and J. J. DiCarlo. Reversible inactivation of different millimeter-scale regions of primate it results in different patterns of core object recognition deficits. Neuron, 102(2): 493–505.e5, 2019.

R. Ratcliff. A theory of memory retrieval. Psychological Review, 85(2):59–108, 1978.

R. Ratcliff and G. McKoon. The diffusion decision model: theory and data for two-choice decision tasks. Neural computation, 20(4):873–922, 2008.

R. Ratcliff, P. Gomez, and G. McKoon. A diffusion model account of the lexical decision task. Psychological review, 111(1):159, 2004.

J. D. Roitman and M. N. Shadlen. Response of neurons in the lateral intraparietal area during a combined visual discrimination reaction time task. Journal of Neuroscience, 22(21):9475–9489, 2002.

J. N. Rouder, J. M. Province, R. D. Morey, P. Gomez, and A. Heathcote. The lognormal race: A cognitive-process model of choice and latency with desirable psychometric properties. Psychometrika, 80(2):491–513, 2015.

M. Schrimpf, J. Kubilius, M. J. Lee, N. A. R. Murty, R. Ajemian, and J. J. DiCarlo. Integrative benchmarking to advance neurally mechanistic models of human intelligence. Neuron, 108(3): 413–423, 2020.

M. Shinn, N. H. Lam, and J. D. Murray. A flexible framework for simulating and fitting generalized drift-diffusion models. ELife, 9:e56938, 2020.

A. Shpiro, R. Moreno-Bote, N. Rubin, and J. Rinzel. Balance between noise and adaptation in competition models of perceptual bistability. Journal of computational neuroscience, 27(1):37–54, 2009.

A. Singer, Z. Schuss, A. Osipov, and D. Holcman. Partially reflected diffusion. SIAM Journal on Applied Mathematics, 68(3):844–868, 2008.

I. Sofer, S. M. Crouzet, and T. Serre. Explaining the timing of natural scene understanding with a computational model of perceptual categorization. PLoS Computational Biology, 11(9):e1004456, 2015.

C. J. Spoerer, T. C. Kietzmann, J. Mehrer, I. Charest, and N. Kriegeskorte. Recurrent neural networks can explain flexible trading of speed and accuracy in biological vision. PLoS computational biology, 16(10):e1008215, 2020.

N. A. Steinemann, G. M. Stine, E. M. Trautmann, A. Zylberberg, D. M. Wolpert, and M. N. Shadlen. Direct observation of the neural computations underlying a single decision. eLife, 12:RP90859, 2024.

G. M. Stine, E. M. Trautmann, D. Jeurissen, and M. N. Shadlen. A neural mechanism for terminating decisions. Neuron, 111(16):2601–2613, 2023.

A. Subramanian, S. Price, O. Kumbhar, E. Sizikova, N. J. Majaj, and D. G. Pelli. Benchmarking the speed–accuracy tradeoff in object recognition by humans and neural networks. Journal of vision, 25(1):4–4, 2025.

D. Thura and P. Cisek. The basal ganglia do not select reach targets but control the urgency of commitment. Neuron, 95(5):1160–1170.e5, 2017.

D. Thura, J.-F. Cabana, A. Feghaly, and P. Cisek. Integrated neural dynamics of sensorimotor decisions and actions. PLOS Biology, 20(12):e3001861, 2022.

G. Tillman, T. Van Zandt, and G. D. Logan. Sequential sampling models without random betweentrial variability: The racing diffusion model of speeded decision making. Psychonomic Bulletin & Review, 27(5):911–936, 2020.

B. M. Turner, L. van Maanen, and B. U. Forstmann. Informing cognitive abstractions through neuroimaging: The neural drift diffusion model. Psychological Review, 122(2):312–336, 2015.

B. Tzen and M. Raginsky. Neural stochastic differential equations: Deep latent Gaussian models in the diffusion limit. arXiv preprint arXiv:1905.09883, 2019.

A. Virmaux and K. Scaman. Lipschitz regularity of deep neural networks: analysis and efficient estimation. In Advances in Neural Information Processing Systems (NeurIPS), 2018.

Z. Wen, J. Skaza, S. Murlidaran, W. Y. Wang, and M. P. Eckstein. Predicting reaction time to comprehend scenes with foveated scene understanding maps. arXiv preprint arXiv:2505.12660, 2025.

J. Xiao, J. Hays, K. A. Ehinger, A. Oliva, and A. Torralba. Sun database: Large-scale scene recognition from abbey to zoo. In 2010 IEEE computer society conference on computer vision and pattern recognition, pages 3485–3492. IEEE, 2010.

D. L. K. Yamins, H. Hong, C. F. Cadieu, E. A. Solomon, D. Seibert, and J. J. DiCarlo. Performanceoptimized hierarchical models predict neural responses in higher visual cortex. Proceedings of the National Academy of Sciences, 111(23):8619–8624, 2014.

M. M. Yartsev, T. D. Hanks, A. M. Yoon, and C. D. Brody. Causal contribution and dynamical encoding in the striatum during evidence accumulation. eLife, 7:e34929, 2018.

L. Zhang, Z. Tan, J. Song, J. Chen, C. Bao, and K. Ma. Scan: A scalable neural networks framework towards compact and efficient models. Advances in Neural Information Processing Systems, 32, 2019.

## A Theoretical analysis of the Neural Race Model

This appendix provides the technical backbone for the claims made in Section 2. The picture is straightforward: a smooth threshold of width $1 / \kappa$ converts a hard race, non-differentiable but classical, into a differentiable pipeline that we can train through end-to-end; everything below quantifies the price of that smoothing and the conditions under which the smoothed object recovers the classical one. We establish six results, one per subsection: (Section A.1) the neural SDE (1) is well posed and the Euler–Maruyama discretisation converges strongly; (Section A.2) the soft first-passage density of (6) converges to the true hitting-time density; (Section A.3) the parameter triple $( f _ { \theta } , g _ { \phi } , \Theta )$ is identifiable from the joint RT–choice distribution up to a single scaling symmetry, fixed by a canonical gauge; (Section A.4) a closely related per-trajectory surrogate (stopped accumulator, softmax inside the Monte Carlo average) recovers the classical race-model choice distribution in the joint limit, and differs from the implementation form (7)–(8) only by a uniformly bounded training-time bias; (Section A.5) the stochastic-adjoint gradient estimator is unbiased at finite $\kappa ,$ with an explicit bias– variance trade-off in $\kappa ;$ and (Section A.6) the Monte Carlo variance of the FPT estimator decays as $1 / \sqrt { M }$ , justifying the empirical choice $M \approx 1 0 0$

## A.1 Well-posedness of the neural SDE and Euler–Maruyama convergence

Strong existence of neural SDEs under Lipschitz and linear-growth coefficients, and strong $L ^ { 2 }$ convergence of the Euler–Maruyama scheme at rate $\sqrt { \Delta t } ,$ are by now standard background in the neural-SDE literature [Tzen and Raginsky, 2019, Li et al., 2020, Kidger, 2022, Oh et al., 2024], all of which take the underlying classical results of Karatzas and Shreve [1991, Thm. 5.2.9] and Kloeden and Platen [1992, Thm. 10.2.2] as given. We therefore record only the regularity assumption under which they apply to the NRM, including one NRM-specific item — uniform ellipticity (A4), required by the parabolic Schauder estimate in Section A.2.

**Assumption 1** (Neural-network regularity). For every fixed $\mathbf { c } \in \mathbb { R } ^ { D }$ , both $f _ { \theta } ( \cdot , \cdot , \mathbf { c } ) \colon [ 0 , t _ { \operatorname* { m a x } } ] \times$ $\mathbb { R } ^ { N } \rightarrow \mathbf { \dot { \mathbb { R } } } ^ { N }$ and $\left[ g _ { \phi } ( \cdot , \cdot , \mathbf { c } ) \colon [ 0 , t _ { \operatorname* { m a x } } \right] \overset { c } { \times } \mathbb { R } ^ { N } \overset { \prime } { \to } \mathbb { R } ^ { N \times N }$ satisfy: (A1) every activation is $L _ { a } .$ Lipschitz with L<sub>a</sub> < ∞ (ReLU, Leaky-ReLU, tanh, sigmoid, softplus, GELU all qualify); (A2) every weight matrix $W _ { \ell }$ has bounded operator norm $\| \widetilde { W _ { \ell } \| _ { \operatorname { o p } } } \leq B _ { \ell } < \infty$ and every bias is bounded; (A3) any explicit time input is a Lipschitz function of $t \in [0, t_{ max }]; ( A 4)$ the diagonal entries of $g _ { \phi }$ are post-processed through a softplus, and there exists a constant $c _ { g } > 0$ such that $g _ { \phi } g _ { \phi } ^ { \top } \succeq c _ { g }  { \mathop { { I } _ { { N } } } }$ uniformly in $\begin{array} { r } { ( t , x , \mathbf { c } ) \; \mathrm { o n } \; [ 0 , t _ { \mathrm { m a x } } ] \times \mathbb { R } ^ { N } \times \mathbb { R } ^ { D } } \end{array}$ (uniform ellipticity).

**Consequences.** Conditions (A1)–(A3) imply that $f _ { \theta }$ and $g _ { \phi }$ are globally Lipschitz with linear growth on $\mathbb { R } ^ { N }$ (cf. Virmaux and Scaman, 2018); the SDE (1) therefore admits a unique strong solution on $[ 0 , t _ { \mathrm { m a x } } ]$ and the Euler–Maruyama scheme converges in strong $L ^ { 2 }$ norm at rate $\sqrt { \Delta t } ,$ with constant depending only on the Lipschitz and growth constants and $\mathbb { E } \| \mathbf { x } _ { 0 } \| ^ { 2 }$ . Such conditions, together with (A4), are the only inputs used downstream.

## A.2 Weak convergence of the soft FPT density

Let $p ^ { * } ( t )$ denote the true first-passage-time density of (1) under the hard absorbing boundary $\Sigma =$ $\{ x : \operatorname { m a x } _ { i } x ^ { ( i ) } \geq \Theta ( \mathbf { c } ) \}$ , and let $p _ { \kappa } ^ { ( \Delta t ) } ( t ) = p _ { \mathrm { F P T } } ^ { ( b ) } ( t )$ denote the empirical soft FPT density produced by (6) at sharpness $\kappa ,$ Euler step $\Delta t ,$ and M Monte Carlo replicas.

**Key idea.** We replace the hard absorbing threshold by a sticky layer of width $1 / \kappa .$ Particles fall into the layer at finite speed; the time they fall is the soft FPT, and as the layer thins to zero $( \kappa \to \infty )$ the catch becomes instantaneous and the soft density becomes the true one. The bound below counts the three ways this picture is approximate: the layer is still finite, the time grid is still discrete, and we still average over finitely many particles.

**Reaction-diffusion reading of the soft-crossing scheme.** The soft-crossing pipeline of Eqs. (3)–(4) is the training-time approximation in which the hard absorbing boundary Σ is replaced by a smooth, position-dependent annihilation rate. Concretely, the per-step soft sink $\begin{array} { r } { \dot { k _ { \kappa } } ( x ) = \sum _ { i } \sigma \big ( \kappa ( x ^ { ( i ) } - \Theta ) \big ) } \end{array}$ enters the Fokker–Planck equation as a bounded reaction term:

$$
\partial _ { t } \rho _ { \kappa } \: = \: \mathcal { L } ^ { * } \rho _ { \kappa } - k _ { \kappa } ( x ) \: \rho _ { \kappa } , \qquad \mathcal { L } ^ { * } = - \nabla \cdot ( f _ { \theta } \cdot ) + { \textstyle \frac { 1 } { 2 } } \: \partial _ { i } \partial _ { j } \big ( ( g _ { \phi } g _ { \phi } ^ { \top } ) _ { i j } \cdot \big ) .\tag{11}
$$

This is a classical partially-absorbing-boundary problem in reaction kinetics. In the limit $\kappa \rightarrow$ $\infty ,$ the soft sink concentrates onto Σ as a Robin-type boundary condition with diverging surface reaction velocity, which collapses to the Dirichlet condition $\rho _ { \infty } \big | _ { \Sigma } ^ { \cdot } = 0$ . The associated reaction flux $\begin{array} { r } { \int k _ { \kappa } ( x )   \rho _ { \kappa } ( x , t ) } \end{array}$ dx converges to the boundary flux of the hard problem,

$$
\begin{array} { r } { J ^ { * } ( t ) \; = \; - \frac { 1 } { 2 } \left( g _ { \phi } g _ { \phi } ^ { \top } \right) \nabla \rho ^ { * } \big | _ { \Sigma } \; = \; p ^ { * } ( t ) , } \end{array}
$$

which by a textbook identity is the FPT density. This is the Smoluchowski / Collins–Kimball partial-absorption construction [Collins and Kimball, 1949], in the modern PDE/SDE form of partial reflection at a Robin boundary [Singer et al., 2008] and uniform-asymptotic FPT analysis [Isaacson et al., 2016]; the soft pipeline is its finite-κ regularisation.

The advantage of this reading is that the structure of the error is transparent before any numericalanalysis machinery is invoked: the only sources of bias are the finite reaction velocity $( \kappa < \infty$ , sink not yet Dirichlet), the lattice approximation of $(11) \left( \Delta t > 0 \right)$ , and finite-sample noise on the reaction flux $( M < \infty )$ . Each of the three terms below has a direct physical interpretation.

**Theorem 1** (Weak convergence of the soft FPT density). Under Assumption 1, for every bounded Lipschitz test function $\tilde { \varphi \in C _ { b } ^ { 1 } } ( [ 0 , t _ { \operatorname* { m a x } } ] )$ ,

$$
\Big | \mathop { \mathbb { E } } \int \varphi ( t ) \mathop { p _ { \kappa } ^ { ( \Delta t ) } } ( t ) \mathop { \mathrm { d } { t } } - \int \varphi ( t ) \mathop { p ^ { * } ( t ) } \mathop { \mathrm { d } { t } } \Big | \; \leq \; C _ { 1 } \: \sqrt { \Delta t } + \frac { C _ { 2 } } { \kappa } + \frac { C _ { 3 } } { \sqrt { M } } ,\tag{12}
$$

with constants $C _ { 1 } , C _ { 2 } , C _ { 3 }$ depending on $\| \varphi \| _ { C ^ { 1 } }$ , the Lipschitz and growth constants $o f ( f _ { \theta } , g _ { \phi } )$ , and sup<sub>t</sub> $\rho ^ { * } ( \Theta , t )$ , the marginal density of $X _ { t }$ at the absorbing boundary.

Proof sketch. We decompose the total error into three physically distinct contributions, each controlled on its own. Let $J ^ { * }$ denote the hard boundary flux defined above, and let $J _ { \kappa }$ and $J _ { \kappa } ^ { \Delta t }$ denote, respectively, its soft-sink and soft-sink-plus-Euler approximations.

(i) Boundary-layer (sharpness) bias $( J _ { \kappa } - J ^ { * } )$ The soft pipeline replaces the indicator of the crossing event by a sigmoid smoothed in the spatial variable along the boundary normal; we control the resulting density bias by passing to the cumulative distribution function (CDF), bounding the CDF bias pointwise in t via the law of the running maximum, and converting back to a density bound by integration by parts. No path-derivative or boundary-velocity estimate is invoked.

Step (i.a): CDF-level representation. Let $M _ { t } ^ { * }   : =   \operatorname { s u p } _ { s \in [ 0 , t ] }$ maxi ${ { X } _ { s } ^ { ( i ) } }$ denote the running maximum of the accumulator process, with $\tau ^ { * } = \operatorname* { i n f } \{ t : \dot { M _ { t } ^ { * } } \stackrel { \cdot } { \geq } \Theta \}$ the true first-passage time, and define

$$
F ^ { * } ( t ) \; : = \; \mathbb { P } ( \tau ^ { * } \leq t ) \; = \; \mathbb { P } ( M _ { t } ^ { * } \geq \Theta ) , \qquad \hat { F } _ { \kappa } ( t ) \; : = \; \mathbb { E } \big [ \sigma \big ( \kappa ( M _ { t } ^ { * } - \Theta ) \big ) \big ] ,\tag{13}
$$

the hard and (population-level) soft CDFs respectively. We must relate the implementation estimator to $\hat { F } _ { \kappa }$ with care: the clamped positive increments $\Delta P ^ { ( b , m ) } ( t _ { j } ) = \operatorname* { m a x } \{ P _ { \operatorname { c r o s s } } ^ { ( b , m ) } ( t _ { j } ) -$ $\overline { { P _ { \operatorname { c r o s s } } ^ { ( b , m ) } ( t _ { j - 1 } ) } } , 0 \}$ in Eq. (5) measure the positive variation of $\begin{array} { r } { Y _ { t } ^ { ( b , m ) } \stackrel { \cdot } { : = } \sigma ( \kappa ( \operatorname* { m a x } _ { i } X _ { t } ^ { ( b , m , i ) } - } \end{array}$ Θ)), not the running-supremum process $\textstyle \operatorname* { s u p } _ { s \leq t } Y _ { s } ^ { ( b , m ) } \; = \; \sigma ( \kappa ( M _ { t } ^ { * ( b , m ) }   -   \Theta ) )$ . The two coincide path-by-path when $Y$ is monotone non-decreasing on $[ 0 , t ] ,$ , but for fluctuating $Y$ the positive variation is strictly larger; in continuous time it is in fact unbounded for a non-degenerate diffusion. The two are reconciled in three steps. (a) Once a trajectory has crossed strongly into the saturated region $\{ \sigma ( \kappa ( \cdot - \Theta ) )   \approx   1 \}$ , Y is squeezed against the upper barrier and its small fluctuations contribute positive variation of order $\sigma ^ { \prime } ( \kappa \xi ) \cdot \kappa \left| \Delta X \right| = O ( \kappa   e ^ { - \kappa \xi } )$ per excursion of size $| \Delta X |$ , which is exponentially suppressed in the saturation region. (b) In the boundary layer $\{ | x \dot { - } \Theta | \leq 1 / \kappa \}$ the residual fluctuation contributes a positive-variation correction; this correction is exactly the local-time-at-the-boundary contribution that the same $1 / \kappa$ boundary-layer estimate of step (i.c) controls. (c) After normalisation by the total mass in Eq. (6), both numerator and denominator share the same boundary-layer correction, and the ratio $p _ { \mathrm { F P T } } ^ { ( b ) } ( t _ { j } )$ converges weakly to $p _ { \kappa } ^ { \mathrm { p o p } } ( t ) : = \mathrm { d } \hat { F } _ { \kappa } / \mathrm { d } t \; \mathsf { a s } \; ( M \to \infty , \Delta t \to 0 )$ , with an extra additive contribution absorbed into the same $C _ { 2 } / \kappa$ term derived below. A fully rigorous proof of (a)–(c) would require a careful Itô–Tanaka local-time analysis at the level $\Theta ;$ we omit the details and record only that (i) contributions to the positive variation outside the boundary layer are

dt.

exponentially suppressed in $\kappa ,$ and (ii) the boundary-layer contribution shares the same $O ( 1 / \kappa )$ scaling as the CDF bias of step $( \mathbf { i } . \mathbf { c } )$ below, so it is absorbed into the constant $C _ { 2 }$ without altering the rate. The residual lattice and Monte Carlo errors are absorbed into terms (ii) and (iii) below. The boundary-layer analysis is therefore the comparison between $p _ { \kappa } ^ { \mathrm { p o p } }$ and $p ^ { * }$

Step $( i . b ) .$ sigmoid–Heaviside $L ^ { 1 }$ closeness. The implementation uses the unshifted sigmoid $\sigma ( \kappa ( \tilde { X } ^ { ( i ) } - \Theta ) )$ in Eq. (3), so the kernel estimate below is given directly, without any auxiliary shift. A direct computation of the deterministic kernel gives

$$
\int _ { - \infty } ^ { \infty } \bigl | \sigma ( \kappa z ) - \mathbf { 1 } \{ z \geq 0 \} \bigr |   \mathrm { d } z \; = \; \frac { 2 \ln 2 } { \kappa } \; \leq \; \frac { C _ { \sigma } } { \kappa } ,\tag{14}
$$

obtained by the substitution $u = \kappa z$ and the symmetry $\begin{array} { r } { 1 - \sigma ( u ) = \sigma ( - u ) { : } \int | \sigma ( \kappa z ) - \mathbf { 1 } \{ z \geq } \end{array}$ $\begin{array} { r } { 0 \} | \mathrm { d } z   =   \frac { 2 } { \kappa } \int _ { 0 } ^ { \infty } \sigma ( - u )   \mathrm { d } u   =   \frac { 2 } { \kappa } \int _ { 0 } ^ { \infty } \frac { e ^ { - u } } { 1 + e ^ { - u } }   \mathrm { d } u   =   \frac { 2 \ln 2 } { \kappa } } \end{array}$ . Equation (14) is the precise sense in which $\sigma ( \kappa \cdot )$ is a mollifier of the Heaviside step of width $O ( 1 / \kappa )$

Step (i.c): pointwise CDF bias. Conditioning on the law of $M _ { t } ^ { * }$ and using (14),

$$
\begin{aligned} { | \hat { F } _ { \kappa } ( t ) - F ^ { * } ( t ) | \; } & { { } = \; \left| \int _ { 0 } ^ { \infty } \bigl [ \sigma ( \kappa ( z - \Theta ) ) - \mathbf { 1 } \{ z \geq \Theta \} \bigr ] \: f _ { M _ { t } ^ { * } } ( z ) \: \mathrm { d } z \right| } \\ { } & { { } \leq \; \| f _ { M _ { t } ^ { * } } \| _ { \infty } \cdot \int \bigl | \sigma ( \kappa u ) - \mathbf { 1 } \{ u \geq 0 \} \bigr | \: \mathrm { d } u \; \leq \; \frac { C _ { \sigma } \: f _ { \max } ^ { * } ( t ) } { \kappa } , } \end{aligned}\tag{15}
$$

where $f _ { M _ { t } ^ { * } }$ is the spatial density of $M _ { t } ^ { * }$ on $\mathbb { R } _ { + }$ and $f _ { \operatorname* { m a x } } ^ { * } ( t )   : =   \| f _ { M _ { t } ^ { * } } \| _ { \infty }$ . Existence and boundedness of $f _ { \mathrm { m a x } } ^ { * } ( t )$ uniformly on $[ 0 , t _ { \mathrm { m a x } } ]$ follow from parabolic Schauder regularity for the absorbed elliptic process under $( \mathrm { A } 4 ) ;$ the killed-process density $\rho ^ { * }$ is $C ^ { 1 , \alpha }$ up to $\Sigma$ with bounded boundary trace, so $f _ { M _ { t } ^ { * } } ( z )$ is controlled by the boundary flux of the level-z killed process, with su $\operatorname { p } _ { z , t } f _ { M _ { t } ^ { * } } ( z ) \leq \check { C } ( c _ { g } , t _ { \operatorname* { m a x } } ) \cdot \operatorname* { s u p } _ { t } \rho ^ { * } ( \Theta , t ) < \infty$ [Karatzas and Shreve, 1991, §5]. No path-derivative or boundary-velocity object enters (15).

Step (i.d): density bias by integration by parts. For $\varphi \in C _ { b } ^ { 1 } ( [ 0 , t _ { \operatorname* { m a x } } ] )$ , since $p _ { \kappa } ^ { \mathrm { p o p } } = \hat { F } _ { \kappa } ^ { \prime }$ and $\bar { p ^ { * } } = ( F ^ { * } ) ^ { \prime }$ in the distributional sense,

$$
\int _ { 0 } ^ { t _ { \operatorname* { m a x } } } \varphi ( t ) \big ( p _ { \kappa } ^ { \operatorname { p o p } } - p ^ { * } \big ) ( t ) \operatorname { d }  t \; = \; \big [ \varphi ( t ) ( \hat { F } _ { \kappa } - F ^ { * } ) ( t ) \big ] _ { 0 } ^ { t _ { \operatorname* { m a x } } } \; - \; \int _ { 0 } ^ { t _ { \operatorname* { m a x } } } \varphi ^ { \prime } ( t ) ( \hat { F } _ { \kappa } - F ^ { * } ) ( t ) \operatorname { d }  t .\tag{16}
$$

Both terms are bounded uniformly by (15), yielding the stated $1 / \kappa$ rate with

$$
C _ { 2 } \; = \; C _ { \sigma } \left( 1 + t _ { \operatorname* { m a x } } \right) \| \varphi \| _ { C ^ { 1 } } \cdot \operatorname* { s u p } _ { t \leq t _ { \operatorname* { m a x } } } f _ { \operatorname* { m a x } } ^ { * } ( t ) .
$$

The two ingredients are therefore (a) a deterministic kernel estimate (14) that does not touch the diffusion, and (b) a uniform spatial-density bound for the running maximum, which is a standard parabolic-regularity statement under $( \dot { \mathbf { A } } 4 )$ . Conditioning on $\tau ^ { * }$ is implicit only through $F ^ { * } ( t ) = \widetilde { \mathbb { P } } ( M _ { t } ^ { * } \geq \Theta )$ . The same $1 / \kappa$ rate is reached by uniform matched asymptotics on the Robin boundary: Isaacson et al. [2016, Principal Result 3, Eq. 2.47] give an analogous bound at order $O ( \varepsilon ^ { 2 } )$ in the reactivity scale, of which (15) is the running-maximum CDF specialisation.

(ii) Lattice (discretisation) error $( J _ { \kappa } ^ { \Delta t } - J _ { \kappa } )$ Once the sink is bounded and smooth, (11) is a standard parabolic PDE and the Euler scheme is a weak-order-one integrator for it [Kloeden and Platen, 1992, Chap. 14]. The Talay–Tubaro expansion gives a $\sqrt { \Delta t }$ weak error in expectations of $C ^ { 1 }$ test functions. The constant $C _ { 1 }$ in this expansion is controlled by derivatives of the Kolmogorov backward solution, which inherit derivatives of the sink: $\| D ^ { j } \vec { k _ { \kappa } } \| _ { \infty } = O ( \kappa ^ { j - 1 } )$ for $j \geq 1$ . The constant is therefore not uniform in κ; a careful tracking through the Talay–Tubaro estimate gives $C _ { 1 } = \tilde { C } _ { 1 } \left( 1 + \kappa ^ { q } \right)$ for some $q \leq 2$ depending on the order of derivatives required by the weak-error stencil, with $\tilde { C } _ { 1 }$ depending only on $\| \varphi \| _ { C ^ { 1 } }$ and on the Lipschitz and growth constants of $( f _ { \theta } , g _ { \phi } )$ . Equivalently, the lattice error is bounded by $\tilde { C } _ { 1 } ( 1   +   \kappa ^ { q } ) \sqrt { \Delta t }$ , and the joint bias–variance optimum in Remark $\mathrm { A } . 2$ below is then $\kappa ^ { \star } \sim M ^ { 1 / ( 2 q + 3 ) }$ , recovering $\kappa ^ { \star } \sim M ^ { 1 / 3 }$ in the constant-coefficient regime where $q = 0$

(iii) Shot noise $( \widehat { J } _ { \kappa } ^ { \Delta t }   -   J _ { \kappa } ^ { \Delta t } )$ The Monte Carlo estimator $\begin{array} { r } { \frac { 1 } { M } \sum _ { m } \Delta P ^ { ( b , m ) } ( t _ { j } ) } \end{array}$ in (6) replaces the deterministic flux $J _ { \kappa } ^ { \Delta t }$ by an average over M independent realisations of the sink-killed SDE. Each $\Delta P ^ { ( b , m ) } ( t _ { j } ) \stackrel { \kappa } { \in } [ 0 , 1 ]$ , so Hoeffding’s inequality gives bin-wise standard deviation $\leq 1 / ( 2 { \sqrt { M } } )$ and a weak-norm error $C _ { 3 } / \sqrt { M }$ with $C _ { 3 } = \| \varphi \| _ { \infty } \sqrt { t _ { \mathrm { m a x } } }$

The triangle inequality combines the three to give (12).

Remark (Physical reading of the bound). The three terms in (12) have direct physical counterparts: $1 / \kappa$ is the reaction-velocity bias of a finitely-absorbing boundary, $\sqrt { \Delta t }$ is the lattice error of the Euler integrator for the Fokker–Planck equation, and $1 / \sqrt { M }$ is the shot noise from finite sampling of the reaction flux. The hard FPT density is recovered exactly only in the joint limit “Dirichlet boundary, continuum dynamics, infinite ensemble.”

Remark (Bias–variance trade-off). Combining the reaction-velocity bias $O ( 1 / \kappa )$ with the gradient variance bound of Section A.5 (which scales as $\kappa ^ { 2 } / M )$ , the optimal sharpness for a given simulation budget is $\kappa ^ { \star } \sim M ^ { 1 / 3 }$ when the lattice constant $C _ { 1 }$ is κ-uniform (constant-coefficient regime); for genuinely state-dependent neural-network coefficients the optimum becomes $\kappa ^ { \star } \sim M ^ { 1 / ( 2 q + 3 ) }$ as discussed in step (ii) of the proof above; this is the kernel-smoothing bias–variance scaling for estimating a Dirac functional.

## A.3 Identifiability via linear scaling

**Key idea.** Reaction times do not know what units we used to measure evidence. Doubling the evidence axis doubles the drift, the noise, and the threshold all together, and the FPT distribution is unchanged. Only ratios in noise units (drift-over-noise, threshold-over-noise) are physical; we pick a unit once and call that the gauge.

The classical drift-diffusion model is identifiable only up to a one-parameter scaling symmetry: only the ratios $v / \sigma$ and $a / \sigma$ are identified from RT–choice data [Ratcliff, 1978]. We show that the NRM inherits exactly this symmetry and we propose a canonical gauge choice that breaks it.

The argument relies on the following. (1) The SDE (1) carries a one-parameter dilation symmetry acting linearly on the state X. (2) This symmetry acts on the NRM parameter triple $( f _ { \theta } , g _ { \phi } , \Theta )$ and is the only residual symmetry of the marginal FPT distribution. (3) The choice softmax of (8) carries a free temperature $\alpha$ which absorbs the residual rescaling, so the triple is identifiable only up to the orbit and an explicit gauge condition is required.

**(1) Linear dilation of the SDE.** The integrated form of (1),

$$
X _ { t } \; = \; X _ { 0 } + \int _ { 0 } ^ { t } f _ { \theta } ( s , X _ { s } , \mathbf { c } ) \operatorname { d }  s + \int _ { 0 } ^ { t } g _ { \phi } ( s , X _ { s } , \mathbf { c } ) \operatorname { d }  W _ { s } ,
$$

is covariant under the one-parameter spatial rescaling

$$
X \; \mapsto \; \lambda X , \qquad \lambda > 0 ,\tag{17}
$$

acting trivially on absolute time, provided the coefficients transform covariantly, i.e. as $f _ { \theta } ( t , y , \mathbf { c } ) \mapsto$ $\lambda   \bar { f _ { \theta } ( t , y / \lambda , \mathbf { c } ) }$ and $g _ { \phi } ( t , y , \mathbf { c } ) \mapsto \lambda \thinspace g _ { \phi } ( t , y / \lambda , \mathbf { c } )$ (see Eq. (18) below for the full orbit on the parameter triple). Concretely, if $X _ { t }$ solves the original $\operatorname { S D E } ,$ then $\tilde { X } _ { t } : = \lambda X _ { t }$ solves the rescaled SDE, pathwise: drift and noise increments both scale linearly in X because, evaluated at the rescaled state $\tilde { X } _ { t }$ , the rescaled coefficients return λ times their values at the original state $X _ { t }$ . Physically this is a dimensional rescaling of the evidence axis: the unit of X is unobservable from RT–choice data, since RT measures time and the choice depends only on relative accumulator values. We deliberately do not also rescale time: the FPT distribution is observed in absolute physical time, so any time-rescaling of the FP generator $( z = 2$ Brownian symmetry) is broken by the act of measuring hitting times. The residual symmetry is the spatial dilation alone.

**(2) Action on the NRM parameter triple.** A crossing event $\{ \operatorname { m a x } _ { i } X _ { t } ^ { ( i ) } \geq \Theta \}$ is invariant under (17) if and only if the threshold also rescales as $\Theta \mapsto \lambda \Theta$ . Hence the scaling orbit on the NRM parameter space is

$$
( f _ { \theta } , \thinspace g _ { \phi } , \thinspace \Theta ) \; \longmapsto \; \big ( \lambda \: f _ { \theta } ( \: \cdot , \: \cdot / \lambda , \: \cdot ) , \: \lambda \: g _ { \phi } ( \: \cdot , \: \cdot / \lambda , \: \cdot ) , \: \lambda \: \Theta \big ) , \qquad \lambda > 0 .\tag{18}
$$

The pullback of the spatial argument by $1 / \lambda$ inside $f _ { \theta }$ and $g _ { \phi }$ is required so that, evaluated at the rescaled state ${ \tilde { X } }   =   \lambda X$ , the rescaled coefficients return λ times their original values; this is exactly the identification used in the proof of Lemma 2 below (line $\tilde { f } ( t , y , \mathbf { c } ) = \lambda f ( t , y / \lambda , \mathbf { c } ) )$ . For state-independent (constant) drift and diffusion the pullback is inert and the orbit reduces to the abbreviated form $( \lambda f _ { \theta } , \lambda g _ { \phi } , \lambda \Theta )$ familiar from the classical DDM; for the genuinely state-dependent neural-network coefficients used here the pullback must be retained, since otherwise the orbit fails to act on the SDE by an exact self-similarity. This is the multidimensional generalisation of the classical drift-diffusion linear scaling $( v , \sigma , a ) \mapsto ( \lambda v , \lambda \sigma , \lambda a )$ , which preserves the inverse-Gaussian FPT density and the choice probabilities of the DDM [Ratcliff, 1978, Bogacz et al., 2006].

**Lemma 2** (Scaling preserves the marginal FPT). Under Assumption 1, if two parameter triples $( f , g , \Theta )$ and $( \tilde { f } , \tilde { g } , \tilde { \Theta } )$ lie on the same orbit (18), they induce the same marginal FPT distribution $p ( t \mid \mathbf { c } ) .$

Proof. Let $X _ { t }$ solve the original SDE with coefficients $( f , g )$ and threshold Θ. Define the rescaled path $\tilde { X } _ { t } : = \lambda X _ { t }$ . By Itô’s formula and the linearity of the rescaling,

$$
\operatorname { d } \tilde { X } _ { t } \; = \; \lambda \: f ( t , X _ { t } , \mathbf { c } ) \operatorname { d } t + \lambda \: g ( t , X _ { t } , \mathbf { c } ) \operatorname { d } W _ { t } \; = \; \tilde { f } ( t , \tilde { X } _ { t } , \mathbf { c } ) \operatorname { d } t + \tilde { g } ( t , \tilde { X } _ { t } , \mathbf { c } ) \operatorname { d } W _ { t } ,
$$

provided we identify $\tilde { f } ( t , y , \mathbf { c } ) : = \lambda f ( t , y / \lambda , \mathbf { c } )$ and similarly $\tilde { g } ;$ equivalently, $\tilde { X }$ is the canonical solution under the rescaled coefficients $( \lambda f , \lambda g )$ evaluated at the rescaled state. The hitting event of the rescaled threshold is

$$
\{ \operatorname* { m a x } _ { i } \tilde { X } _ { t } ^ { ( i ) } \geq \tilde { \Theta } \} \; = \; \{ \lambda \operatorname* { m a x } _ { i } X _ { t } ^ { ( i ) } \geq \lambda \operatorname { \Theta } \} \; = \; \{ \operatorname* { m a x } _ { i } X _ { t } ^ { ( i ) } \geq \Theta \} ,
$$

identical pathwise. Hence the first-passage time $\tilde { \tau } \; = \; \tau$ has the same law: the marginal FPT distribution is invariant under the orbit (18) (no time rescaling is required or allowed, absolute hitting time is preserved by the spatial dilation alone). 口

The converse direction, namely, that equal marginal FPT distributions force two parameter triples onto the same orbit (18), is the delicate step. Rather than postulate it as a single assumption, we decompose it into a boundary-identification proposition that we prove, and a boundary-to-bulk hypothesis that we make explicit and discuss. This isolates rigour from modelling assumption and makes precise where the inverse problem for multidimensional absorbed diffusions genuinely begins.

**Stage 1: small-time asymptotics fix the orbit ratios at the starting point.** Stratify the FPT by the index i of the winning accumulator, $\begin{array} { r } { p ^ { ( i ) } ( t \mid \mathbf { c } ) : = \frac { \mathrm { d } } { \mathrm { d } t } \mathbb { P } ( \tau \leq t ,   \mathrm { a r g m a x } _ { j } X _ { \tau } ^ { ( j ) } = i \mid \mathbf { c } ) } \end{array}$ , which is directly observable from the same joint $( t , i )$ data already used by the model likelihood. Wentzell– Freidlin / Varadhan small-time asymptotics for elliptic diffusions with absorbing boundary [Karatzas and Shreve, 1991, §5.7] give

$$
\operatorname* { l i m } _ { t \downarrow 0 } \: - 2 t \: \operatorname { l o g } p ^ { ( i ) } ( t \mid \mathbf { c } ) \; = \; \mathcal { S } _ { i } ( \mathbf { x } _ { 0 } , { \Theta } ; \mathbf { c } ) \; = \; \operatorname* { i n f } _ { { \gamma } } \int _ { 0 } ^ { 1 } \dot { { \gamma } } ^ { \top } ( g g ^ { \top } ) ^ { - 1 } ( { \gamma } , \mathbf { c } ) \: \dot { { \gamma } } \: \mathrm { d } s ,\tag{19}
$$

the infimum taken over absolutely continuous $\gamma : [ 0 , 1 ] \rightarrow \mathbb { R } ^ { N }$ with $\gamma ( 0 ) = \mathbf { x } _ { 0 }$ and $\gamma ( 1 )$ on the i-th face $\{ x ^ { ( i ) } = \Theta \}$ . Under the orbit $(f,g,\Theta) \mapsto (\lambda f,\lambda g,\lambda \Theta)$ the Riemannian metric $\widehat { G } : = ( g g ^ { \top } ) ^ { - 1 }$ rescales as $G \mapsto \lambda ^ { - 2 } G$ while the boundary translates as $\Theta \mapsto \lambda \Theta$ , so $\mathcal { S } _ { i }$ is invariant, consistent with Lemma 2. Crucially, the geodesic action depends on the parameters only through the orbit-invariant ratios $\mathcal { A } ( \mathbf { c } ) = \Theta ( \mathbf { c } \dot { ) } / \| g ( \mathbf { \tilde { x } } _ { 0 } , \mathbf { c } ) \|$ (threshold in noise units at the start) and the dimensionless metric shape $g ( \cdot , \mathbf { c } ) / \| g ( \mathbf { x } _ { 0 } , \mathbf { c } ) \|$ along the geodesic. Higher-order heat-kernel coefficients $( t ^ { - 1 / 2 } ,   t ^ { 0 } ,   t ^ { 1 } )$ couple to the drift via the orbit-invariant combination $f / \| g \| ;$ ; matching them between two candidate triples forces equality of all orbit invariants at $\mathbf { x } _ { 0 }$ and along the optimal corridors to each face. We summarise:

**Proposition 3** (Boundary identification of orbit invariants). Under Assumption 1, the per-choice marginal densities $\{ p ^ { ( i ) } ( t \mid \mathbf { c } ) \} _ { i = 1 } ^ { N }$ 1 determine, for each c, the orbit-invariant boundary observables

$$
\mathcal { A } ( \mathbf { c } ) \; = \; \Theta ( \mathbf { c } ) / \| g ( \mathbf { x } _ { 0 } , \mathbf { c } ) \| , \qquad \Phi ( \mathbf { x } _ { 0 } , \mathbf { c } ) \; = \; f ( \mathbf { x } _ { 0 } , \mathbf { c } ) / \| g ( \mathbf { x } _ { 0 } , \mathbf { c } ) \| ,
$$

together with the metric shape $g / \| g ( \mathbf { x } _ { 0 } , \cdot ) \|$ along the optimal Wentzell–Freidlin corridor to each face.

This recovers, exactly and provably, the classical $v / \sigma ,   a / \sigma$ identification of the 1D DDM [Ratcliff, 1978, Bogacz et al., 2006]: the small-time expansion of the inverse-Gaussian density $\begin{array} { l } { p ( t ) = \frac { a } { \sqrt { 2 \pi \sigma ^ { 2 } t ^ { 3 } } } \thinspace e ^ { - ( a - v t ) ^ { 2 } / ( 2 \sigma ^ { 2 } t ) } } \\ \end{array}$ is $\begin{array} { r } { \log p ( t ) = - a ^ { 2 } / ( 2 \sigma ^ { 2 } t ) - \frac { 3 } { 2 } \log t + a v / \sigma ^ { 2 } - v ^ { 2 } t / ( 2 \sigma ^ { 2 } ) } \end{array}$ + const, whose four leading coefficients depend on $( v , \sigma , a )$ only through $a / \sigma$ and $v / \sigma$ , in agreement with (19).

**Stage 2: from boundary observables to bulk parameters.** Proposition 3 pins down g and Θ in noise units at (and along geodesics from) the starting point. Whether the bulk values of $f _ { \theta } ( \mathbf { x } , \mathbf { c } )$ and $g _ { \phi } ( \mathbf { x } , \mathbf { c } )$ at points not visited by the optimal corridor are reconstructible is a property of the chosen function class. We make this hypothesis explicit:

**Assumption 2** (Boundary-determined parameterisation). The function class for $( f _ { \theta } , g _ { \phi } , \Theta )$ is such that two parameter triples agreeing on the orbit-invariant boundary observables of Proposition 3 across a sufficiently rich set of stimuli $\mathbf { c } \in \mathcal { C } \subseteq \mathbb { R } ^ { D }$ must lie on the same scaling orbit (18).

Remark (When does Assumption 2 hold?). Sufficient conditions, in increasing order of generality:

(i) Constant coefficients $( N = 1   D D M )$ . Proposition 3 is the full converse, since $f , g , \Theta$ are scalars exhausted by the boundary ratios; this recovers [Ratcliff, 1978] verbatim.

(ii) Real-analytic activations (e.g. tanh, smooth Swish/GELU). The coefficients are determined globally by their germ on the geodesic by analytic continuation, so equality of orbit invariants on a positive-measure boundary trace propagates to the bulk.

(iii) Polynomial parameterisations. Same argument by finite-dimensionality of the function class.

(iv) ReLU / piecewise-linear networks. Analytic continuation fails across activation boundaries but holds region-by-region within each linear cell. We treat the global statement as conjectural in this case but provable cell-wise via (iii) combined with stimulus richness (Remark A.3) sweeping cells.

Remark (Stimulus richness upgrades pointwise to functional). Proposition 3 identifies the orbit invariants at the single starting point $\mathbf { x } _ { 0 }$ for each c. When c varies over an open $\mathcal { C }   \subset   \mathbb { R } ^ { D }$ , the boundary trace $\mathbf { c } \mapsto \widetilde { ( \Phi ( \mathbf { x } _ { 0 } , \mathbf { c } ) , \mathcal { A } ( \mathbf { c } ) ) }$ is an analytic (or piecewise-linear) function of c that, under Assumption 2, determines the stimulus encoder, drift and diffusion networks up to the global orbit. This is the multivariate analogue of fitting the classical DDM at multiple drift strengths to lift $a / \sigma$ and $v ( \mathbf { c } ) / \sigma$ from a point to a function.

Remark (Why a narrower hypothesis). A literal monolithic converse (equal marginal FPT ⇒ same orbit, in $N > 1$ with arbitrary stimulus-conditional neural-network coefficients) is essentially as hard as inverse spectral problems for elliptic operators on domains with absorbing boundary, and is open in this generality. The decomposition above isolates the technically hard component (Assumption 2, a property of the parameterisation), proves the rest (Proposition 3, a property of the SDE), and makes the dependence on activation class transparent.

Remark (Comparison to identifiability from temporal snapshots). Concurrent work by Guan et al. [2024] establishes generic joint identifiability of drift and diffusion of a linear neural SDE from temporal marginals $\{ p _ { t } ( x ) \dot { } : t \geq 0 \}$ alone, an observation model arising in destructive single-cell measurements. Their result is complementary to ours: it operates in the bulk (no absorbing boundary) and pivots on covariance evolution, whereas our identifiability is for the joint $( t , i )$ FPT distribution and pivots on small-time asymptotics at the boundary (Proposition 3). Together, the two results show that the linear scaling orbit is identifiable from either of two realistic observational regimes (destructive snapshots or behavioural FPTs).

**(3) The temperature-**α **softmax does not break the symmetry.** Under (18) the temporallyweighted accumulator of (7) rescales as $\bar { X } ^ { ( b ) } \mapsto \lambda   \bar { X } ^ { ( b ) }$ . The choice probability of (8) therefore transforms as

$$
\operatorname { s o f t m a x } ( \alpha   \bar { X } ^ { ( b ) } ) \longmapsto \operatorname { s o f t m a x } ( \alpha   \lambda   \bar { X } ^ { ( b ) } ) = \operatorname { s o f t m a x } ( \alpha ^ { \prime }   \bar { X } ^ { ( b ) } ) \quad \mathrm { w i t h } \quad \alpha ^ { \prime } = \lambda \alpha .
$$

A simultaneous rescaling of the inverse temperature $( \alpha \mapsto \alpha / \lambda )$ absorbs the rescaling of $\bar { X } ^ { ( b ) }$ exactly, so the orbit (18) extended by the α-rescaling is a symmetry of the full joint distribution. The triple $( f _ { \theta } , g _ { \phi } , \Theta )$ is therefore identifiable only up to the orbit (18), exactly as for the classical DDM.

**Proposition 4** (Linear-scaling invariance of the joint law). Fix $\mathbf { c } \in \mathbb { R } ^ { D }$ and assume Assumptions 1 and 2. Two parameter triples $( f _ { \theta } , g _ { \phi } , \Theta )$ and $( \tilde { f } _ { \theta } , \tilde { g } _ { \phi } , \tilde { \Theta } )$ induce the same joint distribution $p ( t , i \mid \mathbf { c } )$ under the model (soft crossing + temperature-α softmax over the temporally-weighted mean) if and only if there exists $\lambda > 0$ such that $( \tilde { f } _ { \theta } , \tilde { g } _ { \phi } , \tilde { \Theta } )$ lies on the orbit (18) of $( f _ { \theta } , g _ { \phi } , \Theta )$ , i.e. $\tilde { f } _ { \theta } ( t , y , \mathbf { c } ) =$ $\lambda f _ { \theta } ( t , y / \lambda , \mathbf { c } ) ,   \tilde { g } _ { \phi } ( t , y , \mathbf { c } )   =   \lambda g _ { \phi } ( t , y / \lambda , \mathbf { c } ) ,   \tilde { \Theta }   =   \lambda \Theta$ , with a matched rescaling $\tilde { \alpha } = \alpha / \lambda$ of the choice temperature. Without Assumption 2, only the forward direction (Lemma 2) is unconditional; the reverse direction is conditional on the chosen function class, with sufficient conditions listed in Remark A.3.

Proof. Forward direction: by Lemma 2 and the preceding paragraph, the rescaling preserves both the marginal FPT and the conditional choice. Reverse direction: equality of the joint $( t , i )$ law fixes the orbit-invariant boundary observables of Proposition 3 via small-time asymptotics (19); under Assumption 2 the boundary observables determine the parameter triple up to the orbit, and the temperature absorbs the residual freedom in the conditional choice. □

**Corollary 5** (Canonical gauge fixing). Fix a reference stimulus $\mathbf { c } _ { 0 } \in \mathbb { R } ^ { D }$ and take the reference state to be the SDE initial condition $\mathbf { x } _ { 0 } \stackrel { \cdot } { \in } \mathbb { R } ^ { N }$ , which is invariant under the orbit since the rescaling acts as $X \mapsto \lambda X$ with $\mathbf { x } _ { 0 }$ chosen at the canonical (unrescaled) position. The constraint

$$
g _ { \phi } ( 0 , { \bf x } _ { 0 } , { \bf c } _ { 0 } ) \; = \; I _ { N }\tag{20}
$$

selects a unique representative of each scaling orbit; under this gauge, the triple $( f _ { \theta } , g _ { \phi } , \Theta )$ is identifiable from the joint distribution $p ( t , i \mid \mathbf { c } )$

Proof. Under the orbit (18), the rescaled diffusion at the reference point evaluates as $\tilde { g } _ { \phi } ( 0 , { \bf x } _ { 0 } , { \bf c } _ { 0 } ) =$ $\lambda   g _ { \phi } ( 0 , \mathbf { x } _ { 0 } / \lambda , \mathbf { c } _ { 0 } )$ ; because we have fixed $\mathbf { x } _ { 0 }$ to be the unrescaled SDE initial condition (so the orbit action is evaluated at that fixed point, not at its pre-image), this reduces to $\lambda   g _ { \phi } ( 0 , \mathbf { x } _ { 0 } , \mathbf { c } _ { 0 } )$ . Any λ-rescaling (18) therefore changes $g _ { \phi } ( 0 , \mathbf { x } _ { 0 } , \mathbf { c } _ { 0 } )$ by a factor of $\lambda ;$ at most one λ satisfies (20), namely $\lambda = 1$ □

Remark (Gauge-invariant observables). The scale-invariant combinations

$$
\Phi ( x , \mathbf { c } ) \; = \; f _ { \theta } ( x , \mathbf { c } ) / \| g _ { \phi } ( x , \mathbf { c } ) \| , \qquad \mathcal { A } ( \mathbf { c } ) \; = \; \Theta ( \mathbf { c } ) / \| g _ { \phi } ( \mathbf { x } _ { 0 } , \mathbf { c } ) \| ,
$$

the drift in noise units and the threshold in noise units, are the physically meaningful observables, that is the multidimensional analogues of the classical $\operatorname { D D M ' s } v / \sigma$ and $a / \sigma$ . The classical drift-to-variance ratio $f / ( g g ^ { \top } )$ is not an invariant of the linear orbit (it scales as $1 / \lambda ) ;$ ; only ratios homogeneous of degree zero in $( f , g , \Theta )$ are gauge-invariant.

Remark (Practical consequences). Without imposing (20), the NLL loss has an exactly flat direction along the orbit (18), producing catastrophic ill-conditioning of the Hessian and slow early-training convergence. Imposing the gauge at initialisation is free (a diagonal parameterisation of $g _ { \phi }$ at the reference point) and lifts the flat direction to a strongly convex one in $\lambda - 1$ . We adopt this gauge throughout our experiments.

## A.4 Recovery of classical choice probabilities

**Key idea.** At low softmax temperature, the soft choice is the hard arg max. If each trajectory casts a hard vote for the alternative it crosses first and we average the votes, we recover the classical race probability, provided we vote inside the average and freeze the trajectory at the crossing. The training-time surrogate keeps the temperature finite to admit gradients, paying a bounded bias; at deployment we replay the hard rule, free of charge.

We analyse the training-time choice-probability surrogate of Eqs. (7)–(8) in three self-contained steps.

– Step 1 (Theorem $6 ) ;$ we introduce a closely related per-trajectory expression (21), which differs from the implementation $( 7 )  – ( 8 )$ only in the placement of the Monte Carlo average and in the use of the stopped process; we prove that it recovers the classical race-model choice distribution P(arg maxi $X _ { t ^ { * } } ^ { ( i ) } = i )$ in the joint limit $( \kappa , M , 1 / \Delta t , \alpha ) \to \infty$

– Step 2 (Corollary 7): we bound the gap between the two forms at any finite α by an explicit, non-asymptotic expression in $( \kappa , \Delta t , \alpha )$ and the empirical accumulator variance.

– Step $3   ( R e m a r k   A . 4 ) { : }$ we route end-to-end correctness of the deployed predictor through the test-time hard-arg max rule of Section 2.7, which is exact for the classical race model and is independent of any surrogate.

Test-time predictions therefore inherit classical-choice exactness unconditionally; the surrogate’s role is confined to producing training gradients.

**The corrected surrogate.** Let $t ^ { * ( b , m ) } = \operatorname* { i n f } \{ t : \operatorname { m a x } _ { i } X _ { t } ^ { ( b , m , i ) } \geq \Theta ( \mathbf { c } _ { b } ) \}$ denote the true hitting time of trajectory $m ,$ and define the stopped process $X _ { t } ^ { \mathrm { s t o p } , ( b , m ) } = X _ { t \wedge t ^ { * ( b , m ) } } ^ { ( b , m ) }$ , which freezes at the crossing. The corrected surrogate is

$$
\bar { X } _ { \operatorname { s t o p } } ^ { ( b , m ) } = \sum _ { j = 1 } ^ { T } p _ { \operatorname { F P T } } ^ { ( b , m ) } ( t _ { j } ) \: X _ { t _ { j } } ^ { \operatorname { s t o p } , ( b , m ) } , \qquad P _ { \operatorname { c h o i c e } } ^ { ( b ) } ( i ) = \frac { 1 } { M } \sum _ { m = 1 } ^ { M } \operatorname { s o f t m a x } _ { i } \bigl ( \alpha \: \bar { X } _ { \operatorname { s t o p } } ^ { ( b , m ) } \bigr ) ,\tag{21}
$$

where $p _ { \mathrm { F P T } } ^ { ( b , m ) }$ is the per-trajectory soft FPT mass (not averaged across $m )$ . Both modifications — stopping and inside-average softmax — are free at implementation cost.

**Assumption 3** (Accumulator separation). There exists $\eta > 0$ such that $X _ { t ^ { * } } ^ { \mathrm { s t o p } }$ has a unique maximum component almost surely, with expected margin

$$
\mathbb { E } \Bigl [ \operatorname* { m i n } _ { i \neq i ^ { * } } \bigl ( X _ { t ^ { * } } ^ { \operatorname { s t o p } , ( i ^ { * } ) } - X _ { t ^ { * } } ^ { \operatorname { s t o p } , ( i ) } \bigr ) \Bigr ] \; \geq \; \eta .
$$

This rules out only the measure-zero event of simultaneous crossings, which has probability zero under a non-degenerate diffusion.

**Theorem 6** (Recovery of classical choice probabilities). Under Assumptions 1 and 3, the corrected surrogate (21) satisfies

$$
\mathbb { E } \Big [ \big ( P _ { \operatorname { c h o i c e } } ^ { ( b ) } ( i ) - \mathbb { P } ( i ^ { * ( b ) } = i ) \big ) ^ { 2 } \Big ] ^ { 1 / 2 } \; \leq \; C \Big ( \alpha \sqrt { \Delta t } + \frac { \alpha } { \kappa } + \frac { 1 } { \sqrt { M } } + N \: e ^ { - \alpha \eta / 2 } \Big ) .
$$

In particular, $P _ { \mathrm { c h o i c e } } ^ { ( b ) } ( i ) \to \mathbb { P } ( i ^ { * ( b ) } = i ) \: \mathit { a s } \: ( \kappa , M , 1 / \Delta t , \alpha ) \to \infty$ in any order.

Proof sketch. Three steps:

(i) FPT-weighted sum concentrates on the crossing bin. For any bounded Lipschitz $\varphi ,$ $\textstyle \sum _ { j } p _ { \operatorname { F P T } } ^ { ( b , m ) } ( t _ { j } ) \varphi ( X _ { t _ { j } } ^ { \operatorname { s t o p } } ) \to \varphi ( X _ { t ^ { * ( b , m ) } } )$ in $L ^ { 2 } \; \mathrm { a s } \; ( \kappa , 1 / \Delta t ) \rightarrow \infty$ . This step is per-trajectory and does not follow directly from the population statement of Theorem 1; it requires a per-trajectory concentration argument, which we sketch here. Fix a realisation m and let $t ^ { * ( b , m ) }$ be its hard hitting time. The per-trajectory (unnormalised) soft increment satisfies $\Delta P^{(b,m)}(t_j) = \sigma'(\kappa \xi_j) \kappa \left( \max_i X_{t_j}^{(b,m,i)} - \max_i X_{t_{j-1}}^{(b,m,i)} \right)_+$ for some $\xi _ { j }$ in the boundary layer, so it is $O ( 1 )$ on the single bin straddling $t ^ { * ( b , m ) }$ (where $\operatorname* { m a x } _ { i } X ^ { ( b , m , i ) }$ crosses Θ within the layer of width $1 / \kappa )$ and $O ( e ^ { - \kappa \eta } )$ on bins where the trajectory is uniformly above or below the layer by margin $\eta .$ After per-trajectory normalisation, $p _ { \mathrm { F P T } } ^ { ( b , m ) } (   \cdot   )$ concentrates on a window of width $O ( 1 / \kappa ) + O ( \Delta t )$ around $t ^ { * ( b , m ) }$ . Stopping $X _ { t } ^ { \mathrm { s t o p } }   =   X _ { t \wedge t ^ { * ( b , m ) } }$ is essential here: without it, the post-crossing path could re-enter the layer and the soft mass would split across multiple bins, breaking the concentration. Lipschitzness of $\varphi$ then converts the $O ( \tilde { 1 } / \kappa + \Delta t )$ time concentration into the same rate for $\begin{array} { r } { \sum _ { j } p _ { \mathrm { F P T } } ^ { ( b , m ) } ( t _ { j } )   \varphi ( X _ { t _ { j } } ^ { \mathrm { s t o p } } ) - \varphi ( X _ { t ^ { * ( b , m ) } } ) } \end{array}$ in $L ^ { 2 }$

(ii) Monte Carlo convergence. Softmax is $\alpha / 2 -$ Lipschitz in $\ell ^ { \infty }$ , so the MC average of per-trajectory softmaxes converges to E[softmax<sub>i</sub> $( \alpha   X _ { t ^ { * } } ^ { \mathrm { s t o p } } ) ]$ at rate $1 / \sqrt { M } + \alpha ( \sqrt { \Delta t } + 1 / \kappa )$ via Hoeffding and triangle inequality.

(iii) Softmax recovers arg max. On $\{ \Delta Z \geq \eta / 2 \}$ , | softmax<sub>i</sub> $\begin{array} { r } { | ( \alpha Z ) - \mathbf { 1 } [ i = i ^ { * } ] | \leq N e ^ { - \alpha \eta / 2 } ; } \end{array}$ ; on the complement use the trivial [0, 1] bound. Dominated convergence gives $\mathbb { E } [ \operatorname { s o f t m a x } _ { i } ( \alpha X _ { t ^ { * } } ^ { \operatorname { s t o p } } ) ] \to$ $\mathbb { P } ( i ^ { * } = i )$ at rate $N e ^ { - \alpha \eta / 2 }$

Triangle inequality combines the three rates.

**Implementation surrogate vs. analysis form.** The implementation estimator $( 7 )  – ( 8 )$ differs algebraically from the per-trajectory form (21) used above: the implementation uses unstopped accumulators with the Monte Carlo average outside the softmax, chosen for vectorisation efficiency. The two forms differ in two controllable ways. The first concerns the Stopping bias. Replacing $X ^ { \mathrm { s t o p } }$ by X adds a contribution supported on $\{ t > t ^ { * } \}$ , where the soft-FPT density carries mass only $O ( 1 / \kappa + \sqrt { \Delta t } )$ by the same boundary-layer argument as Theorem 1. The second involves the Jensen bias (annealed–quenched). Replacing the per-trajectory softmax by a softmax of the empirical mean introduces the Jensen gap softmax $( \alpha   \tilde { \mathbb { E } } _ { M } [ \dot { Z } ] )   -   \tilde { \mathbb { E } } _ { M }$ [softmax(αZ)]. Writing softmaxi $( \alpha z ) =$ $\sigma _ { i } ( \alpha z )$ , the Hessian in z is $\widetilde { \nabla _ { z } ^ { 2 } } \sigma _ { i } ( \alpha z ) = \alpha ^ { 2 } \widetilde { ( \nabla ^ { 2 } \sigma _ { i } ) } ( \alpha \widetilde { z } )$ by the chain rule, where the un-rescaled softmax Hessian $\left( \nabla ^ { 2 } \sigma _ { i } \right)$ has the explicit components $[ \partial _ { j k } ^ { 2 } \dot { \sigma _ { i } } \dot { = } \sigma _ { i } ( \delta _ { i j } { - } \sigma _ { j } ) ( \delta _ { i k } { - } \sigma _ { k } ) { - } \sigma _ { i } \sigma _ { j } ( \delta _ { j k } { - } \sigma _ { k } )$ and operator norm (in the $\ell ^ { 2 } \to \ell ^ { 2 }$ sense) bounded by 1 uniformly. Second-order Taylor expansion of softmaxi(α·) around ${ \bar { Z } } _ { M }$ then gives, with $\begin{array} { r } { \widehat { \mathrm { V a r } } ( Z ) : = \frac { 1 } { M } \sum _ { m } \| Z _ { m } - \bar { Z } _ { M } \| _ { 2 } ^ { 2 } } \end{array}$ denoting the trace of the empirical covariance matrix, $\begin{array} { r } { | \cdot | \leq \frac { 1 } { 2 } \alpha ^ { 2 }   \widehat { \mathrm { V a r } } ( Z ) } \end{array}$ . This bias is $\Theta ( \alpha ^ { 2 } \sigma ^ { 2 } )$ even as $M \to \infty$ at fixed α (annealed–quenched discrepancy), which a Lipschitz argument cannot kill. We do not attempt to eliminate it; we bound it (Corollary 7) and route end-to-end correctness through the test-time hard-arg max rule (Remark A.4).

**Corollary 7** (Bias of the implementation surrogate). Let $P _ { \mathrm { c h o i c e } } ^ { ( b ) } ( i )$ denote the implementation estimator $( 7 )  – ( 8 )$ and $\tilde { P } _ { \mathrm { c h o i c e } } ^ { ( b ) } ( i )$ the per-trajectory form (21), evaluated on the same Monte Carlo sample of M trajectories under the soft FPT density (6). Under Assumptions 1 and 3, at any temperature $\alpha > 0$

$$
\big | P _ { \operatorname { c h o i c e } } ^ { ( b ) } ( i ) - \widetilde { P } _ { \operatorname { c h o i c e } } ^ { ( b ) } ( i ) \big | \; \leq \; \frac { \alpha ^ { 2 } } { 2 } \operatorname { \widehat { V a r } } ( \bar { X } _ { t ^ { * } } ^ { \operatorname { s t o p } } ) + C _ { \operatorname { s t o p } } \big ( \alpha / \kappa + \alpha \sqrt { \Delta t } \big ) ,\tag{22}
$$

where $\widehat { \mathrm { V a r } }$ denotes the empirical Monte Carlo variance over the M trajectories and $C _ { \mathrm { s t o p } }$ depends only on the regularity constants of Assumption 1. The parameter-gradient bias inherits the same rate up to a multiplicative constant sup $\| \nabla _ { \theta } \hat { \bar { X } } \| _ { \infty } .$

$$
\big \| \nabla _ { \theta } L \; - \; \nabla _ { \theta } \widetilde { L } \big \| \; \leq \; C \Big ( \alpha ^ { 2 } \operatorname { \widehat { V a r } } ( \bar { X } _ { t ^ { * } } ^ { \operatorname { s t o p } } ) + \alpha / \kappa + \alpha \sqrt { \Delta t } \Big ) ,
$$

where $L , \widetilde { L }$ are the joint negative log-likelihoods built from $P _ { \mathrm { c h o i c e } }$ and $\tilde { P } _ { \mathrm { c h o i c e } }$ respectively. In particular, at training-time $\alpha = O ( 1 )$ both biases are $O ( 1 )$ uniformly in M, and they vanish as $\alpha \rightarrow 0 .$

Proof. Three terms by triangle inequality. (a) Stopping. Decompose $\bar { X } ^ { ( b , m ) }   -   \bar { X } ^ { \mathrm { s t o p } , ( b , m ) } \; = \;$ $\textstyle \sum _ { j : t _ { j } > t ^ { * ( b , m ) } } p _ { \operatorname { F P T } } ^ { ( b , m ) } ( t _ { j } ) \left( X _ { t _ { j } } ^ { ( b , m ) } { - } \Theta \right)$ . The total soft-FPT mass on $\{ t   >   t ^ { * } \}$ is $\textstyle \int p _ { \mathrm { F P T } }   { \bf 1 } \{ t   >$ $t ^ { * } \}$ dt $\leq C ( 1 / \kappa { + } \sqrt { \Delta t } )$ by the boundary-layer estimate of Theorem 1; the post-crossing displacement $\| \tilde { X } - \Theta \|$ is bounded uniformly under Assumption 1. Softmax is $\alpha / 2 \cdot ]$ Lipschitz in $\widetilde { \ell } ^ { \infty }$ , giving the $O ( \alpha / \kappa + \alpha \sqrt { \Delta t } )$ contribution. (b) Jensen. For any $Z _ { 1 } , \ldots , Z _ { M }   \in   \mathbb { R } ^ { N }$ and $\begin{array} { r } { \bar { Z } _ { M }   =   \frac { 1 } { M } \sum _ { m } Z _ { m } , } \end{array}$ second-order Taylor of softmax around $\bar { Z } _ { M }$ gives softmax $( \alpha Z _ { m } ) =$ softmax $\imath ( \alpha \bar { Z } _ { M } ) + \overset { \cdot \cdot \cdot } { \alpha } J _ { m } ( \overset { \cdot \cdot \cdot } { Z } _ { m } -$ $\begin{array} { l } { ( \bar { Z } _ { M } ) { \text { + } } \frac { \alpha ^ { 2 } } { 2 } ( Z _ { m } { \text { - } } \bar { Z } _ { M } ) ^ { \top } H _ { m } ( Z _ { m } { \text { - } } \bar { Z } _ { M } ) } \\ \end{array}$ with $\| H _ { m } \| \; \leq \; 1$ uniformly. Averaging over m, the linear term vanishes and $\left| \mathbb { E } _ { M } \right|$ [softmax $( \alpha Z ) ] -$ softmax $\left| ( \alpha \bar { Z } _ { M } ) \right| \: \leq \: \alpha ^ { 2 } \widehat { \operatorname { V a r } } ( Z ) / 2$ . Apply with $Z _ { m } = \bar { X } _ { t ^ { * } } ^ { \mathrm { s t o p } , ( b , m ) }$ . (c) Gradient. Differentiate the chain rule on the Lipschitz softmax: each term in $( \mathrm { a } ) { - } ( \mathrm { b } )$ carries a multiplicative sup $\| \nabla _ { \theta } \bar { X } \| _ { \infty }$ , finite under Assumption 1 for bounded networks.

Remark (End-to-end correctness routes through test time). Theorem 6 establishes joint-limit recovery of the classical race-model choice distribution for the per-trajectory form (21) only. Corollary 7 quantifies the gap to the implementation surrogate $( 7 ) – ( 8 )$ at any finite α, but the Jensen component $\frac { \bar { \alpha } ^ { 2 } } { 2 } \widehat { \mathrm { V a r } }$ is a population-level discrepancy that does not vanish as $M \to \infty$ at fixed $\alpha ;$ its joint-$\alpha \to \infty$ limit is the annealed–quenched gap, which is generically nonzero. End-to-end correctness of the deployed predictor is therefore not derived through joint-limit analysis of the implementation; instead it is guaranteed by routing through the test-time hard-arg max rule of Section 2.7, which exactly implements the classical race-model choice independently of any training surrogate. The role of the surrogate is confined to generating gradients during training; Corollary 7 shows that the implementation gradient differs from the analysis-form gradient by a uniformly bounded amount at finite α. This represents the standard biased-gradient situation tolerated in surrogate-loss training, with no consequence for inference-time classical recovery.

Remark (Optimal α). The terms $\alpha \sqrt { \Delta t } , \alpha / \kappa ,$ , and $N e ^ { - \alpha \eta / 2 }$ compete in α; balancing α $( \sqrt { \Delta t }   +   1 / \kappa )$ against $N e ^ { - \alpha \eta / 2 }$ , the optimum is $\alpha ^ { \star } \sim ( 2 / \eta )$ log $\left( N / ( \sqrt { \Delta t } + 1 / \kappa ) \right)$ , giving overall rate $O \big ( ( \sqrt { \Delta t } +$ $1 / \kappa )$ log $( N / ( \sqrt { \Delta t } + 1 / \kappa ) ) + 1 / \sqrt { M } \big )$ up to constants depending on $N , \eta$

## A.5 Unbiasedness of the stochastic adjoint gradient

**Key idea.** Once the threshold is smoothed, every step of the pipeline becomes differentiable, and pathwise gradients through the SDE solver are standard. The smoothness κ is a dial: a sharper boundary kicks the gradient harder per crossing but in a thinner layer, so variance grows as $\kappa ^ { 2 }$ while bias falls as $1 / \kappa$ . The budget-optimal sharpness $\kappa ^ { \star } \sim M ^ { 1 / 3 }$ balances the two.

For finite $\kappa < \infty$ , the loss $\mathcal { L }$ of (10) is a smooth $( C ^ { \infty } )$ functional of the simulated trajectories: the sigmoid in (3) and all subsequent operations (clamping, softmax, normalisation, logarithm) are smooth provided the regularisers $\varepsilon > 0$ are held fixed. Under Assumption 1 the SDE coefficients are Lipschitz with linear growth, so the stochastic adjoint estimator of Li et al. [2020] produces unbiased pathwise gradients of $\mathbb { E } [ \mathcal { L } ]$ with respect to all network parameters. No additional argument is needed; we only record the scaling of the gradient variance with $\kappa ,$ which governs the bias–variance trade-off highlighted in the main text.

Remark (Bias–variance scaling). Formally: the sigmoid derivative $\sigma ^ { \prime } ( \kappa u )$ κ is supported in a boundary layer of width $1 / \kappa ,$ so per-sample gradient variance scales as $\kappa ^ { 2 } / \dot { M } ;$ combined with the $O ( 1 / \kappa )$ smoothing bias of Theorem 1, the optimum is $\kappa ^ { \star }   \sim   M ^ { 1 / 3 }$ in the constant-coefficient regime, generalising to $\kappa ^ { \star } \sim M ^ { 1 / ( 2 q + 3 ) }$ for state-dependent coefficients when the lattice constant in the Talay–Tubaro expansion of step (ii) of Theorem 1 grows as $\kappa ^ { q }   ( q \leq 2 )$ ; see Remark A.2.

## A.6 Monte Carlo variance of the FPT estimator

**Key idea.** Each trajectory casts a bounded vote on whether it crossed in a given time bin; averaging M independent bounded votes gives sub-Gaussian concentration around the population mean, the standard $1 / \sqrt { M }$ rate, with no moment hypothesis beyond what the sigmoid already provides.

**Proposition 8** (MC concentration of the FPT estimator). For each bin $t _ { j }$ and each data point $b ,$ the Monte Carlo estimator of the soft FPT density in (6) concentrates around its population mean with

$$
\mathbb { P } \big ( \big | p _ { \operatorname { F P T } } ^ { ( b ) } ( t _ { j } ) - \mathop { \mathbb { E } } p _ { \operatorname { F P T } } ^ { ( b ) } ( t _ { j } ) \big | > \varepsilon \big ) \; \leq \; 2 \operatorname { e x p } ( - 2 M \varepsilon ^ { 2 } ) ,
$$

i.e. bin-wise standard deviation bounded by $1 / ( 2 { \sqrt { M } } )$ .

Proof. The pre-normalisation increments $\Delta P ^ { ( b , m ) } ( t _ { j } )$ are $\mathbf { i . i . d }$ . random variables in $[ 0 , 1 ]$ across $m = 1 , \ldots , M$ (bounded because each is a difference of two sigmoid values). Hoeffding’s inequality [Hoeffding, 1963] applied to their sample mean gives the stated tail bound. The normalisation in (6) is a continuous map of the sample mean and preserves the $1 / \sqrt { M }$ rate up to a constant depending on the denominator’s lower bound ε. □

Remark. For $M = 1 0 0$ this gives a bin-wise standard deviation $\mathrm { o f } \leq 0 . 0 5$ , which explains why the paper’s default choice $M \approx 1 0 0$ is empirically stable without further engineering: the bin-wise noise floor is well below the gradient signal at typical κ.

## B Experimental evaluation

## B.1 Scene Categorisation Task

The Scene Categorisation (SC) benchmark operationalises rapid binary perceptual decision-making over natural images through a Two-Alternative Forced-Choice (2AFC) paradigm, following Experiment 1 of Sofer et al. [2015]. On each trial, participants were briefly presented with a single natural scene image drawn from the SUN database [Xiao et al., 2010] and were required to classify it as either natural (e.g. beach, forest, mountain) or manmade $( \mathbf { e . g . }$ . street, skyscraper, highway) by means of a binary key-press. The stimulus was presented for 7 ms. Observers responded within a hard deadline of 500 ms. The dependent variables modelled at the single-trial, single-subject level are the binary choice $y _ { i } \in \{ 0 = \mathrm { n a t u r a l , } \; 1 = \mathrm { m a n m a d e } \}$ and the reaction time $\mathrm { R T } _ { i } \in \mathbb { R } _ { + }$ in seconds.

The dataset comprises responses from $N _ { s } \; = \; 8$ human observers, each contributing 960 trials per session [Sofer et al., 2015]. Trials flagged as invalid (identified by the bad\_trial field of the experimental CSV) are removed before any splitting or analysis. Human accuracy averaged approximately 84% across all discriminability levels in Experiment 1; both accuracy and median RT vary monotonically with discriminability level: accuracy increases and median RT decreases as images become more prototypical for their category.

**Discriminability levels.** The five discriminability levels $\mathcal { D }   =   \{ 0 . 2 ,   0 . 4 ,   0 . 6 ,   0 . 8 ,   1 . 0 \} ,   N _ { D }   =$ $| { \mathcal { D } } | = 5 ,$ , encode the degree of visual evidence available for the natural/manmade decision, following Sofer et al. [2015]. Each image’s discriminability is derived from its distance from the decision boundary of the computational model of scene naturalness proposed in that work, and the binning is applied symmetrically across both category classes. A value of 1.0 indicates a prototypical, unambiguous image (easy); 0.2 corresponds to images close to the category boundary (ambiguous, hard). Crucially, discriminability level does not encode the category identity: both natural and manmade images appear at every discriminability level. The SC benchmark evaluates computational models on their ability to reproduce human behaviour: whether the model predicts the same category as the human observer across discriminability levels (the psychometric function) and whether it reproduces the speed-accuracy trade-off and the monotone decrease in median RT as discriminability increases (the chronometric function).

After bad\_trial removal, the unique image filenames are randomly shuffled with a fixed seed (42) and partitioned into test (20%), validation (10%), and training (70%) sets at the image level. All trials of a given image always land in the same set, preventing any image from appearing in more than one split. NRM encodes each stimulus image using a frozen DINOv2-small model [Oquab et al., 2023], yielding a 384-dimensional embedding. These embeddings are subsequently projected to an 18-dimensional space and fed into a conditioning encoder, which produces a 32-dimensional conditioning vector via a linear projection.

**Compared models (Training Details).** NRM is compared against two neural models (RTify [Cheng et al., 2024]; cRNN [Goetschalckx et al., 2023]) and three classical sequential-sampling models (LNR [Rouder et al., 2015], LBA [Brown and Heathcote, 2008], DDM [Ratcliff and McKoon, 2008]).

**Shared SUN pre-processing (RTify and cRNN).** Both RTify and cRNN require a visual backbone trained on scene images with binary natural/manmade labels. A curated subset of the SUN397 database [Xiao et al., 2010] is built keeping the seven manmade SUN categories and the thirteen natural categories. To prevent data leakage, all images whose filename stems appear in the Experiment 1 CSV are excluded from the SUN subset before splitting. The filtered pool is divided by stratified random split (seed 42) into a pre-training set of 7900 images and a validation set of 862 images. Each image is preprocessed as follows: (i) centre-crop to the largest inscribed square; (ii) bilinear resize to $1 5 0 \times 1 5 0   \mathrm { p x } ;$ (iii) conversion to greyscale; (iv) global luminance normalisation (mean pixel value mapped to 128, values clipped to [0, 255]); (v) saved as JPEG at quality 95.

**RTify (Image Computable) [Cheng et al., 2024].** RTify augments a frozen visual backbone with a differentiable evidence-accumulation mechanism to predict reaction times. The SC implementation follows a two-phase training procedure. A CNNEncoder is pre-trained on the SUN-filtered dataset to classify images as natural or manmade. An Accumulator module is trained on the Experiment 1 training split (the same behavioural split used for NRM training) to learn to predict human RTs from the frozen image features. The accumulator unrolls a single-layer GRU (input size $f = 1 2 8 ,$ , hidden size $h = 1 2 8$ , batch\_first = False) for $T \stackrel { \rightharpoonup } { = } 4 0$ time steps, repeating the frozen feature vector at every step. Let $\mathbf { h } _ { t } \in \mathbb { R } ^ { h }$ denote the GRU hidden state at step t. The evidence trajectory is formed as

$$
S _ { t } = \sum _ { k = 1 } ^ { t } \Bigl ( \mathbf { W } _ { \operatorname* { l i n } } \mathbf { h } _ { k } + \mathbf { b } _ { \operatorname* { l i n } } \Bigr ) \odot \mathbf { w } + \mathbf { b } , \quad \mathbf { w } , \mathbf { b } \in \mathbb { R } ^ { T } ,\tag{23}
$$

where $\mathbf { W } _ { \mathrm { l i n } } \in \mathbb { R } ^ { n _ { c } \times h } , \mathbf { b } _ { \mathrm { l i n } } \in \mathbb { R } ^ { n _ { c } }$ (with $n _ { c } = 2$ classes), and w, b are learnable temporal scale and offset vectors. Differentiable decision times $\pmb { \tau } \in \mathbb { R } ^ { n _ { c } }$ are computed by applying DiffDecisionMultiClass to $S _ { t } - \vartheta$ (with learnable scalar threshold ϑ, initialised to 0.2). The predicted normalised RT is $\hat { r } _ { \mathrm { n o r m } } = ( \operatorname { m i n } _ { c } \tau _ { c } + 1 ) / T \in [ 1 / T ,   1 ]$ , and decision logits are derived via a soft temporal-attention mask. Four independent accumulator instances (seeds $\{ 0 , 1 , 2 , 3 \} )$ are trained, each initialised with a different random seed. Initialisation uses Xavier uniform for linear, zeros for its bias, orthogonal initialisation for GRU weight matrices. The training objective is:

$$
\mathcal { L } = \operatorname { C E } ( \hat { \mathbf { c } } , \: \mathbf { c } _ { \operatorname { h u m a n } } ) + \mathcal { L } _ { \operatorname { R T } } , \quad \mathcal { L } _ { \operatorname { R T } } = \operatorname { M S E } ( \hat { r } _ { \operatorname { n o r m } } , \: r _ { \operatorname { n o r m } } ) + \mathcal { L } _ { \operatorname { P e a r s o n } } ( \hat { r } _ { \operatorname { n o r m } } , \: r _ { \operatorname { n o r m } } ) ,\tag{24}
$$

where $r _ { \mathrm { n o r m } } = ( r _ { \mathrm { h u m a n } } - r _ { \mathrm { m i n } } ) / r _ { \mathrm { r a n g e } }$ maps human RTs from seconds to $[ 0 , 1 ]$ , with $r _ { \mathrm { m i n } }$ and $r _ { \mathrm { r a n g e } }$ computed from the validation-split RT distribution; $\mathcal { L } _ { \mathrm { P e a r s o n } }$ is the negative Pearson correlation (maximising rank-order agreement). Trials with invalid or non-positive RTs are excluded from the RT loss. Training uses Adam with $\eta = 1 0 ^ { - 4 }$ for 50 epochs per seed; the best-total-loss checkpoint is saved per seed.

**cRNN [Goetschalckx et al., 2023].** The cRNN model [Goetschalckx et al., 2023] couples a horizontally-gated recurrent unit (hGRU [Linsley et al., 2018]) with Evidential Deep Learning (EDL) and Contrastive Recurrent Backpropagation (C-RBP) to produce both category decisions and uncertainty estimates from scene images. The same SUN-filtered dataset and image preprocessing pipeline described for RTify are used.

hGRU backbone training. The hGRU model is instantiated with the following hyperparameters: recurrent time steps $T = 4 0$ , filter size $1 5 \times 1 5$ , number of recurrent iterations per step $= 1 5$ , feature channels = 25, activation function: softplus, $n _ { \mathrm { c l a s s e s } } = 2$ (natural, manmade), $n _ { \mathrm { i n } } = 1$ (greyscale input), Jacobian/LCP penalty enabled, gradient method: C-RBP (rbp). The EDL loss is used with annealing factor $\tau _ { \mathrm { E D L } } = 1 6$ epochs. The training objective is:

$$
\mathcal { L } _ { \mathrm { t o t a l } } = \mathcal { L } _ { \mathrm { E D L } } + \gamma   \mathcal { L } _ { \mathrm { J a c o b i a n } } , \quad \gamma = 1 0 0 ,\tag{25}
$$

where $\mathcal { L } _ { \mathrm { E D L } }$ is the Evidential Deep Learning loss (encouraging Dirichlet concentration on the correct class) with annealing, and $\mathcal { L } _ { \mathrm { J a c o b i a n } }$ is the Laplacian-contractive penalty (LCP) on the recurrent Jacobian. Training uses Adam with $\eta \; = \; 1 0 ^ { - 3 }$ for $\bar { N \; = \; 1 0 0 }$ epochs on the SUN-filtered training split, with early stopping on validation EDL loss; the best-validation-loss checkpoint is saved.

Computation of $\mathbf { \dot { \xi } } _ { \mathrm { c R N N } }$ . At inference time, the hGRU is run in bptt test mode to collect all T internal states. The cumulative uncertainty signal $\xi _ { \mathrm { c R N N } }$ is computed from the sequence of internal states as:

$$
\xi _ { \operatorname { c R N N } } = \sum _ { t = 1 } ^ { T } \varepsilon _ { t } , \qquad \varepsilon _ { t } = \frac { K } { \displaystyle \sum _ { k = 1 } ^ { K } \alpha _ { k } ^ { ( t ) } } , \qquad \alpha _ { k } ^ { ( t ) } = \operatorname { e x p } \bigl ( \ell _ { k } ^ { ( t ) } \bigr ) + 1 ,\tag{26}
$$

where $\ell _ { k } ^ { ( t ) }$ is the readout logit for class k at step $t ,   \alpha _ { k } ^ { ( t ) }$ is the corresponding Dirichlet concentration parameter (derived via the EDL exponential-evidence function $\operatorname { e x p } ( \ell _ { k } ^ { ( t ) } ) ) ,$ and $K = 2$ . The higher $\varepsilon _ { t } \; \dot { \mathbf { i } } \mathbf { s } ,$ the more uncertain the model is at step $t ; \xi _ { \mathrm { c R N N } }$ accumulates this uncertainty across all recurrent steps, yielding a scalar measure of total processing difficulty per image. Category choices and soft probabilities are derived from the final-step Dirichlet parameters.

RT mapper — a novel calibration contribution. The original cRNN framework [Goetschalckx et al., 2023] produces uncertainty estimates in arbitrary units and does not directly yield RT predictions in physical (seconds) units. To enable comparison on the SC behavioural benchmark, we introduce an additional calibration step: an RTMapper network is trained to regress $\xi _ { \mathrm { c R N N } }$ onto human RTs in seconds. The RTMapper is a one-hidden-layer MLP: Linear( $\mathrm { 1 \rightarrow 1 6 ) + R e L U + L i n e a r ( 1 6 \rightarrow 1 ) }$ , mapping the scalar ξ<sub>cRNN</sub> to a scalar RT prediction $\hat { r } \geq 0 .$ Four independent RTMapper instances (seeds {0, 1, 2, 3}) are trained on the Experiment 1 validation split (the same split used for validating NRM and RTify) using the paired observations $\{ ( \xi _ { \operatorname { c R N N } , i } , \thinspace r _ { \operatorname { h u m a n } , i } ) \} _ { i \in \mathcal { I } _ { \operatorname { v a l } } } ,$ , restricted to trials with valid $( > 0$ and finite) human RTs. The training objective is MSE; Adam with $\eta = 1 0 ^ { - 3 }$ for 50 epochs per seed; each seed initialised with a different torch.manual\_seed. This calibration step is a contribution beyond the original cRNN implementation and is motivated by the requirement to generate RT predictions in physical units suitable for joint evaluation with human behavioural data.

**LNR – Log-Normal Race [Rouder et al., 2015]**: The Log-Normal Race model implements a race between n = 2 independent accumulators, one per response alternative. Accumulator i has a finishing time drawn from a log-normal distribution: $T _ { i } \sim \mathrm { L o g N } _ { i }$ ormal $\iota ( \mu _ { i } , \sigma ^ { 2 } )$ . The winning response is determined by argmin $\mathrm { ~ } _ { i } \boldsymbol { T } _ { i }$ , and the response time is $\mathrm { R T } = \dot { t } _ { 0 } + \operatorname* { m i n } _ { i } T _ { i }$ where $t _ { 0 } > 0$ is the non-decision time. A two-parameter drift scheme separates target from distractor accumulators: the target accumulator has mean $\mu _ { t }$ (lower log-mean → faster) and each distractor accumulator has mean $\mu _ { d } > \mu _ { t }$ . The model has four free parameters $[ \mu _ { t } , \mu _ { d } , \sigma , t _ { 0 } ]$ , estimated on the training split by minimising the negative log-likelihood via L-BFGS-B with multiple random initialisations. At test time, $M = 6 4$ stochastic samples are drawn per trial via ancestral sampling; majority vote and sample median yield $\hat { y } _ { i } ^ { m }$ and $\hat { r } _ { i } ^ { m }$ , respectively.

**LBA – Linear Ballistic Accumulator[Brown and Heathcote, 2008]**: The Linear Ballistic Accumulator models each accumulator as rising linearly from a random starting point $k _ { i }   \sim   \operatorname { U n i f o r m } ( 0 , A )$ with a drift rate drawn from $d _ { i } \sim \mathcal { \dot { N } } ( v _ { i } , s _ { v } ^ { 2 } )$ , truncated to positive values, until reaching a fixed threshold $b > A$ . The response time for accumulator i (if $d _ { i } > 0 )   \mathrm { i s }   T _ { i } = ( b - \bar { k } _ { i } ) / d _ { i } ;$ the response is argmin $_ i T _ { i }$ and $\mathrm { R T } = t _ { 0 } + \operatorname * { m i n } _ { i } T _ { i }$ . The target accumulator has drift mean $v _ { t }$ and each distractor has mean $v _ { d } < v _ { t }$ The six free parameters $[ v _ { t } , v _ { d } , s _ { v } , A , b , t _ { 0 } ]$ are estimated by maximising the analytic log-likelihood via L-BFGS-B with multiple restarts. Simulation and evaluation follow the same $M = 6 4$ protocol as LNR.

**DDM – Drift Diffusion Model [Ratcliff and McKoon, 2008]**: The Drift Diffusion Model describes decision-making as the stochastic accumulation of evidence in a single decision variable $X _ { t }$ evolving as a Wiener process with drift $v$ and diffusion coefficient $\sigma ,$ between two absorbing boundaries ${ \mathfrak { a } } { \mathfrak { t } } \pm a .$ A response is made when $X _ { t }$ first reaches either boundary, determining both the choice and the decision time $\tau ,$ with total reaction time $\mathrm { R T } = t _ { 0 } + \tau$ where $t _ { 0 }$ is a non-decision time. The first-passage time distribution is given by the Wiener (diffusion) density with absorbing boundaries. DDM fitting is performed via the pyDDM package [Shinn et al., 2020].

Evaluation and bootstrapping. At test time, each model produces per-seed RT predictions $\{ r _ { k } \} _ { k = 1 } ^ { 4 }$ the point RT estimate is $\hat { r } = \operatorname * { m e d i a n } _ { - } ( r _ { k } )$ . For RTify, ensemble logits ¯l = median<sub>k</sub> $( \mathbf { l } _ { k } )$ also yield the predicted choice $\hat { y } = \arg \operatorname* { m a x } \mathbf { l }$ and soft probability $p = \mathrm { s o f t m a x } ( \bar { \mathbf { l } } ) _ { 1 }$ ; for $\mathbf { c R N N } ,   p$ is derived from the final-step Dirichlet parameters of the frozen hGRU. In both cases, the four per-seed RT values $\{ r _ { k } \} _ { k = 1 } ^ { 4 }$ constitute a stochastic sample pool per trial, providing the distributional variability required for KDE-based NLL estimation: for RTify this reflects different local minima reached under distinct random seeds; for cRNN it reflects variability across independently trained RTMapper instances applied to the same (deterministic) hGRU representation $\xi _ { \mathrm { c R N N } }$

**Evaluation metrics.** All metrics are first computed per discriminability level $d \in \mathcal { D }$ , then aggregated into a single global scalar. For each metric we report a human noise ceiling (NC), whose role depends on the metric type. Point metrics (Acc, AUC and $\kappa _ { \mathrm { a c c } } )$ evaluate model predictions against the ground-truth labels provided by the benchmark. The $\mathbf { N C }$ is the humans’ own score on the same ground-truth comparison $( \mathbf { e . g }$ . the fraction of trials on which the human choice matches the correct category), and model-human alignment is quantified as |∆| from it. Relational metrics (<sup>r</sup>RT and NLL) directly compare model outputs to human responses. For these the raw value itself quantifies alignment, while the NC measures human-to-human reliability (split-half correlation for $r _ { \mathrm { R T } }$ , leave-one-trial-out log-likelihood for NLL), so that a model can legitimately exceed the NC when it captures the group average better than one subset of observers agrees with another. The computation of each NC is detailed in the corresponding metric definition below. The full numerical results are reported in Table 1 (global comparison) and Table 5 (per-discriminability breakdown); psychometric, chronometric and negative log-likelihood curves are shown in Figure 2 (bottom). Table 4 summarises the notation used throughout this section.

**Accuracy (**Acc**):** Accuracy measures the proportion of test trials on which the model’s predicted category matches the ground-truth label. For discriminability level d:

$$
\operatorname { A c c } _ { d } ^ { m } = \frac { 1 } { N _ { d } ^ { \operatorname { t e s t } } } \sum _ { i \in \mathcal { T } _ { d } } \mathbf { 1 } \left[ \hat { y } _ { i } ^ { m } = y _ { i } \right] .\tag{27}
$$

The corresponding human accuracy is:

$$
\operatorname { A c c } _ { d } ^ { h } = \frac { 1 } { N _ { d } ^ { \mathrm { t e s t } } } \sum _ { i \in \mathcal { T } _ { d } } \mathbf { 1 } \left[ \hat { y } _ { i } ^ { s } = y _ { i } \right] .\tag{28}
$$

Table 4: Notation for the SC benchmark evaluation.

<table><tr><td>Category</td><td>Symbol</td><td>Definition</td></tr><tr><td rowspan="4">Subjects / Models</td><td> $S , \; s \in S$ </td><td>Set of human observers;  $| S | = N _ { s } = 8$ </td></tr><tr><td> $m$ </td><td>A computational model</td></tr><tr><td> $h$ </td><td>Human responses (all subjects, no distinction)</td></tr><tr><td> $M$ </td><td>Number of stochastic RT samples per trial (NRM: RTify, cRNN: M=4; LNR/LBA/DDM: M=100)</td></tr><tr><td rowspan="5">Conditions</td><td> $\mathcal { D }$ </td><td>Set of discriminability levels {0.2, 0.4, 0.6, 0.8, 1.0}</td></tr><tr><td> $d \in \mathcal { D }$ </td><td>A single discriminability level</td></tr><tr><td> $N _ { D } = 5$ </td><td>Number of discriminability levels</td></tr><tr><td> $N ^ { \mathrm { t e s t } }$ </td><td></td></tr><tr><td> $\mathcal { T } _ { d }$ </td><td>Total number of test trials  $d ; \left| \mathcal { T } _ { d } \right| = N _ { d } ^ { \mathrm { t e s t } }$  Subset of test trials at discriminability</td></tr><tr><td rowspan="5">Accuracy / Choice</td><td> $y _ { i } \in \{ 0 , 1 \}$ </td><td>Ground-truth label for trial i (0 = natural, 1 = manmade)</td></tr><tr><td> $\hat { y } _ { i } ^ { m } \in \{ 0 , \dot { 1 } \}$ </td><td>Predicted choice of model m on trial i (majority vote over M samples)</td></tr><tr><td> $\hat { y } _ { i } ^ { s } \in \{ 0 , 1 \}$ </td><td>Human observer s&#x27;s choice on trial i</td></tr><tr><td> $\widehat { p _ { i } ^ { m } } \in \widehat { [ 0 , 1 ] }$ </td><td> $M$  samples predicting Soft probability score: fraction of</td></tr><tr><td> $\operatorname { A c c } _ { d } ^ { m } , \operatorname { A c c } _ { d } ^ { h }$ </td><td>class 1 (or softmax output for RTify/cRNN) Model and human accuracy at discriminability level d</td></tr><tr><td rowspan="5">Reaction Times</td><td> $r t _ { i } ^ { h }$ </td><td>Observed human RT on trial i (seconds)</td></tr><tr><td> $\begin{array} { c } { \hat { r } _ { i , k } ^ { m } } \\ { \hat { r } _ { i } ^ { m } } \end{array}$ </td><td>k-th RT sample of model m on trial  $i , k = 1 , \ldots , M$ </td></tr><tr><td></td><td>Point-predicted RT of model m: median over M samples</td></tr><tr><td> $\mathrm { m R T } _ { d } ^ { h }$   $\mathrm { m R T } _ { d } ^ { m }$ </td><td>Median of predicted / observed human RTs at level d</td></tr><tr><td> $\hat { P } _ { d } ^ { m } ( \cdot )$ </td><td>KDE (Scott&#x27;s bandwidth) fitted to pooled model RT sam-</td></tr><tr><td rowspan="2"></td><td></td><td> $M   \times   \dot { N } _ { d } ^ { \mathrm { t e s t } }$  ples at level d (pool size ; RTs clipped to [0.001, 2.0] s)</td></tr><tr><td> $\hat { P } _ { d , \backslash i } ^ { h } ( \cdot )$ </td><td>fitted on  $d ,$  Leave-one-trial-out KDE of human RTs at level all trials except i</td></tr><tr><td rowspan="5">Curves (global)</td><td> $\mathbf { A } ^ { m } \in \mathbb { R } ^ { N _ { D } }$ </td><td> $[ \operatorname { A c c } _ { d _ { 1 } } ^ { m } , \ldots , \operatorname { A c c } _ { d _ { N _ { D } } } ^ { m } ]$  Psychometric vector</td></tr><tr><td> $\mathbf { A } ^ { h } \in \mathbb { R } ^ { N _ { D } }$ </td><td>Human psychometric vector</td></tr><tr><td> $\mathbf { m R T } ^ { m } \in \mathbb { R } ^ { N _ { D } }$ </td><td>Chronometric vector of model median RTs</td></tr><tr><td></td><td></td></tr><tr><td> $\mathbf { m R T } ^ { h } \in \mathbb { R } ^ { N _ { D } }$ </td><td>Chronometric vector of human median RTs</td></tr></table>

The global accuracy, for each model and for the human noise ceiling, is computed as the pooled proportion over all $N ^ { \mathrm { t e s t } }$ test trials:

$$
\operatorname { A c c } ( m ) = \frac { 1 } { N ^ { \mathrm { t e s t } } } \sum _ { i = 1 } ^ { N ^ { \mathrm { t e s t } } } \mathbf { 1 } \left[ \hat { y } _ { i } ^ { m } = y _ { i } \right] , \quad \operatorname { A c c } ( h ) = \frac { 1 } { N ^ { \mathrm { t e s t } } } \sum _ { i = 1 } ^ { N ^ { \mathrm { t e s t } } } \mathbf { 1 } \left[ \hat { y } _ { i } ^ { s } = y _ { i } \right] .\tag{29}
$$

**Area Under the ROC Curve (**AUC**):** The AUC measures how well the model’s soft probability scores discriminate the two scene categories. For discriminability level $d ,$ the AUC is the binary ROC-AUC computed from ground-truth labels and soft scores:

$$
\operatorname { A U C } _ { d } ^ { m } = \operatorname { R O C - A U C } \left( \{ y _ { i } \} _ { i \in \mathcal { T } _ { d } } , \; \{ p _ { i } ^ { m } \} _ { i \in \mathcal { T } _ { d } } \right) .\tag{30}
$$

The human AUC noise ceiling replaces $p _ { i } ^ { m }$ with the binary human choice $\hat { y } _ { i } ^ { s }$ (treated as a degenerate {0, 1} probability):

$$
\operatorname { A U C } _ { d } ^ { h } = \operatorname { R O C - A U C } \left( \{ y _ { i } \} _ { i \in \mathcal { T } _ { d } } , \; \{ \hat { y } _ { i } ^ { s } \} _ { i \in \mathcal { T } _ { d } } \right) .\tag{31}
$$

The global AUC, for both models and the human noise ceiling, is the macro-average across discriminability levels:

$$
\operatorname { A U C } ( m ) = \frac { 1 } { N _ { D } } \sum _ { d \in \mathcal { D } } \operatorname { A U C } _ { d } ^ { m } , \quad \operatorname { A U C } ( h ) = \frac { 1 } { N _ { D } } \sum _ { d \in \mathcal { D } } \operatorname { A U C } _ { d } ^ { h } .\tag{32}
$$

$\kappa _ { \mathrm { a c c } } \: ( \kappa _ { \mathrm { a c c } } ) { : } \: \kappa _ { \mathrm { a c c } }$ measures agreement between the model’s predicted labels and the ground truth beyond chance level, correcting for the marginal class frequencies observed at each discriminability level. Let $p _ { o } ^ { m } = \mathrm { A c c } _ { d } ^ { m }$ be the observed agreement and $p _ { e } ^ { m }$ the expected agreement under label-marginal independence. Then:

$$
\kappa _ { d } ^ { m } = \frac { p _ { o } ^ { m } - p _ { e } ^ { m } } { 1 - p _ { e } ^ { m } } .\tag{33}
$$

The human κ noise ceiling is obtained by applying the same formula with human choices $\hat { y } _ { i } ^ { s }$ against ground-truth labels, pooling all subjects within each discriminability level:

$$
\kappa _ { d } ^ { h } = \operatorname { C o h e n K a p p a } \left( \{ y _ { i } \} _ { i \in \mathcal { T } _ { d } } , \; \{ \hat { y } _ { i } ^ { s } \} _ { i \in \mathcal { T } _ { d } } \right) .\tag{34}
$$

The global metrics are macro-averaged across levels:

$$
\kappa _ { \operatorname { a c c } } ( m ) = \frac { 1 } { N _ { D } } \sum _ { d \in \mathcal { D } } \kappa _ { d } ^ { m } , \quad \kappa _ { \operatorname { a c c } } ( h ) = \frac { 1 } { N _ { D } } \sum _ { d \in \mathcal { D } } \kappa _ { d } ^ { h } .\tag{35}
$$

**Mean RT Negative Log-Likelihood** $( \mathrm { N L L } _ { \mathrm { R T } } )$ **:** The NLL measures how well the model’s RT distribution captures the observed human reaction times. A kernel density estimate (KDE) with Scott’s bandwidth rule is fitted to the pooled set of $M \times N _ { d } ^ { \mathrm { t e s t } }$ model RT samples at level d, with all values clipped to [0.001, 2.0] s before fitting:

$$
\hat { P } _ { d } ^ { m } ( \cdot ) = \operatorname { K D E } \left( \left\{ \hat { r } _ { i , k } ^ { m } \right\} _ { i \in \mathcal { T } _ { d } , \; k = 1 } ^ { M } \right) .\tag{36}
$$

The per-level and global NLL are:

$$
\operatorname { N L L } _ { d } ^ { m } = - \frac { 1 } { N _ { d } ^ { \operatorname { t e s t } } } \sum _ { i \in \mathcal { T } _ { d } } \operatorname { l o g } \hat { P } _ { d } ^ { m } \left( r t _ { i } ^ { h , \operatorname { c l i p } } \right) , \quad \operatorname { N L L } _ { \operatorname { R T } } ( m ) = \frac { 1 } { N _ { D } } \sum _ { d \in \mathcal { D } } \operatorname { N L L } _ { d } ^ { m } ,\tag{37}
$$

where $\mathit { r t } _ { i } ^ { h , \mathrm { c l i p } }   =   \mathrm { c l i p } ( \mathit { r t } _ { i } ^ { h } , 0 . 0 0 1 , 2 . 0 )$ and a small constant $\varepsilon   =   1 0 ^ { - 1 0 }$ is added inside the logarithm to prevent log 0. The human-human NLL noise ceiling is estimated by a leave-one-trial-out procedure within each level d. For each held-out trial $i \in \mathcal { T } _ { d } ,$ , a KDE is fitted to the remaining $N _ { d } ^ { \mathrm { t e s t } } - 1$ human RT values:

$$
\hat { P } _ { d , \setminus i } ^ { h } ( \cdot ) = \operatorname { K D E } \left( \left\{ \mathit { r t } _ { j } ^ { h , \operatorname { c l i p } }   :   j \in \mathcal { T } _ { d } ,   j \neq i \right\} \right) .\tag{38}
$$

The per-level and global LOTO NLL are:

$$
\operatorname { N L L } _ { d } ^ { h } = - \frac { 1 } { N _ { d } ^ { \operatorname { t e s t } } } \sum _ { i \in \mathcal { T } _ { d } } \operatorname { l o g } \hat { P } _ { d , \setminus i } ^ { h } \left( { r t } _ { i } ^ { h , \operatorname { c l i p } } \right) , \quad \operatorname { N L L } _ { \operatorname { R T } } ( h ) = \frac { 1 } { N _ { D } } \sum _ { d \in \mathcal { D } } \operatorname { N L L } _ { d } ^ { h } .\tag{39}
$$

**Correlation on Median** $\mathbf { R T }   ( r _ { \mathrm { R T } } ) \mathbf { : }$ This metric assesses whether the model reproduces the monotone decrease in human median RT as discriminability increases (the chronometric function). It is computed on an $N _ { D }$ -dimensional vector of per-level median RT and is therefore an intrinsically global metric. The per-level median RTs for model and human are:

$$
\operatorname { m R T } _ { d } ^ { m } = \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { d } } \left\{ \hat { r } _ { i } ^ { m } \right\} , \qquad \operatorname { m R T } _ { d } ^ { h } = \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { d } } \left\{ r t _ { i } ^ { h } \right\} .\tag{40}
$$

Let $\mathbf { m R T } ^ { m }   =   [ \mathrm { m R T } _ { d _ { 1 } } ^ { m } , \ldots , \mathrm { m R T } _ { d _ { N _ { D } } } ^ { m } ]$ and $\mathbf { m R T } ^ { h }$ be the corresponding $N _ { D }$ -vectors; then:

$$
r _ { \operatorname { R T } } ( m ) = \operatorname { P e a r s o n } \left( \mathbf { m R T } ^ { m } ,   \mathbf { m R T } ^ { h } \right) .\tag{41}
$$

The human-human noise ceiling for $r _ { \mathrm { R T } }$ is estimated by a split-half procedure across trials, repeated $B = 1 0 0$ times. In each iteration k, test trials are split into two halves and per-level median RT is computed in each half; no Spearman-Brown correction is applied:

$$
r _ { \operatorname { R T } } ( h ) = \frac { 1 } { B } \sum _ { k = 1 } ^ { B } \operatorname { P e a r s o n } \Bigl ( \bigl [ \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { d } \cap \mathcal { H } _ { 1 } ^ { ( k ) } } r t _ { i } ^ { h } \bigr ] _ { d } , \bigl [ \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { d } \cap \mathcal { H } _ { 2 } ^ { ( k ) } } r t _ { i } ^ { h } \bigr ] _ { d } \Bigr ) .\tag{42}
$$

Table 5: SC task: each block shows one metric across discriminability levels {0.2, 0.4, 0.6, 0.8, 1.0}. NRM has DINOv2 as visual backbone. Bold = best model per column; underline = second best. Average rank R¯ and Place repeat the global aggregation defined in Table 1.

<table><tr><td></td><td></td><td colspan="5">Discriminability Levels</td><td></td><td></td><td></td></tr><tr><td>Model</td><td>Metric</td><td>0.2</td><td>0.4</td><td>0.6</td><td>0.8</td><td>1.0</td><td>Avg</td><td>R (↓) Place</td><td></td></tr><tr><td>Human</td><td>Acc AUC</td><td>0.738</td><td>0.818</td><td>0.825</td><td>0.880</td><td>0.913</td><td>0.840 0.840</td><td></td><td></td></tr><tr><td>(NC)</td><td>κ</td><td>0.744 0.477</td><td>0.816 0.634</td><td>0.825 0.650</td><td>0.881 0.761</td><td>0.909 0.814</td><td>0.679</td><td></td><td></td></tr><tr><td></td><td>NLL</td><td>-1.396</td><td>-1.414</td><td>-1.402</td><td>-1.467</td><td>-1.385</td><td>-1.413</td><td></td><td></td></tr><tr><td colspan="10">Classical Sequential Sampling Approaches</td></tr><tr><td colspan="10"></td></tr><tr><td>LNR</td><td>Acc</td><td> $0 . 4 9 5 ^ { \mathrm { 0 . 2 4 3 } }$   $0 . 4 8 9 ^ { 0 . 2 5 5 }$ </td><td> $0 . 4 8 9 ^ { 0 . 3 2 9 }$   $0 . 4 8 8 ^ { 0 . 3 2 8 }$ </td><td> $0 . 4 7 5 ^ { \mathrm { 0 . 3 5 0 } }$   $0 . 4 7 6 ^ { \mathrm { 0 . 3 5 0 } }$ </td><td> $0 . 4 8 9 ^ { 0 . 3 9 1 }$   $0 . 4 9 0 ^ { 0 . 3 9 1 }$ </td><td> $0 . 5 1 6 ^ { 0 . 3 9 7 }$   $0 . 5 2 1 ^ { \mathrm { 0 . 3 8 8 } }$ </td><td> $0 . 4 9 1 ^ { 0 . 3 4 9 }$   $0 . 4 9 3 ^ { 0 . 3 4 7 }$ </td><td></td><td></td></tr><tr><td>[Rouder et al., 2015]</td><td>AUC</td><td> $- 0 . 0 2 1 ^ { \mathrm { 0 . 4 9 9 } }$ </td><td> $- 0 . 0 2 4 ^ { 0 . 6 5 8 }$ </td><td> $- 0 . 0 4 9 ^ { 0 . 6 9 9 }$ </td><td> $- 0 . 0 2 0 ^ { 0 . 7 8 1 }$ </td><td> $0 . 0 3 9 ^ { 0 . 7 7 5 }$ </td><td> $- 0 . 0 1 5 ^ { 0 . 6 9 4 }$ </td><td>4.60</td><td>6</td></tr><tr><td></td><td>κ NLL</td><td> $- \mathbf { 1 . 3 7 1 } ^ { 0 . 0 2 5 }$ </td><td> $- \mathbf { 1 . 3 9 7 } ^ { 0 . 0 1 7 }$ </td><td> $\mathbf { - 1 . 3 7 4 } ^ { \mathrm { 0 . 0 2 8 } }$ </td><td> $- 1 . 4 5 1 ^ { \mathrm { 0 . 0 1 6 } }$ </td><td> $\mathbf { - 1 . 3 7 8 } ^ { \mathrm { 0 . 0 0 7 } }$ </td><td> $- \mathbf { 1 . 3 9 4 } ^ { \mathrm { 0 . 0 1 9 } }$ </td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>LBA</td><td>Acc</td><td> $0 . 5 4 2 ^ { \mathrm { 0 . 1 9 6 } }$   $\overline { { 0 . 5 4 5 } } ^ { 0 . 1 9 9 }$ </td><td> $0 . 4 4 6 ^ { \mathrm { 0 . 3 7 1 } }$ </td><td> $0 . 5 2 8 ^ { \mathrm { 0 . 2 9 7 } }$ </td><td> $0 . 4 9 7 ^ { \mathrm { 0 . 3 8 3 } }$   $0 . 4 9 7 ^ { \mathrm { 0 . 3 8 4 } }$ </td><td> $0 . 5 6 3 ^ { \mathrm { 0 . 3 4 9 } }$ </td><td> $0 . 5 1 3 ^ { 0 . 3 2 8 }$   $0 . 5 1 8 ^ { 0 . 3 2 3 }$ </td><td></td><td>4</td></tr><tr><td>[Brown and Heathcote, 2008]</td><td>AUC</td><td> $\overline { { 0 . 0 8 8 } } ^ { 0 . 3 9 0 }$ </td><td> $0 . 4 4 6 ^ { \mathrm { 0 . 3 7 1 } }$   $- 0 . 1 0 8 ^ { 0 . 7 4 3 }$ </td><td> $0 . 5 2 8 ^ { \mathrm { 0 . 2 9 7 } }$   $0 . 0 5 6 ^ { 0 . 5 9 5 }$ </td><td> $- 0 . 0 0 7 ^ { 0 . 7 6 7 }$ </td><td> $0 . 5 7 2 ^ { 0 . 3 3 7 }$   $0 . 1 3 4 ^ { \mathrm { 0 . 6 8 0 } }$ </td><td> $0 . 0 3 3 ^ { 0 . 6 4 7 }$ </td><td>4.20</td><td></td></tr><tr><td></td><td>κ NLL</td><td> $\overline { { - 1 . 3 4 5 ^ { \mathrm { 0 . 0 5 0 } } } }$ </td><td> $- 1 . 3 6 8 ^ { \mathrm { 0 . 0 4 6 } }$ </td><td> $- 1 . 3 3 4 ^ { \mathrm { 0 . 0 6 8 } }$ </td><td> $- 1 . 4 3 1 ^ { 0 . 0 3 6 }$ </td><td> $- 1 . 2 9 1 ^ { \mathrm { 0 . 0 9 4 } }$ </td><td> $- 1 . 3 5 4 ^ { \mathrm { 0 . 0 5 9 } }$ </td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>DDM</td><td>Acc</td><td> $0 . 5 2 3 ^ { 0 . 2 1 5 }$   $0 . 5 2 2 ^ { 0 . 2 2 2 }$ </td><td> $0 . 4 7 9 ^ { 0 . 3 3 9 }$ </td><td> $0 . 4 9 9 ^ { 0 . 3 2 7 }$ </td><td> $0 . 5 4 0 ^ { 0 . 3 4 0 }$ </td><td> $0 . 4 9 6 ^ { \mathrm { 0 . 4 1 7 } }$ </td><td> $0 . 5 0 9 ^ { 0 . 3 3 2 }$ </td><td></td><td>5</td></tr><tr><td>[Ratcliff and McKoon, 2008]</td><td>AUC</td><td></td><td> $0 . 4 7 7 ^ { 0 . 3 4 0 }$ </td><td> $0 . 4 9 8 ^ { \mathrm { 0 . 3 2 7 } }$ </td><td> $0 . 5 3 9 ^ { 0 . 3 4 2 }$ </td><td> $0 . 4 9 7 ^ { \mathrm { 0 . 4 1 2 } }$ </td><td> $0 . 5 0 7 ^ { 0 . 3 3 3 }$ </td><td>4.40</td><td></td></tr><tr><td></td><td>κ</td><td> $0 . 0 4 3 ^ { \mathrm { 0 . 4 3 4 } }$ </td><td> $- 0 . 0 4 6 ^ { 0 . 6 8 1 }$ </td><td> $- 0 . 0 0 3 ^ { 0 . 6 5 4 }$ </td><td> $0 . 0 7 8 ^ { 0 . 6 8 2 }$ </td><td> $- 0 . 0 0 6 ^ { 0 . 8 2 0 }$ </td><td> $0 . 0 1 3 ^ { 0 . 6 6 6 }$ </td><td></td><td></td></tr><tr><td>Image-Computable Approaches</td><td>NLL</td><td> $- 1 . 3 5 7 ^ { \mathrm { 0 . 0 3 8 } }$ </td><td> $- 1 . 3 9 1 ^ { \mathrm { 0 . 0 2 3 } }$ </td><td> $- 1 . 3 6 9 ^ { 0 . 0 3 4 }$ </td><td> $- \mathbf { 1 . 4 5 2 } ^ { 0 . 0 1 5 }$ </td><td> $- 1 . 3 2 9 ^ { \mathrm { 0 . 0 5 6 } }$ </td><td> $- 1 . 3 8 0 ^ { 0 . 0 3 3 }$ </td><td></td><td></td></tr><tr><td colspan="10"></td></tr><tr><td></td><td>Acc</td><td> $0 . 4 6 7 ^ { 0 . 2 7 1 }$ </td><td> $0 . 7 5 0 ^ { \mathrm { 0 . 0 7 } }$ </td><td> $\mathbf { 0 . 7 9 6 } ^ { 0 . 0 2 9 }$ </td><td> $\mathbf { 0 . 8 6 1 } ^ { 0 . 0 2 }$ </td><td> $0 . 9 6 8 ^ { \mathrm { 0 . 0 5 6 } }$ </td><td> $0 . 7 8 6 ^ { \mathrm { 0 . 0 5 4 } }$ </td><td></td><td></td></tr><tr><td>RTify</td><td>AUC</td><td> $0 . 5 1 9 ^ { 0 . 2 2 5 }$ </td><td> $\underline{0.919}^{0.102}$ </td><td> $\mathbf { 0 . 9 3 7 } ^ { 0 . 1 1 1 }$ </td><td> $\underline { { 0 . 9 9 1 } } ^ { 0 . 1 1 1 }$ </td><td> $1 . 0 0 0 ^ { 0 . 0 9 1 }$ </td><td> $\overline { { \mathbf { 0 . 8 7 3 } } } ^ { 0 . 0 3 3 }$ </td><td>2.50</td><td>2</td></tr><tr><td>[Cheng et al., 2024]</td><td>κ</td><td> $0 . 0 5 7 ^ { \mathrm { 0 . 4 2 0 } }$ </td><td> $\overline{\underline{0.508}}^{0.126}$ </td><td> $\mathbf { 0 . 5 8 9 } ^ { 0 . 0 6 1 }$ </td><td> $\overline{0.725}^{0.036}$ </td><td> $\overline { { 0 . 9 3 3 } } ^ { 0 . 1 1 9 }$ </td><td> $0 . 5 6 2 ^ { 0 . 1 1 7 }$ </td><td></td><td></td></tr><tr><td></td><td>NLL</td><td> $- 0 . 2 0 2 ^ { 1 . 1 9 4 }$ </td><td> $\overline { { 0 . 1 5 7 } } ^ { 1 . 5 7 1 }$ </td><td> $- 0 . 2 1 9 ^ { 1 . 1 8 4 }$ </td><td> $0 . 2 1 1 ^ { 1 . 6 7 8 }$ </td><td> $- 0 . 1 6 0 ^ { 1 . 2 2 5 }$ </td><td> $\frac{\pi \times 1.5}{-0.042}  1.370$ </td><td></td><td></td></tr><tr><td></td><td> $\mathbf { A c c }$ </td><td> $0 . 3 7 9 ^ { 0 . 3 6 0 }$ </td><td> $0 . 5 3 6 ^ { 0 . 2 8 2 }$ </td><td> $0 . 6 2 7 ^ { 0 . 1 9 8 }$ </td><td> $0 . 5 6 6 ^ { \mathrm { 0 . 3 1 4 } }$ </td><td> $\mathbf { 0 . 9 3 7 } ^ { 0 . 0 2 4 }$ </td><td> $0 . 6 1 1 ^ { 0 . 2 2 9 }$ </td><td></td><td></td></tr><tr><td>cRNN [Goetschalckx et al., 2023]</td><td> $\mathbf { A U C }$ </td><td> $0 . 2 7 4 ^ { \mathrm { 0 . 4 7 0 } }$ </td><td> $0 . 6 1 5 ^ { 0 . 2 0 1 }$ </td><td> $0 . 6 0 6 ^ { 0 . 2 1 9 }$ </td><td> $0 . 6 4 0 ^ { 0 . 2 4 1 }$ </td><td> $1 . 0 0 0 ^ { 0 . 0 9 1 }$ </td><td> $0 . 6 2 7 ^ { 0 . 2 1 3 }$ </td><td>3.20</td><td>3</td></tr><tr><td></td><td>κ</td><td> $- 0 . 1 3 6 ^ { 0 . 6 1 3 }$ </td><td> $0 . 0 7 9 ^ { 0 . 5 5 5 }$ </td><td> $0 . 2 5 2 ^ { \mathrm { 0 . 3 9 8 } }$ </td><td> $0 . 1 3 4 ^ { \mathrm { 0 . 6 2 6 } }$ </td><td> $\mathbf { 0 . 8 6 9 } ^ { 0 . 0 5 5 }$ </td><td> $0 . 2 4 0 ^ { 0 . 4 4 0 }$ </td><td></td><td></td></tr><tr><td></td><td>NLL</td><td> $- 1 . 0 4 9 ^ { 0 . 3 4 7 }$ </td><td> $- 1 . 0 9 9 ^ { 0 . 3 1 6 }$ </td><td> $- 1 . 0 5 1 ^ { \mathrm { 0 . 3 5 1 } }$ </td><td> $- 1 . 1 4 7 ^ { 0 . 3 2 0 }$ </td><td> $- 0 . 9 7 0 ^ { 0 . 4 1 5 }$ </td><td> $- 1 . 0 6 3 ^ { 0 . 3 5 0 }$ </td><td></td><td></td></tr><tr><td></td><td>Acc</td><td> $\mathbf { 0 . 7 5 2 } ^ { 0 . 0 1 4 }$ </td><td> $\mathbf { 0 . 8 3 2 } ^ { 0 . 0 1 4 }$ </td><td> $\underline { { 0 . 8 5 7 } } ^ { 0 . 0 3 2 }$ </td><td> $\underline { { 0 . 7 9 0 } } ^ { 0 . 0 9 0 }$ </td><td> $\underline { { 0 . 9 4 0 } } ^ { 0 . 0 2 8 }$ </td><td> $\mathbf { 0 . 8 3 4 } ^ { \mathrm { 0 . 0 0 6 } }$ </td><td></td><td></td></tr><tr><td>NRM (ours)</td><td>AUC</td><td> $\mathbf { 0 . 8 5 2 } ^ { 0 . 1 0 8 }$ </td><td> $\mathbf { 0 . 9 0 7 } ^ { 0 . 0 9 1 }$ </td><td> $\overline{0.955}^{ 0.129}$ </td><td> $\overline { { \mathbf { 0 . 8 7 6 } } } ^ { 0 . 0 0 4 }$ </td><td> $\overline { { \mathbf { 0 . 9 8 8 } } } ^ { 0 . 0 7 9 }$ </td><td> $\underline { { 0 . 9 1 6 } } ^ { 0 . 0 7 5 }$ </td><td>2.10</td><td>1</td></tr><tr><td></td><td>κ</td><td> $\mathbf { 0 . 4 9 8 } ^ { 0 . 0 2 1 }$ </td><td> $\mathbf { 0 . 6 6 3 } ^ { 0 . 0 2 9 }$ </td><td> $\overline { { 0 . 7 1 4 } } ^ { \mathrm { 0 . 0 6 4 } }$ </td><td> $0 . 5 7 9 ^ { 0 . 1 8 2 }$ </td><td> $\underline { { 0 . 8 7 5 } } ^ { 0 . 0 6 0 }$ </td><td> $\overline { { \mathbf { 0 . 6 6 6 } } } ^ { 0 . 0 1 3 }$ </td><td></td><td></td></tr><tr><td></td><td>NLL</td><td> $- 0 . 3 2 7 ^ { 1 . 0 6 9 }$  1</td><td> $- 0 . 3 1 5 ^ { 1 . 1 0 0 }$ </td><td> $\overline { { - 0 . 2 7 } } 3 ^ { 1 . 1 2 9 }$ </td><td> $\overline { { - 0 . 3 5 } } 1 ^ { 1 . 1 1 6 }$ </td><td> $\overline { { - 0 . 2 3 } } 7 ^ { 1 . 1 4 8 }$ </td><td> $- 0 . 3 0 1 ^ { 1 . 1 1 2 }$ </td><td></td><td></td></tr></table>

**Extended results and discussion.** Tables 1 and 5 report the global and per-discriminability results; psychometric, chronometric, and NLL curves are shown in Figure 2 (bottom), and per-level RT distributions split by choice agreement are shown in Figure 4. The SC benchmark reveals a consistent asymmetry between choice metrics, where NRM is the closest model to the noise ceiling, and RT distribution fit (NLL), where the classical models dominate.

**Choice metrics: global overview (Table 1).** NRM achieves $\mathrm { A c c } ( m ) = 0 . 8 3 4 _ { - . 0 1 8 } ^ { + . 0 1 9 }$ , within 0.006 of the noise ceiling $( \mathrm { A c c } ( h ) = 0 . 8 4 0 )$ , the closest of all compared models and the only one to approach NC accuracy. RTify ranks second $( 0 . 7 8 6 _ { - . 0 2 2 } ^ { + . 0 2 0 } , | \Delta | = 0 . 0 5 4 )$ , while the classical models (LNR, LBA, DDM) remain near chance $( 0 . 4 9 1  –  0 . 5 1 3 )$ . The agreement-based metric $\kappa _ { \mathrm { a c c } } ( m )$ confirms the same ordering: $\mathrm { { N R M } = 0 . 6 6 6 _ { - . 0 3 7 } ^ { + . 0 3 7 } }$ (NC = 0.679, |∆| = 0.013), $\mathrm { R T i f y } = 0 . 5 6 2 _ { - . 0 2 8 } ^ { + . 0 2 8 } ,$ classical models $\leq 0 . 0 3 3$ . For AUC(m), the ranking differs slightly: RTify achieves the smallest absolute deviation from the NC $( | 0 . 8 7 \dot { 3 } - 0 . 8 4 0 | = 0 . 0 3 3 )$ , whereas NRM’s $\mathrm { A U C } ( m ) = 0 . 9 1 6$ lies 0.076 above NC — not a failure, but a consequence of NRM’s soft probability scores $p _ { i } ^ { m }$ being better calibrated to the ground-truth label than to the noisy binary NC derived from human choices. cRNN occupies an intermediate position $( \mathrm { A c c } = 0 . 6 1 1$ $\kappa _ { \mathrm { a c c } } = 0 . 2 4 0 )$ ), substantially above the classical models but well below NRM and RTify.

**Choice metrics: per-discriminability breakdown (Table 5, Figure 2).** At the hardest discriminability level $( d = 0 . 2$ , ambiguous images close to the category boundary), NRM achieves $\mathrm { A c c } _ { 0 . 2 } ^ { m } = 0 . 7 5 2$ and $\kappa _ { 0 . 2 } ^ { m } = 0 . 4 9 8$ (both ranked best; NC = 0.738, $| \vec { \Delta | } = 0 . 0 1 4$ and 0.021 respectively). RTify catastrophically fails at $\dot { d } = 0 . 2 \mathrm { : } \mathrm { A c c } _ { 0 . 2 } ^ { m } = 0$ .467 (below chance) and $\mathrm { A U C } _ { 0 . 2 } ^ { m } = 0 . \dot { 5 } 1 9   ( \approx  { \mathrm { \hat { 0 } . 5 } } )$ , indicating that the RTify accumulator trained on relatively easy images does not generalise to near-boundary stimuli. cRNN is even more extreme at $d = 0 . 2 \dot { : } \mathrm { A c c } _ { 0 . 2 } ^ { \check { m } } = \check { 0 } . 3 7 9$ and $\widetilde { \mathrm { A U C } } _ { 0 . 2 } ^ { m } = 0 . 2 7 4$ , both substantially below chance, suggesting that the cumulative uncertainty signal $\xi _ { \mathrm { c R N N } }$ inverts its discrimination direction for ambiguous images. At the easiest level $( d = 1 . \dot { 0 }$ , prototypical images), cRNN recovers to achieve the best $\mathrm { A c c } _ { 1 . 0 } ^ { m } \stackrel { \circ } { = } 0 . 9 3 7   ( \mathrm { N C } = 0 . 9 1 3 ,   | \Delta | = 0 . 0 \bar { 2 } 4 )$ and $\kappa _ { 1 . 0 } ^ { m }   =   0 . 8 6 9 \; ( \mathrm { N C } = 0 . 8 1 4 )$ just ahead of NRM $( \mathrm { A c } \tilde { \mathrm { c } } _ { 1 . 0 } ^ { \tilde { m } } = 0 . 9 4 0 , | \Delta | = 0 . 0 2 8 ;$ ranked second) and RTify $( 0 . 9 6 8 , | \Delta | = 0 . 0 5 6 )$ NRM is the only model to rank first or second on $\mathrm { A c c } _ { d } ^ { m }$ and $\kappa _ { d } ^ { m }$ across all five discriminability levels simultaneously, confirming its robustness to the full discriminability range.

![](images/page_30_chart_0.jpg)

Figure 4: Per-discriminability RT distributions for NRM on the SC task, split by choice agreement with the human observer. Each column corresponds to one discriminability level $d \in { \mathcal { D } } =$ $\{ 0 . 2 , 0 . 4 , 0 . 6 , 0 . 8 , 1 . 0 \}$ (left to right). Within each column, figure shows the agreement half-space $\mathcal { T } _ { d } ^ { + }$ and the disagreement half-space $\mathcal { T } _ { d } ^ { - }$ . The red histogram is the kernel density estimate $\hat { P } _ { d } ^ { m } ( \cdot )$ fitted to NRM predicted RTs on the corresponding partition ; the blue histogram is the leave-one-trialout human KDE $\hat { P } _ { d , \backslash i } ^ { h } ( \cdot )$ computed over the same trial subset, which serves as the RT distribution noise ceiling for that partition.

**RT alignment:** $r _ { \mathrm { R T } } ,   \mathrm { m R T } _ { d } ^ { m } ,$ and the chronometric function (Table 1). The human-human chronometric reliability for SC is notably low: $r _ { \mathrm { R T } } ( h ) = 0 . 2 6 3$ , reflecting that with only $N _ { D } = 5$ discriminability levels and $N _ { s } = 8$ observers, the split-half median-RT vectors are noisy. Despite this, both NRM and RTify achieve $r _ { \mathrm { R T } } ( m ) = 0 . 7 9 1$ , tracking the chronometric function more consistently than individual human observers do among themselves. cRNN reaches 0.713, and the classical models cluster between 0.278 and 0.493.

**RT distribution fit:** NLL<sub>RT</sub> **and the half-space split (Tables 1 and 5, Figure 4).** The global NLL ranking is the inverse of the choice ranking. LNR achieves the lowest $\overset{\circ}{\mathrm{NLL}}_{\mathrm{RT}}(\overset{\cdot}{m}) = \overset{\circ}{-1.394^{\pm .018}}$ (closest to $\mathrm { N C }   =   - 1 . 4 1 3 ,   \left| \Delta \right|   =   0 . 0 1 9 )$ , followed by DDM $( - 1 . 3 8 0 ,   | \Delta |   =   0 . 0 3 3 )$ and LBA (−1.354). NRM yields $\mathrm{NLL}_{\mathrm{RT}}^{\mathrm{'}}(m)=-0.301^{\pm .003} \left( \left| \Delta \right| = 1.112 \right.$ from NC), while RTify is similarly poor (−0.042). This apparent paradox — models that are near chance on choice predict RTs most accurately — is resolved by examining the structure of the RT distribution. Human RTs in the SC task are tightly constrained within the 500 ms response deadline, producing a narrow distribution that varies little across discriminability levels or images. Classical models, which do not condition their RT distribution on image content, fit this global marginal distribution well and thereby achieve low NLL on every trial; their NLL advantage reflects distributional uniformity, not behavioural alignment. Image-computable models (NRM, RTify) instead generate image-specific RT distributions $\hat { P } _ { d } ^ { m } ( \cdot )$ conditioned on visual embeddings. As visible for NRM (Figure 4), this results in predicted RT distributions that are more broadly spread around the human mode, rather than sharply peaked, reflecting the fact that the backbone embeddings modulate the drift rate trial-by-trial, flattening the predicted density relative to the aggregate human KDE.

**Summary.** NRM is the only model to simultaneously approach NC accuracy and κ across all discriminability levels (including the hardest, $d   =   0 . \dot { 2 } )$ , reproduce the monotone chronometric function $( r _ { \mathrm { R T } } = 0 . 7 9 1 )$ , and produce image-conditioned RT distributions that are selectively aligned with human RTs on agreement trials. RTify matches NRM on $r _ { \mathrm { R T } }$ and AUC but fails catastrophically at $d = 0 . 2$ (near-chance accuracy and $\mathrm { A U C ) }$ , indicating poor generalisation to near-boundary images. cRNN inverts discrimination polarity at low discriminability $\mathrm { \bar { ( A U C = 0 . 2 7 4 } }$ at $d = 0 . 2 )$ but recovers at $d = 1 . 0$ (best Acc and κ), reflecting a specificity to high-evidence images. The classical sequentialsampling models achieve the best NLL by fitting the marginal human RT distribution irrespective of image content, but predict at chance on choice across all levels.

## B.2 Random-dot Motion Task

The Random-dot motion (RDM) benchmark [Green et al., 2010, Cochrane et al., 2023, Cheng et al., 2024] operationalises evidence accumulation and binary decision-making through a Two-Alternative Forced-Choice (2AFC) paradigm. On each trial, participants observed a video of random dots moving against a noisy background; a fixed proportion of dots moved coherently either to the left or to the right, while the remaining dots moved in random directions. Observers reported the perceived direction of coherent motion (left or right) with no deadline, recording both a binary choice and a free response time (RT).

The degree of visual evidence is parametrised by the coherence level c, i.e. the fraction of dots moving coherently. Seven coherence levels are used: $\mathcal { C } = \{ 0 . 8 ,   1 . 6 ,   3 . 2 ,   6 . 4 ,$ , 12.8, 25.6, 51.2}%, spanning from near-chance (0.8%) to near-ceiling (51.2%) performance, with $N _ { c } = | \mathcal { C } | = 7 .$

The dataset [Green et al., 2010, Cochrane et al., 2023] was collected from $N _ { s } = 2 1$ human observers $( S = \{ 1 , \ldots , 2 1 \} )$ , each of whom responded to multiple trials across all coherence levels. Every trial is a 2sec greyscale $1 2 6 \times 1 2 6 \mathrm { p x }$ resolution video, recorded at 75 Hz $( T = 1 5 0 \; \mathrm { f r a m e s } )$ . The full dataset was partitioned into training (80%), validation (10%), and test (10%) sets using a fixed random seed (42), yielding $N ^ { \mathrm { t e s t } } = 5  { \widetilde { 4 } } 3  { \widetilde { 8 } }$ test trials distributed across the seven coherence levels. Stratification was performed at the video level to prevent any stimulus from appearing in more than one split.

Motion-energy embeddings are employed to serve as input to the Neural Race Model: each RDM video is processed by a bank of 3D spatiotemporal Gabor filters [Adelson and Bergen, 1985], yielding a fixed, parameter-free feature representation that is biologically motivated and interpretable.

The benchmark evaluates computational models of decision-making on their ability to reproduce human behaviour in whether the model predicts the same direction as the ground-truth motion across coherence levels (the psychometric function) and whether the model reproduces the speed-accuracy trade-off and the monotone decrease in median RT as coherence increases (the chronometric function).

**Compared models (Training Details).** NRM is compared against one neural model (RTify[Cheng et al., 2024] ) and three statistical model on the RDM benchmark: Log-Normal Race (LNR)[Rouder et al., 2015], Linear Ballistic Accumulator (LBA)[Brown and Heathcote, 2008] and Drift Diffusion Model (DDM)[Ratcliff and McKoon, 2008]. Statistical approaches were already introduced in AppendixB.1.

**RTify (Video Computable) [Cheng et al., 2024].** RTify augments a frozen neural backbone with a differentiable evidence-accumulation mechanism to predict reaction times. The backbone is an AlexNet with batch normalisation followed by a single-layer LSTM (hidden size 4096), trained on synthetic RDM videos to predict motion direction. The backbone is trained from scratch on 5,000 synthetically generated stimuli per coherence level. The RTify wrapper takes the pre-computed LSTM hidden-state sequence $\mathbf { h } \in \mathbb { R } ^ { T \times 4 0 9 6 }$ (with $T = \dot { 1 5 0 }$ frames). Four modules constitute the wrapper: (i) a linear evidence projection $\mathbf { e } = \mathbf { h }   \mathbf { W } _ { \mathrm { l i n } } \in \mathbb { R } ^ { T } ; \mathrm { ( i i ) }$ learnable temporal re-weighting $s _ { t } = e _ { t } \cdot w _ { t } + b _ { t } ; ( \mathrm { \ddot { i } \ddot { i } } )$ a cumulative evidence trajectory $\begin{array} { r } { S _ { t } = \sum _ { k = 1 } ^ { t } s _ { k } ; ( \mathrm { i v } ) } \end{array}$ a learnable scalar threshold $\vartheta .$ The decision time is defined as the first frame at which $| S _ { t }$ | crosses $\vartheta ,$ implemented with a differentiable surrogate (DiffDecision). The decision logit is the dot product of per-frame backbone logits $\mathbf { f c } _ { 1 } ( \mathbf { h } )$ with a soft temporal-attention mask that down-weights frames after the decision time.

Evaluation strategy. Because the RTify wrapper is deterministic for a fixed input, triallevel RT variability in our benchmark is introduced by attaching, to each human test trial, randomly drawn synthetic stimuli from a pre-computed pool at the matching coherence level. This pool consists of $N _ { \mathrm { s y n } } = 2 0 4 8$ synthetic videos per coherence level whose backbone hidden states are pre-computed. This pool serves as the source of stochastic variability across trials. For example, to construct the KDE pool used to estimate $\hat { P } _ { c } ^ { \mathrm { R T i f y } }$ , an additional $N _ { \mathrm { p o o l } } = 4 0 9 6$ representations are sampled with replacement from the pool at coherence c (so some stimuli may appear more than once), and the model is run on all of them. This construction is theoretically sound due to the intrinsic nature of the Random-dot motion (RDM) paradigm. In the RDM task, stimuli are algorithmically generated sequences of moving dots, where the structural difficulty and the identity of the stimulus are entirely defined by the macroscopic coherence level. The exact spatial configuration and trajectories of the individual dots are merely stochastic noise.

**Evaluation metrics.** All metrics are first computed per coherence level $c \in { \mathcal { C } } ,$ then aggregated into a single global scalar by averaging across the $N _ { c } = 7$ levels. As in the SC benchmark, each metric carries a human noise ceiling (NC) whose role depends on its type: for the point metrics (Acc, AUC, $\kappa _ { \mathrm { a c c } } )$ , the NC is the human score against ground-truth labels and alignment is measured as $| \Delta | ;$ for the relational metrics (<sup>r</sup>RT, NLL), the raw value directly quantifies model–human agreement and the NC is a human-to-human reliability estimate (split-half for <sup>r</sup>RT, leave-one-trial-out for NLL). The full numerical results are reported in Table 2 (global comparison) and Table 7 (per-coherence breakdown); psychometric, chronometric and negative log-likelihood curves are shown in Figure 2 (top). Table 6 summarises the notation used throughout this chapter.

Table 6: Notation for the RDM benchmark evaluation.

<table><tr><td>Category</td><td>Symbol</td><td>Definition</td></tr><tr><td rowspan="3">Subjects / Models</td><td> $S , \; s \in S$ </td><td> $| S | = N _ { s } = \mathrm { 2 1 }$  Set of human observers;</td></tr><tr><td> $m$   $h \left( \mathrm { p o o l e d } \right)$ </td><td>A computational model Pooled human responses (all subjects, no distinction)</td></tr><tr><td> $M$ </td><td>trial Number of stochastic forward passes per (NRM/LNR/LBA/DDM: M = 64)</td></tr><tr><td rowspan="4">Conditions</td><td> $\mathcal { C }$ </td><td>Set of coherence levels { 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2</td></tr><tr><td> $c \in \mathcal { C }$ </td><td> $9 \%$  single coherence level  $\mathbf { A }$ </td></tr><tr><td> $N _ { c } = 7$ </td><td>Number of coherence levels</td></tr><tr><td> $N ^ { \mathrm { t e s t } } = 5 4 3 8$ </td><td>Total number of test trials</td></tr><tr><td rowspan="4">Accuracy / Choice</td><td> $\mathcal { T } _ { c }$   $y _ { i } \in \{ 0 , 1 \}$ </td><td> $c ; | \mathcal { T } _ { c } | = N _ { c } ^ { \mathrm { t e s t } }$  Subset of test trials at coherence Ground-truth direction label for trial i</td></tr><tr><td> $\hat { y } _ { i } ^ { m } \in \{ 0 , 1 \}$ </td><td>Predicted choice of model m on trial i (majority vote over</td></tr><tr><td> $\hat { y } _ { i } ^ { s } \in \{ 0 , 1 \}$ </td><td>M samples) Human observer choice on trial i  $s   ^ { \prime } \mathbf { S }$ </td></tr><tr><td> $\mathrm { A c c } _ { c } ^ { m }$   $\mathrm { A c c } _ { c } ^ { h }$ </td><td>Model accuracy at coherence c Human accuracy at coherence c</td></tr><tr><td rowspan="5">Reaction Times</td><td> $r t _ { i } ^ { h }$   $\hat { r } _ { i } ^ { m }$ </td><td>Observed human RT on trial i (seconds)</td></tr><tr><td> $\mathrm { m R T } _ { c } ^ { m }$ </td><td>Predicted RT of model m on trial i (median over M samples)  $\mathrm { n } _ { i \in \mathcal { T } _ { c } } \{ \hat { r } _ { i } ^ { m } \}$  Median of predicted RTs at coherence c: mediai</td></tr><tr><td> $\mathrm { m R T } _ { c } ^ { h }$ </td><td>Median of observed human RTs at coherence c:</td></tr><tr><td></td><td> $\operatorname { i a n } _ { i \in \mathcal { T } _ { c } } \{ r t _ { i } ^ { h } \}$  medi</td></tr><tr><td> $p _ { i } ^ { m } \in [ 0 , 1 ]$ </td><td>Soft probability score: fraction of M samples predicting class 1</td></tr><tr><td rowspan="2">RT Distributions</td><td> $\hat { P } _ { c } ^ { m } ( \cdot )$ </td><td>KDE (Scott&#x27;s bandwidth) fitted to the pooled model RT</td></tr><tr><td> $\hat { P } _ { c , \backslash i } ^ { h } ( \cdot )$ </td><td> $M \times \dot { N } _ { c } ^ { \mathrm { t e s t } } )$  samples at coherence c (pool size: Leave-one-trial-out KDE of human RTs at coherence fitted  $c ,$  on all trials except i</td></tr><tr><td rowspan="4">Curves (global)</td><td> $\mathbf { A } ^ { m } \in \mathbb { R } ^ { N _ { c } }$ </td><td> $[ \mathrm { A c c } _ { c _ { 1 } } ^ { m } , \ldots , \mathrm { A c c } _ { c _ { N _ { c } } } ^ { m } ]$  Psychometric vector:</td></tr><tr><td> $\mathbf { A } ^ { h } \in \mathbb { R } ^ { N _ { c } }$ </td><td>Human psychometric vector</td></tr><tr><td> $\mathbf { m R T } ^ { m } \in \mathbb { R } ^ { N _ { c } }$ </td><td></td></tr><tr><td> $\mathbf { m R T } ^ { h } \in \mathbb { R } ^ { N _ { c } }$ </td><td>Chronometric vector of model median RTs Chronometric vector of human median RTs</td></tr></table>

**Accuracy (**Acc): Accuracy measures the proportion of test trials on which the model’s predicted direction matches the ground-truth label. For coherence level c:

$$
\operatorname { A c c } _ { c } ^ { m } = \frac { 1 } { N _ { c } ^ { \mathrm { t e s t } } } \sum _ { i \in \mathcal { T } _ { c } } \mathbf { 1 } \left[ \hat { y } _ { i } ^ { m } = y _ { i } \right] .\tag{43}
$$

The corresponding human accuracy is:

$$
\mathrm { A c c } _ { c } ^ { h } = \frac { 1 } { N _ { c } ^ { \mathrm { t e s t } } } \sum _ { i \in \mathcal { T } _ { c } } \mathbf { 1 } \left[ \hat { y } _ { i } ^ { s } = y _ { i } \right] .\tag{44}
$$

The global accuracy, for each model and for the human-human noise ceiling, is the macroaverage across coherence levels:

$$
\operatorname { A c c } ( m ) = \frac { 1 } { N _ { c } } \sum _ { c \in \mathcal { C } } \operatorname { A c c } _ { c } ^ { m } , \quad \operatorname { A c c } ( h ) = \frac { 1 } { N _ { c } } \sum _ { c \in \mathcal { C } } \operatorname { A c c } _ { c } ^ { h } .\tag{45}
$$

**Area Under the ROC Curve (**AUC): The AUC measures how well the model’s confidence scores discriminate the two directions. For coherence level $c _ { \flat }$ the AUC is the macro one-vsrest ROC-AUC computed from ground-truth labels and soft probability scores:

$$
\operatorname { A U C } _ { c } ^ { m } = \operatorname { R O C - A U C } \left( \{ y _ { i } \} _ { i \in \mathcal { T } _ { c } } , \; \{ p _ { i } ^ { m } \} _ { i \in \mathcal { T } _ { c } } \right) .\tag{46}
$$

The human AUC noise ceiling replaces $p _ { i } ^ { m }$ with the binary human choice $\hat { y } _ { i } ^ { s }$ :

$$
\operatorname { A U C } _ { c } ^ { h } = \operatorname { R O C - A U C } \left( \{ y _ { i } \} _ { i \in \mathcal { T } _ { c } } , \; \{ \hat { y } _ { i } ^ { s } \} _ { i \in \mathcal { T } _ { c } } \right) ,\tag{47}
$$

The global AUC is the AUC average across all coherence levels, for both models and human-within:

$$
\operatorname { A U C } ( m ) = \frac { 1 } { N _ { c } } \sum _ { c \in \mathcal { C } } \operatorname { A U C } _ { c } ^ { m } , \quad \operatorname { A U C } ( h ) = \frac { 1 } { N _ { c } } \sum _ { c } \operatorname { A U C } _ { c } ^ { h } .\tag{48}
$$

**Cohen’s kappa** $( \kappa _ { \mathrm { a c c } } )$ : The $\kappa _ { \mathrm { a c c } }$ measures agreement between the model’s predicted labels and the ground truth beyond chance level, correcting for the marginal class frequencies observed at each coherence. Let $p _ { o } ^ { m }   =   \mathrm { A c c } _ { c } ^ { m }$ be the observed agreement and $p _ { e } ^ { m }$ the expected agreement under label-marginal independence. Then:

$$
\kappa _ { c } ^ { m } = \frac { p _ { o } ^ { m } - p _ { e } ^ { m } } { 1 - p _ { e } ^ { m } } .\tag{49}
$$

The human $\kappa _ { \mathrm { a c c } }$ noise ceiling is obtained by applying the same formula with human choices $\hat { y } _ { i } ^ { s }$ against ground-truth labels, pooling all subjects within each coherence level:

$$
\kappa _ { c } ^ { h } = \operatorname { C o h e n K a p p a } \left( \{ y _ { i } \} _ { i \in \mathcal { T } _ { c } } , \; \{ \hat { y } _ { i } ^ { s } \} _ { i \in \mathcal { T } _ { c } } \right) ,\tag{50}
$$

The global metrics are averaged as follows:

$$
\kappa _ { \operatorname { a c c } } ( m ) = \frac { 1 } { N _ { c } } \sum _ { c \in \mathcal { C } } \kappa _ { c } ^ { m } , \quad \kappa _ { \operatorname { a c c } } ( h ) = \frac { 1 } { N _ { c } } \sum _ { c } \kappa _ { c } ^ { h } .\tag{51}
$$

**Mean Negative Log-Likelihood** $( \mathrm { N L L } _ { \mathrm { R T } } ) { : }$ The NLL measures how well the model’s RT distribution captures the observed human reaction times. A kernel density estimate (KDE) with Scott’s bandwidth rule is fitted to the pooled set of $M \times N _ { c } ^ { \mathrm { t e s t } }$ model RT samples at coherence c:

$$
\hat { P } _ { c } ^ { m } ( \cdot ) = \operatorname { K D E } \left( \left\{ \hat { r } _ { i , k } ^ { m } \right\} _ { i \in \mathcal { T } _ { c } , \; k = 1 } ^ { M } \right) ,\tag{52}
$$

where all RT values are clipped to [0.01, 5.0] s before fitting. The model per-coherence NLL and the model global NLL are computed as follows:

$$
\mathrm { N L L } _ { c } ^ { m } = - \frac { 1 } { N _ { c } ^ { \mathrm { t e s t } } } \sum _ { i \in \mathcal { T } _ { c } } \log \hat { P } _ { c } ^ { m } \left( r t _ { i } ^ { h } \right) , \quad \mathrm { N L L } _ { \mathrm { R T } } ( m ) = \frac { 1 } { N _ { c } } \sum _ { c \in \mathcal { C } } \mathrm { N L L } _ { c } ^ { m } .\tag{53}
$$

A small constant $\varepsilon   =   1 0 ^ { - 1 0 }$ is added inside the logarithm to prevent log 0. The humanhuman NLL noise ceiling is estimated by a leave-one-trial-out procedure within each coherence level c. For each held-out trial $\dot { i \in \mathcal { T } _ { c } } ,$ a KDE is fitted to the remaining $N _ { c } ^ { \mathrm { t e s t } } - 1$ human RT values:

$$
\hat { P } _ { c , \backslash i } ^ { h } ( \cdot ) = \operatorname { K D E } \left( \left\{ \mathit { r t } _ { j } ^ { h }   :   j \in \mathcal { T } _ { c } ,   j \neq i \right\} \right) .\tag{54}
$$

The per-coherence and global LOTO NLL are:

$$
\operatorname { N L L } _ { c } ^ { h } = - \frac { 1 } { N _ { c } ^ { \operatorname { t e s t } } } \sum _ { i \in \mathcal { T } _ { c } } \operatorname { l o g } \hat { P } _ { c , \setminus i } ^ { h } \left( r t _ { i } ^ { h } \right) , \quad \operatorname { N L L } _ { \operatorname { R T } } ( h ) = \frac { 1 } { N _ { c } } \sum _ { c \in \mathcal { C } } \operatorname { N L L } _ { c } ^ { h } .\tag{55}
$$

Table 7: RDM task: per-coherence model comparison. RT: median (ms). NLL: negative loglikelihood (lower is better). AUC: area under ROC curve grouped by coherence. κ: Cohen's kappa. Avg: mean across the 7 coherence levels. Human (NC): noise ceiling (AUC/κ vs. ground-truth labels; $\mathrm { N L L } = \mathrm { L O T O } )$ . Average rank R¯ and Place repeat the global aggregation defined in Table 2.

<table><tr><td colspan="13">Coherence Levels (%)</td></tr><tr><td>Model</td><td>Metric 0.8</td><td></td><td>1.6</td><td>3.2</td><td>6.4</td><td>12.8</td><td>25.6</td><td>51.2</td><td>Avg</td><td>R (↓) Place</td><td></td></tr><tr><td>Human</td><td>Acc</td><td>0.491</td><td>0.533</td><td>0.567</td><td>0.607</td><td>0.711</td><td>0.930</td><td>0.987</td><td>0.689</td><td></td><td></td></tr><tr><td>(NC)</td><td>RT</td><td>714</td><td>703</td><td>683</td><td>666</td><td>642</td><td>568</td><td>503</td><td>640</td><td></td><td></td></tr><tr><td rowspan="4"></td><td>NLL</td><td>0.010</td><td>0.035</td><td>0.023</td><td>-0.042</td><td> $- 0 . 1 2 2$ </td><td>-0.497</td><td>-0.835</td><td>-0.204</td><td></td><td></td></tr><tr><td>AUC</td><td>0.491</td><td>0.534</td><td>0.567</td><td>0.607</td><td>0.711</td><td>0.930</td><td>0.988</td><td>0.690</td><td></td><td></td></tr><tr><td>κ</td><td>-0.018</td><td>0.068</td><td>0.133</td><td>0.213</td><td>0.423</td><td>0.860</td><td>0.974</td><td>0.379</td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

| Classical Sequential Sampling Appro Acc L[RNoRuder et al., 2015] RT | aches0.483<sup>0</sup>.00862490 | 0.497<sup>0</sup>.036626<sup>77</sup> | 0.479<sup>0</sup>.088624<sup>59</sup> | 0.487<sup>0</sup>.120625<sup>41</sup> | 0.477<sup>0</sup>.234624<sup>18</sup> | 0.456<sup>0</sup>.4<sup>74</sup>625<sup>57</sup> | 0.497<sup>0</sup>.4<sup>90</sup>626<sup>123</sup> | 0.482<sup>0</sup>.207625<sup>15</sup> |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NLL | 0.046<sup>0</sup>.0<sup>36</sup> | 0.070<sup>0</sup>.0<sup>35</sup> | 0.042<sup>0</sup>.0<sup>19</sup> | -0.033<sup>0</sup>.0<sup>09</sup> | -0.111<sup>0</sup>.011 | -0.393<sup>0</sup>.104 | -0.472<sup>0</sup>.363 | -0.121<sup>0</sup>.083 | 4.20 | 5 |
| AUC | 0.483<sup>0</sup>.008 | 0.497<sup>0</sup>.037 | 0.479<sup>0</sup>.088 | 0.486<sup>0</sup>.121 | 0.477<sup>0</sup>.234 | 0.456<sup>0</sup>.4<sup>74</sup> | 0.497<sup>0</sup>.4<sup>91</sup> | 0.482<sup>0</sup>.208 |  |  |
| κ | -0.033<sup>0</sup>.0<sup>15</sup> | -0.005<sup>0</sup>.0<sup>73</sup> | -0.043<sup>0</sup>.176 | -0.028<sup>0</sup>.241 | -0.046<sup>0</sup>.469 | -0.088<sup>0</sup>.948 | -0.006<sup>0</sup>.980 | -0.036<sup>0</sup>.415 |  |  |
| Acc | 0.496<sup>0</sup>.005 | 0.496<sup>0</sup>.037 | 0.510<sup>0</sup>.057 | 0.505<sup>0</sup>.102 | 0.509<sup>0</sup>.202 | 0.519<sup>0</sup>.411 | 0.501<sup>0</sup>.486 | 0.505<sup>0</sup>.184 |  |  |
| L[BBrAown and Heathcote, 2008] RT | 636<sup>78</sup> | 635<sup>68</sup> | 634<sup>49</sup> | 634<sup>32</sup> | 635<sup>7</sup> | 635<sup>67</sup> | 633<sup>130</sup> | 635<sup>5</sup> |  |  |
| NLL | 0.043<sup>0</sup>.0<sup>33</sup> | 0.072<sup>0</sup>.0<sup>37</sup> | 0.042<sup>0</sup>.0<sup>19</sup> | -0.029<sup>0</sup>.0<sup>13</sup> | -0.108<sup>0</sup>.014 | -0.385<sup>0</sup>.112 | -0.456<sup>0</sup>.379 | -0.117<sup>0</sup>.087 | 3.00 | 3 |
| AUC | 0.496<sup>0</sup>.005 | 0.496<sup>0</sup>.038 | 0.510<sup>0</sup>.057 | 0.505<sup>0</sup>.102 | 0.509<sup>0</sup>.202 | 0.519<sup>0</sup>.411 | 0.499<sup>0</sup>.4<sup>89</sup> | 0.505<sup>0</sup>.185 |  |  |
| κ | -0.008<sup>0</sup>.0<sup>10</sup> | -0.008<sup>0</sup>.0<sup>76</sup> | 0.019<sup>0</sup>.114 | 0.010<sup>0</sup>.203 | 0.018<sup>0</sup>.405 | 0.039<sup>0</sup>.821 | -0.002<sup>0</sup>.976 | 0.010<sup>0</sup>.369 |  |  |
| Acc | 0.517<sup>0</sup>.026 | 0.515<sup>0</sup>.018 | 0.471<sup>0</sup>.096 | 0.510<sup>0</sup>.097 | 0.486<sup>0</sup>.225 | 0.506<sup>0</sup>.424 | 0.502<sup>0</sup>.485 | 0.501<sup>0</sup>.188 |  |  |
| D[RDaMtcliff and McKoon, 2008] RT | 624<sup>90</sup> | 625<sup>78</sup> | 623<sup>60</sup> | 624<sup>42</sup> | 624<sup>18</sup> | 625<sup>57</sup> | 627<sup>124</sup> | 625<sup>15</sup> |  |  |
| NLL | 0.046<sup>0</sup>.0<sup>36</sup> | 0.072<sup>0</sup>.0<sup>37</sup> | 0.043<sup>0</sup>.0<sup>20</sup> | -0.035<sup>0</sup>.0<sup>07</sup> | -0.113<sup>0</sup>.009 | -0.398<sup>0</sup>.099 | -0.469<sup>0</sup>.366 | -0.122<sup>0</sup>.082 | 3.60 | 4 |
| AUC | 0.517<sup>0</sup>.026 | 0.517<sup>0</sup>.017 | 0.471<sup>0</sup>.096 | 0.512<sup>0</sup>.095 | 0.486<sup>0</sup>.225 | 0.506<sup>0</sup>.424 | 0.503<sup>0</sup>.485 | 0.502<sup>0</sup>.188 |  |  |
| κ | 0.033<sup>0</sup>.0<sup>51</sup> | 0.033<sup>0</sup>.0<sup>35</sup> | -0.058<sup>0</sup>.191 | 0.023<sup>0</sup>.190 | -0.028<sup>0</sup>.451 | 0.013<sup>0</sup>.847 | 0.006<sup>0</sup>.968 | 0.003<sup>0</sup>.376 |  |  |
| Video-Computable Approaches |  |  |  |  |  |  |  |  |  |  |
| Acc | 0.503<sup>0</sup>.012 | 0.517<sup>0</sup>.016 | 0.514<sup>0</sup>.053 | 0.539<sup>0</sup>.068 | 0.585<sup>0</sup>.126 | 0.557<sup>0</sup>.373 | 0.621<sup>0</sup>.366 | 0.548<sup>0</sup>.141 |  |  |
| R[CThifeyng et al., 2024] RT | 613<sup>101</sup> | 680<sup>23</sup> | 640<sup>43</sup> | 613<sup>53</sup> | 627<sup>15</sup> | 587<sup>19</sup> | 560<sup>57</sup> | 617<sup>23</sup> |  |  |
| NLL | 0.090<sup>0</sup>.0<sup>80</sup> | 0.139<sup>0</sup>.1<sup>04</sup> | 0.107<sup>0</sup>.084 | 0.034<sup>0</sup>.0<sup>76</sup> | -0.037<sup>0</sup>.0<sup>85</sup> | -0.318<sup>0</sup>.179 | -0.482<sup>0</sup>.353 | -0.067<sup>0</sup>.137 | 2.40 | 2 |
| AUC | 0.503<sup>0</sup>.012 | 0.517<sup>0</sup>.017 | 0.514<sup>0</sup>.053 | 0.539<sup>0</sup>.068 | 0.585<sup>0</sup>.126 | 0.557<sup>0</sup>.373 | 0.621<sup>0</sup>.367 | 0.548<sup>0</sup>.142 |  |  |
| κ | 0.005<sup>0</sup>.0<sup>23</sup> | 0.033<sup>0</sup>.0<sup>35</sup> | 0.027<sup>0</sup>.106 | 0.077<sup>0</sup>.136 | 0.170<sup>0</sup>.253 | 0.114<sup>0</sup>.746 | 0.241<sup>0</sup>.733 | 0.095<sup>0</sup>.284 |  |  |
| Acc | 0.519<sup>0</sup>.028 | 0.578<sup>0</sup>.045 | 0.648<sup>0</sup>.081 | 0.820<sup>0</sup>.213 | 0.995<sup>0</sup>.284 | 1.000<sup>0</sup>.0<sup>70</sup> | 1.000<sup>0</sup>.0<sup>13</sup> | 0.794<sup>0</sup>.105 |  |  |
| N(oRurMs) RT | 672<sup>42</sup> | 672<sup>31</sup> | 672<sup>11</sup> | 662<sup>4</sup> | 632<sup>10</sup> | 582<sup>14</sup> | 532<sup>29</sup> | 632<sup>8</sup> |  |  |
| NLL | 0.029<sup>0</sup>.0<sup>19</sup> | 0.053<sup>0</sup>.0<sup>18</sup> | 0.036<sup>0</sup>.0<sup>13</sup> | -0.023<sup>0</sup>.0<sup>19</sup> | -0.095<sup>0</sup>.0<sup>27</sup> | -0.393<sup>0</sup>.104 | -0.633<sup>0</sup>.202 | -0.147<sup>0</sup>.057 | 1.80 | 1 |
| AUC | 0.653<sup>0</sup>.162 | 0.846<sup>0</sup>.312 | 0.966<sup>0</sup>.399 | 1.000<sup>0</sup>.393 | 1.000<sup>0</sup>.289 | 1.000<sup>0</sup>.0<sup>70</sup> | 1.000<sup>0</sup>.0<sup>12</sup> | 0.924<sup>0</sup>.234 |  |  |
| κ | 0.043<sup>0</sup>.0<sup>61</sup> | 0.123<sup>0</sup>.055 | 0.293<sup>0</sup>.160 | 0.644<sup>0</sup>.431 | 0.990<sup>0</sup>.567 | 1.000<sup>0</sup>.140 | 1.000<sup>0</sup>.0<sup>26</sup> | 0.585<sup>0</sup>.206 |  |  |

**Correlation on Median RT** $( r _ { \mathrm { R T } } ) :$ This metric assesses whether the model reproduces the monotone decrease in human RT as coherence increases. It is computed on an $N _ { c ^ { - } }$ dimensional vector of per-coherence median RT and is therefore an intrinsically global metric. The per-coherence median RTs for model and human are:

$$
\operatorname { m R T } _ { c } ^ { m } = \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { c } } \left\{ \hat { r } _ { i } ^ { m } \right\} , \qquad \operatorname { m R T } _ { c } ^ { h } = \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { c } } \left\{ r t _ { i } ^ { h } \right\} .\tag{56}
$$

Let $\mathbf { m R T } ^ { m } = [ \operatorname { m R T } _ { c _ { 1 } } ^ { m } , \ldots , \operatorname { m R T } _ { c _ { N _ { c } } } ^ { m } ]$ and m $\mathbf { a R T } ^ { h }$ be the corresponding $N _ { c } .$ -vectors, then:

$$
r _ { \operatorname { R T } } ( m ) = \operatorname { P e a r s o n } \left( \mathbf { m R T } ^ { m } ,   \mathbf { m R T } ^ { h } \right) .\tag{57}
$$

The human-human noise ceiling is estimated by a split-half procedure across trials, repeated B = 100 times. In each iteration $k ,$ the $N ^ { \mathrm { t e s t } }$ test trials are split into two halves $\mathcal { H } _ { 1 } ^ { \bar { ( k ) } }$ and $\mathcal { H } _ { 2 } ^ { ( k ) }$ . The per-coherence median RT is computed in each half and the two $N _ { c }$ -vectors are correlated. The noise ceiling is the arithmetic mean over iterations:

$$
r _ { k } ^ { ( \operatorname { R T } ) } = \operatorname { P e a r s o n } \Bigl ( \bigl [ \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { c } \cap \mathcal { H } _ { 1 } ^ { ( k ) } } r t _ { i } ^ { h } \bigr ] _ { c } , \bigl [ \operatorname { m e d i a n } _ { i \in \mathcal { T } _ { c } \cap \mathcal { H } _ { 2 } ^ { ( k ) } } r t _ { i } ^ { h } \bigr ] _ { c } \Bigr ) ,\tag{58}
$$

$$
r _ { \operatorname { R T } } ( h ) = \frac { 1 } { B } \sum _ { k = 1 } ^ { B } r _ { k } ^ { ( \operatorname { R T } ) } .\tag{59}
$$

**Extended results and discussion.** Tables 2 and $7$ report the global and per-coherence results; psychometric, chronometric, and NLL curves are shown in Figure 2 (top), and per-coherence RT distributions are shown in Figure 5. Across both choice and RT metrics, NRM substantially outperforms all comparison models and closely approaches or surpasses the human noise ceiling (NC).

![](images/page_35_chart_0.jpg)

Figure 5: Per-coherence RT distributions for all compared models on the RDM benchmark. Each column corresponds to one coherence level $c \in \mathcal { C } = \overline { { \{ 0 . 8 , 1 . 6 , 3 . 2 , 6 . 4 , 1 2 . 8 , 2 5 . 6 , 5 1 . 2 \} } } \%$ (left to right). Shaded curves show the kernel density estimate $\hat { P } _ { c } ^ { m } ( \cdot )$ fitted to the pooled model RT samples $( M \times N _ { c } ^ { \mathrm { t e s t } }$ values); leave-one-trial-out human KDE $\hat { P } _ { c , \backslash i } ^ { h } ( \cdot )$ serves as the RT distribution noise ceiling.

**Choice metrics:** Acc, AUC**, and** $\kappa _ { \mathrm { a c c } }$ **(Table 2).** NRM achieves $\mathrm { A c c } ( m ) = 0 . 7 9 4 _ { - . 0 1 2 } ^ { + . 0 1 1 } ,$ , the highest among all models and the closest to the NC (0.689). RTify ranks second $( \mathrm { A c c } ( m ) = 0 . 5 4 8 _ { - . 0 1 2 } ^ { + . 0 1 2 } )$ followed by the classical models, which are all near chance (0.482–0.517). The pattern in $\kappa _ { \mathrm { a c c } }$ is even more pronounced: NRM yields $\kappa _ { \mathrm { a c c } } ( m )   =   0 . 5 8 5 _ { - . 0 1 2 } ^ { + . 0 1 3 }$ , while RTify reaches only $0 . 0 9 5 _ { - . 0 2 6 } ^ { + . 0 2 5 }$ and the classical models cluster near zero $\mathrm { ( L N R = - 0 . 0 \widetilde { 3 6 } , L B A = 0 . 0 1 0 , D D M = 0 . 0 0 3 ) }$ , confirming that they fail to differentiate direction across coherence levels. NRM’s $\mathrm { A U C } ( m )   =   0 . 9 2 4$ is the highest observed, though it exceeds NC (0.690). RTify achieves the best AUC among all other models (0.548), essentially matching LBA (0.505) only marginally above the classical baseline.

**Choice metrics: per-coherence breakdown (Table 7, Figure 2).** The psychometric advantage of NRM accumulates systematically with coherence. At the two lowest levels $( c = 0 . 8 \%$ and $c = 1 . 6 \% )$ NRM accuracy (0.519 and 0.578) is only modestly above chance and trails RTify (0.503 and 0.517, both ranked best at those levels). From $c   =   3 . \dot { 2 } \%$ onward, NRM’s psychometric function rises steeply: accuracy reaches 0.648 at 3.2%, 0.820 at 6.4%, 0.995 at 12.8%, and perfect 1.000 at 25.6% and 51.2%. At these same high-coherence levels, RTify reaches only 0.557 and 0.621 (second best), and the classical models remain flat at $\sim 0 . 5 0 ,$ well below the NC (0.930 and 0.987). NRM $\kappa _ { \mathrm { a c c } }$ at $c \geq 2 5 . 6 \%$ equals 1.000, confirming perfect direction classification with zero false responses; κ of all other models at these levels ranges from 0.006 (DDM) to 0.241 (RTify).

RT alignment: $r _ { \mathrm { R T } } ,   \mathrm { m R T } _ { c } ^ { m } ,$ , and chronometric function (Tables 2 and 7, Figure 2). NRM produces $r _ { \operatorname { R T } } ( m ) = 0 . 9 8 9 _ { - . 0 3 7 } ^ { + . 0 0 7 } ,$ , essentially at the NC level $( r _ { \mathrm { R T } } ( h ) = 0 . 9 7 1 )$ , confirming that the predicted chronometric vector m $\mathbf { R } \mathbf { T } ^ { m }$ reproduces the monotone decrease in human median RT as coherence increases. RTify ranks second $\hat { ( 0 . 8 2 1 _ { - . 1 8 6 } ^ { + . 1 0 7 } ) }$ , capturing a partial but noisier version of the chronometric function. The classical models fail completely: DDM yields $r _ { \mathrm { R T } } = - 0 . 7 2 0$ , LNR = −0.547, and $\mathrm { L B A } = 0 . 4 9 7 ;$ their predicted $\mathrm { m R T } _ { c } ^ { m }$ is flat at ≈ 625 ms regardless of coherence (percoherence RT column in Table 7). NRM’s per-coherence median RTs track the human chronometric function closely: $\mathrm { m R T } _ { c } ^ { m }$ ranges from 672 ms at $c = 0 . 8 \%$ (NC = 714 ms, $\Delta = 4 2   \mathrm { m s } )$ to 532 ms at c = 51.2% $( \mathrm { N C } = 5 \mathring { 0 } 3$ ms, $\Delta = 2 9   \mathrm { m s } )$ , with the smallest gap at $c = 6 . 4 \%$ (662 ms vs. 666 ms, $\Delta = 4   \mathrm { m s } )$ . RTify reproduces the general direction of the chronometric function but with greater deviation: best at $c = 1.6\%   (\Delta = 23    ms )$ but substantially off at $c = 0 . 8 \%$ (−101 ms) and $c = 6 . 4 \%$ (−53 ms).

**RT distribution fit:** $\mathrm { N L L } _ { \mathrm { R T } }$ **(Tables 2 and 7, Figure 5).** NRM achieves the best global $\mathrm { N L L } _ { \mathrm { R T } } ( m ) \: = \: - 0 . 1 4 7 ^ { \pm . 0 0 8 }$ the closest to the LOTO noise ceiling (−0.204); DDM is second $( - 0 . 1 \dot { 2 } 2 ^ { \pm . \dot { 0 } 1 0 } )$ The per-coherence breakdown reveals a structured pattern. At low coherences $( c \; \leq \; 3 . 2 \% )$ , NRM has the lowest NLL of all models: $\mathrm{NLL}_{0.8\%}^{m} \; \stackrel{\sim}{=} \; 0.029 \; (\Delta \; = \; 0.019$ from NC), outperforming LBA and LNR (0.043–0.046) and RTify (0.090). At intermediate coherences $( c = 6 . 4 \%$ and 12.8%), DDM produces NLL closest to the $\mathrm { N C } \; ( - 0 . 0 3 5 \; \mathrm { a n d } \; { - 0 . 1 1 3 }$ , both ranked best), marginally ahead of NRM (−0.023 and −0.095). At high coherence $( c   =   5 1 . 2 \% )$ , NRM recovers with the best NLL $( - 0 . 6 3 3 ; \mathrm { N C } = - 0 . 8 3 5 )$ , significantly lower than RTify $(-0.482)$ and all classical models $( - 0 . 4 5 6 \; \mathrm { t o } \; { - 0 . 4 7 2 } )$ . Figure 5 visualises the full KDE-estimated RT distributions $\hat { P } _ { c } ^ { m } ( \cdot )$ at each coherence level for all models.

**Summary.** NRM is the only model that jointly reproduces (i) the shape of the human psychometric function — near-chance at $c   \leq   1 . 6 \%$ rising to ceiling at $c   \geq   25.6\%    —    (\mathrm{ii})$ the full monotone chronometric function $( r _ { \mathrm { R T } } = 0 . 9 8 9$ , at NC), and (iii) the per-coherence RT distribution shape (best global $\mathrm { N L L } _ { \mathrm { R T } } )$ . RTify, despite being video-computable, matches humans only on the chronometric function at low-to-mid coherences and partially on the chronometric function, while performing worse in fitting the RT distribution $\bar { ( \mathrm { N L L _ { R T } } = - 0 . 0 6 7 ) }$ . The classical sequential-sampling models (LNR, LBA, DDM) produce no coherence-dependent accuracy (remaining near chance throughout) and flat chronometric functions $( r _ { \mathrm { R T } } \leq 0 . 4 9 7 )$ .

## B.3 Speed-Accuracy Trade-off Task

The SATBench protocol [Subramanian et al., 2025] operationalises the speed–accuracy trade-off through a response-signal paradigm, in which decision time is externally controlled via auditory cues. Let $\vec { S } = 1 , \dot { \dots } , N _ { s }$ denote the set of human participants, with cardinality $| S | = N _ { s }$ . On each trial, a subject $s \in S$ is presented with a visual stimulus that is perturbed according to one of $N _ { \sigma }$ levels $\sigma _ { E }$ depending on the experiment $E \in { 1 , 2 , 3 }$ . Specifically, the three experimental conditions are defined as follows: $( E = 1 )$ greyscale conversion with $\dot { \sigma _ { 1 } \in \mathrm { 0 , 1 } } \; ( N _ { \sigma _ { 1 } } \; \dot { = } \; \mathrm { 2 } ) ;   ( E \mathrm { ~ = ~ 2 } )$ additive Gaussian noise with $\sigma _ { 2 } \in { 0 , 0 . 0 4 , 0 . 1 6 } \: ( N _ { \sigma _ { 2 } } = 3 ) ;$ ; and $( E = 3 )$ Gaussian blur with kernel sizes $\sigma _ { 3 } \in { 0 , 3 , 9 }$ $( N _ { \sigma _ { 3 } } = 3 )$

At each trial, the subject reports the perceived object category, selected from a set of $N _ { c }   =   1 6$ alternatives, at a reaction time rt that is temporally aligned to one of $N _ { t } = 5$ auditory beeps, with t ∈ 500, 900, 1100, 1300, 1500 ms. For each subject $s \in S .$ , perturbation level $\sigma _ { E }$ , and cue time t, we record the resulting accuracy $A _ { \sigma _ { E } , t } ^ { s } .$ Varying t induces a speed–accuracy trade-off curve $C _ { \sigma _ { E } } ^ { s }$ for each subject s at perturbation level $\sigma _ { E } ^ { \dot { } }$ within experiment E.

All image stimuli are drawn from the validation split of ImageNet ILSVRC 2012. For each experimental condition, the data are randomly partitioned into training (70%), validation (10%), and test (20%) sets using a fixed random seed (42). Reaction-time outliers, defined as responses falling outside a ±100 ms window around the auditory cue, are discarded. Since the stimuli are visual images, we employ DINOv2 ViT-S/14 as a frozen feature extractor, yielding 384-dimensional covariates that serve as input to the Neural Race Model (NRM).

**Compared models (Training Details).** NRM is compared against four families of dynamic neural networks: Parallel and Serial Cascaded Neural Networks (CNet-P and CNet-S) [Iuzzolino et al., 2021], Convolutional Recurrent Neural Networks (ConvRNN) [Spoerer et al., 2020], Multi-Scale Dense Networks (MSDNet) [Huang et al., 2017], and Scalable Neural Networks (SCAN) [Zhang et al., 2019], all originally evaluated in Subramanian et al. [2025]. Each model is re-trained from scratch on the corresponding data splits for every perturbation condition, adhering as closely as possible to the hyperparameter configurations reported in the original benchmark.

**CNet** [Iuzzolino et al., 2021]: CNet builds upon a ResNet-18 backbone augmented with nine early-exit classifiers, whose predictions are trained jointly via a cascaded temporaldifference (TD) loss. The key hyperparameter λ modulates the contribution of the TD component: earlier exits are supervised by soft targets defined as a weighted combination of the ground-truth one-hot label and the softmax outputs of deeper exits.Two variants are considered. **CNet-P** (parallel, $\lambda   =   1 . 0 )$ reduces the soft target to the prediction of the deepest exit, thereby maximally propagating information from later to earlier timesteps. In contrast, **CNet-S** (serial, $\lambda   =   0 . 0 )$ trains each exit independently using the standard cross-entropy loss with respect to the ground-truth label. In both cases, the backbone is initialised with ImageNet pre-trained weights and subsequently fine-tuned for 120 epochs using stochastic gradient descent (learning rate = 0.01, momentum = 0.9, weight decay $\bar { \phantom { \frac { 1 } { 2 } } } = \bar { \frac { 5 } { 2 } \times 1 0 ^ { - 4 } ) }$ with learning rate decay applied at epochs 30, 60, and 90 using a factor $\gamma = 0 . 2$ . Beep latencies are mapped to exit indices 0, 2, 4, 6, 8 across the nine available exits.

**ConvRNN** [Spoerer et al., 2020]: Also referred to as BL-Net, ConvRNN is a sevenlayer convolutional architecture equipped with lateral recurrent connections, which enable information exchange across processing stages over discrete time-steps. The model is initialised using ImageNet pre-trained weights released by the authors (bl\_imagenet.h5), with all convolutional parameters kept frozen throughout training. Optimisation is restricted to the ReadoutDense layer, which is trained using the Adam optimiser (learning rate $= 5 \times 1 0 ^ { - 3 } , \varepsilon = 0 . 1 )$ under a negative log-likelihood (NLL) objective averaged across all eight recurrent time-steps, for a total of 100 epochs. The architecture unfolds over eight recurrent time-steps, of which a subset 0, 2, 4, 6, 7 is aligned with the five auditory beep latencies.

**MSDNet** [Huang et al., 2017]: MSDNet is a multi-scale DenseNet architecture that maintains feature representations at multiple spatial resolutions throughout its depth, yielding intermediate classifiers at each block. The “small” configuration is adopted, with base channels = 3, 7 blocks, step $\mathrm { s i z e } = 2 .$ , growth rate = 6, 3 scales, and no bottleneck layers. The model is trained from scratch for 300 epochs using stochastic gradient descent (learning $\mathbf { r a t e } = 0 . 1$ 1, momentum = 0.9, weight $\mathrm { \acute { d e c a y } = 1 0 ^ { - \tilde { 4 } } ) }$ , with the learning rate decayed by a factor of 10 at epochs 150 and 225. The training objective aggregates the cross-entropy loss across all seven exits. For evaluation, only the first five exits 0, 1, 2, 3, 4 are retained and mapped one-to-one to the five auditory beep latencies. In contrast to the other models, MSDNet does not employ any ImageNet pre-trained initialisation.

**SCAN** [Zhang et al., 2019]: SCAN augments a ResNet-18 backbone with four intermediate exit classifiers attached after each residual stage, together with a final ensemble output, yielding five exit points that align naturally with the five auditory beep latencies. Training proceeds via knowledge distillation, where the deepest exit acts as a teacher. Each shallower exit is optimised using a weighted combination of (i) a soft cross-entropy loss with respect to the teacher’s predictions (weight $\lambda _ { \mathrm { k d } } = 0 . 5 )$ and (ii) a standard cross-entropy loss against the ground-truth label. In addition, a feature-level alignment loss is incorporated with weight $\bar { 5 \times 1 0 ^ { - 7 } }$ . The model is trained for 50 epochs using stochastic gradient descent (learning $\mathrm { r a t e } = 0 . 1$ , momentum = 0.9, weight decay $= 5 \stackrel { - } { \times } 1 0 ^ { - 4 } )$ , without relying on ImageNet pre-training.

**Evaluation metrics.** The benchmark evaluates model performance using three complementary metrics, divided into two families. The relational metrics are curve-fit error (RMSE), which quantifies deviation between model and average-human accuracy across cue times, and category-wise Spearman correlation (r), which measures agreement in category-level difficulty ordering. For these, the NC is a human-to-human reliability estimate: the mean per-subject RMSE to the population-average SAT curve, or the mean per-subject Spearman correlation with the population-average vector, respectively. The point metric is SAT-curve steepness (K), a standalone measure of how abruptly accuracy rises with available time. The NC is the steepness of the average human SAT curve, and alignment is measured as $| \Delta |$ from it. The overall results are reported in Table 3 (global comparison) and Table 9 (per-perturbation levels breakdown); SAT curves are shown in Figure 3. The notation required to formally define these quantities is summarised in Table 8:

**Curve-fit Error (RMSE)**: The curve-fit error quantifies the discrepancy between the model SAT curve and the Average Human reference. For a given perturbation level $\sigma _ { E }$ , it is defined as:

$$
R M S E _ { \sigma _ { E } } ( m , \bar { h } ) = \sqrt { \frac { 1 } { N _ { t } } \sum _ { t = 1 } ^ { N _ { t } } \left( A _ { \sigma _ { E } , t } ^ { m } - A _ { \sigma _ { E } , t } ^ { \bar { h } } \right) ^ { 2 } } .\tag{60}
$$

Table 9 displays the curve-fit error as stated in Equation 60, while figures display the average across perturbation levels:

$$
R M S E ^ { ( E ) } ( m , \bar { h } ) = \frac { 1 } { N _ { \sigma _ { E } } } \sum _ { \sigma _ { E } = 1 } ^ { N _ { \sigma _ { E } } } R M S E _ { \sigma _ { E } } ( m , \bar { h } ) .\tag{61}
$$

For the human-within baseline, RMSE captures the intrinsic variability of individual subjects relative to the population mean. This is obtained by replacing model accuracy with subjectlevel accuracy $\bar { A _ { \sigma _ { E } , t } ^ { s } }$ in Equation 60. In Table 9, the mean deviation $R M S \acute { E } _ { \sigma _ { E } } ( \bar { h } )$ across subjects is reported. Table 3 and Figure 3 reports the average across perturbation levels $\tilde { R M S E ^ { ( E ) } } ( \bar { \bar { h } } )$ .

Table 8: Notation and nomenclature for the SATBench evaluation protocol. The table defines the entities used to compute performance metrics, including accuracy measures and SAT curves at both individual and population levels.

<table><tr><td>Category</td><td>Symbol</td><td>Definition</td></tr><tr><td rowspan="4">Subjects</td><td> $S$ </td><td> $( | S | = N _ { s } )$  Set of human participants in the experiment</td></tr><tr><td> $s \in S$ </td><td>Individual human subject (observer).</td></tr><tr><td> $m$ </td><td>Computational model under evaluation.</td></tr><tr><td> $\bar { h }$ </td><td>Construct representing the average human population (Average Hu- man).</td></tr><tr><td rowspan="3">Conditions</td><td> $E$ </td><td>Index of the visual perturbation experiment: 1 (greyscale), 2 (noise), 3 (blur).</td></tr><tr><td> $\sigma _ { E }$   $N _ { \sigma _ { E } } , N _ { c } , N _ { t }$ </td><td>Specific perturbation level associated with experiment  $E .$   $E ,$  Respectively: number of perturbation levels for, number of cate-</td></tr><tr><td>t</td><td>gories (16), number of discrete time points (5). Response cue time induced by the auditory signal (beep),  $t \in$  {500, 900, 1100, 1300, 1500} ms.</td></tr><tr><td rowspan="3">Accuracy</td><td> $A _ { \sigma _ { E } , t } ^ { s }$ </td><td>Accuracy achieved by subject s at perturbation level and time t.  $\sigma _ { E }$ </td></tr><tr><td> $A _ { \sigma _ { E } , t } ^ { h }$ </td><td> $\begin{array} { r } { A _ { \sigma _ { E } , t } ^ { \bar { h } } = \frac { 1 } { N _ { s } } \sum _ { s \in S } A _ { \sigma _ { E } , t } ^ { s } . } \end{array}$  Mean human accuracy,</td></tr><tr><td> $A _ { \sigma _ { E } , t } ^ { m }$ </td><td>Accuracy of model m at perturbation level  $t .$  and time  $\sigma _ { E }$ </td></tr><tr><td rowspan="2">Curves</td><td> $C _ { \sigma _ { E } }$ </td><td>Speed-accuracy trade-off (SAT) curve at perturbation level, de-  $\sigma _ { E }$   $( C _ { \sigma _ { E } } ^ { m } )$   $( C _ { \sigma _ { E } } ^ { s } )$  fined for models , individual subjects , or the average  $( C _ { \sigma _ { E } } ^ { \bar { h } } ) .$  human</td></tr><tr><td> $C ^ { ( E ) }$ </td><td>SAT curve averaged across all perturbation levels within experiment  $E .$ </td></tr><tr><td>Vectors</td><td> $\mathbf { V } _ { \sigma _ { E } }$ </td><td>Flattened one-dimensional vector of length  $K   =   8 0$  containing  $\bar { \mathbf { v } } _ { \sigma _ { E } } ^ { m }$   $\mathbf { v } _ { \sigma _ { E } } ^ { s }$  for category-wise accuracies. Denoted as for models,  $\mathbf { v } _ { \sigma _ { E } } ^ { \bar { h } }$ </td></tr></table>

**Category-wise Correlation (**r): To assess consistency in category-wise difficulty, SAT curves are constructed independently for each of the $N _ { c }   =   1 6$ categories and flattened into one-dimensional vectors of length $K = N _ { c } \times N _ { t } = 8 0$ . Category-wise agreement is quantified via the Spearman rank correlation between two vectors x and y:

$$
r _ { s } ( \mathbf { x } , \mathbf { y } ) = \frac { \mathrm { c o v } ( R ( \mathbf { x } ) , R ( \mathbf { y } ) ) } { \sigma _ { R ( \mathbf { x } ) } \sigma _ { R ( \mathbf { y } ) } } .\tag{62}
$$

Model performance is evaluated against the average human:

$$
r _ { \sigma _ { E } } ( m , \bar { h } ) = r _ { s } ( \mathbf { v } _ { \sigma _ { E } } ^ { m } , \mathbf { v } _ { \sigma _ { E } } ^ { \bar { h } } ) ,\tag{63}
$$

and reported as the mean across perturbation levels, $r ^ { ( E ) } ( m , \bar { h } )$

For the human-within baseline, the same metric captures the alignment between an individual subject and the population:

$$
r _ { \sigma _ { E } } ( \bar { h } , s ) = r _ { s } ( \mathbf { v } _ { \sigma _ { E } } ^ { \bar { h } } , \mathbf { v } _ { \sigma _ { E } } ^ { s } ) .\tag{64}
$$

The corresponding human-within is obtained by averaging across subjects, $r _ { \sigma _ { E } } ( \bar { h } )$ , and further averaged over perturbation levels, $r ^ { ( E ) } ( \bar { h } )$

**SAT-curve steepness** $( \mathcal { K } \; \mathbf { e } \; | \Delta \mathcal { K } | )$ **.** The steepness metric quantifies how abruptly accuracy improves with increasing decision time. For a given perturbation level $\sigma _ { E }$ , let $C _ { \sigma _ { E } }$ denote a discrete SAT curve. Its steepness $\mathcal { K } ( C _ { \sigma _ { E } } )$ is computed as follows: (i) fit a cumulative Weibull function

$$
w ( t ) = 1 - \operatorname { e x p } \bigl ( - ( t / \lambda ) ^ { k } \bigr ) ,\tag{65}
$$

(ii) reparameterise the resulting curve by arc length and sample $N _ { \mathrm { p t s } } = 2 0$ uniformly spaced points $( x _ { i } , y _ { i } )$ , and (iii) compute the mean absolute curvature:

$$
\mathcal { K } ( C _ { \sigma _ { E } } ) = \frac { 1 } { N _ { \operatorname { p t s } } } \sum _ { i = 1 } ^ { N _ { \operatorname { p t s } } } \frac { | \dot { x } _ { i } \ddot { y } _ { i } - \ddot { x } _ { i } \dot { y } _ { i } | } { \left( \dot { x } _ { i } ^ { 2 } + \dot { y } _ { i } ^ { 2 } \right) ^ { 3 / 2 } } .\tag{66}
$$

Model–human discrepancy at level $\sigma _ { E }$ is measured as

$$
| \Delta \mathcal { K } _ { \sigma _ { E } } | ( m ) = \big | \mathcal { K } ( C _ { \sigma _ { E } } ^ { m } ) - \mathcal { K } ( C _ { \sigma _ { E } } ^ { \bar { h } } ) \big | ,\tag{67}
$$

with $| \Delta \mathcal { K } \sigma _ { E } | ( m ) = 0$ indicating identical graceful degradation. A global score is obtained by averaging across perturbation levels:

$$
| \Delta \mathcal { K } ^ { ( E ) } | ( m ) = \frac { 1 } { N _ { \sigma _ { E } } } \sum _ { \sigma _ { E } \in E } | \Delta \mathcal { K } _ { \sigma _ { E } } | ( m ) .\tag{68}
$$

Unlike other metrics, the human reference is defined directly via the curvature of the average SAT curve:

$$
\mathcal { K } _ { \sigma _ { E } } ^ { \bar { h } } = \mathcal { K } ( C _ { \sigma _ { E } } ^ { \bar { h } } ) , \qquad \mathcal { K } ^ { ( E ) } ( \bar { h } ) = \frac { 1 } { N \sigma _ { E } } \sum _ { \sigma _ { E } \in E } \mathcal { K } _ { \sigma _ { E } } ^ { \bar { h } } .\tag{69}
$$

Table 9: Speed–accuracy tradeoff (SAT) on the SATBench benchmark [Subramanian et al., 2025], evaluated across input types and perturbation levels. Human (NC): median metric per-observer per-level (noise ceiling). Model rows report the raw metric value; superscript grey values show $| \Delta |$ from Human (NC) for K. Column r is intrinsically human-relative and carries no superscript delta. Avg = mean over perturbation levels. Bold = best, underline = second best per column (ranked by smallest $| \Delta |$ for ${ \dot { \mathcal { K } } } ,$ smallest value for RMSE, largest value for r). Average rank R¯ and Place repeat the global aggregation defined in Table 3.

<table><tr><td></td><td></td><td colspan="3">Colour &amp; Grey</td><td colspan="4">Grey &amp; Noise (σ)</td><td colspan="4">Colour &amp; Blur (σ)</td><td></td></tr><tr><td>Model</td><td>Metric</td><td>Colour</td><td>Grey</td><td>Avg</td><td>0</td><td>0.04</td><td>0.16</td><td>Avg</td><td>0</td><td>3.0</td><td>9.0</td><td>Avg</td><td>R (↓) Place</td></tr><tr><td rowspan="3">Human (NC)</td><td>RMSE↓</td><td>21.86</td><td>21.39</td><td>21.62</td><td>26.02</td><td>24.11</td><td>19.09</td><td>23.08</td><td>23.46</td><td>24.84</td><td>24.70</td><td>24.34</td><td rowspan="3"></td></tr><tr><td>r ↑</td><td>0.575</td><td>0.623</td><td>0.599</td><td>0.597</td><td>0.569</td><td>0.487</td><td>0.551</td><td>0.669</td><td>0.577 0.559</td><td>0.601</td><td></td></tr><tr><td></td><td>0.777</td><td>0.674</td><td>0.726</td><td>0.583</td><td>0.519</td><td>0.170</td><td>0.424</td><td>0.826</td><td>0.611 0.284</td><td>0.574</td><td></td></tr><tr><td rowspan="4">CNet (par.) [Iuzzolino et al., 2021]</td><td>RMSE↓</td><td>25.373.51</td><td>29.007.61</td><td>27.185.56</td><td>38.9712.95</td><td>44.1920.08</td><td>23.274.18</td><td>35.4812.40</td><td>24.180.72</td><td>30.715.87</td><td>40.2815.58</td><td>31.727.38</td><td rowspan="4">3.44 3</td></tr><tr><td></td><td>0.457</td><td>0.411</td><td>0.434</td><td>0.362</td><td>0.220</td><td>0.015</td><td>0.199</td><td>0.546</td><td>0.389 0.312</td><td>0.415</td><td></td></tr><tr><td>r↑ K</td><td>1.5760.799</td><td>1.8161.142</td><td>1.6960.970</td><td>1.3930.810</td><td>1.5961.077</td><td>0.3570.187</td><td>1.1150.691</td><td>1.3050.479</td><td>2.5601.949</td><td>1.3911.107</td><td>1.7521.178</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="3">CNet (ser.) [Iuzzolino et al., 2021]</td><td>RMSE↓ r↑</td><td>25.113.25 0.486</td><td>28.036.64 0.454</td><td>26.574.95 0.470</td><td>34.858.83</td><td>37.8713.76</td><td>19.800.71</td><td>30.847.76</td><td>27.443.98 0.475</td><td>29.194.35 0.326</td><td>44.1219.42</td><td>33.589.24</td><td rowspan="3">2.78 2</td></tr><tr><td></td><td>1.4490.672</td><td>1.6060.932</td><td>1.5270.801</td><td>0.360 1.2990.716</td><td>0.243 1.2940.775</td><td>0.150 0.0970.073</td><td>0.251 0.8970.473</td><td>1.4680.642</td><td>0.211</td><td>0.337</td><td>1.4940.920</td></tr><tr><td>K</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>1.4080.797</td><td>1.6061.322</td><td></td></tr><tr><td rowspan="3">ConvRNN [Spoerer et al., 2020]</td><td>RMSE↓ r↑</td><td>50.7728.91</td><td>50.6829.29</td><td>50.7229.10</td><td>45.7319.71</td><td>32.878.76</td><td>20.091.00</td><td>32.909.82</td><td>43.9920.53</td><td>41.4316.59 0.162</td><td>65.7241.02</td><td>50.3826.04</td><td rowspan="3">5 4.00</td></tr><tr><td></td><td>0.001 1.6420.865</td><td>0.166 0.8660.192</td><td>0.084 1.2540.528</td><td>0.353 0.5620.021</td><td>0.110 0.5310.012</td><td>0.038</td><td>0.167</td><td>0.263</td><td>0.189</td><td>0.205</td><td>0.6980.124</td></tr><tr><td>K</td><td></td><td></td><td></td><td></td><td></td><td>0.0260.144</td><td>0.3730.051</td><td>0.9420.116</td><td>0.5860.025</td><td>0.5640.280</td><td></td></tr><tr><td rowspan="3">MSDNet [Huang et al., 2017]</td><td>RMSE↓</td><td>31.269.40</td><td>32.2010.81</td><td>31.7310.11</td><td>57.4831.46</td><td>59.1235.01</td><td>81.2862.19</td><td>65.9642.88</td><td>45.7922.33</td><td>52.9428.10</td><td>74.5149.81</td><td>57.7433.40</td><td rowspan="3">5.00 6</td></tr><tr><td>r↑</td><td>0.254 0.5390.238</td><td>0.298 0.5860.088</td><td>0.276 0.5630.163</td><td>0.001 1.6421.059</td><td>0.001 1.6421.123</td><td>0.001</td><td>0.001</td><td>0.001 0.001</td><td>0.001</td><td>0.001</td><td>1.6421.068</td></tr><tr><td>K</td><td></td><td></td><td></td><td></td><td></td><td>1.6421.472</td><td>1.6421.218</td><td>1.6420.816</td><td>1.6421.031</td><td>1.6421.358</td><td></td></tr><tr><td rowspan="3">SCAN [Zhang et al., 2019]</td><td>RMSE↓</td><td>39.9718.11</td><td>39.0317.64</td><td>39.5017.88</td><td>62.5436.52</td><td>56.3032.19</td><td>23.704.61</td><td>47.5124.43</td><td>27.393.93</td><td>30.675.83</td><td>50.2025.50</td><td>36.0911.75</td><td rowspan="3">4</td></tr><tr><td>r↑ K</td><td>0.098 0.9420.165</td><td>0.157 0.7880.114</td><td>0.128 0.8650.139</td><td>0.004 0.3890.194</td><td>-0.055 0.4500.069</td><td>-0.145 0.1660.004</td><td>-0.065</td><td>0.488 0.321 0.4670.359</td><td>0.304 0.5040.220</td><td>0.371 0.5140.060</td><td>3.67</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.3350.089</td><td></td><td>0.5710.040</td><td></td><td></td></tr><tr><td rowspan="3">NRM (ours)</td><td>RMSE↓</td><td>23.862.00</td><td>24.783.39</td><td>24.322.70</td><td>30.984.96</td><td>35.6811.57</td><td>22.543.45</td><td>29.746.66</td><td>25.261.80</td><td>25.931.09</td><td>40.8216.12</td><td>30.676.33</td><td rowspan="3">1</td></tr><tr><td>r↑</td><td>0.443</td><td>0.387 0.8600.186</td><td>0.415</td><td>0.184 0.4720.111</td><td>0.279</td><td>-0.094 0.4520.282</td><td>0.123 0.4340.010</td><td>0.397 0.6420.184</td><td>0.216 0.233 0.6510.040</td><td>0.282 0.8740.590</td><td>2.11</td></tr><tr><td>K</td><td>0.7980.021</td><td></td><td>0.8290.103</td><td></td><td>0.3770.142</td><td></td><td></td><td></td><td></td><td></td><td>0.7220.148</td></tr></table>

Extended results and discussion. Tables 3 and 9 report the global and per-perturbation-level SATBench results; Figure 6 shows the RMSE(<sup>E</sup>)distributions across observers and Figure 7 the log-scale steepness profiles. NRM is the only model that achieves the lowest $\operatorname { R M S E } ^ { ( E ) } ( \tilde { m } , \bar { h } )$ in all three experimental conditions simultaneously: $3 0 . 6 7 _ { - 0 . 9 3 } ^ { + 3 . 8 0 }$ (Colour & Blur), $2 4 . 3 2 _ { - 6 . 1 8 } ^ { + 3 . 2 \dot { 6 } }$ (Colour & Grey), and $2 9 . 7 4 _ { - 0 . 9 8 } ^ { + 4 . 8 2 }$ (Grey & Noise) (Table 3, Figure 6). On steepness discrepancy $| \Delta \mathcal { K } ^ { ( E ) } | ( m )$

![](images/page_40_chart_0.jpg)

Figure 6: Curve-fit error $\operatorname { R M S E } ^ { ( E ) } ( m , \bar { h } )$ on the SATBench benchmark, averaged across perturbation levels within each experiment (Colour & Blur, Colour & Grey, Grey & Noise, left to right). Each bar reports the median over observers; error bars show the inter-quartile range. The grey horizontal band marks the human noise ceiling $\operatorname { R M S E } ^ { ( E ) } ( \bar { h } )$ . Lower is better. NRM achieves the lowest $\mathrm { R M S E } ^ { ( E ) }$ in all three conditions (see Table 3).

Figure 7: SAT-curve steepness $\mathcal { K } ( C _ { \sigma _ { E } } ^ { m } )$ per model and perturbation level, shown on a log scale for Colour & Blur, Colour & Grey, and Grey & Noise (left to right). Each point is the mean absolute curvature of the Weibull-fitted, arc-length-reparametrised SAT curve at level $\sigma _ { E }$ . The grey dashed line marks the human reference $\mathcal { K } _ { \sigma _ { E } } ^ { \bar { h } }$ ; the model closest to this reference minimises $| \Delta \mathcal { K } _ { \sigma _ { E } } | ( m )$

NRM is best in Colour & Grey $( | \Delta \mathcal { K } ^ { ( E ) } | = 0 . 1 0 3 \; \mathrm { v s }$ . noise ceiling $\mathcal { K } ^ { ( E ) } ( \bar { h } ) = 0 . 7 2 6 )$ and in Grey & Noise $( | \Delta \mathcal { K } ^ { ( E ) } | = 0 . 0 1 0$ , essentially matching $\mathcal { K } ^ { ( E ) } ( \bar { h } ) = 0 . 4 2 4 )$ , and ranks third in Colour & Blur $( | \Delta \mathcal { K } ^ { ( E ) } | = 0 . 1 4 8 )$ behind SCAN (0.060) and ConvRNN (0.124). Category-wise Spearman correlation $r ^ { ( E ) } ( m , \bar { h } )$ is the metric on which NRM is not leading: CNet-S achieves the highest r in Colour & Grey (0.470) and Grey & Noise (0.251), and CNet-P in Colour & Blur (0.415), while NRM ranks second in Colour & Grey $( r ^ { ( E ) } = 0 . 4 1 5 )$

**Colour & Blur** $( E = 3 , \sigma _ { 3 } \in \{ 0 , 3 , 9 \} )$ **.** At mild and moderate blur, NRM closely tracks the noise ceiling: at $\sigma _ { 3 } = 3$ , NRM achieves $\widetilde { \mathrm { R M S E } } _ { \sigma _ { 3 } } ( m , \bar { h } ) = 2 5 . 9 3$ (best among all models; $\mathrm { N C } = 2 4 . 8 4 )$ and at the unperturbed level $\sigma _ { 3 } = 0$ it places second (25.26; best: CNet-P 24.18, NC = 23.46). At heavy blur $( \sigma _ { 3 } = 9 )$ , all models deteriorate markedly: NRM yields $\mathrm { R M S E } _ { \sigma _ { 3 } } = 4 0 . 8 2$ (second; CNet-P 40.28, NC = 24.70). Steepness at this condition is best captured by SCAN globally $( \mathcal { K } ^ { ( E ) } = 0 . 5 1 4$ $| \Delta \mathcal { K } ^ { ( E ) } |   =   0 . 0 6 0 )$ ; ConvRNN ranks second (0.698, $| \Delta |   =   0 . 1 2 4 )$ . NRM’s $\overrightarrow { r ^ { ( E ) } } ( m , \bar { h } )   =   0 . 2 8 2$ (Figure 8) indicates moderate category-level alignment, weaker than CNet-P (0.415) and SCAN (0.371) for this condition.

**Colour & Grey** $( E = 1 , \sigma _ { 1 } \in \{ \mathrm { C o l o u r } , \mathrm { G r e y } \} )$ **.** This is the condition in which NRM most closely approaches human behaviour across all three metrics. $\mathrm { R M S E } ^ { ( E ) } ( m , \bar { h } ) = 2 4 . 3 2$ is best and lies only 2.70 points above the NC (21.62); both individual levels contribute comparably $\mathrm { ( R M S E _ { C o l o u r } } \stackrel { \cdot } { = }$ 23.86, $\mathrm { R M S E } _ { \mathrm { G r e y } } = 2 4 . 7 8$ , both ranked first). Steepness is also best $( \mathcal { K } ^ { ( E ) } = \dot { 0 } . 8 2 9 , | \Delta \mathcal { K } ^ { ( E ) } | =$ 0.103; at the colour level specifically, $\mathcal { K } _ { \sigma _ { 1 } } = 0 . 7 9 8$ with $| \Delta | = 0 . 0 2 1$ , essentially at the noise ceiling 0.777). CNet-S achieves the best $r ^ { ( E ) } ( m , \bar { h } ) = 0 . 4 7 0$ for this condition, with NRM third at 0.415;

![](images/page_41_chart_0.jpg)

Figure 8: Category-wise Spearman correlation $r _ { \sigma _ { E } } ( m , \bar { h } )$ per model, computed as the median across observers and perturbation levels within each experiment. Each bar corresponds to one of the $N _ { c } = 1 6$ ImageNet categories; height reflects the median Spearman rank correlation between the model’s category-accuracy vector $\mathbf { v } _ { \sigma _ { E } } ^ { m }$ and the average-human vector $\mathbf { v } _ { \sigma _ { E } } ^ { \bar { h } }$ (see Equation 60 and surrounding text). Higher is better.

both are markedly above ConvRNN (0.084) and SCAN (0.128), which fail to capture human categorydifficulty rankings under colour/greyscale perturbation. MSDNet produces $\mathrm { R M S E } ^ { ( E ) }   =   3 1 . 7 3$ despite a plausible steepness $( \mathcal { K } ^ { ( E ) } = 0 . 5 6 3 )$ , and achieves only moderate $r ^ { ( E ) } = 0 . 2 7 6$

Grey & Noise $( E = 2 , \sigma _ { 2 } \in \{ 0 , 0 . 0 4 , 0 . 1 6 \} )$ . NRM achieves the best global $\mathrm { R M S E } ^ { ( E ) } = 2 9 . 7 4$ and nearly perfect steepness alignment $( | \Delta \mathcal { K } ^ { ( E ) } | = 0 . 0 1 0 )$ , but its $r ^ { ( E ) } ( m , \bar { h } ) = 0 . 1 2 3$ is the lowest among conditions in which NRM performs well, reflecting a partial breakdown of category-level ordering under additive noise. At the noise-free level $( \sigma _ { 2 } = 0 )$ , NRM leads on RMSE (30.98; next best: CNet-S 34.85) and ranks second on steepness $( | \Delta \mathcal { K } |   =   0 . 1 1 1$ ; best: ConvRNN 0.021). At moderate noise $( \sigma _ { 2 } = 0 . 0 4 )$ , NRM achieves the highest $r _ { \sigma _ { 2 } } = 0 . 2 7 9$ (all other models $\leq 0 . 2 4 3 )$ and ranks second on RMSE (35.68; best: ConvRNN 32.87). At high noise $( \sigma _ { 2 } = 0 . 1 6 )$ , category ranking inverts for NRM: $r _ { \sigma _ { 2 } } ( m , \bar { h } ) = - 0 . 0 9 4 ;$ CNet-S achieves the highest $r _ { \sigma _ { 2 } } = 0 . 1 5 0$ and best RMSE (19.80) at this level. SCAN exhibits near-zero or negative r across this entire condition (−0.065 globally).

**Per-level summary (Table 9, Figure 7).** Pooling across all perturbation levels and conditions, NRM holds the best $\operatorname { R M S E } _ { \sigma _ { E } } ( \bar { m , h } )$ rank in 4 out of 8 individual levels, places second in 3 out of 8 and third in the remaining ones. Steepness $| \Delta \mathcal { K } _ { \sigma _ { E } }$ is more variable: NRM is best or second at 4 of 8 levels, with the largest deviation occurring at heavy blur $\sigma _ { 3 }   =   9 ,   \mathcal { K } _ { \sigma _ { 3 } } ( m )   =   0 . 8 7 4$ vs. $\mathcal { K } _ { \sigma _ { 3 } } ( \bar { h } ) = 0 . 2 8 4 )$ , where all models except SCAN (0.504) and ConvRNN (0.564) produce curves that are too steep relative to humans. MSDNet exhibits a pathological steepness of 1.642 identically at all levels for Colour & Blur and Grey & Noise.

**NRM’s unique reaction-time prediction (Figure 9).** Beyond curve-fit accuracy, NRM has a capability that none of the five comparison models (CNet-P, CNet-S, ConvRNN, MSDNet, SCAN) possesses: on every trial, it produces a continuous predicted reaction time $\hat { r } ^ { m }$ together with the predicted category $\hat { y } ^ { m }$ . Every other model in the benchmark reports a predicted accuracy at a given beep time t (their decision time is therefore the beep itself). NRM instead races $N _ { c }$ accumulators, one per category, conditioned on the stimulus embedding and on the beep time t, and records the first-passage time at which an accumulator crosses the learned threshold as a genuine prediction of when the response occurs. NRM is the only model in the benchmark that predicts the joint pair $( A _ { \sigma _ { E } , t } ^ { m } ,   \hat { r } ^ { m } )$ and can be compared with humans on both dimensions. Figure 9 shows that NRM’s rˆ<sup>m</sup> clusters near the response deadline on each trial, rising monotonically with t in every condition. Reaction times are closest to the deadline in the Colour & Blur and Colour & Grey conditions (mean absolute offset from t of 69 and 95 ms). In Colour & Grey the accuracy curve has the same shape as the human one, shifted upwards by about 10 percentage points. The largest deviations occur at the extremes of the deadline range: at $t = 0 . 5   \mathrm { s }$ NRM responds later and more accurately than humans under blur and noise. Under noise, its reaction times run 130–190 ms past every deadline. At the latest deadlines, NRM is notably more accurate than humans under blur. No comparison model can be evaluated on this axis. NRM therefore gives a strictly richer account of human SAT behaviour: it predicts both what observers report and when they respond.

![](images/page_42_chart_0.jpg)

![](images/page_42_chart_1.jpg)

![](images/page_42_chart_2.jpg)

Figure 9: Joint prediction of accuracy and reaction time on SATBench. Each panel shows one condition (left to right: Colour & Blur, Colour & Grey, Grey & Noise). Human (blue): mean response time rt against mean accuracy $A _ { \sigma _ { E } , t } ^ { \bar { h } }$ . NRM (orange): mean predicted reaction time $\hat { r } ^ { m }$ the first-passage time of the SDE race, against predicted accuracy $A _ { \sigma _ { E } , t ^ { \ast } } ^ { m }$ NRM’s $\hat { r } ^ { m }$ falls close to the response deadline, within 200 ms of t in 14 of the 15 condition-beep cells, matching the pattern observed in human responses. Its accuracy also closely tracks the human curve. CNet-P, CNet-S, ConvRNN, MSDNet and SCAN cannot be shown on these axes: they make decisions only at beep time, with no separate reaction-time output.

**NRM: implementation and training details.** Stimulus encoding, model architecture, and SDE parameters differ across tasks and are summarised in Table 10; all other training settings are shared. For **SC** and **SAT**, each stimulus image is encoded with a frozen DINOv2-small model [Oquab et al., 2023] (no fine-tuning), yielding a 384-dimensional embedding. For SC, this embedding is projected to 18-d and then to a 32-d conditioning vector via a linear projection $( d _ { \mathrm { c o n d } } = 3 2 )$ . For SAT, the 384-d image embedding is projected to 64-d; additionally, the scalar time limit (beep deadline in seconds) is projected separately to 64-d; the two vectors are concatenated to yield a 128-d conditioning vector $( d _ { \mathrm { c o n d } } = 1 2 8 )$ . For **RDM**, the stimulus is represented as a motion-energy sequence of 150 frames × 24 filter responses (8 directions × 3 speeds) at $f _ { s } = 7 5   \mathrm { H z } ;$ each frame (24-d) is projected frame-wise to 32-d via a TimeEmbeddedEncoder, yielding a time-varying conditioning signal $( d _ { \mathrm { c o n d } }   =   3 2 )$ SC and SAT use the static-conditioning NRM variant (ConditionedConstantDriftNet, ConditionedConstantDiffusion, ConditionedConstantThreshold); RDM uses the time-explicit variant $\mathbf { N R M } _ { \mathrm { t e } }$ (TimeEmbeddedDriftNet, TimeEmbeddedDiffusion, TimeEmbeddedThreshold), in which the drift, diffusion, and threshold networks receive the per-frame embedding $z _ { t }$ at each SDE integration step, with the motion-energy sequence interpolated (nearest-neighbour zero-order hold) to the SDE time grid and the last frame held constant after stimulus offset. All models are trained for a maximum of 100 epochs with early stopping (patience $= 1 0$ epochs without validation loss improvement). The optimiser is AdamW with learning rate $\eta = 1 0 ^ { - \tilde { 3 } }$ Batch size is 256 trials; data loading uses 2 worker processes. At each training step, $n _ { \mathrm { r e p s } } = 6 4$ stochastic Euler forward passes per batch are performed (independent noise realisations of the SDE) to obtain stable gradient estimates of the log-likelihood with respect to the stochastic trajectory. Periodic checkpoints are saved every 2 epochs; the best-validation-loss checkpoint is retained as the final model. **Data splits.** A fixed seed (42) is used throughout. For SC, after bad\_trial removal, unique image filenames are randomly shuffled and partitioned at the image level into test (20%), validation (10%), and training (70%) sets, so that all trials of a given image always land in the same split. For RDM, trials are partitioned at the video level using test $( 1 0 \widetilde { \% } )$ , validation (10%), and training (80%) proportions, ensuring no video index appears in more than one split. For SAT, tutorial (cattut) trials are first excluded; the remaining trials are partitioned at the subject level with test (20%), validation (10%), and training (70%) proportions. **SDE solver.** All tasks use an Euler solver over $[ 0 , t _ { \mathrm { m a x } } ]$ with step size $\Delta t = 0 . 0 1$ s and soft threshold-crossing sharpness $k = 1 0 0$ (Table 10). Training is performed on a single NVIDIA H100 NVL GPU with 95 GB of memory. Estimated wall-clock training times are ≈6 h (SC), ≈8 h (RDM, overhead from per-frame time-explicit conditioning), and ≈12 h (SAT, 8× more accumulators and 1.67× longer integration horizon).

Table 10: NRM task-specific configuration. All tasks share an Euler SDE solver, $\kappa = 1 0 0 , n _ { \mathrm { r e p s } } = 6 4 ,$ and AdamW $( \eta = 1 0 ^ { - 3 } )$

| Parameter | SC | RDM | SAT |
| --- | --- | --- | --- |
| Model variant | NRM (static) | NRM<sub>te</sub> (time-explicit) | NRM (static) |
| nchoices | 2 | 2 | 16 |
| t<sub>max</sub> (s) | 3.0 | 3.0 | 5.0 |
| ∆t (s) | 0.01 | 0.01 | 0.01 |
| k | 100 | 100 | 100 |
| d<sub>cond</sub> | 32 | 32 | 128 |
| Input encoding | DINOv2 384→18→32-d | ME 150×24→32-d (per frame) | DINOv2 384→64-d ⊕ t<sub>lim</sub> 1→64-d |
| Split level | image | video | subject |
| Est. training time | ≈6h | ≈8h | ≈12h |

## C Statistical Analysis.

All reported confidence intervals (CIs) are non-parametric 95% bootstrap percentile CIs [Efron and Tibshirani, 1994] computed with $B = 1 0 0 0$ resampling iterations and a fixed random seed (42) for reproducibility. Asymmetric deviations from the point estimate $\hat { \theta }$ are reported as $\hat { \theta } _ { + \Delta ^ { + } - \Delta ^ { - } }$ , where $\Delta ^ { + } = \mathrm { C I } _ { 9 7 . 5 } - \hat { \theta } \; \mathrm { a n d } \; \Delta ^ { - } = \hat { \theta } - \mathrm { C I } _ { 2 . 5 }$

**SC and RDM.** For the SC and RDM benchmarks, bootstrap resampling is performed at the trial level. At each iteration $b \in \{ 1 , \ldots , B \}$ , a resample of size $N ^ { \mathrm { { \bar { t e s t } } } }$ is drawn with replacement from the test-trial indices using a single shared bootstrap loop; all metrics are evaluated on the same resample in a single pass. Classification metrics $( \mathrm { A c c } , \mathrm { \bar { A U C } } , \mathrm { \bar { \kappa } _ { a c c } } )$ are computed within each bootstrap sample and then macro-averaged across condition levels: across the $N _ { D } = 5$ discriminability levels $d \in D$ for SC, and across the $N _ { c }   =   7$ coherence levels $c \in \mathcal { C }$ for RDM. Correlation metrics $( r _ { \mathrm { R T } } )$ are computed from the N-dimensional per-level summary vectors $( \mathbf { A } ^ { m } , \mathbf { A } ^ { h }$ for psychometric alignment; $\mathbf { m R T } ^ { m }$ , m $\mathbf { R } \mathbf { T } ^ { h }$ for chronometric alignment) re-aggregated from each bootstrap resample, so that trial-level variability propagates through the full aggregation pipeline. For NLL<sub>RT</sub>, uncertainty is quantified as the standard error of the mean (SEM) across <u>per-tri</u>al negative log-density values $\{ \mathrm { N L L } _ { i } \}$ , computed as $\mathrm { S E M _ { N L L } = s t d ( \{ N L L _ { i } \} , d d o f { = } 1 ) \: / \: \sqrt { N ^ { \mathrm { t e s t } } } }$ ; the KDE (Scott’s bandwidth, $\dot { \varepsilon } = 1 0 ^ {  { - 1 0 } } )$ is fitted to pooled model RT samples clipped to [0.001, 2.0] s for SC and [0.01, 5.0] s for RDM.

**SAT.** The SAT benchmark differs fundamentally from SC and RDM in its unit of statistical variability. A SAT curve $C _ { \sigma _ { E } } ^ { m }$ is defined over $N _ { t } = 5$ discrete beep times $t \in \{ 5 0 0 ,   9 0 0 ,   1 1 0 0 ,   1 3 0 0 ,   1 5 0 0 \}$ ms, aggregated across $N _ { c } = 1 6$ categories; a single trial yields one time point and one category response and cannot define a complete curve. Accordingly, bootstrap resampling is performed at the observer level: each human participant $s \in S$ provides a complete per-observer metric value (one RMSE or Spearman r per observer–level pair), and the $N = N _ { s } \times N _ { \sigma _ { E } }$ per-observer array is resampled with replacement. The bootstrap statistic is the sample median (rather than the mean used for SC and RDM), because per-observer RMSE distributions are right-skewed and per-observer Spearman r distributions are multimodal at extreme perturbation levels; the CI deviations $( \Delta ^ { + } , \Delta ^ { - } )$ are computed relative to the canonical task-level point estimate $\begin{array} { r } { \hat { \theta } _ { \mathrm { o r i g } } = ( 1 / N _ { \sigma _ { E } } ) \sum _ { \sigma _ { E } } } \end{array}$ median $\operatorname { \iota } _ { s \in S } \operatorname { R M S E } ( m , s , \sigma _ { E } )$ , which may differ from median(per\_obs) due to level-wise macro-averaging. Bootstrap CIs are reported for RMSE and for the Spearman correlation $r ^ { ( E ) } ( m , \bar { h } ) = r _ { s } ( \mathbf { v } _ { \sigma _ { E } } ^ { m } , \mathbf { v } _ { \sigma _ { E } } ^ { \bar { h } } )$ (mean across perturbation levels); the steepness $\mathcal { K } ( C _ { \sigma _ { E } } ^ { m } )$ is reported as a point estimate only, as it is related to the curvature of averaged per-level SAT curves $C _ { \sigma _ { E } } ^ { m }$

## D Relating drift, diffusion and threshold to the conditioning embedding

This appendix examines how the learned SDE parameters of the NRM relate to the stimulus-derived conditioning signal on the RDM test set $( \bar { N ^ { \mathrm { t e s t } } } \: = \: 5 { , } 4 3 8 \mathrm { t r i a l s } )$ . The model receives only the motion-energy embedding of each video and never its coherence level c. Appendix D.1 averages the learned quantities within each coherence level and tests whether they vary with evidence strength as sequential-sampling theory predicts; Appendix D.2 asks whether their trial-level values are linearly recoverable from the conditioning vector.

Table 11: Learned NRM parameters (Eq. 70) averaged over the test trials $\mathcal { T } _ { c }$ of each coherence level c. Coherence is never given as input.

| c (%) | d¯ | ∆d¯ | σ¯ | Θ¯ | ∆SNR | SNR |
| --- | --- | --- | --- | --- | --- | --- |
| 0.8 | 0.999 | 0.029 | 0.3961 | 0.532 | 0.074 | 2.520 |
| 1.6 | 1.001 | 0.030 | 0.3961 | 0.532 | 0.075 | 2.526 |
| 3.2 | 1.004 | 0.103 | 0.3960 | 0.532 | 0.260 | 2.535 |
| 6.4 | 1.012 | 0.222 | 0.3960 | 0.532 | 0.562 | 2.555 |
| 12.8 | 1.037 | 0.367 | 0.3960 | 0.532 | 0.929 | 2.617 |
| 25.6 | 1.087 | 0.611 | 0.3959 | 0.532 | 1.545 | 2.745 |
| 51.2 | 1.206 | 0.976 | 0.3957 | 0.533 | 2.468 | 3.046 |

## D.1 Learned parameters across coherence levels

The conditioning encoder maps the video of test trial $i ,$ at coherence $c \in { \mathcal { C } } ,$ to a time-varying vector $\mathbf { c } _ { i , t }$ (Section 2.2), evaluated on the SDE integration grid $t \in \{ 1 , \ldots , T \} \: ( t _ { \operatorname* { m a x } } = 3 \: \mathsf { s } , \: \widetilde { \Delta t = 1 0 } \: \mathsf { m s }$ , $T = 3 0 0 )$ . In the RDM configuration drift and diffusion do not depend on the evidence state $X _ { t } ,$ so at each step we record the two-component drift $\mathbf { f } _ { i , t } = f _ { \theta } ( t ,   \mathbf { c } _ { i , t } ) \stackrel { \mathbf { r } } { = } ( f _ { i , t } ^ { + } ,   f _ { i , t } ^ { - } )$ , where $f _ { i , t } ^ { + }$ drives the accumulator towards the correct response and $f _ { i , t } ^ { - }$ the incorrect one; the diffusion magnitude $\sigma _ { i , t } = \| g _ { \phi } ( t , \mathbf { c } _ { i , t } ) \|$ ; and the threshold $\Theta _ { i , t } = \Theta ( \mathbf { c } _ { i , t } )$ (Section 2.3). Each trial is collapsed to six time-averaged scalars:

$$
\bar { d } _ { i } = \textstyle \frac { 1 } { T } \displaystyle \sum _ { t = 1 } ^ { T } \lVert \mathbf { f } _ { i , t } \rVert ,
$$

$$
\Delta \bar { d } _ { i } = \textstyle \frac { 1 } { T } \displaystyle \sum _ { t = 1 } ^ { T } \bigl ( f _ { i , t } ^ { + } - f _ { i , t } ^ { - } \bigr ) ,
$$

$$
\bar { \sigma } _ { i } = \textstyle \frac { 1 } { T } \displaystyle \sum _ { t = 1 } ^ { T } \sigma _ { i , t } ,
$$

$$
\bar { \Theta } _ { i } = \textstyle \frac { 1 } { T } \displaystyle \sum _ { t = 1 } ^ { T } \Theta _ { i , t } ,
$$

$$
\overline { { \mathrm { S N R } } } _ { i } = { \textstyle \frac { 1 } { T } } \sum _ { t = 1 } ^ { T } \frac { \| \mathbf { f } _ { i , t } \| } { \sigma _ { i , t } } ,
$$

$$
\Delta \overline { { \mathrm { S N R } } } _ { i } = \textstyle \frac { 1 } { T } \displaystyle \sum _ { t = 1 } ^ { T } \frac { f _ { i , t } ^ { + } - f _ { i , t } ^ { - } } { \sigma _ { i , t } } ,\tag{70}
$$

namely the drift magnitude and contrast, the diffusion magnitude, the threshold, and the signal-to-noise ratio in its magnitude and contrast forms. Table 11 reports their means over the subset $\mathcal { T } _ { c }$ of test trials at each coherence level $c ;$ in the discussion below we drop the trial subscript.

The learned parameters move in the directions predicted by sequential-sampling theory, monotonically across all seven coherence levels. As coherence increases from 0.8% to 51.2%, the drift contrast ∆ ¯d rises from 0.03 to 0.98 and the drift magnitude ¯d from 1.00 to 1.21: stronger sensory evidence produces a larger net drive towards the correct accumulator, reproducing the positive relationship between stimulus strength and accumulation rate that is the hallmark of sequential-sampling accounts of perceptual decisions. The diffusion σ¯ falls slightly over the same range, so the model assigns marginally less internal noise to tria<u>ls wi</u>th a stronger signal. Together<u>, thes</u>e trends produce a steep increase in signal-to-noise ratio: ∆SNR rises from 0.07 to 2.47 and SNR from 2.52 to 3.05. The threshold $\bar { \Theta } ,$ by contrast, stays essentially flat (0.532–0.533). The model therefore learns a stopping policy that is stable with respect to momentary evidence quality: the decision bound reflects the observer’s overall speed-accuracy regime rather than the instantaneous strength of the input. This is the classical dissociation between evidence quality, set by the stimulus, and commitment policy, set by the task demands, documented both in primate electrophysiology [Roitman and Shadlen, 2002] and in human speed-accuracy manipulations [Forstmann et al., 2008]; here it is recovered by a model that is never given the coherence label.

## D.2 Linear structure of the conditioning space

The coherence-level averages leave open whether the value a parameter takes on a single trial is written into the geometry of the conditioning space the model reads. We summarise each trial by its time-averaged conditioning vector $\begin{array} { r } { \bar { \mathbf { c } } _ { i } = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbf { c } _ { i , t } \in \mathbb { R } ^ { 3 2 } } \end{array}$ , split the test trials into low, mid and high terciles of each of $\bar { d } _ { i } , \bar { \Theta } _ { i }$ and $\bar { \sigma } _ { i } ,$ and fit a supervised linear discriminant analysis (LDA) on the standardised $\bar { \mathbf { c } } _ { i }$ (Figure 10).

![](images/page_45_chart_0.jpg)

Figure 10: Supervised LDA projections of the time-averaged conditioning vector $\overline { { \mathbf { c } } } _ { i } ,$ coloured by low/mid/high tercile of drift magnitude $\bar { d } _ { i }$ (left), diffusion magnitude $\bar { \sigma } _ { i }$ (centre) and threshold ${ \bar { \Theta } } _ { i }$ (right). Each point is one test trial; axes are the first two discriminant directions $\mathrm { ( L D _ { 1 } , L D _ { 2 } ) }$

On all three maps the terciles separate cleanly and almost entirely along a single axis: $\mathrm { L D _ { 1 } }$ captures 86–93% of the between-tercile variance. A five-fold cross-validated classifier recovers the tercile from $\bar { \mathbf { c } } _ { i }$ well above the 0.33 chance level: 0.76 for drift magnitude, 0.69 for threshold and 0.58 for diffusion magnitude.

Two features of this result are worth highlighting. First, the conditioning space is organised by the very quantities a sequential-sampling account cares about: the level of drive, of noise and of the commitment bound are each linearly recoverable from it. Second, although the threshold does not track coherence (Table 11), trials still separate well by threshold level (0.69 cross-validated accuracy). The threshold is therefore shaped by stimulus content the model receives, namely features of the motion pattern not reducible to coherence, rather than by the coherence label it never sees.

## E Neurobiological underpinnings

Although biological realism is beyond the scope of this paper, it is worth noting that each component of the NRM has an established counterpart in the primate decision-making circuit characterised over four decades of single-unit, lesion, fMRI, EEG, optogenetic, and computational-modelling work; recent reviews [Heekeren et al., 2008, Hanks and Summerfield, 2017, O’Connell et al., 2018, O’Connell and Kelly, 2021, Duffy et al., 2025] survey the cross-species and cross-modality picture. This appendix makes the correspondence explicit, points back to the equations of Section 2 and to the formal results of Appendix A, and flags the places where the mapping is strong, weak, or structurally unfaithful.

Table 12 summarises the component-to-substrate mapping (cf. Figure 11). The remainder of this appendix walks through each row in turn, anchoring to the corresponding equations of Section 2 and to the formal results of Appendix A, and closes with a list of features of the NRM that most likely have no neural counterpart.

**Stimulus conditioning.** The conditioning encoder $h _ { \psi }$ in (2) maps trial-specific covariates to a latent vector $\mathbf { c }   \in   \mathbb { R } ^ { D }$ , which is then broadcast to drift, diffusion and threshold networks. For visual stimuli the closest substrate is the primate ventral stream $( \mathrm { V } 1 { \rightarrow } \mathrm { V } 2 { \rightarrow } \mathrm { V } 4 { \rightarrow } \mathrm { p I T } { \rightarrow } \mathrm { a I T } )$ , the standard candidate for the “what” of a perceptual decision; deep feedforward hierarchies trained on object recognition predict IT responses [Yamins et al., 2014], with the now-well-established result that the late phase of the IT response (≳150 ms) requires recurrent circuits not captured by purely feedforward backbones [Kar et al., 2019, Rajalingham and DiCarlo, 2019]. The Brain-Score programme formalises the ventral-stream↔DNN mapping as a quantitative benchmark [Schrimpf et al., 2020]. Our use of frozen visual backbones (e.g. DINO) is consistent with the hypothesis that what reaches the decision circuit is an object-level, semantically structured embedding rather than a raw retinal array. For motion stimuli the coherence-sensitive drive is carried instead by dorsal-stream MT/V5, and the modular form of (2) accommodates parallel ventral- and dorsal-like streams without architectural change. The frozen encoder is the principal limitation of this mapping: the biological ventral stream is plastic, attentionally modulated, and recurrent in late phases, all of which the NRM presently abstracts away.

![](images/page_46_image_0.jpg)

Figure 11: Schematic of the primate perceptual-decision circuit invoked by the NRM substrate mapping in Table 12. V1/V2/V4, primary and higher early visual cortical areas; IT, inferotemporal cortex; MT/V5, middle temporal visual area; LIP, lateral intraparietal area; FEF, frontal eye field; pre-SMA, pre-supplementary motor area; D1/D2, dopamine receptor classes defining striatal medium spiny neuron subpopulations; STN, subthalamic nucleus; GPi/GPe, internal/external segments of the globus pallidus; SC, superior colliculus; striatum, the main input structure of the basal ganglia, comprising caudate nucleus and putamen; VTA, ventral tegmental area; SNc, substantia nigra pars compacta

**Drift network.** $f _ { \theta } ( t , X _ { t } , \mathbf { c } )$ in (1) specifies the instantaneous push on each accumulator. In the classical DDM the drift is implemented by the difference in firing rates between oppositely tuned MT populations, which scales roughly linearly with motion coherence [Britten et al., 1993]; the qualitative picture generalises across rodents, monkeys, and humans [Hanks and Summerfield, 2017]. The NRM lifts two restrictions of the classical drift. First, $f _ { \theta }$ depends on c, so the drive is stimulus-conditional rather than a scalar per trial, capturing the spatiotemporally structured nature of MT→LIP input rather than a single coherence number. Second, $f _ { \theta }$ depends on $X _ { t } ,$ so the drift admits state-dependent gain modulation, local recurrent amplification, and mutual inhibition between competing pools, none of which a constant-drift DDM can express. The price of this generality is identifiability: the joint RT–choice distribution determines $( f _ { \theta } , g _ { \phi } , \Theta )$ only up to the one-parameter linear scaling gauge of Appendix A.3, so unitless ratios such as drift-to-noise are recoverable but absolute scale is not.

Heekeren et al. [2008] describe human decision regions, notably left posterior dorsolateral prefrontal cortex, comparing category-selective sensory outputs. This parallels the separation between conditioning and drift contrast $\dot { f _ { \theta } ^ { + } } - f _ { \theta } ^ { - }$ ; their diffusion-model reading also associates clearer images with stronger drift. Competition between face- and house-selective populations offers a further analogy to mutually inhibiting dynamics, but categorisation is not sustained rivalry. These are interpretive correspondences, not anatomical identifications.

Table 12: NRM components and their approximate neurobiological substrates in the primate perceptual decision-making literature (V1/V2/V4, primary and higher early visual cortical areas; IT, inferotemporal cortex; MT/V5, middle temporal visual area; LIP, lateral intraparietal area; FEF, frontal eye field; pre-SMA, pre-supplementary motor area; CPP, centroparietal positivity (a human EEG component); D1/D2, dopamine receptor classes defining striatal medium spiny neuron subpopulations; STN, subthalamic nucleus; GPi/GPe, internal/external segments of the globus pallidus; SC, superior colliculus; RPE, reward-prediction error)

| NRM component | Substrate | Key evidence |
| --- | --- | --- |
| $h _ { \psi }$ Conditioning encoder | Ventral visual stream (V1→V4→IT); CNN MT/V5 for motion | hierarchies predict IT re- sponses [Yamins et al., 2014]; self- supervised features (e.g. DINOv2) match IT geometry; recurrent circuits are critical for late-phase IT object recognition [Kar et al., 2019, Rajalingham and DiCarlo, 2019]; Brain-Score benchmarks formalise |
| Drift network $f _ { \theta }$ | tions (MT→LIP) | the mapping [Schrimpf et al., 2020] Coherence-selective sensory popula- Britten et al. [1993]; LIP ramping rate scales linearly with motion coherence; cross-species review of accumulator drift by Hanks and Summerfield [2017] |
| $X _ { t }$ Evidence state | human CPP (EEG) | LIP / posterior parietal, FEF, pre-SMA; Roitman and Shadlen [2002]; Steinemann et al. [2024]; O'Connell et al. [2012]; modern human-EEG review [O'Connell and Kelly, 2021]; bridging review |
| Diffusion network $g _ { \phi }$ | Poisson variability; shared noise in Multiplicative variability in sensory cor- sensory populations; recurrent cortical noise | [O'Connell et al., 2018] tex [Goris et al., 2014]; review of popula- tion noise correlations [Cohen and Kohn, 2011]; structured taxonomy of decision- making variability [Duffy et al., 2025] |
| Threshold Θ(c) | Cortico-basal ganglia loop: striatum (D1/D2), STN, GPi, SC burst | Lo and Wang [2006]; Forstmann et al. [2008]; causal optogenetic evidence [Yart- sev et al., 2018]; caudate encodes accumu- lation/threshold [Ding and Gold, 2010]; clinical DDM substrate review [Gupta |
| dependent) | Urgency (if Θ is time- GPi/GPe urgency signal; striatal ur- Thura and Cisek [2017]; Turner et al. gency activation | et al., 2022] [2015] fMRI; integrated sensorimotor dy- namics [Thura et al., 2022] |
| First-passage at t* | SC all-or-none burst; FEF saccade- selection | Hanes and Schall [1996]; Lo and Wang [2006]; single-trial SC mechanism for ter- minating decisions [Stine et al., 2023] |
| $\bar { X } ^ { ( b ) }$ Softmax over ing) | (train- No clean neural analogue | Differentiability surrogate; real motor se- lection is a hard commitment |
| ing) | Adjoint gradients (train- Loosely: dopaminergic RPE + cortico- Speculative; dopamine carries scalar RPE, striatal plasticity | not full credit assignment |

**Evidence state.** Among NRM components, $X _ { t }$ has the longest neural pedigree. Ramping LIP rates during random-dot motion [Roitman and Shadlen, 2002] have since been replicated across FEF, pre-SMA, dlPFC, and SC; modern reviews of the human and cross-species literature [O’Connell et al., 2018, O’Connell and Kelly, 2021] outline the consensus picture, with the centroparietal positivity [O’Connell et al., 2012] as the standard non-invasive correlate. Steinemann et al. [2024] used high-density probes to recover the single-trial decision variable from LIP and showed that it follows a stochastic drift-diffusion process with variance growing linearly in time, a direct analogue of the NRM’s $X _ { t } .$ Stine et al. [2023] sharpen the picture by separating the accumulation signal (LIP, drift-diffusion) from the commitment signal (SC, all-or-none burst) at single-trial resolution;

this dissociation matches the architectural separation in the NRM between the SDE state of (1) (Section 2.1) and the first-passage event of Section 2.7.

**Diffusion network: noise structure.** Classical DDMs treat noise as a constant scalar: convenient analytically but biologically inaccurate. Cortical variability is structured. Spike counts are super-Poisson with multiplicative gain modulation [Goris et al., 2014]; noise correlations within sensory populations set psychophysical thresholds [Cohen and Kohn, 2011]; recurrent cortical circuits add state-dependent fluctuations. Duffy et al. [2025] have recently catalogued these contributions into a structured taxonomy (sensory, accumulation, slow-gain, behavioural-state) that explains a substantial fraction of trial-to-trial variability in decision behaviour. The NRM’s diffusion network $g _ { \phi } ( t , X _ { t } , \mathbf { c } )$ in (1) can in principle absorb this structure: state-dependence allows variance to scale with mean; stimulus-conditioning allows shared sensory noise; off-diagonal entries of $g _ { \phi }$ encode population-level correlations between accumulators. Whether the trained $g _ { \phi }$ actually recapitulates these regularities is an open empirical question and one of the more interesting axes on which the NRM could be probed against neural data.

**Threshold and urgency: the cortico-basal ganglia loop.** Threshold control is not a property of the accumulating cortical areas themselves but of a distributed cortico-basal-ganglia-thalamocortical loop. Lo and Wang [2006] showed in a biophysical network model that SC burst dynamics implement threshold crossing for upstream LIP accumulators, with the effective threshold sensitive primarily to cortico-striatal synaptic weights, the substrate of dopamine-dependent plasticity. Forstmann et al. [2008] demonstrated using fMRI that speed-stress instructions modulate activity in pre-SMA and striatum and that individual differences in DDM threshold parameters correlate with structural and functional properties of these regions. Causal evidence has tightened the picture considerably: optogenetic perturbation of striatum during evidence accumulation alters choice and RT in a manner consistent with a threshold-control role [Yartsev et al., 2018], and single-unit recordings in caudate jointly encode multiple computations relevant to the threshold [Ding and Gold, 2010]. Clinical evidence further reports that several psychiatric conditions are associated with disorder-specific shifts in DDM threshold parameters [Gupta et al., 2022], suggesting the threshold network is a clinically informative readout. The NRM’s stimulus-dependent threshold $\Theta ( \mathbf { c } ) = \exp ( h _ { \Theta } ( \mathbf { c } ) )$ captures the content-driven component of this circuit (different stimuli evoke different commitment levels) but does not yet implement the time-driven urgency component. Pallidal output (GPi/GPe) carries a time-varying urgency signal that sets the moment of commitment [Thura and Cisek, 2017, Thura et al., 2022]; allowing $h _ { \Theta }$ to depend on (c, t) rather than only on c would produce collapsing boundaries matching this pattern.

**First-passage and choice selection.** The hard first-passage rule applied at test time (Section 2.7) has a clean biological parallel in the all-or-none burst mechanism of SC and the analogous winnertake-all selection in FEF. Hanes and Schall [1996] showed that FEF movement-related neurons reach a fixed firing-rate threshold just before saccade onset regardless of ramp slope, the canonical evidence for threshold-based selection in the motor system. Stine et al. [2023] provide single-trial confirmation that the SC burst, not LIP accumulation itself, marks the commitment event: a finding that aligns with the NRM’s separation between continuous accumulation $X _ { t }$ and the discrete first-passage event $t ^ { * }$ The training-time surrogate (7)–(8) (softmax over a temporally weighted mean accumulator state) does not correspond to a known neural process: it is a differentiability tool that exists to enable end-to-end gradient training (cf. Appendix A.4) and is replaced by the hard arg max rule at deployment, where the biological mapping recovers.

**Limitations.** Several structural features of the NRM have no neural counterpart, and we list them honestly.

– Frozen encoder. The biological ventral stream is plastic, attention-modulated, and recurrent in late phases; the NRM uses a purely feedforward backbone.

– Synchronous broadcast. c is computed once per trial and broadcast simultaneously to $f _ { \theta } ,   g _ { \phi }$ and $h _ { \Theta } ,$ whereas the corresponding substrates operate on distinct timescales with feedback cross-talk.

– Single-event commitment. The assumption of a clean first-passage event at a single time $t ^ { * }$ idealises away the distributed, multi-area nature of commitment signals [Stine et al., 2023].

– Unstructured diffusion. The NRM allows $g _ { \phi }$ to depend on $X _ { t }$ and c, but does not impose the four-source taxonomy of variability articulated by Duffy et al. [2025]; whether the trained network discovers any such structure is an empirical question.

Engineering training rule. The stochastic-adjoint gradient estimator (Appendix A.5) is a numerical convenience, not a biological claim; the actual learning rule used by cortico-basal ganglia circuits is unknown and is unlikely to be global gradient backpropagation through time.

– Identifiability gauge. Even where the substrate mapping is strong, the NRM is identifiable only up to the linear scaling orbit of Appendix A.3: unitless quantities (drift-to-noise ratio, threshold-to-noise ratio) are recoverable; physical units are not.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The main claims are stated in the Abstract and elaborated in Section 1, with methodological and empirical support provided in Sections 2 and 3.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The limitations of the proposed approach, including computational cost and modelling assumptions, are discussed in Section 4 and in the supplementary analysis in Section A.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes]

Justification: The assumptions, theoretical derivations, and proofs are provided in the supplementary material, particularly in Section A.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: The paper provides a sufficiently detailed description of the experimental setup, including model architecture, training procedure, datasets, and evaluation metrics described in Sections 3 and B.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: All datasets used are publicly available and described in Sections 3 and B; code is provided in the supplementary material and will be publicly released.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

Answer: [Yes]

Justification: Training, validation, and testing details, including hyperparameters and preprocessing, are provided in Section B and accompanying supplementary material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes].

Justification: Statistical significance tests, confidence intervals, and variability measures are reported in the tables of Section 3 and detailed in Section C.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

## Answer: [Yes]

Justification: Compute resources, hardware configuration, and training cost information are reported in Section B.

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

## Answer: [Yes]

Justification: The study appears to comply with the NeurIPS Code of Ethics, as it uses publicly available data, properly credits all external resources, and does not involve human subjects, sensitive data collection, or high-risk applications. There are no evident ethical concerns related to safety, privacy, bias, or misuse based on the described methodology and scope.

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

## Answer:[Yes]

Justification: Potential broader impacts and implications are discussed in Section 4.

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

## Answer: [Yes]

Justification: The paper properly credits all external datasets and code used through citations and references, and the corresponding licenses are adequately respected in their usage.

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

## Answer: [Yes]

Justification: The paper releases the code used to reproduce the experiments in the supplementary material, along with sufficient documentation and instructions to enable replication of the reported results.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

## Answer: [N/A]

Justification: The work does not involve crowdsourcing experiments or human subjects, so there are no participant instructions, screenshots, or compensation details to report.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

## Answer: [N/A]

Justification: Not applicable. The study relies solely on publicly available datasets and does not involve human participants or interventions, so there are no participant risks or IRB requirements to report.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [N/A]

Justification: LLMs were used only for grammar checking and did not influence the methodology, results, or scientific contributions of the research.