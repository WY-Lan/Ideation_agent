# Variational Inference via Entropic Transport Descent

**Vincent Pacelli** School of Aerospace Engineering Georgia Institute of Technology Atlanta, GA 30332 vincent@pacel.li

**Akash Ratheesh** School of Aerospace Engineering Georgia Institute of Technology Atlanta, GA 30332 akashratheesh@gatech.edu

**Evangelos Theodorou** School of Aerospace Engineering Georgia Institute of Technology Atlanta, GA 30332 evangalos.theodorou@gatech.edu

## Abstract

Particle-based variational inference (ParVI) methods approximate an intractable target distribution by evolving an ensemble of interacting samples. Existing approaches rely predominantly on kernel-based repulsion (e.g., SVGD), which suffers from variance collapse in high dimensions and mode collapse on multimodal targets—pathologies caused by the absence of global transport structure. We introduce entropic transport descent (ETD), a ParVI family that frames each particle update as an entropy-regularized optimal transport problem. Derived from the JKO proximal scheme by lifting to the space of couplings and relaxing via the KL chain rule, each ETD iteration reduces to a Sinkhorn computation. The resulting transport plan provides global coordination, guiding each particle to nearby high-density proposals and naturally preserving multimodal structure. ETD can operate entirely score-free, requiring only pointwise evaluations of the unnormalized target density. Experiments on variance-collapse diagnostics, Bayesian logistic regression, neural networks, and molecular Boltzmann distributions show that ETD matches or outperforms SVGD, AGF-SVGD, and SGLD, with the largest gains in high-dimensional and multimodal settings.

## 1 Introduction

Approximate sampling from an intractable target distribution $\pi ( x ) \propto \exp ( - V ( x ) )$ is a core computational task in Bayesian inference (Gelman et al., 1995), generative modeling (Kingma et al., 2021), and scientific simulation (Von Toussaint, 2011). Particle-based variational inference (ParVI) methods are a non-parametric approach to variational inference (VI) that addresses this task by evolving an ensemble of N interacting particles such that their empirical distribution converges to π. Unlike parametric methods, ParVI methods make no restrictive assumptions on the form of the approximating distribution, and unlike Markov chain Monte Carlo (MCMC), they are typically parallelizable, do not require long burn-in periods on multimodal targets to mix, and yield an ensemble of samples.

This paper introduces entropic transport descent (ETD), a family of ParVI algorithms whose inter-particle interaction is mediated by entropic optimal transport. Building on the JKO proximal scheme (Jordan et al., 1998), each iteration solves an entropic OT problem that assigns every particle a conditional distribution over a shared pool of target-weighted proposals. A single parameter $\tau \geq 0$ controls coupling fidelity, interpolating from a closed-form solution to one that enforces the target marginal exactly. ETD can operate score-free—requiring only pointwise evaluations of the unnormalized target—or incorporate score information through the proposal distribution.

**Contributions.** (i) We introduce ETD, a family of ParVI algorithms derived from the JKO proximal scheme (Jordan et al., 1998) by lifting the optimization to the space of couplings and relaxing via the KL chain rule, reducing each iteration to an entropic OT problem solvable by the Sinkhorn algorithm (Section 4). (ii) We characterize the stationary distribution of balanced ETD exactly (Theorem 2), showing the bias is independent of both the transport cost and the entropic regularization, and provide importance-corrected target weights that make π exactly stationary (Theorem 3). (iii) Experiments on variance-collapse diagnostics, Bayesian logistic regression, Bayesian neural networks, and sampling from multimodal energy functions demonstrate that ETD matches or outperforms existing ParVI baselines, including both score-based and score-free methods, with the largest gains in high-dimensional and multimodal settings (Section 6).

## 2 Background

**Definitions and Notation.** Let $\mathcal { P } ( \mathbb { R } ^ { n } )$ denote the space of probability distributions on $\mathbb { R } ^ { n }$ absolutely continuous with respect to Lebesgue measure; all distributions are assumed to have finite second moments. No distinction is made between a probability measure and its density. The $K u l l b a c k -$ Leibler (KL) divergence between $\mu , \pi \in \mathcal { P } ( \mathbb { R } ^ { n } )$ (with $\mu$ absolutely continuous with respect to π) is denoted $\mathcal { D } [ \mu   |   \pi ]$ . We write $\delta _ { x }$ for the Dirac measure centered at x, $\Delta ^ { N }$ for the probability simplex in $\mathbb { R } ^ { N } , \mu \stackrel { \circ } { \otimes } \nu$ for the product measure, and ⊘ for elementwise division. The inner product between two matrices $A , B \in \mathbb { R } ^ { n \times m }$ is denoted: $\begin{array} { r } { \langle A , B \rangle = \sum _ { i j } A _ { i j } B _ { i j } } \end{array}$ . The vector $\mathbf { 1 } _ { n } \in \bar { \mathbb { R } ^ { n } }$ is the vector for which all entries are one. A coupling of distributions $\mu , \nu \in \mathcal { P } ( \mathbb { R } ^ { n } )$ is a joint distribution γ on $\mathbb { R } ^ { n } \times \mathbb { R } ^ { n }$ with marginals $\mu$ and $\nu ;$ we denote the set of all such couplings $\bar { \mathcal { C } } [ \mu , \nu ]$ . When only the source marginal is fixed, we write $\begin{array} { r } { \mathfrak { C } ( \mu ) : = \bigcup _ { \nu \in \mathcal { P } ( \mathbb { R } ^ { n } ) } \mathfrak { C } [ \mu , \nu ] } \end{array}$

**Optimal Transport.** Optimal transport (OT) provides a geometry on probability measures by quantifying the cost of moving mass between distributions. Given a transport cost $c : \dot { \mathbb { R } ^ { n } } { \times } \mathbb { R } ^ { n } \to \dot { \mathbb { R } _ { \geq 0 } }$ the OT cost between $\mu , \nu   \in   \mathcal { P } ( \mathbb { R } ^ { n } )$ is $\begin{array} { r } { \Im _ { c } [ \mu , \nu ]   =   \operatorname* { i n f } _ { \gamma \in \mathcal { C } [ \mu , \nu ] } \int } \end{array}$ c dγ, where the infimum ranges over all couplings with marginalsµ and ν. The 2-Wasserstein distance $\mathcal { W } _ { 2 } [ \mu , \nu ]$ corresponds to $\sqrt { \mathbb { T } _ { c } [ \mu , \nu ] }$ with $\textstyle c ( x , y ) = { \frac { 1 } { 2 } } \| x - y \| ^ { 2 }$ . When both marginal constraints are enforced, the problem is balanced; when one or both are relaxed to KL penalties, it is unbalanced; and when only the source marginal is constrained while the target enters as a reference measure, it is semi-relaxed. Adding an entropic regularization term $\varepsilon   \mathcal { D } [ \tilde { \gamma   |   \mu \otimes \nu } ]$ to the objective yields entropic OT (EOT), which is strictly convex and solvable via the Sinkhorn algorithm (Cuturi, 2013), and whose value is denoted $\mathbb { T } _ { c } ^ { \varepsilon } [ \mu , \nu ]$ . Background on OT and EOT, its discrete specialization, and the Sinkhorn algorithm are provided in Appendix A.

**Variational Inference.** Many statistical methods, e.g., Bayesian inference, require sampling from an intractable target distribution $\pi ( x ) \propto \exp ( - V ( x ) )$ . In such cases, variational inference (VI) is a popular approach to approximately sample from π by identifying a family of tractable distributions, $\widetilde { \mathbb { Q } \subset \mathcal { P } ( \mathbb { R } ^ { n } ) }$ , then identifying the closest member of the family to π as measured by the KL divergence (Blei et al., 2017):

$$
\mu ^ { \star }   : =   \underset { \mu \in \Omega } { \mathrm { a r g \; m i n } } \quad \mathcal { D } [ \mu   |   \pi ] .\tag{VI}
$$

Particle VI (ParVI) methods are a non-parametric approach that selects the tractable family Q to be represented by a finite number of interacting particles $\mathbf { z }   =   ( z _ { i } ) _ { i = 1 } ^ { N } -$ —thereby reducing an infinite-dimensional optimization problem over distributions to a finite one. Typically, as in the sequel, particles are treated as individual samples and the tractable family consists of the empirical distributions: $\begin{array} { r } { \mu ( x ; \mathbf { z } ) = \frac { 1 } { N } \sum _ { i = 1 } ^ { N } \delta _ { z _ { i } } ( x ) } \end{array}$ . Particles are then evolved according to an update law designed so that their mutual interactions drive them to be approximately distributed according to π. Thus, the choice of interaction mechanism defines many of a ParVI algorithm’s properties.

**The JKO Scheme.** The probability density $\mu _ { t } \in \mathcal { P } ( \mathbb { R } ^ { n } )$ of the overdamped Langevin equation (OLE) driven by a standard Wiener process $W _ { t }$

$$
\operatorname { d }  { X } _ { t } = - \partial _ { x } V ( X _ { t } ) \operatorname { d }  { t } + \sqrt { 2 } \operatorname { d }  { W } _ { t } ,\tag{1}
$$

![](images/page_2_image_0.jpg)

Figure 1: Approximate samples from the U3 energy potential of Rezende and Mohamed (2015) $( N = 2 5 0$ particles, 5 seeds pooled). Top strips show a wide view; bottom panels focus on the central multimodal region. SVGD and AGF-SVGD both suffer from variance collapse. SGLD covers both modes but provides sparser coverage of the target structure with the same particle budget. Both score-guided (ETD-UB-SG) and score-free (ETD-UB-SF) variants of ETD capture the bimodal structure and match the dispersion of the target, outperforming all baselines in energy distance (Appendix C).

is the backbone of many sampling and inference algorithms. Under mild regularity conditions, $\mu _ { t }$ evolves according to the Fokker–Planck equation (FPE),

$$
\partial _ { t } \mu _ { t } = \partial _ { x } \cdot ( \mu _ { t } \partial V ) + \partial _ { x } \cdot \partial _ { x } \mu _ { t } ,\tag{2}
$$

and converges to the target density $\pi ( x )   \propto   \exp ( - V ( x ) )$ as $t \rightarrow \infty$ . The score function is the gradient of the target log-density: $\partial _ { x } \log \pi ( x ) = - \partial _ { x } V ( x )$

Jordan, Kinderlehrer, and Otto (Jordan et al., 1998) showed that (2) is the gradient flow of $\mathcal { D } [ \cdot   |   \pi ]$ with respect to $\mathcal { W } _ { 2 }$ on $\mathcal { P } ( \mathbb { R } ^ { n } )$ . This structure yields a natural implicit discretization—the JKO scheme:

$$
\mu _ { k + 1 } = \underset { \mu \in \mathcal { P } ( \mathbb { R } ^ { n } ) } { \mathrm { a r g \; m i n } } \quad \mathcal { D } [ \mu   |   \pi ] \; + \; \frac { 1 } { 2 \tau }   \mathcal { W } _ { 2 } ^ { 2 } [ \mu , \mu _ { k } ] ,\tag{3}
$$

where $\tau > 0$ is the step size. Each step advances $\mu _ { k + 1 }$ toward π while penalizing large displacements from µ<sub>k</sub>; as $\tau \to 0$ , the iterates recover (2).

The JKO scheme is elegant but computationally demanding—each iteration requires solving an optimal transport problem. Even in simple discrete settings, solving such problems has a complexity $O ( N ^ { \tilde { 3 } } \log \tilde { N } )$ . Section 4 develops a tractable upper bound on (3) by introducing entropic regularization, which produces a strictly convex transport problem that is solved via the Sinkhorn algorithm (Cuturi, 2013).

## 3 Related Work

**Particle-Based Variational Inference.** SVGD (Liu and Wang, 2016) evolves particles along a kernelized Stein gradient flow in an RKHS. While foundational, its kernel-mediated repulsion weakens in high dimensions, leading to variance collapse (Zhuo et al., 2018; D’Angelo and Fortuin, 2021) and mode collapse on multimodal targets. Liu et al. (2019) and Chewi et al. (2020) clarified the Wasserstein gradient flow structure underlying SVGD, with LAWGD providing uniform ergodicity guarantees. Subsequent methods replace kernel repulsion with alternative interaction mechanisms: mollified interaction energies (Li et al., 2023), blob methods from PDE numerics (Craig and Bertozzi, 2016; Craig et al., 2023), and semi-discrete OT (Ambrogioni et al., 2018). ETD departs from these approaches by mediating particle interactions through entropic transport couplings—each particle’s update depends on the full ensemble via a shared transport plan—and by supporting fully score-free operation.

**Wasserstein Gradient Flows and JKO Schemes.** Neural JKO methods (Mokrov et al., 2021; Alvarez-Melis et al., 2022; Fan et al., 2022; Bunne et al., 2022) make proximal Wasserstein steps tractable by training a network per iteration. Peyré (2015) introduced the entropic JKO scheme, with convergence established by Carlier et al. (2017). The iterated Schrödinger bridge method (Agarwal et al., 2024) is the closest antecedent: it approximates JKO steps via entropic OT without scores or neural networks, but requires target samples and uses a single coupling regime. ETD instead generates local proposals from pointwise evaluations of π and provides the τ -family (Proposition 2) trading cost for coupling fidelity. Lambert et al. (2022) developed Bures–Wasserstein VI for Gaussian families; Bonet et al. (2024) analyzed preconditioned Wasserstein gradient descent; and Hardion and Lavenant (2025) studied gradient flows in Sinkhorn divergence geometry.

**Entropic Optimal Transport.** ETD’s coupling step builds on the Sinkhorn algorithm (Cuturi, 2013), with log-domain stabilization (Schmitzer, 2019) enabling numerically stable computation at small ε. The Sinkhorn divergence (Feydy et al., 2019; Genevay et al., 2018) debiases entropic OT by subtracting self-transport terms; for balanced ETD, we instead eliminate bias via importancecorrected target weights (Theorem 3). The unbalanced formulations underlying ETD’s τ -family extend the scaling algorithms of Chizat et al. (2018) and the framework of Séjourné et al. (2023).

**Transport-Based Sampling and Generative Modeling.** Deterministic transport maps for Bayesian inference (El Moselhy and Marzouk, 2012; Spantini et al., 2018) avoid MCMC but require learning triangular maps. Flow matching (Lipman et al., 2023; Tong et al., 2024) and Schrödinger bridge methods (De Bortoli et al., 2021; Vargas et al., 2024) solve dynamic OT problems on path space, achieving strong results in high-dimensional generative modeling. These methods amortize computation through neural networks trained across queries. ETD operates in the finite-particle regime without neural network inner loops, trading amortization for applicability when the target changes at every iteration (e.g., stochastic optimal control (Pacelli et al., 2026)) or when computation is limited.

## 4 Variational Inference via Entropic Transport

This section develops a family of tractable approximations to the JKO scheme, i.e., the ETD methods. After lifting the intractable optimization over distributions to the space of couplings, the objective is approximated by bounding the KL divergence. The result is a family of EOT problems, parameterized by a single scalar $\tau \geq 0$ , the solutions of which are computed using the Sinkhorn algorithm—and form the updates for our particle method.

**Transport-Regularized Variational Inference.** Given a current approximation $\mu \in \mathcal { P } ( \mathbb { R } ^ { n } )$ , the JKO scheme (3) produces the next iterate by minimizing the KL divergence to the target subject to a transport penalty. We write this:

$$
\operatorname* { m i n i m i z e } _ { \nu \in \mathcal { P } ( \mathbb { R } ^ { n } ) } \quad \mathcal { D } [ \nu   |   \pi ] \; + \; \frac { 1 } { \varepsilon }   \mathcal { T } _ { c } [ \nu , \mu ] ,\tag{4}
$$

where $\varepsilon ^ { - 1 } > 0$ plays the role of a Lagrange multiplier (equivalently, ε is a step-size parameter). Iterating (4) produces a sequence of distributions converging to π; as $\varepsilon \to 0$ , the iterates recover the JKO scheme with step size $\tau = \varepsilon .$

Problem (4) is a principled starting point—it inherits the convergence guarantees of the Wasserstein gradient flow—but it requires optimizing over distributions, which is generally intractable. The transport cost $\mathbb { T } _ { c } [ \nu , \mu ]$ itself involves an inner optimization over couplings, compounding the difficulty. We address both issues simultaneously by lifting the optimization to the space of couplings.

**Lifting to Couplings.** Any coupling $\gamma \in \mathcal { P } ( \mathbb { R } ^ { n } \times \mathbb { R } ^ { n } )$ with source marginal $\mu$ induces a target marginal $\nu _ { \gamma } ( \cdot ) = \gamma ( \mathbb { R } ^ { n } \times \cdot )$ . By optimizing over $\gamma \in \mathbb { C } ( \mu )$ rather than ν directly, the transport cost is absorbed into the coupling and the inner optimization in ${ \mathfrak { T } } _ { c }$ disappears. Problem (4) becomes

$$
\operatornamewithlimits { m i n i m i z e } _ { \gamma \in \mathfrak { C } ( \mu ) } \quad \mathcal { D } [ \nu _ { \gamma } \: | \: \pi ] \; + \; \frac { 1 } { \varepsilon } \int c ( x , y ) \: \mathrm { d } \gamma ( x , y ) .\tag{5}
$$

This formulation optimizes simultaneously over the next distribution and the transport plan to reach it. However, the KL term still couples all components of $\gamma$ through the induced marginal $\nu _ { \gamma }$ , limiting tractability. The next section resolves this via a variational relaxation.

**Relaxation via the Chain Rule** The main step in developing a tractable algorithm is decomposing the KL divergence into a coupling and a product reference measure using the KL chain rule (proof in Appendix B).

**Proposition 1** (Chain Rule for Couplings). Let $\gamma \in \mathbb { C } ( \mu )$ and denote its induced target marginal $\nu _ { \gamma } ( \bar { \cdot ) } = \gamma ( \mathbb { R } ^ { n } \times \cdot )$ . Then, for $\pi \in { \mathcal { P } } { \overline { { ( \mathbb { R } ^ { n } ) } } } ;$

$$
\mathcal { D } [ \gamma   |   \mu \otimes \pi ] \; = \; \mathcal { D } [ \gamma   |   \mu \otimes \nu _ { \gamma } ] \; + \; \mathcal { D } [ \nu _ { \gamma }   |   \pi ] .\tag{6}
$$

The mutual information satisfies $I ( \gamma ) : = \mathcal { D } [ \gamma   |   \mu \otimes \nu _ { \gamma } ] \geq 0 , \mathrm { s o } \; \mathcal { D } [ \nu _ { \gamma }   |   \pi ] \leq \mathcal { D } [ \gamma   |   \mu \otimes \pi ]$ . Substituting this upper bound into (5) produces a tractable surrogate objective.

**Theorem 1** (ETD Objective). The optimization problem

$$
\operatornamewithlimits { m i n i m i z e } _ { \gamma \in \mathfrak { C } ( \mu ) } \quad \int c   \mathrm { d } \gamma \; + \; \varepsilon   \mathcal { D } [ \gamma   |   \mu \otimes \pi ]\tag{ETD}
$$

is an upper bound on the lifted problem (5) in the following sense: for any $\gamma \in \mathbb { C } ( \mu )$

$$
\mathcal { D } [ \nu _ { \gamma }   |   \pi ] + \frac { 1 } { \varepsilon } \int c   \mathrm { d } \gamma \; \leq \; \frac { 1 } { \varepsilon } \left( \int c   \mathrm { d } \gamma + \varepsilon   \mathcal { D } [ \gamma   |   \mu \otimes \pi ] \right) ,\tag{7}
$$

with equality if and only $\mathit { i f }   \gamma = \mu \otimes \nu _ { \gamma }$ (i.e., the coupling is independent). In particular:

(i) The gap between (5) and (ETD) at their respective minimizers is bounded by the mutual information $I ( \boldsymbol { \gamma } ^ { \star } )$ of the (ETD)-optimal coupling.

(ii) As $\varepsilon \to \infty ,   \gamma ^ { \star }$ approaches independence $( I ( \gamma ^ { \star } ) \to 0 )$ and the bound becomes tight.

(iii) Problem (ETD) is an instance of semi-relaxed entropic optimal transport: the source marginal µ is constrained while the target π enters as the reference measure in the KL regularizer.

The semi-relaxed structure of (ETD) is what makes it tractable: because the target enters as a reference measure rather than a marginal constraint, the optimal coupling admits a closed-form Gibbs solution (Section 4.2). Note that the target π need only be evaluated pointwise up to a normalizing constant—no samples from π are required.

## 4.1 A Family of Relaxations

Theorem 1 establishes (ETD) as an upper bound on the lifted problem (5), with a gap equal to the mutual information $I ( \gamma )$ . More generally, for any $\tau \geq 0 ,$ , the objective

$$
\operatornamewithlimits { m i n i m i z e } _ { \gamma \in \mathfrak { C } ( \mu ) } \quad \int c   \mathrm { d } \gamma \; + \; \varepsilon   \mathcal { D } [ \gamma   |   \mu \otimes \pi ] \; + \; \tau   \mathcal { D } [ \nu _ { \gamma }   |   \pi ]\tag{τ-ETD}
$$

is also an upper bound on (5). To see this, apply the chain rule (Proposition 1) to decompose the KL term:

$$
\int c   \mathrm { d } \gamma \; + \; \varepsilon   I ( \gamma ) \; + \; ( \varepsilon + \tau )   \mathcal { D } [ \nu _ { \gamma }   |   \pi ] .\tag{8}
$$

This exceeds the lifted objective $\begin{array} { r } { \int c   \mathrm { d } \gamma + \varepsilon   \mathcal { D } [ \nu _ { \gamma }   |   \pi ] } \end{array}$ by ε $\begin{array} { r } { \cdot   { \cal I } ( \gamma ) + \tau   \mathcal { D } [ \nu _ { \gamma }   |   \pi ] \geq 0 } \end{array}$ for all $\gamma \in \mathbb { C } ( \mu )$ and all $\tau \geq 0$ . The family varies continuously in τ : because π appears in the reference measure for all $\tau \geq 0 ,$ , the unbalanced solution interpolates between the semi-relaxed $( \tau \to 0 )$ and balanced $( \tau \to \infty )$ extremes. Larger τ enforces the target marginal more strongly, producing a better minimizer at the cost of a harder optimization. In the sequel, Proposition 2 describes three distinct regimes of τ .

## 4.2 The ETD Algorithm

We now specialize the framework to empirical measures and develop the practical algorithm. Represent the current distribution by N particles $\begin{array} { r } { \mu   = \frac { 1 } { N } \sum _ { i = 1 } ^ { N } \delta _ { x _ { i } } } \end{array}$ with uniform weights $a _ { i }   =   1 / \hat { N }$ . To solve $( \tau \mathrm { - E T D } )$ , we require a second empirical measure to transport toward. Unlike most OT-based inference methods (Agarwal et al., 2024; Bunne et al.,

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1. Entropic Transport Descent
1: for $t = 1 , \ldots , T _ { \perp }$ do
2: Sample $\{ y _ { j } \} _ { \underline { { j = 1 } } } ^ { M } \sim q ( \cdot \mid \{ x _ { i } \} )$
3: $b _ { j } \leftarrow \pi ( \widehat { y _ { j } } ) / { \textstyle \sum _ { k } \pi ( \widehat { y _ { k } } ) }$
4: $\begin{aligned} { \mathring { C } _ { i j } \leftarrow \overset { \infty } { c ( x _ { i } , y _ { j } ) } ; \widetilde { C } \leftarrow C / \operatorname { M E D I A N } ( C ) } \\ \end{aligned}$
5: $\gamma \leftarrow \operatorname { C O U P L E } ( C , a , b , \varepsilon , \tau )$ ▷ Prop. 2
6: $x _ { i } \leftarrow y _ { j } \sim \gamma _ { i } .$ ▷ Resample
7: end for
5
</div>

2022), ETD does not require samples from the

target—only pointwise evaluations of the unnormalized density π. Instead, we generate a set of M proposal positions $\{ y _ { j } \} _ { j = 1 } ^ { M }$ and assign them target weights $\vec { b _ { j } } \propto \pi ( y _ { j } ) ,   b \in \tilde { \Delta } ^ { M }$ . The proposals provide the support of the next iterate; the coupling determines how particles are redistributed onto this support.

Each ETD iteration then proceeds in three steps: propose candidate positions, couple particles to proposals via entropic OT, and update particles according to the coupling. We describe each in turn.

**Propose.** The framework is agnostic to the proposal mechanism—any method that produces candidate positions $\{ y _ { j } \} _ { j = 1 } ^ { M }$ 1 is compatible. However, proposals should cover regions of high target density near the current particles. A natural choice of sampling distribution $q ( y | x _ { i } )$ is a single Euler–Maruyama step of the OLE (1):

$$
y _ { i j } = x _ { i } + \alpha \mathop { \partial _ { { x } } } \operatorname { l o g } \pi ( x _ { i } ) + \sigma \xi _ { i j } , \quad \xi _ { i j } \sim \mathcal { N } ( 0 , I ) ,\tag{9}
$$

where α is a score step size and σ a noise scale. Optionally, a coupling momentum term can be included: $y _ { i j } = x _ { i } + \alpha \mathop { \partial _ { x } } \operatorname { l o g } \pi ( x _ { i } ) + \mu \mathop { d _ { i } } + \sigma \xi _ { i j } ,$ , where $\begin{array} { r } { \dot { d } _ { i } = \dot { \sum _ { j } } \gamma _ { i j } \dot { y } _ { j } - x _ { i } } \end{array}$ is the barycentric displacement from the previous iteration and $\mu \in [ 0 , 1 )$ is a momentum coefficient. The score biases proposals toward high-density regions; the noise provides exploration. If the score is unavailable, setting $\alpha = 0$ yields a random-walk proposal $y _ { i j } = x _ { i } + \sigma \xi _ { i j } ;$ the coupling is responsible for guiding particles via the target weights $b _ { j } \propto \pi ( y _ { j } )$ . Define the pooled proposal density as the mixture of per-particle proposal densities $\begin{array} { r } { q _ { \mu } ( y ) : = \frac { 1 } { N } \sum _ { i = 1 } ^ { N } q ( y \mid x _ { i } ) } \end{array}$

**Couple.** The discrete specialization of the τ -family (τ -ETD) yields a coupling $\Gamma \in \mathbb { R } _ { + } ^ { N \times M }$ between particles and proposals:

$$
\begin{array} { r l } { \underset { \Gamma \geq 0 ,   \Gamma \mathbf { 1 } _ { M } = a } { \mathrm { m i n i m i z e } } } & { \langle C , \Gamma \rangle + \varepsilon   \mathcal { D } [ \Gamma   |   a \otimes b ] + \tau   \mathcal { D } [ \nu _ { \Gamma }   |   b ] , } \end{array}\tag{τ-EOT}
$$

where $\nu _ { \Gamma } = \Gamma ^ { \top } \mathbf { 1 } _ { N }$ is the induced target marginal and $C _ { i j } = c ( x _ { i } , y _ { j } )$ is the cost matrix, normalized to unit median.

We consider two transport costs: the squared Euclidean distance and a diagonal Mahalanobis cost $c ( x , y )   =   \textstyle { \frac { 1 } { 2 } } ( x   -   y ) ^ { \top } \hat { \Sigma } ^ { - 1 } ( x   -   y )$ , where $\hat { \Sigma }   =   \mathrm { d i a g } ( \mathrm { V a r } _ { i } [ x _ { i } ] )$ is recomputed from the particle ensemble at each iteration. The Mahalanobis cost rescales coordinates by their ensemble spread, improving conditioning of the Gibbs kernel on anisotropic targets. For all three regimes, the optimal coupling has the Gibbs form $\Gamma _ { i j } ^ { \star } = u _ { i } K _ { i j } v _ { j }$ with $K _ { i j } = \exp ( - C _ { i j } / \varepsilon )$ . The regimes differ only in how the scaling vector v is determined (proof in Appendix B):

**Proposition 2** (Coupling Types). The optimal coupling of (τ -EOT) satisfies $\Gamma _ { i j } ^ { \star } = u _ { i } K _ { i j } v _ { j }$ with $u _ { i } = a _ { i } / ( K v )$ i and:

(i) **Semi-relaxed** $( \tau = 0 ) \colon v _ { j } = b _ { j }$

(ii) **Unbalanced** $( 0 < \tau < \infty ) { \colon \thinspace } v _ { j } = b _ { j } / ( K ^ { \top } u ) _ { j } ^ { \rho / ( 1 + \rho ) }$ with ρ := τ /ε (Algorithm 2).

(iii) **Balanced** $( \tau \to \infty ) \colon v _ { j } = b _ { j } / ( K ^ { \top } u ) _ { j } \; ( A l g o r i t h m \; 2 )$

The row-normalized coupling $\gamma _ { i j } : = \Gamma _ { i j } ^ { \star } / a _ { i }$ defines a conditional distribution over proposals for each particle i, denoted $\gamma _ { i \cdot } \in \Delta ^ { M }$

**Update.** Each particle samples its next position from the conditional coupling:

$$
x _ { i } ^ { \mathrm { n e w } } = y _ { j } \quad \mathrm { w i t h \quad p r o b a b i l i t y } \quad \gamma _ { i j } .\tag{10}
$$

This categorical update commits each particle to a single proposal, preserving diversity and maintaining mode fidelity on multimodal targets.

## 5 Theoretical Analysis

We analyze the stationary behavior of balanced ETD, the variant whose marginal constraint provides the strongest inter-particle coordination. We first characterize the stationary distribution of the balanced chain with standard target weights, diagnosing the source and structure of the bias. We then show the bias can be eliminated via importance-corrected weights. Unless stated, we assume $\alpha = 0$ balanced couplings $( \tau \to \infty )$ , and the population limit. Proofs are deferred to Appendix B.

Table 1: Summary of main results. For ETD, each column reports the best-performing variant; see Appendix C for the full description, parameters, and statistics. DAMV. dimension-averaged marginal variance (1.0 = exact recovery). Cov90. 90% marginal coverage against NUTS reference (nominal 0.9). NLL Best. datasets (of 9) on which the method achieves the lowest test NLL. TV. total variation of pairwise-distance histograms vs. MCMC reference.

|  | Variance C | ollapse (DAMV) | Covertype | BNN UCI | LJ-13 |
| --- | --- | --- | --- | --- | --- |
| Method | d=50 | d=200 | Cov90 ↑ | NLL best (/9) | TV ↓ |
| ETD (ours)† | 1.00 | 1.00 | 0.986 | 6 | 0.053 |
| SVGD | 0.16 | 0.11 | 0.323 | 3 | 0.39 |
| SGLD | 0.98 | 0.97 | 0.277 | 0 | 0.42 |
| AGF-SVGD | 3.92 | 3.97 | 0.201 | 0 | 0.39 |

**Stationary Distribution.** The case of balanced coupling enforces the target marginal exactly: $\begin{array} { r } { \int \gamma ( y | x )   \mu ( \mathrm { d } x )   =   \beta _ { \mu } ( y ) } \end{array}$ , where $\beta _ { \mu } ( y )   \propto   \pi ( y )   q _ { \mu } ( y )$ is the effective target marginal. After the categorical update, the aggregate law of the new ensemble is $\beta _ { \mu }$ regardless of ε—the marginal constraint fixes the output while ε controls only how individual particles are assigned within that output. Stationarity requires $\mu ^ { * } = \beta _ { \mu ^ { * } } ,$ yielding a self-consistency condition.

**Theorem 2** (Stationary Distribution). Consider score-free ETD $( \alpha = 0 )$ with balanced coupling $( \tau \to \infty ) ,$ , categorical update, and the population limit $\dot { M } , N \to \infty .$ A distribution $\mu ^ { * }$ is stationary for the mean-field dynamics if and only $\widetilde { i f } \mu ^ { * } ( y ) \propto \pi ( y ) \cdot [ \mu ^ { * } * G _ { \sigma ^ { 2 } } ] ( y )$ , where $G _ { \sigma ^ { 2 } }$ is the isotropic Gaussian kernel with bandwidth $\sigma ^ { 2 }$ . Moreover: (i) The stationary distribution is independent of the choice of transport cost $c ( x , y )$ and entropic regularization ε and (ii) For any target π with finite second moment and any $\sigma > 0 ,$ at least one such $\mu ^ { * }$ exists.

The ratio $\mu ^ { * } ( y ) / \pi ( y ) \propto [ \mu ^ { * } * G _ { \sigma ^ { 2 } } ] ( y )$ identifies the bias: the stationary distribution over-weights regions where $\mu ^ { * }$ has high density within an $O ( \sigma )$ -neighborhood, producing systematic overconcentration relative to π. The independence from c and ε is practically significant: these parameters affect the mixing rate of the finite- $\bar { N }$ chain but not the asymptotic target, which depends only on π and the proposal bandwidth $\sigma .$

**Bias Correction.** The bias in Theorem 2 arises because standard weights $b _ { j } \propto \pi ( y _ { j } )$ double-count the proposal density: proposals are already concentrated near high-density regions, and weighting by π reinforces this concentration. Dividing by $q _ { \mu }$ removes the redundancy.

**Theorem 3** (Debiasing ETD). Under the conditions of Theorem 2 and for any non-negative cost c and $\varepsilon > 0 ,$ , define the importance-corrected target weights $b _ { j } ^ { \mathrm { I C } } \propto \pi ( y _ { j } ^ { \; \circ } ) / q _ { \mu } ( \dot { y } _ { j } )$ . Then, (i) π is a stationary distribution of the resulting chain and (ii) if the cost is symmetric, $c ( x , y ) = c ( y , x )$ , the chain is π-reversible.

For the semi-relaxed coupling $( \tau = 0 )$ , where the conditional is a single-particle kernel, the bias admits a closed-form characterization $\pi _ { \varepsilon } ^ { * } ( x )   \propto   \pi ( x ) \cdot [ \pi * G _ { \varepsilon _ { \mathrm { e f f } } } ] ( x )$ and can be eliminated via a complementary Metropolis–Hastings step with acceptance ratio $\alpha _ { \mathrm { M H } } ( x , y ) = \operatorname* { m i n } ( 1 , Z ( x ) / Z ( y ) )$ where $Z ( x )$ is precomputed during the coupling step (Appendix B, Eq. 26).

## 6 Experiments

**Baselines.** We compare ETD against SVGD (Liu and Wang, 2016), SGLD (Welling and Teh, 2011), and annealed gradient-free SVGD (AGF-SVGD) (Han and Liu, 2018). SVGD follows the standard (Liu and Wang, 2016) implementation using an RBF kernel, the median heuristic, and the AdaGrad optimizer. For SGLD we use the parallel version that runs N independent chains with a decaying step size and takes the final states as the particle approximation. Since ETD can operate in score-free mode, we also include AGF-SVGD as a score-free baseline that replaces the score function with importance-weighted kernel density surrogates.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">†Best ETD variant per benchmark: DAMV d=50. ETD-BAL-Euc (IS), score-guided; DAMV d=200. ETD-BAL-Mom (IS), score-guided; Covertype. ETD-SR-Maha, score-guided; BNN. ETD-BAL-Mom, score-free; LJ-13. ETD-SR-Maha, score-guided.</span></small>

We evaluate ETD on a diverse set of synthetic and real-data benchmarks to assess distributional accuracy, mode coverage, variance preservation, and scalability. For a fair comparison, we tune all ETD variants and baselines with Optuna under the same benchmark-specific objective. Tuning objectives, hyperparameters, implementation details, and results are provided in Appendix C.

**Variance Collapse.** Variance collapse is a well-documented failure mode of deterministic particle methods such as SVGD, where particle approximations underestimate the target variance in high dimensions. To isolate this effect, we use the isotropic Gaussian target $\mathcal { N } ( \bar { 0 } , I _ { d } )$ with particles initialized from $\mathcal { N } ( 2 \cdot \mathbf { 1 } _ { d } , 4 I _ { d } )$ , requiring methods to correct the mean as well as recover the target spread. All methods use $N   =   5 0$ particles and are tuned at $d   =   5 0$ before being evaluated at $\bar { d } \in \{ 1 0 , 2 0 , 5 0 , 1 0 0 , 2 0 0 \}$ We measure the dimension-averaged marginal variance (DAMV); for this experiment, $\mathrm { D A M V } \stackrel { \cdot } { = } 1 . 0$ corresponds to exact variance recovery.

SVGD collapses rapidly as dimension increases, from $\mathrm { D A M V } = 0 . 4 1 5$ at $d = 1 0$ to $\mathrm { D A M V } = 0 . 1 1 0$ at $d = 200.  AGF-SVGD$ fails in the opposite direction, inflating variance by roughly 4× across all dimensions. SGLD maintains stable variance throughout, as expected from a Langevin sampler. The best score-guided ETD variants achieve near-perfect variance recovery at all dimensions, matching or improving on SGLD while avoiding the collapse observed in SVGD. Score-free ETD variants maintain accurate variance recovery through $d = 1 0 0$ and degrade only at $d = 2 0 0$ . Per-dimensional results are shown in Table 6.

**2D Energy Functions.** We use the four two-dimensional energy-function targets adapted from Rezende and Mohamed $(2015)  —  U_{1}$ (ring with bumps), $U _ { 2 }$ (sinusoidal banana), $U _ { 3 }$ (parallel sinusoidal modes), and $U _ { 4 }$ (sigmoid-offset modes)—to evaluate how well each method captures complex low-dimensional structure. We additionally include an 8-mode ring Gaussian mixture as a modecoverage stress test. Unlike the other benchmarks, methods are tuned per-target with 50 Optuna trials. We evaluate using energy distance against 10K ground-truth samples, averaged over 5 seeds.

On $U _ { 1 }$ and the ring GMM, many ETD variants achieve excellent distributional coverage $( | E _ { \mathrm { d i s t } } | <$ 0.05). On the harder multimodal targets $U _ { 2 } { - } U _ { 4 }$ , importance sampling correction becomes critical: the top-performing ETD methods consistently use IS correction, and unbalanced coupling achieves the best (or tied-for-best) energy distance on most targets. SVGD performs poorly on the multimodal targets $( U _ { \mathrm { 2 } } { - } U _ { \mathrm { 4 } } )$ , exhibiting severe mode collapse. Figure 1 illustrates this on $U _ { 3 } 1$ —the best ETD variant captures both sinusoidal modes, while SVGD and AGF-SVGD fail to recover the full target structure. Per-target results are provided in Table 8.

**Bayesian Logistic Regression.** We evaluate ETD on standard Bayesian logistic regression (BLR) with a Gaussian prior and Gamma hyperprior. We test on two real-data benchmarks: German Credit $( d = 2 6 )$ and Covertype $( d = 5 6 )$ . For all BLR experiments, ETD and baselines are tuned with Optuna before final evaluation. German Credit uses a 90/10 train/test split, while Covertype uses 70/10/20 train/validation/test with validation-based tuning. All methods use $N = 1 0 0$ particles; we evaluate over 20 random splits and report predictive negative log-likelihood (NLL) and classification accuracy. For Covertype, we also report posterior diagnostics including energy distance and 90% marginal coverage against a 20K-sample No U-Turn Sampler (NUTS) reference posterior.

German Credit. German Credit is a small, well-conditioned dataset, and the best ETD variants and all baselines (except AGF-SVGD) converge to essentially the same predictive performance—within 0.001 NLL of each other, with no statistically significant differences. Accuracy shows a similar pattern, clustering around 77–78%. This saturation is expected at $d = 2 6$ with $n = 9 0 0 ;$ the posterior is sufficiently simple that all methods recover it. German Credit thus serves as a sanity check, confirming that ETD recovers the correct posterior relative to NUTS. Results are shown in Table 10.

Covertype. This dataset presents a substantially harder inference problem with approximately $n =$ 407K training samples, $d = 5 6$ parameters (after adding a bias term and log-precision parameters), and minibatch likelihood evaluation. We use 20 random 70/10/20 train/validation/test splits. In terms of NLL, the best ETD variants and baselines perform comparably (0.514–0.515): SVGD $( \mathrm { N L L } = 0 . 5 1 4 4 )$ and SGLD $( \mathrm { N L L } = 0 . 5 1 4 5 )$ achieve the lowest point estimates, and the best ETD variant $\mathrm { ( N L L = 0 . 5 1 4 7 ) }$ is within 0.001 of both. However, posterior diagnostics reveal that SVGD, SGLD, and AGF-SVGD all exhibit severe under-coverage. Both SVGD and SGLD have low marginal coverage relative to the NUTS reference, while the best score-guided ETD-SR variants achieve much higher coverage (0.97–0.99) with only a negligible NLL gap. Results are shown in Table 12.

**Bayesian Neural Networks.** We evaluate ETD on the standard UCI BNN regression benchmark commonly used in prior work on Bayesian neural networks and particle-based variational inference. We use a one-hidden-layer network with 50 ReLU units and place a Gamma(1, 0.01) prior on both the noise precision and weight precision. All baselines and ETD variants are tuned on Boston Housing using Optuna and then applied to all 9 datasets without per-dataset retuning. We use $N = 1 0 0$ particles and run each method for 2000 iterations. Results are averaged over 20 random 90/10 train/test splits for all datasets except Protein, which uses 5 splits.

Tables 14 and 15 report test NLL and RMSE for the baselines and selected ETD variants. ETD achieves lower NLL than SVGD on 6 of 9 datasets, lower NLL than SGLD on 8 of 9, and lower NLL than AGF-SVGD on all 9. The dominant variant is score-free ETD-BAL with Euclidean cost and momentum, which outperforms the score-guided ETD variants on 6 of 9 datasets without importance sampling correction. Some score-guided variants suffer from instabilities on higher-dimensional BNN posteriors. These results demonstrate that ETD can match score-guided particle methods while operating in score-free mode, and substantially outperforms the score-free AGF-SVGD baseline.

**Molecular Boltzmann Distributions.** We further evaluate ETD on two physics-inspired Boltzmann sampling benchmarks—Double-Well-4 (DW-4, d = 8) and Lennard-Jones 13 (LJ-13, d = 39)— introduced by Köhler et al. (2020) and commonly used in equivariant flow and generative modeling literature. For both tasks, we tune all methods using the same objective: total variation (TV) distance between the pairwise-distance histogram and the MCMC reference distribution. We use $N = 1 0 0$ particles with 2000 iterations for DW-4 and 5000 for LJ-13; metrics are averaged over 20 seeds.

Tables 17 and 19 report results for both tasks. On DW-4, ETD is competitive with SGLD and clearly improves over SVGD and AGF-SVGD, although some ETD variants exhibit occasional highenergy outlier seeds and are excluded from the results. On LJ-13, ETD shows substantially stronger performance: the best variants achieve TV ≈ 0.053 against the MCMC reference, compared with 0.39–0.42 for SVGD, SGLD, and AGF-SVGD. All three baselines produce numerically divergent energies on all 20 seeds, making ETD the only method that yields physically meaningful samples on this target. These results demonstrate that ETD’s transport coupling is especially effective on higher-dimensional structured targets.

## 7 Discussion and Conclusion

We introduced entropic transport descent, a family of particle-based variational inference algorithms in which inter-particle interactions are mediated by entropic optimal transport. The framework is derived from the JKO proximal scheme by lifting to couplings and relaxing via the KL chain rule, yielding a single-parameter family of EOT problems solvable by the Sinkhorn algorithm. The balanced variant admits an exact characterization of its stationary distribution (Theorem 2), with the notable property that the bias depends only on the proposal bandwidth σ and is independent of both the transport cost and the entropic regularization ε. Importance-corrected target weights eliminate this bias entirely (Theorem 3), making π exactly stationary without requiring a Metropolis correction step. Experiments confirm that ETD matches or outperforms SVGD, SGLD, and AGF-SVGD across a range of benchmarks, with the largest gains on multimodal targets and in high-dimensional settings where kernel-based repulsion breaks down.

**Limitations.** ETD’s per-iteration cost is O(NML) for L Sinkhorn iterations, compared with $O ( N ^ { 2 } )$ for SVGD and $O ( N )$ for SGLD; the balanced coupling in particular requires iterating to convergence. More fundamentally, while our experiments demonstrate better dimensional scaling than SVGD, the quadratic transport cost $\begin{array} { r } { c ( x , y ) = \frac { 1 } { 2 } \| x - y \| ^ { 2 } } \end{array}$ concentrates the Gibbs kernel $\exp ( - c / \varepsilon )$ as dimension grows, eventually rendering the coupling uninformative—a manifestation of the curse of dimensionality shared by all methods that rely on Euclidean distances in ambient space.

**Future Work.** The ETD framework admits any non-negative transport cost, and the balanced stationary distribution is cost-independent (Theorem 2), so the choice of cost affects only the mixing rate, not the asymptotic target. This separation opens a principled avenue for future work: designing transport costs and proposal distributions that preserve informative coupling structure in high dimensions—for example, costs derived from local geometry of the target (Riemannian metrics, Fisher information), sliced or projected formulations, or learned cost functions. Investigating the interplay between cost design and the proposal mechanism may yield algorithms that scale to the high-dimensional problems encountered in modern Bayesian deep learning and scientific simulation.

## References

Medha Agarwal, Zaid Harchaoui, Garrett Mulcahy, and Soumik Pal. Iterated Schrödinger bridge approximation to Wasserstein gradient flows. arXiv preprint arXiv:2406.10823, 2024.

Tara Akhound-Sadegh, Jarrid Rector-Brooks, Avishek Joey Bose, Sarthak Mittal, Pablo Lemos, Cheng-Hao Liu, Marcin Sendera, Siamak Ravanbakhsh, Gauthier Gidel, Yoshua Bengio, et al. Iterated denoising energy matching for sampling from boltzmann densities. arXiv preprint arXiv:2402.06121, 2024.

David Alvarez-Melis, Yair Schiff, and Youssef Mroueh. Optimizing functionals on the space of probabilities with input convex neural networks. Transactions on Machine Learning Research (TMLR), 2022. arXiv:2106.00774.

Luca Ambrogioni, Umut Güçlü, and Marcel A. J. van Gerven. Wasserstein variational gradient descent. arXiv preprint arXiv:1811.02827, 2018.

David M. Blei, Alp Kucukelbir, and Jon D. McAuliffe. Variational inference: A review for statisticians. Journal of the American Statistical Association, 112(518):859–877, 2017.

Clément Bonet, Théo Uscidda, Adam David, Pierre-Cyril Aubin-Frankowski, and Anna Korba. Mirror and preconditioned gradient descent in Wasserstein space. In Advances in Neural Information Processing Systems (NeurIPS), volume 37, 2024.

Charlotte Bunne, Laetitia Meng-Papaxanthos, Andreas Krause, and Marco Cuturi. Proximal optimal transport modeling of population dynamics. In International Conference on Machine Learning (ICML), 2022. arXiv:2106.06345.

Guillaume Carlier, Vincent Duval, Gabriel Peyré, and Bernhard Schmitzer. Convergence of entropic schemes for optimal transport and gradient flows. SIAM Journal on Mathematical Analysis, 49(2):1385–1418, 2017.

Sinho Chewi, Thibaut Le Gouic, Chen Lu, Tyler Maunu, and Philippe Rigollet. SVGD as a kernelized Wasserstein gradient flow of the chi-squared divergence. In Advances in Neural Information Processing Systems (NeurIPS), volume 33, 2020. arXiv:2006.02509.

Lénaïc Chizat, Gabriel Peyré, Bernhard Schmitzer, and François-Xavier Vialard. Scaling algorithms for unbalanced transport problems. Mathematics of Computation, 87(314):2563–2609, 2018. arXiv:1607.05816.

Katy Craig and Andrea L. Bertozzi. A blob method for the aggregation equation. Mathematics of Computation, 85(300):1681–1717, 2016. arXiv:1405.6424.

Katy Craig, Karthik Elamvazhuthi, Matt Haberland, and Olga Turanova. A blob method for inhomogeneous diffusion with applications to multi-agent control and sampling. Mathematics of Computation, 2023. arXiv:2202.12927.

Marco Cuturi. Sinkhorn distances: Lightspeed computation of optimal transport. Advances in Neural Information Processing Systems, 26, 2013.

Francesco D’Angelo and Vincent Fortuin. Annealed Stein variational gradient descent. In Advances in Approximate Bayesian Inference, 2021.

Valentin De Bortoli, James Thornton, Jeremy Heng, and Arnaud Doucet. Diffusion Schrödinger bridge with applications to score-based generative modeling. In Advances in Neural Information Processing Systems (NeurIPS), volume 34, 2021. arXiv:2106.01357.

Tarek A. El Moselhy and Youssef M. Marzouk. Bayesian inference with optimal maps. Journal of Computational Physics, 231(23):7815–7850, 2012. arXiv:1109.1516.

Jiaojiao Fan, Shu Zhang, Amirhossein Taghvaei, and Yongxin Chen. Variational Wasserstein gradient flow. In International Conference on Machine Learning (ICML), 2022. arXiv:2112.02424.

Jean Feydy, Thibault Séjourné, François-Xavier Vialard, Shun ichi Amari, Alain Trouvé, and Gabriel Peyré. Interpolating between optimal transport and MMD using Sinkhorn divergences. In International Conference on Artificial Intelligence and Statistics (AISTATS), 2019. arXiv:1810.08278.

Andrew Gelman, John B. Carlin, Hal S. Stern, and Donald B. Rubin. Bayesian data analysis. Chapman and Hall, 1995.

Aude Genevay, Gabriel Peyré, and Marco Cuturi. Learning generative models with Sinkhorn divergences. In International Conference on Artificial Intelligence and Statistics (AISTATS), 2018. arXiv:1706.00292.

Jun Han and Qiang Liu. Stein variational gradient descent without gradient. In International Conference on Machine Learning, pages 1900–1908. PMLR, 2018.

Mathis Hardion and Hugo Lavenant. Gradient flows of potential energies in the geometry of sinkhorn divergences. arXiv preprint arXiv:2511.14278, 2025.

Richard Jordan, David Kinderlehrer, and Felix Otto. The variational formulation of the Fokker–Planck equation. Journal on Mathematical Analysis, 29(1):1–17, 1998.

Diederik Kingma, Tim Salimans, Ben Poole, and Jonathan Ho. Variational diffusion models. In Advances in Neural Information Processing Systems, volume 34, pages 21696–21707, 2021.

Jonas Köhler, Leon Klein, and Frank Noé. Equivariant flows: exact likelihood generative learning for symmetric densities. In International conference on machine learning, pages 5361–5370. PMLR, 2020.

Marc Lambert, Sinho Chewi, Francis Bach, Silvère Bonnabel, and Philippe Rigollet. Variational inference via Wasserstein gradient flows. In Advances in Neural Information Processing Systems (NeurIPS), volume 35, 2022. arXiv:2205.15902.

Lingxiao Li, Qiang Liu, Anna Korba, Mikhail Yurochkin, and Justin Solomon. Sampling with mollified interaction energy descent. In International Conference on Learning Representations (ICLR), 2023. arXiv:2210.13400.

Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow matching for generative modeling. In International Conference on Learning Representations (ICLR), 2023. arXiv:2210.02747.

Chang Liu, Jingwei Zhuo, Pengyu Cheng, Ruiyi Zhang, and Jun Zhu. Understanding and accelerating particlebased variational inference. In International Conference on Machine Learning (ICML), 2019.

Qiang Liu and Dilin Wang. Stein variational gradient descent: A general purpose Bayesian inference algorithm. In Advances in Neural Information Processing Systems (NeurIPS), volume 29, 2016.

Petr Mokrov, Alexander Korotin, Lingxiao Li, Aude Genevay, Justin Solomon, and Evgeny Burnaev. Large-scale Wasserstein gradient flows. In Advances in Neural Information Processing Systems (NeurIPS), volume 34, 2021. arXiv:2106.00736.

Vincent Pacelli, Akash Ratheesh, and Evangelos A. Theodorou. Sampling-based control via entropy-regularized optimal transport. arXiv preprint arXiv:2605.02147, 2026.

Gabriel Peyré. Entropic approximation of Wasserstein gradient flows. SIAM Journal on Imaging Sciences, 8(4): 2323–2351, 2015.

Gabriel Peyré and Marco Cuturi. Computational optimal transport. Foundations and Trends in Machine Learning, 11(5–6):355–607, 2019. arXiv:1803.00567.

Danilo Rezende and Shakir Mohamed. Variational inference with normalizing flows. In International Conference on Machine Learning, pages 1530–1538. PMLR, 2015.

Bernhard Schmitzer. Stabilized sparse scaling algorithms for entropy regularized transport problems. Journal on Scientific Computing, 41(3):A1443–A1481, 2019.

Thibault Séjourné, François-Xavier Vialard, and Gabriel Peyré. Unbalanced optimal transport, from theory to numerics. Handbook of Numerical Analysis, 24:407–471, 2023. arXiv:2211.08775.

Alessio Spantini, Daniele Bigoni, and Youssef Marzouk. Inference via low-dimensional couplings. Journal of Machine Learning Research, 19(66):1–71, 2018. arXiv:1703.06131.

Alexander Tong, Nikolay Malkin, Kilian Fatras, Lazar Atanackovic, Yanlei Zhang, Guillaume Huguet, Guy Wolf, and Yoshua Bengio. Improving and generalizing flow-based generative models with minibatch optimal transport. Transactions on Machine Learning Research (TMLR), 2024. arXiv:2302.00482.

Francisco Vargas, Shreyas Padhy, Denis Blessing, and Nikolas Nüsken. Transport meets variational inference: Controlled Monte Carlo diffusions. In International Conference on Learning Representations (ICLR), 2024. arXiv:2307.01050.

Udo Von Toussaint. Bayesian inference in physics. Reviews of Modern Physics, 83(3):943–999, 2011.

Max Welling and Yee Whye Teh. Bayesian learning via stochastic gradient Langevin dynamics. In International Conference on Machine Learning, pages 681–688, 2011.

Jingwei Zhuo, Chang Liu, Jiaxin Shi, Jun Zhu, Ning Chen, and Bo Zhang. Message passing Stein variational gradient descent. In International Conference on Machine Learning, pages 6018–6027. PMLR, 2018.

## A Background on Optimal Transport

**Optimal Transport.** Given a transport cost function $c : \mathbb { R } ^ { n } \times \mathbb { R } ^ { n } \stackrel { - } { \rightarrow } \mathbb { R } _ { \geq 0 }$ , the optimal transport (OT) cost is:

$$
\mathcal { T } _ { c } [ \mu , \nu ] : = \operatorname* { i n f } _ { \gamma \in \mathfrak { C } [ \mu , \nu ] } \: \int c ( x , y )   \mathrm { d } \gamma ( x , y ) .\tag{OT}
$$

The 2-Wasserstein distance is defined as $\mathcal { W } _ { 2 } [ \mu , \nu ] : =$ $\sqrt { \mathbb { T } _ { c } [ \mu , \nu ] }$ with the cost $\begin{array} { r } { c ( x , y ) = \frac { 1 } { 2 } \| x - y \| ^ { 2 } } \end{array}$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2. Sinkhorn Algorithm
Require: $C , a \in \Delta ^ { N } , b \in \Delta ^ { M } , \varepsilon , \delta$
$\bar { K } _ { i j } \leftarrow \operatorname { e x p } ( - C _ { i j } / \varepsilon )$
$u \gets \mathbf { 1 } _ { N } , v \gets \dot { \mathbf { 1 } _ { M } }$
repeat
$u \gets a \oslash ( K v )$
$v \leftarrow b \oslash ( K ^ { \top } u )$
until $\| \Gamma \mathbf { 1 } _ { M } \overset { \cdot } { - } a \| _ { 1 } \overset { \cdot } { &lt; } \delta$
return $\Gamma _ { i j } ^ { \star } = u _ { i } K _ { i j } v _ { j }$
</div>

**Entropic Optimal Transport.** Even in the discrete setting, solving (OT) exactly costs $O ( N ^ { 3 } \log N )$ Entropic regularization (Cuturi, 2013) introduces a

strictly convex penalty that yields efficient algorithms and smooth dependence on the inputs:

$$
\mathcal { T } _ { c } ^ { \varepsilon } [ \mu , \nu ] : = \operatorname* { i n f } _ { \gamma \in \Gamma ( \mu , \nu ) } \: \int c ( x , y ) \operatorname { d }   \gamma ( x , y ) \: + \: \varepsilon   \mathcal { D } [ \gamma   |   \mu \otimes \nu ] ,\tag{EOT}
$$

where $\mu \otimes \nu$ is the product measure and $\varepsilon > 0$ controls the regularization strength. The KL term penalizes deviation from independence, encouraging smooth transport plans. $\mathrm { A s } \; \varepsilon \rightarrow 0 , \Im _ { c } ^ { \varepsilon }$ recovers $\mathfrak { T } _ { c } ; \mathrm { f o r } \: \varepsilon > 0 ,$ , the unique optimum has the Gibbs form

$$
\frac { \mathrm { d } \gamma ^ { \star } } { \mathrm { d } ( \mu \otimes \nu ) } ( x , y ) = \exp \biggl ( \frac { f ( x ) + g ( y ) - c ( x , y ) } { \varepsilon } \biggr )   ,\tag{11}
$$

where the dual potentials $f , g$ are determined by the marginal constraints (the normalization is absorbed into the potentials).

**Discrete Measures.** When $\begin{array} { r } { \mu = \sum _ { i = 1 } ^ { N } a _ { i } \delta _ { x _ { i } } } \end{array}$ and $\begin{array} { r } { \nu = \sum _ { j = 1 } ^ { M } b _ { j } \delta _ { y _ { j } } } \end{array}$ with weights $a \in \Delta ^ { N } , b \in \Delta ^ { M }$ the coupling is an N-by-M matrix Γ and (EOT) reduces to

$$
\mathcal { T } _ { c } ^ { \varepsilon } ( a , b ) = \operatorname* { i n f } _ { \Gamma \in \mathfrak { C } [ a , b ] }   \langle C , \Gamma \rangle + \varepsilon   \mathcal { D } [ \Gamma   |   a \otimes b ] ,\tag{12}
$$

where, with some notational abuse, $C _ { i j } = c ( x _ { i } , y _ { j } )$ is the cost matrix, $( a \otimes b ) _ { i j }   =   a _ { i } b _ { j }$ , and the coupling polytope is $\mathcal { C } [ a , b ]   =   \{ \Gamma   \geq   \overset { \cdot } { 0 }   \mid   \Gamma \mathbf { 1 } _ { M }   \overset { \cdot } { = }   a ,   \Gamma ^ { \top } \mathbf { 1 } _ { N }   =   b \}$ . The optimum has the form $\Gamma _ { i j } ^ { \star } = u _ { i } K _ { i j } v _ { j }$ , where $K _ { i j } = \operatorname { e x p } ( - C _ { i j } / \varepsilon )$ is the Gibbs kernel and the scaling vectors $( u , v )$ are determined by the marginal constraints. They are computed by the Sinkhorn algorithm (Algorithm 2), which alternately projects onto the row and column marginal constraints and converges linearly with O(NM) cost per iteration (Cuturi, 2013).

## B Proofs of Theoretical Statements

**Proposition 1** (Chain Rule for Couplings). Let $\gamma \in \mathbb { C } ( \mu )$ and denote its induced target marginal $\nu _ { \gamma } ( \bar { \cdot ) } = \gamma ( \mathbb { R } ^ { n } \times \cdot )$ . Then, $\mathit { f o r } \: \pi \in \bar { \mathcal { P } ( \mathbb { R } ^ { n } ) }$

$$
\mathcal { D } [ \gamma   |   \mu \otimes \pi ] \; = \; \mathcal { D } [ \gamma   |   \mu \otimes \nu _ { \gamma } ] \; + \; \mathcal { D } [ \nu _ { \gamma }   |   \pi ] .\tag{6}
$$

Proof. Expand the left-hand side using $\mathrm { d } ( \mu \otimes \pi ) = \mathrm { d } ( \mu \otimes \nu _ { \gamma } ) \cdot \mathrm { d } \nu _ { \gamma } / \mathrm { d } \tau$ π :

$$
\begin{aligned} { \mathcal { D } [ \gamma \thinspace \vert \thinspace \mu \otimes \pi ] } & { { } = \int \operatorname { l o g } \frac { \operatorname { d } \gamma } { \operatorname { d } ( \mu \otimes \pi ) } \operatorname { d } \gamma = \int \operatorname { l o g } \frac { \operatorname { d } \gamma } { \operatorname { d } ( \mu \otimes \nu _ { \gamma } ) } \operatorname { d } \gamma + \int \operatorname { l o g } \frac { \operatorname { d } \nu _ { \gamma } } { \operatorname { d } \pi } ( y ) \operatorname { d } \gamma ( x , y ) } \\ { } & { { } = \mathcal { D } [ \gamma \thinspace \vert \thinspace \mu \otimes \nu _ { \gamma } ] + \mathcal { D } [ \nu _ { \gamma } \thinspace \vert \thinspace \pi ] , } \\ \end{aligned}
$$

where the last equality follows from,

$$
\int \log \frac{\mathrm{d} \nu_{\gamma}}{\mathrm{d} \pi}(y)   \mathrm{d} \gamma(x, y) = \int \log \frac{\mathrm{d} \nu_{\gamma}}{\mathrm{d} \pi}(y)   \mathrm{d} \nu_{\gamma}(y),\tag{13}
$$

by marginalization.

**Theorem 1** (ETD Objective). The optimization problem

$$
\operatornamewithlimits { m i n i m i z e } _ { \gamma \in \mathfrak { C } ( \mu ) } \quad \int c   \mathrm { d } \gamma \; + \; \varepsilon   \mathcal { D } [ \gamma   |   \mu \otimes \pi ]\tag{ETD}
$$

is an upper bound on the lifted problem (5) in the following sense: for any $\gamma \in \mathbb { C } ( \mu )$

$$
\mathcal { D } [ \nu _ { \gamma }   |   \pi ] + \frac { 1 } { \varepsilon } \int c   \mathrm { d } \gamma \; \leq \; \frac { 1 } { \varepsilon } \left( \int c   \mathrm { d } \gamma + \varepsilon   \mathcal { D } [ \gamma   |   \mu \otimes \pi ] \right) ,\tag{7}
$$

with equality if and only $\mathit { i f }   \gamma = \mu \otimes \nu _ { \gamma } \: ( i . e .$ , the coupling is independent). In particular:

(i) The gap between (5) and (ETD) at their respective minimizers is bounded by the mutual information $I ( \boldsymbol { \gamma } ^ { \star } )$ of the (ETD)-optimal coupling.

(ii) As $\varepsilon \to \infty ,   \gamma ^ { \star }$ approaches independence $( I ( \gamma ^ { \star } ) \to 0 )$ and the bound becomes tight.

(iii) Problem (ETD) is an instance of semi-relaxed entropic optimal transport: the source marginal µ is constrained while the target π enters as the reference measure in the KL regularizer.

Proof. Inequality (7) follows from Proposition 1 and $I ( \gamma ) \geq 0$ . Equality holds when $I ( \gamma ) = 0$ , i.e., $\gamma = \mu \otimes \nu _ { \gamma }$ Claim (i) follows by evaluating the gap at the respective optima. For (ii), as $\varepsilon \to \infty$ the KL term dominates the transport cost in (ETD), driving $\gamma ^ { \star }$ toward the minimizer of $\mathcal { D } [ \gamma   |   \mu \otimes \pi ]$ over $\mathcal { C } ( \mu )$ , which is the product measure $\mu \otimes \pi$ (achieving $I = 0 )$ . Claim (iii) follows from the structure of (ETD): only the source marginal is constrained $( \gamma \in \mathfrak { C } ( \mu ) )$ , and π appears solely in the reference measure $\mu \otimes \pi$ □

**Proposition 2** (Coupling Types). The optimal coupling of (τ -EOT) satisfies $\Gamma _ { i j } ^ { \star } = u _ { i } K _ { i j } v _ { j }$ with $u _ { i } = a _ { i } / ( K v ) ,$ i and:

(i) **Semi-relaxed** $( \tau = 0 ) \colon v _ { j } = b _ { j }$

(ii) **Unbalanced** $( 0 < \tau < \infty ) \colon v _ { j } = b _ { j } / ( K ^ { \top } u ) _ { j } ^ { \rho / ( 1 + \rho ) } \; \mathit { w i t h } \; \rho : = \tau / \varepsilon \; ( \mathit { A l g o r i t h m 2 } ) .$

(iii) **Balanced** $( \tau \to \infty ) \colon v _ { j } = b _ { j } / ( K ^ { \top } u ) _ { j }$ (Algorithm 2).

Proof of Proposition 2. The Lagrangian for (τ -EOT) with row-marginal constraint enforced by multipliers $f _ { i }$ is

$$
L = \langle C , \Gamma \rangle + \varepsilon \sum _ { i j } \Gamma _ { i j } \operatorname { l o g } \frac { \Gamma _ { i j } } { a _ { i } b _ { j } } + \tau \sum _ { j } \nu _ { j } \operatorname { l o g } \frac { \nu _ { j } } { b _ { j } } - \sum _ { i } f _ { i } \Bigl ( \sum _ { j } \Gamma _ { i j } - a _ { i } \Bigr ) ,
$$

where $\begin{array} { r } { \nu _ { j } = \sum _ { i } \Gamma _ { i j } } \end{array}$ . Setting $\partial L / \partial \Gamma _ { i j } = 0$ and solving for $\Gamma _ { i j }$ gives the Gibbs form $\Gamma _ { i j } = u _ { i }   K _ { i j }   v _ { j }$ where $\dot { K } _ { i j } = \dot { \exp } ( - C _ { i j } / \varepsilon ) , u _ { i }$ absorbs the multiplier $f _ { i }$ and the $a _ { i }$ dependence, and

$$
v _ { j } \; \propto \; b _ { j } \cdot \big ( \nu _ { j } / b _ { j } \big ) ^ { - \rho } , \qquad \rho = \tau / \varepsilon .\tag{14}
$$

The row-marginal constraint $\begin{array} { r } { \sum _ { j } \Gamma _ { i j } = a _ { i } } \end{array}$ determines $u _ { i } = a _ { i } / ( K v )$ i. Substituting $\begin{array} { r l } { \nu _ { j } = \sum _ { i } \Gamma _ { i j } = } & { { } } \end{array}$ $( K ^ { \top } u ) _ { j }   v _ { j }$ into (14) and collecting powers of $v _ { j } \colon$

$$
v _ { j } = b _ { j } \left/ \left( K ^ { \top } u \right) _ { j } ^ { \rho / ( 1 + \rho ) } \right. .\tag{15}
$$

The three regimes follow by specializing $\rho ;$

**(i)** Semi-relaxed $( \tau = 0 , \rho = 0 )$ . The exponent vanishes, so $v _ { j } = b _ { j }$ independent of u. No iteration is needed.

**(ii)** Unbalanced $( 0 < \tau < \infty , 0 < \rho < \infty )$ . Equation (15) couples v to u through $K ^ { \top } u$ . The pair $( u , v )$ is determined by the fixed-point iteration $u _ { i } \leftarrow a _ { i } / ( K v ) _ { i } , v _ { j } \leftarrow b _ { j } / ( K ^ { \top } u ) _ { j } ^ { \rho / ( 1 + \rho ) }$ , which converges linearly.

**(iii)** Balanced $( \tau \to \infty , \rho \to \infty )$ . The exponent $\rho / ( 1 + \rho ) \rightarrow 1$ , giving $v _ { j }   =   b _ { j } / ( K ^ { \top } u ) _ { j } \mathrm { {  —  } t h e }$ standard Sinkhorn iteration, which enforces both marginals exactly. □

**Theorem 2** (Stationary Distribution). Consider score-free ETD $( \alpha = 0 )$ with balanced coupling $( \tau \to \infty ) ,$ , categorical update, and the population limit $\dot { M } , N \to \infty .$ A distribution $\mu ^ { * }$ is stationary for the mean-field dynamics if and only $\widetilde { i f } \mu ^ { * } ( y ) \propto \pi ( y ) \cdot [ \mu ^ { * } * G _ { \sigma ^ { 2 } } ] ( y )$ , where $G _ { \sigma ^ { 2 } }$ is the isotropic Gaussian kernel with bandwidth $\sigma ^ { 2 }$ . Moreover: (i) The stationary distribution is independent of the choice of transport cost $c ( x , y )$ and entropic regularization ε and (ii) For any target π with finite second moment and any $\sigma > 0 ,$ at least one such $\mu ^ { * }$ exists.

Proof. We establish the three claims—characterization, independence, and existence—in turn.

**Stationarity characterization.** In the population limit $( M \to \infty )$ , the pooled proposals from particles distributed as $\mu$ have aggregate density

$$
q _ { \mu } ( y ) \; = \; \int q ( y \mid x )   \mu ( x )   d x \; = \; \int \mathbb { N } ( y ;   x ,   \sigma ^ { 2 } I )   \mu ( x )   d x \; = \; [ \mu * G _ { \sigma ^ { 2 } } ] ( y ) ,\tag{16}
$$

where $q ( y \mid x ) = \mathcal { N } ( y ;   x ,   \sigma ^ { 2 } I )$ is the score-free proposal kernel.

With standard target weights $b ( y ) \propto \pi ( y )$ , the effective target marginal of the coupling is

$$
\beta _ { \mu } ( y ) \; \propto \; \pi ( y )   q _ { \mu } ( y ) \; = \; \pi ( y )   [ \mu * G _ { \sigma ^ { 2 } } ] ( y ) .\tag{17}
$$

This is the product of two sources of information: the target density π enters through the weights, and the proposal density $q _ { \mu }$ enters through the support of the pooled proposals.

The balanced coupling $\gamma \in \mathcal { C } [ \mu , \beta _ { \mu } ]$ enforces both marginals exactly. In particular, the target marginal constraint gives, for any Borel set $A$

$$
\int \gamma ( A \mid x )   \mu ( d x ) \; = \; \beta _ { \mu } ( A ) .\tag{18}
$$

Under the categorical update, each particle $x _ { i }$ is replaced by a sample from $\gamma ( \cdot \mid x _ { i } )$ . In the mean-field limit $( N \to \infty )$ , the law of the updated ensemble is therefore

$$
\mu ^ { \mathrm { n e w } } ( A ) \; = \; \int \gamma ( A \mid x )   \mu ( d x ) \; = \; \beta _ { \mu } ( A ) .
$$

That is, the aggregate output law after one ETD step is exactly $\beta _ { \mu } ,$ , regardless of how individual particles are assigned.

The stationarity condition in Theorem 2 requires $\mu ^ { * } = \beta _ { \mu ^ { * } }$ , i.e.:

$$
\mu ^ { * } ( y ) \; = \; \beta _ { \mu ^ { * } } ( y ) \; \propto \; \pi ( y )   [ \mu ^ { * } * G _ { \sigma ^ { 2 } } ] ( y ) .
$$

Conversely, any $\mu ^ { * }$ satisfying this condition yields $\beta _ { \mu ^ { * } } = \mu ^ { * }$ , so the dynamics are stationary.

**Independence from** c **and** $\varepsilon ,$ . The key observation is that the balanced marginal constraint (18) is definitional: the Sinkhorn scaling vectors u and v adjust to enforce ${ \boldsymbol { \Gamma } } ^ { \top } { \mathbf { 1 } _ { N } } ^ { \circ } =$ b regardless of the cost matrix $C _ { i j } = c ( x _ { i } , y _ { j } )$ and the regularization parameter $\varepsilon .$ Different choices of $( c , \varepsilon )$ change the internal structure of the coupling—which specific proposal each particle is assigned to—but the aggregate target marginal $\beta _ { \mu }$ is invariant. Since the stationarity condition $\mu ^ { * } = \beta _ { \mu ^ { * } }$ involves only $\beta _ { \mu ^ { * } }$ , the parameters c and ε do not appear in the stationarity condition.

Remark. While $( c , \varepsilon )$ do not affect the stationary distribution, they do affect the transition kernel $\gamma ( \cdot \mid x )$ and therefore the mixing rate of the finite-N chain.

**Existence.** Define the nonlinear map $T \colon { \mathcal { P } } _ { 2 } ( \mathbb { R } ^ { n } ) \to { \mathcal { P } } _ { 2 } ( \mathbb { R } ^ { n } )$ by

$$
T ( \mu ) ( y ) \; = \; \frac { \pi ( y )   [ \mu * G _ { \sigma ^ { 2 } } ] ( y ) } { \int \pi ( z )   [ \mu * G _ { \sigma ^ { 2 } } ] ( z )   d z } .\tag{19}
$$

The denominator is finite for any $\mu \in \mathcal { P } _ { 2 } ( \mathbb { R } ^ { n } )$ and $\sigma > 0$ , since π has finite second moment and $G _ { \sigma ^ { 2 } }$ is integrable. A fixed point of $T$ is a solution to the stationarity condition.

To apply Schauder’s fixed-point theorem, we work in the space $\mathcal { P } _ { 2 } ( \mathbb { R } ^ { n } )$ equipped with the topology of weak convergence. We claim that:

(a) T maps $\mathcal { P } _ { 2 } ( \mathbb { R } ^ { n } )$ into a tight (hence relatively compact) family. To see this, note that $T ( \mu ) \dot { ( } y ) \leq \dot { C } _ { \pi }   \dot { \pi } ( y )$ for all $\mu ,$ where $C _ { \pi }$ depends only on π and $\sigma .$ This follows because $[ \mu * G _ { \sigma ^ { 2 } } ] ( y ) \leq ( 2 \pi \sigma ^ { 2 } ) ^ { - n / 2 }$ uniformly in y and $\mu .$ Since π has a finite second moment, the family $\{ \widehat { T } ( \mu ) : \mu \in \mathcal { P } _ { 2 } ( \mathbb { R } ^ { n } ) \}$ is dominated by a fixed integrable function, which implies tightness.

(b) Tis continuous in the weak topology. Let $\mu _ { k } \; \rightharpoonup \; \mu .$ For each $y , \; [ \mu _ { k }   *   G _ { \sigma ^ { 2 } } ] ( y ) \; = \;$ $\begin{array} { r } { \int  { \mathbb { N } } ( y ; x , \sigma ^ { 2 } I )   \mu _ { k } ( d x )   \to   [ \mu \ast  { \check { G } } _ { \sigma ^ { 2 } } ]  { \widetilde { ( y ) } } } \end{array}$ by definition of weak convergence (since $x \mapsto$ $\mathcal { N } ( y ; x , \sigma ^ { 2 } I )$ is bounded and continuous). Dominated convergence then gives $T ( \mu _ { k } ) \rightharpoonup$ $T ( \mu )$

By Prokhorov’s theorem, the image of $T$ is contained in a weakly compact set $\mathcal { K } \subset \mathcal { P } _ { 2 } ( \mathbb { R } ^ { n } )$ . Since $\dot { T ( \mathcal { K } ) } \subseteq \mathcal { K }$ and $T$ is continuous, Schauder’s theorem guarantees a fixed point $\mu ^ { * } = T ( \dot { \mu ^ { * } } )$ □

**Theorem 3** (Debiasing ETD). Under the conditions of Theorem 2 and for any non-negative cost c and $\varepsilon > 0 ,$ , define the importance-corrected target weights $b _ { j } ^ { \mathrm { I C } } \propto \pi ( y _ { j } ^ { \mathrm { ~ \tiny ~ \circ ~ } } ) / q _ { \mu } ( y _ { j } )$ . Then, (i) π is a stationary distribution of the resulting chain and $( i i )$ if the cost is symmetric, $c ( x , y ) = c ( y , x )$ , the chain is π-reversible.

Proof. **(i) Stationarity.** With importance-corrected weights, the effective target marginal (cf. (17)) becomes

$$
\beta _ { \mu } ( y ) \; \propto \; b ^ { \operatorname { I C } } ( y )   q _ { \mu } ( y ) \; = \; \frac { \pi ( y ) } { q _ { \mu } ( y ) } \cdot q _ { \mu } ( y ) \; = \; \pi ( y ) .\tag{20}
$$

The proposal density cancels exactly, leaving $\beta _ { \mu } = \pi$ regardless of the current particle distribution $\mu .$ Now assume $\mu = \pi$ (the stationarity hypothesis). The balanced coupling solves entropic OT between source $\alpha = \pi$ and target $\beta = \pi$ . In the population limit, the Sinkhorn coupling γ has the form

$$
\gamma ( x , y ) \; = \; u ( x ) \thinspace K ( x , y ) \thinspace v ( y ) , \qquad K ( x , y ) = \operatorname { e x p } \bigl ( - c ( x , y ) / \varepsilon \bigr ) ,
$$

where the scaling functions $u , v > 0$ enforce the marginal constraints:

$$
\int \gamma ( x , y )   d y \; = \; \pi ( x ) , \qquad \int \gamma ( x , y )   d x \; = \; \pi ( y ) .\tag{21}
$$

Under the categorical update, the law of the updated ensemble is

$$
\mu ^ { \operatorname { n e w } } ( A ) \; = \; \int \gamma ( A \mid x ) \: \pi ( x ) \: d x \; = \; \int _ { A } \int \gamma ( x , y ) \: d x \: d y \; = \; \int _ { A } \pi ( y ) \: d y \; = \; \pi ( A ) ,
$$

where the penultimate equality uses the target marginal constraint in (21). Hence π is stationary.

Note that this argument depends only on the marginal constraint, not on the specific form of the Gibbs kernel or the value of ε. The stationarity therefore holds for any non-negative cost c and any $\varepsilon > 0 .$

**(ii) Reversibility (symmetric cost).** Assume $c ( x , y ) = c ( y , x )$ , so $K ( x , y ) = K ( y , x )$ . Under the stationarity hypothesis $\mu = \pi$ , the coupling solves balanced entropic OT between π (source) and π (target) with symmetric kernel $K$

We show that the scaling functions coincide, $u   =   v ,$ which implies $\gamma ( x , y )   =   \gamma ( y , x )$ . By the Sinkhorn factorization, $\bar { \gamma ( x , y ) } = u ( x )   K ( x , y )   v ( y )$ with u, v satisfying

$$
u ( x ) \int K ( x , y )   v ( y )   d y = \pi ( x ) ,\tag{22}
$$

$$
v ( y ) \int K ( x , y )   u ( x )   d x = \pi ( y ) .\tag{23}
$$

Since K is symmetric and both marginals equal $\pi , \mathrm { i f } \left( u , v \right)$ satisfies (22)–(23), then so does $( v , u )$ (swap the labels and use $K ( x , y ) = K ( y , x ) )$ . By the uniqueness of the Sinkhorn solution for strictly positive kernels (Peyré and Cuturi, 2019), u = v (up to a multiplicative constant absorbed by the normalization).

Therefore,

$$
\gamma ( x , y ) \; = \; u ( x )   K ( x , y )   u ( y ) \; = \; u ( y )   K ( y , x )   u ( x ) \; = \; \gamma ( y , x ) .
$$

Detailed balance follows:

$$
\pi ( x )   \gamma ( y \mid x ) \; = \; \gamma ( x , y ) \; = \; \gamma ( y , x ) \; = \; \pi ( y )   \gamma ( x \mid y ) ,
$$

so the chain is π-reversible.

## Metropolis Correction for the Semi-Relaxed Coupling

For the semi-relaxed coupling $( \tau = 0 )$ with score-free proposals $( \alpha = 0 )$ , the $M \to \infty$ transition kernel from x to y is

$$
K _ { \mathrm { S R } } ( x , \mathrm { d } y ) \; = \; \frac { \pi ( y )   \exp \bigl ( - \| x - y \| ^ { 2 } / 2 \varepsilon _ { \mathrm { e f f } } \bigr ) } { Z ( x ) }   \mathrm { d } y ,\tag{24}
$$

where $\varepsilon _ { \mathrm { e f f } } ^ { - 1 } = \varepsilon ^ { - 1 } + \sigma ^ { - 2 }$ combines the Gibbs kernel and the proposal variance, and:

$$
Z ( x ) = \int \pi ( y )   \exp \bigl ( - \| x - y \| ^ { 2 } / 2 \varepsilon _ { \mathrm { e f f } } \bigr )   \mathrm { d } y .\tag{25}
$$

The Metropolis–Hastings acceptance ratio for a proposed move $x \rightarrow y$ is

$$
\begin{aligned} { \alpha _ { \operatorname { M H } } ( x , y ) } & { { } = \operatorname* { m i n } \biggl ( 1 , \frac { \pi ( y ) \thinspace K _ { \operatorname { S R } } ( y , x ) } { \pi ( x ) \thinspace K _ { \operatorname { S R } } ( x , y ) } \biggr ) } \\ { } & { { } = \operatorname* { m i n } \biggl ( 1 , \frac { \pi ( y ) } { \pi ( x ) } \cdot \frac { \pi ( x ) \operatorname { e x p } \bigl ( - \lVert y - x \rVert ^ { 2 } / 2 \varepsilon _ { \operatorname { e f f } } \bigr ) \thinspace / \thinspace Z ( y ) } { \pi ( y ) \operatorname { e x p } ( - \lVert x - y \rVert ^ { 2 } / 2 \varepsilon _ { \operatorname { e f f } } ) \thinspace / \thinspace Z ( x ) } \biggr ) } \\ { } & { { } = \operatorname* { m i n } \biggl ( 1 , \frac { Z ( x ) } { Z ( y ) } \biggr ) . } \\ \end{aligned}\tag{26}
$$

The simplification follows because the Gibbs kernel is symmetric in $( x , y )$ and the target density ratios cancel. The corrected chain has stationary distribution π by construction. Moves from low-density neighborhoods $( Z ( x )$ small) to high-density neighborhoods $\widetilde { ( Z ( y ) }$ large) are penalized, counteracting the over-concentration bias of Theorem 2.

**Cost.** The normalizing constant $\textstyle Z ( x _ { i } ) = \sum _ { j } \pi ( y _ { j } ) \: \operatorname { e x p } \bigl ( - \| x _ { i } - y _ { j } \| ^ { 2 } / 2 \varepsilon _ { \operatorname { e f f } } \bigr )$ is already computed during the coupling step. Evaluating $Z ( y _ { j } )$ at the accepted proposal requires the proposal–proposal kernel sums, adding $O ( M ^ { 2 } )$ work per iteration—the same order as the existing $O ( N M )$ coupling when $M > N$

**Score-guided case.** When $\alpha > 0 ,$ the proposal density $q _ { x } ( y ) = \mathcal { N } ( y ;   x + \alpha   \partial _ { x } \log \pi ( x ) ,   \sigma ^ { 2 } I )$ is asymmetric $( q _ { x } ( y ) \neq q _ { y } ( x ) )$ , introducing a MALA-type correction:

$$
\alpha _ { \mathrm { M H } } ( x , y ) = \operatorname* { m i n } \biggl ( 1 , \; \frac { Z ( x ) } { Z ( y ) } \cdot \frac { q _ { y } ( x ) } { q _ { x } ( y ) } \biggr ) ,\tag{27}
$$

which requires one additional score evaluation at the proposed point $y .$

**Remark 1** (Metropolis Correction and the Balanced Coupling). The Metropolis correction above applies to the semi-relaxed coupling, where the conditional $\gamma ( y \mid x _ { i } )$ depends only on the current particle $x _ { i }$ and defines a single-particle transition kernel amenable to standard MH theory. The balanced coupling breaks this structure: the Sinkhorn scalings $( u , v )$ are determined jointly by both marginal constraints, making the conditional $\gamma ( y \mid x _ { i } ) \propto u ( x _ { i } ) \mathop { K } ( x _ { i } , y ) \mathop { v ( y ) }$ a function of the entire ensemble $\{ x _ { 1 } , \ldots , x _ { N } \}$ through the dual variable v. This is the conditional of an interacting particle system, not a single-particle Markov kernel. Standard MH requires a proposal kernel $Q ( x , \mathrm { d } y )$ that depends on x alone; a joint MH step over all N particles is formally valid but impractical, as the acceptance rate deteriorates exponentially in N. The balanced coupling instead admits the importance-corrected weights of Theorem 3 as its bias-elimination mechanism.

Table 2: Bias-correction strategies across the τ -family. “N/A” indicates the correction is structurally ill-defined (Remark 1).

| Correction | Semi-relaxed (τ = 0) | Balanced (τ → ∞) |
| --- | --- | --- |
| None (b ∝ π(y)) | Biased | Biased |
| Importance (b ∝ π/q) | Bias reduced | Unbiased (Theorem 3) |
| Metropolis-Hastings | Unbiased (26) | N/A |

## C Experiment Setup

All ETD method names follow the convention ETD-{coupling}-{cost}, with optional scoreguided or score-free mode indicated in the surrounding table section. The coupling label specifies the entropic transport constraint family: SR denotes the semi-relaxed coupling, UB denotes the unbalanced coupling, and BAL denotes the balanced coupling. The cost label specifies the transport cost: Euc uses squared Euclidean distance, Maha uses a diagonal Mahalanobis distance based on the current particle covariance, and Mom uses the Euclidean cost with coupling-momentum proposal drift. An (IS) suffix indicates proposal-density importance correction is applied when computing the Gibbs weights used as the target marginal in the transport coupling. Hyperparameter symbols used in the tables are summarized in Tables 3 and 4. The Gibbs inverse temperature $\beta$ rescales the target weights as $b _ { j }   \propto   \pi ( y _ { j } ) ^ { \beta }$ , which is equivalent to replacing the potential V with $\beta V ;$ this does not change the algorithm structurally but allows the optimizer to control the sharpness of the target weighting independently of the proposal parameters.

We ran all the experiments on an Intel i9-13900K PC with 64GB RAM and an NVIDIA RTX 4090 (24GB VRAM) GPU. All methods are implemented in Python using the JAX library for vectorization and efficient GPU execution. Runtime varied by benchmark from minutes for the 2D energy-function and variance-collapse experiments to several hours for the larger Covertype, BNN UCI, and LJ-13 experiments; all reported runs fit within the 24GB memory of a single RTX 4090.

Table 3: Hyperparameter symbols used in ETD tuning tables.

| Symbol | Meaning |
| --- | --- |
| ϵ | Entropic regularization in the transport coupling |
| β | Gibbs inverse temperature used to weight proposals by target density |
| α | Fraction of proposals drawn from local particle-centered proposals |
| σ | Standard deviation of local Gaussian proposal noise |
| τ | Unbalanced marginal-relaxation parameter; used only by ETD-UB |
| µ | Coupling-momentum coefficient; used only by Mom variants |

Table 4: Baseline hyperparameter notation used in appendix tables.

| Method | Symbol | Meaning |
| --- | --- | --- |
| SVGD | step size | AdaGrad/SVGD learning-rate scale |
| SGLD | a | numerator in the decaying step-size schedule |
| SGLD | b | additive offset in the decaying step-size schedule |
| SGLD | γ | decay exponent in the step-size schedule |
| AGF-SVGD | lr | learning rate |
| AGF-SVGD | annealing stages | number of annealing stages |
| AGF-SVGD | smoothing bw | kernel-density smoothing bandwidth scale |
| AGF-SVGD | base scale | base proposal/kernel scale used by AGF-SVGD |

## C.1 Variance Collapse

**Tuning.** All methods are tuned at d = 50 with |DAMV − 1| as the tuning objective, averaged over 3 seeds per trial. All methods use 50 Optuna TPE trials. Tuning uses 500 iterations while final evaluation uses 2000 iterations across d ∈ {10, 20, 50, 100, 200} with 5 seeds. The hyperparameters are provided in Table 5.

## C.2 2D Energy Functions

**Description.** We use the four two-dimensional energy-function targets $U _ { 1 } { - } U _ { 4 }$ adapted from Rezende and Mohamed (2015). For $U _ { 2 } { - } U _ { 4 }$ , we add a weak confinement term $+ 0 . 1 | z _ { 1 } |$ to the energy so that the targets define proper normalizable distributions on $\mathbb { R } ^ { 2 }$ , enabling exact reference sampling. We additionally include an 8-mode ring Gaussian mixture $( \sigma = 0 . 5$ , radius 5) as a mode-coverage stress target. Ground truth reference samples (10K per target) are generated via grid sampling for $U _ { 1 }$ and exact sampling for $U _ { 2 } { - } U _ { 4 }$ and the ring GMM.

Table 5: Variance Collapse: Tuned hyperparameters for ETD variants shown in Table 6. All use N = 50 particles and 2000 iterations (tuned at d = 50 with 500 iterations). For ETD, M = 500 proposals.

<table><tr><td>Method</td><td>€</td><td>β</td><td>α</td><td>σ</td><td>T</td><td>µ</td></tr><tr><td colspan="7">Score-free</td></tr><tr><td>ETD-BAL-Euc</td><td>0.404</td><td>0.221</td><td>0.929</td><td>0.579</td><td></td><td></td></tr><tr><td>ETD-BAL-Maha</td><td>0.676</td><td>0.185</td><td>0.539</td><td>0.541</td><td></td><td></td></tr><tr><td>ETD-BAL-Mom</td><td>0.190</td><td>0.168</td><td>0.710</td><td>0.583</td><td></td><td>0.352</td></tr><tr><td>ETD-SR-Euc</td><td>2.428</td><td>0.381</td><td>0.756</td><td>0.858</td><td></td><td></td></tr><tr><td>ETD-SR-Maha</td><td>1.445</td><td>0.281</td><td>0.863</td><td>1.000</td><td></td><td></td></tr><tr><td>ETD-SR-Mom</td><td>0.519</td><td>0.175</td><td>0.840</td><td>0.724</td><td></td><td>0.397</td></tr><tr><td>ETD-UB-Maha</td><td>1.225</td><td>0.336</td><td>0.962</td><td>0.733</td><td>8.810</td><td></td></tr><tr><td>ETD-UB-Maha (IS)</td><td>4.807</td><td>1.129</td><td>0.818</td><td>0.654</td><td>1.975</td><td></td></tr><tr><td>ETD-UB-Mom</td><td>0.418</td><td>0.132</td><td>0.624</td><td>0.501</td><td>4.447</td><td>0.324</td></tr><tr><td colspan="7">Score-guided</td></tr><tr><td>ETD-BAL-Euc</td><td>0.062</td><td>0.283</td><td>0.863</td><td>0.861</td><td></td><td></td></tr><tr><td>ETD-BAL-Euc (IS)</td><td>1.448</td><td>0.971</td><td>0.993</td><td>1.144</td><td></td><td></td></tr><tr><td>ETD-BAL-Maha</td><td>0.058</td><td>0.190</td><td>0.642</td><td>0.749</td><td></td><td></td></tr><tr><td>ETD-BAL-Mom (IS)</td><td>1.785</td><td>0.927</td><td>0.520</td><td>1.082</td><td></td><td>0.123</td></tr><tr><td>ETD-SR-Euc</td><td>0.071</td><td>0.246</td><td>0.982</td><td>0.346</td><td></td><td></td></tr><tr><td>ETD-SR-Euc (IS)</td><td>0.050</td><td>1.565</td><td>0.817</td><td>0.426</td><td></td><td></td></tr><tr><td>ETD-SR-Maha (IS)</td><td>0.093</td><td>0.541</td><td>0.997</td><td>0.627</td><td></td><td></td></tr><tr><td>ETD-SR-Mom</td><td>0.068</td><td>0.174</td><td>0.781</td><td>0.326</td><td></td><td>0.079</td></tr><tr><td>ETD-UB-Maha</td><td>0.163</td><td>0.313</td><td>0.212</td><td>0.664</td><td>0.268</td><td></td></tr><tr><td>ETD-UB-Mom</td><td>0.473</td><td>0.200</td><td>0.896</td><td>0.822</td><td>4.307</td><td>0.405</td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>SVGD</td><td colspan="8">step size = 0.0817</td></tr><tr><td>SGLD</td><td colspan="8"></td></tr><tr><td>AGF-SVGD</td><td colspan="8">a = 0.0883, b = 1.0, γ = 0.55</td></tr></table>

**Tuning.** Each method is tuned independently on each of the five targets with mean absolute energydistance as the tuning objective, averaged over 3 seeds per trial. All methods use 50 Optuna TPE trials per target. The hyperparameters are provided in Table 7.

## C.3 Bayesian Logistic Regression

For binary classification, the model uses a conditional Gaussian prior $\mathcal { N } ( 0 , \alpha _ { b } ^ { - 1 } I )$ on regression weight w and a Gamma hyperprior on the precision $\alpha _ { b }$ . The inference target is the joint posterior $P ( \bar { \theta } | D )$ where, $\theta = [ w , \log \alpha _ { b } ]$

## C.3.1 German Credit

All methods are tuned on a single 90/10 train/test split of German Credit with NLL as the tuning objective. ETD variants and AGF-SVGD are tuned with 200 Optuna TPE trials each while SVGD and SGLD use 50 trials. The hyperparameters are provided in Table 9.

## C.3.2 Covertype

**Tuning.** All methods are tuned on a fixed 70/10/20 train/validation/test split of Covertype with validation NLL as the tuning objective, averaged over 3 seeds per trial. Each method trains on the full 70% training split, evaluates predictive metrics on the 20% test split, and uses the validation split only for hyperparameter tuning. ETD variants and AGF-SVGD are tuned with 200 Optuna TPE trials each while SVGD and SGLD use 50 trials. Since full-data NUTS is computationally infeasible for Covertype, we construct a subsampled NUTS reference: for each of the 20 evaluation splits, we draw a 20K-point subsample from the training portion and run NUTS with 10 chains, 2000 warmup steps, and 2000 samples per chain, producing 20K posterior samples per split. The hyperparameters are provided in Table 11.

## C.4 Bayesian Neural Networks

**Description.** Following the standard BNN regression setup used by Liu and Wang (2016), we use a one-hidden-layer ReLU network with 50 hidden units and Gamma hyperpriors on the noise and weight precisions. Our implementation uses Gamma(1, 0.01) for both precisions and full-batch likelihood evaluation. We evaluate on 9 of the 10 standard UCI datasets, excluding Year.

$d = 2 0$

Table 6: Variance Collapse: Results for the top 3 score-free and top 3 score-guided ETD variants per dimension. DAMV: dimension-averaged marginal variance (mean ± SE, 5 seeds); |DAMV − 1|: absolute deviation from target variance (DAMV = 1 is exact recovery).

d = 10

| Method | DAMV | \|DAMV−1\| |
| --- | --- | --- |
| Score-free |  |  |
| ETD-BAL-Euc | $1 . 0 2 6 \pm 0 . 0 2 9$ 0.026 |  |
| ETD-SR-Euc | $1 . 0 3 7 \pm 0 . 0 2 6$ 0.037 |  |
| ETD-BAL-Mom $0 . 9 4 3 \pm 0 . 0 3 8$ | 0.057 |  |
| Score-guided |  |  |
| $1 . 0 0 5 \pm 0 . 0 2 7$ ETD-BAL-Euc (IS) | 0.005 |  |
| $0 . 9 8 8 \pm 0 . 0 4 5$ ETD-UB-Maha | 0.012 |  |
| ETD-UB-Mom | $1 . 0 3 3 \pm 0 . 0 6 1$ 0.033 |  |
| Baselines |  |  |
| $0 . 4 1 5 \pm 0 . 0 0 8$ SVGD | 0.585 |  |
| SGLD $0 . 9 8 0 \pm 0 . 0 2 6$ | 0.020 |  |
| AGF-SVGD | $4 . 0 5 8 \pm 0 . 1 4 5$ 3.058 |  |

d = 50 (tuning dimension)

| Method | DAMV | \|DAMV−1\| |
| --- | --- | --- |
| Score-free |  |  |
| $0 . 9 6 4 \pm 0 . 0 4 5$ ETD-UB-Maha | 0.036 |  |
| ETD-BAL-Mom | $1 . 0 3 6 \pm 0 . 0 2 4$ 0.036 |  |
| $0 . 9 6 3 \pm 0 . 0 9 2$ ETD-UB-Maha (IS) | 0.037 |  |
| Score-guided |  |  |
| ETD-BAL-Euc (IS) | $1 . 0 0 2 \pm 0 . 0 1 6$ 0.002 |  |
| ETD-BAL-Euc $0 . 9 9 8 \pm 0 . 0 5 4$ | 0.002 |  |
| $1 . 0 0 4 \pm 0 . 0 1 0$ ETD-SR-Euc | 0.004 |  |
| Baselines |  |  |
| SVGD $0 . 1 5 9 \pm 0 . 0 0 4$ | 0.841 |  |
| SGLD $0 . 9 8 0 \pm 0 . 0 1 4$ AGF-SVGD $3 . 9 1 9 \pm 0 . 0 4 5$ | 0.020 2.919 |  |

| Method | DAMV | \|DAMV−1\| |
| --- | --- | --- |
| Score-free |  |  |
| ETD-UB-Maha | $1 . 0 0 7 \pm 0 . 0 4 9$ 0.007 |  |
| ETD-BAL-Maha | $1 . 0 1 1 \pm 0 . 0 5 3$ 0.011 |  |
| $1 . 0 3 4 \pm 0 . 0 2 0$ ETD-BAL-Mom | 0.034 |  |
| Score-guided |  |  |
| $1 . 0 0 1 \pm 0 . 0 2 6$ ETD-BAL-Euc (IS) | 0.001 |  |
| $1 . 0 0 7 \pm 0 . 0 3 9$ ETD-UB-Maha | 0.007 |  |
| ETD-SR-Maha (IS) $0 . 9 5 7 \pm 0 . 0 5 8$ | 0.043 |  |
| Baselines |  |  |
| SVGD $0 . 2 6 8 \pm 0 . 0 0 5$ | 0.732 |  |
| $0 . 9 8 8 \pm 0 . 0 2 1$ SGLD AGF-SVGD $4 . 0 4 8 \pm 0 . 0 8 5$ | 0.012 3.048 |  |

d = 100

| Method | DAMV | \|DAMV−1\| |
| --- | --- | --- |
| Score-free |  |  |
| ETD-SR-Mom | $1 . 0 0 2 \pm 0 . 0 2 3$ 0.002 |  |
| ETD-BAL-Mom | 0.029 $1 . 0 2 9 \pm 0 . 0 3 3$ |  |
| ETD-UB-Mom | $0 . 7 6 9 \pm 0 . 0 1 6$ 0.231 |  |
| Score-guided |  |  |
| ETD-BAL-Maha | $0 . 9 9 1 \pm 0 . 0 6 6$ 0.010 |  |
| $0 . 9 8 8 \pm 0 . 0 1 0$ ETD-SR-Euc | 0.012 |  |
| ETD-BAL-Mom (IS) | $1 . 0 2 1 \pm 0 . 0 0 7$ 0.021 |  |
| Baselines |  |  |
| SVGD | $0 . 1 2 7 \pm 0 . 0 0 2$ 0.873 |  |
| SGLD $0 . 9 7 5 \pm 0 . 0 1 2$ AGF-SVGD $3 . 9 5 8 \pm 0 . 0 4 8$ | 0.025 2.958 |  |

|  | d = 200 |  |
| --- | --- | --- |
| Method | DAMV | \|DAMV-1\| |
| Score-free |  |  |
| ETD-SR-Mom | 0.713 ± 0.062 | 0.287 |
| ETD-SR-Maha | 0.670 ± 0.292 | 0.330 |
| ETD-UB-Maha (IS) | 0.542 ± 0.074 | 0.458 |
| Score-guided |  |  |
| ETD-BAL-Mom (IS) | 1.003 ± 0.017 | 0.003 |
| ETD-SR-Euc (IS) | 0.971 ± 0.041 | 0.029 |
| ETD-SR-Mom | 1.034 ± 0.011 | 0.034 |
| Baselines |  |  |
| SVGD | 0.110 ± 0.003 | 0.890 |
| SGLD | 0.974 ± 0.006 | 0.026 |
| AGF-SVGD | 3.971 ± 0.033 | 2.971 |

**Tuning.** All methods are tuned on the Boston Housing dataset on a single 90/10 train/test split with NLL as the tuning objective. ETD variants and AGF-SVGD are tuned with 200 Optuna TPE trials each while SVGD and SGLD use 50 trials. Tuned hyperparameters are applied to all 9 datasets without per-dataset retuning. The hyperparameters are provided in Table 13.

## C.5 Molecular Boltzmann Distribution

## C.5.1 Double-Well 4 (DW-4)

**Description.** The DW-4 benchmark consists of 4 particles in 2D $( d = 8 )$ interacting via a pairwise double-well potential: $V _ { \mathrm { D W } } ( d _ { i j } ) = a ( d _ { i j } - d _ { 0 } ) ^ { 4 } + \dot { b } ( d _ { i j } - d _ { 0 } ) ^ { 2 }$ , where $d _ { i j }$ is the Euclidean distance between particlesi and j, with parameters $a = 0 . 9 , \vec { b = - 4 } , d _ { 0 } = 4$ . The total energy is $U ( x ) =$ $\begin{array} { r } { \hat { \sum _ { i < j } V _ { \mathrm { D W } } ( d _ { i j } ) } } \end{array}$ and the target distribution is $\tau ( x ) \propto \exp ( - U ( x ) / k _ { B } T )$ at unit temperature $\dot { k _ { B } T } =$

1. Following the standard translation-invariant formulation, we subtract the center of mass of each configuration before evaluating pairwise distances and the energy.

**Tuning.** All methods are tuned via Optuna TPE by minimizing the total variation distance between the pairwise distance histograms of sampled and reference configurations, computed against the validation split. Each trial evaluates the objective averaged over 3 seeds to reduce tuning variance. ETD methods and AGF-SVGD are tuned with 200 trials each while SVGD and SGLD use 50 trials due to their smaller search spaces. Both tuned and fixed hyperparameters for the top 3 score-free and score guided ETD variants are provided in Table 16.

## C.5.2 Lennard-Jones-13 (LJ-13)

**Description.** The LJ-13 benchmark consists of 13 atoms in 3D (d = 39) interacting via the Lennard-Jones potential with harmonic confinement:

$$
U ( x ) = \lambda \sum _ { i < j } \varepsilon \left[ \left( \frac { r _ { m } } { r _ { i j } } \right) ^ { 1 2 } - 2 \left( \frac { r _ { m } } { r _ { i j } } \right) ^ { 6 } \right] + \frac { 1 } { 2 } \kappa \sum _ { i } \| x _ { i } - x _ { \tt c m } \| ^ { 2 }
$$

with $\varepsilon = 1 , r _ { m } = 1 , \kappa = 1 , k _ { B } T = 1$ , and $\lambda = 2$ following the DEM (Akhound-Sadegh et al., 2024) convention. The target distribution is $\pi ( x )$ ∝ exp $\flat ( - U ( x ) / ( k _ { B } T ) ) = \exp ( - U ( x ) )$ . The system has a complex energy landscape and many local minima, making it a substantially harder multimodal target than DW-4. As with DW-4, we subtract the center of mass before evaluating distances and the energy.

**Reference data.** MCMC reference samples were obtained from the DEM repository: 100K training, 10K validation, and 10K test samples.

**Tuning.** We follow the exact same tuning strategy as the DW-4 experiment except LJ-13 uses 5000 iterations. The hyperparameters are provided in Table 18.

Table 7: 2D Energy Functions: Tuned hyperparameters for the top 3 score-free and top 3 score-guided ETD variants per target. All use $N = 5 \widetilde { 0 }$ particles and 500 iterations. For ETD, M = 500 proposals.

<table><tr><td>Method</td><td>€</td><td>β</td><td>α</td><td>σ</td><td>T</td><td>µ</td></tr><tr><td colspan="7"> $U _ { 1 }$  (Ring + bumps) Score-free</td></tr><tr><td>ETD-BAL-Maha (IS)</td><td>0.0176</td><td>0.276</td><td>0.355</td><td>1.23</td><td></td><td></td></tr><tr><td>ETD-UB-Mom (IS)</td><td>0.123</td><td>1.82</td><td>0.938</td><td>1.21</td><td>6.88</td><td>0.228</td></tr><tr><td>ETD-UB-Euc (IS)</td><td>0.072</td><td>0.322</td><td>0.639</td><td>1.30</td><td>0.158</td><td></td></tr><tr><td>Score-guided</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-UB-Maha ETD-BAL-Maha</td><td>0.0693 0.0402</td><td>0.172</td><td>0.242</td><td>0.135</td><td>9.51</td><td></td></tr><tr><td>ETD-BAL-Euc</td><td>0.0818</td><td>0.851 0.478</td><td>0.529 0.305</td><td>1.51</td><td></td><td></td></tr><tr><td>Baselines</td><td></td><td></td><td></td><td>1.54</td><td></td><td></td></tr><tr><td>SVGD</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SGLD</td><td colspan="6"> $\mathrm { s t e p \; s i z e } = 0 . 0 5 5 8$   $\stackrel { \circ } { a = } 0 . 7 1 7 , \; b = 1 . 0 , \; \gamma = 0 . 5 5$ </td></tr><tr><td>AGF-SVGD</td><td> $\mathrm { l r } = 0 . 1 1 9 ,$ </td><td></td><td></td><td></td><td>annealing stages = 191, smoothing  $\mathrm { { b w } = 0 . 5 2 2 , }$ </td><td>base scale = 2.61</td></tr><tr><td>(Banana)  $U _ { 2 }$ </td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Score-free</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-UB-Mom (IS) ETD-SR-Mom (IS)</td><td>0.126 0.122</td><td>0.569</td><td>0.794</td><td>1.58</td><td>4.48</td><td>0.249 0.075</td></tr><tr><td>ETD-SR-Euc (IS)</td><td>0.107</td><td>0.463 0.481</td><td>0.807 0.865</td><td>2.79 2.07</td><td></td><td></td></tr><tr><td>Score-guided</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-UB-Mom (IS)</td><td>0.112</td><td>0.404</td><td>0.426</td><td>1.89</td><td>0.421</td><td>0.428</td></tr><tr><td>ETD-BAL-Mom (IS)</td><td>0.0187</td><td>0.973</td><td>0.936</td><td>1.18</td><td></td><td>0.187</td></tr><tr><td>ETD-BAL-Maha (IS)</td><td>0.0229</td><td>0.920</td><td>0.915</td><td>1.37</td><td></td><td></td></tr><tr><td>Baselines</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SVGD SGLD</td><td colspan="6">step size = 0.903  $\stackrel { \circ } { a = } 0 . 3 6 9 , \; b = 1 . 0 , \; \gamma = 0 . 5 5$ </td></tr><tr><td>AGF-SVGD</td><td> $\mathrm { l r } = 0 . 9 6 7 ,$ </td><td></td><td></td><td></td><td></td><td>annealing stages = 872, smoothing bw = 0.436, base scale = 19.0</td></tr><tr><td> $U _ { 3 }$  (Parallel modes)</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Score-free</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-BAL-Euc (IS)</td><td>0.0123 0.0285</td><td>0.543</td><td>0.553</td><td>1.46</td><td></td><td></td></tr><tr><td>ETD-BAL-Mom (IS) ETD-SR-Mom (IS)</td><td>0.0526</td><td>1.03</td><td>0.953</td><td>1.57</td><td></td><td>0.061 0.444</td></tr><tr><td>Score-guided</td><td></td><td>0.327</td><td>0.881</td><td>1.06</td><td></td><td></td></tr><tr><td>ETD-UB-Mom (IS)</td><td>0.348</td><td>0.708</td><td>0.955</td><td>1.36</td><td>3.63</td><td>0.232</td></tr><tr><td>ETD-UB-Euc (IS)</td><td>0.135</td><td>0.497</td><td>0.591</td><td>1.41</td><td>0.301</td><td></td></tr><tr><td>ETD-BAL-Maha (IS) Baselines</td><td>0.0291</td><td>0.789</td><td>0.660</td><td>1.51</td><td></td><td></td></tr><tr><td>SVGD</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SGLD</td><td>step size = 0.998  $\stackrel { \circ } { a = } 0 . 3 0 4 , \; b = 1 . 0 , \; \gamma = 0 . 5 5$ </td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>AGF-SVGD</td><td> $\mathrm { l r } = 0 . 9 4 9 ,$ </td><td></td><td></td><td></td><td>annealing stages = 752, smoothing</td><td>base scale = 112.8  $\mathsf { b w } = 0 . 3 5 3 ,$ </td></tr><tr><td>(Sigmoid offset)  $U _ { 4 }$ </td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Score-free</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-UB-Euc (IS) ETD-BAL-Mom (IS)</td><td>0.0197 0.0152</td><td>0.826</td><td>0.638</td><td>1.43</td><td>1.27</td><td></td></tr><tr><td>ETD-BAL-Euc (IS)</td><td>0.123</td><td>0.902 0.750</td><td>0.900 0.788</td><td>1.11 2.89</td><td></td><td>0.190</td></tr><tr><td>Score-guided</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-SR-Mom (IS) ETD-BAL-Maha (IS)</td><td>0.0467</td><td>0.265</td><td>0.629</td><td>0.408</td><td></td><td>0.350</td></tr><tr><td>ETD-UB-Maha (IS)</td><td>0.401 0.0484</td><td>0.338</td><td>0.191</td><td>0.623</td><td>5.73</td><td></td></tr><tr><td>Baselines</td><td></td><td>0.277</td><td>0.258</td><td>0.519</td><td></td><td></td></tr><tr><td>SVGD SGLD</td><td>step size = 0.903</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>AGF-SVGD</td><td> $a \stackrel { \cdot } { = } 0 . 2 6 8 , \; b = 1 . 0 , \; \gamma = 0 . 5 5$ </td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td>lr = 0.643, annealing stages = 965, smoothing bw = 0.056, base scale = 80.4</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>8-mode Ring GMM</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Score-free ETD-UB-Euc</td><td>0.125</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-BAL-Mom (IS)</td><td>0.452</td><td>0.270 0.503</td><td>0.629 0.907</td><td>1.27 0.758</td><td>2.19</td><td>0.384</td></tr><tr><td>ETD-UB-Mom</td><td>0.223</td><td>0.228</td><td>0.106</td><td>4.33</td><td>14.8</td><td>0.483</td></tr><tr><td>Score-guided</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ETD-BAL-Maha</td><td>0.152</td><td>0.197</td><td>0.327</td><td>2.15</td><td></td><td></td></tr><tr><td>ETD-BAL-Mom</td><td>1.24</td><td>0.230</td><td>0.458</td><td>2.37</td><td></td><td>0.061</td></tr><tr><td>ETD-SR-Euc</td><td>0.0103</td><td>2.56</td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td>0.446</td><td>1.05</td><td></td><td></td></tr><tr><td>Baselines</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SVGD</td><td>step size = 0.0329</td><td></td><td></td><td></td><td></td><td></td></tr><tr></table>

Table 8: 2D Energy Functions: Results for the top 3 score-free and top 3 score-guided ETD variants per target. $| E _ { d } | \colon$ absolute energy distance (mean ± SE, 5 seeds). MMD<sup>2</sup>: squared maximum mean discrepancy (mean).

U<sub>1</sub> (Ring + bumps)

| Method | \|E<sub>d</sub>\| | MMD<sup>2</sup> |
| --- | --- | --- |
| Score-free |  |  |
| ETD-BAL-Maha (IS) | 0.002 ± 0.005 | -0.002 |
| ETD-UB-Mom (IS) | 0.002 ± 0.006 | -0.002 |
| ETD-UB-Euc (IS) | 0.004 ± 0.004 | -0.003 |
| Score-guided |  |  |
| ETD-UB-Maha | 0.001 ± 0.010 | -0.002 |
| ETD-BAL-Maha | 0.001 ± 0.011 | -0.001 |
| ETD-BAL-Euc | 0.004 ± 0.007 | -0.001 |
| Baselines |  |  |
| SVGD | 0.049 ± 0.030 | 0.011 |
| SGLD | 0.017 ± 0.009 | -0.003 |
| AGF-SVGD | 0.278 ± 0.134 | 0.048 |

$U _ { 3 }$ (Parallel modes)

| Method | \|E<sub>d</sub>\| | MMD<sup>2</sup> |
| --- | --- | --- |
| Score-free |  |  |
| ETD-BAL-Euc (IS) | 0.014 ± 0.094 | 0.004 |
| ETD-BAL-Mom (IS) | 0.023 ± 0.044 | 0.001 |
| ETD-SR-Mom (IS) | 0.082 ± 0.125 | 0.001 |
| Score-guided |  |  |
| ETD-UB-Mom (IS) | 0.060 ± 0.025 | -0.003 |
| ETD-UB-Euc (IS) | 0.063 ± 0.055 | -0.002 |
| ETD-BAL-Maha (IS) | 0.143 ± 0.040 | 0.007 |
| Baselines |  |  |
| SVGD | 2.002 ± 0.045 | 0.105 |
| SGLD | 0.067 ± 0.064 | 0.002 |
| AGF-SVGD | 0.764 ± 0.206 | 0.032 |

8-mode Ring GMM

<table><tr><td colspan="2">|Ed| Method</td><td>MMD2</td></tr><tr><td colspan="2">Score-free</td></tr><tr><td>ETD-UB-Euc</td><td> $0 . 0 0 1 \pm 0 . 0 3 4$  -0.001</td></tr><tr><td>ETD-BAL-Mom (IS)</td><td> $0 . 0 0 3 \pm 0 . 0 4 9$  -0.001</td></tr><tr><td>ETD-UB-Mom</td><td> $0 . 0 0 5 \pm 0 . 0 1 6$  -0.002</td></tr><tr><td colspan="2">Score-guided</td></tr><tr><td>ETD-BAL-Maha</td><td> $0 . 0 0 1 \pm 0 . 0 1 5$  -0.001</td></tr><tr><td>ETD-BAL-Mom</td><td>-0.002  $0 . 0 0 1 \pm 0 . 0 1 9$ </td></tr><tr><td>ETD-SR-Euc</td><td> $0 . 0 0 3 \pm 0 . 0 1 8$  -0.001</td></tr><tr><td colspan="2">Baselines</td></tr><tr><td>SVGD</td><td> $0 . 0 7 1 \pm 0 . 0 5 8$  0.001</td></tr><tr><td>SGLD</td><td> $0 . 0 5 0 \pm 0 . 0 1 3$  -0.004</td></tr><tr><td>AGF-SVGD</td><td> $0 . 0 8 5 \pm 0 . 0 1 6$  0.006</td></tr></table>

$U _ { 2 }$ (Banana)

<table><tr><td colspan="2"> $| E _ { d } |$  Method</td><td>MMD2</td><td></td></tr><tr><td colspan="2">Score-free</td><td></td><td></td></tr><tr><td>ETD-UB-Mom (IS)</td><td> $0 . 0 1 7 \pm 0 . 0 6 9$ </td><td>-0.000</td><td></td></tr><tr><td>ETD-SR-Mom (IS)</td><td> $0 . 0 2 1 \pm 0 . 0 4 6$ </td><td></td><td>0.004</td></tr><tr><td>ETD-SR-Euc (IS)</td><td> $0 . 0 9 7 \pm 0 . 0 6 6$ </td><td></td><td>0.004</td></tr><tr><td colspan="2">Score-guided ETD-UB-Mom (IS)</td><td></td><td></td></tr><tr><td colspan="2">ETD-BAL-Mom (IS)</td><td> $0 . 0 0 9 \pm 0 . 0 4 7$ </td><td>-0.000</td></tr><tr><td colspan="2">ETD-BAL-Maha (IS)</td><td> $0 . 0 5 8 \pm 0 . 0 4 9$ </td><td>0.005 0.001</td></tr><tr><td colspan="2">Baselines</td><td> $0 . 0 6 3 \pm 0 . 0 3 5$ </td><td></td></tr><tr><td colspan="2">SVGD</td><td> $1 . 8 2 8 \pm 0 . 0 5 8$ </td><td>0.099</td></tr><tr><td colspan="2">SGLD</td><td> $0 . 0 3 9 \pm 0 . 0 7 8$ </td><td>0.001</td></tr><tr><td colspan="2">AGF-SVGD</td><td> $0 . 3 2 2 \pm 0 . 1 1 8$ </td><td></td></tr><tr><td colspan="2"></td><td></td><td>0.014</td></tr></table>

$U _ { 4 }$ (Sigmoid offset)

| Method | \|E<sub>d</sub>\| | MMD<sup>2</sup> |
| --- | --- | --- |
| Score-free |  |  |
| ETD-UB-Euc (IS) | 0.061 ± 0.027 | -0.002 |
| ETD-BAL-Mom (IS) | 0.087 ± 0.019 | 0.004 |
| ETD-BAL-Euc (IS) | 0.191 ± 0.202 | 0.008 |
| Score-guided |  |  |
| ETD-SR-Mom (IS) | 0.540 ± 0.082 | 0.027 |
| ETD-BAL-Maha (IS) | 0.722 ± 0.195 | 0.025 |
| ETD-UB-Maha (IS) | 1.228 ± 0.329 | 0.062 |
| Baselines |  |  |
| SVGD | 1.832 ± 0.054 | 0.098 |
| SGLD | 0.662 ± 0.048 | 0.035 |
| AGF-SVGD | 0.514 ± 0.119 | 0.015 |

Table 9: BLR German Credit: Tuned hyperparameters for selected score-free and score-guided ETD variants. All use $N = 1 0 0$ particles and 2000 iterations. For ETD, $M = 5 0 0$ proposals.

<table><tr><td>Method</td><td>€</td><td> $\beta$ </td><td>α</td><td>σ</td><td>T</td><td>μ</td></tr><tr><td colspan="7">Score-free</td></tr><tr><td>ETD-UB-Mom (IS)</td><td>0.132</td><td>103.3</td><td>0.370</td><td>0.0014</td><td>0.031</td><td>0.339</td></tr><tr><td>ETD-UB-Euc</td><td>0.166</td><td>0.150</td><td>0.077</td><td>0.0043</td><td>0.309</td><td></td></tr><tr><td>ETD-SR-Mom</td><td>0.037</td><td>0.037</td><td>0.340</td><td>0.0016</td><td></td><td>0.423</td></tr><tr><td colspan="7">Score-guided</td></tr><tr><td>ETD-SR-Euc (IS)</td><td>0.00005</td><td>0.018</td><td>0.613</td><td>0.0017</td><td></td><td></td></tr><tr><td>ETD-BAL-Mom</td><td>0.0002</td><td>0.378</td><td>0.311</td><td>0.0008</td><td></td><td>0.303</td></tr><tr><td>ETD-SR-Euc</td><td>0.0013</td><td>110.8</td><td>0.088</td><td>0.067</td><td></td><td></td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>SVGD</td><td colspan="7"> ${ \mathrm { s t e p \; s i z e } } = 0 . 0 2 7 2$ </td></tr><tr><td>SGLD</td><td colspan="7"> $a = 6 . 5 8 \times 1 0 ^ { - 4 } , b = 1 . 0 , \gamma = 0 . 5 5$ </td></tr><tr><td>AGF-SVGD</td><td colspan="7">annealing stages = 85, smoothing  $\mathsf { b w } = 0 . 1 3 6 ,$   $\mathbf { l } \mathbf { r } = 0 . 8 6 2 ,$ </td></tr></table>

Table 10: BLR German Credit: Results for the top 3 score-free and top 3 score-guided ETD variants. NLL: negative log-likelihood (mean ± SE, 20 splits). Accuracy (mean ± SE, 20 splits).

| Method | NLL ↓ | Accuracy ↑ |
| --- | --- | --- |
| Score-free |  |  |
| ETD-UB-Mom (IS) | 0.4779 ± 0.0111 | 0.7770 ± 0.0115 |
| ETD-UB-Euc | 0.4783 ± 0.0116 | 0.7825 ± 0.0094 |
| ETD-SR-Mom | 0.4798 ± 0.0122 | 0.7795 ± 0.0102 |
| Score-guided |  |  |
| ETD-SR-Euc (IS) | 0.4768 ± 0.0116 | 0.7765 ± 0.0108 |
| ETD-BAL-Mom | 0.4777 ± 0.0112 | 0.7790 ± 0.0107 |
| ETD-SR-Euc | 0.4805 ± 0.0108 | 0.7715 ± 0.0089 |
| Baselines |  |  |
| SVGD | 0.4772 ± 0.0111 | 0.7780 ± 0.0107 |
| SGLD | 0.4765 ± 0.0116 | 0.7765 ± 0.0107 |
| AGF-SVGD | 0.5032 ± 0.0135 | 0.7710 ± 0.0101 |

Table 11: BLR Covertype: Tuned hyperparameters for selected score-free and score-guided ETD variants. All use N = 100 particles and 5000 iterations with minibatch size 100 (except AGF-SVGD uses full-batch). For ETD, M = 500 proposals.

<table><tr><td>Method</td><td>€</td><td>β</td><td>α</td><td>σ</td><td>T</td><td>µ</td></tr><tr><td colspan="7">Score-free</td></tr><tr><td>ETD-SR-Euc</td><td>2.865</td><td>0.013</td><td>0.550</td><td>0.0029</td><td></td><td></td></tr><tr><td>ETD-BAL-Mom (IS)</td><td>1.569</td><td>35.03</td><td>0.391</td><td>0.0024</td><td></td><td>0.017</td></tr><tr><td>ETD-BAL-Maha (IS)</td><td>7.390</td><td>36.36</td><td>0.304</td><td>0.0025</td><td></td><td></td></tr><tr><td colspan="7">Score-guided</td></tr><tr><td>ETD-SR-Maha</td><td> $3 . 6 \times 1 0 ^ { - 7 }$ </td><td>28.69</td><td>0.829</td><td>0.025</td><td></td><td></td></tr><tr><td>ETD-SR-Euc</td><td> $3 . 6 \times 1 0 ^ { - 7 }$ </td><td>403.4</td><td>0.792</td><td>0.029</td><td></td><td></td></tr><tr><td>ETD-SR-Maha (IS)</td><td> $3 . 0 \times 1 0 ^ { - 7 }$ </td><td>18.13</td><td>0.704</td><td>0.016</td><td></td><td></td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>SVGD</td><td colspan="7"> ${ \mathrm { s t e p \; s i z e } } = 0 . 0 4 8 4$ </td></tr><tr><td>SGLD</td><td colspan="7"></td></tr><tr><td>AGF-SVGD</td><td colspan="7"> $a = 4 . 5 9 \times 1 0 ^ { - 6 } , b = 1 . 0 , \gamma = 0 . 5 5$  base</td></tr><tr><td></td><td colspan="7">annealing smoothing  $\mathbf { b w } = 0 . 2 8 7 ,$   $\mathrm { l r } = 0 . 0 9 8 4 ,$   ${ \mathrm { s t a g e s } } = 1 0 9 ,$ </td></tr></table>

Table 12: BLR Covertype: Results for the top 3 score-free and top 3 score-guided ETD variants. NLL: negative log-likelihood; Acc: accuracy; AUC: area under ROC curve; Brier: Brier score (all mean $\pm   \mathrm { S E } ,$ 20 splits). Cov<sub>90</sub>: marginal coverage of the particle 90% credible intervals against the NUTS reference posterior, averaged over dimensions and splits (nominal = 0.9).

| Method | NLL ↓ Acc ↑ AUC ↑ Brier ↓ Cov<sub>90</sub> |
| --- | --- |
| Score-free |  |
| ETD-SR-Euc | 0.5183 ± 0.0004 0.7528 ± 0.0005 0.8246 ± 0.0002 0.1711 ± 0.0001 0.024 |
| ETD-BAL-Mom (IS) | 0.5184 ± 0.0002 0.7534 ± 0.0005 0.8245 ± 0.0002 0.1713 ± 0.0001 0.000 |
| ETD-BAL-Maha (IS) | 0.5187 ± 0.0002 0.7535 ± 0.0005 0.8244 ± 0.0002 0.1714 ± 0.0001 0.000 |
| Score-guided |  |
| ETD-SR-Maha | 0.5147 ± 0.0003 0.7549 ± 0.0007 0.8263 ± 0.0002 0.1703 ± 0.0001 0.986 |
| ETD-SR-Euc | 0.5150 ± 0.0002 0.7557 ± 0.0004 0.8264 ± 0.0001 0.1701 ± 0.0001 0.986 |
| ETD-SR-Maha (IS) | 0.5150 ± 0.0002 0.7545 ± 0.0005 0.8261 ± 0.0002 0.1704 ± 0.0001 0.979 |
| Baselines |  |
| SVGD | 0.5144 ± 0.0002 0.7554 ± 0.0003 0.8266 ± 0.0002 0.1703 ± 0.0001 0.323 |
| SGLD | 0.5145 ± 0.0002 0.7556 ± 0.0002 0.8266 ± 0.0001 0.1703 ± 0.0001 0.277 |
| AGF-SVGD | 0.5149 ± 0.0003 0.7559 ± 0.0002 0.8266 ± 0.0002 0.1703 ± 0.0001 0.201 |

Boston

Table 13: BNN UCI: Tuned hyperparameters for ETD variants shown in Tables 14–15. All use N = 100 particles and 2000 iterations. For ETD, M = 500 proposals.

<table><tr><td>Method</td><td>€</td><td>β</td><td>α</td><td>σ</td><td>T</td><td>µ</td></tr><tr><td colspan="7">Score-free</td></tr><tr><td>ETD-BAL-Euc</td><td>0.0045</td><td>0.165</td><td>0.318</td><td>0.012</td><td></td><td></td></tr><tr><td>ETD-BAL-Maha (IS)</td><td>1.048</td><td>5.591</td><td>0.286</td><td>0.009</td><td></td><td></td></tr><tr><td>ETD-BAL-Mom</td><td>0.0706</td><td>0.102</td><td>0.248</td><td>0.005</td><td></td><td>0.385</td></tr><tr><td>ETD-SR-Euc</td><td>0.343</td><td>0.126</td><td>0.313</td><td>0.009</td><td></td><td></td></tr><tr><td>ETD-SR-Mom</td><td>0.780</td><td>0.208</td><td>0.236</td><td>0.013</td><td></td><td>0.098</td></tr><tr><td>ETD-UB-Euc</td><td>3.217</td><td>0.149</td><td>0.419</td><td>0.011</td><td>22.70</td><td></td></tr><tr><td>ETD-UB-Mom</td><td>2.784</td><td>0.133</td><td>0.345</td><td>0.009</td><td>4.025</td><td>0.167</td></tr><tr><td colspan="7">Score-guided</td></tr><tr><td>ETD-SR-Euc</td><td>0.0001</td><td>124.0</td><td>0.444</td><td>0.023</td><td></td><td></td></tr><tr><td>ETD-SR-Euc (IS)</td><td>0.0001</td><td>0.151</td><td>0.885</td><td>0.010</td><td></td><td></td></tr><tr><td>ETD-SR-Maha</td><td>0.0001</td><td>35.14</td><td>0.488</td><td>0.016</td><td></td><td></td></tr><tr><td>ETD-SR-Maha (IS)</td><td>0.0001</td><td>0.018</td><td>0.737</td><td>0.011</td><td></td><td></td></tr><tr><td>ETD-SR-Mom</td><td>0.0001</td><td>71.37</td><td>0.834</td><td>0.009</td><td></td><td>0.462</td></tr><tr><td>ETD-SR-Mom (IS)</td><td>0.0001</td><td>63.48</td><td>0.665</td><td>0.010</td><td></td><td>0.407</td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>SVGD</td><td colspan="8">step size = 0.0349</td></tr><tr><td>SGLD</td><td colspan="8"> $a \stackrel { \star } { = } 0 . 0 0 1 5 9 , \; b = 1 . 0 , \; \gamma = 0 . 5 5$ </td></tr><tr><td>AGF-SVGD</td><td colspan="8">lr = 0.00304, annealing stages = 65, smoothing bw = 0.086, base scale = 141.3</td></tr></table>

Table 14: BNN UCI (Part 1): Results for the top 3 score-free and top 3 score-guided ETD variants per dataset. NLL: test negative log-likelihood; RMSE: root mean squared error (both mean ± SE, 20 train/test splits except Protein, which uses 5 splits.).

| Method | NLL RMSE |
| --- | --- |
| Score-free |  |
| ETD-BAL-Mom | 3.095 ± 0.022 5.295 ± 0.101 |
| ETD-SR-Euc | 3.149 ± 0.019 5.605 ± 0.091 |
| ETD-UB-Euc | 3.159 ± 0.032 5.647 ± 0.152 |
| Score-guided |  |
| ETD-SR-Mom | 3.075 ± 0.012 5.077 ± 0.111 |
| ETD-SR-Mom (IS) | 3.108 ± 0.011 5.139 ± 0.111 |
| ETD-SR-Euc (IS) | 3.151 ± 0.010 5.398 ± 0.105 |
| Baselines |  |
| SVGD | 3.013 ± 0.023 4.945 ± 0.111 |
| SGLD | 3.047 ± 0.014 5.115 ± 0.106 |
| AGF-SVGD | 4.072 ± 0.009 12.647 ± 0.251 |

| Method | NLL | RMSE |
| --- | --- | --- |
| Score-free |  |  |
| ETD-UB-Mom | $2 . 6 2 1 \pm 0 . 0 7 1$ $3 . 1 8 6 \pm 0 . 1 4 8$ |  |
| ETD-BAL-Mom | $2 . 6 2 5 \pm 0 . 0 9 6$ $3 . 1 1 5 \pm 0 . 1 8 9$ |  |
| ETD-BAL-Euc | $2 . 6 2 5 \pm 0 . 0 7 3$ $3 . 1 8 6 \pm 0 . 1 5 6$ |  |
| Score-guided | $2 . 8 9 5 \pm 0 . 1 7 1$ |  |
| ETD-SR-Mom (IS) ETD-SR-Mom | $2 . 4 9 5 \pm 0 . 0 4 0$ $2 . 4 9 8 \pm 0 . 0 5 5$ $2 . 9 1 3 \pm 0 . 1 7 6$ |  |
| ETD-SR-Maha (IS) | $2 . 5 3 0 \pm 0 . 0 4 3$ $3 . 0 0 6 \pm 0 . 1 7 7$ |  |
| Baselines |  |  |
| SVGD | $2 . 4 9 2 \pm 0 . 0 8 5$ $2 . 7 7 6 \pm 0 . 1 6 0$ |  |
| SGLD | $2 . 5 1 3 \pm 0 . 0 5 6$ 2.938 ± 0.174 |  |
| AGF-SVGD | $3 . 4 1 9 \pm 0 . 0 1 4$ $5 . 7 6 1 \pm 0 . 2 6 8$ |  |

| Method | NLL RMSE |
| --- | --- |
| Score-free |  |
| ETD-BAL-Mom | 1.217 ± 0.018 0.772 ± 0.019 |
| ETD-SR-Euc | 1.418 ± 0.021 0.987 ± 0.022 |
| ETD-UB-Mom | 1.468 ± 0.029 1.031 ± 0.030 |
| Score-guided |  |
| ETD-SR-Mom | 2.237 ± 0.008 1.744 ± 0.029 |
| ETD-SR-Mom (IS) | 2.254 ± 0.008 1.681 ± 0.031 |
| ETD-SR-Euc (IS) | 2.272 ± 0.008 1.714 ± 0.038 |
| Baselines |  |
| SVGD | 1.756 ± 0.004 0.761 ± 0.021 |
| SGLD | 1.991 ± 0.006 1.226 ± 0.031 |
| AGF-SVGD | 3.462 ± 0.008 5.389 ± 0.189 |

<table><tbody><tr><td colspan="2">Kin8nm</td></tr><tr><td>Method</td><td>NLL RMSE</td></tr><tr><td>Score-free</td><td></td></tr><tr><td>ETD-BAL-Mom</td><td>-0.936 ± 0.009 0.095 ± 0.001</td></tr><tr><td>ETD-SR-Euc</td><td>-0.852 ± 0.008 0.103 ± 0.001</td></tr><tr><td>ETD-UB-Mom</td><td>-0.851 ± 0.007 0.103 ± 0.001</td></tr><tr><td>Score-guided</td><td></td></tr><tr><td>ETD-SR-Euc (IS)</td><td>-0.388 ± 0.014 0.136 ± 0.001</td></tr><tr><td>ETD-SR-Mom</td><td>-0.311 ± 0.009 0.149 ± 0.002</td></tr><tr><td>ETD-SR-Mom (IS)</td><td>-0.307 ± 0.016 0.145 ± 0.002</td></tr><tr><td>Baselines</td><td></td></tr><tr><td>SVGD</td><td>-1.087 ± 0.005 0.082 ± 0.001</td></tr><tr><td>SGLD</td><td>-0.220 ± 0.013 122.0 ± 18.3</td></tr><tr><td>AGF-SVGD</td><td>-0.034 ± 0.007 0.221 ± 0.003</td></tr></tbody></table>

Table 15: BNN UCI (Part 2): Continued from Table 14.

| Method | NLL | RMSE |
| --- | --- | --- |
| Score-free |  |  |
| ETD-BAL-Mom | -5.110 ± 0.017 | 0.001 ± 0.000 |
| ETD-SR-Euc | -4.965 ± 0.018 | 0.002 ± 0.000 |
| ETD-BAL-Maha (IS) | -4.920 ± 0.015 | 0.002 ± 0.000 |
| Score-guided |  |  |
| ETD-SR-Euc (IS) | -2.899 ± 0.003 | 0.014 ± 0.001 |
| ETD-SR-Maha (IS) | -2.875 ± 0.007 | 0.017 ± 0.003 |
| ETD-SR-Mom (IS) | -2.782 ± 0.009 | 0.034 ± 0.006 |
| Baselines |  |  |
| SVGD | -3.780 ± 0.006 | 0.006 ± 0.000 |
| SGLD | 3.007 ± 0.346 | 3.12×104 ± 5.34×103 |
| AGF-SVGD | -2.796 ± 0.002 | 0.015 ± 0.000 |

| Method | NLL | RMSE |
| --- | --- | --- |
| Score-free |  |  |
| ETD-BAL-Mom | $2 . 9 3 6 \pm 0 . 0 0 3$ | $4 . 5 5 7 \pm 0 . 0 1 4$ |
| ETD-SR-Euc | $2 . 9 5 1 \pm 0 . 0 0 1$ | $4 . 6 3 0 \pm 0 . 0 0 7$ |
| ETD-UB-Mom | $2 . 9 5 5 \pm 0 . 0 0 2$ | $4 . 6 4 8 \pm 0 . 0 1 1$ |
| Score-guided |  |  |
| ETD-SR-Euc | $3 . 2 3 8 \pm 0 . 0 5 1$ | $5 . 8 8 2 \pm 0 . 1 7 3$ |
| ETD-SR-Maha (IS) | $4 . 2 9 9 \pm 0 . 7 2 9$ | $8 0 . 4 \pm 6 5 . 3$ |
| ETD-SR-Maha | $5 . 1 5 7 \pm 0 . 8 5 1$ | $3 2 1 . 2 \pm 2 6 9 . 3$ |
| Baselines |  |  |
| SVGD | $2 . 9 3 7 \pm 0 . 0 0 2$ | $4 . 5 6 5 \pm 0 . 0 0 8$ |
| SGLD | $1 6 . 9 8 6 \pm 0 . 7 6 4$ | $1 . 5 2 { \times } 1 0 ^ { 1 0 } \pm 6 . 8 7 { \times } 1 0 ^ { 9 }$ |
| AGF-SVGD | $3 . 1 9 3 \pm 0 . 0 0 6$ | $5 . 8 3 2 \pm 0 . 0 4 7$ |

<table><tbody><tr><td colspan="2">Wine</td></tr><tr><td>Method</td><td>NLL RMSE</td></tr><tr><td>Score-free</td><td></td></tr><tr><td>ETD-BAL-Mom</td><td>0.958 ± 0.011 0.630 ± 0.007</td></tr><tr><td>ETD-UB-Euc</td><td>0.963 ± 0.011 0.633 ± 0.007</td></tr><tr><td>ETD-SR-Mom</td><td>0.963 ± 0.011 0.634 ± 0.007</td></tr><tr><td>Score-guided</td><td></td></tr><tr><td>ETD-SR-Mom (IS)</td><td>0.950 ± 0.010 0.628 ± 0.007</td></tr><tr><td>ETD-SR-Mom</td><td>0.953 ± 0.010 0.629 ± 0.007</td></tr><tr><td>ETD-SR-Euc (IS)</td><td>0.954 ± 0.010 0.629 ± 0.007</td></tr><tr><td>Baselines</td><td></td></tr><tr><td>SVGD</td><td>0.954 ± 0.014 0.614 ± 0.007</td></tr><tr><td>SGLD</td><td>0.953 ± 0.010 0.629 ± 0.007</td></tr><tr><td>AGF-SVGD</td><td>1.093 ± 0.008 0.684 ± 0.010</td></tr></tbody></table>

| Method | NLL | RMSE |
| --- | --- | --- |
| Score-free |  |  |
| ETD-BAL-Mom | $2 . 8 0 5 \pm 0 . 0 1 2$ | $3 . 9 8 7 \pm 0 . 0 4 8$ |
| ETD-UB-Mom | $2 . 8 2 5 \pm 0 . 0 1 2$ | $4 . 0 6 8 \pm 0 . 0 4 8$ |
| ETD-SR-Euc | $2 . 8 2 5 \pm 0 . 0 1 2$ | $4 . 0 7 2 \pm 0 . 0 5 0$ |
| Score-guided |  |  |
| ETD-SR-Maha (IS) | $3 . 9 3 1 \pm 0 . 0 4 0$ | $9 . 5 5 2 \pm 0 . 4 0 6$ |
| ETD-SR-Euc (IS) | $4 . 1 1 2 \pm 0 . 1 2 6$ | $1 5 . 1 5 \pm 1 . 8 7$ |
| ETD-SR-Maha | $4 . 9 3 0 \pm 0 . 3 4 5$ | $2 2 0 . 2 \pm 1 3 1 . 3$ |
| Baselines |  |  |
| SVGD | $2 . 8 3 5 \pm 0 . 0 0 8$ | $4 . 0 2 5 \pm 0 . 0 4 6$ |
| SGLD | $9 . 2 9 0 \pm 0 . 3 1 5$ | $1 . 2 9 { \times } 1 0 ^ { 7 } \pm 1 . 0 6 { \times } 1 0 ^ { 6 }$ |
| AGF-SVGD | $3 . 9 5 9 \pm 0 . 0 1 6$ | $9 . 1 9 9 \pm 0 . 5 3 5$ |

<table><tbody><tr><td colspan="2">Yacht</td></tr><tr><td>Method</td><td>NLL RMSE</td></tr><tr><td>Score-free</td><td></td></tr><tr><td>ETD-BAL-Mom</td><td>1.554 ± 0.055 1.071 ± 0.081</td></tr><tr><td>ETD-SR-Euc</td><td>1.560 ± 0.072 1.160 ± 0.074</td></tr><tr><td>ETD-UB-Mom</td><td>1.588 ± 0.070 1.185 ± 0.078</td></tr><tr><td>Score-guided</td><td></td></tr><tr><td>ETD-SR-Mom</td><td>1.975 ± 0.010 1.084 ± 0.078</td></tr><tr><td>ETD-SR-Mom (IS)</td><td>2.095 ± 0.011 1.088 ± 0.073</td></tr><tr><td>ETD-SR-Euc (IS)</td><td>2.119 ± 0.008 1.207 ± 0.071</td></tr><tr><td>Baselines</td><td></td></tr><tr><td>SVGD</td><td>2.144 ± 0.011 1.268 ± 0.082</td></tr><tr><td>SGLD</td><td>1.832 ± 0.009 0.929 ± 0.066</td></tr><tr><td>AGF-SVGD</td><td>3.973 ± 0.015 11.303 ± 0.451</td></tr></tbody></table>

Table 16: DW-4: Tuned hyperparameters for the top 3 score-free and top 3 score-guided ETD variants (filtered to ETD variants with 20/20 energy-stable seeds). All use N = 100 particles and 2000 iterations. For ETD, M = 500 proposals.

<table><tr><td>Method</td><td>€</td><td>β</td><td>α</td><td>σ</td><td>T</td><td>μ</td></tr><tr><td colspan="7">Score-free</td></tr><tr><td>ETD-UB-Euc</td><td>0.0071</td><td>0.524</td><td>0.728</td><td>0.171</td><td>0.019</td><td></td></tr><tr><td>ETD-UB-Mom</td><td>0.708</td><td>1.584</td><td>0.900</td><td>0.229</td><td>0.462</td><td>0.011</td></tr><tr><td>ETD-BAL-Maha</td><td>0.421</td><td>0.267</td><td>0.784</td><td>0.139</td><td></td><td></td></tr><tr><td colspan="7">Score-guided</td></tr><tr><td>ETD-SR-Euc</td><td>0.0068</td><td>0.013</td><td>0.942</td><td>0.093</td><td></td><td></td></tr><tr><td>ETD-UB-Maha</td><td>0.0061</td><td>0.205</td><td>0.644</td><td>0.124</td><td>0.014</td><td></td></tr><tr><td>ETD-UB-Euc</td><td>0.0211</td><td>0.074</td><td>0.912</td><td>0.172</td><td>0.056</td><td></td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>SVGD</td><td colspan="7">step size = 0.0349</td></tr><tr><td>SGLD</td><td colspan="7"> $a \stackrel { \star } { = } 0 . 0 1 8 5 , b = 1 . 0 , \gamma = 0 . 5 5$ </td></tr><tr><td>AGF-SVGD</td><td colspan="7"></td></tr><tr><td></td><td colspan="7">lr = 0.440, annealing stages = 431, smoothing bw = 0.074, base scale = 1.83</td></tr></table>

Table 17: DW-4: Results for the top 3 score-free and top 3 score-guided ETD variants (filtered to ETD variants with 20/20 energy-stable seeds). TV: total variation of interatomic distance distributions; $E _ { \mathrm { d i s t } } ;$ energy distance (both mean ± SE, 20 seeds). Ē: mean energy of sampled configurations (reference $\widetilde{E}_{ ref } = -22.\dot{4}5).^{*} AGF-SVGD$ has high-energy failures in 4/20 seeds.

| Method | TV ↓ | E<sub>dist</sub> ↓ | E¯ |
| --- | --- | --- | --- |
| Score-free |  |  |  |
| ETD-UB-Euc | 0.193 ± 0.006 | 0.587 ± 0.064 | -22.24 ± 0.06 |
| ETD-UB-Mom | 0.210 ± 0.006 | 0.923 ± 0.098 | -23.00 ± 0.11 |
| ETD-BAL-Maha | 0.218 ± 0.004 | 1.340 ± 0.049 | -22.64 ± 0.08 |
| Score-guided |  |  |  |
| ETD-SR-Euc | 0.173 ± 0.004 | 0.256 ± 0.039 | -21.90 ± 0.09 |
| ETD-UB-Maha | 0.181 ± 0.004 | 0.361 ± 0.040 | -21.97 ± 0.06 |
| ETD-UB-Euc | 0.183 ± 0.004 | 0.346 ± 0.062 | -21.58 ± 0.06 |
| Baselines |  |  |  |
| SVGD | 0.216 ± 0.003 | 0.233 ± 0.019 | -22.29 ± 0.18 |
| SGLD | 0.162 ± 0.003 | 0.184 ± 0.017 | -22.17 ± 0.05 |
| AGF-SVGD<sup>∗</sup> | 0.531 ± 0.005 | 0.616 ± 0.035 | -2.97 ± 0.76 |

Table 18: LJ-13: Tuned hyperparameters for the top 3 score-free and top 3 score-guided ETD variants (filtered to ETD variants with 20/20 energy-stable seeds). All use $N   =   1 0 0$ particles and 5000 iterations. For ETD, M = 500 proposals.

<table><tr><td>Method</td><td>€</td><td>β</td><td>α</td><td>σ</td><td>T</td><td>µ</td></tr><tr><td colspan="7">Score-free</td></tr><tr><td>ETD-BAL-Euc</td><td>0.141</td><td>0.057</td><td>0.929</td><td>0.019</td><td></td><td></td></tr><tr><td>ETD-SR-Euc</td><td>0.039</td><td>0.101</td><td>0.947</td><td>0.017</td><td></td><td></td></tr><tr><td>ETD-SR-Maha</td><td>0.038</td><td>0.100</td><td>0.856</td><td>0.019</td><td></td><td></td></tr><tr><td colspan="7">Score-guided</td></tr><tr><td>ETD-SR-Maha</td><td>0.0004</td><td>0.148</td><td>0.735</td><td>0.021</td><td></td><td></td></tr><tr><td>ETD-SR-Euc</td><td>0.0004</td><td>0.161</td><td>0.908</td><td>0.024</td><td></td><td></td></tr><tr><td>ETD-SR-Mom</td><td>0.0007</td><td>0.001</td><td>0.827</td><td>0.027</td><td></td><td>0.252</td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>SVGD</td><td> ${ \mathrm { s t e p ~ s i z e } } = 6 . 9 4 \times 1 0 ^ { - 5 }$ </td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SGLD</td><td> $a = 1 . 0 0 \times 1 0 ^ { - 8 } , b = 1 . 0 , \gamma = 0 . 5 5$ </td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>AGF-SVGD</td><td> $\mathrm { l r } = 5 . 4 6 \times 1 0 ^ { - 5 } .$ </td><td></td><td></td><td></td><td></td><td>annealing stages = 238, smoothing bw = 0.112, base scale = 101.3</td></tr></table>

Table 19: LJ-13: Results for the top 3 score-free and top 3 score-guided ETD variants (filtered to ETD variants with 20/20 energy-stable seeds). TV: total variation of interatomic distance distributions; $E _ { \mathrm { d i s t } } ;$ energy distance (both mean ± SE, 20 seeds). $\bar{E};$ mean energy of sampled configurations (reference $\bar { E } _ { \mathrm { r e f } } \stackrel { \sim } { = } - 4 3 . 1 3 )$ . Entries marked div. indicate numerically divergent/high-energy samples.∗All 20 seeds produced divergent energies.

| Method | TV ↓ | E<sub>dist</sub> ↓ | E¯ |
| --- | --- | --- | --- |
| Score-free |  |  |  |
| ETD-BAL-Euc | 0.113 ± 0.004 | 0.530 ± 0.062 | -40.01 ± 0.70 |
| ETD-SR-Euc | 0.122 ± 0.006 | 0.772 ± 0.071 | -41.16 ± 1.10 |
| ETD-SR-Maha | 0.128 ± 0.007 | 0.856 ± 0.106 | -42.24 ± 1.08 |
| Score-guided |  |  |  |
| ETD-SR-Maha | 0.053 ± 0.001 | 0.058 ± 0.012 | -44.43 ± 0.26 |
| ETD-SR-Euc | 0.054 ± 0.001 | 0.036 ± 0.005 | -41.35 ± 0.18 |
| ETD-SR-Mom | 0.054 ± 0.001 | 0.032 ± 0.004 | -43.30 ± 0.21 |
| Baselines |  |  |  |
| SVGD<sup>∗</sup> | 0.394 ± 0.002 | 8.220 ± 0.093 | div. |
| SGLD<sup>∗</sup> | 0.422 ± 0.002 | div. | div. |
| AGF-SVGD<sup>∗</sup> | 0.394 ± 0.002 | 8.232 ± 0.093 | div. |