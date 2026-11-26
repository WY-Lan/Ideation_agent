# Universal Adaptive Proximal Gradient Methods via Gradient Mapping Accumulation

**Zimeng Wang** & **Alp Yurtsever**

Department of Mathematics and Mathematical Statistics Umeå University, Sweden {zimeng.wang, alp.yurtsever}@umu.se

## Abstract

We propose an adaptive proximal gradient method for minimizing the sum of two functions, where one is a simple convex function, and the other belongs to one of the three classes: nonconvex smooth, convex nonsmooth, or convex smooth. The key feature of the method is an adaptive step size that accumulates historical gradient mapping norms in the denominator. Without any modification or knowledge of problem parameters, the method converges across all three problem classes under mild bounded-iterates and bounded-variance assumptions, with rates matching those of the proximal gradient method up to logarithmic factors, in both deterministic and stochastic settings. For the convex setting, we further propose an accelerated variant. It retains a similar near-optimal convergence rate for the nonsmooth case and achieves an improved rate of order $\widetilde { O } \big ( 1 / t ^ { 2 } + \sigma / \sqrt { t } \big )$ for the smooth case, which is optimal up to logarithmic factors. Notably, we develop new techniques for controlling the effect of stochastic noise, which are applicable across all three problem classes in the stochastic setting and enable a simplified analysis.

## 1 Introduction

We study the following nonsmooth composite optimization problem:

$$
\operatorname* { m i n } _ { x \in \mathbb { R } ^ { d } } F ( x ) : = f ( x ) + h ( x ) ,\tag{1.1}
$$

where $f : \mathbb { R } ^ { d } \to \mathbb { R }$ is either nonconvex smooth or convex (possibly nonsmooth), and $h : \mathbb { R } ^ { d } \rightarrow$ $\mathbb { R } \cup \{ + \infty \}$ is convex, proper, and lower semicontinuous, but possibly nonsmooth. Problems of this form are ubiquitous in machine learning, signal processing, and statistics. Representative examples include LASSO [39], support vector machines [7], regularized logistic regression [4], and tracenorm matrix completion [5]. In the stochastic setting, we are particularly interested in the case $f ( x )   =   \mathbb { E } _ { \xi \in \mathcal { D } } [ \tilde { \ell ( x ; \xi ) } ]$ , where $\ell ( \cdot ; \xi )   : \mathbb { R } ^ { d } \to \mathbb { R }$ is the loss function associated with the sample ξ drawn from the underlying data space D.

A widely used algorithm for solving (1.1) is the proximal gradient (PG) method [27, 41], which iteratively updates (see (2.1) for the definition of $\operatorname { p r o x } _ { h } ( \cdot ) ) ;$

$$
x _ { k + 1 } = \operatorname { p r o x } _ { \eta _ { k } h } ( x _ { k } - \eta _ { k } \nabla f ( x _ { k } ) ) = \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { x \in \mathbb { R } ^ { d } } \Big \{ \langle \nabla f ( x _ { k } ) , x \rangle + \frac { 1 } { 2 \eta _ { k } } \| x - x _ { k } \| ^ { 2 } + h ( x ) \Big \} ,\tag{PG}
$$

with a step size $\eta _ { k } > 0 .$ . When f is L-smooth, PG with $\eta _ { k } = 1 / L$ achieves $O ( 1 / t )$ convergence for both nonconvex and convex f [13], with accelerated variants [3, 30, 32] improving the convex rate to the optimal $O ( 1 / t ^ { 2 } )$ . For convex Lipschitz f, PG achieves the optimal $O ( 1 / { \sqrt { t } } )$ rate [31] with decreasing step sizes $\eta _ { k } = O ( 1 / \sqrt { k } )$ . A key limitation of PG is that step sizes must be tuned to the problem class and parameters (e.g., L) to achieve the desired rates, which is often impractical.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

A principled remedy is to use adaptive step sizes that adjust automatically without prior knowledge of the problem class or parameters. AdaGrad [8] pioneers this by accumulating $\| \dot { \nabla } f ( x _ { k } ) \| ^ { 2 }$ in the denominator of step sizes, and has inspired a rich family of adaptive methods [19, 37, 40, 46]. In the non-composite setting $( h = 0 )$ , AdaGrad-type methods have been rigorously analyzed for both convex [9, 16, 25, 26] and nonconvex objectives [2, 17, 42, 44], automatically matching the rates of gradient methods without prior knowledge of problem parameters.

While adaptive step sizes are well-studied for non-composite problems, their extension to (1.1) remains largely unexplored. A core difficulty is that $\nabla \hat { f ( x ^ { * } ) }$ at a stationary point $x ^ { * }$ is generally nonzero, so accumulating $\| \nabla f ( x _ { k } ) \| ^ { 2 }$ in an AdaGrad manner drives step sizes to zero. While this gives the optimal $O ( 1 / { \sqrt { t } } )$ rate for nonsmooth f [8], for smooth $f$ it conflicts with the standard constant step size of order $\mathrm { i } / L .$ This motivates the following question:

Can we design a universal<sup>1</sup> adaptive proximal gradient method for solving (1.1) that automatically achieves convergence rates matching those of PG for f being nonconvex smooth, convex smooth, or convex nonsmooth, without any prior knowledge of the problem-related parameters?

## 1.1 Our Contributions

We answer affirmatively by proposing Algorithm 1, whose key idea is to replace squared gradient norms in the AdaGrad denominator with squared gradient mapping norms, which vanish at stationary points of (1.1). We show that Algorithm 1 is universal: it applies to three problem classes without modification or prior knowledge of parameters $( \mathbf { e . g . }$ , smoothness constant, diameter D, or noise level σ); see also Table 1. We summarize the main contributions as follows:

• For nonconvex smooth $f ,$ Algorithm 1 achieves an $O ( 1 / t )$ stationarity rate deterministically and $\begin{array} { r } { \widetilde { O } \big ( \frac { 1 } { t } + \frac { \sigma ^ { 2 } } { t } \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } \big ) } \end{array}$ with high probability, matching the best known rates of PG [11, 13]. To the best of our knowledge, this is the first convergence analysis of an AdaGrad-type method for nonconvex composite objectives.

• The same algorithm adapts to convex settings without any modification. Specifically, the averaged iterate of Algorithm 1 with a unit batch size converges to an optimal solution at a rate of $\widetilde { O } \big ( ( 1 + \sigma ) / \sqrt { t } \big )$ for Lipschitz $f ,$ and improves to $\widetilde { O } ( 1 / t + \sigma / \sqrt { t } )$ for smooth $f .$ The corresponding deterministic rates follow directly by setting $\sigma = 0 .$

• For convex $f ,$ we develop an accelerated variant Algorithm 2 that achieves better convergence rates when the diameter $D$ is known. In particular, Algorithm 2 with a unit batch size achieves an $\widetilde { O } ( ( 1 + \sigma ) / \sqrt { t } )$ rate for Lipschitz $f$ and $\widetilde { O } ( 1 / t ^ { 2 } + \sigma / \sqrt { t } )$ for smooth $f .$ Both rates are optimal up to logarithmic factors [20].

• Furthermore, for convex (L<sub>ν</sub>, ν)-Hölder-smooth objectives with $\nu \in [ 0 , 1 ]$ , the two algorithms also interpolate between the Lipschitz-continuous and smooth rates. Specifically, their expected objective gaps are $\widetilde { O } ( t ^ { - ( 1 + \nu ) / 2 }   +   \sigma / \sqrt { t } )$ for Algorithm 1 and $\widetilde { O } ( t ^ { - ( 1 + 3 \nu ) / 2 } + \sigma / \sqrt { t } )$ for Algorithm 2. See Theorems 7 and 8 in Appendix F.

A key technical challenge in the stochastic setting is that the adaptive step sizes become random variables, making it difficult to bound terms involving their products with other random variables. We overcome this difficulty by estimating cumulative inner products between the stochastic noise and iterate differences, which enables us to establish convergence with simplified analysis across different problem classes. Additionally, our analysis removes the restrictive assumption that the stochastic gradients are uniformly bounded almost surely, which is frequently imposed in the related literature for nonsmooth analysis (see, e.g., [16, 17, 25, 26, 44]).

The remainder of the paper is organized as follows. Section 2 introduces the problem setup and Algorithm 1. Sections 3 and 4 present convergence results for nonconvex and convex settings, respectively. Section 5 introduces the accelerated variant Algorithm 2 and establishes its convergence in the convex setting. Section 6 presents numerical experiments, and Section $7$ concludes the paper. All technical proofs are deferred to Appendices A–D. Appendix E discusses the boundedness assumption and a block-diagonal extension. Appendix F gives the stochastic Hölder-smooth extensions, and Appendix G provides additional experiments.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Here, universal means that one method covers the three problem classes. The notion of universality in Nesterov [33] means adaptation to an unknown Hölder smoothness level, which we address in Appendix F for convex $f .$</span></small>

Table 1: Summary of convergence results for different classes of $f .$ “Full” means full batch (deterministic). $\widetilde { O } ( \cdot )$ hides constants and log factors.

<table><tr><td rowspan="2">Algorithm</td><td colspan="3">Problem Class f</td><td rowspan="2">Batch</td><td rowspan="2">Convergence</td><td rowspan="2">Assumptions</td><td rowspan="2">Ref.</td></tr><tr><td>Convex Smooth Lipschitz</td><td></td><td></td></tr><tr><td rowspan="6">Alg. 1</td><td>X</td><td>V</td><td>X</td><td>Full</td><td> $O ( 1 / t )$ </td><td>None</td><td>Thm. 1</td></tr><tr><td>X</td><td>√</td><td>X</td><td> $b _ { k }$ </td><td> $\begin{array} { r } { \widetilde { O } \big ( \textstyle \frac { 1 } { t } + \frac { \sigma ^ { 2 } } { t } \sum _ { k } \frac { 1 } { b _ { k } } \big ) } \end{array}$ </td><td>Asm. 1(a),2</td><td>Thm. 2</td></tr><tr><td>V</td><td>X</td><td>V</td><td>Full</td><td> $\widetilde { O } ( 1 / \sqrt { t } )$ </td><td>Asm. 1(b)</td><td>Cor. 1</td></tr><tr><td></td><td>X</td><td>√</td><td>1</td><td> $\widetilde { O } ( ( 1 + \sigma ) / \sqrt { t } )$ </td><td>Asm. 1(b),2</td><td>Thm. 3</td></tr><tr><td>√</td><td>√</td><td>X</td><td>Full</td><td> $O ( 1 / t )$ </td><td>Asm. 1(b)</td><td>Cor. 2</td></tr><tr><td>V</td><td></td><td>X</td><td>1</td><td> $\widetilde { O } ( 1 / t + \sigma / \sqrt { t } )$ </td><td>Asm. 1(b),2</td><td>Thm. 4</td></tr><tr><td rowspan="4">Alg. 2</td><td></td><td>X</td><td>√</td><td>Full</td><td> $\widetilde { O } ( 1 / \sqrt { t } )$ </td><td> $$\mathrm { A s m . } ~ 3 ; \eta \mathrm { > } \frac { \sqrt { 2 } } { 2 } D$$ </td><td>Cor. 3</td></tr><tr><td>√</td><td>X</td><td>√</td><td>1</td><td> $\widetilde { O } ( ( 1 + \sigma ) / \sqrt { t } )$ </td><td> $\mathrm{Asm.} 2,3; \eta > \frac{\sqrt{2}}{2} D$ </td><td>Thm.5</td></tr><tr><td>√</td><td>V</td><td>X</td><td>Full</td><td> $O ( 1 / t ^ { 2 } )$ </td><td> $$\mathrm { A s m . } ~ 3 ; \eta \mathrm { > } \frac { \sqrt { 2 } } { 2 } D$$ </td><td>Cor. 4</td></tr><tr><td></td><td></td><td>X</td><td>1</td><td> $\widetilde { O } ( 1 / t ^ { 2 } + \sigma / \sqrt { t } )$ </td><td> $\mathrm{Asm.} 2,3; \eta > \frac{\sqrt{2}}{2} D$ </td><td>Thm.6</td></tr></table>

## 1.2 Related Work

**Proximal Gradient Methods.** The PG method (PG) traces back to the splitting algorithms of Lions and Mercier [27] and Passty [36], and is surveyed comprehensively in Parikh and Boyd [35]. Special cases include projected gradient descent [24] (indicator h) and ISTA/FISTA [3] (ℓ<sub>1</sub> regularizer h). For convex smooth $f ,$ the $O ( 1 / t )$ rate is classical and can be accelerated to the optimal $\tilde { O } ( 1 / t ^ { 2 } )$ via Nesterov-type momentum [3, 30, 32]. For convex nonsmooth $f ,$ PG achieves the optimal $O ( 1 / { \sqrt { t } } )$ rate [31]. Nesterov’s universal gradient method [33] achieves near-optimal rates for both smooth and nonsmooth objectives through line search. In the stochastic setting, Lan [20] establishes optimal rates for convex objectives. These results are later extended to nonconvex cases [12, 13].

**Adaptive Gradient Methods.** AdaGrad [8] introduced adaptive step sizes by accumulating squared gradient norms, with popular variants including Adam [19] and AMSGrad [37]. In the non-composite setting $( h = 0 )$ or the constrained setting (h is the indicator function of a convex set), universal accelerated methods [9, 16, 25, 26] improve over AdaGrad by achieving near-optimal rates simultaneously for convex smooth and nonsmooth objectives. For nonconvex objectives, Kavis et al. [17] and Ward et al. [44] provide high-probability guarantees under a bounded-gradient assumption, which is later removed through refined analysis [2, 10, 42]. Extensions to the composite setting (1.1) are less studied and mainly focus on the convex regime. The original AdaGrad [8] handles the composite structure but may converge slowly for smooth f due to the accumulation of squared gradient norms. This issue is later addressed by Joulani et al. [15] and Rodomanov et al. [38], who accumulate norms of gradient differences instead. Nevertheless, these works are restricted to the convex regime, and their step sizes use an estimate of the diameter D, as do accelerated adaptive methods [9, 16, 26] and our Algorithm 2, but not our Algorithm 1. More closely related to our work are AdaGrad+ and AdaACSA [9] for constrained convex problems, whose step sizes are driven by gradient-mapping-type quantities: when h is the indicator function of a convex set, Algorithms 1 and 2 reduce to their scalar versions up to the choice of η (see also [9, Remark 5.5]). Compared with these methods, our work provides several improvements: (i) general composite problems; (ii) one method for all three problem classes, including the nonconvex one; (iii) guarantees for Algorithm 1 with any $\eta > 0$ , whereas both methods in [9] set η proportional to D; and (iv) a simpler analysis. Gradient mappings are also accumulated in the adaptive bilevel method of Antonakopoulos et al. [1], which does not target universality across problem classes. For nonconvex composite problems, we are only aware of Yun et al. [45], who propose a general adaptive PG framework. However, they only provide a rough convergence analysis for non-increasing step sizes, which requires prior knowledge of the smoothness constant, making the method not fully adaptive. A separate line of adaptivity, pioneered by Malitsky and Mishchenko [28], uses step sizes based on local gradient variation, achieving adaptivity to local smoothness without line search. This approach is later extended to the composite setting [21, 22, 29].

## 2 Problem Setup

**Notation and Definitions.** We use $| | \cdot | |$ for the Euclidean norm, $[ a ] _ { + } \; : = \; \operatorname* { m a x } \{ 0 , a \}$ for the positive part, and $\log ( \cdot )$ for the natural logarithm. For a stochastic algorithm, we denote by $\mathbb { E } _ { k } [ \cdot ] : =$ $\mathbb { E } \left[ \cdot \mid \mathcal { F } _ { k - 1 } ^ { \mathbf { \hat { \tau } } } \right]$ the conditional expectation given the σ-algebra $\mathcal { F } _ { k - 1 }$ , which is the expectation given all the information available at step $k .$ We use $\nabla f$ to denote the gradient or a subgradient of $f .$

For a proper, lower-semicontinuous, and convex function $h   :   \mathbb { R } ^ { d }   \to   \mathbb { R } \cup \{ + \infty \}$ , we denote its (effective) domain by dom $\mathbf { \nabla } _ { \mathbf { \nabla } } ( h ) : = \{ x \in \mathbb { R } ^ { d } : h ( x ) < + \infty \}$ and its proximal operator by $\operatorname { p r o x } _ { h } ( \cdot )$ defined as

$$
\operatorname { p r o x } _ { h } ( x ) : = \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { z \in \mathbb { R } ^ { d } } \Big \{ h ( z ) + \frac { 1 } { 2 } \| z - x \| ^ { 2 } \Big \} , \; \forall x \in \mathbb { R } ^ { d } .\tag{2.1}
$$

The proximal operator $\operatorname { p r o x } _ { h } ( \cdot )$ is nonexpansive:

$$
\begin{aligned} { \| \operatorname { p r o x } _ { h } ( x ) - \operatorname { p r o x } _ { h } ( y ) \| \leq \| x - y \| , \: \forall x , y \in \mathbb { R } ^ { d } . } \\ \end{aligned}\tag{2.2}
$$

Throughout the paper, we always assume that the objective function $F$ in (1.1) is bounded from below, and we denote $F ^ { * } : = \operatorname* { i n f } _ { x \in \mathbb { R } ^ { d } } F ( x )$ . If $F$ is convex, we also assume that it attains a global minimizer, which we denote by $\tilde { x ^ { * } \in \operatorname { a r g } \operatorname* { m i n } } _ { x \in \mathbb { R } ^ { d } } F ( x )$ , so that $F ^ { * } = F ( x ^ { * } )$ . When $f$ is nonconvex but differentiable, stationarity is measured via the gradient mapping [13]

$$
\mathcal { G } _ { \eta } ( x ) : = \frac { 1 } { \eta } \big ( x - \operatorname { p r o x } _ { \eta h } ( x - \eta \nabla f ( x ) ) \big ) ,\tag{2.3}
$$

which satisfies $\mathcal { G } _ { \eta } ( x ^ { * } ) = 0$ if and only if $x ^ { * }$ is a stationary point of (1.1).

**Algorithm Design.** Recall that AdaGrad [8] employs adaptive step sizes that accumulate $\| \nabla f ( x _ { k } ) \| ^ { 2 }$ in the denominator. The motivation is that one has $\nabla f \bar { ( } x ^ { * } ) = \bar { 0 }$ for any stationary point $x ^ { * }$ when $h   =   0$ . Consequently, for smooth $f ,$ the accumulated norms $\textstyle \sum _ { i = 1 } ^ { k } \| \nabla f ( x _ { i } ) \| ^ { 2 }$ grow slowly as $\nabla f ( x _ { k } )$ diminishes, making the step size approximately constant. For nonsmooth $f ,$ the subgradient norms may stay bounded away from zero, leading to decreasing step sizes $O ( 1 / { \sqrt { k } } )$

However, this strategy does not directly extend to the composite setting. The reason is that the gradient $\nabla f ( x ^ { * } )$ at a stationary point $x ^ { * }$ of (1.1) is generally nonzero since the first-order optimality condition merely requires $- \widetilde { \nabla f } ( x ^ { * } ) \in \partial h ( x ^ { * } )$ . Hence, accumulating $\| \nabla f ( x _ { k } ) \| ^ { 2 }$ would drive the step size to zero even for smooth $f ,$ which is undesirable. The appropriate stationarity measure in the composite setting is the gradient mapping $\mathcal { G } _ { \eta } ( \cdot ) \: ( 2 . 3 )$ , which reduces to $\nabla f \operatorname { i f } h { \stackrel { \cdot } { = } } 0$ and satisfies $\mathcal { G } _ { \eta } ( x ^ { * } )   =   0$ at any stationary point $x ^ { * }$ of (1.1). Moreover, the update rules in the form of (PG) provide direct access to the gradient mapping $\mathcal { G } _ { k } : = \mathcal { G } _ { \eta _ { k } } ( x _ { k } )$ due to

$$
\mathcal { G } _ { k } = \frac { 1 } { \eta _ { k } } \big ( x _ { k } - \operatorname { p r o x } _ { \eta _ { k } h } ( x _ { k } - \eta _ { k } \nabla f ( x _ { k } ) ) \big ) = \frac { 1 } { \eta _ { k } } ( x _ { k } - x _ { k + 1 } ) .\tag{2.4}
$$

This motivates us to accumulate $\| \mathcal { G } _ { k } \| ^ { 2 }$ in the denominator of step sizes, yielding the following adaptive scheme at iteration $k ;$

$$
\eta _ { k } = \frac { \eta } { S _ { k } } , \quad S _ { k } ^ { 2 } = \gamma ^ { 2 } + \sum _ { j = 1 } ^ { k - 1 } \| \mathcal { G } _ { j } \| ^ { 2 } ,\tag{2.5}
$$

where $\gamma , \eta > 0$ are hyperparameters. Unlike standard AdaGrad, we accumulate up to index $k - 1$ instead of k because $\mathcal { G } _ { k } = ( x _ { k } - x _ { k + 1 } ) / \eta _ { k }$ is not available until the k-th iteration is performed. Note that the step size (2.5) is different from the ones in Joulani et al. [15] and Rodomanov et al. [38], which accumulate squared norms of gradient differences to handle the composite structure. We focus on scalar step sizes for notational simplicity; see Appendix E.2 for a block-diagonal extension.

Applying (2.5), we obtain the adaptive proximal gradient method for solving (1.1), as summarized in Algorithm 1. For stochastic settings, we define the stochastic gradient mapping as

$$
\widetilde { \mathcal { G } } _ { k } : = \frac { 1 } { \eta _ { k } } \big ( x _ { k } - \operatorname { p r o x } _ { \eta _ { k } h } ( x _ { k } - \eta _ { k } g _ { k } ) \big ) = \frac { 1 } { \eta _ { k } } ( x _ { k } - x _ { k + 1 } ) .\tag{2.6}
$$

Then we similarly have $\begin{array} { r } { S _ { k } ^ { 2 } = \gamma ^ { 2 } + \sum _ { j = 1 } ^ { k - 1 } \| \widetilde { \mathcal { G } } _ { j } \| ^ { 2 } } \end{array}$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Adaptive Proximal Gradient Method for Solving (1.1)
Require: $x _ { 1 } \in$ dom $( h ) \}$ ; hyperparameters $\gamma , \eta &gt; 0 ;$ batch sizes $\{ b _ { k } \} _ { k \geq 1 }$ (stochastic setting only).
Initialize $S _ { 1 } : = \gamma .$
for $k = 1 , 2 , \ldots$ . do
Compute $g _ { k }   : =   \nabla f ( x _ { k } )$ (deterministic) or $\begin{array} { r } { g _ { k }   : =   \frac { 1 } { b _ { k } } \sum _ { j = 1 } ^ { b _ { k } } \nabla \ell ( x _ { k } ; \xi _ { k _ { j } } ) } \end{array}$ (stochastic) for ran-
domly sampled $\{ \xi _ { k _ { j } } \} _ { j = 1 } ^ { b _ { k } } .$
Update $\textstyle x _ { k + 1 } : = \operatorname { a r g } \operatorname* { m i n } _ { x \in \mathbb { R } ^ { d } } \left\{ \langle g _ { k } , x \rangle + \frac { S _ { k } } { 2 \eta } \| x - x _ { k } \| ^ { 2 } + h ( x ) \right\}$
Update $S _ { k + 1 } ^ { 2 } = S _ { k } ^ { 2 } \big ( 1 + \| x _ { k + 1 } - x _ { k } \| ^ { 2 } / \eta ^ { 2 } \big )$
end for
</div>

To analyze Algorithm 1, we make the following boundedness assumption on the iterates $\{ x _ { k } \} _ { k \geq 1 }$ Similar boundedness assumptions are widely adopted for the analysis of AdaGrad-type methods in the literature (see, e.g., [8, 9, 15, 16]). In the context of the composite problem (1.1), this assumption holds if, e.g., dom(h) is bounded or the operator arg mi $\operatorname { n } _ { x \in \mathbb { R } ^ { d } } \{ \langle u , x \rangle + h ( x ) \}$ is bounded for all $u \in \mathbb { R } ^ { d } \left[ 1 2 \right]$ , Lemma 2].

**Assumption 1.** There exists a constant $D > 0$ such that $( \mathrm { a } ) \left\| x _ { k + 1 }   -   x _ { k } \right\| \leq D$ for all $k \geq 1$ (bounded steps), and, if F is convex, (b) $\left\| x _ { k } - x ^ { * } \right\| \leq D$ for all $k \geq 1$ (bounded iterates).

Note that while Assumption 1 is used in the analysis, knowledge of the diameter D is not required for implementing Algorithm 1. Part (a), which holds automatically for smooth $f$ in the deterministic setting (see Appendix E), is needed due to the delayed accumulation in (2.5). Since part (b) implies part (a) with 2D in place of D, our results require only part (a) for nonconvex $f$ and only part (b) for convex f. For notational convenience, we define $\widehat { \Delta _ { k } : = F ( x _ { k } ) - F ^ { * } }$

## 3 Convergence Analysis in the Nonconvex Setting

In this section, we study the convergence of Algorithm 1 when $f$ is L-smooth but possibly nonconvex. For ease of presentation, we use $\lesssim$ to hide constants depending only on fixed quantities (e.g., $\vec { L , G , \gamma , \eta , D ) }$ hereafter, $\mathrm { i . e . , } A \lesssim \dot { B }$ if there exists a constant $c > 0$ such that $A \leq c { \bar { B } }$

**Deterministic Setting.** We first consider $g _ { k } : = \nabla f ( x _ { k } )$ . The following theorem, whose proof relies on the boundedness of $\{ \Delta _ { k } \} _ { k \geq 1 }$ , establishes an $O ( \dot { 1 } / \dot { t } )$ stationarity rate for Algorithm 1.

**Theorem 1.** Suppose f is L-smooth. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with $g _ { k } : = \nabla f ( x _ { k } )$ and any $\gamma , \eta > 0 .$ Then for any $t \geq 1$ , we have $\begin{array} { r } { \frac { 1 } { t } \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } \lesssim \frac { 1 } { t } } \end{array}$

**Stochastic Setting.** We proceed to study the case $\begin{array} { r } { g _ { k } : = \frac { 1 } { b _ { k } } \sum _ { j = 1 } ^ { b _ { k } } \nabla \ell ( x _ { k } ; \xi _ { k _ { j } } ) } \end{array}$ for some batch size $b _ { k } \geq 1$ , where the samples $\{ \xi _ { k _ { j } } \}$ are drawn independently of each other and of the past iterates. We first make the following unbiasedness and bounded-variance assumption.

**Assumption 2.** $\mathbb { E } _ { k } [ \nabla \ell ( x _ { k } ; \xi ) ] = \nabla f ( x _ { k } )$ for all $k \geq 1$ , where the expectation is taken w.r.t. the randomness of ξ. Moreover, there exists $\sigma \geq 0$ such that $\mathbb { E } _ { k } [ \| \nabla \ell ( x _ { k } ; \xi ) \tilde { - } \nabla f ( x _ { k } ) \| ^ { 2 } ] \leq \sigma ^ { 2 } ,   \forall k \geq 1$

Analysis of Algorithm 1 in such a stochastic setting is more challenging, because the adaptive step sizes $\{ \eta _ { k } \} _ { k \geq 1 }$ become random variables. A direct consequence is that our deterministic analysis relying on bounding objective gaps is not directly applicable. To see this, while we may still show that the objective gaps $\tilde { \{ \Delta _ { k } \} _ { k \geq 1 } }$ are uniformly bounded in expectation, it is hard to bound

$$
\mathbb { E } \bigg [ \sum _ { k = 2 } ^ { t } \Big ( \frac { 1 } { \eta _ { k } } - \frac { 1 } { \eta _ { k - 1 } } \Big ) \Delta _ { k } \bigg ]
$$

due to the coupling between the two random variables $\textstyle { \frac { 1 } { \eta _ { k } } } - { \frac { 1 } { \eta _ { k - 1 } } }$ and, which is crucial for establishing Theorem 1. This issue regarding randomness in $\{ \eta _ { k } \} _ { k \geq 1 }$ is also identified as the main bottleneck for nonconvex analysis of AdaGrad in non-composite settings [2, 10, 42, 44]. Most of these works handle it by introducing step-size surrogates that are measurable given all historical iterates, which leads to highly involved analyses. Besides, the composite structure of (1.1) introduces additional challenges because in this case $\langle \nabla f ( x _ { k } ) , x _ { k + 1 } - x _ { k } \rangle = - \eta _ { k } \langle \nabla f ( x _ { k } ) , \widetilde { \mathcal { G } } _ { k } \rangle \neq - \eta _ { k } \langle \nabla f ( x _ { k } ) , g _ { k } \rangle$ which makes existing nonconvex analyses for non-composite settings inapplicable.

To overcome this difficulty, we develop a new approach by carefully estimating the sum of inner products between the stochastic noise and iterate differences, which allows us to bound $\mathbb { E } [ S _ { t } ]$ without introducing new surrogates and leads to a substantially simplified analysis. We present this technical ingredient in the following lemma. Note that it does not rely on any conditions on $f$ and hence is applicable across different settings of $f .$

**Lemma 1.** Suppose Assumptions 1(a) and 2 hold. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with batch sizes $\{ b _ { k } \} _ { k \geq 1 }$ and any $\gamma , \eta > 0$ . Then for any $t \geq 1$ ≥ 1 , we have

$$
\mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \langle \nabla f ( x _ { k } ) - g _ { k } , x _ { k + 1 } - x _ { k } \rangle \Big ] \leq \sigma \sqrt { 2 ( \eta ^ { 2 } + D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } .
$$

Using Lemma 1, we can establish convergence to stationary points for Algorithm 1.

**Theorem 2.** Suppose $f$ is L-smooth and Assumptions 1(a) and 2 hold. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with batch sizes $\{ b _ { k } \} _ { k \geq 1 }$ and any $\gamma , \eta > 0$ . Then for any $t \geq 1$ , we have

$$
\Bigg ( \mathbb { E } \Bigg [ \sqrt { \frac { 1 } { t } \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } \Bigg ] \Bigg ) ^ { 2 } \lesssim \frac { 1 } { t } \Bigg ( 1 + \sigma ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } \Bigg ) \Bigg ( 1 + \operatorname { l o g } ^ { 2 } \Bigg ( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \Bigg ) \Bigg ) .\tag{3.1}
$$

**Remark 1.** With unit batch size $b _ { k } \equiv 1$ , the bound in Theorem 2 reduces to $\widetilde { O } \big ( { \textstyle \frac { 1 } { t } } + \sigma ^ { 2 } \big )$ , which only ensures convergence to a neighborhood of a stationary point. This marks a key difference from AdaGrad analysis in the non-composite setting, where unit batch size suffices for convergence to a stationary point [2, 10, 42, 44]. Such behavior is not an artifact of our analysis, as it matches the behavior of PG in the stochastic nonconvex setting [13], whose convergence bound also contains a residual term proportional to $\begin{array} { r } { \frac { \sigma ^ { 2 } } { t } \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \end{array}$ . To ensure convergence to a stationary point, one may take increasing batch sizes, $\mathrm { e . g . , } ~ b _ { k } = \Omega ( \sigma \sqrt { k } )$ , which yields the rate $\begin{array} { r } { \widetilde { O } \big ( \frac { 1 } { t } + \frac { \sigma } { \sqrt { t } } \big ) } \end{array}$ , matching the result of Ghadimi et al. [13].

**Remark 2.** Applying Markov’s inequality to Theorem 2 further gives a high-probability bound: for any $\epsilon \in ( 0 , 1 )$ , with probability at least $\begin{array} { r } { 1 - \epsilon , \frac { 1 } { t } \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } \end{array}$ is at most $1 / \epsilon ^ { 2 }$ times the right-hand side of (3.1) (see Appendix B.3).

## 4 Convergence Analysis in the Convex Setting

In this section, we study the convergence of Algorithm 1 under the condition that $f$ is convex. Leveraging Lemma 1, we show that Algorithm 1 automatically achieves convergence rates matching those of PG for both Lipschitz continuous and smooth $f .$ For brevity, we focus on stochastic settings and fix $b _ { k }   \equiv   1   ( \mathrm { i . e . , } \; \vec { g _ { k } }   =   \nabla \ell ( x _ { k } ; \xi _ { k } ) )$ throughout this section, and the established results easily extend to mini-batch and deterministic settings. Denote $\begin{array} { r } { \bar { x } _ { t } : = \frac { 1 } { t } \sum _ { k = 1 } ^ { t } x _ { k + 1 } . } \end{array}$

**Lipschitz Continuous** $f .$ We establish the following convergence result for the averaged iterate of Algorithm 1 when f is convex and G-Lipschitz continuous.

**Theorem 3.** Suppose f is convex and G-Lipschitz continuous, and Assumptions 1(b) and 2 hold. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with $b _ { k } \equiv 1$ and any $\gamma , \eta > 0$ . Then for any $t \geq 1$ , we have

$$
\mathbb { E } [ F ( \bar { x } _ { t } ) - F ^ { * } ] \lesssim \frac { ( 1 + \sigma ) \sqrt { \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t \big ) } } { \sqrt { t } } .
$$

Setting $\sigma = 0$ in Theorem $^ { 3 , }$ we obtain an $O \big ( \sqrt { \log ( 1 + t ) / t } \big )$ deterministic rate for Algorithm 1.

**Corollary 1.** Suppose $f$ is convex and G-Lipschitz continuous, and Assumption 1(b) holds. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with $g _ { k } = \nabla f ( x _ { k } )$ and any $\gamma , \eta > 0$ . Then for any $t \geq 1$ , it holds that $F ( \bar { x } _ { t } ) - F ^ { * } \lesssim \sqrt { \operatorname { l o g } ( 1 + t ) / t } .$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Adaptive Accelerated Proximal Gradient Method for Solving (1.1)
Require: initial points $y _ { 1 } = z _ { 1 } \in$ dom(h); hyperparameters γ, $\eta &gt; 0 ;$ batch sizes $\{ b _ { k } \} _ { k \geq 1 }$ (stochas-
tic setting only).
Initialize $S _ { 1 } : = \gamma$ and $\alpha _ { 0 } : = 0 .$
for $k = 1 , 2 , \ldots .$ do
Update weight $\begin{array} { r } { \alpha _ { k } : = \frac { 1 + \sqrt { 1 + 4 \alpha _ { k - 1 } ^ { 2 } } } { 2 } ; } \end{array}$ set $\theta _ { k } : = 1 / \alpha _ { k }$
Set $x _ { k } = ( 1 - \theta _ { k } ) y _ { k } + \theta _ { k } z _ { k } ^ { \phantom { \dagger } 2 } .$
Compute $g _ { k }   : =   \nabla f ( x _ { k } )$ (deterministic) or $\textstyle g _ { k } \: : = \: \frac { 1 } { b _ { k } } \sum _ { j = 1 } ^ { b _ { k } } \nabla \ell ( x _ { k } ; \xi _ { k _ { j } } )$ (stochastic) for ran-
domly sampled $\{ \xi _ { k _ { j } } \} _ { j = 1 } ^ { b _ { k } } .$
Update the next iterates $y _ { k + 1 }$ and $z _ { k + 1 }$ via
$z _ { k + 1 } = \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { x \in \mathbb { R } ^ { d } } \Big \{ \langle g _ { k } , x \rangle + \frac { \theta _ { k } S _ { k } } { 2 \eta } \| x - z _ { k } \| ^ { 2 } + h ( x ) \Big \}$ 5.1 ( )
$y _ { k + 1 } = x _ { k } + \theta _ { k } \big ( z _ { k + 1 } - z _ { k } \big )$ 5.2 ( )
Update $\begin{array} { r } { S _ { k + 1 } ^ { 2 } = S _ { k } ^ { 2 } ( 1 + \| z _ { k + 1 } - z _ { k } \| ^ { 2 } / \eta ^ { 2 } ) } \end{array}$
end for
</div>

(5.1)

(5.2)

**Smooth** $f .$ When $f$ is convex and L-smooth, we derive the following convergence result.

**Theorem 4.** Suppose $f$ is convex and L-smooth, and Assumptions $I ( b )$ and 2 hold. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with $b _ { k } \equiv 1$ and any $\gamma , \eta > 0 .$ . Then for any $t \geq 1$ , we have

$$
\mathbb { E } [ F ( \bar { x } _ { t } ) - F ^ { * } ] \lesssim \frac { 1 + \operatorname { l o g } \left( 1 + \sigma \sqrt { t } \right) } { t } + \frac { \sigma \operatorname { l o g } \left( 1 + \sigma \sqrt { t } \right) } { \sqrt { t } } .
$$

Setting $\sigma = 0$ in Theorem 4 leads to an $O ( 1 / t )$ deterministic convergence rate for Algorithm 1.

**Corollary 2.** Suppose $f$ is convex and L-smooth, and Assumption 1(b) holds. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with $g _ { k }   =   \nabla f ( x _ { k } )$ and any $\gamma , \eta   >   0 .$ . Then for any $t \geq 1$ , we have $\widetilde { F } ( \bar { x } _ { t } ) - F ^ { * } \lesssim \widetilde { 1 / t }$

## 5 Acceleration under Convexity and Known Diameter

In this section, we study an accelerated version of Algorithm 1 by combining the accelerated stochastic approximation (AC-SA) algorithm [20] with adaptive step sizes. The resulting method is summarized in Algorithm 2, which extends the scalar AdaACSA [9] to composite problems.

Since the update of the intermediate point $z _ { k + 1 }$ in Algorithm 2 requires solving a proximal subproblem (5.1), we replace Assumption 1 with the boundedness of $\{ z _ { k } \} _ { k \geq 1 } ^ { - }$ throughout this section.

**Assumption 3.** There exists $D > 0$ such that $\left\| z _ { k } - x ^ { * } \right\| \leq D$ for all $k \geq 1$

Under Assumption 3, we also have bounded steps since $\begin{aligned} { \left\| z _ { k + 1 } { - } z _ { k } \right\| \leq \left\| z _ { k + 1 } { - } x ^ { * } \right\| } & { { } { + } \left\| z _ { k } { - } x ^ { * } \right\| \leq 2 D } \\ \end{aligned}$ for all $k \geq 1$ . As in the previous section, we focus on convergence results for Algorithm 2 in stochastic settings and fix the batch size $b _ { k } \equiv 1$ for simplicity. We demonstrate that, when f is convex and the diameter $D$ in Assumption 3 is known, Algorithm 2 preserves a near-optimal convergence rate similar to that of Algorithm 1 if $f$ is Lipschitz continuous. Moreover, it achieves an improved convergence rate for L-smooth $f ,$ which is optimal up to logarithmic factors [20]. A further difference is that while the convergence of Algorithm 1 is measured at the averaged iterate ${ \bar { x } } _ { t } ,$ , that of Algorithm 2 is at the last iterate $y _ { t }$ , which is preferred in practice as it requires no additional computation.

**Lipschitz Continuous** $f .$ We first consider G-Lipschitz continuous $f .$ The following theorem shows that if $\eta > \sqrt { 2 } D / 2 ,$ , then Algorithm 2 achieves a near-optimal convergence rate $\widetilde { O } \big ( ( 1 + \sigma ) / \sqrt { t } \big )$

**Theorem 5.** Suppose f is convex and G-Lipschitz continuous, and Assumptions 2 and 3 hold. Let $\{ y _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 2 with $b _ { k } \equiv 1 ,   \gamma > 0 ,$ , and $\eta > \sqrt { 2 } D / 2 .$ . Then for any $t \geq 1$ , we have

$$
\mathbb { E } [ F ( y _ { t + 1 } ) - F ^ { * } ] \lesssim \frac { 1 + \sigma } { \sqrt { t } } \sqrt { \operatorname { l o g } \left( 1 + ( 1 + \sigma ^ { 2 } ) t ^ { 3 } \right) } .
$$

Setting $\sigma = 0$ in Theorem 5, we obtain a deterministic rate $O { \bigl ( } { \sqrt { \log ( 1 + t ) / t } } { \bigr ) }$ for Algorithm 2.

**Corollary 3.** Suppose f is convex and G-Lipschitz continuous, and Assumption 3 holds. Let $\{ y _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 2 with $g _ { k } = \nabla f ( x _ { k } ) ,   \gamma > 0$ , and $\eta > \sqrt { 2 } D / 2$ . Then for any $t \geq 1$ , it holds that $F ( y _ { t + 1 } ) - F ^ { * } \lesssim \sqrt { \operatorname { l o g } ( 1 + t ) / t } .$

**Smooth** f. When f is convex and L-smooth, we show in the upcoming theorem that Algorithm 2 achieves a near-optimal convergence rate if $\eta > \sqrt { 2 } D / 2$ . This rate can be significantly faster than that of Algorithm 1, particularly when the noise level $\sigma ^ { ' 2 }$ is small.

**Theorem 6.** Suppose f is convex and L-smooth, and Assumptions 2 and 3 hold. Let $\{ y _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 2 with $b _ { k } \equiv 1 ,   \gamma > 0 ,$ , and $\eta > \sqrt { 2 } D / 2 .$ Then for any $t \geq 1$ , we have

$$
\mathbb { E } [ F ( y _ { t + 1 } ) - F ^ { * } ] \lesssim \frac { 1 + \operatorname { l o g } \left( 1 + \sigma t ^ { 3 / 2 } \right) } { t ^ { 2 } } + \frac { \sigma \operatorname { l o g } \left( 1 + \sigma t ^ { 3 / 2 } \right) } { \sqrt { t } } .
$$

Setting $\sigma = 0$ in Theorem 6, we derive an optimal deterministic rate $O \big ( 1 / t ^ { 2 } \big )$ for Algorithm 2.

**Corollary 4.** Suppose f is convex and L-smooth, and Assumption 3 holds. Let $\{ y _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 2 with $g _ { k }   =   \nabla f ( x _ { k } ) , \; \gamma   >   0 ,$ , and $\eta > \sqrt { 2 } D / 2 .$ . Then for any $t \geq 1$ , it holds that $\dot { F } ( y _ { t + 1 } ) - F ^ { * } \lesssim 1 / t ^ { \tilde { 2 } }$

**Remark 3.** The condition $\eta > \sqrt { 2 } D / 2$ ensures that, in our bound on $\mathbb { E } [ S _ { t + 1 } ]$ , the term $- \eta S _ { t + 1 }$ from the adaptive step sizes dominates the term $\textstyle { \frac { D ^ { 2 } } { 2 \eta } } S _ { t + 1 }$ from the telescoping distances (see Appendix D.1). Note that accelerated AdaGrad-type methods including [9, 16, 26] also need η proportional to D. This condition $\eta > \sqrt { 2 } D / 2$ is only for theoretical analysis. Empirically, Algorithm 2 also converges for η less than $\sqrt { 2 } D / 2$ , as shown in Appendix G.5.

**Remark 4.** While Algorithm 2 achieves accelerated convergence guarantees for convex objectives, whether it converges to stationary points of smooth nonconvex objectives at the optimal rate remains an open question. Establishing such guarantees while preserving the accelerated rates in the convex case is an interesting direction for future research.

## 6 Experiments

In this section, we conduct numerical experiments on the nonconvex support vector machine (SVM) problem [43] with $\ell _ { 1 }$ regularization and box constraints:

$$
\operatorname* { m i n } _ { x \in [ - R , R ] ^ { d } } F ( x ) : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left[ 1 - \operatorname { t a n h } \left( b _ { i } \left\langle x , a _ { i } \right\rangle \right) \right] + \frac { \mu } { 2 } \| x \| _ { 2 } ^ { 2 } + \lambda \| x \| _ { 1 } ,\tag{6.1}
$$

where $( a _ { i } , b _ { i } )   \in   \mathbb { R } ^ { d }   \times   \{ - 1 , 1 \}$ denotes the i-th sample with feature vector $a _ { i }   \in   \mathbb { R } ^ { d }$ and label $b _ { i } \in \{ - 1 , 1 \}$ . This problem fits into the composite formulation (1.1) by defining

$$
f : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left[ 1 - \operatorname { t a n h } \left( b _ { i } \left\langle \cdot , a _ { i } \right\rangle \right) \right] + \frac { \mu } { 2 } \| \cdot \| _ { 2 } ^ { 2 } , \quad h : = \lambda \| \cdot \| _ { 1 } + \iota _ { [ - R , R ] ^ { d } } ( \cdot ) ,
$$

where $\iota _ { [ - R , R ] ^ { d } } ( \cdot )$ denotes the indicator function of the set $[ - R , R ] ^ { d }$ . Moreover, since dom(h) is bounded, Assumptions 1 and 3 are satisfied for Algorithms 1 and 2, respectively. All experiments were conducted on an Apple M4 Pro CPU.

For all experiments on (6.1), we set the box parameter to $R = 5 0$ and the regularization parameters to $\mu = \lambda \stackrel { \cdot } { = } 1 0 ^ { - 3 }$ . Since the objective function F in (6.1) is nonconvex, we measure the performance of algorithms using the norm of the gradient mapping $\mathcal { G } ( \cdot ) : = \mathcal { G } _ { 1 } ( \cdot ) = x - \operatorname { p r o x } _ { h } \left( \tilde { x } - \nabla f ( x ) \right)$ Furthermore, due to the separability of the $\ell _ { 1 }$ -norm and the box constraints, the proximal operator of h can be computed efficiently by first applying the soft-thresholding operator and then projecting onto the box constraints.

**Comparison in Deterministic Settings.** We first compare the full-batch implementations of three methods on the MNIST dataset [23]: Algorithm 1, Algorithm 2, and the proximal gradient (PG) method. We convert the dataset into a binary classification task by assigning digits 0–5 to label −1 and digits 6–9 to label +1. Our goal is to assess the robustness of these methods under different step-size schemes. For Algorithms 1 and 2, we fix $\gamma = 1$ and vary $\eta \in \{ 1 , 1 0 , 1 0 0 \}$ . For PG, we use constant step sizes $\tilde { \eta _ { k } \equiv \alpha \in \{ 0 . 1 / L , 1 / L , 1 0 / L \} }$ (classical theory suggests that $\alpha = 1 / L$ is a safe choice [13]). Each method is run for 10,000 iterations, using the same initial point for a fair comparison.

![](images/page_8_chart_0.jpg)

(a) Algorithm 1

![](images/page_8_chart_2.jpg)

(b) Algorithm 2

![](images/page_8_chart_4.jpg)

(c) PG

Figure 1: Evolution of $\| \mathcal { G } ( x ) \|$ for solving the nonconvex SVM problem (6.1) on the MNIST dataset in the deterministic setting.

![](images/page_8_chart_7.jpg)

(a) ∥G(x<sub>t</sub>)∥

![](images/page_8_chart_9.jpg)

(b) $\textstyle { \frac { 1 } { t } } \sum _ { k = 1 } ^ { t }$ ∥G(xk)∥

![](images/page_8_chart_11.jpg)

(c) Test accuracy

Figure 2: Effect of batch size on Algorithm 1 for solving the nonconvex SVM problem (6.1) on the a9a dataset. Here, $b = 1 \%$ means the gradient batch size is 1% of the training set size.

Figure 1 shows the evolution of the gradient mapping norm for all three methods under different step-size schemes. We observe that PG converges when the step size is $1 / L$ or smaller, but may diverge for larger values such as $1 0 / L .$ In contrast, Algorithm 1 exhibits fast and robust convergence to stationary points across all tested values of $\eta ,$ supporting Theorem 1 and highlighting the advantage of adaptive step sizes. Moreover, Algorithm 2 shows slower decay of the gradient mapping norm across all tested values of η compared to Algorithm 1, which indicates that Algorithm 2 may be less effective in the nonconvex setting (see also Remark 4).

**Effect of Batch Size.** We next investigate the effect of batch size on the performance of Algorithm 1 in the stochastic setting. Specifically, we use the a9a dataset [6] and randomly split it into a training set (80% of the samples) and a test set (the remaining 20%). We fix the hyperparameters $\gamma = 1$ and $\eta = 1 0 ,$ , and consider five constant batch sizes $b \in \{ 0 . 1 \%$ , 1%, 10%, 50%, 100%} of the training set size. For fairness, we run Algorithm 1 with each batch size for 1000 epochs (i.e., full passes over the training data), so that all configurations use the same total number of gradient evaluations.

Figure 2 illustrates the evolution of the last-iterate and averaged gradient mapping norms, as well as the test accuracy, for different batch sizes. As shown in plots (a) and (b), both the last-iterate and averaged gradient mapping norms decrease faster (in terms of epochs) when larger batch sizes are used. In contrast, plot (c) indicates that smaller batch sizes yield faster improvements in test accuracy during the early stages of training. This suggests a trade-off between optimization efficiency and generalization performance when selecting the batch size.

**Additional Experiments.** Appendix G reports experiments on logistic regression; comparisons with AdaGrad-Norm, coordinate-wise AdaGrad, the methods in [38], DoG [14], and DoWG [18] in both deterministic and mini-batch settings; and sensitivity tests on the hyperparameters.

## 7 Conclusion

We proposed an adaptive proximal gradient method for solving composite optimization problems, where one component is a simple convex function and the other belongs to one of the three classes: nonconvex smooth, convex nonsmooth, or convex smooth. The method is characterized by an adaptive step size that accumulates historical gradient mapping norms in the denominator, replacing the gradient norms used in standard AdaGrad to better accommodate the composite structure. We showed that the method converges across all three problem classes without any modification or knowledge of problem-related parameters, achieving rates matching those of proximal gradient methods up to logarithmic factors in both deterministic and stochastic settings. For the convex case, we further developed an accelerated variant that retains near-optimal rates for convex nonsmooth objectives and achieves an improved rate of $\widetilde { O } ( 1 / t ^ { 2 } + \sigma / \sqrt { t } )$ for convex smooth objectives. To handle the randomness of the adaptive step sizes in the stochastic setting, we developed new technical tools to bound cumulative inner products between the stochastic noise and iterate differences, which are applicable across all three problem classes and enable simplified convergence analyses. Our experiments validate the theoretical findings and demonstrate the practical competitiveness of the proposed algorithms compared with classical proximal gradient methods.

Several directions remain open. The logarithmic factors in our convergence rates arise from bounding the growth of the denominator in the adaptive step sizes, and it is unclear whether they can be removed by a sharper analysis or a modified algorithm. Another challenging open direction is to develop an adaptive accelerated method that simultaneously achieves optimal convergence rates across all three problem classes without modifications or knowledge of problem-related parameters, thereby unifying the universality of the first algorithm we proposed with the accelerated rates of the second. Finally, further potential improvements include relaxing the boundedness assumptions beyond deterministic smooth settings, and removing the condition $\eta > \sqrt { 2 } D / 2$ in the analysis of the accelerated method.

## Acknowledgments and Disclosure of Funding

This work was supported by the Wallenberg AI, Autonomous Systems and Software Program (WASP) funded by the Knut and Alice Wallenberg Foundation.

## References

[1] K. Antonakopoulos, S. Sabach, L. Viano, M. Hong, and V. Cevher. Adaptive bilevel optimization. ACM/IMS Journal of Data Science, 2(2):1–29, 2025. doi: 10.1145/3728478.

[2] A. Attia and T. Koren. SGD with AdaGrad stepsizes: Full adaptivity with high probability to unknown parameters, unbounded gradients and affine variance. In International Conference on Machine Learning, pages 1147–1171. PMLR, 2023.

[3] A. Beck and M. Teboulle. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. SIAM Journal on Imaging Sciences, 2(1):183–202, 2009.

[4] J. Berkson. Application of the logistic function to bio-assay. Journal of the American Statistical Association, 39(227):357–365, 1944.

[5] E. Candès and B. Recht. Exact matrix completion via convex optimization. Communications of the ACM, 55(6):111–119, 2012.

[6] C.-C. Chang and C.-J. Lin. LIBSVM: A library for support vector machines. ACM Transactions on Intelligent Systems and Technology, 2(3):27, 2011.

[7] C. Cortes and V. Vapnik. Support-vector networks. Machine Learning, 20(3):273–297, 1995.

[8] J. Duchi, E. Hazan, and Y. Singer. Adaptive subgradient methods for online learning and stochastic optimization. Journal of Machine Learning Research, 12:2121–2159, 2011.

[9] A. Ene, H. L. Nguyen, and A. Vladu. Adaptive gradient methods for constrained convex optimization and variational inequalities. arXiv preprint arXiv:2007.08840, 2020.

[10] M. Faw, I. Tziotis, C. Caramanis, A. Mokhtari, S. Shakkottai, and R. Ward. The power of adaptivity in SGD: Self-tuning step sizes with unbounded gradients and affine variance. In Conference on Learning Theory, pages 313–355. PMLR, 2022.

[11] S. Ghadimi and G. Lan. Stochastic first- and zeroth-order methods for nonconvex stochastic programming. SIAM Journal on Optimization, 23(4):2341–2368, 2013.

[12] S. Ghadimi and G. Lan. Accelerated gradient methods for nonconvex nonlinear and stochastic programming. Mathematical Programming, 156(1-2):59–99, 2016.

[13] S. Ghadimi, G. Lan, and H. Zhang. Mini-batch stochastic approximation methods for nonconvex stochastic composite optimization. Mathematical Programming, 155(1-2):267–305, 2016.

[14] M. Ivgi, O. Hinder, and Y. Carmon. DoG is SGD’s best friend: A parameter-free dynamic step size schedule. In International Conference on Machine Learning, pages 14465–14499. PMLR, 2023.

[15] P. Joulani, A. Raj, A. György, and C. Szepesvári. A simpler approach to accelerated optimization: iterative averaging meets optimism. In International Conference on Machine Learning, pages 4984–4993. PMLR, 2020.

[16] A. Kavis, K. Levy, F. Bach, and V. Cevher. UniXGrad: A universal, adaptive algorithm with optimal guarantees for constrained optimization. In Advances in Neural Information Processing Systems, volume 32, 2019.

[17] A. Kavis, K. Levy, and V. Cevher. High probability bounds for a class of nonconvex algorithms with AdaGrad stepsize. In International Conference on Learning Representations, 2022.

[18] A. Khaled, K. Mishchenko, and C. Jin. DoWG unleashed: An efficient universal parameter-free gradient descent method. In Advances in Neural Information Processing Systems, volume 36, 2023.

[19] D. Kingma and J. Ba. Adam: A method for stochastic optimization. In International Conference on Learning Representations, 2015.

[20] G. Lan. An optimal method for stochastic composite optimization. Mathematical Programming, 133(1-2):365–397, 2012.

[21] P. Latafat, A. Themelis, and P. Patrinos. On the convergence of adaptive first order methods: proximal gradient and alternating minimization algorithms. In 6th Annual Learning for Dynamics & Control Conference, pages 197–208. PMLR, 2024.

[22] P. Latafat, A. Themelis, L. Stella, and P. Patrinos. Adaptive proximal algorithms for convex optimization under local Lipschitz continuity of the gradient. Mathematical Programming, 213 (1-2):433–471, 2025.

[23] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11):2278–2324, 1998.

[24] E. Levitin and B. Polyak. Constrained minimization methods. USSR Computational Mathematics and Mathematical Physics, 6(5):1–50, 1966.

[25] K. Levy. Online to offline conversions, universality and adaptive minibatch sizes. In Advances in Neural Information Processing Systems, volume 30, 2017.

[26] K. Levy, A. Yurtsever, and V. Cevher. Online adaptive methods, universality and acceleration. In Advances in Neural Information Processing Systems, volume 31, 2018.

[27] P.-L. Lions and B. Mercier. Splitting algorithms for the sum of two nonlinear operators. SIAM Journal on Numerical Analysis, 16(6):964–979, 1979.

[28] Y. Malitsky and K. Mishchenko. Adaptive gradient descent without descent. In International Conference on Machine Learning, pages 6702–6712. PMLR, 2020.

[29] Y. Malitsky and K. Mishchenko. Adaptive proximal gradient method for convex optimization. In Advances in Neural Information Processing Systems, volume 37, 2024.

[30] Y. Nesterov. A method for solving the convex programming problem with convergence rate O(1/k<sup>2</sup>). Dokl. Akad. Nauk SSSR, 269:543–547, 1983.

[31] Y. Nesterov. Introductory Lectures on Convex Optimization: A Basic Course. Springer Science & Business Media, 2003.

[32] Y. Nesterov. Gradient methods for minimizing composite functions. Mathematical Programming, 140(1):125–161, 2013.

[33] Y. Nesterov. Universal gradient methods for convex optimization problems. Mathematical Programming, 152(1-2):381–404, 2015.

[34] F. Orabona. Normalized gradients for all. arXiv preprint arXiv:2308.05621, 2023.

[35] N. Parikh and S. Boyd. Proximal algorithms. Foundations and Trends in Optimization, 1(3): 127–239, 2014.

[36] G. Passty. Ergodic convergence to a zero of the sum of monotone operators in Hilbert space. Journal of Mathematical Analysis and Applications, 72(2):383–390, 1979.

[37] S. Reddi, S. Kale, and S. Kumar. On the convergence of Adam and beyond. In International Conference on Learning Representations, 2018.

[38] A. Rodomanov, X. Jiang, and S. Stich. Universality of AdaGrad stepsizes for stochastic optimization: Inexact oracle, acceleration and variance reduction. In Advances in Neural Information Processing Systems, volume 37, 2024.

[39] R. Tibshirani. Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society Series B: Statistical Methodology, 58(1):267–288, 1996.

[40] T. Tieleman and G. Hinton. Lecture 6.5—RMSProp: Divide the gradient by a running average of its recent magnitude. Coursera: Neural Networks for Machine Learning, 2012.

[41] P. Tseng. A modified forward-backward splitting method for maximal monotone mappings. SIAM Journal on Control and Optimization, 38(2):431–446, 2000.

[42] B. Wang, H. Zhang, Z. Ma, and W. Chen. Convergence of AdaGrad for non-convex objectives: Simple proofs and relaxed assumptions. In Conference on Learning Theory, pages 161–190. PMLR, 2023.

[43] X. Wang, S. Ma, D. Goldfarb, and W. Liu. Stochastic quasi-Newton methods for nonconvex stochastic optimization. SIAM Journal on Optimization, 27(2):927–956, 2017.

[44] R. Ward, X. Wu, and L. Bottou. AdaGrad stepsizes: Sharp convergence over nonconvex landscapes. Journal of Machine Learning Research, 21:1–30, 2020.

[45] J. Yun, A. Lozano, and E. Yang. Adaptive proximal gradient methods for structured neural networks. In Advances in Neural Information Processing Systems, volume 34, 2021.

[46] M. Zeiler. ADADELTA: An adaptive learning rate method. arXiv preprint arXiv:1212.5701, 2012.

## A Auxiliary Lemmas

Here, we introduce some auxiliary lemmas used throughout our analyses. These results are technical tools for solving certain classes of scalar inequalities or bounding sums of specific forms.

**Lemma 2.** Let $a , b \geq 0 . \; I f x ^ { 2 } \leq a x + b ,$ then $x ^ { 2 } \leq a ^ { 2 } + 2 b .$

**Lemma 3.** Let $a , x > 0$ and $b \in$ R. $\mathit { I f }   x \leq a$ log $x + b ,$ then $x \leq 2 a$ log $2a - 2a + 2b$

Proof. Applying the basic inequality log $u \leq u - 1$ with $u = x / ( 2 a )$ gives

$$
\log x \leq \frac{x}{2a} + \log 2a - 1,
$$

which together with $x \leq$ a log $x + b$ implies that

$$
x \leq \frac{x}{2} + a \log 2a - a + b.
$$

We obtain the desired result after rearranging the terms.

**Lemma 4.** Let $a > 0 ,   x \geq 1$ and $b \geq 0 . \; I f x \leq a { \sqrt { \log x } } + b ,$ then $x \leq 2a\sqrt{\log(a^2 + 1)} + 2b + 1$

Proof. Plugging $u = x / a ^ { 2 }$ into log $u \leq u - 1$ gives

$$
\operatorname { l o g } x \leq \frac { x } { a ^ { 2 } } + \operatorname { l o g } a ^ { 2 } - 1 \leq \frac { x } { a ^ { 2 } } + \operatorname { l o g } ( a ^ { 2 } + 1 ) ,
$$

which, combined with $x \leq a { \sqrt { \log x } } + b$ and ${ \sqrt { A + B } } \leq { \sqrt { A } } + { \sqrt { B } }$ for any A, $B > 0$ , implies

$$
x \leq a \sqrt { \frac { x } { a ^ { 2 } } + \operatorname { l o g } ( a ^ { 2 } + 1 ) } + b \leq \sqrt { x } + a \sqrt { \operatorname { l o g } ( a ^ { 2 } + 1 ) } + b .
$$

Solving the above inequality with Lemma 2 gives the desired result.

**Lemma 5.** Let $\{ a _ { k } \} _ { k \geq 1 }$ be a nonnegative sequence and define $\begin{array} { r } { A _ { k } = A _ { 0 } + \sum _ { i = 1 } ^ { k } a _ { i } } \end{array}$ with $A _ { 0 } > 0$ Suppose there exists $\bar { C } > 0$ such that $a _ { k } \leq C A _ { k - 1 } \mathit { f o r }$ all $k \geq 1$ . Then the following inequalities hold for all $t \geq 1 ;$

$$
2 ( \sqrt { A _ { t } } - \sqrt { A _ { 0 } } ) \leq \sum _ { k = 1 } ^ { t } \frac { a _ { k } } { \sqrt { A _ { k - 1 } } } \leq ( 1 + \sqrt { 1 + C } ) ( \sqrt { A _ { t } } - \sqrt { A _ { 0 } } ) ,\tag{A.1}
$$

$$
\sum _ { k = 1 } ^ { t } \frac { a _ { k } } { A _ { k - 1 } } \leq ( 1 + C ) \operatorname { l o g } \frac { A _ { t } } { A _ { 0 } } .\tag{A.2}
$$

Proof. Firstly, we know from $A _ { 0 } > 0$ that the two s<u>umm</u>ations in (A.1<u>) and</u> $(\mathrm { A } . 2 )$ are well-defined. Using the identity $a _ { k } = A _ { k } - A _ { k - 1 } = ( \sqrt { A _ { k } } + \sqrt { A _ { k - 1 } } ) ( \sqrt { A _ { k } } - \sqrt { A _ { k - 1 } } )$ and $\sqrt { A _ { k } } \geq \sqrt { A _ { k - 1 } }$ we obtain

$$
\frac { a _ { k } } { \sqrt { A _ { k - 1 } } } = \Big ( 1 + \frac { \sqrt { A _ { k } } } { \sqrt { A _ { k - 1 } } } \Big ) ( \sqrt { A _ { k } } - \sqrt { A _ { k - 1 } } ) \geq 2 ( \sqrt { A _ { k } } - \sqrt { A _ { k - 1 } } ) .\tag{A.3}
$$

On the other hand, under the assumption $a _ { k } \leq C A _ { k - 1 }$ , we have

$$
\frac { \sqrt { A _ { k } } } { \sqrt { A _ { k - 1 } } } = \sqrt { 1 + \frac { a _ { k } } { A _ { k - 1 } } } \leq \sqrt { 1 + C } ,
$$

which implies that

$$
\frac { a _ { k } } { \sqrt { A _ { k - 1 } } } \leq ( 1 + \sqrt { 1 + C } ) ( \sqrt { A _ { k } } - \sqrt { A _ { k - 1 } } ) .\tag{A.4}
$$

Summing (A.3) and (A.4) over $k = 1 , \ldots , t$ gives (A.1).

We proceed to prove (A.2). Firstly, it follows from $a _ { k } \leq C A _ { k - 1 }$ that

$$
A _ { k } = A _ { k - 1 } + a _ { k } \leq ( 1 + C ) A _ { k - 1 } ,
$$

which implies that

$$
\frac{a_{k}}{A_{k - 1}} \leq (1 + C)\frac{a_{k}}{A_{k}}.\tag{A.5}
$$

Since the function log x is concave, we know that

$$
\operatorname { l o g } A _ { k } - \operatorname { l o g } A _ { k - 1 } \geq \operatorname { l o g } ^ { \prime } ( A _ { k } ) ( A _ { k } - A _ { k - 1 } ) = \frac { a _ { k } } { A _ { k } } .
$$

Applying the above inequality to (A.5) and summing over $k = 1 , \ldots , t$ leads to

$$
\begin{aligned} { \sum _ { k = 1 } ^ { t } \frac { a _ { k } } { A _ { k - 1 } } \leq } & { { } ( 1 + C ) \sum _ { k = 1 } ^ { t } \frac { a _ { k } } { A _ { k } } \leq ( 1 + C ) \sum _ { k = 1 } ^ { t } ( \operatorname { l o g } A _ { k } - \operatorname { l o g } A _ { k - 1 } ) } \\ { = } & { { } ( 1 + C ) ( \operatorname { l o g } A _ { t } - \operatorname { l o g } A _ { 0 } ) = ( 1 + C ) \operatorname { l o g } \frac { A _ { t } } { A _ { 0 } } . } \\ \end{aligned}
$$

The proof is complete.

## B Proofs for Section 3

We first introduce the following classical descent lemma for PG-type updates, which serves as a starting point for our analysis in this section. Its proof can be found in the literature (see, e.g., [35]). We provide a proof here for completeness.

**Lemma 6.** Suppose f is L-smooth. Let $\{ x _ { k } \} _ { k \geq 1 }$ be the sequence generated by the iterative scheme (PG). Then for any $k \geq 1$ , it holds that

$$
F ( x _ { k + 1 } ) \leq F ( x _ { k } ) + \langle \nabla f ( x _ { k } ) - g _ { k } , x _ { k + 1 } - x _ { k } \rangle - \frac { 1 } { \eta _ { k } } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } + \frac { L } { 2 } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } .
$$

Proof. From the optimality condition of (PG), we have

$$
0 \in g _ { k } + \frac { 1 } { \eta _ { k } } ( x _ { k + 1 } - x _ { k } ) + \partial h ( x _ { k + 1 } ) ,
$$

which, together with the convexity of h, implies that

$$
h ( x ) \geq h ( x _ { k + 1 } ) + \Big \langle g _ { k } + \frac { 1 } { \eta _ { k } } ( x _ { k + 1 } - x _ { k } ) , x _ { k + 1 } - x \Big \rangle , \: \forall x \in \mathbb { R } ^ { d } .\tag{B.1}
$$

Setting $x = x _ { k }$ in (B.1) and rearranging the terms gives

$$
h ( x _ { k + 1 } ) \leq h ( x _ { k } ) - \langle g _ { k } , x _ { k + 1 } - x _ { k } \rangle - \frac { 1 } { \eta _ { k } } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } .\tag{B.2}
$$

On the other hand, it follows from the L-smoothness of $f$ that

$$
f ( x _ { k + 1 } ) \leq f ( x _ { k } ) + \langle \nabla f ( x _ { k } ) , x _ { k + 1 } - x _ { k } \rangle + \frac { L } { 2 } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } .\tag{B.3}
$$

Combining (B.2) and (B.3) leads to the desired result, which completes the proof.

To prove Theorem 1, we also need the following lemma, which shows that the objective values at the iterates produced by Algorithm 1 are uniformly upper bounded. Recall that $\Delta _ { t } \stackrel { \circ } { : = } F ( x _ { t } ) - F ^ { * }$ Lemma 7. Suppose f is L-smooth and Assumption 1 holds. Let $\{ x _ { k } \} _ { k \geq 1 }$ be the iterates generated by Algorithm 1 with full gradient $g _ { k } : = \nabla f ( x _ { k } )$ and any $\gamma , \eta > 0$ . Then for any $t \geq 1$ , we have

$$
\Delta _ { t } \leq M : = \Delta _ { 1 } + \Big [ L ( \eta ^ { 2 } + D ^ { 2 } ) \operatorname { l o g } \frac { L \eta } { 2 \gamma } + \frac { L D ^ { 2 } } { 2 } \Big ] _ { + } .
$$

Proof. Firstly, since $g _ { k } = \nabla f ( x _ { k } )$ and $\| x _ { k + 1 } - x _ { k } \| = \eta _ { k } \| \mathcal { G } _ { k } \|$ , we obtain from Lemma 6 that

$$
\begin{aligned} { F ( x _ { k + 1 } ) } & { { } \leq F ( x _ { k } ) - \frac { 1 } { \eta _ { k } } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } + \frac { L } { 2 } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } } \\ { } & { { } = F ( x _ { k } ) - \eta _ { k } \| \mathcal { G } _ { k } \| ^ { 2 } + \frac { L \eta _ { k } ^ { 2 } } { 2 } \| \mathcal { G } _ { k } \| ^ { 2 } . } \\ \end{aligned}\tag{B.4}
$$

To proceed, summing (B.4) over $k = 1 , \ldots , t$ and subtracting $F ^ { * }$ from both sides yields

$$
\Delta _ { t + 1 } \leq \Delta _ { 1 } + \sum _ { k = 1 } ^ { t } \Big ( \frac { L } { 2 } - \frac { 1 } { \eta _ { k } } \Big ) \eta _ { k } ^ { 2 } \| \mathcal { G } _ { k } \| ^ { 2 } .\tag{B.5}
$$

We consider two cases. Firstly, if $\begin{array} { r } { S _ { 1 } = \gamma > \frac { L \eta } { 2 } } \end{array}$ , then it follows that

$$
\frac { 1 } { \eta _ { k } } = \frac { S _ { k } } { \eta } \geq \frac { S _ { 1 } } { \eta } > \frac { L } { 2 } , \: \forall k \geq 1 ,
$$

which implies that $\Delta _ { t + 1 } \leq \Delta _ { 1 } \leq M$ for all $t \geq 1$ . Otherwise, if $\begin{array} { r } { \dot { \gamma } \leq \frac { L \eta } { 2 } } \end{array}$ , then $t ^ { * } : = \operatorname* { m a x } \{ k \in [ t ]$ $L / 2 \geq 1 / \eta _ { k } \}$ is well-defined and hence $\begin{array} { r } { S _ { t ^ { * } } \leq \frac { L \eta } { 2 } } \end{array}$ . For $k > t ^ { * }$ , we know from the definition of $t ^ { * }$ that $L / 2 \dot { \leq 1 / \eta _ { k } }$ . Therefore, it follows from (B.5) that

$$
\Delta _ { t + 1 } \leq \Delta _ { 1 } + \sum _ { k = 1 } ^ { t ^ { * } } \eta _ { k } ^ { 2 } \Big ( \frac { L } { 2 } - \frac { 1 } { \eta _ { k } } \Big ) \| \mathcal { G } _ { k } \| ^ { 2 } \leq \Delta _ { 1 } + \frac { L } { 2 } \sum _ { k = 1 } ^ { t ^ { * } } \eta _ { k } ^ { 2 } \| \mathcal { G } _ { k } \| ^ { 2 } = \Delta _ { 1 } + \frac { L \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t ^ { * } } \frac { \| \mathcal { G } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } .\tag{B.6}
$$

From Assumption 1, we know that

$$
\| \mathcal { G } _ { k } \| ^ { 2 } = \frac { \| x _ { k + 1 } - x _ { k } \| ^ { 2 } } { \eta _ { k } ^ { 2 } } \leq \frac { D ^ { 2 } } { \eta _ { k } ^ { 2 } } = \frac { D ^ { 2 } } { \eta ^ { 2 } } S _ { k } ^ { 2 } , \; \forall k \geq 1 .
$$

Applying (A.2) in Lemma 5 with $a _ { k } : = \| \mathcal { G } _ { k } \| ^ { 2 } , A _ { k } : = S _ { k + 1 } ^ { 2 }$ , and $C : = D ^ { 2 } / \eta ^ { 2 }$ , we derive from (B.6) that

$$
\begin{aligned} { \Delta _ { t + 1 } \leq } & { { } \Delta _ { 1 } + \frac { L \eta ^ { 2 } } { 2 } \Big ( \sum _ { k = 1 } ^ { t ^ { * } - 1 } \frac { \| \mathcal { G } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } + \frac { \| \mathcal { G } _ { t ^ { * } } \| ^ { 2 } } { S _ { t ^ { * } } ^ { 2 } } \Big ) } \\ { \leq } & { { } \Delta _ { 1 } + \frac { L \eta ^ { 2 } } { 2 } \Big ( 1 + \frac { D ^ { 2 } } { \eta ^ { 2 } } \Big ) \operatorname { l o g } \frac { S _ { t ^ { * } } ^ { 2 } } { S _ { 1 } ^ { 2 } } + \frac { L D ^ { 2 } } { 2 } } \\ { \leq } & { { } \Delta _ { 1 } + L ( \eta ^ { 2 } + D ^ { 2 } ) \operatorname { l o g } \frac { L \eta } { 2 \gamma } + \frac { L D ^ { 2 } } { 2 } , } \\ \end{aligned}
$$

where the last inequality follows from $\begin{array} { r } { S _ { t ^ { * } } \leq \frac { L \eta } { 2 } } \end{array}$ and $S _ { 1 } = \gamma$ . The proof is thus complete. □

In the stochastic setting, for notational convenience, we denote the stochastic noises as

$$
\delta _ { k , j } : = \nabla f ( x _ { k } ) - \nabla \ell ( x _ { k } ; \xi _ { k _ { j } } ) , \quad \delta _ { k } : = \frac { 1 } { b _ { k } } \sum _ { j = 1 } ^ { b _ { k } } \delta _ { k , j } = \nabla f ( x _ { k } ) - g _ { k } .
$$

Then it follows from the independence among the batch samples $\{ \xi _ { k _ { j } } \} _ { j = 1 } ^ { b _ { k } }$ 1 and Assumption 2 that

$$
\mathbb { E } _ { k } \bigg [ \bigg \| \sum _ { j = 1 } ^ { b _ { k } } \delta _ { k , j } \bigg \| ^ { 2 } \bigg ] = \sum _ { i , j = 1 } ^ { b _ { k } } \mathbb { E } _ { k } \big [ \langle \delta _ { k , i } , \delta _ { k , j } \rangle \big ] = \sum _ { j = 1 } ^ { b _ { k } } \mathbb { E } _ { k } \big [ \| \delta _ { k , j } \| ^ { 2 } \big ] \leq \sigma ^ { 2 } b _ { k } ,
$$

where to obtain the second equality, we used $\mathbb { E } _ { k } \big [ \langle \delta _ { k , i } , \delta _ { k , j } \rangle \big ] = \big \langle \mathbb { E } _ { k } \big [ \delta _ { k , i } \big ] , \mathbb { E } _ { k } \big [ \delta _ { k , j } \big ] \big \rangle = 0$ for $i \neq j$ due to the independence between $\delta _ { k , i }$ and $\delta _ { k , j }$ . This further implies that

$$
\mathbb { E } _ { k } \big [ \| \delta _ { k } \| ^ { 2 } \big ] = \mathbb { E } _ { k } \bigg [ \bigg \| \frac { 1 } { b _ { k } } \sum _ { j = 1 } ^ { b _ { k } } \delta _ { k , j } \bigg \| ^ { 2 } \bigg ] = \frac { 1 } { b _ { k } ^ { 2 } } \mathbb { E } _ { k } \bigg [ \bigg \| \sum _ { j = 1 } ^ { b _ { k } } \delta _ { k , j } \bigg \| ^ { 2 } \bigg ] \leq \frac { \sigma ^ { 2 } } { b _ { k } } .\tag{B.7}
$$

## B.1 Proof of Theorem 1

As shown in Appendix E.1, the iterates of Algorithm 1 satisfy Assumption 1(a) with a constant D that depends only on $\Delta _ { 1 } , L , \gamma$ , and $\eta .$ Therefore, we use this D below and apply Lemma 7. We start by rearranging (B.4) to obtain

$$
\| \mathcal { G } _ { k } \| ^ { 2 } \leq \frac { 1 } { \eta _ { k } } ( F ( x _ { k } ) - F ( x _ { k + 1 } ) ) + \frac { L } { 2 } \eta _ { k } \| \mathcal { G } _ { k } \| ^ { 2 } = \frac { 1 } { \eta _ { k } } ( \Delta _ { k } - \Delta _ { k + 1 } ) + \frac { L } { 2 } \eta _ { k } \| \mathcal { G } _ { k } \| ^ { 2 } .\tag{B.8}
$$

Summing (B.8) over $k = 1 , \ldots , t$ leads to

$$
\begin{aligned} { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } & { { } \leq \frac { \Delta _ { 1 } } { \eta _ { 1 } } + \sum _ { k = 2 } ^ { t } \Big ( \frac { 1 } { \eta _ { k } } - \frac { 1 } { \eta _ { k - 1 } } \Big ) \Delta _ { k } - \frac { \Delta _ { t + 1 } } { \eta _ { t } } + \frac { L } { 2 } \sum _ { k = 1 } ^ { t } \eta _ { k } \| \mathcal { G } _ { k } \| ^ { 2 } } \\ { } & { { } \leq \frac { M } { \eta _ { 1 } } + M \sum _ { k = 2 } ^ { t } \Big ( \frac { 1 } { \eta _ { k } } - \frac { 1 } { \eta _ { k - 1 } } \Big ) + \frac { L } { 2 } \sum _ { k = 1 } ^ { t } \eta _ { k } \| \mathcal { G } _ { k } \| ^ { 2 } } \\ { } & { { } = \frac { M } { \eta _ { t } } + \frac { L } { 2 } \sum _ { k = 1 } ^ { t } \eta _ { k } \| \mathcal { G } _ { k } \| ^ { 2 } = \frac { M } { \eta } S _ { t } + \frac { L \eta } { 2 } \sum _ { k = 1 } ^ { t } \frac { \| \mathcal { G } _ { k } \| ^ { 2 } } { S _ { k } } , } \\ \end{aligned}\tag{B.9}
$$

where we used $\Delta _ { k } \leq M$ and $\begin{array} { r } { \frac { 1 } { \eta _ { k } } - \frac { 1 } { \eta _ { k - 1 } } \geq 0 } \end{array}$ since $\eta _ { k }$ is non-increasing. Applying (A.1) in Lemma 5 with $a _ { k } : = \| \mathcal { G } _ { k } \| ^ { 2 } , A _ { k } : = S _ { k + 1 } ^ { 2 }$ , and $C : = D ^ { 2 } / \eta ^ { 2 }$ , we further derive from (B.9) that

$$
\begin{aligned} { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } & { { } \leq \frac { M } { \eta } \sqrt { \gamma ^ { 2 } + \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } + \frac { L \eta } { 2 } \bigg ( 1 + \sqrt { 1 + D ^ { 2 } / \eta ^ { 2 } } \bigg ) \Bigg ( \sqrt { \gamma ^ { 2 } + \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } - \gamma \Bigg ) } \\ { } & { { } \leq \frac { M \gamma } { \eta } + \frac { M } { \eta } \sqrt { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } + \frac { L \eta } { 2 } \big ( 2 + D / \eta \big ) \sqrt { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } } \\ { } & { { } = \frac { M \gamma } { \eta } + \Big ( \frac { M } { \eta } + L \eta + \frac { L D } { 2 } \Big ) \sqrt { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } , } \\ \end{aligned}\tag{B.10}
$$

where we used the basic inequality ${ \sqrt { a + b } } \leq { \sqrt { a } } + { \sqrt { b } }$ to obtain the second inequality. Solving (B.10) with Lemma 2 gives

$$
\sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } \leq \Big ( \frac { M } { \eta } + L \eta + \frac { L D } { 2 } \Big ) ^ { 2 } + \frac { 2 M \gamma } { \eta } ,
$$

which completes the proof after dividing by t.

## B.2 Proof of Lemma 1

Firstly, note from the Cauchy–Schwarz inequality and the definition of $\widetilde { \mathcal { G } } _ { k } \: ( 2 . 6 )$ that

$$
\sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \leq \sum _ { k = 1 } ^ { t } \| \delta _ { k } \| \| x _ { k + 1 } - x _ { k } \| = \eta \sum _ { k = 1 } ^ { t } \| \delta _ { k } \| \frac { \| \widetilde { \mathcal { G } } _ { k } \| } { S _ { k } } .
$$

Taking expectations on both side<u>s of the abov</u>e inequality and applying the Cauchy–Schwarz inequality for expectations $| \mathbb { E } [ X Y ] | \leq \sqrt { \mathbb { E } [ X ^ { 2 } ] \mathbb { E } [ Y ^ { 2 } ] }$ , we further obtain

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \Big ] \leq } & { { } \eta \sum _ { k = 1 } ^ { t } \mathbb { E } \Big [ \| \delta _ { k } \| \frac { \| \widetilde { \mathcal { G } } _ { k } \| } { S _ { k } } \Big ] \leq \eta \sum _ { k = 1 } ^ { t } \sqrt { \mathbb { E } [ \| \delta _ { k } \| ^ { 2 } ] \mathbb { E } \Big [ \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \Big ] } } \\ { \leq } & { { } \sigma \eta \sum _ { k = 1 } ^ { t } \frac { 1 } { \sqrt { b _ { k } } } \sqrt { \mathbb { E } \Big [ \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \Big ] } \leq \sigma \eta \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \sqrt { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \Big ] } , } \\ \end{aligned}\tag{B.11}
$$

where we used (B.7) to obtain the third inequality, and the last one follows from the Cauchy–Schwarz inequality. Applying (A.2) in Lemma 5 with $a _ { k } : = \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } , A _ { k } : = S _ { k + 1 } ^ { 2 }$ , and $C : = D ^ { 2 } / \eta ^ { 2 }$ to bound $\textstyle \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } }$ , we derive from (B.11) that

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \Big ] \leq } & { { } \sigma \eta \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } \sqrt { \Big ( 1 + \frac { D ^ { 2 } } { \eta ^ { 2 } } \Big ) \mathbb { E } \Big [ \operatorname { l o g } \frac { S _ { t + 1 } ^ { 2 } } { \gamma ^ { 2 } } \Big ] } } } \\ { \leq } & { { } \sigma \sqrt { 2 ( \eta ^ { 2 } + D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } , } \\ \end{aligned}
$$

where the last inequality follows from Jensen’s inequality applied to the concave function $\log ( \cdot )$ . The proof is now complete.

## B.3 Proof of Theorem 2

We start by applying Lemma 6 and $\| x _ { k + 1 } - x _ { k } \| = \eta _ { k } \| \widetilde { \mathcal { G } } _ { k } \|$ to obtain

$$
F ( x _ { k + 1 } ) \leq F ( x _ { k } ) + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle - \eta _ { k } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } + \frac { L \eta _ { k } ^ { 2 } } { 2 } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } .\tag{B.12}
$$

Subtracting $F ^ { * }$ from both sides of (B.12) and rearranging the terms, we have

$$
\eta _ { k } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } \leq \Delta _ { k } - \Delta _ { k + 1 } + \frac { L \eta _ { k } ^ { 2 } } { 2 } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle .\tag{B.13}
$$

Summing (B.13) over $k = 1 , \ldots , t$ yields

$$
\begin{aligned} { \eta \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } } \leq } & { { } \Delta _ { 1 } - \Delta _ { t + 1 } + \frac { L \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle } \\ { \leq } & { { } \Delta _ { 1 } + \frac { L } { 2 } ( \eta ^ { 2 } + D ^ { 2 } ) \operatorname { l o g } \frac { S _ { t + 1 } ^ { 2 } } { \gamma ^ { 2 } } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle , } \\ \end{aligned}\tag{B.14}
$$

where the second inequality follows by applying (A.2) in Lemma 5 with $a _ { k } : = \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } ,   A _ { k } : = S _ { k + 1 } ^ { 2 }$ and $C : = D ^ { 2 } / \eta ^ { 2 }$

Next, we bound $\mathbb { E } [ S _ { t + 1 } ]$ . Applying (A.1) in Lemma 5 to the LHS of (B.14) gives

$$
2 \eta ( S _ { t + 1 } - \gamma ) \leq \eta \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } } \leq \Delta _ { 1 } + L ( \eta ^ { 2 } + D ^ { 2 } ) \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle .\tag{B.15}
$$

For brevity, let $\begin{array} { l } { \kappa _ { t } : = \frac { \sigma } { 4 \gamma \eta } \sqrt { 2 ( \eta ^ { 2 } + D ^ { 2 } ) \sum _ { k = 1 } ^ { t } 1 / b _ { k } } } \\ \end{array}$ . Taking expectation on both sides of (B.15) and applying Lemma 1, we derive after rearranging the terms that

$$
\begin{aligned} { \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } & { { } \leq 1 + \frac { \Delta _ { 1 } } { 2 \gamma \eta } + \frac { L } { 2 \gamma \eta } ( \eta ^ { 2 } + D ^ { 2 } ) \mathbb { E } \bigg [ \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } \bigg ] + 2 \kappa _ { t } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } \\ { } & { { } \leq 1 + \frac { \Delta _ { 1 } } { 2 \gamma \eta } + \frac { L } { 2 \gamma \eta } ( \eta ^ { 2 } + D ^ { 2 } ) \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] + \kappa _ { t } \bigg ( 1 + \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] \bigg ) } \\ { } & { { } = 1 + \frac { \Delta _ { 1 } } { 2 \gamma \eta } + \kappa _ { t } + \bigg ( \frac { L } { 2 \gamma \eta } ( \eta ^ { 2 } + D ^ { 2 } ) + \kappa _ { t } \bigg ) \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] , } \\ \end{aligned}\tag{B.16}
$$

where the second inequality follows from the concavity of $\log ( \cdot )$ and the basic inequality ${ \sqrt { x } } \leq$ ${ \textstyle { \frac { 1 } { 2 } } ( 1 + x ) }$ . Solving (B.16) via Lemma 3, we conclude that

$$
\mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] \leq \bigg ( \frac { L } { \gamma \eta } ( \eta ^ { 2 } + D ^ { 2 } ) + 2 \kappa _ { t } \bigg ) \operatorname { l o g } \bigg ( \frac { L } { \gamma \eta } ( \eta ^ { 2 } + D ^ { 2 } ) + 2 \kappa _ { t } \bigg ) + 2 + \frac { \Delta _ { 1 } } { \gamma \eta } - \frac { L } { \gamma \eta } ( \eta ^ { 2 } + D ^ { 2 } ) ,
$$

which leads to the following after omitting the constants $\{ \gamma , \eta , D , L , \Delta _ { 1 } \}$

$$
\mathbb { E } [ S _ { t + 1 } ] \lesssim 1 + \left( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \right) \operatorname { l o g } { \left( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \right) } .\tag{B.17}
$$

From the nonexpansiveness of the proximal operator (2.2), we have

$$
\| \mathcal { G } _ { k } { - } \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } = \frac { 1 } { \eta _ { k } ^ { 2 } } \big \| \operatorname { p r o x } _ { \eta _ { k } h } ( x _ { k } { - } \eta _ { k } g _ { k } ) { - } { \operatorname { p r o x } } _ { \eta _ { k } h } \left( x _ { k } { - } \eta _ { k } \nabla f ( x _ { k } ) \right) \big \| ^ { 2 } \leq \| g _ { k } { - } \nabla f ( x _ { k } ) \| ^ { 2 } = \| \delta _ { k } \| ^ { 2 } .
$$

(B.18)

Therefore, we obtain from the basic inequalities $\| u   +   v \| ^ { 2 } \leq 2 \| u \| ^ { 2 }   +   2 \| v \| ^ { 2 }$ and ${ \sqrt { a + b } } \leq { \sqrt { a } } + { \sqrt { b } } ,$ together with (B.18), that

$$
\begin{aligned} { \mathbb { E } \Bigg [ \sqrt { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } \Bigg ] \leq } & { { } \mathbb { E } \Bigg [ \sqrt { 2 \sum _ { k = 1 } ^ { t } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } + 2 \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } - \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } \Bigg ] } \\ { \leq } & { { } \sqrt { 2 } \mathbb { E } \Bigg [ \sqrt { \sum _ { k = 1 } ^ { t } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } \Bigg ] + \mathbb { E } \Bigg [ \sqrt { 2 \sum _ { k = 1 } ^ { t } \| \delta _ { k } \| ^ { 2 } } \Bigg ] } \\ { \leq } & { { } \sqrt { 2 } \mathbb { E } [ S _ { t + 1 } ] + \sqrt { 2 \sum _ { k = 1 } ^ { t } \mathbb { E } [ \| \delta _ { k } \| ^ { 2 } ] } \leq \sqrt { 2 } \mathbb { E } [ S _ { t + 1 } ] + \sigma \sqrt { 2 \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } , } \\ \end{aligned}\tag{B.19}
$$

where we used $\begin{array} { r } { S _ { k } ^ { 2 } = \gamma ^ { 2 } + \sum _ { j = 1 } ^ { k - 1 } \| \widetilde { \mathcal { G } } _ { j } \| ^ { 2 } } \end{array}$ and the concavity of $\sqrt { \cdot }$ to derive the third inequality, and the last one follows from (B.7).

Squaring both sides of (B.19) and using $( a + b ) ^ { 2 } \leq 2 a ^ { 2 } + 2 b ^ { 2 }$ together with (B.17), we obtain

$$
\begin{aligned} { \Bigg ( \mathbb { E } \Bigg [ \sqrt { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } \Bigg ] \Bigg ) ^ { 2 } } & { { } \leq 4 \big ( \mathbb { E } [ S _ { t + 1 } ] \big ) ^ { 2 } + 4 \sigma ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \\ { } & { { } \lesssim \Bigg ( 1 + \sigma ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } \Bigg ) \Bigg ( 1 + \operatorname { l o g } ^ { 2 } \Bigg ( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \Bigg ) \Bigg ) . } \\ \end{aligned}
$$

Then Theorem 2 follows by dividing both sides by t.

Finally, we establish the high-probability bound in Remark 2 through Markov’s inequality $\mathbb { P } ( X \geq$ $a ) \leq { \dot { \mathbb { E } } } [ X ] / a$ for any nonnegative random variable X and $a > 0$ , which is equivalent to

$$
\mathbb { P } \big ( X ^ { 2 } \leq a ^ { 2 } \big ) \geq 1 - \mathbb { E } [ X ] / a .
$$

Given $\epsilon \in ( 0 , 1 )$ , setting $a : = \mathbb { E } [ X ] / \epsilon$ in the above inequality gives

$$
\mathbb { P } \big ( X ^ { 2 } \leq ( \mathbb { E } [ X ] ) ^ { 2 } / \epsilon ^ { 2 } \big ) \geq 1 - \epsilon .\tag{B.20}
$$

Letting $X : = \sqrt { \textstyle \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } }$ in (B.20), we obtain from (B.19) that, with probability at least $1 - \epsilon ,$

$$
\begin{aligned} { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } \leq } & { { } \frac { \left( \mathbb { E } \Big [ \sqrt { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } } \Big ] \right) ^ { 2 } } { \epsilon ^ { 2 } } \leq \frac { 4 \big ( \mathbb { E } \big [ S _ { t + 1 } \big ] \big ) ^ { 2 } + 4 \sigma ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } { \epsilon ^ { 2 } } } \\ { \lesssim } & { { } \frac { 1 } { \epsilon ^ { 2 } } \Bigg [ 1 + \operatorname { l o g } ^ { 2 } \Bigg ( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \Bigg ) + \sigma ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } \Bigg ( 1 + \operatorname { l o g } ^ { 2 } \Bigg ( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \frac { 1 } { b _ { k } } } \Bigg ) \Bigg ) \Bigg ] , } \\ \end{aligned}
$$

where we used (B.17) and the basic inequality $(a + b)^{2} \leq 2a^{2} + 2b^{2}$ to obtain the last inequality.

## C Proofs for Section 4

The following lemma provides descent properties for PG-type algorithms under the convexity of $f ,$ which serve as starting points for our analysis in this section. Recall that $\Delta _ { k } : = F ( x _ { k } ) - F ^ { * }$

**Lemma 8.** Suppose f in (1.1) is convex. Let $\{ x _ { k } \} _ { k \geq 1 }$ be the sequence generated by the iterative scheme (PG). Then for any $k \geq 1$ , we have the following results:

(i). If f is G-Lipschitz continuous, then

$$
\begin{aligned} { \Delta _ { k + 1 } \leq } & { { } \frac { 1 } { 2 \eta _ { k } } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } \big ) - \frac { 1 } { 2 \eta _ { k } } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } } \\ { } & { { } + 2 G \| x _ { k } - x _ { k + 1 } \| + \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle . } \\ \end{aligned}\tag{C.1}
$$

(ii). If f is L-smooth, then

$$
\begin{aligned} { \Delta _ { k + 1 } \leq } & { { } \frac { 1 } { 2 \eta _ { k } } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } \big ) + \frac { 1 } { 2 } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \| x _ { k + 1 } - x _ { k } \| ^ { 2 } } \\ { } & { { } + \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle . } \\ \end{aligned}\tag{C.2}
$$

Proof. We start by using the convexity of $f$ to obtain

$$
\begin{aligned} { \Delta _ { k } } & { { } = f ( x _ { k } ) - f ( x ^ { * } ) + h ( x _ { k } ) - h ( x ^ { * } ) } \\ { } & { { } \leq \langle \nabla f ( x _ { k } ) , x _ { k } - x ^ { * } \rangle + h ( x _ { k } ) - h ( x ^ { * } ) } \\ { } & { { } = \langle \nabla f ( x _ { k } ) , x _ { k } - x _ { k + 1 } \rangle + \langle g _ { k } , x _ { k + 1 } - x ^ { * } \rangle + \langle \delta _ { k } , x _ { k + 1 } - x ^ { * } \rangle + h ( x _ { k } ) - h ( x ^ { * } ) . } \\ \end{aligned}\tag{C.3}
$$

We first prove the Lipschitz continuous case (i). To this end, we bound the first term on the RHS of (C.3) via the convexity of f and $\| \nabla f ( x _ { k + 1 } ) \| \leq G$ as follows

$$
\begin{aligned} { \langle \nabla f ( x _ { k } ) , x _ { k } - x _ { k + 1 } \rangle } & { { } = \langle \nabla f ( x _ { k + 1 } ) , x _ { k } - x _ { k + 1 } \rangle + \langle \nabla f ( x _ { k } ) - \nabla f ( x _ { k + 1 } ) , x _ { k } - x _ { k + 1 } \rangle } \\ { } & { { } \leq f ( x _ { k } ) - f ( x _ { k + 1 } ) + \| \nabla f ( x _ { k } ) - \nabla f ( x _ { k + 1 } ) \| \| x _ { k } - x _ { k + 1 } \| } \\ { } & { { } \leq f ( x _ { k } ) - f ( x _ { k + 1 } ) + 2 G \| x _ { k } - x _ { k + 1 } \| . } \\ \end{aligned}\tag{C.4}
$$

For the second term in (C.3), plugging $x = x ^ { * }$ into (B.1) and rearranging the terms yields

$$
\begin{aligned} { } & { { } \langle g _ { k } , x _ { k + 1 } - x ^ { * } \rangle \leq \frac { 1 } { \eta _ { k } } \langle x _ { k } - x _ { k + 1 } , x _ { k + 1 } - x ^ { * } \rangle + h ( x ^ { * } ) - h ( x _ { k + 1 } ) } \\ { = } & { { } \frac { 1 } { 2 \eta _ { k } } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x _ { k } \| ^ { 2 } \big ) + h ( x ^ { * } ) - h ( x _ { k + 1 } ) , } \\ \end{aligned}\tag{C.5}
$$

where we used the identity $2 \langle a - b , b - c \rangle = \| a - c \| ^ { 2 } - \| a - b \| ^ { 2 } - \| b - c \| ^ { 2 }$ for the equality. To bound the third term in (C.3), we decompose

$$
\langle \delta _ { k } , x _ { k + 1 } - x ^ { * } \rangle = \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle .\tag{C.6}
$$

Applying (C.4), (C.5), and (C.6) to (C.3), we obtain

$$
\begin{aligned} { \Delta _ { k } \leq } & { { } \frac { 1 } { 2 \eta _ { k } } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } \big ) - \frac { 1 } { 2 \eta _ { k } } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } + 2 G \| x _ { k } - x _ { k + 1 } \| } \\ { } & { { } + \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle + \Delta _ { k } - \Delta _ { k + 1 } , } \\ \end{aligned}
$$

which simplifies to (C.1).

We proceed to prove (ii) for L-smooth f. In this case, we can obtain a tighter bound for the first term on the RHS of (C.3) using

$$
\langle \nabla f ( x _ { k } ) , x _ { k } - x _ { k + 1 } \rangle \leq f ( x _ { k } ) - f ( x _ { k + 1 } ) + \frac { L } { 2 } \| x _ { k } - x _ { k + 1 } \| ^ { 2 } .\tag{C.7}
$$

Then (C.2) follows after plugging (C.7), (C.5), and (C.6) into (C.3). The proof is now complete.

In both theorem proofs below, Assumption 1(b) implies $\left\| x _ { k + 1 } - x _ { k } \right\| \leq \left\| x _ { k + 1 } - x ^ { * } \right\| + \left\| x _ { k } - x ^ { * } \right\| \leq$ 2D, so Lemma 1 applies with 2D in place of D.

## C.1 Proof of Theorem 3

We first establish a bound for $\mathbb { E } [ S _ { t + 1 } ]$ . To this end, note from the G-Lipschitz continuity of f that

$$
\begin{aligned} { f ( x _ { k + 1 } ) } & { { } \leq f ( x _ { k } ) + G \| x _ { k + 1 } - x _ { k } \| , } \\ { - \langle \nabla f ( x _ { k } ) , x _ { k + 1 } - x _ { k } \rangle } & { { } \leq \| \nabla f ( x _ { k } ) \| \| x _ { k + 1 } - x _ { k } \| \leq G \| x _ { k + 1 } - x _ { k } \| . } \\ \end{aligned}
$$

Summing up the above two inequalities gives

$$
f ( x _ { k + 1 } ) \leq f ( x _ { k } ) + \langle \nabla f ( x _ { k } ) , x _ { k + 1 } - x _ { k } \rangle + 2 G \| x _ { k + 1 } - x _ { k } \| .\tag{C.8}
$$

Combining (C.8) and (B.1) with $x = x _ { k }$ , we obtain

$$
\begin{aligned} { } & { { } F ( x _ { k + 1 } ) = f ( x _ { k + 1 } ) + h ( x _ { k + 1 } ) } \\ { \leq } & { { } f ( x _ { k } ) + h ( x _ { k } ) - \frac { 1 } { \eta _ { k } } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } + 2 G \| x _ { k + 1 } - x _ { k } \| + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle } \\ { = } & { { } F ( x _ { k } ) - \eta _ { k } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } + 2 G \eta _ { k } \| \widetilde { \mathcal { G } } _ { k } \| + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle , } \\ \end{aligned}\tag{C.9}
$$

where we used $\| x _ { k + 1 } - x _ { k } \| = \eta _ { k } \| \widetilde { \mathcal { G } } _ { k } \|$ to obtain the last equality. Rearranging the terms in (C.9) and noting $\eta _ { k } = \eta / S _ { k }$ gives

$$
\eta \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } } \leq F ( x _ { k } ) - F ( x _ { k + 1 } ) + 2 G \eta \frac { \| \widetilde { \mathcal { G } } _ { k } \| } { S _ { k } } + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle .\tag{C.10}
$$

Summing (C.10) over $k = 1 , \ldots , t$ and applying (A.1) in Lemma 5 yields

$$
\begin{aligned} { 2 \eta ( S _ { t + 1 } - \gamma ) } & { { } \leq \eta \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } } } \\ { } & { { } \leq F ( x _ { 1 } ) - F ( x _ { t + 1 } ) + 2 G \eta \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| } { S _ { k } } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle } \\ { } & { { } \leq \Delta _ { 1 } + 2 G \eta \sqrt { t } \sqrt { \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle , } \\ \end{aligned}\tag{C.11}
$$

where the last inequality follows from $F ( x _ { t + 1 } ) \geq F ^ { * }$ and the Cauchy–Schwarz inequality. Taking expectation on both sides of (C.11) and using the concavity of $\sqrt { \cdot }$ , we obtain

$$
\mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] \leq 1 + \frac { \Delta _ { 1 } } { 2 \gamma \eta } + \frac { G \sqrt { t } } { \gamma } \mathbb { E } \Bigg [ \sqrt { \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } } \Bigg ] + \frac { 1 } { 2 \gamma \eta } \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \Big ]\tag{C.12}
$$

$$
\leq 1 + \frac { \Delta _ { 1 } } { 2 \gamma \eta } + \frac { G \sqrt { t } } { \gamma } \sqrt { \mathbb { E } \bigg [ \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \bigg ] + \frac { 1 } { 2 \gamma \eta } \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \Big ] } .
$$

Applying (A.2) in Lemma 5 and Lemma 1 with $b _ { k } = 1$ to (C.12) yields

$$
\begin{aligned} { \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } & { { } \leq 1 + \frac { \Delta _ { 1 } } { 2 \gamma \eta } + \frac { G \sqrt { t } } { \gamma } \sqrt { \bigg ( 1 + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \bigg ) \mathbb { E } \bigg [ \operatorname { l o g } \frac { S _ { t + 1 } ^ { 2 } } { \gamma ^ { 2 } } \bigg ] } + \frac { \sigma } { 2 \gamma \eta } \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) t } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } \\ { } & { { } \leq 1 + \frac { \Delta _ { 1 } } { 2 \gamma \eta } + \frac { 2 G + \sigma } { 2 \gamma \eta } \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) t } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } , } \\ \end{aligned}
$$

where the last inequality follows from the concavity of log(·). Solving the above inequality via Lemma 4, we obtain

$$
\mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] \leq \frac { 2 G + \sigma } { \gamma \eta } \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) t } \sqrt { \operatorname { l o g } \bigg ( \frac { ( 2 G + \sigma ) ^ { 2 } ( \eta ^ { 2 } + 4 D ^ { 2 } ) t } { 2 \gamma ^ { 2 } \eta ^ { 2 } } + 1 \bigg ) } + 3 + \frac { \Delta _ { 1 } } { \gamma \eta } ,
$$

which leads to the following after omitting the constants $\{ \gamma , \eta , D , G , \Delta _ { 1 } \}$

$$
\mathbb { E } [ S _ { t + 1 } ] \lesssim 1 + ( 1 + \sigma ) \sqrt { t \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t \big ) } \lesssim ( 1 + \sigma ) \sqrt { t \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t \big ) } .\tag{C.13}
$$

Next, we estimate E $\textstyle [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } ]$ by using the bound on $\mathbb { E } [ S _ { t + 1 } ]$ . Firstly, by omitting the negative term in (C.1), we obtain

$$
\begin{aligned} { \Delta _ { k + 1 } \leq } & { { } \frac { 1 } { 2 \eta _ { k } } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } \big ) + 2 G \eta \frac { \| \widetilde { \mathcal { G } } _ { k } \| } { S _ { k } } } \\ { } & { { } + \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle . } \\ \end{aligned}\tag{C.14}
$$

Summing (C.14) over $k = 1 , \ldots , t$ and noting that

$$
\begin{aligned} { } & { { } \sum _ { k = 1 } ^ { t } \frac { 1 } { 2 \eta _ { k } } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } \big ) } \\ { = } & { { } \frac { \| x _ { 1 } - x ^ { * } \| ^ { 2 } } { 2 \eta _ { 1 } } + \sum _ { k = 2 } ^ { t } \Big ( \frac { 1 } { 2 \eta _ { k } } - \frac { 1 } { 2 \eta _ { k - 1 } } \Big ) \| x _ { k } - x ^ { * } \| ^ { 2 } - \frac { \| x _ { t + 1 } - x ^ { * } \| ^ { 2 } } { 2 \eta _ { t } } } \\ { \leq } & { { } \frac { D ^ { 2 } } { 2 \eta _ { 1 } } + D ^ { 2 } \sum _ { k = 2 } ^ { t } \Big ( \frac { 1 } { 2 \eta _ { k } } - \frac { 1 } { 2 \eta _ { k - 1 } } \Big ) = \frac { D ^ { 2 } } { 2 \eta _ { t } } , } \\ \end{aligned}\tag{C.15}
$$

we obtain

$$
\sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \leq \frac { D ^ { 2 } } { 2 \eta } S _ { t } + 2 G \eta \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| } { S _ { k } } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle .\tag{C.16}
$$

Taking expectation on both sides of (C.16) and noting that $\mathbb { E } _ { k } [ \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle ] = 0$ for all $k \geq 1$ due to the unbiasedness of $g _ { k }$ , we have

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \Big ] } & { { } \leq \frac { D ^ { 2 } } { 2 \eta } \mathbb { E } [ S _ { t } ] + 2 G \eta \mathbb { E } \bigg [ \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| } { S _ { k } } \bigg ] + \mathbb { E } \bigg [ \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \bigg ] } \\ { } & { { } \leq \frac { D ^ { 2 } } { 2 \eta } \mathbb { E } [ S _ { t + 1 } ] + 2 G \eta \sqrt { t } \sqrt { \mathbb { E } \bigg [ \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \bigg ] } + \mathbb { E } \bigg [ \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \bigg ] } \\ { } & { { } \leq \frac { D ^ { 2 } } { 2 \eta } \mathbb { E } [ S _ { t + 1 } ] + 2 G \eta \sqrt { t } \sqrt { \Big ( 1 + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \Big ) \mathbb { E } \bigg [ \operatorname { l o g } \frac { S _ { t + 1 } ^ { 2 } } { \gamma ^ { 2 } } \bigg ] } } \\ { } & { { } \quad + \sigma \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) t } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } \\ { } & { { } \leq \frac { D ^ { 2 } } { 2 \eta } \mathbb { E } [ S _ { t + 1 } ] + ( 2 G + \sigma ) \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) t } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } , } \\ \end{aligned}\tag{C.17}
$$

where the second inequality follows from the Cauchy–Schwarz inequality and the concavity of $\sqrt { \cdot } ,$ the third one follows from $(\mathrm { A } . 2 )$ in Lemma $5$ and Lemma 1 with $b _ { k } \equiv 1$ , and the last one follows from the concavity of $\log ( \cdot )$ . Finally, applying (C.13) to (C.17) and hiding fixed constants, we obtain

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \Big ] \lesssim } & { { } ( 1 + \sigma ) \sqrt { t \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t \big ) } + ( 1 + \sigma ) \sqrt { t \operatorname { l o g } \Big ( 1 + ( 1 + \sigma ) \sqrt { t \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t \big ) } \Big ) } } \\ { \lesssim } & { { } ( 1 + \sigma ) \sqrt { t \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t \big ) } , } \\ \end{aligned}
$$

where the last inequality follows from log $\begin{array} { r } { \left( 1 + ( 1 + \sigma ^ { 2 } ) t \right) \leq ( 1 + \sigma ^ { 2 } ) t \leq ( 1 + \sigma ) ^ { 2 } t } \end{array}$ . This together with the convexity of $\dot { F }$ implies that

$$
\mathbb { E } [ F ( \bar { x } _ { t } ) - F ^ { * } ] \leq \frac { 1 } { t } \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \Big ] \lesssim \frac { ( 1 + \sigma ) \sqrt { \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t \big ) } } { \sqrt { t } } .
$$

The proof is now complete.

## C.2 Proof of Theorem 4

We start by summing (C.2) over $k = 1 , \ldots , t$ and noting $\| x _ { k + 1 } - x _ { k } \| = \eta \| \widetilde { \mathcal { G } } _ { k } \| / S _ { k }$ to obtain

$$
\begin{aligned} { \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \leq } & { { } \sum _ { k = 1 } ^ { t } \frac { 1 } { 2 \eta _ { k } } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } \big ) + \frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } } \\ { } & { { } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle } \\ { \leq } & { { } \frac { D ^ { 2 } } { 2 \eta } S _ { t } + \frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle , } \\ \end{aligned}
$$

where the second inequality follows from (C.15).

(C.18)

To bound the second term on the RHS of (C.18), we consider two cases. Firstly, if $S _ { 1 } : = \gamma > L \eta$ then it follows that

$$
\frac { 1 } { \eta _ { k } } = \frac { S _ { k } } { \eta } \geq \frac { S _ { 1 } } { \eta } > L , \; \forall k \geq 1 ,
$$

which further implies

$$
\frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \leq 0 .
$$

Otherwise, $\operatorname { i f } \gamma \leq L \eta ,$ then $t ^ { * } : = \operatorname* { m a x } \{ k \in [ t ] : L \geq 1 / \eta _ { k } \}$ is well-defined. Since $\eta _ { k } = \eta / S _ { k }$ is non-increasing, we have $L \geq S _ { k } / \eta$ for all $1 \leq k \leq t ^ { * }$ and hence $S _ { t ^ { * } } \leq L \eta$ . For $k > t ^ { * }$ , we know from the definition of $t ^ { * }$ that $L \leq 1 / \eta _ { k }$ . Therefore, by applying (A.2) in Lemma 5 and noting that $\| \widetilde { \mathcal { G } } _ { k } \| \leq 2 D S _ { k } / \eta$ for all $k \geq 1$ , we obtain

$$
\frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \leq \frac { L \eta ^ { 2 } } { 2 } \bigg ( \sum _ { k = 1 } ^ { t ^ { * } - 1 } \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } + \frac { \| \widetilde { \mathcal { G } } _ { t ^ { * } } \| ^ { 2 } } { S _ { t ^ { * } } ^ { 2 } } \bigg ) \leq \frac { L \eta ^ { 2 } } { 2 } \Big ( 1 + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \Big ) \operatorname { l o g } \frac { L ^ { 2 } \eta ^ { 2 } } { \gamma ^ { 2 } } + 2 L D ^ { 2 } .
$$

Combining the above two cases, we have

$$
\frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \leq \Big [ L ( \eta ^ { 2 } + 4 D ^ { 2 } ) \operatorname { l o g } \frac { L \eta } { \gamma } + 2 L D ^ { 2 } \Big ] _ { + } .\tag{C.19}
$$

To proceed, we take expectation on both sides of (C.18) and apply $\mathbb { E } _ { k } [ \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle ] = 0$ for all $k \geq 1$ , (C.19), and Lemma 1 with $b _ { k } = 1$ to obtain

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \Big ] } & { { } \leq \frac { D ^ { 2 } } { 2 \eta } \mathbb { E } [ S _ { t } ] + \Big [ L ( \eta ^ { 2 } + 4 D ^ { 2 } ) \operatorname { l o g } \frac { L \eta } { \gamma } + 2 L D ^ { 2 } \Big ] _ { + } + \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle \Big ] } \\ { } & { { } \leq \frac { D ^ { 2 } } { 2 \eta } \mathbb { E } [ S _ { t + 1 } ] + \Big [ L ( \eta ^ { 2 } + 4 D ^ { 2 } ) \operatorname { l o g } \frac { L \eta } { \gamma } + 2 L D ^ { 2 } \Big ] _ { + } } \\ { } & { { } \quad + \sigma \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) t } \sqrt { \operatorname { l o g } \mathbb { E } \Big [ \frac { S _ { t + 1 } } { \gamma } \Big ] } . } \\ \end{aligned}\tag{C.20}
$$

Moreover, we have established from the analysis in the nonconvex smooth case (cf. (B.17)) and $b _ { k } = 1$ that

$$
\mathbb { E } [ S _ { t + 1 } ] \lesssim 1 + \big ( 1 + \sigma \sqrt { t } \big ) \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) .\tag{C.21}
$$

Plugging (C.21) into (C.20) and using ${ \sqrt { x } } \leq { \textstyle { \frac { 1 } { 2 } } } ( 1 + x )$ yields

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \Big ] \lesssim } & { { } 1 + \big ( 1 + \sigma \sqrt { t } \big ) \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) + \sigma \sqrt { t } \sqrt { \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) } } \\ { \leq } & { { } 1 + \big ( 1 + \sigma \sqrt { t } \big ) \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) + \frac { \sigma \sqrt { t } } { 2 } \Big ( 1 + \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) \Big ) } \\ { \lesssim } & { { } 1 + \big ( 1 + \sigma \sqrt { t } \big ) \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) , } \\ \end{aligned}
$$

which together with the convexity of $F$ implies that

$$
\mathbb { E } [ F ( \bar { x } _ { t } ) - F ^ { * } ] \leq \frac { 1 } { t } \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \Big ] \lesssim \frac { 1 + \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) } { t } + \frac { \sigma \operatorname { l o g } \big ( 1 + \sigma \sqrt { t } \big ) } { \sqrt { t } } .
$$

The proof is now complete.

## D Proofs for Section 5

With slight abuse of notation, we denote

$$
\Delta _ { k } : = F ( y _ { k } ) - F ^ { * } , \quad \eta _ { k } : = \frac { \eta } { S _ { k } } , \quad \widetilde { \mathcal { G } } _ { z , k } : = \frac { z _ { k } - z _ { k + 1 } } { \eta _ { k } }
$$

for the analysis of Algorithm 2 throughout this section. Then it follows from the update rule of $S _ { k + 1 }$ that

$$
S _ { k } ^ { 2 } = \gamma ^ { 2 } + \sum _ { j = 1 } ^ { k - 1 } \| \widetilde { \mathcal { G } } _ { z , j } \| ^ { 2 } .\tag{D.1}
$$

To prove the main results, we first introduce the following descent lemma for Algorithm 2 under the convexity of $f .$

**Lemma 9.** Suppose $f$ in (1.1) is convex. Let $\{ x _ { k } , y _ { k } , z _ { k } \} _ { k \geq 1 }$ be the iterates generated by Algorithm 2. Then, for any $k \geq 1$ and $x \in \mathbb { R } ^ { d }$ , we have the following results:

(i). If f is G-Lipschitz continuous, then

$$
\begin{aligned} { F ( y _ { k + 1 } ) \leq } & { { } \big ( 1 - \theta _ { k } \big ) F ( y _ { k } ) + \theta _ { k } F ( x ) + \theta _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \theta _ { k } \langle \delta _ { k } , z _ { k } - x \rangle } \\ { } & { { } + \frac { \theta _ { k } ^ { 2 } } { 2 \eta _ { k } } \big ( \| z _ { k } - x \| ^ { 2 } - \| z _ { k + 1 } - x \| ^ { 2 } \big ) - \frac { \theta _ { k } ^ { 2 } } { 2 \eta _ { k } } \| z _ { k + 1 } - z _ { k } \| ^ { 2 } + 2 G \theta _ { k } \| z _ { k + 1 } - z _ { k } \| . } \\ \end{aligned}\tag{D.2}
$$

(ii). If f is L-smooth, then

$$
\begin{aligned} { F ( y _ { k + 1 } ) \leq } & { { } \big ( 1 - \theta _ { k } \big ) F ( y _ { k } ) + \theta _ { k } F ( x ) + \theta _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \theta _ { k } \langle \delta _ { k } , z _ { k } - x \rangle } \\ { } & { { } + \frac { \theta _ { k } ^ { 2 } } { 2 \eta _ { k } } \big ( \| z _ { k } - x \| ^ { 2 } - \| z _ { k + 1 } - x \| ^ { 2 } \big ) + \frac { \theta _ { k } ^ { 2 } } { 2 } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \| z _ { k + 1 } - z _ { k } \| ^ { 2 } . } \\ \end{aligned}\tag{D.3}
$$

Proof. We first prove (i). Since $f$ is convex and G-Lipschitz continuous, arguing as in the derivation of (C.8) gives

$$
f ( y _ { k + 1 } ) \leq f ( x _ { k } ) + \langle \nabla f ( x _ { k } ) , y _ { k + 1 } - x _ { k } \rangle + 2 G \| y _ { k + 1 } - x _ { k } \| .\tag{D.4}
$$

To bound $f ( x _ { k } )$ , we obtain from the convexity of $f$ that

$$
\begin{aligned} { f ( x _ { k } ) - \big [ ( 1 - \theta _ { k } ) f ( y _ { k } ) + \theta _ { k } f ( x ) \big ] = } & { { } \theta _ { k } \big ( f ( x _ { k } ) - f ( x ) \big ) + \big ( 1 - \theta _ { k } \big ) \big ( f ( x _ { k } ) - f ( y _ { k } ) \big ) } \\ { \leq } & { { } \theta _ { k } \langle \nabla f ( x _ { k } ) , x _ { k } - x \rangle + \big ( 1 - \theta _ { k } \big ) \langle \nabla f ( x _ { k } ) , x _ { k } - y _ { k } \rangle } \\ { = } & { { } \langle \nabla f ( x _ { k } ) , x _ { k } - \theta _ { k } x - \big ( 1 - \theta _ { k } \big ) y _ { k } \rangle . } \\ \end{aligned}\tag{D.5}
$$

Applying (D.5) to (D.4) leads to

$$
f ( y _ { k + 1 } ) \leq \bigl ( 1 - \theta _ { k } \bigr ) f ( y _ { k } ) + \theta _ { k } f ( x ) + \langle \nabla f ( x _ { k } ) , y _ { k + 1 } - \theta _ { k } x - \bigl ( 1 - \theta _ { k } \bigr ) y _ { k } \rangle + 2 G \| y _ { k + 1 } - x _ { k } \| .\tag{D.6}
$$

To proceed, note from the update rules of $x _ { k }$ and (5.2) that

$$
y _ { k + 1 } = x _ { k } + \theta _ { k } { \bigl ( } z _ { k + 1 } - z _ { k } { \bigr ) } = ( 1 - \theta _ { k } ) y _ { k } + \theta _ { k } z _ { k } + \theta _ { k } { \bigl ( } z _ { k + 1 } - z _ { k } { \bigr ) } = \theta _ { k } z _ { k + 1 } + { \bigl ( } 1 - \theta _ { k } { \bigr ) } y _ { k } ,\tag{D.7}
$$

which together with (D.6) implies that

$$
\begin{aligned} { f ( y _ { k + 1 } ) \leq } & { { } \big ( 1 - \theta _ { k } \big ) f ( y _ { k } ) + \theta _ { k } f ( x ) + \theta _ { k } \langle \nabla f ( x _ { k } ) , z _ { k + 1 } - x \rangle + 2 G \theta _ { k } \| z _ { k + 1 } - z _ { k } \| } \\ { = } & { { } \big ( 1 - \theta _ { k } \big ) f ( y _ { k } ) + \theta _ { k } f ( x ) + \theta _ { k } \langle g _ { k } , z _ { k + 1 } - x \rangle + \theta _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle } \\ { } & { { } + \theta _ { k } \langle \delta _ { k } , z _ { k } - x \rangle + 2 G \theta _ { k } \| z _ { k + 1 } - z _ { k } \| . } \\ \end{aligned}\tag{D.8}
$$

Next, we bound the inner product $\theta _ { k } \langle g _ { k } , z _ { k + 1 } - x \rangle$ on the RHS of (D.8). To this end, we first note from the convexity of h and (D.7) that

$$
h ( y _ { k + 1 } ) \leq \theta _ { k } h ( z _ { k + 1 } ) + \big ( 1 - \theta _ { k } \big ) h ( y _ { k } ) ,
$$

which can be rearranged as (noting $\alpha _ { k } : = 1 / \theta _ { k } )$

$$
h ( z _ { k + 1 } ) \geq \alpha _ { k } h ( y _ { k + 1 } ) - \alpha _ { k } \big ( 1 - \theta _ { k } \big ) h ( y _ { k } ) .\tag{D.9}
$$

By the optimality condition of $z _ { k + 1 } , \eta _ { k } = \eta / S _ { k }$ , and (D.9), we have

$$
\begin{aligned} { h ( x ) \geq } & { { } h ( z _ { k + 1 } ) + \Big \langle g _ { k } + \frac { \theta _ { k } } { \eta _ { k } } \big ( z _ { k + 1 } - z _ { k } \big ) , z _ { k + 1 } - x \Big \rangle } \\ { \geq } & { { } \alpha _ { k } h ( y _ { k + 1 } ) - \alpha _ { k } \big ( 1 - \theta _ { k } \big ) h ( y _ { k } ) + \langle g _ { k } , z _ { k + 1 } - x \rangle + \frac { \theta _ { k } } { \eta _ { k } } \langle z _ { k + 1 } - z _ { k } , z _ { k + 1 } - x \rangle } \\ { = } & { { } \alpha _ { k } h ( y _ { k + 1 } ) - \alpha _ { k } \big ( 1 - \theta _ { k } \big ) h ( y _ { k } ) + \langle g _ { k } , z _ { k + 1 } - x \rangle } \\ { } & { { } + \frac { \theta _ { k } } { 2 \eta _ { k } } \big ( \| z _ { k + 1 } - x \| ^ { 2 } + \| z _ { k + 1 } - z _ { k } \| ^ { 2 } - \| z _ { k } - x \| ^ { 2 } \big ) , } \\ \end{aligned}
$$

which gives the following after multiplying by $\theta _ { k }$ and rearranging the terms:

$$
\begin{aligned} { \theta _ { k } \langle g _ { k } , z _ { k + 1 } - x \rangle \leq } & { { } \theta _ { k } h ( x ) + \big ( 1 - \theta _ { k } \big ) h ( y _ { k } ) - h ( y _ { k + 1 } ) } \\ { } & { { } \quad + \frac { \theta _ { k } ^ { 2 } } { 2 \eta _ { k } } ( \| z _ { k } - x \| ^ { 2 } - \| z _ { k + 1 } - x \| ^ { 2 } - \| z _ { k + 1 } - z _ { k } \| ^ { 2 } ) . } \\ \end{aligned}\tag{D.10}
$$

Applying (D.10) to (D.8) and rearranging the terms using $F = f + h$ leads to (D.2).

We proceed to prove (ii), whose proof largely follows that of (i). The main difference is that when f is convex and L-smooth, instead of (D.4), we have the following refined bound:

$$
f ( y _ { k + 1 } ) \leq f ( x _ { k } ) + \langle \nabla f ( x _ { k } ) , y _ { k + 1 } - x _ { k } \rangle + \frac { L } { 2 } \| y _ { k + 1 } - x _ { k } \| ^ { 2 } .
$$

Then, following the arguments from (D.5) to (D.8), we obtain

$$
\begin{aligned} { f ( y _ { k + 1 } ) \leq } & { { } \big ( 1 - \theta _ { k } \big ) f ( y _ { k } ) + \theta _ { k } f ( x ) + \theta _ { k } \langle g _ { k } , z _ { k + 1 } - x \rangle + \theta _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle } \\ { } & { { } + \theta _ { k } \langle \delta _ { k } , z _ { k } - x \rangle + \frac { L \theta _ { k } ^ { 2 } } { 2 } \| z _ { k + 1 } - z _ { k } \| ^ { 2 } , } \\ \end{aligned}
$$

which together with (D.10) leads to (D.3). The proof is thus complete.

To estimate the summation of inner products involving the stochastic noise, we also need the following lemma, whose proof is similar to that of Lemma 1.

**Lemma 10.** Suppose Assumptions 2 and 3 hold. Let $\{ x _ { k } , y _ { k } , z _ { k } \} _ { k \geq 1 }$ be the iterates generated by Algorithm 2 with unit batch sizes $b _ { k } \equiv 1$ and any $\gamma , \eta > 0 .$ Then for any $t \geq 1$ , we have

$$
\mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle \Big ] \leq \sigma \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } .
$$

Proof. Firstly, note from the Cauchy–Schwarz inequality and $\| z _ { k + 1 } - z _ { k } \| = \eta \| \widetilde { \mathcal { G } } _ { z , k } \| / S _ { k }$ that

$$
\sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle \leq \sum _ { k = 1 } ^ { t } \alpha _ { k } \| \delta _ { k } \| \| z _ { k + 1 } - z _ { k } \| = \eta \sum _ { k = 1 } ^ { t } \alpha _ { k } \| \delta _ { k } \| \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| } { S _ { k } } .
$$

Taking expect<u>ations on bo</u>th sides and applying the Cauchy–Schwarz inequality for expectations $| \mathbb { E } [ X Y ] | \leq \sqrt { \mathbb { E } [ X ^ { 2 } ] \mathbb { E } [ Y ^ { 2 } ] }$ , we obtain

$$
\begin{aligned} { } & { { } \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle \Big ] } \\ { \leq } & { { } \eta \sum _ { k = 1 } ^ { t } \alpha _ { k } \mathbb { E } \bigg [ \| \delta _ { k } \| \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| } { S _ { k } } \bigg ] \leq \eta \sum _ { k = 1 } ^ { t } \alpha _ { k } \sqrt { \mathbb { E } [ \| \delta _ { k } \| ^ { 2 } ] \mathbb { E } \bigg [ \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \bigg ] } } \\ { \leq } & { { } \sigma \eta \sum _ { k = 1 } ^ { t } \alpha _ { k } \sqrt { \mathbb { E } \bigg [ \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \bigg ] } \leq \sigma \eta \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \mathbb { E } \bigg [ \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \bigg ] } } , } \\ \end{aligned}\tag{D.11}
$$

where we used $\mathbb { E } _ { k } [ \| \delta _ { k } \| ^ { 2 } ] \leq \sigma ^ { 2 }$ for the third inequality, and the Cauchy–Schwarz inequality for the last one. Applying $(\mathrm { A } . 2 )$ in Lemma $5$ with $a _ { k }   : =   \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } ,   A _ { k }   : =   S _ { k + 1 } ^ { 2 }$ , and $C : = 4 D ^ { 2 } / \eta ^ { 2 }$ , we further derive from (D.11) that

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle \Big ] \leq } & { { } \sigma \eta \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \Big ( 1 + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \Big ) \mathbb { E } \bigg [ \operatorname { l o g } \frac { S _ { t + 1 } ^ { 2 } } { \gamma ^ { 2 } } \bigg ] } } \\ { \leq } & { { } \sigma \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } , } \\ \end{aligned}
$$

where the last inequality follows from the concavity of $\log ( \cdot )$ . The proof is now complete. □

In our analysis, we leverage the following properties of the weights $\{ \alpha _ { k } \} _ { k \geq 1 } ;$

$$
\alpha _ { k } ^ { 2 } - \alpha _ { k } = \alpha _ { k - 1 } ^ { 2 } \enspace \mathit { a n d } \enspace \frac { k + 1 } { 2 } \leq \alpha _ { k } \leq k + 1 , \quad \forall k \geq 1 .\tag{D.12}
$$

Both results in (D.12) follow from the definition of $\alpha _ { k } )$ the first identity is the quadratic equation in $\alpha _ { k } ,$ , while the inequality can be verified by induction.

## D.1 Proof of Theorem 5

We start by plugging $x = x ^ { * }$ into (D.2) to obtain

$$
\begin{aligned} { \Delta _ { t + 1 } \leq } & { { } \big ( 1 - \theta _ { t } \big ) \Delta _ { t } + \theta _ { t } \langle \delta _ { t } , z _ { t + 1 } - z _ { t } \rangle + \theta _ { t } \langle \delta _ { t } , z _ { t } - x ^ { * } \rangle + \frac { \theta _ { t } ^ { 2 } } { 2 \eta _ { t } } \big ( \| z _ { t } - x ^ { * } \| ^ { 2 } - \| z _ { t + 1 } - x ^ { * } \| ^ { 2 } \big ) } \\ { } & { { } - \frac { \theta _ { t } ^ { 2 } } { 2 \eta _ { t } } \| z _ { t + 1 } - z _ { t } \| ^ { 2 } + 2 G \theta _ { t } \| z _ { t + 1 } - z _ { t } \| . } \\ \end{aligned}\tag{D.13}
$$

Multiplying both sides of (D.13) by $\alpha _ { t } ^ { 2 }$ and applying $\alpha _ { t } \theta _ { t } = 1$ gives

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } \leq } & { { } ( \alpha _ { t } ^ { 2 } - \alpha _ { t } ) \Delta _ { t } + \alpha _ { t } \langle \delta _ { t } , z _ { t + 1 } - z _ { t } \rangle + \alpha _ { t } \langle \delta _ { t } , z _ { t } - x ^ { * } \rangle } \\ { } & { { } \quad + \frac { 1 } { 2 \eta _ { t } } \big ( \| z _ { t } - x ^ { * } \| ^ { 2 } - \| z _ { t + 1 } - x ^ { * } \| ^ { 2 } \big ) } \\ { } & { { } - \frac { 1 } { 2 \eta _ { t } } \| z _ { t + 1 } - z _ { t } \| ^ { 2 } + 2 G \alpha _ { t } \| z _ { t + 1 } - z _ { t } \| , } \\ \end{aligned}
$$

which together with the equality in (D.12) and $\| z _ { t + 1 } - z _ { t } \| = \eta _ { t } \| \widetilde { \mathcal { G } } _ { z , t } \| = \eta \| \widetilde { \mathcal { G } } _ { z , t } \| / S _ { t }$ yields

$$
\begin{aligned}\alpha_{t}^{2} \Delta_{t+1} \leq & \alpha_{t-1}^{2} \Delta_{t} + \alpha_{t} \langle \delta_{t}, z_{t+1} - z_{t} \rangle + \alpha_{t} \langle \delta_{t}, z_{t} - x^{*} \rangle + \frac{1}{2 \eta_{t}} \big( \| z_{t} - x^{*} \|^{2} - \| z_{t+1} - x^{*} \|^{2} \big) \\& - \frac{\eta}{2} \frac{\| \widetilde{G}_{z,t} \|^{2}}{S_{t}} + 2 G \eta \alpha_{t} \frac{\| \widetilde{G}_{z,t} \|}{S_{t}}. \quad ( D.I )\end{aligned}\tag{D.14}
$$

Applying (D.14) recursively and noting from Assumption 3 that

$$
\begin{aligned} { } & { { } \sum _ { k = 1 } ^ { t } \frac { 1 } { 2 \eta _ { k } } \big ( \| z _ { k } - x ^ { * } \| ^ { 2 } - \| z _ { k + 1 } - x ^ { * } \| ^ { 2 } \big ) } \\ { = } & { { } \frac { \| z _ { 1 } - x ^ { * } \| ^ { 2 } } { 2 \eta _ { 1 } } + \sum _ { k = 2 } ^ { t } \Big ( \frac { 1 } { 2 \eta _ { k } } - \frac { 1 } { 2 \eta _ { k - 1 } } \Big ) \| z _ { k } - x ^ { * } \| ^ { 2 } - \frac { \| z _ { t + 1 } - x ^ { * } \| ^ { 2 } } { 2 \eta _ { t } } } \\ { \leq } & { { } \frac { D ^ { 2 } } { 2 \eta _ { 1 } } + D ^ { 2 } \sum _ { k = 2 } ^ { t } \Big ( \frac { 1 } { 2 \eta _ { k } } - \frac { 1 } { 2 \eta _ { k - 1 } } \Big ) = \frac { D ^ { 2 } } { 2 \eta _ { t } } \leq \frac { D ^ { 2 } } { 2 \eta } S _ { t + 1 } , } \\ \end{aligned}\tag{D.15}
$$

we further obtain

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } - \frac { \eta } { 2 } \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } } + \frac { D ^ { 2 } } { 2 \eta } S _ { t + 1 } + 2 G \eta \sum _ { k = 1 } ^ { t } \alpha _ { k } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| } { S _ { k } } } \\ { } & { { } + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle . } \\ \end{aligned}\tag{D.16}
$$

To proceed, from the definition of $S _ { t } \: ( \mathrm { D } . 1 )$ , we apply (A.1) in Lemma 5 to derive

$$
\frac { \eta } { 2 } \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } } \geq \eta \big ( S _ { t + 1 } - \gamma \big ) .\tag{D.17}
$$

Additionally, since $\begin{aligned} { \| \widetilde { \mathcal { G } } _ { z , t } \| ^ { 2 } = \| z _ { t + 1 } - z _ { t } \| ^ { 2 } / \eta _ { t } ^ { 2 } \leq 4 D ^ { 2 } S _ { t } ^ { 2 } / \eta ^ { 2 } } \\ \end{aligned}$ , it follows from the Cauchy–Schwarz inequality and (A.2) in Lemma 5 that

$$
\begin{aligned} { } & { { } 2 G \eta \sum _ { k = 1 } ^ { t } \alpha _ { k } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| } { S _ { k } } \leq 2 G \eta \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } } } \\ { \leq } & { { } 2 G \eta \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \left( 1 + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \right) \operatorname { l o g } \frac { S _ { t + 1 } ^ { 2 } } { \gamma ^ { 2 } } } } \leq 2 G \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } } . } \\ \end{aligned}\tag{D.18}
$$

Applying (D.17) and (D.18) to (D.16) leads to

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \gamma \eta - \Big ( \eta - \frac { D ^ { 2 } } { 2 \eta } \Big ) S _ { t + 1 } + 2 G \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } } } \\ { } & { { } + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle . } \\ \end{aligned}\tag{D.19}
$$

Taking expectations on both sides of (D.19) and noting that $\begin{array} { r } { \eta - \frac { D ^ { 2 } } { 2 \eta } > 0 } \end{array}$ (since $\begin{array} { r } { \eta > \frac { \sqrt { 2 } } { 2 } D ) } \end{array}$ and that $\mathbb { E } _ { k } [ \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle ] = 0$ for all $k \geq 1$ , we derive

$$
\begin{aligned} { } & { { } \alpha _ { t } ^ { 2 } \mathbb { E } [ \Delta _ { t + 1 } ] \leq \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \gamma \eta + 2 G \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \mathbb { E } \Bigg [ \sqrt { \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } } \Bigg ] } + \mathbb { E } \Bigg [ \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle \Bigg ] } \\ { \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \gamma \eta + 2 G \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } + \sigma \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } } \\ { = } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \gamma \eta + ( 2 G + \sigma ) \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } , } \\ \end{aligned}\tag{D.20}
$$

where the second inequality follows from the concavity of $\sqrt { \log ( \cdot ) }$ and Lemma 10.

Next, we bound $\mathbb { E } [ S _ { t + 1 } ]$ . To this end, rearranging (D.19) gives

$$
\begin{aligned} { \Big ( \eta - \frac { D ^ { 2 } } { 2 \eta } \Big ) S _ { t + 1 } \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \gamma \eta - \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } + 2 G \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } } } \\ { } & { { } + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle . } \\ \end{aligned}\tag{D.21}
$$

Taking expectations on both sides of (D.21) and using $\Delta _ { t + 1 } \geq 0$ , the concavity of $\sqrt { \log ( \cdot ) }$ , and Lemma 10, we obtain

$$
\begin{aligned} { } & { { } \Big ( \eta - \frac { D ^ { 2 } } { 2 \eta } \Big ) \mathbb { E } [ S _ { t + 1 } ] } \\ { \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \gamma \eta + 2 G \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \mathbb { E } \Bigg [ \sqrt { \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } } \Bigg ] + \mathbb { E } \bigg [ \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle \bigg ] } \\ { \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \gamma \eta + ( 2 G + \sigma ) \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } . } \\ \end{aligned}\tag{D.22}
$$

Let $\begin{array} { r } { \rho : = 1 - \frac { D ^ { 2 } } { 2 \eta ^ { 2 } } \in ( 0 , 1 ) } \end{array}$ . Dividing both sides of (D.22) by γηρ leads to

$$
\mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] \leq \frac { \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } } { \gamma \eta \rho } + \frac { 1 } { \rho } + \frac { 2 G + \sigma } { \gamma \eta \rho } \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } .
$$

Solving the above inequality using Lemma 4 yields

$$
\begin{aligned} { \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] \leq } & { { } \frac { 4 G + 2 \sigma } { \gamma \eta \rho } \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \bigg ( \frac { 2 ( 2 G + \sigma ) ^ { 2 } ( \eta ^ { 2 } + 4 D ^ { 2 } ) } { \gamma ^ { 2 } \eta ^ { 2 } \rho ^ { 2 } } \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } + 1 \bigg ) } } \\ { } & { { } + \frac { 2 \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } } { \gamma \eta \rho } + \frac { 2 } { \rho } + 1 , } \\ \end{aligned}
$$

which leads to the following after omitting the constants $\{ \gamma , \eta , D , G , \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } \}$ and noting $\alpha _ { k } \leq k + 1$ for all $k \geq 1 ;$

$$
\mathbb { E } [ S _ { t + 1 } ] \lesssim 1 { + } ( 1 { + } \sigma ) \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \Big ( 1 + ( 1 + \sigma ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \Big ) } \lesssim ( 1 { + } \sigma ) t ^ { 3 / 2 } \sqrt { \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t ^ { 3 } \big ) } .\tag{D.23}
$$

Finally, applying (D.23) and $\alpha _ { k } \leq k + 1$ to (D.20) implies

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \mathbb { E } [ \Delta _ { t + 1 } ] } & { { } \lesssim 1 + ( 1 + \sigma ) \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } } \\ { } & { { } \lesssim ( 1 + \sigma ) t ^ { 3 / 2 } \sqrt { \operatorname { l o g } \Big ( 1 + ( 1 + \sigma ) t ^ { 3 / 2 } \sqrt { \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t ^ { 3 } \big ) } \Big ) } } \\ { } & { { } \lesssim ( 1 + \sigma ) t ^ { 3 / 2 } \sqrt { \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t ^ { 3 } \big ) } , } \\ \end{aligned}\tag{D.24}
$$

where the last inequality follows from log $\begin{aligned}\left(1+(1+\sigma^{2})t^{3}\right) & \leq(1+\sigma^{2})t^{3} \lesssim(1+\sigma)^{2} t^{3}\end{aligned}$ . Dividing both sides of (D.24) by $\alpha _ { t } ^ { 2 }$ and using $\begin{array} { r } { \alpha _ { t } \geq \frac { t + 1 } { 2 } } \end{array}$ yields

$$
\mathbb { E } [ \Delta _ { t + 1 } ] \lesssim \frac { 1 + \sigma } { \sqrt { t } } \sqrt { \operatorname { l o g } \big ( 1 + ( 1 + \sigma ^ { 2 } ) t ^ { 3 } \big ) } ,
$$

which completes the proof.

## D.2 Proof of Theorem 6

We start by plugging $x = x ^ { * }$ into (D.3) to obtain

$$
\begin{aligned} { \Delta _ { t + 1 } \leq } & { { } \big ( 1 - \theta _ { t } \big ) \Delta _ { t } + \theta _ { t } \langle \delta _ { t } , z _ { t + 1 } - z _ { t } \rangle + \theta _ { t } \langle \delta _ { t } , z _ { t } - x ^ { * } \rangle } \\ { } & { { } + \frac { \theta _ { t } ^ { 2 } } { 2 \eta _ { t } } \big ( \| z _ { t } - x ^ { * } \| ^ { 2 } - \| z _ { t + 1 } - x ^ { * } \| ^ { 2 } \big ) + \frac { \theta _ { t } ^ { 2 } } { 2 } \Big ( L - \frac { 1 } { \eta _ { t } } \Big ) \| z _ { t + 1 } - z _ { t } \| ^ { 2 } . } \\ \end{aligned}
$$

Multiplying both sides of the above inequality by $\alpha _ { t } ^ { 2 }$ and using the equality in (D.12) leads to

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } \leq } & { { } \alpha _ { t - 1 } ^ { 2 } \Delta _ { t } + \frac { 1 } { 2 } \Big ( L - \frac { 1 } { \eta _ { t } } \Big ) \| z _ { t + 1 } - z _ { t } \| ^ { 2 } + \frac { 1 } { 2 \eta _ { t } } \big ( \| z _ { t } - x ^ { * } \| ^ { 2 } - \| z _ { t + 1 } - x ^ { * } \| ^ { 2 } \big ) } \\ { } & { { } + \alpha _ { t } \langle \delta _ { t } , z _ { t + 1 } - z _ { t } \rangle + \alpha _ { t } \langle \delta _ { t } , z _ { t } - x ^ { * } \rangle , } \\ \end{aligned}
$$

and applying this inequality recursively together with $\| z _ { t + 1 } - z _ { t } \| { = } \eta _ { t } \| \widetilde { \mathcal { G } } _ { z , t } \| { = } \eta \| \widetilde { \mathcal { G } } _ { z , t } \| / S _ { t }$ and (D.15) yields

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } + \frac { D ^ { 2 } } { 2 \eta } S _ { t + 1 } } \\ { } & { { } \quad + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle . } \\ \end{aligned}\tag{D.25}
$$

To bound the first summation term on the RHS of (D.25), we consider two cases. Firstly, if $: S _ { 1 } : =$ $\gamma > L \eta ,$ then it follows that $1 / \eta _ { k } = S _ { k } / \eta \geq S _ { 1 } / \eta > L$ for all $k \geq 1$ , which implies that

$$
\frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \leq 0 .
$$

Otherwise, if $\gamma \leq L \eta$ , then $t ^ { * } : = \operatorname* { m a x } \{ k \in [ t ] : L \geq 1 / \eta _ { k } \}$ is well-defined. Since $\eta _ { k } = \eta / S _ { k }$ is non-increasing, we have $L \geq S _ { k } / \eta$ for all $1 \leq k \leq t ^ { * }$ and hence $S _ { t ^ { * } } \leq L \eta$ . For $k > t ^ { * }$ , we know from the definition of $t ^ { * }$ that $L \leq 1 / \eta _ { k }$ . Therefore, by applying $(\mathrm { A } . 2 )$ in Lemma 5 and noting that $\begin{aligned} { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } = \| z _ { k + 1 } - z _ { k } \| ^ { 2 } / \eta _ { k } ^ { 2 } \leq 4 D ^ { 2 } S _ { k } ^ { 2 } / \eta ^ { 2 } } \\ \end{aligned}$ for all $k \geq 1$ , we obtain

$$
\begin{aligned} { } & { { } \frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \leq \frac { L \eta ^ { 2 } } { 2 } \Big ( \sum _ { k = 1 } ^ { t ^ { * } - 1 } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } + \frac { \| \widetilde { \mathcal { G } } _ { z , t ^ { * } } \| ^ { 2 } } { S _ { t ^ { * } } ^ { 2 } } \Big ) } \\ { \leq } & { { } \frac { L \eta ^ { 2 } } { 2 } \bigg [ \Big ( 1 + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \Big ) \operatorname { l o g } \frac { S _ { t ^ { * } } ^ { 2 } } { \gamma ^ { 2 } } + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \bigg ] \leq L \big ( \eta ^ { 2 } + 4 D ^ { 2 } \big ) \operatorname { l o g } \frac { L \eta } { \gamma } + 2 L D ^ { 2 } . } \\ \end{aligned}
$$

Combining the above two cases, we have

$$
\frac { \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \Big ( L - \frac { 1 } { \eta _ { k } } \Big ) \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } \leq \Big [ L ( \eta ^ { 2 } + 4 D ^ { 2 } ) \operatorname { l o g } \frac { L \eta } { \gamma } + 2 L D ^ { 2 } \Big ] _ { + } .\tag{D.26}
$$

Taking expectations on both sides of (D.25) and applying $\mathbb { E } _ { k } [ \langle \delta _ { k } , z _ { k }   -   x ^ { * } \rangle ] = 0$ for all $k \geq 1$ , Lemma 10, and the bound (D.26), we obtain

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \mathbb { E } [ \Delta _ { t + 1 } ] \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \Big [ L ( \eta ^ { 2 } + 4 D ^ { 2 } ) \operatorname { l o g } \frac { L \eta } { \gamma } + 2 L D ^ { 2 } \Big ] _ { + } + \frac { D ^ { 2 } \gamma } { 2 \eta } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } \\ { } & { { } + \sigma \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } . } \\ \end{aligned}\tag{D.27}
$$

To proceed, we bound $\mathbb { E } \big [ \textstyle \frac { S _ { t + 1 } } { \gamma } \big ]$ . To this end, we rearrange (D.25) and apply Lemma 5 to derive

$$
\begin{aligned} { } & { { } \Big ( \eta - \frac { D ^ { 2 } } { 2 \eta } \Big ) S _ { t + 1 } - \gamma \eta = \eta \big ( S _ { t + 1 } - \gamma \big ) - \frac { D ^ { 2 } } { 2 \eta } S _ { t + 1 } \leq \frac { \eta } { 2 } \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } } - \frac { D ^ { 2 } } { 2 \eta } S _ { t + 1 } } \\ { \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } - \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } + \frac { L \eta ^ { 2 } } { 2 } \sum _ { k = 1 } ^ { t } \frac { \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } } { S _ { k } ^ { 2 } } + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle } \\ { \leq } & { { } \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } + \frac { L \eta ^ { 2 } } { 2 } \Big ( 1 + \frac { 4 D ^ { 2 } } { \eta ^ { 2 } } \Big ) \operatorname { l o g } \frac { S _ { t + 1 } ^ { 2 } } { \gamma ^ { 2 } } + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle } \\ \end{aligned}
$$

Since $\eta   >   \sqrt { 2 } D / 2$ , it follows that $\rho   : =   1   -   \textstyle { \frac { D ^ { 2 } } { 2 \eta ^ { 2 } } }   \in   ( 0 , 1 )$ . For brevity, in this proof we define $\begin{array} { r } { \kappa _ { t } : = \frac { \sigma } { 2 \gamma \eta \rho } \sqrt { 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } } \end{array}$ . Taking expectations on both sides of the above inequality and dividing by γηρ yields

$$
\begin{aligned} { \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } & { { } \leq \frac { 1 } { \rho } + \frac { \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } } { \gamma \eta \rho } + \frac { L ( \eta ^ { 2 } + 4 D ^ { 2 } ) } { \gamma \eta \rho } \mathbb { E } \bigg [ \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } \bigg ] + 2 \kappa _ { t } \sqrt { \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } } \\ { } & { { } \leq \frac { 1 } { \rho } + \frac { \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } } { \gamma \eta \rho } + \frac { L ( \eta ^ { 2 } + 4 D ^ { 2 } ) } { \gamma \eta \rho } \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] + \kappa _ { t } \bigg ( 1 + \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] \bigg ) } \\ { } & { { } = \frac { 1 } { \rho } + \frac { \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } } { \gamma \eta \rho } + \kappa _ { t } + \bigg ( \frac { L ( \eta ^ { 2 } + 4 D ^ { 2 } ) } { \gamma \eta \rho } + \kappa _ { t } \bigg ) \operatorname { l o g } \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] , } \\ \end{aligned}
$$

where the second inequality follows from the concavity of $\log ( \cdot )$ and the basic inequality ${ \sqrt { x } } \leq$ ${ \textstyle { \frac { 1 } { 2 } } ( 1 + x ) }$ . Solving the above inequality using Lemma 3 and noting $\alpha _ { k } \leq k + 1$ for all $\dot { [ k \geq 1 }$ gives

$$
\begin{aligned} { \mathbb { E } \bigg [ \frac { S _ { t + 1 } } { \gamma } \bigg ] } & { { } \leq \bigg ( \frac { 2 L \big ( \eta ^ { 2 } + 4 D ^ { 2 } \big ) } { \gamma \eta \rho } + 2 \kappa _ { t } \bigg ) \operatorname { l o g } \bigg ( \frac { 2 L ( \eta ^ { 2 } + 4 D ^ { 2 } ) } { \gamma \eta \rho } + 2 \kappa _ { t } \bigg ) } \\ { } & { { } \quad + \frac { 2 } { \rho } + \frac { 2 \alpha _ { 0 } ^ { 2 } \Delta _ { 1 } } { \gamma \eta \rho } - \frac { 2 L \big ( \eta ^ { 2 } + 4 D ^ { 2 } \big ) } { \gamma \eta \rho } } \\ { } & { { } \lesssim 1 + \bigg ( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \bigg ) \operatorname { l o g } \bigg ( 1 + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \bigg ) } \\ { } & { { } \lesssim 1 + \big ( 1 + \sigma t ^ { 3 / 2 } \big ) \operatorname { l o g } \big ( 1 + \sigma t ^ { 3 / 2 } \big ) . } \\ \end{aligned}\tag{D.28}
$$

Finally, applying (D.28) to (D.27) yields

$$
\begin{aligned} { } & { { } \alpha _ { t } ^ { 2 } \mathbb { E } [ \Delta _ { t + 1 } ] \lesssim 1 + \mathbb { E } \Big [ \frac { S _ { t + 1 } } { \gamma } \Big ] + \sigma \sqrt { \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \sqrt { \operatorname { l o g } \mathbb { E } \Big [ \frac { S _ { t + 1 } } { \gamma } \Big ] } } \\ { \lesssim } & { { } 1 + \big ( 1 + \sigma t ^ { 3 / 2 } \big ) \operatorname { l o g } \big ( 1 + \sigma t ^ { 3 / 2 } \big ) + \sigma t ^ { 3 / 2 } \sqrt { \operatorname { l o g } \Big ( 1 + \big ( 1 + \sigma t ^ { 3 / 2 } \big ) \operatorname { l o g } \big ( 1 + \sigma t ^ { 3 / 2 } \big ) \Big ) } } \\ { \lesssim } & { { } 1 + \operatorname { l o g } \big ( 1 + \sigma t ^ { 3 / 2 } \big ) + \sigma t ^ { 3 / 2 } \operatorname { l o g } \big ( 1 + \sigma t ^ { 3 / 2 } \big ) . } \\ \end{aligned}\tag{D.29}
$$

Dividing both sides of (D.29) by $\alpha _ { t } ^ { 2 }$ and using $\begin{array} { r } { \alpha _ { t } \geq \frac { t + 1 } { 2 } } \end{array}$ yields

$$
\mathbb { E } [ \Delta _ { t + 1 } ] \lesssim \frac { 1 + \operatorname { l o g } \left( 1 + \sigma t ^ { 3 / 2 } \right) } { t ^ { 2 } } + \frac { \sigma \operatorname { l o g } \left( 1 + \sigma t ^ { 3 / 2 } \right) } { \sqrt { t } } ,
$$

which completes the proof.

## E Discussion

## E.1 The boundedness assumption

Assumption 1 consists of two parts: bounded steps $( \| x _ { k + 1 } - x _ { k } \| \leq D )$ , which is used in all settings, and bounded iterates $( \| x _ { k } - \tilde { x ^ { * } } \| \leq D )$ , which is used only when $f$ is convex. We now show that the bounded-step part holds automatically for any smooth f in the deterministic setting, and hence can be removed from Theorem 1 and Corollary 2.

To this end, define the inverse step size $D _ { k } : = 1 / \eta _ { k } = S _ { k } / \eta ,$ so that $\mathcal { G } _ { k } = D _ { k } ( x _ { k } - x _ { k + 1 } )$ and, from the update rule (2.5),

$$
D _ { k + 1 } ^ { 2 } = D _ { k } ^ { 2 } + \frac { \| \mathcal { G } _ { k } \| ^ { 2 } } { \eta ^ { 2 } } .\tag{E.1}
$$

Plugging $g _ { k } = \nabla f ( x _ { k } )$ into the descent inequality of Lemma 6 yields

$$
F ( x _ { k + 1 } ) \leq F ( x _ { k } ) - \Big ( D _ { k } - \frac { L } { 2 } \Big ) \| x _ { k + 1 } - x _ { k } \| ^ { 2 } .
$$

Summing over $k = 1 , \ldots , t$ and rearranging the terms, we obtain the telescoping inequality

$$
\frac { 1 } { 2 } \sum _ { k = 1 } ^ { t } D _ { k } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } \leq \Delta _ { 1 } + \frac { 1 } { 2 } \sum _ { k = 1 } ^ { t } ( L - D _ { k } ) \| x _ { k + 1 } - x _ { k } \| ^ { 2 } .\tag{E.2}
$$

Since $\{ D _ { k } \} _ { k \geq 1 }$ is nondecreasing, we consider two cases. If $D _ { k } \leq L$ for all $k \geq 1$ , then it follows from (E.1) that

$$
\sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } = \eta ^ { 2 } ( D _ { t + 1 } ^ { 2 } - D _ { 1 } ^ { 2 } ) \leq \eta ^ { 2 } ( L ^ { 2 } - D _ { 1 } ^ { 2 } ) ,
$$

and hence

$$
\sum _ { k = 1 } ^ { t } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } = \sum _ { k = 1 } ^ { t } \frac { \| \mathcal { G } _ { k } \| ^ { 2 } } { D _ { k } ^ { 2 } } \leq \frac { \eta ^ { 2 } ( L ^ { 2 } - D _ { 1 } ^ { 2 } ) } { D _ { 1 } ^ { 2 } } < \infty .
$$

Otherwise, there exists $N \geq 0$ such that $D _ { k } > L$ for all $k > N$ , so $( L - D _ { k } ) \leq 0 \; { \mathrm { f o r } } \; k > N$ and the RHS of (E.2) is bounded by $\begin{array} { r } { \Delta _ { 1 } + \frac { L } { 2 } \sum _ { k = 1 } ^ { N } \| x _ { k + 1 } - x _ { k } \| ^ { 2 } < \infty } \end{array}$ . In both cases, (E.2) together with $D _ { k } \geq D _ { 1 }$ implies that $\| x _ { k + 1 } - x _ { k } \| ^ { 2 }$ is uniformly bounded for all $k \geq 1$ by a constant depending only on $\Delta _ { 1 } , L , \gamma$ , and η.

The bounded-iterate part holds if dom(h) is bounded or the operator arg m $\begin{array} { r } { \operatorname* { i n } _ { x \in \mathbb { R } ^ { d } } \{ \langle u , x \rangle + h ( x ) \} } \end{array}$ is bounded for all $u \in \mathbb { R } ^ { d } \left[ 1 2 \right.$ , Lemma 2]. For general composite problems, removing boundedness is challenging because of the delayed accumulation and the proximal structure. The sum inequality $(\mathrm { A } . 2 )$ requires $\| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 }   \leq   C S _ { k } ^ { 2 }$ , which bounded steps ensure through $\| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } / S _ { k } ^ { 2 }   =   \| x _ { k + 1 }   -   x _ { k } \| ^ { 2 } / \eta ^ { 2 }$ Moreover, the descent term is $\langle \nabla f ( x _ { k } ) , x _ { k + 1 } - x _ { k } \rangle = - \eta _ { k } \langle \nabla f ( x _ { k } ) , \widetilde { \mathcal { G } } _ { k } \rangle$ , which generally differs from $- \eta _ { k } \langle \nabla f ( x _ { k } ) , g _ { k } \rangle$ . Thus, arguments based on the gradient-step identity in the non-composite setting do not directly extend to the proximal update.

A natural fix is to use the non-delayed accumulator

$$
S _ { k } ^ { 2 } = \gamma ^ { 2 } + \sum _ { j = 1 } ^ { k } \| \widetilde { \mathcal { G } } _ { j } \| ^ { 2 } .
$$

This would avoid the bounded-step condition in the corresponding summation estimate, but $\widetilde { \mathcal { G } } _ { k }$ depends $\mathbf { o n } \: x _ { k + 1 }$ and hence is unavailable until the proximal step is evaluated. An intuitive alternative is the hybrid scheme

$$
S _ { k } ^ { 2 } = \gamma ^ { 2 } + \| g _ { k } \| ^ { 2 } + \sum _ { j = 1 } ^ { k - 1 } \| \widetilde { \mathcal { G } } _ { j } \| ^ { 2 } ,
$$

which recovers non-delayed AdaGrad-Norm when $h = 0$ . For general h, however, the gradient norm does not control the gradient mapping. Consequently, adding $\| g _ { k } \| ^ { 2 }$ may contribute only a bounded offset: for example, for $f ( x ) = \tilde { x ^ { 2 } } / \tilde { 2 }$ and h the indicator function of the closed interval [1, 2], we have $1 \leq \| g _ { k } \| ^ { 2 } \stackrel { \mathbf { r } } { \leq } \dot { 4 }$ in the deterministic setting.

## E.2 Block-diagonal extension

The scalar step size in Algorithm 1 can be extended to a block-diagonal (in particular, coordinatewise) scheme. Partition $\stackrel { \cdot } { x } \in \mathbb { R } ^ { m d }$ into m blocks $x   =   ( x _ { 1 } , \ldots , x _ { m } )$ with $\overline { { x _ { i } } }   \in   \mathbb { R } ^ { d }$ , and define $D _ { k } = \operatorname { d i a g } ( D _ { k , 1 } I _ { d } , \ldots , D _ { k , m } I _ { d } )$ with $D _ { k , i } > 0$ for $i \in [ m ]$ . Replace the core update of Algorithm 1 with

$$
x _ { k + 1 } = \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { x \in \mathbb { R } ^ { m d } } \Big \{ \langle g _ { k } , x \rangle + \frac { 1 } { 2 } \| x - x _ { k } \| _ { D _ { k } } ^ { 2 } + h ( x ) \Big \} ,\tag{E.3}
$$

where $\begin{array} { r } { \| x \| _ { D _ { k } } ^ { 2 } : = \sum _ { i = 1 } ^ { m } D _ { k , i } \| x _ { i } \| ^ { 2 } } \end{array}$ , and replace the scalar update of $S _ { k }$ with the block-wise update

$$
D _ { k + 1 , i } ^ { 2 } = D _ { k , i } ^ { 2 } \Big ( 1 + \frac { \| x _ { k + 1 , i } - x _ { k , i } \| ^ { 2 } } { \eta _ { i } ^ { 2 } } \Big ) , \qquad i = 1 , \ldots , m .\tag{E.4}
$$

Setting $d = 1$ and $m = d _ { \mathrm { o r i g } }$ recovers the fully coordinate-wise AdaGrad scaling, while setting $d = d _ { \mathrm { o r i g } }$ and $m = 1$ recovers Algorithm 1.

For the nonconvex smooth analysis, the gradient mapping of block i is $\mathcal { G } _ { k , i } : = D _ { k , i } ( x _ { k , i } - x _ { k + 1 , i } )$ so $\begin{array} { r } { \| \mathcal { G } _ { k , i } \| ^ { 2 } = D _ { k , i } ^ { 2 } \| x _ { k + 1 , i }   -   x _ { k , i } \| ^ { 2 } } \end{array}$ and $\begin{array} { r } { \| \mathcal { G } _ { k } \| ^ { 2 } = \sum _ { i = 1 } ^ { m } \| \mathcal { G } _ { k , i } \| ^ { 2 } } \end{array}$ . Suppose f is B-smooth in the sense that

$$
f ( x ) \leq f ( y ) + \langle \nabla f ( y ) , x - y \rangle + \frac { 1 } { 2 } \| x - y \| _ { \mathcal { B } } ^ { 2 } , \quad \forall x , y \in \mathbb { R } ^ { m d } ,
$$

with $\mathcal { B } = \operatorname { d i a g } ( \beta _ { 1 } I _ { d } , \ldots , \beta _ { m } I _ { d } )$ (the scalar L-smoothness corresponds to $m = 1$ and $\beta _ { 1 } = L )$ . Then the descent inequality in Lemma 6 generalizes to

$$
F ( x _ { k + 1 } ) \leq F ( x _ { k } ) - \| x _ { k + 1 } - x _ { k } \| _ { D _ { k } } ^ { 2 } + \frac { 1 } { 2 } \| x _ { k + 1 } - x _ { k } \| _ { \mathcal { B } } ^ { 2 } ,
$$

which, after summing over $k = 1 , \ldots , t$ and rearranging, gives

$$
\frac { 1 } { 2 } \sum _ { k = 1 } ^ { t } \| x _ { k + 1 } - x _ { k } \| _ { D _ { k } } ^ { 2 } \leq \Delta _ { 1 } + \frac { 1 } { 2 } \sum _ { i = 1 } ^ { m } \sum _ { k = 1 } ^ { t } ( \beta _ { i } - D _ { k , i } ) \| x _ { k + 1 , i } - x _ { k , i } \| ^ { 2 } .\tag{E.5}
$$

We bound the RHS of (E.5) by a per-block case split. Under boundedness $\| x _ { k + 1 } - x _ { k } \| \leq R ,$ , for each $i   \in   [ m ]$ : if $D _ { 1 , i }   \geq   \beta _ { i }$ , every term $( \beta _ { i } - \bar { D _ { k , i } } ) \leq 0$ and contributes nothing; otherwise, let $t _ { i } : = \mathrm { r }$ max $\{ k \in [ t ] : D _ { k , i } \leq \beta _ { i } \}$ . Applying the log-bound (A.2) in Lemma $5$ with $a _ { k } = \| \mathcal { G } _ { k , i } \| ^ { 2 } / \eta _ { i } ^ { 2 }$ $A _ { k } = D _ { k + 1 , i } ^ { 2 }$ , and $C = \dot { R ^ { 2 } } / \eta _ { i } ^ { 2 }$ yields

$$
\sum _ { k = 1 } ^ { t _ { i } - 1 } \| x _ { k + 1 , i } - x _ { k , i } \| ^ { 2 } = \eta _ { i } ^ { 2 } \sum _ { k = 1 } ^ { t _ { i } - 1 } \frac { \| \mathcal { G } _ { k , i } \| ^ { 2 } / \eta _ { i } ^ { 2 } } { D _ { k , i } ^ { 2 } } \leq 2 ( \eta _ { i } ^ { 2 } + R ^ { 2 } ) \operatorname { l o g } \frac { \beta _ { i } } { D _ { 1 , i } } .
$$

Therefore, $\textstyle \sum _ { k = 1 } ^ { t } ( \beta _ { i } - D _ { k , i } ) \| x _ { k + 1 , i } - x _ { k , i } \| ^ { 2 } \leq \beta _ { i } \sum _ { k = 1 } ^ { t _ { i } } \| x _ { k + 1 , i } - x _ { k , i } \| ^ { 2 } \leq 2 \beta _ { i } ( \eta _ { i } ^ { 2 } + R ^ { 2 } ) \operatorname { l o g } \frac { \beta _ { i } } { D _ { 1 , i } } +$ $\beta _ { i } R ^ { 2 }$ , and combining both cases yields

$$
\frac { 1 } { 2 } \sum _ { k = 1 } ^ { t } \| x _ { k + 1 } - x _ { k } \| _ { D _ { k } } ^ { 2 } \leq \Delta _ { 1 } + \sum _ { i = 1 } ^ { m } \Big [ \beta _ { i } ( \eta _ { i } ^ { 2 } + R ^ { 2 } ) \operatorname { l o g } \frac { \beta _ { i } } { D _ { 1 , i } } + \frac { \beta _ { i } } { 2 } R ^ { 2 } \Big ] _ { + } : = M _ { 1 } .\tag{E.6}
$$

On the other hand, applying the lower bound (A.1) in Lemma 5 with $a _ { k } = \| \mathcal { G } _ { k , i } \| ^ { 2 } / \eta _ { i } ^ { 2 }$ and $A _ { k } =$ $D _ { k + 1 , i } ^ { 2 }$ gives

$$
\sum _ { k = 1 } ^ { t } \| x _ { k + 1 } - x _ { k } \| _ { D _ { k } } ^ { 2 } = \sum _ { i = 1 } ^ { m } \eta _ { i } ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { \| \mathcal { G } _ { k , i } \| ^ { 2 } / \eta _ { i } ^ { 2 } } { D _ { k , i } } \geq 2 \sum _ { i = 1 } ^ { m } \eta _ { i } ^ { 2 } ( D _ { t + 1 , i } - D _ { 1 , i } ) ,
$$

which together with (E.6) implies (denoting $\underline { { \eta } } ^ { 2 } : = \operatorname * { m i n } _ { i \in [ m ] } \eta _ { i } ^ { 2 } )$

$$
D _ { t + 1 , i } \leq \sum _ { i = 1 } ^ { m } D _ { t + 1 , i } \leq \frac { 1 } { \underline { { \eta } } ^ { 2 } } \sum _ { i = 1 } ^ { m } \eta _ { i } ^ { 2 } D _ { 1 , i } + \frac { M _ { 1 } } { \underline { { \eta } } ^ { 2 } } : = M _ { 2 } , \quad \forall i \in [ m ] .
$$

Since $\begin{array} { r } { D _ { k + 1 , i } ^ { 2 } \; = \; D _ { 1 , i } ^ { 2 }   +   \frac { 1 } { \eta _ { i } ^ { 2 } } \sum _ { j = 1 } ^ { k } \| \mathcal { G } _ { j , i } \| ^ { 2 } } \end{array}$ , summing over $i   =   1 , \ldots , m$ gives $\begin{array} { r l } { \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } \; = } & { { } } \end{array}$ $\textstyle \sum _ { i = 1 } ^ { m } \eta _ { i } ^ { 2 } ( D _ { t + 1 , i } ^ { 2 } - D _ { 1 , i } ^ { 2 } )$ , which together with the boundedness of $D _ { t + 1 , i }$ implies that

$$
\sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } \leq \sum _ { i = 1 } ^ { m } \eta _ { i } ^ { 2 } ( M _ { 2 } + D _ { 1 , i } ) ( D _ { t + 1 , i } - D _ { 1 , i } ) \leq ( M _ { 2 } + \operatorname* { m a x } _ { i } D _ { 1 , i } ) M _ { 1 } ,
$$

hence $\begin{array} { r } { \frac { 1 } { t } \sum _ { k = 1 } ^ { t } \| \mathcal { G } _ { k } \| ^ { 2 } = O ( 1 / t ) } \end{array}$ . The block-diagonal scheme extends to the convex settings with an analogous analysis, and the bounded-step derivation in Appendix E.1 carries over verbatim with $\beta _ { i }$ in place of L.

## F Extension to Hölder Smoothness for Convex Functions

For convex objectives, Orabona [34] showed that AdaGrad can adapt to Hölder smoothness, which interpolates between smoothness and Lipschitzness. This universal adaptation was later extended in Rodomanov et al. [38]. Inspired by their work, we extend the convex analysis for both Algorithm 1 and Algorithm 2 under the Hölder-smooth condition.

A function $f : \mathbb { R } ^ { d } \rightarrow \mathbb { R }$ is $( L _ { \nu } , \nu )$ -Hölder smooth with $L _ { \nu } > 0$ and $\nu \in [ 0 , 1 ]$ if

$$
\| \nabla f ( x ) - \nabla f ( y ) \| \leq L _ { \nu } \| x - y \| ^ { \nu } , \qquad x , y \in \mathbb { R } ^ { d } .
$$

The endpoint $\nu   =   1$ gives standard L-smoothness; $\nu   =   0$ includes differentiable G-Lipschitz functions with $L _ { 0 } = 2 G$ . Note that the Hölder smoothness condition also implies [34, Theorem 1]:

$$
f ( y ) \leq f ( x ) + \langle \nabla f ( x ) , y - x \rangle + \frac { L _ { \nu } } { 1 + \nu } \| y - x \| ^ { 1 + \nu } , \qquad x , y \in \mathbb { R } ^ { d } .\tag{F.1}
$$

## F.1 Convergence of Algorithm 1 under Hölder smoothness

**Theorem 7.** Suppose f is convex and $( L _ { \nu } , \nu ) \text {-} H \ddot { o } l d e r$ smooth for some $\nu   \in   [ 0 , 1 ]$ , and Assumptions 1(b) and 2 hold. Let $\{ x _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 1 with $b _ { k } \equiv 1$ and any $\gamma , \eta > 0$ . Then, for every $t \geq 1$ , the averaged iterate $\textstyle { \bar { x } } _ { t } = t ^ { - 1 } \sum _ { k = 1 } ^ { t } x _ { k + 1 }$ satisfies

$$
\mathbb { E } [ F ( \bar { x } _ { t } ) - F ^ { * } ] \lesssim \Big ( t ^ { - \frac { 1 + \nu } { 2 } } + \frac { \sigma } { \sqrt { t } } \Big ) \big [ 1 + \operatorname { l o g } \big ( 1 + t ^ { \frac { 1 - \nu } { 2 } } + \sigma \sqrt { t } \big ) \big ] ^ { \frac { 1 + \nu } { 2 } } .
$$

Proof. For the cases $\nu = 0$ and $\nu = 1$ , the result follows directly from Theorem 3 and Theorem 4, respectively. Hereafter, we assume $0 < \nu < 1$

Recall that $\Delta _ { k }   : =   F \big ( x _ { k } \big )   -   F ^ { * }$ and $\delta _ { k }   : =   \nabla f ( x _ { k } )   -   g _ { k }$ , and let $d _ { k }   : =   \| x _ { k + 1 }   -   x _ { k } \|$ . Since $S _ { k + 1 } ^ { 2 }   =   S _ { k } ^ { 2 } ( \stackrel { \sim } { 1 + } d _ { k } ^ { 2 } / \dot { \eta ^ { 2 } } )$ and $d _ { k } \; \leq \; 2 D$ by Assumption 1(b), applying $(\mathrm { A } . 2 )$ in Lemma 5 with $a _ { k } \stackrel { \cdot } { = } S _ { k } ^ { 2 } d _ { k } ^ { 2 } / \eta ^ { 2 } , A _ { k } = S _ { k + 1 } ^ { 2 }$ , and $C = 4 D ^ { 2 } / \eta ^ { 2 }$ then gives

$$
\sum _ { k = 1 } ^ { t } d _ { k } ^ { 2 } = \eta ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { a _ { k } } { A _ { k - 1 } } \leq 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } .
$$

Applying Hölder’s inequality to $\{ d _ { k } ^ { 1 + \nu } \}$ and {1} with conjugate exponents $p   =   2 / ( 1 + \nu )$ and $q = 2 / ( 1 - \nu )$ , respectively, we obtain from the above inequality that

$$
\sum _ { k = 1 } ^ { t } d _ { k } ^ { 1 + \nu } \leq t ^ { \frac { 1 - \nu } { 2 } } \left( \sum _ { k = 1 } ^ { t } d _ { k } ^ { 2 } \right) ^ { \frac { 1 + \nu } { 2 } } \lesssim t ^ { \frac { 1 - \nu } { 2 } } \left( \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } \right) ^ { \frac { 1 + \nu } { 2 } } .\tag{F.2}
$$

To proceed, rearranging (B.2) gives

$$
\langle g _ { k } , x _ { k + 1 } - x _ { k } \rangle + h ( x _ { k + 1 } ) - h ( x _ { k } ) \leq - \frac { S _ { k } } { \eta } d _ { k } ^ { 2 } .
$$

Therefore, applying (F.1) and using $\nabla f ( x _ { k } ) = g _ { k } + \delta _ { k }$ , we get

$$
\begin{aligned} { \Delta _ { k + 1 } - \Delta _ { k } } & { { } \leq \langle g _ { k } , x _ { k + 1 } - x _ { k } \rangle + h ( x _ { k + 1 } ) - h ( x _ { k } ) + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle + \frac { L _ { \nu } } { 1 + \nu } d _ { k } ^ { 1 + \nu } } \\ { } & { { } \leq - \frac { S _ { k } } { \eta } d _ { k } ^ { 2 } + \frac { L _ { \nu } } { 1 + \nu } d _ { k } ^ { 1 + \nu } + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle . } \\ \end{aligned}\tag{F.3}
$$

Summing (F.3) over $k = 1 , \ldots , t$ and rearranging then yields

$$
2 \eta ( S _ { t + 1 } - \gamma ) \leq \sum _ { k = 1 } ^ { t } \frac { S _ { k } d _ { k } ^ { 2 } } { \eta } \leq \Delta _ { 1 } + \frac { L _ { \nu } } { 1 + \nu } \sum _ { k = 1 } ^ { t } d _ { k } ^ { 1 + \nu } + \sum _ { k = 1 } ^ { t } \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle ,
$$

where the first inequality uses $\textstyle \sum _ { k = 1 } ^ { t } S _ { k } d _ { k } ^ { 2 } / \eta = \eta \sum _ { k = 1 } ^ { t } \| \widetilde { \mathcal { G } } _ { k } \| ^ { 2 } / S _ { k } \geq 2 \eta ( S _ { t + 1 } - \gamma )$ from (A.1). We next bound $m _ { t } : = \mathbb { E } [ S _ { t + 1 } / \gamma ] \geq 1$ . Taking expectations on both sides of the above inequality and applying (F.2) and Lemma 1 with $b _ { k } = 1$ and 2D in place of D gives

$$
\begin{aligned} { m _ { t } \lesssim } & { { } 1 + t ^ { \frac { 1 - \nu } { 2 } } \mathbb { E } \big [ ( \operatorname { l o g } ( S _ { t + 1 } / \gamma ) ) ^ { \frac { 1 + \nu } { 2 } } \big ] + \sigma \sqrt { t \operatorname { l o g } m _ { t } } } \\ { \lesssim } & { { } 1 + t ^ { \frac { 1 - \nu } { 2 } } ( \operatorname { l o g } m _ { t } ) ^ { \frac { 1 + \nu } { 2 } } + \sigma \sqrt { t \operatorname { l o g } m _ { t } } , } \\ \end{aligned}
$$

where the last inequality uses the concavity of $u \mapsto ( \log u ) ^ { a }$ for $a \in [ 0 , 1 ]$ on $[ 1 , \infty )$ . For simplicity, set

$$
H _ { t } : = 1 + t ^ { \frac { 1 - \nu } { 2 } } + \sigma \sqrt { t } .
$$

Then it follows from $\nu \in [ 0 , 1 ]$ that

$$
m _ { t } \leq C H _ { t } ( 1 + \operatorname { l o g } m _ { t } ) ^ { \frac { 1 + \nu } { 2 } } \leq C H _ { t } ( 1 + \operatorname { l o g } m _ { t } )\tag{F.4}
$$

for some constant $C > 0$ . Applying log $x \leq x - 1$ with $x = m _ { t } / ( 2 C H _ { t } )$ to the above inequality gives

$$
m _ { t } \leq 2 C H _ { t } \operatorname { l o g } ( 2 C H _ { t } ) ,
$$

(F.1)

which then implies log $m _ { t } \lesssim 1 + \log H _ { t }$ and hence we obtain from (F.4) that

$$
m _ { t } \lesssim H _ { t } ( 1 + \operatorname { l o g } H _ { t } ) ^ { \frac { 1 + \nu } { 2 } } .\tag{F.5}
$$

For the objective gap, convexity gives $f ( x _ { k } ) - f ( x ^ { * } ) \leq \langle \nabla f ( x _ { k } ) , x _ { k } - x ^ { * } \rangle$ , which together with $( x , y ) = ( x _ { k } , x _ { k + 1 } )$ yields

$$
f ( x _ { k + 1 } ) - f ( x ^ { * } ) \leq \langle \nabla f ( x _ { k } ) , x _ { k + 1 } - x ^ { * } \rangle + \frac { L _ { \nu } } { 1 + \nu } d _ { k } ^ { 1 + \nu } .
$$

Combining the above inequality with (C.5), $\nabla f ( x _ { k } ) = g _ { k } + \delta _ { k }$ , and $\langle \delta _ { k } , x _ { k + 1 } - x ^ { * } \rangle = \langle \delta _ { k } , x _ { k } -$ $\left| x ^ { * } \right\rangle + \left\langle \delta _ { k } , x _ { k + 1 } - x _ { k } \right\rangle$ leads to

$$
\begin{aligned} { \Delta _ { k + 1 } \leq } & { { } \frac { S _ { k } } { 2 \eta } \big ( \| x _ { k } - x ^ { * } \| ^ { 2 } - \| x _ { k + 1 } - x ^ { * } \| ^ { 2 } - d _ { k } ^ { 2 } \big ) + \frac { L _ { \nu } } { 1 + \nu } d _ { k } ^ { 1 + \nu } } \\ { } & { { } + \langle \delta _ { k } , x _ { k } - x ^ { * } \rangle + \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle . } \\ \end{aligned}
$$

Summing the above inequality over $k = 1 , \ldots , t$ and taking expectations, we obtain from (C.15), $\mathbb { E } [ \langle \delta _ { k } , \tilde { x _ { k } } - x ^ { * } \rangle ] = 0 , \dot { ( \mathrm { F . 2 } ) }$ , (F.5), and Lemma 1 with $b _ { k } = 1$ and 2D in place of D that

$$
\begin{aligned} { \mathbb { E } \Big [ \sum _ { k = 1 } ^ { t } \Delta _ { k + 1 } \Big ] \leq } & { { } \frac { D ^ { 2 } \mathbb { E } [ S _ { t + 1 } ] } { 2 \eta } + \frac { L _ { \nu } } { 1 + \nu } \sum _ { k = 1 } ^ { t } \mathbb { E } [ d _ { k } ^ { 1 + \nu } ] + \sum _ { k = 1 } ^ { t } \mathbb { E } [ \langle \delta _ { k } , x _ { k + 1 } - x _ { k } \rangle ] } \\ { \lesssim } & { { } m _ { t } + t ^ { \frac { 1 - \nu } { 2 } } ( \operatorname { l o g } m _ { t } ) ^ { \frac { 1 + \nu } { 2 } } + \sigma \sqrt { t \operatorname { l o g } m _ { t } } } \\ { \lesssim } & { { } H _ { t } ( 1 + \operatorname { l o g } H _ { t } ) ^ { \frac { 1 + \nu } { 2 } } . } \\ \end{aligned}
$$

Finally, the result follows from the convexity of F and $\begin{array} { l l } { H _ { t } / t \lesssim t ^ { - ( 1 + \nu ) / 2 } + \sigma / \sqrt { t } , } \\ \end{array}$ , which completes the proof. □

## F.2 Convergence of Algorithm 2 under Hölder smoothness

**Theorem 8.** Suppose f is convex and $( L _ { \nu } , \nu )$ -Hölder smooth for some $\nu \in [ 0 , 1 ]$ , and Assumptions 2 and 3 hold. Let $\{ y _ { k } \} _ { k \geq 1 }$ be generated by Algorithm 2 with $b _ { k } \equiv 1 ,   \gamma > 0 ,$ , and $\eta > \sqrt { 2 } D / 2$ . Then for any $t \geq 1$ , we have

$$
\mathbb { E } [ F ( y _ { t + 1 } ) - F ^ { * } ] \lesssim \Big ( t ^ { - \frac { 1 + 3 \nu } { 2 } } + \frac { \sigma } { \sqrt { t } } \Big ) \big [ 1 + \operatorname { l o g } \big ( 1 + t ^ { \frac { 3 ( 1 - \nu ) } { 2 } } + \sigma t ^ { 3 / 2 } \big ) \big ] ^ { \frac { 1 + \nu } { 2 } } .
$$

Proof. For the cases $\nu = 0$ and $\nu = 1$ , the result follows directly from Theorem 5 and Theorem $^ { 6 , }$ respectively. Hereafter, we assume $0 < \nu < 1$

Recall that $\Delta _ { k } : = F \big ( y _ { k } \big ) - F ^ { * }$ and $\delta _ { k } : = \nabla f ( x _ { k } ) - g _ { k }$ . For ease of notation, let $d _ { k } : = \left\| z _ { k + 1 } - z _ { k } \right\|$ and $\begin{array} { r } { W _ { t } : = \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 2 } } \end{array}$ . Since $S _ { k + 1 } ^ { 2 }   =   S _ { k } ^ { 2 } ( 1 + d _ { k } ^ { 2 } / \eta ^ { 2 } )$ , with $d _ { k } \leq 2 D$ by Assumption $^ { 3 , }$ we have from (A.2) in Lemma 5 with $a _ { k } = S _ { k } ^ { 2 } d _ { k } ^ { 2 } / \eta ^ { 2 } , A _ { k } = S _ { k + 1 } ^ { 2 }$ , and $C = 4 D ^ { 2 } / \eta ^ { 2 }$ that

$$
\sum _ { k = 1 } ^ { t } d _ { k } ^ { 2 } = \eta ^ { 2 } \sum _ { k = 1 } ^ { t } \frac { a _ { k } } { A _ { k - 1 } } \leq 2 ( \eta ^ { 2 } + 4 D ^ { 2 } ) \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } .
$$

Applying Hölder’s inequality to $\{ \alpha _ { k } ^ { 1 - \nu } \}$ and $\{ d _ { k } ^ { 1 + \nu } \}$ with conjugate exponents $p = 2 / ( 1 - \nu )$ and $q = 2 / ( 1 + \nu )$ respectively then gives

$$
\sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 1 - \nu } d _ { k } ^ { 1 + \nu } \leq W _ { t } ^ { \frac { 1 - \nu } { 2 } } \left( \sum _ { k = 1 } ^ { t } d _ { k } ^ { 2 } \right) ^ { \frac { 1 + \nu } { 2 } } \lesssim W _ { t } ^ { \frac { 1 - \nu } { 2 } } \left( \operatorname { l o g } \frac { S _ { t + 1 } } { \gamma } \right) ^ { \frac { 1 + \nu } { 2 } } .\tag{F.6}
$$

Applying (F.1) at $( x _ { k } , y _ { k + 1 } )$ and using $y _ { k + 1 } - x _ { k } = \theta _ { k } ( z _ { k + 1 } - z _ { k } )$ and (D.5) with $x = x ^ { * }$ leads to

$$
\begin{aligned} { f ( y _ { k + 1 } ) } & { { } \leq f ( x _ { k } ) + \theta _ { k } \langle \nabla f ( x _ { k } ) , z _ { k + 1 } - z _ { k } \rangle + \frac { L _ { \nu } } { 1 + \nu } \theta _ { k } ^ { 1 + \nu } d _ { k } ^ { 1 + \nu } } \\ { } & { { } \leq ( 1 - \theta _ { k } ) f ( y _ { k } ) + \theta _ { k } f ( x ^ { * } ) + \theta _ { k } \langle \nabla f ( x _ { k } ) , z _ { k + 1 } - x ^ { * } \rangle + \frac { L _ { \nu } } { 1 + \nu } \theta _ { k } ^ { 1 + \nu } d _ { k } ^ { 1 + \nu } . } \\ \end{aligned}
$$

Substituting $\nabla f ( x _ { k } )   =   g _ { k }   +   \delta _ { k }$ into the above inequality, applying (D.10) with $x   =   x ^ { * }$ , a nd multiplying both sides by $\alpha _ { k } ^ { 2 }$ , we obtain

$$
\begin{aligned} { \alpha _ { k } ^ { 2 } \Delta _ { k + 1 } \leq } & { { } \alpha _ { k - 1 } ^ { 2 } \Delta _ { k } + \frac { S _ { k } } { 2 \eta } \big ( \| z _ { k } - x ^ { * } \| ^ { 2 } - \| z _ { k + 1 } - x ^ { * } \| ^ { 2 } - d _ { k } ^ { 2 } \big ) + \frac { L _ { \nu } } { 1 + \nu } \alpha _ { k } ^ { 1 - \nu } d _ { k } ^ { 1 + \nu } } \\ { } & { { } + \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle , } \\ \end{aligned}
$$

where we used $\theta _ { k } = 1 / \alpha _ { k }$ and $\alpha _ { k } ^ { 2 } - \alpha _ { k } = \alpha _ { k - 1 } ^ { 2 }$ to simplify the result. Summing this inequality over $k   =   1 , \ldots , t ,$ , we further obtain from (D.15) and $\textstyle \sum _ { k = 1 } ^ { t } S _ { k } d _ { k } ^ { 2 } / ( 2 \eta ) { = } \eta \sum _ { k = 1 } ^ { t } \| \widetilde { \mathcal { G } } _ { z , k } \| ^ { 2 } / ( 2 S _ { k } ) { \geq }$ $\eta ( S _ { t + 1 } - \gamma )$ due to (A.1) that

$$
\begin{aligned} { \alpha _ { t } ^ { 2 } \Delta _ { t + 1 } + \left( \eta - \frac { D ^ { 2 } } { 2 \eta } \right) S _ { t + 1 } \leq } & { { } \eta \gamma + \frac { L _ { \nu } } { 1 + \nu } \sum _ { k = 1 } ^ { t } \alpha _ { k } ^ { 1 - \nu } d _ { k } ^ { 1 + \nu } } \\ { } & { { } + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k + 1 } - z _ { k } \rangle + \sum _ { k = 1 } ^ { t } \alpha _ { k } \langle \delta _ { k } , z _ { k } - x ^ { * } \rangle . } \\ \end{aligned}\tag{F.7}
$$

Let $m _ { t } : = \mathbb { E } [ S _ { t + 1 } / \gamma ] \geq 1$ . Note that the coefficient of $S _ { t + 1 }$ in (F.7) is positive due to $\eta > D / \sqrt { 2 }$ and that the last sum there has zero expectation. Therefore, taking expectations on both sides of (F.7) and applying (F.6) and Lemma 10 gives

$$
m _ { t } \lesssim 1 + W _ { t } ^ { \frac { 1 - \nu } { 2 } } ( \operatorname { l o g } m _ { t } ) ^ { \frac { 1 + \nu } { 2 } } + \sigma \sqrt { W _ { t } \operatorname { l o g } m _ { t } } .
$$

For simplicity, set

$$
H _ { t } : = 1 + W _ { t } ^ { \frac { 1 - \nu } { 2 } } + \sigma \sqrt { W _ { t } } .
$$

Then it follows from the same argument as in the proof of Theorem 7 that

$$
m _ { t } \lesssim H _ { t } ( 1 + \operatorname { l o g } H _ { t } ) ^ { \frac { 1 + \nu } { 2 } } .
$$

To bound $\mathbb { E } [ \Delta _ { t + 1 } ]$ , we drop the nonnegative $S _ { t + 1 }$ term in (F.7) and take expectations to obtain

$$
\alpha _ { t } ^ { 2 } \mathbb { E } [ \Delta _ { t + 1 } ] \lesssim 1 + W _ { t } ^ { \frac { 1 - \nu } { 2 } } ( \operatorname { l o g } m _ { t } ) ^ { \frac { 1 + \nu } { 2 } } + \sigma \sqrt { W _ { t } \operatorname { l o g } m _ { t } } \lesssim H _ { t } ( 1 + \operatorname { l o g } H _ { t } ) ^ { \frac { 1 + \nu } { 2 } } .\tag{F.8}
$$

Finally, (D.12) gives $\alpha _ { t } \geq ( t + 1 ) / 2$ and $W _ { t } \leq t ( t + 1 ) ^ { 2 } \leq 4 t ^ { 3 }$ , which further implies

$$
\frac { H _ { t } } { \alpha _ { t } ^ { 2 } } \lesssim t ^ { - \frac { 1 + 3 \nu } { 2 } } + \frac { \sigma } { \sqrt { t } } , \qquad \operatorname { l o g } H _ { t } \lesssim 1 + \operatorname { l o g } ( 1 + t ^ { \frac { 3 ( 1 - \nu ) } { 2 } } + \sigma t ^ { 3 / 2 } ) .
$$

Then the result follows from dividing both sides of (F.8) by $\alpha _ { t } ^ { 2 } ,$ , which completes the proof. □

## G Additional Experiments

This section provides additional experimental results that complement Section 6.

## G.1 Regularized logistic regression

We evaluate the performance of Algorithms 1 and 2 on a convex composite problem: binary logistic regression with $\ell _ { 1 }$ regularization and box constraints,

$$
\operatorname* { m i n } _ { x \in [ - R , R ] ^ { d } } F ( x ) : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname { l o g } \left( 1 + \operatorname { e x p } \left( - b _ { i } x ^ { \top } a _ { i } \right) \right) + \lambda \| x \| _ { 1 } .\tag{G.1}
$$

Here, $( a _ { i } , b _ { i } ) \; \in \; \mathbb { R } ^ { d }   \times   \{ - 1 , 1 \}$ denotes the i-th sample with feature vector $a _ { i }   \in   \mathbb { R } ^ { d }$ and label $b _ { i } \in \{ \dot { - 1 } , 1 \}$ . This problem fits into the composite formulation (1.1) by defining

$$
f : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname { l o g } \left( 1 + \operatorname { e x p } \left( - b _ { i } \langle \cdot , a _ { i } \rangle \right) \right) , \quad h : = \lambda \| \cdot \| _ { 1 } + \iota _ { [ - R , R ] ^ { d } } ( \cdot ) .
$$

![](images/page_34_image_0.jpg)

Figure 3: Comparison between Algorithms 1 and 2 for the regularized logistic regression problem (G.1) on the w6a dataset under different values of η. The averaged iterates are defined as $\bar { x } _ { t } : =$ $\textstyle { \frac { 1 } { t } } \sum _ { k = 1 } ^ { t } x _ { k + 1 }$ for Algorithm 1 and $\textstyle \bar { y } _ { t } : = \frac { 1 } { \sum _ { k = 1 } ^ { t } \alpha _ { k } } \sum _ { k = 1 } ^ { t } \alpha _ { k } y _ { k }$ for Algorithm 2.

For the experiments on (G.1), we set $R   =   5 0$ . Since the objective function $F$ is convex, we evaluate optimality using the suboptimality gap $F ( x ) - F ^ { * }$ , where the optimal objective value $F ^ { * }$ is approximated using the Python package CVXPY.

**Comparison between Algorithms 1 and 2.** We first set the $\ell _ { 1 }$ regularization parameter to $\lambda = 1 0 ^ { - 3 }$ and compare the convergence behavior of Algorithms 1 and 2 on the w6a dataset [6] using a fixed batch size of 512. To assess robustness with respect to hyperparameter choices, we fix $\gamma = 1$ and consider four values of $\eta \in \{ 0 . 1 , 1 , 1 0 , 1 0 0 \}$ for both algorithms. Recall that Theorem 4 establishes convergence at the averaged iterate for Algorithm 1, whereas Theorem 6 guarantees last-iterate convergence for Algorithm 2. This motivates evaluating performance at both the last and averaged iterates.

The results are presented in Figure 3. We observe that Algorithm 1 achieves stable convergence in terms of the averaged iterate across all choices of $\eta ,$ but its last-iterate performance degrades as η increases. In contrast, Algorithm 2 exhibits robust convergence at both the last and averaged iterates, with similar convergence behavior across different values of $\eta .$ These observations are consistent with Theorems 4 and 6.

**Comparison in Non-Composite Settings.** We further compare Algorithms 1 and 2 with existing adaptive accelerated methods UniXGrad [16] and AcceleGrad [26]. Since the latter two methods are designed for non-composite problems, we focus on the special case $\lambda   =   0$ . To conduct the experiments, we use the connect-4 dataset [6] and split it into training (80%) and test (20%) sets. For all methods, we set the batch size to $b = 5 1 2$ and run the algorithms for 1000 epochs. We fix $\eta = 1 0$ for Algorithms 1 and 2, and use the same initial step sizes for UniXGrad and AcceleGrad to ensure a fair comparison. All other settings are kept consistent with the previous experiment.

Figure 4 reports the convergence at both the last and averaged iterates, as well as test accuracies for the four methods. We observe that Algorithm 2 and AcceleGrad achieve comparable and strong performance in both convergence and test accuracy. In contrast, Algorithm 1 converges more slowly and yields lower test accuracy in the early stages. Moreover, UniXGrad exhibits fast convergence in terms of averaged iterates and improves test accuracy quickly, but its last-iterate behavior is highly unstable.

![](images/page_35_chart_0.jpg)

(a) Last iterate

![](images/page_35_chart_2.jpg)

(b) Averaged iterate

![](images/page_35_chart_4.jpg)

(c) Test accuracy

Figure 4: Comparison among Algorithm 1, Algorithm 2, UniXGrad, and AcceleGrad for solving the logistic regression problem (G.1) with $\lambda = 0$ on the connect-4 dataset.

Table 2: Selected hyperparameters for the full-gradient comparisons. PG step sizes are in units of $1 / L$

|  |  | Nonconv | ex SVM | (6.1) | Logis | tic regre | ssion (G.1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Method | Parameter | MNIST | a9a | w6a | w6a | a9a | connect-4 |
| Algorithm 1 | η | 10 | 10 | 100 | 100 | 100 | 1000 |
| Algorithm 2 | η | 10 | 10 | 100 | 100 | 10 | 10 |
| AdaGrad-Norm | η | 10 | 10 | 100 | 100 | 100 | 100 |
| AdaGrad (diag.) | η | 10 | 10 | 100 | 100 | 10 | 10 |
| UniSgd | Dˆ | 10 | 10 | 100 | 100 | 100 | 100 |
| UniFastSgd | Dˆ | - | - | - | 100 | 10 | 10 |
| PG | αL | 1 | 10 | 10 | 10 | 1 | 1 |

## G.2 Full-gradient comparisons

**Setup.** We solve the nonconvex SVM problem (6.1) with $\mu = \lambda = 1 0 ^ { - 3 }$ on MNIST, a9a, and w6a, and logistic regression (G.1) with $\lambda = \stackrel { \star } { 1 0 ^ { - 3 } }$ on w6a, a9a, and connect-4 [6], using $R = 5 0 , \gamma = 1$ and $x _ { 1 } = 0 .$ . For MNIST, we use the binary labels of Section 6, and for connect-4, we assign the label +1 to wins and −1 to losses and draws. All methods use full gradients for 5000 iterations. We report the relative gradient mapping norm $\| \mathcal { G } ( x _ { t } ) \| / \| \mathcal { G } ( x _ { 1 } ) \|$ for (6.1) and the relative objective gap $( \widetilde { F ( x _ { t } ) } - F ^ { * } ) / ( \widetilde { F ( x _ { 1 } ) } - F ^ { * } )$ for (G.1), at the last iterate $( y _ { t }$ for Algorithm 2). We estimate $F ^ { * }$ from a solution satisfying $\| \mathcal { G } ( \cdot ) \| \stackrel { \cdot } { < } 1 0 ^ { - 9 }$

**Methods.** We compare Algorithms 1 and 2 with AdaGrad-Norm and coordinate-wise AdaGrad [8] (denoted AdaGrad (diag.) in the tables and figures), UniSgd and UniFastSgd [38], DoG [14], DoWG [18], and PG, all with proximal steps. UniSgd and UniFastSgd use the same initial step-size grid as our methods, parameterized by $\hat { D } / \gamma$ with diameter estimate $\hat { D }$ . UniFastSgd is used only for logistic regression. For DoG and DoWG, we set the initial distance estimate $r _ { \epsilon } = 1 0 ^ { - 6 }$

**Hyperparameters.** We use $\eta \in \{ 0 . 1 , 1 , 1 0 , 1 0 0 , 1 0 0 0 \}$ for our methods and both AdaGrad variants, the same grid for $\hat { D } ,$ and $\alpha \in \{ 0 . 0 1 , 0 . 1 , 1 , 1 0 \} / L$ for PG. Here, $\begin{array} { r } { L = \frac { 4 } { 3 \sqrt { 3 } } \lambda _ { \operatorname* { m a x } } ( A ^ { \top } A / n ) + \mu } \end{array}$ for (6.1) and $\begin{array} { r } { L = \frac { 1 } { 4 } \lambda _ { \operatorname* { m a x } } ( A ^ { \top } A / n ) } \end{array}$ for (G.1), with A the feature matrix. For hyperparameter tuning, we select the value reaching relative accuracy $1 0 ^ { - 6 }$ with the fewest gradient evaluations, or the smallest final relative error if none reaches it. Table 2 lists the selected values.

**Results.** Tables 3–4 and Figures 5–6 show that Algorithm 1 is competitive with the AdaGrad variants and UniSgd, and reaches $\bar { 1 } 0 ^ { - 6 }$ fastest on connect-4. DoWG and PG perform best on several other datasets. Acceleration helps at moderate accuracies in logistic regression but does not improve the highest-accuracy results, while Algorithm 2 stalls in the nonconvex runs (see also Remark 4).

## G.3 Constant and increasing batch sizes

**Setup.** We run Algorithm 1 with $\eta   =   1 0$ and $\gamma   =   1$ for 200 epochs on the nonconvex SVM problem (6.1) with a9a and the logistic regression problem (G.1) with w6a, using the accuracy

Table 3: Full-gradient SVM (6.1): gradient evaluations to reach $\| \mathcal { G } ( x _ { t } ) \| / \| \mathcal { G } ( x _ { 1 } ) \| \leq \epsilon$ and time (seconds) to reach $\epsilon = 1 0 ^ { - 6 }$ , with the hyperparameters from Table 2. Bold marks the best entry in each column; “–” means the target is not reached within 5000 iterations.

<table><tr><td></td><td colspan="4">MNIST</td><td colspan="4"> $\mathrm { a 9 a }$ </td><td colspan="4"> $\mathbf { w 6 a }$ </td></tr><tr><td>Method</td><td> $1 0 ^ { - 2 }$ </td><td> $1 0 ^ { - 4 }$ </td><td> $1 0 ^ { - 6 }$ </td><td>Time</td><td> $1 0 ^ { - 2 }$ </td><td> $1 0 ^ { - 4 }$ </td><td> $1 0 ^ { - 6 }$ </td><td>Time</td><td> $1 0 ^ { - 2 }$ </td><td> $1 0 ^ { - 4 }$ </td><td> $1 0 ^ { - 6 }$ </td><td>Time</td></tr><tr><td>Algorithm 1</td><td>115</td><td>495</td><td>934</td><td>2.91</td><td>13</td><td>406</td><td>850</td><td>0.28</td><td>13</td><td>32</td><td>62</td><td>0.02</td></tr><tr><td>Algorithm 2</td><td>425</td><td>一</td><td></td><td>一</td><td>49</td><td></td><td>1</td><td>一</td><td>34</td><td>1574</td><td>1</td><td></td></tr><tr><td>AdaGrad-Norm</td><td>118</td><td>518</td><td>1005</td><td>3.13</td><td>14</td><td>407</td><td>860</td><td>0.28</td><td>13</td><td>32</td><td>62</td><td>0.02</td></tr><tr><td>AdaGrad (diag.)</td><td>115</td><td>497</td><td>940</td><td>2.93</td><td>17</td><td>401</td><td>851</td><td>0.28</td><td>13</td><td>32</td><td>60</td><td>0.02</td></tr><tr><td>UniSgd</td><td>115</td><td>488</td><td>920</td><td>2.87</td><td>14</td><td>406</td><td>849</td><td>0.28</td><td>14</td><td>34</td><td>63</td><td>0.02</td></tr><tr><td>DoG</td><td>366</td><td>1033</td><td>1827</td><td>5.69</td><td>703</td><td>2008</td><td>3860</td><td>1.27</td><td>264</td><td>1246</td><td>2540</td><td>0.92</td></tr><tr><td>DoWG</td><td>103</td><td>270</td><td>500</td><td>1.56</td><td>36</td><td>150</td><td>249</td><td>0.08</td><td>38</td><td>70</td><td>122</td><td>0.04</td></tr><tr><td>PG</td><td>355</td><td>1530</td><td>2889</td><td>8.99</td><td>22</td><td>161</td><td>300</td><td>0.10</td><td>13</td><td>31</td><td>60</td><td>0.02</td></tr></table>

![](images/page_36_chart_2.jpg)

Figure 5: Nonconvex SVM (6.1) with full gradients: relative gradient mapping norm versus gradient evaluations, with the hyperparameters of Table 2.

Table 4: Full-gradient logistic regression $( \mathrm { G . 1 ) : }$ gradient evaluations to reach $( F ( x _ { t } )   -   F ^ { * } ) / ( F ( x _ { 1 } )   -$ $F ^ { * } ) \leq$ ϵ and time (seconds) to reach $\epsilon = 1 0 ^ { - 6 }$ , with the hyperparameters from Table 2. Bold marks the best entry in each column; “–” means the target is not reached within 5000 iterations.

<table><tr><td></td><td colspan="4">w6a</td><td colspan="4"> $\mathrm { a 9 a }$ </td><td colspan="4">connect-4</td></tr><tr><td>Method</td><td> $1 0 ^ { - 2 }$ </td><td> $1 0 ^ { - 4 }$ </td><td> $1 0 ^ { - 6 }$ </td><td> $\mathrm { T i m e }$ </td><td> $1 0 ^ { - 2 }$ </td><td> $1 0 ^ { - 4 }$ </td><td> $1 0 ^ { - 6 }$ </td><td> $\mathrm { T i m e }$ </td><td> $1 0 ^ { - 2 }$ </td><td> $1 0 ^ { - 4 }$ </td><td> $1 0 ^ { - 6 }$ </td><td>Time</td></tr><tr><td>Algorithm 1</td><td>10</td><td>75</td><td>173</td><td>0.07</td><td>879</td><td>896</td><td>1041</td><td>0.39</td><td>611</td><td>830</td><td>1262</td><td>1.18</td></tr><tr><td>Algorithm 2</td><td>9</td><td>79</td><td>812</td><td>0.31</td><td>44</td><td>397</td><td>3988</td><td>1.49</td><td>66</td><td>331</td><td>2726</td><td>2.40</td></tr><tr><td>AdaGrad-Norm</td><td>10</td><td>75</td><td>174</td><td>0.06</td><td>831</td><td>848</td><td>998</td><td>0.38</td><td>2045</td><td>2399</td><td>3675</td><td>3.42</td></tr><tr><td>AdaGrad (diag.)</td><td>10</td><td>75</td><td>173</td><td>0.06</td><td>216</td><td>1122</td><td>2257</td><td>0.82</td><td>528</td><td>3592</td><td>一</td><td>一</td></tr><tr><td>UniSgd</td><td>11</td><td>76</td><td>174</td><td>0.07</td><td>237</td><td>264</td><td>530</td><td>0.20</td><td>539</td><td>1260</td><td>一</td><td></td></tr><tr><td>UniFastSgd</td><td>18</td><td>144</td><td>1440</td><td>0.53</td><td>90</td><td>784</td><td>7828</td><td>2.82</td><td>118</td><td>502</td><td>4298</td><td>3.72</td></tr><tr><td>DoG</td><td>284</td><td>1139</td><td>2390</td><td>0.90</td><td>558</td><td>1850</td><td>3391</td><td>1.26</td><td>988</td><td>3523</td><td></td><td></td></tr><tr><td>DoWG</td><td>48</td><td>79</td><td>151</td><td>0.06</td><td>96</td><td>277</td><td>491</td><td>0.18</td><td>257</td><td>828</td><td>2311</td><td>2.07</td></tr><tr><td>PG</td><td>13</td><td>26</td><td>55</td><td>0.02</td><td>229</td><td>1197</td><td>2413</td><td>0.88</td><td>951</td><td></td><td>1</td><td></td></tr></table>

![](images/page_37_chart_0.jpg)

Figure 6: Logistic regression (G.1) with full gradients: relative objective gap versus gradient evaluations, with the hyperparameters of Table 2.

measures of Appendix G.2 for both problems. One epoch corresponds to n per-sample gradient evaluations. We use the constant batch sizes $b \in \{ 0.1\bar{\%}, 1\%, 10\%, 100\% \}$ of n and the increasing batch sizes $b _ { k } = \operatorname* { m i n } \{ n , \lceil b _ { 1 } \rho ^ { k - 1 } \rceil \}$ with $b _ { 1 } = 0 . 1 \%$ of n and $\rho \in \{ 1 . 0 1 , 1 . 0 5 \}$ . We compare with UniSgd and DoWG at $b = 0 . 1 \%$ of n. UniSgd’s Dˆ is selected on the first seed using the grid and rule of Appendix G.2, giving 0.1 for SVM and 1 for logistic regression. All methods reshuffle the data each epoch.

**Results.** Figure 7 shows that constant batch sizes $b < n$ leave a residual error for the nonconvex SVM, while increasing batch sizes reduce it substantially. For logistic regression, constant mini-batches continue to improve the objective, with $b = 1 0 \%$ giving the smallest final relative gap.

![](images/page_37_chart_4.jpg)

Figure 7: Constant and increasing batch sizes for SVM on a9a (left) and logistic regression on w6a (right), with UniSgd and DoWG as baselines. Curves show geometric means over 5 seeds, with shaded bands showing standard deviation.

## G.4 Sensitivity to η and γ

We test Algorithm 1, Algorithm 2, and AdaGrad-Norm on w6a for 2000 full-gradient iterations, using $\eta \in \{ 1 0 ^ { - 2 } , 1 0 ^ { - 1 . 5 } , \stackrel { \cdot } { \ldots } , \stackrel { \cdot \cdot } { 1 0 ^ { 2 } } \} \; \mathsf { a n d } \; \overset { \cdot } { \gamma } \in \{ 1 0 ^ { - 2 } , 1 0 ^ { - 1 } , \ldots , 1 0 ^ { 2 } \}$ . Figure 8 shows similar sensitivity for Algorithm 1 and AdaGrad-Norm: small $\eta / \gamma$ slows progress, while $\gamma = 1$ and $\eta \geq 1 0$ perform well in the tested range. Algorithm 2 makes limited progress on SVM but is less sensitive to η on logistic regression.

![](images/page_38_chart_0.jpg)

Figure 9: Algorithm 2 on w6a logistic regression with full gradients (left) and $b = 1 \%$ of n (right). Dashed curves use $\eta \leq D / { \sqrt { 2 } } .$

![](images/page_38_chart_1.jpg)

Figure 8: Sensitivity to η and γ on w6a after 2000 full-gradient iterations: relative gradient mapping norm for SVM (top) and relative objective gap for logistic regression (bottom).

## G.5 Algorithm 2 with $\eta \leq D / { \sqrt { 2 } }$

Recall that our analysis requires $\eta   >   D / \sqrt { 2 }$ in Theorems 5 and 6. To show that the algorithm can still work in practice without this condition, we run Algorithm 2 on w6a logistic regression with $\gamma = 1$ and $\eta \stackrel { \cdot } { \in } \{ 1 0 ^ { - 2 } , 1 0 ^ { - 1 } , 1 , 1 0 , 1 0 ^ { 2 } \}$ , using 5000 full-gradient iterations or 50 epochs with $b   =   1 \%$ of n. We use the box $[ - 3 . 5 , 3 . 5 ] ^ { d }$ , which contains the reference solution, and take its diameter $D = 7 { \sqrt { d } } \approx 1 2 1 . 2$ as a valid bound in Assumption 3. The resulting sufficient threshold is $D / \sqrt { 2 } \approx 8 5 . 7$ Figure 9 shows convergence below this threshold, including at $\eta = 1$ and 10. Smaller values of η may slow down the convergence, while moderate values perform better with mini-batches. This is consistent with Remark 3.