# Nonsmooth Nonconvex Multi-Objective Optimization

**Ru Wang Chengchang Liu** The Chinese University of Hong Kong

## Abstract

We study stochastic multi-objective optimization with nonsmooth nonconvex objectives. We introduce (δ, ϵ)-Goldstein Pareto stationarity, which extends singleobjective Goldstein stationarity and implies approximate Pareto stationarity for smooth objectives when δ is sufficiently small. We propose the multi-gradientfree method (MGFM), which finds a (δ, ϵ)-Goldstein Pareto stationary point using $\mathcal { O } ( m ^ { 2 } d ^ { 3 / 2 } \delta ^ { - 1 } \epsilon ^ { - 4 } )$ queries to the stochastic zeroth-order oracle, where m is the number of objectives and d is the dimension. We further develop MGFM+, which uses variance reduction to improve the complexity to $\mathcal { O } ( m ^ { 2 } d ^ { \bar { 3 / 2 } } \delta ^ { - 1 } \epsilon ^ { - 3 } )$ These results establish finite-time convergence guarantees for nonsmooth nonconvex multi-objective optimization. Experiments on synthetic problems and languagemodel merging illustrate the efficiency of the proposed methods.

## 1 Introduction

Multi-objective optimization (MOO) arises when several competing criteria must be optimized jointly. It has wide applications in multi-task learning [33, 35], recommendation systems [26], hydrocarbon production [38], autonomous driving [15], and safe reinforcement learning [32]. In this paper, we consider the following MOO problem

$$
\operatorname* { m i n } _ { { \pmb x } \in \mathbb { R } ^ { d } } { \pmb f } ( { \pmb x } ) : = ( f _ { 1 } ( { \pmb x } ) , \ldots , f _ { m } ( { \pmb x } ) ) ,\tag{1}
$$

where $f _ { i } : \mathbb { R } ^ { d } \rightarrow$ R is the ith objective.

When each $f _ { i } ( \cdot )$ is smooth and nonconvex, a standard goal is to find an ϵ-Pareto stationary point of $f ( \cdot )$ . For deterministic MOO, the multiple-gradient descent algorithm (MGDA) uses a minimumnorm convex combination of the objective gradients as a common descent direction and requires $\mathcal { O } ( m \epsilon ^ { - 2 } )$ gradient evaluations [5, 11]. For stochastic MOO, the stochastic multi-gradient (SMG) method combines mini-batch gradients through a simplex-constrained quadratic program [22]. SMG takes $\mathcal { O } ( m ^ { 2 } \epsilon ^ { - 4 } )$ individual stochastic gradient evaluations to find an ϵ-Pareto stationary point. MoCo tracks the objective gradients using one sample per objective at each iteration [9] and requires $\mathcal { O } ( m ^ { 3 } \epsilon ^ { - 4 } )$ individual stochastic gradient evaluations when each $f _ { i }$ is bounded. MoCo+ uses variance reduction to improve the accuracy dependence to $\mathcal { O } ( \mathrm { { \bf p o l y } } ( m ) \epsilon ^ { \frac { \epsilon } { - 3 } } )$ [8].

When the objectives are nonsmooth, their gradients may not exist, so smooth Pareto stationarity is no longer directly applicable. Even for a single Lipschitz nonconvex objective, finding a point with a small Clarke subgradient cannot be guaranteed using finitely many first-order queries [41]. This difficulty motivates (δ, ϵ)-Goldstein stationarity, which admits finite-time guarantees for nonsmooth nonconvex optimization [12, 41]. GFM uses two-point gradient estimates to find a (δ, ϵ)-Goldstein stationary point of a single objective using $\mathcal { O } ( d ^ { 3 / 2 } \tilde { \delta } ^ { - 1 } \tilde { \epsilon ^ { - 4 } } )$ queries to the stochastic zeroth-order oracle [19]. The SZO complexity is improved to $\mathcal { O } ( d ^ { 3 / 2 } \delta ^ { - 1 } \epsilon ^ { - 3 } )$ by variance reduction [2] and further to $\mathcal { O } \bar { ( } d \bar { \delta ^ { - 1 } } \epsilon ^ { - 3 } )$ by online-to-nonconvex conversion [16]. However, it remains unclear how to extend these results to multi-objective optimization when each objective is nonsmooth and nonconvex.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author: 7liuchengchang@gmail.com.</span></small>

These developments naturally motivate two questions for MOO:

1. What is the appropriate stationarity notion to characterize the convergence of MOO with nonsmooth and nonconvex objectives?

2. Can we develop efficient methods that find such stationary points with explicit convergence guarantees?

We answer these questions by introducing Goldstein Pareto stationarity and developing two gradientfree methods. Our contributions are as follows.

• In Section 3, we introduce $( \delta , \epsilon )$ -Goldstein Pareto stationarity for nonsmooth nonconvex MOO. It reduces to $( \delta , \epsilon )$ -Goldstein stationarity when $m = 1$ and implies ϵ-Pareto stationarity for smooth objectives with a suitable choice of tolerances. We show that it suffices to find an approximate Pareto stationary point of the smoothed objectives.

• In Section 4, we propose MGFM, which combines two-point gradient estimates through a simplex-constrained quadratic program. We prove that it finds a $( \delta , \epsilon )$ -Goldstein Pareto stationary point using $\widetilde { \mathcal { O } ( m ^ { 2 } d ^ { 3 / 2 } \delta ^ { - 1 } \epsilon ^ { - 4 } ) }$ queries to the stochastic zeroth-order oracle (Theorem 4.1).

• In Section $^ { 5 , }$ we develop MGFM+, which uses recursive gradient estimates to reduce the oracle complexity to $\dot { \mathcal { O } ( m ^ { 2 } d ^ { 3 / 2 } \delta ^ { - 1 } \epsilon ^ { - 3 } ) }$ (Theorem 5.1).

Table 1: Oracle complexities for ϵ-Pareto stationarity in smooth nonconvex MOO (first two rows) and $( \delta , \epsilon )$ -Goldstein Pareto stationarity in nonsmooth optimization (last five rows). GFM, GFM+, and ZO-O2NC apply to a single objective.

| Method | Oracle | # Objectives | Complexity | Reference |
| --- | --- | --- | --- | --- |
| SMG | Stoch. gradient | m | $\mathcal { O } ( m ^ { 2 } \epsilon ^ { - 4 } )$ | [22] |
| MoCo | Stoch. gradient | m | $\mathcal { O } \dot { ( } m ^ { 3 } \epsilon ^ { - 4 } \dot { ) }$ | [9] |
| GFM | Stoch. function value | 1 | $\mathcal { O } ( \dot { d ^ { 3 / 2 } } \delta ^ { - 1 } \dot { \epsilon ^ { - 4 } } )$ | [19] |
| GFM+ | Stoch. function value | 1 | $\mathcal { O } \dot { ( } d ^ { 3 / 2 } \delta ^ { - 1 } \epsilon ^ { - 3 } \dot { ) }$ | [2] |
| ZO-O2NC | Stoch. function value | 1 | $\dot { \mathcal { O } } ( d \delta ^ { - 1 } \epsilon ^ { - 3 } )$ | [16] |
| MGFM | Stoch. function value | m | $\mathcal { O } ( m ^ { 2 } d ^ { 3 / 2 } \delta ^ { - 1 } \epsilon ^ { - 4 } )$ | Theorem 4.1 |
| MGFM+ | Stoch. function value | m | $\mathcal { O } \dot { ( } m ^ { 2 } d ^ { 3 / 2 } \delta ^ { - 1 } \epsilon ^ { - 3 } \dot { ) }$ | Theorem 5.1 |

## 2 Preliminaries

For a positive integer m, let $[ m ] = \{ 1 , \ldots , m \}$ . Vectors are denoted by bold lowercase letters, and 0 denotes the zero vector. We use $\left\| \cdot \right\|$ and $\langle \cdot , \cdot \rangle$ for the Euclidean norm and inner product, respectively. Let $\mathbb { B } = \{ \pmb { u } \in \mathbb { R } ^ { d } : \| \pmb { u } \| \leq 1 \}$ be the unit Euclidean ball, $\mathbb { S } ^ { d - 1 } = \{ \pmb { u } \in \mathbb { R } ^ { d } : \dot { \| \pmb { u } \| } = 1 \}$ be the unit sphere, and $\mathbb { B } _ { \delta } ( \pmb { x } ) = \{ \hat { \pmb { y } } \in \mathbb { R } ^ { \hat { d } } : \| \pmb { y } - \pmb { x } \| \leq \delta \}$ . For a set A, let conv $r ( A )$ denote its convex hull and dist $\begin{array} { r } { ( \pmb { x } , \mathcal { A } ) = \operatorname* { i n f } _ { \pmb { y } \in \mathcal { A } } \| \pmb { x } - \pmb { y } \| } \end{array}$ . The probability simplex is $\Delta _ { m } = \{ \alpha \in \mathbb { R } _ { + } ^ { m } : \textstyle \sum _ { i = 1 } ^ { m } \alpha _ { i } = 1 \}$ . The notation $\vec { \mathbb { E } } [ \cdot ]$ denotes expectation.

## 2.1 Function Class and Stochastic Oracle

For problem (1), each objective has the form

$$
f _ { i } ( \mathbf { \mathit { x } } ) = \mathbb { E } _ { \xi _ { i } \sim \mathcal { D } _ { i } } [ F _ { i } ( \mathbf { \mathit { x } } ; \xi _ { i } ) ] , \qquad i \in [ m ] ,
$$

where $F _ { i } ( \cdot ; \xi _ { i } )$ is a stochastic sample objective and $\mathcal { D } _ { i }$ is its sampling distribution. The stochastic zeroth-order oracle evaluates $F _ { i } ( \bar { \pmb { x } ; \xi _ { i } } )$ at a query point x. We count each evaluation of one sample objective at one point as one oracle call.

**Assumption 2.1.** For constants $L > 0$ and $\Delta \geq 0 ,$ every $i \in [ m ]$ satisfies the following conditions.

1. For almost every $\xi _ { i } ,$ , the sample objective $F _ { i } ( \cdot ; \xi _ { i } )$ is L-Lipschitz continuous on $\mathbb { R } ^ { d } .$ :

$$
\left| F _ { i } ( \boldsymbol { x } ; \xi _ { i } ) - F _ { i } ( \boldsymbol { y } ; \xi _ { i } ) \right| \leq L \left\| \boldsymbol { x } - \boldsymbol { y } \right\| \qquad \mathit { f o r \; a l l } \; \boldsymbol { x } , \boldsymbol { y } \in \mathbb { R } ^ { d } .
$$

2. The initial objective gap satisfies

$$
f _ { i } ( \pmb { x } _ { 0 } ) - \operatorname* { i n f } _ { \pmb { x } \in \mathbb { R } ^ { d } } f _ { i } ( \pmb { x } ) \leq \Delta .
$$

## 2.2 Single-Objective Nonsmooth Stationarity

We recall the subdifferentials used to measure stationarity for a locally Lipschitz function $f : \mathbb { R } ^ { d } \rightarrow$ R.

**Definition 2.1** (Clarke and Goldstein subdifferentials). The Clarke subdifferential of $f ( \cdot )$ at x is

$$
\partial f ( { \pmb x } ) : = \mathrm { c o n v } \big \{ { \pmb g } : { \pmb g } = \operatorname* { l i m } _ { k \to \infty } \nabla f ( { \pmb x } _ { k } ) , \; { \pmb x } _ { k } \to { \pmb x } \big \} ,
$$

where the limits are taken over differentiability points $x _ { k }   f _ { } { o r }$ which the gradient limit exists $I ^ { } { 3 } J .$ Following Goldstein [12], for $\delta > 0$ define the δ-Goldstein subdifferential by

$$
\partial _ { \delta } f ( { \pmb x } ) : = \mathrm { c o n v } \Bigl ( \bigcup _ { { \pmb y } \in \mathbb { B } _ { \delta } ( { \pmb x } ) } \partial f ( { \pmb y } ) \Bigr ) .
$$

**Definition** $\mathbf { 2 . 2 }   ( ( \delta , \epsilon )$ -Goldstein stationary point). Following Zhang et al. $\mathit { I 4 1 1 , f o r } \; \delta , \epsilon > 0 ,$ a point x is a (δ, ϵ)-Goldstein stationary point of $f ( \cdot ) \; i f$

$$
\mathrm { d i s t } ( \mathbf { 0 } , \partial _ { \delta } f ( \pmb { x } ) ) \leq \epsilon .
$$

## 2.3 Randomized Smoothing of a Single Function

For a locally Lipschitz function $f : \mathbb { R } ^ { d } \rightarrow \mathbb { R }$ and a radius $\delta > 0$ , define its ball smoothing by

$$
f _ { \delta } ( \pmb { x } ) = \mathbb { E } _ { \pmb { z } \sim \mathrm { U n i f } ( \mathbb { B } ) } [ f ( \pmb { x } + \delta \pmb { z } ) ] .
$$

Randomized smoothing is a standard tool in zeroth-order optimization and nonsmooth nonconvex analysis [2, 6, 10, 13, 19, 27, 39]. The following proposition collects the properties of $f _ { \delta } ( \cdot )$ used in our analysis [2, 6, 19, 41].

**Proposition 2.1.** Let $f ( \cdot )$ be L-Lipschitz continuous on $\mathbb { R } ^ { d } ,$ , and let $f _ { \delta } ( \cdot )$ be its ball smoothing. Then the following properties hold.

1. The function $f _ { \delta } ( \cdot )$ is differentiable, with

$$
\nabla f _ { \delta } ( \boldsymbol { x } ) = \frac { d } { \delta } \mathbb { E } _ { \boldsymbol { u } } [ f ( \boldsymbol { x } + \delta \boldsymbol { u } ) \boldsymbol { u } ] = \frac { d } { 2 \delta } \mathbb { E } _ { \boldsymbol { u } } [ ( f ( \boldsymbol { x } + \delta \boldsymbol { u } ) - f ( \boldsymbol { x } - \delta \boldsymbol { u } ) ) \boldsymbol { u } ] ,
$$

where u $\sim \mathrm { U n i f } ( \mathbb { S } ^ { d - 1 } )$

2. The approximation and Lipschitz bounds satisfy

$$
\left| f _ { \delta } ( \boldsymbol { x } ) - f ( \boldsymbol { x } ) \right| \leq L \delta \qquad { a n d } \qquad \left| f _ { \delta } ( \boldsymbol { x } ) - f _ { \delta } ( \boldsymbol { y } ) \right| \leq L \left\| \boldsymbol { x } - \boldsymbol { y } \right\| .
$$

3. The gradient of $f _ { \delta } ( \cdot )$ is Lipschitz continuous with constant $\sqrt { d } L / \delta .$

$$
\left\| \nabla f _ { \delta } ( \boldsymbol { x } ) - \nabla f _ { \delta } ( \boldsymbol { y } ) \right\| \leq \frac { \sqrt { d } L } { \delta } \left\| \boldsymbol { x } - \boldsymbol { y } \right\| .
$$

4. The smoothed gradient satisfies $\nabla f _ { \delta } ( { \pmb x } ) \in \partial _ { \delta } f ( { \pmb x } )$

5. $\begin{array} { r } { \mathit { I f f } ( \pmb { x } _ { 0 } ) - \operatorname* { i n f } _ { \pmb { x } \in \mathbb { R } ^ { d } } f ( \pmb { x } ) \leq \Delta , } \end{array}$ then

$$
f _ { \delta } ( \pmb { x } _ { 0 } ) - \operatorname* { i n f } _ { \pmb { x } \in \mathbb { R } ^ { d } } f _ { \delta } ( \pmb { x } ) \leq \Delta + L \delta .
$$

## 2.4 Pareto Stationarity for Smooth Nonconvex MOO

For differentiable objectives, approximate Pareto stationarity is measured by the smallest norm of a convex combination of their gradients.

**Definition 2.3** (ϵ-Pareto stationary point). Suppose every $f _ { i } ( \cdot )$ is differentiable at x. A point x is an ϵ-Pareto stationary point of $f ( \cdot ) \; i f$

$$
v _ { \operatorname { P } } ( \boldsymbol { x } ) : = \operatorname* { m i n } _ { \boldsymbol { \alpha } \in \Delta _ { m } } \Bigl \| \sum _ { i = 1 } ^ { m } \alpha _ { i } \nabla f _ { i } ( \boldsymbol { x } ) \Bigr \| \leq \epsilon .
$$

Particularly, we say x is a Pareto stationary point $\mathit { i f }   v _ { \mathrm { P } } ( { \pmb x } ) = 0 .$

## 3 Goldstein Pareto Stationarity

To extend approximate Pareto stationarity to nonsmooth objectives, we take convex combinations of their Goldstein subgradients.

**Definition 3.1** (Goldstein Pareto subdifferential). For $\delta > 0 ,$ , the Goldstein Pareto subdifferential of $f ( \cdot )$ at x is

$$
\partial _ { \delta } \pmb { f } ( \pmb { x } ) : = \Bigl \{ \sum _ { i = 1 } ^ { m } \alpha _ { i } \pmb { g } _ { i } \; \left| \; \; \pmb { \alpha } \in \Delta _ { m } , \: \pmb { g } _ { i } \in \partial _ { \delta } f _ { i } ( \pmb { x } ) \right\} .
$$

**Definition 3.2** ((δ, ϵ)-Goldstein Pareto stationary point). For $\delta , \epsilon > 0 ,$ , a point x is a $( \delta , \epsilon )$ -Goldstein Pareto stationary point of $f ( \cdot ) \; i f$

$$
v _ { \delta } ( { \pmb x } ) : = \operatorname* { m i n } _ { { \pmb g } \in \partial _ { \delta } { \pmb f } ( { \pmb x } ) } \| { \pmb g } \| \leq \epsilon .
$$

The following proposition shows that this definition recovers approximate Goldstein stationarity when there is only one objective.

**Proposition 3.1.** $\mathit { I f }   m = 1$ , then

$$
\partial _ { \delta } \pmb { f } ( \pmb { x } ) = \partial _ { \delta } f _ { 1 } ( \pmb { x } ) \qquad \mathrm { a n d } \qquad v _ { \delta } ( \pmb { x } ) = \mathrm { d i s t } ( \pmb { 0 } , \partial _ { \delta } f _ { 1 } ( \pmb { x } ) ) .
$$

Consequently, $a \left( \delta , \epsilon \right)$ -Goldstein Pareto stationary point is exactly a $( \delta , \epsilon )$ -Goldstein stationary point of $\left[ f _ { 1 } ( \cdot ) \right.$

For smooth objectives, Goldstein Pareto stationarity approximates Pareto stationarity with an error proportional to the smoothing radius.

**Proposition 3.2.** If each $f _ { i } ( \cdot )$ is continuously differentiable on an open neighborhood of $\mathbb { B } _ { \delta } ( { \pmb x } )$ and $\nabla f _ { i } ( \cdot )$ is L<sub>1</sub>-Lipschitz continuous on the ball for some $L _ { 1 } > 0 ,$ , then

$$
v _ { \delta } ( \pmb { x } ) \leq v _ { \operatorname { P } } ( \pmb { x } ) \leq v _ { \delta } ( \pmb { x } ) + L _ { 1 } \delta .
$$

Thus, every $( \delta , \epsilon _ { G } )$ -Goldstein Pareto stationary point is an $( \epsilon _ { G } + L _ { 1 } \delta )$ -Pareto stationary point.

## 3.1 Finding Goldstein Pareto Stationary Points by Smoothing

We apply ball smoothing to each objective and write

$$
f _ { i , \delta } ( \pmb { x } ) = \mathbb { E } _ { \pmb { z } \sim \operatorname { U n i f } ( \mathbb { B } ) } [ f _ { i } ( \pmb { x } + \delta \pmb { z } ) ] \qquad \mathrm { a n d } \qquad \pmb { f } _ { \delta } ( \pmb { x } ) = ( f _ { 1 , \delta } ( \pmb { x } ) , \dots , f _ { m , \delta } ( \pmb { x } ) ) .
$$

The Pareto stationarity measure for $f _ { \delta } ( \cdot )$ is

$$
v _ { \delta } ^ { \mathrm { s m } } ( \pmb { x } ) : = \operatorname* { m i n } _ { \pmb { \alpha } \in \Delta _ { m } } \Bigl \| \sum _ { i = 1 } ^ { m } \alpha _ { i } \nabla f _ { i , \delta } ( \pmb { x } ) \Bigr \| .
$$

Under Assumption 2.1, Proposition 2.1 ensures that each $f _ { i , \delta } ( \cdot )$ has Lipschitz continuous gradients with constant $\sqrt { d } L / \delta$ and satisfies

$$
f _ { i , \delta } ( \pmb { x } _ { 0 } ) - \operatorname* { i n f } _ { \pmb { x } \in \mathbb { R } ^ { d } } f _ { i , \delta } ( \pmb { x } ) \leq \Delta + L \delta .
$$

The next proposition shows that approximate Pareto stationarity of the smoothed objectives guarantees approximate Goldstein Pareto stationarity of the original objectives.

**Proposition 3.3.** If each $f _ { i } ( \cdot )$ is locally Lipschitz, then $\nabla f _ { i , \delta } ( { \pmb x } ) \in \partial _ { \delta } f _ { i } ( { \pmb x } )$ for every $i \in [ m ]$ , and hence

$$
v _ { \delta } ( { \pmb x } ) \leq v _ { \delta } ^ { \mathrm { s m } } ( { \pmb x } ) .
$$

Therefore, it suffices to find an ϵ-Pareto stationary point of $f _ { \delta } ( \cdot )$ to obtain a $( \delta , \epsilon )$ -Goldstein Pareto stationary point of $f ( \cdot )$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 MGFM
Require: Initial point x0, smoothing radius δ, stepsize $\eta ,$ iterations $T ,$ batch size $Q$
1: for $t = 0 , \ldots \dot { , } T - 1$ do
2: for $i = 1 , \ldots , m$ do
3: Sample $\dot { \mathbf { u } _ { i , t , q } } \sim \operatorname { U n i f } ( \mathbb { S } ^ { d - 1 } )$ and $\xi _ { i , t , q } \sim \mathcal { D } _ { i }$ independently for $q \in [ Q ]$
4: $\hat { \mathbf { \mathit { g } } } _ { i , t } = \frac { 1 } { Q } \sum _ { q = 1 } ^ { Q } \mathbf { \mathit { g } } _ { i } ( \mathbf { \mathit { x } } _ { t } ; \mathbf { \mathit { u } } _ { i , t , q } , \xi _ { i , t , q } ) ,$
5: end for
6: $\begin{aligned} { } &amp; { { } \underset {} { \mathbf { \hat { \alpha } } } { \operatorname* { m a x } } \: \mathbf { \hat { \alpha } } _ { t } \in \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \mathbf { \alpha } \in \Delta _ { m } } \frac { 1 } { 2 } \left\| \sum _ { i = 1 } ^ { m } \alpha _ { i } \hat { \mathbf { g } } _ { i , t } \right\| ^ { 2 } } \\ \end{aligned}$
m
7: $\hat { d } _ { t } = \sum _ { i = 1 } ^ { m } \hat { \alpha } _ { t , i } \hat { \mathbf { g } } _ { i , t }$
8: $\pmb { x } _ { t + 1 } = \pmb { x } _ { t } - \eta \hat { d } _ { t }$
9: end for
10: return xˆ sampled uniformly from $\{ \pmb { x } _ { 0 } , \dots , \pmb { x } _ { T - 1 } \}$
</div>

## 4 MGFM and Its Convergence Analysis

We construct an estimator of each smoothed gradient by evaluating the stochastic objective at two nearby points. For independent u $\sim \mathrm { U n i f } ( \mathbb { S } ^ { d \stackrel { \sim } { - } 1 } )$ and $\xi \sim \mathcal { D } _ { i }$ , define

$$
\begin{aligned} { \mathbf { g } _ { i } ( \mathbf { x } ; \mathbf { u } , \xi ) = \frac { d } { 2 \delta } \big ( F _ { i } ( \mathbf { x } + \delta \mathbf { u } ; \xi ) - F _ { i } ( \mathbf { x } - \delta \mathbf { u } ; \xi ) \big ) \mathbf { u } . } \\ \end{aligned}
$$

This estimator uses two queries to the stochastic zeroth-order oracle. The next proposition gives its mean and second-moment bounds.

**Proposition 4.1** (cf. 19, 34). Suppose Assumption 2.1 holds. For every $i \in [ m ]$ and $\pmb { x } \in \mathbb { R } ^ { d }$

$$
\mathbb { E } _ { \boldsymbol { u } , \boldsymbol { \xi } } [ \boldsymbol { g } _ { i } ( \boldsymbol { x } ; \boldsymbol { u } , \boldsymbol { \xi } ) ] = \nabla f _ { i , \delta } ( \boldsymbol { x } ) ,
$$

and there is a universal constant $c _ { v } > 0$ such that

$$
\mathbb { E } _ { \boldsymbol { u } , \boldsymbol { \xi } } \left\| \boldsymbol { g } _ { i } ( \boldsymbol { x } ; \boldsymbol { u } , \boldsymbol { \xi } ) - \nabla f _ { i , \delta } ( \boldsymbol { x } ) \right\| ^ { 2 } \leq \mathbb { E } _ { \boldsymbol { u } , \boldsymbol { \xi } } \left\| \boldsymbol { g } _ { i } ( \boldsymbol { x } ; \boldsymbol { u } , \boldsymbol { \xi } ) \right\| ^ { 2 } \leq c _ { v } d L ^ { 2 } .
$$

For Q independent samples $\{ ( \boldsymbol { u } _ { q } , \xi _ { q } ) \} _ { q = 1 } ^ { Q } ,$ , the mini-batch estimator

$$
\hat { \boldsymbol { g } } _ { i } ( \boldsymbol { x } ) = \frac { 1 } { Q } \sum _ { q = 1 } ^ { Q } \boldsymbol { g } _ { i } ( \boldsymbol { x } ; \boldsymbol { u } _ { q } , \xi _ { q } ) ,
$$

satisfies

$$
\mathbb { E } [ \hat { \mathbf { \mathit { g } } } _ { i } ( \mathbf { \mathit { x } } ) ] = \nabla f _ { i , \delta } ( \mathbf { \mathit { x } } ) \quad { a n d } \quad \mathbb { E } \left\| \hat { \mathbf { \mathit { g } } } _ { i } ( \mathbf { \mathit { x } } ) - \nabla f _ { i , \delta } ( \mathbf { \mathit { x } } ) \right\| ^ { 2 } \leq \frac { c _ { v } d L ^ { 2 } } { Q } .
$$

Our multi-gradient-free method (MGFM) constructs mini-batch zeroth-order gradient estimators for all objectives and then solves a simplex-constrained quadratic program to obtain a minimumnorm direction. It updates the iterate along this direction to find an approximate Pareto stationary point of $f _ { \delta } ( \cdot )$ . Algorithm 1 gives the complete procedure. As in standard smooth MOO methods [5, 36], our method solves a quadratic program (QP) to find a minimum-norm convex combination of the estimated gradients. The QP uses only the gradient estimators that have been computed, so it requires no additional queries to the stochastic zeroth-order oracle.

The next lemma bounds the effect of gradient estimation on the Pareto stationarity measure.

**Lemma 4.1.** Let $\hat { \boldsymbol { g } } _ { i } = \nabla f _ { i , \delta } ( \boldsymbol { x } ) + \boldsymbol { e } _ { i }$ with $\mathbb { E } [ \boldsymbol { e } _ { i } ] = \mathbf { 0 }$ and E $\left\| { { \bf { \mathit { e } } } _ { i } } \right\| ^ { 2 } \le c _ { v } d L ^ { 2 } / Q .$ . Then

$$
\mathbb { E } \left| \operatorname* { m i n } _ { \mathbf { \alpha } \in \Delta _ { m } } \left\| \sum _ { i } \alpha _ { i } \hat { \mathbf { g } } _ { i } \right\| - \operatorname* { m i n } _ { \mathbf { \alpha } \in \Delta _ { m } } \left\| \sum _ { i } \alpha _ { i } \nabla f _ { i , \delta } ( \mathbf { x } ) \right\| \right| \leq \sqrt { \frac { c _ { v } m d L ^ { 2 } } { Q } } .
$$

The minimum-norm direction yields descent for every objective.

**Lemma 4.2.** Let $\begin{array} { r } { \pmb { d } _ { \delta } ( \pmb { x } )   =   \sum _ { i } \alpha _ { i } ^ { \star } \nabla f _ { i , \delta } ( \pmb { x } ) } \end{array}$ , where $\alpha ^ { \star }$ minimizes the smoothed Pareto $QP\_If   0 <$ $\eta \leq \delta / ( \sqrt { d } L )$ , then for every $i \in [ m ]$

$$
f _ { i , \delta } ( \pmb { x } - \eta \pmb { d } _ { \delta } ( \pmb { x } ) ) \leq f _ { i , \delta } ( \pmb { x } ) - \frac { \eta } { 2 } \big ( v _ { \delta } ^ { \mathrm { s m } } ( \pmb { x } ) \big ) ^ { 2 } .
$$

Combining this descent property with the estimation-error bounds gives the oracle complexity of MGFM.

**Theorem 4.1.** Suppose Assumption 2.1 holds and let $\Delta _ { \delta } = \Delta + L \delta .$ . Run Algorithm 1 with $\eta =$ $\delta / ( 2 \sqrt { d } L )$ and

$$
T = \left\lceil c _ { 1 } \frac { \sqrt { d } L \Delta _ { \delta } } { \delta \epsilon ^ { 2 } } \right\rceil \quad { a n d } \quad Q = \left\lceil c _ { 1 } \frac { m d L ^ { 2 } } { \epsilon ^ { 2 } } \right\rceil ,
$$

where $c _ { 1 }   >   0$ is a sufficiently large universal constant. The output satisfies $\mathbb { E } [ v _ { \delta } ( \hat { \pmb { x } } ) ]   \leq   \epsilon$ , with oracle complexity

$$
\mathcal { O } \left( m ^ { 2 } d ^ { 3 / 2 } L ^ { 3 } \Delta _ { \delta } \delta ^ { - 1 } \epsilon ^ { - 4 } \right) .
$$

## 5 Faster Gradient-Free Methods for MOO

MGFM uses a large mini-batch at every iteration to control the gradient estimation error. We reduce this cost by recursively estimating gradient differences between consecutive iterates. The following mean-square continuity bound controls the error of these differences.

**Proposition 5.1** (cf. 2, Proposition 4). Suppose Assumption 2.1 holds. For every $i \in [ m ]$ and $\boldsymbol { x } , \boldsymbol { y } \in \mathbb { R } ^ { d }$

$$
\mathbb { E } _ { \boldsymbol { u } , \boldsymbol { \xi } } \left\| \boldsymbol { g } _ { i } ( \boldsymbol { x } ; \boldsymbol { u } , \boldsymbol { \xi } ) - \boldsymbol { g } _ { i } ( \boldsymbol { y } ; \boldsymbol { u } , \boldsymbol { \xi } ) \right\| ^ { 2 } \leq \frac { d ^ { 2 } L ^ { 2 } } { \delta ^ { 2 } } \left\| \boldsymbol { x } - \boldsymbol { y } \right\| ^ { 2 } .
$$

MGFM+ uses a SPIDER/SARAH recursion [7, 18, 28]. At each snapshot point $x _ { t }$ with $t   \equiv   0$ (mod p), it constructs each gradient estimate using a large batch of samples. In the remaining iterations, it uses a small batch to estimate the gradient difference between $\boldsymbol { x } _ { t }$ and $x _ { t - 1 }$ . We present the detailed routine in Algorithm 2.

The next theorem gives the complexity of MFGM+.

**Theorem 5.1.** Suppose Assumption 2.1 holds and let $\Delta _ { \delta } = \Delta + L \delta .$ . Run Algorithm 2 with $\eta =$ $\delta / ( 2 \sqrt { d } L )$ and

$$
T = \Big \lceil \frac { c _ { 1 } \sqrt { d } L \Delta _ { \delta } } { \delta \epsilon ^ { 2 } } \Big \rceil , \quad B = \Big \lceil \frac { c _ { 1 } m d L ^ { 2 } } { \epsilon ^ { 2 } } \Big \rceil , \quad p = \Big \lceil \frac { 2 c _ { 2 } \sqrt { B } } { \sqrt { m d } } \Big \rceil , \quad \mathit { a n d } \quad b = \Big \lceil \frac { c _ { 1 } \sqrt { m d B } } { 2 } \Big \rceil ,
$$

where $c _ { 1 }   >   0$ and $c _ { 2 }   >   0$ are sufficiently large and sufficiently small universal constants, respectively. The output satisfies $\mathbb { E } [ v _ { \delta } ( \hat { \pmb { x } } ) ] \leq \epsilon ,$ with oracle complexity

$$
\mathcal { O } \left( m ^ { 2 } d L ^ { 2 } \epsilon ^ { - 2 } + m ^ { 2 } d ^ { 3 / 2 } L ^ { 2 } \Delta _ { \delta } \delta ^ { - 1 } \epsilon ^ { - 3 } \right) .
$$

## 6 Experiments

We evaluate practical implementations of MGFM and MGFM+ on a synthetic nonsmooth nonconvex problem and a language-model merging problem. The experiments compare query efficiency and balance across objectives. Appendix G gives the practical modifications, parameter choices, query accounting, and additional results.

## 6.1 Synthetic Experiment

For $\pmb { x } \; = \; ( \pmb { r } , \pmb { t } ) \; \in \; \mathbb { R } ^ { 6 }   \times   \mathbb { R } ^ { 2 }$ , define $H ( { \pmb r } ) \; = \; \| { \pmb r } \| _ { 1 } / ( 4 \sqrt { 6 } )   +   \sin ^ { 2 } ( 2 r _ { 1 } ) / 1 6$ . We use $f _ { i } ( { \pmb x } ) \; = \;$ $\mathbb { E } _ { s } [ F _ { i } ( \pmb { x } ; s ) ]$ ], where s takes values −1 and +1 with equal probability and

$$
F _ { i } ( \mathbf { \mathit { x } } ; s ) = \Big ( 1 + \frac { 3 } { 4 } s \Big ) H ( \mathbf { \mathit { r } } ) + \| \mathbf { \mathit { t } } - \mathbf { c } _ { i } \| _ { 2 } , \qquad i \in [ 3 ] .\tag{2}
$$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 MGFM+
Require: Initial point $x _ { 0 } ,$ smoothing radius $\delta ,$ stepsize $\eta ,$ iterations $T ,$ epoch length $p ,$ large batch
size B, small batch size b
1: for $t = 0 , \ldots , T - 1$ do
2: for $i = 1 , \ldots , m$ do
3: if $i t \equiv 0$ (mod $p )$ then
4: Sample $\hat { \pmb { u } _ { i , t , q } } \sim \mathrm { U n i f } ( \mathbb { S } ^ { d - 1 } )$ and $\xi _ { i , t , q } \sim \mathcal { D } _ { i }$ independently for $q \in [ B ]$
5: $\begin{aligned} { \mathbf { \mathit { v } } _ { i , t } = \frac { 1 } { B } \sum _ { q = 1 } ^ { B } \mathbf { \mathit { g } } _ { i } ( \mathbf { \mathit { x } } _ { t } ; \mathbf { \mathit { u } } _ { i , t , q } , \xi _ { i , t , q } ) } \\ \end{aligned}$
6: else
7: Sample $\boldsymbol { u } _ { i , t , q } \sim \mathrm { U n i f } ( \mathbb { S } ^ { d - 1 } )$ and $\xi _ { i , t , q } \sim \mathcal { D } _ { i }$ independently for $q \in [ b ]$
b
8: $\boldsymbol { v } _ { i , t } = \boldsymbol { v } _ { i , t - 1 } + \frac { 1 } { b } \sum _ { q = 1 } ^ { b } \left( \boldsymbol { g } _ { i } ( \boldsymbol { x } _ { t } ; \boldsymbol { u } _ { i , t , q } , \boldsymbol { \xi } _ { i , t , q } ) - \boldsymbol { g } _ { i } ( \boldsymbol { x } _ { t - 1 } ; \boldsymbol { u } _ { i , t , q } , \boldsymbol { \xi } _ { i , t , q } ) \right)$
q=1
9: end if
10: end for
11: $\begin{aligned} { \hat { \mathbf { \alpha } } _ { t } \in \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \mathbf { \alpha } \in \Delta _ { m } } \frac { 1 } { 2 } \left\| \sum _ { i = 1 } ^ { m } \alpha _ { i } \mathbf { v } _ { i , t } \right\| ^ { 2 } } \\ \end{aligned}$
m
12: $\hat { d } _ { t } = \sum _ { i = 1 } ^ { m } \hat { \alpha } _ { t , i } \pmb { v } _ { i , t } .$
13: $\pmb { x } _ { t + 1 } = \pmb { x } _ { t } - \eta \hat { d } _ { t }$
14: end for
15: return xˆ sampled uniformly from $\{ \pmb { x } _ { 0 } , \dots , \pmb { x } _ { T - 1 } \}$
</div>

The absolute-value term creates nonsmoothness, and the sinusoidal term makes the shared loss non-convex. The target points $\pmb { c } _ { 1 } = ( - 1 , 0 ) , \pmb { c } _ { 2 } = ( 1 , 0 )$ , and $\boldsymbol { c } _ { 3 } = ( 0 , 3 )$ create equally scaled, conflicting objectives. At the initial point $\pmb { r } _ { 0 } = ( 1 / 2 ) \pmb { 1 }$ and $\pmb { t } _ { 0 } = ( 0 , 4 / \vec { 3 } )$ , all three objectives have the same value. The known minimum of the worst objective is $R _ { * } \stackrel { \cdot } { = } 5 / 3$ . For this experiment, MGFM+ uses damping with coefficient $\rho = 0 . 7 5$ to reduce the accumulation of estimation error.

Figure 1 reports the individual losses and the normalized worst-loss gap

$$
G ( \pmb { x } ) = \frac { \operatorname* { m a x } _ { i } f _ { i } ( \pmb { x } ) - R _ { * } } { \operatorname* { m a x } _ { i } f _ { i } ( \pmb { x } _ { 0 } ) - R _ { * } } .
$$

Curves show means over ten runs, and shaded bands indicate one standard error. MGFM+ reaches the first recorded checkpoint with $G   \leq   0 . 0 5$ earlier than MGFM in every run. Neither baseline reaches this target at any recorded checkpoint within 115,200 queries. Both proposed methods improve every objective and attain a smaller final worst loss than the baselines.

## 6.2 Merging Language-Model Specialists

Model merging combines specialist capabilities while managing task interference [17, 40]. We merge three frozen LoRA specialists [14] based on Qwen2.5-1.5B-Instruct [29] for financial named entity recognition (NER; FLARE), financial sentiment (FiQA), and tool calling (ToolACE) [23, 30, 37]. We optimize twelve coefficients shared across tasks to minimize the normalized training cross-entropies $f _ { i } ( { \pmb x } )   =   \ell _ { i } ( { \pmb x } ) / \ell _ { i } ( { \pmb x } _ { 0 } )$ and report the worst normalized loss $R ( { \pmb x } )   =   \operatorname* { m a x } _ { i } f _ { i } ( { \pmb x } )$ . All methods use $\vec{\delta} = 0.00\vec{1}, \vec{\eta} = \vec{1}$ , and a budget of 23,040 task-example queries. Figure 2 reports losses on the full training sets under this configuration. MGFM+ achieves the smallest worst normalized loss. MGFM improves NER, tool calling, and the worst normalized loss relative to uniform GFM.

![](images/page_7_chart_0.jpg)

(a) Task 1

![](images/page_7_chart_2.jpg)

(b) Task 2

![](images/page_7_chart_4.jpg)

(c) Task 3

Uniform GFM MGFM

![](images/page_7_chart_7.jpg)

(d) Balanced progress

Figure 1: Synthetic experiment: individual population losses and normalized worst-loss gap versus oracle queries. Curves show means over ten runs; shaded bands indicate one standard error. MGFM+ uses the damped recursion described in Appendix G.1.

![](images/page_7_chart_10.jpg)

(a) Financial NER

![](images/page_7_chart_12.jpg)

(b) Financial sentiment

![](images/page_7_chart_14.jpg)

(c) Tool calling

![](images/page_7_chart_16.jpg)

(d) Worst normalized loss

Uniform GFM MGFM MGFM+

Figure 2: Three-specialist merging: full-training-set cross-entropies and worst normalized loss versus task-example queries at a common stepsize of η = 1.

## 7 Closing Remarks

We introduced (δ, ϵ)-Goldstein Pareto stationarity for nonsmooth nonconvex MOO and developed MGFM and MGFM+ with finite-time oracle guarantees. Several directions remain for improving these guarantees and extending the proposed methods.

**Improving the Oracle Complexity.** First, studying stochastic first-order oracles may reduce the dimension dependence introduced by zeroth-order gradient estimation. Second, extending the online-to-nonconvex conversion (O2NC) framework [4, 16] to MOO may improve the dimension dependence of our zeroth-order bounds. Finally, exploiting higher-order smoothness of f<sub>i</sub>(·) may lead to better stochastic oracle complexity.

**Extension to Other Settings.** Recent results for single-objective nonsmooth nonconvex optimization with decision-dependent distributions [20] motivate extending our analysis to the setting where $\xi _ { i }   \sim   \mathcal { D } _ { i } ( \pmb { x } )$ . It is also possible to extend our results to constrained MOO by recent methods for single-objective nonsmooth nonconvex problems [1, 24]. It is also interesting to extend our analysis to MOO with stochastic compositional objectives [25].

**Practical Implementation.** Reducing the dependence on m is important for problems with many objectives. Objective sampling [36] and alternative updates for the objective weights, inspired by mirror-descent methods for Tchebycheff scalarization [21], are possible directions to explore. It is also useful to reduce the batch size of our methods. Finally, it is important to develop parameter-free variants of the proposed methods.

## Acknowledgement

The authors thank anonymous reviewers for their helpful comments and suggestions. Chengchang Liu is supported by the National Natural Science Foundation of China (624B2125).

## References

[1] Gon Buzaglo and Guy Kornowski. Optimal algorithms for nonsmooth nonconvex stochastic optimization with constraints. arXiv preprint arXiv:2610.13787, 2026.

[2] Lesi Chen, Jing Xu, and Luo Luo. Faster gradient-free algorithms for nonsmooth nonconvex stochastic optimization. In ICML, 2023.

[3] Frank H. Clarke. Optimization and nonsmooth analysis. SIAM, 1990.

[4] Ashok Cutkosky, Harsh Mehta, and Francesco Orabona. Optimal stochastic non-smooth non-convex optimization through online-to-non-convex conversion. In ICML, 2023.

[5] Jean-Antoine Désidéri. Multiple-gradient descent algorithm (MGDA) for multiobjective optimization. Comptes Rendus. Mathématique, 350(5–6):313–318, 2012. doi: 10.1016/j.crma. 2012.03.014.

[6] John C. Duchi, Peter L. Bartlett, and Martin J. Wainwright. Randomized smoothing for stochastic optimization. SIAM Journal on Optimization, 22(2):674–701, 2012. doi: 10.1137/ 110831659.

[7] Cong Fang, Chris Junchi Li, Zhouchen Lin, and Tong Zhang. SPIDER: Near-optimal non-convex optimization via stochastic path-integrated differential estimator. In NeurIPS, 2018.

[8] Heshan Fernando, Lisha Chen, Songtao Lu, Pin-Yu Chen, Miao Liu, Subhajit Chaudhury, Keerthiram Murugesan, Gaowen Liu, Meng Wang, and Tianyi Chen. Variance reduction can improve trade-off in multi-objective learning. In ICASSP, 2024.

[9] Heshan Devaka Fernando, Han Shen, Miao Liu, Subhajit Chaudhury, Keerthiram Murugesan, and Tianyi Chen. Mitigating gradient bias in multi-objective learning: A provably convergent approach. In ICLR, 2023.

[10] Abraham D. Flaxman, Adam Tauman Kalai, and H. Brendan McMahan. Online convex optimization in the bandit setting: gradient descent without a gradient. In SODA, 2005.

[11] Jörg Fliege, A. I. F. Vaz, and Luís Nunes Vicente. Complexity of gradient descent for multiobjective optimization. Optimization Methods and Software, 34(5):949–959, 2019. doi: 10.1080/10556788.2018.1510928.

[12] A. A. Goldstein. Optimization of Lipschitz continuous functions. Mathematical Programming, 13(1):14–22, 1977. doi: 10.1007/BF01584320.

[13] Elad Hazan, Kfir Yehuda Levy, and Shai Shalev-Shwartz. On graduated optimization for stochastic non-convex problems. In ICML, 2016.

[14] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In ICLR, 2022.

[15] Xinyu Huang, Peng Wang, Xinjing Cheng, Dingfu Zhou, Qichuan Geng, and Ruigang Yang. The ApolloScape open dataset for autonomous driving and its application. IEEE Transactions on Pattern Analysis and Machine Intelligence, 42(10):2702–2719, 2020. doi: 10.1109/TPAMI. 2019.2926463.

[16] Guy Kornowski and Ohad Shamir. An algorithm with optimal dimension-dependence for zeroorder nonsmooth nonconvex stochastic optimization. Journal of Machine Learning Research, 25(122):1–14, 2024.

[17] Lu Li, Tianyu Zhang, Zhiqi Bu, Suyuchen Wang, Huan He, Jie Fu, Yonghui Wu, Jiang Bian, Yong Chen, and Yoshua Bengio. MAP: Low-compute model merging with amortized Pareto fronts via quadratic approximation. In ICLR, 2025.

[18] Zhize Li, Hongyan Bao, Xiangliang Zhang, and Peter Richtárik. PAGE: A simple and optimal probabilistic gradient estimator for nonconvex optimization. In ICML, 2021.

[19] Tianyi Lin, Zeyu Zheng, and Michael I. Jordan. Gradient-free methods for deterministic and stochastic nonsmooth nonconvex optimization. In NeurIPS, 2022.

[20] Chengchang Liu, Zongqi Wan, Haishan Ye, and John C. S. Lui. Stochastic non-smooth non-convex optimization with decision-dependent distributions. arXiv preprint arXiv:2605.06549, 2026.

[21] Meitong Liu, Xiaoyuan Zhang, Chulin Xie, Kate Donahue, and Han Zhao. Adaptive online mirror descent for Tchebycheff scalarization in multi-objective learning. Transactions on Machine Learning Research, 2026.

[22] Suyun Liu and Luis Nunes Vicente. The stochastic multi-gradient algorithm for multi-objective optimization and its application to supervised machine learning. Annals of Operations Research, 339(3):1119–1148, 2024. doi: 10.1007/s10479-021-04033-z.

[23] Weiwen Liu, Xu Huang, Xingshan Zeng, Xinlong Hao, Shuai Yu, Dexun Li, et al. ToolACE: Winning the points of LLM function calling. In ICLR, 2025.

[24] Zhuanghua Liu, Cheng Chen, Luo Luo, and Bryan Kian Hsiang Low. Zeroth-order methods for constrained nonconvex nonsmooth stochastic optimization. In ICML, 2024.

[25] Zhuanghua Liu, Luo Luo, and Bryan Kian Hsiang Low. Gradient-free methods for nonconvex nonsmooth stochastic compositional optimization. In NeurIPS, 2024.

[26] Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H. Chi. Modeling task relationships in multi-task learning with multi-gate mixture-of-experts. In KDD, 2018.

[27] Yurii Nesterov and Vladimir Spokoiny. Random gradient-free minimization of convex functions. Foundations of Computational Mathematics, 17(2):527–566, 2017. doi: 10.1007/ s10208-015-9296-2.

[28] Lam M. Nguyen, Jie Liu, Katya Scheinberg, and Martin Takác. SARAH: A novel method for ˇ machine learning problems using stochastic recursive gradient. In ICML, 2017.

[29] Qwen, An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, et al. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024.

[30] Varun Rao, Youran Sun, Mahendra Kumar, Tejas Mutneja, Agastya Mukherjee, and Haizhao Yang. LLMs meet finance: Fine-tuning foundation models for the open FinLLM leaderboard. In IDS, 2025.

[31] Julio Cesar Salinas Alvarado, Karin Verspoor, and Timothy Baldwin. Domain adaption of named entity recognition to support credit risk assessment. In ALTA Workshop, 2015.

[32] Harsh Satija, Philip S. Thomas, Joelle Pineau, and Romain Laroche. Multi-objective SPIBB: Seldonian offline policy improvement with safety constraints in finite MDPs. In NeurIPS, 2021.

[33] Ozan Sener and Vladlen Koltun. Multi-task learning as multi-objective optimization. In NeurIPS, 2018.

[34] Ohad Shamir. An optimal algorithm for bandit and zero-order convex optimization with twopoint feedback. Journal of Machine Learning Research, 18(52):1–11, 2017.

[35] Simon Vandenhende, Stamatios Georgoulis, Wouter Van Gansbeke, Marc Proesmans, Dengxin Dai, and Luc Van Gool. Multi-task learning for dense prediction tasks: A survey. IEEE Transactions on Pattern Analysis and Machine Intelligence, 44(7):3614–3633, 2022. doi: 10. 1109/TPAMI.2021.3054719.

[36] Peiyao Xiao, Hao Ban, and Kaiyi Ji. Direction-oriented multi-objective learning: Simple and provable stochastic algorithms. In NeurIPS, 2023.

[37] Qianqian Xie, Weiguang Han, Zhengyu Chen, Ruoyu Xiang, Xiao Zhang, Yueru He, et al. FinBen: A holistic financial benchmark for large language models. In NeurIPS, 2024.

[38] Junyu You, William Ampomah, and Qian Sun. Development and application of a machine learning based multi-objective optimization workflow for CO2-EOR projects. Fuel, 264: 116758, 2020. doi: 10.1016/j.fuel.2019.116758.

[39] Farzad Yousefian, Angelia Nedic, and Uday V. Shanbhag. On stochastic gradient and sub- ´ gradient methods with adaptive steplength sequences. Automatica, 48(1):56–67, 2012. doi: 10.1016/j.automatica.2011.09.043.

[40] Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, and Yongbin Li. Language models are Super Mario: Absorbing abilities from homologous models as a free lunch. In ICML, 2024.

[41] Jingzhao Zhang, Hongzhou Lin, Stefanie Jegelka, Suvrit Sra, and Ali Jadbabaie. Complexity of finding stationary points of nonsmooth nonconvex functions. In ICML, 2020.

## A The Proof of Section 2

## A.1 Proof of Proposition 2.1

Proof. We prove the five properties in order.

(i) Rademacher’s theorem and the divergence theorem give

$$
\nabla f _ { \delta } ( \boldsymbol { x } ) = \mathbb { E } _ { \boldsymbol { z } \sim \operatorname { U n i f } ( \mathbb { B } ) } [ \nabla f ( \boldsymbol { x } + \delta \boldsymbol { z } ) ] = \frac { d } { \delta } \mathbb { E } _ { \boldsymbol { u } \sim \operatorname { U n i f } ( \mathbb { S } ^ { d - 1 } ) } [ f ( \boldsymbol { x } + \delta \boldsymbol { u } ) \boldsymbol { u } ] .\tag{3}
$$

The gradients in the first expectation exist almost everywhere, and the last expression is continuous in x because $f ( \cdot )$ is Lipschitz continuous. Thus $f _ { \delta } ( \cdot )$ is continuously differentiable. The symmetry of u and −u also gives

$$
\nabla f _ { \delta } ( \boldsymbol { x } ) = \frac { d } { 2 \delta } \mathbb { E } _ { \boldsymbol { u } } [ ( f ( \boldsymbol { x } + \delta \boldsymbol { u } ) - f ( \boldsymbol { x } - \delta \boldsymbol { u } ) ) \boldsymbol { u } ] .
$$

(ii) By Lipschitz continuity and $\| z \| \leq 1$

$$
\begin{aligned} { } & { { } \left| f _ { \delta } ( \pmb { x } ) - f ( \pmb { x } ) \right| \leq \mathbb { E } _ { \pmb { z } } | f ( \pmb { x } + \delta \pmb { z } ) - f ( \pmb { x } ) | \leq L \delta \quad \mathtt { a n d } } \\ { } & { { } \left| f _ { \delta } ( \pmb { x } ) - f _ { \delta } ( \pmb { y } ) \right| \leq \mathbb { E } _ { \pmb { z } } | f ( \pmb { x } + \delta \pmb { z } ) - f ( \pmb { y } + \delta \pmb { z } ) | \leq L \left\| \pmb { x } - \pmb { y } \right\| . } \\ \end{aligned}
$$

(iii) For any unit vector v, the triangle inequality, Lipschitz continuity, and Cauchy–Schwarz inequality imply

$$
\begin{aligned} { \big | \langle \nabla f _ { \delta } ( \boldsymbol { x } ) - \nabla f _ { \delta } ( \boldsymbol { y } ) , \boldsymbol { v } \rangle \big | } & { { } \overset { ( 3 ) } { \leq } \frac { d } { \delta } \mathbb { E } _ { \boldsymbol { u } } \big [ \left| f ( \boldsymbol { x } + \delta \boldsymbol { u } ) - f ( \boldsymbol { y } + \delta \boldsymbol { u } ) \right| | \langle \boldsymbol { u } , \boldsymbol { v } \rangle | \big ] } \\ { } & { { } \leq \frac { d L } { \delta } \left\| \boldsymbol { x } - \boldsymbol { y } \right\| \mathbb { E } _ { \boldsymbol { u } } | \langle \boldsymbol { u } , \boldsymbol { v } \rangle | } \\ { } & { { } \leq \frac { d L } { \delta } \left\| \boldsymbol { x } - \boldsymbol { y } \right\| \left( \mathbb { E } _ { \boldsymbol { u } } \langle \boldsymbol { u } , \boldsymbol { v } \rangle ^ { 2 } \right) ^ { 1 / 2 } } \\ { } & { { } = \frac { \sqrt { d } L } { \delta } \left\| \boldsymbol { x } - \boldsymbol { y } \right\| , } \\ \end{aligned}
$$

where the equality uses $\mathbb { E } _ { \pmb { u } } \langle \pmb { u } , \pmb { v } \rangle ^ { 2 }   =   1 / d$ by rotational symmetry. Taking the supremum over all unit v proves the gradient Lipschitz bound.

(iv) At every differentiability point y, $\nabla f ( { \pmb y } ) \in \partial f ( { \pmb y } )$ . The set $\partial _ { \delta } f ( { \pmb x } )$ is closed and convex, so the first expectation in (3) belongs to this set. Therefore $\dot { \nabla } f _ { \delta } ( \pmb { x } ) \in \partial _ { \delta } f ( \pmb { x } )$

(v) Since $f _ { \delta } ( \pmb { y } ) \geq \operatorname { i n f } _ { \pmb { z } \in \mathbb { R } ^ { d } } f ( \pmb { z } )$ for every y, item (ii) gives

$$
\begin{aligned} { f _ { \delta } ( \pmb { x } _ { 0 } ) - \operatorname* { i n f } _ { \pmb { x } \in \mathbb { R } ^ { d } } f _ { \delta } ( \pmb { x } ) } & { { } \leq f ( \pmb { x } _ { 0 } ) + L \delta - \operatorname* { i n f } _ { \pmb { x } \in \mathbb { R } ^ { d } } f ( \pmb { x } ) } \\ { } & { { } \leq \Delta + L \delta . } \\ \end{aligned}
$$

## B The Proof of Section 3

## B.1 Proof of Proposition 3.1

Proof. When $m = 1$ , the simplex is $\Delta _ { 1 } = \{ 1 \}$ . Definition 3.1 therefore gives

$$
\partial _ { \delta } \mathbf { \mathit { f } } ( \mathbf { \mathit { x } } ) = \partial _ { \delta } f _ { 1 } ( \mathbf { \mathit { x } } ) \quad \mathsf { a n d } \quad v _ { \delta } ( \mathbf { \mathit { x } } ) = \operatorname* { m i n } _ { \mathbf { \mathit { g } } \in \partial _ { \delta } f _ { 1 } ( \mathbf { \mathit { x } } ) } \| \mathbf { \mathit { g } } \| = \operatorname { d i s t } ( \mathbf { 0 } , \partial _ { \delta } f _ { 1 } ( \mathbf { \mathit { x } } ) ) .
$$

## B.2 Proof of Proposition 3.2

Proof. Since $\nabla f _ { i } ( { \pmb x } ) \in \partial _ { \delta } f _ { i } ( { \pmb x } )$ for every $i ,$ every convex combination of the objective gradients belongs to $\partial _ { \delta } { \pmb f } ( { \pmb x } )$ . Minimizing the norm over the larger set gives $v _ { \delta } ( { \pmb x } ) \leq v _ { \mathrm { P } } ( { \pmb x } )$

For the reverse inequality, continuous differentiability on a neighborhood of the ball implies

$$
\partial _ { \delta } f _ { i } ( \pmb { x } ) = \mathrm { c o n v } \{ \nabla f _ { i } ( \pmb { y } ) : \pmb { y } \in \mathbb { B } _ { \delta } ( \pmb { x } ) \} .
$$

The $L _ { 1 }$ -Lipschitz continuity of $\nabla f _ { i } ( \cdot )$ and convexity of the norm give

$$
\| \pmb { g } _ { i } - \nabla f _ { i } ( \pmb { x } ) \| \leq L _ { 1 } \delta \qquad \mathrm { f o r \: e v e r y \: } \pmb { g } _ { i } \in \partial _ { \delta } f _ { i } ( \pmb { x } ) .\tag{4}
$$

Choose $\pmb { \alpha } \in \Delta _ { m }$ and $\pmb { g } _ { i } \in \partial _ { \delta } f _ { i } ( \pmb { x } )$ such that $\begin{array} { r } { \left\| \sum _ { i } \alpha _ { i } \pmb { g } _ { i } \right\| = v _ { \delta } ( \pmb { x } ) } \end{array}$ . The definition of $v _ { \mathrm { P } } ( x )$ and the triangle inequality imply

$$
\begin{aligned} { v _ { \operatorname { P } } ( \mathbf { \mathit { x } } ) } & { { } \leq \Bigl \| \sum _ { i } \alpha _ { i } \nabla f _ { i } ( \mathbf { \mathit { x } } ) \Bigr \| } \\ { } & { { } \leq \Bigl \| \sum _ { i } \alpha _ { i } \mathbf { \mathit { g } } _ { i } \Bigr \| + \sum _ { i } \alpha _ { i } \left\| \nabla f _ { i } ( \mathbf { \mathit { x } } ) - \mathbf { \mathit { g } } _ { i } \right\| } \\ { } & { { } \overset { ( 4 ) } { \leq } v _ { \delta } ( \mathbf { \mathit { x } } ) + L _ { 1 } \delta . } \\ \end{aligned}
$$

For a random output satisfying the stated conditions, taking expectation yields

$$
\mathbb { E } [ v _ { \operatorname { P } } ( \hat { { { \mathbf { { x } } } } } ) ] \leq \mathbb { E } [ v _ { \delta } ( \hat { { { \mathbf { { x } } } } } ) ] + L _ { 1 } \delta \leq \frac { \epsilon } { 2 } + L _ { 1 } \delta \leq \epsilon .
$$

## B.3 Proof of Proposition 3.3

Proof. The argument for item (iv) of Proposition 2.1 uses only Lipschitz continuity on a neighborhood of $\mathbb { B } _ { \delta } ( \pmb { x } )$ . Since each $f _ { i } ( \cdot )$ is locally Lipschitz, it gives $\widetilde { \nabla f _ { i , \delta } ( \pmb { x } ) } \in \partial _ { \delta } f _ { i } ( \pmb { x } )$ for every $i .$ Thus every convex combination of the smoothed gradients belongs to $\dot { \partial } _ { \delta } \dot { \pmb { f } } ( \pmb { x } )$ , and minimizing the norm gives

$$
v _ { \delta } ( \boldsymbol { x } ) = \operatorname* { m i n } _ { \boldsymbol { g } \in \partial _ { \delta } \boldsymbol { \acute { f } } ( \boldsymbol { x } ) } \left\| \boldsymbol { g } \right\| \leq \operatorname* { m i n } _ { \boldsymbol { \alpha } \in \Delta _ { m } } \Bigl \| \sum _ { i } \alpha _ { i } \nabla f _ { i , \delta } ( \boldsymbol { x } ) \Bigr \| = v _ { \delta } ^ { \mathrm { s m } } ( \boldsymbol { x } ) .
$$

## C The Proof of Section 4

## C.1 Proof of Proposition 4.1

Proof. Taking expectation over $( u , \xi )$ , using $\mathbb { E } _ { \xi } [ F _ { i } ( \pmb { x } ; \xi ) ] = f _ { i } ( \pmb { x } )$ , and applying item (i) of Proposition 2.1, we obtain

$$
\begin{aligned} { \mathbb { E } [ \mathbf { g } _ { i } ( \mathbf { x } ; \mathbf { u } , \mathbf { \xi } ) ] } & { { } = \frac { d } { 2 \delta } \mathbb { E } _ { \mathbf { u } } [ ( f _ { i } ( \mathbf { x } + \delta \mathbf { u } ) - f _ { i } ( \mathbf { x } - \delta \mathbf { u } ) ) \mathbf { u } ] } \\ { } & { { } = \nabla f _ { i , \delta } ( \mathbf { x } ) . } \\ \end{aligned}
$$

For the second moment, fix $\xi$ and define

$$
h _ { \xi } ( \boldsymbol { u } ) = \frac { F _ { i } ( \boldsymbol { x } + \delta \boldsymbol { u } ; \xi ) - F _ { i } ( \boldsymbol { x } - \delta \boldsymbol { u } ; \xi ) } { 2 \delta L } .
$$

By the sample-wise Lipschitz condition, $h _ { \xi } ( \cdot )$ is 1-Lipschitz continuous on the sphere. It is odd and hence has zero mean. For d $\iota \geq 2 ,$ the spherical Poincare inequality gives $\mathbb { E } _ { \boldsymbol { u } } [ h _ { \xi } ( \boldsymbol { u } ) ^ { 2 } ] \leq 1 / ( d - 1 )$ so

$$
\mathbb { E } _ { \mathbf { u } } \left\| \mathbf { g } _ { i } ( \mathbf { x } ; \mathbf { u } , { \xi } ) \right\| ^ { 2 } = d ^ { 2 } L ^ { 2 } \mathbb { E } _ { \mathbf { u } } [ h _ { { \xi } } ( \mathbf { u } ) ^ { 2 } ] \leq \frac { d ^ { 2 } L ^ { 2 } } { d - 1 } \leq 2 d L ^ { 2 } .
$$

For $d = 1$ , the Lipschitz condition directly gives $\left\| \boldsymbol { g } _ { i } ( \boldsymbol { x } ; \boldsymbol { u } , \boldsymbol { \xi } ) \right\| \leq L$ . Taking expectation over $\xi ,$ we take $c _ { v } = 2$ . Unbiasedness then implies

$$
\mathbb { E } \left\| { \mathbf { { g } } _ { i } ( \mathbf { { x } } ; \mathbf { { u } } , \xi ) - \nabla f _ { i , \delta } ( \mathbf { { x } } ) } \right\| ^ { 2 } = \mathbb { E } \left\| { \mathbf { { g } } _ { i } ( \mathbf { { x } } ; \mathbf { { u } } , \xi ) } \right\| ^ { 2 } - \left\| { \nabla f _ { i , \delta } ( \mathbf { { x } } ) } \right\| ^ { 2 } \leq c _ { v } d L ^ { 2 } .
$$

Finally, independence and the zero mean of each estimation error give

$$
\begin{aligned} { \mathbb { E } \left\| \hat { \mathbf { \mathit { g } } } _ { i } ( \mathbf { \mathit { x } } ) - \nabla f _ { i , \delta } ( \mathbf { \mathit { x } } ) \right\| ^ { 2 } } & { { } = \frac { 1 } { Q ^ { 2 } } \sum _ { q = 1 } ^ { Q } \mathbb { E } \left\| \mathbf { \mathit { g } } _ { i } ( \mathbf { \mathit { x } } ; \mathbf { \mathit { u } } _ { q } , \xi _ { q } ) - \nabla f _ { i , \delta } ( \mathbf { \mathit { x } } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { c _ { v } d L ^ { 2 } } { Q } . } \\ \end{aligned}
$$

## C.2 Proof of Lemma 4.1

Proof. For every $\pmb { \alpha } \in \Delta _ { m } ,$ , the triangle inequality gives

$$
\Bigl \| \sum _ { i } \alpha _ { i } \hat { \mathbf { \mathit { g } } } _ { i } - \sum _ { i } \alpha _ { i } \nabla f _ { i , \delta } ( \mathbf { \mathit { x } } ) \Bigr \| \leq \sum _ { i } \alpha _ { i } \left\| \mathbf { \mathit { e } } _ { i } \right\| \leq \operatorname* { m a x } _ { i } \left\| \mathbf { \mathit { e } } _ { i } \right\| .
$$

Applying this bound at a minimizer of each of the two norm minimization problems yields

$$
\Bigl \| \operatorname* { m i n } _ { \mathbf { \alpha } \in \Delta _ { m } } \Bigl \| \sum _ { i } \alpha _ { i } \hat { \mathbf { g } } _ { i } \Bigr \| - \operatorname* { m i n } _ { \mathbf { \alpha } \in \Delta _ { m } } \Bigl \| \sum _ { i } \alpha _ { i } \nabla f _ { i , \delta } ( \mathbf { x } ) \Bigr \| \Bigr \| \leq \operatorname* { m a x } _ { i } \left\| { { \mathbf { } e } _ { i } } \right\| .\tag{5}
$$

Since max<sub>i</sub> $\left\| \boldsymbol { e } _ { i } \right\| \: \leq \: ( \textstyle \sum _ { i } \left\| \boldsymbol { e } _ { i } \right\| ^ { 2 } ) ^ { 1 / 2 }$ , Jensen’s inequality and the assumed second-moment bound imply

$$
\mathbb { E } \operatorname* { m a x } _ { i } \left\| { \mathbf { e } _ { i } } \right\| \leq \Bigl ( \sum _ { i } \mathbb { E } \left\| { \mathbf { e } _ { i } } \right\| ^ { 2 } \Bigr ) ^ { 1 / 2 } \leq \sqrt { \frac { c _ { v } m d L ^ { 2 } } { Q } } .
$$

## C.3 Proof of Lemma 4.2

Proof. The direction $d _ { \delta } ( x )$ is the Euclidean projection of the origin onto the convex hull of the smoothed gradients. The projection optimality condition therefore gives

$$
\left\langle \nabla f _ { i , \delta } ( \boldsymbol { x } ) , \boldsymbol { d } _ { \delta } ( \boldsymbol { x } ) \right\rangle \geq \left\| \boldsymbol { d } _ { \delta } ( \boldsymbol { x } ) \right\| ^ { 2 } = \left( v _ { \delta } ^ { \mathrm { s m } } ( \boldsymbol { x } ) \right) ^ { 2 } \qquad \mathrm { f o r \: e v e r y \: } i \in [ m ] .\tag{6}
$$

By Proposition $2 . 1 , f _ { i , \delta } ( \cdot )$ has Lipschitz continuous gradients with constant $\sqrt { d } L / \delta$ . Using $0 < \eta \leq$ $\delta / ( \sqrt { d } L )$ , we obtain

$$
\begin{aligned} { f _ { i , \delta } ( \pmb { x } - \eta \pmb { d } _ { \delta } ( \pmb { x } ) ) } & { { } \leq f _ { i , \delta } ( \pmb { x } ) - \eta \langle \nabla f _ { i , \delta } ( \pmb { x } ) , \pmb { d } _ { \delta } ( \pmb { x } ) \rangle + \frac { \sqrt { d } L \eta ^ { 2 } } { 2 \delta } \left\| \pmb { d } _ { \delta } ( \pmb { x } ) \right\| ^ { 2 } } \\ { } & { { } \overset { ( 6 ) } { \leq } f _ { i , \delta } ( \pmb { x } ) - \eta \Big ( 1 - \frac { \sqrt { d } L \eta } { 2 \delta } \Big ) \big ( v _ { \delta } ^ { \operatorname { s m } } ( \pmb { x } ) \big ) ^ { 2 } } \\ { } & { { } \leq f _ { i , \delta } ( \pmb { x } ) - \frac { \eta } { 2 } \big ( v _ { \delta } ^ { \operatorname { s m } } ( \pmb { x } ) \big ) ^ { 2 } . } \\ \end{aligned}
$$

## C.4 Proof of Theorem 4.1

Proof. Define the estimation error by $\begin{aligned} { \mathbf { e } _ { i , t } = \hat { \mathbf { g } } _ { i , t } - \nabla f _ { i , \delta } ( \mathbf { x } _ { t } ) } \\ \end{aligned}$ . Proposition 4.1 gives

$$
\mathbb { E } [ \mathbf { \mathit { e } } _ { i , t } \mid \mathbf { \mathit { x } } _ { t } ] = \mathbf { 0 } \quad \mathtt { a n d } \quad \mathbb { E } [ \left\| \mathbf { \mathit { e } } _ { i , t } \right\| ^ { 2 } \mid \mathbf { \mathit { x } } _ { t } ] \leq \frac { c _ { v } d L ^ { 2 } } { Q } .\tag{7}
$$

As in the proof of Lemma 4.2, the exact QP solution satisfies the projection optimality condition

$$
\langle \hat { \mathbf { \mathit { g } } } _ { i , t } , \hat { \mathbf { \mathit { d } } } _ { t } \rangle \geq \left\| \hat { \mathbf { \mathit { d } } } _ { t } \right\| ^ { 2 } \qquad \mathrm { f o r \; e v e r y } \; i \in [ m ] .\tag{8}
$$

Smoothness, Cauchy–Schwarz inequality, and Young’s inequality give

$$
\begin{aligned} { f _ { i , \delta } ( \mathbf { x } _ { t + 1 } ) } & { { } \leq f _ { i , \delta } ( \mathbf { x } _ { t } ) - \eta \langle \nabla f _ { i , \delta } ( \mathbf { x } _ { t } ) , \hat { d } _ { t } \rangle + \frac { \sqrt { d } L \eta ^ { 2 } } { 2 \delta } \left\| \hat { \mathbf { d } } _ { t } \right\| ^ { 2 } } \\ { } & { { } \stackrel { ( 8 ) } { \leq } f _ { i , \delta } ( \mathbf { x } _ { t } ) - \eta \Big ( 1 - \frac { \sqrt { d } L \eta } { 2 \delta } \Big ) \left\| \hat { \mathbf { d } } _ { t } \right\| ^ { 2 } + \eta \left\| \mathbf { e } _ { i , t } \right\| \left\| \hat { \mathbf { d } } _ { t } \right\| } \\ { } & { { } \leq f _ { i , \delta } ( \mathbf { x } _ { t } ) - \frac { \eta } { 2 } \left\| \hat { \mathbf { d } } _ { t } \right\| ^ { 2 } + \eta \left\| \mathbf { e } _ { i , t } \right\| ^ { 2 } , } \\ \end{aligned}\tag{9}
$$

where the last inequality uses $\eta \; = \; \delta / ( 2 \sqrt { d } L )$ and $\left\lVert { \mathbf { \mathit { e } } _ { i , t } } \right\rVert \left\lVert { \hat { \mathbf { \mathit { d } } } _ { t } } \right\rVert \: \leq \: \left\lVert { \hat { \mathbf { \mathit { d } } } _ { t } } \right\rVert ^ { 2 } / 4 \: + \: \left\lVert { \mathbf { \mathit { e } } _ { i , t } } \right\rVert ^ { 2 }$ . Taking expectation and summing over $t = 0 , \ldots , T - 1$ , we obtain

$$
\frac { \eta } { 2 } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \left\| \hat { \mathbf { \mathit { d } } _ { t } } \right\| ^ { 2 } \leq f _ { i , \delta } ( \mathbf { \mathit { x } } _ { 0 } ) - \mathbb { E } [ f _ { i , \delta } ( \mathbf { \mathit { x } } _ { T } ) ] + \eta \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \left\| \mathbf { \mathit { e } } _ { i , t } \right\| ^ { 2 }
$$

$$
\stackrel { ( 7 ) } { \leq } \Delta _ { \delta } + \frac { \eta T c _ { v } d L ^ { 2 } } { Q } ,\tag{10}
$$

where the initial-gap bound follows from Proposition 2.1.

The deterministic perturbation bound (5) and the exact solution of the QP imply

$$
\left( v _ { \delta } ^ { \operatorname { s m } } ( { { \mathbf { \mathit { x } } } } _ { t } ) \right) ^ { 2 } \leq 2 \left\| \hat { { { \mathbf { d } } } } _ { t } \right\| ^ { 2 } + 2 \operatorname* { m a x } _ { i } \left\| { { \mathbf { \mathit { e } } } } _ { i , t } \right\| ^ { 2 } \leq 2 \left\| \hat { { { \mathbf { d } } } } _ { t } \right\| ^ { 2 } + 2 \sum _ { i } \left\| { { \mathbf { \mathit { e } } } } _ { i , t } \right\| ^ { 2 } .\tag{11}
$$

Taking expectation and averaging over t gives

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big [ \big ( v _ { \delta } ^ { \operatorname { s m } } ( \mathbf { \mathbf { \mathbf { x } } } _ { t } ) \big ) ^ { 2 } \big ] } & { { } \overset { ( 1 1 ) } { \leq } \frac { 2 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \left\| \hat { \mathbf { d } } _ { t } \right\| ^ { 2 } + \frac { 2 } { T } \sum _ { t = 0 } ^ { T - 1 } \sum _ { i } \mathbb { E } \left\| \mathbf { e } _ { i , t } \right\| ^ { 2 } } \\ { } & { { } \overset { ( 7 ) , ( 1 0 ) } { \leq } \frac { 4 \Delta _ { \delta } } { \eta T } + \frac { ( 4 + 2 m ) c _ { v } d L ^ { 2 } } { Q } } \\ { } & { { } \leq \frac { 4 \Delta _ { \delta } } { \eta T } + \frac { 6 c _ { v } m d L ^ { 2 } } { Q } . } \\ \end{aligned}\tag{12}
$$

The last inequality uses $m \geq 1$ . With the choices of T and Q in Theorem 4.1, we have

$$
\frac { 4 \Delta _ { \delta } } { \eta T } + \frac { 6 c _ { v } m d L ^ { 2 } } { Q } \leq \frac { 8 + 6 c _ { v } } { c _ { 1 } } \epsilon ^ { 2 } \leq \epsilon ^ { 2 } ,
$$

where we take $c _ { 1 } \geq 8   +   6 c _ { v }$ . Since the output is uniform over the first T iterates, Jensen’s inequality and Proposition 3.3 yield

$$
\mathbb { E } [ v _ { \delta } ( \hat { \mathbf { \mathit { x } } } ) ] \leq \mathbb { E } [ v _ { \delta } ^ { \operatorname { s m } } ( \hat { \mathbf { \mathit { x } } } ) ] \leq \Big ( \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big [ \big ( v _ { \delta } ^ { \operatorname { s m } } ( \mathbf { \mathit { x } } _ { t } ) \big ) ^ { 2 } \big ] \Big ) ^ { 1 / 2 } \leq \epsilon .
$$

Each iteration uses $2 m Q$ queries to the stochastic zeroth-order oracle. The inequalities $\Delta _ { \delta } \geq L \delta ,$ $0 < \epsilon \leq L$ , and $d , m \geq 1$ imply

$$
T \leq \frac { 2 c _ { 1 } \sqrt { d } L \Delta _ { \delta } } { \delta \epsilon ^ { 2 } } \quad \mathtt { a n d } \quad Q \leq \frac { 2 c _ { 1 } m d L ^ { 2 } } { \epsilon ^ { 2 } } .
$$

Consequently, the total number of queries satisfies

$$
2 m Q T \leq 8 c _ { 1 } ^ { 2 } m ^ { 2 } d ^ { 3 / 2 } L ^ { 3 } \Delta _ { \delta } \delta ^ { - 1 } \epsilon ^ { - 4 } = \mathcal { O } \big ( m ^ { 2 } d ^ { 3 / 2 } L ^ { 3 } \Delta _ { \delta } \delta ^ { - 1 } \epsilon ^ { - 4 } \big ) .
$$

## D Smooth-Gradient Refinement

When the objective gradients are Lipschitz continuous, their ball smoothings retain the same Lipschitz constant. This improves the iteration bound of MGFM.

**Assumption D.1.** In addition to Assumption $2 . I ,$ , suppose each population objective $f _ { i } ( \cdot )$ is differentiable and $\nabla f _ { i } ( \cdot )$ is Lipschitz continuous on $\mathbb { R } ^ { d }$ with constant $L _ { 1 } > 0$

**Proposition D.1.** Under Assumption $D . I ,$ each ball-smoothed objective $f _ { i , \delta } ( \cdot )$ has Lipschitz continuous gradients with constant $L _ { 1 } .$ :

$$
\left\| \nabla f _ { i , \delta } ( \boldsymbol { x } ) - \nabla f _ { i , \delta } ( \boldsymbol { y } ) \right\| \leq L _ { 1 } \left\| \boldsymbol { x } - \boldsymbol { y } \right\| \qquad \mathit { f o r \; a l l } \; \boldsymbol { x } , \boldsymbol { y } \in \mathbb { R } ^ { d } .
$$

**Theorem D.1.** Suppose Assumptions 2.1 and D.1 hold, and let $\Delta _ { \delta } = \Delta + L \delta$ . Run Algorithm 1 with

$$
\eta = \frac { 1 } { 2 L _ { 1 } } , \qquad T = \left\lceil c _ { 1 } \frac { L _ { 1 } \Delta _ { \delta } } { \epsilon ^ { 2 } } \right\rceil , \quad { a n d } \quad Q = \left\lceil c _ { 1 } \frac { m d L ^ { 2 } } { \epsilon ^ { 2 } } \right\rceil ,
$$

where $c _ { 1 }   >   0$ is a sufficiently large universal constant. The output satisfies $\mathbb { E } [ v _ { \delta } ( \hat { \pmb { x } } ) ]   \leq   \epsilon ,$ with stochastic zeroth-order oracle complexity

$$
\mathcal { O } \big ( m ^ { 2 } d L ^ { 2 } \epsilon ^ { - 2 } + m ^ { 2 } d L ^ { 2 } L _ { 1 } \Delta _ { \delta } \epsilon ^ { - 4 } \big ) .
$$

If the algorithm is run with target accuracy $\epsilon / 2$ and $\delta \leq \epsilon / ( 2 L _ { 1 } )$ , then $\mathbb { E } [ v _ { \mathrm { P } } ( \hat { \pmb { x } } ) ] \leq \epsilon$ with the same oracle complexity up to universal constants.

## D.1 Proof of Proposition D.1

Proof. Fix $i \in [ m ]$ . Continuity of $\nabla f _ { i } ( \cdot )$ and boundedness of the smoothing ball allow differentiation under the expectation:

$$
\nabla f _ { i , \delta } ( \pmb { x } ) = \mathbb { E } _ { \pmb { z } \sim \mathrm { U n i f } ( \mathbb { B } ) } [ \nabla f _ { i } ( \pmb { x } + \delta \pmb { z } ) ] .\tag{13}
$$

Jensen’s inequality and Assumption D.1 give

$$
\begin{aligned} { \left\| \nabla f _ { i , \delta } ( \mathbf { \mathit { x } } ) - \nabla f _ { i , \delta } ( \mathbf { \mathit { y } } ) \right\| } & { { } \overset { ( 1 3 ) } { = } \left\| \mathbb { E } _ { \mathbf { \mathit { z } } } [ \nabla f _ { i } ( \mathbf { \mathit { x } } + \delta \mathbf { \mathit { z } } ) - \nabla f _ { i } ( \mathbf { \mathit { y } } + \delta \mathbf { \mathit { z } } ) ] \right\| } \\ { } & { { } \leq \mathbb { E } _ { \mathbf { \mathit { z } } } \left\| \nabla f _ { i } ( \mathbf { \mathit { x } } + \delta \mathbf { \mathit { z } } ) - \nabla f _ { i } ( \mathbf { \mathit { y } } + \delta \mathbf { \mathit { z } } ) \right\| } \\ { } & { { } \leq L _ { 1 } \left\| \mathbf { \mathit { x } } - \mathbf { \mathit { y } } \right\| . } \\ \end{aligned}
$$

## D.2 Proof of Theorem D.1

Proof. Let $\begin{aligned} { \mathbf { e } _ { i , t } = \hat { \mathbf { g } } _ { i , t } - \nabla f _ { i , \delta } ( \mathbf { x } _ { t } ) } \\ \end{aligned}$ . The QP optimality condition and Proposition 4.1 give

$$
\langle \hat { \mathbf { \mathit { g } } } _ { i , t } , \hat { \mathbf { \mathit { d } } } _ { t } \rangle \geq \left\Vert \hat { \mathbf { \mathit { d } } } _ { t } \right\Vert ^ { 2 } \quad \mathtt { a n d } \quad \mathbb { E } \left\Vert \mathbf { \mathit { e } } _ { i , t } \right\Vert ^ { 2 } \leq \frac { c _ { v } d L ^ { 2 } } { Q } .\tag{14}
$$

By Proposition D.1, Cauchy–Schwarz, and Young’s inequality,

$$
\begin{aligned} { f _ { i , \delta } ( \mathbf { \mathit { x } } _ { t + 1 } ) } & { { } \leq f _ { i , \delta } ( \mathbf { \mathit { x } } _ { t } ) - \eta \langle \nabla f _ { i , \delta } ( \mathbf { \mathit { x } } _ { t } ) , \mathbf { \hat { \mathit { d } } } _ { t } \rangle + \frac { L _ { 1 } \eta ^ { 2 } } { 2 } \left\| \mathbf { \hat { \mathit { d } } } _ { t } \right\| ^ { 2 } } \\ { } & { { } \overset { ( 1 4 ) } { \leq } f _ { i , \delta } ( \mathbf { \mathit { x } } _ { t } ) - \frac { 3 \eta } { 4 } \left\| \mathbf { \hat { \mathit { d } } } _ { t } \right\| ^ { 2 } + \eta \left\| \mathbf { \mathit { e } } _ { i , t } \right\| \left\| \mathbf { \hat { \mathit { d } } } _ { t } \right\| } \\ { } & { { } \leq f _ { i , \delta } ( \mathbf { \mathit { x } } _ { t } ) - \frac { \eta } { 2 } \left\| \mathbf { \hat { \mathit { d } } } _ { t } \right\| ^ { 2 } + \eta \left\| \mathbf { \mathit { e } } _ { i , t } \right\| ^ { 2 } . } \\ \end{aligned}\tag{15}
$$

Taking expectation and summing over $t ,$ Proposition 2.1 yields

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \left\| \hat { \mathbf { \mathit { d } } } _ { t } \right\| ^ { 2 } } & { { } \overset { ( 1 5 ) } { \leq } \frac { 2 \big ( f _ { i , \delta } ( \mathbf { \mathit { x } } _ { 0 } ) - \mathbb { E } f _ { i , \delta } ( \mathbf { \mathit { x } } _ { T } ) \big ) } { \eta T } + \frac { 2 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \left\| \mathbf { \mathit { e } } _ { i , t } \right\| ^ { 2 } } \\ { } & { { } \overset { ( 1 4 ) } { \leq } \frac { 2 \Delta _ { \delta } } { \eta T } + \frac { 2 c _ { v } d L ^ { 2 } } { Q } . } \\ \end{aligned}\tag{16}
$$

The pathwise estimate (11) remains valid with the new stepsize. Taking expectation and using the parameter choices gives

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big ( v _ { \delta } ^ { \operatorname { s m } } ( \boldsymbol { x } _ { t } ) \big ) ^ { 2 } } & { { } \stackrel { ( 1 6 ) , ( 1 4 ) } { \leq } \frac { 4 \Delta _ { \delta } } { \eta T } + \frac { ( 4 + 2 m ) c _ { v } d L ^ { 2 } } { Q } } \\ { } & { { } \leq \frac { 8 + 6 c _ { v } } { c _ { 1 } } \epsilon ^ { 2 } \leq \epsilon ^ { 2 } , } \\ \end{aligned}
$$

where we take $c _ { 1 } \geq \operatorname* { m a x } \{ 1 , 8   +   6 c _ { v } \}$ and use $m \geq 1$ . Uniform output sampling, Jensen’s inequality, and Proposition 3.3 therefore give

$$
\mathbb { E } [ v _ { \delta } ( \hat { \mathbf { \mathit { x } } } ) ] \leq \mathbb { E } [ v _ { \delta } ^ { \operatorname { s m } } ( \hat { \mathbf { \mathit { x } } } ) ] \leq \Big ( \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big ( v _ { \delta } ^ { \operatorname { s m } } ( \mathbf { \mathit { x } } _ { t } ) \big ) ^ { 2 } \Big ) ^ { 1 / 2 } \leq \epsilon .
$$

Since md $L ^ { 2 } \epsilon ^ { - 2 } \geq 1$ , the ceiling bounds give

$$
\begin{aligned} { 2 m Q T } & { { } \leq 4 c _ { 1 } m ^ { 2 } d L ^ { 2 } \epsilon ^ { - 2 } \big ( 1 + c _ { 1 } L _ { 1 } \Delta _ { \delta } \epsilon ^ { - 2 } \big ) } \\ { } & { { } = 4 c _ { 1 } m ^ { 2 } d L ^ { 2 } \epsilon ^ { - 2 } + 4 c _ { 1 } ^ { 2 } m ^ { 2 } d L ^ { 2 } L _ { 1 } \Delta _ { \delta } \epsilon ^ { - 4 } . } \\ \end{aligned}
$$

Finally, running with target $\epsilon / 2$ and applying Proposition 3.2 gives

$$
\mathbb { E } [ v _ { \operatorname { P } } ( \hat { \mathbf { \mathit { x } } } ) ] \leq \mathbb { E } [ v _ { \delta } ( \hat { \mathbf { \mathit { x } } } ) ] + L _ { 1 } \delta \leq \frac { \epsilon } { 2 } + \frac { \epsilon } { 2 } = \epsilon .
$$

**Remark D.1.** Assumption D.1 improves the smoothness bound from $\sqrt { d } L / \delta$ to $L _ { 1 } ,$ , removing the factor √d from the MGFM iteration bound. For MGFM+, the recursive-estimator analysis also uses Proposition 5.1, whose bound is unchanged by smoothness of the population gradients. The present analysis therefore gives no improvement in the dependence on d for MGFM+.

## E The Proof of Section 5

## E.1 Proof of Proposition 5.1

Proof. Fix $i \in [ m ] , \pmb { x } , \pmb { y } \in \mathbb { R } ^ { d }$ , and a realization $( u , \xi )$ . By Assumption 2.1, each of the differences $F _ { i } ( { \pmb x } + \delta { \pmb u } ; { \pmb \xi } ) \stackrel { \sim } { - } F _ { i } ( { \pmb y } + \delta { \pmb u } ; { \pmb \xi } )$ and $F _ { i } ( { \pmb x } - \delta { \pmb u } ; \xi ) \stackrel { \sim } { - } \vec { F _ { i } } ( { \pmb y } - \delta \vec { { \pmb u } } ; \xi )$ has absolute value at most $L   | | { \pmb x } - { \pmb y } | |$ . The estimator definition and the triangle inequality therefore give

$$
\left\| \boldsymbol { g } _ { i } ( \boldsymbol { x } ; \boldsymbol { u } , \boldsymbol { \xi } ) - \boldsymbol { g } _ { i } ( \boldsymbol { y } ; \boldsymbol { u } , \boldsymbol { \xi } ) \right\| \leq \frac { d } { 2 \delta } \big ( L \left\| \boldsymbol { x } - \boldsymbol { y } \right\| + L \left\| \boldsymbol { x } - \boldsymbol { y } \right\| \big ) = \frac { d L } { \delta } \left\| \boldsymbol { x } - \boldsymbol { y } \right\|.
$$

Squaring and taking expectation gives the stated bound.

## E.2 Proof of Theorem 5.1

Proof. Write $\begin{array} { r } { \pmb { e } _ { i , t } = \pmb { v } _ { i , t } - \nabla f _ { i , \delta } ( \pmb { x } _ { t } ) } \end{array}$ and define

$$
D _ { T } : = \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \left\| \hat { \pmb { d } } _ { t } \right\| ^ { 2 } \quad \mathtt { a n d } \quad E _ { T } : = \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \sum _ { i = 1 } ^ { m } \mathbb { E } \left\| \pmb { e } _ { i , t } \right\| ^ { 2 } .
$$

Let $\mathcal { F } _ { r }$ contain the randomness before sampling the batch at iteration r. At a non-refresh iteration, $\pmb { x } _ { r } , \pmb { x } _ { r - 1 }$ , and $e _ { i , r - 1 }$ are $\mathcal { F } _ { r }$ -measurable.

Recursive estimation error. Consider an epoch beginning at $s { \in } \{ 0 , p , 2 p , \ldots \} { \cap } \{ 0 , \ldots , T - 1 \}$ with length $\ell _ { s } = \operatorname* { m i n } \{ p , T - s \}$ . Proposition 4.1 gives

$$
\mathbb { E } \left\| { \boldsymbol { e } _ { i , s } } \right\| ^ { 2 } \leq \frac { c _ { v } d L ^ { 2 } } { B } .\tag{17}
$$

For $s < r < s + \ell _ { s } ,$ , the centered recursive increment is

$$
\zeta _ { i , r } : = \pmb { v } _ { i , r } - \pmb { v } _ { i , r - 1 } - \big ( \nabla f _ { i , \delta } ( \pmb { x } _ { r } ) - \nabla f _ { i , \delta } ( \pmb { x } _ { r - 1 } ) \big ) .
$$

The shared samples at the two points and Proposition 4.1 imply $\mathbb { E } [ \zeta _ { i , r } \mid \mathcal { F } _ { r } ]   =   \mathbf { 0 }$ . Independence within the batch and Proposition 5.1 give

$$
\mathbb { E } [ \left\| \mathbf { \zeta } _ { i , r } \right\| ^ { 2 } \mid \mathcal { F } _ { r } ] \leq \frac { d ^ { 2 } L ^ { 2 } } { b \delta ^ { 2 } } \left\| \mathbf { x } _ { r } - \mathbf { x } _ { r - 1 } \right\| ^ { 2 } .\tag{18}
$$

Since $e _ { i , r - 1 }$ is $\mathcal { F } _ { r }$ -measurable, conditional centering gives

$$
\mathbb { E } [ \langle \mathbf { e } _ { i , r - 1 } , \mathbf { \zeta } _ { i , r } \rangle \mid \mathcal { F } _ { r } ] = \langle \mathbf { e } _ { i , r - 1 } , \mathbb { E } [ \mathbf { \zeta } _ { i , r } \mid \mathcal { F } _ { r } ] \rangle = 0 .
$$

The identity $\boldsymbol { e } _ { i , r } = \boldsymbol { e } _ { i , r - 1 } + \zeta _ { i , r }$ consequently implies

$$
\mathbb { E } [ \left\| { { { \mathbf { e } } } } _ { i , r } \right\| ^ { 2 } \mid \mathcal { F } _ { r } ] = \left\| { { { \mathbf { e } } } } _ { i , r - 1 } \right\| ^ { 2 } + \mathbb { E } [ \left\| { { { \mathbf { \zeta } } } } _ { i , r } \right\| ^ { 2 } \mid \mathcal { F } _ { r } ] .
$$

Taking expectation and unrolling from s to t yields

$$
\begin{aligned} { \mathbb { E } \left\| { { { \mathbf { e } } _ { i , t } } } \right\| ^ { 2 } } & { { } = \mathbb { E } \left\| { { { \mathbf { e } } _ { i , s } } } \right\| ^ { 2 } + \sum _ { r = s + 1 } ^ { t } { \mathbb { E } \left\| { { \zeta _ { i , r } } } \right\| ^ { 2 } } } \\ { } & { { } \overset { ( 1 7 ) , ( 1 8 ) } { \leq } \frac { { { c _ { v } } d { L ^ { 2 } } } } { { B } } + \frac { { { d ^ { 2 } } L ^ { 2 } } } { { b { \delta ^ { 2 } } } } \sum _ { r = s + 1 } ^ { t } { \mathbb { E } \left\| { { { \mathbf { x } } _ { r } } - { { \mathbf { x } } _ { r - 1 } } } \right\| ^ { 2 } } } \\ { } & { { } = \frac { { { c _ { v } } d { L ^ { 2 } } } } { { B } } + \frac { { { d ^ { 2 } } { L ^ { 2 } } { \eta ^ { 2 } } } } { { b { \delta ^ { 2 } } } } \sum _ { r = s } ^ { t - 1 } { \mathbb { E } \left\| { { { \hat { \mathbf { d } } } _ { r } } } \right\| ^ { 2 } } . } \\ \end{aligned}\tag{19}
$$

Summing over t and interchanging the two finite sums gives

$$
\begin{aligned} { \sum _ { t = s } ^ { s + \ell _ { s } - 1 } \mathbb { E } \left\| { \mathbf { e } _ { i , t } } \right\| ^ { 2 } } & { { } \overset { ( 1 9 ) } { \leq } \frac { \ell _ { s } c _ { v } d L ^ { 2 } } { B } + \frac { d ^ { 2 } L ^ { 2 } \eta ^ { 2 } } { b \delta ^ { 2 } } \sum _ { r = s } ^ { s + \ell _ { s } - 2 } ( s + \ell _ { s } - 1 - r ) \mathbb { E } \left\| { \hat { d } _ { r } } \right\| ^ { 2 } } \\ { } & { { } \leq \frac { \ell _ { s } c _ { v } d L ^ { 2 } } { B } + \frac { d ^ { 2 } L ^ { 2 } \eta ^ { 2 } ( p - 1 ) } { b \delta ^ { 2 } } \sum _ { r = s } ^ { s + \ell _ { s } - 1 } \mathbb { E } \left\| { \hat { d } _ { r } } \right\| ^ { 2 } , } \\ \end{aligned}
$$

where the last inequality uses $\ell _ { s } \leq p .$ Thus, summing over epochs and objectives yields

$$
E _ { T } \leq \frac { m c _ { v } d L ^ { 2 } } { B } + m A D _ { T } , \qquad A : = \frac { d ^ { 2 } L ^ { 2 } \eta ^ { 2 } ( p - 1 ) } { b \delta ^ { 2 } } .\tag{20}
$$

The choices of p and b imply

$$
p - 1 \leq \frac { 2 c _ { 2 } \sqrt { B } } { \sqrt { m d } } \quad \mathtt { a n d } \quad b \geq \frac { c _ { 1 } \sqrt { m d B } } { 2 } .
$$

Using $\eta = \delta / ( 2 \sqrt { d } L )$ , we obtain

$$
m A = \frac { m d ( p - 1 ) } { 4 b } \leq \frac { m d } { 4 } \frac { 2 c _ { 2 } \sqrt { B } } { \sqrt { m d } } \frac { 2 } { c _ { 1 } \sqrt { m d B } } = \frac { c _ { 2 } } { c _ { 1 } } \leq \frac { 1 } { 4 } ,\tag{21}
$$

where we take $c _ { 1 } \geq 4 c _ { 2 }$

Descent and stationarity. Optimality of the simplex QP implies

$$
\langle \boldsymbol { v } _ { i , t } , \hat { \boldsymbol { d } } _ { t } \rangle \geq \left\| \hat { \boldsymbol { d } } _ { t } \right\| ^ { 2 } \qquad \mathrm { f o r \; a l l } \; i \in [ m ] .\tag{22}
$$

By Proposition 2.1, Cauchy–Schwarz, and Young’s inequality, the stepsize $\eta = \delta / ( 2 \sqrt { d } L )$ gives

$$
\begin{aligned} { f _ { i , \delta } ( \boldsymbol { x } _ { t + 1 } ) } & { { } \leq f _ { i , \delta } ( \boldsymbol { x } _ { t } ) - \eta \langle \nabla f _ { i , \delta } ( \boldsymbol { x } _ { t } ) , \hat { \boldsymbol { d } } _ { t } \rangle + \frac { \sqrt { d } L \eta ^ { 2 } } { 2 \delta } \left\| \hat { \boldsymbol { d } } _ { t } \right\| ^ { 2 } } \\ { } & { { } \stackrel { ( 2 2 ) } { \leq } f _ { i , \delta } ( \boldsymbol { x } _ { t } ) - \frac { 3 \eta } { 4 } \left\| \hat { \boldsymbol { d } } _ { t } \right\| ^ { 2 } + \eta \left\| \boldsymbol { e } _ { i , t } \right\| \left\| \hat { \boldsymbol { d } } _ { t } \right\| } \\ { } & { { } \leq f _ { i , \delta } ( \boldsymbol { x } _ { t } ) - \frac { \eta } { 2 } \left\| \hat { \boldsymbol { d } } _ { t } \right\| ^ { 2 } + \eta \left\| \boldsymbol { e } _ { i , t } \right\| ^ { 2 } . } \\ \end{aligned}
$$

(23)

Taking expectation, summing over t, and averaging over i, the initial-gap bound in Proposition 2.1 gives

$$
\begin{aligned} { D _ { T } } & { { } \stackrel { ( 2 3 ) } { \leq } \frac { 2 \Delta _ { \delta } } { \eta T } + \frac { 2 } { m } E _ { T } } \\ { } & { { } \stackrel { ( 2 0 ) } { \leq } \frac { 2 \Delta _ { \delta } } { \eta T } + \frac { 2 c _ { v } d L ^ { 2 } } { B } + 2 A D _ { T } . } \\ \end{aligned}
$$

Since $A \leq m A \leq 1 / 4$ , rearranging gives

$$
D _ { T } \leq \frac { 4 \Delta _ { \delta } } { \eta T } + \frac { 4 c _ { v } d L ^ { 2 } } { B } .\tag{24}
$$

Taking expectation and applying the preceding bounds yields

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big ( v _ { \delta } ^ { \operatorname { s m } } ( \mathbf { { x } } _ { t } ) \big ) ^ { 2 } } & { { } \stackrel { ( 1 1 ) } { \leq } 2 D _ { T } + 2 E _ { T } } \\ { } & { { } \stackrel { ( 2 0 ) } { \leq } ( 2 + 2 m A ) D _ { T } + \frac { 2 m c _ { v } d L ^ { 2 } } { B } } \\ { } & { { } \stackrel { ( 2 1 ) , ( 2 4 ) } { \leq } \frac { 1 0 \Delta _ { \delta } } { \eta T } + \frac { ( 1 0 + 2 m ) c _ { v } d L ^ { 2 } } { B } } \\ { } & { { } \leq \frac { 2 0 + 1 2 c _ { v } } { c _ { 1 } } \epsilon ^ { 2 } \leq \epsilon ^ { 2 } , } \\ \end{aligned}
$$

where we take $c _ { 1 }   \geq   2 0 + 1 2 c _ { v }$ and use the stated choices of T and B. Uniform output sampling, Jensen’s inequality, and Proposition 3.3 give

$$
\mathbb { E } [ v _ { \delta } ( \hat { \mathbf { \mathit { x } } } ) ] \leq \mathbb { E } [ v _ { \delta } ^ { \operatorname { s m } } ( \hat { \mathbf { \mathit { x } } } ) ] \leq \Big ( \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big ( v _ { \delta } ^ { \operatorname { s m } } ( \mathbf { \mathit { x } } _ { t } ) \big ) ^ { 2 } \Big ) ^ { 1 / 2 } \leq \epsilon .
$$

Oracle complexity. There are $\left[ T / p \right]$ refreshes, each costing 2mB oracle queries; each remaining update costs 4mb queries. Since $\dot { \epsilon } \leq L , \Delta _ { \delta } \geq L \delta ,$ , and $c _ { 1 } \geq 4$ , the parameter choices satisfy

$$
B \leq 2 c _ { 1 } m d L ^ { 2 } \epsilon ^ { - 2 } , \qquad T \leq 2 c _ { 1 } \sqrt { d } L \Delta _ { \delta } \delta ^ { - 1 } \epsilon ^ { - 2 } , \quad \mathtt { a n d } \quad \frac { \sqrt { m d B } } { 2 } \geq 1 .
$$

The definitions of $p$ and b therefore give

$$
\frac { B } { p } \leq \frac { \sqrt { m d B } } { 2 c _ { 2 } } \quad \mathtt { a n d } \quad b \leq c _ { 1 } \sqrt { m d B } .
$$

It follows that

$$
\begin{aligned} { N _ { \operatorname { v a l } } } & { { } \leq 2 m B \left\lceil \frac { T } { p } \right\rceil + 4 m T b } \\ { } & { { } \leq 2 m B + \frac { 2 m B T } { p } + 4 m T b } \\ { } & { { } \leq 2 m B + \Big ( \frac { 1 } { c _ { 2 } } + 4 c _ { 1 } \Big ) m T \sqrt { m d B } } \\ { } & { { } \leq 4 c _ { 1 } m ^ { 2 } d L ^ { 2 } \epsilon ^ { - 2 } + \Big ( \frac { 1 } { c _ { 2 } } + 4 c _ { 1 } \Big ) 2 c _ { 1 } \sqrt { 2 c _ { 1 } } \thinspace m ^ { 2 } d ^ { 3 / 2 } L ^ { 2 } \Delta _ { \delta } \delta ^ { - 1 } \epsilon ^ { - 3 } . } \\ \end{aligned}
$$

This proves the stated oracle complexity.

## F Inexact QP Implementation and Refined Convergence

The QP in Algorithm 1 finds a minimum-norm convex combination of the computed mini-batch gradients. Form their Gram matrix $\boldsymbol { H } _ { t } \in \mathbb { R } ^ { m \times m }$ with entries

$$
( \pmb { H } _ { t } ) _ { i j } = \langle \hat { \pmb { g } } _ { i , t } , \hat { \pmb { g } } _ { j , t } \rangle .
$$

The simplex-constrained problem is

$$
\operatorname* { m i n } _ { \mathbf { \alpha } \in \Delta _ { m } } q _ { t } ( \mathbf { \alpha } ) : = \frac { 1 } { 2 } \left\| \sum _ { i = 1 } ^ { m } \alpha _ { i } \hat { \mathbf { g } } _ { i , t } \right\| ^ { 2 } = \frac { 1 } { 2 } \mathbf { \alpha } ^ { \top } \mathbf { H } _ { t } \mathbf { \alpha } .
$$

The matrix $\boldsymbol { H } _ { t }$ is positive semidefinite, so $q _ { t } ( \cdot )$ is convex and $\nabla q _ { t } ( \pmb { \alpha } ) = \pmb { H } _ { t } \pmb { \alpha }$ . For a feasible weight vector $\pmb { \alpha } \in \Delta _ { m }$ , its Frank–Wolfe gap is

$$
\Gamma _ { t } ( \mathbf { \alpha } ) = \operatorname* { m a x } _ { \gamma \in \Delta _ { m } } \langle \nabla q _ { t } ( \mathbf { \alpha } ) , \mathbf { \alpha } - \gamma \rangle = \mathbf { \alpha } ^ { \top } \mathbf { \mathit { H } } _ { t } \mathbf { \alpha } - \operatorname* { m i n } _ { j \in [ m ] } ( \mathbf { \mathit { H } } _ { t } \mathbf { \alpha } ) _ { j } .
$$

This gap is computable from $H _ { t } \alpha$ and bounds the QP objective error by convexity:

$$
q _ { t } ( \mathbf { \alpha } ) - \operatorname* { m i n } _ { \mathbf { \gamma } \in \Delta _ { m } } q _ { t } ( \mathbf { \gamma } ) \leq \Gamma _ { t } ( \mathbf { \alpha } ) .
$$

For a prescribed accuracy $\tau _ { \mathrm { q p } } > 0 ,$ , an inexact solver stops once $\Gamma _ { t } ( \pmb { \alpha } ) \leq \tau _ { \mathrm { q p } }$

The following lemma bounds the effect of the $\mathbf { Q P }$ error on the direction and its common-descent property.

**Lemma F.1.** Let $\begin{array} { r } { \hat { d } ( \pmb { \alpha } )   =   \sum _ { i } \alpha _ { i } \hat { \pmb { g } } _ { i } } \end{array}$ and $q ( \pmb { \alpha } )   =   \left\| \hat { \pmb { d } } ( \pmb { \alpha } ) \right\| ^ { 2 } / 2 .$ Let $\begin{array} { r } { \hat { v }   =   \operatorname* { m i n } _ { \pmb { \alpha } \in \Delta _ { m } } \left\| \hat { d } ( \pmb { \alpha } ) \right\| } \end{array}$ and suppose $\tilde { \pmb { \alpha } } \in \Delta _ { m }$ satisfies

$$
\Gamma ( \tilde { \alpha } ) : = \operatorname* { m a x } _ { \gamma \in \Delta _ { m } } \langle \nabla q ( \tilde { \alpha } ) , \tilde { \alpha } - \gamma \rangle \leq \tau _ { \mathrm { q p } } .
$$

Then

$$
\left\| \hat { \mathsf { d } } ( \tilde { \mathbf { \alpha } } ) \right\| \leq \hat { v } + \sqrt { 2 \tau _ { \operatorname { q p } } } \quad \mathit { a n d } \quad \langle \hat { \mathbf { g } } _ { i } , \hat { \mathsf { d } } ( \tilde { \mathbf { \alpha } } ) \rangle \geq \left\| \hat { \mathsf { d } } ( \tilde { \mathbf { \alpha } } ) \right\| ^ { 2 } - \tau _ { \operatorname { q p } } \; \mathit { f o r \; a l l } \: i \in [ m ] .
$$

**Theorem F.1.** Suppose Assumption 2.1 holds. Replace the exact $Q P$ step in Algorithm 1 by an inexact solution $\tilde { \pmb { \alpha } } _ { t } \in \Delta _ { m }$ satisfying $\Gamma _ { t } ( \tilde { \mathbf { \alpha } } _ { t } ) \leq \tau _ { \mathrm { q p } } ,$ , and set $\begin{array} { r } { \hat { d } _ { t } = \sum _ { i } \tilde { \alpha } _ { t , i } \hat { g } _ { i , t } } \end{array}$ . Under the parameter choices of Theorem $4 . I ,   i f \tau _ { \mathrm { q p } } \leq c _ { 2 } \epsilon ^ { 2 }$ for a sufficiently small universal constant $c _ { 2 } ,$ , then

$$
\mathbb { E } [ v _ { \delta } ^ { \operatorname { s m } } ( \hat { \mathbf { { x } } } ) ] \leq c _ { 1 } \epsilon \quad { a n d } \quad \mathbb { E } [ v _ { \delta } ( \hat { \mathbf { { x } } } ) ] \leq c _ { 1 } \epsilon ,
$$

with the same stochastic zeroth-order oracle complexity as Theorem $4 . 1 .$

## F.1 Proof of Lemma F.1

Proof. Convexity of q(·) and the gap condition give

$$
\frac { 1 } { 2 } \left\| \hat { \mathbf { d } } ( \tilde { \mathbf { \alpha } } ) \right\| ^ { 2 } - \frac { 1 } { 2 } \hat { v } ^ { 2 } = q ( \tilde { \mathbf { \alpha } } ) - \operatorname* { m i n } _ { \mathbf { \alpha } \in \Delta _ { m } } q ( \mathbf { \alpha } ) \leq \Gamma ( \tilde { \mathbf { \alpha } } ) \leq \tau _ { \operatorname { q p } } .
$$

Taking square roots and using ${ \sqrt { a + b } } \leq { \sqrt { a } } + { \sqrt { b } }$ proves the norm bound. The identities

$$
\nabla q ( \tilde { \pmb { \alpha } } ) _ { i } = \langle \hat { \pmb { g } } _ { i } , \hat { \pmb { d } } ( \tilde { \pmb { \alpha } } ) \rangle \quad \mathrm { a n d } \quad \langle \nabla q ( \tilde { \pmb { \alpha } } ) , \tilde { \pmb { \alpha } } \rangle = \left\| \hat { \pmb { d } } ( \tilde { \pmb { \alpha } } ) \right\| ^ { 2 }
$$

follow from $\textstyle q ( \mathbf { \alpha } )   =   \left\| \sum _ { i } \alpha _ { i } \hat { \pmb { g } } _ { i } \right\| ^ { 2 } / 2$ . Evaluating the maximization defining $\Gamma ( \tilde { \alpha } )$ at the simplex vertex $e _ { i }   \mathrm { y i e l d s }$

$$
\begin{aligned}\left\| \hat{\boldsymbol{d}}(\tilde{\alpha}) \right\|^2 - \langle \hat{\boldsymbol{g}}_i, \hat{\boldsymbol{d}}(\tilde{\alpha}) \rangle &= \langle \nabla q(\tilde{\alpha}), \tilde{\alpha} - \boldsymbol{e}_i \rangle \\& \leq \Gamma(\tilde{\alpha}) \leq \tau_{\mathrm{qp}},\end{aligned}
$$

which proves the common-descent bound.

## F.2 Proof of Theorem F.1

Proof. Let $\begin{aligned} { \mathbf { e } _ { i , t } = \hat { \mathbf { g } } _ { i , t } - \nabla f _ { i , \delta } ( \mathbf { x } _ { t } ) } \\ \end{aligned}$ . Lemma F.1, Proposition 2.1, and Cauchy–Schwarz give

$$
\begin{aligned} { f _ { i , \delta } ( \boldsymbol { x } _ { t + 1 } ) } & { { } \leq f _ { i , \delta } ( \boldsymbol { x } _ { t } ) - \eta \langle \nabla f _ { i , \delta } ( \boldsymbol { x } _ { t } ) , \hat { \boldsymbol { d } } _ { t } \rangle + \frac { \sqrt { d } L \eta ^ { 2 } } { 2 \delta } \left\| \hat { \boldsymbol { d } } _ { t } \right\| ^ { 2 } } \\ { } & { { } \leq f _ { i , \delta } ( \boldsymbol { x } _ { t } ) - \frac { 3 \eta } { 4 } \left\| \hat { \boldsymbol { d } } _ { t } \right\| ^ { 2 } + \eta \left\| \boldsymbol { e } _ { i , t } \right\| \left\| \hat { \boldsymbol { d } } _ { t } \right\| + \eta \tau _ { \mathrm { q p } } } \\ { } & { { } \leq f _ { i , \delta } ( \boldsymbol { x } _ { t } ) - \frac { \eta } { 2 } \left\| \hat { \boldsymbol { d } } _ { t } \right\| ^ { 2 } + \eta \left\| \boldsymbol { e } _ { i , t } \right\| ^ { 2 } + \eta \tau _ { \mathrm { q p } } , } \\ \end{aligned}
$$

where the last inequality uses Young’s inequality. Taking expectation, summing over t, and using Proposition 4.1 gives

$$
\frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \left\| \hat { \mathbf { \mathit { d } } _ { t } } \right\| ^ { 2 } \leq \frac { 2 \Delta _ { \delta } } { \eta T } + \frac { 2 c _ { v } d L ^ { 2 } } { Q } + 2 \tau _ { \operatorname { q p } } .\tag{25}
$$

The argument for (11) uses only feasibility of the chosen weights and therefore applies to $\tilde { \alpha } _ { t }$ . Proposition 4.1 then implies

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big ( v _ { \delta } ^ { \operatorname { s m } } ( \mathbf { { x } } _ { t } ) \big ) ^ { 2 } } & { { } \stackrel { ( 2 5 ) } { \leq } \frac { 4 \Delta _ { \delta } } { \eta T } + \frac { ( 4 + 2 m ) c _ { v } d L ^ { 2 } } { Q } + 4 \tau _ { \operatorname { q p } } } \\ { } & { { } \leq \Big ( \frac { 8 + 6 c _ { v } } { c _ { 1 } } + 4 c _ { 2 } \Big ) \epsilon ^ { 2 } . } \\ \end{aligned}
$$

Uniform output sampling, Jensen’s inequality, and Proposition 3.3 give the stated expected stationarity bounds. The $\widetilde { \mathbf { Q } } \mathbf { P }$ solver uses only the already computed gradients, so the number of oracle queries is unchanged.

For MGFM+, let $D _ { T }$ and $E _ { T }$ be as in the proof of Theorem 5.1. The same inexact descent bound adds $2 \tau _ { \mathrm { q p } }$ to the bound on $D _ { T }$ before absorption. The estimator calculation (20) is unchanged, so

$$
\begin{aligned} { D _ { T } } & { { } \leq \frac { 2 \Delta _ { \delta } } { \eta T } + \frac { 2 } { m } E _ { T } + 2 \tau _ { \operatorname { q p } } } \\ { } & { { } \stackrel { ( 2 0 ) } { \leq } \frac { 2 \Delta _ { \delta } } { \eta T } + \frac { 2 c _ { v } d L ^ { 2 } } { B } + 2 A D _ { T } + 2 \tau _ { \operatorname { q p } } . } \\ \end{aligned}
$$

Since $A \leq 1 / 4$ , rearranging gives

$$
D _ { T } \leq \frac { 4 \Delta _ { \delta } } { \eta T } + \frac { 4 c _ { v } d L ^ { 2 } } { B } + 4 \tau _ { \operatorname { q p } } .
$$

The pathwise stationarity bound and the estimator bound therefore yield

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \mathbb { E } \big ( v _ { \delta } ^ { \operatorname { s m } } ( { { \mathbf { { x } } } } _ { t } ) \big ) ^ { 2 } } & { { } \stackrel { ( 1 1 ) } { \leq } 2 D _ { T } + 2 E _ { T } } \\ { } & { { } \stackrel { ( 2 0 ) , ( 2 1 ) } { \leq } \frac { 1 0 \Delta _ { \delta } } { \eta T } + \frac { 1 2 m c _ { v } d L ^ { 2 } } { B } + 1 0 \tau _ { \operatorname { q p } } . } \\ \end{aligned}
$$

Thus $\tau _ { \mathrm { q p } } = \mathcal { O } ( \epsilon ^ { 2 } )$ also preserves the rate in Theorem 5.1.

## G Experimental details

## G.1 Synthetic experiment

We use the objectives, starting point, and metric G from Section 6.1, and evaluate population losses exactly. All methods use $\delta   =   0 . 0 2$ and Euclidean steps. Gradient estimates use random orthogonal directions in groups of eight, with directions and samples shared across objectives and both perturbation signs. Fresh estimates average $Q = 6 4$ direction–sample pairs per objective. MGFM and MGFM+ solve the minimum-norm simplex QP, while uniform GFM gives each objective equal weight. MGFM+ uses the damped update in Section 6.1, with $\rho = 0 . 7 5$ and $b = 8$ . Its recursive differences also share directions and samples between consecutive iterates. Shared directions and damping are practical changes to the theoretical algorithms.

Our ZO-MoCo baseline is adapted from MoCo [9]. Its gradient trackers start at zero and use coefficient $0 . 5 / \sqrt { k }$ , while the objective weights start uniformly. Weight updates use stepsize $0 . 1 / \sqrt { k }$ and projection onto the simplex, with no regularization.

We tune the initial stepsize η over {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5}. For MGFM+, we then test all combinations of $\vec { B } \in \{ 1 \dot { 2 } 8 , 2 5 \dot { 6 } , 5 1 2 \}$ and $p \in \{ 8 , 1 6 , 3 2 \}$ . Table 2 lists the settings we chose.

For the evaluation, each run uses 115,200 scalar function-value queries. Plots use the query counts after the completed updates, and we report means over ten runs.

Table 2: Selected synthetic settings.

<table><tbody><tr><td>Method</td><td colspan="2">Initial η Decay B</td><td>p</td></tr><tr><td>MGFM</td><td>0.2</td><td>Yes -</td><td>-</td></tr><tr><td>MGFM+ (ρ = 0.75)</td><td>0.1</td><td>Yes 128</td><td>32</td></tr><tr><td>Uniform GFM</td><td>0.005</td><td>Yes -</td><td>-</td></tr><tr><td>ZO-MoCo</td><td>0.02</td><td>No -</td><td>-</td></tr></tbody></table>

## G.2 Language-model merging

**Data and specialists.** The merging datasets contain 408 FLARE NER examples, 822 FiQA sentiment examples, and 3,864 ToolACE examples. The financial training sets are used both to train specialists and to optimize their merge. The tool-calling set combines 2,840 specialist-training examples with 1,024 additional examples. We keep the first exchange from English ToolACE conversations if it contains a single tool call. Examples must have complete tool schemas, one to eight candidate tools, and zero to six call arguments. Each sequence contains at most 1,024 tokens, and no tools are executed. FiQA scores below −0.1, in [−0.1, 0.1), and at least 0.1 are labeled negative, neutral, and positive, respectively.

Both financial specialists start from the same base model and are trained independently with AdamW. Their LoRA adapters use rank 128, $\alpha = 2 5 6$ , and a constant learning rate of $\bar { 5 } \times 1 0 ^ { - 5 }$ The rank and learning rate follow Rao et al. [30]; training lasts three epochs with effective batch size 64. The tool specialist uses rank $1 6 , \alpha = 3 2$ , and learning rate $1 0 ^ { - 4 }$ with cosine decay. It trains for three epochs with effective batch size 48 and 18 warmup updates. All attention and feed-forward projections are adapted. Qwen and ToolACE use Apache-2.0 licenses. The NER and FiQA distributions list CC BY-SA 3.0 and MIT licenses, respectively. The original NER dataset is from Salinas Alvarado et al. [31].

**Merge variables and losses.** During merging, the base model and adapters remain frozen. We divide the transformer layers into four groups of consecutive layers and optimize one coefficient per specialist in each group. The resulting twelve variables are mapped to coefficients by

$$
c _ { g , i } ( \boldsymbol { x } ) = \frac { 1 + \operatorname { t a n h } ( x _ { g , i } + \operatorname { a r c t a n h } ( - 1 / 3 ) ) } { 2 } .
$$

The variables start at zero, so every coefficient is initially $1 / 3 .$ These coefficients are shared across tasks, and their sum is unconstrained. We compute cross-entropy by averaging over response tokens within each example and then over examples, excluding prompt and padding tokens. Each task loss is normalized by its initial value on the full training set, as in Section 6.2.

**Optimization and evaluation.** We utilize one NVIDIA RTX 4090 with 24 GB memory. All methods use $\delta = 0 . 0 0 1 ,   \eta = 1$ , and twelve mutually orthogonal unit perturbation directions in the merge-parameter space. Fresh estimates use 64 examples per task. MGFM+ uses $B = 6 4 , b = 1 6$ and $p = 4$ . Mini-batches are sampled with replacement and reused across directions and perturbation signs. Recursive differences also reuse directions and samples between consecutive iterates. Each query evaluates one example for one task. The 23,040-query budget allows five updates for MGFM and uniform GFM, and eight for MGFM+. Evaluation uses batches of four with dropout disabled.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes] .

Justification: The abstract and introduction state the stationarity criterion, proposed algorithms, and stochastic zeroth-order oracle complexities. Assumption 2.1 states the samplewise Lipschitz condition, and Section 3 relates the criterion to existing stationarity notions. Guidelines:

• The answer [NA] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [NA] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes] .

Justification: Section 4 distinguishes oracle queries from QP computations. Appendix G.1 discusses the limits of minimax recovery, and Appendix G.2 states the scope of the fixedconfiguration training-loss comparison. The conclusion identifies remaining complexity questions.

Guidelines:

• The answer [NA] means that the paper has no limitation while the answer [No] means that the paper has limitations, but those are not discussed in the paper.

• The authors are encouraged to create a separate “Limitations” section in their paper.

• The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

• The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

• The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

• The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

• If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

• While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes] .

Justification: The assumptions are stated in Section 2 and referenced in the results. The appendix provides proofs of the smoothing properties, stationarity relations, estimator bounds, convergence theorems, smooth refinement, and inexact-QP guarantees.

## Guidelines:

• The answer [NA] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes] .

Justification: Section 6 and Appendix G specify the objectives, data construction, practical updates, parameter selection, query accounting, repetitions, and uncertainty convention.

## Guidelines:

• The answer [NA] means that the paper does not include experiments.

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

Answer: [No] .

Justification: The paper identifies the public model and data sources and their revisions, but does not provide a public experiment-code archive.

Guidelines:

• The answer [NA] means that paper does not include experiments requiring code.

• Please see the NeurIPS code and data submission guidelines ([https://neurips.cc/public/guides/CodeSubmissionPolicy](https://neurips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• While we encourage the release of code and data, we understand that this might not be possible, so [No] is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

• The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines ([https://neurips.cc/public/guides/CodeSubmissionPolicy](https://neurips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

• The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

• At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

• Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

Answer: [Yes] .

Justification: Appendix G reports the synthetic construction, initialization, tuning procedure, selected settings, and language-model training and merging configurations.

Guidelines:

• The answer [NA] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes] .

Justification: The synthetic experiment reports means and one standard error over ten runs. Appendix G.1 defines the standard error, and Appendix G.2 identifies the language-model results as a fixed-configuration comparison.

Guidelines:

• The answer [NA] means that the paper does not include experiments.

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

Answer: [No] .

Justification: Appendix G gives query budgets, identifies the synthetic implementation as Python/NumPy on CPU, and reports an NVIDIA RTX 4090 with approximately 24 GB memory for language-model merging. It does not report complete execution times or total exploratory compute.

Guidelines:

• The answer [NA] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes] .

Justification: The work combines optimization theory with synthetic experiments and offline language-model merging using existing datasets. It involves no new human-subject data collection or model deployment.

Guidelines:

• The answer [NA] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No] , they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [NA] .

Guidelines:

• The answer [NA] means that there is no societal impact of the work performed.

• If the authors answer [NA] or [No] , they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [NA] .

Justification: The paper does not release a high-risk generative model, scraped media dataset, or other asset with a high risk for misuse.

Guidelines:

• The answer [NA] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes] .

Justification: Appendix G.2 reports the model and dataset licenses, and the paper cites the model, datasets, and original financial NER source.

Guidelines:

• The answer [NA] means that the paper does not use existing assets.

• The authors should cite the original paper that produced the code package or dataset.

• The authors should state which version of the asset is used and, if possible, include a URL.

• The name of the license (e.g., CC-BY 4.0) should be included for each asset.

• For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.

• If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, paperswithcode.com/datasets has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.

• For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.

• If this information is not available online, the authors are encouraged to reach out to the asset’s creators.

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [No] .

Justification: The paper does not provide a distributable experiment-code package or its release documentation.

Guidelines:

• The answer [NA] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [NA] .

Justification: The paper does not involve crowdsourcing or new research with human subjects.

Guidelines:

• The answer [NA] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [NA] .

Justification: The paper does not involve crowdsourcing or new human-subject experiments, and therefore no IRB approval is applicable.

## Guidelines:

• The answer [NA] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [Yes] .

Justification: LLMs assisted with revisions of the finite-iteration bounds and commondescent interpretation, and with manuscript editing and consistency checks.

## Guidelines:

• The answer [NA] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.