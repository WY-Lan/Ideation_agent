# Energy-Tweedie: Score meets Score, Energy meets Energy

**Andrej Leban** Department of Statistics, University of Michigan, Ann Arbor, MI, United States leban@umich.edu

## Abstract

Denoising and score estimation are classically linked through Tweedie’s formula, which relates the posterior mean under Gaussian noise to the Stein score of the noisy marginal. In this work, we extend this perspective beyond Gaussian noise to a broad class of Gibbs (energy-based) noise distributions, with the generalized Gaussian family as an example. We derive the Energy-Tweedie identity: when the denoising posterior is viewed through the lens of scoring rules, the path derivative of a kernel scoring rule defined by the noise potential recovers the Stein score of the noisy marginal. Thus, the familiar correspondence between Gaussian noise, posterior means, squared loss, and Tweedie’s formula is lifted to a distributional correspondence between Gibbs noise distributions, full posterior laws, kernel scoring rules, and the Energy-Tweedie identity, which gives a Tweedie-style relation for each noise potential. Among its consequences, this identity gives a posterior-samples-to-score route to score estimation, yields a principled criterion for estimating unknown noise parameters, and enables diffusion-style sampling along user-chosen paths through the noise-parameter space, supplying the score-based perspective on recent generative methods trained with scoring rules.<sup>1</sup>

## 1 Introduction

Denoising, empirical Bayes, and score-based generative modeling are classically tied together by Tweedie’s formula. Under additive Gaussian noise $Y = X + \epsilon$ , the posterior mean $\mathbb { E } [ X \mid Y = { \dot { y } } ]$ is the MSE-optimal denoiser and its residual determines the Stein score $s _ { m } ( y ) = \nabla _ { y } \widetilde { \operatorname { l o g } m } ( y )$ of the noisy marginal. This correspondence is one reason Gaussian denoising occupies such a central position in score-based diffusion. Once the noise is non-Gaussian, however, the posterior mean is typically no longer the natural object exposed by the score. Our main result, the Energy-Tweedie identity, connects the score of the noisy marginal to the path derivative of a scoring rule determined by the noise potential (such as the energy score), and evaluated at the denoising posterior.<sup>2</sup> The familiar correspondence between Gaussian noise, posterior means, squared loss, and Tweedie’s formula is thus lifted to a correspondence between Gibbs noise, full posterior laws, kernel scoring rules, and the Energy-Tweedie identity, as established in Theorem 4.1. Cor. 4.3 provides a summary of the correspondence using the contrast between the Gaussian and generalized Gaussian cases. The main contributions of this work are thus:

• **A general identity.** The Energy-Tweedie identity provides the noisy-marginal score for any normalizable Gibbs noise distribution (Thm. 4.1), establishing a connection between the former and scoring rules.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">1 Code repository: [https://github.com/andleb/et](https://github.com/andleb/et).2 Somewhat coincidentally, we thus connect two pairs of previously-unrelated homonyms: both energy and score have double meanings.</span></small>

• **A posterior-samples-to-score route.** Any sufficiently accurate sampler of the denoising posterior becomes a score estimator.

• **Noise-parameter estimation.** We propose an M-estimation method recovering all the unknown noise parameters of any Gibbs noise distribution from noisy data, with theoretical guarantees for the generalized Gaussian case.

• **Diffusion along noise-parameter paths.** We show how posterior models can be used inside traditional score-based samplers beyond Gaussian noising, with the path through the noise parameters a design variable chosen freely at sampling time.

## 2 Background

## 2.1 Denoising, Tweedie’s Formula, and Score Matching

We denote the clean data as $X \sim p$ and the noise, independent of X, as $\epsilon \sim q ,$ where q comes from a location-equivariant family. Let the noisy data be $Y = X + \epsilon$ , with $X , \epsilon , Y   \in   \mathbb { R } ^ { d }$ . The noisy marginal is then:

$$
m ( y ) \; = \; ( p * q ) ( y ) \; = \; \int p ( x ) \thinspace q ( y - x ) \thinspace d x ,\tag{1}
$$

where $\text{" } \text{ * }  \text{" }$ denotes the convolution operation. The Stein score of the noisy marginal is then defined as:

$$
s _ { m } ( y ) \; = \; \nabla _ { y } \log m ( y ) .\tag{2}
$$

A well-known result for $s _ { m }$ is Fisher’s formula [5; 21]. In our case, we will be plugging in $y -$ the “noisy” ambient variable — instead of the parameter θ; that is, switching from the Fisher to the Stein score. The result when using additive noise q is:

$$
s _ { m } ( y ) = \int _ { \mathcal { X } } \nabla _ { y ^ { \prime } } \operatorname { l o g } q ( y ^ { \prime } - x ) | _ { y ^ { \prime } = y } \: p ( x \mid Y = y ) \: d x ,\tag{3}
$$

or equivalently:

$$
s _ { m } ( y ) = \mathbb { E } _ { X \sim P ( \cdot | Y = y ) } \left[ \nabla _ { y } \operatorname { l o g } q ( y - X ) \right] .\tag{4}
$$

Eq. 4 can be seen as a “generalized Tweedie” formula. Setting $q   =   \mathcal { N } ( 0 , \Sigma )$ , we arrive at the “standard” Tweedie’s formula [10; 29]:

$$
\mathbb { E } [ X \mid Y = y ]   =   y + \Sigma   s _ { m } ( y )\tag{5}
$$

The derivation and more details can be found in App. A.1.1.

## 2.2 Scoring Rules and the Energy Score

Scoring rules were introduced as a measure for the evaluation of probabilistic forecasts: thus, they take in the predictive distribution and the value (taken to be from the ground truth distribution) that materializes, outputting a single value — the score [11; 12; 27]. For a general kernel $\rho ( x , y )$ , the kernel score is defined as:

$$
S _ { \rho } ( P , y ) = \mathbb { E } _ { Y \sim P } [ \rho ( Y , y ) ] - \frac { 1 } { 2 } \mathbb { E } _ { Y , Y ^ { \prime } \stackrel { \mathsf { i i d } } { \sim } P } [ \rho ( Y , Y ^ { \prime } ) ] ,\tag{6}
$$

where P is the predictive distribution, and y is a sample from the true distribution. We have **adopted a negative sign** before the scoring rule in order to match the usual objective minimization convention in machine learning. The first term measures the distance between the forecast and the observations and would be minimized by a collapsed point forecast. The second term rewards admitting uncertainty; together, the two terms make honest reporting optimal in expectation. In this convention, a scoring rule is said to be proper if

$$
\mathbb { E } _ { y \sim Q } [ S _ { \rho } ( P , y ) ] \geq \mathbb { E } _ { y \sim Q } [ S _ { \rho } ( Q , y ) ] .
$$

It is said to be strictly proper if we have the equality above iff $P \equiv Q$ — the expected scoring rule is minimized uniquely by the ground truth distribution. A common example is the energy score, introduced in Gneiting and Raftery [12],

$$
\operatorname { E S } _ { \beta } ( P , y ) = \mathbb { E } _ { Y \sim P } \left[ \| Y - y \| _ { 2 } ^ { \beta } \right] - \textstyle \frac { 1 } { 2 } \operatorname { \mathbb { E } } _ { Y , Y ^ { \prime } \stackrel { \sf i n d } { \sim } P } \left[ \| Y - Y ^ { \prime } \| _ { 2 } ^ { \beta } \right] ,\tag{7}
$$

where $\beta > 0 ,$ , and $\rho ( x , y ) = \| x - y \| _ { 2 } ^ { \beta }$ is the kernel in this case. While existing work has covered $\| \cdot \| _ { \alpha }$ with α a scalar, we will be focusing on the Mahalanobis distance (for some $\Sigma \succ 0 )$ :

$$
\rho _ { \Sigma ^ { - 1 } } ( x , y ) = \| x - y \| _ { \Sigma ^ { - 1 } } = \sqrt { ( x - y ) ^ { \top } \Sigma ^ { - 1 } ( x - y ) } .\tag{8}
$$

and the $\beta .$ -th power of the corresponding norm $\| \cdot \| _ { \Sigma ^ { - } }$ <sup>−1</sup> in our examples. The corresponding (negative) scoring rule is:

$$
\operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } ( P , y ) \: = \: \mathbb { E } _ { Y \sim P } \left[ \| Y - y \| _ { \Sigma ^ { - 1 } } ^ { \beta } \right] - { \textstyle \frac { 1 } { 2 } } \mathbb { E } _ { Y , Y ^ { \prime } \stackrel { \mathsf { i d } } { \sim } P } \left[ \left\| Y - Y ^ { \prime } \right\| _ { \Sigma ^ { - 1 } } ^ { \beta } \right]\tag{9}
$$

## 3 Tweedie-Like Formula for Gibbs Noise

We start this section by further specifying the family of q we will be considering from now on:

## Definition 3.1 (Noise potential and the Gibbs distribution)

Let $\mathcal { E } : \mathbb { R } ^ { d } \rightarrow \dot { [ 0 , \infty ) }$ be a measurable and symmetric noise potential with $\mathcal { E } ( 0 ) = 0 .$ . The matched Gibbs distribution is defined as:

$$
q _ { \mathcal { E } , c } ( u ) = \frac { 1 } { Z _ { \mathcal { E } } ( c ) } e ^ { - c \mathcal { E } ( u ) } ,\tag{10}
$$

where c is the scale parameter and

$$
Z _ { \mathcal { E } } ( c ) = \int _ { \mathbb { R } ^ { d } } e ^ { - c \mathop { \mathcal { E } } ( u ) } \mathop { } \mathopen { } d u .\tag{11}
$$

is the normalizing constant, which we require to be finite. Thus, the admissible scales form the set:

$$
\Lambda _ { \mathcal { E } } = \big \{ c > 0 : \; Z _ { \mathcal { E } } ( c ) < \infty \big \} .\tag{12}
$$

That is, we (only) require normalizability.

The density is thus part of the broader location-equivariant family. Note that the potential E itself can include further parameters, hence the distribution is parameterized by $( \mathcal { E } , c )$ , where the former is to be understood as a particular choice of the functional form. In machine learning, this distributional form is a version of what is commonly known as an energy model [24]. We get for the score of the noising kernel:

$$
\nabla _ { y } \log q _ { \mathcal { E } , c } ( y - X ) = - c   \nabla _ { y } \mathcal { E } ( y - X )\tag{13}
$$

We will be plugging this into Eq. 4, and adopting the “path derivative” notation from Variational Inference literature [30]: let $\nabla ^ { \mathrm { P \vec { D } } }$ denote a “fixed-measure” gradient — taking the gradient of the function, but not the measure, exactly as the operation is performed in Eq. 3:

$$
\nabla _ { y } ^ { \operatorname { P D } } \mathbb { E } _ { X \sim P ( \cdot \mid Y = y ) } [ f ( y , X ) ] \stackrel { \Delta } { = } \int _ { \mathcal { X } } \nabla _ { y ^ { \prime } } f ( y ^ { \prime } , x ) | _ { y ^ { \prime } = y } \: p ( x \mid Y = y ) \: d x .\tag{14}
$$

Another terminology (stemming from the implementation) is the stop-gradient (sg) operation applied to the distribution; namely:

$$
\nabla _ { y } ^ { \operatorname { P D } } \mathbb { E } _ { X \sim P ( \cdot | Y = y ) } [ f ( y , X ) ] = \mathbb { E } _ { X \sim P ( \cdot | Y = y ) } \left[ \nabla _ { y } f ( y , \operatorname { s g } ( X ) ) \right] .
$$

We then arrive at the following Tweedie-like formula for Gibbs noise:

## Proposition 3.2 (Tweedie-Like Formula for Gibbs Noise)

For Gibbs noise distributions under the following assumptions:

$( A I )   c \in \Lambda _ { \mathcal { E } } ;$

• (A2) the generalized Tweedie formula $( E q .$ 4) holds at y for $q _ { \mathcal { E } , c } ;$

• (A3) E is differentiable outside a Lebesgue-null set N with $P((y - X) \in N \mid Y = y) = 0;$

$\bullet ( A { \mathcal { A } } )   \mathbb { E } \big [ \| \nabla { \mathcal { E } } ( y - X ) \| \mid Y = y \big ] < \infty .$

$E q .$ 4 becomes:

$$
\boxed { s _ { m } ( y ) = \mathbb { E } _ { X } \left[ - c \operatorname { \nabla } _ { y } \mathcal { E } ( y - X ) \mid Y = y \right] = - c \operatorname { \nabla } _ { y } ^ { \operatorname { P D } } \mathbb { E } _ { X } \left[ \mathcal { E } ( y - X ) \mid Y = y \right] }\tag{15}
$$

A short proof can be found in App. A.2.1. In words, the score at y coincides with the negative path-gradient (w.r.t. y) of the expected (w.r.t. the posterior) potential centered around the same y. In the case of the exponential family of distributions, Efron [10] has derived related Tweedie’s formulas for the first two moments. We would like to note that a Gibbs distribution is not necessarily an exponential family distribution when viewed as a family in the location parameter x; this result thus provides Tweedie identities beyond [10]. Some examples follow below.

## 3.1 Examples

Three familiar special cases illustrate which summary of the denoising posterior the score encodes; derivations are deferred to App. A.2.2. For Gaussian noise, $\mathcal { E } ( u ) = \widehat { \| u \| _ { \Sigma } ^ { 2 } } ,$ , with $c = { \frac { 1 } { 2 } }$ constant, and Eq. 15 recovers the ordinary Tweedie residual:

$$
s _ { m } ( y ) = \Sigma ^ { - 1 } \left( \mathbb { E } [ X \mid Y = y ] - y \right) .
$$

The score therefore points toward the posterior mean in $\Sigma ^ { - 1 }$ geometry. For multivariate Laplace noise, $q ( u )   \propto   \exp ( - \lambda \| u \| _ { \Sigma ^ { - 1 } } )$ , hence $\mathcal { E } ( u )   =   \| u \| _ { \Sigma ^ { - 1 } }$ and $c = \lambda$ , and the score averages only directions from y to posterior samples:

$$
s _ { m } ( y ) = - \lambda   \mathbb { E } \bigg [ \frac { \Sigma ^ { - 1 } ( y - X ) } { \| y - X \| _ { \Sigma ^ { - 1 } } }   \bigg |   Y = y \bigg ]   .
$$

This replaces the Gaussian’s mean-seeking behavior with a more robust, approximately medianseeking behavior, pointing toward the posterior geometric median in the same metric.

**Generalized Gaussian** We use the parameterization:

$$
q ( u ) \; \propto \; \exp \Big ( - \frac { \lambda } { \beta } \: \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta } \Big ) ,\tag{16}
$$

for $\beta , \lambda   >   0$ , which relates to the common scale parameter α via $\alpha   =   ( \beta / \lambda ) ^ { 1 / \beta }$ [48]. Thus $\mathcal { E } ( u ) = \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta }$ and $\begin{array} { r } { c = \frac { \lambda } { \beta } } \end{array}$ . The normalizing constant is finite for all $c > 0 ,$ so $\Lambda _ { \mathcal { E } } = ( 0 , \infty )$ . This is a location family, but not generally an exponential family distribution in the denoising setting with unknown location parameter x; the Gaussian case is recovered at $\left( \beta = 2 , \lambda = 1 \right)$ .

## Lemma 3.3

Inheriting the assumptions of Prop. 3.2, generalized Gaussian noise has score

$$
s _ { m } ( y ) = - \lambda \: \Sigma ^ { - 1 } \: \mathbb { E } \left[ \| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } \: ( y - X ) \mid Y = y \right] .\tag{17}
$$

A short proof and the verification of the assumptions can be found in App. A.2.3. The factor $\| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 }$ controls which posterior samples dominate: $1 < \beta < 2$ values trade off local (Laplacelike) robustness against distance-sensitive (Gaussian-like) residual weighting. This generalized Gaussian family will be used in the practical examples.

## 4 The Energy-Tweedie Identity

Define the discrepancy induced by the noise potential E as:

$$
\rho ( x , y ) = \mathcal { E } ( y - x ) .\tag{18}
$$

As the noise potential is symmetric with $\mathcal { E } ( 0 ) = 0 ,$ we have $\rho ( x , y ) = \rho ( y , x )$ and $\rho ( x , x ) = 0$ . Next, the path-derivative of the associated kernel score (Eq. 6) is:

$$
\textstyle \nabla _ { y } ^ { \operatorname { P D } } S _ { \rho } ( P , y ) \: = \: \nabla _ { y } ^ { \operatorname { P D } } \left( \mathbb { E } _ { X \sim P } [ \mathcal { E } ( y - X ) ] - \frac { 1 } { 2 } \mathbb { E } _ { X , X ^ { \prime } \stackrel { \operatorname { d i v } } { \sim } P } [ \mathcal { E } ( X ^ { \prime } - X ) ] \right) \: = \: \mathbb { E } _ { X \sim P } [ \nabla _ { y } \mathcal { E } ( y - X ) ] .\tag{19}
$$

We are interested in what this scoring rule tells us in the denoising context: i.e., adopt P to be the denoising posterior $P = P ( X \mid Y { \stackrel { \circ } { = } } y )$ and examine the path-gradient above when the latter is supplied with a noisy sample y. We obtain after comparison with Prop. 3.2:

## Theorem 4.1 (The Energy-Tweedie Identity)

For data $X   \sim   p$ noised with Gibbs noise (Eq. 10) with the noise potential $\mathcal { E } ,$ the associated discrepancy ρ and the scale parameter $c _ { \flat }$ assume at a noisy data sample y a finite ρ-moment: $\mathbb { E } _ { X , X ^ { \prime } \stackrel { \mathrm { i i d } } { \sim } P ( X | Y = y ) } \left[ \rho ( X , X ^ { \prime } ) \right] < \infty$ . Under the assumptions of Prop. 3.2, the Energy-Tweedie identity then links the Stein score of the noisy marginal to the (path-derivative) gradient of the induced kernel score at the denoising posterior:

$$
\boxed { s _ { m } ( y ) \; = \; - c   \nabla _ { y } ^ { \mathrm { P D } }   S _ { \rho } ( P ( X \mid Y = y ) ,   y ) . }\tag{20}
$$

In other words, the Stein score of the noisy marginal corresponds to the path-gradient of a matched kernel score induced by the noise potential with respect to the true posterior. We thus obtain a family of Tweedie-style relations, determined by the noise potential E.

On propriety: the Energy-Tweedie identity (Eq. 20) is algebraic and does not depend on the propriety of the matched scoring rule $S _ { \rho }$ . If one were, however, to plug in an estimator $\hat { P _ { \theta } ( X \mid Y ) }$ , it would be preferable for it to be trained via a strictly proper scoring rule; it being $S _ { \rho }$ is unnecessary, though. The following proposition shows that propriety is determined by the induced discrepancy $\rho$ and hence the noise potential E alone.

## Proposition 4.2 (Propriety of the Matched Kernel Score)

Independently $o f ( A I ) – ( A 4 )$ in Prop. 3.2, for the induced $S _ { \rho }$ in Thm. 4.1 and distributions with finite ρ-moment $\mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \mathit { i i d } } { \sim } P } [ \rho ( Z , Z ^ { \prime } ) ] <$ ∞:

1) $S _ { \rho }$ is proper iff ρ is a conditionally negative definite (CND) kernel:

ρ is symmetric, with $\textstyle \sum _ { i = 1 } ^ { n } \sum _ { j = 1 } ^ { n } a _ { i } a _ { j }   \rho ( z _ { i } , z _ { j } ) \leq 0 \mathit { f o r \; a l l } \; r$ n, all $z _ { 1 } , \ldots , z _ { n } \in \mathbb { R } ^ { d } ,$ , and all $a _ { 1 } , \ldots , a _ { n } \in \mathbb { R }$ such that $\textstyle \sum _ { i } a _ { i } = 0 ;$

2) $S _ { \rho }$ is strictly proper iff ρ has strong negative type: the generalized energy distance

$$
D _ { \rho } ( P , Q ) = 2 \mathop { \mathbb { E } _ { Z \sim P , W \sim Q } } [ \rho ( Z , W ) ] - \mathop { \mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \mathcal { W } } { \sim } P } } [ \rho ( Z , Z ^ { \prime } ) ] - \mathop { \mathbb { E } _ { W , W ^ { \prime } \stackrel { \mathcal { W } } { \sim } Q } } [ \rho ( W , W ^ { \prime } ) ]
$$

vanishes only at $P = Q .$

If either holds, the finite ρ-moment condition of Thm. 4.1 is automatically satisfied at the denoising posterior.

The proof is given in App. A.3.1.

**Corollary 4.3 (The (generalized) Gaussian case)**

For the generalized Gaussian: $\mathcal { E } ( u )   =   \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta }$ and $c   =   \lambda / \beta ,$ , the matched kernel score is the Mahalanobis energy score $( E q . ~ 9 ) { : } ~ S _ { \rho } ~ { = } ~ \bar { \mathrm { E S } _ { \Sigma ^ { - 1 } , \beta } } . ~ \mathrm { E S } _ { \Sigma ^ { - 1 } , \beta }$ is proper for $\beta \in ( 0 , 2 ]$ and strictly proper for $\beta \in ( 0 , \widehat { 2 } )$ . In this case, the Energy-Tweedie identity (Eq. 20) becomes:

$$
s _ { m } ( y ) = - \frac { \lambda } { \beta } \operatorname { \nabla } _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } ( P ( X \mid Y = y ) , \thinspace y ) \: = \: - \lambda \operatorname { \Sigma } ^ { - 1 } \mathbb { E } \left[ \| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } \left( y - X \right) \mid Y = y \right] .\tag{21}
$$

As is expected, we recover the $\text{" }classical  \text{" }$ relations in the ordinary Gaussian case $\beta = 2 , \lambda = 1 ;$ $D _ { \rho } ( P , \dot { Q ) } { = } 2 \left\| \mathbb { E } _ { Z \sim P } [ Z ] - \mathbb { E } _ { W \sim Q } [ W ] \right\| _ { \Sigma } ^ { 2 }$ <sup>−1</sup> vanishes as soon as the means agree. As the rule is no longer strictly proper, it pins down only the posterior mean. We summarize the correspondence below:

| Object | Generalized | Gaussian |
| --- | --- | --- |
| Noise distribu- | ∝ exp(-βλ∥u∥βΣ-1) | ∝ exp(-12u⊤Σ-1u) |
| tion |  |  |
| Objective | ES<sub>Σ</sub>-1,β(P(X \| Y = y),x) | ∥E[X \| Y = y] - x∥2Σ-1 |
| Posterior | P(X \| Y = y) | E[X \| Y = y] |
| object |  |  |
| Score identity | -βλ∇PyDESΣ-1,β(P(X \| Y = y),y) | Σ<sup>-1</sup>(E[X \| Y = y] - y) |

Proofs of the propriety of $\mathrm { E S } _ { \Sigma ^ { - 1 } , \beta }$ and the $\beta = 2$ collapse can be found in $\mathrm { A p p . ~ A . } 3 . 2$ . For $\beta = 1$ and $\Sigma = I _ { d }$ we obtain a correspondence between isotropic Laplace noise and the ordinary energy score: $s_{m}(\hat{y}) = - \lambda \nabla_{y}^{\mathrm{PD}} \mathrm{ES} \big( \hat{P(X \mid Y = y)}, y \big)$ . In the Gaussian case $\beta = 2 , \lambda = 1$ , plugging in an estimator trained with a merely proper $( \beta = 2 )$ energy score suffices; one example is the denoising diffusion model trained via score matching. Thm. 4.1 also has a geometric reading, which we develop in App. A.7 for the generalized Gaussian case: in the Riemannian geometry induced by $\Sigma ^ { - 1 }$ , the noisy score is related to the path-derivative of the posterior mean $\beta .$ -energy.

## Corollary 4.4 (The Student-t case)

Take $\mathcal { E } ( \vec { u } )   =   \log \bigl ( 1 + \| u \| _ { \Sigma ^ { - 1 } } ^ { 2 } \bigr )$ with $c   \in   \Lambda _ { \mathcal { E } }   =   ( d / 2 , \infty )$ . Then $q _ { \mathcal { E } , c }$ can be identified with the multivariate Student-t distribution by choosing the degrees of freedom $\nu = 2 c - d$ and the scale matrix $\Sigma / \nu ,$ and the identity (Eq. 20) holds for every data distribution p:

$$
s _ { m } ( y ) \; = \; - \mathop { { c } } \nabla _ { y } ^ { \operatorname { P D } } S _ { \rho } \big ( P ( X \mid Y = y ) , \thinspace y \big ) \; = \; - \mathop { { 2 c } } \Sigma ^ { - 1 } \mathop { { } \mathbb { E } } _ { X \sim P ( \cdot \mid Y = y ) } \biggl [ \frac { y - X } { 1 + \| y - X \| _ { \Sigma ^ { - 1 } } ^ { 2 } } \biggr ] \mathop { } .
$$

(22)

The induced $S _ { \rho }$ is strictly proper relative to the class of probability measures $P o n \mathbb { R } ^ { d }$ with $\mathbb { E } _ { Z \sim P } [ \operatorname { l o g } ( 1 + \dot { \| Z \| _ { \Sigma ^ { - 1 } } ^ { 2 } } ) ] < \infty$

Proofs can be found in App. A.3.2. The Student-t case is an example where the theorem gives the score for a heavy-tailed noise distribution even $i f$ its mean is undefined, with a strictly proper scoring rule.

## 5 Applications and Empirical Consequences

In this section, we will focus on the generalized Gaussian noise case (Cor. 4.3) for the concrete examples, as it is a flexible family that includes many of the most common noise distributions, and the matched kernel score includes the energy score, perhaps the most commonly used multivariate scoring rule.

## 5.1 Score Estimation

Using Theorem 4.1 one can get a noisy score estimate at any noising distribution parameter by plugging in a well-specified trained posterior estimator $P _ { \theta } ( \cdot \mid { \dot { Y } } )$ . Using samples from a posterior model $X ^ { ( i ) }   \sim   P _ { \theta } ( X   \mid   Y   =   y )$ , the noisy score Monte Carlo approximation in the generalized Gaussian case (Cor. 4.3, with the conditional score from Lemma 3.3) is:

$$
\widehat { s } _ { m } ( y ) = - \lambda \; \Sigma ^ { - 1 } \; \frac { 1 } { N } \sum _ { i = 1 } ^ { N } \left( \| y - X ^ { ( i ) } \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } \: ( y - X ^ { ( i ) } ) \right)\tag{23}
$$

The bias-variance decomposition for this estimator is given in App. A.4.1. We wish to examine the clean score estimation aspect. Write $\Sigma = \varepsilon ^ { 2 } \Sigma _ { 0 }$ , and let $q _ { \varepsilon }$ be the corresponding generalized Gaussian noising density. Under suitable regularity conditions, made explicit in App. A.4.3, the noisy score converges to the clean data score as $\varepsilon \downarrow 0 ;$

$$
s _ { m _ { \varepsilon } } ( y ) = \nabla _ { y } \operatorname { l o g } ( p * q _ { \varepsilon } ) ( y ) \longrightarrow \nabla _ { y } \operatorname { l o g } p ( y ) .\tag{24}
$$

This approach can be viewed as a distinct route to score estimation: score estimation from the posterior, joining direct score estimation in the line of Hyvärinen [15] and denoising score estimation in the line of Vincent [45]. While adjacent to the latter, it applies to any posterior model $P _ { \theta } ( X$ Y ) and does not prescribe the particular training objective. The Energy-Tweedie identity also allows denoising score estimation, which we denote Energy-Tweedie Denoising Score Matching (ET-DSM). Using Theorem 4.1, we learn a neural score field $s _ { \theta } ( y , \eta )$ from clean–noisy pairs $( X , Y )$ by minimizing

$$
\mathcal { L } _ { \operatorname { E T - D S M } } ( \theta ; \eta ) = \mathbb { E } _ { X \sim p , \: Y \sim q _ { \eta } ( \cdot | X ) } \left[ \left\| s _ { \theta } ( Y , \eta ) + c \: \nabla _ { Y } ^ { \operatorname { P D } } S _ { \rho } ( \delta _ { X } , Y ) \right\| _ { 2 } ^ { 2 } \right] .\tag{25}
$$

Here $\delta _ { X }$ is the point mass at $X ,$ and $\eta$ denotes the noise parameters for the chosen noise distribution. For generalized Gaussian noise, the regression target is given by Eq. 23 with $N = 1$ and $X ^ { ( 1 ) } = X$ . In practice, the clean score limit (Eq. 24) can be approximated by either (or both) (i) letting the estimator $P _ { \theta , \varepsilon }$ take ε as a parameter, and (ii) using numeric techniques such as Richardson extrapolation [28].<sup>3</sup>Namely, under sufficient regularity conditions, we can define:

$$
\hat { s } _ { \mathrm { R E } } ( y ) \triangleq \frac { \varepsilon _ { 2 } ^ { 2 } \hat { s } _ { \varepsilon _ { 1 } } ( y ) - \varepsilon _ { 1 } ^ { 2 } \hat { s } _ { \varepsilon _ { 2 } } ( y ) } { \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } }\tag{26}
$$

Then:

$$
\hat { s } _ { \operatorname { R E } } ( y ) = \nabla \operatorname { l o g } p ( y ) + \mathcal { O } ( \varepsilon ^ { 4 } ) + ( \operatorname { \mathsf { e s t i m a t i o n } } \operatorname { \mathsf { e r r o r } } ) .
$$

Further details and the derivation for the error order can be found in App. A.4.3. We examine this on the synthetic two-dimensional Eight-Gaussians ring distribution commonly used as an example benchmark in generative modeling [16]. Throughout the experiments presented in this section, the generalized Gaussian noise distribution is parameterized by the five-parameter tuple $\eta = \left( \beta , \lambda , \sigma , u , v \right)$ where $\Sigma   =   \sigma ^ { 2 } S ( u , v )$ , and $\sigma$ sets the noise magnitude. The noise shape ranges over symmetric positive-definite (SPD) matrices of the trace-normalized form

$$
S(u,v)=\begin{pmatrix}1+u&v\\v&1-u\end{pmatrix}.
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">3 Note: this works because q is in the symmetric location family.</span></small>

We compare the score estimates from the Energy-Tweedie posterior route with ET-DSM and Hyvärinen score matching in Table 1. We report magnitude and direction accuracy over five parameter sweeps, using an importance-sampled ground truth from 160,000 clean particles (App. A.4.2), reporting the NMSE (MSE over the mean squared ground-truth score norm) and the cosine similarity. While the direct estimators attain lower errors, the posterior route provides accurate scores; for the former, we verified near-optimal validation losses (App. Fig. 5), while the posterior might be slightly undertrained, so the comparison is conservative.

(a) Score NMSE ↓

| Estimator | β | λ | σ | u | v |
| --- | --- | --- | --- | --- | --- |
| ET posterior | 0.050±0.010 | 0.039±0.004 | 0.077±0.002 | 0.037±0.004 | 0.029±0.004 |
| ET-DSM | 0.019±0.003 | 0.014±0.000 | 0.017±0.001 | 0.018±0.001 | 0.015±0.003 |
| Hyvärinen | 0.027±0.002 | 0.022±0.003 | 0.023±0.001 | 0.025±0.002 | 0.023±0.003 |
| GT disagr. | 0.0003 | 0.0003 | 0.0092 | 0.0003 | 0.0003 |

(b) Score cosine ↑

<table><tr><td>Estimator</td><td>β</td><td>λ</td><td>σ</td><td>u</td><td>v</td></tr><tr><td>ET posterior</td><td>0.971</td><td>0.975</td><td>0.951</td><td>0.977</td><td>0.982</td></tr><tr><td rowspan="3">ET-DSM</td><td>±0.008</td><td>±0.000</td><td>±0.000</td><td>±0.004</td><td>±0.006</td></tr><tr><td>0.990</td><td>0.992</td><td>0.990</td><td>0.990</td><td>0.990</td></tr><tr><td>±0.000</td><td>±0.001</td><td>±0.003</td><td>±0.000</td><td>±0.002</td></tr><tr><td rowspan="2">Hyvärinen</td><td>0.987</td><td>0.989</td><td>0.987</td><td>0.987</td><td>0.987</td></tr><tr><td></td><td>±0.002 ±0.001 ±0.001 ±0.000 ±0.001</td><td></td><td></td><td></td></tr></table>

Table 1: Noisy-score accuracy across five parameter sweeps. Each cell is the mean over two models, sample std below. Range of parameters: $\beta   \in   [ 1 . 3 , \bar { 2 ] } ,   \lambda   \in   [ 1 , 2 . 5 ] ,   \sigma   \in   [ 0 . 1 , 0 . 7 5 ]$ , and $u , v \in [ - 0 . 6 , 0 . 6 ]$ . GT disagreement is the NMSE between ground-truth scores computed on separate halves of the clean particles.

Details, full comparisons and further results are presented in App. A.4.2.

## 5.2 Noise Parameter Estimation

Equation 20 also allows us to use the mismatch between the two sides as a loss to learn unknown parameters of the noising distribution:

$$
\mathbb { E } _ { y \sim m } \Big [ \Big \| \: \widehat { s } _ { m } ( y ) \: + c \operatorname { \nabla } _ { y } ^ { \operatorname { P D } } S _ { \rho } ( P ( X \mid Y = y ) , \: y ) \Big \| _ { 2 } ^ { 2 } \Big ] ,\tag{27}
$$

where $\widehat { s } _ { m }$ is another score estimator that does not require knowledge of the noise parameters, for example the original score-matching estimator in Hyvärinen [15] or sliced score matching in Song et al. [38]. Specializing again to the generalized Gaussian case, we obtain the objective:

$$
( \widehat { \beta } , \widehat { \lambda } , \widehat { \Sigma } ) \; \in \; \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \beta , \lambda , \Sigma } \; \mathbb { E } _ { y \sim m } \Big [ \Big \| \widehat { s } _ { m } ( y ) \; + \; \frac { \lambda } { \beta } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } \big ( P _ { \theta } ( \cdot \mid Y = y ) , y \big ) \Big \| _ { 2 } ^ { 2 } \Big ] .\tag{28}
$$

In equation 28, we encounter the well-studied scale invariance issue for elliptical distributions; specifically for the generalized Gaussian (Eq. 16), the following set of parameter choices leads to the same density:

$$
\{ ( \beta , c ^ { \beta / 2 }   \lambda , c   \Sigma ) \mid c \in \mathbb { R } ^ { + } \}
$$

After adopting a restriction — in our case trace normalization $\mathrm { T r } ( \Sigma ) = d \mathrm { ~  —  ~ }$ this orbit has a unique representative, and $\left( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } \right)$ is the unique trace-normalized optimizer. The formal identifiability statement is Thm. A.1 in Appendix A.5. Restricting the trace to the dimensionality of the space is a very common choice in similar settings [6]. The scalar scale λ admits a closed-form solution. Define:

$$
\textstyle G ( y ; \beta , \Sigma ) = - \frac { 1 } { \beta } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } \bigl ( P ( \cdot \mid Y = y ) , y \bigr ) = \Sigma ^ { - 1 } \mathbb { E } _ { X \sim P ( \cdot \mid Y = y ) } [ \| X { - } y \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } ( X { - } y ) ] .\tag{29}
$$

The unconstrained optimizer for λ in Eq. 28 at the population level is then given by:

$$
\lambda ^ { * } ( \beta , \Sigma ) = \frac { \mathbb { E } _ { Y \sim m } \left[ \langle s _ { m } ( Y ) , G ( Y ; \beta , \Sigma ) \rangle \right] } { \mathbb { E } _ { Y \sim m } \left[ \| G ( Y ; \beta , \Sigma ) \| _ { 2 } ^ { 2 } \right] } .\tag{30}
$$

The formal statement and Gaussian simplifications are given in Cor. A.3. We also show in Prop. A.2 that this noise-parameter estimator is consistent: under empirical $L _ { 2 }$ consistency of the auxiliary score estimator $\widehat { s } _ { m }$ and the Monte Carlo posterior field, approximate minimizers of the plug-in criterion converge to the normalized true parameter tuple $( \hat { \beta ^ { * } } , \lambda ^ { * } , \Sigma ^ { * } )$ . The implementation is summarized

in Alg. 1 in Appendix $\mathrm { A . } 5 \mathrm { : }$ parameterize a trace-normalized $\Sigma ,$ estimate $G$ from posterior samples, profile λ, and take gradient steps over the remaining parameters. We test this profiled estimator in the same full five-parameter setting $( \beta , \lambda , \sigma , u , v )$ as in Sec. 5.1. One joint fit over three known $\sigma \; \in \; \{ 0 . 2 5 , 0 . 4 5 , 0 . 7 5 \}$ levels estimates $( \beta , \lambda , u , v )$ . Here, we write $\tilde { \Sigma _ { j } } \: = \: \sigma _ { j } ^ { 2 } S$ and normalize $\operatorname { t r } ( S ) = d$ as $\sigma _ { j }$ are known factors. The results are presented in Table 2. For the score estimator, we use both an oracle importance-sampled and a learned Hyvärinen estimator, and likewise for the posterior, which is either importance-sampled or an Engression model. The first four rows isolate plug-in nuisance estimation within the correctly specified generalized family, while the final three isolate family misspecification while retaining oracle nuisance components.

| Fitted family | Score/ Posterior | $\widehat { \beta }$ | $\widehat { \lambda }$ | u |  | NMSE |
| --- | --- | --- | --- | --- | --- | --- |
| generalized | oracle/ oracle learned/ | $1 . 4 0 9 4 \pm 0 . 0 0 6 2$ | $1 . 7 8 1 4 \pm 0 . 0 0 4 1$ | $0 . 2 5 3 7 \pm 0 . 0 0 4 3$ | $0 . 3 5 0 5 \pm 0 . 0 0 3 7$ | $0 . 0 0 6 1 \pm 0 . 0 0 0 4$ |
| generalized | oracle oracle/ | $1 . 4 1 1 8 \pm 0 . 0 0 7 5$ | $1 . 7 7 3 3 \pm 0 . 0 1 4 5$ | $0 . 2 4 9 3 \pm 0 . 0 0 7 5$ | $0 . 3 5 1 2 \pm 0 . 0 0 5 9$ | $0 . 0 0 6 1 \pm 0 . 0 0 0 5$ |
| generalized | learned learned/ | $1 . 4 3 7 9 \pm 0 . 0 1 1 1$ | $1 . 7 9 5 2 \pm 0 . 0 0 9 8$ | $0 . 2 5 5 7 \pm 0 . 0 0 3 6$ | $0 . 3 4 6 3 \pm 0 . 0 0 5 6$ | $0 . 0 1 4 5 \pm 0 . 0 0 1 8$ |
| generalized forced Gaussian | learned oracle/ | $1 . 4 3 9 8 \pm 0 . 0 1 2 0$ | $1 . 7 8 7 5 \pm 0 . 0 1 5 0$ | $0 . 2 5 1 2 \pm 0 . 0 0 6 1$ | $0 . 3 4 7 2 \pm 0 . 0 0 6 6$ | $0 . 0 1 4 6 \pm 0 . 0 0 1 7$ |
| anisotropic forced isotropic | oracle oracle/ | ≡2 | $1 . 4 6 9 7 \pm 0 . 0 2 1 0$ | $0 . 2 5 8 8 \pm 0 . 0 0 8 7$ | $0 . 3 4 6 6 \pm 0 . 0 0 4 3$ | $0 . 0 3 4 2 \pm 0 . 0 0 1 6$ |
| generalized forced isotropic | oracle oracle/ | $1 . 1 2 0 6 \pm 0 . 0 2 4 0$ | $1 . 8 0 7 8 \pm 0 . 0 1 5 4$ | ≡ 0 | ≡ 0 | $0 . 1 3 2 4 \pm 0 . 0 0 2 5$ |
| Gaussian | oracle | ≡2 | $1 . 3 6 5 0 \pm 0 . 0 3 3 2$ | ≡ 0 | ≡ 0 | $0 . 2 0 8 1 \pm 0 . 0 0 1 9$ |

Table 2: Full-SPD noise-parameter estimation. Ground truth: $\begin{array} { r l } { \left( \beta ^ { * } , \lambda ^ { * } , u ^ { * } , v ^ { * } \right) } & { { } = } \end{array}$ $( 1 . 4 , 1 . 8 , 0 . 2 5 , 0 . 3 5 )$ Estimated parameters and held-out score NMSE for the generalized family and three misspecified alternatives. NMSE is computed against the oracle noisy score, pooled over the three σ levels. Standard deviations are over the five data replicates for the oracle posterior, and over the fifteen fits (3 trained posterior models × 5 replicates) when it is learned.

The fully learned generalized fit performs better than every misspecified fit even though the latter use oracle scores and posteriors: their error ranges from 2.3 to 14.2 times the fully learned generalized one. Forcing Gaussianity compensates for the imposed light tails by shifting $\widehat { \lambda }$ down, while imposing isotropy drags $\widehat { \beta }$ down to 1.12, imitating the missing anisotropy with heavier tails. What provides accuracy is thus being able to fit the correct noise family, enabled by our approach, which “survives” plugging in an auxiliary score estimator almost untouched. Tail weight and anisotropic geometry are common in real noise, yet methods for estimating unknown noise parameters typically estimate only the scalar noise scale, fixing an isotropic Gaussian or a similar exponential-family model [17]. Such methods operate within the isotropic Gaussian case of Table 2; here that is fitted with oracle values against an M-estimation parameter, so no estimator confined to that class is likely to do better. The complete 16-row comparison in App. A.5 shows that the same family ordering persists across all four source combinations, confirming that the misspecification is due to the noise family restriction.

## 5.3 Energy-Tweedie Diffusion

One can use Thm. 4.1 to sample from $p ( x )$ in a diffusion-like approach by using a time-parameterized model $P _ { \theta } ( X \mid Y , t )$ . Specializing again to the generalized Gaussian case, the construction is:

**Noise-parameter path.** Choose $t \mapsto ( \beta _ { t } , \lambda _ { t } , \Sigma _ { t } ) , \mathit { } t \in [ 0 , 1 ]$ , and pass t (or the corresponding noise parameters) as conditioning information.

**Train.** Fit $P _ { \theta } ( \cdot \mid Y , t )$ with a proper scoring rule, for example the matched non-Euclidean energy score in Eq. 31.

**Sample.** Draw $X ^ { ( i ) } \sim P _ { \theta } ( \cdot \mid Y = y _ { k } , t _ { k } )$ and use the Monte Carlo Energy-Tweedie score in Eq. 32 inside annealed Langevin or another score-based sampler.

The matched training objective is

$$
\operatorname* { m i n } _ { \theta } \: \mathbb { E } _ { t \sim \operatorname { U n i f } ( [ 0 , 1 ] ) } \: \mathbb { E } _ { x \sim p } \: \mathbb { E } _ { y \mid x , t } \Big [ \operatorname { E S } _ { \Sigma _ { t } ^ { - 1 } , \beta _ { t } } \bigl ( P _ { \theta } ( \cdot \mid Y = y , t ) , \thinspace x \bigr ) \Big ] ,\tag{31}
$$

where $y = x + \epsilon _ { t } , \; \epsilon _ { t } \sim q _ { \beta _ { t } , \lambda _ { t } , \Sigma _ { t } }$ . At reverse step k, the Energy-Tweedie score estimate is

$$
\widehat { s } _ { t _ { k } } ( y _ { k } ) = - \frac { \lambda _ { t _ { k } } } { \beta _ { t _ { k } } } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma _ { t _ { k } } ^ { - 1 } , \beta _ { t _ { k } } } \bigl ( P _ { \theta } ( \cdot \mid y _ { k } , t _ { k } ) , y _ { k } \bigr ) \approx - \frac { \lambda _ { t _ { k } } } { N } \Sigma _ { t _ { k } } ^ { - 1 } \sum _ { i = 1 } ^ { N } \| y _ { k } { - } X ^ { ( i ) } \| _ { \Sigma _ { t _ { k } } ^ { - 1 } } ^ { \beta _ { t _ { k } } - 2 } ( y _ { k } { - } X ^ { ( i ) } ) .\tag{32}
$$

Note that it is not strictly necessary that the estimator $P _ { \theta } ( \cdot \mid Y , t )$ was trained under the induced scoring rule — any form of distributional matching would suffice. However, it must have been trained over the range of $\dot { ( \beta _ { t } , \lambda _ { t } , \Sigma _ { t } ) }$ it is expected to see at sampling time. Despite this, matching the energy score to the noise-parameter path at training might prove useful: for example, when $\overline { { \beta } } \approx 1 ,$ the energy score will encourage robustness to extreme values, which are likely to come up at that step due to the noising distribution. Subsequent to the preprint versions of this work, Martorella et al. [22] modify the energy-score parameters of a scoring-rule diffusion model along the diffusion schedule while keeping isotropic Gaussian noise, and report improved few-step generation at ImageNet scale, in particular when only $\beta _ { t }$ varies. Plugging the Energy-Tweedie score into an annealed Langevin sampler thus yields a diffusion-style procedure over a noise-parameter path. In the isotropic Gaussian case, this can be viewed through the usual reverse-SDE interpretation from “ordinary diffusion” [39] as the Energy-Tweedie identity (Eq. 21) simplifies to the Tweedie identity; in the general case, it should be viewed as score-based MCMC over a sequence of intermediate targets as was the original perspective in NCSN/SMLD [37]. The use of scoring rules for diffusion-like generative modeling has been explored in Reverse Markov Learning [36] and Distributional Diffusion Models with Scoring Rules [8]. In contrast to the procedure above, neither runs a score-based generation procedure; RML uses ancestral sampling and is thus roughly analogous to DDPM, while De Bortoli et al. [8] employ an approach analogous to DDIM using the learned full posterior $p ( x _ { 0 } \mid x _ { t } )$ Our proposed approach thus provides the missing score-based perspective analogous to NCSN/SMLD.

We reuse the Eight-Gaussians posterior model of Sec. 5.1 and train a corresponding one on MNIST [20], both conditioned on $\eta   =   \left( \beta , \lambda , \sigma , u , v \right)$ . Through Eq. 32, each model supplies the Energy-Tweedie score anywhere in the noise-parameter space, and hence along an arbitrary noise-parameter path $t \mapsto ( \beta _ { t } , \lambda _ { t } , \Sigma _ { t } )$ instead of a single scalar noise schedule. Figure 1 displays the learned score field for the Eight-Gaussians data as each parameter is varied in turn; in particular, the mean-seeking Gaussian field $( \beta = 2 )$ concentrates mass toward the ring, while for $\bar { \beta } < 2$ the field tends toward the geometric-median regime and targets the mixture centers directly, as discussed in Sec. 3.1. The displayed base parameter combination is $\left( \beta , \lambda , \rho , u , v \right) = \left( 1 . 4 , 1 . 8 , \dot { 0 } . 5 7 , 0 , 0 . 6 \right) \left( \rho \right.$ is the reference RMS of Eq. 42). For generation, we run annealed Langevin over four reverse paths through the

![](images/page_8_image_4.jpg)

Figure 1: Energy-Tweedie score fields from the five-parameter Eight-Gaussians posterior model as each noise parameter is varied. The colorbar represents the score magnitude (log scale).

noise-parameter space, matched in noise RMS: an isotropic fixed-tail reference, a fixed non-diagonal covariance, a covariance completing a full rotation, and a joint path along which all five parameters vary simultaneously. The path definitions, setup and more results are given in App. A.6.1.

The same construction carries over to MNIST. We examine five paths with a common noise magnitude: four fixed combinations of Gaussian or generalized radial law with isotropic or non-diagonal covariance, together with a jointly varying path that transforms Gaussian diffusion continuously into a heavy-tailed anisotropic one (definitions in App. A.6.2). Figure 2 shows unselected samples from all five paths, each producing recognizable, class-diverse digits. On quantitative metrics (Table 13 in App. A.6.2), the generalized/non-diagonal path attains the best point estimates on all metrics. As the model, noise magnitude schedule and sampling budget are shared, this comparison shows that the noise-parameter path, enabled by the Energy-Tweedie identity, is a consequential modeling choice. Additional results are presented in App. A.6.

![](images/page_9_image_0.jpg)

Figure 2: Unselected MNIST samples from the Gaussian/isotropic, Gaussian/non-diagonal, generalized/isotropic, generalized/non-diagonal, and joint paths (left to right).

## 6 Related Work

Classical work on Tweedie-type identities and empirical Bayes goes back to Robbins [29] and refinements such as Efron [10]. Score matching [15; 38] provides a way to estimate score fields and forms the basis of modern score-based generative modeling [39]. Self-supervised denoising handles unknown noise mainly either through risk surrogates or through Tweedie-based score extraction. SURE-type methods estimate or optimize denoising risk under Gaussian noise, with UNSURE relaxing the need to know the noise level [40; 43]. Noise2Score and Noise-Distribution Adaptive Denoising instead estimate the noisy marginal score using denoising autoencoder machinery and plug it into classic Tweedie formulas [17; 18]. The use of denoising autoencoders provides a contrast to recent work on energy-score-based autoencoders [34], for which non-asymptotic score alignment has been established [19], albeit in a different setting. Estimation of unknown noise parameters has typically been indirect, relying on surrogates such as reconstructed-image regularity (cf. Sec. 5.2). In addition to the scoring-rule-based diffusion approaches discussed in Sec. 5.3, heavy-tailed diffusion methods replace Gaussian perturbations with richer noising processes: Yoon et al. [47] use isotropic α-stable Lévy processes and fractional denoising score matching, Shariatian et al. [33] give a DDPM-style construction with α-stable noise, and Pandey et al. [26] use Student-t perturbations to model heavy-tailed data. These works modify the forward noising process or reverse sampler, whereas our contribution is a score identity. For Student-t noise in particular, Cor. 4.4 supplies the corresponding identity and matched kernel score. Concurrent work also links generative modeling to score-induced geometry: Energy Matching [1] uses an interaction term to ensure diversity (conceptually similar to the energy score), and an optimal-transport term to encourage direct paths to the data manifold, which we observe for β ≈ 1; dual score matching [14] learns normalized image energies whose spatial gradient is the score; and the Information–Estimation Metric [25] builds data-dependent distances by comparing denoising-error or score fields over Gaussian noise scales. In our case the metric is tied to the additive noise law, and the identity singles out a “mean β-energy” (App. A.7.1).

## 7 Discussion

This work generalizes the Gaussian Tweedie correspondence from a posterior-mean identity to a distributional identity that holds for any additive Gibbs noise. The main object is the denoising posterior viewed through a kernel score induced by the noise potential. The resulting Energy-Tweedie identity then gives the score of the noisy marginal as the path-derivative of this matched scoring rule, with the noise potential alone determining propriety. The classical results are recovered in the Gaussian case. The identity gives a posterior-sample route to score estimation, turns the estimation of unknown noise parameters (for any Gibbs noise) into an M-estimation problem that moves beyond estimating a scalar noise level, and provides the missing score-based view of “distributional” diffusion approaches, where the process can be non-Gaussian, and the noise-parameter schedule becomes a path chosen freely at sampling time. These consequences also suggest promising additional uses. In inverse problems [7], many approaches use the score of noisy distributions, which Energy-Tweedie provides without the Gaussian assumption. Similarly, in test-time denoising under noise distribution shift, the discrepancy in Eq. 27 could be used to estimate candidate parameters. While the identity is general, we have focused on the generalized Gaussian family for the examples. The theory for parameter estimation currently assumes that the posterior is correctly specified and that the auxiliary score estimator is sufficiently accurate; relaxing these could be a future direction. On the diffusion side, scaling to competitive large-scale image-generation benchmarks remains open.

## Acknowledgments and Disclosure of Funding

The author would like to dedicate this work to the memory of Pavla Vidmar (1938–2025). The author thanks the anonymous reviewers for their productive feedback, for example suggesting the inclusion of the Energy-Tweedie denoising score matching approach. This work received no funding. The author declares no competing interests.

## References

[1] M. Balcerak, T. Amiranashvili, S. Shit, A. Terpin, S. Kaltenbach, P. Koumoutsakos, and B. Menze. Energy Matching: Unifying Flow Matching and Energy-Based Models for Generative Modeling, 2025. URL [http://arxiv.org/abs/2504.10612.](http://arxiv.org/abs/2504.10612) arXiv:2504.10612 [cs].

[2] C. Berg. Stieltjes-Pick-Bernstein-Schoenberg and their connection to complete monotonicity. In J. Mateu and E. Porcu, editors, Positive Definite Functions: From Schoenberg to Space-Time Challenges, pages 15–45. 2008. ISBN 978-84-612-8282-1.

[3] M. Binkowski, D. J. Sutherland, M. Arbel, and A. Gretton. Demystifying MMD GANs. In ´ International Conference on Learning Representations, 2018. URL [https://openreview.net/forum?id=r1lUOzWCW](https://openreview.net/forum?id=r1lUOzWCW).

[4] S. P. Boyd and L. Vandenberghe. Convex optimization. Cambridge University Press, Cambridge, UK ; New York, 2004. ISBN 978-0-521-83378-3.

[5] O. Cappé, E. Moulines, and T. Rydén. Inference in hidden Markov models. Springer series in statistics. Springer, New York, 2005. ISBN 978-0-387-40264-2.

[6] Y. Chen. Regularized Estimation of High-dimensional Covariance Matrices. Phd dissertation, University of Michigan, 2011. URL [https://deepblue.lib.umich.edu/items/ea4820ea-b19d-4917-8d22-869da3ba1611.](https://deepblue.lib.umich.edu/items/ea4820ea-b19d-4917-8d22-869da3ba1611)

[7] G. Daras, H. Chung, C.-H. Lai, Y. Mitsufuji, J. C. Ye, P. Milanfar, A. G. Dimakis, and M. Delbracio. A Survey on Diffusion Models for Inverse Problems, Sept. 2024. URL [https://arxiv.org/abs/2410.00083v1.](https://arxiv.org/abs/2410.00083v1)

[8] V. De Bortoli, A. Galashov, J. S. Guntupalli, G. Zhou, K. P. Murphy, A. Gretton, and A. Doucet. Distributional Diffusion Models with Scoring Rules. In Proceedings of the 42nd International Conference on Machine Learning, volume 267 of Proceedings of Machine Learning Research, pages 12632–12676. PMLR, July 2025. doi: 10.48550/arXiv.2502.02483. URL [https://proceedings.mlr.press/v267/de-bortoli25b.html.](https://proceedings.mlr.press/v267/de-bortoli25b.html) arXiv:2502.02483 [cs].

[9] A. Dytso, R. Bustin, H. V. Poor, and S. Shamai. Analytical properties of generalized Gaussian distributions. Journal of Statistical Distributions and Applications, 5(1):6, Dec. 2018. ISSN 2195-5832. doi: 10.1186/s40488-018-0088-5. URL [https://doi.org/10.1186/s40488-018-0088-5](https://doi.org/10.1186/s40488-018-0088-5).

[10] B. Efron. Tweedie’s Formula and Selection Bias. Journal of the American Statistical Association, 106(496):1602–1614, Dec. 2011. ISSN 0162-1459, 1537-274X. doi: 10/fzt4zm. URL [https://www.jstor.org/stable/23239562](https://www.jstor.org/stable/23239562). Publisher: [American Statistical Association, Taylor & Francis, Ltd.].

[11] W. Ehm and T. Gneiting. Local proper scoring rules of order two. The Annals of Statistics, 40(1):609–637, Feb. 2012. ISSN 0090-5364, 2168-8966. doi: 10.1214/12-AOS973. URL [https://projecteuclid.org/journals/annals-of-statistics/volume-40/issue-1/Local-proper-scoring-rules-of-order-two/10.1214/12-AOS973.full.](https://projecteuclid.org/journals/annals-of-statistics/volume-40/issue-1/Local-proper-scoring-rules-of-order-two/10.1214/12-AOS973.full)

[12] T. Gneiting and A. E. Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation. Journal of the American Statistical Association, 102(477):359–378, Mar. 2007. ISSN 0162-1459, 1537-274X. doi: 10/c6758w. URL [http://www.tandfonline.com/doi/abs/10.1198/016214506000001437](http://www.tandfonline.com/doi/abs/10.1198/016214506000001437).

[13] A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, and A. Smola. A Kernel Two-Sample Test. Journal of Machine Learning Research, 13(25):723–773, 2012. ISSN 1533-7928. URL [http://jmlr.org/papers/v13/gretton12a.html.](http://jmlr.org/papers/v13/gretton12a.html)

[14] F. Guth, Z. Kadkhodaie, and E. P. Simoncelli. Learning normalized image densities via dual score matching, 2025. URL [http://arxiv.org/abs/2506.05310.](http://arxiv.org/abs/2506.05310) arXiv:2506.05310 [cs].

[15] A. Hyvärinen. Estimation of Non-Normalized Statistical Models by Score Matching. Journal of Machine Learning Research, 6(24):695–709, 2005. ISSN 1533-7928. URL [http://jmlr.org/papers/v6/hyvarinen05a.html.](http://jmlr.org/papers/v6/hyvarinen05a.html)

[16] P. Izmailov, P. Kirichenko, M. Finzi, and A. G. Wilson. Semi-Supervised Learning with Normalizing Flows. ICML, pages 4615–4630, 2020. doi: 10.48550/arXiv.1912.13025. URL [http://proceedings.mlr.press/v119/izmailov20a.html](http://proceedings.mlr.press/v119/izmailov20a.html). arXiv:1912.13025 [cs, stat].

[17] K. Kim and J. C. Ye. Noise2Score: tweedie’s approach to self-supervised image denoising without clean images. In Proceedings of the 35th International Conference on Neural Information Processing Systems, NIPS ’21, pages 864–874, Red Hook, NY, USA, Dec. 2021. Curran Associates Inc. ISBN 978-1-71384-539-3.

[18] K. Kim, T. Kwon, and J. C. Ye. Noise Distribution Adaptive Self-Supervised Image Denoising using Tweedie Distribution and Score Matching. In 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 1998–2006, New Orleans, LA, USA, June 2022. IEEE. ISBN 978-1-66546-946-3. doi: 10.1109/CVPR52688.2022.00205. URL [https://ieeexplore.ieee.org/document/9879597/.](https://ieeexplore.ieee.org/document/9879597/)

[19] A. Leban. Distributional autoencoders know the score. In D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen, editors, Advances in Neural Information Processing Systems, volume 38, pages 113051–113086. Curran Associates, Inc., 2025. URL [https://proceedings.neurips.cc/paper\_files/paper/2025/file/a3edf86cbae26915b35ab24c253dfb96-Paper-Conference.pdf.](https://proceedings.neurips.cc/paper_files/paper/2025/file/a3edf86cbae26915b35ab24c253dfb96-Paper-Conference.pdf)

[20] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11):2278–2324, 1998.

[21] T. A. Louis. Finding the Observed Information Matrix when Using the EM Algorithm. Journal of the Royal Statistical Society Series B: Statistical Methodology, 44(2):226–233, Jan. 1982. ISSN 1369-7412, 1467-9868. doi: 10/gjnmds. URL [https://www.jstor.org/stable/2345828](https://www.jstor.org/stable/2345828).Publisher: [Royal Statistical Society, Oxford University Press].

[22] T. Martorella, A. Galashov, F. Krause, S. A. Baumann, V. De Bortoli, A. Gretton, and B. Ommer. Improved Distributional Diffusion Models, Sept. 2026. URL [http://arxiv.org/abs/2609.37147](http://arxiv.org/abs/2609.37147). arXiv:2609.37147 [cs.CV].

[23] P. Milanfar and M. Delbracio. Denoising: A Powerful Building-Block for Imaging, Inverse Problems, and Machine Learning, 2024. URL [http://arxiv.org/abs/2409.06219](http://arxiv.org/abs/2409.06219).arXiv:2409.06219 [cs].

[24] K. P. Murphy. Probabilistic machine learning: advanced topics. Adaptive computation and machine learning. The MIT Press, Cambridge, Massachusetts London, England, 2023. ISBN 978-0-262-37600-6 978-0-262-04843-9.

[25] G. Ohayon, P.-E. H. Fiquet, F. Guth, J. Ballé, and E. P. Simoncelli. Learning a distance measure from the information-estimation geometry of data, 2025. URL [http://arxiv.org/abs/2510.02514](http://arxiv.org/abs/2510.02514). arXiv:2510.02514 [eess].

[26] K. Pandey, J. Pathak, Y. Xu, S. Mandt, M. Pritchard, A. Vahdat, and M. Mardani. Heavy-Tailed Diffusion Models. Oct. 2024. URL [https://openreview.net/forum?id=tozlOEN4qp.](https://openreview.net/forum?id=tozlOEN4qp)

[27] M. Parry, A. P. Dawid, and S. Lauritzen. Proper Local Scoring Rules. The Annals of Statistics, 40 (1):561–592, 2012. ISSN 0090-5364. URL [https://www.jstor.org/stable/41713645.](https://www.jstor.org/stable/41713645)

[28] W. H. Press, editor. Numerical recipes: the art of scientific computing. Cambridge University Press, Cambridge, UK ; New York, 3rd ed edition, 2007. ISBN 978-0-521-88068-8 978-0-521-88407-5 978-0-521-70685-8.

[29] H. Robbins. An Empirical Bayes Approach to Statistics. In Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability, Volume 1: Contributions to the Theory of Statistics, volume 3.1, pages 157–164. University of California Press, Jan. 1956.

[30] G. Roeder, Y. Wu, and D. Duvenaud. Sticking the Landing: Simple, Lower-Variance Gradient Estimators for Variational Inference, 2017. URL [http://arxiv.org/abs/1703.09194](http://arxiv.org/abs/1703.09194).arXiv:1703.09194 [stat].

[31] I. J. Schoenberg. Metric spaces and positive definite functions. Transactions of the American Mathematical Society, 44(3):522–536, 1938. ISSN 0002-9947, 1088-6850. doi: 10.1090/s0002-9947-1938-1501980-0. URL [https://www.ams.org/tran/1938-044-03/S0002-9947-1938-1501980-0/](https://www.ams.org/tran/1938-044-03/S0002-9947-1938-1501980-0/).

[32] D. Sejdinovic, B. Sriperumbudur, A. Gretton, and K. Fukumizu. Equivalence of distance-based and RKHS-based statistics in hypothesis testing. The Annals of Statistics, 41(5), Oct. 2013. ISSN 0090-5364. doi: 10.1214/13-AOS1140. URL [http://arxiv.org/abs/1207.6076](http://arxiv.org/abs/1207.6076).arXiv:1207.6076 [stat].

[33] D. Shariatian, U. Simsekli, and A. Durmus. Heavy-Tailed Diffusion with Denoising Lévy Probabilistic Models, June 2025. URL [http://arxiv.org/abs/2407.18609](http://arxiv.org/abs/2407.18609). arXiv:2407.18609 [cs].

[34] X. Shen and N. Meinshausen. Distributional Principal Autoencoders, Apr. 2024. URL [http://arxiv.org/abs/2404.13649](http://arxiv.org/abs/2404.13649). arXiv:2404.13649 [cs, stat].

[35] X. Shen and N. Meinshausen. Engression: extrapolation through the lens of distributional regression. Journal of the Royal Statistical Society Series B: Statistical Methodology, 87 (3):653–677, July 2025. ISSN 1369-7412, 1467-9868. doi: 10.1093/jrsssb/qkae108. URL [https://doi.org/10.1093/jrsssb/qkae108.](https://doi.org/10.1093/jrsssb/qkae108)

[36] X. Shen, N. Meinshausen, and T. Zhang. Reverse Markov Learning: Multi-Step Generative Models for Complex Distributions, 2025. URL [http://arxiv.org/abs/2502.13747](http://arxiv.org/abs/2502.13747).arXiv:2502.13747 [cs].

[37] Y. Song and S. Ermon. Generative modeling by estimating gradients of the data distribution. In Advances in Neural Information Processing Systems, volume 32. Curran Associates, Inc., 2019. URL [https://papers.neurips.cc/paper\_files/paper/2019/hash/3001ef257407d5a371a96dcd947c7d93-Abstract.html.](https://papers.neurips.cc/paper_files/paper/2019/hash/3001ef257407d5a371a96dcd947c7d93-Abstract.html)

[38] Y. Song, S. Garg, J. Shi, and S. Ermon. Sliced Score Matching: A Scalable Approach to Density and Score Estimation, June 2019. URL [http://arxiv.org/abs/1905.07088](http://arxiv.org/abs/1905.07088).arXiv:1905.07088 [cs, stat].

[39] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole. Score-Based Generative Modeling through Stochastic Differential Equations. In International Conference on Learning Representations, 2021. doi: 10.48550/arXiv.2011.13456. URL [https://openreview.net/forum?id=PxTIG12RRHS.](https://openreview.net/forum?id=PxTIG12RRHS) arXiv:2011.13456 [cs, stat].

[40] C. M. Stein. Estimation of the Mean of a Multivariate Normal Distribution. The Annals of Statistics, 9(6):1135–1151, Nov. 1981. ISSN 0090-5364. doi: 10/bwrkj4. URL [https://projecteuclid.org/journals/annals-of-statistics/volume-9/issue-6/Estimation-of-the-Mean-of-a-Multivariate-Normal-Distribution/10.1214/aos/1176345632.full](https://projecteuclid.org/journals/annals-of-statistics/volume-9/issue-6/Estimation-of-the-Mean-of-a-Multivariate-Normal-Distribution/10.1214/aos/1176345632.full). Publisher: Institute of Mathematical Statistics.

[41] G. J. Székely and M. L. Rizzo. A new test for multivariate normality. Journal of Multivariate Analysis, 93(1):58–80, Mar. 2005. ISSN 0047259X. doi: 10.1016/j.jmva.2003.12.002. URL [https://www.sciencedirect.com/science/article/pii/S0047259X03002124.](https://www.sciencedirect.com/science/article/pii/S0047259X03002124)

[42] G. J. Székely and M. L. Rizzo. The Energy of Data. Annual Review of Statistics and Its Application, 4(1):447–479, Mar. 2017. ISSN 2326-8298, 2326-831X. doi: 10.1146/ annurev-statistics-060116-054026. URL [https://www.annualreviews.org/content/journals/10.1146/annurev-statistics-060116-054026.](https://www.annualreviews.org/content/journals/10.1146/annurev-statistics-060116-054026)

[43] J. Tachella, M. Davies, and L. Jacques. UNSURE: self-supervised learning with Unknown Noise level and Stein’s Unbiased Risk Estimate. Oct. 2024. URL [https://openreview.net/forum?id=ScVnYBaSEw](https://openreview.net/forum?id=ScVnYBaSEw).

[44] A. W. V. D. Vaart. Asymptotic Statistics. Cambridge University Press, 1 edition, Oct. 1998. ISBN 978-0-511-80225-6 978-0-521-49603-2 978-0-521-78450-4. doi: 10.1017/ CBO9780511802256. URL [https://www.cambridge.org/core/product/identifier/9780511802256/type/book](https://www.cambridge.org/core/product/identifier/9780511802256/type/book).

[45] P. Vincent. A Connection Between Score Matching and Denoising Autoencoders. Neural Computation, 23(7):1661–1674, July 2011. ISSN 0899-7667, 1530-888X. doi: 10/d7h7bn. URL [https://doi.org/10.1162/NECO\_a\_00142.](https://doi.org/10.1162/NECO_a_00142)

[46] P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol. Extracting and composing robust features with denoising autoencoders. In Proceedings of the 25th international conference on Machine learning - ICML ’08, pages 1096–1103, Helsinki, Finland, 2008. ACM Press. ISBN 978-1-60558-205-4. doi: 10/d7sp6f. URL [http://portal.acm.org/citation.cfm?doid=1390156.1390294](http://portal.acm.org/citation.cfm?doid=1390156.1390294).

[47] E. Yoon, K. Park, S. Kim, and S. Lim. Score-based Generative Models with Lévy Processes. Nov. 2023. URL [https://openreview.net/forum?id=0Wp3VHX0Gm.](https://openreview.net/forum?id=0Wp3VHX0Gm)

[48] T. Zhang, A. Wiesel, and M. S. Greco. Multivariate Generalized Gaussian Distribution: Convexity and Graphical Models. IEEE Transactions on Signal Processing, 61(16):4141–4148, Aug. 2013. ISSN 1053-587X, 1941-0476. doi: 10.1109/TSP.2013.2267740. URL [http://arxiv.org/abs/1304.3206.](http://arxiv.org/abs/1304.3206) arXiv:1304.3206 [stat].

## A Appendix

Table 3: Core notation used throughout the paper.

| Symbol | Meaning |
| --- | --- |
| d | Ambient data dimension, with X,ϵ,Y ∈ R<sup>d</sup>. |
| X, Y, ϵ | Clean data, noisy observation, and additive noise, with Y = X + ϵ. |
| Z, W,... | Generic random variables used in distributional statements such as Z ∼ P and W ∼ Q. |
| p(x), q(u), m(y) | Clean-data density, noise density, and noisy marginal density. |
| P(X \| Y = y) | Denoising posterior distribution of X given noisy observation y. |
| s<sub>m</sub>(y) | Stein score of the noisy marginal: s<sub>m</sub>(y) = ∇y <sup>log</sup> <sup>m</sup>(y). |
| E(u), c | Noise potential and scale parameter of the Gibbs noise density q<sub>E</sub>,c(u) ∝ e-cE(<sup>u</sup>). |
| ρ(x,y) | Discrepancy induced by the noise potential: ρ(x,y) = E(y - x). |
| S<sub>ρ</sub>(P,y) | Kernel score with kernel ρ, evaluated at predictive law P and obser-vation y. |
| D<sub>ρ</sub>(P,Q) | Generalized energy distance between distributions P and Q, induced by ρ. |
| Σ, Σ<sub>0</sub> | Positive-definite noise shape matrices; Σ = ε2Σ0 in the small-noise analysis. |
| β, λ | Generalized-Gaussian shape and scale parameters. |
| η | Noise-parameter tuple; η = (β,λ,σ,u,v) in the generalized-Gaussian experiments. |
| ES<sub>Σ</sub>-1,β(P,y) | Mahalanobis energy score with exponent β, evaluated at predictive law P and observation y. |
| ∇PyD | Path derivative: differentiation with respect to y while keeping the measure fixed. |
| P<sub>θ</sub>(X \| Y = y) | Learned approximation to the denoising posterior. |

## A.1 Proofs of Section 2

## A.1.1 Proof of the Generalized Tweedie Formula

The Fisher identity is given in Cappé et al. [5] as:

$$
\left. \nabla _ { \theta } \ell ( \theta ) \right| _ { \theta = \theta ^ { \prime } } = \left. \int \nabla _ { \theta } \operatorname { l o g } f ( x ; \theta ) \right| _ { \theta = \theta ^ { \prime } } p \left( x ; \theta ^ { \prime } \right) \lambda ( d x ) ,\tag{33}
$$

with $f ( x ; \theta )$ being an unnormalized density, $L ( \theta )$ the normalization constant:

$$
L ( \theta ) = \int f ( x ; \theta ) \lambda ( d x ) ,
$$

## ℓ(θ) the log-likelihood:

$$
\ell ( \theta ) = \log L ( \theta ) ,
$$

and $p ( x ; \theta ) = f ( x ; \theta ) / L ( \theta )$

As Eq. 33 is an analytic identity, we can perform the following symbolic substitution: $\theta \rightarrow y , \theta ^ { \prime } \rightarrow y ^ { \prime }$ Without restricting ourselves to location family noise, we can use a general noising kernel $k ( y | x )$ . In our notation, we have the following:

$$
f ( x ; y ) = k ( y \mid x )   p ( x ) = p _ { X , Y } ( x , y ) ,
$$

$$
L ( y ) = \int k ( y \mid x )   p ( x )   d x = m ( y ) ,
$$

and

$$
p ( x ; y ) = k ( y \mid x )   p ( x )   /   m ( y ) = p _ { X \mid Y = y } ( x ) .
$$

Plugging this into the Fisher identity 33, we have:

$$
\left. \nabla _ { y } \ell ( y ) \right| _ { y = y ^ { \prime } } = \left. \int \nabla _ { y } \left[ \operatorname { l o g } k ( y | x ) + \mathop { \operatorname { l o g } p ( x ) } _ { \neq f ( y ) } \right] \right| _ { y = y ^ { \prime } } \underbrace { k ( y ^ { \prime } \mid x ) \thinspace p ( x ) } _ { p ( x | Y = y ^ { \prime } ) } \thinspace { d } x
$$

Switching y and $y ^ { \prime }$ around and noting $\nabla _ { y } \ell ( y ) = s _ { m } ( y )$ , we thus have:

$$
s _ { m } ( y ) \; = \; \mathbb { E } _ { X \sim P ( \cdot \mid Y = y ) } \left[ \; \nabla _ { y } \operatorname { l o g } k ( y \mid X ) \right] .\tag{34}
$$

For the location family, we have:

$$
k ( y \mid X ) = q ( y - X ) ,
$$

thus we recover Eq. 4:

$$
s _ { m } ( y ) \; = \; \mathbb { E } _ { X \sim P ( \cdot | Y = y ) } \left[ \; \nabla _ { y } \operatorname { l o g } q ( y - X ) \right] .\tag{35}
$$

To recover the “classic” Tweedie’s formula, we plug in a multivariate Gaussian:

$$
k ( y | x ) = q ( y - x ) \propto \operatorname { e x p } \left[ - \frac { 1 } { 2 } ( y - x ) ^ { \top } \Sigma ^ { - 1 } ( y - x ) \right] ,
$$

we obtain:

$$
\begin{aligned} { s _ { m } ( y ) \; = \; \mathbb { E } _ { X \sim P ( \cdot \mid Y = y ) } \left[ \; \nabla _ { y } \left( - \frac { 1 } { 2 } ( y - X ) ^ { \top } \Sigma ^ { - 1 } ( y - X ) \right) \right] } & { { } = \; \mathbb { E } _ { X \sim P ( \cdot \mid Y = y ) } \left[ - \Sigma ^ { - 1 } ( y - X ) \right] } \\ { } & { { } \quad = \Sigma ^ { - 1 } \mathbb { E } \left[ X \mid Y = y \right] - \Sigma ^ { - 1 } y , } \\ \end{aligned}
$$

hence:

$$
\mathbb { E } \left[ X \mid Y = y \right] = y + \Sigma   s _ { m } ( y ) .
$$

□

## A.2 Proofs of Section 3

## A.2.1 Proof of Proposition 3.2

Substituting Eq. 13 into Eq. 4 (Assumption (A2)) gives the first equality; by (A3) the substitution is valid $P ( \cdot \mid { \tilde { Y } } \stackrel { \cdot } { = } y )$ -almost surely, and (A4) makes the expectation well defined. The second equality is the definition of the path derivative (Eq. 14) applied to $f(y,X)=\mathcal{E}(y-X)$ □

## A.2.2 Derivations for the Examples

The examples are special cases of $q ( u ) \propto \exp \{ - V ( \| u \| _ { \Sigma ^ { - 1 } } ) \}$ with an elliptical potential V . For such, Eq. 13 becomes:

$$
\nabla _ { y } \operatorname { l o g } q ( y - X ) \; = \; - \mathop { \nabla _ { y } V } ( \| y - X \| _ { \Sigma ^ { - 1 } } ) = - \mathop { \frac { V ^ { \prime } ( \| y - X \| _ { \Sigma ^ { - 1 } } ) } { \| y - X \| _ { \Sigma ^ { - 1 } } } } \Sigma ^ { - 1 } ( y - X ) ,\tag{36}
$$

By the definition of the path derivative (Eq. 14), this is:

$$
s _ { m } ( y ) = - \mathop { { } \mathbb { E } } [ \nabla _ { y } V ( \| y - X \| _ { \Sigma ^ { - 1 } } ) \thinspace \vert \thinspace Y = y ] = - \mathop { { } \nabla _ { y } ^ { \operatorname { P D } } } \mathop { { } \mathbb { E } } [ V ( \| y - X \| _ { \Sigma ^ { - 1 } } ) \thinspace \vert \thinspace Y = y ] \thinspace ,\tag{37}
$$

For Gaussian noise with $V ( r ) = r ^ { 2 } / 2$ and $\Sigma = \sigma ^ { 2 }$ in one dimension, Eq. 37 gives

$$
\begin{aligned} { s _ { m } ( y ) } & { { } = - \nabla _ { y } ^ { \operatorname { P D } } \mathbb { E } \left[ \frac { ( y - X ) ^ { 2 } } { 2 \sigma ^ { 2 } } \mid Y = y \right] } \\ { } & { { } = - \nabla _ { y } ^ { \operatorname { P D } } \left( \frac { y ^ { 2 } } { 2 \sigma ^ { 2 } } - \frac { 2 y } { 2 \sigma ^ { 2 } } \mathbb { E } [ X \mid Y = y ] + \frac { 1 } { 2 \sigma ^ { 2 } } \mathbb { E } [ X ^ { 2 } \mid Y = y ] \right) , } \\ \end{aligned}
$$

hence

$$
s _ { m } ( y ) = \frac { \mathbb { E } [ X \mid Y = y ] - y } { \sigma ^ { 2 } } .
$$

In the multivariate Gaussian case, $\begin{array} { r } { V ( r ) = \frac { 1 } { 2 } r ^ { 2 } } \end{array}$ , and

$$
\begin{aligned} { s _ { m } ( y ) } & { { } = - \nabla _ { y } ^ { \operatorname { P D } } \mathbb { E } \left[ \frac { 1 } { 2 } \| y - X \| _ { \Sigma ^ { - 1 } } ^ { 2 } \mid Y = y \right] } \\ { } & { { } = - \nabla _ { y } ^ { \operatorname { P D } } \left( \frac { 1 } { 2 } y ^ { \top } \Sigma ^ { - 1 } y - y ^ { \top } \Sigma ^ { - 1 } \mathbb { E } [ X \mid Y = y ] + \frac { 1 } { 2 } \mathbb { E } [ X ^ { \top } \Sigma ^ { - 1 } X \mid Y = y ] \right) , } \\ \end{aligned}
$$

so

$$
s _ { m } ( y ) = \Sigma ^ { - 1 } \left( \mathbb { E } [ X \mid Y = y ] - y \right) .
$$

For multivariate Laplace noise, $q ( u ) \propto \exp ( - \lambda \| u \| _ { \Sigma ^ { - 1 } } )$ , so $V ( r ) = \lambda r$ . Eq. 37 yields

$$
s _ { m } ( y ) \; = \; - \operatorname { \lambda } \nabla _ { y } ^ { \operatorname { P D } } \mathbb { E } [ \left. \| y - X \| _ { \Sigma ^ { - 1 } } \right| Y = y ] \; = \; - \operatorname { \lambda } \mathbb { E } \biggl [ \frac { \Sigma ^ { - 1 } ( y - X ) } { \| y - X \| _ { \Sigma ^ { - 1 } } } \biggm | Y = y \biggr ] \: .
$$

The vector $\Sigma ^ { - 1 } ( y - X ) / \| y - X \| _ { \Sigma ^ { - 1 } }$ records direction in the $\Sigma ^ { - 1 }$ geometry while discarding magnitude, giving the median-seeking interpretation of Sec. 3.1.

## A.2.3 Proof of Lemma 3.3

First, (A1) holds: whitening $( u = \Sigma ^ { 1 / 2 } v )$ and polar coordinates reduce the normalizing constant to a Gamma integral:

$$
\begin{aligned} { Z _ { \mathcal { E } } ( c ) } & { { } \; = \; | \Sigma | ^ { 1 / 2 } \: \frac { 2 \pi ^ { d / 2 } } { \Gamma ( d / 2 ) } \int _ { 0 } ^ { \infty } r ^ { d - 1 } \: e ^ { - c \: r ^ { \beta } } \: d r } \\ { } & { { } \; = \; | \Sigma | ^ { 1 / 2 } \: \frac { 2 \pi ^ { d / 2 } } { \Gamma ( d / 2 ) } \: \frac { \Gamma ( d / \beta ) } { \beta } \: c ^ { - d / \beta } \; < \; \infty \qquad \operatorname { f o r } \operatorname { a l l } c > 0 , } \\ \end{aligned}
$$

so $\Lambda _ { \mathcal { E } } = ( 0 , \infty )$ as stated. By the Tweedie identity for the elliptical distributions (Eq. 37), we have:

$$
s _ { m } ( y ) = - \nabla _ { y } ^ { \operatorname { P D } } \mathbb { E } \left[ \frac { \lambda } { \beta } \| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta } \mid Y = y \right] = \mathbb { E } \left[ - \lambda \left\| y - X \right\| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } \Sigma ^ { - 1 } \left( y - X \right) \mid Y = y \right] ,
$$

hence:

$$
s _ { m } ( y ) = - \lambda \: \Sigma ^ { - 1 } \: \mathbb { E } \left[ \| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } \: ( y - X ) \mid Y = y \right] .
$$

□

**Integrability:** We verify integrability condition (A4) of Prop. 3.2; we note that as the field behaves like $\| y - X \| ^ { \beta - 1 }$ , we observe three regimes:

$\beta > 1 ;$ no singularity at the diagonal $X = y ;$ the field goes to 0.

$\beta = 1 ;$ bounded off the diagonal; the only issue is pointwise non-differentiability at $X = y$ which is handled by (A3).

$0   <   \beta   <   1 ;$ singular at the diagonal, the question is whether that singularity is locally integrable under the posterior.

For the last case: at the single point $X = y ,$ the vector field may be undefined; throughout, it may be assigned an arbitrary value there, since under the posterior it has probability zero. Next, if the posterior density $p ( x \mid { \dot { Y } } = y )$ is bounded, then for $\beta \in ( 0 , 1 ]$ , in the ε-neighborhood of the diagonal for any y the expectation is locally bounded by the radial component of the integral:

$$
\int _ { \| x - y \| \leq \varepsilon } \| x - y \| ^ { \beta - 1 } \thinspace p ( x \mid Y = y ) \thinspace d x \; \leq \; C \int _ { 0 } ^ { \varepsilon } r ^ { d + \beta - 2 } \thinspace d r ,
$$

where $d \geq 1$ is the dimension of the ambient space. Furthermore, as for $y \approx x , p ( x \mid Y = y )$ ∝ $q ( y - x ) p ( x )$ , this means that the identity is well-defined for $\beta \in ( 0 , 1 ]$ **if the data distribution has a locally bounded density at** $y \; \mathrm { a s } \; q$ is continuous and finite at 0.

## A.3 Proofs of Section 4

## A.3.1 Proof of Proposition 4.2

The claims follow from existing results:

• CND ⇒ proper is given by Theorem 4 in Gneiting and Raftery [12].

• Proper ⇒ CND: this is stated in Sect. 5.2 of Gneiting and Raftery [12], citing Theorem 1 in Székely and Rizzo [41].

• Strictly proper ⇔ strong negative type: combining Eqs. (29) and (31) in Gneiting and Raftery [12], the expected score gap under the true law Q is, in our negative orientation:

$$
\textstyle \mathbb { E } _ { W \sim Q } [ S _ { \rho } ( P , W ) ] - \mathbb { E } _ { W \sim Q } [ S _ { \rho } ( Q , W ) ] = \frac { 1 } { 2 } \mathop { D _ { \rho } } ( P , Q ) .
$$

The gap is strictly positive for all $P \neq Q$ exactly when $D _ { \rho } ( P , Q ) > 0$ for all $P \neq Q$ , which is the definition of strong negative type (Def. 28 in Sejdinovic et al. [32]).

It remains to show that for CND $\rho ,$ the finite ρ-moment condition of Thm. 4.1 holds automatically at the denoising posterior. First, the first term of the kernel score is finite for any measurable noise potential: since $\bar { \mathcal { E } } \geq 0$ and $\begin{array} { r } { t   e ^ { - c t } \leq \frac { 1 } { c e } } \end{array}$ for all $t \geq 0$

$$
\begin{aligned} { \mathbb { E } \left[ \rho ( X , y ) \mid Y = y \right] } & { { } = \frac { 1 } { m ( y ) } \int \mathcal { E } ( y - x ) \thinspace q _ { \mathcal { E } , c } ( y - x ) \thinspace p ( x ) \thinspace d x } \\ { } & { { } = \frac { 1 } { Z _ { \mathcal { E } } ( c ) \thinspace m ( y ) } \int \mathcal { E } ( y - x ) \thinspace e ^ { - c \mathcal { E } ( y - x ) } \thinspace p ( x ) \thinspace d x } \\ { } & { { } \leq \frac { 1 } { c \thinspace e \thinspace Z _ { \mathcal { E } } ( c ) \thinspace m ( y ) } \int p ( x ) \thinspace d x } \\ { } & { { } = \frac { 1 } { c \thinspace e \thinspace Z _ { \mathcal { E } } ( c ) \thinspace m ( y ) } < \infty . } \\ \end{aligned}
$$

Next, a CND $\rho$ with $\rho ( z , z ) = 0$ admits a Hilbert-space representation $\rho ( z , z ^ { \prime } ) = \| \varphi ( z ) - \varphi ( z ^ { \prime } ) \| _ { \mathcal { H } } ^ { 2 }$ (Prop. 3 in Sejdinovic et al. [32]), so $\rho ^ { 1 / 2 }$ obeys the triangle inequality and $\rho ( X , X ^ { \prime } ) \leq 2   \rho ( X , y ) +$ $2   \rho ( y , X ^ { \prime } )$ for posterior draws $X , X ^ { \prime }$ . Taking expectations over $X , X ^ { \prime } \stackrel { \mathrm { i i d } } { \sim } P ( \cdot \mid Y = y )$ and using the above:

$$
\mathbb { E } \left[ \rho ( X , X ^ { \prime } ) \mid Y = y \right] \leq 4 \operatorname { \mathbb { E } } \left[ \rho ( X , y ) \mid Y = y \right] < \infty .
$$

□

## A.3.2 Proofs of Cors. 4.3 and 4.4

**Proof of the Mahalanobis energy score propriety** As the Mahalanobis distance $\| \cdot \| _ { \Sigma ^ { - 1 } }$ appears in both corollaries, we wish to show that the $\beta .$ -th power of the Mahalanobis distance

$$
d _ { \Sigma ^ { - 1 } } ( z _ { i } , z _ { j } ) = \| z _ { i } - z _ { j } \| _ { \Sigma ^ { - 1 } } = \sqrt { ( z _ { i } - z _ { j } ) ^ { \top } \Sigma ^ { - 1 } ( z _ { i } - z _ { j } ) } .
$$

is a conditionally negative definite (CND) kernel, as well as develop some general machinery. We assume $\sum \mathrm { t o }$ be a symmetric positive definite (PD) matrix $\Sigma \succ 0 , \mathrm { s o } \; \dot { \Sigma } ^ { - 1 }$ exists and is symmetric PD. A real-valued function $g$ on $\mathbb { R } ^ { d } \times \mathbb { R } ^ { d }$ is said to be a conditionally negative definite (CND) kernel if it is (i) symmetric in its arguments and (ii)

$$
\sum _ { i = 1 } ^ { n } \sum _ { j = 1 } ^ { n } a _ { i } a _ { j } g \left( z _ { i } , z _ { j } \right) \leq 0 .
$$

for all positive integers $n ,$ all $z _ { 1 } , \ldots , z _ { n } ,$ and all $a _ { 1 } , \ldots , a _ { n } \in \mathbb { I }$ R that sum to 0 (this is the “conditionally” part).

To show symmetry, we can simply write:

$$
\begin{aligned} { g ( z _ { j } , z _ { i } ) } & { { } = \| z _ { j } - z _ { i } \| _ { \Sigma ^ { - 1 } } ^ { \beta } = \left( \langle \Sigma ^ { - 1 / 2 } ( z _ { j } - z _ { i } ) , \Sigma ^ { - 1 / 2 } ( z _ { j } - z _ { i } ) \rangle \right) ^ { \frac { \beta } { 2 } } } \\ { } & { { } = \left( \langle \Sigma ^ { - 1 / 2 } z _ { j } , \Sigma ^ { - 1 / 2 } z _ { j } \rangle - 2 \langle \Sigma ^ { - 1 / 2 } z _ { j } , \Sigma ^ { - 1 / 2 } z _ { i } \rangle + \langle \Sigma ^ { - 1 / 2 } z _ { i } , \Sigma ^ { - 1 / 2 } z _ { i } \rangle \right) ^ { \frac { \beta } { 2 } } } \\ { } & { { } = \| z _ { i } - z _ { j } \| _ { \Sigma ^ { - 1 } } ^ { \beta } = g ( z _ { i } , z _ { j } ) } \\ \end{aligned}
$$

$\beta = 2$ **case:** For the second requirement, let’s begin with the $\beta = 2$ case:

$$
\begin{aligned} { \sum _ { i = 1 } ^ { n } \sum _ { j = 1 } ^ { n } a _ { i } a _ { j } \: g ( z _ { j } , z _ { i } ) = \sum _ { i = 1 } ^ { n } a _ { i } \sum _ { j = 1 } ^ { n } a _ { j } \big ( \| \Sigma ^ { - 1 / 2 } z _ { i } \| ^ { 2 } - 2 \langle \Sigma ^ { - 1 / 2 } z _ { j } , \Sigma ^ { - 1 / 2 } z _ { i } \rangle + \| \Sigma ^ { - 1 / 2 } z _ { j } \| ^ { 2 } \big ) = } \\ { \underbrace { \sum _ { i = 1 } ^ { n } a _ { i } \sum _ { j = 1 } ^ { n } a _ { j } \big ( \| \Sigma ^ { - 1 / 2 } z _ { i } \| ^ { 2 } + \| \Sigma ^ { - 1 / 2 } z _ { j } \| ^ { 2 } \big ) } _ { A } - \underbrace { 2 \sum _ { i = 1 } ^ { n } a _ { i } \sum _ { j = 1 } ^ { n } a _ { j } z _ { j } ^ { \top } \Sigma ^ { - 1 } z _ { i } } _ { B } \overset { ? } { \leq } 0 . } \\ \end{aligned}
$$

For the terms in A, we notice that:

$$
\sum _ { i , j } a _ { i } a _ { j } \: z _ { i } ^ { \top } \Sigma ^ { - 1 } z _ { i } = \sum _ { i } a _ { i } \: z _ { i } ^ { \top } \Sigma ^ { - 1 } z _ { i } \: \underbrace { \sum _ { j } a _ { j } } _ { = \: 0 } = 0 ,
$$

and vice-versa for the $z _ { j }$ norm term.

Thus, we are left with the term in B:

$$
- 2 \sum _ { i = 1 } ^ { n } a _ { i } \sum _ { j = 1 } ^ { n } a _ { j } \langle \Sigma ^ { - 1 / 2 } z _ { j } , \Sigma ^ { - 1 / 2 } z _ { i } \rangle = - 2 ( \sum _ { i = 1 } ^ { n } a _ { i } z _ { i } ) ^ { \top } \Sigma ^ { - 1 } ( \sum _ { j = 1 } ^ { n } a _ { j } z _ { j } ) \leq 0 ,
$$

Since $\Sigma ^ { - 1 }$ is PD, the above quadratic form is nonnegative and the expression is $\leq 0$ after multiplication by -2. Together with Theorem 4 in Gneiting and Raftery [12], this gives propriety of the scoring rule $( \mathrm { E q . }   9 )$ at $\left[ \beta = 2 \right.$

**General case** $\text{— } \beta \in (0,2)$ : First of all, we note that the Mahalanobis norm is not a CND kernel for $\beta > 2 ;$

Let $( a _ { 1 } , a _ { 2 } , a _ { 3 } )   =   ( 1 , 1 , - 2 )$ and $\scriptstyle z _ { 1 }   =   z ,   z _ { 2 }   =   w ,   z _ { 3 }   =   \bar { z }   \stackrel { \Delta } { = }   \frac { z + w } { 2 } ,   \mathrm { s o }   \sum _ { i } a _ { i }   =   0$ . Since z¯ is the midpoint of z and $w ,$ the three nonzero pairwise distances are

$$
\| z _ { 1 } - z _ { 2 } \| _ { \Sigma ^ { - 1 } } = \| z - w \| _ { \Sigma ^ { - 1 } } , \qquad \| z _ { 1 } - z _ { 3 } \| _ { \Sigma ^ { - 1 } } = \| z _ { 2 } - z _ { 3 } \| _ { \Sigma ^ { - 1 } } = \textstyle { \frac { 1 } { 2 } } \| z - w \| _ { \Sigma ^ { - 1 } } .
$$

The diagonal terms vanish, and by symmetry each $( i , j )$ term can be paired with the corresponding $( j , i )$ term. Therefore,

$$
\begin{aligned} { \sum _ { i = 1 } ^ { 3 } \sum _ { j = 1 } ^ { 3 } a _ { i } a _ { j } \left\| z _ { i } - z _ { j } \right\| _ { \Sigma ^ { - 1 } } ^ { \beta } } & { { } = 2 \left[ a _ { 1 } a _ { 2 } \| z _ { 1 } - z _ { 2 } \| _ { \Sigma ^ { - 1 } } ^ { \beta } + a _ { 1 } a _ { 3 } \| z _ { 1 } - z _ { 3 } \| _ { \Sigma ^ { - 1 } } ^ { \beta } + a _ { 2 } a _ { 3 } \| z _ { 2 } - z _ { 3 } \| _ { \Sigma ^ { - 1 } } ^ { \beta } \right] } \\ { } & { { } = 2 \left[ \| z - w \| _ { \Sigma ^ { - 1 } } ^ { \beta } - 2 \left( \frac { 1 } { 2 } \| z - w \| _ { \Sigma ^ { - 1 } } \right) ^ { \beta } - 2 \left( \frac { 1 } { 2 } \| z - w \| _ { \Sigma ^ { - 1 } } \right) ^ { \beta } \right] } \\ { } & { { } = 2 \| z - w \| _ { \Sigma ^ { - 1 } } ^ { \beta } \left( 1 - 2 ^ { 2 - \beta } \right) . } \\ \end{aligned}
$$

The CND inequality would require $1 - 2 ^ { 2 - \beta } \leq 0$ , equivalently $\beta \leq 2 .$ Thus, for $\beta > 2$ , the sum is strictly positive whenever $z \neq w ,$ , which violates the CND inequality for every $\Sigma \succ 0$

Now, we tackle the general case for $\beta   \in   ( 0 , 2 ) ;$ For this, we reproduce a classical result due to Schoenberg [31], using a more modern reference found in Berg [2].

We will be using the concept of a Bernstein function, which is a $\mathcal { C } ^ { \infty }$ function whose derivative is completely monotone. Such functions $\varphi$ admit the Levy-Khinchin representation (Def. 5.1 in [2]):

$$
\varphi ( t ) \; = \; a + b   t + \int _ { 0 } ^ { \infty } \left( 1 - e ^ { - t s } \right) \mu ( d s ) ,
$$

for some $a , b \geq 0$ and a positive measure $\mu$ on $( 0 , \infty )$

Further, note that $\varphi ( t ) = t ^ { \alpha }$ is Bernstein $\forall \alpha \in (0,1]$ (Example on p. 16 in [2]).

Next, we claim that the composition of a Bernstein function and a CND kernel is a CND kernel.

To see this, use the Levy-Khinchin representation. Denote for the CND kernel $g ( z _ { i } , z _ { j } ) \stackrel { \Delta } { = } g _ { i j }$ . By the Levy-Khinchin representation:

$$
\sum _ { i , j } a _ { i } a _ { j } \: \varphi \circ g _ { i j } = \sum _ { i , j } a _ { i } a _ { j } \: \varphi \big ( g _ { i j } \big ) = a \sum _ { i , j } a _ { i } a _ { j } + b \sum _ { i , j } a _ { i } a _ { j } \: g _ { i j } + \int _ { 0 } ^ { \infty } \sum _ { i , j } a _ { i } a _ { j } \big ( 1 - e ^ { - s g _ { i j } } \big ) \: \mu ( d s ) .\tag{38}
$$

Next, we use Schoenberg’s theorem (Thm. 2.2 in [2]):

A function g is $C N D \Leftrightarrow \exp ( - s g )$ is positive definite for all $s > 0 .$

So, denoting $e ^ { - s g _ { i j } }$ as the PD kernel $K _ { s } ( z _ { i } , z _ { j } )$ , we have for the terms in Eq. 38:

$$
\bullet a \textstyle \sum _ { i , j } a _ { i } a _ { j } = a \underbrace { \sum _ { i } a _ { i } } _ { = 0 } \underbrace { \sum _ { j } a _ { j } } _ { = 0 } \leq 0 .
$$

$\textstyle b \sum _ { i , j } a _ { i } a _ { j } g _ { i j } \leq 0$ since $b \geq 0$ and g is CND.

$$
\bullet \textstyle \sum _ { i , j } a _ { i } a _ { j } \big ( 1 - K _ { s } ( z _ { i } , z _ { j } ) \big ) = \underbrace { \Big ( \sum _ { i } a _ { i } \Big ) ^ { 2 } } _ { = 0 } \: - \: \sum _ { i , j } a _ { i } a _ { j } K _ { s } ( z _ { i } , z _ { j } ) \; \leq \; 0 .
$$

Integration of the nonpositive term above $( \forall s )$ with respect to the positive measure $\mu$ is thus non-positive. We thus have that a composition of a Bernstein function and a CND kernel is a CND kernel.

We will first use this to prove that the Mahalanobis norm is a CND kernel for $\beta \in ( 0 , 2 )$ , and thus the corresponding energy score is a proper scoring rule.

Let $\alpha = \beta / 2 \in ( 0 , 1 )$ , and denote $k _ { \beta } = ( k _ { 2 } ) ^ { \alpha }$ , and

$$
k _ { 2 } ( z , w ) \; = \; \| L z - L w \| _ { 2 } ^ { 2 } = \| z - w \| _ { \Sigma ^ { - 1 } } ^ { 2 } ,
$$

where we are using the Cholesky decomposition $\Sigma ^ { - 1 } = L ^ { \top } L .$

Using Schoenberg’s theorem (see above) again, $k _ { 2 }$ is CND as the corresponding factor $e ^ { - s \| u - u ^ { \prime } \| _ { 2 } ^ { 2 } }$ is the well-known PD Gaussian kernel for $u = L z$ and $u ^ { \prime } = L w$

Thus we have $\| z - w \| _ { \Sigma ^ { - 1 } } ^ { \beta } = k _ { \beta } = t ^ { \alpha } \circ k _ { 2 }$ is CND by the composition rule for $\beta \in ( 0 , 2 )$ . Then, following Theorem 4 in Gneiting and Raftery [12], the corresponding scoring rule $( \mathrm { E q . }   9 )$ is proper.

For strict propriety, we reference Theorem 5 in Gneiting and Raftery [12]. It requires the scoring rule to be expressible as:

$$
S ( P , w ) = \mathbb { E } _ { Z \sim P } [ \psi \left( \| Z - w \| _ { 2 } ^ { 2 } \right) ] - \textstyle { \frac { 1 } { 2 } } \mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \mathbb { W } } { \sim } P } [ \psi \left( \| Z - Z ^ { \prime } \| _ { 2 } ^ { 2 } \right) ]
$$

for some $\psi$ continuous on $[ 0 , \infty )$ and $\psi ^ { \prime }$ completely monotone and not constant.

We have, for $T ( z ) = L z$

$$
\| z - w \| _ { \Sigma ^ { - 1 } } ^ { \beta } = \| T ( z ) - T ( w ) \| _ { 2 } ^ { \beta } = \psi \left( \| T ( z ) - T ( w ) \| _ { 2 } ^ { 2 } \right) , \quad \psi ( t ) = t ^ { \beta / 2 }
$$

$\psi ( t ) = t ^ { \beta / 2 }$ is the example given for Theorem 5 in Gneiting and Raftery [12]. Since $T ( z ) = L z$ is invertible, equality of the whitened distributions is equivalent to equality of the original ones, so strictness transfers to the originals. Hence, the Mahalanobis energy score $\dot { \mathbf { 1 } } \mathbf { S } ,$ much like the ordinary energy score, strictly proper for $\beta \in ( 0 , 2 )$

$\beta = 2$ **case for the generalized Gaussian** We show the collapse of the generalized energy distance $D _ { \rho }$ as stated in Cor. 4.3. At $\beta = 2$ the induced discrepancy is $\rho ( z , w ) \stackrel { \sim } { = } \| z - w \| _ { \Sigma ^ { - 1 } } ^ { 2 } ; \stackrel { \sim } { P } ,$ Q have finite second moments throughout (the finite $\rho \cdot$ moment class at $\beta = 2 )$

We use two standard facts. A positive definite reproducing kernel Hilbert space (RKHS) kernel k is said to generate the discrepancy $\rho$ if

$$
\rho ( z , w ) = k ( z , z ) + k ( w , w ) - 2   k ( z , w ) .
$$

First, Theorem 22 in Sejdinovic et al. [32] states that for any generating RKHS kernel, the generalized energy distance equals twice the squared maximum mean discrepancy (MMD):

$$
D _ { \rho } ( P , Q ) = 2 \operatorname { M M D } _ { k } ^ { 2 } ( P , Q ) .
$$

Second, the MMD is the distance between the kernel mean embeddings $\mu _ { P } , \mu _ { Q }$ of the two distributions in the RKHS $\mathcal { H } _ { k }$ (Lemma 4 in Gretton et al. [13]):

$$
\operatorname { M M D } _ { k } ( P , Q ) = \| \mu _ { P } - \mu _ { Q } \| _ { \mathcal { H } _ { k } } ,
$$

where a kernel mean embedding is defined as $\mu _ { P } = \mathbb { E } _ { Z \sim P } \left[ k ( Z , \cdot ) \right]$

The squared Mahalanobis distance is generated by the linear kernel $k ( z , w ) = z ^ { \top } \Sigma ^ { - 1 } w { : }$

$$
k ( z , z ) + k ( w , w ) - 2 \: k ( z , w ) = z ^ { \top } \Sigma ^ { - 1 } z + w ^ { \top } \Sigma ^ { - 1 } w - 2 \: z ^ { \top } \Sigma ^ { - 1 } w = \| z - w \| _ { \Sigma ^ { - 1 } } ^ { 2 } .
$$

Its mean embedding is the ordinary mean, $\mu _ { P } = \mathbb { E } _ { Z \sim P } [ Z ]$ , and the RKHS norm reduces to $\| \cdot \| _ { \Sigma ^ { - 1 } }$ Combining the two facts, the discrepancy collapses to a difference of means:

$$
D _ { \rho } ( P , Q ) = 2 \left\| \mathbb { E } _ { Z \sim P } [ Z ] - \mathbb { E } _ { W \sim Q } [ W ] \right\| _ { \Sigma ^ { - 1 } } ^ { 2 } .
$$

**Proof of Student-t propriety** For the Student-t potential $\mathcal { E } ( u )   =   \log \bigl ( 1 + \| u \| _ { \Sigma ^ { - 1 } } ^ { 2 } \bigr )$ , the noise density is

$$
q _ { \mathcal { E } , c } ( u ) \thinspace = \thinspace \frac { 1 } { Z _ { \mathcal { E } } ( c ) } \thinspace e ^ { - c \thinspace \mathcal { E } ( u ) } \thinspace = \thinspace \frac { 1 } { Z _ { \mathcal { E } } ( c ) } \thinspace ( 1 + \lVert u \rVert _ { \Sigma ^ { - 1 } } ^ { 2 } ) ^ { - c }
$$

for $c \in \Lambda _ { \mathcal { E } } = ( d / 2 , \infty )$ . Setting $u = y - X$ , the matched kernel score is:

$$
S _ { \rho } ( P , y ) \; = \; \mathbb { E } _ { X \sim P } \bigl [ \operatorname { l o g } \bigl ( 1 + \| y - X \| _ { \Sigma ^ { - 1 } } ^ { 2 } \bigr ) \bigr ] \; - \; { \textstyle \frac { 1 } { 2 } } \: \mathbb { E } _ { X , X ^ { \prime } \stackrel { \mathsf { i d } } { \sim } P } \bigl [ \operatorname { l o g } \bigl ( 1 + \| X - X ^ { \prime } \| _ { \Sigma ^ { - 1 } } ^ { 2 } \bigr ) \bigr ] \: .\tag{39}
$$

For propriety, we follow the same approach as above with the composition rule: with $k _ { 2 } ( z , w ) =$ $\| z - w \| _ { \Sigma ^ { - 1 } } ^ { 2 } \mathrm { C N D }$ as above, we have:

$$
\rho ( z , w ) \; = \; \operatorname { l o g } \bigl ( 1 + \| z - w \| _ { \Sigma ^ { - 1 } } ^ { 2 } \bigr ) \; = \; \varphi \circ k _ { 2 } , \quad \varphi ( t ) = \operatorname { l o g } ( 1 + t ) .
$$

$\varphi$ is Bernstein: it is smooth and nonnegative on $[ 0 , \infty )$ , and $\varphi ^ { \prime } ( t ) \: = \: ( 1 \: + \: t ) ^ { - 1 }$ is completely monotone, since $(-1)^{n}\varphi^{(n+1)}(t)=n!(1+t)^{-(n+1)}\geq0$ . Thus $\rho$ is CND by the composition rule, and following Theorem 4 in Gneiting and Raftery [12], the matched kernel score $( \mathrm { E q . }   3 9 )$ is proper.

For strict propriety, we again apply Theorem $5$ in Gneiting and Raftery [12] exactly as for the Mahalanobis energy score. For $\hat { T ( z ) } = L z ;$

$$
\operatorname { l o g } \bigl ( 1 + \| z - w \| _ { \Sigma ^ { - 1 } } ^ { 2 } \bigr ) = \psi \left( \| T ( z ) - T ( w ) \| _ { 2 } ^ { 2 } \right) , \quad \psi ( t ) = \operatorname { l o g } ( 1 + t ) ,
$$

with ψ continuous on $[ 0 , \infty )$ and $\psi ^ { \prime }$ completely monotone and not constant, as verified above; unlike for $\psi ( t ) = t ^ { \beta / 2 }$ , no parameter restriction arises.

**Strict propriety moment restriction for Student-t** In the Student-t case, the general pairwise moment requirement in Prop. 4.2 reduces to the explicit logarithmic moment condition stated in Cor. 4.4.

Using $\rho ( z , w )   =   \psi \left( \| T ( z ) - T ( w ) \| _ { 2 } ^ { 2 } \right)$ as above, Theorem 5 in Gneiting and Raftery [12] gives strict propriety for distributions P with finite pairwise moment $\mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \mathrm { i i d } } { \sim } P } \left[ \rho ( Z , Z ^ { \prime } ) \right]   <   \infty$ . Since $\rho ( z , z ^ { \prime } ) = \mathcal { E } ( z - z ^ { \prime } )$ , this pairwise condition is equivalent to $\mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \stackrel { \stackrel { \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle } } { \mathop { \stackrel { \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle \scriptstyle$ . We show below that this is equivalent to the stated condition $\mathbb { E } _ { Z \sim P } \left[ \mathcal { E } ( Z ) \right] < \infty$

For any $u , v   \in   \mathbb { R } ^ { d }$ , the triangle inequality and $( a   +   b ) ^ { 2 }   \leq   2 a ^ { 2 }   +   2 b ^ { 2 }$ give $1 + \| u + v \| _ { \Sigma ^ { - 1 } } ^ { 2 } \leq$ $4 \left( 1 + \| u \| _ { \Sigma ^ { - 1 } } ^ { 2 } \right) \left( 1 + \| v \| _ { \Sigma ^ { - 1 } } ^ { 2 } \right)$ , hence

$$
\mathcal { E } ( u + v ) \leq \mathcal { E } ( u ) + \mathcal { E } ( v ) + 2 \operatorname { l o g } 2 .
$$

Taking $u = z , v = - z ^ { \prime }$ (with E even) gives $\rho ( z , z ^ { \prime } ) \leq \mathcal { E } ( z ) + \mathcal { E } ( z ^ { \prime } ) + 2 \operatorname { l o g } 2 , \operatorname { s o } \mathbb { E } _ { Z \sim P } \left[ \mathcal { E } ( Z ) \right] < \infty$ implies $\mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \mathrm { i i d } } { \sim } P } \left[ \rho ( Z , Z ^ { \prime } ) \right] < \infty$ . On the other hand, taking $u = z - z ^ { \prime } , v = z ^ { \prime }$ gives

$$
\mathcal { E } ( z ) \leq \rho ( z , z ^ { \prime } ) + \mathcal { E } ( z ^ { \prime } ) + 2 \operatorname { l o g } 2 .
$$

For the converse direction, suppose $\mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \mathrm { i i d } } { \sim } P } [ \rho ( Z , Z ^ { \prime } ) ] < \infty$ . By Fubini’s theorem, there exists a fixed $z _ { 0 } \in \mathbb { R } ^ { d }$ such that

$$
\mathbb { E } _ { Z \sim P } [ \rho ( Z , z _ { 0 } ) ] = \mathbb { E } _ { Z \sim P } [ \mathcal { E } ( Z - z _ { 0 } ) ] < \infty .
$$

Applying the preceding inequality to $Z = ( Z - z _ { 0 } ) + z _ { 0 }$ gives

$$
\mathbb { E } [ \mathcal { E } ( Z ) ] \leq \mathbb { E } [ \mathcal { E } ( Z - z _ { 0 } ) ] + \mathcal { E } ( z _ { 0 } ) + 2 \operatorname { l o g } 2 < \infty .
$$

Thus $\mathbb { E } _ { Z , Z ^ { \prime } \stackrel { \mathrm { i i d } } { \sim } P } \left[ \rho ( Z , Z ^ { \prime } ) \right] < \infty$ also implies $\mathbb { E } _ { Z \sim P } \left[ \mathcal { E } ( Z ) \right] < \infty$

**Verification of the assumptions (A1)-(A4) for Student-t** Since ∇E is bounded, $( \mathrm { A } 2 ) \mathrm { - } ( \mathrm { A } 4 )$ hold for every data distribution $p ;$ we verify this below.

For the Student-t potential $\mathcal { E } ( u ) = \log ( 1 + \| u \| _ { \Sigma ^ { - 1 } } ^ { 2 } )$ , (A1) is exactly the stated restriction $c > d / 2$ Furthermore, the gradient satisfies

$$
\| \nabla \mathcal { E } ( u ) \| = \frac { 2 \| \Sigma ^ { - 1 } u \| } { 1 + \| u \| _ { \Sigma ^ { - 1 } } ^ { 2 } } \leq 2 \| \Sigma ^ { - 1 / 2 } \| _ { \operatorname { o p } } \frac { \| u \| _ { \Sigma ^ { - 1 } } } { 1 + \| u \| _ { \Sigma ^ { - 1 } } ^ { 2 } } \leq \| \Sigma ^ { - 1 / 2 } \| _ { \operatorname { o p } } .
$$

Thus $\mathcal { E }$ is smooth and has bounded gradient, which gives (A3) and $( \mathbf { A } 4 )$ for every data distribution.

It remains to check (A2). Since $q _ { \mathcal { E } , c } \leq Z _ { \mathcal { E } } ( c ) ^ { - 1 }$ and $\nabla q _ { \mathcal { E } , c } = - c   q _ { \mathcal { E } , c } \nabla \mathcal { E }$ , the gradient of the noise density is also bounded by a constant C. By the mean-value theorem, the difference quotients of the noise density in any coordinate direction $e _ { i }$ then satisfy, for all x and all $h \neq 0 ;$

$$
\left| \frac { q _ { \mathcal { E } , c } ( y + h e _ { i } - x ) - q _ { \mathcal { E } , c } ( y - x ) } { h } \right| \; \leq \; C ,
$$

and the constant $C$ is integrable under any data distribution $p .$ Now, (A2) asserts that the generalized Tweedie formula (Eq. 4) holds at $y ,$ and the Stein score is given by $s _ { m } ( y ) \: = \: \nabla _ { y } \operatorname { l o g } m ( y ) \: =$ $\nabla m ( y ) / m ( y )$ . We can thus exchange the gradient with the integral in the convolution by dominated convergence:

$$
\nabla m ( y ) = \nabla _ { y } \int q _ { \mathcal { E } , c } ( y - x ) \thinspace p ( x ) \thinspace d x = \int \nabla q _ { \mathcal { E } , c } ( y - x ) \thinspace p ( x ) \thinspace d x .
$$

Dividing the result by $m ( y )$ and using Bayes’ rule gives:

$$
s _ { m } ( y ) = \frac { 1 } { m ( y ) } \int \nabla q _ { \mathcal { E } , c } ( y - x ) p ( x ) \mathop { } \mathopen { } d x = \mathbb { E } \left[ { \nabla \operatorname { l o g } q _ { \mathcal { E } , c } ( y - X ) \mid Y = y } \right] ,
$$

which is (A2).

## A.4 Appendix for Score Estimation

## A.4.1 Bias-Variance decomposition of the Monte Carlo Score estimator

Let

$$
h _ { \eta } ( y , x ) = - \lambda \Sigma ^ { - 1 } \| y - x \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } ( y - x )\tag{40}
$$

be the clean-conditioned score and

$$
\widehat { s } _ { N } ( y ) = \frac { 1 } { N } \sum _ { i = 1 } ^ { N } h _ { \eta } ( y , X ^ { ( i ) } ) ,
$$

where $X ^ { ( i ) } \stackrel { \mathrm { i i d } } { \sim } P _ { \theta } ( \cdot \mid y )$ for $i = 1 , \ldots , N$ . The conditional error separates exactly as

$$
\begin{aligned} { \mathbb { E } _ { X ^ { ( i ) } \stackrel { \mathsf { i d } } { \sim } P _ { \theta } ( \cdot | y ) } \big [ \| \widehat { s } _ { N } ( y ) - s _ { m } ( y ) \| _ { 2 } ^ { 2 } \big ] } & { { } = \big \| \mathbb { E } _ { X \sim P _ { \theta } ( \cdot | y ) } [ h _ { \eta } ( y , X ) ] - s _ { m } ( y ) \big \| _ { 2 } ^ { 2 } } \\ { } & { { } \quad + \frac { 1 } { N } \operatorname { t r } \operatorname { C o v } _ { X \sim P _ { \theta } ( \cdot | y ) } ( h _ { \eta } ( y , X ) ) . } \\ \end{aligned}\tag{41}
$$

To see this, let $\mu _ { \theta } ( y ) = \mathbb { E } _ { X \sim P _ { \theta } ( \cdot | y ) } [ h _ { \eta } ( y , X ) ]$ . Conditional i.i.d. sampling gives

$$
\mathbb { E } _ { X ^ { ( i ) } \stackrel { \mathsf { i i d } } { \sim } P _ { \theta } ( \cdot | y ) } [ \widehat { s } _ { N } ( y ) ] = \mu _ { \theta } ( y )
$$

and

$$
\operatorname { C o v } _ { X ^ { ( i ) } \overset { \mathsf { i i d } } { \sim } P _ { \theta } ( \cdot | y ) } ( \widehat { s } _ { N } ( y ) ) = \textstyle \frac { 1 } { N } \operatorname { C o v } _ { X \sim P _ { \theta } ( \cdot | y ) } ( h _ { \eta } ( y , X ) ) .
$$

Expanding the squared error around $\mu _ { \theta } ( y )$ gives

$$
\begin{aligned} { } & { { } \mathbb { E } _ { X ^ { ( i ) } \overset { \mathbb { W } } { \sim } P _ { \theta } ( \cdot | y ) } \big [ \| \widehat { s } _ { N } ( y ) - s _ { m } ( y ) \| _ { 2 } ^ { 2 } \big ] } \\ { } & { { } \quad = \mathbb { E } _ { X ^ { ( i ) } \overset { \mathbb { W } } { \sim } P _ { \theta } ( \cdot | y ) } \Big [ \| \widehat { s } _ { N } ( y ) - \mu _ { \theta } ( y ) \| _ { 2 } ^ { 2 } \Big ] + \| \mu _ { \theta } ( y ) - s _ { m } ( y ) \| _ { 2 } ^ { 2 } } \\ { } & { { } \quad + 2 \mathbb { E } _ { X ^ { ( i ) } \overset { \mathbb { W } } { \sim } P _ { \theta } ( \cdot | y ) } \Big [ ( \widehat { s } _ { N } ( y ) - \mu _ { \theta } ( y ) ) ^ { \top } ( \mu _ { \theta } ( y ) - s _ { m } ( y ) ) \Big ] } \\ { } & { { } \quad = \operatorname { t r } \operatorname { C o v } _ { X ^ { ( i ) } \overset { \mathbb { W } } { \sim } P _ { \theta } ( \cdot | y ) } \big ( \widehat { s } _ { N } ( y ) \big ) + \| \mu _ { \theta } ( y ) - s _ { m } ( y ) \| _ { 2 } ^ { 2 } } \\ { } & { { } \quad + 2 \underbrace { \Big ( \mathbb { E } _ { X ^ { ( i ) } \overset { \mathbb { W } } { \sim } P _ { \theta } ( \cdot | y ) } \big [ \widehat { s } _ { N } ( y ) \big ] - \mu _ { \theta } ( y ) \Big ) ^ { \top } } _ { \equiv \mu _ { \theta } ( y ) - \mu _ { \theta } ( y ) = 0 } ( \mu _ { \theta } ( y ) - s _ { m } ( y ) ) } \\ { } & { { } \quad = \| \mu _ { \theta } ( y ) - s _ { m } ( y ) \| _ { 2 } ^ { 2 } + \frac { 1 } { N } \operatorname { t r } \operatorname { C o v } _ { X \sim P _ { \theta } ( \cdot | y ) } ( h _ { \eta } ( y , X ) ) . } \\ \end{aligned}
$$

The first term is the squared bias from the learned posterior and does not depend on N. The second term is posterior Monte Carlo variance and decays as $1 / N$ . It requires $\beta \tilde { > } 1 - d / 2 \colon \| h _ { \eta } ( y , x ) \| _ { 2 } ^ { 2 }$ scales as $\| y - x \| _ { 2 } ^ { 2 ( \beta - 1 ) }$ near $x = y ,$ hence the covariance can be infinite in 1 dimension.

## A.4.2 Empirical Score Comparisons

**Estimators and evaluation.** As a reminder, we compare three approaches:

• the posterior route uses the identity directly in conjunction with samples from the denoising posterior, averaging the known clean-conditioned score $h _ { \eta } ( y , X )$ (Eq. 40) over 192 draws.

• ET-DSM learns a neural network $s _ { \theta } ( y , \eta )$ by regressing against $h _ { \eta } ( Y , X )$ using clean–noisy pairs.

• Hyvärinen score matching uses a similar neural architecture but trains on noisy data alone. While in principle it does not require the noise parameters as an input (cf. Sec. 5.2), we condition the network on the noise parameters to reuse it across experiments (i.e., not have to retrain it in each setting).

**Noise magnitude.** All comparisons in this appendix use the five-parameter generalized Gaussian noise of Sec. 5.1, $\eta = \left( \beta , \lambda , \sigma , u , v \right)$ with $\Sigma = \widetilde { \sigma ^ { 2 } } S ( u , v )$ , on the two-dimensional Eight-Gaussians data. The scale σ alone does not determine how far the noise displaces an observation, since the displacement also depends on $\beta$ and λ. To compare parameter combinations at equal noise strength, we use the per-coordinate root mean square (RMS) displacement of a noise draw $r _ { \eta } ;$

$$
c _ { \beta , d } ^ { 2 } = \frac { \beta ^ { 2 / \beta }   \Gamma ( ( d + 2 ) / \beta ) } { d   \Gamma ( d / \beta ) } , \qquad \rho = c _ { \beta , d }   \sigma , \qquad r _ { \eta } = \rho   \lambda ^ { - 1 / \beta } ,\tag{42}
$$

where $d$ is the ambient dimension, here $d = 2 .$ We call $\rho ,$ the value of $r _ { \eta }$ at $\lambda = 1$ , the reference RMS; it is the magnitude coordinate on which the five-parameter models are conditioned (App. A.8). In the experimental appendices and figures, $\rho$ denotes this scalar, unrelated to the kernel discrepancy of Sec. $4 ,$ as should be apparent from context.

**Noise-parameter combinations and ground truth.** The sweeps of Table 1 vary one parameter at a time around the default combination $( \beta , \lambda , \sigma , u , v ) \quad = \quad ( 1 . 4 ,   1 . 8 ,   0 . 4 5 ,   0 ,   0 . 6 )$ $\beta \quad \in \quad \{ 1 . 3 , 1 . 5 , 1 . 7 5 , 2 \} , \quad \lambda \quad \in \quad \{ 1 , 1 . 4 , 1 . 8 , 2 . 5 \} , \quad \sigma \quad \in \quad \{ 0 . 1 , \dot { 0 . 2 5 } , \dot { 0 . 4 5 } , 0 . 7 5 \}$ , and $u , v \in$ $\{ - 0 . 6 , \dot { - } 0 . 3 , 0 , 0 . 3 , 0 . 6 \}$ , where the other coordinate is held at 0 while u or v is swept. All combinations are specified through the reference RMS $\rho$ and converted to σ at the combination’s $\beta ;$ the $\beta$ sweep therefore holds $\rho = 0 . 5 7 0$ fixed while the tail shape changes, and the magnitude sweep $\rho \in \{ 0 . 1 3 , 0 . 3 2 , 0 . 5 7 , 0 . 9 5 \}$ is reported as $\sigma \in \{ 0 . 1 , 0 . 2 5 , \bar { 0 . 4 5 } , 0 . 7 5 \bar { \} }$ at $\beta = 1 . 4$ . In total there are 22 parameter combinations with 192 noisy observations each.

When the noise is Gaussian, the noised score is analytic. This is not the case for generalized Gaussian noise, so to obtain a high-quality reference for evaluation we construct a numerical ground truth by importance sampling from the clean data distribution: a bank of 160,000 clean particles is reweighted by the generalized Gaussian likelihood at the observation, and the ground-truth score is the weighted average of the clean-conditioned score $h _ { \eta } \; ( \mathrm { E q . } \; 4 0 )$ over the bank. The bank is split into two independent halves. The ground truth is the average of the two half-bank estimates, and the NMSE between the halves, reported as the ground-truth disagreement in Table 1, measures the precision of the ground truth itself. The posterior route averages 192 posterior draws per observation. The direct estimators are evaluated at the same parameter combinations with the same number of observations and the same bank size, but with separately generated observations and ground truths, so Table 6 lists the ground-truth precision of each evaluation.

**Accuracy across the sweeps.** Figure 3 shows NMSE and cosine similarity at every parameter combination, which is the data behind the means presented in Table 1 in the main text. ET-DSM has the lowest NMSE in every sweep, followed by Hyvärinen score matching and then the posterior route. The three estimators agree in direction and magnitude: the sweep-mean cosine similarity exceeds 0.95 for every estimator, and the norm ratios lie within a few percent of one (Table 4). The largest error of the posterior route occurs at the smallest scale $\sigma = 0 . 1$ , where the importance-sampled ground truth is also least precise (Table 6): as the noise shrinks, the posterior concentrates on few bank particles, the effective sample size drops, and the two half-bank estimates disagree by an NMSE far larger than at the other combinations. As noted in the main text, while the two direct estimators were ensured to be well-trained in order for a maximally rigorous comparison (see Training of the direct estimators below), no such procedure was done for the posterior, so its slightly lower accuracy might be due to undertraining.

We can also compare the posterior model draws and the importance posterior directly. Table 5 reports the error of the posterior mean, the ratio of the posterior covariance traces, the total variation distance between the assignments of posterior mass to the nearest mixture centers, and the energy distance between the two posteriors, together with its excess over the energy distance between two independent resamples of the importance posterior. The results show that the learned posterior is centered and assigns modes correctly; its remaining error is a mild overdispersion (trace ratio 1.04–1.11), consistent with the nonzero score NMSE that the posterior route retains as $N \to \infty$ (Table 9) and pointing to mild undertraining.

**Noise-magnitude range.** The sweeps above span less than one decade of noise magnitude. Figure 4 supplements this by evaluating the posterior route over three decades, using the isotropic Gaussian and generalized Gaussian noise with the remaining parameters fixed. Cosine similarity dips at intermediate magnitudes, with the dip confined to the observations whose ground-truth score has below-median norm: where the ground-truth score is small, a small absolute error produces a large angular error, and the score NMSE in this region stays at or below 0.010. Replacing the learned posterior by the exact one (analytic for Gaussian noise, importance-sampled for generalized Gaussian noise) reproduces the dip (Table 7), which places the responsibility in the Monte Carlo estimate at those observations rather than in the learned model. At the smallest magnitudes, shaded gray, the half-bank ground-truth NMSE exceeds 0.01 and the comparison is thus limited by the ground truth.

![](images/page_24_chart_0.jpg)

Figure 3: Score NMSE (top, logarithmic scale) and cosine similarity (bottom) of the three estimators at every parameter combination. Error bars are sample SDs across two training seeds. The dotted gray curves show the half-bank ground-truth NMSE for the posterior evaluation.

| Sweep | ET posterior | ET-DSM | Hyvärinen |
| --- | --- | --- | --- |
| β | 0.970 ± 0.011 | 0.989 ± 0.002 | 0.985 ± 0.013 |
| λ | 0.989 ± 0.003 | 1.003 ± 0.001 | 1.006 ± 0.005 |
| σ | 1.036 ± 0.013 | 0.990 ± 0.003 | 0.982 ± 0.001 |
| u | 0.987 ± 0.003 | 0.991 ± 0.002 | 0.991 ± 0.006 |
| v | 0.998 ± 0.003 | 0.995 ± 0.003 | 0.995 ± 0.003 |

Table 4: Ratio of mean estimated-score norm to mean ground-truth score norm. Values are means ± sample SDs across training seeds after equal averaging within each sweep.

| Sweep | Mean MSE Trace ratio Mode TV ED ED SD ED excess |
| --- | --- |
| β | 0.0057 ± 0.0012 1.112 ± 0.033 0.044 ± 0.004 0.0127 ± 0.0008 0.0256 ± 0.0018 0.0129 ± 0.0008 |
| λ | 0.0042 ± 0.0003 1.042 ± 0.001 0.043 ± 0.002 0.0087 ± 0.0006 0.0170 ± 0.0011 0.0088 ± 0.0006 |
| σ | 0.0037 ± 0.0004 1.046 ± 0.007 0.029 ± 0.002 0.0066 ± 0.0009 0.0164 ± 0.0053 0.0069 ± 0.0009 |
| u | 0.0042 ± 0.0004 1.051 ± 0.008 0.034 ± 0.001 0.0092 ± 0.0005 0.0274 ± 0.0000 0.0094 ± 0.0005 |
| v | 0.0035 ± 0.0004 1.045 ± 0.009 0.032 ± 0.002 0.0067 ± 0.0009 0.0168 ± 0.0025 0.0068 ± 0.0009 |

Table 5: Posterior diagnostics of the learned posterior against the importance posterior, means ± sample SDs across training seeds. Mean MSE is the squared error of the posterior mean; trace ratio is the ratio of mean posterior covariance traces; mode TV is the total variation distance between nearest-mixture-center assignments. ED is the unbiased energy distance from the learned to the importance posterior, evaluated at 48 observations per parameter combination; ED SD is its standard deviation across those observations. ED excess subtracts the ED between two ground-truth resamples of Table 6.

**Training of the direct estimators.** ET-DSM and Hyvärinen score matching share the architecture, initialization, and data stream described in App. A.8. With the factor $\frac { 1 } { 2 }$ included by convention, the objectives at a fixed parameter combination η are

$$
\begin{aligned} { } & { { } D _ { \eta } ( \theta ) = \textstyle \frac { 1 } { 2 } \mathcal { L } _ { \operatorname { E T - D S M } } ( \theta ; \eta ) , } \\ { } & { { } H _ { \eta } ( \theta ) = \mathbb { E } _ { Y \sim m _ { \eta } } [ \textstyle \frac { 1 } { 2 } \| s _ { \theta } ( Y , \eta ) \| _ { 2 } ^ { 2 } + \operatorname { d i v } _ { Y } s _ { \theta } ( Y , \eta ) ] , } \\ \end{aligned}\tag{43}
$$

with $\mathcal { L } _ { \mathrm { E T - D S M } }$ from Eq. 25 and $m _ { \eta } = p * q _ { \eta }$ the noisy marginal.

<table><tr><td></td><td colspan="2">Split ground-truth NMSE</td><td colspan="2">Importance ESS</td><td rowspan="2">Ground-truth ED</td></tr><tr><td>Sweep</td><td>Posterior</td><td>Direct</td><td>Median</td><td>Minimum</td></tr><tr><td>β</td><td>0.0003</td><td>0.0003</td><td>14, 713</td><td>4,581</td><td> $- 0 . 0 0 0 2 \pm 0 . 0 0 2 9$ </td></tr><tr><td>λ</td><td>0.0003</td><td>0.0003</td><td>14,491</td><td>5,906</td><td> $- 0 . 0 0 0 2 \pm 0 . 0 0 2 9$ </td></tr><tr><td>σ</td><td>0.0092</td><td>0.0111</td><td>10,965</td><td>4,291</td><td> $- 0 . 0 0 0 3 \pm 0 . 0 0 2 0$ </td></tr><tr><td>u</td><td>0.0003</td><td>0.0003</td><td>14, 523</td><td>5,277</td><td> $- 0 . 0 0 0 2 \pm 0 . 0 0 2 7$ </td></tr><tr><td>v</td><td>0.0003</td><td>0.0002</td><td>14,307</td><td></td><td> $5 , 4 7 5 \mathrm { ~  ~ { ~ - } 0 . 0 0 0 1 \pm 0 . 0 0 2 7 ~ }$ </td></tr></table>

Table 6: Ground-truth diagnostics averaged over parameter combinations within each sweep. Split ground-truth NMSE is the NMSE between the two independent half-bank score estimates, for the posterior and the direct evaluations. ESS columns average the per-combination median and minimum importance effective sample sizes of the posterior evaluation. Ground-truth ED is the energy distance between independent resamples of the importance posterior; the value after ± is the average within-combination SD over observations.

![](images/page_25_chart_2.jpg)

![](images/page_25_chart_3.jpg)

![](images/page_25_chart_4.jpg)

![](images/page_25_chart_5.jpg)

Figure 4: Posterior-route score cosine (left two panels) and score NMSE (right two panels) against noise magnitude for isotropic Gaussian and generalized Gaussian noise. Cosine is shown over all observations and separately split into cases where the corresponding ground truth is above- or below-median in norm. Error bars are standard deviations across two independently trained posterior models. Gray shading marks magnitudes at which the half-bank ground-truth NMSE exceeds 0.01.

| Noise | Posterior | NMSE | Cosine (all) | Cosine (high norm) | Cosine (low norm) |
| --- | --- | --- | --- | --- | --- |
| Gaussian, σ = 1.260 | learned | 0.0054 | 0.867 | 0.999 | 0.732 |
| Gaussian, σ = 1.260 | exact | 0.0055 | 0.875 | 0.999 | 0.752 |
| Generalized, σ = 2.277 | learned | 0.0046 | 0.919 | 0.999 | 0.836 |
| Generalized, σ = 2.277 | importance-sampled | 0.0036 | 0.904 | 1.000 | 0.809 |

Table 7: Cosine-dip control at the dip location of Fig. 4, with N = 192 posterior draws per observation. “Learned” is the five-parameter posterior model; “exact” and “importance-sampled” draw from the true posterior and apply the same Monte Carlo score estimator. “High/low norm” correspond to the same two cases as in Fig. 4.

Each minibatch draws one parameter combination from the law used to train the five-parameter Eight-Gaussians posterior (App. A.8). The objectives are averaged over combinations with the weight $r _ { \eta } ^ { 2 }$ in order for the small-noise cases not to dominate the loss.

Both objectives have known population minima, so we can ensure that the training has converged. Let $s _ { \eta }   =   \nabla \log m _ { \eta }$ be the noisy score, $I _ { \eta } { = } \mathbb { E } _ { Y \sim m _ { \eta } } [ \| s _ { \eta } ( Y ) \| _ { 2 } ^ { 2 } ]$ its expected squared norm, and $C _ { \eta } \: = \: \mathbb { E } _ { X \sim p , \: Y \sim q _ { \eta } ( \cdot | X ) } [ \| h _ { \eta } ( Y , X ) \| _ { 2 } ^ { 2 } ]$ that of the clean-conditioned score (Eq. 40). Under the integration-by-parts conditions of score matching, we get [15; 45]:

$$
\begin{aligned} { H _ { \eta } ^ { * } } & { { } = - I _ { \eta } / 2 , \qquad D _ { \eta } ^ { * } = ( C _ { \eta } - I _ { \eta } ) / 2 , } \\ { H _ { \eta } ( \theta ) - H _ { \eta } ^ { * } } & { { } = D _ { \eta } ( \theta ) - D _ { \eta } ^ { * } = \frac { 1 } { 2 } \mathbb { E } _ { Y \sim m _ { \eta } } [ \| s _ { \theta } ( Y , \eta ) - s _ { \eta } ( Y ) \| _ { 2 } ^ { 2 } ] , } \\ \end{aligned}\tag{44}
$$

so both objectives exceed their minima by half the mean squared score error, and this excess divided by $I _ { \eta } / 2$ is the score NMSE at that combination. For the two-dimensional generalized Gaussian,

$$
C _ { \eta } = \frac { \lambda ^ { 2 } \operatorname { t r } ( S ^ { - 1 } ) } { 2 \sigma ^ { 2 } } \left( \frac { \beta } { \lambda } \right) ^ { 2 - 2 / \beta } \frac { 1 } { \Gamma ( 2 / \beta ) } ,
$$

![](images/page_26_chart_0.jpg)

while $I _ { \eta }$ is estimated on the validation set from the inner product of the two half-bank ground-truth scores. Validation is evaluated every 2,000 updates. We can thus evaluate the theoretical minima from Eq. 44 and perform the same weighted average as for the loss to obtain a loss floor in Fig. 5. The validation curves settle near their floors, and the final relative gaps are between 1% and 5% (Table 8), so (at least at the chosen validation parameter values) the two network sets are near-optimally trained. The minibatch training losses are variable as each minibatch draws a new parameter combination with its own population minimum.

Figure $5 \colon r _ { \eta } ^ { 2 } ,$ -weighted training (top) and fixed-validation (bottom) objectives for the two direct estimators. Faint curves are logged minibatch losses; solid training curves are trailing means over 20 logged batches. Validation uses eight fixed parameter combinations per seed, with 1,024 observations per combination. Dashed lines are the estimated population floors.

| Estimator | Seed | Final loss | Estimated floor | Relative gap |
| --- | --- | --- | --- | --- |
| ET-DSM | 42 | 0.7871 | 0.7731 | 2.0% |
| ET-DSM | 43 | 0.8711 | 0.8652 | 1.0% |
| Hyvärinen | 42 | -0.6439 | -0.6790 | 5.2% |
| Hyvärinen | 43 | -0.5965 | -0.6098 | 2.2% |

Table 8: Final weighted validation losses and estimated population floors.

**Compute Budgets.** The three estimators share the clean distribution and the noise-parameter law above. Each direct estimation network is trained on 327.68 million fresh clean–noisy pairs under 80,000 draws of the parameter combination; the posterior model, which is also the model behind the diffusion experiments of App. A.6.1, was trained on 22.4 billion pairs under 560,000 draws of the parameter combination. Naturally, the networks are not comparable, as the direct estimation networks estimate the score alone, while we use the same posterior network for all three presented applications. For the posterior route, Eq. 41 separates the error at an observation into the squared bias of the learned posterior, which additional draws do not reduce, and the Monte Carlo variance, which decays as $\bar { 1 / N }$ . Table 9 holds the two trained posteriors (i.e., two random seeds) fixed at the default parameter combination and measures the error over nine posterior sample budgets, with ten repetitions per model.

Fitting $a + b / N$ jointly over the nine posterior sample budgets gives an NMSE floor $a   =   0 . 0 2 3$ and slope $b \overset { \cdot } { = } 1 . 4 1$ . The two models have nearly identical slopes (1.409 and 1.406) and different floors (0.017 and 0.029), matching the separation in Eq. 41 between posterior variance and per-model approximation bias (which differs between model instances).

| Posterior samples N | Score NMSE ↓ | Score cosine ↑ |
| --- | --- | --- |
| 1 | 1.446 ± 0.110 | 0.574 ± 0.039 |
| 2 | 0.698 ± 0.061 | 0.681 ± 0.034 |
| 4 | 0.368 ± 0.052 | 0.780 ± 0.041 |
| 8 | 0.196 ± 0.018 | 0.856 ± 0.025 |
| 16 | 0.112 ± 0.012 | 0.909 ± 0.016 |
| 32 | 0.071 ± 0.010 | 0.938 ± 0.013 |
| 64 | 0.050 ± 0.008 | 0.961 ± 0.009 |
| 128 | 0.039 ± 0.006 | 0.973 ± 0.007 |
| 256 | 0.034 ± 0.006 | 0.980 ± 0.005 |

![](images/page_27_chart_1.jpg)

Table 9: Score accuracy versus posterior draw budget. Left: score NMSE and cosine similarity versus the number of posterior draws per observation; the standard deviations are over 20 model– repetition units from two independently trained models: ten repetitions per model. Right: per-model score NMSE over the same budgets with the pooled $a + b / N$ fit (dashed); error bars are per-model.

**Clean score fields.** Fig. 6 presents the approximate clean score field obtained via the Richardson extrapolation (Sec. 5.1) and the analytic ground truth. We use two MLP-based Engression posteriors [35], conditioned on log σ and trained over $\sigma \in [ 0 . 0 1 , 1 0 ]$ , for isotropic Gaussian $\widetilde{(} \beta , \lambda ) = \widetilde{(} 2 , 1 )$ and generalized Gaussian $\bar { ( } \beta , \lambda )   =   ( 1 . 4 , 1 . 8 )$ noise. The Richardson pair $\left( \varepsilon _ { 1 } , \varepsilon _ { 2 } \right)$ is the adjacent pair from that training-range noise grid with the lowest clean-score MSE. As the models were not trained to target the small-noise regime, the comparison is mostly qualitative.

![](images/page_27_image_5.jpg)

Figure 6: Clean data score fields for the Eight-Gaussians dataset. Top: Gaussian, bottom: generalized Gaussian noise. In each row, the left panel shows the analytic ground-truth clean field, and the right panel shows the field obtained via Richardson extrapolation.

![](images/page_28_image_0.jpg)

Figure 7: Residual magnitudes for the clean score-field comparison in Fig. 6. Left: Gaussian, and right: generalized Gaussian noise. The color encodes log $( 1 + \| \widehat { s } _ { \operatorname { R E } } ( y ) - \nabla _ { y } \operatorname { l o g } p ( y ) \| )$ .

## A.4.3 Derivations

**Small-noise limit.** First, Cor. 4.3 holds for any choice of parameters $( \beta , \lambda , \Sigma )$ . The Mahalanobis metric reduces to the Euclidean one in whitened coordinates:

$$
\| u \| _ { \Sigma ^ { - 1 } } ^ { \beta } = \| \Sigma ^ { - 1 / 2 } u \| _ { 2 } ^ { \beta } .
$$

Now write $\Sigma = \varepsilon ^ { 2 } \Sigma _ { 0 }$ . For the generalized Gaussian distribution,

$$
q _ { \varepsilon } ( u ) \; \propto \; \operatorname { e x p } \Big ( - \frac { \lambda } { \beta \: \varepsilon ^ { \beta } } \; \| \Sigma _ { 0 } ^ { - 1 / 2 } u \| _ { 2 } ^ { \beta } \Big ) ,\tag{45}
$$

and $\| u \| _ { \Sigma ^ { - 1 } } = \varepsilon ^ { - 1 } \| \Sigma _ { 0 } ^ { - 1 / 2 } u \| _ { 2 }$ . Let $P _ { \varepsilon } ( \cdot \mid Y = y )$ denote the posterior induced by the clean density $p$ and noising density $q _ { \varepsilon }$ , and let $m _ { \varepsilon } = p * q _ { \varepsilon }$ . The Energy-Tweedie identity gives

$$
s _ { m _ { \varepsilon } } ( y ) = - \frac { \lambda } { \beta } \; \frac { 1 } { \varepsilon ^ { \beta } } \nabla _ { y } ^ { \operatorname { P D } } \; \mathbb { E } _ { X \sim P _ { \varepsilon } ( \cdot | Y = y ) } [ \| \Sigma _ { 0 } ^ { - 1 / 2 } ( X - y ) \| _ { 2 } ^ { \beta } ] .\tag{46}
$$

This can be approximated via Monte Carlo samples from a trained posterior $X ^ { ( k ) } \sim \widehat { P } _ { \theta , \varepsilon } ( \cdot \mid Y = y )$

$$
\widehat { s } _ { \varepsilon } ( y ) = - \frac { \lambda } { \beta \: \varepsilon ^ { \beta } } \nabla _ { y } ^ { \operatorname { P D } } \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \left\| \Sigma _ { 0 } ^ { - 1 / 2 } \left( X ^ { ( k ) } - y \right) \right\| _ { 2 } ^ { \beta } ,\tag{47}
$$

(or equivalently using Eq. 23 if one does not wish to use automatic differentiation).

For the limiting clean score, assume $p ( y ) > 0 , p$ is differentiable in a neighborhood of $y ,$ and the scaled kernels $q _ { \varepsilon }$ form an approximate identity for both $p$ and $\nabla p$ at $y ;$

$$
( p * q _ { \varepsilon } ) ( y ) \to p ( y ) , \qquad ( \nabla p * q _ { \varepsilon } ) ( y ) \to \nabla p ( y ) .
$$

A basic sufficient condition is continuity of $p$ and $\nabla p$ near $y ,$ together with a dominated-convergence condition allowing convolution with the generalized-Gaussian tails. Under these conditions,

$$
\nabla _ { y } m _ { \varepsilon } ( y ) = \nabla _ { y } ( p * q _ { \varepsilon } ) ( y ) = ( \nabla p * q _ { \varepsilon } ) ( y ) \to \nabla p ( y ) ,
$$

while $m _ { \varepsilon } ( y ) \to p ( y ) > 0$ . Therefore

$$
s _ { m _ { \varepsilon } } ( y ) = \nabla _ { y } \operatorname { l o g } m _ { \varepsilon } ( y ) = \frac { \nabla _ { y } m _ { \varepsilon } ( y ) } { m _ { \varepsilon } ( y ) } \longrightarrow \frac { \nabla _ { y } p ( y ) } { p ( y ) } = \nabla _ { y } \operatorname { l o g } p ( y ) .
$$

Combining this with Eq. 46 gives the small-noise clean-score limit used in Sec. 5.1. The stronger $\mathcal { C } ^ { 7 }$ condition used for the Richardson expansion below should be read together with this dominatedconvergence condition when the expansion is exchanged with the integral.

**Richardson error order.** The Richardson extrapolation estimator $( \mathrm { E q . } ~ 2 6 )$ is defined for two small $\varepsilon _ { 1 } , \varepsilon _ { 2 }$ such that $\varepsilon _ { 1 } = a \varepsilon , \varepsilon _ { 2 } = b \varepsilon , \quad a , b > 0 , a \neq b , \varepsilon \ll 1$ and assuming the same regularity and $\dot { p \in \mathcal { C } ^ { 7 } }$ around $y .$

Note that $q _ { \varepsilon } ;$

$$
q _ { \varepsilon } ( u ) \: \propto \: \operatorname { e x p } \Big ( - \frac { \lambda } { \beta \: \varepsilon ^ { \beta } } \: \| \Sigma _ { 0 } ^ { - 1 / 2 } u \| _ { 2 } ^ { \beta } \Big )
$$

is: a) symmetric: $q _ { \varepsilon } ( u ) = q _ { \varepsilon } ( - u )$ , and b), in the scale family:

$$
q _ { \varepsilon } ( \varepsilon u ) \propto \operatorname { e x p } \Big ( - \frac { \lambda } { \beta \; \varepsilon ^ { \beta } } \: \| \Sigma _ { 0 } ^ { - 1 / 2 } \varepsilon u \| _ { 2 } ^ { \beta } \Big ) = \operatorname { e x p } \Big ( - \frac { \lambda } { \beta \; \varepsilon ^ { \beta } } \varepsilon ^ { \beta } \: \| \Sigma _ { 0 } ^ { - 1 / 2 } u \| _ { 2 } ^ { \beta } \Big ) = \operatorname { e x p } \Big ( - \frac { \lambda } { \beta } \: \| \Sigma _ { 0 } ^ { - 1 / 2 } u \| _ { 2 } ^ { \beta } \Big )
$$

For the normalization constant $\begin{array} { r } { Z _ { \varepsilon } = \int _ { \mathbb { R } ^ { d } } \exp \left( - \frac { \lambda } { \beta \varepsilon ^ { \beta } } \left\| \Sigma _ { 0 } ^ { - 1 / 2 } z \right\| _ { 2 } ^ { \beta } \right) } \end{array}$ dz, we have after changing the variables $\begin{array} { r } { z = \varepsilon v , d z = \left| \operatorname* { d e t } \left( \frac { \partial z } { \partial v } \right) \right| d v = \left| \operatorname* { d e t } \dot { ( \varepsilon I _ { d } ) } \right| d v = \varepsilon ^ { d } d v . } \end{array}$

$$
Z _ { \varepsilon } = \varepsilon ^ { d } \int _ { \mathbb { R } ^ { d } } \operatorname { e x p } \left( - \frac { \lambda } { \beta } \left\| \Sigma _ { 0 } ^ { - 1 / 2 } v \right\| _ { 2 } ^ { \beta } \right) d v = \varepsilon ^ { d } Z _ { * } ,
$$

where

$$
Z _ { * } \overset { \Delta } { = } \int _ { \mathbb { R } ^ { d } } \operatorname { e x p } \left( - \frac { \lambda } { \beta } \left\Vert \Sigma _ { 0 } ^ { - 1 / 2 } v \right\Vert _ { 2 } ^ { \beta } \right) d v .
$$

The noisy marginal is, by definition:

$$
m _ { \varepsilon } ( y ) = ( p * q _ { \varepsilon } ) ( y ) = \int p ( x ) \thinspace q _ { \varepsilon } ( y - x ) \thinspace d x .
$$

Applying the change of variables $x = y - \varepsilon u$ , so $d x = \varepsilon ^ { d } d u ;$

$$
m _ { \varepsilon } ( y ) = \varepsilon ^ { d } \int p ( y - \varepsilon u )   q _ { \varepsilon } ( \varepsilon u )   d u .
$$

Using the scaling relations established above, the rescaled weight

$$
w ( u ) \stackrel { \Delta } { = } \varepsilon ^ { d } q _ { \varepsilon } ( \varepsilon u ) = Z _ { * } ^ { - 1 } \operatorname { e x p } \left( - \frac { \lambda } { \beta } \| \Sigma _ { 0 } ^ { - 1 / 2 } u \| _ { 2 } ^ { \beta } \right)
$$

is independent of ε, and is even:

$$
w ( u ) = w ( - u ) .
$$

Assume $p ( y ) > 0$ and $p \in \mathcal { C } ^ { 7 }$ near $y ,$ with the dominated-convergence condition from above. As the generalized Gaussian has finite moments for all polynomial orders [9], the same holds for $w .$ Thus, we have the following expansion for $p$ for small increments εu:

$$
p ( y - \varepsilon u ) = \sum _ { k = 0 } ^ { 5 } \frac { ( - \varepsilon ) ^ { k } } { k ! } ( u ^ { \top } \nabla _ { y } ) ^ { k } p ( y ) \; + \; \mathcal { O } ( \varepsilon ^ { 6 } \| u \| ^ { 6 } ) .
$$

Integrating against $w ( u )$ du in the expression for the noisy marginal, all odd-order terms vanish by symmetry of w, hence

$$
m _ { \varepsilon } ( y ) = p ( y ) + \varepsilon ^ { 2 } A _ { 2 } ( y ) + \varepsilon ^ { 4 } A _ { 4 } ( y ) + \mathcal { O } ( \varepsilon ^ { 6 } ) ,
$$

where

$$
A _ { 2 } ( y ) = \frac { 1 } { 2 } \int ( u ^ { \top } \nabla _ { y } ) ^ { 2 } p ( y ) \mathop { w ( u ) } { d } u , \qquad A _ { 4 } ( y ) = \frac { 1 } { 2 4 } \int ( u ^ { \top } \nabla _ { y } ) ^ { 4 } p ( y ) \mathop { w ( u ) } { d } u .
$$

Therefore

$$
\nabla _ { y } m _ { \varepsilon } ( y ) = \nabla _ { y } p ( y ) + \varepsilon ^ { 2 } \nabla _ { y } A _ { 2 } ( y ) + \varepsilon ^ { 4 } \nabla _ { y } A _ { 4 } ( y ) + \mathcal { O } ( \varepsilon ^ { 6 } ) ,
$$

and so

$$
s _ { m _ { \varepsilon } } ( y ) = \nabla _ { y } \operatorname { l o g } m _ { \varepsilon } ( y ) = \frac { \nabla _ { y } m _ { \varepsilon } ( y ) } { m _ { \varepsilon } ( y ) } = \nabla _ { y } \operatorname { l o g } p ( y ) + \varepsilon ^ { 2 } B _ { 2 } ( y ) + \varepsilon ^ { 4 } B _ { 4 } ( y ) + O ( \varepsilon ^ { 6 } ) ,
$$

for some vector fields $B _ { 2 } , B _ { 4 }$

To find these, we can write:

$$
m _ { \varepsilon } ( y ) = p ( y ) \left( 1 + \varepsilon ^ { 2 } \frac { A _ { 2 } ( y ) } { p ( y ) } + \varepsilon ^ { 4 } \frac { A _ { 4 } ( y ) } { p ( y ) } + \mathcal { O } ( \varepsilon ^ { 6 } ) \right) ,
$$

and

$$
\frac { 1 } { m _ { \varepsilon } ( y ) } = \frac { 1 } { p ( y ) } \left( 1 + \varepsilon ^ { 2 } \frac { A _ { 2 } ( y ) } { p ( y ) } + \varepsilon ^ { 4 } \frac { A _ { 4 } ( y ) } { p ( y ) } + \mathcal { O } ( \varepsilon ^ { 6 } ) \right) ^ { - 1 } .
$$

Using $( 1 + z ) ^ { - 1 } = 1 - z + z ^ { 2 } + O ( z ^ { 3 } )$ with $\begin{array} { r } { z = \varepsilon ^ { 2 } \frac { A _ { 2 } ( y ) } { p ( y ) } + \varepsilon ^ { 4 } \frac { A _ { 4 } ( y ) } { p ( y ) } + \mathcal { O } ( \varepsilon ^ { 6 } ) } \end{array}$ gives

$$
\frac { 1 } { m _ { \varepsilon } ( y ) } = \frac { 1 } { p ( y ) } - \varepsilon ^ { 2 } \frac { A _ { 2 } ( y ) } { p ( y ) ^ { 2 } } + \varepsilon ^ { 4 } \left( \frac { A _ { 2 } ( y ) ^ { 2 } } { p ( y ) ^ { 3 } } - \frac { A _ { 4 } ( y ) } { p ( y ) ^ { 2 } } \right) + \mathcal { O } ( \varepsilon ^ { 6 } ) .
$$

Thus, for the score (simplifying notation slightly):

$$
s _ { m _ { \varepsilon } } ( y ) = \frac { \nabla _ { y } m _ { \varepsilon } ( y ) } { m _ { \varepsilon } ( y ) } = \Big ( \nabla _ { y } p { + } \varepsilon ^ { 2 } \nabla _ { y } A _ { 2 } { + } \varepsilon ^ { 4 } \nabla _ { y } A _ { 4 } { + } \mathcal { O } ( \varepsilon ^ { 6 } ) \Big ) \Big ( \frac { 1 } { p } { - } \varepsilon ^ { 2 } \frac { A _ { 2 } } { p ^ { 2 } } { + } \varepsilon ^ { 4 } \big ( \frac { A _ { 2 } ^ { 2 } } { p ^ { 3 } } { - } \frac { A _ { 4 } } { p ^ { 2 } } \big ) { + } \mathcal { O } ( \varepsilon ^ { 6 } ) \Big ) .
$$

The order 1 term is

$$
\frac { \nabla _ { y } p ( y ) } { p ( y ) } = \nabla _ { y } \operatorname { l o g } p ( y ) .
$$

The order $\varepsilon ^ { 2 }$ term is

$$
\frac { \nabla _ { y } A _ { 2 } ( y ) } { p ( y ) } - \frac { A _ { 2 } ( y ) } { p ( y ) ^ { 2 } } \nabla _ { y } p ( y ) = \frac { \nabla _ { y } A _ { 2 } ( y ) } { p ( y ) } - \frac { A _ { 2 } ( y ) } { p ( y ) } \thinspace \nabla _ { y } \operatorname { l o g } p ( y ) \stackrel { \Delta } { = } B _ { 2 } ( y ) .
$$

The order $\varepsilon ^ { 4 }$ term is:

$$
\frac { \nabla _ { y } A _ { 4 } ( y ) } { p ( y ) } - \frac { A _ { 2 } ( y ) } { p ( y ) ^ { 2 } } \nabla _ { y } A _ { 2 } ( y ) + \left( \frac { A _ { 2 } ( y ) ^ { 2 } } { p ( y ) ^ { 3 } } - \frac { A _ { 4 } ( y ) } { p ( y ) ^ { 2 } } \right) \nabla _ { y } p ( y ) \overset { \Delta } { = } B _ { 4 } ( y ) .
$$

Now define the “exact noisy score” Richardson extrapolator as:

$$
s _ { \operatorname { R E } } ( y ) \overset { \Delta } { = } \frac { \varepsilon _ { 2 } ^ { 2 }   s _ { m _ { \varepsilon _ { 1 } } } ( y ) - \varepsilon _ { 1 } ^ { 2 }   s _ { m _ { \varepsilon _ { 2 } } } ( y ) } { \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } }
$$

for $\varepsilon _ { 1 } \neq \varepsilon _ { 2 }$

We will substitute our expansion

$$
\begin{aligned} { s _ { m _ { \varepsilon _ { i } } } ( y ) = \nabla _ { y } \operatorname { l o g } p ( y ) + \varepsilon _ { i } ^ { 2 } B _ { 2 } ( y ) + \varepsilon _ { i } ^ { 4 } B _ { 4 } ( y ) + \mathcal { O } ( \varepsilon _ { i } ^ { 6 } ) , } \\ \end{aligned}
$$

and, for the sake of brevity, denote for any y the clean score as s and the remainder as $r _ { i } = \mathcal { O } ( \varepsilon _ { i } ^ { 6 } )$ We get for the numerator:

$$
\begin{aligned} { } & { { } \varepsilon _ { 2 } ^ { 2 } \big ( s + \varepsilon _ { 1 } ^ { 2 } B _ { 2 } + \varepsilon _ { 1 } ^ { 4 } B _ { 4 } + r _ { 1 } \big ) - \varepsilon _ { 1 } ^ { 2 } \big ( s + \varepsilon _ { 2 } ^ { 2 } B _ { 2 } + \varepsilon _ { 2 } ^ { 4 } B _ { 4 } + r _ { 2 } \big ) } \\ { } & { { } \quad = ( \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } ) s + ( \varepsilon _ { 2 } ^ { 2 } \varepsilon _ { 1 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 } ) B _ { 2 } + ( \varepsilon _ { 2 } ^ { 2 } \varepsilon _ { 1 } ^ { 4 } - \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 4 } ) B _ { 4 } + \varepsilon _ { 2 } ^ { 2 } r _ { 1 } - \varepsilon _ { 1 } ^ { 2 } r _ { 2 } . } \\ \end{aligned}
$$

The $B _ { 2 }$ terms cancel. Using $\varepsilon _ { 2 } ^ { 2 } \varepsilon _ { 1 } ^ { 4 } - \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 4 } = - \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 } ( \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } )$ , we get for the numerator:

$$
\varepsilon _ { 2 } ^ { 2 } s _ { m _ { \varepsilon _ { 1 } } } ( y ) - \varepsilon _ { 1 } ^ { 2 } s _ { m _ { \varepsilon _ { 2 } } } ( y ) = ( \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } ) \Big ( s ( y ) - \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 } B _ { 4 } ( y ) \Big ) + \varepsilon _ { 2 } ^ { 2 } r _ { 1 } - \varepsilon _ { 1 } ^ { 2 } r _ { 2 } .
$$

Dividing by $\varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } ;$

$$
s _ { \operatorname { R E } } ( y ) = s ( y ) - B _ { 4 } ( y ) \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 } + \frac { \varepsilon _ { 2 } ^ { 2 } r _ { 1 } - \varepsilon _ { 1 } ^ { 2 } r _ { 2 } } { \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } } .
$$

Since $r _ { i } = O ( \varepsilon _ { i } ^ { 6 } )$ ,

$$
\varepsilon _ { 2 } ^ { 2 } r _ { 1 } - \varepsilon _ { 1 } ^ { 2 } r _ { 2 } = O ( \varepsilon _ { 2 } ^ { 2 } \varepsilon _ { 1 } ^ { 6 } + \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 6 } ) ,
$$

hence

$$
s _ { \operatorname { R E } } ( y ) = \nabla _ { y } \operatorname { l o g } p ( y ) - B _ { 4 } ( y ) \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 } + \mathcal { O } \left( \frac { \varepsilon _ { 2 } ^ { 2 } \varepsilon _ { 1 } ^ { 6 } + \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 6 } } { | \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } | } \right) .
$$

In particular: let $\varepsilon _ { 1 }   =   a \varepsilon , \quad \varepsilon _ { 2 }   =   b \varepsilon , \quad a , b   >   0 , a   \neq   b .$ . Then: $\varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 }   =   a ^ { 2 } b ^ { 2 } \varepsilon ^ { 4 }   =   \mathcal { O } \left( \varepsilon ^ { 4 } \right)$ which means:

$$
\frac { \varepsilon _ { 2 } ^ { 2 } \varepsilon _ { 1 } ^ { 6 } + \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 6 } } { \left| \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } \right| } = \frac { b ^ { 2 } a ^ { 6 } + a ^ { 2 } b ^ { 6 } } { \left| b ^ { 2 } - a ^ { 2 } \right| } \varepsilon ^ { 6 } = \mathcal { O } \left( \varepsilon ^ { 6 } \right) .
$$

Thus we arrive at, for any $\varepsilon \ll 1$ 1:

$$
\begin{array} { r } { s _ { \mathrm { R E } } ( y ) = \nabla _ { y } \log p ( y ) + \mathcal { O } ( \varepsilon ^ { 4 } ) . } \end{array}
$$

Accordingly, the estimator version is

$$
\hat { s } _ { \operatorname { R E } } ( y ) = \frac { \varepsilon _ { 2 } ^ { 2 } \hat { s } _ { \varepsilon _ { 1 } } ( y ) - \varepsilon _ { 1 } ^ { 2 } \hat { s } _ { \varepsilon _ { 2 } } ( y ) } { \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } } ,
$$

with

$$
\hat { s } _ { \operatorname { R E } } ( y ) = \nabla _ { y } \operatorname { l o g } p ( y ) + \mathcal { O } ( \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 } ) + \mathsf { e s t i m a t i o n \: e r r o r } .
$$

At a fixed observation y, let $e _ { i }   =   \hat { s } _ { \varepsilon _ { i } } ( y )   -   s _ { m _ { \varepsilon _ { i } } } ( y )$ have finite conditional covariance matrices $V _ { i } = \operatorname { C o v } ( e _ { i } | y )$ and $C _ { 1 2 } = \operatorname { C o v } ( e _ { 1 } , e _ { 2 } | y )$ , taken over the randomness in the score estimates.

$$
\operatorname { C o v } \bigl ( \hat { s } _ { \operatorname { R E } } ( y ) \mid y \bigr ) = \frac { \varepsilon _ { 2 } ^ { 4 } V _ { 1 } + \varepsilon _ { 1 } ^ { 4 } V _ { 2 } - \varepsilon _ { 1 } ^ { 2 } \varepsilon _ { 2 } ^ { 2 } ( C _ { 1 2 } + C _ { 1 2 } ^ { \top } ) } { ( \varepsilon _ { 2 } ^ { 2 } - \varepsilon _ { 1 } ^ { 2 } ) ^ { 2 } } .\tag{48}
$$

The weights are $r ^ { 2 } / ( r ^ { 2 } - 1 )$ and $- 1 / ( r ^ { 2 } - 1 )$ for $r   =   \varepsilon _ { 2 } / \varepsilon _ { 1 } ;$ fixing r away from one controls variance amplification.

## A.5 Appendix for Parameter Estimation

## A.5.1 Theoretical Appendix

This subsection collects the formal results supporting the estimation criterion in Sec. 5.2, specialized to the generalized Gaussian case.

For reference, the population criterion from Eq. 28 can be written as

$$
J _ { 0 } ( \beta , \lambda , \Sigma ) = \mathbb { E } _ { Y \sim m } \left[ \left\| s _ { m } ( Y ) - \lambda G ( Y ; \beta , \Sigma ) \right\| _ { 2 } ^ { 2 } \right] ,\tag{49}
$$

where

$$
G ( Y ; \beta , \Sigma ) = - \frac { 1 } { \beta } \nabla _ { Y } ^ { \mathrm { P D } } \mathrm { E S } _ { \Sigma ^ { - 1 } , \beta } \big ( P ( \cdot \mid Y ) , Y \big )
$$

is the residual field previously defined in Eq. 29.

Throughout this subsection, we adopt the regularity condition discussed in App. A.2.3: $\mathbb { E } \Big [ \| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta - 1 } \mid Y = y \Big ] < \infty$ . As discussed there, this condition is satisfied whenever the data density is locally bounded near the observation y.

The profiled scalar scale is the least-squares coefficient in Eq. 30; when a finite valid set $\Lambda =$ $\left[ \lambda_{\min}, \lambda_{\max} \right]$ is imposed, the implementation uses $\Pi _ { \Lambda } ( a ) = \operatorname* { m i n } \{ \lambda _ { \operatorname* { m a x } } , \operatorname* { m a x } \{ \lambda _ { \operatorname* { m i n } } , a \} \}$ .

Theorem A.1 is the population statement: without a trace constraint, the true parameters are identified only up to the standard elliptical scale equivalence; with $\operatorname { T r } ( \Sigma ) = d ,$ the normalized representative is unique. Proposition A.2 turns this population identification into consistency of the plug-in noiseparameter estimator when the auxiliary score estimator and Monte Carlo posterior field are consistent. Corollary A.3 justifies profiling λ, which is the reduction used by ${ \mathrm { A l g . } }$ 1.

## Theorem A.1 (Oracle Identifiability of the Noise Parameters)

${ L e t } \; \Theta \; \stackrel { \Delta } { = } \; \{ ( \beta \: \in \: ( 0 , 2 ] , \lambda \: > \: 0 , \Sigma \: \succ \: 0 ) \}$ and let the true parameters of the noising distribution be denoted by $\theta ^ { * }   =   \left( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } \right)$ 1) The optimizers under the true posterior $P ( { \bar { \cdot } } \mid Y )$ of the population-level objective $J _ { 0 }$ in Eq. 49 include the equivalence class

$$
\{ ( \beta ^ { * } , c ^ { \beta ^ { * } / 2 } \thinspace \lambda ^ { * } , c \thinspace \Sigma ^ { * } ) \mid c \in \mathbb { R } ^ { + } \} .
$$

In particular,

$$
J _ { 0 } ( \beta ^ { * } , c ^ { \beta ^ { * } / 2 }   \lambda ^ { * } , c   \Sigma ^ { * } ) = J _ { 0 } ( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } ) \equiv 0 , \; \forall c \in \mathbb { R } ^ { + } .
$$

2) Assume the true equivalence class is represented by the normalized tuple $\theta ^ { * } = \left( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } \right)$ with

$$
\operatorname { T r } ( \Sigma ^ { * } ) = d ,
$$

that is $\Theta _ { d }   =   \{ ( \beta , \lambda , \Sigma )   :   \beta   \in   ( 0 , 2 ] , \lambda   >   0 , \Sigma   \succ   0 , \mathrm { T r } ( \Sigma )   =   d \}$ . Further, assume convolution identifiability for the clean data distribution p: for every $\theta \in \Theta _ { d } , \mathrm { i f } \left( p * f _ { \theta } \right) ( y ) = 0$ for m-a.e. y, then $\widetilde { f } _ { \theta } ( u ) = 0$ for (Lebesgue-)a.e. u. Here,

$$
f _ { \theta } = q _ { \theta ^ { * } } ( \nabla _ { u } \Phi _ { \theta } ( u ) - \nabla _ { u } \Phi _ { \theta ^ { * } } ( u ) ) , \qquad \Phi _ { \theta } ( u ) \overset { \Delta } { = } \frac { \lambda } { \beta } \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta } ,
$$

where $\begin{array} { r } { \Phi _ { \theta } = c \mathcal { E } = \frac { \lambda } { \beta }   \mathcal { E } , } \end{array}$ , and E is the potential of the generalized Gaussian.

Then, the restricted population optimization problem with $\operatorname { T r } ( \Sigma ) = d$ admits a unique restricted optimizer, namely the representative parameter tuple $( \beta ^ { * } , \lambda ^ { * } , \dot { \Sigma ^ { * } } )$

The proof is given in App. A.5.3. It first records the scale orbit of equivalent generalized-Gaussian parameterizations and then uses the trace constraint plus convolution identifiability to pin down the normalized representative.

## Proposition A.2 (Consistency of the Plug-in Estimator)

Let $\bar { \boldsymbol { \theta } } = ( \beta , \lambda , \Sigma )$ denote the noise parameters and let $\Theta \subset \Theta _ { d }$ be a compact subset of the restricted parameter space containing the true parameter tuple $\theta ^ { * } = \left( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } \right)$ . Assume that the posterior term in the criterion is correctly specified, $i . e . ,$ it uses $P ( \cdot \mid Y = y )$ , and use $G _ { \beta , \Sigma } ( y )$ defined in Eq. 29. For $Y _ { 1 } , \ldots , Y _ { n } \stackrel { i i d } { \sim } m _ { \imath }$ , let

$$
J _ { n } ( \theta ) \triangleq \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \| s _ { m } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \| _ { 2 } ^ { 2 } \quad \mathit { , a n d } \; \widehat { J } _ { n } ( \theta ) \triangleq \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \| \widehat { s } _ { m , n } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \| _ { 2 } ^ { 2 }
$$

be the sample-based versions of the population criterion $J _ { 0 }$ in $E q$ . 49 based on the oracle and the plug-in score estimator $\widehat { s } _ { m , n } ,$ , respectively. Assume $J _ { 0 }$ is continuous on $\Theta ,$ and that $J _ { n }$ is uniformly consistent:

$$
\operatorname* { s u p } _ { \theta \in \Theta } | J _ { n } ( \theta ) - J _ { 0 } ( \theta ) | \overset { P } { \to } 0 .
$$

For the score terms, assume that $\widehat { s } _ { m , n }$ is empirically $L _ { 2 }$ -consistent on the evaluation sample:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\| \widehat { s } _ { m , n } ( Y _ { i } ) - s _ { m } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } = o _ { p } ( 1 ) ,
$$

and the oracle residual w.r.t. the Energy-Tweedie term is empirically bounded in the second moment:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \left\| s _ { m } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } = O _ { p } ( 1 ) .
$$

By Theorem $A . I ,   \theta ^ { * }$ is the unique minimizer of $J _ { 0 }$ on $\Theta ,$ thus $\hat { \boldsymbol { \mathit { i f } } }   \hat { \theta } _ { n }$ is any approximate minimizer satisfying

$$
\widehat { J } _ { n } ( \widehat { \theta } _ { n } ) \leq \operatorname* { i n f } _ { \theta \in \Theta } \widehat { J } _ { n } ( \theta ) + o _ { p } ( 1 ) ,
$$

then

$$
{ \widehat { \theta } } _ { n } \stackrel { P } { \to } \theta ^ { * } .
$$

Now suppose that $G _ { \beta , \Sigma }$ is replaced by a Monte Carlo estimate $\hat { G } _ { K _ { n } , \beta , \Sigma }$ computed from $K _ { n }$ posterior samples per evaluation point. If

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \lambda ^ { 2 } \left\| \widehat { G } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) - G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } = o _ { p } ( 1 ) ,
$$

then with the corresponding Monte Carlo criterion:

$$
\widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \beta , \lambda , \Sigma ) \overset { \Delta } { = } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\| \widehat { s } _ { m , n } ( Y _ { i } ) - \lambda \widehat { G } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } ,
$$

the same conclusion holds for its approximate minimizers: $\widehat { \theta } _ { n , K _ { n } } ^ { \mathrm { M C } } \stackrel { P } { \rightarrow } \theta ^ { * }$

The proof is given in App. A.5.3.

## Corollary A.3 (λ Profile Closed-Form)

With $G ( y ; \beta , \Sigma )$ defined in Eq. 29, for every fixed β and Σ with $\mathbb { E } _ { Y \sim m } [ \| G ( Y ; \beta , \Sigma ) \| _ { 2 } ^ { 2 } ] \: > \: 0 ,$ the unconstrained optimizer for λ in Eq. 49 is given by Eq. 30. If this value is positive, it is also the optimizer under the constraint $\lambda > 0 ;$ otherwise the constrained infimum is approached as $\lambda \downarrow 0 .$ For a finite valid interval $\Lambda = [ \lambda _ { \mathrm { m i n } } , \lambda _ { \mathrm { m a x } } ] ,$ , the constrained optimizer is the projected coefficient $\Pi _ { \Lambda } [ \mathring { \lambda ^ { * } } ( \beta , \Sigma ) ]$ . Furthermore, in the Gaussian case this simplifies to:

$$
\lambda ^ { * } ( \beta = 2 , \Sigma ) = \frac { \mathbb { E } _ { Y \sim m } \left[ \langle s _ { m } ( Y ) , \Sigma ^ { - 1 } ( \mathbb { E } [ X \mid Y ] - Y ) \rangle \right] } { \mathbb { E } _ { Y \sim m } \left[ \| \Sigma ^ { - 1 } ( \mathbb { E } [ X \mid Y ] - Y ) \| _ { 2 } ^ { 2 } \right] } ,\tag{50}
$$

and in the isotropic case $\Sigma = \sigma ^ { 2 } I _ { d }$ this further simplifies to:

$$
\lambda ^ { * } ( \beta = 2 , \sigma ^ { 2 } I _ { d } ) = \sigma ^ { 2 } \frac { \mathop { \mathbb { E } } _ { Y \sim m } \left[ \langle s _ { m } ( Y ) , \mathop { \mathbb { E } } [ X \mid Y ] - Y \rangle \right] } { \mathop { \mathbb { E } } _ { Y \sim m } \left[ \| \mathop { \mathbb { E } } [ X \mid Y ] - Y \| _ { 2 } ^ { 2 } \right] } .\tag{51}
$$

In words, this is the global least-squares projection coefficient of the noisy score onto the residual field induced by the fixed (β, Σ).

The proof is given in App. A.5.3.

The algorithm below combines these ingredients in the form used in the estimation experiment: Σ is parameterized with trace normalization, λ is profiled by Cor. A.3 and projected to the valid interval Λ, and the remaining shape parameters are updated by gradient steps on the profiled objective.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Profiled Noise Parameter Estimation
Require: Estimation samples $Y _ { 1 } , \ldots , Y _ { n } \: \sim \: m ,$ , fixed posterior sampler $P _ { \theta } ( \cdot \mid Y )$ , fixed score
estimator $\widehat { s } _ { m } ,$ lower tail bound $\beta _ { \mathrm { m i n } }   &gt;   0 ,$ , scale interval $\Lambda   =   [ \bar { \lambda _ { \operatorname* { m i n } } } , \lambda _ { \operatorname* { m a x } } ] ,$ , posterior sample
count $K .$ , step sizes $\eta _ { t }$
1: Parameterize
$\beta _ { \zeta } = \beta _ { \mathrm { m i n } } + ( 2 - \beta _ { \mathrm { m i n } } )$ sigmoid(ζ), $\Sigma _ { \varphi } = d   \frac { L _ { \varphi } L _ { \varphi } ^ { \top } } { \operatorname { T r } ( L _ { \varphi } L _ { \varphi } ^ { \top } ) } ,$
where $L _ { \varphi }$ is lower triangular with positive diagonal.
2: Initialize $( \zeta , \varphi )$
3: while not converged do
4: Sample a minibatch $\mathcal { I } _ { t } \subset \{ 1 , \ldots , n \}$ and set $\beta = \beta _ { \zeta } , \Sigma = \Sigma _ { \varphi } .$
5: For each $i \in { \mathcal { I } } _ { t } ,$ draw $\vec { X _ { i } ^ { ( 1 ) } } , \ldots , \vec { X _ { i } ^ { ( K ) } } \sim P _ { \theta } ( \cdot \mid Y _ { i } )$ and compute
$\widehat { G } _ { i , K } ( \beta , \Sigma ) = \Sigma ^ { - 1 } \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \| X _ { i } ^ { ( k ) } - Y _ { i } \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } ( X _ { i } ^ { ( k ) } - Y _ { i } ) .$
6: Profile the scalar scale:
$\widehat { \lambda } _ { t } = \Pi _ { \Lambda } \left[ \frac { \sum _ { i \in \mathcal { I } _ { t } } \langle \widehat { s } _ { m } ( Y _ { i } ) , \widehat { G } _ { i , K } ( \beta , \Sigma ) \rangle } { \sum _ { i \in \mathcal { I } _ { t } } \| \widehat { G } _ { i , K } ( \beta , \Sigma ) \| _ { 2 } ^ { 2 } } \right]$
where $\Pi _ { \Lambda }$ is the projection onto the interval Λ.
7: Take a gradient step on the profiled objective $\hat { J } _ { n } ^ { \operatorname { p r o f } } ( \beta , \Sigma ) = \hat { J } _ { n } \left( \beta , \hat { \lambda } _ { t } , \Sigma \right)$
$( \zeta , \varphi ) \leftarrow ( \zeta , \varphi ) - \eta _ { t } \nabla _ { \zeta , \varphi } \frac { 1 } { | \mathcal { I } _ { t } | } \sum _ { i \in \mathcal { I } _ { t } } \left\| \widehat { s } _ { m } ( Y _ { i } ) - \widehat { \lambda } _ { t } \widehat { G } _ { i , K } ( \beta _ { \zeta } , \Sigma _ { \varphi } ) \right\| _ { 2 } ^ { 2 } .$
8: end while
9: Set $\widehat { \beta } = \beta _ { \zeta }$ and $\widehat { \Sigma } = \Sigma _ { \varphi }$
10: Recompute $\widehat { G } _ { i , K } ( \widehat { \beta } , \widehat { \Sigma } ) \overline { { } }$ on all estimation samples and set
$\widehat { \lambda } = \Pi _ { \Lambda } \left[ \frac { \sum _ { i = 1 } ^ { n } \langle \widehat { s } _ { m } ( Y _ { i } ) , \widehat { G } _ { i , K } ( \widehat { \beta } , \widehat { \Sigma } ) \rangle } { \sum _ { i = 1 } ^ { n } \| \widehat { G } _ { i , K } ( \widehat { \beta } , \widehat { \Sigma } ) \| _ { 2 } ^ { 2 } } \right]$
11: return $( \widehat { \beta } , \widehat { \lambda } , \widehat { \Sigma } )$
</div>

## A.5.2 Extra Empirical Results

We present the full results of the experiment in Tab. 2 in Tab. 10. To recap: the correctly specified family estimates $( \beta , \lambda , u , v ) ;$ the Gaussian control fixes $\beta   =   2$ while retaining the full learned SPD matrix; the isotropic generalized control fixes $u \; = \; v \; = \; 0$ while estimating $( \beta , \lambda ) ;$ ; and the isotropic Gaussian control imposes both restrictions. Every family is crossed with the four score/posterior source combinations on the same paired estimation and held-out observations. The truth is $\left( \beta ^ { * } , \lambda ^ { * } , u ^ { * } , v ^ { * } \right)   =   \left( 1 . 4 , 1 . 8 , 0 . 2 5 , 0 . 3 5 \right)$ , and all held-out errors use the same oracle noisy score. As in Table 2, the “oracle” score and posterior are the importance-sampled ground truth, and the “learned” score and posterior are the Hyvärinen estimator and the SPD-conditioned Engressor. The values are estimated from 384 estimation and 384 held-out observations per noise level, pooled over the three noise levels (totaling 1152 observations each), with 256 posterior samples per observation. We generate 5 replicates of the data, each paired with its own trained score estimator (in the learnedscore case). For the learned posterior entries, each data replicate is additionally fitted with each of 3 separately trained posterior models. Score estimates and posterior draws are generated once per observation before the fit and held fixed during the optimization, so the plug-in objective is deterministic given the data replicate and the same samples serve every fitted family.

| Fitted family | Scorel Posterior | β | λ | u | 0 | $\\\| \widehat { S } - S ^ { \star } \\\| _ { F }$ | $\boxed { \begin{array} { c } { \scriptstyle \mathrm { H e l d - o u t } } \\ { \scriptstyle \mathrm { M S E } } \end{array} }$ | NMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generalized | oracle/ oracle |  |  |  |  | $1 . 4 0 9 4 \pm 0 . 0 0 6 2 \quad 1 . 7 8 1 4 \pm 0 . 0 0 4 1 \quad 0 . 2 5 3 7 \pm 0 . 0 0 4 3 \quad 0 . 3 5 0 5 \pm 0 . 0 0 3 7 \quad 0 . 0 0 7 9 \pm 0 . 0 0 4 8 \quad 0 . 0 7 2 8 \pm 0 . 0 0 4 9 \quad 0 . 0 0 6 1 \pm 0 . 0 0 0 4$ |  |  |
| generalized | learned/ oracle | $1 . 4 1 1 8 \pm 0 . 0 0 7 5$ | $1 . 7 7 3 3 \pm 0 . 0 1 4 5$ |  |  | 0.2493 ± 0.0075 0.3512 ± 0.0059 0.0112 ± 0.0055 0.0737 ± 0.0062 |  | $0 . 0 0 6 1 \pm 0 . 0 0 0 5$ |
| generalized | oracle/ learned |  | $1 . 4 3 7 9 \pm 0 . 0 1 1 1 \quad 1 . 7 9 5 2 \pm 0 . 0 0 9 8 \quad 0 . 2 5 5 7 \pm 0 . 0 0 3 6 \quad 0 . 3 4 6 3 \pm 0 . 0 0 5 6 \quad 0 . 0 1 1 8 \pm 0 . 0 0 6 3 \quad 0 . 1 7 4 7 \pm 0 . 0 2 1 9 \quad 0 . 0 1 4 5 \pm 0 . 0 0 1 8$ |  |  |  |  |  |
| generalized | learned/ learned | $1 . 4 3 9 8 \pm 0 . 0 1 2 0$ | $1 . 7 8 7 5 \pm 0 . 0 1 5 0$ |  |  | 0.2512 ± 0.0061 0.3472 ± 0.0066 0.0118 ± 0.0057 0.1759 ± 0.0212 |  | $0 . 0 1 4 6 \pm 0 . 0 0 1 7$ |
| forced Gaussian oracle/ anisotropic | oracle | ≡ 2 | $1 . 4 6 9 7 \pm 0 . 0 2 1 0 \quad 0 . 2 5 8 8 \pm 0 . 0 0 8 7 \quad 0 . 3 4 6 6 \pm 0 . 0 0 4 3 \quad 0 . 0 1 5 5 \pm 0 . 0 1 0 6 \quad 0 . 4 1 0 9 \pm 0 . 0 2 1 5 \quad 0 . 0 3 4 2 \pm 0 . 0 0 1 6$ |  |  |  |  |  |
| forced Ġaussian anisotropic | learned/ oracle | ≡ 2 | $1 . 4 6 4 2 \pm 0 . 0 2 9 0 \quad 0 . 2 5 5 2 \pm 0 . 0 0 7 8 \quad 0 . 3 4 7 5 \pm 0 . 0 0 8 6 \quad 0 . 0 1 6 1 \pm 0 . 0 0 5 1 \quad 0 . 4 1 2 3 \pm 0 . 0 1 8 3 \quad 0 . 0 3 4 3 \pm 0 . 0 0 1 4$ |  |  |  |  |  |
| forced Ġaussian anisotropic | oracle/ learned | ≡ 2 |  |  |  |  |  |  |
| forced Ġaussian | learned/ |  |  |  |  |  | $1 . 5 1 3 2 \pm 0 . 0 2 2 4 \quad 0 . 2 5 8 5 \pm 0 . 0 1 0 5 \quad 0 . 3 4 5 2 \pm 0 . 0 0 6 2 \quad 0 . 0 1 8 5 \pm 0 . 0 1 1 5 \quad 0 . 4 8 1 3 \pm 0 . 0 2 6 6 \quad 0 . 0 4 0 0 \pm 0 . 0 0 2 2$ |  |
| anisotropic forced isotropic | learned | ≡ 2 | $1 . 5 0 7 6 \pm 0 . 0 3 0 0$ |  |  |  | 0.2548 ± 0.0086 0.3463 ± 0.0076 0.0161 ± 0.0080 0.4824 ± 0.0237 0.0401 ± 0.0020 |  |
| generalized | oracle/ oracle | $1 . 1 2 0 6 \pm 0 . 0 2 4 0$ | $1 . 8 0 7 8 \pm 0 . 0 1 5 4$ | ≡ 0 | ≡ 0 |  | 0.6083 ± 0.0000 1.5910 ± 0.0342 0.1324 ± 0.0025 |  |
| forced isotropic generalized | learned/ | $1 . 1 2 6 2 \pm 0 . 0 2 0 8$ |  |  |  |  |  |  |
| forced isotropic | oracle oracle/ |  | $1 . 7 9 7 9 \pm 0 . 0 1 5 6$ | ≡ 0 | ≡ 0 |  | 0.6083 ± 0.0000 1.5931 ± 0.0337 0.1325 ± 0.0024 |  |
| generalized forced isotropic | learned learned/ | $1 . 1 2 4 1 \pm 0 . 0 2 0 0$ | $1 . 8 1 8 3 \pm 0 . 0 1 7 7$ | ≡ 0 | ≡ 0 |  | 0.6083 ± 0.0000 1.7145 ± 0.0495 0.1426 ± 0.0034 |  |
| generalized | learned | $1 . 1 2 9 5 \pm 0 . 0 1 4 9$ | $1 . 8 0 8 7 \pm 0 . 0 1 7 8$ | ≡ 0 | ≡ 0 |  | 0.6083 ± 0.0000 1.7159 ± 0.0501 | $0 . 1 4 2 8 \pm 0 . 0 0 3 4$ |
| forced isotropic | oracle/ |  |  |  |  |  |  |  |
| Gaussian | oracle | ≡ 2 | $1 . 3 6 5 0 \pm 0 . 0 3 3 2$ | ≡ 0 |  |  | $0 . 6 0 8 3 \pm 0 . 0 0 0 0 \quad 2 . 5 0 0 8 \pm 0 . 0 2 7 0 \quad 0 . 2 0 8 1 \pm 0 . 0 0 1 9$ |  |
|  |  |  |  |  |  |  |  |  |
|  | learned/ |  |  |  |  |  |  |  |
| forced isotropic |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  | ≡ 0 |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
| Gaussian |  | ≡ 2 | $1 . 3 5 9 1 \pm 0 . 0 3 8 1$ | ≡ 0 | ≡ 0 |  |  |  |
|  | oracle |  |  |  |  |  | $0 . 6 0 8 3 \pm 0 . 0 0 0 0 \quad 2 . 5 0 4 3 \pm 0 . 0 3 0 4 \quad 0 . 2 0 8 4 \pm 0 . 0 0 2 3$ |  |
|  |  |  |  |  |  |  |  |  |
| forced isotropic | oracle/ |  |  |  |  |  |  |  |
|  |  | ≡ 2 | $1 . 4 0 0 5 \pm 0 . 0 3 4 3$ |  |  |  |  |  |
| Gaussian | learned |  |  | ≡ 0 | ≡ 0 |  | $0 . 6 0 8 3 \pm 0 . 0 0 0 0 \quad 2 . 5 6 3 4 \pm 0 . 0 7 4 6 \quad 0 . 2 1 3 3 \pm 0 . 0 0 5 0$ |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
| forced isotropic |  |  |  |  |  |  |  |  |
|  | learned/ |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  | ≡ 2 | $1 . 3 9 4 6 \pm 0 . 0 3 9 2$ | ≡ 0 | ≡ 0 |  | 0.6083 ± 0.0000 2.5667 ± 0.0775 0.2135 ± 0.0053 |  |
| Gaussian | learned |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |

Table 10: Estimated noise parameters, shape error, and held-out score error for four fitted families and four score/posterior source combinations. Setup and errors are the same as in Tab. 2. $\widehat { S } = S ( \widehat { u } , \widehat { v } )$ and $S ^ { \star } = S ( u ^ { \star } , v ^ { \star } )$ are the fitted and true trace-normalized shape matrices; held-out MSE is the unnormalized numerator of the NMSE.

The full table confirms the conclusions of Tab. 2 under every source combination: the correctly specified family has the lowest held-out error and recovers the non-diagonal geometry throughout $( \| \widehat { S } - S ^ { \star } \| _ { F } = 0 . 0 0 7 9 \mathrm { - 0 . 0 1 1 8 } )$ , and the family ordering is identical for all four source combinations. Replacing the oracle score with the learned Hyvärinen score changes MSE by at most 0.0035 at a fixed family and posterior source. The constrained fits again compensate in characteristic ways regardless of the estimator: forcing Gaussian tails keeps the SPD coordinates accurate but lowers $\widehat { \lambda }$ to 1.46–1.51, while forcing isotropy drags $\widehat { \beta }$ down to 1.12–1.13.

## A.5.3 Proofs of Section 5.2

The next few subsections give the proofs for the formal statements above.

**Proof of Theorem A.1** Part 1. Similar to what we did in App. A.4.3, we first use scale invariance. For any $c > 0$ , we claim that

$$
\operatorname { E S } _ { ( c \Sigma ) ^ { - 1 } , \beta } ( P , y ) = c ^ { - \beta / 2 } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } ( P , y ) ,
$$

which makes the term inside the expectation in $J _ { 0 }$ pointwise invariant to rescaling of $( \lambda , \Sigma )$ , hence the conclusion holds in expectation, as well.

For the energy score, we have:

$$
\begin{aligned} { \operatorname { E S } _ { ( c \Sigma ) ^ { - 1 } , \beta } ( P , y ) } & { { } = \mathbb { E } _ { Y \sim P } \left[ \| Y - y \| _ { ( c \Sigma ) ^ { - 1 } } ^ { \beta } \right] - \textstyle \frac { 1 } { 2 } \mathbb { E } _ { Y , Y ^ { \prime } \overset { \approx } { \sim } P } \left[ \| Y - Y ^ { \prime } \| _ { ( c \Sigma ) ^ { - 1 } } ^ { \beta } \right] } \\ { } & { { } = c ^ { - \beta / 2 } \left( \mathbb { E } _ { Y \sim P } \left[ \| Y - y \| _ { \Sigma ^ { - 1 } } ^ { \beta } \right] - \textstyle \frac { 1 } { 2 } \mathbb { E } _ { Y , Y ^ { \prime } \overset { \approx } { \sim } P } \left[ \| Y - Y ^ { \prime } \| _ { \Sigma ^ { - 1 } } ^ { \beta } \right] \right) } \\ { } & { { } = c ^ { - \beta / 2 } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } ( P , y ) . } \\ \end{aligned}
$$

By linearity of the path-derivative:

$$
\nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { ( c \Sigma ) ^ { - 1 } , \beta } ( P , y ) = c ^ { - \beta / 2 } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } ( P , y ) , \quad \forall y ,
$$

therefore:

$$
\frac { c ^ { \beta / 2 } \lambda } { \beta } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { ( c \Sigma ) ^ { - 1 } , \beta } ( P , y ) = \frac { \lambda } { \beta } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } ( P , y ) .
$$

As $s _ { m } ( y )$ does not depend on our belief about the parameters, this means that the term inside the expectation in $J _ { 0 }$ is pointwise invariant to this rescaling of $( \lambda , \Sigma )$ , hence the expectation is, as well:

$$
J _ { 0 } ( \beta , c ^ { \beta / 2 } \lambda , c \Sigma ) = J _ { 0 } ( \beta , \lambda , \Sigma ) .
$$

By Theorem 4.1, at the true tuple $\left( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } \right)$ , the vector inside $J _ { 0 }$ is zero $m { - } a . e$ . Therefore, $\dot { J _ { 0 } } ( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } )   =   0$ . Since $J _ { 0 }   \geq   0 ,$ , the true tuple is a global optimizer. By scale invariance, the whole orbit is also made of global optimizers. This proves part 1.

Part 2. As noted, we are assuming that the path derivatives in $J _ { 0 }$ are finite for all $\theta$ in the parameter class under consideration; in particular, the local boundedness condition discussed in App. A.2.3 is sufficient for the singularity at $X = y$

First, impose the restriction:

$$
\operatorname { T r } ( \Sigma ) = d ,
$$

where d is the dimension of the ambient space. $\mathrm { A s } \; \mathrm { T r } ( c \Sigma ) = c \; \mathrm { T r } ( \Sigma )$ , this uniquely pins down the constant c in the above equivalence class.

For a parameter tuple $\theta = ( \beta , \lambda , \Sigma )$ , introduce the generalized-Gaussian potential and its gradient:

$$
\Phi _ { \theta } ( u ) \; \overset { \Delta } { = } \; \frac { \lambda } { \beta } \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta } , \qquad \Psi _ { \theta } ( u ) \; \overset { \Delta } { = } \; \nabla _ { u } \Phi _ { \theta } ( u ) = \lambda \Sigma ^ { - 1 } \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } u .
$$

Under the equivalence-class transformation $( \lambda , \Sigma ) \mapsto ( c ^ { \beta / 2 } \lambda , c \Sigma )$ , write $\theta _ { c } \stackrel { \Delta } { = } ( \beta , c ^ { \beta / 2 } \lambda , c \Sigma )$ . Then

$$
\| u \| _ { ( c \Sigma ) ^ { - 1 } } ^ { \beta } = \left( u ^ { \top } ( c \Sigma ) ^ { - 1 } u \right) ^ { \beta / 2 } = c ^ { - \beta / 2 } \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta } ,
$$

and hence the potential is invariant:

$$
\Phi _ { \theta _ { c } } ( u ) = \frac { c ^ { \beta / 2 } \lambda } { \beta } \| u \| _ { ( c \Sigma ) ^ { - 1 } } ^ { \beta } = \frac { \lambda } { \beta } \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta } = \Phi _ { \theta } ( u ) .
$$

Note the following relations:

1) Bayes’ formula:

$$
p ( x \mid Y = y ) = \frac { p ( x ) q _ { \theta ^ { * } } ( y - x ) } { \int p ( x ) q _ { \theta ^ { * } } ( y - x ) \mathop { } \mathopen { d } x } = \frac { p ( x ) q _ { \theta ^ { * } } ( y - x ) } { m ( y ) } .
$$

$$
\begin{aligned} { ( 2 ) \operatorname { \textsf { W i h } } ( p * h ) ( y ) } & { { } \triangleq \textstyle \int _ { \mathcal { X } } p ( x ) h ( y - x ) \mathop { } \mathopen { } d x , } \\ { m ( y ) s _ { m } ( y ) } & { { } = m ( y ) \nabla _ { y } \operatorname { l o g } m ( y ) = \nabla _ { y } m ( y ) = ( p * \nabla q _ { \theta ^ { * } } ) ( y ) = - \left( p * [ q _ { \theta ^ { * } } \Psi _ { \theta ^ { * } } ] \right) ( y ) . } \\ \end{aligned}
$$

Denote $\theta ^ { * } \stackrel { \Delta } { = } \left( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } \right)$ the true parameter tuple, and $\tilde { \boldsymbol { \theta } } \triangleq ( \tilde { \boldsymbol { \beta } } , \tilde { \boldsymbol { \lambda } } , \tilde { \boldsymbol { \Sigma } } )$ the restricted optimizer tuple. First, we have:

$$
\nabla _ { y } q _ { \theta ^ { * } } ( y - x ) = - \lambda ^ { * } ( \Sigma ^ { * } ) ^ { - 1 } \| y - x \| _ { ( \Sigma ^ { * } ) ^ { - 1 } } ^ { \beta ^ { * } - 2 } ( y - x ) q _ { \theta ^ { * } } ( y - x ) = - q _ { \theta ^ { * } } ( y - x ) \Psi _ { \theta ^ { * } } ( y - x ) .
$$

Thus, by Theorem 4.1, under the true posterior and the correct parameters,

$$
m ( y ) \frac { \lambda ^ { * } } { \beta ^ { * } } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { ( \Sigma ^ { * } ) ^ { - 1 } , \beta ^ { * } } ( P ( \cdot \mid Y = y ) , y ) = - ( p * \nabla q _ { \theta ^ { * } } ) ( y ) = \left( p * [ q _ { \theta ^ { * } } \Psi _ { \theta ^ { * } } ] \right) ( y ) .
$$

We claim that under $\tilde { \theta } = ( \tilde { \beta } , \tilde { \lambda } , \tilde { \Sigma } )$

$$
m ( y ) \frac { \tilde { \lambda } } { \tilde { \beta } } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \tilde { \Sigma } ^ { - 1 } , \tilde { \beta } } ( P ( \cdot \mid Y = y ) , y ) = \left( p * \left[ q _ { \theta ^ { * } } \Psi _ { \tilde { \theta } } \right] \right) ( y ) = \int _ { X } p ( x ) q _ { \theta ^ { * } } ( y - x ) \Psi _ { \tilde { \theta } } ( y - x ) \mathop { } \mathopen { } d x .
$$

By the same derivation as Thm. 4.1, we have:

$$
\begin{aligned} { \frac { \tilde { \lambda } } { \tilde { \beta } } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \tilde { \Sigma } ^ { - 1 } , \tilde { \beta } } ( P ( \cdot \mid Y = y ) , y ) } & { { } = - \tilde { \lambda } \tilde { \Sigma } ^ { - 1 } \mathbb { E } _ { X \sim P ( \cdot \mid Y = y ) } \left[ \| X - y \| _ { \tilde { \Sigma } ^ { - 1 } } ^ { \tilde { \beta } - 2 } ( X - y ) \right] } \\ { } & { { } = \mathbb { E } _ { X \sim P ( \cdot \mid Y = y ) } \left[ \Psi _ { \tilde { \theta } } ( y - X ) \right] . } \\ \end{aligned}
$$

Using Bayes’ formula, this is equal to the following under the true posterior:

$$
\int _ { \mathcal { X } } \Psi _ { \tilde { \theta } } ( y - x ) \frac { p ( x ) q _ { \theta ^ { * } } ( y - x ) } { m ( y ) }   d x .
$$

Hence:

$$
m ( y ) \frac { \tilde { \lambda } } { \tilde { \beta } } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \tilde { \Sigma } ^ { - 1 } , \tilde { \beta } } ( P ( \cdot \mid Y = y ) , y ) = \int _ { \mathcal { X } } p ( x ) \underbrace { \left[ q _ { \theta ^ { * } } ( y - x ) \Psi _ { \tilde { \theta } } ( y - x ) \right] } _ { h _ { \theta ^ { * } , \tilde { \theta } } ( y - x ) } \; d x .
$$

Thus, by the definition of (vector-valued) convolution:

$$
m ( y ) \frac { \tilde { \lambda } } { \tilde { \beta } } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \tilde { \Sigma } ^ { - 1 } , \tilde { \beta } } ( P ( \cdot \mid Y = y ) , y ) = \left( p * \left[ q _ { \theta ^ { * } } \Psi _ { \tilde { \theta } } \right] \right) ( y ) .
$$

Note that:

$$
m ( y ) s _ { m } ( y ) = \nabla _ { y } m ( y ) = ( p * \nabla q _ { \theta ^ { * } } ) ( y ) = - \left( p * [ q _ { \theta ^ { * } } \Psi _ { \theta ^ { * } } ] \right) ( y ) .
$$

We wish to connect to the term inside the integrand in Eq. 49. By linearity of convolution applied component-wise:

$$
m ( y ) \left[ s _ { m } ( y ) + \frac { \tilde { \lambda } } { \tilde { \beta } } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \tilde { \Sigma } ^ { - 1 } , \tilde { \beta } } ( P ( \cdot \mid Y = y ) , y ) \right] = \left( p * \left[ q _ { \theta ^ { * } } \left( \Psi _ { \tilde { \theta } } - \Psi _ { \theta ^ { * } } \right) \right] \right) ( y ) .
$$

We know by Thm. 4.1 and the first part of this proof that the normalized true tuple $\theta ^ { * } = \left( \beta ^ { * } , \lambda ^ { * } , \Sigma ^ { * } \right)$ is feasible for the restricted problem and satisfies $J _ { 0 } ( \theta ^ { * } ) = 0$ . Hence the restricted minimum value is at most 0, meaning it is exactly zero (as $J _ { 0 } \geq 0 )$ and every restricted optimizer satisfies $J _ { 0 } ( \tilde { \theta } ) = 0$ by definition. Hence the bracket on the LHS vanishes m–a.e.

Thus:

$$
\left( p * \left[ q _ { \theta ^ { * } } \left( \Psi _ { \tilde { \theta } } - \Psi _ { \theta ^ { * } } \right) \right] \right) ( y ) = 0 , \quad m \mathrm { - a . e . }
$$

Next, impose **the convolutional identifiability assumption**, i.e., that the data distribution is “complete” under convolution, namely:

$$
p * f \stackrel { m - \mathrm { a . e . } } { = } 0 \implies f \stackrel { \mathrm { a . e . } } { = } 0
$$

for $f _ { \theta } = q _ { \theta ^ { * } } \big ( \Psi _ { \tilde { \theta } } - \Psi _ { \theta ^ { * } } \big )$

As a side note: a stronger sufficient condition is given by the Fourier convolution theorem: the Fourier transform of $p - \mathbf { i . e . }$ , the data distribution’s characteristic function – has no zeros:

$$
\left( \widehat { p } ( \omega ) \quad \widehat { f } ( \omega ) = 0 \quad \Longrightarrow \quad \widehat { f } ( \omega ) = 0 \right) \Leftrightarrow \widehat { p } ( \omega ) \neq 0 , \quad \forall \omega .
$$

Continuing: as the Generalized Gaussian density $q _ { \theta ^ { * } }$ is strictly positive everywhere, this must mean that:

$$
\left( \Psi _ { \tilde { \theta } } - \Psi _ { \theta ^ { * } } \right) ( y ) = 0 , \quad m \mathrm { - a . e . } .
$$

As $p$ is a probability density and $q _ { \theta ^ { * } } > 0$ everywhere, this means that m-a.e. implies (Lebesgue) a.e., hence:

$$
\Psi _ { \tilde { \theta } } \stackrel { a . e . } { = } \Psi _ { \theta ^ { * } }
$$

We thus have so far:

1) The restricted optimizer achieves the global minimum loss $J _ { 0 } = 0$

2) This leads to a.e. equality of $\Psi _ { \tilde { \theta } }$ and $\Psi _ { \theta ^ { * } }$ , as proven above.

We will show that further:

1) The above a.e. equality implies that $\tilde { \theta }$ lies in the same (optimal) scale orbit as $\theta ^ { * }$ .

2) The trace restriction $\mathrm { T r } ( \Sigma )   =   d   =   \mathrm { T r } ( \Sigma ^ { * } )$ uniquely identifies the member of the orbit, which is moreover ${ \tilde { \theta } } = \theta ^ { * }$

Reminder: for $\theta = ( \beta , \lambda , \Sigma )$

$$
\Psi _ { \theta } ( u ) \overset { \Delta } { = } \lambda \Sigma ^ { - 1 } \| u \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } u .
$$

Thus $\Psi _ { \theta }$ is a continuous deterministic vector-valued function on $\mathbb { R } ^ { d } \setminus \{ 0 \}$ . Since the two sides are continuous on this set, the a.e. equality implies, for every $u \neq 0$

$$
\tilde { \lambda } \tilde { \Sigma } ^ { - 1 } \| u \| _ { \tilde { \Sigma } ^ { - 1 } } ^ { \tilde { \beta } - 2 } u = \lambda ^ { * } ( \Sigma ^ { * } ) ^ { - 1 } \| u \| _ { ( \Sigma ^ { * } ) ^ { - 1 } } ^ { \beta ^ { * } - 2 } u .
$$

The scalar radial factors are positive, so the vector parts $\tilde { \Sigma } ^ { - 1 } u$ and $( \Sigma ^ { * } ) ^ { - 1 } \imath$ <sub>u</sub> must be collinear. Pre-multiplying by $\Sigma ^ { * }$ and writing $B \stackrel { \Delta } { = } \Sigma ^ { * } \tilde { \Sigma } ^ { - 1 }$ gives

$$
\tilde { \lambda } \| u \| _ { \tilde { \Sigma } ^ { - 1 } } ^ { \tilde { \beta } - 2 } B u = \lambda ^ { * } \| u \| _ { ( \Sigma ^ { * } ) ^ { - 1 } } ^ { \beta ^ { * } - 2 } u .
$$

Hence $B u$ is a positive scalar multiple of u for every $u \neq 0$ . We also have $B e _ { i } = a _ { i } e _ { i }$ for a basis $\{ e _ { i } \}$ and constants $a _ { i } ,$ and that $B ( e _ { i } + e _ { j } )$ must be parallel to $e _ { i } + e _ { j }$ . Thus $a _ { i } = a _ { j }$ for all $i , j$ , and hence $B = b I$ for some $b > 0$ . Equivalently, for $c \stackrel { \Delta } { = } b ^ { - 1 } > 0 ,$

$$
\tilde { \Sigma } = c \Sigma ^ { * } .
$$

Substituting $\tilde { \Sigma } = c \Sigma ^ { * }$ into the full identity above gives

$$
\tilde { \lambda } c ^ { - \tilde { \beta } / 2 } \| u \| _ { ( \Sigma ^ { * } ) ^ { - 1 } } ^ { \tilde { \beta } - 2 } ( \Sigma ^ { * } ) ^ { - 1 } u = \lambda ^ { * } \| u \| _ { ( \Sigma ^ { * } ) ^ { - 1 } } ^ { \beta ^ { * } - 2 } ( \Sigma ^ { * } ) ^ { - 1 } u .
$$

Since $\Sigma ^ { * }$ is positive definite and u $\neq 0 ,$ we can cancel $( \Sigma ^ { * } ) ^ { - 1 } u .$ . Defining the Mahalanobis radius

$$
r \triangleq \sqrt { u ^ { \top } ( \Sigma ^ { * } ) ^ { - 1 } u } ,
$$

we obtain the scalar relation

$$
\tilde { \lambda } c ^ { - \tilde { \beta } / 2 } r ^ { \tilde { \beta } - 2 } = \lambda ^ { * } r ^ { \beta ^ { * } - 2 } , \quad \operatorname { f o r \: a l l } r > 0 .
$$

This identity can hold for all $r > 0$ only if the powers of r agree:

$$
\tilde { \beta } - 2 = \beta ^ { * } - 2 ,
$$

hence $\tilde { \beta } = \beta ^ { * }$ . Plugging back in gives

$$
\tilde { \lambda } c ^ { - \beta ^ { * } / 2 } = \lambda ^ { * } ,
$$

or equivalently $\tilde { \lambda } = c ^ { \beta ^ { * } / 2 } \lambda ^ { * }$ . Therefore,

$$
\tilde { \theta } = ( \beta ^ { * } , c ^ { \beta ^ { * } / 2 } \lambda ^ { * } , c \Sigma ^ { * } ) ,
$$

so the restricted optimizer $\tilde { \theta }$ lies in the same optimal orbit as $\theta ^ { * }$ . Finally, since $\mathrm { T r } ( \tilde { \Sigma } )   =   d$ and $\mathrm { T r } ( \Sigma ^ { * } )   =   d ,$ we have $c d = d ,$ hence $c = 1$ and ${ \tilde { \theta } }   =   \theta ^ { * }$ . Thus the normalized true tuple is the unique restricted optimizer. Thus, restricting the scale of the “covariance” uniquely pins down the minimizer as it pins down the constant c above. This also proves that the above minimizer equivalence class is the only one for Eq. 49, otherwise we’d not be able to obtain the unique minimizer (i.e., by contradiction). Furthermore, this restricted unique minimizer coincides with the true parameter tuple or the normalized representative.

**Proof of Proposition A.2** Reminder: following Corollary A.3, we have the following shorthand:

$$
G _ { \beta , \Sigma } ( y ) \overset { \Delta } { = } - \frac { 1 } { \beta } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } \bigl ( P ( \cdot \mid Y = y ) , y \bigr ) .
$$

The population criterion $J _ { 0 }$ can then be written as:

$$
J _ { 0 } ( \theta ) = \mathbb { E } _ { Y \sim m } \left[ \left\| s _ { m } ( Y ) - \lambda G _ { \beta , \Sigma } ( Y ) \right\| _ { 2 } ^ { 2 } \right] .
$$

Using this we can define:

• the oracle empirical criterion:

$$
J _ { n } ( \beta , \lambda , \Sigma ) \overset { \Delta } { = } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\| s _ { m } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } ,
$$

• the plug-in empirical criterion:

$$
\widehat { J } _ { n } ( \beta , \lambda , \Sigma ) \overset { \Delta } { = } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\| \widehat { s } _ { m , n } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } .
$$

• the Monte Carlo plug-in empirical criterion, using $K _ { n }$ Monte Carlo samples to estimate $G _ { \beta , \Sigma } ;$

$$
\widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \beta , \lambda , \Sigma ) \overset { \Delta } { = } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\| \widehat { s } _ { m , n } ( Y _ { i } ) - \lambda \widehat { G } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } .
$$

For $\theta = ( \beta , \lambda , \Sigma )$ , write $G _ { \theta } ( y ) \overset { \Delta } { = } G _ { \beta , \Sigma } ( y )$ and let

$$
e _ { i } \stackrel { \Delta } { = } \widehat { s } _ { m , n } ( Y _ { i } ) - s _ { m } ( Y _ { i } ) , \qquad r _ { i } ( \theta ) \stackrel { \Delta } { = } s _ { m } ( Y _ { i } ) - \lambda G _ { \theta } ( Y _ { i } ) .
$$

We wish to see what happens to the plug-in empirical criterion when a consistent plug-in estimator is used. We have:

$$
\widehat { s } _ { m , n } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) = \widehat { s } _ { m , n } ( Y _ { i } ) - s _ { m } ( Y _ { i } ) + s _ { m } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) = e _ { i } + r _ { i } ( \theta ) .
$$

Therefore, for each $\theta = \left( \beta , \lambda , \Sigma \right) \in \Theta$

$$
\begin{aligned} { \widehat { J } _ { n } ( \theta ) - J _ { n } ( \theta ) } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left[ \left\| \widehat { s } _ { m , n } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } - \left\| s _ { m } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } \right] } \\ { } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left[ \| r _ { i } ( \theta ) + e _ { i } \| _ { 2 } ^ { 2 } - \| r _ { i } ( \theta ) \| _ { 2 } ^ { 2 } \right] } \\ { } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( 2 \langle e _ { i } , r _ { i } ( \theta ) \rangle + \| e _ { i } \| _ { 2 } ^ { 2 } \right) . } \\ \end{aligned}
$$

The proposition assumes directly that

$$
\operatorname* { s u p } _ { \theta \in \Theta } | J _ { n } ( \theta ) - J _ { 0 } ( \theta ) | \overset { P } { \to } 0 .
$$

It remains to bound the plug-in error $\widehat { J } _ { n } - J _ { n }$ . By the triangle and Cauchy–Schwarz inequalities:

$$
\begin{aligned} { \operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n } ( \theta ) - J _ { n } ( \theta ) \right| } & { { } = \operatorname* { s u p } _ { \theta \in \Theta } \left| \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( 2 \langle e _ { i } , r _ { i } ( \theta ) \rangle + \| e _ { i } \| _ { 2 } ^ { 2 } \right) \right| } \\ { } & { { } \leq \operatorname* { s u p } _ { \theta \in \Theta } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( 2 \left| \langle e _ { i } , r _ { i } ( \theta ) \rangle \right| + \| e _ { i } \| _ { 2 } ^ { 2 } \right) } \\ { } & { { } \leq \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \| e _ { i } \| _ { 2 } \operatorname* { s u p } _ { \theta \in \Theta } \| r _ { i } ( \theta ) \| _ { 2 } + \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \| e _ { i } \| _ { 2 } ^ { 2 } . } \\ \end{aligned}
$$

We have assumed that the plug-in estimator has an empirical $L _ { 2 } .$ -consistency on the evaluation sample:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\lVert { e _ { i } } \right\rVert _ { 2 } ^ { 2 } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\lVert { \widehat { s } _ { m , n } ( Y _ { i } ) - s _ { m } ( Y _ { i } ) } \right\rVert _ { 2 } ^ { 2 } = o _ { p } ( 1 ) .
$$

This is an empirical analogue of Fisher-divergence consistency, the latter being common for scorematching estimators [38]. We leave it as a high-level assumption since its verification depends on the exact score estimator, model class, data regularity, and other factors. This means that:

$$
\operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n } ( \theta ) - J _ { n } ( \theta ) \right| \leq \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \| e _ { i } \| _ { 2 } \operatorname* { s u p } _ { \theta \in \Theta } \| r _ { i } ( \theta ) \| _ { 2 } + o _ { p } ( 1 ) .
$$

We can further handle the remaining term by applying the Cauchy–Schwarz inequality again:

$$
\frac { 2 } { n } \sum _ { i = 1 } ^ { n } \| e _ { i } \| _ { 2 } \operatorname* { s u p } _ { \theta \in \Theta } \| r _ { i } ( \theta ) \| _ { 2 } \leq 2 \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \| e _ { i } \| _ { 2 } ^ { 2 } \right) ^ { 1 / 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| r _ { i } ( \theta ) \| _ { 2 } ^ { 2 } \right) ^ { 1 / 2 } .
$$

So by the same assumption, the first factor is $\rho _ { p } ( 1 )$ . For the second term, we have assumed that it is empirically bounded in the second moment:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \left\| s _ { m } ( Y _ { i } ) - \lambda G _ { \theta } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } = O _ { p } ( 1 ) .
$$

Thus, the whole is $o _ { p } ( 1 )$

$$
\operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n } ( \theta ) - J _ { n } ( \theta ) \right| = o _ { p } ( 1 ) .
$$

By the triangle inequality, we have:

$$
\operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n } ( \theta ) - J _ { 0 } ( \theta ) \right| \leq \operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n } ( \theta ) - J _ { n } ( \theta ) \right| + \operatorname* { s u p } _ { \theta \in \Theta } \left| J _ { n } ( \theta ) - J _ { 0 } ( \theta ) \right| .
$$

The first term is $\rho _ { p } ( 1 )$ by the above, and the second term is $o _ { p } ( 1 )$ by assumption. Hence:

$$
\operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n } ( \theta ) - J _ { 0 } ( \theta ) \right| = o _ { p } ( 1 ) .
$$

We will use Theorem 5.7 in Vaart [44] with $M _ { n } ( \theta ) = - \widehat { J } _ { n } ( \theta )$ and $M ( \theta ) = - J _ { 0 } ( \theta )$ . First, the last result means:

$$
\widehat { J } _ { n } ( \widehat { \theta } _ { n } ) \leq \operatorname* { i n f } _ { \theta \in \Theta } \widehat { J } _ { n } ( \theta ) + o _ { p } ( 1 ) \leq \widehat { J } _ { n } ( \theta ^ { * } ) + o _ { p } ( 1 ) .
$$

Second: let

$$
A _ { \varepsilon } = \left\{ \theta \in \Theta : d \left( \theta , \theta ^ { * } \right) \geq \varepsilon \right\} .
$$

As Θ is assumed compact and $J _ { 0 }$ is assumed continuous, $J _ { 0 }$ attains its minimum on $A _ { \varepsilon }$ . Theorem A.1 already gives $\theta ^ { * }$ as the unique minimizer on the compact set Θ. Hence:

$$
\operatorname* { i n f } _ { \theta \in A _ { \varepsilon } } J _ { 0 } ( \theta ) > J _ { 0 } ( \theta ^ { * } ) .
$$

Thus, by Theorem 5.7 in Vaart [44], we have that

$$
{ \widehat { \theta } } _ { n } \stackrel { P } { \to } \theta ^ { * } .
$$

**Monte Carlo extension:** We denote the Monte Carlo plug-in for $G _ { \beta , \Sigma }$ as:

$$
\widehat { { G } } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) \overset { \Delta } { = } \Sigma ^ { - 1 } \frac { 1 } { K _ { n } } \sum _ { k = 1 } ^ { K _ { n } } \left\Vert X _ { i , k } - Y _ { i } \right\Vert _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } \left( X _ { i , k } - Y _ { i } \right) ,
$$

with $X _ { i , k }$ being samples from the correctly specified posterior $P ( \cdot \mid Y = Y _ { i } )$ , and $K _ { n }$ denoting the Monte Carlo budget such that the posterior-sampling error vanishes asymptotically. For this, we assume a similar empirical $L _ { 2 }$ -consistency in the evaluation sample as we did for the other score estimator:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \lambda ^ { 2 } \left\| \widehat { G } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) - G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } = o _ { p } ( 1 ) .
$$

Thus, the argument follows along similar lines to the proof above. Defining

$$
a _ { i } ( \theta ) \overset { \Delta } { = } \widehat { s } _ { m , n } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) , \quad \Delta _ { i } ( \theta ) \overset { \Delta } { = } \lambda \left( \widehat { G } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) - G _ { \beta , \Sigma } ( Y _ { i } ) \right) .
$$

Then the Monte Carlo residual satisfies

$$
\widehat { s } _ { m , n } ( Y _ { i } ) - \lambda \widehat { G } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) = a _ { i } ( \theta ) - \Delta _ { i } ( \theta ) .
$$

Therefore, for each $\theta \in \Theta$

$$
\begin{aligned} { \widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \theta ) - \widehat { J } _ { n } ( \theta ) } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( \| a _ { i } ( \theta ) - \Delta _ { i } ( \theta ) \| _ { 2 } ^ { 2 } - \| a _ { i } ( \theta ) \| _ { 2 } ^ { 2 } \right) } \\ { } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( - 2 \langle a _ { i } ( \theta ) , \Delta _ { i } ( \theta ) \rangle + \| \Delta _ { i } ( \theta ) \| _ { 2 } ^ { 2 } \right) . } \\ \end{aligned}
$$

Taking the supremum and applying Cauchy–Schwarz as before gives

$$
\begin{aligned} { \operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \theta ) - \widehat { J } _ { n } ( \theta ) \right| } & { { } \leq \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| a _ { i } ( \theta ) \| _ { 2 } \| \Delta _ { i } ( \theta ) \| _ { 2 } + \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| \Delta _ { i } ( \theta ) \| _ { 2 } ^ { 2 } } \\ { } & { { } \leq 2 \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| a _ { i } ( \theta ) \| _ { 2 } ^ { 2 } \right) ^ { 1 / 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| \Delta _ { i } ( \theta ) \| _ { 2 } ^ { 2 } \right) ^ { 1 / 2 } } \\ { } & { { } \qquad + \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| \Delta _ { i } ( \theta ) \| _ { 2 } ^ { 2 } . } \\ \end{aligned}
$$

The second part of the first term and the last term are $o _ { p } ( 1 )$ by assumption, since:

$$
\| \Delta _ { i } ( \theta ) \| _ { 2 } ^ { 2 } = \lambda ^ { 2 } \left\| \widehat { G } _ { K _ { n } , \beta , \Sigma } ( Y _ { i } ) - G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } .
$$

Thus, the question is what is the order of $\textstyle \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| a _ { i } ( \theta ) \| _ { 2 } ^ { 2 } ?$ Reusing notation from the first part of the proof:

$$
e _ { i } = \widehat { s } _ { m , n } ( Y _ { i } ) - s _ { m } ( Y _ { i } ) , \quad r _ { i } ( \theta ) = s _ { m } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) ,
$$

we have:

$$
a _ { i } ( \theta ) = \widehat { s } _ { m , n } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) = e _ { i } + r _ { i } ( \theta ) .
$$

Now, using the triangle inequality:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| a _ { i } ( \theta ) \| _ { 2 } ^ { 2 } \leq \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \| e _ { i } \| _ { 2 } ^ { 2 } + \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| r _ { i } ( \theta ) \| _ { 2 } ^ { 2 } .
$$

The first term is, as discussed, $o _ { p } ( 1 )$ by assumption; for the second term we have:

$$
\frac { 2 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \| r _ { i } ( \theta ) \| _ { 2 } ^ { 2 } = \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \operatorname* { s u p } _ { \theta \in \Theta } \left\| s _ { m } ( Y _ { i } ) - \lambda G _ { \beta , \Sigma } ( Y _ { i } ) \right\| _ { 2 } ^ { 2 } = O _ { p } ( 1 )
$$

by assumption on the oracle residual of the Energy-Tweedie term in the Proposition. Thus:

$$
\operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \theta ) - \widehat { J } _ { n } ( \theta ) \right| = o _ { p } ( 1 ) .
$$

By the triangle inequality, we now have:

$$
\operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \theta ) - J _ { 0 } ( \theta ) \right| \leq \operatorname* { s u p } _ { \theta \in \Theta } \left| \widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \theta ) - \widehat { J } _ { n } ( \theta ) \right| + \operatorname* { s u p } _ { \theta \in \Theta } | \widehat { J } _ { n } ( \theta ) - J _ { 0 } ( \theta ) | = o _ { p } ( 1 ) .
$$

Thus, for any $\widehat { \theta } _ { n , K _ { n } } ^ { \mathrm { M C } }$ satisfying:

$$
\widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \widehat { \theta } _ { n , K _ { n } } ^ { \operatorname { M C } } ) \leq \operatorname* { i n f } _ { \theta \in \Theta } \widehat { J } _ { n , K _ { n } } ^ { \operatorname { M C } } ( \theta ) + o _ { p } ( 1 )
$$

the same argument as above applies, giving us:

$$
\widehat { \theta } _ { n , K _ { n } } ^ { \mathrm { M C } } \stackrel { P } { \rightarrow } \theta ^ { * } .
$$

**Proof of Corollary A.3** Starting from the population objective $J _ { 0 } ( \beta , \lambda , \Sigma )$ , and fixing $\beta$ and $\Sigma ,$ define

$$
G ( y ; \beta , \Sigma ) \overset { \Delta } { = } \Sigma ^ { - 1 } \: \mathbb { E } _ { X \sim P ( \cdot | Y = y ) } \left[ \| X - y \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } ( X - y ) \right] .
$$

Then:

$$
\begin{aligned} { J _ { 0 } } & { { } = \mathbb { E } _ { Y \sim m } \big [ \| s _ { m } ( Y ) + \frac { \lambda } { \beta } \nabla _ { Y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , \beta } ( P ( \cdot \mid Y ) , Y ) \| ^ { 2 } \big ] } \\ { } & { { } = \mathbb { E } _ { Y \sim m } \big [ \| s _ { m } ( Y ) - \lambda G ( Y ; \beta , \Sigma ) \| ^ { 2 } \big ] } \\ { } & { { } = \mathbb { E } _ { Y \sim m } \big [ \| s _ { m } ( Y ) \| _ { 2 } ^ { 2 } - 2 \lambda \langle s _ { m } ( Y ) , G ( Y ; \beta , \Sigma ) \rangle + \lambda ^ { 2 } \| G ( Y ; \beta , \Sigma ) \| _ { 2 } ^ { 2 } \big ] . } \\ \end{aligned}
$$

Setting the first-order condition $\begin{array} { r } { \frac { \partial J _ { 0 } } { \partial \lambda } = 0 } \end{array}$ gives, when $\mathbb { E } _ { Y \sim m } [ \| G ( Y ; \beta , \Sigma ) \| _ { 2 } ^ { 2 } ] > 0 { : }$

$$
\lambda ^ { * } ( \beta , \Sigma ) = \frac { \mathbb { E } _ { Y \sim m } \left[ \langle s _ { m } ( Y ) , G ( Y ; \beta , \Sigma ) \rangle \right] } { \mathbb { E } _ { Y \sim m } \left[ \| G ( Y ; \beta , \Sigma ) \| _ { 2 } ^ { 2 } \right] } .
$$

Now, in the anisotropic Gaussian case $\beta = 2 ,$ , we have

$$
G ( Y ; 2 , \Sigma ) = \Sigma ^ { - 1 } \left( \mathbb { E } [ X \mid Y ] - Y \right) .
$$

Hence:

$$
\lambda ^ { * } ( \beta = 2 , \Sigma ) = \frac { \mathbb { E } _ { Y \sim m } \left[ \left\langle s _ { m } ( Y ) , \Sigma ^ { - 1 } \left( \mathbb { E } [ X \mid Y ] - Y \right) \right\rangle \right] } { \mathbb { E } _ { Y \sim m } \left[ \left\| \Sigma ^ { - 1 } \left( \mathbb { E } [ X \mid Y ] - Y \right) \right\| _ { 2 } ^ { 2 } \right] } .
$$

$$
\lambda ^ { * } ( \beta = 2 , \sigma ^ { 2 } I _ { d } ) = \sigma ^ { 2 } \frac { \mathbb { E } _ { Y \sim m } \left[ \left\langle s _ { m } ( Y ) , \mathbb { E } [ X \mid Y ] - Y \right\rangle \right] } { \mathbb { E } _ { Y \sim m } \left[ \left\| \mathbb { E } [ X \mid Y ] - Y \right\| _ { 2 } ^ { 2 } \right] } .
$$

Finally, in the isotropic case $\mathrm { ~ \textmu ~ { ~ \textmu ~ } ~ } \Sigma \mathrm { ~ = ~ } \sigma ^ { 2 } I _ { d } \mathrm { ~ \textmu ~ { ~ \textmu ~ } ~ }$ we can cancel the variances in the numerator and denominator, giving:

□

## A.6 Appendix for Energy-Tweedie Diffusion

## A.6.1 Diffusion Along Arbitrary Noise-Parameter Paths: Eight Gaussians

This section details the five-parameter Eight-Gaussians experiment summarized in Sec. 5.3. The noise law is the generalized Gaussian of Eq. 16 with the trace-normalized shape matrix $S(u,v)=$ $\textstyle { \binom { 1 + u \quad v } { v \quad 1 - u } }$ parameterized by disk coordinates $u ^ { 2 }   +   v ^ { 2 } < 1$ . Noise magnitude along a path is matched through the RMS displacement $r _ { t } = r _ { \eta _ { t } }$ of $\mathrm { E q . } ~ 4 2$ with $d = 2 .$ . The schedules below prescribe $r _ { t } ,$ which fixes the reference RMS $\rho _ { t }   =   r _ { t }   \lambda _ { t } ^ { 1 / \beta _ { t } }$ along any path. The full conditioning vector is $( \beta ,$ , log λ, log ρ, u, v). The four reverse sampling paths of Sec. 5.3, stated over path progress $t \in [ 0 , 1 ]$ are:

Isotropic, fixed tail: $( \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } ) = ( 1 . 4 ,   1 . 8 ,   0 ,   0 )$

Fixed non-diagonal, fixed tail: $( \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } ) = ( 1 . 4 ,   1 . 8 ,   0 ,   0 . 6 )$

Rotating covariance, fixed tail: $( \beta _ { t } , \lambda _ { t } ) = ( 1 . 4 , \thinspace 1 . 8 ) , \quad ( u _ { t } , v _ { t } ) = 0 . 6 \thinspace ( \operatorname { c o s } \theta _ { t } , \operatorname { s i n } \theta _ { t } ) ,$

$$
\begin{array} { r } { \theta _ { t } = \frac { \pi } { 2 } + 2 \pi t , } \end{array}\tag{52}
$$

Joint five-parameter path: $\beta _ { t } = 1 . 4 + 0 . 5 \operatorname { s i n } ^ { 2 } ( \pi t ) , \quad \lambda _ { t } = 1 . 8 + 0 . 4 \operatorname { s i n } ( 2 \pi t ) ,$

$( u _ { t } , v _ { t } ) \; \mathrm { a s \; r o t a t i n g } .$

Figure 8 displays the four noise-parameter paths. The parameter-path panel plots $r _ { t } , \rho _ { t }$ , and $( \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } )$ against path progress t; all four paths share the schedule $r _ { t } .$ . Figure 9 shows the full one-

![](images/page_44_chart_10.jpg)

Figure 8: Four reverse paths through the Eight-Gaussians noise-parameter space. The panels show actual RMS $r _ { t } ,$ reference RMS $\rho _ { t } ,$ , tail shape $\beta _ { t } ,$ radial concentration $\lambda _ { t } ,$ covariance coordinates $u _ { t } , v _ { t }$ , and the path in the $( u , v )$ plane, with $t \in [ 0 , 1 ]$ denoting path progress. Each distinct trajectory is drawn once; panel legends identify the paths it represents. In the coordinate panel, solid and dashed lines denote $u _ { t }$ and $v _ { t } ,$ while the dotted line groups shared zero coordinates. Fixed covariance paths are shown as points.

parameter score-field sweeps behind Fig. 1: each row varies one conditioning parameter while the remaining parameters stay at the base parameter combination $( \beta , \lambda , \rho , u , v ) = \widetilde { ( 1 . 4 ,   1 . 8 ,   0 . 5 7 ,   0 ,   0 . 6 ) }$ (the u and v rows set the respective other disk coordinate to zero). From top to bottom, the rows use $\beta \in \{ 1 . 3 , 1 . 5 , 1 . 7 5 , 2 . 0 \} , \lambda \in \{ 1 . 0 , 1 . 4 , 1 . 8 , 2 . 5 \} , \rho \in \{ 0 . 1 3 , \dot { 0 } . 3 2 , 0 . 5 7 , \dot { 0 } . 9 5 \}$ (the σ sweep of App. $A.4.2), \textit{u} \in \{-0.6, \ldots, 0.6\}$ , and $v \in \{ - 0 . 6 , \ldots , 0 . 6 \}$ . Streamlines show normalized score direction and color shows magnitude. The field responds to each parameter as expected: raising $\beta$ toward 2 moves the field from center-seeking toward the mean-seeking, ring-concentrating Gaussian regime, λ and $\rho$ rescale the field and the noise magnitude, and (u, v) tilt the field along the corresponding covariance geometry.

![](images/page_45_image_1.jpg)

Figure 9: One-parameter Energy-Tweedie score-field sweeps of the five-parameter conditional model.

**Generation protocol.** We train two independent five-parameter conditional Engression models (training seeds 42 and 43) and sample each along the four reverse paths of Eq. 52, sharing one RMS schedule: 51 geometrically spaced levels with $r _ { t }$ decreasing from 0.83 to 0.0083. The rotating covariance completes a full rotation over the path, and the joint path matches $r _ { t }$ at every level through $\rho _ { t } ,$ with endpoints pinned to the rotating path — the joint-vs-rotating comparison therefore isolates the intermediate route through $( \beta , \lambda , \rho )$ . Sampling uses annealed Langevin with 10 steps per level and $N = 6 4$ posterior draws per score evaluation; each model is sampled with three seeds of 4,096 final samples, pooled to 12,288 samples per model and path. Signed energy distance to clean data is computed on fixed seed-stratified 4,096-sample subsets against an independent 4,096-point clean reference; mode coverage and radial error use all pooled samples.

Table 11 reports mean $\pm$ sample standard deviation across the two trained models. Its endpoint metrics are signed energy distance to clean data, total variation from uniform mode weights, minimum mode mass, and mean radial distance to the ring; the final row is an independent clean-sample reference of the same size.

| Path | Signed ED | Mode-weight TV | Min. mode mass | Mean radial error |
| --- | --- | --- | --- | --- |
| Isotropic, fixed tail | 0.0058 ± 0.0009 | 0.017 ± 0.002 | 0.119 ± 0.001 | 0.233 ± 0.001 |
| Fixed non-diagonal, fixed tail | 0.0081 ± 0.0053 | 0.039 ± 0.006 | 0.111 ± 0.002 | 0.237 ± 0.002 |
| Rotating covariance, fixed tail | 0.0072 ± 0.0027 | 0.058 ± 0.003 | 0.104 ± 0.003 | 0.227 ± 0.003 |
| Joint five-parameter path | 0.0072 ± 0.0030 | 0.055 ± 0.005 | 0.105 ± 0.003 | 0.220 ± 0.005 |
| Independent clean draws | 0.0007 ± 0.0017 | 0.009 ± 0.000 | 0.121 ± 0.000 | 0.160 ± 0.001 |

Table 11: Endpoint generation metrics for the four Eight-Gaussians noise-parameter paths.

All eight modes retain more than $1 \%$ mass on every path, run, and model. The four paths have similar endpoint estimates, and the paired joint-minus-rotating differences are negligible: signed ED $0 . 0 0 0 0 2 \pm \bar { 0 } . 0 0 0 3 0$ , mode-weight $\mathrm { \tilde { T V } - } \dot { 0 } . 0 0 3 1 \pm 0 . 0 0 1 4 .$ , minimum mode mass $\bar { 0 . 0 0 0 7 } \pm 0 . 0 0 0 1$ mean radial error $- 0 . 0 0 7 3 \pm 0 . 0 0 2 0$ . Routing the reverse process through simultaneously varying $( \beta , \lambda , \sigma )$ therefore incurs no measurable endpoint cost relative to the matched covariance-only control.

Figures 11 and 12 show the endpoint samples and the reverse-chain states along the schedule.

Figure 10 tracks the reverse chain against the exact noisy marginal at each level: the distance drops from 0.015–0.028 at $r _ { t } = 0 . 5 3$ to 0.003–0.006 at $r _ { t } = 0 . 3 3$ and remains near zero thereafter on all four paths, indicating that the sampler follows the intended sequence of noisy marginals rather than only reaching a good endpoint. This check also covers the small-noise levels, where importance sampling no longer provides a reliable ground-truth score.

![](images/page_46_chart_6.jpg)

Figure 10: Signed energy distance between the reverse-chain state and forward-noised clean data at the matching noise level, along the four paths. Curves show mean ± sample standard deviation across the two trained models. The vertical axis uses a symmetric logarithmic scale.

**Fixed-parameter path isolation.** We additionally compare constant-parameter paths: along each path, $( \beta , \lambda , u , v )$ stay fixed and only the $\mathrm { R M S } r _ { t }$ decreases. Each arm changes a single coordinate of the reference value $( \beta , \lambda , u , v ) \doteq ( 1 . 4 , 1 . 8 , 0 , 0 . 6 )$ and holds it for the entire path, so differences against the reference arm isolate the contribution of that coordinate. All arms use the same two trained five-parameter posterior models, three sampling seeds per model, a shared 49-level RMS schedule $r _ { t }$ from 0.8329 to 0.0100, and identical Langevin and posterior-sampling budgets. Each run produces 4,096 endpoint draws; the three runs are pooled within each model before nonlinear metrics are computed. Table 12 reports mean ± sample standard deviation across the two trained models. The tracking maximum is the largest signed energy distance to the exact noisy marginal over the post-burn-in checkpoints and is distinct from endpoint quality. Signed energy distance uses a fixed seed-stratified subset of 4,096 generated draws and an independent clean reference of the same size; mode metrics use all 12,288 pooled draws per trained model.

| Parameter | Fixed value | Signed ED↓ | Mode-weight TV↓ | $\mathrm { M i n . m o d e }$ ${ \mathrm { m a s s } } \uparrow$ | Max. tracking ED↓ |
| --- | --- | --- | --- | --- | --- |
| Clean-draw floor | Independent draws | $0 . 0 0 0 7 1 \pm 0 . 0 0 1 7 1$ | $0 . 0 0 9 0 \pm 0 . 0 0 0 1$ | $0 . 1 2 0 8 \pm 0 . 0 0 0 2$ |  |
| Ref. fixed | $\beta = 1.4, \lambda = 1.8$ |  |  |  |  |
| path | $( u , v ) = ( 0 , 0 . 6 )$ | $0 . 0 0 7 4 6 \pm 0 . 0 0 5 6 0$ | $0 . 0 4 6 1 \pm 0 . 0 0 4 4$ | $0 . 1 0 5 6 \pm 0 . 0 0 0 9$ | $0 . 0 2 6 7 \pm 0 . 0 0 1 0$ |
| β | 1.3 | $0 . 0 0 7 8 7 \pm 0 . 0 0 6 2 1$ | $0 . 0 4 7 0 \pm 0 . 0 0 6 1$ | $0 . 1 0 5 3 \pm 0 . 0 0 0 1$ | $0 . 0 2 4 6 \pm 0 . 0 0 5 6$ |
| β | 1.6 | $0 . 0 0 6 6 6 \pm 0 . 0 0 5 0 6$ | $0 . 0 4 3 2 \pm 0 . 0 0 3 0$ | $0 . 1 0 6 5 \pm 0 . 0 0 3 0$ | $0 . 0 2 7 6 \pm 0 . 0 0 4 6$ |
| ββ | 1.8 | $0 . 0 0 6 2 2 \pm 0 . 0 0 5 5 4$ | $0 . 0 3 9 1 \pm 0 . 0 0 3 7$ | $0 . 1 0 7 8 \pm 0 . 0 0 3 0$ | $0 . 0 2 0 6 \pm 0 . 0 0 0 1$ |
|  | 2.0 | $0 . 0 0 6 2 7 \pm 0 . 0 0 6 7 4$ | $0 . 0 3 3 7 \pm 0 . 0 0 8 9$ | $0 . 1 1 0 1 \pm 0 . 0 0 1 8$ | $0 . 0 3 5 5 \pm 0 . 0 0 3 0$ |
| λ | 1.0 | $0 . 0 0 7 7 1 \pm 0 . 0 0 5 5 5$ | $0 . 0 3 7 2 \pm 0 . 0 0 6 1$ | $0 . 1 1 1 9 \pm 0 . 0 0 2 6$ | $0 . 0 1 7 7 \pm 0 . 0 0 3 5$ |
| λ | 2.5 | $0 . 0 0 8 0 1 \pm 0 . 0 0 6 4 2$ | $0 . 0 4 3 9 \pm 0 . 0 1 0 6$ | $0 . 1 0 7 0 \pm 0 . 0 0 1 9$ | $0 . 0 2 2 7 \pm 0 . 0 0 0 6$ |
| $( u , v )$ | (0,0) | $0 . 0 0 4 6 8 \pm 0 . 0 0 0 8 8$ | $0 . 0 2 4 9 \pm 0 . 0 0 4 0$ | $0 . 1 1 1 2 \pm 0 . 0 0 0 6$ | $0 . 0 3 4 4 \pm 0 . 0 0 4 0$ |
| $( u , v )$ | $\dot { ( 0 . 6 , 0 ) }$ | $0 . 0 0 3 5 7 \pm 0 . 0 0 0 3 8$ | $0 . 0 2 2 0 \pm 0 . 0 0 0 4$ | $0 . 1 1 5 1 \pm 0 . 0 0 0 6$ | $0 . 0 1 9 3 \pm 0 . 0 0 4 5$ |
| $( u , v )$ | $(0, -0.6)$ | $0 . 0 0 4 3 1 \pm 0 . 0 0 0 6 7$ | $0 . 0 3 1 0 \pm 0 . 0 0 1 2$ | $0 . 1 0 9 7 \pm 0 . 0 0 1 3$ | $0 . 0 1 9 3 \pm 0 . 0 0 0 7$ |
| (u, v) | (−0.6,0) | $0 . 0 0 3 6 3 \pm 0 . 0 0 1 3 4$ | $0 . 0 3 0 0 \pm 0 . 0 0 0 9$ | $0 . 1 1 4 3 \pm 0 . 0 0 3 3$ | $0 . 0 2 2 6 \pm 0 . 0 0 1 0$ |

Table 12: Endpoint and post-burn-in marginal-tracking metrics for the fixed-parameter path isolation study.

Covariance geometry gives the clearest endpoint differences. Relative to the reference fixed path, $( u , v ) = ( 0 . 6 , 0 )$ lowers signed ED from 0.00746 to 0.00357 and mode-weight TV from 0.0461 to 0.0220, while raising minimum mode mass from 0.1056 to 0.1151. The radial parameters have smaller or metric-dependent effects: $\beta = 1 . 8$ improves all four reported metrics, while λ = 1 gives the lowest tracking point estimate but nearly unchanged endpoint signed ED. Endpoint quality and worst-case marginal tracking therefore induce different descriptive rankings; with two trained-model seeds, the table is to be read more as a preliminary exploration.

![](images/page_47_chart_3.jpg)

![](images/page_47_chart_4.jpg)

![](images/page_47_chart_5.jpg)

![](images/page_47_chart_6.jpg)

Figure 11: Endpoint samples for each of the four paths (both trained models pooled), with the clean Eight-Gaussians reference.

![](images/page_48_image_0.jpg)

Figure 12: Reverse-chain states along the shared RMS schedule $r _ { t }$ for the four paths (rows), from the initial noise level to the endpoint (columns).

## A.6.2 Energy-Tweedie Diffusion on MNIST

This section details the MNIST experiment summarized in Sec. 5.3. The posterior model is a single conditional Engression network (hidden width 2,560) conditioned on the five-parameter noise specification $( \beta , \lambda , \rho , u , v )$ , with the reference RMS $\rho$ of Eq. 42 and $d = 7 8 4$ . Training uses $\rho \in [ 0 . 0 2 5 , 6 ] ,   \beta \in [ 1 . 3 , 2 ] ,   \lambda \in [ 1 , 2 . 5 ] .$ , and covariance-disk radius $\| ( u , v ) \|   \leq   0 . 7$ The noise covariance shape is $\Sigma _ { 0 } ( u , v ) = I _ { 3 9 2 } \otimes S ( u , v )$ with $S ( u , v ) = \binom { 1 + u \begin{array} { c } { v } \\ { 1 - u } \end{array} } { }$ acting on horizontally adjacent pixel pairs, so $( u , v )$ correlate neighboring pixels.

**Sampling paths.** All paths share one per-pixel RMS schedule $r _ { t } ,$ geometric over 64 levels with $r _ { t } = 2 . 6 3   ( 0 . 1 9 7 / 2 . 6 3 ) ^ { t }$ , and differ only in the noise law and covariance geometry:

Gaussian / isotropic: $( \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } ) = ( 2 ,   1 ,   0 ,   0 ) ,$

Gaussian / non-diagonal: $( \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } ) = ( 2 ,   1 ,   0 ,   0 . 6 ) ,$

Generalized / isotropic: $( \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } ) = ( 1 . 4 ,   1 . 8 ,   0 ,   0 ) ,$

Generalized / non-diagonal: $( \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } ) = ( 1 . 4 ,   1 . 8 ,   0 ,   0 . 6 ) ,$

$\mathsf { J o i n t \: f i v e \_ p a r a m e t e r \: p a t h } \colon \quad \beta _ { t } = 2 - 0 . 6 t , \quad \lambda _ { t } = 1 + 0 . 8 t , \quad u _ { t } = 0 . 3 \operatorname { s i n } ( \pi t ) , \quad v _ { t } = 0 . 6 t .$

(53)

Figure 13 displays the five sampling paths. The path panel plots $( \rho _ { t } , r _ { t } , \beta _ { t } , \lambda _ { t } , u _ { t } , v _ { t } )$ against path progress and includes the (u, v) trajectories inside the training region.

The Gaussian/isotropic path is ordinary Gaussian diffusion, where Eq. 32 reduces to the posteriormean Tweedie residual. The joint path starts at the Gaussian/isotropic start and ends at the generalized/non-diagonal endpoint, so the corruption transitions continuously from isotropic Gaussian into a heavy-tailed anisotropic law as the noise shrinks, and was not tuned for performance.

Sampling uses annealed Langevin with 1,000 updates at the first level and 100 at each subsequent level, $\bar { N = 2 5 6 }$ posterior draws per score evaluation, a shared step-size curve, and a final posterior draw at the terminal level $r _ { t } = 0 . 1 9 7$ . Each path is sampled with three seeds (2718, 3141, 5772) of 256 images, pooled to 768 images per path; every generated image enters the evaluation without any selection.

![](images/page_49_chart_0.jpg)

Figure 13: Noise-magnitude, radial-law, and covariance trajectories for the five MNIST sampling paths. The panels show actual per-pixel $\operatorname { R M S } r _ { t } ,$ , reference RMS $\rho _ { t } ,$ tail shape $\beta _ { t } ,$ radial concentration $\lambda _ { t } ,$ covariance coordinates $u _ { t } , v _ { t } ,$ and the path in the $( u , v )$ plane, with $t   \in   [ 0 , 1 ]$ denoting path progress. Each distinct trajectory is drawn once; panel legends identify the paths it represents. In the coordinate panel, solid and dashed lines denote $u _ { t }$ and $v _ { t } ,$ while the dotted line groups shared zero coordinates. Fixed covariance paths are shown as points; the dashed circle bounds the training region.

**Evaluation.** The primary metric is the signed unbiased energy distance between penultimatelayer features of a fixed, publicly available MNIST classifier (ONNX Model Zoo MNIST-12; 256- dimensional features; test accuracy 0.989), computed between generated samples and a fixed bank of 2,048 held-out real images. The classifier features discard pixel-level nuisance variation while any discrepancy in feature space shows a discrepancy between the underlying distributions; the energy distance admits an unbiased estimator and equals twice the squared maximum mean discrepancy for the associated distance-induced kernel [32; 42], making it a close relative of the kernel inception distance [3] while remaining within the energy-score toolkit used throughout this paper. Because the estimator is unbiased, its scale has a direct null reference: repeated real-vs-real draws of disjoint held-out images with the identical estimator and reference bank give a null distribution whose 95th percentile at the pooled sample size is 0.017. Companion metrics are the mean classifier confidence and the total variation between the predicted class distribution and the test-set class prior. Reported values are pooled point estimates over 768 images per path with seed-stratified 95% bootstrap confidence intervals. The real-vs-real feature energy distance is reported without a percentile interval because the energy distance is a degenerate U-statistic at the null; the measured null distribution supplies its reference scale instead.

| Path | Feature ED ↓ | Mean confidence ↑ | Class TV ↓ |
| --- | --- | --- | --- |
| Real MNIST vs. real reference | 0.015 | 0.993 [0.989,0.996] | 0.074 [0.058,0.117] |
| Gaussian / isotropic | 0.574 [0.506,0.711] | 0.922 [0.910,0.934] | 0.162 [0.133,0.198] |
| Gaussian / non-diagonal | 0.247 [0.215,0.360] | 0.964 [0.956,0.971] | 0.111 [0.089,0.150] |
| Generalized / isotropic | 0.637 [0.548,0.808] | 0.908 [0.893,0.921] | 0.113 [0.089,0.152] |
| Generalized / non-diagonal | 0.218 [0.186,0.324] | 0.966 [0.959,0.973] | 0.085 [0.066,0.124] |
| Joint five-parameter path | 0.303 [0.259,0.424] | 0.960 [0.951,0.968] | 0.107 [0.081,0.142] |

Table 13: Feature energy distance, classifier confidence, and class-distribution total variation for real MNIST and the five sampling paths.

All ten classes are present on every path. The two fixed non-diagonal paths give the lowest feature energy distances. The generalized/non-diagonal path has the best point estimate on all three metrics, although its intervals overlap those of the Gaussian/non-diagonal path. Both isotropic paths have larger feature energy distance, while the joint path lies between the non-diagonal and isotropic controls. As a memorization check, mean pixel RMSE to the nearest training image is 0.139–0.143 across the generated paths, compared with 0.147 for held-out real images. Figure 14 pairs generated examples with their nearest training neighbors, showing similar strokes and poses without exact pixel-space duplicates. It contains twelve unselected endpoint samples from the common figure seed for each path. Figures 15 and 16 show the reverse chains at matched r<sub>t</sub> and the endpoint samples for

Gaussian / isotrop 3 3b59 49 9 57 0 Generate Nearest tra 3 3 6 5 9 49 9 57 00 Gaussian / non-diagona 1 26 6 9 4 9 93 7 6 2 Generatec Nearest train 1 2 6 6 9 4 9 93 7 5 2 Generalized / isotropi 3 8 b 8 9 9 9 5 5 7 8 Generate Nearest trait 3 1 6 5 9 9 9 5 5 7 8 つGeneralized / non-diagona 1 2 6 6 9 4 9 9 8 9 80 Nearest trait 1 2 6 6 9 4 9 9 8 9 80 Joint five-parameter path 13669499078 Generate Nearest train 1 3 6 69 4 9 907 8 6

Figure 14: Generated samples (upper rows) and their nearest MNIST training images in pixel RMSE (lower rows) for each of the five sampling paths.

each path and seed. The progress grid uses paths as columns and matched-RMS levels as rows, with the same nine chains in each cell.

![](images/page_51_image_0.jpg)

Figure 15: Reverse-chain states for the five MNIST paths (columns) at matched per-pixel RMS levels $r _ { t }$ (rows), followed by the final posterior draw. Each path–level cell contains the same nine chains in $\mathrm { a }   3 \times 3$ grid.

![](images/page_52_image_0.jpg)

Figure 16: Unselected endpoint samples for each path (rows) and sampling seed (columns).

## A.7 Further Connections

We present some further connective threads to the work presented in this section, specializing again to the generalized Gaussian case.

## A.7.1 Connection Between the Noise Geometry and the Energy Score Loss

As indicated by Theorem 4.1, there is a correspondence between each noising distribution parameterized by $\vec { \beta } , \vec { \lambda } , \vec { \Sigma }$ and an energy score with the same parameters whose path-derivative matches the score of the data noised by the former.

One perspective is to notice that the Mahalanobis distance $\| \cdot \| _ { \Sigma ^ { - } }$ 1 can be associated to the (positionindependent) Riemannian inner product $\langle u , v \rangle = u ^ { T } \Sigma ^ { - 1 } v ^ { \dagger }$ . We thus get for the Riemannian gradient $\operatorname { g r a d } _ { \Sigma ^ { - 1 } } f ( x ) = \Sigma   \nabla _ { x } f ( x )$ . Now, one can define the Riemannian path-derivative analogously to the ordinary one, and get that, by Eq. 17 the noisy score is proportional to the Riemannian gradient of some potential/energy:

$$
s _ { m } ( y ) = - \lambda \: \Sigma ^ { - 1 } \: \mathbb { E } \left[ \| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta - 2 } \: ( y - X ) \: | \: Y = y \right] = - \lambda \: \Sigma ^ { - 1 } \operatorname { g r a d } _ { \Sigma ^ { - 1 } } ^ { \operatorname { P D } } \varphi ( y ) ,
$$

where we can solve for $\varphi ( y )$ and obtain:

$$
\varphi ( y ) = \frac { 1 } { \beta } \: \mathbb { E } [ \| y - X \| _ { \Sigma ^ { - 1 } } ^ { \beta } \mid Y = y ] ,
$$

i.e., the “mean β-energy” associated with the posterior (w.r.t. Y ) of the generalized Gaussian elliptical distribution (i.e., “energy model”) — cf. Eq. 16 — in the geometry induced by Σ.

## A.7.2 Denoising

Denoising can be seen as both a problem setting and a generative modeling approach [23]. In this subsection, we first focus on the denoising problem as such, with the generative modeling presented in Sec. 5.3.

In this case, the posterior $P ( X \mid Y = y )$ can be considered a distributional denoiser with $P _ { \theta } ( X \mid$ $\bar { Y }   =   y )$ denoting its estimator. An example of score-based denoising is Kim and $\mathbf { Y e } [ 1 7 ]$ , who have focused on using the standard Tweedie formula in the denoising context, using denoising autoencoders [46] to extract the score. The vast majority of denoising work limits the noise to the isotropic Gaussian $\mathcal { N } ( 0 , \sigma ^ { 2 } I )$ .

An interesting perspective is to consider ideal denoisers in light of our results. As noted in Milanfar and Delbracio [23], if $f ( y , \alpha )$ denotes the denoising functional for noise level parameters $\alpha ^ { 4 }$ , then the ideal denoiser will be a gradient of some scalar function (the “energy” or potential):

$$
f ^ { \star } ( y , \alpha ) = \nabla \mathcal { U } ( y , \alpha ) ,
$$

which is equivalent to requiring that its Jacobian be symmetric in the isotropic Gaussian case. Thus, the denoiser itself defines a conservative vector field. We will be focusing on MSE-optimal denoisers in the following discussion.

In the isotropic Gaussian case, this is readily apparent from the “basic” Tweedie formula:

$$
f ^ { \star } ( y , \sigma ^ { 2 } ) \; = \; \mathbb { E } [ X   |   Y { = } y ] \; = \; y + \sigma ^ { 2 }   \nabla _ { y } \log m ( y )
$$

implies for the Jacobian:

$$
\nabla f ^ { \star } ( y , \sigma ^ { 2 } ) = I + \sigma ^ { 2 } \nabla ^ { 2 } \mathrm { l o g }   m ( y ) ,
$$

which is obviously symmetric.

Moving to the anisotropic Gaussian case $\begin{aligned}\overline{\quad} \alpha = (\beta = 2, \lambda = 1, \Sigma)\end{aligned}$ — we still have Eq. 5:

$$
f ^ { \star } ( y , \alpha ) \; = \; y + \Sigma   \nabla _ { y } \log m ( y ) .
$$

By App. A.7.1, this can be seen as the Riemannian gradient in the geometry induced by Σ:

$$
f ^ { \star } ( y , \alpha ) \; = \; \operatorname { g r a d } _ { \Sigma ^ { - 1 } } \underbrace { \left( \frac { 1 } { 2 } \| y \| _ { \Sigma ^ { - 1 } } ^ { 2 } + \operatorname { l o g } m ( y ) \right) } _ { \mathcal { U } } ,\tag{54}
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">4 One can consider α to be a vector in this case.</span></small>

where U is the potential function mentioned above for this case. The Jacobian of such an ideal denoiser:

$$
\nabla f ^ { \star } ( y ) = I + \Sigma \nabla ^ { 2 } { \log m ( y ) }
$$

is not necessarily symmetric (as it depends on Σ, i.e. the anisotropy). However, we have:

$$
\begin{array} { r } { ( \nabla f ^ { \star } ( y ) ) ^ { \top } \Sigma ^ { - 1 } = \Sigma ^ { - 1 } \nabla f ^ { \star } ( y ) , } \end{array}\tag{55}
$$

i.e., it is self-adjoint in the $\Sigma ^ { - 1 }$ geometry, or equivalently, it is symmetric in whitened coordinates. This represents a generalization of the criterion for ideal denoisers to anisotropic Gaussian noise — self-adjointness.

A common alternative MAP-optimal denoiser $f _ { \mathrm { M A P } } ( y , \alpha )$ can be obtained from the proximal operator [4; 23]:

$$
\operatorname { p r o x } _ { R } ^ { \Sigma ^ { - 1 } } ( y ) = \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { x } ( \textstyle \frac { 1 } { 2 } \| x - y \| _ { \Sigma ^ { - 1 } } ^ { 2 } + R ( x ) ) ,
$$

where $R ( x )$ is the negative log-prior on the clean data x. Under additive Gaussian noise, the MAP estimator is the proximal operator of the negative log-prior. If the prior is also Gaussian, then the posterior is Gaussian, so the MAP estimate coincides with the posterior mean (equivalently, the Wiener filter); hence the resulting field matches Eq. 54.

Finally, still in the anisotropic Gaussian case, we have by Tweedie:

$$
f ^ { \star } ( y ) - y = \Sigma   s _ { m } ( y ) \; .
$$

However, by Thm. 4.1, we also have:

$$
f ^ { \star } ( y ) - y = - \frac { \Sigma } { 2 } \nabla _ { y } ^ { \operatorname { P D } } \operatorname { E S } _ { \Sigma ^ { - 1 } , 2 } \bigl ( P ( X \mid Y = y ) , y \bigr ) .\tag{56}
$$

Thus, the potential U that generates the conservative field is defined **either** by the log-marginal log $m ( y )$ (as previously shown in Eq. 54) **or** the corresponding energy score as denoted by Eq. 56:

$$
\begin{aligned} { \operatorname { g r a d } _ { \Sigma ^ { - 1 } } \Bigl ( \textstyle \frac { 1 } { 2 } \| y \| _ { \Sigma ^ { - 1 } } ^ { 2 } \: + \: \operatorname { l o g } m ( y ) \Bigr ) \; } & { { } = \; f ^ { \star } ( y ) } \\ { } & { { } = \operatorname { g r a d } _ { \Sigma ^ { - 1 } } ^ { \operatorname { P D } } \Bigl ( \textstyle \frac { 1 } { 2 } \| y \| _ { \Sigma ^ { - 1 } } ^ { 2 } \; - \; \frac { 1 } { 2 } \operatorname { E S } _ { \Sigma ^ { - 1 } , 2 } ( P ( X \mid Y = y ) , y ) \Bigr ) , } \\ \end{aligned}\tag{57}
$$

with the caveat that in the latter case, we need to take the path derivative $\nabla _ { y } ^ { \mathrm { P D } } \left( \mathrm { E q . } \; 1 4 \right)$

## A.8 Model Architectures and Training

Our posterior models adapt the implementation of Shen and Meinshausen $[ 3 5 ] ^ { 5 } ;$ stochastic residual MLPs conditioned on the noise parameters, with architectures summarized in Table 14. We train these models on clean–noisy pairs using the Euclidean energy score with exponent one for the non-diffusion use cases. Noise parameters enter through feature-wise linear modulation (FiLM): the noise scale for isotropic models, scale and covariance shape for parameter estimation, and all five noise parameters for the five-parameter Eight-Gaussians and MNIST models.

| Posterior | $( L , H , Z )$ |  | FiLM width Batch size (k) | Learning rate | Steps (k) |
| --- | --- | --- | --- | --- | --- |
| Gaussian, isotropic | (6, 200, 100) | 16 | 40 | $2 \cdot 1 0 ^ { - 5 } \rightarrow 2 \cdot 1 0 ^ { - 6 }$ | 240 |
| Generalized, isotropic | (6, 100, 100) | linear | 80 | $3 \cdot 1 0 ^ { - 5 } \rightarrow 2 \cdot 1 0 ^ { - 6 }$ | 200 |
| Five-parameter | (6, 250, 100) | 64 | 40 | $1 . 5 \cdot 1 0 ^ { - 5 } \rightarrow 1 0 ^ { - 6 }$ | 280 |
| Parameter estimation | (6, 250, 100) | 64 | 40 | $1 . 5 \cdot 1 0 ^ { - 5 } \rightarrow 1 0 ^ { - 6 }$ | 280 |
| MNIST | (16, 2560, 128) | 256 | 1.536 | $1 . 5 \cdot 1 0 ^ { - 5 } \rightarrow 1 . 5 \cdot 1 0 ^ { - 6 }$ | 100 |

Table 14: **Posterior architectures and training budgets.** The first four rows use Eight Gaussians. L counts affine layers in the residual branches (two per block), H is the hidden width, and Z is the Gaussian noise dimension per layer. FiLM width is the hidden width of the conditioning MLP; “linear” denotes a single affine map. Batch sizes and optimizer steps are reported in thousands.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">5 [https://github.com/xwshen51/engression](https://github.com/xwshen51/engression)</span></small>

All posteriors use Adam with cosine learning-rate decay. Eight-Gaussians training accumulates two minibatches per optimizer step; MNIST uses one, with a 500-step learning-rate warmup. Each fixed or five-parameter Eight-Gaussians posterior is reused for score estimation and diffusion; all five MNIST sampling paths share one posterior model.

The five-parameter Eight-Gaussians posterior draws one noise-parameter combination per minibatch: with probability 0.35 one of 18 preselected combinations, namely $( \beta , \lambda )   =   ( 1 . \bar { 4 } , 1 . 8 )$ at the reference RMS levels $\rho \; \in \; \{ 0 . 3 2 , \bar { 0 . 5 7 } , 0 . 9 5 \}$ (Eq. 42) and the covariance shapes $( u , v ) \in$ $\{ ( 0 , 0 ) , ( 0 . 6 , 0 ) , ( 0 , 0 . 6 ) , ( 0 . 6 / \sqrt { 2 } , 0 . 6 / \sqrt { 2 } ) \}$ together with six extremal parameter combinations, and otherwise $\beta$ uniform on $[ 1 . 3 , 2 ] ,   \lambda$ and $\rho$ log-uniform on [1, 2.5] and [0.01, 10], and $( u , v )$ uniform in area on the disk of radius 0.7.

For plug-in parameter estimation, we reuse one score estimation network across the three noise-level settings in each replicate. Conditioning on the known log noise level avoids training three separate Hyvärinen networks; the method itself is parameter-agnostic (i.e., this is to save on compute, not required by the method). Each network has three hidden layers of width 256 with SiLU activations and is trained by exact Hyvärinen score matching, using AdamW for 40,000 steps with batch size 4,096 and learning rate $1 0 ^ { \bar { - 3 } }$ . Complete training configurations, seeds, and preprocessing are provided in the supplement.

For the direct-score comparison in Sec. 5.1, ET-DSM and Hyvärinen use the MLP architecture described above, with seven inputs: the two noisy coordinates and the normalized conditioning vector $( \beta ,$ log $\lambda ,$ log $\rho , u , v )$ , with the reference RMS $\rho$ defined in Eq. 42. The linear output layer outputs the two score coordinates.

We train each network for 80,000 AdamW updates with batch size 4,096, cosine learning-rate decay from $1 0 ^ { - 3 } \; \mathrm { t o } \; 1 0 ^ { - 5 }$ , zero weight decay, and gradient clipping at norm 10. Each minibatch uses one noise-parameter combination; the two estimators receive the same minibatches in order.

## NeurIPS Paper Checklist

## 1) Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

## Answer: [Yes]

Justification: The abstract and introduction state the paper’s main contributions: the Energy– Tweedie identity, its relationship to the classical setting, and its consequences for score estimation, noise-parameter estimation, and diffusion-style sampling.

## 2) Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The Discussion lists the limitations: the identity holds for the (large) additive Gibbs noise model, the noise-parameter estimation theory assumes a correctly specified posterior term and a sufficiently accurate auxiliary score estimator, the experiments are specialized to the generalized Gaussian case on low-dimensional synthetic data and MNIST, and large-scale image-generation benchmarks are out of scope.

## 3) Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

## Answer: [Yes]

Justification: The theoretical results state their assumptions in the main text or immediately adjacent discussion, and the formal proofs are provided in the appendix.

## 4) Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

## Answer: [Yes]

Justification: The experiments use well-known synthetic datasets and MNIST, and all the settings and steps needed to reproduce them are included.

## 5) Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

## Answer: [Yes]

Justification: The data used in the experiments are synthetically generated or public (MNIST); the code, configurations, trained models, and instructions for reproducing the experimental results are released at [https://github.com/andleb/et.](https://github.com/andleb/et)

## 6) Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

## Answer: [Yes]

Justification: We specify the main details in the paper and the rest in the appendix and the public code repository.

## 7) Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

## Answer: [Yes]

Justification: Where applicable, the reported experimental results include error bars or equivalent uncertainty summaries for the experiments supporting the empirical claims.

## 8) Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [Yes]

Justification: The compute resources used are documented in the public code repository.

## 9) Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The work conforms to the NeurIPS Code of Ethics.

## 10) Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The work is primarily theoretical and methodological: it derives fundamental identities and validates them in controlled synthetic experiments. Accordingly, we do not identify a direct negative societal impact beyond the general possibility that improved score estimation or generative-modeling methodology could eventually be incorporated into downstream systems.

## 11) Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: The paper does not release a high-risk pretrained model, dataset, image generator, or other asset requiring controlled access safeguards.

## 12) Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: The public code repository documents the licenses of the software dependencies and third-party assets used to run the experiments.

## 13) New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [Yes]

Justification: The paper releases new experimental code, synthetic-data generation scripts, and configuration files needed to reproduce the results.

## 14) Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing or research with human subjects.

## 15) Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper does not involve human subjects research.

## 16) Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [N/A]

Justification: LLMs are not an important, original, or non-standard component of the core methods in this work. The use of LLMs was limited to ordinary writing, editing, formatting, and basic code-assistance purposes and thus did not affect the core methodology or scientific claims.