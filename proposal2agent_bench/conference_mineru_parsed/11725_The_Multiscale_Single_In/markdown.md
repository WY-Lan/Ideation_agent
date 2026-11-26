# The Multiscale Single-Index Model: An MSE Analysis of Online SGD Dynamics

**Gordon Dai** New York University td2568@nyu.edu

**Joan Bruna** New York University jb4496@nyu.edu

## Abstract

We consider the Multiscale Single-Index Model (MSIM), first introduced in [27], as a stylized model for hierarchical feature learning with scale separation. Each layer extracts a shared single-index feature at one physical scale and passes it to the next, giving a tractable setting in which to study how deep architectures learn local multiscale representations. Under non-degeneracy and delocalization assumptions on the link function and planted features respectively, for the two hidden-layer case (K=2), we analyze joint online spherical SGD under MSE loss, which is a canonical regression objective, in discrete time and show that it achieves weak recovery from random initialization in $O ( d \log ^ { 2 } d )$ samples, followed by strong recovery to accuracy ε in $O ( d \log ( 1 / \varepsilon ) )$ additional samples. The main technical challenge arises from the non-Gaussian learned features observed by the second layer. We address this challenge through a quantitative Gaussian comparison using delocalization, combined with sharp trajectory-level control of the coupled SGD dynamics. This work is a companion to [5], which studies recovery under a correlation objective for general K.

## 1 Introduction

Feature learning, informally defined as the ability to extract informative low-dimensional representations out of high-dimensional data, is the defining characteristic of Neural Networks trained with gradient descent —and the basis for the modern AI paradigm of pretraining then fine-tuning. Over the recent years, a feature learning theory has emerged, focusing on a stylized model for high-dimensional learning based on multi-index models [2, 16, 12, 13, 14, 3, 11]; see [6] for a recent survey, demonstrating the ability of shallow neural networks to perform efficient feature learning, and even identifying sharp phase transitions [25].

A natural shortcoming for such theory is that shallow NNs are limited idealizations of modern NNs, where depth is a critical component. Towards addressing this gap, several works [1, 26, 28, 15, 31] have studied feature learning in deeper architectures, raising novel questions such as (i) elucidating the hierarchy between features at different layers, or (ii) how to adapt gradient methods to facilitate learning across all layers.

In this work, motivated by applications in data domains such as images or text, we consider a stylized model for deep feature learning based on the principle of scale separation, where each layer of the network can be associated with a different physical scale. In the context of computer vision, the model becomes a Convolutional Neural Network (CNN) with disjoint receptive fields, as originally introduced in [27]; the first hidden-layer extracts local features at each patch, and subsequent layers capture local information at the next scale, progressively coarse-graining the domain [7, 22].

We instantiate each feature learning stage using a single-index model. Specifically, we consider a setting with Gaussian inputs $X \stackrel { \mathcal { C } } { \in } ( \mathbb { R } ^ { \widetilde { d } } ) ^ { \otimes K }$ , capturing a multiscale structure with K scales and ‘patches’ of size $d ,$ and a target obtained by a K-layer network, whereby each layer $k \in [ K ]$ coarsegrains the feature map $\tilde { Z ^ { ( k - 1 ) } } \in ( \mathbb { R } ^ { d } ) ^ { \tilde { \otimes K - k + 1 } } \; \tilde { \operatorname { a s } Z ^ { ( k ) } } = \phi ( Z ^ { ( k - 1 ) } \theta _ { k } ^ { * } ) \in ( \mathbb { R } ^ { d } ) ^ { \tilde { \otimes } ( K - k ) }$ ; see Figure 1. The model $X \mapsto f _ { \theta ^ { * } } ( X ) : = Z ^ { ( K ) } \in \mathbb { R }$ is thus parametrized by hidden directions or features $\theta _ { 1 } ^ { * } , \ldots , \theta _ { K } ^ { * } \in \mathbb { S } ^ { d - 1 }$ , and a non-linear activation function $\phi : \mathbb { R } \rightarrow \mathbb { R }$

By considering the Wiener chaos expansion of the target $f ( X )$ , this model can be viewed as a non-linear analogue of Tensor PCA [24], where the planted directions $\theta _ { 1 } ^ { * } , \ldots , \theta _ { K } ^ { * }$ may be estimated from a spike in the associated chaos decomposition. This naturally leads to the study of two different algorithmic frameworks: (i) a spectral method, motivated by its efficiency in related problems, eg single- and multi-index models [23, 13, 20], spiked tensor PCA, and tensor-decomposition methods for non-overlapping CNNs [27]; and (ii) stochastic gradient-descent, inspired by the practical connection with deep learning. The latter setting is not addressed by these tensor-decomposition analyses and therefore is the main focus of our work.

Our analysis makes two key structural assumptions: we consider the setting where $\phi$ is non-degenerate, in the sense that $\mathbb { E } _ { G \sim N ( 0 , 1 ) } [ \phi ^ { \prime } ( G ) ] : = \kappa \not = 0 ^ { \; 1 }$ , and further assume that the planted directions are delocalized, unaligned with the basis on which the non-linear activations act. Exploiting these two assumptions, we analyze online SGD in the case $( K {=}2)$ , the immediate multiscale extension of the single-index setting, we establish a sample complexity of $n = O ( d ( \log ( d ) ^ { 2 } + \log \varepsilon ^ { - 1 } ) )$ to achieve error ε, nearly matching the spectral estimator up to logarithmic factor. It is important to emphasize that the machinery of Ben Arous et al. [2] does not directly apply in this setting, due to the non-Gaussian features seen by the second hidden layer activations.

**Related Works.** Understanding the benefits of depth in Neural Networks is a longstanding question in the field, with initial progress centered on approximation questions [30, 17]. The efforts then moved towards incorporating optimization aspects, with early notable works such as [29, 21], and later developed in [32, 26, 1]. One aspect shared by all these works is the fact that the input highdimensional distribution is rotation-invariant, ie with no particular physical structure. Early works that also exploited tensor representations of data to capture scale separation are [10], which focused on expressivity.

The closest works to ours are [15] and [28], which we discuss briefly. Dandi et al. [15] study Single/Multi-Index Gaussian Hierarchical Targets $f ^ { \star } ( x )   =   g ^ { \star } ( a ^ { \star \top } P _ { k } ( W ^ { \star } x ) / \sqrt { d ^ { \epsilon _ { 1 } } } )$ with $W ^ { \star } \in$ $\mathbb { R } ^ { d ^ { \epsilon _ { 1 } ^ { - } } \times d }$ where the hierarchy is one of dimensions $d   \rightarrow   d ^ { \epsilon _ { 1 } }   \rightarrow   1$ They train a three-layer MLP layer-wise and propagate Hermite decompositions across layers via the asymptotic Gaussianity of the inner statistic $h ^ { \star }$ , which holds because $\mathrm { I E } ( P _ { k } ) = 2$ . Our setup differs in three essentials: (1) the hierarchy is one of physical scales (within- vs. across-patch), with both layers acting in the same dimension d on single-index teachers $\beta ^ { \star } , \theta ^ { \star } \in \mathbb { S } ^ { d - 1 }$ ; (2) both layers are trained jointly by online SGD on the same timescale, so the second-layer student sees a moving, non-Gaussian feature map throughout; and (3) at $\mathrm { I E } ( \phi ) = 1$ the inner statistic is not asymptotically Gaussian, so we replace the CLT by a quantitative Stein/Lindeberg comparison driven by the delocalization. Ren et al. [28] prove that L-layer convolutional networks trained layer-wise learn L-level Random Hierarchy Models with $O ( m ^ { \vec { ( 1 + o ( 1 ) ) } L } )$ samples, via a problem-independent “shallow-to-deep chaining” reduction: layer-wise training succeeds whenever the target correlates with lower-level latents, the signal to lower layers is clean, and the lower-level features are weakly identifiable. Their setting is complementary to ours: The data are discrete tokens drawn from a probabilistic context-free grammar rather than continuous Gaussian patches, and the targets are categorical class labels rather than scalar regressions, so the relevant geometry is a tree of synonym classes rather than the product sphere. Our companion work [5] shows that under correlation loss between teacher model and student model $\mathbb { E } \big [ f _ { \theta } ( X ) f _ { \theta ^ { \star } } ( X ) \big ]$ when initialized in a favorable basin of constant-in-d probability, online SGD achieves achieves weak recovery in $\widetilde { O } ( d ^ { K - 1 } )$ samples, and continues to $1 - o _ { d } ( 1 )$ overlap after a lower-order continuation phase, for any fixed depth K. Yet it remains unclear how the online SGD behaves under standard loss such as Mean Square Error (MSE) loss, which is the main focus of this work.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>This corresponds to information exponent 1 in the language of [2].</span></small>

![](images/page_2_image_0.jpg)

Figure 1: Schema of the Multiscale SIM model. Each patch within the same layer k shares the same local feature, parametrized by a SIM of direction $\theta _ { k }$

**Notation:** All expectations $\mathbb { E } _ { X }$ are with respect to X, with the directions held fixed, unless explicitly stated otherwise. For unit vectors $u , v ,$ define the sign-invariant distance $\mathrm { d i s t } _ { \pm } ( u , v ) : =$ min $\{ \| \vec { u - v } \| _ { 2 }   , \| u + v \| _ { 2 } \}$

## 2 The Multiscale Single-Index Model

Let $K   \geq   1$ be fixed. We model the input as a K-th order Gaussian tensor of dimension $d ,$ ie $X   \in   ( \mathbb { R } ^ { d } ) ^ { \otimes K }$ have independent $N ( 0 , 1 )$ entries. Given unit vectors $\theta _ { 1 } , \ldots , \theta _ { K }   \in   S ^ { d - 1 }$ , define $Z ^ { ( 0 ) } = X$ , and recursively

$$
\begin{aligned} { Y _ { i _ { r + 1 } , \ldots , i _ { K } } ^ { ( r ) } } & { { } = \sum _ { j = 1 } ^ { d } \theta _ { r } ( j ) Z _ { j , i _ { r + 1 } , \ldots , i _ { K } } ^ { ( r - 1 ) } , \qquad 1 \leq r \leq K , } \\ { Z ^ { ( r ) } } & { { } = \phi ( Y ^ { ( r ) } ) \quad \mathsf { e n t r y w i s e } . } \\ \end{aligned}\tag{1}
$$

At the final layer $Z ^ { ( K ) }   \in   \mathbb { R }$ , and we write $f _ { \theta } ( X )   : =   Z ^ { ( K ) }$ . As illustrated in Figure 1, this is a stylized model of a NN with physical structure: each layer computes local and translation-invariant features at a fixed spatial scale. In the case where $K = \dot { 2 }$ , for instance, the first layer extracts a single shared ‘local’ feature $\theta _ { 1 } ^ { * }$ capturing internal correlations within each patch, while the second layer extracts a coarse feature $\theta _ { 2 } ^ { * }$ capturing correlations across patches.

Our algorithmic approaches will be based on two main assumptions:

**Assumption 2.1** (Non-degeneracy and regularity, informal). Let $G \sim N ( 0 , 1 )$ . We assume

$$
\mathbb { E } \phi ( G ) = 0 , \qquad \mathbb { E } \phi ( G ) ^ { 2 } = 1 , \qquad \kappa : = \mathbb { E } \phi ^ { \prime } ( G ) \neq 0 .\tag{A1}
$$

Further, ϕ satisfies certain standard regularity assumptions, which differ slightly on each setting (discussed in each section).

In the language of Ben Arous et al. [2], non-degeneracy corresponds to the case where the information exponent of ϕ is 1. In the shallow setting $K = 1$ , this assumption greatly simplifies the geometry of the model, ensuring a descent direction from random initializations. In our setting $\bar { K } > 1$ , the non-degeneracy is instrumental for gradient methods to escape the mediocrity, as will be shown in later sections.

**Assumption 2.2** (Incoherence, informal). The planted directions are delocalized, in the sense that $\| \theta _ { k } \| _ { \infty } \stackrel { - } { \ll } 1$

Incoherence corresponds to the notion that no patch exerts an dominant influence on the output, and enables a mean-field approximation, or equivalently a Gaussian universality in our SGD analysis, similarly as in [18].

## 3 Main Result

We now turn to verify that, indeed, $K = 2$ is a tractable setting for SGD dynamics to achieve strong recovery under the natural MSE loss rather than linear correlation in our companion paper [5]. For ease of presentation, we name $\theta _ { 1 } ^ { * } = \theta ^ { * }$ and $\theta _ { 2 } ^ { * } = \beta ^ { * }$ in the remainder of this section.

## 3.1 Setup

Given the teacher direction $\left( \theta ^ { * } , \beta ^ { * } \right) \in \mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 }$ we want to study the ability of online stochastic gradient descent (online SGD) to minimize the population loss

$$
\mathcal { L } ( \beta _ { t } , \theta _ { t } ) : = \| f _ { \beta _ { t } , \theta _ { t } } - f _ { \beta ^ { * } , \theta ^ { * } } \| ^ { 2 } = \mathbb { E } _ { x \sim \gamma _ { D } } [ f _ { \beta _ { t } , \theta _ { t } } ( x ) - f _ { \beta ^ { * } , \theta ^ { * } } ( x ) ] ^ { 2 } ,\tag{2}
$$

where the label is generated by $\begin{aligned} { z _ { i } : = \phi ( X _ { i } \cdot \beta ^ { * } ) , f _ { \beta ^ { * } , \theta ^ { * } } ( X ) : = \psi ( z \cdot \theta ^ { * } ) , i \in [ d ] } \\ \end{aligned}$ . To recover the teacher, we run online SGD on $\mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 }$

$$
\beta _ { t + 1 } = \frac { \beta _ { t } - \delta \nabla _ { \beta } ^ { \mathcal { S } } \ell ( \beta _ { t } , \theta _ { t } ; x _ { t } ) } { \left\| \beta _ { t } - \delta \nabla _ { \beta } ^ { \mathcal { S } } \ell ( \beta _ { t } , \theta _ { t } ; x _ { t } ) \right\| } , \qquad \theta _ { t + 1 } = \frac { \theta _ { t } - \delta \nabla _ { \theta } ^ { \mathcal { S } } \ell ( \beta _ { t } , \theta _ { t } ; x _ { t } ) } { \left\| \theta _ { t } - \delta \nabla _ { \theta } ^ { \mathcal { S } } \ell ( \beta _ { t } , \theta _ { t } ; x _ { t } ) \right\| } ,\tag{3}
$$

for $t = 0 , 1 , 2 , \ldots$ , where $( x _ { t } \in \mathbb { R } ^ { d \times d } )$ are fresh samples independent of the past, δ is the step-size, and the spherical gradient is defined as:

$$
\nabla _ { \beta } ^ { \mathcal { S } } \ell ( \beta , \theta ; x ) : = ( I - \beta \beta ^ { \top } ) \nabla _ { \beta } \ell ( \beta , \theta ; x ) , \qquad \nabla _ { \theta } ^ { \mathcal { S } } \ell ( \beta , \theta ; x ) : = ( I - \theta \theta ^ { \top } ) \nabla _ { \theta } \ell ( \beta , \theta ; x ) .
$$

Following [2, 8], throughout the learning process, we track the evolution of summary statistics, defined as overlaps $\rho _ { t }   : =   \beta _ { t } \cdot   \beta ^ { * }$ and $\chi _ { t }   : =   \theta _ { t }   \cdot   \theta ^ { * }$ for the first and second layer’s parameter respectively.

**Theorem 3.1** (Informal). With our assumptions $( A I )  – ( A 4 )$ (see Section $B ) ,$ for any $\varepsilon > 0$ , under online SGD training (3), we have:

• Weak Recovery: starting from initialization, with probability at least $1 - K \varepsilon$ , choosing step size $\delta \asymp 1 / ( d \log d )$ , SGD achieves weak recovery: min $\{ \rho _ { t } , \chi _ { t } \} = \Theta ( 1 )$ , using $O ( d \log ^ { 2 } d )$ samples.

• Strong Recovery: conditioned on the weak recovery event, with probability at least $1   -   \bar { O } \left( \log ( 1 / \varepsilon \dot { ) } / d \right)$ , choosing step size $\delta \quad \asymp \quad 1 / d ,$ SGD achieves strong recovery: min $\{ \rho _ { t } , \chi _ { t } \} \geq 1 - \varepsilon$ , using $O \left( d \log ( 1 / \varepsilon ) \right)$ additional samples.

We build our analysis on top of the analytical framework introduced in Ben Arous et al. [2] by modeling the learning process as drifts with fluctuations. The main technical point is to leverage delocalization (which, as remarked in $\mathbf { B } . 2 ,$ will be true w.h.p. under (A4)) to control the gaussian approximation $\mathcal { L } _ { G }$ of the true loss $\mathcal { L }$ to derive the continuous-population level on the gradient flow dynamics: Based on Stein’s Coupling (see Theorem E.1), for each layer, in Lemma C.2, we bound the distance between the spherical gradient of the true loss $\nabla _ { \mathbb { S } , \beta } \mathcal { L }$ and its Gaussian proxy $\nabla _ { \mathbb { S } , \beta } \mathcal { L } _ { G }$ by some constant factor of the incoherence $\eta _ { t } : = \| \theta _ { t } \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } ^ { '' }$ that holds true uniformly in time:

$$
| \langle \nabla _ { \mathbb { S } , \beta } ( L - L _ { G } ) ( \theta _ { t } , \beta _ { t } ) , \beta ^ { * } \rangle | \leq C _ { \beta } ^ { ( 1 ) } \eta _ { t } , \qquad | \langle \nabla _ { \mathbb { S } , \theta } ( L - L _ { G } ) ( \theta _ { t } , \beta _ { t } ) , \theta ^ { * } \rangle | \leq C _ { \theta } ^ { ( 1 ) } \eta _ { t } .\tag{4}
$$

**Continuous-time Analysis** In continuous time, we consider the population-level spherical gradient flow defined as

$$
\dot { \beta } _ { t } = - \nabla _ { \mathbb { S } , \beta } L ( \theta _ { t } , \beta _ { t } ) , \quad \dot { \theta } _ { t } = - \nabla _ { \mathbb { S } , \theta } L ( \theta _ { t } , \beta _ { t } ) .\tag{5}
$$

Based on (4), in Lemma C.3 we derive a system of coupled ODE inequalities that captures the evolution of overlaps as

$$
\dot { \rho } _ { t } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \eta _ { t } , \qquad \dot { \chi } _ { t } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - b _ { \chi } \eta _ { t } ,\tag{6}
$$

where $a _ { \rho } , a _ { \chi } , b _ { \rho } , b _ { \chi } > 0$ are independent of d and $( \theta _ { t } , \beta _ { t } )$ . From here, we can see that for the RHS to be non-vacuous and provide enough signal for the growth of $( \rho _ { t } , \theta _ { t } )$ , terms $b _ { \rho } \eta _ { t }$ and $b _ { \chi } \eta _ { t }$ must not exceed $a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } )$ and $a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } )$ , respectively. This requires us to provide a quantitative control of $\eta _ { t }$ , derived in Lemma C.4:

$$
\dot { \eta } _ { t } \leq C _ { 1 } \rho _ { t } \| \theta ^ { * } \| _ { \infty } + C _ { 2 } \chi _ { t } \rho _ { t } \eta _ { t } + O ( \eta _ { t } ^ { 2 } ) \; .
$$

(7)

We make the following remarks on our setting:

• On the Delocalization hypothesis: our proof crucially relies on the Gaussian comparison in order to obtain an overlap growth differential inequality. Delocalization is not necessary for efficient recovery, e.g. if $\widetilde { \| \theta ^ { * } \| _ { 0 } } = O _ { d } ( 1 )$ the target is a multi-index model, for which gradient-based guarantees exist [12, 4]. A natural follow-up question is to understand whether our SGD can obtain recovery guarantees uniform on $\bar { \theta } ^ { * }$

• On non-degeneracy The key mechanism for learning is described in (6). Whenever the information exponent of ϕ is $s > 1$ , one would instead obtain

$$
\dot { \rho } _ { t } \geq a _ { \rho } \chi _ { t } \rho _ { t } ^ { s - 1 } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \eta _ { t } , \qquad \dot { \chi } _ { t } \geq a _ { \chi } \rho _ { t } \chi _ { t } ^ { s - 1 } ( 1 - \chi _ { t } ^ { 2 } ) - b _ { \chi } \eta _ { t } ,\tag{8}
$$

in which the perturbative $\eta _ { t }$ term dominates the positive drift at initialization. This difficulty is not merely technical; our numerical simulations in Section A show that online SGD does not manage to learn in this setting.

• On Gaussian inputs For simplicity we state our result in the Gaussian setting, but using delocalization in the first layer feature, our arguments naturally extend to the class of well-behaved product measures for which Stein’s CLT coupling applies.

## 3.2 Main Elements of the Proof

Below, we present the high-level roadmap of proofs in getting Theorem 3.1.

## 3.2.1 Weak Recovery

The proof has two dynamical regimes, Phase I and Phase II, separated by

$$
\tau _ { A } : = \operatorname* { i n f } \{ t : Z _ { t } ^ { 2 } \geq A \eta _ { t } \} , \quad Z _ { t } : = \rho _ { t } + \chi _ { t } .
$$

In Phase I, $Z _ { t }$ is still below the incoherence scale. In this phase, the crude $O ( \eta _ { t } )$ comparison error is too large under spherical initialization; in Lemma C.5 we bound the deviation of true population drifts from its Gaussian proxy by a refined third-moment quantity

$$
\omega _ { t } : = \sum _ { i = 1 } ^ { d } \bigl ( | \theta _ { t , i } | + | \theta _ { i } ^ { * } | \bigr ) ^ { 3 } ,\tag{9}
$$

which itself is controlled in Lemma C.6 and Lemma C.7. Under the small-overlap regime of weak recovery, the dynamics is well approximated by the coupled drift inequalities

$$
\dot { \rho } _ { t } \geq a \chi _ { t } - b \omega _ { t } , \qquad \dot { \chi } _ { t } \geq a \rho _ { t } - b \omega _ { t } .\tag{10}
$$

In Lemma C.8, we showed that (i) starting from initialization, (10) pulls $Z _ { t }$ from $d ^ { - 1 / 2 }$ to the signal-dominant scale $Z _ { t } ^ { 2 } \sim \eta _ { t }$ in $O ( \log d )$ time; (ii) after $\tau _ { A }$ , the incoherence error is of a lower order compared with the positive Z-drift. The sum $Z _ { t }$ then grows from order $d ^ { - 1 / 4 }$ to a fixed small constant, while the imbalance $D _ { t } = \rho _ { t } - \chi _ { t }$ contracts. The entry estimate $D _ { \tau _ { A } } = o ( Z _ { \tau _ { A } } )$ ensures that both overlaps become positive constants simultaneously under another $O ( \log d )$ time, obtaining weak recovery.

**Extension to Discrete-Time SGD** The discrete-time weak-recovery proof mirrors the same tworegime mechanism, with additional martingale and discretization controls: We start from the one-step expansion in Lemma D.2,

$$
\rho _ { t + 1 } = \rho _ { t } + \delta F _ { t } ^ { ( \rho ) } + \delta M _ { t } ^ { ( \rho ) } + R _ { t } ^ { ( \rho ) } \qquad \chi _ { t + 1 } = \chi _ { t } + \delta F _ { t } ^ { ( \chi ) } + \delta M _ { t } ^ { ( \chi ) } + R _ { t } ^ { ( \chi ) } ,\tag{11}
$$

where we take the step size $\delta \asymp 1 / d$ log d. During Phase I, plugging the ω-controlled population drift in Lemma C.6 into (11), we obtained the aggregate one-step update expression

$$
Z _ { t + 1 } \geq ( 1 + \beta \delta ) Z _ { t } - C \delta \omega _ { t } + \varepsilon _ { t } ^ { ( Z ) } ,\tag{12}
$$

where $\varepsilon _ { t } ^ { ( Z ) }$ as the one-step increment of martingale and discretization errors, with their timeaccumulation is controlled by Abel summation from the event $E _ { T } ^ { ( Z ) }$ . Besides, for the third-moment term $w _ { t }$ in (12), under Lemma D.12 as the discretized version of third-moment control made in Lemma C.7 we showed that for Phase I, $\omega _ { t } \lesssim ( 1 + t \delta ) / \sqrt { d } ,$ making the weighted forcing remains of order $d ^ { - 1 / 2 }$ . Therefore $Z _ { t }$ grows from its initialization scale $d ^ { - 1 / 2 }$ to the signal-dominant scale $Z _ { \tau _ { A } }   \gtrsim   d ^ { - 1 / 4 }$ in $O ( \delta ^ { - 1 } \log d )$ iterations, while $\eta _ { t }   \lesssim   ( \log d ) / \sqrt { d } .$ Same as continuous case, we arrived at an entry-balance estimate $D _ { \tau _ { A } } = o ( Z _ { \tau _ { A } } )$ using the small-overlap D-drift derived in D.15. Entering Phase II, as shown in Lemma D.16, once $Z _ { t } ^ { 2 } \gtrsim \eta _ { t }$ , the incoherence error is negligible compared with the positive Z-drift, so $Z _ { t }$ grows from order $d ^ { - 1 / 4 }$ to a fixed constant $c _ { Z }$ within another $O ( \delta ^ { - 1 }$ log d) iterations. At the same time, the D-recursion is contractive up to lowerorder forcing, which keeps $| D _ { t } | { \leq } Z _ { t } / 2$ . Hence, as shown in Theorem D.17, at the hitting time $t _ { \mathrm { e s c } } : = \operatorname* { i n f } \{ \bar { t } : Z _ { t } \geq c _ { Z } \}$ , both overlaps are bounded below with high probability:

$$
\operatorname* { m i n } \{ \rho _ { t _ { \mathrm { e s c } } } , \chi _ { t _ { \mathrm { e s c } } } \} = \frac { Z _ { t _ { \mathrm { e s c } } } - | D _ { t _ { \mathrm { e s c } } } | } { 2 } \geq \frac { c _ { Z } } { 4 } .
$$

## 3.2.2 Strong Recovery

**Continuous-time Strong Recovery Results** After weak recovery, we show in Lemma C.9 that under additional O(1) time, the population dynamics drives $( \theta _ { t } , \beta _ { t } )$ into a fixed local cap of arbitrary level around $y ^ { * } : = \overleftrightarrow { ( \theta ^ { * } , \beta ^ { * } ) }$ , the global minimizer of the true population loss. While the small-overlap estimate from weak recovery no longer holds, we employ the uniform bounds in Lemma C.3 and Lemma C.4 to show $\eta _ { t } = o _ { d } ( 1 )$ , which guarantees both overlaps enter the claimed local cap.

Once inside this local cap, the proof switches from overlap drift to local geometry. We analyze the Hessian of the loss function by decomposing it as:

$$
H _ { L } ( y ) = \underbrace { \big ( H _ { L } ( y ) - H _ { L } ( y ^ { * } ) \big ) } _ { ( \operatorname { A } ) } + \underbrace { \big ( H _ { L } ( y ^ { * } ) - H _ { L _ { G } } ( y ^ { * } ) \big ) } _ { ( \operatorname { B } ) } + \underbrace { H _ { L _ { G } } ( y ^ { * } ) } _ { ( \operatorname { C } ) } .\tag{13}
$$

From (13), we derive Lemma C.12 to lower bound term (B) by some constant factor of $\begin{array} { r } { \dot { \cdot } - \| \theta ^ { * } \| _ { \infty } , } \end{array}$ and Lemma C.13 to lower bound term (A) by some constant factor of $- \operatorname { d i s t } _ { \mathcal { M } } ( y , \hat { y } ^ { * } ) \hat { \mathbf { \ell } } : =$ $- \sqrt { \operatorname { a r c c o s } ( \rho ) ^ { 2 } + \operatorname { a r c c o s } ( \chi ) ^ { 2 } }$ , taken arbitrarily small. Finally, as (C) is lower bounded by a Hermitecoefficient quantity that dominates the other constants, in Lemma C.14, we obtain the positivity of the Hessian for the true loss $H _ { L } ( y )$ throughout the local cap.

Hence, under this implied local strong convexity, in Lemma C.15, by exploiting the the log-drift inequality

$$
\left\langle \nabla _ { \mathcal { M } } L ( y _ { t } ) , \operatorname { L o g } _ { y _ { t } } ( y ^ { * } ) \right\rangle \leq - 2 \mu _ { \operatorname { l o c } } Q _ { t } , \quad Q _ { t } : = \frac { 1 } { 2 } \operatorname { a r c c o s } ( \chi _ { t } ) ^ { 2 } + \frac { 1 } { 2 } \operatorname { a r c c o s } ( \rho _ { t } ) ^ { 2 } ,\tag{14}
$$

we make a standard Riemannian gradient-flow argument to obtain the exponential contraction of dist $\mathfrak { t } _ { \mathcal { M } } ( y , y ^ { * } )$ , in the sense that

$$
\operatorname { d i s t } _ { \mathcal { M } } ( y _ { t } , y ^ { * } ) ^ { 2 } \leq e ^ { - 2 \mu _ { \operatorname { l o c } } ( t - t _ { \operatorname { e s c } } ) } \operatorname { d i s t } _ { \mathcal { M } } ( y _ { t _ { \operatorname { e s c } } } , y ^ { * } ) ^ { 2 } .\tag{15}
$$

Converting the product distance back to overlap gives the strong recovery of

$$
\operatorname* { m i n } \{ \rho _ { t } , \chi _ { t } \} \geq 1 - \varepsilon\tag{16}
$$

after an additional $O ( \log ( 1 / \varepsilon ) )$ time from weak recovery. We formalize this result in Theorem C.16.

**Extension to Discrete-Time SGD** Same as the extension to discrete-time SGD in Section 3.2.1, here we must control stochastic fluctuations of SGD inside the strongly-convex basin to ensure the local contraction. Finishing the discrete-time weak recovery gave by Theorem D.17, we switch the SGD step size to $\begin{array} { r } { \delta _ { \mathrm { l o c } } = \frac { c _ { \mathrm { l o c } } } { d } } \end{array}$ , that is optimal to strong recovery as remarked in RemarkD.18.

Mirroring Lemma C.9, Proposition D.21 shows that after an additional $O ( d )$ iterations beyond weak recovery, the trajectory enters the local strongly-convex cap in discrete-time. Inside this cap, we track the local distance

$$
Q _ { t } : = \frac { 1 } { 2 } \operatorname { a r c c o s } ( \chi _ { t } ) ^ { 2 } + \frac { 1 } { 2 } \operatorname { a r c c o s } ( \rho _ { t } ) ^ { 2 } .\tag{17}
$$

From its one-step recursion in Lemma D.22:

$$
Q _ { t + 1 } \leq Q _ { t } + \delta _ { \operatorname { l o c } } \langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle + \delta _ { \operatorname { l o c } } \Xi _ { t } + C _ { \operatorname { r e t } } \delta _ { \operatorname { l o c } } ^ { 2 } G _ { t } ,\tag{18}
$$

we bound the population drift $\langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle$ by the log-drift inequality (14) in continuous time, and we bound both the martingale fluctuation term $\Xi _ { t } \: \mathrel { \mathop : } = \: \langle g _ { t } - \check { \bar { g } } _ { t } , \mathcal { L } _ { t } \rangle$ and the quadratic gradient term $G _ { t } : = \| g _ { t } \| ^ { 2 }$ in Lemma D.23 by the sharp local self-quenching estimate:

$$
\mathbb { E } [ \Xi _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] \lesssim Q _ { t } ^ { 2 } , \operatorname { a n d } \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] \lesssim d Q _ { t } ,\tag{19}
$$

which show that both the gradient energy and the martingale variance vanish proportionally to the current distance to the teacher. Thus the SGD noise becomes weaker as the iterates approach the teacher: Proposition D.24 proves that one local SGD epoch of length $O ( \delta _ { \mathrm { l o c } } ^ { - 1 } )$ contracts the distance scale by a factor of $1 / 2$ with probability $1 - O ( \delta _ { \mathrm { l o c } } )$ , while the trajectory remains inside the local cap. Iterating dyadic epochs in Proposition D.25 yields $Q _ { t } \leq \varepsilon$ after $O \big ( d \log \textstyle \frac { 1 } { \varepsilon } \big )$ additional samples. We conclude our discrete-time result in Theorem D.26, where we obtained (16), namely the strong recovery under discrete-time SGD, with a total sample complexity of $\begin{array} { r } { O ( d \log ^ { 2 } d ) + O \big ( d \log \frac { 1 } { \varepsilon } \big ) } \end{array}$

## 4 Conclusions and Future Directions

In this work, we studied the Multiscale Single-Index Model, in which a $d ^ { K }$ -dimensional input with multiscale structure is iteratively coarse-grained via local, translation-invariant single-index models, and where the number of scales K corresponds directly to the depth of the associated neural network. Provided the non-linearities are non-degenerate and the planted directions are delocalized, we proved weak and strong recovery of online SGD in the three-layer setting $K   =   2$ using $O ( d ( \bar { \log ( d ) ^ { 2 } } )$ samples.

Our work leaves several open questions ahead of us: the first, most pressing one is to extend the SGD recoverability to general depth $K > 2$ . While [5] provides d-asymptotic strong recovery for general K under the correlation loss, it remains unclear how a general K model behaves under canonical regression objectives such as MSE loss. In our current SGD analysis, the restriction to $K = 2$ is tied to the weak-recovery phase near random initialization. Indeed, the MSE objective decomposes as

$$
\mathcal { L } _ { \operatorname { M S E } } ( \Theta ) = \mathbb { E } \big [ f _ { \Theta } ( X ) ^ { 2 } \big ] - 2 \mathbb { E } \big [ f _ { \Theta } ( X ) f _ { \Theta ^ { * } } ( X ) \big ] + \mathbb { E } \big [ f _ { \Theta ^ { * } } ( X ) ^ { 2 } \big ] .\tag{20}
$$

When $m _ { j } = \langle \theta _ { j } , \theta _ { j } ^ { \star } \rangle \asymp d ^ { - 1 / 2 }$ , the teacher-dependent correlation drift in mode i has size $\textstyle \prod _ { \ell \neq i } m _ { \ell } \asymp$ $d ^ { - ( K - 1 ) / 2 }$ . In contrast, our current first-order bounds allow teacher-independent finite-d self-energy corrections at scale $d ^ { - 1 / 2 }$ . For $K = 2 .$ , these terms occur at the same scale, and our refined thirdmoment and incoherence estimates allow us to prove that the resulting two-overlap dynamics still has a positive cooperative drift to escape mediocrity. For $K > 2 ,$ however, the planted drift is of strictly smaller order, and a first-order Gaussian or norm comparison no longer determines the sign of the overlap evolution. Moreover, unlike the perturbations in the correlation objective, the self-energy corrections are not naturally accompanied by planted-overlap factors. Figure 3, Section A shows the empirical evidence of hardness of MSE loss for $K > 2$

The next natural question is to consider the regime of fixed d (the so-called ‘receptive field’) and diverging depth K; this will also require substantial technical innovation, since our CLT/universality arguments do not directly apply.

Finally, an important limitation of our work is that it imposes a form of scale separation: each layer lives on its dedicated scale. While this is a valid assumption for certain physical data (e.g images), most popular deep architectures do not have scale separation; for instance in ResNets [19]/ NeuralODEs [9] the features remain at the same scale throughout several layers. Building toy models that explain feature learning in these settings remains an outstanding challenge.

## 5 Acknowledgments

GD was partially supported by the Dean’s Undergradaute Research Fund from NYU’s College of Arts and Science. This work was completed during the JB sabbatical visit at the Flatiron Institute, which also provided the computing resources used in the project. The authors would also like to thank Hengzhi Li for helping them running experiments, and Dr. Denny Wu, Yunwei Ren, Hanzhe Wu for reviewing our draft and providing helpful feedback.

## References

[1] Z. Allen-Zhu and Y. Li. What Can ResNet Learn Efficiently, Going Beyond Kernels? 2019.

[2] G. B. Arous, R. Gheissari, and A. Jagannath. Online stochastic gradient descent on non-convex losses from high-dimensional inference, 2021.

[3] J. Barbier, F. Krzakala, N. Macris, L. Miolane, and L. Zdeborová. Optimal errors and phase transitions in high-dimensional generalized linear models. Proceedings of the National Academy of Sciences, 116(12):5451–5460, 2019.

[4] A. Bietti, J. Bruna, and L. Pillaud-Vivien. On learning gaussian multi-index models with gradient flow. arXiv preprint arXiv:2310.19793, 2023.

[5] J. Bruna. The multiscale single-index model: A stylized model for hierarchical feature learning, 2026.

[6] J. Bruna and D. Hsu. Survey on algorithms for multi-index models, 2025.

[7] J. Bruna and S. Mallat. Invariant scattering convolution networks. IEEE Transactions on Pattern Analysis and Machine Intelligence, 35(8):1872–1886, 2013.

[8] J. Bruna, L. Pillaud-Vivien, and A. Zweig. On single index models beyond gaussian data, 2023.

[9] R. T. Q. Chen, Y. Rubanova, J. Bettencourt, and D. Duvenaud. Neural ordinary differential equations, 2019.

[10] N. Cohen, O. Sharir, and A. Shashua. On the expressive power of deep learning: A tensor analysis. In Conference on learning theory, pages 698–728. PMLR, 2016.

[11] H. Cui, L. Pesce, Y. Dandi, F. Krzakala, Y. M. Lu, L. Zdeborová, and B. Loureiro. Asymptotics of feature learning in two-layer networks after one gradient-step. arXiv preprint arXiv:2402.04980, 2024.

[12] A. Damian, J. Lee, and M. Soltanolkotabi. Neural Networks can Learn Representations with Gradient Descent. 2022.

[13] A. Damian, L. Pillaud-Vivien, J. D. Lee, and J. Bruna. Computational-statistical gaps in gaussian single-index models. arXiv preprint arXiv:2403.05529, 2024.

[14] Y. Dandi, F. Krzakala, B. Loureiro, L. Pesce, and L. Stephan. Learning two-layer neural networks, one (giant) step at a time. arXiv preprint arXiv:2305.18270, 2023.

[15] Y. Dandi, L. Pesce, L. Zdeborová, and F. Krzakala. The computational advantage of depth: Learning high-dimensional hierarchical functions with gradient descent, 2025.

[16] R. Dudeja and D. Hsu. Learning single-index models in gaussian space. In Conference On Learning Theory, pages 1887–1930. PMLR, 2018.

[17] R. Eldan and O. Shamir. The power of depth for feedforward neural networks. In Conference on learning theory, pages 907–940. PMLR, 2016.

[18] R. Gheissari and A. Jagannath. Universality of high-dimensional scaling limits of stochastic gradient descent. arXiv preprint arXiv:2512.13634, 2025.

[19] K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition, 2015.

[20] N. Joshi, T. Misiakiewicz, and N. Srebro. On the complexity of learning sparse functions with statistical and gradient queries. arXiv preprint arXiv:2407.05622, 2024.

[21] E. Malach, G. Yehudai, S. Shalev-Schwartz, and O. Shamir. The connection between approximation, depth separation and learnability in neural networks. In Conference on Learning Theory, pages 3265–3295. PMLR, 2021.

[22] S. Mallat. Understanding deep convolutional networks. Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 374(2065):20150203, 2016.

[23] M. Mondelli and A. Montanari. Fundamental limits of weak recovery with applications to phase retrieval. In Conference On Learning Theory, pages 1445–1450. PMLR, 2018.

[24] A. Montanari and E. Richard. A statistical model for tensor pca. Advances in neural information processing systems, 27, 2014.

[25] A. Montanari and Z. Wang. Phase transitions for feature learning in neural networks, 2026.

[26] E. Nichani, A. Damian, and J. D. Lee. Provable guarantees for nonlinear feature learning in three-layer neural networks. Advances in Neural Information Processing Systems, 36, 2023.

[27] S. Oymak and M. Soltanolkotabi. Learning a deep convolutional neural network via tensor decomposition. Information and Inference: A Journal of the IMA, 10(3):1031–1071, 2021.

[28] Y. Ren, Y. Dandi, F. Krzakala, and J. D. Lee. Provable learning of random hierarchy models and hierarchical shallow-to-deep chaining, 2026.

[29] I. Safran and J. Lee. Optimization-based separations for neural networks. In P.-L. Loh and M. Raginsky, editors, Proceedings of Thirty Fifth Conference on Learning Theory, volume 178 of Proceedings of Machine Learning Research, pages 3–64. PMLR, 02–05 Jul 2022.

[30] M. Telgarsky. Benefits of depth in neural networks. In Conference on learning theory, pages 1517–1539. PMLR, 2016.

[31] Z. Wang, E. Nichani, and J. D. Lee. Learning hierarchical polynomials with three-layer neural networks. arXiv preprint arXiv:2311.13774, 2023.

[32] Z. Wang, E. Nichani, and J. D. Lee. Learning hierarchical polynomials with three-layer neural networks, 2023.

## Appendix

- **A Numerical Experiments 10**
- **B Formalized Assumptions 11**
- **C Proof of Continuous-Time Population Dynamics 13**
- C.1 Initialization Event 13
- C.2 General Results on Dynamics 14
- C.3 Weak Recovery 20
- C.4 Strong Recovery 32
- **D Proof of Discrete-Time Online SGD Dynamics 46**
- D.1 Weak Recovery Setups . . 46
- D.2 Weak Recovery Dynamics 60
- D.3 Strong Recovery Setups 75
- D.4 Strong Recovery Dynamics 89
- **E Auxiliary Lemmas 97**
- E.1 Stein Bounds . 97
- E.2 Gradient Bounds 101
- E.3 Summation by Parts 104

## A Numerical Experiments

We illustrate the performance of online SGD on several representative experiments. In order to improve the computational efficiency, we implement an online minibatch version, with batchsize= 64. We set up a learning rate of order $\left[ \eta   =   C \bar { / } ( d \log d ) \right.$ with a parameter C optimized using a small hyper-parameter search. We ran all the experiments on an Apple Macbook pro running on the GPU. We initialize the parameters $( \theta ^ { * } , \beta ^ { * } )$ drawn i.i.d. from the uniform measure, and we initialize $( \theta _ { 0 } , \beta _ { 0 } )$ uniformly at random from the non-negative-overlap hemispheres $\{ \theta ; \theta \cdot \theta ^ { * } \geq 0 \} , \{ \beta ; \beta \cdot \beta ^ { * } \stackrel { \cdot } { \geq } \stackrel { \cdot } { 0 } \}$

**Sample complexity** In Figure 2 we plot the recovery performance of online SGD for varying input $d \in \{ 1 0 , 2 0 , \tilde { 5 } 0 , 1 \tilde { 0 } 0 , 2 0 0 \}$ , for the choice $\phi = \mathrm { G e L \dot { U } }$ . We illustrate the performance by tracking $\operatorname* { m i n } ( \chi _ { t } , \rho _ { t } )$ , running 10 independent seeds and plotting error bars. As predicted by our theory, the algorithm successfully recovers the planted parameters, at a rate that is roughly $n \simeq d \log d .$

**Comparing different** K, d **pair choices** To empirically see the potential of online SGD under MSE loss extends beyond $K > 2$ and compare its performance with correlation loss as studied in our companion work [5], we ran a set of experiments with varying K. Specifically, based on our model set-up, we consider a fixed dimension of model input, $d ^ { K } \stackrel { \centerdot } { = } 1  { \widetilde { 6 } } 7 7 7 2  { \widetilde { 1 6 } }$ , and tested pair choices $( K , d ) \in \{ \bar { ( 2 , 4 0 9 6 ) } , ( 3 , 2 5 6 ) , ( 4 , 6 4 ) , ( 6 , 1 6 ) \}$ for both correlation and MSE loss. All experiments use normalized $\phi = \mathrm { G e L U }$ activations, a learning rate of $\eta = 0 . 0 0 0 3 9 1$ , minibatches of size 16, and $2 ^ { 2 7 }$ training examples across 10 random seeds. As the figure shows, only for $K = 2$ do we see reliable recovery for both losses. Their performance diverges substantially as depth increases, with correlation loss exhibits meaningful recovery among all remaining trials.

**Testing non-degeneracy assumption** Finally, we investigate the effect of removing the non-degeneracy assumption, by using instead $\phi = \mathrm { H e _ { 2 } }$ , which has information exponent 2. Figure 4 shows that, in this setting, online SGD does not make significant progress, even at timescales $n \gg d ^ { 2 }$

![](images/page_10_chart_1.jpg)

Figure 2: Tracking the overlaps with varying d for the choice $\phi = \mathrm { G e l u }$

## B Formalized Assumptions

Let $G \sim N(0,1)$ , and write the Hermite expansions $\begin{array} { r } { \phi = \sum _ { k \geq 0 } a _ { k } h _ { k } } \end{array}$ and $\begin{array} { r } { \psi = \sum _ { k \geq 0 } \alpha _ { k } h _ { k } } \end{array}$ in the normalized Hermite basis. We assume:

(A1) **Normalization.** $\mathbb { E } \phi ( G ) = 0$ and $\mathbb { E } \phi ( G ) ^ { 2 } = 1$

(A2) **Non-degeneracy.** The first Hermite coefficients are nonzero:

$$
a _ { 1 } = \mathbb { E } [ G \phi ( G ) ] = \mathbb { E } [ \phi ^ { \prime } ( G ) ] \neq 0 , \qquad \alpha _ { 1 } = \mathbb { E } [ G \psi ( G ) ] = \mathbb { E } [ \psi ^ { \prime } ( G ) ] \neq 0 .
$$

(A3) **Regularity of activation function.** The inner activation $\phi \in C ^ { 3 } ( \mathbb { R } )$ and outer activation $\psi \in C _ { b } ^ { 4 } ( \mathbb { R } )$ have finite regularity constants

$$
L _ { \phi } : = \| \phi ^ { \prime } \| _ { \infty } + \| \phi ^ { \prime \prime } \| _ { \infty } + \| \phi ^ { \prime \prime \prime } \| _ { \infty } , \qquad L _ { \psi } : = \operatorname* { m a x } _ { 0 \leq j \leq 4 } \| \psi ^ { ( j ) } \| _ { \infty } .
$$

Here $C _ { b } ^ { 4 } ( \mathbb { R } )$ requires $\psi$ and its derivatives through order four to be bounded; ϕ itself need not be bounded.

(A4) **Initialization.** The initial second layer student parameter and the teacher parameter are uniformly sampled from the unit sphere: $\theta _ { 0 } , \theta ^ { * } \stackrel { \cdot } { \sim } \mathrm { U n i f } ( \mathbb { S } ^ { d - 1 } )$ and set the initial overlap to be of the order $d ^ { - 1 / 2 }$ The initialization distribution of the overlap satisfies

$$
\mathcal { E } _ { \operatorname { o v } } : = \left\{ \rho _ { 0 } , \chi _ { 0 } \in [ c _ { \operatorname { i n i t } } d ^ { - 1 / 2 } , C _ { \operatorname { i n i t } } d ^ { - 1 / 2 } ] \right\} .
$$

Below, we made two remarks, for (A3) and for (A4) respectively:

**Remark B.1.** Assumption (A3) implies all moment conditions used below. Indeed, since $\| \phi ^ { \prime } \| _ { \infty } <$ $\infty ,$

$$
| \phi ( x ) | \leq | \phi ( 0 ) | + \| \phi ^ { \prime } \| _ { \infty } | x | .
$$

Hence $\phi ( G )$ has finite Gaussian moments of every order. Moreover, for $1 \leq j \leq 3$ , the derivatives $\phi ^ { ( j ) }$ are bounded. Therefore, for every finite $p \geq 1$

$$
\operatorname* { m a x } _ { 0 \leq j \leq 3 } \mathbb { E } \left[ ( 1 + | G | ) ^ { p } | \phi ^ { ( j ) } ( G ) | ^ { p } \right] < \infty , \qquad G \sim N ( 0 , 1 ) ,
$$

where $\phi ^ { ( 0 ) } = \phi$ . In particular,

$$
\mathbb { E } | \phi ( G ) | ^ { 8 } < \infty , \qquad \mathbb { E } | \phi ^ { \prime } ( G ) | ^ { 8 } < \infty ,
$$

and

$$
\mathbb { E } \big [ ( 1 + | \phi ( G ) | ^ { 2 } ) | \phi ^ { \prime } ( G ) | ^ { 2 } \big ] < \infty , \qquad \mathbb { E } \big [ | \phi ( G ) | \thinspace | \phi ^ { \prime } ( G ) | ^ { 2 } \big ] < \infty .
$$

![](images/page_11_chart_0.jpg)

Figure 3: Comparison between MSE and Correlation Loss, for various pairs of K, d with $d ^ { K } =$ 16777216, using ϕ = GeLU.

![](images/page_12_chart_1.jpg)

Figure 4: Comparison between $\phi = \mathrm { G e L U }$ and $\phi = \mathrm { H e _ { 2 } }$

Finally, if Y is sub-Gaussian, then $\phi ( Y )$ is sub-Gaussian, with

$$
\| \phi ( Y ) \| _ { \psi _ { 2 } } \leq C \big ( | \phi ( 0 ) | + L _ { \phi } \| Y \| _ { \psi _ { 2 } } \big ) ,
$$

for a universal constant C. This follows from the same Lipschitz bound.

**Remark B.2.** By standard concentration of the uniform measure (e.g. [4]), the event $\mathcal { E } _ { \mathrm { o v } }$ in (A4) will happen with probability at least $p _ { 0 } > 0$ independent of d for the uniform initialization.

Fix $K > 0$ . We work on the event

$$
\mathcal { E } _ { 0 } ( K ) : = \mathcal { E } _ { \operatorname { o v } } \cap \mathcal { E } _ { \operatorname { d e l o c } } ( K ) ,
$$

where

$$
\mathcal { E } _ { \operatorname { d e l o c } } ( K ) : = \left\{ \| \theta _ { 0 } \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } , \quad \| \theta _ { 0 } \| _ { 3 } ^ { 3 } + \| \theta ^ { * } \| _ { 3 } ^ { 3 } \leq C _ { K } d ^ { - 1 / 2 } \right\} .
$$

By Lemma C.1, given $\theta _ { 0 } , \theta ^ { * } \sim \mathrm { U n i f } ( \mathbb { S } ^ { d - 1 } ) , \mathcal { E } _ { \mathrm { d e l o c } } ( K )$ holds with probability at least $1 - d ^ { - K }$

## C Proof of Continuous-Time Population Dynamics

## C.1 Initialization Event

**Lemma C.1** (Delocalization of random spherical vectors). Let $u \sim \mathrm { U n i f } ( \mathbb { S } ^ { d - 1 } )$ . Then, for every fixed $K > 0 ,$ , there exists a constant $C _ { K } < \infty$ , independent of d, such that

$$
\mathbb { P } \left( \| u \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } \quad { a n d } \quad \| u \| _ { 3 } ^ { 3 } \leq C _ { K } d ^ { - 1 / 2 } \right) \geq 1 - d ^ { - K } .\tag{21}
$$

Consequently, ${ i f } \theta _ { 0 } , \theta ^ { * }$ are independent uniform random vectors on $\mathbb { S } ^ { d - 1 }$ , then, after increasing $C _ { K }$ with probability at least $1 - d ^ { \frac { 1 } { } K }$

$$
\| \theta _ { 0 } \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } ,\tag{22}
$$

and

$$
\begin{aligned} { \| \theta _ { 0 } \| _ { 3 } ^ { 3 } + \| \theta ^ { * } \| _ { 3 } ^ { 3 } \leq C _ { K } d ^ { - 1 / 2 } . } \\ \end{aligned}\tag{23}
$$

Proof. Write

$$
u = \frac { g } { \| g \| _ { 2 } } , \qquad g = ( g _ { 1 } , \ldots , g _ { d } ) , \qquad g _ { i } \stackrel { \operatorname { i i d } } { \sim } N ( 0 , 1 ) .
$$

Standard Gaussian concentration gives, for every fixed $K > 0 ,$ after choosing $C _ { K }$ large enough,

$$
\operatorname* { m a x } _ { 1 \leq i \leq d } | g _ { i } | \leq C _ { K } \sqrt { \operatorname { l o g } d } , \qquad \| g \| _ { 2 } ^ { 2 } \geq \frac { d } { 2 }
$$

with probability at least $1 - d ^ { - K }$ . Hence

$$
\| u \| _ { \infty } = \frac { \operatorname* { m a x } _ { i } | g _ { i } | } { \| g \| _ { 2 } } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } .
$$

For the third moment,

$$
\| u \| _ { 3 } ^ { 3 } = \sum _ { i = 1 } ^ { d } | u _ { i } | ^ { 3 } = \frac { \sum _ { i = 1 } ^ { d } | g _ { i } | ^ { 3 } } { \| g \| _ { 2 } ^ { 3 } } .
$$

By a standard concentration bound for sums of iid variables with finite moments, for every fixed $\dot { K } > 0$ there exists $C _ { K } < \infty$ such that

$$
\sum _ { i = 1 } ^ { d } | g _ { i } | ^ { 3 } \leq C _ { K } d .
$$

with probability at least $1 - d ^ { - K }$ . Combining this with $\| g \| _ { 2 } ^ { 2 } \geq d / 2$ , we get

$$
\| u \| _ { 3 } ^ { 3 } \leq \frac { C _ { K } d } { ( d / 2 ) ^ { 3 / 2 } } \leq C _ { K } d ^ { - 1 / 2 } .
$$

This proves (21). By a union bound applied to $\theta _ { 0 }$ and $\theta ^ { * }$ , we get (22) and (23), respectively. □

## C.2 General Results on Dynamics

**Lemma C.2** (Uniform first-order gradient comparison). Assume $( A I )$ and $( A 3 ) _ { i }$ , then there exist constants $C _ { \beta } ^ { ( 1 ) } , C _ { \theta } ^ { ( 1 ) } > 0 ,$ , independent of d, such that uniformly for all $( \theta , \beta )$ with $\rho , \chi \geq 0$

$$
| \langle \nabla _ { \mathbb { S } , \beta } ( L - L _ { G } ) ( \theta , \beta ) , \beta ^ { * } \rangle | \leq C _ { \beta } ^ { ( 1 ) } \eta .\tag{24}
$$

$$
| \langle \nabla _ { \mathbb { S } , \theta } ( L - L _ { G } ) ( \theta , \beta ) , \theta ^ { * } \rangle | \leq C _ { \theta } ^ { ( 1 ) } \eta .\tag{25}
$$

Proof. Throughout the proof, constants may change from line to line but depend only on the model and moment constants, not on $d , \theta , \theta ^ { * } , \beta , \beta ^ { * }$

Set

$$
U _ { i } : = x ^ { ( i ) } \cdot \beta , \qquad U _ { i } ^ { * } : = x ^ { ( i ) } \cdot \beta ^ { * } ,
$$

so that $( U _ { i } , U _ { i } ^ { * } ) _ { i = 1 } ^ { d }$ are iid centered Gaussian pairs with correlation $\rho .$ Define

$$
X _ { i } : = \phi ( U _ { i } ) , \qquad X _ { i } ^ { * } : = \phi ( U _ { i } ^ { * } ) ,
$$

and

$$
S : = \sum _ { i = 1 } ^ { d } \theta _ { i } X _ { i } , \qquad S ^ { * } : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } X _ { i } ^ { * } .
$$

Then

$$
\mathbb { E } [ X _ { i } ] = \mathbb { E } [ X _ { i } ^ { * } ] = 0 , \qquad \mathbb { E } [ X _ { i } ^ { 2 } ] = \mathbb { E } [ ( X _ { i } ^ { * } ) ^ { 2 } ] = 1 , \qquad \mathbb { E } [ X _ { i } X _ { i } ^ { * } ] = \kappa ( \rho ) .
$$

Let $( \Gamma _ { i } , \Gamma _ { i } ^ { * } ) _ { i = 1 } ^ { d }$ be iid Gaussian pairs with the same covariance matrix

$$
\begin{aligned} { \mathbb { E } [ \Gamma _ { i } ^ { 2 } ] = \mathbb { E } [ ( \Gamma _ { i } ^ { * } ) ^ { 2 } ] = 1 , \qquad \mathbb { E } [ \Gamma _ { i } \Gamma _ { i } ^ { * } ] = \kappa ( \rho ) , } \\ \end{aligned}
$$

and write

$$
S _ { G } : = \sum _ { i = 1 } ^ { d } \theta _ { i } \Gamma _ { i } , \qquad S _ { G } ^ { * } : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \Gamma _ { i } ^ { * } .
$$

Step 1: the θ-gradient comparison. Let

$$
w : = P _ { \theta ^ { \perp } } \theta ^ { * } = \theta ^ { * } - \chi \theta .
$$

Then

$$
\langle \nabla _ { \mathbb { S } , \theta } L ( \theta , \beta ) , \theta ^ { * } \rangle = 2 \mathbb { E } \left[ ( \psi ( S ) - \psi ( S ^ { * } ) ) \psi ^ { \prime } ( S ) \sum _ { i = 1 } ^ { d } w _ { i } X _ { i } \right] .
$$

The same formula holds for $L _ { G }$ , with $( X , X ^ { * } )$ replaced by (Γ, Γ∗). Hence it is enough to compare the expectations of

$$
h ( x , x ^ { * } ) : = 2 \big ( \psi ( x \cdot \theta ) - \psi ( x ^ { * } \cdot \theta ^ { * } ) \big ) \psi ^ { \prime } ( x \cdot \theta ) ( x \cdot w ) .
$$

We apply Corollary E.2. Fix a block $j ,$ condition on all other blocks, and write

$$
\begin{aligned} { s } & { { } : = x _ { j } , \qquad t : = x _ { j } ^ { * } , } \\ { \ell _ { 1 } = \theta _ { j } s + S _ { 1 } , \qquad } & { { } \ell _ { 2 } = w _ { j } s + S _ { 2 } , \qquad \ell _ { 3 } = \theta _ { j } ^ { * } t + S _ { 3 } , } \\ \end{aligned}
$$

where $S _ { 1 } , S _ { 2 } , S _ { 3 }$ are the leave-out sums. Then

$$
h ( s , t ) = 2 ( \psi ( \ell _ { 1 } ) - \psi ( \ell _ { 3 } ) ) \psi ^ { \prime } ( \ell _ { 1 } ) \ell _ { 2 } .
$$

Since $\psi \in C _ { b } ^ { 4 }$ , every third partial derivative $\partial _ { s } ^ { a } \partial _ { t } ^ { b } h , a + b = 3$ , is a finite sum of terms of the two following types:

$$
C   | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } | \ell _ { 2 } | , \qquad a + b = 3 ,
$$

and

$$
C \left| w _ { j } \right| | \theta _ { j } | ^ { a ^ { \prime } } | \theta _ { j } ^ { * } | ^ { b ^ { \prime } } , \qquad a ^ { \prime } + b ^ { \prime } = 2 .
$$

At every hybrid vector in the Lindeberg interpolation,

$$
\mathbb { E } | \ell _ { 2 } | \leq C \| w \| _ { 2 } \leq C .
$$

Therefore

$$
\mathbb { E } \left[ \left| \partial _ { s } ^ { a } \partial _ { t } ^ { b } h ( W ) \right| \right] \leq C \left( | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } + | w _ { j } | \sum _ { a ^ { \prime } + b ^ { \prime } = 2 } | \theta _ { j } | ^ { a ^ { \prime } } | \theta _ { j } ^ { * } | ^ { b ^ { \prime } } \right) .
$$

Summing over $j$ and over $a + b = 3$ , we get

$$
| \mathbb { E } h ( X , X ^ { * } ) - \mathbb { E } h ( \Gamma , \Gamma ^ { * } ) | \leq C \left[ \sum _ { j } \sum _ { a + b = 3 } | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } + \sum _ { j } | w _ { j } | \sum _ { a ^ { \prime } + b ^ { \prime } = 2 } | \theta _ { j } | ^ { a ^ { \prime } } | \theta _ { j } ^ { * } | ^ { b ^ { \prime } } \right] .\tag{26}
$$

The first sum is bounded by

$$
C ( \| \theta \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } ) .
$$

Indeed,

$$
\sum _ { j } | \theta _ { j } | ^ { 3 } \leq \| \theta \| _ { \infty } , \qquad \sum _ { j } | \theta _ { j } | ^ { 2 } | \theta _ { j } ^ { * } | \leq \| \theta ^ { * } \| _ { \infty } ,
$$

and similarly for the remaining degree-three monomials. For the second sum, use

$$
\begin{aligned} { \| w \| _ { \infty } = \| \theta ^ { * } - \chi \theta \| _ { \infty } \leq \| \theta ^ { * } \| _ { \infty } + \| \theta \| _ { \infty } = \eta , } \\ \end{aligned}
$$

and $\begin{aligned} { \| w \| _ { 2 } , \| \theta \| _ { 2 } , \| \theta ^ { * } \| _ { 2 } \leq C } \\ \end{aligned}$ , to obtain

$$
\sum _ { j } | w _ { j } | \sum _ { a ^ { \prime } + b ^ { \prime } = 2 } | \theta _ { j } | ^ { a ^ { \prime } } | \theta _ { j } ^ { * } | ^ { b ^ { \prime } } \leq C \eta .
$$

Thus

$$
| \langle \nabla _ { \mathbb { S } , \theta } ( L - L _ { G } ) ( \theta , \beta ) , \theta ^ { * } \rangle | \leq C \eta .
$$

This proves the θ-gradient comparison.

Step 2: exact formula for the β-gradient. Let

$$
b : = P _ { \beta ^ { \perp } } \beta ^ { * } = \beta ^ { * } - \rho \beta .
$$

Then

$$
\begin{array} { r } { \langle \nabla _ { \mathbb { S } , \beta } L ( \theta , \beta ) , \beta ^ { * } \rangle = \langle \nabla _ { \beta } L ( \theta , \beta ) , b \rangle . } \end{array}
$$

Differentiating S in the direction b gives

$$
D _ { b } S = \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( U _ { i } ) H _ { i } , \qquad H _ { i } : = x ^ { ( i ) } \cdot b .
$$

Hence

$$
\langle \nabla _ { \mathbb { S } , \beta } L ( \theta , \beta ) , \beta ^ { * } \rangle = 2 \mathbb { E } \left[ ( \psi ( S ) - \psi ( S ^ { * } ) ) \psi ^ { \prime } ( S ) \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( U _ { i } ) H _ { i } \right] .
$$

For each $i , H _ { i } = U _ { i } ^ { * } - \rho U _ { i } ,$ so $H _ { i }$ is centered Gaussian with variance $1 - \rho ^ { 2 } ,$ , independent of $U _ { i }$ Moreover $U _ { i } ^ { * } = \rho \vec { U _ { i } } + H _ { i } . \mathrm { ~ A ~ }$ pplying Gaussian integration by parts in the $H _ { i } .$ -variable gives

$$
\mathbb { E } \left[ ( \psi ( S ) - \psi ( S ^ { * } ) ) \psi ^ { \prime } ( S ) \theta _ { i } \phi ^ { \prime } ( U _ { i } ) H _ { i } \right] = - ( 1 - \rho ^ { 2 } ) \theta _ { i } \theta _ { i } ^ { * } \mathbb { E } \left[ \psi ^ { \prime } ( S ) \psi ^ { \prime } ( S ^ { * } ) \phi ^ { \prime } ( U _ { i } ) \phi ^ { \prime } ( U _ { i } ^ { * } ) \right] .
$$

Therefore

$$
- \left\langle \nabla _ { \mathbb { S } , \beta } L ( \theta , \beta ) , \beta ^ { * } \right\rangle = 2 ( 1 - \rho ^ { 2 } ) \sum _ { i = 1 } ^ { d } \theta _ { i } \theta _ { i } ^ { * } \mathbb { E } \left[ \psi ^ { \prime } ( S ) \psi ^ { \prime } ( S ^ { * } ) \phi ^ { \prime } ( U _ { i } ) \phi ^ { \prime } ( U _ { i } ^ { * } ) \right] .\tag{27}
$$

Step 3: leave-one-out reduction for the true $\beta .$ gradient. Set

$$
F ( r , s ) : = \psi ^ { \prime } ( r ) \psi ^ { \prime } ( s ) , \qquad q _ { i } : = \phi ^ { \prime } ( U _ { i } ) \phi ^ { \prime } ( U _ { i } ^ { * } ) , \qquad c _ { i } : = \theta _ { i } \theta _ { i } ^ { * } .
$$

Also define

$$
S _ { - i } : = S - \theta _ { i } X _ { i } , \qquad S _ { - i } ^ { * } : = S ^ { * } - \theta _ { i } ^ { * } X _ { i } ^ { * } .
$$

Since $S _ { - i } , S _ { - i } ^ { * }$ <sup>are</sup> independent of $( U _ { i } , U _ { i } ^ { * } )$ ,

$$
\mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) q _ { i } ] = \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) ] \mathbb { E } [ q _ { i } ] .
$$

By the Hermite identity,

$$
\mathbb { E } [ q _ { i } ] = \mathbb { E } [ \phi ^ { \prime } ( U _ { i } ) \phi ^ { \prime } ( U _ { i } ^ { * } ) ] = \kappa ^ { \prime } ( \rho ) .
$$

Moreover, since F is Lipschitz and the stated moment assumptions imply

$$
\operatorname* { s u p } _ { \rho \in [ 0 , 1 ] } \mathbb { E } \left[ ( | X _ { i } | + | X _ { i } ^ { * } | ) | q _ { i } | \right] < \infty ,
$$

we have

$$
\big | \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] - \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) q _ { i } ] \big | \leq C ( | \theta _ { i } | + | \theta _ { i } ^ { * } | ) .
$$

Multiplying by $| c _ { i } |$ and summing,

$$
\sum _ { i = 1 } ^ { d } | c _ { i } | ( | \theta _ { i } | + | \theta _ { i } ^ { * } | ) \leq \sum _ { i } | \theta _ { i } | ^ { 2 } | \theta _ { i } ^ { * } | + \sum _ { i } | \theta _ { i } | | \theta _ { i } ^ { * } | ^ { 2 } \leq \| \theta ^ { * } \| _ { \infty } + \| \theta \| _ { \infty } = \eta .
$$

Thus

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] = \kappa ^ { \prime } ( \rho ) \sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) ] + O ( \eta ) .
$$

Similarly,

$$
\big | \mathbb { E } [ F ( S , S ^ { * } ) ] - \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) ] \big | \leq C ( | \theta _ { i } | + | \theta _ { i } ^ { * } | ) ,
$$

and the same summation estimate gives

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) ] = \left( \sum _ { i = 1 } ^ { d } c _ { i } \right) \mathbb { E } [ F ( S , S ^ { * } ) ] + O ( \eta ) .
$$

Since $\begin{array} { r } { \sum _ { i } c _ { i } = \theta \cdot \theta ^ { * } = \chi , } \end{array}$ we conclude

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] = \kappa ^ { \prime } ( \rho ) \chi \mathop { \mathbb { E } } [ F ( S , S ^ { * } ) ] + O ( \eta ) .\tag{28}
$$

Step 4: Stein comparison for the two-dimensional statistic. Apply Corollary E.2 to

$$
h ( x , x ^ { * } ) : = F ( x \cdot \theta , x ^ { * } \cdot \theta ^ { * } ) .
$$

For a fixed block $j ,$ the third partials have the form

$$
\partial _ { s } ^ { a } \partial _ { t } ^ { b } h = \theta _ { j } ^ { a } ( \theta _ { j } ^ { * } ) ^ { b } \partial _ { 1 } ^ { a } \partial _ { 2 } ^ { b } F ( \ell _ { 1 } , \ell _ { 2 } ) , \qquad a + b = 3 .
$$

Since $F \in C _ { b } ^ { 3 } ( \mathbb { R } ^ { 2 } )$

$$
\mathbb { E } \left[ | \partial _ { s } ^ { a } \partial _ { t } ^ { b } h ( W ) | \right] \leq C | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } .
$$

Therefore

$$
| \mathbb { E } [ F ( S , S ^ { * } ) ] - \mathbb { E } [ F ( S _ { G } , S _ { G } ^ { * } ) ] | \leq C \sum _ { j } \sum _ { a + b = 3 } | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } \leq C \eta .
$$

Combining this with (28), and using that $\kappa ^ { \prime } ( \rho )$ and $\chi$ are bounded on the entry corridor, gives

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] = \kappa ^ { \prime } ( \rho ) \chi \mathop { \mathbb { E } } [ F ( S _ { G } , S _ { G } ^ { * } ) ] + O ( \eta ) .\tag{29}
$$

Step 5: identify the Gaussian $\beta .$ gradient. In the Gaussian equivalent model,

$$
L _ { G } ( \theta , \beta ) = \Phi ( \chi , \rho ) , \qquad \Phi ( \chi , \rho ) = 2 \sum _ { k \geq 1 } \alpha _ { k } ^ { 2 } \left[ 1 - ( \kappa ( \rho ) \chi ) ^ { k } \right] .
$$

Equivalently, by Price’s identity applied to the Gaussian pair $( S _ { G } , S _ { G } ^ { * } )$

$$
- \Phi _ { \rho } ( \chi , \rho ) = 2 \kappa ^ { \prime } ( \rho ) \chi \mathbb { E } [ \psi ^ { \prime } ( S _ { G } ) \psi ^ { \prime } ( S _ { G } ^ { * } ) ] .
$$

Since

$$
\begin{array} { r } { \nabla _ { \mathbb { S } , \beta } L _ { G } = \Phi _ { \rho } ( \chi , \rho ) P _ { \beta ^ { \perp } } \beta ^ { * } , } \end{array}
$$

we have

$$
- \left\langle \nabla _ { \mathbb { S } , \beta } L _ { G } ( \theta , \beta ) , \beta ^ { * } \right\rangle = 2 ( 1 - \rho ^ { 2 } ) \kappa ^ { \prime } ( \rho ) \chi \mathbb { E } [ \psi ^ { \prime } ( S _ { G } ) \psi ^ { \prime } ( S _ { G } ^ { * } ) ] .\tag{30}
$$

Comparing (27), (29), and (30), we obtain

$$
| \langle \nabla _ { \mathbb { S } , \beta } ( L - L _ { G } ) ( \theta , \beta ) , \beta ^ { * } \rangle | \leq C ( 1 - \rho ^ { 2 } ) \eta \leq C \eta .
$$

This proves the $\beta .$ -gradient comparison.

Combining the two block estimates gives the lemma.

**Lemma C.3** (Uniform positive-overlap drift). Assume Lemma C.2. On the positive overlap region $\rho , \chi \geq 0 ,$ , the population gradient flow satisfies

$$
\dot { \rho } _ { t } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \eta _ { t } , \qquad \dot { \chi } _ { t } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - b _ { \chi } \eta _ { t } ,\tag{31}
$$

where $a _ { \rho } , a _ { \chi } , b _ { \rho } , b _ { \chi } > 0$ are independent of d.

Proof. With the population flow defined in (5), we have

$$
\begin{array} { l } { \dot { \rho } _ { t } = - \left\langle \nabla _ { \mathbb { S } , \beta } L ( \theta _ { t } , \beta _ { t } ) , \beta ^ { * } \right\rangle , \qquad \dot { \chi } _ { t } = - \left\langle \nabla _ { \mathbb { S } , \theta } L ( \theta _ { t } , \beta _ { t } ) , \theta ^ { * } \right\rangle . } \\ \end{array}
$$

We first compute the Gaussian drifts exactly. Recall that

$$
L _ { G } ( \theta , \beta ) = \Phi ( \chi , \rho ) , \qquad \Phi ( \chi , \rho ) = 2 \sum _ { k \geq 1 } \alpha _ { k } ^ { 2 } \left[ 1 - ( \kappa ( \rho ) \chi ) ^ { k } \right] ,
$$

where $\begin{array} { r } { \kappa ( \rho ) = \sum _ { \ell \geq 1 } a _ { \ell } ^ { 2 } \rho ^ { \ell } } \end{array}$

For the first layer,

$$
\begin{array} { r } { \nabla _ { \mathbb { S } , \beta } L _ { G } = \Phi _ { \rho } ( \chi , \rho ) P _ { \beta ^ { \perp } } \beta ^ { * } = \Phi _ { \rho } ( \chi , \rho ) ( \beta ^ { * } - \rho \beta ) . } \end{array}
$$

Hence

$$
- \left\langle \nabla _ { \mathbb { S } , \beta } L _ { G } , \beta ^ { * } \right\rangle = - \Phi _ { \rho } ( \chi , \rho ) ( 1 - \rho ^ { 2 } ) .
$$

Moreover,

$$
- \Phi _ { \rho } ( \chi , \rho ) = 2 \chi \kappa ^ { \prime } ( \rho ) \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } ( \kappa ( \rho ) \chi ) ^ { k - 1 } .
$$

On the positive-overlap region $\rho , \chi \geq 0$ , all terms are nonnegative. Keeping only the $k = 1$ term gives

$$
- \Phi _ { \rho } ( \chi , \rho ) \geq 2 \alpha _ { 1 } ^ { 2 } \chi \kappa ^ { \prime } ( \rho ) .
$$

Since

$$
\kappa ^ { \prime } ( \rho ) = \sum _ { \ell \geq 1 } \ell a _ { \ell } ^ { 2 } \rho ^ { \ell - 1 } \geq a _ { 1 } ^ { 2 } \qquad ( \rho \geq 0 ) ,
$$

we obtain

$$
- \left\langle \nabla _ { \mathbb { S } , \beta } L _ { G } , \beta ^ { * } \right\rangle \geq 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \chi ( 1 - \rho ^ { 2 } ) .
$$

Similarly,

$$
\begin{array} { r } { \nabla _ { \mathbb { S } , \theta } L _ { G } = \Phi _ { \chi } ( \chi , \rho ) P _ { \theta ^ { \perp } } \theta ^ { * } = \Phi _ { \chi } ( \chi , \rho ) ( \theta ^ { * } - \chi \theta ) , } \end{array}
$$

so

$$
- \left\langle \nabla _ { \mathbb { S } , \theta } L _ { G } , \theta ^ { * } \right\rangle = - \Phi _ { \chi } ( \chi , \rho ) ( 1 - \chi ^ { 2 } ) .
$$

Now

$$
- \Phi _ { \chi } ( \chi , \rho ) = 2 \kappa ( \rho ) \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } ( \kappa ( \rho ) \chi ) ^ { k - 1 } .
$$

Again all terms are nonnegative on $\rho , \chi \geq 0 ,$ so

$$
- \Phi _ { \chi } ( \chi , \rho ) \geq 2 \alpha _ { 1 } ^ { 2 } \kappa ( \rho ) .
$$

Since

$$
\kappa ( \rho ) = \sum _ { \ell \geq 1 } a _ { \ell } ^ { 2 } \rho ^ { \ell } \geq a _ { 1 } ^ { 2 } \rho \qquad ( \rho \geq 0 ) ,
$$

we get

$$
- \left\langle \nabla _ { \mathbb { S } , \theta } L _ { G } , \theta ^ { * } \right\rangle \geq 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \rho ( 1 - \chi ^ { 2 } ) .
$$

Now transfer the Gaussian drift to the true population loss. By (24) from Lemma C.2,

$$
\begin{aligned} { \dot { \rho } _ { t } } & { { } = - \left\langle \nabla _ { \mathbb { S } , \beta } L _ { G } ( \theta _ { t } , \beta _ { t } ) , \beta ^ { * } \right\rangle - \left\langle \nabla _ { \mathbb { S } , \beta } ( L - L _ { G } ) ( \theta _ { t } , \beta _ { t } ) , \beta ^ { * } \right\rangle } \\ { } & { { } \geq 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - C _ { \beta } ^ { ( 1 ) } \eta _ { t } . } \\ \end{aligned}
$$

Likewise, by (25) from Lemma C.2,

$$
\begin{aligned} { \dot { \chi } _ { t } } & { { } = - \left\langle \nabla _ { \mathbb { S } , \theta } L _ { G } ( \theta _ { t } , \beta _ { t } ) , \theta ^ { * } \right\rangle - \left\langle \nabla _ { \mathbb { S } , \theta } ( L - L _ { G } ) ( \theta _ { t } , \beta _ { t } ) , \theta ^ { * } \right\rangle } \\ { } & { { } \geq 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - C _ { \theta } ^ { ( 1 ) } \eta _ { t } . } \\ \end{aligned}
$$

Thus the claimed inequalities hold with

$$
a _ { \rho } = a _ { \chi } : = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } , \qquad b _ { \rho } : = C _ { \beta } ^ { ( 1 ) } , \qquad b _ { \chi } : = C _ { \theta } ^ { ( 1 ) } .
$$

□

**Lemma** $\mathbf { C . 4 }   ( \ell _ { \infty }$ control). Under our assumptions,

$$
\dot { \eta } _ { t } \leq C _ { 1 } \rho _ { t } \| \theta ^ { * } \| _ { \infty } + C _ { 2 } \chi _ { t } \rho _ { t } \eta _ { t } + O ( \eta _ { t } ^ { 2 } ) \; .\tag{32}
$$

Proof. By definition, we have

$$
\mathcal { L } = \mathbb { E } _ { ( z , z ^ { * } ) \sim \phi _ { \# } \gamma _ { \beta \cdot \beta ^ { * } } } [ | \psi ( z \cdot \theta ) - \psi ( z ^ { * } \cdot \theta ^ { * } ) | ^ { 2 } ]
$$

so

$$
\nabla _ { \theta } \mathcal { L } = \mathbb { E } _ { ( z , z ^ { * } ) \sim \phi _ { \# } \gamma _ { \beta \cdot \beta ^ { * } } } [ ( \psi ( z \cdot \theta ) - \psi ( z ^ { * } \cdot \theta ^ { * } ) ) \psi ^ { \prime } ( z \cdot \theta ) z ] \; .
$$

Call ν the law of $\phi ( w )$ , where $w \sim N(0,1)$ . The random vector z is then drawn from $\nu ^ { \otimes d }$ . Let us now analyze the two terms in the RHS.

The first term reads $\mathbb { E } [ F ( z \cdot \theta ) z ]$ for $F$ of the form $F   =   \psi \psi ^ { \prime }$ . Assume that $F ^ { \prime }$ is Lipschitz. A second-order Taylor expansion of $F$ yields

$$
F ( z \cdot \theta ) = F ( z _ { 1 } \theta _ { 1 } + z _ { - 1 } \cdot \theta _ { - 1 } )\tag{33}
$$

$$
= F ( z _ { - 1 } \cdot \theta _ { - 1 } ) + F ^ { \prime } ( z _ { - 1 } \cdot \theta _ { - 1 } ) \theta _ { 1 } z _ { 1 } + \frac { 1 } { 2 } \theta _ { 1 } ^ { 2 } z _ { 1 } ^ { 2 } F ^ { \prime \prime } ( M ) \; ,\tag{34}
$$

and therefore, for all $i \in [ d ]$

$$
\begin{aligned} { \mathbb { E } [ F ( z \cdot \theta ) z _ { i } ] = \theta _ { i } \mathbb { E } [ F ^ { \prime } ( z _ { - i } \cdot \theta _ { - i } ) ] + O ( \theta _ { i } ^ { 2 } ) \; . } \\ \end{aligned}\tag{35}
$$

Now, for each θ and $i \in [ d ]$ , consider $\mu _ { i } = \operatorname { L a w } ( \textstyle \sum _ { j \neq i } \theta _ { j } z _ { j } ) \in \mathcal { P } ( \mathbb { R } )$ , where $z _ { j } \sim \nu$ iid. We claim that

$$
\operatorname* { s u p } _ { i , i ^ { \prime } } W _ { 1 } ( \mu _ { i } , \mu _ { i ^ { \prime } } ) = O ( \| \theta \| _ { \infty } ) \: .\tag{36}
$$

Indeed, fix $i , i ^ { \prime }$ and consider the coupling $( Y _ { i } , Y _ { i ^ { \prime } } ) \sim \Gamma _ { \mu _ { i } , \mu _ { i ^ { \prime } } }$ given by $Y _ { i } = W { + } \theta _ { i } Z , Y _ { i ^ { \prime } } = W { + } \theta _ { i ^ { \prime } } Z$ where $Z \sim \nu$ and $\begin{array} { r } { W = \sum _ { j \neq i , i ^ { \prime } } \hat { \theta _ { j } z _ { j } } } \end{array}$ , with $z _ { j } \sim \nu$ independently of Z. We then have

$$
W _ { 1 } ( \mu _ { i } , \mu _ { i ^ { \prime } } ) \leq \mathbb { E } | Y _ { i } - Y _ { i ^ { \prime } } | = | \theta _ { i } - \theta _ { i ^ { \prime } } | \mathbb { E } | Z | \leq 2 \sqrt { \mathbb { E } [ | \phi ( G ) | ^ { 2 } ] } \| \theta \| _ { \infty } \leq 2 \| \theta \| _ { \infty } \: .
$$

Now, since $F ^ { \prime }$ is Lipschitz, we have

$$
\operatorname* { s u p } _ { i , j } | \mathbb { E } [ F ^ { \prime } ( z _ { - i } \cdot \theta _ { - i } ) ] - \mathbb { E } [ F ^ { \prime } ( z _ { - j } \cdot \theta _ { - j } ) ] | \leq \operatorname { L i p } ( F ^ { \prime } ) \operatorname* { s u p } _ { i , i ^ { \prime } } W _ { 1 } ( \mu _ { i } , \mu _ { i ^ { \prime } } ) = O ( \| \theta \| _ { \infty } ) \: ,\tag{37}
$$

and therefore, denoting by $\begin{array} { r } { \upsilon ( \theta ) = \frac { 1 } { d } \sum _ { i } \mathbb { E } [ F ^ { \prime } ( z _ { - i } \cdot \theta _ { - i } ) ] } \end{array}$ , we have

$$
\mathbb { E } [ F ( z \cdot \theta ) z ] = \theta \upsilon ( \theta ) + \varepsilon \: , \: \mathsf { w i t h } \: | \varepsilon _ { i } | \leq C | \theta _ { i } | \| \theta \| _ { \infty } \: .\tag{38}
$$

It follows that

$$
P _ { \theta ^ { \perp } } \mathbb { E } [ F ( z \cdot \theta ) z ] = P _ { \theta ^ { \perp } } \varepsilon = \varepsilon - ( \varepsilon \cdot \theta ) \theta\tag{39}
$$

satisfies

$$
\| P _ { \theta ^ { \perp } } \mathbb { E } [ F ( z \cdot \theta ) z ] \| _ { \infty } \leq \tilde { C } \| \theta \| _ { \infty } ^ { 2 } \: .\tag{40}
$$

Now we repeat the argument for a term of the form $\mathbb { E } [ G ( z \cdot \theta , \tilde { z } \cdot \theta ^ { * } ) z ]$ for G of the form $G ( t _ { 1 } , t _ { 2 } ) =$ $\psi ^ { \prime } ( t _ { 1 } ) \psi ( t _ { 2 } )$ . Doing a second-order Taylor expansion leads to

$$
G ( z \cdot \theta , \tilde { z } \cdot \theta ^ { * } ) = G ( z _ { 1 } \theta _ { 1 } + z _ { - 1 } \cdot \theta _ { - 1 } , \tilde { z } _ { 1 } \theta _ { 1 } ^ { * } + \tilde { z } _ { - 1 } \cdot \theta _ { - 1 } ^ { * } )\tag{41}
$$

$$
= \psi ^ { \prime } ( z _ { - 1 } \cdot \theta _ { - 1 } ) \psi ( \tilde { z } _ { - 1 } \cdot \theta _ { - 1 } ^ { * } ) + \psi ^ { \prime \prime } ( z _ { - 1 } \cdot \theta _ { - 1 } ) \psi ( \tilde { z } _ { - 1 } \cdot \theta _ { - 1 } ^ { * } ) \theta _ { 1 } z _ { 1 } + \psi ^ { \prime } ( z _ { - 1 } \cdot \theta _ { - 1 } ) \psi ^ { \prime } ( \tilde { z } _ { - 1 } \cdot \theta _ { - 1 } ^ { * } ) \tilde { z } _ { 1 } \theta _ { 1 } ^ { * }\tag{42}
$$

$$
{ } + \frac { 1 } { 2 } [ z _ { 1 } \theta _ { 1 } \quad \tilde { z } _ { 1 } \theta _ { 1 } ^ { * } ] ^ { \top } \nabla ^ { 2 } G ( M ) [ z _ { 1 } \theta _ { 1 } \quad \tilde { z } _ { 1 } \theta _ { 1 } ^ { * } ] \quad ,\tag{43}
$$

and thus, for all $i \in [ d ]$ , denoting $\alpha = \mathbb { E } [ z _ { i } \tilde { z } _ { i } ]$ , and assuming that ∇G is Lipschitz, we have

$$
\mathbb { E } [ G ( z \cdot \theta , \tilde { z } \cdot \theta ^ { * } ) z _ { i } ] = \theta _ { i } \mathbb { E } [ \psi ^ { \prime \prime } ( z _ { - i } \cdot \theta _ { - i } ) \psi ( \tilde { z } _ { - i } \cdot \theta _ { - i } ^ { * } ) ] + \alpha \theta _ { i } ^ { * } \mathbb { E } [ \psi ^ { \prime } ( z _ { - i } \cdot \theta _ { - i } ) \psi ^ { \prime } ( \tilde { z } _ { - i } \cdot \theta _ { - i } ^ { * } ) ] + O ( \theta _ { i } ^ { 2 } + ( \theta _ { i } ^ { * } ) ^ { 2 } ) \; .\tag{44}
$$

Following our previous argument, we now consider for each $\theta , \theta ^ { * }$ and each $i   \in   [ d ]$ the bivariate distributions $\begin{aligned} { \widehat { \bar { \mu _ { i } } } = } & { { } \operatorname { L a w } ( \widetilde { \textstyle \sum _ { j \neq i } \theta _ { j } z _ { j } } , \textstyle \sum _ { j \neq i } \theta _ { j } ^ { * } \tilde { z } _ { j } ) } \\ \end{aligned}$ , where $( z _ { i } , \tilde { z } _ { i } )$ are drawn i.i.d. from ν¯. We now have

$$
\operatorname* { s u p } _ { i , i ^ { \prime } } W _ { 1 } ( \bar { \mu } _ { i } , \bar { \mu } _ { i ^ { \prime } } ) = O ( \| \theta \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } ) \: ,\tag{45}
$$

leading to

$$
\mathbb { E } [ G ( z \cdot \theta , \tilde { z } \cdot \theta ^ { * } ) z ] = \theta \upsilon _ { 1 } ( \theta , \theta ^ { * } ) + \alpha \theta ^ { * } \upsilon _ { 2 } ( \theta , \theta ^ { * } ) + \varepsilon \; ,\tag{46}
$$

$$
\begin{array} { r } { \mathrm { w i t h } \; | \varepsilon _ { i } | \leq ( C _ { 1 } | \theta _ { i } | + C _ { 2 } | \alpha | | \theta _ { i } ^ { * } | ) ( \| \theta \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } ) \; \mathrm { a n d } \; \upsilon _ { 2 } = O ( 1 ) . \; \mathrm { W e \; t h e n \; a r i v e \; a t } } \end{array}
$$

$$
\begin{array} { r } { P _ { \theta ^ { \perp } } \mathbb { E } [ G ( z \cdot \theta , \tilde { z } \cdot \theta ^ { * } ) z ] = \alpha \theta ^ { * } \upsilon _ { 2 } ( \theta , \theta ^ { * } ) - \chi \alpha \upsilon _ { 2 } \theta + \varepsilon - ( \varepsilon \cdot \theta ) \theta \; . } \end{array}\tag{47}
$$

Again, since $| \varepsilon \cdot \theta | = O ( \| \theta \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } )$ , we have

$$
\| \nabla _ { \theta } ^ { S } \mathcal { L } \| _ { \infty } \leq C _ { 1 } \rho \| \theta ^ { * } \| _ { \infty } + C _ { 2 } \rho \chi \| \theta \| _ { \infty } + O ( \| \theta \| _ { \infty } ^ { 2 } + \| \theta ^ { * } \| _ { \infty } ^ { 2 } ) \; ,
$$

proving the lemma.

(48)

## C.3 Weak Recovery

At the weak recovery, the total overlap $Z _ { t }$ is still below the incoherence scale. In this regime the crude $O ( \eta _ { t } )$ comparison error from Lemma $\mathbf { C } . 3$ is too large under spherical initialization. We instead track the third moment quantity $\omega _ { t } : = { \textstyle \sum _ { i = 1 } ^ { d } } \big ( | \theta _ { t , i } | + | \theta _ { i } ^ { * } | \big ) ^ { 3 }$ and show it is controlled, at population level, under the order $\frac { 1 + t } { \sqrt { d } }$

**Lemma C.5** (First-order comparison in the small-overlap regime). Assume the hypotheses of Lemma C.2 and the regularity needed for Corollary E.2. Define

$$
\omega ( \theta , \theta ^ { * } ) : = \sum _ { i = 1 } ^ { d } \bigl ( | \theta _ { i } | + | \theta _ { i } ^ { * } | \bigr ) ^ { 3 } .
$$

Let

$$
\dot { \rho } : = - \left\langle \nabla _ { \mathbb { S } , \beta } L ( \theta , \beta ) , \beta ^ { * } \right\rangle , \qquad \dot { \chi } : = - \left\langle \nabla _ { \mathbb { S } , \theta } L ( \theta , \beta ) , \theta ^ { * } \right\rangle ,
$$

and define $\dot { \rho } _ { G } , \dot { \chi } _ { G }$ analogously with $L _ { G } .$ . Then, uniformly on the small-overlap region $0 \leq \rho , \chi$ and $Z : = \rho + \chi \leq c _ { \mathrm { s m } }$

$$
\begin{aligned} { \left| \dot { \rho } - \dot { \rho } _ { G } \right| + \left| \dot { \chi } - \dot { \chi } _ { G } \right| \leq C \omega ( \theta , \theta ^ { * } ) , } \\ \end{aligned}\tag{49}
$$

where $C$ is independent of d.

Proof. Throughout, constants may change from line to line and depend only on the model and moment constants. Set

$$
U _ { i } : = x ^ { ( i ) } \cdot \beta , \qquad U _ { i } ^ { * } : = x ^ { ( i ) } \cdot \beta ^ { * } ,
$$

so that $( U _ { i } , U _ { i } ^ { * } ) _ { i = 1 } ^ { d }$ are iid centered Gaussian pairs with correlation $\rho .$ Let

$$
X _ { i } : = \phi ( U _ { i } ) , \qquad X _ { i } ^ { * } : = \phi ( U _ { i } ^ { * } ) ,
$$

and

$$
S : = \sum _ { i = 1 } ^ { d } \theta _ { i } X _ { i } , \qquad S ^ { * } : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } X _ { i } ^ { * } .
$$

Let $( \Gamma _ { i } , \Gamma _ { i } ^ { * } ) _ { i = 1 } ^ { d }$ be iid centered Gaussian pairs with the same block covariance as $( X _ { i } , X _ { i } ^ { * } )$

$$
\begin{aligned} { \mathbb { E } [ \Gamma _ { i } ^ { 2 } ] = \mathbb { E } [ ( \Gamma _ { i } ^ { * } ) ^ { 2 } ] = 1 , \qquad \mathbb { E } [ \Gamma _ { i } \Gamma _ { i } ^ { * } ] = \kappa ( \rho ) , } \\ \end{aligned}
$$

and write

$$
S _ { G } : = \sum _ { i = 1 } ^ { d } \theta _ { i } \Gamma _ { i } , \qquad S _ { G } ^ { * } : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \Gamma _ { i } ^ { * } .
$$

We prove the two block comparisons separately.

**The** θ**-block.** Let

$$
w : = P _ { \theta ^ { \perp } } \theta ^ { * } = \theta ^ { * } - \chi \theta .
$$

Since $w \in T _ { \theta } \mathbb { S } ^ { d - 1 }$ ,

$$
\left\langle \nabla _ { \mathbb { S } , \theta } ( L - L _ { G } ) ( \theta , \beta ) , \theta ^ { * } \right\rangle = \left\langle \nabla _ { \theta } ( L - L _ { G } ) ( \theta , \beta ) , w \right\rangle .
$$

Thus the θ-comparison is the difference between the true and Gaussian expectations of a function of the form

$$
h ( x , x ^ { * } ) = 2 \big ( \psi ( x \cdot \theta ) - \psi ( x ^ { * } \cdot \theta ^ { * } ) \big ) \psi ^ { \prime } ( x \cdot \theta ) \: ( x \cdot w ) .
$$

Apply Corollary E.2 to h. For a fixed block j, every third partial derivative $\partial _ { s } ^ { a } \partial _ { t } ^ { b } h , a + b = 3$ , is a finite sum of terms of the following two types:

$$
C | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b }   | \ell _ { 2 } | , \qquad a + b = 3 ,
$$

and

$$
C | w _ { j } | \thinspace | \theta _ { j } | ^ { a ^ { \prime } } | \theta _ { j } ^ { * } | ^ { b ^ { \prime } } , \qquad a ^ { \prime } + b ^ { \prime } = 2 ,
$$

where $\ell _ { 2 }$ denotes the linear form w · W evaluated at the corresponding Lindeberg hybrid vector. Since $\| w \| _ { 2 } \leq 1$ , the moment assumptions imply

$$
\mathbb { E } | \ell _ { 2 } | \leq C .
$$

Therefore

$$
| \langle \nabla _ { \mathbb { S } , \theta } ( L - L _ { G } ) ( \theta , \beta ) , \theta ^ { * } \rangle | \leq C \sum _ { j = 1 } ^ { d } \sum _ { a + b = 3 } | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } + C \sum _ { j = 1 } ^ { d } | w _ { j } | \sum _ { a ^ { \prime } + b ^ { \prime } = 2 } | \theta _ { j } | ^ { a ^ { \prime } } | \theta _ { j } ^ { * } | ^ { b ^ { \prime } } .
$$

Now

$$
| w _ { j } | = | \theta _ { j } ^ { * } - \chi \theta _ { j } | \leq | \theta _ { j } ^ { * } | + | \theta _ { j } | ,
$$

because $| \chi | \leq 1$ . Hence, for every $j ,$

$$
\sum _ { a + b = 3 } | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } \leq C \big ( | \theta _ { j } | + | \theta _ { j } ^ { * } | \big ) ^ { 3 } ,
$$

and

$$
| w _ { j } | \sum _ { a ^ { \prime } + b ^ { \prime } = 2 } | \theta _ { j } | ^ { a ^ { \prime } } | \theta _ { j } ^ { * } | ^ { b ^ { \prime } } \leq C \big ( | \theta _ { j } | + | \theta _ { j } ^ { * } | \big ) ^ { 3 } .
$$

Summing over $j ,$ we obtain

$$
| \langle \nabla _ { \mathbb { S } , \theta } ( L - L _ { G } ) ( \theta , \beta ) , \theta ^ { * } \rangle | \leq C \omega ( \theta , \theta ^ { * } ) .
$$

Equivalently,

$$
\begin{array} { r } { | \dot { \chi } - \dot { \chi } _ { G } | \leq C \omega ( \theta , \theta ^ { * } ) . } \end{array}
$$

**The** β**-block.** Let

$$
b : = P _ { \beta ^ { \perp } } \beta ^ { * } = \beta ^ { * } - \rho \beta .
$$

Then

$$
\left\langle \nabla _ { \mathbb { S } , \beta } L ( \theta , \beta ) , \beta ^ { * } \right\rangle = \left\langle \nabla _ { \beta } L ( \theta , \beta ) , b \right\rangle .
$$

As in the proof of Lemma C.2, Gaussian integration by parts in the b-direction gives the exact formula

$$
- \left\langle \nabla _ { \mathbb { S } , \beta } L ( \theta , \beta ) , \beta ^ { * } \right\rangle = 2 ( 1 - \rho ^ { 2 } ) \sum _ { i = 1 } ^ { d } \theta _ { i } \theta _ { i } ^ { * } \mathbb { E } [ \psi ^ { \prime } ( S ) \psi ^ { \prime } ( S ^ { * } ) \phi ^ { \prime } ( U _ { i } ) \phi ^ { \prime } ( U _ { i } ^ { * } ) ] \thinspace .
$$

Set

$$
F ( s , t ) : = \psi ^ { \prime } ( s ) \psi ^ { \prime } ( t ) , \qquad q _ { i } : = \phi ^ { \prime } ( U _ { i } ) \phi ^ { \prime } ( U _ { i } ^ { * } ) , \qquad c _ { i } : = \theta _ { i } \theta _ { i } ^ { * } .
$$

We compare

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ]
$$

with its Gaussian analogue.

Let

$$
S _ { - i } : = S - \theta _ { i } X _ { i } , \qquad S _ { - i } ^ { * } : = S ^ { * } - \theta _ { i } ^ { * } X _ { i } ^ { * } .
$$

Since $( S _ { - i } , S _ { - i } ^ { * } )$ is independent of $( U _ { i } , U _ { i } ^ { * } )$ ,

$$
\mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) q _ { i } ] = \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) ] \mathbb { E } [ q _ { i } ] .
$$

By the Hermite identity,

$$
\mathbb { E } [ q _ { i } ] = \mathbb { E } [ \phi ^ { \prime } ( U _ { i } ) \phi ^ { \prime } ( U _ { i } ^ { * } ) ] = \kappa ^ { \prime } ( \rho ) .
$$

Moreover, by the Lipschitz bound on $F$ and the moment assumptions,

$$
\big | \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] - \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) q _ { i } ] \big | \leq C ( | \theta _ { i } | + | \theta _ { i } ^ { * } | ) .
$$

Multiplying by $| c _ { i } | = | \theta _ { i } \theta _ { i } ^ { * } |$ and summing yields

$$
\sum _ { i } | c _ { i } | ( | \theta _ { i } | + | \theta _ { i } ^ { * } | ) = \sum _ { i } | \theta _ { i } \theta _ { i } ^ { * } | ( | \theta _ { i } | + | \theta _ { i } ^ { * } | ) \leq C \omega ( \theta , \theta ^ { * } ) .
$$

Hence

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] = \kappa ^ { \prime } ( \rho ) \sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) ] + O ( \omega ) .
$$

The same leave-one-out argument gives

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S _ { - i } , S _ { - i } ^ { * } ) ] = \left( \sum _ { i = 1 } ^ { d } c _ { i } \right) \mathbb { E } [ F ( S , S ^ { * } ) ] + O ( \omega ) .
$$

Since

$$
\sum _ { i = 1 } ^ { d } c _ { i } = \theta \cdot \theta ^ { * } = \chi ,
$$

we obtain

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] = \kappa ^ { \prime } ( \rho ) \chi \mathop { \mathbb { E } } [ F ( S , S ^ { * } ) ] + O ( \omega ) .
$$

It remains to replace (S, S∗) by $( S _ { G } , S _ { G } ^ { * } )$ . Applying Corollary E.2 to

$$
h ( x , x ^ { * } ) = F ( x \cdot \theta , x ^ { * } \cdot \theta ^ { * } )
$$

gives

$$
| \mathbb { E } [ F ( S , S ^ { * } ) ] - \mathbb { E } [ F ( S _ { G } , S _ { G } ^ { * } ) ] | \leq C \sum _ { j = 1 } ^ { d } \sum _ { a + b = 3 } | \theta _ { j } | ^ { a } | \theta _ { j } ^ { * } | ^ { b } \leq C \omega ( \theta , \theta ^ { * } ) .
$$

Since $\kappa ^ { \prime } ( \rho )$ and $\chi$ are bounded, we conclude

$$
\sum _ { i = 1 } ^ { d } c _ { i } \mathbb { E } [ F ( S , S ^ { * } ) q _ { i } ] = \kappa ^ { \prime } ( \rho ) \chi \mathop { \mathbb { E } } [ F ( S _ { G } , S _ { G } ^ { * } ) ] + O ( \omega ) .
$$

In the Gaussian equivalent model, Price’s identity gives

$$
- \left\langle \nabla _ { \mathbb { S } , \beta } L _ { G } ( \theta , \beta ) , \beta ^ { * } \right\rangle = 2 ( 1 - \rho ^ { 2 } ) \kappa ^ { \prime } ( \rho ) \chi \mathbb { E } [ F ( S _ { G } , S _ { G } ^ { * } ) ] .
$$

Comparing the last two displays and using $0 \leq 1 - \rho ^ { 2 } \leq 1$ , we get

$$
| \langle \nabla _ { \mathbb { S } , \beta } ( L - L _ { G } ) ( \theta , \beta ) , \beta ^ { * } \rangle | \leq C \omega ( \theta , \theta ^ { * } ) .
$$

Equivalently,

$$
| \dot { \rho } - \dot { \rho } _ { G } | \leq C \omega ( \theta , \theta ^ { * } ) .
$$

Combining the θ- and β-block estimates proves

$$
\begin{aligned} { | \dot { \rho } - \dot { \rho } _ { G } | + | \dot { \chi } - \dot { \chi } _ { G } | \leq C \omega ( \theta , \theta ^ { * } ) . } \\ \end{aligned}
$$

**Lemma C.6** (Small-overlap drift estimates). Under the assumptions of Lemma C.2, with the same definition $o f   \omega ( \theta , \theta ^ { * } )$ in C.5. There exist constants $c _ { \mathrm { s m } } , a , b , C   >   0 ,$ , independent of $d ,$ such that whenever $\rho , \chi \geq 0$ $Z : = \rho + \chi \leq c _ { \mathrm { s m } } ,$ , the population overlap drifts satisfy

$$
\begin{array} { r } { \dot { \rho } \geq a \chi - b \omega ( \theta , \theta ^ { * } ) , \qquad \dot { \chi } \geq a \rho - b \omega ( \theta , \theta ^ { * } ) . } \end{array}\tag{50}
$$

Moreover, with $\widetilde { C } : = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } > 0$ , one has the refined two-sided expansion

$$
\dot { \rho } = \widetilde { C } \thinspace \chi ( 1 - \rho ^ { 2 } ) + R _ { \rho } ^ { } , \qquad \dot { \chi } = \widetilde { C } \thinspace \rho ( 1 - \chi ^ { 2 } ) + R _ { \chi } ^ { } ,\tag{51}
$$

where $| R _ { \rho } | + | R _ { \chi } | \leq C \big ( Z ^ { 2 } + \omega ( \theta , \theta ^ { * } ) \big )$ . Consequently, for $D : = \rho - \chi ,$

$$
\dot { D } = - \widetilde { C } ( 1 + \rho \chi ) D + R _ { D } , \qquad | R _ { D } | \leq C \big ( Z ^ { 2 } + \omega ( \theta , \theta ^ { * } ) \big ) .\tag{52}
$$

Proof. Let $L _ { G }$ denote the Gaussian-equivalent population loss. As in the proof of Lemma C.3, the Gaussian overlap drifts are

$$
\dot { \rho } _ { G } = 2 \chi \: \kappa ^ { \prime } ( \rho ) A ( q ) ( 1 - \rho ^ { 2 } ) , \qquad \dot { \chi } _ { G } = 2 \kappa ( \rho ) A ( q ) ( 1 - \chi ^ { 2 } ) ,
$$

where

$$
q : = \kappa ( \rho ) \chi , \qquad A ( q ) : = \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } q ^ { k - 1 } , \qquad \kappa ( \rho ) : = \sum _ { \ell \geq 1 } a _ { \ell } ^ { 2 } \rho ^ { \ell } .
$$

Since $a _ { 1 } \neq 0$ and $\alpha _ { 1 } \neq 0 ,$

$$
\kappa ^ { \prime } ( 0 ) = a _ { 1 } ^ { 2 } > 0 , \qquad A ( 0 ) = \alpha _ { 1 } ^ { 2 } > 0 .
$$

First we prove the cooperative lower bounds. On the positive-overlap region $\rho , \chi \geq 0$ , all terms in the Gaussian drift formulas are nonnegative. Keeping only the leading terms gives

$$
\dot { \rho } _ { G } \geq 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \mathop { \chi } ( 1 - \rho ^ { 2 } ) , \qquad \dot { \chi } _ { G } \geq 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \mathop { \rho } ( 1 - \chi ^ { 2 } ) .
$$

Choose $c _ { \mathrm { s m } } > 0$ sufficiently small so that $Z \leq c _ { \mathrm { s m } }$ implies $\rho , \chi \leq c _ { \mathrm { s m } }$ and hence

$$
1 - \rho ^ { 2 } \geq \frac { 1 } { 2 } , \qquad 1 - \chi ^ { 2 } \geq \frac { 1 } { 2 } .
$$

Therefore

$$
\dot { \rho } _ { G } \geq c _ { 0 } \chi , \qquad \dot { \chi } _ { G } \geq c _ { 0 } \rho
$$

for $c _ { 0 } : = \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } > 0 .$

It remains to transfer these estimates from $L _ { G }$ to the true population loss. By Lemma C.5,

$$
| \dot { \rho } - \dot { \rho } _ { G } | + | \dot { \chi } - \dot { \chi } _ { G } | \leq C \omega ( \theta , \theta ^ { * } ) .
$$

Hence, after setting $a : = c _ { 0 } / 2$ and increasing b,

$$
\dot { \rho } \geq a \chi - b \omega ( \theta , \theta ^ { * } ) , \qquad \dot { \chi } \geq a \rho - b \omega ( \theta , \theta ^ { * } ) ,
$$

which proves (50).

We now prove the two-sided expansion. Since $Z \leq c _ { \mathrm { s m } }$ , we have

$$
| \rho | + | \chi | \leq c _ { \mathrm { s m } } .
$$

Taylor expanding $\kappa , \kappa ^ { \prime } ,$ , and A near the origin gives

$$
\kappa ( \rho ) = a _ { 1 } ^ { 2 } \rho + O ( \rho ^ { 2 } ) , \qquad \kappa ^ { \prime } ( \rho ) = a _ { 1 } ^ { 2 } + O ( | \rho | ) ,
$$

and since

$$
q = \kappa ( \rho ) \chi = O ( Z ^ { 2 } ) ,
$$

also

$$
A ( q ) = \alpha _ { 1 } ^ { 2 } + O ( Z ^ { 2 } ) .
$$

Substituting these expansions into the exact Gaussian drift formulas yields

$$
\dot { \rho } _ { G } = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 }   \chi ( 1 - \rho ^ { 2 } ) + O ( Z ^ { 2 } ) ,
$$

and

$$
\dot { \chi } _ { G } = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \thinspace \rho ( 1 - \chi ^ { 2 } ) + O ( Z ^ { 2 } ) .
$$

Indeed, in the first formula the error from $\kappa ^ { \prime } ( \rho )   -   a _ { 1 } ^ { 2 } \mathrm { ~ i s ~ } O ( | \rho | | \chi | )   =   { \cal O } ( Z ^ { 2 } )$ , while the error from $A ( q ) \mathrm { ~ - ~ } \alpha _ { 1 } ^ { 2 }$ is $O ( | \chi | Z ^ { 2 } )   =   O ( Z ^ { 3 } )$ . In the second formula, the error from $\kappa ( \rho ) \mathrm { ~ - ~ } a _ { 1 } ^ { 2 } \rho$ is $O ( \rho ^ { 2 } ) \stackrel { ( 1 ) } { = O ( Z ^ { 2 } ) }$ , and the error from $\dot { A } ( q ) - \alpha _ { 1 } ^ { 2 } \; \mathrm { i s } \; O ( | \rho | Z ^ { 2 } ) = O ( \dot { Z } ^ { 3 } )$

Thus, with $\widetilde { C } : = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 }$ , we have

$$
\dot { \rho } _ { G } = \widetilde { C } \thinspace \chi ( 1 - \rho ^ { 2 } ) + O ( Z ^ { 2 } ) , \qquad \dot { \chi } _ { G } = \widetilde { C } \thinspace \rho ( 1 - \chi ^ { 2 } ) + O ( Z ^ { 2 } ) .
$$

Using again the refined comparison estimate

$$
\begin{aligned} { \left| \dot { \rho } - \dot { \rho } _ { G } \right| + \left| \dot { \chi } - \dot { \chi } _ { G } \right| \leq C \omega ( \theta , \theta ^ { * } ) , } \\ \end{aligned}
$$

we obtain

$$
\dot { \rho } = \widetilde { C } \thinspace \chi ( 1 - \rho ^ { 2 } ) + R _ { \rho } , \qquad \dot { \chi } = \widetilde { C } \thinspace \rho ( 1 - \chi ^ { 2 } ) + R _ { \chi } ,
$$

with $| R _ { \rho } | + | R _ { \chi } | \leq C \big ( Z ^ { 2 } + \omega ( \theta , \theta ^ { * } ) \big )$ . This proves (51).

Finally, subtract the two expansions. Since

$$
\chi ( 1 - \rho ^ { 2 } ) - \rho ( 1 - \chi ^ { 2 } ) = \chi - \rho - \rho ^ { 2 } \chi + \rho \chi ^ { 2 } = - ( \rho - \chi ) - \rho \chi ( \rho - \chi ) = - ( 1 + \rho \chi ) D ,
$$

we get

$$
\dot { D } = - \widetilde { C } ( 1 + \rho \chi ) D + R _ { D } ,
$$

where

$$
| R _ { D } | \leq | R _ { \rho } | + | R _ { \chi } | \leq C \big ( Z ^ { 2 } + \omega ( \theta , \theta ^ { * } ) \big ) .
$$

This proves (52).

**Lemma C.7** (Third-moment control at population level). Let $\begin{array} { r } { \Omega _ { t } : = \| \theta _ { t } \| _ { 3 } ^ { 3 } = \sum _ { i = 1 } ^ { d } | \theta _ { t , i } | ^ { 3 } } \end{array}$ $\omega _ { t } : =$ $\textstyle \sum _ { i = 1 } ^ { d } \bigl ( | \theta _ { t , i } | + | \theta _ { i } ^ { * } | \bigr ) ^ { 3 }$ . Work on the initialization event of Lemma $C . I .$ Then, on the positive-overlap region $\rho _ { t } , \chi _ { t } \geq 0 ,$ with $Z _ { t } : = \rho _ { t } + \chi _ { t }$ , the population flow satisfies

$$
\dot { \Omega } _ { t } \leq C \left( Z _ { t } \| \theta ^ { * } \| _ { \infty } + Z _ { t } ^ { 2 } \eta _ { t } + \eta _ { t } ^ { 2 } \right) .\tag{53}
$$

Consequently, suppose that on an interval $0 \leq t \leq T$ , with $T \leq C _ { T }$ log d, one has

$$
Z _ { t } ^ { 2 } \leq A \eta _ { t } , \qquad \eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t } { \sqrt { d } } .
$$

Then, for all sufficiently large d,

$$
\Omega _ { t } \leq C _ { \Omega } \frac { 1 + t } { \sqrt { d } } , \quad \omega _ { t } \leq C _ { \omega } \frac { 1 + t } { \sqrt { d } } , \quad 0 \leq t \leq T .\tag{54}
$$

The constants $C _ { \Omega } , C _ { \omega }$ may depend on $K , A , C _ { \eta } , C _ { T } ,$ , but not on d.

Proof. The population θ-flow is

$$
\dot { \theta } _ { t } = - \nabla _ { \mathbb { S } , \theta } L ( \theta _ { t } , \beta _ { t } ) .
$$

Let

Since $x \mapsto | x | ^ { 3 }$ is $C ^ { 1 }$ , we have

$$
v _ { t } = ( | \theta _ { t , i } | \theta _ { t , i } ) _ { i = 1 } ^ { d } .
$$

$$
\frac { d } { d t } \Omega _ { t } = 3 \sum _ { i } | \theta _ { t , i } | \theta _ { t , i } \dot { \theta } _ { t , i } = - 3 \langle v _ { t } , \nabla _ { \mathbb { S } , \theta } L ( \theta _ { t } , \beta _ { t } ) \rangle .
$$

Moreover,

$$
\| v _ { t } \| _ { 1 } = \sum _ { i } | \theta _ { t , i } | ^ { 2 } = 1 .
$$

Hence

$$
\dot { \Omega } _ { t } \leq 3 \| \nabla _ { \mathbb { S } , \theta } L ( \theta _ { t } , \beta _ { t } ) \| _ { \infty } .
$$

By Lemma C.4, more precisely by (48), we have

$$
\| \nabla _ { \mathbb { S } , \theta } L ( \theta _ { t } , \beta _ { t } ) \| _ { \infty } \leq C _ { 1 } | \rho _ { t } | \| \theta ^ { * } \| _ { \infty } + C _ { 2 } | \rho _ { t } \chi _ { t } | \| \theta _ { t } \| _ { \infty } + C _ { 3 } \eta _ { t } ^ { 2 } .
$$

On the positive-overlap region, $\rho _ { t } , \chi _ { t } \geq 0$ , and hence

$$
| \rho _ { t } | \leq Z _ { t } , \qquad | \rho _ { t } \chi _ { t } | \leq Z _ { t } ^ { 2 } , \qquad \| \theta _ { t } \| _ { \infty } \leq \eta _ { t } .
$$

Therefore

$$
\dot { \Omega } _ { t } \leq C \left( Z _ { t } \| \theta ^ { * } \| _ { \infty } + Z _ { t } ^ { 2 } \eta _ { t } + \eta _ { t } ^ { 2 } \right) ,
$$

which proves (53).

Now with the conditions

$$
Z _ { t } ^ { 2 } \leq A \eta _ { t } , \qquad \eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t } { \sqrt { d } } , \qquad 0 \leq t \leq T \leq C _ { T } \operatorname { l o g } d .
$$

Then

$$
Z _ { t } \| \theta ^ { * } \| _ { \infty } \leq \sqrt { A \eta _ { t } } \thinspace C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } .
$$

Using the envelope for $\eta _ { t }$ ,

$$
Z _ { t } \| \theta ^ { * } \| _ { \infty } \leq C \sqrt { \frac { \sqrt { \operatorname { l o g } d } + 1 + t } { \sqrt { d } } } \sqrt { \frac { \operatorname { l o g } d } { d } } .
$$

Since $t \leq C _ { T } \log d ,$ the right-hand side is bounded by

$$
C { \frac { \log d } { d ^ { 3 / 4 } } } \leq { \frac { C } { \sqrt { d } } }
$$

for all sufficiently large d. Also,

$$
Z _ { t } ^ { 2 } \eta _ { t } \leq A \eta _ { t } ^ { 2 } .
$$

Therefore, throughout the Phase-I interval,

$$
\dot { \Omega } _ { t } \leq \frac { C } { \sqrt { d } } + C \eta _ { t } ^ { 2 } .
$$

Integrating from 0 to $t \leq T$ , we get

$$
\Omega _ { t } \leq \Omega _ { 0 } + \frac { C t } { \sqrt { d } } + C \int _ { 0 } ^ { t } \eta _ { s } ^ { 2 } \mathop { } \mathopen { } d s .
$$

By Lemma C.1,

$$
\Omega _ { 0 } = \| \theta _ { 0 } \| _ { 3 } ^ { 3 } \leq C _ { K } d ^ { - 1 / 2 } .
$$

Moreover,

$$
\int _ { 0 } ^ { t } \eta _ { s } ^ { 2 }   d s \leq \frac { C } { d } \int _ { 0 } ^ { t } ( \sqrt { \operatorname { l o g } d } + 1 + s ) ^ { 2 }   d s .
$$

For $t \leq C _ { T }$ log d,

$$
\int _ { 0 } ^ { t } ( \sqrt { \operatorname { l o g } d } + 1 + s ) ^ { 2 } \mathop { } \mathopen { } d s \le C ( \operatorname { l o g } d ) ^ { 3 } .
$$

Thus

$$
\int _ { 0 } ^ { t } \eta _ { s } ^ { 2 } \mathop { } \mathopen { } d s \le \frac { C ( \operatorname { l o g } d ) ^ { 3 } } { d } = o ( d ^ { - 1 / 2 } ) .
$$

Hence

$$
\Omega _ { t } \leq C _ { \Omega } \frac { 1 + t } { \sqrt { d } } , \qquad 0 \leq t \leq T .
$$

Finally, by the elementary inequality

$$
( a + b ) ^ { 3 } \leq 4 a ^ { 3 } + 4 b ^ { 3 } \qquad ( a , b \geq 0 ) ,
$$

we have

$$
\omega _ { t } = \sum _ { i } \bigl ( | \theta _ { t , i } | + | \theta _ { i } ^ { * } | \bigr ) ^ { 3 } \leq 4 \| \theta _ { t } \| _ { 3 } ^ { 3 } + 4 \| \theta ^ { * } \| _ { 3 } ^ { 3 } .
$$

Using the bound on $\Omega _ { t }$ and the initialization event

$$
\begin{array} { r } { \| \theta ^ { * } \| _ { 3 } ^ { 3 } \leq C _ { K } d ^ { - 1 / 2 } , } \end{array}
$$

we obtain

$$
\omega _ { t } \leq C _ { \omega } \frac { 1 + t } { \sqrt { d } } .
$$

This proves (54).

**Lemma C.8** (Escape from mediocrity at population level). Assume Lemmas C.4, C.6, and C.7. Work on the random-spherical delocalization event of Lemma C.1, namely

$$
\| \theta _ { 0 } \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } , \qquad \| \theta _ { 0 } \| _ { 3 } ^ { 3 } + \| \theta ^ { * } \| _ { 3 } ^ { 3 } \leq C _ { K } d ^ { - 1 / 2 } ,
$$

and the favorable initialization event defined in (A4). Then there exist constants $c _ { \mathrm { e s c } } , C _ { \mathrm { e s c } }   >   0$ independent of d, such that for all sufficiently large d, there is a time

$$
t _ { \mathrm { e s c } } \leq C _ { \mathrm { e s c } } \log d\tag{55}
$$

with

$$
\operatorname* { m i n } \{ \rho _ { t _ { \operatorname { e s c } } } , \chi _ { t _ { \operatorname { e s c } } } \} \geq c _ { \operatorname { e s c } } .\tag{56}
$$

Moreover, throughout the escape window,

$$
\eta _ { t } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } = o _ { d } ( 1 ) .\tag{57}
$$

Proof. Fix a large constant $C _ { T } > 0$ , to be chosen below, and set

$$
T : = C _ { T } \log d .
$$

Let $A > 0$ be a fixed large constant and define the stopping times

$$
\tau _ { A } : = \operatorname* { i n f } \{ t : Z _ { t } ^ { 2 } \geq A \eta _ { t } \} ,
$$

$$
\tau _ { B } : = \operatorname* { i n f } \{ t : \rho _ { t } \geq 1 / 2 \; { \operatorname { o r } } \; \chi _ { t } \geq 1 / 2 \} ,
$$

$$
\tau _ { + } : = \operatorname* { i n f } \{ t : \rho _ { t } < 0 \; { \operatorname { o r } } \; \chi _ { t } < 0 \} .
$$

We first work on Phase I, defined as when $t \in [ 0 , \sigma ]$ where $\sigma : = \tau _ { A } \wedge \tau _ { B } \wedge \tau _ { + } \wedge T .$

**Step 1: Incoherence Control in Phase I** We begin with the Phase-I control of $\eta _ { t } . \; \mathbf { B } \mathbf { y }$ Lemma C.4, on the positive-overlap region,

$$
\dot { \eta } _ { t } \leq C Z _ { t } \| \theta ^ { * } \| _ { \infty } + C Z _ { t } ^ { 2 } \eta _ { t } + C \eta _ { t } ^ { 2 } .
$$

For $t < \tau _ { A }$ , we have $Z _ { t } ^ { 2 } < A \eta _ { t }$ . Therefore

$$
Z _ { t } \| \theta ^ { * } \| _ { \infty } \leq \sqrt { A \eta _ { t } } \: \| \theta ^ { * } \| _ { \infty } .
$$

Define

$$
H _ { I } ( t ) : = K _ { I } \frac { \sqrt { \operatorname { l o g } d } + 1 + t } { \sqrt { d } } ,
$$

where $K _ { I }$ is a large constant. We claim that

$$
\eta _ { t } \leq H _ { I } ( t ) \qquad ( 0 \leq t \leq \sigma ) .
$$

Indeed, at initialization,

$$
\eta _ { 0 } = \| \theta _ { 0 } \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } \leq \frac { 1 } { 2 } H _ { I } ( 0 ) .
$$

after choosing $K _ { I }$ large. Suppose the estimate holds up to a first violation time. Since $t \leq T =$ $C _ { T }$ log d, the bootstrap bound gives

$$
\eta _ { t } \leq H _ { I } ( t ) \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

Thus

$$
Z _ { t } \| \theta ^ { * } \| _ { \infty } \leq \sqrt { A H _ { I } ( t ) } \thinspace C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } \leq C \frac { \operatorname { l o g } d } { d ^ { 3 / 4 } } \leq \frac { C } { \sqrt { d } }
$$

for all sufficiently large d. Also,

$$
Z _ { t } ^ { 2 } \eta _ { t } \leq A \eta _ { t } ^ { 2 } .
$$

Consequently, up to the first violation time,

$$
\dot { \eta } _ { t } \leq \frac { C } { \sqrt { d } } + C \eta _ { t } ^ { 2 } .
$$

Integrating,

$$
\eta _ { t } \leq \eta _ { 0 } + \frac { C t } { \sqrt { d } } + C \int _ { 0 } ^ { t } \eta _ { s } ^ { 2 } \mathop { } \mathopen { } d s .
$$

Under the bootstrap $\eta _ { s } \leq H _ { I } ( s )$

$$
\int _ { 0 } ^ { t } \eta _ { s } ^ { 2 } \mathop { } \mathopen { } d s \le \frac { C } { d } \int _ { 0 } ^ { C _ { T } \operatorname { l o g } d } ( \sqrt { \operatorname { l o g } d } + 1 + s ) ^ { 2 } \mathop { } \mathopen { } d s \le \frac { C ( \operatorname { l o g } d ) ^ { 3 } } { d } = o \bigg ( \frac { \sqrt { \operatorname { l o g } d } + 1 + t } { \sqrt { d } } \bigg ) \mathop { } .
$$

Choosing $K _ { I }$ large gives

$$
\eta _ { t } \leq \frac { 1 } { 2 } H _ { I } ( t )
$$

at the putative first violation, a contradiction. Hence for $0 \leq t \leq \sigma$

$$
\eta _ { t } \leq H _ { I } ( t ) .
$$

So by Lemma C.7, we have for $0 \leq t \leq \sigma ,$

$$
\Omega _ { t } : = \| \theta _ { t } \| _ { 3 } ^ { 3 } \leq C _ { \Omega } \frac { 1 + t } { \sqrt { d } } ,
$$

and

$$
\omega _ { t } \leq C _ { \omega } \frac { 1 + t } { \sqrt { d } } .
$$

**Step 2: Phase I Positivity, Exponential Pull-** $\mathbf { \cdot U } \mathbf { p } ,$ and Balancing. We next prove positivity and exponential pull-up in Phase I. On $t < \sigma .$ , we have

$$
0 \leq \rho _ { t } , \chi _ { t } \leq 1 / 2 .
$$

By Lemma C.6, since $0 \leq \rho _ { t } , \chi _ { t } \leq 1 / 2$ on the stopped Phase-I interval and d is large, after decreasing $a > 0$ and increasing $b > 0 ,$

$$
\dot { \rho } _ { t } \geq a \chi _ { t } - b \omega _ { t } , \qquad \dot { \chi } _ { t } \geq a \rho _ { t } - b \omega _ { t } .
$$

Let

$$
u _ { t } : = ( \rho _ { t } , \chi _ { t } ) ^ { \top } , \qquad J : = \left( \begin{matrix} { 0 } & { 1 } \\ { 1 } & { 0 } \\ \end{matrix} \right) , \qquad \mathbf { 1 } : = ( 1 , 1 ) ^ { \top } .
$$

Then, componentwise,

$$
\dot { u } _ { t } \geq a J u _ { t } - b \omega _ { t } \mathbf { 1 } .
$$

Since $e ^ { a J r }$ has nonnegative entries and

$$
e ^ { a J r } { \bf 1 } = e ^ { a r } { \bf 1 } ,
$$

variation of constants gives, for $0 \leq t \leq \sigma$

$$
u _ { t } \geq e ^ { a J t } u _ { 0 } - b \int _ { 0 } ^ { t } e ^ { a J ( t - s ) } \omega _ { s } \mathbf { 1 } \: d s .
$$

Using $\rho _ { 0 } , \chi _ { 0 } \geq z _ { \operatorname * { i n i t } } d ^ { - 1 / 2 }$ , from (A4), we get componentwise

$$
e ^ { a J t } u _ { 0 } \geq e ^ { a t } \frac { z _ { \operatorname* { i n i t } } } { \sqrt { d } } \mathbf { 1 } .
$$

Also,

$$
b \int _ { 0 } ^ { t } e ^ { a J ( t - s ) } \omega _ { s } \mathbf { 1 } \mathop { } \mathopen { } d s = b e ^ { a t } \left( \int _ { 0 } ^ { t } e ^ { - a s } \omega _ { s } \mathop { } \mathopen { } d s \right) \mathbf { 1 } .
$$

Since

$$
\omega _ { s } \leq C _ { \omega } \frac { 1 + s } { \sqrt { d } } ,
$$

we have

$$
\int _ { 0 } ^ { \infty } e ^ { - a s } \omega _ { s } \mathop { } \mathopen { } d s \le \frac { C } { \sqrt { d } } .
$$

Let

$$
M _ { \omega } : = b C _ { \omega } \int _ { 0 } ^ { \infty } e ^ { - a s } ( 1 + s ) \mathop { } \mathopen { } d s .
$$

By choosing $z _ { \mathrm { i n i t } } > 2 M _ { \omega } ,$ we obtain

$$
\rho _ { t } , \chi _ { t } \geq e ^ { a t } \frac { z _ { \operatorname { i n i t } } - M _ { \omega } } { \sqrt { d } } \geq \frac { c _ { - } } { \sqrt { d } } e ^ { a t } \qquad ( 0 \leq t \leq \sigma ) ,
$$

for some $c _ { - } > 0$ . In particular,

$$
Z _ { t } \geq \frac { 2 c _ { - } } { \sqrt { d } } e ^ { a t } \qquad ( 0 \leq t \leq \sigma ) ,
$$

and $\tau _ { + }$ cannot be the first stopping time.

Choose

$$
t _ { 0 } : = C _ { 0 } \log d
$$

with $C _ { 0 } > 0$ sufficiently large, and then choose $C _ { T } > C _ { 0 }$ . Here we show that

$$
\sigma \leq t _ { 0 } .\tag{58}
$$

Suppose instead that $\sigma > t _ { 0 }$ . Then $t _ { 0 } < \tau _ { A } ,$ , so

$$
Z _ { t _ { 0 } } ^ { 2 } < A \eta _ { t _ { 0 } } .
$$

But the lower bound above gives

$$
Z _ { t _ { 0 } } ^ { 2 } \geq \frac { c } { d } e ^ { 2 a t _ { 0 } } = c   d ^ { 2 a C _ { 0 } - 1 } ,
$$

whereas the Phase-I η-bound gives

$$
A \eta _ { t _ { 0 } } \leq C \frac { \sqrt { \operatorname { l o g } d } + 1 + t _ { 0 } } { \sqrt { d } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

For $C _ { 0 }$ sufficiently large, this is impossible for large d. Hence (58) holds.

Since $t _ { 0 } < T$ and $\tau _ { + }$ cannot occur first, the first stopping time is either $\tau _ { A }$ or $\tau _ { B }$ . We claim it must be $\tau _ { A }$ . If $\sigma = \tau _ { B } \leq \tau _ { A }$ , then by continuity and the definition of $\tau _ { B }$

$$
Z _ { \tau _ { B } } \geq \frac { 1 } { 2 } .
$$

On the other hand, since $\tau _ { B } \leq \tau _ { A }$

$$
Z _ { \tau _ { B } } ^ { 2 } \leq A \eta _ { \tau _ { B } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } ,
$$

and hence

$$
Z _ { \tau _ { B } } \leq C \sqrt { \operatorname { l o g } d } \thinspace d ^ { - 1 / 4 } = o ( 1 ) ,
$$

a contradiction. Therefore

$$
\sigma = \tau _ { A } , \qquad \tau _ { A } \leq C _ { 0 } \operatorname { l o g } d , \qquad \tau _ { A } < \tau _ { B } .
$$

Since $Z _ { 0 } \leq C _ { \mathrm { i n i t } } d ^ { - 1 / 2 }$ by assumption and given the lower bound $\eta _ { 0 } \geq \| \theta ^ { * } \| _ { \infty } \geq d ^ { - 1 / 2 }$ , we have $Z _ { 0 } ^ { 2 } < A \eta _ { 0 }$ for all large d. Thus, by continuity,

$$
Z _ { \tau _ { A } } ^ { 2 } = A \eta _ { \tau _ { A } } .
$$

Moreover,

$$
\eta _ { \tau _ { A } } \geq \| \theta ^ { * } \| _ { \infty } \geq d ^ { - 1 / 2 } ,
$$

and from the Phase-I bound,

$$
\eta _ { \tau _ { A } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

Therefore

and

$$
Z _ { \tau _ { A } } \geq c _ { A } d ^ { - 1 / 4 } , \qquad Z _ { \tau _ { A } } \leq C _ { A } \sqrt { \operatorname { l o g } d } \: d ^ { - 1 / 4 } = o ( 1 ) ,
$$

$$
\eta _ { \tau _ { A } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

We also need the two overlaps to be balanced at $\tau _ { A }$ . On $[ 0 , \tau _ { A } ]$ , by the $D -$ drift consequence (52) of Lemma C.6, we have

$$
\dot { D } _ { t } = - \widetilde { C } ( 1 + \rho _ { t } \chi _ { t } ) D _ { t } + O ( Z _ { t } ^ { 2 } + \omega _ { t } ) .\tag{59}
$$

Integrating (59) on $[ 0 , \tau _ { A } ]$ , and using $Z _ { t } ^ { 2 } \leq A \eta _ { t }$ , gives

$$
| D _ { \tau _ { A } } | \leq | D _ { 0 } | + C \int _ { 0 } ^ { \tau _ { A } } ( Z _ { s } ^ { 2 } + \omega _ { s } ) \mathop { } \mathopen { } d s .
$$

Using

$$
| D _ { 0 } | \leq C _ { \operatorname * { i n i t } } d ^ { - 1 / 2 } , \qquad \eta _ { s } \leq C \frac { \sqrt { \operatorname * { l o g } d } + 1 + s } { \sqrt { d } } , \qquad \omega _ { s } \leq C \frac { 1 + s } { \sqrt { d } } ,
$$

and $\tau _ { A } \leq C _ { 0 }$ log d, we obtain

$$
| D _ { \tau _ { A } } | \leq \frac { C } { \sqrt { d } } + C \int _ { 0 } ^ { C _ { 0 } \operatorname { l o g } d } \left( \frac { \sqrt { \operatorname { l o g } d } + 1 + s } { \sqrt { d } } + \frac { 1 + s } { \sqrt { d } } \right) d s \leq C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { \sqrt { d } } .
$$

Since $Z _ { \tau _ { A } } \geq c _ { A } d ^ { - 1 / 4 }$ , we have

$$
| D _ { \tau _ { A } } | = o ( Z _ { \tau _ { A } } ) .
$$

In particular, for all sufficiently large $d ,$

$$
| D _ { \tau _ { A } } | \leq \frac { 1 } { 8 } Z _ { \tau _ { A } } .
$$

**Step 3: Phase II Incoherence Control and Drift Pull-Up** Exiting Phase I, we next show that $Z _ { t }$ will be pulled from the $d ^ { - 1 / 4 }$ -scale to a fixed constant. We define Phase II as when $t \in [ \tau _ { A } , t ^ { * } ]$ where $t ^ { * } : \doteq \operatorname* { i n f } \{ t \geq \tau _ { A } : Z _ { t } \geq c _ { Z } \}$ . Choose a small constant $c _ { Z } > 0 ,$ , to be fixed below, and define

$$
H : = K _ { 2 } \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad T _ { 2 } : = \tau _ { A } + C _ { 2 } \operatorname { l o g } d ,
$$

where $K _ { 2 } , C _ { 2 }$ are large constants. Define the bootstrap stopping time

$$
\sigma _ { 2 } : = \operatorname* { i n f } \left\{ t \geq \tau _ { A } : \eta _ { t } > H \: { o r } \: Z _ { t } > 2 c _ { Z } \: { o r } \: | D _ { t } | > \frac { 1 } { 2 } Z _ { t } \: { o r } \: t = T _ { 2 } \right\} .
$$

$\operatorname { A t } t = \tau _ { A }$ , none of the first three clauses holds for large d. Hence $\sigma _ { 2 } > \tau _ { A }$ . For $t < \sigma _ { 2 }$ , we have

$$
| D _ { t } | \leq \frac { 1 } { 2 } Z _ { t } ,
$$

and therefore

$$
\frac { 1 } { 4 } Z _ { t } \leq \rho _ { t } , \chi _ { t } \leq \frac { 3 } { 4 } Z _ { t } .
$$

Also $Z _ { t } \leq 2 c _ { Z }$

We first obtain a crude bound on $\omega _ { t }$ on the Phase-II bootstrap interval. From the third-moment differential inequality,

$$
\dot { \Omega } _ { t } \leq C \left( Z _ { t } \| \theta ^ { * } \| _ { \infty } + Z _ { t } ^ { 2 } \eta _ { t } + \eta _ { t } ^ { 2 } \right) .
$$

For $t < \sigma _ { 2 }$ , we have $Z _ { t } \leq 2 c _ { Z } , \eta _ { t } \leq H$ , and $t - \tau _ { A } \leq C _ { 2 }$ log d. Thus

$$
\Omega _ { t } \leq \Omega _ { \tau _ { A } } + C \| \theta ^ { * } \| _ { \infty } \int _ { \tau _ { A } } ^ { t } Z _ { s } \mathop { } \mathopen { } d s + C \int _ { \tau _ { A } } ^ { t } Z _ { s } ^ { 2 } \eta _ { s } \mathop { } \mathopen { } d s + C \int _ { \tau _ { A } } ^ { t } \eta _ { s } ^ { 2 } \mathop { } \mathopen { } d s .
$$

Using

$$
\Omega _ { \tau _ { A } } \leq C \frac { 1 + \tau _ { A } } { \sqrt { d } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } ,
$$

$$
\| \theta ^ { * } \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } ,
$$

and the crude bounds $Z _ { s } \leq 2 c _ { Z } , \eta _ { s } \leq H$ , we get

$$
\Omega _ { t } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } + C c _ { Z } \frac { ( \operatorname { l o g } d ) ^ { 3 / 2 } } { \sqrt { d } } + C c _ { Z } ^ { 2 } \frac { ( \operatorname { l o g } d ) ^ { 2 } } { \sqrt { d } } + C \frac { ( \operatorname { l o g } d ) ^ { 3 } } { d } .
$$

After increasing the constant, this yields

$$
\Omega _ { t } \leq C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { \sqrt { d } } \qquad ( t < \sigma _ { 2 } ) .
$$

Since $\omega _ { t } \leq 4 \Omega _ { t } + 4 \| \theta ^ { * } \| _ { 3 } ^ { 3 }$ and $\| \theta ^ { * } \| _ { 3 } ^ { 3 } \leq C _ { K } d ^ { - 1 / 2 }$ by Lemma C.1, we obtain

$$
\omega _ { t } \leq W _ { d } : = C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { \sqrt { d } } \qquad ( t < \sigma _ { 2 } ) .
$$

We next prove that $Z _ { t }$ grows exponentially on the Phase-II bootstrap interval. Let

$$
\tau _ { - } : = \operatorname* { i n f } \{ t \geq \tau _ { A } : Z _ { t } < Z _ { \tau _ { A } } / 2 \} .
$$

On $[ \tau _ { A } , \sigma _ { 2 } \wedge \tau _ { - } )$ , we have $Z _ { t } \geq Z _ { \tau _ { A } } / 2$ , the balance bounds imply $\rho _ { t } , \chi _ { t } \geq Z _ { t } / 4$ , and, by choosing $c _ { Z }$ small, $\rho _ { t } , \chi _ { t } \leq 1 / 2$ . Hence the refined drift gives

$$
\dot { Z } _ { t } = \dot { \rho } _ { t } + \dot { \chi } _ { t } \geq a _ { Z } Z _ { t } - b _ { Z } \omega _ { t } \geq a _ { Z } Z _ { t } - b _ { Z } W _ { d } .
$$

Since

$$
\frac { W _ { d } } { Z _ { \tau _ { A } } } \leq C \frac { ( \operatorname { l o g } d ) ^ { 2 } / \sqrt { d } } { d ^ { - 1 / 4 } } = C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { d ^ { 1 / 4 } } = o ( 1 ) ,
$$

we have, for all sufficiently large d,

$$
b _ { Z } W _ { d } \leq \frac { 1 } { 2 } a _ { Z } Z _ { t } \qquad \mathbf { o n } \; [ \tau _ { A } , \sigma _ { 2 } \wedge \tau _ { - } ) .
$$

Thus

$$
\dot { Z } _ { t } \geq \mu Z _ { t } \qquad ( \tau _ { A } \leq t < \sigma _ { 2 } \wedge \tau _ { - } )
$$

for some $\mu > 0 .$ . This implies $\tau _ { - } > \sigma _ { 2 } ,$ and hence

$$
Z _ { t } \geq Z _ { \tau _ { A } } e ^ { \mu ( t - \tau _ { A } ) } \qquad ( \tau _ { A } \leq t < \sigma _ { 2 } ) .
$$

In particular, for $s \leq t < \sigma _ { 2 }$

$$
Z _ { s } \leq e ^ { - \mu ( t - s ) } Z _ { t } .
$$

We now close the η-bootstrap before $t ^ { * }$ . For $\tau _ { A } \leq t < \sigma _ { 2 } \wedge t ^ { * }$ , Lemma C.4 gives

$$
\eta _ { t } \leq \eta _ { \tau _ { A } } + C \| \theta ^ { * } \| _ { \infty } \int _ { \tau _ { A } } ^ { t } Z _ { s } \mathop { } \mathopen { } d s + C \int _ { \tau _ { A } } ^ { t } Z _ { s } ^ { 2 } \eta _ { s } \mathop { } \mathopen { } d s + C \int _ { \tau _ { A } } ^ { t } \eta _ { s } ^ { 2 } \mathop { } \mathopen { } d s .
$$

Since $t < t ^ { * }$ , we have $Z _ { t } < c _ { Z }$ . Using the exponential comparison $Z _ { s } \leq e ^ { - \mu ( t - s ) } Z _ { t }$ , we obtain

$$
\int _ { \tau _ { A } } ^ { t } Z _ { s } \mathop { } \mathopen { } d s \le C c _ { Z } , \qquad \int _ { \tau _ { A } } ^ { t } Z _ { s } ^ { 2 } \mathop { } \mathopen { } d s \le C c _ { Z } ^ { 2 } .
$$

Therefore

$$
\eta _ { t } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } + C c _ { Z } \sqrt { \frac { \operatorname { l o g } d } { d } } + C c _ { Z } ^ { 2 } H + C H ^ { 2 } \operatorname { l o g } d .
$$

Choose $c _ { Z } > 0$ small enough that

$$
C c _ { Z } ^ { 2 } H \leq { \frac { 1 } { 8 } } H .
$$

Then choose $K _ { 2 }$ large enough so that

$$
C { \frac { \log d } { \sqrt { d } } } \leq { \frac { 1 } { 4 } } H .
$$

Moreover,

$$
C c _ { Z } \sqrt { \frac { \operatorname { l o g } d } { d } } = o ( H ) , \qquad H ^ { 2 } \operatorname { l o g } d = K _ { 2 } ^ { 2 } \frac { ( \operatorname { l o g } d ) ^ { 3 } } { d } = o ( H ) .
$$

Thus, for all sufficiently large $d ,$

$$
\eta _ { t } \leq \frac { 1 } { 2 } H \qquad ( \tau _ { A } \leq t < \sigma _ { 2 } \wedge t ^ { * } ) .
$$

By a first-violation argument, the clause $\eta _ { t } > H$ cannot trigger before $t ^ { * }$ .

Next we close the $D / Z$ -balance bootstrap. On the balanced small-overlap band, the same subtraction estimate as above gives

$$
\dot { D } _ { t } = - \widetilde { C } ( 1 + \rho _ { t } \chi _ { t } ) D _ { t } + O ( Z _ { t } ^ { 2 } + \omega _ { t } ) .
$$

Since $c _ { Z }$ is small, $1 + \rho _ { t } \chi _ { t } \geq 1 / 2$ . Hence, for $\tau _ { A } \leq t < \sigma _ { 2 } \wedge t ^ { * }$

$$
| D _ { t } | \leq e ^ { - c ( t - \tau _ { A } ) } | D _ { \tau _ { A } } | + C \int _ { \tau _ { A } } ^ { t } e ^ { - c ( t - s ) } ( Z _ { s } ^ { 2 } + \omega _ { s } ) \mathop { } \mathopen { } d s .
$$

The entry term is bounded by

$$
e ^ { - c ( t - \tau _ { A } ) } | D _ { \tau _ { A } } | \leq | D _ { \tau _ { A } } | \leq \frac { 1 } { 8 } Z _ { \tau _ { A } } \leq \frac { 1 } { 8 } Z _ { t } .
$$

The ω-term is bounded by

$$
C W _ { d } = o ( Z _ { \tau _ { A } } ) \leq o ( Z _ { t } ) .
$$

For the $Z _ { s } ^ { 2 } .$ -term, using

$$
Z _ { s } \leq e ^ { - \mu ( t - s ) } Z _ { t } ,
$$

we get

$$
\int _ { \tau _ { A } } ^ { t } e ^ { - c ( t - s ) } Z _ { s } ^ { 2 } \mathop { } \mathopen { } d s \le C Z _ { t } ^ { 2 } \le C c _ { Z } Z _ { t } .
$$

Choosing $c _ { Z }$ smaller if necessary, and then d large, gives

$$
| D _ { t } | \leq \frac { 3 } { 8 } Z _ { t } < \frac { 1 } { 2 } Z _ { t } \qquad ( \tau _ { A } \leq t < \sigma _ { 2 } \wedge t ^ { * } ) .
$$

Thus the clause $| D _ { t } | > Z _ { t } / 2$ cannot trigger before $t ^ { * }$ .

We now show that $t ^ { * }   \leq   T _ { 2 }$ . Suppose, for contradiction, that $t ^ { * }   >   T _ { 2 }$ . Then $Z _ { t }   <   c _ { Z }$ for all $t \leq T _ { 2 }$ . The clauses $\eta _ { t } > H$ and $| D _ { t } | > Z _ { t } / 2$ cannot trigger before $t ^ { * }$ , as just shown, and the clause $Z _ { t } > 2 c _ { Z }$ cannot trigger while $Z _ { t } < c _ { Z }$ . Hence

$$
T _ { 2 } < \sigma _ { 2 } .
$$

The exponential lower bound then gives

$$
Z _ { T _ { 2 } } \geq Z _ { \tau _ { A } } e ^ { \mu C _ { 2 } \operatorname { l o g } d } \geq c _ { A } d ^ { - 1 / 4 } d ^ { \mu C _ { 2 } } .
$$

Choosing $C _ { 2 } > 1 / ( 4 \mu )$ large enough gives

$$
Z _ { T _ { 2 } } \geq c _ { Z }
$$

for all sufficiently large $d ,$ contradicting $t ^ { * } > T _ { 2 }$ . Therefore

$$
t ^ { * } \leq T _ { 2 } .
$$

By continuity,

The bootstrap balance gives

$$
Z _ { t ^ { * } } = c _ { Z } .
$$

$$
| D _ { t ^ { * } } | \leq \frac { 1 } { 2 } Z _ { t ^ { * } } .
$$

Therefore

Set

$$
\operatorname* { m i n } \{ \rho _ { t ^ { * } } , \chi _ { t ^ { * } } \} = \frac { Z _ { t ^ { * } } - | D _ { t ^ { * } } | } { 2 } \geq \frac { c _ { Z } } { 4 } .
$$

$$
t _ { \mathrm { e s c } } : = t ^ { * } , \qquad c _ { \mathrm { e s c } } : = \frac { c _ { Z } } { 4 } .
$$

Since

and

$$
\tau _ { A } \leq C _ { 0 } \operatorname { l o g } d
$$

$$
t ^ { * } \leq \tau _ { A } + C _ { 2 } \operatorname { l o g } d ,
$$

we have

$$
t _ { \operatorname { e s c } } \leq ( C _ { 0 } + C _ { 2 } ) \operatorname { l o g } d .
$$

Thus the theorem holds with

$$
C _ { \mathrm { e s c } } : = C _ { 0 } + C _ { 2 } .
$$

Finally, the escape-window $\eta _ { t }$ -bound follows by combining the Phase-I estimate

$$
\eta _ { t } \leq K _ { I } \frac { \sqrt { \operatorname { l o g } d } + 1 + t } { \sqrt { d } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } \qquad ( 0 \leq t \leq \tau _ { A } )
$$

with the Phase-II bootstrap bound

$$
\eta _ { t } \leq H = K _ { 2 } \frac { \operatorname { l o g } d } { \sqrt { d } } \qquad ( \tau _ { A } \leq t \leq t ^ { * } ) .
$$

Hence, throughout weak recovery window $0 \leq t \leq t _ { \mathrm { e s c } } ,$

$$
\eta _ { t } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } = o _ { d } ( 1 ) .
$$

This completes the proof.

## C.4 Strong Recovery

Building on Lemma C.8, we show that after weak recovery the population dynamics enters the fixed local strong-convexity cap around the teacher in an additional $\bar { O } ( \bar { \mathrm { i } } )$ time. Once inside this cap, local strong convexity gives exponential contraction to the teacher, achiving strong recovery.

**Lemma C.9** (Entry into the local cap after weak recovery). Let $r _ { \mathrm { l o c } } \; > \; 0$ be the radius from Lemma C.14. After possibly shrinking $r _ { \mathrm { l o c } } ,$ assume

$$
r _ { \mathrm { l o c } } < \frac { \pi } { 2 } .
$$

Set

$$
s _ { \mathrm { l o c } } : = \cos ( r _ { \mathrm { l o c } } / 4 ) .
$$

Assume C.8 with $t _ { \mathrm { e s c } } ,   c _ { \mathrm { e s c } } ,$ and $C _ { \mathrm { e s c } } .$ Under the same assumptions as Lemmas $C . 3$ and $C . 4 ,$ for all sufficiently large d, there exists a time

$$
t _ { \mathrm { l o c } } \leq t _ { \mathrm { e s c } } + C _ { \mathrm { i n } }
$$

where $C _ { \mathrm { i n } } < \infty$ is independent of d, such that

$$
\rho _ { t _ { \mathrm { l o c } } } \geq s _ { \mathrm { l o c } } , \qquad \chi _ { t _ { \mathrm { l o c } } } \geq s _ { \mathrm { l o c } } .
$$

Consequently,

$$
\operatorname { d i s t } _ { \mathcal { M } } ( y _ { t _ { \operatorname { l o c } } } , y ^ { * } ) ^ { 2 } \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 8 } .
$$

In particular, since $t _ { \mathrm { e s c } } \leq C _ { \mathrm { e s c } }$ log d,

$$
t _ { \operatorname { l o c } } \leq C _ { \operatorname { l o c } } \operatorname { l o g } d
$$

for some constant $C _ { \mathrm { l o c } } < \infty$ independent of d.

Proof. The proof is deterministic on the favorable event supplied by Lemma C.8. By that lemma, there are constants $c _ { \mathrm { e s c } } \in ( 0 , 1 )$ and $C _ { \mathrm { e s c } } < \infty$ , independent of $d ,$ and a time $t _ { \mathrm { e s c } }$ such that

$$
t _ { \operatorname { e s c } } \leq C _ { \operatorname { e s c } } \operatorname { l o g } d , \qquad \rho _ { t _ { \operatorname { e s c } } } \geq c _ { \operatorname { e s c } } , \qquad \chi _ { t _ { \operatorname { e s c } } } \geq c _ { \operatorname { e s c } } , \qquad \eta _ { t _ { \operatorname { e s c } } } = o _ { d } ( 1 ) .
$$

Set

$$
c _ { - } : = \frac { c _ { \mathrm { e s c } } } { 2 } .
$$

Since $r _ { \mathrm { l o c } } > 0$ , we have

$$
s _ { \mathrm { l o c } } = \cos ( r _ { \mathrm { l o c } } / 4 ) < 1 .
$$

Hence

$$
m _ { \mathrm { l o c } } : = 1 - s _ { \mathrm { l o c } } ^ { 2 } > 0 .
$$

By Lemma C.3, on the positive-overlap region $\rho _ { t } , \chi _ { t } \geq 0$ , the flow satisfies

$$
\begin{aligned} { \dot { \rho } _ { t } } & { { } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \eta _ { t } , } \\ { \dot { \chi } _ { t } } & { { } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - b _ { \chi } \eta _ { t } , } \\ \end{aligned}
$$

where $a _ { \rho } , a _ { \chi } , b _ { \rho } , b _ { \chi } > 0$ are independent of d.

Choose $\varepsilon _ { * } > 0 ,$ independent of $d ,$ so small that

$$
b _ { \rho } \varepsilon _ { * } \leq \frac { 1 } { 2 } a _ { \rho } c _ { - } m _ { \operatorname { l o c } } , \qquad b _ { \chi } \varepsilon _ { * } \leq \frac { 1 } { 2 } a _ { \chi } c _ { - } m _ { \operatorname { l o c } } ,
$$

and also

$$
b _ { \rho } \varepsilon _ { * } \leq \frac { 1 } { 2 } a _ { \rho } c _ { - } ( 1 - c _ { - } ^ { 2 } ) , \qquad b _ { \chi } \varepsilon _ { * } \leq \frac { 1 } { 2 } a _ { \chi } c _ { - } ( 1 - c _ { - } ^ { 2 } ) .
$$

Define

$$
v _ { \rho } : = \frac { 1 } { 2 } a _ { \rho } c _ { - } m _ { \operatorname { l o c } } , \qquad v _ { \chi } : = \frac { 1 } { 2 } a _ { \chi } c _ { - } m _ { \operatorname { l o c } } .
$$

Let

$$
T _ { \rho } : = \frac { ( s _ { \operatorname { l o c } } - c _ { \operatorname { e s c } } ) _ { + } } { v _ { \rho } } , \qquad T _ { \chi } : = \frac { ( s _ { \operatorname { l o c } } - c _ { \operatorname { e s c } } ) _ { + } } { v _ { \chi } } ,
$$

and set

$$
C _ { \operatorname { i n } } : = 1 + \operatorname* { m a x } \{ T _ { \rho } , T _ { \chi } \} .
$$

This constant depends only on the fixed population constants and on $r _ { \mathrm { l o c } } ,$ and therefore is independent of $d .$

We first show that $\eta _ { t }$ remains smaller than $\varepsilon _ { * }$ on the fixed window

$$
[ t _ { \mathrm { e s c } } , t _ { \mathrm { e s c } } + C _ { \mathrm { i n } } ] .
$$

By Lemma $\mathbf { C } . 4 ,$

$$
\begin{aligned} { \dot { \eta } _ { t } \leq C _ { 1 } | \rho _ { t } | \| \theta ^ { * } \| _ { \infty } + C _ { 2 } | \chi _ { t } \rho _ { t } | \eta _ { t } + C _ { 3 } \eta _ { t } ^ { 2 } . } \\ \end{aligned}
$$

Since $| \rho _ { t } | , | \chi _ { t } | \leq 1$ , on the present fixed window this gives

$$
\dot { \eta } _ { t } \leq A _ { d } + B \eta _ { t } + C \eta _ { t } ^ { 2 } ,
$$

where

$$
A _ { d } : = C _ { 1 } \| \theta ^ { * } \| _ { \infty } \leq C \sqrt { \frac { \operatorname { l o g } d } { d } } = o _ { d } ( 1 ) ,
$$

and $B , C < \infty$ are independent of d.

Define

$$
\tau _ { \eta } : = \operatorname* { i n f } \{ t \geq t _ { \mathrm { e s c } } : \eta _ { t } \geq \varepsilon _ { * } \} \wedge ( t _ { \mathrm { e s c } } + C _ { \mathrm { i n } } ) .
$$

Since $\eta _ { t _ { \mathrm { e s c } } } = o _ { d } ( 1 )$ , for all sufficiently large $d ,$

$$
\eta _ { t _ { \mathrm { e s c } } } < \varepsilon _ { * } .
$$

Thus $\tau _ { \eta } > t _ { \operatorname { e s c } } . \operatorname { O n } \left[ t _ { \operatorname { e s c } } , \tau _ { \eta } \right]$ , we have $\eta _ { t } \leq \varepsilon _ { * } ,$ and therefore for almost every $t \in [ t _ { \mathrm { e s c } } , \tau _ { \eta } ]$

$$
\dot { \eta } _ { t } \leq A _ { d } + ( B + C \varepsilon _ { * } ) \eta _ { t } .
$$

Set

$$
B _ { * } : = B + C \varepsilon _ { * } .
$$

By Gronwall’s inequality, for every $t \in [ t _ { \mathrm { e s c } } , \tau _ { \eta } ]$

$$
\eta _ { t } \leq e ^ { B _ { * } ( t - t _ { \operatorname { e s c } } ) } \eta _ { t _ { \operatorname { e s c } } } + A _ { d } \int _ { t _ { \operatorname { e s c } } } ^ { t } e ^ { B _ { * } ( t - u ) } \mathop { } \mathopen { } d u .
$$

Hence

$$
\eta _ { t } \leq e ^ { B _ { * } C _ { \operatorname { i n } } } \eta _ { t _ { \operatorname { e s c } } } + A _ { d } C _ { \operatorname { i n } } e ^ { B _ { * } C _ { \operatorname { i n } } } .
$$

The right-hand side is $o _ { d } ( 1 )$ . Therefore, for all sufficiently large $d ,$

$$
\eta _ { t } < \varepsilon _ { * } \qquad \mathrm { f o r \; a l l } \; t \in [ t _ { \mathrm { e s c } } , \tau _ { \eta } ] .
$$

By the definition of $\tau _ { \eta } ,$ this forces

$$
\tau _ { \eta } = t _ { \mathrm { e s c } } + C _ { \mathrm { i n } } .
$$

Consequently,

$$
\eta _ { t } \leq \varepsilon _ { * } \qquad \mathrm { f o r \; a l l } \; t \in [ t _ { \mathrm { e s c } } , t _ { \mathrm { e s c } } + C _ { \mathrm { i n } } ] .
$$

Next we prove that the rectangle

$$
\mathcal { R } _ { - } : = \{ ( \rho , \chi ) : \rho \geq c _ { - } , \; \chi \geq c _ { - } \}
$$

is forward invariant on the same window. At time $t _ { \mathrm { e s c } }$

$$
\rho _ { t _ { \operatorname { e s c } } } \geq c _ { \operatorname { e s c } } > c _ { - } , \qquad \chi _ { t _ { \operatorname { e s c } } } \geq c _ { \operatorname { e s c } } > c _ { - } .
$$

Suppose, for contradiction, that the trajectory exits $\mathcal { R } _ { - }$ before $t _ { \mathrm { e s c } } + C _ { \mathrm { i n } }$ . Let

$$
\tau _ { - } : = \operatorname* { i n f } \left\{ t \in [ t _ { \operatorname { e s c } } , t _ { \operatorname { e s c } } + C _ { \operatorname { i n } } ] : \operatorname* { m i n } \{ \rho _ { t } , \chi _ { t } \} \leq c _ { - } \right\} .
$$

Then $\tau _ { - } < \infty .$ , and by continuity,

$$
\rho _ { \tau _ { - } } \geq c _ { - } , \qquad \chi _ { \tau _ { - } } \geq c _ { - } ,
$$

with at least one equality.

I $\operatorname { I f } \rho _ { \tau _ { - } } = c _ { - }$ , then $\rho _ { \tau _ { - } } , \chi _ { \tau _ { - } } \geq 0$ , so Lemma C.3 applies. Using also $\eta _ { \tau _ { - } } \leq \varepsilon _ { * }$ , we get

$$
\dot { \rho } _ { \tau _ { - } } \geq a _ { \rho } c _ { - } ( 1 - c _ { - } ^ { 2 } ) - b _ { \rho } \varepsilon _ { * } \geq \frac { 1 } { 2 } a _ { \rho } c _ { - } ( 1 - c _ { - } ^ { 2 } ) > 0 .
$$

Thus $\rho _ { t }$ cannot cross downward through $c _ { - }$ at $\tau _ { - }$ . Similarly, $\operatorname { i f } \chi _ { \tau _ { - } } = c _ { - }$ , then

$$
\dot { \chi } _ { \tau _ { - } } \geq a _ { \chi } c _ { - } ( 1 - c _ { - } ^ { 2 } ) - b _ { \chi } \varepsilon _ { * } \geq \frac { 1 } { 2 } a _ { \chi } c _ { - } ( 1 - c _ { - } ^ { 2 } ) > 0 ,
$$

so $\chi _ { t }$ cannot cross downward through $c _ { - }$ . This contradicts the definition of $\tau _ { - }$ . Therefore,

$$
\rho _ { t } , \chi _ { t } \geq c _ { - } \qquad \mathrm { f o r \; a l l } \; t \in [ t _ { \mathrm { e s c } } , t _ { \mathrm { e s c } } + C _ { \mathrm { i n } } ] .
$$

We now show that $\rho _ { t }$ reaches $s _ { \mathrm { l o c } }$ within time $T _ { \rho }$ and then cannot fall below $s _ { \mathrm { l o c } }$ during the window. Define

$$
\tau _ { \rho } : = \operatorname* { i n f } \{ t \geq t _ { \operatorname { e s c } } : \rho _ { t } \geq s _ { \operatorname { l o c } } \} .
$$

If $\rho _ { t _ { \mathrm { e s c } } } \geq s _ { \mathrm { l o c } }$ , then $\tau _ { \rho } = t _ { \mathrm { e s c } }$ . Otherwise, before $\rho _ { t }$ reaches $s _ { \mathrm { l o c } } ,$ we have $\rho _ { t } < s _ { \mathrm { l o c } }$ . On this interval, the rectangle invariance gives $\chi _ { t } \geq c _ { - }$ , and the previous step gives $\eta _ { t } \leq \varepsilon _ { * }$ . Hence Lemma C.3 implies

$$
\dot { \rho } _ { t } \geq a _ { \rho } c _ { - } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \varepsilon _ { * } .
$$

Since $\rho _ { t } < s _ { \mathrm { l o c } } ,$

$$
1 - \rho _ { t } ^ { 2 } \geq 1 - s _ { \operatorname { l o c } } ^ { 2 } = m _ { \operatorname { l o c } } .
$$

Therefore

$$
\dot { \rho } _ { t } \geq a _ { \rho } c _ { - } m _ { \operatorname { l o c } } - b _ { \rho } \varepsilon _ { * } \geq \frac { 1 } { 2 } a _ { \rho } c _ { - } m _ { \operatorname { l o c } } = v _ { \rho } .
$$

Thus $\rho _ { t }$ reaches $s _ { \mathrm { l o c } }$ no later than

$$
t _ { \mathrm { e s c } } + T _ { \rho } .
$$

Moreover, after $\rho _ { t }$ reaches $s _ { \mathrm { l o c } } ,$ it cannot cross downward through $s _ { \mathrm { l o c } }$ inside the same window. Indeed, at a hypothetical first downward crossing through $s _ { \mathrm { l o c } } ,$ , we would have

$$
\rho _ { t } = s _ { \operatorname { l o c } } , \qquad \chi _ { t } \geq c _ { - } , \qquad \eta _ { t } \leq \varepsilon _ { * } .
$$

Therefore

$$
\dot { \rho } _ { t } \geq a _ { \rho } c _ { - } ( 1 - s _ { \operatorname { l o c } } ^ { 2 } ) - b _ { \rho } \varepsilon _ { * } \geq v _ { \rho } > 0 ,
$$

which is incompatible with a first downward crossing.

The same argument applies to $\chi _ { t }$ . Define

$$
\tau _ { \chi } : = \operatorname* { i n f } \{ t \geq t _ { \mathrm { e s c } } : \chi _ { t } \geq s _ { \mathrm { l o c } } \} .
$$

If $\chi _ { t _ { \mathrm { e s c } } } \geq s _ { \mathrm { l o c } }$ , then $\tau _ { \chi } = t _ { \mathrm { e s c } }$ . Otherwise, before $\chi _ { t }$ reaches $s _ { \mathrm { l o c } } ,$ , we have $\chi _ { t } < s _ { \mathrm { l o c } }$ , while $\rho _ { t } \geq c _ { - }$ and $\eta _ { t } \leq \varepsilon _ { * }$ . Hence

$$
\dot { \chi } _ { t } \geq a _ { \chi } c _ { - } ( 1 - \chi _ { t } ^ { 2 } ) - b _ { \chi } \varepsilon _ { * } \geq a _ { \chi } c _ { - } m _ { \operatorname { l o c } } - b _ { \chi } \varepsilon _ { * } \geq v _ { \chi } .
$$

Thus $\chi _ { t }$ reaches $s _ { \mathrm { l o c } }$ no later than

$$
t _ { \mathrm { e s c } } + T _ { \chi } .
$$

Once it reaches $s _ { \mathrm { l o c } }$ , it cannot cross downward through $s _ { \mathrm { l o c } }$ , because at such a crossing the same estimate gives

$$
\dot { \chi } _ { t } \geq v _ { \chi } > 0 .
$$

Now set

$$
t _ { \mathrm { l o c } } : = \operatorname* { m a x } \{ \tau _ { \rho } , \tau _ { \chi } \} .
$$

By the previous estimates,

$$
t _ { \operatorname { l o c } } \leq t _ { \operatorname { e s c } } + \operatorname* { m a x } \{ T _ { \rho } , T _ { \chi } \} \leq t _ { \operatorname { e s c } } + C _ { \operatorname { i n } } ,
$$

and by the no-downcrossing arguments,

$$
\rho _ { t _ { \mathrm { l o c } } } \geq s _ { \mathrm { l o c } } , \qquad \chi _ { t _ { \mathrm { l o c } } } \geq s _ { \mathrm { l o c } } .
$$

It remains to convert the overlap bounds into a product-manifold distance bound. Since

$$
\rho _ { t _ { \mathrm { l o c } } } = \langle \beta _ { t _ { \mathrm { l o c } } } , \beta ^ { * } \rangle \geq s _ { \mathrm { l o c } } = \cos ( r _ { \mathrm { l o c } } / 4 ) ,
$$

and since arccos is decreasing on [−1, 1],

$$
\operatorname { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \beta _ { t _ { \operatorname { l o c } } } , \beta ^ { * } ) = \operatorname { a r c c o s } ( \rho _ { t _ { \operatorname { l o c } } } ) \leq \frac { r _ { \operatorname { l o c } } } { 4 } .
$$

Similarly,

$$
\mathrm { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \theta _ { t _ { \mathrm { l o c } } } , \theta ^ { * } ) = \operatorname { a r c c o s } ( \chi _ { t _ { \mathrm { l o c } } } ) \leq \frac { r _ { \mathrm { l o c } } } { 4 } .
$$

Using the product metric on $\mathcal { M } = \mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 }$ , we get

$$
\operatorname { d i s t } _ { \mathcal { M } } ( y _ { t _ { \operatorname { l o c } } } , y ^ { * } ) ^ { 2 } = \operatorname { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \theta _ { t _ { \operatorname { l o c } } } , \theta ^ { * } ) ^ { 2 } + \operatorname { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \beta _ { t _ { \operatorname { l o c } } } , \beta ^ { * } ) ^ { 2 } .
$$

Therefore,

$$
\operatorname { d i s t } _ { \mathcal { M } } ( y _ { t _ { \operatorname { l o c } } } , y ^ { * } ) ^ { 2 } \leq \left( \frac { r _ { \operatorname { l o c } } } { 4 } \right) ^ { 2 } + \left( \frac { r _ { \operatorname { l o c } } } { 4 } \right) ^ { 2 } = \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 8 } .
$$

Finally, since Lemma C.8 gives $t _ { \mathrm { e s c } } \leq C _ { \mathrm { e s c } }$ log $d ,$ we have

$$
t _ { \operatorname { l o c } } \leq C _ { \operatorname { e s c } } \operatorname { l o g } d + C _ { \operatorname { i n } } .
$$

For $d \geq e ,$

$$
C _ { \operatorname { i n } } \leq C _ { \operatorname { i n } } \operatorname { l o g } d ,
$$

and hence

$$
t _ { \operatorname { l o c } } \leq ( C _ { \operatorname { e s c } } + C _ { \operatorname { i n } } ) \operatorname { l o g } d .
$$

Thus the last claim holds with

$$
C _ { \mathrm { l o c } } : = C _ { \mathrm { e s c } } + C _ { \mathrm { i n } } .
$$

The proof is complete.

**Curvature near the teacher.** Here, we prove the local curvature estimate used for the contraction phase. The comparison with the Gaussian model is needed only at the teacher; the extension to a small cap uses Hessian continuity of the true loss.

**Lemma C.10** (Gaussian local strong convexity). Let $\mathcal { M } : = \mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 } , y = ( \theta , \beta ) , y ^ { * } = ( \theta ^ { * } , \beta ^ { * } )$ Let $L _ { G }$ be the Gaussian population loss

$$
L _ { G } ( \theta , \beta ) = \mathbb { E } \left[ \left( \psi ( g \cdot \theta ) - \psi ( g ^ { * } \cdot \theta ^ { * } ) \right) ^ { 2 } \right] ,
$$

where $( g , g ^ { * } ) \in \mathbb { R } ^ { d }   \times   \mathbb { R } ^ { d }$ is centered Gaussian with $\begin{array} { r } { \mathbb { E } [ g _ { i } g _ { j } ] = \delta _ { i j } , \mathbb { E } [ g _ { i } ^ { * } g _ { j } ^ { * } ] = \delta _ { i j } , \mathbb { E } [ g _ { i } g _ { j } ^ { * } ] = \kappa ( \rho ) \delta _ { i j } } \end{array}$ with

$$
\rho : = \beta \cdot \beta ^ { * } , \qquad \kappa ( \rho ) : = \sum _ { \ell \geq 1 } a _ { \ell } ^ { 2 } \rho ^ { \ell } .
$$

Assume $\| \phi \| _ { L ^ { 2 } ( \gamma ) }   =   1$ , so $\kappa ( 1 )   =   1$ , and assume the information-exponent-one conditions $\alpha _ { 1 } \neq$ $0 , a _ { 1 } \neq 0$ , where

$$
\psi = \sum _ { k \geq 0 } \alpha _ { k } h _ { k } , \qquad \phi = \sum _ { \ell \geq 1 } a _ { \ell } h _ { \ell } .
$$

Assume also enough regularity so that the function below is $C ^ { 2 }$ in a neighborhood of (1, 1).

Then there exist constants $r _ { G } > 0$ and $\mu _ { G } > 0 ,$ independent of d, such that for every

$$
\begin{aligned} { ( \theta , \beta ) \in \mathcal { U } _ { r _ { G } } } & { { } : = \left\{ ( \theta , \beta ) : \operatorname { d i s t } _ { \mathbb { S } } ( \theta , \theta ^ { * } ) ^ { 2 } + \operatorname { d i s t } _ { \mathbb { S } } ( \beta , \beta ^ { * } ) ^ { 2 } \leq r _ { G } ^ { 2 } \right\} , } \\ \end{aligned}
$$

and every product tangent vector $\xi = ( u , v ) \in T _ { \theta } \mathbb { S } ^ { d - 1 } \times T _ { \beta } \mathbb { S } ^ { d - 1 }$ , one has

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( \theta , \beta ) [ \xi , \xi ] \geq \mu _ { G } \left( \| u \| ^ { 2 } + \| v \| ^ { 2 } \right) .\tag{60}
$$

Proof. In the Gaussian model, the scalar pair $( g \cdot \theta , \; g ^ { * } \cdot \theta ^ { * } )$ is centered Gaussian with unit variances and correlation $m = \kappa ( \rho ) \chi$ . Therefore, using the Hermite expansion of ψ,

$$
\mathbb { E } [ \psi ( g \cdot \theta ) \psi ( g ^ { * } \cdot \theta ^ { * } ) ] = \sum _ { k \geq 0 } \alpha _ { k } ^ { 2 } ( \kappa ( \rho ) \chi ) ^ { k } .
$$

Since both marginals have variance one,

$$
\mathbb { E } [ \psi ( g \cdot \theta ) ^ { 2 } ] = \mathbb { E } [ \psi ( g ^ { * } \cdot \theta ^ { * } ) ^ { 2 } ] = \sum _ { k \geq 0 } \alpha _ { k } ^ { 2 } .
$$

Hence

$$
L _ { G } ( \theta , \beta ) = 2 \sum _ { k \geq 0 } \alpha _ { k } ^ { 2 } \left[ 1 - ( \kappa ( \rho ) \chi ) ^ { k } \right] ,\tag{61}
$$

with $k = 0$ term is zero. We define

$$
\Phi ( \chi , \rho ) : = 2 \sum _ { k \geq 1 } \alpha _ { k } ^ { 2 } \left[ 1 - ( \kappa ( \rho ) \chi ) ^ { k } \right] = L _ { G } ( \theta , \beta ) .
$$

Now we first compute the Hessian at the planted point $( \theta , \beta )   =   ( \theta ^ { * } , \beta ^ { * } )$ : we have $\chi   =   1 , \rho   =$ $1 , \kappa ( 1 ) = 1$ . Also $\begin{array} { r } { \dot { \Phi } _ { \chi } ( 1 , 1 ) = - 2 \sum _ { k \geq 1 } k \dot { \alpha _ { k } ^ { 2 } } } \end{array}$ , and $\begin{array} { r } { \hat { \Phi } _ { \rho } ( 1 , 1 ) = - 2 \kappa ^ { \prime } ( 1 ) \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } } \end{array}$ . Define

$$
\lambda _ { \theta } : = - \Phi _ { \chi } ( 1 , 1 ) = 2 \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } ,
$$

and

$$
\lambda _ { \beta } : = - \Phi _ { \rho } ( 1 , 1 ) = 2 \kappa ^ { \prime } ( 1 ) \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } .
$$

The information-exponent-one condition $\alpha _ { 1 } \neq 0$ implies $\lambda _ { \theta } > 0$ . Moreover,

$$
\kappa ^ { \prime } ( 1 ) = \sum _ { \ell \geq 1 } \ell a _ { \ell } ^ { 2 } > 0 ,
$$

because $a _ { 1 } \neq 0 .$ Hence $\lambda _ { \beta } > 0$

Now let $u \in T _ { \theta ^ { * } } \mathbb { S } ^ { d - 1 } , v \in T _ { \beta ^ { * } } \mathbb { S } ^ { d - 1 }$ and let $( \theta _ { t } , \beta _ { t } )$ be the product geodesic with

$$
( \theta _ { 0 } , \beta _ { 0 } ) = ( \theta ^ { * } , \beta ^ { * } ) , \qquad ( \dot { \theta } _ { 0 } , \dot { \beta } _ { 0 } ) = ( u , v ) .
$$

Then

$$
\chi ( t ) : = \theta _ { t } \cdot \theta ^ { * } = \operatorname { c o s } ( t \| u \| ) ,
$$

and

$$
\rho ( t ) : = \beta _ { t } \cdot \beta ^ { * } = \cos ( t \| v \| ) .
$$

Thus

$$
\chi ^ { \prime } ( 0 ) = 0 , \qquad \chi ^ { \prime \prime } ( 0 ) = - \| u \| ^ { 2 } ,
$$

and

$$
\rho ^ { \prime } ( 0 ) = 0 , \qquad \rho ^ { \prime \prime } ( 0 ) = - \| v \| ^ { 2 } .
$$

Since the curve is a product geodesic, the Riemannian Hessian is computed by the second derivative along this curve:

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] = \left. \frac { d ^ { 2 } } { d t ^ { 2 } } \right| _ { t = 0 } \Phi ( \chi ( t ) , \rho ( t ) ) .
$$

By the chain rule and the fact that $\chi ^ { \prime } ( 0 ) = \rho ^ { \prime } ( 0 ) = 0 ,$

$$
\left. \frac { d ^ { 2 } } { d t ^ { 2 } } \right| _ { t = 0 } \Phi ( \chi ( t ) , \rho ( t ) ) = \Phi _ { \chi } ( 1 , 1 ) \chi ^ { \prime \prime } ( 0 ) + \Phi _ { \rho } ( 1 , 1 ) \rho ^ { \prime \prime } ( 0 ) .
$$

Therefore

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] = \lambda _ { \theta } \| u \| ^ { 2 } + \lambda _ { \beta } \| v \| ^ { 2 } .
$$

Consequently, with

$$
\lambda _ { 0 } : = \operatorname* { m i n } \{ \lambda _ { \theta } , \lambda _ { \beta } \} > 0 ,
$$

we have

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] \geq \lambda _ { 0 } ( \| u \| ^ { 2 } + \| v \| ^ { 2 } ) .
$$

It remains to extend this lower bound to a small product cap around $y ^ { * }$ . We do this explicitly.

$$
\begin{aligned} { ( \theta , \beta ) \in \mathcal { M } , \qquad u \in T _ { \theta } \mathbb { S } ^ { d - 1 } , \qquad v \in T _ { \beta } \mathbb { S } ^ { d - 1 } . } \\ \end{aligned}
$$

Let $( \theta _ { t } , \beta _ { t } )$ be the product geodesic starting from $( \theta , \beta )$ with initial velocity $( u , v )$ . Then

$$
\chi ^ { \prime } ( 0 ) = u \cdot \theta ^ { * } , \qquad \chi ^ { \prime \prime } ( 0 ) = - \chi \| u \| ^ { 2 } ,
$$

and

$$
\rho ^ { \prime } ( 0 ) = v \cdot \beta ^ { * } , \qquad \rho ^ { \prime \prime } ( 0 ) = - \rho \| v \| ^ { 2 } .
$$

Therefore

$$
\begin{aligned} { } & { { } \operatorname { H e s s } _ { M } L _ { G } ( \theta , \beta ) [ ( u , v ) , ( u , v ) ] } \\ { } & { { } = \Phi _ { \chi \chi } ( \chi , \rho ) ( u \cdot \theta ^ { * } ) ^ { 2 } + 2 \Phi _ { \chi \rho } ( \chi , \rho ) ( u \cdot \theta ^ { * } ) ( v \cdot \beta ^ { * } ) + \Phi _ { \rho \rho } ( \chi , \rho ) ( v \cdot \beta ^ { * } ) ^ { 2 } - \chi \Phi _ { \chi } ( \chi , \rho ) \| u \| ^ { 2 } - \rho \Phi _ { \rho } ( \chi , \rho ) \| v \| ^ { 2 } . } \\ { } & { { } \quad ( 6 3 ) } \\ \end{aligned}
$$

We now estimate the terms in this expression. Choose a small neighborhood

$$
\mathcal { N } : = \{ ( \chi , \rho ) : | \chi - 1 | \leq r _ { 0 } , \; | \rho - 1 | \leq r _ { 0 } \}
$$

on which all second derivatives of Φ are bounded:

$$
| \Phi _ { \chi \chi } | + | \Phi _ { \chi \rho } | + | \Phi _ { \rho \rho } | \leq M .
$$

By continuity of $\Phi _ { \chi } , \Phi _ { \rho } ,$ after shrinking $r _ { 0 }$ if necessary, we also have

$$
- \chi \Phi _ { \chi } ( \chi , \rho ) \geq \frac { \lambda _ { \theta } } { 2 } , \qquad - \rho \Phi _ { \rho } ( \chi , \rho ) \geq \frac { \lambda _ { \beta } } { 2 }
$$

throughout $\mathcal { N } .$

Now suppose

$$
\operatorname { d i s t } _ { \mathbb { S } } ( \theta , \theta ^ { * } ) \leq r , \qquad \operatorname { d i s t } _ { \mathbb { S } } ( \beta , \beta ^ { * } ) \leq r ,
$$

with $r > 0$ small enough so that $( \chi , \rho ) \in \mathcal { N } .$ Since $u \perp \theta ,$

$$
| u \cdot \theta ^ { * } | = | u \cdot P _ { \theta ^ { \perp } } \theta ^ { * } | \leq \| u \| \| P _ { \theta ^ { \perp } } \theta ^ { * } \| = \| u \| \sqrt { 1 - \chi ^ { 2 } } \leq r \| u \| .
$$

Similarly,

$$
| v \cdot \beta ^ { * } | \leq r \| v \| .
$$

Hence the second-derivative terms are bounded in absolute value by

$$
M r ^ { 2 } \| u \| ^ { 2 } + 2 M r ^ { 2 } \| u \| \| v \| + M r ^ { 2 } \| v \| ^ { 2 } \leq 2 M r ^ { 2 } ( \| u \| ^ { 2 } + \| v \| ^ { 2 } ) .
$$

Therefore,

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( \theta , \beta ) [ ( u , v ) , ( u , v ) ] \geq \frac { \lambda _ { \theta } } { 2 } \| u \| ^ { 2 } + \frac { \lambda _ { \beta } } { 2 } \| v \| ^ { 2 } - 2 M r ^ { 2 } ( \| u \| ^ { 2 } + \| v \| ^ { 2 } ) .
$$

Choose $r _ { G } > 0$ small enough that $\begin{array} { r } { 2 M r _ { G } ^ { 2 } \leq \frac { 1 } { 4 } } \end{array}$ min $\{ \lambda _ { \theta } , \lambda _ { \beta } \}$ . Then, for every $r \leq r _ { G }$

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( \theta , \beta ) [ ( u , v ) , ( u , v ) ] \geq \frac { 1 } { 4 } \operatorname* { m i n } \{ \lambda _ { \theta } , \lambda _ { \beta } \} ( \| u \| ^ { 2 } + \| v \| ^ { 2 } ) .
$$

Thus the lemma holds with

$$
\mu _ { G } : = \frac { 1 } { 4 } \operatorname* { m i n } \{ \lambda _ { \theta } , \lambda _ { \beta } \} > 0 .
$$

**Lemma C.11** (Teacher Hessian block formula). Let $y ^ { * } : = ( \theta ^ { * } , \beta ^ { * } )$ . Define

$$
G _ { i } : = x ^ { ( i ) } \cdot \beta ^ { * } , \qquad S : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \phi ( G _ { i } ) .
$$

For $u \in T _ { \theta ^ { * } } \mathbb { S } ^ { d - 1 }$ , set

$$
A _ { u } : = \sum _ { i = 1 } ^ { d } u _ { i } \phi ( G _ { i } ) .
$$

Then, $\mathit { f o r } \: u _ { 1 } , u _ { 2 } \in T _ { \theta ^ { * } } \mathbb { S } ^ { d - 1 }$ and $\begin{aligned} { v _ { 1 } , v _ { 2 } \in T _ { \beta ^ { * } } \mathbb { S } ^ { d - 1 } } \\ \end{aligned}$ , the Hessian blocks of L at the teacher satisfy

$$
H _ { L , \theta \theta } ( y ^ { * } ) [ u _ { 1 } , u _ { 2 } ] = 2 \mathbb { E } \big [ \overline { { \psi ^ { \prime } ( S ) ^ { 2 } A _ { u _ { 1 } } A _ { u _ { 2 } } } } \big ] \: ,\tag{64}
$$

$$
H _ { L , \theta \beta } ( y ^ { * } ) [ u , v ] = 0 ,\tag{65}
$$

$$
H _ { L , \beta \beta } ( y ^ { * } ) [ v _ { 1 } , v _ { 2 } ] = 2 \langle v _ { 1 } , v _ { 2 } \rangle \sum _ { i = 1 } ^ { d } ( \theta _ { i } ^ { * } ) ^ { 2 } \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } \phi ^ { \prime } ( G _ { i } ) ^ { 2 } \big ] \: .\tag{66}
$$

Consequently, for every $( u , v ) \in T _ { \theta ^ { * } } \mathbb { S } ^ { d - 1 } \times T _ { \beta ^ { * } } \mathbb { S } ^ { d - 1 }$

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] = 2 \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } A _ { u } ^ { 2 } \big ] + 2 \| v \| ^ { 2 } \sum _ { i = 1 } ^ { d } ( \theta _ { i } ^ { * } ) ^ { 2 } \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } \phi ^ { \prime } ( G _ { i } ) ^ { 2 } \big ] \: .\tag{67}
$$

Proof. We first compute the full quadratic form at the teacher and then polarize.

Let $y _ { t } = ( \theta _ { t } , \beta _ { t } )$ be any product geodesic on $\mathcal { M } = \mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 }$ with

$$
y _ { 0 } = y ^ { * } , \qquad \dot { y } _ { 0 } = ( u , v ) .
$$

Write

$$
f _ { t } ( x ) : = f _ { \beta _ { t } , \theta _ { t } } ( x ) , \qquad f _ { * } ( x ) : = f _ { \beta ^ { * } , \theta ^ { * } } ( x ) .
$$

Since $f _ { 0 } = f _ { * }$ pointwise,

$$
L ( y _ { t } ) = \mathbb { E } [ ( f _ { t } - f _ { * } ) ^ { 2 } ] ,
$$

and therefore

$$
\frac { d ^ { 2 } } { d t ^ { 2 } } \Big | _ { t = 0 } L ( y _ { t } ) = 2 \mathbb { E } [ \dot { f } _ { 0 } ^ { 2 } ] + 2 \mathbb { E } [ ( f _ { 0 } - f _ { * } ) \ddot { f } _ { 0 } ] = 2 \mathbb { E } [ \dot { f } _ { 0 } ^ { 2 } ] .
$$

Because $y _ { t }$ is a geodesic, this second derivative is exactly the Riemannian Hessian:

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] = 2 \mathbb { E } [ \dot { f } _ { 0 } ^ { 2 } ] .
$$

Now compute $\dot { f } _ { 0 } . \; \operatorname { A t } y ^ { * }$

$$
f _ { t } ( x ) = \psi \Biggl ( \sum _ { i = 1 } ^ { d } \theta _ { t , i } \phi ( x ^ { ( i ) } \cdot \beta _ { t } ) \Biggr )   .
$$

Thus

$$
\dot { f } _ { 0 } = \psi ^ { \prime } ( S ) \left[ \sum _ { i = 1 } ^ { d } u _ { i } \phi ( G _ { i } ) + \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \phi ^ { \prime } ( G _ { i } ) ( x ^ { ( i ) } \cdot v ) \right] .
$$

Define, for the proof,

$$
B _ { v } : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \phi ^ { \prime } ( G _ { i } ) H _ { i } ( v ) , \qquad H _ { i } ( v ) : = x ^ { ( i ) } \cdot v .
$$

Then

$$
\dot { f } _ { 0 } = \psi ^ { \prime } ( S ) ( A _ { u } + B _ { v } ) ,
$$

and hence

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] = 2 \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } ( A _ { u } + B _ { v } ) ^ { 2 } \big ] \: .\tag{68}
$$

Since the right-hand side of (68) is a quadratic form in $( u , v )$ , its associated symmetric bilinear form is obtained by polarization:

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ ( u _ { 1 } , v _ { 1 } ) , ( u _ { 2 } , v _ { 2 } ) ] = 2 \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } ( A _ { u _ { 1 } } + B _ { v _ { 1 } } ) ( A _ { u _ { 2 } } + B _ { v _ { 2 } } ) \big ] \: .\tag{69}
$$

Now, we derive the three Hessian blocks: First, take $v _ { 1 } = v _ { 2 } = 0$ in (69). This gives

$$
H _ { L , \theta \theta } ( y ^ { * } ) [ u _ { 1 } , u _ { 2 } ] = 2 \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } A _ { u _ { 1 } } A _ { u _ { 2 } } \big ] \: ,
$$

which proves (64), the θθ-block.

Second, take $( u _ { 1 } , v _ { 1 } ) = ( u , 0 )$ and $( u _ { 2 } , v _ { 2 } ) = ( 0 , v )$ . Then

$$
H _ { L , \theta \beta } ( y ^ { * } ) [ u , v ] = 2 \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } A _ { u } B _ { v } \big ] \: .
$$

We show this expectation is zero. Since $v \in T _ { \beta ^ { * } } \mathbb { S } ^ { d - 1 }$ , we have $v \perp \beta ^ { * }$ . For each $i ,$ the pair

$$
G _ { i } = x ^ { ( i ) } \cdot \beta ^ { * } , \qquad H _ { i } ( v ) = x ^ { ( i ) } \cdot v
$$

is jointly Gaussian with covariance

$$
\mathbb { E } [ G _ { i } H _ { i } ( v ) ] = \langle \beta ^ { * } , v \rangle = 0 .
$$

Hence $G _ { i }$ and $H _ { i } ( v )$ are independent. Moreover, conditional on $( G _ { 1 } , \ldots , G _ { d } )$ , the variables $H _ { i } ( v )$ are centered Gaussian and independent across i. Therefore

$$
\mathbb { E } [ B _ { v } \mid G _ { 1 } , \ldots , G _ { d } ] = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \phi ^ { \prime } ( G _ { i } ) \mathbb { E } [ H _ { i } ( v ) \mid G _ { 1 } , \ldots , G _ { d } ] = 0 .
$$

Since $\psi ^ { \prime } ( S ) ^ { 2 } A _ { u }$ is measurable with respect to $\sigma ( G _ { 1 } , \ldots , G _ { d } )$ , we obtain

$$
\mathbb { E } [ \psi ^ { \prime } ( S ) ^ { 2 } A _ { u } B _ { v } ] = \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } A _ { u } \mathbb { E } [ B _ { v } \mid G _ { 1 } , \ldots , G _ { d } ] \big ] = 0 .
$$

Thus we have (65), the θβ-block:

$$
H _ { L , \theta \beta } ( y ^ { * } ) [ u , v ] = 0 .
$$

Finally, take $u _ { 1 } = u _ { 2 } = 0$ in (69). Then

$$
H _ { L , \beta \beta } ( y ^ { * } ) [ v _ { 1 } , v _ { 2 } ] = 2 \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } B _ { v _ { 1 } } B _ { v _ { 2 } } \big ] \: .
$$

Conditioning again on $G : = ( G _ { 1 } , \ldots , G _ { d } )$

$$
B _ { v _ { 1 } } B _ { v _ { 2 } } = \sum _ { i , j = 1 } ^ { d } \theta _ { i } ^ { * } \theta _ { j } ^ { * } \phi ^ { \prime } ( G _ { i } ) \phi ^ { \prime } ( G _ { j } ) H _ { i } ( v _ { 1 } ) H _ { j } ( v _ { 2 } ) .
$$

For $i \neq j ,$ conditional independence and centering give

$$
\mathbb { E } [ H _ { i } ( v _ { 1 } ) H _ { j } ( v _ { 2 } ) \mid G ] = 0 .
$$

For $i = j ,$ since $v _ { 1 } , v _ { 2 } \perp \beta ^ { * }$

$$
\mathbb { E } [ H _ { i } ( v _ { 1 } ) H _ { i } ( v _ { 2 } ) \mid G ] = \langle v _ { 1 } , v _ { 2 } \rangle .
$$

Hence

$$
\mathbb { E } [ B _ { v _ { 1 } } B _ { v _ { 2 } } \mid G ] = \langle v _ { 1 } , v _ { 2 } \rangle \sum _ { i = 1 } ^ { d } ( \theta _ { i } ^ { * } ) ^ { 2 } \phi ^ { \prime } ( G _ { i } ) ^ { 2 } .
$$

Because $\psi ^ { \prime } ( S ) ^ { 2 }$ ψ′(S)2 is G-measurable,

$$
\mathbb { E } [ \psi ^ { \prime } ( S ) ^ { 2 } B _ { v _ { 1 } } B _ { v _ { 2 } } ] = \langle v _ { 1 } , v _ { 2 } \rangle \sum _ { i = 1 } ^ { d } ( \theta _ { i } ^ { * } ) ^ { 2 } \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } \phi ^ { \prime } ( G _ { i } ) ^ { 2 } \big ] \: .
$$

Therefore we have the final $\beta \beta \cdot$ block in (66):

$$
H _ { L , \beta \beta } ( y ^ { * } ) [ v _ { 1 } , v _ { 2 } ] = 2 \langle v _ { 1 } , v _ { 2 } \rangle \sum _ { i = 1 } ^ { d } ( \theta _ { i } ^ { * } ) ^ { 2 } \mathbb { E } \big [ \psi ^ { \prime } ( S ) ^ { 2 } \phi ^ { \prime } ( G _ { i } ) ^ { 2 } \big ] \: .
$$

Combining the $\theta \theta \cdot$ -block, the vanishing mixed block, and the $\beta \beta$ -block with $u_{1} = u_{2} = u, v_{1} =$ $v _ { 2 } = v ,$ gives the final quadratic formula. This completes the proof. □

**Stein inputs for the teacher Hessian.** We next state the two blockwise teacher-level comparisons used below. Their proofs are deferred to Subsection E.1.

**Lemma C.12** (Teacher Hessian comparison). Let

$$
A _ { \psi } : = \mathbb { E } [ \psi ^ { \prime } ( G ) ^ { 2 } ] , \qquad B _ { \phi } : = \mathbb { E } [ \phi ^ { \prime } ( G ) ^ { 2 } ] = \kappa ^ { \prime } ( 1 ) , \qquad \lambda _ { \theta } : = 2 A _ { \psi } , \qquad \lambda _ { \beta } : = 2 A _ { \psi } B _ { \phi } .
$$

Under the regularity assumptions of Lemma E.4 and Lemma $E . \delta ,$ there exists $C _ { * } > 0 ,$ , independent of $d ,$ such that

$$
\operatorname* { s u p } _ { \| \xi \| = 1 } \left| \operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ \xi , \xi ] - \operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ \xi , \xi ] \right| \leq C _ { * } \| \theta ^ { * } \| _ { \infty } .\tag{70}
$$

Moreover,

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] = \lambda _ { \theta } \| u \| ^ { 2 } + \lambda _ { \beta } \| v \| ^ { 2 } .\tag{71}
$$

Proof. Let

$$
\xi = ( u , v ) \in T _ { y ^ { * } } \mathcal { M } , \qquad \| \xi \| ^ { 2 } = \| u \| ^ { 2 } + \| v \| ^ { 2 } .
$$

First, the Gaussian teacher Hessian formula follows from the explicit Gaussian loss:

$$
L _ { G } ( \theta , \beta ) = 2 \sum _ { k \geq 1 } \alpha _ { k } ^ { 2 } \left( 1 - ( \kappa ( \rho ) \chi ) ^ { k } \right) .
$$

At $y ^ { * }$ , tangent geodesics satisfy

$$
\chi ^ { \prime \prime } ( 0 ) = - \| u \| ^ { 2 } , \qquad \rho ^ { \prime \prime } ( 0 ) = - \| v \| ^ { 2 } , \qquad \chi ^ { \prime } ( 0 ) = \rho ^ { \prime } ( 0 ) = 0 .
$$

Therefore

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ ( u , v ) , ( u , v ) ] = \lambda _ { \theta } \| u \| ^ { 2 } + \lambda _ { \beta } \| v \| ^ { 2 } ,
$$

with

$$
\lambda _ { \theta } = 2 \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } = 2 A _ { \psi } , \qquad \lambda _ { \beta } = 2 \kappa ^ { \prime } ( 1 ) \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } = 2 A _ { \psi } B _ { \phi } .
$$

For the true loss, decompose the Hessian into blocks. By Lemma C.11,

$$
H _ { L , \theta \beta } ( y ^ { * } ) = 0 .
$$

The same geodesic computation above gives

$$
H _ { L _ { G } , \theta \beta } ( y ^ { * } ) = 0 .
$$

For the θθ-block, Lemma E.4 at $( \theta , \beta ) = ( \theta ^ { * } , \beta ^ { * } )$ gives

$$
| H _ { L , \theta \theta } ( y ^ { * } ) [ u , u ] - H _ { L _ { G } , \theta \theta } ( y ^ { * } ) [ u , u ] | \leq C _ { \theta } \| \theta ^ { * } \| _ { \infty } \| u \| ^ { 2 } .
$$

For the $\beta \beta \cdot$ -block, Lemma E.6 gives

$$
\begin{aligned} { \left| H _ { L , \beta \beta } ( y ^ { * } ) [ v , v ] - H _ { L _ { G } , \beta \beta } ( y ^ { * } ) [ v , v ] \right| \leq C _ { \beta } \| \theta ^ { * } \| _ { \infty } \| v \| ^ { 2 } . } \\ \end{aligned}
$$

Combining the three block estimates,

$$
\begin{aligned} { | H _ { L } ( y ^ { * } ) [ \xi , \xi ] - H _ { L _ { G } } ( y ^ { * } ) [ \xi , \xi ] | \leq ( C _ { \theta } + C _ { \beta } ) \| \theta ^ { * } \| _ { \infty } ( \| u \| ^ { 2 } + \| v \| ^ { 2 } ) . } \\ \end{aligned}
$$

Taking $\| \xi \| = 1$ and setting $C _ { * } : = C _ { \theta } + C _ { \beta }$ proves the claim.

**Lemma C.13** (Uniform Hessian continuity near the teacher). Assume $\psi \in C _ { b } ^ { 3 } ( \mathbb { R } )$ , and assume that $\phi \in C ^ { 3 } ( \mathbb { R } )$ satisfies

$$
\operatorname* { m a x } _ { 0 \leq j \leq 3 } \mathbb { E } \left[ ( 1 + | G | ) ^ { 1 2 } | \phi ^ { ( j ) } ( G ) | ^ { 1 2 } \right] < \infty , \qquad G \sim N ( 0 , 1 ) .
$$

Assume also

$$
\mathbb { E } [ \phi ( G ) ] = 0 , \qquad \mathbb { E } [ \phi ( G ) ^ { 2 } ] = 1 .
$$

Then there exist constants $r _ { 0 } > 0$ and $C _ { 3 } > 0 ,$ independent of d, such that for every y $\in \mathcal { U } _ { r _ { 0 } } ,$

$$
\left\| P _ { y \to y ^ { * } } \operatorname { H e s s } _ { \mathcal { M } } L ( y ) P _ { y ^ { * } \to y } - \operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) \right\| _ { \operatorname { o p } } \leq C _ { 3 } \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) .\tag{72}
$$

Here $P _ { y \rightarrow y ^ { * } }$ denotes parallel transport along the minimizing product geodesic from y to $y ^ { * }$ .

Proof. It is enough to prove that the covariant derivative of the Hessian is uniformly bounded on a fixed product cap. Indeed, let $\gamma : [ 0 , \ell ] \to \mathcal { M }$ be the minimizing product geodesic from $y ^ { * } \; \mathrm { t o } \; y$ parametrized by arclength, so that

$$
\ell = \mathrm { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) .
$$

Let $\xi _ { 0 } \in T _ { y ^ { * } } \mathcal { M }$ be a unit vector, and let $\xi _ { t }$ be its parallel transport along $\gamma .$ Then

$$
\frac { d } { d t } \operatorname { H e s s } _ { \mathcal { M } } L ( \gamma ( t ) ) [ \xi _ { t } , \xi _ { t } ] = ( \nabla \operatorname { H e s s } _ { \mathcal { M } } L ) ( \gamma ( t ) ) [ \dot { \gamma } ( t ) , \xi _ { t } , \xi _ { t } ] .
$$

Thus, if

$$
\operatorname* { s u p } _ { \gamma ( t ) \in \mathcal { U } _ { r _ { 0 } } } \operatorname* { s u p } _ { \| \zeta \| = \| \xi \| = 1 } | ( \nabla \operatorname { H e s s } _ { \mathcal { M } } L ) ( \gamma ( t ) ) [ \zeta , \xi , \xi ] | \leq C _ { 3 } ,
$$

then integration along γ gives the desired transported-Hessian Lipschitz bound.

We prove this uniform bound. Write

$$
s _ { y } ( x ) : = \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ( x ^ { ( i ) } \cdot \beta ) , \qquad s _ { * } ( x ) : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \phi ( x ^ { ( i ) } \cdot \beta ^ { * } ) ,
$$

so that

$$
L ( y ) = \mathbb { E } \left[ \big ( \psi ( s _ { y } ( x ) ) - \psi ( s _ { * } ( x ) ) \big ) ^ { 2 } \right] .
$$

Let $y _ { t } = ( \theta _ { t } , \beta _ { t } )$ be any unit-speed product geodesic contained in $\mathcal { U } _ { r _ { 0 } } ,$ , and set

$$
s _ { t } : = s _ { y _ { t } } ( x ) .
$$

We first record the basic moment estimate

$$
\operatorname* { s u p } _ { t } \left( \| \dot { s } _ { t } \| _ { L ^ { 6 } } + \| \ddot { s } _ { t } \| _ { L ^ { 3 } } + \| s _ { t } ^ { ( 3 ) } \| _ { L ^ { 1 } } \right) \leq C ,\tag{73}
$$

where $C$ is independent of d and of the chosen unit-speed product geodesic.

To prove (73), observe that

$$
s _ { t } = \sum _ { i = 1 } ^ { d } \theta _ { t , i } \phi ( U _ { t , i } ) , \qquad U _ { t , i } : = x ^ { ( i ) } \cdot \beta _ { t } .
$$

Along a unit-speed spherical geodesic,

$$
\| \dot { \theta } _ { t } \| + \| \ddot { \theta } _ { t } \| + \| \theta _ { t } ^ { ( 3 ) } \| \leq C , \qquad \| \dot { \beta } _ { t } \| + \| \ddot { \beta } _ { t } \| + \| \beta _ { t } ^ { ( 3 ) } \| \leq C .
$$

Moreover,

$$
\begin{aligned} { \dot { U } _ { t , i } = x ^ { ( i ) } \cdot \dot { \beta } _ { t } , \qquad \ddot { U } _ { t , i } = x ^ { ( i ) } \cdot \ddot { \beta } _ { t } , \qquad U _ { t , i } ^ { ( 3 ) } = x ^ { ( i ) } \cdot \beta _ { t } ^ { ( 3 ) } . } \\ \end{aligned}
$$

The variables coming from distinct blocks i are independent, and each block has moments bounded uniformly in t. Differentiating

$$
\theta _ { t , i } \phi ( U _ { t , i } )
$$

up to order three gives a finite sum of terms whose coefficient vectors have uniformly bounded $\ell _ { 2 }$ -norm and whose block variables have uniformly bounded moments by the assumptions on $\phi .$

The only point that needs care is centering. For each $i ,$

$$
\mathbb { E } [ \phi ( U _ { t , i } ) ] = \mathbb { E } [ \phi ( G ) ] = 0
$$

for every t, because $U _ { t , i } \sim N ( 0 , 1 )$ . Differentiating this identity in t shows that the differentiated block variables appearing in $\dot { s } _ { t } , \ddot { s } _ { t } , s _ { t } ^ { ( 3 ) }$ are centered. Therefore Rosenthal’s inequality applies to each differentiated sum and gives the bounds in (73), uniformly in d.

Now define

$$
R _ { t } : = \psi ( s _ { t } ) - \psi ( s _ { * } ) .
$$

Since $\psi$ and its derivatives up to order three are bounded,

$$
\dot { R } _ { t } = \psi ^ { \prime } ( s _ { t } ) \dot { s } _ { t } ,
$$

$$
\ddot { R } _ { t } = \psi ^ { \prime \prime } ( s _ { t } ) \dot { s } _ { t } ^ { 2 } + \psi ^ { \prime } ( s _ { t } ) \ddot { s } _ { t } ,
$$

and

$$
R _ { t } ^ { ( 3 ) } = \psi ^ { ( 3 ) } ( s _ { t } ) \dot { s } _ { t } ^ { 3 } + 3 \psi ^ { \prime \prime } ( s _ { t } ) \dot { s } _ { t } \ddot { s } _ { t } + \psi ^ { \prime } ( s _ { t } ) s _ { t } ^ { ( 3 ) } .
$$

Since $L ( y _ { t } ) = \mathbb { E } [ R _ { t } ^ { 2 } ]$ ,

$$
\frac { d ^ { 3 } } { d t ^ { 3 } } L ( y _ { t } ) = 2 \mathbb { E } \left[ 3 \dot { R } _ { t } \ddot { R } _ { t } + R _ { t } R _ { t } ^ { ( 3 ) } \right] .
$$

Using the boundedness of $\psi , \psi ^ { \prime } , \psi ^ { \prime \prime } , \psi ^ { ( 3 ) }$ , together with (73) and Hölder’s inequality, we obtain

$$
\operatorname* { s u p } _ { t } \left| \frac { d ^ { 3 } } { d t ^ { 3 } } L ( y _ { t } ) \right| \leq C .
$$

The same argument, applied to geodesic variations and then polarized, gives

$$
\operatorname* { s u p } _ { y \in \mathcal { U } _ { r _ { 0 } } } \operatorname* { s u p } _ { \| \zeta \| = \| \xi \| = 1 } \left| ( \nabla \operatorname { H e s s } _ { \mathcal { M } } L ) ( y ) [ \zeta , \xi , \xi ] \right| \leq C .
$$

Equivalently, the transported Hessian is C-Lipschitz along every minimizing product geodesic in $\mathcal { U } _ { r _ { 0 } }$ Integrating this bound along the geodesic from $y ^ { * }$ to y gives

$$
\left\| P _ { y \to y ^ { * } } \operatorname { H e s s } _ { \mathcal { M } } L ( y ) P _ { y ^ { * } \to y } - \operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) \right\| _ { \operatorname { o p } } \leq C \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) .
$$

This proves the lemma, with $C _ { 3 } = C$

**Lemma C.14** (True local product strong convexity). Assume the teacher Hessian comparison of Lemma C.12 and the uniform Hessian continuity of Lemma C.13. On the random-spherical delocalization event of Lemma C.1, so that

$$
\| \theta ^ { * } \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } ,
$$

there exist constants $r _ { \mathrm { l o c } } > 0$ and $\mu _ { \mathrm { l o c } } > 0$ , independent of d, such that for all sufficiently large d and every $y \in \mathcal { U } _ { r _ { \mathrm { l o c } } } ,$

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ) \succeq \mu _ { \operatorname { l o c } } I .\tag{74}
$$

Proof. Let

$$
\lambda _ { 0 } : = \operatorname* { m i n } \{ \lambda _ { \theta } , \lambda _ { \beta } \} = 2 A _ { \psi } \operatorname* { m i n } \{ 1 , B _ { \phi } \} .
$$

By the information-exponent-one assumptions, $A _ { \psi } > 0$ and $B _ { \phi } > 0 ,$ , so $\lambda _ { 0 } > 0$

By Lemma C.12, for every $\xi \in T _ { y ^ { * } } \mathcal { M }$

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ \xi , \xi ] \geq \operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ \xi , \xi ] - C _ { * } \| \theta ^ { * } \| _ { \infty } \| \xi \| ^ { 2 } .
$$

Since by Lemma C.10

$$
\operatorname { H e s s } _ { \mathcal { M } } L _ { G } ( y ^ { * } ) [ \xi , \xi ] \geq \lambda _ { 0 } \| \xi \| ^ { 2 } ,
$$

we obtain

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ \xi , \xi ] \geq \left( \lambda _ { 0 } - C _ { * } \| \theta ^ { * } \| _ { \infty } \right) \| \xi \| ^ { 2 } .
$$

By Lemma C.1,

$$
\| \theta ^ { * } \| _ { \infty } \leq C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } .
$$

Hence, for all sufficiently large d,

$$
C _ { * } \| \theta ^ { * } \| _ { \infty } \leq C _ { * } C _ { K } \sqrt { \frac { \operatorname { l o g } d } { d } } \leq \frac { \lambda _ { 0 } } { 4 } .
$$

Hence

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) \succeq \frac { 3 \lambda _ { 0 } } { 4 } I .
$$

Now choose

$$
r _ { \operatorname { l o c } } \leq r _ { 0 } \qquad \mathtt { a n d } \qquad C _ { 3 } r _ { \operatorname { l o c } } \leq \frac { \lambda _ { 0 } } { 4 } .
$$

Let $y \in \mathcal { U } _ { r _ { \mathrm { l o c } } }$ , and let $\xi \in T _ { y } \mathcal { M }$ be a unit tangent vector. Parallel transport $\xi$ to $T _ { y ^ { * } } \mathcal { M } ,$ , writing

$$
\widetilde { \xi } : = P _ { y \to y ^ { * } } \xi .
$$

Then $\| \tilde { \xi } \| = 1$ . By Lemma C.13,

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ) [ \xi , \xi ] \geq \operatorname { H e s s } _ { \mathcal { M } } L ( y ^ { * } ) [ \widetilde { \xi } , \widetilde { \xi } ] - C _ { 3 } \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) .
$$

Since $y \in \mathcal { U } _ { r _ { \mathrm { l o c } } } ,$

$$
\operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) \leq r _ { \operatorname { l o c } } .
$$

Therefore

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ) [ \xi , \xi ] \geq \frac { 3 \lambda _ { 0 } } { 4 } - C _ { 3 } r _ { \operatorname { l o c } } \geq \frac { \lambda _ { 0 } } { 2 } .
$$

Thus the lemma holds with

$$
\mu _ { \mathrm { l o c } } : = \frac { \lambda _ { 0 } } { 2 } .
$$

**Strong Recovery Dynamics.**

**Lemma C.15** (Local contraction under product strong convexity). Let $\mathcal { M } = \mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 }$ equipped with the product Riemannian metric, and let $y ^ { * } = \check { ( } \theta ^ { * } , \beta ^ { * } ) \; \dot { \in } \; \mathcal { M } .$ . Fix $r \in ( 0 , \pi / 2 )$ and suppose $L : { \mathcal { M } } \stackrel { \cdot } { \to } \mathbb { R } \; { \it i s } \; C ^ { 2 }$ and satisfies

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ) \succeq \mu I \qquad \mathit { f o r \: a l l } \: y \in \mathcal { U } _ { r } : = \{ y \in \mathcal { M } : \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) \leq r \} ,
$$

for some $\mu > 0$ (Lemma $C . I 4 ,$ with $r = r _ { \mathrm { l o c } } \; a n d \; \mu = \mu _ { \mathrm { l o c } } ) ,$ , and that $y ^ { * }$ is a critical point of $L , i . e .$ $\dot { \nabla } _ { \mathcal { M } } L ( y ^ { * } ) = 0 .$

Let $y _ { t }$ be the population gradient flow

$$
\dot { y _ { t } } = - \nabla _ { \mathcal { M } } L ( y _ { t } ) , \qquad y _ { t _ { 0 } } \in \mathcal { M } , \qquad \operatorname { d i s t } _ { \mathcal { M } } ( y _ { t _ { 0 } } , y ^ { * } ) \leq r / 2 .
$$

Then $y _ { t } \in \mathcal { U } _ { r }$ for all $t \geq t _ { 0 } ,$ and

$$
\operatorname { d i s t } _ { \mathcal { M } } ( y _ { t } , y ^ { * } ) ^ { 2 } \leq e ^ { - 2 \mu ( t - t _ { 0 } ) } \operatorname { d i s t } _ { \mathcal { M } } ( y _ { t _ { 0 } } , y ^ { * } ) ^ { 2 } .\tag{75}
$$

Proof. Write

$$
D _ { t } : = \operatorname { d i s t } _ { \mathcal { M } } ( y _ { t } , y ^ { * } ) , \qquad E _ { t } : = \frac { 1 } { 2 } D _ { t } ^ { 2 } .
$$

Since $r < \pi / 2$ , every point $y = ( \theta , \beta ) \in \mathcal { U } _ { r }$ satisfies

$$
\operatorname { d i s t } _ { \mathbb { S } } ( \theta , \theta ^ { * } ) < \pi / 2 , \qquad \operatorname { d i s t } _ { \mathbb { S } } ( \beta , \beta ^ { * } ) < \pi / 2 .
$$

Thus neither component is antipodal to its target. Hence the minimizing geodesic from $y$ to $y ^ { * }$ is unique and is obtained by taking the componentwise minimizing geodesics on the two spheres. In particular, $\mathrm { L o g } _ { y } ( y ^ { * } )$ is well-defined, and

$$
\| \operatorname { L o g } _ { y } ( y ^ { * } ) \| = \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) .
$$

Moreover, $\operatorname { i f } \gamma : [ 0 , 1 ] \to { \mathcal { M } }$ is this minimizing product geodesic from y to $y ^ { * }$ , then

$$
\operatorname { d i s t } _ { \mathcal { M } } ( \gamma ( s ) , y ^ { * } ) = ( 1 - s ) \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) ,
$$

so $\gamma ( s ) \in \mathcal { U } _ { r }$ whenever $y \in \mathcal { U } _ { r }$

Define the exit time

$$
\tau : = \operatorname* { i n f } \{ t \geq t _ { 0 } : \; D _ { t } > r \} .
$$

For $t \in [ t _ { 0 } , \tau )$ , we have $y _ { t } \in \mathcal { U } _ { r }$ . We will prove

$$
\frac { d } { d t } E _ { t } \leq - 2 \mu E _ { t } \qquad \mathsf { f o r \; a l l } \; t \in [ t _ { 0 } , \tau ) .
$$

Once this is shown, Gronwall gives

$$
E _ { t } \leq e ^ { - 2 \mu ( t - t _ { 0 } ) } E _ { t _ { 0 } } \qquad \mathrm { f o r } \; \mathrm { a l l } \; t \in [ t _ { 0 } , \tau ) .
$$

Since $D _ { t _ { 0 } } \leq r / 2 ,$ this implies $D _ { t } \leq r / 2 \; \mathrm { o n } \; [ t _ { 0 } , \tau ) . \; \mathrm { I f } \; \tau < \infty$ , then by continuity $D _ { \tau } \leq r / 2 < r ,$ contradicting the definition of τ . Hence $\tau = \infty$ , and the trajectory stays in $\mathcal { U } _ { r }$ for all $t \geq t _ { 0 }$ It remains to prove the differential inequality. Fix $t < \tau ,$ , and let $\gamma : [ 0 , 1 ] \to \mathcal { M }$ be the minimizing geodesic from $y _ { t }$ to $y ^ { * }$ , parametrized with constant speed:

$$
\gamma ( 0 ) = y _ { t } , \qquad \gamma ( 1 ) = y ^ { * } , \qquad \| \gamma ^ { \prime } ( s ) \| \equiv D _ { t } .
$$

Then

$$
\gamma ^ { \prime } ( 0 ) = \operatorname { L o g } _ { y _ { t } } ( y ^ { * } ) .
$$

Set

$$
\varphi ( s ) : = L ( \gamma ( s ) ) .
$$

Since $\gamma$ is a geodesic,

$$
\varphi ^ { \prime \prime } ( s ) = \operatorname { H e s s } _ { \mathcal { M } } L ( \gamma ( s ) ) [ \gamma ^ { \prime } ( s ) , \gamma ^ { \prime } ( s ) ] .
$$

The geodesic remains in $\mathcal { U } _ { r }$ , so the Hessian lower bound gives

$$
\varphi ^ { \prime \prime } ( s ) \geq \mu \| \gamma ^ { \prime } ( s ) \| ^ { 2 } = \mu D _ { t } ^ { 2 } .
$$

Integrating from 0 to 1,

$$
\varphi ^ { \prime } ( 1 ) - \varphi ^ { \prime } ( 0 ) \geq \mu D _ { t } ^ { 2 } .
$$

Because $y ^ { * }$ is critical,

$$
\varphi ^ { \prime } ( 1 ) = \langle \nabla _ { \mathcal { M } } L ( y ^ { * } ) , \gamma ^ { \prime } ( 1 ) \rangle = 0 .
$$

Therefore

$$
\varphi ^ { \prime } ( 0 ) \leq - \mu D _ { t } ^ { 2 } .
$$

But

Thus

$$
\varphi ^ { \prime } ( 0 ) = \left\langle \nabla _ { \mathcal { M } } L ( y _ { t } ) , \operatorname { L o g } _ { y _ { t } } ( y ^ { * } ) \right\rangle .
$$

$$
\left\langle \nabla _ { \mathcal { M } } L ( y _ { t } ) , \operatorname { L o g } _ { y _ { t } } ( y ^ { * } ) \right\rangle \leq - \mu D _ { t } ^ { 2 } .
$$

Finally, the first-variation formula for the squared distance gives

$$
\frac { d } { d t } E _ { t } = - \left\langle \dot { y } _ { t } , \operatorname { L o g } _ { y _ { t } } ( y ^ { * } ) \right\rangle .
$$

Since $\dot { y } _ { t } = - \nabla _ { \mathcal { M } } L ( y _ { t } )$

$$
\frac { d } { d t } E _ { t } = \left\langle \nabla _ { \mathcal { M } } L ( y _ { t } ) , \operatorname { L o g } _ { y _ { t } } ( y ^ { * } ) \right\rangle \leq - \mu D _ { t } ^ { 2 } = - 2 \mu E _ { t } .
$$

This proves the desired differential inequality, and hence the contraction estimate.

**Theorem C.16** (Continuous-time strong recovery). Assume the weak-recovery conclusion of Lemma C.8, together with the assumptions of Lemmas C.3 and C.4. Assume also the regularity and incoherence assumptions under which Lemmas C.12, C.13, C.14, and C.15 hold.

Let $y _ { t } \: : = \: ( \theta _ { t } , \beta _ { t } ) \: \in \: \mathcal { M } \: : = \: \mathbb { S } ^ { d - 1 } \: \times \: \mathbb { S } ^ { d - 1 } , \quad y ^ { * } \: : = \: ( \theta ^ { * } , \beta ^ { * } )$ , and write $R _ { t } \: : = \: \operatorname { d i s t } _ { \mathcal { M } } ( y _ { t } , y ^ { * } )$ Then there exist constants $r _ { \mathrm { l o c } } > 0 , \quad \mu _ { \mathrm { l o c } } > 0 , \quad C _ { \mathrm { l o c } } < \infty ,$ , independent of $d ,$ such that for all sufficiently large $d ,$ on the favorable initialization event of (A4), there exists a time $t _ { \mathrm { l o c } } \leq C _ { \mathrm { l o c } }$ log d for which

$$
R _ { t _ { \mathrm { l o c } } } ^ { 2 } \leq \frac { r _ { \mathrm { l o c } } ^ { 2 } } { 8 } .\tag{76}
$$

Moreover, for every $t \geq t _ { \mathrm { l o c } }$ ,

$$
R _ { t } ^ { 2 } \leq e ^ { - 2 \mu _ { \mathrm { l o c } } ( t - t _ { \mathrm { l o c } } ) } R _ { t _ { \mathrm { l o c } } } ^ { 2 } .
$$

Consequently,

$$
( 1 - \chi _ { t } ) + ( 1 - \rho _ { t } ) \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 1 6 } e ^ { - 2 \mu _ { \operatorname { l o c } } ( t - t _ { \operatorname { l o c } } ) } .
$$

In particular, there exists $\varepsilon _ { 0 } > 0 ,$ independent of d, such that for every $\varepsilon \in ( 0 , \varepsilon _ { 0 } )$

$$
\operatorname* { m i n } \{ \chi _ { t } , \rho _ { t } \} \geq 1 - \varepsilon\tag{77}
$$

whenever

$$
t \geq C \log d + C \log ( 1 / \varepsilon ) ,
$$

where $C < \infty$ is independent of d and $\varepsilon .$

Proof. By Lemma C.14, there exist constants $r _ { \mathrm { l o c } } > 0$ and $\mu _ { \mathrm { l o c } } > 0 ,$ , independent of d, such that for all sufficiently large d,

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ) \succeq \mu _ { \operatorname { l o c } } I \qquad \operatorname { f o r \: e v e r y } \: y \in \mathcal { U } _ { r _ { \operatorname { l o c } } } : = \{ y \in \mathcal { M } : \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) \leq r _ { \operatorname { l o c } } \} .
$$

After shrinking $r _ { \mathrm { l o c } } ,$ if necessary, we may assume

$$
r _ { \mathrm { l o c } } < \frac { \pi } { 2 } .
$$

The same Hessian lower bound remains valid on the smaller neighborhood.

Apply Lemma C.9 with this value of $r _ { \mathrm { l o c } }$ . On the favorable event of Lemma C.8, it gives a time $t _ { \mathrm { l o c } }$ satisfying

$$
t _ { \mathrm { l o c } } \leq t _ { \mathrm { e s c } } + C _ { \mathrm { i n } } ,
$$

where $C _ { \mathrm { i n } } < \infty$ is independent of $d ,$ and

$$
\rho _ { t _ { \operatorname { l o c } } } \geq \operatorname { c o s } ( r _ { \operatorname { l o c } } / 4 ) , \qquad \chi _ { t _ { \operatorname { l o c } } } \geq \operatorname { c o s } ( r _ { \operatorname { l o c } } / 4 ) .
$$

Equivalently

$$
R _ { t _ { \mathrm { l o c } } } ^ { 2 } = \mathrm { d i s t } _ { \mathcal { M } } ( y _ { t _ { \mathrm { l o c } } } , y ^ { * } ) ^ { 2 } \leq \frac { r _ { \mathrm { l o c } } ^ { 2 } } { 8 } ,
$$

which proves (76). Since Lemma C.8 gives

$$
t _ { \operatorname { e s c } } \leq C _ { \operatorname { e s c } } \operatorname { l o g } d ,
$$

we have, for d $l \geq e ,$

$$
t _ { \operatorname { l o c } } \leq C _ { \operatorname { e s c } } \operatorname { l o g } d + C _ { \operatorname { i n } } \leq ( C _ { \operatorname { e s c } } + C _ { \operatorname { i n } } ) \operatorname { l o g } d .
$$

Thus the claimed bound holds with

$$
C _ { \mathrm { l o c } } : = C _ { \mathrm { e s c } } + C _ { \mathrm { i n } } .
$$

Next, observe that $y ^ { * }$ is a critical point of L. Indeed, at the planted pair the residual vanishes pointwise, so

$$
L ( y ^ { * } ) = 0 .
$$

Since $L \geq 0 , y ^ { * }$ is a global minimizer of L, and therefore

$$
\nabla _ { \mathcal { M } } L ( y ^ { * } ) = 0 .
$$

The entry estimate gives

$$
R _ { t _ { \operatorname { l o c } } } \leq \frac { r _ { \operatorname { l o c } } } { 2 \sqrt { 2 } } < \frac { r _ { \operatorname { l o c } } } { 2 } .
$$

Hence we may apply Lemma C.15 with

$$
r = r _ { \mathrm { l o c } } , \qquad \mu = \mu _ { \mathrm { l o c } } , \qquad t _ { 0 } = t _ { \mathrm { l o c } } .
$$

It follows that the trajectory remains in $\mathcal { U } _ { r _ { \mathrm { l o c } } }$ for all $t \geq t _ { \mathrm { l o c } }$ , and that

$$
R _ { t } ^ { 2 } \leq e ^ { - 2 \mu _ { \operatorname { l o c } } ( t - t _ { \operatorname { l o c } } ) } R _ { t _ { \operatorname { l o c } } } ^ { 2 } \qquad \operatorname { f o r \: e v e r y } \: t \geq t _ { \operatorname { l o c } } .
$$

We now convert the product-manifold distance decay into overlap decay. Since $\chi _ { t }   =   \langle \theta _ { t } , \theta ^ { * } \rangle   =$ cos $\overline { { ( \operatorname { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \theta _ { t } , \theta ^ { * } ) ) } }$ , and $\rho _ { t } \: = \: \langle \beta _ { t } , \beta ^ { * } \rangle \: = \: \operatorname { c o s } \left( \operatorname { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \beta _ { t } , \beta ^ { * } ) \right)$ , the elementary bound $1 -$ cos $\begin{array} { r l } { x \leq \frac { x ^ { 2 } } { 2 } } & { { } ( x \geq 0 ) } \end{array}$ gives

$$
1 - \chi _ { t } \leq \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \theta _ { t } , \theta ^ { * } ) ^ { 2 } ,
$$

and

$$
1 - \rho _ { t } \leq \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } ^ { d - 1 } } ( \beta _ { t } , \beta ^ { * } ) ^ { 2 } .
$$

Summing these two estimates and using the product metric, we have

$$
( 1 - \chi _ { t } ) + ( 1 - \rho _ { t } ) \leq \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathcal { M } } ( y _ { t } , y ^ { * } ) ^ { 2 } = \frac { 1 } { 2 } R _ { t } ^ { 2 } .
$$

Therefore,

$$
( 1 - \chi _ { t } ) + ( 1 - \rho _ { t } ) \leq \frac { 1 } { 2 } e ^ { - 2 \mu _ { \operatorname { l o c } } ( t - t _ { \operatorname { l o c } } ) } R _ { t _ { \operatorname { l o c } } } ^ { 2 } .
$$

Using 76 that we proved, we obtain

$$
( 1 - \chi _ { t } ) + ( 1 - \rho _ { t } ) \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 1 6 } e ^ { - 2 \mu _ { \operatorname { l o c } } ( t - t _ { \operatorname { l o c } } ) } .
$$

Finally, set

$$
\varepsilon _ { 0 } : = \frac { r _ { \mathrm { l o c } } ^ { 2 } } { 1 6 } .
$$

Let $\varepsilon \in ( 0 , \varepsilon _ { 0 } )$ . If

$$
\frac { r _ { \operatorname { l o c } } ^ { 2 } } { 1 6 } e ^ { - 2 \mu _ { \operatorname { l o c } } ( t - t _ { \operatorname { l o c } } ) } \leq \varepsilon ,
$$

then

$$
( 1 - \chi _ { t } ) + ( 1 - \rho _ { t } ) \leq \varepsilon .
$$

Since both summands are nonnegative, this implies

$$
1 - \chi _ { t } \leq \varepsilon , \qquad 1 - \rho _ { t } \leq \varepsilon ,
$$

and hence we arrive at (77):

$$
\operatorname* { m i n } \{ \chi _ { t } , \rho _ { t } \} \geq 1 - \varepsilon .
$$

The displayed exponential condition is equivalent to

$$
t - t _ { \operatorname { l o c } } \geq \frac { 1 } { 2 \mu _ { \operatorname { l o c } } } \operatorname { l o g } \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 1 6 \varepsilon } .
$$

Using $t _ { \mathrm { l o c } } \leq C _ { \mathrm { l o c } }$ log d, we conclude that

$$
\operatorname* { m i n } \{ \chi _ { t } , \rho _ { t } \} \geq 1 - \varepsilon
$$

whenever

$$
t \geq C _ { \operatorname { l o c } } \operatorname { l o g } d + \frac { 1 } { 2 \mu _ { \operatorname { l o c } } } \operatorname { l o g } \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 1 6 \varepsilon } .
$$

Since $r _ { \mathrm { l o c } }$ and $\mu _ { \mathrm { l o c } }$ are fixed constants independent of d and ε, this is of the form

$$
t \geq C \log d + C \log ( 1 / \varepsilon ) ,
$$

for a constant $C < \infty$ independent of d and ε. This proves the theorem.

## D Proof of Discrete-Time Online SGD Dynamics

We now move to analyze the learning dynamics under SGD discretization.

## D.1 Weak Recovery Setups

**Assumption D.1** (SGD regime and initialization for weak recovery). Fix $0 < \varepsilon \leq \varepsilon _ { * }$ . Consider online blockwise spherical SGD on $\mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 }$ follows (3). The horizon and step-size follows

$$
T \delta \leq C _ { T } \operatorname { l o g } d , \qquad \delta \leq \frac { c _ { 0 } \varepsilon } { d \operatorname { l o g } d } , \qquad 0 < \varepsilon \leq \varepsilon _ { * } .
$$

for an absolute constant $c _ { 0 } > 0 ,$ so we have the weak recovery horizon $T : = \lceil C _ { T } \delta ^ { - 1 } \log d \rceil \in \mathbb { N } .$ Initialization condition (A4) also follows.

We start the discretizations analysis by deriving the one-step evolution of the overlaps under SGD:

**Lemma D.2** (One-step evolution of the overlaps under SGD). Under Assumption D.1, on the event

$$
E _ { t } ^ { ( T ) } : = \{ \delta \| g _ { t } ^ { ( \beta ) } \| \leq 1 / 2 , \: \delta \| g _ { t } ^ { ( \theta ) } \| \leq 1 / 2 \} ,\tag{78}
$$

there exist $\mathcal { F } _ { t }$ -measurable predictable drifts $F _ { t } ^ { ( \rho ) } , F _ { t } ^ { ( \chi ) }$ , martingale increments $M _ { t } ^ { ( \rho ) } , M _ { t } ^ { ( \chi ) }$ , and remainders $R _ { t } ^ { ( \rho ) } , R _ { t } ^ { ( \chi ) }$ such that for all t,

$$
\rho _ { t + 1 } = \rho _ { t } + \delta F _ { t } ^ { ( \rho ) } + \delta M _ { t } ^ { ( \rho ) } + R _ { t } ^ { ( \rho ) }\tag{79}
$$

$$
\chi _ { t + 1 } = \chi _ { t } + \delta F _ { t } ^ { ( \chi ) } + \delta M _ { t } ^ { ( \chi ) } + R _ { t } ^ { ( \chi ) }\tag{80}
$$

where $\mathbb { E } [ M _ { t } ^ { ( \cdot ) } \mid \mathcal { F } _ { t } ] = 0 ,$ for each component, $R _ { t } ^ { ( \rho ) } = O ( \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } )$ , and $R _ { t } ^ { ( \chi ) } = O ( \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } )$

Proof. Let $g _ { t } ^ { ( \beta ) } : = \nabla _ { \beta } ^ { S } l ( \beta _ { t } , \theta _ { t } ; x _ { t } )$ and $g _ { t } ^ { ( \theta ) } : = \nabla _ { \theta } ^ { S } l ( \beta _ { t } , \theta _ { t } ; x _ { t } )$ be the spherical gradients taken with respect $\beta$ and $\theta$ respectively, which implies $g _ { t } ^ { ( \beta ) } \perp \beta _ { t }$ and $g _ { t } ^ { ( \theta ) } \perp \theta _ { t }$ .From (3) and under $\mathcal { E } _ { t }$ , we have the normalized update as

$$
\beta _ { t + 1 } = \frac { \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } } { \| \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } \| } = \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } - \frac { \delta ^ { 2 } } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \beta _ { t } + O ( \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } )\tag{81}
$$

$$
\theta _ { t + 1 } = \frac { \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } } { \| \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } \| } = \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } - \frac { \delta ^ { 2 } } { 2 } \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \theta _ { t } + O ( \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } )\tag{82}
$$

Hence taking overlap with the teacher direction $\beta ^ { * }$ and $\theta ^ { * }$ , respectively, we have

$$
\langle \beta _ { t + 1 } , \beta ^ { * } \rangle = \langle \beta _ { t } , \beta ^ { * } \rangle - \delta \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle - \frac { \delta ^ { 2 } } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \langle \beta _ { t } , \beta ^ { * } \rangle + O ( \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } )\tag{83}
$$

$$
\langle \theta _ { t + 1 } , \theta ^ { * } \rangle = \langle \theta _ { t } , \theta ^ { * } \rangle - \delta \langle g _ { t } ^ { ( \theta ) } , \theta ^ { * } \rangle - \frac { \delta ^ { 2 } } { 2 } \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \langle \theta _ { t } , \theta ^ { * } \rangle + O ( \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } ) ,\tag{84}
$$

where $\rho _ { t } \: : = \: \langle \beta _ { t } , \beta ^ { * } \rangle$ and $\chi _ { t } \; : = \; \langle \theta _ { t } , \theta ^ { * } \rangle$ Now, we decompose the middle two terms involving spherical gradient as the population drift plus the martingale increment, namely,

$$
\langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \rho _ { t } = \underbrace { \mathbb { E } \left[ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \rho _ { t } | \mathcal { F } _ { t } \right] } _ { - F _ { t } ^ { ( \beta ) } } + \underbrace { \left( \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \rho _ { t } - \mathbb { E } [ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \rho _ { t } | \mathcal { F } _ { t } ] \right) } _ { - M _ { t } ^ { ( \rho ) } }
$$

$$
\langle g _ { t } ^ { ( \theta ) } , \theta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \chi _ { t } = \underbrace { \mathbb { E } \left[ \langle g _ { t } ^ { ( \theta ) } , \theta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \chi _ { t } | \mathcal { F } _ { t } \right] } _ { - F _ { t } ^ { ( \lambda ) } } + \underbrace { \left( \langle g _ { t } ^ { ( \theta ) } , \theta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \chi _ { t } - \mathbb { E } [ \langle g _ { t } ^ { ( \theta ) } , \theta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \chi _ { t } | \mathcal { F } _ { t } ] \right) } _ { - M _ { t } ^ { ( \lambda ) } } .\tag{86}
$$

Therefore, we can write (83) and (84) respectively as

$$
\rho _ { t + 1 } = \rho _ { t } + \delta F _ { t } ^ { ( \rho ) } + \delta M _ { t } ^ { ( \rho ) } + O ( \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } )\tag{87}
$$

$$
\chi _ { t + 1 } = \chi _ { t } + \delta F _ { t } ^ { ( \chi ) } + \delta M _ { t } ^ { ( \chi ) } + O ( \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } )\tag{88}
$$

Defining $R _ { t } ^ { ( \rho ) } : = O ( \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } )$ and $R _ { t } ^ { ( \chi ) } : = O ( \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } )$ gives the claimed expression. □

Next we provide a class of concentration inequalities to better control the iteration of $( \rho _ { t } , \chi _ { t } )$ that has been used in studying the aggregate SGD dynamics, on top of (79) and (80). In particular, Lemma D.5 controls the aggregate martingale term, and Lemma D.7 controls the aggregate discretization remainder term. Besides, As the one-step expansion in Lemma D.2 relies on the event $\mathcal { E } _ { t }$ , we provide Lemma D.3 to show that $\mathcal { E } _ { t }$ is true with high probability. All of these inequalities are obtained via using the technical bounds specified in Lemma E.7 in E.2.

## D.1.1 Taylor Expansion Error Control

**Lemma D.3** (Uniform Taylor event on the Weak-Recovery Horizon). Assume the moment bounds of Lemma E.7 and following Assumption D.1 suppose

$$
T \delta \leq C _ { T } \operatorname { l o g } d , \qquad \delta \leq \frac { c _ { 0 } \varepsilon } { d \operatorname { l o g } d } , \qquad 0 < \varepsilon \leq \varepsilon _ { * } .
$$

Then there is a constant $K _ { \mathrm { T a y } }$ , depending only on model constants, $C _ { T } , c _ { 0 } , \varepsilon _ { * }$ , such that for all sufficiently large d, the Taylor Event $E _ { T } ^ { ( T ) }$ satisfies:

$$
\mathbb { P } ( ( E _ { T } ^ { ( T ) } ) ^ { c } ) \leq 3 2 K T \delta ^ { 4 } d ^ { 2 } \leq K _ { \operatorname { T a y } } \frac { \varepsilon ^ { 3 } } { d \operatorname { l o g } ^ { 2 } d } \leq K _ { \operatorname { T a y } } \varepsilon .\tag{89}
$$

Moreover, on $E _ { T } ^ { ( T ) }$ , the one-step expansions (79) and (80) in Lemma $D . 2$ are valid simultaneously for every $t < T$ , with remainders

$$
| R _ { t } ^ { ( \rho ) } | \leq C \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } , \qquad | R _ { t } ^ { ( \chi ) } | \leq C \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } .
$$

Proof. By Lemma E.7, conditionally on $\mathcal { F } _ { t }$ , we have

$$
\mathbb { E } \left[ \| g _ { t } ^ { ( \beta ) } \| ^ { 4 } \mid \mathcal { F } _ { t } \right] \leq K d ^ { 2 } , \qquad \mathbb { E } \left[ \| g _ { t } ^ { ( \theta ) } \| ^ { 4 } \mid \mathcal { F } _ { t } \right] \leq K d ^ { 2 } .
$$

Hence, by Markov’s inequality, $\begin{aligned} { \mathbb { P } \left( \delta \| g _ { t } ^ { ( \beta ) } \| > \textstyle { \frac { 1 } { 2 } } \mid \mathcal { F } _ { t } \right) \leq } & { { } 1 6 \delta ^ { 4 } \mathbb { E } \left[ \| g _ { t } ^ { ( \beta ) } \| ^ { 4 } \mid \mathcal { F } _ { t } \right] \leq 1 6 K \delta ^ { 4 } d ^ { 2 } } \\ \end{aligned}$ . The same bound holds for the θ-block. Therefore

$$
\mathbb { P } ( { E _ { t } ^ { ( T ) } } ^ { c } ) \leq 3 2 K \delta ^ { 4 } d ^ { 2 } .
$$

Union bounding over $t = 0 , \ldots , T - 1$

$$
\mathbb { P } ( { E _ { T } ^ { ( T ) } } ^ { c } ) \leq 3 2 K T \delta ^ { 4 } d ^ { 2 } .
$$

Since $T \delta \leq C _ { T }$ log d,

$$
T \delta ^ { 4 } d ^ { 2 } = ( T \delta ) \delta ^ { 3 } d ^ { 2 } \leq C _ { T } \delta ^ { 3 } d ^ { 2 } \operatorname { l o g } d .
$$

Using $\begin{array} { r } { \delta \leq \frac { c _ { 0 } \varepsilon } { d \log d } } \end{array}$ , we get

$$
\delta ^ { 3 } d ^ { 2 } \operatorname { l o g } d \leq \frac { c _ { 0 } ^ { 3 } \varepsilon ^ { 3 } } { d \operatorname { l o g } ^ { 2 } d } .
$$

Thus

$$
\mathbb { P } ( { E _ { T } ^ { ( T ) } } ^ { c } ) \leq K _ { \operatorname { T a y } } \frac { \varepsilon ^ { 3 } } { d \operatorname { l o g } ^ { 2 } d } \leq K _ { \operatorname { T a y } } \varepsilon .
$$

for all sufficiently large d. This proves the lemma.

## D.1.2 Martingale and Discretization Error Control for $Z _ { t }$

The Martingale Error for $Z _ { t }$ depends on this intermediate Corollary, derived from Lemma E.7.

**Corollary D.4** (Negligible remainder for drift). With the martingale increments $M _ { t } ^ { ( \rho ) }$ and $M _ { t } ^ { ( \chi ) }$ we defined in Lemma D.2 and adopting the technical gradient bounds in Lemma $E . 7 ,$ we have

$$
\mathbb { E } \Big [ ( M _ { t } ^ { ( \rho ) } ) ^ { 2 } \mid \mathcal { F } _ { t } \Big ] \leq K _ { M } ^ { \rho } , \: \mathbb { E } \Big [ ( M _ { t } ^ { ( \chi ) } ) ^ { 2 } \mid \mathcal { F } _ { t } \Big ] \leq K _ { M } ^ { \chi } ,\tag{90}
$$

where $K _ { M } ^ { \rho } , K _ { M } ^ { \chi }$ absolute for large d under step size $\delta \leq c _ { 0 } \varepsilon / d \log d .$

Proof. Let $\begin{array} { r } { A _ { t } ^ { ( \rho ) } = \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \rho _ { t } } \end{array}$ , then the martingale term writes as $M _ { t } ^ { ( \rho ) } = - ( A _ { t } ^ { ( \rho ) } -$ $\mathbb { E } [ A _ { t } ^ { ( \rho ) } \mid \mathcal { F } _ { t } ] )$ , so the conditional second moment of $M _ { t } ^ { ( \rho ) }$ can be written as

$$
\mathbb { E } [ ( M _ { t } ^ { ( \rho ) } ) ^ { 2 } \mid \mathcal { F } _ { t } ] = \mathbb { E } \big [ \big ( A _ { t } ^ { ( \rho ) } - \mathbb { E } [ A _ { t } ^ { ( \rho ) } \mid \mathcal { F } _ { t } ] \big ) ^ { 2 } \mid \mathcal { F } _ { t } \big ]\tag{91}
$$

(91)

Since we have:

$$
\begin{aligned} { A _ { t } ^ { ( \rho ) } - \mathbb { E } [ A _ { t } ^ { ( \rho ) } \mid \mathcal { F } _ { t } ] } & { { } = \big ( \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \rho _ { t } \big ) - \mathbb { E } \big [ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \rho _ { t } \mid \mathcal { F } _ { t } \big ] } \\ { } & { { } = \big ( \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle - \mathbb { E } [ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle \mid \mathcal { F } _ { t } ] \big ) + \frac { \delta } { 2 } \rho _ { t } \big ( \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } - \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] \big ) \mathfrak { t } } \\ { } & { { } = \langle \Delta g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \rho _ { t } \Delta q _ { t } ^ { ( \beta ) } , } \\ \end{aligned}
$$

where we defined $\Delta g _ { t } ^ { ( \beta ) } : = g _ { t } ^ { ( \beta ) } - \mathbb { E } [ g _ { t } ^ { ( \beta ) } \mid \mathcal { F } _ { t } ]$ , and $\Delta q _ { t } ^ { ( \beta ) } : = \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } - \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ]$ , can be written as:

$$
\mathbb { E } [ ( M _ { t } ^ { ( \rho ) } ) ^ { 2 } \mid \mathcal { F } _ { t } ] = \mathbb { E } [ \big ( \langle \Delta g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \rho _ { t } \Delta q _ { t } ^ { ( \beta ) } \big ) ^ { 2 } \mid \mathcal { F } _ { t } ]\tag{92}
$$

$$
= 2 \mathbb { E } [ \langle \Delta g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle ^ { 2 } \mid \mathcal { F } _ { t } ] + \frac { \delta ^ { 2 } } { 2 } \rho _ { t } ^ { 2 } \mathbb { E } [ ( \Delta q _ { t } ^ { ( \beta ) } ) ^ { 2 } ] , \mathsf { g i v e n } \: ( a + b ) ^ { 2 } \leq 2 a ^ { 2 } + 2 b ^ { 2 }\tag{93}
$$

By Lemma E.7, we can bound the first term of (93) by K. For the second term of (93), note that $\dot { ( \Delta q ) ^ { 2 } } = \big ( \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } { - } \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] \big ) ^ { 2 } \leq \| g _ { t } ^ { ( \beta ) } \| ^ { 4 }$ , we can use the forth moment bound in Lemma E.7 to obtain the $K d ^ { 2 }$ bound, so

$$
\mathbb { E } [ ( M _ { t } ^ { ( \rho ) } ) ^ { 2 } \mid \mathcal { F } _ { t } ] \leq 2 K + \frac { ( \delta \rho _ { t } ) ^ { 2 } } { 2 } K d ^ { 2 }\tag{94}
$$

$$
\leq 2 K + \frac { \delta ^ { 2 } } { 2 } K d ^ { 2 } .\tag{95}
$$

Given our step size $\begin{array} { r } { \delta   \le   \frac { c _ { 0 } \varepsilon } { d \log d } } \end{array}$ by Assumption D.1, $\begin{array} { r } { \frac { \delta ^ { 2 } } { 2 } K d ^ { 2 }   \leq   \frac { c _ { 0 } ^ { 2 } \varepsilon ^ { 2 } } { 2 \log d } K } \end{array}$ , enabling us to write the bound

$$
\mathbb { E } [ ( M _ { t } ^ { ( \rho ) } ) ^ { 2 } \mid \mathcal { F } _ { t } ] \leq K _ { M } ^ { \rho } ,\tag{96}
$$

for an absolute $K _ { M } ^ { \rho }$ that depends only on model constants and $c _ { 0 } , \varepsilon _ { * }$ . The exact argument for $\chi$ gives

$$
\mathbb { E } [ ( M _ { t } ^ { ( \chi ) } ) ^ { 2 } \mid \mathcal { F } _ { t } ] \leq K _ { M } ^ { \chi } ,\tag{97}
$$

for an absolute $K _ { M } ^ { \chi }$

**Lemma D.5** (Martingale inequality for $Z _ { t } )$ . Let

$$
\mathcal { M } _ { t } ^ { ( Z ) } : = \sum _ { k = 0 } ^ { t - 1 } \big ( M _ { k } ^ { ( \rho ) } + M _ { k } ^ { ( \chi ) } \big ) , \qquad t \geq 0 .
$$

Under Assumption D.1 and the bounds of Corollary $D . 4 ,$ for all $T \in \mathbb { N }$ and all $\lambda > 0$

$$
\mathbb { P } \Big ( \operatorname* { s u p } _ { 0 \leq t \leq T } \big | \delta \mathcal { M } _ { t } ^ { ( Z ) } \big | \; \geq \; \lambda \Big ) \; \leq \; \frac { K T \delta ^ { 2 } } { \lambda ^ { 2 } } ,\tag{98}
$$

for some constant $K > 0$ depending only on the model.

Proof. Let $D _ { k } : = M _ { k } ^ { ( \rho ) } + M _ { k } ^ { ( \chi ) }$ , so that $\begin{array} { r } { \mathcal { M } _ { t } ^ { ( Z ) } = \sum _ { k = 0 } ^ { t - 1 } D _ { k } } \end{array}$ is a martingale with respect to $\left( \mathcal { F } _ { t } \right)$ By Doob’s $L ^ { 2 }$ maximal inequality,

$$
\mathbb { E } \Big [ \operatorname* { s u p } _ { 0 \leq t \leq T } \big | \mathcal { M } _ { t } ^ { ( Z ) } \big | ^ { 2 } \Big ] \leq 4 \mathop { \mathbb { E } } \bigl [ \big | \mathcal { M } _ { T } ^ { ( Z ) } \big | ^ { 2 } \bigr ] .\tag{99}
$$

Moreover, using $( a + b ) ^ { 2 } \leq 2 a ^ { 2 } + 2 b ^ { 2 }$ and Corollary D.4,

$$
\mathbb { E } [ D _ { k } ^ { 2 } \mid \mathcal { F } _ { k } ] \leq 2 \mathbb { E } [ ( M _ { k } ^ { ( \rho ) } ) ^ { 2 } \mid \mathcal { F } _ { k } ] + 2 \mathbb { E } [ ( M _ { k } ^ { ( \chi ) } ) ^ { 2 } \mid \mathcal { F } _ { k } ] \leq 4 K .
$$

Since martingale increments are orthogonal in $L ^ { 2 }$ ,

$$
\mathbb { E } \big [ \big | \mathcal { M } _ { T } ^ { ( Z ) } \big | ^ { 2 } \big ] = \sum _ { k = 0 } ^ { T - 1 } \mathbb { E } [ D _ { k } ^ { 2 } ] \leq \sum _ { k = 0 } ^ { T - 1 } 4 K = 4 K T .
$$

Combining with (99) and applying Markov’s inequality yields

$$
\begin{aligned} { \mathbb { P } \Big ( \operatorname* { s u p } _ { 0 \leq t \leq T } \big | \delta \mathcal { M } _ { t } ^ { ( Z ) } \big | \geq \lambda \Big ) } & { { } \leq \frac { \delta ^ { 2 } } { \lambda ^ { 2 } } \operatorname { \mathbb { E } } \Big [ \operatorname* { s u p } _ { 0 \leq t \leq T } \big | \mathcal { M } _ { t } ^ { ( Z ) } \big | ^ { 2 } \Big ] } \\ { } & { { } \leq \frac { \delta ^ { 2 } } { \lambda ^ { 2 } } \cdot 4 \operatorname { \mathbb { E } } \big [ \big | \mathcal { M } _ { T } ^ { ( Z ) } \big | ^ { 2 } \big ] \leq \frac { 1 6 K T \delta ^ { 2 } } { \lambda ^ { 2 } } . } \\ \end{aligned}
$$

Absorbing the numerical factor into the constant completes the proof.

**Remark D.6.** With $\begin{array} { r } { \delta \leq \frac { c _ { 0 } \varepsilon } { d \log d } } \end{array}$ and $T : = \lceil C _ { T } \delta ^ { - 1 }$ log d⌉ and picking $\lambda = C _ { 0 } / \sqrt { d } ,$ we have

$$
\mathbb { P } \Big ( \operatorname* { s u p } _ { 0 \leq t \leq T } \big | \delta \mathcal { M } _ { t } ^ { ( Z ) } \big | \; \geq \; \frac { C _ { 0 } } { \sqrt { d } } \Big ) \; \leq \; \frac { K T \delta ^ { 2 } } { \lambda ^ { 2 } } = \frac { K T \delta ^ { 2 } d } { C _ { 0 } ^ { 2 } } \leq \frac { K C _ { T } \delta d \operatorname { l o g } d } { C _ { 0 } ^ { 2 } } \leq \frac { K C _ { T } c _ { 0 } } { C _ { 0 } ^ { 2 } } \varepsilon .
$$

**Lemma D.7** (Discretization terms for $Z _ { t } )$ . Under Assumption D.1 and Lemma $E . 7 ,$ there exists $K > 0$ such that for all $T \in \mathbb { N }$ and all $\lambda > 0 ,$

$$
\mathbb { P } \left( E _ { T } ^ { ( T ) } \cap \left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right\} \right) \leq \frac { K T \delta ^ { 3 } d ^ { 3 / 2 } } { \lambda } .
$$

Consequently, under the assumptions of Lemma D.3,

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right) \leq \mathbb { P } \left( ( E _ { T } ^ { ( T ) } ) ^ { c } \right) + \frac { K T \delta ^ { 3 } d ^ { 3 / 2 } } { \lambda } .\tag{100}
$$

Proof. Let

$$
r _ { k } ^ { ( Z ) } : = R _ { k } ^ { ( \rho ) } + R _ { k } ^ { ( \chi ) } , \qquad \mathcal { R } _ { t } ^ { ( Z ) } : = \sum _ { k = 0 } ^ { t - 1 } r _ { k } ^ { ( Z ) } .
$$

On the Taylor event $E _ { T } ^ { ( T ) }$ , Lemma D.3 gives, simultaneously for all $k < T$

$$
| R _ { k } ^ { ( \rho ) } | \leq C \delta ^ { 3 } \| g _ { k } ^ { ( \beta ) } \| ^ { 3 } , \qquad | R _ { k } ^ { ( \chi ) } | \leq C \delta ^ { 3 } \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } .
$$

Therefore, on $E _ { T } ^ { ( T ) }$

$$
| r _ { k } ^ { ( Z ) } | \leq C \delta ^ { 3 } \left( \| g _ { k } ^ { ( \beta ) } \| ^ { 3 } + \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } \right) .
$$

Hence

$$
E _ { T } ^ { ( T ) } \cap \left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right\} \subseteq \left\{ C \delta ^ { 3 } \sum _ { k < T } \left( \| g _ { k } ^ { ( \beta ) } \| ^ { 3 } + \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } \right) \geq \lambda \right\} .
$$

By Markov’s inequality,

$$
\mathbb { P } \left( E _ { T } ^ { ( T ) } \cap \left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right\} \right) \leq \frac { C \delta ^ { 3 } \sum _ { k < T } \mathbb { E } \left[ \| g _ { k } ^ { ( \beta ) } \| ^ { 3 } + \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } \right] } { \lambda } .
$$

By Hölder’s inequality and Lemma E.7,

$$
\mathbb { E } \left[ \| g _ { k } ^ { ( \beta ) } \| ^ { 3 } \mid \mathcal { F } _ { k } \right] \leq \left( \mathbb { E } \left[ \| g _ { k } ^ { ( \beta ) } \| ^ { 4 } \mid \mathcal { F } _ { k } \right] \right) ^ { 3 / 4 } \leq ( K d ^ { 2 } ) ^ { 3 / 4 } \leq K d ^ { 3 / 2 } .
$$

The same bound holds for $g _ { k } ^ { ( \theta ) }$ . Therefore

$$
\sum _ { k < T } \mathbb { E } \left[ \| g _ { k } ^ { ( \beta ) } \| ^ { 3 } + \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } \right] \leq K T d ^ { 3 / 2 } .
$$

Thus

$$
\mathbb { P } \left( E _ { T } ^ { ( T ) } \cap \left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right\} \right) \leq \frac { K T \delta ^ { 3 } d ^ { 3 / 2 } } { \lambda } .
$$

Finally,

$$
\left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right\} \subseteq ( E _ { T } ^ { ( T ) } ) ^ { c } \cup \left( E _ { T } ^ { ( T ) } \cap \left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right\} \right) ,
$$

so

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \geq \lambda \right) \leq \mathbb { P } \left( ( E _ { T } ^ { ( T ) } ) ^ { c } \right) + \frac { K T \delta ^ { 3 } d ^ { 3 / 2 } } { \lambda } .
$$

The second displayed bound follows from Lemma D.3.

□

**Remark D.8.** Taking $T \delta \leq c _ { 2 }$ log d, $\delta \leq c _ { 0 } \varepsilon / ( d \log d )$ , and $\lambda = C _ { 0 } / \sqrt { d }$ , Lemma D.7 gives

$$
\frac { K T \delta ^ { 3 } d ^ { 3 / 2 } } { \lambda } = \frac { K T \delta ^ { 3 } d ^ { 2 } } { C _ { 0 } } \leq \frac { K c _ { 2 } } { C _ { 0 } } \delta ^ { 2 } d ^ { 2 } \operatorname { l o g } d \leq \frac { K c _ { 2 } c _ { 0 } ^ { 2 } } { C _ { 0 } } \frac { \varepsilon ^ { 2 } } { \operatorname { l o g } d } .
$$

Together with Lemma D.3,

$$
\mathbb { P } \left( ( E _ { T } ^ { ( T ) } ) ^ { c } \right) \leq K _ { \operatorname { T a y } } \frac { \varepsilon ^ { 3 } } { d \operatorname { l o g } ^ { 2 } d } .
$$

Hence the discretization contribution is absorbed into the existing $O ( \varepsilon )$ good-event failure probability.

**Good Events for** $Z _ { t }$ Now, we formalize the definition and the high-likelihood of good events for $Z _ { t }$ iterate: From the two-layer aggregate martingale and discretization remainder for each time step defined as $M _ { t } ^ { ( Z ) } : = M _ { t } ^ { ( \rho ) } \overset { \cdot } { + } M _ { t } ^ { ( \chi ) } , \overset { \cdot } { r _ { t } ^ { ( Z ) } } : = R _ { t } ^ { ( \rho ) } + R _ { t } ^ { ( \chi ) }$ , we write their time accumulation as

$$
\mathcal { M } _ { t } ^ { ( Z ) } : = \sum _ { k < t } M _ { k } ^ { ( Z ) } , \qquad \mathcal { R } _ { t } ^ { ( Z ) } : = \sum _ { k < t } r _ { k } ^ { ( Z ) } , \qquad N _ { t } ^ { ( Z ) } : = \delta \mathcal { M } _ { t } ^ { ( Z ) } + \mathcal { R } _ { t } ^ { ( Z ) } .
$$

For a threshold $\lambda _ { Z } = C _ { 0 } / \sqrt { d } ,$ define

$$
E _ { T } ^ { ( Z , M ) } : = \left\{ \operatorname* { s u p } _ { t \leq T } | \delta \mathcal { M } _ { t } ^ { ( Z ) } | \leq \lambda _ { Z } \right\} , \qquad E _ { T } ^ { ( Z , R ) } : = \left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { R } _ { t } ^ { ( Z ) } | \leq \lambda _ { Z } \right\} ,
$$

and

$$
E _ { T } ^ { ( Z ) } : = E _ { T } ^ { ( Z , M ) } \cap E _ { T } ^ { ( Z , R ) } .\tag{101}
$$

Then on $E _ { T } ^ { ( Z ) }$

$$
\operatorname* { s u p } _ { t \leq T } | N _ { t } ^ { ( Z ) } | \leq 2 \lambda _ { Z } .\tag{102}
$$

By Lemma D.5 and Lemma D.7, together with Lemma D.3, we have

$$
\mathbb { P } \big ( ( E _ { T } ^ { ( Z ) } ) ^ { c } \big ) \leq \mathbb { P } \big ( ( E _ { T } ^ { ( Z , M ) } ) ^ { c } \big ) + \mathbb { P } \big ( ( E _ { T } ^ { ( Z , R ) } ) ^ { c } \big ) \leq K \varepsilon ,\tag{103}
$$

for some constant $K$

**Good Events for** $D _ { t }$ Besides, we keep track of the good events for $D _ { t } : = \rho _ { t } - \chi _ { t }$ : for $a \in \{ \rho , \chi \}$ we have the individual-layer time accumulation as:

$$
\mathcal { M } _ { t } ^ { ( a ) } : = \sum _ { k < t } M _ { k } ^ { ( a ) } , \qquad \mathcal { R } _ { t } ^ { ( a ) } : = \sum _ { k < t } R _ { k } ^ { ( a ) } , \qquad N _ { t } ^ { ( a ) } : = \delta \mathcal { M } _ { t } ^ { ( a ) } + \mathcal { R } _ { t } ^ { ( a ) } .
$$

We then track their difference $N _ { t } ^ { ( D ) } : = N _ { t } ^ { ( \rho ) }   -   N _ { t } ^ { ( \chi ) }$ : With parameter $\begin{array} { r } { \lambda _ { \rho } = \lambda _ { \chi } : = \frac { C _ { \mathrm { i n d } } } { \sqrt { d } } } \end{array}$ $\lambda _ { D } : =$ $\lambda _ { \rho } + \lambda _ { \chi }$ , we define the good events here as

$$
E _ { T } ^ { ( \rho , \chi ) } : = \left\{ \operatorname* { s u p } _ { t \leq T } | N _ { t } ^ { ( \rho ) } | \leq 2 \lambda _ { \rho } \right\} \cap \left\{ \operatorname* { s u p } _ { t \leq T } | N _ { t } ^ { ( \chi ) } | \leq 2 \lambda _ { \chi } \right\} ,\tag{104}
$$

So on $E _ { T } ^ { ( \rho , \chi ) }$ ,

$$
\operatorname* { s u p } _ { t \leq T } | N _ { t } ^ { ( D ) } | \leq \operatorname* { s u p } _ { t \leq T } | N _ { t } ^ { ( \rho ) } | + \operatorname* { s u p } _ { t \leq T } | N _ { t } ^ { ( \chi ) } | \leq 2 ( \lambda _ { \rho } + \lambda _ { \chi } ) = 2 \lambda _ { D } .
$$

By the individual versions of Lemmas D.5 and D.7, choosing $C _ { \mathrm { i n d } }$ large enough gives

$$
\mathbb { P } \big ( ( E _ { T } ^ { ( \rho , \chi ) } ) ^ { c } \big ) \leq K \varepsilon .\tag{105}
$$

## D.1.3 Martingale and Discretization Error Control for $\eta _ { t }$

Deriving the discrete-time evolution $\eta _ { t }$ requires a different stragegy compares to that of $Z _ { t }$ . To start with, we derive the one-step evolution $\eta _ { t } ;$

**Lemma D.9** (Evolution of $\eta _ { t } )$ . Work under Assumption D.1. Let $g _ { t } ^ { ( \theta ) } : = \nabla _ { \theta } ^ { \mathcal { S } } \ell ( \beta _ { t } , \theta _ { t } ; x _ { t } )$ so that $g _ { t } ^ { ( \theta ) } \perp \theta _ { t } ,$ and define the mean-field spherical gradient $\bar { g } _ { t } ^ { ( \theta ) } : = \mathbb { E } [ g _ { t } ^ { ( \theta ) } \mid \mathcal { F } _ { t } ]$ and $\overline { { \Delta g _ { t } ^ { ( \theta ) } } } : = g _ { t } ^ { ( \theta ) } - \bar { g } _ { t } ^ { ( \theta ) }$ Then for all $t ,$ we have

$$
\| \theta _ { t } \| _ { \infty } \leq \| \theta _ { 0 } \| _ { \infty } + \delta \sum _ { k < t } \| \bar { g } _ { k } \| _ { \infty } + \operatorname* { m a x } _ { i } \big | \delta \sum _ { k < t } \xi _ { k , i } \big | + \frac { \delta ^ { 2 } } { 2 } \sum _ { k < t } \| g _ { k } \| _ { 2 } ^ { 2 } \| \theta _ { k } \| _ { \infty } + \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } \| _ { 2 } ^ { 3 } .\tag{106}
$$

Proof. Since $g _ { t } ^ { ( \theta ) } \perp \theta _ { t }$ and $\| \theta _ { t } \| _ { 2 } = 1$ , we have $a _ { t } : = 1 / \| \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } \| _ { 2 } = 1 / \sqrt { 1 + \delta ^ { 2 } \| g _ { t } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } } .$ and

$$
\theta _ { t + 1 } = a _ { t } ( \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } ) .
$$

Define the "telescoping correlation"

$$
r _ { t } = \theta _ { t + 1 } - ( \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } ) = ( a _ { t } - 1 ) ( \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } ) ,\tag{107}
$$

so as $\theta _ { t + 1 } = \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } + r _ { t } ,$ under time-cumulation we have

$$
\theta _ { t } = \theta _ { 0 } - \delta \sum _ { k < t } g _ { k } ^ { ( \theta ) } + \sum _ { k < t } r _ { k } .
$$

Now we decompose the gradient $g _ { k } ^ { ( \theta ) }$ as the mean-field and martingale noise $g _ { k } ^ { ( \theta ) }   =   \bar { g } _ { k } ^ { ( \theta ) } + \xi _ { k } ^ { ( \theta ) }$ where $\bar { g } _ { k } : = \mathbb { E } [ g _ { k } ^ { ( \theta ) } \mid \mathcal { F } _ { k } ]$ and $\xi _ { k } : = g _ { k } - \bar { g } _ { k }$ . Thus, taking the $l _ { \infty }$ -norm

$$
\| \theta _ { t } \| _ { \infty } \leq \| \theta _ { 0 } \| _ { \infty } + \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + \operatorname* { m a x } _ { i } \big | \delta \sum _ { k < t } \xi _ { k , i } ^ { ( \theta ) } \big | + \sum _ { k < t } \| r _ { k } ^ { ( \theta ) } \| _ { \infty }\tag{108}
$$

To bound $\| r _ { k } ^ { ( \theta ) } \| _ { \infty }$ , taking $l _ { \infty }$ -norm of (107):

$$
\| r _ { t } ^ { ( \theta ) } \| _ { \infty } \leq | a _ { t } - 1 | \cdot \| \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } \| _ { \infty }\tag{109}
$$

$$
\leq | 1 - a _ { t } | \cdot ( \| \theta _ { t } \| _ { \infty } + \delta \| g _ { t } ^ { ( \theta ) } \| _ { \infty } )\tag{110}
$$

$$
\leq \frac { \delta ^ { 2 } } { 2 } \| g _ { t } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \cdot ( \| \theta _ { t } \| _ { \infty } + \delta \| g _ { t } ^ { ( \theta ) } \| _ { \infty } ) , \; \mathsf { s i n c e \; f o r \; } x \geq 0 , \sqrt { 1 + x } \geq 1 + x / 2 .\tag{111}
$$

$$
= \frac { \delta ^ { 2 } } { 2 } \| g _ { t } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \| \theta _ { t } \| _ { \infty } + \frac { \delta ^ { 3 } } { 2 } \| g _ { t } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } , \; \mathsf { g i v e n } \; \| g _ { t } ^ { ( \theta ) } \| _ { \infty } \leq \| g _ { t } ^ { ( \theta ) } \| .\tag{112}
$$

So we have the bound

$$
\| \theta _ { t } \| _ { \infty } \leq \| \theta _ { 0 } \| _ { \infty } + \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + \operatorname* { m a x } _ { i } \big | \delta \sum _ { k < t } \xi _ { k , i } ^ { ( \theta ) } \big | + \frac { \delta ^ { 2 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \| \theta _ { k } \| _ { \infty } + \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } .\tag{113}
$$

Now, we analyze the aggregation through time: let $\Theta _ { t } : = \operatorname { m a x } _ { s \leq t } \| \theta _ { s } \| _ { \infty }$ to be the maximum over the trajectory, we then have for any $t \leq T$ ,

$$
\Theta _ { t } \leq \| \theta _ { 0 } \| _ { \infty } + \underbrace { \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } } _ { 1 } + \underbrace { \operatorname* { m a x } _ { i } \operatorname* { s u p } _ { s \leq t } \big | \delta \sum _ { k < s } \xi _ { k , i } ^ { ( \theta ) } \big | } _ { 2 } + \underbrace { \Big ( \frac { \delta ^ { 2 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \Big ) \Theta _ { t } } _ { 3 } + \underbrace { \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } } _ { 4 } .\tag{114}
$$

To bound term 3 in (114), we have by Markov Inequality,

$$
\mathbb { P } \Big ( \frac { \delta ^ { 2 } } { 2 } \sum _ { k < T } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \geq \lambda \Big ) \leq \frac { \mathbb { E } \big [ \frac { \delta ^ { 2 } } { 2 } \sum _ { k < T } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \big ] } { \lambda } \leq \frac { \delta ^ { 2 } T K d } { \lambda }
$$

Taking $\lambda = 1 / 4$ , we have

$$
\mathbb { P } \Big ( \frac { \delta ^ { 2 } } { 2 } \sum _ { k < T } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \geq \frac { 1 } { 4 } \Big ) = O ( \varepsilon ) ,\tag{115}
$$

giving that w.p. $1 - O ( \varepsilon )$

$$
\begin{aligned} { \Theta _ { t } } & { { } \leq \| \theta _ { 0 } \| _ { \infty } + \underbrace { \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } } _ { 1 } + \underbrace { \operatorname* { m a x } _ { i } \operatorname* { s u p } _ { s \leq t } | \delta \sum _ { k < s } \xi _ { k , i } ^ { ( \theta ) } | } _ { 2 } + \frac { 1 } { 4 } \Theta _ { t } + \underbrace { \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } } _ { 4 } . } \\ { ( 1 } & { { } - \frac { 1 } { 4 } ) \Theta _ { t } \leq \| \theta _ { 0 } \| _ { \infty } + \underbrace { \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } } _ { 1 } + \underbrace { \operatorname* { m a x } _ { i } \operatorname* { s u p } _ { s \leq t } | \delta \sum _ { k < s } \xi _ { k , i } ^ { ( \theta ) } | } _ { 2 } + \underbrace { \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } } _ { 4 } . } \\ { \Theta _ { t } } & { { } \leq \frac { 4 } { 3 } \Big ( \| \theta _ { 0 } \| _ { \infty } + \underbrace { \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } } _ { 1 } + \underbrace { \operatorname* { m a x } _ { i } \operatorname* { s u p } _ { s \leq t } | \delta \sum _ { k < s } \xi _ { k , i } ^ { ( \theta ) } | } _ { 2 } + \underbrace { \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } } _ { 4 } \Big ) . } \\ \end{aligned}\tag{116}
$$

We start by bounding term 2 using a Freedman Inequality. Yet to show it, we need this corollary below:

**Corollary D.10** (Coordinate variance and 8th-moment bounds for $\xi ^ { ( \theta ) } )$ . Work under Assumption D.1 and Lemma E.7. Let $\xi _ { t } ^ { ( \theta ) } : = g _ { t } ^ { ( \theta ) } - \mathbb { E } [ g _ { t } ^ { ( \theta ) } \mid \mathcal { F } _ { t } ]$ and write $\xi _ { t , i } ^ { ( \theta ) }   f _ { } { o r }$ its i-th coordinate. Then there exist constants $\sigma ^ { 2 } > 0$ and $K _ { 8 } > 0$ (depending only on model constants) such that for all t and all $i \leq d ,$

$$
\mathbb { E } \Big [ ( \xi _ { t , i } ^ { ( \theta ) } ) ^ { 2 } \mid \mathcal { F } _ { t } \Big ] \leq \sigma ^ { 2 } , \qquad \mathbb { E } \Big [ | \xi _ { t , i } ^ { ( \theta ) } | ^ { 8 } \mid \mathcal { F } _ { t } \Big ] \leq K _ { 8 } .\tag{117}
$$

Proof. **Conditional variance.** Lemma E.7 gives the directional variance bound

$$
\operatorname* { s u p } _ { \| u \| = 1 } \mathbb { E } \big [ ( ( \Delta g _ { t } ^ { ( \theta ) } ) \cdot u ) ^ { 2 } \mid \mathcal { F } _ { t } \big ] \leq K .
$$

Taking $u = e _ { i }$ yields $\mathbb { E } [ ( \xi _ { t , i } ^ { ( \theta ) } ) ^ { 2 } \mid \mathcal { F } _ { t } ] \leq K$ . Set $\sigma ^ { 2 } : = K$

**8-th moment.** Recall that in Lemma E.7, from the per-sample gradient $\nabla _ { \theta } \ell ( \beta _ { t } , \theta _ { t } ; x _ { t } ) = A _ { t } z _ { t }$ with $\begin{array} { l } { A _ { t } : = 2 ( f _ { t } - f _ { t } ^ { * } ) \psi ^ { \prime } ( z _ { t } \cdot \theta _ { t } ) } \\ \end{array}$ defined in (215), using the boundedness of $\psi , \psi ^ { \prime }$ we showed $| A _ { t } | \leq C _ { A }$ in (219). From there, the spherical gradient is

$$
g _ { t } ^ { ( \theta ) } = ( I - \theta _ { t } \theta _ { t } ^ { \top } ) \nabla _ { \theta } \ell = A _ { t } \big ( z _ { t } - ( z _ { t } \cdot \theta _ { t } ) \theta _ { t } \big ) ,
$$

so for each coordinate

$$
| g _ { t , i } ^ { ( \theta ) } | \leq | A _ { t } | \big ( | z _ { t , i } | + | z _ { t } \cdot \theta _ { t } | \big ) \leq C _ { A } \big ( | z _ { t , i } | + | z _ { t } \cdot \theta _ { t } | \big ) .\tag{118}
$$

Condition on $\mathcal { F } _ { t }$ . Then $\theta _ { t }$ is deterministic with $\| \theta _ { t } \| _ { 2 } \; = \; 1$ and $z _ { t } \: = \: ( z _ { t , 1 } , \ldots , z _ { t , d } )$ has i.i.d. coordinates $z _ { t , j } = \phi ( \gamma _ { t , j } )$ with $\gamma _ { t , j } \sim \mathcal { N } ( 0 , 1 )$ . In particular,

$$
\mu _ { 2 } : = \mathbb { E } [ z _ { t , 1 } ^ { 2 } ] = \mathbb { E } [ \phi ( \gamma ) ^ { 2 } ] < \infty , \qquad \mu _ { 8 } : = \mathbb { E } [ | z _ { t , 1 } | ^ { 8 } ] = \mathbb { E } [ | \phi ( \gamma ) | ^ { 8 } ] < \infty .
$$

Let $X _ { j } : = \theta _ { t , j } z _ { t , j }$ . Then $( X _ { j } ) _ { j \leq d }$ are independent and mean-zero, and

$$
\sum _ { j = 1 } ^ { d } \mathbb { E } [ X _ { j } ^ { 2 } \mid \mathcal { F } _ { t } ] = \sum _ { j = 1 } ^ { d } \theta _ { t , j } ^ { 2 } \mathop { \mathbb { E } } [ z _ { t , 1 } ^ { 2 } ] = \mu _ { 2 } \sum _ { j = 1 } ^ { d } \theta _ { t , j } ^ { 2 } = \mu _ { 2 } .
$$

By Rosenthal’s inequality for $p = 8 ,$ , there exists a constant $C _ { 8 } > 0$ such that

$$
\mathbb { E } \Big [ \Big | \sum _ { j = 1 } ^ { d } X _ { j } \Big | ^ { 8 } \Bigm | \mathcal { F } _ { t } \Big ] \leq C _ { 8 } \Big ( \Big ( \sum _ { j = 1 } ^ { d } \mathbb { E } [ X _ { j } ^ { 2 } \mid \mathcal { F } _ { t } ] \Big ) ^ { 4 } + \sum _ { j = 1 } ^ { d } \mathbb { E } [ | X _ { j } | ^ { 8 } \mid \mathcal { F } _ { t } ] \Big ) .
$$

Moreover,

$$
\sum _ { j = 1 } ^ { d } \mathbb { E } [ | X _ { j } | ^ { 8 } \mid \mathcal { F } _ { t } ] = \sum _ { j = 1 } ^ { d } | \theta _ { t , j } | ^ { 8 } \mathop { \mathbb { E } } [ | z _ { t , 1 } | ^ { 8 } ] = \mu _ { 8 } \sum _ { j = 1 } ^ { d } | \theta _ { t , j } | ^ { 8 } \leq \mu _ { 8 } \sum _ { j = 1 } ^ { d } \theta _ { t , j } ^ { 2 } = \mu _ { 8 } ,
$$

since $| \theta _ { t , j } | \leq 1$ implies $| \theta _ { t , j } | ^ { 8 } \leq | \theta _ { t , j } | ^ { 2 }$ . Therefore,

$$
\mathbb { E } \big [ | z _ { t } \cdot \theta _ { t } | ^ { 8 } \mid \mathcal { F } _ { t } \big ] = \mathbb { E } \Big [ \Big | \sum _ { j = 1 } ^ { d } X _ { j } \Big | ^ { 8 } \Bigm | \mathcal { F } _ { t } \Big ] \leq C _ { 8 } ( \mu _ { 2 } ^ { 4 } + \mu _ { 8 } ) = : C ,
$$

which is a constant independent of t and d. Hence, plugging into (118), we have $\mathbb { E } [ | g _ { t , i } ^ { ( \theta ) } | ^ { 8 } \mid \mathcal { F } _ { t } ] \leq K _ { 8 } ^ { \prime }$ uniformly.

Finally, by Jensen and $( a - b ) ^ { 8 } \leq 2 ^ { 7 } ( a ^ { 8 } + b ^ { 8 } )$

$$
\mathbb { E } [ | \xi _ { t , i } ^ { ( \theta ) } | ^ { 8 } \mid \mathcal { F } _ { t } ] \leq 2 ^ { 8 } \mathbb { E } [ | g _ { t , i } ^ { ( \theta ) } | ^ { 8 } \mid \mathcal { F } _ { t } ] \leq 2 ^ { 8 } K _ { 8 } ^ { \prime } .
$$

Set $K _ { 8 } : = 2 ^ { 8 } K _ { 8 } ^ { \prime }$ gives the claimed result.

□

Now we move to prove the Freedman bound:

**Lemma D.11** (Coordinate martingale control for the η-bootstrap). Assume Corollary $D . I O .$ Let $T \delta \leq C _ { T }$ log d and $\delta \leq c _ { 0 } \varepsilon / ( d \operatorname { l o g } d )$ . Then there is a constant $C _ { M }$ such that

$$
\mathbb { P } \left( \operatorname* { m a x } _ { i \leq d } \operatorname* { s u p } _ { t \leq T } \left| \delta \sum _ { k < t } \xi _ { k , i } ^ { ( \theta ) } \right| > C _ { M } \sqrt { \frac { \operatorname { l o g } ( 4 0 d / \varepsilon ) } { d } } \right) \leq \varepsilon / 5 .\tag{119}
$$

Proof. Let

$$
L : = \log { \frac { 4 0 d } { \varepsilon } } .
$$

The case $T = 0$ is trivial, so assume $T \geq 1$ . Let $\sigma ^ { 2 } , K _ { 8 }$ be the constants from Corollary D.10. Define the truncation level

$$
B : = \left( \frac { 4 0 d T K _ { 8 } } { \varepsilon } \right) ^ { 1 / 8 } .
$$

For $k < T$ and $i \leq d ,$ write

$$
\xi _ { k , i } : = \xi _ { k , i } ^ { ( \theta ) } .
$$

Define the centered truncated martingale difference

$$
Y _ { k , i } : = \xi _ { k , i } \mathbf { 1 } _ { \{ | \xi _ { k , i } | \leq B \} } - \mathbb { E } \big [ \xi _ { k , i } \mathbf { 1 } _ { \{ | \xi _ { k , i } | \leq B \} } \mid \mathcal { F } _ { k } \big ] \: .
$$

Then

$$
\mathbb { E } [ Y _ { k , i } \mid \mathcal { F } _ { k } ] = 0 , \qquad | Y _ { k , i } | \leq 2 B ,
$$

and

$$
\begin{aligned} { \mathbb { E } [ Y _ { k , i } ^ { 2 } \mid \mathcal { F } _ { k } ] \leq \mathbb { E } [ \xi _ { k , i } ^ { 2 } \mid \mathcal { F } _ { k } ] \leq \sigma ^ { 2 } . } \\ \end{aligned}
$$

Hence, for each fixed $i ,$ the process

$$
M _ { t } ^ { ( i ) } : = \sum _ { k < t } Y _ { k , i }
$$

is a martingale with increments bounded by $2 B$ and predictable quadratic variation at most $\sigma ^ { 2 } t \leq$ $\sigma ^ { 2 } T$

By the maximal form of Freedman’s inequality, for every $x > 0$

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } M _ { t } ^ { ( i ) } \geq x \right) \leq \operatorname { e x p } \left( - \frac { x ^ { 2 } } { 2 ( \sigma ^ { 2 } T + 2 B x / 3 ) } \right) ,
$$

and the same estimate holds for $- M _ { t } ^ { ( i ) }$ . Set

$$
x _ { T } : = \sqrt { 2 \sigma ^ { 2 } T L } + \frac { 4 } { 3 } B L .
$$

Then

$$
\frac { x _ { T } ^ { 2 } } { 2 ( \sigma ^ { 2 } T + 2 B x _ { T } / 3 ) } \geq L .
$$

Indeed, writing $a = \sigma ^ { 2 } T , u = \sqrt { 2 a L } ,$ and $\textstyle v = { \frac { 4 } { 3 } } B L$ , we have $x _ { T } = u + v ,$ , while

$$
2 L \left( a + \frac { 2 B x _ { T } } { 3 } \right) = 2 a L + v ( u + v ) .
$$

Since

$$
x _ { T } ^ { 2 } = ( u + v ) ^ { 2 } = 2 a L + 2 u v + v ^ { 2 } ,
$$

we get

$$
x _ { T } ^ { 2 } - 2 L \left( a + \frac { 2 B x _ { T } } { 3 } \right) = u v \geq 0 .
$$

Therefore

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } | M _ { t } ^ { ( i ) } | \geq x _ { T } \right) \leq 2 e ^ { - L } .
$$

Taking a union bound over $i \leq d ,$ and using $L = \log ( 4 0 d / \varepsilon )$ , gives

$$
\mathbb { P } \left( \operatorname* { m a x } _ { i \leq d } \operatorname* { s u p } _ { t \leq T } | M _ { t } ^ { ( i ) } | \geq x _ { T } \right) \leq 2 d e ^ { - L } = \frac { \varepsilon } { 2 0 } .
$$

It remains to compare the original martingale to the truncated one. Let

$$
\mathcal { J } : = \left\{ \operatorname* { m a x } _ { k < T } \operatorname* { m a x } _ { i \leq d } | \xi _ { k , i } | \leq B \right\} .
$$

By Corollary D.10 and Markov’s inequality,

$$
\mathbb { P } ( \mathcal { J } ^ { c } ) \leq \sum _ { k < T } \sum _ { i \leq d } \mathbb { P } ( | \xi _ { k , i } | > B ) \leq d T \frac { K _ { 8 } } { B ^ { 8 } } = \frac { \varepsilon } { 4 0 } .
$$

Now define

$$
b _ { k , i } : = \mathbb { E } \big [ \xi _ { k , i } \mathbf { 1 } _ { \{ | \xi _ { k , i } | > B \} } \mid \mathcal { F } _ { k } \big ] \: .
$$

Since $\mathbb { E } [ \xi _ { k , i } \mid \mathcal { F } _ { k } ] = 0$ ,

$$
\mathbb { E } \big [ \xi _ { k , i } \mathbf { 1 } _ { \{ | \xi _ { k , i } | \leq B \} } \mid \mathcal { F } _ { k } \big ] = - b _ { k , i } .
$$

Hence

$$
Y _ { k , i } = \xi _ { k , i } \mathbf { 1 } _ { \{ | \xi _ { k , i } | \leq B \} } + b _ { k , i } .
$$

On $\mathcal { I } ,$ , the indicator $\mathbf { 1 } _ { \{ | \xi _ { k , i } | \leq B \} }$ is identically one for all $k < T$ and $i \leq d .$ Therefore, on $\mathcal { T }$ ,

$$
\xi _ { k , i } = Y _ { k , i } - b _ { k , i } .
$$

Moreover, by the conditional eighth-moment bound,

$$
| b _ { k , i } | \leq \mathbb { E } \big [ | \xi _ { k , i } | \mathbf { 1 } _ { \{ | \xi _ { k , i } | > B \} } \mid \mathcal { F } _ { k } \big ] \leq \frac { \mathbb { E } [ | \xi _ { k , i } | ^ { 8 } \mid \mathcal { F } _ { k } ] } { B ^ { 7 } } \leq \frac { K _ { 8 } } { B ^ { 7 } } .
$$

Thus, on $\mathcal { T } ,$

$$
\operatorname* { s u p } _ { t \leq T } \left| \sum _ { k < t } \xi _ { k , i } \right| \leq \operatorname* { s u p } _ { t \leq T } | M _ { t } ^ { ( i ) } | + \frac { T K _ { 8 } } { B ^ { 7 } } .
$$

Combining the previous estimates, with probability at least $1 - \varepsilon / 2 0 - \varepsilon / 4 0$ , we have

$$
\operatorname* { m a x } _ { i \leq d } \operatorname* { s u p } _ { t \leq T } \left| \sum _ { k < t } \xi _ { k , i } \right| \leq x _ { T } + \frac { T K _ { 8 } } { B ^ { 7 } } .
$$

Multiplying by δ, it remains to show that

$$
\delta x _ { T } + \delta \frac { T K _ { 8 } } { B ^ { 7 } } \leq C _ { M } \sqrt { \frac { L } { d } } .
$$

First,

$$
\delta \sqrt { 2 \sigma ^ { 2 } T L } = \sqrt { 2 \sigma ^ { 2 } L \thinspace \delta ( \delta T ) } \leq \sqrt { 2 \sigma ^ { 2 } C _ { T } c _ { 0 } \varepsilon } \sqrt { \frac { L } { d } } \leq C \sqrt { \frac { L } { d } } ,
$$

because $T \delta \leq C _ { T }$ log d, $\delta \leq c _ { 0 } \varepsilon / ( d \log d )$ , and $\varepsilon \leq 1$

Next, using $T \leq C _ { T } ( \operatorname { l o g } d ) / \delta ,$

$$
\delta B L = \delta L \left( \frac { 4 0 d T K _ { 8 } } { \varepsilon } \right) ^ { 1 / 8 } \leq C L \: \delta ^ { 7 / 8 } \left( \frac { d \operatorname { l o g } d } { \varepsilon } \right) ^ { 1 / 8 } .
$$

Using again $\delta \leq c _ { 0 } \varepsilon / ( d \log d )$ , this gives

$$
\delta B L \leq C c _ { 0 } ^ { 7 / 8 } \varepsilon ^ { 3 / 4 } L \mathop { } \mathopen { } d ^ { - 3 / 4 } ( \operatorname { l o g } d ) ^ { - 3 / 4 } .
$$

Since $L = \log ( 4 0 d / \varepsilon )$ and $0 < \varepsilon \leq 1$ ,

$$
\varepsilon ^ { 3 / 4 } L ^ { 1 / 2 } \leq C ( \operatorname { l o g } d ) ^ { 1 / 2 }
$$

for $d \geq 3$ . Hence

$$
\delta B L \leq C c _ { 0 } ^ { 7 / 8 } L ^ { 1 / 2 } d ^ { - 3 / 4 } ( \operatorname { l o g } d ) ^ { - 1 / 4 } \leq C \sqrt { \frac { L } { d } } .
$$

Finally,

$$
\delta \frac { T K _ { 8 } } { B ^ { 7 } } = \delta T K _ { 8 } \left( \frac { \varepsilon } { 4 0 d T K _ { 8 } } \right) ^ { 7 / 8 } \leq C \delta T ^ { 1 / 8 } \varepsilon ^ { 7 / 8 } d ^ { - 7 / 8 } .
$$

Using $T \leq C _ { T } ( \log d ) / \delta$ and $\delta \leq c _ { 0 } \varepsilon / ( d \log d )$ , we get

$$
\delta \frac { T K _ { 8 } } { B ^ { 7 } } \leq C c _ { 0 } ^ { 7 / 8 } \varepsilon ^ { 7 / 4 } d ^ { - 7 / 4 } ( \operatorname { l o g } d ) ^ { - 3 / 4 } \leq C \sqrt { \frac { L } { d } } .
$$

Therefore, after increasing $C _ { M }$ to absorb constants depending only on $\sigma ^ { 2 } , K _ { 8 } , C _ { T } , c _ { 0 }$ , we have

$$
\delta x _ { T } + \delta \frac { T K _ { 8 } } { B ^ { 7 } } \leq C _ { M } \sqrt { \frac { L } { d } } = C _ { M } \sqrt { \frac { \operatorname { l o g } ( 4 0 d / \varepsilon ) } { d } } .
$$

Since

$$
\frac{\varepsilon}{20} + \frac{\varepsilon}{40} < \frac{\varepsilon}{5},
$$

the desired bound follows.

We plug this proved Freedman bound into (116) to obtain

$$
\Theta _ { t } \leq \frac { 4 } { 3 } \Big ( \| \theta _ { 0 } \| _ { \infty } + \underbrace { \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } } _ { 1 } + \Lambda _ { \eta } + \underbrace { \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } } _ { 4 } \Big ) .\tag{120}
$$

Since $\begin{array} { l } { \eta _ { t } = \| \theta _ { t } \| _ { \infty } + \| \theta ^ { * } \| _ { \infty } \leq \Theta _ { t } + \| \theta ^ { * } \| _ { \infty } } \\ \end{array}$ , we re-write it as:

$$
\eta _ { t } \leq \frac { 4 } { 3 } \Big ( \eta _ { 0 } + \underbrace { \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } } _ { 1 } + \Lambda _ { \eta } + \underbrace { \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } } _ { 4 } \Big ) .\tag{121}
$$

Next we bound 4: notice that since $\begin{array} { r } { \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } } \end{array}$ is non decreasing in t, we have

$$
\operatorname* { s u p } _ { t \leq T } \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } = \frac { \delta ^ { 3 } } { 2 } \sum _ { k < T } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } .
$$

On the other hand,

$$
\mathbb { E } \big [ \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } \big ] \leq \mathbb { E } \big [ \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 4 } \big ] ^ { 3 / 4 } \; \mathsf { b y } \; \mathsf { H o l d e r } \; \mathsf { i n e q u a l i t y } .\tag{122}
$$

$$
\leq ( K d ^ { 2 } ) ^ { 3 / 4 } \; \mathsf { b y } \; \mathsf { t h e \; t e c h n i c a l \; b o u n d s \; i n \; L e m m a \; E . 7 }\tag{123}
$$

$$
= K ^ { 3 / 4 } d ^ { 3 / 2 } .\tag{124}
$$

Therefore, for a given $\lambda _ { \mathrm { c u b } }$ ,

$$
\mathbb { P } \Big ( \operatorname* { s u p } _ { t \leq T } \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } \geq \lambda _ { \mathsf { c u b } } \Big ) = \mathbb { P } \Big ( \frac { \delta ^ { 3 } } { 2 } \sum _ { k < T } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } \geq \lambda _ { \mathsf { c u b } } \Big ) \: \mathsf { b y } \: \mathsf { m o n o t o n i c i t y }\tag{125}
$$

$$
\leq \frac{\mathbb{E}\left[\frac{\delta^{3}}{2} \sum_{k < t} \|g_{k}^{(\theta)}\|_{2}^{3}\right]}{\lambda_{\mathrm{sub}}}, \text { by Markov Inequality}.\tag{126}
$$

$$
\leq \frac { K ^ { 3 / 4 } d ^ { 3 / 2 } T \frac { \delta ^ { 3 } } { 2 } } { \lambda _ { \mathrm { c u b } } } , \mathrm { f o l l o w i n g ( 1 2 4 ) } .\tag{127}
$$

Taking $\lambda _ { \mathrm { c u b } } = C _ { \mathrm { c u b } } / \sqrt { d }$ , and plugging in $T \leq c _ { 2 } ( \log d ) / \delta$ and $\delta \leq c _ { 0 } \varepsilon / ( d \log d )$ , we have

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } \geq \frac { C _ { \mathsf { c u b } } } { \sqrt { d } } \right) \leq \frac { c _ { 2 } , c _ { 0 } ^ { 2 } , K ^ { 3 / 4 } } { 2 C _ { \mathsf { c u b } } } \cdot \frac { \varepsilon ^ { 2 } } { \operatorname { l o g } d } .\tag{128}
$$

Choose $C _ { \mathrm { c u b } }$ large enough (absorbing constants) and take d sufficiently large so that $\begin{array} { r } { \frac { \varepsilon ^ { 2 } } { \log d } \leq \varepsilon / 1 0 } \end{array}$ we obtain

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } \geq \frac { C _ { \mathsf { c u b } } } { \sqrt { d } } \right) \leq \frac { \varepsilon } { 1 0 }\tag{129}
$$

Plugging it in the η bound in (116) it becomes

$$
\eta _ { t } \leq C _ { \eta } \Big ( \eta _ { 0 } + \underbrace { \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } } _ { 1 } + \Lambda _ { \eta } + \frac { C _ { \mathsf { c u b } } } { \sqrt { d } } \Big ) ,\tag{130}
$$

with high probability. The bound of 1 is contingent to dynamics’s phase that we will derive it later. We later bound them in Step 1 of the Phase I proof (Lemma D.13) and Step 1(a) of the Phase II proof (Lemma D.16).

**Good event for** $\eta$ **iteration** Define

$$
E _ { T } ^ { ( \eta ) } : = E _ { T } ^ { ( \eta , M ) } \cap E _ { T } ^ { ( \eta , 2 ) } \cap E _ { T } ^ { ( \eta , 3 ) } ,\tag{131}
$$

where

$$
E _ { T } ^ { ( \eta , M ) } : = \left\{ \operatorname* { m a x } _ { i \leq d } \operatorname* { s u p } _ { t \leq T } \left| \delta \sum _ { k < t } \xi _ { k , i } ^ { ( \theta ) } \right| \leq \Lambda _ { \eta } \right\} ,\tag{132}
$$

$$
E _ { T } ^ { ( \eta , 2 ) } : = \left\{ \frac { \delta ^ { 2 } } { 2 } \sum _ { k < T } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 2 } \leq \frac { 1 } { 4 } \right\} ,\tag{133}
$$

$$
E _ { T } ^ { ( \eta , 3 ) } : = \left\{ \operatorname* { s u p } _ { t \leq T } \frac { \delta ^ { 3 } } { 2 } \sum _ { k < t } \| g _ { k } ^ { ( \theta ) } \| _ { 2 } ^ { 3 } \leq \frac { C _ { \operatorname { c u b } } } { \sqrt { d } } \right\} .\tag{134}
$$

Therefore, with Bound (119) from Lemma E.7 to ensure (132), Bound (115) to ensure (133), and Bound (129) to ensure (134), we obtain a union bound,

$$
\mathbb { P } \big ( ( E _ { T } ^ { ( \eta ) } ) ^ { c } \big ) \leq \mathbb { P } \big ( ( E _ { T } ^ { ( \eta , M ) } ) ^ { c } \big ) + \mathbb { P } \big ( ( E _ { T } ^ { ( \eta , 2 ) } ) ^ { c } \big ) + \mathbb { P } \big ( ( E _ { T } ^ { ( \eta , 3 ) } ) ^ { c } \big ) \leq K \varepsilon ,\tag{135}
$$

after increasing K.

## D.1.4 Martingale and Discretization Error Control for $\Omega _ { t }$ and $\omega _ { t }$

As a discrete analogy of Lemma C.7, we next provide the control of third moment quantities $\begin{array} { r } { \Omega _ { t } : = \| \theta _ { t } \| _ { 3 } ^ { 3 } = \sum _ { i = 1 } ^ { d } | \theta _ { t , i } | ^ { 3 } } \end{array}$ , and $\begin{array} { r } { \omega _ { t } : = \sum _ { i = 1 } ^ { d } \bigl ( | \theta _ { t , i } |   +   | \theta _ { i } ^ { * } | \bigr ) ^ { 3 } } \end{array}$ , upon their martingale and discretizatio noises.

**Lemma D.12** (Third-moment control for SGD through Phase I). Let $\Omega _ { t }$ and ω<sub>t</sub> follow the definition made in Lemma C.7. Fix $T \in \mathbb { N }$ with $T \delta \leq C _ { T }$ log d. Under Assumption $\dot { D . I , }$ Lemma ${ \dot { E . 7 } } ,$ and Corollary $D . I O ,$ there is an event $E _ { T } ^ { ( \Omega ) }$ satisfying

$$
\mathbb { P } \big ( ( E _ { T } ^ { ( \Omega ) } ) ^ { c } \big ) \leq K _ { \Omega } \varepsilon
$$

such that the following holds. Work on $\mathcal { E } _ { 0 } \cap E _ { T } ^ { ( \Omega ) }$ . Let

$$
\tau _ { A } : = \operatorname* { i n f } \{ t : Z _ { t } ^ { 2 } \geq A \eta _ { t } \} , \qquad \tau _ { B } : = \operatorname* { i n f } \{ t : \rho _ { t } \geq 1 / 2 \: { o r } \: \chi _ { t } \geq 1 / 2 \} , \qquad \tau _ { + } : = \operatorname* { i n f } \{ t : \rho _ { t } < 0 \: { o r } \: \chi _ { t } < 0 \} ,
$$

and set

$$
\sigma : = \tau _ { A } \wedge \tau _ { B } \wedge \tau _ { + } \wedge T .
$$

Suppose that, for some constant $C _ { \eta } > 0 ,$

$$
\eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } \qquad ( 0 \leq t \leq \sigma ) .\tag{136}
$$

Then, for all sufficiently large d,

$$
\Omega _ { t } \leq C _ { \Omega } \frac { 1 + t \delta } { \sqrt { d } } , \qquad \omega _ { t } \leq C _ { \omega } \frac { 1 + t \delta } { \sqrt { d } } , \qquad 0 \leq t \leq \sigma .\tag{137}
$$

The constants $K _ { \Omega } , C _ { \Omega } , C _ { \omega }$ depend only on model constants, $A , C _ { \eta } , C _ { T } ,$ , and the step-size regime.

Proof. Write $g _ { t } : = g _ { t } ^ { ( \bar { \theta } ) } , \bar { g } _ { t } : = \mathbb { E } [ g _ { t } \mid \mathcal { F } _ { t } ]$ , and $\xi _ { t } : = g _ { t } - \bar { g } _ { t }$ . Since $g _ { t } \perp \theta _ { t }$ , the normalized spherical update is

$$
\theta _ { t + 1 } = a _ { t } ( \theta _ { t } - \delta g _ { t } ) , \qquad a _ { t } = ( 1 + \delta ^ { 2 } \| g _ { t } \| _ { 2 } ^ { 2 } ) ^ { - 1 / 2 } \leq 1 .
$$

Hence

$$
\Omega _ { t + 1 } = \| \theta _ { t + 1 } \| _ { 3 } ^ { 3 } \leq \| \theta _ { t } - \delta g _ { t } \| _ { 3 } ^ { 3 } .
$$

We use the elementary inequality

$$
| x - y | ^ { 3 } \leq | x | ^ { 3 } - 3 | x | x   y + C \big ( | x | y ^ { 2 } + | y | ^ { 3 } \big ) , \qquad x , y \in \mathbb { R } .
$$

Applying it coordinatewise with $x = \theta _ { t , i }$ and $y = \delta g _ { t , i }$ , and letting $v _ { t } : = \big ( | \theta _ { t , i } | \theta _ { t , i } \big ) _ { i = 1 } ^ { d }$ , gives

$$
\Omega _ { t + 1 } \leq \Omega _ { t } - 3 \delta \langle v _ { t } , \bar { g } _ { t } \rangle - 3 \delta \langle v _ { t } , \xi _ { t } \rangle + C \delta ^ { 2 } \sum _ { i = 1 } ^ { d } | \theta _ { t , i } | g _ { t , i } ^ { 2 } + C \delta ^ { 3 } \| g _ { t } \| _ { 3 } ^ { 3 } .\tag{138}
$$

Since $\begin{array} { r } { \| v _ { t } \| _ { 1 } = \sum _ { i } | \theta _ { t , i } | ^ { 2 } = 1 , } \end{array}$

$$
- 3 \delta \langle v _ { t } , \bar { g } _ { t } \rangle \leq 3 \delta \| \bar { g } _ { t } \| _ { \infty } .
$$

Summing (138) gives

$$
\Omega _ { t } \leq \Omega _ { 0 } + 3 \delta \sum _ { k < t } \| \bar { g } _ { k } \| _ { \infty } + \mathcal { M } _ { t } ^ { ( \Omega ) } + C \mathcal { Q } _ { t } ^ { ( \Omega ) } + C \mathcal { C } _ { t } ^ { ( \Omega ) } ,\tag{139}
$$

where

$$
\mathcal { M } _ { t } ^ { ( \Omega ) } : = - 3 \delta \sum _ { k < t } \langle v _ { k } , \xi _ { k } \rangle ,
$$

$$
\mathcal { Q } _ { t } ^ { ( \Omega ) } : = \delta ^ { 2 } \sum _ { k < t } \sum _ { i = 1 } ^ { d } | \theta _ { k , i } | g _ { k , i } ^ { 2 } , \qquad \mathcal { C } _ { t } ^ { ( \Omega ) } : = \delta ^ { 3 } \sum _ { k < t } \| g _ { k } \| _ { 3 } ^ { 3 } .
$$

We first define the good event $E _ { T } ^ { ( \Omega ) }$ . Let

$$
\lambda _ { \Omega , M } : = \frac { C _ { \Omega , M } } { \sqrt { d } } , \qquad \lambda _ { \Omega , Q } : = \frac { C _ { \Omega , Q } } { \sqrt { d } } , \qquad \lambda _ { \Omega , C } : = \frac { C _ { \Omega , C } } { \sqrt { d } } ,
$$

where the constants will be chosen large. Set

$$
E _ { T } ^ { ( \Omega ) } : = \left\{ \operatorname* { s u p } _ { t \leq T } | \mathcal { M } _ { t } ^ { ( \Omega ) } | \leq \lambda _ { \Omega , M } \right\} \cap \left\{ \operatorname* { s u p } _ { t \leq T } \mathcal { Q } _ { t } ^ { ( \Omega ) } \leq \lambda _ { \Omega , Q } \right\} \cap \left\{ \operatorname* { s u p } _ { t \leq T } \mathcal { C } _ { t } ^ { ( \Omega ) } \leq \lambda _ { \Omega , C } \right\} .\tag{140}
$$

We verify that this event has high probability. The process $\mathcal { M } _ { t } ^ { ( \Omega ) }$ is a martingale. Moreover,

$$
\| v _ { k } \| _ { 2 } ^ { 2 } = \sum _ { i } | \theta _ { k , i } | ^ { 4 } \leq \sum _ { i } | \theta _ { k , i } | ^ { 2 } = 1 .
$$

By Lemma E.7,

$$
\mathbb { E } \big [ \langle v _ { k } , \xi _ { k } \rangle ^ { 2 } \mid \mathcal { F } _ { k } \big ] \leq K .
$$

Thus Doob’s $L ^ { 2 }$ inequality gives

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } | \mathcal { M } _ { t } ^ { ( \Omega ) } | \geq \lambda _ { \Omega , M } \right) \leq \frac { K T \delta ^ { 2 } } { \lambda _ { \Omega , M } ^ { 2 } } = \frac { K T \delta ^ { 2 } d } { C _ { \Omega , M } ^ { 2 } } \leq \frac { K C _ { T } c _ { 0 } } { C _ { \Omega , M } ^ { 2 } } \varepsilon .
$$

Choosing $C _ { \Omega , M }$ large makes this contribution $O ( \varepsilon )$

Next, by the coordinate moment bound proved in Corollary D.10 and (118), we have

$$
\mathbb { E } [ g _ { k , i } ^ { 2 } \mid \mathcal { F } _ { k } ] \leq K \qquad \mathsf { u n i f o r m l y \; i n } \; i , k .
$$

Therefore

$$
\mathbb { E } \left[ \sum _ { i } | \theta _ { k , i } | g _ { k , i } ^ { 2 } \right| \mathcal { F } _ { k } \Bigg ] \leq K \sum _ { i } | \theta _ { k , i } | \leq K \sqrt { d } .
$$

Hence

$$
\mathbb { E } [ \mathcal { Q } _ { T } ^ { ( \Omega ) } ] \leq K T \delta ^ { 2 } \sqrt { d } .
$$

By Markov’s inequality,

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } \mathcal { Q } _ { t } ^ { ( \Omega ) } \geq \lambda _ { \Omega , Q } \right) \leq \frac { K T \delta ^ { 2 } \sqrt { d } } { C _ { \Omega , Q } / \sqrt { d } } = \frac { K T \delta ^ { 2 } d } { C _ { \Omega , Q } } \leq \frac { K C _ { T } c _ { 0 } } { C _ { \Omega , Q } } \varepsilon .
$$

Choosing $C _ { \Omega , Q }$ large makes this contribution $O ( \varepsilon )$

Similarly, the same coordinate moment bounds imply

$$
\mathbb { E } [ | g _ { k , i } | ^ { 3 } \mid \mathcal { F } _ { k } ] \leq K , \qquad \mathbb { E } [ \| g _ { k } \| _ { 3 } ^ { 3 } \mid \mathcal { F } _ { k } ] \leq K d .
$$

Thus

$$
\mathbb { E } [ \mathcal { C } _ { T } ^ { ( \Omega ) } ] \leq K T \delta ^ { 3 } d .
$$

Again by Markov’s inequality,

$$
\mathbb { P } \left( \operatorname* { s u p } _ { t \leq T } \mathcal { C } _ { t } ^ { ( \Omega ) } \geq \lambda _ { \Omega , C } \right) \leq \frac { K T \delta ^ { 3 } d } { C _ { \Omega , C } / \sqrt { d } } = \frac { K T \delta ^ { 3 } d ^ { 3 / 2 } } { C _ { \Omega , C } } .
$$

Since $T \delta \leq C _ { T }$ log d and $\delta   \leq   c _ { 0 } \varepsilon / ( d \log d )$ , the last display is $o ( \varepsilon )$ for d large. Therefore, after increasing the constants if necessary,

$$
\mathbb { P } \big ( ( E _ { T } ^ { ( \Omega ) } ) ^ { c } \big ) \leq K _ { \Omega } \varepsilon .\tag{141}
$$

It remains to prove the pathwise bound on $\Omega _ { t } .$ Work on $\mathcal { E } _ { 0 } \cap E _ { T } ^ { ( \Omega ) }$ . From (139) and (140),

$$
\Omega _ { t } \leq \Omega _ { 0 } + 3 \delta \sum _ { k < t } \| \bar { g } _ { k } \| _ { \infty } + \frac { C } { \sqrt { d } } , \qquad t \leq T .\tag{142}
$$

We now bound the mean-field term for $t \leq \sigma$ . Since $k < \sigma$ implies $k < \tau _ { + }$ , we have $\rho _ { k } , \chi _ { k } \geq 0$ Since $k < \sigma$ also implies $k < \tau _ { A }$ , we have $Z _ { k } ^ { 2 } < A \eta _ { k }$ . By (48) in Lemma C.4,

$$
\begin{aligned} { \| \bar { g } _ { k } \| _ { \infty } \leq C Z _ { k } \| \theta ^ { * } \| _ { \infty } + C Z _ { k } ^ { 2 } \eta _ { k } + C \eta _ { k } ^ { 2 } . } \\ \end{aligned}
$$

On $\mathcal { E } _ { 0 } , \| \theta ^ { * } \| _ { \infty } \leq C \sqrt { \operatorname { l o g } d / d } .$ Using $Z _ { k } ^ { 2 } < A \eta _ { k }$ and the assumed envelope for $\eta _ { k }$ , we obtain

$$
Z _ { k } \| \theta ^ { * } \| _ { \infty } \leq \sqrt { A \eta _ { k } } \left\| \theta ^ { * } \right\| _ { \infty } \leq C \sqrt { \frac { \sqrt { \operatorname { l o g } d } + 1 + k \delta } { \sqrt { d } } } \sqrt { \frac { \operatorname { l o g } d } { d } } .
$$

Since $k \delta \leq T \delta \leq C _ { T }$ log d, the right-hand side is bounded by $C ( \log d ) d ^ { - 3 / 4 }   \leq   C d ^ { - 1 / 2 }$ for all sufficiently large d. Also, $\widetilde { Z _ { k } ^ { 2 } } \eta _ { k } \leq \widetilde { A } \eta _ { k } ^ { 2 }$ . Hence, for $k < \sigma$

$$
\| \bar { g } _ { k } \| _ { \infty } \leq \frac { C } { \sqrt { d } } + C \eta _ { k } ^ { 2 } .\tag{143}
$$

Therefore, for $t \leq \sigma ,$

$$
\delta \sum _ { k < t } \| \bar { g } _ { k } \| _ { \infty } \leq C \frac { t \delta } { \sqrt { d } } + C \delta \sum _ { k < t } \eta _ { k } ^ { 2 } .
$$

Using the assumed η-envelope,

$$
\delta \sum _ { k < t } \eta _ { k } ^ { 2 } \leq \frac { C } { d } \delta \sum _ { k < t } \bigl ( \sqrt { \operatorname { l o g } d } + 1 + k \delta \bigr ) ^ { 2 } \leq \frac { C ( \operatorname { l o g } d ) ^ { 3 } } { d } = o ( d ^ { - 1 / 2 } ) .
$$

Plugging this into (142), and using $\Omega _ { 0 } \leq C / \sqrt { d }$ on $\mathcal { E } _ { 0 }$ , gives

$$
\Omega _ { t } \leq C \frac { 1 + t \delta } { \sqrt { d } } , \qquad 0 \leq t \leq \sigma .
$$

This proves the desired $\Omega _ { t }$ -bound.

Finally,

$$
\omega _ { t } = \sum _ { i } \bigl ( | \theta _ { t , i } | + | \theta _ { i } ^ { * } | \bigr ) ^ { 3 } \leq 4 \sum _ { i } | \theta _ { t , i } | ^ { 3 } + 4 \sum _ { i } | \theta _ { i } ^ { * } | ^ { 3 } = 4 \Omega _ { t } + 4 \| \theta ^ { * } \| _ { 3 } ^ { 3 } .
$$

On $\mathcal { E } _ { 0 } , \| \theta ^ { * } \| _ { 3 } ^ { 3 } \leq C / \sqrt { d } .$ Therefore

$$
\omega _ { t } \leq C _ { \omega } \frac { 1 + t \delta } { \sqrt { d } } , \qquad 0 \leq t \leq \sigma .
$$

This completes the proof.

## D.2 Weak Recovery Dynamics

**Good Events for Weak Recovery** Now, we define the good event for weak recovery by taking the intersection of $\mathcal { E } _ { \mathrm { d e l o c } }$ from B.2 $E _ { T } ^ { ( T ) }$ from $( 7 8 ) , E _ { T } ^ { ( Z ) }$ from (101), $E _ { T } ^ { ( \rho , \chi ) }$ from (104), ET $E _ { T } ^ { ( \eta ) }$ from (131), and $E _ { T } ^ { ( \Omega ) }$ from (140):

$$
\mathcal { G } _ { T } ^ { \operatorname { w e a k } } : = \mathcal { E } _ { 0 } \cap E _ { T } ^ { ( T ) } \cap E _ { T } ^ { ( Z ) } \cap E _ { T } ^ { ( \rho , \chi ) } \cap E _ { T } ^ { ( \eta ) } \cap E _ { T } ^ { ( \Omega ) } .\tag{144}
$$

With their respective probabilistic controls made in (21), (89), (103), (105), (135), (141), they are true with probability $( \dot { 1 } - K _ { \mathrm { a l g } } \varepsilon ) ( 1 - d ^ { - K _ { \mathrm { i n i } } } . )$

## D.2.1 Phase I Dynamics, Weak Recovery

**Lemma D.13** (Phase I: pull-up to the signal-dominant scale). Work on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$ . Then, up to $\tau _ { A } \wedge \tau _ { B } ,$

$$
\eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } , \qquad \omega _ { t } \leq C _ { \omega } \frac { 1 + t \delta } { \sqrt { d } } .\tag{145}
$$

Moreover,

$$
\tau _ { A } < \tau _ { B } , \qquad \tau _ { + } > \tau _ { A } , \qquad \tau _ { A } \delta \leq C \operatorname { l o g } d , \qquad Z _ { \tau _ { A } } \geq c _ { A } d ^ { - 1 / 4 } .\tag{146}
$$

Equivalently,

$$
\rho _ { t } , \chi _ { t } > 0 \qquad \mathit { f o r \; a l l } \; 0 \leq t \leq \tau _ { A } .\tag{147}
$$

Finally,

$$
Z _ { \tau _ { A } } \leq C _ { A } \sqrt { \operatorname { l o g } d } \thinspace d ^ { - 1 / 4 } + o ( 1 ) .\tag{148}
$$

Proof. Work throughout on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$ . We use the favorable initialization event in the form

$$
\rho _ { 0 } , \chi _ { 0 } \geq \frac { z _ { - } } { \sqrt { d } } , \qquad \eta _ { 0 } \leq C \sqrt { \frac { \operatorname { l o g } d } { d } } ,
$$

where $z _ { - } > 0$ is fixed large enough below. Recall that

$$
\tau _ { + } : = \operatorname* { i n f } \{ t : \rho _ { t } < 0 \; { \operatorname { o r } } \; \chi _ { t } < 0 \} .
$$

Set

$$
\sigma : = \tau _ { A } \wedge \tau _ { B } \wedge \tau _ { + } \wedge T .
$$

It is enough to prove the desired estimates up to σ, and then show that $\sigma = \tau _ { A }$

**Step 1: Phase-I** η**-envelope.** Let

$$
\Theta _ { t } : = \operatorname* { m a x } _ { 0 \leq s \leq t } \eta _ { s } , \qquad H _ { I } ( t ) : = K _ { I } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } ,
$$

where $K _ { I }$ will be chosen large. By the discrete $\eta \cdot$ estimate (130), on $E _ { T } ^ { ( \eta ) }$ ,

$$
\eta _ { t } \leq C \left( \eta _ { 0 } + \delta \sum _ { k < t } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + \Lambda _ { \eta } + \frac { C _ { \operatorname { c u b } } } { \sqrt { d } } \right) , \qquad t \leq T .
$$

The definition of $E _ { T } ^ { ( \eta ) }$ gives

$$
\Lambda _ { \eta } \leq C \sqrt { \frac { \operatorname { l o g } ( 4 0 d / \varepsilon ) } { d } } \leq C \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } , \qquad t \leq T ,
$$

For $k < \sigma$ , we have $k < \tau _ { + }$ , hence $\rho _ { k } , \chi _ { k } \geq 0$ , and also $k < \tau _ { A }$ , hence $Z _ { k } ^ { 2 } < A \eta _ { k }$ . The population $\ell _ { \infty } .$ -gradient bound (48) gives

$$
\| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } \leq C Z _ { k } \| \theta ^ { * } \| _ { \infty } + C Z _ { k } ^ { 2 } \eta _ { k } + C \eta _ { k } ^ { 2 } .
$$

Using $Z _ { k } ^ { 2 } < A \eta _ { k }$ , this becomes

$$
\| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } \leq C \sqrt { \eta _ { k } } \left\| \theta ^ { * } \right\| _ { \infty } + C \eta _ { k } ^ { 2 } .
$$

Since $\begin{array} { r } { \| \theta ^ { * } \| _ { \infty } \leq C \sqrt { \log d / d } , } \end{array}$ , and since throughout the bootstrap $k \delta \leq T \delta \leq C _ { T }$ log d, the implication $\eta _ { k } \leq H _ { I } ( k )$ gives

$$
\sqrt { \eta _ { k } } \left\| \theta ^ { * } \right\| _ { \infty } \leq C \frac { \operatorname { l o g } d } { d ^ { 3 / 4 } } \leq \frac { C } { \sqrt { d } }
$$

for all sufficiently large d. Thus, under the bootstrap,

$$
\| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } \leq \frac { C } { \sqrt { d } } + C \eta _ { k } ^ { 2 } .
$$

Let

$$
\tau _ { H } : = \operatorname* { i n f } \{ t \leq \sigma : \Theta _ { t } > H _ { I } ( t ) \} .
$$

Suppose for contradiction that $\tau _ { H } \leq \sigma$ . Then for every $k < \tau _ { H } , \eta _ { k } \leq \Theta _ { k } \leq H _ { I } ( k )$ , and therefore

$$
\delta \sum _ { k < \tau _ { H } } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } \leq C \frac { \tau _ { H } \delta } { \sqrt { d } } + C \delta \sum _ { k < \tau _ { H } } H _ { I } ( k ) ^ { 2 } .
$$

Moreover,

$$
\delta \sum _ { k < \tau _ { H } } H _ { I } ( k ) ^ { 2 } \leq \frac { C K _ { I } ^ { 2 } } { d } \delta \sum _ { k < \tau _ { H } } \bigl ( \sqrt { \operatorname { l o g } d } + 1 + k \delta \bigr ) ^ { 2 } \leq \frac { C ( \operatorname { l o g } d ) ^ { 3 } } { d } = o \biggl ( \frac { \sqrt { \operatorname { l o g } d } + 1 + \tau _ { H } \delta } { \sqrt { d } } \biggr ) \: .
$$

Combining the previous estimates with the bound on η<sub>t</sub>, we get

$$
\Theta _ { \tau _ { H } } \leq C \frac { \sqrt { \operatorname { l o g } d } + 1 + \tau _ { H } \delta } { \sqrt { d } } + o \bigg ( \frac { \sqrt { \operatorname { l o g } d } + 1 + \tau _ { H } \delta } { \sqrt { d } } \bigg ) \thinspace .
$$

Choosing $K _ { I }$ large enough, and then d large enough, gives

$$
\Theta _ { \tau _ { H } } \leq \frac { 1 } { 2 } H _ { I } ( \tau _ { H } ) ,
$$

contradicting the definition of $\tau _ { H }$ . Hence $\tau _ { H } > \sigma$ , and therefore

$$
\eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } , \qquad 0 \leq t \leq \sigma ,\tag{149}
$$

which is exactly the assumption (136) made in Lemma D.12. Alongside the condition $Z _ { t } ^ { 2 } < A \eta _ { t }$ for $t < \tau _ { A }$ , we can apply Lemma D.12 to obtain

$$
\omega _ { t } \leq C _ { \omega } \frac { 1 + t \delta } { \sqrt { d } } , \qquad 0 \leq t \leq \sigma .\tag{150}
$$

**Step 2: Positivity and scalar** Z**-pull-up.** For $t < \sigma ,$ we have $t < \tau _ { A }$ , hence $Z _ { t } ^ { 2 } < A \eta _ { t }$ . By Step 1,

$$
\eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

Thus

$$
Z _ { t } \leq C { \sqrt { \log d } }   d ^ { - 1 / 4 } = o ( 1 ) .
$$

For d large, $Z _ { t } \leq c _ { \mathrm { s m } } ,$ so we can apply Lemma C.6

$$
\dot { \rho } _ { t } \geq a \chi _ { t } - b \omega _ { t } , \qquad \dot { \chi } _ { t } \geq a \rho _ { t } - b \omega _ { t } .
$$

Combining this with Lemma D.2, the Taylor event $E _ { T } ^ { ( T ) }$ , and Lemma E.7, we obtain

$$
u _ { t + 1 } \geq \left[ ( 1 - C \delta ^ { 2 } d ) I + a \delta J \right] u _ { t } - C \delta \omega _ { t } \mathbf { 1 } + \varepsilon _ { t } ^ { ( u ) } , \qquad u _ { t } : = ( \rho _ { t } , \chi _ { t } ) ^ { \top } ,
$$

where

$$
J = \left( \begin{matrix} { 0 } & { 1 } \\ { 1 } & { 0 } \\ \end{matrix} \right) , \qquad \mathbf { 1 } = ( 1 , 1 ) ^ { \top } , \qquad \varepsilon _ { t } ^ { ( u ) } = \big ( N _ { t + 1 } ^ { ( \rho ) } - N _ { t } ^ { ( \rho ) } , N _ { t + 1 } ^ { ( \chi ) } - N _ { t } ^ { ( \chi ) } \big ) ^ { \top } .
$$

Let

$$
B : = ( 1 - C \delta ^ { 2 } d ) I + a \delta J .
$$

For d large, B has nonnegative entries. Its eigenvalues in the 1- and $(1, -1)^{\top}$ -directions are

$$
\gamma _ { + } : = 1 + a \delta - C \delta ^ { 2 } d , \qquad \gamma _ { - } : = 1 - a \delta - C \delta ^ { 2 } d .
$$

After decreasing a, we may assume

$$
\gamma _ { + } \geq 1 + \beta \delta , \qquad 0 < \gamma _ { - } < 1 , \qquad \beta > 0 .
$$

Unrolling the previous cooperative recursion and applying the summation-by-parts bounds to the Z-noise and D-noise gives, componentwise,

$$
\rho _ { t } , \chi _ { t } \geq \gamma _ { + } ^ { t } \left[ \frac { z _ { - } } { \sqrt { d } } - C \sum _ { k < t } \gamma _ { + } ^ { - ( k + 1 ) } \delta \omega _ { k } - C ( \lambda _ { Z } + \lambda _ { \rho } + \lambda _ { \chi } ) \right] , \qquad 0 \leq t \leq \sigma .\tag{151}
$$

Indeed, the Z-noise is controlled by Corollary E.9, while the contracting D-noise is controlled by Corollary E.10.

By (150),

$$
\sum _ { k < t } \gamma _ { + } ^ { - ( k + 1 ) } \delta \omega _ { k } \leq \frac { C } { \sqrt { d } } \left( \delta \sum _ { k \geq 0 } \gamma _ { + } ^ { - ( k + 1 ) } + \delta ^ { 2 } \sum _ { k \geq 0 } k \gamma _ { + } ^ { - ( k + 1 ) } \right) \leq \frac { C } { \sqrt { d } } .
$$

Since

$$
\lambda _ { Z } + \lambda _ { \rho } + \lambda _ { \chi } = O ( d ^ { - 1 / 2 } ) ,
$$

choosing $z _ { - }$ larger than the constants in the bracket yields

$$
\rho _ { t } , \chi _ { t } > 0 , \qquad 0 \leq t \leq \sigma .\tag{152}
$$

In particular, $\sigma \neq \tau _ { + }$

Now sum the two one-step inequalities. For

$$
\varepsilon _ { t } ^ { ( Z ) } : = N _ { t + 1 } ^ { ( Z ) } - N _ { t } ^ { ( Z ) } ,
$$

we get

$$
Z _ { t + 1 } \geq ( 1 + \beta \delta ) Z _ { t } - C \delta \omega _ { t } + \varepsilon _ { t } ^ { ( Z ) } , \qquad t < \sigma .
$$

Set $\gamma : = 1 + \beta \delta$ . Multiplying by $\gamma ^ { - ( t + 1 ) }$ and summing,

$$
\gamma ^ { - t } Z _ { t } \geq Z _ { 0 } - C \sum _ { k < t } \gamma ^ { - ( k + 1 ) } \delta \omega _ { k } + \sum _ { k < t } \gamma ^ { - ( k + 1 ) } \varepsilon _ { k } ^ { ( Z ) } .
$$

The weighted ω-sum is $O ( d ^ { - 1 / 2 } )$ by (150). Also, on $E _ { T } ^ { ( Z ) }$

$$
\operatorname* { s u p } _ { u \leq T } | N _ { u } ^ { ( Z ) } | \leq 2 \lambda _ { Z } ,
$$

so Corollary E.9 gives

$$
\left| \sum _ { k < t } \gamma ^ { - ( k + 1 ) } \varepsilon _ { k } ^ { ( Z ) } \right| \leq 4 \lambda _ { Z } .
$$

Since $Z _ { 0 } \geq 2 z _ { - } d ^ { - 1 / 2 }$ , increasing $z _ { - }$ if necessary gives a constant $c _ { - } > 0$ such that

$$
Z _ { t } \geq \frac { c _ { - } } { \sqrt { d } } \gamma ^ { t } , \qquad 0 \leq t \leq \sigma .\tag{153}
$$

**Step 3: Some stopping event occurs by** $O ( \delta ^ { - 1 } \log d )$ Let

$$
t _ { 0 } : = \left\lceil c _ { 6 } \delta ^ { - 1 } \log d \right\rceil ,
$$

where $c _ { 6 }$ will be chosen large. Choose the weak-recovery horizon constant $C _ { T }$ so that $t _ { 0 }   <   T$ Suppose, for contradiction, that $\sigma > t _ { 0 }$ . Then $t _ { 0 } < \tau _ { A }$ , hence

$$
Z _ { t _ { 0 } } ^ { 2 } < A \eta _ { t _ { 0 } } .
$$

Using (153) and (149),

$$
\frac { c _ { - } ^ { 2 } } { d } \gamma ^ { 2 t _ { 0 } } \leq Z _ { t _ { 0 } } ^ { 2 } < A \eta _ { t _ { 0 } } \leq C \frac { \sqrt { \operatorname { l o g } d } + 1 + t _ { 0 } \delta } { \sqrt { d } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

Since log $\gamma \geq c \delta$ for some $c > 0 .$ , we have

$$
\gamma ^ { 2 t _ { 0 } } \geq d ^ { 2 c c _ { 6 } + o ( 1 ) } .
$$

Choosing $c _ { 6 }$ so large that 2cc<sub>6</sub> $> 1 / 2$ gives a contradiction for all large d. Therefore

$$
\sigma \leq t _ { 0 } , \qquad \sigma \delta \leq c _ { 6 } \operatorname { l o g } d + O ( \delta ) .\tag{154}
$$

**Step 4: The first stopping event is** $\tau _ { A }$ . Since $t _ { 0 } < T$ , (154) implies $\sigma \neq T$ . By (152), $\sigma \neq \tau _ { + }$ Thus σ is either $\tau _ { A } \; \mathbf { o r } \; \tau _ { B }$

Suppose for contradiction that $\sigma = \tau _ { B } \leq \tau _ { A }$ . Since $\tau _ { B } \leq t _ { 0 }$ , at time $\tau _ { B } - 1$ we have

$$
Z _ { \tau _ { B } - 1 } ^ { 2 } < A \eta _ { \tau _ { B } - 1 } .
$$

Thus, by (149),

$$
Z _ { \tau _ { B } - 1 } \leq C \frac { \sqrt { \operatorname { l o g } d } } { d ^ { 1 / 4 } } = o ( 1 ) .
$$

The one-step expansion gives

$$
Z _ { \tau _ { B } } = Z _ { \tau _ { B } - 1 } + \delta F _ { \tau _ { B } - 1 } ^ { ( Z ) } + \varepsilon _ { \tau _ { B } - 1 } ^ { ( Z ) } .
$$

By Lemma E.7,

$$
| F _ { t } ^ { ( Z ) } | \leq C \sqrt { d } + C \delta d ,
$$

and hence

$$
\delta | F _ { t } ^ { ( Z ) } | \leq C \delta \sqrt { d } + C \delta ^ { 2 } d = o ( 1 ) .
$$

Also,

$$
| \varepsilon _ { \tau _ { B } - 1 } ^ { ( Z ) } | \leq | N _ { \tau _ { B } } ^ { ( Z ) } | + | N _ { \tau _ { B } - 1 } ^ { ( Z ) } | \leq 4 \lambda _ { Z } = o ( 1 ) .
$$

Therefore $Z _ { \tau _ { B } } = o ( 1 )$ . But (152) gives $\rho _ { \tau _ { B } } , \chi _ { \tau _ { B } } > 0 ,$ , and by definition of $\tau _ { B }$ , one of $\rho _ { \tau _ { B } } , \chi _ { \tau _ { B } }$ is at least $1 / 2$ . Hence $\widehat { Z _ { \tau _ { B } } } \geq 1 / 2$ , a contradiction. Therefore

$$
\sigma = \tau _ { A } , \qquad \tau _ { A } < \tau _ { B } , \qquad \tau _ { A } \delta \leq C \operatorname { l o g } d .
$$

The bounds

$$
\eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } , \qquad \omega _ { t } \leq C _ { \omega } \frac { 1 + t \delta } { \sqrt { d } }
$$

now hold for all $t \leq \tau _ { A }$ , and since $\tau _ { A } < \tau _ { B }$ , also up to $\tau _ { A } \wedge \tau _ { B }$

**Step 5: Size of** $Z _ { \tau _ { A } }$ . By definition of $\tau _ { A }$ ,

$$
Z _ { \tau _ { A } } ^ { 2 } \geq A \eta _ { \tau _ { A } } .
$$

Since $\theta _ { \tau _ { A } } \in \mathbb { S } ^ { d - 1 }$ ,

$$
\| \theta _ { \tau _ { A } } \| _ { \infty } \geq d ^ { - 1 / 2 } ,
$$

and therefore $\eta _ { \tau _ { A } } \geq d ^ { - 1 / 2 }$ . Hence

$$
Z _ { \tau _ { A } } \geq \sqrt { A }   d ^ { - 1 / 4 } .
$$

This proves the lower bound with $c _ { A } : = { \sqrt { A } }$

For the upper bound, first note that $\tau _ { A } \geq 1$ for large $d ,$ since $Z _ { 0 } ^ { 2 } = O ( d ^ { - 1 } )$ while $\eta _ { 0 } \geq d ^ { - 1 / 2 }$ . Hence $\tau _ { A } - 1 < \tau _ { A }$ , and so

$$
Z _ { \tau _ { A } - 1 } ^ { 2 } < A \eta _ { \tau _ { A } - 1 } .
$$

Using the η-bound and $\tau _ { A } \delta \leq C$ log d,

$$
Z _ { \tau _ { A } - 1 } \leq C \frac { \sqrt { \operatorname { l o g } d } } { d ^ { 1 / 4 } } .
$$

The one-step expansion gives

$$
Z _ { \tau _ { A } } \leq Z _ { \tau _ { A } - 1 } + \delta | F _ { \tau _ { A } - 1 } ^ { ( Z ) } | + | \varepsilon _ { \tau _ { A } - 1 } ^ { ( Z ) } | .
$$

As above,

$$
\delta | F _ { \tau _ { A } - 1 } ^ { ( Z ) } | \leq C \delta \sqrt { d } + C \delta ^ { 2 } d = o ( 1 ) , \qquad | \varepsilon _ { \tau _ { A } - 1 } ^ { ( Z ) } | \leq 4 \lambda _ { Z } = o ( 1 ) .
$$

Therefore

$$
Z _ { \tau _ { A } } \leq C _ { A } \sqrt { \operatorname { l o g } d } \thinspace d ^ { - 1 / 4 } + o ( 1 ) .
$$

This completes the proof.

**Lemma D.14** (Entry balance at $\tau _ { A } )$ . Work on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$ , and assume the conclusions of Lemma D.13. Let

$$
D _ { t } : = \rho _ { t } - \chi _ { t } , \qquad \lambda _ { D } : = \lambda _ { \rho } + \lambda _ { \chi } .
$$

Then

$$
| D _ { \tau _ { A } } | \leq C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { \sqrt { d } } + C \lambda _ { D } + C \delta d \: \frac { \sqrt { \operatorname { l o g } d } } { d ^ { 1 / 4 } } .
$$

In particular,

$$
| D _ { \tau _ { A } } | = o ( Z _ { \tau _ { A } } ) .
$$

Hence, for all sufficiently large d,

$$
| D _ { \tau _ { A } } | \leq \frac { 1 } { 8 } Z _ { \tau _ { A } } .\tag{155}
$$

Proof. By Lemma D.13, on $0 \leq t \leq \tau _ { A }$ we have

$$
\tau _ { A } < \tau _ { B } , \qquad \tau _ { + } > \tau _ { A } , \qquad \tau _ { A } \delta \leq C \operatorname { l o g } d ,
$$

and for $t \leq \tau _ { A }$

$$
\eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } .
$$

Moreover, for $t < \tau _ { A }$

$$
Z _ { t } ^ { 2 } < A \eta _ { t } .
$$

Therefore, for $t < \tau _ { A }$

$$
Z _ { t } \leq C \frac { \sqrt { \operatorname { l o g } d } } { d ^ { 1 / 4 } } = o ( 1 ) .
$$

Thus, throughout the interval $0 \leq t < \tau _ { A }$ , the overlaps are nonnegative and lie in the small-overlap regime. Hence, by (52) from Lemma C.6,

$$
\dot { D } _ { t } = - \widetilde { C } ( 1 + \rho _ { t } \chi _ { t } ) D _ { t } + E _ { t } , \qquad | E _ { t } | \leq C ( Z _ { t } ^ { 2 } + \omega _ { t } ) .
$$

Now use the one-step SGD expansion. Let

$$
a _ { t } : = \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] , \qquad b _ { t } : = \mathbb { E } [ \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] .
$$

Subtracting the one-step overlap expansions gives

$$
D _ { t + 1 } = D _ { t } + \delta ( \dot { \rho } _ { t } - \dot { \chi } _ { t } ) - \frac { \delta ^ { 2 } } { 2 } ( a _ { t } \rho _ { t } - b _ { t } \chi _ { t } ) + \varepsilon _ { t } ^ { ( D ) } ,
$$

where

$$
\varepsilon _ { t } ^ { ( D ) } : = N _ { t + 1 } ^ { ( D ) } - N _ { t } ^ { ( D ) } , \qquad N _ { t } ^ { ( D ) } : = N _ { t } ^ { ( \rho ) } - N _ { t } ^ { ( \chi ) } .
$$

Decompose

$$
a _ { t } \rho _ { t } - b _ { t } \chi _ { t } = \frac { a _ { t } + b _ { t } } { 2 } D _ { t } + \frac { a _ { t } - b _ { t } } { 2 } Z _ { t } .
$$

Therefore

$$
D _ { t + 1 } = ( 1 - \alpha _ { t } \delta ) D _ { t } + \delta e _ { t } + \varepsilon _ { t } ^ { ( D ) } ,\tag{1}
$$

where

$$
\alpha _ { t } : = \widetilde { C } ( 1 + \rho _ { t } \chi _ { t } ) + \frac { \delta } { 4 } ( a _ { t } + b _ { t } ) ,
$$

and

$$
e _ { t } : = E _ { t } - \frac { \delta } { 4 } ( a _ { t } - b _ { t } ) Z _ { t } .
$$

By Lemma $E. 7, a_{t}, b_{t} \leq Kd$ . Hence

$$
\left| { e _ { t } } \right| \leq C ( Z _ { t } ^ { 2 } + \eta _ { t } ) + C \delta d \thinspace Z _ { t } .\tag{2}
$$

Also, since $\rho _ { t } , \chi _ { t } \geq 0 ,$

$$
\alpha _ { t } \geq \widetilde { C } .
$$

After reducing the step-size constant, we may assume

$$
0 \leq 1 - \alpha _ { t } \delta \leq 1 - \alpha _ { 0 } \delta < 1
$$

for a fixed $\alpha _ { 0 } > 0$

Unroll (1) up to $t = \tau _ { A }$ . Define

$$
P _ { m , t } : = \prod _ { \ell = m } ^ { t - 1 } ( 1 - \alpha _ { \ell } \delta ) , \qquad P _ { t , t } : = 1 .
$$

Then

$$
D _ { \tau _ { A } } = P _ { 0 , \tau _ { A } } D _ { 0 } + \sum _ { k = 0 } ^ { \tau _ { A } - 1 } P _ { k + 1 , \tau _ { A } } \delta e _ { k } + \sum _ { k = 0 } ^ { \tau _ { A } - 1 } P _ { k + 1 , \tau _ { A } } \varepsilon _ { k } ^ { ( D ) } .
$$

Since $0 \leq P _ { k + 1 , \tau _ { A } } \leq 1$

$$
| P _ { 0 , \tau _ { A } } D _ { 0 } | \leq | D _ { 0 } | \leq C d ^ { - 1 / 2 } ,
$$

by the favorable initialization event.

For the first forcing term, using $Z _ { k } ^ { 2 } \leq A \eta _ { k }$ for $k < \tau _ { A }$

$$
\delta \sum _ { k < \tau _ { A } } ( Z _ { k } ^ { 2 } + \eta _ { k } ) \leq C \delta \sum _ { k < \tau _ { A } } \eta _ { k } .
$$

By the Phase-I η-bound and $\tau _ { A } \delta \leq C \operatorname { l o g } d ,$

$$
\delta \sum _ { k < \tau _ { A } } \eta _ { k } \leq \frac { C } { \sqrt { d } } \delta \sum _ { k < \tau _ { A } } \bigl ( \sqrt { \operatorname { l o g } d } + 1 + k \delta \bigr ) \leq C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { \sqrt { d } } .\tag{3}
$$

For the discretization forcing term, since

$$
P _ { k + 1 , \tau _ { A } } \leq ( 1 - \alpha _ { 0 } \delta ) ^ { \tau _ { A } - 1 - k } ,
$$

we have

$$
\delta \sum _ { k < \tau _ { A } } P _ { k + 1 , \tau _ { A } } Z _ { k } \leq \left( \operatorname* { s u p } _ { k < \tau _ { A } } Z _ { k } \right) \delta \sum _ { j \geq 0 } ( 1 - \alpha _ { 0 } \delta ) ^ { j } \leq C \operatorname* { s u p } _ { k < \tau _ { A } } Z _ { k } .
$$

As observed above,

$$
\operatorname* { s u p } _ { k < \tau _ { A } } Z _ { k } \leq C \frac { \sqrt { \operatorname { l o g } d } } { d ^ { 1 / 4 } } .
$$

Therefore

$$
\delta \sum _ { k < \tau _ { A } } P _ { k + 1 , \tau _ { A } } \operatorname { \delta } d \thinspace Z _ { k } \leq C \delta d \thinspace \frac { \sqrt { \operatorname { l o g } d } } { d ^ { 1 / 4 } } .\tag{4}
$$

It remains to control the noise term. For fixed $\tau _ { A }$ , the weights

$$
P _ { k + 1 , \tau _ { A } } , \qquad 0 \leq k \leq \tau _ { A } - 1 ,
$$

lie in [0, 1] and are nondecreasing in k. On $E _ { T } ^ { ( \rho , \chi ) }$

$$
\operatorname* { s u p } _ { u \leq T } | N _ { u } ^ { ( D ) } | \leq 2 ( \lambda _ { \rho } + \lambda _ { \chi } ) = 2 \lambda _ { D } .
$$

Thus Lemma E.8 gives

$$
\left| \sum _ { k = 0 } ^ { \tau _ { A } - 1 } P _ { k + 1 , \tau _ { A } } \varepsilon _ { k } ^ { ( D ) } \right| \leq 4 \lambda _ { D } .\tag{5}
$$

Combining (2)–(5), and absorbing $| D _ { 0 } | \leq C d ^ { - 1 / 2 }$ into the first term, gives

$$
| D _ { \tau _ { A } } | \leq C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { \sqrt { d } } + C \lambda _ { D } + C \delta d \: \frac { \sqrt { \operatorname { l o g } d } } { d ^ { 1 / 4 } } .
$$

Finally, Lemma D.13 gives

$$
Z _ { \tau _ { A } } \geq c _ { A } d ^ { - 1 / 4 } .
$$

Hence

$$
\frac { | D _ { \tau _ { A } } | } { Z _ { \tau _ { A } } } \leq C \frac { ( \operatorname { l o g } d ) ^ { 2 } } { d ^ { 1 / 4 } } + C \frac { \lambda _ { D } } { d ^ { - 1 / 4 } } + C \delta d \sqrt { \operatorname { l o g } d } .
$$

Since $\lambda _ { D } = O ( d ^ { - 1 / 2 } )$ and

$$
\delta d \leq \frac { c _ { 0 } \varepsilon } { \log d } ,
$$

the right-hand side tends to zero. Therefore

$$
| D _ { \tau _ { A } } | = o ( Z _ { \tau _ { A } } ) .
$$

In particular, for all sufficiently large $d ,$

$$
| D _ { \tau _ { A } } | \leq \frac { 1 } { 8 } Z _ { \tau _ { A } } .
$$

Before Phase II, we provide another lemma below that controls the difference of drift

**Lemma D.15** (Balanced D-drift on the Phase-II band). Assume Lemma C.2. Let $D   : =   \rho - \chi ,$ $Z : = \rho + \chi ,$ and define

$$
\widetilde { C } : = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } > 0 .
$$

There exist constants $c _ { \mathrm { b d } }   \in   ( 0 , 1 / 8 )$ and $C _ { E }   >   0 ,$ , depending only on the model, such that the following holds. Suppose

$$
0 < Z \leq 2 c _ { \operatorname { b d } } , \qquad | D | \leq \frac { 1 } { 2 } Z .\tag{156}
$$

Then $\rho , \chi \geq 0 , | \rho | , | \chi | \leq 3 c _ { \mathrm { b d } } / 2 ,$ , and the population drifts satisfy

$$
\dot { \rho } - \dot { \chi } = - \widetilde { C } ( 1 + \rho \chi ) D + E ,\tag{157}
$$

where the error obeys the sharper bound

$$
| E | \leq C _ { E } ( Z ^ { 2 } + \eta ) .\tag{158}
$$

In particular, since $Z \leq 2 c _ { \mathrm { b d } } ,$ , one also has the weaker bound

$$
| E | \leq C _ { E } ( c _ { \operatorname { b d } } ^ { 2 } + \eta ) .\tag{159}
$$

Proof. From $Z = \rho + \chi$ and $D = \rho - \chi$

$$
\rho = \frac { Z + D } { 2 } , \qquad \chi = \frac { Z - D } { 2 } .
$$

The balance condition $| D | \leq Z / 2$ gives

$$
\frac { 1 } { 4 } Z \leq \rho , \chi \leq \frac { 3 } { 4 } Z .
$$

Thus $\rho , \chi \geq 0$ , and since $Z \leq 2 c _ { \mathrm { b d } }$ , we also have

$$
| \rho | , | \chi | \leq \frac { 3 } { 4 } Z \leq \frac { 3 } { 2 } c _ { \operatorname { b d } } < \frac { 1 } { 2 } .\tag{160}
$$

Let $L _ { G }$ denote the Gaussian-equivalent population loss. As in the proof of Lemma C.3,

$$
L _ { G } ( \theta , \beta ) = \Phi ( \chi , \rho ) , \qquad \Phi ( \chi , \rho ) = 2 \sum _ { k \geq 1 } \alpha _ { k } ^ { 2 } \left[ 1 - ( \kappa ( \rho ) \chi ) ^ { k } \right] ,
$$

where $\begin{array} { r } { \kappa ( \rho ) = \sum _ { \ell \geq 1 } a _ { \ell } ^ { 2 } \rho ^ { \ell } } \end{array}$ . Set

$$
q : = \kappa ( \rho ) \chi , \qquad A ( q ) : = \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } q ^ { k - 1 } .
$$

Then $A ( 0 ) = \alpha _ { 1 } ^ { 2 }$ . By the Gaussian β-gradient identity (30), equivalently by differentiating Φ in $\rho ,$ and by the corresponding χ-derivative displayed in the proof of Lemma C.3, the Gaussian-model overlap drifts are

$$
\dot { \rho } _ { G } = 2 \chi \: \kappa ^ { \prime } ( \rho ) A ( q ) ( 1 - \rho ^ { 2 } ) , \qquad \dot { \chi } _ { G } = 2 \kappa ( \rho ) A ( q ) ( 1 - \chi ^ { 2 } ) .\tag{161}
$$

We now expand these identities on the small band (156). Since $| \rho | \leq 3 c _ { \mathrm { b d } } / 2 < 1 / 2$ , the Hermite covariance function satisfies

$$
\kappa ( \rho ) = a _ { 1 } ^ { 2 } \rho + O ( \rho ^ { 2 } ) , \qquad \kappa ^ { \prime } ( \rho ) = a _ { 1 } ^ { 2 } + O ( | \rho | ) .\tag{162}
$$

Moreover, by (160), $q = \kappa ( \rho ) \chi = O ( Z ^ { 2 } )$ , so

$$
A ( q ) = \alpha _ { 1 } ^ { 2 } + O ( Z ^ { 2 } ) .\tag{163}
$$

Using (161)–(163),

$$
\dot { \rho } _ { G } = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \chi ( 1 - \rho ^ { 2 } ) + O ( Z ^ { 2 } ) ,
$$

because the error from $\kappa ^ { \prime } ( \rho )   -   a _ { 1 } ^ { 2 }   \mathrm { i s }   O ( | \chi | | \rho | ) = O ( Z ^ { 2 } )$ , and the error from $A ( q )   -   \alpha _ { 1 } ^ { 2 }   \mathrm { i s }   O ( | \chi | Z ^ { 2 } ) =$ $O ( Z ^ { 3 } )$ . Similarly,

$$
\dot { \chi } _ { G } = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 } \thinspace \rho ( 1 - \chi ^ { 2 } ) + O ( Z ^ { 2 } ) ,
$$

because $\kappa ( \rho ) - a _ { 1 } ^ { 2 } \rho = O ( \rho ^ { 2 } ) = O ( Z ^ { 2 } )$

Thus, with $\widetilde { C } : = 2 \alpha _ { 1 } ^ { 2 } a _ { 1 } ^ { 2 }$

$$
\dot { \rho } _ { G } = \widetilde { C } \thinspace \chi ( 1 - \rho ^ { 2 } ) + O ( Z ^ { 2 } ) , \qquad \dot { \chi } _ { G } = \widetilde { C } \thinspace \rho ( 1 - \chi ^ { 2 } ) + O ( Z ^ { 2 } ) .\tag{164}
$$

It remains to transfer the Gaussian drift estimates to the true population loss. By (24) and (25) from Lemma C.2,

$$
| \dot { \rho } - \dot { \rho } _ { G } | \leq C \eta , \qquad | \dot { \chi } - \dot { \chi } _ { G } | \leq C \eta .
$$

Combining this with (164), we get

$$
\dot { \rho } - \dot { \chi } = \widetilde { C } \big [ \chi ( 1 - \rho ^ { 2 } ) - \rho ( 1 - \chi ^ { 2 } ) \big ] + O ( Z ^ { 2 } + \eta ) .
$$

Finally,

$$
\chi ( 1 - \rho ^ { 2 } ) - \rho ( 1 - \chi ^ { 2 } ) = ( \chi - \rho ) ( 1 + \rho \chi ) = - D ( 1 + \rho \chi ) .\tag{165}
$$

Therefore

$$
\dot { \rho } - \dot { \chi } = - \widetilde { C } ( 1 + \rho \chi ) D + E , \qquad | E | \leq C _ { E } ( Z ^ { 2 } + \eta ) ,
$$

which proves (157) and (158). Since $Z \leq 2 c _ { \mathrm { b d } }$ , (159) follows immediately.

## D.2.2 Phase II Dynamics, Weak Recovery

**Lemma D.16** (Phase II: signal-dominated amplification and balance). Assume Lemmas D.13, D.14, and D.15. Work on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$ . There exist constants

$$
c _ { Z } \in ( 0 , c _ { \mathrm { b d } } \wedge 1 / 8 ) , \qquad C _ { 2 } , C _ { \eta , \mathrm { I I } } , C _ { \mathrm { I I } } > 0 ,
$$

depending only on the model constants, such that the following holds for all sufficiently large d. If

$$
C _ { \mathrm { I I } } \log d \leq T \delta \leq C _ { T } \log d ,
$$

and

$$
t ^ { * } : = \operatorname* { i n f } \{ t \geq \tau _ { A } : Z _ { t } \geq c _ { Z } \} ,
$$

then

$$
t ^ { * } \leq \tau _ { A } + \left\lceil C _ { 2 } \delta ^ { - 1 } \operatorname { l o g } d \right\rceil , \qquad Z _ { t ^ { * } } \in [ c _ { Z } , 2 c _ { Z } ] .
$$

Moreover, for every $\tau _ { A } \leq t \leq t ^ { * }$

$$
\eta _ { t } \leq C _ { \eta , { \operatorname { I I } } } \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad | D _ { t } | \leq \frac { 1 } { 2 } Z _ { t } .
$$

Consequently,

$$
\rho _ { t } , \chi _ { t } \geq \frac { 1 } { 4 } Z _ { t } \qquad ( \tau _ { A } \leq t \leq t ^ { * } ) ,\tag{166}
$$

with

$$
t ^ { * } < \tau _ { B } , \qquad \operatorname* { m i n } \{ \rho _ { t ^ { * } } , \chi _ { t ^ { * } } \} \geq \frac { c _ { Z } } { 4 } .\tag{167}
$$

Proof. Work on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$ . By Lemma D.13 and Lemma D.14,

$$
\tau _ { A } < \tau _ { B } , \qquad \tau _ { A } \delta \leq C \operatorname { l o g } d , \qquad Z _ { \tau _ { A } } \geq c _ { A } d ^ { - 1 / 4 } ,\tag{168}
$$

and

$$
\eta _ { \tau _ { A } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad Z _ { \tau _ { A } } = o ( 1 ) , \qquad | D _ { \tau _ { A } } | \leq \frac { 1 } { 8 } Z _ { \tau _ { A } } .\tag{169}
$$

Also, on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$

$$
\lambda _ { Z } , \lambda _ { D } = O ( d ^ { - 1 / 2 } ) = o ( Z _ { \tau _ { A } } ) .
$$

Choose

$$
H : = C _ { \eta , \operatorname { I I } } \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad T _ { 2 } : = \tau _ { A } + \left\lceil C _ { 2 } \delta ^ { - 1 } \operatorname { l o g } d \right\rceil .
$$

The constants $C _ { \eta , \mathrm { I I } } , c _ { Z }$ , and $C _ { 2 }$ will be fixed below, and $C _ { \mathrm { { I I } } }$ is chosen large enough so that $T _ { 2 } \leq T$ using $\tau _ { A } \delta \leq C \operatorname { l o g } d .$

Define the bootstrap stopping time

$$
\sigma : = \operatorname* { i n f } \left\{ t \geq \tau _ { A } : \eta _ { t } > H \: { \operatorname { o r } } \: Z _ { t } > 2 c _ { Z } \: { \operatorname { o r } } \: | D _ { t } | > \frac { 1 } { 2 } Z _ { t } \: { \operatorname { o r } } \: t = T _ { 2 } \right\} .
$$

At $t = \tau _ { A }$ , none of the first three clauses holds for large d. For $t < \sigma ,$

$$
0 < Z _ { t } \leq 2 c _ { Z } , \qquad | D _ { t } | \leq \frac { 1 } { 2 } Z _ { t } .
$$

Hence

$$
\rho _ { t } = \frac { Z _ { t } + D _ { t } } { 2 } , \qquad \chi _ { t } = \frac { Z _ { t } - D _ { t } } { 2 } , \qquad \frac { 1 } { 4 } Z _ { t } \leq \rho _ { t } , \chi _ { t } \leq \frac { 3 } { 4 } Z _ { t } .\tag{170}
$$

Taking $c _ { Z } < 1 / 3$ , this implies $\rho _ { t } , \chi _ { t } < 1 / 2$ , so all one-step expansions below are valid before $\sigma .$

**Step 1:** Z**-growth and no-drop.** Let

$$
\varepsilon _ { t } ^ { ( Z ) } : = N _ { t + 1 } ^ { ( Z ) } - N _ { t } ^ { ( Z ) } .
$$

For $t < \sigma$ , the one-step overlap expansion and the aggregate drift bound give

$$
Z _ { t + 1 } \geq Z _ { t } + \delta ( C _ { 9 } Z _ { t } - C _ { 1 1 } \eta _ { t } ) - C \delta ^ { 2 } d \thinspace Z _ { t } + \varepsilon _ { t } ^ { ( Z ) } .
$$

Since $\delta d = o ( 1 )$ , for large $d ,$

$$
C _ { 9 } - C \delta d \geq \frac { 3 } { 4 } C _ { 9 } .
$$

Set

$$
\tau _ { - } : = \operatorname* { i n f } \left\{ t \geq \tau _ { A } : Z _ { t } < \frac { 1 } { 2 } Z _ { \tau _ { A } } \right\} .
$$

For $t < \sigma \wedge \tau _ { - }$ , we have $Z _ { t } \geq Z _ { \tau _ { A } } / 2$ and $\eta _ { t } \leq H$ . Therefore

$$
\frac { \eta _ { t } } { Z _ { t } } \leq \frac { 2 H } { Z _ { \tau _ { A } } } \leq C \frac { \operatorname { l o g } d } { d ^ { 1 / 4 } } = o ( 1 ) .
$$

Thus, for large $d ,$

$$
C _ { 1 1 } \eta _ { t } \leq \frac { 1 } { 4 } C _ { 9 } Z _ { t } ,
$$

and hence

$$
Z _ { t + 1 } \geq ( 1 + \beta \delta ) Z _ { t } + \varepsilon _ { t } ^ { ( Z ) } , \qquad t < \sigma \wedge \tau _ { - } ,\tag{171}
$$

where $\beta : = C _ { 9 } / 2$ . Let $\gamma : = 1 + \beta \delta$

Unrolling (171), for every $s \geq 0$ with $\tau _ { A } + s < \sigma \wedge \tau _ { - }$

$$
Z _ { \tau _ { A } + s } \geq \gamma ^ { s } \left( Z _ { \tau _ { A } } + \sum _ { k = 0 } ^ { s - 1 } \gamma ^ { - ( k + 1 ) } \varepsilon _ { \tau _ { A } + k } ^ { ( Z ) } \right) .
$$

On $E _ { T } ^ { ( Z ) }$ , (102) gives

$$
\operatorname* { s u p } _ { u \leq T } | N _ { u } ^ { ( Z ) } | \leq 2 \lambda _ { Z } .
$$

By Corollary E.9 applied on the shifted interval starting at $\tau _ { A }$ ,

$$
\left| \sum _ { k = 0 } ^ { s - 1 } \gamma ^ { - ( k + 1 ) } \varepsilon _ { \tau _ { A } + k } ^ { ( Z ) } \right| \leq 4 \lambda _ { Z } .
$$

Therefore

$$
Z _ { \tau _ { A } + s } \geq \big ( Z _ { \tau _ { A } } - 4 \lambda _ { Z } \big ) \gamma ^ { s } .\tag{172}
$$

Since $\lambda _ { Z } = o ( Z _ { \tau _ { A } } )$ , the right side is at least $( 3 / 4 ) Z _ { \tau _ { A } } \gamma ^ { s }$ . This rules out $\tau _ { - } \leq \sigma$ . Hence

$$
Z _ { t } \geq \frac { 1 } { 2 } Z _ { \tau _ { A } } \qquad ( \tau _ { A } \leq t < \sigma ) ,
$$

and (172) holds for every $\tau _ { A } + s < \sigma$

We shall use the following summability estimates. Summing (171) from $\tau _ { A }$ to $t - 1$ , for $t < \sigma$ , gives

$$
\beta \delta \sum _ { k = \tau _ { A } } ^ { t - 1 } Z _ { k } \leq Z _ { t } - Z _ { \tau _ { A } } - \big ( N _ { t } ^ { ( Z ) } - N _ { \tau _ { A } } ^ { ( Z ) } \big ) .
$$

Since $Z _ { t } \leq 2 c _ { Z }$ and $| N _ { t } ^ { ( Z ) } - N _ { \tau _ { A } } ^ { ( Z ) } | \leq 4 \lambda _ { Z }$ ,

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } Z _ { k } \leq C c _ { Z } .\tag{173}
$$

Also, since $Z _ { k } \leq 2 c _ { Z }$

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } Z _ { k } ^ { 2 } \leq C c _ { Z } ^ { 2 } .\tag{174}
$$

Finally, the backward form of (171) gives, for $\tau _ { A } \leq k < t < \sigma ,$

$$
Z _ { k } \leq \gamma ^ { - ( t - k ) } Z _ { t } + C \lambda _ { Z } .\tag{175}
$$

Indeed, unroll (171) from $k$ to $t ,$ divide by $\gamma ^ { t - k }$ , and apply Corollary E.9 to the shifted weighted noise sum.

**Step 2: Closing the** η**-bootstrap.** Since $E _ { T } ^ { ( \eta ) }$ controls the cumulative coordinate martingales from time 0, for every $t \geq \tau _ { A }$ and every $i \leq d ,$

$$
\left| \delta \sum _ { k = \tau _ { A } } ^ { t - 1 } \xi _ { k , i } ^ { ( \theta ) } \right| \leq \left| \delta \sum _ { k < t } \xi _ { k , i } ^ { ( \theta ) } \right| + \left| \delta \sum _ { k < \tau _ { A } } \xi _ { k , i } ^ { ( \theta ) } \right| \leq 2 \Lambda _ { \eta } .
$$

Given that the quadratic and cubic remainder sums over $[ \tau _ { A } , t ]$ are bounded by their global good-event bounds, therefore, applying Lemma D.9 on the interval $[ \tau _ { A } , t ]$ , for every $\tau _ { A } \leq t \leq \sigma$

$$
\eta _ { t } \leq C \left( \eta _ { \tau _ { A } } + \delta \sum _ { k = \tau _ { A } } ^ { t - 1 } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + 2 \Lambda _ { \eta } + \lambda _ { \operatorname { c u b } } \right) .
$$

After increasing $C ,$ we write this as

$$
\eta _ { t } \leq C \left( \eta _ { \tau _ { A } } + \delta \sum _ { k = \tau _ { A } } ^ { t - 1 } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + \Lambda _ { \eta } + \lambda _ { \operatorname { c u b } } \right) .
$$

On the Phase-II band, the mean-field $\ell _ { \infty }$ -gradient bound gives

$$
\| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } \leq C Z _ { k } \| \theta ^ { * } \| _ { \infty } + C Z _ { k } ^ { 2 } \eta _ { k } + C \eta _ { k } ^ { 2 } .
$$

Using $\| \theta ^ { * } \| _ { \infty } \leq C \sqrt { \log d / d }$ and (173),

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } Z _ { k } \| \theta ^ { * } \| _ { \infty } \leq C c _ { Z } \sqrt { \frac { \operatorname { l o g } d } { d } } = o ( H ) .
$$

By (174) and the bootstrap bound $\eta _ { k } \leq H$

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } Z _ { k } ^ { 2 } \eta _ { k } \leq H \delta \sum _ { k = \tau _ { A } } ^ { t - 1 } Z _ { k } ^ { 2 } \leq C c _ { Z } ^ { 2 } H .
$$

Also,

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } \eta _ { k } ^ { 2 } \leq H ^ { 2 } ( t - \tau _ { A } ) \delta \leq C \frac { ( \operatorname { l o g } d ) ^ { 3 } } { d } = o ( H ) .
$$

Together with

$$
\eta _ { \tau _ { A } } + \lambda _ { \eta } ( t ) + \lambda _ { \operatorname { c u b } } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } ,
$$

we obtain

$$
\eta _ { t } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } + C c _ { Z } ^ { 2 } H + o ( H ) .
$$

Choose $c _ { Z }$ small enough that $C c _ { Z } ^ { 2 } \leq 1 / 8 ,$ , then choose $C _ { \eta , \mathrm { { I I } } }$ large enough that $C ( \operatorname { l o g } d ) / \sqrt { d } \leq H / 4$ For large d,

$$
\eta _ { t } \leq \frac { 1 } { 2 } H \qquad ( \tau _ { A } \leq t \leq \sigma ) .
$$

Thus the stopping clause $\eta _ { t } > H$ cannot be the first active clause before $t ^ { * }$

**Step 3: Closing the** $D / Z$ **-bootstrap.** For $t < \sigma$ , choose $c _ { Z } \leq c _ { \mathrm { b d } }$ . Then (170) allows us to apply Lemma D.15:

$$
\dot { D } _ { t } = - \widetilde { C } ( 1 + \rho _ { t } \chi _ { t } ) D _ { t } + E _ { t } , \qquad | E _ { t } | \leq C ( Z _ { t } ^ { 2 } + \eta _ { t } ) .
$$

The discrete one-step expansion for $D _ { t }$ has the form

$$
D _ { t + 1 } = ( 1 - \alpha _ { t } \delta ) D _ { t } + \delta e _ { t } + \varepsilon _ { t } ^ { ( D ) } ,\tag{176}
$$

where

$$
\begin{aligned} { \varepsilon _ { t } ^ { ( D ) } : = N _ { t + 1 } ^ { ( D ) } - N _ { t } ^ { ( D ) } , } \\ { \alpha _ { t } = \widetilde { C } ( 1 + \rho _ { t } \chi _ { t } ) + \frac { \delta } { 4 } } & { { } \left( \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] + \mathbb { E } [ \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] \right) , } \\ \end{aligned}
$$

and

$$
\left| { e _ { t } } \right| \leq C ( Z _ { t } ^ { 2 } + \eta _ { t } ) + C \delta d \thinspace Z _ { t } .\tag{177}
$$

Here the last term comes from the difference of the two normalization corrections. Since $c _ { Z }$ is small, $\alpha _ { t } \geq \alpha _ { 0 } > 0$ , and after decreasing the step-size constant,

$$
0 \leq 1 - \alpha _ { t } \delta \leq 1 - \alpha _ { 0 } \delta = : \gamma _ { D } < 1 .
$$

Unroll (176). For $\tau _ { A } \leq t \leq \sigma$ , define

$$
P _ { k + 1 , t } : = \prod _ { \ell = k + 1 } ^ { t - 1 } ( 1 - \alpha _ { \ell } \delta ) , \qquad \tau _ { A } \leq k \leq t - 1 ,
$$

with $P _ { t , t } = 1$ . Then

$$
D _ { t } = P _ { \tau _ { A } , t } D _ { \tau _ { A } } + \sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } \delta e _ { k } + \sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } \varepsilon _ { k } ^ { ( D ) } .
$$

The entry term is controlled by Lemma D.14 and the no-drop estimate:

$$
| P _ { \tau _ { A } , t } D _ { \tau _ { A } } | \leq | D _ { \tau _ { A } } | \leq \frac { 1 } { 8 } Z _ { \tau _ { A } } \leq \frac { 1 } { 4 } Z _ { t } .
$$

For the noise term, the weights $P _ { k + 1 , t }$ lie in [0, 1] and are nondecreasing in k. On $E _ { T } ^ { ( \rho , \chi ) }$

$$
\operatorname* { s u p } _ { u \leq T } | N _ { u } ^ { ( D ) } | \leq 2 \lambda _ { D } .
$$

Therefore Lemma E.8 gives

$$
\left| \sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } \varepsilon _ { k } ^ { ( D ) } \right| \leq 4 \lambda _ { D } = o ( Z _ { \tau _ { A } } ) = o ( Z _ { t } ) .
$$

It remains to bound the forcing. Using (175),

$$
Z _ { k } \leq \gamma ^ { - ( t - k ) } Z _ { t } + C \lambda _ { Z } .
$$

Since $P _ { k + 1 , t } \leq \gamma _ { D } ^ { t - 1 - k }$ , we have

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } Z _ { k } \leq C \delta \sum _ { j \geq 0 } \gamma _ { D } ^ { j } \gamma ^ { - j } Z _ { t } + C \lambda _ { Z } \delta \sum _ { j \geq 0 } \gamma _ { D } ^ { j } \leq C Z _ { t } + C \lambda _ { Z } .
$$

Since $\lambda _ { Z } = o ( Z _ { t } )$ , this is $C Z _ { t } + o ( Z _ { t } )$ . Similarly,

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } Z _ { k } ^ { 2 } \leq C Z _ { t } ^ { 2 } + C \lambda _ { Z } ^ { 2 } = C Z _ { t } ^ { 2 } + o ( Z _ { t } ) .
$$

Also, by the η-bootstrap,

$$
\delta \sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } \eta _ { k } \leq C H = o ( Z _ { \tau _ { A } } ) = o ( Z _ { t } ) .
$$

Using (177), we conclude

$$
\sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } \delta | e _ { k } | \leq C c _ { Z } Z _ { t } + o ( Z _ { t } ) + C \delta d \thinspace Z _ { t } .
$$

Since $\delta d = o ( 1 )$ ,

$$
\sum _ { k = \tau _ { A } } ^ { t - 1 } P _ { k + 1 , t } \delta | e _ { k } | \leq C c _ { Z } Z _ { t } + o ( Z _ { t } ) .
$$

Thus

$$
| D _ { t } | \leq \frac { 1 } { 4 } Z _ { t } + C c _ { Z } Z _ { t } + o ( Z _ { t } ) .
$$

Choose $c _ { Z }$ smaller, if necessary, so that $C c _ { Z }   \leq   1 / 1 6$ , and then take d large enough so that the $o ( Z _ { t } )$ -term is at most $Z _ { t } / 1 6$ . Hence

$$
| D _ { t } | \leq \frac { 3 } { 8 } Z _ { t } < \frac { 1 } { 2 } Z _ { t } \qquad ( \tau _ { A } \leq t \leq \sigma ) .
$$

Therefore the stopping clause $| D _ { t } | > Z _ { t } / 2$ cannot be the first active clause before $t ^ { * }$ .

**Step 4: Hitting** $c _ { Z }$ **before** $T _ { 2 }$ . From (172),

$$
Z _ { \tau _ { A } + s } \geq \big ( Z _ { \tau _ { A } } - 4 \lambda _ { Z } \big ) \gamma ^ { s }
$$

as long as $\tau _ { A } + s < \sigma$ . Define

$$
s _ { * } : = \left\lceil \frac { \operatorname { l o g } ( c _ { Z } / ( Z _ { \tau _ { A } } - 4 \lambda _ { Z } ) ) } { \operatorname { l o g } \gamma } \right\rceil .
$$

Since $Z _ { \tau _ { A } } - 4 \lambda _ { Z } \geq c d ^ { - 1 / 4 }$ and $\log \gamma \geq c \delta$ , we have

$$
s _ { * } \leq C \delta ^ { - 1 } \operatorname { l o g } d .
$$

Choose $C _ { 2 }$ larger than this constant.

Suppose, for contradiction, that $t ^ { * } > \tau _ { A } + s _ { * }$ . Then $Z _ { t } < c _ { Z }$ up to $\tau _ { A } + s _ { * } ,$ so the $Z _ { t } > 2 c _ { Z }$ clause cannot trigger before that time. $\mathbf { B } \mathrm { y }$ Steps 2 and $^ { 3 , }$ the $\eta -$ and $\bar { D } / Z$ -clauses cannot trigger before $t ^ { * }$ By the choice of $C _ { 2 }$ , the time clause $t = T _ { 2 }$ also cannot trigger before $\tau _ { A } + s _ { * }$ . Hence $\tau _ { A } + s _ { * } < \sigma$ and

$$
Z _ { \tau _ { A } + s _ { * } } \geq \big ( Z _ { \tau _ { A } } - 4 \lambda _ { Z } \big ) \gamma ^ { s _ { * } } \geq c _ { Z } ,
$$

contradicting the definition of $t ^ { * }$ . Therefore

$$
t ^ { * } \leq \tau _ { A } + s _ { * } \leq \tau _ { A } + \left\lceil C _ { 2 } \delta ^ { - 1 } \operatorname { l o g } d \right\rceil .
$$

**Step 5: Overshoot and conclusion.** Since $Z _ { \tau _ { A } } = o ( 1 )$ , for large d, $Z_{\tau_A} < c_Z, \mathrm{so} t^* > \tau_A$ and $Z _ { t ^ { * } - 1 } < c _ { Z }$ . The one-step expansion gives

$$
Z _ { t ^ { * } } = Z _ { t ^ { * } - 1 } + \delta F _ { t ^ { * } - 1 } ^ { ( Z ) } + \varepsilon _ { t ^ { * } - 1 } ^ { ( Z ) } .
$$

By Lemma E.7,

$$
| F _ { t } ^ { ( Z ) } | \leq C \sqrt { d } + C \delta d .
$$

Hence

$$
\delta | F _ { t } ^ { ( Z ) } | \leq C \delta \sqrt { d } + C \delta ^ { 2 } d = o ( 1 ) .
$$

Also, on $E _ { T } ^ { ( Z ) }$

$$
| \varepsilon _ { t } ^ { ( Z ) } | \leq | N _ { t + 1 } ^ { ( Z ) } | + | N _ { t } ^ { ( Z ) } | \leq 4 \lambda _ { Z } = o ( 1 ) .
$$

Therefore

$$
Z _ { t ^ { * } } \leq c _ { Z } + o ( 1 ) \leq 2 c _ { Z }
$$

for all large d. By definition, $Z _ { t ^ { * } } \geq c _ { Z }$ , so

$$
Z _ { t ^ { * } } \in [ c _ { Z } , 2 c _ { Z } ] .
$$

The bootstrap conclusions give, for $\tau _ { A } \leq t \leq t ^ { * }$

$$
\eta _ { t } \leq H = C _ { \eta , \operatorname { I I } } \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad | D _ { t } | \leq \frac { 1 } { 2 } Z _ { t } .
$$

Thus

$$
\rho _ { t } = \frac { Z _ { t } + D _ { t } } { 2 } \geq \frac { 1 } { 4 } Z _ { t } , \qquad \chi _ { t } = \frac { Z _ { t } - D _ { t } } { 2 } \geq \frac { 1 } { 4 } Z _ { t } .
$$

$\operatorname { A t } t = t ^ { * } ,$

$$
\operatorname* { m i n } \{ \rho _ { t ^ { * } } , \chi _ { t ^ { * } } \} \geq \frac { 1 } { 4 } Z _ { t ^ { * } } \geq \frac { c _ { Z } } { 4 } .
$$

Moreover,

$$
\operatorname* { m a x } \{ \rho _ { t ^ { * } } , \chi _ { t ^ { * } } \} \leq \frac { Z _ { t ^ { * } } + | D _ { t ^ { * } } | } { 2 } \leq \frac { 3 } { 4 } Z _ { t ^ { * } } \leq \frac { 3 } { 2 } c _ { Z } < \frac { 1 } { 2 } ,
$$

after choosing $c _ { Z } < 1 / 3$ . Hence $t ^ { * } < \tau _ { B }$ . This completes the proof.

## D.2.3 Weak Recovery Theorem

Now, we’re prepared to derive the final theorem for weak recovery, which states:

**Theorem D.17** (Escape from mediocrity under discrete-time SGD). Assume Assumption D.1 and the auxiliary estimates used in Lemmas $D . I 3 , D . I 4 ,$ and D.16. Let $\mathcal { E } _ { 0 }$ be the favorable initialization event. Then there exist constants

$$
c _ { \mathrm { e s c } } , C _ { \mathrm { t i m e } } , K > 0
$$

depending only on the model constants such that, for all sufficiently large d, the following holds. Let

$$
T : = \left\lceil C _ { \mathrm { t i m e } } \delta ^ { - 1 } \log d \right\rceil .
$$

Conditional on $\mathcal { E } _ { 0 } ,$ , with probability at least $1 - K \varepsilon ,$ , there exists a time

$$
t _ { \operatorname { e s c } } \leq C _ { \operatorname { t i m e } } \delta ^ { - 1 } \operatorname { l o g } d\tag{178}
$$

such that

$$
\operatorname* { m i n } \{ \rho _ { t _ { \operatorname { e s c } } } , \chi _ { t _ { \operatorname { e s c } } } \} \geq c _ { \operatorname { e s c } } .\tag{179}
$$

Moreover, throughout the escape window,

$$
\eta _ { t } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad 0 \leq t \leq t _ { \operatorname { e s c } } .\tag{180}
$$

Equivalently, $\mathit { i f } \mathbb { P } ( \mathcal { E } _ { 0 } ) \geq p _ { 0 } > 0 ,$ then

$$
\mathbb { P } \left( \exists \thinspace t _ { \operatorname { e s c } } \leq C _ { \operatorname { t i m e } } \delta ^ { - 1 } \operatorname { l o g } d : \operatorname* { m i n } \{ \rho _ { t _ { \operatorname { e s c } } } , \chi _ { t _ { \operatorname { e s c } } } \} \geq c _ { \operatorname { e s c } } \right) \geq p _ { 0 } ( 1 - K \varepsilon ) .\tag{181}
$$

Proof. Choose $C _ { \mathrm { t i m e } }$ large enough so that

$$
C _ { \mathrm { t i m e } } > C _ { \mathrm { I } } + C _ { \mathrm { I I } } + 2 ,
$$

where $C _ { \mathrm { I } }$ is the Phase-I time constant from Lemma D.13, and $C _ { \mathrm { { I I } } }$ is the Phase-II time constant from Lemma D.16. Increasing $C _ { \mathrm { t i m e } }$ if necessary, the horizon $T$ satisfies all horizon assumptions required in the Phase-I, entry-balance, and Phase-II lemmas.

Define the weak-recovery good event, excluding initialization, by

$$
\mathcal { H } _ { T } ^ { \operatorname { w e a k } } : = E _ { T } ^ { ( T ) } \cap E _ { T } ^ { ( Z ) } \cap E _ { T } ^ { ( \eta ) } \cap E _ { T } ^ { ( \rho , \chi ) } \cap E _ { T } ^ { ( \Omega ) } .
$$

By bounds of the Taylor (89), accumulative (103) and difference (105) martingale and discretization control, η-control (135), (141) and third-moment estimates,

$$
\mathbb { P } \left( ( \mathcal { H } _ { T } ^ { \operatorname { w e a k } } ) ^ { c } \mid \mathcal { E } _ { 0 } \right) \leq K \varepsilon .\tag{182}
$$

Set

$$
\mathcal { G } _ { T } ^ { \operatorname { w e a k } } : = \mathcal { E } _ { 0 } \cap \mathcal { H } _ { T } ^ { \operatorname { w e a k } } .
$$

We now work on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$

By Lemma D.13,

$$
\tau _ { A } < \tau _ { B } , \qquad \tau _ { A } \delta \leq C _ { \operatorname { I } } \operatorname { l o g } d , \qquad Z _ { \tau _ { A } } \geq c _ { A } d ^ { - 1 / 4 } .\tag{183}
$$

The same lemma also gives, for $0 \leq t \leq \tau _ { A }$

$$
\eta _ { t } \leq C _ { \eta } \frac { \sqrt { \operatorname { l o g } d } + 1 + t \delta } { \sqrt { d } } .\tag{184}
$$

Next, Lemma D.14 gives

$$
| D _ { \tau _ { A } } | = o ( Z _ { \tau _ { A } } ) .
$$

Hence, for all sufficiently large d,

$$
| D _ { \tau _ { A } } | \leq \frac { 1 } { 8 } Z _ { \tau _ { A } } .\tag{185}
$$

Now apply Lemma D.16. Define

$$
t ^ { * } : = \operatorname* { i n f } \{ t \geq \tau _ { A } : Z _ { t } \geq c _ { Z } \} ,
$$

where $c _ { Z } > 0$ is the constant from Lemma D.16. The Phase-II lemma gives

$$
\begin{aligned} { t ^ { * } \leq \tau _ { A } } & { { } + \left\lceil C _ { \operatorname { I I } } \delta ^ { - 1 } \operatorname { l o g } d \right\rceil , } \\ { Z _ { t ^ { * } } } & { { } \in [ c _ { Z } , 2 c _ { Z } ] , } \\ \end{aligned}
$$

and, for every $\tau _ { A } \leq t \leq t ^ { * }$

$$
\eta _ { t } \leq C _ { \eta , { \operatorname { I I } } } \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad | D _ { t } | \leq \frac { 1 } { 2 } Z _ { t } .\tag{186}
$$

Therefore,

$$
t ^ { * } \leq C _ { \operatorname { t i m e } } \delta ^ { - 1 } \operatorname { l o g } d
$$

for all sufficiently large d.

Set

$$
t _ { \mathrm { e s c } } : = t ^ { * } , \qquad c _ { \mathrm { e s c } } : = \frac { c _ { Z } } { 4 } .
$$

Since

$$
\rho _ { t } = \frac { Z _ { t } + D _ { t } } { 2 } , \qquad \chi _ { t } = \frac { Z _ { t } - D _ { t } } { 2 } ,
$$

the balance estimate at $t = t ^ { * }$ gives

$$
\operatorname* { m i n } \{ \rho _ { t _ { \operatorname { e s c } } } , \chi _ { t _ { \operatorname { e s c } } } \} = \frac { Z _ { t _ { \operatorname { e s c } } } - | D _ { t _ { \operatorname { e s c } } } | } { 2 } \geq \frac { 1 } { 4 } Z _ { t _ { \operatorname { e s c } } } \geq \frac { c _ { Z } } { 4 } = c _ { \operatorname { e s c } } .
$$

This proves weak recovery on $\mathcal { G } _ { T } ^ { \mathrm { w e a k } }$

It remains to verify the claimed $\eta _ { t }$ -bound. For $0 \leq t \leq \tau _ { A }$ , (184) and $\tau _ { A } \delta \leq C _ { \mathrm { I } }$ log d imply

$$
\eta _ { t } \leq C \frac { \log d } { \sqrt { d } } .
$$

For $\tau _ { A } \leq t \leq t _ { \mathrm { e s c } }$ , the same bound follows from (186). Hence

$$
\eta _ { t } \leq C \frac { \operatorname { l o g } d } { \sqrt { d } } , \qquad 0 \leq t \leq t _ { \operatorname { e s c } } .
$$

Finally, the conditional probability statement follows from (182). $\operatorname { I f } \mathbb { P } ( \mathcal { E } _ { 0 } ) \geq p _ { 0 }$ , then

$$
\mathbb { P } ( \mathcal { E } _ { 0 } \cap \mathcal { H } _ { T } ^ { \operatorname { w e a k } } ) = \mathbb { P } ( \mathcal { H } _ { T } ^ { \operatorname { w e a k } } \mid \mathcal { E } _ { 0 } ) \mathbb { P } ( \mathcal { E } _ { 0 } ) \geq p _ { 0 } ( 1 - K \varepsilon ) ,
$$

which gives the unconditional statement.

## D.3 Strong Recovery Setups

**Remark D.18** (Local strong-recovery step-size regime). Entering strong recovery phase, we changed the step size to

$$
\delta _ { \mathrm { l o c } } : = \frac { c _ { \mathrm { l o c } } } { d } ,
$$

where $c _ { \mathrm { l o c } } > 0$ is chosen sufficiently small so that $C _ { \operatorname * { r e t } } C _ { \operatorname * { s q } } \delta _ { \operatorname * { l o c } } d \leq \mu _ { \operatorname * { l o c } }$ for the optimum convergence rate: our one-step recursion is $Q _ { t + 1 } \: \leq \: Q _ { t } \: + \: \delta \langle \bar { g } _ { t } , \operatorname { L o g } _ { t } \rangle \: + \: \delta \Xi _ { t } \: + \: C _ { \operatorname { r e t } } \delta ^ { 2 } G _ { t }$ With $\langle \bar { g } _ { t } , \mathrm { L o g } _ { t } \rangle \; \leq$ $- 2 \mu _ { \mathrm { l o c } } Q _ { t }$ and $\mathbb { E } [ \widetilde { { G } } _ { t } \: \mid \: \mathcal { F } _ { t } ] \: \leq \: \widetilde { { C } _ { \mathsf { s q } } { d } { Q } _ { t } }$ , we have in expectation $\mathbb { E } [ Q _ { t + 1 } \: \mid \: \mathcal { F } _ { t } ] \: \leq \: ( 1 \: \widetilde { - \: 2 \mu _ { \operatorname { l o c } } Q _ { t } } \: +$ $C d \delta ^ { 2 } ) Q _ { t }$ , which means by taking $\overline { { \delta } } \asymp \textstyle \frac { 1 } { d }$ , we will have the maximized contraction rate of $O ( d \log { \textstyle { \frac { 1 } { \varepsilon } } } )$ samples.

**Population inputs reused from the continuous-time analysis.** Throughout this subsection, let $r _ { \mathrm { l o c } } > 0$ and $\mu _ { \mathrm { l o c } } > 0$ be the constants from Lemma C.14. In particular, for every

$$
y \in \mathcal { U } _ { r _ { \operatorname { l o c } } } , \qquad \mathcal { U } _ { r _ { \operatorname { l o c } } } : = \{ y \in \mathcal { M } : \operatorname { d i s t } _ { \mathcal { M } } ( y , y ^ { * } ) \leq r _ { \operatorname { l o c } } \} ,
$$

we have

$$
\operatorname { H e s s } _ { \mathcal { M } } L ( y ) \succeq \mu _ { \operatorname { l o c } } I .
$$

**Discrete-time basin-entry.** Mirroring Lemma C.9, the following lemmas establish that after an additional $O ( d )$ iterations beyond weak recovery, the trajectory enters the local strongly-convex cap in discrete-time:

**Lemma D.19** (Entry-window delocalization and overlap-noise control). Work on the weak-recovery event at $t _ { \mathrm { e s c } } .$ . Assume the incoherence bound (A4). $A f t e r \; t _ { \mathrm { e s c } } ,$ run SGD with the local step size $\delta _ { \mathrm { l o c } } =$ $\frac { c _ { \mathrm { l o c } } } { d }$ , where $c _ { \mathrm { l o c } } > 0$ is chosen sufficiently small depending only on the model constants, $C _ { \mathrm { i n } } ,$ , and the desired entry-window failure level. Fix $C _ { \mathrm { i n } } < \infty ,$ , and set $N _ { \mathrm { i n } } : = \left\lceil C _ { \mathrm { i n } } \delta _ { \mathrm { l o c } } ^ { - 1 } \right\rceil$ . Then, conditionally on $\mathcal { F } _ { t _ { \mathrm { e s c } } }$ , there exists an event $E _ { \mathrm { i n } } ,$ , measurable with respect to the samples in $\left[ \dot { t } _ { \mathrm { e s c } } , t _ { \mathrm { e s c } } + N _ { \mathrm { i n } } \right] _ { i }$ , such that

$$
\mathbb { P } ( E _ { \operatorname { i n } } \mid \mathcal { F } _ { t _ { \operatorname { e s c } } } ) \geq 1 - \nu _ { \operatorname { i n } } .\tag{187}
$$

On $E _ { \mathrm { i n } }$ ,

$$
\operatorname* { s u p } _ { t _ { \operatorname { e s c } } \leq t \leq t _ { \operatorname { e s c } } + N _ { \operatorname { i n } } } \eta _ { t } \leq \bar { \eta } _ { d } ,\tag{188}
$$

where, with $L _ { \nu , d } : = 1 + \operatorname { l o g } ( d / \nu _ { \operatorname { i n } } )$

$$
\bar { \eta } _ { d } \leq C \left( \frac { \operatorname { l o g } d } { \sqrt { d } } + \sqrt { \frac { \operatorname { l o g } d } { d } } + \sqrt { \delta _ { \operatorname { l o c } } L _ { \nu , d } } + L _ { \nu , d } \delta _ { \operatorname { l o c } } ^ { 2 } d ^ { 3 / 2 } \right) .\tag{189}
$$

In particular, for fixed or polynomially small $\nu _ { \mathrm { i n } }$

$$
\bar { \eta } _ { d } = O \left( \frac { \operatorname { l o g } d } { \sqrt { d } } \right) = o _ { d } ( 1 ) .\tag{190}
$$

Moreover, for $j \in \{ \rho , \chi \}$

$$
\operatorname* { s u p } _ { t _ { \operatorname { e s c } } \leq s \leq u \leq t _ { \operatorname { e s c } } + N _ { \operatorname { i n } } } \left| \sum _ { k = s } ^ { u - 1 } \Delta N _ { k + 1 } ^ { ( j ) } \right| \leq \Lambda _ { d } ,\tag{191}
$$

where

$$
\Lambda _ { d } \leq C \left( \sqrt { \delta _ { \operatorname { l o c } } \operatorname { l o g } ( 1 / \nu _ { \operatorname { i n } } ) } + L _ { \nu , d } \delta _ { \operatorname { l o c } } ^ { 2 } d ^ { 3 / 2 } \right) = o _ { d } ( 1 )\tag{192}
$$

for fixed or polynomially small $\nu _ { \mathrm { i n } }$

Proof. Write

$$
t _ { 0 } : = t _ { \mathrm { e s c } } , \qquad \delta : = \delta _ { \mathrm { l o c } } , \qquad N : = N _ { \mathrm { i n } } = \left\lceil C _ { \mathrm { i n } } \delta ^ { - 1 } \right\rceil .
$$

Throughout the proof we condition on $\mathcal { F } _ { t _ { 0 } }$ and on the weak-recovery event stated in the lemma. Since the samples after $t _ { 0 }$ are fresh and independent of $\mathcal { F } _ { t _ { 0 } } ,$ the martingale and moment estimates from the weak-recovery section apply conditionally on $\mathcal { F } _ { t _ { 0 } }$ , with the same constants.

We shall use the normalized spherical one-step expansion

$$
\rho _ { t + 1 } = \rho _ { t } + \delta F _ { t } ^ { ( \rho ) } + \Delta N _ { t + 1 } ^ { ( \rho ) } , \qquad \chi _ { t + 1 } = \chi _ { t } + \delta F _ { t } ^ { ( \chi ) } + \Delta N _ { t + 1 } ^ { ( \chi ) } ,
$$

where

$$
\Delta N _ { t + 1 } ^ { ( j ) } = \delta M _ { t } ^ { ( j ) } + R _ { t } ^ { ( j ) } , \qquad j \in \{ \rho , \chi \} .
$$

Here $M _ { t } ^ { ( j ) }$ is a scalar martingale increment and $R _ { t } ^ { ( j ) }$ is the normalization/retraction remainder.

## Step 1: overlap-noise control.

By the scalar martingale moment bounds used in the weak-recovery proof, there is $K _ { M }   <   \infty$ independent of d, such that

$$
\mathbb { E } \Big [ ( M _ { t } ^ { ( j ) } ) ^ { 2 } \mid \mathcal { F } _ { t } \Big ] \leq K _ { M } ( 1 + \delta ^ { 2 } d ^ { 2 } ) , \qquad j \in \{ \rho , \chi \} .
$$

Since $\delta d = c _ { \mathrm { l o c } }$ , this is bounded by another constant $K _ { M } ^ { \prime }$

For $u \in [ t _ { 0 } , t _ { 0 } + N ]$ , define

$$
S _ { u } ^ { ( j ) } : = \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } M _ { k } ^ { ( j ) } .
$$

Then

$$
\langle S ^ { ( j ) } \rangle _ { t _ { 0 } + N } \leq K _ { M } ^ { \prime } \delta ^ { 2 } N \leq C \delta ,
$$

because $N \leq C \delta ^ { - 1 }$ . By the same conditional Freedman/truncation argument used for the weakrecovery overlap martingales, with conditional probability at least $1 - \nu _ { \mathrm { i n } } / 8 ,$

$$
\operatorname* { s u p } _ { t _ { 0 } \leq u \leq t _ { 0 } + N } \left| \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } M _ { k } ^ { ( j ) } \right| \leq C \sqrt { \delta \operatorname { l o g } ( 1 / \nu _ { \operatorname { i n } } ) } .
$$

Consequently,

$$
\operatorname* { s u p } _ { t _ { 0 } \leq s \leq u \leq t _ { 0 } + N } \left| \delta \sum _ { k = s } ^ { u - 1 } M _ { k } ^ { ( j ) } \right| \leq C \sqrt { \delta \operatorname { l o g } ( 1 / \nu _ { \operatorname { i n } } ) } ,
$$

after increasing C.

Next consider the remainders. On the local Taylor event for the normalized spherical step,

$$
| R _ { t } ^ { ( \rho ) } | \leq C \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } , \qquad | R _ { t } ^ { ( \chi ) } | \leq C \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } .
$$

Moreover, the gradient moment bounds give

$$
\mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } \mid \mathcal { F } _ { t } ] + \mathbb { E } [ \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } \mid \mathcal { F } _ { t } ] \leq C d ^ { 3 / 2 } .
$$

Hence, for $j \in \{ \rho , \chi \}$

$$
\mathbb { E } \Bigg [ \sum _ { k = t _ { 0 } } ^ { t _ { 0 } + N - 1 } | R _ { k } ^ { ( j ) } | \Bigg | \mathcal { F } _ { t _ { 0 } } \Bigg ] \leq C N \delta ^ { 3 } d ^ { 3 / 2 } \leq C \delta ^ { 2 } d ^ { 3 / 2 } .
$$

Using the same high-moment/truncation estimate as in the weak-recovery discretization control, there is an event of conditional probability at least $1 - \nu _ { \mathrm { i n } } / 8$ on which

$$
\operatorname* { s u p } _ { t _ { 0 } \leq s \leq u \leq t _ { 0 } + N } \left| \sum _ { k = s } ^ { u - 1 } R _ { k } ^ { ( j ) } \right| \leq C L _ { \nu , d } \delta ^ { 2 } d ^ { 3 / 2 } , \qquad L _ { \nu , d } : = 1 + \operatorname { l o g } ( d / \nu _ { \operatorname { i n } } ) .
$$

Therefore, on an event $E _ { \mathrm { o v } }$ of conditional probability at least $1 - \nu _ { \mathrm { i n } } / 2$ , for both $j \in \{ \rho , \chi \}$

$$
\operatorname* { s u p } _ { t _ { 0 } \leq s \leq u \leq t _ { 0 } + N } \left| \sum _ { k = s } ^ { u - 1 } \Delta N _ { k + 1 } ^ { ( j ) } \right| \leq \Lambda _ { d } ,
$$

where

$$
\Lambda _ { d } : = C \left( \sqrt { \delta \operatorname { l o g } ( 1 / \nu _ { \operatorname { i n } } ) } + L _ { \nu , d } \delta ^ { 2 } d ^ { 3 / 2 } \right) .
$$

Since $\delta = c _ { \mathrm { l o c } } / d ,$

$$
\Lambda _ { d } \leq C \sqrt { \frac { \operatorname { l o g } ( 1 / \nu _ { \operatorname { i n } } ) } { d } } + C L _ { \nu , d } \frac { 1 } { \sqrt { d } } = o _ { d } ( 1 ) .
$$

for fixed or polynomially small $\nu _ { \mathrm { i n } }$

## Step 2: η<sub>t</sub>-control on the entry window.

To control $\eta _ { t } = \| \theta _ { t } \| _ { \infty } + \| \theta ^ { * } \| _ { \infty }$ , we use the same $\ell _ { \infty }$ inequality as in the weak-recovery analysis:

$$
\| \theta _ { t } \| _ { \infty } \leq \| \theta _ { t _ { 0 } } \| _ { \infty } + \delta \sum _ { k = t _ { 0 } } ^ { t - 1 } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + \operatorname* { m a x } _ { i \leq d } \left| \delta \sum _ { k = t _ { 0 } } ^ { t - 1 } \xi _ { k , i } ^ { ( \theta ) } \right| + \frac { \delta ^ { 2 } } { 2 } \sum _ { k = t _ { 0 } } ^ { t - 1 } \| g _ { k } ^ { ( \theta ) } \| ^ { 2 } \| \theta _ { k } \| _ { \infty } + \frac { \delta ^ { 3 } } { 2 } \sum _ { k = t _ { 0 } } ^ { t - 1 } \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } ,
$$

where

$$
\bar { g } _ { k } ^ { ( \theta ) } : = \mathbb { E } [ g _ { k } ^ { ( \theta ) } \mid \mathcal { F } _ { k } ] , \qquad \xi _ { k } ^ { ( \theta ) } : = g _ { k } ^ { ( \theta ) } - \bar { g } _ { k } ^ { ( \theta ) } .
$$

Set

$$
\Theta _ { u } : = \operatorname* { s u p } _ { t _ { 0 } \leq t \leq u } \eta _ { t } , \qquad t _ { 0 } \leq u \leq t _ { 0 } + N .
$$

By the conditional coordinate Freedman bound, with conditional probability at least $1 - \nu _ { \mathrm { i n } } / 8 ,$

$$
\operatorname* { m a x } _ { i \leq d } \operatorname* { s u p } _ { t _ { 0 } \leq u \leq t _ { 0 } + N } \left| \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } \xi _ { k , i } ^ { ( \theta ) } \right| \leq C \sqrt { \delta L _ { \nu , d } } .
$$

The gradient moment estimates imply

$$
\mathbb { E } \Bigg [ \delta ^ { 2 } \sum _ { k = t _ { 0 } } ^ { t _ { 0 } + N - 1 } \| g _ { k } ^ { ( \theta ) } \| ^ { 2 } \Bigg | \mathcal { F } _ { t _ { 0 } } \Bigg ] \leq C \delta ^ { 2 } N d \leq C \delta d = C c _ { \operatorname { l o c } } .
$$

Choosing $c _ { \mathrm { l o c } } > 0$ sufficiently small, the same concentration/Markov argument used in the weak phase gives, with conditional probability at least $1 - \nu _ { \mathrm { i n } } / 8$

$$
\frac { \delta ^ { 2 } } { 2 } \sum _ { k = t _ { 0 } } ^ { t _ { 0 } + N - 1 } \| g _ { k } ^ { ( \theta ) } \| ^ { 2 } \leq \frac { 1 } { 4 } .
$$

Similarly,

$$
\mathbb { E } \Bigg [ \delta ^ { 3 } \sum _ { k = t _ { 0 } } ^ { t _ { 0 } + N - 1 } \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } \Bigg | \mathcal { F } _ { t _ { 0 } } \Bigg ] \leq C \delta ^ { 3 } N d ^ { 3 / 2 } \leq C \delta ^ { 2 } d ^ { 3 / 2 } ,
$$

and hence, on an event of conditional probability at least $1 - \nu _ { \mathrm { i n } } / 8 ,$

$$
\delta ^ { 3 } \sum _ { k = t _ { 0 } } ^ { t _ { 0 } + N - 1 } \| g _ { k } ^ { ( \theta ) } \| ^ { 3 } \leq C L _ { \nu , d } \delta ^ { 2 } d ^ { 3 / 2 } .
$$

Let $E _ { \eta , \mathrm { n o i s e } }$ be the intersection of these three η-control events. On $E _ { \eta , \mathrm { n o i s e } }$ , for every $u \in [ t _ { 0 } , t _ { 0 }   +   N ]$

$$
\Theta _ { u } \leq C \eta _ { t _ { 0 } } + C \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + C \sqrt { \delta L _ { \nu , d } } + C L _ { \nu , d } \delta ^ { 2 } d ^ { 3 / 2 } + \frac { 1 } { 4 } \Theta _ { u } .
$$

Absorbing the last term,

$$
\Theta _ { u } \leq C \eta _ { t _ { 0 } } + C \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } \| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } + C \sqrt { \delta L _ { \nu , d } } + C L _ { \nu , d } \delta ^ { 2 } d ^ { 3 / 2 } .\tag{193}
$$

It remains to bound the mean-field term. The population $\ell _ { \infty }$ gradient estimate gives, uniformly along the entry window,

$$
\| \bar { g } _ { k } ^ { ( \theta ) } \| _ { \infty } \leq C \| \theta ^ { * } \| _ { \infty } + C \eta _ { k } + C \eta _ { k } ^ { 2 } .
$$

Therefore, since $N \delta \leq C _ { \mathrm { i n } } + 1 , ( 1 9 3 )$ implies

$$
\Theta _ { u } \leq A _ { d } + C \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } \Theta _ { k } + C \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } \Theta _ { k } ^ { 2 } ,
$$

where

$$
A _ { d } : = C \left( \eta _ { t _ { 0 } } + \| \theta ^ { * } \| _ { \infty } + \sqrt { \delta L _ { \nu , d } } + L _ { \nu , d } \delta ^ { 2 } d ^ { 3 / 2 } \right) .
$$

Now insert the scales. On the weak-recovery event,

$$
\eta _ { t _ { 0 } } \leq C _ { \eta , \operatorname { e s c } } \frac { \operatorname { l o g } d } { \sqrt { d } } ,
$$

and by the teacher incoherence assumption,

$$
\| \theta ^ { * } \| _ { \infty } \leq C _ { * } \sqrt { \frac { \operatorname { l o g } d } { d } } .
$$

Also $\delta = c _ { \mathrm { l o c } } / d .$ Hence, for fixed or polynomially small $\nu _ { \mathrm { i n } }$

$$
A _ { d } \leq C \left( \frac { \operatorname { l o g } d } { \sqrt { d } } + \sqrt { \frac { \operatorname { l o g } d } { d } } + \sqrt { \frac { L _ { \nu , d } } { d } } + \frac { L _ { \nu , d } } { \sqrt { d } } \right) = O \left( \frac { \operatorname { l o g } d } { \sqrt { d } } \right) = o _ { d } ( 1 ) .
$$

We close the bootstrap. Define

$$
\tau _ { \eta } : = \operatorname* { i n f } \{ u \in [ t _ { 0 } , t _ { 0 } + N ] : \Theta _ { u } \geq 1 \} \wedge ( t _ { 0 } + N ) .
$$

For $u \leq \tau _ { \eta } ,$ , one has $\Theta _ { k } ^ { 2 } \leq \Theta _ { k }$ , and therefore

$$
\Theta _ { u } \leq A _ { d } + C \delta \sum _ { k = t _ { 0 } } ^ { u - 1 } \Theta _ { k } .
$$

The discrete Gronwall inequality gives

$$
\Theta _ { u } \leq A _ { d } \operatorname { e x p } ( C ( u - t _ { 0 } ) \delta ) \leq A _ { d } \operatorname { e x p } ( C ( C _ { \operatorname { i n } } + 1 ) ) \leq C _ { \operatorname { i n } } ^ { \prime } A _ { d } , \qquad u \leq \tau _ { \eta } .
$$

Since $A _ { d } = o _ { d } ( 1 )$ , for all sufficiently large d the right-hand side is strictly smaller than 1. Hence $\tau _ { \eta } = t _ { 0 } + N$ , and

$$
\operatorname* { s u p } _ { t _ { 0 } \leq t \leq t _ { 0 } + N } \eta _ { t } = \Theta _ { t _ { 0 } + N } \leq \bar { \eta } _ { d } ,
$$

where

$$
\bar { \eta } _ { d } : = C _ { \operatorname { i n } } ^ { \prime } A _ { d } \leq C \left( \frac { \operatorname { l o g } d } { \sqrt { d } } + \sqrt { \frac { \operatorname { l o g } d } { d } } + \sqrt { \delta L _ { \nu , d } } + L _ { \nu , d } \delta ^ { 2 } d ^ { 3 / 2 } \right) .
$$

This proves the claimed delocalization bound.

**conclusion.**

Define

$$
E _ { \operatorname { i n } } : = E _ { \operatorname { o v } } \cap E _ { \eta , \operatorname { n o i s e } } .
$$

By the conditional probability bounds above and a union bound, after adjusting constants,

$$
\mathbb { P } ( E _ { \operatorname { i n } } \mid \mathcal { F } _ { t _ { 0 } } ) \geq 1 - \nu _ { \operatorname { i n } } .
$$

On $E _ { \mathrm { i n } }$ , both conclusions hold:

$$
\operatorname* { s u p } _ { t _ { 0 } \leq t \leq t _ { 0 } + N } \eta _ { t } \leq \bar { \eta } _ { d }
$$

and, for $j \in \{ \rho , \chi \}$

$$
\operatorname* { s u p } _ { t _ { 0 } \leq s \leq u \leq t _ { 0 } + N } \left| \sum _ { k = s } ^ { u - 1 } \Delta N _ { k + 1 } ^ { ( j ) } \right| \leq \Lambda _ { d } .
$$

Substituting back $t _ { 0 } = t _ { \mathrm { e s c } } , N = N _ { \mathrm { i n } }$ , and $\delta = \delta _ { \mathrm { l o c } }$ completes the proof.

**Lemma D.20** (One-step overlap recursion on the entry corridor). Assume Lemma C.3. After $t _ { \mathrm { e s c } ; }$ run SGD with step size $\delta = \delta _ { \mathrm { l o c } } .$ . On any time t in the entry window for which the one-step Taylor expansion is valid and

$$
\rho _ { t } \geq 0 , \qquad \chi _ { t } \geq 0 ,
$$

the overlap recursions can be written as

$$
\rho _ { t + 1 } = \rho _ { t } + \delta F _ { t } ^ { ( \rho ) } + \Delta N _ { t + 1 } ^ { ( \rho ) } , \qquad \chi _ { t + 1 } = \chi _ { t } + \delta F _ { t } ^ { ( \chi ) } + \Delta N _ { t + 1 } ^ { ( \chi ) } ,
$$

where

$$
\Delta N _ { t + 1 } ^ { ( \rho ) } = \delta M _ { t } ^ { ( \rho ) } + R _ { t } ^ { ( \rho ) } , \qquad \Delta N _ { t + 1 } ^ { ( \chi ) } = \delta M _ { t } ^ { ( \chi ) } + R _ { t } ^ { ( \chi ) } .
$$

Here $M _ { t } ^ { ( \rho ) } , M _ { t } ^ { ( \chi ) }$ are martingale increments and the remainders satisfy

$$
| R _ { t } ^ { ( \rho ) } | \leq C \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } , \qquad | R _ { t } ^ { ( \chi ) } | \leq C \delta ^ { 3 } \| g _ { t } ^ { ( \theta ) } \| ^ { 3 } .
$$

Moreover, the predictable drifts satisfy

$$
F _ { t } ^ { ( \rho ) } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \eta _ { t } - C \delta d ,
$$

and

$$
F _ { t } ^ { ( \chi ) } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - b _ { \chi } \eta _ { t } - C \delta d .
$$

Consequently, on the event $E _ { \mathrm { i n } }$ from Lemma D.19,

$$
F _ { t } ^ { ( \rho ) } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - B _ { d } , \qquad F _ { t } ^ { ( \chi ) } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - B _ { d } ,
$$

where

$$
B _ { d } : = C ( \bar { \eta } _ { d } + \delta d ) .
$$

In particular, for $\delta = c _ { \mathrm { l o c } } / d ,$

$$
B _ { d } \leq C \left( \frac { \operatorname { l o g } d } { \sqrt { d } } + c _ { \operatorname { l o c } } \right)
$$

for fixed or polynomially small $\nu _ { \mathrm { i n } }$

Proof. We prove the $\rho -$ recursion; the proof for $\chi$ is identical.

By the normalized spherical update,

$$
\beta _ { t + 1 } = \frac { \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } } { \| \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } \| } .
$$

Since $g _ { t } ^ { ( \beta ) } \perp \beta _ { t } ,$ , on the one-step Taylor event $\delta \| g _ { t } ^ { ( \beta ) } \| \leq 1 / 2 ,$ , we have

$$
\beta _ { t + 1 } = \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } - \frac { \delta ^ { 2 } } { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \beta _ { t } + O ( \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } ) .
$$

Taking inner product with $\beta ^ { * }$ , and using $\rho _ { t } = \langle \beta _ { t } , \beta ^ { * } \rangle$ , gives

$$
\rho _ { t + 1 } = \rho _ { t } - \delta \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle - \frac { \delta ^ { 2 } } { 2 } \rho _ { t } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } + R _ { t } ^ { ( \rho ) } ,
$$

where

$$
| R _ { t } ^ { ( \rho ) } | \leq C \delta ^ { 3 } \| g _ { t } ^ { ( \beta ) } \| ^ { 3 } .
$$

Equivalently,

$$
\rho _ { t + 1 } = \rho _ { t } - \delta \left( \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \rho _ { t } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \right) + R _ { t } ^ { ( \rho ) } .
$$

Define

$$
F _ { t } ^ { ( \rho ) } : = - \mathbb { E } \bigg [ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \rho _ { t } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \bigg | \: \mathcal { F } _ { t } \bigg ] \: ,
$$

and

$$
M _ { t } ^ { ( \rho ) } : = - \left[ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \rho _ { t } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } - \mathbb { E } \bigg [ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle + \frac { \delta } { 2 } \rho _ { t } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \left| \mathcal { F } _ { t } \right] \right] .
$$

Then

$$
\mathbb { E } [ M _ { t } ^ { ( \rho ) } \mid \mathcal { F } _ { t } ] = 0 ,
$$

and

$$
\rho _ { t + 1 } = \rho _ { t } + \delta F _ { t } ^ { ( \rho ) } + \delta M _ { t } ^ { ( \rho ) } + R _ { t } ^ { ( \rho ) } .
$$

Thus

$$
\Delta N _ { t + 1 } ^ { ( \rho ) } : = \delta M _ { t } ^ { ( \rho ) } + R _ { t } ^ { ( \rho ) } .
$$

It remains to lower-bound $F _ { t } ^ { ( \rho ) }$ . By definition,

$$
F _ { t } ^ { ( \rho ) } = - \mathbb { E } [ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle \mid \mathcal { F } _ { t } ] - \frac { \delta } { 2 } \rho _ { t } \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] .
$$

The first term is the population spherical-gradient drift:

$$
\begin{array} { r } { - \mathbb { E } [ \langle g _ { t } ^ { ( \beta ) } , \beta ^ { * } \rangle \mid \mathcal { F } _ { t } ] = - \left\langle \nabla _ { \mathbb { S } , \beta } L ( \theta _ { t } , \beta _ { t } ) , \beta ^ { * } \right\rangle . } \end{array}
$$

Since $\rho _ { t } , \chi _ { t } \geq 0 ,$ , Lemma C.3 implies

$$
\begin{aligned} { - \left\langle \nabla _ { \mathbb { S } , \beta } L ( \theta _ { t } , \beta _ { t } ) , \beta ^ { * } \right\rangle \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \eta _ { t } . } \\ \end{aligned}
$$

For the normalization correction, use $| \rho _ { t } | \leq 1$ and the conditional second-moment gradient bound:

$$
- \frac { \delta } { 2 } \rho _ { t } \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] \geq - \frac { \delta } { 2 } \mathbb { E } [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } ] \geq - C \delta d .
$$

Combining the two estimates gives

$$
F _ { t } ^ { ( \rho ) } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - b _ { \rho } \eta _ { t } - C \delta d .
$$

The χ-recursion follows from the same argument applied to

$$
\theta _ { t + 1 } = \frac { \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } } { \| \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } \| } .
$$

Thus

$$
\chi _ { t + 1 } = \chi _ { t } + \delta F _ { t } ^ { ( \chi ) } + \Delta N _ { t + 1 } ^ { ( \chi ) } ,
$$

with

$$
F _ { t } ^ { ( \chi ) } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - b _ { \chi } \eta _ { t } - C \delta d .
$$

Finally, on $E _ { \mathrm { i n } }$

$$
\eta _ { t } \leq \bar { \eta } _ { d }
$$

throughout the entry window. Increasing C to absorb $b _ { \rho } , b _ { \chi } ,$ , the two drift bounds become

$$
F _ { t } ^ { ( \rho ) } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - C ( \bar { \eta } _ { d } + \delta d ) ,
$$

and

$$
F _ { t } ^ { ( \chi ) } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - C ( \bar { \eta } _ { d } + \delta d ) .
$$

This proves the stated bounds with

$$
B _ { d } : = C ( \bar { \eta } _ { d } + \delta d ) .
$$

Since Lemma D.19 gives $\bar { \eta } _ { d }   =   O ( \log d / \sqrt { d } )$ for fixed or polynomially small $\nu _ { \mathrm { i n } } ,$ and since $\delta =$ $c _ { \mathrm { l o c } } / d ,$ we obtain

$$
B _ { d } \leq C \left( \frac { \operatorname { l o g } d } { \sqrt { d } } + c _ { \operatorname { l o c } } \right) .
$$

The proof is complete.

□

**Proposition D.21** (Discrete entry into the local product basin). Let $r _ { \mathrm { l o c } }$ be the radius from Lemma C.14. After possibly shrinking $r _ { \mathrm { l o c } } ,$ assume $0 < r _ { \mathrm { l o c } } < \pi .$ . Define

$$
s _ { b } : = \operatorname { c o s } ( r _ { \operatorname { l o c } } / 8 ) , \qquad s _ { + } : = \frac { 1 + s _ { b } } { 2 } .
$$

Apply Lemma $D . I 9$ with a constant $C _ { \mathrm { i n } }$ at least as large as the fixed constant $C _ { \mathrm { e n t } }$ constructed in the proof below.

Then there exist constants $c _ { \mathrm { l o c } , 0 } > 0 ,   d _ { 0 } < \infty ,$ , and $C _ { \mathrm { e n t } } < \infty ,$ depending only on $r _ { \mathrm { l o c } } ,   c _ { \mathrm { e s c } } ,$ and the model constants, such that the following holds. If

$$
\delta _ { \operatorname { l o c } } = \frac { c _ { \operatorname { l o c } } } { d } , \qquad 0 < c _ { \operatorname { l o c } } \leq c _ { \operatorname { l o c } , 0 } , \qquad d \geq d _ { 0 } ,
$$

then on the event $E _ { \mathrm { i n } }$ from Lemma $D . I { \mathcal { G } } ,$ there exists a time $t _ { 1 } \leq t _ { \operatorname { e s c } } + C _ { \operatorname { e n t } } \delta _ { \operatorname { l o c } } ^ { - 1 }$ such that

$$
\rho _ { t _ { 1 } } \geq s _ { b } , \qquad \chi _ { t _ { 1 } } \geq s _ { b } .
$$

Consequently,

$$
Q _ { t _ { 1 } } = \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t _ { 1 } } , \theta ^ { * } ) ^ { 2 } + \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t _ { 1 } } , \beta ^ { * } ) ^ { 2 } \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 6 4 } \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 3 2 } .
$$

Proof. Write

$$
t _ { 0 } : = t _ { \operatorname { e s c } } , \qquad \delta : = \delta _ { \operatorname { l o c } } , \qquad c _ { - } : = \frac { c _ { \operatorname { e s c } } } { 2 } .
$$

We work deterministically on the event $E _ { \mathrm { i n } } ,$ , together with the weak recovery event at $t _ { \mathrm { e s c } }$ . Thus

$$
\rho _ { t _ { 0 } } \geq c _ { \operatorname { e s c } } , \qquad \chi _ { t _ { 0 } } \geq c _ { \operatorname { e s c } } ,
$$

and, throughout the entry window,

$$
\eta _ { t } \leq \bar { \eta } _ { d } , \qquad \operatorname* { s u p } _ { t _ { 0 } \leq s \leq u \leq t _ { 0 } + C _ { \operatorname { i n } } \delta ^ { - 1 } } \left| \sum _ { k = s } ^ { u - 1 } \Delta N _ { k + 1 } ^ { ( j ) } \right| \leq \Lambda _ { d } , \qquad j \in \{ \rho , \chi \} .
$$

By Lemma D.20, on $E _ { \mathrm { i n } }$

$$
F _ { t } ^ { ( \rho ) } \geq a _ { \rho } \chi _ { t } ( 1 - \rho _ { t } ^ { 2 } ) - B _ { d } , \qquad F _ { t } ^ { ( \chi ) } \geq a _ { \chi } \rho _ { t } ( 1 - \chi _ { t } ^ { 2 } ) - B _ { d } ,
$$

where

$$
B _ { d } : = C ( \bar { \eta } _ { d } + \delta d ) .
$$

Since

$$
\bar { \eta } _ { d } = O \left( \frac { \log d } { \sqrt { d } } \right) , \qquad \delta d = c _ { \mathrm { l o c } } ,
$$

we may choose $c _ { \mathrm { l o c } } > 0$ sufficiently small and then d sufficiently large so that all smallness conditions below hold.

Define

and set

$$
m _ { + } : = 1 - s _ { + } ^ { 2 } > 0 ,
$$

$$
\gamma _ { \rho } : = \frac { 1 } { 2 } a _ { \rho } c _ { - } m _ { + } , \qquad \gamma _ { \chi } : = \frac { 1 } { 2 } a _ { \chi } c _ { - } m _ { + } .
$$

These are fixed positive constants independent of d. Also define

$$
\alpha _ { * } : = \frac { 1 } { 4 } \operatorname* { m i n } \left\{ c _ { \operatorname { e s c } } , s _ { + } - s _ { b } , \gamma _ { \rho } , \gamma _ { \chi } \right\} > 0 .
$$

Let

$$
T _ { \rho } : = \frac { ( s _ { + } - c _ { \operatorname { e s c } } ) _ { + } + \alpha _ { * } } { \gamma _ { \rho } } , \qquad T _ { \chi } : = \frac { ( s _ { + } - c _ { \operatorname { e s c } } ) _ { + } + \alpha _ { * } } { \gamma _ { \chi } } ,
$$

and choose

$$
C _ { \operatorname { e n t } } : = 2 + \operatorname* { m a x } \{ T _ { \rho } , T _ { \chi } \} .
$$

We choose $c _ { \mathrm { l o c } }$ small enough and then d large enough so that

$$
B _ { d } \leq \operatorname* { m i n } \{ \gamma _ { \rho } , \gamma _ { \chi } \} ,\tag{194}
$$

$$
\Lambda _ { d } \leq \alpha _ { * } ,\tag{195}
$$

$$
C _ { \operatorname * { e n t } } B _ { d } + \Lambda _ { d } \leq \alpha _ { * } .\tag{196}
$$

These conditions are consistent because $B _ { d } \leq C ( \operatorname { l o g } d / \sqrt { d } + c _ { \operatorname { l o c } } )$ and $\Lambda _ { d } = o _ { d } ( 1 )$

$$
N _ { \operatorname { e n t } } : = \left\lceil \operatorname* { m a x } \{ T _ { \rho } , T _ { \chi } \} \delta ^ { - 1 } \right\rceil .
$$

Since $\delta \leq 1$ , we have

$$
N _ { \operatorname * { e n t } } \delta \leq C _ { \operatorname * { e n t } } .
$$

By the assumption $C _ { \mathrm { i n } } \geq C _ { \mathrm { e n t } }$ , all estimates from $E _ { \mathrm { i n } }$ hold on $[ t _ { 0 } , t _ { 0 } + N _ { \mathrm { e n t } } ]$

## Step 1: the overlaps stay above the lower barrier.

We claim that

$$
\rho _ { t } \geq c _ { - } , \qquad \chi _ { t } \geq c _ { - } , \qquad t _ { 0 } \leq t \leq t _ { 0 } + N _ { \operatorname * { e n t } } .
$$

Suppose not, and define the first lower-barrier exit time

$$
\tau _ { - } : = \operatorname* { i n f } \left\{ t \in [ t _ { 0 } , t _ { 0 } + N _ { \operatorname * { e n t } } ] : \operatorname* { m i n } \{ \rho _ { t } , \chi _ { t } \} < c _ { - } \right\} .
$$

Since $\rho _ { t _ { 0 } } , \chi _ { t _ { 0 } } \geq c _ { \operatorname * { e s c } } > c _ { - }$ , one has $\tau _ { - } > t _ { 0 } \: { \bf i f } \: \tau _ { - } < \infty$

For every $k < \tau _ { - }$ , both overlaps are at least $c _ { - } ,$ and hence nonnegative. Therefore the crude drift bounds

$$
F _ { k } ^ { ( \rho ) } \geq - B _ { d } , \qquad F _ { k } ^ { ( \chi ) } \geq - B _ { d }
$$

hold. Summing the $\rho -$ recursion from $t _ { 0 } \; \mathrm { t o } \; \tau _ { - }$ , and using the cumulative noise bound from $E _ { \mathrm { i n } }$ , gives

$$
\rho _ { \tau _ { - } } \geq \rho _ { t _ { 0 } } - ( \tau _ { - } - t _ { 0 } ) \delta B _ { d } - \Lambda _ { d } .
$$

Since $( \tau _ { - } - t _ { 0 } ) \delta \leq C _ { \operatorname { e n t } }$ , (196) implies

$$
\rho _ { \tau _ { - } } \geq c _ { \operatorname { e s c } } - C _ { \operatorname { e n t } } B _ { d } - \Lambda _ { d } \geq c _ { \operatorname { e s c } } - \alpha _ { * } \geq \frac { 3 } { 4 } c _ { \operatorname { e s c } } > c _ { - } .
$$

The same argument gives $\chi _ { \tau _ { - } } > c _ { - }$ . This contradicts the definition of $\tau _ { - }$ . Hence no such exit occurs.

## Step 2: each overlap reaches the buffer level $s _ { + }$

First consider $\rho _ { t } . \mathrm { ~ I f ~ } \rho _ { t _ { 0 } } \geq s _ { + } , \operatorname { \sf s e t } \tau _ { \rho } : = t _ { 0 }$ . Otherwise, suppose for contradiction that

$$
\rho _ { t } < s _ { + } \qquad \mathbf { f o r \; a l l } \; t _ { 0 } \leq t \leq t _ { 0 } + \left\lceil T _ { \rho } \delta ^ { - 1 } \right\rceil .
$$

By Step 1, $\chi _ { t } \geq c _ { - }$ on this interval. Hence, for every such $k ,$

$$
F _ { k } ^ { ( \rho ) } \geq a _ { \rho } c _ { - } ( 1 - \rho _ { k } ^ { 2 } ) - B _ { d } .
$$

Since $\rho _ { k } < s _ { \pm }$ , we have $1 - \rho _ { k } ^ { 2 } \geq 1 - s _ { + } ^ { 2 } = m _ { + }$ , and therefore

$$
F _ { k } ^ { ( \rho ) } \geq a _ { \rho } c _ { - } m _ { + } - B _ { d } = 2 \gamma _ { \rho } - B _ { d } \geq \gamma _ { \rho }
$$

by (194). Summing the recursion gives

$$
\rho _ { t _ { 0 } + \lceil T _ { \rho } \delta ^ { - 1 } \rceil } \geq \rho _ { t _ { 0 } } + \gamma _ { \rho } T _ { \rho } - \Lambda _ { d } .
$$

Using $\rho _ { t _ { 0 } } \geq c _ { \mathrm { e s c } } ,$ the definition of $T _ { \rho } ,$ and (195),

$$
\rho _ { t _ { 0 } + \lceil T _ { \rho } \delta ^ { - 1 } \rceil } \geq c _ { \operatorname { e s c } } + ( s _ { + } - c _ { \operatorname { e s c } } ) _ { + } + \alpha _ { * } - \Lambda _ { d } \geq s _ { + } .
$$

This contradicts the assumption that $\rho _ { t } < s _ { + }$ throughout the interval. Thus there exists

$$
\tau _ { \rho } \leq t _ { 0 } + \left\lceil T _ { \rho } \delta ^ { - 1 } \right\rceil
$$

such that

$$
\rho _ { \tau _ { \rho } } \geq s _ { \pm } .
$$

The proof for $\chi _ { t }$ is identical. If $\chi _ { t _ { 0 } } \geq s _ { + } ,$ , set $\tau _ { \chi } : = t _ { 0 }$ . Otherwise, using Step 1 and the lower bound for $F _ { t } ^ { ( \chi ) }$ , one obtains a time

$$
\tau _ { \chi } \leq t _ { 0 } + \left\lceil T _ { \chi } \delta ^ { - 1 } \right\rceil
$$

such that

$$
\chi _ { \tau _ { \chi } } \geq s _ { \pm } .
$$

**Step 3: retain both overlaps above** $s _ { b } ,$

Define

$$
t _ { 1 } : = \operatorname* { m a x } \{ \tau _ { \rho } , \tau _ { \chi } \} .
$$

Then

$$
t _ { 1 } \leq t _ { 0 } + N _ { \operatorname * { e n t } } \leq t _ { \operatorname * { e s c } } + C _ { \operatorname * { e n t } } \delta ^ { - 1 } .
$$

We show that both overlaps are at least $s _ { b }$ at time $t _ { 1 }$ . Since $\rho _ { \tau _ { \rho } } \geq s _ { \pm }$ , and since Step 1 gives the lower barrier on the whole window, the crude drift bound $F _ { k } ^ { ( \rho ) } \geq - B _ { d }$ holds on $[ \tau _ { \rho } , t _ { 1 } ]$ . Therefore

$$
\rho _ { t _ { 1 } } \geq \rho _ { \tau _ { \rho } } - ( t _ { 1 } - \tau _ { \rho } ) \delta B _ { d } - \Lambda _ { d } .
$$

As $( t _ { 1 } - \tau _ { \rho } ) \delta \leq C _ { \operatorname { e n t } }$ , (196) gives

$$
\rho _ { t _ { 1 } } \geq s _ { + } - C _ { \operatorname * { e n t } } B _ { d } - \Lambda _ { d } \geq s _ { + } - \alpha _ { * } .
$$

By the definition of $\alpha _ { * }$

so

$$
\alpha _ { * } \leq \frac { 1 } { 4 } ( s _ { + } - s _ { b } ) ,
$$

The same argument gives

$$
\rho _ { t _ { 1 } } \geq s _ { b } .
$$

$$
\chi _ { t _ { 1 } } \geq s _ { b } .
$$

**Step 4: convert overlap entry into product-distance entry.**

Since

$$
\rho _ { t _ { 1 } } = \langle \beta _ { t _ { 1 } } , \beta ^ { * } \rangle \geq s _ { b } = \operatorname { c o s } ( r _ { \operatorname { l o c } } / 8 ) ,
$$

and $0 < r _ { \mathrm { l o c } } < \pi ,$ ,

$$
\operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t _ { 1 } } , \beta ^ { * } ) = \operatorname { a r c c o s } ( \rho _ { t _ { 1 } } ) \leq \frac { r _ { \operatorname { l o c } } } { 8 } .
$$

Similarly,

$$
\operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t _ { 1 } } , \theta ^ { * } ) \leq \frac { r _ { \operatorname { l o c } } } { 8 } .
$$

Therefore

$$
Q _ { t _ { 1 } } = \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t _ { 1 } } , \theta ^ { * } ) ^ { 2 } + \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t _ { 1 } } , \beta ^ { * } ) ^ { 2 } \leq \frac { 1 } { 2 } \left( \frac { r _ { \operatorname { l o c } } } { 8 } \right) ^ { 2 } + \frac { 1 } { 2 } \left( \frac { r _ { \operatorname { l o c } } } { 8 } \right) ^ { 2 } = \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 6 4 } .
$$

This proves the proposition.

**Deriving** $Q _ { t }$ **-iteration and its controlling bounds.**

**Lemma D.22** (One-step local distance recursion). Let

$$
y _ { t } = ( \theta _ { t } , \beta _ { t } ) , \qquad y ^ { * } = ( \theta ^ { * } , \beta ^ { * } ) , \qquad g _ { t } = ( g _ { t } ^ { ( \theta ) } , g _ { t } ^ { ( \beta ) } ) ,
$$

and define

$$
Q _ { t } : = \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathcal { M } } ( y _ { t } , y ^ { * } ) ^ { 2 } = \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t } , \theta ^ { * } ) ^ { 2 } + \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t } , \beta ^ { * } ) ^ { 2 } .
$$

Assume $r _ { \mathrm { l o c } } < \pi / 4$ . There exists a constant $C _ { \mathrm { r e t } } < \infty ,$ depending only on $r _ { \mathrm { l o c } } ,$ such that whenever $y _ { t } \in \mathcal { U } _ { r _ { \mathrm { l o c } } } ,$ the normalized SGD step satisfies

$$
Q _ { t + 1 } \leq Q _ { t } + \delta \langle g _ { t } , \mathcal { L } _ { t } \rangle + C _ { \operatorname * { r e t } } \delta ^ { 2 } \| g _ { t } \| ^ { 2 } ,
$$

where

$$
\mathcal { L } _ { t } : = \left( \operatorname { L o g } _ { \theta _ { t } } ( \theta ^ { * } ) , \operatorname { L o g } _ { \beta _ { t } } ( \beta ^ { * } ) \right) .
$$

Consequently, if

$$
\bar { g } _ { t } : = \mathbb { E } [ g _ { t } \mid \mathcal { F } _ { t } ] , \qquad \Xi _ { t } : = \langle g _ { t } - \bar { g } _ { t } , \mathcal { L } _ { t } \rangle , \qquad G _ { t } : = \| g _ { t } \| ^ { 2 } ,
$$

then

$$
Q _ { t + 1 } \leq Q _ { t } + \delta \langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle + \delta \Xi _ { t } + C _ { \operatorname * { r e t } } \delta ^ { 2 } G _ { t } .\tag{197}
$$

Proof. We use the product metric on

$$
\mathcal { M } = \mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 } ,
$$

namely

$$
\langle ( a _ { \theta } , a _ { \beta } ) , ( b _ { \theta } , b _ { \beta } ) \rangle : = \langle a _ { \theta } , b _ { \theta } \rangle + \langle a _ { \beta } , b _ { \beta } \rangle ,
$$

and

$$
\| ( a _ { \theta } , a _ { \beta } ) \| ^ { 2 } : = \| a _ { \theta } \| ^ { 2 } + \| a _ { \beta } \| ^ { 2 } .
$$

Fix t such that $y _ { t } \in \mathcal { U } _ { r _ { \mathrm { l o c } } }$ . We prove the one-step estimate on one sphere and then add the two block estimates.

Let $u \in \mathbb { S } ^ { d - 1 }$ , let $v \in \mathbb { S } ^ { d - 1 }$ , and let $h \in T _ { u } \mathbb { S } ^ { d - 1 }$ . Consider the normalized spherical step

$$
\widehat { u } : = \frac { u - \delta h } { \| u - \delta h \| } .
$$

Since $h \perp u ,$

$$
\| u - \delta h \| ^ { 2 } = 1 + \delta ^ { 2 } \| h \| ^ { 2 } .
$$

Define

$$
\tau ( h ) : = \left\{ \begin{aligned} & \frac { \operatorname { a r c t a n } ( \delta \| h \| ) } { \| h \| } , & h \neq 0 , \\ & 0 , & h = 0 . \end{aligned} \right.
$$

Then

$$
\widehat { u } = \mathrm { E x p } _ { u } ( - \tau ( h ) h ) .
$$

Indeed, when $h \neq 0$ , the normalized point lies on the great circle through u in direction $- h / \| h \|$ with angular displacement arctan $\iota ( \delta \| \bar { h } \| )$ . The case $h = 0$ is immediate.

Now set

$$
q _ { v } ( u ) : = \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( u , v ) ^ { 2 } .
$$

Since u lies in the local cap around v, and since the normalized step has spherical length at most $\pi / 2$ after shrinking $r _ { \mathrm { l o c } }$ if necessary the geodesic segment used above remains in a compact subset away from the cut locus of v. Therefore $q _ { v }$ has uniformly bounded Hessian on this region:

$$
\| \operatorname { H e s s } _ { \mathbb { S } } q _ { v } \| \leq C _ { \operatorname { s p h } } .
$$

Taylor expansion along

$$
s \mapsto \operatorname { E x p } _ { u } ( - s \tau ( h ) h )
$$

gives

$$
q _ { v } ( \widehat { u } ) \leq q _ { v } ( u ) + \langle \nabla _ { \mathbb { S } } q _ { v } ( u ) , - \tau ( h ) h \rangle + \frac { C _ { \operatorname { s p h } } } { 2 } \tau ( h ) ^ { 2 } \| h \| ^ { 2 } .
$$

Since

$$
\nabla _ { \mathbb { S } } q _ { v } ( u ) = - \operatorname { L o g } _ { u } ( v ) ,
$$

we get

$$
q _ { v } ( \widehat { u } ) \leq q _ { v } ( u ) + \tau ( h ) \langle h , \operatorname { L o g } _ { u } ( v ) \rangle + \frac { C _ { \operatorname { s p h } } } { 2 } \tau ( h ) ^ { 2 } \| h \| ^ { 2 } .
$$

We compare $\tau ( h )$ with δ. Since

$$
0 \leq \tau ( h ) \leq \delta ,
$$

and, writing $x = \delta \| h \|$

$$
0 \leq \delta \| h \| - \operatorname { a r c t a n } ( \delta \| h \| ) = x - \operatorname { a r c t a n } x \leq C x ^ { 2 } ,
$$

we have

$$
\left| \delta - \tau ( h ) \right| \| h \| \leq C \delta ^ { 2 } \| h \| ^ { 2 } .
$$

Also u is within distance $r _ { \mathrm { l o c } }$ of $v ,$ so

$$
\| \operatorname { L o g } _ { u } ( v ) \| = \operatorname { d i s t } _ { \mathbb { S } } ( u , v ) \leq r _ { \operatorname { l o c } } .
$$

Therefore

$$
\tau ( h ) \langle h , \operatorname { L o g } _ { u } ( v ) \rangle \leq \delta \langle h , \operatorname { L o g } _ { u } ( v ) \rangle + C r _ { \operatorname { l o c } } \delta ^ { 2 } \| h \| ^ { 2 } .
$$

Moreover,

$$
\begin{array} { r } { \tau ( h ) ^ { 2 } \| h \| ^ { 2 } \leq \delta ^ { 2 } \| h \| ^ { 2 } . } \end{array}
$$

Thus

$$
q _ { v } ( \widehat { u } ) \leq q _ { v } ( u ) + \delta \langle h , \operatorname { L o g } _ { u } ( v ) \rangle + C _ { \operatorname { r e t } } ^ { ( 1 ) } \delta ^ { 2 } \| h \| ^ { 2 } ,
$$

where $C _ { \mathrm { r e t } } ^ { ( 1 ) }$ depends only on $r _ { \mathrm { l o c } }$ and $C _ { \mathrm { s p h } }$

Apply this estimate first with

$$
u = \theta _ { t } , \qquad v = \theta ^ { * } , \qquad h = g _ { t } ^ { ( \theta ) } ,
$$

and then with

$$
u = \beta _ { t } , \qquad v = \beta ^ { * } , \qquad h = g _ { t } ^ { ( \beta ) } .
$$

The normalized SGD updates are

$$
\theta _ { t + 1 } = \frac { \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } } { \| \theta _ { t } - \delta g _ { t } ^ { ( \theta ) } \| } , \qquad \beta _ { t + 1 } = \frac { \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } } { \| \beta _ { t } - \delta g _ { t } ^ { ( \beta ) } \| } .
$$

Hence

$$
\frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t + 1 } , \theta ^ { * } ) ^ { 2 } \leq \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t } , \theta ^ { * } ) ^ { 2 } + \delta \left\langle g _ { t } ^ { ( \theta ) } , \operatorname { L o g } _ { \theta _ { t } } ( \theta ^ { * } ) \right\rangle + C _ { \operatorname { r e t } } ^ { ( 1 ) } \delta ^ { 2 } \| g _ { t } ^ { ( \theta ) } \| ^ { 2 } ,
$$

and

$$
\frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t + 1 } , \beta ^ { * } ) ^ { 2 } \leq \frac { 1 } { 2 } \operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t } , \beta ^ { * } ) ^ { 2 } + \delta \left\langle g _ { t } ^ { ( \beta ) } , \operatorname { L o g } _ { \beta _ { t } } ( \beta ^ { * } ) \right\rangle + C _ { \operatorname { r e t } } ^ { ( 1 ) } \delta ^ { 2 } \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } .
$$

Adding the two estimates gives

$$
Q _ { t + 1 } \leq Q _ { t } + \delta \langle g _ { t } , \mathcal { L } _ { t } \rangle + C _ { \operatorname * { r e t } } \delta ^ { 2 } \| g _ { t } \| ^ { 2 } ,
$$

after increasing the constant $C _ { \mathrm { r e t } }$

Finally,

$$
g _ { t } = \bar { g } _ { t } + ( g _ { t } - \bar { g } _ { t } ) ,
$$

so

$$
\langle g _ { t } , \mathcal { L } _ { t } \rangle = \langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle + \langle g _ { t } - \bar { g } _ { t } , \mathcal { L } _ { t } \rangle = \langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle + \Xi _ { t } .
$$

With $G _ { t } = \| g _ { t } \| ^ { 2 }$ , this yields

$$
Q _ { t + 1 } \leq Q _ { t } + \delta \langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle + \delta \Xi _ { t } + C _ { \operatorname * { r e t } } \delta ^ { 2 } G _ { t } ,
$$

which proves (197).

**Lemma D.23** (Sharp local self-quenching). Inside $\mathcal { U } _ { r _ { \mathrm { l o c } } }$ , there exists $C _ { \mathrm { s q } } > 0 ,$ , independent of d, such that

$$
\begin{aligned} { \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] } & { { } \leq C _ { \operatorname { s q } } d \thinspace Q _ { t } , } \\ { \mathbb { E } [ \Xi _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] } & { { } \leq C _ { \operatorname { s q } } Q _ { t } ^ { 2 } , } \\ \end{aligned}
$$

and

$$
\mathbb { E } \Big [ { ( G _ { t } - \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] ) } ^ { 2 } \mid \mathcal { F } _ { t } \Big ] \leq C _ { \operatorname { s q } } d ^ { 2 } Q _ { t } ^ { 2 } .
$$

Proof. Condition on ${ \mathcal { F } } _ { t } ,$ so that $( \theta _ { t } , \beta _ { t } )$ are deterministic. To lighten notation, write

$$
\theta : = \theta _ { t } , \qquad \beta : = \beta _ { t } ,
$$

and set

$$
d _ { \theta } : = \operatorname { d i s t } _ { \mathbb { S } } ( \theta , \theta ^ { * } ) , \qquad d _ { \beta } : = \operatorname { d i s t } _ { \mathbb { S } } ( \beta , \beta ^ { * } ) .
$$

Since

$$
Q _ { t } = \frac { 1 } { 2 } \big ( d _ { \theta } ^ { 2 } + d _ { \beta } ^ { 2 } \big ) ,
$$

we have

$$
d _ { \theta } ^ { 2 } + d _ { \beta } ^ { 2 } = 2 Q _ { t } .
$$

Let

$$
a : = \operatorname { L o g } _ { \theta } ( \theta ^ { * } ) \in T _ { \theta } \mathbb { S } ^ { d - 1 } , \qquad b : = \operatorname { L o g } _ { \beta } ( \beta ^ { * } ) \in T _ { \beta } \mathbb { S } ^ { d - 1 } ,
$$

so that

$$
\| a \| = d _ { \theta } , \qquad \| b \| = d _ { \beta } .
$$

Write the one-sample prediction as

$$
f _ { \beta , \theta } ( x ) = \psi ( s ) , \qquad s : = z _ { \beta } ( x ) \cdot \theta = \sum _ { i = 1 } ^ { d } \theta _ { i } \: \phi ( u _ { i } ) , \qquad u _ { i } : = x ^ { ( i ) } \cdot \beta ,
$$

and the teacher prediction as

$$
f _ { \beta ^ { * } , \theta ^ { * } } ( x ) = \psi ( s ^ { * } ) , \qquad s ^ { * } : = z _ { \beta ^ { * } } ( x ) \cdot \theta ^ { * } = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \phi ( u _ { i } ^ { * } ) , \qquad u _ { i } ^ { * } : = x ^ { ( i ) } \cdot \beta ^ { * } .
$$

Define the residual

$$
R : = f _ { \beta , \theta } ( x ) - f _ { \beta ^ { * } , \theta ^ { * } } ( x ) = \psi ( s ) - \psi ( s ^ { * } ) .
$$

The spherical one-sample gradients are

$$
g _ { t } ^ { ( \theta ) } = 2 R   \psi ^ { \prime } ( s )   P _ { \theta } z _ { \beta } ( x ) ,
$$

and

$$
g _ { t } ^ { ( \beta ) } = 2 R \mathop { \psi ^ { \prime } ( s ) } P _ { \beta } \Big ( \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( u _ { i } ) x ^ { ( i ) } \Big ) .
$$

Set

$$
g ^ { ( \theta ) } : = g _ { t } ^ { ( \theta ) } , \qquad g ^ { ( \beta ) } : = g _ { t } ^ { ( \beta ) } , \qquad g _ { t } = ( g ^ { ( \theta ) } , g ^ { ( \beta ) } ) ,
$$

and

$$
G _ { t } : = \| g _ { t } \| ^ { 2 } = \| g ^ { ( \theta ) } \| ^ { 2 } + \| g ^ { ( \beta ) } \| ^ { 2 } .
$$

Also recall

$$
\Xi _ { t } = \langle g _ { t } - \bar { g } _ { t } , ( a , b ) \rangle , \qquad \bar { g } _ { t } : = \mathbb { E } [ g _ { t } \mid \mathcal { F } _ { t } ] .
$$

All moment estimates below follow from Assumption (A3) and Remark B.1.

**residual self-quenching.**

We claim that for $m = 2 , 4 , 8 ,$

$$
\mathbb { E } [ | R | ^ { m } \mid \mathcal { F } _ { t } ] \leq C _ { m } Q _ { t } ^ { m / 2 } .
$$

Since $\psi ^ { \prime }$ is bounded,

$$
| R | \leq \| \psi ^ { \prime } \| _ { \infty }   | s - s ^ { * } | .
$$

Decompose

$$
s - s ^ { * } = A + B ,
$$

where

$$
A : = \sum _ { i = 1 } ^ { d } ( \theta _ { i } - \theta _ { i } ^ { * } ) \phi ( u _ { i } ) ,
$$

and

$$
B : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { * } \big ( \phi ( u _ { i } ) - \phi ( u _ { i } ^ { * } ) \big ) .
$$

For A: the variables $\phi ( u _ { i } )$ are iid, centered, and have finite moments up to order 8. Hence by Rosenthal’s inequality, for $m \in \{ 2 , 4 , 8 \}$

$$
\| A \| _ { L ^ { m } ( \mathbb { P } ( \cdot | \mathcal { F } _ { t } ) ) } \leq C _ { m } \| \theta - \theta ^ { * } \| _ { 2 } .
$$

Since Euclidean distance is bounded by geodesic distance on the sphere,

$$
\| \theta - \theta ^ { * } \| _ { 2 } \leq d _ { \theta } ,
$$

we get

$$
\| A \| _ { L ^ { m } ( \mathbb { P } ( \cdot | \mathcal { F } _ { t } ) ) } \leq C _ { m } d _ { \theta } .
$$

For $B ;$ the blocks $x ^ { ( i ) }$ are independent, so the summands

$$
Y _ { i } : = \theta _ { i } ^ { * } \big ( \phi ( u _ { i } ) - \phi ( u _ { i } ^ { * } ) \big )
$$

are independent across i. They are centered because $u _ { i } \sim N ( 0 , 1 )$ and $u _ { i } ^ { * } \sim N ( 0 , 1 )$ , hence

$$
\mathbb { E } [ \phi ( u _ { i } ) - \phi ( u _ { i } ^ { * } ) ] = 0 .
$$

Using the Lipschitzness of $\phi ,$

$$
| Y _ { i } | \leq | \theta _ { i } ^ { * } | \mathrm { L i p } ( \phi ) \left| u _ { i } - u _ { i } ^ { * } \right| = | \theta _ { i } ^ { * } | \mathrm { L i p } ( \phi ) \left| x ^ { ( i ) } \cdot ( \beta - \beta ^ { * } ) \right| .
$$

Thus for $m \in \{ 2 , 4 , 8 \}$

$$
\sum _ { i = 1 } ^ { d } \mathbb { E } [ | Y _ { i } | ^ { m } \mid \mathcal { F } _ { t } ] \leq C _ { m } \| \beta - \beta ^ { * } \| _ { 2 } ^ { m } \sum _ { i = 1 } ^ { d } | \theta _ { i } ^ { * } | ^ { m } \leq C _ { m } d _ { \beta } ^ { m } ,
$$

since $\begin{array} { r } { \sum _ { i } | \theta _ { i } ^ { * } | ^ { m } \leq \| \theta ^ { * } \| _ { 2 } ^ { m } = 1 } \end{array}$ for $m \geq 2 .$ . Applying Rosenthal again,

$$
\| B \| _ { L ^ { m } ( \mathbb { P } ( \cdot | \mathcal { F } _ { t } ) ) } \leq C _ { m } d _ { \beta } , \qquad m = 2 , 4 , 8 .
$$

Combining the bounds for A and B,

$$
\| s - s ^ { * } \| _ { L ^ { m } ( \mathbb { P } ( \cdot | \mathcal { F } _ { t } ) ) } \leq C _ { m } ( d _ { \theta } + d _ { \beta } ) \leq C _ { m } \sqrt { d _ { \theta } ^ { 2 } + d _ { \beta } ^ { 2 } } = C _ { m } \sqrt { 2 Q _ { t } } .
$$

Hence

$$
\| R \| _ { L ^ { m } ( \mathbb { P } ( \cdot | \mathcal { F } _ { t } ) ) } \leq C _ { m } \sqrt { Q _ { t } } , \qquad m = 2 , 4 , 8 ,
$$

which is equivalent to

$$
\mathbb { E } [ | R | ^ { m } \mid \mathcal { F } _ { t } ] \leq C _ { m } Q _ { t } ^ { m / 2 } , \qquad m = 2 , 4 , 8 .
$$

**feature-side moment bounds.**

Define

$$
z : = z _ { \beta } ( x ) = ( \phi ( u _ { 1 } ) , \ldots , \phi ( u _ { d } ) ) , \qquad h : = P _ { \beta } \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( u _ { i } ) x ^ { ( i ) } ,
$$

so that

$$
g ^ { ( \theta ) } = A \cdot P _ { \theta } z , \qquad g ^ { ( \beta ) } = A \cdot h , \qquad A : = 2 \psi ^ { \prime } ( s ) R ,
$$

and $G _ { t } \leq C R ^ { 2 } W$ where $W : = \| z \| ^ { 2 } + \| h \| ^ { 2 }$ . The same Gaussian moment computations used in the proof of Lemma E.7 give, for $k = 1 , 2 , 4 ,$

$$
\mathbb { E } [ \| z \| ^ { 2 k } \mid \mathcal { F } _ { t } ] \leq C d ^ { k } , \qquad \mathbb { E } [ \| h \| ^ { 2 k } \mid \mathcal { F } _ { t } ] \leq C d ^ { k } .
$$

Hence $\begin{aligned} { \mathbb { E } [ W ^ { k } \mid \mathcal { F } _ { t } ] \leq C d ^ { k } } \\ \end{aligned}$ for $k = 1 , 2 ,$ 4.

**bound on** $\mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] .$

Since $G _ { t } \leq C R ^ { 2 } W$ , Cauchy–Schwarz gives

$$
\mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] \leq C \left( \mathbb { E } [ R ^ { 4 } \mid \mathcal { F } _ { t } ] \right) ^ { 1 / 2 } \Bigl ( \mathbb { E } [ W ^ { 2 } \mid \mathcal { F } _ { t } ] \Bigr ) ^ { 1 / 2 } .
$$

Using Step 1 with $m = 4$ and Step 2,

$$
\begin{array} { r } { \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] \leq C   ( Q _ { t } ^ { 2 } ) ^ { 1 / 2 } ( d ^ { 2 } ) ^ { 1 / 2 } = C d   Q _ { t } . } \end{array}
$$

**bound on** $\mathbb { E } [ \Xi _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] .$

Since conditional variance is bounded by the second moment,

$$
\mathbb { E } [ \Xi _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] \leq \mathbb { E } \Big [ \big ( \langle g ^ { ( \theta ) } , a \rangle + \langle g ^ { ( \beta ) } , b \rangle \big ) ^ { 2 } \Big | \mathcal { F } _ { t } \Big ] \: .
$$

Hence

$$
\mathop { \mathbb { E } } [ \Xi _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] \leq 2 \mathop { \mathbb { E } } [ \langle g ^ { ( \theta ) } , a \rangle ^ { 2 } \mid \mathcal { F } _ { t } ] + 2 \mathop { \mathbb { E } } [ \langle g ^ { ( \beta ) } , b \rangle ^ { 2 } \mid \mathcal { F } _ { t } ] .
$$

For the θ-block, $a \in T _ { \theta } \mathbb { S } ^ { d - 1 }$ , so

$$
\langle P _ { \theta } z , a \rangle = \langle z , a \rangle .
$$

Thus

$$
\langle g ^ { ( \theta ) } , a \rangle = 2 R   \psi ^ { \prime } ( s )   \langle z , a \rangle .
$$

Therefore

$$
\mathbb { E } [ \langle g ^ { ( \theta ) } , a \rangle ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C \left( \mathbb { E } [ R ^ { 4 } \mid \mathcal { F } _ { t } ] \right) ^ { 1 / 2 } \Bigl ( \mathbb { E } [ \langle z , a \rangle ^ { 4 } \mid \mathcal { F } _ { t } ] \Bigr ) ^ { 1 / 2 } .
$$

Now $\begin{array} { r } { \langle z , a \rangle = \sum _ { i } a _ { i } \phi ( u _ { i } ) } \end{array}$ is a linear statistic of iid centered variables with finite fourth moment, so Rosenthal yields

Hence

$$
\mathbb { E } [ \langle z , a \rangle ^ { 4 } \mid \mathcal { F } _ { t } ] \leq C \| a \| ^ { 4 } .
$$

$$
\begin{array} { r } { \mathbb { E } [ \langle g ^ { ( \theta ) } , a \rangle ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C   Q _ { t }   \| a \| ^ { 2 } \leq C   Q _ { t } ^ { 2 } . } \end{array}
$$

For the β-block,

$$
\langle g ^ { ( \beta ) } , b \rangle = 2 R   \psi ^ { \prime } ( s )   \langle h , b \rangle .
$$

Conditionally on $( u _ { 1 } , \ldots , u _ { d } )$ , the scalar $\langle h , b \rangle$ is Gaussian with variance

$$
\| b \| ^ { 2 } \sigma ^ { 2 } , \qquad \sigma ^ { 2 } = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { 2 } \phi ^ { \prime } ( u _ { i } ) ^ { 2 } .
$$

Therefore

$$
\mathbb { E } [ \langle h , b \rangle ^ { 4 } \mid u , \mathcal { F } _ { t } ] \leq C \| b \| ^ { 4 } \sigma ^ { 4 } .
$$

Averaging and using $\mathbb { E } [ \sigma ^ { 4 } \mid \mathcal { F } _ { t } ] \leq C ,$

$$
\mathbb { E } [ \langle h , b \rangle ^ { 4 } \mid \mathcal { F } _ { t } ] \leq C \| b \| ^ { 4 } .
$$

Thus

$$
\mathbb { E } [ \langle g ^ { ( \beta ) } , b \rangle ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C \left( \mathbb { E } [ R ^ { 4 } \mid \mathcal { F } _ { t } ] \right) ^ { 1 / 2 } \Bigl ( \mathbb { E } [ \langle h , b \rangle ^ { 4 } \mid \mathcal { F } _ { t } ] \Bigr ) ^ { 1 / 2 } \leq C \mathop { Q _ { t } } \| b \| ^ { 2 } \leq C \mathop { Q _ { t } ^ { 2 } } .
$$

Combining the two block estimates,

$$
\mathbb { E } [ \Xi _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C Q _ { t } ^ { 2 } .
$$

**centered normalization fluctuation.**

Since

$$
\mathbb { E } \Big [ { ( G _ { t } - \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] ) } ^ { 2 } \Big | \mathcal { F } _ { t } \Big ] \leq \mathbb { E } [ G _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] ,
$$

it suffices to bound $\mathbb { E } [ G _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ]$ . Using $G _ { t } \leq C R ^ { 2 } W$

$$
G _ { t } ^ { 2 } \leq C R ^ { 4 } W ^ { 2 } .
$$

Hence, by Cauchy–Schwarz,

$$
\mathbb { E } [ G _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C \left( \mathbb { E } [ R ^ { 8 } \mid \mathcal { F } _ { t } ] \right) ^ { 1 / 2 } \Bigl ( \mathbb { E } [ W ^ { 4 } \mid \mathcal { F } _ { t } ] \Bigr ) ^ { 1 / 2 } .
$$

Applying Step 1 with $m = 8$ and Step 2,

$$
\begin{array} { r } { \mathbb { E } [ G _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C   ( Q _ { t } ^ { 4 } ) ^ { 1 / 2 } ( d ^ { 4 } ) ^ { 1 / 2 } = C d ^ { 2 } Q _ { t } ^ { 2 } . } \end{array}
$$

Therefore

$$
\mathbb { E } \Big [ { ( G _ { t } - \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] ) } ^ { 2 } \Big | \mathcal { F } _ { t } \Big ] \leq C d ^ { 2 } Q _ { t } ^ { 2 } .
$$

This proves the lemma.

## D.4 Strong Recovery Dynamics

With all the controlling lemmas needed, we now move to prove the strong recovery dynamics.

**Proposition D.24** (One local SGD epoch contracts). Assume Lemma C.15, Lemma D.22, and Lemma D.23. Let the local step size satisfy

$$
\delta = \delta _ { \operatorname { l o c } } = \frac { c _ { \operatorname { l o c } } } { d } , \qquad C _ { \operatorname { r e t } } C _ { \operatorname { s q } } \delta d \leq \mu _ { \operatorname { l o c } } .
$$

Let s be a stopping time, and suppose that, conditionally on $\mathcal { F } _ { s } ,$ ,

$$
Q _ { s } \leq B , \qquad 0 \leq B \leq \frac { r _ { \mathrm { l o c } } ^ { 2 } } { 3 2 } .
$$

Define $\tau _ { B } : = \operatorname* { i n f } \{ t \geq s : Q _ { t } > 2 B \}$ . Then there exist constants $C _ { \mathrm { e p } } < \infty ,   C < \infty$ , and $d _ { 0 } < \infty$ depending only on the model constants, such that for all $d \geq d _ { 0 }$ , with

$$
L _ { \mathrm { e p } } : = \left\lceil \frac { C _ { \mathrm { e p } } } { \delta } \right\rceil ,
$$

one has

$$
\mathbb { P } \left( Q _ { s + L _ { \operatorname { e p } } } \leq \frac { B } { 2 } \: { a n d } \: \tau _ { B } > s + L _ { \operatorname { e p } } \; \middle | \; \mathcal { F } _ { s } \right) \geq 1 - C \delta .
$$

Equivalently, with probability at least $1 - C \delta ,$

$$
Q _ { s + L _ { \operatorname { e p } } } \leq \frac { B } { 2 } \qquad \mathit { a n d } \qquad Q _ { t } \leq 2 B \quad \mathit { f o r \: e v e r y } \: s \leq t \leq s + L _ { \operatorname { e p } } .
$$

Proof. If $B = 0 .$ , then $Q _ { s } = 0 , \mathrm { s o } \; y _ { s } = y ^ { * }$ . By Lemma D.23,

$$
\mathbb { E } [ G _ { s } \mid \mathcal { F } _ { s } ] \leq C _ { \operatorname { s q } } d Q _ { s } = 0 ,
$$

hence $G _ { s } = 0$ almost surely conditionally on $\mathcal { F } _ { s }$ . Thus the SGD step is trivial at $y ^ { * }$ , and the same argument iterates. The conclusion is therefore immediate. Hence assume $B > 0 .$

Throughout the proof we condition on $\mathcal { F } _ { s }$ . Since the samples after time s are fresh, all martingale and conditional moment estimates hold with the same constants.

## Step 1: stopped multiplicative recursion.

For every $t < \tau _ { B }$ , one has $Q _ { t } \leq 2 B$ . Hence

$$
\operatorname { d i s t } _ { \mathcal { M } } ( y _ { t } , y ^ { * } ) ^ { 2 } = 2 Q _ { t } \leq 4 B \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 8 } < r _ { \operatorname { l o c } } ^ { 2 } .
$$

Thus $y _ { t } \in \mathcal { U } _ { r _ { \mathrm { l o c } } }$ , and the local one-step recursion is valid. By Lemma D.22,

$$
Q _ { t + 1 } \leq Q _ { t } + \delta \langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle + \delta \Xi _ { t } + C _ { \operatorname * { r e t } } \delta ^ { 2 } G _ { t } .
$$

Since $\bar { g } _ { t } = \nabla _ { \mathcal { M } } L ( y _ { t } )$ , Lemma C.15 gives

$$
\langle \bar { g } _ { t } , \mathcal { L } _ { t } \rangle = \langle \nabla _ { \mathcal { M } } L ( y _ { t } ) , \mathcal { L } _ { t } \rangle \leq - 2 \mu _ { \operatorname { l o c } } Q _ { t } .
$$

Define

$$
\zeta _ { t } : = G _ { t } - \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] .
$$

Then, for $t < \tau _ { B } ,$

$$
\begin{array} { r } { Q _ { t + 1 } \leq Q _ { t } - 2 \mu _ { \mathrm { l o c } } \delta Q _ { t } + \delta \Xi _ { t } + C _ { \mathrm { r e t } } \delta ^ { 2 } \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] + C _ { \mathrm { r e t } } \delta ^ { 2 } \zeta _ { t } . } \end{array}
$$

By Lemma D.23,

$$
\mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] \leq C _ { \operatorname { s q } } d Q _ { t } .
$$

Therefore

$$
Q _ { t + 1 } \leq \left( 1 - \left( 2 \mu _ { \operatorname * { l o c } } - C _ { \operatorname * { r e t } } C _ { \operatorname * { s q } } \delta d \right) \delta \right) Q _ { t } + \delta \Xi _ { t } + C _ { \operatorname * { r e t } } \delta ^ { 2 } \zeta _ { t } .
$$

The local step-size condition implies

$$
2 \mu _ { \operatorname { l o c } } - C _ { \operatorname { r e t } } C _ { \operatorname { s q } } \delta d \geq \mu _ { \operatorname { l o c } } .
$$

Set

$$
\lambda : = \mu _ { \mathrm { l o c } } , \qquad \alpha : = 1 - \lambda \delta .
$$

For d large enough, $\alpha \in ( 0 , 1 )$ . Thus, for every $t < \tau _ { B } ,$

$$
Q _ { t + 1 } \leq \alpha Q _ { t } + \Delta N _ { t + 1 } ,\tag{198}
$$

where

$$
\Delta N _ { t + 1 } : = \delta \Xi _ { t } + C _ { \operatorname * { r e t } } \delta ^ { 2 } \zeta _ { t } .
$$

Moreover,

$$
\mathbb { E } [ \Delta N _ { t + 1 } \mid \mathcal { F } _ { t } ] = 0 .
$$

**Step 2: martingale variance on the stopped epoch.**

By Lemma D.23,

and

$$
\begin{aligned} { \mathbb { E } [ \Xi _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C _ { \operatorname { s q } } Q _ { t } ^ { 2 } , } \\ \end{aligned}
$$

$$
\mathbb { E } [ \zeta _ { t } ^ { 2 } \mid \mathcal { F } _ { t } ] = \mathbb { E } \Big [ ( G _ { t } - \mathbb { E } [ G _ { t } \mid \mathcal { F } _ { t } ] ) ^ { 2 } \Big | \mathcal { F } _ { t } \Big ] \leq C _ { \operatorname { s q } } d ^ { 2 } Q _ { t } ^ { 2 } .
$$

Hence, using $(a + b)^{2} \leq 2a^{2} + 2b^{2}$

$$
\begin{aligned} { \mathbb { E } [ ( \Delta N _ { t + 1 } ) ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C \delta ^ { 2 } Q _ { t } ^ { 2 } + C \delta ^ { 4 } d ^ { 2 } Q _ { t } ^ { 2 } . } \\ \end{aligned}
$$

Since δd is bounded under the local step-size regime,

$$
\mathbb { E } [ ( \Delta N _ { t + 1 } ) ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C \delta ^ { 2 } Q _ { t } ^ { 2 } .
$$

On $\{ t < \tau _ { B } \} , Q _ { t } \leq 2 B$ , and therefore

$$
\mathbb { E } [ ( \Delta N _ { t + 1 } ) ^ { 2 } \mid \mathcal { F } _ { t } ] \leq C \delta ^ { 2 } B ^ { 2 } .
$$

Define the stopped martingale increments

$$
\Delta \widetilde { N } _ { t + 1 } : = \mathbf { 1 } _ { \{ t < \tau _ { B } \} } \Delta N _ { t + 1 } ,
$$

and for $u = s , \ldots , s + L _ { \mathrm { e p } }$

$$
\widetilde { N } _ { u } : = \sum _ { k = s } ^ { u - 1 } \Delta \widetilde { N } _ { k + 1 } , \qquad \widetilde { N } _ { s } : = 0 .
$$

Then $( \widetilde { N } _ { u } ) _ { u = s } ^ { s + L _ { \operatorname { e p } } }$ is a martingale, and

$$
\mathbb { E } \Big [ | \widetilde { N } _ { s + L _ { \operatorname { e p } } } | ^ { 2 } \Big | \mathcal { F } _ { s } \Big ] = \mathbb { E } \left[ \sum _ { k = s } ^ { s + L _ { \operatorname { e p } } - 1 } \mathbb { E } [ ( \Delta \widetilde { N } _ { k + 1 } ) ^ { 2 } \mid \mathcal { F } _ { k } ] \Bigg | \mathcal { F } _ { s } \right] \leq C L _ { \operatorname { e p } } \delta ^ { 2 } B ^ { 2 } .
$$

Since

$$
L _ { \mathrm { e p } } = \left\lceil \frac { C _ { \mathrm { e p } } } { \delta } \right\rceil \leq \frac { C } { \delta }
$$

for d large enough,

$$
\mathbb { E } \Big [ | \widetilde { N } _ { s + L _ { \operatorname { e p } } } | ^ { 2 } \Big | \mathcal { F } _ { s } \Big ] \leq C \delta B ^ { 2 } .
$$

By Doob’s $L ^ { 2 }$ maximal inequality,

$$
\mathbb { E } { \left[ \operatorname* { s u p } _ { s \leq u \leq s + L _ { \operatorname { e p } } } | \widetilde { N } _ { u } | ^ { 2 } \middle | \mathcal { F } _ { s } \right] } \leq C \delta B ^ { 2 } .
$$

Therefore, by Markov’s inequality,

$$
\mathbb { P } \left( \operatorname* { s u p } _ { s \leq u \leq s + L _ { \operatorname { e p } } } | \widetilde { N } _ { u } | > \frac { B } { 8 } \middle | \mathcal { F } _ { s } \right) \leq C \delta .
$$

## Step 3: weighted martingale control.

For $1 \leq \ell \leq L _ { \mathrm { e p } }$ , define the stopped geometric convolution

$$
\widetilde { S } _ { \ell } : = \sum _ { j = 0 } ^ { \ell - 1 } \alpha ^ { \ell - 1 - j } \Delta \widetilde { N } _ { s + j + 1 } .
$$

We claim that

$$
\operatorname* { s u p } _ { 1 \leq \ell \leq L _ { \operatorname { e p } } } | \widetilde { S } _ { \ell } | \leq 2 \operatorname* { s u p } _ { s \leq u \leq s + L _ { \operatorname { e p } } } | \widetilde { N } _ { u } | .
$$

Indeed, for fixed $\ell ,$ write

$$
A _ { j } : = \widetilde { N } _ { s + j } , \qquad j = 0 , \ldots , \ell .
$$

Then $A _ { 0 } = 0$ and

$$
\Delta \widetilde { N } _ { s + j + 1 } = A _ { j + 1 } - A _ { j } .
$$

By summation by parts,

$$
\widetilde { S } _ { \ell } = A _ { \ell } - ( 1 - \alpha ) \sum _ { j = 1 } ^ { \ell - 1 } \alpha ^ { \ell - 1 - j } A _ { j } .
$$

Thus

$$
| \widetilde { S } _ { \ell } | \leq \operatorname* { s u p } _ { 0 \leq j \leq \ell } | A _ { j } | + ( 1 - \alpha ) \sum _ { j = 1 } ^ { \ell - 1 } \alpha ^ { \ell - 1 - j } \operatorname* { s u p } _ { 0 \leq j \leq \ell } | A _ { j } | \leq 2 \operatorname* { s u p } _ { 0 \leq j \leq \ell } | A _ { j } | .
$$

Taking the supremum over ℓ proves the claim.

Define the epoch good event

$$
\mathcal { E } _ { \operatorname { e p } } : = \left\{ \operatorname* { s u p } _ { 1 \leq \ell \leq L _ { \operatorname { e p } } } | \widetilde { S } _ { \ell } | \leq \frac { B } { 4 } \right\} .
$$

By the preceding maximal bound,

$$
\mathbb { P } ( \mathcal { E } _ { \operatorname { e p } } \mid \mathcal { F } _ { s } ) \geq 1 - C \delta .
$$

**Step 4: contraction on** $\mathcal { E } _ { \mathrm { e p } } ,$

We prove by induction that, on $\mathcal { E } _ { \mathrm { e p } }$

$$
Q _ { s + \ell } \leq \alpha ^ { \ell } B + \frac { B } { 4 } \qquad \operatorname { f o r \: e v e r y } \: 0 \leq \ell \leq L _ { \operatorname { e p } } .
$$

For $\ell = 0 .$ , this follows from $Q _ { s } \leq B$

Assume the claim has been proved up to time $s + \ell - 1$ , where $1   \leq   \ell   \leq   L _ { \mathrm { e p } }$ . Then, for every $0 \leq j \leq \ell - 1$ ,

$$
Q _ { s + j } \leq \alpha ^ { j } B + \frac { B } { 4 } \leq B + \frac { B } { 4 } < 2 B .
$$

Hence $\tau _ { B } > s + \ell - 1$ , so the original increments and the stopped increments agree on the interval $s , \ldots , s + \ell - 1$ . Iterating (198) gives

$$
Q _ { s + \ell } \leq \alpha ^ { \ell } Q _ { s } + \sum _ { j = 0 } ^ { \ell - 1 } \alpha ^ { \ell - 1 - j } \Delta N _ { s + j + 1 } = \alpha ^ { \ell } Q _ { s } + \widetilde { S } _ { \ell } .
$$

On $\mathcal { E } _ { \mathrm { e p } }$ , this yields

$$
Q _ { s + \ell } \leq \alpha ^ { \ell } B + \frac { B } { 4 } .
$$

This closes the induction. In particular,

$$
Q _ { s + \ell } < 2 B \qquad \mathrm { f o r \: e v e r y \: } 0 \leq \ell \leq L _ { \mathrm { e p } } ,
$$

and therefore

$$
\tau _ { B } > s + L _ { \mathrm { e p } } .
$$

It remains to choose $C _ { \mathrm { e p } }$ so that the endpoint is at most $B / 2 .$ Choose $C _ { \mathrm { e p } }$ large enough that

$$
e ^ { - \lambda C _ { \mathrm { e p } } } \leq \frac { 1 } { 4 } .
$$

Since

$$
L _ { \mathrm { e p } } = \left\lceil \frac { C _ { \mathrm { e p } } } { \delta } \right\rceil , \qquad \alpha = 1 - \lambda \delta ,
$$

we have, for d large enough,

$$
\alpha ^ { L _ { \operatorname { e p } } } \leq e ^ { - \lambda \delta L _ { \operatorname { e p } } } \leq e ^ { - \lambda C _ { \operatorname { e p } } } \leq \frac { 1 } { 4 } .
$$

Thus, on $\mathcal { E } _ { \mathrm { e p } } ,$

$$
Q _ { s + L _ { \operatorname { e p } } } \leq \alpha ^ { L _ { \operatorname { e p } } } B + \frac { B } { 4 } \leq \frac { B } { 4 } + \frac { B } { 4 } = \frac { B } { 2 } .
$$

Together with $\tau _ { B } > s + L _ { \mathrm { e p } } ,$ , this gives

$$
\mathcal { E } _ { \operatorname { e p } } \subseteq \left\{ Q _ { s + L _ { \operatorname { e p } } } \leq \frac { B } { 2 } \; \mathsf { a n d } \; \tau _ { B } > s + L _ { \operatorname { e p } } \right\} .
$$

Since

$$
\mathbb { P } ( \mathcal { E } _ { \mathrm { e p } } \mid \mathcal { F } _ { s } ) \geq 1 - C \delta ,
$$

the proposition follows.

**Proposition D.25** (Iterated local contraction). Assume Proposition D.24. Let

$$
\delta = \delta _ { \mathrm { l o c } } = \frac { c _ { \mathrm { l o c } } } { d }
$$

satisfy the local step-size condition, and let

$$
L _ { \mathrm { e p } } : = \left[ \frac { C _ { \mathrm { e p } } } { \delta } \right]
$$

be the epoch length from Proposition D.24. Let s be a stopping time and suppose that, conditionally on $\mathcal { F } _ { s } ,$

$$
Q _ { s } \leq B _ { 0 } , \qquad 0 < B _ { 0 } \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 3 2 } .
$$

For $\varepsilon \in ( 0 , B _ { 0 } ] ,$ , define

$$
J _ { \varepsilon } : = \left\lceil \operatorname { l o g } _ { 2 } \frac { B _ { 0 } } { \varepsilon } \right\rceil , \qquad N _ { \varepsilon } : = J _ { \varepsilon } L _ { \operatorname { e p } } .
$$

Then

$$
\mathbb { P } \left( Q _ { s + N _ { \varepsilon } } \leq \varepsilon \; \mathit { a n d } \; Q _ { t } \leq 2 B _ { 0 } \mathit { f o r \: e v e r y } \; s \leq t \leq s + N _ { \varepsilon } \mid \mathcal { F } _ { s } \right) \geq 1 - C \delta J _ { \varepsilon } .\tag{199}
$$

In particular, since $\delta = c _ { \mathrm { l o c } } / d ,$

$$
N _ { \varepsilon } \leq C d \left( 1 + \operatorname { l o g } \frac { B _ { 0 } } { \varepsilon } \right) ,\tag{200}
$$

and

$$
\mathbb { P } \left( Q _ { s + N _ { \varepsilon } } \leq \varepsilon \mid \mathcal { F } _ { s } \right) \geq 1 - C \frac { \operatorname { l o g } ( 2 B _ { 0 } / \varepsilon ) } { d } .\tag{201}
$$

Proof. $\begin{array} { r } { \mathrm { I f }   \varepsilon = B _ { 0 } , } \end{array}$ then $J _ { \varepsilon } = 0 ,   N _ { \varepsilon } = 0$ , and the claim follows from $Q _ { s } \leq B _ { 0 } = \varepsilon$ . Hence assume $\varepsilon < B _ { 0 } , \mathrm { s o } J _ { \varepsilon } \geq 1$

Set

$$
s _ { j } : = s + j L _ { \operatorname { e p } } , \qquad B _ { j } : = 2 ^ { - j } B _ { 0 } , \qquad j = 0 , 1 , \ldots , J _ { \varepsilon } .
$$

Since s is a stopping time, each $s _ { j }$ is also a stopping time. Moreover,

$$
B _ { j } \leq B _ { 0 } \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 3 2 } ,
$$

so Proposition D.24 is applicable at every epoch as soon as $Q _ { s _ { j } } \leq B _ { j }$

For $j = 0 , \ldots , J _ { \varepsilon } - 1$ , define the epoch-success event

$$
\mathcal { A } _ { j } : = \left\{ Q _ { s _ { j + 1 } } \leq B _ { j + 1 } \: \mathsf { a n d } \: Q _ { t } \leq 2 B _ { j } \: \mathsf { f o r \: e v e r y } \: s _ { j } \leq t \leq s _ { j + 1 } \right\} .
$$

Also define

$$
\mathcal { G } _ { m } : = \bigcap _ { j = 0 } ^ { m - 1 } \mathcal { A } _ { j } , \qquad m = 1 , \ldots , J _ { \varepsilon } ,
$$

with $\mathcal { G } _ { 0 }$ equal to the whole probability space.

We claim that, for every $m \leq J _ { \varepsilon }$ , on $\mathcal { G } _ { m }$

$$
Q _ { s _ { m } } \leq B _ { m }
$$

and

$$
Q _ { t } \leq 2 B _ { 0 } \qquad \mathrm { f o r \: e v e r y } \: s \leq t \leq s _ { m } .
$$

Indeed, the first statement follows by induction from the endpoint conclusion in each $\mathcal { A } _ { j }$ . The second follows because, on the j-th epoch,

$$
Q _ { t } \leq 2 B _ { j } \leq 2 B _ { 0 } .
$$

Now fix $j \in \{ 0 , \ldots , J _ { \varepsilon } - 1 \}$ . On $\mathcal { G } _ { j }$ , we have $Q _ { s _ { j } } \leq B _ { j }$ . Applying Proposition D.24 conditionally on $\mathcal { F } _ { s _ { j } }$ gives

$$
\mathbb { P } \left( \mathcal { A } _ { j } ^ { c } \mid \mathcal { F } _ { s _ { j } } \right) \leq C \delta \qquad \operatorname { o n } \mathcal { G } _ { j } .
$$

Therefore,

$$
\mathbb { P } \left( \mathcal { G } _ { j } \cap \mathcal { A } _ { j } ^ { c } \mid \mathcal { F } _ { s } \right) = \mathbb { E } \left[ \mathbf { 1 } _ { \mathcal { G } _ { j } } \mathbb { P } \left( \mathcal { A } _ { j } ^ { c } \mid \mathcal { F } _ { s _ { j } } \right) \big | \: \mathcal { F } _ { s } \right] \leq C \delta .
$$

Taking a union bound over the $J _ { \varepsilon }$ epochs yields

$$
\mathbb { P } \left( \mathcal { G } _ { J _ { \varepsilon } } ^ { c } \mid \mathcal { F } _ { s } \right) \leq C \delta J _ { \varepsilon } .
$$

Hence

$$
\mathbb { P } \left( \mathcal { G } _ { J _ { \varepsilon } } \mid \mathcal { F } _ { s } \right) \geq 1 - C \delta J _ { \varepsilon } .
$$

On $\mathcal { G } _ { J _ { \varepsilon } }$ , we have

$$
Q _ { s + N _ { \varepsilon } } = Q _ { s _ { J _ { \varepsilon } } } \leq B _ { J _ { \varepsilon } } = 2 ^ { - J _ { \varepsilon } } B _ { 0 } \leq \varepsilon ,
$$

by the definition of $J _ { \varepsilon }$ . Also, as shown above,

$$
Q _ { t } \leq 2 B _ { 0 } \qquad \mathrm { f o r \: e v e r y } \: s \leq t \leq s + N _ { \varepsilon } .
$$

This proves the probability estimate.

It remains only to record the sample complexity. Since

$$
L _ { \mathrm { e p } } = \left\lceil \frac { C _ { \mathrm { e p } } } { \delta } \right\rceil \leq \frac { C } { \delta }
$$

for d sufficiently large, and

$$
J _ { \varepsilon } = \left\lceil \operatorname { l o g } _ { 2 } \frac { B _ { 0 } } { \varepsilon } \right\rceil \leq C \left( 1 + \operatorname { l o g } \frac { B _ { 0 } } { \varepsilon } \right) ,
$$

we get

$$
N _ { \varepsilon } = J _ { \varepsilon } L _ { \operatorname * { e p } } \leq C \delta ^ { - 1 } \left( 1 + \operatorname { l o g } \frac { B _ { 0 } } { \varepsilon } \right) .
$$

With $\delta = c _ { \mathrm { l o c } } / d ,$ this becomes

$$
N _ { \varepsilon } \leq C d \left( 1 + \operatorname { l o g } \frac { B _ { 0 } } { \varepsilon } \right) .
$$

Finally,

$$
\delta J _ { \varepsilon } \leq \frac { C } { d } \log \frac { 2 B _ { 0 } } { \varepsilon } ,
$$

after increasing C. This gives

$$
\mathbb { P } \left( Q _ { s + N _ { \varepsilon } } \leq \varepsilon \mid \mathcal { F } _ { s } \right) \geq 1 - C \frac { \operatorname { l o g } ( 2 B _ { 0 } / \varepsilon ) } { d } .
$$

The proof is complete.

**Theorem D.26** (Discrete-time weak-to-strong recovery). Assume Theorem $D . I 7$ holds with event $G _ { T } ^ { \mathrm { w e a k } }$ , stopping time $t _ { \mathrm { e s c } } ,$ , and constants $T _ { \mathrm { e s c } } , c _ { \mathrm { e s c } } , C _ { \eta , \mathrm { e s c } } ,$ such that on $G _ { T } ^ { \mathrm { w e a k } }$

$$
t _ { \operatorname { e s c } } \leq T _ { \operatorname { e s c } } , \qquad \operatorname* { m i n } \{ \rho _ { t _ { \operatorname { e s c } } } , \chi _ { t _ { \operatorname { e s c } } } \} \geq c _ { \operatorname { e s c } } , \qquad \eta _ { t _ { \operatorname { e s c } } } \leq C _ { \eta , \operatorname { e s c } } \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

Assume (A4). After $t _ { \mathrm { e s c } } ,$ switch to the local step size $\begin{array} { r } { \delta _ { \mathrm { l o c } } = \frac { c _ { \mathrm { l o c } } } { d } } \end{array}$ , where $c _ { \mathrm { l o c } } > 0$ is chosen sufficiently small so that the assumptions of Lemma D.19, Proposition $\tilde { D } . 2 I ,$ , and Proposition D.24 hold. Let

$$
Q _ { \mathrm { i n } } : = \frac { r _ { \mathrm { l o c } } ^ { 2 } } { 6 4 } .
$$

Then, for every fixed or polynomially small $\nu _ { \mathrm { i n } } ,$ , there exists an event $E _ { \mathrm { s t r } }$ satisfying

$$
\mathbb { P } ( E _ { \mathrm { s t r } } ) \geq 1 - \mathbb { P } ( G _ { T } ^ { \mathrm { w e a k } ^ { c } } ) - \nu _ { \mathrm { i n } } ,\tag{202}
$$

on which there is a stopping time $t _ { 1 }$ such that

$$
t _ { 1 } \leq t _ { \operatorname * { e s c } } + C _ { \operatorname * { e n t } } \delta _ { \operatorname * { l o c } } ^ { - 1 } \leq T _ { \operatorname * { e s c } } + C _ { \operatorname * { e n t } } \delta _ { \operatorname * { l o c } } ^ { - 1 } ,\tag{203}
$$

and

$$
Q _ { t _ { 1 } } \leq Q _ { \operatorname { i n } } \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 3 2 } .\tag{204}
$$

Moreover, for every $\varepsilon \in ( 0 , Q _ { \mathrm { i n } } ]$ , define

$$
J _ { \varepsilon } : = \left\lceil \operatorname { l o g } _ { 2 } \frac { Q _ { \operatorname { i n } } } { \varepsilon } \right\rceil , \qquad L _ { \operatorname { e p } } : = \left\lceil \frac { C _ { \operatorname { e p } } } { \delta _ { \operatorname { l o c } } } \right\rceil , \qquad N _ { \varepsilon } : = J _ { \varepsilon } L _ { \operatorname { e p } } .
$$

Then

$$
\mathbb { P } \left( Q _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon \right) \geq 1 - \mathbb { P } ( { G _ { T } ^ { \operatorname { w e a k } } } ^ { c } ) - \nu _ { \operatorname { i n } } - C \delta _ { \operatorname { l o c } } J _ { \varepsilon } .\tag{205}
$$

Equivalently, since $\delta _ { \mathrm { l o c } } = c _ { \mathrm { l o c } } / d ,$

$$
\mathbb { P } \left( Q _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon \right) \geq 1 - \mathbb { P } ( G _ { T } ^ { \operatorname { w e a k } ^ { c } } ) - \nu _ { \operatorname { i n } } - C \frac { \operatorname { l o g } ( 2 Q _ { \operatorname { i n } } / \varepsilon ) } { d } .
$$

On the same event,

$$
1 - \rho _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon , \qquad 1 - \chi _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon ,
$$

and hence

$$
\operatorname* { m i n } \{ \rho _ { t _ { 1 } + N _ { \varepsilon } } , \chi _ { t _ { 1 } + N _ { \varepsilon } } \} \geq 1 - \varepsilon .\tag{206}
$$

In particular,

$$
N _ { \varepsilon } \leq C d \left( 1 + \operatorname { l o g } \frac { Q _ { \operatorname { i n } } } { \varepsilon } \right) .
$$

With the weak phase satisfies $T _ { \mathrm { e s c } } = O ( d \log ^ { 2 } d )$ , the total number of SGD samples needed to reach $Q \leq \varepsilon   i s$

$$
O ( d \operatorname { l o g } ^ { 2 } d ) + O \left( d \operatorname { l o g } \frac { 1 } { \varepsilon } \right) .\tag{207}
$$

Proof. Let

$$
t _ { 0 } : = t _ { \mathrm { e s c } } , \qquad \delta : = \delta _ { \mathrm { l o c } } .
$$

Work first on the weak-recovery event $G _ { T } ^ { \mathrm { w e a k } }$ . On this event,

$$
\operatorname* { m i n } \{ \rho _ { t _ { 0 } } , \chi _ { t _ { 0 } } \} \geq c _ { \operatorname { e s c } } , \qquad \eta _ { t _ { 0 } } \leq C _ { \eta , \operatorname { e s c } } \frac { \operatorname { l o g } d } { \sqrt { d } } .
$$

Together with the incoherence bound

$$
\| \theta ^ { * } \| _ { \infty } \leq C _ { * } \sqrt { \frac { \operatorname { l o g } d } { d } } ,
$$

these are exactly the assumptions of Lemma D.19.

Apply Lemma D.19 with $C _ { \mathrm { i n } } \geq C _ { \mathrm { e n t } }$ . Conditionally on $\mathcal { F } _ { t _ { 0 } }$ , there is an event $E _ { \mathrm { i n } }$ such that

$$
\mathbb { P } ( E _ { \operatorname { i n } } \mid \mathcal { F } _ { t _ { 0 } } ) \geq 1 - \nu _ { \operatorname { i n } } .
$$

Hence, by the tower property,

$$
\mathbb { P } ( G _ { T } ^ { \operatorname { w e a k } } \cap E _ { \operatorname { i n } } ) = \mathbb { E } \left[ \mathbf { 1 } _ { G _ { T } ^ { \operatorname { w e a k } } } \mathbb { P } ( E _ { \operatorname { i n } } \mid \mathcal { F } _ { t _ { 0 } } ) \right] \geq ( 1 - \nu _ { \operatorname { i n } } ) \mathbb { P } ( G _ { T } ^ { \operatorname { w e a k } } ) .
$$

Therefore

$$
\mathbb { P } ( G _ { T } ^ { \mathrm { w e a k } } \cap E _ { \mathrm { i n } } ) \geq 1 - \mathbb { P } ( G _ { T } ^ { \mathrm { w e a k } ^ { c } } ) - \nu _ { \mathrm { i n } } .
$$

On $G _ { T } ^ { \mathrm { w e a k } } \cap E _ { \mathrm { i n } }$ , Proposition D.21 gives a time

$$
t _ { 1 } \leq t _ { \operatorname { e s c } } + C _ { \operatorname { e n t } } \delta ^ { - 1 }
$$

such that

$$
\rho _ { t _ { 1 } } \geq \operatorname { c o s } ( r _ { \operatorname { l o c } } / 8 ) , \qquad \chi _ { t _ { 1 } } \geq \operatorname { c o s } ( r _ { \operatorname { l o c } } / 8 ) ,
$$

and consequently

$$
Q _ { t _ { 1 } } \leq \frac { r _ { \mathrm { l o c } } ^ { 2 } } { 6 4 } = Q _ { \mathrm { i n } } .
$$

Choosing $t _ { 1 }$ as the stopping time constructed in Proposition D.21, this proves the first part. Since $t _ { \mathrm { e s c } } \leq T _ { \mathrm { e s c } }$ on $G _ { T } ^ { \mathrm { w e a k } }$ , we also have

$$
\begin{array} { r } { t _ { 1 } \leq T _ { \mathrm { e s c } } + C _ { \mathrm { e n t } } \delta ^ { - 1 } . } \end{array}
$$

Set

$$
E _ { \mathrm { s t r } } ^ { ( 0 ) } : = G _ { T } ^ { \mathrm { w e a k } } \cap E _ { \mathrm { i n } } .
$$

Then

$$
\mathbb { P } ( E _ { \mathrm { s t r } } ^ { ( 0 ) } ) \geq 1 - \mathbb { P } ( G _ { T } ^ { \mathrm { w e a k } ^ { c } } ) - \nu _ { \mathrm { i n } } .
$$

Now fix $\varepsilon \in ( 0 , Q _ { \mathrm { i n } } ]$ . On $E _ { \mathrm { s t r } } ^ { ( 0 ) }$ , we may apply Proposition D.25 conditionally on $\mathcal { F } _ { t _ { 1 } }$ , with

$$
s = t _ { 1 } , \qquad B _ { 0 } = Q _ { \mathrm { i n } } .
$$

Indeed,

$$
Q _ { t _ { 1 } } \leq Q _ { \operatorname { i n } } \leq \frac { r _ { \operatorname { l o c } } ^ { 2 } } { 3 2 } .
$$

Thus, conditionally on $\mathcal { F } _ { t _ { 1 } }$ ,

$$
\mathbb { P } \left( Q _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon \mid \mathcal { F } _ { t _ { 1 } } \right) \geq 1 - C \delta J _ { \varepsilon } .
$$

Using the tower property again,

$$
\mathbb { P } \left( E _ { \operatorname { s t r } } ^ { ( 0 ) } \cap \{ Q _ { t _ { 1 } + N _ { \varepsilon } } > \varepsilon \} \right) \leq C \delta J _ { \varepsilon } .
$$

Therefore

$$
\mathbb { P } \left( Q _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon \right) \geq \mathbb { P } ( E _ { \operatorname { s t r } } ^ { ( 0 ) } ) - C \delta J _ { \varepsilon } .
$$

Combining this with the lower bound on $\mathbb { P } ( E _ { \mathrm { s t r } } ^ { ( 0 ) } )$ gives

$$
\mathbb { P } \left( Q _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon \right) \geq 1 - \mathbb { P } ( G _ { T } ^ { \operatorname { w e a k } ^ { c } } ) - \nu _ { \operatorname { i n } } - C \delta J _ { \varepsilon } .
$$

Since

$$
\delta = \frac { c _ { \mathrm { l o c } } } { d }
$$

and

$$
J _ { \varepsilon } = \left\lceil \log _ { 2 } \frac { Q _ { \mathrm { i n } } } { \varepsilon } \right\rceil \leq C \log \frac { 2 Q _ { \mathrm { i n } } } { \varepsilon } ,
$$

we obtain

$$
C \delta J _ { \varepsilon } \leq C \frac { \operatorname { l o g } ( 2 Q _ { \operatorname { i n } } / \varepsilon ) } { d } .
$$

It remains to convert the $Q _ { 1 }$ -bound into the overlap bound. If

$$
Q _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon ,
$$

then

$$
\operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t _ { 1 } + N _ { \varepsilon } } , \theta ^ { * } ) ^ { 2 } + \operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t _ { 1 } + N _ { \varepsilon } } , \beta ^ { * } ) ^ { 2 } = 2 Q _ { t _ { 1 } + N _ { \varepsilon } } \leq 2 \varepsilon .
$$

In particular,

$$
\begin{aligned} { \operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t _ { 1 } + N _ { \varepsilon } } , \theta ^ { * } ) ^ { 2 } \leq 2 \varepsilon , \qquad \operatorname { d i s t } _ { \mathbb { S } } ( \beta _ { t _ { 1 } + N _ { \varepsilon } } , \beta ^ { * } ) ^ { 2 } \leq 2 \varepsilon . } \\ \end{aligned}
$$

Using $1 - \cos x \leq x ^ { 2 } / 2 ,$ , we get

$$
\begin{aligned} { 1 - \chi _ { t _ { 1 } + N _ { \varepsilon } } = 1 - \operatorname { c o s } ( \operatorname { d i s t } _ { \mathbb { S } } ( \theta _ { t _ { 1 } + N _ { \varepsilon } } , \theta ^ { * } ) ) \leq \varepsilon , } \\ \end{aligned}
$$

and similarly

$$
1 - \rho _ { t _ { 1 } + N _ { \varepsilon } } \leq \varepsilon .
$$

Thus

$$
\operatorname* { m i n } \{ \rho _ { t _ { 1 } + N _ { \varepsilon } } , \chi _ { t _ { 1 } + N _ { \varepsilon } } \} \geq 1 - \varepsilon .
$$

Finally, Proposition D.25 gives

$$
N _ { \varepsilon } = J _ { \varepsilon } L _ { \mathrm { e p } } \leq C d \left( 1 + \log \frac { Q _ { \mathrm { i n } } } { \varepsilon } \right) .
$$

Since

$$
t _ { 1 } \leq t _ { \operatorname * { e s c } } + C _ { \operatorname * { e n t } } \delta ^ { - 1 } = t _ { \operatorname * { e s c } } + O ( d ) ,
$$

the total number of samples after initialization is bounded by

$$
t _ { \mathrm { e s c } } + O ( d ) + O \left( d \log \frac { Q _ { \mathrm { i n } } } { \varepsilon } \right) .
$$

Because $Q _ { \mathrm { i n } } = r _ { \mathrm { l o c } } ^ { 2 } / 6 4$ is a fixed constant independent of $d ,$ this is

$$
t _ { \mathrm { e s c } } + O \left( d \log \frac { 1 } { \varepsilon } \right) .
$$

If $T _ { \mathrm { e s c } } = O ( d \log ^ { 2 } d )$ , then on $G _ { T } ^ { \mathrm { w e a k } }$

$$
t _ { 1 } + N _ { \varepsilon } \leq O ( d \operatorname { l o g } ^ { 2 } d ) + O \left( d \operatorname { l o g } \frac { 1 } { \varepsilon } \right) .
$$

The proof is complete.

## E Auxiliary Lemmas

## E.1 Stein Bounds

Here, we present the comparison bounds between the Riemannian Hessian of the true loss and that of the Gaussian model via a Stein-type approximation, for θ-Hessian and β-Hessian respectively. They are used in the Lemma C.12. We prove our results based on this theorem from [8]:

**Theorem E.1** (Stein coupling for product measures [8, Thm. D.1]). Let $X = ( X _ { 1 } , \ldots , X _ { d } )$ b e a random vector with independent coordinates such that $\mathbb { E } [ X ] = 0 ,   \mathbb { E } [ X X ^ { \top } ] = \dot { I } _ { d }$ , and $\mathbb { E } | X _ { i } | ^ { 3 } =$ $\tau _ { i } ^ { 3 } < \infty .$ . Let $G \sim \mathcal { N } ( 0 , I _ { d } )$ be standard Gaussian. $I f h : \mathbb { R } ^ { d } \rightarrow$ R is three-times differentiable, then

$$
\big | \mathbb { E } [ h ( X ) ] - \mathbb { E } [ h ( G ) ] \big | \; \leq \; \frac { 5 } { 6 } \sum _ { i = 1 } ^ { d } \tau _ { i } ^ { 3 } \left\| \partial _ { x _ { i } } ^ { 3 } h \right\| _ { \infty } \bigr . .\tag{208}
$$

## Stein Bound for θ-Hessian

**Corollary E.2** (Block Stein coupling with moment remainder). Let $( X _ { i } , X _ { i } ^ { * } ) _ { i = 1 } ^ { d }$ 1 be independent $\mathbb { R } ^ { 2 } \text {-} v a l u e \tilde { d }$ random vectors with

$$
\mathbb { E } [ X _ { i } ] = \mathbb { E } [ X _ { i } ^ { * } ] = 0 , \qquad \mathbb { E } [ X _ { i } ^ { 2 } ] = \mathbb { E } [ ( X _ { i } ^ { * } ) ^ { 2 } ] = 1 , \qquad \mathbb { E } [ X _ { i } X _ { i } ^ { * } ] = m ,
$$

and $\tau : = \operatorname { m a x } _ { i } ( \mathbb { E } | X _ { i } | ^ { 5 } + \mathbb { E } | X _ { i } ^ { * } | ^ { 5 } ) < \infty .$ . Let $( G _ { i } , G _ { i } ^ { * } ) _ { i = 1 } ^ { d }$ be iid $\mathcal { N } ( 0 , \Sigma _ { m } )$ with $\Sigma _ { m } = { \textstyle \binom { 1 m } { m 1 } }$ . If $h : \mathbb { R } ^ { d } \times \mathbb { R } ^ { d } \rightarrow \mathbb { R }$ is three-times differentiable in each block $( x _ { i } , x _ { i } ^ { * } )$ , then

$$
\big | \mathbb { E } [ h ( X , X ^ { * } ) ] - \mathbb { E } [ h ( G , G ^ { * } ) ] \big | \leq C ( \tau ) \sum _ { i = 1 } ^ { d } \sum _ { \stackrel { a , b \geq 0 } { a + b = 3 } } \operatorname* { s u p } _ { j \leq d } \mathbb { E } \bigg [ \Big | \frac { \partial ^ { a + b } h } { \partial x _ { i } ^ { a } \: \partial ( x _ { i } ^ { * } ) ^ { b } } ( W ^ { ( j ) } , W ^ { * ( j ) } ) \Big | \bigg ] ,\tag{209}
$$

where $( W ^ { ( j ) } , W ^ { * ( j ) } )$ is the hybrid that agrees with $( G , G ^ { * } )$ on blocks $1 , \ldots , j$ and with $( X , X ^ { * } )$ on blocks $j { + } 1 , \ldots , d .$

Proof. We have $\left( W ^ { ( 0 ) } , W ^ { * ( 0 ) } \right) = \left( X , X ^ { * } \right)$ and $( W ^ { ( d ) } , W ^ { * ( d ) } ) = ( G , G ^ { * } )$ , so

$$
\mathbb { E } [ h ( X , X ^ { * } ) ] - \mathbb { E } [ h ( G , G ^ { * } ) ] = \sum _ { j = 1 } ^ { d } \Bigl ( \mathbb { E } \bigl [ h ( W ^ { ( j - 1 ) } , W ^ { * ( j - 1 ) } ) \bigr ] - \mathbb { E } \bigl [ h ( W ^ { ( j ) } , W ^ { * ( j ) } ) \bigr ] \Bigr ) .\tag{210}
$$

Each summand differs only in block $j .$ With all other blocks frozen, define $\varphi _ { j } ( s , t ) : =$ $h \big ( W ^ { ( j ) } \big | _ { ( s , t ) \operatorname { i n } \operatorname { b l o c k } j } \big )$ , so the j-th summand equals $\mathbb { E } [ \varphi _ { j } ( X _ { j } , X _ { j } ^ { * } ) - \varphi _ { j } ( G _ { j } , G _ { j } ^ { * } ) ]$ . Taylor-expand $\varphi _ { j }$ around (0, 0) to second order with integral remainder:

$$
\varphi _ { j } ( s , t ) = \sum _ { \displaystyle \stackrel { a , b \geq 0 } { a + b \leq 2 } } \frac { 1 } { a ! \: b ! } \frac { \partial ^ { a + b } \varphi _ { j } } { \partial s ^ { a } \partial t ^ { b } } \bigg | _ { ( 0 , 0 ) } s ^ { a } t ^ { b } \; + \; R _ { j } ( s , t ) ,
$$

where the integral form of the remainder gives

$$
| R _ { j } ( s , t ) | \leq C _ { 0 } \left( | s | + | t | \right) ^ { 3 } \sum _ { \stackrel { a , b \geq 0 } { a + b = 3 } } \operatorname* { s u p } _ { | \xi | \leq | s | , \; | \zeta | \leq | t | } \Big | \frac { \partial ^ { a + b } \varphi _ { j } } { \partial s ^ { a } \partial t ^ { b } } ( \xi , \zeta ) \Big | .
$$

Taking $\mathbb { E } [ \varphi _ { j } ( X _ { j } , X _ { j } ^ { * } ) ] - \mathbb { E } [ \varphi _ { j } ( G _ { j } , G _ { j } ^ { * } ) ]$ : the zeroth-order terms cancel trivially; the first-order terms cancel since $\mathbb { E } [ X _ { j } ] \stackrel { \cdot } { = } \mathbb { E } [ G _ { j } ] = 0$ and $\tilde { \mathbb { E } } [ X _ { j } ^ { * } ] = \mathbb { E } [ G _ { j } ^ { * } ] = 0 ;$ the second-order terms cancel since

$$
\mathbb { E } [ X _ { j } ^ { 2 } ] = \mathbb { E } [ G _ { j } ^ { 2 } ] = 1 , \quad \mathbb { E } [ ( X _ { j } ^ { * } ) ^ { 2 } ] = \mathbb { E } [ ( G _ { j } ^ { * } ) ^ { 2 } ] = 1 , \quad \mathbb { E } [ X _ { j } X _ { j } ^ { * } ] = \mathbb { E } [ G _ { j } G _ { j } ^ { * } ] = m .
$$

Hence only the remainder contributes:

$$
\big | \mathbb { E } \big [ \varphi _ { j } ( X _ { j } , X _ { j } ^ { * } ) - \varphi _ { j } ( G _ { j } , G _ { j } ^ { * } ) \big ] \big | \leq C _ { 0 } \big ( \mathbb { E } ( | X _ { j } | { + } | X _ { j } ^ { * } | ) ^ { 3 } + \mathbb { E } ( | G _ { j } | { + } | G _ { j } ^ { * } | ) ^ { 3 } \big ) \sum _ { \stackrel { a , b \geq 0 } { a + b = 3 } } \mathbb { E } \Big [ \Big | \frac { \partial ^ { a + b } \varphi _ { j } } { \partial s ^ { a } \partial t ^ { b } } \Big | \Big ] ,
$$

where the moment prefactors are bounded by $C ^ { \prime } ( \tau )$ , and the expectations of the third-order partials use Hölder to separate the $( s , t )$ -dependence from the frozen blocks. Summing over j and noting $\partial ^ { a + b } \varphi _ { j } / \partial s ^ { a } \partial t ^ { b } \stackrel { \centerdot } { = } \partial ^ { a + b } h / \partial x _ { j } ^ { a } \partial ( x _ { j } ^ { * } ) ^ { b }$ evaluated at the hybrid yields (209). □

**Corollary E.3** (Stein estimate for a weighted quadratic statistic). Let $X _ { 1 } , \ldots , X _ { d }$ be independent, centered, unit-variance random variables with sup ${ } _ { i } \operatorname { \mathbb { E } } \lvert X _ { i } \rvert ^ { 8 } \; \stackrel { \cdot } { < } \; \infty ,$ , and let $\dot { \Gamma } \: \sim \: N ( 0 , \dot { I } _ { d } )$ . Let $a , u \in \mathbb { R } ^ { d } \; \mathit { s a t i s f y } \; \| a \| _ { 2 } = \| u \| _ { 2 } = 1 . \; \mathit { I f } \; F \in C ^ { 3 } ( \mathbb { R } ) \; \mathit { a n d } \; \| F ^ { ( k ) } \| _ { \infty } < \infty \; \mathit { f o r } \; 1 \leq k \leq 3 .$ then

$$
\left| \mathbb { E } \left[ F ( a \cdot X ) ( u \cdot X ) ^ { 2 } \right] - \mathbb { E } \left[ F ( a \cdot \Gamma ) ( u \cdot \Gamma ) ^ { 2 } \right] \right| \leq C _ { F } \left( \sum _ { i = 1 } ^ { d } | a _ { i } | u _ { i } ^ { 2 } + \sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } | u _ { i } | + \sum _ { i = 1 } ^ { d } | a _ { i } | ^ { 3 } \right) ,
$$

where $C _ { F }$ depends only on $F$ and the law of $X _ { 1 } ,$ , but not on $d , a , u .$ In particular,

$$
\left| \mathbb { E } \left[ F ( a \cdot X ) ( u \cdot X ) ^ { 2 } \right] - \mathbb { E } \left[ F ( a \cdot \Gamma ) ( u \cdot \Gamma ) ^ { 2 } \right] \right| \leq C _ { F } \| a \| _ { \infty } .
$$

Proof. Apply the scalar-block moment version of the Lindeberg–Stein comparison, as in Corollary E.2, to

$$
h ( x ) : = F ( a \cdot x ) ( u \cdot x ) ^ { 2 } .
$$

For each coordinate i,

$$
\partial _ { i } ^ { 3 } h ( x ) = a _ { i } ^ { 3 } F ^ { ( 3 ) } ( a \cdot x ) ( u \cdot x ) ^ { 2 } + 6 a _ { i } ^ { 2 } u _ { i } F ^ { \prime \prime } ( a \cdot x ) ( u \cdot x ) + 6 a _ { i } u _ { i } ^ { 2 } F ^ { \prime } ( a \cdot x ) .
$$

At every hybrid vector appearing in the Lindeberg interpolation,

$$
\mathbb { E } | u \cdot W | ^ { 2 } \leq C \| u \| _ { 2 } ^ { 2 } = C , \qquad \mathbb { E } | u \cdot W | \leq C ,
$$

because the coordinates have uniformly bounded second moments. Hence

$$
\mathbb { E } | \partial _ { i } ^ { 3 } h ( W ) | \leq C _ { F } \left( | a _ { i } | ^ { 3 } + a _ { i } ^ { 2 } | u _ { i } | + | a _ { i } | u _ { i } ^ { 2 } \right) .
$$

Summing over i gives the first estimate.

For the final bound, use $\| a \| _ { 2 } = \| u \| _ { 2 } = 1$

$$
\sum _ { i } | a _ { i } | u _ { i } ^ { 2 } \leq \| a \| _ { \infty } , \qquad \sum _ { i } a _ { i } ^ { 2 } | u _ { i } | \leq \left( \sum _ { i } a _ { i } ^ { 4 } \right) ^ { 1 / 2 } \| u \| _ { 2 } \leq \| a \| _ { \infty } ,
$$

and

$$
\sum _ { i } | a _ { i } | ^ { 3 } \leq \| a \| _ { \infty } \sum _ { i } a _ { i } ^ { 2 } = \| a \| _ { \infty } .
$$

This proves the claim.

**Lemma E.4** (Teacher-level θ-Hessian comparison). Let

$$
A _ { \psi } : = \mathbb { E } [ \psi ^ { \prime } ( G ) ^ { 2 } ] , \qquad G \sim N ( 0 , 1 ) .
$$

Assume $\mathbb { E } [ \phi ( G ) ] = 0 ,   \mathbb { E } [ \phi ( G ) ^ { 2 } ] = 1 ,   \mathbb { E } | \phi ( G ) | ^ { 8 } < \infty ,$ and $\psi \in C ^ { 4 } ( \mathbb { R } )$ with bounded derivatives up to order 4. Then there exists $C _ { \theta } > 0 ,$ , independent $o f d ,$ such that for every $u \in T _ { \theta ^ { * } } \mathbb { S } ^ { d - 1 }$ ,

$$
\left| \operatorname { H e s s } _ { \mathbb { S } , \theta } L ( y ^ { * } ) [ u , u ] - 2 A _ { \psi } \| u \| ^ { 2 } \right| \leq C _ { \theta } \| \theta ^ { * } \| _ { \infty } \| u \| ^ { 2 } .
$$

Equivalently,

$$
\begin{aligned} { \left| \operatorname { H e s s } _ { \mathbb { S } , \theta } L ( y ^ { * } ) [ u , u ] - \operatorname { H e s s } _ { \mathbb { S } , \theta } L _ { G } ( y ^ { * } ) [ u , u ] \right| \leq C _ { \theta } \| \theta ^ { * } \| _ { \infty } \| u \| ^ { 2 } . } \\ \end{aligned}
$$

Proof. By quadratic scaling, it is enough to prove the result for $\| u \| = 1$ . Set

$$
a : = \theta ^ { * } , \qquad X _ { i } : = \phi ( G _ { i } ) , \qquad S : = a \cdot X = \sum _ { i = 1 } ^ { d } a _ { i } X _ { i } , \qquad A _ { u } : = u \cdot X = \sum _ { i = 1 } ^ { d } u _ { i } X _ { i } ,
$$

where $G _ { i } \stackrel { \mathrm { i i d } } { \sim } N ( 0 , 1 )$ . Also define

$$
F : = \psi ^ { \prime 2 } .
$$

Since $u \in T _ { \theta ^ { * } } \mathbb { S } ^ { d - 1 }$ , we have $\boldsymbol { a } \cdot \boldsymbol { u } = 0$

At the teacher, the residual vanishes pointwise. Therefore, along a spherical geodesic in the θ-variable with initial velocity $u ,$

$$
\operatorname { H e s s } _ { \mathbb { S } , \theta } L ( y ^ { * } ) [ u , u ] = 2 \mathbb { E } \left[ F ( S ) A _ { u } ^ { 2 } \right] .
$$

Let $\Gamma \sim N ( 0 , I _ { d } )$ . By Corollary E.3,

$$
\left| \mathbb { E } \left[ F ( a \cdot X ) ( u \cdot X ) ^ { 2 } \right] - \mathbb { E } \left[ F ( a \cdot \Gamma ) ( u \cdot \Gamma ) ^ { 2 } \right] \right| \leq C _ { F } \| a \| _ { \infty } = C _ { F } \| \theta ^ { * } \| _ { \infty } .
$$

Since $\boldsymbol { a } \cdot \boldsymbol { u } = 0$ and $\| a \| = \| u \| = 1$ , the Gaussian random variables $a \cdot \Gamma$ and $u \cdot \Gamma$ are independent standard normals. Hence

$$
\mathbb { E } \left[ F ( a \cdot \Gamma ) ( u \cdot \Gamma ) ^ { 2 } \right] = \mathbb { E } [ F ( G ) ] \mathbb { E } [ G ^ { 2 } ] = A _ { \psi } .
$$

Thus

$$
\left| \operatorname { H e s s } _ { \mathbb { S } , \theta } L ( y ^ { * } ) [ u , u ] - 2 A _ { \psi } \right| \leq C _ { \theta } \| \theta ^ { * } \| _ { \infty }
$$

for every unit $u \in T _ { \theta ^ { * } } \mathbb { S } ^ { d - 1 }$ . Homogeneity gives the claim for arbitrary u.

Finally, the Gaussian teacher Hessian satisfies

$$
\operatorname { H e s s } _ { \mathbb { S } , \theta } L _ { G } ( y ^ { * } ) [ u , u ] = 2 A _ { \psi } \| u \| ^ { 2 } ,
$$

because in the Gaussian model the same computation gives $2 \mathbb { E } [ F ( a \cdot \Gamma ) ( u \cdot \Gamma ) ^ { 2 } ]$ , and $a \cdot \Gamma$ is independent of $u \cdot \Gamma$ . This proves the comparison with $L _ { G }$ □

**Stein Bound for** β**-Hessian** To give a Stein bound for β-Hessian, we start by deriving this corollary from Theorem E.1.

**Corollary E.5** (One-dimensional linear statistic). Assume the setting of Theorem E.1. Let $a \in \mathbb { R } ^ { d }$ and $f \in \mathring { C } ^ { 3 } ( \mathbb { R } )$ with $\| f ^ { ( 3 ) } \| _ { \infty } < \infty .$ . Define $h ( x ) : = f ( \langle a , x \rangle )$ . Then

$$
\big | \mathbb { E } [ f ( \langle a , X \rangle ) ] - \mathbb { E } [ f ( \langle a , G \rangle ) ] \big | \; \leq \; \frac { 5 } { 6 } \| f ^ { ( 3 ) } \| _ { \infty } \sum _ { i = 1 } ^ { d } \tau _ { i } ^ { 3 } | a _ { i } | ^ { 3 } .
$$

In particular, $\mathit { i f } \operatorname { s u p } _ { i } \tau _ { i } \leq \tau$ and $\| a \| _ { 2 } = 1 ,$ , then

$$
\big | \mathbb { E } [ f ( \langle a , X \rangle ) ] - \mathbb { E } [ f ( \langle a , G \rangle ) ] \big | \; \leq \; C ( \tau , f ) \left\| a \right\| _ { \infty } ,\tag{211}
$$

since $\textstyle \sum _ { i } | a _ { i } | ^ { 3 } \leq \| a \| _ { \infty } \sum _ { i } a _ { i } ^ { 2 } = \| a \| _ { \infty }$

Proof. Define $h ( x ) : = f ( \langle a , x \rangle )$ . By the chain rule, all partial derivatives act only through $\langle a , x \rangle$

$$
\frac { \partial ^ { 3 } h } { \partial x _ { i } ^ { 3 } } ( x ) = a _ { i } ^ { 3 } f ^ { \prime \prime \prime } ( \langle a , x \rangle ) .
$$

Therefore

$$
\left\| \frac { \partial ^ { 3 } h } { \partial x _ { i } ^ { 3 } } \right\| _ { \infty } = | a _ { i } | ^ { 3 } \| f ^ { ( 3 ) } \| _ { \infty } .
$$

Applying Theorem E.1 directly gives

$$
\big | \mathbb { E } [ f ( \langle a , X \rangle ) ] - \mathbb { E } [ f ( \langle a , G \rangle ) ] \big | \leq \frac { 5 } { 6 } \sum _ { i = 1 } ^ { d } \tau _ { i } ^ { 3 } \left\| \partial _ { x _ { i } } ^ { 3 } h \right\| _ { \infty } = \frac { 5 } { 6 } \| f ^ { ( 3 ) } \| _ { \infty } \sum _ { i = 1 } ^ { d } \tau _ { i } ^ { 3 } | a _ { i } | ^ { 3 } .
$$

If su $\operatorname { p } _ { i } \tau _ { i } \leq \tau$ and $\| a \| _ { 2 } = 1$ , then

$$
\sum _ { i = 1 } ^ { d } \tau _ { i } ^ { 3 } | a _ { i } | ^ { 3 } \leq \tau ^ { 3 } \sum _ { i = 1 } ^ { d } | a _ { i } | ^ { 3 } \leq \tau ^ { 3 } \| a \| _ { \infty } \sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } = \tau ^ { 3 } \| a \| _ { \infty } ,
$$

giving $\begin{array} { r } { C ( \tau , f ) = \frac { 5 } { 6 } \tau ^ { 3 } | f ^ { ( 3 ) } | _ { \infty } } \end{array}$ , so we obtained (211).

**Lemma E.6** (Teacher-level β-Hessian comparison). Let

$$
A _ { \psi } : = \mathbb { E } [ \psi ^ { \prime } ( G ) ^ { 2 } ] , \qquad B _ { \phi } : = \mathbb { E } [ \overline { { \phi ^ { \prime } ( G ) ^ { 2 } } } ] = \kappa ^ { \prime } ( 1 ) , \qquad G \sim N ( 0 , 1 ) .
$$

Assume (A3). Then there exists a constant $C _ { \beta } > 0 ,$ independent of d, such that for every $v \in T _ { \beta ^ { * } } \mathbb { S } ^ { d - 1 }$

$$
\left| H _ { L , \beta \beta } ( y ^ { * } ) [ v , v ] - 2 A _ { \psi } B _ { \phi } \| v \| ^ { 2 } \right| \leq C _ { \beta } \| \theta ^ { * } \| _ { \infty } \| v \| ^ { 2 } .
$$

Equivalently,

$$
\begin{aligned} { \left| H _ { L , \beta \beta } ( y ^ { * } ) [ v , v ] - H _ { L _ { G } , \beta \beta } ( y ^ { * } ) [ v , v ] \right| \leq C _ { \beta } \| \theta ^ { * } \| _ { \infty } \| v \| ^ { 2 } . } \\ \end{aligned}
$$

Proof. By quadratic scaling, it is enough to consider $\| v \| = 1 .$ . Set

$$
a _ { i } : = \theta _ { i } ^ { * } , \qquad X _ { i } : = \phi ( G _ { i } ) , \qquad q _ { i } : = \phi ^ { \prime } ( G _ { i } ) ^ { 2 } , \qquad S : = \sum _ { i = 1 } ^ { d } a _ { i } X _ { i } , \qquad S _ { - i } : = S - a _ { i } X _ { i } ,
$$

and define

$$
F ( s ) : = \psi ^ { \prime } ( s ) ^ { 2 } .
$$

By Lemma C.11,

$$
\frac { 1 } { 2 } H _ { L , \beta \beta } ( y ^ { * } ) [ v , v ] = \sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } \mathbb { E } [ F ( S ) q _ { i } ] .
$$

We first decouple the i-th coordinate. Since $S _ { - i }$ is independent of $( X _ { i } , q _ { i } )$

$$
\mathbb { E } [ F ( S _ { - i } ) q _ { i } ] = \mathbb { E } [ F ( S _ { - i } ) ] \mathbb { E } [ q _ { i } ] = B _ { \phi } \mathop { \mathbb { E } } [ F ( S _ { - i } ) ] .
$$

Moreover, by the boundedness of $F ^ { \prime }$ and the moment assumption,

$$
\begin{aligned} { \left| \mathbb { E } [ F ( S ) q _ { i } ] - \mathbb { E } [ F ( S _ { - i } ) q _ { i } ] \right| \leq \| F ^ { \prime } \| _ { \infty } | a _ { i } | \mathbb { E } [ | X _ { i } | q _ { i } ] \leq C | a _ { i } | . } \\ \end{aligned}
$$

Multiplying by $a _ { i } ^ { 2 }$ and summing gives

$$
\sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } \mathbb { E } [ F ( S ) q _ { i } ] = B _ { \phi } \sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } \mathbb { E } [ F ( S _ { - i } ) ] + O \left( \sum _ { i = 1 } ^ { d } | a _ { i } | ^ { 3 } \right) .
$$

Since $\textstyle \sum _ { i } a _ { i } ^ { 2 } = 1$ and

$$
\begin{aligned} { \left| \mathbb { E } [ F ( S ) ] - \mathbb { E } [ F ( S _ { - i } ) ] \right| \leq \| F ^ { \prime } \| _ { \infty } | a _ { i } | \mathbb { E } | X _ { i } | , } \\ \end{aligned}
$$

we also have

$$
\sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } \mathbb { E } [ F ( S _ { - i } ) ] = \mathbb { E } [ F ( S ) ] + O \left( \sum _ { i = 1 } ^ { d } | a _ { i } | ^ { 3 } \right) .
$$

Therefore,

$$
\sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } \mathbb { E } [ F ( S ) q _ { i } ] = B _ { \phi } \mathop { \mathbb { E } } [ F ( S ) ] + O \left( \sum _ { i = 1 } ^ { d } | a _ { i } | ^ { 3 } \right) .
$$

Now apply the one-dimensional Stein comparison in Corollary E.5 with

$$
X _ { i } : = \phi ( G _ { i } ) , \qquad a _ { i } : = \theta _ { i } ^ { * } , \qquad f : = F = \psi ^ { \prime 2 } .
$$

By the assumptions on ϕ,

$$
\mathbb { E } [ X _ { i } ] = 0 , \qquad \mathbb { E } [ X _ { i } ^ { 2 } ] = 1 , \qquad \tau _ { \phi } ^ { 3 } : = \mathbb { E } | X _ { i } | ^ { 3 } < \infty ,
$$

and by the regularity assumptions on ψ, $F   \in   C ^ { 3 } ( \mathbb { R } )$ with $\| F ^ { ( 3 ) } \| _ { \infty }   <   \infty$ . Moreover $\| a \| _ { 2 }   =$ $\| \theta ^ { * } \| _ { 2 } \stackrel { \centerdot } { = } 1 . \; \widetilde { \operatorname { L e t } \Gamma } = \dot { ( } \Gamma _ { 1 } , \ldots , \Gamma _ { d } ) \sim N ( 0 , I _ { d } )$ . Then $\langle \dot { a } , \Gamma \rangle \sim \ddot { N } ( 0 , \ddot { 1 } )$ . Hence Corollary E.5 gives

$$
\left| \mathbb { E } F \left( \sum _ { i = 1 } ^ { d } a _ { i } X _ { i } \right) - \mathbb { E } F \left( \langle a , \Gamma \rangle \right) \right| \leq \frac { 5 } { 6 } \| F ^ { ( 3 ) } \| _ { \infty } \sum _ { i = 1 } ^ { d } \tau _ { \phi } ^ { 3 } | a _ { i } | ^ { 3 } .
$$

Since $\langle a , \Gamma \rangle \sim G \sim N ( 0 , 1 )$ , this becomes

$$
| \mathbb { E } [ F ( S ) ] - \mathbb { E } [ F ( G ) ] | \leq C _ { F } \sum _ { i = 1 } ^ { d } | a _ { i } | ^ { 3 } ,
$$

where $\begin{array} { r } { C _ { F } : = \frac { 5 } { 6 } \tau _ { \phi } ^ { 3 } \| F ^ { ( 3 ) } \| _ { \infty } } \end{array}$ . Finally,

$$
\sum _ { i = 1 } ^ { d } | a _ { i } | ^ { 3 } \leq \| a \| _ { \infty } \sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } = \| \theta ^ { * } \| _ { \infty } .
$$

Therefore

$$
\begin{aligned} { | \mathbb { E } [ F ( S ) ] - \mathbb { E } [ F ( G ) ] | \leq C _ { F } \| \theta ^ { * } \| _ { \infty } . } \\ \end{aligned}
$$

Combining this with the preceding leave-one-out estimate yields

$$
\sum _ { i = 1 } ^ { d } a _ { i } ^ { 2 } \mathbb { E } [ F ( S ) q _ { i } ] = B _ { \phi } \mathop { \mathbb { E } } [ F ( G ) ] + O ( \| \theta ^ { * } \| _ { \infty } ) = B _ { \phi } A _ { \psi } + O ( \| \theta ^ { * } \| _ { \infty } ) .
$$

Multiplying by $2 \| v \| ^ { 2 }$ proves the true ββ-block estimate.

For the Gaussian loss, since we have (61) in Lemma C.10,

$$
L _ { G } ( \theta , \beta ) = 2 \sum _ { k \geq 1 } \alpha _ { k } ^ { 2 } \left( 1 - ( \kappa ( \rho ) \chi ) ^ { k } \right)
$$

, gives, at $y ^ { * }$ ,

$$
H _ { L _ { G } , \beta \beta } ( y ^ { * } ) [ v , v ] = 2 \kappa ^ { \prime } ( 1 ) \left( \sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } \right) \| v \| ^ { 2 } .
$$

But

$$
\sum _ { k \geq 1 } k \alpha _ { k } ^ { 2 } = \mathbb { E } [ \psi ^ { \prime } ( G ) ^ { 2 } ] = A _ { \psi } , \qquad \kappa ^ { \prime } ( 1 ) = B _ { \phi } .
$$

Thus

$$
H _ { L _ { G } , \beta \beta } ( y ^ { * } ) [ v , v ] = 2 A _ { \psi } B _ { \phi } \| v \| ^ { 2 } ,
$$

and the comparison follows.

□

## E.2 Gradient Bounds

In the lemma below, we provide bounds for gradients $g ^ { ( \theta ) } , g ^ { ( \beta ) }$ to help us to control the evolution of $Z _ { t }$ and $\eta _ { t }$ in weak recovery, and that of $Q _ { t }$ in strong recovery.

**Lemma E.7** (Technical gradient bounds for blockwise spherical SGD). Assume $( A 3 ) .$ . Then there exists a constant $K < \infty ,$ depending only on $L _ { \phi } , L _ { \psi } , \phi ( 0 )$ , such that if we draw a fresh sample $x _ { t }$ then with

$$
g ^ { ( \beta ) } ( \beta , \theta ; x _ { t } ) : = \nabla _ { \beta } ^ { \mathcal { S } } \ell ( \beta , \theta ; x _ { t } ) , \qquad g ^ { ( \theta ) } ( \beta , \theta ; x _ { t } ) : = \nabla _ { \theta } ^ { \mathcal { S } } \ell ( \beta , \theta ; x _ { t } ) ,
$$

we have the moment bounds

$$
\begin{aligned} { \operatorname* { s u p } _ { \beta , \theta } \; } & { { } \mathbb { E } \big [ \| g ^ { ( \beta ) } ( \beta , \theta ; x _ { t } ) \| ^ { 2 } \big ] \leq K d , } \\ { \operatorname* { s u p } _ { \beta , \theta } \; } & { { } \mathbb { E } \big [ \| g ^ { ( \theta ) } ( \beta , \theta ; x _ { t } ) \| ^ { 2 } \big ] \leq K d , } \\ { \operatorname* { s u p } _ { \beta , \theta } \; } & { { } \mathbb { E } \big [ \| g ^ { ( \beta ) } ( \beta , \theta ; x _ { t } ) \| ^ { 4 } \big ] \leq K d ^ { 2 } , } \\ { \operatorname* { s u p } _ { \beta , \theta } \; } & { { } \mathbb { E } \big [ \| g ^ { ( \theta ) } ( \beta , \theta ; x _ { t } ) \| ^ { 4 } \big ] \leq K d ^ { 2 } . } \\ \end{aligned}
$$

Moreover, for the centered gradient-noise fields defined as

$$
\Delta g ^ { ( \beta ) } ( \beta , \theta ; x _ { t } ) : = g ^ { ( \beta ) } ( \beta , \theta ; x _ { t } ) { - } \mathbb { E } [ g ^ { ( \beta ) } ( \beta , \theta ; x _ { t } ) ] , \qquad \Delta g ^ { ( \theta ) } ( \beta , \theta ; x _ { t } ) : = g ^ { ( \theta ) } ( \beta , \theta ; x _ { t } ) { - } \mathbb { E } [ g ^ { ( \theta ) } ( \beta , \theta ; x _ { t } ) ] ,
$$

we have the directional variance bounds

$$
\begin{aligned} { \operatorname* { s u p } _ { \beta , \theta } \operatorname* { s u p } _ { \| u \| = 1 } } & { { } \mathbb { E } \big [ ( \Delta g ^ { ( \beta ) } ( \beta , \theta ; x _ { t } ) \cdot u ) ^ { 2 } \big ] \leq K , } \\ { \operatorname* { s u p } _ { \beta , \theta } \operatorname* { s u p } _ { \| u \| = 1 } } & { { } \mathbb { E } \big [ ( \Delta g ^ { ( \theta ) } ( \beta , \theta ; x _ { t } ) \cdot u ) ^ { 2 } \big ] \leq K . } \\ \end{aligned}
$$

Consequently, along the SGD trajectory $( \beta _ { t } , \theta _ { t } )$ , since $x _ { t }$ is independent of $\mathcal { F } _ { t } ,$ , the same bounds hold conditionally on ${ \mathcal { F } } _ { t } ;$

$$
\mathbb { E } \big [ \| g _ { t } ^ { ( \beta ) } \| ^ { 2 } \mid \mathcal { F } _ { t } \big ] \leq K d , \quad \mathbb { E } \big [ \| g _ { t } ^ { ( \beta ) } \| ^ { 4 } \mid \mathcal { F } _ { t } \big ] \leq K d ^ { 2 } , \quad \operatorname* { s u p } _ { \| u \| = 1 } \mathbb { E } \big [ ( ( \Delta g _ { t } ^ { ( \beta ) } ) \cdot u ) ^ { 2 } \mid \mathcal { F } _ { t } \big ] \leq K ,
$$

and similarly for the θ-block.

Proof. Since spherical gradient is the orthogonal projection of the Euclidean gradient onto the tangent space via $\nabla ^ { \mathcal { S } } \widetilde { F ( x ) }   =   \nabla F ( x )   -   \widetilde { ( \nabla F ( x ) \cdot x ) x }$ , we have $\| \nabla ^ { \mathcal { S } } F ( x ) \| \: \overset { \mathcal { C } } { \leq } \: \| \nabla F ( x ) \|$ and $| u \cdot \nabla ^ { \mathcal { S } } \hat { F ( x ) } | \leq | u \cdot \nabla \hat { F ( x ) } | \leq \| \nabla \hat { F ( x ) } \|$ for $| u | \stackrel { \cdot } { = } 1$ , it suffices to bound the Euclidean gradients. Based on the model definition in Section 3.1 and define the per-sample loss as

$$
l = ( f - f ^ { * } ) ^ { 2 } ,\tag{212}
$$

we have the per-sample Euclidean gradients w.r.t. each layer as:

$$
\nabla _ { \theta } l = 2 ( f - f ^ { * } ) \cdot \psi ^ { \prime } ( s ) \cdot z\tag{213}
$$

$$
\nabla _ { \beta } l = 2 ( f - f ^ { * } ) \cdot \psi ^ { \prime } ( s ) \cdot \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( u _ { i } ) x ^ { ( i ) } .\tag{214}
$$

We simplify the expression by defining

$$
A ( x ; \beta , \theta ) : = 2 ( f - f ^ { * } ) \cdot \psi ^ { \prime } ( s ) \in \mathbb { R } .\tag{215}
$$

θ **bounds**

$$
\mathbb { E } [ \| g ^ { ( \theta ) } \| ^ { 2 } ] \leq \mathbb { E } [ \| \nabla _ { \theta } l \| ^ { 2 } ]\tag{216}
$$

$$
= \mathbb { E } [ | A | ^ { 2 } \| z \| ^ { 2 } ]\tag{217}
$$

$$
\leq ( \mathbb { E } | A | ^ { 4 } ) ^ { 1 / 2 } \cdot ( \mathbb { E } \| z \| ^ { 4 } ) ^ { 1 / 2 } \; { \sf b y } \; { \sf C a u c h y - } { \sf S c h w a r z }\tag{218}
$$

For the first term of (218), with the bounded $\psi , \psi ^ { \prime }$ assumption, we have

$$
| A | = 2 | \psi ( s ) - \psi ( s ^ { * } ) | | \psi ^ { \prime } ( s ) | \leq 2 ( | \psi ( s ) | + | \psi ( s ^ { * } ) | ) | \psi ^ { \prime } ( s ) | \leq 4 C _ { \psi } C _ { \psi ^ { \prime } } .\tag{219}
$$

For the second term, given z has i.i.d. entries, we have

$$
\mathbb { E } [ \| z \| ^ { 4 } ] = \mathbb { E } \big [ \sum _ { i = 1 } ^ { d } z _ { i } ^ { 2 } \big ] ^ { 2 }\tag{220}
$$

$$
= \mathbb { E } \big [ \big ( \sum _ { i = 1 } ^ { d } z _ { i } ^ { 2 } \big ) \big ( \sum _ { i = 1 } ^ { d } z _ { i } ^ { 2 } \big ) \big ]\tag{221}
$$

$$
= \mathbb { E } \big [ \sum _ { i = 1 } ^ { d } z _ { i } ^ { 4 } + \sum _ { i \neq j } z _ { i } ^ { 2 } z _ { j } ^ { 2 } \big ]\tag{222}
$$

$$
= \sum _ { i = 1 } ^ { d } \mathbb { E } [ z _ { i } ^ { 4 } ] + \sum _ { i \neq j } \mathbb { E } [ z _ { i } ^ { 2 } ] \mathbb { E } [ z _ { j } ^ { 2 } ]\tag{223}
$$

$$
= d \mu _ { 4 } + d ( d - 1 ) \mu _ { 2 } ^ { 2 }\tag{224}
$$

$$
= \Theta ( d ^ { 2 } ) .\tag{225}
$$

Therefore, there exists a unifying constant K such that

$$
\begin{aligned} { \mathbb { E } [ \| g ^ { ( \theta ) } \| ^ { 2 } ] | \leq \big [ 4 C _ { \psi } C _ { \psi ^ { \prime } } \big ] ^ { 2 } \big [ \Theta ( d ^ { 2 } ) \big ] ^ { 1 / 2 } = K d . } \\ \end{aligned}\tag{226}
$$

Similarly, to bound the forth moment, using the Minkowski inequality in $L ^ { 4 }$ and the i.i.d. of $\{ z _ { i } \}$ , we have

$$
\| \sum _ { i = 1 } ^ { d } z _ { i } ^ { 2 } \| _ { L ^ { 4 } } = \big ( \mathbb { E } \big [ \sum _ { i = 1 } ^ { d } z _ { i } ^ { 2 } \big ] ^ { 4 } \big ) ^ { 1 / 4 } \leq \sum _ { i = 1 } ^ { d } \big ( \mathbb { E } [ z _ { i } ^ { 8 } ] \big ) ^ { 1 / 4 } = d ( \mathbb { E } [ z _ { i } ^ { 8 } ] ) ^ { 1 / 4 } .
$$

Raise both sides to the 4th power, we have

$$
\mathbb { E } [ \| z \| ^ { 8 } ] = \mathbb { E } \big ( \sum _ { i = 1 } ^ { d } z _ { i } ^ { 2 } \big ) ^ { 4 } \leq d ^ { 4 } \mathbb { E } [ z _ { 1 } ^ { 8 } ] = O ( d ^ { 4 } ) .
$$

Thus, with the same, finite A, there exists a unifying constant K such that

$$
\mathbb { E } [ \| g ^ { ( \theta ) } \| ^ { 4 } ] \leq \mathbb { E } [ | A | ^ { 4 } \| z \| ^ { 4 } ] \leq \mathbb { E } [ | A | ^ { 8 } ] ^ { 1 / 2 } \mathbb { E } [ \| z \| ^ { 8 } ] ^ { 1 / 2 } \leq K d ^ { 2 }\tag{227}
$$

θ-block directional variance. Fix $( \beta , \theta )   \in   \mathbb { S } ^ { d - 1 } \times \mathbb { S } ^ { d - 1 }$ , and condition on $\mathcal { F } _ { t } ,$ , so that $( \beta , \theta )$ are deterministic. For a fresh sample $x _ { t }$ , write

$$
u _ { i } : = x _ { t } ^ { ( i ) } \cdot \beta , \qquad z _ { i } : = \phi ( u _ { i } ) , \qquad z : = ( z _ { 1 } , \ldots , z _ { d } ) , \qquad s : = z \cdot \theta .
$$

Also write

$$
A _ { t } : = 2 ( f _ { t } - f _ { t } ^ { * } ) \psi ^ { \prime } ( s ) .
$$

By the boundedness of $\psi$ and $\psi ^ { \prime }$ ,

$$
| A _ { t } | \leq C _ { A } .
$$

The Euclidean θ-gradient is $A _ { t } z ,$ , hence the spherical θ-gradient is

$$
g _ { t } ^ { ( \theta ) } = P _ { \theta ^ { \perp } } ( A _ { t } z ) = A _ { t } P _ { \theta ^ { \perp } } z , \qquad P _ { \theta ^ { \perp } } : = I - \theta \theta ^ { \top } .
$$

Let $v \in \mathbb { R } ^ { d }$ be any unit vector. Since $P _ { \theta - }$ is self-adjoint,

$$
\langle g _ { t } ^ { ( \theta ) } , v \rangle = A _ { t } \langle z , P _ { \theta ^ { \perp } } v \rangle .
$$

Set

$$
\widetilde { v } : = P _ { \theta ^ { \perp } } v .
$$

Then $\| \widetilde { v } \| _ { 2 } \leq 1$ . Since $\mathbb { E } [ \phi ( G ) ] = 0$ and $\mathbb { E } [ \phi ( G ) ^ { 2 } ] < \infty$ , the coordinates $z _ { i } = \phi ( u _ { i } )$ are iid centered variables with bounded second moment. Therefore

$$
\begin{array} { r } { \mathbb { E } \big [ \langle z , \widetilde { v } \rangle ^ { 2 }   \big |   \mathcal { F } _ { t } \big ] = \mathbb { E } [ \phi ( G ) ^ { 2 } ] \| \widetilde { v } \| _ { 2 } ^ { 2 } \leq C . } \end{array}
$$

Using $| A _ { t } | \leq C _ { A }$ ,

$$
\mathbb { E } \Big [ \langle g _ { t } ^ { ( \theta ) } , v \rangle ^ { 2 } \: \Big | \: \mathcal { F } _ { t } \Big ] \leq C .
$$

Hence

$$
\mathbb { E } \Big [ \big ( \langle g _ { t } ^ { ( \theta ) } , v \rangle - \mathbb { E } [ \langle g _ { t } ^ { ( \theta ) } , v \rangle \mid \mathcal { F } _ { t } ] \big ) ^ { 2 } \left| \: \mathcal { F } _ { t } \right] \leq \mathbb { E } \Big [ \langle g _ { t } ^ { ( \theta ) } , v \rangle ^ { 2 } \: \Big | \: \mathcal { F } _ { t } \Big ] \leq C .
$$

Equivalently,

$$
\operatorname* { s u p } _ { \| v \| _ { 2 } = 1 } \mathbb { E } \Big [ \big ( ( \Delta g _ { t } ^ { ( \theta ) } ) \cdot v \big ) ^ { 2 } \: \Big | \: \mathcal { F } _ { t } \Big ] \leq C .
$$

$\beta$ **bounds** Recall

$$
\nabla _ { \beta } l = 2 ( f - f ^ { * } ) \: \psi ^ { \prime } ( s ) \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( u _ { i } ) \: x ^ { ( i ) } , \qquad u _ { i } : = x ^ { ( i ) } \cdot \beta , \qquad s : = z \cdot \theta , \; z _ { i } = \phi ( u _ { i } ) ,
$$

and define the scalar

$$
A ( x ; \beta , \theta ) : = 2 ( f - f ^ { * } ) \psi ^ { \prime } ( s ) .
$$

By boundedness of $\psi , \psi ^ { \prime } ,$ , we have the uniform bound

$$
| A | \leq 2 \big ( | \psi ( s ) | + | \psi ( s ^ { * } ) | \big ) \left| \psi ^ { \prime } ( s ) \right| \leq 4 C _ { \psi } C _ { \psi ^ { \prime } } = : C _ { A } .
$$

Let $P _ { \beta } : = I - \beta \beta ^ { \top }$ be the orthogonal projector onto $\beta ^ { \perp }$ . The β-spherical gradient is

$$
g ^ { ( \beta ) } ( \beta , \theta ; x ) = \nabla _ { \beta } ^ { \mathcal { S } } l ( \beta , \theta ; x ) = P _ { \beta } \nabla _ { \beta } l = A \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( u _ { i } ) \mathop { P _ { \beta } x ^ { ( i ) } } .
$$

Now exploit the Gaussian block structure: each block $\boldsymbol { x } ^ { ( i ) } \sim \mathcal { N } ( 0 , I _ { d } )$ independently. Decompose

$$
x ^ { ( i ) } = u _ { i } \beta + v _ { i } , \qquad u _ { i } : = x ^ { ( i ) } \cdot \beta \sim \mathcal { N } ( 0 , 1 ) , \qquad v _ { i } : = P _ { \beta } x ^ { ( i ) } \sim \mathcal { N } ( 0 , P _ { \beta } ) ,
$$

and for each $i , u _ { i }$ is independent of $v _ { i }$ (and the pairs $( u _ { i } , v _ { i } )$ are i.i.d. over i). Hence

$$
g ^ { ( \beta ) } = A \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( u _ { i } )   v _ { i } .
$$

Conditioned on $( u _ { 1 } , \ldots , u _ { d } )$ , the vector

$$
S : = \sum _ { i = 1 } ^ { d } \theta _ { i } \phi ^ { \prime } ( u _ { i } )   v _ { i } .
$$

is Gaussian with mean 0 and covariance

$$
\operatorname { C o v } ( S \mid u ) = \Big ( \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { 2 } \phi ^ { \prime } ( u _ { i } ) ^ { 2 } \Big ) P _ { \beta } .
$$

Write

$$
\sigma ^ { 2 } ( u ) : = \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { 2 } \phi ^ { \prime } ( u _ { i } ) ^ { 2 } .
$$

Since rank $i ( P _ { \beta } ) = d - 1$ , standard Gaussian moment formulas give

$$
\mathbb { E } \big [ \| S \| ^ { 2 } \mid u \big ] = ( d - 1 ) \sigma ^ { 2 } ( u ) , \qquad \mathbb { E } \big [ \| S \| ^ { 4 } \mid u \big ] = ( d - 1 ) ( d + 1 ) \sigma ^ { 4 } ( u ) .
$$

At this point we use the regularity of $\phi .$ For instance, if $\phi$ is $L _ { \phi } \mathbf { - L }$ ipschitz (as in our regularity assumptions), then $| \phi ^ { \prime } | \leq \bar { L _ { \phi } } \; \mathrm { a . e . }$ ., so

$$
\sigma ^ { 2 } ( u ) \leq L _ { \phi } ^ { 2 } \sum _ { i = 1 } ^ { d } \theta _ { i } ^ { 2 } = L _ { \phi } ^ { 2 } , \qquad \sigma ^ { 4 } ( u ) \leq L _ { \phi } ^ { 4 } .
$$

Therefore,

$$
\mathbb { E } \| g ^ { ( \beta ) } \| ^ { 2 } = \mathbb { E } \big [ | A | ^ { 2 } \| S \| ^ { 2 } \big ] \leq C _ { A } ^ { 2 } \mathop { \mathbb { E } } \lVert S \rVert ^ { 2 } \leq C _ { A } ^ { 2 } ( d - 1 ) L _ { \phi } ^ { 2 } \leq K d ,
$$

and similarly

$$
\mathbb { E } \| g ^ { ( \beta ) } \| ^ { 4 } = \mathbb { E } \big [ | A | ^ { 4 } \| S \| ^ { 4 } \big ] \leq C _ { A } ^ { 4 } \mathop { \mathbb { E } } \lVert S \rVert ^ { 4 } \leq C _ { A } ^ { 4 } ( d - 1 ) ( d + 1 ) L _ { \phi } ^ { 4 } \leq K d ^ { 2 } .
$$

Finally, we bound the directional variance of the centered noise field. Fix any unit vector $q \in \mathbb { R } ^ { d }$ Conditioned on $u ,   ( q \cdot S )$ is Gaussian with variance

$$
\operatorname { V a r } ( q \cdot S \mid u ) = q ^ { \top } { \operatorname { C o v } } ( S \mid u ) \thinspace q = \sigma ^ { 2 } ( u ) \thinspace q ^ { \top } P _ { \beta } q \leq \sigma ^ { 2 } ( u ) .
$$

Thus,

$$
\mathbb { E } [ ( q \cdot g ^ { ( \beta ) } ) ^ { 2 } ] = \mathbb { E } \big [ | A | ^ { 2 } ( q \cdot S ) ^ { 2 } \big ] \leq C _ { A } ^ { 2 } \mathop { \mathbb { E } } [ \sigma ^ { 2 } ( u ) ] \leq C _ { A } ^ { 2 } L _ { \phi } ^ { 2 } .
$$

Since $\operatorname { V a r } ( X ) \leq \mathbb { E } [ X ^ { 2 } ]$ , we get

$$
\operatorname* { s u p } _ { \| q \| = 1 } \; \mathbb { E } \big [ ( ( \Delta g ^ { ( \beta ) } ) \cdot q ) ^ { 2 } \big ] \leq \operatorname* { s u p } _ { \| q \| = 1 } \; \mathbb { E } \big [ ( g ^ { ( \beta ) } \cdot q ) ^ { 2 } \big ] \leq C _ { A } ^ { 2 } L _ { \phi } ^ { 2 } \leq K ,
$$

which proves the claimed directional variance bound (absorbing constants into $K )$

**Along the SGD trajectory** $( \beta _ { t } , \theta _ { t } )$ is $\mathcal { F } _ { t }$ -measurable and $x _ { t }$ is independent of ${ \mathcal { F } } _ { t } ,$ , hence the above bounds apply conditionally on $\mathcal { F } _ { t }$ by evaluation at $( \beta , \theta ) = ( \beta _ { t } , \theta _ { t } )$ □

## E.3 Summation by Parts

The following estimates are deterministic and pathwise; no martingale property is used. They are stated on subintervals because the SGD proof applies them after stopping times.

**Lemma E.8** (Summation by parts for monotone weights). Let $( N _ { t } ) _ { 0 \leq t \leq T }$ be a real-valued sequence and set

$$
\varepsilon _ { t } : = N _ { t + 1 } - N _ { t } .
$$

Fix integers $0 \leq r < t \leq T _ { l }$ , and let $( b _ { k } ) _ { k = r } ^ { t - 1 }$ be monotone with $0 \leq b _ { k } \leq 1 . \mathit { I f }$

$$
\operatorname* { s u p } _ { 0 \leq u \leq T } | N _ { u } | \leq M ,
$$

then

$$
\left| \sum _ { k = r } ^ { t - 1 } b _ { k } \varepsilon _ { k } \right| \leq 2 M .
$$

Proof. Abel summation gives

$$
\sum _ { k = r } ^ { t - 1 } b _ { k } ( N _ { k + 1 } - N _ { k } ) = b _ { t - 1 } N _ { t } - b _ { r } N _ { r } - \sum _ { k = r } ^ { t - 2 } N _ { k + 1 } ( b _ { k + 1 } - b _ { k } ) .
$$

Hence

$$
\left| \sum _ { k = r } ^ { t - 1 } b _ { k } \varepsilon _ { k } \right| \leq M \left( b _ { t - 1 } + b _ { r } + \sum _ { k = r } ^ { t - 2 } | b _ { k + 1 } - b _ { k } | \right) .
$$

If $\left( b _ { k } \right)$ is increasing, then

$$
\sum _ { k = r } ^ { t - 2 } | b _ { k + 1 } - b _ { k } | = b _ { t - 1 } - b _ { r } ,
$$

so the coefficient is $2 b _ { t - 1 } \leq 2$ . If $\left( b _ { k } \right)$ is decreasing, then

$$
\sum _ { k = r } ^ { t - 2 } | b _ { k + 1 } - b _ { k } | = b _ { r } - b _ { t - 1 } ,
$$

so the coefficient is $2 b _ { r } \leq 2$ . This proves the claim.

**Corollary E.9** (Summation by parts for decreasing geometric weights). Let $( N _ { t } ) _ { 0 \leq t \leq T }$ be a realvalued sequence and set

$$
\varepsilon _ { t } : = N _ { t + 1 } - N _ { t } .
$$

Let $\gamma > 1 .$ . If

$$
\operatorname* { s u p } _ { 0 \leq u \leq T } | N _ { u } | \leq M ,
$$

then for every $0 \leq r < T$ and every $s \in \{ 1 , \ldots , T - r \}$

$$
\left| \sum _ { k = 0 } ^ { s - 1 } \gamma ^ { - ( k + 1 ) } \varepsilon _ { r + k } \right| \leq 2 M .
$$

In particular, $ifM = 2\lambda,$ , the bound is 4λ. If moreover $r = 0$ and $N _ { 0 } = 0 ,$ , then the bound improves to M.

Proof. Apply Lemma E.8 with

$$
b _ { r + k } : = \gamma ^ { - ( k + 1 ) } , \qquad 0 \leq k \leq s - 1 .
$$

These weights are decreasing and lie in $[ 0 , 1 ]$ , so the first bound follows.

If $r = 0$ and $N _ { 0 } = 0$ , then the initial boundary term in Abel summation vanishes:

$$
\sum _ { k = 0 } ^ { s - 1 } \gamma ^ { - ( k + 1 ) } ( N _ { k + 1 } - N _ { k } ) = \gamma ^ { - s } N _ { s } - \sum _ { k = 0 } ^ { s - 2 } N _ { k + 1 } \left( \gamma ^ { - ( k + 2 ) } - \gamma ^ { - ( k + 1 ) } \right) .
$$

Therefore

$$
\left| \sum _ { k = 0 } ^ { s - 1 } \gamma ^ { - ( k + 1 ) } \varepsilon _ { k } \right| \leq M \left( \gamma ^ { - s } + \sum _ { k = 0 } ^ { s - 2 } \left( \gamma ^ { - ( k + 1 ) } - \gamma ^ { - ( k + 2 ) } \right) \right) = M \gamma ^ { - 1 } \leq M .
$$

**Corollary E.10** (Summation by parts for increasing geometric weights). Let $( N _ { t } ) _ { 0 \leq t \leq T }$ be a realvalued sequence and set

$$
\varepsilon _ { t } : = N _ { t + 1 } - N _ { t } .
$$

Let $\alpha \in ( 0 , 1 )$ . If

$$
\operatorname* { s u p } _ { 0 \leq u \leq T } | N _ { u } | \leq M ,
$$

then for every $0 \leq r < t \leq T$

$$
\left| \sum _ { k = r } ^ { t - 1 } \alpha ^ { t - 1 - k } \varepsilon _ { k } \right| \leq 2 M .
$$

In particular, $\mathit { i f }   M = \lambda ,$ the bound is 2λ, and $i f M = 2 \lambda ,$ , the bound is 4λ.

Proof. Apply Lemma E.8 with

$$
b _ { k } : = \alpha ^ { t - 1 - k } , \qquad r \leq k \leq t - 1 .
$$

Since $\alpha \in ( 0 , 1 )$ , these weights are increasing in k and lie in [0, 1]. The claim follows.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: We provide proofs of the main claims and clearly distinguish between claims and open questions.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: In the final conclusion section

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

Answer: [Yes]

Justification: N/A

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

Justification: We include an appendix with experimental details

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

## Answer: [Yes]

Justification: We provide the code used to run the experiments.

## Guidelines:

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

Justification:

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification:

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

Justification:

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification:

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [N/A]

Justification:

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

Justification:

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [N/A]

Justification:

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

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.