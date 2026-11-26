# Gradient Descent on Two ReLU Neurons: Global Landscape and Bifurcation Dynamics

Binghua Li University of California, Berkeley binghuali@berkeley.edu

Denny Wu New York University & Flatiron Institute dwu@flatironinstitute.org

Mengzhe Li École Normale Supérieure Paris-Saclay mengzhe.li\_mengzhe@ens-paris-saclay.fr

Tianhao Wang University of California, San Diego tianhaowang@ucsd.edu

## Abstract

Understanding how gradient descent learns features remains a central challenge in neural network theory. We study this question in a minimal multi-index setting that already exhibits rich multi-phase gradient dynamics: a well-specified two-neuron ReLU teacher-student model under isotropic Gaussian inputs, trained by population gradient flow from small initialization. We show that the dynamics are organized by two directions: the “easy” bisector direction, which carries the leading signal, and the “hard” splitting direction, which governs specialization. To characterize the loss structure and learning behavior, we analyze the population squared-loss landscape and show that every critical point with both student weights nonzero is either a global minimum or a saddle. We then track the gradient-flow trajectory, showing that student neurons first collapse toward a bisector saddle before escaping and specializing to teacher neurons. Our results provide both a landscape and dynamics account of the multi-phase symmetry-breaking behavior that arises in a simple multi-index model and under standard algorithmic and architectural choices.

## 1 Introduction

A central promise of gradient-based training of neural networks is feature learning: rather than fitting the target function on a fixed feature space, neural networks can extract features by aligning their parameters with the latent structure of the data or target function. A recent line of theoretical works has made this intuition precise by analyzing teacher-student models under Gaussian inputs, where the target function is a multi-index model (Abbe et al., 2022; Damian et al., 2022; Ba et al., 2022) which depends on a small number of input directions (e.g., a shallow neural network with $O _ { d } ( 1 )$ neurons). In these settings, it has been demonstrated that gradient descent training of a shallow “student” neural network discovers the relevant subspace, and achieves a sample complexity superior to fixed features methods (or neural networks in the “lazy” regime (Chizat et al., 2019)).

However, most existing theory becomes tractable only after imposing simplifying assumptions that deviate from standard algorithmic and architectural choices. Examples include (i) near-orthogonal teacher neurons (Li et al., 2020; Ren and Lee, 2025), (ii) local convergence conditions (Zhou et al. 2021; Zhu et al., 2025), (iii) activation functions with high information exponent (Oko et al., 2024; Şimşek et al., 2025; Ren et al., 2025), and (iv) modified algorithms such as loss preprocessing (Damian et al., 2022; Zhang et al., 2026) and spherical/Stiefel gradients (Ben Arous et al., 2021, 2026; Abbe et al., 2023). While these assumptions enable clean analyses, they do not capture the complex multi-phase learning dynamics present in standard ReLU networks (Boursier et al., 2022; Wang and Ma, 2023; Min et al., 2025). A notable multi-index example exhibiting such nontrivial dynamics is the “well-specified” setting in which both the student and teacher are two-layer neural networks with matching activation functions and more than one neuron: for commonly used nonlinearities such as ReLU, the optimization trajectory exhibits symmetry-breaking and bifurcation behavior, with neurons initially moving toward an “average” direction before specializing to different teacher directions. While this plateau-specialization phenomenon has appeared in the statistical physics literature (Saad and Solla, 1995; Goldt et al., 2020), it is not captured by recent analyses that rely on the above simplifications. To our knowledge, a rigorous and quantitative understanding of the loss landscape and multi-phase training dynamics remains incomplete and largely open.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Equal contribution.</span></small>

## 1.1 Our contributions

We study arguably the simplest multi-index model setting that exhibits this bifurcation phenomenon: learning a two-neuron ReLU network under isotropic Gaussian inputs via population gradient flow, starting from small initialization. Specifically, the teacher model is

$$
f ^ { * } ( x ) = \operatorname { R e L U } ( \langle v _ { 1 } , x \rangle ) + \operatorname { R e L U } ( \langle v _ { 2 } , x \rangle ) , \qquad x \sim \mathcal { N } ( 0 , I _ { d } ) ,\tag{1.1}
$$

where $\operatorname { R e L U } ( z ) = \operatorname* { m a x } \{ z , 0 \} ,   \| v _ { 1 } \| _ { 2 } = \| v _ { 2 } \| _ { 2 } = 1$ and $\begin{array} { r } { \angle ( v _ { 1 } , v _ { 2 } ) = \alpha \in \left( 0 , \frac { \pi } { 2 } \right] } \end{array}$ , and the student has the same architecture with trainable weights w<sub>1</sub>, w<sub>2</sub>.

As we will see, the geometry of this model is organized by two directions in the teacher plane: the bisector $( v _ { 1 } + v _ { 2 } )$ , which carries the dominant signal, and the difference $( v _ { 1 } - v _ { 2 } )$ , which governs specialization. In the language of leap complexity for Gaussian multi-index models (Abbe et al., 2023; Bietti et al., 2025), the target function (1.1) has leap exponent 2, where the bisector and difference vectors specify the “easy” leap-1 direction and the “hard” leap-2 direction, respectively. This suggests a two-stage picture for gradient-based learning: the student neurons are first attracted toward the leap-1 bisector, and only later separate toward the individual teacher directions along the leap-2 direction. Our goal is to make this collapse-then-splitting picture quantitative by study-

![](images/page_1_image_6.jpg)

Figure 1: Illustration of bifurcation dynamics.ing both the population squared loss landscape and the gradient-flow dynamics from small initialization. Specifically,

• Landscape analysis. Section 3 studies the loss geometry and the critical-point structure for both the correlation loss and the MSE loss. We reduce the stationarity conditions to a three-dimensional problem and isolate the remaining in-plane and out-of-plane critical families. We establish that every critical point of the population loss with both student weights nonzero is either a global minimum or a saddle, so none of these critical points is a spurious local minimum. This resolves a two-neuron conjecture from Tian (2017) in the acute angle $( \alpha \leq \pi / 2 )$ setting.

• Small-initialization dynamics. Section 4 studies the gradient-flow trajectory from small initialization and characterizes the symmetry breaking and specialization behavior — see Figure 1. We show that for sufficiently small initialization, both student neurons stay close to the bisector for fixed finite time and approach the symmetric saddle. We then analyze escape from that saddle, including global convergence to a minimum for typical initializations, as well as a quantitative escape-time bound that is logarithmic in the ambient dimension d with a structured initialization.

## 1.2 Further related work

Learning multi-index models. Recent works have shown shallow neural networks can efficiently learn low-dimensional latent structure via gradient descent (Abbe et al., 2022; Damian et al., 2022; Ba et al., 2022; Bietti et al., 2022; Glasgow, 2024; Dandi et al., 2024). Specifically, the sample complexity has been shown to be superior to that of kernel methods and to be governed by the information exponent (Dudeja and Hsu, 2018; Ben Arous et al., 2021) for single-index models and the leap exponent (Abbe et al., 2023; Bietti et al., 2025) for multi-index models. Our target function (1.1) is an example of a leap-2 multi-index model, but, crucially, it also contains a leap-1 subspace, which complicates the SGD dynamics. In fact, most prior works studying gradient-based feature learning either directly assume link functions with information exponent 2 (Li et al., 2020; Martin et al., 2024; Ren and Lee, 2025; Ben Arous et al., 2025) or higher (Oko et al., 2024; Şimşek et al., 2025; Ren et al., 2025), or remove the low-leap components through algorithmic modifications such as deflation / projection (Ge et al., 2021; Abbe et al., 2023) and loss preprocessing (Damian et al., 2022; Zhang et al., 2026). Consequently, these analyses do not fully characterize the learning dynamics of two ReLU neurons with standard gradient-based training.

Training dynamics of ReLU networks. Restricting to shallow neural networks with ReLU activations, prior works have studied landscape properties such as the existence of spurious minima (Safran and Shamir, 2018; Safran et al., 2021); the concurrent work of Huang et al. (2026) gives a summary-statistics characterization of the population minima and proposes an ansatz to simplify the fixed-point equations. For gradient-based training dynamics, while the single-neuron case is relatively well-understood (Tian, 2017; Soltanolkotabi, 2017; Yehudai and Shamir, 2020; Xu and Du, 2023), when the target network contains more than one neuron, existing dynamical analyses either assume local convergence, thereby bypassing the bifurcation behavior (Zhou et al., 2021; Zhu et al., 2025), or require exponential width to invoke mean-field global convergence (Chizat, 2022; Akiyama and Suzuki, 2021).

The two-phase trajectory illustrated in Figure 1 also relates to the “plateau” phenomenon observed in the statistical mechanics literature (Biehl et al., 1996; Fukumizu and Amari, 2000). Specifically, the specialization phenomenon has been investigated in Goldt et al. (2020); Oostwal et al. (2021) using the ODE analysis originated from Saad and Solla (1995); Riegler and Biehl (1995). However, to our knowledge, a complete understanding of the landscape and rigorous characterization of the learning dynamics have not yet been established even in the two-neuron setting (1.1) studied here.

## 2 Preliminary

Notation. For a nonzero vector $w   \in   \mathbb { R } ^ { d }$ , we denote its direction by $\bar { w } : = w / \| w \| _ { 2 }$ , and write orthogonal projection onto the subspace perpendicular to w as $P _ { w } ^ { \perp } : = \vec { I } - \bar { w } \bar { w } ^ { \top } \in \hat { \mathbb { R } } ^ { d \times d }$ . The angle between two nonzero vectors $u , v \in \mathbb { R } ^ { d } \text { is } \angle ( u , v ) : = \operatorname { a r c c o s } ( \langle u , v \rangle / ( \left\| u \right\| _ { 2 } \left\| v \right\| _ { 2 } ) )$ . For vectors $a _ { 1 } , \ldots , a _ { k }$ span $\{ a _ { 1 } , \ldots , a _ { k } \}$ denotes the linear subspace generated by them. We use $\phi ( z )   : =   \mathrm { R e L U } ( z )   =$ $\operatorname* { m a x } \{ 0 , z \}$ for the activation function.

## 2.1 Problem setup

We use the teacher $f ^ { * }$ defined in (1.1). The student has trainable weights $w _ { 1 } , w _ { 2 } \in \mathbb { R } ^ { d }$ and output

$$
f ( x ) = \phi ( \langle w _ { 1 } , x \rangle ) + \phi ( \langle w _ { 2 } , x \rangle ) .\tag{2.1}
$$

The student is trained by gradient flow on the population squared loss under isotropic Gaussian inputs:

$$
L ( w _ { 1 } , w _ { 2 } ) : = \frac { 1 } { 2 } \mathop { \mathbb { E } _ { x \sim \mathcal { N } ( 0 , I _ { d } ) } } \bigl [ ( f ( x ) - f ^ { * } ( x ) ) ^ { 2 } \bigr ] , \quad \frac { \operatorname { d }  { w } _ { i } } { \operatorname { d } t } = - \nabla _ { w _ { i } } L ( w _ { 1 } , w _ { 2 } ) , \quad i \in \{ 1 , 2 \} ,\tag{2.2}
$$

starting from an arbitrary nonzero initialization $w ( 0 ) = ( w _ { 1 } ( 0 ) , w _ { 2 } ( 0 ) )$ with $w _ { 1 } ( 0 ) \neq 0$ and $w _ { 2 } ( 0 ) \neq 0$ We define its initialization scale by

$$
r _ { \operatorname { i n i t } } : = \frac { 1 } { 2 } \big ( \| w _ { 1 } ( 0 ) \| _ { 2 } + \| w _ { 2 } ( 0 ) \| _ { 2 } \big ) .\tag{2.3}
$$

For independent Gaussian initialization $\begin{array} { r } { w _ { i } ( 0 ) \sim \mathcal { N } ( 0 , \sigma ^ { 2 } I _ { d } ) , \thinspace i = 1 , 2 } \end{array}$ , both norms are of order $\sigma \sqrt { d }$ with high probability. Our main focus is the small-initialization regime, which for the Gaussian initialization above corresponds to taking σ sufficiently small.

We refer to span $\{ v _ { 1 } , v _ { 2 } \}$ as the teacher plane. A student weight is in-plane if it lies in the teacher plane and out-of-plane if it has a nonzero component orthogonal to that plane. Within the teacher plane, we highlight two important directions: the bisector and the splitting direction,

$$
\bar { v } : = \frac { v _ { 1 } + v _ { 2 } } { \| v _ { 1 } + v _ { 2 } \| _ { 2 } } , \qquad v _ { \Delta } : = \frac { v _ { 1 } - v _ { 2 } } { \| v _ { 1 } - v _ { 2 } \| _ { 2 } } .\tag{2.4}
$$

The pair $( \bar { v } , v _ { \Delta } )$ forms an orthonormal basis of the teacher plane. We define the initial planar splitting amplitude by

$$
a _ { \operatorname { i n i t } } : = \big | \langle w _ { 1 } ( 0 ) - w _ { 2 } ( 0 ) , v _ { \Delta } \rangle \big | .\tag{2.5}
$$

For $C \geq 1$ , we say that the initialization is C-balanced if

$$
\operatorname* { m a x } _ { i = 1 , 2 } \| w _ { i } ( 0 ) \| _ { 2 } \leq C \operatorname* { m i n } _ { i = 1 , 2 } \| w _ { i } ( 0 ) \| _ { 2 } .\tag{2.6}
$$

We use the angle shorthand

$$
\theta _ { i j } : = \angle ( w _ { i } , v _ { j } ) , \quad i , j \in \{ 1 , 2 \} , \qquad \gamma : = \angle ( w _ { 1 } , w _ { 2 } ) ,\tag{2.7}
$$

where $\theta _ { i j }$ is the angle between student neuron i and teacher neuron $j ,$ and $\gamma$ is the angle between the two student directions.

As we will see, in the small-initialization regime, the dynamics follow the two-stage collapsethen-splitting picture from the introduction. As illustrated in Figure 1, both student directions first collapse toward the bisector direction v¯ and then split along the direction $v _ { \Delta }$ , eventually specializing toward the individual teacher directions $v _ { 1 }$ and $v _ { 2 }$ . The next subsection explains the teacher-side hierarchy behind this behavior.

## 2.2 Leap complexity of the teacher

We use the standard Hermite-support notion of leap complexity for Gaussian multi-index models (Abbe et al., 2023; Bietti et al., 2025); here only the following two-coordinate version is needed. Let $\{ h _ { k } \} _ { k \geq 0 }$ denote the normalized probabilists’ Hermite polynomials. Suppose U, W are independent standard Gaussians and $g \in L ^ { 2 } ( \mathcal { N } ( 0 , I _ { 2 } ) )$ . Its Hermite expansion in $L ^ { 2 } ( \mathcal { N } ( 0 , I _ { 2 } ) )$ is

$$
g ( U , W ) = \sum _ { m , n \geq 0 } \widehat { g } _ { m , n } h _ { m } ( U ) h _ { n } ( W ) .\tag{2.8}
$$

Along the ordering U then $W ,$ a leap is the first Hermite degree at which a new coordinate appears. Thus the leap to $U$ is the smallest $m > 0$ with $\widehat { g } _ { m , 0 } \neq 0 ;$ once U is included, the leap to W is the smallest $n > 0$ for which some $\widehat { g } _ { m , n }$ is nonzero.

For the two-ReLU teacher network defined in (1.1), let $z _ { 1 } : = \langle \bar { v } , x \rangle$ and $z _ { 2 } : = \langle v _ { \Delta } , x \rangle$ be the projections of the input onto the bisector and splitting directions defined in $(2.4)$ . Because the teacher lies in span $\{ \bar { v } , v _ { \Delta } \} , \; f ^ { * } ( x )$ depends on x only through these two coordinates, and hence we can write $f ^ { * } ( x )   =   g ( z _ { 1 } , z _ { 2 } )$ . Also, since $( z _ { 1 } , z _ { 2 } ) { \sim } \mathcal { N } ( 0 , I _ { 2 } )$ , we may Hermite expand $g$ with respect to coordinates $( z _ { 1 } , z _ { 2 } )$ . The following proposition shows that although the nonlinearity $\phi$ has information/leap exponent 1, the sum of two ReLU neurons is a leap-2 function.

Proposition 2.1 (Leap complexity of teacher). The two-ReLU teacher network $f ^ { * }$ in (1.1) has leap exponent 2, where the bisector coordinate $z _ { 1 }$ has leap 1 and the splitting coordinate $z _ { 2 }$ has leap 2.

The proof is in Appendix A.4. This leap structure gives useful intuition for the two-stage dynamics shown in Figure 1. Specifically, the leap at each subspace determines the gradient magnitude and hence the order of learning: the leap-1 bisector v¯ gives a linear signal visible at random initialization, while the leap-2 splitting direction $v _ { \Delta }$ appears in a smaller quadratic signal. Consequently, near small initialization the student–student interaction is negligible, and each student neuron is driven by its correlation with the teacher. At a random initialization in high dimension, each student direction is nearly orthogonal to the teacher plane, so the degree-one part of this correlation, which points toward ${ \bar { v } } ,$ dominates. We show in Theorem 3.1 that, over unit-norm student weights, the full correlation term is minimized at the bisector, which results in a collapse toward v¯ before the higher-order signal along $v _ { \Delta }$ drives splitting and specialization. The ensuing sections will make this intuition precise through landscape and gradient-flow analysis.

## 3 Landscape analysis

We begin with a landscape analysis, with the goal of classifying all stationary points of the population squared loss with both student weights nonzero as global minima or saddles. We first consider the correlation loss landscape, which admits a simple characterization but cannot drive neuron specialization, and then analyze the more challenging squared loss setting.

## 3.1 Warm-up: landscape of the correlation loss

We first work with a more general setting where the teacher is a width-k ReLU network,

$$
f ^ { * } ( x ) = \sum _ { i = 1 } ^ { k } \phi ( \langle v _ { i } , x \rangle ) , \qquad k \geq 2 .\tag{3.1}
$$

The student has m ReLU neurons, $\begin{array} { r } { f ( x ) = \sum _ { j = 1 } ^ { m } \phi ( \langle w _ { j } , x \rangle ) } \end{array}$ , with trainable weights $w _ { 1 } , \ldots , w _ { m } \in \mathbb { R } ^ { d }$ The setup in Section 2 corresponds to the special case $k = m = 2$

By the positive homogeneity of ReLU, the population squared loss expands as

$$
\frac { 1 } { 2 } \mathbb { E } [ ( f ( x ) - f ^ { * } ( x ) ) ^ { 2 } ] = \frac { 1 } { 2 } \mathbb { E } [ f ^ { * } ( x ) ^ { 2 } ] - \sum _ { j = 1 } ^ { m } \| w _ { j } \| _ { 2 } \cdot \mathbb { E } [ f ^ { * } ( x ) \phi ( \langle \bar { w } _ { j } , x \rangle ) ] + O \bigg ( \sum _ { i , j = 1 } ^ { m } \| w _ { i } \| _ { 2 } \| w _ { j } \| _ { 2 } \bigg ) .
$$

The first term is constant in the student weights, while the last term is second order in their norms. Thus, for small student weights, the first-order decrease of the loss is governed by the correlations between the teacher output $f ^ { * } ( x )$ and the normalized student activations $\phi ( \langle \bar { w } _ { j } , x \rangle )$ . We refer to this leading $L ^ { 2 }$ correlation term as the correlation loss,

$$
L _ { \operatorname { c o r r } } ( w _ { 1 } , \ldots , w _ { m } ) : = - \sum _ { j = 1 } ^ { m } \mathbb { E } _ { x \sim \mathcal { N } ( 0 , I _ { d } ) } \big [ f ^ { * } ( x ) \phi ( \langle w _ { j } , x \rangle ) \big ] .\tag{3.2}
$$

For the width-two result below, let $\alpha _ { \star } \in ( \pi / 2 , \pi )$ be the unique solution of

$$
\tan { \frac { \alpha _ { \star } } { 2 } } = \pi - { \frac { \alpha _ { \star } } { 2 } } .\tag{3.3}
$$

Numerically, $\alpha _ { \star }   \approx   1 2 7 . 5 2 1 4 7 6 ^ { \circ }$ While many existing works on gradient-based feature learning employ a correlation-loss approximation to simplify the SGD dynamics (Abbe et al., 2023; Damian et al., 2023; Lee et al., 2024), the following theorem shows that the collapsed configuration at the normalized average teacher direction is the unique minimizer on the unit sphere, and hence cannot recover the two teacher neurons.

Theorem 3.1. Consider the teacher model $f ^ { * }$ in (3.1). Suppose that $v _ { 1 } , \ldots , v _ { k }$ are unit vectors satisfying $\angle ( v _ { i } , v _ { j } )   =   \alpha$ for all $i \neq j ,$ , and that either $0   <   \alpha   \leq   \pi / 2 ,$ or $k = 2$ and $0   <   \alpha   \le   \alpha _ { \star }$ Let $\textstyle { \bar { v } }   =   ( \sum _ { i = 1 } ^ { k } v _ { i } ) / \| \sum _ { i = 1 } ^ { k } v _ { i } \| _ { 2 }$ Then, for every student width $m , ( \bar { v } , \ldots , \bar { v } )$ is the unique global minimum of $L _ { \mathrm { c o r r } }$ among all unit-norm student weights.

The proof is in Appendix B.

Remark 3.2. For $k = 2$ , the threshold $\alpha _ { \star }$ is sharp: above it, the bisector is no longer a local minimizer of $L _ { \mathrm { c o r r } }$ in (3.2) (Lemma B.5). For fixed $k > 2$ and $d \geq k ,   ( \bar { v } , \ldots , \bar { v } )$ remains the unique global minimizer when cos α is negative and sufficiently close to zero. This follows from a perturbation argument at $\alpha = \pi / 2$ . There, for a single student, v¯ is a strict minimizer of $L _ { \mathrm { c o r r } }$ on the unit sphere, with positive definite Hessian on the sphere, and $L _ { \mathrm { c o r r } }$ is bounded away from its minimum outside any neighborhood of v¯. Both properties persist under small changes of $\alpha .$ The size of this range of α may depend on k and $d ,$ and we do not determine how far it extends.

The following two observations connect the theorem to the training dynamics.

• This result aligns with the first stage of the dynamics observed in Figure 1: near small initialization, the squared loss is dominated by the correlation term, which is minimized when all student directions equal the averaged teacher direction v¯. In the two-neuron setting of (1.1), this averaged direction is exactly the bisector, explaining why the student neurons initially move toward this direction. This result is close in spirit to Şimşek et al. (2025), which studies correlation-loss gradient in the high-information-exponent setting, whereas our ReLU setting has information exponent 1.

• On the other hand, since the correlation loss $L _ { \mathrm { c o r r } }$ ignores the student-student interaction terms when $\| w _ { j } \| _ { 2 }$ becomes non-negligible, it cannot explain why collapsed students eventually repel and specialize. To capture this effect, we have to characterize the full squared-loss landscape.

## 3.2 Landscape of the squared loss

Now we turn to the squared loss (2.2). To simplify the analysis, we write the first-order condition in angular variables. Recall the angle shorthand from (2.7): $\theta _ { i j } = \angle ( w _ { i } , v _ { j } )$ and $\gamma = \angle ( w _ { 1 } , w _ { 2 } )$

Lemma 3.3 (Characterization of stationary points). Define $a _ { 1 } : =$ sin $\theta _ { 1 1 } +$ sin $\theta _ { 1 2 } - \pi \| w _ { 1 } \| _ { 2 } -$ $\sin \gamma \| w _ { 2 } \| _ { 2 }$ and a2 := sin $\theta _ { 2 1 } + \operatorname { s i n } \theta _ { 2 2 } - \pi \| w _ { 2 } \| _ { 2 } - \operatorname { s i n } \gamma \| w _ { 1 } \| _ { 2 }$ . Then for $w _ { 1 } , w _ { 2 } \neq 0 , \: ( w _ { 1 } , w _ { 2 } )$ is a stationary point of the squared loss L in (2.2) if and only if

$$
( \pi - \theta _ { 1 1 } ) v _ { 1 } + ( \pi - \theta _ { 1 2 } ) v _ { 2 } + a _ { 1 } \bar { w } _ { 1 } - ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } \bar { w } _ { 2 } = 0 ,
$$

$$
( \pi - \theta _ { 2 1 } ) v _ { 1 } + ( \pi - \theta _ { 2 2 } ) v _ { 2 } + a _ { 2 } \bar { w } _ { 2 } - ( \pi - \gamma ) \| w _ { 1 } \| _ { 2 } \bar { w } _ { 1 } = 0 .\tag{3.4}
$$

The proof is in Appendix C.1.1. With the above first-order condition in hand, we classify all stationary points with $w _ { 1 } \neq 0$ and $w _ { 2 } \neq 0$ , up to permutation of student neurons.

Additional notation. Before stating the main landscape theorem, we introduce some quantities that will be used to describe the stationary points. Recall that $\alpha = \angle ( v _ { 1 } , v _ { 2 } ) \in ( 0 , \pi / 2 ]$ is the angle between the teacher neurons. Define

$$
r _ { + } : = \frac { 2 } { \pi } \left( \left( \pi - \frac { \alpha } { 2 } \right) \operatorname { c o s } \frac { \alpha } { 2 } + \operatorname { s i n } \frac { \alpha } { 2 } \right) , \qquad r _ { - } : = \frac { 2 } { \pi } \left( \operatorname { s i n } \frac { \alpha } { 2 } - \frac { \alpha } { 2 } \operatorname { c o s } \frac { \alpha } { 2 } \right) .\tag{3.5}
$$

For $0 < \kappa < \pi / 2$ , define

$$
\theta _ { \alpha } ( \kappa ) = \operatorname { a r c c o s } \left( \cos \kappa \cdot \cos \frac { \alpha } { 2 } \right) ,\tag{3.6}
$$

$$
r _ { \alpha } ( \kappa ) = \frac { 2 \sin \theta _ { \alpha } ( \kappa ) } { \sin ( 2 \kappa ) + 2 \kappa } ,\tag{3.7}
$$

$$
F _ { \alpha } ( \kappa ) = ( \pi - \theta _ { \alpha } ( \kappa ) ) \operatorname { c o s } \frac { \alpha } { 2 } - ( \pi - 2 \kappa ) r _ { \alpha } ( \kappa ) \operatorname { c o s } \kappa .\tag{3.8}
$$

Lemma 3.4 (Unique out-of-plane root). For every $\alpha \in ( 0 , \pi )$ , the equation $F _ { \alpha } ( \kappa ) = 0$ has exactly one solution in $( 0 , \pi / 2 )$ , which we denote by $\kappa _ { \alpha }$

The proof is in Appendix C.1.2.

Now we are ready to state the main landscape theorem for the squared loss.

Theorem 3.5 (Landscape of the squared loss). Let L be the population squared loss of the two-neuron ReLU model in (2.2), and let $( w _ { 1 } , w _ { 2 } )$ be a stationary point of L with $w _ { 1 } \neq 0$ and w<sub>2</sub> $\neq 0$ . Then, after possibly swapping $w _ { 1 }$ and $w _ { 2 }$ , exactly one of the following holds.

1. Global minimum: $w _ { 1 } = v _ { 1 }$ and $w _ { 2 } = v _ { 2 } ,$ this is a global minimum.

2. In-plane saddles: $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ satisfy one of the following three forms:

$$
\begin{cases} { w _ { 1 } = s _ { 1 } \bar { v } , \quad w _ { 2 } = s _ { 2 } \bar { v } , } & { \mathit { f o r ~ s o m e ~ } s _ { 1 } , s _ { 2 } > 0 \mathit { ~ w i t h ~ } s _ { 1 } + s _ { 2 } = r _ { + } ; } \\ { w _ { 1 } = - s _ { 1 } \bar { v } , \quad w _ { 2 } = - s _ { 2 } \bar { v } , } & { \mathit { f o r ~ s o m e ~ } s _ { 1 } , s _ { 2 } > 0 \mathit { ~ w i t h ~ } s _ { 1 } + s _ { 2 } = r _ { - } ; } \\ { w _ { 1 } = r _ { + } \bar { v } , \quad w _ { 2 } = - r _ { - } \bar { v } . } \\ \end{cases}\tag{3.9}
$$

Every such point has a strictly negative Hessian direction.

3. Out-of-plane saddles: necessarily $d \geq 3 ,$ , and for some unit vector $\xi \perp \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$

$$
w _ { 1 } = r _ { \alpha } ( \kappa _ { \alpha } ) \left( \operatorname { c o s } \kappa _ { \alpha } \cdot \bar { v } + \operatorname { s i n } \kappa _ { \alpha } \cdot \xi \right) , \qquad w _ { 2 } = r _ { \alpha } ( \kappa _ { \alpha } ) \left( \operatorname { c o s } \kappa _ { \alpha } \cdot \bar { v } - \operatorname { s i n } \kappa _ { \alpha } \cdot \xi \right) .\tag{3.10}
$$

Every such point has a strictly negative Hessian direction.

Consequently, the squared loss L has no spurious local minima on $\{ ( w _ { 1 } , w _ { 2 } ) : w _ { 1 } \neq 0 , w _ { 2 } \neq 0 \}$

To the best of our knowledge, this is the first complete classification of all stationary points with both student weights nonzero (under Euclidean geometry) in a well-specified shallow ReLU teacher–student model with more than one teacher neuron. We make the following remark on the significance of this landscape result.

Remark 3.6. Tian (2017) conjectured that the unconstrained population squared loss for $k = 2 \; \mathrm { R e L U }$ teacher-student under isotropic Gaussian inputs has no spurious local minima. Tian’s own analysis was conditional on a numerically-verified inequality (Conjecture 1 of Tian, 2017) and resolved only the case where both student vectors lie inside or outside $\mathrm{Conv}(v_1, v_2)$ . Wu et al. (2018) made progress by proving the absence of spurious local minima for orthogonal teachers on the unit-norm manifold. Our Theorem 3.5 settles this open problem in the acute angle setting: it provides an unconditional, complete classification of every critical point of the unconstrained squared loss with both student weights nonzero for general $\alpha \in ( 0 , \pi / 2 ]$ , showing that each is either the global minimum or a saddle.

We prove Theorem 3.5 in three steps. The first is a dimension reduction: any solution $( w _ { 1 } , w _ { 2 } )$ of (3.4) is contained in the teacher plane together with at most one orthogonal direction. The next two steps analyze the resulting three-dimensional problem and the planar cases that remain.

## 3.2.1 Step 1: reduce to three dimensions

The dimension reduction is a simple consequence of the characterization in Lemma 3.3. It is useful to decompose each student weight into the part lying in the teacher plane span $\{ v _ { 1 } , v _ { 2 } \}$ and the part orthogonal to that plane. For a solution of $(3.4)$ , the two orthogonal parts cannot vary independently: the system (3.4) forces them to be linearly dependent, as summarized in the following proposition.

Proposition 3.7. Let $w _ { 1 } , w _ { 2 } \neq 0$ satisfy (3.4). For $i = 1 , 2$ , decompose $w _ { i }   =   w _ { i } ^ { \parallel } + w _ { i } ^ { \perp }$ , where $w _ { i } ^ { \parallel } \in \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ and $w _ { i } ^ { \perp } \perp \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ . Then $w _ { 1 } ^ { \perp }$ and $w _ { 2 } ^ { \perp }$ are linearly dependent. Consequently, dim span $\{ v _ { 1 } , v _ { 2 } , w _ { 1 } , w _ { 2 } \} \leq 3$

The proof is in Appendix C.1.3. Consequently, for any stationary point $( w _ { 1 } , w _ { 2 } )$ , the vectors $w _ { 1 } , w _ { 2 }$ are contained in the teacher plane together with at most one orthogonal direction.

## 3.2.2 Step 2: reduce the nonplanar case to two dimensions

Given the previous reduction, there are two possible types of stationary points: either both $w _ { 1 }$ and $w _ { 2 }$ lie in the teacher plane, or at least one of them lies outside the teacher plane. We next show that for the latter case, the weights lie in the plane spanned by the bisector and an orthogonal direction.

Lemma 3.8 (Three-dimensional symmetry reduction). Let w1, w2 $\neq 0$ satisfy (3.4). If at least one of $w _ { 1 } , w _ { 2 }$ lies outside the teacher plane, then $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ \bar { v } , \xi \}$ for some unit vector $\xi \perp \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$

The proof is in Appendix C.2.2. Geometrically, Lemma 3.8 says that for a stationary point, if one weight is not contained in the teacher plane, both weights have zero component along the splitting direction $v _ { \Delta }$ . Thus the three-dimensional problem reduces to two planar problems, one in span $\{ v _ { 1 } , v _ { 2 } \}$ and one in span $\{ \bar { v } , \xi \}$

## 3.2.3 Step 3: solve the 2D cases

Out-of-plane solutions. We first consider solutions in span $\{ \bar { v } , \xi \}$ that do not lie in the teacher plane. By Lemma C.4, such a solution is symmetric with respect to the teacher plane: after possibly replacing $\xi \mathrm { ~ b y ~ } { - \xi } ,$ the two student weights have the same component in v¯ and opposite components in ξ. This corresponds to the out-of-plane saddle form in (3.10). The stationarity condition therefore reduces to a scalar equation for the angle away from the teacher plane.

Lemma 3.9 (Out-of-plane stationary points). Let $\alpha \in ( 0 , \pi / 2 ]$ , suppose $d \geq 3 ,$ , and let ξ be any unit vector perpendicular to span $\{ v _ { 1 } , v _ { 2 } \}$ . For any nonzero $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ \bar { v } , \xi \}$ such that $\langle w _ { 1 } , \xi \rangle \neq 0$ or $\langle w _ { 2 } , \xi \rangle \neq 0 ,$ , the pair $( w _ { 1 } , w _ { 2 } )$ is a stationary point of the squared loss (2.2) if and only if, after possibly swapping the students or replacing $\xi b y - \xi ,$ it has the form (3.10). Furthermore, every such stationary point has a strictly negative Hessian direction and thus is a saddle.

The proof is in Appendix C.3. For $d = 2$ , the out-of-plane branch is vacuous. For $d \geq 3 .$ , the out-of-plane stationary points form a family of saddles indexed by the unit vectors in span $\{ v _ { 1 } , v _ { 2 } \} ^ { \perp }$

In-plane solutions. We now turn to the other planar case where $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ . This case contains the global minima where the student weights match the teacher weights up to permutation; the only other stationary points are the three bisector-supported families listed below.

Lemma 3.10 (In-plane stationary points). Let $r _ { + }$ and r− be as defined in (3.5). Let $w _ { 1 } , w _ { 2 } \neq 0$ satisfy w1, $, w _ { 2 } \in \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ . Then $( w _ { 1 } , w _ { 2 } )$ is a stationary point of the squared loss $( 2 . 2 ) \textit { i f }$ and only if, after possibly swapping w<sub>1</sub> and w2, either $( w _ { 1 } , w _ { 2 } )$ is a global minimum with $w _ { 1 } = v _ { 1 } , w _ { 2 } = v _ { 2 }$ or $( w _ { 1 } , w _ { 2 } )$ is a saddle satisfying one of the three forms in (3.9).

The in-plane classification is proved in Appendix C.4. Combining the above results yields the complete classification of stationary points in Theorem 3.5. The symmetric point $w _ { 1 } = w _ { 2 } = ( r _ { + } / 2 ) \bar { v }$ in the positive-bisector saddle family is the saddle shown in Figure 1. It remains to analyze how gradient flow moves through this landscape from small initialization.

## 4 Training dynamics

Next we study the gradient-flow trajectory from small initialization. Our analysis divides into two phases: Phase 1 shows that student neurons rapidly align with the bisector v¯ and then their norms grow, and Phase $\mathcal { D }$ studies what happens near the saddle. We then present global convergence guarantees and escape-time estimates. For concise notation, we write $r _ { s } = r _ { + } / 2$ where $r _ { + }$ is defined in Theorem 3.5, $w _ { s } = r _ { s } \bar { v }$ , and $w _ { \mathrm { s a d d l e } } : = ( w _ { s } , w _ { s } )$ for the symmetric positive-bisector saddle.

## 4.1 Phase 1: alignment with the bisector

We first study how the gradient flow approaches the saddle point $w _ { \mathrm { s a d d l e } }$ . This involves two subphases: The direction dynamics drives both student neurons toward v¯, and then the radial dynamics grows their norms to the saddle radius.

Subphase 1: Directional alignment. By direct calculation, the student directions along gradient flow admit the following evolution:

$$
\frac { \operatorname { d } \bar { w } _ { i } } { \operatorname { d } t } = \frac { 1 } { 2 \pi \| w _ { i } \| _ { 2 } } P _ { \bar { w } _ { i } } ^ { \perp } ( \underbrace { ( \pi - \theta _ { i 1 } ) v _ { 1 } + ( \pi - \theta _ { i 2 } ) v _ { 2 } } _ { \operatorname { t e a c h e r \; f o r c e } } - \underbrace { ( \pi - \gamma ) w _ { 3 - i } } _ { \operatorname { s t u d e n t \; i n t e r a c t i o n } } ) , \qquad i = 1 , 2 .
$$

The projected teacher force is the directional part of the teacher-student correlation term analyzed in Theorem 3.1. Note that this term dominates the student interaction when ∥w3−i∥2 is very small. Thus the teacher force controls the angular motion while the weights are small. Moreover, the projected teacher force points toward the bisector by Lemma E.3:

$$
\big \langle \bar { v } , P _ { \bar { w } _ { i } } ^ { \perp } \big ( ( \pi - \theta _ { i 1 } ) v _ { 1 } + ( \pi - \theta _ { i 2 } ) v _ { 2 } \big ) \big \rangle \geq 0 ,
$$

with equality only at $\bar { w } _ { i } = \bar { v }$ or $\bar { w } _ { i } = - \bar { v }$ . Thus, except at these two directions, the teacher force increases the alignment of the student neurons with v¯. The factor $1 / \| w _ { i } \| _ { 2 }$ makes this aligning very fast near small initialization, while the norm barely changes.

Subphase 2: Radial growth toward the saddle. Subphase 1 brings both student directions rapidly close to v¯ while their norms are still small. The subsequent radial-growth stage takes only a fixed amount of time. Over this interval, the direction dynamics can amplify the angular errors by only a bounded factor. Therefore, for sufficiently small initialization, the alignment established in Subphase 1 persists until the trajectory reaches the saddle neighborhood.

To understand the radial dynamics in the second subphase, suppose first that $w _ { i } = r _ { i } \bar { v }$ exactly. The norm equations then reduce to

$$
\dot { r } _ { i } = r _ { s } - \frac { 1 } { 2 } ( r _ { 1 } + r _ { 2 } ) , \qquad i = 1 , 2 .
$$

Since $r _ { 1 } + r _ { 2 }$ is initially small, both derivatives are positive and the two norms grow. Moreover,

$$
\frac { \operatorname { d } } { \operatorname { d }  t } ( r _ { 1 } + r _ { 2 } ) = r _ { + } - ( r _ { 1 } + r _ { 2 } ) , \qquad \frac { \operatorname { d } } { \operatorname { d }  t } ( r _ { 1 } - r _ { 2 } ) = 0 .
$$

Hence the total radius is attracted to $r _ { + } = 2 r _ { s }$ , while the radial imbalance remains fixed. Small, balanced initialization makes this imbalance small, so both norms grow nearly together toward $r _ { s }$ The alignment and balance estimates show that the full trajectory follows this reduced dynamics up to small errors and therefore enters a neighborhood of $w _ { \mathrm { s a d d l e } }$

Combining the two subphases gives the following finite-time approach result.

Lemma 4.1 (Phase 1: finite-time approach to the bisector saddle). Fix $d \geq 2$ and unit teacher weights $v _ { 1 } , v _ { 2 } \in \mathbb { R } ^ { d }$ with $\alpha : = \angle ( v _ { 1 } , v _ { 2 } ) \in ( 0 , \pi / 2 ]$ Consider the two-student population gradient flow (2.2) under isotropic Gaussian inputs, and write $w ( t ) = ( w _ { 1 } ( t ) , w _ { 2 } ( t ) )$ . Fix an absolute constant $C \geq 1$ and an angular margin $\eta \in ( 0 , \pi / 2 )$ For every target radius $\rho > 0$ , there are $t _ { 0 } = t _ { 0 } ( \alpha , \rho ) < \infty$ and $r _ { * } = r _ { * } ( \alpha , C , \eta , \rho ) > 0$ such that the following holds. Recall the initialization scale rinit from (2.3) and the balance condition (2.6). $\mathit { I f   } 0 < r _ { \mathrm { i n i t } } \leq r _ { * }$ , the initialization is C-balanced, and $\angle ( \bar { w } _ { i } ( 0 ) , - \bar { v } ) \geq \eta$ $\mathit { f o r } \; i = 1 , 2$ , then the gradient-flow solution exists on $[ 0 , t _ { 0 } ]$ , both student weights remain nonzero on this interval, and there is a time $t _ { \mathrm { i n } } \leq t _ { 0 }$ such that

$$
\| w ( t _ { \operatorname { i n } } ) - w _ { \operatorname { s a d d l e } } \| _ { 2 } < \rho .
$$

The proof is in Appendix E.3. The dependence on C and η enters the allowed initialization scale; the time bound is independent of these two parameters. For Gaussian initialization, the following corollary separates the small-scale condition from the dimension-dependent probability of balance and angular separation.

Corollary 4.2 (Phase 1 under Gaussian initialization). In the setting of Lemma 4.1, fix $C > 1$ $\eta \in ( 0 , \pi / 2 ) ,   \rho > 0$ , and let $t _ { 0 } ,   r _ { * }$ be the constants in that lemma. Suppose $w _ { 1 } ( 0 ) , w _ { 2 } ( 0 ) \overset { \operatorname { i i d } } { \sim } \mathcal { N } ( 0 , \sigma ^ { 2 } I _ { d } )$ where $0 < \sigma \leq r _ { * } / ( 2 \sqrt { d } )$ There exists $c = c ( C , \eta ) > 0$ such that, with probability at least $1 - 6 e ^ { - c d }$ , the gradient-flow solution exists on $[ 0 , t _ { 0 } ]$ , both student weights remain nonzero on this interval, and

$$
\| w ( t _ { \operatorname { i n } } ) - w _ { \operatorname { s a d d l e } } \| _ { 2 } < \rho \qquad \mathit { f o r ~ s o m e } ~ t _ { \operatorname { i n } } \in [ 0 , t _ { 0 } ] .
$$

The proof is in Appendix E.3. The next subsection studies how gradient flow escapes this saddle and separates the student neurons.

## 4.2 Phase 2: escape from the bisector saddle

Before turning to the local escape mechanism, we establish a qualitative global convergence result for Lebesgue-almost every initialization, with no restriction on its scale or structure.

Theorem 4.3 (Unrestricted almost-everywhere global convergence). Fix $d \geq 2$ and unit teachers with $\alpha = \angle ( v _ { 1 } , v _ { 2 } ) \in ( 0 , \pi / 2 ]$ . For Lebesgue-almost every initialization $( w _ { 1 } ( 0 ) , w _ { 2 } ( 0 ) ) \in \overline { { ( \mathbb { R } ^ { d } ) ^ { 2 } } }$ , the population gradient-flow trajectory (2.2) is defined for every $t \geq 0$ , both student weights remain nonzero at every finite time, and

$$
( w _ { 1 } ( t ) , w _ { 2 } ( t ) ) \longrightarrow ( v _ { 1 } , v _ { 2 } ) \quad { o r } \quad ( v _ { 2 } , v _ { 1 } ) .
$$

The proof is in Appendix D.2. Note that while Theorem 4.3 establishes global convergence, it does not quantify the convergence rate or the escape behavior. The following subsections characterize how the trajectory escapes the saddle under additional assumptions.

## 4.2.1 Escape directions near the bisector saddle

Near $w _ { \mathrm { s a d d l e } }$ , Taylor expansion of gradient flow gives

$$
\frac { \operatorname { d } } { \operatorname { d } } \bigl ( w ( t ) - w _ { \operatorname { s a d d l e } } \bigr ) = - \nabla ^ { 2 } L ( w _ { \operatorname { s a d d l e } } ) \bigl ( w ( t ) - w _ { \operatorname { s a d d l e } } \bigr ) + o \bigl ( \| w ( t ) - w _ { \operatorname { s a d d l e } } \| _ { 2 } \bigr ) .\tag{4.1}
$$

Thus negative Hessian directions are pushed away from the saddle, positive directions shrink, and the kernel remains flat. Recall the landscape theorem Theorem 3.5 identifies the positive-bisector saddle family; here we focus on $w _ { \mathrm { s a d d l e } } = r _ { s } ( \bar { v } , \bar { v } )$ . Complete the orthonormal pair $( \bar { v } , v _ { \Delta } )$ from (2.4) to an orthonormal basis $\bar { v } , v _ { \Delta } , u _ { 3 } , \ldots , u _ { d }$ of $\mathbb { R } ^ { d }$ . The Hessian directions at this saddle are as follows.

Lemma 4.4 (Hessian eigenspaces at the bisector saddle). In the setting of Theorem 3.5, the Hessian of the loss at the bisector saddle $w _ { \mathrm { s a d d l e } }$ has the following eigenspace structure:

• The negative eigenspace of $\nabla ^ { 2 } L ( w _ { \mathrm { s a d d l e } } )$ is span $\{ ( v _ { \Delta } , - v _ { \Delta } ) , ( u _ { j } , - u _ { j } )   :   3   \leq   j   \leq   d \}$ . Moreover, $( v _ { \Delta } , - v _ { \Delta } )$ has eigenvalue $- \frac { 2 \sin ( \alpha / 2 ) } { \pi r _ { s } }$ , while each $( u _ { j } , - u _ { j } )$ has eigenvalue $- \frac { \sin ( \alpha / 2 ) } { \pi r _ { s } }$

• The positive eigenspace of $\mathrm { ^ { \scriptsize ~ \dot { ~ } } } \nabla ^ { 2 } L ( w _ { \mathrm { s a d d l e } } )$ is span $\{ ( \bar { v } , \bar { v } ) , ( v _ { \Delta } , v _ { \Delta } ) , ( u _ { j } , u _ { j } ) : 3 \leq j \leq d \}$

• The kernel of $\nabla ^ { 2 } L ( w _ { \mathrm { s a d d l e } } )$ is span{(¯v, −v¯)}.

The proof is in Appendix H.1. We observe that the planar antisymmetric mode $( v _ { \Delta } , - v _ { \Delta } )$ is the most unstable direction: its eigenvalue is twice as negative as the out-of-plane antisymmetric eigenvalues. Thus, if a trajectory enters a sufficiently small saddle neighborhood with homogeneous coordinates in the Hessian eigenspace, the planar split would grow fastest along $( v _ { \Delta } , - v _ { \Delta } )$ and dominate the escape. This gives the geometric intuition for the observed in-plane splitting in Figure 1.

Write w−(t) for the projection of $w ( t ) - w _ { \mathrm { s a d d l e } }$ onto the negative eigenspace in the lemma, and let ϵ be the smallest value of $\| w _ { - } ( t ) \| _ { 2 }$ over the gradient flow trajectory. Near the saddle, keeping only the linear term in the Taylor expansion (4.1) gives the approximation

$$
\frac { \operatorname { d } } { \operatorname { d }  t } \| w _ { - } ( t ) \| _ { 2 } ^ { 2 } \approx 2 \langle w _ { - } ( t ) , - \nabla ^ { 2 } L ( w _ { \operatorname { s a d d l e } } ) w _ { - } ( t ) \rangle \asymp \| w _ { - } ( t ) \| _ { 2 } ^ { 2 } .
$$

Thus, after $\| w _ { - } ( t ) \| _ { 2 }$ reaches its minimum, it will grow exponentially. This suggests that the escape time from the saddle is on the order of $\log ( 1 / \epsilon )$ (see a rigorous version in Theorem 4.8). However, this calculation does not fully describe the escape path. In particular, it leaves two questions open:

1. Which negative direction carries the escape? The component $w _ { - } ( t )$ includes both the planar split $( v _ { \Delta } , - v _ { \Delta } )$ and the out-of-plane splits $( u _ { j } , - u _ { j } ) ,   j \geq 3$

2. How large is $\epsilon ^ { \ell }$ Can this quantity be decided by properties of the initialization?

The next subsection answers the first question in a deterministic way: a condition on the signs and sizes of the initial planar and out-of-plane coordinates keeps the trajectory away from the out-of-plane saddles.

## 4.2.2 Exclusion of out-of-plane saddles

Recall the orthonormal basis $\{ \bar { v } , v _ { \Delta } , u _ { 3 } , \ldots , u _ { d } \}$ extending the teacher-plane directions. For each student weight $i \in \{ 1 , 2 \}$ , we decompose

$$
w _ { i } ( t ) = z _ { i , 1 } ( t ) \bar { v } + z _ { i , 2 } ( t ) v _ { \Delta } + \sum _ { j = 3 } ^ { d } z _ { i , j } ( t ) u _ { j } .
$$

In words, $z _ { i , 1 }$ is the bisector coordinate, $z _ { i , 2 }$ is the planar splitting coordinate, and $z _ { i , j } ,   j \geq 3$ , are the out-of-plane coordinates.

Assumption 4.5. Fix $C _ { \perp } > 0$ . The planar splitting coordinates have opposite signs, $z _ { 1 , 2 } ( 0 ) z _ { 2 , 2 } ( 0 ) <$ 0, and every out-of-plane coordinate is dominated by the corresponding planar splitting coordinate: $| z _ { i , j } ( 0 ) | \leq C _ { \perp } | z _ { i , 2 } ( 0 ) |$ for every $i \in \{ 1 , 2 \}$ and $3 \leq j \leq d .$

Notice that only the split inside the teacher plane receives an additive force from the teacher directions. The out-of-plane coordinates have no such source: each is multiplied by a scalar and coupled to the corresponding coordinate of the other student. Hence the conditions of Assumption 4.5 continue to hold along the flow, so the trajectory stays away from saddles with zero planar split and nonzero out-of-plane split. The theorem below makes this comparison precise. Since the loss is differentiable only where both student weights are nonzero, the solution is defined up to the first time a weight reaches zero; we write $[ 0 , T _ { \mathrm { m a x } } )$ for this maximal interval, with $T _ { \mathrm { m a x } } = \infty$ if no weight reaches zero. By Theorem 4.3, $T _ { \mathrm { m a x } } = \infty$ for Lebesgue-almost every initialization.

Theorem 4.6 (Separation from out-of-plane saddles). Under Assumption $4 . 5 , \: | z _ { 1 , j } ( t ) - z _ { 2 , j } ( t ) | \leq$ $C _ { \perp } | z _ { 1 , 2 } ( t ) - z _ { 2 , 2 } ( t ) |$ for every $j \geq 3$ and $0   \leq   t   <   T _ { \mathrm { m a x } }$ . Let $\mathcal { S } _ { \perp }$ denote the out-of-plane saddle family in Theorem 3.5. Then there exists a constant $c > 0$ (depending on α, $C _ { \perp }$ , and $d )$ such that $\| w ( t ) - \widehat { w } \| _ { 2 } \geq c$ for every $\widehat { w } \in \mathcal { S } _ { \perp }$ and $0 \leq t < T _ { \operatorname* { m a x } }$

Remark 4.7. The theorem first gives the comparison estimate

$$
| z _ { 1 , j } ( t ) - z _ { 2 , j } ( t ) | \leq C _ { \perp } | z _ { 1 , 2 } ( t ) - z _ { 2 , 2 } ( t ) | , \qquad j \geq 3 , 0 \leq t < T _ { \operatorname* { m a x } } .
$$

This estimate keeps the trajectory away from the out-of-plane saddle family, whose saddles have zero planar split and nonzero out-of-plane split. The opposite signs of the planar splitting coordinates also rule out convergence to the in-plane saddle families; see Lemma F.3. Combining this deterministic saddle exclusion with the zero-weight avoidance and trajectory-convergence results used in Theorem 4.3 gives global convergence for Lebesgue-almost every initialization satisfying Assumption 4.5, without invoking the stable-manifold saddle-avoidance step; see Corollary F.4.

For independent Gaussian initialization $w _ { i } ( 0 ) \sim \mathcal { N } ( 0 , \sigma ^ { 2 } I _ { d } ) , \thinspace i = 1$ , 2, the coordinates $z _ { 1 , 2 } ( 0 )$ and $z _ { 2 , 2 } ( 0 )$ are independent centered Gaussians, so the sign condition of Assumption 4.5 holds with probability $1 / 2$ . Since $z _ { 1 , 2 } ( 0 )$ and $z _ { 2 , 2 } ( 0 )$ are almost surely nonzero, the domination condition holds almost surely with $C _ { \perp } = \operatorname* { m a x } \{ | z _ { i , j } ( 0 ) | / | z _ { i , 2 } ( 0 ) | : i = 1 , 2 , 3 \leq j \leq d \}$ when $d \geq 3 ;$ when $d = 2$ there are no out-of-plane coordinates and any $C _ { \perp } > 0$ works. Thus the theorem applies with probability $1 / 2$ , with a constant $C _ { \perp }$ that depends on the initialization.

## 4.2.3 Logarithmic escape under structured initialization

Phase 1 explains how small initializations reach a neighborhood of the bisector saddle. The results above then describe the subsequent dynamics qualitatively: almost every trajectory converges to a global minimum, while under Assumption 4.5 the out-of-plane coordinates remain controlled by the planar splitting coordinate, ruling out convergence to out-of-plane saddles. Neither result, however, quantifies how long symmetry breaking takes. We now study this local time scale under a structured initialization condition, which holds with constant probability at small random initialization.

We use the coordinates $z _ { i , j }$ of Section 4.2.2 and write $\mu _ { \alpha }   : =   2 \sin ( \alpha / 2 ) / ( \pi r _ { s } )$ for the planar escape rate from Lemma 4.4. For $\varepsilon > 0$ , let

$$
T _ { \varepsilon } : = \operatorname* { i n f } \bigg \{ t \geq 0 : \sum _ { i = 1 } ^ { 2 } \sum _ { j = 2 } ^ { d } z _ { i , j } ( t ) ^ { 2 } \geq \varepsilon ^ { 2 } \bigg \} .
$$

be the first time the total squared distance of the student weights from the bisector axis reaches $\varepsilon ^ { 2 }$ The next theorem shows that $T _ { \varepsilon }$ is governed by the initial planar splitting and, up to a bounded error, depends logarithmically on $a _ { \mathrm { i n i t } }$ and $r _ { \mathrm { i n i t } }$

Theorem 4.8 (Logarithmic escape governed by the initial planar splitting). Fix $\alpha \in ( 0 , \pi / 2 ]$ and an absolute constant $C > 1$ . For every sufficiently small $\varepsilon > 0$ , there are constants $c \in ( 0 , 1 )$ and $K < \infty$ , depending only on $\alpha , C , \varepsilon ,$ such that the following holds for every $d \geq 2$ Consider the gradient flow in (2.2) from a C-balanced initialization (see $( 2 . 6 ) )$ satisfying

$$
r _ { \operatorname * { i n i t } } \sqrt { d } \leq c , \qquad r _ { \operatorname * { i n i t } } \sqrt { d } \left( 1 + \operatorname { l o g } \frac { \sqrt { d } } { r _ { \operatorname * { i n i t } } } + \operatorname { l o g } d \right) \leq c .
$$

Assume also that

$$
a _ { \operatorname { i n i t } } \geq \frac { r _ { \operatorname { i n i t } } } { C \sqrt { d } } , \qquad z _ { 1 , 1 } ( 0 ) , z _ { 2 , 1 } ( 0 ) > 0 , \qquad z _ { 1 , 2 } ( 0 ) z _ { 2 , 2 } ( 0 ) < 0 .
$$

Then $T _ { \varepsilon }$ is finite and satisfies

$$
\left| T _ { \varepsilon } - \frac { 1 } { \mu _ { \alpha } } \operatorname { l o g } \frac { r _ { \operatorname { i n i t } } ^ { \mu _ { \alpha } } } { a _ { \operatorname { i n i t } } } \right| \leq K .
$$

The proof is in Appendix H.2.

Remark 4.9 (Dimension dependence and i.i.d. initialization). When the initial planar splitting is of the size of a single coordinate, that is, $a _ { \operatorname { i n i t } } \asymp r _ { \operatorname { i n i t } } / \sqrt { d } ,$ the theorem gives

$$
T _ { \varepsilon } = \left( \mu _ { \alpha } ^ { - 1 } - 1 \right) \operatorname { l o g } \frac { 1 } { r _ { \operatorname* { i n i t } } } + \frac { 1 } { 2 \mu _ { \alpha } } \operatorname { l o g } d + O ( 1 ) .
$$

For example, if $r _ { \mathrm { i n i t } } = d ^ { - \gamma }$ for a fixed $\gamma > 1 / 2$ , then the two upper bounds on $r _ { \mathrm { i n i t } }$ in the theorem hold for all sufficiently large $d ,$ and $T _ { \varepsilon } = \Theta ( \log d )$

Independent Gaussian initialization is a natural example. If $w _ { i } ( 0 ) \sim \mathcal { N } ( 0 , \sigma ^ { 2 } I _ { d } )$ independently for $i = 1 , 2$ , then with constant probability the initialization satisfies the other conditions of Theorem 4.8, namely C-balance, $a _ { \operatorname { i n i t } } \geq r _ { \operatorname { i n i t } } / ( C \sqrt { d } )$ and the sign conditions, and

$$
r _ { \operatorname { i n i t } } \asymp \sigma \sqrt { d } , \qquad a _ { \operatorname { i n i t } } \asymp \sigma \asymp \frac { r _ { \operatorname { i n i t } } } { \sqrt { d } } .
$$

On this event, for $0 < \sigma \leq 1$ , the two upper bounds on $r _ { \mathrm { i n i t } }$ hold once σd $l { \bigl ( } 1 + \log ( 1 / \sigma ) + \log d { \bigr ) }$ is sufficiently small, and the theorem gives

$$
T _ { \varepsilon } = \left( \mu _ { \alpha } ^ { - 1 } - 1 \right) \operatorname { l o g } \frac { 1 } { \sigma } + \frac { 1 } { 2 } \operatorname { l o g } d + O _ { \alpha , C , \varepsilon } ( 1 ) .
$$

If $\sigma = d ^ { - \beta }$ for a fixed $\beta > 1$ , then these bounds hold for all sufficiently large $d ,$ and $T _ { \varepsilon } = \Theta ( \log d )$

Empirical validation. The calculation above shows that a planar splitting of the size of a single coordinate contributes an explicit logarithmic term in $d ;$ for Gaussian initialization at fixed σ, the formula suggests a slope of $1 / 2$ with respect to log d. The random-initialization experiments in Figure 2 support this prediction: across the tested values of $\alpha ,   T _ { \varepsilon }$ grows approximately linearly with log $d ,$ while $T _ { \mathrm { g l o b a l } } - T _ { \varepsilon }$ remains nearly constant. This suggests a two-stage picture in which the ambient dimension primarily affects the time needed to break the bisector symmetry, whereas the subsequent descent to a global minimizer occurs on an essentially dimension-independent time scale.

![](images/page_13_chart_1.jpg)

![](images/page_13_chart_2.jpg)

![](images/page_13_chart_3.jpg)

ambient dimension d

![](images/page_13_chart_5.jpg)

Figure 2: Escape time $T _ { \varepsilon }$ and global-convergence time $T _ { \mathrm { g l o b a l } }$ vs. ambient dimension $d ,$ one panel per $\alpha ,$ for random initialization at fixed $\sigma = 1 0 ^ { - 4 }$ . Each point is the mean over 5 seeds, and error bars are ±1 $\mathrm { s . d . }$ The time $T _ { \varepsilon }$ is when the total squared distance of the two student weights from the bisector axis, $\textstyle \sum _ { i = 1 } ^ { 2 } \sum _ { j = 2 } ^ { d } z _ { i , j } ( t ) ^ { 2 }$ , first reaches $\varepsilon ^ { 2 } \; ( \varepsilon = 0 . 1 ) ;   T _ { \mathrm { g l o b a l } }$ is when the student state first reaches distance 0.05 from the global minimizer set. Dashed lines are log-d fits; fitted slopes $\in [ 0 . 4 8 , 0 . 5 5 ]$ match the $\frac { 1 } { 2 }$ log d prediction above, and the gap $T _ { \mathrm { g l o b a l } } - T _ { \varepsilon }$ shown in the panel titles is almost d-independent.

## 5 Conclusion

We studied population gradient flow for a two-neuron ReLU teacher-student model, a minimal multi-index setting that already shows staged high-dimensional feature learning. The loss has no spurious local minima with both student weights nonzero, but it contains a bisector saddle that organizes training. From small initialization, gradient flow first learns the easy bisector direction, then escapes along the harder splitting direction. The logarithmic escape time identifies where dimension enters: in the leap-2 symmetry-breaking phase, rather than in the final descent after specialization begins. Several directions remain open, including: (i) obtaining an end-to-end escapetime analysis from random initialization with high probability; (ii) extending the landscape and dynamical characterization to other teacher-student settings and high-leap multi-index functions.

## Acknowledgements

The authors thank Margalit Glasgow, Jason D. Lee, and Theodor Misiakiewicz for discussions and feedback. ChatGPT and Claude were used to polish the writing, to check and reorganize proofs, and to produce figures from the numerical experiments.

## References

Abbe, E., Boix-Adserà, E. and Misiakiewicz, T. (2022). The merged-staircase property: a necessary and nearly sufficient condition for SGD learning of sparse functions on two-layer neural networks. In Conference on Learning Theory. PMLR.

Abbe, E., Boix-Adserà, E. and Misiakiewicz, T. (2023). SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics. In The Thirty Sixth Annual Conference on Learning Theory. PMLR.

Akiyama, S. and Suzuki, T. (2021). On learnability via gradient method for two-layer ReLU neural networks in teacher-student setting. In International Conference on Machine Learning.

Ba, J., Erdogdu, M. A., Suzuki, T., Wang, Z., Wu, D. and Yang, G. (2022). High-dimensional asymptotics of feature learning: How one gradient step improves the representation. Advances in Neural Information Processing Systems 35 37932–37946.

Bah, B., Rauhut, H., Terstiege, U. and Westdickenberg, M. (2022). Learning deep linear neural networks: Riemannian gradient flows and convergence to global minimizers. Information and Inference: A Journal of the IMA 11 307–353.

Ben Arous, G., Erdogdu, M. A., Vural, N. M. and Wu, D. (2025). Learning quadratic neural networks in high dimensions: SGD dynamics and scaling laws. Advances in Neural Information Processing Systems 38 162874–162961.

Ben Arous, G., Gerbelot, C. and Piccolo, V. (2026). Stochastic gradient descent in high dimensions for multi-spiked tensor PCA. Communications on Pure and Applied Mathematics 79 2291–2369.

Ben Arous, G., Gheissari, R. and Jagannath, A. (2021). Online stochastic gradient descent on non-convex losses from high-dimensional inference. Journal of Machine Learning Research 22 1–51.

Biehl, M., Riegler, P. and Wöhler, C. (1996). Transient dynamics of on-line learning in two-layered neural networks. Journal of Physics A: Mathematical and General 29 4769–4780.

Bietti, A., Bruna, J. and Pillaud-Vivien, L. (2025). On learning Gaussian multi-index models with gradient flow part I: General properties and two-timescale learning. Communications on Pure and Applied Mathematics 78 2354–2435.

Bietti, A., Bruna, J., Sanford, C. and Song, M. J. (2022). Learning single-index models with shallow neural networks. Advances in neural information processing systems 35 9768–9783.

Bolte, J., Daniilidis, A. and Lewis, A. (2007). The Łojasiewicz inequality for nonsmooth subanalytic functions with applications to subgradient dynamical systems. SIAM Journal on Optimization 17 1205–1223.

Boursier, E., Pillaud-Vivien, L. and Flammarion, N. (2022). Gradient flow dynamics of shallow ReLU networks for square loss and orthogonal inputs. Advances in Neural Information Processing Systems 35 20105–20118.

Chizat, L. (2022). Sparse optimization on measures with over-parameterized gradient descent. Mathematical Programming 194 487–532.

Chizat, L., Oyallon, E. and Bach, F. (2019). On lazy training in differentiable programming. Advances in neural information processing systems 32.

Damian, A., Lee, J. and Soltanolkotabi, M. (2022). Neural networks can learn representations with gradient descent. In Conference on Learning Theory. PMLR.

Damian, A., Nichani, E., Ge, R. and Lee, J. D. (2023). Smoothing the landscape boosts the signal for SGD: Optimal sample complexity for learning single index models. Advances in Neural Information Processing Systems 36 752–784.

Dandi, Y., Krzakala, F., Loureiro, B., Pesce, L. and Stephan, L. (2024). How two-layer neural networks learn, one (giant) step at a time. Journal of Machine Learning Research 25 1–65.

Dudeja, R. and Hsu, D. (2018). Learning single-index models in Gaussian space. In Conference On Learning Theory. PMLR.

Fukumizu, K. and Amari, S.-i. (2000). Local minima and plateaus in hierarchical structures of multilayer perceptrons. Neural networks 13 317–327.

Ge, R., Ren, Y., Wang, X. and Zhou, M. (2021). Understanding deflation process in overparametrized tensor decomposition. Advances in Neural Information Processing Systems 34 1299–1311.

Glasgow, M. (2024). SGD finds then tunes features in two-layer neural networks with near-optimal sample complexity: A case study in the XOR problem. In The Twelfth International Conference on Learning Representations.

Goldt, S., Advani, M. S., Saxe, A. M., Krzakala, F. and Zdeborová, L. (2020). Dynamics of stochastic gradient descent for two-layer neural networks in the teacher-student setup. Journal of Statistical Mechanics: Theory and Experiment 124010.

Hirsch, M. W., Pugh, C. C. and Shub, M. (1977). Invariant Manifolds, vol. 583 of Lecture Notes in Mathematics. Springer.

Huang, J., Loureiro, B. and Sarao Mannelli, S. (2026). Sharp description of local minima in the loss landscape of high-dimensional two-layer ReLU neural networks. In Proceedings of the 43rd International Conference on Machine Learning.

Lee, J. D., Oko, K., Suzuki, T. and Wu, D. (2024). Neural network learns low-dimensional polynomials with SGD near the information-theoretic limit. Advances in Neural Information Processing Systems 37 58716–58756.

Li, Y., Ma, T. and Zhang, H. R. (2020). Learning over-parametrized two-layer neural networks beyond NTK. In Conference on learning theory. PMLR.

Martin, S., Bach, F. and Biroli, G. (2024). On the impact of overparameterization on the training of a shallow neural network in high dimensions. In International Conference on Artificial Intelligence and Statistics. PMLR.

Min, H., Zhu, Z. and Vidal, R. (2025). Neural collapse under gradient flow on shallow ReLU networks for orthogonally separable data. Advances in Neural Information Processing Systems 38 105551–105590.

Oko, K., Song, Y., Suzuki, T. and Wu, D. (2024). Learning sum of diverse features: computational hardness and efficient gradient-based training for ridge combinations. In The Thirty Seventh Annual Conference on Learning Theory. PMLR.

Oostwal, E., Straat, M. and Biehl, M. (2021). Hidden unit specialization in layered neural networks: ReLU vs. sigmoidal activation. Physica A: Statistical Mechanics and its Applications 564 125517.

Ren, Y. and Lee, J. D. (2025). Learning orthogonal multi-index models: A fine-grained information exponent analysis. Advances in Neural Information Processing Systems 38 183843–183894.

Ren, Y., Nichani, E., Wu, D. and Lee, J. D. (2025). Emergence and scaling laws in SGD learning of shallow neural networks. Advances in Neural Information Processing Systems 38 42829–42911.

Riegler, P. and Biehl, M. (1995). On-line backpropagation in two-layered neural networks. Journal of Physics A: Mathematical and General 28 L507–L513.

Saad, D. and Solla, S. A. (1995). On-line learning in soft committee machines. Physical Review E 52 4225–4243.

Safran, I. and Shamir, O. (2018). Spurious local minima are common in two-layer ReLU neural networks. In International conference on machine learning. PMLR.

Safran, I. M., Yehudai, G. and Shamir, O. (2021). The effects of mild over-parameterization on the optimization landscape of shallow ReLU neural networks. In Conference on Learning Theory. PMLR.

Şimşek, B., Bendjeddou, A. and Hsu, D. (2025). Learning Gaussian multi-index models with gradient flow: Time complexity and directional convergence. In Proceedings of The 28th International Conference on Artificial Intelligence and Statistics, vol. 258 of Proceedings of Machine Learning Research. PMLR.

Soltanolkotabi, M. (2017). Learning ReLUs via gradient descent. Advances in neural information processing systems 30.

Sumner, J. S., Jagers, A. A., Vowe, M. and Anglesio, J. (1991). Inequalities involving trigonometric functions. The American Mathematical Monthly 98 264–267.

Tian, Y. (2017). An analytical formula of population gradient for two-layered ReLU network and its applications in convergence and critical point analysis. In International Conference on Machine Learning.

Wang, M. and Ma, C. (2023). Understanding multi-phase optimization dynamics and rich nonlinear behaviors of ReLU networks. Advances in Neural Information Processing Systems 36 35654–35747.

Wu, C., Luo, J. and Lee, J. D. (2018). No spurious local minima in a two hidden unit ReLU network. In International Conference on Learning Representations, Workshop Track.

Xu, W. and Du, S. (2023). Over-parameterization exponentially slows down gradient descent for learning a single neuron. In The Thirty Sixth Annual Conference on Learning Theory. PMLR.

Yehudai, G. and Shamir, O. (2020). Learning a single neuron with gradient methods. In Conference on Learning Theory. PMLR.

Zhang, B., Wang, Z., Fu, H. and Lee, J. D. (2026). Neural networks learn generic multi-index models near information-theoretic limit. In The Fourteenth International Conference on Learning Representations.

Zhou, M., Ge, R. and Jin, C. (2021). A local convergence theory for mildly over-parameterized two-layer neural network. In Conference on Learning Theory. PMLR.

Zhu, Z., Liu, F. and Cevher, V. (2025). How gradient descent balances features: A dynamical analysis for two-layer neural networks. In The Thirteenth International Conference on Learning Representations.

## Contents

- 1 Introduction
- 1.1 Our contributions . 2
- 1.2 Further related work
- 2 Preliminary 3
- 2.1 Problem setup 4
- 2.2 Leap complexity of the teacher
- 3 Landscape analysis 5
- 3.1 Warm-up: landscape of the correlation loss 5
- 3.2 Landscape of the squared loss 6
- 3.2.1 Step 1: reduce to three dimensions 8
- 3.2.2 Step 2: reduce the nonplanar case to two dimensions 8
- 3.2.3 Step 3: solve the 2D cases 8
- 4 Training dynamics 9
- 4.1 Phase 1: alignment with the bisector 9
- 4.2 Phase 2: escape from the bisector saddle . 11
- 4.2.1 Escape directions near the bisector saddle 11
- 4.2.2 Exclusion of out-of-plane saddles 12
- 4.2.3 Logarithmic escape under structured initialization 13
- 5 Conclusion 14
- A Technical lemmas 21
- A.1 Gaussian ReLU kernel 21
- A.2 Closed-form loss and gradient flow 24
- A.3 Hessian of the population loss 25
- A.4 Proof of Proposition 2.1 26
- B Correlation-loss landscape 27
- B.1 Reduction to one student in span{v<sub>1</sub>, . . . , v<sub>k</sub>} 27
- B.2 The case $\alpha \leq \pi / 2$ 28
- B.3 The case $k = 2$ and α > π/2 32
- B.4 Proof of Theorem 3.1 33
- C Squared-loss landscape 33
- C.1 Stationarity and dimension reduction 33
- C.1.1 Stationary equations . 33
- C.1.2 Uniqueness of the out-of-plane root 33
- C.1.3 Reduction to three dimensions 35
- C.2 Three-dimensional symmetry reduction 35
- C.2.1 The teacher force . 35
- C.2.2 Elimination of the splitting coordinate 36
- C.3 Out-of-plane stationary points 37
- C.3.1 A scalar inequality 38
- C.3.2 Mirror symmetry 40

- C.3.3 Exact scalar characterization 43
- C.3.4 Negative curvature 44
- C.4 In-plane stationary points 44
- C.4.1 Coordinates in the teacher plane 44
- C.4.2 Stationary points above the angle threshold 46
- C.4.3 Classification up to the angle threshold 47
- C.5 Completion of the squared-loss landscape theorem 52
- D Global convergence and boundary avoidance 53
- D.1 Almost-everywhere avoidance of zero weights 53
- D.1.1 Polar coordinates near $\{ w _ { 1 } = 0 \}$ 53
- D.1.2 Equilibria of X with r1 = 0 54
- D.1.3 The equilibria (0, −v1, v2) and $( 0 , - v _ { 2 } , v _ { 1 } )$ 56
- D.1.4 Avoidance of ∂Ω 62
- D.2 Saddle avoidance and global convergence 63
- E Approach to the bisector saddle 64
- E.1 Norm bounds 64
- E.2 Alignment with the bisector and balance of the norms 65
- E.3 Proofs of Lemma 4.1 and Corollary 4.2 68
- F Exclusion of saddles and global convergence 70
- G Approach to the bisector saddle under structured initialization 72
- G.1 Coordinates and estimates near the bisector 72
- G.2 Alignment with the bisector 76
- G.3 Growth of the bisector coordinates up to rs/2 78
- G.4 Entry into a neighborhood of the bisector saddle 79
- H Logarithmic escape from the bisector saddle 82
- H.1 Hessian at the bisector saddle 82
- H.2 Proof of Theorem 4.8 82

## A Technical lemmas

This appendix collects the lemmas used in the landscape and training-dynamics proofs. Throughout this appendix, unless stated otherwise, $v _ { 1 } , v _ { 2 } \in \mathbb { R } ^ { d }$ are unit teacher directions with $\alpha = \angle ( v _ { 1 } , v _ { 2 } ) \in$ $( 0 , \pi / 2 ]$ , and the angle notation $\theta _ { i j }$ and $\gamma$ follows the convention in (2.7). Whenever directions or angles of student weights are used, the corresponding weights are assumed to be nonzero.

## A.1 Gaussian ReLU kernel

We first recall the Gaussian ReLU kernel identity from Safran and Shamir (2018). For nonzero $u , v \in \mathbb { R } ^ { d }$ , let $\theta _ { u , v } : = \angle ( u , v )$ . Then

$$
\mathbb { E } _ { x \sim \mathcal { N } ( 0 , I _ { d } ) } \big [ \phi ( \langle u , x \rangle ) \phi ( \langle v , x \rangle ) \big ] = \| u \| _ { 2 } \| v \| _ { 2 } \mathop { l } ( \theta _ { u , v } ) ,\tag{A.1a}
$$

$$
l ( \theta ) : = \frac { ( \pi - \theta ) \cos \theta + \sin \theta } { 2 \pi } , \qquad \theta \in [ 0 , \pi ] .\tag{A.1b}
$$

Lemma A.1 (Regularity of L and continuation of gradient flow). The Gaussian ReLU kernel in (A.1a) is $\mathit { j o i n t l y } \; C ^ { 2 }$ in its two nonzero vector arguments, including at aligned and antipodal directions. Consequently, the population loss $L$ is $C ^ { 2 }$ on the open set where both student weights are nonzero. On this set, gradient flow has a unique local solution, and any solution that stays in a compact subset of this set on $[ 0 , T )$ , with $T < \infty ,$ , extends beyond T.

Proof of Lemma A.1. Write

$$
\mathcal { U } = ( \mathbb { R } ^ { d } \setminus \{ 0 \} ) ^ { 2 } , \qquad K ( u , v ) = \| u \| _ { 2 } \| v \| _ { 2 } \mathop { l } ( \angle ( u , v ) ) .
$$

For $( u , v ) \in \mathcal { U }$ , write

$$
c = \langle \bar { u } , \bar { v } \rangle , \quad z = \bar { u } - c \bar { v } , \quad \tau = \| z \| _ { 2 } = \sqrt { 1 - c ^ { 2 } } .
$$

When $|c| < 1,   K(u, v) = \|u\|_2 \|v\|_2$ l(arccos c) is smooth. Near $c = \pm 1$ , the sign of $c$ is fixed and

$$
\begin{aligned} { \theta = \angle ( u , v ) } & { { } =  \begin{cases} { \operatorname { a r c s i n } \tau , } & { c > 0 , } \\ { \pi - \operatorname { a r c s i n } \tau , } & { c < 0 , } \\ \end{cases}  } \\ { l ( \theta ) } & { { } =  \begin{cases} { c / 2 + F ( \tau ) , } & { c > 0 , } \\ { F ( \tau ) , } & { c < 0 , } \\ \end{cases}  \qquad F ( \tau ) = \frac { \tau - \sqrt { 1 - \tau ^ { 2 } } \operatorname { a r c s i n } \tau } { 2 \pi } . } \\ \end{aligned}
$$

The function F is odd and analytic near zero, with

$$
\arcsin \tau = \tau + \frac { \tau ^ { 3 } } { 6 } + \frac { 3 \tau ^ { 5 } } { 4 0 } + O ( \tau ^ { 7 } ) ,
$$

$$
\sqrt { 1 - \tau ^ { 2 } } = 1 - \frac { \tau ^ { 2 } } { 2 } - \frac { \tau ^ { 4 } } { 8 } + O ( \tau ^ { 6 } ) ,
$$

$$
F ( \tau ) = \frac { \tau ^ { 3 } } { 6 \pi } + \frac { \tau ^ { 5 } } { 1 5 \pi } + O ( \tau ^ { 7 } ) = \tau ^ { 3 } \psi ( \tau ^ { 2 } ) ,
$$

where $\psi$ is analytic near zero and $\psi ( 0 ) = 1 / ( 6 \pi )$

For $H ( z ) = \| z \| _ { 2 } ^ { 3 }$ and $z \neq 0$ ,

$$
\nabla H ( z ) = 3 \| z \| _ { 2 } z ,
$$

$$
\nabla ^ { 2 } H ( z ) = 3 \| z \| _ { 2 } I _ { d } + \frac { 3 z z ^ { \top } } { \| z \| _ { 2 } } , \quad \| \nabla ^ { 2 } H ( z ) \| _ { \operatorname { o p } } \leq 6 \| z \| _ { 2 } .
$$

At zero,

$$
\frac { | H ( z ) - H ( 0 ) | } { \| z \| _ { 2 } } = \| z \| _ { 2 } ^ { 2 } \longrightarrow 0 , \qquad \frac { \| \nabla H ( z ) \| _ { 2 } } { \| z \| _ { 2 } } = 3 \| z \| _ { 2 } \longrightarrow 0 .
$$

Thus $\nabla H ( 0 ) = 0$ and $\nabla ^ { 2 } H ( 0 ) = 0$ , and $\nabla ^ { 2 } H ( z ) \to \nabla ^ { 2 } H ( 0 ) { \mathrm { ~ a s ~ } } z \to 0$ . Hence $H \in C ^ { 2 } ( \mathbb { R } ^ { d } )$ , and $F ( \| z \| _ { 2 } ) = \widetilde { H } ( z ) \psi ( \| z \| _ { 2 } ^ { 2 } )$ is $C ^ { 2 }$ near 0. Since $c ,   z ,   \| u \| _ { 2 }$ , and $\| v \| _ { 2 }$ depend smoothly on $( u , v ) \in \mathcal { U }$ the two endpoint formulas give $K \in C ^ { 2 } ( \mathcal { U } )$ . Since

$$
L ( w _ { 1 } , w _ { 2 } ) = \frac { 1 } { 2 } \sum _ { i , j = 1 } ^ { 2 } K ( w _ { i } , w _ { j } ) - \sum _ { i , j = 1 } ^ { 2 } K ( w _ { i } , v _ { j } ) + \frac { 1 } { 2 } \sum _ { i , j = 1 } ^ { 2 } K ( v _ { i } , v _ { j } ) ,
$$

it follows that $L   \in   C ^ { 2 } ( \mathcal { U } )$ and $- \nabla L   \in   C ^ { 1 } ( \mathcal { U } )$ . Local existence and uniqueness follow from the Picard–Lindelöf theorem. For continuation, suppose that $w ( [ 0 , T ) ) \subset \mathcal { Q }$ for some $T < \infty$ and some compact set $Q \subset \mathcal { U }$ , and let $B _ { \mathcal { Q } } = \operatorname { m a x } _ { w \in \mathcal { Q } } \| \nabla L ( w ) \| _ { 2 } < \infty$ . For $0 \leq s < t < T$ ,

$$
\| w ( t ) - w ( s ) \| _ { 2 } \leq \int _ { s } ^ { t } \| \nabla L ( w ( a ) ) \| _ { 2 } \operatorname { d }  a \leq B _ { \mathcal { Q } } ( t - s ) .
$$

Therefore the limit $\begin{array} { r } { w _ { T } = \operatorname* { l i m } _ { t \uparrow T } w ( t ) } \end{array}$ exists and lies in $Q \subset \mathcal { U }$ . The local solution starting at w<sub>T</sub> extends w beyond T. ■

Lemma A.2 (Monotonicity and bounds for l). The function l defined in (A.1b) is strictly decreasing on $[ 0 , \pi ]$ and satisfies $0 \leq l ( \theta ) \leq 1 / 2$ for every $\theta \in [ 0 , \pi ]$

Proof of Lemma A.2. Differentiating gives

$$
l ^ { \prime } ( \theta ) = - \frac { ( \pi - \theta ) \sin \theta } { 2 \pi } ,\tag{A.2}
$$

which is negative for $\theta \in ( 0 , \pi )$ . Hence l is strictly decreasing on $[ 0 , \pi ]$ . The endpoint values $l ( 0 ) = 1 / 2$ and $l ( \pi ) = 0$ give the claimed bounds. ■

Lemma A.3 (Bounds on $l ( \theta _ { 1 } ) + l ( \theta _ { 2 } ) )$ . Let $u \in \mathbb { R } ^ { d }$ be nonzero and write $\theta _ { j } : = \angle ( u , v _ { j } )$ for $j = 1 , 2$ Then

$$
2 l \left( \pi - \frac { \alpha } { 2 } \right) \leq l ( \theta _ { 1 } ) + l ( \theta _ { 2 } ) \leq 2 l \left( \frac { \alpha } { 2 } \right) .
$$

Moreover, equality in the upper bound holds if and only if $\theta _ { 1 } = \theta _ { 2 } = \alpha / 2$

Proof of Lemma A.3. We begin with the lower bound. Set

$$
\vartheta _ { j } : = \pi - \theta _ { j } = \angle ( - \bar { u } , v _ { j } ) , \qquad j = 1 , 2 .
$$

The triangle inequality for angles gives

$$
\vartheta _ { 1 } + \vartheta _ { 2 } \geq \alpha .
$$

Write

$$
q ( x ) : = \operatorname { s i n } x - x \operatorname { c o s } x , \qquad l ( \pi - x ) = \frac { q ( x ) } { 2 \pi } , \qquad x \in [ 0 , \pi ] .
$$

Since $q ^ { \prime } ( x ) = x \sin x \geq 0$ , the function q is increasing. Let

$$
a : = \operatorname* { m i n } \{ \vartheta _ { 1 } , \alpha \} , \qquad b : = \alpha - a .
$$

Then $a , b \in [ 0 , \alpha ] ,   a + b = \alpha ,   a \leq \vartheta _ { 1 }$ , and $b \leq \vartheta _ { 2 }$ . Indeed, if $\vartheta _ { 1 } < \alpha ,$ then $b = \alpha - \vartheta _ { 1 } \leq \vartheta _ { 2 } ;$ otherwise $b = 0$ . Therefore,

$$
q ( \vartheta _ { 1 } ) + q ( \vartheta _ { 2 } ) \geq q ( a ) + q ( b ) .\tag{A.3}
$$

Moreover,

$$
q ^ { \prime \prime } ( x ) = \sin x + x \cos x \geq 0 , \qquad x \in [ 0 , \alpha ] ,
$$

because $\alpha \leq \pi / 2$ . Thus $q$ is convex on [0, α], and Jensen’s inequality yields

$$
q ( a ) + q ( b ) \geq 2 q \left( \frac { a + b } { 2 } \right) = 2 q \left( \frac { \alpha } { 2 } \right) .\tag{A.4}
$$

Combining (A.3) and (A.4) gives

$$
l ( \theta _ { 1 } ) + l ( \theta _ { 2 } ) = l ( \pi - \vartheta _ { 1 } ) + l ( \pi - \vartheta _ { 2 } ) \geq 2 l \left( \pi - \frac { \alpha } { 2 } \right) .\tag{A.5}
$$

We now prove the upper bound and identify its equality case.

Case 1: $\theta _ { 1 } , \theta _ { 2 } \in [ 0 , \alpha ]$

Define $l _ { 1 }$ on $[ 0 , \alpha ]$ by

$$
l _ { 1 } ( x ) : = l ( x ) + l ( \alpha - x ) .
$$

The triangle inequality gives $\theta _ { 2 } \geq \alpha - \theta _ { 1 }$ . Since l is decreasing,

$$
l ( \theta _ { 1 } ) + l ( \theta _ { 2 } ) \leq l ( \theta _ { 1 } ) + l ( \alpha - \theta _ { 1 } ) = l _ { 1 } ( \theta _ { 1 } ) .\tag{A.6}
$$

Differentiating (A.2) gives

$$
\begin{aligned} { 2 \pi l _ { 1 } ^ { \prime \prime } ( x ) } & { { } = \operatorname { s i n } x - ( \pi - x ) \operatorname { c o s } x + \operatorname { s i n } ( \alpha - x ) - ( \pi - \alpha + x ) \operatorname { c o s } ( \alpha - x ) } \\ { } & { { } = 2 \left( \operatorname { s i n } \frac { \alpha } { 2 } - \left( \pi - \frac { \alpha } { 2 } \right) \operatorname { c o s } \frac { \alpha } { 2 } \right) \operatorname { c o s } \left( x - \frac { \alpha } { 2 } \right) - 2 \left( x - \frac { \alpha } { 2 } \right) \operatorname { s i n } \frac { \alpha } { 2 } \operatorname { s i n } \left( x - \frac { \alpha } { 2 } \right) . } \\ \end{aligned}\tag{A.7}
$$

Because $0 < \alpha / 2 \leq \pi / 4$

$$
\tan { \frac { \alpha } { 2 } } \leq 1 < { \frac { 3 \pi } { 4 } } \leq \pi - { \frac { \alpha } { 2 } } .
$$

Hence

$$
\sin \frac{\alpha}{2} - \left( \pi - \frac{\alpha}{2} \right) \cos \frac{\alpha}{2} < 0.
$$

For $x \in [ 0 , \alpha ] ,   | x - \alpha / 2 | \leq \alpha / 2 \leq \pi / 4 ,$ 4, so

$$
\operatorname { c o s } \left( x - \frac { \alpha } { 2 } \right) > 0 , \qquad \left( x - \frac { \alpha } { 2 } \right) \operatorname { s i n } \left( x - \frac { \alpha } { 2 } \right) \geq 0 .
$$

It follows from (A.7) that $l _ { 1 } ^ { \prime \prime } ( x ) < 0 \mathrm { o n } [ 0 , \alpha ]$

The symmetry $l _ { 1 } ( x ) = l _ { 1 } ( \alpha - x )$ and strict concavity show that $l _ { 1 }$ has a unique maximum at $x = \alpha / 2$ . Therefore,

$$
l _ { 1 } ( x ) \leq l _ { 1 } \left( \frac { \alpha } { 2 } \right) = 2 l \left( \frac { \alpha } { 2 } \right) , \qquad x \in [ 0 , \alpha ] ,\tag{A.8}
$$

with equality only at $x = \alpha / 2$ . Combining (A.6) and (A.8) yields

$$
l ( \theta _ { 1 } ) + l ( \theta _ { 2 } ) \leq 2 l \left( \frac { \alpha } { 2 } \right) .
$$

If equality holds, (A.8) forces $\theta _ { 1 } = \alpha / 2$ . Equality in (A.6), together with the strict monotonicity of l, then forces $\theta _ { 2 } = \alpha - \theta _ { 1 } = \alpha / 2$ . Conversely, $\theta _ { 1 } = \theta _ { 2 } = \alpha / 2$ attains equality.

Case 2: Exactly one of $\theta _ { 1 } , \theta _ { 2 }$ lies in $( \alpha , \pi ]$ . By symmetry, assume $\theta _ { 1 } \in ( \alpha , \pi ]$ and $\theta _ { 2 } \in [ 0 , \alpha ]$ The reverse triangle inequality gives $\theta _ { 1 } - \theta _ { 2 } \leq \alpha ,$ so $\theta _ { 2 } \geq \theta _ { 1 } - \alpha$ . Monotonicity of l then gives

$$
l ( \theta _ { 1 } ) + l ( \theta _ { 2 } ) \leq l ( \theta _ { 1 } ) + l ( \theta _ { 1 } - \alpha ) \leq l ( \alpha ) + l ( 0 ) \leq 2 l \left( \frac { \alpha } { 2 } \right) .
$$

The last inequality is (A.8) evaluated at $x = 0$ . Since $\alpha / 2 > 0$ , the equality condition in (A.8) shows that this inequality is strict.

Case 3: $\theta _ { 1 } , \theta _ { 2 } \in ( \alpha , \pi ]$ . Monotonicity gives

$$
l ( \theta _ { 1 } ) + l ( \theta _ { 2 } ) \leq 2 l ( \alpha ) \leq 2 l \left( \frac { \alpha } { 2 } \right) .
$$

The second inequality is strict because l is strictly decreasing and $\alpha > 0$

Thus the upper bound holds in all three cases, with equality if and only if $\theta _ { 1 }   =   \theta _ { 2 }   =   \alpha / 2$ Together with the lower bound (A.5), this completes the proof.

## A.2 Closed-form loss and gradient flow

The identities in this subsection hold for the wider range $\alpha = \angle (v_{1},v_{2}) \in (0,\pi)$ We recall the angles $\theta _ { i j }$ and $\gamma$ from (2.7), the kernel profile l from (A.1b), and the shorthand $\theta _ { u , v } = \angle ( u , v )$ from Appendix $\mathrm { A . 1 }$ . For nonzero $u , v \in \mathbb { R } ^ { d }$ , the derivative of the Gaussian ReLU kernel with respect to its first argument is

$$
\begin{aligned} { \nabla _ { u } \mathbb { E } _ { x \sim \mathcal { N } ( 0 , I _ { d } ) } \big [ \phi ( \langle u , x \rangle ) \phi ( \langle v , x \rangle ) \big ] } & { { } = \mathbb { E } _ { x \sim \mathcal { N } ( 0 , I _ { d } ) } \big [ \operatorname { \mathbb { 1 } } ( u ^ { \top } x \geq 0 ) \phi ( \langle v , x \rangle ) x \big ] } \\ { } & { { } = \frac { \| v \| _ { 2 } \operatorname { s i n } \theta _ { u , v } } { 2 \pi } \bar { u } + \frac { \pi - \theta _ { u , v } } { 2 \pi } v . } \\ \end{aligned}\tag{A.9}
$$

The Lipschitz continuity of ReLU and Gaussian integrability justify differentiating under the expectation. The hyperplane $\{ x : u ^ { \top } x = 0 \}$ has Gaussian measure zero, so using either $>   \mathrm { o r } \geq$ in the indicator gives the same expectation.

Expanding the squared residual and applying (A.1a) to each student–student, teacher–teacher, and student–teacher pair gives, for nonzero $w _ { 1 } , w _ { 2 }$

$$
\begin{aligned} { L ( w _ { 1 } , w _ { 2 } ) } & { { } = \frac { 1 } { 2 } \mathbb { E } _ { x \sim \mathcal { N } ( 0 , I _ { d } ) } \left[ \big ( \phi ( \langle w _ { 1 } , x \rangle ) + \phi ( \langle w _ { 2 } , x \rangle ) - \phi ( \langle v _ { 1 } , x \rangle ) - \phi ( \langle v _ { 2 } , x \rangle ) \big ) ^ { 2 } \right] } \\ { } & { { } = \frac { 1 } { 4 } \big ( \| w _ { 1 } \| _ { 2 } ^ { 2 } + \| w _ { 2 } \| _ { 2 } ^ { 2 } \big ) + \| w _ { 1 } \| _ { 2 } \| w _ { 2 } \| _ { 2 } l ( \gamma ) - \sum _ { i = 1 } ^ { 2 } \| w _ { i } \| _ { 2 } \sum _ { j = 1 } ^ { 2 } l ( \theta _ { i j } ) + l ( \alpha ) + \frac { 1 } { 2 } . } \\ \end{aligned}\tag{A.10}
$$

Since l is bounded by Lemma A.2, the right-hand side of (A.10) extends continuously to all $w _ { 1 } , w _ { 2 } \in \mathbb { R } ^ { d }$ if every term carrying a factor $\| w _ { i } \| _ { 2 }$ with $w _ { i } = 0$ is set to zero. We use (A.10) with this convention whenever one or both student weights vanish.

On the domain $w _ { 1 } , w _ { 2 } \neq 0$ , applying (A.9) to the student–teacher and student–student terms in the gradient flow (2.2) gives

$$
\frac { \operatorname { d }  { w } _ { 1 } } { \operatorname { d } t } = \frac { 1 } { 2 \pi } \big ( ( \pi - \theta _ { 1 1 } ) v _ { 1 } + ( \pi - \theta _ { 1 2 } ) v _ { 2 } + ( \operatorname { s i n } \theta _ { 1 1 } + \operatorname { s i n } \theta _ { 1 2 } ) \bar { w } _ { 1 } \big ) - \left( \frac { 1 } { 2 } + \frac { \operatorname { s i n } \gamma } { 2 \pi } \frac { \|  { w } _ { 2 } \| _ { 2 } } { \|  { w } _ { 1 } \| _ { 2 } } \right)  { w } _ { 1 } - \frac { \pi - \gamma } { 2 \pi }  { w } _ { 2 } ,\tag{A.11}
$$

$$
\frac { \operatorname { d }  { w } _ { 2 } } { \operatorname { d } t } = \frac { 1 } { 2 \pi } \big ( ( \pi - \theta _ { 2 1 } ) v _ { 1 } + ( \pi - \theta _ { 2 2 } ) v _ { 2 } + ( \operatorname { s i n } \theta _ { 2 1 } + \operatorname { s i n } \theta _ { 2 2 } ) \bar { w } _ { 2 } \big ) - \frac { \pi - \gamma } { 2 \pi } w _ { 1 } - \left( \frac { 1 } { 2 } + \frac { \operatorname { s i n } \gamma } { 2 \pi } \frac { \| w _ { 1 } \| _ { 2 } } { \| w _ { 2 } \| _ { 2 } } \right) w _ { 2 } .\tag{A.12}
$$

Lemma A.4 (Direction and norm equations). Let $w ( t )   =   ( w _ { 1 } ( t ) , w _ { 2 } ( t ) )$ solve the gradient flow (2.2). At each time t for which $w _ { 1 } ( t ) , w _ { 2 } ( t ) \neq 0$ , the following identities hold:

$$
\frac { \operatorname { d }  \bar { w } _ { 1 } } { \operatorname { d }  t } = \frac { 1 } { 2 \pi \| w _ { 1 } \| _ { 2 } } ( I - \bar { w } _ { 1 } \bar { w } _ { 1 } ^ { \top } ) \big ( ( \pi - \theta _ { 1 1 } ) v _ { 1 } + ( \pi - \theta _ { 1 2 } ) v _ { 2 } - ( \pi - \gamma ) w _ { 2 } \big ) ,\tag{A.13}
$$

$$
\frac { \operatorname { d }  \bar { w } _ { 2 } } { \operatorname { d }  t } = \frac { 1 } { 2 \pi \| w _ { 2 } \| _ { 2 } } ( I - \bar { w } _ { 2 } \bar { w } _ { 2 } ^ { \top } ) \big ( ( \pi - \theta _ { 2 1 } ) v _ { 1 } + ( \pi - \theta _ { 2 2 } ) v _ { 2 } - ( \pi - \gamma ) w _ { 1 } \big ) ,\tag{A.14}
$$

$$
\frac { \operatorname { d } \lVert w _ { 1 } \rVert _ { 2 } } { \operatorname { d } t } = \frac { 1 } { 2 \pi } \big ( \operatorname { s i n } \theta _ { 1 1 } + \operatorname { s i n } \theta _ { 1 2 } + ( \pi - \theta _ { 1 1 } ) \operatorname { c o s } \theta _ { 1 1 } + ( \pi - \theta _ { 1 2 } ) \operatorname { c o s } \theta _ { 1 2 } \big )
$$

$$
{ } - \frac { 1 } { 2 } \| w _ { 1 } \| _ { 2 } - \frac { \operatorname { s i n } \gamma + ( \pi - \gamma ) \operatorname { c o s } \gamma } { 2 \pi } \| w _ { 2 } \| _ { 2 } ,\tag{A.15}
$$

$$
\begin{aligned} { \frac { \operatorname { d } \lVert w _ { 2 } \rVert _ { 2 } } { \operatorname { d } t } } & { { } = \frac { 1 } { 2 \pi } \big ( \operatorname { s i n } \theta _ { 2 1 } + \operatorname { s i n } \theta _ { 2 2 } + ( \pi - \theta _ { 2 1 } ) \operatorname { c o s } \theta _ { 2 1 } + ( \pi - \theta _ { 2 2 } ) \operatorname { c o s } \theta _ { 2 2 } \big ) } \\ { } & { { } \quad - \frac { \operatorname { s i n } \gamma + ( \pi - \gamma ) \operatorname { c o s } \gamma } { 2 \pi } \lVert w _ { 1 } \rVert _ { 2 } - \frac { 1 } { 2 } \lVert w _ { 2 } \rVert _ { 2 } . } \\ \end{aligned}\tag{A.16}
$$

Proof of Lemma A.4. Project (A.11) and (A.12) onto the orthogonal complement of each $\bar { w } _ { i }$ for the direction equations and onto each $\bar { w } _ { i }$ for the norm equations. ■

Lemma A.5 (Bounds on the radial velocity). Let $w ( t ) = ( w _ { 1 } ( t ) , w _ { 2 } ( t ) )$ solve the gradient flow (2.2). At each time t for which $w _ { 1 } ( t ) , w _ { 2 } ( t ) \neq 0$

$$
\frac { r _ { - } } { 2 } - \frac { \| w _ { 1 } \| _ { 2 } + \| w _ { 2 } \| _ { 2 } } { 2 } \leq \frac { \operatorname { d } \lVert w _ { i } \rVert _ { 2 } } { \operatorname { d } t } \leq 1 - \frac { \| w _ { i } \| _ { 2 } } { 2 } , \qquad i = 1 , 2 ,
$$

where r− is defined in (3.5).

Proof of Lemma A.5. By (A.1b), the norm equation (A.15) reads

$$
\frac { \mathrm { d } \| w _ { 1 } \| _ { 2 } } { \mathrm { d } t } = l ( \theta _ { 1 1 } ) + l ( \theta _ { 1 2 } ) - \frac { 1 } { 2 } \| w _ { 1 } \| _ { 2 } - l ( \gamma ) \| w _ { 2 } \| _ { 2 } .
$$

By Lemma A.3 and (3.5), $l ( \theta _ { 1 1 } ) { + } l ( \theta _ { 1 2 } ) \geq 2 l ( \pi { - } \alpha / 2 ) = r _ { - } / 2$ , and Lemma A.2 gives $l ( \theta _ { 1 1 } ) { + } l ( \theta _ { 1 2 } ) \leq 1$ and $0 \leq l ( \gamma ) \leq 1 / 2$ . These bounds give the claim for $i = 1 ;$ the case $i = 2$ follows in the same way from (A.16). ■

## A.3 Hessian of the population loss

As in Appendix A.2, we consider $\alpha \in ( 0 , \pi )$ . We recall $\theta _ { w , v } = \angle ( w , v )$ and write

$$
n _ { v , w } : = \bar { v } - \operatorname { c o s } \theta _ { w , v } \bar { w } , \qquad \bar { n } _ { v , w } : = \frac { n _ { v , w } } { \| n _ { v , w } \| _ { 2 } }
$$

for nonzero $w , v \in \mathbb { R } ^ { d }$ with $\theta _ { w , v } \in ( 0 , \pi )$

Lemma A.6 (Hessian of the population loss). For nonzero $w _ { 1 } , w _ { 2 }$ , the Hessian of the population loss $L ( w _ { 1 } , w _ { 2 } )$ has diagonal blocks

$$
\frac { \partial ^ { 2 } L } { \partial w _ { i } ^ { 2 } } = \frac { 1 } { 2 } I _ { d } + Q _ { 1 } ( w _ { i } , w _ { 3 - i } ) - Q _ { 1 } ( w _ { i } , v _ { 1 } ) - Q _ { 1 } ( w _ { i } , v _ { 2 } ) , \qquad i = 1 , 2 ,
$$

and off-diagonal blocks

$$
\frac { \partial ^ { 2 } L } { \partial w _ { i } \partial w _ { 3 - i } } = Q _ { 2 } ( w _ { i } , w _ { 3 - i } ) , \qquad i = 1 , 2 ,
$$

where

$$
Q _ { 1 } ( w , v ) = \frac { \operatorname { s i n } \theta _ { w , v } \| v \| _ { 2 } } { 2 \pi \| w \| _ { 2 } } \left( I _ { d } - \bar { w } \bar { w } ^ { \top } + \bar { n } _ { v , w } \bar { n } _ { v , w } ^ { \top } \right) ,
$$

$$
Q _ { 2 } ( w , v ) = \frac { 1 } { 2 \pi } \left( ( \pi - \theta _ { w , v } ) I _ { d } + \bar { n } _ { v , w } \bar { w } ^ { \top } + \bar { n } _ { w , v } \bar { v } ^ { \top } \right) .
$$

At collinear pairs, $Q _ { 1 }$ and $Q _ { 2 }$ are defined by continuous extension: $Q _ { 1 } ( w , v ) = 0$ when $\bar { w } = \pm \bar { v }$ , while $\begin{array} { r } { Q _ { 2 } ( w , v ) = \frac { 1 } { 2 } I _ { d } } \end{array}$ when $\bar { w } = \bar { v }$ and $Q _ { 2 } ( w , v ) = 0$ when $\bar { w } = - \bar { v }$

Proof of Lemma A.6. This is the block Hessian formula from Theorem 5 of Safran and Shamir (2018), specialized to the two-student, two-teacher loss (2.2). ■

## A.4 Proof of Proposition 2.1

We use the normalized probabilists’ Hermite polynomials from Section 2.2,

$$
h _ { k } ( x ) : = \frac { ( - 1 ) ^ { k } } { \sqrt { k ! } } e ^ { x ^ { 2 } / 2 } \frac { \mathrm { d } ^ { k } } { \mathrm { d } x ^ { k } } e ^ { - x ^ { 2 } / 2 } , \qquad k \geq 0 .
$$

Proof of Proposition 2.1. Let $a   : =   \cos ( \alpha / 2 )$ and $b   : =   \sin ( \alpha / 2 )$ . Since $\| v _ { 1 } \| _ { 2 }   =   \| v _ { 2 } \| _ { 2 }   =   1$ , the directions in (2.4) satisfy

$$
v _ { 1 } = a \bar { v } + b v _ { \Delta } , \qquad v _ { 2 } = a \bar { v } - b v _ { \Delta } .
$$

With $z _ { 1 } = \langle \bar { v } , x \rangle$ and $z _ { 2 } = \langle v _ { \Delta } , x \rangle$ as in Section 2.2,

$$
f ^ { * } ( x ) = g ( z _ { 1 } , z _ { 2 } ) : = \phi ( a z _ { 1 } + b z _ { 2 } ) + \phi ( a z _ { 1 } - b z _ { 2 } ) .
$$

We expand g as in (2.8) with $( U , W ) = ( z _ { 1 } , z _ { 2 } )$ , and write

$$
\widehat { \phi } _ { k } : = \mathbb { E } _ { G \sim \mathcal { N } ( 0 , 1 ) } [ \phi ( G ) h _ { k } ( G ) ] .
$$

Since $a ^ { 2 } + b ^ { 2 } = 1$ , the Hermite addition formula

$$
h _ { k } ( a z _ { 1 } \pm b z _ { 2 } ) = \sum _ { m + n = k } \sqrt { \frac { k ! } { m ! \: n ! } } \: a ^ { m } ( \pm b ) ^ { n } h _ { m } ( z _ { 1 } ) h _ { n } ( z _ { 2 } ) .
$$

and the orthonormality of $\{ h _ { m } ( z _ { 1 } ) h _ { n } ( z _ { 2 } ) \} _ { m , n \geq 0 }$ give

$$
\mathbb { E } [ \phi ( a z _ { 1 } \pm b z _ { 2 } ) h _ { m } ( z _ { 1 } ) h _ { n } ( z _ { 2 } ) ] = \widehat { \phi } _ { m + n } \sqrt { \frac { ( m + n ) ! } { m ! \thinspace n ! } } \thinspace a ^ { m } ( \pm b ) ^ { n } .
$$

Therefore

$$
\widehat { g } _ { m , n } = \widehat { \phi } _ { m + n } \sqrt { \frac { ( m + n ) ! } { m ! \: n ! } } \: a ^ { m } b ^ { n } \big ( 1 + ( - 1 ) ^ { n } \big ) .
$$

In particular, $\widehat { g } _ { m , 1 } = 0$ for every $m \geq 0 .$

It remains to compute $\widehat { g } _ { 1 , 0 }$ and $\widehat { g } _ { 0 , 2 }$ . Since $h _ { 1 } ( x ) = x$ and $h _ { 2 } ( x ) = ( x ^ { 2 } - 1 ) / \sqrt { 2 } ,$

$$
\widehat { \phi } _ { 1 } = \mathbb { E } [ G ^ { 2 } \mathop { \mathtt { I } } ( G > 0 ) ] = \frac { 1 } { 2 } , \qquad \widehat { \phi } _ { 2 } = \frac { 1 } { \sqrt { 2 } } \mathbb { E } [ ( G ^ { 3 } - G ) \mathop { \mathtt { I } } ( G > 0 ) ] = \frac { 1 } { 2 \sqrt { \pi } } .
$$

Thus

$$
\widehat { g } _ { 1 , 0 } = 2 \widehat { \phi } _ { 1 } a = a \neq 0 , \qquad \widehat { g } _ { 0 , 2 } = 2 \widehat { \phi } _ { 2 } b ^ { 2 } = \frac { b ^ { 2 } } { \sqrt { \pi } } \neq 0 ,
$$

where $a > 0$ and $b > 0$ because $\alpha \in ( 0 , \pi / 2 ]$ . Hence, along the ordering $z _ { 1 }$ then $z _ { 2 } .$ , the leap to $z _ { 1 }$ is 1, and the leap to z<sub>2</sub> is 2 because $\widehat { g } _ { m , 1 } = 0$ for every m while $\widehat { g } _ { 0 , 2 } \neq 0$ . The leap exponent is therefore 2. ■ Remark A.7 (Unequal output weights). The argument above uses that the two teacher neurons have equal output weights. If instead

$$
y = c _ { 1 } \phi ( \langle v _ { 1 } , x \rangle ) + c _ { 2 } \phi ( \langle v _ { 2 } , x \rangle ) , \qquad c _ { 1 } \neq c _ { 2 } ,
$$

then $y = c _ { 1 } \phi ( a z _ { 1 } + b z _ { 2 } ) + c _ { 2 } \phi ( a z _ { 1 } - b z _ { 2 } )$ , and Stein’s lemma gives

$$
\mathbb { E } [ z _ { 2 } y ] = \frac { b } { 2 } ( c _ { 1 } - c _ { 2 } ) \neq 0 .
$$

The splitting coordinate then appears at degree 1, so the leap-2 structure is specific to the symmetric teacher considered here.

## B Correlation-loss landscape

## B.1 Reduction to one student in span $\{ v _ { 1 } , \ldots , v _ { k } \}$

The correlation loss (3.2) is separable across student neurons, so it is enough to analyze one student on the unit sphere. For a single student $w \in \mathbb { S } ^ { d - 1 }$ , (A.1a) gives, with l as in (A.1b),

$$
L _ { \mathrm { c o r r } } ( w ) = - \sum _ { i = 1 } ^ { k } l ( \angle ( w , v _ { i } ) ) .
$$

We also write $g ( t ) = l ( \operatorname { a r c c o s } t )$ for $t \in [ - 1 , 1 ]$ , so that $\begin{array} { r } { L _ { \mathrm { c o r r } } ( w ) = - \sum _ { i = 1 } ^ { k } g ( \langle w , v _ { i } \rangle ) } \end{array}$ and

$$
g ( t ) = { \frac { t ( \pi - \operatorname { a r c c o s } t ) + { \sqrt { 1 - t ^ { 2 } } } } { 2 \pi } } .\tag{B.1}
$$

A direct computation gives

$$
g ^ { \prime } ( t ) = \frac { \pi - \operatorname { a r c c o s } t } { 2 \pi } , \qquad g ^ { \prime \prime } ( t ) = \frac { 1 } { 2 \pi \sqrt { 1 - t ^ { 2 } } } > 0 \quad ( t \in ( - 1 , 1 ) ) .\tag{B.2}
$$

We next compute $\langle \bar { v } , v _ { i } \rangle$ , where $\textstyle { \bar { v } }   =   \sum _ { i } v _ { i } / \| \sum _ { i } v _ { i } \| _ { 2 }$ is the direction in Theorem 3.1. Since $\langle v _ { i } , v _ { j } \rangle =$ cos α for $i \neq j$ ,

$$
\bigg \| \sum _ { i = 1 } ^ { k } v _ { i } \bigg \| _ { 2 } ^ { 2 } = k + k ( k - 1 ) \operatorname { c o s } \alpha = k ( 1 + ( k - 1 ) \operatorname { c o s } \alpha ) , \qquad \bigg \langle v _ { i } , \sum _ { j = 1 } ^ { k } v _ { j } \bigg \rangle = 1 + ( k - 1 ) \operatorname { c o s } \alpha .
$$

Therefore the angle $\rho : = \angle ( \bar { v } , v _ { i } )$ is the same for every $i ,$ with

$$
\cos \rho = { \sqrt { \frac { 1 + ( k - 1 ) \cos \alpha } { k } } } .\tag{B.3}
$$

Under the setting of Theorem 3.1, we have $1+(k-1)\cos\alpha>0;$ this is immediate when $\alpha \leq \pi / 2$ and for $k \; = \; 2$ it follows from $\alpha ~ < ~ \pi$ Since also $\alpha \; > \; 0$ , we have $\rho \; \in \; ( 0 , \pi / 2 )$ . Moreover, $L _ { \mathrm { c o r r } } ( \bar { v } ) = - k g ( \cos \rho )$

Lemma B.1 (Minimizers lie in span $\{ v _ { 1 } , \ldots , v _ { k } \} )$ . Under the setting of Theorem 3.1, every minimizer of $L _ { \mathrm { c o r r } } \quad \mathrm { \it o n } \quad \mathbb { S } ^ { d - 1 }$ lies in span $\{ v _ { 1 } , \ldots , v _ { k } \}$

Proof of Lemma B.1. Let w<sub>∗</sub> be a minimizer of $L _ { \mathrm { c o r r } }$ on the unit sphere. At a unit vector w, the gradient of (3.2) is $\begin{array} { r } { - \sum _ { i = 1 } ^ { k } g ^ { \prime } ( \langle w , v _ { i } \rangle ) v _ { i } } \end{array}$ plus a multiple of $w ,$ so the Lagrange multiplier condition gives, for some $\lambda \in \mathbb { R }$

$$
\sum _ { i = 1 } ^ { k } g ^ { \prime } ( \langle w _ { * } , v _ { i } \rangle ) v _ { i } = \lambda w _ { * } .
$$

The left-hand side lies in span $\{ v _ { 1 } , \ldots , v _ { k } \}$ , so it suffices to show that $\lambda \neq 0$ . If $\lambda = 0$ , taking the inner product with $\textstyle \sum _ { j = 1 } ^ { k } v _ { j }$ gives

$$
0 = \sum _ { i = 1 } ^ { k } g ^ { \prime } ( \langle w _ { * } , v _ { i } \rangle ) \bigg \langle v _ { i } , \sum _ { j = 1 } ^ { k } v _ { j } \bigg \rangle = ( 1 + ( k - 1 ) \operatorname { c o s } \alpha ) \sum _ { i = 1 } ^ { k } g ^ { \prime } ( \langle w _ { * } , v _ { i } \rangle ) .
$$

Because $1 + ( k - 1 )$ cos α $> 0$ and $g ^ { \prime } \geq 0$ , this forces $g ^ { \prime } ( \langle w _ { * } , v _ { i } \rangle ) = 0$ for every i. Since $g ^ { \prime } ( t ) = 0$ only at $t   =   - 1$ , we get $w _ { * }   =   - v _ { i }$ for all i, which contradicts $\alpha   >   0$ . Hence $\lambda \neq 0$ and $w _ { * } \in$ span $\{ v _ { 1 } , \ldots , v _ { k } \}$ ■

It remains to compare $L _ { \mathrm { c o r r } } ( w )$ with $L _ { \mathrm { c o r r } } ( \bar { v } )$ for unit vectors $w \in \operatorname { s p a n } \{ v _ { 1 } , \ldots , v _ { k } \}$ . We do this for $0 < \alpha \leq \pi / 2$ in Lemmas B.3 and B.4, and for $k = 2$ and $\pi / 2 < \alpha < \pi$ in Lemma B.5.

## B.2 The case $\alpha \leq \pi / 2$

For $0 < \alpha \leq \pi / 2$ and general $k ,$ we treat $\rho \geq \pi / 4$ and $\rho \leq \pi / 4$ separately. The first case relies on the following scalar inequality for g.

Lemma B.2. Let $\rho \in [ \pi / 4 , \pi / 2 )$ , and let g be as in (B.1). Then

$$
g ( y ) \leq g ( \operatorname { c o s } \rho ) + \frac { \pi - \rho } { 4 \pi \operatorname { c o s } \rho } ( y ^ { 2 } - \operatorname { c o s } ^ { 2 } \rho ) , \qquad y \in [ - 1 , 1 ] ,
$$

with equality only at $y = \cos \rho$

Proof of Lemma B.2. Write y = cos θ with $\theta \in [ 0 , \pi ]$ . Since $g ( \cos \theta ) = l ( \theta )$ , where l is defined in (A.1b), the inequality is equivalent to $R _ { \rho } ( \theta ) \geq 0$ , where

$$
R _ { \rho } ( \theta ) : = l ( \rho ) + \frac { \pi - \rho } { 4 \pi \operatorname { c o s } \rho } ( \operatorname { c o s } ^ { 2 } \theta - \operatorname { c o s } ^ { 2 } \rho ) - l ( \theta ) .
$$

Note that $R _ { \rho } ( \rho ) = 0$ . By (A.2),

$$
R _ { \rho } ^ { \prime } ( \theta ) = \frac { \operatorname { s i n } \theta } { 2 \pi } \thinspace H _ { \rho } ( \theta ) , \qquad H _ { \rho } ( \theta ) : = ( \pi - \theta ) - \frac { \pi - \rho } { \operatorname { c o s } \rho } \operatorname { c o s } \theta .
$$

We show that $H _ { \rho } < 0$ on $( 0 , \rho )$ and $H _ { \rho } > 0$ on $( \rho , \pi )$

On $[ 0 , \rho ]$ , we have $H _ { \rho } ( \rho ) = 0$ and $H _ { \rho } ( 0 ) = \pi - ( \pi - \rho ) / \cos \rho ,$ , which is negative if and only if π cos $\rho < \pi - \rho$ . The function $\rho \mapsto \pi   -   \rho   -   \pi$ cos $\rho$ is positive at $\rho = \pi / 4$ , where it equals $3 \pi / 4   -   \pi / \sqrt { 2 }$ and its derivative $- 1 + \pi$ sin $\rho \geq - 1 + \pi / \sqrt { 2 }$ is positive on $[ \pi / 4 , \pi / 2 )$ . Hence $H _ { \rho } ( 0 ) < 0$ . Moreover,

$$
H _ { \rho } ^ { \prime } ( \theta ) = - 1 + \frac { \pi - \rho } { \operatorname { c o s } \rho } \operatorname { s i n } \theta , \qquad H _ { \rho } ^ { \prime \prime } ( \theta ) = \frac { \pi - \rho } { \operatorname { c o s } \rho } \operatorname { c o s } \theta ,
$$

so $H _ { \rho }$ is convex on $[ 0 , \pi / 2 ]$ . Since $H _ { \rho } ( 0 ) < 0 = H _ { \rho } ( \rho )$ , convexity gives $H _ { \rho } < 0$ on $( 0 , \rho )$

On $( \rho , \pi / 2 ]$ , we use $H _ { \rho } ^ { \prime } ( \rho ) = - 1 + ( \pi - \rho )$ tan $. \rho .$ The function $\rho \mapsto ( \pi - \rho )$ tan $\rho$ equals $3 \pi / 4 > 1$ at $\rho = \pi / 4$ and is increasing on $[ \pi / 4 , \pi / 2 )$ , since

$$
\frac { \mathrm { d } } { \mathrm { d } \rho } \big ( ( \pi - \rho ) \tan \rho \big ) = \frac { ( \pi - \rho ) - \sin \rho \cos \rho } { \cos ^ { 2 } \rho } > 0 ,
$$

because $\pi - \rho > \pi / 2 >$ sin ρ cos ρ. Hence $H _ { \rho } ^ { \prime } ( \rho ) > 0$ . By convexity, $H _ { \rho } ^ { \prime }$ is nondecreasing on $[ 0 , \pi / 2 ]$ so $H _ { \rho } ^ { \prime } > 0$ on $[ \rho , \pi / 2 ]$ and $H _ { \rho } ( \theta ) > H _ { \rho } ( \rho ) \stackrel { \cdot } { = } 0$ for $\rho < \theta \leq \pi / 2$

$\dot { \mathrm { O n } } ~ [ \pi / 2 , \pi )$ , we have cos $\theta \leq 0$ and $\pi - \theta > 0$ , so $H _ { \rho } ( \theta ) > 0$

Since sin $\theta > 0$ on $( 0 , \pi )$ , the function $R _ { \rho }$ is strictly decreasing on $[ 0 , \rho ]$ and strictly increasing on $[ \rho , \pi ]$ . Thus $R _ { \rho } ( \theta ) > R _ { \rho } ( \rho ) = 0$ for $\theta \neq \rho .$ ■

The case $\rho \geq \pi / 4$ now follows from Lemma B.2.

Lemma B.3. Suppose that $0 < \alpha \leq \pi / 2$ and $\rho \geq \pi / 4$ , with ρ as in (B.3). Then $L _ { \mathrm { c o r r } } ( w ) \geq L _ { \mathrm { c o r r } } ( \bar { v } )$ for every unit vector w ∈ span $\{ v _ { 1 } , \ldots , v _ { k } \}$ , with equality only at $w = \bar { v }$

Proof of Lemma B.3. Applying Lemma B.2 to each $\langle w , v _ { i } \rangle$ and summing over i gives

$$
L _ { \operatorname { c o r r } } ( w ) - L _ { \operatorname { c o r r } } ( \bar { v } ) = k g ( \operatorname { c o s } \rho ) - \sum _ { i } g ( \langle w , v _ { i } \rangle ) \geq \frac { \pi - \rho } { 4 \pi \operatorname { c o s } \rho } \left( k \operatorname { c o s } ^ { 2 } \rho - \sum _ { i } \langle w , v _ { i } \rangle ^ { 2 } \right) ,
$$

with equality only if $\langle w , v _ { i } \rangle = \cos \rho$ for every i. The coefficient $( \pi   -   \rho ) / ( 4 \pi \cos \rho )$ is positive. Moreover, $\textstyle \sum _ { i } \langle w , v _ { i } \rangle ^ { 2 } = w ^ { \top } ( \sum _ { i } v _ { i } v _ { i } ^ { \top } ) w$ . The matrix $\textstyle \sum _ { i } v _ { i } v _ { i } ^ { \top }$ has eigenvalue $1 + ( k - 1 ) \cos \alpha = k \cos ^ { 2 } \rho$ in the direction v¯ and eigenvalue $1 - \cos \alpha$ on the orthogonal complement of v¯ inside span $\{ v _ { 1 } , \ldots , v _ { k } \}$ Since cos α $\iota \geq 0$ , we have $1 - \cos \alpha \leq k \cos ^ { 2 } \rho ,$ , and hence $\begin{array} { r } { \sum _ { i } \langle w , v _ { i } \rangle ^ { 2 } \leq k \cos ^ { 2 } \rho } \end{array}$ . Therefore $L _ { \mathrm { c o r r } } ( w ) \geq$ $L _ { \mathrm { c o r r } } ( \bar { v } )$

If $L _ { \mathrm { c o r r } } ( w ) = L _ { \mathrm { c o r r } } ( \bar { v } )$ , the inequality in the display is an equality, so $\langle w , v _ { i } \rangle = \cos \rho = \langle \bar { v } , v _ { i } \rangle$ for all i. The Gram matrix

$$
( \langle v _ { i } , v _ { j } \rangle ) _ { i , j } = ( 1 - \operatorname { c o s } \alpha ) I + \operatorname { c o s } \alpha   \mathbf { 1 } \mathbf { 1 } ^ { \top }
$$

is positive definite because $0 \leq \cos \alpha < 1$ , and both w and v¯ lie in span $\{ v _ { 1 } , \ldots , v _ { k } \}$ . Hence $w = \bar { v }$ ■

When $\rho \leq \pi / 4$ , we use a different argument: we write w in terms of its angle $\varphi$ from v¯ and bound $L _ { \mathrm { c o r r } } ( w )$ separately for $\varphi \geq \rho$ and $\varphi \leq \rho .$

Lemma B.4. Suppose that $0 < \alpha \leq \pi / 2$ and $\rho \leq \pi / 4$ , with ρ as in (B.3). Then $L _ { \mathrm { c o r r } } ( w ) \geq L _ { \mathrm { c o r r } } ( \bar { v } )$ for every unit vector $w \in \operatorname { s p a n } \{ v _ { 1 } , \ldots , v _ { k } \}$ , with equality only at $w = \bar { v }$

Proof of Lemma B.4. Let $\tilde { v } _ { i } = ( v _ { i }   -   \cos \rho   \bar { v } ) /$ sin ρ be the unit vector in the direction of the component of $v _ { i }$ orthogonal to v¯. These vectors satisfy

$$
v _ { i } = \operatorname { c o s } \rho \: \bar { v } + \operatorname { s i n } \rho \: \tilde { v } _ { i } , \qquad \tilde { v } _ { i } \perp \bar { v } , \qquad \| \tilde { v } _ { i } \| _ { 2 } = 1 , \qquad \sum _ { i } \tilde { v } _ { i } = 0 , \qquad \langle \tilde { v } _ { i } , \tilde { v } _ { j } \rangle = - \frac { 1 } { k - 1 } \quad ( i \neq j ) .\tag{B.4}
$$

We write

$$
w = \cos \varphi   \bar { v } + \sin \varphi   u ,
$$

where $\varphi   \in   [ 0 , \pi ] , \: u   \perp   \bar { v } , \: \| u \| _ { 2 }   =   1$ , and $u   \in   \mathrm { s p a n } \{ \tilde { v } _ { 1 } , \ldots , \tilde { v } _ { k } \}$ . When sin $\varphi   =   0$ , the vector u is arbitrary, and we fix any such u. Let $t _ { i } = \langle u , \tilde { v } _ { i } \rangle$ and

$$
z _ { i } = \langle w , v _ { i } \rangle = \operatorname { c o s } \rho \operatorname { c o s } \varphi + t _ { i } \operatorname { s i n } \rho \operatorname { s i n } \varphi .
$$

With a slight abuse of notation, we write

$$
L _ { \operatorname { c o r r } } ( \varphi , u ) : = L _ { \operatorname { c o r r } } ( \operatorname { c o s } \varphi \: \bar { v } + \operatorname { s i n } \varphi \: u ) = - \sum _ { i = 1 } ^ { k } g ( z _ { i } ) ,
$$

where $g$ is defined in (B.1). In particular, $L _ { \mathrm { c o r r } } ( 0 , u ) = L _ { \mathrm { c o r r } } ( \bar { v } )$

We note that the numbers $t _ { i }$ satisfy

$$
\sum _ { i } t _ { i } = 0 , \qquad \sum _ { i } t _ { i } ^ { 2 } = \frac { k } { k - 1 } , \qquad - 1 \leq t _ { i } \leq 1 .
$$

Indeed, $\begin{array} { r } { \sum _ { i } t _ { i } = \langle u , \sum _ { i } \tilde { v } _ { i } \rangle = 0 } \end{array}$ , and $| t _ { i } | \leq 1$ by Cauchy–Schwarz. For every j, (B.4) gives

$$
\bigg \langle \sum _ { i } t _ { i } \tilde { v } _ { i } , \tilde { v } _ { j } \bigg \rangle = t _ { j } - \frac { 1 } { k - 1 } \sum _ { i \neq j } t _ { i } = \frac { k } { k - 1 } t _ { j } = \bigg \langle \frac { k } { k - 1 } u , \tilde { v } _ { j } \bigg \rangle .
$$

Both $\sum _ { i } t _ { i } \tilde { v } _ { i }$ and u lie in span $\{ \tilde { v } _ { 1 } , \ldots , \tilde { v } _ { k } \}$ , so $\begin{array} { r } { \sum _ { i } t _ { i } \tilde { v } _ { i } = \frac { k } { k - 1 } u } \end{array}$ . Taking the inner product with u gives $\textstyle \sum _ { i } t _ { i } ^ { 2 } = k / ( k - 1 )$

We first show that $L _ { \mathrm { c o r r } } ( \varphi , u )$ is nondecreasing in $\varphi$ on $[ \rho , \pi ]$ . We have

$$
\frac { \partial } { \partial \varphi } L _ { \operatorname { c o r r } } ( \varphi , u ) = \operatorname { c o s } \rho \operatorname { s i n } \varphi \sum _ { i } g ^ { \prime } ( z _ { i } ) - \operatorname { s i n } \rho \operatorname { c o s } \varphi \sum _ { i } t _ { i } g ^ { \prime } ( z _ { i } ) .\tag{B.5}
$$

Since $\textstyle \sum _ { i } t _ { i } = 0$ , the identity $\textstyle \sum _ { i < j } ( t _ { i } - t _ { j } ) \big ( g ^ { \prime } ( z _ { i } ) - g ^ { \prime } ( z _ { j } ) \big ) = k \sum _ { i } t _ { i } g ^ { \prime } ( z _ { i } ) - \big ( { \sum _ { i } t _ { i } } \big ) \big ( { \sum _ { i } g ^ { \prime } ( z _ { i } ) } \big )$ gives

$$
\sum _ { i } t _ { i } g ^ { \prime } ( z _ { i } ) = \frac { 1 } { k } \sum _ { i < j } ( t _ { i } - t _ { j } ) \big ( g ^ { \prime } ( z _ { i } ) - g ^ { \prime } ( z _ { j } ) \big ) \geq 0 ,\tag{B.6}
$$

because $g ^ { \prime }$ is increasing by (B.2) and $z i$ is nondecreasing in $t _ { i }$ (recall sin $\rho > 0$ and sin $\varphi \geq 0 )$

If $\varphi \geq \pi / 2$ , then cos $\varphi \leq 0$ , so both terms in (B.5) are nonnegative, by $g ^ { \prime } \geq 0$ and (B.6). If $\rho \leq \varphi < \pi / 2$ , then cos $\varphi > 0$ and tan $\varphi \geq$ tan $\rho ,$ so cot $\rho$ tan φ $\geq 1 \geq t _ { i }$ and

$$
\frac { \partial } { \partial \varphi } L _ { \operatorname { c o r r } } ( \varphi , u ) = \operatorname { s i n } \rho \operatorname { c o s } \varphi \sum _ { i } \left( \operatorname { c o t } \rho \operatorname { t a n } \varphi - t _ { i } \right) g ^ { \prime } ( z _ { i } ) \geq 0 .
$$

Hence $L _ { \mathrm { c o r r } } ( \varphi , u )$ is nondecreasing in $\varphi$ on $[ \rho , \pi ]$ , and

$$
L _ { \operatorname { c o r r } } ( \varphi , u ) \geq L _ { \operatorname { c o r r } } ( \rho , u ) , \qquad \varphi \geq \rho .
$$

It remains to consider $0 \leq \varphi \leq \rho$ . We first take $0 \leq \varphi < \rho ;$ the bound (B.7) obtained below then extends to $\varphi = \rho$ by continuity. Since $\rho \leq \pi / 4$ , we have $\rho + \varphi < \pi / 2$ , and for every $t \in [ - 1 , 1 ]$

$$
0 \leq \operatorname { c o s } ( \rho + \varphi ) \leq \operatorname { c o s } \rho \operatorname { c o s } \varphi + t \operatorname { s i n } \rho \operatorname { s i n } \varphi \leq \operatorname { c o s } ( \rho - \varphi ) < 1 .
$$

Hence the function $h _ { \varphi } ( t ) = g ( \cos \rho \cos \varphi + t \sin \rho \sin \varphi )$ is $C ^ { 3 }$ on $[ - 1 , 1 ]$ . Differentiating (B.2) once more gives $g'''(s) = s \widetilde{/(2\pi(1 - s^2)^{3/2})}$ , which is nonnegative for $s \in [ 0 , 1 )$ . By the chain rule,

$$
h _ { \varphi } ^ { \prime \prime \prime } ( t ) = \left( \operatorname { s i n } \rho \operatorname { s i n } \varphi \right) ^ { 3 } g ^ { \prime \prime \prime } ( \operatorname { c o s } \rho \operatorname { c o s } \varphi + t \operatorname { s i n } \rho \operatorname { s i n } \varphi ) \geq 0 , \qquad t \in [ - 1 , 1 ] .
$$

Let $s _ { 0 } = - 1 / ( k - 1 ) \in [ - 1 , 0 )$ , and let $Q _ { \varphi }$ be the quadratic polynomial

$$
Q _ { \varphi } ( t ) = h _ { \varphi } ( s _ { 0 } ) + h _ { \varphi } ^ { \prime } ( s _ { 0 } ) ( t - s _ { 0 } ) + \frac { h _ { \varphi } ( 1 ) - h _ { \varphi } ( s _ { 0 } ) - h _ { \varphi } ^ { \prime } ( s _ { 0 } ) ( 1 - s _ { 0 } ) } { ( 1 - s _ { 0 } ) ^ { 2 } } ( t - s _ { 0 } ) ^ { 2 } ,
$$

which satisfies $Q _ { \varphi } ( 1 ) = h _ { \varphi } ( 1 ) ,   Q _ { \varphi } ( s _ { 0 } ) = h _ { \varphi } ( s _ { 0 } )$ , and $Q _ { \varphi } ^ { \prime } ( s _ { 0 } ) = h _ { \varphi } ^ { \prime } ( s _ { 0 } )$ . For $t \in [ - 1 , 1 ]$ , the Hermite interpolation remainder with a double node at $s _ { 0 }$ and a simple node at 1 gives

$$
h _ { \varphi } ( t ) - Q _ { \varphi } ( t ) = \frac { h _ { \varphi } ^ { \prime \prime \prime } ( \xi ) } { 6 } ( t - s _ { 0 } ) ^ { 2 } ( t - 1 )
$$

for some $\xi \in [ - 1 , 1 ]$ . Since $h _ { \varphi } ^ { \prime \prime \prime } ( \xi )   \geq   0$ and $t - 1 \leq 0$ , we have $h _ { \varphi }   \leq   Q _ { \varphi }$ on $[ - 1 , 1 ]$ , and hence $\textstyle \sum _ { i } h _ { \varphi } ( t _ { i } ) \leq \sum _ { i } Q _ { \varphi } ( t _ { i } )$

Since $Q _ { \varphi }$ is quadratic, $\textstyle \sum _ { i } Q _ { \varphi } ( t _ { i } )$ depends on the $t _ { i }$ only through $\textstyle \sum _ { i } t _ { i } = 0$ and $\textstyle \sum _ { i } t _ { i } ^ { 2 } = k / ( k   -   1 )$ The k numbers 1, $s _ { 0 } , \ldots , s _ { 0 }$ have the same two sums, because $1 + ( k - 1 ) s _ { 0 } = 0$ and $1 + ( k - 1 ) s _ { 0 } ^ { 2 } =$ $k / ( k - 1 )$ . Therefore

$$
- L _ { \operatorname { c o r r } } ( \varphi , u ) = \sum _ { i } h _ { \varphi } ( t _ { i } ) \leq Q _ { \varphi } ( 1 ) + ( k - 1 ) Q _ { \varphi } ( s _ { 0 } ) = h _ { \varphi } ( 1 ) + ( k - 1 ) h _ { \varphi } ( s _ { 0 } ) = - L _ { \operatorname { c o r r } } ( \varphi , \tilde { v } _ { 1 } ) ,\tag{B.7}
$$

where the last equality holds because $u = \tilde { v } _ { 1 }$ gives $t _ { 1 } = 1$ and $t _ { j } = s _ { 0 }$ for $j \neq 1$ , by (B.4). Thus, for each $\varphi \in [ 0 , \rho ] ,   L _ { \mathrm { c o r r } } ( \varphi , \cdot )$ is minimized at $u = \tilde { v } _ { 1 }$

For $u = \tilde { v } _ { 1 }$ , we have $z _ { 1 } = \cos ( \rho - \varphi )$ , and $z _ { j } = z _ { 2 }$ for every $j \geq 2 ,$ , where

$$
z _ { 2 } = \operatorname { c o s } \rho \operatorname { c o s } \varphi - \frac { \operatorname { s i n } \rho \operatorname { s i n } \varphi } { k - 1 } , \qquad L _ { \operatorname { c o r r } } ( \varphi , \tilde { v } _ { 1 } ) = - g \bigl ( \operatorname { c o s } ( \rho - \varphi ) \bigr ) - ( k - 1 ) g ( z _ { 2 } ) .\tag{B.8}
$$

We now show that $L _ { \operatorname { c o r r } } ( \varphi , \tilde { v } _ { 1 } ) > L _ { \operatorname { c o r r } } ( \bar { v } )$ for $0 < \varphi \leq \rho .$ Since $0 \leq \varphi \leq \rho \leq \pi / 4$

$$
0 \leq \operatorname { c o s } ( \rho + \varphi ) \leq z _ { 2 } \leq \operatorname { c o s } \rho .\tag{B.9}
$$

Since the arccosine is decreasing, (B.9) gives $\rho \leq$ arccos $z _ { 2 } \leq \rho + \varphi$ . We write $\delta ( \varphi ) = \operatorname { a r c c o s } z _ { 2 } - \rho ,$ so that $0 \leq \delta ( \varphi ) \leq \varphi$ . By (B.2),

$$
g ^ { \prime } \bigl ( \operatorname { c o s } ( \rho - \varphi ) \bigr ) = \frac { \pi - \rho + \varphi } { 2 \pi } , \qquad g ^ { \prime } ( z _ { 2 } ) = \frac { \pi - \rho - \delta ( \varphi ) } { 2 \pi } .
$$

Differentiating (B.8) therefore gives

$$
\begin{aligned} { \frac { \partial } { \partial \varphi } L _ { \operatorname { c o r r } } ( \varphi , \tilde { v } _ { 1 } ) } & { { } = \frac { 1 } { 2 \pi } \Big [ - ( \pi - \rho + \varphi ) \operatorname { s i n } ( \rho - \varphi ) } \\ { } & { { } \qquad + ( k - 1 ) \big ( \pi - \rho - \delta ( \varphi ) \big ) \left( \operatorname { c o s } \rho \operatorname { s i n } \varphi + \frac { \operatorname { s i n } \rho \operatorname { c o s } \varphi } { k - 1 } \right) \Big ] } \\ { } & { { } = \frac { 1 } { 2 \pi } \Big [ \operatorname { c o s } \rho \operatorname { s i n } \varphi \left[ k ( \pi - \rho ) + \varphi - ( k - 1 ) \delta ( \varphi ) \right] - \operatorname { s i n } \rho \operatorname { c o s } \varphi \big ( \varphi + \delta ( \varphi ) \big ) \Big ] . } \\ \end{aligned}\tag{B.10}
$$

The bracket in (B.10) is an affine function of $\delta ( \varphi )$ with slope $- ( k - 1 )$ cos ρ sin φ − sin ρ cos $\varphi < 0$ Since $\delta ( \varphi ) \leq \varphi ,$ replacing $\delta ( \varphi )$ by $\varphi$ gives

$$
\frac { \partial } { \partial \varphi } L _ { \operatorname { c o r r } } ( \varphi , \tilde { v } _ { 1 } ) \geq \frac { 1 } { 2 \pi } \left[ \operatorname { c o s } \rho \operatorname { s i n } \varphi \left[ k ( \pi - \rho ) - ( k - 2 ) \varphi \right] - 2 \varphi \operatorname { s i n } \rho \operatorname { c o s } \varphi \right] .\tag{B.11}
$$

For $0   <   \varphi   \leq   \rho ,$ dividing by cos ρ sin $\varphi > 0$ shows that the right-hand side of (B.11) is positive whenever

$$
2 \tan \rho \cdot \varphi \cot \varphi < k ( \pi - \rho ) - ( k - 2 ) \varphi .
$$

This inequality holds: since φ cot $\varphi \leq 1$ and $\rho \leq \pi / 4 ,$ the left-hand side is at most 2 tan $\rho \leq 2$ , while the right-hand side is at least $k(\pi-\rho)-(k-2)\rho=k\pi-2(k-1)\rho\geq(k+1)\pi/2\geq3\pi/2>2$ . Hence $L _ { \mathrm { c o r r } } ( \varphi , \tilde { v } _ { 1 } )$ is strictly increasing on $[ 0 , \rho ]$ , and

$$
L _ { \operatorname { c o r r } } ( \varphi , \tilde { v } _ { 1 } ) > L _ { \operatorname { c o r r } } ( 0 , \tilde { v } _ { 1 } ) = L _ { \operatorname { c o r r } } ( \bar { v } ) , \qquad 0 < \varphi \leq \rho .
$$

Combining the two ranges with (B.7), $L _ { \operatorname { c o r r } } ( \varphi , u ) \geq L _ { \operatorname { c o r r } } ( \varphi , \tilde { v } _ { 1 } ) > L _ { \operatorname { c o r r } } ( \bar { v } )$ for $0 < \varphi \leq \rho$ , and $L _ { \operatorname { c o r r } } ( \varphi , u ) \geq L _ { \operatorname { c o r r } } ( \rho , u ) \geq L _ { \operatorname { c o r r } } ( \rho , \tilde { v } _ { 1 } ) > L _ { \operatorname { c o r r } } ( \bar { v } )$ for $\varphi \geq \rho .$ Thus $L _ { \mathrm { c o r r } } ( w ) \geq L _ { \mathrm { c o r r } } ( \bar { v } )$ , with equality only when $\varphi = 0$ , that is, $w = \bar { v }$ ■

## B.3 The case $k = 2$ and $\alpha > \pi / 2$

For $k = 2$ , we have $\rho = \alpha / 2$ . An obtuse α therefore gives cos $\alpha < 0$ , which is outside the range of Lemma B.3. In this case span $\{ v _ { 1 } , v _ { 2 } \} = \operatorname { s p a n } \{ \bar { v } , v _ { \Delta } \}$ , and we compare $L _ { \mathrm { c o r r } }$ along its unit circle directly.

Lemma B.5. Let $k = 2$ and $\pi / 2 < \alpha < \pi ,$ and let $\alpha _ { \star }$ be as in (3.3).

(a) $\mathit { I f }   \alpha \leq \alpha _ { \star } ,$ then v¯ is the unique minimizer of $L _ { \mathrm { c o r r } }$ on the unit sphere.

(b) $\mathit { I f }   \alpha > \alpha _ { \star } ,$ , then v¯ is not a local minimizer of $L _ { \mathrm { c o r r } }$ on the unit sphere.

Proof of Lemma B.5. Recall from (2.4) that v¯ and $v _ { \Delta }$ form an orthonormal basis of the teacher plane, with

$$
v _ { 1 } = \operatorname { c o s } ( \alpha / 2 ) \thinspace \bar { v } + \operatorname { s i n } ( \alpha / 2 ) \thinspace v _ { \Delta } , \qquad v _ { 2 } = \operatorname { c o s } ( \alpha / 2 ) \thinspace \bar { v } - \operatorname { s i n } ( \alpha / 2 ) \thinspace v _ { \Delta } .
$$

As in the proof of Lemma B.4, we write $L _ { \mathrm { c o r r } } ( \varphi , v _ { \Delta } ) = L _ { \mathrm { c o r r } } ( \cos \varphi   \bar { v } + \sin \varphi   v _ { \Delta } )$ . For $0 \leq \varphi \leq \pi / 2$ with l as in (A.1b),

$$
L _ { \mathrm { c o r r } } ( \varphi , v _ { \Delta } ) = - l ( | \alpha / 2 - \varphi | ) - l ( \alpha / 2 + \varphi ) .
$$

For $0 < \varphi < \alpha / 2$ , direct differentiation gives

$$
\frac { \partial } { \partial \varphi } L _ { \operatorname { c o r r } } ( \varphi , v _ { \Delta } ) = \frac { \operatorname { c o s } ( \alpha / 2 ) \: \operatorname { s i n } \varphi } { \pi } \left[ ( \pi - \alpha / 2 ) - \operatorname { t a n } ( \alpha / 2 ) \cdot \varphi \operatorname { c o t } \varphi \right] .\tag{B.12}
$$

We first prove (a). Since arccos $( - t ) = \pi -$ arccos t, the formula (B.1) gives $g ( t ) - g ( - t ) = t / 2$ for $t \in [ - 1 , 1 ]$ . Consequently,

$$
L _ { \operatorname { c o r r } } ( - w ) - L _ { \operatorname { c o r r } } ( w ) = \frac { 1 } { 2 } \langle w , v _ { 1 } + v _ { 2 } \rangle = \operatorname { c o s } ( \alpha / 2 ) \left\langle w , \bar { v } \right\rangle .
$$

By Lemma B.1, every minimizer lies in span $\{ \bar { v } , v _ { \Delta } \}$ . By the identity above, a minimizer cannot have $\langle w , \bar { v } \rangle < 0$ , and reflection across v¯ leaves $L _ { \mathrm { c o r r } }$ unchanged while changing the sign of $\langle w , v _ { \Delta } \rangle$ . It therefore suffices to show that $L _ { \operatorname { c o r r } } ( \varphi , v _ { \Delta } ) > L _ { \operatorname { c o r r } } ( \bar { v } )$ for $0 < \varphi \leq \pi / 2$ . The definition (3.3) of $\alpha _ { \star }$ , together with the monotonicity of $x \mapsto$ tan $x + x$ , gives tan $\mathrm { l } ( \alpha / 2 ) \leq \pi - \alpha / 2$ . Since $\varphi \cot \varphi < 1$ , the derivative (B.12) is positive for $0 < \varphi < \alpha / 2$ . For $\alpha / 2 < \varphi \leq \pi / 2$

$$
\frac { \partial } { \partial \varphi } L _ { \operatorname { c o r r } } ( \varphi , v _ { \Delta } ) = - l ^ { \prime } ( \varphi - \alpha / 2 ) - l ^ { \prime } ( \varphi + \alpha / 2 ) > 0 .
$$

by $(\mathrm { A . 2 ) }$ , since $0 < \varphi + \alpha / 2 < \pi$ . The one-sided derivatives agree at $\varphi = \alpha / 2$ because $l ^ { \prime } ( 0 ) = 0$ Hence $L _ { \operatorname { c o r r } } ( \varphi , v _ { \Delta } ) > L _ { \operatorname { c o r r } } ( \bar { v } )$ for every $\varphi \in ( 0 , \pi / 2 ]$

We now prove (b). Since $\alpha > \alpha _ { \star }$ , we have tan $\mathrm { i } ( \alpha / 2 ) > \pi - \alpha / 2$ . Differentiating (B.12) at $\varphi = 0$ gives

$$
\frac { \partial ^ { 2 } } { \partial \varphi ^ { 2 } } L _ { \operatorname { c o r r } } ( \varphi , v _ { \Delta } ) \Big | _ { \varphi = 0 } = \frac { ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) - \operatorname { s i n } ( \alpha / 2 ) } { \pi } < 0 ,
$$

while the first derivative vanishes at $\varphi = 0$ . Hence $L _ { \operatorname { c o r r } } ( \varphi , v _ { \Delta } ) < L _ { \operatorname { c o r r } } ( \bar { v } )$ for small $\varphi > 0$ , so v¯ is not a local minimizer of $L _ { \mathrm { c o r r } }$ ■

## B.4 Proof of Theorem 3.1

Proof of Theorem 3.1. Since $L _ { \mathrm { c o r r } }$ is continuous on the compact unit sphere, it has a minimizer, and by Lemma B.1 every minimizer lies in span $\mathfrak { i } \{ v _ { 1 } , \dots , v _ { k } \}$ . If $0 < \alpha \leq \pi / 2$ , then Lemma B.3 (when $\rho \geq \pi / 4 )$ or Lemma B.4 (when $\rho \leq \pi / 4 )$ shows that v¯ is the only unit vector in span $\{ v _ { 1 } , \ldots , v _ { k } \}$ attaining the minimum of $L _ { \mathrm { c o r r } }$ . If $k = 2$ and $\pi / 2 < \alpha \leq \alpha _ { \star }$ , the same conclusion is part (a) of Lemma B.5. In either case, v¯ is the unique minimizer of $L _ { \mathrm { c o r r } }$ on the unit sphere. For unit-norm $w _ { 1 } , \ldots , w _ { m }$

$$
L _ { \operatorname { c o r r } } ( w _ { 1 } , \ldots , w _ { m } ) = \sum _ { j = 1 } ^ { m } L _ { \operatorname { c o r r } } ( w _ { j } ) \geq m L _ { \operatorname { c o r r } } ( \bar { v } ) ,
$$

with equality if and only if $w _ { j } = \bar { v }$ for every $j .$ Thus $( \bar { v } , \dots , \bar { v } )$ is the unique global minimum. ■

## C Squared-loss landscape

## C.1 Stationarity and dimension reduction

The proofs below use the condition $\alpha \leq \alpha _ { \mathrm { r } }$ ⋆ in the form sin $( \alpha / 2 ) \leq ( \pi - \alpha / 2 ) \cos ( \alpha / 2 )$ . The following lemma shows that the two are equivalent.

Lemma C.1 (Equivalent angle threshold). The equation tan has exactly one solution in $( \pi / 2 , \pi )$ , namely $\alpha _ { \star }$ in $(3.3)$ . Moreover, for every $\alpha \in ( 0 , \pi )$ , the following conditions are equivalent: $( a ) \; \alpha \leq \alpha _ { * } ; \; ( b ) \; \operatorname { t a n } ( \alpha / 2 ) \leq \pi - \alpha / 2 ; \; ( c ) \; \operatorname { s i n } ( \alpha / 2 ) \leq ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 )$

Proof of Lemma C.1. The function $\alpha \mapsto \tan ( \alpha / 2 ) + \alpha / 2 - \pi$ is strictly increasing on $( 0 , \pi )$ , since its derivative is $\bigl ( \sec ^ { 2 } ( \alpha / 2 ) + 1 \bigr ) / 2 > 0$ . It equals $1 - 3 \pi / 4 < 0$ at $\alpha = \pi / 2$ and tends to +∞ as $\alpha \uparrow \pi$ . Thus it has a unique root $\alpha _ { \star } \in ( \pi / 2 , \pi )$ and is nonpositive exactly on $( 0 , \alpha _ { \star } ]$ , so (a) and (b) are equivalent. Since $\cos ( \alpha / 2 )   >   0$ , multiplying (b) by $\cos ( \alpha / 2 )$ shows that (b) and (c) are equivalent. ■

## C.1.1 Stationary equations

We first derive the stationarity equations (3.4) from the gradient-flow equations (A.11)–(A.12).

Proof of Lemma 3.3. Since $\begin{array} { r } { \frac { \mathrm { d } w _ { i } } { \mathrm { d } t } = - \nabla _ { w _ { i } } L } \end{array}$ , the pair $( w _ { 1 } , w _ { 2 } )$ is stationary if and only if $\begin{array} { r } { \frac { \mathrm { d } w _ { 1 } } { \mathrm { d } t } = \frac { \mathrm { d } w _ { 2 } } { \mathrm { d } t } = 0 } \end{array}$ in $(A.11)\_(A.12)$ . Setting $\begin{array} { r } { \frac { \mathrm { d } w _ { 1 } } { \mathrm { d } t } = 0 } \end{array}$ in (A.11), multiplying by $2 \pi$ , and using $w _ { i } = \| w _ { i } \| _ { 2 } \bar { w } _ { i }$ gives

$$
( \pi - \theta _ { 1 1 } ) v _ { 1 } + ( \pi - \theta _ { 1 2 } ) v _ { 2 } + a _ { 1 } \bar { w } _ { 1 } - ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } \bar { w } _ { 2 } = 0 ,
$$

which is the first identity in (3.4). Setting $\begin{array} { r } { \frac { \mathrm { d } w _ { 2 } } { \mathrm { d } t } = 0 } \end{array}$ in (A.12) similarly yields the second identity. These steps can be reversed, so (3.4) holds if and only if $( w _ { 1 } , w _ { 2 } )$ is stationary. ■

## C.1.2 Uniqueness of the out-of-plane root

The out-of-plane saddles in Theorem 3.5 are determined by a root of $F _ { \alpha }$ in $( 0 , \pi / 2 )$ , so we next show that this root exists and is unique.

Proof of Lemma 3.4. Fix $\alpha \in ( 0 , \pi )$ . By (3.6), $\theta _ { \alpha } ( \kappa ) = \operatorname { a r c c o s } \bigl ( \operatorname { c o s } ( \alpha / 2 ) \operatorname { c o s } \kappa \bigr )$ , so for $0 < \kappa < \pi / 2$ we have $\theta _ { \alpha } ( \kappa ) < \pi / 2$ and $0 < \theta _ { \alpha } ^ { \prime } ( \kappa ) = \cos ( \alpha / 2 )$ sin κ/ sin $\theta _ { \alpha } ( \kappa ) < 1$ , where the last inequality follows from si $\mathrm { n } ^ { 2 }   \theta _ { \alpha } ( \kappa ) - \cos ^ { 2 } ( \alpha / 2 ) \sin ^ { 2 } \kappa = \sin ^ { 2 } ( \alpha / 2 ) > 0$ . Using $\sin ( 2 \kappa ) = 2$ sin κ cos κ, we first rewrite (3.7) as

$$
r _ { \alpha } ( \kappa ) = \frac { 2 \sin \theta _ { \alpha } ( \kappa ) } { \sin ( 2 \kappa ) + 2 \kappa } = \frac { \sin \theta _ { \alpha } ( \kappa ) } { \kappa + \sin \kappa \cos \kappa } .
$$

Substituting this expression into (3.8) yields

$$
F _ { \alpha } ( \kappa ) = \big ( \pi - \theta _ { \alpha } ( \kappa ) \big ) \operatorname { c o s } ( \alpha / 2 ) - \frac { ( \pi - 2 \kappa ) \operatorname { s i n } \theta _ { \alpha } ( \kappa ) \operatorname { c o s } \kappa } { \kappa + \operatorname { s i n } \kappa \operatorname { c o s } \kappa } .
$$

The fraction in the second term is strictly positive because $0   <   \kappa   <   \pi / 2$ and $0   <   \theta _ { \alpha } ( \kappa )   <   \pi / 2$ Dividing by this fraction shows that $F _ { \alpha } ( \kappa ) = 0$ if and only if $Q _ { \alpha } ( \kappa ) = 1$ , where

$$
\begin{aligned} { Q _ { \alpha } ( \kappa ) } & { { } = \frac { \operatorname { c o s } ( \alpha / 2 ) \left( \pi - \theta _ { \alpha } ( \kappa ) \right) ( \kappa + \operatorname { s i n } \kappa \operatorname { c o s } \kappa ) } { ( \pi - 2 \kappa ) \operatorname { s i n } \theta _ { \alpha } ( \kappa ) \operatorname { c o s } \kappa } } \\ { } & { { } = \operatorname { c o s } ( \alpha / 2 ) \frac { \pi - \theta _ { \alpha } ( \kappa ) } { \pi - 2 \kappa } \frac { \kappa + \operatorname { s i n } \kappa \operatorname { c o s } \kappa } { \operatorname { s i n } \kappa \operatorname { c o s } \kappa } \frac { \operatorname { s i n } \kappa } { \operatorname { s i n } \theta _ { \alpha } ( \kappa ) } } \\ { } & { { } = \operatorname { c o s } ( \alpha / 2 ) \frac { \pi - \theta _ { \alpha } ( \kappa ) } { \pi - 2 \kappa } \left( 1 + \frac { 2 \kappa } { \operatorname { s i n } ( 2 \kappa ) } \right) \frac { \operatorname { s i n } \kappa } { \operatorname { s i n } \theta _ { \alpha } ( \kappa ) } . } \\ \end{aligned}\tag{C.1}
$$

We can show that each of the three positive factors after $\cos ( \alpha / 2 )$ in the last line is strictly increasing in κ. For the first factor,

$$
\frac { \operatorname { d } } { \operatorname { d }  \kappa } \frac { \pi - \theta _ { \alpha } ( \kappa ) } { \pi - 2 \kappa } = \frac { 2 \big ( \pi - \theta _ { \alpha } ( \kappa ) \big ) - ( \pi - 2 \kappa ) \theta _ { \alpha } ^ { \prime } ( \kappa ) } { ( \pi - 2 \kappa ) ^ { 2 } } > \frac { 2 \kappa } { ( \pi - 2 \kappa ) ^ { 2 } } > 0 .
$$

Here $\pi - 2\kappa > 0,   \theta_{\alpha}^{\prime}(\kappa) < 1$ , and $\theta _ { \alpha } ( \kappa ) < \pi / 2$ give

$$
2 \big ( \pi - \theta _ { \alpha } ( \kappa ) \big ) - ( \pi - 2 \kappa ) \theta _ { \alpha } ^ { \prime } ( \kappa ) > 2 \big ( \pi - \theta _ { \alpha } ( \kappa ) \big ) - ( \pi - 2 \kappa ) = \pi - 2 \theta _ { \alpha } ( \kappa ) + 2 \kappa > 2 \kappa .
$$

For the second factor, $0 < 2 \kappa < \pi$ implies t sin $t > 0$ for $0 < t < 2 \kappa$ , so integration by parts gives

$$
0 < \int _ { 0 } ^ { 2 \kappa } t \sin t   \mathrm { d } t = \left. \left( - t \cos t + \sin t \right) \right| _ { 0 } ^ { 2 \kappa } = \sin ( 2 \kappa ) - 2 \kappa \cos ( 2 \kappa ) .
$$

Therefore

$$
\frac { \mathrm { d } } { \mathrm { d } \kappa } \left( 1 + \frac { 2 \kappa } { \sin ( 2 \kappa ) } \right) = \frac { 2 \bigl ( \sin ( 2 \kappa ) - 2 \kappa \cos ( 2 \kappa ) \bigr ) } { \sin ^ { 2 } ( 2 \kappa ) } > 0 .
$$

For the third factor, the identity sin κ/ sin $\theta _ { \alpha } ( \kappa ) = \left( 1 + \sin ^ { 2 } ( \alpha / 2 ) \cot ^ { 2 } \kappa \right) ^ { - 1 / 2 }$ and $\sin ^ { 2 } ( \alpha / 2 ) > 0$ give strict monotonicity. Hence $Q _ { \alpha }$ in (C.1) is continuous and strictly increasing on $( 0 , \pi / 2 )$

Finally, as $\kappa \downarrow 0 ,$ we have $\theta _ { \alpha } ( \kappa ) \to \alpha / 2$ , so the third factor tends to 0 while the first two stay bounded. $As $\kappa \uparrow \pi / 2$$ , we have $\theta _ { \alpha } ( \kappa ) \to \pi / 2$ , so the first two factors tend to +∞ while the third tends to 1. Hence

$$
\operatorname * { l i m } _ { \kappa \downarrow 0 } Q _ { \alpha } ( \kappa ) = 0 , \qquad \operatorname * { l i m } _ { \kappa \uparrow \pi / 2 } Q _ { \alpha } ( \kappa ) = + \infty .
$$

The intermediate value theorem and strict monotonicity therefore give exactly one solution of $Q _ { \alpha } ( \kappa ) = 1$ , and thus exactly one root of $F _ { \alpha }$ in $( 0 , \pi / 2 )$ ■

## C.1.3 Reduction to three dimensions

The teacher terms in (3.4) lie in the teacher plane, so the components of (3.4) orthogonal to this plane involve only the students. These components give the dimension reduction in Proposition 3.7.

Proof of Proposition 3.7. Projecting the two equations in (3.4) onto the orthogonal complement of span $\{ v _ { 1 } , v _ { 2 } \}$ gives $a _ { 1 } \bar { w } _ { 1 } ^ { \perp } - ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } \bar { w } _ { 2 } ^ { \perp } = 0$ and $a _ { 2 } \bar { w } _ { 2 } ^ { \perp } - ( \pi - \gamma ) \| w _ { 1 } \| _ { 2 } \bar { w } _ { 1 } ^ { \perp } = 0$ . If $\gamma < \pi ,$ then $( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } > 0$ , so the first identity expresses $\bar { w } _ { 2 } ^ { \perp }$ as a multiple of $\bar { w } _ { 1 } ^ { \perp }$ , possibly zero. $\mathrm { I f } \; \gamma = \pi$ then $\bar { w } _ { 2 } = - \bar { w } _ { 1 }$ , so $\bar { w } _ { 2 } ^ { \perp } = - \bar { w } _ { 1 } ^ { \perp }$ . In either case $\bar { w } _ { 1 } ^ { \perp }$ and $\bar { w } _ { 2 } ^ { \perp }$ are linearly dependent, and hence so are $w _ { 1 } ^ { \perp }$ and $w _ { 2 } ^ { \perp }$ . Thus $w _ { 1 }$ and $w _ { 2 }$ lie in the span of the teacher plane and at most one further direction, which gives dim span $\{ v _ { 1 } , v _ { 2 } , w _ { 1 } , w _ { 2 } \} \leq 3$ ■

## C.2 Three-dimensional symmetry reduction

## C.2.1 The teacher force

The angle between v¯ and each teacher is $\alpha / 2 ,$ so

$$
v _ { 1 } = \operatorname { c o s } ( \alpha / 2 ) \thinspace \bar { v } + \operatorname { s i n } ( \alpha / 2 ) \thinspace v _ { \Delta } , \qquad v _ { 2 } = \operatorname { c o s } ( \alpha / 2 ) \thinspace \bar { v } - \operatorname { s i n } ( \alpha / 2 ) \thinspace v _ { \Delta } .
$$

For a unit vector x, we define its teacher force by

$$
T ( x ) = \big ( \pi - \angle ( x , v _ { 1 } ) \big ) v _ { 1 } + \big ( \pi - \angle ( x , v _ { 2 } ) \big ) v _ { 2 } .
$$

The teacher terms in the ith equation of (3.4) are $T ( \bar { w } _ { i } )$ . The proof of Lemma 3.8 relies on the following comparison between the directions of $T ( x )$ and x.

Lemma C.2 (Direction of the teacher force). Assume $0 < \alpha \leq \alpha _ { \star }$ , and let $x \in \mathbb { R } ^ { d } { \it ~ s a t i s f y ~ } \| x \| _ { 2 } = 1$ Write $p = \langle x , \bar { v } \rangle ,   q = \langle x , v _ { \Delta } \rangle$ , and $x _ { P } = p \bar { v } + q v _ { \Delta }$ . Then $\langle T ( x ) , \bar { v } \rangle > 0$ and sgn $. \langle T ( x ) , v _ { \Delta } \rangle = \operatorname { s g n } q .$ If $p > 0$ and $q \neq 0$ , the teacher force lies strictly closer to the bisector than $x _ { P } .$

$$
0 < \frac { \langle T ( x ) , v _ { \Delta } \rangle } { \langle T ( x ) , \bar { v } \rangle } < \frac { q } { p } \quad \mathit { i f } \: q > 0 , \qquad \frac { q } { p } < \frac { \langle T ( x ) , v _ { \Delta } \rangle } { \langle T ( x ) , \bar { v } \rangle } < 0 \quad \mathit { i f } \: q < 0 .
$$

Proof of Lemma C.2. We write $H ( t )   =   \pi   -   \operatorname { a r c c o s } t$ for $- 1   \leq   t   \leq   1$ . This function is strictly increasing and nonnegative, and it vanishes only at $t   =   - 1$ . Since x and $v _ { j }$ are unit vectors, $\pi - \angle ( x , v _ { j } ) = H ( \langle x , v _ { j } \rangle )$ for $j = 1 , 2$ , and the decomposition of $v _ { 1 } , v _ { 2 }$ in the basis $\bar { v } , v _ { \Delta }$ gives

$$
\langle x , v _ { 1 } \rangle = p \operatorname { c o s } ( \alpha / 2 ) + q \operatorname { s i n } ( \alpha / 2 ) , \qquad \langle x , v _ { 2 } \rangle = p \operatorname { c o s } ( \alpha / 2 ) - q \operatorname { s i n } ( \alpha / 2 ) .
$$

Substituting into the definition of $T ( x )$ and taking inner products with v¯ and $v _ { \Delta }$ yields

$$
\begin{aligned} { \langle T ( x ) , \bar { v } \rangle } & { { } = \operatorname { c o s } ( \alpha / 2 ) \left( H ( p \operatorname { c o s } ( \alpha / 2 ) + q \operatorname { s i n } ( \alpha / 2 ) ) + H ( p \operatorname { c o s } ( \alpha / 2 ) - q \operatorname { s i n } ( \alpha / 2 ) ) \right) , } \\ { \langle T ( x ) , v _ { \Delta } \rangle } & { { } = \operatorname { s i n } ( \alpha / 2 ) \left( H ( p \operatorname { c o s } ( \alpha / 2 ) + q \operatorname { s i n } ( \alpha / 2 ) ) - H ( p \operatorname { c o s } ( \alpha / 2 ) - q \operatorname { s i n } ( \alpha / 2 ) ) \right) . } \\ \end{aligned}
$$

Since $\cos ( \alpha / 2 ) > 0$ and $H \geq 0$ , the first quantity is nonnegative. It vanishes only if $\langle x , v _ { 1 } \rangle = \langle x , v _ { 2 } \rangle =$ $- 1$ , that is, only if $x = - v _ { 1 } = - v _ { 2 }$ , which is impossible because v<sub>1</sub> $\neq v _ { 2 }$ . Hence $\langle T ( x ) , \bar { v } \rangle > 0$ . In the second quantity, the two arguments of H differ by $2 q \sin ( \alpha / 2 )$ , and sin $\mathrm { { \tt { h } } } ( \alpha / 2 ) > 0 ,$ so the strict monotonicity of H shows that $\langle T ( x ) , v _ { \Delta } \rangle$ has the sign of $q .$

It remains to prove the bounds on the ratio when $p > 0$ and $q \neq 0$ . By reflection across the v¯-axis, we may assume $q > 0$ . The lower bound then follows from the sign of $\langle T ( x ) , v _ { \Delta } \rangle$ , and since $\langle T ( x ) , \bar { v } \rangle > 0$ and $p > 0$ , the upper bound is equivalent to $q \langle T ( x ) , \bar { v } \rangle - p \langle T ( x ) , v _ { \Delta } \rangle > 0$ . We write x<sub>P</sub> in polar form, $x _ { P } = \rho ( \cos \varphi   \bar { v } + \sin \varphi   v _ { \Delta } )$ with $0 < \rho \leq 1$ and $0 < \varphi < \pi / 2 ,$ , so that $p = \rho \cos \varphi$ and $q = \rho \sin \varphi$ . Then

$$
p \operatorname { c o s } ( \alpha / 2 ) + q \operatorname { s i n } ( \alpha / 2 ) = \rho \operatorname { c o s } ( \varphi - \alpha / 2 ) , \qquad p \operatorname { c o s } ( \alpha / 2 ) - q \operatorname { s i n } ( \alpha / 2 ) = \rho \operatorname { c o s } ( \varphi + \alpha / 2 ) .
$$

Substituting these identities into the formulas for $\langle T ( x ) , \bar { v } \rangle$ and $\langle T ( x ) , v _ { \Delta } \rangle$ and using the angleaddition formulas, we obtain

$$
\begin{aligned} { \frac { q \langle T ( x ) , \bar { v } \rangle - p \langle T ( x ) , v _ { \Delta } \rangle } { \rho } } & { { } = \operatorname { c o s } ( \alpha / 2 ) \Big [ H \big ( \rho \operatorname { c o s } ( \varphi - \alpha / 2 ) \big ) + H \big ( \rho \operatorname { c o s } ( \varphi + \alpha / 2 ) \big ) \Big ] \operatorname { s i n } \varphi } \\ { } & { { } \quad - \operatorname { s i n } ( \alpha / 2 ) \Big [ H \big ( \rho \operatorname { c o s } ( \varphi - \alpha / 2 ) \big ) - H \big ( \rho \operatorname { c o s } ( \varphi + \alpha / 2 ) \big ) \Big ] \operatorname { c o s } \varphi } \\ { } & { { } = H \big ( \rho \operatorname { c o s } ( \varphi - \alpha / 2 ) \big ) ( \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } \varphi - \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } \varphi ) } \\ { } & { { } \quad + H \big ( \rho \operatorname { c o s } ( \varphi + \alpha / 2 ) \big ) ( \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } \varphi + \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } \varphi ) } \\ { } & { { } = H \big ( \rho \operatorname { c o s } ( \varphi - \alpha / 2 ) \big ) \operatorname { s i n } ( \varphi - \alpha / 2 ) + H \big ( \rho \operatorname { c o s } ( \varphi + \alpha / 2 ) \big ) \operatorname { s i n } ( \varphi + \alpha / 2 ) . } \\ \end{aligned}
$$

If $\varphi \geq \alpha / 2$ , both terms on the right are nonnegative and the second is positive, so the expression is positive.

Suppose now that $0 < \varphi < \alpha / 2$ , and set $x _ { 0 } = \alpha / 2 - \varphi$ and $y _ { 0 } = \alpha / 2 + \varphi ,$ so that $0 < x _ { 0 } < y _ { 0 } <$ $\alpha < \pi$ . Since sin $. ( \varphi - \alpha / 2 ) = - \sin x _ { 0 }$ and sin $. ( \varphi + \alpha / 2 ) = \sin y _ { 0 }$ , the expression is positive exactly when

$$
H ( \rho \operatorname { c o s } x _ { 0 } ) \operatorname { s i n } x _ { 0 } < H ( \rho \operatorname { c o s } y _ { 0 } ) \operatorname { s i n } y _ { 0 } .\tag{C.2}
$$

To compare the two sides, we write $R ( \rho ) = H ( \rho \cos x _ { 0 } ) / H ( \rho \cos y _ { 0 } )$ and $K ( u ) = u / \big ( \sqrt { 1 - u ^ { 2 } } \thinspace H ( u ) \big )$ For $- 1 < u < 1$ ,

$$
K ^ { \prime } ( u ) = \frac { H ( u ) - u \sqrt { 1 - u ^ { 2 } } } { H ( u ) ^ { 2 } ( 1 - u ^ { 2 } ) ^ { 3 / 2 } } .
$$

The numerator is positi<u>ve: fo</u>r $u \; < \; 0$ both of its terms are positive, and for $u   \geq   0$ we have $H ( u ) \geq \pi / 2 > 1 / 2 \geq u \sqrt { 1 - u ^ { 2 } }$ . Thus K is strictly increasing. Since cos $x _ { 0 } > \cos y _ { 0 }$ , it follows that

$$
\frac { \operatorname { d } } { \operatorname { d } \rho } \operatorname { l o g } R ( \rho ) = \frac { K ( \rho \operatorname { c o s } x _ { 0 } ) - K ( \rho \operatorname { c o s } y _ { 0 } ) } { \rho } > 0 ,
$$

and therefore

$$
R ( \rho ) \leq R ( 1 ) = \frac { \pi - x _ { 0 } } { \pi - y _ { 0 } } .\tag{C.3}
$$

It therefore suffices to show that $( \pi - x _ { 0 } )$ sin $x _ { 0 }   <   ( \pi - y _ { 0 } )$ sin y<sub>0</sub>. Using $x _ { 0 }   =   \alpha / 2 - \varphi$ and $y _ { 0 } = \alpha / 2 + \varphi$ , we have

$$
( \pi - y _ { 0 } ) \operatorname { s i n } y _ { 0 } - ( \pi - x _ { 0 } ) \operatorname { s i n } x _ { 0 } = 2 \big ( ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } \varphi - \varphi \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } \varphi \big ) .
$$

By Lemma C.1, $( \pi - \alpha / 2 ) \cos ( \alpha / 2 ) \geq \sin ( \alpha / 2 )$ , so the right-hand side is at least $2 \sin ( \alpha / 2 ) ( \sin \varphi -$ $\varphi \cos \varphi )$ , which is positive because tan $\varphi > \varphi$ . Combined with (C.3), this gives (C.2), and hence the upper bound for $q > 0$ . The case $q < 0$ follows by reflection. ■

## C.2.2 Elimination of the splitting coordinate

Proof of Lemma 3.8. By Proposition 3.7, there exists a unit vector $\xi \; \perp \; \mathrm { s p a n } \{ \bar { v } , v _ { \Delta } \}$ such that $\bar { w } _ { 1 } , \bar { w } _ { 2 } \in \operatorname { s p a n } \{ \bar { v } , v _ { \Delta } , \xi \}$ . We write $\bar { w } _ { i } = p _ { i } \bar { v } + q _ { i } v _ { \Delta } + \eta _ { i } \xi$ and $T _ { i } = T ( \bar { w } _ { i } )$ for $i = 1 , 2 .$ . Since one of the students lies outside the teacher plane, at least one $\eta _ { i }$ is nonzero. By Lemma C.2,

$$
\langle T _ { i } , \bar { v } \rangle > 0 , \qquad \operatorname { s g n } \langle T _ { i } , v _ { \Delta } \rangle = \operatorname { s g n } q _ { i } .\tag{C.4}
$$

Each $T _ { i }$ lies in the teacher plane, so it has no ξ-component.

We first show that $0 < \gamma < \pi.  If  \gamma = 0$ , then $\bar { w } _ { 1 } = \bar { w } _ { 2 }$ , and the first equation in (3.4) becomes $T _ { 1 } + ( a _ { 1 } - \pi \| w _ { 2 } \| _ { 2 } ) \bar { w } _ { 1 } = 0$ . Its ξ-coordinate shows that the coefficient of $\bar { w } _ { 1 }$ vanishes, so $T _ { 1 } = 0$ which contradicts (C.4). If $\gamma = \pi$ , then $\bar { w } _ { 2 } = - \bar { w } _ { 1 }$ , both $\eta _ { i }$ are nonzero, and the equations become $T _ { i } + a _ { i } \bar { w } _ { i } = 0$ . Their ξ-coordinates give $a _ { i } = 0$ , and hence again $T _ { i } = 0$ . Thus

$$
0 < \gamma < \pi .\tag{C.5}
$$

We next show that $\eta _ { 1 } \eta _ { 2 } \neq 0$ . If, for instance, $\eta _ { 1 } = 0$ , then $\eta _ { 2 } \neq 0$ , and the ξ-coordinate of the first equation in (3.4) gives $( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } \eta _ { 2 } = 0$ , which contradicts (C.5). The case $\eta _ { 2 } = 0$ is the same.

Let $t = \eta _ { 2 } / \eta _ { 1 }$ . The ξ-coordinates of the two equations in (3.4) give $a _ { 1 } = ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } t$ and $a _ { 2 } = ( \pi - \gamma ) \| w _ { 1 } \| _ { 2 } / t$ , and substituting these values back into (3.4) yields

$$
\bar { w } _ { 2 } = t \bar { w } _ { 1 } + \frac { 1 } { ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } } T _ { 1 } , \qquad T _ { 2 } = - \frac { \| w _ { 1 } \| _ { 2 } } { t \| w _ { 2 } \| _ { 2 } } T _ { 1 } .\tag{C.6}
$$

Since $T _ { 1 }$ and $T _ { 2 }$ both have positive v¯-coordinate, the coefficient in the second identity is positive. Hence $t < 0$ , and $T _ { 2 }$ is a positive multiple of $T _ { 1 }$ . By (C.4), the numbers $q _ { 1 }$ and $q _ { 2 }$ are then either both zero or both nonzero with the same sign.

It remains to rule out the second possibility. Suppose that $q _ { 1 }$ and $q _ { 2 }$ are nonzero with the same sign. By reflection across the v¯-axis, we may assume $q _ { 1 } , q _ { 2 } > 0$ , so that $\langle T _ { 1 } , v _ { \Delta } \rangle > 0$ . Taking the v¯- and $v _ { \Delta }$ -coordinates of the first identity in (C.6) gives

$$
p _ { 2 } = t p _ { 1 } + \frac { \langle T _ { 1 } , \bar { v } \rangle } { ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } } , \quad q _ { 2 } = t q _ { 1 } + \frac { \langle T _ { 1 } , v _ { \Delta } \rangle } { ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } } .\tag{C.7}
$$

If $p _ { 1 } \leq 0$ , the first identity gives $p _ { 2 }   >   0$ , because $t < 0$ and $\langle T _ { 1 } , \bar { v } \rangle   >   0$ . After exchanging the students if necessary, we may therefore assume $p _ { 1 } > 0$ Then Lemma C.2, applied to <sup>w</sup>¯1, gives $\langle T _ { 1 } , v _ { \Delta } \rangle / \langle T _ { 1 } , \bar { v } \rangle < q _ { 1 } / p _ { 1 }$ , that is, $q _ { 1 } \langle T _ { 1 } , \bar { v } \rangle - p _ { 1 } \langle T _ { 1 } , v _ { \Delta } \rangle > 0$ . Substituting (C.7), we obtain

$$
\begin{aligned} { q _ { 2 } \langle T _ { 1 } , \bar { v } \rangle - p _ { 2 } \langle T _ { 1 } , v _ { \Delta } \rangle } & { { } = \langle T _ { 1 } , \bar { v } \rangle \left( t q _ { 1 } + \frac { \langle T _ { 1 } , v _ { \Delta } \rangle } { ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } } \right) - \langle T _ { 1 } , v _ { \Delta } \rangle \left( t p _ { 1 } + \frac { \langle T _ { 1 } , \bar { v } \rangle } { ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } } \right) } \\ { } & { { } = t ( q _ { 1 } \langle T _ { 1 } , \bar { v } \rangle - p _ { 1 } \langle T _ { 1 } , v _ { \Delta } \rangle ) < 0 , } \\ \end{aligned}\tag{C.8}
$$

where the last inequality uses $t < 0$ . Since $\langle T _ { 1 } , \bar { v } \rangle , \langle T _ { 1 } , v _ { \Delta } \rangle$ , and $q _ { 2 }$ are positive, this inequality forces $p _ { 2 } > 0$ . We may then apply Lemma C.2 to $\bar { w } _ { 2 }$ . Since $T _ { 2 }$ is a positive multiple of $T _ { 1 }$ , it gives

$$
\frac { \langle T _ { 1 } , v _ { \Delta } \rangle } { \langle T _ { 1 } , \bar { v } \rangle } = \frac { \langle T _ { 2 } , v _ { \Delta } \rangle } { \langle T _ { 2 } , \bar { v } \rangle } < \frac { q _ { 2 } } { p _ { 2 } } ,
$$

that is, $q _ { 2 } \langle T _ { 1 } , \bar { v } \rangle \: - \: p _ { 2 } \langle T _ { 1 } , v _ { \Delta } \rangle \: > \: 0$ . This contradicts (C.8). Hence $q _ { 1 }   =   q _ { 2 }   =   0$ , and $w _ { 1 } , w _ { 2 } \in$ span{v, ξ ¯ }. ■

## C.3 Out-of-plane stationary points

By Lemma 3.8, a stationary point with a student outside the teacher plane lies in span $\{ \bar { v } , \xi \}$ . For such points, we first show that the two students are mirror images across the teacher plane, then reduce stationarity to the equation $F _ { \alpha } ( \kappa ) = 0$ , and finally find a direction of negative curvature. Together these steps prove Lemma 3.9.

## C.3.1 A scalar inequality

In the proof of Lemma C.4 below, an out-of-plane stationary point that is not symmetric across the teacher plane leads to two scalar identities. The following inequality shows that these identities are incompatible.

Lemma C.3 (A scalar inequality). Let $0 < t < m < \pi / 2 ,$ and put

$$
X = t + \frac { 2 ( \pi - 2 m ) } { 2 m - \operatorname { s i n } 2 m } \big ( t - \operatorname { c o s } ^ { 2 } m \operatorname { t a n } t \big ) , \qquad Y = t + \frac { 2 ( \pi - 2 m ) } { 2 m + \operatorname { s i n } 2 m } \big ( t + \operatorname { s i n } ^ { 2 } m \operatorname { c o t } t \big ) .
$$

If $\lambda > 0$ satisfies $\lambda X = \pi / 2$ + arctan(λ tan $t / \tan ^ { 2 } m )$ , then $\lambda X > Y / \lambda$

Proof of Lemma C.3. We fix m and write $a   =   m   -$ sin m cos m, $b   =   m   +$ sin m cos m, $P ( t ) \; = \;$ $t   -   \cos ^ { 2 }$ m tan t, and $Q ( t ) \; = \; t   +   \sin ^ { 2 } m \cot t .$ Then $a , b \; > \; 0 , X \; = \; t \: + \: ( \pi \: - \: 2 m ) P ( t ) / a ,$ and $Y = t + ( \pi - 2 m ) Q ( t ) / b$ . We have $X > 0$ and $Y > 0$ , since $P ( t ) > t - \cos ^ { 2 }$ t tan t = t − sin t cos $t > 0$ and $Q ( t ) > 0$

We first collect three bounds on P and Q. Since $P ^ { \prime } ( t )   =   1 - \cos ^ { 2 } m \sec ^ { 2 } t   >   0$ and $Q ^ { \prime } ( t ) =$ $1 - \sin ^ { 2 } m \csc ^ { 2 } t < 0$ on $0 < t < m$ , and since $P ( m ) = a$ and $Q ( m ) = b ,$ , we have $0 < P ( t ) < a$ and $Q ( t ) > b$ . The product $P ( t ) Q ( t )$ is also increasing on $( 0 , m )$ , because

$$
\frac { \operatorname { d } } { \operatorname { d } t } \big ( P ( t ) Q ( t ) \big ) = \frac { \operatorname { t a n } ^ { 2 } m - \operatorname { t a n } ^ { 2 } t } { 1 + \operatorname { t a n } ^ { 2 } m } \left[ Q ( t ) - \frac { P ( t ) } { \operatorname { t a n } ^ { 2 } t } \right] = \frac { \operatorname { t a n } ^ { 2 } m - \operatorname { t a n } ^ { 2 } t } { 1 + \operatorname { t a n } ^ { 2 } m } \frac { \operatorname { t a n } t - t + t \operatorname { t a n } ^ { 2 } t } { \operatorname { t a n } ^ { 2 } t } > 0 .
$$

Hence $P(t)Q(t) < P(m)Q(m) = ab$ . Finally, the function $t ( P ( t ) / a + Q ( t ) / b )$ equals 2m at $t = m$ and we claim that it is increasing on $( 0 , m )$ , so that $t ( P ( t ) / a + Q ( t ) / b ) < 2 m$ . Its derivative is

$$
\frac { \operatorname { d } } { \operatorname { d } t } \left[ t \left( \frac { P ( t ) } { a } + \frac { Q ( t ) } { b } \right) \right] = \frac { 2 t - \operatorname { c o s } ^ { 2 } m ( \operatorname { t a n } t + t \operatorname { s e c } ^ { 2 } t ) } { a } + \frac { 2 t + \operatorname { s i n } ^ { 2 } m ( \operatorname { c o t } t - t \operatorname { c s c } ^ { 2 } t ) } { b } .\tag{C.9}
$$

For the first numerator in (C.9), the inequalities $0   <   t   <   m   <   \pi / 2$ give $\cos ^ { 2 } m   <   \cos ^ { 2 } t$ . Since tan $t + t \sec ^ { 2 } t > 0$ , it follows that

$$
2 t - \operatorname { c o s } ^ { 2 } m ( \operatorname { t a n } t + t \operatorname { s e c } ^ { 2 } t ) > 2 t - \operatorname { c o s } ^ { 2 } t ( \operatorname { t a n } t + t \operatorname { s e c } ^ { 2 } t ) = t - \operatorname { s i n } t \operatorname { c o s } t > 0 .
$$

For the second numerator, the inequality t − sin t cos $t > 0$ gives cot $t - t \csc ^ { 2 } t = ( \sin t \cos t -$ $t ) / \sin ^ { 2 } t < 0$ . Since $0 < \sin ^ { 2 } m < 1$ , multiplying this negative quantity by $\mathrm { s i n } ^ { 2 }$ m makes it strictly larger. Therefore

$$
2 t + \operatorname { s i n } ^ { 2 } m ( \operatorname { c o t } t - t \operatorname { c s c } ^ { 2 } t ) > 2 t + \operatorname { c o t } t - t \operatorname { c s c } ^ { 2 } t = \frac { \operatorname { s i n } t \operatorname { c o s } t - t \operatorname { c o s } 2 t } { \operatorname { s i n } ^ { 2 } t } > 0 .
$$

For the last inequality, the numerator vanishes at $t = 0$ and its derivative is 2t sin $2 t > 0$ on $( 0 , \pi / 2 )$ Both numerators in (C.9) are therefore positive, which proves the claim.

Expanding XY and using $P ( t ) Q ( t ) < a b$ and $t ( P ( t ) / a + Q ( t ) / b ) < 2 m ,$ , we obtain

$$
\begin{aligned} { ( \pi - m ) ^ { 2 } - X Y } & { { } = ( \pi - m ) ^ { 2 } - \left( t + ( \pi - 2 m ) \frac { P ( t ) } { a } \right) \left( t + ( \pi - 2 m ) \frac { Q ( t ) } { b } \right) } \\ { } & { { } = m ^ { 2 } - t ^ { 2 } + ( \pi - 2 m ) \left[ 2 m - t \left( \frac { P ( t ) } { a } + \frac { Q ( t ) } { b } \right) \right] + ( \pi - 2 m ) ^ { 2 } \left( 1 - \frac { P ( t ) Q ( t ) } { a b } \right) } \\ { } & { { } > 0 . } \\ \end{aligned}
$$

Therefore $\sqrt{XY} < \pi - m$

We also need the bound

$$
\frac{t(aQ(t)-bP(t))}{ab-P(t)Q(t)}<\frac{\pi}{2},\tag{C.10}
$$

in which the denominator is positive and so is the numerator, since $a Q ( t ) - b P ( t ) > a b - b P ( t ) =$ $b(a - P(t)) > 0$ . Because $\textstyle b = m + { \frac { 1 } { 2 } }$ sin 2m $< \pi / 2$ , it is enough to show that the left-hand side is less than $b ,$ that is,

$$
b ( a b - P ( t ) Q ( t ) ) - t ( a Q ( t ) - b P ( t ) ) > 0 .
$$

A direct expansion gives

$$
b ( a b - P ( t ) Q ( t ) ) - t ( a Q ( t ) - b P ( t ) ) = b m ^ { 2 } - a t ^ { 2 } - 2 m \operatorname { s i n } ^ { 2 } m \: t \operatorname { c o t } t .\tag{C.11}
$$

$At $t = m$$ , the right-hand side of (C.11) is zero. Its derivative with respect to t is

$$
2 t \left[ m \operatorname { s i n } ^ { 2 } m \frac { t - \operatorname { s i n } t \operatorname { c o s } t } { t \operatorname { s i n } ^ { 2 } t } - a \right] .\tag{C.12}
$$

For $0 < u < \pi / 2$ , the function $u \mapsto ( u - \sin u \cos u ) / ( u \sin ^ { 2 } u )$ is strictly increasing, since

$$
\frac { \operatorname { d } } { \operatorname { d } u } \left[ \frac { u - \operatorname { s i n } u \operatorname { c o s } u } { u \operatorname { s i n } ^ { 2 } u } \right] = \frac { \operatorname { c o s } u } { \operatorname { s i n } ^ { 3 } u } \left[ \frac { \operatorname { t a n } u } { u } + \left( \frac { \operatorname { s i n } u } { u } \right) ^ { 2 } - 2 \right] > 0
$$

by Wilker’s inequality (Sumner et al., 1991). Since $t   <   m$ , the bracketed factor $m \sin ^ { 2 } m \left( t - \right.$ sin t cos $t ) / ( t \sin ^ { 2 } t ) \mathrm { ~ - ~ } a$ in (C.12) is strictly less than m si $\begin{array} { r } { \ln ^ { 2 } m   \frac { m - \sin m \cos m } { m \sin ^ { 2 } m }   -   a   =   0 } \end{array}$ Thus the derivative in (C.12) is negative on $( 0 , m )$ . Since the right-hand side of (C.11) vanishes at $t = m .$ , it is positive for $0 < t < m .$ , which proves (C.10).

The conclusion of the lemma will follow from the inequality

$$
\sqrt{XY}+\arctan\left(\frac{\tan^{2}m}{\tan t}\sqrt{\frac{X}{Y}}\right)<\pi.\tag{C.13}
$$

If $\sqrt { X Y } \leq \pi / 2$ , this holds because the arctangent i<u>s les</u>s than $\pi / 2$ . We may therefore assume $\sqrt{XY} >$ $\pi / 2$ . Since $\sqrt { X Y } < \pi { - m }$ , we then have $m < \pi { - } \sqrt { X Y } < \pi / 2$ . The tangent function is strictly co<u>nvex</u> on $( 0 , \pi / 2 )$ , so tan $u >$ tan $m { + } \mathrm { s e c } ^ { 2 }   m   ( u { - } m )$ for <u>eve</u>ry $u \in ( 0 , \pi / 2 )$ with $u \neq m$ . Taking $u = \pi { - } { \sqrt { X Y } }$ and using $\sec ^ { 2 } m = 1 + \tan ^ { 2 }$ m gives tan $\mathrm{i}(\pi - \sqrt{XY}) >$ tan m $+ ( 1 + \tan ^ { 2 } m ) ( \pi - { \sqrt { X Y } } - m )$ . Hence (C.13) follows once we show

$$
\frac { \operatorname { t a n } ^ { 2 } m } { \operatorname { t a n } t } \sqrt { \frac { X } { Y } } \leq \operatorname { t a n } m + ( 1 + \operatorname { t a n } ^ { 2 } m ) ( \pi - \sqrt { X Y } - m ) .\tag{C.14}
$$

Multiplying this inequality by $\mathrm { c o s } ^ { 2 }$ m and using ${ \sqrt { X Y } } = Y { \sqrt { X / Y } }$ , we can rewrite it as $\sqrt { X / Y }   ( Y +$ sin2 m cot $t ) \leq \pi - m + \sin m$ cos m. Since $Y + \sin ^ { 2 }$ m cot t equals $t + \sin ^ { 2 }$ m cot t times $( \pi - m +$ sin m cos $m ) / ( m + \sin m \cos m )$ , this inequality is equivalent to

$$
X \big ( t + \operatorname { s i n } ^ { 2 } m \operatorname { c o t } t \big ) ^ { 2 } \leq Y ( m + \operatorname { s i n } m \operatorname { c o s } m ) ^ { 2 } .\tag{C.15}
$$

To prove (C.15) when $\sqrt { X Y } > \pi / 2$ , we fix t and m and set, for $\mu \geq \pi - 2m,   X_{\mu} = t + \mu P(t)/a$ and $Y _ { \mu } = t + \mu Q ( t ) / b . \mathrm { A t } \mu = \pi - 2 m$ , these are the original quantities X and $Y ,$ and (C.15) reads $\dot { Y _ { \pi - 2 m } b ^ { 2 } } - X _ { \pi - 2 m } Q ( t ) ^ { 2 } \geq 0$ . The expression $Y _ { \mu } b ^ { 2 } - X _ { \mu } Q ( t ) ^ { 2 }$ is affine in $\mu ,$ with slope

$$
\frac { \operatorname { d } } { \operatorname { d }  \mu } \left( Y _ { \mu } b ^ { 2 } - X _ { \mu } Q ( t ) ^ { 2 } \right) = \frac { Q ( t ) ( a b - P ( t ) Q ( t ) ) } { a } > 0 .
$$

Suppose that (C.15) fails. Then this affine expression is negative at $\mu = \pi - 2 m ,$ so it vanishes at exactly one $\mu _ { * } > \pi - 2 m$ , where $X _ { \mu _ { * } } Q ( t ) ^ { 2 } = Y _ { \mu _ { * } } b ^ { 2 }$ . Solving this equation gives $\mu _ { * } = t a \big ( Q ( t ) ^ { 2 } -$ $b ^ { 2 } \big ) / \big ( Q ( t ) ( a b - P ( t ) Q ( t ) ) \big )$ , and therefore

$$
\sqrt { X _ { \mu _ { * } } Y _ { \mu _ { * } } } = \frac { b } { Q ( t ) } \thinspace Y _ { \mu _ { * } } = \frac { t b } { Q ( t ) } + \mu _ { * } = t \thinspace \frac { a Q ( t ) - b P ( t ) } { a b - P ( t ) Q ( t ) } < \frac { \pi } { 2 }
$$

by (C.10). Since $X _ { \mu }$ and $Y _ { \mu }$ increase with $\mu ,$ this gives $\sqrt { X Y } < \sqrt { X _ { \mu _ { * } } Y _ { \mu _ { * } } } < \pi / 2$ , contrary to our assumption. Hen<u>ce (C</u>.15) holds, an<u>d so</u> does (C.14). Togethe<u>r wi</u>th the tangent-line bound, it gives $( \tan ^ { 2 } m / \tan t ) { \sqrt { X / Y } } < { \overset { \cdot } { \tan } } ( \pi - { \sqrt { X Y } } )$ , and since $0 < \pi - \sqrt{XY} < \pi/2$ , taking arctangents proves (C.13).

We now derive the lemma from (C.13). Since arctan $r + \arctan ( 1 / r )   =   \pi / 2$ for $r   >   0$ , the inequality (C.13) can be written as

$$
\sqrt { X Y } < \frac { \pi } { 2 } + \operatorname { a r c t a n } \left( \frac { \operatorname { t a n } t } { \operatorname { t a n } ^ { 2 } m } \sqrt { \frac { Y } { X } } \right) ,
$$

and dividing by $\sqrt { Y / X }$ gives

$$
\frac { \frac { \pi } { 2 } + \operatorname { a r c t a n } \big ( \frac { \operatorname { t a n } t } { \operatorname { t a n } ^ { 2 } m } \sqrt { \frac { Y } { X } } \big ) } { \sqrt { Y / X } } > X .\tag{C.16}
$$

For fixed t and $m ,$ the function $r \mapsto { \bigl ( } \pi / 2 + \arctan ( r \tan t / \tan ^ { 2 } m ) { \bigr ) } / r$ on $r > 0$ is strictly decreasing, because its derivative is

$$
\frac { \frac { r \operatorname { t a n } t / \operatorname { t a n } ^ { 2 } m } { 1 + ( r \operatorname { t a n } t / \operatorname { t a n } ^ { 2 } m ) ^ { 2 } } - \left( \frac { \pi } { 2 } + \operatorname { a r c t a n } ( r \operatorname { t a n } t / \operatorname { t a n } ^ { 2 } m ) \right) } { r ^ { 2 } } < 0 .
$$

By the hy<u>poth</u>esis of the lemma, this function <u>takes</u> the value $X$ at $r = \lambda$ , whil<u>e by</u> (C.16) its value at $r = \sqrt { Y / X }$ is larger than X. Hence $\lambda > \sqrt { Y / X }$ , and consequently $\lambda X > \sqrt{XY} > Y / \lambda$

## C.3.2 Mirror symmetry

We now use Lemma C.3 to show that the two students are mirror images across the teacher plane.

Lemma C.4 (Out-of-plane symmetry). Let $\xi$ be any unit vector orthogonal to span $\{ v _ { 1 } , v _ { 2 } \}$ . Assume $w _ { 1 } , w _ { 2 } \neq 0$ satisfy (3.4), lie in span $\{ \bar { v } , \xi \}$ , and do not both lie in the teacher plane. Then, after possibly replacing $\xi b y - \xi .$ , there exist $r > 0$ and $\kappa \in ( 0 , \pi / 2 )$ such that

$$
w _ { 1 } = r ( \operatorname { c o s } \kappa \thinspace \bar { v } + \operatorname { s i n } \kappa \thinspace \xi ) , \qquad w _ { 2 } = r ( \operatorname { c o s } \kappa \thinspace \bar { v } - \operatorname { s i n } \kappa \thinspace \xi ) .
$$

Proof of Lemma $C . 4 .$ We use coordinates with respect to the orthonormal basis $\bar { v } , v _ { \Delta } , \xi _ { 1 }$ , so that $v _ { 1 } = ( \operatorname { c o s } ( \alpha / 2 ) , \operatorname { s i n } ( \alpha / 2 ) , 0 )$ and $v _ { 2 } = ( \cos ( \alpha / 2 ) , - \sin ( \alpha / 2 ) , 0 )$ . Since $w _ { 1 } , w _ { 2 } \in$ span $\{ \bar { v } , \xi \}$ , we can write $\bar { w } _ { i } = ( x _ { i } , 0 , z _ { i } )$ . Then $\langle \bar { w } _ { i } , v _ { 1 } \rangle = \langle \bar { w } _ { i } , v _ { 2 } \rangle$ , so each student makes the same angle with both teachers; we denote this angle by $\theta _ { i } .$ . The system (3.4) becomes

$$
( \pi { - } \theta _ { i } ) ( v _ { 1 } { + } v _ { 2 } ) { + } \bigl ( 2 \operatorname { s i n } \theta _ { i } { - } \pi \| w _ { i } \| _ { 2 } { - } { \operatorname { s i n } \gamma \| w _ { j } \| _ { 2 } } \bigr ) \bar { w } _ { i } { - } ( \pi { - } \gamma ) \| w _ { j } \| _ { 2 } \bar { w } _ { j } = 0 , \qquad \{ i , j \} = \{ 1 , 2 \} .\tag{C.17}
$$

We first show that $z _ { 1 } z _ { 2 } \neq 0$ . By hypothesis, $z _ { 1 }$ and $z _ { 2 }$ are not both zero. If $z _ { 1 } = 0$ and $z _ { 2 } \neq 0$ , then $\bar { w } _ { 1 }$ and $\bar { w } _ { 2 }$ are neither parallel nor antiparallel, so $0 < \gamma < \pi$ , and the third coordinate of (C.17) for $i = 1 \mathrm { g i v e s } ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } z _ { 2 } = 0$ , a contradiction. The case $z _ { 2 } = 0$ is the same.

We next show that $0 < \gamma < \pi$ . If γ were $0 \mathrm { o r } \pi ,$ then $\bar { w } _ { 2 } = \pm \bar { w } _ { 1 }$ , and (C.17) for $i = 1$ would express $( \pi - \theta _ { 1 } ) ( v _ { 1 } + v _ { 2 } )$ , a nonzero multiple of $\bar { v } ,$ as a multiple of $\bar { w } _ { 1 }$ . This is impossible because $z _ { 1 } \neq 0$

To remove the term in $\bar { w } _ { i }$ from the ith equation, we take its inner product with $( z _ { i } , 0 , - x _ { i } )$ , which is orthogonal to $\bar { w } _ { i }$ . This gives

$$
\begin{aligned} { } & { { } 2 \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 1 } ) z _ { 1 } + ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } ( x _ { 1 } z _ { 2 } - z _ { 1 } x _ { 2 } ) = 0 , } \\ { } & { { } 2 \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 2 } ) z _ { 2 } - ( \pi - \gamma ) \| w _ { 1 } \| _ { 2 } ( x _ { 1 } z _ { 2 } - z _ { 1 } x _ { 2 } ) = 0 . } \\ \end{aligned}\tag{C.18}
$$

The coefficients $2 \cos ( \alpha / 2 ) ( \pi - \theta _ { i } )$ and $( \pi - \gamma ) \| w _ { j } \| _ { 2 }$ are positive. The first identity therefore gives $\operatorname { s g n } ( x _ { 1 } z _ { 2 } - z _ { 1 } x _ { 2 } )   =   - \operatorname { s g n } z _ { 1 }$ , and the second gives sgn $\quad \operatorname { a } {  } ( {  } x _ { {  } 1 } {  } z _ { {  } 2 } {  } - {  } z _ { {  } 1 } {  } x _ { {  } 2 } {  } ) {  } = {  } \operatorname { s g n } {  } z _ { {  } 2 }$ , so $z _ { 1 }$ and $z _ { 2 }$ have opposite signs. Replacing ξ by −ξ if necessary, we may assume $z _ { 1 } \: > \: 0 \: > \: z _ { 2 }$ and write $\bar { w } _ { 1 } = ( \cos p , 0 , \sin p )$ and $\bar { w } _ { 2 } = ( \cos q , 0 , - \sin q )$ with $p , q \in ( 0 , \pi )$ . Then $x _ { 1 } z _ { 2 } - z _ { 1 } x _ { 2 } = - \sin ( p + q )$ which is negative by the first identity in (C.18). Hence $p + q < \pi$ and $\gamma = p + q$ , and (C.18) becomes

$$
\begin{aligned} { ( \pi - p - q ) \operatorname { s i n } ( p + q ) \| w _ { 2 } \| _ { 2 } } & { { } = 2 \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 1 } ) \operatorname { s i n } p , } \\ { ( \pi - p - q ) \operatorname { s i n } ( p + q ) \| w _ { 1 } \| _ { 2 } } & { { } = 2 \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 2 } ) \operatorname { s i n } q . } \\ \end{aligned}\tag{C.19}
$$

The teacher angles satisfy cos $\theta _ { 1 } = \cos ( \alpha / 2 )$ cos p and cos $\theta _ { 2 } = \cos ( \alpha / 2 )$ cos q. Taking the inner product of the ith equation in (C.17) with $\bar { w } _ { i }$ gives

$$
\begin{aligned} { \pi \| w _ { 1 } \| _ { 2 } + \bigl ( \operatorname { s i n } ( p + q ) + ( \pi - p - q ) \operatorname { c o s } ( p + q ) \bigr ) \| w _ { 2 } \| _ { 2 } = } & { { } 2 \bigl ( \operatorname { s i n } \theta _ { 1 } + ( \pi - \theta _ { 1 } ) \operatorname { c o s } \theta _ { 1 } \bigr ) , } \\ { \bigl ( \operatorname { s i n } ( p + q ) + ( \pi - p - q ) \operatorname { c o s } ( p + q ) \bigr ) \| w _ { 1 } \| _ { 2 } + \pi \| w _ { 2 } \| _ { 2 } = } & { { } 2 \bigl ( \operatorname { s i n } \theta _ { 2 } + ( \pi - \theta _ { 2 } ) \operatorname { c o s } \theta _ { 2 } \bigr ) . } \\ \end{aligned}\tag{C.20}
$$

Eliminating $\| w _ { 1 } \| _ { 2 } , \| w _ { 2 } \| _ { 2 }$ from (C.20) and (C.19) gives

$$
\begin{aligned} { } & { { } ( \pi - p - q ) \operatorname { s i n } ( p + q ) \bigl ( \operatorname { s i n } \theta _ { 1 } + ( \pi - \theta _ { 1 } ) \operatorname { c o s } \theta _ { 1 } \bigr ) } \\ { } & { { } \qquad = \bigl ( \operatorname { s i n } ( p + q ) + ( \pi - p - q ) \operatorname { c o s } ( p + q ) \bigr ) \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 1 } ) \operatorname { s i n } p + \pi \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 2 } ) \operatorname { s i n } q , } \\ \end{aligned}\tag{C.21}
$$

$$
\begin{aligned} { } & { { } ( \pi - p - q ) \operatorname { s i n } ( p + q ) \bigl ( \operatorname { s i n } \theta _ { 2 } + ( \pi - \theta _ { 2 } ) \operatorname { c o s } \theta _ { 2 } \bigr ) } \\ { } & { { } \qquad = \pi \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 1 } ) \operatorname { s i n } p + \bigl ( \operatorname { s i n } ( p + q ) + ( \pi - p - q ) \operatorname { c o s } ( p + q ) \bigr ) \operatorname { c o s } ( \alpha / 2 ) ( \pi - \theta _ { 2 } ) \operatorname { s i n } q . } \\ \end{aligned}\tag{C.22}
$$

We now show that (C.21) and (C.22) force $p = q$ . Suppose instead that $p \neq q ;$ by symmetry we may assume $p > q ,$ so that

$$
0 < \frac{p - q}{2} < \frac{p + q}{2} < \frac{\pi}{2}.\tag{C.23}
$$

The formula (3.6) for $\theta _ { \alpha } ( \kappa )$ makes sense for every $\kappa \in ( 0 , \pi )$ , and $\theta _ { 1 } = \theta _ { \alpha } ( p ) ,   \theta _ { 2 } = \theta _ { \alpha } ( q )$ . Direct differentiation gives

$$
\theta _ { \alpha } ^ { \prime } ( \kappa ) = \frac { \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } \kappa } { \sqrt { 1 - \operatorname { c o s } ^ { 2 } ( \alpha / 2 ) \operatorname { c o s } ^ { 2 } \kappa } } > 0 , \qquad 1 - \theta _ { \alpha } ^ { \prime } ( \kappa ) ^ { 2 } = \frac { \operatorname { s i n } ^ { 2 } ( \alpha / 2 ) } { 1 - \operatorname { c o s } ^ { 2 } ( \alpha / 2 ) \operatorname { c o s } ^ { 2 } \kappa } > 0 ,
$$

so $0 \; < \; \theta _ { \alpha } ^ { \prime } ( \kappa ) \; < \; 1$ on $( 0 , \pi )$ . By the mean value theorem, there exists $\zeta \; \in \; ( q , p )$ such that $\theta _ { 1 } - \theta _ { 2 } = \theta _ { \alpha } ( p ) - \theta _ { \alpha } ( q ) = \theta _ { \alpha } ^ { \prime } ( \zeta ) ( p - q )$ . Since $0 < \theta _ { \alpha } ^ { \prime } ( \zeta ) < 1$ and $p > q ,$ it follows that

$$
0 < \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } < \frac { p - q } { 2 } .\tag{C.24}
$$

Moreover, cos $\theta _ { 1 } + \operatorname { c o s } \theta _ { 2 } = \operatorname { c o s } ( \alpha / 2 ) ( \operatorname { c o s } p + \operatorname { c o s } q ) > 0$ because $p + q < \pi ,$ so $( \theta _ { 1 } + \theta _ { 2 } ) / 2 < \pi / 2$

Adding and subtracting the identities cos $\theta _ { 1 } = \cos ( \alpha / 2 )$ cos p and cos $\theta _ { 2 }   =   \cos ( \alpha / 2 )$ cos q, we obtain

$$
\begin{aligned} { \operatorname { c o s } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { c o s } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } } & { { } = \operatorname { c o s } ( \alpha / 2 ) \operatorname { c o s } \frac { p + q } { 2 } \operatorname { c o s } \frac { p - q } { 2 } , } \\ { \operatorname { s i n } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { s i n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } } & { { } = \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } \frac { p + q } { 2 } \operatorname { s i n } \frac { p - q } { 2 } . } \\ \end{aligned}\tag{C.25}
$$

Hence

$$
\operatorname { t a n } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { t a n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } = \operatorname { t a n } \frac { p + q } { 2 } \operatorname { t a n } \frac { p - q } { 2 } .
$$

Since $0 < ( \theta _ { 1 } + \theta _ { 2 } ) / 2 < \pi / 2$ , this gives

$$
\pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } = \frac { \pi } { 2 } + \operatorname { a r c t a n } \left( \frac { \operatorname { t a n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } } { \operatorname { t a n } \frac { p + q } { 2 } \operatorname { t a n } \frac { p - q } { 2 } } \right) .\tag{C.26}
$$

We now subtract (C.22) from (C.21) and write $p , q , \theta _ { 1 } , \theta _ { 2 }$ in terms of the half-sums $( p + q ) / 2$ $( \theta _ { 1 } + \theta _ { 2 } ) / 2$ and the half-differences $(p - q)/2,   (\theta_1 - \theta_2)/2$ . This gives

$$
\begin{aligned} { } & { { } ( \pi - p - q ) \operatorname { s i n } ( p + q ) \Big [ 2 \operatorname { c o s } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { s i n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } - 2 \left( \pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \right) \operatorname { s i n } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { s i n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } } \\ { } & { { } \qquad - ( \theta _ { 1 } - \theta _ { 2 } ) \operatorname { c o s } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { c o s } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } \Big ] } \\ { } & { { } = \operatorname { c o s } ( \alpha / 2 ) \big ( \operatorname { s i n } ( p + q ) + ( \pi - p - q ) \operatorname { c o s } ( p + q ) - \pi \big ) \Big [ 2 \left( \pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \right) \operatorname { c o s } \frac { p + q } { 2 } \operatorname { s i n } \frac { p - q } { 2 } } \\ { } & { { } \qquad - ( \theta _ { 1 } - \theta _ { 2 } ) \operatorname { s i n } \frac { p + q } { 2 } \operatorname { c o s } \frac { p - q } { 2 } \Big ] . } \\ \end{aligned}
$$

Using (C.25) in this identity and collecting the terms containing $\pi - ( \theta _ { 1 } + \theta _ { 2 } ) / 2$ , we get

$$
\begin{aligned} { } & { { } \left( \pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \right) \left( p + q - \operatorname { s i n } ( p + q ) \right) \operatorname { c o s } \frac { p + q } { 2 } \operatorname { t a n } \frac { p - q } { 2 } } \\ { } & { { } \quad = \operatorname { s i n } \frac { p + q } { 2 } \bigg [ \big ( p + q - \operatorname { s i n } ( p + q ) \big ) \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } + 2 ( \pi - p - q ) \left( \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } - \operatorname { c o s } ^ { 2 } \frac { p + q } { 2 } \operatorname { t a n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } \right) \bigg ] . } \\ \end{aligned}
$$

Therefore

$$
\pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } = \operatorname { t a n } \frac { p + q } { 2 } \operatorname { c o t } \frac { p - q } { 2 } \bigg [ \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } + \frac { 2 ( \pi - p - q ) } { p + q - \operatorname { s i n } ( p + q ) } \left( \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } - \operatorname { c o s } ^ { 2 } \frac { p + q } { 2 } \operatorname { t a n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } \right) \bigg ] .\tag{C.27}
$$

Adding (C.21) and (C.22) instead, we obtain in the same way

$$
\begin{aligned} { } & { { } ( \pi - p - q ) \operatorname { s i n } ( p + q ) \Big [ 2 \operatorname { s i n } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { c o s } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } + 2 \left( \pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \right) \operatorname { c o s } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { c o s } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } } \\ { } & { { } \qquad + ( \theta _ { 1 } - \theta _ { 2 } ) \operatorname { s i n } \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \operatorname { s i n } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } \Big ] } \\ { } & { { } = \operatorname { c o s } ( \alpha / 2 ) \big ( \operatorname { s i n } ( p + q ) + ( \pi - p - q ) \operatorname { c o s } ( p + q ) + \pi \big ) \Big [ 2 \left( \pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \right) \operatorname { s i n } \frac { p + q } { 2 } \operatorname { c o s } \frac { p - q } { 2 } } \\ { } & { { } \qquad - ( \theta _ { 1 } - \theta _ { 2 } ) \operatorname { c o s } \frac { p + q } { 2 } \operatorname { s i n } \frac { p - q } { 2 } \Big ] . } \\ \end{aligned}
$$

Using (C.25) again and collecting $\pi - ( \theta _ { 1 } + \theta _ { 2 } ) / 2$ , we obtain

$$
\begin{aligned} { } & { { } \left( \pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } \right) \big ( p + q + \operatorname { s i n } ( p + q ) \big ) \operatorname { s i n } \frac { p + q } { 2 } \operatorname { c o t } \frac { p - q } { 2 } } \\ { } & { { } \quad = \operatorname { c o s } \frac { p + q } { 2 } \bigg [ \big ( p + q + \operatorname { s i n } ( p + q ) \big ) \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } + 2 ( \pi - p - q ) \left( \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } + \operatorname { s i n } ^ { 2 } \frac { p + q } { 2 } \operatorname { c o t } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } \right) \bigg ] . } \\ \end{aligned}
$$

Thus

$$
\begin{aligned} { \pi - \frac { \theta _ { 1 } + \theta _ { 2 } } { 2 } = \operatorname { c o t } \frac { p + q } { 2 } \operatorname { t a n } } & { { } \frac { p - q } { 2 } \bigg [ \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } + \frac { 2 ( \pi - p - q ) } { p + q + \operatorname { s i n } ( p + q ) } } \\ { } & { { } \times \bigg ( \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } + \operatorname { s i n } ^ { 2 } \frac { p + q } { 2 } \operatorname { c o t } \frac { \theta _ { 1 } - \theta _ { 2 } } { 2 } \bigg ) \bigg ] . } \\ \end{aligned}\tag{C.28}
$$

We now apply Lemma C.3 with $t = ( \theta _ { 1 } - \theta _ { 2 } ) / 2 ,   m = ( p + q ) / 2$ , and λ = tan $\textstyle { \frac { p + q } { 2 } } / { \big . }$ tan $\frac { p { - } q } { 2 }$ . By (C.23) and (C.24), we have $0   <   t   <   m   <   \pi / 2$ In the notation of the lemma, (C.27) says that $\pi - ( \theta _ { 1 } + \theta _ { 2 } ) / 2 = \lambda X$ , and (C.28) says that $\pi - ( \theta _ { 1 } + \theta _ { 2 } ) / 2 = Y / \lambda$ . Combined with (C.26), the first identity shows that λ satisfies the hypothesis of the lemma, which then gives $\lambda X > Y / \lambda$ . This contradicts $\lambda X = \pi - ( \theta _ { 1 } + \theta _ { 2 } ) / 2 = Y / \lambda$ . Hence $p = q$

Thus $\bar { w } _ { 1 } = ( \cos p , 0 , \sin p )$ and $\bar { w } _ { 2 }   =   \left( \cos p , 0 , - \sin p \right)$ with $0 < p < \pi / 2$ , so that $\theta _ { 1 } = \theta _ { 2 }$ and $\gamma = 2 p$ . It remains to show that $\| w _ { 1 } \| _ { 2 } = \| w _ { 2 } \| _ { 2 }$ . Dividing the third coordinates of (C.17) by sin p gives

$$
\begin{aligned} { 0 } & { { } = 2 \operatorname { s i n } \theta _ { 1 } - \pi \| w _ { 1 } \| _ { 2 } + \big ( ( \pi - \gamma ) - \operatorname { s i n } \gamma \big ) \| w _ { 2 } \| _ { 2 } , } \\ { 0 } & { { } = 2 \operatorname { s i n } \theta _ { 1 } - \pi \| w _ { 2 } \| _ { 2 } + \big ( ( \pi - \gamma ) - \operatorname { s i n } \gamma \big ) \| w _ { 1 } \| _ { 2 } . } \\ \end{aligned}
$$

Subtracting these two equations yields $( 2 \pi - \gamma - \operatorname { s i n } \gamma ) ( \| w _ { 1 } \| _ { 2 } - \| w _ { 2 } \| _ { 2 } ) = 0$ , and the coefficient is positive because $0 < \gamma < \pi$ . Hence $\| w _ { 1 } \| _ { 2 } = \| w _ { 2 } \| _ { 2 }$ , and the lemma follows with $r = \| w _ { 1 } \| _ { 2 }$ and $\kappa = p .$

## C.3.3 Exact scalar characterization

By Lemma $\mathrm { C . 4 } ,$ an out-of-plane stationary point is determined by a common norm r and an angle κ from v¯. It remains to find the pairs $( r , \kappa )$ that give stationary points. We recall $\theta _ { \alpha } ,   r _ { \alpha }$ , and $F _ { \alpha }$ from (3.6)–(3.8), and that $\kappa _ { \alpha }$ is the unique root of $F _ { \alpha }$ in $( 0 , \pi / 2 )$ by Lemma 3.4.

Proof of the characterization in Lemma 3.9. By Lemma C.4, after possibly swapping the students or replacing $\xi \mathrm { ~ b y ~ } { - \xi } ,$ every pair in question has the form

$$
w _ { 1 } = r ( \operatorname { c o s } \kappa \thinspace \bar { v } + \operatorname { s i n } \kappa \thinspace \xi ) , \qquad w _ { 2 } = r ( \operatorname { c o s } \kappa \thinspace \bar { v } - \operatorname { s i n } \kappa \thinspace \xi )\tag{C.29}
$$

for some $r > 0$ and $0 < \kappa < \pi / 2$ , and every such pair lies in span{v, ξ ¯ } outside the teacher plane. For the pair (C.29), all four teacher–student angles equal $\theta _ { \alpha } ( \kappa )$ by (3.6), and the angle between the students is $\gamma = 2 \kappa$ . We write

$$
\begin{aligned} { R ( r , \kappa ) } & { { } = 2 \operatorname { s i n } \theta _ { \alpha } ( \kappa ) - r \bigl ( \operatorname { s i n } ( 2 \kappa ) + 2 \kappa \bigr ) , } \\ { G _ { \alpha } ( r , \kappa ) } & { { } = \bigl ( \pi - \theta _ { \alpha } ( \kappa ) \bigr ) \operatorname { c o s } ( \alpha / 2 ) - ( \pi - 2 \kappa ) r \operatorname { c o s } \kappa . } \\ \end{aligned}
$$

Substituting (C.29) into (3.4) reduces its two vector equations to

$$
\begin{align*}\big (2G_{\alpha}(r,\kappa) + \cos \kappa   R(r,\kappa)\big )\bar{v} + \sin \kappa   R(r,\kappa)\xi &= 0, \\\big (2G_{\alpha}(r,\kappa) + \cos \kappa   R(r,\kappa)\big )\bar{v} - \sin \kappa   R(r,\kappa)\xi &= 0.\end{align*}
$$

Since sin $\kappa > 0$ , the pair is stationary if and only if

$$
R ( r , \kappa ) = 0 , \qquad G _ { \alpha } ( r , \kappa ) = 0 .
$$

Since $\sin ( 2 \kappa ) + 2 \kappa > 0$ , the first equation means $r = 2 \sin \theta _ { \alpha } ( \kappa ) / ( \sin ( 2 \kappa ) + 2 \kappa ) = r _ { \alpha } ( \kappa )$ . With this value of r, the second equation reads

$$
0 = G _ { \alpha } ( r _ { \alpha } ( \kappa ) , \kappa ) = \big ( \pi - \theta _ { \alpha } ( \kappa ) \big ) \operatorname { c o s } ( \alpha / 2 ) - ( \pi - 2 \kappa ) r _ { \alpha } ( \kappa ) \operatorname { c o s } \kappa = F _ { \alpha } ( \kappa ) .
$$

By Lemma 3.4, the pair is therefore stationary if and only if $\kappa = \kappa _ { \alpha }$ and $r = r _ { \alpha } ( \kappa _ { \alpha } )$

## C.3.4 Negative curvature

To finish the proof of Lemma 3.9, we move the two students toward different teachers, along the direction $( v _ { \Delta } , - v _ { \Delta } )$ , and show that the loss has negative curvature in this direction.

Proof of the strict-saddle claim in Lemma 3.9. Fix a stationary point (C.29) with $\kappa = \kappa _ { \alpha }$ and $r =$ $r _ { \alpha } ( \kappa _ { \alpha } )$ , and consider the perturbation $( v _ { \Delta } , - v _ { \Delta } )$ . Since $v _ { \Delta }$ is orthogonal to $\bar { w } _ { 1 }$ and $\bar { w } _ { 2 } ,$ the blocks in Lemma A.6 give, for i = 1, 2,

$$
\begin{aligned} { v _ { \Delta } ^ { \top } Q _ { 1 } ( w _ { i } , w _ { 3 - i } ) v _ { \Delta } } & { { } = \frac { \operatorname { s i n } ( 2 \kappa ) } { 2 \pi } , } \\ { v _ { \Delta } ^ { \top } Q _ { 1 } ( w _ { i } , v _ { j } ) v _ { \Delta } } & { { } = \frac { \operatorname { s i n } \theta _ { \alpha } ( \kappa ) } { 2 \pi r } \left( 1 + \frac { \operatorname { s i n } ^ { 2 } ( \alpha / 2 ) } { \operatorname { s i n } ^ { 2 } \theta _ { \alpha } ( \kappa ) } \right) , \qquad j \in \{ 1 , 2 \} , } \\ { v _ { \Delta } ^ { \top } Q _ { 2 } ( w _ { 1 } , w _ { 2 } ) v _ { \Delta } } & { { } = \frac { \pi - 2 \kappa } { 2 \pi } . } \\ \end{aligned}
$$

Consequently,

$$
\begin{aligned} { } & { { } ( v _ { \Delta } , - v _ { \Delta } ) ^ { \top } \nabla ^ { 2 } L ( w _ { 1 } , w _ { 2 } ) ( v _ { \Delta } , - v _ { \Delta } ) } \\ { } & { { } \quad = 1 + \frac { \operatorname { s i n } ( 2 \kappa ) } { \pi } - \frac { 2 \operatorname { s i n } \theta _ { \alpha } ( \kappa ) } { \pi r } \left( 1 + \frac { \operatorname { s i n } ^ { 2 } ( \alpha / 2 ) } { \operatorname { s i n } ^ { 2 } \theta _ { \alpha } ( \kappa ) } \right) - \frac { \pi - 2 \kappa } { \pi } . } \\ \end{aligned}
$$

Since $r = r _ { \alpha } ( \kappa )$ , (3.7) gives 2 sin $\theta _ { \alpha } ( \kappa ) / r = \sin ( 2 \kappa ) + 2 \kappa ,$ and therefore

$$
( v _ { \Delta } , - v _ { \Delta } ) ^ { \top } \nabla ^ { 2 } L ( w _ { 1 } , w _ { 2 } ) ( v _ { \Delta } , - v _ { \Delta } ) = - \frac { \operatorname { s i n } ( 2 \kappa ) + 2 \kappa } { \pi } \frac { \operatorname { s i n } ^ { 2 } ( \alpha / 2 ) } { \operatorname { s i n } ^ { 2 } \theta _ { \alpha } ( \kappa ) } < 0 .
$$

Thus every point of the out-of-plane family has a strictly negative Hessian direction.

## C.4 In-plane stationary points

In the teacher plane, each student is described by its norm and its angle from $\bar { v } ,$ and stationarity reduces to four scalar equations. Solving them for $0 < \alpha \leq \alpha _ { \star }$ ⋆ proves Lemma 3.10.

## C.4.1 Coordinates in the teacher plane

For $\varphi \in [ - \pi , \pi )$ , write $e ( \varphi ) = \cos \varphi   \bar { v } + \sin \varphi   v _ { \Delta }$ . Its derivative is the positively oriented unit tangent $e ^ { \prime } ( \varphi ) = - \sin \varphi   \bar { v } + \cos \varphi   v _ { \Delta }$ . For $\varphi , \vartheta \in \mathbb { R }$ , define their circular distance by

$$
d _ { \mathbb { S } ^ { 1 } } ( \varphi , \vartheta ) : = \operatorname* { m i n } _ { k \in \mathbb { Z } } | \varphi - \vartheta + 2 \pi k | = \operatorname { a r c c o s } \bigl ( \cos ( \varphi - \vartheta ) \bigr ) \in [ 0 , \pi ] .
$$

With l as in (A.1b), define

$$
\begin{aligned} { \mathcal { P } ( \varphi ) } & { { } = 2 \pi \Big ( l \big ( d _ { \mathbb { S } ^ { 1 } } ( \varphi , \alpha / 2 ) \big ) + l \big ( d _ { \mathbb { S } ^ { 1 } } ( \varphi , - \alpha / 2 ) \big ) \Big ) , } \\ { \mathcal { P } ^ { \prime } ( \varphi ) } & { { } = - \big ( \pi - d _ { \mathbb { S } ^ { 1 } } ( \varphi , \alpha / 2 ) \big ) \operatorname { s i n } ( \varphi - \alpha / 2 ) - \big ( \pi - d _ { \mathbb { S } ^ { 1 } } ( \varphi , - \alpha / 2 ) \big ) \operatorname { s i n } ( \varphi + \alpha / 2 ) . } \\ \end{aligned}
$$

The function P is 2π-periodic, even, and continuously differentiable. In these coordinates, (3.4) splits into a radial and a tangential equation for each student.

Lemma C.5 (Planar stationarity equations). Let $0 < \alpha < \pi$ , let $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ be nonzero, and write

$$
w _ { i } = \| w _ { i } \| _ { 2 } \mathop { { e } } ( \varphi _ { i } ) , \qquad \varphi _ { i } \in [ - \pi , \pi ) , \quad i = 1 , 2 ,
$$

and let $\gamma = d _ { \mathbb { S } ^ { 1 } } ( \varphi _ { 1 } , \varphi _ { 2 } )$ . Then $( w _ { 1 } , w _ { 2 } )$ is stationary if and only if

$$
\pi \| w _ { 1 } \| _ { 2 } + 2 \pi l ( \gamma ) \| w _ { 2 } \| _ { 2 } = \mathcal { P } ( \varphi _ { 1 } ) ,\tag{C.30}
$$

$$
\pi \| w _ { 2 } \| _ { 2 } + 2 \pi l ( \gamma ) \| w _ { 1 } \| _ { 2 } = \mathcal { P } ( \varphi _ { 2 } ) ,\tag{C.31}
$$

$$
\mathcal { P } ^ { \prime } ( \varphi _ { 1 } ) = ( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } \operatorname { s i n } ( \varphi _ { 2 } - \varphi _ { 1 } ) ,\tag{C.32}
$$

$$
\mathcal { P } ^ { \prime } ( \varphi _ { 2 } ) = ( \pi - \gamma ) \| w _ { 1 } \| _ { 2 } \operatorname { s i n } ( \varphi _ { 1 } - \varphi _ { 2 } ) .\tag{C.33}
$$

If in addition $0   <   \alpha   \le   \alpha _ { \star }$ , then $\mathcal { P } ^ { \prime } ( \varphi )   <   0$ for $0 < \varphi < \pi$ and $\mathcal { P } ^ { \prime } ( \varphi )   >   0 \; f o r \; { - } \pi   <   \varphi   <   0$ . In particular, the zeros of $\mathcal { P } ^ { \prime }$ are exactly the integer multiples of π.

Proof of Lemma C.5. The closed-form loss (A.10) gives

$$
2 \pi L = \frac { \pi } { 2 } ( \| w _ { 1 } \| _ { 2 } ^ { 2 } + \| w _ { 2 } \| _ { 2 } ^ { 2 } ) + 2 \pi \| w _ { 1 } \| _ { 2 } \| w _ { 2 } \| _ { 2 } l ( \gamma ) - \| w _ { 1 } \| _ { 2 } \mathcal { P } ( \varphi _ { 1 } ) - \| w _ { 2 } \| _ { 2 } \mathcal { P } ( \varphi _ { 2 } ) + \operatorname { c o n s t a n t } .
$$

Differentiating with respect to $\| w _ { 1 } \| _ { 2 }$ and ∥w<sub>2</sub>∥2 gives (C.30) and (C.31).

For the tangential equations, we write $B _ { i } = ( \pi - \theta _ { i 1 } ) v _ { 1 } + ( \pi - \theta _ { i 2 } ) v _ { 2 }$ . The direction equations $(A.13)\_(A.14)$ state that $( I - e ( \varphi _ { i } ) e ( \varphi _ { i } ) ^ { \top } ) \big ( B _ { i } - ( \pi - \gamma ) w _ { 3 - i } \big ) = 0$ . Since $e ^ { \prime } ( \varphi _ { i } ) \perp e ( \varphi _ { i } )$ , taking the inner product with $e ^ { \prime } ( \varphi _ { i } )$ removes the projection and gives $\langle e ^ { \prime } ( \varphi _ { i } ) , B _ { i } \rangle = ( \pi - \gamma ) \langle e ^ { \prime } ( \varphi _ { i } ) , w _ { 3 - i } \rangle$ . To identify the left-hand side with $\mathcal { P } ^ { \prime } ( \varphi _ { i } )$ , let $a = \pm \alpha / 2$ . If $\varphi \not \equiv a$ and $\varphi \not \equiv a + \pi$ modulo $2 \pi$ , then cos $d _ { \mathbb { S } ^ { 1 } } ( \varphi , a )   =   \cos ( \varphi - a )$ , and differentiating gives sin $d _ { \mathbb { S } ^ { 1 } } ( \varphi , a )   \partial _ { \varphi } d _ { \mathbb { S } ^ { 1 } } ( \varphi , a )   =   \sin ( \varphi - a )$ . Since $2 \pi l ^ { \prime } ( t ) = - ( \pi - t )$ sin t by (A.2) and $\langle e ^ { \prime } ( \varphi ) , e ( a ) \rangle = - \sin ( \varphi - a )$ , the chain rule gives

$$
\begin{aligned} { \frac { \partial } { \partial \varphi } 2 \pi l \big ( d _ { \mathbb { S } ^ { 1 } } ( \varphi , a ) \big ) } & { { } = 2 \pi l ^ { \prime } \big ( d _ { \mathbb { S } ^ { 1 } } ( \varphi , a ) \big ) \frac { \partial } { \partial \varphi } d _ { \mathbb { S } ^ { 1 } } ( \varphi , a ) = - \big ( \pi - d _ { \mathbb { S } ^ { 1 } } ( \varphi , a ) \big ) \operatorname { s i n } ( \varphi - a ) } \\ { } & { { } = \big ( \pi - d _ { \mathbb { S } ^ { 1 } } ( \varphi , a ) \big ) \langle e ^ { \prime } ( \varphi ) , e ( a ) \rangle . } \\ \end{aligned}
$$

With $v _ { 1 } = e ( \alpha / 2 ) ,   v _ { 2 } = e ( - \alpha / 2 ) ,   \theta _ { i 1 } = d _ { \mathbb { S } ^ { 1 } } ( \varphi _ { i } , \alpha / 2 )$ , and $\theta _ { i 2 } = d _ { \mathbb { S } ^ { 1 } } ( \varphi _ { i } , - \alpha / 2 )$ , it follows that

$$
\mathcal { P } ^ { \prime } ( \varphi _ { i } ) = ( \pi - \theta _ { i 1 } ) \langle e ^ { \prime } ( \varphi _ { i } ) , v _ { 1 } \rangle + ( \pi - \theta _ { i 2 } ) \langle e ^ { \prime } ( \varphi _ { i } ) , v _ { 2 } \rangle = \langle e ^ { \prime } ( \varphi _ { i } ) , B _ { i } \rangle .
$$

Since $\langle e ^ { \prime } ( \varphi _ { i } ) , e ( \varphi _ { 3 - i } ) \rangle = \sin ( \varphi _ { 3 - i } - \varphi _ { i } )$ , this gives $(C.32)\text{--}  (C.33)$

The computation above assumes that $e ( \varphi _ { i } ) \neq \pm v _ { 1 } , \pm v _ { 2 }$ , because $\varphi \mapsto d _ { \mathbb { S } ^ { 1 } } ( \varphi , a )$ is not differentiable at $\varphi \equiv a$ and $\varphi \equiv a + \pi$ The composition $\varphi \mapsto l ( d _ { \mathbb { S } ^ { 1 } } ( \varphi , a ) )$ is nevertheless differentiable at these points. Near $\varphi \equiv a$ the circular distance is $| \varphi - a |$ , and near $\varphi \equiv a + \pi$ it is $\pi - | \varphi - a - \pi |$ . Since the formula (A.1b) for l extends smoothly to R and $l ^ { \prime } ( 0 ) = l ^ { \prime } ( \pi ) = 0$ by (A.2), both one-sided derivatives vanish. Hence the formula for $\mathcal { P } ^ { \prime } ( \varphi _ { i } )$ holds for every $\varphi _ { i } ,$ and the tangential equations remain valid also when $\gamma = 0 { \mathrm { ~ o r ~ } } \gamma = \pi$ . Conversely, the gradient with respect to each student lies in the teacher plane, and the four equations say that its radial and tangential components vanish. Hence the four equations are equivalent to stationarity.

It remains to determine the sign of $\mathcal { P } ^ { \prime }$ when $0 < \alpha \leq \alpha _ { \star }$ . Since $\mathcal { P }$ is even, $\mathcal { P } ^ { \prime }$ is odd, so it suffices to consider $0 < \varphi < \pi$ . For $0 \leq \varphi \leq \alpha / 2$ , direct expansion gives

$$
\mathcal { P } ^ { \prime } ( \varphi ) = 2 \operatorname { s i n } \varphi \big ( \varphi \operatorname { c o t } \varphi \operatorname { s i n } ( \alpha / 2 ) - ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \big ) .
$$

For $0   <   \varphi   \leq   \alpha / 2$ , this is negative, because $\varphi$ cot $\varphi < 1$ and sin $\left( \alpha / 2 \right)   \leq   \left( \pi   -   \alpha / 2 \right) \cos ( \alpha / 2 )$ by Lemma C.1. For $\alpha / 2 \leq \varphi \leq \pi - \alpha / 2$ ,

$$
\mathcal { P } ^ { \prime } ( \varphi ) = 2 \big ( ( \alpha / 2 ) \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } \varphi - ( \pi - \varphi ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } \varphi \big ) .
$$

If $\varphi   \geq   \pi / 2$ , both terms are nonpositive and the second is negative. If $\alpha / 2   \leq   \varphi   <   \pi / 2$ , then $( \pi   -   \varphi )$ tan $\varphi \; > \; ( \alpha / 2 ) \tan ( \alpha / 2 )$ because $\pi   -   \varphi   >   \alpha / 2$ and tan $\varphi \; \geq \; \tan ( \alpha / 2 )$ ; multiplying by $\cos ( \alpha / 2 ) \cos \varphi > 0$ shows again that $\mathcal { P } ^ { \prime } ( \varphi ) < 0$ . Finally, for $\pi - \alpha / 2 \leq \varphi \leq \pi$ , we put $x = \pi - \varphi \in$ $[ 0 , \alpha / 2 ]$ and find

$$
\mathcal { P } ^ { \prime } ( \varphi ) = - 2 \big ( ( \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } x + x \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } x \big ) ,
$$

which is negative for $x > 0$ and vanishes at $x = 0$ , that is, at $\varphi = \pi$ . Together with $\mathcal { P } ^ { \prime } ( 0 ) = 0$ and the oddness of $\mathcal { P } ^ { \prime }$ , this proves the claims about the sign and the zeros of $\mathcal { P } ^ { \prime }$ ■

## C.4.2 Stationary points above the angle threshold

The assumption $\alpha \leq \alpha _ { \star }$ in the sign condition cannot be dropped. Above the threshold, $\mathcal { P } ^ { \prime }$ vanishes inside $( 0 , \alpha / 2 )$ , which gives the following stationary points.

Proposition C.6 (Additional stationary families above the threshold). Suppose $\alpha \in ( \alpha _ { \star } , \pi )$ . There is a unique $\varphi _ { 0 } \in ( 0 , \alpha / 2 )$ satisfying

$$
\varphi _ { 0 } \cot \varphi _ { 0 } = ( \pi - \alpha / 2 ) \cot ( \alpha / 2 ) .\tag{C.34}
$$

For $\sigma = \pm 1$ and every $s _ { 1 } , s _ { 2 } > 0$ with $s _ { 1 } + s _ { 2 } = \mathcal { P } ( \varphi _ { 0 } ) / \pi$ , the pair $( w _ { 1 } , w _ { 2 } ) = \big ( s _ { 1 } e ( \sigma \varphi _ { 0 } ) , s _ { 2 } e ( \sigma \varphi _ { 0 } ) \big )$ is stationary. These families are not among the configurations listed in Lemma 3.10.

Proof of Proposition C.6. The function $\varphi \mapsto \varphi$ cot $\varphi$ is strictly decreasing on $( 0 , \alpha / 2 )$ , since its derivative (sin φ cos $\varphi - \varphi ) / \sin ^ { 2 } \varphi$ is negative. Moreover, φ cot $\varphi \rightarrow 1$ as $\varphi \downarrow 0 ,$ and $( \alpha / 2 ) \cot ( \alpha / 2 ) <$ $( \pi - \alpha / 2 ) \cot ( \alpha / 2 )   <   1$ . Here the first inequality uses $\alpha   <   \pi ,$ and the second is equivalent to tan $( \alpha / 2 ) > \pi - \alpha / 2$ , which holds by Lemma C.1 because $\alpha > \alpha _ { \star }$ . Thus (C.34) has a unique root $\varphi _ { 0 } \in ( 0 , \alpha / 2 )$

The distances from $\varphi _ { 0 }$ to the two teachers, $\alpha / 2 - \varphi _ { 0 }$ and $\alpha / 2 + \varphi _ { 0 }$ , lie in $( 0 , \pi )$ . Since l is strictly decreasing on [0, π] by (A.2) and $l ( \pi ) = 0$ , it follows that $\mathcal { P } ( \varphi _ { 0 } ) > 0$ , so there are positive $s _ { 1 } , s _ { 2 }$ with the stated sum.

By the formula for $\mathcal { P } ^ { \prime }$ on $[ 0 , \alpha / 2 ]$ in the proof of Lemma C.5,

$$
\mathcal { P } ^ { \prime } ( \varphi ) = 2 \operatorname { s i n } \varphi \operatorname { s i n } ( \alpha / 2 ) \left( \varphi \operatorname { c o t } \varphi - ( \pi - \alpha / 2 ) \operatorname { c o t } ( \alpha / 2 ) \right)
$$

for $0 < \varphi < \alpha / 2$ , so $\mathcal { P } ^ { \prime } ( \varphi _ { 0 } ) = 0$ . For the pair in the proposition, $\gamma = 0$ , so the tangential equations reduce to $\mathcal { P } ^ { \prime } ( \varphi _ { 0 } ) = 0$ and both radial equations reduce to $\pi ( s _ { 1 } + s _ { 2 } ) = \mathcal { P } ( \varphi _ { 0 } )$ . By Lemma C.5, the pair is stationary. Since $0 < \varphi _ { 0 } < \alpha / 2$ , these points are not parallel to ±v¯ and differ from $( v _ { 1 } , v _ { 2 } )$ so they are not among the configurations in Lemma 3.10. ■

## C.4.3 Classification up to the angle threshold

We now return to $0 < \alpha \leq \alpha _ { \star }$ , which we assume for the rest of this subsection. The points $0 ,   \pm \alpha / 2 ,$ and $\pm ( \pi - \alpha / 2 )$ split $( - \pi , \pi )$ into the open intervals

$$
\begin{array} { l l l } { J _ { 2 } = ( - \pi , - \pi + \alpha / 2 ) , } & { J _ { 1 } = ( - \pi + \alpha / 2 , - \alpha / 2 ) , } & { J _ { 0 } = ( - \alpha / 2 , 0 ) , } \\ { I _ { 0 } = ( 0 , \alpha / 2 ) , } & { I _ { 1 } = ( \alpha / 2 , \pi - \alpha / 2 ) , } & { I _ { 2 } = ( \pi - \alpha / 2 , \pi ) . } \\ \end{array}
$$

The only symmetries of the loss that we use are the exchange of the two students and the reflection $\varphi \mapsto - \varphi$ across $\bar { v } ;$ the map $\varphi \mapsto \varphi + \pi$ is not a symmetry of the loss.

Proof of Lemma $\mathcal { J } . \mathcal { I } \mathcal { O } .$ As in Lemma C.5, we write $w _ { i } = \| w _ { i } \| _ { 2 }   e ( \varphi _ { i } )$ with $\varphi _ { i } \in [ - \pi , \pi )$ . Both $r _ { + }$ and r− in (3.5) are positive; for r−, this uses tan $. ( \alpha / 2 ) > \alpha / 2 .$

We first treat collinear directions. If $\gamma = 0$ , the two directions coincide, and the tangential equations $(C.32)\text{--}  (C.33)$ give $\mathcal { P } ^ { \prime } ( \varphi _ { 1 } ) = 0$ , so by Lemma C.5 the common direction is $\bar { v } \mathrm { ~ o r ~ } { - \bar { v } }$ . Since $2 \pi l ( 0 ) = \pi$ and

$$
\begin{aligned} { \mathcal { P } ( 0 ) } & { { } = 2 \big ( ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) + \operatorname { s i n } ( \alpha / 2 ) \big ) = \pi r _ { + } , } \\ { \mathcal { P } ( \pi ) } & { { } = 2 \big ( \operatorname { s i n } ( \alpha / 2 ) - ( \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \big ) = \pi r _ { - } , } \\ \end{aligned}
$$

the radial equations $(C.30)--(C.31) give $\| w _ { 1 } \| _ { 2 } + \| w _ { 2 } \| _ { 2 } = r _ { + }$$ in the first case and $\lVert w _ { 1 } \lVert _ { 2 } + \lVert w _ { 2 } \lVert _ { 2 } = r .$ − in the second. If $\gamma = \pi$ , the right-hand sides of the tangential equations vanish, so $\mathcal { P } ^ { \prime } ( \varphi _ { 1 } ) = \mathcal { P } ^ { \prime } ( \varphi _ { 2 } ) = 0$ and the two directions are v¯ and −v¯. After exchanging the students, $\left( \varphi _ { 1 } , \varphi _ { 2 } \right) = \left( 0 , - \pi \right)$ , and since $l ( \pi ) = 0$ , the radial equations give $\| w _ { 1 } \| _ { 2 } = r _ { + }$ and $\| w _ { 2 } \| _ { 2 } = r _ { - }$ This determines all stationary points with collinear directions.

Noncollinear directions. Assume now that $0 < \gamma < \pi$ . Multiplying the two tangential equations gives

$$
\mathcal { P } ^ { \prime } ( \varphi _ { 1 } ) \mathcal { P } ^ { \prime } ( \varphi _ { 2 } ) = - ( \pi - \gamma ) ^ { 2 } \| w _ { 1 } \| _ { 2 } \| w _ { 2 } \| _ { 2 } \sin ^ { 2 } ( \varphi _ { 2 } - \varphi _ { 1 } ) < 0.
$$

By Lemma C.5, one direction therefore lies in $( - \pi , 0 )$ and the other in $( 0 , \pi )$ . After relabeling, we write $\varphi _ { - } = \varphi _ { 1 } \in \left( - \pi , 0 \right)$ and $\varphi _ { + } = \varphi _ { 2 } \in ( 0 , \pi )$ . Since $\mathcal { P } ^ { \prime } ( \varphi _ { - } ) > 0$ , the tangential equation (C.32) gives $( \pi - \gamma ) \| w _ { 2 } \| _ { 2 } \operatorname { s i n } ( \varphi _ { + } - \varphi _ { - } ) > 0$ , so sin $\begin{array} { r } { . ( \varphi _ { + } - \varphi _ { - } ) > 0 } \end{array}$ . As $0 < \varphi _ { + } - \varphi _ { - } < 2 \pi$ , it follows that

$$
0 < \varphi _ { + } - \varphi _ { - } < \pi .\tag{C.35}
$$

Up to the exchange of the students and the reflection $\varphi \mapsto - \varphi ,$ , (C.35) leaves four cases for the intervals containing $\varphi _ { - }$ − and $\varphi _ { + }$ :

$$
\begin{array} { c | c c c } { \operatorname { c a s e } } & { } & { ( \varphi _ { - } , \varphi _ { + } ) } \\ { 1 } & { J _ { 0 } \times I _ { 0 } , } \\ { 2 } & { J _ { 0 } \times I _ { 1 } } & { \operatorname { o r , \; b y r e f i e c t i o n , \; } J _ { 1 } \times I _ { 0 } , } \\ { 3 } & { J _ { 2 } \times I _ { 0 } } & { \operatorname { o r , \; b y r e f i e c t i o n , \; } J _ { 0 } \times I _ { 2 } , } \\ { 4 } & { } & { J _ { 1 } \times I _ { 1 } . } \\ \end{array} .
$$

The products $J _ { 1 } \times I _ { 2 } , \: J _ { 2 } \times I _ { 1 }$ , and $J _ { 2 } \times I _ { 2 }$ are excluded by (C.35), since on them $\varphi _ { + } - \varphi _ { - } \geq \pi$ Directions at the endpoints $\pm \alpha / 2$ and $\pm ( \pi - \alpha / 2 )$ are included in the adjacent cases. We now show that these cases contain no stationary point other than $( w _ { 1 } , w _ { 2 } ) = ( v _ { 1 } , v _ { 2 } )$ , which lies on the boundary of Case 1.

Case 1: $\varphi _ { - } \in J _ { 0 }$ and $\varphi _ { + } \in I _ { 0 }$ We write $\varphi _ { + } = x$ and $\varphi _ { - } = - y$ with $0 < x , y \leq \alpha / 2$ , so that $\gamma = x + y ,$ and set $p = x - y$ . Then

$$
| p | \leq \gamma \leq \alpha < \pi .\tag{C.36}
$$

On $[ 0 , \alpha / 2 ]$ ,

$$
\mathcal { P } ( \varphi ) = 2 \Big ( \big ( ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) + \operatorname { s i n } ( \alpha / 2 ) \big ) \operatorname { c o s } \varphi + \varphi \operatorname { s i n } ( \alpha / 2 ) \operatorname { s i n } \varphi \Big ) ,
$$

and $\mathcal { P } ^ { \prime } ( \varphi )$ is given by the first formula in the proof of Lemma C.5. Here $\left( \varphi _ { 1 } , \varphi _ { 2 } \right) = \left( - y , x \right)$ . Since $\mathcal { P }$ is even and $( \pi - \gamma ) \sin \gamma > 0$ , the tangential equations give

$$
\| w _ { 1 } \| _ { 2 } = - \frac { \mathcal { P } ^ { \prime } ( x ) } { ( \pi - \gamma ) \operatorname { s i n } \gamma } , \qquad \| w _ { 2 } \| _ { 2 } = - \frac { \mathcal { P } ^ { \prime } ( y ) } { ( \pi - \gamma ) \operatorname { s i n } \gamma } ,
$$

and the radial equations read $\pi \| w _ { 2 } \| _ { 2 } + 2 \pi l ( \gamma ) \| w _ { 1 } \| _ { 2 } = \mathcal { P } ( x )$ and $\pi \| w _ { 1 } \| _ { 2 } + 2 \pi l ( \gamma ) \| w _ { 2 } \| _ { 2 } = \mathcal { P } ( y )$ Substituting the norms and multiplying by $( \pi - \gamma ) \sin \gamma$ , we obtain

$$
\begin{aligned} { - \pi \mathcal { P } ^ { \prime } ( y ) - 2 \pi l ( \gamma ) \mathcal { P } ^ { \prime } ( x ) } & { { } = ( \pi - \gamma ) \operatorname { s i n } \gamma \: \mathcal { P } ( x ) , } \\ { - \pi \mathcal { P } ^ { \prime } ( x ) - 2 \pi l ( \gamma ) \mathcal { P } ^ { \prime } ( y ) } & { { } = ( \pi - \gamma ) \operatorname { s i n } \gamma \: \mathcal { P } ( y ) . } \\ \end{aligned}
$$

After division by 2, both equations are linear and homogeneous in the nonzero vector $\left( \left( \pi -  \right. \right.$ $\alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) , \operatorname { s i n } ( \alpha / 2 ) \big )$ , with coefficient matrix

$$
M = \left( \begin{matrix} { \gamma \operatorname { s i n } y + \operatorname { s i n } \gamma \operatorname { s i n } x } & { - \gamma ( \pi - x ) \operatorname { c o s } y - \operatorname { s i n } \gamma ( \pi - y ) \operatorname { c o s } x } \\ { \gamma \operatorname { s i n } x + \operatorname { s i n } \gamma \operatorname { s i n } y } & { - \gamma ( \pi - y ) \operatorname { c o s } x - \operatorname { s i n } \gamma ( \pi - x ) \operatorname { c o s } y } \\ \end{matrix} \right) .
$$

Hence det $M = 0$ . Expanding the determinant and using $x + y = \gamma$ and $x - y = p$ , we find

$$
\begin{aligned} { \operatorname* { d e t } M } & { { } = ( \gamma ^ { 2 } - \operatorname { s i n } ^ { 2 } \gamma ) \big ( ( \pi - x ) \operatorname { s i n } x \operatorname { c o s } y - ( \pi - y ) \operatorname { s i n } y \operatorname { c o s } x \big ) } \\ { } & { { } = \frac { \gamma ^ { 2 } - \operatorname { s i n } ^ { 2 } \gamma } { 2 } \big ( ( 2 \pi - \gamma ) \operatorname { s i n } p - p \operatorname { s i n } \gamma \big ) . } \\ \end{aligned}
$$

Since $\gamma >$ sin $\gamma > 0$ , it follows that $( 2 \pi - \gamma ) \sin p   =   p \sin \gamma . \quad { \mathrm { I f ~ } } p   \neq   0 ,$ , this says that sin $| p | / | p | =$ sin $\gamma / ( 2 \pi - \gamma )$ . But $| p | \leq \gamma < \pi$ by $(\mathrm { C . 3 6 ) }$ , and sin $t / t$ is strictly decreasing on $( 0 , \pi )$ , so sin $| p | / | p | \geq$ sin $\gamma / \gamma >$ sin $\gamma / ( 2 \pi - \gamma )$ , a contradiction. Hence $p = 0$

Thus $x = y = \gamma / 2$ , and either of the two equations above becomes

$$
( \gamma + \operatorname { s i n } \gamma ) \left( ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } \frac { \gamma } { 2 } - \operatorname { s i n } ( \alpha / 2 ) \left( \pi - \frac { \gamma } { 2 } \right) \operatorname { c o s } \frac { \gamma } { 2 } \right) = 0 .
$$

Since $\gamma + \sin \gamma > 0$ , it follows that $( \pi - \gamma / 2 ) \cot ( \gamma / 2 )   =   ( \pi - \alpha / 2 ) \cot ( \alpha / 2 )$ . The function $\gamma \mapsto$ $( \pi - \gamma / 2 ) \cot ( \gamma / 2 )$ is strictly decreasing on $( 0 , \pi )$ , because its derivative is

$$
- \frac{\left( \pi - \frac{\gamma}{2} \right) + \sin \frac{\gamma}{2} \cos \frac{\gamma}{2}}{2 \sin^2 \frac{\gamma}{2}} < 0.
$$

Hence $\gamma = \alpha$ and $( \varphi _ { - } , \varphi _ { + } ) = ( - \alpha / 2 , \alpha / 2 )$ . Since $- \mathcal { P } ^ { \prime } ( \alpha / 2 ) = ( \pi - \alpha )$ sin α, the formulas for the norms give $\| w _ { 1 } \| _ { 2 } = \| w _ { 2 } \| _ { 2 } = 1$ . Thus the only stationary point in Case 1, including its boundary, is $( v _ { 1 } , v _ { 2 } )$ , up to the exchange of the students.

Case 2: $\varphi _ { - } \in J _ { 0 }$ and $\varphi _ { \pm } \in I _ { 1 }$ . By the reflection $\varphi \mapsto - \varphi ,$ , we may assume that $\varphi _ { - } \in J _ { 0 }$ and $\varphi _ { \pm }   \in   I _ { 1 }$ , including the endpoints except $\varphi _ { \pm }   =   \pi - \alpha / 2$ , which is treated in Case 3. We write $\varphi _ { 1 } = \varphi _ { - } = \alpha / 2 - b _ { 0 }$ and $\varphi _ { 2 } = \varphi _ { + } = \alpha / 2 + a _ { 0 }$ , and set $s = a _ { 0 } + b _ { 0 }$ and $\rho = \alpha - b _ { 0 }$ . Then $a _ { 0 } \geq 0$ $\alpha / 2 < b _ { 0 } \leq \alpha ,   s < \pi$ by (C.35), and $a _ { 0 } + \alpha < \pi$ because $\varphi _ { \pm } < \pi - \alpha / 2$

First suppose that $a _ { 0 } > 0$ and $\rho > 0$ . The teacher–student angles are $\theta _ { 1 1 } = b _ { 0 } ,   \theta _ { 1 2 } = \rho ,   \theta _ { 2 1 } = a _ { 0 }$ and $\theta _ { 2 2 } = a _ { 0 } + \alpha$ . Substituting them into (C.30)–(C.33), using the tangential equations to eliminate the radii, and collecting the coefficients of sin $b _ { 0 }$ , sin $a _ { 0 }$ , sin $\rho ,$ and sin $( a _ { 0 } + \alpha )$ , we obtain

$$
\begin{aligned} { 0 } & { { } = - a _ { 0 } ( 2 \pi - s ) \operatorname { s i n } b _ { 0 } + s ( 2 \pi - a _ { 0 } - \alpha ) \operatorname { s i n } \rho + \operatorname { s i n } s \big ( \rho \operatorname { s i n } ( a _ { 0 } + \alpha ) - b _ { 0 } \operatorname { s i n } a _ { 0 } \big ) , } \\ { 0 } & { { } = - b _ { 0 } ( 2 \pi - s ) \operatorname { s i n } a _ { 0 } + s \rho \operatorname { s i n } ( a _ { 0 } + \alpha ) + \operatorname { s i n } s \big ( ( 2 \pi - a _ { 0 } - \alpha ) \operatorname { s i n } \rho - a _ { 0 } \operatorname { s i n } b _ { 0 } \big ) . } \\ \end{aligned}
$$

We write $U = a _ { 0 }$ sin $b _ { 0 } ,   V = b _ { 0 }$ sin a0, $M = \left( 2 \pi - a _ { 0 } - \alpha \right)$ sin $\rho ,$ and $N = \rho \sin ( a _ { 0 } + \alpha )$ , which are all positive. Since $2 \pi - a _ { 0 } - \alpha = 2 \pi - s - \rho$ and $a _ { 0 } + \alpha = s + \rho ,$ these equations can be written as

$$
( 2 \pi - s ) U + \sin s   V = s M + \sin s   N ,\tag{C.37}
$$

$$
\sin s   U + ( 2 \pi - s ) V = \sin s   M + s N .\tag{C.38}
$$

and adding and subtracting them gives

$$
( 2 \pi - s + \sin s ) ( U + V ) = ( s + \sin s ) ( M + N ) ,\tag{C.39}
$$

$$
( 2 \pi - s - \operatorname { s i n } s ) ( U - V ) = ( s - \operatorname { s i n } s ) ( M - N ) .\tag{C.40}
$$

Since $0 < \rho < s + \rho < \pi$ , we have $2 \pi - s - \rho > s + \rho ,$ and since sin $t / t$ is strictly decreasing on $(0,\pi),   M > (s + \rho)$ sin $\rho > \rho \sin ( s + \rho ) = N$ . The coefficients in (C.40) are positive, so $U > V$ , that is, sin $b _ { 0 } / b _ { 0 } > \operatorname { s i n } a _ { 0 } / a _ { 0 }$ , and hence $a _ { 0 } > b _ { 0 }$ . Together with $b _ { 0 } > \alpha / 2$ and $s + \rho = a _ { 0 } + \alpha < \pi$ , this gives

$$
0 < \rho = \alpha - b _ { 0 } < b _ { 0 } < a _ { 0 } , \qquad b _ { 0 } < \frac { s } { 2 } , \qquad \rho < \operatorname* { m i n } \left\{ \frac { s } { 2 } , \pi - s \right\} .\tag{C.41}
$$

To compare $U - V$ with $M - N$ , we fix $s \in ( 0 , \pi )$ and introduce

$$
R _ { s } ( x ) = \frac { ( s - x ) \operatorname { s i n } x - x \operatorname { s i n } ( s - x ) } { ( s - x ) \operatorname { s i n } x + x \operatorname { s i n } ( s - x ) } , \qquad Q _ { s } ( x ) = \frac { ( 2 \pi - s - x ) \operatorname { s i n } x - x \operatorname { s i n } ( s + x ) } { ( 2 \pi - s - x ) \operatorname { s i n } x + x \operatorname { s i n } ( s + x ) } ,
$$

for $0 < x < s / 2$ and $0 < x < \operatorname* { m i n } \{ s / 2 , \pi - s \}$ , respectively. Both denominators are positive, the second because $0 < s   +   x < \pi$ . By (C.41), (U −V )/(U +V ) = Rs(b0) and $( M   -   N ) / ( M   +   N ) = Q _ { s } ( \rho )$ so dividing (C.40) by (C.39) gives

$$
R _ { s } ( b _ { 0 } ) = \Lambda _ { s } Q _ { s } ( \rho ) , \qquad \Lambda _ { s } = \frac { s - \operatorname { s i n } s } { s + \operatorname { s i n } s } \frac { 2 \pi - s + \operatorname { s i n } s } { 2 \pi - s - \operatorname { s i n } s } .\tag{C.42}
$$

As $x \downarrow 0 ,   R _ { s } ( x )$ and $Q _ { s } ( x )$ tend to $R _ { s } ( 0 ) = ( s - \sin s ) / ( s + \sin s )$ and $Q _ { s } ( 0 ) = ( 2 \pi - s - \sin s ) / ( 2 \pi -$ s + sin s), so $\Lambda _ { s } = R _ { s } ( 0 ) / Q _ { s } ( 0 )$

We next show that

$$
R _ { s } ( x ) < \frac { s - x } { s } R _ { s } ( 0 ) , \quad 0 < x < s / 2 ,\tag{C.43}
$$

$$
Q _ { s } ( x ) \geq \frac { s - x } { s } Q _ { s } ( 0 ) , \quad 0 < x < \operatorname* { m i n } \{ s / 2 , \pi - s \} .\tag{C.44}
$$

For the first bound, we write $A ( t )   =   \log ( t / \sin t )$ , which is positive for $0   <   t   <   \pi .$ , and $\psi ( t )   =$ $( t - \sin t ) / \big ( t ( t + \sin t ) \big )$ . Dividing the numerator and the denominator of $R _ { s } ( x )$ by sin x sin $( s - x )$ gives

$$
R _ { s } ( x ) = \operatorname { t a n h } \left( \frac { A ( s - x ) - A ( x ) } { 2 } \right) < \operatorname { t a n h } \left( \frac { A ( s - x ) } { 2 } \right) = ( s - x ) \psi ( s - x ) .
$$

To see that $\psi$ is nondecreasing on $( 0 , \pi )$ , we compute

$$
\psi ^ { \prime } ( t ) = \frac { \operatorname { s i n } ^ { 2 } t + 2 t \operatorname { s i n } t - t ^ { 2 } ( 1 + 2 \operatorname { c o s } t ) } { t ^ { 2 } ( t + \operatorname { s i n } t ) ^ { 2 } } .
$$

The numerator vanishes at $t = 0$ and has derivative $2 \big ( t ^ { 2 } \operatorname { s i n } t - ( 1 + \operatorname { c o s } t ) ( t - \operatorname { s i n } t ) \big ) \geq 0$ , because $\textstyle t - \operatorname { s i n } t { = } \int _ { 0 } ^ { t } ( 1 - \operatorname { c o s } u )   \mathrm { d } u { \leq } t ( 1 - \operatorname { c o s } t )$ implies $( 1 + \cos t ) ( t - \sin t )   \leq   t \sin ^ { 2 } t   \leq   t ^ { 2 }$ sin t. Hence $\begin{array} { r } { R _ { s } ( x ) < \mathring { ( s - x ) } \psi ( s ) = \frac { s - x } { s } R _ { s } ( 0 ) } \end{array}$ , which is (C.43).

For the second bound, we write $B ( t )   =   \log \bigl ( ( 2 \pi - t ) / \sin t \bigr )$ for $0 < t < \pi$ . In the same way, $Q _ { s } ( x ) = \operatorname { t a n h } \bigl ( ( B ( s + x ) - A ( x ) ) / 2 \bigr )$ , and we first show that

$$
B ( s + x ) - A ( x ) \geq \frac { s - x } { s } B ( s ) .\tag{C.45}
$$

With $A ( 0 ) = 0$ , the function $\begin{array} { r } { H _ { s } ( x ) = B ( s + x ) - A ( x ) - \frac { s - x } { s } B ( s ) } \end{array}$ vanishes at $x = 0 .$ , and

$$
H _ { s } ^ { \prime } ( x ) = \frac { B ( s ) } { s } - \left( \frac { 1 } { x } - \operatorname { c o t } x \right) - \left( \operatorname { c o t } ( s + x ) + \frac { 1 } { 2 \pi - s - x } \right) .
$$

The function $t \mapsto 1 / t - \cot t$ is increasing on $( 0 , \pi )$ , since its derivative $1 / \sin ^ { 2 } t - 1 / t ^ { 2 }$ is positive, and $t \mapsto \cot t + 1 / ( 2 \pi - t )$ is decreasing, since its derivative $- 1 / \sin ^ { 2 } t + 1 / ( \overset { \cdot } { 2 } \pi - t ) ^ { 2 }$ is negative. Because $x < s / 2$ and $s + x > s ,$

$$
H _ { s } ^ { \prime } ( x ) \geq \frac { B ( s ) } { s } - \left( \frac { 2 } { s } - \operatorname { c o t } \frac { s } { 2 } \right) - \left( \operatorname { c o t } s + \frac { 1 } { 2 \pi - s } \right) .
$$

Since $\cot ( s / 2 ) = 1 / \sin s +$ cot s, the right-hand side is nonnegative as soon as

$$
B(s) \geq 2 - \frac{s}{\sin s} + \frac{s}{2\pi - s}.\tag{C.46}
$$

Applying log $z \geq 2 { \left( z - 1 \right) } / { \left( z + 1 \right) }$ for $z > 1$ with $z = ( 2 \pi - s ) /$ sin s, we see that (C.46) follows from

$$
s \big ( ( 2 \pi - s ) ^ { 2 } - \operatorname { s i n } ^ { 2 } s \big ) \geq 4 ( 2 \pi - s ) \operatorname { s i n } ^ { 2 } s .\tag{C.47}
$$

$If $0 < s \leq 1$$ , then sin $s \leq s$ and $( 2 \pi - s ) / s { \geq } 2 \pi - 1 { > } 2 + \sqrt { 5 } ,$ which implies $( 2 \pi - s ) ^ { 2 } - s ^ { 2 } \geq$ $4 ( 2 \pi   -   s ) s$ and hence $(\mathrm{C.47)}$ If $1 \; \leq \; s \; < \; \pi$ , then $\sin ^ { 2 } s   \leq   1$ , and it is enough to show that $\chi ( s ) = s { \bigl ( } ( 2 \pi - s ) ^ { 2 } - 1 { \bigr ) } - 4 ( 2 \pi - s )$ is positive. Since $\chi ^ { \prime \prime } ( s ) = 6 s - 8 \pi < 0 \mathrm { o n } [ 1 , \pi ]$ , this follows from $\chi(1)=4\dot{(}\pi^{2}-3\pi+1\dot{)}>0$ and $\chi ( \pi ) = \pi ( \pi ^ { 2 } - 5 ) > 0$ . Thus (C.46) holds, so $H _ { s } ^ { \prime } \geq 0$ , and (C.45) follows from $H _ { s } ( 0 ) = 0$ . Since tanh is increasing, and concave on $[ 0 , \infty )$ with tanh $0 = 0$

$$
Q _ { s } ( x ) \geq \operatorname { t a n h } \left( \frac { s - x } { s } \frac { B ( s ) } { 2 } \right) \geq \frac { s - x } { s } \operatorname { t a n h } \left( \frac { B ( s ) } { 2 } \right) = \frac { s - x } { s } Q _ { s } ( 0 ) ,
$$

which is (C.44).

Since $0 < \rho < b _ { 0 }$ by (C.41), the two bounds give

$$
R _ { s } ( b _ { 0 } ) < \frac { s - b _ { 0 } } { s } R _ { s } ( 0 ) < \frac { s - \rho } { s } R _ { s } ( 0 ) = \Lambda _ { s } \frac { s - \rho } { s } Q _ { s } ( 0 ) \leq \Lambda _ { s } Q _ { s } ( \rho ) ,
$$

which contradicts (C.42). Hence there is no stationary point with $a _ { 0 } > 0$ and $\rho > 0$

It remains to treat the endpoints. If $\rho = 0$ and $a _ { 0 } > 0$ , then $M = N = 0$ , and $(C.37)\text{--}  (C.38)$ say that $( U , V )$ lies in the kernel of the matrix with diagonal entries $2 \pi - s$ and off-diagonal entries sin s. This matrix is invertible because $2 \pi - s > \sin s$ , so $U = V = 0$ , which contradicts $a _ { 0 } > 0$ . If $a _ { 0 } = 0$ then $\varphi _ { + } = \alpha / 2$ lies in the closure of Case 1, where the only stationary point is $( v _ { 1 } , v _ { 2 } )$ . Thus Case 2 contributes no further stationary point.

Case $\mathbf { 3 } { \colon \thinspace } \varphi _ { - } \in J _ { 2 }$ and $\varphi _ { + } \in I _ { 0 }$ . By reflection, we may assume that $\varphi _ { - } \in J _ { 2 }$ and $\varphi _ { + } \in I _ { 0 }$ , and we write $\varphi _ { + } = p$ and $\varphi _ { - } = - \pi + q$ with $0 \leq p , q \leq \alpha / 2$ . Then $\varphi _ { + } - \varphi _ { - } = \pi - ( q - p )$ , so (C.35) gives $p < q ,$ and $\gamma = \pi - \delta$ with $\delta = q - p \in ( 0 , \alpha / 2 ]$ . Substituting these directions into (C.30)–(C.33) and eliminating the two radii, we obtain

$$
0 = \sin \delta   A _ { p } + \delta B _ { p , q } - \pi C _ { q } ,\tag{C.48}
$$

where

$$
\begin{aligned} { A _ { p } } & { { } = 2 p \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } p - 2 ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } p , } \\ { B _ { p , q } } & { { } = 2 ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } q - 2 p \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } q + 2 \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } p \operatorname { s i n } \delta , } \\ { C _ { q } } & { { } = 2 q \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } q + \alpha \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } q . } \\ \end{aligned}
$$

By Lemma C.1, sin $\left| ( \alpha / 2 ) \leq ( \pi - \alpha / 2 ) \cos ( \alpha / 2 ) \right.$ . Since tan $p > p$ for $0 < p < \pi / 2$ , it follows that $A _ { p } { = } 2 p \operatorname { c o s } p \bigl ( \operatorname { s i n } ( \alpha / 2 ) - ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { t a n } p / p \bigr ) { < } 0$ for $p > 0$ , while $A _ { 0 } = 0$ . Thus $A _ { p } \leq 0$ Next, the middle term of $B _ { p , q }$ is nonpositive. Dropping it and using $\delta \leq q \leq \alpha / 2$ , cos $p \leq 1$ , and sin $\delta \leq \sin q < \pi \cos q$ , where the last inequality holds because tan $q \leq \operatorname { t a n } ( \alpha / 2 ) \leq \pi - \alpha / 2 < \pi$ , we obtain

$$
\begin{aligned} { \delta B _ { p , q } } & { { } \leq 2 \delta ( \pi - \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } q + 2 \delta \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } p \operatorname { s i n } \delta } \\ { } & { { } < \pi \alpha \operatorname { c o s } ( \alpha / 2 ) \operatorname { s i n } q + 2 \pi q \operatorname { s i n } ( \alpha / 2 ) \operatorname { c o s } q = \pi C _ { q } . } \\ \end{aligned}
$$

Hence the right-hand side of (C.48) is negative, a contradiction. Thus Case 3 contains no stationary point.

Case 4: $\varphi _ { - } \in J _ { 1 }$ and $\varphi _ { + } \in I _ { 1 }$ We write $\varphi _ { + } = \alpha / 2 + a _ { 0 }$ and $\varphi _ { - } = - \alpha / 2 - b _ { 0 }$ with $a _ { 0 } , b _ { 0 } \geq 0$ , so that $\gamma = \alpha + a _ { 0 } + b _ { 0 } < \pi$ and the teacher–student angles are $\theta _ { 1 1 } = b _ { 0 } + \alpha ,   \theta _ { 1 2 } = b _ { 0 } ,   \theta _ { 2 1 } = a _ { 0 }$ , and $\theta _ { 2 2 } = a _ { 0 } + \alpha$ . Substituting them into the equations of Lemma C.5 and eliminating the two radii, we obtain

$$
\begin{aligned} { 0 } & { { } = - \operatorname { s i n } \gamma \big ( ( \gamma - a _ { 0 } ) \operatorname { s i n } a _ { 0 } + ( \gamma - a _ { 0 } - \alpha ) \operatorname { s i n } ( a _ { 0 } + \alpha ) \big ) } \\ { } & { { } \quad - ( 2 \pi - \gamma ) \big ( a _ { 0 } \operatorname { s i n } ( b _ { 0 } + \alpha ) + ( a _ { 0 } + \alpha ) \operatorname { s i n } b _ { 0 } \big ) . } \\ \end{aligned}
$$

Both terms on the right are nonpositive, and the second is negative when $a _ { 0 } , b _ { 0 } > 0$ . Hence there is no stationary point with $a _ { 0 } , b _ { 0 } > 0$ . If exactly one of $a _ { 0 }$ and b<sub>0</sub> vanishes, the point lies in the closure of Case 2, and if both vanish, it is $( v _ { 1 } , v _ { 2 } )$

Together with the collinear directions, Cases 1–4 show that every stationary point is one of the configurations listed in Lemma 3.10.

Stationarity and curvature of the listed points. Conversely, every listed configuration is stationary. The pair $( v _ { 1 } , v _ { 2 } )$ reproduces the teacher, so the loss, which is nonnegative, vanishes there; it is therefore a global minimum. For two students along v¯, we have $\gamma = 0$ and $\mathcal { P } ^ { \prime } ( 0 ) = 0$ , and since $2 \pi l ( 0 ) = \pi$ and $\mathcal { P } ( 0 ) = \pi r _ { + }$ , the equations of Lemma C.5 hold exactly when $\lVert w _ { 1 } \lVert _ { 2 } + \lVert w _ { 2 } \lVert _ { 2 } = r _ { + }$ . The same computation for two students along −v¯ gives $\| w _ { 1 } \| _ { 2 } + \| w _ { 2 } \| _ { 2 } = r _ { - }$ . For the pair $( r _ { + } \bar { v } , - r _ { - } \bar { v } )$ we have $\mathcal { P } ^ { \prime } ( 0 ) = \mathcal { P } ^ { \prime } ( \pi ) = 0$ and $l ( \pi ) = 0$ , and the radial equations hold with the norms $r _ { + }$ and $r _ { - } .$ It remains to find a direction of negative curvature at each of these saddles. If both students are parallel to v¯, or both are parallel to −v¯, the Hessian in Lemma $\mathrm { A . 6 } ,$ restricted to perturbations $( t _ { 1 } v _ { \Delta } , t _ { 2 } v _ { \Delta } )$ , is

$$
H _ { v _ { \Delta } } = \left( \begin{matrix} { \frac { 1 } { 2 } - \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { \pi \| w _ { 1 } \| _ { 2 } } } & { \frac { 1 } { 2 } } \\ { \frac { 1 } { 2 } } & { \frac { 1 } { 2 } - \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { \pi \| w _ { 2 } \| _ { 2 } } } \\ \end{matrix} \right) ,
$$

The direction $( 1 , - 1 )$ , which moves the two students apart along $v _ { \Delta }$ , gives

$$
( 1 , - 1 ) H _ { v _ { \Delta } } ( 1 , - 1 ) ^ { \top } = - \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { \pi } \left( \frac { 1 } { \| w _ { 1 } \| _ { 2 } } + \frac { 1 } { \| w _ { 2 } \| _ { 2 } } \right) < 0 .
$$

At $( r _ { + } \bar { v } , - r _ { - } \bar { v } )$ , the off-diagonal Hessian block vanishes by the continuous extension in Lemma A.6, and the perturbation $( 0 , v _ { \Delta } )$ of the second student gives

$$
\frac { 1 } { 2 } - \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { \pi r _ { - } } = - \frac { \operatorname { s i n } ( \alpha / 2 ) + ( \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) } { 2 \bigl ( \operatorname { s i n } ( \alpha / 2 ) - ( \alpha / 2 ) \operatorname { c o s } ( \alpha / 2 ) \bigr ) } < 0 .
$$

Thus every listed configuration other than $( v _ { 1 } , v _ { 2 } )$ has a strictly negative Hessian direction. ■

## C.5 Completion of the squared-loss landscape theorem

The statements of Proposition 3.7 and Lemmas 3.8 to 3.10 assume $0 < \alpha \leq \pi / 2$ , but their proofs in the preceding subsections use only $0 < \alpha \leq \alpha _ { \star }$ , with $\alpha _ { \star }$ as in (3.3). These results therefore hold for every $\alpha \in ( 0 , \alpha _ { \star } ]$ , and they give the following extension of Theorem 3.5.

Theorem C.7 (Squared-loss landscape up to the angle threshold). Let $0 < \alpha \leq \alpha _ { \star }$ , and let $( w _ { 1 } , w _ { 2 } )$ with $w _ { 1 } , w _ { 2 } \neq 0$ be a stationary point of the squared loss (2.2). After possibly swapping the students, exactly one of the following holds:

(1) $w _ { 1 } = v _ { 1 }$ and $w _ { 2 } = v _ { 2 }$ . This is a global minimum.

(2) The pair belongs to one of the three in-plane families

$$
\begin{aligned} { w _ { 1 } = s _ { 1 } \bar { v } , \quad w _ { 2 } } & { { } = s _ { 2 } \bar { v } , \quad s _ { 1 } , s _ { 2 } > 0 , \quad s _ { 1 } + s _ { 2 } = r _ { + } , } \\ { w _ { 1 } = - s _ { 1 } \bar { v } , \quad w _ { 2 } } & { { } = - s _ { 2 } \bar { v } , \quad s _ { 1 } , s _ { 2 } > 0 , \quad s _ { 1 } + s _ { 2 } = r _ { - } , } \\ { w _ { 1 } } & { { } = r _ { + } \bar { v } , \quad w _ { 2 } = - r _ { - } \bar { v } . } \\ \end{aligned}
$$

Every such point has a strictly negative Hessian direction.

(3) Necessarily $d \geq 3$ , and there is a unit vector $\xi \perp \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ such that

$$
\begin{aligned} { w _ { 1 } } & { { } = r _ { \alpha } ( \kappa _ { \alpha } ) ( \operatorname { c o s } \kappa _ { \alpha }   \bar { v } + \operatorname { s i n } \kappa _ { \alpha }   \xi ) , } \\ { w _ { 2 } } & { { } = r _ { \alpha } ( \kappa _ { \alpha } ) ( \operatorname { c o s } \kappa _ { \alpha }   \bar { v } - \operatorname { s i n } \kappa _ { \alpha }   \xi ) . } \\ \end{aligned}
$$

Every such point has a strictly negative Hessian direction.

Consequently, every local minimum of the squared loss with $w _ { 1 } \neq 0$ and $w _ { \mathrm { 2 } } \neq 0$ is a global minimum.

Proof of Theorem C.7. By Lemma 3.3, the pair satisfies (3.4), so by Proposition 3.7 the vectors $v _ { 1 } , v _ { 2 } , w _ { 1 } , w _ { 2 }$ span a space of dimension at most three. If $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ , Lemma 3.10 shows that the pair is $( v _ { 1 } , v _ { 2 } )$ or belongs to one of the three families in (2), and that each point of these families has a strictly negative Hessian direction.

Otherwise, $d \geq 3 ,$ and there is a unit vector $\xi \perp \operatorname { s p a n } \{ v _ { 1 } , v _ { 2 } \}$ such that $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ \bar { v } , v _ { \Delta } , \xi \}$ By Lemma 3.8, $w _ { 1 } , w _ { 2 } \in \operatorname { s p a n } \{ \bar { v } , \xi \}$ , and Lemma 3.9 shows that the pair has the form in (3) and has a strictly negative Hessian direction. Since this pair does not lie in span $\{ v _ { 1 } , v _ { 2 } \}$ , the three cases are disjoint.

Conversely, the same lemmas show that every configuration in $( 1 ) – ( 3 )$ is stationary. The pair $( v _ { 1 } , v _ { 2 } )$ has zero loss, and every other stationary point has a strictly negative Hessian direction. Since a local minimum with $w _ { 1 } \neq 0$ and $w _ { 2 } \neq 0$ is stationary, it is a global minimum. ■

Proof of Theorem 3.5. Since $\pi / 2 < \alpha _ { \star }$ , the theorem is the restriction of Theorem C.7 to $0 < \alpha \leq$ $\pi / 2$ ■

## D Global convergence and boundary avoidance

For the proof of Theorem 4.3, we fix $d \geq 2$ and unit teachers with $\alpha = \angle ( v _ { 1 } , v _ { 2 } ) \in ( 0 , \pi / 2 ]$ , and we write $\Omega = \{ ( w _ { 1 } , w _ { 2 } ) \in \overline { { ( \mathbb { R } ^ { d } ) ^ { 2 } } } : w _ { 1 } \neq 0 , w _ { 2 } \neq 0 \}$ , its boundary $\partial \Omega = \{ ( w _ { 1 } , w _ { 2 } ) : w _ { 1 } = 0 { \mathrm { ~ o r ~ } } w _ { 2 } = 0 \}$ $\mathcal { G } \; = \; \{ ( v _ { 1 } , v _ { 2 } ) , ( v _ { 2 } , v _ { 1 } ) \}$ and $r _ { i } \; = \; \| w _ { i } \| _ { 2 }$ . A set is null if it has Lebesgue measure zero; on a manifold, this is understood in local coordinates. For the student output f in (2.1), the cross term $2 \mathbb { E } [ \phi ( \langle w _ { 1 } , x \rangle ) \phi ( \langle w _ { 2 } , x \rangle ) ]$ in $\mathbb { E } [ f ( x ) ^ { 2 } ]$ is nonnegative, and $\mathbb { E } [ \phi ( \langle w _ { i } , x \rangle ) ^ { 2 } ] = r _ { i } ^ { 2 } / 2$ by (A.1a). Since $f ^ { 2 } \leq 2 ( \widehat { f ^ { * } } ) ^ { 2 } + 2 ( \widehat { f } - f ^ { * } ) ^ { 2 }$ , we obtain, for all $w _ { 1 } , w _ { 2 } \in \mathbb { R } ^ { d }$

$$
\frac { 1 } { 2 } \big ( r _ { 1 } ^ { 2 } + r _ { 2 } ^ { 2 } \big ) \leq \mathbb { E } [ f ( x ) ^ { 2 } ] \leq 2 \mathbb { E } [ f ^ { * } ( x ) ^ { 2 } ] + 4 L ( w _ { 1 } , w _ { 2 } ) .\tag{D.1}
$$

Since L does not increase along gradient flow, every trajectory stays in a bounded set determined by its initial loss.

## D.1 Almost-everywhere avoidance of zero weights

For $w ( 0 ) \in \Omega$ , let $[ 0 , T )$ be the maximal interval on which the solution of gradient flow exists in Ω; it is well defined by Lemma A.1, and $T \in ( 0 , \infty ]$ depends on $w ( 0 )$ . A trajectory may leave Ω in finite time, and it may approach ∂Ω as $t \to \infty$ . We show that both happen only for a null set of initializations. The first lemma shows that the two weights cannot tend to zero together.

Lemma D.1 (Lower bound on $\| w _ { 1 } \| _ { 2 } + \| w _ { 2 } \| _ { 2 } )$ . For every $w ( 0 ) \in \Omega$ and $0 \leq t < T$

$$
r _ { 1 } ( t ) + r _ { 2 } ( t ) \geq r _ { - } + \big ( r _ { 1 } ( 0 ) + r _ { 2 } ( 0 ) - r _ { - } \big ) e ^ { - t } \geq \operatorname* { m i n } \{ r _ { 1 } ( 0 ) + r _ { 2 } ( 0 ) , \thinspace r _ { - } \} ,
$$

where $r _ { - }$ is defined in (3.5).

Proof of Lemma D.1. By Lemma $A.5, $\dot { r } _ { i } \geq ( r _ { - } - r _ { 1 } - r _ { 2 } ) / 2$$ for $i = 1 , 2$ . The sum therefore satisfies $\textstyle \frac { \operatorname { d } } { \operatorname { d } t } ( r _ { 1 } + r _ { 2 } ) \geq r _ { - } - ( r _ { 1 } + r _ { 2 } )$ , and Grönwall’s inequality gives the first inequality. The second holds because the middle expression is a convex combination of $r _ { 1 } ( 0 ) + r _ { 2 } ( 0 )$ and $r _ { - }$ ■

## D.1.1 Polar coordinates near $\{ w _ { 1 } = 0 \}$

By symmetry it suffices to study trajectories along which $w _ { 1 }$ tends to zero. We use the coordinates $( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } )$ , where $w _ { 1 } = r _ { 1 } \bar { w } _ { 1 }$ , and set

$$
\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) = l ( \theta _ { 1 1 } ) + l ( \theta _ { 1 2 } ) - r _ { 2 }   l ( \gamma ) ,
$$

with $\theta _ { 1 1 } , \theta _ { 1 2 } , \gamma$ as in (2.7). Substituting $w _ { 1 } = r _ { 1 } \bar { w } _ { 1 }$ into (A.10), with its convention at $w _ { 1 } = 0$ , gives

$$
L ( r _ { 1 } \bar { w } _ { 1 } , w _ { 2 } ) = L ( 0 , w _ { 2 } ) - r _ { 1 } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) + \frac { r _ { 1 } ^ { 2 } } { 4 } .\tag{D.2}
$$

For a nonzero vector b, (A.2) shows that the spherical gradient of $u \mapsto l ( \angle ( u , b ) )$ at $\bar { w } _ { 1 }$ is

$$
\nabla _ { \mathbb { S } ^ { d - 1 } } \big [ l ( \angle ( \cdot , b ) ) \big ] ( \bar { w } _ { 1 } ) = p \big ( \angle ( \bar { w } _ { 1 } , b ) \big ) P _ { \bar { w } _ { 1 } } ^ { \perp } \bar { b } , \qquad p ( \theta ) = \frac { \pi - \theta } { 2 \pi } .\tag{D.3}
$$

With this formula, (A.15) and (A.13) become the first two equations below, and differentiating (D.2) in $w _ { 2 }$ gives the third:

$$
\dot { r } _ { 1 } = \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) - \frac { r _ { 1 } } { 2 } ,
$$

$$
\dot { \bar { w } } _ { 1 } = \frac { 1 } { r _ { 1 } } \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) ,\tag{D.4}
$$

$$
\dot { w } _ { 2 } = F _ { b } ( w _ { 2 } ) + r _ { 1 } \nabla _ { w _ { 2 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) ,
$$

where $F _ { b } ( w _ { 2 } ) = - \nabla _ { w _ { 2 } } L ( 0 , w _ { 2 } )$ ; thus $\dot { w } _ { 2 } = F _ { b } ( w _ { 2 } )$ is the gradient flow of L restricted to $\{ w _ { 1 } = 0 \}$ The factor $1 / r _ { 1 }$ in the second equation is removed by the rescaled time $\begin{array} { r } { \tau ( t )   =   \int _ { 0 } ^ { t } \mathrm { d } t ^ { \prime } / r _ { 1 } ( t ^ { \prime } ) } \end{array}$ With $\mathrm { { ' } } = \mathrm { { d } } / \mathrm { { d } } \tau$ , the triple $( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } )$ solves $( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } ) ^ { \prime } = X ( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } )$ , where the vector field X is $r _ { 1 }$ times the right-hand side of (D.4); its components are $r _ { 1 } ( \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) - r _ { 1 } / 2 ) , \: \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )$ and $r _ { 1 } ( F _ { b } ( w _ { 2 } ) + r _ { 1 } \nabla _ { w _ { 2 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) )$ . These formulas make sense for every $r _ { 1 } \in \mathbb { R }$ and every $\bar { w } _ { 1 } \in \mathbb { S } ^ { d - 1 }$ By Lemma $\mathrm { A . 1 }$ , the kernel in $( \mathrm { A . 1 a } )$ is $C ^ { 2 }$ in its two nonzero arguments, so $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )$ and $L ( 0 , w _ { 2 } )$ are $C ^ { 2 }$ in $( \bar { w } _ { 1 } , w _ { 2 } )$ for $w _ { 2 }   \neq   0$ . Hence X is a $C ^ { 1 }$ vector field on $\mathbb { R } \times \mathbb { S } ^ { d - 1 } \times \widetilde { ( \mathbb { R } ^ { d } \setminus \{ 0 \} ) }$ , and $X ( 0 , \bar { w } _ { 1 } , w _ { 2 } ) = ( 0 , \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) , 0 )$

The next lemma describes a trajectory whose first weight tends to zero.

Lemma D.2 (Behavior as $w _ { 1 }$ tends to zero). Let $w ( 0 ) \in \Omega$ , and suppose that $r _ { 1 } ( t ) \rightarrow 0$ as $t \uparrow T$ . If $T = \infty ,$ , suppose also that $\textstyle \int _ { 0 } ^ { \infty } \| \dot { w } ( t ) \| _ { 2 } \operatorname { d }  t < \infty$ . Then w2(t) converges to some $w _ { 2 , * } \neq 0 ,   \tau ( t ) \to \infty$ , and $\Psi _ { w _ { 2 } ( t ) } ( \bar { w } _ { 1 } ( t ) )$ converges to some $\psi _ { * } \leq 0 _ { \downarrow }$ , with $\psi _ { * } = 0 \mathit { i f }   T = \infty$ . Every limit point $u _ { * } \textit { o f } \bar { w } _ { 1 } ( t )$ as $t \uparrow T$ satisfies $\nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 , * } } ( u _ { * } ) = 0$ and $\Psi _ { w _ { 2 , * } } ( u _ { * } ) = \psi _ { * }$

Proof of Lemma D.2. By (D.1) and Lemma D.1, there are $0   <   c _ { 0 }   \leq   C _ { 0 }$ and $t _ { 0 }   <   T$ such that $r _ { 1 } ( t ) \leq C _ { 0 }$ and $c _ { 0 } \leq r _ { 2 } ( t ) \leq C _ { 0 }$ for $t _ { 0 } \leq t < T$ . On the compact set $\{ | r _ { 1 } | \leq C _ { 0 } , c _ { 0 } \leq \| w _ { 2 } \| _ { 2 } \leq C _ { 0 } \}$ the field X, its derivative, and the right-hand sides of the first and third equations in (D.4) are bounded.

If $T < \infty$ , then $\dot { w } _ { 2 }$ and $\dot { r } _ { 1 }$ are bounded on $[ t _ { 0 } , T )$ . Hence $w _ { 2 } ( t )$ converges, and $r _ { 1 } ( t ) \leq C ( T - t )$ for some $C ,$ so that $\begin{array} { r } { \tau ( t ) - \tau ( t _ { 0 } ) \geq C ^ { - 1 } \log \frac { T - t _ { 0 } } { T - t } \rightarrow \infty } \end{array}$ . If $T = \infty$ , then $w _ { 2 } ( t )$ converges because its path has finite length, and $\tau ( t ) - \tau ( t _ { 0 } ) \geq ( t - t _ { 0 } ) / C _ { 0 } \to \infty$ . In both cases $\| w _ { 2 , * } \| _ { 2 } \geq c _ { 0 }$ , and $\begin{array} { r } { \int _ { \tau ( t _ { 0 } ) } ^ { \infty } \| w _ { 2 } ^ { \prime } ( \tau ) \| _ { 2 } \operatorname { d } \tau = \int _ { t _ { 0 } } ^ { T } \| \dot { w } _ { 2 } ( t ) \| _ { 2 } \operatorname { d } t < \infty } \end{array}$

Let $\psi ( \tau ) \: = \: \Psi _ { w _ { 2 } ( \tau ) } ( \bar { w } _ { 1 } ( \tau ) )$ . Since $\bar { w } _ { 1 } ^ { \prime } \; = \; \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )$ , we have $\psi ^ { \prime } \: = \: \| \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \| _ { 2 } ^ { 2 } \: + \:$ $D _ { w _ { 2 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) [ w _ { 2 } ^ { \prime } ]$ . The last term is integrable, because $D _ { w _ { 2 } } \Psi$ is bounded on the compact set above and $w _ { 2 } ^ { \prime }$ is integrable. Since $\psi$ is bounded, ψ minus the integral of this term is bounded and nondecreasing. Hence ψ has a limit $\psi _ { * }$ , and $\begin{array} { r } { \int ^ { \infty } \| \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \| _ { 2 } ^ { 2 }   \mathrm { d } \tau   <   \infty } \end{array}$ . The derivative of $\tau \mapsto \| \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \| _ { 2 } ^ { 2 }$ is bounded, because $\bar { w } _ { 1 } ^ { \prime }$ and $w _ { 2 } ^ { \prime }$ are bounded and $\nabla _ { \mathbb { S } ^ { d - 1 } } \Psi$ is $C ^ { 1 }$ . Barbalat’s lemma therefore gives $\nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \to 0$ , and continuity gives the two conditions at every limit point $u _ { * }$

Finally, $\dot { r } _ { 1 }   =   \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )   -   r _ { 1 } / 2$ by (D.4). If $\psi _ { * }   >   0$ , then $\dot { r } _ { 1 }   \geq   \psi _ { * } / 4$ for t close to $T ,$ which contradicts $r _ { 1 } ( t ) \rightarrow 0$ . If $T = \infty$ and $\psi _ { * } < 0$ , then $\dot { r } _ { 1 } \leq \psi _ { * } / 2$ for all large t, so $r _ { 1 }$ reaches zero in finite time, which contradicts $T = \infty$ ■

## D.1.2 Equilibria of X with $r _ { 1 } = 0$

Let $\mathcal { Z } _ { 0 }$ be the set of points $( 0 , \bar { w } _ { 1 } , w _ { 2 } )$ with $w _ { 2 } \neq 0 ,   \nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) = 0$ and $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \leq 0$ . These points are equilibria of X, and by Lemma D.2, for a trajectory as in that lemma, the limit points of $( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } )$ lie in $\mathcal { Z } _ { 0 }$ . We show that the divergence of X is positive on $\mathcal { Z } _ { 0 }$ except at two points, so that trajectories staying near the other points form a null set.

Lemma D.3 (A sine inequality at equilibria of $X )$ . Let $( 0 , \bar { w } _ { 1 } , w _ { 2 } ) \in \mathcal { Z } _ { 0 }$ . Then $r _ { 2 }$ sin $\gamma \leq \sin \theta _ { 1 1 } +$ sin $\theta _ { 1 2 }$ , with equality if and only $\mathit { i f }   \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) = 0$ and

$$
( \bar { w } _ { 1 } , w _ { 2 } ) = ( - v _ { 1 } , v _ { 2 } ) \quad { o r } \quad ( \bar { w } _ { 1 } , w _ { 2 } ) = ( - v _ { 2 } , v _ { 1 } ) .\tag{D.5}
$$

Proof of Lemma D.3. For $\theta   \in   ( 0 , \pi )$ , define Q by $Q ( p ( \theta ) )   =   l ( \theta ) /$ sin θ, with p as in (D.3). By (A.1b), $Q ( p ( \theta ) ) / p ( \theta )   =$ cot $\theta + 1 / ( \pi - \theta )$ The function $l ( \theta ) / \sin \theta$ has derivative $- ( ( \pi - \theta ) +$ sin θ cos $\theta ) / ( 2 \pi \sin ^ { 2 } \theta )$ , which is negative because $\frac { 1 } { 2 } \big |$ sin $\begin{array} { r } { | 2 \theta | = \frac { 1 } { 2 } | \sin 2 ( \pi - \theta ) | < \pi - \theta , } \end{array}$ and second derivative $( 1 + ( \pi - \theta ) \cot \theta ) / ( \pi \sin ^ { 2 } \theta ) = 2 l ( \theta ) / \sin ^ { 3 } \theta$ , which is positive because $l > 0  on  [0, \pi)$ by Lemma A.2. The derivative of cot $\theta + 1 / ( \pi - \theta )$ is $1 / ( \pi - \theta ) ^ { 2 } - 1 / \sin ^ { 2 } \theta$ , which is negative because sin $\theta = \sin ( \pi - \theta ) < \pi - \theta$ Since p is affine and decreasing, Q is strictly increasing and strictly convex on $( 0 , 1 / 2 )$ , and $Q ( p ) / p$ is strictly increasing there.

By (D.3), the condition $\nabla _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) = 0$ reads

$$
p ( \theta _ { 1 1 } ) P _ { \bar { w } _ { 1 } } ^ { \perp } v _ { 1 } + p ( \theta _ { 1 2 } ) P _ { \bar { w } _ { 1 } } ^ { \perp } v _ { 2 } = r _ { 2 } p ( \gamma ) P _ { \bar { w } _ { 1 } } ^ { \perp } \bar { w } _ { 2 } ,\tag{D.6}
$$

and the norm of the right-hand side is $r _ { 2 } p ( \gamma )$ sin γ.

Since Q is defined only on $( 0 , 1 / 2 )$ , we first treat the case in which $\bar { w } _ { 1 }$ is aligned with a teacher, say $\theta _ { 1 1 } = 0$ , so that $\theta _ { 1 2 } = \alpha$ . Taking norms in (D.6) gives $p ( \alpha )$ sin $\alpha = r _ { 2 } p ( \gamma )$ sin γ, so $\gamma \in ( 0 , \pi )$ Since $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \leq 0$ and $l ( 0 ) = 1 / 2$

$$
\frac { 1 } { 2 } + l ( \alpha ) \leq r _ { 2 } l ( \gamma ) = p ( \alpha ) \operatorname { s i n } \alpha \: \frac { Q ( p ( \gamma ) ) } { p ( \gamma ) } , \qquad l ( \alpha ) = p ( \alpha ) \operatorname { s i n } \alpha \: \frac { Q ( p ( \alpha ) ) } { p ( \alpha ) } .
$$

Hence $Q ( p ( \gamma ) ) / p ( \gamma ) \: > \: Q ( p ( \alpha ) ) / p ( \alpha )$ , so $p ( \gamma )   >   p ( \alpha )$ and $r _ { 2 }$ sin $\gamma   =   p ( \alpha )$ sin $\alpha / p ( \gamma )   <$ sin α = sin $\theta _ { 1 1 } + \sin \theta _ { 1 2 }$

We may therefore assume that $\theta _ { 1 1 } , \theta _ { 1 2 } \neq 0$ . Let $S = \sin \theta _ { 1 1 } + \sin \theta _ { 1 2 }$ . Then $S > 0$ , since $S = 0$ would force $\theta _ { 1 1 } = \theta _ { 1 2 } = \pi$ and hence $v _ { 1 } = v _ { 2 }$ . A teacher with $\theta _ { 1 j } = \pi$ contributes nothing to $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )$ or to (D.6), because $l ( \pi ) = p ( \pi ) = 0$ , and we omit it from the sums below.

If the left-hand side of (D.6) vanishes, so does the right-hand side, and $\gamma \in \{ 0 , \pi \}$ . The case $\gamma = \pi$ is impossible, because then $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) = l ( \theta _ { 1 1 } ) + l ( \theta _ { 1 2 } ) > 0$ . Hence $\gamma = 0$ and r2 sin $\gamma = 0 < S$

Otherwise, let $\hat { p }$ be the norm of the left-hand side of (D.6) divided by S. The triangle inequality gives $0   <   \hat { p }   \leq   \left( p ( \theta _ { 1 1 } \right)$ sin $\theta _ { 1 1 } + p ( \theta _ { 1 2 } )$ sin $\theta _ { 1 2 } ) / S   <   1 / 2$ , where the last inequality holds because $p ( \theta _ { 1 j } ) < 1 / 2$ for $\theta _ { 1 j } \neq 0$ Taking norms in (D.6) gives $r _ { \mathrm { 2 } } p ( \gamma )$ sin $\gamma = S \hat { p } > 0$ 0, so $\gamma \in ( 0 , \pi )$ . By Jensen’s inequality for the convex function $Q$ with weights sin $\theta _ { 1 j } / S ,$ and then by the monotonicity of $Q ,$

$$
l ( \theta _ { 1 1 } ) + l ( \theta _ { 1 2 } ) = S \sum _ { j = 1 } ^ { 2 } \frac { \operatorname { s i n } \theta _ { 1 j } } { S } \mathop { Q } ( p ( \theta _ { 1 j } ) ) \geq S Q \Bigl ( \sum _ { j = 1 } ^ { 2 } \frac { \operatorname { s i n } \theta _ { 1 j } } { S } \mathop { p ( \theta _ { 1 j } ) } \Bigr ) \geq S Q ( \hat { p } ) .\tag{D.7}
$$

On the other hand, $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \leq 0$ gives

$$
l ( \theta _ { 1 1 } ) + l ( \theta _ { 1 2 } ) \leq r _ { 2 } l ( \gamma ) = r _ { 2 } p ( \gamma ) \operatorname { s i n } \gamma \frac { Q ( p ( \gamma ) ) } { p ( \gamma ) } = S \hat { p } \frac { Q ( p ( \gamma ) ) } { p ( \gamma ) } .
$$

Combining the two bounds, $Q ( \hat { p } ) / \hat { p } \leq Q ( p ( \gamma ) ) / p ( \gamma )$ . Hence $\hat { p } \leq p ( \gamma )$ , and $r _ { 2 }$ sin $\gamma = S \hat { p } / p ( \gamma ) \leq S$ which proves the inequality.

It remains to identify the case of equality. If $r _ { 2 }$ sin $\gamma = S$ , then $\hat { p } = p ( \gamma )$ , so equality holds in $( \mathrm { D . 7 ) }$ , in the triangle inequality, and in $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \leq 0$ . If both sin $\theta _ { 1 1 }$ and sin $\theta _ { 1 2 }$ were positive, strict convexity of $Q$ would give $\theta _ { 1 1 } = \theta _ { 1 2 }$ , and equality in the triangle inequality would make $P _ { \bar { w } _ { 1 } } ^ { \perp } v _ { 1 }$ and $P _ { \bar { w } _ { 1 } } ^ { \perp } v _ { 2 }$ positive multiples of each other. These projections have the same norm, and $\langle \bar { w } _ { 1 } , v _ { 1 } \rangle = \langle \bar { w } _ { 1 } , v _ { 2 } \rangle$ so $v _ { 1 } = v _ { 2 }$ , a contradiction. Hence one sine vanishes, say sin $\theta _ { 1 1 } = 0 ;$ since $\theta _ { 1 1 } \neq 0$ , we have $\theta _ { 1 1 } = \pi$ and $\bar { w } _ { 1 } = - v _ { 1 }$ . Then S = sin $\theta _ { \mathrm { 1 2 } } > 0$ and $\hat { p } = p ( \theta _ { 1 2 } )$ , so $p ( \gamma ) = p ( \theta _ { 1 2 } )$ gives $\gamma = \theta _ { 1 2 }$ , and $r _ { 2 }$ sin $\gamma = S$ gives $r _ { 2 } = 1$ . Now (D.6) gives $P _ { \bar { w } _ { 1 } } ^ { \perp } v _ { 2 } = P _ { \bar { w } _ { 1 } } ^ { \perp } \bar { w } _ { 2 }$ , and $\langle \bar { w } _ { 1 } , v _ { 2 } \rangle = \operatorname { c o s } \theta _ { 1 2 } = \operatorname { c o s } \gamma = \langle \bar { w } _ { 1 } , \bar { w } _ { 2 } \rangle$ , so $w _ { 2 } = v _ { 2 }$ The case sin $\theta _ { 1 2 } = 0$ gives $( \bar { w } _ { 1 } , w _ { 2 } ) = ( - v _ { 2 } , v _ { 1 } )$

Conversely, $\Psi _ { v _ { 2 } } ( u ) = l ( \angle ( u , v _ { 1 } ) )$ for every $u \in \mathbb { S } ^ { d - 1 }$ , because the two terms involving $v _ { 2 }$ cancel. This function is nonnegative and vanishes at $u = - v _ { 1 }$ , so both $\Psi _ { v _ { 2 } } ( - v _ { 1 } )$ and its spherical gradient vanish there. $\mathrm { A t } ( \bar { w } _ { 1 } , w _ { 2 } ) = ( - v _ { 1 } , v _ { 2 } )$ , we have $r _ { 2 } \operatorname { s i n } \gamma = \operatorname { s i n } ( \pi - \alpha ) = \operatorname { s i n } \theta _ { 1 1 } + \operatorname { s i n } \theta _ { 1 2 }$ . The point $( - v _ { 2 } , v _ { 1 } )$ is symmetric. ■ Lemma D.4 (Positive divergence of $X )$ . Let $\mathcal { Z }$ be the set $\mathcal { Z } _ { 0 }$ without the two points with $( \bar { w } _ { 1 } , w _ { 2 } )$ as in (D.5). Then div $X > 0 \mathit { o n } \mathcal { Z }$ , where the divergence and the volume on $\mathbb { R } \times \mathbb { S } ^ { d - 1 } \times ( \mathbb { R } ^ { \overset { \cdot } { d } } \setminus \{ 0 \} )$ are those of the product metric. Consequently, every compact $\mathcal { K } \subset \mathcal { Z }$ has a relatively compact open neighborhood U such that the set $\mathcal { T } ( U )$ of points of U whose forward orbit under X stays in $U$ is null.

Proof of Lemma $D . 4$ . At $r _ { 1 }   =   0$ , the derivative of the first component of X with respect to $r _ { 1 }$ is $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )$ , the divergence of the second component on the sphere is tr Hes $\operatorname { s } _ { \mathbb { S } ^ { d - 1 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )$ , and the third component has the factor $r _ { 1 }$ , so its divergence in $w _ { 2 }$ vanishes. To compute the trace, let b be a unit vector, $u   \in   \mathbb { S } ^ { d - 1 }$ and $\theta   =   \angle ( u , b )$ By (A.2), the first and second derivatives of l(arccos(·)) at cos θ are $( \pi - \theta ) / ( 2 \pi )$ and $1 / ( 2 \pi \sin \theta )$ . Hence the spherical Hessian of $u \mapsto l ( \angle ( u , b ) )$ is $\begin{array} { r } { \frac { 1 } { 2 \pi \sin \theta } P _ { u } ^ { \perp } b b ^ { \top } P _ { u } ^ { \perp } - \frac { ( \pi - \theta ) \cos \theta } { 2 \pi } P _ { u } ^ { \perp } } \end{array}$ , and its trace is $\begin{array} { r } { \frac { \sin \theta } { 2 \pi } - ( d - 1 ) \frac { ( \pi - \theta ) \cos \theta } { 2 \pi } = \frac { d \sin \theta } { 2 \pi } - ( d - 1 ) l ( \theta ) } \end{array}$ . This identity extends to $\theta \in \{ 0 , \pi \}$ by continuity, since Ψ is $C ^ { 2 }$ . Applying it to the three terms of $\Psi _ { w _ { 2 } }$ we obtain

$$
\operatorname { d i v } X ( 0 , \bar { w } _ { 1 } , w _ { 2 } ) = \frac { d } { 2 \pi } \bigl ( \operatorname { s i n } \theta _ { 1 1 } + \operatorname { s i n } \theta _ { 1 2 } - r _ { 2 } \operatorname { s i n } \gamma \bigr ) - ( d - 2 ) \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) .\tag{D.8}
$$

On $\mathcal { Z } ,$ the last term is nonnegative because $d \geq 2$ and $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \leq 0$ , and the first term is positive by Lemma D.3, since the points of equality are excluded. Hence div $X > 0$ on $\mathcal { Z }$

Let $\mathcal { K } \subset \mathcal { Z }$ be compact. By continuity, there are a relatively compact open neighborhood U of $\mathcal { K }$ and $c > 0$ such that div $X \geq c { \mathrm { ~ o n ~ } } U$ . Orbits that stay in U exist for all $\tau \geq 0$ , because U is relatively compact. For each integer $N \geq 1$ , the set of points of U whose orbit stays in $U$ on $[ 0 , N ]$ is open, by continuous dependence on initial conditions, and $\mathcal { T } ( U )$ is the intersection of these sets. Hence $\mathcal { T } ( U )$ is Borel. Let $\Phi _ { \tau }$ be the flow of $X$ . For $\tau > 0 ,   \Phi _ { \tau }$ maps $\mathcal { T } ( U )$ injectively into $U ,$ and by Liouville’s formula its Jacobian determinant on $\mathcal { T } ( U )$ is exp $\begin{array} { r } { \int _ { 0 } ^ { \tau } ( \operatorname { d i v } X ) \circ \Phi _ { \tau ^ { \prime } }   \mathrm { d } \tau ^ { \prime } \geq e ^ { c \tau } } \end{array}$ . Hence vol $\mathbb { I } ( U ) \geq e ^ { c \tau }$ vo $\mathbb { I } ( \mathcal { T } ( U ) )$ , and letting $\tau \to \infty$ gives vol $\iota ( { \mathcal { T } } ( U ) ) = 0$ ■

We now turn this lemma into a statement about the original variables.

Lemma D.5. There are null sets $\mathcal { B } _ { 1 } , \mathcal { B } _ { 2 } , \ldots \; \subset \; \Omega$ with the following property. Let w be as in Lemma D.2, and suppose that no limit point of $\dot { \cdot } \left( \bar { w } _ { 1 } ( t ) , w _ { 2 } ( t ) \right)$ as $t \uparrow T$ is one of the two points in (D.5). Then there is n such that $w ( t ) \in \mathcal { B } _ { n }$ for all t sufficiently close to $T .$

Proof of Lemma D.5. For $n \geq 1$ , let $\mathcal { K } _ { n }$ be the set of points $( 0 , \bar { w } _ { 1 } , w _ { 2 } ) \in \mathcal { Z }$ with $1 / n \leq \| w _ { 2 } \| _ { 2 } \leq n$ whose distance from the two excluded points is at least $1 / n$ . Each $\mathcal { K } _ { n }$ is closed and bounded, hence compact. Let $U _ { n }$ be the neighborhood of $\mathcal { K } _ { n }$ given by Lemma D.4. The map $( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } ) \mapsto ( r _ { 1 } \bar { w } _ { 1 } , w _ { 2 } )$ is smooth between manifolds of dimension $2 d ,$ so it maps the null set $\mathcal { T } ( U _ { n } )$ onto a null set; let $\mathcal { B } _ { n }$ be its intersection with Ω.

Let w be as in the lemma. By Lemma D.2, the set of limit points of $( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } )$ as $\tau \to \infty$ is a compact subset of $\mathcal { Z }$ . It has positive distance from the two excluded points, so it lies in some $\mathcal { K } _ { n }$ Since $( r _ { 1 } , \bar { w } _ { 1 } , w _ { 2 } )$ stays bounded, it approaches this limit set as $\tau \to \infty$ , and hence lies in $U _ { n }$ for all large τ . It therefore lies in $\mathcal { T } ( U _ { n } )$ for all large $\tau ,$ and $w ( t ) \in \mathcal { B } _ { n }$ for all t close to $T$ ■

## D.1.3 The equilibria $( 0 , - v _ { 1 } , v _ { 2 } )$ and $( 0 , - v _ { 2 } , v _ { 1 } )$

At the two points in (D.5), both terms in (D.8) vanish, so Lemma D.4 does not apply. We treat $( \bar { w } _ { 1 } , w _ { 2 } ) = ( - v _ { 1 } , v _ { 2 } )$ ; exchanging $v _ { 1 }$ and $v _ { 2 }$ gives the other point. We show that a trajectory reaching this point in finite time does so at explicit rates, and that, after a blow-up of the variables by these rates, it lies on a manifold of dimension less than 2d.

We write $\bar { w } _ { 1 } = \exp _ { - v _ { 1 } } z { \mathrm { ~ w i t h ~ } } z \in v _ { 1 } ^ { \perp }$ , where $\exp _ { - v _ { 1 } }$ is the exponential map of the sphere at $- v _ { 1 }$ , whose tangent space there is $v _ { 1 } ^ { \perp }$ , and we let $\mathsf { G } ( z )$ be the matrix of the round metric in these normal coordinates. Then $\mathsf { G } ( 0 ) = I ,$ , the first derivatives of G vanish at $z = 0 .$ and $\mathsf { G } ( z ) z = z$ by the Gauss lemma. In rescaled time, the angular equation reads $\begin{array} { r } { z ^ { \prime } = \mathsf { G } ( z ) ^ { - 1 } \nabla _ { z } \Psi _ { w _ { 2 } } ( \exp _ { - v _ { 1 } } z ) } \end{array}$ , and therefore $\langle z , z ^ { \prime } \rangle = \langle z , \nabla _ { z } \Psi _ { w _ { 2 } } ( \exp _ { - v _ { 1 } } z ) \rangle$ . We write $K ( u , v ) = \| u \| _ { 2 } \| v \| _ { 2 } l ( \angle ( u , v ) )$ for the kernel in $( \mathrm { A . 1 a } )$ , so that $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) { = } K ( \bar { w } _ { 1 } , v _ { 1 } ) + K ( \bar { w } _ { 1 } , v _ { 2 } ) - K ( \bar { w } _ { 1 } , w _ { 2 } )$ . Since $\angle ( \exp _ { - v _ { 1 } } z , v _ { 1 } ) = \pi - \| z \| _ { 2 }$ the first term equals $l ( \pi - \| z \| _ { 2 } ) = ( \operatorname { s i n } \| z \| _ { 2 } - \| z \| _ { 2 } \operatorname { c o s } \| z \| _ { 2 } ) / ( 2 \pi ) = \| z \| _ { 2 } ^ { 3 } a _ { 0 } ( \| z \| _ { 2 } ^ { 2 } )$ , and its gradient is $\| z \| _ { 2 } z   a _ { 1 } ( \| z \| _ { 2 } ^ { 2 } )$ , where $a _ { 0 }$ and $a _ { 1 }$ are real analytic with $a _ { 0 } ( 0 ) = 1 / ( 6 \pi )$ and $a _ { 1 } ( 0 ) = 1 / ( 2 \pi )$ . By (A.9),

$$
G _ { 0 } : = \nabla _ { w _ { 2 } } K ( - v _ { 1 } , w _ { 2 } ) \big | _ { w _ { 2 } = v _ { 2 } } = \frac { \operatorname { s i n } \alpha \: v _ { 2 } - \alpha v _ { 1 } } { 2 \pi } , \qquad F _ { b } ( v _ { 2 } ) = \frac { \operatorname { s i n } \alpha \: v _ { 2 } + ( \pi - \alpha ) v _ { 1 } } { 2 \pi } ,
$$

and a direct computation gives $G _ { 0 } ^ { \top } F _ { b } ( v _ { 2 } ) = - \nu _ { \alpha }$ , where

$$
\nu _ { \alpha } = \frac { \alpha ( \pi - \alpha ) - \operatorname { s i n } ^ { 2 } \alpha - ( \pi - 2 \alpha ) \operatorname { s i n } \alpha \operatorname { c o s } \alpha } { 4 \pi ^ { 2 } } .
$$

The numerator vanishes at $\alpha = 0$ and has derivative $2 ( \pi - 2 \alpha ) \sin ^ { 2 } \alpha$ , which is positive on $( 0 , \pi / 2 )$ hence $\nu _ { \alpha }   >   0$ for $\alpha   \in   ( 0 , \pi / 2 ]$ Since $F _ { b } ( v _ { 2 } ) \neq 0$ , the flow ẇ ${ \bf \Phi } _ { 2 }   =   F _ { b } ( w _ { 2 } )$ passes through v2 with nonzero velocity, and we first straighten its orbit near $v _ { 2 }$

Lemma D.6 (Coordinates near $v _ { 2 } )$ . There are a cubic polynomial curve Γ with $\Gamma ( 0 ) = v _ { 2 } ,   \Gamma ^ { \prime } ( 0 ) =$ $F_{b}(v_{2}), \Gamma^{\prime\prime}(0) = DF_{b}(v_{2})F_{b}(v_{2})$ and $\Gamma ^ { \prime } ( s ) = - F _ { b } ( \Gamma ( s ) ) + O ( s ^ { 3 } )$ as $s \downarrow 0 ,$ , and a linear isometry $J   :   \mathbb { R } ^ { d - 1 }   \to   F _ { b } ( v _ { 2 } ) ^ { \perp }$ , such that $\chi ( s , y )   =   \Gamma ( s )   +   J y$ is a real-analytic diffeomorphism from a neighborhood of $( 0 , 0 )$ onto a neighborhood of $v _ { 2 }$ . Writing $w _ { 2 } = \chi ( s , y )$ along the trajectory, the third equation in (D.4) reads

$$
\dot { s } = - 1 + R _ { s } ( s , y ) + r _ { 1 } B _ { s } ( s , y , z ) , \qquad \dot { y } = R _ { y } ( s , y ) + r _ { 1 } B _ { y } ( s , y , z ) ,\tag{D.9}
$$

where $B = ( B _ { s } , B _ { y } )$ is real analytic near the origin, $R = ( R _ { s } , R _ { y } )$ is $C ^ { 1 }$ , and, for some $C , \delta > 0$ $\| R ( s , y ) \| _ { 2 } \leq C ( s ^ { 3 } + \| y \| _ { 2 } )$ whenever $0 \leq s \leq \delta$ and $\| y \| _ { 2 } \leq \delta$ . Moreover, for every $\Lambda < \infty$ , after decreasing $\delta ,$ there is a real-analytic function Rb on a neighborhood of $\{ 0 \} \times \{ \hat { y } : \| \hat { y } \| _ { 2 } \leq \Lambda \}$ such that $R ( s , s ^ { 3 } \hat { y } ) = s ^ { 3 } \widehat { R } ( s , \hat { y } ) \; \mathit { f o r } \; 0 \leq s \leq \delta$ and $\| \hat { y } \| _ { 2 } \leq \Lambda$

Proof of Lemma D.6. For $w _ { 2 } = v _ { 2 } + s \omega$ with $s > 0$ and $P _ { v _ { 2 } } ^ { \perp } \omega \neq 0 ,   ( \mathrm { A . 9 ) }$ gives

$$
\nabla _ { w _ { 2 } } K ( w _ { 2 } , v _ { 2 } ) = \frac { v _ { 2 } } { 2 } + \frac { 1 } { 2 \pi } \left( \frac { s \| P _ { v _ { 2 } } ^ { \perp } \omega \| _ { 2 } } { \| w _ { 2 } \| _ { 2 } ^ { 2 } } \thinspace w _ { 2 } - \operatorname { a r c t a n } \Biggl ( \frac { s \| P _ { v _ { 2 } } ^ { \perp } \omega \| _ { 2 } } { 1 + s \langle v _ { 2 } , \omega \rangle } \Biggr ) \thinspace v _ { 2 } \right) .
$$

The right-hand side is real analytic in $( s , \omega )$ near $( 0 , - F _ { b } ( v _ { 2 } ) )$ , because $\begin{array} { r } { P _ { v _ { 2 } } ^ { \perp } F _ { b } ( v _ { 2 } ) = \frac { \pi - \alpha } { 2 \pi } P _ { v _ { 2 } } ^ { \perp } v _ { 1 } \neq 0 } \end{array}$ Replacing $\nabla _ { w _ { 2 } } K ( w _ { 2 } , v _ { 2 } )$ by it in $F _ { b } ( w _ { 2 } ) = - w _ { 2 } / 2 + \nabla _ { w _ { 2 } } K ( w _ { 2 } , v _ { 1 } ) + \nabla _ { w _ { 2 } } \tilde { K } ( w _ { 2 } , v _ { 2 } )$ defines a realanalytic function $\widetilde { F } ( s , \omega )$ near $( 0 , - F _ { b } ( v _ { 2 } ) )$ with $\widetilde { F } ( s , \omega ) = F _ { b } ( v _ { 2 }   +   s \omega )$ for $s > 0$ and $\widetilde { F } ( 0 , \omega ) = F _ { b } ( v _ { 2 } )$ for all $\omega .$ In particular, $D _ { \omega } \widetilde { F } ( 0 , \cdot )$ and $D _ { \omega } ^ { 2 } \widetilde { F } ( 0 , \cdot )$ vanish, and $\partial _ { s } \widetilde { F } ( 0 , \omega ) = D F _ { b } ( v _ { 2 } ) \omega$ , since $F _ { b }$ is $C ^ { 1 }$ by Lemma A.1.

Define

$$
\omega _ { 1 } = - \frac { 1 } { 2 } \partial _ { s } \widetilde { F } ( 0 , - F _ { b } ( v _ { 2 } ) ) , \qquad \omega _ { 2 } = - \frac { 1 } { 3 } \Big ( \frac { 1 } { 2 } \partial _ { s } ^ { 2 } \widetilde { F } ( 0 , - F _ { b } ( v _ { 2 } ) ) + D _ { \omega } \partial _ { s } \widetilde { F } ( 0 , - F _ { b } ( v _ { 2 } ) ) [ \omega _ { 1 } ] \Big ) ,
$$

and $\Gamma ( s ) = v _ { 2 } + s   \omega ( s )$ with $\omega ( s ) = - F _ { b } ( v _ { 2 } ) + s \omega _ { 1 } + s ^ { 2 } \omega _ { 2 }$ Expanding $\widetilde { F } ( s , \omega ( s ) )$ in s, and using that $D _ { \omega } \widetilde { F } ( 0 , \cdot )$ and $\widehat { D _ { \omega } ^ { 2 } F } ( 0 , \cdot )$ vanish, we find that the coefficients of 1, s and $s ^ { 2 }$ in $\widetilde { F } ( s , \omega ( s ) ) + \Gamma ^ { \prime } ( s )$ vanish. This proves $\Gamma ^ { \prime } ( s ) = - F _ { b } ( \Gamma ( s ) ) + O ( s ^ { 3 } )$ , and $\Gamma ^ { \prime \prime } ( 0 ) = 2 \omega _ { 1 } = D F _ { b } ( v _ { 2 } ) F _ { b } ( v _ { 2 } )$

Fix a linear isometry $J   :   \mathbb { R } ^ { d - 1 }   \to   F _ { b } ( v _ { 2 } ) ^ { \perp }$ The matrix $[ \Gamma ^ { \prime } ( s ) \quad J ]$ is invertible for small $s ,$ because $\Gamma ^ { \prime } ( 0 )$ is orthogonal to the range of J. By the inverse function theorem, $\chi$ is a real-analytic diffeomorphism near (0, 0). Define

$$
\begin{aligned} { R ( s , y ) } & { { } = [ \Gamma ^ { \prime } ( s ) J ] ^ { - 1 } \big ( F _ { b } ( \chi ( s , y ) ) + \Gamma ^ { \prime } ( s ) \big ) , } \\ { B ( s , y , z ) } & { { } = [ \Gamma ^ { \prime } ( s ) J ] ^ { - 1 } \nabla _ { w _ { 2 } } \Psi _ { w _ { 2 } } ( \operatorname { e x p } _ { - v _ { 1 } } z ) \big | _ { w _ { 2 } = \chi ( s , y ) } . } \\ \end{aligned}
$$

Since $\dot { w } _ { 2 } = \Gamma ^ { \prime } ( s ) \dot { s } + J \dot { y }$ , the third equation in (D.4) becomes (D.9). The function R is $C ^ { 1 }$ because $F _ { b }$ is. The function B is real analytic, because $\nabla _ { w _ { 2 } } \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) \: = \: - \nabla _ { w _ { 2 } } K ( \bar { w } _ { 1 } , w _ { 2 } )$ and the angle between $\exp _ { - v _ { 1 } } z$ and $\chi ( s , y )$ stays near $\pi - \alpha \in (0, \pi)$ , where $K$ is analytic. By the property of Γ, $R ( s , 0 ) = O ( s ^ { 3 } \dot { ) }$ , and R is Lipschitz in $y ;$ this gives the bound on $R .$

Finally, for bounded $\hat { y }$ we have $\chi ( s , s ^ { 3 } \hat { y } ) = v _ { 2 } + s \big ( \omega ( s ) + s ^ { 2 } J \hat { y } \big )$ . Since $D _ { \omega } \widetilde { F } ( 0 , \cdot )$ and $D _ { \omega } ^ { 2 } \widetilde { F } ( 0 , \cdot )$ vanish, the coefficients of 1, s and $s ^ { 2 }$ in $\widetilde { F } ( s , \omega ( s ) + s ^ { 2 } J \hat { y } ) + \Gamma ^ { \prime } ( s )$ do not depend on $\hat { y } ,$ and so they vanish. Dividing this analytic function by $s ^ { 3 }$ and multiplying by $[ \Gamma ^ { \prime } ( s ) J ] ^ { - 1 }$ defines $\widehat { R } ( s , \hat { y } )$ , which satisfies $R ( s , s ^ { 3 } \dot { \hat { y } } ) = s ^ { 3 } \widehat { R } ( \dot { s } , \hat { y } )$ for $s > 0$ ■

Along a trajectory that reaches $( 0 , - v _ { 1 } , v _ { 2 } )$ at time $T ,$ we will see in Lemma D.8 that $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } )$ behaves like $- \nu _ { \alpha } ( T - t )$ and $r _ { 1 }$ like $\nu _ { \alpha } ( T - t ) ^ { 2 } / 2$ , that s is close to $T - t ,$ and that $\| z \| _ { 2 }$ and $\| y \| _ { 2 }$ are at most of order $( T - t ) ^ { 1 / 2 }$ and $( T - t ) ^ { 3 }$ . We therefore blow up the variables by these powers. When $\alpha = \pi / 2$ , the constant term in the angular equation of the blow-up vanishes and $\| z \| _ { 2 }$ is at most of order $T - t ,$ so this case uses different powers. The next lemma gives the expansions and the equations in the blow-up variables.

Lemma D.7 (Blow-up near $( 0 , - v _ { 1 } , v _ { 2 } ) )$ . Let $h ( z ) = D _ { w _ { 2 } } K ( \operatorname { e x p } _ { - v _ { 1 } } z , w _ { 2 } ) [ F _ { b } ( v _ { 2 } ) ] \big | _ { w _ { 2 } = v _ { 2 } }$ and $\beta _ { 0 } =$ $B _ { y } ( 0 , 0 , 0 )$ . Then $\begin{array} { r } { \nabla h ( 0 ) = - \frac { ( \pi - 2 \alpha ) \sin \alpha } { 4 \pi ^ { 2 } } ( v _ { 2 }   -   \cos \alpha   v _ { 1 } ) } \end{array}$ , and $\mathit { i f }   \alpha = \pi / 2$ , then $\begin{array} { r } { \nabla ^ { 2 } h ( 0 ) = \frac { 1 } { 1 6 } I   +   \frac { 1 } { 4 \pi ^ { 2 } } v _ { 2 } v _ { 2 } ^ { \top } } \end{array}$ where I is the identity on $v _ { 1 } ^ { \perp }$ . For bounded $\hat { y }$ and $( z , s )$ near $( 0 , 0 )$

$$
\Psi _ { \chi ( s , s ^ { 3 } \hat { y } ) } ( \operatorname { e x p } _ { - v _ { 1 } } z ) = l ( \pi - \| z \| _ { 2 } ) + s   g ( z , s , \hat { y } ) ,\tag{D.10}
$$

where $g$ is real analytic, $g ( z , 0 , \hat { y } ) = h ( z )$ , and, $\mathit { i f } \: \alpha = \pi / 2 , \: \partial _ { s } \nabla _ { z } g ( 0 , 0 , \hat { y } ) = v _ { 2 } / ( 1 6 \pi ^ { 2 } )$

Fix $\Lambda < \infty$ , and let $\| \hat { z } \| _ { 2 } , | \hat { r } | , \| \hat { y } \| _ { 2 } \leq \Lambda$ . Suppose first that $0 < \alpha < \pi / 2$ . If we set $s = \zeta ^ { 2 } ,   z = \zeta \hat { z }$ $r _ { 1 } = \zeta ^ { 4 } \hat { r }$ and $y = \zeta ^ { 6 } \hat { y }$ with $\zeta > 0 ,$ , and change time by dσ $= \zeta   \mathrm { d } \tau$ , the rescaled-time equations for $( s , z , r _ { 1 } , y )$ become

$$
\frac { \mathrm { d } \zeta } { \mathrm { d } \sigma } = - { \textstyle \frac { 1 } { 2 } } \zeta ^ { 2 } \hat { r } + \zeta ^ { 6 } E _ { 1 } , \qquad \quad \frac { \mathrm { d } \hat { z } } { \mathrm { d } \sigma } = q _ { 1 } ( \hat { z } ) + \zeta E _ { 2 } ,\tag{D.11}
$$

$$
\frac { \mathrm { d } \hat { r } } { \mathrm { d } \sigma } = \zeta \hat { r } ( 2 \hat { r } - \nu _ { \alpha } ) + \zeta ^ { 2 } E _ { 3 } , \quad \frac { \mathrm { d } \hat { y } } { \mathrm { d } \sigma } = \zeta ( \hat { r } ^ { 2 } \beta _ { 0 } + 3 \hat { r } \hat { y } ) + \zeta ^ { 2 } E _ { 4 } ,
$$

where $q _ { 1 } ( \hat { z } ) = \| \hat { z } \| _ { 2 } \hat { z } / ( 2 \pi ) + \nabla h ( 0 )$ $\mathit { I f }   \alpha = \pi / 2$ , we set instead $z = s \hat { z } ,   r _ { 1 } = s ^ { 2 } \hat { r }$ and $y = s ^ { 3 } { \hat { y } }$ with $s > 0$ , and $\mathrm { d } \sigma = s   \mathrm { d } \tau ,$ ; this gives

$$
\frac { \mathrm { d } s } { \mathrm { d } \sigma } = - s \hat { r } + s ^ { 3 } E _ { 1 } , \quad \frac { \mathrm { d } \hat { z } } { \mathrm { d } \sigma } = q _ { 2 } ( \hat { z } , \hat { r } ) + s E _ { 2 } ,
$$

$$
\frac { \mathrm { d } \hat { r } } { \mathrm { d } \sigma } = \hat { r } ( 2 \hat { r } - \nu _ { \alpha } ) + s E _ { 3 } , \quad \frac { \mathrm { d } \hat { y } } { \mathrm { d } \sigma } = \hat { r } ^ { 2 } \beta _ { 0 } + 3 \hat { r } \hat { y } + s E _ { 4 } ,\tag{D.12}
$$

where $q _ { 2 } ( \hat { z } , \hat { r } ) = \lVert \hat { z } \lVert _ { 2 } \hat { z } / ( 2 \pi ) + ( \nabla ^ { 2 } h ( 0 ) + \hat { r } I ) \hat { z } + v _ { 2 } / ( 1 6 \pi ^ { 2 } )$ . In the first case, the remainders $E _ { 1 } , \ldots , E _ { 4 }$ extend to $C ^ { 1 }$ functions on a neighborhood of $\{ \zeta = 0 \}$ , including negative values of $\zeta ;$ in the second case, the same holds with s in place of ζ.

Proof of Lemma D.7. $\mathrm{By} (\mathrm{A.9}), h(z) = \left( \sin \theta_{12} \langle v_2, F_b(v_2) \rangle + (\pi - \theta_{12}) \langle \bar{w}_1, F_b(v_2) \rangle \right) / (2\pi)$ , where $\bar { w } _ { 1 }   =   \exp _ { - v _ { 1 } } z$ . At z = 0, $\bar { w } _ { 1 }   =   - v _ { 1 }$ and $\theta _ { 1 2 }   =   \pi   -   \alpha ,$ so $h ( 0 ) \: = \: G _ { 0 } ^ { \top } F _ { b } ( v _ { 2 } ) \: \stackrel { \cdot } { = } \: - \nu _ { \alpha }$ . Since $\bar { w } _ { 1 } = - v _ { 1 } + z + O ( \| z \| _ { 2 } ^ { 2 } )$ and cos $\theta _ { 1 2 } = - \operatorname { c o s } \alpha + \langle z , v _ { 2 } \rangle + O ( \| z \| _ { 2 } ^ { 2 } )$ , the differential of $\theta _ { 1 2 }$ at $z = 0$ is $- \langle v _ { 2 } , \mathrm { d } z \rangle /$ sin α. Differentiating h at $z = 0$ , with $\langle v _ { 2 } , F _ { b } ( v _ { 2 } ) \rangle = ( \sin \alpha + ( \pi - \alpha ) \cos \alpha ) / ( 2 \pi )$ and $\langle v _ { 1 } , F _ { b } ( v _ { 2 } ) \rangle = ( ( \pi - \alpha ) + \sin \alpha \cos \alpha ) / ( 2 \pi )$ , gives the formula for $\nabla h ( 0 )$ . When $\alpha = \pi / 2$ , expanding h to second order in the same way gives $h ( z ) = - \nu _ { \alpha } + \| z \| _ { 2 } ^ { 2 } / 3 2 + \langle v _ { 2 } , z \rangle ^ { 2 } / ( 8 \pi ^ { 2 } ) + O ( \| z \| _ { 2 } ^ { 3 } )$ , and hence the formula for $\nabla ^ { 2 } h ( 0 )$

The terms $K ( \operatorname { e x p } _ { - v _ { 1 } } z , v _ { 2 } ) - K ( \operatorname { e x p } _ { - v _ { 1 } } z , \chi ( s , s ^ { 3 } \hat { y } ) )$ of $\Psi _ { \chi ( s , s ^ { 3 } \hat { y } ) } ( \exp _ { - v _ { 1 } } z )$ are real analytic near $( z , s ) = ( 0 , 0 )$ , because both angles stay near $\pi - \alpha ,$ and they vanish at $s = 0$ . Hence they equal $s   g ( z , s , { \hat { y } } )$ with $g$ real analytic, and $g ( z , 0 , \hat { y } ) = - D _ { w _ { 2 } } K ( \operatorname { e x p } _ { - v _ { 1 } } z , v _ { 2 } ) [ \Gamma ^ { \prime } ( 0 ) ] = h ( z )$ . Since $\hat { y }$ enters $\chi ( s , s ^ { 3 } \hat { y } )$ only at order $s ^ { 3 }$ , a second-order expansion in s gives

$$
\partial _ { s } g ( z , 0 , \hat { y } ) = - \frac { 1 } { 2 } \Big ( D _ { w _ { 2 } } K ( \operatorname { e x p } _ { - v _ { 1 } } z , v _ { 2 } ) [ \Gamma ^ { \prime \prime } ( 0 ) ] + D _ { w _ { 2 } } ^ { 2 } K ( \operatorname { e x p } _ { - v _ { 1 } } z , v _ { 2 } ) [ F _ { b } ( v _ { 2 } ) , F _ { b } ( v _ { 2 } ) ] \Big ) .
$$

When $\alpha = \pi / 2$ , we have $\begin{array} { r } { \Gamma ^ { \prime \prime } ( 0 ) = D F _ { b } ( v _ { 2 } ) F _ { b } ( v _ { 2 } ) = ( \frac { 1 } { 4 \pi } - \frac { 1 } { 8 } ) v _ { 1 } - \frac { 1 } { 4 \pi } v _ { 2 } } \end{array}$ , and at $z = 0$ the gradients in z of the two terms in the bracket are $- v _ { 2 } / ( 8 \pi ^ { 2 } )$ and 0; hence $\partial _ { s } \hat { \nabla } _ { z } g ( 0 , 0 , \hat { y } ) = v _ { 2 } / ( 1 6 \pi ^ { 2 } )$

By the expansion of $l ( \pi - \| z \| _ { 2 } )$ given at the beginning of this subsection and $\mathsf { G } ( z ) ^ { - 1 } z = z ,$ , the angular equation is $\begin{array} { r } { z ^ { \prime } = \| z \| _ { 2 } z   a _ { 1 } ( \| z \| _ { 2 } ^ { 2 } ) + s   \mathsf { G } ( z ) ^ { - 1 } \nabla _ { z } g ( z , s , \hat { y } ) } \end{array}$ , with $y = s ^ { 3 } { \hat { y } }$ . Because $\mathsf { G } ( 0 ) = I$ and $D \mathsf { G } ( 0 ) = 0$ , the function $\mathsf { G } ^ { - 1 } \nabla _ { z } g$ equals $\nabla h ( 0 )$ at $( 0 , 0 , \hat { y } )$ , and its derivatives in z and s there are $\nabla ^ { 2 } h ( 0 )$ and $\partial _ { s } \nabla _ { z } g ( 0 , 0 , \hat { y } )$

Suppose that $0 < \alpha < \pi / 2$ , and substitute $z = \zeta \hat { z }$ and $s = \zeta ^ { 2 }$ . The functions $g ( \zeta \hat { z } , \zeta ^ { 2 } , \hat { y } ) { - } g ( 0 , 0 , \hat { y } )$ and $\mathsf { G } ^ { - 1 } \nabla _ { z } g ( \zeta \hat { z } , \zeta ^ { 2 } , \hat { y } )   -   \nabla \vec { h ( 0 ) }$ are analytic and vanish at $\zeta = 0$ , so they are $\zeta$ times analytic functions; also, $a _ { 1 } ( \zeta ^ { 2 } \| \hat { z } \| _ { 2 } ^ { 2 } ) - 1 / ( 2 \pi ) \mathrm { ~ i s ~ } \zeta ^ { 2 }$ times an analytic function, and $\hat { z } \mapsto \| \hat { z } \| _ { 2 } ^ { 3 }$ and $\hat { z } \mapsto \| \hat { z } \| _ { 2 } \hat { z }$ are $C ^ { 1 }$ . Hence $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) = \zeta ^ { 2 } ( - \nu _ { \alpha } + \zeta k _ { 1 } )$ and $z ^ { \prime } = \zeta ^ { 2 } ( q _ { 1 } ( \hat { z } ) + \zeta k _ { 2 } )$ , where $k _ { 1 }$ and $k _ { 2 }$ are $C ^ { 1 }$ functions of $( \zeta , \hat { z } , \hat { y } )$ on a neighborhood of $\zeta = 0$ . Suppose now that $\alpha = \pi / 2$ , and substitute $z = s \hat { z }$ . Then $\mathsf { G } ^ { - 1 } \nabla _ { z } g ( s \hat { z } , s , \hat { y } )$ vanishes at $s = 0$ , and its derivative in s there is $\nabla ^ { 2 } h ( 0 ) \hat { z } + v _ { 2 } / ( 1 6 \pi ^ { 2 } )$ Taylor’s formula with integral remainder gives, in the same way, $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) = s ( - \nu _ { \alpha } + s k _ { 1 } )$ and $z ^ { \prime } = s ^ { 2 } ( q _ { 2 } ( \hat { z } , 0 ) + s k _ { 2 } )$ , with $k _ { 1 }$ and $k _ { 2 } ~ C ^ { 1 }$ on a neighborhood of $s = 0$

By (D.4), (D.9) and Lemma D.6, the remaining rescaled-time equations are

$$
s ^ { \prime } = r _ { 1 } \bigl ( - 1 + s ^ { 3 } \widehat { R } _ { s } + r _ { 1 } B _ { s } \bigr ) , \qquad y ^ { \prime } = r _ { 1 } \bigl ( s ^ { 3 } \widehat { R } _ { y } + r _ { 1 } B _ { y } \bigr ) , \qquad r _ { 1 } ^ { \prime } = r _ { 1 } \bigl ( \Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) - r _ { 1 } / 2 \bigr ) .
$$

We substitute the blow-up variables and divide by $\zeta$ to pass to the time σ (by s when $\alpha = \pi / 2 )$ and we write $B _ { y } = \beta _ { 0 } + \zeta \cdot \mathrm { ( a n a l y t i c ) }$ (or $B _ { y } = \beta _ { 0 } + s \cdot { \mathrm { ( a n a l y t i c ) } }$ when $\alpha = \pi / 2 )$ . For example, $s = \zeta ^ { 2 }$ gives $2 \zeta \zeta ^ { \prime } = - \zeta ^ { 4 } \hat { r } ( 1 - \zeta ^ { 6 } \widehat { R } _ { s } - \zeta ^ { 4 } \hat { r } B _ { s } )$ , so $\mathrm { d } \zeta / \mathrm { d } \sigma = \zeta ^ { \prime } / \zeta = - \textstyle { \frac { 1 } { 2 } } \zeta ^ { 2 } \hat { r } + \zeta ^ { 6 } E _ { 1 }$ . The other equations follow in the same way from $\hat { z } ^ { \prime } = ( z ^ { \prime } - \zeta ^ { \prime } \hat { z } ) / \zeta ,   \hat { r } ^ { \prime } \stackrel { \cdot } { = } ( r _ { 1 } ^ { \prime } - 4 \zeta ^ { 3 } \zeta ^ { \prime } \hat { r } ) / \tilde { \zeta } ^ { 4 }$ and $\hat { y } ^ { \prime } = ( y ^ { \prime } - 6 \zeta ^ { 5 } \zeta ^ { \prime } \hat { y } ) / \zeta ^ { 6 }$ , and their analogues for $\alpha = \pi / 2 ;$ the term $\hat { r } \hat { z }$ in $q _ { 2 }$ comes from $- s ^ { \prime } \hat { z } / s$ . Each $E _ { i }$ is a sum of products of analytic functions, $k _ { 1 } ,   k _ { 2 }$ , and polynomials in the blow-up variables. These expressions remain defined and $C ^ { 1 }$ for $\zeta \leq 0$ (for $s \leq 0$ when $\alpha = \pi / 2 )$ , which gives the stated extension. ■

Lemma D.8 (Rates of approach to $( 0 , - v _ { 1 } , v _ { 2 } ) )$ . Let $w ( 0 )   \in   \Omega$ with $T < \infty$ , and suppose that $r _ { 1 } ( t ) \to 0 ,   \bar { w } _ { 1 } ( t ) \to - v _ { 1 }$ and $w _ { 2 } ( t ) \rightarrow v _ { 2 }$ as $t \uparrow T$ . Then, as $t \uparrow T$

$$
\frac { s ( t ) } { T - t } \to 1 , \qquad \frac { r _ { 1 } ( t ) } { ( T - t ) ^ { 2 } } \to \frac { \nu _ { \alpha } } { 2 } , \qquad \frac { y ( t ) } { ( T - t ) ^ { 3 } } \to - \frac { \nu _ { \alpha } } { 6 } \beta _ { 0 } ,
$$

and there are $M < \infty$ and $t _ { 0 } < T$ such that $\| z ( t ) \| _ { 2 } \leq M \sqrt { T - t } \; \mathit { f o r } \; t _ { 0 } \leq t < T . \; \mathit { I f } \; \alpha = \pi / 2 ,$ , then also $\| z ( t ) \| _ { 2 } \leq M ( T - t ) \; \mathit { f o r } \; t _ { 0 } \leq t < T$

Proof of Lemma D.8. Throughout the proof, t is close to $T ,$ and C denotes a constant that may change from line to line. By the third equation in (D.4), $\dot { v } _ { 2 } \rightarrow F _ { b } ( v _ { 2 } )$ , because $r _ { 1 } \rightarrow 0$ and $\nabla _ { w _ { 2 } } \Psi$ is bounded near $( - v _ { 1 } , v _ { 2 } )$ ; so $( w _ { 2 } ( t ) - v _ { 2 } ) / ( T - t ) \to - F _ { b } ( v _ { 2 } )$ and $\| w _ { 2 } ( t ) - v _ { 2 } \| _ { 2 } \leq C ( T - t )$

$$
K ( \exp _ { - v _ { 1 } } z , v _ { 2 } ) - K ( \exp _ { - v _ { 1 } } z , w _ { 2 } )
$$

$$
( z , w _ { 2 } ) = ( 0 , v _ { 2 } )
$$

$$
w _ { 2 }   =   v _ { 2 }
$$

$$
- G _ { 0 }
$$

$$
w _ { 2 } \mathrm { ~ a t ~ } ( 0 , v _ { 2 } )
$$

$$
l ( \pi - \| z \| _ { 2 } )
$$

$$
\delta > 0
$$

$$
C _ { 1 } < \infty
$$

$$
\| z \| _ { 2 } \leq \delta
$$

$$
\| w _ { 2 } - v _ { 2 } \| _ { 2 } \leq \delta
$$

$$
\begin{aligned} { \Big | \Psi _ { w _ { 2 } } ( \operatorname { e x p } _ { - v _ { 1 } } z ) - \frac { \| z \| _ { 2 } ^ { 3 } } { 6 \pi } + G _ { 0 } ^ { \top } ( w _ { 2 } - v _ { 2 } ) \Big | } & { { } \leq C _ { 1 } \big ( \| z \| _ { 2 } ^ { 5 } + \| z \| _ { 2 } \| w _ { 2 } - v _ { 2 } \| _ { 2 } + \| w _ { 2 } - v _ { 2 } \| _ { 2 } ^ { 2 } \big ) , } \\ { \Big \| \nabla _ { z } \Psi _ { w _ { 2 } } ( \operatorname { e x p } _ { - v _ { 1 } } z ) - \frac { \| z \| _ { 2 } z } { 2 \pi } \Big \| _ { 2 } } & { { } \leq C _ { 1 } \big ( \| w _ { 2 } - v _ { 2 } \| _ { 2 } + \| z \| _ { 2 } ^ { 3 } \big ) . } \\ \end{aligned}\tag{D.13}
$$

By the first inequality, $\Psi _ { w _ { 2 } ( t ) } ( \bar { w } _ { 1 } ( t ) ) \geq - C ( T - t )$ , since $\| z \| _ { 2 } ^ { 3 } / ( 6 \pi ) - C _ { 1 } \| z \| _ { 2 } ^ { 5 } \geq 0$ for small $\| z \| _ { 2 }$ Solving the first equation in (D.4) backward from $r _ { 1 } ( T ) = 0$ gives

$$
r _ { 1 } ( t ) = - \int _ { t } ^ { T } e ^ { ( t ^ { \prime } - t ) / 2 } \Psi _ { w _ { 2 } ( t ^ { \prime } ) } ( \bar { w } _ { 1 } ( t ^ { \prime } ) )   \mathrm { d } t ^ { \prime } ,\tag{D.14}
$$

and hence $0   <   r _ { 1 } ( t )   \leq   C ( T - t ) ^ { 2 }$ . By $(D.9), $\dot { s } \rightarrow - 1$$ , and $s ( t ) \rightarrow 0$ because $w _ { 2 }   \rightarrow   v _ { 2 }   =   \chi ( 0 , 0 )$ Integrating (D.9) from t to $T .$ , and using the bound on $R$ in Lemma D.6 and the boundedness of B, $B ,$ we obtain

$$
| s ( t ) - ( T - t ) | + \| y ( t ) \| _ { 2 } \leq C \int _ { t } ^ { T } \bigl ( r _ { 1 } ( t ^ { \prime } ) + ( T - t ^ { \prime } ) ^ { 3 } + \| y ( t ^ { \prime } ) \| _ { 2 } \bigr ) \operatorname { d }  t ^ { \prime } .
$$

Since $r _ { 1 } ( t ^ { \prime } ) \leq C ( T - t ^ { \prime } ) ^ { 2 }$ , Grönwall’s inequality gives $| s ( t ) - ( T - t ) | + \| y ( t ) \| _ { 2 } { \leq } C ( T - t ) ^ { 3 }$ . In particular, $s ( t ) / ( T - t ) \rightarrow 1$ , and $( T - t ) / 2 \leq s ( t ) \leq 2 ( T - t )$

Next we bound $\| z \| _ { 2 }$ . By the second inequality in (D.13) and the identity for $\langle z , z ^ { \prime } \rangle$ given at the beginning of this subsection, the upper right Dini derivative of $\| z \| _ { 2 }$ in rescaled time satisfies $D _ { \tau } ^ { + } \| z \| _ { 2 } \geq c _ { 2 } \| z \| _ { 2 } ^ { 2 } - C _ { 2 } s$ for some $c _ { 2 } , C _ { 2 } > 0$ . Let $m _ { 1 } = \| z \| _ { 2 } / \sqrt { s }$ . Since $s ^ { \prime } = - r _ { 1 } ( 1   -   R _ { s }   -   r _ { 1 } B _ { s } ) \leq 0$ , the factor $s ^ { - 1 / 2 }$ does not decrease, so $D _ { \tau } ^ { + } m _ { 1 } \geq \sqrt { s } \left( c _ { 2 } m _ { 1 } ^ { 2 } - C _ { 2 } \right)$ . Choose $M _ { 1 }$ with $c _ { 2 } M _ { 1 } ^ { 2 } \geq 2 C _ { 2 }$ . If $m _ { 1 } \geq M _ { 1 }$ at some time $t _ { 1 }$ , then $m _ { 1 }$ stays above $M _ { 1 }$ , and $D _ { \tau } ^ { + } m _ { 1 } \geq ( c _ { 2 } / 2 ) \sqrt { s } \thinspace m _ { 1 } ^ { 2 }$ gives

$$
\frac { 1 } { m _ { 1 } ( t ) } \leq \frac { 1 } { m _ { 1 } ( t _ { 1 } ) } - \frac { c _ { 2 } } { 2 } \int _ { t _ { 1 } } ^ { t } \frac { \sqrt { s ( t ^ { \prime } ) } } { r _ { 1 } ( t ^ { \prime } ) } \operatorname { d }  t ^ { \prime } .
$$

Since $\sqrt { s } / r _ { 1 }   \geq   C ^ { - 1 } ( T - t ) ^ { - 3 / 2 }$ , the integral tends to infinity as $t \uparrow T$ , and the right-hand side becomes negative, which is impossible. Hence $m _ { 1 } < M _ { 1 }$ , and $\| z \| _ { 2 } \leq M _ { 1 } \sqrt { s } \leq M _ { 1 } \sqrt { 2 ( T - t ) }$

Dividing the first inequality in (D.13) by $T - t .$ , and using $\| z \| _ { 2 } ^ { 3 } / ( T - t ) \leq C \sqrt [ r ] { T - t } \rightarrow 0$ and $( w _ { 2 }   -   v _ { 2 } ) / ( T   -   t )   \to   - F _ { b } ( v _ { 2 } )$ , we obtain $\Psi _ { w _ { 2 } } ( \bar { w } _ { 1 } ) / ( T \: - \: t ) \: \to \: G _ { 0 } ^ { \top } F _ { b } ( v _ { 2 } ) \: = \: - \nu _ { \alpha }$ Substituting $t ^ { \prime } = t + \lambda ( T - t )$ in (D.14) gives

$$
\frac { r _ { 1 } ( t ) } { ( T - t ) ^ { 2 } } = - \int _ { 0 } ^ { 1 } e ^ { \lambda ( T - t ) / 2 }   \frac { \Psi _ { w _ { 2 } ( t ^ { \prime } ) } ( \bar { w } _ { 1 } ( t ^ { \prime } ) ) } { T - t }   \mathrm { d } \lambda .
$$

For fixed $\lambda \in [ 0 , 1 )$ , the quotient in the integrand equals $( 1   -   \lambda ) \Psi _ { w _ { 2 } ( t ^ { \prime } ) } ( \bar { w } _ { 1 } ( t ^ { \prime } ) ) / ( T   -   t ^ { \prime } )$ , which tends to $- ( 1 { - } \lambda ) \nu _ { \alpha }$ , and these quotients are bounded. Dominated convergence gives $\begin{array} { r } { r _ { 1 } ( t ) / ( T   -   t ) ^ { 2 } \to \nu _ { \alpha } \int _ { 0 } ^ { 1 } ( 1   - } \end{array}$ $\lambda )   \mathrm { d } \lambda = \nu _ { \alpha } / 2$ . Finally, $\begin{array} { r } { y ( t ) = - \int _ { t } ^ { T } \bigl ( R _ { y } ( s , y ) + r _ { 1 } B _ { y } ( s , y , z ) \bigr ) } \end{array}$ dt′. The integral of $R _ { y }$ is $O ( ( T - t ) ^ { 4 } )$ by the bound on R. In the integral of $r _ { 1 } B _ { y }$ , the substitution $\dot { t ^ { \prime } } = t + \lambda ( T - t )$ , the limit of $\stackrel { \frown } { r _ { 1 } } / ( \stackrel { \frown } { T - t } ) ^ { 2 }$ the limit $B _ { y } \rightarrow \beta _ { 0 }$ , and dominated convergence give $\begin{array} { r } { y ( t ) / ( T - t ) ^ { 3 } \to - \frac { \nu _ { \alpha } } { 2 } \beta _ { 0 } \int _ { 0 } ^ { 1 } ( 1 - \lambda ) ^ { 2 }   \mathrm { d } \lambda = - \frac { \nu _ { \alpha } } { 6 } \beta _ { 0 } } \end{array}$

It remains to treat $\alpha = \pi / 2$ , where $\nabla h ( 0 ) = 0$ . Write $y = s ^ { 3 } { \hat { y } } ;$ by the bounds above, $\hat { y }$ is bounded. By (D.10) and Taylor’s formula for $\nabla _ { z } g$ at $( 0 , 0 , \hat { y } )$ ,

$$
\nabla _ { z } \Psi _ { w _ { 2 } } ( \operatorname { e x p } _ { - v _ { 1 } } z ) = \| z \| _ { 2 } z \thinspace a _ { 1 } ( \| z \| _ { 2 } ^ { 2 } ) + s \nabla ^ { 2 } h ( 0 ) z + \frac { s ^ { 2 } } { 1 6 \pi ^ { 2 } } v _ { 2 } + O \big ( s \| z \| _ { 2 } ^ { 2 } + s ^ { 2 } \| z \| _ { 2 } + s ^ { 3 } \big ) ,
$$

uniformly in ŷ. Since $\nabla ^ { 2 } h ( 0 )$ is positive definite and $\| z \| _ { 2 } \leq M _ { 1 } \sqrt { s } ,$ this gives $D _ { \tau } ^ { + } \| z \| _ { 2 } \geq c _ { 3 } \| z \| _ { 2 } ^ { 2 } { - C _ { 3 } s ^ { 2 } }$ for some $c _ { 3 } , C _ { 3 } > 0$ . Let $m _ { 2 } = \| z \| _ { 2 } / s$ . As before, $D _ { \tau } ^ { + } m _ { 2 } \geq s ( c _ { 3 } m _ { 2 } ^ { 2 } { - } C _ { 3 } )$ , and $\textstyle \int _ { t _ { 1 } } ^ { t } s ( t ^ { \prime } ) / r _ { 1 } ( t ^ { \prime } )   \mathrm { d } t ^ { \prime } \to \infty$ because $s / r _ { 1 } \geq C ^ { - 1 } ( T - t ) ^ { - 1 }$ . The argument used for $m _ { 1 }$ gives $\| z \| _ { 2 } \leq M _ { 2 } s \leq 2 M _ { 2 } ( T - t )$ The lemma holds with M the largest of the constants obtained. ■

Proposition D.9 (Trajectories reaching $( 0 , - v _ { 1 } , v _ { 2 } ) )$ . There is a null set $\mathcal { B } \subset \Omega$ with the following property. If $w ( 0 ) \in \Omega ,   T < \infty ,$ and $r _ { 1 } ( t ) \to 0 ,   \bar { w } _ { 1 } ( t ) \to - v _ { 1 }$ and $w _ { 2 } ( t ) \rightarrow v _ { 2 }$ as $t \uparrow T$ , then $w ( t ) \in \mathcal { B }$ for all t sufficiently close to $T$

Proof of Proposition D.9. Suppose first that $0 < \alpha < \pi / 2$ , and consider the blow-up variables of (D.11). By Lemma D.8, as $t \uparrow T$ we have $\zeta = \sqrt { s } \rightarrow 0 ,   \hat { r } = r _ { 1 } / s ^ { 2 } \rightarrow \nu _ { \alpha } / 2 ,   \hat { y } = y / s ^ { 3 } \rightarrow - \nu _ { \alpha } \beta _ { 0 } / 6 ,$ and $\hat { z } = z / \sqrt { s }$ stays bounded. Moreover, dσ $\mathrm { r } / \mathrm { d } t = \sqrt { s } / r _ { 1 }$ behaves like $( 2 / \nu _ { \alpha } ) ( T - t ) ^ { - 3 / 2 }$ , so $\sigma \to \infty$ We apply Lemma D.7 with Λ larger than the bounds on $\| \hat { z } \| _ { 2 } , \; | \hat { r } |$ and $\| \hat { y } \| _ { 2 }$ along the trajectory. Then $\boldsymbol { Y } = \left( \zeta , \hat { z } , \hat { r } , \hat { y } \right)$ is a bounded solution of (D.11) for all large $\sigma ,$ with $\zeta ( \sigma ) \rightarrow 0$

Since $( \pi - 2 \alpha ) \sin \alpha   >   0$ , we have $\nabla h ( 0 ) \neq 0 ,$ , and $q _ { 1 } = \nabla V _ { 1 }$ for the strictly convex function $\begin{array} { r } { V _ { 1 } ( \hat { z } ) = \| \hat { z } \| _ { 2 } ^ { 3 } / ( 6 \pi ) + \langle \nabla h ( 0 ) , \hat { z } \rangle } \end{array}$ , whose only critical point is $\hat { z } _ { 1 } ^ { * } = - ( 2 \pi / \| \nabla h ( 0 ) \| _ { 2 } ) ^ { 1 / 2 }   \nabla h ( 0 )$ . Along a solution of $\mathrm { d } \hat { z } / \mathrm { d } \sigma   =   q _ { 1 } ( \hat { z } )$ , the derivative of $\begin{array} { r } { \frac { 1 } { 2 } \| \hat { z } - \hat { z } _ { 1 } ^ { * } \| _ { 2 } ^ { 2 } \mathrm { ~ i s ~ } \hat { \langle } \hat { z } - \hat { \dot { z } } _ { 1 } ^ { * } , \widehat { \nabla } V _ { 1 } ( \hat { z } ) - \nabla V _ { 1 } ( \hat { z } _ { 1 } ^ { * } ) \hat { \rangle } } \end{array}$ . By the monotonicity of $\nabla V _ { 1 }$ along rays from $\hat { z } _ { 1 } ^ { * }$ and the compactness of the unit sphere, this derivative has a positive lower bound on $\{ \| \hat { z } - \hat { z } _ { 1 } ^ { * } \| _ { 2 } \geq a \}$ for each $a > 0$ . Hence no solution with $\hat { z } ( \sigma ^ { \prime } ) \neq \hat { z } _ { 1 } ^ { * }$ at some $\sigma ^ { \prime }$ is defined and bounded on $[ \sigma ^ { \prime } , \infty )$ , so a solution that is defined and bounded on R is constant, equal to $\hat { z } _ { 1 } ^ { * }$

Let $\sigma _ { n }   \to   \infty$ The translates $Y ( \sigma _ { n } + \cdot )$ are bounded and have bounded derivatives, so a subsequence converges uniformly on compact intervals to a solution of (D.11) on R with $\zeta \equiv 0$ . Its ẑ-component is a bounded solution of $\mathrm { d } \hat { z } / \mathrm { d } \sigma = q _ { 1 } ( \hat { z } )$ on R, so it equals $\hat { z } _ { 1 } ^ { * }$ . Therefore $\hat { z } ( \sigma ) \to \hat { z } _ { 1 } ^ { * }$ and $Y ( \sigma )$ converges to $Y _ { 1 } ^ { * } = \left( 0 , \hat { z } _ { 1 } ^ { * } , \nu _ { \alpha } / 2 , - \nu _ { \alpha } \beta _ { 0 } / 6 \right)$ . At $Y _ { 1 } ^ { * }$ , the partial derivatives of the right-hand sides of the $\xi - ,   \hat { r } -$ and ŷ-equations vanish: the first is $O ( \zeta ^ { \bar { 2 } } )$ , and the other two are $\zeta$ times functions that vanish at $Y _ { 1 } ^ { * }$ , plus $O ( \zeta ^ { 2 } )$ . In the order $( \zeta , \hat { r } , \hat { y } , \hat { z } )$ , the Jacobian at $Y _ { 1 } ^ { * }$ is therefore block lower triangular, with a zero block of size $d + 1$ and the block $D q _ { 1 } ( \hat { z } _ { 1 } ^ { * } ) = ( 2 \pi ) ^ { - 1 } \bar { ( \| \hat { z } _ { 1 } ^ { * } \| _ { 2 } I + \hat { z } _ { 1 } ^ { * } ( \hat { z } _ { 1 } ^ { * } ) ^ { \top } / \| \hat { z } _ { 1 } ^ { * } \| _ { 2 } ) }$ which is positive definite. By the $C ^ { 1 }$ center-stable manifold theorem (Hirsch et al., 1977), there is a $C ^ { 1 }$ manifold $\mathcal { M } _ { 1 }$ of dimension d + 1 through $Y _ { 1 } ^ { * }$ that contains every forward orbit staying in a small neighborhood of $Y _ { 1 } ^ { * }$ . Hence $Y ( \sigma ) \in \mathcal { M } _ { 1 }$ for all large $\sigma .$

Now let $\alpha   =   \pi / 2$ , so that $\nabla h ( 0 ) \; = \; 0$ , and consider the blow-up variables of (D.12). By Lemma D.8, $s \to 0 ,   \hat { r } = r _ { 1 } / s ^ { 2 } \to \nu _ { \alpha } / 2 ,   \hat { y } = y / s ^ { 3 } \to - \nu _ { \alpha } \beta _ { 0 } / 6$ , and $\hat { z } = z / s$ stays bounded. Moreover, dσ $\mathrm { { \boldsymbol { \cdot } } / d } t = s / r _ { 1 }$ behaves like $$( 2 / \nu _ { \alpha } ) ( T - t ) ^ { - 1 } ,$ so $\sigma \to \infty .$ At $s = 0$$ and $\hat { r } = \nu _ { \alpha } / 2$ , the ẑ-equation is $\mathrm { d } \hat { z } / \mathrm { d } \sigma = \nabla V _ { 2 } ( \hat { z } )$ for the strongly convex function

$$
V _ { 2 } ( \hat { z } ) = \frac { \| \hat { z } \| _ { 2 } ^ { 3 } } { 6 \pi } + \frac { 1 } { 2 } \Big \langle \hat { z } , \Big ( \nabla ^ { 2 } h ( 0 ) + \frac { \nu _ { \alpha } } { 2 } I \Big ) \hat { z } \Big \rangle + \frac { \langle v _ { 2 } , \hat { z } \rangle } { 1 6 \pi ^ { 2 } } ,
$$

whose only critical point $\hat { z } _ { 2 } ^ { * }$ is nonzero because $\nabla V _ { 2 } ( 0 ) = v _ { 2 } / ( 1 6 \pi ^ { 2 } )$ . The argument of the acute case shows that $\boldsymbol { Y } = ( s , \hat { z } , \hat { r } , \hat { y } )$ converges to $Y _ { 2 } ^ { * } = \left( 0 , \hat { z } _ { 2 } ^ { * } , \nu _ { \alpha } / 2 , - \nu _ { \alpha } \beta _ { 0 } / 6 \right)$ . In the order $( s , \hat { r } , \hat { z } , \hat { y } )$ the Jacobian at $Y _ { 2 } ^ { * }$ is block lower triangular with diagonal blocks $- \nu _ { \alpha } / 2 ,   \nu _ { \alpha } ,   D _ { \hat { z } } q _ { 2 } ( \hat { z } _ { 2 } ^ { * } , \nu _ { \alpha } / 2 )$ and $( 3 \nu _ { \alpha } / 2 ) I$ , where

$$
D _ { \hat { z } } q _ { 2 } ( \hat { z } _ { 2 } ^ { * } , \nu _ { \alpha } / 2 ) = \frac { 1 } { 2 \pi } \Big ( \| \hat { z } _ { 2 } ^ { * } \| _ { 2 } I + \frac { \hat { z } _ { 2 } ^ { * } \big ( \hat { z } _ { 2 } ^ { * } \big ) ^ { \top } } { \| \hat { z } _ { 2 } ^ { * } \| _ { 2 } } \Big ) + \nabla ^ { 2 } h ( 0 ) + \frac { \nu _ { \alpha } } { 2 } I
$$

is positive definite. Hence $Y _ { 2 } ^ { * }$ has one stable direction and $2 d - 1$ unstable directions, and its stable manifold $\mathcal { M } _ { 2 } ,   \mathrm { a } \; C ^ { 1 }$ curve (Hirsch et al., 1977), contains $Y ( \sigma )$ for all large σ.

Finally, we return to w. In the two cases, the maps

$$
( \zeta , \hat { z } , \hat { r } , \hat { y } ) \mapsto \big ( \zeta ^ { 4 } \hat { r } \operatorname { e x p } _ { - v _ { 1 } } ( \zeta \hat { z } ) , \chi ( \zeta ^ { 2 } , \zeta ^ { 6 } \hat { y } ) \big ) , \qquad ( s , \hat { z } , \hat { r } , \hat { y } ) \mapsto \big ( s ^ { 2 } \hat { r } \operatorname { e x p } _ { - v _ { 1 } } ( s \hat { z } ) , \chi ( s , s ^ { 3 } \hat { y } ) \big ) ,
$$

defined for $\zeta > 0$ and $s > 0$ respectively, are $C ^ { 1 }$ and send $Y ( \sigma )$ to $w ( t )$ . The parts of $\mathcal { M } _ { 1 }$ with $\zeta > 0$ and of $\mathcal { M } _ { 2 }$ with $s > 0$ are $C ^ { 1 }$ manifolds of dimensions $d + 1$ and 1, both less than 2d since $d \geq 2$ Their images under these maps are therefore null in $( \mathbb { R } ^ { d } ) ^ { 2 }$ . Let $\mathcal { B }$ be the intersection of the union of the two images with Ω. By the above, $w ( t ) \in \mathcal { B }$ for all t sufficiently close to $T .$ ■

## D.1.4 Avoidance of ∂Ω

The results above give null sets that contain $w ( t )$ for all t close to $T .$ . The next lemma turns them into null sets of initial points.

Lemma D.10 (Preimages of null sets under the flow). Let $\mathcal { A } \subset \Omega$ be a null set. The set of $w ( 0 ) \in \Omega$ for which $w ( t ) \in \mathcal { A }$ for all t in some nonempty open subinterval $o f \left[ 0 , T \right)$ is null.

Proof of Lemma $D . I \mathit { O } .$ Such a trajectory lies in $\mathcal { A }$ at some rational time $t _ { * } \geq 0$ . Since $L \in C ^ { 2 } ( \Omega )$ by Lemma $\mathrm { A . 1 , }$ the time- $\cdot t _ { * }$ map of gradient flow is a $C ^ { 1 }$ diffeomorphism from the open set of initial points with $T > t _ { * }$ onto an open subset of Ω, with the backward flow as its inverse. Hence the set of $w ( 0 )$ with $w ( t _ { * } ) \in \mathcal { A }$ is null, and the union over rational $t _ { * }$ is null. ■

Proposition D.11 (Avoidance of ∂Ω in finite time). The set of $w ( 0 ) \in \Omega$ with $T < \infty$ is null.

Proof of Proposition D.11. Let $w ( 0 ) \in \Omega$ with $T < \infty$ . For $i = 1 , 2$

$$
\| \nabla _ { w _ { i } } L ( w ) \| _ { 2 } = \left\| \mathbb { E } \big [ ( f ( x ) - f ^ { * } ( x ) ) \: \mathbf { 1 } ( \langle w _ { i } , x \rangle > 0 ) \: x \big ] \right\| _ { 2 } \leq \big ( \mathbb { E } ( f - f ^ { * } ) ^ { 2 } \big ) ^ { 1 / 2 } \big ( \mathbb { E } \| x \| _ { 2 } ^ { 2 } \big ) ^ { 1 / 2 } \leq \sqrt { 2 d L ( w ( 0 ) ) }
$$

along the trajectory, so $w ( t )$ is Lipschitz on $[ 0 , T )$ and has a limit $w ( T )$ . By Lemma $A.1, $w ( T ) \not \in \Omega$$ since otherwise the solution would extend beyond $T ;$ and $w ( T ) \neq ( 0 , 0 )$ by Lemma D.1. Exchanging the two students if necessary, we may assume that $w _ { 1 } ( T ) = 0 \neq w _ { 2 } ( T )$ . Then Lemma D.2 applies.

If no limit point of $( \bar { w } _ { 1 } ( t ) , w _ { 2 } ( t ) )$ is one of the two points in (D.5), then by Lemma D.5, $w ( t ) \in \mathcal { B } _ { n }$ for some n and all t close to T. Otherwise, say, $( - v _ { 1 } , v _ { 2 } )$ is a limit point. Then $w _ { 2 } ( T ) = v _ { 2 } ,$ and the limit $\psi _ { * }$ in Lemma D.2 equals $\Psi _ { v _ { 2 } } ( - v _ { 1 } ) = 0$ . Since $\Psi _ { v _ { 2 } } ( u ) = l ( \angle ( u , v _ { 1 } ) )$ vanishes only at $u = - v _ { 1 }$ by Lemma $\mathrm { A . 2 }$ , every limit point of $\bar { w } _ { 1 } ( t )$ equals $- v _ { 1 }$ . Hence $\bar { w } _ { 1 } ( t ) \rightarrow - v _ { 1 }$ , and by Proposition D.9, $w ( t )$ lies in its null set B for all t close to $T$ . The point $( - v _ { 2 } , v _ { 1 } )$ is handled in the same way, with the teachers exchanged.

In all cases, $w ( t )$ lies, for all t close to $T ,$ in one of countably many null sets: the sets $\mathcal { B } _ { n }$ , the set B of Proposition D.9 and its analogue with the teachers exchanged, and the images of all these sets under the exchange of the two students. Lemma D.10 completes the proof. ■

A trajectory that stays in Ω for all time can still approach ∂Ω as $t \to \infty$ . We first show that every such trajectory converges, and then that its limit lies on ∂Ω only for a null set of initializations.

Proposition D.12 (Convergence of global solutions). Let $w ( 0 ) \in \Omega$ with $T = \infty$ . Then the trajectory has finite length, it converges to some $w _ { \infty }   \in   ( \mathbb { R } ^ { d } ) ^ { 2 }$ , and $0   \in   \partial L ( w _ { \infty } )$ , where $\partial L$ is the limiting (Mordukhovich) subdifferential. In particular, $\nabla L ( w _ { \infty } ) = 0 \mathit { i f } \: w _ { \infty } \in \Omega$

Proof of Proposition D.12. Since $L ( w ( t ) )$ is nonincreasing and nonnegative, it has a limit $L _ { \infty }$ , and since

$$
\frac { \mathrm { d } } { \mathrm { d } t } L ( w ( t ) ) = - \| \nabla L ( w ( t ) ) \| _ { 2 } ^ { 2 } ,\tag{D.15}
$$

we have $\textstyle \int _ { 0 } ^ { \infty } \| \nabla L ( w ( t ) ) \| _ { 2 } ^ { 2 }   \mathrm { d } t < \infty$ . By (D.1), the trajectory is bounded. Hence there are $t _ { n } \to \infty$ with $\nabla L ( \dot { w } ( t _ { n } ) ) \to 0$ and $w ( t _ { n } ) \to w _ { \infty }$ for some $w _ { \infty }$

For nonzero arguments, the kernel K is built from norms, inner products, algebraic operations and arccos on [−1, 1], whose graph is the inverse graph of cos on $[ 0 , \pi ]$ . Extending it by zero where an argument vanishes preserves subanalyticity, and the bound $0 \leq K ( u , v ) \leq \| u \| _ { 2 } \| v \| _ { 2 } / 2$ , which follows from Lemma A.2, gives continuity there. Hence $L$ is continuous and globally subanalytic on $( \mathbb { R } ^ { d } ) ^ { 2 }$ . On Ω, $\partial L ( w )   =   \{ \nabla L ( w ) \}$ , because L is $C ^ { 1 }$ there. By continuity, $L ( w _ { \infty } ) = L _ { \infty }$ , and since $\nabla L ( w ( t _ { n } ) ) \in \partial L ( w ( t _ { n } ) )$ tends to zero while $L ( w ( t _ { n } ) ) \to L ( w _ { \infty } )$ , the closedness of the limiting subdifferential gives $0 \in \partial L ( w _ { \infty } )$

Because $w _ { \infty }$ may lie on ∂Ω, where L is not differentiable, we use the nonsmooth Łojasiewicz inequality for continuous subanalytic functions (Bolte et al., 2007, Theorem 3.1). It gives $r _ { 0 } , C , \delta _ { 0 } > 0$ and $\mu \in [ 0 , 1 )$ such that

$$
\begin{aligned} { | L ( w ) - L _ { \infty } | ^ { \mu } \leq C \operatorname { d i s t } \bigl ( 0 , \partial L ( w ) \bigr ) \qquad \operatorname { w h e n e v e r } \| w - w _ { \infty } \| _ { 2 } < r _ { 0 } \operatorname { a n d } 0 < | L ( w ) - L _ { \infty } | < \delta _ { 0 } . } \\ \end{aligned}
$$

If $L ( w ( t ) ) = L _ { \infty }$ at some finite time, then by (D.15) the trajectory is constant from that time on. Otherwise, whenever $\| w ( t ) - w _ { \infty } \| _ { 2 } < r _ { 0 }$ and $L ( w ( t ) ) - L _ { \infty } < \delta _ { 0 }$ ,

$$
- \frac { \operatorname { d } } { \operatorname { d }  t } \big ( L ( w ( t ) ) - L _ { \infty } \big ) ^ { 1 - \mu } = ( 1 - \mu ) \frac { \| \nabla L ( w ( t ) ) \| _ { 2 } ^ { 2 } } { ( L ( w ( t ) ) - L _ { \infty } ) ^ { \mu } } \geq \frac { 1 - \mu } { C } \| \dot { w } ( t ) \| _ { 2 } .
$$

Choose n so large that $\| w ( t _ { n } ) - w _ { \infty } \| _ { 2 } < r _ { 0 } / 2 ,   L ( w ( t _ { n } ) ) - L _ { \infty } < \delta _ { 0 }$ , and $\begin{array} { r } { \frac { C } { 1 - \mu } ( L ( w ( t _ { n } ) ) - L _ { \infty } ) ^ { 1 - \mu } < } \end{array}$ $r _ { 0 } / 2$ . If the trajectory left the ball $\{ \| w - w _ { \infty } \| _ { 2 } < r _ { 0 } \}$ after $t _ { n } ,$ integrating the last inequality up to the first exit time would show that its length after $t _ { n }$ is less than $r _ { 0 } / 2$ , which is impossible. Hence it stays in the ball, and the same inequality gives $\textstyle \int _ { t _ { n } } ^ { \infty } \| \dot { w } ( t ) \| _ { 2 } \operatorname { d }  t < \infty$ . The trajectory therefore converges, and its limit is $w _ { \infty }$ ■

Proposition D.13 (Avoidance of ∂Ω as $t \rightarrow \infty )$ . The set of $w ( 0 ) \in \Omega$ with $T = \infty$ whose trajectory converges to a point of ∂Ω is null.

Proof of Proposition D.13. Let w be such a trajectory, with limit $w _ { \infty } \; \in \; \partial \Omega$ By Lemma D.1, $w _ { \infty } \neq ( 0 , 0 )$ ; exchanging the two students if necessary, we may assume that $w _ { \infty } = ( 0 , w _ { 2 , * } )$ with $w _ { 2 , * } \neq 0$ . By Proposition D.12, the trajectory has finite length, so Lemma D.2 applies with $T = \infty$ Moreover, by the third equation in $(D.4), $\dot { w } _ { 2 } ( t ) \to F _ { b } ( w _ { 2 , * } )$$ ; since $w _ { 2 } ( t )$ converges, this limit is zero. On the other hand, $F _ { b } ( v _ { 2 } ) \neq 0$ by the formula in Appendix D.1.3, and $F _ { b } ( v _ { 1 } ) \neq 0$ by symmetry. Hence $w _ { 2 , * } \notin \{ v _ { 1 } , v _ { 2 } \}$ , no limit point of $( \bar { w } _ { 1 } ( t ) , w _ { 2 } ( t ) )$ is one of the two points in (D.5), and by Lemma $D.5, $w ( t ) \in \mathcal { B } _ { n }$$ for some n and all large t. Together with the images of the sets $\mathcal { B } _ { n }$ under the exchange of the two students, Lemma D.10 completes the proof. ■

## D.2 Saddle avoidance and global convergence

It remains to show that trajectories converge to strict saddles in Ω only for a null set of initializations.

Proposition D.14 (Avoidance of strict saddles). The set of $w ( 0 ) \in \Omega$ with $T = \infty$ whose trajectory converges to a strict saddle of L in Ω, that is, a stationary point in Ω at which $\nabla ^ { 2 } L$ has a negative eigenvalue, is null.

Proof of Proposition $D . I \not \downarrow .$ . For $n \geq 1$ , choose a function in $C _ { c } ^ { \infty } ( \Omega )$ equal to one on a neighborhood of $\{ w : \| w \| _ { 2 } \leq n ,$ , min $( r _ { 1 } , r _ { 2 } ) \geq 1 / n \}$ , and let $L _ { n }$ be its product with $L ,$ extended by zero outside $\Omega .$ Then $L _ { n }$ is $C ^ { 2 }$ on $( \mathbb { R } ^ { d } ) ^ { 2 }$ by Lemma $\mathrm { A } . 1$ , and its gradient has compact support, so its gradient flow is defined for all time. By Bah et al. (2022, Theorem 28), the set $\mathcal { S } _ { n }$ of initial points whose $L _ { n } \mathrm { - g r a d i e n t }$ flow converges to a strict saddle of $L _ { n }$ is null.

Suppose that a trajectory converges to a strict saddle $w _ { \infty } \in \Omega$ of L. Then there are n and $t _ { 1 }$ such that $w _ { \infty }$ and $w ( t )$ for all $t \geq t _ { 1 }$ lie in the open set where $L _ { n } = L$ . Hence $w _ { \infty }$ is a strict saddle of $L _ { n }$ , and for every $t \geq t _ { 1 }$ the L<sub>n</sub>-gradient flow starting at $w ( t )$ follows the original trajectory, so $w ( t ) \in \mathcal { S } _ { n }$ . Lemma D.10, applied to $\textstyle \bigcup _ { n } { \mathcal { S } } _ { n } \cap \Omega$ , completes the proof. ■

Proof of Theorem $4 . { \mathcal { I } } .$ The initializations with $w _ { 1 } ( 0 ) = 0 \; \mathrm { o r } \; w _ { 2 } ( 0 ) = 0$ form a null set, so we consider $w ( 0 ) \in \Omega$ . Outside the null set of Proposition D.11, $T = \infty .$ that is, the solution exists for all $t \geq 0$ and both weights stay nonzero. By Proposition D.12, it converges to some $w _ { \infty }$ with $0 \in \partial L ( w _ { \infty } )$ Outside the null set of Proposition D.13, $w _ { \infty } \in \Omega$ , and then $\nabla L ( w _ { \infty } ) = 0$ . By Theorem 3.5, every stationary point in Ω outside $\mathcal { G }$ has a strictly negative Hessian direction, that is, it is a strict saddle, and by Proposition D.14 convergence to a strict saddle happens only on a null set. Hence, for almost every initialization, the solution exists for all $t \geq 0$ , both weights stay nonzero, and $w ( t )$ converges to $( v _ { 1 } , v _ { 2 } ) { \mathrm { ~ o r ~ } } ( v _ { 2 } , v _ { 1 } )$ ■

## E Approach to the bisector saddle

As in Lemma 4.1, we consider $\alpha = \angle ( v _ { 1 } , v _ { 2 } ) \in ( 0 , \pi / 2 ]$ We recall the set Ω of pairs $( w _ { 1 } , w _ { 2 } )$ with $w _ { 1 } , w _ { 2 } \neq 0$ and the notation $r _ { i } = \| w _ { i } \| _ { 2 }$ from Appendix D. For $w ( 0 ) \in \Omega$ , we write $[ 0 , T _ { \mathrm { m a x } } )$ for the maximal interval on which the gradient-flow solution exists in $\Omega ;$ it is well defined by Lemma $\mathrm { A } . 1$ By (3.5) and (A.1b), $r _ { - } = 4 l ( \pi - \alpha / 2 )$ and $r _ { \pm } = 4 l ( \alpha / 2 )$ , so Lemma $\mathrm { A . 2 }$ gives $0 < r _ { - } < 2$ and $r _ { + } \leq 2$ . For unit vectors $p , q \in \mathbb { R } ^ { d }$ , we also use

$$
\angle ( p , q ) = 2 \arcsin \frac { \| p - q \| _ { 2 } } { 2 } \leq \frac { \pi } { 2 } \| p - q \| _ { 2 } ,\tag{E.1}
$$

which holds because arcsin is convex on $[ 0 , 1 ]$ , with arcsin $0 = 0$ and arcsin $1 = \pi / 2$

## E.1 Norm bounds

Lemma E.1. Let $w ( 0 ) \in \Omega . \quad \mathit { F o r } \quad 0 \leq t < T _ { \operatorname* { m a x } }$ and $i = 1 , 2 ]$ , we have $r _ { i } ( t ) \leq r _ { i } ( 0 ) + t$ . If, in addition, $r _ { i } ( 0 ) \leq 2$ , then $r _ { i } ( t ) \leq 2 \; \mathit { f o r } \; 0 \leq t < T _ { \operatorname* { m a x } }$

Proof of Lemma E.1. By Lemma $A.5, $\dot { r } _ { i } \leq 1 - r _ { i } / 2 \leq 1$$ , and integration gives the first bound. The same inequality reads $\textstyle \frac { \operatorname { d }  } { \operatorname { d }  } ( r _ { i } { - } 2 ) \leq - ( r _ { i } { - } 2 ) / 2$ , so Grönwall’s inequality gives $r _ { i } ( t ) - 2 \leq$ $( r _ { i } ( 0 ) - 2 ) e ^ { - t / 2 } \leq 0$ ■

Lemma E.2. Let $w ( 0 ) \in \Omega$ and $T > 0$ satisfy ma $\mathrm { x } _ { i = 1 , 2 }   r _ { i } ( 0 ) + T \leq r _ { - } / 4$ . Then $T _ { \mathrm { m a x } } > T$ , and

$$
r _ { i } ( 0 ) + \frac { r _ { - } } { 4 } \mathop { t \leq r _ { i } ( t ) } \leq r _ { i } ( 0 ) + t , \qquad 0 \leq t \leq T , \quad i = 1 , 2 .
$$

Proof of Lemma E.2. Let $0   \leq   t   <$ min $\{ T , T _ { \mathrm { m a x } } \}$ By Lemma E.1, $r _ { i } ( t )   \leq   r _ { i } ( 0 )   +   t   \leq   r _ { - } / 4$ for $i = 1 , 2 .$ , so Lemma A.5 gives $\dot { r } _ { i } ( t ) \geq r _ { - } / 2 - ( r _ { 1 } ( t ) + r _ { 2 } ( t ) ) / 2 \geq r _ { - } / 4$ . Integration proves the two bounds for these t. If $T _ { \mathrm { m a x } } \leq T$ , the bounds keep $w ( t ) ,   0 \leq t < T _ { \mathrm { m a x } }$ , in the compact subset of Ω on which $r _ { i } ( 0 ) \leq \| w _ { i } \| _ { 2 } \leq r _ { - } / 4$ for $i = 1 , 2$ . By Lemma $\mathrm { A } . 1$ , the solution then extends beyond $T _ { \mathrm { m a x } } ,$ which is impossible. Hence $T _ { \mathrm { m a x } } > T$ , and the bounds hold at $t = T$ by continuity. ■

## E.2 Alignment with the bisector and balance of the norms

The alignment of $\bar { w } _ { i }$ with v¯ is driven by the component along v¯ of the projected teacher force in (A.13).

Lemma E.3. For a unit vector $q \in \mathbb { R } ^ { d }$ , let

$$
\psi ( q ) : = \Big \langle \bar { v } , P _ { q } ^ { \perp } \big ( ( \pi - \angle ( q , v _ { 1 } ) ) v _ { 1 } + ( \pi - \angle ( q , v _ { 2 } ) ) v _ { 2 } \big ) \Big \rangle
$$

be the component along v¯ of the projected teacher force at q. Then $\psi ( q ) \geq 0$ , with equality if and only if $q = \bar { v } \quad o r \quad q = - \bar { v }$

Proof of Lemma E.3. We write $\theta _ { j } = \angle ( q , v _ { j } )$ for $j = 1 , 2$ . Since $\bar { v } = ( v _ { 1 } + v _ { 2 } ) / ( 2 \operatorname { c o s } ( \alpha / 2 ) )$ , we have $\langle \bar { v } , v _ { j } \rangle = \cos ( \alpha / 2 )$ and $\langle \bar { v } , q \rangle = ( \cos \theta _ { 1 } + \cos \theta _ { 2 } ) / ( 2 \cos ( \alpha / 2 ) )$ . Expanding $P _ { q } ^ { \perp } = I - q q ^ { \top }$ therefore gives

$$
2 \operatorname { c o s } \frac { \alpha } { 2 } \psi ( q ) = 2 \operatorname { c o s } ^ { 2 } \frac { \alpha } { 2 } \left( 2 \pi - \theta _ { 1 } - \theta _ { 2 } \right) - ( \operatorname { c o s } \theta _ { 1 } + \operatorname { c o s } \theta _ { 2 } ) \big ( ( \pi - \theta _ { 1 } ) \operatorname { c o s } \theta _ { 1 } + ( \pi - \theta _ { 2 } ) \operatorname { c o s } \theta _ { 2 } \big ) .
$$

By symmetry we may assume $\theta _ { 1 } \geq \theta _ { 2 }$ . We set $x = \theta _ { 1 } + \theta _ { 2 }$ and $y = \theta _ { 1 } - \theta _ { 2 }$ . The triangle inequality for angles, applied to $q , v _ { 1 } , v _ { 2 }$ and $\mathrm { t o } - q , v _ { 1 } , v _ { 2 } ,$ , gives $\alpha \leq x \leq 2 \pi - \alpha$ and $0 \leq y \leq \alpha \leq \pi / 2$ . Since cos $\theta _ { 1 } + \operatorname { c o s } \theta _ { 2 } = 2 \operatorname { c o s } ( x / 2 ) \operatorname { c o s } ( y / 2 )$ and

$$
( \pi - \theta _ { 1 } ) \operatorname { c o s } \theta _ { 1 } + ( \pi - \theta _ { 2 } ) \operatorname { c o s } \theta _ { 2 } = ( 2 \pi - x ) \operatorname { c o s } \frac { x } { 2 } \operatorname { c o s } \frac { y } { 2 } + y \operatorname { s i n } \frac { x } { 2 } \operatorname { s i n } \frac { y } { 2 } ,
$$

the identity above becomes

$$
2 \operatorname { c o s } \frac { \alpha } { 2 } \psi ( q ) = 2 ( 2 \pi - x ) \Bigl ( \operatorname { c o s } ^ { 2 } \frac { \alpha } { 2 } - \operatorname { c o s } ^ { 2 } \frac { x } { 2 } \operatorname { c o s } ^ { 2 } \frac { y } { 2 } \Bigr ) - \frac { y } { 2 } \operatorname { s i n } x \operatorname { s i n } y .\tag{E.2}
$$

As $x / 2 \in [ \alpha / 2 , \pi - \alpha / 2 ]$ , we have $\operatorname { c o s } ^ { 2 } ( x / 2 ) \leq \operatorname { c o s } ^ { 2 } ( \alpha / 2 )$ , so the right-hand side is at least

$$
2 ( 2 \pi - x ) \operatorname { c o s } ^ { 2 } \frac { \alpha } { 2 } \operatorname { s i n } ^ { 2 } \frac { y } { 2 } - \frac { y } { 2 } \operatorname { s i n } x \operatorname { s i n } y = 2 \operatorname { s i n } \frac { y } { 2 } \Big ( ( 2 \pi - x ) \operatorname { c o s } ^ { 2 } \frac { \alpha } { 2 } \operatorname { s i n } \frac { y } { 2 } - \frac { y } { 2 } \operatorname { c o s } \frac { y } { 2 } \operatorname { s i n } x \Big ) .
$$

Since $0 \leq y / 2 \leq \pi / 4$ and tan $u \geq u$ for $0 \leq u < \pi / 2$ , we have sin $\underline { { \phantom { . } } } ( y / 2 ) \geq ( y / 2 ) \operatorname { c o s } ( y / 2 )$ , and hence

$$
2 \operatorname { c o s } \frac { \alpha } { 2 } \: \psi ( q ) \geq \frac { y } { 2 } \operatorname { s i n } y \left( ( 2 \pi - x ) \operatorname { c o s } ^ { 2 } \frac { \alpha } { 2 } - \operatorname { s i n } x \right) \nonumber .\tag{E.3}
$$

For $x \leq \pi .$ , the last factor is at least $\pi \cos ^ { 2 } ( \alpha / 2 ) - 1 \geq \pi / 2 - 1 > 0$ , because $\cos ^ { 2 } ( \alpha / 2 ) \geq 1 / 2$ . For $\pi < x \leq 2 \pi - \alpha$ , it is positive because sin $x < 0$ and $2\pi - x > 0$ . Since sin $y \geq 0$ , it follows that $\psi ( q ) \geq 0$

If $q = \pm \bar { v }$ , then $\theta _ { 1 } = \theta _ { 2 }$ , so the teacher force is a multiple of $v _ { 1 } + v _ { 2 }$ and $P _ { q } ^ { \perp }$ annihilates it; thus $\psi ( q ) = 0$ . Conversely, suppose that $\psi ( q ) = 0$ . Then (E.3) forces y sin $y = 0$ , that is, $y = 0$ , and (E.2) reduces to $2 ( 2 \pi - x ) ( \operatorname { c o s } ^ { 2 } ( \alpha / 2 ) - \operatorname { c o s } ^ { 2 } ( x / 2 ) ) { = } 0$ . Since $x < 2 \pi$ , this gives $x = \alpha$ or $x = 2 \pi - \alpha$ With $y = 0$ , we have $\langle q , \bar { v } \rangle   =   \cos ( x / 2 ) / \cos ( \alpha / 2 )$ , which equals 1 in the first case and −1 in the second. Hence $q = \bar { v } { \mathrm { ~ o r ~ } } q = - \bar { v }$ ■

Lemma E.4. For every $\eta \in ( 0 , \pi / 2 )$ and $\varepsilon \in ( 0 , 1 ]$ , there is $\delta = \delta ( \alpha , \eta , \varepsilon ) > 0$ , independent of d, such that $\psi ( q ) \geq \delta$ for every unit vector $q \in \mathbb { R } ^ { d }$ with $\| q - \bar { v } \| _ { 2 } \geq \varepsilon$ and $\angle ( q , \bar { v } ) \leq \pi - \eta$

Proof of Lemma $E . { \not 4 } .$ Let $a = \langle q , \bar { v } \rangle$ and $b \; = \; \langle q , v _ { \Delta } \rangle$ , so that $a^{2} + b^{2} \leq 1. \quad  By    (2.4), v_{1} =$ $\cos ( \alpha / 2 ) \bar { v } + \sin ( \alpha / 2 ) v _ { \Delta }$ and $v _ { 2 } = \operatorname { c o s } ( \alpha / 2 ) \bar { v } - \operatorname { s i n } ( \alpha / 2 ) v _ { \Delta }$ , so cos $\angle ( q , v _ { 1 } ) = a \cos ( \alpha / 2 ) + b \sin ( \alpha / 2 )$ and cos $\angle ( q , v _ { 2 } ) = a \cos ( \alpha / 2 ) - b \sin ( \alpha / 2 )$ . Expanding $P _ { q } ^ { \perp } = I - q q ^ { \top }$ in the definition of ψ shows that $\psi ( q ) = \tilde { \psi } ( a , b )$ for a continuous function $\tilde { \psi }$ on the closed unit disk $\mathcal { D } \subset \mathbb { R } ^ { 2 }$ that depends only on $\alpha .$ The two conditions on $q$ read $a \leq 1 - \varepsilon ^ { 2 } / 2$ and $a \geq - \cos \eta$ . They define a compact set $\mathcal { K } \subset \mathcal { D }$ which is nonempty because $\varepsilon \leq 1$ . Every point of $\mathcal { D }$ is the pair $( a , b )$ of some unit vector in $\mathbb { R } ^ { 3 }$ , so Lemma E.3, applied in $\mathbb { R } ^ { 3 }$ to two teachers at angle $\alpha ,$ shows that $\tilde { \psi }$ is nonnegative on $\mathcal { D }$ and vanishes only at $( 1 , 0 )$ and $( - 1 , 0 )$ . Neither point lies in $\mathcal { K } .$ . Hence $\delta : = \operatorname* { m i n } _ { \mathcal { K } } \tilde { \psi }$ is positive, and it depends only on α, η and $\varepsilon .$ ■

Lemma E.5. Let $w ( 0 ) \in \Omega$ , and let $\begin{array} { r } { E _ { i } : = \frac { 1 } { 2 } \| \bar { w } _ { i } - \bar { v } \| _ { 2 } ^ { 2 } \; \mathit { f o r } \; i = 1 , 2 . \; \mathit { F o r } \; 0 \leq t < T _ { \mathrm { m a x } } } \end{array}$

$$
\dot { E } _ { i } \leq - \frac { \psi ( \bar { w } _ { i } ) } { 2 \pi r _ { i } } + \frac { r _ { 3 - i } } { 2 r _ { i } } \leq \frac { r _ { 3 - i } } { 2 r _ { i } } , \qquad i = 1 , 2 ,\tag{E.4}
$$

and

$$
\frac { \operatorname { d } } { \operatorname { d }  t } ( E _ { 1 } + E _ { 2 } ) \leq 2 \operatorname* { m a x } _ { j = 1 , 2 } \frac { r _ { 3 - j } } { r _ { j } } \left( E _ { 1 } + E _ { 2 } \right) .\tag{E.5}
$$

Proof of Lemma E.5. Since $E _ { i } = 1 - \langle \bar { w } _ { i } , \bar { v } \rangle ,   ( \mathrm { A . 1 3 ) }$ and (A.14) give

$$
\dot { E } _ { i } = - \frac { \psi ( \bar { w } _ { i } ) } { 2 \pi r _ { i } } + \frac { \pi - \gamma } { 2 \pi } \thinspace \frac { r _ { 3 - i } } { r _ { i } } \left\langle \bar { v } , P _ { \bar { w } _ { i } } ^ { \perp } \bar { w } _ { 3 - i } \right\rangle .
$$

The first inequality in (E.4) follows from $0 \leq \pi - \gamma \leq \pi$ and $| \langle \bar { v } , P _ { \bar { \bar { w } } _ { i } } ^ { \perp } \bar { w } _ { 3 - i } \rangle |   \leq   1$ , and the second from Lemma E.3. For (E.5), let $e _ { i }   =   \bar { w } _ { i } - \bar { v }$ Since $P _ { \bar { w } _ { i } } ^ { \perp } \bar { w } _ { i }   =   0$ , we have $P _ { \bar { w } _ { i } } ^ { \perp } \bar { v }   =   - P _ { \bar { w } _ { i } } ^ { \perp } e _ { i }$ and $P _ { \bar { w } _ { i } } ^ { \perp } \bar { w } _ { 3 - i } = P _ { \bar { w } _ { i } } ^ { \perp } ( e _ { 3 - i } - e _ { i } )$ . Since $P _ { \overline { { w } } _ { i } } ^ { \perp }$ is an orthogonal projection, the Cauchy–Schwarz inequality gives

$$
\big | \big \langle \bar { v } , P _ { \bar { w } _ { i } } ^ { \perp } \bar { w } _ { 3 - i } \big \rangle \big | = \big | \big \langle P _ { \bar { w } _ { i } } ^ { \perp } e _ { i } , P _ { \bar { w } _ { i } } ^ { \perp } ( e _ { 3 - i } - e _ { i } ) \big \rangle \big | \leq \| e _ { i } \| _ { 2 } \big ( \| e _ { 1 } \| _ { 2 } + \| e _ { 2 } \| _ { 2 } \big ) .
$$

Dropping the nonpositive first term and summing over $i ,$ we obtain

$$
\frac { \operatorname { d } } { \operatorname { d }  t } ( E _ { 1 } + E _ { 2 } ) \leq \frac { 1 } { 2 } \operatorname* { m a x } _ { j = 1 , 2 } \frac { r _ { 3 - j } } { r _ { j } } \left( \| e _ { 1 } \| _ { 2 } + \| e _ { 2 } \| _ { 2 } \right) ^ { 2 } \leq \operatorname* { m a x } _ { j = 1 , 2 } \frac { r _ { 3 - j } } { r _ { j } } \left( \| e _ { 1 } \| _ { 2 } ^ { 2 } + \| e _ { 2 } \| _ { 2 } ^ { 2 } \right) ,
$$

which is (E.5).

While the weights are small, the factor $1 / r _ { i }$ in the first term of (E.4) makes the alignment fast. The next lemma shows that it takes place on a time scale proportional to $r _ { \mathrm { i n i t } }$

Lemma E.6. Let $\eta \in ( 0 , \pi / 2 ) ,   0 < m \leq M$ and $\varepsilon \in ( 0 , 1 ]$ . There are constants $\Lambda , r _ { 0 } > 0$ , depending only on $\alpha , \eta , m , M , \varepsilon$ and not on $d ,$ with the following property. If $w ( 0 ) \in \Omega$ satisfies

$$
r _ { \operatorname { i n i t } } \leq r _ { 0 } , \qquad m r _ { \operatorname { i n i t } } \leq r _ { i } ( 0 ) \leq M r _ { \operatorname { i n i t } } , \qquad \angle ( \bar { w } _ { i } ( 0 ) , \bar { v } ) \leq \pi - \eta , \qquad i = 1 , 2 ,
$$

then $T _ { \mathrm { m a x } } > \Lambda r _ { \mathrm { i n i t } }$ and ∥w¯i(Λr<sub>init</sub>) − <sup>v</sup>¯∥2 < ε for i = 1, 2.

Proof of Lemma E.6. Let $\delta = \delta ( \alpha , \eta , \varepsilon / 2 )$ be the constant of Lemma E.4, and set

$$
\Lambda : = M \big ( e ^ { 6 \pi / \delta } - 1 \big ) , \qquad B : = \frac { M + \Lambda } { 2 m } , \qquad r _ { 0 } : = \operatorname* { m i n } \left\{ \frac { r _ { - } } { 4 ( M + \Lambda ) } , \frac { \delta } { 4 \pi B ( M + \Lambda ) } , \frac { \varepsilon ^ { 2 } } { 8 B \Lambda } \right\} .
$$

Since max<sub>i</sub> $\begin{aligned} { } & { { } ; r _ { i } ( 0 ) + \Lambda r _ { \operatorname { i n i t } } \leq ( M + \Lambda ) r _ { \operatorname { i n i t } } \leq r _ { - } / 4 , } \\ \end{aligned}$ Lemma E.2 gives $T _ { \mathrm { m a x } } > \Lambda r _ { \mathrm { i n i t } }$ and

$$
m r _ { \operatorname * { i n i t } } \leq r _ { i } ( t ) \leq M r _ { \operatorname * { i n i t } } + t \leq ( M + \Lambda ) r _ { \operatorname * { i n i t } } , \qquad 0 \leq t \leq \Lambda r _ { \operatorname * { i n i t } } , \quad i = 1 , 2 .
$$

In particular, $r _ { 3 - i } / r _ { i } \leq 2 B$ on this interval, and Lemma E.5 gives

$$
\dot { E } _ { i } \leq - \frac { \psi ( \bar { w } _ { i } ) } { 2 \pi r _ { i } } + B \leq B , \qquad 0 \leq t \leq \Lambda r _ { \operatorname * { i n i t } } , \quad i = 1 , 2 .\tag{E.6}
$$

Fix $i ,$ and suppose that $\lVert \bar { w } _ { i } ( t )   -   \bar { v } \rVert _ { 2 } \geq \varepsilon / 2$ for all $t \in [ 0 , \Lambda r _ { \mathrm { i n i t } } ]$ . At every such t with $\angle ( \bar { w } _ { i } ( t ) , \bar { v } ) \leq$ $\pi - \eta$ , Lemma E.4, the bound $r _ { i } \leq ( M + \Lambda ) r _ { \mathrm { i n i t } }$ and the choice of $r _ { 0 }$ give

$$
\dot { E } _ { i } \leq - \frac { \delta } { 2 \pi ( M + \Lambda ) r _ { \operatorname { i n i t } } } + B \leq - B < 0 .
$$

Let $t _ { * }$ be the supremum of the times $t \leq \Lambda r _ { \mathrm { i n i t } }$ such that $\angle ( \bar { w } _ { i } , \bar { v } ) \leq \pi - \eta$ on $[ 0 , t ]$ . By continuity, the angle condition holds on $[ 0 , t _ { * } ] ,$ , so $E _ { i }$ is decreasing there and $\dot { E } _ { i } ( t _ { * } ) < 0$ . The angle $\angle ( \bar { w } _ { i } , \bar { v } ) =$ arccos $( 1 - E _ { i } )$ increases with $E _ { i } . \mathrm { ~ I f ~ } t _ { * } < \Lambda r _ { \mathrm { i n i t } }$ , then $E _ { i } ( t ) < E _ { i } ( t _ { * } ) \leq E _ { i } ( 0 )$ for t slightly larger than $t _ { * } .$ , and the angle condition holds beyond $t _ { * } .$ , contradicting the definition of $t _ { * }$ . Hence $t _ { * } = \Lambda r _ { \mathrm { i n i t } }$ and $\psi ( \bar { w } _ { i } ) \geq \delta$ on the whole interval. The first bound in (E.6), together with $r _ { i } ( t ) \leq M r _ { \mathrm { i n i t } } + t ,$ now gives

$$
E _ { i } ( 0 ) - E _ { i } ( \Lambda r _ { \operatorname* { i n i t } } ) \geq \int _ { 0 } ^ { \Lambda r _ { \operatorname* { i n i t } } } \left( \frac { \delta } { 2 \pi ( M r _ { \operatorname* { i n i t } } + t ) } - B \right) \operatorname { d } t = \frac { \delta } { 2 \pi } \operatorname { l o g } \left( 1 + \frac { \Lambda } { M } \right) - B \Lambda r _ { \operatorname* { i n i t } } \geq 3 - \frac { \varepsilon ^ { 2 } } { 8 } > 2 .
$$

This is impossible, since $E _ { i } \geq 0$ and $E _ { i } ( 0 ) = 1 - \operatorname { c o s } \angle ( \bar { w } _ { i } ( 0 ) , \bar { v } ) \leq 1 + \operatorname { c o s } \eta < 2$ . Hence there is $t _ { i } \in$ $[ 0 , \Lambda r _ { \mathrm { i n i t } } ]$ with $\| \bar { w } _ { i } ( t _ { i } ) - \bar { v } \| _ { 2 } < \varepsilon / 2$ , that is, $E _ { i } ( t _ { i } ) < \varepsilon ^ { 2 } / 8 .$ The second bound in $( \mathrm { E . 6 ) }$ <u>and</u> the choice of $r _ { 0 }$ then give $E _ { i } ( \Lambda r _ { \operatorname { i n i t } } ) \leq E _ { i } ( t _ { i } ) + B \Lambda r _ { \operatorname { i n i t } } < \varepsilon ^ { 2 } / 4 , \operatorname { s o } \| \bar { w } _ { i } ( \Lambda r _ { \operatorname { i n i t } } ) - \bar { v } \| _ { 2 } = \sqrt { 2 E _ { i } ( \Lambda r _ { \operatorname { i n i t } } ) } < \varepsilon .$ ■

After this interval, the norms need a time of order one to grow. As long as the ratio $r _ { 3 - i } / r _ { i }$ stays bounded, (E.5) allows the direction errors to grow only by a bounded factor over such a time.

Lemma E.7. Let $C \geq 1 ,   \eta \in ( 0 , \pi / 2 )$ and $T _ { \alpha } : = r _ { - } / 8$ . For every $\varepsilon \in ( 0 , 1 ]$ and $T > T _ { \alpha }$ , there is $r _ { 0 } = r _ { 0 } ( \alpha , C , \eta , \varepsilon , T ) > 0$ , independent of d, with the following property. If the initialization is C-balanced, $0 < r _ { \mathrm { i n i t } } \leq r _ { 0 }$ , and $\angle ( \bar { w } _ { i } ( 0 ) , - \bar { v } ) \geq \eta \; \mathit { f o r } \; i = 1 , 2$ , then $T _ { \mathrm { m a x } } > T$ and

$$
\| \bar { w } _ { i } ( t ) - \bar { v } \| _ { 2 } < \varepsilon , \qquad | r _ { 1 } ( t ) - r _ { 2 } ( t ) | < \varepsilon , \qquad T _ { \alpha } \leq t \leq T , \quad i = 1 , 2 .
$$

Proof of Lemma E.7. Let

$$
K : = \operatorname { e x p } \left( C + \frac { 2 5 6 \thinspace T } { r _ { - } ^ { 2 } } \right) , \qquad \varepsilon _ { * } : = \frac { \operatorname* { m i n } \{ \varepsilon , r _ { - } / 2 \} } { 1 + 2 \pi T } .
$$

Let $\Lambda$ and $r _ { \mathrm { a } }$ be the constants of Lemma E.6 for $m = 2 / ( C + 1 ) ,   M = 2$ , the margin η and the tolerance $\varepsilon _ { * } / ( 2 \sqrt { K } )$ , and set

$$
r _ { 0 } : = \operatorname* { m i n } \left\{ r _ { \operatorname { a } } , \frac { r _ { - } } { 3 2 } , \frac { T _ { \alpha } } { \Lambda } , \frac { \operatorname* { m i n } \{ \varepsilon , r _ { - } / 2 \} } { 2 ( 2 + \Lambda ) } \right\} .
$$

Let $0 < r _ { \mathrm { i n i t } } \leq r _ { 0 }$ . Since $r _ { 1 } ( 0 ) + r _ { 2 } ( 0 ) = 2 r _ { \mathrm { i n i t } }$ and maxi $r _ { i } ( 0 ) \leq C \operatorname { m i n } _ { i } r _ { i } ( 0 )$ , we have $2 r _ { \mathrm { i n i t } } / ( C +$ $1 ) \leq r _ { i } ( 0 ) \leq 2 r _ { \mathrm { i n i t } }$ . Since $r _ { \mathrm { i n i t } } \leq r _ { - } / 3 2 ,$ , we get max<sub>i</sub> $r _ { i } ( 0 ) { + } T _ { \alpha } \leq r _ { - } / 1 6 { + } r _ { - } / 8 < r _ { - } / 4$ , so Lemma E.2 gives $T _ { \mathrm { m a x } }   >   T _ { \alpha }$ and $r _ { i } ( 0 ) + r _ { - } t / 4   \leq   r _ { i } ( t )   \leq   r _ { i } ( 0 ) + t$ for $0   \leq   t   \leq   T _ { \alpha }$ . Hence $r _ { i } ( T _ { \alpha } )   \geq   r _ { - } ^ { 2 } / 3 2$ Moreover, $r _ { 3 - i } ( t ) / r _ { i } ( t ) \leq ( r _ { 3 - i } ( 0 ) + t ) / ( r _ { i } ( 0 ) + r _ { - } t / 4 )$ . The right-hand side is a monotone function of t that equals $r _ { 3 - i } ( 0 ) / r _ { i } ( 0 ) \leq C$ at $t = 0$ and tends to $4 / r _ { - }$ as $t \to \infty$ . Hence

$$
\frac { r _ { 3 - i } ( t ) } { r _ { i } ( t ) } \leq \operatorname* { m a x } \left\{ C , \frac { 4 } { r _ { - } } \right\} , \qquad 0 \leq t \leq T _ { \alpha } , \quad i = 1 , 2 .
$$

(E.7)

The angular hypothesis is equivalent to $\angle ( \bar { w } _ { i } ( 0 ) , \bar { v } )   \leq   \pi   -   \eta ,$ so Lemma E.6 applies. At $\tau _ { \mathrm { a } } : =$ $\Lambda r _ { \mathrm { i n i t } } \leq T _ { \alpha } ,$ it gives $\| \bar { w } _ { i } ( \tau _ { \operatorname { a } } ) - \bar { v } \| _ { 2 } < \varepsilon _ { * } / ( 2 \sqrt { K } )$ , and hence $E _ { 1 } ( \tau _ { \operatorname { a } } ) + E _ { 2 } ( \tau _ { \operatorname { a } } ) < \varepsilon _ { * } ^ { 2 } / ( 4 K )$ , with $E _ { i }$ as in Lemma $\mathrm { E . 5 }$

Let $T ^ { \prime } : = \operatorname* { m i n } \{ T , T _ { \operatorname* { m a x } } \}$ , and let $\tau$ be the supremum of the times $t \in [ T _ { \alpha } , T ^ { \prime } )$ such that $r _ { 1 } , r _ { 2 } >$ $r _ { - } ^ { 2 } / 6 4$ on $[ T _ { \alpha } , t ]$ . Since $r _ { i } ( T _ { \alpha } )   \geq   r _ { - } ^ { 2 } / 3 2$ , we have $\tau > T _ { \alpha }$ . Since $r _ { i } ( 0 )   \leq   2 r _ { \mathrm { i n i t } }   \leq   2$ , Lemma E.1 gives $r _ { i }   \leq   2$ on $[ 0 , T _ { \mathrm { m a x } } )$ , so $r _ { 3 - i } / r _ { i }   \leq   1 2 8 / r _ { - } ^ { 2 }$ on $[ T _ { \alpha } , \tau )$ . Since $r _ { - } \; < \; 2$ and $C \geq 1$ , we have $2 T _ { \alpha } \operatorname* { m a x } \{ C , 4 / r _ { - } \} = \operatorname* { m a x } \{ C r _ { - } / 4 , 1 \} \leq C$ , and therefore

$$
\int _ { \tau _ { \mathtt { a } } } ^ { t } 2 \operatorname* { m a x } _ { j = 1 , 2 } \frac { r _ { 3 - j } } { r _ { j } } \mathrm { d } u \leq 2 T _ { \alpha } \operatorname* { m a x } \Bigl \{ C , \frac { 4 } { r _ { - } } \Bigr \} + \frac { 2 5 6   T } { r _ { - } ^ { 2 } } \leq \log K , \qquad \tau _ { \mathrm { a } } \leq t < \tau .
$$

Hence (E.5), (E.7) and Grönwall’s inequality give $\begin{array} { l } { E _ { 1 } ( t ) + E _ { 2 } ( t ) \leq K ( E _ { 1 } ( \tau _ { \tt a } ) + E _ { 2 } ( \tau _ { \tt a } ) ) < \varepsilon _ { * } ^ { 2 } / 4 } \\ \end{array}$ for $\tau _ { \mathrm { a } } \leq t < \tau$ , and therefore

$$
\| \bar { w } _ { i } ( t ) - \bar { v } \| _ { 2 } < \varepsilon _ { * } , \qquad \tau _ { \operatorname { a } } \leq t < \tau , \quad i = 1 , 2 .\tag{E.8}
$$

We next bound $r _ { 1 } - r _ { 2 }$ . By (A.15), (A.16) and (A.1b),

$$
\frac { \operatorname { d } } { \operatorname { d } } ( r _ { 1 } - r _ { 2 } ) = \sum _ { j = 1 } ^ { 2 } \bigl ( l ( \theta _ { 1 j } ) - l ( \theta _ { 2 j } ) \bigr ) - \Bigl ( \frac { 1 } { 2 } - l ( \gamma ) \Bigr ) ( r _ { 1 } - r _ { 2 } ) .
$$

Since $l ( \gamma ) \leq 1 / 2$ by Lemma A.2, solving this linear equation gives

$$
| r _ { 1 } ( t ) - r _ { 2 } ( t ) | \leq | r _ { 1 } ( 0 ) - r _ { 2 } ( 0 ) | + \int _ { 0 } ^ { t } \Bigl | \sum _ { j = 1 } ^ { 2 } \bigl ( l ( \theta _ { 1 j } ) - l ( \theta _ { 2 j } ) \bigr ) \Bigr | \mathrm { d } u .
$$

The integrand is at most 1, because $0   \leq   l   \leq   1 / 2$ . It is also at most $\gamma ,$ because $| l ^ { \prime } |   \leq   1 / 2$ by $(\mathrm { A . 2 ) }$ and $| \theta _ { 1 j } - \theta _ { 2 j } |   \leq   \gamma$ by the triangle inequality for angles. On $\left[ \tau _ { \mathrm { a } } , \tau \right)$ , (E.1) and (E.8) give $\gamma \leq \angle ( \bar { w } _ { 1 } , \bar { v } ) + \angle ( \bar { w } _ { 2 } , \bar { v } ) < \pi \varepsilon _ { * }$ . Using the bound 1 on $[ 0 , \tau _ { \operatorname { a } } ] , \: | r _ { 1 } ( 0 ) - r _ { 2 } ( 0 ) | \leq 2 r _ { \operatorname { i n i t } }$ and the choice of $\varepsilon _ { * }$ and $r _ { 0 }$ , we obtain

$$
| r _ { 1 } ( t ) - r _ { 2 } ( t ) | \leq ( 2 + \Lambda ) r _ { \operatorname* { i n i t } } + \pi \varepsilon _ { * } T < \operatorname* { m i n } \left\{ \varepsilon , \frac { r _ { - } } { 2 } \right\} , \qquad 0 \leq t < \tau .\tag{E.9}
$$

Suppose that $\tau < T ^ { \prime }$ . Then $r _ { i } ( \tau ) = r _ { - } ^ { 2 } / 6 4$ for some i, while $r _ { i } > r _ { - } ^ { 2 } / 6 4$ on $[ T _ { \alpha } , \tau )$ . By (E.9) and continuity, $r _ { 3 - i } ( \tau ) \leq r _ { - } ^ { 2 } / 6 4   +   r _ { - } / 2 ,$ , and Lemma A.5 gives $\dot { r } _ { i } ( \tau ) \geq r _ { - } / 2 - r _ { - } ^ { 2 } / 6 4 - r _ { - } / 4 > 0 ,$ , because $r _ { - } < 2$ . This contradicts $r _ { i } > r _ { i } ( \tau )$ on $[ T _ { \alpha } , \tau )$ , so $\tau = T ^ { \prime }$ . If $T _ { \mathrm { m a x } } \leq T$ , then min $\{ r _ { i } ( 0 ) , r _ { - } ^ { 2 } / 6 4 \} \leq$ $r _ { i } \leq 2 \mathrm { o n } [ 0 , T _ { \operatorname* { m a x } } )$ for $i = 1 , 2$ , so the trajectory stays in a compact subset of Ω; Lemma A.1 then extends the solution beyond $T _ { \mathrm { m a x } }$ , which is impossible. Hence $T _ { \mathrm { m a x } } > T$ and $\tau = T$ . By continuity, (E.9) also holds at $t   =   T$ , and $\| \bar { w } _ { i } ( T )   -   \bar { v } \| _ { 2 }   \leq   \varepsilon _ { * }$ . Since $\varepsilon _ { * } < \varepsilon$ and $\tau _ { \mathrm { a } }   \leq   T _ { \alpha }$ , this proves the lemma. ■

## E.3 Proofs of Lemma 4.1 and Corollary 4.2

Proof of Lemma $4 . 1$ . If the conclusion holds for some $\rho ,$ it holds with the same $t _ { 0 }$ and $r _ { * }$ for every larger $\rho ,$ so we may assume $\rho \leq 1$ . Let $T _ { \alpha } = r _ { - } / 8$ be as in Lemma E.7, and set

$$
t _ { 0 } : = T _ { \alpha } + \operatorname { l o g } \frac { 1 6 } { \rho } , \qquad \varepsilon : = \frac { \rho } { 2 0 } , \qquad r _ { * } : = \operatorname* { m i n } \{ r _ { 0 } ( \alpha , C , \eta , \varepsilon , t _ { 0 } ) , 1 \} ,
$$

where $r _ { 0 }$ is given by Lemma E.7. Then $t _ { 0 }$ depends only on α and $\rho ,$ and $r _ { * }$ only on $\alpha , C , \eta , \rho$ Suppose that $0 < r _ { \mathrm { i n i t } } \leq r _ { * }$ . By Lemma E.7, the solution exists on $[ 0 , t _ { 0 } ]$ , both weights are nonzero there, and the bounds of that lemma hold on $[ T _ { \alpha } , t _ { 0 } ]$ . Moreover, $r _ { i } ( 0 ) \leq 2 r _ { \mathrm { i n i t } } \leq 2$ , so $r _ { i } \leq 2$ on $[ 0 , t _ { 0 } ]$ by Lemma E.1.

Adding (A.15) and (A.16), and using $r _ { \pm } = 4 l ( \alpha / 2 )$ and (A.1b), we obtain

$$
\frac { \operatorname { d } } { \operatorname { d } } ( r _ { 1 } + r _ { 2 } ) + ( r _ { 1 } + r _ { 2 } ) - r _ { + } = \sum _ { i , j = 1 } ^ { 2 } \Bigl ( l ( \theta _ { i j } ) - l \Bigl ( \frac { \alpha } { 2 } \Bigr ) \Bigr ) + \Bigl ( \frac { 1 } { 2 } - l ( \gamma ) \Bigr ) ( r _ { 1 } + r _ { 2 } ) .
$$

We bound the right-hand side on $[ T _ { \alpha } , t _ { 0 } ]$ . Since $| l ^ { \prime } | \leq 1 / 2$ by (A.2) and $| \theta _ { i j } - \alpha / 2 | \leq \angle ( \bar { w } _ { i } , \bar { v } )$ by the triangle inequality for angles, (E.1) gives $| l ( \theta _ { i j } )   -   l ( \alpha / 2 ) | < \pi \varepsilon / 4$ . In the same way, $\gamma < \pi \varepsilon ,$ and hence $0 \leq \textstyle { \frac { 1 } { 2 } } - l ( \gamma ) = l ( 0 ) - l ( \gamma ) < \pi \varepsilon / 2 .$ . Since $r _ { 1 } + r _ { 2 } \leq 4$ , the right-hand side is less than 3πε in absolute value. Solving the linear equation for $r _ { 1 }   +   r _ { 2 }   -   r _ { + } \mathrm { ~ o n ~ } [ T _ { \alpha } , t _ { 0 } ]$ , and using $\left| r _ { 1 } ( T _ { \alpha } )   +   r _ { 2 } ( T _ { \alpha } )   -   r _ { + } \right| \leq 4$ , we get $| r _ { 1 } ( t _ { 0 } ) + \overset { \circ } { r _ { 2 } } ( t _ { 0 } ) - r _ { + } | \overset { \circ } { \leq } 4 e ^ { - ( t _ { 0 } - T _ { \alpha } ) } + 3 \pi \varepsilon = \overset { \circ } { \rho } / 4 + 3 \pi \varepsilon$ . Recall from Section 4 that $r _ { s } = r _ { + } / 2$ and $w _ { s } = r _ { s } \bar { v }$ . Hence $r _ { i } - r _ { s } = { \textstyle { \frac { 1 } { 2 } } } ( r _ { 1 } + r _ { 2 } - r _ { + } ) \pm { \textstyle { \frac { 1 } { 2 } } } ( r _ { 1 } - r _ { 2 } )$ , and therefore $| r _ { i } ( t _ { 0 } )   -   r _ { s } | < \rho / 8   +   3 \pi \varepsilon / 2   +   \varepsilon / 2$ Since $w _ { i } - w _ { s } = ( r _ { i } - r _ { s } ) \bar { w } _ { i } + r _ { s } ( \bar { w } _ { i } - \bar { v } )$ and $r _ { s } \leq 1$ , it follows that

$$
\| w ( t _ { 0 } ) - w _ { \operatorname { s a d d l e } } \| _ { 2 } \leq \sum _ { i = 1 } ^ { 2 } \| w _ { i } ( t _ { 0 } ) - w _ { s } \| _ { 2 } < \frac { \rho } { 4 } + ( 3 \pi + 3 ) \varepsilon < \rho .
$$

Thus $t _ { \mathrm { i n } } = t _ { 0 }$ has the required property.

Proof of Corollary $4 . { \mathcal { 2 } } .$ Let λ := min $\begin{array} { r } { . \{ 1 / 2 , ( C ^ { 2 } - 1 ) / ( C ^ { 2 } + 1 ) \}   >   0 } \end{array}$ For each $i , \; \| w _ { i } ( 0 ) \| _ { 2 } ^ { 2 } / \sigma ^ { 2 }$ has the $\chi ^ { 2 }$ distribution with d degrees of freedom, whose moment generating function is $\stackrel { \frown } { ( 1 - 2 s ) ^ { - d / 2 } }$ for $s < 1 / 2$ . Markov’s inequality applied to $\operatorname { e x p } ( s \| w _ { i } ( 0 ) \| _ { 2 } ^ { 2 } / \sigma ^ { 2 } )$ , with $s = \lambda / ( 2 ( 1 + \lambda ) )$ and with $s = - \lambda / ( 2 ( 1 - \lambda ) )$ , gives

$$
\begin{aligned} { } & { { } \mathbb { P } \bigl \{ \| w _ { i } ( 0 ) \| _ { 2 } ^ { 2 } \geq ( 1 + \lambda ) \sigma ^ { 2 } d \bigr \} \leq \operatorname { e x p } \Bigl ( - \frac { d } { 2 } \bigl ( \lambda - \operatorname { l o g } ( 1 + \lambda ) \bigr ) \Bigr ) \leq e ^ { - d \lambda ^ { 2 } / 8 } , } \\ { } & { { } \mathbb { P } \bigl \{ \| w _ { i } ( 0 ) \| _ { 2 } ^ { 2 } \leq ( 1 - \lambda ) \sigma ^ { 2 } d \bigr \} \leq \operatorname { e x p } \Bigl ( - \frac { d } { 2 } \bigl ( - \lambda - \operatorname { l o g } ( 1 - \lambda ) \bigr ) \Bigr ) \leq e ^ { - d \lambda ^ { 2 } / 4 } . } \\ \end{aligned}
$$

The last inequalities hold because, for $0 < \lambda \leq 1 / 2$

$$
\lambda - \operatorname { l o g } ( 1 + \lambda ) = \int _ { 0 } ^ { \lambda } \frac { u } { 1 + u } \mathrm { d } u \geq \frac { \lambda ^ { 2 } } { 4 } , \qquad - \lambda - \log ( 1 - \lambda ) = \int _ { 0 } ^ { \lambda } \frac { u } { 1 - u } \mathrm { d } u \geq \frac { \lambda ^ { 2 } } { 2 } .
$$

Let $\mathcal { E }$ be the event that $(1 - \lambda) \sigma^{2} d < \| w_{i}(0) \|_{2}^{2} < (1 + \lambda) \sigma^{2} d$ and $\angle ( \bar { w } _ { i } ( 0 ) , - \bar { v } ) \geq \eta$ for $i = 1 , 2$ . If the norm <u>conditio</u>n holds but the angular condition fails for some i, then $\langle w _ { i } ( 0 ) , \bar { v } \rangle < - \| w _ { i } ( 0 ) \| _ { 2 }$ cos $\eta <$ $- \sigma \sqrt { ( 1 - \lambda ) d }$ cos η. Here $\langle w _ { i } ( 0 ) , \bar { v } \rangle / \sigma$ is standard normal, and a standard normal $Z$ satisfies $\mathbb { P } \{ \vec { Z } \leq - a \} \leq e ^ { - a ^ { 2 } / 2 }$ for $a \geq 0$ . A union bound therefore gives

$$
\mathbb { P } ( \mathcal { E } ^ { c } ) \leq 4 e ^ { - d \lambda ^ { 2 } / 8 } + 2 e ^ { - ( 1 - \lambda ) d \operatorname { c o s } ^ { 2 } \eta / 2 } \leq 6 e ^ { - c d } , \qquad c : = \operatorname* { m i n } \left\{ \frac { \lambda ^ { 2 } } { 8 } , \frac { ( 1 - \lambda ) \operatorname { c o s } ^ { 2 } \eta } { 2 } \right\} .
$$

On $\mathcal { E } ,$ both initial weights are nonzero, and the choice of $\lambda$ gives

$$
\operatorname* { m a x } _ { i } \| w _ { i } ( 0 ) \| _ { 2 } \leq \sqrt { \frac { 1 + \lambda } { 1 - \lambda } } \operatorname* { m i n } _ { i } \| w _ { i } ( 0 ) \| _ { 2 } \leq C \operatorname* { m i n } _ { i } \| w _ { i } ( 0 ) \| _ { 2 } , \qquad r _ { \operatorname* { i n i t } } < \sigma \sqrt { ( 1 + \lambda ) d } \leq 2 \sigma \sqrt { d } \leq r _ { * } .
$$

Hence Lemma 4.1 applies on $\mathcal { E }$ and gives the conclusion.

## F Exclusion of saddles and global convergence

As in Theorem 3.5, we consider $\alpha = \angle ( v _ { 1 } , v _ { 2 } ) \in ( 0 , \pi / 2 ]$ We recall the set Ω of pairs $( w _ { 1 } , w _ { 2 } )$ with $w _ { 1 } , w _ { 2 } \neq 0$ and the notation $r _ { i } = \| w _ { i } \| _ { 2 }$ from Appendix D. For $w ( 0 ) \in \Omega$ , we write $[ 0 , T _ { \mathrm { m a x } } )$ for the maximal interval on which the gradient-flow solution exists in Ω; it is well defined by Lemma $\mathrm { A } . 1$ We use the coordinates $z _ { i , j }$ of Section 4.2.2 with respect to the orthonormal basis $\{ \bar { v } , v _ { \Delta } , u _ { 3 } , \ldots , u _ { d } \}$

Since the teachers are unit vectors at angle $\alpha , ( 2 . 4 )$ gives $v _ { 1 } = \cos ( \alpha / 2 )   \bar { v } + \sin ( \alpha / 2 )   v _ { \Delta }$ and $v _ { 2 } = \cos ( \alpha / 2 )   \bar { v } - \sin ( \alpha / 2 )   v _ { \Delta }$ . Hence

$$
\operatorname { c o s } \theta _ { i 1 } - \operatorname { c o s } \theta _ { i 2 } = \langle \bar { w } _ { i } , v _ { 1 } - v _ { 2 } \rangle = \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { r _ { i } } \thinspace z _ { i , 2 } , \qquad i = 1 , 2 .\tag{F.1}
$$

Since arccos is strictly decreasing, $\theta _ { i 2 } - \theta _ { i 1 }$ has the sign of $z _ { i , 2 }$ and vanishes with it. Taking inner products of (A.11) and (A.12) with $\bar { v } , \; v _ { \Delta }$ and $u _ { j }$ , and noting that the terms in $\bar { w } _ { i }$ and $w _ { i }$ there combine to $a _ { i } w _ { i } / ( 2 \pi r _ { i } )$ , with $a _ { i }$ as in Lemma 3.3, we obtain, on Ω,

$$
\dot { z } _ { 1 , 1 } = \frac { 1 } { 2 \pi } \left[ ( 2 \pi - \theta _ { 1 1 } - \theta _ { 1 2 } ) \operatorname { c o s } \frac { \alpha } { 2 } + \frac { a _ { 1 } } { r _ { 1 } } z _ { 1 , 1 } - ( \pi - \gamma ) z _ { 2 , 1 } \right] ,
$$

$$
\dot { z } _ { 2 , 1 } = \frac { 1 } { 2 \pi } \left[ ( 2 \pi - \theta _ { 2 1 } - \theta _ { 2 2 } ) \operatorname { c o s } \frac { \alpha } { 2 } + \frac { a _ { 2 } } { r _ { 2 } } z _ { 2 , 1 } - ( \pi - \gamma ) z _ { 1 , 1 } \right] ,
$$

$$
\dot { z } _ { 1 , 2 } = \frac { 1 } { 2 \pi } \left[ ( \theta _ { 1 2 } - \theta _ { 1 1 } ) \operatorname { s i n } \frac { \alpha } { 2 } + \frac { a _ { 1 } } { r _ { 1 } } z _ { 1 , 2 } - ( \pi - \gamma ) z _ { 2 , 2 } \right] ,
$$

$$
\dot { z } _ { 2 , 2 } = \frac { 1 } { 2 \pi } \left[ ( \theta _ { 2 2 } - \theta _ { 2 1 } ) \operatorname { s i n } \frac { \alpha } { 2 } + \frac { a _ { 2 } } { r _ { 2 } } z _ { 2 , 2 } - ( \pi - \gamma ) z _ { 1 , 2 } \right] ,\tag{F.2}
$$

$$
\dot { z } _ { 1 , j } = \frac { 1 } { 2 \pi } \left[ \frac { a _ { 1 } } { r _ { 1 } } z _ { 1 , j } - ( \pi - \gamma ) z _ { 2 , j } \right] , \qquad 3 \leq j \leq d ,
$$

$$
\dot { z } _ { 2 , j } = \frac { 1 } { 2 \pi } \left[ \frac { a _ { 2 } } { r _ { 2 } } z _ { 2 , j } - ( \pi - \gamma ) z _ { 1 , j } \right] , \qquad 3 \leq j \leq d .
$$

By (F.1), the first term in the equation for $z _ { i , 2 }$ , which comes from the teachers, vanishes together with $z _ { i , 2 }$ . At a zero of one planar splitting coordinate, the sign of its derivative is therefore determined by the planar splitting coordinate of the other student.

Lemma F.1 (Signs of the planar splitting coordinates). Let $w ( 0 ) \in \Omega$ with $z _ { 1 , 2 } ( 0 ) z _ { 2 , 2 } ( 0 ) < 0$ . Then $z _ { 1 , 2 } ( t ) z _ { 2 , 2 } ( t ) < 0 \; \mathit { f o r } \; 0 \leq t < T _ { \operatorname* { m a x } }$

Proof of Lemma F.1. Exchanging the two students if necessary, we may assume that $z _ { 1 , 2 } ( 0 ) > 0 >$ $z _ { 2 , 2 } ( 0 )$ . By (F.1), the right-hand sides of the third and fourth lines of (F.2) vanish on the subspace where $z _ { 1 , 2 } = z _ { 2 , 2 } = 0$ , so the vector field of the flow is tangent to this subspace. The field is locally Lipschitz on Ω by Lemma $\mathrm { A } . 1$ , and uniqueness of solutions in both time directions shows that a trajectory that meets the subspace lies in it at all times. Since $z _ { 1 , 2 } ( 0 ) \neq 0$ , the trajectory never meets it.

Suppose now that $z _ { 1 , 2 } ( t ) z _ { 2 , 2 } ( t ) \: = \: 0$ for some $t   <   T _ { \mathrm { m a x } }$ , and let $t _ { 1 }$ be the first such time. By the previous paragraph, only one of the two coordinates vanishes at $t _ { 1 }$ . We treat the case $z _ { 1 , 2 } ( t _ { 1 } ) = 0 > z _ { 2 , 2 } ( t _ { 1 } )$ ; the other is symmetric. Then $\gamma ( t _ { 1 } ) < \pi$ , since otherwise $w _ { 2 } ( t _ { 1 } )$ would be a negative multiple of $w _ { 1 } ( t _ { 1 } )$ and $z _ { 2 , 2 } ( t _ { 1 } )$ would vanish as well. As $\theta _ { 1 1 } = \theta _ { 1 2 }$ at $t _ { 1 }$ , the third line of (F.2) gives $\dot { z } _ { 1 , 2 } ( t _ { 1 } ) = - ( \pi - \gamma ( t _ { 1 } ) ) z _ { 2 , 2 } ( t _ { 1 } ) / ( 2 \pi ) > 0$ . This is impossible: $z _ { 1 , 2 }$ is positive on $[ 0 , t _ { 1 } )$ and vanishes at t1, so $\dot { z } _ { 1 , 2 } ( t _ { 1 } ) \leq 0$ ■

Under the hypothesis of Lemma $\mathrm { F . 1 , } z _ { 1 , 2 }$ and $z _ { 2 , 2 }$ keep opposite signs, and $\theta _ { i 2 } - \theta _ { i 1 }$ has the sign of $z _ { i , 2 }$ . The third and fourth lines of (F.2) then give, for $0 \leq t < T _ { \operatorname* { m a x } }$

$$
\frac { \operatorname { d } } { \operatorname { d }  t } | z _ { i , 2 } | = \frac { 1 } { 2 \pi } \left[ | \theta _ { i 2 } - \theta _ { i 1 } | \operatorname { s i n } \frac { \alpha } { 2 } + \frac { a _ { i } } { r _ { i } } | z _ { i , 2 } | + ( \pi - \gamma ) | z _ { 3 - i , 2 } | \right] , \qquad i = 1 , 2 .\tag{F.3}
$$

The equations for the out-of-plane coordinates in (F.2) involve the same factors $a _ { i } / r _ { i }$ and $\pi - \gamma$ as (F.3), but no term coming from the teachers.

Lemma F.2 (Comparison of out-of-plane and planar coordinates). Let $w ( 0 )$ satisfy Assumption $4 . 5 .$ Then $| z _ { i , j } ( t ) | \leq C _ { \perp } | z _ { i , 2 } ( t ) |$ and $| z _ { 1 , j } ( t ) - z _ { 2 , j } ( t ) | \leq C _ { \perp } | z _ { 1 , 2 } ( t ) - z _ { 2 , 2 } ( t ) | \; \mathit { f o r } \; 0 \leq t < T _ { \operatorname* { m a x } } , \: i \in \{ 1 , 2 \}$ and $3 \leq j \leq d$

Proof of Lemma F.2. By Lemma F.1, (F.3) holds on $[ 0 , T _ { \mathrm { m a x } } )$ . Fix j with $3 \leq j \leq d .$ . For $i = 1 , 2$ we set $p _ { i } ^ { \pm } : = C _ { \perp } | z _ { i , 2 } | \mp z _ { i , j }$ . The first claim says that all four functions $p _ { i } ^ { \pm }$ are nonnegative, and by Assumption 4.5 this holds at $t = 0$ . By (F.3) and the last two lines of (F.2),

$$
\dot { p } _ { i } ^ { \pm } = \frac { 1 } { 2 \pi } \left[ C _ { \perp } | \theta _ { i 2 } - \theta _ { i 1 } | \operatorname { s i n } \frac { \alpha } { 2 } + \frac { a _ { i } } { r _ { i } } p _ { i } ^ { \pm } + ( \pi - \gamma ) p _ { 3 - i } ^ { \mp } \right] .
$$

By Lemma F.1 and $( \mathrm { F . 1 } ) ,   \theta _ { i 2 } \neq \theta _ { i 1 }$ . Hence, if all four functions are nonnegative and one of them vanishes, its derivative is positive. Let $t _ { 2 }$ be the supremum of the times $t < T _ { \mathrm { m a x } }$ such that all four functions are nonnegative on [0, t], and suppose that $t _ { 2 } < T _ { \mathrm { m a x } }$ . Then one of them is negative at times arbitrarily close to $t _ { 2 }$ from above. By continuity, it vanishes at $t _ { 2 }$ while the others are nonnegative there, so its derivative at $t _ { 2 }$ is positive and it is positive just after $t _ { 2 }$ , which is a contradiction. This proves the first claim. Since $z _ { 1 , 2 }$ and $z _ { 2 , 2 }$ have opposite signs, $| z _ { 1 , 2 } | + | z _ { 2 , 2 } | = | z _ { 1 , 2 } - z _ { 2 , 2 } |$ , and the second claim follows from $| z _ { 1 , j } - z _ { 2 , j } | \leq | z _ { 1 , j } | + | z _ { 2 , j } |$ ■

Proof of Theorem $4 . { \mathcal { O } } .$ The first claim is the second estimate of Lemma F.2. If $d = 2$ , the family $\mathcal { S } _ { \perp }$ is empty by Theorem 3.5, so we may assume that $d \geq 3 .$ . As in Proposition 3.7, we write $\begin{array} { r } { w _ { i } ^ { \perp } = \sum _ { j = 3 } ^ { d } z _ { i , j } u _ { j } } \end{array}$ for the component of $w _ { i }$ orthogonal to the teacher plane. Since $u _ { 3 } , \ldots , u _ { d }$ are orthonormal, Lemma F.2 gives

$$
\| w _ { 1 } ^ { \perp } ( t ) - w _ { 2 } ^ { \perp } ( t ) \| _ { 2 } \leq C _ { \perp } \sqrt { d - 2 } \left| z _ { 1 , 2 } ( t ) - z _ { 2 , 2 } ( t ) \right| .\tag{F.4}
$$

Let $\widehat { w } \in \mathcal { S } _ { \perp }$ . By (3.10), $\widehat { w } _ { 1 }$ and $\widehat { w } _ { 2 }$ are orthogonal to $v _ { \Delta }$ , and $\| \widehat { w } _ { 1 } ^ { \perp } - \widehat { w } _ { 2 } ^ { \perp } \| _ { 2 } = 2 r _ { \alpha } ( \kappa _ { \alpha } )$ sin $\kappa _ { \alpha } > 0$ By the Cauchy–Schwarz inequality,

$$
\begin{aligned} { | z _ { 1 , 2 } ( t ) - z _ { 2 , 2 } ( t ) | } & { { } = \big | \big \langle ( w _ { 1 } ( t ) - \widehat { w } _ { 1 } ) - ( w _ { 2 } ( t ) - \widehat { w } _ { 2 } ) , v _ { \Delta } \big \rangle \big | } \\ { } & { { } \leq \| w _ { 1 } ( t ) - \widehat { w } _ { 1 } \| _ { 2 } + \| w _ { 2 } ( t ) - \widehat { w } _ { 2 } \| _ { 2 } \leq \sqrt { 2 } \left\| w ( t ) - \widehat { w } \right\| _ { 2 } , } \\ \end{aligned}
$$

and since orthogonal projection does not increase norms, the same bound holds with $w _ { i } ( t ) - \widehat { w } _ { i }$ replaced by $w _ { i } ^ { \perp } ( t ) - \widehat { w } _ { i } ^ { \perp }$ . The triangle inequality and (F.4) now give

$$
2 r _ { \alpha } ( \kappa _ { \alpha } ) \operatorname { s i n } \kappa _ { \alpha } \leq \| w _ { 1 } ^ { \perp } ( t ) - w _ { 2 } ^ { \perp } ( t ) \| _ { 2 } + \sqrt { 2 } \left\| w ( t ) - \widehat { w } \right\| _ { 2 } \leq \sqrt { 2 } \big ( 1 + C _ { \perp } \sqrt { d - 2 } \big ) \| w ( t ) - \widehat { w } \| _ { 2 } .
$$

Hence the theorem holds with $c = \sqrt { 2 }   r _ { \alpha } ( \kappa _ { \alpha } )$ sin $\kappa _ { \alpha } / ( 1 + C _ { \perp } \sqrt { d - 2 } )$

Every in-plane saddle in (3.9) has zero planar splitting coordinates, while near each of them (F.3) makes at least one of these coordinates grow.

Lemma F.3 (Avoidance of in-plane saddles). Let $w ( 0 ) \in \Omega$ with $z _ { 1 , 2 } ( 0 ) z _ { 2 , 2 } ( 0 ) < 0$ and $T _ { \mathrm { m a x } } = \infty$ Then $w ( t )$ does not converge to an in-plane saddle in (3.9).

Proof of Lemma F.3. Suppose that $w ( t )$ converges to such a saddle $w _ { \infty }$ . Both components of $w _ { \infty }$ are multiples of ${ \bar { v } } ,$ so $z _ { 1 , 2 } ( t )$ and $z _ { 2 , 2 } ( t )$ tend to zero. By Lemma F.1, (F.3) holds for all $t \geq 0$

First suppose that $w _ { \infty }$ has one of the first two forms in (3.9), that is, $w _ { \infty }   =   ( s _ { 1 } \bar { v } , s _ { 2 } \bar { v } )$ or $w _ { \infty } = \left( - s _ { 1 } \bar { v } , - s _ { 2 } \bar { v } \right)$ with $s _ { 1 } , s _ { 2 } > 0$ . At $w _ { \infty }$ , we have $\gamma = 0$ and sin $\theta _ { i j } = \sin ( \alpha / 2 )$ for all $i , j ,$ so $a _ { i } / r _ { i } + \pi - \gamma = 2 \sin ( \alpha / 2 ) / s _ { i }$ . By continuity, $a _ { i } / r _ { i } + \pi - \gamma \geq \operatorname { s i n } ( \alpha / 2 ) / s _ { i }$ for all sufficiently large t. Adding the two equations in (F.3) and dropping the nonnegative terms that contain $| \theta _ { i 2 } - \theta _ { i 1 } |$ , we obtain, for such t,

$$
\frac { \operatorname { d } } { \operatorname { d }  t } \bigl ( | z _ { 1 , 2 } | + | z _ { 2 , 2 } | \bigr ) \geq \frac { 1 } { 2 \pi } \sum _ { i = 1 } ^ { 2 } \left( \frac { a _ { i } } { r _ { i } } + \pi - \gamma \right) | z _ { i , 2 } | \geq \frac { \operatorname { s i n } ( \alpha / 2 ) } { 2 \pi \operatorname* { m a x } \{ s _ { 1 } , s _ { 2 } \} } \bigl ( | z _ { 1 , 2 } | + | z _ { 2 , 2 } | \bigr ) .
$$

Thus $| z _ { 1 , 2 } | + | z _ { 2 , 2 } |$ grows exponentially for large $t ,$ contradicting its convergence to zero.

Otherwise, $w _ { \infty }$ has the third form in (3.9). Let i be the index of the student whose limit is $- r _ { - } \bar { v }$ At $w _ { \infty }$ , we have $\gamma   =   \pi$ and sin $\theta _ { i 1 } =$ sin $\theta _ { i 2 }   =   \sin ( \alpha / 2 )$ , so $a _ { i } ( w _ { \infty } )   =   2 \sin ( \alpha / 2 )   -   \pi r _ { - } ,$ which is positive because $r _ { - } < ( 2 / \pi )$ sin $( \alpha / 2 )$ by (3.5). By continuity, $a _ { i } / r _ { i } \geq a _ { i } ( w _ { \infty } ) / ( 2 r _ { - } )$ for all sufficiently large $t ,$ and (F.3) gives $\textstyle \frac { \operatorname { d } } { \operatorname { d } t } | z _ { i , 2 } | \geq a _ { i } ( w _ { \infty } ) | z _ { i , 2 } | / ( 4 \pi r _ { - } )$ . Again $| z _ { i , 2 } |$ grows exponentially, contradicting its convergence to zero. ■

The conclusion of the next corollary is contained in Theorem 4.3. What is new is the proof, in which Theorem 4.6 and Lemma F.3 take the place of the stable-manifold argument of Proposition D.14.

Corollary F.4 (Global convergence under Assumption 4.5). For Lebesgue-almost every initialization satisfying Assumption $4 . 5 ,$ the solution exists for all $t \geq 0$ , both student weights remain nonzero, and $w ( t )$ converges to $( v _ { 1 } , v _ { 2 } )$ or $( v _ { 2 } , v _ { 1 } )$

Proof of Corollary F.4. As in the proof of Theorem 4.3, outside the null set of Proposition D.11 we have $T _ { \mathrm { m a x } } = \infty$ , and by Proposition D.12 the solution converges to some $w _ { \infty }$ . Outside the null set of Proposition $D.13, $w _ { \infty } \in \Omega$$ , and then $\nabla L ( w _ { \infty } ) = 0$ . Letting $t \rightarrow \infty$ in Theorem 4.6 shows that $w _ { \infty } \notin \mathcal { S } _ { \perp }$ , and Lemma F.3 shows that $w _ { \infty }$ is not an in-plane saddle. By Theorem 3.5, $w _ { \infty }$ is $( v _ { 1 } , v _ { 2 } )$ or $( v _ { 2 } , v _ { 1 } )$ ■

## G Approach to the bisector saddle under structured initialization

We prove Theorem 4.8 in this appendix and the next. Here we follow the trajectory from the initialization until it comes close to the bisector saddle; Appendix H.2 studies the escape from the saddle and completes the proof.

## G.1 Coordinates and estimates near the bisector

As in Theorem 4.8, we consider $\alpha   \in   ( 0 , \pi / 2 ]$ We use the set $\Omega ,$ the norms $r _ { i } \: = \: \| w _ { i } \| _ { 2 }$ , the maximal time $T _ { \mathrm { m a x } }$ and the coordinates $z _ { i , j }$ as in Appendix F, and, as in Proposition 3.7, we write $\begin{array} { r } { w _ { i } ^ { \perp } = \sum _ { j = 3 } ^ { d } z _ { i , j } u _ { j } } \end{array}$ for the component of $w _ { i }$ orthogonal to the teacher plane. We describe the pair $( w _ { 1 } , w _ { 2 } )$ by

$$
\begin{aligned} { R } & { { } : = \frac { z _ { 1 , 1 } + z _ { 2 , 1 } } { 2 } , } & { \delta } & { { } : = \frac { z _ { 1 , 1 } - z _ { 2 , 1 } } { 2 } , } & { a } & { { } : = z _ { 1 , 2 } - z _ { 2 , 2 } , } \\ { Y } & { { } : = \big ( \| w _ { 1 } ^ { \perp } \| _ { 2 } ^ { 2 } + \| w _ { 2 } ^ { \perp } \| _ { 2 } ^ { 2 } \big ) ^ { 1 / 2 } , } & { N _ { \perp } } & { { } : = \big ( z _ { 1 , 2 } ^ { 2 } + z _ { 2 , 2 } ^ { 2 } + Y ^ { 2 } \big ) ^ { 1 / 2 } . } \\ \end{aligned}\tag{G.1}
$$

Here R and $\delta$ are the mean and half the difference of the two bisector coordinates, $| a | = | \langle w _ { 1 }   -   w _ { 2 } , v _ { \Delta } \rangle |$ is the planar splitting amplitude, and Y is the norm of the out-of-plane part of $( w _ { 1 } , w _ { 2 } )$ . Since $\begin{array} { r } { N _ { \perp } ^ { 2 } = \sum _ { i = 1 } ^ { 2 } \sum _ { j = 2 } ^ { d } z _ { i , j } ^ { 2 } } \end{array}$ , the time $T _ { \varepsilon }$ defined before Theorem 4.8 is the first time at which $N _ { \perp }$ reaches ε.

If $z _ { 1 , 2 } ( 0 ) > 0 > z _ { 2 , 2 } ( 0 )$ , then Lemma F.1 gives

$$
z _ { 1 , 2 } ( t ) > 0 > z _ { 2 , 2 } ( t ) , \qquad a ( t ) = | z _ { 1 , 2 } ( t ) | + | z _ { 2 , 2 } ( t ) | > 0 , \qquad 0 \leq t < T _ { \operatorname* { m a x } } .\tag{G.2}
$$

In this case $a ( 0 ) = a _ { \mathrm { i n i t } }$ by (2.5), and, since $a = | z _ { 1 , 2 } | + | z _ { 2 , 2 } |$ , we have $| z _ { i , 2 } | \leq a ,   \| w _ { i } ^ { \perp } \| _ { 2 } \leq Y$ and $N _ { \perp } \leq a + Y$

We recall the rate $\mu _ { \alpha } = 2 \sin ( \alpha / 2 ) / ( \pi r _ { s } )$ defined before Theorem 4.8. By (3.5) and $r _ { s } = r _ { + } / 2$ we have $\pi r _ { s } = ( \pi - \alpha / 2 )$ cos $( \alpha / 2 ) + \sin ( \alpha / 2 )$ . Hence $\mu _ { \alpha } < 1$ is equivalent to tan $( \alpha / 2 ) < \pi - \alpha / 2$ which holds because $\tan ( \alpha / 2 ) \leq 1 < 3 \pi / 4 \leq \pi - \alpha / 2$ for $\alpha \leq \pi / 2$ . Thus

$$
0 < \mu _ { \alpha } < 1 .\tag{G.3}
$$

Three identities follow from (F.2). First, by the definition of $a _ { i }$ in Lemma 3.3,

$$
\frac { a _ { i } } { r _ { i } } \thinspace z _ { i , 1 } = ( \operatorname { s i n } \theta _ { i 1 } + \operatorname { s i n } \theta _ { i 2 } ) \frac { z _ { i , 1 } } { r _ { i } } - \pi z _ { i , 1 } - \operatorname { s i n } \gamma \thinspace \frac { r _ { 3 - i } } { r _ { i } } \thinspace z _ { i , 1 } .
$$

We substitute this into the first two lines of (F.2) and use $( 2 \pi - \alpha ) \cos ( \alpha / 2 ) + 2 \sin ( \alpha / 2 ) = 2 \pi r _ { s }$ which is (3.5). Since $z _ { 1 , 1 } + z _ { 2 , 1 } = 2 R$ , we obtain, for $i = 1 , 2$

$$
\begin{aligned} { 2 \pi \big ( \dot { z } _ { i , 1 } - ( r _ { s } - R ) \big ) } & { { } = ( \alpha - \theta _ { i 1 } - \theta _ { i 2 } ) \operatorname { c o s } \frac { \alpha } { 2 } + \Big ( ( \operatorname { s i n } \theta _ { i 1 } + \operatorname { s i n } \theta _ { i 2 } ) \frac { z _ { i , 1 } } { r _ { i } } - 2 \operatorname { s i n } \frac { \alpha } { 2 } \Big ) } \\ { } & { { } \quad + \gamma z _ { 3 - i , 1 } - \operatorname { s i n } \gamma \frac { r _ { 3 - i } } { r _ { i } } z _ { i , 1 } . } \\ \end{aligned}\tag{G.4}
$$

Second, at each time at which $z _ { 1 , 2 } > 0 > z _ { 2 , 2 }$ , the two equations (F.3) hold, and their sum gives

$$
2 \pi \dot { a } = \sum _ { i = 1 } ^ { 2 } \Bigl [ | \theta _ { i 2 } - \theta _ { i 1 } | \operatorname { s i n } \frac { \alpha } { 2 } + \Bigl ( \frac { a _ { i } } { r _ { i } } + \pi - \gamma \Bigr ) | z _ { i , 2 } | \Bigr ] .\tag{G.5}
$$

Third, the last two lines of (F.2) read $2 \pi \dot { w } _ { 1 } ^ { \perp } = ( a _ { 1 } / r _ { 1 } ) w _ { 1 } ^ { \perp } - ( \pi - \gamma ) w _ { 2 } ^ { \perp }$ and $2 \pi \dot { w } _ { 2 } ^ { \perp } = ( a _ { 2 } / r _ { 2 } ) w _ { 2 } ^ { \perp } -$ $( \pi - \gamma ) w _ { 1 } ^ { \perp }$ . They give

$$
\begin{aligned} { \pi \frac { \operatorname { d } } { \operatorname { d } } Y ^ { 2 } } & { { } = \frac { a _ { 1 } } { r _ { 1 } } \| w _ { 1 } ^ { \perp } \| _ { 2 } ^ { 2 } + \frac { a _ { 2 } } { r _ { 2 } } \| w _ { 2 } ^ { \perp } \| _ { 2 } ^ { 2 } - 2 ( \pi - \gamma ) \langle w _ { 1 } ^ { \perp } , w _ { 2 } ^ { \perp } \rangle } \\ { } & { { } \leq \Bigl ( \operatorname* { m a x } _ { i = 1 , 2 } \frac { a _ { i } } { r _ { i } } + \pi - \gamma \Bigr ) Y ^ { 2 } ; } \\ \end{aligned}\tag{G.6}
$$

the inequality in the second line follows from $0 \leq \pi - \gamma \leq \pi$ and $- 2 \langle w _ { 1 } ^ { \perp } , w _ { 2 } ^ { \perp } \rangle \leq Y ^ { 2 }$ . The equations for $w _ { 1 } ^ { \perp }$ and $w _ { 2 } ^ { \perp }$ are linear with scalar coefficients, so $w _ { 1 } ^ { \perp } ( t )$ and $w _ { 2 } ^ { \perp } ( t )$ remain in span $\{ w _ { 1 } ^ { \perp } ( 0 ) , w _ { 2 } ^ { \perp } ( 0 ) \}$ In particular, $Y \equiv 0   if   Y(0) = 0$ . The estimates below involve the out-of-plane components only through Y and the norms $\| w _ { i } ^ { \perp } \| _ { 2 }$ , which is why their constants do not depend on d.

The bisector makes the angle $\alpha / 2$ α/2 with both teachers, so a student with $z _ { i , 1 } > 0$ that is close to the bisector axis Rv¯ has both teacher angles close to $\alpha / 2$ . We write $\rho _ { i } : = ( z _ { i , 2 } ^ { 2 ^ { ' } } + \| w _ { i } ^ { \perp } \| _ { 2 } ^ { 2 } ) ^ { 1 / 2 }$ for the distance of $w _ { i }$ from Rv¯. The next lemma quantifies this in terms of the ratio $\rho _ { i } / z _ { i , 1 }$

Lemma G.1 (Angles near the bisector). Fix $\alpha   \in   ( 0 , \pi / 2 ]$ and set $C _ { \mathrm { a n g l e } }   : =   6 / \sin ^ { 5 } ( 3 \alpha / 8 )$ . Let $d \geq 2$ and $i   \in   \{ 1 , 2 \}$ , and suppose that $z _ { i , 1 } \: > \: 0$ and $\rho _ { i }   \leq   ( \alpha / 8 )   z _ { i , 1 }$ , with $\rho _ { i }$ as above. Then $\angle ( \bar { w } _ { i } , \bar { v } ) \leq \rho _ { i } / z _ { i , 1 } , \: \theta _ { i 1 } , \theta _ { i 2 } \in [ 3 \alpha / 8 , 5 \alpha / 8 ] , \: 0 \leq r _ { i } - z _ { i , 1 } \leq \rho _ { i } ^ { 2 } / ( 2 z _ { i , 1 } )$ , and

$$
\left| \theta _ { i 2 } - \theta _ { i 1 } - \frac { 2 z _ { i , 2 } } { z _ { i , 1 } } \right| \leq C _ { \mathrm { a n g l e } } \frac { \left| z _ { i , 2 } \right| \rho _ { i } ^ { 2 } } { z _ { i , 1 } ^ { 3 } } ,\tag{G.7}
$$

$$
| \theta _ { i 1 } + \theta _ { i 2 } - \alpha | + \Big | ( \operatorname { s i n } \theta _ { i 1 } + \operatorname { s i n } \theta _ { i 2 } ) \frac { z _ { i , 1 } } { r _ { i } } - 2 \operatorname { s i n } \frac { \alpha } { 2 } \Big | \leq C _ { \operatorname { a n g l e } } \frac { \rho _ { i } ^ { 2 } } { z _ { i , 1 } ^ { 2 } } .
$$

(G.8)

Proof of Lemma G.1. Since $z _ { i , 1 } > 0$ , the angle $\angle ( \bar { w } _ { i } , \bar { v } )$ is acute. Its tangent is $\rho _ { i } / z _ { i , 1 }$ , which is at most $\alpha / 8$ . As arctan $y \leq y$ for $y \geq 0$ , this gives the first claim. Since $\angle ( \bar { v } , v _ { 1 } ) = \angle ( \bar { v } , v _ { 2 } ) = \alpha / 2$ , the triangle inequality for angles gives $| \theta _ { i j } - \alpha / 2 | \leq \angle ( \bar { w } _ { i } , \bar { v } ) \leq \alpha / 8$ , which is the second claim. Since $r _ { i } \geq z _ { i , 1 }$ , the identity $r _ { i } - z _ { i , 1 } = \rho _ { i } ^ { 2 } / ( r _ { i } + z _ { i , 1 } )$ gives the third claim and

$$
0 \leq 1 - \frac { z _ { i , 1 } } { r _ { i } } \leq \frac { \rho _ { i } ^ { 2 } } { 2 z _ { i , 1 } ^ { 2 } } .
$$

As recalled at the start of Appendix $\mathrm { F } ,   v _ { 1 } = \cos ( \alpha / 2 )   \bar { v } + \sin ( \alpha / 2 )   v _ { \Delta }$ and $v _ { 2 } = \cos ( \alpha / 2 )   \bar { v } -$ sin $\left. \left. \left( \alpha / 2 \right) v _ { \Delta } \right. \right.$ . Hence cos $\theta _ { i 1 } = m _ { i } + \Delta _ { i }$ and cos $\theta _ { i 2 } = m _ { i } - \Delta _ { i }$ , where

$$
m _ { i } : = \operatorname { c o s } \frac { \alpha } { 2 }   \frac { z _ { i , 1 } } { r _ { i } } , \qquad \Delta _ { i } : = \operatorname { s i n } \frac { \alpha } { 2 }   \frac { z _ { i , 2 } } { r _ { i } } .
$$

By the second claim, the numbers $m _ { i } \pm \Delta _ { i }$ , their midpoint $m _ { i }$ , and $\cos ( \alpha / 2 )$ all lie in the interval $[ \cos ( 5 \alpha / 8 ) , \cos ( 3 \alpha / 8 ) ] \subset ( 0 , 1 )$ . For y in this interval, $1 - y ^ { 2 } \geq \sin ^ { 2 } ( 3 \alpha / 8 )$ , and therefore

$$
| \operatorname { a r c c o s } ^ { \prime } ( y ) | = \frac { 1 } { ( 1 - y ^ { 2 } ) ^ { 1 / 2 } } \leq \frac { 1 } { \operatorname { s i n } ( 3 \alpha / 8 ) } , \qquad | \operatorname { a r c c o s } ^ { \prime \prime } ( y ) | = \frac { y } { ( 1 - y ^ { 2 } ) ^ { 3 / 2 } } \leq \frac { 1 } { \operatorname { s i n } ^ { 3 } ( 3 \alpha / 8 ) } ,
$$

and $| \operatorname { a r c c o s } ^ { \prime \prime \prime } ( y ) | = ( 1 + 2 y ^ { 2 } ) ( 1 - y ^ { 2 } ) ^ { - 5 / 2 } \leq 3 / \sin ^ { 5 } ( 3 \alpha / 8 )$ . We also note that $| \Delta _ { i } | \leq | z _ { i , 2 } | / z _ { i , 1 }$ , since $r _ { i } \geq z _ { i , 1 }$

For the difference, $\begin{array} { r } { \theta _ { i 2 } - \theta _ { i 1 } = \operatorname { a r c c o s } ( m _ { i } - \Delta _ { i } ) - \operatorname { a r c c o s } ( m _ { i } + \Delta _ { i } ) = \int _ { m _ { i } - \Delta _ { i } } ^ { m _ { i } + \Delta _ { i } } ( - \operatorname { a r c c o s } ^ { \prime } ( y ) ) \mathrm { d } y } \end{array}$ . The error of the midpoint rule on an interval of length $2 | \Delta _ { i } |$ is at most $( 2 | \Delta _ { i } | ) ^ { 3 } / 2 4$ times the maximum of the second derivative of the integrand, so

$$
\big | \theta _ { i 2 } - \theta _ { i 1 } + 2 \Delta _ { i } \operatorname { a r c c o s } ^ { \prime } ( m _ { i } ) \big | \leq \frac { | \Delta _ { i } | ^ { 3 } } { \operatorname { s i n } ^ { 5 } ( 3 \alpha / 8 ) } \leq \frac { | z _ { i , 2 } | ^ { 3 } } { z _ { i , 1 } ^ { 3 } \operatorname { s i n } ^ { 5 } ( 3 \alpha / 8 ) } .
$$

Since $r _ { i } ^ { 2 } ( 1 - m _ { i } ^ { 2 } ) = z _ { i , 1 } ^ { 2 } \sin ^ { 2 } ( \alpha / 2 ) + \rho _ { i } ^ { 2 }$ , we have

$$
- 2 \Delta _ { i } \operatorname { a r c c o s } ^ { \prime } ( m _ { i } ) = \frac { 2 z _ { i , 2 } } { z _ { i , 1 } } \Big ( 1 + \frac { \rho _ { i } ^ { 2 } } { z _ { i , 1 } ^ { 2 } \operatorname { s i n } ^ { 2 } ( \alpha / 2 ) } \Big ) ^ { - 1 / 2 } .
$$

$\mathrm { A s } 0 \leq 1 - ( 1 + y ) ^ { - 1 / 2 } \leq y / 2$ for $y \geq 0$ and sin $\mathfrak { i } ( \alpha / 2 ) \geq \sin ( 3 \alpha / 8 )$ , it follows that

$$
\Big | \theta _ { i 2 } - \theta _ { i 1 } - \frac { 2 z _ { i , 2 } } { z _ { i , 1 } } \Big | \leq \Big ( \frac { 1 } { \operatorname { s i n } ^ { 2 } ( 3 \alpha / 8 ) } + \frac { 1 } { \operatorname { s i n } ^ { 5 } ( 3 \alpha / 8 ) } \Big ) \frac { \left| z _ { i , 2 } \right| \rho _ { i } ^ { 2 } } { z _ { i , 1 } ^ { 3 } } ,
$$

which implies (G.7).

For the sum, Taylor’s formula with the Lagrange remainder gives

$$
\bigl | \operatorname { a r c c o s } ( m _ { i } + \Delta _ { i } ) + \operatorname { a r c c o s } ( m _ { i } - \Delta _ { i } ) - 2 \operatorname { a r c c o s } m _ { i } \bigr | \leq \frac { \Delta _ { i } ^ { 2 } } { \operatorname { s i n } ^ { 3 } ( 3 \alpha / 8 ) } \leq \frac { z _ { i , 2 } ^ { 2 } } { z _ { i , 1 } ^ { 2 } \operatorname { s i n } ^ { 3 } ( 3 \alpha / 8 ) } .
$$

Moreover, $0 \leq \operatorname { c o s } ( \alpha / 2 ) - m _ { i } \leq 1 - z _ { i , 1 } / r _ { i } ,$ so the mean value theorem gives

$$
| 2 \operatorname { a r c c o s } m _ { i } - \alpha | = 2 \Bigl | \operatorname { a r c c o s } m _ { i } - \operatorname { a r c c o s } \operatorname { c o s } \frac { \alpha } { 2 } \Bigr | \leq \frac { 2 ( 1 - z _ { i , 1 } / r _ { i } ) } { \operatorname { s i n } ( 3 \alpha / 8 ) } \leq \frac { \rho _ { i } ^ { 2 } } { z _ { i , 1 } ^ { 2 } \operatorname { s i n } ( 3 \alpha / 8 ) } .
$$

Together, the last two bounds give $| \theta _ { i 1 } + \theta _ { i 2 } - \alpha | \leq 2 \rho _ { i } ^ { 2 } / ( z _ { i , 1 } ^ { 2 } \sin ^ { 3 } ( 3 \alpha / 8 ) )$

Finally, sin $\theta _ { i 1 } +$ sin $\theta _ { i 2 } = 2 \operatorname { s i n } \bigl ( ( \theta _ { i 1 } + \theta _ { i 2 } ) / 2 \bigr ) \operatorname { c o s } \bigl ( ( \theta _ { i 2 } - \theta _ { i 1 } ) / 2 \bigr )$ . Since the sine is 1-Lipschitz and $0 \leq 1 - \cos y \leq y ^ { 2 } / 2$ ,

$$
| \operatorname { s i n } \theta _ { i 1 } + \operatorname { s i n } \theta _ { i 2 } - 2 \operatorname { s i n } ( \alpha / 2 ) | \leq | \theta _ { i 1 } + \theta _ { i 2 } - \alpha | + \frac { ( \theta _ { i 2 } - \theta _ { i 1 } ) ^ { 2 } } { 4 } .
$$

By the mean value theorem, $| \theta _ { i 2 } - \theta _ { i 1 } | \leq 2 | \Delta _ { i } | / \operatorname { s i n } ( 3 \alpha / 8 ) \leq 2 | z _ { i , 2 } | / ( z _ { i , 1 } \operatorname { s i n } ( 3 \alpha / 8 ) )$ The right side above is therefore at most $3 \rho _ { i } ^ { 2 } / ( z _ { i , 1 } ^ { 2 } \sin ^ { 3 } ( 3 \alpha / 8 ) )$ . We multiply by $z _ { i , 1 } / r _ { i } \leq 1$ and add $2 \sin ( \alpha / 2 ) ( 1 -$ $z _ { i , 1 } / r _ { i } ) \leq \rho _ { i } ^ { 2 } / z _ { i , 1 } ^ { 2 }$ This bounds the second term on the left of (G.8) by $4 \rho _ { i } ^ { 2 } / ( z _ { i , 1 } ^ { 2 } \sin ^ { 3 } ( 3 \alpha / 8 ) )$ , and (G.8) follows. ■

On the bisector axis, where $N _ { \perp } = 0$ and $z _ { 1 , 1 } , z _ { 2 , 1 } > 0$ , both teacher angles equal $\alpha / 2 ,   \gamma = 0$ and $r _ { i } = z _ { i , 1 }$ , so (G.4) gives $\dot { z } _ { 1 , 1 } = \dot { z } _ { 2 , 1 } = r _ { s } - R { : }$ so R relaxes to $r _ { s }$ and $\delta$ stays constant. The next lemma shows that near the axis this remains true up to quadratic errors, while a grows at the rate $\mu _ { \alpha } r _ { s } / R$ and $Y$ at most at the rate $\mu _ { \alpha } r _ { s } / ( 2 R )$ . At $R = r _ { s }$ these are the two unstable rates of Lemma 4.4.

Lemma G.2 (Equations of motion near the bisector). Fix $\alpha \in ( 0 , \pi / 2 ]$ and set $\nu _ { 0 } : = \operatorname* { m i n } \{ 1 / 8 , 7 \alpha / 6 4 \}$ There is $C _ { \mathrm { b i s } } \geq 1$ , depending only on $\alpha ,$ such that the following holds for every $d \geq 2$ . Let $w ( 0 ) \in \Omega$ and let $t \in [ 0 , T _ { \mathrm { m a x } } )$ be a time at which $z _ { 1 , 2 } > 0 > z _ { 2 , 2 } , \: 0 < R \leq 2 r _ { s }$ and $a + Y + | \delta | \leq \nu _ { 0 } R$ . Then $7 R / 8 \leq z _ { i , 1 } \leq r _ { i } \leq 9 R / 8 \; \mathit { f o r } \; i = 1 , 2 ,$ , and

$$
\begin{aligned} { | \dot { R } - ( r _ { s } - R ) | + | \dot { \delta } | } & { { } \leq C _ { \operatorname { b i s } } \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 2 } } , } \\ { \Big | \dot { a } - \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { \pi R } a \Big | } & { { } \leq C _ { \operatorname { b i s } } \Big ( \frac { a + Y } { R } + \frac { | \delta | } { R ^ { 2 } } + \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \Big ) a , } \\ { \frac { \operatorname { d } } { \operatorname { d } t } Y ^ { 2 } } & { { } \leq \Big [ \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { \pi R } + C _ { \operatorname { b i s } } \Big ( \frac { a + Y } { R } + \frac { | \delta | } { R ^ { 2 } } + \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \Big ) \Big ] Y ^ { 2 } . } \\ \end{aligned}
$$

Proof of Lemma G.2. In this proof, $C _ { \alpha }$ denotes a constant depending only on $\alpha ,$ whose value may change from line to line. Since $| \delta | + a + Y \leq \nu _ { 0 } R \leq R / 8 , \thinspace | z _ { i , 2 } | \leq a$ and $\| w _ { i } ^ { \perp } \| _ { 2 } \leq Y$

$$
\frac { 7 } { 8 } R \leq R - | \delta | \leq z _ { i , 1 } \leq r _ { i } \leq z _ { i , 1 } + | z _ { i , 2 } | + \| w _ { i } ^ { \perp } \| _ { 2 } \leq R + | \delta | + a + Y \leq \frac { 9 } { 8 } R ,
$$

which is the first claim. Moreover, $\rho _ { i }   \leq   a + Y   \leq   \nu _ { 0 } R   \leq   ( 8 \nu _ { 0 } / 7 ) z _ { i , 1 }   \leq   ( \alpha / 8 ) z _ { i , 1 }$ , so Lemma G.1 applies to both students, with $\rho _ { i } ^ { 2 } \leq a ^ { 2 } + Y ^ { 2 }$ . By that lemma and the triangle inequality for angles,

$$
\gamma \leq \angle ( \bar { w } _ { 1 } , \bar { v } ) + \angle ( \bar { w } _ { 2 } , \bar { v } ) \leq \frac { 2 ( a + Y ) } { 7 R / 8 } = \frac { 1 6 ( a + Y ) } { 7 R } \leq \frac { 1 6 \nu _ { 0 } } { 7 } .
$$

We first prove the bound for $\dot { R }$ and $\dot { \delta } .$ Let $i \in \{ 1 , 2 \}$ and $j = 3 - i$ . By Lemma G.1, the first two terms on the right of (G.4) are at most $C _ { \alpha } ( a ^ { 2 } + Y ^ { 2 } ) / R ^ { 2 }$ in absolute value. We write the remaining term as

$$
\gamma z _ { j , 1 } - \operatorname { s i n } \gamma \frac { r _ { j } } { r _ { i } } \thinspace z _ { i , 1 } = \gamma \Big ( z _ { j , 1 } - \frac { r _ { j } } { r _ { i } } \thinspace z _ { i , 1 } \Big ) + ( \gamma - \operatorname { s i n } \gamma ) \frac { r _ { j } } { r _ { i } } \thinspace z _ { i , 1 } .
$$

Since $z _ { j , 1 } r _ { i } { - } r _ { j } z _ { i , 1 } = z _ { j , 1 } ( r _ { i } { - } z _ { i , 1 } ) { - } z _ { i , 1 } ( r _ { j } { - } z _ { j , 1 } )$ , Lemma G.1 and the first claim give $\lvert z _ { j , 1 }   -   r _ { j } z _ { i , 1 } / r _ { i } \rvert \leq$ $C _ { \alpha } ( a ^ { 2 } \stackrel { \leftrightarrow } { + } Y ^ { 2 } ) / R$ . Also $0 \leq \gamma - \operatorname { s i n } \gamma \leq \gamma ^ { 3 } / 6 , \thinspace r _ { j } z _ { i , 1 } / r _ { i } \leq r _ { j } \leq 9 R / 8$ and $( a + Y ) ^ { 2 } \leq 2 ( \stackrel { \circ } { a ^ { 2 } } + \stackrel { \circ } { Y ^ { 2 } } )$ . With the bound for $\gamma$ , we obtain

$$
\left| \gamma z _ { j , 1 } - \operatorname { s i n } \gamma \frac { r _ { j } } { r _ { i } } z _ { i , 1 } \right| \leq C _ { \alpha } \frac { ( a + Y ) ( a ^ { 2 } + Y ^ { 2 } ) } { R ^ { 2 } } \leq C _ { \alpha } \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 2 } } ,
$$

where the last step uses $a + Y \leq \nu _ { 0 } R \leq 2 \nu _ { 0 } r _ { s }$ . Hence $| \dot { z } _ { i , 1 } - ( r _ { s } - R ) | \leq C _ { \alpha } ( a ^ { 2 } + Y ^ { 2 } ) / R ^ { 2 }$ for $i = 1 , 2 ,$ and the first bound follows from $\dot { R } = ( \dot { z } _ { 1 , 1 } + \dot { z } _ { 2 , 1 } ) / 2$ and $\dot { \delta } = ( \dot { z } _ { 1 , 1 } - \dot { z } _ { 2 , 1 } ) / 2 .$

For $a ,$ we estimate the two terms in (G.5). By (G.7),

$$
\Big | | \theta _ { i 2 } - \theta _ { i 1 } | - \frac { 2 | z _ { i , 2 } | } { z _ { i , 1 } } \Big | \leq C _ { \alpha } \frac { | z _ { i , 2 } | \left( a ^ { 2 } + Y ^ { 2 } \right) } { R ^ { 3 } } .
$$

By the definition of $a _ { i }$ in Lemma 3.3,

$$
\frac { a _ { i } } { r _ { i } } + \pi - \gamma = \frac { \operatorname { s i n } \theta _ { i 1 } + \operatorname { s i n } \theta _ { i 2 } } { r _ { i } } - \operatorname { s i n } \gamma \frac { r _ { j } } { r _ { i } } - \gamma .
$$

Dividing (G.8) by $z _ { i , 1 }$ shows that the first term on the right differs from $2 \sin ( \alpha / 2 ) / z _ { i , 1 }$ by at most $C _ { \alpha } ( a ^ { 2 } + Y ^ { 2 } ) / R ^ { 3 }$ , and the other two terms are at most $\gamma ( r _ { j } / r _ { i } + 1 ) \leq ( 1 6 ( a + Y ) / ( 7 R ) ) ( 9 / 7 + 1 ) \leq$ $6 ( a + Y ) / R$ in absolute value. Finally, $z _ { i , 1 } = R \pm \delta$ gives $| 1 / z _ { i , 1 } - 1 / R | \leq 8 | \delta | / ( 7 R ^ { 2 } )$ . Therefore

$$
\begin{aligned} { \Big | \frac { a _ { i } } { r _ { i } } + \pi - \gamma - \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { R } \Big | } & { { } \leq C _ { \alpha } \Big ( \frac { a + Y } { R } + \frac { | \delta | } { R ^ { 2 } } + \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \Big ) , } \\ { \Big | | \theta _ { i 2 } - \theta _ { i 1 } | - \frac { 2 | z _ { i , 2 } | } { R } \Big | } & { { } \leq C _ { \alpha } \Big ( \frac { | \delta | } { R ^ { 2 } } + \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \Big ) | z _ { i , 2 } | . } \\ \end{aligned}
$$

Substituting these bounds into (G.5) and using $| z _ { 1 , 2 } | + | z _ { 2 , 2 } | = a$ proves the second bound.

The bound for $a _ { i } / r _ { i } + \pi - \gamma$ holds for both i. Together with (G.6), it proves the third bound. ■

## G.2 Alignment with the bisector

At a small initialization, the ratios $a / R ,   Y / R$ and $| \delta | / R$ need not be small, so Lemma G.2 does not yet apply. By Lemma E.6, the directions $\bar { w } _ { i }$ first align with v¯ in a time of order $r _ { \mathrm { i n i t } }$ . Afterwards R grows at a rate close to $r _ { s }$ , while $a ,   Y$ and δ change little. The next lemma follows the trajectory until R is a large multiple of $r _ { \mathrm { i n i t } }$ , when all three ratios are small.

Lemma G.3 (Alignment with the bisector). Fix $\alpha   \in   ( 0 , \pi / 2 ] , C   \geq   1$ and $\nu   >   0$ . There are $r _ { 0 } \in ( 0 , 1 ] ,   B > 1$ and $C _ { \mathrm { a l i g n } } \geq 1$ , depending only on $\alpha ,   C$ and $\nu ,$ with $B r _ { 0 } < r _ { s } / 4 ,$ , such that the following holds for every $d \geq 2$ . Suppose that the initialization is C-balanced, that $0 < r _ { \mathrm { i n i t } } \leq r _ { 0 }$ , and that $z _ { 1 , 1 } ( 0 ) , z _ { 2 , 1 } ( 0 ) > 0$ and $z _ { 1 , 2 } ( 0 ) { > } 0 { > } z _ { 2 , 2 } ( 0 )$ . Then there is a first time $\tau _ { 0 } \in [ 0 , T _ { \operatorname* { m a x } } )$ at which $R ( \tau _ { 0 } ) = B r _ { \mathrm { i n i t } } ;$ it satisfies $\tau _ { 0 } \leq C _ { \mathrm { a l i g n } } r _ { \mathrm { i n i t } }$

$$
C _ { \operatorname { a l i g n } } ^ { - 1 } a _ { \operatorname { i n i t } } \leq a ( t ) \leq C _ { \operatorname { a l i g n } } a _ { \operatorname { i n i t } } , \qquad Y ( t ) + | \delta ( t ) | \leq C _ { \operatorname { a l i g n } } r _ { \operatorname { i n i t } } , \qquad 0 \leq t \leq \tau _ { 0 } ,
$$

${ a n d ~ } a ( \tau _ { 0 } ) + Y ( \tau _ { 0 } ) + | \delta ( \tau _ { 0 } ) | \leq \nu R ( \tau _ { 0 } ) .$

Proof of Lemma G.3. We first collect bounds that hold on a time interval of length proportional to $r _ { \mathrm { i n i t } }$ . Since $r _ { 1 } ( 0 ) + r _ { 2 } ( 0 ) = 2 r _ { \mathrm { i n i t } }$ and the initialization is C-balanced, $2 r _ { \mathrm { i n i t } } \leq ( 1 + C )$ mini $r _ { i } ( 0 )$ so $r _ { \mathrm { i n i t } } / C \leq r _ { i } ( 0 ) \leq 2 r _ { \mathrm { i n i t } }$ . Also $a _ { \mathrm { i n i t } } \leq r _ { 1 } ( 0 ) + r _ { 2 } ( 0 ) = 2 r _ { \mathrm { i n i t } } , \quad Y ( 0 ) \leq r _ { 1 } ( 0 ) + r _ { 2 } ( 0 ) = 2 r _ { \mathrm { i n i t } }$ and $| \delta ( 0 ) | \leq r _ { \mathrm { i n i t } }$ . Let $\lambda > 0 .$ , and suppose that $r _ { \mathrm { i n i t } } \leq r _ { - } / ( 4 ( 2 + \lambda ) )$ , with r− as in (3.5). Since $r _ { - } =$ $4 l ( \pi - \alpha / 2 ) < 2$ by (A.1b) and Lemma A.2, this gives $r _ { \mathrm { i n i t } } < 1 / 4$ . Then maxi $r _ { i } ( 0 ) + \lambda r _ { \mathrm { i n i t } } \leq r _ { - } / 4$ and Lemma E.2 gives $T _ { \mathrm { m a x } } > \lambda r _ { \mathrm { i n i t } }$ and $r _ { \mathrm { i n i t } } / C \leq r _ { i } ( t ) \leq ( 2 + \lambda ) r _ { \mathrm { i n i t } }$ for $0 \leq t \leq \lambda r _ { \mathrm { i n i t } }$ . On this interval, $| a _ { i } | \leq 2 + \pi r _ { i } + r _ { 3 - i }$ and $r _ { \mathrm { i n i t } } < 1 \mathrm { g i v e } | a _ { i } | / r _ { i } \leq ( 2 C + \pi + C ( 2 + \lambda ) ) / r _ { \mathrm { i n i t } }$ . Let J be the reflection that fixes $\bar { v } , u _ { 3 } , \ldots , u _ { d }$ and maps $v _ { \Delta } \mathrm { t o } - v _ { \Delta }$ , so that $J v _ { 2 } = v _ { 1 }$ . The triangle inequality for angles and (E.1) give

$$
| \theta _ { i 2 } - \theta _ { i 1 } | = | \angle ( J \bar { w } _ { i } , v _ { 1 } ) - \angle ( \bar { w } _ { i } , v _ { 1 } ) | \leq \angle ( J \bar { w } _ { i } , \bar { w } _ { i } ) \leq \frac { \pi } { 2 } \| J \bar { w } _ { i } - \bar { w } _ { i } \| _ { 2 } = \frac { \pi | z _ { i , 2 } | } { r _ { i } } .
$$

$\mathrm { B y ~ ( G . 5 ) }$ and (G.6), these bounds give $| \dot { a } | \leq 3 C ( 1 + \lambda ) a / r _ { \mathrm { i n i t } }$ and $\begin{array} { r } { \frac { \mathrm { d } } { \mathrm { d } t } Y ^ { 2 } \leq 4 C ( 1 + \lambda ) Y ^ { 2 } / r _ { \mathrm { i n i t } } } \end{array}$ . Since $r _ { i } \leq ( 2 + \lambda ) r _ { \operatorname { i n i t } } \leq r _ { - } / 4 < 1 / 2$ , we have $| a _ { i } | \leq 2 + ( \pi + 1 ) / 2$ , and the first two lines of (F.2) give $2 \pi | \dot { z } _ { i , 1 } | \leq 2 \pi + | a _ { i } | + \pi r _ { 3 - i } <$ 4π. Hence $| \dot { \delta } | \leq 2$ . Integrating, we find that, for $0 \leq t \leq \lambda r _ { \mathrm { i n i t } }$

$$
e ^ { - 3 C ( 1 + \lambda ) \lambda } a _ { \operatorname { i n i t } } \leq a ( t ) \leq e ^ { 3 C ( 1 + \lambda ) \lambda } a _ { \operatorname { i n i t } } , \quad Y ( t ) \leq 2 e ^ { 2 C ( 1 + \lambda ) \lambda } r _ { \operatorname { i n i t } } , \quad | \delta ( t ) | \leq r _ { \operatorname { i n i t } } + 2 t .\tag{G.9}
$$

Next we consider times at which both directions are close to v¯. Let

$$
\varepsilon _ { \mathrm { a } } : = \operatorname* { m i n } \Bigl \{ \nu _ { 0 } ,   \frac { r _ { s } } { 4 C _ { \mathrm { a n g l e } } + 4 r _ { s } } ,   \frac { \nu r _ { s } } { 4 C _ { \mathrm { a n g l e } } + 1 2 r _ { s } } \Bigr \} ,
$$

with $\nu _ { 0 }$ as in Lemma G.2, and suppose that at some time $\| \bar { w } _ { i }   -   \bar { v } \| _ { 2 } \; \leq \; \varepsilon _ { \mathrm { a } }$ for $i   =   1 , 2$ and $R \leq r _ { s } / 4$ . Then $z _ { i , 1 } / r _ { i } { = } \langle \bar { w } _ { i } , \bar { v } \rangle { = } 1 - \| \bar { w } _ { i } - \bar { v } \| _ { 2 } ^ { 2 } / 2 { \geq } 7 / 8$ and $\rho _ { i } / r _ { i } { = } \| \bar { w } _ { i } - \langle \bar { w } _ { i } , \bar { v } \rangle \bar { v } \| _ { 2 } { \leq } \varepsilon _ { \operatorname { a } }$ , so $\rho _ { i } \leq ( 8 \varepsilon _ { \operatorname { a } } / 7 ) z _ { i , 1 } \leq ( \alpha / 8 ) z _ { i , 1 }$ . By Lemma G.1, the first two terms on the right of (G.4) are at most $2 C _ { \mathrm { a n g l e } } \varepsilon _ { \mathrm { a } } ^ { 2 }$ in absolute value, and the triangle inequality for angles gives $\gamma \leq 1 6 \varepsilon _ { \mathrm { a } } / 7$ . Since $z _ { j , 1 } \leq 2 R$ and $r _ { j } \leq ( 8 / 7 ) z _ { j , 1 } \leq 1 6 R / 7$ for $j = 1 , 2$ , the last two terms are at most $\gamma ( z _ { 3 - i , 1 } + r _ { 3 - i } ) \leq 1 1 \varepsilon _ { \mathrm { a } } R$ We use $R \leq r _ { s } / 4$ and the choice of $\varepsilon _ { \mathrm { a } }$ for the first bound below, and we sum $| z _ { i , 2 } | + \| w _ { i } ^ { \perp } \| _ { 2 } \leq \sqrt { 2 }   \varepsilon _ { \mathrm { a } } r _ { i }$ over i for the second:

$$
| \dot { z } _ { i , 1 } - ( r _ { s } - R ) | \leq ( C _ { \operatorname { a n g l e } } + r _ { s } ) \varepsilon _ { \operatorname { a } } \leq \frac { r _ { s } } { 4 } , \qquad a + Y \leq \sqrt { 2 } \operatorname { \varepsilon _ { a } } ( r _ { 1 } + r _ { 2 } ) \leq 4 \varepsilon _ { \operatorname { a } } R .\tag{G.10}
$$

Consequently $\dot { R } \geq r _ { s } / 2$ and $| \dot { \delta } | \leq ( C _ { \mathrm { a n g l e } } + r _ { s } ) \varepsilon _ { \mathrm { a } }$ at such times.

Let Λ and $r _ { \mathrm { a } }$ be the constants of Lemma E.6 for $\eta = \pi / 3 ,   m = 1 / C ,   M = 2 { \mathrm { ~ a n d ~ } } \varepsilon = \varepsilon _ { \mathrm { a } } / { \sqrt { 2 } }$ . We set

$$
B : = 3 + \Lambda + \frac { 2 ( 1 + 2 \Lambda ) } { \nu } , \qquad \lambda _ { 1 } : = \Lambda + \frac { 4 B } { r _ { s } } , \qquad r _ { 0 } : = \operatorname* { m i n } \Bigl \{ r _ { \operatorname { a } } , \: \frac { r _ { - } } { 4 ( 2 + \lambda _ { 1 } ) } , \: \frac { \varepsilon _ { \operatorname { a } } ^ { 2 } } { 4 C ( 2 + \lambda _ { 1 } ) \lambda _ { 1 } } \Bigr \} ,
$$

and $C _ { \mathrm { a l i g n } } : = ( 3 + 2 \lambda _ { 1 } ) e ^ { 3 C ( 1 + \lambda _ { 1 } ) \lambda _ { 1 } }$ . These depend only on $\alpha ,   C$ and $\nu ,$ and $C _ { \mathrm { a l i g n } } \geq \lambda _ { 1 }$

We note that $B r _ { 0 } < B r _ { - } / ( 4 \lambda _ { 1 } ) \leq r _ { - } r _ { s } / 1 6 < r _ { s } / 4 .$ , because $\lambda _ { 1 } \geq 4 B / r _ { s }$ and $r _ { - } < 2$ . Suppose now that $r _ { \mathrm { i n i t } } \leq r _ { 0 }$ . With $T_{1} := \lambda_{1} r_{ int }  , (G.9)$ holds with $\lambda = \lambda _ { 1 }$ on $[ 0 , T _ { 1 } ]$ . Since $\angle ( \bar { w } _ { i } ( 0 ) , \bar { v } ) < \pi / 2$ Lemma E.6 applies, and at $t _ { \mathrm { a } } : = \Lambda r _ { \mathrm { i n i t } }$ we have $E _ { i } ( t _ { \mathrm { a } } ) < \varepsilon _ { \mathrm { a } } ^ { 2 } / 4$ , where $E _ { i } = \textstyle \frac { 1 } { 2 } \| \bar { w } _ { i } { - } \bar { v } \| _ { 2 } ^ { 2 }$ as in Lemma E.5. By $(E.4), $\dot { E _ { i } } \leq r _ { 3 - i } / ( 2 r _ { i } ) \leq C ( 2 + \lambda _ { 1 } ) / 2$$ on $[ 0 , T _ { 1 } ]$ , so the choice of r0 gives $E _ { i } < \varepsilon _ { \mathrm { a } } ^ { 2 } / 4 + \varepsilon _ { \mathrm { a } } ^ { 2 } / 8 < \varepsilon _ { \mathrm { a } } ^ { 2 } / 2$ on $[ t _ { \mathrm { a } } , T _ { 1 } ]$ . Thus $\| \bar { w } _ { i } - \bar { v } \| _ { 2 } < \varepsilon _ { \mathrm { a } }$ on $[ t _ { \mathrm { a } } , T _ { 1 } ]$

For $0 \leq t \leq t _ { \mathrm { a } } .$ , the bound $r _ { i } ( t ) \leq r _ { i } ( 0 ) + t$ of Lemma E.2 gives $R \leq ( r _ { 1 } + r _ { 2 } ) / 2 \leq ( 2 + \Lambda ) r _ { \operatorname { i n i t } } <$ $B r _ { \mathrm { i n i t } }$ , so R does not reach $B r _ { \mathrm { i n i t } }$ before $t _ { \mathbf { a } } .$ . As long as $t _ { \mathrm { a } }   \leq   t   \leq   T _ { 1 }$ and $R   \leq   B r _ { \mathrm { i n i t } }$ , we have $\| \bar { w } _ { i } - \bar { v } \| _ { 2 } < \varepsilon _ { \mathrm { a } }$ and $R \leq r _ { s } / 4$ , so $\dot { R } \geq r _ { s } / 2$ . If R stayed below $B r _ { \mathrm { i n i t } }$ on $[ 0 , T _ { 1 } ]$ , we would obtain $R ( T _ { 1 } ) \geq R ( t _ { \mathrm { a } } ) + ( r _ { s } / 2 ) ( T _ { 1 } - t _ { \mathrm { a } } ) = R ( t _ { \mathrm { a } } ) + 2 B r _ { \mathrm { i n i t } }$ , where $R ( t _ { \mathrm { a } } ) > 0$ because $z _ { i , 1 } \geq ( 7 / 8 ) r _ { i }$ there. This is impossible, so $\tau _ { 0 }$ exists, $t _ { \operatorname { a } } < \tau _ { 0 } \leq T _ { 1 } \leq C _ { \operatorname { a l i g n } } r _ { \operatorname { i n i t } }$ , and $\tau _ { 0 } - t _ { \mathrm { a } } \leq 2 ( B r _ { \mathrm { i n i t } } - R ( t _ { \mathrm { a } } ) ) / r _ { s } \leq 2 B r _ { \mathrm { i n i t } } / r _ { s }$ The bounds for $a ,   Y$ and δ on $[ 0 , \tau _ { 0 } ]$ follow from (G.9) with $\lambda = \lambda _ { 1 }$

At τ<sub>0</sub>, (G.10) gives $a + Y \leq 4 \varepsilon _ { \mathrm { a } } R ( \tau _ { 0 } )$ . Integrating the bound for $\dot { \delta }$ from $t _ { \mathrm { a } } ,$ and using $| \delta ( t _ { \mathrm { a } } ) | \leq$ $( 1 + 2 \Lambda ) r _ { \mathrm { i n i t } }$ , we obtain

$$
\frac { a ( \tau _ { 0 } ) + Y ( \tau _ { 0 } ) + | \delta ( \tau _ { 0 } ) | } { R ( \tau _ { 0 } ) } \leq 4 \varepsilon _ { \mathtt { a } } + \frac { 1 + 2 \Lambda } { B } + \frac { 2 ( C _ { \operatorname { a n g l e } } + r _ { s } ) \varepsilon _ { \mathtt { a } } } { r _ { s } } \leq \frac { \nu } { 2 } + \frac { \nu } { 2 } ,
$$

by the choices of $\varepsilon _ { \mathrm { a } }$ and $B .$

## G.3 Growth of the bisector coordinates up to $r _ { s } / 2$

Once the ratios are small, Lemma G.2 applies. Then R grows at a rate close to $r _ { s } - R ,   \delta$ changes little, and, since $\begin{array} { r } { \mu _ { \alpha } r _ { s } \int \mathrm { d } t / R \approx \mu _ { \alpha } } \end{array}$ log R, a grows like $R ^ { \mu _ { \alpha } }$ while Y grows at most like $R ^ { \mu _ { \alpha } / 2 }$ . Since $\mu _ { \alpha } < 1$ by (G.3), the ratios $a / R$ and $Y / R$ decrease, and the trajectory stays near the bisector until R reaches $r _ { s } / 2 .$

Lemma G.4 (Growth of the bisector coordinates). Fix $\alpha \in ( 0 , \pi / 2 ]$ , and let $\nu _ { 0 }$ be as in Lemma G.2. There are $\nu \in ( 0 , \nu _ { 0 } ]$ and $C _ { \mathrm { s c a l e } } \geq 1$ , depending only on $\alpha ,$ such that the following holds for every $d \geq 2$ . Let $w ( 0 ) \in \Omega$ satisfy $z _ { 1 , 2 } ( 0 ) > 0 > z _ { 2 , 2 } ( 0 ) , \thinspace 0 < R _ { 0 } < r _ { s } / 2$ and $a _ { 0 }   +   Y _ { 0 }   +   | \delta _ { 0 } | \leq \nu R _ { 0 } ,$ , where $R _ { 0 }$ $a _ { 0 } ,   Y _ { 0 }$ and $\delta _ { 0 }$ denote the values of $R ,   a ,   Y$ and δ at $t = 0$ . Then there is a first time $t _ { * } \in [ 0 , T _ { \operatorname* { m a x } } )$ at which $R ( t _ { * } ) = r _ { s } / 2 ,$ it satisfies $0 < t _ { * } < 2$

$$
C _ { \operatorname { s c a l e } } ^ { - 1 } a _ { 0 } \Big ( \frac { R ( t ) } { R _ { 0 } } \Big ) ^ { \mu _ { \alpha } } \leq a ( t ) \leq C _ { \operatorname { s c a l e } } a _ { 0 } \Big ( \frac { R ( t ) } { R _ { 0 } } \Big ) ^ { \mu _ { \alpha } } , \qquad Y ( t ) \leq C _ { \operatorname { s c a l e } } Y _ { 0 } \Big ( \frac { R ( t ) } { R _ { 0 } } \Big ) ^ { \mu _ { \alpha } / 2 } , \qquad 0 \leq t \leq t _ { * } ,
$$

and

$$
| \delta ( t _ { * } ) | \leq C _ { \operatorname { s c a l e } } \Big ( | \delta _ { 0 } | + \frac { a _ { 0 } ^ { 2 } + Y _ { 0 } ^ { 2 } } { R _ { 0 } } + a ( t _ { * } ) ^ { 2 } \operatorname { l o g } \frac { 1 } { R _ { 0 } } \Big ) .
$$

Proof of Lemma $G . 4 .$ Let $C _ { \mathrm { b i s } }$ be the constant of Lemma G.2, and let $\nu _ { 1 } : = \operatorname* { m i n } \{ \nu _ { 0 } , ( r _ { s } / ( 4 C _ { \operatorname { b i s } } ) ) ^ { 1 / 2 } \}$ We first derive bounds that hold for every $\nu \leq \nu _ { 1 } / 4 ;$ the value of $\nu ,$ together with a constant $Q \geq 2$ is fixed afterwards.

Let τ be the supremum of the times $s \in [ 0 , T _ { \operatorname* { m a x } } )$ such that $R < r _ { s } / 2$ and $a { + } Y { + } | \delta | < \nu _ { 1 } R$ on $[ 0 , s ]$ Both conditions hold at $t = 0 , \mathrm { s o } \; \tau > 0 . \mathrm { O n } \; [ 0 , \tau )$ , we have $R > 0 .$ , because $a > 0$ and $a { + } Y { + } | \delta | < \nu _ { 1 } R ,$ and the signs (G.2) hold, so Lemma G.2 applies. Its first bound and $( a ^ { 2 } + Y ^ { 2 } ) / R ^ { 2 }   \stackrel { \frown } { \leq }   \nu _ { 1 } ^ { 2 }$ give $\dot { R } \geq r _ { s } - R - r _ { s } / 4 \geq r _ { s } / 4$ . Hence R is increasing, $R \geq R _ { 0 }$ , and $t < 4 ( r _ { s } / 2 - R _ { 0 } ) / r _ { s } < 2$ for $t < \tau$ Moreover $7 R _ { 0 } / 8 \leq r _ { i } \leq 9 r _ { s } / 1 6 { ~ } { \operatorname { o n } } { ~ } [ 0 , \tau )$ $\mathrm { I f } \; \tau = T _ { \mathrm { m a x } } ,$ the solution would stay in a compact subset of Ω on a bounded interval, which Lemma A.1 excludes. Thus $\tau < \operatorname* { m i n } \{ 2 , T _ { \operatorname* { m a x } } \}$ , the estimates above extend to $[ 0 , \tau ]$ by continuity, and at τ either $R = r _ { s } / 2$ or $a + Y + | \delta | = \nu _ { 1 } R$

Since $\dot { R } \geq r _ { s } / 4$ , we have $\mathrm { d } s \leq ( 4 / r _ { s } ) \mathrm { d } R ,$ so an integral in time of a nonnegative quantity over $[ 0 , t ] \subset [ 0 , \tau ]$ is at most $4 / r _ { s }$ times the corresponding integral in R over $[ R _ { 0 } , R ( t ) ]$ . Moreover, by the first bound of Lemma G.2,

$$
\Big | \frac { 1 } { \dot { R } } - \frac { 1 } { r _ { s } - R } \Big | = \frac { | \dot { R } - ( r _ { s } - R ) | } { \dot { R } \left( r _ { s } - R \right) } \leq \frac { 8 C _ { \operatorname { b i s } } } { r _ { s } ^ { 2 } } \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 2 } } .
$$

Since $1 / ( R ( r _ { s } - R ) ) = ( 1 / R + 1 / ( r _ { s } - R ) ) / r _ { s }$ and $0 \leq \operatorname { l o g } ( ( r _ { s } - R _ { 0 } ) / ( r _ { s } - R ) ) \leq \operatorname { l o g } 2$ for $R \leq r _ { s } / 2$ it follows that

$$
\Big | \mu _ { \alpha } r _ { s } \int _ { 0 } ^ { t } \frac { \operatorname { d }  s } { R } - \mu _ { \alpha } \operatorname { l o g } \frac { R ( t ) } { R _ { 0 } } \Big | \leq \mu _ { \alpha } \operatorname { l o g } 2 + \frac { 8 C _ { \operatorname { b i s } } } { r _ { s } } \int _ { R _ { 0 } } ^ { R ( t ) } \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \operatorname { d }  R .\tag{G.11}
$$

Let $\tau _ { Q }$ be the supremum of the times $s \in [ 0 , \tau ]$ such that, on $[ 0 , s ]$

$$
a \leq Q a _ { 0 } \Big ( \frac { R } { R _ { 0 } } \Big ) ^ { \mu _ { \alpha } } , \qquad Y \leq Q Y _ { 0 } \Big ( \frac { R } { R _ { 0 } } \Big ) ^ { \mu _ { \alpha } / 2 } .\tag{G.12}
$$

If $Y _ { 0 } > 0$ , both inequalities are strict at $t = 0$ . If $Y _ { 0 } = 0$ , then $Y \equiv 0$ and the second inequality holds throughout, while the first is strict at $t = 0$ . In either case $\tau _ { Q } > 0$ , and if $\tau _ { Q } < \tau$ , then, by continuity, the first inequality, or the second with $Y _ { 0 } > 0$ , is an equality at $\tau _ { Q }$ . On $[ 0 , \tau _ { Q } ]$ , since $R \geq R _ { 0 } ,   \mu _ { \alpha } < 1$ and $a _ { 0 } , Y _ { 0 } \leq \nu R _ { 0 }$ , (G.12) gives

$$
\int _ { R _ { 0 } } ^ { R ( t ) } \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \operatorname { d }  R \leq Q ^ { 2 } \Big ( \frac { a _ { 0 } ^ { 2 } } { R _ { 0 } ^ { 2 \mu _ { \alpha } } } \int _ { R _ { 0 } } ^ { \infty } R ^ { 2 \mu _ { \alpha } - 3 } \operatorname { d }  R + \frac { Y _ { 0 } ^ { 2 } } { R _ { 0 } ^ { \mu _ { \alpha } } } \int _ { R _ { 0 } } ^ { \infty } R ^ { \mu _ { \alpha } - 3 } \operatorname { d }  R \Big ) \leq \frac { Q ^ { 2 } \nu ^ { 2 } } { 1 - \mu _ { \alpha } } .
$$

Similarly, $R ^ { 2 \mu _ { \alpha } - 2 } \leq R _ { 0 } ^ { 2 \mu _ { \alpha } - 2 }$ and $R ^ { \mu _ { \alpha } - 2 } \leq R _ { 0 } ^ { \mu _ { \alpha } - 2 }$ for $R \geq R _ { 0 }$ give RR R(t)(a2+Y2)R<sup>−2</sup>dR ≤ 2Q<sup>2</sup>ν<sup>2</sup>R(t), and the first bound of Lemma G.2 yields

$$
| \delta ( t ) | \leq | \delta _ { 0 } | + \frac { 4 C _ { \operatorname { b i s } } } { r _ { s } } \int _ { R _ { 0 } } ^ { R ( t ) } \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 2 } } \operatorname { d }  R \leq \Big ( \nu + \frac { 8 C _ { \operatorname { b i s } } Q ^ { 2 } \nu ^ { 2 } } { r _ { s } } \Big ) R ( t ) .\tag{G.13}
$$

For the term with δ in Lemma G.2, we use $\begin{array} { r } { | \delta ( s ) | \leq | \delta _ { 0 } | + \int _ { 0 } ^ { s } | \dot { \delta } | } \end{array}$ and exchange the order of integration. Since $\begin{array} { r } { \int _ { s ^ { \prime } } ^ { t } \mathrm { d } s / R ( s ) ^ { 2 } \leq ( 4 / r _ { s } ) \int _ { R ( s ^ { \prime } ) } ^ { \infty } \mathrm { d } R / R ^ { 2 } = 4 / ( r _ { s } R ( s ^ { \prime } ) ) } \end{array}$ , we find

$$
\int _ { 0 } ^ { t } \frac { | \delta | } { R ^ { 2 } } \operatorname { d }  s \leq \frac { 4 } { r _ { s } } \Bigl ( \frac { | \delta _ { 0 } | } { R _ { 0 } } + \int _ { 0 } ^ { t } \frac { | \dot { \delta } | } { R } \operatorname { d }  s \Bigr ) \leq \frac { 4 } { r _ { s } } \Bigl ( \nu + C _ { \operatorname { b i s } } \int _ { 0 } ^ { t } \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \operatorname { d }  s \Bigr ) .
$$

Combining these bounds with (G.11), the second and third bounds of Lemma G.2, $( a { + } Y ) / R < \nu _ { 1 } \leq 1$ and $t < 2$ , we obtain, for $0 \leq t \leq \tau _ { Q }$ ,

$$
\Bigl | \operatorname { l o g } \frac { a ( t ) } { a _ { 0 } } - \mu _ { \alpha } \operatorname { l o g } \frac { R ( t ) } { R _ { 0 } } \Bigr | \leq \Gamma _ { 1 } + \Gamma _ { 2 } ( \nu + Q ^ { 2 } \nu ^ { 2 } ) , \qquad Y ( t ) ^ { 2 } \leq Y _ { 0 } ^ { 2 } \Bigl ( \frac { R ( t ) } { R _ { 0 } } \Bigr ) ^ { \mu _ { \alpha } } e ^ { \Gamma _ { 1 } + \Gamma _ { 2 } ( \nu + Q ^ { 2 } \nu ^ { 2 } ) } ,
$$

where $\Gamma _ { 1 } : = \mu _ { \alpha } \log 2 + 2 C _ { \mathrm { b i s } }$ and $\Gamma _ { 2 }$ depends only on $\alpha ;$ the second bound follows from Grönwall’s inequality for $Y ^ { 2 }$ . We now choose $Q : = 2 e ^ { \Gamma _ { 1 } + 1 }$ and then $\nu \in ( 0 , \nu _ { 1 } / 4 ]$ so small that

$$
\Gamma _ { 2 } ( \nu + Q ^ { 2 } \nu ^ { 2 } ) \leq 1 , \qquad ( 2 Q + 1 ) \nu + \frac { 8 C _ { \operatorname { b i s } } Q ^ { 2 } \nu ^ { 2 } } { r _ { s } } \leq \frac { \nu _ { 1 } } { 2 } .
$$

Then $a \leq ( Q / 2 ) a _ { 0 } ( R / R _ { 0 } ) ^ { \mu _ { \alpha } }$ and $Y \leq ( Q / 2 ) Y _ { 0 } ( R / R _ { 0 } ) ^ { \mu _ { \alpha } / 2 }$ on $[ 0 , \tau _ { Q } ]$ , so at $\tau _ { Q }$ the first inequality in (G.12) is strict, and so is the second when $Y _ { 0 } > 0$ . Hence $\tau _ { Q } = \tau$ . Moreover, $a _ { 0 } ( R / R _ { 0 } ) ^ { \mu _ { \alpha } } \leq \nu R$ and $Y _ { 0 } ( R / R _ { 0 } ) ^ { \mu _ { \alpha } / 2 } \leq \nu R$ , so (G.13) gives $a + Y + | \delta | \leq \nu _ { 1 } R / 2$ on $[ 0 , \tau ]$ . At $\tau ,$ therefore, $R = r _ { s } / 2$ , and $t _ { * } = \tau \in ( 0 , 2 )$

The bounds for a and Y hold with $C _ { \mathrm { s c a l e } } \geq Q$ . For $\delta ( t _ { * } )$ , we use the first inequality in (G.13) with (G.12). The contribution of $Y ^ { 2 }$ to the integral is at most $Q ^ { 2 } Y _ { 0 } ^ { 2 } / ( ( 1 - \mu _ { \alpha } ) R _ { 0 } )$ For the contribution of $a ^ { 2 }$ , if $\mu _ { \alpha }   <   1 / 2$ , then $\begin{array} { r } { a _ { 0 } ^ { 2 } R _ { 0 } ^ { - 2 \mu _ { \alpha } } \int _ { R _ { 0 } } ^ { \infty }   \bar { R ^ { 2 \mu _ { \alpha } - 2 } } \mathrm { d } R   =   a _ { 0 } ^ { 2 } \not / ( ( 1 - 2 \mu _ { \alpha } ) R _ { 0 } ) } \end{array}$ . If $\mu _ { \alpha }   \geq   1 / 2$ then $R ^ { 2 \mu _ { \alpha } - 2 }   \leq   1 / R$ for $R   \leq   r _ { s } / 2$ , because $r _ { s }   =   2 l ( \alpha / 2 )   \leq   1$ by (3.5), (A.1b) and Lemma $\mathrm { A . 2 }$ Hence $\begin{array} { r } { a _ { 0 } ^ { 2 } R _ { 0 } ^ { - 2 \mu _ { \alpha } } \int _ { R _ { 0 } } ^ { r _ { s } / 2 } R ^ { 2 \mu _ { \alpha } - 2 } \mathrm { d } R \leq a _ { 0 } ^ { 2 } R _ { 0 } ^ { - 2 \mu _ { \alpha } } \log ( 1 / R _ { 0 } ) } \end{array}$ . In this case, the lower bound for a at $t _ { * }$ gives $a _ { 0 } R _ { 0 } ^ { - \mu _ { \alpha } }   \leq   ( Q / 2 ) ( 2 / r _ { s } ) ^ { \mu _ { \alpha } } a ( t _ { * } )   \leq   ( Q / r _ { s } ) a ( t _ { * } )$ . Hence the bound for $\delta ( t _ { * } )$ holds with $C _ { \mathrm { s c a l e } }$ large enough, depending only on α. ■

## G.4 Entry into a neighborhood of the bisector saddle

We fix $c _ { 0 } : = r _ { s } / 6 4$ and consider the segment

$$
\mathcal { C } _ { c _ { 0 } } : = \{ ( ( r _ { s } + s ) \bar { v } , ( r _ { s } - s ) \bar { v } ) : | s | \leq c _ { 0 } \}
$$

of the first family in (3.9); it contains $w _ { \mathrm { s a d d l e } }$ . For $| s | \leq c _ { 0 } , \| w _ { 1 } - ( r _ { s } + s ) \bar { v } \| _ { 2 } ^ { 2 } + \| w _ { 2 } - ( r _ { s } - s ) \bar { v } \| _ { 2 } ^ { 2 } =$ $( R + \delta - r _ { s } - s ) ^ { 2 } + ( \widetilde { R - \delta } - r _ { s } + s ) ^ { 2 } + N _ { \perp } ^ { 2 }$ . Hence

$$
\operatorname { d i s t } \bigl ( ( w _ { 1 } , w _ { 2 } ) , \mathcal { C } _ { c _ { 0 } } \bigr ) ^ { 2 } = 2 ( R - r _ { s } ) ^ { 2 } + 2 \operatorname* { m i n } _ { | s | \leq c _ { 0 } } ( \delta - s ) ^ { 2 } + N _ { \perp } ^ { 2 } .\tag{G.14}
$$

The analysis in Appendix H.2 starts once the trajectory is within a fixed distance $\varepsilon _ { \mathrm { e n t r y } }$ of $\mathcal { C } _ { c _ { 0 } } .$ By Lemma G.4, the quantities $a , \; Y$ and δ are small when R reaches $r _ { s } / 2$ . Afterwards R relaxes exponentially to $r _ { s } ,$ and over the bounded time this takes, a and $Y$ change at most by bounded factors and $\delta$ changes by $O ( a ^ { 2 } + Y ^ { 2 } )$ . The next lemma combines this with Lemmas G.3 and G.4.

Lemma G.5 (Entry into a neighborhood of the bisector saddle). Fix $\alpha   \in   \left( 0 , \pi / 2 \right] , \; C   \geq   1$ and $\varepsilon _ { \mathrm { e n t r y } } \; \in \; ( 0 , c _ { 0 } ]$ There are $c _ { \mathrm { e n t r y } } \; \in \; ( 0 , 1 ]$ and $C _ { \mathrm { e n t r y } } \; \geq \; 1$ , depending only on α, C and εentry, such that the following holds for every $d \geq 2$ . Suppose that the initialization is C-balanced, that $z _ { 1 , 1 } ( 0 ) , z _ { 2 , 1 } ( 0 ) > 0 , \: z _ { 1 , 2 } ( 0 ) > 0 > z _ { 2 , 2 } ( 0 )$ and $a _ { \operatorname { i n i t } } \geq r _ { \operatorname { i n i t } } / ( C \sqrt { d } )$ , and that

$$
r _ { \operatorname * { i n i t } } \sqrt { d } \leq c _ { \operatorname * { e n t r y } } , \qquad r _ { \operatorname * { i n i t } } \sqrt { d } \left( 1 + \operatorname { l o g } \frac { \sqrt { d } } { r _ { \operatorname * { i n i t } } } + \operatorname { l o g } d \right) \leq c _ { \operatorname * { e n t r y } } .\tag{G.15}
$$

We write $\varepsilon _ { \mathrm { i n i t } }$ for the left side of the second inequality. Then there is a first time $t _ { \mathrm { e n t r y } } \in [ 0 , T _ { \mathrm { m a x } } )$ at which dist $( ( w _ { 1 } , w _ { 2 } ) , \mathcal { C } _ { c _ { 0 } } ) \; \leq \; \varepsilon _ { \operatorname { e n t r y } }$ . Moreover $t _ { \mathrm { e n t r y } } \; \leq \; C _ { \mathrm { e n t r y } }$ , and $a _ { \mathrm { e } } \; : = \; a ( t _ { \mathrm { e n t r y } } )$ and $q _ { \mathrm { e } } : =$ $r _ { \mathrm { i n i t } } \sqrt { d } + a _ { \mathrm { e } } ^ { 2 } ( 1 + \log ( 1 / r _ { \mathrm { i n i t } } ) )$ satisfy

$$
\begin{aligned} { } & { { } C _ { \operatorname { e n t r y } } ^ { - 1 } a _ { \operatorname { i n i t } } r _ { \operatorname { i n i t } } ^ { - \mu _ { \alpha } } \leq a _ { \operatorname { e } } \leq C _ { \operatorname { e n t r y } } a _ { \operatorname { i n i t } } r _ { \operatorname { i n i t } } ^ { - \mu _ { \alpha } } , \qquad Y ( t _ { \operatorname { e n t r y } } ) ^ { 2 } \leq C _ { \operatorname { e n t r y } } r _ { \operatorname { i n i t } } \sqrt { d } \: a _ { \operatorname { e } } , } \\ { } & { { } \quad | \delta ( t _ { \operatorname { e n t r y } } ) | \leq C _ { \operatorname { e n t r y } } q _ { \operatorname { e } } , \qquad \operatorname* { s u p } _ { 0 \leq t \leq t _ { \operatorname { e n t r y } } } N _ { \perp } ( t ) + q _ { \operatorname { e } } \operatorname { l o g } \frac { 1 } { a _ { \operatorname { e } } } \leq C _ { \operatorname { e n t r y } } \varepsilon _ { \operatorname { i n i t } } ^ { 1 - \mu _ { \alpha } } . } \\ \end{aligned}\tag{G.16}
$$

Proof of Lemma G.5. Let ν and $C _ { \mathrm { s c a l e } }$ be the constants of Lemma G.4, let $r _ { 0 } ,   B$ and $C _ { \mathrm { a l i g n } }$ be the constants of Lemma G.3 for $\alpha ,   C$ and this $\nu ,$ and let $C _ { \mathrm { b i s } }$ be the constant of Lemma G.2. The constants $C _ { 1 } , \ldots , C _ { 6 }$ below depend only on $\alpha ,   C$ and $\varepsilon _ { \mathrm { e n t r y } }$ . We require $c _ { \mathrm { e n t r y } }   \leq   r _ { 0 } ;$ a further condition is imposed below. Since $c _ { \mathrm { e n t r y } } \leq 1$ , the first inequality in (G.15) gives rinit $\leq r _ { \mathrm { i n i t } } \sqrt { d } \leq 1$ hence $\log ( \sqrt { d } / r _ { \mathrm { i n i t } } ) \geq 0$ and $r _ { \operatorname { i n i t } } \sqrt { d } \leq \varepsilon _ { \operatorname { i n i t } } \leq c _ { \operatorname { e n t r y } }$

We first follow the trajectory until R reaches $r _ { s } / 2$ . By Lemma G.3, the time $\tau _ { 0 }$ exists, and $R ( \tau _ { 0 } ) = B r _ { \operatorname { i n i t } } \leq B r _ { 0 } < r _ { s } / 4$ . We apply Lemma G.4 to the solution $t \mapsto w ( \tau _ { 0 } + t )$ ; its hypotheses hold by (G.2) and Lemma G.3. Let $t _ { 1 } : = \tau _ { 0 } + t _ { * }$ be the first time after $\tau _ { 0 }$ at which $R = r _ { s } / 2$ , and let $R _ { 0 } = B r _ { \mathrm { i n i t } } ,   a _ { 0 } ,   Y _ { 0 } ,   \delta _ { 0 }$ be the values of $R ,   a ,   Y ,   \delta \mathrm { ~ a t ~ } \tau _ { 0 }$ . Then $C _ { \mathrm { a l i g n } } ^ { - 1 } a _ { \mathrm { i n i t } } \leq a _ { 0 } \leq C _ { \mathrm { a l i g n } } a _ { \mathrm { i n i t } }$ and $Y _ { 0 } + | \delta _ { 0 } | \leq C _ { \mathrm { a l i g n } } r _ { \mathrm { i n i t } }$ . We also use $a_{\mathrm{init}} \leq r_{1}(0)+r_{2}(0)=2r_{\mathrm{init}}, a_{\mathrm{init}} \geq r_{\mathrm{init}}/(C \sqrt{d}), r_{s}/(2R_{0})=$ $r _ { s } / ( 2 B r _ { \mathrm { i n i t } } )$ and $r _ { s } / ( 2 B )   <   1 . \mathrm { O n } [ 0 , \tau _ { 0 } ]$ we bound a and Y by Lemma G.3, and on $[ \tau _ { 0 } , t _ { 1 } ]$ we use $( R / R _ { 0 } ) ^ { \mu _ { \alpha } } \leq ( r _ { s } / ( 2 B r _ { \mathrm { i n i t } } ) ) ^ { \mu _ { \alpha } } \leq r _ { \mathrm { i n i t } } ^ { - \mu _ { \alpha } }$ For $\delta ( t _ { 1 } )$ , we use $( \dot { a _ { 0 } ^ { 2 } } + Y _ { 0 } ^ { 2 } ) / R _ { 0 }   \leq   5 C _ { \mathrm { a l i g n } } ^ { 2 } \dot { r _ { \mathrm { i n i t } } } / B$ and lo $\operatorname { g } ( 1 / R _ { 0 } ) \leq \operatorname { l o g } ( 1 / r _ { \operatorname { i n i t } } )$ . With these facts, Lemma G.4 gives

$$
C _ { 1 } ^ { - 1 } a _ { \operatorname* { i n i t } } r _ { \operatorname* { i n i t } } ^ { - \mu _ { \alpha } } \leq a ( t _ { 1 } ) \leq C _ { 1 } a _ { \operatorname* { i n i t } } r _ { \operatorname* { i n i t } } ^ { - \mu _ { \alpha } } , \qquad \frac { Y ( t _ { 1 } ) ^ { 2 } } { a ( t _ { 1 } ) } \leq C _ { \operatorname { s c a l e } } ^ { 3 } \frac { Y _ { 0 } ^ { 2 } } { a _ { 0 } } \leq C _ { 1 } r _ { \operatorname* { i n i t } } \sqrt { d } ,
$$

$$
a ( t ) + Y ( t ) \leq C _ { 1 } r _ { \operatorname* { i n i t } } ^ { 1 - \mu _ { \alpha } } \quad ( 0 \leq t \leq t _ { 1 } ) , \qquad | \delta ( t _ { 1 } ) | \leq C _ { 1 } \Big ( r _ { \operatorname* { i n i t } } + a ( t _ { 1 } ) ^ { 2 } \Big ( 1 + \operatorname { l o g } \frac { 1 } { r _ { \operatorname* { i n i t } } } \Big ) \Big ) .\tag{G.17}
$$

Since $\textstyle \operatorname* { s u p } _ { 0 < r \leq 1 } r ^ { 1 - \mu _ { \alpha } } ( 1 + \operatorname { l o g } ( 1 / r ) ) \leq 1 / ( 1 - \mu _ { \alpha } )$ , these bounds give

$$
a ( t _ { 1 } ) + Y ( t _ { 1 } ) + | \delta ( t _ { 1 } ) | \leq C _ { 2 } r _ { \operatorname * { i n i t } } ^ { 1 - \mu _ { \alpha } } .\tag{G.18}
$$

Next we follow the trajectory from $t _ { 1 }$ to $t _ { \mathrm { e n t r y } }$ . We consider the region where $r _ { s } / 4 < R < 2 r _ { s }$ and $a + Y + | \delta | < \nu _ { 0 } r _ { s } / 4$ . There Lemma G.2 applies, and it gives

$$
| \dot { R } - ( r _ { s } - R ) | + | \dot { \delta } | \leq \frac { 1 6 C _ { \operatorname { b i s } } } { r _ { s } ^ { 2 } } ( a ^ { 2 } + Y ^ { 2 } ) , \qquad | \dot { a } | \leq C _ { 3 } a , \qquad \frac { \operatorname { d } } { \operatorname { d } } Y ^ { 2 } \leq C _ { 3 } Y ^ { 2 } ,
$$

with $C _ { 3 } : = ( 3   +   C _ { \mathrm { b i s } } ( 1   +   r _ { s } ) ) / r _ { s }$ , because $2 \operatorname { s i n } ( \alpha / 2 ) / ( \pi R ) \leq 3 / r _ { s } , ( a + Y ) / R \leq 1 , | \delta | / R ^ { 2 } \leq 4 \nu _ { 0 } / r _ { s }$ and $( a ^ { 2 } + Y ^ { 2 } ) / R ^ { 3 } \leq 4 \nu _ { 0 } ^ { 2 } / r _ { s }$ in this region. Let $T _ { 2 } : = \operatorname { l o g } ( 2 r _ { s } / \varepsilon _ { \operatorname { e n t r y } } ) > 0 , \thinspace C _ { 4 } : = e ^ { C _ { 3 } T _ { 2 } } ( 1 + 1 6 C _ { \operatorname { b i s } } r _ { s } ^ { - 2 } ( 1 +$ $\dot { T } _ { 2 } ) e ^ { C _ { 3 } T _ { 2 } } )$ and $S   : =   a ( t _ { 1 } )   +   Y ( t _ { 1 } )   +   | \delta ( t _ { 1 } ) |$ We now impose the remaining condition on $c _ { \mathrm { e n t r y } } \colon$ $C _ { 2 } c _ { \operatorname { e n t r y } } ^ { 1 - \mu _ { \alpha } } \: \leq \: \operatorname* { m i n } \{ 1 , \nu _ { 0 } r _ { s } / ( 8 C _ { 4 } ) , \varepsilon _ { \operatorname { e n t r y } } / ( 8 C _ { 4 } ) \}$ . By (G.18) and $r _ { \mathrm { i n i t } }   \leq   c _ { \mathrm { e n t r y } }$ , S satisfies the same bound, so $w ( t _ { 1 } )$ lies in the region.

Let $\tau _ { 1 }$ be the supremum of the times $t \in [ t _ { 1 } , T _ { \operatorname* { m a x } } )$ with $t \leq t _ { 1 } + T _ { 2 }$ such that the trajectory lies in the region on $[ t _ { 1 } , t ]$ . For $t _ { 1 } \leq t < \tau _ { 1 }$ , Grönwall’s inequality gives $a ( t ) + Y ( t ) \leq e ^ { C _ { 3 } T _ { 2 } } ( a ( t _ { 1 } ) + Y ( t _ { 1 } ) )$ and $e ^ { - C _ { 3 } T _ { 2 } } a ( t _ { 1 } ) \leq \dot { a } ( t ) \leq e ^ { C _ { 3 } T _ { 2 } } a ( t _ { 1 } )$ . Integrating the bound for $\dot { \delta } ,$ and applying the variationof-constants formula to $\scriptstyle { \frac { \mathrm { d } } { \mathrm { d } t } } ( R - r _ { s } ) = - ( R - r _ { s } ) + ( { \dot { R } } - ( r _ { s } - R ) )$ with $R ( t _ { 1 } ) - r _ { s } = - r _ { s } / 2$ , we obtain

$$
| \delta ( t ) - \delta ( t _ { 1 } ) | + \Big | R ( t ) - r _ { s } + \frac { r _ { s } } { 2 } e ^ { - ( t - t _ { 1 } ) } \Big | \leq \frac { 1 6 C _ { \operatorname { b i s } } } { r _ { s } ^ { 2 } } ( 1 + T _ { 2 } ) e ^ { 2 C _ { 3 } T _ { 2 } } \big ( a ( t _ { 1 } ) + Y ( t _ { 1 } ) \big ) ^ { 2 } .
$$

Since $S \leq 1$ , the last two bounds give, for $t _ { 1 } \leq t < \tau _ { 1 }$

$$
a ( t ) + Y ( t ) + | \delta ( t ) | \leq C _ { 4 } S , \qquad \left| R ( t ) - r _ { s } + \frac { r _ { s } } { 2 } e ^ { - ( t - t _ { 1 } ) } \right| \leq C _ { 4 } S ^ { 2 } .\tag{G.19}
$$

Hence, on $[ t _ { 1 } , \tau _ { 1 } )$ , we have $a + Y + | \delta | \leq \nu _ { 0 } r _ { s } / 8$ and $3 r _ { s } / 8 \leq R \leq 9 r _ { s } / 8$ , since $C _ { 4 } S ^ { 2 } \leq C _ { 4 } S \leq r _ { s } / 8$ By Lemma G.2, these bounds also give $2 1 r _ { s } / 6 4 \leq r _ { i } \leq 8 1 r _ { s } / 6 4$ . If $\tau _ { 1 } = T _ { \mathrm { m a x } } ,$ the solution would therefore stay in a compact subset of Ω on the bounded interval $[ t _ { 1 } , T _ { \mathrm { m a x } } )$ , which Lemma A.1 excludes. Hence $\tau _ { 1 } < T _ { \mathrm { m a x } }$ , the bounds extend to $\tau _ { 1 }$ by continuity, and they keep the trajectory inside the region at τ1. Thus $\tau _ { 1 } = t _ { 2 } : = t _ { 1 } + T _ { 2 }$ , and (G.19) holds on $[ t _ { 1 } , t _ { 2 } ]$

$\begin{array} { r } { \mathrm { A t } t _ { 2 } ,   \frac { r _ { s } } { 2 } e ^ { - T _ { 2 } } = \varepsilon _ { \mathrm { e n t r y } } / 4 ,   \mathrm { s o }   | R - r _ { s } | \leq \varepsilon _ { \mathrm { e n t r y } } / 4 + \varepsilon _ { \mathrm { e n t r y } } / 8 } \end{array}$ . By (G.14) with $s = 0$ and $N _ { \perp } \leq a + Y$

$$
\operatorname { d i s t } \bigl ( ( w _ { 1 } , w _ { 2 } ) , \mathcal { C } _ { c _ { 0 } } \bigr ) ^ { 2 } \leq 2 ( R - r _ { s } ) ^ { 2 } + 2 \delta ^ { 2 } + ( a + Y ) ^ { 2 } \leq 2 \Bigl ( \frac { 3 \varepsilon _ { \operatorname { e n t r y } } } { 8 } \Bigr ) ^ { 2 } + 3 \Bigl ( \frac { \varepsilon _ { \operatorname { e n t r y } } } { 8 } \Bigr ) ^ { 2 } < \varepsilon _ { \operatorname { e n t r y } } ^ { 2 } .
$$

Before $t _ { 1 }$ , we have $R < r _ { s } / 2$ , by the definitions of $\tau _ { 0 }$ and $t _ { * } ,$ and (G.14) gives dist $( ( w _ { 1 } , w _ { 2 } ) , \mathcal { C } _ { c _ { 0 } } ) >$ $r _ { s } / \sqrt { 2 } > \varepsilon _ { \mathrm { e n t r y } }$ . Hence $t _ { \mathrm { e n t r y } }$ exists and $t _ { 1 } \leq t _ { \operatorname { e n t r y } } \leq t _ { 2 } \leq C _ { \operatorname { a l i g n } } + 2 + T _ { 2 }$

It remains to prove (G.16). Let $C _ { 5 } : = C _ { 1 } C _ { 4 } ^ { 2 }$ . On $[ t _ { \mathrm { 1 } } , t _ { \mathrm { e n t r y } } ]$ , a changes at most by the factor $e ^ { C _ { 3 } T _ { 2 } }   \leq   C _ { 4 } ,   Y ^ { 2 }$ increases at most by this factor, and $a + Y \leq C _ { 4 } ( a ( t _ { 1 } ) + Y ( t _ { 1 } ) )$ . With (G.17), this gives the bounds for $a _ { \mathrm { e } }$ and $Y ( t _ { \mathrm { e n t r y } } ) ^ { 2 }$ with $C _ { 5 }$ in place of $C _ { \mathrm { e n t r y } }$ , and the bound $N _ { \perp } \leq$ $a + Y \leq C _ { 5 } r _ { \mathrm { i n i t } } ^ { 1 - \mu _ { \alpha } }$ on $[ 0 , t _ { \mathrm { e n t r y } } ]$ . By the bound for $\dot { \delta }$ above, $\begin{aligned} { | \delta ( t _ { \operatorname { e n t r y } } ) - \delta ( t _ { 1 } ) | \leq C _ { 4 } ( a ( t _ { 1 } ) ^ { 2 } + Y ( t _ { 1 } ) ^ { 2 } ) } \\ \end{aligned}$ and $Y ( t _ { 1 } ) ^ { 2 } \: \stackrel { \operatorname { m a t } } { \leq } \: C _ { 1 } r _ { \operatorname { i n i t } } \sqrt { d } \: a ( \dot { t _ { 1 } } ) \: \leq \: C _ { 1 } r _ { \operatorname { i n i t } } \sqrt { d }$ because $a ( t _ { 1 } )   \leq   S   \leq   1$ . Together with (G.17) and $a ( t _ { 1 } ) \leq e ^ { C _ { 3 } T _ { 2 } } a _ { \operatorname { e } } \leq C _ { 4 } a _ { \operatorname { e } }$ , this gives the bound for $\delta ( t _ { \mathrm { e n t r y } } )$

For the last bound in (G.16), we note that $a _ { \mathrm { e } } \; \leq \; C _ { 4 } S \; \leq \; 1$ and that $r _ { \mathrm { i n i t } } ^ { - \mu _ { \alpha } } \; \geq \; 1$ , so $a _ { \mathrm { e } } \geq$ $C _ { 5 } ^ { - 1 } a _ { \operatorname { i n i t } } \geq r _ { \operatorname { i n i t } } / ( C C _ { 5 } \sqrt { d } )$ . Hence, with $C _ { 6 } : = 1 + \log ( C C _ { 5 } )$ , log $\epsilon ( 1 / a _ { \operatorname { e } } ) \leq \operatorname { l o g } ( C C _ { 5 } ) + \operatorname { l o g } ( \sqrt { d } / r _ { \operatorname* { i n i t } } ) \leq$ $C _ { 6 } ( 1 + \operatorname { l o g } ( \sqrt { d } / r _ { \operatorname* { i n i t } } ) + \operatorname { l o g } d )$ , and $r _ { \operatorname { i n i t } } \sqrt { d } \operatorname { l o g } ( 1 / a _ { \operatorname { e } } ) \leq C _ { 6 } \varepsilon _ { \operatorname { i n i t } }$ . Since $r _ { \mathrm { i n i t } } \sqrt { d } \leq 1$ , we have $d \leq r _ { \mathrm { i n i t } } ^ { - 2 }$ and $1 + \operatorname { l o g } ( \sqrt { d } / r _ { \operatorname { i n i t } } ) + \operatorname { l o g } d \leq 4 ( 1 + \operatorname { l o g } ( 1 / r _ { \operatorname { i n i t } } ) )$ . With $a _ { \mathrm { e } } \leq 2 C _ { 5 } r _ { \mathrm { i n i t } } ^ { 1 - \mu _ { \alpha } }$ , it follows that

$$
a _ { \mathrm { e } } ^ { 2 } \Big ( 1 + \log \frac { 1 } { r _ { \mathrm { i n i t } } } \Big ) \log \frac { 1 } { a _ { \mathrm { e } } } \leq 1 6 C _ { 5 } ^ { 2 } C _ { 6 }   r _ { \mathrm { i n i t } } ^ { 2 - 2 \mu _ { \alpha } } \Big ( 1 + \log \frac { 1 } { r _ { \mathrm { i n i t } } } \Big ) ^ { 2 } \leq \frac { 6 4 C _ { 5 } ^ { 2 } C _ { 6 } } { ( 1 - \mu _ { \alpha } ) ^ { 2 } }   r _ { \mathrm { i n i t } } ^ { 1 - \mu _ { \alpha } } ,
$$

where we used $\textstyle \operatorname* { s u p } _ { 0 < r \leq 1 } r ^ { 1 - \mu _ { \alpha } } ( 1 + \log ( 1 / r ) ) ^ { 2 }   \leq   4 / ( 1 - \mu _ { \alpha } ) ^ { 2 }$ . Since $r _ { \mathrm { i n i t } }   \leq   \varepsilon _ { \mathrm { i n i t } }   \leq   1$ , the terms $C _ { 5 } r _ { \mathrm { i n i t } } ^ { 1 - \mu _ { \alpha } } ,   C _ { 6 } \varepsilon _ { \mathrm { i n i t } }$ and the last bound are all at most a constant times $\varepsilon _ { \mathrm { i n i t } } ^ { 1 - \mu \alpha }$ . This proves (G.16) with C<sub>entry</sub> large enough. ■

## H Logarithmic escape from the bisector saddle

## H.1 Hessian at the bisector saddle

Proof of Lemma $4.4. At $w _ { \mathrm { s a d d l e } } ,$$ both students equal $w _ { s } = r _ { s } \bar { v }$ . By the continuous extension in Lemma $\mathrm { A . 6 . }$ the off-diagonal blocks $Q _ { 2 } ( w _ { s } , w _ { s } )$ of the Hessian equal ${ \frac { 1 } { 2 } } I _ { d } ,$ , and the term $Q _ { 1 } ( w _ { s } , w _ { s } )$ in the diagonal blocks vanishes. As recalled at the start of Appendix F, $v _ { 1 } = \cos ( \alpha / 2 ) \bar { v } + \sin ( \alpha / 2 ) v _ { \Delta }$ and $v _ { 2 } = \cos ( \alpha / 2 ) \bar { v } - \sin ( \alpha / 2 ) v _ { \Delta }$ . Hence the angle between $w _ { s }$ and each teacher is $\alpha / 2 ,   \bar { n } _ { v _ { 1 } , w _ { s } } = v _ { \Delta }$ and $\bar { n } _ { v _ { 2 } , w _ { s } } = - v _ { \Delta } , \operatorname { s o } \: Q _ { 1 } ( w _ { s } , v _ { 1 } ) = Q _ { 1 } ( w _ { s } , v _ { 2 } ) = ( \mu _ { \alpha } / 4 ) ( I _ { d } - \bar { v } \bar { v } ^ { \top } + v _ { \Delta } v _ { \Delta } ^ { \top } )$ , where $\mu _ { \alpha } = 2 \sin ( \alpha / 2 ) / ( \pi r _ { s } )$ is the rate defined before Theorem 4.8. Both diagonal blocks therefore equal

$$
A : = \frac { 1 } { 2 } I _ { d } - \frac { \mu _ { \alpha } } { 2 } \big ( I _ { d } - \bar { v } \bar { v } ^ { \top } + v _ { \Delta } v _ { \Delta } ^ { \top } \big ) .
$$

The vectors $\bar { v } ,   v _ { \Delta }$ and $u _ { 3 } , \ldots , u _ { d }$ are eigenvectors of A, with eigenvalues $\textstyle { \frac { 1 } { 2 } } , \; { \frac { 1 } { 2 } } - \mu _ { \alpha }$ and $\textstyle { \frac { 1 } { 2 } } - \mu _ { \alpha } / 2$ respectively, because $I _ { d } - \bar { v } \bar { v } ^ { \top } + v _ { \Delta } v _ { \Delta } ^ { \top }$ maps them to $0 ,   2 v _ { \Delta }$ and $u _ { j }$ . The Hessian maps $( x , x )$ to $( ( A + \textstyle { \frac { 1 } { 2 } } I _ { d } ) x , ( A + \textstyle { \frac { 1 } { 2 } } I _ { d } ) x )$ and $( x , - x ) { \mathrm { ~ \overline { { t o } } ~ } } ( ( A - { \textstyle { \frac { 1 } { 2 } } } I _ { d } ) x , - ( A - { \textstyle { \frac { 1 } { 2 } } } I _ { d } ) x )$ . Hence the vectors $( x , \pm x )$ with $x \in \{ \bar { v } , v _ { \Delta } , u _ { 3 } , \ldots , u _ { d } \}$ are eigenvectors of the Hessian, with the following eigenvalues:

| x | eigenvalue of (x,x) | eigenvalue of (x,-x) |
| --- | --- | --- |
| v¯ | 1 | 0 |
| v∆ | 1 - µ<sub>α</sub> | -µ<sub>α</sub> |
| u<sub>j</sub>, 3 ≤ j ≤ d | 1 - µ<sub>α</sub>/2 | -µ<sub>α</sub>/2 |

By $(G.3), $\mu _ { \alpha } < 1$$ , so the eigenvalues in the middle column are positive. The 2d vectors $( x , \pm x )$ are orthogonal, so they form a basis of $( \mathbb { R } ^ { d } ) ^ { 2 }$ , and the table gives the negative, positive and zero eigenspaces stated in Lemma 4.4. ■

## H.2 Proof of Theorem 4.8

By Lemma G.5, the trajectory comes within a small fixed distance of the segment $\mathcal { C } _ { c _ { 0 } }$ after a bounded time, with a small planar splitting amplitude $a _ { \mathrm { e } }$ . Afterwards a grows at a rate close to $\mu _ { \alpha }$ until $N _ { \perp }$ reaches $\varepsilon _ { \gamma }$ which takes a time of order $\mu _ { \alpha } ^ { - 1 } \log ( 1 / a _ { \mathrm { e } } )$ . Over so long a time, a constant error in the growth rate would change the escape time by an amount that grows with $\log ( 1 / a _ { \mathrm { e } } )$ , so we need errors that vanish at the saddle. Once the rate $2 \sin ( \alpha / 2 ) / ( \pi R )$ in Lemma G.2 is compared with $\mu _ { \alpha }$ the bounds of that lemma take this form near $w _ { \mathrm { s a d d l e } }$

Lemma H.1 (Equations of motion near the bisector saddle). Fix $\alpha \in ( 0 , \pi / 2 ]$ , and let $\nu _ { 0 }$ be as in Lemma G.2. There is $C _ { \mathrm { l o c a l } } \geq 1$ , depending only on $\alpha ,$ such that the following holds for every $d \geq 2$ Let $w ( 0 ) \in \Omega$ , and let $t \in [ 0 , T _ { \mathrm { m a x } } )$ be a time at which $z _ { 1 , 2 } > 0 > z _ { 2 , 2 }$ and

$$
| R - r _ { s } | + | \delta | + a + Y \leq \nu _ { 0 } r _ { s } .
$$

(H.1)

Then $r _ { s } / 2 \leq r _ { i } \leq 2 r _ { s }$ for i = 1, 2, and

$$
| \dot { a } - \mu _ { \alpha } a | \leq C _ { \operatorname { l o c a l } } \bigl ( | R - r _ { s } | + | \delta | + a + Y \bigr ) a ,\tag{H.2}
$$

$$
\frac { \operatorname { d } } { \operatorname { d }  t } Y ^ { 2 } \leq \big ( \mu _ { \alpha } + C _ { \operatorname { l o c a l } } ( | R - r _ { s } | + | \delta | + a + Y ) \big ) Y ^ { 2 } ,\tag{H.3}
$$

$$
| \dot { R } - ( r _ { s } - R ) | + | \dot { \delta } | \leq C _ { \operatorname { l o c a l } } ( a ^ { 2 } + Y ^ { 2 } ) .\tag{H.4}
$$

Proof of Lemma H.1. Let $C _ { \mathrm { b i s } }$ be the constant of Lemma G.2. We first check the hypotheses of that lemma. Since $\nu _ { 0 } \leq 1 / 8 ,   \mathrm { ( H . 1 ) }$ gives $7 r _ { s } / 8 \leq R \leq 9 r _ { s } / 8$ . If $R \geq r _ { s } ,$ then $a + Y + | \delta | \leq \nu _ { 0 } r _ { s } \leq \nu _ { 0 } R ;$ i f $R < r _ { s }$ , then $a + Y + | \delta | \leq \nu _ { 0 } r _ { s } - ( r _ { s } - R ) \leq \nu _ { 0 } R ,$ because $\nu _ { 0 } \leq 1$ . Hence the lemma applies. Its first claim gives $r _ { s } / 2 \leq 7 R / 8 \leq r _ { i } \leq 9 R / 8 \leq 2 r _ { s }$ , and its first bound, together with $R \geq 7 r _ { s } / 8$ , gives (H.4) whenever $C _ { \mathrm { l o c a l } } \geq 2 C _ { \mathrm { b i s } } / r _ { s } ^ { 2 }$

For the other two bounds, we compare the error terms of Lemma G.2 with $| R - r _ { s } | + | \delta | + a + Y$ Since $R \geq 7 r _ { s } / 8$ and $a + Y \leq r _ { s } / 8$

$$
\frac { a + Y } { R } + \frac { | \delta | } { R ^ { 2 } } + \frac { a ^ { 2 } + Y ^ { 2 } } { R ^ { 3 } } \leq \frac { 2 ( a + Y ) } { r _ { s } } + \frac { 2 | \delta | } { r _ { s } ^ { 2 } } + \frac { a + Y } { 4 r _ { s } ^ { 2 } } \leq 3 \big ( 1 + r _ { s } ^ { - 2 } \big ) \big ( | \delta | + a + Y \big ) ,
$$

where the last step uses $1 / r _ { s } \leq 1 + r _ { s } ^ { - 2 }$ . Moreover, 2 sin $( \alpha / 2 ) / ( \pi R ) = \mu _ { \alpha } r _ { s } / R ,$ and $\mu _ { \alpha } < 1$ by (G.3), so

$$
\Big | \frac { 2 \operatorname { s i n } ( \alpha / 2 ) } { \pi R } - \mu _ { \alpha } \Big | = \frac { \mu _ { \alpha } | R - r _ { s } | } { R } \leq \frac { 2 | R - r _ { s } | } { r _ { s } } \leq 2 \big ( 1 + r _ { s } ^ { - 2 } \big ) | R - r _ { s } | .
$$

Substituting these two bounds into the second and third bounds of Lemma G.2 gives (H.2) and (H.3) with $C _ { \mathrm { l o c a l } } : = 4 C _ { \mathrm { b i s } } ( 1 + r _ { s } ^ { - 2 } )$ , since $C _ { \mathrm { b i s } } \geq 1$ . This constant also satisfies the requirement above. ■

For each $\alpha   \in   ( 0 , \pi / 2 ]$ , with $\nu _ { 0 }$ and $C _ { \mathrm { l o c a l } }$ as in Lemma G.2 and Lemma H.1, we set $\zeta : =$ min $. \{ \nu _ { 0 } r _ { s } / 8 , \mu _ { \alpha } / ( 1 6 C _ { \operatorname { l o c a l } } ) \}$ and $\varepsilon _ { \mathrm { e n t r y } } : = \sqrt { 2 }   \zeta / 1 0 0$ , which depend only on α. This choice is made so that, whenever $| R - r _ { s } | + | \delta | + a + Y \leq 4 \zeta ,$ , the inequality (H.1) holds and (H.2) gives $\dot { a } \geq \mu _ { \alpha } a / 2$ Since $\nu _ { 0 } \leq 1 / 8$ , we have $\varepsilon _ { \mathrm { e n t r y } } < \zeta \leq r _ { s } / 6 4 = c _ { 0 }$ , so Lemma G.5 applies with this $\varepsilon _ { \mathrm { e n t r y } }$ . Below, $t _ { \mathrm { e n t r y } } ,   a _ { \mathrm { e } }$ and $q _ { \mathrm { e } }$ are as in that lemma.

Lemma H.2 (Escape from a neighborhood of the bisector saddle). Fix $\alpha \in ( 0 , \pi / 2 ]$ and $C \geq 1$ , and let $c _ { \mathrm { e n t r y } }$ and $C _ { \mathrm { e n t r y } }$ be the constants of Lemma $G . 5 \; f o r \; \alpha , \; C$ and <sup>ε</sup>entry. There is $\varepsilon _ { 0 } > 0 ,$ depending only on α and C, such that for every $\varepsilon   \in   ( 0 , \varepsilon _ { 0 } ]$ there is $c _ { \mathrm { p a s s } }   \in   \left( 0 , c _ { \mathrm { e n t r y } } \right]$ , depending only on $\alpha ,$ C and ε, with the following property. For every $d \geq 2$ and every initialization that satisfies the hypotheses of Lemma G.5 with $c _ { \mathrm { p a s s } }$ in place $of   c_{ entry }$ , the time $T _ { \varepsilon }$ is finite and

$$
\Big | T _ { \varepsilon } - t _ { \operatorname { e n t r y } } - \frac { 1 } { \mu _ { \alpha } } \operatorname { l o g } \frac { 1 } { a _ { \operatorname { e } } } \Big | \leq \frac { C _ { \operatorname { l o c a l } } + \operatorname { l o g } ( 4 / \varepsilon ) } { \mu _ { \alpha } } .\tag{H.5}
$$

Proof of Lemma H.2. We set $C _ { Y } \; : = \; 4 C _ { \mathrm { e n t r y } } e ^ { 4 C _ { \mathrm { l o c a l } } } , C _ { \delta } \; : = \; 8 ( C _ { \mathrm { e n t r y } } + C _ { \mathrm { l o c a l } } ( 1 + 2 C _ { Y } ) / \mu _ { \alpha } )$ and $\varepsilon _ { 0 } : = \zeta / ( 1 + 2 C _ { \delta } \zeta )$ . Then $C _ { \delta } \geq 1 6 C _ { \mathrm { l o c a l } }$ , since $C _ { Y } \geq 4$ and $\mu _ { \alpha } < 1$ , and, for $0 < \varepsilon \leq \varepsilon _ { 0 }$

$$
2 C _ { \delta } \varepsilon ^ { 2 } + \varepsilon \leq \zeta .\tag{H.6}
$$

We fix $\varepsilon \in ( 0 , \varepsilon _ { 0 } ]$ . Since $\mu _ { \alpha } < 1$ , we have $C _ { \operatorname { l o c a l } } \zeta \leq \mu _ { \alpha } / 1 6 < 1 / 1 6 ;$ as $C _ { \mathrm { l o c a l } } \geq 1$ , also $\varepsilon \leq \zeta < 1 / 1 6$ We choose $c _ { \mathrm { p a s s } } \in ( 0 , c _ { \mathrm { e n t r y } } ]$ so small that

$$
\beta : = 2 C _ { \operatorname { e n t r y } } c _ { \operatorname { p a s s } } ^ { 1 - \mu _ { \alpha } } \leq \operatorname* { m i n } \Bigl \{ \frac { \varepsilon } { 8 C _ { Y } } , \frac { \zeta } { 2 C _ { \delta } } , \frac { \zeta ^ { 2 } } { 8 C _ { Y } } \Bigr \} .
$$

Now let $d \geq 2$ , and consider an initialization that satisfies the hypotheses of Lemma G.5 with $c _ { \mathrm { p a s s } }$ in place of $c _ { \mathrm { e n t r y } }$ . Since $c _ { \mathrm { p a s s } } \leq c _ { \mathrm { e n t r y } }$ , that lemma applies, and $\varepsilon _ { \mathrm { i n i t } } \leq c _ { \mathrm { p a s s } }$ . The first inequality in (G.15) gives $r _ { \operatorname { i n i t } } \leq r _ { \operatorname { i n i t } } \sqrt { d } \leq c _ { \operatorname { p a s s } } \leq 1$ , and $c _ { \mathrm { p a s s } } \leq c _ { \mathrm { p a s s } } ^ { 1 - \mu _ { \alpha } } \leq \beta / 2$ . Since $a _ { \mathrm { i n i t } } \leq r _ { 1 } ( 0 ) + r _ { 2 } ( 0 ) = 2 r _ { \mathrm { i n i t } }$ (G.16) gives $a _ { \mathrm { e } }   \leq   2 C _ { \mathrm { e n t r y } } r _ { \mathrm { i n i t } } ^ { 1 - \mu _ { \alpha } }   \leq   \beta$ and s $\textstyle \operatorname* { s u p } _ { 0 \leq t \leq t _ { \mathrm { e n t r y } } } N _ { \perp } ( t )   +   q _ { \mathrm { e } } \log ( 1 / a _ { \mathrm { e } } )   \leq   C _ { \mathrm { e n t r y } } \varepsilon _ { \mathrm { i n i t } } ^ { 1 - \mu _ { \alpha } }   \leq   \beta / 2$ Since $\beta \leq \varepsilon / ( 8 C _ { Y } ) < 1 / e$ , we have $\log ( 1 / a _ { \mathrm { e } } ) \geq \overline { { 1 } }$ . Hence

$$
a _ { \operatorname { e } } \leq \beta , \qquad r _ { \operatorname* { i n i t } } \sqrt { d } \leq \frac { \beta } { 2 } , \qquad q _ { \operatorname { e } } \leq q _ { \operatorname { e } } \operatorname { l o g } \frac { 1 } { a _ { \operatorname { e } } } \leq \frac { \beta } { 2 } , \qquad \operatorname* { s u p } _ { 0 \leq t \leq t _ { \operatorname { e n t r y } } } N _ { \perp } ( t ) \leq \frac { \beta } { 2 } .\tag{H.7}
$$

By (G.16), $\begin{array} { r } { Y ( t _ { \mathrm { e n t r y } } ) ^ { 2 } \leq C _ { \mathrm { e n t r y } } r _ { \mathrm { i n i t } } \sqrt { d }   a _ { \mathrm { e } } } \end{array}$ and $| \delta ( t _ { \mathrm { e n t r y } } ) | \leq C _ { \mathrm { e n t r y } } q _ { \mathrm { e } }$ . Since the distance from $( w _ { 1 } , w _ { 2 } )$ to $\mathcal { C } _ { c _ { 0 } }$ is at most $\varepsilon _ { \mathrm { e n t r y } }$ at $t _ { \mathrm { e n t r y } } ,   ( \mathrm { G . 1 4 } )$ gives $| \dot { R ( t _ { \mathrm { e n t r y } } ) } - r _ { s } | \stackrel { \cdot } { \leq } \varepsilon _ { \mathrm { e n t r y } } / \sqrt { 2 } = \zeta / 1 0 0$

By (G.2), $z _ { 1 , 2 } > 0 > z _ { 2 , 2 }$ on $[ 0 , T _ { \mathrm { m a x } } )$ , so Lemma H.1 applies wherever (H.1) holds. Let $\tau$ be the supremum of the times $t \in [ t _ { \mathrm { e n t r y } } , T _ { \mathrm { m a x } } )$ such that, on $\left[ t _ { \mathrm { e n t r y } } , t \right]$ , we have $a < 2 \varepsilon$ , the inequality (H.1) holds strictly, and

$$
Y ^ { 2 } < C _ { Y } r _ { \operatorname * { i n i t } } \sqrt { d } \: a , \qquad | \delta | < C _ { \delta } ( q _ { \operatorname * { e } } + a ^ { 2 } ) , \qquad | R - r _ { s } | < \zeta , \qquad \int _ { t _ { \operatorname * { e n t r y } } } ^ { t } | R ( u ) - r _ { s } | \operatorname { d } u < 1 .\tag{H.8}
$$

These conditions hold at $t _ { \mathrm { e n t r y } } \mathrm { : ~ } a _ { \mathrm { e } } \leq \beta < 2 \varepsilon$ ; the first two inequalities follow from the bounds at $t _ { \mathrm { e n t r y } }$ above, because $C _ { Y } , C _ { \delta } > C _ { \operatorname { e n t r y } } ;$ and $| R ( t _ { \mathrm { e n t r y } } ) - r _ { s } | \leq \zeta / 1 0 0$ . Moreover, by (H.7) and the choice of $\beta ,$ we have $C _ { \mathrm { e n t r y } } q _ { \mathrm { e } } \leq C _ { \delta } \beta / 1 6 \leq \zeta / 3 2 ,   a _ { \mathrm { e } } \leq \zeta / 3 2$ and $\widetilde { Y ( t _ { \mathrm { e n t r y } } ) ^ { 2 } } \leq C _ { \mathrm { e n t r y } } \beta ^ { 2 } / 2 \leq C _ { Y } \beta / 8 \leq \zeta ^ { 2 } / 6 4$ , so the left side of (H.1) is less than $\zeta < \nu _ { 0 } r _ { s }$ at $t _ { \mathrm { e n t r y } }$ . Hence $\tau > t _ { \mathrm { e n t r y } }$

We now show that, on $\left[ t _ { \mathrm { e n t r y } } , \tau \right)$ , each of these conditions other than $a < 2 \varepsilon$ holds with room to spare. On this interval, $a   <   2 \varepsilon   \leq   1$ , so (H.7) and (H.8) give $Y ^ { 2 }   \leq   C _ { Y } \beta   \leq   \zeta ^ { 2 } / 8$ and $| \delta | \leq$ $C _ { \delta } \beta / 2 { + } 4 C _ { \delta } \varepsilon ^ { 2 }$ . Since $C _ { \delta } \beta / 2 \leq \zeta / 4$ and, by (H.6), $4 C _ { \delta } \varepsilon ^ { 2 } { + } 2 \varepsilon \leq 2 \zeta$ , it follows that $\lvert R { - } r _ { s } \rvert { + } \lvert \delta \rvert { + } a { + } Y \leq$ $\zeta + ( \zeta / 4 + 2 \zeta ) + \zeta / 2 \leq 4 \zeta$ . Since $1 6 C _ { \mathrm { l o c a l } } \zeta \leq \mu _ { \alpha }$ , (H.2) gives

$$
\dot { a } \geq \frac { \mu _ { \alpha } } { 2 } a \qquad \mathrm { o n ~ } [ t _ { \mathrm { e n t r y } } , \tau ) .\tag{H.9}
$$

Hence $a$ is strictly increasing, and $\mathrm { d } t \leq 2 \mathrm { d } a / ( \mu _ { \alpha } a )$ . Changing the variable of integration from t to $a ,$ and using $a \leq 1$ and $Y ^ { 2 } \leq C _ { Y } r _ { \mathrm { i n i t } } { \sqrt { d } }   a$ , we obtain, for $t _ { \mathrm { e n t r y } } \leq t < \tau$ ,

$$
\begin{aligned}t - t_{ entry } & \leq \frac{2}{\mu_{\alpha}} \log \frac{1}{a_{ e }}, \qquad \int_{t_{ entry }}^{t} a    d u \leq \frac{2a(t)}{\mu_{\alpha}}, \qquad \int_{t_{ entry }}^{t} a^2    d u \leq \frac{a(t)^2}{\mu_{\alpha}}, \\\int_{t_{ entry }}^{t} Y^2    d u & \leq \frac{2C_Y}{\mu_{\alpha}} r_{ limit } \sqrt{d}   a(t), \qquad \int_{t_{ entry }}^{t} Y    d u \leq \frac{4}{\mu_{\alpha}} \big(C_Y r_{ limit } \sqrt{d}   a(t)\big)^{1/2}.\end{aligned}\tag{H.10}
$$

Integrating (H.4) and using (H.10) together with $r _ { \mathrm { i n i t } } { \sqrt { d } }   a \leq r _ { \mathrm { i n i t } } { \sqrt { d } } \leq q _ { \mathrm { e } }$ , we obtain

$$
| \delta ( t ) | \leq C _ { \operatorname { e n t r y } } q _ { \operatorname { e } } + \frac { C _ { \operatorname { l o c a l } } } { \mu _ { \alpha } } \big ( a ( t ) ^ { 2 } + 2 C _ { Y } r _ { \operatorname { i n i t } } \sqrt { d } \thinspace a ( t ) \big ) \leq \frac { C _ { \delta } } { 8 } \big ( q _ { \operatorname { e } } + a ( t ) ^ { 2 } \big ) .
$$

By (H.8), (H.10) and (H.7),

$$
\int _ { t _ { \operatorname { e n t r y } } } ^ { t } ( | \delta | + a + Y ) \operatorname { d }  u \leq \frac { 1 } { \mu _ { \alpha } } \Big ( 2 C _ { \delta } q _ { \operatorname { e } } \operatorname { l o g } \frac { 1 } { a _ { \operatorname { e } } } + C _ { \delta } a ( t ) ^ { 2 } + 2 a ( t ) + 4 \big ( C _ { Y } \beta \big ) ^ { 1 / 2 } \Big ) \leq \frac { 1 3 \zeta } { 2 \mu _ { \alpha } } < \frac { 1 } { 2 } ,
$$

where we used $\begin{array} { l l } { C _ { \delta } \beta \leq \zeta / 2 , \thinspace 4 C _ { \delta } \varepsilon ^ { 2 } + 4 \varepsilon \leq 4 \zeta , \thinspace ( C _ { Y } \beta ) ^ { 1 / 2 } \leq \zeta / 2 } \\ \end{array}$ and $1 6 \zeta \leq \mu _ { \alpha }$ . Since $a > 0 ,   Y ^ { 2 } / a$ is continuously differentiable, and (H.2) and (H.3) give

$$
\frac { \operatorname { d } } { \operatorname { d } } \frac { Y ^ { 2 } } { a } \leq 2 C _ { \operatorname { l o c a l } } \bigl ( | R - r _ { s } | + | \delta | + a + Y \bigr ) \frac { Y ^ { 2 } } { a } .
$$

By Grönwall’s inequality, the last integral bound and the bound $\begin{array} { r } { \int _ { t _ { \mathrm { e n t r y } } } ^ { t } \left| R - r _ { s } \right| \mathrm { d } u < 1 } \end{array}$ , we obtain

$$
\frac { Y ( t ) ^ { 2 } } { a ( t ) } \leq \frac { Y ( t _ { \operatorname { e n t r y } } ) ^ { 2 } } { a _ { \operatorname { e } } } e ^ { 3 C _ { \operatorname { l o c a l } } } \leq C _ { \operatorname { e n t r y } } e ^ { 3 C _ { \operatorname { l o c a l } } } r _ { \operatorname { i n i t } } \sqrt { d } < \frac { C _ { Y } } { 4 } r _ { \operatorname { i n i t } } \sqrt { d } .
$$

Applying the variation-of-constants formula to $\begin{array} { r } { \frac { \mathrm { d } } { \mathrm { d } t } ( R - r _ { s } ) = - ( R - r _ { s } ) + ( \dot { R } - ( r _ { s } - R ) ) } \end{array}$ and using (H.4), we obtain

$$
| R ( t ) - r _ { s } | \leq e ^ { - ( t - t _ { \operatorname { e n t r y } } ) } \frac { \zeta } { 1 0 0 } + C _ { \operatorname { l o c a l } } \int _ { t _ { \operatorname { e n t r y } } } ^ { t } e ^ { - ( t - u ) } \bigl ( a ( u ) ^ { 2 } + Y ( u ) ^ { 2 } \bigr ) \operatorname { d } u \leq \frac { \zeta } { 1 0 0 } + C _ { \operatorname { l o c a l } } \bigl ( 4 \varepsilon ^ { 2 } + C _ { Y } \beta \bigr ) < \frac { \zeta } { 2 } ,
$$

because $3 2 C _ { \mathrm { l o c a l } } \varepsilon ^ { 2 }   \leq   2 C _ { \delta } \varepsilon ^ { 2 }   \leq   \zeta$ and $C _ { \mathrm { l o c a l } } C _ { Y } \beta   \leq   C _ { \mathrm { l o c a l } } \zeta ^ { 2 } / 8   \leq   \zeta / 1 2 8$ . Integrating the middle expression over $[ t _ { \mathrm { e n t r y } } , t ]$ and exchanging the order of integration, we find in the same way

$$
\int _ { t _ { \operatorname { o u t r y } } } ^ { t } \left| R ( u ) - r _ { s } \right| \operatorname { d }  u \leq \frac { \zeta } { 1 0 0 } + \frac { C _ { \operatorname { l o c a l } } } { \mu _ { \alpha } } \big ( a ( t ) ^ { 2 } + 2 C _ { Y } r _ { \operatorname { i n i t } } \sqrt { d } \thinspace a ( t ) \big ) \leq \frac { \zeta } { 1 0 0 } + \frac { C _ { \operatorname { l o c a l } } } { \mu _ { \alpha } } \big ( 4 \varepsilon ^ { 2 } + 2 C _ { Y } \beta \big ) < \frac { 1 } { 2 } ,
$$

by the same two bounds and $1 6 \zeta \leq \mu _ { \alpha }$ . Finally, with the bounds just proved,

$$
| R - r _ { s } | + | \delta | + a + Y \leq \frac { \zeta } { 2 } + \Big ( \frac { C _ { \delta } \beta } { 1 6 } + \frac { C _ { \delta } } { 2 } \varepsilon ^ { 2 } + 2 \varepsilon \Big ) + \frac { \zeta } { 2 } \leq \frac { \zeta } { 2 } + \Big ( \frac { \zeta } { 3 2 } + 2 \zeta \Big ) + \frac { \zeta } { 2 } < \frac { \nu _ { 0 } r _ { s } } { 2 } .
$$

These bounds are stronger than the conditions defining $\tau ,$ other than $a < 2 \varepsilon$ . By Lemma H.1, also $r _ { s } / 2 \leq r _ { i } \leq 2 r _ { s }$ on $\left[ t _ { \mathrm { e n t r y } } , \tau \right)$ , and (H.9) gives $\tau - t _ { \operatorname { e n t r y } } \leq ( 2 / \mu _ { \alpha } ) \operatorname { l o g } ( 2 \varepsilon / a _ { \operatorname { e } } )$ . If $\tau = T _ { \mathrm { m a x } } .$ , the solution would stay in a compact subset of Ω on a bounded interval, which Lemma A.1 excludes. Hence $\tau < T _ { \mathrm { m a x } }$ . By continuity the stronger bounds hold at $\tau ,$ so $a ( \tau ) = 2 \varepsilon$

Since $a _ { \mathrm { e } } \leq \beta < \varepsilon / 4$ , there is a first time $t _ { - } \in ( t _ { \mathrm { e n t r y } } , \tau )$ at which $a = \varepsilon / 4$ . On $\left[ t _ { \mathrm { e n t r y } } , t _ { - } \right]$ , the bound for $Y ^ { 2 } / a$ and $C _ { Y } \beta \leq \varepsilon / 8$ give $Y ^ { 2 } \leq C _ { Y } \beta \varepsilon / 3 2 \leq \mathring ( \varepsilon / 1 6 ) ^ { 2 }$ , so $N _ { \perp } \leq a + Y \leq 5 \varepsilon / 1 6$ . Together with (H.7), this shows that $N _ { \perp } < \varepsilon$ on $[ 0 , t _ { - } ]$ , so $$T _ { \varepsilon } \geq t _ { - } . \mathrm { ~ A t } \: \tau$$ , we have $N _ { \perp } ^ { 2 } \geq z _ { 1 , 2 } ^ { 2 } + z _ { 2 , 2 } ^ { 2 } \stackrel { \cdot } { \geq } a ^ { 2 } / 2 \stackrel { \cdot } { = } 2 \varepsilon ^ { 2 }$ so $T _ { \varepsilon } \leq \tau < \infty$

It remains to estimate t− and τ . By (H.2) and the integral bounds above, $\begin{array} { r } { \int _ { t _ { \mathrm { e n t r y } } } ^ { \tau } \left| \dot { a } / a - \mu _ { \alpha } \right| \mathrm { d } u \leq } \end{array}$ $C _ { \mathrm { l o c a l } }$ . Since $a ( t _ { - } ) = \varepsilon / 4$ and $a ( \tau ) = 2 \varepsilon$ , it follows that

$$
\frac { 1 } { \mu _ { \alpha } } \Bigl ( \operatorname { l o g } \frac { \varepsilon } { 4 } - C _ { \operatorname { l o c a l } } \Bigr ) \leq t _ { - } - t _ { \operatorname { e n t r y } } - \frac { 1 } { \mu _ { \alpha } } \operatorname { l o g } \frac { 1 } { a _ { \operatorname { e } } } \leq \tau - t _ { \operatorname { e n t r y } } - \frac { 1 } { \mu _ { \alpha } } \operatorname { l o g } \frac { 1 } { a _ { \operatorname { e } } } \leq \frac { 1 } { \mu _ { \alpha } } \bigl ( \operatorname { l o g } ( 2 \varepsilon ) + C _ { \operatorname { l o c a l } } \bigr ) .
$$

As $t _ { - } \leq T _ { \varepsilon } \leq \tau$ and log $( 2 \varepsilon ) < 0$ , this proves (H.5).

Proof of Theorem $4 . 8 .$ Let $\varepsilon _ { 0 }$ be as in Lemma H.2 for the given α and C, fix $\varepsilon \in ( 0 , \varepsilon _ { 0 } ]$ , and let $c _ { \mathrm { p a s s } }$ be as in that lemma. We show that the theorem holds with $c : = c _ { \mathrm { p a s s } } / 2$ (so that $c < 1 )$ and

$$
K : = C _ { \operatorname { e n t r y } } + \frac { C _ { \operatorname { l o c a l } } + \operatorname { l o g } ( 4 / \varepsilon ) + \operatorname { l o g } C _ { \operatorname { e n t r y } } } { \mu _ { \alpha } } ,
$$

which depend only on $\alpha ,   C$ and ε. Let $d \geq 2$ , and consider an initialization as in the theorem. Exchanging the two students if necessary, we may assume that $z _ { 1 , 2 } ( 0 ) > 0 > z _ { 2 , 2 } ( 0 )$ ; this changes none of $T _ { \varepsilon } ,   r _ { \mathrm { i n i t } }$ and $a _ { \mathrm { i n i t } }$ . Since $c \leq c _ { \mathrm { p a s s } }$ , the initialization then satisfies the hypotheses of Lemma G.5 with $c _ { \mathrm { p a s s } }$ in place of $c _ { \mathrm { e n t r y } }$ . By Lemma H.2, $T _ { \varepsilon }$ is finite and satisfies (H.5). By Lemma G.5, $0 \leq t _ { \mathrm { e n t r y } } \leq C _ { \mathrm { e n t r y } }$ , and (G.16) gives $| \operatorname { l o g } ( 1 / a _ { \operatorname { e } } ) - \operatorname { l o g } ( r _ { \operatorname { i n i t } } ^ { \mu _ { \alpha } } / a _ { \operatorname { i n i t } } ) | \leq \operatorname { l o g } C _ { \operatorname { e n t r y } }$ . These three bounds give $| T _ { \varepsilon } - \mu _ { \alpha } ^ { - 1 } \log ( r _ { \mathrm { i n i t } } ^ { \mu _ { \alpha } } / a _ { \mathrm { i n i t } } ) | \leq K$ ■