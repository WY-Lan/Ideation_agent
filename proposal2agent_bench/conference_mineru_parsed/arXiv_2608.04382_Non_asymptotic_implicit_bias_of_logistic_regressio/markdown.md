# Non-asymptotic implicit bias of logistic regression at early-stage gradient descent dynamics

Han Bao The Institute of Statistical Mathematics Tohoku University RIKEN AIP bao.han@ism.ac.jp

August 6, 2026

## Abstract

Gradient descent has been of particular interest in modern machine learning beyond sole focus on optimization. Implicit bias emerging from optimization, though not being encoded by the learning objective, often prevents from overfitting to spurious patterns. A typical instance is the max-margin implicit bias of a linear classifier, widely established for exponentially tailed loss functions. Even after having a given dataset separated, the parameter vector continues to evolve towards the max-margin direction asymptotically along the gradient descent dynamics. This phenomenon corroborates a frequent empirical observation of “train longer, generalize better.” However, the max-margin convergence is an asymptotic phenomenon, and what is worse, this asymptotic convergence rate is significantly slower than pure convex optimization. Even so, the parameter vector along gradient descent dynamics commonly correlates with the max-margin direction positively (though not exactly) within considerably fewer iterations than the asymptotic rate. By shedding another light on this classical problem, this work aims to understand the mechanism of this early-stage alignment phenomenon. Our theoretical results demonstrate that the parameter vector weakly aligns with the max-margin direction within $O ( \exp ( \exp ( - \delta ) ) )$ iterations, where $\delta > 0$ is the permissible alignment error, which is shown to be tight. By tracking the radial and tangential flows, our proof operates on the alignment dynamics directly with dataset geometry and gets rid of the asymptotic expansion, which is a key insight to establishing faster weak alignment.

## 1 Introduction

We consider gradient descent with a binary linear classifier $f _ { \mathbf { w } } \colon \mathbf { x } \mapsto \langle \mathbf { w } , \mathbf { x } \rangle$ , defined by a parameter vector $\mathbf { w } \in \mathbb { R } ^ { d }$ . Let $\ell : \mathbb { R } \to \mathbb { R } _ { \geq 0 }$ be a convex nonincreasing loss function, typically the logistic or exponential losses, measuring the margin at a given input. By introducing the training risk $\begin{array} { r } { L ( \mathbf { w } ) : = n ^ { - 1 } \sum _ { i = 1 } ^ { n } \ell ( \langle \mathbf { w } , y _ { i } \mathbf { x } _ { i } \rangle ) } \end{array}$ over a training dataset $\mathcal { S } : = \{ ( \mathbf { x } _ { i } , y _ { i } ) \} _ { i = 1 } ^ { n }$ , gradient descent recursively operates by

$$
\mathbf { w } ( t + 1 ) : = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) ) , \quad \mathrm { f o r } t = 0 , 1 , 2 , \ldots ,
$$

where $\eta > 0$ is a fixed stepsize. During the last decade, it has been shown that gradient descent asymptotically leads the parameter direction $\mathbf { w } ( t ) / \| \mathbf { w } ( t ) \|$ to the max-margin direction $\mathbf { u } _ { * } \in \mathbb { S } ^ { d - 1 }$ of the dataset S. This is known as the implicit bias of gradient descent, which means that the max-margin convergence takes place even though the risk minimization problem does not apparently encode it. The max-margin implicit bias has been proven by Soudry et al. [28] under the linear separability condition, and extended to non-separable scenarios [12]. The max-margin convergence has implications on test performance through margin-based generalization bounds [15, 27, 26] and robustness to input perturbation [36], rendering it practically relevant. However, the asymptotic alignment is notoriously slow, at a rate of $\widetilde { O } ( 1 / \log ^ { 2 } t )$ , which is unsatisfactory when compared with the standard $O ( 1 / t )$ optimization convergence rate of gradient descent on convex smooth functions. This slow parameter alignment cannot be improved unless an aggressively large stepsize is used [20], approaching normalized gradient descent. Yet, can we expect faster parameter alignment for gradient descent in any sense?

Consider the numerical simulation in Figure 1, where gradient descent is run for two distinct training datasets, one of which has a large margin (the left figure) and the other has a smaller margin (the right figure). Denote $\mathbf { u } ( t ) : = \mathbf { w } ( t ) / \| \mathbf { w } ( t ) \|$ the tangential component of $\mathbf { w } ( t )$ . In either case, the radial component $\| \mathbf { w } ( t ) \|$ exhibits slow growth, yet the parameter alignment $\langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \rangle$ grows much more rapidly. This is additionally demonstrated by both parameter trajectories, where the tangential component $\mathbf { u } ( t )$ is attracted to the max-margin direction $\mathbf { u } _ { * }$ (the black arrow) within a remarkably short period, shown by the darker blue dots. Readers may also refer to the unnormalized parameter trajectories shown in Appendix F to clearly see this transient behavior. Whereas the theoretical alignment rate is $\langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \rangle = 1 - \widetilde { O } ( 1 / \operatorname { l o g } ^ { 2 } t )$ [28], this asymptotic analysis may not capture well the early-stage behavior.

![](images/page_1_image_0.jpg)

Figure 1: Simulation of gradient descent running with the exponential loss $\ell _ { \exp } ( m ) : = \exp ($ −m): (Left) a training dataset with larger margin; (Right) a training dataset with smaller margin. Each shows time evolution of the training risk $L ( \mathbf { w } ( t ) )$ , the radial $\| \mathbf { w } ( t ) \|$ , the parameter alignment ⟨u(t), u∗⟩ (where $\mathbf { u } ( t ) : = \mathbf { w } ( t ) / \| \mathbf { w } ( t ) \| )$ ), and the tangential trajectory (i.e., the trajectory of the normalized parameter u(t)) in the loss landscape. In the loss landscapes, the dots are the tangential component $\mathbf { u } ( t )$ and darker and lighter colors indicate earlier and later $t ,$ respectively; u(t) are plotted every 70 and 50 iteration for the left and right cases, respectively; the black and yellow arrows indicate the max-margin direction u∗ and the last parameter $\mathbf { w } ( T )$ respectively. In Appendix F, the unnormalized parameter trajectories $\mathbf { w } ( t )$ are additionally shown, as well as the quantitative alignment time. The detailed simulation setup is shown there, too. Key observation: compared with the radial growth ∥w(t)∥, the parameter alignment $\langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \rangle$ saturates significantly faster, which can also be shown in the parameter trajectory since the tangential trajectory is swept within the early stage, depicted by the darker dots.

The aim of this paper is to characterize this early-stage parameter dynamics, bringing forth a deeper understanding of the gradient descent path. Specifically, our main result rigorously proves that it only takes $O ( \exp ( \exp ( - \delta ) ) )$ time to achieve weak alignment $\langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \rangle \geq 1 - \delta$ This fast convergence is guaranteed only for moderately but not arbitrarily small $\delta = O ( 1 )$ typically up to $\delta \sim 1 - \sqrt { \gamma }$ depending on the dataset margin $\gamma ,$ which is slightly and non-trivially better than the classical perceptron guarantee $\delta = 1 - \gamma [ 2 1 ]$ In this sense, we call this weak alignment, contrasted with perfect alignment to guarantee the asymptotic closeness of $\mathbf { u } ( t )$ to the max-margin direction $\mathbf { u } _ { * }$ . We argue that weak alignment is the right notion and necessary compromise to characterize the fast early-stage dynamics observed in Figure 1, by showing the doubly-exponential time is tight.

## 1.1 Setup

We write $a _ { t } \lesssim b _ { t }$ if there exists an absolute constant $C > 0$ such that $a _ { t } \leq C b _ { t }$ for all t. In this paper, $\| \cdot \|$ denotes the ℓ2-norm unless otherwise noted. The unit hypersphere embedded in $\mathbb { R } ^ { d }$ is written as $\left[ \mathbb { S } ^ { \bar { d } - 1 } \right.$ . The identity matrix is written as I. The probability simplex is written as $\Delta ^ { n - 1 } : = \{ \mathbf { p } \in \mathbb { R } ^ { n } \mid \langle \mathbf { p } , \mathbf { 1 } \rangle = 1 \}$ , where $\mathbf { 1 } : = [ 1 , 1 , \ldots , 1 ] ^ { \top } \in \mathbb { R } ^ { n }$ . Define $P _ { \mathbf { v } } ^ { \perp } \in \mathbb { R } ^ { d \times d }$ the projection operator onto the orthogonal complement to the subspace span $\mathbf { \nabla } _ { \mathbf { \nabla } } ( \mathbf { v } ) \subseteq \mathbb { R } ^ { d }$ , namely, $P _ { \mathbf { v } } ^ { \perp } : = I - \mathbf { v } \mathbf { v } ^ { \top }$ . Similarly, $P _ { \mathbf { v } } : = \mathbf { v } \mathbf { v } ^ { \top }$ denotes the subspace projection onto span(v). The training dataset $\begin{array} { r } { \mathcal { S } : = \{ ( \mathbf { x } _ { i } , y _ { i } ) \} _ { i = 1 } ^ { n } \subseteq \mathbb { R } ^ { d } \times \{ \pm 1 \} } \end{array}$ satisfies $\| \mathbf { x } _ { i } \| \leq 1$ for each $i \in [ n ]$ . We consider linear classifiers trained with the unregularized empirical risk minimization:

$$
\operatorname* { m i n } _ { \mathbf { w } \in \mathbb { R } ^ { d } } L ( \mathbf { w } ) : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \ell ( \langle \mathbf { w } , \mathbf { z } _ { i } \rangle ) ,
$$

where $\mathbf { z } _ { i } : = y _ { i } \mathbf { x } _ { i }$ (satisfying $\| \mathbf { z } _ { i } \| \leq 1 )$ and $\ell : \mathbb { R } \to \mathbb { R } _ { \geq 0 }$ is a loss function. The data points are represented by a matrix $Z \in \mathbb { R } ^ { d \times n }$ storing each $\mathbf { z } _ { i }$ in the column-wise order. Throughout this paper, we focus on the exponential loss $\ell ( m ) : = e ^ { - m }$ to simplify the analysis; yet we believe that the extension to exponentiallytailed loss functions is possible with more algebra. The training risk is minimized via gradient descent $\mathbf { w } ( t + 1 ) = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ with a fixed stepsize $\eta > 0$ throughout training. If we fix t and there is no confusion for a moment, we occasionally drop the t-dependency for notational simplicity. For the dataset S,

let us consider the max-margin problem:

$$
\min_{\mathbf{w} \in \mathbb{R}^d} \frac{1}{2} \|\mathbf{w}\|^2 \quad  s.t.  \quad \langle \mathbf{w}, \mathbf{z}_i \rangle \geq 1 \quad  for   i \in [n],\tag{1}
$$

and denote $\mathbf { w } _ { * } \in \mathbb { R } ^ { d }$ the max-margin solution to (1) and $\mathbf { u } _ { * } : = \mathbf { w } _ { * } / \| \mathbf { w } _ { * } \| \in \mathbb { S } ^ { d - 1 }$ the max-margin direction. Correspondingly, we decompose the parameter w $\boldsymbol { \tau } ( t ) = \boldsymbol { r } ( t ) \cdot \mathbf { u } ( t )$ into the radial component $r ( t ) : = \| \mathbf { w } ( t ) \|$ and tangential component $\mathbf { u } ( t ) : = \mathbf { w } ( t ) / r ( t ) \in \mathbb { S } ^ { d - 1 }$ . We focus on the linearly separable case throughout the paper, where the max-margin problem (1) has a feasible point and u<sub>∗</sub> gives its direction.

Assumption 1. The dataset S is linearly separable with a positive margin $\gamma > 0 ,$ , namely, we have $\langle \mathbf { u } _ { * } , \mathbf { z } _ { i } \rangle \geq \gamma$ for all $i \in [ n ]$

Under the above setup, we focus on the tangential alignment: $V ( t ) : = 1 - \langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \rangle \in [ 0 , 2 ]$

## 1.2 Related work

In the era of overparametrized models, classical statistical generalization is too pessimistic [37], and optimization and loss landscapes lead to better generalization by stabilizing learning trajectories in a long run [11, 17], which inspires the study of implicit bias, questioning which solution an optimizer eventually converges to. Classically, Soudry et al. [28] reveals under the same setup as Section 1.1 that gradient descent dynamics asymptotically leads the linear parameter to the max-margin direction induced by the $\ell _ { \mathrm { 2 ^ { - } n o r m } }$ , which is a prototypical expression of implicit bias. Indeed, a similar max-margin implicit bias is classical for the regularization path [24]. Yet the convergence rate $V ( t ) = \widetilde { O } ( 1 / \log ^ { 2 } t )$ is shown to be tight, fundamentally limiting the max-margin implicit bias as an asymptotic behavior. This slow behavior motivates our work, and we review it in detail in Section 1.3. The max-margin implicit bias has been extended to non-separable datasets [12], convolutional networks [10], general loss functions [9, 20, 14, 23], homogeneous networks [13, 18], and transformers [29]. In contrast, implicit bias has been generalized for other optimizers, including Adam [38], AdamW [35], steepest descent [30], mirror descent [16], and spectral descent [7], which typically leads to the max-margin direction with a different norm from $\| \cdot \| _ { 2 }$ . In functional spaces, we can view implicit bias as linear spline interpolation from the variational perspective [25, 22, 2]. Moreover, the implicit bias can be used to describe feature learning [33, 32], where different initialization leads to implicit regularization enhancing feature selection.

The aforementioned studies on implicit bias are more or less “static” because their focus is an asymptotic solution of an optimizer. To better control the training schedule, understanding of optimizer’s dynamical behaviors matters. In feature-learning scenarios, two-stage dynamics are often observed: parameters seek signal directions in the first stage, and then the parameter norms grow to decrease the loss in the second stage [5, 4, 8]. This line of papers carefully characterizes the second-stage behavior to establish benign overfitting for two-layer neural networks; nevertheless, training points are already perfectly classified in the initial alignment stage. Less is known for linear classifiers, while we empirically observe a clear early-stage behavior. Recently, gradient descent dynamics of linear classifiers has been revisited with a large stepsize, where we observe a two-stage behavior even in the linear case [34, 19, 31, 3]. Therein the dynamics exhibits a two-stage behavior, the initial oscillation stage seeking an approximate max-margin direction, and the late stabilization stage to converge asymptotically. Our analysis is partially inspired by the two-stage behaviors of linear models with a large stepsize. More discussion is deferred to Section 5.

## 1.3 Review of asymptotic gradient descent dynamics

We review the implicit bias result by Soudry et al. [28] in this section to describe how the gradient descent dynamics exhibits an asymptotically slow motion. Consider the setup as in Section 1.1 with the linear separability (Assumption 1).

Theorem 2 (Soudry et al. [28]). For any stepsize $\eta < 1 / L ( \mathbf { w } ( 0 ) )$ and initialization $\mathbf { w } ( 0 )$ , the tangential parameter component u(t) following the gradient descent dynamics converges to the max-margin direction u<sub>∗</sub> defined via (1) asymptotically. The asymptotic convergence rates are given as follows:

$$
\begin{cases} { { R i s k ~ c o n v e r g e n c e } { : } } & { L ( \mathbf { w } ( t ) ) = O ( 1 / t ) ; } \\ { { R a d i a l ~ d i v e r g e n c e } { : } } & { r ( t ) = \Theta ( \operatorname { l o g } t ) ; } \\ { { T a n g e n t i a l ~ c o n v e r g e n c e } { : } } & { V ( t ) = \widetilde { O } ( 1 / \operatorname { l o g } ^ { 2 } t ) . } \\ \end{cases}
$$

Whereas the risk converges reasonably in $O ( 1 / t )$ as in typical convex smooth (but not strongly convex) optimization, the tangential component $\mathbf { u } ( t )$ converges to the max-margin direction u<sub>∗</sub> very slowly. The polylogarithmic rate is translated into the asymptotic tangential convergence time $t = T _ { \infty } = \widetilde { O } ( \exp ( \delta ^ { - 1 / 2 } ) )$

Here we briefly illustrate the proof sketch of the convergence rates to highlight obstacles that we need to overcome. The risk convergence and radial divergence are easy to see from our structural results in Lemma 4, which we show later in Section 2. Suppose that we have proven them and focus on the tangential convergence. Given the asymptotic convergence $\mathbf { u } ( t ) \rightarrow \mathbf { u } _ { * }$ and the radial divergence rate, we can write $\mathbf { w } ( t ) = \mathbf { u } _ { * } \log t + \pmb { \xi } ( t )$ with a vanishing remainder $\| \pmb{\xi}(t) \| = \stackrel{\cdots}{o} (\log t)$ . Then the tangential component $\mathbf { u } = \mathbf { w } / \| \mathbf { w } \|$ admits the following asymptotic expansion:

$$
\begin{aligned} { \mathbf { u } = \frac { \mathbf { w } } { \| \mathbf { w } \| } } & { { } = \frac { \mathbf { u } _ { * } + \mathbf { \xi } \cdot ( \operatorname { l o g } t ) ^ { - 1 } } { \sqrt { 1 + 2 \left\langle \mathbf { u } _ { * } , \mathbf { \xi } \right\rangle \cdot ( \operatorname { l o g } t ) ^ { - 1 } + \| \mathbf { \xi } \| ^ { 2 } ( \operatorname { l o g } t ) ^ { - 2 } } } } \\ { } & { { } = \left( \mathbf { u } _ { * } + \frac { \mathbf { \xi } } { \operatorname { l o g } t } \right) \left[ 1 - \frac { \left\langle \mathbf { u } _ { * } , \mathbf { \xi } \right\rangle } { \operatorname { l o g } t } + \frac { 3 \left\langle \mathbf { u } _ { * } , \mathbf { \xi } \right\rangle ^ { 2 } - \| \mathbf { \xi } \| ^ { 2 } } { 2 \operatorname { l o g } ^ { 2 } t } - O \left( \frac { 1 } { \operatorname { l o g } ^ { 3 } t } \right) \right] } \\ { } & { { } = \mathbf { u } _ { * } + P _ { \mathbf { u } _ { * } } ^ { \perp } \mathbf { \xi } \cdot ( \operatorname { l o g } t ) ^ { - 1 } - O ( 1 / \operatorname { l o g } ^ { 2 } t ) , } \\ \end{aligned}
$$

where we used the Taylor expansion $\begin{array} { r } { \frac { 1 } { \sqrt { 1 + x } }   =   1 - \frac { 1 } { 2 } x + \frac { 3 } { 8 } x ^ { 2 } + O ( x ^ { 3 } ) } \end{array}$ . By noting $\langle { \bf u } _ { * } , P _ { { \bf u } _ { * } } ^ { \perp } \pmb { \xi } \rangle   =   0$ , we have $\langle \mathbf { u } , \mathbf { u } _ { * } \rangle = 1 - O ( 1 / \log ^ { 2 } t )$ , where an additional polylogarithmic factor may arise under a pathological case. Thus, we verify the tangential convergence rate $V ( t ) = \widetilde { O } ( 1 / \log ^ { 2 } t )$

While being tight in large t, a caveat of this analysis is the application of the asymptotic expansion, and thus non-asymptotic factors are hidden in the remainder $O ( 1 / \log ^ { 2 } t )$ . Our subsequent analysis directly operates on the tangential alignment $V ( t )$ , instead of asymptotically expanding it.

## 2 Structural properties on radial and tangential flows

First, we consider the gradient flow $\dot { \mathbf { w } } ( t ) = - \nabla L ( \mathbf { w } ( t ) )$ to focus on the fundamental structure of the dynamics, where we use the same t to denote time instead of discrete steps with an abuse of notation. The dynamics decomposition (Lemma 3) and radial bounds (Lemma 4) are not technically novel, but we show their concise proofs to let readers better understand the preliminary. The discrete-time dynamics is analyzed later in Section 4 by controlling an extra discretization error via the stepsize choice. We initialize the parameter with $\| \mathbf { w } ( 0 ) \| = \rho$ for some $\rho > \gamma ^ { - 2 } \operatorname { l o g } L ( 0 ) .$ <sup>1</sup> Let us decompose the parameter dynamics into the radial and tangential components.

Lemma 3 (Radial/tangential flows). For $t \geq 0$ , the gradient flow $\dot { \mathbf { w } } ( t ) = - \nabla L ( \mathbf { w } ( t ) )$ can be decomposed as follows:

$$
\dot { r } ( t ) = - \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle , \qquad \dot { \mathbf { u } } ( t ) = - \frac { 1 } { r ( t ) } P _ { \mathbf { u } ( t ) } ^ { \perp } \nabla L ( \mathbf { w } ( t ) ) .\tag{2}
$$

Proof. We have by the product rule that $\dot { \mathbf { w } } = \dot { r } \mathbf { u } + r \dot { \mathbf { u } }$ . Taking the inner product with u on both sides and using $\| \mathbf { u } \| = 1$ and $\langle \mathbf { u } , \dot { \mathbf { u } } \rangle = 0$ (which follows from differentiating $\| \mathbf { u } \| ^ { 2 } = 1 )$ , we obtain

$$
\left\langle \mathbf { u } , { \dot { \mathbf { w } } } \right\rangle = { \dot { r } } \left\langle \mathbf { u } , \mathbf { u } \right\rangle + r \left\langle \mathbf { u } , { \dot { \mathbf { u } } } \right\rangle = { \dot { r } } .
$$

Since $\dot { \mathbf { w } } = - \nabla L ( \mathbf { w } )$ , this yields $\dot { r } = - \left\langle \mathbf { u } , \nabla L ( \mathbf { w } ) \right\rangle$

For the tangential flow, we rearrange the product rule to get

$$
\dot { \mathbf { u } } = \frac { 1 } { r } \big ( \dot { \mathbf { w } } - \dot { r } \mathbf { u } \big ) = \frac { 1 } { r } \big [ { - } \nabla L ( \mathbf { w } ) + \left\langle \mathbf { u } , \nabla L ( \mathbf { w } ) \right\rangle \mathbf { u } \big ] = - \frac { 1 } { r } \big ( I - \mathbf { u } \mathbf { u } ^ { \top } \big ) \nabla L ( \mathbf { w } ) = - \frac { 1 } { r } P _ { \mathbf { u } } ^ { \perp } \nabla L ( \mathbf { w } ) ,
$$

where we used $\mathbf { u } \mathbf { u } ^ { \top } \nabla L ( \mathbf { w } ) = \langle \mathbf { u } , \nabla L ( \mathbf { w } ) \rangle$ u.

Next, we provide upper and lower bounds on $L ( \mathbf { w } ( t ) )$ and $r ( t )$ . Hereafter, we frequently use the exponential weighting $\pmb { \alpha } ( t ) \in \Delta ^ { n - 1 }$ , where each data point $i \in [ n ]$ is weighted by $\begin{array} { r } { \alpha _ { i } ( t ) \dot { : = } \left. e ^ { - \langle \hat { \mathbf { w } ( t ) } , \mathbf { z } _ { i } \rangle } \right/ \sum _ { j } e ^ { - \langle \hat { \mathbf { w } ( t ) } , \mathbf { z } _ { j } \rangle } } \end{array}$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>This condition on ρ ensures that the polar decomposition exists: $\mathbf { u } ( 0 )$ is well-defined, and $r ( t ) > 0$ holds across $t > 0$ , which is indirectly shown in the proof of Theorem 10—the radial flow satisfies $\dot { r } ( t ) > \underline { { r } } = r ( T _ { 0 } )$ therein.</span></small>

Lemma 4 (Risk/radial bounds). For $t \geq 0$ , we have the following bounds:

$$
\begin{cases} { { R i s k ~ e s t i m a t e s : } } & { \frac { 1 } { L ( 0 ) ^ { - 1 } + t } \leq L ( \mathbf { w } ( t ) ) \leq \frac { 1 } { L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t } , } \\ { { R a d i a l ~ e s t i m a t e s : } } & { \rho - \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } ( 1 + L ( 0 ) \gamma ^ { 2 } t ) \leq r ( t ) \leq \rho + \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } ( 1 + L ( 0 ) \gamma ^ { 2 } t ) , } \\ { { R a d i a l ~ e s t i m a t e s ~ ( \mathit { r e f i n e d } ) : } } & { \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t ) \leq r ( t ) . } \\ \end{cases}
$$

Proof. We use $L ( t )$ as the shorthand of $L ( \mathbf { w } ( t ) )$ . First, we derive the upper bound of $L ( t )$ . By expanding $\| \nabla L ( t ) \|$ , we have

$$
\| \nabla L ( t ) \| = \frac { 1 } { n } \left\| \sum _ { i = 1 } ^ { n } e ^ { - \langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \rangle } \mathbf { z } _ { i } \right\| = L ( t ) \left\| \sum _ { i = 1 } ^ { n } \alpha _ { i } ( t ) \mathbf { z } _ { i } \right\| = L ( t ) \| Z \mathbf { \alpha } ( t ) \| \in [ \gamma L ( t ) , L ( t ) ] ,\tag{3}
$$

where $\gamma   \leq   |   \langle { \bf u } _ { * } , Z { \pmb \alpha } \rangle   |   \leq   \| Z { \pmb \alpha } \|   \leq   1$ is used. We often call the inequality $\gamma L   \leq   \| \nabla L \|   \leq   L$ in (3) the self-bounding property of a loss function. Readers should keep this in mind since we repeatedly use it. To derive the bounds of $L ( t )$ , we evaluate its time derivative

$$
\dot { L } ( t ) = - \frac { 1 } { n } \sum _ { i = 1 } ^ { n } e ^ { - \left\langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \right\rangle } \left\langle \dot { \mathbf { w } } ( t ) , \mathbf { z } _ { i } \right\rangle = - \| \nabla L ( t ) \| ^ { 2 } ,
$$

which together with (3) yields the differential inequality $- L ( t ) ^ { 2 } \leq \dot { L } ( t ) \leq - \gamma ^ { 2 } L ( t ) ^ { 2 }$ . After dividing all by $L ( t ) ^ { 2 }$ and integrating from 0 to $t ,$ we obtain the bounds of $L ( t )$

To derive the bounds of $r ( t )$ , we expand the radial flow in (2) as follows:

$$
\dot { r } ( t ) = - \left\langle \mathbf { u } ( t ) , \nabla L ( t ) \right\rangle = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } e ^ { - \left\langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \right\rangle } \left\langle \mathbf { u } ( t ) , \mathbf { z } _ { i } \right\rangle = L ( t ) \left\langle \mathbf { u } ( t ) , Z \mathbf { \alpha } ( t ) \right\rangle .
$$

Then we have the differential inequality $- L ( t ) \; \leq \; \dot { r } ( t ) \; \leq \; L ( t )$ where the Cauchy–Schwarz inequality $| \langle \mathbf { u } , Z \mathbf { \alpha } \rangle |   \leq   \| Z \mathbf { \alpha } \|   \leq   1$ is used. By plugging $\textstyle L ( t ) \: \leq \: \frac { 1 } { L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t }$ and integrating from 0 to t, we obtain the bounds of $r ( t )$

Finally, we derive the last lower bound of $r ( t )$ . Noting $\left\langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \right\rangle \; = \; r ( t ) \left\langle \mathbf { u } ( t ) , \mathbf { z } _ { i } \right\rangle \; \leq \; r ( t )$ , we have $L ( t ) \geq e ^ { - \overset { \leftrightarrow } { r } ( t ) }$ . Combining with $\begin{array} { l l } { L ( t ) \leq \frac { 1 } { L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t } , } \\ \end{array}$ we have $r ( t ) \geq \log ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t )$ □

The radial estimate $\begin{array} { r } { r ( t )   \geq   \rho   -   \frac { 1 } { \gamma ^ { 2 } } \log ( 1   +   L ( 0 ) \gamma ^ { 2 } t ) } \end{array}$ is vacuous with large $t ,$ and the refined estimate $r ( t ) \geq \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t )$ is then effective. This is particularly used in the lower bound (Theorem 10).

## 3 Main result

To analyze the tangential alignment non-asymptotically, let us derive the differential inequality:

$$
\dot { V } ( t ) = \frac { 1 } { r ( t ) } \left\langle \nabla L ( \mathbf { w } ( t ) ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle = - \frac { L ( \mathbf { w } ( t ) ) } { r ( t ) } \left\langle Z \mathbf { \alpha } ( t ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle ,\tag{4}
$$

where we applied the tangential flow in (2) to $V ( t ) = 1 - \langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \rangle$ On the right-hand side of $( 4 ) ,   L ( \mathbf { w } ( t ) )$ and $r ( t )$ can be easily handled by using Lemma 4, yet the term $\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle$ requires more convoluted treatment. Nonetheless, we can make an ansatz $\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle > \kappa$ for some $\kappa > 0$ , which we rigorously justify later in Lemma 6. The geometric intuition behind this ansatz is as follows—the exponentially-weighted data $Z \alpha$ should positively correlate with $\mathbf { u } _ { * }$ . This correlation persists even with $P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * }$ , the projected $\mathbf { u } _ { * }$ onto span $( \mathbf { u } ) ^ { \perp }$ unless u and $\mathbf { u } _ { * }$ are nearly antipodal. With this ansatz, the non-asymptotic alignment is relatively easy to establish.

Lemma 5 (Weak alignment under ansatz). For an absolute constant $\kappa > 0$ , assume that the following uniform bound is valid for $t \in [ 0 , T _ { 1 } ]$

$$
\left\langle Z \mathbf { \alpha } ( t ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle \geq \kappa .\tag{5}
$$

Then, $\mathit { f o r } \; t \in [ 0 , T _ { 1 } ]$ , we have

$$
V ( t ) \leq V ( 0 ) - \frac { \kappa \gamma ^ { 2 } } { ( 1 + \gamma ^ { 2 } ) ( \rho \gamma ^ { 2 } + \operatorname { l o g } 2 ) } - \frac { \kappa \gamma ^ { 2 } } { 2 } \operatorname { l o g } \left( 1 + \frac { \operatorname { l o g } ( L ( 0 ) \gamma ^ { 2 } t ) } { \rho \gamma ^ { 2 } + \operatorname { l o g } 2 } \right) .\tag{6}
$$

In this case, $V ( t ) \leq \delta$ is attained after $T _ { 1 } = O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa \gamma ^ { 2 } ) ) )$ time.

![](images/page_5_image_0.jpg)

Figure 2: The geometry behind the proof of Lemma $6 , \; \left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle \: \geq \: \kappa _ { 0 } ( V )$ (Left) In the first step, we decompose $P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } = \mathbf { u } _ { * } - P _ { \mathbf { u } } \mathbf { u } ,$ ∗ and derive bounds for $\langle \mathbf { u } _ { * } , Z \mathbf { \alpha } \rangle$ and $\langle P _ { \mathbf { u } } \dot { \mathbf { u } } _ { * } , Z \mathbf { \alpha } \rangle$ independently. (Right) In the second step, we decompose $\mathbf { u } = P _ { \mathbf { u } _ { * } } \mathbf { u } + P _ { \mathbf { u } _ { * } } ^ { \perp }$ u and derive bounds for $\langle \dot { P } _ { \mathbf { u } _ { * } } \mathbf { u } , \bar { \mathbf { z } } \rangle$ and $\left\langle P _ { \mathbf { u } _ { * } } ^ { \perp }   \mathbf { u } , \bar { \mathbf { z } } \right\rangle$ independently.

Proof. Plugging (5) together with Lemma 4 into the differential equation (4), we have

$$
\dot { V } ( t ) \leq - \frac { \kappa \gamma ^ { 2 } } { ( L ( 0 ) ^ { - 1 } + t ) [ \rho \gamma ^ { 2 } + \operatorname { l o g } ( 1 + \gamma ^ { 2 } L ( 0 ) t ) ] } \quad \mathrm { f o r } 0 \leq t \leq T _ { 1 } .
$$

This differential inequality is elementary and can be solved via Lemma 15 (in Appendix B) with $a : = L ( 0 ) ^ { - 1 }$ $b : = \rho \gamma ^ { 2 }$ , and $c : = \gamma ^ { 2 } L ( 0 )$ . Then, we have the desired upper bound (6). Solving (upper bound of $( 6 ) ) \leq \delta$ with some relaxation by dropping the second term (which is negative) leads to

$$
t \geq \frac { 1 } { L ( 0 ) \gamma ^ { 2 } } \operatorname { e x p } \left\{ ( \rho \gamma ^ { 2 } + \operatorname { l o g } 2 ) \left[ \operatorname { e x p } \left( \frac { 2 ( V ( 0 ) - \delta ) } { \kappa \gamma ^ { 2 } } \right) - 1 \right] \right\} .
$$

Hence $T _ { 1 } = O ( \exp ( \exp ( - \delta / \kappa \gamma ^ { 2 } ) ) )$ is sufficient time for achieving weak alignment $V ( t ) \leq \delta .$

Lemma 5 already exhibits the non-asymptotic tangential convergence $V ( t ) \lesssim C - \log \log t .$ Or equivalently, $V ( t ) \leq \delta$ is finitely achieved for $t = O ( \exp ( \exp ( - \delta / \kappa \gamma ^ { 2 } ) ) )$ . This doubly-logarithmic exponential convergence is much faster than the asymptotic convergence rate $\widetilde { O } ( 1 / \log ^ { 2 } t )$ in Theorem 2. The explicit rate depends on the absolute constant κ.

Subsequently, we need to verify the uniform bound (5). We can establish the following geometric lemma to show a lower bound of form (5) (but conditioned on $V \leq 1 )$ . Note that this uniform bound is purely geometric, so we can readily use it for both continuous-time and discrete-time cases.

Lemma 6 (Geometric lemma). For $t \geq 0 , \; \mathit { i f } \; V \leq 1$ , we have the following bounds:

$$
\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle \geq \gamma - \overbrace { ( 1 - V ) [ \underbrace { ( 1 - V ) \bar { \gamma } } _ { { b o u n d s } \; \langle P _ { \mathbf { u } _ { * } } \mathbf { u } , \mathbf { z } \rangle } + \underbrace { \sqrt { ( 1 - \bar { \gamma } ^ { 2 } ) ( 2 V - V ^ { 2 } ) } } _ { { b o u n d s } \; \langle P _ { \mathbf { u } _ { * } } ^ { \perp } \mathbf { u } , \mathbf { z } \rangle } ] } ^ { { b o u n d } \; \langle P _ { \mathbf { u } } \mathbf { u } _ { * } , \; Z \mathbf { \alpha } \rangle } \quad ( = : \kappa _ { 0 } ( V ) ) ,\tag{7}
$$

where $\bar { \gamma } : = \langle \mathbf { u } _ { * } , \bar { \mathbf { z } } \rangle$ is the margin of the data mean $\begin{array} { r } { \bar { \mathbf { z } } : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbf { z } _ { i } } \end{array}$

Proof. Using $\langle { \bf u } _ { * } , Z { \pmb \alpha } \rangle   \ge   \gamma$ , we decompose $P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * }   =   \mathbf { u } _ { * }   -   P _ { \mathbf { u } } \mathbf { u } _ { * }$ <sub>∗</sub> and bound $\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle$ as follows (see Figure 2 (Left) for the geometric illustration):

$$
\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \rangle = \left\langle Z \mathbf { \alpha } , \mathbf { u } _ { * } - \left\langle \mathbf { u } , \mathbf { u } _ { * } \right\rangle \mathbf { u } \right\rangle \geq \gamma - ( 1 - V ) \left\langle \mathbf { u } , Z \mathbf { \alpha } \right\rangle \geq \gamma - ( 1 - V ) \left\langle \mathbf { u } , \overline { { \mathbf { z } } } \right\rangle ,
$$

where we used $\langle \mathbf { u } , Z \mathbf { \alpha } \rangle \leq \langle \mathbf { u } , \bar { \mathbf { z } } \rangle$ implied by Lemma 16 (in Appendix B; this is the temperature monotonicity of the exponentially weighted average) with $m _ { i } \; = \; \langle { \bf u } , { \bf z } _ { i } \rangle$ and $\beta   =   r .$ Then, orthogonally decompose $\mathbf { u } = \left\langle \mathbf { u } , \mathbf { u } _ { * } \right\rangle \mathbf { u } _ { * } + \mathbf { u } _ { \perp }$ , where $\mathbf { u } _ { \perp } : = P _ { \mathbf { u } _ { * } } ^ { \perp } \mathbf { u }$ . The orthogonal component has $\| \mathbf { u } _ { \perp } \| ^ { 2 } = 1 - \left< \mathbf { u } , \mathbf { u } _ { * } \right> ^ { 2 } = 2 V - V ^ { 2 }$ Using this, we further have $\langle \mathbf { u } , \bar { \mathbf { z } } \rangle = ( \hat { 1 - V } ) \bar { \gamma } + \langle \mathbf { u } _ { \perp } , \bar { \mathbf { z } } \rangle$ this decomposition is illustrated in $Figure 2 $\mathbf { ( R i g h t ) }$$ Lastly, we bound $\langle \mathbf { u } _ { \perp } , \bar { \mathbf { z } } \rangle$ as follows:

$$
\begin{aligned} { \langle \mathbf { u } _ { \perp } , \bar { \mathbf { z } } \rangle } & { { } = \langle \mathbf { u } _ { \perp } , P _ { \mathbf { u } _ { * } } ^ { \perp } \bar { \mathbf { z } } \rangle } & { } & { { } \quad { ( \operatorname { b y } } \mathbf { u } _ { \perp } \perp \mathbf { u } _ { * } ) } \\ { } & { { } \leq \| \mathbf { u } _ { \perp } \| \cdot \| P _ { \mathbf { u } _ { * } } ^ { \perp } \bar { \mathbf { z } } \| } & { } & { { } \quad { ( \operatorname { C a u c h y - S c h w a r z } ) } } \\ { } & { { } = \| \mathbf { u } _ { \perp } \| \cdot \| \bar { \mathbf { z } } - \bar { \gamma } \mathbf { u } _ { * } \| = \| \mathbf { u } _ { \perp } \| \sqrt { \| \bar { \mathbf { z } } \| ^ { 2 } - \bar { \gamma } ^ { 2 } } } & { } & { { } \quad { ( \operatorname { b y } } P _ { \mathbf { u } _ { * } } ^ { \perp } = I - \mathbf { u } _ { * } \mathbf { u } _ { * } ^ { \top } ) } \\ { } & { { } \leq \| \mathbf { u } _ { \perp } \| \sqrt { 1 - \bar { \gamma } ^ { 2 } } = \sqrt { ( 1 - \bar { \gamma } ^ { 2 } ) ( 2 V - V ^ { 2 } ) } . } & { } & { { } \quad { ( \operatorname { b y } } \| \bar { \mathbf { z } } \| \leq 1 ) } \\ \end{aligned}
$$

By aggregating altogether, we have the lower bound (7).

We alleviate the t-dependency of the lower bound (7) (via V ) later; with that, Lemma 5 implies the early-stage weak alignment. Lemma 6 requires that the initialization is not too bad: $V(0) \leq 1.   If   V(0) > 1$ holds, the initial tangential component u(0) and the max-margin direction u<sub>∗</sub> are not in the same hemisphere; still, the flow rapidly escapes from such a “bad” initialization, as we show below.

Lemma 7 (Escape from poor initialization). Let $W ( t )   : =   \langle { \bf w } ( t ) , { \bf u } _ { * } \rangle   =   r ( t ) ( 1   -   V ( t ) )$ be the parameter projection, and $T _ { \mathit { e s c a p e } } : = L ( 0 ) ^ { - 1 } \left\{ \exp ( \rho \gamma ^ { - 1 } [ V ( 0 ) - 1 ] ) - 1 \right\} . \quad \mathit { I f } \quad V ( 0 ) > 1$ , then the flow escapes the bad initialization, namely, $V ( t ) \leq 1 , \; { \it a f t e r } \; t \geq T _ { \it e s c a p e } .$

Proof. With $\langle \mathbf { u } _ { * } , Z \pmb { \alpha } \rangle \geq \gamma$ and Lemma 4, we derive the differential inequality of $W ( t )$ as follows:

$$
\dot { W } ( t ) = \left\langle \dot { \mathbf { w } } ( t ) , \mathbf { u } _ { * } \right\rangle = - \left\langle \nabla L ( \mathbf { w } ( t ) ) , \mathbf { u } _ { * } \right\rangle = L ( \mathbf { w } ( t ) ) \left\langle Z \mathbf { \alpha } ( t ) , \mathbf { u } _ { * } \right\rangle \geq \frac { \gamma } { L ( 0 ) ^ { - 1 } + t } .\tag{8}
$$

Integrating over $[ 0 , t ]$ , we have $W ( t ) \geq W ( 0 ) + \gamma \operatorname { l o g } ( 1 + L ( 0 ) t )$ . Note that $W ( t ) \in \mathbb { R }$ in general. To escape from poor initialization (or to have $V ( t ) \leq 1 )$ , it is sufficient to have $W ( t ) = r ( t ) ( 1 - V ( t ) ) \geq 0$ . Hence, by solving $W ( 0 ) + \gamma \operatorname { l o g } ( 1 + L ( 0 ) t ) \geq 0$ , we have $t \geq T _ { \mathrm { e s c a p e } }$ □

We are now ready to show our main result, early-stage tangential alignment, by combining Lemmas $5 , 6 ,$ and 7. Here, the parameter first escape from a bad initialization (Lemma $7 ;$ escape stage), and then weakly aligns with the max-margin direction (Lemma $5 ;$ weak alignment stage).

Theorem 8 (Early-stage weak alignment). Under the setup in Section $I . I ,$ consider the radial and tangential flows in (2). There exists a problem-dependent threshold $\bar { \delta } > 0$ such that the following holds: pick a fixed constant $\Delta > \bar { \delta }$ then for any $\delta \; > \; \Delta$ the tangential alignment achieves $V ( t )   \leq   \delta$ after $t = O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa _ { 0 } ( \Delta ) \gamma ^ { 2 } ) ) )$ time.

We compare our early-stage alignment and perfect alignment of Theorem 2 in Figure 3. The early-stage alignment first undergoes the escaping stage, taking $T _ { \mathrm { e s c a p e } } = O ( 1 )$ time—by regarding initialization and the dataset margin γ as problem-dependent constants. Then it undergoes the weak alignment stage to reach $V ( t )   \leq   \delta .$ To apply Lemma 5, we need a uniform lower bound κ on $\langle Z \pmb { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \rangle$ throughout the stage when $V   \in   [ \delta , 1 ]$ . As we show in Section 3.1, for any fixed $\Delta \; > \; \bar { \delta } ,$ we can take $\kappa   =   \kappa _ { 0 } ( \Delta )   >   0$ which is a positive constant independent of t and δ. With this choice, the weak alignment time is $T _ { 1 } =$ $O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa _ { 0 } ( \Delta ) \gamma ^ { 2 } ) ) ) \: = \: O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta ) ) )$ for all $\delta   >   \Delta$ , where $\kappa _ { 0 } ( \Delta )$ and $\gamma$ are absorbed into the absolute constant. Therefore, the early-stage alignment is basically dominated by the weak alignment stage time $T _ { 1 }$ , and this is substantially faster than the asymptotic perfect alignment $\tilde { T _ { \infty } } = \widetilde { O } ( \operatorname { e x p } ( \tilde { \delta ^ { - 1 / 2 } } ) )$

Nevertheless, we must note again that the early-stage alignment can only achieve weak alignment, that is, $V ( t ) \leq \delta$ cannot be achieved for an arbitrarily small error δ. From Theorem 8, we only achieve alignment up to some dataset-dependent ¯δ. In Section 3.1, we will have a tight approximation bound $\bar { \delta } \leq 1 - \gamma$ . Roughly, this indicates that $\langle \mathbf { u } , \mathbf { u } _ { * } \rangle \geq \gamma$ is achieved through weak alignment—or it can be improved up to $\langle \mathbf { u } , \mathbf { u } _ { * } \rangle \geq \sqrt { \gamma }$ for a dataset with the data-mean margin $\bar { \gamma } = \langle \mathbf { u } _ { * } , \bar { \mathbf { z } } \rangle \approx 1$ . See Appendix A for details. This alignment is strictly weaker than the asymptotic tangential convergence, but still numerically non-negligible.<sup>2</sup>

## 3.1 Proof of Theorem 8

The escaping stage only takes $T _ { \mathrm { e s c a p e } } = O ( 1 )$ at most, as seen in Lemma 7. Hereafter, we assume that our initialization satisfies $V ( 0 ) < 1$ to establish the weak-alignment stage and “re-index” t. Note that $V ( t ) \leq 1$ persists thereafter because $W ( t ) = r ( t ) ( 1 - V ( t ) )$ is strictly increasing due to (8), which maintains $W ( t ) \geq 0$ throughout t after the escape.

The weak-alignment stage is proven by concatenating Lemmas 5 and 6, but we still need to check that $\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle$ has a non-degenerate lower bound to invoke Lemma 5 because the lower bound (7) provided by Lemma 6 is time-dependent (through V ), whose strict positivity is not obvious. Recall

$$
\kappa _ { 0 } ( V ) : = \gamma - ( 1 - V ) [ ( 1 - V ) \bar { \gamma } + \sqrt { ( 1 - \bar { \gamma } ^ { 2 } ) ( 2 V - V ^ { 2 } ) } ] .
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>For example, $\sqrt { \gamma }   \geq   0 . 3 1$ when $\gamma = 0 . 1$ and ${ \sqrt { \gamma } }   \geq   0 .$ 44 when $\gamma = 0 . 2$ . Even with such a small dataset margin γ, the weak-alignment threshold $\sqrt { \gamma }$ is non-trivially large and cannot be achieved by merely the perceptron argument [21]. See Table 1 in Appendix F for numerical simulation to show necessary time attaining different γ and $\sqrt { \gamma } .$</span></small>

![](images/page_7_image_0.jpg)

![](images/page_7_chart_1.jpg)

Figure 3: The two-stage dynamics: the escape stage quickly moves away from poor initialization, followed by the weak alignment stage achieving $\langle \mathbf { u } , \mathbf { u } _ { * } \rangle \geq 1 - \delta .$

Figure 4: Plot of $\kappa _ { 0 } ( V )$ for $V \in [ 0 , 1 ]$ with parameters $\gamma   =   0 . 8$ and $\bar { \gamma } \: = \: 0 . \dot { 9 } ,$ , which is strictly increasing on $\bar { \delta } < V < 1$

Subsequently, we mainly focus on checking $\kappa _ { 0 } ( V ) > 0$ in the range of our interest. By rearranging $\kappa _ { 0 } ( V ) > 0$ we have the quadratic inequality $U ^ { 2 } - ( 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 } ) U + \gamma ^ { 2 } > 0$ with $U : = ( 1 - V ) ^ { 2 }$ . Solving this, we have $\bar { \delta } < V < 1$ , where

$$
\bar { \delta } : = 1 - \sqrt { \frac { 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 } - \sqrt { ( 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 } ) ^ { 2 } - 4 \gamma ^ { 2 } } } { 2 } } .\tag{9}
$$

Actually, we can make this bound cleaner (but slightly looser) by $( \bar { \delta }   \leq ) 1 - \gamma   <   V   <   1$ (cf. Section $\mathrm { A ) }$ which is convenient for interpretation. In addition, we can check that $\kappa _ { 0 }$ is strictly increasing on $V \in ( \bar { \delta } , \dot { 1 } )$ by calculating the derivative $\kappa _ { 0 } ^ { \prime } .$ We visualize $\kappa _ { 0 }$ in Figure 4. Now we are ready to apply Lemma 5. Fix any $\Delta \; > \; \bar { \delta } .$ Since $\kappa _ { 0 }$ is strictly increasing on $( \bar { \delta } , 1 )$ , for any $\delta   \geq   \Delta ( >   \bar { \delta } )$ and $V   \in   [ \delta , 1 ]$ , we have $\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \rangle \geq \kappa _ { 0 } ( V ) \geq \kappa _ { 0 } ( \delta ) \geq \kappa _ { 0 } ( \Delta ) > 0$ . Setting $\kappa = \kappa _ { 0 } ( \Delta )$ , which is a positive constant independent of t and $\delta ,$ Lemma 5 gives $T _ { 1 } = O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa _ { 0 } ( \Delta ) \gamma ^ { 2 } ) ) )$ for all $\delta > \Delta$ . The total time in the early stage is $T _ { \mathrm { e s c a p e } } + T _ { 1 } = O ( \exp ( \exp ( - \delta ) ) )$ , concluding the proof.

Remark 9. To further interpret $\kappa _ { 0 } ( \Delta )$ , we bound it from below with, $e . g . , \; \Delta = 1 - \gamma$ , as follows:

$$
\kappa _ { 0 } ( 1 - \gamma ) = \gamma - \gamma ^ { 2 } \bar { \gamma } - \gamma \sqrt { ( 1 - \gamma ^ { 2 } ) ( 1 - \bar { \gamma } ^ { 2 } ) } = \frac { \gamma ( \gamma - \bar { \gamma } ) ^ { 2 } } { 1 - \gamma \bar { \gamma } + \sqrt { ( 1 - \gamma ^ { 2 } ) ( 1 - \bar { \gamma } ^ { 2 } ) } } \geq \frac { \gamma ( \gamma - \bar { \gamma } ) ^ { 2 } } { 2 } ,\tag{10}
$$

where the AM-GM inequality $2 \sqrt { ( 1 - \gamma ^ { 2 } ) ( 1 - \bar { \gamma } ^ { 2 } ) } \leq 2 - \gamma ^ { 2 } - \bar { \gamma } ^ { 2 }$ is used. This bound is positive as long as $\begin{array} { r } { \gamma \neq \bar { \gamma } = \frac { 1 } { n } \sum _ { i } \left\langle \mathbf { u } _ { * } , \mathbf { z } _ { i } \right\rangle } \end{array}$ , which holds broadly unless all $\mathbf { z } _ { i }$ are the support vectors.

## 3.2 Lower bound

So far, we confirmed the fast weak alignment within $T _ { 1 } = O ( \exp ( \exp ( - \delta ) ) )$ time in Theorem 8. We now establish a lower bound on the tangential alignment $V ( t )$ during the early stage, showing the tightness of our analysis. Its proof largely shares the same idea as Lemma 5 (early-stage alignment), to solve the differential inequality of $V ( t )$ , but we need a better bound of $r ( t )$ to get the matching lower bound. The refined radial estimate in Lemma 4 serves for this purpose. After all, we can establish a matching bound $V ( t ) \sim 1 - \log \log t$ during the early stage $t \leq \Theta ( \exp ( \exp ( - \delta ) ) )$ , ensuring the tightness of the analysis. The complete proof is deferred to Appendix C.

Theorem 10. Fix $\delta > 0$ and assume $L ( 0 ) < e ^ { \rho \gamma ^ { 2 } }$ Under the setup in Section 1.1, for $t \geq 0 .$ :

$$
V ( t ) \geq V ( 0 ) - C _ { 0 } - 2 \gamma ^ { - 2 } \sqrt { V ( 0 ) } \operatorname { l o g } \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t ) ,\tag{11}
$$

where $C _ { 0 }$ is a problem-dependent constant. In addition, for $\delta > 0 ,   V ( t ) \geq \delta$ holds during $t \in [ 0 , T _ { 1 } ]$ with $T _ { 1 } = \Omega ( \exp ( \exp ( - \delta ) ) )$

## 3.3 Case of logistic loss

Theorem 8 can be shown even if we use the logistic loss $\ell ( m ) : = \log ( 1 + e ^ { - m } )$ . While the main proof structure remains the same, (i) the self-bounding property $\gamma L \leq \| \nabla L \| \leq L$ and (ii) the temperature monotonicity $\langle \mathbf { u } , Z \mathbf { \alpha } \rangle$ used in Lemma 6 are specific to the exponential loss so far. Here, we explain how these two can be extended for the logistic loss. With the margin $m _ { i } ( t ) : = \langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \rangle$ , we use the following notations:

$$
q _ { i } ( t ) : = - \ell ^ { \prime } ( m _ { i } ( t ) ) , \quad G ( t ) : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } q _ { i } ( t ) , \quad \operatorname { a n d } \quad \alpha _ { i } ( t ) : = \frac { q _ { i } ( t ) } { \sum _ { j = 1 } ^ { n } q _ { j } ( t ) } .
$$

The tangential Lyapunov function obeys $\dot { V } = - \left\langle Z \pmb { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle \cdot G / r$ instead of (4), with this new gradient weight $\pmb { \alpha } \in \Delta ^ { n - 1 }$

Lemma 11. For the logistic loss, define the problem-dependent constant

$$
\bar { \rho } _ { 0 } : = \frac { 1 - e ^ { - n L ( 0 ) } } { n L ( 0 ) } \; { ~ a n d ~ } \; \gamma _ { \ell } : = \gamma \bar { \rho } _ { 0 } .
$$

Then for all $t \geq 0$ , we have $\bar { \rho } _ { 0 } L ( t ) \leq G ( t ) \leq L ( t )$ . Here $\gamma _ { \ell } > 0$ as long as $L ( 0 ) > 0$ . As a corollary, we have $\gamma _ { \ell } L ( t ) \leq \| \nabla L ( t ) \| \leq L ( t )$

This modified self-bounding inequality leads to the risk estimates $\textstyle \frac { 1 } { L ( 0 ) ^ { - 1 } + t } \leq L ( t ) \leq \frac { 1 } { L ( 0 ) ^ { - 1 } + \gamma _ { \ell } ^ { 2 } t }$ and the radial estimates $\begin{array} { r } { | r ( t ) - \rho | \leq \frac { 1 } { \gamma _ { \ell } ^ { 2 } } \log ( 1 + L ( 0 ) \gamma _ { \ell } ^ { 2 } t ) } \end{array}$ , replacing Lemma 4. This fix directly leads to the early weak-alignment rate $T _ { 1 } = O ( \widetilde { \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa \bar { \rho } _ { 0 } \gamma _ { \ell } ^ { 2 } ) ) } )$ , under the ansatz (5), replacing Lemma 5. The ansatz needs the following modified temperature monotonicity to justify.

Lemma 12. For the logistic loss, we have $\langle \mathbf { u } ( t ) , Z \mathbf { \alpha } ( t ) \rangle \leq [ \langle \mathbf { u } ( t ) , \bar { \mathbf { z } } \rangle ]$ + for all $t \geq 0$

With the above fixes, we can show the same weak alignment rate for the logistic loss. Its proof together with Lemmas 11 and 12 are shown in Section D.

Corollary 13. Under the same setup as Theorem 8 except that the logistic loss is used, there exists a problem-dependent threshold $\bar { \delta } > 0$ such that the following holds: pick a fixed constant $\Delta > \bar { \delta } ,$ then for any $\delta > \Delta$ the tangential alignment achieves $V ( t ) \leq \delta \mathit { a f t e r } \; t = O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa _ { 0 } ( \Delta ) \bar { \rho } _ { 0 } \gamma _ { \ell } ^ { 2 } ) ) )$ time.

## 4 Discrete-time analysis

We now extend our early-stage flow analysis to the discrete-time gradient descent setting with stepsize $\eta > 0 { : }$ $\mathbf { w } ( t + 1 )   =   \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ for every $t \geq 0$ . Similarly, decompose the parameter into the radial and tangential components, $r ( t ) : = \| \mathbf { w } ( t ) \|$ and $\mathbf { u } ( t ) : = \mathbf { w } ( t ) / \| \mathbf { w } ( t ) \|$ , respectively, and focus on the tangential alignment $V ( t ) : = 1 - \langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \rangle$ . The parameter is initialized with $L ( 0 ) ,   V ( 0 )$ , and $\rho : = r ( 0 )$ . Note that these notations remain the same as the continuous case but should not be confused. Here we show the overview of the discrete-time analysis and defer the full analysis to Appendix E. In the discrete-time case, we need to carefully track the discretization error of the continuous flows, and the stepsize choice plays an important role therein.

Assumption 14. The stepsize satisfies $\eta \leq c _ { 0 }$ min $\{ \rho L ( 0 ) ^ { - 1 } , \gamma ^ { 2 } \}$ for a sufficiently small $c _ { 0 } > 0$

With this choice, we can show the discrete analogs of the structural results in Section 2, namely, the radial/tangential flows (Lemma 3) and risk/radial bounds (Lemma 4). We sketch both ideas.

Discrete radial/tangential flows. For $t = 0 , 1 , 2 , \ldots ,$ we keep tracking the one-step increments $\Delta r ( t ) : =$ $r ( t + 1 ) - r ( t )$ and $\Delta \mathbf { u } ( t ) : = \mathbf { u } ( t + 1 ) - \mathbf { u } ( t )$ , for which we can derive the following discretized dynamics (and the formal statement is presented in Lemma 18):

$$
\begin{aligned} {  \begin{cases} { \Delta r ( t ) } & { = - \eta \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle - O \left( \frac { \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ^ { 2 } } { r ( t ) } \right) , } \\ { \Delta \mathbf { u } ( t ) } & { = - \frac { \eta } { r ( t ) } P _ { \mathbf { u } ( t ) } ^ { \perp } \nabla L ( \mathbf { w } ( t ) ) + O \left( \frac { \eta ^ { 2 } L ( \mathbf { w } ( t ) ^ { 2 } ) } { r ( t ) ^ { 2 } } \right) . } \\ \end{cases}  } \\ \end{aligned}
$$

Here, $\Delta r ( t ) / \eta$ and $\Delta \mathbf { u } ( t ) / \eta$ play similar roles to $\dot { r } ( t )$ and $\dot { \mathbf { u } } ( t )$ in the continuous flows (2), and the respective dynamics expressions remain similar up to the remainder terms. To make these residuals negligible, we need the local condition $\eta L ( \mathbf { w } ( t ) ) / r ( t ) = O ( 1 )$ . Actually, Assumption 14 satisfies this at $t = 0 .$ . For $t \geq 1$ , we can expect that $L ( \mathbf { w } ( t ) ) = \Theta ( t ^ { - 1 } )$ holds and $r ( t )$ has a non-trivial lower bound, which is similar to the continuous case shown in Lemma 4—still, their discrete-time extensions need to be addressed carefully. Then, it is natural to conjecture that $( \eta L ( \mathbf { w } ( t ) ) / r ( t ) ) _ { t \in \mathbb { Z } _ { \geq 0 } }$ is a decreasing sequence, and thus the local condition persists throughout $t = 1 , 2 , \ldots$ . This can be indeed verified via induction; see Remark 20 in Appendix E.

Discrete risk/radial bounds. As seen in Lemma 4, we have similar bounds for the discrete case: $L ( t ) = \Theta ( t ^ { - 1 } )$ and $r ( t ) \sim \rho + \log ( 1 + t )$ —these bounds in discrete time incur multiplicative discretization error up to the factor $1 - O ( \eta \gamma ^ { - 2 } )$ , which is negligible with the stepsize choice $\eta \leq c _ { 0 } \gamma ^ { 2 }$ This error control suffices when taking the telescoping sum of $\Delta r ( t )$ and $\Delta \mathbf { u } ( t )$ (which replaces the differential inequalities we heavily relied on in the continuous-time analysis). The full statement of the risk/radial bounds is in Lemma 19 in Appendix E.

Early-stage alignment in discrete time. Building upon the above, the remaining piece is not substantially complicated; the geometric lemma (Lemma 6) persists in the discrete case. As in Section 3, the discrete-time dynamics also undergoes the escape stage to get out from poor initialization, and the weak alignment stage to achieve up to $\langle \mathbf { u } , \mathbf { u } _ { * } \rangle \geq 1 - \delta$ . Instead of solving the differential inequalities, we take the telescoping sums over the discrete dynamics. Now we summarize the results informally.

• Escape stage: after $O ( 1 )$ iterations, the parameter achieves $V ( t ) \leq 1$

• Weak alignment stage: after $O ( \eta ^ { - 1 } { \operatorname { e x p } ( \operatorname { e x p } ( - \delta ) ) } )$ more iterations, the parameter achieves $V ( t ) \leq \delta$ . The error tolerance $\delta$ is roughly up to $1 - { \sqrt { \gamma } }$ , as in the continuous case.

• Lower bound: to achieve $V ( t ) \leq \delta ,$ , the necessary iteration is no less than $\Omega ( \eta ^ { - 1 } { \operatorname { e x p } ( \operatorname { e x p } ( - \delta ) ) } )$ .

## 5 Discussion and open question

Improvement upon error tolerance δ. Despite our tight upper and lower bounds for the tangential alignment, the established weak alignment remains to be up to $\langle \mathbf { u } , \mathbf { u } _ { * } \rangle \geq \gamma$ in general, or $\sqrt { \gamma }$ at best for some nice dataset. Revisiting Figure 1, the early-stage alignment would be higher than the dataset margin γ within considerably short time. Improving this alignment error tolerance is an important open question. To overcome this, we need to eschew invoking the uniform bound of the form $\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \rangle \geq \kappa \mathrm { ~ i n ~ } ( 5 )$ . Our current proof in Lemma 6 purely relies on a geometric argument of a dataset, but its improvement is apparently impossible. Thus, we presumably need to rely on other arguments, such as an additional assumption on a dataset structure, or a probabilistic argument.

Analogy to “edge-of-stability” analysis. The edge of stability (EoS) is a phenomenon where learning dynamics with an excessively large stepsize oscillates significantly at the early stage yet eventually stabilizes to a flat minimum in a loss landscape, observed across deep learning and simpler problems [6, 1]. Indeed, this also happens in logistic regression, and the dynamics undergoes the first oscillatory stage before stable convergence [34, 3]. Their analysis framework is close to Section 1.1, assuming the linear separable case. Although a large stepsize benefits the convergence rate of the optimization problem, training points are correctly classified once the early oscillatory stage terminates. At this point, the parameter already correlates with the max-margin direction positively to some extent. This observation inspires our study. In contrast to these “EoS” analyses, our analysis deals with a small stepsize (Assumption 14), and our tightness result hinges on this stepsize choice, so it remains unclear what our analysis implies with a larger stepsize. While intentionally controlled, discretization error could accelerate the parameter to decrease the tangential alignment error additionally—this can be indirectly supported via the one-step update of $V ( t )$ in (21). To verify this, we need to go beyond this infinitesimal error control.

## Acknowledgment

HB is supported by JST PRESTO JPMJPR24K6.

## References

[1] K. Ahn, J. Zhang, and S. Sra. Understanding the unstable convergence of gradient descent. In Proceedings of the 39th International Conference on Machine Learning, pages 247–257, 2022.

[2] N. Ardeshir, D. J. Hsu, and C. H. Sanford. Intrinsic dimensionality and generalization properties of the R-norm inductive bias. In Proceedings of the 36th Conference on Learning Theory, pages 3264–3303, 2023.

[3] H. Bao, S. Sakaue, and Y. Takezawa. Any-stepsize gradient descent for separable data under Fenchel– Young losses. Advances in Neural Information Processing Systems, 38, 2025.

[4] E. Boursier, L. Pillaud-Vivien, and N. Flammarion. Gradient flow dynamics of shallow ReLU networks for square loss and orthogonal inputs. Advances in Neural Information Processing Systems, 35:20105–20118, 2022.

[5] Y. Cao, Z. Chen, M. Belkin, and Q. Gu. Benign overfitting in two-layer convolutional neural networks. Advances in Neural Information Processing Systems, 35:25237–25250, 2022.

[6] J. Cohen, S. Kaur, Y. Li, J. Z. Kolter, and A. Talwalkar. Gradient descent on neural networks typically occurs at the edge of stability. In Proceedings of the 9th International Conference on Learning Representations, 2021.

[7] C. Fan, M. Schmidt, and C. Thrampoulidis. Implicit bias of spectral descent and Muon on multiclass separable data. Advances in Neural Information Processing Systems, 38, 2025.

[8] M. Glasgow. SGD finds then tunes features in two-layer neural networks with near-optimal sample complexity: A case study in the XOR problem. In Proceedings of the 12th International Conference on Learning Representations, 2024.

[9] S. Gunasekar, J. Lee, D. Soudry, and N. Srebro. Characterizing implicit bias in terms of optimization geometry. In Proceedings of the 35th International Conference on Machine Learning, pages 1832–1841, 2018.

[10] S. Gunasekar, J. D. Lee, D. Soudry, and N. Srebro. Implicit bias of gradient descent on linear convolutional networks. Advances in Neural Information Processing Systems, 31:9461–9471, 2018.

[11] E. Hoffer, I. Hubara, and D. Soudry. Train longer, generalize better: closing the generalization gap in large batch training of neural networks. Advances in Neural Information Processing Systems, 30: 1731–1741, 2017.

[12] Z. Ji and M. Telgarsky. The implicit bias of gradient descent on nonseparable data. In Proceedings of the 32nd Conference on Learning Theory, pages 1772–1798, 2019.

[13] Z. Ji and M. Telgarsky. Polylogarithmic width suffices for gradient descent to achieve arbitrarily small test error with shallow ReLU networks. In Proceedings of the 8th International Conference on Learning Representations, 2020.

[14] Z. Ji, M. Dudík, R. E. Schapire, and M. Telgarsky. Gradient descent follows the regularization path for general losses. In Proceedings ot the 33rd Conference on Learning Theory, pages 2109–2136, 2020.

[15] V. Koltchinskii and D. Panchenko. Empirical margin distributions and bounding the generalization error of combined classifiers. The Annals of Statistics, 30(1):1–50, 2002.

[16] S. Liang and G. Montúfar. Implicit bias of mirror flow for shallow neural networks in univariate regression. In Proceedings of the 13th International Conference on Learning Representations, 2025.

[17] K. Lv, S. Jiang, and J. Li. Learning gradient descent: Better generalization and longer horizons. In Proceedings of the 34th International Conference on Machine Learning, pages 2247–2255, 2017.

[18] K. Lyu and J. Li. Gradient descent maximizes the margin of homogeneous neural networks. In Proceedings of the 8th International Conference on Learning Representations, 2020.

[19] S. Y. Meng, A. Orvieto, D. Y. Cao, and C. De Sa. Gradient descent on logistic regression with non-separable data and large step sizes. arXiv preprint arXiv:2406.05033, 2024.

[20] M. S. Nacson, J. Lee, S. Gunasekar, P. H. P. Savarese, N. Srebro, and D. Soudry. Convergence of gradient descent on separable data. In Proceedings of the 22nd International Conference on Artificial Intelligence and Statistics, pages 3420–3428, 2019.

[21] A. B. J. Novikoff. On convergence proofs for perceptrons. In Proceedings of the Symposium on Mathematical Theory of Automata, pages 615–620, 1962.

[22] G. Ongie, R. Willett, D. Soudry, and N. Srebro. A function space view of bounded norm infinite width relu nets: The multivariate case. In Proceedings of the 8th International Conference on Learning Representations, 2020.

[23] H. Ravi, C. Scott, D. Soudry, and Y. Wang. The implicit bias of gradient descent on separable multiclass data. Advanced in Neural Information Processing Systems, 37:81324–81359, 2024.

[24] S. Rosset, J. Zhu, and T. Hastie. Margin maximizing loss functions. Advances in Neural Information Processing Systems, 16:1237–1244, 2003.

[25] P. Savarese, I. Evron, D. Soudry, and N. Srebro. How do infinite width bounded norm networks look in function space? In Proceedings of the 32nd Conference on Learning Theory, pages 2667–2690, 2019.

[26] M. Schliserman and T. Koren. Stability vs implicit bias of gradient methods on separable data and beyond. In Proeedings of the 35th Conference on Learning Theory, pages 3380–3394, 2022.

[27] O. Shamir. Gradient methods never overfit on separable data. Journal of Machine Learning Research, 22 (85):1–20, 2021.

[28] D. Soudry, E. Hoffer, M. S. Nacson, S. Gunasekar, and N. Srebro. The implicit bias of gradient descent on separable data. Journal of Machine Learning Research, 19(70):1–57, 2018.

[29] D. A. Tarzanagh, Y. Li, X. Zhang, and S. Oymak. Max-margin token selection in attention mechanism. Advances in Neural Information Processing Systems, 36:48314–48362, 2023.

[30] N. Tsilivis, G. Vardi, and J. Kempe. Flavors of margin: Implicit bias of steepest descent in homogeneous neural networks. In Proceedings of the 13th International Conference on Learning Representations, 2025.

[31] A. Tyurin. From logistic regression to the perceptron algorithm: Exploring gradient descent with large step sizes. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 20938–20946, 2025.

[32] B. Vasudeva, J. W. Lee, V. Sharan, and M. Soltanolkotabi. The rich and the simple: On the implicit bias of Adam and SGD. Advances in Neural Information Processing Systems, 38, 2025.

[33] B. Woodworth, S. Gunasekar, J. D. Lee, E. Moroshko, P. Savarese, I. Golan, D. Soudry, and N. Srebro. Kernel and rich regimes in overparametrized models. In Proceedings of the 33rd Conference on Learning Theory, pages 3635–3673, 2020.

[34] J. Wu, P. L. Bartlett, M. Telgarsky, and B. Yu. Large stepsize gradient descent for logistic loss: Non-monotonicity of the loss improves optimization efficiency. In Proceedings of the 37th Conference on Learning Theory, pages 5019–5073, 2024.

[35] S. Xie and Z. Li. Implicit bias of AdamW: $\ell _ { \infty } .$ -norm constrained optimization. In Proceedings of the 41st International Conference on Machine Learning, pages 54488–54510, 2024.

[36] H. Xu, C. Caramanis, and S. Mannor. Robustness and regularization of support vector machines. Journal of Machine Learning Research, 10:1485–1510, 2009.

[37] C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals. Understanding deep learning requires rethinking generalization. In Proceedings of the 5th International Conference on Learning Representations, 2017.

[38] C. Zhang, D. Zou, and Y. Cao. The implicit bias of Adam on separable data. Advances in Neural Information Processing Systems, 37:23988–24021, 2024.

## A Technicalities in Section 3.1

<u>Tangential error</u> $\bar { \delta } \leq 1 - \gamma .$ <u>.</u> Recall the quantity $\bar { \delta }$ defined in (9):

$$
\bar { \delta } : = 1 - \sqrt { \frac { 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 } - \sqrt { ( 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 } ) ^ { 2 } - 4 \gamma ^ { 2 } } } { 2 } } ,
$$

which is the lowest possible error tolerance of the tangential alignment in the early stage. This satisfies $\bar { \delta } \leq 1 - \gamma .$ . To show $\bar { \delta } \leq 1 - \gamma$ , it suffices to show that

$$
\sqrt { \frac { B - \sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } } { 2 } } \geq \gamma , \quad \operatorname { w h e r e } \quad B : = 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 }
$$

$\mathrm { B y }$ squaring both sides and rearranging, this is equivalent to

$$
B - 2 \gamma ^ { 2 } \geq \sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } .
$$

Squaring again (noting that $B - 2 \gamma ^ { 2 } \geq 0 ;$ can be confirmed via $\gamma \leq \bar { \gamma } \leq 1 )$ , we obtain

$$
( B - 2 \gamma ^ { 2 } ) ^ { 2 } \geq B ^ { 2 } - 4 \gamma ^ { 2 } .
$$

Rearranging, we have $\gamma ^ { 2 } - B + 1 \geq 0$ , for which we substitute $B = 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 }$ and have

$$
\gamma ^ { 2 } - ( 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 } ) + 1 = ( \gamma - \bar { \gamma } ) ^ { 2 } \geq 0 .
$$

This inequality is always true, and thus we confirmed $\bar { \delta } \leq 1 - \gamma$

$\bar { \delta }$ is monotonically decreasing in ${ \bar { \gamma } } .$ Using the same notation $B = 1 + 2 \gamma \bar { \gamma } - \bar { \gamma } ^ { 2 }$ , we can write

$$
\bar { \delta } = 1 - \sqrt { \frac { B - \sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } } { 2 } } .
$$

To show $\bar { \delta }$ is decreasing in $\bar { \gamma } ,$ it suffices to show that $\begin{array} { r } { g ( \bar { \gamma } ) : = \frac { B - \sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } } { 2 } } \end{array}$ is increasing in ${ \bar { \gamma } } .$

First, note that $\begin{array} { r } { \frac { \partial B } { \partial \bar { \gamma } } = 2 \gamma - 2 \bar { \gamma } = 2 ( \gamma - \bar { \gamma } ) \leq 0 } \end{array}$ since $\gamma \leq \bar { \gamma }$ . Also, $B > 0$ for $\gamma \leq \bar { \gamma } \leq 1$ can be shown by completing the square in $\bar { \gamma }$ . Now we compute

$$
\frac { \partial g } { \partial \bar { \gamma } } = \frac { 1 } { 2 } \left( \frac { \partial B } { \partial \bar { \gamma } } - \frac { B } { \sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } } \frac { \partial B } { \partial \bar { \gamma } } \right) = \frac { 1 } { 2 } \frac { \partial B } { \partial \bar { \gamma } } \left( 1 - \frac { B } { \sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } } \right) .
$$

Since $B > 0$ and $B ^ { 2 } - 4 \gamma ^ { 2 } < B ^ { 2 }$ , we have $\sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } < B$ , which implies $\begin{array} { r } { \frac { B } { \sqrt { B ^ { 2 } - 4 \gamma ^ { 2 } } } > 1 } \end{array}$ . Thus $g$ is increasing in $\bar { \gamma } ,$ which implies $\bar { \delta } = 1 - \sqrt { g }$ is decreasing in γ¯.

This fact indicates that the best tangential error that we can achieve in the early stage is $\bar { \delta } = 1 - \sqrt { g ( 1 ) } =$ $1 - { \sqrt { \gamma } }$ if a given dataset has a large average dataset margin $\bar { \gamma } \approx 1$ . In this case, we can achieve up to $\langle \mathbf { u } , \dot { \mathbf { u } _ { * } } \rangle \geq \sqrt { \gamma } .$

## B Auxiliary lemmas

Lemma 15. For $a , b , c > 0 ,$ , assume $a c \leq 1$ . Then, we have

$$
\int _ { 0 } ^ { t } \frac { \operatorname { d } s } { ( a + s ) ( b + \operatorname { l o g } ( 1 + c s ) ) } \geq \frac { 1 } { ( 1 + a c ) ( b + \operatorname { l o g } 2 ) } + \frac { 1 } { 2 } \operatorname { l o g } \left( 1 + \frac { \operatorname { l o g } c t } { b + \operatorname { l o g } 2 } \right) .
$$

Proof. We split the interval of integration into $s \in [ 0 , 1 / c ]$ and $s \in ( 1 / c , t ]$ . For the first interval, we have

$$
\int _ { 0 } ^ { 1 / c } \frac { \operatorname { d }  s } { ( a + s ) ( b + \operatorname { l o g } ( 1 + c s ) ) } \geq \int _ { 0 } ^ { 1 / c } \frac { \operatorname { d }  s } { ( a + \frac { 1 } { c } ) ( b + \operatorname { l o g } 2 ) } = \frac { 1 } { ( 1 + a c ) ( b + \operatorname { l o g } 2 ) } .
$$

For the second interval, by noting $a \leq 1 / c \leq s ,$ , we have

$$
\begin{aligned} { \int _ { 1 / c } ^ { t } \frac { \operatorname { d } s } { ( a + s ) ( b + \operatorname { l o g } ( 1 + c s ) ) } } & { { } \geq \int _ { 1 / c } ^ { t } \frac { \operatorname { d } s } { 2 s ( b + \operatorname { l o g } ( 2 c s ) ) } } \\ { } & { { } = \frac { 1 } { 2 } \int _ { 1 / c } ^ { t } \frac { \operatorname { d } s } { s ( \bar { b } + \operatorname { l o g } s ) } } & { ( \bar { b } : = b + \operatorname { l o g } 2 c ) } \\ { } & { { } = \frac { 1 } { 2 } \int _ { \bar { b } - \operatorname { l o g } c } ^ { \bar { b } + \operatorname { l o g } t } \frac { \operatorname { d } \varsigma } { \varsigma } } \\ { } & { { } = \frac { 1 } { 2 } \operatorname { l o g } \left( \frac { \bar { b } + \operatorname { l o g } t } { \bar { b } - \operatorname { l o g } c } \right) , } \\ \end{aligned}
$$

where we use the change of variable $\varsigma : = \bar { b }   +   \log s$ . Adding the two terms concludes the desired lower bound.

Lemma 16. Fix $\mathbf { m } \in \mathbb { R } ^ { n }$ and define $\pmb { \alpha } \in \Delta ^ { n - 1 }$ by $\begin{array} { r } { \alpha _ { i } : = e ^ { - \beta m _ { i } } / \sum _ { j = 1 } ^ { n } e ^ { - \beta m _ { j } } } \end{array}$ . Let $\textstyle f ( \beta ) : = \sum _ { i = 1 } ^ { n } \alpha _ { i } m _ { i }$ for $\beta \geq 0$ . Then, f is monotonically nonincreasing.

Proof. We compute $\begin{array} { r } { f ^ { \prime } ( \beta ) = \sum _ { i = 1 } ^ { n } m _ { i } \cdot \alpha _ { i } ^ { \prime } ( \beta ) } \end{array}$ , where $\alpha _ { i } ^ { \prime } ( \beta ) = \mathrm { d } \alpha _ { i } / \mathrm { d } \beta$ . The derivative of $\alpha _ { i }$ is

$$
\begin{aligned} { \frac { \operatorname { d } \alpha _ { i } } { \operatorname { d } \beta } } & { { } = \frac { - m _ { i } e ^ { - \beta m _ { i } } \sum _ { j = 1 } ^ { n } e ^ { - \beta m _ { j } } - e ^ { - \beta m _ { i } } \sum _ { j = 1 } ^ { n } ( - m _ { j } ) e ^ { - \beta m _ { j } } } { ( \sum _ { j = 1 } ^ { n } e ^ { - \beta m _ { j } } ) ^ { 2 } } } \\ { } & { { } = \frac { e ^ { - \beta m _ { i } } } { \sum _ { j = 1 } ^ { n } e ^ { - \beta m _ { j } } } \cdot \frac { - m _ { i } \sum _ { j = 1 } ^ { n } e ^ { - \beta m _ { j } } + \sum _ { j = 1 } ^ { n } m _ { j } e ^ { - \beta m _ { j } } } { \sum _ { j = 1 } ^ { n } e ^ { - \beta m _ { j } } } } \\ { } & { { } = \alpha _ { i } \Bigl ( - m _ { i } + \sum _ { j = 1 } ^ { n } \alpha _ { j } m _ { j } \Bigr ) } \\ { } & { { } = \alpha _ { i } ( f ( \beta ) - m _ { i } ) . } \\ \end{aligned}
$$

Therefore,

$$
f ^ { \prime } ( \beta ) = \sum _ { i = 1 } ^ { n } m _ { i } \alpha _ { i } ( f ( \beta ) - m _ { i } ) = - \sum _ { i = 1 } ^ { n } \alpha _ { i } m _ { i } ^ { 2 } + \Bigl ( \sum _ { i = 1 } ^ { n } \alpha _ { i } m _ { i } \Bigr ) ^ { 2 } = - { \operatorname { V a r } } _ { \mathbf { \alpha } } ( m _ { i } ) \leq 0 ,
$$

where $\textstyle \operatorname { V a r } _ { \mathbf { \alpha } } ( m _ { i } ) : = \sum _ { i = 1 } ^ { n } \alpha _ { i } m _ { i } ^ { 2 } - ( \sum _ { i = 1 } ^ { n } \alpha _ { i } m _ { i } ) ^ { 2 }$ denotes the variance of $m _ { i }$ under the distribution $\pmb { \alpha } \in \Delta ^ { n - 1 }$ Since $f ^ { \prime } ( \beta ) \leq 0$ for all $\beta \geq 0$ , the function f is monotonically nonincreasing. □

## C Continuous-time lower bound proof

Here we show the complete proof of Theorem 10. From (4), we can derive the following differential inequality:

$$
\dot { V } ( t ) = - \frac { L ( \mathbf { w } ( t ) ) } { r ( t ) } \left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle \geq - \frac { L ( \mathbf { w } ( t ) ) } { r ( t ) } \| Z \mathbf { \alpha } \| \| P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \| \geq - \frac { L ( \mathbf { w } ( t ) ) } { r ( t ) } \sqrt { 2 V ( t ) } ,
$$

where we used $\begin{aligned} { \| P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \| ^ { 2 } = } & { { } ~ \| \mathbf { u } _ { * } \| ^ { 2 } - \left\langle \mathbf { u } ( t ) , \mathbf { u } _ { * } \right\rangle ^ { 2 } = 1 - ( 1 - V ( t ) ) ^ { 2 } = 2 V ( t ) - V ( t ) ^ { 2 } \leq 2 V ( t ) } \\ \end{aligned}$ . Separating variables, for $V > 0$ we have

$$
\frac { \operatorname { d } \bar { V } } { \sqrt { V } } \geq - \sqrt { 2 } \frac { L ( t ) } { r ( t ) } \mathrm { d } t \quad \stackrel { \mathrm { i n t e g r a t e ~ f r o m ~ 0 ~ t o ~ } t } { \leadsto } \quad \sqrt { V ( t ) } \geq \sqrt { V ( 0 ) } - \frac { 1 } { \sqrt { 2 } } \int _ { 0 } ^ { t } \frac { L ( s ) } { r ( s ) } \mathrm { d } s .
$$

We now bound the integral using the lower bounds on $r ( t )$ from Lemma 4. By defining $T _ { 0 } : = L ( 0 ) ^ { - 1 } \gamma ^ { - 2 } \big [ \operatorname { e x p } \bigl ( \textstyle \frac { \rho + \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { - 2 } } \bigr ) { - 1 } \big ]$ we have

$$
r ( t ) \geq  \begin{cases} { \rho - \gamma ^ { - 2 } \operatorname { l o g } ( 1 + L ( 0 ) \gamma ^ { 2 } t ) } & { \operatorname { i f } t \in [ 0 , T _ { 0 } ] , } \\ { \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t ) } & { \operatorname { i f } t \geq T _ { 0 } , } \\ \end{cases}\tag{12}
$$

At $t = T _ { 0 }$ , we have $\textstyle r ( T _ { 0 } ) { \geq } \frac { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { 2 } } { = : } \underline { { r } } { > } 0$ , where the strict positivity holds from the assumption $L ( 0 ) < e ^ { \rho \gamma ^ { 2 } }$ . We split the integral into two intervals $s \in [ 0 , T _ { 0 } ] \cup ( T _ { 0 } , t )$ . For the first interval $s \in [ 0 , T _ { 0 } ]$ , we combine $r ( s ) \geq \underline { { r } }$ with the upper bound of $L ( s )$ from Lemma 4 to have

$$
\int _ { 0 } ^ { T _ { 0 } } \frac { L ( s ) } { r ( s ) } \mathrm { d } s \leq \frac { 1 } { \underline { { r } } } \int _ { 0 } ^ { T _ { 0 } } \frac { \mathrm { d } s } { L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } s } = \frac { 1 } { \underline { { r } } \gamma ^ { 2 } } \log \left( \frac { L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } T _ { 0 } } { L ( 0 ) ^ { - 1 } } \right) = \frac { \rho + \log L ( 0 ) } { \rho \gamma ^ { 2 } - \log L ( 0 ) } .
$$

For the second interval $s \in ( T _ { 0 } , t ]$ , we combine (12) with the upper bound of $L ( s )$ to have

$$
\int _ { T _ { 0 } } ^ { t } \frac { L ( s ) } { r ( s ) } \mathrm { d } s \leq \int _ { T _ { 0 } } ^ { t } \frac { \mathrm { d } s } { h ( s ) \log h ( s ) } = \frac { 1 } { \gamma ^ { 2 } } \int _ { h ( T _ { 0 } ) } ^ { h ( t ) } \frac { \mathrm { d } \varsigma } { \varsigma } = \frac { 1 } { \gamma ^ { 2 } } \log \biggl ( \frac { \log ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t ) } { \frac { \rho \gamma ^ { 2 } - \log L ( 0 ) } { 1 + \gamma ^ { - 2 } } } \biggr ) ,
$$

where we use the change of variable $\varsigma : = h ( s ) : = \log ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } s )$ . Plugging them back yields

$$
\sqrt { V ( t ) } \geq \sqrt { V ( 0 ) } - \frac { 1 } { \sqrt { 2 } } \left[ \bar { C } _ { 0 } + \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } ( \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \gamma ^ { 2 } t ) ) \right]
$$

$$
\operatorname { w h e r e } \quad \bar { C } _ { 0 } : = \frac { \rho + \operatorname { l o g } L ( 0 ) } { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } - \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } \left( \frac { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { - 2 } } \right) ^ { - \gamma }
$$

Squaring and relaxing the bound by $( a   -   b ) ^ { 2 } \geq a ^ { 2 }   -   2 a b$ , we have the lower bound (11), where $C _ { 0 } : = \sqrt { 2 V ( 0 ) } \bar { C } _ { 0 }$ Lastly, to ensure $V ( t ) \geq \delta$ , we need (lower bound) $\geq \delta$ , which yields

$$
t < \frac { 1 } { \gamma ^ { 2 } } \operatorname { e x p } \biggl [ \operatorname { e x p } \biggl ( \frac { \gamma ^ { 2 } ( V ( 0 ) - C _ { 0 } - \delta ) } { \sqrt { 2 V ( 0 ) } } \biggr ) \biggr ] - \frac { 1 } { L ( 0 ) \gamma ^ { 2 } } .
$$

## D Extension to logistic loss

In this section, we show the extension of the weak alignment analysis to the logistic loss. Specifically, we show Lemmas 11 and 12. Recall notations: with the margin $m _ { i } ( t ) : = \langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \rangle$ , we write

$$
q _ { i } ( t ) : = - \ell ^ { \prime } ( m _ { i } ( t ) ) , \quad G ( t ) : = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } q _ { i } ( t ) , \quad \operatorname { a n d } \quad \alpha _ { i } ( t ) : = \frac { q _ { i } ( t ) } { \sum _ { j = 1 } ^ { n } q _ { j } ( t ) } .
$$

Lemma 11. For the logistic loss, define the problem-dependent constant

$$
\bar { \rho } _ { 0 } : = \frac { 1 - e ^ { - n L ( 0 ) } } { n L ( 0 ) } { ~ a n d ~ } \gamma _ { \ell } : = \gamma \bar { \rho } _ { 0 } .
$$

Then $\mathit { f o r ~ a l l } \; t \geq 0 ,$ , we have $\bar { \rho } _ { 0 } L ( t ) \leq G ( t ) \leq L ( t )$ . Here $\gamma _ { \ell } > 0$ as long as $L ( 0 ) > 0$ . As a corollary, we have $\gamma _ { \ell } L ( t ) \leq \| \nabla L ( t ) \| \leq L ( t )$

Proof. We first derive the upper bound of $\| \nabla L ( t ) \|$

$$
\| \nabla L ( t ) \| = \left\| \frac { 1 } { n } \sum _ { i = 1 } ^ { n } ( - \ell ^ { \prime } ( m _ { i } ( t ) ) ) \cdot \mathbf { z } _ { i } \right\| = G ( t ) \cdot \left\| \sum _ { i = 1 } ^ { n } \frac { q _ { i } ( t ) } { n G ( t ) } \mathbf { z } _ { i } \right\| = G ( t ) \cdot \| Z \mathbf { \alpha } ( t ) \| \leq G ( t ) .
$$

Furthermore, we have

$$
q _ { i } ( t ) = \frac { e ^ { - m _ { i } ( t ) } } { 1 + e ^ { - m _ { i } ( t ) } } = \frac { e ^ { \ell ( m _ { i } ( t ) ) } - 1 } { e ^ { \ell ( m _ { i } ( t ) ) } } = 1 - e ^ { - \ell ( m _ { i } ( t ) ) } \leq \ell ( m _ { i } ( t ) ) ,
$$

which implies $G ( t ) \leq L ( t )$

To derive the lower bound of $G ( t )$ , we use the Weierstrass product inequality $\textstyle \prod _ { i } a _ { i } \geq 1 - \sum _ { i } ( 1 - a _ { i } )$ for $a _ { i } \in [ 0 , 1 ] ;$ with $a _ { i } = e ^ { - \ell ( m _ { i } ( t ) ) }$ , we have

$$
n G ( t ) = \sum _ { i = 1 } ^ { n } ( 1 - e ^ { - \ell ( m _ { i } ( t ) ) } ) \geq 1 - \prod _ { i = 1 } ^ { n } e ^ { - \ell ( m _ { i } ( t ) ) } = 1 - e ^ { - n L ( t ) } ,
$$

which implies

$$
\frac { G ( t ) } { L ( t ) } \geq \frac { 1 - e ^ { - n L ( t ) } } { n L ( t ) } .
$$

Note that the map $\begin{array} { r } { x \mapsto { \frac { 1 - e ^ { - x } } { x } } } \end{array}$ is decreasing on $( 0 , \infty )$ . As $L ( t )$ is nonincreasing due to $\dot { L } = - \| \nabla L \| ^ { 2 } \leq 0$ , we have

$$
\frac { G ( t ) } { L ( t ) } \geq \frac { 1 - e ^ { - n L ( 0 ) } } { n L ( 0 ) } = \bar { \rho } _ { 0 } .
$$

Finally, we have $G \geq \bar { \rho } _ { 0 } L$ . The last corollary is immediate by noting that $\| \nabla L \| = G \| Z \boldsymbol{\alpha} \| \geq \gamma G \geq \gamma _ { \ell } L$ .

Lemma 12. For the logistic loss, we have $\langle \mathbf { u } ( t ) , Z \mathbf { \alpha } ( t ) \rangle \leq [ \langle \mathbf { u } ( t ) , \bar { \mathbf { z } } \rangle ] _ { + }$ for all $t \geq 0$

Proof. Throughout the proof, we fix t and drop its dependency, $\mathrm { e . g . , } m _ { i }$ indicates $m _ { i } ( t ) = \langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \rangle$ . Fix a direction $\mathbf { u } \in \mathbb { S } ^ { d - 1 }$ and write the normalized margin $M _ { i } : = \langle \mathbf { u } , \mathbf { z } _ { i } \rangle$ independent of $r ,$ so that $m _ { i } = r M _ { i }$ and

$$
\alpha _ { i } = \frac { q _ { i } } { \sum _ { j } q _ { j } } = \frac { \sigma ( - r M _ { i } ) } { \sum _ { j } \sigma ( - r M _ { j } ) } , \quad \mathrm { w h e r e } \quad \sigma ( m ) = \frac { 1 } { 1 + e ^ { - m } } .
$$

Let $\varphi ( m )   : =   \ell ^ { \prime \prime } ( m ) / ( - \ell ^ { \prime } ( m ) )   =   \sigma ( m )$ , which is nonnegative and nondecreasing. Define $\bar { M } ( r ) : = \langle \mathbf { u } , Z \mathbf { \alpha } \rangle$ which depends on r through α. The goal of this lemma is to show $\bar { M } ( r ) \leq [ \bar { M } ( 0 ) ] _ { + }$ for $r \geq 0$ . With an abuse of notation, we hereafter often write $\alpha ( r )$ and $q _ { i } ( r )$ to denote the dependency on r.

By elementary algebra, we have

$$
\begin{aligned} { \alpha _ { i } ^ { \prime } ( r ) } & { { } = \frac { q _ { i } ^ { \prime } ( r ) \sum _ { j } q _ { j } ( r ) - q _ { i } ( r ) \sum _ { j } q _ { j } ^ { \prime } ( r ) } { ( \sum _ { j } q _ { j } ( r ) ) ^ { 2 } } } \\ { } & { { } = \alpha _ { i } ( r ) \frac { q _ { i } ^ { \prime } ( r ) } { q _ { i } ( r ) } - \alpha _ { i } ( r ) \frac { \sum _ { j } q _ { j } ^ { \prime } ( r ) } { \sum _ { j } q _ { j } ( r ) } } \\ { } & { { } = - \alpha _ { i } ( r ) \varphi ( m _ { i } ) M _ { i } + \alpha _ { i } ( r ) \sum _ { j = 1 } ^ { n } \alpha _ { j } ( r ) \varphi ( m _ { j } ) M _ { j } . } \\ \end{aligned}
$$

Then, by noting $\begin{array} { r } { \bar { M } = \sum _ { i } \alpha _ { i } M _ { i } } \end{array}$ , we have

$$
\begin{aligned} { \bar { M } ^ { \prime } ( r ) } & { { } = \sum _ { i = 1 } ^ { n } \alpha _ { i } ^ { \prime } ( r ) M _ { i } } \\ { } & { { } = - \sum _ { i = 1 } ^ { n } \alpha _ { i } ( r ) \varphi ( m _ { i } ) M _ { i } ^ { 2 } + \bar { M } ( r ) \sum _ { i = 1 } ^ { n } \alpha _ { i } ( r ) \varphi ( m _ { i } ) M _ { i } } \\ { } & { { } = - \underbrace { \sum _ { i = 1 } ^ { n } \alpha _ { i } ( r ) \varphi ( m _ { i } ) ( M _ { i } - \bar { M } ( r ) ) ^ { 2 } } _ { = : A ( r ) } - \bar { M } ( r ) \underbrace { \sum _ { i = 1 } ^ { n } \alpha _ { i } ( r ) \varphi ( m _ { i } ) ( M _ { i } - \bar { M } ( r ) ) } _ { = : B ( r ) } } \\ { } & { { } = - A ( r ) - \bar { M } ( r ) B ( r ) . } \\ \end{aligned}
$$

Here, we have $A ( r )   \geq   0$ and $B ( r ) \geq 0$ , where the latter satisfies $B ( r )   =   \mathrm { C o v } _ { \pmb { \alpha } } ( \varphi ( m _ { i } ) , M _ { i } )   \geq   0$ because $\varphi ( m _ { i } ) = \sigma ( r M _ { i } )$ is increasing in $M _ { i }$ , namely, $\varphi ( m _ { i } )$ and $M _ { i }$ positively correlates. Then, we divide the cases as follows:

• If $\bar { M } ( r ) > 0$ , then we have $\bar { M } ^ { \prime } ( r ) \leq 0$

• If $\bar { M } ( r ) = 0$ , then we have $\bar { M } ^ { \prime } ( r ) \leq 0$

• (If $\bar { M } ( r ) < 0 ,$ , the sign of $\bar { M } ^ { \prime } ( r )$ is undetermined.)

Thus, as r increases, $\bar { M } ( r )$ never becomes positive for any $r   \geq   r _ { 0 }$ once we have $\bar { M } ( r _ { 0 } )   =   0 ,$ due to the continuity of M¯ . Together with the nonincreasing-ness of $\bar { M } ( r )$ on $\{ r : \bar { M } ( r ) > 0 \}$ , the maximum of M¯ is attained at $r   =   0$ when $\bar { M } ( 0 )   >   0$ , and we have $\begin{array} { r } { \operatorname* { s u p } _ { r \geq 0 } \bar { M } ( r )   \leq   [ \bar { M } ( 0 ) ] _ { + } } \end{array}$ Therefore, we arrive at the conclusion $\langle \mathbf { u } , Z \mathbf { \alpha } \rangle \leq [ \bar { M } ( 0 ) ] _ { + } = [ \langle \mathbf { u } , \bar { \mathbf { z } } \rangle ] _ { + }$ , where $\begin{array} { r } { \bar { \mathbf { z } } = \frac { 1 } { n } \sum _ { i } ^ { - } \mathbf { z } _ { i } } \end{array}$ □

## D.1 Weak alignment result (Proof of Corollary 13)

Finally, we derive the weak alignment time $t = O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa _ { 0 } ( \Delta ) \bar { \rho } _ { 0 } \gamma _ { \ell } ^ { 2 } ) ) )$ . The overall flow remains the same as Theorem 8, so we highlight a few important points only. We begin with the tangential Lyapunov flow:

$$
\dot { V } ( t ) = \frac { 1 } { r ( t ) } \left\langle \nabla L ( \mathbf { w } ( t ) ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle = - \frac { G ( t ) } { r ( t ) } \left\langle Z \mathbf { \alpha } ( t ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle .
$$

By following Lemma 4, we can get the bounds of $G ( t )$ and $r ( t )$ by using the modified self-bounding inequalities (Lemma 11):

$$
G ( t ) \geq \bar { \rho } _ { 0 } L ( t ) \geq \frac { \bar { \rho } _ { 0 } } { L ( 0 ) ^ { - 1 } + t } , \qquad r ( t ) \leq \rho + \frac { 1 } { \gamma _ { \ell } ^ { 2 } } \operatorname { l o g } ( 1 + L ( 0 ) \gamma _ { \ell } ^ { 2 } t ) .
$$

By plugging the ansatz $\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle \geq \kappa$ and the above bounds into V -flow, we have

$$
\dot { V } ( t ) \leq - \frac { \kappa \bar { \rho } _ { 0 } \gamma _ { \ell } ^ { 2 } } { [ L ( 0 ) ^ { - 1 } + t ] [ \rho \gamma _ { \ell } ^ { 2 } + \operatorname { l o g } ( 1 + L ( 0 ) \gamma _ { \ell } ^ { 2 } t ) ] } .
$$

Solving this, we get the weak alignment time $t = O ( \exp ( \exp ( - \delta / \kappa \bar { \rho } _ { 0 } \gamma _ { \ell } ^ { 2 } ) ) )$

Finally, the ansatz $\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle \geq \kappa$ can be justified in the same way as Lemma 6: by replacing the temperature monotonicity for the exponential loss (Lemma 16) with the logistic loss (Lemma 12), Lemma 6 is fixed minimally and we have

$$
\begin{aligned} { \left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle } & { { } \geq \gamma - ( 1 - V ) [ ( 1 - V ) \bar { \gamma } + \sqrt { ( 1 - \bar { \gamma } ^ { 2 } ) ( 2 V - V ^ { 2 } ) } ] _ { + } } \\ { } & { { } = \gamma - ( 1 - V ) [ ( 1 - V ) \bar { \gamma } + \sqrt { ( 1 - \bar { \gamma } ^ { 2 } ) ( 2 V - V ^ { 2 } ) } ] } \\ \end{aligned}
$$

where the positive part $\left[ \cdot \right] _ { \pm }$ can be dropped and the equality holds throughout for $V \leq 1$ . Thus, the ansatz $\left\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \right\rangle \geq \kappa$ is justified with $\kappa = \kappa _ { 0 } ( \Delta )$ , giving the weak alignment time $t = O ( \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa _ { 0 } ( \Delta ) \bar { \rho } _ { 0 } \gamma _ { \ell } ^ { 2 } ) ) )$

## E Discrete-time analysis (full version)

We now extend our analysis to the discrete-time gradient descent setting with stepsize $\eta > 0$ . Recall that the gradient descent iterates w $\mathbf { \tau } ( t + 1 ) = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ for $t = 0 , 1 , 2 , \ldots$ . and we decompose the parameter into $r ( t ) : = \| \mathbf { w } ( t ) \|$ (radial) and $\mathbf { u } ( t ) : = \mathbf { w } ( t ) / r ( t )$ (tangential), where we use the same notation $\mathbf { w } ( t ) ,   r ( t )$ and $\mathbf { u } ( t )$ across the continuous-time and discrete-time cases but it should not be confused. The key challenge in discrete-time analysis is to control the nonlinear terms arising from the normalization $\mathbf { u } ( t ) = \mathbf { w } ( t ) / \| \mathbf { w } ( t ) \|$ after each update. We follow the direct analysis approach by explicitly bounding the discrete updates and showing that they match the continuous-time dynamics up to controlled error terms. To this end, we impose the stepsize choice in Assumption 14, $\eta \leq c _ { 0 }$ min $\{ \rho L ( 0 ) ^ { - 1 } , \gamma ^ { 2 } \}$ for a sufficiently small $c _ { 0 } > 0$ . See Remark 20 below about how this stepsize choice controls discretization error.

Before deriving the discrete analog of Lemma 3, the discrete-time dynamics are shown first.

Lemma 17 (Discrete-time dynamics). For the gradient descent $\mathbf { w } ( t + 1 ) = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ , the radial and tangential components evolve as follows:

$$
\begin{array} { l } { r ( t + 1 ) ^ { 2 } = r ( t ) ^ { 2 } - 2 \eta r ( t ) \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle + \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } , } \\ \end{array}\tag{13}
$$

$$
\mathbf { u } ( t + 1 ) = \frac { r ( t ) \mathbf { u } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) ) } { r ( t + 1 ) } .\tag{14}
$$

Proof. From $\mathbf { w } ( t + 1 ) = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ , we have

$$
\begin{array} { l } { r ( t + 1 ) ^ { 2 } = \| \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } = \| \mathbf { w } ( t ) \| ^ { 2 } - 2 \eta \left\langle \mathbf { w } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle + \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } , } \\ \end{array}
$$

which yields (13) by substituting $\mathbf { w } ( t )   =   r ( t ) \mathbf { u } ( t )$ . The tangential update (14) immediately follows from $\mathbf { u } ( t + 1 ) = \mathbf { w } ( t + 1 ) / r ( t + 1 )$ □

Instead of the time derivatives $\dot { r } ( t )$ and u˙ (t) in the continuous case, we focus on the following discrete-time increments:

$$
\begin{cases} { \Delta r ( t ) } & { : = r ( t + 1 ) - r ( t ) , } \\ { \Delta \mathbf { u } ( t ) } & { : = \mathbf { u } ( t + 1 ) - \mathbf { u } ( t ) . } \\ \end{cases}
$$

The following lemma provides useful bounds on these increments, which are parallel results to the continuoustime dynamics shown in Lemma 3, by controlling the discretization error.

Lemma 18 (Radial/tangential increments). Assume the stepsize satisfies η∥ $\begin{array} { l l } { \| \nabla L ( \mathbf { w } ( t ) ) \| \leq \frac { r ( t ) } { 5 } } \\ \end{array}$ . Then, the following hold:

$$
\Delta r ( t ) = - \eta \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) } \right) ,\tag{15}
$$

$$
\Delta \mathbf { u } ( t ) = - \frac { \eta } { r ( t ) } P _ { \mathbf { u } ( t ) } ^ { \perp } \nabla L ( \mathbf { w } ( t ) ) + O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) .\tag{16}
$$

Proof. To evaluate the radial increment, we use the Taylor expansion $\sqrt { 1 + x } = 1 + x / 2 - x ^ { 2 } / 8 + O ( x ^ { 3 } )$ for $| x | \leq 1 / 2$ . From (13), we have

$$
r ( t + 1 ) = r ( t ) \sqrt { 1 - \frac { 2 \eta \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle } { r ( t ) } + \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } } .
$$

Under the assumption $\eta \| \nabla L ( \mathbf { w } ( t ) ) \| \leq r ( t ) / 5 ,$ , we have

$$
\left| \frac { - 2 \eta \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle } { r ( t ) } + \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right| \leq \frac { 2 \eta \| \nabla L ( \mathbf { w } ( t ) ) \| } { r ( t ) } + \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \leq \frac { 1 } { 2 } ,
$$

which allows us to apply the Taylor expansion to obtain

$$
\begin{aligned} { r ( t + 1 ) } & { { } = r ( t ) \left[ 1 - \frac { \eta \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle } { r ( t ) } + \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { 2 r ( t ) ^ { 2 } } - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) \right] } \\ { } & { { } = r ( t ) - \eta \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) } \right) , } \\ \end{aligned}
$$

which yields (15).

To evaluate the tangential increment, we need to evaluate $( r ( t + 1 ) ) ^ { - 1 } = [ r ( t ) + \Delta r ( t ) ] ^ { - 1 }$ by the Taylor expansion $\begin{array} { r } { \frac { 1 } { 1 + x } = 1 - x + O ( x ^ { 2 } ) } \end{array}$ as follows:

$$
\frac { 1 } { r ( t ) + \Delta r ( t ) } = \frac { 1 } { r ( t ) } \cdot \frac { 1 } { 1 + \frac { \Delta r ( t ) } { r ( t ) } } = r ( t ) ^ { - 1 } \left[ 1 - \frac { \Delta r ( t ) } { r ( t ) } + O \left( \frac { \Delta r ( t ) ^ { 2 } } { r ( t ) ^ { 2 } } \right) \right] .
$$

This expansion leads the tangential dynamics (14) to

$$
\begin{aligned} { \mathbf { u } ( t + 1 ) } & { { } = \frac { r ( t ) } { r ( t + 1 ) } \mathbf { u } ( t ) - \frac { \eta } { r ( t + 1 ) } \nabla L ( \mathbf { w } ( t ) ) } \\ { } & { { } = \left[ 1 - \frac { \Delta r ( t ) } { r ( t ) } + O \left( \frac { \Delta r ( t ) ^ { 2 } } { r ( t ) ^ { 2 } } \right) \right] \mathbf { u } ( t ) - \frac { \eta } { r ( t ) } \left[ 1 - \frac { \Delta r ( t ) } { r ( t ) } + O \left( \frac { \Delta r ( t ) ^ { 2 } } { r ( t ) ^ { 2 } } \right) \right] \nabla L ( \mathbf { w } ( t ) ) } \\ { } & { { } = \mathbf { u } ( t ) - \frac { \eta } { r ( t ) } \nabla L ( \mathbf { w } ( t ) ) - \frac { \Delta r ( t ) } { r ( t ) } \mathbf { u } ( t ) + O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) . } \\ \end{aligned}
$$

Substituting the radial increment (15) into the third term, we obtain

$$
\frac { \Delta r ( t ) } { r ( t ) } \mathbf { u } ( t ) = - \frac { \eta } { r ( t ) } \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle \mathbf { u } ( t ) - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) .
$$

Plugging this back, we have

$$
\begin{aligned} { \mathbf { u } ( t + 1 ) } & { { } = \mathbf { u } ( t ) - \frac { \eta } { r ( t ) } \left[ \nabla L ( \mathbf { w } ( t ) ) - \left\langle \mathbf { u } ( t ) , \nabla L ( \mathbf { w } ( t ) ) \right\rangle \mathbf { u } ( t ) \right] + O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) } \\ { } & { { } = \mathbf { u } ( t ) - \frac { \eta } { r ( t ) } P _ { \mathbf { u } ( t ) } ^ { \perp } \nabla L ( \mathbf { w } ( t ) ) + O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) , } \\ \end{aligned}
$$

which yields (16).

## E.1 Discrete-time risk and radial bounds

We now establish discrete-time analogs of the risk and radial bounds in Lemma 4. These bounds control the decay of the risk and growth of the radial norm throughout the discrete gradient descent dynamics.

Lemma 19 (Discrete-time loss and radial bounds). Let $\rho : = r ( 0 )$ and assume $L ( 0 ) < e ^ { \rho \gamma ^ { 2 } }$ . For discrete-time gradient descent with $t \geq 0$ , we have

$$
\frac { 1 } { L ( 0 ) ^ { - 1 } + \eta t } \lesssim L ( \mathbf { w } ( t ) ) \lesssim \frac { 1 } { L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t } ,\tag{17}
$$

$$
\rho - \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } ( 1 + L ( 0 ) \eta \gamma ^ { 2 } t ) \lesssim r ( t ) \lesssim \rho + \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } ( 1 + L ( 0 ) \eta \gamma ^ { 2 } t ) ,\tag{18}
$$

$$
r ( t ) \gtrsim \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t ) ,\tag{19}
$$

where $O ( 1 )$ -multiplicative negligible error is hidden in $$\stackrel { \leftrightarrow } { \underset { \sim } { \sim } } \stackrel { \leftrightarrow } { \underset { \cdot } { \sim } }$$

Proof. Upper bound on $L ( \mathbf { w } ( t ) )$ . By expanding the risk $L ( \mathbf { w } ( t ) )$ along the gradient descent dynamics, we have

$$
\begin{aligned} { L ( \mathbf { w } ( t + 1 ) ) } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } e ^ { - \langle \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) ) , \mathbf { z } _ { i } \rangle } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } e ^ { - \langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \rangle } e ^ { \eta \langle \nabla L ( \mathbf { w } ( t ) ) , \mathbf { z } _ { i } \rangle } } \\ { } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } e ^ { - \langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \rangle } \left[ 1 + \eta \left\langle \nabla L ( \mathbf { w } ( t ) ) , \mathbf { z } _ { i } \right\rangle + O ( \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } ) \right] } \\ { } & { { } = L ( \mathbf { w } ( t ) ) - \eta \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } + O ( \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } ) , } \\ \end{aligned}
$$

where the Taylor expansion $e ^ { x }   =   1   +   x   +   O ( x ^ { 2 } )$ is used. By the self-bounding property (3), we have $\gamma L ( \mathbf { w } ( t ) ) \leq \| \nabla L ( \mathbf { w } ( t ) ) \|$ , which yields

$$
L ( \mathbf { w } ( t + 1 ) ) \leq L ( \mathbf { w } ( t ) ) - \eta \gamma ^ { 2 } L ( \mathbf { w } ( t ) ) ^ { 2 } + O ( \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ^ { 2 } ) .\tag{20}
$$

Now, we invert both sides and take the telescoping sum:

$$
\begin{aligned} { \frac { 1 } { L ( \mathbf { w } ( t + 1 ) ) } } & { { } \geq \frac { 1 } { L ( \mathbf { w } ( t ) ) [ 1 - \eta \gamma ^ { 2 } L ( \mathbf { w } ( t ) ) + O ( \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ) ] } } \\ { } & { { } \geq \frac { 1 } { L ( \mathbf { w } ( t ) ) } \left[ 1 + \eta \gamma ^ { 2 } L ( \mathbf { w } ( t ) ) - O ( \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ) \right] } \\ { } & { { } = \frac { 1 } { L ( \mathbf { w } ( t ) ) } + \eta \gamma ^ { 2 } \cdot \underbrace { ( 1 - O ( \eta \gamma ^ { - 2 } ) ) } _ { O ( 1 ) - \operatorname { d i s c r e t i z a t i o n ~ e r r o r } } } \\ { } & { { } \gtrsim \frac { 1 } { L ( \mathbf { w } ( t ) ) } + \eta \gamma ^ { 2 } , } \\ \end{aligned}
$$

where we use $$\frac { 1 } { 1 - x } \geq 1 + x$ (when $0 < x < 1 / 2 )$$ at the second inequality and the stepsize choice $\eta \leq c _ { 0 } \gamma ^ { 2 }$ at the last inequality. Telescoping yields

$$
\frac { 1 } { L ( \mathbf { w } ( t ) ) } - \frac { 1 } { L ( 0 ) } \gtrsim \eta \gamma ^ { 2 } t \quad \leadsto \quad L ( \mathbf { w } ( t ) ) \lesssim \frac { 1 } { L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t } ,
$$

where we used $\begin{array} { r } { \frac { 1 } { 1 - x } = 1 + x - O ( x ^ { 2 } ) } \end{array}$ in the second argument.

Lower bound on $L ( \mathbf { w } ( t ) )$ . Similarly, the risk expansion with $e ^ { x } \geq 1 + x$ leads to

$$
L ( \mathbf { w } ( t + 1 ) ) \geq \frac { 1 } { n } \sum _ { i = 1 } ^ { n } e ^ { - \left\langle \mathbf { w } ( t ) , \mathbf { z } _ { i } \right\rangle } \left[ 1 + \eta \left\langle \nabla L ( \mathbf { w } ( t ) ) , \mathbf { z } _ { i } \right\rangle \right] \geq L ( \mathbf { w } ( t ) ) - \eta L ( \mathbf { w } ( t ) ) ^ { 2 } ,
$$

where the self-bounding property $\| \nabla L ( \mathbf { w } ) \|   \leq   L ( \mathbf { w } ( t ) )$ (3) is used. Taking the reciprocals with $\begin{array} { r } { \frac { 1 } { 1 - x } = } \end{array}$ $1 + x + O ( x ^ { 2 } )$ (when $0 < x < 1 / 2 )$ , we have

$$
\begin{aligned} { \frac { 1 } { L ( \mathbf { w } ( t + 1 ) ) } } & { { } \leq \frac { 1 } { L ( \mathbf { w } ( t ) ) [ 1 - \eta L ( \mathbf { w } ( t ) ) ] } } \\ { } & { { } = \frac { 1 } { L ( \mathbf { w } ( t ) ) } \left[ 1 + \eta L ( \mathbf { w } ( t ) ) + O ( \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ^ { 2 } ) \right] } \\ { } & { { } = \frac { 1 } { L ( \mathbf { w } ( t ) ) } + \eta + O ( \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ) . } \\ \end{aligned}
$$

Taking the telescoping sum from 0 to $t - 1$ yields

$$
\begin{aligned} { \frac { 1 } { L ( \mathbf { w } ( t ) ) } } & { { } \leq \frac { 1 } { L ( 0 ) } + \eta t + O ( \eta ^ { 2 } ) \sum _ { s = 0 } ^ { t - 1 } L ( \mathbf { w } ( s ) ) } \\ { } & { { } \lesssim \frac { 1 } { L ( 0 ) } + \eta t + O ( \eta ^ { 2 } ) \cdot \int _ { 0 } ^ { t } \frac { \operatorname { d }  s } { L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } s } } \\ { } & { { } = \frac { 1 } { L ( 0 ) } + \eta t + O ( \eta ) \cdot \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } ( 1 + L ( 0 ) \eta \gamma ^ { 2 } t ) } \\ { } & { { } \lesssim \frac { 1 } { L ( 0 ) } + \eta t , } \\ \end{aligned}
$$

where we used the upper bound of $L ( \mathbf { w } ( s ) )$ already derived. Lastly, taking the reciprocal gives

$$
L ( \mathbf { w } ( t ) ) \gtrsim \frac { 1 } { L ( 0 ) ^ { - 1 } + \eta t } = \frac { 1 } { L ( 0 ) ^ { - 1 } + \eta t } .
$$

Upper bound on $r ( t )$ . By plugging $\langle \mathbf { u } , \nabla L ( \mathbf { w } ) \rangle \geq - \| \nabla L ( \mathbf { w } ) \| \geq - L ( \mathbf { w } )$ (the second inequality follows from the self-bounding property (3)) into Lemma 18, we have

$$
\Delta r ( s ) \leq \eta L ( \mathbf { w } ( s ) ) - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( s ) ) \| ^ { 2 } } { r ( s ) } \right) \lesssim \eta L ( \mathbf { w } ( s ) ) ,
$$

where the second inequality uses the stepsize choice and self-bounding $\| \nabla L ( \mathbf { w } ) \|   \leq   L ( \mathbf { w } )$ . Taking the telescoping sum from 0 to $t - 1$ leads to

$$
\begin{aligned}r(t) & \lesssim \rho + \eta \sum_{s=0}^{t-1} L(\mathbf{w}(s)) \\& \leq \rho + \eta \sum_{s=0}^{t-1} \frac{1}{L(0)^{-1} + \eta \gamma^2 s} \\& \leq \rho + \eta \int_{0}^{t} \frac{\mathrm{d}s}{L(0)^{-1} + \eta \gamma^2 s} \\& = \rho + \frac{1}{\gamma^2} \log(1 + L(0) \eta \gamma^2 t),\end{aligned}
$$

where we used the upper bound of $L ( \mathbf { w } ( s ) )$ in (17).

Lower bounds on $r ( t )$ . Similarly, by plugging $\langle \mathbf { u } , \nabla L ( \mathbf { w } ) \rangle \leq \| \nabla L ( \mathbf { w } ) \| \leq L ( \mathbf { w } )$ and the stepsize choice into Lemma 18, we have

$$
\Delta r ( s ) \geq - \eta L ( \mathbf { w } ( s ) ) - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( s ) ) \| ^ { 2 } } { r ( s ) } \right) \gtrsim - \eta L ( \mathbf { w } ( s ) ) .
$$

Taking the telescoping sum from 0 to $t - 1$ leads to

$$
r ( t ) \gtrsim \rho - \eta \sum _ { s = 0 } ^ { t - 1 } L ( \mathbf { w } ( s ) ) \geq \rho - \frac { 1 } { \gamma ^ { 2 } } \operatorname { l o g } ( 1 + L ( 0 ) \eta \gamma ^ { 2 } t ) .
$$

The last bound (19) can be similarly shown to Lemma 4 and hence we omit the proof.

Remark 20. At this point, we revisit the stepsize choice $\eta \leq c _ { 0 }$ min $\{ \rho L ( 0 ) ^ { - 1 } , \gamma ^ { 2 } \}$ in Assumption $1 4$ . This choice ensures the following two conditions hold throughout the discrete-time analysis:

1. Local gradient condition: $\eta \| \nabla L ( \mathbf { w } ( t ) ) \| \leq r ( t ) / 5$ for all $t \geq 0$ . This condition was used in Lemma 18 to establish the radial/tangential increments formula. We verify this by induction. $A t \; t = 0$ , the self-bounding property (3) gives $\eta \| \nabla L ( \mathbf { w } ( 0 ) ) \| \leq \eta L ( 0 ) \leq c _ { 0 } \rho < \rho / 5$ . For the inductive step, suppose $\eta L ( \mathbf { w } ( t ) ) \leq c _ { 0 } r ( t )$ holds at step t. By Lemma 18, we have

$$
r ( t + 1 ) \geq r ( t ) - \eta L ( \mathbf { w } ( t ) ) - O \left( \frac { \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ^ { 2 } } { r ( t ) } \right) \geq r ( t ) \left( 1 - c _ { 0 } - O ( c _ { 0 } ^ { 2 } ) \right) .
$$

$B y$ the one-step update in (20) (see the proof of Lemma 19),

$$
\begin{aligned} { L ( \mathbf { w } ( t + 1 ) ) } & { { } \leq L ( \mathbf { w } ( t ) ) \left( 1 - \eta \gamma ^ { 2 } L ( \mathbf { w } ( t ) ) + O ( \eta ^ { 2 } L ( \mathbf { w } ( t ) ) ) \right) } \\ { } & { { } = L ( \mathbf { w } ( t ) ) \left( 1 - \eta \gamma ^ { 2 } L ( \mathbf { w } ( t ) ) ( 1 - O ( \eta \gamma ^ { - 2 } ) ) \right) . } \\ \end{aligned}
$$

A sufficiently small $c _ { 0 }$ (and hence small $\eta \gamma ^ { - 2 } )$ yields $1 - O ( \eta \gamma ^ { - 2 } ) > 0$ , so $L ( \mathbf { w } ( t + 1 ) ) \leq L ( \mathbf { w } ( t ) )$ . Thus, for a sufficiently small $c _ { 0 }$ , the induction can be closed as follows:

$$
\frac { \eta L ( \mathbf { w } ( t + 1 ) ) } { r ( t + 1 ) } \leq \frac { \eta L ( \mathbf { w } ( t ) ) } { r ( t ) ( 1 - c _ { 0 } - O ( c _ { 0 } ^ { 2 } ) ) } \leq \frac { c _ { 0 } } { 1 - c _ { 0 } - O ( c _ { 0 } ^ { 2 } ) } < \frac { 1 } { 5 } .
$$

2. Discretization error: The risk/radial bounds, originally shown in Lemma 4 for the gradient flow, incur discretization error in Lemma 19 for the discrete-time dynamics, which is multiplicatively up to $1   -   O ( \eta \gamma ^ { - 2 } )$ and thus can be negligible with the stepsize choice $\eta \leq c _ { 0 } \gamma ^ { 2 }$ . Subsequently, we take the telescoping sum in Sections E.2 and $E . { \mathcal { B } } ,$ where this discretization error is not propagated.

## E.2 Upper bound

To establish the early-stage alignment, we show the weak alignment and escape stages, respectively, as in the continuous case. First, we show the discrete analog of Lemma 5 (weak alignment).

Lemma 21. For an absolute constant $\kappa   >   0$ , assume the following uniform lower bound holds during $t = 0 , 1 , \ldots , T _ { 1 } \colon \langle Z \mathbf { \alpha } ( t ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \rangle \geq \kappa$ . Then, we have

$$
V ( t ) \leq V ( 0 ) - \frac { \kappa \gamma ^ { 2 } } { 2 } \operatorname { l o g } \left( 1 + \frac { \operatorname { l o g } ( L ( 0 ) \eta \gamma ^ { 2 } t ) } { \rho \gamma ^ { 2 } + \operatorname { l o g } 2 } \right)
$$

for $t = 0 , 1 , \ldots , T _ { 1 }$ . For $\delta > 0 _ { \mathrm { , } }$ , if the uniform bound holds during $t \in [ 0 , T _ { 1 } ]$ with $T _ { 1 } = O ( \eta ^ { - 1 } \exp ( \exp ( - \delta / \kappa \gamma ^ { 2 } ) ) )$ we have $V ( t ) \leq \delta$ after T<sub>1</sub> iterations.

Proof. By Lemma 18, the discrete increment of the tangential alignment $V ( t )$ can be written as

$$
\begin{aligned} { \Delta V ( t ) } & { { } : = V ( t + 1 ) - V ( t ) = - \left\langle \Delta \mathbf { u } ( t ) , \mathbf { u } _ { * } \right\rangle } \\ { } & { { } = \frac { \eta } { r ( t ) } \left\langle \nabla L ( \mathbf { w } ( t ) ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) } \\ { } & { { } = - \frac { \eta L ( \mathbf { w } ( t ) ) } { r ( t ) } \left\langle Z \alpha ( t ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) } \\ { } & { { } \lesssim - \frac { \kappa \eta L ( \mathbf { w } ( t ) ) } { r ( t ) } , } \\ \end{aligned}\tag{21}
$$

where the uniform bound $\langle Z \mathbf { \alpha } , P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \rangle \geq \kappa$ and the stepsize choice are collectively used at the last inequality. With Lemma 19, the telescoping sum is taken for $L ( \mathbf { w } ( s ) ) / r ( s )$ as follows:

$$
\begin{aligned} { \sum _ { s = 0 } ^ { t - 1 } \frac { L ( \mathbf { w } ( s ) ) } { r ( s ) } } & { { } \gtrsim \sum _ { s = 0 } ^ { t - 1 } \frac { 1 } { ( L ( 0 ) ^ { - 1 } + \eta s ) [ \rho + \gamma ^ { - 2 } \operatorname { l o g } ( 1 + L ( 0 ) \eta \gamma ^ { 2 } s ) ] } } \\ { } & { { } \geq \frac { \gamma ^ { 2 } } { \eta } \int _ { 0 } ^ { t } \frac { \operatorname { d } s } { ( L ( 0 ) ^ { - 1 } \eta ^ { - 1 } + s ) [ \rho \gamma ^ { 2 } + \operatorname { l o g } ( 1 + L ( 0 ) \eta \gamma ^ { 2 } s ) ] } } \\ { } & { { } \geq \frac { \gamma ^ { 2 } } { \eta } \frac { 1 } { 2 ( \rho \gamma ^ { 2 } + \operatorname { l o g } ( 1 + \gamma ^ { 2 } ) ) } + \frac { \gamma ^ { 2 } } { 2 \eta } \operatorname { l o g } \left( 1 + \frac { \operatorname { l o g } ( L ( 0 ) \eta \gamma ^ { 2 } t ) } { \rho \gamma ^ { 2 } + \operatorname { l o g } 2 } \right) , } \\ \end{aligned}
$$

where we use Lemma 15 with $a : = L ( 0 ) ^ { - 1 } \eta ^ { - 1 } ,   b : = \rho \gamma ^ { 2 }$ , and $c : = L ( 0 ) \eta \gamma ^ { 2 }$ . Therefore, we have

$$
\begin{aligned} { V ( t ) } & { { } \lesssim V ( 0 ) - \frac { \kappa \gamma ^ { 2 } } { 2 ( \rho \gamma ^ { 2 } + \operatorname { l o g } ( 1 + \gamma ^ { 2 } ) ) } - \frac { \kappa \gamma ^ { 2 } } { 2 } \operatorname { l o g } \left( 1 + \frac { \operatorname { l o g } ( L ( 0 ) \eta \gamma ^ { 2 } t ) } { \rho \gamma ^ { 2 } + \operatorname { l o g } 2 } \right) } \\ { } & { { } \leq V ( 0 ) - \frac { \kappa \gamma ^ { 2 } } { 2 } \operatorname { l o g } \left( 1 + \frac { \operatorname { l o g } ( L ( 0 ) \eta \gamma ^ { 2 } t ) } { \rho \gamma ^ { 2 } + \operatorname { l o g } 2 } \right) . } \\ \end{aligned}
$$

To achieve $V ( t ) \leq \delta$ , we need (upper bound) $\leq \delta ,$ which yields

$$
t \gtrsim \frac { 1 } { L ( 0 ) \eta \gamma ^ { 2 } } \operatorname { e x p } \left\{ ( \rho \gamma ^ { 2 } + \operatorname { l o g } 2 ) \left[ \operatorname { e x p } \left( \frac { 2 ( V ( 0 ) - \delta ) } { \kappa \gamma ^ { 2 } } \right) - 1 \right] \right\} = O \left( \frac { \operatorname { e x p } ( \operatorname { e x p } ( - \delta / \kappa \gamma ^ { 2 } ) ) } { \eta } \right) .
$$

Next, we show the discrete analog of Lemma 7 (escape from poor initialization).

Lemma 22. Let $W ( t ) : = \langle \mathbf { w } ( t ) , \mathbf { u } _ { * } \rangle = r ( t ) ( 1   -   V ( t ) )$ be the parameter projection, and $\begin{array} { r } { T _ { e s c a p e } = \frac { 1 } { \eta L ( 0 ) } \left\{ \exp ( \rho \gamma ^ { - 1 } [ V ( 0 ) - 1 ] ) - 1 \right\} } \end{array}$ $\mathit { I f }   V ( 0 ) > 1$ , then the parameter eventually escapes from the bad initialization, namely, $V ( t ) \leq 1$ holds after $t \geq T _ { e s c a p e }$ iterations.

Proof. With $\langle \mathbf { u } _ { * } , Z \pmb { \alpha } \rangle \geq \gamma$ and Lemma 19, we derive the discrete increment of $W ( t )$ (t) as follows. From the gradient descent update $\mathbf { w } ( t + 1 ) = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ , we have

$$
W ( t + 1 ) - W ( t ) = - \eta \left\langle \nabla L ( \mathbf { w } ( t ) ) , \mathbf { u } _ { * } \right\rangle = \eta L ( \mathbf { w } ( t ) ) \left\langle \mathbf { u } _ { * } , Z \mathbf { \alpha } ( t ) \right\rangle \gtrsim \frac { \eta \gamma } { L ( 0 ) ^ { - 1 } + \eta t } .
$$

Summing from $s = 0$ to $s = t - 1$ , we have

$$
W ( t ) \gtrsim W ( 0 ) + \eta \gamma \sum _ { s = 0 } ^ { t - 1 } \frac { 1 } { L ( 0 ) ^ { - 1 } + \eta s } \geq W ( 0 ) + \eta \gamma \int _ { 0 } ^ { t } \frac { \operatorname { d }  s } { L ( 0 ) ^ { - 1 } + \eta s } \geq W ( 0 ) + \gamma \operatorname { l o g } ( 1 + \eta L ( 0 ) t ) .
$$

To escape from poor initialization (or to have $V ( t ) \leq 1 )$ , it is sufficient to have $W ( t ) = r ( t ) ( 1 - V ( t ) ) \geq 0$ Hence, by solving $W ( 0 ) + \gamma \operatorname { l o g } ( 1 + \eta L ( 0 ) t ) \geq 0$ , we have $t \geq T _ { \mathrm { e s c a p e } } .$ □

We now state the upper bound of the tangential alignment for discrete-time gradient descent. The parameter first escapes from a bad initialization (Lemma 22; escape stage), and then weakly aligns with the max-margin direction (Lemma 21; weak alignment stage).

Theorem 23. Under Assumption 1, consider the discrete-time gradient descent w $\mathbf { \nabla } ( t   +   1 ) = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ There exists a problem-dependent threshold $\bar { \delta } > 0$ such that the following holds: pick a fixed constant $\Delta > \bar { \delta }$ then for any $\delta > \Delta$ , the tangential alignment achieves $V ( t )   \leq   \delta$ after $t   =   O ( \eta ^ { - 1 } \exp ( \exp ( - \delta / \kappa _ { 0 } ( \Delta ) \gamma ^ { 2 } ) ) )$ iterations.

Proof. The proof is the same as the continuous case, Theorem 8. Note that our geometric lemma (Lemma 6) carries over to the discrete case. Therefore, Lemma 22 establishes the escape stage, and the weak alignment stage follows by combining Lemmas 21 and 6. □

Theorem 23 confirms that the early-stage weak alignment phenomenon observed in continuous time persists in the discrete-time setting. The two-stage structure—escaping followed by weak alignment—is identical to the continuous-time case.

## E.3 Lower bound

We now establish a lower bound on the tangential alignment $V ( t )$ during the early stage for discrete-time gradient descent. Again we establish a matching lower bound, ensuring the tightness of the analysis in the discrete-time setting. In this lower bound, we show the least elapsed time necessary for achieving weak alignment $V ( t ) \approx 1 - \gamma$ . This error tolerance is reasonably chosen for the early stage; see the discussion in Section 3.1.

Theorem 24. Fix $\delta > 0$ and assume $L ( 0 ) < e ^ { \rho \gamma ^ { 2 } }$ . Under Assumption $I , \; \mathit { f o r } \; t = 0 , 1 , \ldots , T _ { 1 }$ , the parameter following the discrete-time gradient descent $\mathbf { w } ( t + 1 ) = \mathbf { w } ( t ) - \eta \nabla L ( \mathbf { w } ( t ) )$ satisfies

$$
V ( t ) \geq V ( 0 ) - C - 2 \gamma ^ { - 2 } \sqrt { V ( 0 ) } \operatorname { l o g } ( \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t ) ) ,\tag{22}
$$

where $C > 0$ is a problem-dependent constant. In addition, for $\delta > 1 - \gamma ,   V ( t ) \geq \delta$ holds during $t \in [ 0 , T _ { 1 } ]$ with $T _ { 1 } = \Omega ( \eta ^ { - 1 } \exp ( \exp ( - \delta ) ) )$ .

Proof. From the discrete increment of $V ( t )$ in (21), we have

$$
\begin{aligned} { \Delta V ( t ) } & { { } = \frac { \eta L ( \mathbf { w } ( t ) ) } { r ( t ) } \left\langle Z \mathbf { \alpha } ( t ) , P _ { \mathbf { u } ( t ) } ^ { \perp } \mathbf { u } _ { * } \right\rangle - O \left( \frac { \eta ^ { 2 } \| \nabla L ( \mathbf { w } ( t ) ) \| ^ { 2 } } { r ( t ) ^ { 2 } } \right) } \\ { } & { { } \gtrsim - \frac { \eta L ( \mathbf { w } ( t ) ) } { r ( t ) } \sqrt { 2 V ( t ) } , } \\ \end{aligned}\tag{23}
$$

where the bound follows from $\begin{aligned} { \| Z \mathbf { \alpha } \| \leq 1 , \| P _ { \mathbf { u } } ^ { \perp } \mathbf { u } _ { * } \| ^ { 2 } \leq 2 V ( t ) } \\ \end{aligned}$ (see the proof of Theorem 24), $\| \nabla L ( \mathbf { w } ( t ) ) \| \leq$ $L ( \mathbf { w } ( t ) )$ (the self-bounding property (3)), and the stepsize choice, collectively. Rearranging, for $V ( t ) > 0$ we have the discrete inequality

$$
\frac { \Delta V ( t ) } { \sqrt { V ( t ) } } \gtrsim - \sqrt { 2 } \frac { \eta L ( \mathbf { w } ( t ) ) } { r ( t ) } .\tag{24}
$$

By the Taylor expansion $\begin{array} { r } { \sqrt { V + \Delta V } = \sqrt { V } + \frac { \Delta V } { 2 \sqrt { V } } - O \left( \frac { ( \Delta V ) ^ { 2 } } { V ^ { 3 / 2 } } \right) } \end{array}$ , we have

$$
\begin{aligned} { \frac { \Delta V ( s ) } { \sqrt { V ( s ) } } } & { { } = 2 \left[ \sqrt { V ( s + 1 ) } - \sqrt { V ( s ) } \right] + O \left( \frac { ( \Delta V ( s ) ) ^ { 2 } } { V ( s ) ^ { 3 / 2 } } \right) } \\ { } & { { } \leq 2 \left[ \sqrt { V ( s + 1 ) } - \sqrt { V ( s ) } \right] + O \left( \frac { \eta ^ { 2 } L ( \mathbf { w } ( s ) ) ^ { 2 } } { \chi r ( s ) ^ { 2 } } \right) , \quad ( \chi : = ( \gamma ( 1 - \gamma ) ) ^ { 3 / 2 } ) } \\ \end{aligned}
$$

where $| \Delta V ( s ) | \lesssim \eta L ( \mathbf { w } ( s ) ) / r ( s )$ (from (23)) and $V ( s ) \geq \gamma ( 1 - \gamma )$ (maintained before achieving $V ( t ) \leq 1 - \gamma ;$ see the discussion after Theorem 8) are used. Summing from $s = 0$ to $s = t - 1$ yields

$$
\begin{aligned} { \sum _ { s = 0 } ^ { t - 1 } \frac { \Delta V ( s ) } { \sqrt { V ( s ) } } } & { { } \leq 2 ( \sqrt { V ( t ) } - \sqrt { V ( 0 ) } ) + O \left( \frac { \eta ^ { 2 } } { \chi } \sum _ { s = 0 } ^ { t - 1 } \frac { L ( \mathbf { w } ( s ) ) ^ { 2 } } { r ( s ) ^ { 2 } } \right) } \\ { } & { { } \leq 2 ( \sqrt { V ( t ) } - \sqrt { V ( 0 ) } ) + O \left( \frac { \eta } { \chi } \sum _ { s = 0 } ^ { t - 1 } \frac { L ( \mathbf { w } ( s ) ) } { r ( s ) } \right) , } \\ \end{aligned}
$$

where we used the stepsize choice in the last inequality. Combining this with (24), we have

$$
\sqrt { V ( t ) } - \sqrt { V ( 0 ) } \gtrsim - \frac { \eta ( 1 + O ( \chi ) ) } { \sqrt { 2 } } \sum _ { s = 0 } ^ { t - 1 } \frac { L ( \mathbf { w } ( s ) ) } { r ( s ) } .\tag{25}
$$

We now bound the sum using Lemma 19. Defining $\textstyle T _ { 0 } : = \frac { 1 } { L ( 0 ) \eta \gamma ^ { 2 } } \big [ \operatorname { e x p } \bigl ( \frac { \rho + \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { - 2 } } \bigr ) { - 1 } \big ]$ , we have

$$
r ( t ) \geq  \begin{cases} { \rho - \gamma ^ { - 2 } \operatorname { l o g } ( 1 + L ( 0 ) \eta \gamma ^ { 2 } t ) } & { \operatorname { i f } t \in [ 0 , T _ { 0 } ] , } \\ { \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t ) } & { \operatorname { i f } t \geq T _ { 0 } . } \\ \end{cases}\tag{26}
$$

$At $t = T _ { 0 }$$ , we have $\textstyle r ( T _ { 0 } ) { \geq } \frac { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { 2 } } { = : } \underline { { r } } { > } 0$ , where the strict positivity holds from the assumption $L ( 0 ) < e ^ { \rho \gamma ^ { 2 } }$ . We split the sum into two intervals $s \in [ 0 , T _ { 0 } ] \cup [ T _ { 0 } + 1 , t - 1 ]$ . For the first interval $s \in [ 0 , T _ { 0 } ]$ we combine $r ( s ) \geq \underline { { r } }$ with the upper bound of $L ( s )$ from Lemma 19 to have

$$
\sum _ { s = 0 } ^ { T _ { 0 } } \frac { L ( \mathbf { w } ( s ) ) } { r ( s ) } \leq \frac { 1 } { \underline { { r } } } \left[ L ( 0 ) + \int _ { 0 } ^ { T _ { 0 } } \frac { \operatorname { d } s } { L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } s } \right] = \frac { 1 } { \underline { { r } } } \left[ L ( 0 ) + \frac { \rho + \operatorname { l o g } L ( 0 ) } { \eta ( 1 + \gamma ^ { 2 } ) } \right] .
$$

For the second interval $s \in [ T _ { 0 } + 1 , t - 1 ]$ , we combine (26) with the upper bound of $L ( s )$ to have

$$
\sum _ { s = T _ { 0 } + 1 } ^ { t - 1 } \frac { L ( \mathbf { w } ( s ) ) } { r ( s ) } \leq \int _ { T _ { 0 } } ^ { t } \frac { \operatorname { d } s } { h ( s ) \operatorname { l o g } h ( s ) } = \frac { 1 } { \eta \gamma ^ { 2 } } \int _ { h ( T _ { 0 } ) } ^ { h ( t ) } \frac { \operatorname { d } \varsigma } { \varsigma } = \frac { 1 } { \eta \gamma ^ { 2 } } \operatorname { l o g } \left( \frac { \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t ) } { \frac { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { - 2 } } } \right) ,
$$

where we use the change of variable $\varsigma : = h ( s ) : = \log ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } s )$ . Thus, we combine these two intervals to have

$$
\sum _ { s = 0 } ^ { t - 1 } \frac { L ( \mathbf { w } ( s ) ) } { r ( s ) } \leq \frac { ( 1 + \gamma ^ { 2 } ) L ( 0 ) } { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } + \frac { \rho + \operatorname { l o g } L ( 0 ) } { \eta ( \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) ) } + \frac { 1 } { \eta \gamma ^ { 2 } } \operatorname { l o g } \left( \frac { \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t ) } { \frac { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { - 2 } } } \right) .
$$

$\mathrm { B y }$ plugging this back into (25), we have

$$
\begin{aligned} { } & { { } \sqrt { V ( t ) } \gtrsim \sqrt { V ( 0 ) } } \\ { } & { { } - \frac { \eta ( 1 + O ( \chi ) ) } { \sqrt { 2 } } \Bigg [ \frac { ( 1 + \gamma ^ { 2 } ) L ( 0 ) } { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } + \frac { \rho + \operatorname { l o g } L ( 0 ) } { \eta ( \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) ) } + \frac { 1 } { \eta \gamma ^ { 2 } } \operatorname { l o g } \Bigg ( \frac { \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t ) } { \frac { \rho \gamma ^ { 2 } - \operatorname { l o g } L ( 0 ) } { 1 + \gamma ^ { - 2 } } } \Bigg ) \Bigg ] . } \\ \end{aligned}
$$

By squaring both sides and relaxing the lower bound by $(a - b)^{2} \geq a^{2} - 2ab$ , we have

$$
V ( t ) \gtrsim V ( 0 ) - C _ { 0 } - \underbrace { \frac { \sqrt { 2 V ( 0 ) } ( 1 + O ( \chi ) ) } { \gamma ^ { 2 } } } _ { = : C _ { 1 } } \operatorname { l o g } \left( \operatorname { l o g } ( L ( 0 ) ^ { - 1 } + \eta \gamma ^ { 2 } t ) \right) ,
$$

where we can take a problem-dependent constant $C _ { 0 }$ . Lastly, to ensure $V ( t ) \geq \delta ,$ , we need (lower bound) $\geq \delta .$ which yields

$$
t < \frac { 1 } { \eta \gamma ^ { 2 } } \operatorname { e x p } \left[ \operatorname { e x p } \left( \frac { V ( 0 ) - C _ { 0 } - \delta } { C _ { 1 } } \right) \right] - \frac { 1 } { L ( 0 ) \eta \gamma ^ { 2 } } .
$$

## F Simulation

Expanded simulation results. We show simulation results under the same setup as in Figure 1 but illustrate the unnormalized parameter trajectory $\mathbf { w } ( t )$ , instead of the tangential trajectory $\mathbf { u } ( t )$ . The results are shown in Figure 5. Again, the darker blue color in the (left) risk/radial/alignment curves and the (right) parameter trajectories indicates the earlier iteration t, and the lighter blue colors indicate the later iteration t. In the loss landscapes, the parameter $\mathbf { w } ( t )$ is plotted every 70 and 50 epochs for each dataset, respectively. Evidently, the parameter trajectories quickly get away from initialization (corresponding to the “scattered” trajectory), and spend significantly more time when approaching the max-margin direction (corresponding to the smooth cyan trajectory). The simulation details are as follows:

• Top setup:

Initialization $\mathbf { w } ( 0 ) = [ - 2 . 5 , - 1 . 5 ] ^ { \top }$

– Iterations $T = 2 ^ { 1 6 } ;$ stepsize $\eta = 2 ^ { - 1 0 }$

– Max-margin direction $\mathbf { u } _ { * } = [ 1 , 1 ] ^ { \top } / \sqrt { 2 }$

– Dataset: generate $n = 5 0$ points by sampling $\mathbf { z } \sim \mathcal { N } ( 0 , ( 0 . 3 ) ^ { 2 } I _ { 2 } )$ and perturbing z with $+ ( 2 . 5 -$ $\langle \mathbf { u } _ { * } , \mathbf { z } \rangle ) \mathbf { u } _ { * } ;$ margin $\gamma \sim 0 . 9 5$

• Bottom setup:

– Initialization $\mathbf { w } ( 0 ) = [ - 1 . 5 , - 0 . 5 ] ^ { \top }$

– Iterations $T = 2 ^ { 1 4 }$ ; stepsize $\eta = 2 ^ { - 1 0 }$

– Max-margin direction $\mathbf { u } _ { * } = [ 0 , 1 ] ^ { \top }$

– Dataset: $\mathbf { z } _ { 1 } = [ 1 , 0 . 2 ] ^ { \top } , \thinspace \mathbf { z } _ { 2 } = [ - 2 , 0 . 2 ] ^ { \top } , \thinspace \mathbf { z } _ { 3 } = [ 0 . 2 , 1 ] ^ { \top } , \thinspace \mathbf { z } _ { 4 } = [ 2 , 0 . 4 ] ^ { \top } ; \thinspace \operatorname { m a r g i n } \thinspace \gamma = 0 . 2$

Alignment time. We sweep margin $\gamma   \in   \{ 0 . 1 , 0 . 2 , 0 . 3 , 0 . 4 , 0 . 5 \}$ over 2D datasets $( \mathbf { w } _ { * }   =   [ 1 , 0 ] ^ { \top } ,   n   =   5 0$ points). Two support vectors are placed at exactly margin γ, at $\left[ \dot { \gamma } , \varepsilon \right] ^ { \top }$ and $[ - \gamma , - \varepsilon ] ^ { \top }$ with $\varepsilon = 0 . 0 1$ , and the remaining points have margin strictly greater than $\gamma ;$ all points are normalized to $\| \mathbf { x } _ { i } \| \leq 1$ . The weights are initialized as $\mathbf { w } ( 0 ) \sim 0 . 0 1 \cdot \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ , independent of the data seed. We use the exponential loss, stepsize $\eta = 2 ^ { - 1 0 }$ , and $T = 2 ^ { 1 4 }$ iterations, and record the first iteration at which the alignment $\langle \mathbf { w } ( t ) / \| \mathbf { w } ( t ) \| , \mathbf { w } _ { * } \rangle$ reaches each of the thresholds $\gamma$ (the standard margin threshold), $\sqrt { \gamma }$ (weak yet non-trivial margin threshold), and 0.999 (the asymptotic convergence threshold). Results are shown in Table 1, telling that (i) the weak alignment time (up to γ and $\sqrt { \gamma } )$ is much faster than the near-perfect alignment up to 0.999; (ii) the alignment up to $\sqrt { \gamma }$ does not significantly slow down with smaller $\gamma$ (hence more difficult datasets).

![](images/page_24_image_0.jpg)

Figure 5: Simulation results with the unnormalized parameter trajectory w(t) depicted in the loss landscapes, unlike the tangential trajectory u(t) depicted in Figure 1. The simulation setup remains the same. We call the top and bottom setups, respectively.

Table 1: Alignment time (iterations) to reach each threshold, as a function of the dataset margin $\gamma .$

| Margin γ | √γ | Time to γ | Time to √γ | Time to 0.999 |
| --- | --- | --- | --- | --- |
| 0.1 | 0.316 | 36 | 39 | 195 |
| 0.2 | 0.447 | 27 | 30 | 165 |
| 0.3 | 0.548 | 22 | 25 | 144 |
| 0.4 | 0.632 | 19 | 22 | 128 |
| 0.5 | 0.707 | 17 | 20 | 115 |