# Two-Clustering Regime of Token Dynamics in Causal Attention

**Trinh T. Nguyen** School of Mathematical Sciences Shanghai Jiao Tong University, China q0004349@sjtu.edu.cn

**Hoang-Son Do** Institute of Mathematics Vietnam Academy of Science and Technology dhson@math.ac.vn University of Science and Technology of Hanoi Vietnam Academy of Science and Technology do-hoang.son@usth.edu.vn

**Duy-Tung Pham** Khoury College of Computer Sciences Northeastern University, USA pham.duy@northeastern.edu

**Thieu N. Vo**† Department of Computer Science University of Bath, United Kingdom ntv22@bath.ac.uk

**Tan Minh Nguyen**† Department of Mathematics National University of Singapore tanmn@nus.edu.sg

## Abstract

We partially resolve Conjecture 1 of Karagodin et al., Clustering in Causal Attention Masking (NeurIPS 2024) and extend it to time-dependent parameter regimes. The conjecture predicts that causal attention dynamics converge to two clusters aligned with the eigenvectors associated with the largest eigenvalue $\lambda _ { \mathrm { m a x } }$ of the value transformation. We prove that this behavior holds when $\lambda _ { \mathrm { m a x } } > 0$ and is generally false when $\lambda _ { \operatorname* { m a x } } \leq 0 .$ The resulting two-cluster regime is common in practice and substantially more challenging than the classical single-cluster setting studied previously. A central contribution of our work is the identification of a rigorous dimension reduction phenomenon: despite evolving in a high-dimensional embedding space, token trajectories collapse onto a two-dimensional structure governed by a small number of dominant directions. Building on this insight, we introduce a new analytical framework–instability within the flow–inspired by instability phenomena in physical systems. This framework enables the analysis of steady-regime behavior in non-monotone, non-autonomous attention dynamics. Our theoretical findings are illustrated through simulations and experimental studies using Group Query Attention (GQA) layers.

## 1 Introduction

Transformer architectures [78] underpin modern artificial intelligence, achieving strong performance in natural language processing [18, 17, 6, 8, 57, 65], computer vision [21, 66, 62, 47, 1], general machine learning [71, 38, 54, 45], and reinforcement learning [34, 12]. Their success is driven by large-scale pretraining, enabling effective transfer to downstream tasks [64, 19, 63, 74]. By replacing recurrence and convolution with self-attention, Transformers model global token interactions and capture long-range dependencies, yielding rich contextual representations [46, 79, 16, 73, 52, 55, 60]. As a result, Transformers form the core architecture of large language models. Despite their empirical success, a rigorous theoretical understanding of their internal representations remains limited, an issue that becomes increasingly critical as these models continue to scale.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">†Co-last authors. Correspondence to: q0004349@sjtu.edu.cn & ntv22@bath.ac.uk.</span></small>

Transformers can be interpreted through a particle-based perspective, where individual tokens are viewed as interacting entities. Adopting this viewpoint, the works of [28, 29] investigate the continuous-time limit of Transformer models, reformulating their behavior as a dynamical system. Within this framework, the authors demonstrate that token representations evolve toward clustered configurations associated with specific attractors determined by their initial conditions, providing a theoretical explanation for the contextual nature of Transformer representations. Further extending this line of analysis, [27] shows that the self-attention dynamics can exhibit metastability, with tokens remaining confined near multi-cluster configurations over exponentially long time horizons. Complementary results are obtained in [7], where a hardmax, attention-only Transformer is examined in a discrete-time setting using similar analytical techniques. Furthermore, the authors in [61] analyze the flow of tokens across attention layers and investigate how different forms of positional encoding - specifically absolute and rotary - affect these dynamical regimes.

Recent work on token dynamics has been extended to causal attention to better reflect its central role in sequential generation. In this autoregressive setting, each token is allowed to attend only to past tokens, enforcing temporal consistency by masking future information during attention computation. This restriction distinguishes causal attention from full attention, which operates on complete sequences and is therefore better suited to tasks such as machine translation. Because of its ability to support step-by-step generation, causal attention is widely used in large-scale generative models, including natural language and image generation systems such as DALL-E [66], VQGAN [25], and Parti [85], as well as multimodal foundation models like Chameleon [72]. More generally, attention mechanisms that limit interactions to subsets of tokens have enabled recent scaling advances, leading to models such as MUSE [11] and AlphaFold 3 [3]. Unlike full attention, the dynamics induced by causal attention cannot be characterized as a mean-field gradient flow as in [27, 29, 28], necessitating different analytical tools.

| Work | Parameters | Initial Data | Key Techniques | Theoretical Results |
| --- | --- | --- | --- | --- |
| [37] | V constant Q,K general | Arbitrary on S<sup>d-1</sup> | Explicit x<sub>1</sub>(t) formula; Schub genericity theorem | Convergence of x<sub>1</sub>(t) to ±ξ<sub>max</sub> Full convergence if V = I<sub>d</sub> |
| [2] | V(t) symmetric Q(t),K(t) general | Single hemisphere | Lyapunov function; Input-to-state stability | Global convergence to single cluster ξ<sub>max</sub> |
| Ours | V(t) symmetric Q(t),K(t) general | Arbitrary on S<sup>d-1</sup> | Instability analysis; Hierarchy dim. deduction Error-to-traverse ratio | Global convergence to two clusters ±ξ<sub>max</sub>; Theoretical justification of dimensional deduction |

Table 1: Comparison of theoretical analyses for causal-attention dynamics. Our work resolves the two-cluster regime for diagonal $V ( t )$ without hemisphere constraints and provides the first theoretical justification for the dimensional deduction phenomenon conjectured from experiments.

## 1.1 Background – Causal Attention Dynamics and a Two-Clustering Conjecture

A full Transformer layer typically consists of multi-head self-attention, a position-wise feed-forward network (FFN), normalization layers, and residual connections [78]. Our goal is not to reproduce every component of the Transformer architecture, but rather to clarify and formalize the key mathematical structure that governs its behavior. To this end, we simplify the architecture to only the components relevant for our analysis: a single-head self-attention layer with normalization and a residual connection, omitting the FFN block.

Let the input sequence be represented by token embeddings $X = [ x _ { 1 } , \ldots , x _ { L } ] \in \mathbb { R } ^ { L \times d }$ , where L is the number of tokens and d is the embedding dimension. With parameter matrices $Q , K , \dot { V } \in \mathbb { R } ^ { D \times D }$ used to form queries, keys and values, the attention operator is given by

$$
\operatorname { A t t n } ( X ) _ { i } = \sum _ { j = 1 } ^ { L } \left( \frac { e ^ { \langle Q x _ { i } , K x _ { j } \rangle } } { \sum _ { k = 1 } ^ { L } e ^ { \langle Q x _ { i } , K x _ { j } \rangle } } \right) V x _ { j } ,
$$

$\operatorname { f o r }   i = 1 , \ldots , L .$

Following [87], we add an RMS normalization layer and a residual connection. Denoting by $X ^ { t }$ the activations at layer t, the update to the next layer is

$$
X ^ { t + 1 } = X ^ { t } + \operatorname { R M S N o r m } ( \operatorname { A t t n } ( X ^ { t } ) ) .\tag{1}
$$

The update rule (1) can be interpreted as a finite-difference approximation of a time derivative, with $X ^ { t + 1 ^ { ^ { \scriptstyle { 1 } } } }   -   X ^ { t }$ playing the role of the increment between consecutive layers, and the RMS normalization playing the role of keeping the token representations lie on the standard unit sphere $\mathbb { S } ^ { D - 1 }$ . Hence, the sequence $\{ X ^ { t } \}$ t can be regarded as a time-discretization of an underlying continuous-time flow which is given by the dynamical system

$$
\partial _ { t } x _ { i } ( t ) = \mathbf { P } _ { x _ { i } ( t ) } \Big ( \sum _ { j = 1 } ^ { L } a _ { i j } ( t ) V ( t ) x _ { j } ( t ) \Big ) ,
$$

with

$$
a _ { i j } ( t ) = \frac { e ^ { \langle Q ( t ) x _ { i } ( t ) , K ( t ) x _ { j } ( t ) \rangle } } { \sum _ { k = 1 } ^ { L } e ^ { \langle Q ( t ) x _ { i } ( t ) , K ( t ) x _ { j } ( t ) \rangle } } ,
$$

and the operator $\mathbf { P } _ { x } ( y ) : = y   -   \langle x , y \rangle x / \| x \| ^ { 2 }$ is the projector that ensures $x _ { k } ( t )$ remains on the sphere. Finally, by imposing a causal masking constraint, so that each token attends only to its predecessors, we obtain the following causal self-attention equation that we analyze in this work:

$$
\partial _ { t } x _ { i } ( t ) = \mathbf { P } _ { x _ { i } ( t ) } \Big ( \sum _ { j = 1 } ^ { i } a _ { i j } ( t ) V ( t ) x _ { j } ( t ) \Big ) ,\tag{2}
$$

with

$$
a _ { i j } ( t ) = \frac { e ^ { \langle Q ( t ) x _ { i } ( t ) , K ( t ) x _ { j } ( t ) \rangle } } { \sum _ { k = 1 } ^ { i } e ^ { \langle Q ( t ) x _ { i } ( t ) , K ( t ) x _ { j } ( t ) \rangle } } ,
$$

$for $i , j = 1 , \ldots , L .$$

The authors in [37] predicted that the eigenvectors of the value matrix plays a central role in determining the qualitative clustering behavior of the causal attention dynamics. In the time-independent setting where $Q , K$ , and V are fixed, the authors in [37] further conjectured the following.

**Conjecture 1.1** (Two-clustering configuration of the causal attention dynamics). Assume that $Q , \tilde { K } , V$ are arbitrary time-independent matrices and that $V$ has d distinct positive eigenvalues. Let $\lambda _ { \mathrm { m a x } }$ denote the largest eigenvalue, and let $\xi _ { \mathrm { m a x } }$ be a corresponding unit eigenvector, i.e., $\left| \xi _ { \mathrm { m a x } } \right| = 1$ Then, for almost every initial condition

$$
X ( 0 ) = ( x _ { 1 } ( 0 ) , \ldots , x _ { L } ( 0 ) ) \in ( \mathbb { S } ^ { d - 1 } ) ^ { L } ,
$$

the causal attention dynamics (2) converges to a two-cluster configuration:

$$
\operatorname* { l i m } _ { t \to + \infty } x _ { i } ( t ) \in \{ - \xi _ { \operatorname* { m a x } } , \xi _ { \operatorname* { m a x } } \} , \qquad \operatorname { f o r \: a l l } \: i = 1 , \ldots , L .
$$

This two-cluster behavior has been observed empirically for causal attention in [37] and for full attention in [61]. To the best of our knowledge, however, a rigorous proof of this conjecture is not currently available in the literature.

## 1.2 Our main contributions

In this paper, we prove Conjecture 1.1 under a mild condition and further generalize it to settings with time-dependent parameters $Q ( t ) , K ( t )$ and $V ( t )$ . Our rigorous theoretical analysis reveals several dynamical mechanisms that govern when and how two-cluster configurations emerge, including hierarchical suppression, intrinsic dimensional reduction, and recurrence to the dominant directions $\pm \xi _ { \mathrm { m a x } }$

• **Recurrence to the dominant direction** $\xi _ { \mathrm { m a x } } ,$ Once the first $L - 1$ tokens stabilize, the last token is forced to repeatedly re-align with $\xi _ { \mathrm { m a x } }$ ξmax along arbitrarily large depths (Theorem 4.2). This recurrent re-alignment creates a “déjà vu” effect: past dominant information is not permanently forgotten, but reappears again and again in the infinite–depth limit.

• **Hierarchical suppression mechanism.** We introduce the error-to-transverse ratio $\kappa _ { \ell } ( t )$ (see definition in Eq. (5)), a simple but crucial quantity that governs a striking hierarchical suppression: depending on its size, the system either collapses entire blocks of coordinates or locks onto exactly one surviving direction (see Theorem 2.2). The error-to-transverse ratio exactly predicts when a token will suppress all but its most favorable direction.

• **Dimensional reduction.** The token dynamics concentrates on a low-dimensional manifold, revealing dimensionality reduction within deep sequence models. Under mild conditions, every nontrivial limiting configuration lies in a two-dimensional coordinate plane and satisfies a single scalar algebraic constraint (Theorem 2.3). This rigidity phenomenon appears to be new and, to our knowledge, has not been rigorously analyzed for attention dynamics in the literature.

Existing analyses of the causal-attention ODE can be categorized by their assumptions on the parameter matrices $( V , Q , K )$ and initial data. A summary of the theoretical landscape and the key analytical ideas is provided in Table 1. Our theoretical findings are illustrated through simulations and experimental studies using Group Query Attention (GQA) layers.

**Difficulties from previous approaches.** The two-cluster regime with time-varying depth is far more challenging than the classical single-cluster setting, which was the primary focus of the analyses in [37] and [2]. The dynamics no longer admit a monotone Lyapunov functional, and thus every existing technique in the literature – including hemisphere-based Lyapunov methods [2] and Schub-type genericity arguments [37] – completely fails in this regime.

**Our new approach.** Our key contribution is a new mathematical tool that we call the instabilitywithin-the-flow, inspired by stability theory in physics. The evolution of a token under a timedependent value matrix $V ( \vec { t } )$ resembles a small ball rolling on a hill whose summit $r ( t )$ itself moves over time. As the “hilltop” r(t) drifts, even slowly, the stable and unstable regions experienced by the token shift accordingly, producing a much richer and more delicate dynamical landscape. A rapidly moving hilltop can trap the flow in an interior region (leading to interior clusters), while a stationary hill forces the trajectory toward one of two extremal states $\left\{ \xi _ { \mathrm { m a x } } , - \xi _ { \mathrm { m a x } } \right\}$ . To our knowledge, this structure has not appeared in previous work, and we believe it offers a promising mathematical tool for understanding directional biases and cluster formation in deep sequence models. The full framework is developed in Sections 3 in the main text and in Section E in appendix.

**Organization.** Section 2 analyzes hierarchical suppression and high-dimensional dimensionreduction mechanisms. Section 3 visualizes causal attention dynamics as the motion of a small ball on a hill. Section 4 proves the two-cluster behavior of tokens. Section 5 validates the theoretical findings in practical Transformers with GQA layers.

## 2 Hierarchical Suppression Mechanism and Dimension Reduction

Our first main result is to uncover a high-dimensional reduction mechanism in which the dynamics collapse to exactly two coordinates for arbitrary matrices $Q ( t )$ and $K ( t )$ . Although the dynamics formally reside in a high-dimensional space, the long-time behavior is effectively governed by only a handful of intrinsic degrees of freedom.

The study of the high-dimensional reduction mechanism based on the dynamical system (2) without any additional assumption on the model parameters $Q ( t ) , K ( t )$ , and $\dot { V } ( t )$ is challenging. To make the proofs feasible while still maintaining the generality practicality of our theoretical findings, we will use the following assumption during this section (see also in [2]).

**Assumption 2.1** (Symmetric and time-invariant eigenspace value matrix). The value matrix $V ( t )$ is a symmetric matrix having d different eigenvalues and time-invariant eigenspaces. Furthemore, by a suitable linear change of variables, we can write without loss of generality that:

$$
V ( t ) = \mathit { d i a g } \{ \lambda _ { 1 } ( t ) , \lambda _ { 2 } ( t ) , \ldots , \lambda _ { d } ( t ) \} ,
$$

so that the eigen-basis coincides with the canonical orthogonal basis $\{ \vec { e } _ { 1 } , \dots , \vec { e } _ { d } \}$ and

$$
\lambda _ { 1 } ( t ) > \lambda _ { 2 } ( t ) > \cdots > \lambda _ { d } ( t ) \quad \mathit { f o r \quad a l l } \quad t \geq 0 .
$$

Under Assumption 2.1, the largest eigenvalue $\vec { e } _ { 1 } = \xi _ { \mathrm { m a x } }$ will be the leading direction selected by the dynamics. Let us fix a solution $\widetilde { ( \mathbf { x } ( t ) = ( x _ { 1 } ( t ) , \ldots , x _ { L } ( t ) ) \in C ^ { \infty } ( [ 0 , + \infty ) , \mathbb { S } ^ { d - 1 } ) ^ { L } }$ of the dynamical system $( 2 ) ,$ , subject to the initial condition $\mathbf { x } ( 0 ) \in ( \mathbb { S } ^ { d - 1 } ) ^ { L }$ . We will derive our theorems by induction on the number $L$ of tokens. In particular, we define the error function

$$
\varepsilon _ { L - 1 } ( t ) = \sum _ { j = 1 } ^ { L - 1 } \| x _ { j } ( t ) - s _ { j } \vec { e } _ { 1 } \| ,
$$

where $\| \cdot \|$ denotes the Euclidean norm. Our inductive hypothesis for the first $L - 1$ tokens is

$$
\varepsilon _ { L - 1 } ( t ) \; \longrightarrow \; 0 \qquad \mathrm { a s } \; t \to \infty ,\tag{3}
$$

Here $s _ { j }$ simply records which cluster the token $x _ { j }$ converges to: +1 corresponds to the “top” copy of $\vec { e } _ { 1 }$ and −1 to the “bottom” copy −⃗e<sub>1</sub>. Since we are now focusing on the dynamic of the L-th token, to simplify the notation, we will denote

$$
y ( t ) = ( y _ { 1 } ( t ) , \ldots , y _ { d } ( t ) ) : = x _ { L } ( t ) .\tag{4}
$$

Here, $y _ { 1 }$ measures alignment with the dominant direction, and the remaining coordinates $( y _ { 2 } , \ldots , y _ { d } )$ represent transverse components.

Our goal in this section is to identify the leading dynamics of $y .$ . We first prove that the dynamic of $y ( t )$ induce a hierarchical suppression mechanism as follows:

**Theorem 2.2** (hierarchical suppression mechanism – See Theorem $\mathbf { C } . 6 )$ . For each level $\ell \in$ $\{ 2 , \ldots , d \}$ , define

$$
R _ { \ell } ( t ) = \Bigl ( \sum _ { j = \ell } ^ { d } y _ { j } ( t ) ^ { 2 } \Bigr ) ^ { 1 / 2 } , \quad { a n d } \quad \kappa _ { \ell } ( t ) = \frac { \varepsilon _ { L - 1 } ( t ) } { R _ { \ell } ( t ) } .\tag{5}
$$

Assume that for some $\ell \geq 2 ,$

$$
\kappa _ { \ell } ( t ) \longrightarrow 0 \qquad \mathit { a s } \; t \rightarrow \infty .\tag{6}
$$

Then the dynamics enforce a hierarchical suppression among the transverse coordinates $\{ y _ { \ell } , \ldots , y _ { d } \}$ in the following sense: exactly one of the two alternatives holds:

(i). (Dominant transverse direction) There exists an index $k \in \{ \ell , \ldots , d \}$ such that

$$
y _ { j } ( t ) \longrightarrow 0 \qquad \mathit { f o r \; a l l } \; j \notin \{ 1 , k \} ,
$$

and the trajectory converges to the invariant two-dimensional subspace spanned by $\{ e _ { 1 } , e _ { k } \}$

(ii). (Recursive suppression) The coordinate $y _ { \ell } ( t ) \longrightarrow 0 ,$ , while the remaining transverse vector $( y _ { \ell + 1 } ( t ) , \ldots , y _ { d } ( t ) )$ remains nontrivial. In this case the same mechanism applies at the next level $\ell + 1 ,$ with $\kappa _ { \ell + 1 } ( t )$ governing the subsequent suppression.

Iterating this reduction yields a unique surviving transverse coordinate y<sub>k</sub> for some $k \geq 2 ,$ and the trajectory collapses onto a low-dimensional invariant subsystem spanned by $( y _ { 1 } , y _ { 2 } , \ldots , y _ { \ell - 1 } , y _ { k } )$

Roughly speaking, by the above theorem, we uncover a hierarchical suppression mechanism acting on the transverse coordinates: As the residual error contributed by earlier tokens becomes negligible relative to the remaining transverse energy, the system progressively eliminates all but one transverse direction, yielding an effective reduction in dimensionality.

Our key idea for the proof of this theorem is to separate the direction dynamics from the magnitude dynamics: once we factor out the overall magnitude of a block of coordinates, the remaining dynamics describe a competition over which direction the token points to. Because different coordinates have systematically different growth advantages (encoded by the ordered of the eigenvalues of the value matrix $V )$ , this directional dynamics has a built-in drift that continuously sharpens the representation, pushing it toward the boundary where some coordinates vanish. As a result, the system cannot remain in a persistent mixed state: either a given coordinate loses mass and is suppressed, or it survives and eventually dominates, eliminating all weaker competitors. The only subtlety is noise inherited from earlier tokens, but as long as this residual signal decays faster than the scale of the current competition, it cannot prevent concentration. In effect, the dynamics behave like an expert-selection process: coordinates are tested one by one, and any direction that remains consistently active must ultimately win decisively. This explains why, despite the ambient dimension, the token collapses onto a low-dimensional structure driven by a small number of dominant features. The full detail of the proof of Theorem 2.2 is presented in Section D.2.

Regarding the dimension reduction mechanism, we further prove another high-dimensional reduction mechanism in which the dynamics collapse to exactly two coordinates, as we see in the following theorem.

**Theorem 2.3** (Dimension reduction mechanism – See Theorem C.7). Let Q and K be arbitrary matrices. Assume that $x _ { i } ( t ) \rightarrow \pm \vec { e } _ { 1 }$ for all $i \leq L - 1$ , and that the condition (6) holds for the final $L ^ { t h }$ token. Then there exists a finite subset $\mathcal { S } \subset \mathbb { S } ^ { d - 1 }$ such that, for almost every initial condition, the trajectory $x _ { L } ( t )$ converges to some $y _ { \star } \in \mathcal { S }$ as $t \to \infty$

Moreover, if the limit $y _ { \star }$ is not equal to $\pm \vec { e } _ { 1 } ,$ then $y _ { \star }$ must lie in a two–dimensional coordinate plane and take the form

$$
( \alpha _ { 1 } , 0 , \ldots , 0 , \alpha _ { \ell } , 0 , \ldots , 0 ) , \qquad \alpha _ { 1 } ^ { 2 } + \alpha _ { \ell } ^ { 2 } = 1 ,
$$

that $i s ,$ only the first and the ℓ-th coordinates are nonzero.

By Theorem 2.3, we uncover a dimensional reduction mechanism in which the dynamics collapse to exactly two coordinates for arbitrary matrices $Q$ and $K .$ . Intuitively speaking, once the parameter matrices $Q$ and K have stabilized, we shows that, asymptotically, the token dynamics are confined to the one-dimensional manifold $\dot { \mathbb { S } ^ { 1 } } \times \{ 0 \} ^ { d - 2 }$ This residual degree of freedom corresponds to a phase (or orientation) ambiguity in the embedding space. A natural question is whether the token may continue to rotate along this manifold indefinitely, even after the training dynamics appear to have converged. Using tools from complex analysis, we prove that the set of admissible long-time limit points on $\mathbb { S } ^ { 1 }$ is necessarily discrete. Consequently, the token representation must converge to a single fixed configuration (see Lemma G.6). In particular, apparent stabilization of the parameter matrices Q and K implies convergence of the token dynamics. We refer to Theorem C.7 and Section D.3 for the complete argument.

## 3 Visualization of Tokens’ Evolution as Motion of a Small Ball on a Hill

The self-attention mechanism–which updates token representations based on a weighted combination of other tokens–lies at the heart of their expressive power. While recent theoretical work has analyzed the equilibrium states of such systems under static attention patterns, real training dynamics involve rapidly shifting attention, raising a fundamental question: How do token embeddings evolve when the attention landscape itself changes over $t i m e \bar { ? }$ In this section, we propose another dynamical perspective that captures this phenomenon intuitively from the motion of a small ball on a hill.

**Moving hills and metastable clustering.** Consider a token’s trajectory under a time-dependent attention matrix $V ( t )$ as the motion of a ball on a hill whose summit itself moves. In the static case, the ball inevitably rolls to one of two stable fixed points (analogous to token collapse to $\pm \xi _ { \mathrm { m a x } } )$ But if the hilltop moves sufficiently fast, the ball may become trapped near an intermediate position, giving rise to interior clusters–token representations that do not converge to extremal points but instead settle into a metastable or oscillatory state.

To make this intuition concrete, we consider a minimal scalar model:

$$
x ^ { \prime } ( t ) = ( 1 - x ^ { 2 } ) ( x - r ( t ) ) , \qquad x ( t ) \in ( - 1 , 1 ) .
$$

$If $r ( t ) \equiv r _ { 0 }$$ is constant, almost every initial condition converges $\mathrm { t o } \pm 1$ , unless initialized exactly at the unstable equilibrium $x = r _ { 0 }$ . But ${ \mathrm { i f } }   r ( t )$ moves rapidly between −1 and 1, the ball cannot roll off either side; it remains trapped near an intermediate value, forming an interior cluster.

**A tractable attention model.** We now connect this toy analogy to a simplified Transformer setting. Assume $Q ^ { \top } K   =   I _ { d }$ and fix the first token as $x _ { 1 } ( t ) \; \equiv \; \vec { e } _ { 1 }$ . Let the second token be $x _ { 2 } ( t ) = x ( t ) \vec { e } _ { 1 } + y ( t ) \vec { e } _ { 2 }$ . Its dynamics reduce (see Theorem C.9) to a scalar equation of the form $x ^ { \prime } ( t ) = ( 1 - x ^ { 2 } )   h ( x )   g ( t , x ) ,$

where $g ( t , x )$ encodes the time-varying attention from the first token, and $h ( x ) > 0$ is a positive weighting. Crucially, under mild conditions on the attention coefficients $\lambda _ { 1 } ( t )$ and $\lambda _ { 2 } ( t )$ , there exists a moving root $r(t) \stackrel{\cdot}{\in} (-1,1)$ satisfying $g ( t , r ( t ) ) = 0$ , which plays the role of the moving hilltop. If $\lambda _ { 2 } ( t ) \to \lambda _ { 2 , \infty } \in ( 0 , 1 )$ , then $r ( t ) \to r _ { \infty } \stackrel { \cdot } { \in } ( - \widehat { 1 , 0 } )$ , and the interior cluster stabilizes.

**Deneric convergence to extremal or metastable states.** Our main technical contribution in this section is a rigorous treatment of this moving-root mechanism in the presence of small perturbations. We prove that, under natural regularity conditions, the dynamics admit at most one exceptional trajectory $x _ { \star } ( t )$ that does not converge $\mathrm { t o } \pm 1$ . All other initial conditions are driven to the boundary, except possibly those starting exactly on this special interior path. In particular, we prove that:

**Theorem 3.1** (See Theorem E.1). Consider the perturbed dynamics

$$
x ^ { \prime } ( t ) = ( 1 - x ^ { 2 } )   h ( x )   g ( t , x ) + w ( t , x ) ,
$$

where $w ( t , x )$ is a small, asymptotically vanishing perturbation. Assume that $h ( x ) \; > \; 0 ,$ and $\partial _ { x } g ( t , x ) \geq c _ { 0 } > 0 ,$ , as well as there exists a moving root $r ( t ) \in ( - 1 , 1 )$ with $g ( t , \dot { r ( t ) } ) = 0$ and $r ^ { \prime } ( t ) \rightarrow \dot { 0 }$ . Then:

(i). There exists at most one interior trajectory $x _ { \star } ( t )$ that avoids convergence $t o \pm 1$

(ii). $\begin{array} { r } { \mathit { I f } \operatorname* { s u p } _ { x } | w ( t , x ) | \rightarrow 0 , } \end{array}$ , then for almost every initial condition, we have $x ( t ) \rightarrow \pm 1$

Intuitively speaking, this result formalizes the hilltop analogy: a rapidly moving but asymptotically slowing root $r ( t )$ can sustain at most one persistent interior path; all other trajectories collapse to the poles. The analysis provides a mathematical foundation for understanding how time-varying attention can produce metastable token structures, a phenomenon observed in training dynamics but previously lacking a rigorous dynamical explanation.

Theorem 3.1 is then used to analyze the dominant direction of the dynamic of the leading token $y ( t )$ (see equation (4)). Indeed, under suitable block-structure assumptions on $Q ( t )$ and $K ( t ) \bar { }$ , we derive an effective differential equation governing the evolution of the projection $x _ { L } \cdot \xi _ { \mathrm { m a x } } = y _ { 1 }$ , treating all remaining coordinates as perturbations. This reduction is carried out in Theorem D.10. Formally, the dynamics of $y _ { 1 }$ take the form

$$
\partial _ { t } y _ { 1 } = ( 1 - y _ { 1 } ^ { 2 } ) \thinspace M ( t , y _ { 1 } ) + o ( 1 ) ,\tag{7}
$$

where $o ( 1 )$ denotes a quantity that vanishes as $t \to \infty .$ Since the equation is non-autonomous and the right-hand side is not monotone for the two-cluster regime $\left\{ \xi _ { \mathrm { m a x } } , - \xi _ { \mathrm { m a x } } \right\}$ , we cannot linearize around a stationary solution and apply the stable manifold theorem as in [37, 28], nor use the Lyapunov method as in [7]. Instead, the right-hand side of (7) admits a “moving equilibrium” in the interior of $( - 1 , 1 )  –  \mathrm { a }$ phenomenon already visible in the simpler setting $( 3 7 )$ . This behavior corresponds precisely to the moving-hilltop analogy in the stability theory of physical systems, which we discuss in Section E. Our key insight is that, under suitable time-varying assumptions on the parameter matrices, this unstable equilibrium cannot trap the solution $y _ { 1 }$ in the interior of $( - 1 , 1 )$ Consequently, $y ( t )$ must converge to one of the two clusters: $\xi _ { \mathrm { m a x } }$ (corresponding to $y _ { 1 } = 1 )$ or $- \xi _ { \mathrm { m a x } }$ (corresponding to $y _ { 1 } = - 1 )$ . The full analytical framework is developed in Theorem E.1 and Section F. Importantly, our analysis is not limited to establishing convergence to the two-cluster configuration. Rather, it also provides insight into alternative clustering behaviors that may arise in practice and elucidates the instability mechanisms that can unlock such dynamics. In particular, we present an example in which oscillatory drifting of the unstable equilibrium within the interior can trap the $L { - } \mathbf { f h }$ token and lead to dynamics distinct from convergence to $\pm \xi _ { \mathrm { m a x } }$ . This demonstrates that our assumptions are essentially sharp; see Proposition E.3.

Our work in this section bridges intuitive dynamical analogies with precise asymptotics, offering a new lens through which to study token evolution in Transformers. We believe this perspective will inform both theoretical analysis and the design of stable training procedures.

## 4 Recurrent Collapse to the Dominant Direction

Transformer training dynamics often exhibit a striking phenomenon: despite the high-dimensional embedding space, token representations tend to converge toward a small number of dominant directions. In this section, we combine the results of the preceding sections to formalize this behavior by showing that under slowly varying attention patterns, token trajectories ultimately reduce to two-dimensional dynamics, with nearly all solutions recurrently approaching the dominant direction determined by the value matrix.

**Assumption 4.1** (Block structure of the query-key matrix). In addition to Assumption 2.1, we will also use the following assumptions in this section:

(i) The query-key matrix $\mathcal { T } ( t ) = Q ^ { \top } K ( t )$ has the block structure

$$
\mathcal { T } ( t ) = \left( \begin{matrix} { m _ { 0 } ( t ) } & { 0 } \\ { 0 } & { m _ { 1 } ( t ) I _ { d - 1 } + \mathcal { B } ( t ) } \\ \end{matrix} \right) , \qquad \mathcal { B } ( t ) ^ { \top } = - \mathcal { B } ( t ) ,\tag{8}
$$

for some functions $m _ { 0 } ( t ) > 0$ such that $\textstyle m _ { 1 } ( t ) < m _ { 0 } ( t ) + \frac { 1 } { 2 \beta } \mathit { f o r \: a l l } \: t \geq 0 .$

(ii) Furthermore, lim $\operatorname { h } _ { t \to \infty } ( V ( t ) , \mathcal { T } ( t ) ) = ( V _ { \infty } , \mathcal { T } _ { \infty } )$ , and $\begin{array} { r } { \operatorname* { l i m } _ { t \to \infty } V ^ { \prime } ( t ) = 0 , } \end{array}$ , where

$$
V _ { \infty } = { d i a g } \{ \lambda _ { 1 , \infty } , \ldots , \lambda _ { d , \infty } \} , \qquad \lambda _ { 1 , \infty } > \lambda _ { 2 , \infty } > \cdots > \lambda _ { d , \infty } , \qquad \lambda _ { 1 , \infty } > 0 .
$$

We note that the setting considered under Assumption 4.1 is substantially more general than the weight-tying framework studied in [37]. In particular, our formulation goes beyond weight tying by allowing the model parameters to depend on time. Under this assumption, we prove the following result.

**Theorem 4.2** (See Theorem C.1 for a formal statement). Assume that $x _ { 1 } ( t ) , \ldots , x _ { L - 1 } ( t ) \to \pm \xi _ { \operatorname* { m a x } } ,$ where $\xi _ { \mathrm { m a x } }$ is the dominant eigen-direction of the limiting attention structure. Let us consider the evolution of a token $x _ { L } ( t ) \in \tilde { \mathbb { S } } ^ { d - 1 }$ under self-attention with time-dependent weight matrices $V ( t )$ and query-key product $\widehat { \mathcal { T } } ( t ) = Q ( t ) ^ { \top } K ( t )$ . Then aside from a single exceptional trajectory, every solution recurrently approaches the dominant state $\pm \xi _ { \mathrm { m a x } } .$

$$
x _ { L } ( t _ { n } ) \to \pm \xi _ { \operatorname* { m a x } } \quad { a l o n g \; s o m e \; s u b s e q u e n c e } \quad t _ { n } \to \infty .
$$

We further prove that the condition is unavoidable $\lambda _ { \operatorname* { m a x } } > 0$ in the following theorem.

**Theorem 4.3** (Sharpness of the condition $\lambda _ { 1 } > 0 )$ . Suppose that $\lambda _ { 1 } < 0 .$ . Then there exist $\beta > 0$ and $\lambda _ { 2 } < \lambda _ { 1 }$ such that, for $L = d = 2,   Q = K = I_2,   V =  diag (\lambda_1, \lambda_2)$ , and $x _ { 1 } ( t ) \equiv \vec { e } _ { 1 }$ , one can find a nonempty open set $U \subset \mathbb { S } ^ { 1 }$ with the property that for all $x _ { 2 } ( 0 ) \in U$ , the limit lim $_ { t \rightarrow \infty } x _ { 2 } ( t )$ exists and satisfies

$$
\operatorname* { l i m } _ { t \to \infty } x _ { 2 } ( t ) \notin \{ \pm \vec { e } _ { 1 } \} .
$$

Intuitively speaking, Theorem 4.2 shows that tokens tends to the unit length eigenvectors $\pm \xi _ { \mathrm { m a x } }$ of the value matrix $\bar { V ( t ) }$ whenever Assumption 4.1 holds.

**Remark 4.4** (Limitations of Assumption 4.1 in practical Transformers). Assumption 4.1 is unlikely to hold exactly in practical pre-trained Transformers, since the value matrix $V ( t )$ need not be symmetric or have time-invariant eigenvectors, and the key-query matrix $\mathcal { T } ( t )$ need not possess the prescribed block structure. Nevertheless, this assumption covers the weight-tying setting considered in [37], and therefore yields a proof of Conjecture 1.1 under that setting. Moreover, our formulation goes beyond the weight-tying case by allowing the model parameters to be time-dependent.

## 5 Empirical Validation

In this section, we validate the emergence of the two-cluster regime through simulations with both single-head attention and in Grouped-Query Attention (GQA) [5], a more general mechanism. We then investigate the role of the value projection matrix, highlighting its importance in shaping token dynamics and model adaptation.

## 5.1 Validation on Grouped-Query Attention

We begin by validating the condition for the two-cluster regime described in our paper. To this end, we conduct simulations using single-head attention with varying hidden dimensions, including 2D, 3D, 32D, and 128D. Each configuration employs 200 time-dependent layers that satisfy the assumptions outlined in Theorem 4.2. As shown in Figure 2, the results exhibit behavior consistent with the predicted behavior, that is, token representations converge toward one of two opposing points on the sphere.

![](images/page_8_chart_0.jpg)

(a) Initial positions.

![](images/page_8_chart_2.jpg)

(b) Final positions.

Figure 1: Initial (circles) and final (squares) token positions after processing through weight-sharing causal GQA with RMSNorm blocks. Tokens organize into two opposing clusters on the circle.

![](images/page_8_chart_5.jpg)

(a) Initial positions of tokens in 2D.

![](images/page_8_chart_7.jpg)

(b) Final positions of tokens in 2D.

![](images/page_8_chart_9.jpg)

(c) Token trajectories in 3D.

![](images/page_8_chart_11.jpg)

(d) Token trajectories in 32D.

![](images/page_8_chart_13.jpg)

(e) Token trajectories in 128D.

Figure 2: Tokens initial (circle) and final (square) positions and trajectories across various choices of hidden dimension.

To demonstrate that this phenomenon also arises in more sophisticated attention mechanisms, we then run a simulation using grouped-query attention (GQA) [5], which shares key-value heads across groups of query heads to reduce KV-cache memory and accelerate inference. This attention mechanism is widely adopted in modern LLMs such as Llama3 [23] and Mistral [35]. We consider a model composed of 5000 weight-sharing blocks containing GQA and RMSNorm, operating in a 2-dimensional space, with 4 attention heads and a single KV head, each of dimension 2. The initial positions of 64 tokens in the sequence (Figure 1a) and all model parameters are randomly chosen. As illustrated in Figure 1b, the final token positions tend to organize into two opposing clusters on the circle.

## 5.2 Importance of the Value Projection Matrix

Prior studies highlight the role of the value projection matrix V in Transformer models, as it primarily affects information flow and training convergence [69, 76, 10]. This property influences both LLM pre-training [90, 51] and fine-tuning [33, 81]. From our token-dynamic perspective in this work, we offer a novel explanation for this importance.

By Theorem 4.2, the convergence points $\pm \xi _ { \mathrm { m a x } }$ of the token dynamics are the eigenvectors associated with the maximum eigenvalue of V . These points emerge as stable attractors for every token in the sequence, dictating the long-term evolution of token representations. As a result, V plays a critical role in shaping token trajectories and thus significantly influences model behavior.

In line with this observation, ablation studies in [33] demonstrate that fine-tuning combinations including V yields better performance. The experiment adapts GPT-3 175B to the WikiSQL [89] and MultiNLI [82] datasets, examining which subsets of self-attention weight matrices should be adapted. The number of trainable parameters is kept equal across configurations by inversely scaling the fine-tuning rank with the number of weights. We replicate these results in Table 2 and observe that only fine-tuning Q and/or K fails to achieve optimal performance. This provides further evidence of V ’s importance in fine-tuning strategies.

Table 2: Validation accuracy $( \% , \uparrow )$ on WikiSQL and MultiNLI when fine-tuning GPT-3 with LoRA applied to different subsets of self-attention weight matrices. All configurations use 18M trainable parameters. The standard deviation across random seeds is consistent for each dataset and reported in the first column. For the same number of fine-tuned weight types, combinations that include V yield higher accuracy. Results reproduced in [33].

| Fine-tuning weight | Q | K | V | Q,K | Q,V |
| --- | --- | --- | --- | --- | --- |
| Fine-tuning rank | 8 | 8 | 8 | 4 | 4 |
| WikiSQL (±0.5%) | 70.4 | 70.0 | 73.0 | 71.4 | 73.7 |
| MultiNLI (±0.1%) | 91.0 | 90.8 | 91.0 | 91.3 | 91.3 |

## 6 Conclusion

In this paper, we introduce a new mathematical framework that partially resolves the two-cluster conjecture for causal attention with symmetric value matrices under arbitrary initial token configurations. In addition to establishing global convergence to $\pm \xi _ { \mathrm { m a x } } ,$ our analysis provides the first rigorous explanation of the dimensional reduction phenomenon, which had previously been supported primarily by empirical observations. Central to our approach is a new analytical tool–which we term instability-within-the-flow–motivated by stability theory in physics. This perspective yields a principled route toward the conjecture, and it elucidates how geometric, dynamical, and statistical mechanisms jointly shape token dynamics. Overall, our results offer a theoretically grounded and practically useful characterization of clustering behavior in modern large-scale sequence models.

## Acknowledgments and Disclosure of Funding

This research is supported by the National Research Foundation Singapore under the AI Singapore Programme (AISG Award No: AISG2-TC-2023-012-SGIL). This research is also supported by the Ministry of Education, Singapore, under the Academic Research Fund Tier 1 (FY2023) (A-8002040-00-00, A-8002039-00-00), the NUS Presidential Young Professorship Award (A-0009807-01-00), the NUS Artificial Intelligence Institute–Seed Funding (A-8003062-00-00), and the Cross Faculty Grant 2025, CFG25-012 (A-8004460-00-00). T. T. Nguyen acknowledges support from the NSFC Excellent Young Scientists Fund (Overseas) and the Research Start-up Fund of Shanghai Jiao Tong University.

## References

[1] Laziz U Abdullaev, Maksim Tkachenko, and Tan M Nguyen. Revisiting transformers with insights from image filtering and boosting. SIAM Journal on Imaging Sciences, 2025.

[2] Álvaro Rodríguez Abella, João Pedro Silvestre, and Paulo Tabuada. Consensus is all you get: The role of attention in transformers. In Forty-second International Conference on Machine Learning, 2025.

[3] Josh Abramson, Jonas Adler, Jack Dunger, Richard Evans, Tim Green, Alexander Pritzel, Olaf Ronneberger, Lindsay Willmore, Andrew J Ballard, Joshua Bambrick, et al. Accurate structure prediction of biomolecular interactions with alphafold 3. Nature, 630(8016):493–500, 2024.

[4] Juan A Acebrón, Luis L Bonilla, Conrad J Pérez Vicente, Félix Ritort, and Renato Spigler. The kuramoto model: A simple paradigm for synchronization phenomena. Reviews of modern physics, 77(1):137–185, 2005.

[5] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, and Sumit Sanghai. GQA: Training generalized multi-query transformer models from multi-head checkpoints. In Houda Bouamor, Juan Pino, and Kalika Bali, editors, Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 4895–4901, Singapore, December 2023. Association for Computational Linguistics.

[6] Rami Al-Rfou, Dokook Choe, Noah Constant, Mandy Guo, and Llion Jones. Character-level language modeling with deeper self-attention. In Proceedings of the AAAI conference on artificial intelligence, volume 33, pages 3159–3166, 2019.

[7] Albert Alcalde, Giovanni Fantuzzi, and Enrique Zuazua. Clustering in pure-attention hardmax transformers and its role in sentiment analysis. arXiv preprint arXiv:2407.01602, 2024.

[8] Alexei Baevski and Michael Auli. Adaptive input representations for neural language modeling. In International Conference on Learning Representations, 2019.

[9] Han Bao, Ryuichiro Hataya, and Ryo Karakida. Self-attention networks localize when qkeigenspectrum concentrates. arXiv preprint arXiv:2402.02098, 2024.

[10] Etienne Boursier and Claire Boyer. Softmax as linear attention in the large-prompt regime: a measure-based perspective, 2025.

[11] Huiwen Chang, Han Zhang, Jarred Barber, AJ Maschinot, Jose Lezama, Lu Jiang, Ming-Hsuan Yang, Kevin Murphy, William T Freeman, Michael Rubinstein, et al. Muse: Text-to-image generation via masked generative transformers. arXiv preprint arXiv:2301.00704, 2023.

[12] Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Misha Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. Decision transformer: Reinforcement learning via sequence modeling. Advances in neural information processing systems, 34:15084–15097, 2021.

[13] Ricky TQ Chen, Yulia Rubanova, Jesse Bettencourt, and David K Duvenaud. Neural ordinary differential equations. Advances in neural information processing systems, 31, 2018.

[14] Tianlong Chen, Zhenyu Zhang, Yu Cheng, Ahmed Awadallah, and Zhangyang Wang. The principle of diversity: Training stronger vision transformers calls for reducing all levels of redundancy. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12020–12030, 2022.

[15] Jingpu Cheng, Qianxiao Li, Ting Lin, and Zuowei Shen. Interpolation, approximation and controllability of deep neural networks. arXiv preprint arXiv:2309.06015, 2023.

[16] Kyunghyun Cho, Bart van Merriënboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, and Yoshua Bengio. Learning phrase representations using RNN encoder– decoder for statistical machine translation. In Alessandro Moschitti, Bo Pang, and Walter Daelemans, editors, Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 1724–1734, Doha, Qatar, October 2014. Association for Computational Linguistics.

[17] Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc Le, and Ruslan Salakhutdinov. Transformer-XL: Attentive language models beyond a fixed-length context. In Anna Korhonen, David Traum, and Lluís Màrquez, editors, Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 2978–2988, Florence, Italy, July 2019. Association for Computational Linguistics.

[18] Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Lukasz Kaiser. Universal transformers. In International Conference on Learning Representations, 2019.

[19] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training of deep bidirectional transformers for language understanding. In Jill Burstein, Christy Doran, and Thamar Solorio, editors, Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 4171–4186, Minneapolis, Minnesota, June 2019. Association for Computational Linguistics.

[20] Yihe Dong, Jean-Baptiste Cordonnier, and Andreas Loukas. Attention is not all you need: Pure attention loses rank doubly exponentially with depth. In International Conference on Machine Learning, pages 2793–2803. PMLR, 2021.

[21] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations, 2021.

[22] Gbetondji JS Dovonon, Michael M Bronstein, and Matt J Kusner. Setting the record straight on transformer oversmoothing. arXiv preprint arXiv:2401.04301, 2024.

[23] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. arXiv e-prints, pages arXiv–2407, 2024.

[24] Subhabrata Dutta, Tanya Gautam, Soumen Chakrabarti, and Tanmoy Chakraborty. Redesigning the transformer architecture with insights from multi-particle dynamical systems. Advances in Neural Information Processing Systems, 34:5531–5544, 2021.

[25] Patrick Esser, Robin Rombach, and Bjorn Ommer. Taming transformers for high-resolution image synthesis. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 12873–12883, 2021.

[26] Ruili Feng, Kecheng Zheng, Yukun Huang, Deli Zhao, Michael Jordan, and Zheng-Jun Zha. Rank diminishing in deep neural networks. Advances in Neural Information Processing Systems, 35:33054–33065, 2022.

[27] Borjan Geshkovski, Hugo Koubbi, Yury Polyanskiy, and Philippe Rigollet. Dynamic metastability in the self-attention model. arXiv preprint arXiv:2410.06833, 2024.

[28] Borjan Geshkovski, Cyril Letrouit, Yury Polyanskiy, and Philippe Rigollet. A mathematical perspective on transformers. arXiv preprint arXiv:2312.10794, 2023.

[29] Borjan Geshkovski, Cyril Letrouit, Yury Polyanskiy, and Philippe Rigollet. The emergence of clusters in self-attention dynamics. Advances in Neural Information Processing Systems, 36, 2024.

[30] Xiaojun Guo, Yifei Wang, Tianqi Du, and Yisen Wang. Contranorm: A contrastive learning perspective on oversmoothing and beyond. arXiv preprint arXiv:2303.06562, 2023.

[31] Seung-Yeal Ha, Jeongho Kim, Jinyeong Park, and Xiongtao Zhang. Complete cluster pre-dictability of the cucker–smale flocking model on the real line. Archive for Rational Mechanics and Analysis, 231:319–365, 2019.

[32] Eldad Haber and Lars Ruthotto. Stable architectures for deep neural networks. Inverse problems, 34(1):014004, 2017.

[33] Edward J Hu, yelong shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In International Conference on Learning Representations, 2022.

[34] Michael Janner, Qiyang Li, and Sergey Levine. Offline reinforcement learning as one big sequence modeling problem. Advances in neural information processing systems, 34:1273–1286, 2021.

[35] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mistral 7b, 2023.

[36] Amir Joudaki, Hadi Daneshmand, and Francis Bach. On the impact of activation and normalization in obtaining isometric embeddings at initialization. Advances in Neural Information Processing Systems, 36:39855–39875, 2023.

[37] Nikita Karagodin, Yury Polyanskiy, and Philippe Rigollet. Clustering in causal attention masking. Advances in Neural Information Processing Systems, 37:115652–115681, 2024.

[38] Salman Khan, Muzammal Naseer, Munawar Hayat, Syed Waqas Zamir, Fahad Shahbaz Khan, and Mubarak Shah. Transformers in vision: A survey. ACM computing surveys (CSUR), 54(10s):1–41, 2022.

[39] Samory Kpotufe and Abdeslam Boularias. Gradient weights help nonparametric regressors. In Advances in Neural Information Processing Systems, volume 25, 2012.

[40] Ulrich Krause et al. A discrete nonlinear and non-autonomous model of consensus formation. Communications in difference equations, 2000:227–236, 2000.

[41] Yoshiki Kuramoto. Self-entrainment of a population of coupled non-linear oscillators. In International Symposium on Mathematical Problems in Theoretical Physics: January 23–29, 1975, Kyoto University, Kyoto/Japan, pages 420–422. Springer, 1975.

[42] Yann LeCun, Yoshua Bengio, and Geoffrey Hinton. Deep learning. nature, 521(7553):436–444, 2015.

[43] Qianxiao Li, Ting Lin, and Zuowei Shen. Deep learning via dynamical systems: An approximation perspective. Journal of the European Mathematical Society, 25(5):1671–1709, 2022.

[44] Hongzhou Lin and Stefanie Jegelka. Resnet with one-neuron hidden layers is a universal approximator. Advances in neural information processing systems, 31, 2018.

[45] Tianyang Lin, Yuxin Wang, Xiangyang Liu, and Xipeng Qiu. A survey of transformers. AI open, 3:111–132, 2022.

[46] Zhouhan Lin, Minwei Feng, Cicero Nogueira dos Santos, Mo Yu, Bing Xiang, Bowen Zhou, and Yoshua Bengio. A structured self-attentive sentence embedding. In International Conference on Learning Representations, 2017.

[47] Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, and Baining Guo. Swin transformer: Hierarchical vision transformer using shifted windows. In Proceedings of the IEEE/CVF international conference on computer vision, pages 10012–10022, 2021.

[48] Yiping Lu, Zhuohan Li, Di He, Zhiqing Sun, Bin Dong, Tao Qin, Liwei Wang, and Tie-Yan Liu. Understanding and improving transformer from a multi-particle dynamic system point of view. arXiv preprint arXiv:1906.02762, 2019.

[49] Sebastien Motsch and Eitan Tadmor. Heterophilious dynamics enhances consensus. SIAM review, 56(4):577–621, 2014.

[50] Ho Huu Nghia Nguyen, Tan Nguyen, Huyen Vo, Stanley Osher, and Thieu Vo. Improving neural ordinary differential equations with nesterov’s accelerated gradient method. Advances in Neural Information Processing Systems, 35:7712–7726, 2022.

[51] Tam Nguyen, Tan Nguyen, and Richard Baraniuk. Mitigating over-smoothing in transformers via regularized nonlocal functionals. Advances in Neural Information Processing Systems, 36:80233–80256, 2023.

[52] Tam Minh Nguyen, Tan Minh Nguyen, Dung DD Le, Duy Khuong Nguyen, Viet-Anh Tran, Richard Baraniuk, Nhat Ho, and Stanley Osher. Improving transformers with probabilistic attention keys. In International Conference on Machine Learning, pages 16595–16621. PMLR, 2022.

[53] Tam Minh Nguyen, César A Uribe, Tan Minh Nguyen, and Richard Baraniuk. Pidformer: Transformer meets control theory. In Forty-first International Conference on Machine Learning, 2024.

[54] Tan Nguyen, Minh Pham, Tam Nguyen, Khai Nguyen, Stanley Osher, and Nhat Ho. Fourierformer: Transformer meets generalized fourier integral theorem. Advances in Neural Information Processing Systems, 35:29319–29335, 2022.

[55] Tan Minh Nguyen, Tam Minh Nguyen, Hai Ngoc Do, Khai Nguyen, Vishwanath Saragadam, Minh Pham, Nguyen Duy Khuong, Nhat Ho, and Stanley Osher. Improving transformer with an admixture of attention heads. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, Advances in Neural Information Processing Systems, 2022.

[56] Tuan Nguyen, Hirotada Honda, Takashi Sano, Vinh Nguyen, Shugo Nakamura, and Tan Minh Nguyen. From coupled oscillators to graph neural networks: Reducing over-smoothing via a kuramoto model-based approach. In International Conference on Artificial Intelligence and Statistics, pages 2710–2718. PMLR, 2024.

[57] Stefan K Nielsen, Laziz U Abdullaev, Rachel S Teo, and Tan M Nguyen. Elliptical attention. Advances in Neural Information Processing Systems, 37:109748–109789, 2024.

[58] Lorenzo Noci, Sotiris Anagnostidis, Luca Biggio, Antonio Orvieto, Sidak Pal Singh, and Aurelien Lucchi. Signal propagation in transformers: Theoretical perspectives and the role of rank collapse. Advances in Neural Information Processing Systems, 35:27198–27211, 2022.

[59] Lorenzo Noci, Chuning Li, Mufan Li, Bobby He, Thomas Hofmann, Chris J Maddison, and Dan Roy. The shaped transformer: Attention models in the infinite depth-and-width limit. Advances in Neural Information Processing Systems, 36, 2024.

[60] Ankur Parikh, Oscar Täckström, Dipanjan Das, and Jakob Uszkoreit. A decomposable attention model for natural language inference. In Jian Su, Kevin Duh, and Xavier Carreras, editors, Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing, pages 2249–2255, Austin, Texas, November 2016. Association for Computational Linguistics.

[61] Duy-Tung Pham, An The Nguyen, Viet-Hoang Tran, Nhan-Phu Chung, Xin T Tong, Tan M Nguyen, and Thieu N Vo. Dynamical properties of tokens in self-attention and effects of positional encoding. Advances in Neural Information Processing Systems, 2025.

[62] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International conference on machine learning, pages 8748–8763. PMLR, 2021.

[63] Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever, et al. Improving language understanding by generative pre-training. 2018.

[64] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. Language models are unsupervised multitask learners. OpenAI blog, 1(8):9, 2019.

[65] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of machine learning research, 21(140):1–67, 2020.

[66] Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, Alec Radford, Mark Chen, and Ilya Sutskever. Zero-shot text-to-image generation. In International conference on machine learning, pages 8821–8831. Pmlr, 2021.

[67] Domenec Ruiz-Balet and Enrique Zuazua. Neural ode control for classification, approximation, and transport. SIAM Review, 65(3):735–773, 2023.

[68] Michael Scholkemper, Xinyi Wu, Ali Jadbabaie, and Michael T Schaub. Residual connections and normalization can provably prevent oversmoothing in gnns. arXiv preprint arXiv:2406.02997, 2024.

[69] Bingqing Song, Boran Han, Shuai Zhang, Jie Ding, and Mingyi Hong. Unraveling the gradient descent dynamics of transformers. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.

[70] Paulo Tabuada and Bahman Gharesifard. Universal approximation power of deep residual neural networks through the lens of control. IEEE Transactions on Automatic Control, 68(5):2715–2728, 2022.

[71] Yi Tay, Mostafa Dehghani, Dara Bahri, and Donald Metzler. Efficient transformers: A survey. ACM Computing Surveys, 55(6):1–28, 2022.

[72] Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. arXiv preprint arXiv:2405.09818, 2024.

[73] Ian Tenney, Dipanjan Das, and Ellie Pavlick. BERT rediscovers the classical NLP pipeline. In Anna Korhonen, David Traum, and Lluís Màrquez, editors, Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 4593–4601, Florence, Italy, July 2019. Association for Computational Linguistics.

[74] Rachel Teo and Tan Nguyen. Molex: Mixture of layer experts for fine-tuning with sparse upcycling. In International Conference on Learning Representations, volume 2025, pages 70264–70289, 2025.

[75] Rachel S Teo and Tan M Nguyen. Momentumsmoe: Integrating momentum into sparse mixture of experts. Advances in Neural Information Processing Systems, 37:28965–29000, 2024.

[76] Rachel S Teo and Tan M Nguyen. Unveiling the hidden structure of self-attention via kernel principal component analysis. Advances in Neural Information Processing Systems, 37:101393–101427, 2024.

[77] Matthew Thorpe, Tan Minh Nguyen, Hedi Xia, Thomas Strohmer, Andrea Bertozzi, Stanley Osher, and Bao Wang. Grand++: Graph neural diffusion with a source term. In International Conference on Learning Representations, 2022.

[78] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information processing systems, 30, 2017.

[79] Jesse Vig and Yonatan Belinkov. Analyzing the structure of attention in a transformer language model. In Tal Linzen, Grzegorz Chrupala, Yonatan Belinkov, and Dieuwke Hupkes, editors, Proceedings of the 2019 ACL Workshop BlackboxNLP: Analyzing and Interpreting Neural Networks for NLP, pages 63–76, Florence, Italy, August 2019. Association for Computational Linguistics.

[80] Thieu N Vo, Tung D Pham, Xin T Tong, and Tan Minh Nguyen. Demystifying the token dynamics of deep selective state space models. International Conference on Learning Representations (ICLR), 2025.

[81] Zhengbo Wang, Jian Liang, Ran He, Zilei Wang, and Tieniu Tan. LoRA-pro: Are lowrank adapters properly optimized? In The Thirteenth International Conference on Learning Representations, 2025.

[82] Adina Williams, Nikita Nangia, and Samuel Bowman. A broad-coverage challenge corpus for sentence understanding through inference. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers), pages 1112–1122. Association for Computational Linguistics, June 2018.

[83] Xinyi Wu, Amir Ajorlou, Zihui Wu, and Ali Jadbabaie. Demystifying oversmoothing in attention-based graph neural networks. Advances in Neural Information Processing Systems, 36, 2024.

[84] Hedi Xia, Vai Suliafu, Hangjie Ji, Tan Nguyen, Andrea Bertozzi, Stanley Osher, and Bao Wang. Heavy ball neural ordinary differential equations. Advances in Neural Information Processing Systems, 34:18646–18659, 2021.

[85] Jiahui Yu, Yuanzhong Xu, Jing Yu Koh, Thang Luong, Gunjan Baid, Zirui Wang, Vijay Vasudevan, Alexander Ku, Yinfei Yang, Burcu Karagol Ayan, et al. Scaling autoregressive models for content-rich text-to-image generation. arXiv preprint arXiv:2206.10789, 2(3):5, 2022.

[86] Shuangfei Zhai, Tatiana Likhomanenko, Etai Littwin, Dan Busbridge, Jason Ramapuram, Yizhe Zhang, Jiatao Gu, and Joshua M Susskind. Stabilizing transformer training by preventing attention entropy collapse. In International Conference on Machine Learning, pages 40770–40803. PMLR, 2023.

[87] Biao Zhang and Rico Sennrich. Root mean square layer normalization. Advances in neural information processing systems, 32, 2019.

[88] Han Zhang, Xi Gao, Jacob Unterman, and Tom Arodz. Approximation capabilities of neural odes and invertible residual networks. In International Conference on Machine Learning, pages 11086–11095. PMLR, 2020.

[89] Victor Zhong, Caiming Xiong, and Richard Socher. Seq2sql: Generating structured queries from natural language using reinforcement learning, 2017.

[90] Zhanchao Zhou, Tianyi Wu, Zhiyun Jiang, Fares Obeid, and Zhenzhong Lan. Value residual learning. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 28341–28356, Vienna, Austria, July 2025. Association for Computational Linguistics.

# Appendix of “Two-Clustering Regime of Token Dynamics in Causal Attention”

## Table of Contents

- **A Related Works 17**
- **B Setting 18**
- **C Main Results 20**
- **D Deriving the Leading Dynamics 23**
- D.1 Equations for the Coordinates of the Lth Token 24
- D.2 Hierarchical Suppression Mechanism of Transverse Coordinates 25
- D.3 Proof of Theorem C.7 . 31
- **E Instability within the Flow Mechanisms 31**
- **F Time-dependent** Q(t), V (t), K(t) **36**
- **G Technical Lemmas 38**

## A Related Works

**ResNets and Neural ODEs** Our work relates to the literature that views deep neural networks (DNNs) through a dynamical-systems perspective. In particular, standard DNNs can be interpreted as discrete-time dynamical processes in which representations propagate sequentially across layers [42]. Residual networks (ResNets) [13, 32, 39] provide a canonical example of this viewpoint, while their continuous-time analogues–neural ordinary differential equations (neural ODEs) [44, 88, 84, 43, 50, 77, 67, 15]–make the limiting transition to continuous time explicit. Under this formulation, the residual update $z = x + y ( x , \theta )$ is understood as a discretization of a flow governed by an ordinary differential equation, which maps an initial condition x(0) to a terminal state x(T). A substantial body of work investigates the approximation, interpolation, and controllability properties of these architectures [44, 88, 43, 70, 67, 15, 75, 50].

**Oversmoothing and Rank Collapse** Transformers are susceptible to two prominent degeneracies: oversmoothing and rank collapse. Oversmoothing drives token representations toward indistinguishability, thereby reducing expressive capacity. In particular, Nguyen et al. [51, 56], Wu et al. [83], Dovonon et al. [22], and Chen et al. [14] show that self-attention alone is insufficient to avert this phenomenon. Proposed mitigations include ContraNorm, a normalization scheme motivated by contrastive learning [30], as well as residual connections coupled with normalization, which have been empirically shown to alleviate oversmoothing [68].

Rank collapse, by contrast, refers to the degeneration of hidden states onto a low-dimensional subspace. A growing body of work [20, 26, 58, 36, 86, 59, 53, 9] identifies this effect as a key bottleneck and develops stabilization mechanisms aimed at preserving representation diversity and improving downstream performance.

**Token Dynamics and Clustering Effects** A complementary line of work models sequence architectures, including Transformers and Mamba, as interacting particle systems. Lu et al. [48] interpret self-attention as a numerical solver for a convection–diffusion equation, whereas Dutta et al. [24] introduce TransEvolve, a particle-inspired design that reduces computational complexity. More broadly, this viewpoint places Transformer dynamics within the landscape of nonlinear collective-behavior models, such as flocking [31], synchronization [41, 4], and consensus dynamics [40, 49].

Within this dynamical framework, the asymptotic behavior of token trajectories has been investigated through clustering phenomena. Geshkovski et al. [29] established convergence to limiting objects shaped by the initial conditions, and subsequent studies [28, 27] identified metastable multi-cluster configurations that can persist for extended times before ultimately merging into a single cluster. Alcalde et al. [7] further demonstrated asymptotic convergence to clustered equilibria for hardmax Transformers. Pham et al. [61] investigated how different forms of positional encoding - specifically absolute and rotary - affect these dynamical regimes. These results have been recently extended to causal attention in [37], all type of attentions in [2]. Furthermore, Vo et al. [80] extended the analysis to the dynamical properties of tokens in a deep selective state-space model, and based on that, suggested improvements to the model by excluding negatively impactful scenarios and reordering tokens using importance scores.

## B Setting

In this paper, we study the dynamical properties of the system

$$
\partial _ { t } x _ { i } = \sum _ { j = 1 } ^ { i } a _ { i j } ( t ) \operatorname { \mathbf { P } } _ { x _ { i } } ( V x _ { j } ) ,\tag{9}
$$

where $x _ { i } : [ 0 , \infty ) \to \mathbb { S } ^ { d - 1 }$ denotes the i-th token evolving on the unit sphere $\mathbb { S } ^ { d - 1 } \subset \mathbb { R } ^ { d }$ , with $d \geq 2$ The projection operator P is defined by

$$
\mathbf { P } _ { y } ( x ) = x - ( x \cdot y ) y , \qquad y \in \mathbb { S } ^ { d - 1 } .
$$

The matrix $V   \in   \mathbb { R } ^ { d \times d }$ is referred to as the value matrix. For notational simplicity, we assume throughout that

$$
V ( t ) = \mathsf { d i a g } \{ \lambda _ { 1 } ( t ) , \lambda _ { 2 } ( t ) , \ldots , \lambda _ { d } ( t ) \} ,
$$

so that the eigen-basis coincides with the canonical basis $\{ \vec { e } _ { 1 } , \dots , \vec { e } _ { d } \}$ and

$$
\lambda _ { 1 } ( t ) > \lambda _ { 2 } ( t ) > \cdots > \lambda _ { d } ( t ) \quad \mathrm { f o r \; a l l } \quad t \geq 0.\tag{10}
$$

We denote by $Q ( t ) , K ( t ) \in \mathbb { R } ^ { d \times d }$ the query and key matrices, and define

$$
Z _ { i } ( t ) = \sum _ { j = 1 } ^ { i } e ^ { \beta \langle Q x _ { i } ( t ) , K x _ { j } ( t ) \rangle } ,
$$

where $\beta > 0$ is a fixed parameter. The coefficients $a _ { i j }$ are then given by

$$
a _ { i j } ( t ) = a _ { i j } ( x _ { i } ( t ) , x _ { j } ( t ) ) = \frac { e ^ { \beta \langle Q x _ { i } , K x _ { j } \rangle } } { Z _ { i } ( t ) } .
$$

Define $Q ( t ) ^ { \top } K ( t ) = \mathcal { T } ( t )$ , so that

$$
a _ { i j } ( t ) = \frac { e ^ { \beta \langle x _ { i } , \mathcal { T } x _ { j } \rangle } } { Z _ { i } ( t ) } , \qquad Z _ { i } ( t ) = \sum _ { j = 1 } ^ { i } e ^ { \beta \langle x _ { i } , \mathcal { T } x _ { j } \rangle } .
$$

In particular, the evolution equation for the L-th token reads

$$
\partial _ { t } x _ { L } = \sum _ { j = 1 } ^ { L } a _ { L j } \operatorname { \mathbf { P } } _ { x _ { L } } ( V x _ { j } ) .
$$

The dynamical systems perspective—in which tokens are viewed as interacting particles—has attracted considerable interest from both the machine learning and mathematical communities. This framework provides a mathematically rigorous lens for understanding how Transformers internally organize information through token interactions. The synthesis of geometric, dynamical, and statistical insights makes the characterization of token dynamics both theoretically elegant and crucial for interpreting modern large-scale models.

**Token Dynamics for Causal Attention.** Token dynamics for causal attention have been studied recently in [37] for the time-independent setting and in [2] for the time-dependent setting. Since both works are closely related to our analysis, we briefly review their main results below.

• Time-Independent & Causal Attention: Karagodin et al. [37] established the convergence of the first token $x _ { 1 } ( t )$ for arbitrary constant value matrices $\overline { { V } } ^ { 2 }$ and proved global convergence of all tokens to $x _ { 1 } ( 0 )$ in the special case $V = I _ { d } .$ Their analysis leverages explicit closedform solutions and tools from generic dynamical systems (Schub genericity theorem). Importantly, they also predicted and conjectured a dimensional deduction mechanism based on experimental observations of real Transformer value matrices. The work of Karagodin et al. [37] further conjectured this dimensionality reduction mechanism and highlighted its practical implications:

An important practical consequence of these conjectures is that they describe a dimensionality reduction mechanism induced by the value matrix V . Token trajectories converge to $L \cap \mathbb { S } ^ { d - 1 }$ and, once restricted to this set, evolve as if governed by the scalar matrix $\lambda I _ { d }$ on the smaller sphere $\mathbb { S } ^ { \dim L - 1 }$ . For the pre-trained model of Lan et al. (2020), the spectra of the value matrices are shown in Figure 6, where some heads even exhibit a negative top eigenvalue $\lambda _ { \mathrm { m a x } } .$ A natural direction for future work is to analyze value matrices $\bar { V }$ arising in real-world networks and relate their leading eigenspaces to the semantic roles of layers and tokens.

• Fully Time-Dependent Case: Abella et al. [2] analyzed the causal model with fully timedependent matrices $V ( t ) , K ( t ) , Q ( t )$ . Assuming all initial tokens lie within a single hemisphere of $\left[ \mathbb { S } ^ { d - 1 } \right.$ , they employed a Lyapunov argument to prove global convergence to a single cluster $\xi _ { \mathrm { m a x } }$ , fully resolving the single-cluster regime. The hemisphere condition is pre-served under the dynamics, enabling a clean analytical framework, but restricts admissible initial configurations rarely satisfied in practice. However, their results do not resolve the conjecture established in [37].

In contrast, our work offers a mathematically rigorous lens for explaining how Transformers internally organize information through token interactions. To this end, we introduce a new analytical tool– which we term instability-within-the-flow–inspired by stability theory in physics. This framework enables us to partially resolve the conjecture and clarifies the synthesis of geometric, dynamical, and statistical perspectives underlying token dynamics. As a result, our characterization is both theoretically principled and practically informative for interpreting modern large-scale models.

**Structure of the proofs and key ideas .** Our first step is to derive the leading-order dynamics of the $L ^ { \mathrm { t h } }$ token, assuming that all preceding tokens have converged to $\pm \xi _ { \mathrm { m a x } }$ . This analysis is carried out in Section D and substantially simplifies the dynamics of the final token. Next, for notational convenience, we assume $\xi _ { \mathrm { m a x } } = \vec { e } _ { 1 }$ , which can be achieved without loss of generality by applying a unitary rotation to the solution. We then explicitly derive the coordinate-wise evolution equations for the $L ^ { \mathrm { t h } }$ token, as stated in Lemma D.4. These steps establish a natural and systematic setup for studying the dynamics of the final token.

Our first key result is presented in Theorem C.6. Roughly speaking, we uncover a high-dimensional reduction mechanism in which the dynamics collapse to exactly two coordinates for arbitrary matrices $Q$ and K. Our key idea is to separate the direction dynamics from the magnitude dynamics: once we factor out the overall magnitude of a block of coordinates, the remaining dynamics describe a competition over which direction the token points to. Because different coordinates have systematically different growth advantages (encoded by the ordered of the eigenvalues (10) of the value matrix $V )$ , this directional dynamics has a built-in drift that continuously sharpens the representation, pushing it toward the boundary where some coordinates vanish. As a result, the system cannot remain in a persistent mixed state: either a given coordinate loses mass and is suppressed, or it survives and eventually dominates, eliminating all weaker competitors. The only subtlety is noise inherited from earlier tokens, but as long as this residual signal decays faster than the scale of the current competition, it cannot prevent concentration. In effect, the dynamics behave like an expert-selection process: coordinates are tested one by one, and any direction that remains consistently active must ultimately win decisively. This explains why, despite the ambient dimension, the token collapses onto a low-dimensional structure driven by a small number of dominant features. The full detail of the proof of Theorem C.6 is presented in Section D.2.

Based on Theorem C.6, we develop our theory in two separate directions:

• <u>Structured time-dependent Q(t), K(t) (Theorem C.1).</u> Under suitable block-structure assumptions on $Q ( t )$ and $\overline { { K ( t ) } }$ , we derive an effective ODE governing the evolution of the projection $x _ { L }   \cdot   \xi _ { \mathrm { m a x } }$ (later denoted by $y _ { 1 } )$ , treating all remaining coordinates as perturbations. This reduction is carried out in Theorem D.10. Formally, the dynamics of $y _ { 1 }$ take the form

$$
\partial _ { t } y _ { 1 } = ( 1 - y _ { 1 } ^ { 2 } ) \thinspace M ( t , y _ { 1 } ) + o ( 1 ) ,\tag{11}
$$

where $o ( 1 )$ denotes a quantity that vanishes as $t \to \infty$ . Since the equation is non-autonomous and the right-hand side is not monotone for the two-cluster regime $\left\{ \xi _ { \mathrm { m a x } } , - \xi _ { \mathrm { m a x } } \right\}$ , we cannot linearize around a stationary solution and apply the stable manifold theorem as in [37, 28], nor use the Lyapunov method as in [7]. Instead, the right-hand side of (11) admits a “moving equilibrium” in the interior of $(-1,1)  —  \mathbf{a}$ phenomenon already visible in the simpler setting (37). This behavior corresponds precisely to the moving-hilltop analogy in the stability theory of physical systems, which we discuss in Section E. Our key insight is that, under suitable time-varying assumptions on the parameter matrices, this unstable equilibrium cannot trap the solution $y _ { 1 }$ in the interior of $\overline{(-1,1)}$ . Consequently, $x _ { L }$ must converge to one of the two clusters: $\xi _ { \mathrm { m a x } }$ (corresponding to $y _ { \mathrm { 1 } } = 1 ) \; \mathrm { o r } \; { - \xi _ { \mathrm { m a x } } }$ (corresponding to $y _ { 1 } = - 1 )$ . The full analytical framework is developed in Theorem E.1 and Section F. Importantly, our analysis is not limited to establishing convergence to the twocluster configuration. Rather, it also provides insight into alternative clustering behaviors that may arise in practice and elucidates the instability mechanisms that can unlock such dynamics. In particular, we present an example in which oscillatory drifting of the unstable equilibrium within the interior can trap the $L$ -th token and lead to dynamics distinct from convergence to $\pm \xi _ { \mathrm { m a x } }$ . This demonstrates that our assumptions are essentially sharp; see Proposition E.3.

• General stationary $Q , K$ (Theorem C.7). Once the parameter matrices $Q$ and K have stabilized, the dimension-reduction result of Theorem D.5 shows that, asymptotically, the token dynamics are confined to the manifold

$$
\mathbb { S } ^ { 1 } \times \{ 0 \} ^ { d - 2 } .
$$

This residual degree of freedom corresponds to a phase (or orientation) ambiguity in the embedding space. A natural question is whether the token may continue to rotate along this manifold indefinitely, even after the training dynamics appear to have converged. Using tools from complex analysis, we prove that the set of admissible long-time limit points on $\mathbb { S } ^ { 1 }$ is necessarily discrete. Consequently, the token representation must converge to a single fixed configuration (see Lemma $\mathbf { G } . 6 )$ . In particular, apparent stabilization of the parameter matrices $Q$ and K implies convergence of the token dynamics. We refer to Theorem C.7 and Section D.3 for the complete argument.

## C Main Results

**Theorem C.1.** Assume that $\mathcal { T } ( t ) = Q ^ { \top } K ( t )$ has the block structure

$$
\mathcal { T } ( t ) = \left( \begin{matrix} { m _ { 0 } ( t ) } & { 0 } \\ { 0 } & { m _ { 1 } ( t ) I _ { d - 1 } + \mathcal { B } ( t ) } \\ \end{matrix} \right) , \qquad \mathcal { B } ( t ) ^ { \top } = - \mathcal { B } ( t ) ,\tag{12}
$$

for some functions $m _ { 0 } ( t ) > 0$ and

$$
m _ { 1 } ( t ) < m _ { 0 } ( t ) + \frac { 1 } { 2 \beta } \qquad \mathit { f o r \; a l l } \; t \geq 0 .\tag{13}
$$

Assume further that

$$
\operatorname* { l i m } _ { t \to \infty } ( V ( t ) , \mathcal { T } ( t ) ) = ( V _ { \infty } , \mathcal { T } _ { \infty } ) , \qquad \operatorname* { l i m } _ { t \to \infty } V ^ { \prime } ( t ) = 0 ,
$$

where

$$
V _ { \infty } = { d i a g } \{ \lambda _ { 1 , \infty } , \ldots , \lambda _ { d , \infty } \} , \qquad \lambda _ { 1 , \infty } > \lambda _ { 2 , \infty } > \cdots > \lambda _ { d , \infty } , \qquad \lambda _ { 1 , \infty } > 0 .
$$

Suppose that

$$
x _ { i } ( t ) \longrightarrow \pm \vec { e } _ { 1 } \qquad \mathit { a s } \: t \to \infty , \quad i = 1 , \ldots , L - 1 .
$$

Then either of the following must hold

• There exists a sequence $t _ { n } \to \infty$ such that $x _ { L } ( t _ { n } ) \to \pm \vec { e } _ { 1 }$

• Then there exists an index $\ell \in \{ 2 , \ldots , d \}$ such that the following holds. For every solution $x _ { L } ( t )$ , all transverse components except one decay,

$$
x _ { L } ( t ) \cdot \vec { e } _ { j } \longrightarrow 0 \qquad { a s } \: t \to \infty , \quad \forall \: j \neq 1 , \ell ,\tag{14}
$$

so that the long–time dynamics collapses onto the two–dimensional subspace span $\{ \vec { e } _ { 1 } , \vec { e } _ { \ell } \}$

Within this reduced dynamics, a conditional uniqueness property holds: $\mathit { i f } \: x _ { L } ^ { ( 1 ) } ( t )$ and $x _ { L } ^ { ( 2 ) } ( t )$ are two solutions (possibly with different initial data) whose transverse components coincide,

$$
x _ { L } ^ { ( 1 ) } ( t ) \cdot \vec { e } _ { j } \equiv x _ { L } ^ { ( 2 ) } ( t ) \cdot \vec { e } _ { j } \qquad \forall   t \geq 0 , \: \forall   j \neq 1 , \ell ,\tag{15}
$$

then, except possibly for a single exceptional trajectory in this constraint class, the corresponding solution satisfies

$$
x _ { L } ( t _ { n } ) \longrightarrow \pm \vec { e } _ { 1 } \qquad { a l o n g \: s o m e \: s e q u e n c e \: } t _ { n } \to \infty .
$$

In particular, apart from this exceptional orbit, all solutions recurrently return to the dominant direction in the infinite–time limit.

**Remark C.2.** We show that, after stabilization of the earlier tokens, the dynamics of the remaining token $x _ { L } ( t )$ admits only two long–time possibilities. Either the trajectory visits the dominant direction $\vec { e } _ { 1 }$ infinitely many times as $t \to \infty$ , or the dynamics collapses onto a two–dimensional invariant subspace. Within this reduced two–dimensional regime, and under a natural conditional uniqueness assumption, all trajectories except possibly a single exceptional one recurrently return to $\vec { e } _ { 1 }$ . In this sense, our theorem provides a principled theoretical explanation for the emergence of $\vec { e } _ { 1 }$ as the dominant direction, even in the presence of time–varying attention.

**Remark C.3** (On the structural assumption for $\mathcal { T } ( t )   =   Q ^ { \top } K ( t ) )$ . The block structure in (12) ensures that the distinguished direction $\vec { e } _ { 1 }$ , corresponding to the leading eigenvalue of $V _ { \infty } ,$ remains an invariant axis under the $Q ^ { \top } K ( t )$ –induced interaction. No mixing occurs between $\vec { e } _ { 1 }$ and the transverse coordinates; all nontrivial coupling is confined to the orthogonal $( d - 1 ) \cdot$ –dimensional subspace through the skew–symmetric component $\mathcal { B } ( t )$ . The coefficients $m _ { 0 } ( t )$ and $m _ { 1 } ( t )$ control the relative strength of the interaction along and perpendicular to $\vec { e } _ { 1 }$ , while $\dot { B } ( t )$ contributes only rotational effects within the transverse space. This decomposition isolates the dominant direction dynamically and is precisely the structure needed for the reduction to a one–dimensional effective equation along $y _ { 1 }$

**Remark C.4.** The restriction (15) is not artificial. By part (i), all transverse coordinates except $\vec { e } _ { \ell }$ decay asymptotically and are therefore slaved to the dynamics in span $\{ \vec { e } _ { 1 } , \vec { e } _ { \ell } \}$ . The conditional uniqueness statement in part (ii) should thus be understood as a fiber–wise result: for each fixed transverse profile, the reduced two–dimensional dynamics admits at most one non–dominant trajectory.

**Remark C.5.** The structural assumptions

$$
\lambda _ { 1 } ( t ) > 0 , \qquad m _ { 0 } ( t ) > 0 , \qquad m _ { 1 } ( t ) < m _ { 0 } ( t ) + \frac { 1 } { 2 \beta }
$$

can in fact be replaced by the more general asymptotic condition

$$
\lambda _ { 1 , \infty } \: \beta m _ { 0 , \infty } L \; + \; ( \lambda _ { 1 , \infty } - \lambda _ { k , \infty } ) \operatorname* { m i n } \Bigl \{ 1 , \; 1 - 2 \beta ( m _ { 1 , \infty } - m _ { 0 , \infty } ) \Bigr \} \; > \; 0 , \qquad \operatorname { f o r }  \mathsf { a l l } \; k \geq 2 .
$$

However, to keep the presentation streamlined and the exposition focused, we will restrict attention to the simpler set of hypotheses stated in the theorem, under which all essential ideas already appear transparently.

**Theorem C.6** (Hierarchical Suppression Mechanism). Let $y ( t ) \in \mathbb { S } ^ { d - 1 }$ be the L-th token, and let $\varepsilon _ { L - 1 } ( t )$ denote the residual error contributed by the first $L \stackrel { \cdot } { - 1 }$ tokens. For each $\ell \in \{ 2 , \ldots , d \}$ define

$$
R _ { \ell } ( t ) = \Bigl ( \sum _ { j = \ell } ^ { d } y _ { j } ( t ) ^ { 2 } \Bigr ) ^ { 1 / 2 } , \qquad \kappa _ { \ell } ( t ) = \frac { \varepsilon _ { L - 1 } ( t ) } { R _ { \ell } ( t ) } .
$$

Suppose that for some $\ell \geq 2 ,$

$$
\kappa _ { \ell } ( t ) \longrightarrow 0 , \qquad ( t \rightarrow \infty ) .\tag{16}
$$

Then exactly one of the following two alternatives occurs:

(A) y<sub>ℓ</sub> becomes the dominant transverse direction.

$$
y _ { j } ( t ) \longrightarrow 0 , \qquad \mathit { f o r \; a l l } \; j \neq 1 , \ell .
$$

In this case the suppression process terminates at level ℓ.

(B) y<sub>ℓ</sub> is suppressed.

$$
y _ { \ell } ( t ) \longrightarrow 0 .
$$

Here the transverse vector $( y _ { \ell + 1 } , \ldots , y _ { d } )$ remains nontrivial, and the same mechanism applies at the next level $\ell + 1$ using $\kappa _ { \ell + 1 } ( t )$

Thus, whenever the error-to-transverse ratio becomes negligible at level $\ell ,$ the dynamics eliminate all but one of the coordinates $y _ { \ell } , \ldots , y _ { d } .$ Iterating this reduction yields a unique surviving transverse coordinate $y _ { k } ,$ , and the trajectory collapses onto the (ℓ)-dimensional subsystem spanned by

$$
( y _ { 1 } , y _ { 2 } , \ldots , y _ { \ell - 1 } , y _ { k } ) .
$$

**Theorem C.7.** Let $Q$ and K be arbitrary matrices. Assume that $x _ { i } ( t ) \rightarrow \pm \vec { e } _ { 1 }$ for all $i \leq L - 1$ and that the DDSC condition (34) holds for the final $L ^ { t h }$ token. Then there exists a finite subset $\mathcal { S } \subset \mathbb { S } ^ { d - 1 }$ such that, for almost every initial condition, the trajectory $x _ { L } ( t )$ converges to some $y _ { \star } \in \mathcal { S }$ as $t \to \infty$

Moreover, if the limit $y _ { \star }$ is not equal to $\pm \vec { e } _ { 1 } ,$ then $y _ { \star }$ must lie in a two–dimensional coordinate plane and take the form

$$
( \alpha _ { 1 } , 0 , \ldots , 0 , \alpha _ { \ell } , 0 , \ldots , 0 ) , \qquad \alpha _ { 1 } ^ { 2 } + \alpha _ { \ell } ^ { 2 } = 1 ,
$$

that $i s ,$ only the first and the ℓ-th coordinates are nonzero. In this case the limit point $y _ { \star }$ satisfies the scalar algebraic condition

$$
G ( y _ { \star } ) = 0 , \qquad \mathit { f o r \: s o m e } \: \ell \in \{ 2 , \ldots , d \} ,
$$

where

$$
G ( y ) = e ^ { \beta \: y \cdot \mathcal { T } y } \: ( \lambda _ { 1 } - \lambda _ { \ell } ) y _ { 1 } \; + \; \lambda _ { 1 } \big [ N _ { 1 } e ^ { \beta \: y \cdot \mathcal { T } \vec { e } _ { 1 } } - N _ { 2 } e ^ { - \beta \: y \cdot \mathcal { T } \vec { e } _ { 1 } } \big ] \: .
$$

**Remark C.8.** Theorem C.7 reveals an unexpectedly rigid structure in the high-dimensional token dynamics. Although the system is nonlinear and a priori allows infinitely many potential limit configurations, the theorem shows that the long-time behavior is governed by a finite set of isolated equilibria. This finiteness holds for all choices of $Q$ and K and for almost every initial condition. Even more striking is that every nontrivial limit point $y _ { \star }$ is forced to lie on a two-dimensional coordinate plane and is completely characterized by the scalar equation $G ( y _ { \star } ) = 0$ . Thus, a high-dimensional nonlinear problem collapses to solving a single one-dimensional equation and checking the sign of the eigenvalues of a $2 \times \bar { 2 }$ linearized system.

**Theorem C.9** (Sharpness of the condition $\lambda _ { \mathrm { 1 } } > 0 )$ . Suppose $\lambda _ { 1 } < 0 .$ . Then there exist $\beta > 0$ and $\lambda _ { 2 } < \lambda _ { 1 }$ such that, for $L   =   d   =   2 ,   \mathcal { T }   =   I _ { 2 } ,$ and $x _ { 1 } ( t ) \equiv \vec { e } _ { 1 }$ , one can find a nonempty open set $U \subset \mathbb { S } ^ { 1 }$ with the property that for all $x _ { 2 } ( 0 ) \in U$ , the limit

$$
\operatorname* { l i m } _ { t \to \infty } x _ { 2 } ( t )
$$

exists and satisfies

$$
\operatorname* { l i m } _ { t \to \infty } x _ { 2 } ( t ) \notin \{ \pm \vec { e } _ { 1 } \} .
$$

Proof. We write $x _ { 2 } ( t ) = x ( t ) \vec { e } _ { 1 } + y ( t ) \vec { e } _ { 2 } ,$ ,. From the equation $\partial _ { t } x _ { 2 } = a \operatorname { \mathbf { P } } _ { x _ { 2 } } ( V x _ { 2 } ) + b \lambda _ { 1 } \operatorname { \mathbf { P } } _ { x _ { 2 } } ( \vec { e } _ { 1 } )$ and the fact that $x _ { 2 } \in \mathbb { S } ^ { 1 }$ for all time, we deduce

$$
x ^ { \prime } ( t ) = \left( 1 - x ^ { 2 } \right) \frac { g ( x ) } { e ^ { \beta } + e ^ { \beta x } } , \quad g ( x ) = e ^ { \beta } ( \lambda _ { 1 } - \lambda _ { 2 } ) x + \lambda _ { 1 } e ^ { \beta x } .
$$

Thus, the first coordinate of $x _ { 2 }$ satisfies a scalar ODE taking values in $( - 1 , 1 )$ . In particular, if $g$ admits two distinct roots $r _ { 1 } , r _ { 2 } \in ( - 1 , 1 )$ , then by the vector field method we obtain

$$
\lim_{t \to \infty} x(t) \in \{r_1, r_2\}
$$

whenever the trajectory $x ( t )$ remains in the interval $( r _ { 1 } , r _ { 2 } )$ . We now show that such roots exist when $\lambda _ { 1 } < 0$ and $\beta$ is chosen appropriately. Suppose $\dot { r } \in ( - 1 , 1 )$ is a root of $g .$ Since $\lambda _ { 1 } < 0$ and $\lambda _ { 1 } - \lambda _ { 2 } > 0$ , it follows that $r > 0$ . The root condition $g ( r ) \dot { } = 0$ is equivalent to

$$
c ( \beta r ) = \gamma , \qquad c ( x ) = x e ^ { - x } , \qquad \gamma = \frac { | \lambda _ { 1 } | \beta } { e ^ { \beta } ( \lambda _ { 1 } - \lambda _ { 2 } ) } = \frac { | \lambda _ { 1 } | \beta } { e ^ { \beta } ( | \lambda _ { 2 } | - | \lambda _ { 1 } | ) } .\tag{17}
$$

Since $c ^ { \prime } ( x )   =   e ^ { - x } ( 1   -   x )$ , the function c is strictly increasing on $( 0 , 1 )$ and strictly decreasing on $( 1 , \infty )$ . We will show that when $\beta > 1$ and $\gamma \in ( \beta e ^ { - \beta } , e ^ { - 1 } )$ , the equation $c ( x ) = \gamma$ has two solutions, one solution in $( 0 , \beta ^ { - 1 } )$ and one solution in $\hat { ( \beta ^ { - 1 } , 1 ) }$ $\mathrm { A s } \; r \in ( 0 , 1 )$ , we examine solutions of $c ( \bar { r } ) = \gamma$ with $\bar { r } \in ( 0 , \beta )$

Indeed, because $\gamma   \in   (c(0),c(1))   =   (0,\widetilde{e^{-1}})$ and c is increasing on $( 0 , 1 )$ , there exists a solution $\bar { r } _ { 1 }   \in   ( 0 , 1 )$ . On $( 1 , \beta )$ , since c is decreasing and $\gamma   \in   (c(\beta),c(1)) \stackrel{\cdot}{=} (\beta e^{-\beta},e^{-1})$ , there exists another solution $\bar { r } _ { 2 } \in ( 1 , \beta )$ Consequently,

$$
g ( r _ { 1 } ) = g ( r _ { 2 } ) = 0 , \qquad r _ { 1 } = \textstyle \frac { \bar { r } _ { 1 } } { \beta } \in ( 0 , \beta ^ { - 1 } ) , \qquad r _ { 2 } = \textstyle \frac { \bar { r } _ { 2 } } { \beta } \in ( \beta ^ { - 1 } , 1 ) .
$$

Now if we take any data $x ( 0 ) = x _ { 2 } \cdot \vec { e } _ { 1 } \in ( r _ { 1 } , r _ { 2 } )$ , we have $x ( t ) \to x _ { \star } \in \{ r _ { 1 } , r _ { 2 } \}$ . This completes the proof. □

## D Deriving the Leading Dynamics

We define the error function

$$
\varepsilon _ { L - 1 } ( t ) = \sum _ { j = 1 } ^ { L - 1 } \bigl \| x _ { j } ( t ) - s _ { j } \vec { e } _ { 1 } \bigr \|
$$

Our inductive hypothesis for the first $L - 1$ tokens is

$$
\varepsilon _ { L - 1 } ( t ) \; \longrightarrow \; 0 \qquad \mathrm { a s } \; t \to \infty ,\tag{18}
$$

Here $s _ { j }$ simply records which cluster the token $x _ { j }$ converges $\mathrm { t o } \mathrm { : } \; \mathrm { + } 1$ corresponds to the “top” copy of $\vec { e } _ { 1 }$ and −1 to the “bottom” $\mathtt { c o p y } - \vec { e } _ { 1 }$ . To simplify the notation, in this paper we denote

$$
y = x _ { L }
$$

to be the $L ^ { t h }$ token. Our goal is to identify the leading dynamics of $y .$ The main results are stated in Theorem C.6. We assume (18). The evolution equation for $y = x _ { L }$ reads

$$
\partial _ { t } y \; = \; a _ { L L } \mathbf { P } _ { y } ( V y ) + \sum _ { j = 1 } ^ { L - 1 } a _ { L j } \mathbf { P } _ { y } ( V x _ { j } ) .\tag{19}
$$

Here

$$
a _ { L L } = \frac { e ^ { \beta \langle y , \mathcal { T } y \rangle } } { Z _ { L } ( t ) } , \qquad a _ { L j } = \frac { e ^ { \beta \langle y , \mathcal { T } x _ { j } \rangle } } { Z _ { L } ( t ) } ,
$$

with

$$
Z _ { L } ( t ) = e ^ { \beta \langle y , \mathcal { T } y \rangle } + \sum _ { j = 1 } ^ { L - 1 } e ^ { \beta \langle y , \mathcal { T } x _ { j } \rangle } .
$$

To extract the leading dynamics of $y \in \mathbb { S } ^ { d - 1 }$ , we introduce

$$
Z ( y ) = e ^ { \beta y \cdot \mathcal { T } y } + \sum _ { j = 1 } ^ { L - 1 } e ^ { s _ { j } \beta y \cdot \mathcal { T } \vec { e } _ { 1 } } ,
$$

and define

$$
a ( y ) = \frac { e ^ { \beta y \cdot \mathcal { T } y } } { Z ( y ) } , \qquad b ( y ) = \frac { 1 } { Z ( y ) } \sum _ { j = 1 } ^ { L - 1 } s _ { j } e ^ { s _ { j } \beta y \cdot \mathcal { T } \vec { e } _ { 1 } } .
$$

(20)

**Remark D.1.** The functions $Z , a , b$ are the functions $\textstyle Z _ { L } , a _ { L L } , \sum _ { j = 1 } ^ { L - 1 } a _ { L j }$ evaluated at $x _ { L } = y , x _ { j } =$ $s _ { j } \vec { e _ { 1 } }$

**Lemma D.2.** Let $N _ { 1 }$ denote the number of tokens among $\{ x _ { 1 } , x _ { 2 } , \ldots , x _ { L - 1 } \}$ converging to $\vec { e } _ { 1 }$ , and $N _ { 2 }$ the number converging $t o - \vec { e _ { 1 } }$ . Then

$$
Z ( y ) = e ^ { \beta y \cdot \mathcal { T } y } + N _ { 1 } e ^ { \beta y \cdot \mathcal { T } \vec { e } _ { 1 } } + N _ { 2 } e ^ { - \beta y \cdot \mathcal { T } \vec { e } _ { 1 } } ,
$$

$$
a ( y ) = \frac { e ^ { \beta y \cdot \mathcal { T } y } } { Z ( y ) } , \qquad b ( y ) = \frac { 1 } { Z ( y ) } \big ( N _ { 1 } e ^ { \beta y \cdot \mathcal { T } \vec { e } _ { 1 } } - N _ { 2 } e ^ { - \beta y \cdot \mathcal { T } \vec { e } _ { 1 } } \big ) .\tag{21}
$$

Proof. This follows directly from the definitions of $a , b ,$ and $Z .$

## D.1 Equations for the Coordinates of the $L ^ { t h }$ Token

We decompose

$$
y = \sum _ { i = 1 } ^ { d } y _ { i } \vec { e } _ { i } , \qquad y _ { i } ( t ) = y ( t ) \cdot \vec { e } _ { i } .\tag{22}
$$

**Proposition D.3.** The dynamics (19) can be rewritten in the form

$$
\partial _ { t } y \; = \; a ( y ) \operatorname { \mathbf { P } } _ { y } ( V y ) \; + \; b ( y ) \lambda _ { 1 } \operatorname { \mathbf { P } } _ { y } ( \vec { e } _ { 1 } ) \; + \; \vec { g } ( t ) ,\tag{23}
$$

where $\vec { g } ( t )$ is an error term satisfying

$$
| \vec { g } ( t ) | \lesssim \varepsilon _ { L - 1 } ( t ) .
$$

Proof. Starting from the equation (19) and applying the inductive hypothesis (18), we obtain the representation (23), where the error term $\vec { g } ( t )$ is given explicitly by

$$
\vec { g } ( t ) = { } ( a _ { L L } - a ( y ) ) \mathbf { P } _ { y } ( V y ) + \sum _ { j = 1 } ^ { L - 1 } \Bigl [ a _ { L j } - \frac { s _ { j } e ^ { s _ { j } \beta _ { y } \cdot \mathcal { T } \vec { e } _ { 1 } } } { Z ( y ) } \Bigr ] \mathbf { P } _ { y } ( V x _ { j } ) + \sum _ { j = 1 } ^ { L - 1 } a _ { L j } \mathbf { P } _ { y } \bigl ( V ( x _ { j } - s _ { j } \vec { e } _ { 1 } ) \bigr ) .
$$

Since $Z ( y )$ and $Z _ { L }$ are uniformly bounded below by a positive constant, it remains only to show that

$$
\left| e ^ { \beta { y } \cdot \mathcal { T } { x } _ { j } } - e ^ { s _ { j } \beta \: { y } \cdot \mathcal { T } \vec { e } _ { 1 } } \right| \; \longrightarrow \; 0 , \qquad t \to \infty .
$$

For any X, $Y \in [ - M , M ]$ we have the elementary bound

$$
| e ^ { X } - e ^ { Y } | \; \leq \; e ^ { M }   | X - Y | .
$$

Applying this with

$$
X = \beta   y \cdot { \mathcal T } x _ { j } , \qquad Y = s _ { j } \beta   y \cdot { \mathcal T } \vec { e } _ { 1 } ,
$$

gives

$$
| e ^ { \beta y \cdot \mathcal { T } x _ { j } } - e ^ { s _ { j } \beta y \cdot \mathcal { T } \vec { e } _ { 1 } } | \; \leq \; e ^ { \beta | \mathcal { T } \vec { e } _ { 1 } | } \left| \mathcal { T } \right| \beta \left| y \right| | x _ { j } - s _ { j } \vec { e } _ { 1 } | .
$$

This completes the proof.

We now decompose $\vec { g } ( t )$ as

$$
\vec { g } ( t ) = \sum _ { i = 1 } ^ { d } g _ { i } ( t ) \vec { e } _ { i } , \quad g _ { i } ( t ) = \vec { g } ( t ) \cdot \vec { e } _ { i } .
$$

**Lemma D.4.** Let y be a solution of (23). Then the first coordinate evolves according to

$$
y _ { 1 } ^ { \prime } ( t ) \; = \; a \big ( \lambda _ { 1 } - V y \cdot y \big ) y _ { 1 } \; + \; \lambda _ { 1 } b ( 1 - y _ { 1 } ^ { 2 } ) \; + \; g _ { 1 } ( t ) ,\tag{24}
$$

while for each $2 \leq i \leq d ,$ the coordinate y<sub>i</sub> satisfies

$$
y _ { i } ^ { \prime } ( t ) \; = \; a \big ( \lambda _ { i } - V y \cdot y \big ) y _ { i } \; - \; \left( \lambda _ { 1 } b \thinspace y _ { 1 } \right) y _ { i } \; + \; g _ { i } ( t ) .\tag{25}
$$

Proof. The identities (24) and (25) then follow directly by taking the inner product of (23) with $\vec { e } _ { i }$ Here we use the identities

$$
\mathbf { P } _ { y } ( V y ) \cdot \vec { e } _ { i } = ( \lambda _ { i } - V y \cdot y ) y _ { i } \quad ( i \geq 1 ) , \quad \mathbf { P } _ { y } ( \vec { e } _ { 1 } ) \cdot \vec { e } _ { 1 } = 1 - y _ { 1 } ^ { 2 } , \quad \mathbf { P } _ { y } ( \vec { e } _ { 1 } ) \cdot \vec { e } _ { i } = - y _ { 1 } y _ { i } \quad ( i \geq 2 ) .
$$

## D.2 Hierarchical Suppression Mechanism of Transverse Coordinates

In this section, we reveal a striking dimensionality–reduction phenomenon in the evolution of the final token $y ( t )   \in   \mathbb { R } ^ { d }$ Although the dynamics formally reside in a high-dimensional space, the long-time behavior is effectively governed by only a handful of intrinsic degrees of freedom. Put differently, despite the ambient dimension, the token behaves as though it were navigating a much lower-dimensional manifold. To formalize this structure, for each $\ell \in \{ 2 , \ldots , d \}$ we define

$$
R _ { \ell } ( t ) = \Biggl ( \sum _ { j = \ell } ^ { d } y _ { j } ^ { 2 } ( t ) \Biggr ) ^ { 1 / 2 } , \qquad y _ { ( \geq \ell ) } ( t ) = ( y _ { \ell } ( t ) , \ldots , y _ { d } ( t ) ) .
$$

Thus $R _ { \ell } ( t )$ measures the magnitude of the final $d - \ell + 1$ coordinates of the token:

$$
y ( t ) = \Big ( y _ { 1 } ( t ) , \ldots , y _ { \ell - 1 } ( t ) , \underbrace { y _ { \ell } ( t ) , \ldots , y _ { d } ( t ) } _ { y _ { ( \geq \ell ) } ( t ) } \Big ) .
$$

We further introduce the error-to-transverse ratio

$$
\kappa _ { \ell } ( t ) = \frac { \varepsilon _ { L - 1 } ( t ) } { R _ { \ell } ( t ) } ,\tag{26}
$$

which compares the upstream residual error—generated by the first $L - 1$ tokens—to the transverse radius of the current token. One can easily see that

$$
\kappa _ { 2 } ( t ) \leq \kappa _ { 3 } ( t ) \leq \cdots \leq \kappa _ { d } ( t )
$$

for all $t \geq 0$ . We recall Theorem C.6:

**Theorem D.5** (Hierarchical Suppression Mechanism). Let $y ( t ) \in \mathbb { S } ^ { d - 1 }$ be the L-th token, and let $\varepsilon _ { L - 1 } ( t )$ denote the residual error contributed by the first $L - 1$ tokens. For $\ell \in \{ 2 , \ldots , d \}$ , suppose that,

$$
\kappa _ { \ell } ( t ) \longrightarrow 0 , \qquad ( t \rightarrow \infty ) .\tag{27}
$$

Then exactly one of the following two alternatives occurs:

(A) y<sub>ℓ</sub> becomes the dominant transverse direction.

$$
y _ { j } ( t ) \longrightarrow 0 , \qquad \mathit { f o r \; a l l } \; j \neq 1 , \ell .
$$

In this case the suppression process terminates at level ℓ.

(B) y<sub>ℓ</sub> is suppressed.

$$
y _ { \ell } ( t ) \longrightarrow 0 .
$$

**Key Ideas.** To convey the core idea, let us begin with the simplest nontrivial example: $L = 2$ and $d = 3$ . In this case the first token is fixed, $x _ { 1 } ( t ) \equiv \vec { e } _ { 1 }$ , and we focus on the evolution of the second token $y = x _ { 2 } ( t )$ . From Lemma D.4, the coordinates $y _ { 2 }$ and $y _ { 3 }$ satisfy

$$
y _ { 2 } ^ { \prime } = a ( \lambda _ { 2 } - V y \cdot y ) y _ { 2 } - ( \lambda _ { 1 } b \thinspace y _ { 1 } ) y _ { 2 } , \qquad y _ { 3 } ^ { \prime } = a ( \lambda _ { 3 } - V y \cdot y ) y _ { 3 } - ( \lambda _ { 1 } b \thinspace y _ { 1 } ) y _ { 3 } .\tag{28}
$$

Introducing polar coordinates $y _ { 2 } = R$ cos $\theta , y _ { 3 } = R$ sin θ, we compute

$$
\partial _ { t } \left( \begin{matrix} { y _ { 2 } } \\ { y _ { 3 } } \\ \end{matrix} \right) = R ^ { \prime } ( t ) \left( \begin{matrix} { \operatorname { c o s } \theta } \\ { \operatorname { s i n } \theta } \\ \end{matrix} \right) + R \thinspace \theta ^ { \prime } ( t ) \left( \begin{matrix} { - \operatorname { s i n } \theta } \\ { \operatorname { c o s } \theta } \\ \end{matrix} \right) .
$$

Taking the dot product with the perpendicular vector $( - y _ { 3 } , y _ { 2 } )$ eliminates the $R ^ { \prime } ( t )$ term and isolates the angular dynamics:

$$
R ^ { 2 } \theta ^ { \prime } = \partial _ { t } \left( \begin{matrix} { y _ { 2 } } \\ { y _ { 3 } } \\ \end{matrix} \right) \cdot \left( \begin{matrix} { - y _ { 3 } } \\ { y _ { 2 } } \\ \end{matrix} \right) = a ( \lambda _ { 3 } - \lambda _ { 2 } ) y _ { 2 } y _ { 3 } ,
$$

and hence

$$
\theta ^ { \prime } ( t ) = a ( \lambda _ { 3 } - \lambda _ { 2 } ) \cos \theta \sin \theta .
$$

Thus the two-dimensional dynamics collapse to a single scalar ODE for $\theta ( t )$ . Because $\lambda _ { 3 } < \lambda _ { 2 }$ , the right-hand side has a fixed sign away from $\textstyle { \dot { \theta } } \in \{ 0 , { \frac { \pi } { 2 } } , { \tilde { \pi } } , { \frac { 3 \pi } { 2 } } \}$ , which forces $\theta ( t )$ to move monotonically toward the boundary points. Consequently,

$$
( y _ { 2 } ( t ) , y _ { 3 } ( t ) ) \longrightarrow \{ ( \pm R , 0 ) ,   ( 0 , \pm R ) \} ,
$$

showing that one of the two coordinates must be suppressed in the long-time limit.

This illustrates the key suppression mechanism: even in higher dimensions, the dynamics collapse to a low-dimensional angular system in which certain coordinates are monotonically driven to zero, leaving only one dominant direction.

**Remark D.6.** A major analytical difficulty arises when the transverse radius $R _ { \ell } ( t )$ becomes small. In this regime the angular variables develop a $1 / R \varrho$ singularity, making it impossible to close the argument using the raw coordinates alone. The quantity $\kappa _ { \ell } ( t )$ is introduced precisely to measure this competition: it compares the strength of the inherited error $\varepsilon _ { L - 1 } ( t )$ to the geometric scale $R _ { \ell } ( t )$ on which the angular flow evolves. The condition $\kappa _ { \ell } ( t ) \to 0$ ensures that the geometric suppression mechanism remains effective even when the transverse radius becomes small, allowing the reduced dynamics to overpower any residual perturbation.

Our theorem shows if a coordinate $y _ { \ell }$ continues to occupy a nontrivial portion of the transverse space—meaning $R _ { \ell } ( t )$ does not decay faster than the upstream error $\varepsilon _ { L - 1 } ( t )$ then the dynamics force this coordinate to eventually suppress all deeper coordinates $y _ { \ell + 1 } , \ldots , y _ { d }$ . Conversely, if $y _ { \ell }$ decays to zero, the mechanism automatically shifts to the next level, where the same dichotomy applies. Thus no direction can maintain a marginal presence forever: any coordinate that remains consistently filled (up to an $o ( 1 )$ perturbation from earlier tokens) must ultimately dominate and eliminate all others. To the best of our knowledge, this hierarchical concentration–versus–suppression phenomenon has not been previously justified rigorously in the analysis of token dynamics or related high-dimensional flows.

**Intuition behind the mathematical techniques.** In the simplified example above, the key idea is to select a vector that is perpendicular to $( y _ { 2 } , y _ { 3 } )$ so that, when we take a dot product with the evolution equation, the term $- ( \lambda _ { 1 } b   y _ { 1 } ) y _ { i }$ in the equation (28) cancels out. In two dimensions this perpendicular direction is simply $( - y _ { 3 } , y _ { 2 } )$ . In three dimensions, the coordinates $( y _ { 2 } , y _ { 3 } , y _ { 4 } )$ are expressed in spherical variables, and the appropriate perpendicular directions are given by the standard orthonormal basis associated with those coordinates. More precisely, we write the vector $( y _ { 2 } , y _ { 3 } , y _ { 4 } )$ in spherical coordinates as

$$
( y _ { 2 } , y _ { 3 } , y _ { 4 } ) ^ { \top } = R _ { 2 } ( t ) \thinspace \mathcal { M } ,
$$

where

$$
\mathcal { M } = \left( \begin{matrix} { \operatorname { c o s } \varphi _ { 1 } } \\ { \operatorname { s i n } \varphi _ { 1 } \: \operatorname { c o s } \varphi _ { 2 } } \\ { \operatorname { s i n } \varphi _ { 1 } \: \operatorname { s i n } \varphi _ { 2 } } \\ \end{matrix} \right) , \qquad R _ { 2 } ( t ) = \sqrt { y _ { 2 } ^ { 2 } + y _ { 3 } ^ { 2 } + y _ { 4 } ^ { 2 } } .
$$

A natural perpendicular direction is then

$$
\partial _ { \varphi _ { 1 } } \mathcal { M } = \left( \begin{matrix} { - \operatorname { s i n } \varphi _ { 1 } } \\ { \operatorname { c o s } \varphi _ { 1 } \operatorname { c o s } \varphi _ { 2 } } \\ { \operatorname { c o s } \varphi _ { 1 } \operatorname { s i n } \varphi _ { 2 } } \\ \end{matrix} \right) ,
$$

and indeed $\mathcal { M } \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } = 0$ . This same principle extends to general dimension: we choose a direction orthogonal to $( y _ { 2 } , \ldots , y _ { d } )$ so that the undesirable linear term is eliminated, allowing us to isolate the key dynamics in the remaining coordinates.

Proof of Theorem C.6. To simplify the notation, and without loss of generality, we may assume $\ell = 2$ Our goal is to show that if $\kappa _ { 2 } ( t ) \to 0 \; \mathrm { a s } \; t \to \infty ,$ , then the dynamics reduce to the two-dimensional subsystem spanned by $( y _ { 1 } , y _ { k } )$ . Since all nontrivial behavior occurs only when d $\geq 3$ , we henceforth also assume $d \geq 3 .$ . We introduce standard angular coordinates $\varphi _ { 1 } , \ldots , \varphi _ { d - 2 }$ so that

$$
\begin{aligned} { y _ { 2 } } & { { } = R _ { 2 } ( t ) \: \operatorname { c o s } \varphi _ { 1 } , } \\ { y _ { 3 } } & { { } = R _ { 2 } ( t ) \: \operatorname { s i n } \varphi _ { 1 } \operatorname { c o s } \varphi _ { 2 } , } \\ { y _ { 4 } } & { { } = R _ { 2 } ( t ) \: \operatorname { s i n } \varphi _ { 1 } \operatorname { s i n } \varphi _ { 2 } \operatorname { c o s } \varphi _ { 3 } , } \\ { } & { { } \vdots } \\ { y _ { d - 1 } } & { { } = R _ { 2 } ( t ) \: \operatorname { s i n } \varphi _ { 1 } \cdots \operatorname { s i n } \varphi _ { d - 3 } \operatorname { c o s } \varphi _ { d - 2 } , } \\ { y _ { d } } & { { } = R _ { 2 } ( t ) \: \operatorname { s i n } \varphi _ { 1 } \cdots \operatorname { s i n } \varphi _ { d - 3 } \operatorname { s i n } \varphi _ { d - 2 } . } \\ \end{aligned}
$$

We write $\vec { y } _ { \geq 2 } ( t ) = \mathcal { M } ( R _ { 2 } ( t ) , \varphi )$ , where $\varphi = ( \varphi _ { 1 } , \ldots , \varphi _ { d - 2 } ) \in [ 0 , \pi ] ^ { d - 3 } \times [ 0 , 2 \pi )$ . It is classical that the spherical coordinate map satisfies

$$
\partial _ { \varphi _ { i } } \mathcal { M } \cdot \; \partial _ { \varphi _ { j } } \mathcal { M } = 0 \quad ( i \neq j ) , \qquad \mathcal { M } \cdot \partial _ { \varphi _ { i } } \mathcal { M } = 0 .
$$

By the chain rule, the time derivative of M is

$$
\partial _ { t } \mathcal { M } = R _ { 2 } ^ { \prime } ( t )   \frac { \mathcal { M } } { R _ { 2 } } \: + \: A   \partial _ { t } \varphi ,\tag{29}
$$

where the matrix $A \in \mathbb { R } ^ { ( d - 1 ) \times ( d - 2 ) }$ has columns

$$
A = \big ( \partial _ { \varphi _ { 1 } } \mathcal { M } , \; \partial _ { \varphi _ { 2 } } \mathcal { M } , \; \dots , \; \partial _ { \varphi _ { d - 2 } } \mathcal { M } \big ) .
$$

Recalling (25), we have

$$
\partial _ { t } \mathcal { M } = a ( y ) \operatorname { \mathsf { d i a g } } \{ \lambda _ { 2 } , \lambda _ { 3 } , \ldots , \lambda _ { d } \} \operatorname { \mathcal { M } } - a ( y ) \operatorname { \mathit { V } } y \cdot y \operatorname { \mathcal { M } } - \lambda _ { 1 } b ( y ) \operatorname { \mathit { y } } _ { 1 } \operatorname { \mathcal { M } } + \vec { g } _ { \geq 2 } ( t ) ,
$$

where $\vec { g } _ { \geq 2 } ( t ) = ( g _ { 2 } ( t ) , \ldots , g _ { d } ( t ) )$ . Since $\mathcal { M } \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } = 0$ , we obtain

$$
\partial _ { t } \mathcal { M } \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } = a ( y ) \left[ \mathsf { d i a g } \{ \lambda _ { 2 } , \lambda _ { 3 } , \dots , \lambda _ { d } \} \right] \mathcal { M } \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } + \vec { g } _ { \geq 2 } ( t ) \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } .\tag{30}
$$

Combining (29) and (30), we get

$$
A \mathop { { \partial } _ { t } \varphi } \cdot \mathop { { \partial } _ { \varphi _ { 1 } } \mathcal { M } } = a ( y ) \left[ \mathsf { d i a g } \{ \lambda _ { 2 } , \lambda _ { 3 } , \ldots , \lambda _ { d } \} \right] \mathcal { M } \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } + \vec { g } _ { \geq 2 } ( t ) \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } .
$$

Hence,

$$
A \mathop { { \partial } _ { t } \varphi } \cdot \mathop { { \partial } _ { \varphi _ { 1 } } \mathcal { M } } = a ( y ) \left[ \mathsf { d i a g } \{ \lambda _ { 2 } , \lambda _ { 3 } , \dots , \lambda _ { d } \} \right] \mathcal { M } \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } + \vec { g } _ { \geq 2 } ( t ) \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } .
$$

Here we used

$$
A \mathop { { \partial _ { t } \varphi } } \cdot \mathop { { \partial _ { \varphi _ { 1 } } \mathcal { M } } } = \mathop { { \partial _ { t } \varphi } } \cdot A ^ { \top } \mathop { { \partial _ { \varphi _ { 1 } } \mathcal { M } } } = R _ { 2 } ^ { 2 } \mathop { { \partial _ { t } \varphi _ { 1 } } } .
$$

To compute the right-hand side, consider

$$
\sum _ { i = 2 } ^ { d } \lambda _ { i }   y _ { i }   \partial _ { \varphi _ { 1 } } y _ { i } .
$$

A direct calculation gives

$$
\sum _ { i = 2 } ^ { d } \lambda _ { i } \thinspace y _ { i } \thinspace \partial _ { \varphi _ { 1 } } y _ { i } = R _ { 2 } ( t ) ^ { 2 } { \thinspace \operatorname { s i n } \varphi _ { 1 } \thinspace \operatorname { c o s } \varphi _ { 1 } } \Big ( - \lambda _ { 2 } + \sum _ { i = 3 } ^ { d } \lambda _ { i } \thinspace \alpha _ { i } ^ { 2 } \Big ) ,\tag{31}
$$

where the coefficients $\alpha _ { i }$ are given by the standard angular factors where

$$
\begin{cases} { \alpha _ { 3 } = \operatorname { c o s } \varphi _ { 2 } , } \\ { \alpha _ { 4 } = \operatorname { s i n } \varphi _ { 2 } \operatorname { c o s } \varphi _ { 3 } , } \\ { \alpha _ { 5 } = \operatorname { s i n } \varphi _ { 2 } \operatorname { s i n } \varphi _ { 3 } \operatorname { c o s } \varphi _ { 4 } , } \\ { \vdots } \\ { \alpha _ { d - 1 } = \Big ( \prod _ { k = 2 } ^ { d - 3 } \operatorname { s i n } \varphi _ { k } \Big ) \operatorname { c o s } \varphi _ { d - 2 } , } \\ { \alpha _ { d } = \prod _ { k = 2 } ^ { d - 2 } \operatorname { s i n } \varphi _ { k } . } \\ \end{cases}
$$

Since the coefficients $\alpha _ { 3 } ^ { 2 } , \ldots , \alpha _ { d } ^ { 2 }$ are nonnegative and satisfy $\textstyle \sum _ { i = 3 } ^ { d } \alpha _ { i } ^ { 2 } = 1$ , the bracket in (31) is estimated as

$$
- \lambda _ { 2 } + \sum _ { i = 3 } ^ { d } \lambda _ { i } \alpha _ { i } ^ { 2 } \leq - ( \lambda _ { 2 } - \lambda _ { 3 } ) < 0 .
$$

whenever $\lambda _ { 1 } > \lambda _ { 2 } > \cdots > \lambda _ { d } .$ . This implies

$$
\sum _ { i = 2 } ^ { d } \lambda _ { i } \thinspace y _ { i } \thinspace \partial _ { \varphi _ { 1 } } y _ { i } = - c ( t ) R _ { 2 } ^ { 2 } \operatorname { c o s } \varphi _ { 1 } \operatorname { s i n } \varphi _ { 1 } .
$$

where

$$
c ( t ) \geq \lambda _ { 2 } - \lambda _ { 3 } > 0\tag{32}
$$

This implies

$$
\partial _ { t } \varphi _ { 1 } = - a ( y ) \: c ( t ) \: \operatorname { s i n } \varphi _ { 1 } \: \operatorname { c o s } \varphi _ { 1 } + \frac { \vec { g } _ { \geq 2 } ( t ) \: \cdot \: \partial _ { \varphi _ { 1 } } \mathcal { M } } { R _ { 2 } ( t ) ^ { 2 } } ,\tag{33}
$$

where c is given in (32). By Proposition D.3 $| \vec { g } _ { \geq 2 } ( t ) | \lesssim \varepsilon _ { L - 1 } ( t )$ and the fact that $| \partial _ { \varphi _ { 1 } } \mathcal { M } | \lesssim R _ { 2 } ( t )$ we obtain

$$
\frac { \vec { g } _ { \geq 2 } ( t ) \: \cdot \: \partial _ { \varphi _ { 1 } } \mathcal { M } } { R _ { 2 } ( t ) ^ { 2 } } \; \lesssim \; \kappa _ { 2 } ( t ) .
$$

Since $\kappa _ { 2 } ( t ) \to 0 \; \mathrm { a s } \; t \to \infty$ , the forcing term in the equation (33) converges to 0 as $t \to \infty$ . We now show that one of the following two alternatives holds:

$$
\begin{aligned} { \bullet ( \operatorname { c o s } \varphi _ { 1 } ( t ) , \operatorname { s i n } \varphi _ { 1 } ( t ) ) } & { { } \to ( 0 , \pm 1 ) \; \mathsf { a s } \; t \to \infty , } \\ { \bullet ( \operatorname { c o s } \varphi _ { 1 } ( t ) , \operatorname { s i n } \varphi _ { 1 } ( t ) ) } & { { } \to ( \pm 1 , 0 ) \; \mathsf { a s } \; t \to \infty . } \\ \end{aligned}
$$

**Claim 1.** If there exists a sequence $t _ { n } \to \infty$ such that

$$
( \operatorname { c o s } \varphi _ { 1 } ( t _ { n } ) , \operatorname { s i n } \varphi _ { 1 } ( t _ { n } ) ) \to ( \pm 1 , 0 ) ,
$$

then in fact

$$
( \operatorname { c o s } \varphi _ { 1 } ( t ) , \operatorname { s i n } \varphi _ { 1 } ( t ) ) \to ( \pm 1 , 0 ) \quad \mathsf { a s } \; t \to \infty .
$$

Proof of Claim 1. Since $\varphi _ { 1 } ( t _ { n } ) \in [ 0 , \pi ]$ , we may assume $\varphi _ { 1 } ( t _ { n } ) \to \bar { \theta } \in [ 0 , \pi ]$ . Lemma 45 gives sin ¯θ cos $\bar { \theta } = 0$ , hence $\bar { \theta } \stackrel { \cdot } { \in } \{ \dot { 0 } , \frac { \dot { \pi } } { 2 } , \pi \}$ . Because sin $\varphi _ { 1 } ( t _ { n } ) \to 0$ , we further obtain $\bar { \theta } \in \{ 0 , \pi \}$

Choose $\delta _ { 0 } > 0$ sufficiently small so that

$$
\operatorname { c o s } ( \bar { \theta } + \delta ) \; { \operatorname { s i n } ( \bar { \theta } + \delta ) } \geq c _ { \delta _ { 0 } } > 0 , \qquad 0 < \delta < \delta _ { 0 } .
$$

We show that $\varphi _ { 1 } ( t ) \rightarrow \bar { \theta }$ . Fix $\delta \in ( 0 , \delta _ { 0 } )$ and define

$$
z ( t ) = \bar { \theta } + \delta - \varphi _ { 1 } ( t ) .
$$

Since $\varphi _ { 1 } ( t _ { n } ) \to \bar { \theta } ,$ we have $z ( t _ { n } ) > 0$ for all large n. As $\frac { \vec { g } _ { \geq 2 } ( t ) \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } } { R _ { 2 } ^ { 2 } } \to 0$ , we further assume

$$
\Big | \frac { \vec { g } _ { \geq 2 } ( t ) \cdot \partial _ { \varphi _ { 1 } } \mathcal { M } } { R _ { 2 } ^ { 2 } } \Big | \leq 0 . 1 \operatorname* { i n f } _ { y \in \mathbb { S } ^ { d } } a ( y ) ( \lambda _ { 2 } - \lambda _ { 3 } ) c _ { \delta _ { 0 } } , \quad t \geq t _ { n _ { \delta } } .
$$

Then for every

$$
T \geq t _ { n _ { \delta } } \quad \mathsf { w i t h } \quad z ( T ) = 0 \quad ( \Leftrightarrow \: \varphi _ { 1 } ( T ) = \bar { \theta } + \delta ) ,
$$

we have $z ^ { \prime } ( T ) = - \varphi _ { 1 } ^ { \prime } ( T ) > 0$ . Lemma G.1 implies $\varphi _ { 1 } ( t ) < \bar { \theta } + \delta$ for all $t \geq t _ { n _ { \delta } } .$ . A symmetric argument yields $\varphi _ { 1 } ( t ) > \bar { \theta } - \delta$ for all large t. Thus $\varphi _ { 1 } ( t ) \overset { \cdot \cdot \cdot } { \to } \bar { \theta } .$ This proves the claim.

**Claim 2.** Exactly one of the following holds:

$$
\bullet ( \operatorname { c o s } \varphi _ { 1 } ( t ) , \operatorname { s i n } \varphi _ { 1 } ( t ) ) \to ( 0 , \pm 1 ) ,
$$

$$
\bullet ( \operatorname { c o s } \varphi _ { 1 } ( t ) , \operatorname { s i n } \varphi _ { 1 } ( t ) ) \to ( \pm 1 , 0 ) .
$$

Proof of Claim 2. Let

$$
\zeta _ { 0 } = \liminf _ { t \rightarrow \infty } | \cos \varphi _ { 1 } ( t ) | , \qquad \zeta _ { 1 } = \limsup _ { t \rightarrow \infty } | \cos \varphi _ { 1 } ( t ) | .
$$

If $\zeta _ { 0 } = \zeta _ { 1 }$ , then $\textstyle \operatorname* { l i m } _ { t \to \infty } | \operatorname { c o s } \varphi _ { 1 } ( t ) |$ exists. Using Lemma G.2 applied to (33) and the intermediate value theorem, the limit must lie in $\{ - 1 , 0 , 1 \}$ .

Now assume $0 \leq \zeta _ { 0 } < \zeta _ { 1 } \leq 1$ . Choose $t _ { n } \to \infty$ such that

$$
| \operatorname { c o s } \varphi _ { 1 } ( t _ { n } ) | \to \zeta _ { 0 } , \qquad \varphi _ { 1 } ( t _ { n } ) \to \bar { \theta } \in [ 0 , \pi ] .
$$

Lemma G.2 again implies $\bar { \theta } \in \{ 0 , \textstyle \frac { \pi } { 2 } , \pi \}$ , and $\zeta _ { 0 } = | \cos \bar { \theta } | .$

If $\bar { \theta } \in \{ 0 , \pi \}$ , Claim 1 yields $\varphi _ { 1 } ( t ) \to \bar { \theta } , \mathrm { s o } \; \zeta _ { 0 } = \lim | \cos \varphi _ { 1 } ( t ) | = 1$ , contradicting $\zeta _ { 0 } < \zeta _ { 1 }$ . Thus $\begin{array} { r } { \bar { \theta } = \frac { \pi } { 2 } , \mathrm {  ~ g i v i n g ~ } \zeta _ { 0 } = 0 . } \end{array}$

Next choose $t _ { n } \to \infty$ such that $| \operatorname { c o s } \varphi _ { 1 } ( t _ { n } ) | \to \zeta _ { 1 } > 0$ . Lemma G.2 gives $\varphi _ { 1 } ( t _ { n } ) \to \bar { \theta } \in \{ 0 , \textstyle \frac { \pi } { 2 } , \pi \}$ with $\zeta _ { 1 } = | \cos \bar { \theta } |$

$\operatorname { I f } { \bar { \theta } } \in \{ 0 , \pi \}$ , Claim 1 implies $\varphi _ { 1 } ( t ) \to \bar { \theta } ,$ hence $\zeta _ { 1 } = \operatorname* { l i m } | \cos \varphi _ { 1 } ( t ) | = 1 = \zeta _ { 0 } ,$ a contradiction. If $\begin{array} { r } { \bar { \theta } = \frac { \pi } { 2 } } \end{array}$ , then $\zeta _ { 1 } = 0$ , another contradiction. This proves the claim. From the arguments above, we have

$$
y _ { 2 } ( t ) = R _ { 2 } ( t ) \: \operatorname { c o s } \varphi _ { 1 } ( t ) , \qquad \operatorname { c o s } \varphi _ { 1 } ( t ) \longrightarrow \pm 1 \; { \bf o r } \; 0 \quad ( t \to \infty ) .
$$

If cos $\varphi _ { 1 } ( t ) \to 0$ , then $y _ { 2 } ( t ) \rightarrow 0$ , and we apply the same polar–coordinate analysis to the remaining block $( y _ { 3 } , \ldots , y _ { d } )$ , now using $R _ { 3 }$ and the next angular variable.

If instead cos $\varphi _ { 1 } ( t )   \rightarrow   \pm 1$ , then $y _ { 2 } ( t )$ converges to a nonzero limit while all other transverse coordinates satisfy $y _ { j } ( t ) \rightarrow 0$ for $j \geq 3 .$ In this case y<sub>2</sub> is the unique surviving transverse direction, and we set $k = 2 .$ The proof is complete. □

**Corollary D.7** (Condition for exactly two surviving coordinates). Under the hierarchical suppression mechanism, the long-time dynamics satisfy

$$
y _ { j } ( t ) \to 0 \qquad ( j \neq 1 , \ell )
$$

for some unique $\ell \geq 2 \; i f$ and only if there exists an index $\ell \in \{ 2 , \ldots , d \}$ such that

$$
\kappa _ { \ell } ( t ) \to 0 \quad \mathit { a n d } \quad y _ { \ell } ( t ) \not \to 0 .
$$

In this case the algorithm terminates at level $\ell ,$ and the only nonvanishing coordinates in the limit are $y _ { 1 }$ and $y _ { \ell } .$

**Definition D.8** (Dominant–Direction Selection Condition). For a given level $\ell \in \{ 2 , \ldots , d \}$ , we say that the Dominant–Direction Selection Condition holds if there exists $\ell \in [ 2 , d ]$ such that

$$
\kappa _ { \ell } ( t ) \to 0 \qquad \mathtt { a n d } \qquad y _ { \ell } ( t ) \not \to 0 .\tag{34}
$$

Equivalently, this means that

$$
\varepsilon _ { L - 1 } ( t ) \: \ll \: R _ { \ell } ( t ) ,
$$

while the ℓ-th coordinate itself retains a nonvanishing amplitude. When this condition holds, level ℓ is the first surviving transverse direction, and all deeper coordinates $y _ { \ell + 1 } , \ldots , y _ { d }$ are suppressed by the hierarchical mechanism.

**Proposition D.9.** If there exist $\delta > 0$ and $T _ { \delta } > 0$ such that

$$
1 - y _ { 1 } ( t ) ^ { 2 } \geq \delta \qquad \mathit { f o r \; a l l } \; t \geq T _ { \delta } ,
$$

then the condition (34) holds.

Proof. Since $y ( t ) \in \mathbb { S } ^ { d - 1 }$ , we have $R _ { 2 } ( t ) ^ { 2 } + y _ { 1 } ( t ) ^ { 2 } = 1$ . Hence,

$$
\kappa _ { 2 } ( t ) = \frac { \varepsilon _ { L - 1 } ( t ) } { \sqrt { 1 - y _ { 1 } ( t ) ^ { 2 } } } .
$$

For all $t \geq T _ { \delta }$ , the assumption $1 - y _ { 1 } ( t ) ^ { 2 } \geq \delta$ implies

$$
\kappa _ { 2 } ( t ) \leq \delta ^ { - 1 / 2 } \: \varepsilon _ { L - 1 } ( t ) \to 0 \qquad \mathtt { a s } \; t \to \infty .
$$

If $y _ { 2 } ( t ) \not \to 0 ,$ then we choose $\ell = 2 .$ . In that case, Theorem C.6 implies that $y _ { j } ( t ) \rightarrow 0$ for every $j \geq \dot { 3 }$ . If instead $y _ { 2 } ( t ) \rightarrow 0$ , we proceed to $\kappa _ { 3 }$ . Since $y _ { 2 } ( t ) \rightarrow 0$ , by enlarging $T _ { \delta }$ if necessary we have

$$
R _ { 3 } ( t ) ^ { 2 } = 1 - y _ { 1 } ( t ) ^ { 2 } - y _ { 2 } ( t ) ^ { 2 } \geq \textstyle { \frac { 1 } { 4 } } \delta \qquad \operatorname { f o r \: a l l } t \geq T _ { \delta } .
$$

Therefore,

$$
\kappa _ { 3 } ( t ) \leq 2 \operatorname { \delta } ^ { - 1 / 2 } \varepsilon _ { L - 1 } ( t ) \to 0 .
$$

Continuing this argument inductively, we obtain the desired conclusion.

**Theorem D.10.** Recall the definition of $N _ { 1 } , N _ { 2 }$ in Lemma $D . 2 .$ Under the condition (34), the equation (24) can be written as

$$
\partial _ { t } y _ { 1 } = ( 1 - y _ { 1 } ^ { 2 } ) F ( y ) + U ( t ) ,
$$

where $U ( t ) \to 0 \; a s \; t \to \infty ,$ , and

$$
\begin{aligned} { F ( t , y ) } & { { } = \frac { G ( t , y ) } { Z ( t , y ) } , } \\ { G ( t , y ) } & { { } = e ^ { \beta \thinspace y \cdot \mathcal { T } ( t ) y } \left( \lambda _ { 1 } ( t ) - \lambda _ { \ell } ( t ) \right) y _ { 1 } + \lambda _ { 1 } ( t ) \Big [ N _ { 1 } e ^ { \beta \thinspace y \cdot \mathcal { T } ( t ) \vec { e } _ { 1 } } - N _ { 2 } e ^ { - \beta \thinspace y \cdot \mathcal { T } ( t ) \vec { e } _ { 1 } } \Big ] , } \\ { Z ( t , y ) } & { { } = e ^ { \beta \thinspace y \cdot \mathcal { T } ( t ) y } + N _ { 1 } e ^ { \beta \thinspace y \cdot \mathcal { T } ( t ) \vec { e } _ { 1 } } + N _ { 2 } e ^ { - \beta \thinspace y \cdot \mathcal { T } ( t ) \vec { e } _ { 1 } } . } \\ \end{aligned}\tag{35}
$$

When the matrix $\mathcal { T } = Q ^ { \top } K$ has the form (12), we obtain

$$
\begin{aligned} { F ( t , y _ { 1 } ) } & { { } = \frac { G ( t , y _ { 1 } ) } { Z ( t , y _ { 1 } ) } , } \\ { G ( t , y _ { 1 } ) } & { { } = e ^ { \beta \; ( m _ { 1 } ( t ) + ( m _ { 0 } ( t ) - m _ { 1 } ( t ) ) y _ { 1 } ^ { 2 } ) } \left( \lambda _ { 1 } ( t ) - \lambda _ { \ell } ( t ) \right) y _ { 1 } + \lambda _ { 1 } ( t ) \Big [ N _ { 1 } e ^ { \beta m _ { 0 } ( t ) y _ { 1 } } - N _ { 2 } e ^ { - \beta m _ { 0 } ( t ) y _ { 1 } } \Big ] , } \\ { Z ( t , y _ { 1 } ) } & { { } = e ^ { \beta \; ( m _ { 1 } ( t ) + ( m _ { 0 } ( t ) - m _ { 1 } ( t ) ) y _ { 1 } ^ { 2 } ) } + N _ { 1 } e ^ { \beta m _ { 0 } ( t ) y _ { 1 } } + N _ { 2 } e ^ { - \beta m _ { 0 } ( t ) y _ { 1 } } . } \\ \end{aligned}\tag{36}
$$

Proof. From Corollary D.7, there exists $\ell \in [ 2 , d ]$ such that $y _ { j } ( t ) \rightarrow 0$ for all $j \neq 1 , \ell .$ We recall (24). Observe first that

$$
\begin{aligned} { \lambda _ { 1 } - V y \cdot y } & { { } = \lambda _ { 1 } \sum _ { j = 1 } ^ { d } y _ { j } ^ { 2 } - \sum _ { j = 1 } ^ { d } \lambda _ { j } y _ { j } ^ { 2 } = \sum _ { j = 2 } ^ { d } ( \lambda _ { 1 } - \lambda _ { j } ) y _ { j } ^ { 2 } } \\ { } & { { } = ( \lambda _ { 1 } - \lambda _ { \ell } ) y _ { \ell } ^ { 2 } + \sum _ { j \neq \ell } ( \lambda _ { 1 } - \lambda _ { j } ) y _ { j } ^ { 2 } } \\ { } & { { } = ( \lambda _ { 1 } - \lambda _ { \ell } ) \Big [ 1 - y _ { 1 } ^ { 2 } - \sum _ { j \neq \ell } y _ { j } ^ { 2 } \Big ] + \sum _ { j \neq \ell } ( \lambda _ { 1 } - \lambda _ { j } ) y _ { j } ^ { 2 } } \\ { } & { { } = ( \lambda _ { 1 } - \lambda _ { \ell } ) ( 1 - y _ { 1 } ^ { 2 } ) + \sum _ { j \neq \ell } ( \lambda _ { \ell } - \lambda _ { j } ) y _ { j } ^ { 2 } . } \\ \end{aligned}
$$

Hence the equation for $y _ { 1 }$ becomes

$$
\partial _ { t } y _ { 1 } = ( 1 - y _ { 1 } ^ { 2 } ) \Big [ a ( \lambda _ { 1 } - \lambda _ { \ell } ) y _ { 1 } + \lambda _ { 1 } b \Big ] + g _ { 1 } ( t ) + a y _ { 1 } \sum _ { j \neq \ell } ( \lambda _ { \ell } - \lambda _ { j } ) y _ { j } ^ { 2 } .
$$

By Lemma D.2, we have

$$
a ( \lambda _ { 1 } - \lambda _ { \ell } ) y _ { 1 } + \lambda _ { 1 } b = F ( y ) .
$$

Define

$$
U ( t ) = g _ { 1 } ( t ) + a y _ { 1 } \sum _ { j \neq 1 , \ell } ( \lambda _ { \ell } - \lambda _ { j } ) y _ { j } ^ { 2 } ,
$$

and the desired representation follows. Finally, note that

$$
y \cdot \mathcal { T } y = m _ { 1 } + ( m _ { 0 } - m _ { 1 } ) y _ { 1 } ^ { 2 } , \qquad y \cdot \mathcal { T } \vec { e } _ { 1 } = m _ { 0 } y _ { 1 } ,
$$

which yields the stated formulas for $G$ and $Z .$ .

## D.3 Proof of Theorem C.7

As in the convention of this paper, we write $y = x _ { L }$ . By Corollary D.7, there exists some $\ell \in$ $\{ 2 , \ldots , d \}$ such that

$$
y _ { j } ( t ) \to 0 \qquad { \mathrm { f o r ~ a l l ~ } } j \neq 1 , \ell .
$$

Since $y ( t )$ remains in the compact set $\mathbb { S } ^ { d - 1 }$ , we may extract a subsequence $t _ { n } \to \infty$ such that $y ( t _ { n } ) \rightarrow y _ { 1 }$ ⋆ for some limit point $y _ { \star }$ . We now show that every such limit point must be an equilibrium.

From the above property, the only possibly nonzero components of $y _ { \star }$ are the first and the $\ell \mathrm { - t h }$ . Thus $y _ { \star }$ must be of the form

$$
( \alpha _ { 1 } , 0 , \ldots , 0 , \alpha _ { \ell } , 0 , \ldots , 0 ) , \qquad \alpha _ { 1 } ^ { 2 } + \alpha _ { \ell } ^ { 2 } = 1 .
$$

Moreover, since

$$
y _ { \ell } ^ { 2 } ( t ) = 1 - y _ { 1 } ( t ) ^ { 2 } - \sum _ { j \neq 1 , \ell } y _ { j } ( t ) ^ { 2 } \geq \delta - \sum _ { j \neq 1 , \ell } y _ { j } ( t ) ^ { 2 } ,
$$

and $y _ { j } ( t ) \rightarrow 0$ , we may increase $T _ { \delta }$ so that

$$
y _ { \ell } ^ { 2 } ( t ) \geq \textstyle \frac { 1 } { 4 } \: \delta \qquad \forall t \geq T _ { \delta } .
$$

Hence $y _ { \ell } ( t )$ eventually lies entirely in one of the intervals $\textstyle ( - \infty , - { \frac { 1 } { 2 } } { \sqrt { \delta } } ) \operatorname { o r } \left( { \frac { 1 } { 2 } } { \sqrt { \delta } } , \infty \right)$ . Without loss of generality, assume $y _ { \ell } ( t ) > 0$ for large t. Then we may write

$$
y _ { \ell } ( t ) = \sqrt { 1 - y _ { 1 } ( t ) ^ { 2 } - \sum _ { j \neq 1 , \ell } y _ { j } ( t ) ^ { 2 } } = \sqrt { 1 - y _ { 1 } ( t ) ^ { 2 } } + y _ { \ell , R } ( t ) ,
$$

where

$$
y _ { \ell , R } ( t ) = \big ( 1 - y _ { 1 } ( t ) ^ { 2 } - \sum _ { j \neq 1 , \ell } y _ { j } ( t ) ^ { 2 } \big ) ^ { 1 / 2 } - \sqrt { \: 1 - y _ { 1 } ( t ) ^ { 2 } \: } .
$$

Clearly $y _ { \ell , R } ( t ) \to 0$

Using Theorem D.10 and the fact that $y _ { j } ( t ) \rightarrow 0$ for all $j \neq 1 , \ell ,$ the equation for $y _ { 1 }$ may be written as

$$
\partial _ { t } y _ { 1 } = P \big ( y _ { 1 } , \sqrt { 1 - y _ { 1 } ^ { 2 } } \big ) + \widetilde { U } ( t ) ,
$$

where $\widetilde { U } ( t ) \rightarrow 0$ as $t \to \infty$ , and $P$ is a complex-analytic function in both variables. Using Lemma G.2 and the fact that $y _ { 1 } ( t _ { n } ) \to \alpha _ { 1 }$ , we obtain

$$
P ( \alpha _ { 1 } , \alpha _ { \ell } ) = 0 ,
$$

so $y _ { \star }$ is an equilibrium point.

Since $\alpha _ { 1 } ^ { 2 } + \alpha _ { \ell } ^ { 2 } = 1$ , we may write

$$
\alpha _ { 1 } = \operatorname { c o s } \theta , \qquad \alpha _ { \ell } = \operatorname { s i n } \theta .
$$

Then $P(\cos \theta,\sin \theta) = 0$ . Because $P$ is complex analytic in both variables, the zeros of this equation are isolated. Hence the set of limit points $y _ { \star }$ is isolated. Finally, Lemma G.6 implies that $y ( t ) \rightarrow y _ { \star }$ as $t \to \infty$ . This completes the proof.

## E Instability within the Flow Mechanisms

The evolution of tokens under a time-dependent $V ( t )$ can be intuitively visualized as the motion of a small ball on a hill whose summit itself moves with time, producing much richer mechanism compared to the static case. To illustrate the idea, let’s look at the toy model equation $x(t) \in (-1,1)$ solving the simple ODE

$$
x ^ { \prime } ( t ) = ( 1 - x ^ { 2 } ) ( x - r ( t ) )
$$

We see that if $r ( t ) = r _ { 0 } \in ( - 1 , 1 )$ is a constant, then no matter where $x(0) \;  in  \; (-1,1)$ , we will have $x ( t ) \rightarrow \pm 1$ , except at the equilibrium $x = r _ { 0 }$ . We see that $r ( t )$ acts like an unstable equilibrium. The physical analogy is as follows:

• **Rapidly moving hilltop.** If the hilltop $x = r ( t )$ moves quickly from left −1 to right 1, the ball (initial position $x ( 0 ) )$ cannot roll off either side; so x(t) remains trapped near an intermediate orientation, forming an interior cluster.

• **Fixed hill.** If the hill $r ( t ) = r _ { 0 }$ is fixed, the ball eventually rolls down one side ±1.

This “moving-hill” analogy thus captures the physical mechanism behind the emergence of metastable or oscillatory interior clusters on the sphere.

**A toy model.** To be more precise, we now assume simple scenarios first. First we assume $Q ^ { \top } K =$ $I _ { d }$ for simplicity. To make things even more simple, we assume $x _ { 1 } ( t ) \equiv \vec { e } _ { 1 }$ . We have

$$
x _ { 2 } ( t ) = x ( t ) \vec { e } _ { 1 } + y ( t ) \vec { e } _ { 2 } ,
$$

so that $( x ( t ) , y ( t ) )$ solves

$$
\partial _ { t } x _ { 2 } = a \operatorname { \mathbf { P } } _ { x _ { 2 } } ( V x _ { 2 } ) + b \lambda _ { 1 } \operatorname { \mathbf { P } } _ { x _ { 2 } } ( \vec { e } _ { 1 } ) ,
$$

As in the proof of Theorem C.9, the x–equation reduces to

$$
x ^ { \prime } ( t ) = \frac { ( 1 - x ^ { 2 } ) } { e ^ { \beta } + e ^ { \beta x } } \left\{ e ^ { \beta } ( \lambda _ { 1 } ( t ) - \lambda _ { 2 } ( t ) ) x + \lambda _ { 1 } ( t ) e ^ { \beta x } \right\} .\tag{37}
$$

We specify

$$
\lambda _ { 1 } ( t ) = 1
$$

for all $t \geq 0$ . Let

$$
g ( t , x ) = e ^ { \beta } ( 1 - \lambda _ { 2 } ( t ) ) x + e ^ { \beta x } , \quad h ( x ) = \frac { 1 } { e ^ { \beta } + e ^ { \beta x } } .
$$

We are left to study

$$
x ^ { \prime } ( t ) = ( 1 - x ^ { 2 } ) h ( x ) g ( t , x )
$$

with $\lambda _ { 2 } ( t ) \in ( 0 , 1 )$ . We note that $g ( t , 1 ) = e ^ { \beta } ( 1 - \lambda _ { 2 } ) + e ^ { \beta } > 0$ and $g ( t , - 1 ) = e ^ { - \beta } - e ^ { \beta } ( 1 - \lambda _ { 2 } )$ Hence, as long as

$$
1 - \lambda _ { 2 } ( t ) > e ^ { - 2 \beta }
$$

for all $t \geq 0$ , we will have $g(t,-1)<0$ . This garantee that there exists $r(t) \in (-1,1)$ such that

$$
g ( t , r ( t ) ) = 0 \quad \forall t \geq 0
$$

At the same time, since

$$
\partial _ { x } g ( t , x ) = e ^ { \beta } ( 1 - \lambda _ { 2 } ) + \beta e ^ { \beta x } \geq e ^ { - \beta } > 0 ,
$$

the map $t \rightarrow r ( t )$ is well-defined. We can also see that from $g ( t , r ) = 0$ , we have $r ( t ) \in ( - 1 , 0 )$ Moreover, we note that from r(t), we can recover $\lambda _ { 2 } ( t )$ as follows

$$
| r ( t ) | e ^ { \beta | r ( t ) | } = \frac { e ^ { - \beta } } { 1 - \lambda _ { 2 } ( t ) }
$$

If $\lambda _ { 2 } ( t ) \to \lambda _ { 2 , \infty } \in ( 0 , 1 )$ , we see that

$$
r ( t ) \to r _ { \infty } \in ( - 1 , 0 )
$$

where $r _ { \infty }$ solves

$$
\left| r _ { \infty } \right| e ^ { \beta \left| r _ { \infty } \right| } = \frac { e ^ { - \beta } } { 1 - \lambda _ { 2 , \infty } } .
$$

This observation motivates our main Theorem E.1, which is formulated precisely to handle models of the form (37) that arise naturally from token dynamics.

**Theorem E.1.** Let $x : [ 0 , \infty ) \rightarrow ( - 1 , 1 )$ be a solution of the differential equation

$$
x ^ { \prime } ( t ) = ( 1 - x ( t ) ^ { 2 } ) \mathop { h } ( x ( t ) ) \mathop { g } ( t , x ( t ) ) + w ( t , x ( t ) ) .
$$

Assume the following:

• The perturbation $w ( t , x )$ satisfies

$$
\operatorname* { s u p } _ { x \in [ a , b ] } | w ( t , x ) | \longrightarrow 0 \quad \mathit { a s } \; t \to \infty ,\tag{38}
$$

for any $a,b \in (-1,1)$ , and

$$
| w ( t , x _ { 1 } ) - w ( t , x _ { 2 } ) | \leq W ( t ) \left| x _ { 1 } - x _ { 2 } \right| ,
$$

where $W ( t ) \to 0$ as $t \to \infty$

• There exists a constant $c _ { 0 } > 0$ such that

$$
h ( x ) \geq c _ { 0 } , \qquad \operatorname* { i n f } _ { t \geq 0 } \partial _ { x } g ( t , x ) \geq c _ { 0 } ,
$$

for all $x \in \mathbb { R }$

• The function $z \mapsto h ( z ) ^ { - 1 }$ is entire.

• For each $t \geq 0 ,$ there exists a root $r(t) \in (-1,1)$ of

$$
g ( t , r ( t ) ) = 0 ,
$$

satisfying

$$
r ( t ) \in [ \alpha , \beta ] \quad \mathit { f o r \quad a l l } \quad t \geq 0 , \qquad \operatorname* { l i m } _ { t \to \infty } r ^ { \prime } ( t ) = 0 ,
$$

for some α, $, \beta \in ( - 1 , 1 )$

Then there exists at most one trajectory $x _ { \star } ( t ) \in ( - 1 , 1 )$ that does not have $\pm 1$ as a limit point as $t \to \infty .$ . Moreover, if the condition (38) is replaced by

$$
\sup_{x \in [-1,1]} |w(t,x)| \to 0 \quad \mathit{as} \quad t \to \infty\tag{39}
$$

then for any initial condition $x ( 0 ) \neq x _ { \star } ( 0 )$ , the corresponding solution satisfies

$$
\lim_{t \to \infty} x(t) \in \{-1, 1\}.
$$

**Remark E.2.** Theorem E.1 provides a general dynamical principle for one-dimensional token flows of the form (37). Such equations arise naturally after projecting the high-dimensional token dynamics onto the dominant direction, where the remaining degrees of freedom contribute through a slowly varying “effective $\mathrm { r o o t  } \; r ( t )$ . Informally, Theorem $\bar { \mathrm { E . 1 } }$ states that once all the remaining (non-dominant) directions of the token dynamics are controlled inside a bounded interval with only mild fluctuations, the evolution along the dominant direction becomes essentially one-dimensional and highly rigid. Under these mild conditions, the reduced flow collapses almost completely into one of the two extremal states $\{ - 1 , 1 \}$ : there is at most one exceptional trajectory that does not converge to an endpoint, while every other initialization converges decisively to either $+ 1 \; \mathrm { o r } \; \mathrm { - 1 }$

Proof. $\operatorname { I f } x ( t )$ does not admit ±1 as a limit point as $t \to \infty$ , then there exists $a , b \in ( - 1 , 1 )$ and $T > 0$ such that $x(t) \in [a,b]$ for all $t \geq T$

We will show that there cannot be two distinct flows $x _ { 1 } , x _ { 2 }$ satisfying the above property. We define $u ( t ) = \Phi ( x ( t ) )$ , where

$$
\Phi ( x ) = \int _ { 0 } ^ { x } { \frac { 1 } { ( 1 - w ^ { 2 } ) h ( w ) } }   d w .
$$

The function $\Phi : ( - 1 , 1 ) \rightarrow$ R has the following properties:

$·  $\Phi ^ { \prime } ( x ) = { \frac { 1 } { ( 1 - x ^ { 2 } ) h ( x ) } } \; { \mathrm { f o r \; a l l } } \; x \in ( - 1 , 1 ) .$$

• $\Phi$ is an increasing bijection from $( - 1 , 1 )$ to $\mathbb { R } ,$ with $\Phi ( x )   \to   - \infty \mathrm { ~ a s ~ } x   \to   ( - 1 ) ^ { + }$ and $\Phi ( x ) \to \infty \; { \mathrm { a s } } \; x \stackrel { \cdot } { \to } 1 ^ { - } ,   { \mathrm { a n d } } \; \Phi ^ { \prime } ( x ) \stackrel { \cdot } { > } 0 .$

Now for $u = \Phi ( x )$ , we can write

$$
x = f ( u ) , \quad f = \Phi ^ { - 1 } , \quad f : \mathbb { R } \to ( - 1 , 1 ) .
$$

The equation for u reads

$$
u ^ { \prime } ( t ) = g ( t , f ( u ) ) + \frac { w ( t , f ( u ) ) } { ( 1 - x ^ { 2 } ) h ( x ) } .
$$

Now assume that there are two distinct flows $x _ { 1 } ( t ) , x _ { 2 } ( t )$ such that

$$
x _ { 1 } ( t ) , x _ { 2 } ( t ) \in [ a , b ] \quad \forall t \geq T .
$$

Define $u _ { 1 } = \Phi ( x _ { 1 } ) , u _ { 2 } = \Phi ( x _ { 2 } )$ , and

$$
H ( x ) = \frac { 1 } { ( 1 - x ^ { 2 } ) h ( x ) } .
$$

We see that there exists $C _ { a , b } > 0$ such that

$$
0 < H ( x ) \leq C _ { a , b } \quad \forall x \in [ a , b ] .
$$

We have

$$
\begin{aligned} { \frac { d } { d t } [ u _ { 1 } ( t ) - u _ { 2 } ( t ) ] } & { { } = g ( t , f ( u _ { 1 } ) ) - g ( t , f ( u _ { 2 } ) ) + w ( t , x _ { 1 } ) \{ H ( x _ { 1 } ) - H ( x _ { 2 } ) \} + H ( x _ { 2 } ) ( w ( t , x _ { 1 } ) - w ( t , x _ { 2 } ) ) } \\ { } & { { } = \partial _ { x } g ( t , f ( \xi _ { u } ) ) [ f ( u _ { 1 } ) - f ( u _ { 2 } ) ] + w ( t , x _ { 1 } ) \{ H ( x _ { 1 } ) - H ( x _ { 2 } ) \} + H ( x _ { 2 } ) ( w ( t , x _ { 1 } ) - w ( t , x _ { 2 } ) ) } \\ { } & { { } = \partial _ { x } g ( t , f ( \xi _ { u } ) ) f ^ { \prime } ( \xi _ { u } ) ( u _ { 1 } - u _ { 2 } ) + w ( t , x _ { 1 } ) \{ H ( x _ { 1 } ) - H ( x _ { 2 } ) \} + H ( x _ { 2 } ) ( w ( t , x _ { 1 } ) - w ( t , x _ { 2 } ) ) , } \\ \end{aligned}
$$

for some $\xi _ { u } , \bar { \xi } _ { u } \in ( u _ { 1 } ( t ) , u _ { 2 } ( t ) )$ . Now since $f = \Phi ^ { - 1 }$ , we have

$$
f ^ { \prime } ( u ) = \frac { 1 } { \Phi ^ { \prime } ( f ( u ) ) } = [ 1 - f ( u ) ^ { 2 } ] h ( f ( u ) ) .
$$

Hence we get

$$
\begin{aligned} { \frac { d } { d t } [ u _ { 1 } ( t ) - u _ { 2 } ( t ) ] } & { { } = \partial _ { x } g ( t , f ( \xi _ { u } ) ) [ 1 - f ( \bar { \xi } _ { u } ) ^ { 2 } ] h ( f ( \bar { \xi } _ { u } ) ) [ u _ { 1 } ( t ) - u _ { 2 } ( t ) ] } \\ { } & { { } \quad + w ( t , x _ { 1 } ) \{ H ( x _ { 1 } ) - H ( x _ { 2 } ) \} + H ( x _ { 2 } ) ( w ( t , x _ { 1 } ) - w ( t , x _ { 2 } ) ) . } \\ \end{aligned}
$$

Letting $\xi _ { x } ( t ) = f ( \xi _ { u } )$ and $\bar { \xi } _ { x } = f ( \bar { \xi } _ { u } )$ , we have $\xi _ { x } , \bar { \xi } _ { x } \in ( x _ { 1 } ( t ) , x _ { 2 } ( t ) )$ , and

$$
\begin{aligned} { \frac { d } { d t } [ u _ { 1 } ( t ) - u _ { 2 } ( t ) ] } & { { } = \partial _ { x } g ( t , \xi _ { x } ) [ 1 - \bar { \xi } _ { x } ^ { 2 } ] h ( \bar { \xi } _ { x } ) [ u _ { 1 } ( t ) - u _ { 2 } ( t ) ] } \\ { } & { { } + w ( t , x _ { 1 } ) \{ H ( x _ { 1 } ) - H ( x _ { 2 } ) \} + H ( x _ { 2 } ) ( w ( t , x _ { 1 } ) - w ( t , x _ { 2 } ) ) . } \\ \end{aligned}
$$

Since $x _ { 1 } ( t ) , x _ { 2 } ( t ) \in [ a , b ]$ for $t \geq T$ , there exists $c _ { 0 } > 0$ such that

$$
\left\{ \begin{aligned} { } & { { } 1 - \bar { \xi } _ { x } ( t ) ^ { 2 } \geq c _ { 0 } , } \\ { } & { { } | H ( x _ { 1 } ) - H ( x _ { 2 } ) | \leq c _ { 0 } | u _ { 1 } - u _ { 2 } | } \\ \end{aligned} \right.
$$

We define

$$
z ( t ) = ( u _ { 1 } ( t ) - u _ { 2 } ( t ) ) ^ { 2 } .
$$

Then, for T large and $t \geq T$ , we get

$$
z ^ { \prime } ( t ) \geq \left( c _ { 0 } - | w ( t ) | - \operatorname* { s u p } _ { x _ { 2 } \in [ a , b ] } | H ( x _ { 2 } ) | W ( t ) \right) z ( t ) \geq 0 . 1 c _ { 0 } z ( t ) ,
$$

for some constant $c _ { 0 }$ . Since $u _ { 1 } , u _ { 2 }$ are bounded for $t \geq T$ , this is a contradiction. This implies that there is at most one solution $x _ { \star }$ that does not have ±1 as a limit point. This completes the proof. Now we show that under assumption (39), if ±1 is a limit point of $\{ x ( t ) \} _ { t > 0 }$ , then $x ( t ) \rightarrow \pm 1$ as $t \to \infty .$ It suffices to consider the case where +1 is a limit point, as the case −1 is treated analogously.

Assume therefore that there exists a sequence $t _ { n } \to \infty$ such that $x ( t _ { n } ) \to 1$ . We claim that $x ( t ) \rightarrow 1$ as $t \to \infty$ . By compactness, passing to a subsequence if necessary, we may assume

$$
r ( t _ { n } ) \to r _ { \infty } \in [ \alpha , \beta ] \subset ( - 1 , 1 ) .
$$

Fix $\varepsilon \in ( 0 , 1 - \beta )$ and define

$$
y ( t ) : = x ( t ) - r ( t ) - \varepsilon .
$$

Since $x ( t _ { n } ) \to 1$ and $r ( t _ { n } ) \to r _ { \infty } ,$ we have

$$
\lim_{n \to \infty} y(t_n) = 1 - r_{\infty} - \varepsilon \geq 1 - \beta - \varepsilon > 0.
$$

Hence there exists $n _ { \varepsilon }$ such that

$$
y ( t _ { n } ) > 0 \quad \operatorname { f o r \: a l l } n \geq n _ { \varepsilon } .
$$

Using (39) and $r ^ { \prime } ( t ) \to 0 \; { \mathrm { a s } } \; t \to \infty$ , we may increase $n _ { \varepsilon }$ so that

$$
\operatorname* { s u p } _ { x \in [ - 1 , 1 ] } | w ( t , x ) | + | r ^ { \prime } ( t ) | \leq 0 . 8   c _ { 0 } ^ { 2 }   \varepsilon \operatorname* { i n f } _ { r \in [ \alpha , \beta ] } \bigl ( 1 - ( r + \varepsilon ) ^ { 2 } \bigr ) , \quad \forall   t \geq t _ { n _ { \varepsilon } } .\tag{40}
$$

We now show that

$$
y ^ { \prime } ( T ) > 0 \quad \operatorname { f o r \: a l l } T \geq t _ { n _ { \varepsilon } } \operatorname { s u c h \: t h a t } y ( T ) = 0 .
$$

Indeed, i $\operatorname { \mathsf { [ } } y ( T ) = 0 ,$ , then $x ( T ) = r ( T ) + \varepsilon ,$ and thus

$$
\begin{aligned} { y ^ { \prime } ( T ) } & { { } = ( 1 - x ^ { 2 } ) h ( x ) g ( T , x ) + w ( T , x ( T ) ) - r ^ { \prime } ( T ) } \\ { } & { { } = \left[ 1 - \left( r ( T ) + \varepsilon \right) ^ { 2 } \right] h ( x ( T ) ) \thinspace g ( T , r ( T ) + \varepsilon ) + w ( T , x ( T ) ) - r ^ { \prime } ( T ) } \\ { } & { { } \geq c _ { 0 } \left[ 1 - \left( r ( T ) + \varepsilon \right) ^ { 2 } \right] g ( T , r ( T ) + \varepsilon ) - | w ( T , x ( T ) ) | - | r ^ { \prime } ( T ) | . } \\ \end{aligned}
$$

Using $g ( T , r ( T ) ) = 0$ and the mean value theorem, we obtain

$$
g ( T , r ( T ) + \varepsilon ) = \partial _ { x } g ( T , \xi )   \varepsilon \geq c _ { 0 } \varepsilon ,
$$

for some $\xi \in \left( r ( T ) , r ( T ) + \varepsilon \right)$ . Therefore,

$$
\begin{aligned} { y ^ { \prime } ( T ) } & { { } \geq c _ { 0 } ^ { 2 } \varepsilon \left[ 1 - ( r ( T ) + \varepsilon ) ^ { 2 } \right] - \operatorname* { s u p } _ { x \in [ - 1 , 1 ] } | w ( T , x ) | - | r ^ { \prime } ( T ) | } \\ { } & { { } \geq c _ { 0 } ^ { 2 } \varepsilon \operatorname* { i n f } _ { r \in [ \alpha , \beta ] } \bigl ( 1 - ( r + \varepsilon ) ^ { 2 } \bigr ) - \operatorname* { s u p } _ { x \in [ - 1 , 1 ] } | w ( T ) | - | r ^ { \prime } ( T ) | . } \\ \end{aligned}
$$

By (40), we conclude that $y ^ { \prime } ( T ) > 0$

By Lemma G.1, it follows that

$$
y ( t ) > 0 \quad \mathrm { f o r \; a l l } \; t \geq t _ { n _ { \varepsilon } } ,
$$

which implies

$$
x ( t ) - r ( t ) > \varepsilon \quad \mathrm { f o r \: a l l } \; t \geq t _ { n _ { \varepsilon } } .\tag{41}
$$

Next, we write

$$
\begin{aligned} { x ^ { \prime } ( t ) } & { { } = ( 1 - x ^ { 2 } ) h ( x ) g ( t , x ) + w ( t ) } \\ { } & { { } = ( 1 - x ^ { 2 } ) h ( x ) \big [ g ( t , r ( t ) ) + \partial _ { x } g ( t , \xi ) ( x - r ( t ) ) \big ] + w ( t ) } \\ { } & { { } = ( 1 - x ^ { 2 } ) h ( x ) \mathop { } \mathopen { } \mathclose \bgroup \left( { { x , \xi } } \right) \mathopen { } \mathclose \bgroup \left( { { x - r ( t ) } } \right) + w ( t ) , } \\ \end{aligned}
$$

for some $\xi ( t ) \in ( r ( t ) , x ( t ) )$ . Combining this with (41), we obtain for all $t \geq t _ { n _ { \varepsilon } }$

$$
x ^ { \prime } ( t ) \geq c _ { 0 } ^ { 2 } \varepsilon \left( 1 - x ^ { 2 } \right) - \operatorname* { s u p } _ { x \in [ - 1 , 1 ] } | w ( t , x ) | .
$$

Consequently,

$$
\begin{aligned} { \frac { d } { d t } ( 1 - x ) } & { { } = - x ^ { \prime } ( t ) } \\ { } & { { } \leq - c _ { 0 } ^ { 2 } \varepsilon \left( 1 + x \right) ( 1 - x ) + \operatorname* { s u p } _ { x \in [ - 1 , 1 ] } | w ( t , x ) | } \\ { } & { { } \leq - c _ { 0 } ^ { 2 } \varepsilon \left( 1 + r ( t ) + \varepsilon \right) ( 1 - x ) + \operatorname* { s u p } _ { x \in [ - 1 , 1 ] } | w ( t , x ) | } \\ { } & { { } \leq - c _ { 0 } ^ { 2 } \varepsilon \left( 1 + \alpha + \varepsilon \right) ( 1 - x ) + \operatorname* { s u p } _ { x \in [ - 1 , 1 ] } | w ( t , x ) | . } \\ \end{aligned}
$$

By Lemma G.3, this yields $x ( t ) \to 1 \; { \mathrm { a s } } \; t \to \infty$

In the next proposition, we show that our theorem is sharp and cannot be strengthened to assert that all flows converge to $\pm \vec { e } _ { 1 }$ . We provide an explicit example in the simplified setting $L = d = 2$ with the first token equal to $\vec { e } _ { 1 }$ , and exhibit a trajectory $x _ { \star }$ whose limit is neither $\pm \vec { e } _ { 1 }$ nor −⃗e<sub>1</sub>.

**Proposition E.3.** Take $\alpha \in ( - 1 , 0 )$ . Then there exists an ODE of the form (37) with suitable $\beta ,$ with $\lambda _ { 1 } ( \bar { t } ) \equiv 1 > \lambda _ { 2 } ( t )$ and $\lambda _ { 2 } ( t ) \to \vec { \lambda _ { 2 , \infty } } \in ( 0 , 1 )$ at an exponential rate, such that $x ( 0 ) = \alpha$ and

$$
\operatorname* { l i m } _ { t \to \infty } x ( t ) = \alpha .
$$

In particular, the corresponding trajectory $x ( t )$ converges to the interior point α $\notin \{ - 1 , 1 \}$

Proof. We take $\lambda _ { 1 } ( t ) = 1$ . Fix a small $\varepsilon _ { 0 } \in ( 0 , 1 )$ and set

$$
x ( t ) = \alpha + \varepsilon _ { 0 } e ^ { - t } \sin t .
$$

Then $x ( t ) \to \alpha \; { \mathrm { a s } } \; t \to \infty$ , and for all $t \geq 0$

$$
x ( t ) \in [ \alpha - \varepsilon _ { 0 } , \alpha + \varepsilon _ { 0 } ] \subset ( - 1 , 0 ) .
$$

Next we determine $\lambda _ { 2 } ( t )$ . From the equation

$$
x ^ { \prime } ( t ) = h ( x ) \big [ e ^ { \beta } ( 1 - \lambda _ { 2 } ( t ) ) x + e ^ { \beta x } \big ] , \qquad h ( x ) = \frac { 1 - x ^ { 2 } } { e ^ { \beta } + e ^ { \beta x } } ,\tag{42}
$$

we obtain

$$
e ^ { \beta } ( 1 - \lambda _ { 2 } ) x + e ^ { \beta x } = \cfrac { e ^ { \beta } + e ^ { \beta x } } { 1 - x ^ { 2 } } x ^ { \prime } ( t ) .
$$

Solving for $\lambda _ { 2 }$ gives

$$
\lambda _ { 2 } = 1 + \frac { e ^ { \beta ( x - 1 ) } } { x } - \frac { \left( 1 + e ^ { \beta ( x - 1 ) } \right) x ^ { \prime } } { x ( 1 - x ^ { 2 } ) } .
$$

Substituting the explicit form of $x ( t )$ yields

$$
\lambda _ { 2 } ( t ) = 1 + \frac { e ^ { \beta ( \alpha + \varepsilon _ { 0 } e ^ { - t } \operatorname { s i n } t - 1 ) } } { \alpha + \varepsilon _ { 0 } e ^ { - t } \operatorname { s i n } t } - \frac { \left( 1 + e ^ { \beta ( \alpha + \varepsilon _ { 0 } e ^ { - t } \operatorname { s i n } t - 1 ) } \right) \varepsilon _ { 0 } e ^ { - t } ( \operatorname { c o s } t - \operatorname { s i n } t ) } { ( \alpha + \varepsilon _ { 0 } e ^ { - t } \operatorname { s i n } t ) \left( 1 - ( \alpha + \varepsilon _ { 0 } e ^ { - t } \operatorname { s i n } t ) ^ { 2 } \right) } .
$$

As $t \to \infty$ , we have $x ( t ) \rightarrow \alpha$ and $x ^ { \prime } ( t ) \rightarrow 0$ , hence

$$
\lambda _ { 2 } ( t ) \to \lambda _ { 2 , \infty } = 1 + \frac { e ^ { \beta ( \alpha - 1 ) } } { \alpha } \in ( 0 , 1 ) ,\tag{43}
$$

provided that $\alpha \in ( - 1 , 0 )$ and

$$
\beta > \frac { \ln ( - \alpha ) } { \alpha - 1 } .
$$

This completes the proof.

**Remark E.4.** We have taken the first token to be $\vec { e } _ { 1 }$ , and here $\alpha = x _ { 2 } ( 0 ) \cdot \vec { e } _ { 1 } < 0$ . Thus the initial position of the second token lies on the opposite hemisphere from $\vec { e } _ { 1 }$ (see Table 1).

**Remark E.5.** By Theorem E.1, the solution of (42) with $\lambda _ { 2 } ( t )$ given by (43) converges to $\pm 1$ for every initial condition $x ( 0 ) \neq \alpha$ . The function $\lambda _ { 2 } ( t )$ itself satisfies the asymptotic behavior

$$
\begin{array} { l } { \lambda _ { 2 } ( t ) = \lambda _ { 2 , \infty } + O ( e ^ { - t } \operatorname { c o s } t ) + O ( e ^ { - t } \operatorname { s i n } t ) , } \\ \end{array}
$$

so $\lambda _ { 2 } ( t )$ approaches its limit exponentially with a decaying oscillation.

## F Time-dependent $Q ( t ) , V ( t ) , K ( t )$

In this section, we give the proof of Theorem C.1. If $y ( t _ { n } ) \rightarrow \pm \vec { e } _ { 1 }$ for some sequence $t _ { n } \to \infty$ , then the theorem follows immediately. If this does not occur, then there exist $\delta _ { 0 } > 0$ and $T > 0$ such that

$$
\begin{aligned} { 1 - y _ { 1 } ( t ) ^ { 2 } \geq \delta _ { 0 } \qquad \forall \: t \geq T . } \\ \end{aligned}
$$

By Theorem D.10 and Proposition D.9, the dynamics for $y _ { 1 } = y \cdot \vec { e } _ { 1 }$ reduce to

$$
\partial _ { t } y _ { 1 } = ( 1 - y _ { 1 } ^ { 2 } ) \thinspace F ( t , y _ { 1 } ) + U ( t , y _ { 1 } ) ,
$$

where $U ( t ) \to 0 \; { \mathrm { a s } } \; t \to \infty$ , and $F ( t , y _ { 1 } )$ is defined in (36):

$$
\begin{cases} { F ( t , y _ { 1 } ) = \displaystyle \frac { G ( t , y _ { 1 } ) } { Z ( t , y _ { 1 } ) } , } \\ { G ( t , y _ { 1 } ) = e ^ { \beta ( m _ { 1 } ( t ) + ( m _ { 0 } ( t ) - m _ { 1 } ( t ) ) y _ { 1 } ^ { 2 } ) } ( \lambda _ { 1 } - \lambda _ { k } ) \: y _ { 1 } + \lambda _ { 1 } \left[ N _ { 1 } e ^ { \beta m _ { 0 } ( t ) y _ { 1 } } - N _ { 2 } e ^ { - \beta m _ { 0 } ( t ) y _ { 1 } } \right] , } \\ { Z ( t , y _ { 1 } ) = e ^ { \beta ( m _ { 1 } ( t ) + ( m _ { 0 } ( t ) - m _ { 1 } ( t ) ) y _ { 1 } ^ { 2 } ) } + N _ { 1 } e ^ { \beta m _ { 0 } ( t ) y _ { 1 } } + N _ { 2 } e ^ { - \beta m _ { 0 } ( t ) y _ { 1 } } } \\ { U ( t , y _ { 1 } ) = g _ { 1 } ( t ) + a ( t , y _ { 1 } ) y _ { 1 } \sum _ { j \neq 1 , \ell } ( \lambda _ { \ell } - \lambda _ { j } ) y _ { j } ^ { 2 } } \\ \end{cases}
$$

By a direct calculation, we have

$$
\partial _ { y _ { 1 } } G ( t , y _ { 1 } ) = e ^ { \beta y \cdot \mathcal { T } y } ( \lambda _ { 1 } - \lambda _ { k } ) \Big [ 1 + 2 \beta ( m _ { 0 } - m _ { 1 } ) y _ { 1 } ^ { 2 } \Big ] + \beta m _ { 0 } \Big [ \lambda _ { 1 } N _ { 1 } e ^ { \beta m _ { 0 } y _ { 1 } } + \lambda _ { 1 } N _ { 2 } e ^ { - \beta m _ { 0 } y _ { 1 } } \Big ] ,
$$

First, we will show that

$$
G ^ { \prime } ( y _ { 1 } ) \geq \lambda _ { 1 } \beta m _ { 0 } L + ( \lambda _ { 1 } - \lambda _ { k } ) \operatorname* { m i n } \Bigl \{ 1 , \thinspace 1 - 2 \beta ( m _ { 1 } - m _ { 0 } ) \Bigr \} .\tag{44}
$$

If $m _ { 0 } \geq m _ { 1 }$ , then clearly

$$
G ^ { \prime } ( y _ { 1 } ) \geq \lambda _ { 1 } \beta m _ { 0 } L + \lambda _ { 1 } - \lambda _ { k } > 0 .
$$

If $m _ { 0 } < m _ { 1 }$ , then

$$
1 + 2 \beta ( m _ { 0 } - m _ { 1 } ) y _ { 1 } ^ { 2 } = 1 - 2 \beta ( m _ { 1 } - m _ { 0 } ) y _ { 1 } ^ { 2 } \geq 1 - 2 \beta ( m _ { 1 } - m _ { 0 } ) ,
$$

completing the proof of (44). Fix any $t \geq 0 ,$ we see that the map $y _ { 1 } \mapsto G ( t , y _ { 1 } )$ is strictly increasing on R, thanks to (13) and the bound (44). Define the limiting function

$$
G _ { \infty } ( y _ { 1 } ) = \operatorname* { l i m } _ { t \to \infty } G ( t , y _ { 1 } ) .
$$

Our strategy is to apply Theorem E.1. We split the analysis into two cases:

$$
\begin{aligned} { \bullet \quad G _ { \infty } ( - 1 ) > 0 \quad \mathsf { o r } \quad G _ { \infty } ( 1 ) < 0 \quad ( \mathsf { m o n o t o n e \quad c a s e } ) , } \\ { \bullet \quad G _ { \infty } ( - 1 ) < 0 < G _ { \infty } ( 1 ) \quad ( \mathsf { s i g n } \text {-change } \mathsf { c a s e } ) . } \\ \end{aligned}
$$

**Case 1:** $G _ { \infty } ( - 1 )   >   0 \; \mathrm { { \bf o r } } \; G _ { \infty } ( 1 )   <   0 .$ . Assume first that $G _ { \infty } ( - 1 ) > 0$ (the case $G _ { \infty } ( 1 ) < 0$ is symmetric). For all sufficiently large t,

$$
G ( t , y _ { 1 } ) \geq G ( t , - 1 ) \geq 0 . 9 \thinspace G _ { \infty } ( - 1 ) > 0 .
$$

Thus, for $t \geq T$ with T large enough,

$$
y _ { 1 } ^ { \prime } ( t ) \geq ( 1 - y _ { 1 } ( t ) ^ { 2 } ) \mathop { 0 . 9 } G _ { \infty } ( - 1 ) - | U ( t ) | \geq 0 . 9 \mathop { \delta _ { 0 } } G _ { \infty } ( - 1 ) - | U ( t ) | .
$$

Since $U ( t ) \rightarrow 0$ , we eventually have $y _ { 1 } ^ { \prime } ( t ) > 0$ . Hence $y _ { 1 } ( t )$ is strictly increasing for large t, and as a bounded monotone function on $( - 1 , 1 )$ it must converge:

$$
y _ { 1 } ( t ) \to \alpha \in [ - 1 , 1 ] .
$$

Taking the limit in the equation yields

$$
( 1 - \alpha ^ { 2 } )   G _ { \infty } ( \alpha ) = 0 ,
$$

so α $\iota \in \{ - 1 , 1 \}$ . Thus $y _ { 1 } ( t ) \rightarrow \pm 1$ , completing Case 1.

**Case 2:** $G _ { \infty } ( - 1 ) < 0 < G _ { \infty } ( 1 )$ . In this regime, $G ( t , - 1 ) < 0 < G ( t , 1 )$ for all sufficiently large t. Fix $T > 0$ so that this holds for all $t \geq T$ . By strict monotonicity of $G ( t , \cdot )$ , for each $t \geq T$ there exists a unique $r(t) \in (-1,1)$ such that

$$
G ( t , r ( t ) ) = 0 .
$$

We show that $r ( t ) \to r _ { \infty }$ for some $r _ { \infty } \in ( - 1 , 1 )$ with $G _ { \infty } ( r _ { \infty } ) = 0$ , and that $r ^ { \prime } ( t ) \rightarrow 0$

<u>Step 1: Convergence of</u> $r ( t )$ <u>.</u> Let $t _ { n } \to \infty$ be arbitrary. Since $r ( t _ { n } )$ is bounded, extract a subsequence (not relabeled) such that $r ( t _ { n } ) \rightarrow \alpha$ . Passing to the limit in $G ( t _ { n } , r ( t _ { n } ) ) = 0$ yields

$$
G _ { \infty } ( \alpha ) = 0 .
$$

By strict monotonicity of $G _ { \infty }$ , the root is unique, hence $\alpha = r _ { \infty }$ . Therefore $r ( t ) \to r _ { \infty }$

Step 2: Decay of $r ^ { \prime } ( t )$ . Differentiating $G ( t , r ( t ) ) = 0$ gives

$$
\partial _ { t } G ( t , r ( t ) ) + \partial _ { y _ { 1 } } G ( t , r ( t ) )   r ^ { \prime } ( t ) = 0 ,
$$

so

$$
r ^ { \prime } ( t ) = - \frac { \partial _ { t } G ( t , r ( t ) ) } { \partial _ { y _ { 1 } } G ( t , r ( t ) ) } .
$$

From (44), $\partial _ { y _ { 1 } } G ( t , r ) \geq \lambda _ { 1 } \beta m _ { 0 } > 0$ . Thus

$$
| r ^ { \prime } ( t ) | \lesssim | \partial _ { t } G ( t , r ( t ) ) | \lesssim | \lambda _ { 1 } ^ { \prime } ( t ) | + | \lambda _ { k } ^ { \prime } ( t ) | \to 0 .
$$

<u>Step 3: Verification of the monotonicity condition in Theorem E.1.</u> We must show that

$$
\operatorname* { i n f } _ { t \geq 0 } \frac { \operatorname { d } } { \operatorname { d }  y _ { 1 } } \left[ \frac { Z _ { \infty } ( y _ { 1 } ) } { Z ( t , y _ { 1 } ) } \mathop { G ( t , y _ { 1 } ) } \right] > 0 .
$$

Compute

$$
\frac { \operatorname { d } } { \operatorname { d }  y _ { 1 } } \left( \frac { Z _ { \infty } } { Z } G \right) = \frac { \operatorname { d } } { \operatorname { d }  y _ { 1 } } \biggl ( \frac { Z _ { \infty } } { Z } \biggr ) \: G + \frac { Z _ { \infty } } { Z } \: \partial _ { y _ { 1 } } G \geq c _ { 0 } \biggl ( \partial _ { y _ { 1 } } G - G \left| \frac { \operatorname { d } } { \operatorname { d }  y _ { 1 } } \biggl ( \frac { Z _ { \infty } } { Z } \biggr ) \right| \biggr ) \: .
$$

Since $\partial _ { y _ { 1 } } G$ is uniformly bounded below, it suffices to show

$$
\frac { \operatorname { d } } { \operatorname { d }  { y _ { 1 } } } \bigg ( \frac { Z _ { \infty } } { Z } \bigg ) \to 0 \quad \mathsf { u n i f o r m l y \; f o r \; } y _ { 1 } \in [ - 1 , 1 ] .
$$

Indeed,

$$
\begin{aligned} { \left| \partial _ { y _ { 1 } } \bigg ( \frac { Z _ { \infty } } { Z } \bigg ) \right| } & { { } \lesssim \left| \partial _ { y _ { 1 } } Z _ { \infty } \right| | Z - Z _ { \infty } | + | Z _ { \infty } | \left| \partial _ { y _ { 1 } } ( Z - Z _ { \infty } ) \right| } \\ { } & { { } \lesssim | Z - Z _ { \infty } | + | \partial _ { y _ { 1 } } ( Z - Z _ { \infty } ) | } \\ { } & { { } \lesssim | m _ { 0 } ( t ) - m _ { 0 , \infty } | + | m _ { 1 } ( t ) - m _ { 1 , \infty } | . } \\ \end{aligned}
$$

Since $m _ { 0 } ( t ) \to m _ { 0 , \infty }$ and $m _ { 1 } ( t ) \to m _ { 1 , \infty }$ , this quantity tends to zero, completing the verification. The proof is complete.

## G Technical Lemmas

In this subsection we collect several technical lemmas that will be used throughout the paper. These results serve as analytic tools inspired by classical methods in mathematical analysis. Readers interested only in the high-level flow of the argument may safely skip this section on a first pass and return to it as needed.

**Lemma G.1.** Let $g   :   [ t _ { 0 } , \infty )   \to   \mathbb { R }$ be a differentiable function with a continuous derivative $g ^ { \prime } .$ Suppose $g ( t _ { 0 } ) > \delta$ for some $\begin{array} { r } { \dot { \delta } \in \mathbb { R } . \; I f g ^ { \prime } ( T ) > 0 , } \end{array}$ for every $T$ in the set

$$
\{ T \geq t _ { 0 } : \quad g ( T ) = \delta \}
$$

then

$$
g ( t ) > \delta \qquad \mathit { f o r \; a l l } \; t \geq t _ { 0 } .
$$

Proof. Suppose, for contradiction, that there exists $t > t _ { 0 }$ with $g ( t ) \leq \delta$ . Since $g ( t _ { 0 } ) > \delta$ , there exists a time $T > t _ { 0 }$ which is the smallest time such that $g ( T ) = \delta$ . We then have $\dot { g } ^ { \prime } ( T ) > 0$ . By continuity of $g ^ { \prime }$ , there exists $\varepsilon _ { 0 } > 0$ such that

$$
g ^ { \prime } ( t ) > 0 \qquad \mathrm { f o r \; a l l } \; t \in ( T - \varepsilon _ { 0 } , T + \varepsilon _ { 0 } ) .
$$

In particular, for $t \in ( T - \varepsilon _ { 0 } , T )$ we have $g ( t ) < g ( T ) = \delta .$ . By continuity of $g ,$ this implies there exists $T _ { 1 } \in ( t _ { 0 } , T )$ with $g ( T _ { 1 } ) = \delta$ , contradicting the minimality of T. Hence no such $\bar { T }$ can exist, and we conclude

$$
g ( t ) > \delta \qquad { \mathrm { f o r \; a l l } } \; t \geq t _ { 0 } .
$$

**Lemma G.2** (Limit-point principle for scalar residual dynamics). Let $c : [ 0 , \infty ) \to \mathbb { R } _ { + }$ be a smooth function satisfying the uniform bounds

$$
0 < c _ { \infty } \; \leq \; c ( t ) \; \leq \; C _ { \infty } < \infty \qquad \mathit { f o r \; a l l } \; t \geq 0 .
$$

Consider the scalar evolution

$$
x ^ { \prime } ( t ) = c ( t )   \mathcal { A } ( x ( t ) ) + u ( t ) ,\tag{45}
$$

where $u ( t ) \to 0$ as $t \to \infty$ and $\mathcal { A } : \mathbb { R } \rightarrow \mathbb { R }$ is continuous. Then any accumulation point $o f x ( t )$ must be a zero of the drift: $\mathit { i f }   x ( t _ { n } ) \rightarrow \alpha$ along some sequence $t _ { n } \to \infty ,$ we must have

$$
\mathcal { A } ( \alpha ) = 0 .
$$

Proof. Assume that $\mathcal { A } ( \alpha ) \neq 0$ , then we have $\mathcal { A } ( \alpha ) > 0 \: \mathbf { o r } \: \mathcal { A } ( \alpha ) < 0$

**Case 1:** $\mathcal { A } ( \alpha ) > 0$

Since A is continuous, we can find $\delta > 0$ such that $\mathcal { A } ( x ) > 0$ for all $x \in [ \alpha - 9 \delta , \alpha + 9 \delta ]$ . We will first show that there exists $T _ { \delta } > 0$ such that

$$
x ( t ) > \alpha - \delta \quad { \mathrm { f o r \; a l l } } \quad t \geq T _ { \delta } .\tag{46}
$$

To this end, we consider

$$
z ( t ) = x ( t ) - \alpha + \delta .
$$

Since $x ( t _ { n } ) \to \alpha \; { \mathrm { a s } } \; n \to \infty$ , we can find $n _ { 0 } > 0$ such that $z ( t _ { n } ) > 0$ for all $n \geq n _ { 0 }$ . Moreover, since $u ( t ) \to 0 \; { \mathrm { a s } } \; t \to \infty$ , we may further assume

$$
| u ( t ) | \leq 0 . 1 c _ { \infty } \mathcal { A } ( \alpha - \delta ) \quad \mathrm { f o r \; a l l } \quad t \geq t _ { n _ { 0 } } .\tag{47}
$$

Now as soon as $z ( T ) = 0$ for some $T \geq t _ { n _ { 0 } }$ , we have $x ( T ) = \alpha - \delta ,$ , and thus

$$
\begin{aligned} { z ^ { \prime } ( T ) } & { { } = x ^ { \prime } ( T ) = c ( T ) \mathcal { A } ( \alpha - \delta ) + u ( T ) } \\ { } & { { } \geq c _ { \infty } \mathcal { A } ( \alpha - \delta ) - 0 . 1 c _ { \infty } \mathcal { A } ( \alpha - \delta ) > 0 } \\ \end{aligned}
$$

thanks to (47). By Lemma G.1, we obtain (46). Next we show that for all $\delta > 0$ sufficiently small and for all $T > 0$ large, there exists $t = t ( \delta , T ) > 0$ such that $| x ( t ) - \alpha | < \delta$ and $| x ^ { \prime } ( t ) | < \delta$ . If this is true, then we can find a sequence $\tau _ { n } \to \infty$ such that $x ( \tau _ { n } ) \rightarrow$ α and $x ^ { \prime } ( \tau _ { n } ) \stackrel { \cdot } { \rightarrow } \stackrel { \cdot } { 0 }$ . Passing $\tau _ { n } \to \infty$ in (45), we have $\mathcal { A } ( \alpha ) = \bar { 0 }$ . To this end, we consider two cases:

**Subcase 1:** There exists $T   >   T _ { \delta }$ such that $x ( t )   \leq   \alpha + \delta$ for all $t \geq T$ . In this case, we have $t \in [ T , T + 2 ]$ such that $x ( T + 2 ) - x ( T ) = 2 \dot { x ^ { \prime } ( t ) }$ . Hence

$$
| x ^ { \prime } ( t ) | = \frac { | x ( T + 2 ) - x ( T ) | } { 2 } \leq \frac { ( \alpha + \delta ) - ( \alpha - \delta ) } { 2 } = \delta .
$$

**Subcase 2:** For all $T > T _ { \delta }$ , there exists $t > T$ such that $x ( t ) > \alpha + \delta$ . In this case, we can find $s _ { 1 } > T _ { \delta }$ such that

$$
x ( s _ { 1 } ) > \alpha + \delta .
$$

Since $x(t_n) \to \alpha \;  as  \; n \to \infty$ , we can find $t _ { n } > s _ { 1 }$ such that

$$
| x ( t _ { n } ) - \alpha | < \delta .
$$

Next we choose $s _ { 2 } > t _ { n }$ such that $x ( s _ { 2 } ) > \alpha + \delta .$ We have $t _ { 0 } \in [ s _ { 1 } , s _ { 2 } ]$ such that

$$
x ( t _ { 0 } ) = \operatorname* { m i n } _ { s \in [ s _ { 1 } , s _ { 2 } ] } x ( s ) .
$$

Since $t _ { n } \in ( s _ { 1 } , s _ { 2 } )$ and $x ( t _ { n } ) < \alpha + \delta < \operatorname* { m i n } \{ x ( s _ { 1 } ) , x ( s _ { 2 } ) \}$ , we see that $t _ { 0 } \in ( s _ { 1 } , s _ { 2 } )$ . This implies

$$
x ^ { \prime } ( t _ { 0 } ) = 0 ,
$$

which implies $| x ^ { \prime } ( t _ { 0 } ) | < \delta .$ At the same time, we have $x ( t _ { 0 } ) - \alpha \leq x ( t _ { n } ) - \alpha < \delta \mathrm { ~ a n d ~ } x ( t _ { 0 } ) > \alpha - \delta$ since $t _ { 0 } > T$ . The proof is complete.

**Case 2:** A(α) < 0.

Since A is continuous, we can find $\delta > 0$ such that $\mathcal { A } ( x ) < 0$ for all $x \in [ \alpha - 9 \delta , \alpha + 9 \delta ]$ . By considering the function $z ( t ) = \alpha + \delta - x ( t )$ and applying Lemma G.1, we have $T _ { \delta } > 0$ such that $x ( t ) < \alpha + \delta$ for all $t \geq T _ { \delta }$ . Now if there exists $T > T _ { \delta }$ such that $x ( t ) \geq \alpha - \delta$ for all $t \geq T$ . In this case, we have $t \in [ T , T + 2 ]$ such that $x ( T + 2 ) - x ( T ) = 2 x ^ { \prime } ( \dot { t } )$ and thus $| x ^ { \prime } ( t ) | \leq \delta .$ If for all $T > T _ { \delta }$ , there exists $t > T$ such that $x ( t ) < \alpha - \delta$ . In this case, we can find $s _ { 1 } > T _ { \delta }$ such that $x ( s _ { 1 } ) < \alpha - \delta$ . Since $x(t_n) \to \alpha \;  as  \; n \to \overset{\cdot}{\infty}$ , we can find $t _ { n } > s _ { 1 }$ such that

$$
| x ( t _ { n } ) - \alpha | < \delta .
$$

Next we choose $s _ { 2 } > t _ { n }$ such that $x ( s _ { 2 } ) < \alpha - \delta$ . We have $t _ { 0 } \in [ s _ { 1 } , s _ { 2 } ]$ such that

$$
x ( t _ { 0 } ) = \operatorname* { m a x } _ { s \in [ s _ { 1 } , s _ { 2 } ] } x ( s ) .
$$

Since $t _ { n } \in ( s _ { 1 } , s _ { 2 } )$ and x $c ( t _ { n } ) > \alpha - \delta > \operatorname* { m a x } \{ x ( s _ { 1 } ) , x ( s _ { 2 } ) \}$ , we see that $t _ { 0 } \in ( s _ { 1 } , s _ { 2 } )$ . This implies $x ^ { \prime } ( t _ { 0 } ) = 0 ,$

which implies $| x ^ { \prime } ( t _ { 0 } ) | < \delta .$ . At the same time, we have $x ( t _ { 0 } ) \geq x ( t _ { n } ) > \alpha - \delta$ and $x ( t _ { 0 } ) < \alpha + \delta$ since $t _ { 0 } > T$ . The proof is complete. □

**Lemma G.3.** $L e t   x   :   [ 0 , \infty )   \to   [ 0 , \infty )$ be a continuous function and $w : [ 0 , \infty ) \to \mathbb { R }$ such that $w ( t ) \rightarrow 0$ as $t \to \infty .$ . Assume that for any $\varepsilon > 0$ sufficiently small, there exist positive constants $A _ { \varepsilon } , T _ { \varepsilon }$ such that

$$
x ^ { \prime } ( t ) \leq - A _ { \varepsilon } x ( t ) + w ( t ) \quad \mathit { f o r \quad a l l } \quad t \geq T _ { \varepsilon } .
$$

Then

$$
\operatorname* { l i m } _ { t \to \infty } x ( t ) = 0 .
$$

Proof. Since $w ( t ) \rightarrow 0$ as $t \to \infty$ , we can increase $T _ { \varepsilon } > 0$ such that

$$
| w ( t ) | \leq \varepsilon A _ { \varepsilon } \quad \operatorname { f o r \; a l l } \; t \geq T _ { \varepsilon } .
$$

This implies that for $t \geq T _ { \varepsilon }$

$$
x ^ { \prime } ( t ) \leq - A _ { \varepsilon } x ( t ) + \varepsilon A _ { \varepsilon } .
$$

By Gronwall inequality, we have

$$
x ( t ) \leq x ( T _ { \varepsilon } ) e ^ { - A _ { \varepsilon } ( t - T _ { \varepsilon } ) } + \varepsilon \big ( 1 - e ^ { - A _ { \varepsilon } ( t - T _ { \varepsilon } ) } \big ) .
$$

Hence, if

we get

$$
t \geq T _ { \varepsilon } + \frac { 1 } { A _ { \varepsilon } } \operatorname { l n } \biggl ( \frac { 1 + x ( T _ { \varepsilon } ) } { \varepsilon } \biggr ) \thinspace ,
$$

$$
x ( t ) \leq 2 \varepsilon .
$$

Since $\varepsilon > 0$ is arbitrary small, we conclude lim $\operatorname { l } _ { t \to \infty } x ( t ) = 0 .$

**Lemma G.4.** Let $x   :   [ 0 , \infty )   \to   [ 0 , \infty )$ be a continuous function and $w   :   [ 0 , \infty )   \to   \mathbb { R }$ satisfy w(t) → 0 as $t \to \infty .   A$ ssume also that there exists $M > 0$ such that

$$
0 \leq x ( t ) \leq M \qquad { \it f o r \; a l l } \; t \geq 0 .
$$

Suppose that for every sufficiently small $\left( \varepsilon > 0 , \right.$ , there exist positive constants $A _ { \varepsilon }$ and $T _ { \varepsilon }$ such that

$$
x ^ { \prime } ( t ) \geq A _ { \varepsilon } x ( t ) + w ( t ) \qquad \mathit { f o r \; a l l } \; t \geq T _ { \varepsilon } .
$$

Then

$$
\operatorname* { l i m } _ { t \to \infty } x ( t ) = 0 .
$$

Proof. Fix any $\varepsilon > 0 .$ By assumption, there exists $T _ { \varepsilon } > 0$ such that

$$
x ^ { \prime } ( t ) \geq A _ { \varepsilon } x ( t ) + w ( t ) \qquad \mathrm { f o r \; a l l } \; t \geq T _ { \varepsilon } .
$$

Since $w ( t ) \rightarrow 0$ as $t \to \infty$ , we may increase $T _ { \varepsilon }$ if necessary so that

$$
| w ( t ) | \leq \varepsilon A _ { \varepsilon } \qquad \mathbf { f o r \: a l l } \; t \geq T _ { \varepsilon } .
$$

Thus, for all $t \geq T _ { \varepsilon }$

$$
x ^ { \prime } ( t ) \geq A _ { \varepsilon } x ( t ) - \varepsilon A _ { \varepsilon } .
$$

Applying Grönwall’s inequality, for any $t _ { 1 } > t _ { 2 } \geq T _ { \varepsilon }$ we obtain

$$
x ( t _ { 1 } ) \geq \big [ x ( t _ { 2 } ) - \varepsilon \big ] e ^ { A _ { \varepsilon } ( t _ { 1 } - t _ { 2 } ) } + \varepsilon .
$$

Fix $t _ { 2 } \geq T _ { \varepsilon }$ and let $t _ { 1 } \to \infty$ . Since $x ( t )$ is uniformly bounded above on $[ 0 , \infty )$ , the right-hand side remains bounded only if

$$
x ( t _ { 2 } ) - \varepsilon \leq 0 .
$$

As this holds for every $t _ { 2 } \geq T _ { \varepsilon }$ , we conclude that $x ( t ) \to 0 \; { \mathrm { a s } } \; t \to \infty$

**Lemma G.5.** Consider the triangular dynamical system

$$
\begin{cases} { \partial _ { t } x _ { 1 } = F _ { 1 } ( x _ { 1 } ) , } \\ { \partial _ { t } x _ { 2 } = F _ { 2 } ( x _ { 1 } , x _ { 2 } ) , } \\ { \quad \vdots } \\ { \partial _ { t } x _ { L } = F _ { L } ( x _ { 1 } , x _ { 2 } , \ldots , x _ { L } ) , } \\ \end{cases}
$$

where each $F _ { i } : ( \mathbb { R } ^ { d } ) ^ { i } \to \mathbb { R } ^ { d }$ is continuously differentiable. Let $\boldsymbol { x } ^ { \star } = ( x _ { 1 } ^ { \star } , \ldots , x _ { L } ^ { \star } ) \in ( \mathbb { S } ^ { d - 1 } ) ^ { L }$ be a steady state of this system. The Jacobian matrix of the linearized system at x⋆is block upper triangular. Its eigenvalues are determined solely by the diagonal blocks $\begin{array} { l l } { \dot { D _ { 1 } F _ { 1 } } ( x ^ { \star } ) , D _ { 2 } F _ { 2 } ( x ^ { \star } ) , \dot { \dots } , D _ { L } \tilde { F _ { L } } ( x ^ { \star } ) } \\ \end{array}$ and are given by the union of their spectra.

Proof. The Jacobian at the steady state $x ^ { \star }$ is given by

$$
J ( x ^ { \star } ) = \left[ \begin{matrix} { D _ { 1 } F _ { 1 } ( x ^ { \star } ) } & { 0 } & { \cdots } & { 0 } \\ { D _ { 1 } F _ { 2 } ( x ^ { \star } ) } & { D _ { 2 } F _ { 2 } ( x ^ { \star } ) } & { \cdots } & { 0 } \\ { \vdots } & { \vdots } & { \ddots } & { \vdots } \\ { D _ { 1 } F _ { L } ( x ^ { \star } ) } & { D _ { 2 } F _ { L } ( x ^ { \star } ) } & { \cdots } & { D _ { L } F _ { L } ( x ^ { \star } ) } \\ \end{matrix} \right] .
$$

This matrix is block upper triangular. A standard result in linear algebra confirms that the eigenvalues of $J ( x ^ { \star } )$ are simply the eigenvalues of its diagonal blocks $D _ { i } F _ { i } ( \bar { x } ^ { \star } )$ for $1 \leq i \leq L$ □

**Lemma G.6.** Let $\gamma : [ 0 , \infty ) \rightarrow \mathbb { R } ^ { d }$ be a continuous map, and define the ω-limit set

$$
K \; = \; \{ \: x \in \mathbb { R } ^ { d } \; : \: \exists \: t _ { n } \to \infty \: { w i t h } \: \gamma ( t _ { n } ) \to x \: \} .
$$

If every point of K is isolated in $K ,$ then K consists of a single element.

Proof. Fix $x _ { 0 } \; \in \; K$ . We claim that $\gamma ( t )   \to   x _ { 0 }$ as $t   \to   \infty$ . Suppose to the contrary that this convergence fails. Then there exist a sequence $s _ { n } \to \infty$ and a number $\delta > 0$ such that

$$
| \gamma ( s _ { n } ) - x _ { 0 } | \geq \delta \qquad { \mathrm { f o r \; a l l } } \; n .\tag{48}
$$

Since $x _ { 0 } \in K$ , for each n we may choose $t _ { n } > s _ { n }$ such that

$$
| \gamma ( t _ { n } ) - x _ { 0 } | < \frac { \delta } { 2 ^ { n } } .\tag{49}
$$

Fix $n _ { 0 } \in \mathbb { N } .$ . By continuity of $\gamma ,$ , for every $n > n _ { 0 }$ there exists a point $w _ { n } \in ( s _ { n } , t _ { n } )$ satisfying

$$
| \gamma ( w _ { n } ) - x _ { 0 } | = \frac { \delta } { 2 ^ {   n _ { 0 } } } .
$$

Since the sphere $\partial B ( x _ { 0 } , \textstyle \frac { \delta } { 2 ^ { \frac { n _ { 0 } } { n _ { 0 } } } } )$ is compact, we may pass to a subsequence (not relabeled) such that $\gamma ( w _ { n } ) \to \alpha$ for some

$$
\alpha \in \partial B \bigg ( x _ { 0 } , \frac { \delta } { 2 ^ { \: n _ { 0 } } } \bigg ) \: .
$$

Hence

$$
K \cap \partial B \bigg ( x _ { 0 } , \frac { \delta } { 2 ^ { \frac { n _ { 0 } } { n _ { 0 } } } } \bigg ) \neq \varnothing .
$$

Since $n _ { 0 }$ was arbitrary, it follows that K contains points on the spheres $\partial B ( x _ { 0 } , \delta / 2 ^ {  { \: } n _ { 0 } } )$ for infinitely many radii. Thus $x _ { 0 }$ cannot be an isolated point of K, contradicting the hypothesis.

Therefore no such sequence $\left( s _ { n } \right)$ can exist, and we conclude that $\gamma ( t ) \to x _ { 0 } \; { \mathrm { a s } } \; t \to \infty$ . This shows that $K = \{ x _ { 0 } \}$ □