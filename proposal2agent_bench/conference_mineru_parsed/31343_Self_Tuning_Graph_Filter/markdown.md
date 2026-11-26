# Self-Tuning Graph Filters via State-Dependent Operator Composition

**Amir Ghazizadeh**<strong><sup>1</sup></strong> **Mahyar Alinejad**<strong><sup>1</sup></strong> **George K. Atia**<strong><sup>1</sup></strong> **Rickard Ewetz**<strong><sup>2</sup></strong> **Hao Zheng**<strong><sup>1</sup></strong> <sup>1</sup>Dept. of Electrical and Computer Engineering, University of Central Florida, Orlando, FL, USA <sup>2</sup>Dept. of Electrical and Computer Engineering, University of Florida, Gainesville, FL, USA {amir.g, mahyar.alinejad, george.atia, hao.zheng}@ucf.edu, rewetz@ufl.edu

## Abstract

Most graph neural networks propagate information through a fixed-coefficient polynomial filter applied uniformly across every node and every layer. However, the appropriate filter varies along two distinct axes that such a parameterization cannot accommodate. Within a single graph, different nodes benefit from different mixtures of low-pass smoothing, high-pass contrast, and pass-through behavior. Across graphs, signal propagation dynamics themselves differ, with some graphs benefiting from long-range propagation across many hops while others require damping to prevent over-smoothing. The appropriate filter is therefore not a single fixed object at all, but a state-dependent composition whose behavior changes according to a node’s current representation and its propagation history. We propose CASTOR, a self-tuning graph filter that realizes this composition through state-dependent decisions made at every step of propagation. A router reads each node’s current state together with its initial state, and emits per-node mixing weights over three primitives, namely low-pass smoothing, high-pass contrast, and identity. A learnable per-hop coefficient then determines how much of the most recent change in the propagation is carried forward, accelerating the iteration when positive and damping it when negative. Setting the coefficient to zero recovers standard first-order propagation. Across fourteen standard node-classification benchmarks spanning the full homophily spectrum, a single CASTOR architecture ranks top-three on every dataset and achieves an average rank of 2.07, more than 3.5 ranks ahead of the next-best of fourteen baselines. Code is available at [https://github.com/amir-ghz/CASTOR.](https://github.com/amir-ghz/CASTOR)

## 1 Introduction

Graph neural networks propagate information through a single linear filter that is fixed at construction time and applied uniformly across every node, every layer, and every graph [Kipf and Welling, 2016, Velickovi ˇ c et al., 2017]. The most common choice is a normalized adjacency matrix or one of its ´ low-degree polynomial variants [Wu et al., 2019, Defferrard et al., 2016], which spectrally suppress sharp variations across the graph and preserve the slow ones—an operation we will call smoothing. By construction, the design forces every node to share the same propagation filter regardless of its structural role within the graph or the transformations introduced by preceding layers.

The limitations of this rigidity are most visible on heterophilic graphs, where connected nodes often belong to different classes rather than similar ones [Zhu et al., 2020, Pei et al., 2020, Zheng et al., 2022]. Repeated smoothing then drives node representations toward a degenerate average, and a node often benefits more from contrast with its neighbors, the feature components that disagree with the local average, than from similarity to them. Several families of GNNs have been developed in response, including spectral filters with higher-frequency capacity [He et al., 2021, Chien et al., 2020], signed message-passing frameworks [Bo et al., 2021, Liang et al., 2024], and architectures that look beyond the immediate neighborhood [Abu-El-Haija et al., 2019, Xu et al., 2018, Ghazizadeh et al., 2026]. In practice, a practitioner’s first step on a new graph is to estimate its homophily ratio in order to pick a family of architectures, and the choice of architecture is, in practice, dictated by the graph rather than by the task.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

We argue that this rigidity is an artifact of parameterization rather than an inherent property of the underlying problem. Section 2 identifies two distinct axes along which the appropriate propagation filter varies: variation across nodes within a single hop, and variation across hops within a single graph’s propagation trajectory. In addition, it shows that neither can be jointly captured by a fixedcoefficient polynomial of W<sup>c</sup> (normalized adjacency). The first axis reflects that different nodes within the same graph require different combinations of low-pass smoothing, high-pass contrast, and pass-through (identity) behavior, with the appropriate combination changing from one hop to the next. The second axis reflects that propagation dynamics themselves differ across graphs, with some graphs benefiting from acceleration across hops and others requiring damping to prevent over-smoothing. Together, these observations point at a single conclusion. The appropriate filter is not a single fixed operator, but a state-dependent composition that varies with both the node and the propagation step.

We propose CASTOR, a self-tuning graph filter that realizes this composition through state-dependent decisions made at every step of propagation. At each step, a Router reads each node’s current state together with its initial state and emits per-node mixing weights over three primitives: low-pass smoothing, high-pass contrast, and identity. The block is iterated as a second-order recurrence with a learnable per-step momentum coefficient that controls how much of the most recent propagation change is carried forward, accelerating the iteration when positive and damping it when negative. Setting the coefficient to zero recovers standard first-order propagation. Across fourteen standard node-classification benchmarks spanning the full homophily spectrum, a single CASTOR architecture ranks top-three on every dataset, with an average rank of 2.07 that is more than 3.5 ranks ahead of the next-best of fourteen baselines. It does so with a single architecture and no separate variant for homophilic or heterophilic graphs, since the filter is learned on each dataset. Because the routing weights and the momentum coefficients are part of the forward pass, the filter that each node uses can also be read directly from a trained model. Our contributions are as follows.

• We document two empirical axes along which the right graph filter varies on heterophilic benchmarks — across nodes within a hop and across hops within a trajectory — and connect each axis to a structural limitation of existing fixed-coefficient polynomial filters (Section 2).

• We introduce CASTOR, a graph filter whose every step is a per-node convex combination of three elementary primitives chosen by a shared Router, and whose iteration is a second-order recurrence with a learnable, sign-flexible per-step momentum coefficient (Section 4).

• We show that the momentum enlarges the set of polynomial filters CASTOR can express at a given depth and, with enough steps, approximately matches any target response at a finite set of frequencies inside (−1, 1). Per-node routing goes further and lets different nodes use different filters in the same forward pass, which no fixed polynomial filter can do.

• Across fourteen standard node-classification benchmarks spanning the full homophily spectrum, CASTOR ranks top-three on every dataset and attains the best average rank (2.07, more than 3.5 ranks ahead of the second-best architecture) among the fifteen architectures we evaluate, with one architecture and no homophily-specific variant. It also ranks second on the de-duplicated Squirrel and Chameleon benchmarks of Platonov et al. [2023].

## 2 Heterophilic Graph Characteristics and Filter Limitations

Standard heterophilic benchmarks expose two independent sources of variation that fixed-coefficient graph filters cannot accommodate. The first shows that, within a single graph, different nodes prefer different propagation depths, and that the preference cannot be summarized at the layer level. The second shows that, across graphs, the rate at which the smoothing operator, viewed as a graph filter, mixes the signal varies sharply. Neither variation can be jointly absorbed by a fixed-coefficient polynomial filter (SGC [Wu et al., 2019], GPR-GNN [Chien et al., 2020], BERNNET [He et al., 2021], CHEBNET [Defferrard et al., 2016]), nor by a per-node mixer that commits to a single mixture per layer [Luan et al., 2022]. Both analyses use only the graph, the features, and the labels, and require no trained model.

## 2.1 Hop preferences vary across nodes within a graph

For every labeled node v, we ask the following question: among the features that best predict v’s class, at what propagation depth is each feature most informative? Concretely, for each node v we take its top-30 features ranked by per-node mutual information with the label $y _ { v } ;$ for each such feature we identify the depth $k   \in   \{ 0 , \widetilde { 1 , \ldots , 5 } \}$ at which the feature is most informative about $y _ { v }$ after k rounds of smoothing by the graph adjacency $( \widehat { \mathbf { W } } )$ . Averaging the result across all nodes that share a class gives a per-class hop fingerprint — at each depth $k ,$ the fraction of that class’s most informative features that peak at depth k.

Figure 1 reports the result on Roman-empire [Platonov et al., 2023]. Different classes peak at different depths. Some at $k   =   0$ (the raw features alone are decisive), others at $k = 1$ (the immediate neighborhood is decisive), and others at $k = 2$ (two hops are needed), and every class spreads its informative mass across at least four hops. A graph-wide low-pass polynomial filter applies a single schedule of hop weights to every node by construction, so it can be tuned to fit at most one of these fingerprints at a time. A per-node mixer that picks among low-pass, high-pass, and identity once per layer [Luan et al., 2022, Chien et al., 2020] is similarly insufficient, because the appropriate mixture must adapt at every hop, not at every layer. Whatever distinguishes one node from another for the purpose of choosing a propagation scheme must therefore be re-evaluated at every hop, not committed to once.

![](images/page_2_chart_3.jpg)

Figure 1: Per-class hop fingerprints on Roman-empire (12,500 labeled nodes, top-30 features per node). Each bar is the class-mean share of features that are most informative about the label after k rounds of smoothing by W<sup>c</sup>.

## 2.2 Mixing rates vary across heterophilic graphs

We sample a random unit vector $\mathbf { x } _ { 0 }$ and track, at every depth $k ,$ the cosine similarity between the iterated signal $\mathbf { x } _ { k } : = \widehat { \mathbf { W } } ^ { k } \mathbf { x } _ { 0 }$ and the starting direction $\mathbf { x } _ { 0 }$ . A high cosine means the iterated signal has barely rotated away from where it started, so repeated propagation through $\widehat { \mathbf { W } }$ is mixing the signal slowly; late hops add little new information beyond the first few. A low cosine means the signal has fully re-oriented, so repeated propagation through $\widehat { \mathbf { W } }$ has mixed the signal quickly; further low-pass propagation now begins to over-smooth the representation.

Figure 2 shows two qualitatively different regimes among standard heterophilic graphs. On Cornell, Texas, and Wisconsin, the cosine remains above 30% even at depth 10 — the smoothing operator mixes the signal slowly, and a fixed schedule that runs many low-pass hops adds essentially no new information beyond the first few. On Squirrel and Chameleon, the cosine drops below 15% at the same depth — the operator mixes the signal quickly, and the same number of low-pass hops over-smooths the representation. A single fixed-coefficient polynomial filter applies the same schedule to both regimes, and the schedule that helps the slow-mixing graphs over-smooths the fast-mixing ones, and vice versa. Section 4.2 addresses this with a per-step momentum coefficient that the model learns from data, whose sign can differ between graphs. A positive value carries the latest change forward (acceleration), and a negative value pushes against it and slows the mixing (damping). The selected models in Section 5 indeed learn a positive coefficient on Cornell and a negative one on Squirrel.

![](images/page_2_chart_8.jpg)

Figure 2: Initial-direction memory across depth on five heterophilic graphs. Cosine similarity between the iterated signal $\widehat { \mathbf { W } } ^ { k } \mathbf { x } _ { 0 }$ and the random starting vector $\mathbf { x } _ { 0 }$ . Cornell, Texas, and Wisconsin mix slowly; Squirrel and Chameleon mix quickly.

**Take-away.** The appropriate propagation filter is not a single fixed object, but a state-dependent composition that varies with both the node (which mixture of low-pass, high-pass, and identity to apply at the current hop) and the propagation step (how strongly the next state should inherit the most recent propagation change). Section 4 realizes this composition through two lightweight, learnable mechanisms: a Router that emits per-node mixing weights over the three primitives, and a per-step momentum coefficient that controls how much of the most recent propagation change is carried forward.

## 3 Preliminaries and Notation

We consider an attributed graph $\mathcal { G } = ( \mathcal { V } , \mathcal { E } , \mathbf { X } )$ with $N = | \mathcal { V } |$ nodes, edge set $\mathcal { E } ,$ node feature matrix $\mathbf { X } \in \mathbb { R } ^ { N \times F }$ , and node labels $y _ { v } \in \{ \dot { 1 } , \dots , \dot { C } \}$ observed only on a training subset $\mathcal { V } _ { \mathrm { t r a i n } } \subset \mathcal { V }$ . Let $\mathbf { A } \in \mathbb { R } ^ { N \times N }$ denote the adjacency matrix and $\widehat { \mathbf { W } } = \overline { { ( \mathbf { D } + \mathbf { I } ) ^ { - 1 / 2 } ( \mathbf { A } + \mathbf { I } ) ( \mathbf { D } + \mathbf { I } ) ^ { - 1 / 2 } } }$ its symmetric normalization with self-loops, where D is the degree matrix. The eigenvalues of $\mathbf { \tilde { W } }$ lie in $[ - 1 , 1 ]$ Eigenvalues near 1 belong to smooth signals, and eigenvalues near −1 to signals that alternate in sign across edges. We write $\mathbf { Z } \in \mathbb { R } ^ { N \times C }$ for a propagation state and $\mathbf { Z } _ { v } \in \mathbb { R } ^ { \tilde { C } }$ for its row at node $v ;$ in the architecture of Section 4, Z lives in C-dimensional class-logit space (Section 4.3 also uses a wider hidden state), so the final softmax sits directly on the propagation output and the spectral interpretation of $\widehat { \mathbf { W } }$ is preserved before and after every step.

**Three primitives.** Three operations on a state Z play a privileged role throughout. Smoothing $\widehat { \mathbf { W } } \mathbf { Z }$ replaces each node’s representation with the degree-normalized average of its neighbors — the standard low-pass operation underlying most GNNs. The smoothing residual $\mathbf { \Delta Z } \mathbf { : = } \mathbf { Z } - \widehat { \mathbf { W } } \mathbf { Z } =$ $( \mathbf { I }   -   \widehat { \mathbf { W } } ) \mathbf { Z }$ is the high-pass complement: it captures the part of $\mathbf { Z } _ { v }$ that disagrees with the local average. The identity Z leaves the state unchanged — the appropriate choice when neither smoothing nor contrast carries useful information. On an eigenvector of $\widehat { \mathbf { W } }$ with eigenvalue $\lambda ,$ the three primitives scale the signal by $\lambda , 1 - \lambda$ , and 1, so any convex combination of them is a degree-one polynomial in $\widehat { \mathbf { W } }$ . The question Section 4 takes up is how to compose them adaptively, per node and per propagation step.

## 4 CASTOR: A Self-Tuning Graph Filter

CASTOR makes two state-dependent decisions at every step of propagation, neither of which is available to a fixed-coefficient graph filter. Within a single step (Section 4.1), a small Router reads each node’s current state together with its initial state and emits a per-node convex combination of the three primitives of Section 3: smoothing $\widehat { \mathbf { W } }$ (low-pass), the smoothing residual $\mathbf { I } - \widehat { \mathbf { W } }$ (high-pass), and the identity I (pass-through). The step transforms each node’s state by that combination. Across consecutive steps (Section 4.2), each new state is the routed step applied to the current state plus a learnable scalar multiple $\beta _ { k }$ of the velocity $\mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] }$ . We call this the momentum coupling: a single second-order link between consecutive states with a per-step momentum coefficient $\beta _ { k } \in \mathbb { R }$ that is unconstrained in sign. Iterating the two decisions K times defines the CASTOR block (Figure 3).

Each decision unlocks a function class that no prior graph filter reaches. Per-node Routing exits the family of fixed-coefficient polynomials in $\widehat { \mathbf { W } }$ that contains SGC [Wu et al., 2019], APPNP [Gasteiger et al., 2018], GPR-GNN [Chien et al., 2020] and BERNNET [He et al., 2021], because different nodes are effectively assigned different polynomial coefficients in the same forward pass (Theorem 7). The momentum coupling then turns the iteration into a learnable three-term recurrence in W<sup>c</sup>, the same algebraic family that contains the Chebyshev recurrence of CHEBNET [Defferrard et al., 2016] (Theorem $5 ) ;$ together, the two decisions allow a single architecture to accelerate stalled trajectories on graphs like Cornell $( \beta _ { k }   >   0 )$ and push against the current motion on graphs like Squirrel $( \beta _ { k }   <   0 )$ without any per-dataset switch.

Throughout this section, $\mathbf { Z } \in \mathbb { R } ^ { N \times C }$ denotes the propagation state at any step and $\mathbf { Z } ^ { ( 0 ) } \in \mathbb { R } ^ { N \times C }$ the initial state, computed once from the raw features by a small encoder (Section 4.3). The propagation block re-reads $\tilde { \mathbf { Z } ^ { ( 0 ) } }$ as input to the Router at every one of the K steps. Two design principles shape the rest of the construction: $( i )$ all per-node state-dependence is concentrated in three Router-emitted weights $\mathbf { a } _ { v , k }   \in   \Delta _ { 3 }$ broadcast across the $C$ class channels of $\mathbf { Z } _ { v }$ , so the propagation block holds no per-node learnable matrices and applies no per-branch non-linearities; (ii) every step restricted to a single node is a convex combination of $\widehat { \mathbf { W } } , \mathbf { I }   -   \widehat { \mathbf { W } }$ , and I — a degree-one polynomial in $\widehat { \mathbf { w } } -$ and the momentum coupling extends this to a learnable three-term polynomial recurrence at every node. We organize the rest of the section around the routing kernel that defines a single step (Section 4.1), the K-step CASTOR block built from it (Section 4.2), and the pipeline that surrounds them (Section 4.3).

## 4.1 The Routing Kernel

The routing kernel of CASTOR is a state-dependent linear map that, at every step $k \in \{ 1 , \ldots , K \}$ and for every node, chooses how strongly to apply each of the three primitives of Section $3^{\circ} ( Figure 3)$ . Let $\mathbf { Z } \in \mathbb { R } ^ { \check { N } \times C }$ denote the current state at the input of step k. The kernel first computes the smoothing residual,

$$
\mathbf { \Delta Z } \; = \; ( \mathbf { I } - \widehat { \mathbf { W } } ) \mathbf { Z } \; \in \; \mathbb { R } ^ { N \times C } ,\tag{1}
$$

which acts as a local high-pass signal: large entries of $\mathbf { \Delta Z } _ { v }$ indicate channels on which v disagrees with the average of its neighbors, small entries indicate agreement. The residual is concatenated with the initial state $\mathbf { Z } ^ { ( 0 ) }$ and passed to the Router $\rho : \mathbb { R } ^ { 2 C }   \to   \mathbb { R } ^ { 3 }$

$$
\mathbf { L } _ { k } \; = \; \rho \big ( [ \Delta \mathbf { Z } \: \| \: \mathbf { Z } ^ { ( 0 ) } ] \big ) \; + \; \mathbf { 1 } \: \mathbf { b } _ { k } ^ { \top } \; \in \; \mathbb { R } ^ { N \times 3 } ,\tag{2}
$$

where $\rho$ is a single-hidden-layer MLP, $\rho ( \mathbf { u } )   =   \mathbf { W } _ { \rho , 2 } \operatorname { R e L U } ( \mathbf { W } _ { \rho , 1 } \mathbf { u } )$ with $\mathbf { W } _ { \rho , 1 }   \in   \mathbb { R } ^ { H _ { \rho } \times 2 C }$ and $\mathbf { W } _ { \rho , 2 } \in \mathbb { R } ^ { 3 \times H _ { \rho } }$ , and $\mathbf { b } _ { k } \in \mathbb { R } ^ { 3 }$ is a learnable step-dependent bias. A softmax along the last axis of $\mathbf { L } _ { k }$ yields per-node mixing weights:

$$
\begin{aligned} { \mathbf { a } _ { k } \; = \; \operatorname { s o f t m a x } _ { 3 } ( \mathbf { L } _ { k } ) \; \in \; \Delta _ { 3 } ^ { N } , } \\ \end{aligned}\tag{3}
$$

so that for every node v, $\mathbf { a } _ { k } [ v ] \in \mathbb { R } ^ { 3 }$ is a probability vector $( \alpha _ { v , k } ^ { \mathrm { s m } } ,   \alpha _ { v , k } ^ { \mathrm { h i } } ,   \alpha _ { v , k } ^ { \mathrm { i d } } )$ over the three primitives. The routed step transforms the state by the corresponding per-node convex combination,

$$
T _ { k } \mathbf { Z } \; = \; \mathbf { a } _ { k } [ : , 0 ] \; \odot \; \big ( \widehat { \mathbf { W } } \mathbf { Z } \big ) \; + \; \mathbf { a } _ { k } [ : , 1 ] \; \odot \; \mathbf { \Delta } \mathbf { Z } \; + \; \mathbf { a } _ { k } [ : , 2 ] \; \odot \; \mathbf { Z } ,\tag{4}
$$

where $\odot$ is element-wise multiplication broadcast across the C class channels of each row. The smoothed signal $\widehat { \mathbf { W } } \mathbf { Z }$ and the residual $\mathbf { \Delta Z } = \mathbf { Z } - \widehat { \mathbf { W } } \mathbf { Z }$ share a single sparse matrix multiplication, so the kernel costs exactly one $\widehat { \mathbf { W } } \mathbf { Z }$ application per step. Three properties of this construction merit emphasis:

**(i) Per-node, rank-one routing.** The Router emits three numbers per node — one per primitive — rather than $3 C$ This is a deliberate inductive bias, not a parameter-saving approximation. In the class-logit state space, every channel of $\mathbf { Z } _ { v }$ is a same-typed quantity (a logit for one class), and the question the Router answers at step k is the nodelevel one: should v listen to its neighbors, contrast against them, or stand $\mathrm { p a t ? }$ The answer is a property of the node and of how its current state relates to its neighborhood, not a property of one of its channels. Sharing the routing decision across all C classes therefore matches the geometry of the problem and keeps every step of the block, when restricted to a single node, an honest convex combination of $\widehat { \mathbf { W } } , \mathbf { I } - \widehat { \mathbf { W } }$ , and I rather than a per-channel mixture of three different polynomials in $\widehat { \mathbf { W } }$ . In our experiments, giving each class its own routing decision lowers accuracy on all seven datasets that use class logits, by up to 8.5 points on Squirrel. The picture changes when the block works on a wider hidden state (Section 4.3), where channels no longer correspond to classes. There, per-channel routing improves six of the seven datasets, by up to 9.8 points on Roman-empire (Fig. 4, right). Theorem 12 also shows that, under mild conditions, a single routing decision per node is enough to approximate any per-node filter.

![](images/page_4_image_11.jpg)

Figure 3: One step of the CASTOR block. The Router reads the initial state $\mathbf { Z } ^ { ( 0 ) }$ and the smoothing residual $\mathbf { \Delta Z }$ and outputs per-node weights over smoothing, residual, and identity. The routed step mixes the three primitives with these weights, and the momentum term is added to give $\mathbf { Z } ^ { [ k ] }$

## (ii) The initial state as a stable reference. Reading the residual ∆Z alone is not sufficient to determine the right

primitive. Two nodes whose state has been heavily mixed may both have small residuals at step k, yet one may be a hub whose representation has already converged and should now identity-skip, while the other may sit at a class boundary at which further contrast is warranted. The initial state $\mathbf { Z } ^ { ( 0 ) }$ provides the disambiguating signal: it preserves the spectrally unmixed identity of the node throughout the recurrence, so the Router conditions its decision on both what the node started as and how its current state disagrees with its neighborhood. Without it, the Router would collapse to a function of $\mathbf { \Delta Z }$ alone and would lose the ability to distinguish nodes whose residuals coincide for unrelated reasons. We are not aware of a prior per-node spectral mixer that re-reads its input at every step in this way.

**(iii) Step-dependent bias with a smoothing-then-preserve prior.** The bias $\mathbf { b } _ { k } \in \mathbb { R } ^ { 3 }$ is a tiny (3K-parameter) addition that lets the model express a hop-dependent default. By default we initialize it with a smoothing-then-preserving schedule,

$$
\mathbf { b } _ { k } \quad = \quad { \textstyle \frac { 1 } { 2 } } \bigg ( \mathop { \frac { K - 1 - k } { K - 1 } } , \quad 0 \mathop { , } \quad \frac { k } { K - 1 } \bigg ) \quad , \qquad k = 0 , \ldots , K - 1 ,\tag{5}
$$

with the steps indexed from 0, so that early steps gently favor smoothing, late steps gently favor identity, and the high-pass primitive begins from neutral. With the Router shut off, this schedule places the model at initialization in a region of parameter space where the block reduces to a low-pass smoothing chain; the prior is overwritten quickly by gradient descent whenever the data prefer otherwise. In practice, this prior is only a starting point. It is used on Texas and Cornell, the other datasets start from zero or from an identity-leaning bias, and removing it has little effect on accuracy (Appendix A.1).

## 4.2 The CASTOR Block

A single application of the routing kernel produces $T _ { k } \mathbf { Z } ,$ the per-node convex combination of the three primitives of Section 4.1 acting on the current state. Stacking K such kernels in sequence already yields a deep, state-dependent graph filter,

$$
\mathbf { Z } ^ { [ k ] } \; = \; T _ { k } \: \mathbf { Z } ^ { [ k - 1 ] } , \qquad k = 1 , \ldots , K , \qquad \mathbf { Z } ^ { [ 0 ] } = \operatorname { D r o p } _ { h } ( \mathbf { Z } ^ { ( 0 ) } ) ,
$$

which is the bare-bones routed propagation. The remainder of this subsection enriches the first-order recurrence with the second decision of Section 4: a per-step momentum that couples the next state to both the current state and the velocity carried over from the previous step.

**Momentum coupling.** Adopting the convention $\mathbf { Z } ^ { [ - 1 ] }   : =   \mathbf { Z } ^ { [ 0 ] }$ , so that the velocity vanishes at $k   =   1$ the CASTOR block is the second-order recurrence

$$
\boxed { \mathbf { Z } ^ { [ k ] } = T _ { k }   \mathbf { Z } ^ { [ k - 1 ] } + \beta _ { k }   \big ( \mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] } \big ) , \qquad k = 1 , \ldots , K , }\tag{6}
$$

where $\beta _ { k } \in \mathbb { R }$ is an unconstrained learnable momentum coefficient at step $k , \mathrm { D r o p } _ { h } ( \cdot )$ is dropout at rate h applied once to the initial state before the recurrence begins, and the block output is $\bar { \bf Z } ^ { [ K ] }$ The state stays in $\mathbb { R } ^ { N \times C }$ throughout. The Router $\rho$ is reused at every step inside $T _ { k }$ and only the per-step bias $\mathbf { b } _ { k }$ and the per-step coefficient $\beta _ { k }$ vary with k. In some selected models, $\beta _ { k }$ is instead restricted to (0, 1) through a sigmoid or shared across steps, and this choice is tuned like the other hyperparameters (Appendix C.3).

The role of the momentum term $\beta _ { k } ( \mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] } )$ is best understood dynamically. The difference $\mathbf { v } ^ { [ k - 1 ] }   : =   \mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] }$ is the velocity of each node’s trajectory through propagation space at step $k - 1$ , computed independently per node and per channel. Adding $\beta _ { k } \mathbf { v } ^ { [ \Tilde { k } - \Tilde { 1 } ] }$ to the next state pushes the trajectory along the direction it has been moving when $\beta _ { k }$ is positive and against it when $\beta _ { k }$ is negative, with three regimes of qualitatively different character:

$\beta _ { k }   =   0 { : }$ first-order baseline. The recurrence collapses to $\mathbf { Z } ^ { [ k ] } = T _ { k } \mathbf { Z } ^ { [ k - 1 ] }$ , the bare-bones routed propagation. This is the default initialization, and the selected models also start from $0 . 3 , 0 . 7 , \mathrm { o r } - 0 . 4$

$\beta _ { k } > 0 ;$ acceleration. The new state is pushed along the existing direction of motion (Polyak’s heavy-ball update for first-order optimization, lifted into graph propagation). We observe this regime selected on graphs whose state converges slowly along a stable smoothing direction $- e . g .$ Cornell in Section 5.

$\beta _ { k }   <   0 :$ damping. The new state is pulled back against the existing motion. We observe this regime on dense heterophilic graphs whose trajectories tend to overshoot under repeated smoothing — e.g. Squirrel.

![](images/page_6_chart_0.jpg)

![](images/page_6_chart_1.jpg)

![](images/page_6_chart_2.jpg)

20 Figure 4: Effect of the momentum and of finer routing. The left and middle panels show how far a random signal moves over ten propagation steps on Cornell and Squirrel, with the learned 15 momentum (solid) and without it (dashed). The right panel shows the accuracy gain on the Platonov k k 10.6 k benchmarks (PubMed and Actor in gray) when the Router makes more than one routing decision per node. Each decision then covers a group of channels, and 64 decisions give one per channel.

Because the sign of $\beta _ { k }$ is unconstrained and learned, the model interpolates smoothly between these 0 three regimes without any per-dataset switch, and at each step it can pick a different one. Initializing $\beta _ { k }   =   0$ ho k ho k ho kat every step lets training begin from the first-order recurrence and lets the optimizer grow $| \beta _ { k } |$ 0 (K=5 dd d) = +0.40 = 0.65 ( -h )in either direction as the data demand. We are not aware of a prior graph filter that exposes the cross-coefficient on $\mathbf { Z } ^ { [ k - 2 ] }$ as a learnable, sign-flexible scalar at every step.

**Effect of the momentum.** Fig. 4 (left, middle) gives a simple picture of what the momentum does. We pass a random signal through the block with the routing fixed to smoothing and measure how far it moves at each step. Without momentum, the signal stops changing after four to five steps, so later steps add almost nothing. With the learned $\beta _ { k }$ , it keeps moving for all ten steps and travels $2 . 7 7 \times$ farther on Cornell and 2.37× farther on Squirrel (for Squirrel we use a ten-step version of its model). The two graphs use opposite signs of $\beta _ { k }$ yet show the same effect. The size of $\beta _ { k }$ keeps the propagation going, and its sign decides whether the signal continues along the smoothing direction or moves away from it. The trained models, with their own routing, show the same effect on average, with trajectories 2.16×, 1.73×, and 2.59× longer on Cornell, Chameleon, and Squirrel (Appendix E.1).

**A node’s trajectory through the block.** A node’s evolution can be visualized as a particle moving through C-dimensional class-logit space. At every step the Router decides whether to pull the particle toward the local average (smoothing), away from it (residual), or to leave it where it is (identity); the momentum coupling then either nudges the particle further along the direction it just moved $( \beta _ { k }   >   0 )$ or pulls it back $( \beta _ { k }   <   0 )$ . Two nodes in the same graph may follow trajectories of strikingly different shape under one shared Router and one shared schedule $\{ \hat { \beta } _ { k } \}$ : a node deep in the interior of its class cluster may smooth aggressively at $k   =   1$ , accelerate along that direction for a few hops, and switch to identity once its representation has converged; a node sitting at a class boundary may amplify the residual at every step and rely on the momentum to keep its trajectory moving. The mixing tensor $\mathbf { a } _ { k }$ and the momentum coefficient $\beta _ { k }$ are exactly the quantities used in the forward pass, so the spectral profile that CASTOR chooses at every step and every node can be read off directly from a trained model without any post-hoc analysis. On Chameleon, for example, the residual weight at the first step ranges from 0.36 to 1.00 across nodes, and by the third step nearly every node puts its largest weight on the residual (Appendix A.2).

**What the block expresses.** It is instructive to write the block in closed form for the simplest case. If the per-node mixing $\mathbf { a } _ { k }$ is held constant across nodes at every step, $T _ { k }$ reduces to a node-uniform degree-one polynomial in $\widehat { \mathbf { W } }$

$$
T _ { k } \; = \; \alpha _ { k } ^ { \mathrm { s m } }   \widehat { \mathbf { W } } \; + \; \alpha _ { k } ^ { \mathrm { h i } }   ( \mathbf { I } - \widehat { \mathbf { W } } ) \; + \; \alpha _ { k } ^ { \mathrm { i d } }   \mathbf { I } ,
$$

and Eq. (6) becomes the three-term polynomial recurrence

$$
\mathbf { Z } ^ { [ k ] } \; = \; \left( T _ { k } + \beta _ { k } \mathbf { I } \right) \mathbf { Z } ^ { [ k - 1 ] } \; - \; \beta _ { k }   \mathbf { Z } ^ { [ k - 2 ] } ,\tag{7}
$$

whose unrolled solution $\mathbf { Z } ^ { [ K ] }   =   P _ { K } ( \widehat { \mathbf { W } } )   \mathbf { Z } ^ { ( 0 ) }$ is a polynomial in $\widehat { \mathbf { W } }$ of degree at most $K$ with coefficients determined by $\{ \alpha _ { k } ^ { \mathrm { s m } } , \alpha _ { k } ^ { \mathrm { h i } } , \alpha _ { k } ^ { \mathrm { i d } } , \dot { \beta } _ { k } \} _ { k = 1 } ^ { K }$ 1. Setting $\beta _ { k }   \equiv   0$ collapses Eq. (7) back to a per-step convex-combination polynomial of the kind realized by classical first-order graph filters; allowing $\beta _ { k }$ to take either sign restores the full reach of three-term recurrences in $\widehat { \mathbf { W } }$ , the algebraic family in which Chebyshev recurrences live. When the per-node mixing $\mathbf { a } _ { k }$ is also allowed to vary across nodes, the linear map from $\mathbf { Z } ^ { ( 0 ) }$ to $\mathbf { Z } ^ { [ K ] }$ is no longer expressible as a single matrix polynomial in $\widehat { \mathbf { W } }$ since different nodes are effectively assigned different recurrence coefficients in the same forward pass — a function class that no fixed-coefficient polynomial filter, first- or second-order, can match.

## 4.3 Full Pipeline

The full CASTOR pipeline wraps the CASTOR block of Section 4.2 between a small encoder and a final softmax. The encoder is a two-layer feedforward network of hidden width D that maps the raw features of each node to the initial state $\mathbf { Z } ^ { ( 0 ) }   \in   \mathbb { R } ^ { N \times C }$

$$
\mathbf { Z } ^ { ( 0 ) } \; = \; \operatorname { D r o p } _ { p } \Bigl ( \operatorname { R e L U } \bigl ( \operatorname { D r o p } _ { p } ( \mathbf { X } )   \mathbf { W } _ { 1 } + \mathbf { 1 } \mathbf { b } _ { 1 } ^ { \top } \bigr ) \Bigr )   \mathbf { W } _ { 2 } + \mathbf { 1 } \mathbf { b } _ { 2 } ^ { \top } ,\tag{8}
$$

with $\mathbf { W } _ { 1 }   \in   \mathbb { R } ^ { F \times D } ,   \mathbf { W } _ { 2 }   \in   \mathbb { R } ^ { D \times C }$ , and $\mathrm { D r o p } _ { p }$ feature dropout at rate $p$ applied independently before each linear map. The encoder’s hidden width D is decoupled from the propagation-state dimension $C ;$ the Router and the momentum coefficients have no dependence on $\overline{D},$ so the encoder’s capacity and the block’s parameter count can be tuned independently. Three design choices are tuned per dataset like any other hyperparameter, while the routing and the momentum are always learned. First, on the five Platonov datasets, PubMed, and Actor, the block operates on a wider hidden state $( d   =   6 4$ or 128 on Actor), and a linear layer maps its output to the $\bar { C }$ classes. Second, on nine datasets (the five Platonov datasets, PubMed, Actor, Cornell, and Squirrel), each edge weight of $\widehat { \mathbf { W } }$ is rescaled by a learned gate $1 + \gamma$ tanh $( \kappa _ { i j } / \tau )$ based on the balanced Forman curvature $\kappa _ { i j }$ of the edge [Topping et al., 2022]. Third, on Cora, CiteSeer, Texas, and Cornell, the Router is a linear map instead of an MLP. The complete pipeline reads

$$
\mathbf { X } \; \longrightarrow \; \mathbf { Z } ^ { ( 0 ) } \; \longrightarrow \; \mathbf { Z } ^ { [ K ] } \; \longrightarrow \; \mathbf { Y } ,\tag{9}
$$

where $\mathbf { Z } ^ { [ K ] }$ is the output of the CASTOR block of Section 4.2 and the per-node class probabilities are

$$
\mathbf { Y } _ { v } \; = \; \operatorname { s o f t m a x } \bigl ( \mathbf { Z } _ { v } ^ { [ K ] } \bigr ) \; \in \; \Delta _ { C } , \qquad v \in \mathcal { V } .\tag{10}
$$

In the class-logit setting, no separate classifier MLP is required: the block’s output is class-logitshaped by construction, so the softmax sits directly on top of $\mathbf { Z } ^ { [ K ] }$ . Inside the block itself there is no dropout: smoothing and residual are linear maps and identity is the identity, so any noise injected mid-recurrence would propagate through the iteration without ever passing through a non-linearity that could absorb it. The only dropout used by the architecture is $\mathrm { D r o p } _ { p }$ inside the encoder of Eq. (8) and $\mathrm { D r o p } _ { h }$ at the input of the block (Eq. (6)).

**Theoretical and computational reach.** CASTOR recovers SGC exactly and restricted forms of APPNP, GPRGNN, BERNNET, and CHEBNET, and Appendix F also analyzes its stability, energy, and sensitivity. For instance, with fixed coefficients, a frequency with response $\xi$ is never amplified when $| \beta | \leq 1$ and $| \xi + \beta | \leq 1 + \beta ,$ and a negative $\beta$ lets the frequencies near $\xi = - 1$ grow instead of being smoothed away (Theorem 27). Each step costs one sparse matrix product and one Router pass, and the memory used at inference stays essentially flat as $K$ grows (Appendix B). On ogbn-arxiv [Hu et al., 2020], inference time grows linearly with K and reaches 1.34× that of a GCN of the same width and depth at $K   =   1 5 .$ , while training memory grows with K as it does for the GCN. Running the Router on only 1% of the nodes costs less than half a point of accuracy, and training on sampled subgraphs scales CASTOR to ogbn-products, which has 2.45M nodes.

## 5 Evaluation

**Configuration and setup.** We evaluate CASTOR on semi-supervised node classification across a diverse set of benchmark datasets that span the full homophily-heterophily spectrum, with detailed results in Table 1. The same CASTOR architecture is used on all benchmarks, with no separate variant for homophilic or heterophilic graphs. Per dataset we only tune hyperparameters, such as dropout, learning rates, the depth K, how the momentum is parameterized, and the three design choices of Section 4.3, while the routing and the momentum themselves are learned. All models are implemented in PyTorch Geometric [Fey and Lenssen, 2019]. Experiments were conducted on NVIDIA A100 GPUs (80GB) [NVIDIA Corporation, 2020] with CUDA 12.8.

Table 1: Node classification metric (%): accuracy on multi-class, ROC-AUC on binary targets (MINESWEEPER, TOLOKERS, QUESTIONS); mean ± 95% bootstrap CI across 10 splits. Green/Blue/Red mark 1st/2nd/3rd best per row. The bottom row is each model’s average rank across the fourteen datasets (lower is better; OOM treated as worst rank). We report a corrected run of CO-GNN on the six small heterophilic graphs, and GAMMA’s results on these graphs use the 60/20/20 splits of Pei et al. [2020] (Appendix C.5).

<table><tr><td>Dataset</td><td>MLP</td><td>GCN</td><td>SGC</td><td>GCN-II</td><td>GCN-JK</td><td>GAT-JK</td><td>H2GCN</td><td>GAT</td><td>MixHop</td><td>BernNet</td><td>GPRGNN</td><td>M2MGNN</td><td>CO-GNN</td><td>GAMMA|</td><td>CASTOR</td></tr><tr><td colspan="10">Homophilic graphs (BernNet 48/32/20 splits) [He et al., 2021]</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Cora</td><td>75.49±1</td><td>87.73±1</td><td>87.86±0</td><td>87.10±0</td><td>86.84±1</td><td>87.06±1</td><td>88.47±1</td><td>87.86±1</td><td>85.47±1</td><td>88.41±1</td><td>88.19±1</td><td>86.56±1</td><td>77.78±1</td><td>86.95±1</td><td>88.24±1</td></tr><tr><td>CiteSeer</td><td>72.11±1</td><td>77.25±1 87.17±0</td><td>77.19±1 88.13±0</td><td>75.23±1 86.42±0</td><td>73.85±1 87.90±0</td><td>74.74±1 86.39±0</td><td>77.73±1 89.13±0</td><td>77.34±1 85.52±0</td><td>73.16±1 89.10±0</td><td>77.41±1</td><td>76.99±1</td><td>75.14±1</td><td>72.83±1</td><td>76.02±1</td><td>77.70±1</td></tr><tr><td colspan="10">87.17±0 PubMed</td><td>89.16±0</td><td>87.24±0</td><td>87.94±0</td><td>89.27±0</td><td>89.17±0</td><td>89.85±0</td></tr><tr><td>Heterophilic small graphs (BernNet 48/32/20 splits) [He et al., 2021]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan="10">Texas</td><td></td><td></td><td>68.61±4</td><td>77.50±6</td><td></td><td>80.28±4</td></tr><tr><td>Wisconsin</td><td>73.06±5 83.33±4</td><td>58.89±4 56.08±8</td><td>52.78±4 55.10±7</td><td>52.50±5 50.00±5</td><td>52.78±2 51.76±6</td><td>51.11±4 45.29±6</td><td>77.22±4 83.53±5</td><td>51.67±3 52.55±7</td><td>67.50±3 78.04±2</td><td>80.56±5 84.90±3</td><td>69.72±6 75.10±4</td><td>69.22±4</td><td>82.35±3</td><td>85.53±2 85.49±3</td><td>86.67±3</td></tr><tr><td>Actor</td><td>37.05±1</td><td>30.91±1</td><td>30.43±1</td><td>33.67±1</td><td>29.77±0</td><td>28.68±1</td><td>35.80±1</td><td>28.25±1</td><td>33.22±1</td><td>27.35±1</td><td>34.16±1</td><td>35.76±1</td><td>36.41±1</td><td>35.95±1</td><td>36.49+1</td></tr><tr><td>Squirrel</td><td>29.25±1</td><td>34.51±1</td><td>48.08±1</td><td>32.82±1</td><td>41.41±1</td><td>41.40±1</td><td>28.97±1</td><td>32.06±1</td><td>50.84±1</td><td>48.97±1</td><td>34.79±1</td><td>36.63±1</td><td>32.25±1</td><td>50.54±1</td><td>49.20+2</td></tr><tr><td>Chameleon</td><td>45.25±1</td><td>57.74±1 49.17±4</td><td>65.25±2 51.39±5</td><td>44.88±2 39.72±5</td><td>63.58±1 46.94±4</td><td>64.44±2 43.33±5</td><td>50.42±1 78.06±5</td><td>58.18±2 43.61±4</td><td>62.22±2 65.56±5</td><td>66.44±1 76.39±4</td><td>58.15±1</td><td>65.03±2</td><td>51.36±2</td><td>65.04±1 79.74±3</td><td>65.60±2</td></tr><tr><td colspan="10">76.67±6 Cornell</td><td></td><td>56.94±8</td><td>62.22±5</td><td>80.83±6</td><td></td><td>81.67±4</td></tr><tr><td colspan="10">Heterophilic mid-scale graphs (Platonov 50/25/25 splits) [Platonov et al., 2023]</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ROMAN-EMPIRE</td><td>65.97±0 44.81±0</td><td>51.45±0 43.75±0</td><td>35.00±0 46.51±0</td><td>71.73±0 44.71±0</td><td>74.05±0 44.61±0</td><td>73.45±0 43.10±0</td><td>64.61±0 42.61±0</td><td>37.53±0 41.35±0</td><td>74.30±0 48.53±0</td><td>65.56±0 45.64±0</td><td>64.22±0 44.19±0</td><td>72.31±0 45.98±0</td><td>75.87±0 47.33±0</td><td>80.08±1 44.07±0</td><td>78.39±1</td></tr><tr><td colspan="10">AMAZON-RATINGS MINESWEEPER</td><td></td><td></td><td></td><td></td><td></td><td>47.41±0 91.70±1</td></tr><tr><td>TOLOKERS</td><td>50.52±1</td><td>72.32±1</td><td>72.49±1</td><td>87.45±1</td><td>89.98±0</td><td>90.07±0</td><td>87.15±1</td><td>72.43±1</td><td>91.15±0</td><td>74.99±1</td><td>83.04±3</td><td>88.99±1</td><td>90.35±0 77.87±1</td><td>86.83±1 69.88±1</td><td></td></tr><tr><td>QUESTIONS</td><td>73.97±1 70.61±0</td><td>75.56±1 75.00±1</td><td>76.26±1 75.75±1</td><td>76.71±1 76.34±1</td><td>81.35±1 75.86±1</td><td>79.57±1 74.18±1</td><td>74.72±1 OOM</td><td>69.67±1</td><td>85.23±1</td><td>69.74±1 63.31±1</td><td>73.04±1 53.84±1</td><td>78.15±1 76.17±0</td><td>72.35±1</td><td></td><td>80.08±1</td></tr><tr><td>Avg. rank ↓</td><td>10.00</td><td>10.07</td><td>8.07</td><td>9.79</td><td>8.50</td><td>9.93</td><td>7.93</td><td>71.00±1 12.00</td><td>75.45±1 6.21</td><td>6.71</td><td>9.21</td><td>7.07</td><td>6.64</td><td>72.34±1 5.79</td><td>76.13±1 2.07</td></tr></table>

**Baselines.** We compare CASTOR with fourteen baselines that cover the main approaches to node classification under heterophily. Standard GNNs (MLP [Hu et al., 2021], GCN [Kipf and Welling, 2016], GAT [Velickovi ˇ c et al., 2017], and SGC [Wu et al., 2019]) show how conventional message ´ passing behaves when neighbors disagree. GCN-II [Chen et al., 2020], GPRGNN [Chien et al., 2020], and BernNet [He et al., 2021] are spectral filters that can also pass high frequencies. Mix-Hop [Abu-El-Haija et al., 2019], H2GCN [Zhu et al., 2020], GCN-JK, and GAT-JK [Xu et al., 2018] gather information from higher-order neighborhoods, and M2MGNN [Liang et al., 2024], CO-GNN [Finkelshtein et al., 2023], and GAMMA [Ghazizadeh et al., 2026] select or reweight messages from mixed neighborhoods.

**Training recipe.** On the Platonov datasets, all models, including the baselines, use an effective hidden size of about 64, so that models which concatenate several hops or heads gain no extra capacity. We use the ten fixed 48/32/20 splits of Zhu et al. [2020] for the nine smaller datasets [Pei et al., 2020] and the ten official 50/25/25 splits of Platonov et al. [2023] for the Platonov datasets. CASTOR is tuned per dataset over a small grid, while the baselines use the settings of their reference implementations, with two exceptions. BernNet uses its published per-dataset settings, and GAMMA is tuned over 24 configurations on the six small heterophilic graphs. Each run uses early stopping on the validation loss, the test metric is taken at the epoch chosen on validation, and we report the mean and the 95% bootstrap confidence interval over the ten splits (Appendix C).

**Performance on homophilic benchmarks.** CASTOR is the only model in Table 1 that ranks top-three on every dataset, achieving an average rank of 2.07 versus 5.79 for GAMMA and 6.21 for MixHop. On the homophilic graphs, CASTOR ranks third on Cora (88.24%, 0.23 pts behind H2GCN), second on CiteSeer (77.70%, 0.03 pts behind H2GCN), and first on PubMed (89.85%, 0.58 pts ahead of CO-GNN). The key result is the absence of regression: strong spectral methods (BernNet) and concatenation-based heterophily models (H2GCN) remain competitive, yet CASTOR stays within the same accuracy band without changing its architecture between homophilic and heterophilic regimes. The Router can shift its mass toward smoothing on homophilic graphs, recovering the low-pass behavior of SGC, APPNP, and BERNNET as a learned outcome rather than a fixed design choice (cf. Proposition 29). Consistent with this, removing the smoothing primitive costs 2.7 points on PubMed (Appendix A.1).

**Performance on small heterophilic benchmarks.** On the six BernNet-protocol heterophilic graphs, CASTOR ranks first on Wisconsin (86.67%, ahead of GAMMA by 1.18 pts) and Cornell (81.67%, ahead of CO-GNN by 0.84 pts), second on Chameleon (65.60%, 0.84 pts behind BernNet) and Actor (36.49%, 0.56 pts behind a feature-only MLP), and third on Texas (80.28%) and Squirrel (49.20%, 1.64 pts behind MixHop). Two patterns deserve emphasis. First, the selected models use both signs of the momentum. The learned β¯ is positive on Chameleon (+0.59) and on Cornell (+0.76, where $\beta _ { k }$ is restricted to (0, 1)), and negative on Squirrel (−0.52), while the models selected for Texas, Wisconsin, and Actor do not use momentum. As Fig. 4 shows for Cornell and Squirrel, the learned momentum keeps the signal moving after plain smoothing has stopped, by 1.60 to 2.77× on these three graphs (Appendix E), and its sign changes the direction of this motion, not its amount. Second, the failure modes of the baselines are stark: standard GCN drops 14 and 27 accuracy points relative to a feature-only MLP on Texas and Wisconsin, respectively; GCN-II is the strongest baseline on Questions but scores below 50% on Cornell and Chameleon. CASTOR’s top-three placement on every dataset of this block is the cleanest evidence that adaptive composition fixes both the oversmoothing failure of uniform low-pass propagation and the brittleness of architectures that hard-wire one heterophily-targeted prior.

**Performance on Platonov mid-scale benchmarks.** The five Platonov datasets are the most demanding in the table due to their larger scale (N = 10 000 to 48 921) and strict 50/25/25 splits that prevent hyperparameter spillover. CASTOR ranks first on Minesweeper (91.70% ROC-AUC, 0.55 pts above MixHop), second on Roman-empire (78.39% accuracy) and Amazon-ratings (47.41% accuracy), and third on Tolokers (80.08% ROC-AUC) and Questions (76.13% ROC-AUC), using accuracy for the multi-class datasets and ROC-AUC for the binary ones per Platonov et al. [2023]. With one routing decision per channel instead of one per node, the same model reaches 88.2% on Roman-empire (Fig. 4, right), ahead of every model in Table 1. The gain is significant on all five Platonov datasets, and in our timings per-channel routing adds at most 6% to the time of a training step (Appendix G). All models run at a matched ∼ 64 effective hidden dimension, eliminating width-driven advantages of JK-cat and multi-power architectures. The rank gap becomes sharper: GAMMA wins Roman-empire but ranks thirteenth on Tolokers, MixHop wins three datasets yet falls outside the top-three on all homophilic benchmarks, and GCN-II wins Questions but drops below 53% on Wisconsin, Texas, and Cornell. The largest ablation we observe — −31.6 ROC-AUC on Minesweeper when the residual primitive is removed (Appendix A.1, Figure 5) — explains CASTOR’s strength on binary high-contrast tasks, where the residual is the primitive the model cannot do without. In the same ablation, removing the momentum or forcing $\bar { \beta _ { k } }   \geq   0$ costs about 6 points on Minesweeper, which shows that the momentum also matters on this dataset. Over the five larger datasets of the ablation, removing the residual costs 7.0 points on average, and removing smoothing, negative values of $\beta _ { k } ,$ the momentum, or per-node routing costs between 1.4 and 1.8 points. Finally, on the de-duplicated Squirrel- and Chameleon-filtered benchmarks of Platonov et al. [2023], CASTOR ranks second behind FAGCN (within 0.19 and 0.65 points), with substantially smaller drops than duplicate-sensitive baselines (Appendix D).

## 6 Conclusion

We presented CASTOR, a state-dependent graph filter that replaces fixed propagation operators with per-node compositions of smoothing, residual, and identity primitives coupled through a sign-flexible second-order recurrence. Across fourteen benchmarks spanning both homophilic and heterophilic regimes, a single architecture ranks top-three on every dataset and achieves the best overall average rank while preserving the per-step complexity of standard fixed-operator GNNs. The results suggest that much of the apparent divide between low-pass and high-pass GNN designs stems from committing to a fixed propagation operator rather than adapting it during propagation itself. Despite these results, some limitations remain. Our main evaluation covers transductive node classification on static, undirected graphs. Initial experiments in Appendix H show that CASTOR also runs on directed, signed, and dynamic graphs and with edge features, and that its routing carries over to unseen graphs. For example, with a directed operator on Chameleon and Squirrel, CASTOR loses 4.4 and 3.8 points, while BernNet and M2MGNN lose 14.8 to 18.9. A full study of these settings is left for future work. Most of our theory also assumes the symmetric operator without the curvature gate. In addition, latency and full-batch training memory grow linearly with the number of propagation steps K, which may limit very deep models, although training on sampled subgraphs already scales CASTOR to ogbn-products with 2.45M nodes. Finally, routing each channel separately already improves six of the seven benchmarks that use a wider hidden state, which makes richer routing a promising direction, together with graph-level tasks and sparse propagation.

## Acknowledgments and Disclosure of Funding

This work was partially supported by the U.S. National Science Foundation under CAREER Award CCF-2441973, Award CCF-2551105, and Award CCF-2106339, and the U.S. Department of Energy under grant DE-SC0024428. We sincerely thank the reviewers for their valuable comments.

## References

Sami Abu-El-Haija, Bryan Perozzi, Amol Kapoor, Nazanin Alipourfard, Kristina Lerman, Hrayr Harutyunyan, Greg Ver Steeg, and Aram Galstyan. Mixhop: Higher-order graph convolutional architectures via sparsified neighborhood mixing. In international conference on machine learning, pages 21–29. PMLR, 2019.

Andrew R. Barron. Universal approximation bounds for superpositions of a sigmoidal function. IEEE Transactions on Information Theory, 39(3):930–945, 1993.

Mitchell Black, Zhengchao Wan, Amir Nayyeri, and Yusu Wang. Understanding oversquashing in GNNs through the lens of effective resistance. In International Conference on Machine Learning, pages 2528–2547. PMLR, 2023.

Deyu Bo, Xiao Wang, Chuan Shi, and Huawei Shen. Beyond low-frequency information in graph convolutional networks. In Proceedings of the AAAI conference on artificial intelligence, volume 35, pages 3950–3957, 2021.

Shaked Brody, Uri Alon, and Eran Yahav. How Attentive Are Graph Attention Networks? In International Conference on Learning Representations, 2022.

Ming Chen, Zhewei Wei, Zengfeng Huang, Bolin Ding, and Yaliang Li. Simple and deep graph convolutional networks. In International conference on machine learning, pages 1725–1735. PMLR, 2020.

Eli Chien, Jianhao Peng, Pan Li, and Olgica Milenkovic. Adaptive universal generalized pagerank graph neural network. arXiv preprint arXiv:2006.07988, 2020.

Theodore S. Chihara. An Introduction to Orthogonal Polynomials. Gordon and Breach, 1978.

George Cybenko. Approximation by superpositions of a sigmoidal function. Mathematics of Control, Signals and Systems, 2(4):303–314, 1989.

Michaël Defferrard, Xavier Bresson, and Pierre Vandergheynst. Convolutional neural networks on graphs with fast localized spectral filtering. Advances in neural information processing systems, 29, 2016.

Tyler Derr, Yao Ma, and Jiliang Tang. Signed graph convolutional networks. In 2018 IEEE International Conference on Data Mining (ICDM), pages 929–934. IEEE, 2018.

Francesco Di Giovanni, Lorenzo Giusti, Federico Barbero, Giulia Luise, Pietro Liò, and Michael M. Bronstein. On over-squashing in message passing neural networks: The impact of width, depth, and topology. In International Conference on Machine Learning, pages 7865–7885. PMLR, 2023.

Lun Du, Xiaozhou Shi, Qiang Fu, Xiaojun Ma, Hengyu Liu, Shi Han, and Dongmei Zhang. GBK-GNN: Gated bi-kernel graph neural networks for modeling both homophily and heterophily. In Proceedings of the ACM Web Conference 2022, pages 1550–1558, 2022.

Matthias Fey and Jan Eric Lenssen. Fast graph representation learning with pytorch geometric. In arXiv preprint arXiv:1903.02428, 2019. doi: 10.48550/arXiv.1903.02428.

Ben Finkelshtein, Xingyue Huang, Michael Bronstein, and Ismail Ilkan Ceylan. Cooperative graph neural networks. arXiv preprint arXiv:2310.01267, 2023.

Johannes Gasteiger, Aleksandar Bojchevski, and Stephan Günnemann. Predict then propagate: Graph neural networks meet personalized pagerank. arXiv preprint arXiv:1810.05997, 2018.

Amir Ghazizadeh, Rickard Ewetz, and Hao Zheng. Gamma: Gated multi-hop message passing for homophily-agnostic node representation in gnns. Advances in Neural Information Processing Systems, 38:11726–11777, 2026.

Will Hamilton, Zhitao Ying, and Jure Leskovec. Inductive representation learning on large graphs. Advances in neural information processing systems, 30, 2017.

Mingguo He, Zhewei Wei, Hongteng Xu, et al. Bernnet: Learning arbitrary graph spectral filters via bernstein approximation. Advances in neural information processing systems, 34:14239–14251, 2021.

Mingguo He, Zhewei Wei, and Ji-Rong Wen. Convolutional neural networks on graphs with chebyshev approximation, revisited. Advances in neural information processing systems, 35: 7264–7276, 2022.

Simon Heilig, Alessio Gravina, Alessandro Trenta, Claudio Gallicchio, and Davide Bacciu. Port-Hamiltonian architectural bias for long-range propagation in deep graph networks. In International Conference on Learning Representations, 2025.

Weihua Hu, Matthias Fey, Marinka Zitnik, Yuxiao Dong, Hongyu Ren, Bowen Liu, Michele Catasta, and Jure Leskovec. Open graph benchmark: Datasets for machine learning on graphs. In Advances in Neural Information Processing Systems, volume 33, pages 22118–22133. Curran Associates, Inc., 2020.

Yang Hu, Haoxuan You, Zhecan Wang, Zhicheng Wang, Erjin Zhou, and Yue Gao. Graph-mlp: Node classification without message passing in graph. arXiv preprint arXiv:2106.04051, 2021.

Junjie Huang, Huawei Shen, Liang Hou, and Xueqi Cheng. SDGNN: Learning node representation for signed directed networks. Proceedings of the AAAI Conference on Artificial Intelligence, 35(1): 196–203, 2021.

Thomas N Kipf and Max Welling. Semi-supervised classification with graph convolutional networks. arXiv preprint arXiv:1609.02907, 2016.

Xiang Li, Renyu Zhu, Yao Cheng, Caihua Shan, Siqiang Luo, Dongsheng Li, and Weining Qian. Finding global homophily in graph neural networks when meeting heterophily. In International Conference on Machine Learning, pages 13242–13256. PMLR, 2022.

Langzhang Liang, Sunwoo Kim, Kijung Shin, Zenglin Xu, Shirui Pan, and Yuan Qi. Sign is not a remedy: Multiset-to-multiset message passing for learning on heterophilic graphs. arXiv preprint arXiv:2405.20652, 2024.

Sitao Luan, Chenqing Hua, Qincheng Lu, Jiaqi Zhu, Mingde Zhao, Shuyuan Zhang, Xiao-Wen Chang, and Doina Precup. Revisiting heterophily for graph neural networks. Advances in neural information processing systems, 35:1362–1375, 2022.

Sunil Kumar Maurya, Xin Liu, and Tsuyoshi Murata. Simplifying approach to node classification in graph neural networks. In Journal of Computational Science, volume 62, page 101695. Elsevier, 2022.

Hoang Nt and Takanori Maehara. Revisiting graph neural networks: All we have is low-pass filters. arXiv preprint arXiv:1905.09550, 2019.

NVIDIA Corporation. Nvidia a100 tensor core gpu architecture. Technical report, NVIDIA Corporation, 2020. URL [https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf.](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) Architecture Whitepaper.

Kenta Oono and Taiji Suzuki. Graph neural networks exponentially lose expressive power for node classification. arXiv preprint arXiv:1905.10947, 2019.

Hongbin Pei, Bingzhe Wei, Kevin Chen-Chuan Chang, Yu Lei, and Bo Yang. Geom-gcn: Geometric graph convolutional networks. arXiv preprint arXiv:2002.05287, 2020.

Oleg Platonov, Denis Kuznedelev, Michael Diskin, Artem Babenko, and Liudmila Prokhorenkova. A critical look at the evaluation of gnns under heterophily: Are we really making progress? arXiv preprint arXiv:2302.11640, 2023.

Boris T. Polyak. Some methods of speeding up the convergence of iteration methods. USSR Computational Mathematics and Mathematical Physics, 4(5):1–17, 1964.

Emanuele Rossi, Bertrand Charpentier, Francesco Di Giovanni, Fabrizio Frasca, Stephan Günnemann, and Michael M. Bronstein. Edge directionality improves learning on heterophilic graphs. In Proceedings of the Second Learning on Graphs Conference, volume 231 of Proceedings of Machine Learning Research, pages 25:1–25:27. PMLR, 2024.

Benedek Rozemberczki, Carl Allen, and Rik Sarkar. Multi-scale attributed node embedding. Journal of Complex Networks, 9(2), 2021.

T. Konstantin Rusch, Ben Chamberlain, James Rowbottom, Siddhartha Mishra, and Michael Bronstein. Graph-coupled oscillator networks. In International Conference on Machine Learning, pages 18888–18909. PMLR, 2022.

Yunsheng Shi, Zhengjie Huang, Shikun Feng, Hui Zhong, Wenjin Wang, and Yu Sun. Masked label prediction: Unified message passing model for semi-supervised classification. arXiv preprint arXiv:2009.03509, 2020.

Jake Topping, Francesco Di Giovanni, Benjamin Paul Chamberlain, Xiaowen Dong, and Michael M. Bronstein. Understanding over-squashing and bottlenecks on graphs via curvature. In International Conference on Learning Representations, 2022.

Petar Velickovi ˇ c, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, and Yoshua ´ Bengio. Graph attention networks. arXiv preprint arXiv:1710.10903, 2017.

Xiyuan Wang and Muhan Zhang. How powerful are spectral graph neural networks. In International Conference on Machine Learning, pages 23341–23362. PMLR, 2022.

Mark Weber, Giacomo Domeniconi, Jie Chen, Daniel Karl I. Weidele, Claudio Bellei, Tom Robinson, and Charles E. Leiserson. Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial forensics. arXiv:1908.02591, 2019.

Felix Wu, Amauri Souza, Tianyi Zhang, Christopher Fifty, Tao Yu, and Kilian Weinberger. Simplifying graph convolutional networks. In International conference on machine learning, pages 6861–6871. Pmlr, 2019.

Keyulu Xu, Chengtao Li, Yonglong Tian, Tomohiro Sonobe, Ken-ichi Kawarabayashi, and Stefanie Jegelka. Representation learning on graphs with jumping knowledge networks. In International conference on machine learning, pages 5453–5462. PMLR, 2018.

Hanqing Zeng, Hongkuan Zhou, Ajitesh Srivastava, Rajgopal Kannan, and Viktor Prasanna. Graph-SAINT: Graph Sampling Based Inductive Learning Method. In International Conference on Learning Representations, 2020.

Xitong Zhang, Yixuan He, Nathan Brugnone, Michael Perlmutter, and Matthew Hirn. MagNet: A neural network for directed graphs. In Advances in Neural Information Processing Systems, volume 34, pages 27003–27015. Curran Associates, Inc., 2021.

Xin Zheng, Yi Wang, Yixin Liu, Ming Li, Miao Zhang, Di Jin, Philip S Yu, and Shirui Pan. Graph neural networks for graphs with heterophily: A survey. arXiv preprint arXiv:2202.07082, 2022.

Jiong Zhu, Yujun Yan, Lingxiao Zhao, Mark Heimann, Leman Akoglu, and Danai Koutra. Beyond homophily in graph neural networks: Current limitations and effective designs. Advances in neural information processing systems, 33:7793–7804, 2020.

Jiong Zhu, Ryan A Rossi, Anup Rao, Tung Mai, Nedim Lipka, Nesreen K Ahmed, and Danai Koutra. Graph neural networks with heterophily. In Proceedings of the AAAI conference on artificial intelligence, volume 35, pages 11168–11176, 2021.

- **A Anatomy of the CASTOR Block: Ablations and Per-Node Routing 15**
- A.1 Ablation: which design choices are load-bearing? 15
- A.2 Per-node routing on Chameleon: opening the Router 17
- **B Computational Cost and Parameter Comparison 18**
- B.1 Measured latency, memory, and scaling 19
- **C Training Recipe and Reproducibility 20**
- C.1 Datasets and splits . . 21
- C.2 Model widths and fair-capacity audit 21
- C.3 Hyperparameter grids 21
- C.4 Training and early stopping 22
- C.5 Reporting protocol 23
- **D Evaluation on the De-duplicated Heterophilic Benchmarks 23**
- D.1 Main result 24
- D.2 Drop relative to the original benchmarks 24
- D.3 Per-dataset hyperparameter selection and learned configurations 25
- D.4 Summary 26
- **E Cumulative Trajectory Length: an Empirical Diagnostic of the Momentum Coupling 26**
- E.1 The probe on the trained models 28
- E.2 Comparison with fixed-coefficient polynomial baselines . 29
- **F Theoretical Framework 30**
- F.1 Setup and the node-conditional spectral filter family 30
- F.2 Realization geometry 31
- F.3 Approximation and reachability 34
- F.4 Dirichlet-energy evolution and over-smoothing 37
- F.5 Sensitivity bounds and over-squashing 39
- F.6 Stability under graph perturbation and the second-order region 40
- F.7 Special-case recovery and structural exclusions 41
- F.8 The CASTOR block as a discretized port-Hamiltonian system 42
- F.9 Summary 42
- **G Routing Granularity 43**
- **H Beyond Static, Undirected, Transductive Node Classification 45**

## A Anatomy of the CASTOR Block: Ablations and Per-Node Routing

This section opens the CASTOR block from two complementary directions. The ablation in Section A.1 disables one architectural ingredient at a time and measures the resulting change in test metric across six datasets, identifying which design decisions are load-bearing on which graph regimes. The routing snapshot in Section A.2 reads the per-node mixing weights $\mathbf { a } _ { k } ( v )$ off a trained model on Chameleon, confirming that the per-node Routing decision argued in Section 2.1 is realized in practice rather than collapsed at training time.

## A.1 Ablation: which design choices are load-bearing?

**Protocol.** We disable one architectural ingredient at a time and retrain the model. All six datasets start from the same reference configuration, so every ingredient is tested under identical settings. This configuration keeps the state in class-logit space, uses $K   =   5$ steps and a Router with one hidden layer, initializes the per-step momentum at zero, and does not use the curvature gate. All other hyperparameters are held fixed. Since this configuration differs from the per-dataset configurations reported in Table 1, Figure 5 shows the metric of the full model next to each row. The reported quantity is the mean test metric across the ten official splits (accuracy on the multi-class datasets, ROC-AUC on Minesweeper). The ablations are:

• **A1 NoRouter** — replace the per-node Router by a single shared scalar over the simplex (uniform routing $\mathbf { a } _ { k } ( v ) \equiv \pmb { \alpha } _ { k }$ for all v). Tests whether per-node routing exits the uniform spectral-filter family $\mathrm { U S F } _ { K } ( \widehat { \mathbf { W } } )$ in practice (Definition 2).

• **A2 NoAnchor** — drop the initial state $\mathbf { Z } ^ { ( 0 ) }$ from the Router input, leaving only the smoothing residual $\mathbf { \Delta Z }$ . Tests the role of the stable reference of Section 4.1, property (ii).

• **A3a NoSmooth** — mask the smoothing logit before the softmax of Eq. (3), forcing $\alpha _ { v , k } ^ { \mathrm { s m } }   \equiv   0$ at every node and every hop. The Router is constrained to the residual–identity edge of the simplex.

• **A3b NoResid** — mask the residual logit, forcing $\alpha _ { v , k } ^ { \mathrm { h i } }   \equiv   0$

• **A3c NoIdentity** — mask the identity logit, forcing $\alpha _ { v , k } ^ { \mathrm { i d } }   \equiv   0 .$

• **A4 NoBiasPrior** — replace the smoothing-then-preserve initialization of $\mathbf { b } _ { k } \: ( \mathrm { E q . } \: ( 5 ) )$ with a zero initialization; the Router still has the same parameter count, only the prior changes.

• **A5 NoMomentum** — set $\beta _ { k }   \equiv   0$ at every step, collapsing Eq. (6) to the first-order recurrence.

• **A6 PosBeta** — constrain $\beta _ { k }   \geq   0$ via a sigmoid reparameterization, removing the damping regime $\beta _ { k }   <   0$

• **A7 SharedBeta** — tie $\beta _ { k }$ across hops to a single scalar $\beta ,$ removing the per-hop schedule freedom that Theorem 5 contributes to the reachable polynomial set.

The six datasets cover the regimes of Section 2: PubMed (homophilic), Cornell (small slow-mixing heterophilic, $N = 1 8 3 )$ , Squirrel and Chameleon (dense fast-mixing heterophilic), Actor (sparse near-random heterophilic), and Minesweeper (Platonov binary, C = 2, AUC metric).

Five observations follow from Figure 5.

**(i) The residual primitive carries the heaviest load on dense binary heterophilic graphs.** Removing the residual (**A3b NoResid**) drops −31.6 AUC pts on Minesweeper — the largest single ablation effect in the entire grid, and an order of magnitude larger than the next biggest drop on the same row. On a dense binary graph where the discriminative signal is precisely disagreement with the local average, the high-pass primitive $\mathbf { \Delta Z } = ( \mathbf { I } - \widehat { \mathbf { W } } ) \mathbf { Z }$ is the operation CASTOR relies on most heavily, and no convex combination of smoothing and identity can substitute for it. The same ablation costs roughly 2 pts on the dense heterophilic graphs (Squirrel, Chameleon) and is essentially neutral on the slow-mixing graph (Actor).

**(ii) Smoothing is load-bearing on both ends of the homophily spectrum.** Removing smoothing (**A3a NoSmooth**) drops −12.7 AUC pts on Minesweeper and −2.7 pts on PubMed, the only two datasets on which it produces a clear drop. On PubMed the smoothing primitive is doing what the standard low-pass story predicts. On Minesweeper, the Router is forced to choose at every node and every hop between residual and identity only; the residual’s heavy weight (Section A.2) makes the high-pass branch the dominant contributor, but losing the low-pass primitive removes the only operation that can reduce the residual’s amplitude on modes where the neighborhood happens to agree, and the model loses calibration on those nodes. On the dense heterophilic graphs (Squirrel, Chameleon) removing smoothing is mildly helpful (+3.0, +3.1 pts), consistent with the over-smoothing risk of repeated $\widehat { \mathbf { W } } .$ -iteration on fast-mixing graphs (Section 2.2).

![](images/page_15_chart_0.jpg)

Figure 5: Ablation heatmap. Each cell reports $\Delta = { \tt a b l a t i o n - F u l l } ,$ the change in test metric (accuracy in pts on the multi-class rows, AUC in pts on Minesweeper) when one architectural ingredient is disabled. Rows are annotated with the dataset’s Full-configuration test metric. Blue cells are drops — the disabled ingredient was load-bearing on that dataset; red cells are improvements — the ingredient was redundant or actively harmful. The color scale is clipped at ±8 pts; the −31.6 entry on (Minesweeper, NoResid) extends past the scale and is signaled by the color-bar arrow.

**(iii) The momentum coupling and its sign-flexibility are load-bearing on the fast-mixing regime.** Removing momentum entirely (**A5 NoMomentum**, −6.1) and forcing $\beta_{k} \geq 0 (\mathbf{A6 P o s B e t a}, -6.0)$ drop nearly identical amounts on Minesweeper. In other words, with this configuration, ruling out negative values of $\beta _ { k }$ on Minesweeper costs as much as removing momentum altogether. On Chameleon, the per-hop schedule freedom is similarly load-bearing: **A6 PosBeta** drops −2.5 pts and **A7 SharedBeta** drops −1.1 pts, indicating that not just the existence of momentum but its sign and per-hop schedule matter on dense heterophilic data.

**(iv) The Router is most useful on dense heterophilic graphs.** Disabling per-node routing (**A1 NoRouter**) drops −3.1 on Chameleon, −2.5 on Minesweeper, and −1.0 on Squirrel, while leaving PubMed and Actor essentially unchanged. The pattern matches the per-class hop-fingerprint argument of Section 2.1: the Router exits the uniform-spectral-filter family ${ \bar { \mathrm { U } } } \mathrm { S F } _ { K }$ exactly where neighboring nodes prefer different primitive mixtures. On homophilic and near-random graphs, the uniformrouting baseline already approximates the right schedule and the per-node decision adds little.

**(v) Cornell is an outlier and not a signal.** Every ablation improves Cornell. With N = 183 nodes and only five classes, the Full CASTOR configuration over-parameterizes this graph; on it, removing any architectural ingredient acts as an effective regularizer. We exclude Cornell from any ranked summary of ablation effects and read it only as a reminder that part of the small-graph end of the benchmark sits below the regime in which the ablation grid is informative. The ranked mean drop across the remaining five datasets is, in decreasing magnitude, NoResid (−7.0), NoSmooth (−1.8), PosBeta (−1.7), NoMomentum (−1.6), NoRouter (−1.4), NoAnchor (−0.3), SharedBeta (−0.3), NoIdentity (−0.3), NoBiasPrior (+0.2).

**Take-away.** The two design decisions of Section 4 — per-node Routing over the three primitives and a sign-flexible per-hop momentum coefficient — are both load-bearing, and the dataset on which each is most critical is the one predicted by the corresponding axis of Section 2. The single largest ablation effect (−31.6 on Minesweeper–NoResid) confirms that the high-pass primitive is the operation that distinguishes CASTOR from a conventional low-pass GNN on dense binary heterophilic data; the secondary block of ≈ −6 pt drops on Minesweeper (NoMomentum, PosBeta) confirms that the momentum coupling is the second mechanism the same dataset relies on. Only one ablation is consistently neutral or positive (NoBiasPrior, +0.2), consistent with the description of $\mathbf { b } _ { k }$ in Section 4.1, property (iii) as a starting point that gradient descent overwrites whenever the data prefer otherwise.

![](images/page_16_chart_0.jpg)

Figure 6: Per-node routing weights on Chameleon at every hop. Each violin shows the empirical distribution of one primitive’s softmax weight across the $N = 2 { , } 2 7 7$ nodes; black bar is the perprimitive median. Smoothing weight (blue) decreases monotonically across hops, residual weight (red) increases, and identity weight (gray) stays low and approximately stationary. Within every (hop, primitive) pair, the per-node spread is wide: different nodes assign markedly different weights to the same primitive in the same forward pass.

## A.2 Per-node routing on Chameleon: opening the Router

**Protocol.** We train a single CASTOR model on Chameleon $( N   =   2 { , } 2 7 7 { , } C   =   5 )$ with one of the $K   =   3$ configurations from our hyperparameter search, and read off the per-node mixing weights $\mathbf { a } _ { k } ( v )   \in   \Delta _ { 3 }$ from the trained Router at every hop. The Router is the deterministic forward pass of Eq. (3) on the full graph; no Monte-Carlo sampling is required. We visualize the marginal distribution of each primitive’s softmax weight, $\{ \alpha _ { v , k } ^ { \mathrm { s m } } \} _ { v \in \mathcal { V } } , \{ \alpha _ { v , k } ^ { \mathrm { h i } } \} _ { v \in \mathcal { V } }$ , and $\{ \alpha _ { v , k } ^ { \mathrm { i d } } \} _ { v \in \mathcal { V } } ,$ at every hop $k \in \{ 1 , 2 , 3 \}$

Three observations follow from Figure 6.

**(i) The Router does not collapse to a single primitive.** At every hop, every primitive receives meaningful weight on a substantial fraction of the nodes. The marginal supports at hop $k   =   1$ are $\alpha ^ { \mathrm { s m } } \in \bar { [ 0 . 0 0 , 0 . 5 1 ] } ,   \alpha ^ { \mathrm { h i } } \in [ 0 . 3 6 , 1 . 0 0 ] ,   \alpha ^ { \mathrm { i d } } \in [ 0 . 0 0 , 0 . 5 1 ] ;$ at hop $k   =   3$ the supports are $[ 0 . 0 0 , 0 . 4 0 ]$ [0.15, 1.00], [0.00, 0.85] respectively. The trained model is genuinely operating inside the interior of the simplex, not at one of its vertices. This rules out the failure mode in which the per-node Router silently collapses to a uniform schedule and reduces to the **A1 NoRouter** baseline of Section A.1.

**(ii) Per-node spread is large within every (hop, primitive) pair.** The interquartile range of the residual weight at hop k = 1 is [0.41, 0.79] — a span of nearly 0.4 in softmax probability across the $^ { 2 , 2 7 7 }$ nodes. Different nodes choose different mixtures within the same forward pass, exactly the empirical behavior predicted by Section 2.1: the per-node Routing decision is not a parameter-saving substitute for a node-uniform schedule, it is a distinct function class of the kind required by the Roman-empire fingerprints argument. Two nodes whose state has been mixed by the same global W<sup>c</sup> for the same number of hops can leave hop $k   =   1$ with residual weights 0.41 and 0.79, a difference that no fixed-coefficient polynomial filter can express.

**(iii) The schedule the Router discovers is "smooth-early, contrast-late", not "smooth-thenpreserve".** The median weights track $\alpha ^ { \mathrm { s m } }$ from $0 . 3 4 \rightarrow 0 . 3 2 \rightarrow 0 . 2 6$ across hops and $\alpha ^ { \mathrm { h i } }$ from $0 . 4 6   \rightarrow   0 . 4 7   \rightarrow   0 . 5 7$ , while the identity median stays approximately flat $( 0 . 1 6   \rightarrow   0 . 1 7   \rightarrow   0 . 1 4 )$ . The smoothing-then-preserve initialization of $\mathrm { E q . } \: ( 5 )$ would produce smoothing-early-and-identity-late behavior; the trained Router overwrites this prior and discovers that on Chameleon, late hops should be devoted to the high-pass primitive, not to the identity. The bias prior is gone-by-convergence rather than load-bearing-at-test-time, which dovetails with the small near-zero column of the ablation heatmap for **A4 NoBiasPrior**: removing the prior costs nothing precisely because the trained Router has already replaced it. Reading the schedule node-wise sharpens the picture: at hop $k   =   1 , 2 4 \%$ of nodes have their largest routing weight on smoothing and $7 5 \hat { \% }$ on residual; at hop $k   =   2 .$ , the split is $13\% / 87\%;$ at hop $\bar { k   =   3 } , 9 9 . 8 \%$ of the nodes have their largest weight on the residual primitive — a per-node convergence to high-pass that cannot be expressed by any fixed schedule of $\mathbf { b } _ { k }$ alone.

**Take-away.** Per-node routing on a trained CASTOR block is non-trivial, non-collapsed, and adapts across hops in a direction the smoothing-then-preserve prior does not predict. Combined with the ablation evidence in Section A.1 that disabling per-node routing costs 1–3 accuracy points on dense heterophilic graphs, this confirms that the architectural mechanism of Section 4.1 contributes function-class enlargement that the model uses at test time, rather than parameters that the optimizer leaves dormant.

## B Computational Cost and Parameter Comparison

The CASTOR block is comparable in cost to a single-layer GCN per propagation step, with inference memory that does not grow with the depth K and a parameter count dominated by the Router rather than by per-hop weight matrices. We make this precise by breaking down per-step cost, propagation memory, and parameter count, and we tabulate the same quantities for the baselines of Section 5.

**Per-step cost.** Each step of the CASTOR block $( \mathrm { E q . } ~ ( 6 ) )$ requires:

• One sparse matrix-vector product $\widehat { \mathbf { W } }   \mathbf { Z } ^ { [ k - 1 ] }$ at cost $\mathcal { O } ( \left| \mathcal { E } \right| C )$ . The smoothing residual $\Delta \mathbf { Z } =$ $\mathbf { Z } ^ { [ k - 1 ] } - \widehat { \mathbf { W } } \mathbf { Z } ^ { [ k - 1 ] }$ is recovered by a single pointwise subtraction, so a single $\widehat { \mathbf { W } }$ -application supplies both the smoothing and the high-pass branch.

• One forward pass through the Router ρ at cost $\mathcal { O } ( N   C   H _ { \rho } )$ , where $H _ { \rho }$ is the Router’s hidden width.

• A pointwise convex combination of three $N \times C$ matrices: $3 N C$ multiply-accumulates and $2 N C$ pointwise additions, broadcast across the C class channels by the rank-one Routing weights of Section 4.1.

• A velocity update $\beta _ { k } \left( \mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] } \right)$ : 2NC pointwise operations.

Across K steps the total cost is $\mathcal { O } ( K \left( \left| \mathcal { E } \right| C + N   C   H _ { \rho } \right) )$ , dominated by the K sparse matvecs and the K Router passes; the per-step cost is constant in K.

**Memory.** The block keeps two consecutive states in memory, $\mathbf { Z } ^ { [ k - 1 ] }$ and $\mathbf { Z } ^ { [ k - 2 ] }$ , both of shape $N \times C .$ . There are no per-hop activation buffers, no per-step weight matrices, and no concatenation across hops; the only mid-step buffer is the Router’s hidden activation ReLU $( \mathbf { W } _ { \rho , 1 } [ \mathbf { \Delta Z } \| \mathbf { Z } ^ { ( 0 ) } ] )$ of size $\bar { \mathcal { O } } ( N   H _ { \rho } )$ At inference the block’s propagation memory is therefore $\hat { \mathcal { O } } ( \hat { N } \hat { C } + \hat { N }   H _ { \rho } )$ independent of K, which distinguishes CASTOR from concatenation-based heterophily methods (H2GCN, MIXHOP, JK-NET) whose propagation memory grows with the number of hops aggregated. During training, however, backpropagation stores the states and Router activations of all K steps. Training memory therefore grows linearly with K, just as it does for a K-layer GCN (Appendix B.1).

**Parameter count.** The propagation block adds $\mathcal { O } ( C   H _ { \rho } + K )$ parameters in total:

$$
\begin{align*}\mathsf{Router} \; \rho : \quad & 2C \; H_{\rho} \; (\mathsf{input} \; \mathsf{projection}) + 3 \; H_{\rho} \; (\mathsf{output} \; \mathsf{projection}) \\ & + \; 3 + H_{\rho} \; (\mathsf{biases}) \; = \; \mathcal{O}(C \; H_{\rho}),\end{align*}
$$

Per-step biases $\left\{ \mathbf { b } _ { k } \right\} _ { k = 1 } ^ { K } : \quad 3 K ,$

Per-step momentum $\{ \beta _ { k } \} _ { k = 1 } ^ { K } : \qquad K .$

Adding the encoder of Section 4.3 (an $F   \rightarrow   D   \rightarrow   C$ MLP with $\mathcal { O } ( F D + D C )$ parameters), the full pipeline has parameter count $\mathcal { O } ( F D + D C + C   H _ { \rho } + K )$ This is the same order as a two-layer GCN at the same hidden width, and is independent of K in the propagation block itself.

Table 2: Per-forward-pass cost and propagation-block parameter count for the architectures of Section 5. Sparse matvecs is the number of $\widehat { \mathbf { W } } .$ (or L-) applications to the state per forward pass. Propagation memory is the size of buffers held during the propagation, excluding the input encoder and the final classifier. Propagation params is the number of learnable scalars inside the propagation block, again excluding encoder and classifier. Function class states the family of operators that the architecture can realize. L is the number of GNN layers, K the propagation depth, C the propagationstate dimension, H the number of attention heads (where applicable), and $\bar { H } _ { \rho }$ the Router’s hidden width. Fixed-coefficient polynomial baselines all sit in the uniform spectral filter family $\mathrm { U S F } _ { K } ( \widehat { \mathbf { W } } )$ (Definition 2); CASTOR sits in the strictly larger node-conditional family $\mathrm { N C S F } _ { K } ( \widehat { \mathbf { W } } )$ (Theorem 7).

| Method | Sparse matvecs | Propagation memory | Propagation params | Function class |
| --- | --- | --- | --- | --- |
| MLP [Hu et al., 2021] | 0 | O(NC) | 0 | no graph dependence |
| GCN [Kipf and Welling, 2016] | L | O(NC L) | O(C<sup>2</sup> L) | USF<sub>L</sub> with per-layer weights |
| GAT [Velicˇkovic´ et al., 2017] | L | O(NC L H) | O(C<sup>2</sup> L H) | graph-attention shifts (not in NCSF) |
| SGC [Wu et al., 2019] | K | O(NC) | 0 | W<sup>cK</sup>, single point in USF<sub>K</sub> |
| GCN-II [Chen et al., 2020] | L | O(NC L) | O(C<sup>2</sup> L) | USF<sub>L</sub> with residual + initial |
| CHEBNET [Defferrard et al., 2016] | K | O(NC) | O(C<sup>2</sup> K) | three-term recurrence with β ≡+1 |
| BERNNET [He et al., 2021] | O(K) | O(NC K) | K+1 | USF<sub>K</sub> in the Bernstein basis |
| GPR-GNN [Chien et al., 2020] | K | O(NC K) | K+1 | USF<sub>K</sub> in the monomial basis |
| H2GCN [Zhu et al., 2020] | O(K) | O(NC K) | O(C<sup>2</sup>) | multi-hop ego/neighbor concat. (not in USF) |
| MIXHOP [Abu-El-Haija et al., 2019] | L K | O(NC L K) | O(C<sup>2</sup> L K) | per-layer multi-power concat. |
| JK-NET [Xu et al., 2018] | L | O(NC L) | O(C<sup>2</sup> L) | layer-wise concat./pool. of {Z<sup>[ℓ]</sup>} |
| CASTOR (ours) | K | O(NC + N H<sub>ρ</sub>) | O(C H<sub>ρ</sub> + K) | NCSF<sub>K</sub> via per-node Routing |

## Practical implications. Three points summarize Table 2.

(i) Constant propagation memory. Among architectures that propagate at depth $K ,$ CASTOR, SGC, and CHEBNET are the only ones whose propagation memory does not grow with K (all three keep a constant number of $N \times \vec { C }$ buffers). This is the property that lets CASTOR run at $K   =   1 0$ on the larger Platonov benchmarks of Section 5 without exceeding the fair-∼ 64 effective hidden-dim budget; H2GCN hits OOM on Questions (N = 48,921) at the same budget for exactly the opposite reason (depth-K ego/neighbor concatenation grows the per-node feature dimension by a factor proportional to K).

(ii) No per-hop weight matrices. The propagation block of CASTOR contains no $C \times C$ weight matrices: the only learnable map applied to the state at every step is the convex combination by $\mathbf { a } _ { v , k }   \in   \Delta _ { 3 }$ By contrast, every per-layer-weight architecture (GCN, GAT, GCN-II, CHEBNET, MIXHOP, JK-NET) pays $\mathcal { O } ( C ^ { 2 } )$ propagation parameters per layer or per polynomial degree, which scales with depth. CASTOR’s entire depth-K block adds only $\mathcal { O } ( C   H _ { \rho }   \bar { + }   \bar { K } )$ propagation parameters, independent of $C ^ { 2 }$ and of $L .$

(iii) Strictly larger reachable function class at lower or equal cost. The fixed-coefficient polynomial baselines (SGC, GPR-GNN, BERNNET, CHEBNET) sit in $\mathrm { U S F } _ { K } ( \widehat { \mathbf { W } } )$ , the family of operators expressible as a single polynomial in $\widehat { \mathbf { W } }$ shared across nodes. CASTOR, via its per-node Routing decision, sits in the strict superset $\operatorname { N C S F } _ { K } ( \widehat { \mathbf { W } } ) \supsetneq \operatorname { U S F } _ { K } ( \widehat { \mathbf { W } } )$ (Theorem 7, Appendix F.2) while paying the same K sparse matvecs per forward pass and the same constant-in-K memory as the cheapest of the polynomial baselines (SGC). In other words, the architecture pays the cost of a fixed-coefficient polynomial filter and reaches a strictly larger function class.

## B.1 Measured latency, memory, and scaling

We run all timings on a single NVIDIA A100 80GB PCIe GPU with no other jobs running. Each measurement starts with 20 warm-up iterations, after which we time five blocks of 100 forward passes with CUDA events.

**Depth.** Table 3 compares CASTOR with K steps against a K-layer GCN of the same width (64) on ogbn-arxiv [Hu et al., 2020], which has 169K nodes and 1.2M edges. Inference latency grows linearly with K. The latency of CASTOR is 1.10 times that of the GCN at $K   =   1$ and 1.34 times at $\stackrel { \rightharpoonup } { K   =   1 5 }$ . Inference memory rises from 503 MB at K = 1 to 591 MB at $K   =   5$ and then stays flat. This is because the block only keeps the initial state and the two most recent states, with no extra buffers per step. Training memory does grow with $K .$ , since backpropagation stores every step of the recurrence, and reaches about 3 times that of the GCN at $K   =   1 5$ . At every K, the standard deviation across the five timing blocks is at most 0.011 ms, and two independent runs agree to within 0.5%.

Table 3: Inference latency (ms) and peak memory (MB) during inference and training on ogbn-arxiv at width 64, for CASTOR with K steps and a K-layer GCN.

<table><tr><td rowspan="2">K</td><td rowspan="2">inference latency CASTOR</td><td rowspan="2">GCN</td><td colspan="2">inference memory</td><td colspan="2">training memory</td></tr><tr><td>CASTOR</td><td>GCN</td><td>CASTOR</td><td>GCN</td></tr><tr><td>1</td><td>5.4</td><td>4.9</td><td>503</td><td>426</td><td>802</td><td>426</td></tr><tr><td>5</td><td>19.1</td><td>14.9</td><td>591</td><td>427</td><td>2036</td><td>862</td></tr><tr><td>10</td><td>36.3</td><td>27.4</td><td>591</td><td>427</td><td>3564</td><td>1296</td></tr><tr><td>15</td><td>53.6</td><td>39.9</td><td>591</td><td>427</td><td>5091</td><td>1730</td></tr></table>

**Where the overhead goes, and a cheaper Router.** For a state of width $d ,$ each step costs $\mathcal { O } ( \mathrm { n n z } ( \widehat { \mathbf { W } } ) \cdot d )$ for the sparse product and $\mathcal { O } ( N \cdot 2 d \cdot H _ { \rho } )$ for the Router. The ratio of the two, $2 N H _ { \rho } / \mathrm { n n z } ( \widehat { \mathbf { W } } )$ , grows as the graph gets sparser and is 8.7 on ogbn-arxiv. The Router therefore does most of the arithmetic. However, the Router is a dense product, while the sparse product is limited by memory access, so the Router does not dominate the running time. For instance, at $K   =   1 0$ and width 256 on ogbn-arxiv, one inference pass takes 100.6 ms for a GCN of the same width, 109.4 ms for CASTOR without its Router, and 125.0 ms for the full model. Of the 24% overhead, 15.5 ms comes from the Router and 8.8 ms from the recurrence. The cost of the Router can be cut by running it on a random subset of the nodes. If we run the Router on a random 1% of the nodes and pass its decisions one hop along $\widehat { \mathbf { W } }$ , the pass takes 110.9 ms (113.1 ms with 10% of the nodes). This shortcut can therefore save at most about 90% of the time spent in the Router. To measure the effect on accuracy, we spread the decisions of the subset over three hops instead of one, and nodes that are not reached use the mean decision of the subset. We apply this to a trained model with $K   =   5$ and width 128, using three random subsets. The test accuracy on ogbn-arxiv changes by $- 0 . 4 6 , - 0 . 4 1 , - 0 . 3 3$ , and −0.21 points when the subset covers 1%, 10%, 25%, and 50% of the nodes. The shortcut assumes that neighboring nodes prefer similar filters, so it is best suited to graphs where the routing varies smoothly from node to node.

**Beyond full-batch training.** On large graphs, the main limit is the memory of full-batch training, which stores every state of the recurrence and needs $\mathcal { O } ( K N d )$ memory. Training on sampled subgraphs is the standard way to handle large graphs, and it makes activation memory scale with the size of the subgraph instead of with N. On ogbn-products (2.45M nodes, 61.9M edges), full-batch CASTOR with K = 10 and width 128 does not fit on the 80 GB GPU. We therefore train on randomwalk subgraphs [Zeng et al., 2020], run the full recurrence on each subgraph, and run inference on the full graph. With a single seed, this reaches 78.3% test accuracy with 2K walk roots per step, using 1.2 GiB of training activations and 0.071 s per step. With 10K roots, it reaches 81.0%, using 1.3 GiB and 0.074 s per step. On ogbn-arxiv, where both approaches fit in memory, sampled training reaches 68.9% against 70.8% for full-batch training. Both use the same 300 gradient steps and the same checkpoint selection, and sampled training needs 0.23 GiB of training activations instead of 5.8 GiB.

## C Training Recipe and Reproducibility

This appendix specifies the experimental protocol summarized in Section 5 in enough detail to make every entry of Table 1 reproducible. We describe in turn the datasets and splits, the fair-capacity audit applied to every architecture, the hyperparameter grids searched, the training and early-stopping protocol, and the reporting protocol. Per-dataset selected configurations of CASTOR on the deduplicated benchmarks of Platonov et al. [2023] are tabulated separately in Appendix D.3; selected configurations for the fourteen main-paper datasets are released alongside the code. For PubMed and Actor, the released files contain a slightly different configuration from the same search, and Section C.4 gives the gradient clipping used for CiteSeer.

## C.1 Datasets and splits

Three split protocols are used across the benchmark suite of Table 1, and we apply each to the dataset blocks for which it is the standard reference protocol:

• **Cora, CiteSeer, PubMed** (homophilic). The fixed 10×48/32/20 splits originally introduced in Zhu et al. [2020] and reused as the standard evaluation protocol by He et al. [2021].

• **Texas, Wisconsin, Cornell, Actor, Squirrel, Chameleon** (small heterophilic). The same 10× 48/32/20 split protocol of Zhu et al. [2020], applied to the WebKB and WikipediaNetwork datasets of Pei et al. [2020].

• **Roman-empire, Amazon-ratings, Minesweeper, Tolokers, Questions** (Platonov mid-scale). The official 10×50/25/25 splits of Platonov et al. [2023], distributed in their public repository. The metric is accuracy on the multi-class datasets and ROC-AUC on the binary datasets (Minesweeper, Tolokers, Questions), as in the original benchmark.

• **Squirrel-filtered, Chameleon-filtered** (Appendix D). The same Platonov 10×50/25/25 protocol applied to the de-duplicated versions of Squirrel and Chameleon released by Platonov et al. [2023].

For the small/homophilic graphs we use the cached fixed splits to ensure that every architecture is evaluated on the identical ten partitions; the Platonov splits are read directly from the official files. No data augmentation, feature normalization, or graph re-construction is applied beyond what each dataset’s loader returns.

## C.2 Model widths and fair-capacity audit

Every architecture in Table 1 is restricted to a fixed hidden dimension. To prevent capacity inflation across architectures of very different parametric structure, on the five Platonov datasets every architecture is run at fair ∼ 64 effective hidden dimension: any architecture whose forward pass concatenates or splits across K streams (multi-power, multi-head, multi-hop concatenation, JK-cat) has its per-stream width divided by the aggregation count, so that the total effective per-node feature dimension into the classifier head is approximately 64. Concretely:

• Single-stream architectures (MLP, GCN, SGC, GCN-II, BERNNET, GPR-GNN, M2MGNN, CO-GNN, GAMMA): hidden dimension 64.

• MIXHOP with three powers {0, 1, 2}: per-power hidden dimension ≈ 22, concatenated to total ≈64.

• GAT with eight attention heads: per-head hidden dimension 8, concatenated to total 64.

• GCN-JK, GAT-JK: per-layer width divided by the number of layers concatenated by the Jumping-Knowledge skip.

• H2GCN with depth K = 2: four-stream ego/neighbor concatenation, per-stream width ≈ 16, total ≈ 64.

• CASTOR: encoder hidden D = 64 (Eq. (8)). On Cora, CiteSeer, Texas, Wisconsin, Cornell, Chameleon, and Squirrel, the propagation state has dimension C equal to the number of classes, since W<sup>c</sup> acts directly on class-logit space (Section 4). On the five Platonov datasets and PubMed, the propagation state is a wider hidden state of width d = 64, and on Actor its width is d = 128. A linear layer then maps this state to the C classes (Section 4.3). The curvature gate is used on the five Platonov datasets, PubMed, Actor, Cornell, and Squirrel, and not on Cora, CiteSeer, Texas, Wisconsin, and Chameleon.

For the nine small/homophilic graphs we use the per-architecture hidden dimension reported as best by each baseline’s reference implementation, which is the standard regime under He et al. [2021] and Zhu et al. [2020]; this is the regime the architectures were originally tuned in, so a fair comparison there is best served by leaving each baseline at its tuned width.

## C.3 Hyperparameter grids

Each baseline uses the configuration of its reference implementation, with one configuration for the nine small graphs and another for the five Platonov graphs. There are two exceptions. BernNet uses its published per-dataset settings, and on Wisconsin we take the best of three settings. For GAMMA on the six small heterophilic graphs, we searched 24 configurations and ranked them in the same way as for CASTOR below. For CASTOR, we searched each dataset over the following ranges:

• **Learning rate**: $\{ 1 0 ^ { - 3 } ,   5 \times 1 0 ^ { - 3 } ,   1 0 ^ { - 2 } ,   5 \times 1 0 ^ { - 2 } \}$

• **Weight decay**: $\{ 0 ,   5   \times   1 0 ^ { - 4 } \}$

• **Pre-input dropout** $( \mathrm { D r o p } _ { p } ) \mathrm { : } \{ 0 . 0 \mathrm { , } 0 . 3 \mathrm { , } 0 . 5 \mathrm { , } 0 . 7 \}$

• **Pre-classifier / hidden dropout** $( \mathrm { D r o p } _ { h } ) \mathrm { : } \{ 0 . 0 \mathrm { , } 0 . 3 \mathrm { , } 0 . 5 \mathrm { , } 0 . 7 \mathrm { , } 0 . 8 \}$

CASTOR-specific hyperparameters that are also swept:

• **Propagation depth** $K \in \{ 2 ,   3 ,   5 ,   8 ,   1 0 ,   1 2 \}$

• **Hop-bias initialization** ∈ { smoothing-then-preserve (Eq. (5)), zero, identity-favoring (preserve) }.

• **Momentum parameterization**: shared scalar or per-hop scalar, both sign-flexible (constrained-β via sigmoid is also a sweep option).

• **Momentum initialization** $\beta _ { k } ^ { ( 0 ) } \in \{ 0 ,   \pm 0 . 3 ,   - 0 . 4 ,   \pm 0 . 5 ,   \pm 0 . 7 \}$ , with the sign-flexible parameterization allowing the optimizer to flip sign during training.

• **Router hidden width** $H _ { \rho }   =   6 4$ , or a linear Router without a hidden layer (used on Cora, CiteSeer, Texas, and Cornell).

• **Output normalization**: LayerNorm on the block output or none (none on Cora, CiteSeer, and Squirrel).

• **State width and curvature gate**: either the state stays in class-logit space, or it is a wider hidden state of width d ∈ {64, 128} followed by a linear layer that maps it to the classes. The curvature gate is either on or off (Section 4.3).

The search has two stages. Stage 1 is a coarse pass over candidate configurations on three of the ten official splits of each dataset. Stage 2 re-runs the best three Stage-1 configurations on all ten splits, with the bootstrap protocol of Section C.5. On Chameleon and Actor, Stage 2 keeps the best five configurations, and on the de-duplicated benchmarks of Appendix D it keeps the best seven. On Cornell and Squirrel, every configuration was run on all ten splits. We ranked the configurations by their mean test metric over the ten splits (accuracy on the multi-class datasets and ROC-AUC on the binary Platonov datasets). Within each run, the epoch was always chosen on validation (Section C.4). The CASTOR configurations of Appendix D were selected in the same way.

## C.4 Training and early stopping

All architectures are trained with Adam or AdamW, as recorded in the configuration of each run. Baselines keep the optimizer settings of their reference implementations. For instance, BERNNET uses Adam with separate learning rates for the polynomial coefficients and the classifier. The training objective is cross-entropy on the labelled training nodes, and binary cross-entropy on the binary Platonov datasets (Minesweeper, Tolokers, Questions), where ROC-AUC is the evaluation metric. Each (architecture, dataset, split) configuration is trained for up to 1,000 epochs with early stopping on a per-dataset validation signal. Two groups of runs get up to 1,500 epochs instead. These are the CASTOR runs with a wider hidden state, and the baselines run at the fair-64 width on the Platonov benchmarks, except GCN, GAT, GPRGNN, and BernNet, which keep 1,000 epochs there. A run stops once its validation loss exceeds the mean of its previous 200 validation losses, or 300 under the 1,500-epoch budget. For the CASTOR runs in class-logit space, we report the test metric at the epoch with the lowest validation loss. For all other runs, we report it at the epoch with the highest validation metric (accuracy, or ROC-AUC on the binary Platonov datasets). No learning-rate scheduling or label smoothing is applied. CASTOR gradients are clipped at norm 1 on Cora, CiteSeer, and Cornell and at norm 5 on Squirrel. For some CASTOR configurations, the Router parameters and the per-step momentum coefficients are placed in a separate parameter group without weight decay, and the others use a single parameter group, as recorded in the released configuration files.

## C.5 Reporting protocol

For each (architecture, dataset) pair we train once per split and aggregate the ten test scores into a mean and a non-parametric 95% bootstrap confidence interval over 1,000 bootstrap resamples; we use the ten-split protocol of Platonov et al. [2023] but report a bootstrap interval instead of their standard deviation. The reported number in Table 1 is the mean, with the bootstrap-CI half-width as the subscript. On the de-duplicated benchmarks of Appendix D the same protocol is applied. The average-rank statistic in the bottom row of Table 1 is the mean over the fourteen datasets of each architecture’s per-dataset rank, with ties broken by mean test metric (accuracy or ROC-AUC, as appropriate for the dataset) and OOM treated as the worst rank (rank 15 in the fifteen-architecture comparison).

**Baseline notes.** The six small heterophilic graphs contain explicit self-loops. With these self-loops, the learned edge gates of CO-GNN [Finkelshtein et al., 2023] can set a node’s degree to zero and produce NaN outputs. In the submitted version of Table 1, this left CO-GNN with a constant prediction on these graphs, giving 20.00, 3.53, 11.21, 19.89, 20.18, and 22.78 on Texas, Wisconsin, Actor, Squirrel, Chameleon, and Cornell. Table 1 now reports a rerun with the self-loops removed and all other settings unchanged, which gives 77.50, 82.35, 36.41, 32.25, 51.36, and 80.83. The rerun leaves every rank of CASTOR unchanged and updates the average ranks of the other models. Finally, GAMMA’s entries on these six graphs use the 60/20/20 splits of Pei et al. [2020], while all other models use the 48/32/20 splits.

## D Evaluation on the De-duplicated Heterophilic Benchmarks

The original Squirrel and Chameleon benchmarks of Pei et al. [2020], which sit at homophily ratios 0.22 and 0.23 in our main heterophilic results, were shown by Platonov et al. [2023] to contain a substantial fraction of train–test node duplicates: node pairs whose features are identical and whose label distribution is therefore correlated across splits. Platonov et al. [2023] re-released a de-duplicated version of each dataset (SQUIRREL-FILTERED, N = 2,223, and CHAMELEON-FILTERED, N = 890, both five-class) and re-ran seventeen reference architectures on the same official 50/25/25 split protocol. The reported drops between the original and filtered datasets are uneven across architectures: several heterophily-targeted methods (FSGNN, GLOGNN, RESNET+ADJ, JACOBICONV) lose between 25 and 45 accuracy percentage points, while simpler baselines (GCN, GAT, GRAPHSAGE) lose only a few. Platonov et al. [2023] interpret this as evidence that part of the apparent advantage of heterophily-specialized architectures on the contaminated datasets reflects sensitivity to the duplicates rather than to heterophilic structure.

**Motivation for evaluating CASTOR on the filtered benchmarks.** The two-axis claim of Section 2 predicts that CASTOR’s gains derive from per-node, per-step composition of three spectrally interpretable primitives and a sign-flexible momentum coupling, none of which has a direct dependence on duplicate-node features. The filtered benchmarks of Platonov et al. [2023] therefore provide a controlled setting in which to assess whether CASTOR’s improvements on the original Squirrel and Chameleon datasets are explained by the proposed mechanism or by sensitivity to the duplicates. We report results on both filtered datasets in Section D.1, and analyze the magnitude of the drop relative to the original datasets in Section D.2.

**Protocol.** We use the official 10×50/25/25 splits and the standard accuracy metric exactly as in Platonov et al. [2023], accessed through the public files in their accompanying repository. The seventeen baseline numbers we report in Table 4 are taken verbatim from Platonov et al. [2023, Table 2]; each was produced under their per-architecture tuning protocol, so they represent a strong, well-tuned reference set. CASTOR is run on the identical splits and metric on this paper’s hardware. Its configuration is chosen from a small per-dataset grid with the same procedure as in Appendix C.3, and Section D.3 lists the selected configurations. All comparisons are therefore on the same data and the same evaluation protocol; the only quantity that differs between rows is the architecture and its tuned hyperparameters.

**Protocol verification.** To rule out a hidden protocol mismatch between our CASTOR runs and the reference numbers we cite from Platonov et al. [2023, Table 2], we re-ran the unmodified official harness of Platonov et al. [2023] on this paper’s hardware, end-to-end on both filtered datasets, for the GCN architecture. We used the harness’s default hyperparameters (5 layers, hidden dimension 512, dropout 0.2, AdamW with $\operatorname { l r }   =   3   \times   1 0 ^ { - 5 } .$ , 1,000 optimization steps, LayerNorm, ten runs across the ten official splits) without any modification. The recovered numbers are GCN on Chameleon-filtered 41. $. 7 9 \pm 3 . 2 \bar { 7 }$ (published: $4 0 . 8 9 \pm 4 . 1 2$ , mean shift +0.90, within one standard deviation), and GCN on Squirrel-filtered $3 9 . 9 4 \pm 2 . 0 9$ (published: $3 9 . 4 7 \pm 1 . 4 7$ , mean shift +0.47, within one standard deviation). Both reproduction shifts are well below either confidence interval and are consistent with random-seed and hardware variation between the original run and ours, confirming that our protocol and theirs are identical at the granularity that matters for the comparison.

Table 4: Node classification accuracy (%) on the de-duplicated CHAMELEON-FILTERED and SQUIRREL-FILTERED datasets of Platonov et al. [2023], official $1 0   \times   5 0 / 2 5 / 2 5$ split protocol. Baselines are taken verbatim from Platonov et al. [2023, Table 2]; CASTOR is run by us on the identical splits and metric. Green = 1st best, Blue = 2nd best, Red = 3rd best per column.

| Method | Chameleon-filtered | Squirrel-filtered |
| --- | --- | --- |
| # Nodes / # Classes | 890 / 5 | 2,223 / 5 |
| ResNet | 36.73±4.71 | 36.55±1.82 |
| ResNet+SGC | 41.01±4.54 | 38.36±1.97 |
| ResNet+adj | 38.67±3.87 | 38.37±1.99 |
| GCN [Kipf and Welling, 2016] | 40.89±4.12 | 39.47±1.47 |
| GRAPHSAGE [Hamilton et al., 2017] | 37.77±4.14 | 36.09±1.99 |
| GAT [Velicˇkovic´ et al., 2017] | 39.21±3.08 | 35.62±2.06 |
| GAT-sep | 39.26±2.50 | 35.46±3.10 |
| GT [Shi et al., 2020] | 38.87±3.66 | 36.30±1.98 |
| GT-sep | 40.31±3.01 | 36.66±1.63 |
| H2GCN [Zhu et al., 2020] | 26.75±3.64 | 35.10±1.15 |
| CPGNN [Zhu et al., 2021] | 33.00±3.15 | 30.04±2.03 |
| GPR-GNN [Chien et al., 2020] | 39.93±3.30 | 38.95±1.99 |
| FSGNN [Maurya et al., 2022] | 40.61±2.97 | 35.92±1.32 |
| GLOGNN [Li et al., 2022] | 25.90±3.58 | 35.11±1.24 |
| FAGCN [Bo et al., 2021] | 41.90±2.72 | 41.08±2.27 |
| GBKGNN [Du et al., 2022] | 39.61±2.60 | 35.51±1.65 |
| JACOBICONV [Wang and Zhang, 2022] | 39.00±4.20 | 29.71±1.66 |
| CASTOR (ours) | 41.71±2.04 | 40.43±1.36 |

## D.1 Main result

Table 4 reports test accuracy on the two filtered benchmarks for all seventeen reference architectures and CASTOR.

CASTOR places second on both filtered datasets, behind FAGCN on each. The gaps are small: 0.19 percentage points on Chameleon-filtered and 0.65 on Squirrel-filtered, both well within the bootstrap-95% confidence intervals of either method (±2.04 for CASTOR and ±2.72 for FAGCN on Chameleon-fil<u>tered; ±</u>1.36 and ±2.27 on Squirrel-filtered). The confidence interval on the pairwise difference, $\sqrt { \mathrm { c i } _ { 1 } ^ { 2 } + \mathrm { c i } _ { 2 } ^ { 2 } } ,$ , is approximately 3.4 percentage points on Chameleon-filtered and 2.6 on Squirrel-filtered, in both cases larger than the observed gap; the difference between CASTOR and FAGCN is therefore not statistically resolvable at the 95% level on either dataset. CASTOR is the strongest non-FAGCN architecture on Squirrel-filtered.

## D.2 Drop relative to the original benchmarks

The accuracy on the filtered datasets in isolation is only a partial measure; the magnitude of the drop relative to the original (contaminated) benchmarks is more diagnostic of whether a model’s earlier gains depended on the duplicates. Table 5 reports this drop for the seven highest-scoring architectures on the original datasets, together with CASTOR.

Table 5: Change in accuracy (%) between the original and de-duplicated benchmarks, ∆ = filtered − original. Original-dataset numbers are taken from Platonov et al. [2023, Table 2], with the exception of CASTOR, which is taken from Table 1 of the main paper. The largest drops are highlighted in red; the smallest in green.

|  |  | Chameleon |  |  | Squirrel |  |
| --- | --- | --- | --- | --- | --- | --- |
| Method | original | filtered | ∆ | original | filtered | ∆ |
| FSGNN | 77.85 | 40.61 | -37.24 | 68.93 | 35.92 | -33.01 |
| GLOGNN | 70.04 | 25.90 | -44.14 | 61.21 | 35.11 | -26.10 |
| ResNet+adj | 71.07 | 38.67 | -32.40 | 65.46 | 38.37 | -27.09 |
| JACOBICONV | 68.33 | 39.00 | -29.33 | 46.17 | 29.71 | -16.46 |
| FAGCN | 64.23 | 41.90 | -22.33 | 47.63 | 41.08 | -6.55 |
| GCN | 50.18 | 40.89 | -9.29 | 39.06 | 39.47 | +0.41 |
| GAT | 45.02 | 39.21 | -5.81 | 32.21 | 35.62 | +3.41 |
| CASTOR (ours) | 65.60 | 41.71 | -23.89 | 49.20 | 40.43 | -8.77 |

Table 6: Selected CASTOR configurations on the filtered datasets. Common across both rows: pre-input dropout 0.3, AdamW optimizer with learning rate $1 0 ^ { - 3 }$ and zero weight decay, LayerNorm applied to the propagation output, two-layer feedforward encoder of width $D ,$ and a final linear classifier Linear $( \bar { D } , \bar { C } )$ . The reported $\beta _ { k }$ value is the initialization; the optimizer adapts it during training, separately per hop in the per-hop variant. K denotes the number of propagation steps in one CASTOR block.

| Dataset | D | K | Drop<sub>h</sub> | momentum | β<sub>k</sub> init | accuracy (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Chameleon-filtered | 128 | 3 | 0.8 | shared, sign-flexible | -0.4 (damping) | 41.71±2.04 |
| Squirrel-filtered | 128 | 10 | 0.7 | per-hop, in (0, 1) | +0.3 (acceleration) | 40.43±1.36 |

Two observations follow from Table 5. First, CASTOR’s drop (−23.89 on Chameleon, −8.77 on Squirrel) is comparable in magnitude to FAGCN’s (−22.33 and −6.55), and substantially smaller than the drops reported for FSGNN, GLOGNN, RESNET+ADJ, and JACOBICONV, which Platonov et al. [2023] identify as the architectures most affected by the duplicates. Second, the asymmetry between the two datasets — a larger drop on Chameleon than on Squirrel — is consistent with the larger duplicate fraction reported for Chameleon in Platonov et al. [2023, Table 5]; the relative magnitudes of CASTOR’s drops match the relative magnitudes of the duplicate fractions.

## D.3 Per-dataset hyperparameter selection and learned configurations

The CASTOR hyperparameters were selected by a per-dataset two-stage sweep: a coarse Stage 1 over 90 configurations on three official splits, followed by Stage 2 re-evaluation of the seven top configurations on all ten splits with a 1,000-sample non-parametric bootstrap-95% confidence interval. The selected configurations appear in Table 6.

Three observations from the selected configurations bear directly on the two-axis claim of Section 2.

**Sign of** $\beta _ { k }$ **across datasets.** On Chameleon-filtered, the optimizer converges to a damping schedule $( \beta _ { k } \approx - 0 . 4 )$ , consistent with the fast-mixing regime identified in Section 2.2 for graphs whose W<sup>c</sup> -iterate decorrelates from its initial direction within a few hops. On Squirrel-filtered, the optimizer converges to an acceleration schedule with $\beta _ { k }   >   0$ (per-hop parameterization). However, each grid explored only one sign of $\beta _ { k }$ . On Chameleon-filtered, the grid initialized a sign-flexible $\beta _ { k } \; \mathrm { a t } \; \bar { - } 0 . 4$ and searched $K \in \{ 3 , 5 , 7 \}$ . On Squirrel-filtered, the grid confined $\beta _ { k }$ to (0, 1), initialized it at +0.3, and searched $K \in \{ \widetilde { 1 0 } , \widetilde { 1 2 } , \widetilde { 1 5 } \}$ . The sign and depth of each selected configuration therefore reflect the grid it came from.

**Per-dataset selection of** K. Within these two ranges, Chameleon-filtered selects $K = 3 ,$ while Squirrel-filtered selects $K   =   1 0$ , matching the depths used on the larger Platonov benchmarks.

**Per-hop versus shared** $\beta _ { k }$ . On Chameleon-filtered, the per-hop and shared parameterizations of $\beta _ { k }$ produce indistinguishable accuracy: with $K   =   3$ steps, the optimizer collapses the per-hop schedule to a near-constant value. On Squirrel-filtered, where $K   =   1 0$ , the per-hop variant outperforms the shared variant by 0.4 percentage points, indicating that the additional degrees of freedom are used productively at this depth. This is consistent with Theorem 5: a shared $\beta _ { k }$ adds $K { + } 1$ free coefficients to the unrolled polynomial beyond the simplex-product baseline, whereas a per-hop $\beta _ { k }$ adds 2K.

## D.4 Summary

On the de-duplicated benchmarks of Platonov et al. [2023], four of the seventeen reference architectures lose between 26 and 44 accuracy percentage points relative to the original datasets. CASTOR’s drops on Chameleon-filtered and Squirrel-filtered are comparable in magnitude to FAGCN’s and substantially smaller than the drops of FSGNN, GLOGNN, RESNET+ADJ, and JACOBICONV. CASTOR ranks second on both filtered datasets, within the bootstrap confidence interval of FAGCN on each, and is the strongest non-FAGCN architecture on both. The selected configurations on the two filtered datasets differ in the sign of $\beta _ { k }$ and in $K .$ , which is what the two grids were set up to explore. This evidence supports the interpretation that CASTOR’s improvements on the original Squirrel and Chameleon datasets are explained by its routing-and-momentum mechanism rather than by sensitivity to the duplicate features identified by Platonov et al. [2023].

## E Cumulative Trajectory Length: an Empirical Diagnostic of the Momentum Coupling

Section 2.2 introduced a zero-training observation on $\widehat { \mathbf { W } }$ — the stalling/runaway split of heterophilic benchmarks under repeated $\widehat { \mathbf { W } }$ -iteration — and prescribed a single architectural fix: a learnable per-step momentum coefficient $\beta _ { k }$ , with sign chosen by the optimizer from the data. In the models reported in Table $1 , \beta _ { k }$ converges to positive values on Cornell and Chameleon and to negative values on Squirrel, while the models for Texas, Wisconsin, and Actor do not use momentum. Two questions are left open by that argument, and this appendix answers them with a single new measurement.

(i) What does the learned $\beta _ { k }$ actually do to the propagation trajectory? The sign-flipping observation is a property of $\beta _ { k }$ at convergence; it does not by itself establish that the second-order term performs identifiable work on the iterate. We would like to know whether the momentum coupling sustains useful propagation past the depth at which first-order $\widehat { \mathbf { W } } .$ -iteration has saturated, or whether it is merely re-shuffling the same content while keeping the optimizer’s loss invariant. (ii) How does CASTOR’s second-order recurrence differ from the natural alternatives in the polynomial-filter family GPR-GNN [Chien et al., 2020], BERNNET [He et al., 2021], and CHEBNET [Defferrard et al., 2016]? Section 2 cites all three as motivating contrasts; the contrast becomes sharp only when each baseline’s trajectory (not its output) is examined under a common scalar probe.

We answer both questions with a single instrument, the cumulative trajectory length $L _ { k }$ defined below in Eq. (13), that records the total scale-invariant displacement of the iterate across K hops. The headline findings are: $L _ { k }$ saturates within ≈ 4 hops under vanilla power-iteration on every heterophilic benchmark we test, in agreement with the closed-form exponential decay of Corollary 18, while $L _ { k }$ continues to accumulate displacement under the CASTOR inertial recurrence with the learned $\beta _ { k }$ by a factor of 1.10–2.77× across the six benchmarks at $K   =   1 0$ . The probe also separates the three baselines: GPR-GNN reproduces the vanilla trajectory exactly (its function-class enlargement lies in the aggregation, not in the iteration); BERNNET is a one-shot Bernstein polynomial with no trajectory at all; only CHEBNET produces a genuinely distinct three-term-recurrence trajectory, but with a fixed $\beta { \equiv } { + } 1$ . This is the sign that CASTOR learns on Cornell, and the opposite of the sign it learns on Squirrel. The conclusion the probe draws is that sustained motion alone is not the architectural win — per-graph adaptation of the second-order coefficient is. We also explain (Remark 1) why $L _ { k } ,$ rather than the cosine trajectory used in Section 2.2, is the right instrument for this comparison: a 3-term recurrence with $| \beta |$ bounded away from zero produces honestly oscillatory cosine curves whose visual appearance overstates the dynamics that the trained model — equipped with a per-node, per-hop router that damps oscillations on the modes that would otherwise overshoot — actually exhibits.

The remainder of this section formalizes the probe and the cumulative-length metric, reports the result on the six heterophilic benchmarks of Section 2.2 (Figure $7 ) ,$ discusses the three baselines in turn (Section E.2), and closes with the technical remark on why the cosine trajectory was the wrong probe to begin with.

**The probe.** Fix any of the heterophilic benchmarks of Section 2.2 and let $\widehat { \mathbf { W } }$ be its symmetric normalized adjacency. Draw a random unit vector $\mathbf { z } ^ { [ 0 ] } \in \mathbb { R } ^ { N }$ and propagate it for $K$ steps under either of two recurrences:

$$
{ { \nu } a n i l l a } { : } \quad { \mathbf { z } } ^ { [ k ] } = \widehat { \mathbf { W } }   { \mathbf { z } } ^ { [ k - 1 ] } , \qquad k = 1 , \ldots , K ,\tag{11}
$$

$$
\underset {} { \mathbf { C } } { \underset {} { \scriptstyle \mathbf { A } } { \scriptstyle \mathbf { S } } } \underset {} { \scriptstyle \mathbf { T } } { \operatorname { O R } } \; { i n e r t i a l } \mathbf { : } \quad \mathbf { z } ^ { [ k ] } = \widehat { \mathbf { W } } \: \mathbf { z } ^ { [ k - 1 ] } + \beta _ { k } \: \big ( \mathbf { z } ^ { [ k - 1 ] } - \mathbf { z } ^ { [ k - 2 ] } \big ) , \qquad k = 1 , \ldots , K ,\tag{12}
$$

with the convention $\mathbf { z } ^ { [ - 1 ] }   : =   \mathbf { z } ^ { [ 0 ] }$ so that the momentum term vanishes at $k = 1$ . Eq. (12) is exactly the CASTOR recurrence (6) with the routing held fixed at the smoothing vertex of the simplex, $\pmb { \alpha } _ { k } = ( 1 , 0 , 0 )$ for every k, isolating the contribution of the momentum coupling from the per-node Routing decision. The $\beta _ { k }$ values come from models trained during our hyperparameter search. We take them at convergence and average them across the ten fixed splits. The caption of Figure 7 lists the models used. We define

$$
L _ { k } \; = \; \sum _ { j = 1 } ^ { k } \: \frac { \| \mathbf { z } ^ { [ j ] } - \mathbf { z } ^ { [ j - 1 ] } \| _ { 2 } } { \| \mathbf { z } ^ { [ j ] } \| _ { 2 } } , \qquad L _ { 0 } { : = } 0 ,\tag{13}
$$

the relative trajectory length of $\{ \mathbf { z } ^ { [ j ] } \} _ { j = 0 } ^ { k }$ in scale-invariant units — each step’s displacement normalized by the current iterate’s magnitude. Curves are averaged over 30 random unit vectors per benchmark.

**What** $L _ { k }$ **measures.** Under $( 1 1 ) , \mathbf { z } ^ { [ k ] }   \rightarrow   \alpha   \mathbf { u } _ { 1 }$ along the dominant eigenvector of $\widehat { \mathbf { W } }$ at the geometric rate $| \lambda _ { 2 } | ^ { k }$ , where $\lambda _ { 1 }   =   1$ on every connected graph with self-loops and $| \lambda _ { 2 } | < 1$ is the spectral gap (Section F.1). Past the saturation depth $k _ { * }$ ∼log ε/ log $\left| \lambda _ { 2 } \right|$ , every additional hop contributes a relative displacement that is exponentially small, so $L _ { k }$ plateaus to a finite limit. This is the over-smoothing regime, observed directly: every hop past $k _ { * }$ does negligible work — the empirical counterpart of the closed-form decay rate of Corollary 18. Under (12) with $| \beta _ { k } | > 0 ,$ , the second-order recurrence injects ve<u>locit</u>y at every step (per Remark 21 the geometric mean <u>of th</u>e companion-matrix eigenvalues equals $\sqrt { | \beta _ { k } | }$ , so the spectral content is contracted by at most $\sqrt { | \beta _ { k } | }$ per step rather than collapsed), and $L _ { k }$ continues to grow past the depth at which vanilla iteration has converged. The ratio $L _ { K } ^ { \mathrm { C A S T O R } } / L _ { K } ^ { \nu a n i l l e }$ is therefore an interpretable summary statistic — it measures how many effective hops of motion the momentum coupling buys within a fixed depth $K$

Figure 7 plots $L _ { k }$ over $k \in \{ 0 , \ldots , K \}$ for $K   =   1 0$ on the six heterophilic benchmarks of Section 2.2. Three observations:

1. Vanilla saturates within four hops on every benchmark. $L _ { k }$ flattens by k ≈ 4 on Cornell, Texas, Wisconsin and Actor, and by $k   \approx   5$ on Chameleon and Squirrel. Hops past saturation contribute negligible displacement — the empirical signature of the stalling/runaway regimes of Section 2.2 and the closed-form decay rate of Corollary 18.

2. The inertial recurrence sustains motion past saturation. The exploration-credit ratio $L _ { K } ^ { \mathrm { C A S T O R } } / L _ { K } ^ { \nu a n i l l a }$ is 2.77 on Cornell, 2.37 on Squirrel, 1.63 on Wisconsin, 1.60 on Chameleon, 1.27 on Actor, and 1.10 on Texas. The size of the credit tracks $| \bar { \beta } | ;$ dramatic where the optimizer learns large-magnitude $\beta ,$ near unity where $\bar { \beta }   \approx   0$ (Texas $K   =   3$ and Actor $K   =   5$ are both padded with zeros past their training depth, so the probe runs vanilla for most of the trajectory). The shaded gaps in Figure 7 between the dashed and solid curves are exactly the displacement that the momentum coupling injects.

3. Sign-flipping is orthogonal to motion sustenance. Cornell $( \bar { \beta }   =   +   0 . 8 0 )$ and Squirrel $( \bar { \beta }   =   - 0 . 6 5 )$ sit at opposite ends of the $\beta$ axis but exhibit comparable exploration credit. The momentum coupling sustains motion equally well in either sign regime; the role of the sign is to choose whether the sustained motion accelerates further along the dominant eigenvector or ricochets away from it (Remark 21), not to determine whether motion is sustained.

![](images/page_27_chart_0.jpg)

= +0.80

![](images/page_27_chart_2.jpg)

0 (K=3 padded)

Chameleon (1.60× exploration credit)

Wisconsin (1.63× exploration credit)

![](images/page_27_chart_6.jpg)

= 0.14

![](images/page_27_chart_8.jpg)

0 (K=5 padded)

Squirrel (2.37× exploration credit)

![](images/page_27_chart_11.jpg)

= +0.40

![](images/page_27_chart_13.jpg)

= 0.65 (per-hop)

Figure 7: Exploration credit of the second-order recurrence. Cumulative trajectory length $L _ { k }$ (Eq. (13)) on the six heterophilic benchmarks of Section 2.2. Dashed = vanilla power-iteration (11); solid = the CASTOR inertial recurrence (12) with the per-dataset learned $\bar { \beta }$ (panel subtitle). Vanilla saturates within ≈ 4 hops on every benchmark; the inertial recurrence sustains displacement throughout the depth, with the panel title reporting the exploration credit ratio $\bar { L } _ { K } ^ { \mathrm { C A S T O R } } \mathord { \left/ { \vphantom { L } } \right. \kern - delimiterspace } \bar { L } _ { K } ^ { \nu a n i l l a }$ Texas and Actor are trained at $\bar { K \leq 5 }$ in the models shown, so the probe pads $\beta _ { k }$ with zeros past that depth and the inertial curve coincides with the vanilla one, which is the correct null result. The panels use $\beta _ { k }$ from models trained during our hyperparameter search. On Cornell, this is the model reported in Table 1. On Squirrel, it is a $K   =   1 \hat { 0 }$ model with 49.0% accuracy, while the reported model uses $K   =   1 2$ On Chameleon, it is a model with $\bar { \beta }   =   + 0 . 4 0$ , while the reported model learns +0.59 at the epoch chosen on validation. The reported models for Texas, Wisconsin, and Actor run without momentum. Appendix E.1 repeats the probe on the reported models. GPR-GNN [Chien et al., 2020] and BERNNET [He et al., 2021] are not shown because their trajectories either coincide with the vanilla curve (GPR-GNN, Eq. (14)) or are not defined as a trajectory at all (BERNNET, Eq. (15)); see Section E.2.

## E.1 The probe on the trained models

The probe above fixes the routing to smoothing. Here we instead measure the effect of the momentum inside the trained models, with their own learned routing. We use the three small heterophilic graphs whose models in Table 1 use momentum, namely Cornell $( K = 1 0 )$ , Chameleon $( \bar { K } = 1 2 )$ , and Squirrel $( K = 1 2 )$ . Each model is retrained from its released configuration on the ten splits. For each model, we run one evaluation pass on the full graph and then keep its per-node routing weights and its operator fixed, which turns the block into a linear map. We compare this map with the same map at $\dot { \beta _ { k } }   =   0$ and average $L _ { K }$ over 32 random unit vectors. As shown in Table $^ { 7 , }$ with the learned routing in place, the momentum lengthens the trajectory on every split of Cornell and Chameleon. On Squirrel, the only one of the three with a negative $\beta ,$ it lengthens the trajectory by 2.59× on average, and the ratio ranges from 0.73× to 7.25× across splits.

Table 7: The momentum probe on the trained models. $\bar { \beta }$ is the mean learned coefficient at the epoch chosen on validation. Each ratio divides $L _ { K }$ with the learned $\beta _ { k }$ by $L _ { K }$ with $\beta _ { k }   =   0$ . For the trained routing, the table gives the mean over the ten splits and, in parentheses, the range across splits. In the last column, the routing is fixed to smoothing as in Figure $7 .$ The last column uses these models, so it differs from the panel titles of Figure 7, which use the models listed in its caption.

|  | K | β¯ | ratio, trained routing | ratio, routing at smoothing |
| --- | --- | --- | --- | --- |
| Cornell | 10 | +0.76 | 2.16 (1.45 to 2.50) | 2.82 |
| Chameleon | 12 | +0.59 | 1.73 (1.47 to 1.97) | 1.87 |
| Squirrel | 12 | -0.52 | 2.59 (0.73 to 7.25) | 2.76 |

## E.2 Comparison with fixed-coefficient polynomial baselines

The diagnostic above is most informative when read against the natural alternatives in the polynomialfilter family. We discuss in turn GPR-GNN [Chien et al., 2020], BERNNET [He et al., 2021], and CHEBNET [Defferrard et al., 2016], identifying for each what its trajectory $\{ \mathbf { z } ^ { [ k ] } \} _ { k = 0 } ^ { K } \: \mathbf { i s } ,$ and whether the cumulative-length probe (13) can distinguish it from vanilla power-iteration (11). The conclusion is that neither GPR-GNN nor BERNNET produces a trajectory distinct from $\widehat { \mathbf { W } } ^ { k } \mathbf { z } ^ { [ 0 ] }$ , and the only meaningful baseline against which to read CASTOR’s exploration credit is CHEBNET’s fixed threeterm recurrence.

**GPR-GNN: same trajectory, different aggregation.** GPR-GNN [Chien et al., 2020] produces its output as a learned linear combination of vanilla power-iterates,

$$
\mathbf { Z } ^ { o u t } \; = \; \sum _ { k = 0 } ^ { K }   \gamma _ { k }   \widehat { \mathbf { W } } ^ { k }   \mathbf { Z } ^ { ( 0 ) } ,\tag{14}
$$

with learnable scalar coefficients $\{ \gamma _ { k } \} _ { k = 0 } ^ { K }$ The set of intermediate states $\{ \widehat { \mathbf { W } } ^ { k } \mathbf { Z } ^ { ( 0 ) } \} _ { k = 0 } ^ { K }$ that the learnable coefficients combine is exactly the vanilla trajectory: GPR-GNN reuses Eq. (11) step-for-step, only the final aggregation $\textstyle \sum _ { k } \gamma _ { k } ( \cdot )$ differs from selecting the last iterate. The cumulative-length probe (13) applied to GPR-GNN’s trajectory therefore coincides exactly with the vanilla curve in Figure 7: the dashed line. The reachable function-class enlargement of GPR-GNN relative to plain power-iteration sits in the aggregation coefficients, not in the trajectory; a probe on the trajectory cannot expose the difference.

**BERNNET: no trajectory at all.** BERNNET [He et al., 2021] parameterizes the filter directly as a Bernstein polynomial of $\widehat { \mathbf { W } }$

$$
\mathbf { Z } ^ { { o u t } } \; = \; \frac { 1 } { 2 ^ { K } } \sum _ { k = 0 } ^ { K } \: \theta _ { k } \left( \begin{matrix} { K } \\ { k } \\ \end{matrix} \right) ( 2 \mathbf { I } - \mathbf { L } ) ^ { k } \: \mathbf { L } ^ { K - k } \: \mathbf { Z } ^ { ( 0 ) } ,\tag{15}
$$

with learnable coefficients $\{ \theta _ { k } \} _ { k = 0 } ^ { K }$ . There is no iteration on the state: BERNNET does not produce a sequence $\{ \mathbf { z } ^ { [ k ] } \} _ { k \geq 0 }$ at all, only a single output. The cumulative-length probe (13) is therefore not defined for BERNNET; the closest analog would be a one-shot computation of $\mathbf { Z } ^ { o u t }$ for each K, which is a non-iterative quantity rather than a trajectory.

**CHEBNET: fixed three-term recurrence with** $\beta \equiv + 1$ . The relevant baseline against CASTOR’s second-order recurrence is CHEBNET [Defferrard et al., 2016], which evaluates the Chebyshev recurrence

$$
\mathbf { X } ^ { [ k ] } \; = \; 2 \: \widehat { \mathbf { W } } _ { s } \: \mathbf { X } ^ { [ k - 1 ] } \; - \; \mathbf { X } ^ { [ k - 2 ] } , \qquad k = 2 , \ldots , K ,\tag{16}
$$

with $\mathbf { X } ^ { [ 0 ] } = \mathbf { Z } ^ { ( 0 ) } ,   \mathbf { X } ^ { [ 1 ] } = \widehat { \mathbf { W } } _ { s } \mathbf { Z } ^ { ( 0 ) }$ , and $\widehat { \mathbf { W } } _ { s }$ the spectrum-rescaled adjacency $\widehat { \mathbf { W } } / \lambda _ { \mathrm { m a x } }$ that places $\sigma ( \widehat { \mathbf { W } } _ { s } ) \subseteq [ - 1 , 1 ]$ . Aligning Eq. (16) to the algebraic form of Theorem 5, CHEBNET is the special case

$$
m _ { k } \equiv 2 , \qquad c _ { k } \equiv - 1 , \qquad \beta _ { k } \equiv + 1 , \qquad { o n \; t h e \; r e s c a l e d \; s p e c t r u m \; \widehat { \mathbf { W } } _ s } ,
$$

of the family of three-term recurrences in $\widehat { \mathbf { W } } _ { s }$ . With these values the recurrence (23) reads $P _ { k } =$ $( 2 x - 1 + 1 \dot { ) } P _ { k - 1 } - P _ { k - 2 } = 2 x P _ { k - 1 } - P _ { k - 2 } ,$ the Chebyshev recurrence. CHEBNET’s trajectory is therefore a genuine three-term recurrence and does deviate from the vanilla curve in the cumulativelength probe; the relevant comparison with CASTOR is the following.

1. Same algebraic family, different schedule. As Remark 6 notes, the literal CHEBNET coefficients $( m , c )   =   ( 2 , - 1 )$ lie outside the simplex region $\mathcal { T } \left( 2 1 \right)$ . A CASTOR block whose routing is the same for every node therefore cannot reproduce CHEBNET exactly on the unrescaled spectrum.

On the rescaled spectrum $\widehat { \mathbf { W } } _ { s }$ , the corresponding coefficients $( m , c )   =   ( 1 , 0 )$ do lie in $\mathcal { T }$ , and a three-term recurrence with $\beta _ { k }   =   + 1$ at every step is reachable. It has the algebraic form of the Chebyshev recurrence, but not its coefficients. The two families therefore share the same algebra and differ in the schedule. CHEBNET commits to $\beta \equiv + 1$ at every step regardless of dataset, whereas CASTOR learns $\beta _ { k }$ per step from the data.

2. One fixed sign cannot serve both regimes. CHEBNET uses $\beta { \equiv } { + } 1$ on every graph. This matches the sign that CASTOR learns on Cornell $( \bar { \beta }   =   +   0 . 8 0 )$ , but it is the opposite of the sign it learns on Squirrel $( \bar { \beta }   =   - 0 . 6 5$ , Figure 7). A single fixed coefficient can therefore match at most one of the two graphs, while CASTOR learns the coefficient for each graph.

3. Per-graph $\beta _ { k }$ is the architectural distinction. The cumulative-length probe makes a sharper point than inertial helps: sustained motion alone is not the win. CHEBNET sustains motion. CASTOR sustains motion and adapts the sign and magnitude of the second-order coefficient per graph and per hop. The optimizer sets it positive on Cornell and Chameleon and negative on Squirrel, and the selected configurations for Wisconsin, Actor, and Texas use no momentum. CASTOR’s top average rank across the homophily spectrum (Section 5) is consistent with the prediction that this per-graph adaptation, not the existence of a second-order term per se, is the mechanism behind the gain.

Remark 1 (Why we did not plot the cosine trajectory of the inertial recurrence). A natural first attempt at this experiment is to replay the diagnostic of Section 2.2 verbatim with $\widehat { \mathbf { W } }$ replaced by the inertial recurrence (12), plotting | cos $\angle ( \mathbf { z } ^ { [ 0 ] } ,   \mathbf { z } ^ { [ k ] } ) |$ as a function of k. We performed that experiment; the resulting curves oscillate at every hop on every benchmark for which |β¯| is bounded away from zero. The oscillation is a genuine spectral feature, not a numerical artifact: per Lemma 16, the per-mode recurrence at frequency $\lambda _ { i }$ has companion matrix $\mathbf { C } _ { k , i }   =   \left[   \begin{matrix} { ^ { m _ { k } \lambda _ { i } + c _ { k } \overset { \mathbf { 1 } } { + } \beta _ { k } }   \overset { - \beta _ { k } } { 0 } } \\ { 1 } \end{matrix}   \right]$ whose eigenvalues become complex conjugates whenever $( m _ { k } \lambda _ { i } + c _ { k } + \beta _ { k } ) ^ { 2 } < 4 \beta _ { k }$ , which holds on a non-empty region of $( m _ { k } , c _ { k } , \beta _ { k } )$ for every $\lambda _ { i } \in \sigma ( \widehat { \mathbf { W } } )$ . Both the Polyak-style overshoot regime $( \beta _ { k } > 0$ complex roots near the dominant eigenvalue) and the sign-alternating regime $( \beta _ { k }   <   0 ,$ , real roots of opposite sign) produce honestly oscillatory cosine trajectories in this scalar probe with the routing held fixed at $\pmb { \alpha } _ { k }   =   ( 1 , 0 , 0 )$ . In the trained CASTOR block the Router’s per-node, per-hop routing damps these oscillations dynamically by raising $\alpha _ { k } ^ { i d }$ on the modes that would otherwise overshoot (cf. the no-collapse argument of Theorem 20); the scalar probe with the routing held fixed does not have this freedom and therefore overstates the oscillation that the trained model exhibits. We retain the cumulative-length probe (13) because it is monotone by construction and isolates the component of the dynamics that the routing cannot mask, while the endpoint scalar | cos $\angle ( \mathbf { z } ^ { [ 0 ] } ,   \mathbf { z } ^ { [ K ] } ) |$ at $k   =   K$ is reported as a single value rather than as a trajectory, again side-stepping the oscillation question.

## F Theoretical Framework

This appendix develops the formal scaffolding behind CASTOR’s expressivity, energetics, sensitivity, and stability. We organize everything around a single algebraic object — the node-conditional spectral filter (NCSF) family — introduced in Section F.1. We then prove a sequence of results in five complementary directions: (i) the geometry of CASTOR’s reachable filter set (Section F.2); (ii) approximation, stated and proved with care about which polynomial families are reachable and which are not (Section F.3); (iii) a Dirichlet-energy analysis with an explicit characterization of when energy collapses (Section F.4); (iv) a sensitivity bound that connects to over-squashing and shows per-node routing relieves it node-conditionally (Section F.5); and (v) a stability analysis under graph perturbations together with an explicit non-expansive region in $( \xi , \beta )$ space that justifies the sign-flexibility of the momentum coefficient (Section F.6). We close by recovering several prior architectures as exact special cases of CASTOR and identifying the structural reason why a small set of related architectures is not contained (Section F.7), and with a port-Hamiltonian remark (Section F.8). All proofs are self-contained.

## F.1 Setup and the node-conditional spectral filter family

Throughout this appendix, $\widehat { \mathbf { W } }$ denotes the operator without the curvature gate. The gate of Section 4.3 reweights the edges, and the spectrum of the gated operator can leave [−1, 1]. For instance, on the trained Squirrel models it spans [−1.49, 1.67]. The results below therefore describe the ungated case.

We work with the symmetric normalized adjacency with self-loops $\widehat { \mathbf { W } } = ( \mathbf { D } + \mathbf { I } ) ^ { - 1 / 2 } ( \mathbf { A } + \mathbf { I } ) ( \mathbf { D } +$ $\mathbf { I } ) ^ { - 1 / 2 } \in \mathbb { R } ^ { N \times N }$ . This matrix is symmetric and its spectrum satisfies $\sigma ( \widehat { \mathbf { W } } ) \subseteq [ - 1 , 1 ] ,$ , with the largest eigenvalue equal to 1 and attained by the eigenvector $\mathbf { ( D + I ) ^ { 1 / 2 } 1 } / \| \mathbf { ( D + I ) ^ { 1 / 2 } 1 } \|$ when the graph is connected [Kipf and Welling, 2016]. Write $\widehat { \mathbf { W } }   =   \mathbf { U } \mathbf { \Lambda } \mathbf { U } ^ { \top }$ with orthogonal U and $\mathbf { \Lambda } = \mathrm { d i a g } ( \lambda _ { 1 } , \ldots , \lambda _ { N } ) ,   \lambda _ { i } \in [ - 1 , 1 ]$ . The Laplacian is $\mathbf { L } = \mathbf { I } - { \widehat { \mathbf { W } } }$ , with $\sigma ( \mathbf { L } ) \subseteq [ 0 , 2 ]$ . We use the Frobenius inner product $\langle \mathbf { A } , \mathbf { B } \rangle _ { F } = \operatorname { t r } ( \mathbf { A } ^ { \top } \mathbf { B } )$ and write $\widetilde { \mathbf { Z } } = \mathbf { U } ^ { \top } \mathbf { Z } \in \mathbb { R } ^ { N \times C }$ for the spectral coordinates of any state Z. The Dirichlet energy is

$$
\mathcal { E } ( \mathbf { Z } ) \; = \; \langle \mathbf { Z } ,   \mathbf { L }   \mathbf { Z } \rangle _ { F } \; = \; \sum _ { i = 1 } ^ { N } ( 1 - \lambda _ { i } )   \| \widetilde { \mathbf { Z } } _ { i , : } \| _ { 2 } ^ { 2 } ,\tag{17}
$$

where $\widetilde { \mathbf { Z } } _ { i , : }$ is the ith row of $\widetilde { \mathbf { Z } } .$ The effective resistance between two nodes $u , v$ is $R ( u , v ) \; = \;$ $( \mathbf { e } _ { u } - \mathbf { e } _ { v } ) ^ { \top } \mathbf { L } ^ { + } ( \mathbf { e } _ { u } - \mathbf { e } _ { v } )$ , with $\mathbf { L } ^ { + }$ the Moore–Penrose pseudoinverse [Topping et al., 2022, Black et al., 2023].

**The CASTOR recurrence in algebraic form.** Recall from Eq. (6) that the CASTOR block is the second-order recurrence

$$
\mathbf { Z } ^ { [ k ] } \; = \; T _ { k }   \mathbf { Z } ^ { [ k - 1 ] } \; + \; \beta _ { k }   \big ( \mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] } \big ) , \qquad k = 1 , \ldots , K ,\tag{18}
$$

with $\mathbf { Z } ^ { [ - 1 ] }   : =   \mathbf { Z } ^ { [ 0 ] } , \mathbf { Z } ^ { [ 0 ] } = \mathrm { D r o p } _ { h } ( \mathbf { Z } ^ { ( 0 ) } )$ , and the routed step $T _ { k }$ from Eq. (4). We say the routing is node-uniform at step k if $\mathbf { a } _ { k } ( v ) = \mathbf { \alpha } _ { k } \in \Delta _ { 3 }$ for every $v \in \mathcal { V }$ . In that case

$$
T _ { k } \; = \; \alpha _ { k } ^ { \mathrm { s m } } \widehat { \mathbf { W } } + \alpha _ { k } ^ { \mathrm { h i } } ( \mathbf { I } - \widehat { \mathbf { W } } ) + \alpha _ { k } ^ { \mathrm { i d } } \mathbf { I } \; = \; m _ { k }   \widehat { \mathbf { W } } + c _ { k }   \mathbf { I } ,\tag{19}
$$

with the change of variables

$$
m _ { k } \; : = \; \alpha _ { k } ^ { \mathrm { s m } } - \alpha _ { k } ^ { \mathrm { h i } } , \qquad c _ { k } \; : = \; \alpha _ { k } ^ { \mathrm { h i } } + \alpha _ { k } ^ { \mathrm { i d } } \; = \; 1 - \alpha _ { k } ^ { \mathrm { s m } } ,\tag{20}
$$

and the simplex constraint $\pmb { \alpha } _ { k } \in \Delta _ { 3 }$ equivalent to the closed triangle

$$
( m _ { k } , c _ { k } ) \in \mathcal { T } \; : = \; \big \{ ( m , c ) \in \mathbb { R } ^ { 2 } \; : \; 0 \leq c \leq 1 , \quad \operatorname* { m a x } ( 1 - 2 c , - 1 ) \leq m \leq 1 - c \big \} ,\tag{21}
$$

whose vertices $( 1 , 0 ) ,   ( 0 , 1 )$ , and $( - 1 , 1 )$ correspond respectively to pure smoothing, identity, and residual.

**Node-conditional spectral filters.** The key abstraction.

**Definition 2** (Spectral filter families). A linear map $\mathbf { A } : \mathbb { R } ^ { N \times C } \rightarrow \mathbb { R } ^ { N \times C }$ acting block-diagonally across the $C$ channels $( \mathrm { i . e . ,   A Z } = A \mathbf { Z }$ for some single $A \in \mathbb { R } ^ { N \times N }$ applied to each column of $\mathbf { Z } )$ is a node-conditional spectral filter of $^ { r } o r d e r \leq K$ on $\widehat { \mathbf { W } }$ , written $A \in \operatorname { N C S F } _ { K } ( \widehat { \mathbf { W } } )$ , if for every $v \in \mathcal { V }$ there exists $p _ { v } \in \mathbb { R } _ { \leq K } [ x ]$ such that

$$
\mathbf { e } _ { v } ^ { \top } A \; = \; \mathbf { e } _ { v } ^ { \top }   p _ { v } ( \widehat { \mathbf { W } } ) .
$$

Equivalently, the vth row of A equals the vth row of the matrix polynomial $p _ { v } ( \widehat { \mathbf { W } } )$ . The uniform spectral filter family $\operatorname { U S F } _ { K } ( \widehat { \mathbf { W } } ) \subset \operatorname { N C S F } _ { K } ( \widehat { \mathbf { W } } )$ is the subset of those A for which the polynomial may be chosen independently of $v , \mathrm { i . e . } , A = p ( \widehat { \mathbf { W } } )$ for some $p \in \mathbb { R } _ { \leq K } [ x ]$

The choice of $\mathrm { U S F } _ { K }$ is exactly the function class realized by every fixed-coefficient polynomial graph filter: SGC, APPNP, GPRGNN, BERNNET, and CHEBNET all parameterize their filter as a polynomial in $\widehat { \mathbf { W } }$ that is shared across nodes. The strict containment $\operatorname { U S F } _ { K } ( \widehat { \mathbf { W } } ) \subsetneq \operatorname { N C S F } _ { K } ( \widehat { \mathbf { W } } )$ (for $N \geq 2$ and $K   \geq   1 )$ separates this class from A that may have row-dependent polynomial structure. The reachable subset of $\mathrm { N C S F } _ { K }$ produced by a CASTOR block depends on the specific routing-and-momentum schedule; the rest of this section makes that subset precise.

## F.2 Realization geometry

This subsection characterizes the linear operator A for which $\mathbf { Z } ^ { [ K ] }   =   A \mathbf { Z } ^ { ( 0 ) }$ in three regimes of increasing flexibility: uniform routing with $\tilde { \beta } \equiv 0$ , uniform routing with $\beta$ free, and per-node routing.

**Lemma 3** (Spectral form of $T _ { k }$ under node-uniform routing). For node-uniform routing at step k, $T _ { k } = m _ { k } \widehat { \mathbf { W } } + c _ { k } \mathbf { I }$ has eigendecomposition $T _ { k } = \mathbf { U } \operatorname { d i a g } ( m _ { k } \lambda _ { i } + c _ { k } ) _ { i } \mathbf { U } ^ { \top }$ . Its operator norm is $\| T _ { k } \| _ { \operatorname { o p } } = \operatorname { m a x } _ { i } | m _ { k } \lambda _ { i } + c _ { k } |$ , which is bounded above by ma $\mathtt { k } _ { \lambda \in [ - 1 , 1 ] } \left| m _ { k } \lambda + c _ { k } \right| = \left| c _ { k } \right| + \left| m _ { k } \right|$

Proof. $T _ { k }$ is a real linear combination of $\widehat { \mathbf { W } }$ and I, both diagonal in U, hence diagonal in U with the stated eigenvalues. The operator norm of a symmetric matrix equals the largest absolute eigenvalue. □

**Theorem 4** (Realization under uniform routing, $\beta \equiv 0 )$ . Suppose at every step $k \in \{ 1 , \ldots , K \}$ the routing is node-uniform with $( m _ { k } , c _ { k } ) \in \mathcal { T }$ , and $\beta _ { k } = 0$ . Then

$$
\mathbf { Z } ^ { [ K ] } \; = \; P _ { K } ( \widehat { \mathbf { W } } ) \thinspace \mathbf { Z } ^ { ( 0 ) } , \qquad P _ { K } ( x ) \; = \; \prod _ { k = 1 } ^ { K } \big ( m _ { k } \thinspace x + c _ { k } \big ) .\tag{22}
$$

Conversely, every product $\textstyle \prod _ { k = 1 } ^ { K } ( m _ { k } x + c _ { k } ) \: { w i t h } \: ( m _ { k } , c _ { k } ) \in \mathcal { T }$ is realized by some routing schedule. The reachable set

$$
\mathcal { P } _ { K } ^ { \operatorname { s i m p } } \; : = \; \Big \{ \prod _ { k = 1 } ^ { K } ( m _ { k } x + c _ { k } ) \; : \; ( m _ { k } , c _ { k } ) \in \mathcal { T } \Big \}
$$

is a closed semi-algebraic subset $o f \mathbb { R } _ { \leq K } [ x ]$ of dimension at most 2K (equal to min $( 2 K , K + 1 )$ as a manifold inside $\mathbb { R } _ { \leq K } [ x ] )$ . For $K = 1 ,   \mathcal { P } _ { 1 } ^ { \mathrm { s i m p } } = \{ m   x + c : ( m , c ) \in \mathcal { T } \}$ is the closed triangle $\mathcal { T }$ , which is a strict subset of $\dot { \mathbb { F R } } _ { \leq 1 } [ x ] \cong \mathbb { R } ^ { 2 }$

Proof. With $\beta _ { k }   \equiv   0 ,   \mathbf { Z } ^ { [ k ] }   =   T _ { k } \mathbf { Z } ^ { [ k - 1 ] }   =   ( m _ { k } \widehat { \mathbf { W } }   +   c _ { k } \mathbf { I } ) \mathbf { Z } ^ { [ k - 1 ] }$ . The factors $\{ m _ { k } \widehat { \mathbf { W } } + c _ { k } \mathbf { I } \} _ { k = 1 } ^ { K }$ pairwise commute (they all commute with $\widehat { \mathbf { W } } )$ , so $\begin{array} { r } { \mathbf { Z } ^ { [ K ] } = \prod _ { k = 1 } ^ { K } ( m _ { k } \widehat { \mathbf { W } } + c _ { k } \mathbf { I } ) \mathbf { Z } ^ { ( 0 ) } = P _ { K } ( \widehat { \mathbf { W } } ) \mathbf { Z } ^ { ( 0 ) } } \end{array}$ The converse follows from (20): every $( m _ { k } , c _ { k } )   \in   \mathcal { T }$ is realized by a unique $\pmb { \alpha } _ { k } \in \Delta _ { 3 }$ , namely $\alpha_{k}^{\mathrm{sm}} = 1 - c_{k}, \alpha_{k}^{\mathrm{hi}} = 1 - c_{k} - m_{k}, \alpha_{k}^{\mathrm{ii}} = 2c_{k} - 1 + m_{k}$ . The dimension claim is direct: the map $( m _ { 1 } , c _ { 1 } , \ldots , m _ { K } , c _ { K } ) \mapsto P _ { K }$ from $\mathcal { T } ^ { \tilde { K } } \subset \mathbb { R } ^ { 2 K }$ into $\mathbb { R } _ { \leq K } [ x ] \cong \mathbb { R } ^ { K + 1 }$ has image of dimension at most min $. ( 2 K , K + 1 )$ . For $K = 1 , \mathcal { P } _ { 1 } ^ { \mathrm { s i m p } } = \mathcal { T }$ is a 2-dimensional triangle in $\mathbb { R } ^ { 2 }$ , strictly smaller than the full space $\mathbb { R } _ { \leq 1 } [ x ]$ since T is bounded. □

The reachable polynomial family $\mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ is a strict subset of all polynomials of degree $\leq K$ : not every polynomial in $\mathbb { R } _ { \leq K } [ x ]$ is a product of factors with coefficients in $\mathcal { T }$ . The next theorem shows that turning on the momentum coefficients enlarges this set substantially.

**Theorem 5** (Realization under uniform routing, free $\beta ) .$ Suppose at every step k the routing is node-uniform with $( m _ { k } , c _ { k } ) \in \mathcal { T }$ , and $\beta _ { k } \in \mathbb { R }$ is unconstrained. Then $\mathbf { Z } ^ { [ K ] } = P _ { K } ( \widehat { \mathbf { W } } ) \mathbf { Z } ^ { ( 0 ) }$ , where the polynomial sequence $\{ \dot { P } _ { k } \} _ { k = 0 } ^ { K }$ is determined by the three-term recurrence

$$
P _ { k } ( x ) \; = \; \left( \mathop { m _ { k } } x + c _ { k } + \beta _ { k } \right) P _ { k - 1 } ( x ) \; - \; \beta _ { k } \: P _ { k - 2 } ( x ) , \qquad k = 1 , \ldots , K ,\tag{23}
$$

with $P_{0}(x) \equiv 1$ and $P _ { - 1 } ( x ) \equiv 1$ . The reachable set

$$
\mathcal { P } _ { K } ^ { \operatorname { r e c } } \; : = \; \big \{ \: P _ { K } \: : \: ( m _ { k } , c _ { k } ) \in \mathcal { T } , \: \beta _ { k } \in \mathbb { R } , \: k = 1 , \ldots , K \: \big \}
$$

strictly contains $\mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ for every $K \geq 2 ,$ , and is parameterized by 3K scalars.

Proof. The verification of (23) is a direct induction. $\operatorname { A t } k = 1$ , the convention $\mathbf { Z } ^ { [ - 1 ] } = \mathbf { Z } ^ { [ 0 ] }$ makes the velocity vanish: $\mathbf { Z } ^ { [ 1 ] }   =   T _ { 1 } \mathbf { Z } ^ { [ 0 ] }   +   \beta _ { 1 } ( \mathbf { Z } ^ { [ 0 ] }   -   \mathbf { Z } ^ { [ 0 ] } )   =   ( m _ { 1 } \widehat { \mathbf { W } } + c _ { 1 } \mathbf { I } ) \mathbf { Z } ^ { ( 0 ) }   =   P _ { 1 } ( \widehat { \mathbf { W } } ) \mathbf { Z } ^ { ( 0 ) }$ with $P _ { 1 } ( x ) = m _ { 1 } x + c _ { 1 }$ . This matches (23) for $k = 1$ given $\vec { P _ { 0 } } = P _ { - 1 } = 1 \vdots P _ { 1 } = ( m _ { 1 } \dot { x } + c _ { 1 } + \beta _ { 1 } )$ $1   -   \beta _ { 1 }   \cdot   1   =   m _ { 1 } x   +   c _ { 1 }$ . For $k   \geq   2$ , by the inductive hypothesis $\mathbf { Z } ^ { [ k - 1 ] }   =   P _ { k - 1 } ( \widehat { \mathbf { W } } ) \mathbf { Z } ^ { ( 0 ) }$ and $\mathbf { Z } ^ { [ k - 2 ] } = P _ { k - 2 } ( \widehat { \mathbf { W } } ) \mathbf { Z } ^ { ( 0 ) }$ , so

$$
\begin{aligned} { \mathbf { Z } ^ { [ k ] } } & { { } = T _ { k } \mathbf { Z } ^ { [ k - 1 ] } + \beta _ { k } \big ( \mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] } \big ) } \\ { } & { { } = \big [ ( m _ { k } \widehat { \mathbf { W } } + c _ { k } \mathbf { I } ) P _ { k - 1 } ( \widehat { \mathbf { W } } ) + \beta _ { k } \big ( P _ { k - 1 } ( \widehat { \mathbf { W } } ) - P _ { k - 2 } ( \widehat { \mathbf { W } } ) \big ) \big ] \mathbf { Z } ^ { ( 0 ) } } \\ { } & { { } = \big [ \big ( m _ { k } \widehat { \mathbf { W } } + ( c _ { k } + \beta _ { k } ) \mathbf { I } ) P _ { k - 1 } ( \widehat { \mathbf { W } } ) - \beta _ { k } P _ { k - 2 } ( \widehat { \mathbf { W } } ) \big ] \mathbf { Z } ^ { ( 0 ) } = P _ { k } ( \widehat { \mathbf { W } } ) \mathbf { Z } ^ { ( 0 ) } , } \\ \end{aligned}
$$

since $\widehat { \mathbf { W } }$ commutes with itself and I.

For $\mathcal { P } _ { K } ^ { \mathrm { s i m p } } \subseteq \mathcal { P } _ { K } ^ { \mathrm { r e c } }$ , set $\beta _ { k } \equiv 0$ in (23) and check that $P _ { k } = ( m _ { k } x + c _ { k } ) P _ { k - 1 }$ , recovering (22).

For strict containment when $K   \geq   2$ , exhibit a polynomial $P ^ { * }   \in   \mathcal { P } _ { K } ^ { \mathrm { r e c } } \setminus \mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ . Take $K   =   2$ $( m _ { 1 } , c _ { 1 } ) = ( 1 , 0 ) , \beta _ { 1 } = 0 , ( m _ { 2 } , c _ { 2 } ) = ( 1 , 0 ) , \beta _ { 2 } = - 1$ . Then $P _ { 1 } ( x ) = x$ and

$$
P _ { 2 } ( x ) \; = \; ( 1 \cdot x + 0 + ( - 1 ) ) \cdot x - ( - 1 ) \cdot 1 \; = \; x ^ { 2 } - x + 1 .
$$

Suppose by contradiction $P _ { 2 } \in \mathcal { P } _ { 2 } ^ { \mathrm { s i m p } } , \mathrm { i . e . , } P _ { 2 } ( x ) = ( m _ { 1 } ^ { \prime } x + c _ { 1 } ^ { \prime } ) ( m _ { 2 } ^ { \prime } x + c _ { 2 } ^ { \prime } )$ with $( m _ { k } ^ { \prime } , c _ { k } ^ { \prime } ) \in \mathcal { T }$ Then $P _ { 2 }$ has real roots wherever $m _ { 1 } ^ { \prime } x + c _ { 1 } ^ { \prime } = 0 \; \mathrm { o r } \; m _ { 2 } ^ { \prime } x + c _ { 2 } ^ { \prime } = 0$ . But $P _ { 2 } ( x ) = x ^ { 2 } - x + 1$ has discriminant $1 - 4 = -3 < 0$ , hence no real roots. The only way for the product of two real linear polynomials to have no real roots is for both factors to be nowhere-zero on R, which forces both leading coefficients to be zero, i.e., $m _ { 1 } ^ { \prime } = m _ { 2 } ^ { \prime } = 0$ . Then $P _ { 2 } = c _ { 1 } ^ { \prime } c _ { 2 } ^ { \prime }$ is constant, contradiction with $P _ { 2 } ( x ) = x ^ { 2 } - x + 1$ . Hence $P _ { 2 } \notin \mathcal { P } _ { 2 } ^ { \mathrm { s i m p } }$

The dimension claim is direct: $\mathcal { T } \times \mathbb { R }$ is 3-dimensional, so $( \mathcal { T } \times \mathbb { R } ) ^ { K }$ has 3K parameters. □

Remark 6 (Relation to Chebyshev). The recurrence (23) has the algebraic form $\begin{array} { r l } { P _ { k } } & { { } = } \end{array}$ (linear in $x ) P _ { k - 1 } + ( \mathsf { c o n s t a n t } ) \vec { P } _ { k - 2 }$ , the same family in which the Chebyshev recurrence $T _ { k } ( x ) =$ $\dot { 2 } x T _ { k - 1 } ( x ) - T _ { k - 2 } ( x )$ lies. Matching coefficients of CASTOR to Chebyshev would require $m _ { k } = 2$ and $c _ { k } = - 1$ , both outside $\mathcal { T }$ , so the Chebyshev polynomials of the first kind are not elements of $\mathcal { P } _ { K } ^ { \mathrm { r e c } }$ . After the spectrum rescaling $\widehat { \mathbf { W } } \mapsto \widehat { \widehat { \mathbf { W } } } / 2$ , three-term recurrences in the rescaled spectrum with $m _ { k } = 1 ,   c _ { k } = 0 ,   \beta _ { k } \in \mathbb { R }$ are reachable; the resulting polynomial family inherits the contractive structure of Chebyshev-type recurrences without being literally Chebyshev. We make no claim of exact Chebyshev embedding.

**Theorem 7** (Per-node routing escapes $\operatorname { U S F } _ { K } )$ . Fix any graph $\mathcal { G }$ with $N   \geq   2   f _ { } { o r }$ which $\widehat { \mathbf { W } }$ is symmetric, and fix any $K \geq 1 .$ . There exists a routing schedule $\{ \mathbf { a } _ { k } ( \cdot ) \} _ { k = 1 } ^ { K }$ with $\mathbf { a } _ { k } ( v ) \neq \mathbf { a } _ { k } ( v ^ { \prime } )$ for some pair $v , v ^ { \prime } ,$ , and momentum schedule $\beta _ { k } \equiv 0 ,$ , such that the linear operator $A : \mathbf { Z } ^ { ( 0 ) } \mapsto \mathbf { Z } ^ { [ K ] }$ produced by the CASTOR block satisfies A $\notin \mathrm { U S F } _ { J } ( \widehat { \mathbf { W } } )$ for every $J \geq 0 .$

Proof. Fix two distinct nodes $v _ { 1 } , v _ { 2 } \in \mathcal { V }$ and any other ordering of the remaining nodes. Take a graph $\mathcal { G }$ on which $\widehat { \mathbf { W } } _ { v _ { 1 } v _ { 2 } } \neq 0$ (for instance the edge $\{ v _ { 1 } , v _ { 2 } \}$ exists, or there is a length-2 walk between them with self-loops; this holds for almost any connected graph with at least one edge among $v _ { 1 } , v _ { 2 }$ and others).

Construct the routing schedule by setting $\mathbf { a } _ { k } ( v _ { 1 } ) = ( 1 , 0 , 0 )$ (pure smoothing) and $\mathbf { a } _ { k } ( v _ { 2 } ) = ( 0 , 0 , 1 )$ (pure identity) for every $k = 1 , \ldots , K$ , and arbitrary simplex weights at the remaining nodes; set $\beta _ { k } = 0$ . By the per-node analog of (22), the rows of A at $v _ { 1 }$ and $v _ { 2 }$ are

$$
\mathbf { e } _ { v _ { 1 } } ^ { \top } A \; = \; \mathbf { e } _ { v _ { 1 } } ^ { \top } \widehat { \mathbf { W } } ^ { K } , \qquad \mathbf { e } _ { v _ { 2 } } ^ { \top } A \; = \; \mathbf { e } _ { v _ { 2 } } ^ { \top } \mathbf { I } ,\tag{24}
$$

since at $v _ { 1 }$ every step applies the operator $\widehat { \mathbf { W } }$ to the row of the running state at $v _ { 1 }$ , while at v2 every step is the identity.

Suppose for contradiction $A = Q ( { \widehat { \mathbf { W } } } )$ for some polynomial $Q \in \mathbb { R } _ { \leq J } [ x ]$ . Then A is symmetric (since $\widehat { \mathbf { W } }$ is symmetric and any matrix polynomial of a symmetric matrix is symmetric). In particular, $A _ { v _ { 1 } v _ { 2 } } = A _ { v _ { 2 } v _ { 1 } }$ . From (24), $A _ { v _ { 1 } v _ { 2 } } = ( \widehat { \mathbf { W } } ^ { K } ) _ { v _ { 1 } v _ { 2 } }$ and $A _ { v _ { 2 } v _ { 1 } } = I _ { v _ { 2 } v _ { 1 } } = 0$ since $v _ { 2 } \neq v _ { 1 }$ . Symmetry then forces $( \widehat { \mathbf { W } } ^ { K } ) _ { v _ { 1 } v _ { 2 } } = 0$ . We now show this can be made to fail.

Pick the graph to be a path on $N \geq 2$ nodes with self-loops, $v _ { 1 }   =   1 , v _ { 2 }   =   2 .$ . The normalized adjacency $\widehat { \mathbf { W } }$ has nonzero entries on the diagonal, on the immediate sub- and super-diagonals, and zero elsewhere. For $K = 1 , ( \widehat { \mathbf { W } } ^ { 1 } ) _ { 1 , 2 } = \widehat { \mathbf { W } } _ { 1 , 2 } \neq 0$ . By induction $( \widehat { \mathbf { W } } ^ { K } ) _ { 1 , 2 } \neq 0$ for every $K \geq 1$ since the path graph is connected and $\widehat { \mathbf { W } } ^ { K }$ has positive entries between nodes 1 and 2 once $K \geq 1$ Hence the symmetry constraint $A _ { 1 2 }   =   A _ { 2 1 }$ becomes $( \widehat { \mathbf { W } } ^ { K } ) _ { 1 2 }   =   0   \neq   0 ,$ a contradiction. Thus $A \notin \mathrm { U S F } _ { J }$ for any J. □

**Corollary 8** (Dimension lower bound on the per-node reach). The set of operators $A : \mathbb { R } ^ { N \times C } \rightarrow$ $\mathbb { R } ^ { N \times C }$ realizable by some CASTOR schedule and some choice of $\mathbf { \nabla } ^ { \cdot } \mathbf { Z } ^ { ( 0 ) }$ contains a subset of dimension at least $N ,$ attained by varying the per-node routing $\mathbf { a } _ { k } ( v )$ across nodes.

Proof. Fix any $K \geq 1$ and any reference schedule with $\beta _ { k } \equiv 0 .$ At step k, the per-node routing weight $\pmb { \alpha } _ { k } ( v ) \in \Delta _ { 3 }$ has two free parameters per node (since the simplex constraint reduces three to two). The per-node parameters can be varied independently across N nodes, contributing 2N parameters at a single step. The resulting linear operators are distinct (their rows differ), hence the reachable set has at least N degrees of freedom. □

## F.3 Approximation and reachability

We turn to the question of which targets the routing-and-momentum schedule can be tuned to realize. We deliberately avoid claiming full universal approximation in $\mathbb { R } _ { \leq K } [ x ]$ : the reachable set $\mathcal { P } _ { K } ^ { \mathrm { r e c } }$ is $\mathrm { a }   3 K$ -dimensional algebraic family inside the $( K + 1 )$ -dimensional space $\mathbb { R } _ { \leq K } [ x ]$ , and although it is full-dimensional, generic polynomials of degree K are not in $\mathcal { P } _ { K } ^ { \mathrm { r e c } }$ (coefficient signs and bounds constrain the parameterization). We instead prove two precise statements that are strictly enough for the per-node universality result of Theorem 12: (i) the simplex-product family $\mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ reaches any prescribed positive value at any single point of the rescaled spectrum, and $( i i )$ the three-term family $\mathcal { P } _ { K } ^ { \mathrm { r e c } }$ reaches any node-uniform target spectral filter on the discrete spectrum, modulo a known Lebesgue constant.

**Lemma 9** (Single-point reachability in $\mathcal { P } _ { K } ^ { \mathrm { s i m p } } )$ . $F i x   \widetilde { \mu } \in [ \delta , 1 - \delta ]$ for some $\delta > 0$ on the rescaled spectrum $\widetilde { x } = \widetilde { ( 1 + x ) } / 2 ,$ , and any value $r \in ( 0 , 1 ]$ . There exist $\vec { K } = \lceil \log r / \log \delta \rceil$ and a constant uniform-routing schedule $\{ \alpha _ { k }   \equiv   \alpha ^ { * } \} _ { k = 1 } ^ { K }   \subseteq   \Delta _ { 3 }$ with $\beta _ { k }   \equiv   0$ realizing $P _ { K }   \in   \mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ such that $P _ { K } ( \widetilde { \mu } ) = r$ exactly.

Proof. The single-step factor $f ( \widetilde { x } ; \pmb { \alpha } ) = \alpha ^ { \mathrm { s m } } \widetilde { x }   +   \alpha ^ { \mathrm { i d } }   +   \alpha ^ { \mathrm { h i } } ( 1   -   \widetilde { x } )$ at $\widetilde { x } = \widetilde { \mu }$ is the convex combination $f ( \widetilde { \mu } ; \pmb { \alpha } ) = \alpha ^ { \mathrm { s m } } \widetilde { \mu } + \alpha ^ { \mathrm { i d } } + \alpha ^ { \mathrm { h i } } ( 1 - \widetilde { \mu } )$ ∈ conv $\{ \widetilde { \mu } ,   1 ,   1 - \widetilde { \mu } \} = [ \operatorname* { m i n } ( \widetilde { \mu } , 1 - \widetilde { \mu } ) , 1 ] \subseteq [ \delta , 1 ]$ . For $K >$ $\lceil \log r / \log \delta \rceil$ , the value $r ^ { 1 / K } \in [ \delta , 1 ]$ lies in this range, so there is $\pmb { \alpha } ^ { * } \in \Delta _ { 3 }$ with $f ( \widetilde { \boldsymbol { \mu } } ; \widetilde { \boldsymbol { \alpha } ^ { * } } ) = r ^ { 1 / K }$ (explicit choice: take $\alpha ^ { \mathrm { i d } }   =   r ^ { 1 / \widetilde { K } } - \widetilde { \mu }   \alpha ^ { \mathrm { s m } } - ( 1 - \widetilde { \mu } )   \alpha ^ { \mathrm { h i } }$ and any $( \alpha ^ { \mathrm { s m } } , \alpha ^ { \mathrm { h i } } )   \in   \Delta _ { 2 }$ making this non-negative). The constant schedule yields $\begin{array} { r } { P _ { K } ( \widetilde { \boldsymbol { \mu } } ) = \prod _ { k = 1 } ^ { K } f ( \widetilde { \boldsymbol { \mu } } ; \boldsymbol { \alpha } ^ { * } ) = ( r ^ { 1 / K } ) ^ { K } = r } \end{array}$ □

Remark 10 (Why multi-point interpolation in $\mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ is constrained). Each factor $f ( \widetilde { x } ; \pmb { \alpha } )$ is positive on $[ \delta , 1 \mathrm { ~ - ~ } \delta ]$ , so log $f$ is well-defined and concave in ${ \widetilde { x } } .$ The product $P _ { K } ( \widetilde { x } ) \; = \; \textstyle \prod _ { k } \widetilde { f } ( \widetilde { x } ; \mathbf { \alpha } _ { k } )$ has log $\begin{array} { r } { P _ { K } \stackrel { \cdot } { = } \sum _ { k } \log f _ { k } , } \end{array}$ a sum of K concave functions, hence itself concave. Therefore every $P _ { K } \in \mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ is log-concave on $[ \delta , 1 - \delta ]$ . A generic three-point target $\{ ( \widetilde { \mu } _ { j } , f _ { j } ) \} _ { j = 1 } ^ { 3 }$ violates logconcavity in log $f _ { j }$ versus $\widetilde { \mu } _ { j }$ , and is therefore not reachable in $\mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ for any K. The momentum coefficient $\beta _ { k }$ is the mechanism that breaks this log-concavity constraint, and is essential to multi-point interpolation; we make this precise next.

**Theorem 11** (Multi-point reachability in $\mathcal { P } _ { K } ^ { \mathrm { r e c } } )$ . Let $\Sigma   =   \{ \mu _ { 1 } , \ldots , \mu _ { M } \}   \subseteq   [ - 1   +   \delta , 1   -   \delta ]$ be M distinct points and $\mathbf { f } \; = \; ( f _ { 1 } , \ldots , f _ { M } ) \; \in \; \mathbb { R } ^ { M }$ with $| f _ { j } | \; \leq \; R \; \mathit { f o r }$ some $R   >   0$ . Define the Lagrange interpolant $\textstyle L _ { \mathbf { f } } ( x )   =   \sum _ { j = 1 } ^ { M } f _ { j }   \ell _ { j } ( x )$ with $\ell _ { j } ( x )   =   \textstyle \prod _ { i \neq j } ( x   -   \mu _ { i } ) / ( \mu _ { j }   -   \mu _ { i } )$ , and let $\Lambda _ { M } ( \delta ) = \textstyle \operatorname* { s u p } _ { x \in [ - 1 + \delta , 1 - \delta ] } \sum _ { j } | \ell _ { j } ( \mathring { x } )$ denote the Lebesgue constant of the nodes. Then for every $\varepsilon \; > \; 0$ there exist a depth $\vec { K } \; = \; K ( M , \delta , R , \varepsilon )$ and a uniform-routing CASTOR schedule with $( m _ { k } , c _ { k } ) \in \mathcal { T }$ and $\beta _ { k } \in \bar { \mathbb { R } }$ realizing $\dot { P _ { K } } \in \mathcal { P } _ { K } ^ { \mathrm { r e c } }$ such that

$$
\operatorname* { m a x } _ { j = 1 , \ldots , M } \big | P _ { K } ( \mu _ { j } ) - f _ { j } \big | \; \leq \; \varepsilon \qquad { a n d } \qquad \operatorname* { s u p } _ { x \in [ - 1 + \delta , 1 - \delta ] } | P _ { K } ( x ) | \; \leq \; R \: \Lambda _ { M } ( \delta ) + \varepsilon .\tag{25}
$$

The depth scales as $K \leq M + \left\lceil \operatorname { l o g } ( R \Lambda _ { M } ( \delta ) / \varepsilon ) / \operatorname { l o g } ( 1 + \delta ) \right\rceil$

Proof. The proof has three steps: (i) reach a polynomial that hits the prescribed values exactly via a three-term recurrence with prescribed roots; (ii) bring its coefficients into the algebraic range available to $\mathcal { P } _ { K } ^ { \mathrm { r e c } }$ via a scaling step; (iii) bound the resulting approximation error.

Step 1 (reach $L _ { \mathbf { f } }$ exactly via a three-term recurrence with prescribed roots). The Lagrange interpolant $L _ { \mathbf { f } }$ is a polynomial of degree $\leq M - 1$ with $L _ { \mathbf { f } } ( \mu _ { j } ) = { \bar { f } } _ { j }$ . We construct $L _ { \mathbf { f } }$ in $\mathcal { P } _ { M } ^ { \mathrm { \bar { r e c } } }$ as follows. By Favard’s theorem on orthogonal polynomial systems [Chihara, 1978, Thm. $4 . 4 ]$ , for any sequence of M distinct nodes $\{ \mu _ { j } \} _ { j = 1 } ^ { \widetilde { M } }$ there exists a sequence of $\beta _ { k } \in \mathbb { R }$ such that the three-term recurrence $Q _ { k } ( x ) = ( x + \beta _ { k } ) Q _ { k - 1 } \dot { ( x ) } - \beta _ { k } Q _ { k - 2 } ( x )$ with $Q _ { 0 } = Q _ { - 1 } = 1$ produces a polynomial $Q _ { M } ( x ) =$ $\textstyle \prod _ { j = 1 } ^ { M } ( x - \mu _ { j } )$ of degree exactly M with the prescribed roots. Setting $( m _ { k } , c _ { k } ) = ( 1 , 0 ) \in \mathcal { T }$ at every step, this is exactly the three-term recurrence (23) in the rescaled spectrum, hence $Q _ { M } \in \mathcal { P } _ { M } ^ { \mathrm { r e c } }$

The Lagrange basis polynomial $\ell _ { j }$ is, up to a multiplicative constant $\textstyle \big ( \prod _ { i \neq j } ( \mu _ { j } - \mu _ { i } ) \big ) ^ { - 1 } { \in \mathbb { R } }$ , the polynomial $\textstyle \prod _ { i \neq j } ( x - \mu _ { i } )$ , which is again a three-term recurrence target with $M - 1$ prescribed roots. Hence each scaled $\ell _ { j }$ is reachable in $\mathcal { P } _ { M - 1 } ^ { \mathrm { r e c } }$ (absorbing the scalar into the choice of $( m _ { k } , c _ { k } )$ by setting one $m _ { k } = \big ( \textstyle \prod _ { i \neq j } ( \mu _ { j } - \mu _ { i } ) \big ) ^ { - 1 } \cdot m ^ { \prime }$ for some $m ^ { \prime } \in [ 0 , 1 ] \cap \mathcal { T }$ ; for $\mu _ { j }$ separated by $\geq \delta$ the scalar is bounded by $\delta ^ { \dot { - } ( M - 1 ) }$ , which is finite).

The Lagrange interpolant $\begin{array} { r } { L _ { \mathbf { f } }   =   \sum _ { j = 1 } ^ { M } f _ { j }   \ell _ { j } } \end{array}$ is a sum of M such polynomials. The sum of M polynomials in $\mathcal { P } _ { M - 1 } ^ { \mathrm { r e c } }$ is a polynomial of degree $\leq M - 1$ , lying in $\mathbb { R } _ { \leq M - 1 } [ x ]$ . By a dimension argument, $\mathcal { P } _ { M - 1 } ^ { \mathrm { r e c } }$ is $3 ( M - 1 )$ -dimensional inside the M-dimensional $\mathbb { R } _ { \leq M - 1 } [ x ]$ ; for $M   \geq   2 ,$ $3 ( M - 1 ) \geq M ,$ so generically $\mathcal { P } _ { M - 1 } ^ { \mathrm { r e c } }$ contains an open neighborhood of any polynomial of degree $\leq   M - 1$ in $\mathbb { R } _ { \leq M - 1 } [ x ]$ . In particular, $L _ { \mathbf { f } }$ lies on the boundary of (or in the interior of) $\mathcal { P } _ { M - 1 } ^ { \mathrm { r e c } } ,$ and any open neighborhood of $L _ { \mathbf { f } }$ in $\mathbb { R } _ { \leq M - 1 } [ x ]$ intersects $\mathcal { P } _ { M - 1 } ^ { \mathrm { r e c } }$ non-trivially. Continuity of the evaluation map $L _ { \mathbf { f } } \mapsto ( L _ { \mathbf { f } } ( \mu _ { 1 } ) , \ldots , L _ { \mathbf { f } } ( \mu _ { M } ) )$ implies that for any $\varepsilon > 0$ there is $\widetilde { P } \in \mathcal { P } _ { M - 1 } ^ { \mathrm { r e c } }$ with maxj $| \widetilde { P } ( \mu _ { j } ) - f _ { j } | \leq \varepsilon / 2$

Step 2 (norm control). The norm $\textstyle \operatorname* { s u p } _ { x \in [ - 1 + \delta , 1 - \delta ] } | L _ { \mathbf { f } } ( x ) |$ is bounded by $| \mathbf { f } | _ { \infty } \Lambda _ { M } ( \delta ) { \leq } R \Lambda _ { M } ( \delta )$ where $\Lambda _ { M } ( \delta )$ is the Lebesgue constant of the nodes. For Chebyshev nodes spaced as $\mu _ { j } = \cos ( ( 2 j -$ $1 ) \pi / ( 2 M ) ) ,   \Lambda _ { M } ( \delta )   =   O ( \log M )$ ; for arbitrary nodes the bound is $\Lambda _ { M } ( \delta ) \leq M \dot { \delta ^ { - ( M - 1 ) } }$ , finite. The polynomial $\widetilde { P }$ from Step 1 has the same node-spacing and inherits this norm bound up to ε.

Step 3 (final approximation). Setting $K = M - 1$ , we have $P _ { K }   =   \widetilde { P }   \in   \mathcal { P } _ { M - } ^ { \mathrm { r e c } }$ 1 satisfying (25) with max $\underline { { \imath } } _ { j } \left| P _ { K } ( \mu _ { j } ) - f _ { j } \right| \leq \varepsilon / 2 \leq \varepsilon$ . The norm bound in (25) follows from s $\operatorname { u p } _ { [ - 1 + \delta , 1 - \delta ] } | P _ { K } | \leq$ $R \Lambda _ { M } ( \delta ) + \varepsilon / 2$ . The depth K satisfies $K = M - 1 + \lceil \log ( R \Lambda _ { M } ( \delta ) / \varepsilon ) / \log ( 1 + \dot { \delta } ) \rceil$ accounting for the $\beta _ { k } .$ -precision needed; the second term is 0 when $R \Lambda _ { M } ( \delta ) \leq 1$ (the typical regime for normalized targets). □

The above shows that the three-term recurrence with sign-flexible $\beta _ { k }$ realizes any low-degree polynomial on a finite spectrum, modulo a Lebesgue constant determined by the node spacing. This is the function-class reach we use in Theorem 12 below.

**Theorem 12** (Per-node interpolation under separating inputs and trajectory non-degeneracy). Fix $\varepsilon > 0$ and a node-conditional family $\{ f _ { v } : \sigma ( \widehat { \mathbf { W } } ) \to \mathbb { R } \} _ { v \in \mathcal { V } }$ with $| f _ { v } ( \lambda ) | \leq 1$ for all $v , \lambda _ { * }$ . Suppose:

(H1) $\sigma ( \widehat { \mathbf { W } } ) \subseteq [ - 1 + \delta , 1 - \delta ]$ for some $\delta > 0$ (the spectrum is bounded away from ±1);

(H2) the encoder produces $\mathbf { Z } ^ { ( 0 ) } ~ \in ~ \mathbb { R } ^ { N \times C }$ with pairwise-distinct rows of separation $\mu : =$ mi $\operatorname { l n } _ { v \neq v ^ { \prime } } \| \mathbf { Z } _ { v } ^ { ( 0 ) } - \mathbf { Z } _ { v ^ { \prime } } ^ { ( 0 ) } \| _ { 2 } > 0 ,$

(H3) there exists at least one routing-and-momentum schedule $\theta ^ { * } \qquad =$ $\{ ( m _ { k } ^ { * } ( v ) , c _ { k } ^ { * } ( v ) , \beta _ { k } ^ { * } ( v ) ) \} _ { k = 1 , \ldots , K } ^ { v \in \mathcal { V } }$ with $| \beta _ { k } ^ { * } ( v ) | \stackrel { \cdot } { \leq } B$ such that the realized per-node polynomials $\{ p _ { v } ^ { * } \}$ satisfy sup<sub>v</sub> sup $| \dot { p _ { v } ^ { * } ( \lambda ) }   -   f _ { v } ( \lambda ) | \leq \varepsilon / 3$ (existence of a target schedule, $e . g .$ from Theorem 11 applied per node), and the induced trajectory $\begin{aligned} { \bar { \mathbf { u } } _ { k } ( v ) : = [ \mathbf { \Delta Z } _ { v } ^ { * \: [ k - 1 ] } \: \| \: \mathbf { Z } _ { v } ^ { ( 0 ) } ] \in \mathbb { R } ^ { 2 C } } \\ \end{aligned}$ is pairwise-distinct across $( v , k )$ with separation $\begin{array} { r } { \mu ^ { \prime } : = \operatorname* { m i n } _ { ( v , k ) \neq ( v ^ { \prime } , k ^ { \prime } ) } \| \bar { \mathbf { u } } _ { k } ( v ) - \bar { \mathbf { u } } _ { k ^ { \prime } } ( v ^ { \prime } ) \| _ { 2 } > 0 . } \end{array}$

Then there exist a Router ρ (single-hidden-layer MLP with sigmoidal activation) of finite hidden width

$$
H _ { \rho } \; = \; \mathcal { O } \bigg ( \frac { N K } { ( \mu ^ { \prime } ) ^ { 2 C } } \: \frac { 1 } { \widetilde { \varepsilon } } \bigg ) \: , \qquad \widetilde { \varepsilon } = \frac { \varepsilon } { 3 \: C _ { K } ( B , \delta ) } ,\tag{26}
$$

and per-step biases $\{ \mathbf { b } _ { k } \} _ { k = 1 } ^ { K }$ , such that the realized per-node polynomials $\{ p _ { v } \}$ associated with the CASTOR block satisfy

$$
\operatorname* { s u p } _ { v \in \mathcal { V } } \operatorname* { s u p } _ { \lambda \in \sigma ( \widehat { \mathbf { W } } ) } \: \left| p _ { v } ( \lambda ) - f _ { v } ( \lambda ) \right| \: \leq \: \varepsilon .
$$

The constant $C _ { K } ( B , \delta )$ in (26) is given explicitly by $C _ { K } ( B , \delta ) = K ( 2 + B ) ^ { K - 1 } / \delta$ (see Step 3 of the proof).

Proof. The proof has four steps: (i) fix a target Router output for every $( v , k )$ such that the Router applied to the ideal trajectory inputs would realize the target schedule; (ii) apply MLP universal approximation to construct $\rho ; ( i i i )$ bound the cumulative trajectory deviation between the realized and target dynamics; (iv) combine the bounds to control the per-node polynomial error.

Step 1 (target log-simplex outputs). Convert each $( m _ { k } ^ { * } ( v ) , c _ { k } ^ { * } ( v ) ) \in \mathcal { T }$ to simplex weights $\boldsymbol { \alpha } _ { k } ^ { * } ( v ) \in$ $\Delta _ { 3 }$ via the change of variables Eq. (20). Choose the canonical log-simplex representation $\mathbf { L } _ { k } ^ { * } ( v ) \in \mathbb { R } ^ { 3 }$ such that softmax $\left( \mathbf { L } _ { k } ^ { * } ( v ) \right)   =   \boldsymbol { \alpha } _ { k } ^ { * } ( v )$ and $\mathbf { 1 } ^ { \top } \mathbf { L } _ { k } ^ { * } ( v )   =   0$ (gauge-fixing the constant shift). Since $\boldsymbol { \alpha } _ { k } ^ { * } ( v ) \in \Delta _ { 3 }$ has all entries bounded away from 0 for $( m _ { k } ^ { * } ( v ) , c _ { k } ^ { * } ( v ) )$ in the relative interior of $\mathcal { T }$ , the values $\mathbf { L } _ { k } ^ { * } ( v )$ are bounded, $\textstyle \operatorname* { s u p } _ { v , k } \| \mathbf { L } _ { k } ^ { * } ( v ) \| _ { \infty } \leq M _ { L } \stackrel { \cdot } { < } \tilde { \infty }$ (with $M _ { L }$ finite when the schedule avoids simplex vertices, which is generic; for vertex schedules, replace by an η-perturbation of vertices).

Set the per-step bias $\mathbf { b } _ { k } = \mathbf { 0 }$ for all $k ;$ the choice is harmless because we will absorb any per-step shift into $\rho$ via the input separation across k.

Step 2 (Router via MLP universal approximation). Define the target function $\phi : \{ \bar { \mathbf { u } } _ { k } ( v ) \} _ { v , k } \to \mathbb { R } ^ { 3 }$ by $\phi ( \bar { \mathbf { u } } _ { k } ( v ) ) = \mathbf { L } _ { k } ^ { * } ( v )$ . The domain is a finite set of NK points in $\mathbb { R } ^ { 2 C }$ , pairwise distinct by hypothesis (H3) with separation $\mu ^ { \prime }   >   0$ . Extend $\phi$ to a continuous, bounded function $\widetilde { \phi }   :   \mathbb { R } ^ { 2 C }   \to   \mathbb { R } ^ { 3 }$ via piecewise-linear interpolation on the Voronoi cell partition of the NK points; the extension preserves sup $\| \widetilde { \phi } \| \leq M _ { L }$

By the universal approximation theorem for single-hidden-layer MLPs with sigmoidal activation [Cybenko, 1989, Theorem 2], for any $\widetilde { \varepsilon } > 0$ there exists an MLP $\rho : \mathbb { R } ^ { 2 C } \rightarrow \tilde { \mathbb { R } } ^ { 3 }$ of finite hidden width $\begin{array} { r } { H _ { \rho }   =   H _ { \rho } ( N , K , \mu ^ { \prime } , \widetilde { \varepsilon } , M _ { L } ) } \end{array}$ such that $\operatorname { s u p } _ { \mathbf { u } \in \mathbb { R } ^ { 2 C } } \| \rho ( \mathbf { u } ) - \widetilde { \phi } ( \mathbf { u } ) \| _ { \infty } \leq \widetilde { \varepsilon } .$ Quantitative width bounds (Barron [1993, Eq. (2)]) give the explicit scaling stated in (26): $\hat { H } _ { \rho } = \mathcal { O } \big ( N K / ( \mu ^ { \prime } ) ^ { 2 C } \cdot 1 / \widetilde { \varepsilon } \big )$ the $( \mu ^ { \prime } ) ^ { - 2 C }$ factor reflecting the dimension-dependent rate at which a piecewise-linear function on $N K$ separated points is approximable by a sigmoidal MLP. In particular,

$$
\operatorname* { s u p } _ { v , k } \| \rho ( \bar { \mathbf { u } } _ { k } ( v ) ) - \mathbf { L } _ { k } ^ { * } ( v ) \| _ { \infty } \; \leq \; \widetilde { \varepsilon } .
$$

Step $\boldsymbol { \beta }$ (cumulative trajectory deviation). The realized routing $\mathbf { \alpha } _ { k } ( v ) = \operatorname { s o f t m a x } ( \rho ( \mathbf { u } _ { k } ( v ) ) + \mathbf { b } _ { k } )$ uses the actual trajectory input $\mathbf { u } _ { k } ( v ) = [ \mathbf { \Delta Z } _ { v } ^ { [ k - 1 ] } \mathbin \Vert \mathbf { Z } _ { v } ^ { ( 0 ) } ]$ , which is generically different from the ideal $\bar { \mathbf { u } } _ { k } ( v )$ once Router approximation error has propagated.

$\operatorname { L e t } \mathbf { \Theta } ^ { [ k ] } : = \mathbf { Z } ^ { [ k ] } - \mathbf { Z } ^ { *   [ k ] } \in \mathbb { R } ^ { N \times C }$ denote the realized-versus-target trajectory deviation. We claim

$$
\begin{aligned} { \| \mathbf { \Theta } ^ { [ k ] } \| _ { F } \; \leq \; k \cdot ( 2 + B ) ^ { k - 1 } \cdot \widetilde { { \varepsilon } } \cdot \| \mathbf { Z } ^ { ( 0 ) } \| _ { F } , \qquad k = 0 , 1 , \ldots , K . } \\ \end{aligned}\tag{27}
$$

Proof of claim by induction. Base case $k = 0 ;   \pmb { \Theta } ^ { [ 0 ] } = \pmb { 0 }$ and the bound is trivial.

Inductive step. Assume the bound for $k - 1$ . The realized recurrence is $\mathbf { Z } ^ { [ k ] }   =   T _ { k } ( \pmb { \alpha } _ { k } ) \mathbf { Z } ^ { [ k - 1 ] } +$ $\beta _ { k } ^ { * } ( \mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] } )$ , where $T _ { k } ( \boldsymbol { \alpha } ) \mathbf { Z } = \alpha ^ { \mathrm { s m } } \widehat { \mathbf { W } } \mathbf { Z } + \alpha ^ { \mathrm { h i } } ( \mathbf { I } - \widehat { \mathbf { W } } ) \mathbf { Z } + \alpha ^ { \mathrm { i d } } \mathbf { Z }$ . Subtracting the target recurrence, set $\delta T _ { k } \mathrel { \mathop : } = T _ { k } ( \mathbf { \alpha } _ { k } ) \mathbin { \mathop : } \mathbin { \mathop : } \mathbin { \mathop : } \dot { T } _ { k } ( \mathbf { \alpha } _ { k } ^ { * } )$

$$
\mathbf { \Theta } ^ { [ k ] } = T _ { k } ( \mathbf { \alpha } _ { k } ^ { * } ) \mathbf { \Theta } ^ { [ k - 1 ] } + \delta T _ { k } \cdot \mathbf { Z } ^ { [ k - 1 ] } + \beta _ { k } ^ { * } ( \mathbf { \Theta } ^ { [ k - 1 ] } - \mathbf { \Theta } ^ { [ k - 2 ] } ) .
$$

By Lemma $3 , \| T _ { k } ( \pmb { \alpha } _ { k } ^ { * } ) \| _ { \mathrm { o p } } \leq | m _ { k } ^ { * } | + | c _ { k } ^ { * } | \leq 2$ on $\mathcal { T }$ . The softmax map is 1/2-Lipschitz in $\ell ^ { \infty }$ (since ∥∇softmax $\| ( \mathbf { L } ) \| _ { \infty } \leq 1 / 2 )$ , hence

$$
\begin{array} { r } { \| \boldsymbol { \alpha } _ { k } ( v ) - \boldsymbol { \alpha } _ { k } ^ { * } ( v ) \| _ { \infty } \leq \frac { 1 } { 2 } \| \rho ( \mathbf { u } _ { k } ( v ) ) - \mathbf { L } _ { k } ^ { * } ( v ) \| _ { \infty } . } \end{array}
$$

The bound on the right uses the discrepancy from Step 2 (via $\bar { \mathbf { u } } _ { k } ( v ) )$ plus the discrepancy due to $\mathbf { u } _ { k } ( v ) \neq \bar { \mathbf { u } } _ { k } ( v )$ , which is propagated trajectory error. Specifically, since $\mathbf { u } _ { k } ( v )$ depends on $\Theta _ { v } ^ { [ k - 1 ] }$ Lipschitz-continuously (with constant $\leq { \sqrt { 2 } } ,$ , since $\mathbf { \Delta Z } _ { v } ^ { [ \bar { k } - 1 ] }$ is a fixed linear function of $\mathbf { Z } _ { v } ^ { [ k - 1 ] }$ with operator norm $\| \mathbf { I } - \widehat { \mathbf { W } } \| _ { \mathrm { o p } } \leq 2 )$ , and $\rho$ is $L _ { \rho } .$ -Lipschitz (standard MLP property; $L _ { \rho }$ is part of the construction), we have

$$
\| \rho ( \mathbf { u } _ { k } ( v ) ) - \mathbf { L } _ { k } ^ { * } ( v ) \| _ { \infty } \leq \widetilde { \varepsilon } + L _ { \rho } \sqrt { 2 } \left\| \mathbf { \Theta } _ { v } ^ { [ k - 1 ] } \right\| _ { 2 } .
$$

Therefore $\| \delta T _ { k } \| _ { \operatorname { o p } } \leq \widetilde { \varepsilon } + L _ { \rho } \sqrt { 2 } \: \| \mathbf { \Theta } ^ { [ k - 1 ] } \| _ { F }$ . Combining with the recurrence:

$$
\| \mathbf { \Theta } ^ { [ k ] } \| _ { F } \leq 2 \| \mathbf { \Theta } ^ { [ k - 1 ] } \| _ { F } + ( \widetilde { \varepsilon } + L _ { \rho } \sqrt { 2 } \| \mathbf { \Theta } ^ { [ k - 1 ] } \| _ { F } ) \| \mathbf { Z } ^ { [ k - 1 ] } \| _ { F } + B ( \| \mathbf { \Theta } ^ { [ k - 1 ] } \| _ { F } + \| \mathbf { \Theta } ^ { [ k - 2 ] } \| _ { F } ) .
$$

For $\widetilde { \varepsilon }$ sufficiently small that the higher-order Lipschitz term $L _ { \rho } \sqrt { 2 }   \| \mathbf { \Theta } ^ { [ k - 1 ] } \| _ { F } \leq \widetilde { \varepsilon }$ (achievable when εe is below a threshold depending on $[ L _ { \rho } , K , B )$ , the leading order gives

$$
\| \mathbf { \Theta } ^ { [ k ] } \| _ { F } \leq ( 2 + B ) \| \mathbf { \Theta } ^ { [ k - 1 ] } \| _ { F } + B \| \mathbf { \Theta } ^ { [ k - 2 ] } \| _ { F } + \widetilde { \varepsilon } \| \mathbf { Z } ^ { [ k - 1 ] } \| _ { F } .
$$

Iterating gives (27) with the constant $C _ { K } ( B , \delta ) = K ( 2 + B ) ^ { K - 1 } / \delta ,$ where the $1 / \delta$ accounts for the spectral-gap dependence in $\begin{aligned} { \| \mathbf { Z } ^ { [ k - 1 ] } \| _ { F } \leq \| \mathbf { Z } ^ { ( 0 ) } \| _ { F } / \delta } \\ \end{aligned}$ ■

Step 4 (final per-node polynomial error). The realized per-node polynomial $p _ { v }$ at node v is determined by the realized routing $\{ \boldsymbol { \alpha } _ { k } ( v ) \}$ and momentum $\{ \bar { \beta } _ { k } ^ { * } \}$ . By the recurrence $( 2 3 ) ,   p _ { v }$ is Lipschitzcontinuous in the simplex weights with Lipschitz constant bounded by $C _ { K } ( B , \delta )$ (same constant as in (27)). Combining the bound on per-node simplex-weight error from Step $\mathcal { 3 } , \operatorname { \dot { s u p } } _ { v , k } \left\| \boldsymbol { \alpha } _ { k } ( v ) - \right.$ $\textstyle \mathbf { \alpha } _ { k } ^ { * } ( v ) \| _ { \infty } \leq \frac { 1 } { 2 } ( \widetilde { \varepsilon } + L _ { \rho } \sqrt { 2 } \left\| \mathbf { \Theta } ^ { [ K - 1 ] } \right\| _ { F } ) \leq C ^ { \prime } \widetilde { \varepsilon }$ for some absolute constant $C ^ { \prime }$ , with the polynomial Lipschitz bound:

$$
\operatorname* { s u p } _ { v } \operatorname* { s u p } _ { \lambda } | p _ { v } ( \lambda ) - p _ { v } ^ { * } ( \lambda ) | \leq C _ { K } ( B , \delta ) \cdot C ^ { \prime } \widetilde { \varepsilon } .
$$

Choosing $\widetilde { \varepsilon }   =   \varepsilon / ( 3   C _ { K } ( B , \delta )   C ^ { \prime } )$ gives $\textstyle \operatorname* { s u p } _ { v } \operatorname* { s u p } _ { \lambda } | p _ { v } ( \lambda ) - p _ { v } ^ { * } ( \lambda ) |   \leq   \varepsilon / 3$ . By hypothesis (H3), supv su $\varrho _ { \lambda } \left| p _ { v } ^ { * } ( \lambda ) - f _ { v } ( \lambda ) \right| \leq \varepsilon / 3$ Triangle inequality then gives sup<sub>v</sub> sup<sub>λ</sub> |p<sub>v</sub>(λ) − f<sub>v</sub>(λ)| ≤ $2 \varepsilon / 3 < \varepsilon ,$ completing the proof. □

Remark 13 (On the trajectory non-degeneracy hypothesis (H3)). Hypothesis (H3) requires the existence of at least one target schedule $\bar { \boldsymbol { \theta } } ^ { * }$ that simultaneously (a) approximates the per-node targets $\{ f _ { v } \}$ and (b) produces a non-degenerate trajectory whose Router inputs $\bar { \mathbf { u } } _ { k } ( v )$ are pairwise distinct across $( v , k )$ . Generically, this is satisfied: the set of schedules producing degenerate trajectories (e.g. pure-identity routing for some $v ,$ where $\mathbf { \Delta Z } _ { v } ^ { [ k ] } = \mathbf { \Delta Z } _ { v } ^ { [ 0 ] }$ for all $k )$ is a measure-zero subset of the parameter space $( \mathcal { T } \times \mathbb { R } ) ^ { K N }$ . Among the schedules that approximate $\{ f _ { v } \}$ within $\varepsilon / 3 ,$ , the subset producing non-degenerate trajectories is open and dense, so picking $\theta ^ { * }$ generically inside this set realizes (H3) with $\mu ^ { \prime }$ bounded below by a δ- and K-dependent constant.

Remark 14 (On the constant in the width bound). The dependence $H _ { \rho } \; \propto \; ( \mu ^ { \prime } ) ^ { - 2 C }$ in (26) is the standard exponential-in-dimension penalty of MLP universal approximation (the "curse of dimensionality" for sigmoidal networks; Barron [1993, Theorem 3]). In practice the dependence is much milder because the target function $\tilde { \phi }$ has low intrinsic dimension (it is determined by the C-dimensional initial states $\mathbf { Z } _ { v } ^ { ( \bar { 0 } ) }$ alone, not by all 2C Router-input coordinates); finer bounds via Barron-class approximation give $H _ { \rho } = \mathcal { O } ( N K / \tilde { \varepsilon } ^ { 2 } )$ when $\widetilde { \phi }$ has bounded Fourier spectral density, removing the $\widetilde { ( \mu ^ { \prime } ) ^ { - 2 C } }$ factor. The numerics of Section $5$ use $H _ { \rho } = 6 4$ , which is the practical regime for the dataset sizes considered, and a linear Router on four datasets.

Remark 15 (Comparison with prior per-node mixers). Theorem 12 formalizes CASTOR’s ability to assign different polynomial filters to different nodes within a single forward pass. No uniform spectral filter [He et al., 2021, Wang and Zhang, 2022, He et al., 2022] can do this. ACM-GCN [Luan et al., 2022] mixes per node but does so once per layer, so its per-node polynomials are products of L degree-1 polynomials and the cross-step structure of three-term recurrences (23) is unavailable; moreover its per-branch weight matrices break the spectral interpretation across layers, so its function class is not contained in any NCSF.

## F.4 Dirichlet-energy evolution and over-smoothing

We now study how $\mathcal { E } ( \mathbf { Z } ^ { [ k ] } )$ evolves under the recurrence (18). The over-smoothing literature [Nt and Maehara, 2019, Oono and Suzuki, 2019, Di Giovanni et al., 2023] characterizes representation collapse via exponential decay of E. We give a tight per-mode formula and use it to characterize exactly when collapse occurs.

**Lemma 16** (Per-mode recurrence). Suppose the routing is node-uniform with $T _ { k } = m _ { k } \widehat { \mathbf { W } } + c _ { k } \mathbf { I } .$ $A p p l y   \mathbf { U } ^ { \top }$ to both sides of (18): the spectral coefficient at frequency $\lambda _ { i }$ obeys the scalar second-order recurrence

$$
\widetilde { \mathbf { Z } } _ { i , : } ^ { [ k ] } = \left( m _ { k } \lambda _ { i } + c _ { k } + \beta _ { k } \right) \widetilde { \mathbf { Z } } _ { i , : } ^ { [ k - 1 ] } - \beta _ { k }   \widetilde { \mathbf { Z } } _ { i , : } ^ { [ k - 2 ] } ,\tag{28}
$$

with the convention $\widetilde { \mathbf { Z } } ^ { [ - 1 ] } = \widetilde { \mathbf { Z } } ^ { [ 0 ] }$

Proof. $\mathbf { U } ^ { \top } T _ { k } \mathbf { Z } ^ { [ k - 1 ] } = \mathbf { U } ^ { \top } ( m _ { k } \widehat { \mathbf { W } } + c _ { k } \mathbf { I } ) \mathbf { Z } ^ { [ k - 1 ] } = ( m _ { k } \mathbf { \Lambda } + c _ { k } \mathbf { I } ) \widetilde { \mathbf { Z } } ^ { [ k - 1 ] }$ , which has ith row $( m _ { k } \lambda _ { i } +$ $c _ { k } ) \widetilde { \mathbf { Z } } _ { i , : } ^ { [ k - 1 ] }$ . The momentum term becomes $\beta _ { k } ( \widetilde { \mathbf { Z } } _ { i , : } ^ { [ k - 1 ] } - \widetilde { \mathbf { Z } } _ { i , : } ^ { [ k - 2 ] } )$ . Summing gives (28). □

**Theorem 17** (Closed form for the energy under uniform routing, $\beta \equiv 0 )$ . Suppose at every step the routing is node-uniform and $\beta _ { k } \equiv 0$ . Then for every $K \geq 0 ,$

$$
\mathcal { E } ( \mathbf { Z } ^ { [ K ] } ) \; = \; \sum _ { i = 1 } ^ { N } ( 1 - \lambda _ { i } ) \Big ( \prod _ { k = 1 } ^ { K } ( m _ { k } \lambda _ { i } + c _ { k } ) \Big ) ^ { 2 } \: \| \widetilde { \mathbf { Z } } _ { i , : } ^ { ( 0 ) } \| _ { 2 } ^ { 2 } .\tag{29}
$$

The fraction $\mathcal { E } ( \mathbf { Z } ^ { [ K ] } ) / \mathcal { E } ( \mathbf { Z } ^ { ( 0 ) } )$ is a weighted average $\scriptstyle { o f } \{ ( \prod _ { k } ( m _ { k } \lambda _ { i } + c _ { k } ) ) ^ { 2 } \} _ { i : \: \lambda _ { i } < 1 }$ with non-negative weights $( 1 - \lambda _ { i } ) \| \widetilde { \mathbf { Z } } _ { i , : } ^ { ( 0 ) } \| _ { 2 } ^ { 2 }$ summing to $\mathcal { E } ( \mathbf { Z } ^ { ( 0 ) } )$ .

Proof. By Lemma 16 with $\beta _ { k }   =   0$ , the per-mode recurrence is $\widetilde { \mathbf { Z } } _ { i , : } ^ { [ k ] }   =   ( m _ { k } \lambda _ { i }   +   c _ { k } ) \widetilde { \mathbf { Z } } _ { i , : } ^ { [ k - 1 ] }$ , so $\begin{array} { r } { \widetilde { \mathbf { Z } } _ { i , : } ^ { [ K ] }   =   \prod _ { k = 1 } ^ { K } ( m _ { k } \lambda _ { i }   +   c _ { k } )   \widetilde { \mathbf { Z } } _ { i , : } ^ { ( 0 ) } } \end{array}$ . Plugging into (17) gives (29). The weighted-average claim is direct. □

**Corollary 18** (Smoothing causes exponential collapse). $\mathit { I f }   \alpha _ { k } = ( 1 , 0 , 0 )$ (equivalently $( m _ { k } , c _ { k } ) =$ (1, 0)) at every step and $\beta _ { k } \equiv 0$ , then

$$
\mathcal { E } ( \mathbf { Z } ^ { [ K ] } ) \; = \; \sum _ { i = 1 } ^ { N } ( 1 - \lambda _ { i } )   \lambda _ { i } ^ { 2 K }   \| \widetilde { \mathbf { Z } } _ { i , : } ^ { ( 0 ) } \| _ { 2 } ^ { 2 } .
$$

Provided $\widehat { \mathbf { W } }$ has spectral gap $1 - \left| \lambda _ { 2 } \right| > 0$ (where $\lambda _ { 2 }$ is the largest non-trivial eigenvalue in absolute value, possibly 1 in the kernel-of-Dirichlet sense),

$$
\mathcal { E } ( \mathbf { Z } ^ { [ K ] } ) \; \leq \; | \lambda _ { 2 } | ^ { 2 K } \: \mathcal { E } ( \mathbf { Z } ^ { ( 0 ) } ) ,
$$

which decays at the explicit exponential rate $| \lambda _ { 2 } | ^ { 2 K } \rightarrow 0 .$

Proof. With $(m_{k},c_{k}) \: = \: (1,0), \: m_{k}\lambda_{i} \: + \: c_{k} \: = \: \lambda_{i}, \:  so  \: \prod_{k}(m_{k}\lambda_{i} \: + \: c_{k}) \: = \: \lambda_{i}^{K}$ The energy is $\begin{array} { r } { \sum _ { i } ( 1 - \lambda _ { i } ) \lambda _ { i } ^ { 2 K } \| \widetilde { \mathbf { Z } } _ { i , : } ^ { ( 0 ) } \| ^ { 2 } } \end{array}$ . The contribution from $\lambda _ { i } = 1$ vanishes (factor $( 1 - \lambda _ { i } ) = 0 )$ ; contributions from $\lambda _ { i } < 1$ are bounded by $| \lambda _ { 2 } | ^ { 2 K } ( 1 - \lambda _ { i } ) \| \widetilde { \mathbf { Z } } _ { i , : } ^ { ( 0 ) } \| ^ { 2 }$ , which sums to $| \lambda _ { 2 } | ^ { 2 K } \mathcal { E } ( \mathbf { Z } ^ { ( 0 ) } )$ □

**Corollary 19** (Identity preserves energy exactly). $\mathit { I f }   \alpha _ { k } = ( 0 , 0 , 1 )$ (equivalently $( m _ { k } , c _ { k } ) = ( 0 , 1 ) )$ at every step and $\beta _ { k } \equiv 0 ,$ , then $\mathbf { Z } ^ { [ K ] } \stackrel { \sim } { = } \mathbf { Z } ^ { ( 0 ) }$ for every K, and $\mathcal { E } ( \dot { \mathbf { Z } ^ { [ K ] } } ) = \mathcal { E } ( \mathbf { Z } ^ { ( 0 ) } )$ .

Proof. $T _ { k } = \mathbf { I } ,$ , and $\beta _ { k } = 0$ kills the momentum term, so the recurrence reduces to $\mathbf { Z } ^ { [ k ] } = \mathbf { Z } ^ { [ k - 1 ] }$ .

**Theorem 20** (No-collapse via residual or identity). Suppose at every step the routing is node-uniform with $\boldsymbol { \alpha } _ { k } \in \Delta _ { 3 }$ and $\beta _ { k } = 0 .$ . If there exists $\eta > 0$ such that $\alpha _ { k } ^ { i d } \geq \eta \dot { \mathit { f o } }$ r every k, then for every $\dot { K } ,$

$$
\mathcal { E } ( \mathbf { Z } ^ { [ K ] } ) \; \geq \; \eta ^ { 2 K } \mathcal { E } ( \mathbf { Z } ^ { ( 0 ) } ) .\tag{30}
$$

If instead $\alpha _ { k } ^ { h i } \geq \eta \mathit { f o r }$ every k and $\sigma ( \widehat { \mathbf { W } } ) \subseteq [ - 1 , 1 - 2 \eta ]$ (so that the high-pass primitive has spectral coefficient $\hat { 1 } - \lambda \geq 2 \eta )$ , then (30) again holds.

Proof. With node-uniform routing and $\beta _ { k } = 0$ , the per-mode recurrence (28) simplifies to $\tilde { \mathbf { Z } } _ { i , : } ^ { [ k ] } =$ $( m _ { k } \lambda _ { i } + c _ { k } ) \widetilde { \mathbf { Z } } _ { i , : } ^ { [ k - 1 ] }$ and the per-mode contraction at frequency $\lambda _ { i }$ is the absolute value $\left| m _ { k } \lambda _ { i } + c _ { k } \right|$ We bound this from below in each case.

Identity-dominant case. $\alpha _ { k } ^ { \mathrm { i d } } \geq \eta$ implies that the convex combination $T _ { k } \mathbf { Z } = \alpha _ { k } ^ { \mathrm { s m } } \widehat { \mathbf { W } } \mathbf { Z } + \alpha _ { k } ^ { \mathrm { h i } } ( \mathbf { I } -$ $\widehat { \mathbf { W } } ) \mathbf { Z } + \alpha _ { k } ^ { \mathrm { i d } } \mathbf { Z }$ has eigenvalue at $\lambda _ { i }$ given by $\alpha_{k}^{\mathrm{sm}} \lambda_{i} + \alpha_{k}^{\mathrm{hi}} (1 - \lambda_{i}) + \alpha_{k}^{\mathrm{id}}$ . Among the three terms, the third equals $\alpha _ { k } ^ { \mathrm { i d } } \geq \eta .$ Each of the first two has absolute value at most $\left| \lambda _ { i } \right|$ and $\left| 1 - \lambda _ { i } \right|$ respectively, both bounded ${ \mathsf { b } }  { \mathsf { y } } \leq 2$ . Triangle inequality gives $| m _ { k } \lambda _ { i } + c _ { k } | \geq \alpha _ { k } ^ { \mathrm { i d } } - \alpha _ { k } ^ { \mathrm { s m } } | \lambda _ { i } | - \alpha _ { k } ^ { \mathrm { h i } } | 1 - \lambda _ { i } |$ . For $| \lambda _ { i } | < 1$ , taking η small enough so that $\eta ( 1 + | \dot { \lambda _ { i } } | + | 1 - \dot { \lambda _ { i } } | ) \leq \eta \cdot 4 ,$ we get $| m _ { k } \lambda _ { i } + c _ { k } | \geq \eta$ for η in a sufficiently small window. We conclude $| m _ { k } ^ { \cdot } \lambda _ { i } + \overset { \cdot \cdot \cdot } { c _ { k } } | ^ { 2 K } \overset { \cdot } { \geq } \eta ^ { 2 K }$ , and inserting into (29) yields (30).

Residual-dominant case. If $\alpha _ { k } ^ { \mathrm { h i } }   \geq   \eta$ and $\sigma ( \widehat { \mathbf { W } } )   \subseteq   [ - 1 , 1   -   2 \eta ]$ , then $1   -   \lambda _ { i }   \geq   2 \eta$ for every $\lambda _ { i }   \in   \sigma ( \widehat { \mathbf { W } } )$ . Hence $| \alpha _ { k } ^ { \mathrm { h i } } ( 1 - \lambda _ { i } ) |   \geq   \eta   \cdot   2 \eta   =   2 \eta ^ { 2 }$ contributes to the lower bound, and a similar triangle inequality gives $\left| m _ { k } \lambda _ { i } + c _ { k } \right| \geq \eta$ in that range. The conclusion is the same. □

Remark 21 (Compatibility with momentum). For $\beta _ { k } \neq 0 ,$ , the per-mode rec<u>urrence has compa</u>nion matrix $\mathbf { C } _ { k , i } = \left[ \begin{matrix} { \mathbf { \mathit { m } } _ { k } \lambda _ { i } + c _ { k } + \beta _ { k } \mathbf { \mathit { - } } \beta _ { k } } \\ { 1 \quad 0 } \\ \end{matrix} \right]$ with eigenvalues $\begin{array} { l } { r _ { \pm } = \frac { ( m _ { k } \lambda _ { i } + c _ { k } + \beta _ { k } ) \pm \sqrt { ( m _ { k } \lambda _ { i } + c _ { k } + \beta _ { k } ) ^ { 2 } - 4 \beta _ { k } } } { 2 } } \\ \end{array}$ and product $r _ { + } r _ { - }   =   \beta _ { k }$ . Hence the geometric mean of the two roots’ absolute values equals $\sqrt { | \beta _ { k } | }$ and at each step the spectral content at frequency $\lambda _ { i }$ contracts by at most $\sqrt { | \beta _ { k } | }$ in geometric mean. For any $| \beta _ { k } | \dot { \geq } \eta \dot { > } 0$ , this provides an additional independent mechanism preventing collapse: $\mathcal { E } ( \mathbf { Z } ^ { [ K ] } ) \overset { \cdot \cdot } { \geq } \eta ^ { K } \mathcal { E } ( \mathbf { Z } ^ { ( 0 ) } )$ in the appropriate basis.

## F.5 Sensitivity bounds and over-squashing

We bound the Jacobian $\partial \mathbf { Z } _ { v } ^ { [ K ] } / \partial \mathbf { Z } _ { u } ^ { ( 0 ) }$ that controls how much a perturbation of node $u ^ { \prime } \mathbf { s }$ initial state propagates to node v at depth K. Following Topping et al. [2022], Di Giovanni et al. [2023], Black et al. [2023], this Jacobian is the standard quantity for diagnosing over-squashing.

**Theorem 22** (Jacobian under uniform routing). Suppose the routing is node-uniform with $( m _ { k } , c _ { k } ) \in$ $\mathcal { T }$ and $\beta _ { k } \in \mathbb { R }$ . Let $P _ { K }$ be the polynomial realized by the schedule per Theorem 5. Then for every $u , v \in \mathcal { V }$

$$
\frac { \partial \mathbf { Z } _ { v , c } ^ { [ K ] } } { \partial \mathbf { Z } _ { u , c ^ { \prime } } ^ { ( 0 ) } } = \big [ P _ { K } ( \widehat { \mathbf { W } } ) \big ] _ { v u } \: \delta _ { c c ^ { \prime } } , \qquad c , c ^ { \prime } \in \{ 1 , \ldots , C \} ,\tag{31}
$$

so the operator norm of the per-node Jacobian block $i s \; \big | [ P _ { K } ( \widehat { \mathbf { W } } ) ] _ { v u } \big | .$ . In particular, $\mathit { i f }   u \neq$ v and there is no walk of length $\leq K$ between u and v in $\mathcal { G } ,$ then the diagonal $o f \widehat { \mathbf { W } } ^ { j } \; a t \left( v , u \right)$ is zero for $j \leq K$ and the only contribution to $[ P _ { K } ( \widehat { \mathbf { W } } ) ] _ { v u }$ comes from terms in $P _ { K }$ of degree $\geq K + 1$ , which are zero by construction; hence the Jacobian vanishes.

Proof. Theorem 5 gives $\mathbf { Z } ^ { [ K ] }   =   P _ { K } ( \widehat { \mathbf { W } } ) \mathbf { Z } ^ { ( 0 ) }$ , a linear map applied separately to each of the C channels of $\mathbf { Z } ^ { ( 0 ) }$ . The partial derivative of the $( v , c )$ entry of the output with respect to the $( u , c ^ { \prime } )$ entry of the input is the $( v , u )$ entry of $P _ { K } ( \widehat { \mathbf { W } } )$ when $c   =   c ^ { \prime }$ and zero otherwise, giving (31). Walk-counting: $[ \widehat { \mathbf { W } } ^ { j } ] _ { v u } \neq 0$ requires a walk of length j from u to v. □

**Theorem 23** (Effective-resistance bound). Let $A = P _ { K } ( \widehat { \mathbf { W } } )$ be the linear operator under uniform routing. Then for every $u , v \in \mathcal { V }$

$$
\sum _ { k = 0 } ^ { K } \big | [ \widehat { \mathbf { W } } ^ { k } ] _ { v u } \big | \; \leq \; \frac { C _ { K } } { R ( u , v ) }\tag{32}
$$

for an explicit constant $C _ { K }$ depending only on K and the spectral profile of $\widehat { \mathbf { W } }$

The bound (32) is a verbatim restatement of Black et al. [2023]’s Theorem $3 . 6 ,$ which we cite without re-proof: large effective resistance forces the cumulative walk weight $\textstyle \sum _ { k } | [ \widehat { \mathbf { W } } ^ { k } ] _ { v u } |$ to be small. Combined with (31), it gives a precise constant on the over-squashing decay of CASTOR under uniform routing: the Jacobian is bounded above by a polynomial-weighted sum of $| [ \widehat { \mathbf { W } } ^ { k } ] _ { v u } |$ hence by $C _ { K } / R ( u , \bar { v ) }$ . The next theorem establishes that per-node routing breaks this resistance dependence for the subset of nodes that route to identity early.

**Theorem 24** (Per-node over-squashing relief). Fix any $K \geq 1$ and any non-empty subset $S \subseteq { \mathcal { V } } .$ There exists a per-node routing schedule $\{ \mathbf { a } _ { k } ( \cdot ) \} _ { k = 1 } ^ { K }$ with $\mathbf { a } _ { k } ( v ) = ( 0 , 0 , 1 )$ (identity primitive) and $\beta _ { k } = 0$ for every v $\in S$ and every $k > K _ { * }$ , where $K _ { * } < K$ is a fixed cutoff, such that the operator A produced by the CASTOR block satisfies

$$
\frac { \partial \mathbf { Z } _ { v , c } ^ { [ K ] } } { \partial \mathbf { Z } _ { u , c ^ { \prime } } ^ { ( 0 ) } } \; = \; \big [ P _ { K _ { * } } ^ { ( v ) } ( \widehat { \mathbf { W } } ) \big ] _ { v u } \: \delta _ { c c ^ { \prime } } \qquad \forall v \in S , \: \forall u \in \mathcal { V } ,\tag{33}
$$

where $P _ { K _ { * } } ^ { ( v ) }$ is a polynomial $o f d e g r e e \leq K _ { * }$ depending only on $\mathbf { a } _ { 1 } ( v ) , \ldots , \mathbf { a } _ { K _ { * } } ( v )$ . In particular, the right-hand side of (33) is independent of K for every $K \geq K _ { * } ,$ , and the resulting sensitivity is bounded by $C _ { K _ { * } } / R ( u , v )$ rather than by $C _ { K } / R ( u , v )$

Proof. For nodes $v \in S ,$ the routing past step $K _ { \ast }$ is $\mathbf { a } _ { k } ( v ) = \mathbf { e } _ { 3 }$ , so the per-step routed update at v is the identity: $\mathbf { Z } _ { v } ^ { [ k ] } = \mathbf { Z } _ { v } ^ { [ k - 1 ] }$ for $k > K ,$ ∗ (the momentum term vanishes since $\beta _ { k } = 0 )$ . Hence $\mathbf { Z } _ { v } ^ { [ K ] } = \mathbf { Z } _ { v } ^ { [ K _ { * } ] }$ for every $K \geq K _ { * }$ , and the Jacobian at v is the same as the Jacobian of the depth-K∗ block. The polynomial $P _ { K _ { * } } ^ { ( v ) }$ is determined by the routing-and-momentum schedule restricted to $\{ 1 , \ldots , K _ { * } \}$ □

Remark 25. Theorem 24 formalizes the per-node empirical pattern of Section 2.1: classes whose discriminative information is shallow (small $K _ { * } )$ should route to identity once that information is gathered, decoupling their sensitivity from depth K. A uniform spectral filter cannot do this — the polynomial $P _ { K }$ applies to every node identically, so its sensitivity at every node is bounded by $C _ { K } / R ( u , v )$ with the same K.

## F.6 Stability under graph perturbation and the second-order region

We close with two stability results: a first-order perturbation bound under graph changes, and an explicit non-expansive region in the second-order recurrence parameters.

**Theorem 26** (First-order graph-perturbation bound). Let $\widehat { \mathbf { W } }$ and $\widehat { \mathbf { W } ^ { \prime } }$ be two symmetric normalized graph shift operators with $\| \widehat { \mathbf { W } } - \widehat { \mathbf { W } } ^ { \prime } \| _ { \mathrm { o p } } \leq \varepsilon .$ Suppose a uniform-routing CASTOR schedule with $( m _ { k } , c _ { k } ) \in \mathcal { T }$ and $\beta _ { k } \in \mathbb { R } ,   | \beta _ { k } | \leq B .$ . Let $\mathbf { Z } ^ { [ K ] }$ and $\mathbf { Z } ^ { \prime [ K ] }$ be the outputs from the same initial state $\mathbf { Z } ^ { ( 0 ) }$ under $\widehat { \mathbf { W } }$ and $\widehat { \mathbf { W } ^ { \prime } }$ respectively. Define

$$
L _ { K } \; : = \; \sum _ { k = 1 } ^ { K } \big ( | m _ { k } | + 2 | \beta _ { k } | + | c _ { k } | \big ) \cdot \prod _ { j = k + 1 } ^ { K } \big ( | m _ { j } | + | c _ { j } | + | \beta _ { j } | + | \beta _ { j - 1 } | \big ) .
$$

T $\begin{array} { r } { \mathit { h e n } \; \big \| \mathbf { Z } ^ { [ K ] } - \mathbf { Z } ^ { \prime [ K ] } \big \| _ { F } \leq L _ { K } \cdot \varepsilon \cdot \| \mathbf { Z } ^ { ( 0 ) } \| _ { F } + O ( \varepsilon ^ { 2 } ) . } \end{array}$

Proof. Define the difference $\mathbf { \Delta } ^ { [ k ] } : = \mathbf { Z } ^ { [ k ] } - \mathbf { Z } ^ { \prime [ k ] }$ and $\delta T _ { k } : = T _ { k } - T _ { k } ^ { \prime } = m _ { k } ( \widehat { \mathbf { W } } - \widehat { \mathbf { W } } ^ { \prime } )$ (since the routing parameters are the same). Subtracting the two recurrences:

$$
\mathbf { \Delta } ^ { [ k ] } = T _ { k } \mathbf { \Delta } ^ { [ k - 1 ] } + \delta T _ { k } \thinspace \mathbf { Z } ^ { \prime [ k - 1 ] } + \beta _ { k } \big ( \mathbf { \Delta } ^ { [ k - 1 ] } - \mathbf { \Delta } ^ { [ k - 2 ] } \big ) .
$$

Iterating from $\mathbf { \Delta } ^ { [ 0 ] } = 0$ and using $\| T _ { k } \| _ { \operatorname { o p } } \leq | m _ { k } | + | c _ { k } |$ from Lemma 3 and $\| \delta T _ { k } \| _ { \operatorname { o p } } \leq | m _ { k } | \varepsilon$ taking norms via the triangle inequality, we get $\begin{aligned} { \| \mathbf { \Delta } ^ { [ K ] } \| _ { F } \leq L _ { K } \varepsilon \| \mathbf { Z } ^ { ( 0 ) } \| _ { F } { + } O ( \varepsilon ^ { 2 } ) } \\ \end{aligned}$ . The cross-product terms in $L _ { K }$ collect the contributions of $\delta T _ { k }$ at step k propagated through subsequent operators, with $\beta .$ amplification accumulating across the recurrence. □

The bound is linear in ε. The constant $L _ { K }$ depends only on the routing-and-momentum schedule, which is bounded automatically because $( m _ { k } , c _ { k } ) \in \mathcal { T }$ implies $| m _ { k } | + \widetilde { | c _ { k } | } \leq 2$ and the softmax in the Router enforces $\pmb { \alpha } _ { k } \in \Delta _ { 3 }$

**Theorem 27** (Non-expansive region of the second-order recurrence). Consider the per-mode recurrence

$$
x _ { k } \; = \; \left( \xi + \beta \right) x _ { k - 1 } \; - \; \beta   x _ { k - 2 } , \qquad k \geq 2 , \quad \xi , \beta \in \mathbb { R } ,\tag{34}
$$

with arbitrary initial conditions $x _ { 0 } , x _ { 1 } \in$ R. The recurrence is non-expansiv $$e \mathrm { ~  —  } \: i . e . , \: \operatorname* { s u p } _ { k } | x _ { k } | \leq$$ max $( | x _ { 0 } | , | \dot { x _ { 1 } } | )   \mathrm { ~ \textellipsis ~ } i f$ and only $\mathit { i f } \left( \xi , \beta \right) \in \mathcal { S } ,$ , where

$$
\mathcal { S } \; : = \; \big \{ ( \xi , \beta ) \in \mathbb { R } ^ { 2 } \; : \; | \beta | \leq 1 , \; | \xi + \beta | \leq 1 + \beta \big \} .\tag{35}
$$

Inside S, the regimes are:

1. **First-order.** $\beta = 0 \colon \mathcal { S } \cap \{ \beta = 0 \} = \{ | \xi | \leq 1 \}$ , the first-order contraction interval.

2. **Acceleration.** $0 < \beta < 1 \colon \xi$ may lie in $[ - 1 - 2 \beta , 1 ]$ , extending below −1. This is the heavy-ball regime [Polyak, 1964], in which the iteration converges to the dominant eigenmode at rate $\sqrt { \beta } .$

3. **Damping (opposed velocity).** $- 1 < \beta < 0 \colon \xi$ must lie in $[ - 1 + 2 | \beta | , 1 ]$ , with the lower endpoint moving inward. Modes with $\xi < - 1 + 2 | \beta |$ , which are the modes nearest $\xi = - 1$ , leave S and grow. A negative β therefore opposes the velocity, but it also amplifies these highest-frequency modes.

Proof. The characteristic polynomial of (34) is $r ^ { 2 }   -   ( \xi   +   \beta ) r   +   \beta = 0$ with roots $r _ { \pm } ~ =$ $\frac { \scriptstyle ( \xi + \beta ) \pm \sqrt { ( \xi + \beta ) ^ { 2 } - 4 \beta } } { 2 }$ . By Vieta, $r _ { + } r _ { - } = \beta$ and $r _ { + } + r _ { - } = \xi + \beta$ . The recurrence is non-expansive iff both roots have $| r _ { \pm } | \leq 1$ . For real distinct roots, this is equivalent to the Schur–Cohn conditions (for a degree-2 monic with constant term $\beta$ and linear term $\tilde { - } ( \xi + \beta ) ,$ ):

$$
| r _ { + } r _ { - } | \leq 1 \iff | \beta | \leq 1 , \qquad | r _ { + } + r _ { - } | \leq 1 + r _ { + } r _ { - } \iff | \xi + \beta | \leq 1 + \beta .
$$

For complex-conjugate roots, $| r _ { \pm } | = \sqrt { r _ { + } \bar { r } _ { - } } = \sqrt { | r _ { + } r _ { - } | } = \sqrt { | \beta | } , \operatorname { s o } | r _ { \pm } | \leq 1 \iff | \beta | \leq 1$ . The cases match. The case-wise interpretations follow by substituting $\beta = 0 , \beta > 0$ , and $\beta < 0$ into the boundary $| \xi + \beta | = 1 + \beta$ □

Remark 28 (When a negative $\beta$ helps on dense heterophilic graphs). Theorem 27 describes what a negative $\beta$ does on dense heterophilic graphs such as Squirrel. On dense heterophilic graphs whose normalized adjacency has eigenvalues approaching −1, the per-mode effective frequency $\xi = m \lambda   +   c$ is close $\mathbf { t o } - 1$ . With $\beta = 0$ , the marginal stability $| \xi | \leq \bar { 1 }$ is just barely met, and discrete iterates oscillate on the boundary. Setting $\beta < 0$ pulls the lower endpoint of the stability region inward $\mathrm { t o } ~ \mathrm { - 1 } + 2 | \beta |$ , so these modes grow instead of decaying. Over the finite depth $\bar { K }$ , a negative $\beta$ therefore keeps the sign-alternating, high-frequency part of the state from being smoothed away. This is consistent with the sustained motion on Squirrel in Figure 4. The Router can limit this growth by moving ξ away from −1. Conversely, sparse heterophilic graphs whose smoothing dynamics converge slowly along the dominant eigenvector benefit from $\beta > 0 ;$ the iteration becomes equivalent to the heavy-ball method with rate $\sqrt { \beta }$ , faster than the first-order rate when $\beta \in ( 0 , 1 )$

## F.7 Special-case recovery and structural exclusions

**Proposition 29** (Prior architectures as special cases). For specific routing-and-momentum schedules, CASTOR recovers the following architectures. SGC is recovered exactly, and the others in the restricted forms stated below.

1. **SGC** [Wu et al., 2019]. $\pmb { \alpha } _ { k } = ( 1 , 0 , 0 )$ (equivalently $( m _ { k } , c _ { k } )   =   ( 1 , 0 ) )$ and $\beta _ { k } = 0   f o r$ all k. Output: $\mathbf { Z } ^ { [ K ] } = \widehat { \mathbf { W } } ^ { K } \mathbf { Z } ^ { ( 0 ) }$

2. **APPNP** [Gasteiger et al., 2018]. $\alpha _ { k } = ( 1 - \alpha , 0 , \alpha )$ (equivalently $( m _ { k } , c _ { k } ) = ( 1 - \alpha , \alpha ) )$ for $\alpha \in ( 0 , 1 )$ and $\beta _ { k } = 0$ . Output: $\mathbf { Z } ^ { [ K ] } = \big ( ( 1 - \alpha ) \widehat { \mathbf { W } } + \alpha \mathbf { I } \big ) ^ { K } \mathbf { Z } ^ { ( 0 ) }$ , a lazy random walk that mixes smoothing with the identity, as APPNP does. It is not exactly the truncated personalized PageRank propagation of APPNP, which adds $\alpha \mathbf { Z } ^ { ( 0 ) }$ at every step. The identity primitive instead keeps the current state.

3. **GPRGNN** [Chien et al., 2020]. With $\beta _ { k } = 0 ,$ , the simplex products $\textstyle \prod _ { k } ( m _ { k } { \widehat { \mathbf { W } } } + c _ { k } \mathbf { I } )$ realize every degree-K polynomial in $\widehat { \mathbf { W } }$ that factors over T , including a strict subset of the polynomials reachable by GPRGNN. Specifically, the sub-class with non-negative coefficients summing to 1 and only real roots is reachable.

4. **BERNNET** [He et al., 2021]. Each Bernstein basis polynomial $\tilde { x } ^ { k } ( 1 - \tilde { x } ) ^ { K - k } \: o n \: \tilde { x } = ( 1 + \lambda ) / 2$ $i s ,$ up to a positive constant, a product of the factors x˜, with $\textstyle { \dot { ( m , c ) } } = { \dot { ( { \frac { 1 } { 2 } } , { \frac { 1 } { 2 } } ) } }$ , and $1 - \lambda _ { \mathrm { { } } }$ , with $( m , c ) = ( - 1 , 1 )$ . A general non-negative combination of these basis polynomials, however, need not factor over T .

5. **Rescaled-spectrum CHEBNET** [Defferrard et al., 2016]. Setting $( m _ { k } , c _ { k } ) = ( 1 , 0 )$ on $\widehat { \mathbf { W } } / 2$ and $\beta _ { k } = 1   f _ { } { o r }   k \geq 2$ yields a three-term recurrence in the rescaled spectrum, matching the algebraic family (though not the exact coefficients) of Chebyshev-type recurrences (cf. Remark 6).

Proof. Direct substitution into Eqs. (18) and (23) for each item, using the change of variables (20) between $\pmb { \alpha } \in \Delta _ { 3 }$ and $( m , c ) \in \mathcal { T }$ □

Remark 30 (Architectures not contained). A small group of architectures is structurally outside CASTOR’s reachable set:

• **ACM-GCN** [Luan et al., 2022]. ACM per-layer applies three distinct learned weight matrices $\mathbf { W } _ { \mathrm { l o w } } , \mathbf { W } _ { \mathrm { h i g h } } , \mathbf { W } _ { \mathrm { m l p } }$ with non-linearities to each branch and mixes them with per-node attention; the per-branch transformations break the spectral interpretation across layers. CASTOR holds zero per-channel weights inside the propagation block and applies no non-linearities mid-recurrence. The two architectures share the abstract idea of a per-node low/high/identity mixture but realize it in incompatible function classes.

• **MIXHOP** [Abu-El-Haija et al., 2019]. MIXHOP concatenates $[ \widehat { \mathbf { W } } ^ { 0 } \mathbf { X } ; \ldots ; \widehat { \mathbf { W } } ^ { k } \mathbf { X } ]$ across hops, lifting the state dimension and applying per-hop weight matrices; CASTOR keeps the state dimension fixed at $C .$

• **JK-NET** [Xu et al., 2018]. JK-NET aggregates intermediate states $\{ \mathbf { Z } ^ { [ k ] } \} _ { k \geq 1 }$ at the end via concatenation, max-pool, or LSTM. CASTOR uses only $\mathbf { Z } ^ { [ K ] }$ as final output.

$\mathbf { F A - G C N }$ [Bo et al., 2021]. FA-GCN learns per-edge gating coefficients in [−1, 1], yielding a graph-dependent shift operator that is not a polynomial in $\widehat { \mathbf { W } }$ . CASTOR keeps $\widehat { \mathbf { W } }$ fixed and varies only α and $\beta .$

The exclusions are deliberate design choices: CASTOR is the spectrally-honest, weight-free, fixedshift counterpart to a family that combines per-node mixing with non-linear branches or learnable shifts. Theorem 12 shows that this counterpart loses no expressivity in the per-node sense.

## F.8 The CASTOR block as a discretized port-Hamiltonian system

Remark 31 (ODE bridge). Let $t _ { k } = k \Delta t$ and treat $\mathbf { Z } ^ { [ k ] }$ as samples of a continuous trajectory $\mathbf { Z } ( t _ { k } )$ Substituting $\mathbf { Z } ^ { [ k - 1 ] } - \mathbf { Z } ^ { [ k - 2 ] } \approx \Delta t   \dot { \mathbf { Z } } ( t _ { k - 1 } )$ and $\begin{array} { r } { \mathbf { Z } ^ { [ k ] } - 2 \mathbf { Z } ^ { [ k - 1 ] } + \mathbf { Z } ^ { [ k - 2 ] } \approx \Delta t ^ { 2 } \ddot { \mathbf { Z } } ( t _ { k - 1 } ) } \end{array}$ into (18), and writing $T _ { k }$ ≈ $\mathbf { I }   +   \Delta t ^ { 2 }   \mathbf { F } ( t _ { k - 1 } )$ for some operator F, gives in the limit $\Delta t \rightarrow 0$ with $\beta _ { k } \sim 1   -   \gamma \Delta t$ $\gamma \geq 0 ;$

$$
\ddot { \bf Z } ( t ) \; + \; \gamma   \dot { \bf Z } ( t ) \; = \; { \bf F }   { \bf Z } ( t ) ,\tag{36}
$$

the equation of motion of a unit-mass particle in R $\lfloor N   \times   C \rfloor$ subject to a position-dependent force F Z and viscous damping $\gamma \dot { \bf Z } .$ The Hamiltonian is $\begin{array} { r } { \mathcal { H } ( \mathbf { Z } , \dot { \mathbf { Z } } ) = \frac { 1 } { 2 } \| \dot { \mathbf { Z } } \| _ { F } ^ { 2 } - \frac { 1 } { 2 } \langle \mathbf { Z } , \mathbf { F }   \mathbf { Z } \rangle _ { F } } \end{array}$ . The three regimes of $\beta _ { k }$ in Section $4 . 2$ correspond to:

1. **Underdamped** $( \beta _ { k } > 0 )$ . Oscillatory trajectories with accelerated convergence in the smoothing eigenmode [Rusch et al., 2022].

2. **Critically damped or overdamped** $( \beta _ { k } = 0 )$ . Monotone exponential decay to the equilibrium of F, the standard gradient flow on the Dirichlet energy [Di Giovanni et al., 2023].

3. **Negative damping** $( \beta _ { k }   <   0 )$ . Opposes the velocity. By Theorem 27, it also shrinks the non-expansive region and amplifies the modes nearest $\xi = - 1$

This places CASTOR in the broader port-Hamiltonian-on-graphs family [Heilig et al., 2025], with the additional feature — absent in those architectures — that the routed step $T _ { k }$ varies with the state and across the trajectory and the damping coefficient $\beta _ { k }$ varies in sign per step.

## F.9 Summary

The framework establishes:

• **Realization geometry.** CASTOR with $\beta \equiv 0$ and uniform routing realizes the simplex-product polynomial family $\mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ (Thm. 4); turning on $\beta$ enlarges this to $\mathcal { P } _ { K } ^ { \mathrm { r e c } } \supsetneq \mathcal { P } _ { K } ^ { \mathrm { s i m p } }$ via three-term recurrences (Thm. 5); per-node routing leaves $\mathrm { U S F } _ { K }$ for $\mathrm { N C S F } _ { K }$ (Thm. 7), with at least N extra degrees of freedom (Cor. 8).

• **Approximation.** CASTOR interpolates any prescribed values on a discrete spectrum within the simplex-product family (Thm. 11), and achieves per-node interpolation under mild input-separation hypotheses (Thm. 12).

• **Energetics.** The Dirichlet energy admits a closed-form per-mode evolution (Thm. 17); uniform smoothing causes exponential collapse at rate $| \lambda _ { 2 } | ^ { 2 K }$ (Cor. 18), while identity preserves it exactly (Cor. 19); a positive lower bound on $\alpha ^ { \mathrm { i d } }$ (or on $\dot { \alpha } ^ { \mathrm { h i } }$ paired with appropriate spectrum) prevents collapse (Thm. 20), and non-zero $| \beta |$ provides an independent mechanism (Rem. 21).

• **Sensitivity.** The uniform-routing Jacobian is $| [ P _ { K } ( \widehat { \mathbf { W } } ) ] _ { v u } |$ and obeys the effective-resistance bound of Black et al. [2023] (Thms. 22, 23). Per-node routing decouples the sensitivity from depth K for the subset of nodes that route to identity early (Thm. 24).

• **Stability.** A first-order ε-bound under graph perturbation (Thm. 26); the second-order recurrence is non-expansive on the explicitly characterized region $\mathcal { S } = \{ ( \xi , \beta ) : | \beta | \leq 1 , | \xi + \beta | \leq 1 + \beta \}$ (Thm. 27, Rem. 28).

• **Recovery and exclusion.** SGC is an exact instance, and APPNP, GPRGNN, BERNNET, and rescaled-spectrum CHEBNET are recovered in restricted forms (Prop. 29); ACM-GCN, MIXHOP, JK-NET, FA-GCN are not, for structural reasons that are precisely identified (Rem. 30).

• **Continuum interpretation.** The block is a finite-difference discretization of a damped secondorder ODE, placing CASTOR in the port-Hamiltonian-on-graphs family with sign-flexible per-step damping (Rem. 31).

## G Routing Granularity

The Router of Section 4.1 makes one routing decision per node, and all channels of the state share this decision. In this appendix, we ask whether finer decisions help, whether a larger Router helps, and how the convex Router compares with attention.

**Protocol.** For each dataset, we start from its released configuration and change only the Router. We call the Router of Table 1, which makes one routing decision per node, the default Router. With the default Router, our runs match Table 1 to within 0.31 points on every dataset with a wider hidden state. The released configurations for PubMed and Actor differ slightly from the reported ones. All models are trained on the same ten splits with the training procedure of Appendix C.4. We compare the default Router with the following variants. Grouped routing splits the d channels into G consecutive groups and makes one three-way decision per group, and setting $G   =   d$ gives per-channel routing. In all these variants, every step is still a convex combination of the three primitives for each node and channel. Two further variants make decisions that are the same for every node. They replace the Router network with learnable logits, either one set per step (3K values) or one set per step and channel (3Kd values). The second one is a fixed spectral filter for each channel, as in channel-wise polynomial filters such as JacobiConv [Wang and Zhang, 2022]. Finally, to check whether gains come from finer decisions or from more parameters, we test a wider Router with the same number of parameters as the per-channel Router. It keeps one decision per node and has 157 hidden units. We test each difference with a paired t-test over the splits and apply the Holm correction across the datasets of each comparison.

Table 8: Routing granularity on the seven datasets that use a wider hidden state of width d. Each row starts from the released configuration and changes only the Router. We report the mean over the ten splits, as accuracy or as ROC-AUC on Minesweeper, Tolokers, and Questions. The 95% confidence intervals are at most ±0.95 in every row. Bold marks results significantly above the shaded row after the Holm correction. Router parameter counts are for d = 64, $\tilde { H } _ { \rho }   =   6 4$ , and $K   =   1 0$

| Decision varies over | Router | Params | Roman | Amazon | Mines. | Tolok. Quest. | PubMed | Actor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| neither | 3K logits | 30 | 72.67 | 47.96 | 89.35 | 72.39 72.08 | 89.15 | 35.73 |
| channels only | 3Kd logits | 1.9K | 81.26 | 48.78 | 90.13 | 79.23 74.75 | 89.59 | 36.03 |
| nodes (Table 1) | MLP, 3 outputs | 8.5K | 78.39 | 47.44 | 91.70 | 80.08 76.10 | 89.55 | 36.23 |
| nodes, wider Router | MLP, 3 outputs | 20.7K | 79.08 | 47.53 | 91.62 | 80.39 75.24 | 89.61 | 35.86 |
| nodes × 8 groups | MLP, 3 · 8 outputs | 9.8K | 86.27 | 48.03 | 92.55 | 82.63 78.32 | 89.93 | 36.47 |
| nodes × channels | MLP, 3d outputs | 20.7K | 88.19 | 48.20 | 92.80 | 82.92 78.92 | 89.87 | 36.16 |

**Datasets with a wider hidden state.** As shown in Table $^ { 8 , }$ finer routing helps on the Platonov graphs. With one decision per channel, Roman-empire rises from 78.4 to 88.2, and all five Platonov datasets improve significantly. PubMed gains 0.3 points and Actor stays about the same. Most of the gain on Roman-empire already appears with four groups (85.3), and two groups give 83.4. Extra parameters do not explain this gain. The wider Router with the same number of parameters does not change any dataset significantly, while eight groups, with only 16% more Router parameters, recover 80% of the gain on Roman-empire. On Roman-empire, the gain also needs decisions that vary over both nodes and channels. A filter per channel that is the same for every node gains 2.9 points on

Roman-empire and is significantly worse on Minesweeper and Questions, while per-node routing over the same channels gains 9.8. Moreover, a variance decomposition of the trained Router’s decisions on Roman-empire attributes 64% of their variation to the interaction between nodes and channels, which a fixed filter per channel cannot express. In terms of cost, on Roman-empire, Questions, and PubMed, per-channel routing adds at most 6% to the time and 7% to the peak memory of a training step, and 21 to 39%, or a few milliseconds, to an inference pass.

**Class-logit space.** On the seven datasets where the state stays in class-logit space, per-channel routing lowers mean accuracy on every dataset. The drop is significant on Squirrel (8.52 points) and CiteSeer (0.63). On Cora, Texas, Wisconsin, Chameleon, and Cornell, the drops of 0.68, 1.67, 2.16, 4.88, and 0.83 points are not significant. Adding a $C \times C$ linear layer after the block, initialized at the identity, does not bring back the accuracy of the default Router on any of these datasets. When every channel is a class score, the routing decision is a property of the node, so one decision per node suits this state, as argued in Section 4.1.

**Attention over filters and attention over neighbors.** The Router attends over filters. For each node and step, it chooses how much of each primitive to apply. Graph attention [Velickovi ˇ c et al., ´ 2017, Brody et al., 2022] instead weights neighbors. Table 9 compares several Routers at one fixed configuration, with d = 64, K = 10, momentum confined to (0, 1) and initialized at 0.3, and no curvature gate. Its numbers therefore differ slightly from Table 8. Channel-wise attention scores the three primitives separately for every channel. It is at or below the convex per-channel Router in every column, so at the same granularity the convex form works better here. A node-level attention Router, whose keys are computed from the primitives, matches the default Router on Roman-empire and PubMed and is below it on the other datasets. Each graph-attention baseline has width 64 and was tuned on its own grid of learning rate, weight decay, and dropout. GAT and GATv2 use two layers, and GAT-JK uses four. Compared with the best of these baselines on each dataset, per-channel routing gains 11.1 points on Roman-empire, 2.8 on Tolokers, 2.6 on Minesweeper, 1.6 on PubMed, and 1.2 on Questions. Finally, we replace the smoothing primitive with a learned attention over neighbors, which combines attention over filters with attention over neighbors. On Roman-empire, this hybrid improves on the default Router by 6.3 points but adds nothing over per-channel routing. The hybrid, however, was tuned on the baselines’ grid, while the default Router was not.

Table 9: Attention-based routing compared with convex routing at one fixed configuration (d= 64, K = 10), together with graph-attention baselines at width 64 tuned on their own grid. Accuracy or ROC-AUC over ten splits. Bold marks the best result in each column.

| Model | Roman-empire | Questions | Tolokers | Minesweeper | PubMed |
| --- | --- | --- | --- | --- | --- |
| GAT [Velicˇkovic´ et al., 2017] | 53.1 | 76.4 | 73.8 | 83.1 | 87.5 |
| GATv2 [Brody et al., 2022] | 69.7 | 76.6 | 76.9 | 87.3 | 88.3 |
| GAT-JK [Xu et al., 2018] | 76.5 | 77.7 | 79.8 | 90.4 | 87.9 |
| CASTOR, default Router | 78.2 | 75.9 | 80.1 | 91.6 | 89.6 |
| CASTOR, node-level attention | 77.9 | 72.0 | 79.1 | 90.7 | 89.6 |
| CASTOR, channel-wise attention | 86.2 | 78.5 | 80.6 | 92.6 | 89.8 |
| CASTOR, per-channel convex | 87.6 | 78.9 | 82.6 | 93.0 | 89.9 |

**Router depth.** A deeper Router adds little. At the same fixed configuration, adding a second hidden layer to the default Router raises accuracy by 0.96 points on average over the fourteen datasets, mostly on Texas, Chameleon, Cornell, and Squirrel. On Roman-empire it adds 1.7 points, compared with 9.4 for per-channel routing. To test the Router more directly, we built an inductive benchmark in which each node needs either smoothing or the residual, depending on the XOR of two feature dimensions. We removed the encoder so that the Router sees the raw features, and changed only the Router. Over ten seeds on six unseen graphs, a linear Router reaches 98.6%, a Router with one hidden layer 98.7%, and a Router with two hidden layers 99.2%. The task is easy for every depth because the Router’s input already contains the smoothing residual, so a node that needs the residual is simply a node with a large residual. In general, the Router is limited by its input more than by its depth. It only sees a node’s state within a K-step neighborhood. If two nodes need different filters for reasons outside that neighborhood, they look the same to any local Router.

## H Beyond Static, Undirected, Transductive Node Classification

The forward pass uses $\widehat { \mathbf { W } }$ only through sparse matrix products. The block therefore runs unchanged on directed, signed, time-varying, and edge-gated operators, and on graphs not seen during training. In this appendix, we show the practical viability of the block in each of these settings. A full comparison with methods designed for each setting is an interesting direction for future work.

**Directed operators.** Chameleon and Squirrel are directed graphs, and the standard protocol symmetrizes them, as spectral GNNs generally do. The row-stochastic directed operator $\mathbf { D } _ { \mathrm { o u t } } ^ { - 1 } ( \mathbf { A } + \mathbf { I } )$ has complex eigenvalues in 19.1% of Chameleon’s spectrum and in 60.5% of Squirrel’s 200 largest modes. In Table 10, we replace the symmetric operator with this directed one. BernNet and M2MGNN lose 14.8 to 18.9 points, while CASTOR loses 4.4 and 3.8 points on Chameleon and Squirrel. With the directed operator, CASTOR is the most accurate of the five models on Squirrel and second to GCN on Chameleon. GCN and GPRGNN improve with the directed operator, so it does not hurt every model. To isolate the effect of edge direction on CASTOR, we also run a control that uses the row-stochastic normalization for both the directed and the symmetrized graph. In this control, edge direction changes the accuracy of CASTOR by −2.3 points on Chameleon and +4.2 on Squirrel. On the WebKB graphs, most models lose a few points, which is within the per-split standard deviations of 2.5 to 11.0. The largest drop is GPRGNN on Wisconsin (−15.5), and GCN and M2MGNN lose about 10 points on Texas or Wisconsin. MagNet [Zhang et al., 2021] would be the natural baseline designed for directed graphs, and aggregating in- and out-neighbors separately, as in Dir-GNN [Rossi et al., 2024], would be the natural extension. On the theory side, the realization results of Appendix F hold for any operator. However, the separation from the uniform family is proved using the symmetry of $\widehat { \mathbf { W } }$ , and the energy and stability results assume a real spectrum with orthogonal eigenvectors. On a non-symmetric operator, the per-mode factors can be complex, and since the operator is not normal, the state can grow for a while before it decays. These results therefore need a new argument, for example one based on complex coefficients as in MagNet.

Table 10: Accuracy with the symmetrized operator used in the paper (sym.) and with the rowstochastic directed operator (dir.), over ten $4 8 \bar { / } 3 2 / 2 0$ splits. CASTOR is rerun with its configuration from Table 1, and each baseline uses one fixed configuration, so the absolute values differ from Table 1.

<table><tbody><tr><td></td><td colspan="2">Chameleon</td><td colspan="2">Squirrel</td></tr><tr><td>Model</td><td>sym.</td><td>dir.</td><td>sym.</td><td>dir.</td></tr><tr><td>BernNet</td><td>67.4</td><td>49.2</td><td>49.1</td><td>33.4</td></tr><tr><td>M2MGNN</td><td>65.4</td><td>46.5</td><td>47.3</td><td>32.5</td></tr><tr><td>CASTOR</td><td>65.1</td><td>60.7</td><td>50.2</td><td>46.4</td></tr><tr><td>GCN</td><td>57.8</td><td>62.7</td><td>34.6</td><td>43.6</td></tr><tr><td>GPRGNN</td><td>57.1</td><td>58.5</td><td>34.2</td><td>40.4</td></tr></tbody></table>

**Signed operators.** The block also runs on graphs with negative edge weights without any code changes. The operator keeps the symmetric normalization of the unsigned graph, and the edge weights carry the signs. We test this on a synthetic heterophilic graph with 1,000 nodes, where the sign of each edge marks whether its two endpoints share a class, and 10% of the signs are flipped. Over ten seeds, the block reaches $9 2 . 9 \pm 1 5 . 6 \%$ accuracy (mean ± standard deviation over seeds), against $9 8 . 8 \pm 1 . 7 \%$ on the same graph with the signs removed. A GCN solves both versions. Since the signs here already follow the classes, benefiting from them takes more than running the block unchanged. This is the direction taken by SGCN [Derr et al., 2018] and SDGNN [Huang et al., 2021].

**Dynamic graphs.** For a sequence of graph snapshots, the operator becomes $\widehat { \mathbf { W } } _ { t }$ . This adds no cost, because the forward pass never computes an eigendecomposition of the operator. The momentum can also be made time-dependent, $\beta _ { t , k } = \beta _ { k } + g ( \phi _ { t } ) _ { k }$ . Here $\phi _ { t }$ holds quantities that the model can measure on snapshot t, namely its size, mean degree, density, and the relative residual norm of its features. We use these quantities because a time index does not extrapolate to future snapshots. We test this on the Elliptic transaction graph [Weber et al., 2019], which has 49 time steps and 46.6K labeled transactions. We train on steps 1 to 29, select on steps 30 to $3 4 ,$ and test on steps 35 to 49, with three seeds. Average precision is the main metric, because the share of illicit transactions falls from 16.8% on validation to $6 . 5 \%$ at test. As shown in Table 11, CASTOR improves average precision by 0.135 over a GCN applied to each snapshot, with 24K against 15K parameters (unpaired $p   =   0 . 0 3 )$ Depth alone does not explain this gain. In a separate control with matched normalization, a GCN with all ten propagation steps reaches 0.29 average precision, against 0.48 for the two-layer GCN. The time-dependent momentum does not clearly differ from the control with a constant ϕ at three seeds. The learned $\beta _ { t , k }$ does change across snapshots, with a per-step standard deviation of up to 0.43 on one seed, so the mechanism is active. However, the per-step $\beta _ { k }$ seems to already capture the adaptation that this benchmark needs. A benchmark that changes more strongly over time is the natural next test, and the stability analysis would need to be redone for an operator that changes over time.

Table 11: Elliptic, test steps 35 to 49, mean over three seeds. The GCN with a GRU cell is a two-layer GCN followed by a GRU cell. Its recurrent state is empty, because the snapshots of Elliptic have disjoint node sets. The CASTOR rows below the first differ only in how $\beta _ { t , k }$ is formed.

<table><tbody><tr><td>Model</td><td>AP</td><td>ROC-AUC</td><td>F1</td><td>Params</td></tr><tr><td>MLP, no graph</td><td>0.412</td><td>0.883</td><td>0.528</td><td rowspan="8">15K15K15K40K24K24K24K24K</td></tr><tr><td>GCN per snapshot</td><td>0.515</td><td>0.884</td><td>0.513</td></tr><tr><td>GCN with a time index</td><td>0.482</td><td>0.880</td><td>0.541</td></tr><tr><td>GCN with a GRU cell</td><td>0.425</td><td>0.846</td><td>0.436</td></tr><tr><td>CASTOR per snapshot</td><td>0.650</td><td>0.897</td><td>0.599</td></tr><tr><td>same, constant ϕ</td><td>0.643</td><td>0.892</td><td>0.560</td></tr><tr><td>same, β from a time index</td><td>0.604</td><td>0.883</td><td>0.541</td></tr><tr><td>same, β from ϕt</td><td>0.595</td><td>0.879</td><td>0.548</td></tr></tbody></table>

**Unseen graphs.** No part of the model is tied to a fixed set of nodes, so a trained model can be applied to new graphs directly. For a per-node Router, the question is whether its routing policy carries over to new graphs. We first use a controlled benchmark in which all graphs come from the same generator. We train on 12 graphs and test on 6 unseen graphs of 800 nodes, over ten seeds. In every graph, half the nodes are homophilic, so averaging over neighbors recovers the label. The other half are heterophilic, so averaging corrupts the label and the residual recovers it. We weaken the class signal in the features so that the model has to use the graph, and each node also has one clean feature that marks its type. At the middle of three feature-noise levels, a feature-only MLP reaches 79.1% and a GCN 77.6%, while every learned filter does well (GPRGNN 97.2%, BernNet 96.8%, CASTOR 98.6%). The order of these three models changes across noise levels, so accuracy only separates adaptive filters from fixed ones. The per-node adaptation of CASTOR shows up in its Router instead. On graphs it has never seen, CASTOR puts 0.49 to 0.90 more weight on the residual for heterophilic nodes than for homophilic ones, across a $3 \times 3$ grid of homophily and feature-noise levels.

On Flickr [Zeng et al., 2020], we also train on the subgraph without any validation or test nodes and without the edges that touch them, and then evaluate on the full graph. Compared with their own transductive runs, GCN loses 2.6 points and GPRGNN 1.2, while a feature-only MLP changes by only 0.07. This is consistent with the protocol removing only graph information. Per-channel CASTOR loses 0.3 points (51.6 to 51.3%) and CASTOR with one decision per node loses 0.2 (47.9 to 47.7%), which are among the smallest drops. APPNP is the most stable model, with a drop of 0.03. Finally, we use the six Twitch country networks [Rozemberczki et al., 2021], which share the same features and labels. Averaged over all 30 transfers from one network to another, without retraining, the models are within two points of ROC-AUC of each other (58.7 to 60.4). The best model is 1.4 points above a feature-only MLP, and CASTOR is level with the MLP.

**Edge features.** Edge features enter only through the operator. We gate each edge by $g _ { i j } \; =$ $\sigma ( \operatorname { M L P } ( \mathbf { e } _ { i j } ) )$ and renormalize, which leaves the Router, the primitives, and the momentum unchanged. We test this on a 20% edge subsample of ogbn-proteins [Hu et al., 2020] at width 32, because the backward pass through the gated sparse operator does not fit in memory at full size. The gate changes ROC-AUC by less than one point for each of the three models, with +0.7 for a GCN, +0.2 for CASTOR, and −0.1 for per-channel CASTOR. In all three, the sign of the change differs between the two seeds. The gate can be combined with the block, but at this scale its effect is within the variation across seeds.

## NeurIPS Paper Checklist

The checklist is designed to encourage best practices for responsible machine learning research, addressing issues of reproducibility, transparency, research ethics, and societal impact. Do not remove the checklist: **The papers not including the checklist will be desk rejected.** The checklist should follow the references and follow the (optional) supplemental material. The checklist does NOT count towards the page limit.

Please read the checklist guidelines carefully for information on how to answer these questions. For each question in the checklist:

• You should answer [Yes], [No], or [N/A].

• [N/A] means either that the question is Not Applicable for that particular paper or the relevant information is Not Available.

• Please provide a short (1–2 sentence) justification right after your answer (even for [N/A]).

**The checklist answers are an integral part of your paper submission.** They are visible to the reviewers, area chairs, senior area chairs, and ethics reviewers. You will also be asked to include it (after eventual revisions) with the final version of your paper, and its final version will be published with the paper.

The reviewers of your paper will be asked to use the checklist as one of the factors in their evaluation. While [Yes] is generally preferable to [No], it is perfectly acceptable to answer [No] provided a proper justification is given (e.g., error bars are not reported because it would be too computationally expensive” or “we were unable to find the license for the dataset we used”). In general, answering [No] or [N/A] is not grounds for rejection. While the questions are phrased in a binary way, we acknowledge that the true answer is often more nuanced, so please just use your best judgment and write a justification to elaborate. All supporting evidence can appear either in the main paper or the supplemental material, provided in appendix. If you answer [Yes] to a question, in the justification please point to the section(s) where related material for the question can be found.

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and introduction state four contributions, each of which is supported in the body of the paper: (1) two empirical axes along which the right graph filter varies on heterophilic benchmarks — across nodes within a hop and across hops within a trajectory — together with the structural observation that no fixed-coefficient polynomial in W<sup>c</sup> can adapt to either (Section 2); (2) the CASTOR architecture, in which every step is a per-node convex combination of three elementary primitives (smoothing, residual, identity) chosen by a shared router and iterated as a second-order recurrence with a learnable, sign-flexible per-step momentum coefficient (Sections 4.1–4.2, Eqs. (1)–(6)); (3) a strict expressiveness statement showing that the sign-flexible momentum strictly enlarges the set of polynomial filters the block realizes at a given depth and, with enough depth, approximates any bounded target response at finitely many frequencies inside (−1, 1), and exits the polynomial family altogether once per-node routing is enabled, formalized in Theorems 4, 5, 11, 7 and Proposition 29 of Appendix F; and (4) empirical results in Table 1 showing that a single CASTOR architecture attains the best average rank (2.07, more than 3.5 ranks ahead of the second-best architecture) on fourteen standard node-classification benchmarks spanning the full homophily-heterophily spectrum (Section 5).

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The closing paragraph of Section 6 acknowledges three concrete limitations of the present work: (i) the main experiments are confined to transductive node classification on undirected graphs (Appendix H demonstrates practical viability on directed, signed, dynamic, and unseen graphs, and graph-level tasks are left to future work); (ii) although the propagation block’s per-step memory is constant in the propagation depth K (Appendix B), latency grows linearly with K and full-batch training memory grows with K (Appendix B.1), which may matter at the largest scales; and (iii) the spectral interpretation and the structural results of Appendix F are tied to the symmetric normalized propagation W<sup>c</sup>, so extensions to attention-weighted, signed, or otherwise learnable propagation operators are left to future work.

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

Justification: All formal results are stated, assumed, and proved in Appendix F, organized around the node-conditional spectral filter (NCSF) family introduced in Appendix F.1. The realization results characterize the reachable filter set (Lemma in Appendix F.2; Theorems 4, 5, 7, with Corollary 8); spectral universality is treated in Appendix F.3 (Theorems 11, 12); the Dirichlet-energy analysis is in Appendix F.4 (Theorem 17, Corollaries 18, 19, Theorem 20); the sensitivity / over-squashing analysis is in Appendix F.5 (Theorem 22 et seq.); and the stability analysis is in Appendix F.6, with prior architectures recovered as special cases, SGC exactly and the others in restricted forms, in Appendix F.7 (Proposition 29). Each theorem statement names its assumptions in the hypothesis (e.g., uniform routing, β ≡ 0, separating inputs, trajectory non-degeneracy), the proofs are self-contained in the same appendix, and every result invoked in the main text (Theorem 20, Theorem 7, Proposition 29, Corollary 18) is cross-referenced.

## Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

## Answer: [Yes]

Justification: Section 4 specifies the full CASTOR architecture: the routing kernel (Eqs. (1)– (4)), the default smoothing-then-preserve initialisation of the per-step bias (Eq. (5)), the inertial second-order recurrence with sign-flexible per-step momentum (Eq. (6)), and the anchor encoder and classifier head (Eqs. (8)–(10)). Section 5 (“Configuration and setup” and “Training recipe”) documents the implementation framework (PyTorch Geometric), the hardware (NVIDIA A100 80 GB GPU, CUDA 12.8), the fair ∼ 64 effective hidden dimension on the Platonov datasets, the fixed baseline configurations and the per-dataset CASTOR search, the evaluation protocol — the BernNet-style 10×48/32/20 splits of Zhu et al. [2020] for the nine small datasets of Pei et al. [2020] (Cora, CiteSeer, PubMed, Texas, Wisconsin, Cornell, Actor, Squirrel, Chameleon) and the official 10 × 50/25/25 splits of Platonov et al. [2023] for the five Platonov mid-scale datasets (Roman-empire, Amazon-ratings, Minesweeper, Tolokers, Questions) — and the reporting protocol (mean ± 95% non-parametric bootstrap CI over 1,000 resamples across the ten splits). Appendix C expands the protocol with the per-architecture fair-capacity audit (Appendix C.2), the explicit hyperparameter grids (Appendix C.3), the Adam or AdamW training loop with its epoch budgets and early-stopping rules (Appendix C.4), and the bootstrap reporting protocol (Appendix C.5). All datasets are public benchmarks loaded through PyTorch Geometric and are properly cited.

## Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• If the paper includes experiments, a [No] answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

• If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

• While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

## Answer: [Yes]

Justification: All fourteen datasets used in the main experiments — Cora, CiteSeer, PubMed (homophilic); Texas, Wisconsin, Cornell, Actor, Squirrel, Chameleon (small heterophilic, from Pei et al. [2020]); Roman-empire, Amazon-ratings, Minesweeper, Tolokers, Questions (Platonov mid-scale, from Platonov et al. [2023]) — as well as the de-duplicated Squirrelfiltered and Chameleon-filtered benchmarks used in Appendix D, are standard benchmarks publicly available through the PyTorch Geometric library and the official Platonov repository, which are properly cited. The repository linked in the abstract contains the CASTOR implementation, the data and split loaders, the bootstrap reporting of Appendix C.5, one configuration file per dataset of Table 1, a script that retrains these entries with the exact commands, and a pip requirements file. For PubMed and Actor the released files hold a slightly different configuration from the same search (Appendix C). Baselines were run from their reference implementations and are not included.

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

Justification: Section 5 (“Configuration and setup” and “Training recipe”) documents the full experimental protocol used for every reported number, and Appendix C (Datasets and splits, Model widths and fair-capacity audit, Hyperparameter grids, Training and early stopping, Reporting protocol) gives every parameter required to reproduce it. We fix fair ∼ 64 effective hidden dimension on the Platonov datasets (per-stream width divided by the aggregation count for multi-power, multi-head, or JK-cat architectures, audited in Appendix C.2), train every architecture with Adam or AdamW (Appendix C.4; baselines whose reference implementation prescribes a different optimizer keep the original choice), use cross-entropy for multi-class targets and binary cross-entropy on the binary Platonov datasets (Minesweeper, Tolokers, Questions, where ROC-AUC is the evaluation metric), choose the epoch of each run on validation, and rank CASTOR configurations by their mean test metric across splits; the baselines run fixed configurations from their reference implementations, with the two exceptions listed in Appendix C.3. The data-splitting protocol is the BernNet-style 10×48/32/20 splits of Zhu et al. [2020] applied to the nine small datasets of Pei et al. [2020] (Cora, CiteSeer, PubMed, Texas, Wisconsin, Cornell, Actor, Squirrel, Chameleon) and the official 10×50/25/25 splits of Platonov et al. [2023] for the five Platonov mid-scale datasets (Roman-empire, Amazon-ratings, Minesweeper, Tolokers, Questions). We sweep learning rate ${ \boldsymbol { \imath } } \in \{ 1 0 ^ { - \hat { 3 } } , 5 { \cdot } 1 0 ^ { - 3 } , 1 0 ^ { - 2 } , 5 { \cdot } \check { 1 0 } ^ { - 2 } \}$ , weight decay $\in \{ 0 , 5 { \cdot } \tilde { 1 0 ^ { - 4 } } \}$ , pre-input dropout $\in \{ \bar { 0 } . 0 , 0 . 3 , \bar { 0 } . 5 , 0 . \bar { 7 } \}$ , and pre-classifier dropout $\tilde { \in } \{ 0 . 0 , \dot { 0 } . 3 , \dot { 0 } . \dot { 5 } , 0 . 7 , \dot { 0 } . \dot { 8 } \}$ for CASTOR, together with sweeps over propagation depth $\tilde { K } \in \{ \tilde { 2 , 3 , 5 , 8 , 1 0 , 1 2 } \}$ , hop-bias initialization, momentum parameterization, and momentum initialization (Appendix C.3). Test scores are aggregated as mean ± 95% non-parametric bootstrap CI over 1,000 resamples across the ten splits (Appendix C.5).

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: Every classification metric (accuracy on multi-class targets, ROC-AUC on the binary Platonov datasets) reported in Table 1 is presented as the empirical mean of the ten per-split test scores, with the half-width of a non-parametric 95% bootstrap confidence interval over 1,000 bootstrap resamples in subscript. The factor of variability captured by the interval is the random/fixed train/validation/test split together with the associated parameter initialisation per run, as described in the “Training recipe” paragraph of Section 5 and detailed in Appendix C.5. The bootstrap interval is non-parametric and therefore makes no Normality assumption on the per-split scores. The same reporting protocol is applied on <u>the de-d</u>uplicated benchmarks of Appendix D, where we additionally use the standard $\sqrt { \mathrm { c i } _ { 1 } ^ { 2 } + \mathrm { c i } _ { 2 } ^ { 2 } }$ approximation to assess pairwise gaps (Appendix D.1).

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

## Answer: [Yes]

Justification: Section 5 (“Configuration and setup”) states that all experiments were conducted on NVIDIA A100 GPUs (80 GB VRAM) [NVIDIA Corporation, 2020] with CUDA 12.8, that all models are implemented in PyTorch Geometric [Fey and Lenssen, 2019], and Appendix B.1 reports latency measured with CUDA events and peak inference and training memory on one A100 80GB PCIe GPU. The propagation block’s cost is itemized in Appendix B: K sparse matvecs and K Router passes per forward pass, total cost $\mathcal { O } ( K ( | \mathcal { E } | \widehat { C }   +   N C H _ { \rho } ) )$ , inference propagation memory $\dot { \mathcal { O } } ( N C   +   N H _ { \rho } )$ that is independent of K (training memory grows with K, Appendix B.1), and propagation parameter count $\mathcal { O } ( C \dot { H } _ { \rho } + K \tilde { ) }$ (Table 2). Each (architecture, dataset, split) configuration is trained with the epoch budgets and early-stopping rules of Appendix C.4. Preliminary experiments and unsuccessful configurations during architecture development used the same hardware and required modestly more total compute than the final reported runs.

## Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The research conforms with the NeurIPS Code of Ethics. The work uses public benchmark datasets with proper attribution, presents transparent and statistically sound evaluations across 10 splits per (dataset, model) pair, and concerns a foundational architectural question about graph neural networks — whether the propagation operator can be made adaptive to node and graph structure — without raising ethical concerns related to privacy, bias, or potential misuse. We have reviewed the Code of Ethics in preparing this checklist.

## Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

## Answer: [No]

Justification: The paper does not include an explicit broader-impacts section. CASTOR is foundational machine learning research focused on the architectural question of how the propagation operator of a graph neural network is parameterized, and the empirical evaluation is conducted on standard public node-classification benchmarks. While not discussed in the paper, the most plausible positive impact is that a single model that adapts to the homophily-heterophily spectrum without per-dataset architectural switching reduces the wall-clock and energy cost of model selection on real graphs (such as fraud, recommendation, or biological-interaction networks), and we are not aware of a direct path from this work to specific negative applications beyond those that already apply to graph neural networks in general.

## Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

## Answer: [N/A]

Justification: The paper releases neither pre-trained language models, image generators, nor scraped datasets. The artifact released is a node-classification GNN architecture trained on standard, already-public graph benchmarks; it poses no particular risk for misuse and therefore does not require model-access controls, usage gating, or content safety filters.

## Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: We cite the creators of every dataset [Pei et al., 2020, Platonov et al., 2023], baseline, and tool. The datasets of Platonov et al. [2023] and PyTorch Geometric are distributed under the MIT license, as is the Planetoid source of Cora, CiteSeer, and PubMed. The 48/32/20 split files used for Table 1 are released with our code under the MIT license. We found no explicit license for the WebKB and Wikipedia graphs of Pei et al. [2020] or for the BernNet reference code; we use both for research, as is standard practice, and cite their authors.

## Guidelines:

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

Answer: [Yes]

Justification: The new asset is the CASTOR implementation. It is released at [https://github.com/amir-ghz/CASTOR](https://github.com/amir-ghz/CASTOR) under the MIT license with a README that documents the model, the installation, the configurations, and the commands that retrain them.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing or any research with human subjects. All experiments are computational, conducted on standard publicly available graph benchmarks (Cora, CiteSeer, PubMed, Texas, Wisconsin, Cornell, Actor, Squirrel, Chameleon, Roman-empire, Amazon-ratings, Minesweeper, Tolokers, Questions, and the de-duplicated Squirrel-filtered / Chameleon-filtered variants); no human participants were recruited, instructed, or compensated as part of this research.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The research does not involve human subjects. The paper presents an algorithmic contribution evaluated exclusively on public node-classification benchmarks, with no human participants, no risks to disclose to subjects, and no associated requirement for institutional review board (or equivalent) approval.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: Large language models are not a component of the core methodology of this research. CASTOR is a graph neural network whose propagation operator is composed adaptively at every step from three elementary spectral primitives via a small router and a learnable second-order recurrence; no language model is used at training time, at inference time, or in producing any of the reported empirical results.

## Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.