# GraDE: A Graph Diffusion Estimator for Frequent Subgraph Discovery in Neural Architectures

**Yikang Yang**<sup>1,3</sup> **Zhengxin Yang**<sup>1,2\*</sup> **Minghao Luo**<sup>4</sup> **Luzhou Peng**<sup>1,3</sup>

**Hongxiao Li**<sup>1,3</sup> **Wanling Gao**<sup>1,2</sup> **Lei Wang**<sup>1,2</sup>**Jianfeng Zhan**<sup>1,2</sup>

Institute of Computing Technology, Chinese Academy of Sciences<sup>1</sup>

BenchCouncil (International Open Benchmark Council)<sup>2</sup>

University of Chinese Academy of Sciences<sup>3</sup>

Department of Computer Science McCormick School of Engineering Northwestern University Evanston, IL, USA<sup>4</sup> {yangyikang23s, yangzhengxin}@ict.ac.cn

## Abstract

Finding frequently occurring subgraph patterns or network motifs in neural architectures is crucial for optimizing efficiency, accelerating design, and uncovering structural insights. However, as the subgraph size increases, enumeration-based methods are perfectly accurate but computationally prohibitive, while sampling-based methods are computationally tractable but suffer from a severe decline in discovery capability. To address these challenges, this paper proposes GraDE, a diffusion-guided search framework that ensures both computational feasibility and discovery capability. The key innovation is the Graph Diffusion Estimator (GraDE), which is the first to introduce graph diffusion models to identify frequent subgraphs by scoring their typicality within the learned distribution. Comprehensive experiments demonstrate that the estimator achieves superior ranking accuracy, with up to 114% improvement compared to sampling-based baselines. Benefiting from this, the proposed framework successfully discovers large-scale frequent patterns, achieving up to 30× higher median frequency than sampling-based methods.

## 1. Introduction

Finding frequent subgraph patterns or network motifs [18, 41] is significant for characterizing the fundamental structural properties of neural architectures. From a computational perspective, these motifs reveal recurring execution patterns that are essential for optimizing efficiency [28, 37]. From a design perspective, the discovery of such patterns provides a modular library of reusable components to accelerate architecture design [14, 15]. From an analytical perspective, these motifs serve as structural fingerprints that uncover the intrinsic regularities governing neural networks [34, 43]. These collective advantages advance both theoretical understanding and the practical engineering of neural networks.

However, finding network motifs is extremely complex, inherently challenged by a trade-off between accuracy and scalability. Enumeration-based methods offer absolute accuracy by exhaustively counting all possible subgraphs of size k [9, 41]. Unfortunately, this process is NP-hard, becoming computationally prohibitive as k increases [26]. Samplingbased methods attempt to ensure scalability by discovering patterns from a sampled subset of subgraphs [17, 22, 25, 36]. Although these methods are computationally tractable, they suffer from a severe decline in discovery capability as k increases. Specifically, as the search space expands exponentially with k, the extreme sparsity of samples leads to high variance and poor representativeness, causing a sharp decline in discovery capability.

To address these challenges, this paper proposes GraDE, a diffusion-guided search framework to ensure computational feasibility and high discovery capability. The core of this framework is the Graph Diffusion Estimator (GraDE), which is inspired by the capability of generative models in distribution learning [2, 4, 11, 16, 19, 23, 29, 30, 33, 38]. This estimator is built upon the key insight that generative models can be inverted to grade structural typicality of any instance, thereby serving as a reliable surrogate for subgraph frequency. Unlike sampling-based methods that treat each subgraph as an isolated entity, GraDE uses graph diffusion models to capture structural correlations, thereby generalizing from sparse data to a continuous probabilistic landscape.

As shown in Figure 1, the GraDE framework follows a three-stage pipeline: **(1) Subgraph Sampling** collects a representative training set from the architecture distribution; **(2) Estimator Construction** builds the Graph Diffusion Estimator by training a graph diffusion model to capture the structural distribution; **(3) Beam Search** discovers motifs by iteratively expanding candidates and pruning unpromising branches via GraDE scores. By replacing exponential subgraph counting with efficient model inference, GraDE ensures computational feasibility for large-scale patterns.

Comprehensive experiments are conducted on synthesized datasets including NAS-Bench-101 [40], NAS-Bench-201 [7], NAS-Bench-301 [13], and NAS-Bench-NLP [44], and a real-world Younger dataset [39]. The evaluation firstly confirms the effectiveness of the graph diffusion estimator as a subgraph frequency surrogate. Results show that GraDE achieves significantly higher ranking accuracy than baseline methods, especially under sample-sparse conditions, with Spearman’s rank correlation coefficient improving by up to 114% on synthesized datasets and 33% on the realworld dataset. When integrated into the search pipeline, GraDE identifies motifs with up to 30× higher median frequency than sampling-based methods for large-sized subgraphs. These results collectively demonstrate the superior discovery capability of the proposed framework.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">\*Zhengxin Yang is the corresponding author</span></small>

![](images/page_1_image_0.jpg)

Figure 1. Overview of the GraDE framework. The proposed pipeline operates in three stages: (1) Subgraph Sampling, where a representative training set is collected from target architectures; (2) Estimator Construction, where a graph diffusion model is trained to fit the subgraph frequency distribution, enabling the GraDE estimator to serve as a frequency surrogate by scoring the structural typicality of any query candidate instance; (3) Beam Search, where motifs are discovered by iteratively expanding candidates and leveraging GraDE scores to retain only the top-N promising subgraphs at each size k to prune the search space.

The main contributions of this paper are: (1) a novel **subgraph frequency estimator**, GraDE, which is the first to repurpose graph diffusion models for grading structural typicality; (2) a **search framework** that integrates GraDE with a beam search strategy to ensure computational feasibility and high discovery capability; (3) **comprehensive experiments** across various datasets confirming the effectiveness of both the estimator and the framework.

## 2. Related Work

## 2.1. Network Motif Discovery

Network motifs are high-frequency and representative subgraph patterns in a graph [18]. Traditionally, discovery methods are divided into two primary paradigms: enumerationbased and sampling-based methods.

Enumeration-based methods, represented by ESU [36], count all subgraphs of size k to get exact results. While providing absolute precision, these methods suffer from exponential computational complexity. Although subsequent optimizations [21, 24, 35] have been proposed to accelerate execution, they remain fundamentally constrained by the growth of the search space, making exact enumeration intractable for large subgraphs.

Sampling-based methods were introduced to solve these efficiency issues. Many of these approaches add random sampling to the enumeration process to avoid high costs while keeping the results unbiased, such as Rand-ESU [36], Rand-FaSE [22], and Rand-Gries [25]. Other methods sample subgraphs based on local structures [12, 27], such as NRS [17], but these are often biased. However, as k increases, the subgraph space grows exponentially, causing the sampled data to become extremely sparse. This sparsity leads to a significant decline in discovery capability, making these methods unreliable for identifying large-scale motifs in complex neural architecture datasets.

## 2.2. Graph Generative Models

Graph generative models aim to learn the distribution of graph data to generate new samples with similar structures [8]. Early approaches include GraphVAE [30], which uses variational inference for graph encoding and decoding, and GraphRNN [42], which treats generation as a sequential decision process. Other methods leverage adversarial training, such as NetGAN [2] and MolGAN [4], or utilize invertible mappings in normalizing flow-based models [16].

Recently, diffusion models have achieved state-of-the-art performance in graph generation. Initial diffusion-based works [19, 29] directly applied Gaussian noise to adjacency matrices, which often destroyed the discrete structural constraints of graphs. To resolve this, DiGress [33] introduced discrete diffusion processes, adding noise to categorical node and edge attributes to better preserve structural fidelity. Based on this, DisCo and other methods [31, 38] extended the process into continuous time, significantly enhancing the flexibility and efficiency of the generation process. More recently, research has shifted toward flow-matching methods [23], which define vector fields to transform noise into target distributions.

Despite their success in generation, these models have not yet been utilized as a subgraph frequency estimator for motif discovery, which is the focus of this work.

## 3. Preliminaries

This work studies directed graphs whose nodes and edges have categorical attributes. A k-(sub)graph G is defined as a graph consisting of exactly k nodes<sup>1</sup>. Such a k-graph is formally represented by a node type matrix $X = ( x ^ { i } ) _ { 1 \leq i \leq k } \in$ $\{ 1 , \dot { 2 } , \dot { \dots } , a \} ^ { k }$ and an edge type matrix $E = ( e ^ { i j } ) _ { 1 \leq i , j \leq k } \in$ $\dot { \{ 1 , 2 , \ldots , b \} } ^ { k \times k }$ . The scalars a and b denote the number of node and edge types, respectively, while the absence of an edge is regarded as an edge type.

The remainder of this section presents the research objective and the theoretical foundation. To facilitate these discussions, several necessary graph concepts are introduced below. A (sub)graph is connected if every pair of nodes is linked by a path, regardless of edge directions. A subgraph S of G is induced if every edge of G between nodes in S is also an edge of S. Two graphs are isomorphic if there is a one-to-one mapping between their node sets that preserves all node and edge attributes. An induced occurrence of S in G refers to a specific instance of an induced subgraph within G that is isomorphic to S.

## 3.1. Research Objective: Frequent Subgraph Discovery

This work aims to discover frequent subgraphs within a target graph set. To formally characterize this objective, it is necessary to define the subgraph counting problem:

**Definition 3.1** (Subgraph Counting Problem). Given a (sub)graph S and a graph $G ,$ the subgraph counting problem, denoted by $\operatorname { S C } ( S , G )$ , is to determine the number of induced occurrences of S in G. Two occurrences are considered distinct if their node sets differ by at least one node.

For a graph set $\mathcal { G } ,$ the subgraph counting problem extends to the total occurrences found across all $G \in { \mathcal { G } } ;$

$$
\operatorname { S C } ( S , { \mathcal { G } } ) = \sum _ { G \in { \mathcal { G } } } \operatorname { S C } ( S , G ) .\tag{1}
$$

This work uses $\mathcal { D } _ { k }$ to denote all connected induced $k -$ subgraphs in $\mathcal { G } ,$ which can be partitioned into multiple sets, such that instances are isomorphic within the same set and non-isomorphic across different sets. Each set is represented by one subgraph pattern shared by its instances, and the collection of these representatives is denoted by $\mathcal { S } _ { k } = \{ S _ { k } ^ { 1 } , S _ { k } ^ { 2 } , \dots \}$ . The relative frequency of the i-th subgraph pattern $S _ { k } ^ { i }$ is defined as:

$$
\mathsf { R F } _ { k } ( S _ { k } ^ { i } , \mathcal { G } ) = \mathsf { S C } ( S _ { k } ^ { i } , \mathcal { G } ) \Big ( \sum _ { j = 1 } ^ { | \mathcal { S } _ { k } | } \mathsf { S C } ( S _ { k } ^ { j } , \mathcal { G } ) \Big ) ^ { - 1 } .\tag{2}
$$

The research objective is thus defined as:

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>For clarity, calligraphic typeface (G) denotes sets; bold typeface (G) denotes random variables, vectors or matrices; and non-bold typeface (G) denotes specific values or instances.</span></small>

**Definition 3.2** (Frequent Subgraph Discovery). Given a graph set G and a subgraph size $k ,$ the goal is to efficiently find subgraphs $S \in \mathcal { S } _ { k }$ with high $\mathbb { R F } _ { k }$

## 3.2. Theoretical Foundation: Graph Diffusion Models

Graph diffusion models provide a generative framework that transforms samples from a simple prior distribution ${ \bf G } _ { T }   \sim   p _ { T } \; ( { \bf e . g . }$ , Gaussian, uniform, or marginal distributions [33]) into the target distribution $\mathbf { G } _ { 0 } \sim p _ { 0 }$ via a learned reverse process. For any graph instance $G _ { 0 } ,$ its generative probability can be estimated as the expectation over a latent noising trajectory $\{ \mathbf { G } _ { t } \} _ { t \in \mathcal { T } }$

$$
p _ { 0 } ( G _ { 0 } ) { = } \mathop { \mathbb { E } _ { \mathbf { G } _ { \Delta t } , \ldots , \mathbf { G } _ { T } } } _ { \sim p _ { \Delta t , \ldots , T | 0 } } \Biggl [ p _ { T } ( \mathbf { G } _ { T } ) { \prod _ { t \in \mathcal { T } } } \frac { p _ { t - \Delta t | t } ( \mathbf { G } _ { t - \Delta t } | \mathbf { G } _ { t } ) } { p _ { t | t - \Delta t } ( \mathbf { G } _ { t } | \mathbf { G } _ { t - \Delta t } ) } \Biggr ] ,\tag{3}
$$

where $\mathcal { T }   =   \{ \Delta t , \ldots , T \}$ is the time steps. Specifically, $\Delta t = 1$ for discrete time and $\Delta t \in \mathbb { R } ^ { + }$ for continuous time. This equation provides a formal way to estimate $p _ { 0 } ( G _ { 0 } )$

## 4. Method

For a graph set G and its corresponding collection of connected k-subgraphs $\mathcal { D } _ { k }$ , finding subgraphs with high relative frequency requires evaluating $\operatorname { R F } _ { k } ( G _ { 0 } , \mathcal { G } )$ for candidates $G _ { 0 } \in \mathcal { D } _ { k } , { } ^ { 2 }$ which is computationally NP-hard. GraDE circumvents this challenge based on the following observation:

**Observation 4.1** (Key Insight). The generative probability $p _ { 0 } ( G _ { 0 } )$ of a graph diffusion model trained on $\mathcal { D } _ { k }$ serves as a direct surrogate for $\mathrm { R F } _ { k } ( G _ { 0 } , \mathcal { G } )$

Accordingly, GraDE constructs a subgraph frequency estimator based on graph diffusion models.

The remainder of this section is organized as follows. Section 4.1 describes how to prepare the training set for the estimator by subgraph sampling. Section 4.2 details the graph diffusion estimator, providing the theoretical foundation for GraDE. Section 4.3 presents a realization of the estimator by factorization and parameterization. Section 4.4 introduces a beam search framework that leverages this estimator for frequent subgraph discovery.

## 4.1. Subgraph Sampling

Training the graph diffusion estimator requires the dataset $\mathcal { D } _ { k }$ . However, as the subgraph size k increases, the scale of $\mathcal { D } _ { k }$ grows exponentially, making it impossible to obtain the complete $\mathcal { D } _ { k }$ . Fortunately, the estimator can fit the global distribution using only a representative subset of $\mathcal { D } _ { k }$ , thereby bypassing the requirement for exhaustive enumeration.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>In this section, $G _ { 0 }$ denotes a k-subgraph instance from $\mathcal { D } _ { k }$ , not a full graph from G.</span></small>

GraDE employs subgraph sampling algorithms to construct the representative subset of $\mathcal { D } _ { k }$ . By ensuring each element in $\mathcal { D } _ { k }$ is sampled with equal probability, the resulting subset reflects the distribution of subgraphs in $\mathcal { D } _ { k }$ Rather than designing a new sampling algorithm, GraDE treats the sampling module as a pluggable component. This modular design enables the seamless integration of various established uniform subgraph sampling algorithms, such as Rand-ESU [36], ARS, NRS [17], and Rand-FaSE [22]. Details of these algorithms are provided in Appendix F.

## 4.2. Graph Diffusion Estimator

In principle, various graph diffusion models can be adapted to serve as estimators under the GraDE framework. In this work, the estimator is concretely instantiated into three versions based on representative discrete diffusion models: DisCo [38], DiGress [33], and DeFoG [23]. For conciseness, the following derivation focuses on the estimator based on DisCo (denoted as DisCo-E), while the formulations for alternative versions deferred to Appendix D and E.

**Forward Transition Probability.** The graph diffusion process is defined over a discrete state space $\Omega =$ $\overline { { \{ 1 , \ldots , a \} ^ { k } } } \times \overline { { \{ 1 , \ldots , b \} ^ { k ^ { 2 } } } }$ , which is formed by the Cartesian product of the state spaces for k nodes and $\bar { k } ^ { 2 }$ edges. In this space, the noising process is modeled as a continuoustime Markov chain (CTMC) $\{ \mathbf { G } _ { t } , t \in [ 0 , T ] \}$

This CTMC is controlled by a forward rate matrix $\mathbf { R } _ { t } \in$ $\mathbb { R } ^ { | \Omega | \times | \Omega | }$ , where each entry $\mathbf { R } _ { t } ( G , \tilde { G } )$ denotes the instantaneous transition rate from state G to $\tilde { G } ;$

$$
\mathbf { R } _ { t } ( G , \tilde { G } ) = \operatorname* { l i m } _ { \Delta t \to 0 } \cfrac { p _ { t + \Delta t | t } ( \tilde { G } | G ) - \delta ( G , \tilde { G } ) } { \Delta t } ,\tag{4}
$$

where $p _ { t + \Delta t | t } ( \tilde { G } | G )$ is the conditional probability that $\mathbf { G } _ { t + \Delta t } = \tilde { G }$ given $\mathbf { G } _ { t } = G$ , and $\delta ( G , \tilde { G } )$ is the Kronecker delta. For $s < t ,$ the transition probability $p _ { t | s } ( G _ { t } | G _ { s } )$ from $G _ { s }$ to $G _ { t }$ follows the Kolmogorov forward equation:

$$
\frac { d } { d t } p _ { t | s } ( G _ { t } | G _ { s } ) = \sum _ { G \in \Omega } p _ { t | s } ( G | G _ { s } ) \mathbf { R } _ { t } ( G , G _ { t } ) ,\tag{5}
$$

Assuming the forward rate matrices commute at different times $\mathrm { ( i . e . ,   \mathbf { R } _ { t } \mathbf { R } _ { s } = \mathbf { R } _ { s } \mathbf { R } _ { t } }$ for any $t , s \geq 0 )$ , Eq. (5) has a closed-form solution<sup>3</sup>(see proofs in Appendix C.1):

$$
p _ { t | s } ( G _ { t } | G _ { s } ) = \Big ( \operatorname { e x p } ( \int _ { s } ^ { t } \mathbf { R } _ { u } d u ) \Big ) _ { G _ { s } G _ { t } } ,\tag{6}
$$

which provides the explicit form for the forward transition probability $p _ { t | t - \Delta t }$ required in Eq. (3).

**Reverse Transition Probability.** Formulating $p _ { t - \Delta t | t }$ in Eq. (3) requires reversing the noising process. This reverse process is also a CTMC, governed by a reverse rate matrix $\mathbf { \hat { R } } _ { t } \in \mathbb { R } ^ { | \Omega | \times | \Omega | }$ . Under the detailed balance condition, the entries of this matrix are given by:

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>For any matrix M, the notation $( \mathbf { M } ) _ { i j }$ denotes the entry at the i-th row and j-th column, where indices i and j correspond to the states in the discrete space Ω.</span></small>

$$
\hat { \mathbf { R } } _ { t } ( \tilde { G } , G ) = \cfrac { p _ { t } ( G ) \mathbf { R } _ { t } ( G , \tilde { G } ) } { p _ { t } ( \tilde { G } ) } ,\tag{7}
$$

where $p _ { t } ( G )$ denotes the marginal probability $P ( \mathbf { G } _ { t } = G )$

As $p _ { t }$ is typically intractable, $\hat { \mathbf { R } } _ { t }$ lacks a closed-form expression, making $p _ { s | t }$ inexpressible as a matrix exponential like Eq. (6). Therefore, in this work, by leveraging the connection between the reverse CTMC and a Poisson process, $p _ { s | t }$ is derived for a sufficiently small interval $\Delta t = t - s$ as follows (see proofs in Appendix C.2):

$$
p _ { s | t } ( G _ { s } | G _ { t } ) { = }  \begin{cases} { \begin{aligned} { \left( 1 { - } \operatorname { e x p } \bigl ( \Delta t \hat { \mathbf { R } } _ { t } ( G _ { t } , } & { { } G _ { t } ) \bigr ) \right) } & { { } \frac { \hat { \mathbf { R } } _ { t } ( G _ { t } , } { \mathbf { R } _ { t } ( G _ { t } , } & { { } G _ { s } ) } } \\ { \operatorname { i f } G _ { s } \neq G _ { t } } & { { } } \\ \end{aligned} } \\ { \begin{aligned} { \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ( G _ { t } , } & { { } G _ { t } ) \right) } \\ { \operatorname { i f } G _ { s } = G _ { t } } \\ \end{aligned} } \\ \end{cases}\tag{8}
$$

Intuitively, this approximation models the evolution over ∆t as a Poisson process. The case $G _ { s } = G _ { t }$ represents no state transition. For $G _ { s } \neq G _ { t }$ , the probability is the product of at least one transition occurring, $1 - \operatorname { e x p } ( \Delta t \hat { \mathbf { R } } _ { t } ( G _ { t } , G _ { t } ) )$ , and the conditional probability of jumping specifically to state $G _ { s } , \mathrm { i . e . }$ ., the ratio of the transition rate to the total exit rate.

**Monte Carlo Estimation.** Given the transition probabilities derived above, $p _ { 0 } ( G _ { 0 } )$ in (3) can be estimated via Monte Carlo trials. Each Monte Carlo trial stochastically samples a noising path $\{ \mathbf { G } _ { t } \} _ { t \in \mathcal { T } }$ from $G _ { 0 }$ , calculates its joint probability using Eq. (6) and (8). By averaging these path-wise joint probabilities over multiple trials, an estimate of $p _ { 0 } ( G _ { 0 } )$ is obtained. Alg. 2 in Appendix A describes this procedure.

## 4.3. Factorized Realization and Parameterization

While Section 4.2 provides a formulation for estimating generative probabilities via Monte Carlo trials, it lacks concrete forms for the forward rate matrix $\mathbf { R } _ { t }$ and its reverse counterpart $\hat { \mathbf { R } } _ { t } .$ . This section employs factorization and neural parameterization to provide a concrete implementation.

**Factorized Forward Process.** Following existing practices [38], this work applies noise independently to each node and edge. All nodes and edges share the same forward rate matrices: $\mathbf { R } _ { t } ^ { X } = \beta ( t ) \mathbf { R } _ { x }$ and $\mathbf { R } _ { t } ^ { E } = \beta ( t ) \mathbf { R } _ { e }$ . Specifically, $\mathbf { R } _ { x } = \mathbf { 1 } \mathbf { 1 } ^ { \top } - a \mathbf { I }$ and $\mathbf { R } _ { e } = \mathbf { 1 } \mathbf { 1 } ^ { \top } - b \mathbf { I }$ are constant matrices, with the noise schedule given by $\beta ( t ) = \alpha \gamma ^ { t } \log ( \gamma )$ . Such independence allows the forward transition probability to factorize into the product of individual node and edge transitions. Solving the component-wise Kolmogorov forward equation(cf. Eq. (5)), Theorem 4.2 specifies the concrete form of the forward transition probability (see proofs in Appendix C.3).

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Theorem 4.3 (Reverse Transition Probability). For
a small time step $\Delta t = t - s ,$ the reverse transition
probability from $G _ { t }$ to $G _ { s }$ is given by:
$p _ { s | t } ( G _ { s } | G _ { t } ) = \prod _ { i = 1 } ^ { k } p _ { s | t } ( x _ { s } ^ { i } | G _ { t } ) \prod _ { i , j = 1 } ^ { k } p _ { s | t } ( e _ { s } ^ { i j } | G _ { t } ) .$
( ) 12
where the transition probability for the i-th node from
state $x _ { t } ^ { i }$ to $x _ { s } ^ { i }$ is given by:
$p _ { s | t } ( x _ { s } ^ { i } | G _ { t } ) { = } \left\{ \begin{aligned} { \left( \operatorname { e x p } \Bigl ( \Delta t \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } ,  { x } _ { t } ^ { i } ) \Bigr ) { - } 1 \right) } &amp; { { } \frac { \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } ,  { x } _ { s } ^ { i } ) } { \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } ,  { x } _ { t } ^ { i } ) } } \\ { \mathit { i f }  { x } _ { s } ^ { i } \neq  { x } _ { t } ^ { i } } &amp; { { } } \\ { \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } ,  { x } _ { t } ^ { i } ) \right) } &amp; { { } } \\ { \mathit { i f }  { x } _ { s } ^ { i } =  { x } _ { t } ^ { i } } &amp; { { } } \\ \end{aligned} \right. .$
13 ( )
The transition probability $p _ { s | t } ( e _ { s } ^ { i j } | G _ { t } )$ for the edge
between nodes i and j is given analogously.
</div>

**Theorem 4.2** (Forward Transition Probability). For any $0 \leq s < t \leq T ,$ , the forward transition probability from $G _ { s }$ to $G _ { t }$ is given by:

$$
p _ { t | s } ( G _ { t } | G _ { s } ) = \prod _ { i = 1 } ^ { k } p _ { t | s } ( x _ { t } ^ { i } | x _ { s } ^ { i } ) \prod _ { i , j = 1 } ^ { k } p _ { t | s } ( e _ { t } ^ { i j } | e _ { s } ^ { i j } ) ,\tag{9}
$$

where the transition probability for the i-th node from state $x _ { s } ^ { i }$ to xit is given by:

$$
p _ { t | s } ( x _ { t } ^ { i } | x _ { s } ^ { i } ) = \Big ( \operatorname { e x p } ( \int _ { s } ^ { t } \beta ( u ) \mathbf { R } _ { x } d u ) \Big ) _ { x _ { s } ^ { i } x _ { t } ^ { i } } .\tag{10}
$$

The transition probability $p _ { t | s } ( e _ { t } ^ { i j } | e _ { s } ^ { i j } )$ for the edge between nodes i and j is given analogously.

**Factorized Reverse Process.** Similar to the forward process, the reverse graph transition decomposes into independent node and edge components. Applying Bayes theorem to component-wise forward rates yields the reverse rate matrix for node i (proofs in Appendix C.4):

$$
\hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , \tilde { x } _ { t } ^ { i } ) = \beta ( t ) \mathbf { R } _ { x } ( \tilde { x } _ { t } ^ { i } , x _ { t } ^ { i } ) \sum _ { x _ { 0 } ^ { i } } \cfrac { p _ { t | 0 } ( \tilde { x } _ { t } ^ { i } | x _ { 0 } ^ { i } ) } { p _ { t | 0 } ( x _ { t } ^ { i } | x _ { 0 } ^ { i } ) } p _ { 0 | t } ( x _ { 0 } ^ { i } | G _ { t } ) .\tag{11}
$$

The edge-specific reverse rate matrix $\hat { \mathbf { R } } _ { t } ^ { i j }$ is given similarly. Notably, both reverse rate matrices depend on the entire graph $G _ { t }$ via the posterior $p _ { 0 | t } ( \cdot | G _ { t } )$ , capturing structural context during denoising. Theorem 4.3 specifies the reverse transition probability (proofs in Appendix C.4).

(12)

(13)

**Model Parameterization.** Thus far, all derivations for the graph diffusion estimator are complete except for the posterior distributions $p _ { 0 | t } ( x _ { 0 } ^ { i } | G _ { t } )$ in Eq. (11) and $p _ { 0 | t } ( e _ { 0 } ^ { i j } | G _ { t } )$ in the edge reverse rate matrix. A neural network ϕ<sub>θ</sub> is employed to parameterize these distributions, denoted as $p _ { 0 | t } ^ { \theta } ( G _ { 0 } | G _ { t } )$ . By taking the noisy graph $G _ { t }$ at time t as input, the model predicts the categorical probabilities for each node and edge attribute of the original clean graph:

$$
\hat { x } _ { 0 } ^ { i } = p _ { 0 | t } ^ { \theta } ( x _ { 0 } ^ { i } | G _ { t } ) , \quad \hat { e } _ { 0 } ^ { i j } = p _ { 0 | t } ^ { \theta } ( e _ { 0 } ^ { i j } | G _ { t } ) .\tag{14}
$$

The optimization of the network parameters θ is achieved by minimizing the following cross-entropy (CE) loss function:

$$
\mathcal { L } = \mathop { \mathbb { E } _ { t \sim \mathcal { U } ( 0 , T ) } } _ { \mathbf { G } _ { 0 } \sim p _ { 0 } } \left[ \sum _ { i = 1 } ^ { k } \operatorname { C E } ( x _ { 0 } ^ { i } , \hat { x } _ { 0 } ^ { i } ) + \lambda \sum _ { i , j = 1 } ^ { k } \operatorname { C E } ( e _ { 0 } ^ { i j } , \hat { e } _ { 0 } ^ { i j } ) \right] .\tag{15}
$$

This work adopts the Graph Transformer architecture as the backbone for $\phi _ { \theta } ;$ further implementation details regarding the model architecture are provided in Appendix G.4.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Beam Search
Input: Graph set $\mathcal { G } ,$ target size $k _ { m a x } ,$ top-N threshold $N .$
graph diffusion estimator $p ^ { \theta }$
Output: Top-N frequent subgraphs $\mathcal { F } _ { k _ { m a x } } ,$
$\mathcal { C } _ { 3 }$ ← Enumerate all 3-subgraphs in $\mathcal { G }$
$\mathcal { F } _ { 3 }$ ← select top-N from $\mathcal { C } _ { 3 }$
for $k = 3 \rightarrow k _ { m a x } - 1$ do
$\mathcal { C } _ { k + 1 } \leftarrow$ ExpandOneNode $( \mathcal { G } , \mathcal { F } _ { k } )$
Compute scores $s _ { g } = p ^ { \theta } ( g )$ for all $g \in \mathcal { C } _ { k + 1 }$
$\mathcal { F } _ { k + 1 } \leftarrow$ select top-N from $\mathcal { C } _ { k + 1 }$
end for
return $\mathcal { F } _ { k _ { m a x } }$
</div>

## 4.4. Beam Search

Leveraging the graph diffusion estimator, GraDE adopts a beam search framework to discover frequent subgraphs. The process follows a node-incremental expansion strategy. Initially, all connected subgraphs of size k = 3 are enumerated, with their exact frequencies and instance locations recorded. In each iteration, the top-N frequent k-subgraphs are selected as seeds. These seeds, with their locations, are used to generate candidate (k + 1)-subgraphs by adding an adjacent node, which are then scored by the estimator. Only candidates with high predicted probabilities are retained for the next iteration. The complete procedure and further details are provided in Alg. 1 and Appendix B.

## 5. Experiments

In this section, comprehensive experiments are conducted to evaluate GraDE. Section 5.1 details the experimental setup. Section 5.2 compares the GraDE estimator with baselines. Section 5.3 provides an ablation study to investigate how key hyperparameters influence the performance of the GraDE estimator. Section 5.4 evaluates the overall effectiveness of the GraDE framework in finding frequent subgraph patterns.

## 5.1. Experimental Setup

Table 1. Statistical information of different datasets (NB is the abbreviation for NAS-Bench). Statistics include the maximum number of nodes in a single graph, the total number of nodes across all graphs, and the number of operator types.

|  | Max#Nodes | Sum#Nodes | #Operators |
| --- | --- | --- | --- |
| NB-101 | 7 | 2898k | 5 |
| NB-201 | 8 | 125k | 7 |
| NB-301 | 11 | 220k | 11 |
| Younger | 45670 | 28780k | 314 |

**Dataset.** Datasets utilized in the experiments are divided into synthesized and real-world datasets. The synthesized datasets include NAS-Bench-101 [40], NAS-Bench-201 [7] and NAS-Bench-301 [13] datasets. For the realworld dataset, this paper employs Younger, which is the first real-world neural architecture dataset [39]. Their information is shown in Table 1. See G.1 for more details.

**Key Hyperarameters.** The estimator performance depends on the training set, which is determined by three parameters: subgraph size k, sampling method, and sampling density <sup>4</sup>. Another parameter is estimation rounds, which is the number of Monte Carlo trials for estimating $p _ { 0 } ( G _ { 0 } )$

**Evaluation Protocol.** The evaluation consists of two parts. First, the estimator performance is evaluated by Spearman’s rank correlation coefficient (Spearman’s $\rho )$ and Kendall’s rank correlation coefficient (Kendall’s τ ) between predicted scores and ground-truth frequencies obtained from exhaustive enumeration of k-subgraphs. Second, the overall framework is evaluated for larger k where enumeration is infeasible. This part compares the mean and median frequencies of the discovered top-N subgraphs, verified by VF2 [6] algorithm with a cutoff time. Details are in G.2.

## 5.2. The Performance of Graph Diffusion Estimator

To the best of our knowledge, this work is the first to apply graph diffusion models for subgraph frequency estimation. Besides DisCo-E in Section 4.2, this section further adapts and implements several representative graph generative models, including DiGress [33], DeFoG [23], and Graph-VAE [30], as subgraph frequency estimators for comparison. These models are evaluated alongside sampling-based methods, including ARS, NRS [17], Rand-ESU [36], and Rand-FaSE [22]. For a fair comparison, the sampling density for all methods is fixed to 0.1. For generative methods, Rand-ESU serves as the sampling method for constructing the training set. The performance of all methods is evaluated across subgraph sizes $k \in \{ 4 , 5 \}$ , as obtaining ground truth for larger k on Younger is computationally prohibitive.

As shown in Table 2, DisCo-E achieves the best or secondbest performance across all datasets. Specifically, DisCo-E significantly improves Spearman’s $\rho$ by up to 114% on synthesized NAS-Bench-101 and 33% on real-world Younger (both vs. Rand-ESU, k = 5). Furthermore, diffusion-based and flow-based methods, including DiGress-E and DeFoG, significantly outperform sampling and VAE-based methods on synthesized datasets, reflecting their superior capability in modeling underlying frequency distributions. These results demonstrate the overall superiority of leveraging graph diffusion models as subgraph frequency estimators, with DisCo-E consistently achieving the overall best results.

## 5.3. Ablation Study

This section investigates the impact of key hyperparameters on the estimators’ performance, including the estimation rounds, the sampling density, and the sampling method.

![](images/page_5_chart_13.jpg)

Figure 2. Spearman’s $\rho$ across different estimation rounds. All estimators (DisCo-E, DeFoG-E, and DiGress-E) are paired with the Rand-ESU sampling method at a fixed sampling density of 0.1. The parameter k in the legend denotes the subgraph size.

**Impact of Estimation Rounds.** The estimation rounds influence both performance and computational cost. Figure 2 presents Spearman’s ρ across different methods and subgraph sizes $( k \in \{ 4 , 5 \} )$ as estimation rounds increase. For all estimators, Spearman’s $\rho$ initially rises and then stabilizes. DisCo-E and DiGress-E converge at approximately 20 rounds, while DeFoG-E stabilizes around 60 rounds. These elbow points represent an optimal trade-off between performance and efficiency, indicating that GraDE’s Monte Carlo process converges rapidly with limited iterations.

**Impact of Sampling Density.** The sampling density is directly related to the total number of sampled subgraphs. Since the sampling cost grows exponentially with the sampling density (see Appendix H.3), a high sampling density leads to prohibitive computational costs. Figure 3 shows the performance of various methods as the sampling density increases from 0.1 to 0.5. For sampling-based methods, their performance improves with higher sampling densities. In contrast, the performance of graph diffusion estimators is stable, approaching their optimum at a sampling density of only 0.1. Notably, DisCo-E achieves higher performance at 0.1 density than all sampling-based methods at 0.5 density. These results demonstrate that GraDE can achieve superior performance even under sparse sampling conditions, which is crucial for mitigating the exponentially increasing costs of subgraph sampling.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>4</sup>The ratio of non-isomorphic k-subgraph types in the training set to that in the dataset. For a dataset with 5 types, 0.4 means the training set contains instances from 2 types (e.g., {A, A, A, B}).</span></small>

Table 2. Performance of different methods on synthesized and real-world datasets. Results are reported as mean±std for $k \in \{ 4 , 5 \}$ at a sampling density of 0.1. Evaluation metrics are Spearman’s ρ and Kendall’s τ . Bold and underlined values denote the best and second-best performance, respectively. DisCo-E, DeFoG-E, and DiGress-E denote estimators built upon corresponding graph diffusion models, using Rand-ESU for training set construction. Estimation rounds are fixed to 20 for DisCo-E, DiGress-E, and GraphVAE, and 60 for DeFoG-E. The ARS sampling method timed out on the Younger dataset, indicated by “X”. Due to the prohibitive cost of exact enumeration to obtain ground truth for size k = 5, results on Younger are evaluated on a random 10% subset of graphs.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Class</td><td colspan="2">NAS-Bench-101</td><td colspan="2">NAS-Bench-201</td><td colspan="2">NAS-Bench-301</td><td colspan="2">Younger</td></tr><tr><td> $\rho \uparrow$ </td><td> $\tau \uparrow$ </td><td> $\rho \uparrow$ </td><td>T↑</td><td> $\rho \uparrow$ </td><td> $\tau \uparrow$ </td><td> $\rho \uparrow$ </td><td> $\tau \uparrow$ </td></tr><tr><td colspan="10">Subgraph size  $k = 4$ </td></tr><tr><td>ARS</td><td>Sampling</td><td> $0 . 3 3 { \scriptstyle \pm   0 . 0 0 8 }$ </td><td> $0 . 2 7   \scriptstyle \pm   0 . 0 0 7$ </td><td> $0 . 4 1   \scriptstyle \pm   0 . 0 0 5$ </td><td> $0 . 3 8 { \scriptstyle \pm   0 . 0 0 4 }$ </td><td> $0 . 4 2 { \scriptstyle \pm   0 . 0 0 5 }$ </td><td> $0 . 3 5   \scriptstyle \pm   0 . 0 0 4$ </td><td>X</td><td>X</td></tr><tr><td>NRS</td><td>Sampling</td><td> $0 . 3 4 \substack { \pm   0 . 0 0 5 }$ </td><td> $0 . 2 8 { \scriptstyle \pm   0 . 0 0 4 }$ </td><td> $0 . 3 9 { \scriptstyle \pm \: 0 . 0 0 9 }$ </td><td> $0 . 3 6 { \scriptstyle \pm   0 . 0 0 9 }$ </td><td> $0 . 4 1   \scriptstyle \pm   0 . 0 0 2$ </td><td> $0 . 3 4 \substack { \pm   0 . 0 0 2 }$ </td><td> $0 . 4 5   \scriptstyle \pm   0 . 0 0 0$ </td><td> $0 . 3 8 { \scriptstyle \pm   0 . 0 0 0 }$ </td></tr><tr><td>Rand-ESU</td><td>Sampling</td><td> $0 . 3 6 { \scriptstyle \pm   0 . 0 2 2 }$ </td><td> $0 . 2 9 \pm \scriptstyle 0 . 0 1 8$ </td><td> $0 . 3 9 { \scriptstyle \pm \: 0 . 0 1 2 }$ </td><td> $0 . 3 6 { \scriptstyle \pm \: 0 . 0 1 1 }$ </td><td> $0 . 4 2 { \scriptstyle \pm   0 . 0 0 7 }$ </td><td> $0 . 3 5   \scriptstyle \pm   0 . 0 0 6$ </td><td> $\underline { { 0 . 4 6 } } { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $0 . 3 8 { \scriptstyle \pm   0 . 0 0 1 }$ </td></tr><tr><td>Rand-FaSE</td><td>Sampling</td><td> $0 . 3 4 \substack { \pm   0 . 0 1 1 }$ </td><td> $0 . 2 8 { \scriptstyle \pm   0 . 0 0 9 }$ </td><td> $0 . 4 0 { \scriptstyle \pm \: 0 . 0 1 4 }$ </td><td> $0 . 3 7 { \scriptstyle \pm \: 0 . 0 1 3 }$ </td><td> $0 . 4 3 { \scriptstyle \pm   0 . 0 0 4 }$ </td><td> $0 . 3 6 { \scriptstyle \pm   0 . 0 0 4 }$ </td><td> $0 . 3 5   \scriptstyle \pm   0 . 0 0 1$ </td><td> $0 . 2 9 { \scriptstyle \pm   0 . 0 0 1 }$ </td></tr><tr><td>GraphVAE</td><td>VAE</td><td> $0 . 4 0 { \scriptstyle \pm \: 0 . 0 2 1 }$ </td><td> $0 . 2 7   \scriptstyle \pm   0 . 0 1 7$ </td><td> $0 . 3 4 \substack { \pm   0 . 0 5 8 }$ </td><td> $0 . 2 6 \substack { \pm   0 . 0 4 8 }$ </td><td> $0 . 2 2 { \scriptstyle \pm   0 . 0 1 1 }$ </td><td> $0 . 1 4 \substack { \pm   0 . 0 0 8 }$ </td><td> $0 . 3 8 { \scriptstyle \pm   0 . 0 0 2 }$ </td><td> $0 . 2 6 { \scriptstyle \pm   0 . 0 0 2 }$ </td></tr><tr><td>DiGress-E</td><td>Diffusion</td><td> $0 . 6 0 { \scriptstyle \pm \: 0 . 0 7 7 }$ </td><td> $0 . 4 3 { \scriptstyle \pm   0 . 0 6 3 }$ </td><td> $0 . 7 2 { \scriptstyle \pm \: 0 . 0 6 5 }$ </td><td> $0 . 5 7 { \scriptstyle \pm \: 0 . 0 4 2 }$ </td><td> $0 . 5 1   \scriptstyle \pm   0 . 1 1 7$ </td><td> $0 . 3 5   \scriptstyle \pm   0 . 1 0 1$ </td><td> $0 . 3 8 { \scriptstyle \pm   0 . 0 0 8 }$ </td><td> $0 . 2 7   \pm   \scriptstyle 0 . 0 0 6$ </td></tr><tr><td>DeFoG-E</td><td>Flow</td><td> $\underline { { 0 . 8 4 } } { \scriptstyle \pm   0 . 0 1 0 }$ </td><td> $\underline { { 0 . 6 5 } } { \scriptstyle \pm \; 0 . 0 0 6 }$ </td><td> $\underline { { 0 . 7 5 } } { \scriptstyle \pm \; 0 . 0 6 0 }$ </td><td> $\underline { { 0 . 6 0 } } { \scriptstyle \pm \; 0 . 0 3 8 }$ </td><td> $\underline { { 0 . 7 0 } } { \scriptstyle \pm   0 . 1 1 0 }$ </td><td> $\mathbf { 0 . 5 2 } \pm \scriptstyle 0 . 0 9 0$ </td><td> $0 . 4 1 { \scriptstyle \pm   0 . 0 1 3 }$ </td><td> $0 . 2 9 { \scriptstyle \pm   0 . 0 0 9 }$ </td></tr><tr><td>DisCo-E</td><td>Diffusion</td><td> $\mathbf { 0 . 8 8 } { \scriptstyle \pm \; 0 . 0 2 3 }$ </td><td> $\mathbf { 0 . 7 1 } _ { \pm   0 . 0 3 2 }$ </td><td> $\mathbf { 0 . 7 9 } _ { \pm \: 0 . 0 3 0 }$ </td><td> $\mathbf { 0 . 6 6 } { \scriptstyle \pm \: 0 . 0 2 9 }$ </td><td> $\mathbf { 0 . 7 0 } _ { \pm   0 . 0 3 2 }$ </td><td> $\underline { { 0 . 5 1 } } { \scriptstyle \pm \; 0 . 0 2 9 }$ </td><td> $\mathbf { 0 . 5 5 } \substack { \pm   0 . 0 0 7 }$ </td><td> $\mathbf { 0 . 4 0 } { \scriptstyle \pm \; 0 . 0 0 6 }$ </td></tr><tr><td colspan="10">Subgraph size  $k = 5$ </td></tr><tr><td>ARS</td><td>Sampling</td><td> $0 . 4 3 { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $0 . 3 7   \scriptstyle \pm   0 . 0 0 1$ </td><td> $0 . 3 1 { \scriptstyle \pm   0 . 0 0 4 }$ </td><td> $0 . 2 8 { \scriptstyle \pm   0 . 0 0 3 }$ </td><td> $0 . 4 2 { \scriptstyle \pm   0 . 0 0 2 }$ </td><td> $0 . 3 6 { \scriptstyle \pm   0 . 0 0 2 }$ </td><td>X</td><td>X</td></tr><tr><td>NRS</td><td>Sampling</td><td> $0 . 4 2 { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $0 . 3 6 { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $0 . 3 2 { \scriptstyle \pm   0 . 0 0 6 }$ </td><td> $0 . 2 9 { \scriptstyle \pm \: 0 . 0 0 6 }$ </td><td> $0 . 4 1   \scriptstyle \pm   0 . 0 0 2$ </td><td> $0 . 3 5   \scriptstyle \pm   0 . 0 0 2$ </td><td> $0 . 4 1   \scriptstyle \pm   0 . 0 0 0$ </td><td> $\underline { { 0 . 3 5 } } { \scriptstyle \pm \; 0 . 0 0 0 }$ </td></tr><tr><td>Rand-ESU</td><td>Sampling</td><td> $0 . 4 4 \substack { \pm   0 . 0 0 2 }$ </td><td> $0 . 3 8 { \scriptstyle \pm   0 . 0 0 2 }$ </td><td> $0 . 3 3 { \scriptstyle \pm \: 0 . 0 1 1 }$ </td><td> $0 . 3 0 { \scriptstyle \pm \: 0 . 0 1 0 }$ </td><td> $0 . 4 2 { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $0 . 3 6 { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $0 . 4 2 { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $\underline { { 0 . 3 5 } } \substack { \pm   0 . 0 0 0 }$ </td></tr><tr><td>Rand-FaSE</td><td>Sampling</td><td> $0 . 4 2 { \scriptstyle \pm   0 . 0 0 2 }$ </td><td> $0 . 3 6 { \scriptstyle \pm   0 . 0 0 2 }$ </td><td> $0 . 3 0 { \scriptstyle \pm \: 0 . 0 0 7 }$ </td><td> $0 . 2 7   \scriptstyle \pm   0 . 0 0 7$ </td><td> $0 . 4 3 { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $0 . 3 7   \pm   \scriptstyle 0 . 0 0 1$ </td><td> $0 . 3 3 { \scriptstyle \pm   0 . 0 0 7 }$ </td><td> $0 . 2 8 { \scriptstyle \pm   0 . 0 0 6 }$ </td></tr><tr><td>GraphVAE</td><td>VAE</td><td> $0 . 4 2 { \scriptstyle \pm \: 0 . 0 1 1 }$ </td><td> $0 . 3 0 { \scriptstyle \pm \: 0 . 0 0 9 }$ </td><td> $0 . 7 0 { \scriptstyle \pm \: 0 . 0 0 9 }$ </td><td> $0 . 5 6 { \scriptstyle \pm \: 0 . 0 0 8 }$ </td><td> $0 . 4 6 { \scriptstyle \pm   0 . 0 0 4 }$ </td><td> $0 . 3 5   \scriptstyle \pm   0 . 0 0 4$ </td><td> $0 . 3 2 { \scriptstyle \pm   0 . 0 0 3 }$ </td><td> $0 . 2 3 { \scriptstyle \pm   0 . 0 0 2 }$ </td></tr><tr><td>DiGress-E</td><td>Diffusion</td><td> $0 . 8 8 { \scriptstyle \pm   0 . 0 0 3 }$ </td><td> $0 . 7 3   \scriptstyle \pm   0 . 0 0 4$ </td><td> $\underline { { 0 . 8 5 } } { \scriptstyle \pm \; 0 . 0 0 1 }$ </td><td> $\underline { { 0 . 7 0 } } { \scriptstyle \pm   0 . 0 0 1 }$ </td><td> $\mathbf { 0 . 8 1 } _ { \pm   0 . 0 0 7 }$ </td><td> $\mathbf { 0 . 6 4 } { \scriptstyle \pm \; 0 . 0 0 9 }$ </td><td> $0 . 4 0 { \scriptstyle \pm   0 . 0 0 8 }$ </td><td> $0 . 2 8 { \scriptstyle \pm   0 . 0 0 6 }$ </td></tr><tr><td>DeFoG-E</td><td>Flow</td><td> $\underline { { 0 . 9 1 } } { \scriptstyle \pm   0 . 0 0 7 }$ </td><td> $\underline { { 0 . 7 5 } } { \scriptstyle \pm \; 0 . 0 0 9 }$ </td><td> $0 . 6 1   \scriptstyle \pm   0 . 0 0 4$ </td><td> $0 . 4 7   \scriptstyle \pm   0 . 0 0 3$ </td><td> $0 . 7 4 { \scriptstyle \pm   0 . 0 1 8 }$ </td><td> $0 . 5 6 { \scriptstyle \pm \: 0 . 0 1 6 }$ </td><td> $\underline { { 0 . 4 7 } } { \scriptstyle \pm   0 . 0 0 2 }$ </td><td> $0 . 3 3 { \scriptstyle \pm   0 . 0 0 2 }$ </td></tr><tr><td>DisCo-E</td><td>Diffusion</td><td> $\mathbf { 0 . 9 4 } _ { \pm   0 . 0 0 2 }$ </td><td> $\mathbf { 0 . 8 1 } _ { \pm   0 . 0 0 2 }$ </td><td> $\mathbf { 0 . 8 7 } \pm \scriptstyle 0 . 0 1 6$ </td><td> $\mathbf { 0 . 7 3 } { \scriptstyle \pm \; 0 . 0 2 0 }$ </td><td> $\underline { { 0 . 7 9 } } { \scriptstyle \pm   0 . 0 0 6 }$ </td><td> $\underline { { 0 . 6 0 } } { \scriptstyle \pm \; 0 . 0 0 8 }$ </td><td> $\mathbf { 0 . 5 6 } { \scriptstyle \pm \; 0 . 0 0 2 }$ </td><td> $\mathbf { 0 . 4 0 } _ { \pm \: 0 . 0 0 1 }$ </td></tr></table>

![](images/page_6_chart_2.jpg)

Figure 3. Spearman’s ρ across different sampling densities. All estimators (DisCo-E, DeFoG-E, and DiGress-E) are paired with Rand-ESU. The subgraph size is fixed to 5. The estimation rounds are fixed to 20 for DisCo-E and DiGress-E, and 60 for DeFoG-E.

![](images/page_6_chart_4.jpg)

Figure 4. Spearman’s ρ across different sampling methods. DisCo-E, DiGress-E, and DeFoG-E are estimators. The subgraph size is fixed to 5. The sampling density is fixed to 0.1. Estimation rounds are fixed to 20 for DisCo-E and DiGress-E, and 60 for DeFoG-E.

**Impact of Sampling Method.** Figure 4 compares the performance of various graph diffusion estimators when paired with different sampling methods. Results on NAS-Bench-101 and NAS-Bench-201 show that the performance for all estimators remains stable across different sampling methods, verifying the robustness of GraDE. Nevertheless, Rand-ESU consistently achieves the best or near-best results in most cases, which is likely due to its unbiased sampling nature.

![](images/page_7_chart_0.jpg)

Figure 5. Median frequencies of top-50 discovered subgraphs. GraDE(Rand-ESU), GraDE(Rand-FaSE), and GraDE(NRS) denote the GraDE framework with corresponding sampling methods.

## 5.4. Discovery Capability of the GraDE Framework

To evaluate GraDE’s capability to find frequent subgraph patterns, experiments are conducted on the real-world Younger dataset for $k \in \{ 4 , \ldots , 1 5 \}$ . The GraDE framework, specifically using DisCo-E trained on samples from NRS, Rand-ESU, or Rand-FaSE, is compared against these samplingbased methods. For each k, the sampling baselines draw 40,000 instances, while GraDE utilizes the same samples for training before initiating the search. Following the beam search strategy in Section 4.4, GraDE starts from 3- subgraphs and retains the top-1000 candidates per iteration via DisCo-E scores. Finally, the true frequencies of the top-50 discovered subgraphs are verified via VF2 algorithm.

Figure 5 presents the median frequencies of the top-50 discovered subgraphs as quantitative measures of discovery quality. As shown, a performance crossover occurs as k increases: while sampling-based methods are better for smaller k, GraDE gains a substantial advantage for $k \geq 1 0$ . In this range, GraDE (Rand-ESU) outperforms Rand-ESU by over 100×, while GraDE (Rand-FaSE) and GraDE (NRS) achieve 10× and 2.5× average improvements over their respective sampling baselines. Notably, GraDE (Rand-ESU) emerges as the best overall combination starting from k = 8. This advantage over the best sampling-based method exceeds 30× in large-scale scenarios $( k \geq 1 0 )$ , demonstrating GraDE’s superior capability in discovering large-scale frequent subgraph patterns.

Figure 6 decomposes the cumulative runtime of GraDE (Rand-ESU) from k = 4 into sampling, training, and beam search. As k increases, sampling occupies an expanding proportion of the total time, whereas the additional overhead from model training and beam search becomes relatively marginal. Notably, while the sampling time grows rapidly with k, the training and search costs exhibit modest growth. This efficiency contrasts with exact enumeration, which becomes computationally prohibitive as k increases. These results demonstrate the computational feasibility of GraDE.

![](images/page_7_chart_7.jpg)

Figure 6. Runtime combination of GraDE (Rand-ESU).

## 6. Conclusion

This paper proposes GraDE, a novel framework for frequent subgraph discovery in neural architectures. It is the first to apply a graph diffusion model to score subgraph typicality as a frequency estimator. This framework overcomes the exponential complexity of enumeration-based methods and the limited scalability of sampling-based methods. Comprehensive experiments validate the effectiveness of the GraDE estimator and the overall GraDE framework. Future work will extend this method to more diverse graph domains.

## References

[1] Rohan Asthana, Joschua Conrad, Youssef Dawoud, Maurits Ortmanns, and Vasileios Belagiannis. Multi-conditioned graph diffusion for neural architecture search. Transactions on Machine Learning Research, 2024. 25

[2] Aleksandar Bojchevski, Oleksandr Shchur, Daniel Zugner, ¨ and Stephan Gunnemann. NetGAN: Generating graphs via ¨ random walks. In International Conference on Machine Learning (ICML), 2018. 1, 2

[3] Andrew Campbell, Jason Yim, Regina Barzilay, Tom Rainforth, and Tommi Jaakkola. Generative flows on discrete state-spaces: Enabling multimodal flows with applications to protein co-design. In International Conference on Machine Learning (ICML), 2024. 17

[4] Nicola De Cao and Thomas Kipf. MolGAN: An implicit generative model for small molecular graphs. ArXiv, abs/1805.11973, 2018. 1, 2

[5] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Meghan Cowan, Haichen Shen, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. TVM: An automated end-to-end optimizing compiler for deep learning. In USENIX Conference on Operating Systems Design and Implementation (OSDI), 2018. 32

[6] L.P. Cordella, P. Foggia, C. Sansone, and M. Vento. A (sub)graph isomorphism algorithm for matching large graphs. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 26(10):1367–1372, 2004. 6

[7] Xuanyi Dong and Yi Yang. NAS-Bench-201: Extending the scope of reproducible neural architecture search. In International Conference on Learning Representations (ICLR), 2020. 1, 6, 25

[8] Wenqi Fan, Cheng-Yun Karen Liu, Yunqing Liu, Jiatong Li, Hang Li, Hui Liu, Jiliang Tang, and Qing Li. Generative diffusion models on graphs: Methods and applications. In International Joint Conference on Artificial Intelligence, 2023. 2

[9] Tomaz Ho ˇ cevar and Janez Dem ˇ sar. A combinatorial approach ˇ to graphlet counting. Bioinformatics, 30(4):559–565, 2014. 1

[10] Johan Ludwig William Valdemar Jensen. Sur les fonctions convexes et les inegalit ´ es entre les valeurs moyennes. ´ Acta mathematica, 30(1):175–193, 1906. 11

[11] Jaehyeong Jo, Seul Lee, and Sung Ju Hwang. Score-based generative modeling of graphs via the system of stochastic differential equations. In International Conference on Machine Learning (ICML), 2022. 1

[12] N. Kashtan, S. Itzkovitz, R. Milo, and U. Alon. Efficient sampling algorithm for estimating subgraph concentrations and detecting network motifs. Bioinformatics, 20(11):1746–1758, 2004. 2

[13] Nikita Klyuchnikov, Ilya Trofimov, Ekaterina Artemova, Mikhail Salnikov, Maxim Fedorov, Alexander Filippov, and Evgeny Burnaev. NAS-Bench-NLP: Neural architecture search benchmark for natural language processing. IEEE Access, 10:45736–45747, 2022. 1, 6, 25

[14] Jianxin Li, Qingyun Sun, Hao Peng, Beining Yang, Jia Wu, and Philip S. Yu. Adaptive subgraph neural network with reinforced critical structure mining. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 45(7): 8063–8080, 2023. 1

[15] Yanxi Li, Minjing Dong, Yunhe Wang, and Chang Xu. Neural architecture search in a proxy validation loss landscape. In International Conference on Machine Learning (ICML), 2020. 1

[16] Jenny Liu, Aviral Kumar, Jimmy Ba, Jamie Kiros, and Kevin Swersky. Graph normalizing flows. In Advances in Neural Information Processing Systems (NeurIPS), 2019. 1, 2

[17] Xuesong Lu and Stephane Bressan. Sampling Connected ´ Induced Subgraphs Uniformly at Random. In International Conference on Scientific and Statistical Database Management (SSDBM), 2012. 1, 2, 4, 6, 21

[18] R. Milo, S. Shen-Orr, S. Itzkovitz, N. Kashtan, D. Chklovskii, and U. Alon. Network motifs: Simple building blocks of complex networks. Science, 298(5594):824–827, 2002. 1, 2

[19] Chenhao Niu, Yang Song, Jiaming Song, Shengjia Zhao, Aditya Grover, and Stefano Ermon. Permutation invariant graph generation via score-based generative modeling. In International Conference on Artificial Intelligence and Statistics (AISTATS), 2020. 1, 2

[20] Carlos Oliver, Dexiong Chen, Vincent Mallet, Pericles Philippopoulos, and Karsten Borgwardt. Approximate network motif mining via graph learning, 2022. arXiv:2206.01008. 33 [21] Pedro Paredes and Pedro Ribeiro. Towards a faster networkcentric subgraph census. In 2013 IEEE/ACM International Conference on Advances in Social Networks Analysis and Mining (ASONAM), 2013. 2

[22] Pedro Paredes and Pedro Ribeiro. Rand-FaSE: Fast approximate subgraph census. Social Network Analysis and Mining, 5(1):17, 2015. 1, 2, 4, 6, 21

[23] Yiming Qin, Manuel Madeira, Dorina Thanou, and Pascal Frossard. DeFoG: Discrete flow matching for graph generation. In International Conference on Machine Learning (ICML), 2025. 1, 2, 4, 6, 17, 26

[24] Pedro Ribeiro and Fernando Silva. G-tries: An efficient data structure for discovering network motifs. In ACM Symposium on Applied Computing (SAC), 2010. 2

[25] Pedro Ribeiro and Fernando Silva. Efficient Subgraph Frequency Estimation with G-Tries. In Algorithms in Bioinformatics, pages 238–249, 2010. 1, 2

[26] Pedro Ribeiro, Pedro Paredes, Miguel E. P. Silva, David Aparicio, and Fernando Silva. A survey on subgraph counting: Concepts, algorithms, and applications to network motifs and graphlets. ACM Computing Surveys, 54(2):1–36, 2022. 1

[27] Tanay Kumar Saha and Mohammad Al Hasan. Finding network motifs using MCMC sampling. In Complex Networks VI, pages 13–24, 2015. 2

[28] Mohammad Salameh, Keith Mills, Negar Hassanpour, Fred Han, Shuting Zhang, Wei Lu, Shangling Jui, CHUNHUA ZHOU, Fengyu Sun, and Di Niu. AutoGO: Automated computation graph optimization for neural network evolution. In Advances in Neural Information Processing Systems (NeurIPS), 2023. 1

[29] Chence Shi, Shitong Luo, Minkai Xu, and Jian Tang. Learning gradient fields for molecular conformation generation. In International Conference on Machine Learning (ICML), 2021. 1, 2

[30] Martin Simonovsky and Nikos Komodakis. GraphVAE: Towards generation of small graphs using variational autoencoders. In International Conference on Artificial Neural Networks (ICANN), 2018. 1, 2, 6

[31] Antoine Siraudin, Fragkiskos D. Malliaros, and Christopher Morris. Cometh: A continuous-time discrete-state graph diffusion model. Transactions on Machine Learning Research, 2025. 2

[32] Pedro C. Vieira, Miguel E. P. Silva, and Pedro Manuel Pinto Ribeiro. Studying and improving graph neural network-based motif estimation, 2025. arXiv:2506.15709. 33

[33] Clement Vignac, Igor Krawczuk, Antoine Siraudin, Bohan Wang, Volkan Cevher, and Pascal Frossard. DiGress: Discrete denoising diffusion for graph generation. In International Conference on Learning Representations (ICLR), 2023. 1, 2, 3, 4, 6, 16, 26

[34] Xingchen Wan, Binxin Ru, Pedro M Esperança, and Zhenguo Li. On redundancy and diversity in cell-based neural architecture search. In International Conference on Learning Representations (ICLR), 2022. 1

[35] Jianxin Wang, Yuannan Huang, Fang-Xiang Wu, and Yi Pan. Symmetry compression method for discovering network motifs. IEEE/ACM Transactions on Computational Biology and Bioinformatics, 9(6):1776–1789, 2012. 2

[36] Sebastian Wernicke. Efficient Detection of Network Motifs. IEEE/ACM Transactions on Computational Biology and Bioinformatics, 3(4):347–359, 2006. 1, 2, 4, 6, 21

[37] Ruofan Wu, Zhen Zheng, Feng Zhang, Chuanjie Liu, Zaifeng Pan, Jidong Zhai, and Xiaoyong Du. PluS: Highly efficient and expandable ml compiler with pluggable graph schedules. In USENIX Annual Technical Conference (USENIX ATC), 2025. 1

[38] Zhe Xu, Ruizhong Qiu, Yuzhong Chen, Huiyuan Chen, Xiran Fan, Menghai Pan, Zhichen Zeng, Mahashweta Das, and Hanghang Tong. Discrete-state Continuous-time Diffusion for Graph Generation. In Advances in Neural Information Processing Systems (NeurIPS), 2024. 1, 2, 4, 26

[39] Zhengxin Yang, Wanling Gao, Luzhou Peng, Yunyou Huang, Fei Tang, and Jianfeng Zhan. Younger: The first dataset for artificial intelligence-generated neural network architecture. ArXiv, abs/2406.15132, 2024. 1, 6, 25

[40] Chris Ying, Aaron Klein, Esteban Real, Eric Christiansen, Kevin P. Murphy, and Frank Hutter. NAS-Bench-101: Towards reproducible neural architecture search. In International Conference on Machine Learning (ICML), 2019. 1, 6, 24

[41] Rex Ying, Tianyu Fu, Andrew Wang, Jiaxuan You, Yu Wang, and Jure Leskovec. Representation learning for frequent subgraph mining, 2024. arXiv:2402.14367. 1, 33

[42] Jiaxuan You, Rex Ying, Xiang Ren, William L. Hamilton, and Jure Leskovec. GraphRNN: Generating realistic graphs with deep auto-regressive models. In International Conference on Machine Learning (ICML), 2018. 2

[43] Zhaoning Yu and Hongyang Gao. MAGE: Model-level graph neural networks explanations via motif-based graph generation. In International Conference on Learning Representations (ICLR), 2025. 1

[44] Arber Zela, Julien Niklas Siems, Lucas Zimmer, Jovita Lukasik, Margret Keuper, and Frank Hutter. Surrogate NAS benchmarks: Going beyond the limited search spaces of tabular NAS benchmarks. In International Conference on Learning Representations (ICLR), 2022. 1, 25

[45] Shichang Zhang, Ziniu Hu, Arjun Subramonian, and Yizhou Sun. Motif-driven contrastive learning of graph representations. IEEE Transactions on Knowledge and Data Engineering, 36(8):4063–4075, 2024. 33

## Appendix Overview

Appendix provides additional details organized as follows:

1. Appendix A: Monte Carlo Estimation.

2. Appendix B: Details of the Beam Search.

3. Appendix C: Proofs of DisCo Estimator (DisCo-E).

4. Appendix D: DiGress Estimator (DiGress-E).

5. Appendix E: DeFoG Estimator (DeFoG-E).

6. Appendix F: Subgraph Sampling Methods.

7. Appendix G: Further Implementation Details.

8. Appendix H: Additional Experimental Results.

9. Appendix I: Similar but Distinct Work.

## A. Monte Carlo Estimation

By applying Jensen’s inequality [10], log $p _ { 0 } ( G _ { 0 } )$ is bounded as follows:

(16)

$$
\begin{aligned} { \operatorname { l o g } p _ { 0 } ( G _ { 0 } ) } & { { } \geq \mathbb { E } _ { \mathbf { G } _ { \Delta t } , \ldots , \mathbf { G } _ { T } } \left[ \operatorname { l o g } \left( p _ { T } ( \mathbf { G } _ { T } ) \prod _ { t \in \mathcal { T } } \frac { p _ { t - \Delta t | t } ( \mathbf { G } _ { t - \Delta t } | \mathbf { G } _ { t } ) } { p _ { t | t - \Delta t } ( \mathbf { G } _ { t } | \mathbf { G } _ { t - \Delta t } ) } \right) \right] } \\ { } & { { } = \mathbb { E } _ { \mathbf { G } _ { \Delta t } , \ldots , \mathbf { G } _ { T } } \left[ \operatorname { l o g } p _ { T } ( \mathbf { G } _ { T } ) + \sum _ { t \in \mathcal { T } } \left( \operatorname { l o g } p _ { t - \Delta t | t } ( \mathbf { G } _ { t - \Delta t } | \mathbf { G } _ { t } ) - \operatorname { l o g } p _ { t | t - \Delta t } ( \mathbf { G } _ { t } | \mathbf { G } _ { t - \Delta t } ) \right) \right] , } \\ \end{aligned}\tag{17}
$$

where $\mathcal { T } = \{ \Delta t , \dots , T \}$ . This work utilizes this lower bound to estimate log $p _ { 0 } ( G _ { 0 } )$ due to its superior numerical stability. Theoretically, the gap in this inequality vanishes when the reverse process perfectly recovers the forward trajectory—a core objective in diffusion model training. Thus, the lower bound serves as a principled proxy for the exact probability. Based on this derivation, the estimation of $p _ { 0 } ( G _ { 0 } )$ is performed by averaging log-probabilities across trials and exponentiating the final mean, as detailed in Alg. 2.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Monte Carlo Estimation
Input: Target subgraph $G _ { 0 } ,$ , forward and reverse rate matrices $\{ \mathbf { R } _ { t } , \hat { \mathbf { R } } _ { t } \}$ , trials M, time step $\Delta t ,$ max time $T ,$ prior noising
distribution $p _ { T }$
Output: Estimated probability $\hat { p } _ { 0 } ( G _ { 0 } )$
for $i = 1 \rightarrow M$ do
$t \leftarrow \Delta t$
$L _ { i } \gets 0$ {Initialize log-probability for current path}
while $t \leq T$ do
Sample $G _ { t } \sim p _ { t | t - \Delta t } ( \cdot | G _ { t - \Delta t } )$ {Forward transition via Eq. (6)}
$f \leftarrow p _ { t | t - \Delta t } ( G _ { t } | G _ { t - \Delta t } )$ {Forward probability via Eq. (6)}
$r \leftarrow \dot { p _ { t - \Delta t | t } } ( G _ { t - \Delta t } | G _ { t } )$ {Reverse probability via Eq. (8)}
$L _ { i } \leftarrow L _ { i } + \dot { ( \operatorname { l o g } r - \operatorname { l o g } f ) }$ {Accumulate log-ratio}
$t \leftarrow t + \Delta t$
end while
$L _ { i } \leftarrow L _ { i } + \operatorname { l o g } p _ { T } ( G _ { T } )$ {Path joint probability}
end for
return $\begin{array} { r } { \hat { p } _ { 0 } ( G _ { 0 } ) = \exp ( \frac { 1 } { M } \sum _ { i = 1 } ^ { M } L _ { i } ) } \end{array}$
</div>

## B. Details of the Beam Search

This section describes the node-incremental expansion strategy in GraDE, providing additional technical details to supplement Section 4.4. Alg. 3 provides the complete procedure.

The expansion process begins by using the pre-stored occurrences $\mathcal { I } _ { g }$ associated with each frequent pattern $g$ in $\mathcal { F } _ { k }$ . The algorithm performs a localized expansion by identifying nodes v that are adjacent to each specific instance $I _ { g }$ . By adding an adjacent node to each $I _ { g } ,$ the algorithm forms a set of $( k + 1 )$ -node candidate instances $\mathcal { R } _ { k + 1 }$ that naturally reside within $\mathcal { G } .$

To manage redundancy, the algorithm deduplicates these candidates by grouping isomorphic instances into unique structural patterns. Specifically, for each instance in $\mathcal { R } _ { k + 1 }$ , the algorithm maps it to a unique structural fingerprint via graph hashing. This hash-based approach allows the algorithm to construct a dictionary $\mathcal { C } _ { k + 1 }$ , where all isomorphic instances are aggregated under their corresponding hash key. This organization ensures that each unique subgraph pattern is evaluated by the graph diffusion estimator only once, while the associated occurrence lists are preserved to facilitate frequency verification and further expansion in the subsequent iteration.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 3 Expand One Node in Beam Search
Input: Graph set $\mathcal { G } ,$ frequent k-subgraph patterns $\mathcal { F } _ { k }$
Output: Candidate $( k + 1 )$ -subgraph patterns $\mathcal { C } _ { k + 1 }$
function ExpandOneNode(G, $\mathcal { F } _ { k } )$
$\mathcal { R } _ { k + 1 } \leftarrow \emptyset   /   /$ Set of raw candidate instances
for $g \in \mathcal { F } _ { k }$ do
$\mathcal { I } _ { g } \gets$ all occurrences of $g$ in $\mathcal { G } / /$ Pre-stored occurrences
for $I _ { g } \in \mathcal { I } _ { g }$ do
$\mathring { N ( I _ { g } ) } \overset { \circ } { \leftarrow } \{ v \in V ( \mathcal { G } ) \setminus I _ { g } \mid \exists u \in I _ { g } , ( u , v ) \in E ( \mathcal { G } ) \vee ( v , u ) \in E ( \mathcal { G } ) \}$
for $v \in N ( I _ { g } )$ do
$\mathcal { R } _ { k + 1 } \xleftarrow { \; \sim \; } \widehat { \mathcal { R } } _ { k + 1 } \cup \{ I _ { g } \cup \{ v \} \}$
end for
end for
end for
$\mathcal { C } _ { k + 1 } \leftarrow \left\{ \right\} / /$ Dictionary mapping {GraphHash: Instances}
for $I _ { g } ^ { \prime } \in \mathcal { R } _ { k + 1 }$ do
h ← GraphHash $( I _ { g } ^ { \prime } )$
$\mathcal { C } _ { k + 1 } [ h ] \xleftarrow { } \mathcal { C } _ { k + 1 } [ h ] \cup \{ I _ { g } ^ { \prime } \}$
end for
return $\mathcal { C } _ { k + 1 }$
end function
</div>

## C. Proofs of DisCo Estimator (DisCo-E)

## C.1. Forward Probability

As defined in $$\mathrm { E q . } ~ ( 5 ) ,$$ , the evolution of the forward transition probability $p _ { t | s } ( y | x )$ for $y , x \in \Omega$ is governed by the Kolmogorov forward equation:

$$
\frac { d } { d t } p _ { t | s } ( y | x ) = \sum _ { z \in \Omega } p _ { t | s } ( z | x ) \mathbf { R } _ { t } ( z , y ) .\tag{18}
$$

Let $\mathbf { P } _ { t | s } \in \mathbb { R } ^ { | \Omega | \times | \Omega | }$ be the forward transition probability matrix where $( \mathbf { P } _ { t | s } ) _ { x y } = p _ { t | s } ( y | x )$ . Eq. (18) is then expressed in matrix form as:

$$
\frac { d } { d t } \mathbf { P } _ { t | s } = \mathbf { P } _ { t | s } \mathbf { R } _ { t } ,\tag{19}
$$

subject to the initial condition $\mathbf { P } _ { s | s } = \mathbf { I } .$ The proposed solution $\begin{array} { r } { \mathbf { P } _ { t | s } = \exp \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) } \end{array}$ can be verified by substituting it into Eq. (19). Under the commutativity assumption $\mathbf { R } _ { t } \mathbf { R } _ { s } = \mathbf { R } _ { s } \mathbf { R } _ { t }$ , the integral commutes with its derivative such that $\textstyle \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) \mathbf { R } _ { t } = \mathbf { R } _ { t } \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right)$ . Expanding the matrix exponential as a power series yields:

$$
\mathbf { P } _ { t | s } = \sum _ { i = 0 } ^ { + \infty } \frac { 1 } { i ! } \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) ^ { i } .\tag{20}
$$

Substituting this expression into the left-hand side (LHS) of Eq. (19), the derivative is computed as:

$$
\mathrm { L H S } = \frac { d } { d t } \sum _ { i = 0 } ^ { + \infty } \frac { 1 } { i ! } \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) ^ { i }\tag{21}
$$

$$
= \sum _ { i = 1 } ^ { + \infty } \frac { 1 } { i ! } \cdot i \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) ^ { i - 1 } \frac { d } { d t } \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right)\tag{22}
$$

$$
= \sum _ { i = 1 } ^ { + \infty } \frac { 1 } { ( i - 1 ) ! } \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) ^ { i - 1 } \mathbf { R } _ { t } .\tag{23}
$$

$$
= \left( \sum _ { j = 0 } ^ { + \infty } \frac { 1 } { j ! } \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) ^ { j } \right) \mathbf { R } _ { t } .\tag{24}
$$

$$
\begin{aligned} &\mathbf{\Gamma} = \mathbf{P}_{t|s} \mathbf{R}_{t} \\&\mathbf{\Gamma} = \mathbf{R} \mathrm{HS}\\ \end{aligned}\tag{25}
$$

(26)

By taking the entry at row x and column y of the matrix $\mathbf { P } _ { t | s } ,$ the forward transition probability is obtained as:

$$
p _ { t | s } ( y | x ) = \left[ \operatorname { e x p } \left( \int _ { s } ^ { t } \mathbf { R } _ { u } d u \right) \right] _ { x y }\tag{27}
$$

This result coincides with the formulation in Eq. (6).

## C.2. Reverse Probability

The reverse transition rate matrix $\hat { \mathbf { R } } _ { t }$ is defined through the detailed balance condition with respect to the forward process:

$$
p _ { t } ( y ) \hat { \mathbf { R } } _ { t } ( y , x ) = p _ { t } ( x ) \mathbf { R } _ { t } ( x , y ) .\tag{28}
$$

For any two states $x , y \in \Omega$ , the entry at row x and column y of the reverse rate matrix is given by:

$$
\hat { \mathbf { R } } _ { t } ( y , x ) = \mathbf { R } _ { t } ( x , y ) \cfrac { p _ { t } ( x ) } { p _ { t } ( y ) } .\tag{29}
$$

The number of transitions occurring within a small time interval $\Delta t = t - s$ in a continuous-time Markov process follows a Poisson distribution. Let K be the random variable representing the number of transitions from state y during $\Delta t ,$ with the rate parameter $\lambda = - \Delta t \hat { \mathbf { R } } _ { t } ( y , y )$ . The probability of observing exactly k transitions is given by:

$$
P ( \mathbf { K } = k ) = { \frac { ( \lambda ) ^ { k } e ^ { - \lambda } } { k ! } } .\tag{30}
$$

For a sufficiently small step $\Delta t ,$ the probability of more than one transition occurring can be ignored, allowing for the approximation $P ( \mathbf { K } = 1 ) \approx 1 - P ( \mathbf { K } = 0 )$ . The reverse transition probability $p _ { s | t } ( x | y )$ is then derived based on whether a state transition occurs.

If no transition occurs $( x = y )$ , the probability is simply the zero-event case of the Poisson distribution:

$$
p _ { s | t } ( x | y ) = P ( \mathbf { K } = 0 ) = \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ( y , y ) \right) .\tag{31}
$$

If a transition occurs $( x \neq y ) ,$ , the probability is the product of the probability that a transition is initiated and the conditional probability of jumping to state x:

$$
p _ { s | t } ( x | y ) = ( 1 - P ( \mathbf { K } = 0 ) ) \cdot \frac { \hat { \mathbf { R } } _ { t } ( y , x ) } { \sum _ { z \neq y } \hat { \mathbf { R } } _ { t } ( y , z ) } .\tag{32}
$$

$$
= \left( 1 - \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ( y , y ) \right) \right) \frac { \hat { \mathbf { R } } _ { t } ( y , x ) } { - \hat { \mathbf { R } } _ { t } ( y , y ) }\tag{33}
$$

$$
= \left( \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ( y , y ) \right) - 1 \right) \cfrac { \hat { \mathbf { R } } _ { t } ( y , x ) } { \hat { \mathbf { R } } _ { t } ( y , y ) } .\tag{34}
$$

Combining the two cases above, the reverse transition probability can be summarized in a unified form:

$$
p _ { s | t } ( x | y ) = \left\{ \begin{aligned} { } & { { } \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ( y , y ) \right) } & { x = y } \\ { } & { { } \left( \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ( y , y ) \right) - 1 \right) \frac { \hat { \mathbf { R } } _ { t } ( y , x ) } { \hat { \mathbf { R } } _ { t } ( y , y ) } } & { x \neq y } \\ \end{aligned} \right. .\tag{35}
$$

This result coincides with the formulation in Eq. (8).

## C.3. Factorized Forward Probability

Under the factorization assumption, each node i and edge $( i , j )$ evolves independently according to its respective forward transition rate matrix. The forward rate matrices for a node and an edge are defined as $\mathbf { R } _ { t } ^ { X } = \beta ( t ) \mathbf { R } _ { x }$ and $\mathbf { R } _ { t } ^ { E } = \beta ( t ) \mathbf { R } _ { e } ,$ where $\Omega _ { x }   =   \{ 1 , 2 , \cdots , a \}$ and $\Omega _ { e }   =   \{ 1 , 2 , \cdots , b \}$ denote their state spaces. The evolution of the transition probabilities $p _ { t | s } ( x _ { t } ^ { i } | x _ { s } ^ { i } )$ and $p _ { t | s } ( e _ { t } ^ { i j } | e _ { s } ^ { i j } )$ is governed by the following component-wise Kolmogorov forward equations:

$$
\frac { d } { d t } p _ { t | s } ( x _ { t } ^ { i } | x _ { s } ^ { i } ) = \sum _ { x \in \Omega _ { x } } p _ { t | s } ( x | x _ { s } ^ { i } ) \beta ( t ) \mathbf { R } _ { x } ( x , x _ { t } ^ { i } ) ,\tag{36}
$$

$$
\frac { d } { d t } p _ { t | s } ( e _ { t } ^ { i j } | e _ { s } ^ { i j } ) = \sum _ { e \in \Omega _ { e } } p _ { t | s } ( e | e _ { s } ^ { i j } ) \beta ( t ) \mathbf { R } _ { e } ( e , e _ { t } ^ { i j } ) .\tag{37}
$$

Since these equations share the same mathematical structure as Eq. (18) in Appendix C.1, the analytical solutions can be obtained by following an identical derivation from Eq. (18) to Eq. (26). Applying the matrix exponential form to each component yields:

$$
p _ { t | s } ( x _ { t } ^ { i } | x _ { s } ^ { i } ) = \left( \operatorname { e x p } ( \int _ { s } ^ { t } \beta ( u ) \mathbf { R } _ { x } d u ) \right) _ { x _ { s } ^ { i } x _ { t } ^ { i } } ,\tag{38}
$$

$$
p _ { t | s } ( e _ { t } ^ { i j } | e _ { s } ^ { i j } ) = \left( \operatorname { e x p } ( \int _ { s } ^ { t } \beta ( u ) \mathbf { R } _ { e } d u ) \right) _ { e _ { s } ^ { i j } e _ { t } ^ { i j } } .\tag{39}
$$

Due to the independence of nodes and edges in the forward process, the joint transition probability $p _ { t | s } ( G _ { t } | G _ { s } )$ is the product of these individual transition probabilities. This completes the proof of Theorem 4.2.

Based on Eq. (38) and Eq. (39), the final expression of the forward transition probability is:

$$
p _ { t | s } ( G _ { t } | G _ { s } ) = \prod _ { i = 1 } ^ { k } \left( \operatorname { e x p } ( \int _ { s } ^ { t } \beta ( u ) \mathbf { R } _ { x } d u ) \right) _ { x _ { s } ^ { i } x _ { t } ^ { i } } \prod _ { i , j = 1 } ^ { k } \left( \operatorname { e x p } ( \int _ { s } ^ { t } \beta ( u ) \mathbf { R } _ { e } d u ) \right) _ { e _ { s } ^ { i j } e _ { t } ^ { i j } } .\tag{40}
$$

## C.4. Factorized Reverse Probability

Under the factorization assumption, the reverse transition rate matrix for each node i at time t, denoted as $\hat { \mathbf { R } } _ { t } ^ { i } ,$ is derived from the detailed balance condition:

$$
\hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , \tilde { x } _ { t } ^ { i } ) = \mathbf { R } _ { t } ^ { X } ( \tilde { x } _ { t } ^ { i } , x _ { t } ^ { i } ) \cfrac { p _ { t } ( \tilde { x } _ { t } ^ { i } ) } { p _ { t } ( x _ { t } ^ { i } ) } .\tag{41}
$$

By marginalizing over the initial states $x _ { 0 } ^ { i } \in \Omega _ { x } = \{ 1 , 2 , \cdots , a \}$ and applying Bayes’ rule, the ratio of marginal probabilities is expanded as follows:

$$
\cfrac { p _ { t } ( \tilde { x } _ { t } ^ { i } ) } { p _ { t } ( x _ { t } ^ { i } ) } = \cfrac { \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } p _ { t , 0 } ( \tilde { x } _ { t } ^ { i } , x _ { 0 } ^ { i } ) } { p _ { t } ( x _ { t } ^ { i } ) } .\tag{42}
$$

$$
= \frac { \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } p _ { t | 0 } ( \tilde { x } _ { t } ^ { i } | x _ { 0 } ^ { i } ) p _ { 0 } ( x _ { 0 } ^ { i } ) } { p _ { t } ( x _ { t } ^ { i } ) }\tag{43}
$$

$$
= \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } \frac { p _ { t | 0 } ( \tilde { x } _ { t } ^ { i } | x _ { 0 } ^ { i } ) p _ { 0 } ( x _ { 0 } ^ { i } ) p _ { 0 | t } ( x _ { 0 } ^ { i } | x _ { t } ^ { i } ) } { p _ { t } ( x _ { t } ^ { i } ) p _ { 0 | t } ( x _ { 0 } ^ { i } | x _ { t } ^ { i } ) }\tag{44}
$$

$$
= \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } \frac { p _ { t | 0 } ( \tilde { x } _ { t } ^ { i } | x _ { 0 } ^ { i } ) p _ { 0 } ( x _ { 0 } ^ { i } ) p _ { 0 | t } ( x _ { 0 } ^ { i } | x _ { t } ^ { i } ) } { p _ { 0 } ( x _ { 0 } ^ { i } ) p _ { t | 0 } ( x _ { t } ^ { i } | x _ { 0 } ^ { i } ) }\tag{45}
$$

$$
= \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } p _ { 0 | t } ( x _ { 0 } ^ { i } | x _ { t } ^ { i } ) \cfrac { p _ { t | 0 } ( \tilde { x } _ { t } ^ { i } | x _ { 0 } ^ { i } ) } { p _ { t | 0 } ( x _ { t } ^ { i } | x _ { 0 } ^ { i } ) } .\tag{46}
$$

In practice, since the state of a single node is conditioned on the entire graph structure, the term $p _ { 0 | t } ( x _ { 0 } ^ { i } | x _ { t } ^ { i } )$ is replaced by the posterior $p _ { 0 | t } ( x _ { 0 } ^ { i } | G _ { t } )$ , which is approximated by a neural network:

$$
\cfrac { p _ { t } ( \tilde { x } _ { t } ^ { i } ) } { p _ { t } ( x _ { t } ^ { i } ) } = \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } p _ { 0 | t } ( x _ { 0 } ^ { i } | G _ { t } ) \cfrac { p _ { t | 0 } ( \tilde { x } _ { t } ^ { i } | x _ { 0 } ^ { i } ) } { p _ { t | 0 } ( x _ { t } ^ { i } | x _ { 0 } ^ { i } ) } .\tag{47}
$$

Substituting the analytical solution of the forward transition probability from Theorem 4.2 into the rate matrix expression yields:

$$
\hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , \tilde { x } _ { t } ^ { i } ) = \beta ( t ) \mathbf { R } _ { x } ( \tilde { x } _ { t } ^ { i } , x _ { t } ^ { i } ) \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } p _ { 0 | t } ( x _ { 0 } ^ { i } | G _ { t } ) \frac { \left[ \operatorname { e x p } ( \int _ { 0 } ^ { t } \beta ( u ) \mathbf { R } _ { x } d u ) \right] _ { x _ { 0 } ^ { i } \tilde { x } _ { t } ^ { i } } } { \left[ \operatorname { e x p } ( \int _ { 0 } ^ { t } \beta ( u ) \mathbf { R } _ { x } d u ) \right] _ { x _ { 0 } ^ { i } x _ { t } ^ { i } } }\tag{48}
$$

By replacing the dummy variable $\tilde { x } _ { t } ^ { i }$ with the specific states $x _ { s } ^ { i }$ and $x _ { t } ^ { i }$ , the entries of the reverse rate matrix for nodes are obtained:

$$
\hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , x _ { s } ^ { i } ) = \beta ( t ) \mathbf { R } _ { x } ( x _ { s } ^ { i } , x _ { t } ^ { i } ) \sum _ { x _ { 0 } ^ { i } \in \Omega _ { x } } p _ { 0 | t } ( x _ { 0 } ^ { i } | G _ { t } ) \frac { \left[ \operatorname { e x p } ( \int _ { 0 } ^ { t } \beta ( u ) \mathbf { R } _ { x } d u ) \right] _ { x _ { 0 } ^ { i } x _ { s } ^ { i } } } { \left[ \operatorname { e x p } ( \int _ { 0 } ^ { t } \beta ( u ) \mathbf { R } _ { x } d u ) \right] _ { x _ { 0 } ^ { i } x _ { t } ^ { i } } }\tag{49}
$$

The same derivation applies to the edge transition rate matrix $\hat { \mathbf { R } } _ { t } ^ { i j }$ for any edge (i, j), where $\Omega _ { e } = \{ 1 , 2 , \cdots , b \}$

$$
\hat { \mathbf { R } } _ { t } ^ { i j } ( e _ { t } ^ { i j } , e _ { s } ^ { i j } ) = \beta ( t ) \mathbf { R } _ { e } ( e _ { s } ^ { i j } , e _ { t } ^ { i j } ) \sum _ { e _ { 0 } ^ { i j } \in \Omega _ { e } } p _ { 0 | t } ( e _ { 0 } ^ { i j } | G _ { t } ) \frac { \left[ \operatorname { e x p } ( \int _ { 0 } ^ { t } \beta ( u ) \mathbf { R } _ { e } d u ) \right] _ { e _ { 0 } ^ { i j } e _ { s } ^ { i j } } } { \left[ \operatorname { e x p } ( \int _ { 0 } ^ { t } \beta ( u ) \mathbf { R } _ { e } d u ) \right] _ { e _ { 0 } ^ { i j } e _ { t } ^ { i j } } } .\tag{50}
$$

Following the same logic as the derivation of reverse transition probability in Appendix C.2, the factorized reverse probabilities are expressed in a unified form:

$$
p _ { s | t } ( x _ { s } ^ { i } | G _ { t } ) =  \begin{cases} { \left( \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , x _ { t } ^ { i } ) \right) - 1 \right) \frac { \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , x _ { s } ^ { i } ) } { \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , x _ { t } ^ { i } ) } } & { x _ { s } ^ { i } \neq x _ { t } ^ { i } } \\ { \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ^ { i } ( x _ { t } ^ { i } , x _ { t } ^ { i } ) \right) } & { x _ { s } ^ { i } = x _ { t } ^ { i } } \\ \end{cases}  ,\tag{51}
$$

$$
p _ { s | t } ( e _ { s } ^ { i j } | G _ { t } ) =  \begin{cases} { \left( \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ^ { i j } ( e _ { t } ^ { i j } , e _ { t } ^ { i j } ) \right) - 1 \right) \displaystyle \frac { \hat { \mathbf { R } } _ { t } ^ { i j } ( e _ { t } ^ { i j } , e _ { s } ^ { i j } ) } { \hat { \mathbf { R } } _ { t } ^ { i j } ( e _ { t } ^ { i j } , e _ { t } ^ { i j } ) } } & { e _ { s } ^ { i j } \neq e _ { t } ^ { i j } } \\ { \operatorname { e x p } \left( \Delta t \hat { \mathbf { R } } _ { t } ^ { i j } ( e _ { t } ^ { i j } , e _ { t } ^ { i j } ) \right) } & { e _ { s } ^ { i j } = e _ { t } ^ { i j } } \\ \end{cases}  .\tag{52}
$$

These results coincide with the formulations in Theorem 4.3.

## D. DiGress Estimator (DiGress-E)

The estimator for $p _ { 0 } ( G _ { 0 } )$ in discrete-time diffusion models can be derived as a specific case of Eq. (3) with a constant step size $\Delta t = 1$ . This leads to the following formulation:

$$
p _ { 0 } ( G _ { 0 } ) = \mathbb { E } _ { \mathbf { G } _ { 1 } , \mathbf { G } _ { 2 } , \cdots , \mathbf { G } _ { T } \sim p _ { 1 , 2 , \cdots , T | 0 } } \left[ p _ { T } ( \mathbf { G } _ { T } ) \prod _ { t = 1 } ^ { T } \frac { p _ { t - 1 | t } ( \mathbf { G } _ { t - 1 } | \mathbf { G } _ { t } ) } { p _ { t | t - 1 } ( \mathbf { G } _ { t } | \mathbf { G } _ { t - 1 } ) } \right] .\tag{53}
$$

Similar to DisCo, DiGress [33] adopts a factorized transition kernel for the forward process. The transition probability from step $t - 1$ to t is decomposed into independent components for nodes and edges:

$$
p _ { t | t - 1 } ( G _ { t } | G _ { t - 1 } ) = \prod _ { i = 1 } ^ { k } p _ { t | t - 1 } ( x _ { t } ^ { i } | x _ { t - 1 } ^ { i } ) \prod _ { i , j = 1 } ^ { k } p _ { t | t - 1 } ( e _ { t } ^ { i j } | e _ { t - 1 } ^ { i j } ) .\tag{54}
$$

In DiGress, the noise is injected via Markov transition matrices. The node-wise and edge-wise one-step transition probabilities are given by:

$$
p _ { t | t - 1 } ( x _ { t } ^ { i } | x _ { t - 1 } ^ { i } ) = [ \mathbf { Q } _ { t } ^ { X } ] _ { x _ { t - 1 } ^ { i } x _ { t } ^ { i } } ,\tag{55}
$$

$$
p _ { t | t - 1 } ( e _ { t } ^ { i j } | e _ { t - 1 } ^ { i j } ) = [ \mathbf { Q } _ { t } ^ { E } ] _ { e _ { t - 1 } ^ { i j } e _ { t } ^ { i j } } .\tag{56}
$$

The transition matrices are structured to pull the distributions towards a prior distribution m (marginal distribution of the dataset):

$$
\mathbf { Q } _ { t } ^ { X } = \alpha _ { t } \mathbf { I } + ( 1 - \alpha _ { t } ) \mathbf { 1 } _ { a } ( \mathbf { m } ^ { X } ) ^ { \top } \quad \mathtt { a n d } \quad \mathbf { Q } _ { t } ^ { E } = \alpha _ { t } \mathbf { I } + ( 1 - \alpha _ { t } ) \mathbf { 1 } _ { b } ( \mathbf { m } ^ { E } ) ^ { \top } .\tag{57}
$$

In these expressions, $\mathbf { 1 } _ { a } \in \mathbb { R } ^ { a }$ and $\mathbf { 1 } _ { b } \in \mathbb { R } ^ { b }$ are all-ones column vectors, while $\mathbf { m } ^ { X } \in \mathbb { R } ^ { a }$ and $\mathbf { m } ^ { E } \in \mathbb { R } ^ { b }$ are the marginal distributions (column vectors) of node types and edge types in the training set, respectively.

Due to the property of Markov Chain, the multi-step transition probability $p _ { t | 0 }$ follows a similar form:

$$
p _ { t | 0 } ( G _ { t } | G _ { 0 } ) = \prod _ { i = 1 } ^ { k } p _ { t | 0 } ( x _ { t } ^ { i } | x _ { 0 } ^ { i } ) \prod _ { i , j = 1 } ^ { k } p _ { t | 0 } ( e _ { t } ^ { i j } | e _ { 0 } ^ { i j } ) ,\tag{58}
$$

where the cumulative transition matrices $\bar { \mathbf { Q } } _ { t } ^ { X } = \mathbf { Q } _ { 1 } ^ { X } \mathbf { Q } _ { 2 } ^ { X } \cdots \mathbf { Q } _ { t } ^ { X }$ and $\bar { \mathbf { Q } } _ { t } ^ { E } = \mathbf { Q } _ { 1 } ^ { E } \mathbf { Q } _ { 2 } ^ { E } \cdots \mathbf { Q } _ { t } ^ { E }$ are as follows:

$$
\bar { \mathbf { Q } } _ { t } ^ { X } = \bar { \alpha } _ { t } \mathbf { I } + ( 1 - \bar { \alpha } _ { t } ) \mathbf { 1 } _ { a } ( \mathbf { m } ^ { X } ) ^ { \top } \quad \mathtt { a n d } \quad \bar { \mathbf { Q } } _ { t } ^ { E } = \bar { \alpha } _ { t } \mathbf { I } + ( 1 - \bar { \alpha } _ { t } ) \mathbf { 1 } _ { b } ( \mathbf { m } ^ { E } ) ^ { \top } .\tag{59}
$$

The cumulative noise schedule follows a cosine schedule $\bar { \alpha } _ { t } = \operatorname { c o s } ( 0 . 5 \pi ( t / T + s ) / ( 1 + s ) ) ^ { 2 }$ . As $t \to T .$ the parameter $\bar { \alpha } _ { t }$ approaches zero, which implies that the cumulative transition matrices $\bar { \mathbf { Q } } _ { t } ^ { X }$ and $\bar { \mathbf { Q } } _ { t } ^ { E }$ converge to $\mathbf { 1 } _ { a } ( \mathbf { m } ^ { X } ) ^ { \top }$ and $\mathbf { 1 } _ { b } ( \mathbf { m } ^ { E } ) ^ { \top }$ respectively. Consequently, the transition probability $p _ { t | 0 }$ becomes independent of the initial state $G _ { 0 } ,$ leading to the stationary distribution:

$$
p _ { T } ( G _ { T } ) = \prod _ { i = 1 } ^ { k } ( \mathbf { m } ^ { X } ) _ { x _ { T } ^ { i } } \prod _ { i , j = 1 } ^ { k } ( \mathbf { m } ^ { E } ) _ { e _ { T } ^ { i j } } .\tag{60}
$$

To obtain the reverse transition $p _ { t - 1 | t } ( G _ { t - 1 } | G _ { t } )$ , the following Bayes’ expansion is utilized:

$$
p _ { t - 1 | t } ( G _ { t - 1 } | G _ { t } ) = \sum _ { G _ { 0 } } p _ { t - 1 , 0 | t } ( G _ { t - 1 } , G _ { 0 } | G _ { t } )\tag{61}
$$

$$
= \sum _ { G _ { 0 } } p _ { t - 1 | 0 , t } ( G _ { t - 1 } | G _ { 0 } , G _ { t } ) \cdot p _ { 0 | t } ( G _ { 0 } | G _ { t } )\tag{62}
$$

$$
= \sum _ { G _ { 0 } } \cfrac { p _ { t - 1 , t | 0 } ( G _ { t - 1 } , G _ { t } | G _ { 0 } ) } { p _ { t | 0 } ( G _ { t } | G _ { 0 } ) } \cdotp p _ { 0 | t } ( G _ { 0 } | G _ { t } )\tag{63}
$$

$$
= \sum _ { G _ { 0 } } \cfrac { p _ { t | t - 1 , 0 } ( G _ { t } | G _ { t - 1 } , G _ { 0 } ) p _ { t - 1 | 0 } ( G _ { t - 1 } | G _ { 0 } ) } { p _ { t | 0 } ( G _ { t } | G _ { 0 } ) } \cdotp p _ { 0 | t } ( G _ { 0 } | G _ { t } )\tag{64}
$$

$$
= \sum _ { G _ { 0 } } \cfrac { p _ { t | t - 1 } ( G _ { t } | G _ { t - 1 } ) p _ { t - 1 | 0 } ( G _ { t - 1 } | G _ { 0 } ) } { p _ { t | 0 } ( G _ { t } | G _ { 0 } ) } \cdotp p _ { 0 | t } ( G _ { 0 } | G _ { t } ) .\tag{65}
$$

The unknown posterior $p _ { 0 | t } ( G _ { 0 } | G _ { t } )$ is parameterized by a Graph Transformer $\phi _ { \theta } ( G _ { t } )$ , which predicts the clean graph $\hat { G } _ { 0 } =$ $\{ \hat { x } _ { 0 } ^ { i } , \hat { e } _ { 0 } ^ { i j } \} _ { i , j = 1 } ^ { k }$ , where the components are given by the corresponding outputs of the neural network: $\begin{array} { r } { \hat { x } _ { 0 } ^ { i } = \phi _ { \theta } ( G _ { t } ) _ { i } ^ { X } \in \mathbb { R } ^ { d } } \end{array}$ and $\hat { e } _ { 0 } ^ { i j } = \phi _ { \theta } ( G _ { t } ) _ { i j } ^ { E } \in \mathbb { R } ^ { b }$ . Each component represents a categorical distribution (probability vector) over the possible node or edge types. The model is optimized using the cross-entropy loss between the true $G _ { 0 }$ and the predicted $\hat { G } _ { 0 }$ :

$$
\mathcal { L } = \mathbb { E } _ { t \sim \mathcal { U } ( 1 , T ) , \mathbf { G } _ { 0 } \sim p _ { 0 } , \mathbf { G } _ { t } \sim p _ { t | 0 } } \left[ \sum _ { i = 1 } ^ { k } \operatorname { C E } ( x _ { 0 } ^ { i } , \hat { x } _ { 0 } ^ { i } ) + \lambda \sum _ { i , j = 1 } ^ { k } \operatorname { C E } ( e _ { 0 } ^ { i j } , \hat { e } _ { 0 } ^ { i j } ) \right] .\tag{66}
$$

Once the model is trained, the estimated posterior probability for each node and each edge can be extracted from the corresponding entries of the predicted vectors:

$$
p _ { 0 | t } ^ { \theta } ( x _ { 0 } ^ { i } | G _ { t } ) = [ \phi _ { \theta } ( G _ { t } ) _ { i } ^ { X } ] _ { x _ { 0 } ^ { i } } \quad \mathtt { a n d } \quad p _ { 0 | t } ^ { \theta } ( e _ { 0 } ^ { i j } | G _ { t } ) = [ \phi _ { \theta } ( G _ { t } ) _ { i } ^ { E } ] _ { e _ { 0 } ^ { i j } } .\tag{67}
$$

Consequently, the joint posterior $p _ { 0 | t } ^ { \theta } ( G _ { 0 } | G _ { t } )$ used in the reverse step is obtained through the product of individual probabilities:

$$
p _ { 0 | t } ( G _ { 0 } | G _ { t } ) ^ { \theta } = \prod _ { i = 1 } ^ { k } p _ { 0 | t } ^ { \theta } ( x _ { 0 } ^ { i } | G _ { t } ) \prod _ { i , j = 1 } ^ { k } p _ { 0 | t } ^ { \theta } ( e _ { 0 } ^ { i j } | G _ { t } ) .\tag{68}
$$

By substituting $p _ { 0 | t } ^ { \theta } ( G _ { 0 } | G _ { t } )$ back into the Bayes’ expansion, the reverse transition $p _ { t - 1 | t } ( G _ { t - 1 } | G _ { t } )$ becomes computable, completing the DiGress estimator.

## E. DeFoG Estimator (DeFoG-E)

Unlike standard diffusion models, DeFoG is built upon the discrete flow matching framework [3, 23]. In this context, $p _ { 0 } ( G _ { 0 } )$ represents the prior (noise) distribution, and $p _ { 1 } ( G _ { 1 } )$ represents the data distribution. Notably, the direction of time is defined such that $t   =   0$ denotes pure noise and $t   =   1$ denotes data. Consequently, the forward (nosing) process corresponds to decreasing time $t \left( 1 \rightarrow 0 \right)$ , while the reverse (denoising) process corresponds to increasing time $t \left( 0 \rightarrow 1 \right)$ . The objective in this section is to estimate the data density $p _ { 1 }$ using a reverse-time trajectory:

$$
p _ { 1 } ( G _ { 1 } ) = \mathbb { E } _ { \mathbf { G } _ { 1 - \Delta t } , \mathbf { G } _ { 1 - 2 \Delta t } , \ldots , \mathbf { G } _ { 0 } \sim p _ { 1 - \Delta t , 1 - 2 \Delta t , \ldots , 0 | 1 } } \left[ p _ { 0 } ( \mathbf { G } _ { 0 } ) \prod _ { t \in \mathcal { T } } \frac { p _ { t + \Delta t | t } ( \mathbf { G } _ { t + \Delta t } | \mathbf { G } _ { t } ) } { p _ { t | t + \Delta t } ( \mathbf { G } _ { t } | \mathbf { G } _ { t + \Delta t } ) } \right] ,\tag{69}
$$

where $\mathcal { T } = \{ 1 - \Delta t , 1 - 2 \Delta t , \cdots , \Delta t , 0 \}$ . In this formulation, $p _ { t | t + \Delta t }$ denotes the forward transition probability (noising) and $p _ { t + \Delta t | t }$ denotes the reverse transition probability (denoising).

## E.1. Forward Trajectory and Transition Probabilities

The noising trajectory in DeFoG is constructed by defining a probability path that linearly interpolates between the prior distribution $p _ { 0 }$ and the data distribution $p _ { 1 }$ . For any $t \in [ 0 , 1 ]$ , the marginal distribution $p _ { t }$ is defined as:

$$
p _ { t } ( z _ { t } ) = t p _ { 1 } ( z _ { t } ) + ( 1 - t ) p _ { 0 } ( z _ { t } ) .\tag{70}
$$

To achieve this marginal distribution, the transition probability from the data $z _ { 1 }$ to an intermediate state $z _ { t }$ is defined as:

$$
p _ { t | 1 } ( z _ { t } | z _ { 1 } ) = t \delta ( z _ { t } , z _ { 1 } ) + ( 1 - t ) p _ { 0 } ( z _ { t } ) .\tag{71}
$$

To implement the estimator in Eq. (69), the forward transition probability $p _ { t | s }$ for any $t < s$ must be determined. A general form for the transition probability $p _ { t | s , 1 }$ is assumed as follows:

$$
p _ { t | s , 1 } ( z _ { t } | z _ { s } , z _ { 1 } ) = \alpha ( t , s ) \delta ( z _ { t } , z _ { s } ) + \beta ( t , s ) p _ { 0 } ( z _ { t } ) .\tag{72}
$$

According to the law of total probability formula, the following identity must be satisfied:

$$
\sum _ { z _ { s } } p _ { t | s , 1 } ( z _ { t } | z _ { s } , z _ { 1 } ) p _ { s | 1 } ( z _ { s } | z _ { 1 } ) = p _ { t | 1 } ( z _ { t } | z _ { 1 } ) .\tag{73}
$$

Substituting the assumed form of $p _ { t | s , 1 }$ and the known expression of $p _ { s | 1 }$ into the left-hand side (LHS) of the identity yields:

$$
\operatorname { L H S } = \left[ \alpha ( t , s ) \delta ( z _ { t } , z _ { s } ) + \beta ( t , s ) p _ { 0 } ( z _ { t } ) \right] \left[ s \delta ( z _ { s } , z _ { 1 } ) + ( 1 - s ) p _ { 0 } ( z _ { s } ) \right]\tag{74}
$$

$$
= \sum _ { z _ { s } } \alpha ( t , s ) s \delta ( z _ { t } , z _ { s } ) \delta ( z _ { s } , z _ { 1 } )\tag{75}
$$

$$
+ \sum _ { z _ { s } } \alpha ( t , s ) ( 1 - s ) \delta ( z _ { t } , z _ { s } ) p _ { 0 } ( z _ { s } )\tag{76}
$$

$$
+ \sum _ { z _ { s } } \beta ( t , s ) s p _ { 0 } ( z _ { t } ) \delta ( z _ { s } , z _ { 1 } )\tag{77}
$$

$$
+ \sum _ { z _ { s } } \beta ( t , s ) ( 1 - s ) p _ { 0 } ( z _ { t } ) p _ { 0 } ( z _ { s } )\tag{78}
$$

$$
= \alpha ( t , s ) s \delta ( z _ { t } , z _ { 1 } ) + [ \alpha ( t , s ) ( 1 - s ) + \beta ( t , s ) ] p _ { 0 } ( z _ { t } ) .\tag{79}
$$

Comparing the coefficients of $\delta ( z _ { t } , z _ { 1 } )$ and $p _ { 0 } ( z _ { t } )$ with the right-hand side (RHS), $t \delta ( z _ { t } , z _ { 1 } ) + ( 1 - t ) p _ { 0 } ( z _ { t } )$ , results in the following system of equations:

$$
\begin{cases}\alpha(t, s) \cdot s = t \\\alpha(t, s)(1 - s) + \beta(t, s) = 1 - t\end{cases}.\tag{80}
$$

Solving this system gives $\alpha ( t , s ) = { \frac { t } { s } }   { \mathrm { a n d } }   \beta ( t , s ) = 1 - { \frac { t } { s } } .$ The resulting expression for $p _ { t | s , 1 }$ is thus:

$$
p _ { t | s , 1 } ( z _ { t } | z _ { s } , z _ { 1 } ) = \cfrac { t } { s } \delta ( z _ { t } , z _ { s } ) + ( 1 - \cfrac { t } { s } ) p _ { 0 } ( z _ { t } ) .\tag{81}
$$

Since this expression is independent of $z _ { 1 }$ , the transition probability $p _ { t | s }$ is equivalent to $p _ { t | s , 1 } ;$

$$
p _ { t | s } ( z _ { t } | z _ { s } ) = \sum _ { z _ { 1 } } p _ { t | s , 1 } ( z _ { t } | z _ { s } , z _ { 1 } ) p _ { 1 | s } ( z _ { 1 } | z _ { s } )\tag{82}
$$

$$
= \sum _ { z _ { 1 } } [ \mathop { \overline { { { } _ { { S } } ^ { t } } } } _ { \mathcal { S } } \delta ( z _ { t } , z _ { s } ) + ( 1 - \mathop { \overline { { { } _ { { S } } ^ { t } } } } _ { \mathcal { S } } ) p _ { 0 } ( z _ { t } ) ] p _ { 1 | s } ( z _ { 1 } | z _ { s } )\tag{83}
$$

$$
= [ \cfrac { t } { s } \delta ( z _ { t } , z _ { s } ) + ( 1 - \cfrac { t } { s } ) p _ { 0 } ( z _ { t } ) ] \cdot \sum _ { z _ { 1 } } p _ { 1 | s } ( z _ { 1 } | z _ { s } )\tag{84}
$$

$$
= \cfrac { t } { s } \delta ( z _ { t } , z _ { s } ) + ( 1 - \cfrac { t } { s } ) p _ { 0 } ( z _ { t } ) .\tag{85}
$$

This confirms the Markovian property of the noising process. For nodes and edges, the transition probabilities within the noising trajectory are given by:

$$
p _ { t | t + \Delta t } ( x _ { t } ^ { i } | x _ { t + \Delta t } ^ { i } ) = \cfrac { t } { t + \Delta t } \delta ( x _ { t + \Delta t } ^ { i } , x _ { t } ^ { i } ) + ( 1 - \cfrac { t } { t + \Delta t } ) p _ { 0 } ( x _ { t } ^ { i } ) ,\tag{86}
$$

$$
p _ { t | t + \Delta t } ( e _ { t } ^ { i j } | e _ { t + \Delta t } ^ { i j } ) = \cfrac { t } { t + \Delta t } \delta ( e _ { t + \Delta t } ^ { i j } , e _ { t } ^ { i j } ) + ( 1 - \cfrac { t } { t + \Delta t } ) p _ { 0 } ( e _ { t } ^ { i j } ) .\tag{87}
$$

The joint transition probability $p _ { t | t + \Delta t } ( G _ { t } | G _ { t + \Delta t } )$ is then reconstructed as the product of these individual component-wise probabilities:

$$
p _ { t | t + \Delta t } ( G _ { t } | G _ { t + \Delta t } ) = \prod _ { i } ^ { k } p _ { t | t + \Delta t } ( x _ { t } ^ { i } | x _ { t + \Delta t } ^ { i } ) \prod _ { i , j = 1 } ^ { k } p _ { t | t + \Delta t } ( e _ { t } ^ { i j } | e _ { t + \Delta t } ^ { i j } ) .\tag{88}
$$

## E.2. Reverse Process and Rate Matrix Construction

The reverse process $p _ { t + \Delta t | t } ( G _ { t + \Delta t } | G _ { t } )$ is assumed to be factorized across nodes and edges, implying that each component evolves according to its own transition rate:

$$
p _ { t + \Delta t | t } ( G _ { t + \Delta t } | G _ { t } ) = \prod _ { i = 1 } ^ { k } p _ { t + \Delta t } ( x _ { t + \Delta t } ^ { i } | G _ { t } ) \prod _ { i , j = 1 } ^ { k } p _ { t + \Delta t | t } ( e _ { t + \Delta t } ^ { i j } | G _ { t } ) .\tag{89}
$$

For a sufficiently small time step $\Delta t ,$ the transition probabilities can be approximated using the transition rates:

$$
p _ { t + \Delta t | t } ( z _ { t + \Delta t } | G _ { t } ) = \delta ( z _ { t } , z _ { t + \Delta t } ) + \mathbf { R } _ { t } ( z _ { t } , z _ { t + \Delta t } ) \Delta t ,\tag{90}
$$

where $\mathbf { R } _ { t }$ denotes the time-dependent rate matrix. In the discrete flow matching framework, the rate matrix $\mathbf { R } _ { t }$ is defined as the expectation of a conditional rate matrix $\mathbf { R } _ { t | 1 }$ over the predicted data posterior $p _ { 1 | t } ( z _ { 1 } | G _ { t } )$

$$
\begin{aligned} { \mathbf { R } _ { t } ( z _ { t } , z _ { t + \Delta t } ) } & { { } = \mathbb { E } _ { p _ { 1 | t } ( z _ { 1 } | G _ { t } ) } \left[ \mathbf { R } _ { t | 1 } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) \right] } \\ { } & { { } = \sum _ { z _ { 1 } } p _ { 1 | t } ( z _ { 1 } | G _ { t } ) \mathbf { R } _ { t | 1 } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) . } \\ \end{aligned}\tag{91}
$$

(92)

The conditional rate matrix $\mathbf { R } _ { t | 1 }$ must satisfy the Kolmogorov forward equation:

$$
\partial _ { t } p _ { t | 1 } = p _ { t | 1 } \mathbf { R } _ { t | 1 } .\tag{93}
$$

To achieve this, DeFoG constructs $\mathbf { R } _ { t | 1 }$ by combining a particular solution $\mathbf { R } _ { t | 1 } ^ { * }$ with two additional terms, $\mathbf { R } _ { t | 1 } ^ { \eta }$ and $\mathbf { R } _ { t | 1 } ^ { \omega }$ both of which satisfy the detailed balance (DB) condition:

$$
p _ { t | 1 } ( z _ { t } | z _ { 1 } ) \mathbf { R } _ { t | 1 } ^ { \mathsf { D B } } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) = p _ { t | 1 } ( z _ { t + \Delta t } | z _ { 1 } ) \mathbf { R } _ { t | 1 } ^ { \mathsf { D B } } ( z _ { t + \Delta t } , z _ { t } | z _ { 1 } ) .\tag{94}
$$

Specifically, $\mathbf { R } _ { t | 1 } ^ { * }$ <sup>is</sup> defined to capture the primary probability flow:

$$
\mathbf { R } _ { t | 1 } ^ { * } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) = \cfrac { \mathrm { R e L U } [ \partial _ { t } p _ { t | 1 } ( z _ { t + \Delta t } | z _ { 1 } ) - \partial _ { t } p _ { t | 1 } ( z _ { t } | z _ { 1 } ) ] } { Z _ { t } ^ { > 0 } p _ { t | 1 } ( z _ { t } | z _ { 1 } ) } ,\tag{95}
$$

where $Z _ { t } ^ { > 0 } = | \{ z _ { t } : p _ { t | 1 } ( z _ { t } | z _ { 1 } ) > 0 \} | , \delta ( \cdot , \cdot )$ is the Kronecker delta function. Then, the terms $\mathbf { R } _ { t | 1 } ^ { \eta }$ and $\mathbf { R } _ { t | 1 } ^ { \omega }$ <sup>are</sup> formulated as specific instances of $\mathbf { R } _ { t | 1 } ^ { \mathrm { D B } }$ to ensure stability and exploration:

$$
\mathbf { R } _ { t | 1 } ^ { \eta } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) = \eta \cdot p _ { t | 1 } ( z _ { t + \Delta t } | z _ { 1 } ) ,\tag{96}
$$

$$
\mathbf { R } _ { t | 1 } ^ { \omega } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) = \omega \cdot \cfrac { \delta ( z _ { t + \Delta t } , z _ { 1 } ) } { Z _ { t } ^ { > 0 } p _ { t | 1 } ( z _ { t } | z _ { 1 } ) } .\tag{97}
$$

The total conditional rate matrix is thus the sum of these three components:

$$
\mathbf { R } _ { t | 1 } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) = \mathbf { R } _ { t | 1 } ^ { * } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) + \mathbf { R } _ { t | 1 } ^ { \eta } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) + \mathbf { R } _ { t | 1 } ^ { \omega } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) .\tag{98}
$$

By substituting the probability path derivative $\partial _ { t } p _ { t | 1 } ( z _ { t } | z _ { 1 } ) \: = \: \delta ( z _ { t } , z _ { 1 } ) \: - \: p _ { 0 } ( z )$ and the conditional path $p _ { t | 1 } ( z | z _ { 1 } ) \: = \:$ $t \delta ( z _ { t } , z _ { 1 } ) + ( 1 - t ) p _ { 0 } ( z _ { t } )$ into the sum, the explicit form is obtained:

$$
\mathbf { R } _ { t | 1 } ( z _ { t } , z _ { t + \Delta t } | z _ { 1 } ) = \cfrac { \mathtt { R e L U } [ \partial _ { t } p _ { t | 1 } ( z _ { t + \Delta t } | z _ { 1 } ) - \partial _ { t } p _ { t | 1 } ( z _ { t } | z _ { 1 } ) ] } { Z _ { t } ^ { > 0 } p _ { t | 1 } ( z _ { t } | z _ { 1 } ) } + \eta p _ { t | 1 } ( z _ { t + \Delta t } | z _ { 1 } ) + \omega \cfrac { \delta ( z _ { t + \Delta t } , z _ { 1 } ) } { Z _ { t } ^ { > 0 } p _ { t | 1 } ( z _ { t } | z _ { 1 } ) }\tag{99}
$$

$$
= \frac { \operatorname { \mathsf { R e L U } } [ \delta ( z _ { t + \Delta t } , z _ { 1 } ) - \delta ( z _ { t } , z _ { 1 } ) - p _ { 0 } ( z _ { t + \Delta t } ) + p _ { 0 } ( z _ { t } ) ] + \omega \delta ( z _ { t + \Delta t } , z _ { 1 } ) } { }
$$

$$
Z _ { t } ^ { > 0 } [ t \delta ( z _ { t } , z _ { 1 } ) + ( 1 - t ) p _ { 0 } ( z _ { t } ) ]\tag{100}
$$

$$
{ } + \eta \cdot [ t \delta ( z _ { t + \Delta } , z _ { 1 } ) + ( 1 - t ) p _ { 0 } ( z _ { t + \Delta t } ) ] ,\tag{101}
$$

where $p _ { 0 }$ represents the prior distribution (taken as the marginal distribution of the dataset in DeFoG). The terms η and ω are two adjustable hyperparameters.

By applying the definition of the expected rate matrix $\mathbf { R } _ { t } ~ ( \mathrm { E q . ~ ( 9 1 ) } )$ and the specific form of $\mathbf { R } _ { t | 1 }$ (Eq. (99)) to each component of the graph, the final transition rates for nodes $x ^ { i }$ and edges $e ^ { i j }$ are expressed as:

$$
\mathbf { R } _ { t } ^ { i } ( x _ { t } ^ { i } , x _ { t + \Delta t } ^ { i } ) = \sum _ { x _ { 1 } ^ { i } } p _ { 1 | t } ( x _ { 1 } ^ { i } | G _ { t } ) \left[ \mathbf { R } _ { t | 1 } ^ { i } ( x _ { t } ^ { i } , x _ { t + \Delta t } ^ { i } | x _ { 1 } ^ { i } ) \right] ,\tag{102}
$$

$$
\mathbf { R } _ { t } ^ { i j } ( e _ { t } ^ { i j } , e _ { t + \Delta t } ^ { i j } ) = \sum _ { e _ { 1 } ^ { i j } } p _ { 1 | t } ( e _ { 1 } ^ { i } | G _ { t } ) \left[ \mathbf { R } _ { t | 1 } ^ { i j } ( e _ { t } ^ { i j } , e _ { t + \Delta t } ^ { i j } | e _ { 1 } ^ { i j } ) \right] ,\tag{103}
$$

$$
\mathbf { R } _ { t | 1 } ^ { i } ( x _ { t } ^ { i } , x _ { t + \Delta t } ^ { i } | x _ { 1 } ^ { i } ) = \cfrac { \mathsf { R e L U } [ \partial _ { t } p _ { t | 1 } ( x _ { t + \Delta t } ^ { i } | x _ { 1 } ^ { i } ) - \partial _ { t } p _ { t | 1 } ( x _ { t } ^ { i } | x _ { 1 } ^ { i } ) ] } { Z _ { t } ^ { > 0 } p _ { t | 1 } ( x _ { t } ^ { i } | x _ { 1 } ^ { i } ) } + \eta p _ { t | 1 } ( x _ { t + \Delta t } ^ { i } | x _ { 1 } ^ { i } ) + \omega \cfrac { \delta ( x _ { t + \Delta t } ^ { i } , x _ { 1 } ^ { i } ) } { Z _ { t } ^ { > 0 } p _ { t | 1 } ( x _ { t } ^ { i } | x _ { 1 } ^ { i } ) }\tag{104}
$$

$$
= \frac { \mathsf { R e L U } [ \delta ( x _ { t + \Delta t } ^ { i } , x _ { 1 } ^ { i } ) - \delta ( x _ { t } ^ { i } , x _ { 1 } ^ { i } ) - p _ { 0 } ( x _ { t + \Delta t } ^ { i } ) + p _ { 0 } ( x _ { t } ^ { i } ) ] + \omega \delta ( x _ { t + \Delta t } ^ { i } , x _ { 1 } ^ { i } ) } { Z _ { t } ^ { > 0 } [ t \delta ( x _ { t } ^ { i } , x _ { 1 } ^ { i } ) + ( 1 - t ) p _ { 0 } ( x _ { t } ^ { i } ) ] }\tag{105}
$$

$$
+ \: \eta \cdot [ t \delta ( x _ { t + \Delta } ^ { i } , x _ { 1 } ^ { i } ) + ( 1 - t ) p _ { 0 } ( x _ { t + \Delta t } ^ { i } ) ] ,\tag{106}
$$

$$
\mathbf { R } _ { t | 1 } ^ { i j } ( e _ { t } ^ { i j } , e _ { t + \Delta t } ^ { i j } | e _ { 1 } ^ { i j } ) = \frac { \mathsf { R e L U } [ \partial _ { t } p _ { t | 1 } ( e _ { t + \Delta t } ^ { i j } | e _ { 1 } ^ { i j } ) - \partial _ { t } p _ { t | 1 } ( e _ { t } ^ { i j } | e _ { 1 } ^ { i j } ) ] } { Z _ { t } ^ { i 0 } p _ { t | 1 } ( e _ { t } ^ { i j } | e _ { 1 } ^ { i j } ) } + \eta p _ { t | 1 } ( e _ { t + \Delta t } ^ { i j } | e _ { 1 } ^ { i j } ) + \omega \frac { \delta ( e _ { t + \Delta t } ^ { i j } , e _ { 1 } ^ { i j } ) } { Z _ { t } ^ { i 0 } p _ { t | 1 } ( e _ { t } ^ { i j } | e _ { 1 } ^ { i j } ) }\tag{107}
$$

$$
\boxed { \mathtt { R e L U } [ \delta ( e _ { t + \Delta t } ^ { i j } , e _ { 1 } ^ { i j } ) - \delta ( e _ { t } ^ { i j } , e _ { 1 } ^ { i j } ) - p _ { 0 } ( e _ { t + \Delta t } ^ { i j } ) + p _ { 0 } ( e _ { t } ^ { i j } ) ] + \omega \delta ( e _ { t + \Delta t } ^ { i j } , e _ { 1 } ^ { i j } ) }
$$

$$
Z _ { t } ^ { > 0 } [ t \delta ( e _ { t } ^ { i j } , e _ { 1 } ^ { i j } ) + ( 1 - t ) p _ { 0 } ( e _ { t } ^ { i j } ) ]\tag{108}
$$

$$
+ \: \eta \cdot [ t \delta ( e _ { t + \Delta } ^ { i j } , e _ { 1 } ^ { i j } ) + ( 1 - t ) p _ { 0 } ( e _ { t + \Delta t } ^ { i j } ) ] .\tag{109}
$$

While the above expressions provide the exact form of the transition rates, they remain dependent on the unknown data posterior $p _ { 1 | t } ( G _ { 1 } | G _ { t } )$ . In practice, this posterior cannot be computed analytically for complex graph distributions. To address this, DeFoG employs a Graph Transformer $\phi _ { \theta } ( G _ { t } )$ to approximate the categorical distributions of the clean graph. The network is trained to predict the probabilities for each node and edge, denoted as $\hat { x } _ { 1 } ^ { i } = \phi _ { \theta } ( G _ { t } ) _ { i } ^ { X }$ and $\hat { e } _ { 1 } ^ { i j } = \phi _ { \theta } ( G _ { t } ) _ { i j } ^ { E }$ , respectively. The optimization is guided by a cross-entropy loss:

$$
\mathcal { L } _ { \operatorname { D e F o G } } = \mathbb { E } _ { t \sim \mathcal { U } ( 0 , 1 ) , \mathbf { G } _ { 1 } \sim p _ { 1 } , \mathbf { G } _ { t } \sim p _ { t | 1 } } \left[ \sum _ { i = 1 } ^ { k } \operatorname { C E } ( x _ { 1 } ^ { i } , \hat { x } _ { 1 } ^ { i } ) + \lambda \sum _ { i , j = 1 } ^ { k } \operatorname { C E } ( e _ { 1 } ^ { i j } , \hat { e } _ { 1 } ^ { i j } ) \right] .\tag{110}
$$

The sampling process $\mathbf { G } _ { t } \sim p _ { t | 1 }$ in the loss function is governed by the factorized probability path. Specifically, $p _ { t | 1 } ( G _ { t } | G _ { 1 } )$ defines how a clean graph is progressively diffused into the prior distribution, and is expressed as the product of independent component-wise transitions:

$$
p _ { t | 1 } ( G _ { t } | G _ { 1 } ) = \prod _ { i } ^ { k } p _ { t | 1 } ( x _ { t } ^ { i } | x _ { 1 } ^ { i } ) \prod _ { i , j = 1 } ^ { k } p _ { t | 1 } ( e _ { t } ^ { i j } | e _ { 1 } ^ { i j } ) .\tag{111}
$$

The component-wise probability paths are defined as:

$$
p _ { t | 1 } ( x _ { t } ^ { i } | x _ { 1 } ^ { i } ) = t \delta ( x _ { t } ^ { i } , x _ { 1 } ^ { i } ) + ( 1 - t ) p _ { 0 } ( x _ { t } ^ { i } ) ,\tag{112}
$$

$$
p _ { t | 1 } ( e _ { t } ^ { i j } | e _ { 1 } ^ { i j } ) = t \delta ( e _ { t } ^ { i j } , e _ { 1 } ^ { i j } ) + ( 1 - t ) p _ { 0 } ( e _ { t } ^ { i j } ) .\tag{113}
$$

Once the model $\phi _ { \theta }$ is trained, the posterior distributions $p _ { 1 | t } ( x _ { 1 } ^ { i } | G _ { t } )$ and $p _ { 1 | t } ( e _ { 1 } ^ { i j } | G _ { t } )$ are replaced by the network’s predicted probabilities $p _ { 1 | t } ^ { \theta } ( x _ { 1 } ^ { i } | G _ { t } )$ and $p _ { 1 | t } ^ { \theta } ( e _ { 1 } ^ { i j } | G _ { t } )$ , respectively. Consequently, the expected rate matrices $\mathbf { R } _ { t } ^ { i }$ in Eq. (102) and $\mathbf { R } _ { t } ^ { i j }$ in Eq. (103) can be computed using the explicit forms derived above. These rates in turn determine the transition probabilities $p _ { t + \Delta t | t } ( x _ { t + \Delta t } ^ { i } | G _ { t } )$ and $p _ { t + \Delta t | t } ( e _ { t + \Delta t } ^ { i j } | G _ { t } )$ in Eq. (89), thereby completing the estimation of $p _ { G } ( G _ { 1 } )$ in Eq. (69).

## F. Subgraph Sampling Methods

## F.1. Acceptance-Rejection Sampling (ARS)

The Acceptance-Rejection Sampling (ARS) is the most straightforward method for subgraph sampling from a graph set G. As shown in Alg. 4, this algorithm first samples a graph $G ^ { ( i ) }$ from G with probability proportional to its edge count. Then, k nodes are selected uniformly at random from $G ^ { ( i ) }$ to form an induced subgraph. If the induced subgraph is connected, it is accepted; otherwise, it is rejected.

While theoretically unbiased, ARS suffers from extreme inefficiency due to its high rejection rate. As k increases, the probability of forming a connected subgraph decreases rapidly, making the algorithm computationally impractical for large subgraph sizes.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 4 Acceptance-Rejection Sampling (ARS)
Input: Raw graph set $\mathcal { G } = \{ G ^ { ( 1 ) } , G ^ { ( 2 ) } , \cdots , G ^ { ( | \mathcal { G } | ) } \}$ , subgraph size k, target count tc.
Output: Subgraph dataset $\mathcal { D } _ { k }$
function ARS(G, k, tc)
Initialize empty set $\mathcal { D } _ { k } = \emptyset$
Calculate weights $w _ { i } \xleftarrow { \quad } \frac { | E ( G ^ { ( i ) } ) | } { \sum _ { j = 1 } ^ { | \mathcal { G } | } | E ( G ^ { ( j ) } ) | } \quad \mathbin { \mathbin { /  / } } | E ( G ^ { ( i ) } ) |$ is the number of edges for $G ^ { ( i ) }$
w $\mathsf { r } \leftarrow ( w _ { 1 } , w _ { 2 } , . . . , w _ { | \mathcal { G } | } )$
while $| \mathcal { D } _ { k } | &lt; t c$ do
Sample $i \sim$ Categorical $\mathbf { \Gamma } ( \mathbf { w } )$
$G \leftarrow G ^ { ( i ) }$
Select k nodes from $G$ at random
Generate the induced subgraph $g$
if $g$ is connected then
$\mathcal { D } _ { k } \leftarrow \mathcal { D } _ { k } \cup \{ g \}$
end if
end while
return $\mathcal { D } _ { k }$
end function
</div>

## F.2. Neighbour Reservoir Sampling (NRS)

The Neighbor Reservoir Sampling (NRS) algorithm [17] is designed to enhance sampling efficiency by directly exploring the neighborhood of the current node set. As shown in Alg. 5, the algorithm proceeds in two main stages. It first expands from a randomly sampled edge until the node set reaches size $k ,$ and then adopts a Reservoir Sampling mechanism to iteratively update the candidate nodes.

Although NRS is efficient, it should be noted that the sampling process is theoretically biased. Despite this bias, its high efficiency and ability to maintain connectivity make it a practical and robust choice for large-scale subgraph sampling tasks.

## F.3. Rand-ESU

The Rand-ESU algorithm [36] is a randomized version of the Exact Subgraph Enumeration (ESU) method. As shown in Alg. 6, it systematically explores a graph by constructing an enumeration tree of depth k. At each level d of the tree, the algorithm decides whether to continue the traversal with probability $p _ { d } \in ( 0 , 1 ]$ . The mechanism allows for controlling the number of samples through the probability list $p _ { 1 : k }$ , where a lower $p _ { d }$ significantly reduces the computational overhead in exchange for a smaller sample set. The algorithm is theoretically unbiased because each subgraph of size k is associated with a unique path in the enumeration tree, ensuring an equal sampled probability for all subgraphs at the same depth.

## F.4. Rand-FaSE

The Rand-FaSE algorithm [22] is a randomized subgraph sampling method based on an ESU-style enumeration framework. As shown in Alg. 7, it explores each input graph by constructing an enumeration tree of depth k, where nodes correspond to partial subgraphs and edges represent incremental extensions. At each depth d of the tree, the traversal is continued with

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 5 Neighbour Reservoir Sampling (NRS)
Input: Raw graph set $\mathcal { G } = \{ G ^ { ( 1 ) } , G ^ { ( 2 ) } , \cdots , G ^ { ( | \mathcal { G } | ) } \}$ , subgraph size k, target count tc.
Output: Subgraph dataset $\mathcal { D } _ { k } .$
function $\mathrm { N R S } ( \mathcal { G } , k , t c )$
Initialize empty set $\mathcal { D } _ { k } = \emptyset$
Calculate weights $w _ { i } \xleftarrow { \quad } \frac { | E ( G ^ { ( i ) } ) | } { \sum _ { j = 1 } ^ { | \mathcal { G } | } | E ( G ^ { ( j ) } ) | } \quad \mathbin { \prime \prime } | E ( G ^ { ( i ) } ) | .$ is the number of edges for $G ^ { ( i ) }$
w $\leftarrow ( w _ { 1 } , w _ { 2 } , . . . , w _ { | \mathcal { G } | } )$
while $| \mathcal { D } _ { k } | &lt; t c \; \mathbf { d o }$
Sample $i \sim$ Categorical $\mathbf { l } \left( \mathbf { w } \right)$
$\bar { G \leftarrow G ^ { ( i ) } }$
g ← NRSonSingleGraph(G, k)
$\mathcal { D } _ { k } \leftarrow \mathcal { D } _ { k } \cup \{ g \}$
end while
return $\mathcal { D } _ { k }$
end function
function NRSonSingleGraph(G, k)
Sample an edge $e \in E ( G )$ at random
$V \leftarrow \{ x \in e \}$
while $| V | &lt; k$ do
$E L \stackrel { \frown } { \leftarrow } \{ ( x , y ) \in E ( G ) : ( x \in V \wedge y \notin V ) \vee ( x \notin V \wedge y \in V ) \}$
Sample $e \in E L$ at random
$V \xleftarrow{} V \cup \{ x \in e \mid x \notin V \}$
end while
$V _ { u } \leftarrow V ( G ) - V$ // the unprocessed nodes of G
$E L \gets \{ \widehat { ( x , y ) } : ( x \in V \land y \in V _ { u } ) \lor ( x \in V _ { u } \land y \in V ) \}$
$i \gets k$
while $| E L | &gt; 0$ do
$i \gets i + 1$
Sample $e \in E L$ at random
$v \gets \{ x \in e \mid x \in V _ { u } \}$
$V _ { u } \leftarrow V _ { u } - \{ v \}$
α ∼ Uniform $( 0 , 1 )$
if $\alpha &lt; \frac { k } { i }$ then
Sample $u \in V$ at random
$V ^ { \prime } \xleftarrow { } \left( V - \{ u \} \right) \cup \{ v \}$
$g ^ { \prime } \leftarrow$ the induced subgraph of $V ^ { \prime }$
if $g ^ { \prime }$ is connected then
$V \leftarrow V ^ { \prime }$
end if
end if
$E L \leftarrow \{ ( x , y ) : ( x \in V \land y \in V _ { u } ) \lor ( x \in V _ { u } \land y \in V ) \}$
end while
$g \gets$ the induced subgraph of $V$
return $g$
end function
probability $p _ { d } \in ( 0 , 1 ]$ , which enables explicit control over the sampling rate through the probability list $p _ { 1 : ( k - 1 ) }$ . Smaller
values of $p _ { d }$ reduce the computational cost by probabilistically pruning the enumeration tree, at the expense of a smaller set of
sampled subgraphs.
</div>

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 6 Rand-ESU
Input: Raw graph set $\mathcal { G } = \{ G ^ { ( 1 ) } , G ^ { ( 2 ) } , \cdots , G ^ { ( | \mathcal { G } | ) } \}$ , subgraph size k, target count tc, probability list $p _ { 1 : k } .$
Output: Subgraph dataset $\mathcal { D } _ { k }$
Notation:
$\begin{array} { r l } { N ( V ^ { \prime } , G ) : = \{ u \in V ( G ) - V ^ { \prime } \: \big | \: \exists v \in V ^ { \prime } , ( u , v ) \in E ( G ) \lor ( v , u ) \in E ( G ) \} } \\ \end{array}$
$N _ { { e x c l } } ( w , V _ { { S u b } } , G ) : = \{ u \in N ( \{ w \} , G ) \mid u \notin V _ { { S u b } } \cup N ( V _ { { S u b } } , G ) \}$
function Rand-ESU(G, k, tc)
Initialize empty set $\mathcal { D } _ { k } = \emptyset$
while $| \mathcal { D } _ { k } | &lt;$ tc do
for $i = 1 \rightarrow | \mathcal { G } |$ do
$\mathcal { D } _ { k } \gets \mathcal { D } _ { k } \cup$ EnumerateSubgraphs(G, k)
end for
end while
$\mathcal { D } _ { k } \gets \mathrm { S e l }$ ect tc elements from $\mathcal { D } _ { k }$ at random
return $\mathcal { D } _ { k }$
end function
function EnumerateSubgraphs(G, k)
Initialize $\mathcal { D } _ { s i n g l e } = \emptyset$
for each $v \in V ( G )$ do
$V _ { E x t } \leftarrow \{ u \stackrel { \cdot } { \in } \overset { \cdot } { N } ( \{ v \} , G ) : u &gt; v \}$
With probability $p _ { 1 }$ , call ExtendSubgraph $( \{ v \} , V _ { E x t } , v , G , k , \mathcal { D } _ { s i n g l e } )$
end for
return $\mathcal { D } _ { s i n g l e }$
end function
function ExtendSubgraph $( V _ { S u b } , V _ { E x t } , v , G , k , \mathcal { D } _ { s i n g l e } )$
if $| | V _ { S u b } | = k$ then
$\mathcal { D } _ { { s i n g l e } } \leftarrow \mathcal { D } _ { { s i n g l e } } \cup$ {the induced subgraph of $V _ { S u b } \}$
return
end if
while $V _ { E x t } \neq \emptyset$ do
Remove an arbitrarily chosen node w from $V _ { E x t }$
$V _ { E x t } ^ { \prime } \leftarrow V _ { E x t } \cup \{ u \in N _ { e x c l } ( w , V _ { S u b } , G ) : u &gt; v \}$
$d \gets | V _ { S u b } | + 1$ // The depth of the next potential call
With probability $\textsf { \small { ( } } p _ { d } , \mathit { \mathbf { c a l l } } \: \mathit { \mathbf { E x t e n d S u b g r a p h } } ( V _ { S u b } \cup \{ w \} , V _ { E x t } ^ { \prime } , v , G , k , \mathcal { D } _ { s i n g l e } )$
end while
end function
</div>

During traversal, Rand-FaSE organizes expansion paths using a trie structure indexed by LS-labels, allowing subgraphs with identical structural extensions to be aggregated online. For each sampled subgraph of size $k ,$ the algorithm records the cumulative sampling probability along its enumeration path and applies inverse-probability weighting at the leaf level. As a result, Rand-FaSE produces unbiased frequency estimates for subgraphs while maintaining efficient exploration of the enumeration tree.

## G. Further Implementation Details

This section presents more details about the datasets, evaluation protocol, and hyperparameters.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 7 Rand-FaSE
Input: Graph set $\mathcal { G } = \{ G ^ { ( 1 ) } , \ldots , G ^ { ( | \mathcal { G } | ) } \}$ , subgraph size k, target count tc, probability list $p _ { 1 : k } .$
Output: Subgraph dataset $\mathcal { D } _ { k }$
Notation:
$\begin{array} { r l } { N ( V ^ { \prime } , G ) : = \{ u \in V ( G ) - V ^ { \prime } \: \big | \: \exists v \in V ^ { \prime } , ( u , v ) \in E ( G ) \lor ( v , u ) \in E ( G ) \} } \\ \end{array}$
$N _ { { e x c l } } ( w , V _ { { S u b } } , G ) : = \{ u \in N ( \{ w \} , G ) \mid u \notin V _ { { S u b } } \cup N ( V _ { { S u b } } , G ) \}$
$\mathcal { T } = ( V _ { \mathcal { T } } , E _ { \mathcal { T } } , \ell )$ (FaSE trie, which is labeld by LS-label)
function Rand-FaSE(G, k, tc)
Initialize empty set ${ \mathcal { D } } _ { k } = \emptyset ,$ , trie $\mathcal { T }$ with root, probability list $p _ { 1 : ( k - 1 ) }$
while $| \mathcal { D } _ { k } | &lt;$ tc do
for $\stackrel { \cdot } { i } = \stackrel { \cdot } { 1 } \rightarrow | \mathcal { G } |$ do
EnumerateSubgraphs $( G ^ { ( i ) } , k , p _ { 1 : ( k - 1 ) } , \mathcal { T } )$
end for
$\mathcal { D } _ { k } \gets \mathrm { A }$ ggregate from leaves of $\mathcal { T }$
end while
$\mathcal { D } _ { k } \gets \mathsf { S e l }$ ect tc elements from $\mathcal { D } _ { k }$ at random
return $\mathcal { D } _ { k }$
end function
function EnumerateSubgraphs $( G , k , p _ { 1 : ( k - 1 ) } , \mathcal { T } )$
for each $v \in V ( G )$ do
$V _ { S u b } \leftarrow \{ v \} ; \overleftrightarrow { V _ { E x t } } \leftarrow \{ u \in N ( \{ v \} , G ) : u &gt; v \}$
$d \gets 1 ; q \gets 1$
Insert LS-label of v into trie $\mathcal { T }$
call ExtendSubgraph $( G , k , V _ { S u b } , V _ { E x t } , v , \mathcal { T } , d , q )$
end for
end function
function ExtendSubgraph $( G , k , V _ { S u b } , V _ { E x t } , v , \mathcal { T } , d , q )$
$q \gets q \cdot p _ { d }$
if $| V _ { S u b } | = k$ then
wei $\dot { g h t } \leftarrow 1 / q \quad \not \sim$ Cumulative sampling probability
$\sigma \gets \mathrm { C a n o n } ( G [ V _ { S u b } ] )$ //σ: Canonical signature
${ \mathcal { T } } [ \sigma ]$ .count += weight
return
end if
while $V _ { E x t } \neq \emptyset$ do
Remove a node w from $V _ { E x t }$
With probability $p _ { d } ;$
$\ell \gets \mathrm { L S } ( w , V _ { S u b } )$ // LS-label
$u \gets \mathcal { T } _ { \mathrm { c h i l d } } ( u , \ell )$
$V _ { E x t } ^ { \prime } \leftarrow \widehat { V _ { E x t } \cup \{ u \in N _ { e x c l } ( w , V _ { S u b } , G ) : u &gt; v \} }$
call ExtendSubgraph $( G , k , V _ { S u b } \cup \{ w \} , V _ { E x t } ^ { \prime } , v , \mathcal { T } , d + 1 , q )$
end while
end function
</div>

## G.1. Datasets Description

**NAS-Bench-101.** The NAS-Bench-101 dataset [40] is a classic open-source benchmark built by the Google Brain team to provide a reproducible and comparable standard for Neural Architecture Search (NAS). The dataset contains a total of 423,624 unique cell-based architectures, each with a maximum of 7 nodes. These architectures are composed of 5 different operator types.

**NAS-Bench-201.** The NAS-Bench-201 dataset [7] is another cell-based benchmark with 15,625 unique architectures. In this paper, the original edge-based operator representation is converted to a node-based representation, following the method in DiNAS [1]. After this conversion, each cell contains 8 nodes, and the architectures are composed of 7 distinct operator types.

**NAS-Bench-301.** NAS-Bench-301 [44] is a surrogate-based benchmark for NAS, designed to address the high computational cost of evaluating architectures in a huge search space. Following the setting in DiNAS [1], this paper collected 10,000 architectures from the DARTS search space. In this benchmark, each architecture contains 11 nodes. The architectures are composed of 11 different operator types.

**NAS-Bench-NLP.** The NAS-Bench-NLP dataset [13] is a benchmark focused on Recurrent Neural Network (RNN) cells for natural language processing tasks. Following the setting in DiNAS [1], this paper filters this dataset to contain a total of 7258 architectures. In this benchmark, each architecture contains at most 13 nodes. The architectures are composed of 9 different operator types.

**Younger.** Unlike the previously discussed synthetic benchmarks, the Younger [39] dataset is a large-scale, diverse collection of real-world neural architectures. The maximum number of nodes for one architecture in the dataset is about 50000, with a total of 14,230 unique architectures, composed of 314 operator types.

## G.2. Evaluation Protocol

The evaluation protocol consists of two primary components: the assessment of the Graph Diffusion Estimator’s predictive performance and the evaluation of the search framework’s overall effectiveness in identifying frequent subgraphs.

**Evaluation of the Graph Diffusion Estimator.** The performance of the estimator is quantified using Spearman’s $\rho$ and Kendall’s τ . These metrics evaluate the monotonic relationship between the predicted probabilities and the ground-truth frequencies.

For a specific subgraph size k on a given dataset, the ground-truth frequency $F _ { i } ,$ for each non-isomorphic subgraph class i, is obtained via exhaustive enumeration. The graph diffusion estimator provides a predicted probability $P _ { i }$ for each class.

• For the graph diffusion estimator, $P _ { i }$ represents the direct output of the model.

• For sampling-based baselines, $P _ { i }$ is defined as the frequency of class i in the sampled set. If a class is not sampled, $P _ { i }$ is set to 0.

Given two sequences of predicted P and ground-truth frequencies F, both of length n, the coefficients are defined as follows:

• Spearman’s $\rho ;$ Let $R ( P _ { i } )$ and $R ( F _ { i } )$ denote the ranks of the predicted probability and the ground-truth frequency within their respective sequences. The coefficient is defined as:

$$
\rho = 1 - \frac { 6 \sum _ { i = 1 } ^ { n } ( R ( P _ { i } ) - R ( F _ { i } ) ) ^ { 2 } } { n ( n ^ { 2 } - 1 ) }\tag{114}
$$

• Kendall’s τ : Let $n _ { c }$ and $n _ { d }$ denote the number of concordant and discordant pairs, respectively. For any pair of observations $( P _ { i } , F _ { i } )$ and $( P _ { j } , F _ { j } )$ , the pair is concordant if their ranks follow the same order (i.e., $( R ( P _ { i } ) { - } R ( P _ { j } ) ) ( R ( F _ { i } ) { - } R ( F _ { j } ) ) > 0 )$ and discordant otherwise. The coefficient is defined as:

$$
\tau = \frac { 2 ( n _ { c } - n _ { d } ) } { n ( n - 1 ) }\tag{115}
$$

**Evaluation of the Overall Framework.** The effectiveness of the overall framework is assessed by its capacity to discover frequent subgraphs. The VF2 algorithm, as implemented in the igraph library, is employed to perform exact subgraph isomorphism counting to provide the ground-truth counts. The execution time of VF2 increases exponentially as the subgraph size grows, becoming computationally expensive for larger patterns. To ensure computational feasibility within a reasonable timeframe, a cutoff time is established for the VF2 algorithm. Subgraph counts are only recorded if their occurrences are found before the cutoff time. The performance of the framework is evaluated using the mean and median of the actual counts of the top-N subgraphs identified by the framework.

• For the search framework, the top-N subgraphs correspond to the K subgraphs with the highest predicted probabilities from the graph diffusion estimator.

• For the sampling-based methods, the top-N are the N most frequent subgraphs observed in the sampled dataset.

## G.3. Baselines

The experiments incorporate five baselines: four sampling-based methods (ARS, NRS, Rand-ESU, and Rand-FaSE) and one VAE-based model, GraphVAE.

For sampling-based methods, performance is measured according to the evaluation protocol in Section G.2. For GraphVAE, the encoder produces the mean and variance of the latent distribution for each subgraph $G _ { 0 }$ . By sampling from the latent space to reconstruct the graph, the Evidence Lower Bound (ELBO) is computed as a surrogate for the log-generative probability. By averaging ELBOs over multiple latent space samplings, a generative probability is obtained from the perspective of GraphVAE. This value corresponds to $p _ { 0 } ( G _ { 0 } )$ in graph diffusion estimators, allowing GraphVAE to be assessed using the same evaluation protocol.

## G.4. Model Architecture

The graph diffusion estimator employs a graph-to-graph neural network $\phi _ { \theta }$ as its backbone to predict the distribution of nodes and edges. Given an input graph characterized by node attributes $X \in \mathbb { R } ^ { n \times a }$ and edge attributes $E \in \mathbb { R } ^ { n \times n \times b }$ , the model outputs transformed features in the same dimensions.

The architecture is based on the GraphTransformer introduced in DiGress [33]. The input attributes first pass through an MLP to map them into a latent space. Then, several XEyTransformerLayers iteratively update node and edge attributes. Finally, the output MLP projects these latent representations to the required output dimensions.

To adapt to Directed Acyclic Graphs (DAGs), this study introduces a positional encoding mechanism that is not present in the original DiGress backbone. Specifically, node levels are calculated based on the topological structure as:

$$
\mathsf { l e v e l } ( v ) = \operatorname* { m a x } _ { u \in \mathcal { N } _ { i n } ( v ) } ( \mathsf { l e v e l } ( u ) + 1 )\tag{116}
$$

Nodes are then sorted according to these levels. After the initial node attributes X are projected into the latent space via the first MLP layer, absolute positional encodings (PE) derived from this topological ordering are added to the latent representations. This modification incorporates the hierarchical information of DAGs into the model.

## G.5. Hardware Setting

Experiments were run with Intel Xeon E5-2620 v3 CPU, 63GB RAM, and NVIDIA RTX-2080Ti GPUs.

## G.6. Hyperparameters

For the generative models DisCo [38], DeFoG [23], and DiGress [33], the hyperparameters are primarily kept consistent with the original configurations reported in their respective papers. However, specific adjustments are made to meet the requirements of this study. For DisCo, the number of sampling steps is set to 100; α and γ are set to 0.8 and 2, respectively. For DeFoG, the time distortion for the reverse process is configured as polydec. The number of estimation rounds is set to 20 for DisCo and DiGress, and 60 for DeFoG.

For the sampling methods, ARS and NRS are parameter-free. For Rand-ESU and Rand-FaSE, the sampling probability at depth d for a target subgraph size k is determined by $p _ { d }   =   ( 1 - d / ( k + 1 ) ) ^ { r }$ The parameter r controls the sampling density and is assigned based on the dataset and subgraph size. For NAS-Bench-101, r is set to 1. For NAS-Bench-201, NAS-Bench-301, and NAS-Bench-NLP, r is set to 0. For the Younger dataset, if $k \leq 1 2$ , r is set to 3, if $1 3 \leq k \leq 1 5 ,$ r is set to 2.5. The cutoff time for VF2 algorithm is set to 20 minutes, with the counting process parallelized across 10 CPU cores.

## H. Additional Experimental Results

## H.1. The Number of Sampled Subgraphs

Table 3 reports the number of sampled subgraphs required to reach a sampling density of 0.1 across different datasets and sampling methods.

## H.2. Runtime Analysis

This section evaluates the computational efficiency of the GraDE framework, specifically focusing on the time required for model training and the frequent subgraph discovery process. Table 4 reports the training time for DisCo-E, DeFoG-E, and DiGress-E across various datasets, with the number of training epochs fixed at 200, the sampling method set to Rand-ESU, and the sampling density set to 0.1.

Table 3. The number of sampled subgraphs required to reach a sampling density of 0.1 across different datasets and sampling methods.

<table><tbody><tr><td rowspan="2">Dataset</td><td colspan="4">Subgraph Size k = 4</td><td colspan="4">Subgraph Size k = 5</td></tr><tr><td>ARS</td><td>NRS</td><td>Rand-ESU</td><td>Rand-FaSE</td><td>ARS</td><td>NRS</td><td>Rand-ESU</td><td>Rand-FaSE</td></tr><tr><td>NAS-Bench-101</td><td>399</td><td>404</td><td>568</td><td>422</td><td>14642</td><td>14293</td><td>16165</td><td>14807</td></tr><tr><td>NAS-Bench-201</td><td>286</td><td>279</td><td>273</td><td>286</td><td>1316</td><td>1320</td><td>1323</td><td>1335</td></tr><tr><td>NAS-Bench-301</td><td>3126</td><td>2892</td><td>3013</td><td>2797</td><td>27588</td><td>25032</td><td>28335</td><td>26912</td></tr><tr><td>NAS-Bench-NLP</td><td>1697</td><td>2076</td><td>1768</td><td>1778</td><td>8511</td><td>9218</td><td>8212</td><td>7475</td></tr><tr><td>Younger</td><td>X</td><td>140316</td><td>171903</td><td>96692</td><td>X</td><td>108010</td><td>152780</td><td>87000</td></tr></tbody></table>

Table 4. Training time (hours) of different estimators. The sampling method is set to Rand-ESU, and the sampling density is set to 0.1.

<table><tbody><tr><td rowspan="2">Dataset</td><td colspan="3">Subgraph size k = 4</td><td colspan="3">Subgraph size k = 5</td></tr><tr><td>DisCo-E</td><td>DeFoG-E</td><td>DiGress-E</td><td>DisCo-E</td><td>DeFoG-E</td><td>DiGress-E</td></tr><tr><td>NAS-Bench-101</td><td>0.10</td><td>0.09</td><td>0.08</td><td>0.35</td><td>0.20</td><td>0.18</td></tr><tr><td>NAS-Bench-201</td><td>0.10</td><td>0.06</td><td>0.07</td><td>0.12</td><td>0.07</td><td>0.07</td></tr><tr><td>NAS-Bench-301</td><td>0.19</td><td>0.08</td><td>0.13</td><td>0.55</td><td>0.58</td><td>0.42</td></tr><tr><td>NAS-Bench-NLP</td><td>0.14</td><td>0.11</td><td>0.07</td><td>0.27</td><td>0.22</td><td>0.24</td></tr><tr><td>Younger</td><td>5.97</td><td>2.03</td><td>1.81</td><td>5.26</td><td>2.16</td><td>2.11</td></tr></tbody></table>

![](images/page_26_chart_4.jpg)

(a) Runtime combination of GraDE (Rand-FaSE).

![](images/page_26_chart_6.jpg)

(b) Runtime combination of GraDE (NRS).

Figure 7. Runtime combination of GraDE.

The results indicate that training on NAS-Bench-101, NAS-Bench-201, NAS-Bench-301, and NAS-Bench-NLP is highly efficient, with total training times consistently under one hour. On the Younger dataset, training requires more time. This is primarily due to the larger variety of operator types (314) in the Younger dataset architecture space and the increased number of samples needed to maintain a 0.1 sampling density.

The runtime characteristics of GraDE using Rand-FaSE and NRS are illustrated in Figure 7a and Figure 7b, respectively. For GraDE(Rand-FaSE), the runtime trend is similar to Rand-ESU: the sampling part takes a larger share as k increases, nearly equaling the training and search time at k = 15. In terms of absolute runtime, Rand-FaSE is generally faster than Rand-ESU. In contrast, the sampling time for GraDE(NRS) is so short that it is almost negligible compared to the training and search phases. Since the time for training and searching in GraDE is relatively stable, GraDE(NRS) provides a faster trade-off for users who prioritize speed over discovery capability. These results further demonstrate the computational feasibility of the GraDE framework.

## H.3. Impact of Sampling Density on Sampling Cost

To provide empirical evidence for the relationship between sampling density and sampling cost, an analysis of the required sample sizes was conducted. This evaluation employs Rand-ESU, Rand-FaSE, NRS, and ARS across the NAS-Bench-101 and NAS-Bench-201 datasets. The sampling density in these experiments ranges from 0.1 to 0.7.

Figure 8 illustrates the number of sampled subgraphs as a function of sampling density across both datasets. The results consistently demonstrate that, regardless of the sampling method employed, the total number of required samples grows at an exponential rate as the density increases. This observation confirms that maintaining a high sampling density leads to prohibitive computational costs.

![](images/page_27_chart_0.jpg)

![](images/page_27_chart_1.jpg)

Figure 8. The number of sampled subgraphs vs. sampling density. These results are obtained using Rand-ESU, Rand-FaSE, NRS, and ARS on the NAS-Bench-101 and NAS-Bench-201 datasets.

## H.4. Comparison of Different Methods on Various Datasets

This section provides a comprehensive evaluation of various frequency estimators across a diverse range of datasets and sampling methods. In addition to the NAS-Bench-101, NAS-Bench-201, NAS-Bench-301, and Younger datasets discussed in the main text, the experiments here further include results on NAS-Bench-NLP.

Moreover, while Table 2 in the main text only presents the performance of different generative models using a single sampling strategy (Rand-ESU), the tables in this section provide a more detailed analysis by showcasing the effectiveness of these methods across all four sampling strategies. For all evaluations, Spearman’s ρ and Kendall’s τ are reported for subgraph sizes $k \in \{ 4 , 5 \}$ with a consistent sampling density of 0.1.

Note that due to the large scale of the Younger dataset, the ARS method is computationally infeasible. Therefore, all corresponding entries for ARS in Table 9 are marked with an $\mathbf { ^ { \circ } X ^ { \circ } }$ to indicate the absence of results.

The full results are presented in Tables 5, 6, 7, 8, and 9. Regarding general performance, DisCo-E achieves the best results under most conditions across the NAS-Bench-101, NAS-Bench-201, NAS-Bench-NLP, and Younger datasets, significantly outperforming sampling-based methods. On NAS-Bench-301, the performance rankings change depending on the subgraph size k. For k = 4, DeFoG-E gets the best results in most cases, while DisCo-E and DiGress-E often take the second-best spots. When the subgraph size increases to k = 5, DiGress-E becomes the top performer, and DisCo-E usually keeps the second-best position.

The experimental results show that DisCo-E has good generality, as it works well with different types of datasets and different sampling methods. Specifically, for the DisCo-E estimator, the Rand-ESU sampling strategy consistently gives the best or near-best performance across all NAS datasets compared to other sampling strategies. This is also true for the Younger dataset, where the combination of DisCo-E and Rand-ESU achieves the best results. Consequently, taking all conditions into account, DisCo-E paired with Rand-ESU provides the most stable and reliable performance overall.

## H.5. Discovery Capability of the GraDE Framework

This section provides an extended analysis of the discovery performance of GraDE, supplementing the results discussed in Section 5.4. Due to space constraints in the main text, only the median frequencies were highlighted. Therefore, a more comprehensive statistical evaluation is presented here. Figure 9a includes the previously reported median frequencies for completeness, while Figure 9b illustrates the mean frequencies of the top-50 discovered subgraphs.

As shown in Figure 9a and Figure 9b, a performance crossover is observed as k increases. While pure sampling-based methods exhibit better performance for smaller k, GraDE begins to gain a substantial advantage as k grows, especially for $k \geq 1 0$ . In this range $( k \geq 1 0 )$ , GraDE (Rand-ESU) outperforms Rand-ESU by an average of over 100× across both mean and median frequencies. Similarly, GraDE (Rand-FaSE) and GraDE (NRS) achieve over 5× and 2.5× average improvements

Table 5. Comparison of different methods with various sampling strategies on NAS-Bench-101.

| Size | Estimator | Aρ ↑ | RSτ ↑ | Nρ ↑ | RSτ ↑ | Randρ ↑ | -ESUτ ↑ | Rand-ρ ↑ | FaSEτ ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.3320.3790.5450.6940.869 | 0.2730.2550.3760.4990.686 | 0.3490.4120.3460.7830.872 | 0.2870.2810.2320.5750.688 | 0.3880.3780.6920.8270.860 | 0.3190.2560.5010.6530.681 | 0.3310.3830.6210.8360.877 | 0.2720.2590.4360.6540.699 |
| 5 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.4260.3910.8310.8640.896 | 0.3660.2760.6710.6980.749 | 0.4220.3990.8420.8650.898 | 0.3620.2820.6820.6990.750 | 0.4420.4240.8770.8990.938 | 0.3790.3030.7250.7410.809 | 0.4180.4260.8330.8620.885 | 0.3580.3050.6660.6940.726 |

Table 6. Comparison of different methods with various sampling strategies on NAS-Bench-201.

| Size | Estimator | Aρ ↑ | RSτ ↑ | Nρ ↑ | RSτ ↑ | Randρ ↑ | -ESUτ ↑ | Rand-ρ ↑ | FaSEτ ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.4000.5810.6760.7950.859 | 0.3730.4600.5400.6410.717 | 0.3860.4490.7420.8200.819 | 0.3600.3510.5610.6620.677 | 0.4020.2550.7910.8150.778 | 0.3750.1950.5920.6200.641 | 0.4170.4020.8120.7480.851 | 0.3890.3140.6540.6040.709 |
| 5 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.3060.6830.8680.5520.845 | 0.2790.5440.7230.4230.700 | 0.3080.6670.8680.5540.873 | 0.2790.5290.7250.4270.731 | 0.3320.7010.8450.6070.884 | 0.3020.5620.6980.4710.746 | 0.2960.7140.7660.4900.772 | 0.2690.5730.6110.3720.622 |

Table 7. Comparison of different methods with various sampling strategies on NAS-Bench-301.

| Size | Estimator | Aρ ↑ | RSτ ↑ | Nρ ↑ | RSτ ↑ | Randρ ↑ | -ESUτ ↑ | Rand-ρ ↑ | FaSEτ ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.4180.1790.7890.7970.755 | 0.3470.1170.6220.5980.553 | 0.4170.2010.1190.7970.777 | 0.3460.1340.0730.6020.578 | 0.4280.2200.6730.5450.740 | 0.3560.1460.4930.3950.544 | 0.4310.2770.8020.8520.774 | 0.3570.1790.6320.6640.578 |
| 5 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.4210.4600.8050.7300.793 | 0.3620.3490.6320.5510.606 | 0.4140.4700.8030.7320.783 | 0.3560.3560.6300.5510.596 | 0.4230.4620.8160.7140.789 | 0.3640.3470.6480.5370.600 | 0.4280.4860.7950.7360.798 | 0.3680.3670.6260.5600.616 |

over their respective sampling-based methods.

Notably, GraDE(Rand-ESU) emerges as the best configuration starting from $k   =   8 .$ As k further increases, the gap between GraDE (Rand-ESU) and the best sampling-based methods widens significantly. Specifically, in the large-scale scenarios $( k   \geq   1 0 )$ , this advantage exceeds 30× across all cases. These results demonstrate that the GraDE framework possesses a substantial advantage in discovering large-scale frequent subgraph patterns, effectively mitigating the limitations of sampling-based methods in massive search spaces.

Table 8. Comparison of different methods with various sampling strategies on NAS-Bench-NLP.

| Size | Estimator | Aρ ↑ | RSτ ↑ | Nρ ↑ | RSτ ↑ | Randρ ↑ | -ESUτ ↑ | Rand-ρ ↑ | FaSEτ ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.4290.4930.5430.5700.677 | 0.3680.3600.4030.4210.515 | 0.4340.4740.2830.6100.678 | 0.3730.3460.2040.4560.517 | 0.4330.4660.3980.5690.674 | 0.3710.3380.2900.4240.513 | 0.4250.4590.4690.5900.679 | 0.3640.3320.3420.4400.518 |
| 5 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | 0.4060.4330.5360.5640.637 | 0.3650.3260.4100.4320.496 | 0.4110.4380.5720.5770.624 | 0.3690.3300.4420.4430.485 | 0.4000.4330.5840.5680.660 | 0.3600.3260.4520.4370.517 | 0.3830.4330.5190.5570.621 | 0.3430.3260.3970.4270.482 |

Table 9. Comparison of different methods with various sampling strategies on Younger.

| Size | Estimator | Aρ ↑ | RSτ ↑ | Nρ ↑ | RSτ ↑ | Randρ ↑ | -ESUτ ↑ | Rand-ρ ↑ | FaSEτ ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | X X X X X | X X X X X | 0.4540.3750.3580.3670.556 | 0.3800.2620.2510.2590.402 | 0.4580.3780.3740.4150.558 | 0.3840.2640.2620.2930.404 | 0.3500.3010.1130.2850.423 | 0.2900.2090.0770.1980.299 |
| 5 | Sampling-only GraphVAE DiGress-E DeFoG-E DisCo-E | X X X X X | X X X X X | 0.4140.3310.3140.4530.547 | 0.3470.2310.2180.3200.394 | 0.4160.3200.3920.4700.559 | 0.3490.2230.2750.3330.404 | 0.3200.2640.0510.3430.440 | 0.2670.1820.0350.2390.311 |

![](images/page_29_chart_4.jpg)

(a) Median frequencies of top-50 discovered subgraphs.

![](images/page_29_chart_6.jpg)

(b) Mean frequencies of top-50 discovered subgraphs.

Figure 9. Median and mean frequencies of top-50 discovered subgraphs. GraDE(Rand-ESU), GraDE(Rand-FaSE), and GraDE(NRS) denote the GraDE framework with corresponding sampling methods.

## H.6. Impact of Cutoff Time

This section investigates the sensitivity of the evaluation results to the cutoff time employed in the VF2 algorithm. Since exact frequency counting for large subgraphs is often computationally prohibitive, this analysis determines whether the relative performance between methods remains consistent under different cutoff times.

The experiment evaluates the top 50 subgraphs discovered by GraDE (with Rand-ESU) and those found by the samplingbased method (Rand-ESU). The mean and median frequencies of these subgraphs are calculated using the VF2 algorithm across six different cutoff times: 5, 10, 15, 20, 25, and 30 minutes. Figure 10 illustrates the ratio of the frequencies (GraDE vs. sampling-based method) across different subgraph sizes $k \in \{ 6 , 9 , 1 2 , 1 5 \}$

The results indicate that the frequency ratios across all six cutoff time settings are remarkably consistent, particularly as the subgraph size increases. This stability suggests that while absolute frequency counts may be affected by the cutoff time, the relative frequency advantage of the subgraphs discovered by GraDE remains unchanged. Therefore, a 20-minute cutoff time is considered a reasonable and reliable threshold for comparing the performance of different methods.

![](images/page_30_chart_4.jpg)

(a) Mean frequency ratio.

![](images/page_30_chart_6.jpg)

(b) Median frequency ratio.

Figure 10. Sensitivity analysis of frequency ratios across different VF2 cutoff times (5–30 min) on the Younger dataset. Each line represents a specific cutoff time across various subgraph sizes $k \in \{ 6 , 9 , 1 2 , 1 5 \}$

## H.7. Case Study: From Controllable Discovery to Practical Applications

The incremental nature of the GraDE framework allows for the constrained search, offering significant efficiency and controllability over sampling-based methods. In GraDE, domain-specific constraints can be integrated as pruning rules during the expansion process. Specifically, any candidate subgraph that violates the predefined constraints is discarded immediately, preventing the search from exploring uninterested branches. In contrast, sampling-based methods can only perform post-hoc filtering, where uninterested structures are removed only after the entire sampling process is finished.

This section considers two common structural constraints: (1) a Node-type Constraint, requiring the subgraph to contain at least one convolutional operation; and (2) an Edge Connectivity Constraint, requiring the in-degree and out-degree of every node in the subgraph to be at most 2. Table 10 reports the proportion of subgraphs that simultaneously satisfy both constraints among the raw samples collected on the Younger dataset by various sampling-based methods across different subgraph sizes k.

Table 10. Proportion of interested samples satisfying both node-type and connectivity constraints.

| Size k | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NRS | 3.4150% | 3.8375% | 4.1500% | 3.9800% | 3.9950% | 3.8500% | 4.0075% |
| Rand-ESU | 2.5800% | 1.1950% | 0.4175% | 0.1275% | 0.0350% | 0.0200% | 0.0025% |
| Rand-FaSE | 15.2550% | 13.4950% | 8.4250% | 3.7575% | 1.7525% | 0.6900% | 0.2900% |

As shown in Table 10, the proportion of interested samples obtained by sampling-based methods is remarkably low, especially as the subgraph size increases. This highlights the extreme sparsity of constrained structures in the overall architecture space, making post-hoc filtering highly inefficient. In contrast, GraDE guarantees that 100% of the discovered subgraphs satisfy the predefined constraints, as uninterested candidates are pruned at the earliest possible stage of the search process. As shown in Figure 11, three typical cases are discovered by the aforementioned constrained GraDE framework. These frequent structures can serve as building blocks for neural network construction, which helps to accelerate the overall design process.

To further evaluate the practical utility of the discovered patterns, the typical cases in Figure 11 are implemented as PyTorch modules. These implementations strictly map the structural topologies identified by GraDE to concrete functional blocks, as shown in the following code:

```python
class CaseAModule(nn.Module):
def __init__(self):
super().__init__()
self.conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv5 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
def forward(self, x):
x = F.relu(self.conv1(x))
x = F.relu(self.conv2(x))
x = F.relu(self.conv3(x))
x = F.relu(self.conv4(x))
x = F.relu(self.conv5(x))
return x
class CaseBModule(nn.Module):
def __init__(self):
super().__init__()
self.conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv5 = nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False)
def forward(self, x):
x = F.relu(self.conv1(x))
split_input = F.relu(self.conv2(x))
branch_l = F.relu(self.conv3(split_input))
branch_r = F.relu(self.conv4(split_input))
concat = torch.cat([branch_l, branch_r], dim=1)
out = F.relu(self.conv5(concat))
return out
class CaseCModule(nn.Module):
def __init__(self):
super().__init__()
self.conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
self.conv4 = nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False)
self.conv5 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
def forward(self, x):
top_relu = F.relu(x)
re_before_split = F.relu(self.conv1(top_relu))
bl1_r = F.relu(self.conv2(re_before_split))
bl2_r = F.relu(self.conv3(bl1_r))
cat = torch.cat([bl2_r, re_before_split], dim=1)
re4 = F.relu(self.conv4(cat))
res = F.relu(self.conv5(re4))
return res
```

The computational efficiency of these modules is evaluated using TVM v0.18.0 [5] on an NVIDIA RTX 2080Ti GPU. For each case, the input resolution is 256, the number of input channels is 64, the kernel size is 3, and the batch size is 32. Three optimization strategies are compared: (1) Unoptimized, representing the raw graph execution without any TVM optimization; (2) Unfused, where operators are optimized independently; (3) Manual Fusion, where specific structures like Conv and ReLU are manually combined before undergoing TVM’s operator-level optimization; and (4) Automated Fusion, where the entire subgraph is treated as a single block for TVM’s global optimization.

The experimental results, summarized in Table 11, reveal several key insights. First, optimization is essential; compared to the unoptimized baseline, all TVM-optimized strategies achieve significant speedups across all cases. Second, subgraph-level optimization is essential, as both fusion-based strategies consistently outperform the unfused baseline. For instance, in Case B, manual fusion achieves a 1.27× speedup over the unfused version, reducing execution latency from 151.56 ms to 119.54 ms. Third, manual fusion often yields superior results compared to automated fusion. In Case B, manual fusion results in 119.54 ms latency, whereas automated fusion only reaches 139.77 ms, with similar trends observed in other cases.

These findings demonstrate that while automated compilers are powerful, significant performance gains can be achieved through manual intervention in specific structural patterns. Since manual optimization involves substantial costs, it is most practical to apply it to the most critical and frequent structures. Consequently, the ability of GraDE to identify these frequent subgraphs provides a vital foundation for system optimization, ensuring manual efforts are focused where they yield the highest impact.

Table 11. Inference latency (ms) under different TVM optimization strategies.

| Subgraph | Unoptimized | Unfused | Manual Fusion | Automated Fusion | Max Speedup |
| --- | --- | --- | --- | --- | --- |
| Case A (Fig. 11a) | 135.06 | 106.16 | 96.18 | 98.72 | 1.40× |
| Case B (Fig. 11b) | 162.21 | 151.56 | 119.54 | 139.77 | 1.36× |
| Case C (Fig. 11c) | 164.60 | 129.49 | 112.42 | 124.83 | 1.46× |

## I. Similar but Distinct Work

To further clarify the positioning of GraDE, this section distinguishes the framework from recent learning-based approaches that exhibit superficial similarities but address different research goals. SPMiner [41] employs a node-anchored frequency definition and is restricted to unattributed graphs, whereas GraDE targets graph-level frequency and supports attributed graphs. MotiFiesta [20] considers subgraphs with minor structural variations as the same motif, which deviates from the rigorous exact isomorphism required in this work. Micro-Graph [45] similarly relies on approximate motifs rather than exact structural isomorphism. Another work [32] focuses on small subgraphs $( k \in \{ 3 , 4 \} )$ , lacking the scalability to handle larger subgraphs.

![](images/page_33_image_0.jpg)

(a) Case A

![](images/page_33_image_2.jpg)

(b) Case B

![](images/page_33_image_4.jpg)

(c) Case C

Figure 11. Discovered subgraph patterns by constrained GraDE framework on Younger.