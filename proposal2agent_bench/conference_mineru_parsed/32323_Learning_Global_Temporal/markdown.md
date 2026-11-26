# Learning Global Temporal Dynamics in Sparse Networks via Cycle Counts

**Xinyuan Fan**<strong><sup>a</sup></strong><sup>∗</sup> **Dong Huang**<strong><sup>a</sup></strong><sup>∗</sup> **Tianpai Luo**<strong><sup>b</sup></strong><sup>∗</sup> **Pengkun Yang**<strong><sup>a</sup></strong><sup>†</sup> **Weichi Wu**<strong><sup>a</sup></strong><sup>†</sup>

<sup>a</sup>Department of Statistics and Data Science, Tsinghua University, Beijing, China

<sup>b</sup>Joint Laboratory of Data Science and Business Intelligence, Institute of Statistical Interdisciplinary Research, Southwestern University of Finance and Economics, Chengdu, China

{fxy22,hd23}@mails.tsinghua.edu.cn luotianpai@swufe.edu.cn {yangpengkun,wuweichi}@tsinghua.edu.cn

## Abstract

Statistical modeling and inference for temporal networks are increasingly important across modern applications, yet remain challenging in the sparse regime with evolving network sizes and temporal dependence. We propose a tractable model that captures these key features in a unified framework. Under this model, we establish geometric ergodicity and characterize the asymptotic behavior of cycle counts. These counts provide informative low-order summaries of temporal network dynamics. Moreover, we develop method-of-moments estimators based on cycle counts. We prove identifiability and uniqueness of the parameter estimates, and establish the strong consistency and asymptotic normality. To support uncertainty quantification, we further propose a simulation-based plug-in estimator of the asymptotic variance. Extensive simulations and a real data example demonstrate that our methods are accurate and effective for sparse, size-varying temporal networks.

## 1 Introduction

Dynamic networks, where the network evolves over time, have become a common data type in real-world applications. Extensive research studies dynamic networks from both theoretical and applied perspectives. Theoretical studies focus on tasks that include modeling network generation mechanisms Friel et al. [2016], Ward et al. [2013], Durante and Dunson [2014], change-point detection Wang et al. [2021], Enikeeva and Klopp [2025], statistical inference Maugis et al. [2020], Jiang et al. [2023a], community detection Rossetti and Cazabet [2018], Liu et al. [2018], to name a few. Applications cover a wide range of fields, including economics Bykhovskaya [2022], biology Puxeddu et al. [2025], ethology Mersch et al. [2013], and others.

Despite originating from diverse domains, these datasets exhibit several common characteristics. In this paper, we focus on the following properties of real-world dynamic networks: sparsity, sizevarying, unlabeled nodes, and temporal dependence. We illustrate these characteristics through an example. Consider a class of communication networks, such as email communication networks [Kossinets and Watts, 2006] or Bitcoin transaction networks [Kondor et al., 2014]. Individuals (or accounts) are represented as nodes, and an edge indicates a communication event or a transaction between two nodes. Such networks often exhibit the following characteristics: (i) Sparsity. The network is typically sparse, since each individual interacts with a limited number of others. (ii) Unlabeled nodes. Nodes are effectively unlabeled, so correspondence across consecutive time steps cannot be directly identified. This may be due to anonymization policies or the data-generating mechanism itself. (iii) Time-varying size. The network size may vary over time, reflecting the entry of new users and the inactivity of existing nodes. (iv) Temporal dependence. The network exhibits temporal dependence, driven by the persistence of node attributes or activity patterns over time.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Xinyuan Fan, Dong Huang, and Tianpai Luo contributed equally and are co-first authors.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">†Corresponding authors: Pengkun Yang and Weichi Wu.</span></small>

There exists a vast literature on modeling dynamic networks, most of which focuses on labeled (as a result, fixed-size) and dense networks. Sarkar and Moore [2005] proposed a dynamic latent space model, where the edge probabilities are determined by node-wise latent variables which are assumed to follow a Gaussian random walk. Sewell and Chen [2015, 2016] extended the above model to incorporate node-specific effects and weighted edges. Padilla et al. [2022] studied the change-point detection problem in dynamic random dot product models, in which the latent variable of node is either inherited from the previous time step or independently sampled. Jiang et al. [2023b] proposed a stationary autoregressive network model, in which each edge forms a binary time series of order one and edges are independent of one another. Their dependence requires aligned edges; ours acts through a global latent state. For sparse networks, Bhattacharjee et al. [2020] studied the change-point detection problem for sequences of independent stochastic block models. Wang et al. [2021] considered the detection of change-points in sequences of independent heterogeneous networks. These sparse models accommodate structural heterogeneity and abrupt changes, whereas we study persistent fluctuations in overall connectivity. Unlabeled network modeling and analysis is more challenging, as nodes cannot be aligned across networks. Maugis et al. [2020] established the asymptotic normality of subgraph counts in kernel-based random graphs and leveraged this result to propose hypothesis tests for the equivalence of network distributions. However, their framework assumes that networks at different time points are independent. Their permutation invariant summaries motivate our use of cycle counts, whose temporal dependence requires a long-run covariance analysis. For a more comprehensive review of dynamic network modeling, we refer to Kim et al. [2018]. We also note that many studies employed deep learning methods to learn network structures (e.g., Xue et al. [2022], Xu and Hero [2014], Li et al. [2014], Rossetti and Cazabet [2018]). However, these approaches often lack theoretical guarantees and tractability.

In this paper, we propose a new model to characterize ultra-sparse, unlabeled, size-varying, and dependent dynamic networks. In ultra-sparse networks where the expected degrees are bounded, many subgraph counts vanish, leading to limited graph information. The unlabeled and size-varying nature of the networks leads to a lack of label alignment, which prevents the definition of edge-wise temporal processes. To address these challenges, we model network dependence through subgraph structures. Specifically, we model the transformation of the expected degree as an order-one autoregressive model. This describes persistence in overall communication or transaction activity: an organizational event or market shock can affect connectivity over several periods even as participating nodes change. For analysis and estimation, we leverage cycles, which are subgraphs whose frequencies are stable. Although this principle has the potential to characterize a broader class of networks, as a starting point we focus on homogeneous networks and propose sparse autoregressive Erdos-Rényi Networks ˝ (defined in Definition 2.1). The networks in our model are nonstationary due to a free initial state and varying network sizes. We establish the probabilistic properties of cycles and propose parameter estimators along with their asymptotic properties. We note that an important application of our model is testing for the presence of temporal dependence $( \mathrm { i . e . , } H _ { 0 } : \theta \stackrel { \mathrm { ~ \scriptsize ~ \cdot ~ } } { = } 0$ versus $H _ { 1 } : \theta \neq 0$ in Definition 2.1), which is enabled by the tractability of our framework. We summarize the contributions of this paper as follows.

1. We propose sparse autoregressive Erdos-Rényi Networks to characterize sparse, size-varying, ˝ and dependent dynamic networks. We focus on an ultra-sparse regime and allow for model nonstationarity.

2. We establish the asymptotic properties for cycle counts in the model, including geometric ergodicity and asymptotic normality. We also provide a simulation-based method to approximate their expected moments.

3. We propose a method-of-moments approach for parameter estimation. We establish identifiability, strong consistency, and central limit theorems for the estimators, and provide consistent variance estimation to enable statistical inference.

The rest of the paper is organized as follows. In Section $^ { 2 , }$ we introduce the sparse autoregressive Erdos-Rényi networks. Sections 3 and 4 present the probabilistic properties of cycles and the methods ˝ for parameter estimation and inference, respectively. Section 5 provides simulations and a real data analysis to validate the results. In Section 6, we summarize this paper. Additional simulations, details of the real data analysis, as well as technical derivations and proofs are provided in the appendix.

## 1.1 Notations

For a graph G, let $V ( G )$ and $E ( G )$ denote its vertex and edge sets. For any set $S , \left| S \right|$ denotes its cardinality. For $x   \in   \mathbb { R } ,$ let ⌊x⌋ be the largest integer not exceeding $x ,$ and for $a , b   >   0 ,$ , define $a \lor b = \operatorname* { m a x } ( a , b )$ and a $\wedge   b \stackrel { \frown } { = } \operatorname* { m i n } ( a , b )$ . For a matrix A, diag(A) denotes its diagonal vector. For random variable sequences $\{ X _ { n } \}$ and $\{ \dot { Y } _ { n } \}$ , we write $X _ { n } = \widehat { O } _ { p } ( \widehat { Y } _ { n } )$ if for any $\epsilon > 0$ there exists $C _ { \epsilon } > 0$ such that su $\operatorname { p } _ { n } \mathbb { P } ( | \vec { X } _ { n } | \dot { \geq } C _ { \epsilon } | \vec { Y } _ { n } | ) \dot { < } \epsilon$ . For positive sequences $\{ a _ { n } \}$ and $\{ b _ { n } \}$ , we write $a _ { n }   =   O ( b _ { n } )$ if $a _ { n }   \leq   c b _ { n }$ for some $c > 0$ and all $n > 1$ , and $a _ { n } \asymp b _ { n }$ if $c _ { 1 } b _ { n } \leq a _ { n } \leq c _ { 2 } b _ { n }$ for constants $c _ { 1 } , c _ { 2 } > 0$ and all sufficiently large n.

## 2 Sparse autoregressive Erdos-Rényi networks ˝

Let $G \sim \mathcal { G } ( n , p )$ denote an Erdos-Rényi network on ˝ n vertices, where each unordered pair of distinct vertices forms an edge independently with probability $p \in [ 0 , 1 ]$ . We consider a time series $\{ G _ { t } \} _ { t = 1 } ^ { T }$ of Erdos-Rényi networks, where ˝ $\vec { G _ { t } } \mid p _ { t } \sim \mathcal { G } ( n _ { t } , p _ { t } )$ for $\vec { t } = \vec { 1 } , \dots , T$ . The network sizes $\{ n _ { t } \} _ { t = 1 } ^ { T }$ may vary over time, and the temporal randomness is driven by the stochastic sequence $\{ p _ { t } \} _ { t = 1 } ^ { \tilde { T } }$ . We focus on the ultra-sparse regime in which the expected degrees, i.e., the terms $n _ { t } p _ { t }$ for each t, remain of constant order as t varies. To encode temporal dependence, we impose an autoregressive structure on the edge probabilities $\{ p _ { t } \}$ , as specified in Definition 2.1.

**Definition 2.1** (Sparse autoregressive Erdos-Rényi networks) ˝ . Consider a sequence of Erdos-Rényi ˝ networks $\{ G _ { t } \} _ { t = 1 } ^ { T ^ { * } }$ such that $G _ { t } \; \mid \; p _ { t } \: \sim \: \mathcal { G } ( n _ { t } , p _ { t } )$ for each $t   =   1 , \ldots , T$ . We model the edge probability via

$$
p _ { t } = \frac { g ( \alpha _ { t } ) } { n _ { t } } , \quad \alpha _ { t } - \mu _ { 0 } = \theta _ { 0 } ( \alpha _ { t - 1 } - \mu _ { 0 } ) + \varepsilon _ { t } ,\tag{1}
$$

where $g   :   \mathbb { R }   \to   [ 0 , \infty )$ is a known link function bounded by $B   >   1 ,   \mu _ { 0 }   \in   \mathbb { R }$ and $\theta _ { 0 }   \in   ( - 1 , 1 )$ are unknown parameters, the initial state $\alpha _ { 0 }$ follows a known distribution with density $f _ { \alpha } ,$ and the innovations $\{ \bar { \varepsilon } _ { t } \} _ { t \geq 1 }$ are i.i.d. with a known density $f _ { \varepsilon }$ . We require $n _ { t } \geq B$ , ensuring $\left[ p _ { t } \in [ 0 , 1 ] \right.$ Conditionally on $\{ p _ { t } \} _ { t = 1 } ^ { T }$ , the graphs $\{ G _ { t } \} _ { t = 1 } ^ { T }$ are independent.

Throughout this paper, we treat the model parameters as $\mu$ and $\theta ,$ and use $\mu _ { 0 }$ and $\theta _ { 0 }$ to denote their true values. In Definition 2.1, the link function $g$ follows the usual convention in the regression literature $( \mathbf { e . g . }$ , Hosmer Jr et al. [2013]), mapping R to $[ 0 , \infty )$ . The latent process $\{ \alpha _ { t } \} _ { t = 0 } ^ { T }$ is autoregressive, where $\mu _ { 0 }$ governs the marginal mean and $\theta _ { 0 }$ controls temporal persistence. For integrable innovations, the stationary mean is $\widetilde { \mu _ { 0 } + \mathbb { E } [ \varepsilon _ { 1 } ] / ( 1 - \underline { { \theta } } _ { 0 } ) }$ ; thus $\mu _ { 0 }$ is a location parameter and equals that mean for centered innovations. As a result, $\{ \dot { G } _ { t } \} _ { t = 1 } ^ { T }$ exhibits temporal dependence, which is intended to better capture salient features of real-world network data.

Remark 2.2. For the network sizes $n _ { t }$ , we treat them as a triangular array $n _ { t , T }$ . For instance, in Assumption 4.7, we explicitly write $n _ { t , T }$ . When there is no ambiguity, we omit the subscript $T .$ . The sizes $n _ { t } = | V ( G _ { t } )$ | are observed and treated as fixed inputs to estimation. $n _ { t }$ depends on t, indicating a size-varying network sequence. Moreover, as $T$ grows, $n _ { t }$ can either remain bounded or diverge. For more complex cases where $n _ { t }$ exhibits randomness, we leave it for future work.

Remark 2.3. In the sparse autoregressive Erdos-Rényi networks, the graph ˝ $G _ { t }$ may be disconnected due to the ultra-sparse regime imposed. Nevertheless, as the network grows large, a giant connected component containing a substantial fraction of the nodes emerges with high probability, provided that $g ( \alpha _ { t } ) > 1$ . Specifically, if we denote by ρ the fraction of nodes contained in this giant component, we have that $\rho$ satisfies $\rho = 1 - \exp \big ( { - g ( \alpha _ { t } ) \rho } \big )$ (see, e.g., Durrett [2010, Theorem 2.3.2]). For example, when $g ( \alpha _ { t } ) = 5$ , the giant component contains approximately 99.33% of the nodes. Moreover, in real-world data, isolated nodes can naturally occur, such as papers without citations or websites without outgoing or incoming links, which aligns with the behavior predicted by the model.

Remark 2.4. When the innovation distribution $f _ { \varepsilon }$ contains unknown parameters (e.g., an unknown variance), it’s possible to extend our procedure to estimate them. However, for clarity and readability, we assume that $f _ { \varepsilon }$ is known in this paper. If the innovation distribution is completely unknown, a practical approach is to assume normality. The theoretical analysis of such quasi-likelihood methods is beyond the scope of this paper and left for future work. Known $g$ and $f _ { \varepsilon }$ determine the moment map. Unknown laws or node heterogeneity require additional identification conditions; the current guarantees concern the homogeneous model.

## 3 Asymptotic behavior of k-cycles

Statistical analysis of network data often relies on mapping a complex graph to a small set of informative summaries. There are several complementary perspectives. First, one may focus on global graph properties that capture macroscopic structure (e.g., degree-based features, clustering, connectivity, and related functionals) [Watts and Strogatz, 1998, Newman, 2003]. Second, one may pursue moment-based inference, where suitably chosen statistics are treated as empirical moments and parameters are identified and estimated via the method of moments [Hansen, 1982, Bickel et al., 2011b]. Third, one may use subgraph counts as a principled and tractable family of moments: counting small motifs provides a systematic way to characterize local dependence patterns and has played a central role in both network modeling and inference [Barbour, 1982, Rucinski, 1988]. ´

A substantial literature leverages counts of specific motifs for network analysis, including triads [Schank and Wagner, 2005], cliques [Finocchi et al., 2015], stars [Gonen et al., 2011], trees [Mao et al., 2024], bounded-degree motifs [Huang and Yang, 2025], and balanced subgraphs [Barak et al., 2019], among others. In this section, we investigate the asymptotic behavior of k-cycles $( k \geq 3 )$ in sparse autoregressive Erdos-Rényi networks, as defined in Definition 2.1. A ˝ k-cycle is a ring containing k nodes and k edges. There are several reasons for focusing on k-cycles: (i) Cycles are a specific class of subgraphs, and subgraph counts are the moments of a fundamental class of random networks (see, for example, Bickel et al. [2011a]), which have been continuously studied in the literature (see, for instance, Maugis et al. [2020], Shao et al. [2025], Bravo-Hermsdorff et al. [2023]). (ii) In sparse autoregressive Erdos-Rényi networks, due to sparsity, the number of subgraphs ˝ with more edges vanishes asymptotically. A motif with v vertices and e edges has expected count $O ( n _ { t } ^ { v - e } )$ under bounded activity. Cycles have $v = e$ , so their counts need no size normalization. Therefore, k-cycles serve as the primary objects of our study. In Section 4, we employ these cycles for parameter estimation and statistical inference.

Throughout this paper, we impose the following assumptions on the sparse autoregressive Erdos-Rényi ˝ networks.

**Assumption 3.1.** Assume that $\left( \mathrm{i} \right) \mathbb{E} \left| \alpha_{0} \right| < \infty, \mathbb{E} \left| \varepsilon_{1} \right| < \infty, \left( \mathrm{ii} \right) g(x)$ is L-lipschitz, i.e., there exists a constant $L > 0$ such that $| g ( x ) - g ( y ) | \leq L | x - y |$ for all $x , y \in \mathbb { R }$

Assumption 3.1 is mild. Part (i) only requires finite first moments for the initial value and innovations, and thus still allows for heavy-tailed behavior. Part (ii) imposes a standard smoothness condition on the link function $g ,$ which is satisfied by many popular choices in the literature such as logistic and probit links.

## 3.1 Stationarity

A process is (weakly) stationary if its first two moments (mean and autocovariance) are invariant over time, and it is strictly stationary if all finite-dimensional distributions are invariant under time shifts. In our setting, the latent process $\{ \alpha _ { t } \} _ { t \geq 0 }$ follows the AR(1) recursion $\alpha _ { t } - \mu _ { 0 } = \theta _ { 0 } ( \alpha _ { t - 1 } - \mu _ { 0 } ) + \varepsilon _ { t }$ in Definition 2.1. Under Assumption 3.1 and $| \theta _ { 0 } | < 1$ , this recursion defines a time-homogeneous Markov chain that is geometrically ergodic and admits a unique invariant (stationary) distribution, denoted by $\pi _ { \mu _ { 0 } , \theta _ { 0 } }$ (see, e.g., Meyn and Tweedie [1992]). Consequently, if $\alpha _ { 0 }   \sim   \pi _ { \mu _ { 0 } , \theta _ { 0 } }$ , then $\alpha _ { t } \sim \pi _ { \mu _ { 0 } , \theta _ { 0 } }$ for all t. Moreover, under mild regularity on the innovations, the invariant measure $\pi _ { \mu _ { 0 } , \theta _ { 0 } }$ is absolutely continuous with respect to the Lebesgue measure. Let $f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } }$ denote the density of $\pi _ { \mu _ { 0 } , \theta _ { 0 } }$ . Let $\{ \alpha _ { t } ^ { * } \} _ { t \geq 0 }$ be the stationary version of $\{ \alpha _ { t } \} _ { t \geq 0 }$ where the initial value $\alpha _ { 0 } ^ { * } \sim f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } .$ Let $\{ G _ { t } ^ { * } \} _ { t \geq 1 }$ be the sparse autoregressive Erdos-Rényi networks based on ˝ $\{ \alpha _ { t } ^ { * } \} _ { t \geq 0 }$ , and $N _ { k } ^ { * } ( t )$ be the number of k-cycle in $G _ { t } ^ { * }$ . We present some properties of $N _ { k } ^ { * } ( t )$ in Lemma 3.2. We denote $g ^ { k } ( x ) = ( g ( x ) ) ^ { k }$ throughout the paper.

**Lemma 3.2.** Under Assumption 3.1, for any fixed integer $t \geq 1 , k \geq 3 ,$ , and $m \geq 0 ,$ , each of the following four quantities is of order $\mathring { O ( n _ { t } ^ { - 1 } ) }$

$$
\begin{aligned} { } & { { } \left| \mathbb { P } \left[ N _ { k } ^ { * } ( t ) = m \right] - \mathbb { E } \left[ \operatorname { e x p } \Big ( - \frac { g ^ { k } ( \alpha _ { 0 } ^ { * } ) } { 2 k } \Big ) \frac { \big ( \frac { g ^ { k } ( \alpha _ { 0 } ^ { * } ) } { 2 k } \big ) ^ { m } } { m ! } \right] \right| , \left| \mathbb { E } \left[ N _ { k } ^ { * } ( t ) \right] - \mathbb { E } \left[ \frac { g ^ { k } ( \alpha _ { 0 } ^ { * } ) } { 2 k } \right] \right| , } \\ { } & { { } \left| \operatorname { V a r } ( N _ { k } ^ { * } ( t ) ) - \mathbb { E } \left[ \frac { g ^ { k } ( \alpha _ { 0 } ^ { * } ) } { 2 k } \right] - \operatorname { V a r } \Bigl ( \frac { g ^ { k } ( \alpha _ { 0 } ^ { * } ) } { 2 k } \Bigr ) \right| , \left| \operatorname { C o v } ( N _ { k _ { 1 } } ^ { * } ( t ) , N _ { k _ { 2 } } ^ { * } ( t ) ) - \operatorname { C o v } \left( \frac { g ^ { k _ { 1 } } ( \alpha _ { 0 } ^ { * } ) } { 2 k _ { 1 } } , \frac { g ^ { k _ { 2 } } ( \alpha _ { 0 } ^ { * } ) } { 2 k _ { 2 } } \right) \right| . } \\ \end{aligned}\tag{2}
$$

Lemma 3.2 provides the asymptotic behavior of the number of k-cycles $N _ { k } ^ { * } ( t )$ , at a fixed time as the network size grows. Notably, the covariance structure in (2) differs significantly from that in the Erdos-Rényi network. In an Erd ˝ os-Rényi graph, by Corollary 4.9 in Bollobás  ˝ $[ 2 0 0 1 ] ,   N _ { k _ { 1 } } ^ { * } ( t )$ and $N _ { k _ { 2 } } ^ { * } ( t )$ are asymptotically independent for distinct values of $k _ { 1 }$ and $k _ { 2 }$ . In contrast, correlations persist in our model unless the link function $g$ is chosen in a particularly specific way. For the temporal properties of $N _ { k } ^ { * } ( t )$ as a time series, we present some crucial properties in Lemma 3.3.

**Lemma 3.3.** Under Assumption 3.1, for any fixed $k \geq 3 ,$ the sequence $\{ N _ { k } ^ { * } ( t ) \} _ { t \geq 1 }$ is strongly mixing [Rosenblatt, 1956] with geometrically-decaying mixing coefficients. Moreover, as $T \to \infty$

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 1 } ^ { T } ( N _ { k } ^ { * } ( t ) - \mathbb { E } N _ { k } ^ { * } ( t ) ) \stackrel { a . s . } { \to } 0 , } \\ { \frac { \sum _ { t = 1 } ^ { T } ( N _ { k } ^ { * } ( t ) - \mathbb { E } N _ { k } ^ { * } ( t ) ) } { \sqrt { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } ( N _ { k } ^ { * } ( t ) - \mathbb { E } N _ { k } ^ { * } ( t ) ) \right) } } \stackrel { d } { \to } } & { { } N ( 0 , 1 ) . } \\ \end{aligned}
$$

Lemma 3.3 shows that $\{ N _ { k } ^ { * } ( t ) \} _ { t \geq 1 }$ satisfies the law of large numbers and the central limit theorem. We emphasize that Lemma $3 . 3$ holds without any assumption on the network size $n _ { t }$ . We allow $n _ { t }$ to be either bounded or diverging as $T \to \infty$ . Additionally, when $n _ { t }$ varies across time, $\{ N _ { k } ^ { * } ( t ) \} _ { t \geq 1 }$ is nonstationary. For fixed sizes and stationary initialization, a stationary mixing CLT suffices when the long-run variance is positive. Varying sizes change the count distributions even then, requiring uniform moment and covariance bounds in the nonstationary CLT of Lemma G.2.

## 3.2 Geometric ergodicity

Let us return to the process $\{ N _ { k } ( t ) \} _ { t \geq 1 } ( k \geq 3 )$ itself. It is typically nonstationary because: $\mathbf { ( i ) } \; n _ { t }$ may vary over time, and (ii) the distribution of the initial value $\alpha _ { 0 }$ may not be equal to the stationary distribution. However, we can prove that, the moments of $N _ { k } ( t )$ and $N _ { k } ^ { * } ( t )$ become increasingly close as t grows large, with a geometric convergence rate.

**Lemma 3.4.** Under Assumption 3.1, for any integers $k \geq 3$ and any $m \geq 1$ , there exist constants $C _ { m } > 0$ and $0 < \rho _ { m } < 1$ , which depend on $m ,$ such that for all $t \geq 1$

$$
| \mathbb { E } ( N _ { k } ( t ) ) ^ { m } - \mathbb { E } ( N _ { k } ^ { * } ( t ) ) ^ { m } | \leq C _ { m } \rho _ { m } ^ { t }
$$

Furthermore, for $k _ { 1 } \neq k _ { 2 } \geq 3 ,$

$$
\left| \operatorname { C o v } \left( N _ { k _ { 1 } } ( t ) , N _ { k _ { 2 } } ( t ) \right) - \operatorname { C o v } \left( N _ { k _ { 1 } } ^ { * } ( t ) , N _ { k _ { 2 } } ^ { * } ( t ) \right) \right| \leq C _ { 0 } \rho _ { 0 } ^ { t }
$$

for some constants $C _ { 0 } > 0 , 0 < \rho _ { 0 } < 1$ and all $t \geq 1 .$

Lemma 3.4 is a non-asymptotic result, and it does not require any divergence of t or $n _ { t }$ . The constant $\rho _ { m } \in ( 0 , 1 )$ demonstrates that the moments of $N _ { k } \bar { ( t ) }$ and $\dot { N } _ { k } ^ { * } ( t )$ converge at a geometric rate. Additionally, similar to Lemma 3.3, $\{ N _ { k } ( t ) \} _ { t \geq 1 }$ admits the law of large numbers and the central limit theorem.

**Lemma 3.5.** $\mathit { I f } \: N _ { k } ^ { * } ( t )$ in Lemma 3.3 is replaced by $N _ { k } ( t )$ , all conclusions of Lemma 3.3 still hold.

Lemma 3.5 serves as a cornerstone for establishing the statistical properties of the parameter estimators in Section 4. We remark that we impose no assumptions on the behavior of $\{ n _ { t } \} _ { t \geq 1 }$

## 4 Statictical estimation and inference

There are two parameters, $\mu$ and $\theta ,$ in the model, with the true values being $\mu _ { 0 } , \theta _ { 0 }$ . In this section, we discuss methods for estimating these parameters and propose the asymptotic properties of the estimators.

## 4.1 Parameter estimation

To estimate the parameters $\mu , \theta ,$ we adopt a method-of-moments approach (see, for example, Bickel et al. [2011a]). Specifically, we consider counting simple cycles (triangles and squares). Let $N _ { 3 } ( t ) , N _ { 4 } ( t )$ denote the numbers of triangles and squares in the network $G _ { t } ,$ , respectively. Under the ultra-sparse scaling $p _ { t } \asymp 1 / n _ { t }$ , these subgraph counts stables, i.e., supt m $\widetilde { \operatorname { a x } _ { k = 3 , 4 } N _ { k } ( t ) } = O _ { p } ( 1 )$ Moreover, by $( 1 ) , N _ { i } ( t )$ and $N _ { j } ( t ^ { \prime } )$ are dependent for any $1 \leq t , t ^ { \prime } \leq \vec { T , i } , j \in \{ 3 , 4 \}$

Following the principle of the method of moments, we define the estimators $( \hat { \mu } , \hat { \theta } )$ as the solution to the system of equations with respect to $( \mu , \theta )$ , provided that a unique solution exists:

$$
\begin{cases} { f _ { 1 } ( \mu , \theta ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , } \\ { f _ { 2 } ( \mu , \theta ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) , } \\ \end{cases}\tag{3}
$$

where

$$
f _ { 1 } ( \mu , \theta ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t } ^ { 3 } } \left( \begin{matrix} { n _ { t } } \\ { 3 } \\ \end{matrix} \right) \int _ { \mathbb { R } ^ { t + 1 } } g ^ { 3 } ( x _ { t } ) f _ { \alpha _ { 0 } } ( x _ { 0 } ) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu ) \prod _ { i = 0 } ^ { t } d x _ { i } ,\tag{4}
$$

$$
f _ { 2 } ( \mu , \theta ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { 3 } { n _ { t } ^ { 4 } } \left( \begin{matrix} { n _ { t } } \\ { 4 } \\ \end{matrix} \right) \int _ { \mathbb { R } ^ { t + 1 } } g ^ { 4 } ( x _ { t } ) f _ { \alpha _ { 0 } } ( x _ { 0 } ) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu ) \prod _ { i = 0 } ^ { t } d x _ { i } .\tag{5}
$$

We note that $\begin{array} { l } { f _ { k } ( \mu _ { 0 } , \theta _ { 0 } ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } \left[ N _ { k + 2 } ( t ) \right] , k = 1 , 2 , } \\ \end{array}$ , which implies that equation (4) represents a typical moment estimation approach. Triangles and squares provide two moments involving $g ^ { 3 }$ and $g ^ { 4 } .$ , whereas the time average of the mean degree alone supplies one equation. Other normalized or lagged moments could also be used. The observed sizes enter through the exact factors in (4) and (5). Example 4.1. Let $g(x) = 4e^{-x}, \alpha_0 = 0, f_{\varepsilon}(x) = e^{-x} \mathbf{1}_{\{x > 0\}}$ . In this case, both $f _ { 1 } , f _ { 2 }$ have closed forms as follows

$$
f _ { 1 } ( \mu , \theta ) = \frac { 6 4 } { T } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t } ^ { 3 } } \left( \begin{matrix} { n _ { t } } \\ { 3 } \\ \end{matrix} \right) \frac { \operatorname { e x p } \left( - 3 \mu ( 1 - \theta ^ { t } ) \right) } { \prod _ { i = 1 } ^ { t } ( 1 + 3 \theta ^ { i - 1 } ) } ,
$$

$$
f _ { 2 } ( \mu , \theta ) = \frac { 7 6 8 } { T } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t } ^ { 4 } } \left( \begin{matrix} { n _ { t } } \\ { 4 } \\ \end{matrix} \right) \frac { \operatorname { e x p } \left( - 4 \mu ( 1 - \theta ^ { t } ) \right) } { \prod _ { i = 1 } ^ { t } ( 1 + 4 \theta ^ { i - 1 } ) } .
$$

Then we can solve the resulting system of equations by standard numerical methods (e.g., the quasi-Newton algorithm [Bonnans et al., 2006]) and obtain the estimators $( \hat { \mu } , \hat { \theta } )$ The bounded counterpart $g ( x ) \stackrel { \smile } { = } \operatorname* { m i n } \{ \bar { 4 } e ^ { - x } , 5 0 \}$ is Lipschitz and preserves these formulas for $0 \leq \theta < 1$ and $\mu \geq - \log ( 5 0 / 4 )$ , since the cap is inactive on the latent support. Outside this parameter range, the capped moments require direct evaluation.

Remark 4.2 (Maximum likelihood estimator). For autoregressive Erdos-Rényi networks, it is possible ˝ to derive the maximum likelihood estimator of $( \mu , \theta )$ under specific distributional assumptions on $f _ { \alpha }$ and $f _ { \varepsilon }$ (for example, when $\alpha _ { 0 } = 0 \; \mathrm { a n d } \; \varepsilon _ { t } \sim \mathcal { N } ( 0 , 1 ) )$ . However, in more general settings the maximum likelihood estimator may fail to exist or be ill-posed. Moreover, the method-of-moments approach admits a natural extension to more complex network structures, where likelihood-based estimation becomes substantially more challenging. Therefore, we adopt a method-of-moments framework in this paper for more unified and tractable analysis.

## 4.2 Theoretical results

In this section, we propose theoretical results for the estimator $( \hat { \mu } , \hat { \theta } )$ . To ensure that $( \hat { \mu } , \hat { \theta } )$ solved from (3) is well defined, we impose the assumption on the Jacobian matrix.

**Assumption 4.3.** There exists a constant $T _ { 0 }   >   0$ such that for all $T > T _ { 0 }$ , the Jacobian matrix $\bar{J(\mu,\theta)\; of \;(f_1,f_2)}$ with respect to $( \mu , \theta )$ (defined in Section C of the appendix) is nonsingular at the true parameter value $( \mu _ { 0 } , \theta _ { 0 } )$ , that is, $\widehat { \operatorname* { i n f } } _ { T > T _ { 0 } } | \operatorname* { d e t } J ( \mu _ { 0 } , \theta _ { 0 } ) | > 0$

We note that Assumption 4.3 is mild, since it only requires the Jacobian determinant to be nonzero at the true parameter value, which often holds almost everywhere in the parameter space of $( \mu , \theta )$

Remark 4.4. If we further assume that Assumption 4.7(iii) holds, then a sufficient condition for Assumption 3.1 is

$$
\begin{array} { l } { \displaystyle \left( \int _ { \mathbb { R } } g ^ { 3 } ( x ) \frac { \partial f _ { \pi _ { \mu , \theta } } ( x ) } { \partial \mu } d x \right) \left( \int _ { \mathbb { R } } g ^ { 4 } ( x ) \frac { \partial f _ { \pi _ { \mu , \theta } } } { \partial \theta } d x \right) } \\ { \displaystyle - \left( \int _ { \mathbb { R } } g ^ { 3 } ( x ) \frac { \partial f _ { \pi _ { \mu , \theta } } } { \partial \theta } d x \right) \left( \int _ { \mathbb { R } } g ^ { 4 } ( x ) \frac { \partial f _ { \pi _ { \mu , \theta } } } { \partial \mu } d x \right) \bigg | _ { \mu _ { 0 } , \theta _ { 0 } } \neq 0 . } \\ \end{array}\tag{6}
$$

We illustrate the mildness of this condition with an example. Consider $g ( x ) = 4 ( e ^ { - x ^ { 2 } } + 1 )$ and $\begin{array} { r } { f _ { \varepsilon } ( x ) = \frac { 1 } { \sqrt { 2 \pi } } e ^ { - x ^ { 2 } / 2 } } \end{array}$ . In this case, the set of $( \mu , \theta )$ values that make (6) equal to zero has Lebesgue measure zero.

**Theorem 4.5.** Under Assumption 3.1 and Assumption 4.3, there exists a constant $C _ { 1 } > 0$ such that when $T > C _ { 1 }$ , the system of equations in (3) has a unique solution.

Theorem 4.5 guarantees the existence and uniqueness of our estimator $( { \hat { \mu } } , { \hat { \theta } } ) ,$ paving the way for further results on its consistency and asymptotic distribution. The implicit function theorem and the almost sure behavior of the number of cycles play a crucial role in the proof of Theorem 4.5. Intuitively, the right-hand side of (3) converges almost surely to its expectation, and the implicit function theorem ensures that the solution to the equation is unique when the right-hand-side is close to its mean. The uniqueness is local, and subsequent results concern the unique root near $( \mu _ { 0 } , \theta _ { 0 } )$ almost surely for sufficiently large $T .$ For a neighborhood independent of $T$ , we assume uniformly bounded inverse Jacobians and local equicontinuity of the Jacobians. For a detailed proof, we refer to Section F in the appendix. Among numerical roots, one may select the candidate whose predicted average five-cycle count is closest to the observed average, though this does not establish global identification.

We now propose the strong consistency of $( \hat { \mu } , \hat { \theta } )$

**Theorem 4.6.** Under Assumption 3.1 and Assumption $4 . 3 ,$ as $T \to \infty$ , we have $( \hat { \mu } , \hat { \theta } ) \to ( \mu _ { 0 } , \theta _ { 0 } )$ almost surely.

We emphasize that Theorem 4.6 imposes no restrictions on $n _ { t }$ . It can remain bounded or diverge as T increases, which broadens the applicability of our results.

We now consider the asymptotic distribution of $( \hat { \mu } , \hat { \theta } )$ , where $n _ { t }$ can, in principle, be either bounded or diverging. However, to obtain a simpler expression for the asymptotic variance, we assume that $n _ { t }$ exhibits mild divergence. In addition, we impose some technical conditions as in Assumption 4.7.

**Assumption 4.7.** Assume that:

$\begin{array} { r } { \mathrm { ( i ) } \: \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t , T } } \rightarrow 0 } \end{array}$ as $T \to \infty$ (recall Remark 2.2, where $n _ { t }$ is defined as the triangular array $n _ { t , T } )$ (ii) There exist constants $T _ { 0 } > 0 , M > 0$ , and an open set $U \subset \mathbb { R } ^ { 2 }$ such that $( \mu _ { 0 } , \theta _ { 0 } ) \in U$ and, for each $k \in \{ 1 , 2 \}$ , the function $f _ { k } ( \mu , \theta )$ defined in (11) and (12) is twice continuously differentiable on $U$ and

$$
\operatorname* { m a x } _ { k = 1 , 2 } \operatorname* { s u p } _ { T \geq T _ { 0 } } \left( \left| \frac { \partial ^ { 2 } f _ { k } } { \partial \mu ^ { 2 } } \right| \vee \left| \frac { \partial ^ { 2 } f _ { k } } { \partial \mu \partial \theta } \right| \vee \left| \frac { \partial ^ { 2 } f _ { k } } { \partial \theta ^ { 2 } } \right| \right) \Big | _ { x _ { 1 } , x _ { 2 } } < M
$$

for all $( x _ { 1 } , x _ { 2 } ) \in U$ . (iii) The innovation density $f _ { \varepsilon }$ is differentiable and the score $s ( x ) = \partial _ { x } \log f _ { \varepsilon } ( x )$ exists. Moreover, for any $( \mu , \theta ) \in U$

$$
\mathbb { E } _ { \mu , \theta } \big | s ( \varepsilon _ { 1 } ) \big | < \infty , \mathrm { a n d } \sum _ { k \geq 1 } \Big | \mathrm { C o v } _ { \pi _ { \mu , \theta } } \big ( h ( \alpha _ { 0 } ) ,   s ( \varepsilon _ { k } ) \big ) \Big | < \infty .
$$

for any bounded measurable function $h ( x )$

Assumption 4.7(i) is essential for applying the Toeplitz theorem, ensuring the existence of the relevant limits in the proof of Theorem 4.8 and yielding a simple, tractable form for these limits. Note that it is weaker than lim $\begin{array} { r } { \underset { T \rightarrow \infty } { \operatorname* { i n f } } \operatorname* { i n f } _ { t \leq T } \frac { 1 } { n _ { t , T } } = \overset { \bullet } { 0 } } \end{array}$ . Assumptions 4.7(ii) and (iii) are standard in the context of asymptotic analysis. Specifically, Assumption 4.7(ii) guarantees that the Taylor expansions used in deriving the asymptotic distribution are valid and that the remainder terms are properly controlled. Assumption 4.7(iii) is essential for justifying the derivation of the score function in the proof. We note that conditions on $f _ { \varepsilon }$ are both necessary and common when deriving asymptotic distributions. Even in the i.i.d. case, where the estimators are based on i.i.d. samples, similar conditions are often imposed to obtain the asymptotic distribution of estimators (e.g., see Hogg et al. [2013, Chapter 6] for maximum likelihood estimation). Moreover, we mention that Lemma 3.5 does not require Assumption 4.7.

**Theorem 4.8.** Under Definition 2.1, Assumption 3.1, 4.3, 4.7, we have as $T \to \infty ,$

$$
\sqrt { T } \left( \begin{matrix} { \hat { \mu } - \mu _ { 0 } } \\ { \hat { \sigma } - \sigma _ { 0 } } \\ \end{matrix} \right) \overset { d } { \to } N \left( \underset {} { 0 , J _ { \operatorname* { l i m } } ^ { - 1 } } { \Sigma _ { \operatorname* { l i m } } } J _ { \operatorname* { l i m } } ^ { - 1 } \right) ,\tag{7}
$$

where

$$
J _ { \operatorname* { l i m } } = \left( \begin{matrix} { \int _ { \mathbb { R } } \frac { g ^ { 3 } ( x ) } { 6 } \frac { \partial } { \partial \mu } f _ { \pi _ { \mu , \theta } } ( x ) d x \quad \int _ { \mathbb { R } } \frac { g ^ { 3 } ( x ) } { 6 } \frac { \partial } { \partial \theta } f _ { \pi _ { \mu , \theta } } ( x ) d x } \\ { \int _ { \mathbb { R } } \frac { g ^ { 4 } ( x ) } { 8 } \frac { \partial } { \partial \mu } f _ { \pi _ { \mu , \theta } } ( x ) d x \quad \int _ { \mathbb { R } } \frac { g ^ { 4 } ( x ) } { 8 } \frac { \partial } { \partial \theta } f _ { \pi _ { \mu , \theta } } ( x ) d x } \\ \end{matrix} \right) \bigg | _ { \mu _ { 0 } , \theta _ { 0 } } ,
$$

$$
\Sigma _ { \operatorname* { l i m } } = \left( \begin{matrix} { \Sigma _ { 1 1 } } & { \Sigma _ { 1 2 } } \\ { \Sigma _ { 1 2 } } & { \Sigma _ { 2 2 } } \\ \end{matrix} \right) , \Sigma _ { 1 1 } = \frac { 1 } { 3 6 } \left( \gamma _ { 0 } ^ { 3 , 3 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 3 , 3 } \right) ,
$$

$$
\Sigma _ { 1 2 } = \frac { 1 } { 4 8 } \left( \gamma _ { 0 } ^ { 3 , 4 } + \sum _ { k = 1 } ^ { \infty } ( \gamma _ { k } ^ { 3 , 4 } + \gamma _ { k } ^ { 4 , 3 } ) \right) , \Sigma _ { 2 2 } = \frac { 1 } { 6 4 } \left( \gamma _ { 0 } ^ { 4 , 4 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 4 , 4 } \right) ,
$$

and $\gamma _ { k } ^ { i , j } = \mathrm { C o v } ( g ^ { i } ( \alpha _ { 0 } ^ { * } ) , g ^ { j } ( \alpha _ { k } ^ { * } ) )$

We assume that $J _ { \mathrm { l i m } }$ and $\Sigma _ { \mathrm { l i m } }$ are positive definite throughout the paper. This is a standard non-degeneracy assumption ensuring that the limiting information and the asymptotic covariance are invertible, so the parameters are estimable with non-zero asymptotic variance. In Theorem $4 . 8 ,$ the asymptotic variance, $J _ { \mathrm { l i m } } ^ { - 1 } \Sigma _ { \mathrm { l i m } } J _ { \mathrm { l i m } } ^ { - 1 }$ , depends on $\mu _ { 0 }$ and $\theta _ { 0 }$ . First, in $J _ { \mathrm { l i m } }$ , the partial derivatives of the stationary density $f _ { \pi _ { \mu , \theta } }$ depends on $\mu _ { 0 }$ and $\theta _ { 0 }$ . Second, $\Sigma _ { \mathrm { l i m } }$ also depends on $\mu _ { 0 }$ and $\theta _ { 0 }$ , since the covariances in the stationary version are functions of these parameters. We note that the limiting distribution does not depend on $f _ { \alpha }$ , reflecting the flexibility of our model with respect to the initial state.

In Section 4.3, we propose a simulation-based method to estimate the asymptotic variance, which in turn allows statistical inference. Specifically, let $\hat { \Xi } = \hat { J } _ { \mathrm { l i m } } ^ { - 1 } \hat { \Sigma } _ { \mathrm { l i m } } \hat { J } _ { \mathrm { l i m } } ^ { - 1 }$ be the estimator returned by Algorithm 2 in Section 4.3. Then the 95% confidence region for $( \mu , \theta )$ is given by

$$
\left\{ ( \mu , \theta ) : \left( \begin{matrix} { \mu - \hat { \mu } } \\ { \theta - \hat { \theta } } \\ \end{matrix} \right) ^ { \top } \hat { \Xi } ^ { - 1 } \left( \begin{matrix} { \mu - \hat { \mu } } \\ { \theta - \hat { \theta } } \\ \end{matrix} \right) \leq \chi _ { 2 , 0 . 9 5 } ^ { 2 } \right\} ,\tag{8}
$$

where $\chi _ { 2 , 0 . 9 5 } ^ { 2 }$ is the 95% quantile of the chi-square distribution with 2 degrees of freedom.

## 4.3 Variance estimation

In (7), the asymptotic variance $J _ { \mathrm { l i m } } ^ { - 1 } \Sigma _ { \mathrm { l i m } } J _ { \mathrm { l i m } } ^ { - 1 }$ depends on the unknown true values $( \mu _ { 0 } , \theta _ { 0 } )$ . In this section, we propose a simulation-based plug-in approach to estimate the asymptotic variance. For $\Sigma _ { \mathrm { l i m } }$ , we simulate an $\mathbf { A R } ( 1 )$ time series using $( \hat { \mu } , \hat { \theta } )$ as parameters and calculate the sample autoregressive covariance of the simulated series after a burn-in period. For $J _ { \mathrm { l i m } } ,$ by Lemma G.7, we have for any $k \in \{ 3 , 4 \} , \xi \in \{ \mu , \theta \}$

$$
\begin{aligned} { \frac { \partial } { \partial \xi } \int g ^ { k } ( x ) f _ { \pi _ { \mu , \theta } } ( x ) d x = } & { { } \sum _ { k = 1 } ^ { \infty } \mathbb { E } \left( g ^ { k } ( \alpha _ { k } ^ { * } ) \frac { \partial } { \partial \xi } S ( \mu , \theta ) \right) , } \\ \end{aligned}\tag{9}
$$

where $S ( \mu , \theta ) = \log f _ { \varepsilon } ( \alpha _ { 1 } ^ { * } - \mu - \theta ( \alpha _ { 0 } ^ { * } - \mu ) )$ . (9) can be intuitively understood as follows. A change in the parameter µ (or θ) affects the transition from $\alpha _ { 0 } ^ { * }$ to $\alpha _ { 1 } ^ { * }$ , and this effect propagates along the chain over time. The contribution of each future step k is captured by the covariance between $g ^ { k } ( \alpha _ { k } ^ { * } )$ and the transition score. Therefore, the total effect is the summation over the entire trajectory. Based on (9), we can simulate an AR(1) time series using the parameter estimates $( \hat { \mu } , \hat { \theta } )$ and compute the corresponding sample analogues of (9). Then we obtain an estimate of $J _ { \mathrm { l i m } }$ . We summarize the procedure for variance estimation in Algorithm 2 in Appendix B.

In Algorithm 2, we generate a long AR(1) sequence using the estimated parameters $( \hat { \mu } , \hat { \theta } )$ to estimate $\Sigma _ { \mathrm { l i m } }$ and $J _ { \mathrm { l i m } } .$ As $B _ { 1 } \to \infty$ , it can be shown that the resulting variance estimator is consistent. The computational complexity is $O ( B _ { 1 } ^ { 2 } )$ due to the double summations over the simulated sequence.

## 5 Numerical evaluation

In this section, we validate the results of Section 4 through simulation and a real data application. We simulate $T$ networks according to Definition 2.1 and compute the estimators $( \hat { \mu } , \hat { \theta } )$ following Section 4. To count the numbers of triangles and squares, we use the formulas in Alon et al. [1997]. We consider a unified simulation framework given by $n _ { t } = ( 1 0 + \pi [ t ] ) \lfloor \sqrt { T } \rfloor$ where $\pi [ k ]$ denotes the k-th digit of π with $g(x) = \min\{4e^{-x},50\}, \alpha_{0} = \dot{0},$ and $f _ { \varepsilon } ( x ) = e ^ { - x } \mathbf { 1 } _ { \{ x > 0 \} }$ This design reflects key features of temporal network data, including sparse connectivity, time-varying network size, unlabeled nodes, and temporal dependence. Within this framework, we vary the parameter pair $( \mu _ { 0 } , \theta _ { 0 } )$ over (−0.5, 0), (−0.5, 0.5), (0, 0), (0, 0.1), (0, 0.3), and (0.1, 0.1), and let $T$ range from 100 to 600.

Table 1 summarizes the estimation accuracy under two representative parameter settings. Both $\left| \hat { \mu } - \mu _ { 0 } \right|$ and $| \hat { \theta } - \theta _ { 0 } |$ decrease as $T$ increases, and the empirical standard deviations also shrink with $T ,$ which is consistent with the strong consistency in Theorem 4.6. Additional experimental results for other parameter configurations, including computational costs, are deferred to Appendix H due to page limits.

Table 1: Estimation results under two representative settings. Each entry reports the absolute empirical bias with standard deviation in parentheses based on 200 repetitions.

|  | (µ<sub>0</sub>,θ<sub>0</sub>) = | (0.1,0.1) | (µ<sub>0</sub>,θ<sub>0</sub>) | = (0,0.3) |
| --- | --- | --- | --- | --- |
| T | \|µˆ - µ<sub>0</sub>\| (sd) | \|<sub>θ</sub>ˆ- <sub>θ</sub>0\| (sd) | \|µˆ - µ<sub>0</sub>\| (sd) | \|<sub>θ</sub>ˆ- <sub>θ</sub>0\| (sd) |
| 100 | 0.063 (0.241) | 0.033 (0.187) | 0.045 (0.353) | 0.025 (0.226) |
| 200 | 0.065 (0.210) | 0.046 (0.180) | 0.015 (0.277) | 0.030 (0.200) |
| 400 | 0.046 (0.162) | 0.033 (0.141) | 0.006 (0.216) | 0.024 (0.163) |
| 500 | 0.031 (0.136) | 0.027 (0.126) | 0.010 (0.196) | 0.014 (0.148) |
| 600 | 0.018 (0.129) | 0.015 (0.123) | 0.002 (0.174) | 0.019 (0.133) |

We further examine the statistical inference procedures enabled by (8) and the plug-in variance estimator in Section 4.3. We consider a natural diagnostic benchmark model given by $H _ { 0 } : ( \mu _ { 0 } , \theta _ { 0 } ) =$ (0, 0), under which the latent process (1) reduces to a white-noise setting. Inference is conducted by the confidence region (8), with the null rejected when (0, 0) is not contained in the confidence region.

Figure 1 (left panel) shows that the empirical coverage of the proposed 95% confidence region evaluated at $( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 , 0 )$ approaches the nominal level as $T$ increases, supporting Theorem 4.8 and the validity of Section 4.3. Figure 1 (right panel) reports the rejection probabilities of the resulting test under a range of alternatives. As the sample size $\dot { T }$ and the departure from the null hypothesis increase, the rejection probability (power) improves accordingly, while the type I error is controlled at the nominal significance level. Additional power results for other parameter configurations are deferred to Appendix H.

Consequently, the confidence region (8) can be directly used as a diagnostic tool for white-noise or model adequacy testing, while simultaneously providing joint uncertainty quantification for our estimation of $( \mu _ { 0 } , \theta _ { 0 } )$ . We further apply this diagnostic to Enron email dataset [Klimt and Yang, 2004], and find clear evidence against the white-noise specification (p-values $< 0 . 0 0 1 )$ , indicating significant temporal dependence in communication activity. For more details, we refer to Appendix H.

![](images/page_9_chart_0.jpg)

![](images/page_9_chart_1.jpg)

Figure 1: Left: Empirical coverage of the proposed 95% confidence region as a function of the sample size T. The dotted line indicates the nominal level $9 5 \%$ , and the shaded band represents binomial simulation uncertainty. Right: Rejection ratio (power) of the test $H _ { 0 } : ( \mu _ { 0 } , \theta _ { 0 } ) \doteq ( 0 , 0 )$ Darker gray curves correspond to larger departures from the null hypothesis.

## 6 Conclusion

In this paper, we propose sparse autoregressive Erdos-Rényi networks to model ultra-sparse, size- ˝ varying, and dependent dynamic networks. We establish asymptotic properties of k-cycle counts and develop parameter estimation procedures with theoretical guarantees. The proposed methods are further validated through extensive simulations and a real data analysis.

There are several directions for future work. It would be interesting to study robustness of the estimators when $f _ { \varepsilon }$ is unknown or when the model is mis-specified, and to develop adaptive or semi-parametric variants with provable guarantees. Moreover, extending the proposed principles to stochastic block models—allowing for time-varying communities and block-dependent dynamics—appears promising. Finally, exploring phase transitions across different sparsity regimes and understanding how sparsity impacts identifiability and inference remain important topics for future study. For stable $\mathbf { A R } ( p )$ dynamics, contraction of the corresponding vector recursion suggests extending the mixing arguments under suitable innovation regularity. Estimating its $p + 1$ parameters requires additional, generally lagged, moments, a Jacobian of full rank, and a new long-run covariance. Growing expected degrees require normalized cycle counts and a new analysis of overlapping cycles.

## Acknowledgements

Tianpai Luo is supported in part by the National Natural Science Foundation of China (grant nos. 72495122 and 72621003). Pengkun Yang is supported by National Key R&D Program of China 2024YFA1015800, Tsinghua University Dushi Program, and High Performance Computing Center, Tsinghua University. Weichi Wu is supported by is supported by the National Natural Science Foundation of China 12271287.

## References

Noga Alon, Raphael Yuster, and Uri Zwick. Finding and counting given length cycles. Algorithmica, 17(3):209–223, 1997.

Jiří Andel and Karel Hrach. On calculation of stationary density of autoregressive processes. ˇ Kybernetika, 36(3):311–319, 2000.

Richard Arratia, Larry Goldstein, and Louis Gordon. Poisson approximation and the chen-stein method. Statistical Science, pages 403–424, 1990.

Boaz Barak, Chi-Ning Chou, Zhixian Lei, Tselil Schramm, and Yueqi Sheng. (nearly) efficient algorithms for the graph matching problem on correlated random graphs. Advances in Neural Information Processing Systems, 32, 2019.

A. D. Barbour. Poisson convergence and random graphs. Mathematical Proceedings of the Cambridge Philosophical Society, 92(2):349–359, 1982.

Monika Bhattacharjee, Moulinath Banerjee, and George Michailidis. Change point estimation in a dynamic stochastic block model. Journal of Machine Learning Research, 21(107):1–59, 2020.

Peter J. Bickel, Aiyou Chen, and Elizaveta Levina. The method of moments and degree distributions for network models. The Annals of Statistics, 39(5):2280–2301, 2011a.

Peter J. Bickel, Aiyou Chen, and Elizaveta Levina. The method of moments and degree distributions for network models. The Annals of Statistics, 39(5):2280–2301, 2011b.

Béla Bollobás. Random Graphs, volume 73 of Cambridge Studies in Advanced Mathematics. Cambridge University Press, 2 edition, 2001.

J Frédéric Bonnans, J Charles Gilbert, Claude Lemaréchal, and Claudia A Sagastizábal. Numerical Optimization: Theoretical and Practical Aspects. Springer, 2006.

Gecia Bravo-Hermsdorff, Lee M Gunderson, Pierre-André Maugis, and Carey E Priebe. Quantifying network similarity using graph cumulants. Journal of Machine Learning Research, 24(187):1–27, 2023.

Anna Bykhovskaya. Time series approach to the evolution of networks: Prediction and estimation. Journal of Business & Economic Statistics, 41(1):170–183, 2022.

Paul Doukhan, Oleg Klesov, and Gabriel Lang. Rates of convergence in some slln under weak dependence conditions. Acta Scientiarum Mathematicarum, 76(3):683–695, 2010.

Daniele Durante and David B Dunson. Nonparametric bayes dynamic modelling of relational data. Biometrika, 101(4):883–898, 2014.

Rick Durrett. Random graph dynamics, volume 20. Cambridge university press, 2010.

Farida Enikeeva and Olga Klopp. Change-point detection in dynamic networks with missing links. Operations Research, 73(5):2417–2429, 2025.

Irene Finocchi, Marco Finocchi, and Emanuele G Fusco. Clique counting in mapreduce: Algorithms and experiments. Journal of Experimental Algorithmics (JEA), 20:1–20, 2015.

Nial Friel, Riccardo Rastelli, Jason Wyse, and Adrian E Raftery. Interlocking directorates in irish companies using a latent space model for bipartite networks. Proceedings of the National Academy of Sciences, 113(24):6629–6634, 2016.

Mira Gonen, Dana Ron, and Yuval Shavitt. Counting stars and other small subgraphs in sublinear-time. SIAM Journal on Discrete Mathematics, 25(3):1365–1411, 2011.

Peter Hall and Christopher C. Heyde. Martingale Limit Theory and Its Application. Academic Press, New York, 1980.

Lars Peter Hansen. Large sample properties of generalized method of moments estimators. Econometrica, 50(4):1029–1054, 1982.

Robert V Hogg, Joseph W McKean, Allen T Craig, et al. Introduction to Mathematical Statistics. Pearson Education India, 2013.

David W Hosmer Jr, Stanley Lemeshow, and Rodney X Sturdivant. Applied logistic regression. John Wiley & Sons, 2013.

Dong Huang and Pengkun Yang. Testing correlation in graphs by counting bounded degree motifs. arXiv preprint arXiv:2510.25289, 2025.

Binyan Jiang, Chenlei Leng, Ting Yan, Qiwei Yao, and Xinyang Yu. A two-way heterogeneity model for dynamic networks. arXiv preprint arXiv:2305.12643, 2023a.

Binyan Jiang, Jialiang Li, and Qiwei Yao. Autoregressive networks. Journal of Machine Learning Research, 24(227):1–69, 2023b.

Bomin Kim, Kevin H Lee, Lingzhou Xue, and Xiaoyue Niu. A review of dynamic network models with latent variables. Statistics Surveys, 12:105–135, 2018.

Bryan Klimt and Yiming Yang. The enron corpus: A new dataset for email classification research. In European conference on machine learning, pages 217–226. Springer, 2004.

Dániel Kondor, Márton Pósfai, István Csabai, and Gábor Vattay. Do the rich get richer? an empirical analysis of the bitcoin transaction network. PloS One, 9(2):e86197, 2014.

Gueorgi Kossinets and Duncan J Watts. Empirical analysis of an evolving social network. Science, 311(5757):88–90, 2006.

Xiaoyi Li, Nan Du, Hui Li, Kang Li, Jing Gao, and Aidong Zhang. A deep learning approach to link prediction in dynamic networks. In Proceedings of the 2014 SIAM International Conference on Data Mining, pages 289–297. SIAM, 2014.

Fuchen Liu, David Choi, Lu Xie, and Kathryn Roeder. Global spectral clustering in dynamic networks. Proceedings of the National Academy of Sciences, 115(5):927–932, 2018.

Cheng Mao, Yihong Wu, Jiaming Xu, and Sophie H Yu. Testing network correlation efficiently via counting trees. The Annals of Statistics, 52(6):2483–2505, 2024.

P-AG Maugis, SC Olhede, CE Priebe, and PJ Wolfe. Testing for equivalence of network distribution using subgraph counts. Journal of Computational and Graphical Statistics, 29(3):455–465, 2020.

Danielle P Mersch, Alessandro Crespi, and Laurent Keller. Tracking individuals shows spatial fidelity is a key regulator of ant social organization. Science, 340(6136):1090–1093, 2013.

Sean P. Meyn and Richard L. Tweedie. Stability of Markovian processes I: criteria for discrete-time chains. Advances in Applied Probability, 24(3):542–574, 1992.

Sean P Meyn and Richard L Tweedie. Markov chains and stochastic stability. Springer Science & Business Media, 2012.

Mark E. J. Newman. The structure and function of complex networks. SIAM Review, 45(2):167–256, 2003.

Oscar Hernan Madrid Padilla, Yi Yu, and Carey E Priebe. Change point localization in dependent dynamic nonparametric random dot product graphs. Journal of Machine Learning Research, 23 (234):1–59, 2022.

Maria Grazia Puxeddu, Maria Pope, Thomas F Varley, Joshua Faskowitz, and Olaf Sporns. Leveraging multivariate information for community detection in functional brain networks. Communications Biology, 8(1):840, 2025.

Emmanuel Rio. Covariance inequalities for strongly mixing processes. Annales de l’I.H.P. Probabilités et statistiques, 29(4):587–597, 1993.

Emmanuel Rio. Théorie asymptotique des processus aléatoires faiblement dépendants. Mathématiques & Applications. Springer, 2000.

Murray Rosenblatt. A central limit theorem and a strong mixing condition. Proceedings of the National Academy of Sciences, 42(1):43–47, 1956.

Giulio Rossetti and Rémy Cazabet. Community discovery in dynamic networks: a survey. ACM Computing Surveys (CSUR), 51(2):1–37, 2018.

Andrzej Rucinski. When are small subgraphs of a random graph normally distributed? ´ Probability Theory and Related Fields, 78(1):1–10, 1988.

Purnamrita Sarkar and Andrew W Moore. Dynamic social network analysis using latent space models. ACM SIGKDD Explorations Newsletter, 7(2):31–40, 2005.

Thomas Schank and Dorothea Wagner. Finding, counting and listing all triangles in large graphs, an experimental study. In International workshop on experimental and efficient algorithms, pages 606–609. Springer, 2005.

Daniel K Sewell and Yuguo Chen. Latent space models for dynamic networks. Journal of the American Statistical Association, 110(512):1646–1657, 2015.

Daniel K Sewell and Yuguo Chen. Latent space models for dynamic networks with weighted edges. Social Networks, 44:105–116, 2016.

Meijia Shao, Dong Xia, Yuan Zhang, Qiong Wu, and Shuo Chen. Higher-order accurate two-sample network inference and network hashing. Journal of the American Statistical Association, 2025.

Dalibor Volny. A central limit theorem for non stationary mixing processes. \` Commentationes Mathematicae Universitatis Carolinae, 30(2):405–407, 1989.

Daren Wang, Yi Yu, and Alessandro Rinaldo. Optimal change point detection and localization in sparse dynamic networks. The Annals of Statistics, 49(1):203–232, 2021.

Michael D Ward, John S Ahlquist, and Arturas Rozenas. Gravity’s rainbow: A dynamic latent space model for the world trade network. Network Science, 1(1):95–118, 2013.

Duncan J Watts and Steven H Strogatz. Collective dynamics of ‘small-world’networks. nature, 393 (6684):440–442, 1998.

Kevin S Xu and Alfred O Hero. Dynamic stochastic blockmodels for time-evolving social networks. IEEE Journal of Selected Topics in Signal Processing, 8(4):552–562, 2014.

Guotong Xue, Ming Zhong, Jianxin Li, Jia Chen, Chengshuai Zhai, and Ruochen Kong. Dynamic network embedding survey. Neurocomputing, 472:212–223, 2022.

## A Numerical approximation of the stationary distribution

In Section 3.1, we proposed that the stationary distribution $\pi _ { \mu _ { 0 } , \theta _ { 0 } }$ of the time series $\{ \alpha _ { t } \} _ { t \geq 0 }$ has an absolutely continuous density function, and showed that the moments of $N _ { k } ( t )$ converge to those of $N _ { k } ^ { * } ( t )$ , which are given by integrals with respect to the stationary density $f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } .$ In general, an explicit expression for $f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } }$ is available only in a few special cases (e.g., when $f _ { \varepsilon } ( x )   =$ $\textstyle { \frac { 1 } { \sqrt { 2 \pi } } } \exp \left( - x ^ { 2 } / 2 \right)$ , we have $\begin{array} { r } { f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } ( x ) = \sqrt { \frac { 1 - \theta _ { 0 } ^ { 2 } } { 2 \pi } } \exp \left( - ( 1 - \theta _ { 0 } ^ { 2 } ) ( x - \mu _ { 0 } ) ^ { 2 } / 2 \right) ) } \end{array}$ . Therefore, in this section, we propose an iterative algorithm to approximately compute $f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } }$ <sup>and</sup> evaluate the integrals appearing in the corresponding moments.

By the definition of a stationary distribution, $f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } }$ <sup>s</sup>atifies

$$
f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } ( x ) = \int _ { \mathbb { R } } f _ { \varepsilon } ( x - \theta _ { 0 } u - ( 1 - \theta _ { 0 } ) \mu _ { 0 } ) f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } ( u ) d u .
$$

for all $x \in \mathbb { R }$ . Then, starting from an arbitrary initial density $\hat { f } _ { 0 } ,$ , we iteratively calculate

$$
\hat { f } _ { j } ( x ) = \int _ { \mathbb { R } } f _ { \varepsilon } ( x - \theta _ { 0 } u - ( 1 - \theta _ { 0 } ) \mu _ { 0 } ) \hat { f } _ { j - 1 } ( u ) d u , \; j \geq 1 .
$$

Andel and Hrach [2000] proved that the sequence ˇ $\{ \hat { f } _ { j } \} _ { j \geq 0 }$ converges pointwise. By a careful modification of their proof, we obtain a uniform convergence result.

**Proposition A.1.** Let $\psi ( z )$ be the characteristic function $o f \varepsilon _ { 1 } ,$ , then $\operatorname { s u p } _ { x } | \hat { f } _ { j } ( x ) - f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } ( x ) | \to 0$ as $\begin{array} { r } { j \to \infty \; \mathit { i f } \int _ { \mathbb { R } } | \psi ( z ) |   d z < \infty . } \end{array}$

We remark that the condition $\begin{array} { r } { \int _ { \mathbb { R } } | \psi ( z ) |   d z < \infty } \end{array}$ is mild. For instance, it is satisfied when $\varepsilon _ { 1 }$ follows a Cauchy distribution. We note that in the computation of the asymptotic moments of $N _ { k } ( t )$ , all terms involving integrals with respect to the stationary density $f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } }$ <sup>are</sup> bounded, since we assume the boundedness of $g .$ Therefore, we employ the following simulation-based method to obtain an approximation.

## B A simulation-based plug-in method

The algorithm is provided in Algorithm 2.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 A simulation-based method to approximate $\textstyle \int _ { \mathbb { R } } s ( x ) f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } ( x )$ dx for a bounded function
$s ( x )$
Require: Density function $f _ { \varepsilon } ,$ parameters $\mu _ { 0 } , \theta _ { 0 }$ , bounded function $s ( x )$ , positive integers $B _ { 1 } , B _ { 2 }$
Ensure: z.
1: for $i = 1$ to $B _ { 1 }$ do
2: Sample $B _ { 2 }$ independent random variables $e _ { i , 1 } , \ldots , e _ { i , B _ { 2 } }$ according to the density $f _ { \varepsilon } .$
3: Let $\begin{array} { r } { x _ { i } = \sum _ { k = 1 } ^ { B _ { 2 } } \theta _ { 0 } ^ { k - 1 } e _ { i , k } + \mu _ { 0 } } \end{array}$
4: end for
5: Let $\begin{array} { r } { \dot { z } = \sum _ { j = 1 } ^ { B _ { 1 } } s ( x _ { j } ) / B _ { 1 } } \end{array}$
6: Return z.
</div>

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 A simulation-based plug-in method to approximate $J _ { \mathrm { l i m } } ^ { - 1 } \Sigma _ { \mathrm { l i m } } J _ { \mathrm { l i m } } ^ { - 1 } .$
Require: Density function $f _ { \alpha } , f _ { \varepsilon }$ , link function $g ,$ estimators $\hat { \mu } , \hat { \theta } ,$ a positive integer $B _ { 1 }$
Ensure: $\hat { J } _ { \mathrm { l i m } } ^ { - 1 } \hat { \Sigma } _ { \mathrm { l i m } } \hat { J } _ { \mathrm { l i m } } ^ { - 1 } .$
1: Simulate an AR(1) model $\{ X _ { t } \} _ { t = 0 } ^ { B _ { 1 } ^ { 2 } }$ according to
$X _ { t } - \hat { \mu } = \hat { \theta } ( X _ { t - 1 } - \hat { \mu } ) + \varepsilon _ { t } , \: \varepsilon _ { t } \sim f _ { \varepsilon } , \: X _ { 0 } \sim f _ { \alpha } .$
2: Discard the first $B _ { 1 } - 1$ observations and retain the sequence $\{ X _ { t } \} _ { t = B _ { 1 } } ^ { B _ { 1 } ^ { 2 } }$
3: For $\begin{array} { l } { i , j \in \{ 3 , 4 \} , 0 \leq k \leq B _ { 1 } ^ { 2 } - B _ { 1 } } \\ \end{array}$ , let
$\hat { \varsigma } ^ { i , j } - \frac { \sum _ { r = B _ { 1 } } ^ { B _ { 1 } ^ { 2 } - k } \left( g ^ { i } ( X _ { r } ) g ^ { j } ( X _ { r + k } ) \right) } { } - \frac { \left( \sum _ { r = B _ { 1 } } ^ { B _ { 1 } ^ { 2 } } g ^ { i } ( X _ { r } ) \right) \left( \sum _ { r = B _ { 1 } } ^ { B _ { 1 } ^ { 2 } } g ^ { j } ( X _ { r } ) \right) } { } .$
γk 一 $\overline{B_{1}^{2}-B_{1}-k+1}$ $\overline{(B_{1}^{2}-B_{1}+1)^{2}}$
4: Let $\hat { \Sigma } _ { \mathrm { l i m } } = \left( \begin{matrix} { \hat { \Sigma } _ { 1 1 } } &amp; { \hat { \Sigma } _ { 1 2 } } \\ { \hat { \Sigma } _ { 1 2 } } &amp; { \hat { \Sigma } _ { 2 2 } } \\ \end{matrix} \right)$ with $\hat { \Sigma } _ { 1 1 } ~ = ~ \textstyle \frac { 1 } { 3 6 } \Big ( \hat { \gamma } _ { 0 } ^ { 3 , 3 }   +   2 \sum _ { k = 1 } ^ { B _ { 1 } ^ { 2 } - B _ { 1 } } \hat { \gamma } _ { k } ^ { 3 , 3 } \Big ) , \hat { \Sigma } _ { 1 2 } ~ = ~ \textstyle \frac { 1 } { 4 8 } \Big ( \hat { \gamma } _ { 0 } ^ { 3 , 4 }   +$
$\begin{array} { r } { \sum _ { k = 1 } ^ { B _ { 1 } ^ { 2 } - B _ { 1 } } ( \hat { \gamma } _ { k } ^ { 3 , 4 } + \hat { \gamma } _ { k } ^ { 4 , 3 } ) \Big ) , \hat { \tilde { \Sigma } } _ { 2 2 } = \frac { 1 } { 6 4 } \Big ( \hat { \gamma } _ { 0 } ^ { 4 , 4 } + 2 \sum _ { k = 1 } ^ { B _ { 1 } ^ { 2 } - B _ { 1 } } \hat { \gamma } _ { k } ^ { 4 , 4 } \Big ) } \end{array}$
5: For $i , j \in \{ 1 , 2 \}$ , let
$\hat { U } _ { 1 } ( \hat { \mu } , \hat { \theta } , r ) = \frac { \partial } { \partial \mu } \operatorname { l o g } f _ { \varepsilon } ( X _ { r + 1 } - \mu - \theta ( X _ { r } - \mu ) ) \bigg | _ { \hat { \mu } , \hat { \theta } } ,$
$\hat { U } _ { 2 } ( \hat { \mu } , \hat { \theta } , r ) = \frac { \partial } { \partial \theta } \operatorname { l o g } f _ { \varepsilon } ( X _ { r + 1 } - \mu - \theta ( X _ { r } - \mu ) ) \bigg | _ { \hat { \mu } , \hat { \theta } } ,$
$\hat { V } _ { i } = \frac { \sum _ { r = 0 } ^ { B _ { 1 } ^ { 2 } - B _ { 1 } } g ^ { i + 2 } ( X _ { B _ { 1 } + r } ) } { B _ { 1 } ^ { 2 } - B _ { 1 } + 1 }$
$\hat { J } _ { i j } = \frac { \sum _ { k = 1 } ^ { B _ { 1 } ^ { 2 } - B _ { 1 } } \sum _ { r = B _ { 1 } } ^ { B _ { 1 } ^ { 2 } - k } ( g ^ { i + 2 } ( X _ { k + r } ) - \hat { V } _ { i } ) \hat { U } _ { j } ( \hat { \mu } , \hat { \theta } , r ) } { B _ { 1 } ^ { 2 } - B _ { 1 } - k }$
$\overline { { B _ { 1 } ^ { 2 } - B _ { 1 } - k } }$
and let $\hat { J } _ { \mathrm { l i m } } = \begin{pmatrix} \hat { J } _ { 1 1 } &amp; \hat { J } _ { 1 2 } \\ \hat { J } _ { 2 1 } &amp; \hat { J } _ { 2 2 } \end{pmatrix}$
6: return $\hat { J } _ { \mathrm { l i m } } ^ { - 1 } \hat { \Sigma } _ { \mathrm { l i m } } \hat { J } _ { \mathrm { l i m } } ^ { - 1 } .$
</div>

## C Jacobian matrix estimation

**Regularity conditions.** Throughout Appendix C, we assume that for any $( \mu , \theta )$ in a neighborhood U of $( \mu _ { 0 } , \theta _ { 0 } )$ , the integrands defining $\widetilde{f_{k}(\mu,\theta)} \left( k \in \{1,2\} \right)$ are differentiable in $( \mu , \theta )$ , and for each $t \geq 1$ and each $\partial \in \{ \tilde { \partial } _ { \mu } , \partial _ { \theta } \}$ there exists an integrable envelope $M _ { t , \partial } : \mathbb { R } ^ { t + 1 } \to \overbrace { \left[ 0 , \infty \right) }$ such that $\operatorname* { s u p } _ { ( \mu , \theta ) \in U } \Bigl | \partial \varphi _ { t } ( x _ { 0 } , \ldots , x _ { t } ; \mu , \theta ) \Bigr | \leq M _ { t , \partial } ( x _ { 0 } , \ldots , x _ { t } ) , \qquad \int _ { \mathbb { R } ^ { t + 1 } } M _ { t , \partial } ( x _ { 0 } , \ldots , x _ { t } ) \: d x _ { 0 } \cdots d x _ { t } < \infty ,$ where $\varphi _ { t } ( \cdot ; \mu , \theta )$ denotes the corresponding integrand in Appendix C. Consequently, the partial derivatives and the limit operations (as $T \to \infty )$ can be interchanged with the integrations.

Recall the expression of $f _ { 1 } ( \mu , \theta ) , f _ { 2 } ( \mu , \theta )$ in (4) and (5):

$$
f _ { 1 } ( \mu , \theta ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t } ^ { 3 } } \left( \begin{matrix} { n _ { t } } \\ { 3 } \\ \end{matrix} \right) \int _ { \mathbb { R } ^ { t + 1 } } g ^ { 3 } ( x _ { t } ) f _ { \alpha _ { 0 } } ( x _ { 0 } ) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu ) \prod _ { i = 0 } ^ { t } d x _ { i } ,
$$

$$
f _ { 2 } ( \mu , \theta ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { 3 } { n _ { t } ^ { 4 } } \left( \begin{matrix} { n _ { t } } \\ { 4 } \\ \end{matrix} \right) \int _ { \mathbb { R } ^ { t + 1 } } g ^ { 4 } ( x _ { t } ) f _ { \alpha _ { 0 } } ( x _ { 0 } ) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu ) \prod _ { i = 0 } ^ { t } d x _ { i } .
$$

Assume that the density function $f _ { \varepsilon }$ is differentiable. Let

$$
\epsilon _ { 0 } = x _ { 0 } , \: \epsilon _ { i } = x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu , \: S ( u ) = \frac { f _ { \varepsilon } ^ { \prime } ( u ) } { f _ { \varepsilon } ( u ) } .
$$

Since $( \mu , \theta )$ enter the integrals only through $f _ { \varepsilon }$ , we derive that

$$
\frac { \partial } { \partial \mu } \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( \epsilon _ { i } ) = \left( \sum _ { i = 1 } ^ { t } \frac { \frac { \partial } { \partial \mu } f _ { \varepsilon } ( \varepsilon _ { i } ) } { f _ { \varepsilon } ( \epsilon _ { i } ) } \right) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( \varepsilon _ { i } ) = \left( \sum _ { i = 1 } ^ { t } - ( 1 - \theta ) S ( \epsilon _ { i } ) \right) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( \varepsilon _ { i } ) ,
$$

$$
\frac { \partial } { \partial \theta } \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( \epsilon _ { i } ) = \left( \sum _ { i = 1 } ^ { t } \frac { \frac { \partial } { \partial \theta } f _ { \varepsilon } ( \varepsilon _ { i } ) } { f _ { \varepsilon } ( \epsilon _ { i } ) } \right) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( \varepsilon _ { i } ) = \left( \sum _ { i = 1 } ^ { t } - ( x _ { i - 1 } - \mu ) S ( \epsilon _ { i } ) \right) \prod _ { i = 1 } ^ { t } f _ { \varepsilon } ( \varepsilon _ { i } ) .
$$

Then we have for $k = 1$ , 2,

$$
\frac { \partial } { \partial \mu } f _ { k } ( \mu , \theta ) = - \frac { 1 - \theta } { T } \sum _ { t = 1 } ^ { T } \frac { C _ { k } } { n _ { t } ^ { k + 2 } } \left( \begin{matrix} { n _ { t } } \\ { k + 2 } \\ \end{matrix} \right) \int _ { \mathbb { R } ^ { t + 1 } } g ^ { k + 2 } ( x _ { t } ) f _ { \alpha _ { 0 } } ( x _ { 0 } ) \left( \sum _ { i = 1 } ^ { t } S ( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu ) \right)
$$

$$
\prod _ { i = 1 } ^ { t } f _ { \varepsilon } \left( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu \right) \prod _ { i = 0 } ^ { t } d x _ { i } ,
$$

$$
\frac { \partial } { \partial \theta } f _ { k } ( \mu , \theta ) = - \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { C _ { k } } { n _ { t } ^ { k + 2 } } \left( \begin{matrix} { n _ { t } } \\ { k + 2 } \\ \end{matrix} \right) \int _ { \mathbb { R } ^ { t + 1 } } g ^ { k + 2 } ( x _ { t } ) f _ { \alpha _ { 0 } } ( x _ { 0 } ) \left( \sum _ { i = 1 } ^ { t } ( x _ { i - 1 } - \mu ) S ( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu ) \right)
$$

$$
\prod _ { i = 1 } ^ { t } f _ { \varepsilon } \left( x _ { i } - \theta x _ { i - 1 } - ( 1 - \theta ) \mu \right) \prod _ { i = 0 } ^ { t } d x _ { i } ,
$$

where $C _ { 1 } = 1 , C _ { 2 } = 3$ . Subsequently, the Jacobian matrix of $( f _ { 1 } , f _ { 2 } )$ with respect to $( \mu , \theta )$ is

$$
J ( \mu , \theta ) = \left( \begin{matrix} { \frac { \partial } { \partial \mu } f _ { 1 } } & { \frac { \partial } { \partial \theta } f _ { 1 } } \\ { \frac { \partial } { \partial \mu } f _ { 2 } } & { \frac { \partial } { \partial \theta } f _ { 2 } } \\ \end{matrix} \right) .
$$

**Lemma C.1.** Assume that the density $f _ { \varepsilon }$ satisfies regularity conditions so that all the related quantities are well-defined, and differentiation and integration, as well as differentiation and taking limits can be interchanged. Then under Assumption $4 . 7 ( i ) _ { i }$ , the Jacobian matrix $J ( \mu , \theta )$ has a limit as $T \to \infty$ and

$$
\operatorname* { l i m } _ { T \to \infty } J ( \mu , \theta ) = \left( \begin{matrix} { \frac { 1 } { 6 } \int _ { \mathbb { R } } g ^ { 3 } ( x ) \frac { \partial } { \partial \mu } f _ { \pi } ( x ) d x } & { \frac { 1 } { 6 } \int _ { \mathbb { R } } g ^ { 3 } ( x ) \frac { \partial } { \partial \theta } f _ { \pi } ( x ) d x } \\ { \frac { 1 } { 8 } \int _ { \mathbb { R } } g ^ { 4 } ( x ) \frac { \partial } { \partial \mu } f _ { \pi } ( x ) d x } & { \frac { 1 } { 8 } \int _ { \mathbb { R } } g ^ { 4 } ( x ) \frac { \partial } { \partial \theta } f _ { \pi } ( x ) d x } \\ \end{matrix} \right) .
$$

Proof. For readabaility, let

$$
J ( \mu , \theta ) = \begin{pmatrix} J _ { 1 1 } & J _ { 1 2 } \\ J _ { 2 1 } & J _ { 2 2 } \end{pmatrix}.
$$

We first consider the term $J _ { 1 1 }$ . Note that $\begin{array} { r } { J _ { 1 1 } = \frac { \partial } { \partial \mu } \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 3 } ( t ) } \end{array}$ , where $N _ { 3 } ( t )$ depends on $( \mu , \theta )$ implicitly. $\mathbf { B } \mathrm { y }$ the Toeplitz theorem, Assumption $[ 4 . 7 ( \dot { \mathrm { { } } } \mathrm { { i } } ) ]$ , and the assumption that differentiation and taking limits can be interchanged, $\operatorname* { l i m } _ { T \to \infty } J _ { 1 1 }$ exists and equals $\begin{array} { r } { \frac { \partial } { \partial \mu } \operatorname* { l i m } _ { T \to \infty } \frac { 1 } { 6 } \mathbb { E } g ^ { 3 } ( \alpha _ { T } ) } \end{array}$ , provided the latter exists. Under the notation of Section 3.1, where a superscript ∗ denotes quantities induced by replacing $\{ \alpha _ { t } \} _ { t \geq 0 }$ by the stationary version $\{ \alpha _ { t } ^ { * } \} _ { t \geq 0 }$ , we obtain that

$$
\frac { \partial } { \partial \mu } \operatorname* { l i m } _ { T \to \infty } \frac { 1 } { 6 } \mathbb { E } g ^ { 3 } ( \alpha _ { T } ) = \frac { \partial } { \partial \mu } \frac { 1 } { 6 } \mathbb { E } g ^ { 3 } ( \alpha _ { 0 } ^ { * } ) = \frac { 1 } { 6 } \int _ { \mathbb { R } } g ^ { 3 } ( x ) \frac { \partial } { \partial \mu } f _ { \pi _ { \mu , \theta } } ( x ) d x .
$$

Using similar arguments to $J _ { 1 2 } , J _ { 2 1 } , J _ { 2 2 }$ , we obtain that

$$
\operatorname* { l i m } _ { T \to \infty } J ( \mu , \theta ) = \left( \begin{matrix} { \frac { 1 } { 6 } \int _ { \mathbb { R } } g ^ { 3 } ( x ) \frac { \partial } { \partial \mu } f _ { \pi _ { \mu , \theta } } ( x ) d x } & { \frac { 1 } { 6 } \int _ { \mathbb { R } } g ^ { 3 } ( x ) \frac { \partial } { \partial \theta } f _ { \pi _ { \mu , \theta } } ( x ) d x } \\ { \frac { 1 } { 8 } \int _ { \mathbb { R } } g ^ { 4 } ( x ) \frac { \partial } { \partial \mu } f _ { \pi _ { \mu , \theta } } ( x ) d x } & { \frac { 1 } { 8 } \int _ { \mathbb { R } } g ^ { 4 } ( x ) \frac { \partial } { \partial \theta } f _ { \pi _ { \mu , \theta } } ( x ) d x } \\ \end{matrix} \right) .
$$

## D Geometric ergodicity and related properties of AR(1) models

Consider an AR(1) model $\{ \alpha _ { t } \} _ { t \geq 0 } ;$

$$
\alpha _ { t } = \theta \alpha _ { t - 1 } + \varepsilon _ { t } ,\tag{10}
$$

where $\theta \in ( - 1 , 1 )$ , the initial state $\alpha _ { 0 }$ is drawn independently from a distribution with density $f _ { \alpha } ,$ and the i.i.d. errors $\varepsilon _ { t }$ follow a distribution with density $f _ { \varepsilon }$ . Without loss of generality, we assume that $\mathbb { E } \varepsilon _ { 1 } = 0$

Recall that $\{ \alpha _ { t } \} _ { t \geq 0 }$ is a Markov chain with transition kernel $P$ defined by

$$
\forall A \in \mathbb { R } , \; P ( x , A ) = \int _ { A } p ( x , y ) d y , \: p ( x , y ) = f _ { \varepsilon } ( y - \theta x ) .
$$

Recall that in Assumption 3.1 we assume $\mathbb { E } | \varepsilon _ { 1 } | < \infty$ . Consequently, the process $\{ \alpha _ { t } \} _ { t \geq 0 }$ admits a unique stationary probability measure π satisfying:

1. $\pi$ is absolutely continuous with respect to the Lebesgue measure.

2. π admits a density function $f _ { \pi }$ such that $\textstyle \int _ { \mathbb { R } } | x | f _ { \pi } ( x ) d x < \infty .$

$$
3. $\forall x \in \mathbb { R } , f _ { \pi } ( x ) = \int _ { \mathbb { R } } f _ { \varepsilon } ( x - \theta u ) f _ { \pi } ( u ) d u .$
$$

For numerical approximation of $f _ { \pi } ,$ we refer to Andel and Hrach [2000]. ˇ

Let $g ( x ) , x \in \mathbb { R }$ be a real-valued bounded function, i.e., $\operatorname* { s u p } _ { x } | g ( x ) |   \leq   B$ for some $B > 1$ . Let $V ( x ) { \stackrel { \frown } { = } } B + B | x |$ , then by Meyn and Tweedie [2012], $P$ is V -geometrically ergodic. Formally, there exists constants $r > 1 , R < \infty$ such that $\forall x \in \mathbb { R }$

$$
\sum _ { t = 1 } ^ { \infty } r ^ { t } \operatorname* { s u p } _ { f : | f ( x ) | \leq V ( x ) } \left| \int f ( y ) ( p ^ { t } ( x , d y ) - \pi ( d y ) ) \right| \leq R V ( x ) .
$$

Note that $| g ( x ) | \leq B \leq V ( x )$ , therefore, we have

$$
\sum _ { t = 1 } ^ { \infty } r ^ { t } \left| \int g ( x ) ( p ^ { t } ( x , d y ) - \pi ( d y ) ) \right| \leq R V ( x ) .\tag{11}
$$

For readability, define the stationary version $\{ \alpha _ { t } ^ { * } \} _ { t \geq 1 }$ as the result of running (10) with the initial value $\alpha _ { 0 } ^ { * } \sim \pi$ . Then (11) reduces to

$$
\sum _ { t = 1 } ^ { \infty } r ^ { t } \left| \mathbb { E } ( g ( \alpha _ { t } ) | \alpha _ { 0 } = x ) - \mathbb { E } ( g ( \alpha _ { t } ^ { * } ) ) \right| \leq R B ( 1 + | x | ) .
$$

More generally, by similar arguments, we have for any fixed positive interger $p ,$

$$
\sum _ { t = 1 } ^ { \infty } r ^ { t } \left| \mathbb { E } ( g ^ { p } ( \alpha _ { t } ) | \alpha _ { 0 } = x ) - \mathbb { E } ( g ^ { p } ( \alpha _ { t } ^ { * } ) ) \right| \leq R B ^ { p } ( 1 + | x | ) .\tag{12}
$$

By taking expectation with respect to $\alpha _ { 0 }$ in both sides of (12), we obtain that

$$
\sum _ { t = 1 } ^ { \infty } r ^ { t } \left| \mathbb { E } ( g ^ { p } ( \alpha _ { t } ) ) - \mathbb { E } ( g ^ { p } ( \alpha _ { t } ^ { * } ) ) \right| \leq R B ^ { p } \int f _ { \alpha } ( x ) ( 1 + | x | ) d x < \infty ,\tag{13}
$$

where in the last inequality we assume that $\mathbb { E } | \alpha _ { 0 } | < \infty$

## E Proofs of lemmas

Proof of Lemma 3.2. Fix $t \geq 1$ . Write

$$
\lambda _ { t } : = n _ { t } p _ { t } = g ( \alpha _ { t } ^ { * } ) , \qquad \mu _ { i } ( \lambda ) : = \frac { \lambda ^ { i } } { 2 i } \quad ( i \geq 3 ) .
$$

Recall that $g$ is bounded so that $\lambda _ { t } \in [ 0 , B ]$ almost surely for some constant $B < \infty$

**Step 1: conditional Chen–Stein bound in total variation.** For $G \sim \mathcal { G } ( n _ { t } , \lambda _ { t } / n _ { t } )$ , let $( N _ { 3 } , \ldots , N _ { k } )$ be the cycle counts in $G$ . By Arratia et al. [1990, Proposition 4], there exists $C < \infty$ such that, conditionally on $\alpha _ { t } ^ { * }$

$$
\mathsf { T V } \Big ( \mathcal { L } ( N _ { 3 } , \ldots , N _ { k } \mid \alpha _ { t } ^ { * } ) , \; \bigotimes _ { i = 3 } ^ { k } \operatorname { P o i } ( \mu _ { i } ( \lambda _ { t } ) ) \Big ) \leq \frac { C } { n _ { t } } ,\tag{14}
$$

where TV denotes the total variation distance. In particular, for each fixed $m \geq 0$

$$
\Big | \mathbb { P } \left[ N _ { k } = m \mid \alpha _ { t } ^ { * } \right] - \operatorname { e x p } \big ( - \mu _ { k } ( \lambda _ { t } ) \big ) \frac { \mu _ { k } ( \lambda _ { t } ) ^ { m } } { m ! } \Big | \leq \frac { C } { n _ { t } } .\tag{15}
$$

Recalling $N _ { k } ^ { * } ( t )$ is the k-cycle count in $G _ { t } ^ { * }$ and $p _ { t } = \lambda _ { t } / n _ { t } , ( 1 5 )$ yields

$$
\Big | \mathbb { P } \left[ N _ { k } ^ { * } ( t ) = m \mid \alpha _ { t } ^ { * } \right] - \operatorname { e x p } \Big ( - \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \Big ) \frac { \big ( \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \big ) ^ { m } } { m ! } \Big | \leq \frac { C } { n _ { t } } .\tag{16}
$$

Taking expectation over $\alpha _ { t } ^ { * }$ and using $\alpha _ { t } ^ { * } \sim \pi _ { \mu _ { 0 } , \theta _ { 0 } }$ gives

$$
\left| \begin{aligned} { } & { { } \mathbb { P } \left[ N _ { k } ^ { * } ( t ) = m \right] - \mathbb { E } \left[ \operatorname { e x p } \Bigl ( - \: \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \Bigr ) \frac { \bigl ( \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \bigr ) ^ { m } } { m ! } \right] \right| \leq \frac { C } { n _ { t } } } \\ { } & { { } \mathbb { P } \left[ N _ { k } ^ { * } ( t ) = m \right] - \int _ { \mathbb { R } } \operatorname { e x p } \Bigl ( - \: \frac { g ^ { k } ( x ) } { 2 k } \Bigr ) \frac { g ^ { k m } ( x ) } { ( 2 k ) ^ { m } \: m ! } \: f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } ( x ) \: d x \Biggr | \leq \frac { C } { n _ { t } } . } \\ \end{aligned}\tag{17}
$$

**Step 2: absolute error bound for the mean.** Conditionally on $\alpha _ { t } ^ { * }$ , the exact cycle-counting identity yields

$$
\mathbb { E } \left[ N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] = \frac { ( n _ { t } ) _ { k } } { 2 k } \thinspace p _ { t } ^ { k } = \frac { ( n _ { t } ) _ { k } } { 2 k } \Big ( \frac { \lambda _ { t } } { n _ { t } } \Big ) ^ { k } = \mu _ { k } ( \lambda _ { t } ) \cdot \frac { ( n _ { t } ) _ { k } } { n _ { t } ^ { k } } ,\tag{18}
$$

where $( n ) _ { k } = n ( n - 1 ) \cdots ( n - k + 1 )$ . Since k is fixed, there exists $C < \infty$ such that for all $n _ { t } \geq 1$

$$
\Big | \frac { ( n _ { t } ) _ { k } } { n _ { t } ^ { k } } - 1 \Big | \leq \frac { C } { n _ { t } } .
$$

Combining with $\mu _ { k } ( \lambda _ { t } ) \leq B ^ { k } / ( 2 k )$ gives

$$
\left| \mathbb { E } \left[ N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] - \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \right| \leq \frac { C } { n _ { t } } .\tag{19}
$$

Taking expectation over $\alpha _ { t } ^ { * }$ yields

$$
\Big | \mathbb { E } \left[ N _ { k } ^ { * } ( t ) \right] - \mathbb { E } \left[ \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \right] \Big | \leq \frac { C } { n _ { t } } \quad \Longrightarrow \quad \Big | \mathbb { E } \left[ N _ { k } ^ { * } ( t ) \right] - \int _ { \mathbb { R } } \frac { g ^ { k } ( x ) } { 2 k } \thinspace f _ { \pi _ { \mu _ { 0 } , \theta _ { 0 } } } ( x ) \thinspace d x \Big | \leq \frac { C } { n _ { t } } .
$$

**Step 3: absolute error bound for the conditional variance.** Write $\begin{array} { r } { N _ { k } ^ { * } ( t ) = \sum _ { C \in \mathcal { C } _ { k } } I _ { C } } \end{array}$ , where $\mathcal { C } _ { k }$ is the set of labeled k-cycles and $I _ { C }$ indicates that C appears in $G _ { t } ^ { * }$ . Conditionally on $\alpha _ { t } ^ { * }$

$$
\operatorname { V a r } ( N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } ) = \sum _ { C \in \mathcal { C } _ { k } } \operatorname { V a r } ( I _ { C } \mid \alpha _ { t } ^ { * } ) + \mathop { \sum _ { C , C ^ { \prime } \in \mathcal { C } _ { k } } } _ { C \neq C ^ { \prime } } \operatorname { C o v } ( I _ { C } , I _ { C ^ { \prime } } \mid \alpha _ { t } ^ { * } ) .\tag{20}
$$

(i) Diagonal term. Since $\operatorname { V a r } ( I _ { C } ) = \mathbb { E } \left[ I _ { C } \right] - \mathbb { E } \left[ I _ { C } \right] ^ { 2 }$ and $\begin{array} { r } { \sum _ { C } \mathbb { E } \left[ I _ { C } \right] = \mathbb { E } \left[ N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] } \end{array}$ , we have

$$
\sum _ { C } \operatorname { V a r } ( I _ { C } \mid \alpha _ { t } ^ { * } ) = \mathbb { E } \left[ N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] - \sum _ { C } \big ( \mathbb { E } \left[ I _ { C } \mid \alpha _ { t } ^ { * } \right] \big ) ^ { 2 } .
$$

Here $\# \mathcal { C } _ { k } = ( n _ { t } ) _ { k } / ( 2 k )$ and $\mathbb { E } \left[ I _ { C } \mid \alpha _ { t } ^ { * } \right] = p _ { t } ^ { k } = ( \lambda _ { t } / n _ { t } ) ^ { k }$ , hence

$$
\sum _ { C } \big ( \mathbb { E } \left[ I _ { C } \mid \alpha _ { t } ^ { * } \right] \big ) ^ { 2 } = \frac { ( n _ { t } ) _ { k } } { 2 k } \Big ( \frac { \lambda _ { t } } { n _ { t } } \Big ) ^ { 2 k } \leq \frac { C } { n _ { t } ^ { k } } \leq \frac { C } { n _ { t } } .
$$

(ii) Off-diagonal term. Only overlapping pairs $( C , C ^ { \prime } )$ contribute. If $C$ and $C ^ { \prime }$ share $r \geq 1$ vertices and $s \geq 1$ edges, then $s \leq r - 1$ for two distinct cycles. Moreover, the number of such ordered pairs is $O ( n _ { t } ^ { 2 k - r } )$ , and E $[ I _ { C } I _ { C ^ { \prime } } \mid \alpha _ { t } ^ { * } ] \leq p _ { t } ^ { 2 k - s } = ( \lambda _ { t } / n _ { t } ) ^ { 2 k - s }$ . Therefore, uniformly over $\lambda _ { t } \in [ 0 , B ]$

$$
\mathop { \sum _ { C \neq C ^ { \prime } } } _ { C \cap C ^ { \prime } \neq \emptyset } \left| \operatorname { C o v } ( I _ { C } , I _ { C ^ { \prime } } \mid \alpha _ { t } ^ { * } ) \right| \leq \mathop { \sum _ { C \neq C ^ { \prime } } } _ { C \cap C ^ { \prime } \neq \emptyset } \mathbb { E } \left[ I _ { C } I _ { C ^ { \prime } } \mid \alpha _ { t } ^ { * } \right] \leq \mathop { \sum _ { r \geq 1 } \sum _ { s \leq r - 1 } C } n _ { t } ^ { 2 k - r } \Big ( \frac { \lambda _ { t } } { n _ { t } } \Big ) ^ { 2 k - s }
$$

$$
\leq C \sum _ { r \geq 1 } \sum _ { s \leq r - 1 } n _ { t } ^ { s - r } \leq \frac { C } { n _ { t } } .
$$

Combining (i)–(ii) with (19) yields

$$
\Big | { \operatorname { V a r } } ( N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } ) - \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \Big | \leq \frac { C } { n _ { t } } .\tag{21}
$$

**Step 4: absolute error bound for the unconditional variance.** By the law of total variance,

$$
\operatorname { V a r } ( N _ { k } ^ { * } ( t ) ) = \mathbb { E } \left[ \operatorname { V a r } ( N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } ) \right] + \operatorname { V a r } \bigl ( \mathbb { E } \left[ N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] \bigr ) .\tag{22}
$$

From (21) and boundedness of $g ^ { k } ( \alpha _ { t } ^ { * } ) / ( 2 k )$

$$
\Big | \mathbb { E } \left[ \operatorname { V a r } ( N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } ) \right] - \mathbb { E } \left[ \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \right] \Big | \leq \frac { C } { n _ { t } } .
$$

From (19) and boundedness again,

$$
\Big | { \operatorname { V a r } } \big ( { \mathbb { E } } \left[ N _ { k } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] \big ) - { \operatorname { V a r } } \Big ( \frac { g ^ { k } ( \alpha _ { t } ^ { * } ) } { 2 k } \Big ) \Big | \leq \frac { C } { n _ { t } } .
$$

Plugging into (22) and using stationarity of $\{ \alpha _ { t } ^ { * } \}$ yields

$$
\Big | { \operatorname { V a r } } ( N _ { k } ^ { * } ( t ) ) - \Big ( { \mathbb { E } } \left[ \frac { g ^ { k } ( \alpha _ { 0 } ^ { * } ) } { 2 k } \right] + { \operatorname { V a r } } \Big ( \frac { g ^ { k } ( \alpha _ { 0 } ^ { * } ) } { 2 k } \Big ) \Big ) \Big | \leq \frac { C } { n _ { t } } .
$$

**Step 5: covariance bound (absolute error).** Fix $k _ { 1 } \neq k _ { 2 } \geq 3$ and set

$$
\nu _ { j } ( \alpha ) : = \frac { g ^ { k _ { j } } ( \alpha ) } { 2 k _ { j } } \qquad ( j = 1 , 2 ) .
$$

By the law of total covariance,

$$
\mathrm{Cov}(N_{k_1}^*(t), N_{k_2}^*(t)) = \mathbb{E}\left[\mathrm{Cov}(N_{k_1}^*(t), N_{k_2}^*(t) \mid \alpha_t^*)\right] + \mathrm{Cov}\left(\mathbb{E}\left[N_{k_1}^*(t) \mid \alpha_t^*\right], \mathbb{E}\left[N_{k_2}^*(t) \mid \alpha_t^*\right]\right),
$$

(23)

(i) Conditional covariance term. Let $X : = N _ { k _ { 1 } } ^ { * } ( t ) , Y : = N _ { k _ { 2 } } ^ { * } ( t )$ . Arguing as in Step 3(ii) for pairs of cycles of lengths $k _ { 1 }$ and $k _ { 2 }$ , we obtain

$$
\Big | \operatorname { C o v } ( X , Y \mid \alpha _ { t } ^ { * } ) \Big | \leq \frac { C } { n _ { t } } ,\tag{24}
$$

uniformly over $\lambda _ { t } \in [ 0 , B ]$ . Hence

$$
\Big | \mathbb { E } \left[ \operatorname { C o v } ( N _ { k _ { 1 } } ^ { * } ( t ) , N _ { k _ { 2 } } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } ) \right] \Big | \leq \frac { C } { n _ { t } } .
$$

(ii) Random-environment covariance term. By (19) applied to $k _ { 1 }$ and $k _ { 2 }$ and boundedness of $\nu _ { j } ( \alpha _ { t } ^ { * } )$

$$
\Big | \operatorname { C o v } \big ( \mathbb { E } \left[ N _ { k _ { 1 } } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] , \mathbb { E } \left[ N _ { k _ { 2 } } ^ { * } ( t ) \mid \alpha _ { t } ^ { * } \right] \big ) - \operatorname { C o v } \big ( \nu _ { 1 } ( \alpha _ { t } ^ { * } ) , \nu _ { 2 } ( \alpha _ { t } ^ { * } ) \big ) \Big | \leq \frac { C } { n _ { t } } .
$$

Combining with (23) and stationarity of $\{ \alpha _ { t } ^ { * } \}$ gives

$$
\Big | \operatorname { C o v } ( N _ { k _ { 1 } } ^ { * } ( t ) , N _ { k _ { 2 } } ^ { * } ( t ) ) - \operatorname { C o v } \Big ( \frac { g ^ { k _ { 1 } } ( \alpha _ { 0 } ^ { * } ) } { 2 k _ { 1 } } , \frac { g ^ { k _ { 2 } } ( \alpha _ { 0 } ^ { * } ) } { 2 k _ { 2 } } \Big ) \Big | \leq \frac { C } { n _ { t } } .
$$

Proof of Lemma 3.3. For the strong law of large numbers, this part is similar to the proof of Lemma G.1. For the central limit theorem, this part is analogous to the proof of Lemma G.2. We omit the detailed derivations. □

Proof of Lemma 3.4. Similar to Lemma 2 in Maugis et al. [2020], $\begin{array} { r l } { \mathbb { E } ( N _ { k } ( t ) ) ^ { m } } & { { } = } \end{array}$ $\textstyle \sum _ { H \in \mathcal { H } } c _ { H } \mathbb { E } g ^ { | e ( H ) | } ( \alpha _ { t } )$ where H is a finite set, and each $| e ( H ) |$ is bounded. Then

$$
| \mathbb { E } ( N _ { k } ( t ) ) ^ { m } - \mathbb { E } ( N _ { k } ^ { * } ( t ) ) ^ { m } | \leq \sum _ { H \in \mathcal { H } } c _ { H } | \mathbb { E } g ^ { | e ( H ) | } ( \alpha _ { t } ) - \mathbb { E } g ^ { | e ( H ) | } ( \alpha _ { t } ^ { * } ) | .
$$

By (13), $\begin{aligned} { \left| \mathbb { E } g ^ { | e ( H ) | } ( \alpha _ { t } ) - \mathbb { E } g ^ { | e ( H ) | } ( \alpha _ { t } ^ { * } ) \right| \leq } & { { } C _ { m } ^ { \prime } \rho _ { m } ^ { \prime } } \\ \end{aligned}$ for some constants $C _ { m ^ { \prime } } > 0$ and $0 < \rho _ { m } ^ { \prime } < 1$ Then the first result follows.

For $\begin{array} { l } { \left| \operatorname { C o v } \left( N _ { k _ { 1 } } ( t ) , N _ { k _ { 2 } } ( t ) \right) - \operatorname { C o v } \left( N _ { k _ { 1 } } ^ { * } ( t ) , N _ { k _ { 2 } } ^ { * } ( t ) \right) \right| \leq C _ { 0 } \rho _ { 0 } ^ { t } } \\ \end{array}$ , it follows in a similar manner. □

Proof of Lemma 3.5. This lemma can be derived from Lemma G.1 and Lemma G.2.

## F Proofs of theorems

Proof of proposition A.1. The proof of the result can be obtained by following the arguments in Andel and Hrach [2000]. Noting that ˇ s $\operatorname* { s u p } _ { x } \left| e ^ { i t x } \right| \leq 1$ , the remaining steps are straightforward. We omit the details. □

Proof of Theorem 4.5. By recalling the definitions of $f _ { 1 } , f _ { 2 }$ in $( 4 ) , ( 5 )$ , we note that

$$
\begin{cases} { f _ { 1 } ( \mu _ { 0 } , \theta _ { 0 } ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 3 } ( t ) , } \\ { f _ { 2 } ( \mu _ { 0 } , \theta _ { 0 } ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 4 } ( t ) . } \\ \end{cases}
$$

By Assumption 4.3 and the implicit function theorem, there exists an open set $U \subset \mathbb { R } ^ { 2 }$ containing the point $( \textstyle \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 3 } ( t ) , \frac { 1 } { T } \textstyle \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 4 } ( t ) )$ such that there exist a unique function $f _ { \mathrm { i n v } } : U \to \mathbb { R } ^ { 2 }$ such that

$$
\left( \begin{matrix} { \mu _ { 0 } } \\ { \theta _ { 0 } } \\ \end{matrix} \right) = f _ { \operatorname { i n v } } \left( \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 3 } ( t ) , \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 4 } ( t ) \right)
$$

and

$$
\begin{cases}f_{1}(f_{ inv }(\mathbf{x})) = x_{1} \\f_{2}(f_{ inv }(\mathbf{x})) = x_{2}\end{cases}
$$

for all $\mathbf { x } = ( x _ { 1 } , x _ { 2 } ) \in U$ . Moreover, $f _ { \mathrm { i n v } }$ is continuously differentiable. Then it suffices to show that with probability 1,

$$
\operatorname* { l i m } _ { T \to \infty } \frac { 1 } { T } \sum _ { t = 1 } ^ { T } ( N _ { k } ( t ) - \mathbb { E } N _ { k } ( t ) ) = 0 .
$$

for $k = 3 , 4 .$ By Lemma G.1, the result follows.

Proof of Theorem 4.6. $4 . 6 .$ The result follows from the implicit function theorem, Lemma G.1, and the continuous mapping theorem. We omit the detailed proof. □

Proof of Theorem 4.8. Recall that

$$
\begin{cases} { f _ { 1 } ( \hat { \mu } , \hat { \theta } ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) } \\ { f _ { 2 } ( \hat { \mu } , \hat { \theta } ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) } \\ {  \begin{cases} { f _ { 1 } ( \mu _ { 0 } , \theta _ { 0 } ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 3 } ( t ) } \\ { f _ { 2 } ( \mu _ { 0 } , \theta _ { 0 } ) = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \mathbb { E } N _ { 4 } ( t ) } \\ \end{cases}  . } \\ \end{cases}
$$

By Taylor expansion, we have

$$
\begin{aligned} { f _ { 1 } ( \hat { \mu } , \hat { \theta } ) } & { { } = f _ { 1 } ( \mu _ { 0 } , \theta _ { 0 } ) + \frac { \partial f _ { 1 } } { \partial \mu } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } ( \hat { \mu } - \mu _ { 0 } ) + \frac { \partial f _ { 1 } } { \partial \theta } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } ( \hat { \theta } - \theta _ { 0 } ) } \\ { } & { { } + \frac { 1 } { 2 } \left[ ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 1 } } { \partial \mu ^ { 2 } } ( \mu ^ { * } , \theta ^ { * } ) + 2 ( \hat { \mu } - \mu _ { 0 } ) ( \hat { \theta } - \theta _ { 0 } ) \frac { \partial ^ { 2 } f _ { 1 } } { \partial \mu \partial \theta } ( \mu ^ { * } , \theta ^ { * } ) + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 1 } } { \partial \theta ^ { 2 } } ( \mu ^ { * } , \theta ^ { * } ) \right] , } \\ { f _ { 2 } ( \hat { \mu } , \hat { \theta } ) } & { { } = f _ { 2 } ( \mu _ { 0 } , \theta _ { 0 } ) + \frac { \partial f _ { 2 } } { \partial \mu } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } ( \hat { \mu } - \mu _ { 0 } ) + \frac { \partial f _ { 2 } } { \partial \theta } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } ( \hat { \theta } - \theta _ { 0 } ) } \\ { } & { { } + \frac { 1 } { 2 } \left[ ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 2 } } { \partial \mu ^ { 2 } } ( \mu ^ { * * } , \theta ^ { * * } ) + 2 ( \hat { \mu } - \mu _ { 0 } ) ( \hat { \theta } - \theta _ { 0 } ) \frac { \partial ^ { 2 } f _ { 2 } } { \partial \mu \partial \theta } ( \mu ^ { * * } , \theta ^ { * * } ) + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 2 } } { \partial \theta ^ { 2 } } ( \mu ^ { * * } , \theta ^ { * * } ) \right] , } \\ \end{aligned}
$$

where $\mu ^ { * } , \mu ^ { * * } \in ( \mu _ { 0 } \wedge \hat { \mu } , \mu _ { 0 } \vee \hat { \mu } ) , \theta ^ { * } , \theta ^ { * * } \in ( \theta _ { 0 } \wedge \hat { \theta } , \theta _ { 0 } \vee \hat { \theta } )$ . Then we have

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 1 } ^ { T } ( N _ { 3 } ( t ) - \mathbb { E } N _ { 3 } ( t ) ) } & { { } = \left( \frac { \partial f _ { 1 } } { \partial \mu } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } , \frac { \partial f _ { 1 } } { \partial \theta } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } \right) \left( \begin{matrix} { \hat { \mu } - \mu _ { 0 } } \\ { \hat { \theta } - \theta _ { 0 } } \\ \end{matrix} \right) } \\ { } & { { } + \frac { 1 } { 2 } \left[ ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 1 } } { \partial \mu ^ { 2 } } ( \mu ^ { * } , \theta ^ { * } ) + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 1 } } { \partial \theta ^ { 2 } } ( \mu ^ { * } , \theta ^ { * } ) \right] } \\ { } & { { } + ( \hat { \mu } - \mu _ { 0 } ) ( \hat { \theta } - \theta _ { 0 } ) \frac { \partial ^ { 2 } f _ { 1 } } { \partial \mu \partial \theta } ( \mu ^ { * } , \theta ^ { * } ) , } \\ \end{aligned}\tag{25}
$$

$$
\begin{aligned} { \frac { 1 } { T } \sum _ { t = 1 } ^ { T } ( N _ { 4 } ( t ) - \mathbb { E } N _ { 4 } ( t ) ) } & { { } = \left( \frac { \partial f _ { 2 } } { \partial \mu } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } , \frac { \partial f _ { 2 } } { \partial \theta } \Big | _ { \mu _ { 0 } , \theta _ { 0 } } \right) \left( \begin{matrix} { \hat { \mu } - \mu _ { 0 } } \\ { \hat { \theta } - \theta _ { 0 } } \\ \end{matrix} \right) } \\ { } & { { } + \frac { 1 } { 2 } \left[ ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 2 } } { \partial \mu ^ { 2 } } ( \mu ^ { * * } , \theta ^ { * * } ) + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 2 } } { \partial \theta ^ { 2 } } ( \mu ^ { * * } , \theta ^ { * * } ) \right] } \\ { } & { { } + ( \hat { \mu } - \mu _ { 0 } ) ( \hat { \theta } - \theta _ { 0 } ) \frac { \partial ^ { 2 } f _ { 2 } } { \partial \mu \partial \theta } ( \mu ^ { * * } , \theta ^ { * * } ) . } \\ \end{aligned}\tag{26}
$$

By Assumption 4.7, there exists an open set $U \subset \mathbb { R } ^ { 2 }$ such that $( \mu _ { 0 } , \theta _ { 0 } ) \in U$ and for all $( x _ { 1 } , x _ { 2 } ) \in U$

$$
\operatorname* { m a x } _ { k = 1 , 2 } \operatorname* { s u p } _ { T \geq T _ { 0 } } \left( \left| \frac { \partial ^ { 2 } f _ { k } } { \partial \mu ^ { 2 } } \Big | _ { x _ { 1 } , x _ { 2 } } \right| \vee \left| \frac { \partial ^ { 2 } f _ { k } } { \partial \mu \partial \theta } \Big | _ { x _ { 1 } , x _ { 2 } } \right| \vee \left| \frac { \partial ^ { 2 } f _ { k } } { \partial \theta ^ { 2 } } \Big | _ { x _ { 1 } , x _ { 2 } } \right| \right) < M
$$

for some constant $M > 0$ . Then with probability 1, when $T > T _ { 0 }$

$$
\begin{aligned} { } & { { } \left| ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 1 } } { \partial \mu ^ { 2 } } ( \mu ^ { * } , \theta ^ { * } ) + 2 ( \hat { \mu } - \mu _ { 0 } ) ( \hat { \theta } - \theta _ { 0 } ) \frac { \partial ^ { 2 } f _ { 1 } } { \partial \mu \partial \theta } ( \mu ^ { * } , \theta ^ { * } ) + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 1 } } { \partial \theta ^ { 2 } } ( \mu ^ { * } , \theta ^ { * } ) \right| } \\ { } & { { } \leq M ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } + 2 M | ( \hat { \mu } - \mu _ { 0 } ) ( \hat { \theta } - \theta _ { 0 } ) | + M ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \leq 2 M \left( ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \right) , 0 } \\ { } & { { } \left| ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 2 } } { \partial \mu ^ { 2 } } ( \mu ^ { * * } , \theta ^ { * * } ) + 2 ( \hat { \mu } - \mu _ { 0 } ) ( \hat { \theta } - \theta _ { 0 } ) \frac { \partial ^ { 2 } f _ { 2 } } { \partial \mu \partial \theta } ( \mu ^ { * * } , \theta ^ { * * } ) + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \frac { \partial ^ { 2 } f _ { 2 } } { \partial \theta ^ { 2 } } ( \mu ^ { * * } , \theta ^ { * * } ) \right| } \\ { } & { { } \leq 2 M \left( ( \hat { \mu } - \mu _ { 0 } ) ^ { 2 } + ( \hat { \theta } - \theta _ { 0 } ) ^ { 2 } \right) . } \\ \end{aligned}\tag{27}
$$

(28)

The following discussion is conducted under the condition that $T > T _ { 0 }$ . By Lemma G.2, for any two real values $a _ { 1 } , a _ { 2 }$ , we have

$$
\frac { 1 } { \sigma } \sum _ { t = 1 } ^ { T } \left( a _ { 1 } ( N _ { 3 } ( t ) - \mathbb { E } N _ { 3 } ( t ) ) + a _ { 2 } ( N _ { 4 } ( t ) - \mathbb { E } N _ { 4 } ( t ) ) \right) \to N ( 0 , 1 ) \quad \mathsf { i n \quad d i s t r i b u t i o n \quad a s \quad } T \to \infty , \quad ( 2 9 )\tag{29}
$$

where

$$
\begin{aligned} { \sigma ^ { 2 } } & { { } = \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } \left( a _ { 1 } ( N _ { 3 } ( t ) - \mathbb { E } N _ { 3 } ( t ) ) + a _ { 2 } ( N _ { 4 } ( t ) - \mathbb { E } N _ { 4 } ( t ) ) \right) \right) = ( a _ { 1 } , a _ { 2 } ) \Sigma \left( \begin{matrix} { a _ { 1 } } \\ { a _ { 2 } } \\ \end{matrix} \right) } \\ { \Sigma } & { { } = \left( \begin{matrix} { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) \right) } & { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } & { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ \end{matrix} \right) . } \\ \end{aligned}\tag{30}
$$

By Lemma G.3,

$$
\Sigma _ { \operatorname* { l i m } } = \operatorname* { l i m } _ { T \to \infty } \frac { 1 } { T } \Sigma = \left( \begin{matrix} { \frac { 1 } { 3 6 } \left( \gamma _ { 0 } ^ { 3 , 3 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 3 , 3 } \right) } & { \frac { 1 } { 4 8 } \left( \gamma _ { 0 } ^ { 3 , 4 } + \sum _ { k = 1 } ^ { \infty } ( \gamma _ { k } ^ { 3 , 4 } + \gamma _ { k } ^ { 4 , 3 } ) \right) } \\ { \frac { 1 } { 4 8 } \left( \gamma _ { 0 } ^ { 3 , 4 } + \sum _ { k = 1 } ^ { \infty } ( \gamma _ { k } ^ { 3 , 4 } + \gamma _ { k } ^ { 4 , 3 } ) \right) } & { \frac { 1 } { 6 4 } \left( \gamma _ { 0 } ^ { 4 , 4 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 4 , 4 } \right) } \\ \end{matrix} \right)\tag{31}
$$

where $\gamma _ { k } ^ { i , j }   =   \mathrm { C o v } ( g ^ { i } ( \alpha _ { 0 } ^ { * } ) , g ^ { j } ( \alpha _ { k } ^ { * } ) )$ and $\{ \alpha _ { t } ^ { * } \} _ { t \geq 0 }$ are the stationary version of $\{ \alpha _ { t } \} _ { t \geq 0 }$ . Then, by $(29),(3\overset{\pi}{0)},(31)$ , the Slutsky theorem and the Cramér-Wold device, it holds that

$$
\frac { 1 } { \sqrt { T } } \left( \begin{matrix} { \sum _ { t = 1 } ^ { T } ( N _ { 3 } ( t ) - \mathbb { E } N _ { 3 } ( t ) ) } \\ { \sum _ { t = 1 } ^ { T } ( N _ { 4 } ( t ) - \mathbb { E } N _ { 4 } ( t ) ) } \\ \end{matrix} \right) \overset { d } { \to } N \left( 0 , \Sigma _ { \operatorname* { l i m } } \right) .\tag{32}
$$

By Lemma C.1, the Jacobian matrix $J ( \mu _ { 0 } , \theta _ { 0 } )$ has a limit $J _ { \mathrm { l i m } }$ as $T \to \infty$ . Then combining (25), (26), (27), (28), (32) we obtain that

$$
\sqrt { T } \left( \begin{matrix} { \hat { \mu } - \mu _ { 0 } } \\ { \hat { \sigma } - \sigma _ { 0 } } \\ \end{matrix} \right) \overset { d } { \to } N \left( \underset {} { 0 , J _ { \operatorname* { l i m } } ^ { - 1 } } { \Sigma _ { \operatorname* { l i m } } } J _ { \operatorname* { l i m } } ^ { - 1 } \right) .
$$

Then the proof is complete.

## G Additional lemmas

**Lemma G.1.** Under Definition 2.1 and Assumption 3.1, let $N _ { k } ( t ) ( k \geq 3$ fixed) denote the numbers of k-cycles in the network $G _ { t } .$ . Then as $T \to \infty$ , we have

$$
\frac { 1 } { T } \sum _ { t = 1 } ^ { T } \left( N _ { k } ( t ) - \mathbb { E } N _ { k } ( t ) \right) \to 0 \: a . s .
$$

We remark that the above result holds for both bounded and diverging $n _ { t } ,   t = 1 , \ldots , T .$

Proof. For the sake of clarity, we only prove the result for $k = 3 .$ , as the proof for other k follows similarly.

Let $\begin{array} { l } { S _ { 1 , T } = \sum _ { t = 1 } ^ { T } \left( N _ { 3 } ( t ) - \mathbb { E } ( \underline { { N _ { 3 } ( t ) } } | \alpha _ { t } ) \right) , S _ { 2 , T } = \sum _ { t = 1 } ^ { T } \left( \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) - \mathbb { E } N _ { 3 } ( t ) \right) , b _ { T } = T } \\ \end{array}$ . The proof is divided into two steps. In **Step 1**, we prove that

$$
\frac { S _ { 1 , T } } { b _ { T } } \rightarrow 0 \; \mathrm { a . s . }\tag{33}
$$

In **Step 2**, we prove that

$$
\frac { S _ { 2 , T } } { b _ { T } } \rightarrow 0 \; \mathrm { a . s . }\tag{34}
$$

The proof is then completed since

$$
\frac { 1 } { T } \sum _ { t = 1 } ^ { T } \left( N _ { 3 } ( t ) - \mathbb { E } N _ { 3 } ( t ) \right) = \frac { S _ { 1 , T } + S _ { 2 , T } } { b _ { T } } .
$$

**Step 1**. Note that for $1 \leq t _ { 1 } < t _ { 2 } \leq T , N _ { 3 } ( t _ { 1 } ) , N _ { 3 } ( t _ { 2 } )$ are conditionally independent given $\alpha _ { t _ { 1 } } , \alpha _ { t _ { 2 } }$ and $\mathbb { E } ( N _ { 3 } ( t _ { 1 } ) | \alpha _ { t _ { 1 } } , \alpha _ { t _ { 2 } } ) = \mathbb { E } ( N _ { 3 } ( t _ { 1 } ) | \alpha _ { t _ { 1 } } ) , \mathbb { E } ( N _ { 3 } ( t _ { 2 } ) | \alpha _ { t _ { 1 } } , \alpha _ { t _ { 2 } } ) = \mathbb { E } ( N _ { 3 } ( t _ { 2 } ) | \alpha _ { t _ { 2 } } )$ . Then we have

$$
\begin{aligned} { \mathbb { E } \left( \left( N _ { 3 } ( t _ { 1 } ) - \mathbb { E } ( N _ { 3 } ( t _ { 1 } ) | \alpha _ { t _ { 1 } } ) \right) \left( N _ { 3 } ( t _ { 2 } ) - \mathbb { E } ( N _ { 3 } ( t _ { 2 } ) | \alpha _ { t _ { 2 } } ) \right) | \alpha _ { t _ { 1 } } , \alpha _ { t _ { 2 } } \right) } & { { } = 0 , } \\ { \mathbb { E } \left( \left( N _ { 3 } ( t _ { 1 } ) - \mathbb { E } ( N _ { 3 } ( t _ { 2 } ) | \alpha _ { t _ { 1 } } ) \right) \left( N _ { 3 } ( t _ { 2 } ) - \mathbb { E } ( N _ { 3 } ( t _ { 2 } ) | \alpha _ { t _ { 2 } } ) \right) \right) } & { { } = 0 . } \\ \end{aligned}
$$

Consequently, we derive that for $i \geq 0 , j \geq 1$

$$
\begin{aligned} { \mathbb { E } \left( \sum _ { t = i + 1 } ^ { i + j } \left( N _ { 3 } ( t ) - \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) \right) \right) ^ { 2 } } & { { } = \sum _ { t _ { 1 } = i + 1 } ^ { i + j } \sum _ { t _ { 2 } = i + 1 } ^ { i + j } \mathbb { E } \left( \left( N _ { 3 } ( t _ { 1 } ) - \mathbb { E } ( N _ { 3 } ( t _ { 1 } ) | \alpha _ { t _ { 1 } } ) \right) \left( \left( N _ { 3 } ( t _ { 2 } ) - \mathbb { E } ( N _ { 3 } ( t _ { 2 } ) | \alpha _ { t _ { 2 } } ) \right) \right) \right) } \\ { } & { { } = \sum _ { t _ { 1 } = i + 1 } ^ { i + j } \mathbb { E } \left( \left( N _ { 3 } ( t _ { 1 } ) - \mathbb { E } ( N _ { 3 } ( t _ { 1 } ) | \alpha _ { t _ { 1 } } ) \right) ^ { 2 } \right) } \\ { } & { { } \leq \sum _ { t _ { 1 } = i + 1 } ^ { i + j } \mathbb { E } \left( \operatorname { V a r } \left( N _ { 3 } ( t _ { 1 } ) | \alpha _ { t _ { 1 } } \right) \right) } \\ { } & { { } \leq \sum _ { t _ { 1 } = i + 1 } ^ { i + j } c _ { 3 } ^ { 2 } \mathbb { E } \operatorname* { m a x } _ { t = 3 , 4 , 5 } \delta ^ { l } ( \alpha _ { t _ { 1 } } ) , } \\ \end{aligned}
$$

where in the last inequality we use Lemma G.5, and $c _ { 3 } > 0$ is a constant. Note that $\operatorname { s u p } _ { x } | g ( x ) | \leq B$ for some $B > 1$ . Then we have

$$
\mathbb { E } \left( \sum _ { t = i + 1 } ^ { i + j } \left( N _ { 3 } ( t ) - \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) \right) \right) ^ { 2 } \leq j c _ { 3 } ^ { 2 } B ^ { 5 } .
$$

Consequently, by Theorem 2 in Doukhan et al. [2010], we have

$$
\mathbb { E } \operatorname* { m a x } _ { 1 \leq k \leq T } \left( \sum _ { t = 1 } ^ { k } \left( N _ { 3 } ( t ) - \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) \right) \right) ^ { 2 } \leq C _ { 2 } \operatorname { l o g } ^ { 2 } ( 2 T ) T ,\tag{35}
$$

where $C _ { 2 } > 0$ is some constant. By (35), and by the fact that $\textstyle \sum _ { t = 2 } ^ { \infty } \frac { \operatorname { l o g } ^ { 2 } ( 2 t ) t - \operatorname { l o g } ^ { 2 } ( 2 ( t - 1 ) ) ( t - 1 ) } { t ^ { 2 } } < \infty ,$ we can apply Theorem 1 in Doukhan et al. [2010], which leads to

$$
\operatorname* { l i m } _ { T \to \infty } \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \left( N _ { 3 } ( t ) - \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) \right) = 0 \: \mathtt { a . s . }
$$

**Step 2.** By Lemma G.5,

$$
\begin{aligned} { S _ { 2 , T } } & { { } = \sum _ { t = 1 } ^ { T } \left( \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) - \mathbb { E } N _ { 3 } ( t ) \right) = \sum _ { t = 1 } ^ { T } \frac { n _ { t } ! } { 6 ( n _ { t } - 3 ) ! } ( p _ { t } ^ { 3 } - \mathbb { E } p _ { t } ^ { 3 } ) } \\ { } & { { } = \sum _ { t = 1 } ^ { T } \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } ( g ^ { 3 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) ) . } \\ \end{aligned}
$$

For $i \geq 0 , j \geq 1$ , consider the term $\begin{array} { r } { U _ { i , j } = \sum _ { t = i + 1 } ^ { i + j } \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } ( g ^ { 3 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) ) } \end{array}$ . We derive that

$$
\begin{aligned} { \mathbb { E } U _ { t , j } ^ { 2 } } & { { } = \mathbb { E } \left( \sum _ { k = i + 1 } ^ { i + j } \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } ( g ^ { 3 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) ) \right) ^ { 2 } } \\ { } & { { } = \sum _ { t _ { 1 } = i + 1 } ^ { i + j } \sum _ { t _ { 2 } = i + 1 } ^ { i + j } \frac { ( n _ { t _ { 1 } } - 1 ) ( n _ { t _ { 1 } } - 2 ) } { 6 n _ { t _ { 1 } } ^ { 2 } } \frac { ( n _ { t _ { 2 } } - 1 ) ( n _ { t _ { 2 } } - 2 ) } { 6 n _ { t _ { 2 } } ^ { 2 } } \mathbb { E } \left( ( g ^ { 3 } ( \alpha _ { t _ { 1 } } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t _ { 1 } } ) ) ( g ^ { 3 } ( \alpha _ { t _ { 2 } } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t _ { 2 } } ) ) \right) } \\ { } & { { } \leq V _ { 1 } + V _ { 2 } , } \\ \end{aligned}
$$

where

$$
\begin{aligned} { V _ { 1 } } & { { } = \sum _ { t _ { 1 } = i + 1 } ^ { i + j } \sum _ { t _ { 2 } = i + 1 } ^ { i + j } I ( t _ { 1 } \neq t _ { 2 } ) | \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { t _ { 1 } } ) , g ^ { 3 } ( \alpha _ { t _ { 2 } } ) ) | , } \\ { V _ { 2 } } & { { } = \sum _ { t _ { 1 } = i + 1 } ^ { i + j } \operatorname { V a r } ( g ^ { 3 } ( \alpha _ { t _ { 1 } } ) ) . } \\ \end{aligned}
$$

For $V _ { 1 }$ , by Lemma G.6, we derive that

$$
\begin{aligned} { V _ { 1 } } & { { } \leq C _ { 0 } \sum _ { t _ { 1 } = i + 1 } ^ { i + j } \sum _ { t _ { 2 } = i + 1 } ^ { i + j } I ( t _ { 1 } \neq t _ { 2 } ) \theta ^ { | t _ { 1 } - t _ { 2 } | } } \\ { } & { { } = \frac { 2 C _ { 0 } \theta ( j - 1 ) } { 1 - \theta } - \frac { 2 C _ { 0 } \theta ^ { 2 } ( 1 - \theta ^ { j - 1 } ) } { ( 1 - \theta ) ^ { 2 } } \leq \frac { 2 C _ { 0 } \theta } { 1 - \theta } j , } \\ \end{aligned}
$$

where $C _ { 0 } > 0$ is a constant. For $V _ { 2 }$ , we have $V _ { 2 } \leq B ^ { 6 } j$ . Then we obtain that $\begin{array} { r } { \mathbb { E } U _ { i , j } ^ { 2 } \leq \big ( B ^ { 6 } + \frac { 2 C _ { 0 } \theta } { 1 - \theta } \big ) j } \end{array}$ By the similar arguments from (35) in **Step 1** of this proof, we obtain the desired result.

**Lemma G.2.** Under Definition 2.1 and Assumption $3 . 1 ,   4 . 3 ,   4 . 7 ,$ let $N _ { k } ( t ) , k \geq 3 ,$ represent the number of k-cycles in the graph $G _ { t } .$ . For any two real values $a _ { 1 } , a _ { 2 } ,$ , let $X _ { t } = a _ { 1 } ( N _ { 3 } ( t ) - \mathbb { E } N _ { 3 } ( t ) ) +$ $\begin{array} { l } { a _ { 2 } ( N _ { 4 } ( t ) - \mathbb { E } N _ { 4 } ( t ) ) , \sigma ^ { 2 } = \operatorname { V a r } ( \sum _ { t = 1 } ^ { T } X _ { t } ) } \\ \end{array}$ . Then we have

$$
\frac { \sum _ { t = 1 } ^ { T } X _ { t } } { \sigma } \to N ( 0 , 1 ) \; \mathit { i n \; d i s t r i b u t i o n \; a s } \; T \to \infty .
$$

Proof. We first show that $\{ X _ { t } \} _ { t = 1 } ^ { \infty }$ is strong mixing. Recall that under Definition 2.1, conditional on the entire latent path $\alpha = ( \alpha _ { t } ) _ { t \geq 0 } ,$ , the graphs $\{ \bar { G } _ { t } \} _ { t \geq 1 }$ are independent across t, and $G _ { t } \mid \alpha \sim$ $\mathcal { G } ( n _ { t } , p _ { t } )$ with $p _ { t } = g ( \alpha _ { t } ) / n _ { t } . \widehat { { \mathbf { F i x } } j } \in \mathbb { N }$ and $m \geq 1$ , and take arbitrary events $A \in \sigma ( X _ { t } : \dot { t } \leq j )$ and $B \in \sigma ( X _ { t } : t \geq j + m )$ . By the conditional independence across time given $\alpha ,$ we have

$$
\mathbb { P } ( A \cap B \mid \alpha ) = \mathbb { P } ( A \mid \alpha ) \mathbb { P } ( B \mid \alpha ) .
$$

Moreover, $\mathbb { P } ( A \mid \alpha )$ depends on α only through $\{ \alpha _ { t } : t \leq j \}$ and hence is $\sigma ( \alpha _ { t } : t \leq j )$ -measurable; similarly $\mathbb { P } ( { \dot { B } } \mid \alpha )$ is $\sigma ( \alpha _ { t }   :   t   \geq   j + m )$ -measurable. Let $U : = \mathbb { P } ( A \mid { \dot { \alpha } } )$ and $V \stackrel { \cdot } { : = } \mathbb { P } ( B \mid \alpha )$ Then $\vec { U , V } \in [ 0 , 1 ] , \vec { U }$ is $\sigma ( \alpha _ { t } : t \leq j )$ -measurable and V is $\sigma ( \alpha _ { t } : t \geq j + m )$ -measurable. Taking expectations yields

$$
\mathbb { P } ( A \cap B ) - \mathbb { P } ( A ) \mathbb { P } ( B ) = \mathbb { E } [ U V ] - \mathbb { E } [ U ] \mathbb { E } [ V ] = \operatorname { C o v } ( U , V ) .
$$

By the standard covariance–mixing inequality (see, e.g., [Rio, 1993, Theorem 1.1]) for bounded random variables,

$$
| \operatorname { C o v } ( U , V ) | \lesssim \: \alpha _ { \alpha } ( m ) ,
$$

where $\alpha _ { \alpha } ( m ) : = \operatorname { s u p } _ { \ell } \alpha \big ( \sigma ( \alpha _ { t } : t \leq \ell ) , \sigma ( \alpha _ { t } : t \geq \ell + m ) \big )$ denotes the strong mixing coefficient of $\left\{ \alpha _ { t } \right\}$ . Hence

$$
\alpha _ { X } ( m ) : = \operatorname* { s u p } _ { \ell } \alpha \big ( \sigma ( X _ { t } : t \leq \ell ) , \sigma ( X _ { t } : t \geq \ell + m ) \big ) \lesssim \: \alpha _ { \alpha } ( m ) ,
$$

so $\{ X _ { t } \}$ is strong mixing provided $\alpha _ { \alpha } ( m )   \rightarrow   0$ Under Assumptions 3.1, 4.3, 4.7 (in particular $| \theta | < 1$ and $\mathbb { E } | \alpha _ { 0 } | < \infty , \mathbb { E } | \tilde { \varepsilon } _ { 1 } | < \infty )$ , the AR(1) process $\alpha _ { t } - \mu = \theta ( \alpha _ { t - 1 } - \mu ) + \varepsilon _ { t }$ is geometrically ergodic and thus strong mixing with exponentially decaying coefficients, i.e., there exist constants $C > 0$ and $\rho \in ( 0 , 1 )$ such that $\overline { { \alpha _ { \alpha } ( m ) } } \leq C \rho ^ { m }$ for all $m \geq 1$ . Therefore $\{ X _ { t } \}$ is strong mixing. Note that $\{ X _ { t } \} _ { t = 1 } ^ { \infty }$ are square integrable. Applying the central limit theorem for non-stationary mixing process in Volny [1989], it suffices to verify the following conditions. \`

$$
1. $\sigma _ { T } ^ { 2 } : = \operatorname { V a r } \left( \textstyle \sum _ { t = 1 } ^ { T } X _ { t } \right) \to \infty \; \mathrm { a s } \; T \to \infty ;$
$$

$2. $\operatorname* { m a x } _ { 1 \leq t \leq T } \frac { \mathbb { E } \left[ X _ { t } ^ { 2 } \right] } { \sigma _ { T } ^ { 2 } } \to 0 \; \mathrm { a s } \; T \to \infty ;$$

3. For any $k \in \mathbb { N }$ and $T = T ( k ) \geq k$ , there exists a partition $\pi _ { T , k } = \{ I _ { t , 1 , k } , \cdots , I _ { T , k , k } \}$ of $\{ 1 , \cdots , T \}$ such that it holds

(a) lim $_ { : T \rightarrow \infty }   \sigma _ { T , j , k } ^ { 2 } \quad = \quad \infty$ for each $k \in \mathbb { N }$ and $j ~ = ~ 1 , \cdots , k$ , where $\sigma _ { T , j , k } ^ { 2 } \quad = \quad$ $\textstyle \sum _ { t \in I _ { T , j , k } } \mathbb { E } \left[ \tilde { X } _ { t } ^ { 2 } \right]$ ;

(b) $\textstyle \operatorname* { l i m } _ { k \to \infty } \operatorname* { l i m } \operatorname* { s u p } _ { T \to \infty } \operatorname* { m a x } _ { 1 \leq j \leq k } \frac { \sigma _ { T , j , k } } { \sigma _ { T } } = 0 ;$

(c) $\begin{array} { r } { \frac { S _ { T , j , k } ^ { 2 } } { \sigma _ { T , j , k } ^ { 2 } } , k \in \mathbb { N } , j = 1 , \cdots , k , } \end{array}$ and $T = T ( k ) , T ( k ) + 1 , \cdots$ are uniformly integrable, where $\begin{array} { r } { S _ { T , j , k } ^ { 2 } : = \sum _ { t \in I _ { T , j , k } } X _ { t } ^ { 2 } ; } \end{array}$ ;

(d) for each $\begin{array} { r } { k \in \mathbb { N } , \sum _ { j = 1 } ^ { k } \frac { \sigma _ { T , j , k } ^ { 2 } } { \sigma _ { T } ^ { 2 } } \rightarrow 1 } \end{array}$ as $T \to \infty$

Here, in Condition 3, the parameter k is fixed in Conditions $\mathtt { 3 a , 3 b , }$ and 3d, whereas $k \to \infty$ in Condition 3c.

**Condition 1.** $\sigma _ { T } ^ { 2 } \to \infty .$ . By direct calculation,

$$
\sigma _ { T } ^ { 2 } = \left( \begin{matrix} { a _ { 1 } } & { a _ { 2 } } \\ \end{matrix} \right) \left( \begin{matrix} { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) \right) } & { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } & { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ \end{matrix} \right) \left( \begin{matrix} { a _ { 1 } } \\ { a _ { 2 } } \\ \end{matrix} \right) .
$$

By Lemma G.3,

$$
\begin{array} { c } { \displaystyle \operatorname* { l i m } _ { T \to \infty } \frac { 1 } { T } \left( \begin{matrix} { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) \right) } & { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } & { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ \end{matrix} \right) } \\ { = \displaystyle \left( \begin{matrix} { \frac { 1 } { 3 6 } \left( \gamma _ { 0 } ^ { 3 , 3 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 3 , 3 } \right) } & { \frac { 1 } { 4 8 } \left( \gamma _ { 0 } ^ { 3 , 4 } + \sum _ { k = 1 } ^ { \infty } ( \gamma _ { k } ^ { 3 , 4 } + \gamma _ { k } ^ { 4 , 3 } ) \right) } \\ { \frac { 1 } { 4 8 } \left( \gamma _ { 0 } ^ { 3 , 4 } + \sum _ { k = 1 } ^ { \infty } ( \gamma _ { k } ^ { 3 , 4 } + \gamma _ { k } ^ { 4 , 3 } ) \right) } & { \frac { 1 } { 6 4 } \left( \gamma _ { 0 } ^ { 4 , 4 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 4 , 4 } \right) } \\ \end{matrix} \right) , } \\ \end{array}
$$

where $\gamma _ { k } ^ { i , j }   =   \mathrm { C o v } ( g ^ { i } ( \alpha _ { 0 } ^ { * } ) , g ^ { j } ( \alpha _ { k } ^ { * } ) )$ and $\{ \alpha _ { t } ^ { * } \} _ { t \geq 0 }$ are the stationary version of $\{ \alpha _ { t } \} _ { t \geq 0 }$ . Recall in Theorem 4.8 we have assumed that $\Sigma _ { \mathrm { l i m } }$ is positive definite. Consequently, we obtain $\sigma _ { T } ^ { 2 } \to \infty$

**Condition 2.** max $\begin{array} { r } { \mathfrak { l } _ { 1 \leq t \leq T }   \mathbb { E } [ X _ { t } ^ { 2 } ] / \sigma _ { T } ^ { 2 } \rightarrow 0 . } \end{array}$ . We have shown in Lemma 3.4 that sup $\flat _ { t }   \mathbb { E } [ X _ { t } ^ { 2 } ] < \infty$ (by taking $m = 2 )$ . Recall in Condition 1 we have verified that $\sigma _ { T } ^ { 2 } \to \infty$ . Thus $\textstyle \operatorname* { m a x } _ { 1 \leq t \leq T } \mathbb { E } [ X _ { t } ^ { 2 } ] / \sigma _ { T } ^ { 2 } \stackrel { \sf { v } } { \leq }$ $\textstyle \operatorname* { s u p } _ { t } \widetilde { \mathbb { E } } [ X _ { t } ^ { 2 } ] / \sigma _ { T } ^ { 2 } \to 0$

**Condition 3. Block conditions.** Fix $k \in \mathbb { N }$ . For each $T ,$ let $\pi _ { T , k }   =   \{ I _ { T , 1 , k } , \ldots , I _ { T , k , k } \}$ be the partition of $\{ 1 , \ldots , T \}$ into k consecutive intervals

$$
I _ { T , j , k } : = \{ i _ { j - 1 } + 1 , \ldots , i _ { j } \} , \qquad i _ { j } : = \Big \lfloor \frac { j T } { k } \Big \rfloor , \quad j = 1 , \ldots , k .
$$

Denote

$$
S _ { T , j , k } : = \sum _ { t \in I _ { T , j , k } } X _ { t } , \qquad \sigma _ { T , j , k } ^ { 2 } : = \mathbb { E } S _ { T , j , k } ^ { 2 } , \qquad \sigma _ { T } ^ { 2 } : = \mathbb { E } \Big ( \sum _ { t = 1 } ^ { T } X _ { t } \Big ) ^ { 2 } .
$$

Let $q : = 2 + \delta$ for some fixed $\delta \in ( 0 , 1 ]$ . We first claim that there exists $C _ { q } < \infty$ such that for any interval $I \subset \mathbb { N }$ with $| I | = m$ ,

$$
\Big | \mathbb { E } \Big | \sum _ { t \in I } X _ { t } \Big | ^ { q } \: \leq \: C _ { q } \: m ^ { q / 2 } .\tag{36}
$$

To see this, decompose

$$
X _ { t } = U _ { t } + V _ { t } , \qquad U _ { t } : = X _ { t } - \mathbb { E } ( X _ { t } \mid p _ { t } ) , \quad V _ { t } : = \mathbb { E } ( X _ { t } \mid p _ { t } ) - \mathbb { E } X _ { t } .
$$

Then $\mathbb { E } ( U _ { t } \mid p _ { t } ) = 0$ and, conditional on the entire path $\{ p _ { s } \} _ { s \geq 1 }$ , the variables $\{ U _ { t } \}$ are independent across t (since $\{ G _ { t } \}$ are independent given $\{ p _ { t } \} )$ . Hence the conditional Rosenthal inequality (see, $\mathbf { e . g }$ ., [Hall and Heyde, 1980, Theorem 2.12]) yields

$$
\mathbb { E } \Big ( \Big | \sum _ { t \in I } U _ { t } \Big | ^ { q } \: \Big | \: \{ p _ { s } \} \Big ) \leq C _ { q } \Big \{ \sum _ { t \in I } \mathbb { E } ( | U _ { t } | ^ { q } \mid p _ { t } ) + \Big ( \sum _ { t \in I } \mathbb { E } ( U _ { t } ^ { 2 } \mid p _ { t } ) \Big ) ^ { q / 2 } \Big \} .
$$

Taking expectation and using sup $\mathbb { E } | X _ { t } | ^ { q } < \infty$ gives E| $\textstyle \sum _ { t \in I } U _ { t } | ^ { q } \leq C _ { q } ^ { \prime } m ^ { q / 2 }$ . Moreover, $\{ V _ { t } \}$ is a measurable function of $\{ p _ { t } \}$ only, hence a measurable function of the $\mathbf { A R } ( 1 )$ process $\{ \alpha _ { t } \}$ by $| \theta | < 1$ and the Lipschitz property of $g ,   \{ V _ { t } \}$ is strongly mixing with exponentially decaying coefficients (since $V _ { t }$ is a measurable function of the geometrically ergodic AR(1) latent process $\{ \alpha _ { t } \}$ and strong mixing is preserved under measurable transformations), and sup $\flat _ { t }   \mathbb { E } | V _ { t } | ^ { q } < \bar { \infty }$ . Therefore a Rosenthal-type inequality for strongly mixing sequences (see, e.g., [Rio, 2000, Theorem 6.3]) implies $\textstyle | \mathbb { E } | \sum _ { t \in I } ^ { \sim } V _ { t } | ^ { q } \stackrel { \sim } { \leq } C _ { q } ^ { \prime \prime } m ^ { q / 2 }$ . Combining the two bounds yields (36).

Following a similar argument with the verification on Condition 1, there exists a constant $c _ { 0 }$ such that,

$$
\operatorname { V a r } \Big ( \sum _ { t \in I } X _ { t } \Big ) \; \geq \; c _ { 0 }   m \qquad { \mathrm { f o r ~ a l l ~ s u f f i c i e n t l y ~ l a r g e } } \; m .
$$

(37)

On the other hand, (36) with $q > 2$ gives Va $\textstyle \operatorname { r } ( \sum _ { t \in I } X _ { t } ) \leq ( \mathbb { E } | \sum _ { t \in I } X _ { t } | ^ { q } ) ^ { 2 / q } \leq C m$ . Applying these bounds to $I = I _ { T , j , k }$ (where $| I _ { T , j , k } | \asymp T / k )$ yields, for each fixed k and $j ,$ ,

$$
\sigma _ { T , j , k } ^ { 2 } = \operatorname { V a r } ( S _ { T , j , k } ) \asymp | I _ { T , j , k } | \asymp T / k , \quad \mathsf { h e n c e } \quad \sigma _ { T , j , k } ^ { 2 } \to \infty \; ( T \to \infty ) ,
$$

which verifies Condition 3a.

For Condition 3(b), using (37) with $I = \{ 1 , \ldots , T \}$ gives $\sigma _ { T } ^ { 2 } \geq c _ { 0 } T$ for all large $T ,$ while the upper bound gives $\sigma _ { T , j , k } ^ { 2 } \leq C \widetilde ( T / k )$ . Therefore,

$$
\operatorname* { m a x } _ { 1 \leq j \leq k } \frac { \sigma _ { T , j , k } } { \sigma _ { T } } \leq \sqrt { \frac { C ( T / k ) } { c _ { 0 } T } } = \sqrt { \frac { C } { c _ { 0 } } } \cdot k ^ { - 1 / 2 } ,
$$

so lim $\textstyle \operatorname* { s u p } _ { T \to \infty } \operatorname* { m a x } _ { j } \sigma _ { T , j , k } / \sigma _ { T } \leq \sqrt { C / c _ { 0 } } \: k ^ { - 1 / 2 }$ and letting $k \to \infty$ yields Condition 3b.

Finally, Condition 3c (uniform integrability) follows from a uniform q-moment bound: by (36) and (37),

$$
\mathbb { E } \Big | \frac { S _ { T , j , k } } { \sigma _ { T , j , k } } \Big | ^ { q } \leq \frac { C _ { q } | I _ { T , j , k } | ^ { q / 2 } } { ( c _ { 0 } | I _ { T , j , k } | ) ^ { q / 2 } } = \frac { C _ { q } } { c _ { 0 } ^ { q / 2 } } ,
$$

uniformly in $T ,$ for each fixed k and $j .$ Since $q > 2$ , the family $\{ S _ { T , j , k } ^ { 2 } / \sigma _ { T , j , k } ^ { 2 } \} _ { T \geq 1 }$ is uniformly integrable. Thus Condition 3 holds for the partitions $\pi _ { n , k }$ . We then prove the Lemma. □

**Lemma G.3.** Under Definition 2.1 and Assumption 3.1, 4.3, 4.7, let $N _ { k } ( t ) , k \geq 3$ , represent the number of k-cycles in the graph $G _ { t } .$ Let

$$
\Sigma = \left( \begin{matrix} { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) \right) } & { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } & { \operatorname { V a r } \left( \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } \\ \end{matrix} \right) .
$$

Then

$$
\operatorname* { l i m } _ { T \to \infty } \frac { 1 } { T } \Sigma = \left( \begin{matrix} { \frac { 1 } { 3 6 } \left( \gamma _ { 0 } ^ { 3 , 3 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 3 , 3 } \right) } & { \frac { 1 } { 4 8 } \left( \gamma _ { 0 } ^ { 3 , 4 } + \sum _ { k = 1 } ^ { \infty } ( \gamma _ { k } ^ { 3 , 4 } + \gamma _ { k } ^ { 4 , 3 } ) \right) } \\ { \frac { 1 } { 4 8 } \left( \gamma _ { 0 } ^ { 3 , 4 } + \sum _ { k = 1 } ^ { \infty } ( \gamma _ { k } ^ { 3 , 4 } + \gamma _ { k } ^ { 4 , 3 } ) \right) } & { \frac { 1 } { 6 4 } \left( \gamma _ { 0 } ^ { 4 , 4 } + 2 \sum _ { k = 1 } ^ { \infty } \gamma _ { k } ^ { 4 , 4 } \right) } \\ \end{matrix} \right)
$$

where $\gamma _ { k } ^ { i , j } = \mathrm { C o v } ( g ^ { i } ( \alpha _ { 0 } ^ { * } ) , g ^ { j } ( \alpha _ { k } ^ { * } ) )$ and $\{ \alpha _ { t } ^ { * } \} _ { t \geq 0 }$ are the stationary version of $\{ \alpha _ { t } \} _ { t \geq 0 } ,   i . e .$ , running the autoregressive process with the initial value $\alpha _ { 0 } ^ { * } \sim \pi$ where π is the stationary probability measure. We refer to Appendix D for more details on the stationary probability measure π.

Proof. We only prove the limit of Cov $\textstyle \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) / T$ , as the rest elements follows in a similar way.

Note that

$$
\begin{aligned} { \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) } & { { } = \sum _ { t _ { 1 } = 1 } ^ { T } \sum _ { t _ { 2 } = 1 } ^ { T } \operatorname { C o v } ( N _ { 3 } ( t _ { 1 } ) , N _ { 4 } ( t _ { 2 } ) ) } \\ { } & { { } = \sum _ { t _ { 1 } = 1 } ^ { T } \operatorname { C o v } ( N _ { 3 } ( t _ { 1 } ) , N _ { 4 } ( t _ { 1 } ) ) + \sum _ { t _ { 1 } \neq t _ { 2 } } ^ { T } \operatorname { C o v } ( N _ { 3 } ( t _ { 1 } ) , N _ { 4 } ( t _ { 2 } ) ) } \\ { } & { { } = ( \operatorname { I } ) + ( \operatorname { I I } ) . } \\ \end{aligned}
$$

For (I), by Lemma G.4,

$$
\begin{aligned} { \operatorname { ( I ) } } & { { } \leq c _ { 3 4 } B ^ { 6 } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t } } + \frac { 1 } { 4 8 } \sum _ { t = 1 } ^ { T } \left( \mathbb { E } g ^ { 7 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) \right) , } \\ \end{aligned}
$$

$$
\begin{aligned} { \operatorname { ( I ) } \geq \sum _ { t = 1 } ^ { T } \frac { ( n _ { t } - 3 ) ^ { 5 } } { 4 8 n _ { t } ^ { 5 } } \left( \mathbb { E } g ^ { 7 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) \right) . } \\ \end{aligned}
$$

By Assumption 4.7 and Lemma G.7, $\textstyle \frac { 1 } { T } \sum _ { t = 1 } ^ { T } 1 / n _ { t } \quad \to \quad 0 , \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { t } ) , g ^ { 4 } ( \alpha _ { t } ) ) \quad \to$ Cov $( g ^ { 3 } ( \alpha _ { 0 } ^ { * } ) , g ^ { 4 } ( \alpha _ { 0 } ^ { * } ) )$ where $\alpha _ { 1 } ^ { * } \sim f _ { \pi }$ which is the stationary probability density function. Note that $n _ { t } \geq 1$ , then

$$
\frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t } ^ { k } } \leq \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \frac { 1 } { n _ { t } } \to 0 , \; \mathrm { a s } \; T \to \infty , \; \mathrm { f o r \; a n y } \; k \geq 1 .\tag{38}
$$

Consequently,

$$
\operatorname* { l i m } _ { T } \frac { ( n _ { t } - 3 ) ^ { 5 } } { 4 8 n _ { t } ^ { 5 } } = \operatorname* { l i m } _ { T } \frac { 1 } { 4 8 } \left[ 1 - \frac { 1 5 } { n _ { t } } + \frac { 9 0 } { n _ { t } ^ { 2 } } - \frac { 2 7 0 } { n _ { t } ^ { 3 } } + \frac { 4 0 5 } { n _ { t } ^ { 4 } } - \frac { 2 4 3 } { n _ { t } ^ { 5 } } \right] = \frac { 1 } { 4 8 } .
$$

Therefore,

$$
\operatorname* { l i m } _ { T \to \infty } \frac { \operatorname { ( I ) } } { T } = \frac { 1 } { 4 8 } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { 0 } ^ { * } ) , g ^ { 4 } ( \alpha _ { 0 } ^ { * } ) ) .\tag{39}
$$

For (II),

$$
\begin{aligned} { ( \operatorname { I I } ) = } & { { } \sum _ { k = 1 } ^ { T - 1 } \sum _ { t = 1 } ^ { T - k } [ \operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t + k ) ) + \operatorname { C o v } ( N _ { 3 } ( t + k ) , N _ { 4 } ( t ) ) ] . } \\ \end{aligned}
$$

Consider the term $\textstyle \sum _ { k = 1 } ^ { T - 1 } \sum _ { t = 1 } ^ { T - k } \operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t + k ) )$ , a similar calculation in (45) yields that

$$
\frac { 1 } { T } \sum _ { k = 1 } ^ { T - 1 } \sum _ { t = 1 } ^ { T - k } \operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t + k ) ) = \frac { 1 } { T } \sum _ { k = 1 } ^ { T - 1 } \sum _ { t = 1 } ^ { T - k } \frac { n _ { t } ! n _ { t + k } ! } { 4 8 n _ { t } ^ { 3 } ( n _ { t } - 3 ) ! n _ { t + k } ^ { 4 } ( n _ { t + k } - 4 ) ! } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { t } ) , g ^ { 4 } ( \alpha _ { t + k } ) ) .\tag{40}
$$

We analyze (40) in three steps.

**Step 1.** For any fixed k, let

$$
U _ { k , T } = \sum _ { t = 1 } ^ { T - k } \frac { n _ { t } ! n _ { t + k } ! } { T n _ { t } ^ { 3 } ( n _ { t } - 3 ) ! n _ { t + k } ^ { 4 } ( n _ { t + k } - 4 ) ! } \frac { 1 } { 4 8 } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { t } ) , g ^ { 4 } ( \alpha _ { t + k } ) ) .
$$

By the Toeplitz theorem, $\lim _ { T \rightarrow \infty } U _ { k , T } = \lim _ { T \rightarrow \infty } \frac { 1 } { 4 8 } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T } ) , g ^ { 4 } ( \alpha _ { T + k } ) ) \text { i f }$

$$
\operatorname* { l i m } _ { T \to \infty } \sum _ { t = 1 } ^ { T - k } \frac { n _ { t } ! n _ { t + k } ! } { T n _ { t } ^ { 3 } ( n _ { t } - 3 ) ! n _ { t + k } ^ { 4 } ( n _ { t + k } - 4 ) ! } = 1 .\tag{41}
$$

By Assumption 4.7(i), $\begin{array} { r } { \frac { 1 } { T } \sum _ { t = 1 } ^ { T } 1 / n _ { t } \to 0 \; \mathrm { a s } \; T \to \infty } \end{array}$ . By (38), we also have $\begin{array} { r } { \frac { 1 } { T } \sum _ { t = 1 } ^ { T } 1 / n _ { t } ^ { k } \rightarrow 0 } \end{array}$ for any $k \geq 1$ . Note that

$$
\begin{aligned} { } & { { } \frac { 1 } { T } \sum _ { t = 1 } ^ { T - k } \frac { n _ { t } ! n _ { t + k } ! } { n _ { t } ^ { 2 } ( n _ { t } - 3 ) ! n _ { t + k } ^ { 2 } ( n _ { t + k } - 4 ) ! } = \frac { 1 } { T } \sum _ { t = 1 } ^ { T - k } \left( 1 - \frac { 3 } { n _ { t } } + \frac { 2 } { n _ { t } ^ { 2 } } \right) \left( 1 - \frac { 6 } { n _ { t + k } } + \frac { 1 1 } { n _ { t + k } ^ { 2 } } - \frac { 6 } { n _ { t + k } ^ { 3 } } \right) } \\ { = } & { { } \frac { 1 } { T } \sum _ { t = 1 } ^ { T - k } \left[ 1 - \frac { 3 } { n _ { t } } - \frac { 6 } { n _ { t + k } } + \frac { 2 } { n _ { t } ^ { 2 } } + \frac { 1 8 } { n _ { t } n _ { t + k } } + \frac { 1 1 } { n _ { t + k } ^ { 2 } } - \frac { 1 2 } { n _ { t } ^ { 2 } n _ { t + k } } - \frac { 3 3 } { n _ { t } n _ { t + k } ^ { 2 } } - \frac { 6 } { n _ { t + k } ^ { 3 } } + \frac { 2 2 } { n _ { t } ^ { 2 } n _ { t + k } ^ { 2 } } + \frac { 1 8 } { n _ { t } n _ { t + k } ^ { 3 } } - \frac { 1 2 } { n _ { t } ^ { 2 } n _ { t + k } ^ { 3 } } \right] } \\ \end{aligned}
$$

and

$$
\begin{align*}& \left| \frac{1}{T} \sum_{t=1}^{T-k} \left[ - \frac{3}{n_t} - \frac{6}{n_{t+k}} + \frac{2}{n_t^2} + \frac{18}{n_t n_{t+k}} + \frac{11}{n_{t+k}^2} - \frac{12}{n_t^2 n_{t+k}} - \frac{33}{n_t n_{t+k}^2} - \frac{6}{n_{t+k}^3} + \frac{22}{n_t^2 n_{t+k}^2} + \frac{18}{n_t n_{t+k}^3} - \frac{12}{n_t^2 n_{t+k}^3} \right] \right| \\\leq & \sum_{t=1}^{T-k} \left[ \frac{3}{n_t} \frac{6}{n_{t+k}} + \frac{2}{n_t^2} + \frac{18}{n_t} + \frac{11}{n_{t+k}^2} + \frac{12}{n_t^2} + \frac{33}{n_t} + \frac{6}{n_{t+k}^3} + \frac{22}{n_t^2} + \frac{18}{n_t^2} + \frac{12}{n_t^2} \right] \rightarrow 0   as   T \rightarrow \infty,\end{align*}
$$

where the inequality follows from $n _ { t } \geq 1$ for any $t \geq 1$ . We then have that (41) is satisfied.

**Step 2.** We need to prove that P k=1 | ∞ lim $\textstyle \frac { 1 } { 4 8 } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T } ) , g ^ { 4 } ( \alpha _ { T + k } ) ) | \: < \: \infty$ . By the proof of T→∞ Lemma G.6, there exists a constant $C _ { 0 } > 0$ such that $| \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T } ) , g ^ { 4 } ( \alpha _ { T + k } ) ) | \leq C _ { 0 } \theta ^ { k }$ . Then

$$
\sum _ { k = 1 } ^ { \infty } | \operatorname* { l i m } _ { T \to \infty } \frac { 1 } { 4 8 } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T } ) , g ^ { 4 } ( \alpha _ { T + k } ) ) | < \sum _ { k = 1 } ^ { \infty } C _ { 0 } \theta ^ { k } < \infty .
$$

**Step 3.** By Step 2, there exists a summable dominating sequence $M _ { k } = C | \theta | ^ { k }$ such that $\operatorname { s u p } _ { T } | U _ { k , T } |   \leq   M _ { k }$ for all $k   \geq   1$ . Hence, by dominated convergence for series, we may interchange limit and summation, and obtain

$$
\operatorname* { l i m } _ { T \to \infty } \sum _ { k = 1 } ^ { T - 1 } U _ { k , T } = \sum _ { k = 1 } ^ { \infty } \operatorname* { l i m } _ { T \to \infty } U _ { k , T } = \sum _ { k = 1 } ^ { \infty } \operatorname* { l i m } _ { T \to \infty } \frac { 1 } { 4 8 } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T } ) , g ^ { 4 } ( \alpha _ { T + k } ) ) .
$$

Let $\{ \alpha _ { t } ^ { * } \} _ { t \geq 0 }$ be the stationary version of $\{ \alpha _ { t } \} _ { t \geq 0 }$ , we have

$$
\begin{aligned} { } & { { } \left| \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T - k } ) , g ^ { 4 } ( \alpha _ { T } ) ) - \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T - k } ^ { * } ) , g ^ { 4 } ( \alpha _ { T } ^ { * } ) ) \right| } \\ { } & { { } \leq | \mathbb { E } ( g ^ { 3 } ( \alpha _ { T - k } ) g ^ { 4 } ( \alpha _ { T } ) ) - \mathbb { E } ( g ^ { 3 } ( \alpha _ { T - k } ^ { * } ) g ^ { 4 } ( \alpha _ { T } ^ { * } ) ) | + | \mathbb { E } g ^ { 3 } ( \alpha _ { T - k } ) \mathbb { E } g ^ { 4 } ( \alpha _ { T } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { T - k } ^ { * } ) \mathbb { E } g ^ { 4 } ( \alpha _ { T } ^ { * } ) | } \\ \end{aligned}
$$

By (13), we have

$$
| \mathbb { E } g ^ { 3 } ( \alpha _ { T - k } ) \mathbb { E } g ^ { 4 } ( \alpha _ { T } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { T - k } ^ { * } ) \mathbb { E } g ^ { 4 } ( \alpha _ { T } ^ { * } ) | \leq 2 B ^ { 3 } C _ { 0 } \rho ^ { T - k } ,
$$

where $C _ { 0 }   >   0 , 0   <   \rho   <   1$ are constants. For $\begin{aligned} { \left| \mathbb { E } ( \overline { { g ^ { 3 } ( \alpha _ { T - k } ) g ^ { 4 } ( \alpha _ { T } ) } } ) - \mathbb { E } ( \overline { { g ^ { 3 } ( \alpha _ { T - k } ^ { * } ) g ^ { 4 } ( \alpha _ { T } ^ { * } ) } } ) \right| } \\ \end{aligned}$ , we note that

$$
\begin{aligned} { \mathbb { E } ( g ^ { 3 } ( \alpha _ { T - k } ) g ^ { 4 } ( \alpha _ { T } ) ) } & { { } = \mathbb { E } \left[ g ^ { 3 } ( \alpha _ { T - k } ) \mathbb { E } ( g ^ { 4 } ( \alpha _ { T } ) | \alpha _ { T - k } ) \right] } \\ { } & { { } \to \operatorname* { l i m } _ { T \to \infty } \mathbb { E } \left[ g ^ { 3 } ( \alpha _ { T - k } ^ { * } ) \mathbb { E } ( g ^ { 4 } ( \alpha _ { T } ^ { * } ) | \alpha _ { T - k } ^ { * } ) \right] } \\ { } & { { } = \operatorname* { l i m } _ { T \to \infty } \mathbb { E } ( g ^ { 3 } ( \alpha _ { T - k } ^ { * } ) g ^ { 4 } ( \alpha _ { T } ^ { * } ) ) = \mathbb { E } ( g ^ { 3 } ( \alpha _ { 0 } ^ { * } ) g ^ { 4 } ( \alpha _ { k } ^ { * } ) ) . } \\ \end{aligned}
$$

where we use (13) and the fact that $\mathbb { E } ( g ^ { 4 } ( \alpha _ { T } ) | \alpha _ { T - k } )$ is bounded. Therefore, we obtain that

$$
\operatorname* { l i m } _ { T \to \infty } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { T - k } ) , g ^ { 4 } ( \alpha _ { T } ) ) = \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { 0 } ^ { * } ) , g ^ { 4 } ( \alpha _ { k } ^ { * } ) ) .
$$

As a result,

$$
\operatorname* { l i m } _ { T \to \infty } \sum _ { k = 1 } ^ { T - 1 } U _ { k , T } = \sum _ { k = 1 } ^ { \infty } \frac { 1 } { 4 8 } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { 0 } ^ { * } ) , g ^ { 4 } ( \alpha _ { k } ^ { * } ) ) .
$$

For the term $\textstyle \sum _ { k = 1 } ^ { T - 1 } \sum _ { t = 1 } ^ { T - k } \operatorname { C o v } ( N _ { 3 } ( t + k ) , N _ { 4 } ( t ) )$ , we can use similar arguments to obtain the limit. Finally, we have

$$
\frac { 1 } { T } \operatorname { C o v } \left( \sum _ { t = 1 } ^ { T } N _ { 3 } ( t ) , \sum _ { t = 1 } ^ { T } N _ { 4 } ( t ) \right) \to \frac { 1 } { 4 8 } \sum _ { k = 0 } ^ { \infty } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { 0 } ^ { * } ) , g ^ { 4 } ( \alpha _ { k } ^ { * } ) ) + \frac { 1 } { 4 8 } \sum _ { k = 1 } ^ { \infty } \operatorname { C o v } ( g ^ { 4 } ( \alpha _ { 0 } ^ { * } ) , g ^ { 3 } ( \alpha _ { k } ^ { * } ) ) .
$$

Then the result follows.

**Lemma G.4.** Under Definition 2.1 and Assumption $3 . 1 ,   4 . 3 ,   4 . 7 ,$ let $N _ { k } ( t ) , k \geq 3$ , represent the number of k-cycles in the graph $G _ { t } .$ Then we have for $1 \leq t \leq T$

(42)

$$
\begin{aligned} { \mathbb { E } ( N _ { 3 } ( t ) ) } & { { } = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) , } \\ { \mathbb { E } ( N _ { 4 } ( t ) ) } & { { } = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) ( n _ { t } - 3 ) } { 8 n _ { t } ^ { 3 } } \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) , } \\ { \operatorname { V a r } ( N _ { 3 } ( t ) ) } & { { } \leq \frac { 1 } { 6 } \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) + \frac { B ^ { 5 } } { 2 n _ { t } } + \frac { 1 } { 3 6 } \operatorname { V a r } ( g ^ { 3 } ( \alpha _ { t } ) ) , } \\ { \operatorname { V a r } ( N _ { 3 } ( t ) ) } & { { } \geq \frac { ( n _ { t } - 2 ) ^ { 2 } } { 6 n _ { t } ^ { 2 } } \mathbb { E } \left( g ^ { 3 } ( \alpha _ { t } ) - \frac { B ^ { 6 } } { n _ { t } ^ { 3 } } \right) + \frac { ( n _ { t } - 2 ) ^ { 4 } } { 3 6 n _ { t } ^ { 4 } } \operatorname { V a r } ( g ^ { 3 } ( \alpha _ { t } ) ) , } \\ { \operatorname { V a r } ( N _ { 4 } ( t ) ) } & { { } \leq \frac { c _ { 4 4 } B ^ { 7 } } { n _ { t } } + \frac { 1 } { 8 } \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) + \frac { 1 } { 6 4 } \operatorname { V a r } ( g ^ { 4 } ( \alpha _ { t } ) ) , } \\ { \operatorname { V a r } ( N _ { 4 } ( t ) ) } & { { } \geq \frac { 1 } { 8 } \frac { ( n _ { t } - 3 ) ^ { 4 } } { n _ { t } ^ { 4 } } \mathbb { E } \left( g ^ { 4 } ( \alpha _ { t } ) - \frac { B ^ { 8 } } { n _ { t } ^ { 4 } } \right) + \frac { ( n _ { t } - 3 ) ^ { 6 } } { 6 4 n _ { t } ^ { 6 } } \operatorname { V a r } ( g ^ { 4 } ( \alpha _ { t } ) ) , } \\ { \operatorname { V a o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t ) ) } & { { } \leq \frac { c _ { 3 4 } B ^ { 6 } } { n _ { t } ^ { 6 } } + \frac { 1 } { 4 8 } \left( \mathbb { E } g ^ { 7 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) \right) , } \\ { \operatorname { V a o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t ) ) } & { { } \geq \frac { ( n  \end{aligned}\tag{43}
$$

where $c _ { 3 4 } , c _ { 4 4 }$ are positive constants and $B > 1$ is the upper bound of $\cdot$ Moreover, for any $r \geq 1$ we have

$$
\operatorname* { m a x } _ { k _ { 1 } , k _ { 2 } \in \{ 3 , 4 \} } \operatorname* { s u p } _ { t } | \operatorname { C o v } ( N _ { k _ { 1 } } ( t ) , N _ { k _ { 2 } } ( t + r ) ) | \leq \frac { 4 } { 9 } B ^ { 7 } L \theta ^ { r } \left( \mu + \mathbb { E } | \alpha _ { 0 } | + \frac { 1 } { 1 - \theta } \mathbb { E } | \varepsilon _ { 1 } | \right) .\tag{44}
$$

Proof. It is straightforward that

$$
\begin{aligned} { } & { { } \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } g ^ { 3 } ( \alpha _ { t } ) , } \\ { } & { { } \mathbb { E } ( N _ { 3 } ( t ) ) = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) , } \\ { } & { { } \mathbb { E } ( N _ { 4 } ( t ) | \alpha _ { t } ) = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) ( n _ { t } - 3 ) } { 8 n _ { t } ^ { 3 } } g ^ { 4 } ( \alpha _ { t } ) , } \\ { } & { { } \mathbb { E } ( N _ { 4 } ( t ) ) = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) ( n _ { t } - 3 ) } { 8 n _ { t } ^ { 3 } } \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) . } \\ \end{aligned}
$$

Moreover, by Proposition 1 in Maugis et al. [2020] (see also Proof of Lemma G.5) and by carefully analyzing the coefficients in the formula, we have

$$
\operatorname { V a r } ( N _ { 3 } ( t ) | \alpha _ { t } ) = \frac { 1 } { 6 } n _ { t } ( n _ { t } - 1 ) ( n _ { t } - 2 ) ( p _ { t } ^ { 3 } - p _ { t } ^ { 6 } ) + \frac { 1 } { 2 } n _ { t } ( n _ { t } - 1 ) ( n _ { t } - 2 ) ( n _ { t } - 3 ) ( p _ { t } ^ { 5 } - p _ { t } ^ { 6 } ) .
$$

Similarly,

$$
\begin{aligned} { \frac { 1 } { 8 } ( n _ { t } - 3 ) ^ { 4 } ( p _ { t } ^ { 4 } - p _ { t } ^ { 8 } ) } & { { } \leq \operatorname { V a r } ( N _ { 4 } ( t ) | \alpha _ { t } ) \leq \frac { 1 } { 8 } g ^ { 4 } ( \alpha _ { t } ) + \frac { c _ { 4 4 } B ^ { 7 } } { n _ { t } } , } \\ { 0 } & { { } \leq \operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t ) | \alpha _ { t } ) \leq \frac { c _ { 3 4 } B ^ { 6 } } { n _ { t } } , } \\ \end{aligned}
$$

where $c . ^ { \prime } \mathbf { s }$ (with arbitrary subscripts) are constants and B is the upper bound of $g .$ Then by the law of total probability, we have

$$
\begin{aligned} { \operatorname { V a r } ( N _ { 3 } ( t ) ) } & { { } = \frac { 1 } { 6 } n _ { t } ( n _ { t } - 1 ) ( n _ { t } - 2 ) \mathbb { E } ( p _ { t } ^ { 3 } - p _ { t } ^ { 6 } ) + \frac { 1 } { 2 } n _ { t } ( n _ { t } - 1 ) ( n _ { t } - 2 ) ( n _ { t } - 3 ) \mathbb { E } ( p _ { t } ^ { 5 } - p _ { t } ^ { 6 } ) } \\ { } & { { } + \frac { ( n _ { t } - 1 ) ^ { 2 } ( n _ { t } - 2 ) ^ { 2 } } { 3 6 n _ { t } ^ { 4 } } \operatorname { V a r } ( g ^ { 3 } ( \alpha _ { t } ) ) , } \\ \end{aligned}
$$

$$
\operatorname { V a r } ( N _ { 4 } ( t ) ) \leq \frac { c _ { 4 4 } B ^ { 7 } } { n _ { t } } + \frac { 1 } { 8 } \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) + \frac { ( n _ { t } - 1 ) ^ { 2 } ( n _ { t } - 2 ) ^ { 2 } ( n _ { t } - 3 ) ^ { 2 } } { 6 4 n _ { t } ^ { 6 } } \operatorname { V a r } ( g ^ { 4 } ( \alpha _ { t } ) ) ,
$$

$$
\operatorname { V a r } ( N _ { 4 } ( t ) ) \geq \frac { 1 } { 8 } ( n _ { t } - 3 ) ^ { 4 } \mathbb { E } ( p _ { t } ^ { 4 } - p _ { t } ^ { 8 } ) + \frac { ( n _ { t } - 1 ) ^ { 2 } ( n _ { t } - 2 ) ^ { 2 } ( n _ { t } - 3 ) ^ { 2 } } { 6 4 n _ { t } ^ { 6 } } \operatorname { V a r } ( g ^ { 4 } ( \alpha _ { t } ) ) ,
$$

$$
\operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t ) ) \leq \frac { c _ { 3 4 } B ^ { 6 } } { n _ { t } } + \frac { ( n _ { t } - 1 ) ^ { 2 } ( n _ { t } - 2 ) ^ { 2 } ( n _ { t } - 3 ) } { 4 8 n _ { t } ^ { 5 } } \left( \mathbb { E } g ^ { 7 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) \right) ,
$$

$$
\operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t ) ) \geq \frac { ( n _ { t } - 1 ) ^ { 2 } ( n _ { t } - 2 ) ^ { 2 } ( n _ { t } - 3 ) } { 4 8 n _ { t } ^ { 5 } } \left( \mathbb { E } g ^ { 7 } ( \alpha _ { t } ) - \mathbb { E } g ^ { 3 } ( \alpha _ { t } ) \mathbb { E } g ^ { 4 } ( \alpha _ { t } ) \right) .
$$

Then the results in (42)-(43) follow. To obtain (44), we note that for $r > 0$

$$
\begin{aligned} { \mathbb { E } ( N _ { 3 } ( t ) N _ { 4 } ( t + r ) | \alpha _ { t } , \alpha _ { t + r } ) } & { { } = \mathbb { E } ( N _ { 3 } ( t ) | \alpha _ { t } ) \mathbb { E } ( N _ { 4 } ( t + r ) | \alpha _ { t + r } ) } \\ { } & { { } = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } g ^ { 3 } ( \alpha _ { t } ) \frac { ( n _ { t + r } - 1 ) ( n _ { t + r } - 2 ) ( n _ { t + r } - 3 ) } { 8 n _ { t + r } ^ { 3 } } g ^ { 4 } ( \alpha _ { t + r } ) . } \\ \end{aligned}
$$

As a result,

$$
\operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t + r ) ) = \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } \frac { ( n _ { t + r } - 1 ) ( n _ { t + r } - 2 ) ( n _ { t + r } - 3 ) } { 8 n _ { t + r } ^ { 3 } } \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { t } ) , g ^ { 4 } ( \alpha _ { t + r } ) ) .\tag{45}
$$

By Lemma G.6, and the fact that g is L-Lipschitz and bounded by $B ,$ we have

$$
| \operatorname { C o v } ( g ^ { 3 } ( \alpha _ { t } ) , g ^ { 4 } ( \alpha _ { t + r } ) ) | \leq 1 6 B ^ { 7 } L \theta ^ { r } \left( \mu + \mathbb { E } | \alpha _ { 0 } | + \frac { 1 } { 1 - \theta } \mathbb { E } | \varepsilon _ { 1 } | \right) .
$$

Consequently,

$$
\begin{aligned} { | \operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 4 } ( t + r ) ) | } & { { } \leq \frac { ( n _ { t } - 1 ) ( n _ { t } - 2 ) } { 6 n _ { t } ^ { 2 } } \frac { ( n _ { t + r } - 1 ) ( n _ { t + r } - 2 ) ( n _ { t + r } - 3 ) } { 8 n _ { t + r } ^ { 3 } } 1 6 B ^ { 7 } L \theta ^ { r } \left( \mu + \mathbb { E } | \alpha _ { 0 } | + \frac { 1 } { 1 - \theta } \mathbb { E } | \varepsilon _ { 1 } | \right) } \\ { } & { { } \leq \frac { 4 } { 9 } B ^ { 7 } L \theta ^ { r } \left( \mu + \mathbb { E } | \alpha _ { 0 } | + \frac { 1 } { 1 - \theta } \mathbb { E } | \varepsilon _ { 1 } | \right) . } \\ \end{aligned}
$$

For $| \operatorname { C o v } ( N _ { 3 } ( t ) , N _ { 3 } ( t + r ) ) | , | \operatorname { C o v } ( N _ { 4 } ( t ) , N _ { 3 } ( t + r ) ) | , | \operatorname { C o v } ( N _ { 4 } ( t ) , N _ { 4 } ( t + r ) ) |$ , the results follows similarly. Then the proof is complete. □

**Lemma G.5.** Let $G \sim \mathcal { G } ( n , p )$ denote an Erdős-Rényi graph with n vertices and edge probability $p .$ Let $N _ { k } , k \geq 3$ , represent the number of k-cycles in G. Then

$$
\begin{aligned} { \mathbb { E } N _ { k } } & { { } = \frac { n ! } { 2 k ( n - k ) ! } p ^ { k } , } \\ { \operatorname { V a r } ( N _ { k } ) } & { { } \leq c _ { k } ^ { 2 } \operatorname* { m a x } _ { i = k , \ldots , 2 k - 1 } ( n p ) ^ { i } , } \\ \end{aligned}
$$

where $c _ { k } > 0$ is a constant only depends on $k .$

Proof. The first result follows from (4.1) in Section 4.1 of Bollobás [2001]. We now proceed to analyze the variance of $N _ { k }$ .

By Proposition 1 in Maugis et al. [2020], we have

$$
\begin{aligned} { \operatorname { V a r } ( N _ { k } ) } & { { } = \sum _ { H \in \mathcal { H } _ { k } } c _ { H } \frac { n ! } { ( n - | V ( H ) | ) ! } ( p ^ { | e ( H ) | } - p ^ { 2 k } ) } \\ { } & { { } \leq \sum _ { H \in \mathcal { H } _ { k } } c _ { H } n ^ { | V ( H ) | } ( p ^ { | e ( H ) | } - p ^ { 2 k } ) } \\ \end{aligned}
$$

where $\mathcal { H } _ { k }$ is the set of unlabeled graphs that can be formed by two copies of k-cycles, and c<sub>H</sub> is a constant that only depends on H (see also, Definition 5 in Maugis et al. [2020]). Note that $k \leq | V ( H ) | \leq | e ( H ) \dot { | } \leq \dot { 2 } k$ , and $| \mathcal { H } _ { k } | , c _ { H }$ are both upper-bounded by a bound that depends only on k. Then we derive that

$$
\operatorname { V a r } ( N _ { k } ) \leq c _ { k } ^ { 2 } \operatorname* { m a x } _ { H \in \mathcal { H } _ { k } } n ^ { | V ( H ) | } ( p ^ { | e ( H ) | } - p ^ { 2 k } ) = c _ { k } ^ { 2 } \operatorname* { m a x } _ { i = k , \ldots , 2 k - 1 } ( n p ) ^ { i } ,
$$

where $c _ { k }$ is a constant only depends on k. The proof is then complete.

**Lemma G.6.** Consider an autoregressive process $\{ \alpha _ { t } \} _ { t = 0 } ^ { T } \mathbf { : }$

$$
\alpha _ { t } - \mu = \theta ( \alpha _ { t - 1 } - \mu ) + \varepsilon _ { t } ,
$$

where $\mu \in \mathbb { R } , \theta \in ( - 1 , 1 )$ , the initial state $\alpha _ { 0 }$ is drawn from a distribution with density $f _ { \alpha } ,$ , and the i.i.d. zero-mean errors $\varepsilon _ { t }$ follow a distribution with density $f _ { \varepsilon }$ . Let $f(x),g(x),x \in$ R be two real-valued functions. Assume that $(i) \mathbb{E} | \alpha_0 | < \infty, \mathbb{E} | \varepsilon_1 | < \infty, (ii)$ sup<sub>x</sub> $| f ( x ) |   \leq   B _ { 1 }$ for some constant $B _ { 1 } > 0 ,$ , and $( i i i ) \: g ( x )$ is L-Lipschitz, $L > 0 .$ Then for any $t \geq 1 , k \geq 1$ , we have

$$
| \operatorname { C o v } ( g ( \alpha _ { t + k } ) , f ( \alpha _ { t } ) ) | \leq C _ { 0 } \theta ^ { k } ,
$$

where $C _ { 0 }$ only depends on $B _ { 1 } , L , \mu , \theta , \mathbb { E } [ \alpha _ { 0 } ] , \mathbb { E } [ \varepsilon _ { 1 } ]$

Proof. For $t \geq 1 , k \geq 1$ , we have

$$
\alpha _ { t + k } = \mu + \theta ^ { k } ( \alpha _ { t } - \mu ) + \sum _ { r = 1 } ^ { k } \theta ^ { k - r } \varepsilon _ { t + r } .\tag{46}
$$

Then we derive that

$$
\begin{aligned} { } & { { } \left| \mathbb { E } \left[ g ( \alpha _ { t + k } ) | \alpha _ { t } \right] - \mathbb { E } \left[ g \left( \mu + \sum _ { r = 1 } ^ { k } \theta ^ { k - r } \varepsilon _ { t + r } \right) \right] \right| } \\ { } & { { } = \left| \mathbb { E } \left[ g \left( \mu + \theta ^ { k } ( \alpha _ { t } - \mu ) + \sum _ { r = 1 } ^ { k } \theta ^ { k - r } \varepsilon _ { t + r } \right) - g \left( \mu + \sum _ { r = 1 } ^ { k } \theta ^ { k - r } \varepsilon _ { t + r } \right) \bigg | \alpha _ { t } \right] \right| } \\ { } & { { } \leq L \theta ^ { k } | \alpha _ { t } - \mu | . } \\ \end{aligned}
$$

By taking expectation with respect to $\alpha _ { t }$ , and applying the expectation inequality, we obtain

$$
\left| \mathbb { E } \left[ g ( \alpha _ { t + k } ) \right] - \mathbb { E } \left[ g \left( \mu + \sum _ { r = 1 } ^ { k } \theta ^ { k - r } \varepsilon _ { t + r } \right) \right] \right| \leq L \theta ^ { k } \mathbb { E } | \alpha _ { t } - \mu | .
$$

Then we have

$$
\left| \mathbb { E } \left[ g ( \alpha _ { t + k } ) | \alpha _ { t } \right] - \mathbb { E } \left[ g ( \alpha _ { t + k } ) \right] \right| \leq L \theta ^ { k } ( | \alpha _ { t } - \mu | + \mathbb { E } | \alpha _ { t } - \mu | ) ,
$$

$$
\begin{aligned} { \left| \operatorname { C o v } ( g ( \alpha _ { t + k } ) , f ( \alpha _ { t } ) ) \right| } & { { } \leq \mathbb { E } \left\{ \left| f ( \alpha _ { t } ) - \mathbb { E } f ( \alpha _ { t } ) \right| \left| \mathbb { E } \left[ g ( \alpha _ { t + k } ) | \alpha _ { t } \right] - \mathbb { E } \left[ g ( \alpha _ { t + k } ) \right] \right| \right\} } \\ { } & { { } \leq L \theta ^ { k } \mathbb { E } \left\{ | f ( \alpha _ { t } ) - \mathbb { E } f ( \alpha _ { t } ) | ( | \alpha _ { t } - \mu | + \mathbb { E } | \alpha _ { t } - \mu | ) \right\} } \\ { } & { { } \leq 4 B _ { 1 } L \theta ^ { k } \mathbb { E } | \alpha _ { t } - \mu | . } \\ \end{aligned}
$$

Similar to (46), we have that

$$
\alpha _ { t } - \mu = \theta ^ { t } ( \alpha _ { 0 } - \mu ) + \sum _ { r = 1 } ^ { t } \theta ^ { t - r } \varepsilon _ { r } .
$$

Then

$$
\mathbb { E } | \alpha _ { t } - \mu | = \mathbb { E } \left| \theta ^ { t } ( \alpha _ { 0 } - \mu ) + \sum _ { r = 1 } ^ { t } \theta ^ { t - r } \varepsilon _ { r } \right| \leq \mu + \mathbb { E } | \alpha _ { 0 } | + \sum _ { r = 1 } ^ { t } \theta ^ { t - r } \mathbb { E } | \varepsilon _ { 1 } | \leq \mu + \mathbb { E } | \alpha _ { 0 } | + \frac { 1 } { 1 - \theta } \mathbb { E } | \varepsilon _ { 1 } | < \infty .
$$

Therefore, the desired result follows.

□

**Lemma G.7.** Consider the same setting as in Lemma $G . 6 .   B y$ Appendix $D ,   \{ \alpha _ { t } \} _ { t \geq 0 }$ admits a unique stationary probability measure π with a density function $f _ { \pi }$ . Define the stationary version $\{ \alpha _ { t } ^ { * } \} _ { t \geq 1 } ^ { - }$ as the result of process of running the procedure with the initial value $\alpha _ { 0 } ^ { * } \sim \pi$ . Then

1. For fixed positive integers $k _ { 1 } , k _ { 2 }$

$$
\operatorname* { l i m } _ { t \to \infty } \operatorname { C o v } ( g ^ { k _ { 1 } } ( \alpha _ { t } ) , g ^ { k _ { 2 } } ( \alpha _ { t } ) ) = \operatorname { C o v } ( g ^ { k _ { 1 } } ( \alpha _ { 1 } ^ { * } ) , g ^ { k _ { 2 } } ( \alpha _ { 1 } ^ { * } ) ) .
$$

2. For any bounded function $h ( x )$ , we have

$$
\begin{aligned} { \frac { \partial } { \partial \mu } \int h ( x ) f _ { \pi } ( x ) d x = } & { { } \sum _ { k = 1 } ^ { \infty } \mathbb { E } \left( h ( \alpha _ { k } ^ { * } ) \left( \frac { \partial } { \partial \mu } \operatorname { l o g } f _ { \varepsilon } ( \alpha _ { 1 } ^ { * } - \mu - \theta ( \alpha _ { 0 } ^ { * } - \mu ) ) \right) \right) , } \\ \end{aligned}
$$

$$
\begin{aligned} { \frac { \partial } { \partial \theta } \int h ( x ) f _ { \pi } ( x ) d x = } & { { } \sum _ { k = 1 } ^ { \infty } \mathbb { E } \left( h ( \alpha _ { k } ^ { * } ) \left( \frac { \partial } { \partial \theta } \operatorname { l o g } f _ { \varepsilon } ( \alpha _ { 1 } ^ { * } - \mu - \theta ( \alpha _ { 0 } ^ { * } - \mu ) ) \right) \right) . } \\ \end{aligned}
$$

Proof. **Proof of 1:** Note that

$$
\begin{aligned} { } & { { } \operatorname { C o v } ( g ^ { k _ { 1 } } ( \alpha _ { t } ) , g ^ { k _ { 2 } } ( \alpha _ { t } ) ) - \operatorname { C o v } ( g ^ { k _ { 1 } } ( \alpha _ { t } ^ { * } ) , g ^ { k _ { 2 } } ( \alpha _ { t } ^ { * } ) ) } \\ { } & { { } = \mathbb { E } ( g ^ { k _ { 1 } + k _ { 2 } } ( \alpha _ { t } ) - g ^ { k _ { 1 } + k _ { 2 } } ( \alpha _ { t } ^ { * } ) ) - \left[ \mathbb { E } g ^ { k _ { 1 } } ( \alpha _ { t } ) \mathbb { E } g ^ { k _ { 2 } } ( \alpha _ { t } ) - \mathbb { E } g ^ { k _ { 1 } } ( \alpha _ { t } ^ { * } ) \mathbb { E } g ^ { k _ { 2 } } ( \alpha _ { t } ^ { * } ) \right] . } \\ \end{aligned}
$$

By (13), $\mathbb { E } ( g ^ { k _ { 1 } + k _ { 2 } } ( \alpha _ { t } ) - g ^ { k _ { 1 } + k _ { 2 } } ( \alpha _ { t } ^ { * } ) ) \to 0 .$ By (13) and the fact that $| g | \leq B$ , we have

$$
\left| \mathbb { E } { g ^ { k _ { 1 } } ( \alpha _ { t } ) } \mathbb { E } { g ^ { k _ { 2 } } ( \alpha _ { t } ) } - \mathbb { E } { g ^ { k _ { 1 } } ( \alpha _ { t } ^ { * } ) } \mathbb { E } { g ^ { k _ { 2 } } ( \alpha _ { t } ^ { * } ) } \right| \leq B \left[ \left| \mathbb { E } { g ^ { k _ { 1 } } ( \alpha _ { t } ) } - \mathbb { E } { g ^ { k _ { 1 } } ( \alpha _ { t } ^ { * } ) } \right| + \left| \mathbb { E } { g ^ { k _ { 2 } } ( \alpha _ { t } ) } - \mathbb { E } { g ^ { k _ { 2 } } ( \alpha _ { t } ^ { * } ) } \right| \right] \to 0 .
$$

Then the result follows by noting that $\mathrm{Cov}(g^{k_1}(\alpha^*_t), g^{k_2}(\alpha^*_t)) = \mathrm{Cov}(g^{k_1}(\alpha^*_1), g^{k_2}(\alpha^*_1))$ due to stationarity.

Proof of 2: Note that the stationary probability density function $f _ { \pi }$ depends on the parameters $( \mu , \theta )$ Throughout the proof, we denote it explicitly by $f _ { \pi , \mu , \theta }$ . By Assumption 4.7(iii) and boundedness of $h ,$ we may differentiate under the integral sign and pass $\partial _ { \mu }$ through the $t \to \infty$ limit by dominated convergence. Then by using $\textstyle \partial _ { \mu } \prod _ { s } f _ { \varepsilon } ( \cdot ) = \big ( \prod _ { s } f _ { \varepsilon } ( \cdot ) \big ) \sum _ { s } \partial _ { \mu } \operatorname { l o g } f _ { \varepsilon } ( \cdot )$ , we have

$$
\begin{aligned} { \frac { \partial } { \partial \mu } \int h ( x ) f _ { \pi , \mu , \theta } ( x ) d x } & { { } = \frac { \partial } { \partial \mu } \prod _ { t \to \infty } \mathbb { E } [ \mathbb { E } ( h ( \alpha _ { t } ^ { * } ) | \alpha _ { 0 } ^ { * } = x _ { 0 } ) ] } \\ { } & { { } = \frac { \partial } { \partial \mu } \operatorname* { l i m } _ { t \to \infty } \mathbb { E } [ \int h ( x _ { t } ) \prod _ { s = 0 } ^ { t - 1 } f _ { \varepsilon } ( x _ { s + 1 } - \mu - \theta ( x _ { s } - \mu ) ) \prod _ { s = 1 } ^ { t } d x _ { s } ] } \\ { } & { { } = \operatorname* { l i m } _ { t \to \infty } \mathbb { E } [ \int h ( x _ { t } ) \frac { \partial } { \partial \mu } \prod _ { s = 0 } ^ { t - 1 } f _ { \varepsilon } ( x _ { s + 1 } - \mu - \theta ( x _ { s } - \mu ) ) \prod _ { s = 1 } ^ { t } d x _ { s } ] } \\ { } & { { } = \operatorname* { l i m } _ { t \to \infty } \mathbb { E } [ \int h ( x _ { t } ) \prod _ { s = 0 } ^ { t - 1 } f _ { \varepsilon } ( x _ { s + 1 } - \mu - \theta ( x _ { s } - \mu ) )  } \\ { } & { { }  ( \sum _ { s = 0 } ^ { t - 1 } \frac { \partial } { \partial \mu } \operatorname { l o g } f _ { \varepsilon } ( x _ { s + 1 } - \mu - \theta ( x _ { s } - \mu ) ) ) \prod _ { s = 1 } ^ { t } d x _ { s } ] } \\ { } & { { } = \operatorname* { l i m } _ { t \to \infty } \mathbb { E } [ \mathbb { E } ( h ( \alpha _ { t } ^ { * } ) ( \sum _ { 0 = 0 } ^ { t - 1 } \frac { \partial } { \partial \mu } \operatorname { l o g } f _ { \varepsilon } ( x _ { s + 1 } - \mu - \theta ( x _ { s } - \mu ) ) ) | \alpha _ { 0 } ^ { * } = x ) ) ] } \\ { } & { { } = \operatorname* { l i m } _ { t \to \infty } \mathbb { E } ( h ( \alpha _ { t } ^ { * } ) ( \sum _ { s = 0 } ^ { t - 1 } \frac { \partial } { \partial \mu } \operatorname { l o g } f _ { \varepsilon } ( \alpha _ { s + 1 } ^ { * } - \mu - \theta ( \alpha _ { s } ^ { * } - \mu ) ) ) ) } \\ { } & { { } = \sum _ { k = 1 } ^ { \infty } \mathbb { E } ( h ( \alpha _ { k } ^ { * } ) ( \frac { \partial } { \partial \mu } \operatorname { l o g } f _ { \varepsilon } ( \alpha _ { 1 } ^ { * } - \mu - \ \end{aligned}
$$

Similarly, we have

$$
\frac { \partial } { \partial \theta } \int h ( x ) f _ { \pi , \mu , \theta } ( x ) d x = \sum _ { k = 1 } ^ { \infty } \mathbb { E } \left( h ( \alpha _ { k } ^ { * } ) \left( \frac { \partial } { \partial \theta } \operatorname { l o g } f _ { \varepsilon } ( \alpha _ { 1 } ^ { * } - \mu - \theta ( \alpha _ { 0 } ^ { * } - \mu ) ) \right) \right) .
$$

## H Additional experiments

This appendix reports additional simulation results and our real data analysis in detail which complement the representative settings presented in the main text and provide a more complete picture of the proposed estimation and inference procedures. Code and instructions for reproducing the experiments in the main text and this appendix are available at [https:](https://github.com/ltp-THU/network_cycle_repro) $: / / \mathrm { g i }$ [thub.com/ltp-THU/ network\_cycle\_repro](https://github.com/ltp-THU/network_cycle_repro).

We first summarize additional estimation results for $( \hat { \mu } , \hat { \theta } )$ across a broader range of parameter configurations. For each configuration, the experiment is repeated 200 times. Table 2 reports the absolute bias, standard deviation (SD), and root mean squared error (RMSE) for both parameters. These metrics jointly characterize systematic deviation, sampling variability, and overall estimation accuracy. Consistent with the theoretical results, the estimation error stabilizes as the number of observed networks $T$ increases, while the magnitude and rate of convergence vary across different true parameter values $( \mu _ { 0 } , \theta _ { 0 } )$

Table 2: Additional simulation results. Each row reports absolute bias $( | \hat { \mu } - \mu _ { 0 } | , | \hat { \theta } - \theta _ { 0 } | )$ , standard deviation $( \mathrm { S D } _ { \mu } , \mathrm { S D } _ { \theta } )$ , and root mean squared error $\mathrm { ( R M S E _ { \mu } }$ , RMSE<sub>θ</sub>) for $( \hat { \mu } , \hat { \theta } )$ . We arrange results in $3 \times 2$ blocks; within each block, T increases from top to bottom and the T column is shared by the two settings in the same row-block.

<table><tr><td></td><td colspan="5"> $( \mu _ { 0 } , \theta _ { 0 } ) = ( - 0 . 5 , 0 )$ </td><td colspan="5"> $( \mu _ { 0 } , \theta _ { 0 } ) = ( - 0 . 5 , 0 . 5 )$ </td></tr><tr><td> $T$ </td><td> $| \hat { \mu } - \mu _ { 0 } |$ </td><td> $\mathrm { S D } _ { \mu }$   $\operatorname { R M S E } _ { \mu }$ </td><td> $| \hat { \theta } - \theta _ { 0 } |$ </td><td> $\mathrm { S D } _ { \theta }$ </td><td> $\mathbf { R M S E } _ { \theta }$ </td><td> $\left| \left| \hat { \mu } - \mu _ { 0 } \right| \right|$ </td><td> $\mathrm { S D } _ { \mu }$ </td><td> $\operatorname { R M S E } _ { \mu }$ </td><td> $| \hat { \theta } - \theta _ { 0 } |$ </td><td> $\mathrm { S D } _ { \theta }$ </td><td>RMSEθ</td></tr><tr><td>100</td><td>0.057</td><td>0.083</td><td>0.101</td><td>0.046 0.052</td><td>0.070</td><td>0.242</td><td>0.439</td><td>0.501</td><td>0.182</td><td>0.284</td><td>0.337</td></tr><tr><td>200</td><td>0.054</td><td>0.065</td><td>0.085</td><td>0.043 0.046</td><td>0.063</td><td>0.193</td><td>0.400</td><td>0.444</td><td>0.140</td><td>0.265</td><td>0.300</td></tr><tr><td>400</td><td>0.041</td><td>0.057</td><td>0.070</td><td>0.036 0.040</td><td>0.054</td><td>0.112</td><td>0.286</td><td>0.308</td><td>0.074</td><td>0.187</td><td>0.201</td></tr><tr><td>500</td><td>0.045</td><td>0.050</td><td>0.068</td><td>0.037 0.039</td><td>0.054</td><td>0.139</td><td>0.316</td><td>0.345</td><td>0.096</td><td>0.223</td><td>0.243</td></tr><tr><td>600</td><td>0.042</td><td>0.048</td><td>0.064</td><td>0.038 0.037</td><td>0.053</td><td>0.099</td><td>0.237</td><td>0.257</td><td>0.061</td><td>0.158</td><td>0.169</td></tr><tr><td></td><td></td><td></td><td> $( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 , 0 )$ </td><td></td><td></td><td></td><td></td><td> $( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 , 0 . 1 )$ </td><td></td><td></td><td></td></tr><tr><td> $T$ </td><td> $| \hat { \mu } - \mu _ { 0 } |$ </td><td> $\mathrm { S D } _ { \mu }$ </td><td> $\operatorname { R M S E } _ { \mu }$ </td><td> $| \hat { \theta } - \theta _ { 0 } |$ </td><td> $\mathbf { R M S E } _ { \theta }$   $\mathrm { S D } _ { \theta }$ </td><td> $\big | | \hat { \mu } - \mu _ { 0 } |$ </td><td> $\mathrm { S D } _ { \mu }$ </td><td> $\operatorname { R M S E } _ { \mu }$ </td><td> $| \hat { \theta } - \theta _ { 0 } |$ </td><td> $\mathrm { S D } _ { \theta }$ </td><td> $\mathbf { R M S E } _ { \theta }$ </td></tr><tr><td>100</td><td>0.044</td><td>0.168</td><td>0.174</td><td>0.047</td><td>0.150 0.157</td><td>0.015</td><td>0.219</td><td>0.220</td><td>0.024</td><td>0.186</td><td>0.187</td></tr><tr><td>200</td><td>0.029</td><td>0.145</td><td>0.147</td><td>0.029</td><td>0.121 0.124</td><td></td><td>0.056 0.173</td><td>0.182</td><td>0.056</td><td>0.154</td><td>0.164</td></tr><tr><td>400</td><td>0.031</td><td>0.131</td><td>0.135</td><td>0.034</td><td>0.121 0.126</td><td></td><td>0.155 0.059</td><td>0.166</td><td>0.059</td><td>0.138</td><td>0.150</td></tr><tr><td>500 600</td><td>0.016</td><td>0.114</td><td>0.115</td><td>0.020</td><td>0.106 0.108</td><td>0.056</td><td>0.141</td><td>0.152</td><td>0.057</td><td>0.130</td><td>0.142</td></tr><tr><td></td><td>0.024</td><td>0.112</td><td>0.115</td><td>0.028 0.106</td><td>0.110</td><td>0.057</td><td>0.145</td><td>0.156</td><td>0.056</td><td>0.133</td><td>0.145</td></tr><tr><td></td><td colspan="5"> $( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 , 0 . 3 )$ </td><td colspan="5"> $( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 . 1 , 0 . 1 )$ </td><td></td></tr><tr><td>T</td><td> $| \hat { \mu } - \mu _ { 0 } |$ </td><td> $\mathrm { S D } _ { \mu }$ </td><td> $\operatorname { R M S E } _ { \mu }$ </td><td> $| \hat { \theta } - \theta _ { 0 } |$ </td><td> $\mathrm { S D } _ { \theta }$ </td><td> $\mathbf { R M S E } _ { \theta }$ </td><td> $| \hat { \mu } - \mu _ { 0 } |$ </td><td> $\operatorname { R M S E } _ { \mu }$   $\mathrm { S D } _ { \mu }$ </td><td> $| \hat { \theta } - \theta _ { 0 } |$ </td><td> $\mathrm { S D } _ { \theta }$ </td><td> $\mathbf { R M S E } _ { \theta }$ </td></tr><tr><td>100</td><td>0.045</td><td>0.353</td><td>0.356</td><td>0.025</td><td>0.226</td><td>0.227</td><td>0.063</td><td>0.241 0.249</td><td>0.033</td><td>0.187</td><td>0.189</td></tr><tr><td>200</td><td>0.015</td><td>0.277</td><td>0.277</td><td>0.030</td><td>0.200</td><td>0.203</td><td>0.210 0.065</td><td>0.220</td><td>0.046</td><td>0.180</td><td>0.186</td></tr><tr><td>400</td><td>0.006</td><td>0.216</td><td>0.216</td><td>0.024</td><td>0.165 0.163</td><td></td><td>0.046 0.162</td><td>0.169</td><td>0.033</td><td>0.141</td><td>0.145</td></tr><tr><td>500</td><td>0.010</td><td>0.196</td><td>0.196</td><td>0.014</td><td>0.148</td><td>0.149</td><td>0.031 0.136</td><td>0.139</td><td>0.027</td><td>0.126</td><td>0.129</td></tr><tr><td>600</td><td>0.002</td><td>0.174</td><td>0.174</td><td>0.019</td><td>0.133</td><td>0.134</td><td>0.018</td><td>0.129 0.130</td><td>0.015</td><td>0.123</td><td>0.124</td></tr></table>

We additionally conducted a paired simulation to compare the original innovations $\varepsilon _ { t } \sim \operatorname { E x p } ( 1 )$ with the centered innovations $\widetilde { \varepsilon } _ { t } = \varepsilon _ { t }   -   1$ . The corresponding location parameters satisfy $\bar { \mu } = \mu { + } 1 / ( 1 { - } \theta )$ so that

$$
\alpha _ { t } - \mu = \theta ( \alpha _ { t - 1 } - \mu ) + \varepsilon _ { t } \quad \Longleftrightarrow \quad \alpha _ { t } - \bar { \mu } = \theta ( \alpha _ { t - 1 } - \bar { \mu } ) + \widetilde { \varepsilon } _ { t } .
$$

Thus, $\mu$ is a location parameter, whereas $\bar { \mu }$ is the stationary marginal mean. Within each repetition, the two representations use the same exponential draws and initial latent state. Table 3 reports the resulting absolute empirical biases and standard deviations.

The estimates of θ are identical under the two parameterizations. Moreover, $\hat { \overline { { \mu } } }   -   1 / ( 1   -   \hat { \theta } )$ agrees with $\hat { \mu }$ up to a numerical discrepancy of $2 . 2 2 \times 1 \dot { 0 } ^ { - 1 6 }$ . The two location-bias columns concern different parameters and therefore should not be interpreted as estimation errors for the same estimand.

Our simulation study is divided into two stages. The repeated parameter estimation experiments are conducted on a CPU cluster with Intel Xeon 6258R CPUs (2.7 GHz, 28 cores) under Linux CentOS 7.9. The inference and post-processing steps are completed on a MacBook Air (Apple M4, 16 GB RAM, macOS). These experiments indicate that the proposed method is not computationally demanding and does not rely on high-end hardware. Figure 2 further illustrates the computation time as a function of $T$ across different parameter settings, showing that the overall runtime remains moderate.

Table 3: Additional paired simulation under the original and centered-innovation parameterizations. Each entry reports the absolute empirical bias with empirical standard deviation in parentheses. The values of $\bar { \mu } _ { 0 }$ displayed below are rounded.

<table><tr><td> $T$ </td><td colspan="2"> $\hat { \theta }$   $\widehat { \mu }$   $\hat { \mu }$ </td></tr><tr><td colspan="4"> $( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 . 1 , 0 . 1 ) , ( \bar { \mu } _ { 0 } , \theta _ { 0 } ) \approx ( 1 . 2 1 1 , 0 . 1 )$ </td></tr><tr><td>100 200 400 500 600</td><td>(0.255) 0.093 0.076 (0.195) 0.065 0.052 (0.155) 0.032 0.034 (0.155) 0.037 0.031 (0.125) 0.017 0.019</td><td>(0.157) (0.191) 0.061 (0.106) (0.168) 0.046 (0.071) 0.025 (0.138) (0.072) 0.026 (0.139 (0.051) 0.011 (0.119)</td></tr><tr><td>0.035 100 (0.373)</td><td colspan="2"> $( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 , 0 . 3 ) , ( \bar { \mu } _ { 0 } , \theta _ { 0 } ) \approx ( 1 . 4 2 9 , 0 . 3 )$  (0.239)</td></tr><tr><td>200 0.018 400 0.041 500 0.009 600 0.002</td><td>0.088 (0.289) 0.044 (0.230) 0.044 (0.197) 0.012 0.009 (0.184)</td><td>(0.238) 0.031 0.028 (0.176) (0.199) (0.137) (0.166) 0.001 (0.107) 0.029 (0.151) (0.103) (0.138) 0.022</td></tr></table>

![](images/page_32_chart_3.jpg)

Figure 2: Average estimation computation time as a function of $T$ under different parameter settings.

We further report additional inference results based on the confidence region (8). Figure 3 displays the empirical rejection probabilities (power) of the associated test as a function of T for all parameter configurations considered in the simulation study, together with the corresponding curve under the null hypothesis $H _ { 0 } : ( \mu _ { 0 } , \theta _ { 0 } ) = ( 0 , 0 )$ . Across all alternatives, the rejection probability increases with $T$ and with the departure from the null, while the null curve remains close to the nominal significance level. These results complement the representative power curves shown in the main text and further illustrate the reliability of the proposed inference procedure over a wide range of settings.

![](images/page_33_chart_0.jpg)

Figure 3: Empirical rejection probabilities (power) as a function of the sample size T for different parameter configurations $( \mu _ { 0 } , \theta _ { 0 } )$ . Each curve corresponds to a fixed alternative, with the null hypothesis $H _ { 0 } : ( \mu _ { 0 } , \theta _ { 0 } ) = \dot { ( 0 , 0 ) }$ included for reference at significance level $\alpha = 0 . 0 5$

We apply the proposed inference procedure to Enron email dataset [Klimt and Yang, 2004], which is publicly available and can be downloaded from [https://www.kaggle.com/datasets/wcukierski/enron-email-dataset/data](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset/data). The raw dataset consists of email messages exchanged among users over multiple years. Our analysis relies exclusively on email headers, extracting senders, recipients from the To and Cc fields, and timestamps, while discarding message bodies and attachments. Email addresses are normalized, anonymized via cryptographic hashing, and emails are aggregated into weekly time windows. Within each week, we construct an undirected simple graph by adding an edge between a sender and each recipient, removing self-loops and duplicate edges. To control network size and ensure scalability, we adopt a fixed-size min-hash–based node sampling scheme with at most 500 nodes per week and retain only edges among sampled nodes. For each weekly network, we compute motif-based summaries including the numbers of triangles and 4-cycles, yielding a time series of $T = 1 9 9$ weekly observations after filtering extremely sparse windows. The network size used in estimation is the observed vertex count $n _ { t } = | V ( G _ { t } )$ | of each retained weekly network. Our analysis concerns sampled Enron networks: network sizes are controlled by the node-sampling procedure, while the retained edges are actual email connections among sampled nodes.

The hypothesis test is conducted using the same estimation, variance approximation, and confidence region construction as described in the numerical evaluation section of the main article (Section 5). We test the white-noise null hypothesis $H _ { 0 } : ( \mu , \theta ) = ( 0 , 0 )$ as defined in the main text. Under Gaussian innovations $( \varepsilon _ { t } \sim \mathcal { N } ( 0 , 1 ) )$ , the estimates are $\hat { \mu } = 1 . 8 6 6$ and $\hat { \theta } = - 0 . 1 2 6$ , with a p-value smaller than 0.001. Under Exponential innovations $( \dot { f _ { \varepsilon } } ( x )   =   e ^ { - x } \mathbf { 1 } _ { x > 0 } )$ , we obtain $\hat { \mu } = - 0 . 3 5 3$ and $\hat { \theta } = - 0 . 1 3 5$ , again with a p-value smaller than 0.001, leading to rejection of the null at the 5% level. These results consistently reject the white-noise hypothesis, indicating nontrivial temporal dependence in the Enron email network and illustrating the applicability of the proposed method to large-scale, noisy real data.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and introduction clearly state the core contributions: sparse autoregressive Erdos-Rényi modeling for size-varying temporal networks, asymptotic theory ˝ for cycle counts, and method-of-moments estimation with inference.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The paper discusses assumptions and scope limitations (known innovation density, homogeneous Erdos-Rényi setting), and explicitly lists future directions on misspec- ˝ ification robustness and model extensions.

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

Justification: Assumptions are explicitly stated, results are formally stated and numbered, and complete proofs and technical derivations are provided in the appendix.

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

Justification: The submission reports simulation design, parameter grids, sample sizes, repetitions, and real-data preprocessing details sufficient to reproduce the main reported findings.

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

Answer: [No]

Justification: To mitigate the risk of premature use or appropriation of our method before the end of the anonymity and review period, we have opted not to release the code at submission time. We are prepared to release the code with detailed instructions after the NeurIPS disclosure period, contingent on acceptance. The datasets used are publicly available and cited appropriately.

Guidelines:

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

Justification: Experimental settings are described with simulation mechanism, parameter configurations, repeated runs, inference target and decision rule, and real-data transformation pipeline.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: The paper reports standard deviations from repeated simulations, empirical coverage of a 95% confidence region, rejection probabilities under alternatives, and real-data p-values.

## Guidelines:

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

Justification: Compute resources and runtime information are provided, including CPU cluster specifications, local machine specs, and computation-time results.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The research adheres to the NeurIPS Code of Ethics. The datasets used are publicly available and non-sensitive, and the algorithms proposed do not pose known ethical or societal risks.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [N/A]

Justification: There is no societal impact of the work performed.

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

Justification: The paper does not release any high-risk models or datasets and poses no identifiable risk of misuse. It uses only publicly available, well-documented data.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: The paper cites the original creators of the datasets used. The data used is publicly available for academic use, and appropriate attribution is given.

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

Justification: The paper introduces a methodology but does not release new datasets, model checkpoints, or code assets as part of this submission.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve any human subjects or crowdsourced data collection.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

## Answer: [N/A]

Justification: This study does not involve human subjects and does not require IRB approval. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: No large language models (LLMs) were used as part of the method development, experimentation, or analysis.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.