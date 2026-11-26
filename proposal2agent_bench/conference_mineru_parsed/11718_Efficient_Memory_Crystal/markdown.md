# Efficient Memory Crystallization for Graph Learning under Non-Stationary Distribution Shifts

**Yue Hou**<sup>1,2</sup>**, Ruomei Liu**<sup>1</sup>, Yingke $\mathbf { S } \mathbf { u } ^ { 2 } ,$ **, Junran Wu**<sup>1∗</sup>**, Ke Xu**<sup>1</sup>,

<sup>1</sup>State Key Laboratory of Complex & Critical Software Environment, Beihang University <sup>2</sup>Shen Yuan Honors College, Beihang University

{hou\_yue, rmliu, suyingke, wu\_junran, kexu}@buaa.edu.cn

## Abstract

Deep graph learning models deployed in real-world systems often need to cope with non-stationary environments, where the underlying graph distribution drifts continually over time. Prevailing solutions rely on training auxiliary generative modules to synthesize memory graphs for cross-domain adaptation, which incurs substantial computational overhead and scales poorly under prolonged distribution shifts. We argue that a more economical path exists: rather than generating memory, one can crystallize it. To this end, we propose Efficient Memory Crystallization (EMC), a training-free test-time framework that distills each incoming graph domain into a compact, semantically faithful memory through a closed-form solution to a memory-oriented distribution-matching objective, thereby eliminating redundant domain information under continual covariate shifts. To preserve both generalizability and adaptability as the model traverses a long sequence of target domains, EMC further models inter-domain dependencies through stateevolving memories and admits a theoretically grounded, tighter generalization error bound than direct adaptation. Extensive experiments demonstrate the superior performance of EMC over state-of-the-art baselines on graphs under non-stationary distribution shifts, while reducing average runtime by 87.4% and GPU memory consumption by 92.4% relative to the recent competitor, making continual graph adaptation practical at scale.

## 1 Introduction

Graph-structured data is ubiquitous in real-world applications such as social network analysis, recommender systems, and epidemiological modeling. To effectively learn from such data, Graph Neural Networks (GNNs) [19, 46] have emerged as powerful models that integrate node features and structural information through neighborhood aggregation. While GNNs have demonstrated impressive performance under the assumption that training and testing data follow the same distribution, this assumption is often violated in practice due to distribution shift, that is, a mismatch between the training (source) and testing (target) distributions which poses a major challenge to the generalization ability of deep models. To bridge this gap, Graph Domain Adaptation (GDA) methods aim to transfer knowledge from the source domain to the target domain by mitigating the distributional discrepancy.

In real-world scenarios, the source data is often inaccessible during test time due to privacy or business constraints, making the adaptation problem more challenging. Moreover, the GNN model frequently operates in non-stationary environments, where the target graph distribution drifts continually over time. Transferring knowledge from the source domain to entirely unseen target domains can introduce inductive bias, which exacerbates catastrophic forgetting and degrades the model’s generalization ability to future domains, especially when distribution shifts arrive in a continual stream rather than a single jump, as illustrated in Figure 1. This necessitates addressing the problem of graph learning under non-stationary distribution shifts at test time.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author</span></small>

Recently, there has been a growing research trend focusing on single-step domain adaptation, typically employing techniques such as Maximum Mean Discrepancy [8] and adversarial learning [5, 32, 47]. However, these approaches inevitably fall short when the model is exposed to distribution shifts that arrive continually across time or domains. As graph data evolves, models encounter new domains that require ongoing adaptation, while simultaneously losing the ability to perform well on previously seen graphs, which leads to catastrophic forgetting. To mitigate catastrophic forgetting, Continual Learning [37, 38, 48–50] has emerged as a promising direction. These methods typically adopt replay mechanisms, where the model periodically revisits selected or generated historical data to reinforce prior knowledge. Such strategies help balance training cost with long-term knowledge retention. However, most existing approaches rely on labeled data to guide mem-

![](images/page_1_image_2.jpg)

Figure 1: A general paradigm of test-time adaptation under non-stationary distribution shifts. Compared with the first row, which directly adapts the model on the test data without modeling interdomain relations or intra-domain redundancy, the second row illustrates our EMC, which crystallizes each domain into a compact memory and explicitly considers these factors to maintain both generalizability and adaptability, thereby ensuring efficiency and effectiveness.

ory selection and replay, making them ill-suited for the test-time setting where labels are unavailable. Although GCAL [31] attempts to improve cross-domain adaptation by training an auxiliary generative module to synthesize memory graphs, its dependence on a separately trained generator introduces substantial computational overhead and limits its practicality under prolonged drift. Furthermore, as shown in Figure 1, current methods under test-time settings with continual drift often ignore the inter-domain relationships and the redundancy within each domain that is irrelevant to the underlying semantic information. We summarize that a desirable framework for adapting graph models under non-stationary distribution shifts at test time should pursue three core objectives: ensuring the model’s **generalizability**, maintaining its **adaptability** to novel domains, and **mitigating forgetting** throughout the continual adaptation process, all in a memory- and computation-efficient manner.

In this paper, we argue that a more economical path exists: rather than generating memory through a separately trained module, one can crystallize it directly from each incoming graph in closed form. We instantiate this idea as **EMC** (Efficient Memory Crystallization), a testtime framework for graph learning under non-stationary distribution shifts. Specifically, we introduce a memory- and computation-efficient

![](images/page_1_chart_6.jpg)

![](images/page_1_chart_7.jpg)

Figure 2: Runtime and GPU memory cost comparison between baseline GCAL and EMC.

procedure that crystallizes each incoming graph domain into a compact, semantically faithful memory through a closed-form solution to a memory-oriented distribution-matching objective, eliminating redundant domain information under continual covariate shifts. To preserve both generalizability and adaptability as the model traverses a long sequence of target domains, we further model inter-domain dependencies through state-evolving memories. We theoretically establish that the generalization error bounds with crystallized memories (from source to target domain) and with state-evolving memories (during continual adaptation on target domains) are both tighter than directly adapting the model on the target domain without such mechanisms, ensuring effectiveness. Extensive experiments on real-world datasets demonstrate the superiority of EMC over state-of-the-art (SOTA) baselines. A comparison of runtime and GPU memory cost between EMC and the recent baseline GCAL [31] across four benchmarks under continual drift is shown in Figure 2. Notably, EMC achieves substantial efficiency gains, requiring on average **87.4% less runtime** and **92.4% less GPU memory** across all datasets. The contributions of this work are as follows:

• We propose an efficient and effective framework, EMC, for graph learning under non-stationary distribution shifts at test time. To the best of our knowledge, this is the first approach to integrate closed-form memory crystallization with state-evolving adaptation without requiring any additional model training at test time.

![](images/page_2_image_0.jpg)

Figure 3: The framework of EMC. (1) Multi-hop feature propagation on the input graph $G ^ { t } .   ( 2 )   \mathrm { A }$ closed-form solution to the memory-oriented distribution-matching objective crystallizes the domainspecific memory $\tilde { G } ^ { t }$ . (3) The state evolving field models the correlation across consecutive domains. (4) Tighter generalization error upper bounds guarantee effectiveness. (5) The adaptation loss updates the parameters $\Theta _ { t - 1 }   \rightarrow   \Theta _ { t }$

• We introduce a memory-oriented distribution-matching objective with a closed-form solution for memory construction. We further model inter-domain dependencies through state-evolving memories and derive tighter generalization error bounds.

• Extensive experiments validate the effectiveness and efficiency of EMC, showing superior performance compared to existing SOTA methods, while reducing average runtime by 87.4% and GPU memory consumption by 92.4% relative to the recent competitor.

## 2 Preliminaries

**Problem Setup.** We consider the task of test-time adaptation on graphs under non-stationary distribution shifts. Given a GNN model $f ( G ^ { ( s ) } ; \pmb { \Theta } _ { 0 } ) \rightarrow \mathcal { Y }$ that is pre-trained on one or multiple source graphs $G ^ { ( s ) }$ drawn from the source distribution $\mathbb { P } _ { \mathcal { S } } ( G , Y )$ , where $\Theta _ { 0 }$ denotes the parameters of the pre-trained GNN encoder and $\{ Y \} \in { \mathcal { Y } }$ is the label set. The target data is represented as a sequence of graphs $\mathcal { T } = \{ G ^ { t } \} _ { t = 1 } ^ { T }$ containing $T$ test samples drawn from the marginalized target distribution. Each graph $G ^ { ( t ) }   =   \{ \mathbf { A } ^ { ( t ) } , \mathbf { X } ^ { ( t ) } \}   \in   \mathbb { P } _ { \mathcal { T } } ( G )$ corresponds to the t-th target domain, where $\mathbf { A } ^ { ( t ) }   \in   \mathbb { R } ^ { N _ { t } \times \overline { { N _ { t } } } }$ is the adjacency matrix with $N _ { t }$ nodes, and $\mathbf { X } ^ { ( t ) }   \in   \mathbb { R } ^ { N _ { t } \times d }$ is the node feature with d-dimensional attributes. We use $G ^ { t }$ to specifically denote the graph from the t-th target domain in the arrival order, and $G ^ { ( t ) }$ as a generic notation when the index (t) may refer to any past or current domain in $\{ 1 , \ldots , T \}$ With the covariate shift assumption, i.e., $\dot { \mathbb { P } _ { \mathcal { S } } ( G ) } \neq \mathbb { P } _ { \mathcal { T } } ( \dot { G ) }$ and $\mathbb { P } _ { \mathcal { S } } ( Y | G ) = \mathbb { P } _ { \mathcal { T } } ( Y | G )$ , we aim to continually adapt the model parameters from $\Theta _ { t - 1 } \; \mathrm { t o } \; \Theta _ { t }$ to maintain the generalizability and adaptability<sup>2</sup> on target samples from $\mathbb { P } _ { \mathcal { T } } ( G )$ , while mitigating the risk of catastrophic forgetting on previously encountered domains. We summarize the frequently used notations in Appendix A.

## 3 Methodology

In this section, we elaborate on the proposed efficient test-time framework EMC with its overall pipeline shown in Figure 3. To efficiently extract low-dimensional representations with reduced redundancy within each domain, we first reformulate a memory-oriented distribution-matching objective and derive a closed-form solution that crystallizes each incoming domain into a compact, semantically faithful memory. To enable continual adaptation by capturing inter-domain relationships, we then propose state-evolving memories, which yield a tighter generalization error bound.

## 3.1 Efficient Memory Crystallization

The original input graphs exhibit covariate shifts across domains and redundancies within each sample, which are unrelated to the underlying semantic information. To retain only the representative characteristics of each domain, we crystallize a domain-specific memory as a low-rank surrogate graph that approximates the original graph in the embedding space.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">2<sub>A</sub> detailed discussion on the concepts and distinctions between generalizability and adaptability is in Appendix D.3.</span></small>

**Structure-aware Feature Propagation.** Given an input graph $G ^ { ( t ) } = \{ \mathbf { A } , \mathbf { X } \}$ , the non-parametric feature propagation module is deployed to smooth the node features at the K-th order as $\mathbf { H } = \hat { \mathbf { A } } ^ { K } \mathbf { X }$ where $\hat { \mathbf { A } } = \tilde { \mathbf { D } } ^ { \frac { 1 } { 2 } } \tilde { \mathbf { A } } \tilde { \mathbf { D } } ^ { \frac { 1 } { 2 } }$ is the normalized adjacency matrix with self-loops, and D˜ is the degree matrix for $\tilde { \mathbf { A } } = \mathbf { A } + \mathbf { I }$ . This propagation scheme can be replaced with other alternatives, such as SGC [39] and personalized PageRank (PPR) [29]. Higher-order propagation produces increasingly smooth features that capture more global structural information.

To preserve semantic structure, we apply class-wise node partitioning, which divides the $| C _ { i } |$ nodes assigned to class i into $| C _ { i } ^ { \prime } |$ non-overlapping sub-classes $\{ S _ { 1 } ^ { i } , . . . , \tilde { S } _ { | C _ { i } ^ { \prime } | } ^ { i } \}$ . At test time, the class assignment is guided by the model’s predicted semantics, which serve as semantic anchors for grouping nodes with similar semantic content rather than as supervisory targets. Each node k further carries a confidence score $r _ { k }$ that down-weights uncertain contributions during aggregation; a detailed discussion of this design is deferred to Appendix B.3. The node mapping function of this partition is defined as $\pi ^ { i } \colon \{ \overset { \mathbf { c } } { 1 , \dots , } | C _ { i } | \} \to \{ 1 , \overset { \mathbf { r } } { \dots , } | C _ { i } ^ { \prime } | \}$ , and the class-wise aggregation matrix $\mathbf { R } ^ { i } \in \mathbb { R } ^ { | C _ { i } ^ { \prime } | \times | C _ { i } | }$ is formulated as

$$
\mathbf { R } _ { j , k } ^ { i } = \left\{ \begin{aligned} & r _ { k } / \tau & & \text { if } \pi ^ { i } ( k ) = j , \\ & 0 & & \text { otherwise, } \end{aligned} \right.\tag{1}
$$

where $\tau$ is a temperature parameter. Aggregated embeddings for class i are obtained as $\mathbf { H } _ { i } ^ { \prime } = \hat { \mathbf { R } } ^ { i } \mathbf { H } _ { i } ,$ where $\hat { \mathbf { R } } ^ { i }$ is the row-normalized version of $\mathbf { R } ^ { i }$ and $\mathbf { H } _ { i }$ collects the propagated features of nodes in class i. The full aggregation matrix is constructed by stacking all class-wise aggregation matrices block-diagonally as $\hat { \mathbf { P } } = \mathrm { d i a g } ( \hat { \mathbf { R } } ^ { 1 } , . . . , \hat { \mathbf { R } } ^ { C } )$ , where $C$ is the total number of classes.

**Memory-oriented Distribution Matching.** We denote the memory crystallized from $G ^ { ( t ) }$ as $\tilde { G } ^ { ( t ) } = \{ \mathbf { A } ^ { \prime } , \mathbf { X } ^ { \prime } \}$ . To ensure that the memory faithfully represents the original graph, we reformulate a memory-oriented distribution-matching objective between the representations of the original graph and its memory.

**Proposition 3.1.** After multi-hop propagation, let $\mathbf { Z } = \mathbf { H } \mathbf { \Psi } = \hat { \mathbf { A } } ^ { K } \mathbf { X } \mathbf { \Psi }$ and $\mathbf { Z } ^ { \prime } = \mathbf { H } ^ { \prime } \mathbf { \Psi } = \hat { \mathbf { A } } ^ { \prime K } \mathbf { X } ^ { \prime } \mathbf { \Psi }$ denote the representations of the original graph $G ^ { ( t ) }$ and its memory $\tilde { G } ^ { ( t ) }$ respectively, where Ψ is the learnable linear weight of the GNN encoder and Φ is the distribution over its parameter configurations. To directly align the distribution of the input domain with that of its memory, the discrepancy between the propagated features should be minimized as:

$$
\operatorname* { m i n } _ { \tilde { G } ^ { ( t ) } } \mathop { \mathbb { E } } _ { \mathbf { \Psi } \sim \Phi } \left\| \mathbf { P } ^ { \prime } \mathbf { H } ^ { \prime } \mathbf { \Psi } - \mathbf { P } \mathbf { H } \mathbf { \Psi } \right\| ^ { 2 } .\tag{2}
$$

Assuming that nodes in $\tilde { G } ^ { ( t ) }$ are organized in ascending order, $\mathbf { P } ^ { \prime }$ degenerates into the identity matrix I. Then, the distribution matching objective can be upper-bounded by:

$$
\mathop { \mathbb { E } } _ { \mathbf { \Psi } \sim \Phi } \left\| \mathbf { H } ^ { \prime } \mathbf { \Psi } - \hat { \mathbf { P } } \mathbf { H } \mathbf { \Psi } \right\| ^ { 2 } \leq \mathop { \mathbb { E } } _ { \mathbf { \Psi } \sim \Phi } \left\| \mathbf { H } ^ { \prime } - \hat { \mathbf { P } } \mathbf { H } \right\| ^ { 2 } \| \mathbf { \Psi } \| ^ { 2 } \thinspace .\tag{3}
$$

Proof for Proposition 3.1 is provided in Appendix C.1. The expectation $\mathbb { E } _ { \Psi \sim \Phi }$ is a technical device that yields a bound holding uniformly over the encoder parameter space; it is not a random projection.

**Remark.** The reformulated objective aligns the essential semantic information between the input graph and its crystallized memory. Since $\mathbf { \Psi }$ is independent of both $\tilde { G } ^ { ( t ) }$ and ${ \hat { \mathbf { P } } } ,$ we can minimize the upper bound by:

$$
\operatorname { a r g } \operatorname* { m i n } _ { \tilde { G } ^ { ( t ) } , \hat { \mathbf { P } } } \left\| \mathbf { H } ^ { \prime } - \hat { \mathbf { P } } \mathbf { H } \right\| ^ { 2 } .\tag{4}
$$

**Redundancy-eliminated Memory Construction.** According to Proposition 3.1, we expect a symmetric encoding procedure between the original $G ^ { ( t ) }$ and its crystallized memory $\tilde { G } ^ { ( t ) }$ . Therefore, our objective is to construct $\mathbf { A } ^ { \prime }$ and $\mathbf { X } ^ { \prime }$ satisfying $\hat { \mathbf { A } } ^ { \prime K } \mathbf { X } ^ { \prime } = \mathbf { H } ^ { \prime }$ . To this end, we utilize the pre-defined graph structure and obtain $\mathbf { X } ^ { \prime }$ in closed form. Specifically, we construct the structure via a similarity-based thresholding scheme:

$$
\mathbf { A } _ { i , j } ^ { \prime } = \left\{ \begin{aligned} { 1 \quad } & { { } \mathrm { i f } \: \cos ( \mathbf { H } _ { i } ^ { \prime } , \mathbf { H } _ { j } ^ { \prime } ) > \tau , } \\ { 0 \quad } & { { } \mathrm { o t h e r w i s e } , } \end{aligned} \right.\tag{5}
$$

where $\cos ( \cdot , \cdot )$ measures the cosine similarity and τ is the hyper-parameter for graph sparsification. To ensure that the reconstructed features change smoothly between connected nodes, we introduce the Dirichlet energy constraint [18] into the feature reconstruction loss to quantify the smoothness of graph signals. The optimization objective for $\mathbf { X } ^ { \prime }$ is then formulated as:

$$
\operatorname { a r g } \operatorname* { m i n } _ { \mathbf { X } ^ { \prime } } \left\| \hat { \mathbf { A } } ^ { \prime K } \mathbf { X } ^ { \prime } - \mathbf { H } ^ { \prime } \right\| ^ { 2 } + \alpha \operatorname { t r } ( \mathbf { X } ^ { \prime \top } \mathbf { L } ^ { \prime } \mathbf { X } ^ { \prime } ) ,\tag{6}
$$

where $\mathbf { L } ^ { \prime } = \mathbf { D } ^ { \prime } - \mathbf { A } ^ { \prime }$ is the Laplacian matrix, $\mathbf { D } ^ { \prime }$ is the degree matrix, and α controls the smoothness strength.

**Proposition 3.2.** Assume that $\tilde { G } ^ { ( t ) } = \{ \mathbf { A } ^ { \prime } , \mathbf { X } ^ { \prime } \}$ is the crystallized memory of an input graph; the closed-form solution of Eq. (6) takes the form $\dot { \mathbf { X } ^ { \prime } } = ( \mathbf { Q } ^ { \top } \mathbf { Q } + \alpha \mathbf { L } ^ { \prime } ) ^ { - 1 } \mathbf { Q } ^ { \top } \mathbf { H } ^ { \prime }$ , where $\mathbf { Q } = \hat { \mathbf { A } } ^ { \prime K }$

Proof Sketch. Taking the first- and second-order partial derivatives of the objective in Eq. (6) with respect to $\mathbf { X } ^ { \prime }$ shows that the objective is positive definite. Therefore, the closed-form solution that satisfies the first-order condition achieves the minimum. A detailed proof is provided in Appendix C.2. The closed-form solution operates on a small $N _ { t } ^ { \prime } \times N _ { t } ^ { \prime }$ system over the crystallized memory rather than the full $N _ { t } \times N _ { t }$ system on the original graph (with $N _ { t } ^ { \prime }$ set to 1% of $N _ { t }$ in our experiments), making memory construction lightweight and naturally scalable. Further empirical scaling analysis is provided in Appendix B.2.

## 3.2 Memory-Driven Adaptation with Tighter Bound

To capture state transitions and evolutionary patterns across domains, we introduce the State Evolving Field mechanism over crystallized memories with derivation of a tighter generalization error bound.

**Proposition 3.3.** Given any pair of sequences of samples from the target domain, $\mathcal { T } = \{ G ^ { t } \} _ { t = } ^ { T }$ 1 and the corresponding crystallized memories $\tilde { \mathcal { T } } = \{ \tilde { G } ^ { t } \} _ { t = 1 } ^ { \tilde { T } }$ , following the joint distributions $\mathbb { P } _ { G ^ { 1 : T } }$ and $\mathbb { Q } _ { \tilde { G } ^ { 1 : T } }$ respectively, with each $G ^ { t }$ and $\tilde { G } ^ { t }$ following the marginal distributions $\mathbb { P } _ { G ^ { t } }$ and $\mathbb { Q } _ { \tilde { G } ^ { t } }$ . Then the following relation holds:

$$
\mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { 1 : T } } \mathbin \Vert \mathbb { Q } _ { \tilde { G } ^ { 1 : T } } ) \equiv \sum _ { t = 1 } ^ { T } \mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { t } } \mathbin \Vert \mathbb { Q } _ { \tilde { G } ^ { t } } ) \quad \operatorname { i f f } \quad \mathbb { P } _ { G ^ { 1 : T } } = \prod _ { t = 1 } ^ { T } \mathbb { P } _ { G ^ { t } } , \; \mathbb { Q } _ { \tilde { G } ^ { 1 : T } } = \prod _ { t = 1 } ^ { T } \mathbb { Q } _ { \tilde { G } ^ { t } } ,\tag{7}
$$

where $\mathcal { D } _ { \mathrm { K L } }$ denotes the Kullback–Leibler divergence and ≡ indicates that the two expressions are identically equal.

**Remark.** Proposition 3.3 (proof in Appendix C.3) is a biconditional: it does not assume that domains are independent. Rather, it characterizes precisely when summing per-domain KL divergences equals the joint KL divergence, namely when and only when the domains (and their memories) are independent. Since real test-time domains are generally correlated under continual drift, this implies that aligning marginal distributions alone is insufficient. This motivates us to model inter-domain relationships explicitly through the state evolving field below.

**State Evolving Field over Crystallized Memories.** To model the temporal correlation across domains, we define a state evolving field over crystallized memories. At each time step t, the memory representation $\mathbf { Z } ^ { \prime ( t ) }$ evolves from its predecessor $\mathbf { Z } ^ { \prime ( t - 1 ) }$ through a convex combination:

$$
\mathbf { Z } ^ { \prime ( t ) } \leftarrow w _ { t - 1 } \mathbf { Z } ^ { \prime ( t - 1 ) } + w _ { t } \mathbf { Z } ^ { \prime ( t ) } , \mathsf { w h e r e } \; w _ { t - 1 } + w _ { t } = 1 .\tag{8}
$$

Here $w _ { t - 1 }$ and $w _ { t }$ are fixed non-negative hyperparameters satisfying the convex-combination constraint and selected by grid search; an adaptive weighting strategy is a natural extension since Theorem 3.6 below holds for any valid choice. During adaptation, $f ( G ^ { t } ; \mathbf { \Theta } _ { t - 1 } )   =   h   \circ   g$ is the composition of an encoder $h ( \cdot )$ and a fixed classifier g(·), i.e., $\mathbf { Z } ^ { \prime ( t ) } = h ( \tilde { G } ^ { t } )$ and $\hat { Y } ^ { t } = g ( \mathbf { Z } ^ { \prime ( t ) } )$ . At each step t, the mixed memory $\mathbf{Z}^{\prime(t)} = w_{t-1} \mathbf{Z}^{\prime(t-1)} \stackrel{\frown}{+} w_t \mathbf{Z}^{\prime(t)}$ induces a corresponding hypothesis $\begin{array} { r } { \hat { h } = w _ { t - 1 } h ^ { t - 1 } + w _ { t } h ^ { t } } \end{array}$ in the decision space.

**Lemma 3.4** (Error Upper Bound for Domain Shift). Let $\tilde { \mathbb { P } } _ { S }$ and $\tilde { \mathbb { P } } _ { T }$ denote the induced distributions over the feature space for $\mathbb { P } _ { S }$ and $\mathbb { P } _ { T }$ respectively. The following inequality holds for the risk $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ with single-step adaptation on the target domain $\mathbb { P } _ { T }$

$$
\begin{aligned} { \epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } ) \leq \operatorname* { m i n } \{ \epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) , \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) \} + \epsilon ^ { \mathcal { S } } ( \hat { h } ) + d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) , } \\ \end{aligned}\tag{9}
$$

where $d \mathcal { H }$ is the H-divergence.

**Theorem 3.5** (Error Upper Bound with Crystallized Memories). Let $\tilde { \mathbb { P } } _ { S }$ and $\tilde { \mathbb { P } } _ { T }$ denote the induced distributions over the feature space for $\mathbb { P } _ { S }$ and $\mathbb { P } _ { T }$ respectively. The risk $\epsilon ^ { \mathcal { T } } ( \hat { h } )$ with crystallized memories (with mixed weight $w _ { 0 } + w _ { 1 } = 1 , w _ { 0 } \geq 0 , w _ { 1 } \geq 0$ , and $\hat { h } = w _ { 0 } \hat { h } ^ { \mathcal { S } } + w _ { 1 } \hat { h } ^ { \mathcal { T } } )$ is upper bounded by:

$$
\epsilon ^ { \mathcal { T } } ( \hat { h } ) \leq \epsilon ^ { \mathcal { T } } ( \hat { h } , h ^ { \mathcal { S } } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) .\tag{10}
$$

**Theorem 3.6** (Continual Error Upper Bound with State-Evolving Memories). Le<sup>t</sup> $\tilde { \mathbb { P } } _ { G ^ { t } }$ <sup>−1</sup> and $\tilde { \mathbb { P } } _ { G ^ { t } }$ denote the induced feature distributions of two consecutive target domains at steps $t { - } 1$ and t. The risk $\epsilon ^ { t } ( \hat { h } )$ with state-evolving memories (with mixed weight $w _ { t - 1 } + w _ { t } = 1 , w _ { t - 1 } , w _ { t } \geq 0$ , and $\hat { h } = w _ { t - 1 } \hat { h } ^ { t - 1 } + w _ { t } \hat { h } ^ { t } )$ is upper bounded by:

$$
\begin{aligned} { \epsilon ^ { t } ( \hat { h } ) \leq \epsilon ^ { t } ( \hat { h } , h ^ { t - 1 } ) + \epsilon ^ { t } ( h ^ { t - 1 } , h ^ { t } ) . } \\ \end{aligned}\tag{11}
$$

**Remark.** The bounds on $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ characterize per-step generalization at each adaptation step $t ,$ while the continual aspect across $\{ \dot { G } ^ { t } \} _ { t = 1 } ^ { T }$ is handled by the state-evolving design $( \triangleright$ Theorem 3.6) with past memories. At each step, the improvement of Theorem $3 . 5$ over Lemma 3.4 comes from eliminating the explicit source–target H-divergence penalty $d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } )$ that appears in Lemma 3.4, which yields a bound that dominates $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ by a non-negative margin of $d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) \geq 0$ regardless of the relative ordering of $\epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } )$ and $\acute { \epsilon } ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } )$ . We therefore arrive at the following conclusions:

• From Theorem 3.5, the bound on $\epsilon ^ { \mathcal { T } } ( \hat { h } )$ obtained with crystallized memories admits a tighter form than the direct source-to-target bound $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ .

• By Theorem 3.6, when EMC traverses consecutive domains via state-evolving memories, the per-step bound likewise admits a tighter form than $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ at each step.

Detailed proofs and comparisons are in Appendix C.3.

**Derivation of the Adaptation Loss.** Given a test graph from the t-th target domain and the sequence of memories from the previous $t - 1$ domains, $\tilde { \tilde { \mathcal { T } } } \stackrel { \mathrm { ~ \tiny ~ 1 ~ } } { = } \{ \tilde { G } ^ { 1 } , \tilde { G } ^ { 2 } , \ldots , \tilde { G } ^ { \tilde { t - 1 } } \}$ , the GNN model with parameters $\Theta _ { t - 1 }$ is continually refined to adapt to the new graph while preserving performance on previously seen graphs. The overall optimization objective of EMC is:

$$
\mathcal { L } \doteq H ( G ^ { t } ) + \beta \cdot \mathcal { L } _ { \mathsf { A d p } } ( \tilde { G } ^ { 1 : t - 1 } ; \mathbf { \Theta } _ { t - 1 } ) , \; \mathsf { a n d } \; \mathcal { L } _ { \mathsf { A d p } } ( \tilde { G } ^ { 1 : t - 1 } ; \mathbf { \Theta } _ { t - 1 } ) = \sum _ { ( t ) = 1 } ^ { t - 1 } \mathcal { D } _ { \mathsf { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } ) ,\tag{12}
$$

where $H ( \cdot )$ denotes the Shannon entropy that measures the uncertainty within the t-th domain, $\beta$ is a hyperparameter, and $\mathcal { D } _ { \mathrm { K L } } ( \cdot | | \cdot )$ is the KL divergence between two distributions. Here $\tilde { G } ^ { ( t ) }$ denotes the stored memory of the (t)-th domain (frozen anchor), and $\hat { \tilde { G } } ^ { ( t ) }$ denotes the predictive distribution induced by the current model with parameters $\mathbf { \Theta } _ { t - 1 }$ evaluated on the same memory $\tilde { G } ^ { ( t ) }$ . At each step the system first crystallizes $\tilde { G } ^ { t }$ and forms the mixed representation, and only then minimizes Eq.(12) to update $\mathbf { \Theta } _ { t - 1 } \stackrel { \cdot } { \rightarrow } \mathbf { \Theta } _ { t }$ . The full pipeline and complexity analysis are provided in Appendix B.

**Proposition 3.7** (Stability Bound of the Adaptation Loss). Consider the adaptation step from $\mathbf { \Theta } _ { t - 1 }$ to $\Theta _ { t }$ . For each previously encountered domain indexed by $( t ) \in \{ 1 , \ldots , t - 1 \} , \mathcal { D } _ { \operatorname { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } )$ can be interpreted as the divergence between the predictive distributions induced by the model before and after adaptation on the same crystallized memory $\tilde { G } ^ { ( t ) }$ . Moreover, assume that: (i) the predictive distribution is given by a softmax with temperature $\tau > 0 ;$ (ii) all predicted class probabilities are lower-bounded by $\gamma > 0 ;$ and (iii) the encoder $h ( \cdot )$ and the classifier $g ( \cdot )$ are Lipschitz continuous in the model parameters. Then the following upper bound holds:

$$
\mathcal { D } _ { \operatorname { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } ) \; \leq \; \frac { L _ { g } ^ { 2 } L _ { h } ^ { 2 } } { 4 \thinspace \gamma \thinspace \tau ^ { 2 } } \left\| \mathbf { \Theta } _ { t } - \mathbf { \Theta } _ { t - 1 } \right\| _ { 2 } ^ { 2 } ,\tag{13}
$$

where $L _ { h }$ and $L _ { g }$ are the corresponding Lipschitz constants of $h ( \cdot )$ and $g ( \cdot )$ .

**Remark.** The bound asserts that small parameter updates yield small predictive shifts on stored memories, providing a theoretical justification for the KL regularization in Eq. (12) as a means to mitigate forgetting. Assumption (iii) is mild and is satisfied by standard GNN backbones under common weight regularization. Detailed discussion together with proof is provided in Appendix C.5.

Table 1: Performance comparison $\begin{array} { r } { ( \% , } \end{array}$ mean ± standard deviation for five runs) on different backbones with comprehensive metrics, Runtime (s) and GPU Memory Usage (MiB). We compare EMC with the most recent 2 baselines from two categories of domain adaptation methods. ‘↑’ indicates higher is better, and $\downarrow$ indicates lower is better. ‘OOM’ implies Out-Of-Memory. The best results are highlighted with bold and the runner-ups are underlined.

|  |  |  |  | Backbone: | GCN |  |  |  |  | Backbone: | SAGE |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dataset | Methods | AP (↑) | AF (↑) | TDG (↑) | TDA (↑) | Time (↓) | GPU (↓) | AP (↑) | AF (↑) | TDG (↑) | TDA (↑) | Time (↓) | GPU (↓) |
| Twitch | LEBED GCAL EMC | 51.06±0.0555.65±0.0955.95±0.15 | 0.24±0.050.42±0.130.47±0.08 | 51.87±0.0654.78±0.6055.56±0.13 | 48.90±0.0453.20±0.6255.83±0.14 | 114.97217.5174.64 | 1440.5711159.8854.97 | 56.37±0.0358.20±0.3561.62±0.12 | 0.58±0.040.79±0.130.86±0.04 | 57.55±0.0259.65±0.3962.02±0.13 | 55.08±0.0457.02±0.4960.36±0.16 | 252.80295.11138.02 | 3652.588580.632833.18 |
| Facebook | LEBED GCAL EMC | 46.90±0.0052.72±0.3653.10±0.00 | -0.25±0.000.72±0.192.15±0.27 | 47.72±0.0049.37±0.2853.49±0.27 | 46.38±0.0048.96±0.2952.30±0.04 | 93.591675.218.84 | 3481.5317107.843006.08 | 46.92±0.0051.87±0.1253.41±0.07 | -2.20±0.010.04±0.110.63±0.20 | 48.78±0.0052.34±0.1753.11±0.10 | 48.39±0.0151.55±0.0852.87±0.25 | 94.811356.0718.61 | 3718.5013633.793137.31 |
| Elliptic | LEBED GCAL EMC | 49.44±0.1956.57±0.1456.76±0.46 | -4.86±0.200.88±0.130.96±0.30 | 52.10±0.0653.08±2.5458.73±0.40 | 53.82±0.0250.31±2.9855.92±0.31 | 114.01707.2422.76 | 745.365533.99189.36 | 62.12±0.1171.35±8.5772.28±1.92 | -6.65±0.15-3.40±1.101.53±1.29 | 69.30±0.0963.45±8.8274.55±2.50 | 67.99±0.0861.38±9.8270.22±1.46 | 142.57453.8721.67 | 1004.31972.59208.91 |
| Arxiv | LEBED GCAL EMC | 19.09±0.0414.15±6.9419.32±1.57 | -0.04±0.05-1.80±2.063.38±1.99 | 14.18±0.0217.90±8.5819.39±1.47 | 17.44±0.0213.77±5.5720.39±1.71 | 227.801362.7624.95 | 839.3922342.47299.18 | 41.81±0.0145.22±0.1746.07±1.70 | -1.85±0.010.76±0.050.99±0.66 | 47.00±0.0142.40±7.7447.11±1.80 | 42.12±0.0241.80±6.5943.52±1.25 | 229.831371.7824.84 | 1082.7022365.84391.02 |
| Dataset | Methods | AP (↑) | AF (↑) | Backbone: TDG (↑) | GAT TDA (↑) | Time (↓) | GPU (↓) | AP (↑) | AF (↑) | Backbone: TDG (↑) | GIN TDA (↑) | Time (↓) | GPU (↓) |
| Twitch | LEBED GCAL EMC | 53.55±0.10OOM60.40±0.45 | -0.84±0.05OOM0.68±0.14 | 54.87±0.07OOM59.25±0.48 | 53.26±0.13OOM56.31±0.51 | 164.51OOM140.98 | 22461.43OOM15007.48 | 50.29±0.1054.13±0.2557.89±0.27 | -4.05±0.27-2.21±0.310.35±0.28 | 52.73±0.1454.16±0.3158.05±0.31 | 52.33±0.1950.00±0.0055.33±0.27 | 131.26316.05101.24 | 3542.5810226.882775.17 |
| Facebook | LEBED GCAL EMC | 47.47±0.11OOM54.28±1.30 | -0.65±0.10OOM0.48±0.67 | 48.41±0.08OOM54.21±1.01 | 47.39±0.05OOM54.59±1.18 | 177.97OOM66.07 | 21358.57OOM11258.32 | 51.82±0.0448.26±0.6352.42±1.54 | 0.14±0.07-0.83±0.520.26±0.30 | 50.79±0.0248.58±1.3651.78±1.43 | 50.83±0.0348.72±1.1851.88±1.73 | 102.061376.1819.76 | 4108.8013614.523220.61 |
| Elliptic | LEBED GCAL EMC | 54.53±1.6263.53±6.8170.51±3.18 | -6.87±0.76-2.81±3.15-2.09±1.48 | 58.75±2.5351.31±7.0968.16±4.75 | 60.50±2.2851.71±9.5365.56±3.78 | 470.84626.6127.38 | 8095.292037.20939.16 | 63.58±0.0742.23±8.5566.81±2.36 | -2.00±0.10-5.87±10.35-1.13±2.62 | 67.09±0.0945.06±1.5968.66±3.52 | 64.04±0.0547.03±1.6364.86±4.68 | 194.11589.7527.57 | 1461.721011.27213.36 |
| Arxiv | LEBED GCAL EMC | 25.10±0.0620.40±0.0038.69±1.62 | -3.40±0.05-6.83±1.722.21±0.58 | 28.43±0.0620.70±0.4243.43±3.14 | 25.29±0.0421.25±1.7239.44±2.08 | 312.551481.9326.02 | 9458.8224770.103441.89 | 24.94±0.0324.15±6.9438.78±3.05 | -2.65±0.04-1.80±2.06-0.98±1.22 | 28.70±0.0427.90±8.5841.13±3.47 | 25.58±0.0323.77±5.5739.14±2.21 | 236.621362.7625.06 | 1608.9222342.47508.92 |

## 4 Experiments

In this section, we empirically evaluate the effectiveness and efficiency of the proposed $\mathbf { E M C . } ^ { 3 }$ We organize the experiments around the following research questions:

• **RQ1:** How well does EMC achieve generalizability, adaptability, and forgetting mitigation efficiently with low memory and computational cost under continual drift?

• **RQ2:** How does EMC scale with respect to graph size and the number of domains?

• **RQ3:** What are the impacts of different components on the effectiveness and efficiency of EMC?

• **RQ4:** How sensitive is EMC to its hyperparameters?

## 4.1 Experimental Setup

**Datasets.** We evaluate EMC on 4 node classification datasets, following the benchmark in GCAL [31], categorized into two types:

• For **regional shifts**, the Facebook-100 [35] and Twitch-Explicit [33] datasets consist of multiple social network graphs collected from different regions.

• For **temporal shifts**, OGB-Arxiv [16] is a citation network of academic papers, and Elliptic [30] is a Bitcoin transaction network, with both containing graphs spanning different time steps.

In all cases, each graph is treated as a separate domain. We pre-train a GNN model on selected source domains and then perform continual adaptation on the remaining domains. Dataset statistics and further details are in Appendix D.1.

**Baselines.** We compare EMC against 10 representative baseline methods. “Base Model” refers to the pre-trained model directly applied to target datasets without any adaptation, serving as a lower bound. The baselines are grouped into two categories: (1) One-step Test-Time Adaptation Methods [9, 36, 20, 44, 17, 53], and (2) Continual Test-Time Adaptation Methods [38, 28, 31].

**Evaluation and Implementation.** We report the performance matrix $M \in \mathbb { R } ^ { T \times T }$ , a lower triangular matrix where $M _ { i , j } \; ( \mathrm { f o r } \; i   \geq   j )$ denotes the performance on domain j after training on domain i. Following [17, 44], we use ROC-AUC for the Twitch-Explicit dataset, Accuracy for Facebook-100 and OGB-Arxiv, and F1 Score for Elliptic. To summarize performance across all domains, we compute the Average Performance (AP) as $\begin{array} { r } { \mathrm { A P } = \frac { 1 } { T } \sum _ { i = 1 } ^ { T } M _ { T , i } , } \end{array}$ which reflects overall adaptation ability, and the Average Forgetting (AF) as $\begin{array} { r } { \mathrm { A F } = \frac { 1 } { T - 1 } \sum _ { i = 1 } ^ { T - 1 } ( M _ { T , i } - M _ { i , i } ) } \end{array}$ , which quantifies forgetting during sequential training. To further assess generalizability and adaptability, we follow [21] to introduce 2 complementary metrics: Target Domain Generalization (TDG) measures the model’s performance on each domain before adaptation as $\begin{array} { r } { \mathrm { T D G } = \frac { 1 } { T - 1 } \sum _ { i = 2 } ^ { T } M _ { i - 1 , i } . } \end{array}$ Target Domain Adaptation (TDA) measures performance after adaptation as $\begin{array} { r } { \mathrm { T D A } = \frac { 1 } { T } \sum _ { i = 1 } ^ { T } M _ { i , i } } \end{array}$ . All reported results are averaged over 5 runs with standard deviations. We perform a grid search to select the key hyperparameters of EMC. More detailed experimental settings are provided in Appendix D.3.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>The code of EMC is available at: [https://github.com/name-is-what/EMC.](https://github.com/name-is-what/EMC)</span></small>

Table 2: Performance comparison (%, mean ± standard deviation for five runs) across four datasets, evaluated against baseline methods and EMC. The results of baselines are derived from the published works. ‘NA’ is short for Not Applicable, and ‘OOM’ implies Out-Of-Memory. The best results are highlighted with bold and the runner-ups are underlined.

<table><tr><td rowspan="2">Methods / Datasets</td><td colspan="2">Twitch-explicit</td><td colspan="2">Facebook-100</td><td colspan="2">Elliptic</td><td colspan="2">OGB-Arxiv</td></tr><tr><td>AP@AUC (↑)</td><td>AF (↑)</td><td>AP@ACC (↑)</td><td>AF(↑)</td><td>AP@F1 (↑)</td><td>AF (↑)</td><td>AP@ACC (↑)</td><td>AF (↑)</td></tr><tr><td>Base Model</td><td>53.88±0.00</td><td>NA</td><td>50.55±0.00</td><td>NA</td><td>53.97±0.00</td><td>NA</td><td>42.43±0.00</td><td>NA</td></tr><tr><td colspan="9">One-step Test-Time Adaptation Methods</td></tr><tr><td>DANN [9]</td><td>51.50±0.39</td><td>0.19±0.55</td><td>50.63±0.64</td><td>0.38±1.13</td><td>53.84±0.56</td><td>-0.95±0.54</td><td>42.62±0.23</td><td>-1.28±0.16</td></tr><tr><td>Norm [20]</td><td>52.65±0.00</td><td>-2.30±0.00</td><td>47.62±0.00</td><td>0.53±0.00</td><td>54.67±0.00</td><td>0.02±0.00</td><td>40.21±0.00</td><td>0.11±0.00</td></tr><tr><td>TENT [36]</td><td>52.84±0.98</td><td>-1.83±1.05</td><td>46.63±0.00</td><td>0.61±0.00</td><td>46.54±0.00</td><td>0.55±0.00</td><td>36.72±0.37</td><td>-0.02±0.18</td></tr><tr><td>EERM [44]</td><td>52.08±0.00</td><td>NA</td><td>49.70±0.03</td><td>NA</td><td>46.51±0.00</td><td>NA</td><td>36.26±0.00</td><td>NA</td></tr><tr><td>GTrans [17]</td><td>53.55±0.29</td><td>NA</td><td>OOM</td><td>NA</td><td>54.25±0.02</td><td>NA</td><td>39.69±0.04</td><td>NA</td></tr><tr><td>LEBED [53]</td><td>51.06±0.05</td><td>0.24±0.05</td><td>46.90±0.00</td><td>-0.25±0.00</td><td>49.44±0.19</td><td>-4.86±0.20</td><td>41.81±0.01</td><td>-1.85±0.01</td></tr><tr><td colspan="9">Continual Test-Time Adaptation Methods</td></tr><tr><td>CoTTA [38]</td><td>53.94±0.36</td><td>0.34±0.41</td><td>50.12±0.16</td><td>0.59±0.12</td><td>54.08±0.05</td><td>-1.92±0.06</td><td>40.28±0.01</td><td>-1.96±0.01</td></tr><tr><td>EATA [28]</td><td>53.56±0.10</td><td>-0.72±0.07</td><td>49.02±3.16</td><td>-0.57±0.03</td><td>50.48±0.07</td><td> $- 0 . 7 6 { \pm } 0 . 0 6$ </td><td>40.91±0.70</td><td>-1.35±0.59</td></tr><tr><td>GCAL [31] STEM [25]</td><td>55.65±0.09 56.66±0.05</td><td>0.42±0.13</td><td>52.72±0.36</td><td>0.72±0.19</td><td>56.57±0.14</td><td>0.88±0.13 NA</td><td>45.22±0.17 31.71±0.14</td><td>0.76±0.05 -4.40±0.19</td></tr><tr><td></td><td></td><td>-0.07±0.17</td><td>NA</td><td>NA</td><td>NA</td><td></td><td></td><td></td></tr><tr><td>EMC (ours)</td><td>55.95±0.15</td><td>0.47±0.08</td><td>53.10±0.00</td><td>2.15±0.27</td><td>56.76±0.46</td><td>0.96±0.30</td><td>46.07±1.70</td><td>0.99±0.66</td></tr></table>

![](images/page_7_chart_2.jpg)

![](images/page_7_chart_3.jpg)

(a) GCAL on Facebook-100(b) EMC on Facebook-100(c) GCAL on OGB-Arxiv

![](images/page_7_chart_5.jpg)

![](images/page_7_chart_6.jpg)

(d) EMC on OGB-Arxiv

Figure 4: Performance matrices of EMC and GCAL on different datasets.

## 4.2 Overall Performance Comparison (RQ1)

**Generalizability and Adaptability Analysis.** To answer RQ1, we evaluate the generalizability and adaptability of EMC using the comprehensive metrics in Table 1. We compare EMC with two recent baselines representing different categories of domain adaptation methods. In addition to AP and AF, EMC consistently maintains strong generalizability and adaptability under continual drift. LEBED, not specifically designed for continual settings, shows weaker generalization. Although GCAL is tailored for continual adaptation, it incurs substantial computational overhead. Notably, on the Elliptic dataset with GCN as the backbone, EMC reduces runtime by 96.78% and GPU memory by 96.58%. On OGB-Arxiv with SAGE, it reduces runtime by 98.19% and GPU memory by 98.25%. The results confirm EMC’s superior effectiveness and efficiency for graph learning under non-stationary distribution shifts at test time, ensuring generalizability and adaptability while significantly reducing computational overhead.

**Extended Comparisons.** We further compare EMC with 10 representative baselines following the GCAL setting (▷ Table 2 and Appendix D.5), and conduct extended comparison against the very recent baselines GCAL [31] and STEM [25] on both node-level and graph-level adaptation (▷ Appendix D.6). These results confirm that EMC generalizes across task granularities and adaptation protocols, attaining strong effectiveness without sacrificing memory efficiency.

**Visualization of the Performance Matrix.** We visualize the overall performance during continual adaptation using the performance matrix. As shown in Figure 4, EMC effectively mitigates forgetting under continual drift, maintaining strong performance across multiple target domains throughout the adaptation process. Detailed analysis with additional datasets is provided in Appendix D.7.

![](images/page_8_image_0.jpg)

Figure 5: T-SNE visualization of representations of the original graph and its crystallized memory.

![](images/page_8_chart_2.jpg)

![](images/page_8_chart_3.jpg)

Figure 6: Node scaling efficiency evaluation.

![](images/page_8_chart_5.jpg)

Figure 7: Domain scaling efficiency evaluation.

![](images/page_8_chart_7.jpg)

**Visualization of Crystallized Memories.** To intuitively examine what the crystallized memories preserve, we provide t-SNE projections of the original and memory embeddings produced by the GNN encoder on the continuous-domain Twitch graphs in Figure 5. The two embedding sets are closely aligned in the representation space, confirming that EMC retains the semantically informative content of each domain in a much more compact form. Additional structural visualizations rendered with NetworkX are provided in Appendix D.8.

## 4.3 Scaling Efficiency Analysis (RQ2)

To evaluate the efficiency of EMC, we generate synthetic datasets by varying the number of nodes and the number of domains. We plot the runtime and peak GPU memory usage in Figures 6 and 7, where the red cross indicates an Out-Of-Memory (OOM) error. Additional results and detailed settings are provided in Appendix D.11. When the number of nodes exceeds 40k, both GCAL and LEBED are stuck due to OOM, while EMC still operates within GPU limits even at the highest tested scale. We further benchmark the memory crystallization step alone on a single graph up to **200k nodes** (see in Appendix B.2), where the closed-form inversion takes only 0.71s, confirming that the cost on the small $N _ { t } ^ { \prime } \times \dot { N _ { t } ^ { \prime } }$ system remains negligible relative to the propagation cost on the original graph.

## 4.4 Ablation Studies (RQ3)

We conduct ablation studies to analyze the effectiveness of two architectural variants:

• **w/o DM:** We remove the Domain-specific Memory crystallization in Section 3.1.

• **w/o EA:** We remove the memory-driven adaptation in Section 3.2.

Results are shown in Table 3. Overall, EMC outperforms both variants, validating the indispensable contribution of each component. In addition, removing “DM” leads to a significant

Table 3: Ablation study results of EMC and its variants with runtime (s) and GPU usage (MiB).

| Dataset | Method | AP(↑) | TDG(↑) | TDA(↑) | Time(↓) | GPU(↓) |
| --- | --- | --- | --- | --- | --- | --- |
|  | w/o DM | 52.12 | 53.77 | 51.35 | 99.43 | 1486.81 |
| Twitch | w/o EA EMC | 51.5055.95 | 52.3155.56 | 51.2155.83 | 60.1374.64 | 783.14854.97 |
|  | w/o DM | 48.78 | 48.96 | 48.92 | 85.45 | 13481.55 |
| Facebook | w/o EA EMC | 51.3053.10 | 50.8553.49 | 50.3452.30 | 17.6518.84 | 2965.723006.08 |
|  | w/o DM | 47.44 | 49.20 | 47.57 | 97.60 | 747.93 |
| Elliptic | w/o EA EMC | 47.3556.76 | 50.5558.73 | 50.0055.92 | 20.5222.76 | 183.57189.36 |
|  | w/o DM | 12.61 | 16.45 | 17.58 | 30.52 | 1083.73 |
| Arxiv | w/o EA EMC | 20.6546.07 | 20.5047.11 | 20.5143.52 | 13.2624.84 | 390.12391.02 |

drop in both efficiency and effectiveness, while removing “EA” reduces runtime and GPU memory but causes considerable degradation in adaptation performance.

## 4.5 Parameter Study (RQ4)

**Sensitivity Analysis of** α. To analyze the sensitivity of α for EMC, we vary it from 0.3 to 5.0. The AP w.r.t. different α values is plotted in Figure 8. The results confirm that EMC is robust to reasonable choices of α, while tuning remains important for optimal performance.

![](images/page_9_chart_0.jpg)

![](images/page_9_chart_1.jpg)

![](images/page_9_chart_2.jpg)

Figure 8: The sensitivity of hyperparameter α.

![](images/page_9_chart_4.jpg)

Figure 9: The sensitivity of hyperparameter $\beta .$

**Sensitivity Analysis of** $\beta .$ We further evaluate the sensitivity of $\beta ,$ which controls the importance of memory replay during adaptation. Results in Figure 9 show that the performance is sensitive to $\beta$ within a reasonable range. Further analysis on τ and λ is provided in Appendix D.12.

## 5 Related Work

**Graph Continual Learning.** Graph continual learning aims to enable graph models to adapt to evolving data distributions while mitigating catastrophic forgetting. Existing approaches are typically categorized into three major classes: regularization methods, parameter isolation methods, and memory replay methods. Regularization-based methods constrain weight updates to preserve important knowledge from previous tasks; for example, TWP [22] incorporates topology-aware weight preservation, and RieGrace [34] leverages gradient-based importance measures. Parameter isolation techniques, such as HPNs [48], allocate task-specific parameters to prevent interference between old and new knowledge. Memory replay methods alleviate forgetting by storing and reusing representative data, as seen in ER-GNN [54] and SSM [49]. While these methods are effective in continual learning scenarios, they generally assume access to labeled training data, limiting their applicability to real-world settings. Inspired by memory replay, our work eliminates the need for additional trainable components by reformulating the distribution matching objective and deriving a closed-form solution for crystallizing each incoming domain into a compact memory at test time. This makes our method well suited for the more realistic and challenging setting of graph learning under non-stationary distribution shifts at test time, where the input distribution drifts continually and no source data or annotations are available.

**Graph Domain Adaptation.** Graph domain adaptation [26, 43, 45, 6, 23, 17] aims to transfer knowledge learned from labeled data in a source domain to different but related target domains. For example, UDA-GCN [42] and AdaGCN [4] enhance adaptability by exploiting graph topology and reducing source–target discrepancies through local/global consistency or domain adversarial objectives. Continual Test-Time Adaptation (CTTA) is a more practical extension of traditional Test-Time Adaptation (TTA), which tackles the challenge of adapting models to continuously drifting target domains. Recent CTTA approaches, such as CoTTA [38], incorporate strategies like bi-level pseudo-label averaging and stochastic model resets to improve robustness. The most recent graphspecific approach, GCAL [31], trains an auxiliary VGAE to generate memory graphs for replay, but the additional generative training is expensive and scales poorly under prolonged drift. However, existing methods largely overlook the continual nature of distribution shifts at test time and the redundancy within each domain that is irrelevant to the underlying semantics. In this paper, we explicitly model inter-domain relationships under continual drift through state-evolving memories and improve both the efficiency and effectiveness of adaptation by crystallizing each domain in closed form, without requiring any auxiliary trainable component at test time.

## 6 Conclusion

In this paper, we present **EMC** (Efficient Memory Crystallization), a training-free test-time framework that crystallizes each incoming graph domain into a compact, semantically faithful memory through a closed-form solution, and models inter-domain dependencies via state-evolving memories with provably tighter generalization error bounds. Extensive experiments demonstrate the superiority of EMC, achieving substantial efficiency gains (87.4% less runtime and 92.4% less GPU memory on average over the recent baseline GCAL) while outperforming state-of-the-art baselines on graphs under non-stationary distribution shifts.

## Acknowledgements

This work is supported by NSFC (Grant Nos. U25B2070 and T2588101), by the CCSE project (SKLCCSE-2026ZX-07), and by the Academic Excellence Foundation of BUAA for PhD Students.

## References

[1] Peter L. Bartlett, Dylan J. Foster, and Matus J. Telgarsky. Spectrally-normalized margin bounds for neural networks. In Advances in Neural Information Processing Systems (NeurIPS), 2017.

[2] Jinyu Cai, Yunhe Zhang, and Jicong Fan. Self-discriminative modeling for anomalous graph detection. In Proceedings of the International Conference on Machine Learning, pages 6387–6408. PMLR, 2025.

[3] Jinyu Cai, Yunhe Zhang, Pengyang Wang, and See-Kiong Ng. Moegad: A mixture-of-experts framework with pseudo-anomaly generation for graph-level anomaly detection. IEEE Transactions on Pattern Analysis and Machine Intelligence, 48(4):4473–4489, 2026.

[4] Quanyu Dai, Xiao-Ming Wu, Jiaren Xiao, Xiao Shen, and Dan Wang. Graph transfer learning via adversarial domain adaptation with graph convolution. IEEE Transactions on Knowledge and Data Engineering, 2022.

[5] Jun Dan, Weiming Liu, Chunfeng Xie, Hua Yu, Shunjie Dong, and Yanchao Tan. Tfgda: Exploring topology and feature alignment in semi-supervised graph domain adaptation through robust clustering. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.

[6] Zhengming Ding, Sheng Li, Ming Shao, and Yun Fu. Graph adaptive knowledge transfer for unsupervised domain adaptation. In Proceedings of the European Conference on Computer Vision (ECCV), pages 37–52, 2018.

[7] Matthijs Douze, Alexandr Guzhva, Chengqi Deng, Jeff Johnson, Gergely Szilvasy, Pierre-Emmanuel Mazaré, Maria Lomeli, Lucas Hosseini, and Hervé Jégou. The faiss library. arXiv preprint arXiv:2401.08281, 2024.

[8] Gintare Karolina Dziugaite, Daniel M Roy, and Zoubin Ghahramani. Training generative neural networks via maximum mean discrepancy optimization. arXiv preprint arXiv:1505.03906, 2015.

[9] Yaroslav Ganin, Evgeniya Ustinova, Hana Ajakan, Pascal Germain, Hugo Larochelle, François Laviolette, Mario March, and Victor Lempitsky. Domain-adversarial training of neural networks. Journal of machine learning research, 17(59):1–35, 2016.

[10] Will Hamilton, Zhitao Ying, and Jure Leskovec. Inductive representation learning on large graphs. Advances in neural information processing systems, 30, 2017.

[11] Yue Hou, Xueyuan Chen, He Zhu, Ruomei Liu, Bowen Shi, Jiaheng Liu, Junran Wu, and Ke Xu. Nc2d: Novel class discovery for node classification. In Proceedings of the 33rd ACM International Conference on Information and Knowledge Management, pages 849–859, 2024.

[12] Yue Hou, Ruomei Liu, Yingke Su, Junran Wu, and Ke Xu. Graph out-of-distribution detection via testtime calibration with dual dynamic dictionaries. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 21797–21804, 2026.

[13] Yue Hou, Yingke Su, Junran Wu, and Ke Xu. Test-time graph ood detection via dynamic dictionary expansion and ood score calibration. In Proceedings of the 33rd ACM International Conference on Multimedia, pages 8845–8853, 2025.

[14] Yue Hou, He Zhu, Ruomei Liu, Yingke Su, Junran Wu, and Ke Xu. Redundancy-aware test-time graph out-of-distribution detection. Advances in Neural Information Processing Systems, 38:119899–119942, 2026.

[15] Yue Hou, He Zhu, Ruomei Liu, Yingke Su, Jinxiang Xia, Junran Wu, and Ke Xu. Structural entropy guided unsupervised graph out-of-distribution detection. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 17258–17266, 2025.

[16] Weihua Hu, Matthias Fey, Marinka Zitnik, Yuxiao Dong, Hongyu Ren, Bowen Liu, Michele Catasta, and Jure Leskovec. Open graph benchmark: Datasets for machine learning on graphs. Advances in neural information processing systems, 33:22118–22133, 2020.

[17] Wei Jin, Tong Zhao, Jiayuan Ding, Yozen Liu, Jiliang Tang, and Neil Shah. Empowering graph representation learning with test-time graph transformation. In The Eleventh International Conference on Learning Representations, 2022.

[18] Vassilis Kalofolias. How to learn a graph from smooth signals. In Artificial intelligence and statistics, pages 920–929. PMLR, 2016.

[19] Thomas N. Kipf and Max Welling. Semi-supervised classification with graph convolutional networks. In ICLR, 2017.

[20] Yanghao Li, Naiyan Wang, Jianping Shi, Jiaying Liu, and Xiaodi Hou. Revisiting batch normalization for practical domain adaptation. arXiv preprint arXiv:1603.04779, 2016.

[21] Chenxi Liu, Lixu Wang, Lingjuan Lyu, Chen Sun, Xiao Wang, and Qi Zhu. Deja vu: Continual model generalization for unseen domains. In The Eleventh International Conference on Learning Representations, 2023.

[22] Huihui Liu, Yiding Yang, and Xinchao Wang. Overcoming catastrophic forgetting in graph neural networks. In Proceedings of the AAAI conference on artificial intelligence, volume 35, pages 8653–8661, 2021.

[23] Shikun Liu, Tianchun Li, Yongbin Feng, Nhan Tran, Han Zhao, Qiang Qiu, and Pan Li. Structural re-weighting improves graph domain adaptation. In International Conference on Machine Learning, pages 21778–21793. PMLR, 2023.

[24] Stuart P. Lloyd. Least squares quantization in PCM. IEEE Transactions on Information Theory, 28(2):129–137, 1982.

[25] Junyu Luo, Zixuan Ouyang, Xiao Luo, Hourun Li, Zhiping Xiao, Yifan Wang, and Ming Zhang. Spacebased parameter evolving with lightweight optimization for graph adaptation to evolving shifts. In Proceedings of the ACM Web Conference 2026, pages 1529–1539, 2026.

[26] Xinhong Ma, Tianzhu Zhang, and Changsheng Xu. Gcan: Graph convolutional adversarial network for unsupervised domain adaptation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 8266–8276, 2019.

[27] Behnam Neyshabur, Srinadh Bhojanapalli, and Nathan Srebro. A PAC-Bayesian approach to spectrallynormalized margin bounds for neural networks. In International Conference on Learning Representations (ICLR), 2018.

[28] Shuaicheng Niu, Jiaxiang Wu, Yifan Zhang, Yaofo Chen, Shijian Zheng, Peilin Zhao, and Mingkui Tan. Efficient test-time model adaptation without forgetting. In International conference on machine learning, pages 16888–16905. PMLR, 2022.

[29] Lawrence Page, Sergey Brin, Rajeev Motwani, and Terry Winograd. The pagerank citation ranking: Bringing order to the web. Technical report, Stanford InfoLab, 1999.

[30] Aldo Pareja, Giacomo Domeniconi, Jie Chen, Tengfei Ma, Toyotaro Suzumura, Hiroki Kanezashi, Tim Kaler, Tao Schardl, and Charles Leiserson. Evolvegcn: Evolving graph convolutional networks for dynamic graphs. In Proceedings of the AAAI conference on artificial intelligence, volume 34, pages 5363–5370, 2020.

[31] Ziyue Qiao, Qianyi Cai, Hao Dong, Jiawei Gu, Pengyang Wang, Meng Xiao, Xiao Luo, and Hui Xiong. GCAL: Adapting graph models to evolving domain shifts. In Forty-second International Conference on Machine Learning, 2025.

[32] Ziyue Qiao, Xiao Luo, Meng Xiao, Hao Dong, Yuanchun Zhou, and Hui Xiong. Semi-supervised domain adaptation in graph transfer learning. In Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence, pages 2279–2287, 2023.

[33] Benedek Rozemberczki, Carl Allen, and Rik Sarkar. Multi-scale attributed node embedding. Journal of Complex Networks, 9(2):cnab014, 2021.

[34] Li Sun, Junda Ye, Hao Peng, Feiyang Wang, and S Yu Philip. Self-supervised continual graph learning in adaptive riemannian spaces. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 37, pages 4633–4642, 2023.

[35] Amanda L Traud, Peter J Mucha, and Mason A Porter. Social structure of facebook networks. Physica A: Statistical Mechanics and its Applications, 391(16):4165–4180, 2012.

[36] Dequan Wang, Evan Shelhamer, Shaoteng Liu, Bruno Olshausen, and Trevor Darrell. Tent: Fully test-time adaptation by entropy minimization. In International Conference on Learning Representations, 2021.

[37] Liyuan Wang, Xingxing Zhang, Hang Su, and Jun Zhu. A comprehensive survey of continual learning: theory, method and application. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024.

[38] Qin Wang, Olga Fink, Luc Van Gool, and Dengxin Dai. Continual test-time domain adaptation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 7201–7211, 2022.

[39] Felix Wu, Amauri H. Souza Jr., Tianyi Zhang, Christopher Fifty, Tao Yu, and Kilian Q. Weinberger. Simplifying graph convolutional networks. In Proceedings of the 36th International Conference on Machine Learning, ICML 2019, 9-15 June 2019, Long Beach, California, USA, pages 6861–6871, 2019.

[40] Junran Wu, Xueyuan Chen, Bowen Shi, Shangzhe Li, and Ke Xu. Sega: Structural entropy guided anchor view for graph contrastive learning. In International Conference on Machine Learning. PMLR, 2023.

[41] Junran Wu, Xueyuan Chen, Ke Xu, and Shangzhe Li. Structural entropy guided graph hierarchical pooling. In International Conference on Machine Learning, pages 24017–24030. PMLR, 2022.

[42] Man Wu, Shirui Pan, Chuan Zhou, Xiaojun Chang, and Xingquan Zhu. Unsupervised domain adaptive graph convolutional networks. In Proceedings of The Web Conference 2020, pages 1457–1467, 2020.

[43] Man Wu, Shirui Pan, and Xingquan Zhu. Attraction and repulsion: Unsupervised domain adaptive graph contrastive learning network. IEEE Transactions on Emerging Topics in Computational Intelligence, 2022.

[44] Qitian Wu, Hengrui Zhang, Junchi Yan, and David Wipf. Handling distribution shifts on graphs: An invariance perspective. International Conference on Learning Representations, 2022.

[45] Jiaren Xiao, Quanyu Dai, Xiaochen Xie, Qi Dou, Ka-Wai Kwok, and James Lam. Domain adaptive graph infomax via conditional adversarial networks. IEEE Transactions on Network Science and Engineering, 2022.

[46] Keyulu Xu, Weihua Hu, Jure Leskovec, and Stefanie Jegelka. How powerful are graph neural networks? In ICLR, 2019.

[47] Weichen Zhang, Wanli Ouyang, Wen Li, and Dong Xu. Collaborative and adversarial network for unsupervised domain adaptation. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 3801–3809, 2018.

[48] Xikun Zhang, Dongjin Song, and Dacheng Tao. Hierarchical prototype networks for continual graph representation learning. IEEE Transactions on Pattern Analysis and Machine Intelligence, 45(4):4622–4636, 2022.

[49] Xikun Zhang, Dongjin Song, and Dacheng Tao. Sparsified subgraph memory for continual graph representation learning. In 2022 IEEE International Conference on Data Mining (ICDM), pages 1335–1340. IEEE, 2022.

[50] Xikun Zhang, Dongjin Song, and Dacheng Tao. Ricci curvature-based graph sparsification for continual graph representation learning. IEEE Transactions on Neural Networks and Learning Systems, 2023.

[51] Yunhe Zhang, Jinyu Cai, Qi Hao, Pengyang Wang, and See-Kiong Ng. Escaping the homophily trap: A threshold-free graph outlier detection framework via clustering-guided edge reweighting. In Proceedings of the International Conference on Learning Representations, 2026.

[52] Han Zhao, Remi Tachet Des Combes, Kun Zhang, and Geoffrey Gordon. On learning invariant representations for domain adaptation. In International conference on machine learning, pages 7523–7532. PMLR, 2019.

[53] Xin Zheng, Dongjin Song, Qingsong Wen, Bo Du, and Shirui Pan. Online GNN evaluation under test-time graph distribution shifts. In The Twelfth International Conference on Learning Representations, 2024.

[54] Fan Zhou and Chengtai Cao. Overcoming catastrophic forgetting in graph neural networks with experience replay. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 35, pages 4714–4722, 2021.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: Abstract and introduction accurately reflect the paper’s contributions and scope.

Guidelines:

• The answer NA means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A No or NA answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The limitations regarding the future research direction of the work are discussed in the conclusion section.

Guidelines:

• The answer NA means that the paper has no limitation while the answer No means that the paper has limitations, but those are not discussed in the paper.

• The authors are encouraged to create a separate "Limitations" section in their paper.

• The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

• The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

• The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

• The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

• If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

• While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes]

Justification: The full set of assumptions and proofs is provided in the paper.

Guidelines:

• The answer NA means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: Our paper fully discloses all the information needed to reproduce the main experimental results.

Guidelines:

• The answer NA means that the paper does not include experiments.

• If the paper includes experiments, a No answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

• If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

• While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: The adopted datasets are public datasets. The code of EMC is available.

Guidelines:

• The answer NA means that paper does not include experiments requiring code.

• Please see the NeurIPS code and data submission guidelines ([https://nips.cc/public/guides/CodeSubmissionPolicy](https://nips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• While we encourage the release of code and data, we understand that this might not be possible, so “No” is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

• The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines ([https://nips.cc/public/guides/CodeSubmissionPolicy](https://nips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

• The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

• At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

• Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer, etc.) necessary to understand the results?

Answer: [Yes]

Justification: Our paper specifies all the training and testing details.

Guidelines:

• The answer NA means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: Our paper shows average results over 5 runs with different random seeds and reports the variance for our metrics.

Guidelines:

• The answer NA means that the paper does not include experiments.

• The authors should answer "Yes" if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.

• The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).

• The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)

• The assumptions made should be given (e.g., Normally distributed errors).

• It should be clear whether the error bar is the standard deviation or the standard error of the mean.

• It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified.

• For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g. negative error rates).

• If error bars are reported in tables or plots, The authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [Yes]

Justification: Our paper provides sufficient information on the computer resources.

Guidelines:

• The answer NA means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: Our research complies with the NeurIPS Code of Ethics.

Guidelines:

• The answer NA means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer No, they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The societal impacts of the work are discussed in Appendix E.

Guidelines:

• The answer NA means that there is no societal impact of the work performed.

• If the authors answer NA or No, they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pretrained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: The paper poses no such risk.

Guidelines:

• The answer NA means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: The adopted datasets and compared baselines are properly credited.

Guidelines:

• The answer NA means that the paper does not use existing assets.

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

Justification: Our paper does not release new assets.

Guidelines:

• The answer NA means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: Our paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: Our paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigorousness, or originality of the research, declaration is not required.

## Answer: [N/A]

Justification: The core method development in this research does not involve LLMs as any important, original, or non-standard components.

## Guidelines:

• The answer NA means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy ([https://neurips.cc/Conferences/2025/LLM](https://neurips.cc/Conferences/2025/LLM))for what should or should not be described.

## Technical Appendices and Supplementary Material

- **A Notations 21**
- **B Algorithm 21**
- B.1 Complexity Analysis 22
- B.2 Analysis of Scalability on Memory Construction 23
- B.3 Semantic-Anchor Aggregation at Test Time 24
- **C Theoretical Justification 25**
- C.1 Reformulation of Distribution Matching 25
- C.2 Proof of Proposition C.2 26
- C.3 Proof of Proposition 3.3 . 26
- C.4 Proof of Error Upper Bounds 27
- C.5 Proof of Proposition 3.7 . 30
- **D Additional Experiments 32**
- D.1 Dataset Description 32
- D.2 Baseline Details . 32
- D.3 Experimental Setting 33
- D.4 Configurations . 34
- D.5 Performance Comparison under the GCAL Setting 34
- D.6 Extended Performance Comparison across Node- and Graph-level Tasks 34
- D.7 Additional Performance Matrices . 35
- D.8 Robustness to Different Domain-Shift Patterns 36
- D.9 Memory Construction Alternatives . 36
- D.10 Additional Visualizations of Crystallized Memories 36
- D.11 Additional Scaling Efficiency Analysis . 37
- D.12 Additional Results of Parameter Study 38
- **E Broader Impacts 39**

## A Notations

As an expansion of the notations in our work, we summarize the frequently used notations in Table 4. We adopt $G ^ { t }$ to denote the graph from the t-th target domain in the arrival order, and $G ^ { ( t ) }$ as a generic notation when the index (t) may refer to any past or current domain in $\{ 1 , \ldots , T \}$

## B Algorithm

The overall optimization process of EMC is summarized in Algorithm 1. At each step t, we first construct the memory $\tilde { G } ^ { ( t ) }$ and form the state-evolved representation $\mathbf { Z } ^ { \prime ( t ) }$ (Steps 1–3), and only then minimize $\mathcal { L }$ to update $\Theta _ { t - 1 } \rightarrow \Theta _ { t }$ (Steps 4–5). The KL term in Eq. (12) therefore measures the predictive shift on each stored memory induced by the parameter update, serving as an anti-forgetting regularizer with the stability guarantee of Proposition 3.7.

Table 4: Summary of notations and descriptions.

| Notations | Descriptions |
| --- | --- |
| T = {Gt}Tt=1 | Sequence of T graphs from target domains |
| G(<sup>t</sup>) = {A(<sup>t</sup>),X(<sup>t</sup>)} | Graph from the t-th target domain |
| A(t) ∈ RNt×Nt | Adjacency matrix of G(<sup>t</sup>) with N<sub>t</sub> nodes |
| X(t) ∈ RNt×d | Node feature of G(<sup>t</sup>) with d-dim features |
| Θ<sub>t</sub> | Model parameters adapted after t-th domain |
| Aˆ | Normalized adjacency matrix with self-loops |
| H = Aˆ <sup>K</sup>X | Embeddings after K-hop propagation |
| H' | Aggregated memory embeddings |
| G˜(<sup>t</sup>) = {A',X'} | Crystallized memory of G(<sup>t</sup>) |
| A' | Sparsified memory adjacency matrix |
| X' | Feature matrix of memory G˜(<sup>t</sup>) |
| L' | Laplacian matrix of A' |
| R<sup>i</sup> | Class-wise aggregation matrix for class i |
| Pˆ | Aggregation matrix for crystallized memories |
| Ψ | Learnable linear weight of the GNN encoder |
| Φ | Distribution over parameter configurations of Ψ |
| Z = HΨ | Representation of the original graph |
| Z' = H'Ψ | Representation of the crystallized memory |
| Z'(<sup>t</sup>) | State-evolved memory representation at step t |
| Gˆ˜(<sup>t</sup>) | Predictive distribution of the current model on G˜(<sup>t</sup>) |
| ϵ<sup>t</sup>(hˆ) | Prediction risk on the t-th target domain |
| D<sub>KL</sub>(·∥·) | KL-divergence between two distributions |
| d<sub>H</sub>(·,·) | H-divergence |
| L, L<sub>Adp</sub> | Adaptation losses |
| α, β, τ | Hyperparameters of EMC |
| w<sub>t-1</sub>,w<sub>t</sub> | Convex-combination weights for state-evolving memory |
| λ | Memory size scaling factor, N<sub>t</sub> = λ-1<sub>N</sub>t' |

## B.1 Complexity Analysis

The pipeline of EMC consists of the following components: Structure-aware Feature Propagation, Redundancy-eliminated Memory Construction, State Evolving Field Modeling, and Parameter Update. We analyze the time complexity of each module per test-time step t with input $G ^ { t }$

• **Structure-aware Feature Propagation**: This step performs K-hop neighborhood smoothing over the input graph, with complexity $\mathcal { O } ( K | \mathcal { E } _ { t } | d )$ , where $| \mathcal { E } _ { t } |$ is the number of edges and d is the node feature dimension. We then use confidence-weighted K-means clustering for partitioning each class. Let $| C _ { i } |$ be the number of nodes in class i and $| C _ { i } ^ { \prime } |$ be the number of clusters. The time complexity for class i is $\mathcal { O } ( | C _ { i } | | C _ { i } ^ { \prime } | d n _ { \mathrm { i t e r } } )$ , where $n _ { \mathrm { i t e r } }$ is the number of K-means iterations. This process is repeated for each class.

• **Redundancy-eliminated Memory Construction**: Computing pairwise cosine similarity among $N _ { t } ^ { \prime }$ memory nodes takes $\mathcal { O } ( N _ { t } ^ { \prime 2 } d )$ . Solving the regularized least-squares problem involves matrix inversion with complexity $\mathring { \mathcal { O } } ( \mathring { N _ { t } ^ { \prime } { } ^ { 3 } } + N _ { t } ^ { \prime } { } ^ { 2 } \mathring { d } + ( K + 1 ) N _ { t } ^ { \prime } | \mathcal { E } _ { t } | ^ { \prime } + d | \mathring { \mathcal { E } } _ { t } | ^ { \prime } )$ , where $| \mathcal { E } _ { t } | ^ { \prime }$ is the number of edges in the memory graph. The solution is efficient because $\dot { N _ { t } ^ { \prime } } \ll N _ { t }$

• **State Evolving Field Modeling**: Fusion of memories from previous and current time steps involves linear interpolation of node embeddings and has negligible cost: $\mathcal { O } ( N _ { t } ^ { \prime } d )$

• **Parameter Update**: The loss computation includes entropy and KL-divergence between memory predictions. For t total adaptation steps, the cumulative cost of computing $\mathcal { L } _ { \mathrm { A d p } }$ scales as $\mathcal { O } ( t N _ { t } ^ { \prime } \dot { d } )$ across domains. Parameter updates via gradient descent depend on the model size but are standard and efficient in practice.

The total time complexity per test graph $G ^ { t }$ is dominated by class-wise partitioning and memory feature construction. However, since the memory size $N _ { t } ^ { \prime }$ is only a small fraction $( \mathbf { e . g . } , 1 \% )$ of the original graph size $N _ { t } ,$ EMC remains highly efficient. Techniques such as approximate clustering (e.g., FAISS [7]) and sparse propagation further accelerate the process, making the method suitable for real-time test-time adaptation under continual drift.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1: Test-Time Adaptation Process of EMC.
Input: Sequence of test graph samples $\{ G ^ { ( t ) } = ( \mathbf { A } ^ { ( t ) } , \mathbf { X } ^ { ( t ) } ) \} _ { t = 1 } ^ { T }$ from T domains;
pre-trained GNN f with parameters $\Theta _ { 0 }$
Output: Adapted parameters $\{ \dot { \Theta } _ { t } \} _ { t = 1 } ^ { T } .$
1 Initialize the model with $\Theta _ { 0 }$
2 for $t = 1$ to T do
// Step 1: Structure-aware Feature Propagation
3 Compute $\mathbf { H } ^ { ( t ) } \leftarrow \hat { \mathbf { A } } ^ { K } \mathbf { X } ^ { ( t ) } .$
4 Compute aggregation matrix $\hat { \mathbf { P } } ^ { ( t ) }$ via Eq. (1).
5 Obtain aggregated features $\mathbf { H } ^ { \prime ( t ) } \leftarrow \hat { \mathbf { P } } ^ { ( t ) } \mathbf { H } ^ { ( t ) }$
$/ /$ Step 2: Redundancy-eliminated Memory Construction
6 Build sparse adjacency $\mathbf { A } ^ { \prime ( t ) }$ via Eq. (5).
7 Solve closed-form objective for $\mathbf { X } ^ { \prime ( t ) }$ via Eq. (6).
8 Construct domain-specific memory $\tilde { G } ^ { ( t ) } = ( \mathbf { A } ^ { \prime ( t ) } , \mathbf { X } ^ { \prime ( t ) } )$
$/ /$ Step 3: State Evolving Field
9 $\mathbf { Z } ^ { \prime ( t ) } \leftarrow w _ { t - 1 }   \mathbf { Z } ^ { \prime ( t - 1 ) } + w _ { t }   \mathbf { Z } ^ { \prime ( t ) }$ via Eq. (8).
// Step 4: Adaptation Loss Computation
10 Compute $\begin{aligned} { \mathcal { L } \leftarrow H ( G ^ { ( t ) } ) + \beta \cdot \mathcal { L } _ { \operatorname { A d p } } ( \tilde { G } ^ { 1 : t - 1 } ) } \\ \end{aligned}$ via Eq. (12).
$/ /$ Step 5: Parameter Update
11 Update $\mathbf { \bar { \Theta } } _ { t - 1 } \rightarrow \mathbf { \Theta } _ { t }$ via gradient descent on ${ \mathcal { L } } .$
12 end
13 return $\{ \Theta _ { t } \} _ { t = 1 } ^ { T }$
</div>

**Complexity Comparison with the Baseline GCAL.** Compared with our efficient closed-form memory crystallization, GCAL [31] introduces substantial additional computational overhead at each adaptation step. Specifically, for the t-th test-time domain $G ^ { t } = ( \mathbf { A } ^ { t } , \mathbf { \dot { X } } ^ { t } )$ , the extra complexity mainly comes from the following components:

• **VGAE Encoding:** Encoding the input graph into latent mean and variance representations incurs a cost of $\mathcal { O } ( \mathcal { E } _ { t } d + \bar {  } N _ { t } d ^ { 2 } )$ , where $N _ { t }$ and $\mathcal { E } _ { t }$ are the number of nodes and edges in $G ^ { t }$ , respectively, and d is the node feature dimension.

• **VGAE Decoding:** Reconstructing the synthetic graph $\tilde { G } ^ { t }$ through sampling and edge scoring requires $\mathcal { O } ( N _ { t } ^ { 2 } d )$ due to pairwise similarity computations.

• Dual Forward Pass: Forwarding both $G ^ { t }$ and $\tilde { G } ^ { t }$ through the base GNN leads to $\mathcal { O } ( \mathcal { E } _ { t } d + N _ { t } d ^ { 2 } +$ $\bar { \mathcal { E } } _ { t } d + N _ { t } ^ { \prime } d ^ { 2 } )$ , where $N _ { t } ^ { \prime }$ and $\bar { \mathcal { E } } _ { t }$ denote the node and edge count of the synthetic graph $\tilde { G } ^ { t }$

• **Gradient Matching:** Computing real gradients and second-order synthetic gradients with respect to $P$ model parameters has cost $\tilde { \mathcal { O } } ( \tilde { P + P ^ { 2 } } )$

• **Regularization Terms:** The KL divergence and reparameterization loss over latent variables add $\mathcal { O } ( N _ { t } d )$ complexity, and the MMD loss comparing node embeddings from $G ^ { t }$ and $\tilde { G } ^ { t }$ incurs $\mathcal { O } ( N _ { t } \dot { N } _ { t } ^ { \prime } d )$

• **Additional Inner-loop Iterations:** All steps above are repeated for L inner-loop updates, resulting in a total cost of $\mathcal { O } \big ( \dot { L ^ { \cdot } } \cdot ( \mathcal { E } _ { t } d + N _ { t } d ^ { 2 } + N _ { t } ^ { \dot { 2 } } d + \bar { \mathcal { E } _ { t } } d + N _ { t } ^ { \prime } \dot { d } ^ { 2 } + P + P ^ { 2 } + N _ { t } \dot { N _ { t } ^ { \prime } } d ) \big )$

In each adaptation epoch, GCAL introduces the above-mentioned additional computational overhead, which is further amplified during the parameter update stage of the GNN model. This design leads to significantly higher time and memory costs during continual test-time adaptation, making GCAL less practical for long-horizon or resource-constrained scenarios.

## B.2 Analysis of Scalability on Memory Construction

The closed-form construction in EMC is designed for scalability: the linear system $\mathbf { X } ^ { \prime } = ( \mathbf { Q } ^ { \top } \mathbf { Q } +$ $\alpha \mathbf { L } ^ { \prime } ) ^ { - 1 } \mathbf { Q } ^ { \top } \mathbf { H } ^ { \prime }$ is solved on the small memory graph of size $N _ { t } ^ { \prime }$ rather than on the full input of size

$N _ { t } .$ With $N _ { t } ^ { \prime } = 0 . 0 1 N _ { t }$ throughout our experiments, the linear system stays compact regardless of the input scale, decoupling the dominant cost of memory construction from the input size. This compact formulation is what makes the method memory-efficient (▷ Section 4.2) and what we now show transfers to large input graphs.

**Sparsity from the design.** The similarity threshold $\tau$ in Eq. (5) keeps only edges between node pairs whose embeddings are sufficiently close, so the memory adjacency $\mathbf { A } ^ { \prime }$ is constructed sparse by design rather than densified post hoc. As a result, $\mathbf { Q } = \hat { \mathbf { A } } ^ { \prime K }$ inherits this sparsity, and the resulting linear system remains well-conditioned and efficient to solve in practice.

Table 5: Memory-construction scaling on a single graph up to 200k nodes (memory size $N _ { t } ^ { \prime } =$ $0 . 0 1 N _ { t } )$ . The matrix inversion in Eq. (6) stays under 1 second even at $N _ { t } = 2 0 0 \mathrm { k }$

| Metric / #Node | 1k | 2k | 5k | 10k | 20k | 40k | 50k | 100k | 200k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matrix Inversion Time (s) | 0.0077 | 0.0096 | 0.0156 | 0.0234 | 0.0974 | 0.1142 | 0.1224 | 0.3211 | 0.7121 |
| Total Processing Time (s) | 0.6414 | 1.0703 | 2.8145 | 17.7121 | 54.2386 | 184.0252 | 271.6589 | 1158.5502 | 5580.7541 |
| GPU Memory (MiB) | 11.38 | 15.17 | 29.75 | 66.17 | 181.71 | 564.07 | 829.68 | 3358.29 | 12806.52 |

**Empirical scaling on a single graph.** Table 5 reports runtime and GPU memory of the memoryconstruction step on a single Erdos–Rényi graph as the node count ˝ $N _ { t }$ grows from 1k to 200k (memory size fixed at $\hat { N _ { t } ^ { \prime } } = 0 . 0 1 \tilde { N _ { t } } )$ . The matrix inversion remains under 1 second even at $N _ { t } = 2 0 0 \mathrm { k } ,$ , while total processing scales near-linearly in the dominant propagation term, confirming that the closed-form solver is not a bottleneck at industrial scale.

## B.3 Semantic-Anchor Aggregation at Test Time

We elaborate on how class-wise node partitioning in Section 3.1 is instantiated at test time, where ground-truth labels of target-domain graphs are unavailable, and explain why the resulting memories are robust to noisy partitioning.

**Test-Time Setting under Continual Drift.** We consider a standard covariate shift setting, where the label space remains unchanged across domains, $\mathit { i . e . , } \mathbb { P } _ { \mathcal { S } } ( Y ) = \mathbb { P } _ { \mathcal { T } } ( Y )$ and $\mathbb { P } _ { \mathcal { S } } ( G ) \neq \bar { \mathbb { P } _ { \mathcal { T } } } ( G )$ . That is, distribution shifts at test time affect the input graph distributions, while the semantic meanings of classes are consistent with those observed during pre-training. This assumption is critical: under covariate shift the class-conditional decision boundary is preserved across domains, so systematic confident misclassification by the current model is substantially less likely than under label shift.

**Semantic Anchors for Class-wise Aggregation.** Class-wise partitioning at test time is guided by the model’s predicted semantics rather than ground-truth labels. Concretely, given a node v in the incoming graph $G ^ { ( t ) }$ , the current model with parameters $\Theta _ { t - 1 }$ produces a predictive distribution $p _ { \mathbf { \Theta } _ { t - 1 } } ( y | v )$ , from which a soft semantic assignment is derived together with a confidence score $r _ { v } = \operatorname { m a x } _ { c \in \mathcal { Y } } p _ { \mathbf { \Theta } _ { t - 1 } } ( y = c | v )$ . Nodes with similar predicted semantics are grouped together, and the confidence score weights each node’s contribution to the resulting centroid through the aggregation matrix $\mathbf { R } ^ { i }$ in Eq. (1). Crucially, the predicted semantics serve as semantic anchors for grouping rather than as supervisory targets, so the procedure does not rely on the correctness of any individual assignment.

**Design Choices that Stabilize the Aggregation.** Memory crystallization in EMC relies on four complementary design choices that together keep aggregation stable under continual drift:

• **Covariate shift limits systematic errors.** As stated above, the preserved class-conditional decision boundary makes systematic confident misclassification far less likely than under label shift.

• **Anchors are not supervisory targets.** They are used only to partition nodes into sub-clusters for centroid aggregation. Even noisy assignments yield valid centroids through a many-to-one smoothing effect, analogous to the behavior of k-means under individual point mislabeling [24].

• K**-hop propagation denoises before partitioning.** The features $\mathbf { H } = \hat { \mathbf { A } } ^ { K } \mathbf { X }$ aggregate neighborhood information, smoothing out local prediction errors before memory construction.

• **Dirichlet regularization provides an independent smoothness constraint.** The term α · $\operatorname { t r } ( \mathbf { X } ^ { \prime \top } \mathbf { L } ^ { \prime } \mathbf { X } ^ { \prime } )$ in Eq. (6) enforces feature smoothness on the crystallized memory, further reducing any residual noise from partitioning.

Empirically, EMC consistently outperforms baselines on all four datasets (▷ Section 4.2), including Elliptic (temporal Bitcoin transaction shifts that can be abrupt) and OGB-Arxiv (year-by-year citation shifts), confirming that the four design choices above translate into reliable partitioning under continual drift in practice.

## C Theoretical Justification

## C.1 Reformulation of Distribution Matching

We provide a complete proof for Proposition 3.1 and retain the original analysis in the remark. We denote the memory crystallized from $G ^ { ( t ) }$ as $\tilde { G } ^ { ( t ) }   =   \{ \mathbf { A } ^ { \prime } , \mathbf { X } ^ { \prime } \}$ . After multi-hop propagation, let $\mathbf { Z } = \mathbf { H } \mathbf { \Psi } = \hat { \mathbf { A } } ^ { K } \mathbf { X } \mathbf { \Psi }$ and $\mathbf { Z } ^ { \prime } = \mathbf { H } ^ { \prime } \mathbf { \Psi } = \hat { \mathbf { A } } ^ { \prime K } \mathbf { X } ^ { \prime } \mathbf { \Psi }$ denote the representations of the original graph $G ^ { ( t ) }$ and its memory $\tilde { G } ^ { ( t ) }$ , respectively, where Ψ is the learnable linear weight of the GNN encoder and Φ is the distribution over its parameter configurations. To directly align the distribution of the input domain with that of its memory, the discrepancy between propagated features is minimized as:

$$
\operatorname* { m i n } _ { \tilde { G } ^ { ( t ) } } \mathop { \mathbb { E } } _ { \mathbf { \Psi } \sim \Phi } \left\| \mathbf { P } ^ { \prime } \mathbf { H } ^ { \prime } \mathbf { \Psi } - \mathbf { P } \mathbf { H } \mathbf { \Psi } \right\| ^ { 2 } .\tag{14}
$$

**Proposition C.1** (Restatement of Proposition 3.1). Assuming that nodes in $\tilde { G } ^ { ( t ) }$ are organized in ascending order, $\mathbf { P } ^ { \prime }$ degenerates into the identity matrix I. Let $\hat { \mathbf { P } }$ be the row-normalized version of P. Then, the objective in Eq. (14) can be upper-bounded by:

$$
\mathop { \mathbb { E } } _ { \mathbf { \Psi } \sim \Phi } \left\| \mathbf { H } ^ { \prime } \mathbf { \Psi } - \hat { \mathbf { P } } \mathbf { H } \mathbf { \Psi } \right\| ^ { 2 } \leq \mathop { \mathbb { E } } _ { \mathbf { \Psi } \sim \Phi } \left\| \mathbf { H } ^ { \prime } - \hat { \mathbf { P } } \mathbf { H } \right\| ^ { 2 } \left\| \mathbf { \Psi } \right\| ^ { 2 } .\tag{15}
$$

Proof. We start from $\mathrm { E q . }$ (14). Under the canonical ordering of nodes in $\tilde { G } ^ { ( t ) }$ , we have $\mathbf { P } ^ { \prime } = \mathbf { I } .$ By the construction of the aggregation matrix in the main text, $\mathbf { P }$ aggregates nodes within each class-wise subclass, and $\hat { \mathbf { P } }$ is its row-normalized version. Thus Eq. (14) reduces to

$$
\mathop { \mathbb { E } } _ { \mathbf { \Psi } \sim \Phi } \left\| \mathbf { H } ^ { \prime } \mathbf { \Psi } - \hat { \mathbf { P } } \mathbf { H } \mathbf { \Psi } \right\| ^ { 2 } .\tag{16}
$$

Let $\mathbf { M } \doteq \mathbf { H } ^ { \prime } - \hat { \mathbf { P } } \mathbf { H }$ . Then

$$
\left\| \mathbf { H } ^ { \prime } \mathbf { \Psi } - \hat { \mathbf { P } } \mathbf { H } \mathbf { \Psi } \right\| ^ { 2 } = \| \mathbf { M } \mathbf { \Psi } \| ^ { 2 } .\tag{17}
$$

By sub-multiplicativity of matrix norms, for any compatible matrices M and $\mathbf { \Psi }$ ,

$$
\left\| \mathbf { M } \mathbf { \Psi } \right\| \leq \left\| \mathbf { M } \right\| \| \mathbf { \Psi } \| .\tag{18}
$$

Squaring both sides yields

$$
\begin{array} { r } { \| \mathbf { M } \mathbf { \Psi } \| ^ { 2 } \leq \| \mathbf { M } \| ^ { 2 }   \| \mathbf { \Psi } \| ^ { 2 } . } \end{array}\tag{19}
$$

Taking expectation over $\mathbf { \Psi } \sim \Phi$ on both sides gives

$$
\begin{array} { r } { \mathbb { E } _ { \mathbf { \Psi } \sim \Phi } \| \mathbf { M } \mathbf { \Psi } \| ^ { 2 } \leq \mathbb { E } _ { \mathbf { \Psi } \sim \Phi } \left( \| \mathbf { M } \| ^ { 2 }   \| \mathbf { \Psi } \| ^ { 2 } \right) = \| \mathbf { M } \| ^ { 2 }   \mathbb { E } _ { \mathbf { \Psi } \sim \Phi } \| \mathbf { \Psi } \| ^ { 2 } , } \end{array}\tag{20}
$$

where we used that $\mathbf { M } = \mathbf { H } ^ { \prime } - \hat { \mathbf { P } } \mathbf { H }$ is independent of Ψ. Substituting back M and rewriting yields Eq. (15), completing the proof. □

**Remark.** The objective in Eq. (14) is upper-bounded by Eq. (15), where $\mathbf { \Psi }$ is the (random) weight matrix that transforms the K-th order propagated features H′and H. Here $\hat { \mathbf { A } } ^ { \prime }   =   \tilde { \mathbf { D } } ^ { \prime \frac { 1 } { 2 } } \tilde { \mathbf { A } } ^ { \prime } \tilde { \mathbf { D } } ^ { \prime \frac { 1 } { 2 } }$ and $\hat { \mathbf { A } } = \tilde { \mathbf { D } } ^ { \frac { 1 } { 2 } } \tilde { \mathbf { A } } \tilde { \mathbf { D } } ^ { \frac { 1 } { 2 } }$ represent the symmetric normalized adjacency matrices, where $\tilde { \mathbf { A } } ^ { \prime }$ and Ã are adjacency matrices with self-loops, and $\tilde { \mathbf { D } } ^ { \prime }$ and $\tilde { \bf D }$ are degree matrices for $\tilde { \mathbf { A } } ^ { \prime }$ and Ã . Since Ψ is independent of both $\tilde { G } ^ { ( t ) }$ and ${ \hat { \mathbf { P } } } ,$ minimizing the upper bound reduces to the deterministic matching problem:

$$
\operatorname { a r g } \operatorname* { m i n } _ { \tilde { G } ^ { ( t ) } , \hat { \mathbf { P } } } \left\| \mathbf { H } ^ { \prime } - \hat { \mathbf { P } } \mathbf { H } \right\| ^ { 2 } .\tag{21}
$$

According to Proposition C.1, we expect a symmetric encoding procedure between the original $G ^ { ( t ) }$ and the crystallized memory $\tilde { G } ^ { ( \hat { t } ) }$ . Therefore, our goal is to construct $\mathbf { A } ^ { \prime }$ and $\mathbf { X } ^ { \prime }$ satisfying $\hat { \mathbf { A } } ^ { \prime K } \mathbf { X } ^ { \prime } = \mathbf { H } ^ { \prime }$ . To this end, we utilize a pre-defined graph structure and compute $\mathbf { X } ^ { \prime }$ in closed form. Specifically, we construct the structure via a similarity-based thresholding scheme:

$$
\mathbf { A } _ { i , j } ^ { \prime } = \left\{ \begin{aligned} { 1 \quad } & { { } \mathrm { i f } \: \cos ( \mathbf { H } _ { i } ^ { \prime } , \mathbf { H } _ { j } ^ { \prime } ) > \tau , } \\ { 0 \quad } & { { } \mathrm { o t h e r w i s e } , } \end{aligned} \right.\tag{22}
$$

where $\cos ( \cdot , \cdot )$ measures the cosine similarity and τ is the hyper-parameter for graph sparsification. To ensure that reconstructed features change smoothly between connected nodes, we introduce the Dirichlet energy constraint [18] into the feature reconstruction loss to quantify the smoothness of graph signals. The optimization objective for $\mathbf { X } ^ { \prime }$ is:

$$
\operatorname { a r g } \operatorname* { m i n } _ { \mathbf { X } ^ { \prime } } \left\| \hat { \mathbf { A } } ^ { \prime K } \mathbf { X } ^ { \prime } - \mathbf { H } ^ { \prime } \right\| ^ { 2 } + \alpha \operatorname { t r } ( \mathbf { X } ^ { \prime \top } \mathbf { L } ^ { \prime } \mathbf { X } ^ { \prime } ) ,\tag{23}
$$

where $\mathbf { L } ^ { \prime } = \mathbf { D } ^ { \prime } - \mathbf { A } ^ { \prime }$ is the Laplacian matrix, $\mathbf { D } ^ { \prime }$ is the degree matrix, and α controls the smoothness strength.

## C.2 Proof of Proposition C.2

**Proposition C.2.** Assume that $\tilde { G } ^ { ( t ) } = \{ \mathbf { A } ^ { \prime } , \mathbf { X } ^ { \prime } \}$ is the crystallized memory of an input graph; the closed-form solution of Eq. (23) takes the form $\begin{array} { r } { \mathbf { X } ^ { \prime } = ( \mathbf { Q } ^ { \top } \mathbf { Q } + \alpha \mathbf { L } ^ { \prime } ) ^ { - 1 } \mathbf { Q } ^ { \top } \mathbf { H } ^ { \prime } } \end{array}$ , where $\mathbf { Q } = \hat { \mathbf { A } } ^ { \prime K }$

Proof. Let us denote the objective in Eq. (23) as $\mathcal { I } = \left\| \hat { \mathbf { A } } ^ { \prime K } \mathbf { X } ^ { \prime } - \mathbf { H } ^ { \prime } \right\| ^ { 2 } + \alpha \operatorname { t r } ( \mathbf { X } ^ { \prime \top } \mathbf { L } ^ { \prime } \mathbf { X } ^ { \prime } )$ . To solve the optimization problem in Eq. (23), we compute the first- and second-order derivatives of I with respect to $\mathbf { X } ^ { \prime }$

$$
\begin{aligned} { \frac { \partial \mathcal { I } } { \partial \mathbf { X } ^ { \prime } } } & { { } = 2 \mathbf { Q } ^ { \top } ( \mathbf { Q } \mathbf { X } ^ { \prime } - \mathbf { H } ^ { \prime } ) + \alpha ( \mathbf { L } ^ { \prime } + \mathbf { L } ^ { \prime \top } ) \mathbf { X } ^ { \prime } = 2 ( \mathbf { Q } ^ { \top } \mathbf { Q } + \alpha \mathbf { L } ^ { \prime } ) \mathbf { X } ^ { \prime } - 2 \mathbf { Q } ^ { \top } \mathbf { H } ^ { \prime } , } \\ { \frac { \partial ^ { 2 } \mathcal { I } } { \partial \mathbf { X } ^ { \prime 2 } } } & { { } = 2 ( \mathbf { Q } ^ { \top } \mathbf { Q } + \alpha \mathbf { L } ^ { \prime } ) . } \\ \end{aligned}\tag{24}
$$

According to the definition of $\mathbf { A } ^ { \prime }$ in Eq. (22), both $\mathbf { L } ^ { \prime }$ and Q are positive semi-definite matrices. Therefore, the second-order derivative $\frac { \partial ^ { 2 } \mathcal { T } } { \partial \mathbf { X } ^ { \prime 2 } }$ is positive semi-definite, and the objective function I is convex. This implies that the first-order derivative $\frac { \partial \mathcal { T } } { \partial \mathbf { X } ^ { \prime } }$ corresponds to a convex function with a unique minimum. Setting the gradient to zero yields the closed-form solution:

$$
\begin{array} { r } { \mathbf { X } ^ { \prime } = ( \mathbf { Q } ^ { \top } \mathbf { Q } + \alpha \mathbf { L } ^ { \prime } ) ^ { - 1 } \mathbf { Q } ^ { \top } \mathbf { H } ^ { \prime } , } \end{array}\tag{25}
$$

where $\mathbf { Q } = \hat { \mathbf { A } } ^ { \prime K }$

**Remark.** The closed-form solution operates on a compact $N _ { t } ^ { \prime } \times N _ { t } ^ { \prime }$ system over the crystallized memory rather than on the full $N _ { t } \times N _ { t }$ system over the input graph, with $N _ { t } ^ { \prime } \ll N _ { t }$ . This decoupling between the construction cost and the input scale is the key reason EMC attains a much smaller memory footprint than methods that train auxiliary modules on the full input graph.

## C.3 Proof of Proposition 3.3

The following result identifies the precise condition under which marginal alignment is equivalent to joint alignment, motivating the state-evolving design that follows.

**Proposition C.3.** Given any pair of sequences of samples from the target domain, $\mathcal { T } = \{ G ^ { t } \} _ { t = 1 } ^ { T }$ and the corresponding crystallized memories $\tilde { \mathcal { T } } = \{ \tilde { G } ^ { t } \} _ { t = 1 } ^ { T }$ , following the joint distributions $\mathbb { P } _ { G ^ { 1 : T } }$ and $\mathbb { Q } _ { \tilde { G } ^ { 1 : T } }$ respectively, with each $G ^ { t }$ and $\tilde { G } ^ { t }$ following the marginal distributions $\mathbb { P } _ { G ^ { t } }$ and $\mathbb { Q } _ { \tilde { G } ^ { t } }$ . Then the following relation holds:

$$
\mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { 1 : T } } \mathbin \Vert \mathbb { Q } _ { \hat { G } ^ { 1 : T } } ) \equiv \sum _ { t = 1 } ^ { T } \mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { t } } \mathbin \Vert \mathbb { Q } _ { \hat { G } ^ { t } } ) \quad \operatorname { i f f } \quad \mathbb { P } _ { G ^ { 1 : T } } = \prod _ { t = 1 } ^ { T } \mathbb { P } _ { G ^ { t } } , \quad \mathbb { Q } _ { \hat { G } ^ { 1 : T } } = \prod _ { t = 1 } ^ { T } \mathbb { Q } _ { \hat { G } ^ { t } } ,\tag{26}
$$

where $\mathcal { D } _ { \mathrm { K L } }$ denotes the Kullback–Leibler divergence and ≡ indicates that the two expressions are identically equal.

Proof. First, we prove sufficiency: if the snapshots are temporally independent, then the two expressions coincide. By the definition of KL divergence and its chain rule, the divergence between the joint distributions of $\mathcal { T }$ and $\tilde { \mathcal { T } }$ can be expanded as:

$$
\begin{aligned} { } & { { } \mathcal { D } _ { \mathsf { K L } } ( \mathbb { P } _ { G ^ { 1 : T } } \| \mathbb { Q } _ { \tilde { G } ^ { 1 : T } } ) } \\ { = } & { { } \sum _ { G ^ { 1 : T } } \mathbb { P } _ { G ^ { 1 : T } } \operatorname { l o g } \frac { \mathbb { P } _ { G ^ { 1 : T } } } { \mathbb { Q } ( \tilde { G } ^ { 1 : T } ) } } \\ { = } & { { } \sum _ { G ^ { 1 : T } } \mathbb { P } _ { G ^ { 1 : T } } \operatorname { l o g } \frac { \mathbb { P } ( G ^ { 1 } ) } { \mathbb { Q } ( \tilde { G } ^ { 1 } ) } + \sum _ { G ^ { 1 : T } } \mathbb { P } _ { G ^ { 1 : T } } \operatorname { l o g } \frac { \prod _ { t = 2 } ^ { T } \mathbb { P } ( G ^ { t } \mid G ^ { 1 : t - 1 } ) } { \prod _ { t = 2 } ^ { T } \mathbb { Q } ( \tilde { G } ^ { t } \mid \tilde { G } ^ { 1 : t - 1 } ) } } \\ { = } & { { } \sum _ { G ^ { 1 } } \mathbb { P } ( G ^ { 1 } ) \operatorname { l o g } \frac { \mathbb { P } ( G ^ { 1 } ) } { \mathbb { Q } ( \tilde { G } ^ { 1 } ) } + \sum _ { t = 2 } ^ { T } \sum _ { G ^ { 1 : t - 1 } } \mathbb { P } ( G ^ { 1 : t - 1 } ) \Big [ \sum _ { \tilde { G } ^ { t } } \mathbb { P } ( G ^ { t } \mid G ^ { 1 : t - 1 } ) \operatorname { l o g } \frac { \mathbb { P } ( G ^ { t } \mid G ^ { 1 : t - 1 } ) } { \mathbb { Q } ( \tilde { G } ^ { t } \mid \tilde { G } ^ { 1 : t - 1 } ) } \Big ] } \\ { = } & { { } \mathcal { D } _ { \mathsf { K L } } ( \mathbb { P } _ { G ^ { 1 } } \| \mathbb { Q } _ { \tilde { G } ^ { 1 } } ) + \sum _ { t = 2 } ^ { T } \mathcal { D } _ { \mathsf { K L } } ( \mathbb { P } _ { G ^ { t } \mid G ^ { 1 : t - 1 } } \| \mathbb { Q } _ { \tilde { G } ^ { t } \mid \tilde { G } ^ { 1 : t - 1 } } ) . } \\ \end{aligned}\tag{27}
$$

Under the assumption of temporal independence, $\begin{array} { r } { i . e . ,   \mathbb { P } _ { G ^ { 1 : T } } = \prod _ { t = 1 } ^ { T } \mathbb { P } _ { G ^ { t } } } \end{array}$ and $\begin{array} { r } { \mathbb { Q } _ { \tilde { G } ^ { 1 : T } } = \prod _ { t = 1 } ^ { T } \mathbb { Q } _ { \tilde { G } ^ { t } } } \end{array}$ each conditional distribution $\mathbb { P } _ { G ^ { t } | G ^ { 1 : t - 1 } }$ reduces to the marginal $\dot { \mathbb { P } G ^ { t } }$ , and likewise for $\mathbb { Q } .$ As a result, the sum of conditional KL terms collapses to $\textstyle \sum _ { t = 2 } ^ { T } \mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { t } } \mathbin \Vert \mathbb { Q } _ { \tilde { G } ^ { t } } )$ . Hence the joint KL over the graph–memory divergence collapses to:

$$
\mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { 1 : T } } \| \mathop { \mathbb { Q } _ { \tilde { G } ^ { 1 : T } } } ) = \sum _ { t = 1 } ^ { T } \mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { t } } \| \mathop { \mathbb { Q } _ { \tilde { G } ^ { t } } } ) .\tag{28}
$$

Conversely, if the equality between the joint KL and the sum of marginal KLs holds, then by the chain-rule expansion above, every conditional KL term $\mathcal { D } _ { \operatorname { K L } } ( \mathbb { P } _ { G ^ { t } | G ^ { 1 : t - 1 } } \| \mathop { \mathbb { Q } _ { \tilde { G } ^ { t } | \tilde { G } ^ { 1 : t - 1 } } } )$ must equal $\mathcal { D } _ { \mathrm { K L } } ( \mathbb { P } _ { G ^ { t } } \|   \mathbb { Q } _ { \tilde { G } ^ { t } } )$ for all t. By the strict convexity of KL divergence, this forces $\mathbb { P } _ { G ^ { t } | G ^ { 1 : t - 1 } } = \mathbb { P } _ { G ^ { t } }$ and $\mathbb { Q } _ { \tilde { G } ^ { t } | \tilde { G } ^ { 1 : t - 1 } } = \mathbb { Q } _ { \tilde { G } }$ t almost surely, i.e., temporal independence. □

**Remark.** Proposition C.3 is a biconditional: it characterizes precisely when summing per-domain KL divergences equals the joint KL divergence, namely when and only when the domains (and their crystallized memories) are independent. Aligning the marginal distributions of individual graphs $G ^ { ( t ) }$ is therefore sufficient to ensure joint distribution alignment over the given sequence of test samples if and only $i f$ the memories are independent. Since real test-time domains are generally correlated under continual drift, this implies that aligning marginal distributions alone is insufficient, motivating us to model the relationships among continuously arriving test samples under covariate shift through the state evolving field over crystallized memories.

## C.4 Proof of Error Upper Bounds

**Definition C.4** (Classification error). The classification error of the function $\hat { h }$ under domain $\mathcal { D } _ { i }$ defined as

$$
\epsilon _ { i } ( \hat { h } ) = \mathbb { E } _ { X \sim \mathcal { D } _ { i } } | \hat { h } ( X ) - h ( X ) | .\tag{29}
$$

For binary classification functions h and $\hat { h } ,$ we have:

$$
\begin{aligned} { \epsilon _ { i } ( \hat { h } ) = \epsilon _ { i } ( \hat { h } , h ) } & { { } = \mathbb { E } _ { X \sim \mathcal { D } _ { i } } | \hat { h } ( X ) - h ( X ) | } \\ { } & { { } = \mathbb { P } _ { X \sim \mathcal { D } _ { i } } ( \hat { h } ( X ) \neq h ( X ) ) . } \\ \end{aligned}\tag{30}
$$

**Definition C.5** (H-divergence). Given two induced domain feature space distributions $\tilde { \mathcal { D } } _ { s } , \tilde { \mathcal { D } } _ { t }$ and a hypothesis space H, the H-divergence between $\tilde { \mathcal { D } } _ { s }$ and $\tilde { \mathcal { D } } _ { t }$ is defined as:

$$
d _ { \mathcal { H } } ( \tilde { \mathcal { D } } _ { s } , \tilde { \mathcal { D } } _ { t } ) = 2 \operatorname* { s u p } _ { h \in \mathcal { H } } \left| \mathbb { E } _ { X \sim \tilde { \mathcal { D } } _ { s } } [ h ( X ) = 1 ] - \mathbb { E } _ { X \sim \tilde { \mathcal { D } } _ { t } } [ h ( X ) = 1 ] \right| .\tag{31}
$$

**Setting for the bounds.** We adopt the standard domain-adaptation framework [52] as the analytical setting, whose bounds are applied to each single adaptation step, where $\mathbb { P } _ { S }$ refers to the source distribution from which $\Theta _ { 0 }$ is pre-trained and $\bar { \mathbb { P } } _ { T }$ refers to the empirical distribution of the current target graph $G ^ { t }$ . The bounds therefore characterize per-step generalization behavior; the continual aspect across $\{ G ^ { t } \} _ { t = 1 } ^ { T }$ is handled separately through the state-evolving design in Theorem 3.6 and the stability bound in Proposition 3.7, which together control how predictive behavior on past memories evolves as $\Theta _ { t - 1 } \rightarrow \Theta _ { t }$

**Lemma C.6** (Error Upper Bound for Domain Shift [52]). Let $\tilde { \mathbb { P } } _ { S }$ and $\tilde { \mathbb { P } } _ { T }$ denote the induced distributions over the feature space for $\mathbb { P } _ { S }$ and $\mathbb { P } _ { T }$ . The following inequality holds for the risk $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ with single step adaptation on the target domain $\mathbb { P } _ { \mathcal { T } }$ :

$$
\begin{aligned} { \epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } ) \leq \operatorname* { m i n } \{ \epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) , \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) \} + \epsilon ^ { \mathcal { S } } ( \hat { h } ) + d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) , } \\ \end{aligned}\tag{32}
$$

where $d \mathcal { H }$ is the H-divergence.

**Remark.** Note that this bound was first derived by [52]. The first term measures the disagreement between the source and target labeling functions, the second term is the source error, and the third term quantifies the discrepancy between the marginal feature distributions. The bound identifies three key factors for successful domain adaptation: small source risk, close marginal distributions, and consistent labeling functions across domains.

**Lemma C.7.** Let $\tilde { \mathbb { P } } _ { S }$ and $\tilde { \mathbb { P } } _ { T }$ denote the induced distributions over the feature space for $\mathbb { P } _ { S }$ and $\mathbb { P } _ { T }$ Then for any $h ^ { \mathcal { S } } \in \mathcal { \tilde { H } } , h ^ { \mathcal { T } } \in \mathcal { H } ,$ , we have

$$
| \epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) - \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) | \leq d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) .\tag{33}
$$

Proof. By definition, for any $h ^ { \mathcal { S } } \in \mathcal { H } , h ^ { \mathcal { T } } \in \mathcal { H }$ , we have:

$$
\begin{aligned} { } & { { } \quad \left| \epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) - \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) \right| } \\ { } & { { } = \operatorname* { s u p } _ { h \in \mathcal { H } } \left| \mathbb { E } _ { X \sim \mathbb { P } _ { \mathcal { S } } } | h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) | - \mathbb { E } _ { X \sim \mathbb { P } _ { \mathcal { T } } } | h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) | \right| } \\ { } & { { } = \operatorname* { s u p } _ { h \in \mathcal { H } } \left| \mathbb { E } _ { X \sim \mathbb { P } _ { \mathcal { S } } } [ h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) ] - \mathbb { E } _ { X \sim \mathbb { P } _ { \mathcal { T } } } [ h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) ] \right| . } \\ \end{aligned}\tag{34}
$$

Since $\| \cdot \| _ { \infty } \leq 1$ for all $h \in \mathcal { H }$ , we have $0 \leq | h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) | \leq 1$ for all $X \in \mathbb { P } _ { \mathcal { S } } / \mathbb { P } _ { \mathcal { T } }$ . Define a hypothesis space $\begin{array} { r } { \hat { \mathcal { H } }   : =   \left\{ \mathrm { s g n } ( | h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) | - z ) \mid h ^ { \mathcal { S } } , h ^ { \mathcal { T } } \in \mathcal { H } , 0 \leq z \leq 1 \right\} } \end{array}$ . Then we use Fubini’s theorem to bound:

$$
\begin{aligned} { } & { { } \left| \mathbb { E } _ { X \sim \mathbb { P } _ { \mathcal { S } } } [ | h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) | ] - \mathbb { E } _ { X \sim \mathbb { P } _ { \mathcal { T } } } [ | h ^ { \mathcal { S } } ( X ) - h ^ { \mathcal { T } } ( X ) | ] \right| } \\ { = } & { { } \left| \int _ { 0 } ^ { 1 } ( \mathsf { P r } ^ { \mathcal { S } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) - \mathsf { P r } ^ { \mathcal { T } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) ) d z \right| } \\ { \leq } & { { } \int _ { 0 } ^ { 1 } \left| \mathsf { P r } ^ { \mathcal { S } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) - \mathsf { P r } ^ { \mathcal { T } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) \right| d z } \\ { = } & { { } \operatorname* { s u p } _ { z \in [ 0 , 1 ] } \left| \mathsf { P r } ^ { \mathcal { S } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) - \mathsf { P r } ^ { \mathcal { T } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) \right| . } \\ \end{aligned}\tag{35}
$$

Combining Eq. (34) and (35), and in view of the definition of H-divergence:

$$
\begin{aligned} { } & { { } \operatorname* { s u p } _ { h ^ { \mathcal { S } } , h ^ { \mathcal { T } } \in \mathcal { H } } \operatorname* { s u p } _ { z \in [ 0 , 1 ] } \left| \mathbf { P r } ^ { \mathcal { S } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) - \mathbf { P r } ^ { \mathcal { T } } ( | h ^ { \mathcal { S } } - h ^ { \mathcal { T } } | > z ) \right| } \\ { } & { { } = 2 \operatorname* { s u p } _ { \hat { h } \in \hat { \mathcal { H } } } \left| \mathbf { P r } ^ { \mathcal { S } } ( \hat { h } ( X ) = 1 ) - \mathbf { P r } ^ { \mathcal { T } } ( \hat { h } ( X ) = 1 ) \right| } \\ { } & { { } = 2 \operatorname* { s u p } _ { \hat { h } \in \hat { \mathcal { H } } } \left| \mathbf { P r } ^ { \mathcal { S } } ( \hat { h } ) - \mathbf { P r } ^ { \mathcal { T } } ( \hat { h } ) \right| } \\ { } & { { } = d _ { \hat { \mathcal { H } } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) \leq d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) . } \\ \end{aligned}\tag{36}
$$

**Theorem C.8** (Error Upper Bound with Crystallized Memories). Let $\widetilde { \mathbb { P } } _ { S }$ and $\tilde { \mathbb { P } } _ { T }$ denote the induced distributions over the feature space for $\mathbb { P } _ { S }$ and $\mathbb { P } _ { T }$ . The risk $\epsilon ^ { \mathcal { T } } ( \hat { h } )$ with crystallized memories (with mixed weight $w _ { 0 } + w _ { 1 } = 1 , w _ { 0 } \geq 0 , w _ { 1 } \geq 0$ , and $\hat { h } = w _ { 0 } \hat { h } ^ { \mathcal { S } } + w _ { 1 } \hat { h } ^ { \mathcal { T } } )$ is upper bounded by:

$$
\epsilon ^ { \mathcal { T } } ( \hat { h } ) \leq \epsilon ^ { \mathcal { T } } ( \hat { h } , h ^ { \mathcal { S } } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) .\tag{37}
$$

Proof. The proof of the above theorem is as follows:

$$
\begin{aligned} { \epsilon ^ { \mathcal { T } } ( \hat { h } ) } & { { } = \epsilon ^ { \mathcal { T } } ( \hat { h } , h ^ { \mathcal { T } } ) } \\ { } & { { } = \mathbb { E } _ { x \sim \mathbb { P } _ { \mathcal { T } } } [ | \hat { h } ( x ) - h ^ { \mathcal { T } } ( x ) | ] } \\ { } & { { } = \mathbb { E } _ { x \sim \mathbb { P } _ { \mathcal { T } } } [ | \hat { h } ( x ) - h ^ { \mathcal { S } } ( x ) + h ^ { \mathcal { S } } ( x ) - h ^ { \mathcal { T } } ( x ) | ] } \\ { } & { { } \leq \mathbb { E } _ { x \sim \mathbb { P } _ { \mathcal { T } } } [ | \hat { h } ( x ) - h ^ { \mathcal { S } } ( x ) | ] + \mathbb { E } _ { x \sim \mathbb { P } _ { \mathcal { T } } } [ | h ^ { \mathcal { S } } ( x ) - h ^ { \mathcal { T } } ( x ) | ] } \\ { } & { { } = \epsilon ^ { \mathcal { T } } ( \hat { h } , h ^ { \mathcal { S } } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) . } \\ \end{aligned}\tag{38}
$$

**Comparison of Error Upper Bounds.** From Lemma C.6, our bound is further bounded by:

$$
\begin{aligned} { \epsilon ^ { \mathcal { T } } ( \hat { h } ) } & { { } \leq \epsilon ^ { \mathcal { T } } ( \hat { h } , h ^ { \mathcal { S } } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \\ { } & { { } \leq \epsilon ^ { \mathcal { S } } ( \hat { h } , h ^ { \mathcal { S } } ) + d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \\ { } & { { } = \epsilon ^ { \mathcal { S } } ( \hat { h } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) + d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) . } \\ \end{aligned}\tag{39}
$$

We further introduce a density ratio $\frac { \operatorname* { P r } ^ { \mathcal { T } } ( x ) } { \operatorname* { P r } ^ { \mathcal { S } } ( x ) }$ to represent the divergence between the source and target domains. Concretely, assume that $\widetilde { \operatorname* { P r } } ^ { \mathcal { T } } ( x ) / \operatorname* { P r } ^ { \mathcal { S } } ( x ) \leq M$ for some finite constant M on the support of $\mathbb { P } _ { S }$ . This is a standard regularity condition in the domain-adaptation literature [52] and is automatically satisfied in our setting because $\mathbb { P } _ { T }$ is the empirical distribution over a finite target graph $G ^ { t }$ with $N _ { t } < \infty$ nodes, so the ratio is bounded by $\widetilde { N _ { t } \cdot \operatorname* { m a x } _ { x } { \operatorname* { P r } } ^ { \mathcal { S } } ( x ) ^ { - 1 } }$ on the support.

$$
\begin{aligned} { \epsilon ^ { \mathcal { T } } ( \hat { h } ) } & { { } = \int | \hat { h } ( x ) - h ^ { \mathcal { S } } ( x ) | \cdot \mathsf { P r } ^ { \mathcal { T } } ( x ) d x + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \\ { } & { { } = \int | \hat { h } ( x ) - h ^ { \mathcal { S } } ( x ) | \cdot \frac { \mathsf { P r } ^ { \mathcal { T } } ( x ) } { \mathsf { P r } ^ { \mathcal { S } } ( x ) } \cdot \mathsf { P r } ^ { \mathcal { S } } ( x ) d x + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \\ { } & { { } = \mathbb { E } _ { x \sim \mathbb { P } _ { \mathcal { S } } } \frac { \mathsf { P r } ^ { \mathcal { T } } ( x ) } { \mathsf { P r } ^ { \mathcal { S } } ( x ) } \cdot | \hat { h } ( x ) - h ^ { \mathcal { S } } ( x ) | + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \\ { } & { { } = \frac { \mathsf { P r } ^ { \mathcal { T } } ( x ) } { \mathsf { P r } ^ { \mathcal { S } } ( x ) } \epsilon ^ { \mathcal { S } } ( \hat { h } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \\ { } & { { } = \epsilon ^ { \mathcal { S } } ( \hat { h } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) , } \\ \end{aligned}\tag{40}
$$

where the density ratio $\frac { \operatorname* { P r } ^ { \mathcal { T } } ( x ) } { \operatorname* { P r } ^ { \mathcal { S } } ( x ) }$ is generally unobservable and is commonly treated as a constant. The structural difference between Theorem C.8 and Lemma C.6 is the absence of the explicit Hdivergence penalty $d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } )$ in the prototype-based bound. To verify that this structural difference indeed yields a tighter bound, we examine both possible orderings of $\epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } )$ and $\epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } )$ since Lemma C.6 takes the minimum of these two terms.

**Case 1:** If $\begin{array} { r } { \mathbf { \nabla } ^ { \mathcal { C } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) \leq \mathbf { \epsilon } ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \end{array}$ , then the direct adaptation bound from Lemma C.6 becomes:

$$
\begin{aligned} { \epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } ) \leq \epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) + \epsilon ^ { \mathcal { S } } ( \hat { h } ) + d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) . } \\ \end{aligned}\tag{41}
$$

Since $\begin{aligned} { \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) \leq \epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) + d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) } \\ \end{aligned}$ , we obtain:

$$
\begin{aligned} { \epsilon ^ { \mathcal { T } } ( \hat { h } ) } & { { } \leq \epsilon ^ { \mathcal { S } } ( \hat { h } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) } \\ { } & { { } \leq \epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) + \epsilon ^ { \mathcal { S } } ( \hat { h } ) + d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) = \epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } ) . } \\ \end{aligned}\tag{42}
$$

**Case 2:** If $\epsilon ^ { \mathcal { S } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) \geq \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } )$ , then min $\{ \cdot \} = \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } )$ , and:

$$
\begin{aligned} { \epsilon ^ { \mathcal { T } } ( \hat { h } ) \leq \epsilon ^ { \mathcal { S } } ( \hat { h } ) + \epsilon ^ { \mathcal { T } } ( h ^ { \mathcal { S } } , h ^ { \mathcal { T } } ) = \epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } ) - d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) \leq \epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } ) . } \\ \end{aligned}\tag{43}
$$

In both cases, the memory-based bound dominates $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ by exactly $d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) \geq 0$ . The fact that the same dominance margin holds under both orderings confirms that the improvement stems from the structural removal of $d \mathcal { H }$ in Theorem C.8, rather than from the choice of which term Lemma C.6 happens to minimize over. □

**Theorem C.9** (Continual Error Upper Bound with State-Evolving Memories). Let $\tilde { \mathbb { P } } _ { G ^ { t - 1 } }$ and $\tilde { \mathbb { P } } _ { G ^ { t } }$ denote the induced feature distributions of two consecutive target domains at steps $t { - } 1$ and t. The risk $\epsilon ^ { t } ( \hat { h } )$ with state-evolving memories (with mixed weight $w _ { t - 1 } + w _ { t } = 1 , w _ { t - 1 } , w _ { t } \geq 0$ , and $\hat { h } = w _ { t - 1 } \hat { h } ^ { t - 1 } + w _ { t } \hat { h } ^ { t } )$ is upper bounded by:

$$
\begin{aligned} { \epsilon ^ { t } ( \hat { h } ) \leq \epsilon ^ { t } ( \hat { h } , h ^ { t - 1 } ) + \epsilon ^ { t } ( h ^ { t - 1 } , h ^ { t } ) . } \\ \end{aligned}\tag{44}
$$

Proof. By substituting T with t and $\mathcal { S }$ with t − 1 in Theorem C.8, we obtain the following inequality, which holds throughout the continual adaptation process:

$$
\epsilon ^ { t } ( \hat { h } ) \leq \epsilon ^ { t } ( \hat { h } , h ^ { t - 1 } ) + \epsilon ^ { t } ( h ^ { t - 1 } , h ^ { t } ) .\tag{45}
$$

**Comparison of Error Upper Bounds.** Theorem C.9 can be regarded as a special case of Theorem C.8, where the t-th domain serves as the initial target domain for adaptation. Therefore, the same ordering of error upper bounds holds, and the bound remains tighter than that of $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ □

**Remark.** Lemma C.6 provides a generalization error bound for adaptation using samples from the target domain. Theorem C.8 gives the error bound when adapting a model from the source domain to the target domain with the help of crystallized memories. Theorem C.9 further refines this by providing the error bound when modeling inter-domain relations through state-evolving memories during continual adaptation. We arrive at the following conclusions:

• From Theorem C.8, the error bound $\epsilon ^ { \mathcal { T } } ( \hat { h } )$ using crystallized memories is **tighter** than the bound $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ for direct source-to-target adaptation, and the gap is at least $d _ { \mathcal { H } } ( \tilde { \mathbb { P } } _ { \mathcal { S } } , \tilde { \mathbb { P } } _ { \mathcal { T } } ) \geq 0$

• According to Theorem C.9, the error bound $\epsilon ^ { t } ( \hat { h } )$ using state-evolving memories is also **tighter** than $\epsilon _ { 0 } ^ { \mathcal { T } } ( \hat { h } )$ throughout continual adaptation.

## C.5 Proof of Proposition 3.7

**Proposition C.10** (Stability Bound of the Adaptation Loss). Consider the adaptation step from $\Theta _ { t - 1 }$ to $\Theta _ { t }$ . For each previously encountered domain indexed by $( t ) \in \{ 1 , \ldots , t - 1 \} , \mathcal { D } _ { \operatorname { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } )$ can be interpreted as the divergence between the predictive distributions induced by the model before and after adaptation on the same crystallized memory $\tilde { G } ^ { ( t ) }$ . Moreover, assume that: (i) the predictive distribution is given by a softmax with temperature $\tau > 0 ; ( \mathrm { i i } )$ all predicted class probabilities are lower-bounded by $\gamma > 0 ;$ and (iii) the encoder $h ( \cdot )$ and the classifier $g ( \cdot )$ are Lipschitz continuous with respect to the model parameters. Then the following upper bound holds:

$$
\mathcal { D } _ { \mathrm { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } ) \; \leq \; \frac { L _ { g } ^ { 2 } L _ { h } ^ { 2 } } { 4   \gamma   \tau ^ { 2 } }   \left\| \mathbf { \Theta } _ { t } - \mathbf { \Theta } _ { t - 1 } \right\| _ { 2 } ^ { 2 } ,\tag{46}
$$

where $L _ { h }$ and $L _ { g }$ are the parameter-space Lipschitz constants of $h ( \cdot )$ and $g ( \cdot )$ .

Proof. We derive the stability bound step by step.

**Step 1: Rewriting the KL divergence.** For each $( t ) \; \in \; \{ 1 , \ldots , t   -   1 \}$ , define the predictive distributions on the crystallized memory $\tilde { G } ^ { ( t ) }$ as

$$
p _ { t - 1 } ^ { ( t ) } ( \cdot ) = \operatorname { S o f t m a x } \Bigl ( g \Bigl ( h ( \tilde { G } ^ { ( t ) } ; \mathbf { \Theta } _ { t - 1 } ) \Bigr ) \mathbin { / } \tau \Bigr ) \: , \quad p _ { t } ^ { ( t ) } ( \cdot ) = \operatorname { S o f t m a x } \Bigl ( g \Bigl ( h ( \tilde { G } ^ { ( t ) } ; \mathbf { \Theta } _ { t } ) \Bigr ) \mathbin { / } \tau \Bigr ) \: .\tag{47}
$$

By definition, the KL divergence in Eq. (12) can be written as

$$
\mathcal { D } _ { \operatorname { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } ) = \mathcal { D } _ { \operatorname { K L } } \Big ( p _ { t - 1 } ^ { ( t ) } \left\| \right. p _ { t } ^ { ( t ) } \Big ) \thinspace .\tag{48}
$$

**Step 2: Upper bounding KL divergence by probability differences.** Using the inequality log $x \leq$ $x - 1$ and the assumption $p _ { t } ^ { ( t ) } ( y ) \geq \gamma$ for all classes y,

$$
\mathcal { D } _ { \operatorname { K L } } \Big ( p _ { t - 1 } ^ { ( t ) } \mathbin \Vert p _ { t } ^ { ( t ) } \Big ) = \sum _ { y } p _ { t - 1 } ^ { ( t ) } ( y ) \operatorname { l o g } \frac { p _ { t - 1 } ^ { ( t ) } ( y ) } { p _ { t } ^ { ( t ) } ( y ) }\tag{49}
$$

$$
\leq \sum _ { y } p _ { t - 1 } ^ { ( t ) } ( y ) \left( \frac { p _ { t - 1 } ^ { ( t ) } ( y ) } { p _ { t } ^ { ( t ) } ( y ) } - 1 \right) \leq \frac { 1 } { \gamma } \big \| p _ { t - 1 } ^ { ( t ) } - p _ { t } ^ { ( t ) } \big \| _ { 2 } ^ { 2 } .\tag{50}
$$

**Step 3: Lipschitz continuity of the softmax operator.** Let $\mathbf { s } _ { t - 1 } ^ { ( t ) } = g ( h ( \tilde { G } ^ { ( t ) } ; \mathbf { \Theta } _ { t - 1 } ) )$ and $\mathbf { s } _ { t } ^ { ( t ) } =$ $g ( h ( \tilde { G } ^ { ( t ) } ; \pmb { \Theta } _ { t } ) )$ denote the corresponding logits. The softmax operator with temperature τ is $1 / ( 2 \tau )$ Lipschitz, yielding

$$
\big \| p _ { t - 1 } ^ { ( t ) } - p _ { t } ^ { ( t ) } \big \| _ { 2 } \leq \frac { 1 } { 2 \tau } \big \| \mathbf { s } _ { t - 1 } ^ { ( t ) } - \mathbf { s } _ { t } ^ { ( t ) } \big \| _ { 2 } .\tag{51}
$$

**Step 4: Lipschitz chain with respect to model parameters.** By the parameter-space Lipschitz continuity of $g ( \cdot )$ and $h ( \cdot )$ ,

$$
\big \| \mathbf { s } _ { t - 1 } ^ { ( t ) } - \mathbf { s } _ { t } ^ { ( t ) } \big \| _ { 2 } \leq L _ { g } L _ { h } \left\| \mathbf { \Theta } _ { t - 1 } - \mathbf { \Theta } _ { t } \right\| _ { 2 } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel \mathrel { } \mathrel { } \mathrel { } \mathrel { } \mathrel \mathrel { } \mathrel { } \mathrel { } \mathrel \mathrel { } \mathrel { } \mathrel { } \\tag{52}
$$

**Step 5: Combining all bounds.** Substituting the above inequalities yields

$$
\mathcal { D } _ { \operatorname { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } ) \leq \frac { L _ { g } ^ { 2 } L _ { h } ^ { 2 } } { 4 \operatorname { \gamma } \tau ^ { 2 } } \left\| \mathbf { \Theta } _ { t } - \mathbf { \Theta } _ { t - 1 } \right\| _ { 2 } ^ { 2 } ,\tag{53}
$$

which completes the proof.

**Remark on the Lipschitz Assumption.** Assumption (iii) is parameter-space Lipschitz continuity, namely that the network output changes smoothly as the parameters Θ vary for a fixed input. This is fundamentally different from input-space Lipschitz continuity (which would require explicit spectral normalization). For any bounded-weight network, the parameter-space sensitivity satisfies $\textstyle \| \partial h / \partial \mathbf { \Theta } \|   \leq   \prod _ { \ell = 1 } ^ { L } \| \mathbf { W } ^ { \ell } \| _ { 2 }   \cdot   \| x \|$ , which is finite on compact inputs and is directly bounded by weight decay through $\| \mathbf { W } ^ { \ell } \| _ { 2 } \leq \| \mathbf { W } ^ { \ell } \| _ { F } \: [ 1 , 2 7 ]$ . Therefore, standard backbones such as GCN and GraphSAGE satisfy Assumption (iii) under the weight decay used in our experiments, without any additional spectral normalization. Importantly, the proposition does not require $L _ { h } L _ { g }$ to be tight: it only asserts that small parameter updates lead to small predictive shifts on stored memories, which is sufficient to justify the KL regularization in Eq. (12) as an anti-forgetting mechanism.

**Interpretation of the Two Loss Terms.** Proposition C.10 provides an explicit interpretation of the adaptation loss in Eq. (12) and clarifies how the two components in the overall objective serve complementary purposes during adaptation.

• **Adaptation to the current domain.** The entropy minimization term $H ( G ^ { t } )$ encourages confident predictions on the current test graph. By reducing predictive uncertainty on $G ^ { t }$ , this term drives the model to better align with the data distribution of the newly arriving domain. This component focuses exclusively on the current domain.

• **Stability on previously encountered domains.** The KL divergence term $\mathcal { D } _ { \operatorname { K L } } ( \hat { \tilde { G } } ^ { ( t ) } \| \tilde { G } ^ { ( t ) } )$ does not compare different domains. Instead, for each previously stored memory $\tilde { G } ^ { ( t ) }$ , it constrains the change in predictive distributions induced by updating the model from $\Theta _ { t - 1 } \mathrm { ~ t o ~ } \Theta _ { t }$ By Proposition C.10, this divergence admits an explicit quadratic upper bound with respect to the parameter update magnitude, implying that small updates lead to bounded changes in predictive behavior on past domains.

Table 6: The statistics of datasets with distribution shifts.

| Category | Datasets | #Nodes | #Edges | #Domains |
| --- | --- | --- | --- | --- |
| Regional | Twitch-explicit | 1,912 - 9,498 | 31,299 - 153,138 | 7 |
| Shifts | Facebook-100 | 769 - 41,554 | 33,312 - 2,724,458 | 12 |
| Temporal | Elliptic | 1,089 - 7,880 | 1,168 - 9,164 | 41 |
| Shifts | OGB-Arxiv | 4,427 - 39,711 | 1,225 - 38,735 | 11 |

• **Mitigating catastrophic forgetting through controlled transfer.** Together, the two terms balance adaptation and stability: entropy minimization promotes rapid adaptation to the current domain, while the KL regularization prevents excessive drift on previously encountered domains. The adaptation loss can thus be viewed as a mechanism that regulates cross-domain knowledge transfer during continual adaptation.

Overall, Proposition C.10 formalizes the intuition that test-time adaptation under non-stationary drift should not only fit the current domain but also preserve predictive consistency on past domains.

## D Additional Experiments

## D.1 Dataset Description

We evaluate EMC on four benchmark node classification datasets, encompassing two distinct types of distribution shifts: **regional shifts** and **temporal shifts**. This setting follows the continual adaptation protocol in GCAL [31], where each graph is treated as an individual domain. The statistical summary of all datasets is provided in Table 6.

**Regional Shifts.** Facebook-100 [35] contains 100 ego-centric Facebook friendship networks collected from U.S. universities in 2005. Each network represents a unique university and varies significantly in node count, density, and degree distribution. We select three university graphs (Amherst41, Caltech36, and Johns Hopkins55) for initial training, and perform continual adaptation on eleven other university graphs without labels, following the protocol in [44]. Twitch-Explicit [33] includes seven social graphs of Twitch users from different regions (DE, ENGB, ES, FR, PTBR, RU, TW). Each graph contains users as nodes and friendship relations as edges. The DE network is used for pretraining, and the remaining regional graphs are used for continual test-time adaptation, also without labels.

**Temporal Shifts.** OGB-Arxiv [16] is a citation network of Arxiv CS papers across 40 research areas. Nodes represent papers, and edges indicate citation links. We pretrain the model on papers published before 2011 and adapt it sequentially to papers published from 2011 onward, capturing the temporal evolution of scientific collaborations. Elliptic [30] consists of 49 graph snapshots of Bitcoin transaction networks. Nodes represent transactions, and edges denote payment flows. Approximately 20% of nodes are labeled as licit or illicit. To avoid extreme class imbalance, we use snapshots 7–9 for pretraining and adapt the model continually using the remaining graphs, reflecting the temporal dynamics of illicit activity detection.

Across all datasets, we follow a consistent strategy: pretrain a GNN on a small set of labeled graphs, then continually adapt to the remaining unlabeled graphs in a test-time online setting. To simplify notation in our tables and figures, we refer to Twitch-Explicit as **Twitch**, Facebook-100 as **Facebook**, and OGB-Arxiv as **Arxiv**.

## D.2 Baseline Details

We compare EMC against ten representative baseline methods. The “Base Model” refers to the GNN pre-trained on source domains and directly applied to target domains without any adaptation, serving as a lower-bound reference. These methods are grouped into two main categories: (1) one-step test-time adaptation methods and (2) continual test-time adaptation methods. To ensure fair comparison, all non-graph-specific methods are adapted to GNN-based architectures.

• **One-step test-time adaptation methods** perform adaptation using only the current domain without memory or explicit long-term modeling. DANN [9] is a classical domain adaptation approach that minimizes domain discrepancy via adversarial training using source and target data. Tent [36] minimizes the entropy of predictions on unlabeled target samples to adapt the model. BN Stats Adapt [20] updates network weights and batch normalization statistics based on the current test batch. EERM [44], designed specifically for graphs, maximizes environment risk variance to address domain shift and out-of-distribution challenges. GTRANS [17] refines both graph structures and node features using a contrastive surrogate loss to improve test-time performance.

![](images/page_32_image_0.jpg)

Figure 10: An example of the performance matrix. For the current t-th domain: TDG is computed as the mean of the green elements; TDA is the mean of the pink elements; AP is the average of the elements in the last row; AF is the average of the differences between each element in the last row (excluding the last one) and the corresponding element in the previous row.

• **Continual test-time adaptation methods** aim to maintain performance under sequential distribution shifts. CoTTA [38] combines weight-averaged predictions and stochastic neuron restoration to mitigate error accumulation and catastrophic forgetting. EATA [28] improves adaptation efficiency through entropy-based updates and a Fisher-based regularizer for stability. GCAL [31] enhances cross-domain adaptation by training an auxiliary VGAE to generate memory graphs, but its reliance on a separately trained generator limits scalability in long-term scenarios. STEM [25] introduces a controller-worker architecture to dynamically generate adapter parameters for a frozen base GNN.

## D.3 Experimental Setting

In this work, we are the first to investigate the generalizability and adaptability of graph models under non-stationary distribution shifts at test time, while also addressing the challenge of catastrophic forgetting.

We distinguish between two key concepts: **generalizability** and **adaptability**. Generalizability refers to the model’s inherent ability to perform well on previously seen domains, even while being adapted to new domains. This emphasizes the model’s capacity to retain knowledge throughout the continual adaptation process. In contrast, adaptability reflects how effectively a model can enhance its performance on a newly encountered domain through test-time optimization using unlabeled data. In other words, generalizability focuses on performance retention, while adaptability emphasizes performance gain under novel domain shifts. Figure 10 provides a visual comparison of these two metrics, with exact formulations introduced below.

For our experimental configuration, we use a 2-layer GCN as the backbone for three datasets, except for OGB-Arxiv where we adopt GraphSAGE [10]. For pretraining, we split the source graphs into 60% training, 20% validation, and 20% testing. The pretraining phase uses a learning rate of 1e-04 and a weight decay of 5e-04. During adaptation, the learning rate is set to 1e-03 with the same weight decay. Pretraining lasts for 100–200 epochs depending on the dataset, while adaptation uses 1–10 epochs per domain. All hyperparameter choices follow the protocol of GCAL [31]. The number of nodes in each crystallized memory $N _ { t } ^ { \prime }$ is set to 1% of the total number of nodes in the input graph. We analyze the sensitivity of hyperparameters α and $\beta$ in the main paper, with extended analyses on τ and the memory size factor λ in Section D.12. The convex-combination weights $w _ { t - 1 } , w _ { t }$ are fixed hyperparameters satisfying $w _ { t - 1 } + w _ { t } = 1$ and selected by grid search over $w _ { t } \in \{ 0 . 3 , 0 . 5 , 0 . 7 , 0 . 9 \}$ All results are averaged over five independent runs, with standard deviations reported.

To measure continual adaptation performance, we construct a performance matrix $M   \in   \mathbb { R } ^ { T \times T }$ where $M _ { i , j } \; ( \mathrm { f o r } \; i \geq j )$ represents the model’s performance on domain $j$ after training on domain i. Following [17, 44], we use ROC-AUC for Twitch-Explicit, Accuracy for Facebook-100 and OGB-Arxiv, and F1 Score for Elliptic. We report the following metrics derived from M:

Table 7: Performance comparison (%, mean ± standard deviation for five runs) across node-level (Twitch-explicit, OGB-Arxiv) and graph-level (Mutagenicity, FRANKENSTEIN) datasets under continual distribution shifts. “Avg.” is computed uniformly as the mean of TDG and TDA. “↑” indicates higher is better and “↓” indicates lower is better. The best results are highlighted in bold and the runner-ups are underlined.

<table><tr><td rowspan="2">Dataset</td><td rowspan="2">Methods</td><td colspan="6">Backbone: GCN</td><td colspan="6">Backbone: SAGE</td></tr><tr><td>AP (↑)</td><td>AF (↑)</td><td>TDG (↑)</td><td>TDA (↑)</td><td>Avg. (↑)</td><td>GPU (↓)</td><td>AP (↑)</td><td>AF (↑)</td><td>TDG (↑)</td><td>TDA (↑)</td><td>Avg. (↑)</td><td>GPU (↓)</td></tr><tr><td colspan="10">Node-level Adaptation</td><td></td><td></td><td></td><td></td></tr><tr><td>Twitch-explicit</td><td>GCAL</td><td>55.65±0.09</td><td>0.42±0.13</td><td>54.78±0.60</td><td>53.20±0.62</td><td>53.99</td><td>11159.80</td><td>58.20±0.35</td><td>0.79±0.13</td><td>59.65±0.39 63.56±0.01</td><td>57.02±0.49</td><td>58.34</td><td>8580.63</td></tr><tr><td></td><td>STEM</td><td>56.66±0.05</td><td>-0.07±0.17</td><td>57.35±0.07</td><td>55.87±0.15</td><td>56.61</td><td>7393.27</td><td>59.49±0.06</td><td>-0.45±0.02</td><td></td><td>56.33±0.05 60.36±0.16</td><td>59.95 61.19</td><td>7961.84 2833.18</td></tr><tr><td></td><td>EMC</td><td>55.95±0.15</td><td>0.47±0.08</td><td>55.56±0.13</td><td>55.83±0.14</td><td>55.70</td><td>854.97</td><td>61.62±0.12</td><td>0.86±0.04</td><td>62.02±0.13</td><td></td><td></td><td></td></tr><tr><td>OGB-Arxiv</td><td>GCAL</td><td>14.15±6.94</td><td>-1.80±2.06</td><td>17.90±8.58</td><td>13.77±5.57</td><td>15.83</td><td>22342.47</td><td>45.22±0.17</td><td>0.76±0.05</td><td>42.40±7.74</td><td>41.80±6.59</td><td>42.10</td><td>22365.84</td></tr><tr><td></td><td>STEM</td><td>10.25±0.01</td><td>-2.79±0.01</td><td>12.75±0.01</td><td>10.56±0.01</td><td>11.66</td><td>7010.74</td><td>31.71±0.14</td><td>-4.40±0.19</td><td>34.19±0.25</td><td>32.77±0.18</td><td>33.48</td><td>7012.99</td></tr><tr><td></td><td>EMC</td><td>19.32±1.57</td><td>3.38±1.99</td><td>19.39±1.47</td><td>20.39±1.71</td><td>19.89</td><td>299.18</td><td>46.07±1.70</td><td>0.99±0.66</td><td>47.11±1.80</td><td>43.52±1.25</td><td>45.31</td><td>391.02</td></tr><tr><td colspan="10">Graph-level Adaptation</td><td colspan="7"></td></tr><tr><td>Mutagenicity</td><td>GCAL STEM</td><td>67.96±0.10</td><td>-1.55±0.14</td><td>67.59±0.06</td><td>69.13±0.04</td><td>68.36</td><td>3805.50</td><td>65.49±0.78</td><td>-0.70±0.54 -3.92±0.77</td><td>64.22±0.63</td><td>66.19±0.33</td><td>65.20</td><td>1221.09</td></tr><tr><td></td><td></td><td>64.48±0.26</td><td>-1.60±0.22</td><td>66.73±0.11</td><td>64.72±0.13</td><td>65.72</td><td>10361.79</td><td>67.58±0.71 67.15±0.25</td><td>-0.66±0.07</td><td>70.42±0.50 66.34±0.07</td><td>70.33±0.15</td><td>70.38</td><td>10357.06 111.61</td></tr><tr><td></td><td>EMC</td><td>68.40±1.66</td><td>-0.85±0.61</td><td>69.94±0.81</td><td>69.71±1.22</td><td>69.82</td><td>85.14</td><td></td><td></td><td></td><td>66.68±0.21</td><td>66.51</td><td></td></tr><tr><td></td><td>GCAL</td><td>59.26±0.66</td><td>-0.22±0.21</td><td>59.53±0.33</td><td>59.32±0.52</td><td>59.42</td><td>4950.38</td><td>58.34±0.70</td><td>0.40±0.64</td><td>56.87±0.46</td><td>57.44±0.17</td><td>57.16</td><td>2085.58</td></tr><tr><td>FRANKENSTEIN</td><td>STEM</td><td>61.61±0.41</td><td>1.41±0.25</td><td>60.61±0.38</td><td>59.81±0.21</td><td>60.21</td><td>8322.35</td><td>54.36±0.33</td><td>-0.96±0.86</td><td>53.91±0.67</td><td>54.15±0.59</td><td>54.03</td><td>10461.86</td></tr><tr><td></td><td>EMC</td><td>61.86±0.67</td><td>-0.45±0.15</td><td>61.25±0.15</td><td>61.11±0.75</td><td>61.18</td><td>201.65</td><td>56.42±0.10</td><td>-0.43±0.08</td><td>53.80±0.13</td><td>55.38±0.05</td><td>54.59</td><td>222.39</td></tr></table>

• **Average Performance (AP)**: $\begin{array} { r } { \underset { i = 1 , \dots , r } { \mathrm { A P } } = \frac { 1 } { T } \sum _ { i = 1 } ^ { T } M _ { T , i } } \end{array}$ , reflecting the model’s overall adaptation ability after completing all domain shifts.

• **Average Forgetting (AF)**: $\begin{array} { r } { \mathrm { A F }   =   \frac { 1 } { T - 1 } \sum _ { i = 1 } ^ { T - 1 } ( M _ { T , i }   -   M _ { i , i } ) } \end{array}$ , quantifying the degradation in performance on past domains.

• **Target Domain Generalization (TDG)** [21]: $\begin{array} { r } { \mathrm { T D G }   =   \frac { 1 } { T - 1 } \sum _ { i = 2 } ^ { T } M _ { i - 1 , i } , } \end{array}$ measuring model generalization to unseen domains before adaptation.

• **Target Domain Adaptation (TDA)** [21]: $\begin{array} { r } { \mathrm { T D A } = \frac { 1 } { T } \sum _ { i = 1 } ^ { T } M _ { i , i } } \end{array}$ , measuring performance on each domain after adaptation.

## D.4 Configurations

We conduct the experiments with:

• Operating System: Ubuntu 20.04 LTS.

• CPU: Intel(R) Xeon(R) Gold 6240 CPU @ 2.60GHz, 256GB RAM.

• GPU: Tesla V100 PCIe 32GB GPU.

• Software: Python 3.7, Pytorch 1.8, CUDA 11.0, and Pytorch-Geometric 2.0.1.

## D.5 Performance Comparison under the GCAL Setting

We provide the complete comparison summarized in Section 4.2 between EMC and the 10 representative baselines under the GCAL setting in Table 2. We use GCN as the backbone on Twitch-explicit, Facebook-100, and Elliptic, and GraphSAGE on OGB-Arxiv. The baselines span both one-step testtime adaptation (DANN, Norm, TENT, EERM, GTrans, LEBED) and continual test-time adaptation (CoTTA, EATA, GCAL, STEM). For STEM, we report results reproduced from the official codebase, which only supports Twitch-explicit and OGB-Arxiv, and the remaining two datasets are therefore marked as Not Applicable.

Results show that EMC achieves the best AP on three of the four datasets (Facebook-100, Elliptic, OGB-Arxiv) and the best AF on all four. On Twitch-explicit, STEM attains a slightly higher AP but exhibits a negative AF, indicating that its gain on the latest domain comes at the cost of forgetting earlier ones. By contrast, EMC consistently maintains a positive AF across all datasets, confirming that the closed-form memory crystallization and state-evolving design jointly support adaptability without sacrificing knowledge retention.

## D.6 Extended Performance Comparison across Node- and Graph-level Tasks

To further situate EMC against the very recent state-of-the-art STEM [25], we extend the comparison to four datasets covering both node-level adaptation (Twitch-explicit, OGB-Arxiv) and graph-level adaptation (Mutagenicity, FRANKENSTEIN), evaluated under two backbones (GCN and Graph-SAGE). We compare EMC against the recent strong baselines GCAL [31] and STEM [25]. Results are reported in Table 7, where “Avg. ” denotes the mean of TDG and TDA and serves as a balanced summary of pre- and post-adaptation behavior.

**Effectiveness across node-level and graph-level tasks.** EMC attains the best Avg. on five out of eight (dataset, backbone) combinations and the runner-up on the remaining three, demonstrating consistent effectiveness beyond the node-level setting that the prior literature on graph continual test-time adaptation has primarily focused on. The pattern of best results also covers both task granularities: EMC leads on three of four node-level entries and on two of four graph-level entries, indicating that the closed-form memory crystallization transfers naturally from node-level to graph-level adaptation without any task-specific modification. We further note that EMC consistently achieves the best AF in most settings, confirming that the state-evolving design effectively mitigates forgetting under continual drift, whereas STEM’s stronger adaptation on certain domains is often accompanied by a negative AF (e.g., -3.92 on Mutagenicity-GraphSAGE, -4.40 on Arxiv-GraphSAGE), reflecting a less favorable retention–adaptation trade-off.

**Substantial Efficiency Advantage.** The most pronounced gap appears in GPU memory consumption, where the closed-form construction in EMC removes the need for any auxiliary trainable component at test time. On node-level tasks, EMC is roughly an order of magnitude more memory-efficient than STEM and over an order of magnitude lighter than GCAL. The advantage widens on graph-level tasks, where EMC operates within a few hundred MiB while STEM exceeds ten thousand MiB on both Mutagenicity and FRANKENSTEIN, a difference of two orders of magnitude. Such a gap is structural rather than incidental: STEM and GCAL both rely on auxiliary modules whose memory cost grows with graph size, whereas the closed-form memory in EMC is solved analytically over a fraction of the input nodes (▷ Section 3.1), yielding a footprint that stays compact regardless of the underlying task granularity. These results confirm that EMC delivers competitive or superior effectiveness while remaining the most memory-efficient option among recent continual test-time adaptation methods, making it well-suited for prolonged adaptation under non-stationary shifts.

## D.7 Additional Performance Matrices

We extend the performance-matrix visualization in Figure 4 of the main paper to the Twitch-Explicit and Elliptic datasets in Figure 11. Across both datasets, EMC maintains consistently strong performance across the diagonal and lower-triangular entries, indicating that the model not only adapts to each newly arriving domain but also retains its competence on previously encountered ones. In contrast, GCAL exhibits visibly degraded performance on earlier domains as adaptation proceeds, particularly on Elliptic, where the temporal drift can be abrupt.

We further note an observation on Facebook-100 in Figure 4: the performance of EMC on the 6th target domain is slightly lower than on neighboring domains. We attribute this to a larger covariate shift between this domain and the rest of the sequence, which makes single-pass adaptation under the test-time setting more challenging. Importantly, this localized dip does not propagate: the performance on subsequent domains recovers, and the overall AP and AF on Facebook-100 in Table 1 remain ahead of all baselines, confirming that EMC is robust to occasional outlier domains under continual drift.

![](images/page_34_chart_6.jpg)

![](images/page_34_chart_7.jpg)

(a) GCAL on Twitch-explicit(b) EMC on Twitch-explicit

![](images/page_34_chart_9.jpg)

(c) GCAL on Elliptic

![](images/page_34_chart_11.jpg)

(d) EMC on Elliptic

Figure 11: Performance matrices of EMC and GCAL on different datasets.

Table 8: Robustness to non-monotonic domain orderings on Twitch-Explicit.

| Domain Order Method | AP | AF | TDG | TDA | Time (s) | GPU (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| GCAL | 55.65 | 0.42 | 54.78 | 53.20 | 217.51 | 11159.8 |
| ENGB, ES, FR, PTBR, RU, TW |  |  |  |  |  |  |
| EMC | 55.95 | 0.47 | 55.56 | 55.83 | 74.64 | 854.97 |
| GCAL | 53.58 | 0.18 | 52.67 | 53.32 | 217.11 | 12225.69 |
| RU, FR, ES, ENGB, TW, PTBR |  |  |  |  |  |  |
| EMC | 57.04 | 0.36 | 55.69 | 57.46 | 75.92 | 832.58 |
| GCAL | 53.37 | 0.12 | 52.47 | 53.93 | 216.35 | 10304.73 |
| FR, PTBR, TW, ENGB, RU, ES |  |  |  |  |  |  |
| EMC | 57.12 | 0.46 | 55.68 | 58.20 | 73.75 | 648.62 |
| GCAL | 53.42 | 0.02 | 52.63 | 54.10 | 217.56 | 10677.54 |
| FR, PTBR, ES, RU, TW, ENGB |  |  |  |  |  |  |
| EMC | 56.97 | 0.30 | 55.67 | 58.32 | 77.85 | 830.88 |

Table 9: Robustness to cyclic domain shifts on Twitch-Explicit. Domains repeat to test stability under non-monotonic drift patterns.

| Domain Sequence ENGB, ES, FR, ENGB, ES, FR PTBR, RU, TW, PTBR, RU, TW | Method GCAL EMC GCAL EMC | AP53.7854.0052.8453.02 | AF-0.210.06-0.06-0.17 | TDG53.2753.3952.0352.67 | TDA54.6254.9454.0453.96 | Time (s)209.0956.67223.5495.79 | GPU (MiB)10116.01605.8014332.55828.53 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RU, FR, ES, RU, FR, ES ENGB, TW, PTBR, ENGB, TW, PTBR | GCAL EMC GCAL EMC | 52.1152.2254.8054.61 | 0.00-0.060.020.20 | 51.2551.3954.2453.84 | 52.5652.8054.5455.09 | 218.6377.21214.8082.64 | 12559.53774.4310802.73768.01 |
| ENGB, ES, FR, PTBR, RU, TW, | GCAL | 52.87 | -0.35 | 52.71 | 53.27 | 444.15 | 20293.89 |
| ENGB, ES, FR, PTBR, RU, TW | EMC | 53.16 | 0.05 | 52.84 | 53.54 | 152.72 | 785.17 |

## D.8 Robustness to Different Domain-Shift Patterns

The state evolving field is a first-order linear interpolation, which prompts a natural question: does EMC remain effective when distribution shifts arrive in a non-monotonic or cyclic pattern? We note that Theorem 3.6 holds for any convex combination satisfying $w _ { t - 1 } + w _ { t } = 1$ , so the theoretical tightness does not depend on a stronger linearity assumption. Empirically, the memory at each step is reconstructed from the current domain rather than carried forward, the state evolving field interpolates only encoded representations of adjacent domains, and entropy minimization keeps the model calibrated regardless of the order of arrival.

We further verify this with two stress tests on Twitch-Explicit with GCN backbone: (i) varying the order of the six target domains to break monotonicity, and (ii) cyclic shifts where target domains repeat. Tables 8 and 9 show that EMC outperforms GCAL across all orderings and cyclic patterns, with much lower runtime and GPU memory.

## D.9 Memory Construction Alternatives

To further verify that EMC’s efficiency advantage stems from both eliminating auxiliary generative training and producing informative memories, we compare against two simpler training-free memory schemes that replace GCAL’s VGAE: Random subgraph sampling and Feature averaging. As shown in Table 10, both alternatives achieve comparable cost to EMC but suffer substantial performance drops, with feature averaging falling below the base model. This confirms that the closed-form crystallization in EMC produces memories that are not only cheap but also semantically faithful.

## D.10 Additional Visualizations of Crystallized Memories

We complement the t-SNE projection in Figure 5 of the main paper with structural visualizations of the original graphs and their crystallized memories on the continuous-domain Twitch graphs, rendered with the NetworkX library from Figure 12 to Figure 22. To keep individual figures legible, the original graph is rendered after a fixed-rate node sampling, while the crystallized memory is rendered in full. Across the visualized domains, the structural layout of each crystallized memory closely traces that of its original graph, while the t-SNE projection in the main paper shows that the two also remain aligned in the embedding space. Together, the two views support the design intuition that memory crystallization captures the semantically informative content of each domain in a compact, training-free manner.

Table 10: Comparison with alternative training-free memory construction schemes on Twitch-Explicit with GCN backbone.

| Method | AP (↑) | AF (↑) | TDG (↑) | Time (↓) | GPU (↓) |
| --- | --- | --- | --- | --- | --- |
| Base Model | 53.88 | NA | NA | NA | NA |
| GCAL with VGAE | 55.65 | 0.42 | 54.78 | 217.51 | 11159.8 |
| Random subgraph sampling | 51.26 | -1.45 | 51.32 | 67.81 | 800.96 |
| Feature averaging | 52.91 | -0.85 | 52.19 | 65.56 | 783.13 |
| EMC | 55.95 | 0.47 | 55.56 | 74.64 | 854.97 |

![](images/page_36_image_2.jpg)

Figure 12: Structural visualization of the original graph and its crystallized memory on continuousdomain Twitch graphs with GCN backbone.

## D.11 Additional Scaling Efficiency Analysis

To evaluate the efficiency of EMC, we construct datasets by generating Erdos–Rényi graphs with ˝ varying node and domain scales, based on the size characteristics of existing datasets. In Figures 6 and 7 of the main paper, we report the runtime and peak GPU memory usage under increasing node and domain scales, where a red cross indicates an Out-Of-Memory (OOM) failure. We provide detailed experimental settings below.

**Node Scaling Analysis.** For the node scaling analysis, we fix the number of target domains to 10 and gradually increase the number of nodes per graph from 1k to 40k. The node feature dimension is set to 1288, consistent with OGB-Arxiv. The numerical results are reported in Table 11. This experiment analyzes how the efficiency of EMC changes as each test sample increases in size. Specifically, when the number of nodes exceeds 40k, GCAL fails due to OOM, while EMC remains within GPU memory limits even at the largest tested scale.

**Domain Scaling Analysis.** For the domain scaling analysis, we set the initial number of target domains to 10, with each graph containing 10k nodes and 128-dimensional node features (again aligned with OGB-Arxiv). We then gradually increase the number of target domains by a scaling factor. Detailed results are shown in Table 12. Compared to GCAL, which runs out of memory when the number of target domains reaches 50 or more, EMC maintains stable runtime and GPU usage across all scales.

We also benchmark the memory crystallization step alone on a single graph up to **200k nodes** in Appendix B.2, confirming that the closed-form inversion remains under one second even at this scale and is therefore not the bottleneck of the pipeline.

**Storage Cost of Crystallized Memories.** We additionally report the storage cost of the crystallized memories as the stream length increases in Table 13. Although the storage cost of crystallized memories grows with the number of domains, it remains small in absolute size. EMC maintains a low GPU memory footprint as the stream grows, requiring only 145.59 MB with 80 domains, while the crystallized memories occupy 39.07 MB. In comparison, GCAL exhibits substantially higher memory growth and runs out of GPU memory when the number of domains reaches 50.

![](images/page_37_chart_0.jpg)

Figure 13: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part I).

![](images/page_37_chart_2.jpg)

Figure 14: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part II).

**Discussion on Memory Budgeting.** A natural strategy is to cap the buffer at K memories and manage it as in agent-memory mechanisms, for example keeping the most recent ones in a first-in-first-out manner, retaining those most representative by similarity, or maintaining a weighted moving average of past memories. Because crystallization is a closed-form operation on node features, the oldest memories can also be merged and re-crystallized into a single memory at negligible cost, yielding constant storage, which is not available to generative replay without retraining the generator.

## D.12 Additional Results of Parameter Study

We provide additional results on hyperparameter sensitivity in Figure 23 and Figure 24 to further support our analysis.

**Sensitivity Analysis of** τ . We investigate the impact of τ , the hyperparameter for graph sparsification, by varying it from 0.5 to 1.0. As shown in Figure 25, EMC exhibits robustness to a wide range of τ values, while proper tuning is still beneficial for optimal performance.

**Analysis of Memory Size.** To study the influence of the memory size on model performance, we define the relationship between the number of memory nodes $N _ { t } ^ { \prime }$ and the number of original sample nodes $N _ { t }$ via a scaling factor λ, such that $N _ { t } = \lambda ^ { - 1 } \bar { N _ { t } ^ { \prime } }$ . In the main paper, we set $\lambda = 0 . 0 1$ . We further analyze the sensitivity of λ in Table 14. The size of the memory has a minor effect on adaptation performance: the model maintains both generalizability and adaptability regardless of the scaling factor between $N _ { t } ^ { \prime }$ and $N _ { t } ,$ demonstrating the robustness of EMC. Moreover, different values of λ incur only negligible variation in runtime and GPU memory cost, indicating that constructing crystallized memories introduces minimal and stable computational overhead during adaptation.

![](images/page_38_chart_0.jpg)

Figure 15: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part III).

![](images/page_38_image_2.jpg)

Figure 16: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part IV).

## E Broader Impacts

Distribution shifts arise pervasively in real-world graph applications, including social networks, recommendation systems, citation analysis, and financial transaction monitoring, where the underlying data evolves continually over time. By enabling graph models to adapt under such non-stationary shifts in a training-free and memory-efficient manner, EMC contributes to deploying reliable graph learning systems at lower computational and energy cost, which we view as a positive societal outcome. We do not foresee specific negative societal impacts beyond those general to applied machine learning.

**Future Directions.** A broader direction suggested by our results is to distinguish task-relevant structural evolution from redundant variations under continual distribution shifts. EMC already follows this principle implicitly by crystallizing each incoming domain into a compact memory that preserves predictive information while suppressing redundant domain-specific content. Recent studies on graph OOD detection [15, 14, 13, 12] and anomaly detection [2, 3, 51] provide complementary evidence that explicitly separating essential graph structure from redundancy can improve robustness under distribution shifts. Structural-entropy-based [15, 41, 40] and redundancy-aware approaches [14] aim to preserve informative structural patterns while filtering irrelevant topology, whereas test-time calibration methods [13, 12] dynamically summarize evolving distributional factors through adaptive dictionaries. These perspectives suggest a unified future direction for continual graph adaptation: first extract the task-relevant structural information of each incoming domain, then measure distribution drift within this essential representation, and finally use the estimated drift to control memory construction and adaptation strength. Such a design could allow graph models to respond more strongly to meaningful structural changes while remaining stable against redundant or transient fluctuations. Extending this framework to open-world streams with emerging semantic classes could further connect continual domain adaptation with novel class discovery [11].

![](images/page_39_chart_0.jpg)

Figure 17: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part V).

![](images/page_39_chart_2.jpg)

Figure 18: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part VI).

**Limitations.** Despite its practical advantages, EMC has two main limitations:

• **Fixed hyperparameter configuration.** Our current experiments use a single fixed hyperparameter configuration for each dataset. The hyperparameters are not dynamically adjusted for each incoming domain, which may limit adaptation when the characteristics of distribution shifts vary substantially over time.

• **Lack of explicit drift measurement.** EMC adapts sequentially under non-stationary distribution shifts, but does not explicitly estimate the magnitude of domain drift to determine the appropriate adaptation strength. Incorporating explicit drift estimation and drift-aware adaptation is a promising direction for future work.

![](images/page_40_chart_0.jpg)

Elliptic-39 Original Graph

![](images/page_40_chart_2.jpg)

Elliptic-39 Crystallized Memory

![](images/page_40_chart_4.jpg)

![](images/page_40_chart_5.jpg)

Elliptic-42 Original Graph

![](images/page_40_chart_7.jpg)

Elliptic-43 Original Graph

![](images/page_40_chart_9.jpg)

![](images/page_40_chart_10.jpg)

![](images/page_40_chart_11.jpg)

![](images/page_40_chart_12.jpg)

Elliptic-42 Crystallized Memory

![](images/page_40_chart_14.jpg)

Elliptic-43 Crystallized Memory

![](images/page_40_chart_16.jpg)

Figure 19: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part VII).

Elliptic-44 Original Graph

![](images/page_40_chart_19.jpg)

Elliptic-45 Original Graph

![](images/page_40_chart_21.jpg)

Elliptic-46 Original Graph

Elliptic-47 Original Graph

![](images/page_40_chart_24.jpg)

Elliptic-44 Crystallized Memory

![](images/page_40_chart_26.jpg)

Elliptic-48 Original Graph

![](images/page_40_chart_28.jpg)

![](images/page_40_chart_29.jpg)

![](images/page_40_chart_30.jpg)

![](images/page_40_chart_31.jpg)

Elliptic-47 Crystallized Memory

![](images/page_40_chart_33.jpg)

Elliptic-48 Crystallized Memory

![](images/page_40_chart_35.jpg)

Figure 20: Structural visualization of the original graph and its crystallized memory on continuousdomain Elliptic graphs with GCN backbone (Part VIII).

Arxiv-[2011, 2011] Original Graph

![](images/page_40_chart_38.jpg)

Arxiv-[2011, 2011] Crystallized Memory

![](images/page_40_chart_40.jpg)

Arxiv-[2012, 2012] Crystallized Memory

![](images/page_40_chart_42.jpg)

Arxiv-[2014, 2014] Original Graph

![](images/page_40_chart_44.jpg)

![](images/page_40_chart_45.jpg)

Arxiv-[2015, 2015] Original Graph

![](images/page_40_chart_47.jpg)

![](images/page_40_chart_48.jpg)

Figure 21: Structural visualization of the original graph and its crystallized memory on continuousdomain OGB-Arxiv graphs with GCN backbone (Part I).

Table 11: Node scaling efficiency evaluation with runtime (s) and GPU memory usage (MiB).

| Methods Metric / #Node | 1000 | 2000 | 5000 | 10000 | 15000 | 20000 | 25000 | 30000 | 40000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Runtime (s) | 25.41 | 33 | 97.77 | 391.87 | 918.07 | 1694.24 | OOM | OOM | OOM |
| GCAL |  |  |  |  |  |  |  |  |  |
| GPU Memory (MiB) | 91.11 | 304.42 | 1754.81 | 6892.91 | 15472.69 | 27462.27 | OOM | OOM | OOM |
| Runtime (s) | 1.75 | 2.72 | 25.89 | 210.52 | 407.95 | 593.20 | 792.00 | 1207.47 | 2213.20 |
| EMC |  |  |  |  |  |  |  |  |  |
| GPU Memory (MiB) | 20.72 | 25.06 | 42.2 | 81.02 | 131.6 | 200.07 | 278.16 | 366.92 | 597.48 |

Figure 23: The sensitivity of hyperparameter α.Figure 24: The sensitivity of hyperparameter β.

![](images/page_41_chart_1.jpg)

Figure 22: Structural visualization of the original graph and its crystallized memory on continuousdomain OGB-Arxiv graphs with GCN backbone (Part II).

Table 12: Domain scaling efficiency evaluation with runtime (s) and GPU memory usage (MiB).

| Methods Metric / #Domain | 1× | 2× | 3× | 4× | 5× | 6× | 7× | 8× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Runtime (s) | 430.04 | 1056.97 | 1713.34 | 2460.46 | OOM | OOM | OOM | OOM |
| GCAL |  |  |  |  |  |  |  |  |
| GPU Memory (MiB) | 6892.91 | 14239.83 | 21586.75 | 28933.67 | OOM | OOM | OOM | OOM |
| Runtime (s) | 215.35 | 431.27 | 646.81 | 863.62 | 1079.35 | 1296.11 | 1513.47 | 1730.93 |
| EMC |  |  |  |  |  |  |  |  |
| GPU Memory (MiB) | 81.02 | 85.92 | 90.80 | 95.71 | 104.52 | 118.21 | 131.90 | 145.59 |

Table 13: Scaling efficiency of GPU memory consumption and crystallized memory storage.

| #Domain | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GCAL GPU (MiB) | 6892.91 | 14239.83 | 21586.75 | 28933.67 | OOM | OOM | OOM | OOM |
| EMC GPU (MiB) | 81.02 | 85.92 | 90.80 | 95.71 | 104.52 | 118.21 | 131.90 | 145.59 |
| Crystallized Memory (MiB) | 4.88 | 9.76 | 14.65 | 19.53 | 24.41 | 29.30 | 34.18 | 39.07 |

![](images/page_41_chart_7.jpg)

![](images/page_41_chart_8.jpg)

![](images/page_41_chart_9.jpg)

![](images/page_41_chart_10.jpg)

![](images/page_41_chart_11.jpg)

![](images/page_41_chart_12.jpg)

![](images/page_41_chart_13.jpg)

Figure 25: The sensitivity of hyperparameter τ .

![](images/page_41_chart_15.jpg)

Table 14: Performance comparison of EMC under different values of λ across multiple metrics, with corresponding runtime (s) and GPU memory usage (MiB). ‘↑’ indicates higher is better, and ‘↓’ indicates lower is better.

<table><tr><td>Dataset</td><td>λ</td><td>AP (↑)</td><td>TDG (↑)</td><td>TDA (↑)</td><td>Time (↓)</td><td>GPU (↓)</td></tr><tr><td rowspan="6">Twitch</td><td>0.01</td><td>55.95±0.15</td><td>55.56±0.13</td><td>55.83±0.14</td><td>74.64</td><td>854.97</td></tr><tr><td>0.05</td><td>54.57±0.15</td><td>55.46±0.15</td><td>53.90±0.12</td><td>74.92</td><td>854.98</td></tr><tr><td>0.1</td><td>54.57±0.15</td><td>55.46±0.15</td><td>53.89±0.13</td><td>74.90</td><td>854.97</td></tr><tr><td>0.2</td><td>54.57±0.16</td><td>55.46±0.15</td><td>53.90±0.12</td><td>74.84</td><td>854.97</td></tr><tr><td>0.3</td><td>54.56±0.16</td><td>55.46±0.15</td><td>53.88±0.12</td><td>75.09</td><td>854.11</td></tr><tr><td>0.5</td><td>54.59±0.16</td><td>55.47±0.15</td><td>53.88±0.12</td><td>74.67</td><td>854.97</td></tr><tr><td rowspan="6">Facebook</td><td>0.01</td><td>53.10±0.00</td><td>53.49±0.27</td><td>52.30±0.04</td><td>18.84</td><td>3006.08</td></tr><tr><td>0.05</td><td>53.10±0.00</td><td>53.45±0.35</td><td>52.29±0.02</td><td>18.84</td><td>3006.08</td></tr><tr><td>0.1</td><td>53.10±0.00</td><td>53.45±0.35</td><td>52.30±0.03</td><td>18.92</td><td>3006.08</td></tr><tr><td>0.2</td><td>53.10±0.00</td><td>53.46±0.33</td><td>52.30±0.04</td><td>18.92</td><td>3006.08</td></tr><tr><td>0.3</td><td>53.10±0.00</td><td>53.36±0.53</td><td>52.30±0.03</td><td>18.98</td><td>3006.08</td></tr><tr><td>0.5</td><td>53.10±0.00</td><td>53.50±0.24</td><td>52.30±0.04</td><td>18.93</td><td>3006.08</td></tr></table>

<table><tr><td>Dataset</td><td>λ</td><td>AP (↑)</td><td>TDG (↑)</td><td>TDA (↑)</td><td>Time (↓)</td><td>GPU (↓)</td></tr><tr><td rowspan="6">Elliptic</td><td>0.01</td><td>56.76±0.46</td><td>58.73±0.40</td><td>55.92±0.31</td><td>22.76</td><td>189.36</td></tr><tr><td>0.05</td><td>56.18±0.25</td><td>58.44±0.24</td><td>55.96±0.28</td><td>23.38</td><td>189.36</td></tr><tr><td>0.1</td><td>56.20±0.24</td><td>58.48±0.19</td><td>55.96±0.27</td><td>23.52</td><td>189.36</td></tr><tr><td>0.2</td><td>56.23±0.24</td><td>58.53±0.19</td><td>55.98±0.23</td><td>23.19</td><td>189.36</td></tr><tr><td>0.3</td><td>56.22±0.21</td><td>58.56±0.20</td><td>56.02±0.21</td><td>23.18</td><td>189.36</td></tr><tr><td>0.5</td><td>56.25±0.24</td><td>56.03±0.19</td><td>58.58±0.23</td><td>22.98</td><td>189.36</td></tr><tr><td rowspan="6">Arxiv</td><td>0.01</td><td>46.07±1.70</td><td>47.11±1.80</td><td>43.52±1.25</td><td>24.84</td><td>391.02</td></tr><tr><td>0.05</td><td>46.06±1.54</td><td>47.38±1.54</td><td>47.38±1.54</td><td>25.54</td><td>391.05</td></tr><tr><td>0.1</td><td>46.00±1.59</td><td>47.29±1.62</td><td>47.29±1.62</td><td>25.73</td><td>390.98</td></tr><tr><td>0.2</td><td>46.02±1.63</td><td>47.20±1.70</td><td>43.50±1.23</td><td>25.62</td><td>391.05</td></tr><tr><td>0.3</td><td>43.91±1.65</td><td>47.16±1.73</td><td>43.50±1.23</td><td>26.12</td><td>391.05</td></tr><tr><td>0.5</td><td>43.85±1.70</td><td>47.11±1.79</td><td>43.48±1.26</td><td>25.70</td><td>391.05</td></tr></table>