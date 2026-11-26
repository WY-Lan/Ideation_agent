# Localized Dynamics-Aware Domain Adaption for Off-Dynamics Offline Reinforcement Learning

Zhangjie Xia<sup>\*‡</sup> Yu Yang<sup>†‡</sup> Pan Xu§

February 25, 2026

## Abstract

Off-dynamics offline reinforcement learning (RL) aims to learn a policy for a target domain using limited target data and abundant source data collected under different transition dynamics. Existing methods typically address dynamics mismatch either globally over the state space or via pointwise data filtering; these approaches can miss localized cross-domain similarities or incur high computational cost. We propose Localized Dynamics-Aware Domain Adaptation (LoDADA), which exploits localized dynamics mismatch to better reuse source data. LoDADA clusters transitions from source and target datasets and estimates cluster-level dynamics discrepancy via domain discrimination. Source transitions from clusters with small discrepancy are retained, while those from clusters with large discrepancy are filtered out. This yields a fine-grained and scalable data selection strategy that avoids overly coarse global assumptions and expensive per-sample filtering. We provide theoretical insights and extensive experiments across environments with diverse global and local dynamics shifts. Results show that Lo-DADA consistently outperforms state-of-the-art off-dynamics offline RL methods by better leveraging localized distribution mismatch.

## 1 Introduction

The goal of reinforcement learning (RL) (Kaelbling et al., 1996; Sutton et al., 1998) is to learn a policy for optimal decision making by interacting with an environment and receiving reward feedback. However, direct interaction with the environment (the target domain) can be dangerous or time-consuming in realworld applications such as autonomous driving (Kiran et al., 2021) and healthcare (Coronato et al., 2020). As a result, practitioners often collect experience in a structurally similar source domain and then transfer the learned policy. A key challenge is that a policy trained in the source domain may perform poorly when deployed in the target domain due to mismatched transition dynamics. This issue is usually referred to as off-dynamics RL (Eysenbach et al., 2021; He et al., 2025). In this paper, we study a practical setting, off-dynamics offline RL (Liu et al., 2022; Wang et al., 2024), where the agent cannot interact with the environment online and must instead learn from a limited target dataset together with a larger source dataset collected under different dynamics.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>\*</sup>New York University; email: zx1357@nyu.edu</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>†</sup>Duke University; email: yu.yang@duke.edu</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>‡</sup>Equal contribution</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">§Duke University; email: pan.xu@duke.edu</span></small>

![](images/page_1_image_0.jpg)

Figure 1: An overview of our proposed framework. We first perform K-means clustering on the mixed source and target dataset. Then we estimate the local KL divergence between source and target dynamics in each cluster. We use cluster-wise classifiers to selectively retain source domain transitions for downstream offline RL algorithms. We further introduce a dataset regularization term to ensure policy consistency with the target dataset.

There has been growing interest in off-dynamics offline RL, with prior work that can be broadly categorized into three types: (i) data augmentation methods that modify rewards in the source data using dynamics-aware regularization (Liu et al., 2022; Lyu et al., 2024a; Wang et al., 2024; Guo et al., 2024); (ii) data filtering approaches that select source transitions based on their similarity to target transitions (Xu et al., 2023; Wen et al., 2024; Lyu et al., 2025); and more recently (iii) data generation methods that use source data to learn target dynamics and generate synthetic target samples (Guo et al., 2026). However, most methods treat source-target dynamics mismatch globally over the state-action space, which can be overly conservative in regions where the domains align and overly optimistic where they differ substantially. For example, methods such as Liu et al. (2022) train a single domain classifier over $( s , a , s ^ { \prime } )$ tuples across the full dataset, which is challenging with limited target data. A notable exception is pointwise data filtering via optimal transport (Lyu et al., 2025), but its computational cost scales with dataset size, limiting its practicality Dvurechensky et al. (2018). Therefore, existing approaches can be data-inefficient and often fail to exploit fine-grained local similarities that would enable more robust and efficient transfer from the source to the target domain.

Our proposed method, **Lo**calized Dynamics-Aware Domain Adaptation (**LoDADA**), addresses these challenges in a novel way. Unlike prior approaches which that rely on global or pointwise assumptions, LoDADA clusters source and target next states via K-means to identify localized regions in the state space where the two datasets are well aligned. We discard source samples that are far from cluster centroids, retaining those that better match the target domain. Within each cluster, we train a classifier to distinguish source from target samples and use its outputs to estimate a local KL divergence between source and target transition dynamics. Clusters with large estimated KL divergence, indicating inconsistency between source and target transitions, are treated as less unreliable. Instead of discarding entire clusters, LoDADA retains samples from all clusters to preserve state-space coverage, while prioritizing transitions from clusters with smaller estimated KL divergence. During the policy optimization stage, we further introduce a regularization term that penalizes deviations between the learned policy and a behavior policy which is fit to the target dataset, encouraging the learned policy to remain close to the target-domain’s behavior.

By selectively retaining source transitions based on cluster-level KL estimates, LoDADA reduces the bias induced by dynamics mismatch and enables more effective use of source data. This clustering-based framework provides a principled way to balance selective filtering and cross-domain adaptation under localized dynamics shifts. After the filtering step, we optimize the policy using Implicit Q-Learning (IQL)

(Kostrikov et al., 2021) as a backbone, augmented with a regularization term that encourages the learned policy to stay close to the target behavior policy. Our main contributions are summarized as follows:

• We identify a key limitation of existing off-dynamics offline RL methods: they address dynamics mismatch either globally or pointwise, which can lead to data inefficiency and degraded performance. To address this, we propose LoDADA , which performs cluster-wise filtering by estimating local source-target dynamics discrepancy and retaining the most target-consistent source transitions.

• We provide a theoretical analysis that establishes return lower bounds for the policy learned by LoDADA, offering performance guarantees in the target domain under dynamics mismatch.

• We empirically evaluate our method in four MuJoCo environments in the offline setting with different types and levels of off-dynamics shifts and demonstrate the effectiveness of our method with an average of 19.9% improvement over baselines in gravity and friction shifts, 32.7% on morphology shift and 29.3% on local perturbation. We additionally demonstrate the superior performance of LoDADA on challenging navigation tasks in AntMaze and manipulation tasks in Adroit.

## 2 Related Work

**Domain adaptation in RL.** Domain adaptation in RL focuses on adapting policies across domains with differing transition dynamics. Prior work include policy and value function transfer which reuse knowledge from a source domain to accelerate learning in a target domain (Abel et al., 2018; Xu et al., 2023), and robust MDPs which optimize policies against the worst-case dynamics within a predefined uncertainty set (Liu and Xu, 2024; Liu et al., 2024b; He et al., 2025; Gu et al., 2025). However, these approaches often require carefully specified uncertainty sets and may fail to cover the true target dynamics. More importantly, they tend to be overly conservative due to the rigid assumption that there is no access to target data at all. More recent work have explored online RL domain adaptation using reward augmentation from dynamics mismatch (Eysenbach et al., 2021; Guo et al., 2024) and representation deviation (Lyu et al., 2024a). In contrast, our method tackles domain adaptation in a purely offline setting through a clustering-based framework, enabling more flexible and efficient reuse of source data under substantial dynamics shifts.

**Off-dynamics offline RL.** Off-dynamics offline RL aims to leverage an abundant source dataset together with a limited target dataset to improve policy learning in the target domain where online interactions is infeasible. Prior works approached this problem by aligning source and target distributions via importance weighting (Nachum et al., 2019; Lee et al., 2021), reward augmentation (Liu et al., 2022), using adversarial domain adaptation to reduce the mismatch in state-action dynamics (Barde et al., 2020; Xu et al., 2021), or filtering source data based on similarity to the target (Liu et al., 2020; Wen et al., 2024; Lyu et al., 2025). Another line of work adopts model-based approaches, where a dynamics model is learned in the target domain to enable more principled reuse of source transitions under mismatched dynamics (Yu et al., 2020; Guo et al., 2026). These methods often struggle with severe distribution shifts: importance weighting suffers from high variance under limited coverage, adversarial adaptation can be unstable in practice, heuristic filtering may reduce sample efficiency, and model-based methods are sensitive to model bias. In contrast, our method balances robustness and coverage by retaining useful source experiences while downweighting unreliable clusters.

**Clustering-based methods in RL** Clustering-based methods in RL exploit structure in the state-action space by grouping similar samples into clusters, thereby reducing variance and improving generalization. Recent approaches use clustering for representation learning, such as learning latent embeddings that capture environment dynamics and then clustering them to discover reusable behaviors or intermediate objectives (Machado et al., 2017; Eysenbach et al., 2019). These approaches often rely on heuristic similarity metrics, which may not accurately reflect the underlying transition dynamics. Our method leverages clustering not only to structure the data, but also integrates distributional alignment within clusters, ensuring that the grouped samples are both coherent and dynamically relevant to the target domain.

**Notations:** $\mathbb { H } ( X )$ is the entropy of random variable $X . \; z = s \oplus$ a is the vector concatenation of state s and action a, which can be viewed as an identity representation of $( s , a )$

## 3 Preliminaries

RL problems are typically formulated as a Markov Decision Process (MDP), specified by a tuple $\mathcal { M } =$ $( \mathcal { S } , \mathcal { A } , P , r , \gamma , \rho _ { 0 } )$ , where S is the state space, A is the action space, $P ( s ^ { \prime } | s , a )$ is the transition kernel, $r ( s , a )$ is the reward function given state-action pair $( s , a ) ,   \gamma \in [ 0 , 1 )$ is the discounting factor, and $\rho _ { 0 }$ is the initial state distribution.

In the off-dynamics offline setting, we consider two MDPs: a source domain $\mathcal { M } _ { \mathrm { s r c } } = ( \mathcal { S } , \mathcal { A } , P _ { \mathrm { s r c } } , r , \gamma , \rho _ { 0 } )$ and a target domain $\mathcal { M } _ { \mathrm { t a r } }   =   ( \mathcal { S } , \mathcal { A } , P _ { \mathrm { t a r } } , r , \gamma , \rho _ { 0 } )$ . The two domains differ only in their transition dynamics, i.e., $P _ { \mathrm { s r c } } ( s ^ { \prime } | s , a ) \neq P _ { \mathrm { t a r } } ( s ^ { \prime } | s , a )$ , while sharing the same reward function $r _ { \mathrm { s r c } } ( s , a )   =   r _ { \mathrm { t a r } } ( s , a )$ . In the offline setting, the agent cannot interact with the environment and must learn from static datasets (Levine et al., 2020). Suppose we are given a source dataset $D _ { \mathrm { s r c } }   =   \{ ( s , a , s ^ { \prime } , r ) _ { \mathrm { s r c } } \}$ and a smaller target dataset $D _ { \mathrm { t a r } }   =   \{ ( s , a , s ^ { \prime } , r ) _ { \mathrm { t a r } } \}$ . The goal is to learn a policy π that maximizes the expected return in the target domain, max $\begin{array} { r } { \phantom { \frac { 1 } { 2 } } _ { \pi } \mathbb { E } _ { \pi , P _ { \mathrm { t a r } } } \big [ \sum _ { t = 0 } ^ { \infty } \gamma ^ { t } r _ { \mathrm { t a r } } ( s _ { t } , a _ { t } ) \big ] } \end{array}$ , by leveraging the mixed dataset $D _ { \mathrm { m i x } } = D _ { \mathrm { s r c } } \cup D _ { \mathrm { t a r } }$ . Typically we have $| D _ { \mathrm { t a r } } | \ll | D _ { \mathrm { s r c } } |$

## 4 Methodology

In this section, we analyze the target-domain performance gap between the optimal target policy and the policy learned from a filtered source dataset. This analysis motivates a clustering-based procedure to estimate local KL divergence for filtering source transitions, which we then integrate into policy optimization. Finally, we summarize the complete algorithm for off-dynamics offline RL. All proofs are deferred to Section A.

## 4.1 Theoretical Insights

The goal of data filtering in the off-dynamics setting is to create a filtered source dataset $\tilde { D } _ { s r c }$ out of the source dataset $D _ { s r c }$ such that the dynamics discrepancy between $\tilde { D } _ { s r c }$ and the target dataset $D _ { t a r }$ is minimized. Following Lyu et al. (2024a), we have the following proposition.

**Proposition 4.1.** For any $( s , a )$ , denote its representation as z, and suppose $s _ { \mathrm { s r c } } ^ { \prime } \sim P _ { \mathcal { M } _ { \mathrm { s r c } } } ( \cdot | z ) , s _ { \mathrm { t a r } } ^ { \prime } \sim$ $P _ { \mathcal { M } _ { \mathrm { t a r } } } ( \cdot | z )$ . Then measuring the representation deviation between the source domain and the target domain is equivalent to measuring the dynamics mismatch between two domains, i.e., $D _ { \mathrm { K L } } \big ( P ( z | s _ { \mathrm { s r c } } ^ { \prime } ) \| P ( z | s _ { \mathrm { t a r } } ^ { \prime } ) \big ) =$ $\begin{array} { r } { D _ { \mathrm { K L } } \big ( P ( s _ { \mathrm { s r c } } ^ { \prime } | z ) \| P ( s _ { \mathrm { t a r } } ^ { \prime } | z ) \big ) + \mathbb { H } ( s _ { \mathrm { s r c } } ^ { \prime } ) - \mathbb { H } ( s _ { \mathrm { t a r } } ^ { \prime } ) } \end{array}$

The difference between Theorem 4.1 and Theorem 4.3 of Lyu et al. (2024a) lies in the direction of the KL divergence. We derive the KL divergence from the source representation distribution to the target representation distribution (rather than the reverse). This choice matches our goal of characterizing how far the policy learned from filtered source data can be from the target-optimal policy (Theorem 4.2). Because KL divergence is asymmetric, we reproduce the proof in Section A for completeness.

Since the entropy terms are constants for fixed source/target domains, minimizing dynamics deviation is equivalent to minimizing representation deviation. Concretely, let $\mathbb { H } ( s _ { \mathrm { s r c } } ^ { \prime } ) - \mathbb { H } ( s _ { \mathrm { t a r } } ^ { \prime } ) = B$ be a constant. If the representation deviation is bounded by ϵ, i.e., $D _ { \mathrm { K L } } ( P ( z | s _ { \mathrm { s r c } } ^ { \prime } ) \| P ( z | s _ { \mathrm { t a r } } ^ { \prime } ) )   \leq   \epsilon$ , then the dynamics deviation $D _ { \mathrm { K L } } ( P ( s _ { \mathrm { s r c } } ^ { \prime } | z ) \| P ( s _ { \mathrm { t a r } } ^ { \prime } | z ) )$ is bounded by $\epsilon - B$

The following assumption from Eysenbach et al. (2021) quantifies the performance gap that the optimal target policy $\pi ^ { * }$ may suffer when evaluated under source dynamics.

**Assumption 1.** Let $\begin{array} { r } { \pi ^ { * }   =   \arg \operatorname* { m a x } _ { \pi } \mathbb { E } _ { p } \big [ \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) \big ] } \end{array}$ be the reward-maximizing policy in the target domain. Then the expected reward in source and target domains differs by at most $2 R _ { \mathrm { m a x } } \sqrt { 1 - e ^ { B - \epsilon } }$

$$
\begin{aligned} { } & { { } \bigg | \mathbb { E } _ { \pi ^ { * } , P _ { \mathit { s c } } } \Big [ \sum _ { t } \gamma ^ { t } r ( s _ { t } , a _ { t } ) \Big ] - \mathbb { E } _ { \pi ^ { * } , P _ { \mathit { t a } } } \Big [ \sum _ { t } \gamma ^ { t } r ( s _ { t } , a _ { t } ) \Big ] \bigg | } \\ { } & { { } \leq 2 R _ { \operatorname* { m a x } } \sqrt { 1 - e ^ { B - \epsilon } } , } \\ \end{aligned}
$$

where $B = \mathbb { H } ( s _ { \mathit { s r c } } ^ { \prime }   ) - \mathbb { H } ( s _ { \mathit { t a r } } ^ { \prime } )$

Now we present an upper bound for the performance gap in the target domain between the policy learned from the filtered source dataset and the optimal target policy.

**Theorem 4.2** (Offline performance bound). Let $\hat { \pi } _ { \tilde { D } _ { s r c } } ^ { * }$ be the policy that maximizes the reward in the **filtered** source dataset $\tilde { D } _ { s r c } , \; \pi _ { D _ { t a r } } ^ { * }$ be the policy that maximizes the reward in the unfiltered target dataset $D _ { t a r s }$ and $\pi ^ { * }$ be the policy that maximizes the reward in the target domain. Assume that $\pi ^ { * }$ satisfies Assumption 1 and let C be the offline RL performance bound without dynamics shift, i.e., $\mathbb { E } _ { P _ { t a r } , \pi ^ { * } } \Big [ \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) \Big ] -$ $\begin{array} { r } { \mathbb { E } _ { P _ { \mathit { t a r } } , \pi _ { D _ { \mathit { t a r } } } ^ { * } } \Big [ \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) \Big ] \leq C . } \end{array}$ . Then $\hat { \pi } _ { \tilde { D } _ { s r c } } ^ { * }$ receives near-optimal reward on the target domain:

$$
\begin{aligned} { \mathbb { E } _ { P _ { \mathbf { \omega } , \hat { \pi } _ { D _ { { s r c } } } ^ { * } } } \Big [ \sum _ { t } \gamma ^ { t } r ( s _ { t } , a _ { t } ) \Big ] } & { { } \geq \mathbb { E } _ { P _ { \mathbf { \omega } , \mathbf { \pi } ^ { * } } } \Big [ \sum _ { t } \gamma ^ { t } r ( s _ { t } , a _ { t } ) \Big ] - \underbrace { C } _ { \substack { { \mathit { o f } } \mathbb { B } e a { \mathit { l g e o t h e } } { \mathit { e r r o r } } } } - \underbrace { 4 R _ { \operatorname* { m a x } } } _ { 1 - \gamma } \underbrace { \sqrt { 1 - { \mathit { e } } ^ { B - \epsilon } } } _ { \substack { { \mathit { d i s } } { \mathit { n a m i c r d e v i a t i o n } } } } } \\ { } & { { } \quad - \frac { 2 R _ { \operatorname* { m a x } } } { 1 - \gamma } \underbrace { \mathbb { E } _ { { \mathit { s } } _ { D _ { { s r c } } } ^ { + } } } _ { \substack { { \mathit { o f } } _ { \mathcal { M } _ { \mathbf { \omega } } } ^ { + } } } \underbrace { \mathbb { E } _ { P _ { \mathbf { \omega } } } \Big [ D _ { \operatorname { T V } } \big ( \hat { \pi } _ { D _ { { s r c } } } ^ { * } ( \cdot | s ^ { \prime } ) \| \pi _ { D _ { { t a r } } } ^ { * } ( \cdot | s ^ { \prime } ) \big ) \Big ] } _ { \substack { { \mathit { f i b e r i g } } { \mathit { d e v i a t i o n } } } } . } \\ \end{aligned}
$$

**Remark 4.3.** Compared with the performance bounds from Wen et al. (2024) and Lyu et al. (2025), our theorem offers two key advantages: (1) Guarantee against the true optimal target policy: The bound compares the learned policys return in the target domain directly to the optimal target policy, ensuring the guarantee is stated against what is best achievable in the target environment. (2) Avoids reliance on the source behavior policy: Prior works often compare against the source behavior policy, implicitly favoring imitation of the source dataset. In contrast, our bound measures policy deviation against the policy trained on the target dataset, which better reflects the objective of filtering.

## 4.2 Clustering-Based KL Estimation

Theorem 4.2 motivates a clustering-based filtering strategy. In particular, the bound suggests that effective filtering should jointly reduce the dynamics deviation and the filtering deviation. Thus, to reduce the policy discrepancy between $\hat { \pi } _ { \tilde { D } _ { \mathrm { s r c } } } ^ { * }$ and $\pi _ { D _ { \mathrm { t a r } } } ^ { * }$ , the filtered source dataset $\tilde { D } _ { \mathrm { s r c } }$ should match the target dataset $D _ { \mathrm { t a r } }$ as measured by the KL divergence of the dynamics mismatch.

We can equivalently view dynamics mismatch as a discrepancy at the representation level. Concretely, we propose a clustering-based estimator for the representation divergence $D _ { \mathrm { K L } } \big ( P ( z | s _ { \mathrm { s r c } } ^ { \prime } ) \| P ( z | s _ { \mathrm { t a r } } ^ { \prime } ) \big )$ . The key idea is to cluster similar next states so that, within each cluster, differences between source and target state-action pairs primarily reflect localized dynamics mismatch.

Given two datasets $D _ { \mathrm { s r c } } = \{ ( s _ { i } , a _ { i } , s _ { i } ^ { \prime } ) \} _ { i = 1 } ^ { N _ { \mathrm { s r c } } }$ and $D _ { \mathrm { t a r } } = \{ ( s _ { j } , a _ { j } , s _ { j } ^ { \prime } ) \} _ { j = 1 } ^ { N _ { \mathrm { t a r } } }$ , we first merge them and run K-means on the next states $s ^ { \prime } ,$ . This yields K disjoint clusters $\{ \mathcal { N } ^ { n } \} _ { n = 1 } ^ { K }$ , where each cluster $\mathcal { N } ^ { n }$ contains source and target transitions with similar next states. We then pair each $s ^ { \prime }$ in $\mathcal { N } ^ { n }$ with its corresponding $( s , a )$ , forming $\mathcal { N } ^ { n }   =   \{ ( z _ { i } , s _ { i } ^ { \prime } ) \} _ { i = 1 } ^ { N _ { 0 } ^ { n } + N _ { 1 } ^ { n } }$ with $z _ { i }   =   s _ { i } \oplus a _ { i }$ , where $N _ { 0 } ^ { n }$ and $N _ { 1 } ^ { n }$ are the numbers of source and target samples in $\mathcal { N } ^ { n }$ , respectively. We assign binary labels within each cluster: target samples $z _ { i } ^ { \mathrm { t a r } }$ are labeled as class 1 and source samples $z _ { i } ^ { \mathrm { s r c } }$ as class 0. The goal is to train a cluster-specific classifier $D _ { n } ( z ) = P ( y = 1 | z )$ using the following cross-entropy loss

$$
L = - \mathbb { E } _ { z \sim P ( z | s _ { \operatorname { t a r } } ^ { \prime } ) } [ \operatorname { l o g } D _ { n } ( z ) ] - \mathbb { E } _ { z \sim P ( z | s _ { \operatorname { s r c } } ^ { \prime } ) } [ \operatorname { l o g } ( 1 - D _ { n } ( z ) ) ] .\tag{4.1}
$$

By Bayes’ rule, the classifier output satisfies

$$
D _ { n } ( z ) = \frac { P ( z | y = 1 ) P ( y = 1 ) } { P ( z | y = 1 ) P ( y = 1 ) + P ( z | y = 0 ) P ( y = 0 ) } .\tag{4.2}
$$

Within each cluster, the next states $s ^ { \prime }$ are similar by construction. We therefore assume that the representation z primarily reflects source domain and target domain label information, i.e., $P ( z | y   =   1 ) \approx \tilde { P } ( z | s _ { \mathrm { t a r } } ^ { \prime } )$ and $\hat { P ( z | y = 0 ) } \approx P ( z | s _ { \mathrm { s r c } } ^ { \prime } )$ . Define a density ratio as $w ( z )   =   P ( z | s _ { \mathrm { t a r } } ^ { \prime } ) / P ( z | s _ { \mathrm { s r c } } ^ { \prime } )$ . Plug this approximation into Equation (4.2) and we get

$$
D _ { n } ( z ) = \frac { A w _ { n } ( z ) } { A w _ { n } ( z ) + ( 1 - A ) } \implies \hat { w } _ { n } ( z ) = \frac { ( 1 - A ) D _ { n } ( z ) } { A ( 1 - D _ { n } ( z ) ) } ,
$$

where $A   =   P \big ( y   =   1 \big )   =   N _ { 1 } ^ { n } \big / \big ( N _ { 1 } ^ { n } + N _ { 0 } ^ { n } \big )$ and $1   -   A   =   P ( y   =   0 )   =   N _ { 0 } ^ { n } / ( N _ { 1 } ^ { n }   +   N _ { 0 } ^ { n } )$ . Since the KL divergence can be written as $D _ { \mathrm { K L } } ( P ( z | s _ { \mathrm { s r c } } ^ { \prime } ) \| P ( z | s _ { \mathrm { t a r } } ^ { \prime } ) ) \: = \: \mathbb { E } _ { z \sim P ( z | s _ { \mathrm { s r c } } ^ { \prime } ) } [ \log 1 / w ( z ) ]$ , we can estimate it using source samples:

$$
\hat { D } _ { \mathrm { K L } } ^ { n } = \frac { 1 } { N _ { 0 } ^ { n } } \sum _ { i = 1 } ^ { N _ { 0 } ^ { n } } \log \frac { 1 } { \hat { w } _ { n } ( z _ { i } ^ { \mathrm { s r c } } ) } ,\tag{4.3}
$$

where $\hat { D } _ { \mathrm { K L } } ^ { n }$ is a cluster estimate of the KL divergence using cluster-specific classifier and log $1 / \hat { w } _ { n } ( z _ { i } ^ { \mathrm { s r c } } ) = :$ $d _ { i }$ is a point estimate of KL divergence.

## 4.3 Policy Optimization

We now describe the policy optimization module of our approach. In offline RL, a key challenge is pre-venting out-of-distribution (OOD) actions at deployment time. Advantage-weighted methods (Peng et al., 2019) mitigate this issue by weighting behavior cloning with estimated advantages, encouraging the policy to imitate dataset actions with higher values. In off-dynamics settings, however, naively imitating the mixed dataset, especially source transitions collected under mismatched dynamics, can degrade target-domain performance. To address this, we (i) filter the source dataset using our KL estimates and (ii) use the (normalized) pointwise KL estimates to adaptively reweight learning. Intuitively, source transitions with smaller estimated KL divergence are more consistent with the target dynamics and therefore should have higher influence during optimization. We use the following value-function objective:

$$
\mathcal { L } _ { Q } = \mathbb { E } _ { D _ { t a r } } \big [ \big ( Q _ { \theta } - \mathcal { T } Q _ { \theta } \big ) ^ { 2 } \big ] + \mathbb { E } _ { ( s , a , s ^ { \prime } , d ) \sim \tilde { D } _ { s r c } } \big [ \operatorname { e x p } \big ( - \alpha \cdot \hat { d } _ { i } \big ) \big ( Q _ { \theta } - \mathcal { T } Q _ { \theta } \big ) ^ { 2 } \big ] ,\tag{4.4}
$$

where α is a hyperparameter and $\begin{array} { l } { \hat { d } _ { i } = \frac { d _ { i } - \operatorname* { m a x } _ { i } d _ { i } } { \operatorname* { m a x } _ { i } d _ { i } - \operatorname* { m i n } _ { i } d _ { i } } } \\ \end{array}$ for $i \in \{ 1 , \ldots , | \tilde { D } _ { s r c } | \}$ is the normalized pointwise KL estimate. After filtering, the retained source samples are expected to be more target-consistent than the discarded ones. Since the target dataset is small (and can be noisy), assigning slightly higher aggregate weight to the filtered source data can improve data efficiency by leveraging abundant high-quality transitions.

In addition to KL-based reweighting, we introduce a policy-regularization term that encourages the learned policy to stay close to the support of the target dataset. Following Lyu et al. (2025), we train a conditional variational autoencoder (CVAE), denoted by $\hat { \pi } _ { b } ^ { \mathrm { t a r } } ( a | s )$ , to model the target behavior policy. The policy is then optimized according to

$$
\mathcal { L } _ { \pi } ^ { \mathsf { r e g } } = \mathcal { L } _ { \pi } - \lambda \mathbb { E } _ { s \sim \tilde { D } _ { \mathsf { s r c } } \cup D _ { \mathsf { t a r } } } \big [ \log \hat { \pi } _ { b } ^ { \mathsf { t a r } } \big ( \pi ( \cdot | s ) | s \big ) \big ] ,\tag{4.5}
$$

where ${ \mathcal { L } } _ { \pi }$ is the policy loss of the underlying offline RL algorithm, and λ controls the strength of policy regularization.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Localized Dynamics-Aware Domain Adaptation (LoDADA)
1: Input: Source data $D _ { s r c } ,$ target data $D _ { t a r }$
2: Initialize: Policy $\pi _ { \phi } ,$ value function $Q _ { \theta } ,$ batch size $B ,$ number of clusters $K ,$ , diameter threshold δ,
critic importance ratio α, regularization weight $\lambda ,$ filtering ratio $\xi _ { 1 } , \xi _ { 2 } , \xi _ { 3 }$
3: Localize $D _ { t a r } \cup D _ { s r c }$ into $\{ \mathcal { N } ^ { i } \} _ { i = 1 } ^ { K }$ based on $s ^ { \prime }$
4: for $\mathbf { i } \mathbf { = } 1 , 2 . . . , \mathbf { K }$ do
5: Train classifiers $D _ { n } ( z )$ based on Equation (4.1)
6: Calculate KL divergence $\hat { D } _ { K L } ^ { n }$ with Equation (4.3)
7: end for
8: Sort $\{ \mathcal { N } ^ { i } \} _ { i = 1 } ^ { K }$ based on $\hat { D } _ { K L } ^ { n }$ and filter selectively per cluster to get $\tilde { D } _ { s r c }$
9: for each gradient step do
10: Sample a mini-batch $b _ { \mathrm { s r c } } : = \{ ( s , a , r , s ^ { \prime } ) \}$ of size $N / 2$ from $\tilde { D } _ { s r c }$
11: Sample a mini-batch $b _ { \mathrm { t a r } } : = \{ ( s , a , r , s ^ { \prime } ) \}$ of size $N / 2$ from $D _ { t a r }$
12: Optimize the value function $Q _ { \theta }$ with Equation (4.4)
13: Optimize the policy $\pi _ { \phi }$ with Equation (4.5)
14: end for
</div>

Formally, we layout the framework of LoDADA in Figure 1 and display the algorithm in Algorithm 1. The implementation and technical details are deferred to Section C.6. We use IQL (Kostrikov et al., 2021) as the backbone.

## 5 Experiment

In this section, we conduct extensive experiments to evaluate the performance of LoDADA on the ODRL benchmark for off-dynamics reinforcement learning (Lyu et al., 2024b). We begin with MuJoCo locomotion tasks (HalfCheetah, Ant, Walker2d, and Hopper) under multiple types and levels of dynamics shifts. In addition, we evaluate LoDADA on navigation tasks in AntMaze and manipulation tasks in Adroit to demonstrate effectiveness beyond standard locomotion benchmarks. Finally, we conduct ablation studies to better understand the contributions of individual components and the sensitivity to key hyperparameters. We also conduct experiments to compare the runtime complexity if LoDADA with that of other data filtering strategies to demonstrate the computational efficiency of our algorithm. Results on Androit tasks and runtime complexity comparisons are deferred to Sections D.3 and D.4.

Table 1: Performance comparison on MuJoCo tasks (HalfCheetah, Ant, Walker2D, Hopper) under a medium-level offline dataset with dynamics shifts in gravity and friction at levels 0.1, 0.5, 2.0, 5.0. Source domains remain unchanged; target domains are shifted. We report normalized target-domain scores (mean s std over five seeds). Best and second-best scores are highlighted in ´ green and blue, respectively.

<table><tr><td>Env</td><td>Shift Level</td><td>BOSA</td><td>IQL</td><td>DARA</td><td>IGDF</td><td>OTDF</td><td>Ours</td></tr><tr><td rowspan="4">HalfCheetah Gravity</td><td>0.1</td><td>9.31±1.94</td><td>12.90±1.01</td><td>9.62±4.27</td><td>7.65±6.63</td><td>12.17±3.58</td><td>14.09±3.83</td></tr><tr><td>0.5</td><td>39.92 ±5.63</td><td>43.68±2.96</td><td>40.87±5.46</td><td>39.73±4.62</td><td>37.12±4.88</td><td>45.00±2.95</td></tr><tr><td>2.0</td><td>28.47 ±1.23</td><td>31.12±0.3</td><td>30.49±0.54</td><td>30.16±1.5</td><td>25.38±3.12</td><td>28.02±1.67</td></tr><tr><td>5.0</td><td>11.27±1.77</td><td>20.87±21.45</td><td>32.42±18.54</td><td>30.08±34.02</td><td>24.01±17.88</td><td>71.11±1.63</td></tr><tr><td rowspan="4">HalfCheetah Friction</td><td>0.1</td><td>12.53±3.61</td><td>23.69±16.46</td><td>26.39±11.35</td><td>20.56±11.22</td><td>10.31±1.68</td><td>9.97±0.47</td></tr><tr><td>0.5</td><td>63.65±9.14</td><td>68.26±1.42</td><td>68.41±3.19</td><td>66.30±1.79</td><td>66.32±0.46</td><td>68.51±0.44</td></tr><tr><td>2.0 5.0</td><td>45.53±2.01</td><td>42.68±2.64</td><td>46.17±1.72</td><td>46.22±1.27</td><td>45.84±0.34</td><td>48.19±0.75</td></tr><tr><td></td><td>38.26±10.82</td><td>48.97±4.68</td><td>45.31±9.83</td><td>54.75±5.6</td><td>38.36±9.82</td><td>54.65±1.56</td></tr><tr><td rowspan="4">Ant Gravity</td><td>0.1</td><td>25.58±2.21</td><td>11.03±1.24</td><td>12.53±1.11</td><td>13.55±2.13</td><td>18.82±5.51</td><td>22.38±1.28</td></tr><tr><td>0.5</td><td>17.75±2.48</td><td>10.53±1.06</td><td>9.08±0.88</td><td>11.34±1.89</td><td>16.77±3.13</td><td>18.61±2.79</td></tr><tr><td>2.0</td><td>37.17±0.96</td><td>38.26±3.09</td><td>38.54±2.19</td><td>41.59±4.63</td><td>37.11±0.74</td><td>45.82±1.33</td></tr><tr><td>5.0</td><td>33.48±1.70</td><td>31.51±1.97</td><td>32.51±1.71</td><td>34.44±2.77</td><td>34.58±0.25</td><td>48.29±3.68</td></tr><tr><td rowspan="4">Ant Friction</td><td>0.1</td><td>58.95±0.71</td><td>55.12±0.24</td><td>55.56±0.46</td><td>54.88±0.60</td><td>53.38±0.42</td><td>53.76±1.37</td></tr><tr><td>0.5</td><td>59.72±3.57</td><td>58.92±0.80</td><td>59.28±0.80</td><td>55.64±5.03</td><td>58.20±0.84</td><td>55.54±3.80</td></tr><tr><td>2.0</td><td>20.18±3.79</td><td>17.54±2.47</td><td>19.84±3.20</td><td>19.63±4.15</td><td>32.33±3.45</td><td>62.27±2.23</td></tr><tr><td>5.0</td><td>9.88±1.17</td><td>7.79±0.31</td><td>7.78±0.26</td><td>13.97±7.68</td><td>13.17±8.28</td><td>28.62±3.43</td></tr><tr><td rowspan="4">Walker2d Gravity</td><td>0.1</td><td>18.75±12.02</td><td>20.12±5.74</td><td>16.04±7.60</td><td>24.95±16.19</td><td>63.77±6.43</td><td>71.41±1.99</td></tr><tr><td>0.5</td><td>40.09±2.37</td><td>29.72±16.02</td><td>42.05±10.52</td><td>37.36±5.49</td><td>32.47±7.04</td><td>44.65±1.49</td></tr><tr><td>2.0</td><td>8.91±2.28</td><td>32.20±1.05</td><td>25.69±10.67</td><td>34.89±6.73</td><td>37.23±2.16</td><td>40.27±1.77</td></tr><tr><td>5.0</td><td>5.25±0.50</td><td>5.44±0.08</td><td>5.42±0.29</td><td>5.66±0.32</td><td>4.92±0.08</td><td>8.55±3.85</td></tr><tr><td rowspan="4">Walker2d Friction</td><td>0.1</td><td>7.88±1.88</td><td>5.65±0.06</td><td>5.72±0.23</td><td>7.21±1.80</td><td>30.40±7.54</td><td>20.21±7.90</td></tr><tr><td>0.5</td><td>53.42±20.06</td><td>67.91±7.03</td><td>68.92±11.43</td><td>70.83±4.22</td><td>69.06±9.44</td><td>81.41±6.47</td></tr><tr><td>2.0</td><td>39.06±17.36</td><td>72.91±0.37</td><td>65.40±7.13</td><td>62.55±10.36</td><td>59.93±14.53</td><td>62.01±4.36</td></tr><tr><td>5.0</td><td>5.89±3.42</td><td>5.38±0.09</td><td>5.28±0.19</td><td>5.21±0.36</td><td>14.98±9.15</td><td>15.93±3.09</td></tr><tr><td rowspan="4">Hopper Gravity</td><td>0.1</td><td>27.82±13.41</td><td>23.4±11.62</td><td>13.10±0.98</td><td>13.89±4.70</td><td>33.41±1.92</td><td>37.68±6.32</td></tr><tr><td>0.5</td><td>17.74±7.93</td><td>17.78±6.85</td><td>14.68±5.24</td><td>19.81±9.56</td><td>35.22±5.94</td><td>43.72±9.72</td></tr><tr><td>2.0</td><td>13.18±2.10</td><td>14.71±1.67</td><td>14.94±1.08</td><td>14.71±0.87</td><td>19.82±1.77</td><td>16.99±3.74</td></tr><tr><td>5.0</td><td>7.97±0.61</td><td>7.78±0.37</td><td>7.81±0.48</td><td>8.03±0.50</td><td>8.78±0.03</td><td>9.28±0.26</td></tr><tr><td rowspan="4">Hopper Friction</td><td>0.1</td><td>25.55±2.69</td><td>26.13±4.24</td><td>24.16±4.50</td><td>24.02±5.00</td><td>24.76±1.21</td><td>28.06±7.97</td></tr><tr><td>0.5</td><td>25.86±2.17</td><td>24.75±3.58</td><td>24.84±4.63</td><td>29.12±3.01</td><td>29.89±6.17</td><td>33.57±1.31</td></tr><tr><td>2.0</td><td>10.32±0.06</td><td>10.15±0.03</td><td>10.15±0.06</td><td>10.35±0.60</td><td>10.52±0.29</td><td>10.44±0.13</td></tr><tr><td>5.0</td><td>6.92±1.97</td><td>7.92±0.06</td><td>7.84±0.04</td><td>7.90±0.17</td><td>8.07±0.04</td><td>8.04±0.05</td></tr><tr><td>Total</td><td></td><td>826.06</td><td>894.82</td><td>886.84</td><td>916.98</td><td>1007.10</td><td>1207.05</td></tr></table>

## 5.1 Experimental Setup

**Task and Environments.** We evaluate LoDADA on the ODRL benchmark (Lyu et al., 2024b) across Mu-JoCo environments with different dynamics shifts. Each environment includes three types of dynamics shifts: gravity, friction and morphology shifts. The source dataset is collected in the original MuJoCo environment from D4RL (Fu et al., 2020), and the target dataset is collected by the behavior policy in the corresponding environment with dynamics shifts. All datasets are collected using SAC (Haarnoja et al., 2018) trained to a medium performance level in either the original or dynamics-shifted environment. We use the datasets provided by ODRL, where the source dataset contains 1 million transitions while the target one has 5000 transitions. To construct dynamics-shifted target environments, we follow ODRL and modify MuJoCo simulator parameters for gravity, friction and morphology. For gravity, we rescale the global gravity magnitude while keeping its direction unchanged. For friction, we rescale the friction parameters. In both cases, we consider four shift levels {0.1, 0.5, 2.0, 5.0}, where the original gravity or friction is multiplied by the corresponding factor. Morphology shifts are created by changing the size of specific limbs or the torso of the robot.

In addition to the locomotion tasks, we evaluate on AntMaze problems with different map layouts following ODRL. We focus on the medium-sized AntMaze setting and use 6 different map layouts as target environments, denoted as {1, 2, 3, 4, 5, 6}. We use the play and diverse datasets as source datasets, both drawn from D4RL (Fu et al., 2020), while the target dataset is collected by an agent trained directly in the target environment and provided by ODRL. The diverse dataset consists of trajectories that start from random locations and reach random goals, whereas the play dataset contains trajectories that start from hand-picked locations and reach a fixed hand-picked goal. Consequently, these two source datasets exhibit different state coverage.

Finally, we evaluate LoDADA on manipulation tasks from the Adroit benchmark. We consider the pen and door environments. Similar to the MuJoCo experiments, we construct target environments by introducing kinematic and morphological shifts. For kinematic shifts, we restrict the rotation ranges of hand joints, referred to as broken-joint. For morphological shifts, we shrink the sizes of fingers, referred to as shrink-finger. We consider shift levels of medium and hard in our experiments. The source dataset is drawn from D4RL at the human level, while the target dataset is obtained from ODRL. Additional details about all these environments can be found in Section C. We defer the Adroit results in Section D.3.

**Baselines.** We compare LoDADA against several strong baseline methods including DARA (Eysenbach et al., 2021), BOSA (Liu et al., 2024a), IQL (Kostrikov et al., 2021), IGDF (Wen et al., 2024), and OTDF (Lyu et al., 2025). DARA applies reward augmentation learned from the discrepancy between source and target dynamics to the source dataset to mimic the trajectories in the target environment. BOSA enforces support constraints with two objectives to mitigate OOD stateaction pairs and OOD dynamics while filtering unreliable transitions. IQL is an offline RL algorithm that learns a value function and an advantage-weighted policy to achieve higher performance, which demonstrates strong performance in offline RL tasks trained on mixed datasets without explicit domain adaptation (Wen et al., 2024). IGDF learns a contrastive representation to estimate a mutual information-based domain gap for filtering source transitions. OTDF is the most recent state-of-the-art method which uses optimal transport to match sourcetarget transitions and performs non-parametric filtering based on the optimal transport cost. Implementation details for all methods, including the architecture and hyperparameters, are presented in Section C.

## 5.2 Results on MuJoCo Locomotion Tasks

We first summarize the performance of LoDADA and the baseline methods on MuJoCo locomotion tasks under various dynamics shifts, including gravity, friction, morphology shifts, and local perturbations. We evaluate performance using the normalized score Normalized $\begin{array} { r } { S c o r e = \frac { s c o r e - r a n d o m \: s c o r e } { e x p e r t \: s c o r e - r a n d o m \: s c o r e } \times 1 0 0 } \end{array}$ , where the random score is achieved by a random policy and the expert score is achieved by SAC (Haarnoja et al., 2018) trained to the expert level in the target domain.

**Results on gravity and friction shifts.** As shown in Table 1, LoDADA achieves a total score of 1207.05, yielding a 19.9% improvement over the second-best method OTDF (Lyu et al., 2025) and a 34.9% improvement over the backbone algorithm IQL (Kostrikov et al., 2021). Across the 32 evaluation tasks (8 environments × 4 shift levels), LoDADA achieves best (21) or second-best (6) performance in 27 out of 32 tasks and remains competitive on the remaining 5 tasks. **These results indicate that LoDADA improves target-domain performance by effectively leveraging localized filtering.**

The policy optimization module in LoDADA builds on IQL. Compared to vanilla IQL, we introduce (i) adaptive weighting in critic learning and (ii) an additional CVAE-based behavior-cloning regularizer. As shown in Table 1, these modifications yield significant gains over IQL on 27 out of 32 tasks. **These observations suggest that combining localized filtering with target-aware regularization improves adaptation**

Table 2: Performance comparison on MuJoCo tasks (Halfcheetah, Ant, Walker2d, Hopper) under a mediumlevel offline dataset. Target domains remain unchanged; source datasets are shifted by adding local perturbations with varying shift levels across regions. We report normalized target-domain scores (mean s std over ´ five seeds). Best and second-best scores are highlighted in green and blue, respectively.

<table><tr><td>Env</td><td># Groups</td><td>Shift Level</td><td>BOSA</td><td>DARA</td><td>IQL</td><td>IGDF</td><td>OTDF</td><td>Ours</td></tr><tr><td rowspan="5">HalfCheetah</td><td rowspan="2">3</td><td>0.1-0.5-2.0</td><td>27.36±2.22</td><td>19.86±4.42</td><td>17.57±3.41</td><td>14.59±3.13</td><td>29.26±3.10</td><td>34.97±0.85</td></tr><tr><td>0.2-1.0-4.0</td><td>25.28±3.10</td><td>16.94±3.31</td><td>16.07±3.45</td><td>13.16±4.83</td><td>24.21±2.82</td><td>28.36±2.76</td></tr><tr><td rowspan="2"></td><td>0.3-1.5-6.0</td><td>20.75±2.66</td><td>6.59±0.45</td><td>10.73±2.88</td><td>8.73±2.31</td><td>22.84±0.54</td><td>27.24±4.37</td></tr><tr><td>0.1-0.2-0.3-0.4-0.5</td><td>19.30±2.38</td><td>12.43±1.95</td><td>10.83±1.05</td><td>11.27±2.35</td><td>28.99±1.85</td><td>34.28±2.91</td></tr><tr><td rowspan="2">5</td><td>0.2-0.4-0.6-0.8-1.0</td><td>23.59±5.81</td><td>13.18±2.09</td><td>14.77±2.41</td><td>11.43±3.96</td><td>21.41±3.95</td><td>25.73±5.38</td></tr><tr><td>0.3-0.6-0.9-1.2-1.5</td><td>23.95±2.23</td><td>7.10±0.97</td><td>8.98±2.61</td><td>7.37±3.03</td><td>11.53±2.04</td><td>18.74±1.55</td></tr><tr><td rowspan="6">Walker2d</td><td rowspan="2">3</td><td>0.1-0.5-2.0</td><td>5.28±0.54</td><td>17.85±10.67</td><td>36.44±15.19</td><td>14.02±10.20</td><td>34.52±11.33</td><td>37.45±18.71</td></tr><tr><td>0.2-1.0-4.0</td><td>6.42±1.10</td><td>19.79±3.58</td><td>15.29±9.44</td><td>14.62±8.16</td><td>20.66±7.06</td><td>31.10±18.00</td></tr><tr><td rowspan="3"></td><td>0.3-1.5-6.0</td><td>7.16±2.91</td><td>9.86±4.44</td><td>12.28±8.14</td><td>11.14±3.69</td><td>16.78±9.39</td><td>18.69±10.51</td></tr><tr><td>0.1-0.2-0.3-0.4-0.5</td><td>7.17±1.48</td><td>8.10±3.46</td><td>6.96±2.01</td><td>6.99±2.77</td><td>33.87±16.17</td><td>35.84±16.01</td></tr><tr><td>0.2-0.4-0.6-0.8-1.0</td><td>6.51±4.60</td><td>13.90±9.23</td><td>12.07±7.55</td><td>9.37±2.01</td><td>13.87±6.95</td><td>24.92±5.96</td></tr><tr><td rowspan="6"></td><td rowspan="3"></td><td>0.3-0.6-0.9-1.2-1.5</td><td>6.43±2.53</td><td>8.65±3.18</td><td>7.91±3.80</td><td>8.99±5.44</td><td>18.52±15.46</td><td>12.98±3.88</td></tr><tr><td>0.1-0.5-2.0</td><td>7.84±2.84</td><td>8.70±6.67</td><td>8.14±6.31</td><td>13.08±10.44</td><td>33.96±4.57</td><td>40.77±5.04</td></tr><tr><td>0.2-1.0-4.0</td><td>11.91±2.60</td><td>9.61±5.56</td><td>11.97±5.99</td><td>8.35±3.56</td><td>32.58±6.89</td><td>37.51±9.16</td></tr><tr><td rowspan="3"></td><td>0.3-1.5-6.0</td><td>11.85±3.19</td><td>8.11±3.54</td><td>10.17±5.50</td><td>6.59±2.59</td><td>31.77±3.04</td><td>33.41±2.72</td></tr><tr><td>0.1-0.2-0.3-0.4-0.5</td><td>10.42±3.55</td><td>6.37±1.67</td><td>6.92±1.85</td><td>15.81±9.78</td><td>22.25±8.74</td><td>40.30±4.61</td></tr><tr><td>0.2-0.4-0.6-0.8-1.0 0.3-0.6-0.9-1.2-1.5</td><td>11.63±1.87</td><td>14.07±5.65</td><td>9.82±4.29</td><td>11.24±7.86</td><td>21.42±9.11</td><td>36.06±4.59</td></tr><tr><td rowspan="6">Ant</td><td rowspan="3">3</td><td></td><td>13.97±5.15</td><td>11.14±4.01</td><td>12.01±2.06</td><td>15.63±10.74</td><td>29.95±5.01</td><td>35.02±5.70</td></tr><tr><td>0.1-0.5-2.0 0.2-1.0-4.0</td><td>55.51±10.37</td><td>69.67±8.59</td><td>69.65±10.93</td><td>63.79±9.55</td><td>70.30±5.24</td><td>85.28±6.52</td></tr><tr><td>0.3-1.5-6.0</td><td>31.75±10.39 14.41±4.68</td><td>54.02±5.97 67.13±5.07</td><td>59.71±7.84 69.03±9.18</td><td>55.91±7.68 50.24±7.41</td><td>54.55±6.35 34.47±4.88</td><td>61.51±6.89</td></tr><tr><td rowspan="3"></td><td></td><td></td><td></td><td></td><td></td><td></td><td>53.54±7.07</td></tr><tr><td>0.1-0.2-0.3-0.4-0.5</td><td>44.36±8.50</td><td>75.03±7.08</td><td>66.50±8.95</td><td>63.40±10.26</td><td>58.51±10.29</td><td>78.96±7.34</td></tr><tr><td>0.2-0.4-0.6-0.8-1.0 0.3-0.6-0.9-1.2-1.5</td><td>30.26±11.22</td><td>56.84±5.10</td><td>67.07±4.40</td><td>55.65±13.74</td><td>47.99±8.48</td><td>61.92±10.42</td></tr><tr><td>Total</td><td></td><td></td><td>13.14±5.58 436.25</td><td>51.81±6.79 586.77</td><td>46.98±9.14 607.87</td><td>51.36±8.39 542.73</td><td>15.23±4.79 729.44</td><td>48.51±9.77 943.09</td></tr></table>

**to the target domain.**

**Results on morphology shift.** For MuJoCo locomotion tasks with morphology shifts, the results and detailed analysis are deferred to Section D.1. The key takeaway is that LoDADA achieves the best score in 13 out of 16 tasks, yielding a 32.7% improvement over the second-best method.

## 5.3 Experiments on Localized Perturbations

In this experiment, we evaluate our localized filtering method under locally perturbed dynamics. Unlike the previous setting with global shifts (e.g., gravity or friction changes that affect transitions uniformly), here the dynamics vary across regions of the state space. This setting is more challenging because the distribution mismatch is heterogeneous and cannot be well addressed by methods that rely on global assumptions, such as DARA (Eysenbach et al., 2021) and IGDF (Wen et al., 2024).

We keep the target domain unchanged and perturb only the source dataset to simulate localized variations. Policies are trained on the perturbed source dataset and evaluated in the unchanged target domain. For the target dataset, we randomly sample 5,000 transitions from D4RL (Fu et al., 2020) without introducing any dynamics shift. For the source dataset, we start from the original D4RL dataset and partition the next-state space into 15 regions using K-means. We then divide the regions into M groups and inject Gaussian noise into state variables, with all samples in the same group sharing the same noise variance. We evaluate performance using the normalized score defined above. We consider all four MuJoCo environments (Ant, Hopper, HalfCheetah, Walker2d) and set $M \in \{ 3 , 5 \}$ . When $M = 3 ,$ the noise variances are {0.1, 0.5, 2.0}, {0.2, 1.0, 4.0}, and {0.3, 1.5, 6.0}. When $M = 5 ,$ , the variances are {0.1, 0.2, 0.3, 0.4, 0.5}, {0.2, 0.4, 0.6, 0.8, 1.0}, and {0.3, 0.6, 0.9, 1.2, 1.5}.

As shown in Table 2, LoDADA achieves a total score of 943.09, corresponding to a 29.3% improvement over the second-best approach OTDF and a 55.1% improvement over IQL. Across the 24 evaluation tasks (4 environments $\times   6$ shift levels), LoDADA achieves best (19) or second-best (3) performance in 22 out of 24 tasks. In contrast, DARA and IGDF often underperform in this setting due to their reliance on global mismatch assumptions. **These results demonstrate that LoDADA is particularly effective under localized perturbations, where cluster-aware filtering becomes more beneficial than under global shifts.**

Table 3: Performance comparison on AntMaze tasks under the diverse source dataset with dynamics shifts in the map. Source domains remain unchanged; target domains are shifted. We report normalized targetdomain scores (mean s std over five seeds) with the mean of 50 episodes. Best and second-best scores are ´ highlighted in green and blue, respectively.

<table><tr><td>Env</td><td>Shift Level</td><td>BOSA</td><td>DARA</td><td>IQL</td><td>IGDF</td><td>OTDF</td><td>Ours</td></tr><tr><td rowspan="6">Antmaze Medium</td><td></td><td> $4 3 . 6 \pm 1 1 . 2$ </td><td> $5 3 . 6 \pm 9 . 9$ </td><td>76.5±8.4</td><td> $6 0 . 4 \pm 9 . 1$ </td><td> $5 1 . 6 \pm 1 0 . 5 3$ </td><td> $\left[ 6 6 . 8 \pm 4 . 6 \right]$ </td></tr><tr><td></td><td> $2 2 . 4 \pm 5 . 5$ </td><td> $3 3 . 6 \pm 3 . 3$ </td><td> $\overline { { 5 2 . 8 \pm 7 . 9 } }$ </td><td> $4 5 . 2 \pm 7 . 8$ </td><td> $\boxed { 5 6 . 4 \pm 4 . 3 4 }$ </td><td>69.2±8.9</td></tr><tr><td></td><td> $3 9 . 6 \pm 1 1 . 5$ </td><td> $5 0 . 8 \pm 3 . 0$ </td><td> $5 7 . 6 \pm 7 . 7$ </td><td> $6 5 . 2 \pm 6 . 6$ </td><td> $7 1 . 6 { \pm } 5 . 9 0$ </td><td> $7 3 . 2 \pm 7 . 3$ </td></tr><tr><td></td><td> $4 0 . 0 \pm 3 . 2$ </td><td> $4 8 . 8 \pm 8 . 3$ </td><td> $5 8 . 4 \pm 4 . 8$ </td><td> $\left[ 6 0 . 4 \pm 6 . 2 \right]$ </td><td> $\overline { { 5 2 . 4 \pm 8 . 5 3 } }$ </td><td> $6 5 . 2 \pm 5 . 9$ </td></tr><tr><td>123456</td><td> $2 1 . 2 \pm 7 . 6$ </td><td> $4 1 . 6 \pm 1 2 . 7$ </td><td>66.4±8.3</td><td> $\overline { { 5 6 . 8 \pm 7 . 6 } }$ </td><td> $5 7 . 2 \pm 7 . 1 6$ </td><td> $6 6 . 8 { \pm } 4 . 8$ </td></tr><tr><td></td><td> $2 4 . 8 \pm 1 4 . 0$ </td><td> $5 9 . 2 \pm 1 2 . 4$ </td><td> $\overline { { 7 2 . 4 \pm 1 0 . 7 } }$ </td><td>73.6 ± 1.7</td><td> $6 5 . 2 \pm 9 . 8 6$ </td><td>75.2±6.7</td></tr><tr><td>Total</td><td></td><td>191.6</td><td>287.6</td><td>384.1</td><td>361.6</td><td>354.4</td><td>416.4</td></tr></table>

## 5.4 Results on Antmaze

In this section, we present results on the navigation tasks described in Section 5.1. We compare LoDADA with baseline methods on the medium-sized AntMaze setting using the diverse source dataset across six target environments. The results are summarized in Table 3. As shown in Table 3, LoDADA consistently outperforms the baselines on the AntMaze-medium benchmark with the diverse dataset. Overall, LoDADA achieves the highest total score of 416.4, corresponding to an 8.4% improvement over the second-best method. LoDADA also achieves the best performance on 5 out of 6 maps and the second-best score on the remaining map. **These results demonstrate that LoDADA generalizes beyond locomotion tasks and achieves strong performance on navigation problems.**

In structured map environments, our localized filtering strategy effectively retains source transitions that are closer to the target transitions. Specifically, LoDADA only keep the source transitions that have similar map positions in state space with the transition in the target dataset. In contrast, prior methods such as DARA and IGDF often fail to preserve these informative transitions, limiting their effectiveness. Results using the play dataset are reported in Section D.2 in Table 9.

## 5.5 Ablation study

In this section, we conduct several ablation studies to gain deeper insight into LoDADA and the effect of key hyperparameters in locomotion tasks. For demonstration, we study sensitivity in the Hopper environment in gravity shift with four shift levels (0.1, 0.5, 2.0, 5.0), focusing on the number of clusters K and the policy-regularization weight λ.

**Number of clusters** K. K controls the level of locality of the state space partition used in our clusteraware filtering mechanism. A smaller K induces coarser clusters, which may merge heterogeneous transition dynamics, while a large K can lead to overly fine partitions with insufficient samples per cluster. To study this trade-off, we sweep $K \in \{ 1 0 , 3 0 , 5 0 , 1 0 0 \}$ and run LoDADA in the hopper-gravity environment with medium-level source and target datasets. As shown in Figure 2a, performance degrades when K is either too small $( e . g . , 1 0 )$ or too large (e.g., 100), while intermediate values achieve consistently better results. **These results indicate that a moderate level of locality is critical for effective cluster-aware filtering, balancing dynamics homogeneity and data sufficiency.** As a result, we set $K = 3 0$ or 50 in all of our experiments.

![](images/page_11_chart_1.jpg)

(a) Ablation study on K.

![](images/page_11_chart_3.jpg)

(b) Ablation study on λ.

Figure 2: Parameter sensitivity study.

**Policy regularization weight** λ. λ controls the strength of the regularization term in policy optimization, which encourages the learned policy to stay close to the target behavior policy. A larger λ enforces stronger regularization, potentially restricting policy improvement, while a smaller λ allows more aggressive policy updates but may incur instability or overfitting to imperfect filtered data. To study this trade-off, we sweep $\lambda \in \{ 0 , 0 . 1 , 0 . 5 , 1 . 0 \}$ and run LoDADA in the hopper-gravity environment with medium-level source and target datasets. Results shown in Figure 2b demonstrate that diminishing the role of dataset regularization $( i . e . ,   \lambda   =   0 )$ leads to poor performance. LoDADA is sensitive to the choice of λ and the best λ can vary for different tasks (e.g., 0.1 for hopper-gravity-0.1 and 1.0 for hopper-gravity-0.5). However, as shown in Figure 2b, **choosing** $\lambda = 0 . 5$ **s**erves as a generally effective default policy regularization weight across **different settings in MuJoCo.**

## 6 Conclusion

In this work, we studied off-dynamics offline RL through a localized dynamics-aware data filtering method. We provided a theoretical performance bound that motivates us to perform data filtering from a local perspective and introduce a dataset regularization term to encourage the learned policy to align with the target behavior. Building on this insight, we proposed LoDADA and conducted extensive experiments under various types and levels of both global and local dynamics shifts. Experiment results demonstrate that LoDADA outperforms existing baselines across a wide range of tasks, with particularly strong gains under local perturbed dynamics. Future works include exploring the effectiveness of LoDADA in real-world environments, and exploring more principled clustering mechanisms to better capture fine-grained state-action structures.

## Impact Statement

This paper aims to advance research in off-dynamics offline reinforcement learning. By enabling effective policy learning under dynamics mismatch using limited target-domain data, our approach has the potential to reduce the need for extensive data collection in real-world environments. This is particularly beneficial in safety critical or costly scenarios such as robotics, autonomous systems, and healthcare treatment, where collecting data under new dynamics may be unsafe, expensive, or impractical. We do not have any significant negative societal impacts arising from this work.

## A Proof of the Main Theoretical Results

## A.1 Proof of Theorem 4.1

Proof of Theorem 4.1. This proof is similar to that of Theorem 4.3 in Lyu et al. (2024a). However, we derive this result by calculating the KL divergence between the source representation distribution and the target representation distribution, rather than vice versa. This is because our proposed method LoDADA requires characterizing the distance between the policy learned from the filtered source data and the target optimal policy, as demonstrated in Theorem 4.2. Due to the asymmetry of KL divergence, we reproduce the proof here for the completeness of our work.

We would like to establish a connection between the representation deviations in the two domains and the dynamics discrepancies between the two domains. To achieve this, we introduce the concept of mutual information:

$$
\begin{aligned} h(z; s_{\mathrm{sec}}^{\prime}, s_{\mathrm{tan}}^{\prime}) &= I(z; s_{\mathrm{sec}}^{\prime}) - I(z; s_{\mathrm{tan}}^{\prime}) \\ &= \int_{\mathcal{Z}} \int_{\mathcal{S}} P(z, s_{\mathrm{sec}}^{\prime}) \log \frac{P(z, s_{\mathrm{sec}}^{\prime})}{P(z) P(s_{\mathrm{sec}}^{\prime})} d z d s_{\mathrm{sec}}^{\prime} - \int_{\mathcal{Z}} \int_{\mathcal{S}} P(z, s_{\mathrm{tan}}^{\prime}) \log \frac{P(z, s_{\mathrm{tan}}^{\prime})}{P(z) P(s_{\mathrm{tan}}^{\prime})} d z d s_{\mathrm{tan}}^{\prime} \\ &= \int_{\mathcal{Z}} \int_{\mathcal{S}} P(z, s_{\mathrm{sec}}^{\prime}) \log \frac{P(z | s_{\mathrm{sec}}^{\prime})}{P(z)} d z d s_{\mathrm{sec}}^{\prime} - \int_{\mathcal{Z}} \int_{\mathcal{S}} P(z, s_{\mathrm{tan}}^{\prime}) \log \frac{P(z | s_{\mathrm{tan}}^{\prime})}{P(z)} d z d s_{\mathrm{tan}}^{\prime} \\ &= \int_{\mathcal{Z}} \int_{\mathcal{S}} \int_{\mathcal{S}} P(z, s_{\mathrm{sec}}^{\prime}, s_{\mathrm{sec}}^{\prime}) \log \frac{P(z | s_{\mathrm{sec}}^{\prime})}{P(z)} d z d s_{\mathrm{sec}}^{\prime} d s_{\mathrm{tan}}^{\prime} \\ & \quad - \int_{\mathcal{Z}} \int_{\mathcal{S}} \int_{\mathcal{S}} P(z, s_{\mathrm{sec}}^{\prime}, s_{\mathrm{sec}}^{\prime \prime}) \log \frac{P(z | s_{\mathrm{ac}}^{\prime})}{P(z)} d z d s_{\mathrm{sec}}^{\prime \prime} d s_{\mathrm{ac}}^{\prime \prime} \\ &= \int_{\mathcal{Z}} \int_{\mathcal{S}} \int_{\mathcal{S}} P(z, s_{\mathrm{sec}}^{\prime}, s_{\mathrm{tan}}^{\prime \prime}) \log \frac{P(z | s_{\mathrm{sec}}^{\prime \prime})}{P(z | s_{\mathrm{ac}}^{\prime \prime})} d z d s_{\mathrm{sec}}^{\prime \prime} d s_{\mathrm{tan}}^{\prime \prime} \\ &= D_{\mathrm{KL}}(P(z | s_{\mathrm{sec}}^{\prime})| P(z | s_{\mathrm{tan}}^{\prime \prime})). \end{aligned}
$$

Note that the definition of the KL-divergence already involves expectations over $s _ { \mathrm { s r c } } ^ { \prime }$ and $s _ { \mathrm { t a r } } ^ { \prime }$ . While one can also write $\mathbb { E } _ { s _ { \mathrm { s r c } } ^ { \prime } , s _ { \mathrm { t a r } } ^ { \prime } } \left[ D _ { \mathrm { K L } } \left( P \left( z | s _ { \mathrm { s r c } } ^ { \prime } \right) \| P \left( z | s _ { \mathrm { t a r } } ^ { \prime } \right) \right) \right]$ and it should not affect the result. At the same time, we also have

$$
\begin{aligned} { h \left( z ; s _ { \operatorname { s r c } } ^ { \prime } , s _ { \operatorname { t a r } } ^ { \prime } \right) } & { { } = I \left( z ; s _ { \operatorname { s r c } } ^ { \prime } \right) - I \left( z ; s _ { \operatorname { t a r } } ^ { \prime } \right) } \\ { } & { { } = \int _ { \mathcal { Z } } \int _ { \mathcal { S } } P \left( z , s _ { \operatorname { s r c } } ^ { \prime } \right) \operatorname { l o g } \frac { P \left( z , s _ { \operatorname { s r c } } ^ { \prime } \right) } { P ( z ) P \left( s _ { \operatorname { s r c } } ^ { \prime } \right) } \mathop { } \mathopen { } { d } z \mathop { } \mathopen { } { d } s _ { \operatorname { s r c } } ^ { \prime } - \int _ { \mathcal { Z } } \int _ { \mathcal { S } } P \left( z , s _ { \operatorname { t a r } } ^ { \prime } \right) \operatorname { l o g } \frac { P \left( z , s _ { \operatorname { t a r } } ^ { \prime } \right) } { P \left( z \right) P \left( s _ { \operatorname { t a r } } ^ { \prime } \right) } \mathop { } \mathopen { } { d } z \mathop { } \mathopen { } { d } s _ { \operatorname { t a r } } ^ { \prime } } \\ { } & { { } = \int _ { \mathcal { Z } } \int _ { \mathcal { S } } P \left( z , s _ { \operatorname { s r c } } ^ { \prime } \right) \operatorname { l o g } \frac { P \left( s _ { \operatorname { s r c } } ^ { \prime } \right) z } { P \left( s _ { \operatorname { s r c } } ^ { \prime } \right) } \mathop { } \mathopen { } { d } z \mathop { } \mathopen { } { d } s _ { \operatorname { s r c } } ^ { \prime } - \int _ { \mathcal { Z } } \int _ { \mathcal { S } } P \left( z , s _ { \operatorname { t a r } } ^ { \prime } \right) \operatorname { l o g } \frac { P \left( s _ { \operatorname { t a r } } ^ { \prime } \right) z } { P \left( s _ { \operatorname { t a r } } ^ { \prime } \right) } \mathop { } \mathopen { } { d } z \mathop { } \mathopen { } { d } s _ { \operatorname { t a r } } ^ { \prime } } \\ \end{aligned}
$$

$$
\begin{align*}& = \int_{\mathcal{Z}} \int_{\mathcal{S}} \int_{\mathcal{S}} P \left( z, s_{\mathrm{src}}^{\prime}, s_{\mathrm{tar}}^{\prime} \right) \log \frac{P \left( s_{\mathrm{src}}^{\prime} | z \right)}{P \left( s_{\mathrm{src}}^{\prime} \right)}   dz   ds_{\mathrm{src}}^{\prime}   ds_{\mathrm{tar}}^{\prime} \\& \quad - \int_{\mathcal{Z}} \int_{\mathcal{S}} \int_{\mathcal{S}} P \left( z, s_{\mathrm{tar}}^{\prime}, s_{\mathrm{src}}^{\prime} \right) \log \frac{P \left( s_{\mathrm{tar}}^{\prime} | z \right)}{P \left( s_{\mathrm{tsr}}^{\prime} \right)}   dz   ds_{\mathrm{tar}}^{\prime}   ds_{\mathrm{src}}^{\prime} \\& = \int_{\mathcal{Z}} \int_{\mathcal{S}} \int_{\mathcal{S}} P \left( z, s_{\mathrm{src}}^{\prime}, s_{\mathrm{tar}}^{\prime} \right) \log \frac{P \left( s_{\mathrm{src}}^{\prime} | z \right)}{P \left( s_{\mathrm{tsr}}^{\prime} | z \right)}   dz   ds_{\mathrm{src}}^{\prime}   ds_{\mathrm{tar}}^{\prime} \\& \quad - \int_{\mathcal{S}} P \left( s_{\mathrm{src}}^{\prime} \right) \log P \left( s_{\mathrm{src}}^{\prime} \right)   ds_{\mathrm{src}}^{\prime} + \int_{\mathcal{S}} P \left( s_{\mathrm{tar}}^{\prime} \right) \log P \left( s_{\mathrm{tar}}^{\prime} \right)   ds_{\mathrm{tar}}^{\prime} \\& = D_{\mathrm{KL}} \left( P \left( s_{\mathrm{src}}^{\prime} | z \right) \parallel P \left( s_{\mathrm{tar}}^{\prime} | z \right) \right) + \mathbb{H} \left( s_{\mathrm{src}}^{\prime} \right) - \mathbb{H} \left( s_{\mathrm{tar}}^{\prime} \right).\end{align*}
$$

One can see that the defined function is also connected to the dynamics discrepancy term

$D _ { \mathrm { K L } } \left( P \left( s _ { \mathrm { s r c } } ^ { \prime } | z \right) \parallel P \left( s _ { \mathrm { t a r } } ^ { \prime } | z \right) \right)$ and two entropy terms. Nevertheless, we observe that the source domain and the target domain are specified and fixed, and their state distributions are also fixed, indicating that the entropy terms are constants. So in the end we have

$$
\underbrace { D _ { \mathrm { K L } } \left( P \left( z | s _ { \mathrm { s c } } ^ { \prime } \right) \| P \left( z | s _ { \mathrm { t u r } } ^ { \prime } \right) \right) } _ { \mathrm { r e p e s e n t u i o n \; d e v i a t i o n } } = \underbrace { D _ { \mathrm { K L } } \left( P \left( s _ { \mathrm { s c } } ^ { \prime } \left| z \right) \| P \left( s _ { \mathrm { t u r } } ^ { \prime } | z \right) \right) \right. } _ { \mathrm { d y n a m i c s \; d e v i a t i o n } } + \underbrace { \mathbb { H } \left( s _ { \mathrm { s c } } ^ { \prime } \right) - \mathbb { H } \left( s _ { \mathrm { t u r } } ^ { \prime } \right) } _ { \mathrm { c o n s t a n t s } } .
$$

This completes the proof.

## A.2 Proof of Theorem 4.2

Proof of Theorem 4.2. For simplicity, denote $\begin{array} { r } { \tilde { r }   =   \sum \gamma ^ { t } r \left( s _ { t } , a _ { t } \right) } \end{array}$ . Since It is infeasible to directly interact an online policy $\pi ^ { * }$ with an offline policy $\hat { \pi } _ { \tilde { D } _ { s r c } } ^ { * }$ <sup>in</sup> different domains, we introduce $\pi _ { \mathrm { s r c } } ^ { * }   \in   \Pi _ { \mathrm { n o   e x p l o i t } }$ that maximizes the reward in the filtered source domain. Then we have

$$
\begin{aligned} { \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \tilde { \pi } _ { D _ { { s r c } } } ^ { * } } ( \tilde { r } ) } & { { } = \underbrace { \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi ^ { * } } ( \tilde { r } ) } _ { ( a ) } + \underbrace { \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi _ { \mathsf { I } \mathsf { w } } ^ { * } } ( \tilde { r } ) } _ { ( b ) } } \\ { } & { { } + \underbrace { \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi _ { \mathsf { I } \mathsf { w } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi _ { D _ { { t a r } } } ^ { * } } ( \tilde { r } ) } _ { ( c ) } + \underbrace { \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \pi _ { D _ { { t a r } } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I } \mathsf { w } } , \tilde { \pi } _ { D _ { { s r c } } } ^ { * } } ( \tilde { r } ) } _ { ( d ) } . } \\ \end{aligned}
$$

First note that term (b) is 0 because $\pi _ { \mathrm { s r c } } ^ { * }$ is the optimal policy in the filtered source domain, which should be identical to the target domain, meaning $\pi _ { \mathrm { s r c } } ^ { * }$ is almost the same as $\pi ^ { * }$ and they should achieve the same reward in the same domain. Term (a) is bounded above by $2 R _ { \mathrm { m a x } } \sqrt { 1 - e ^ { B - \epsilon } }$ by Assumption 1. To bound term (c), we first need the following result by applying Lemma 1:

$$
\mathbb { E } _ { P _ { \mathsf { s c } } , \pi _ { \mathsf { a r c } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { u r } } , \pi ^ { * } } ( \tilde { r } ) \leq \mathbb { E } _ { P _ { \mathsf { s c } } , \pi _ { \mathsf { a r c } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { u r } } , \pi _ { \mathsf { a r c } } ^ { * } } ( \tilde { r } ) \leq 2 R _ { \operatorname* { m a x } } \sqrt { 1 - e ^ { B - \epsilon } } .
$$

Next we can use this and the performance bound of usual offline RL algorithm to find a bound for term (c):

$$
\mathbb { E } _ { P _ { \mathsf { m v } } , \pi _ { \mathsf { m v } } ^ { * } } ( \tilde { r } ) \leq 2 R _ { \operatorname* { m a x } } \sqrt { 1 - e ^ { B - \epsilon } } + \mathbb { E } _ { P _ { \mathsf { m v } } , \pi ^ { * } } ( \tilde { r } ) \leq 2 R _ { \operatorname* { m a x } } \sqrt { 1 - e ^ { B - \epsilon } } + C + \mathbb { E } _ { P _ { \mathsf { m v } } , \pi _ { D _ { t a r } } ^ { * } } ( \tilde { r } ) .
$$

Rearrange the terms can we find the upper bound for term (c). Finally we will deal with term (d):

$$
( d ) = \underbrace { \mathbb { E } _ { P _ { \mathsf { I w } } , \pi _ { D _ { { t a r } } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I w } } , \pi _ { D _ { { t a r } } } ^ { * } } ( \tilde { r } ) } _ { I _ { 1 } } + \underbrace { \mathbb { E } _ { P _ { \mathsf { I w } } , \pi _ { D _ { { t a r } } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I w } } , \tilde { \pi } _ { D _ { { s r c } } } ^ { * } } ( \tilde { r } ) } _ { I _ { 2 } } + \underbrace { \mathbb { E } _ { P _ { \mathsf { I w } } , \tilde { \pi } _ { D _ { { s r c } } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathsf { I w } } , \tilde { \pi } _ { D _ { { s r c } } } ^ { * } } ( \tilde { r } ) } _ { I _ { 3 } } .
$$

We bound $I _ { 2 }$ by applying Lemma 3:

$$
\begin{aligned} { I _ { 2 } } & { { } \leq \left| \mathbb { E } _ { P _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } \hat { \pi } _ { D _ { { t a r } } } ^ { + } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } \pi _ { D _ { { t a r } } } ^ { + } } ( \tilde { r } ) \right| } \\ { } & { { } = \left| \frac { 1 } { 1 - \gamma } \mathbb { E } _ { \rho _ { \mathcal { M } _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } ^ { + } } ^ { + } ( s , a ) , s ^ { \prime } \sim P _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } } \Big [ \mathbb { E } _ { a ^ { \prime } \sim \hat { \pi } _ { D _ { { t a r } } } ^ { + } } \Big [ Q _ { \mathcal { M } _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } } ^ { \pi _ { D _ { { t a r } } } ^ { + } } \left( s ^ { \prime } , a ^ { \prime } \right) \Big ] - \mathbb { E } _ { a ^ { \prime } \sim \pi _ { D _ { { t a r } } } ^ { + } } \Big [ Q _ { \mathcal { M } _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } } ^ { \pi _ { D _ { { t a r } } } ^ { + } } \left( s ^ { \prime } , a ^ { \prime } \right) \Big ] \Big ] \right| } \\ { } & { { } = \frac { 1 } { 1 - \gamma } \mathbb { E } _ { \rho _ { \mathcal { M } _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } ^ { + } } ^ { + } ( s , a ) , s ^ { \prime } \sim P _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } } \Bigg | \sum _ { a ^ { \prime } \in \mathcal { A } } \Big ( \hat { \pi } _ { D _ { { t a r } } } ^ { + } ( a ^ { \prime } | s ^ { \prime } ) - \pi _ { D _ { { t a r } } } ^ { + } ( a ^ { \prime } | s ^ { \prime } ) \Big ) Q _ { \mathcal { M } _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } } ^ { \pi _ { D _ { { t a r } } } ^ { + } } \left( s ^ { \prime } , a ^ { \prime } \right) \Bigg | } \\ { } & { { } \leq \frac { R _ { \operatorname* { m a x } } } { 1 - \gamma } \mathbb { E } _ { \rho _ { \mathcal { M } _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } } ^ { + } ( s , a ) , s ^ { \prime } \sim P _ { \mathbf { o } _ { \mathbf { \hat { \pi } } } } } \Big | \sum _ { a ^ { \prime } \in \mathcal { A } } \Big ( \hat { \pi \end{aligned}
$$

We bound $I _ { 1 }$ by applying Lemma $2 ;$

$$
\begin{aligned} { I _ { 1 } } & { { } \leq \left| \mathbb { E } _ { P _ { \operatorname { s c } } , \pi _ { D _ { \operatorname { t a r } } } ^ { * } } ( \tilde { r } ) - \mathbb { E } _ { P _ { \operatorname { t a r } } \left( \tilde { r } \right) } ( \tilde { r } ) \right| } \\ { } & { { } = \left| \frac { \gamma } { 1 - \gamma } \mathbb { E } _ { \pi _ { \mathcal { M } _ { \operatorname { t a r } } } ^ { * } } ( s , a ) \left[ \mathbb { E } _ { s ^ { \prime } \sim P _ { \operatorname { s c } } } \left[ V _ { \mathcal { M } _ { \operatorname { t a r } } } ^ { \pi _ { D _ { \operatorname { t a r } } } ^ { * } } \left( s ^ { \prime } \right) \right] - \mathbb { E } _ { s ^ { \prime } \sim P _ { \operatorname { t a r } } } \left[ V _ { \mathcal { M } _ { \operatorname { t a r } } } ^ { \pi _ { D _ { \operatorname { t a r } } } ^ { * } } \left( s ^ { \prime } \right) \right] \right] \right| } \\ { } & { { } = \left| \frac { \gamma } { 1 - \gamma } \mathbb { E } _ { \pi _ { \mathcal { M } _ { \operatorname { t a r } } } ^ { * } ( s , a ) } \left[ \int _ { S } \left( P _ { \mathcal { M } _ { \operatorname { s c } } } \left( s ^ { \prime } \mid s , a \right) - P _ { \mathcal { M } _ { \operatorname { t a r } } } \left( s ^ { \prime } \mid s , a \right) \right) V _ { \mathcal { M } _ { \operatorname { t a r } } } ^ { \pi _ { D _ { \operatorname { t a r } } } ^ { * } } \left( s ^ { \prime } \right) d s ^ { \prime } \right] \right| } \\ { } & { { } \leq \frac { \gamma } { 1 - \gamma } \mathbb { E } _ { \pi _ { \mathcal { M } _ { \operatorname { t a r } } } ^ { * } ( s , a ) } \left[ \iint _ { S } \left( P _ { \mathcal { M } _ { \operatorname { s c } } } \left( s ^ { \prime } \mid s , a \right) - P _ { \mathcal { M } _ { \operatorname { t a r } } } \left( s ^ { \prime } \mid s , a \right) \right) \Bigg | \times \left| V _ { \mathcal { M } _ { \operatorname { t a r } } } ^ { \pi _ { D _ { \operatorname { t a r } } } ^ { * } } \left( s ^ { \prime } \right) \right| d s ^ { \prime } \right] } \\ { } & { { } \leq \frac { 2 \gamma } { 1 - \gamma } P _ { \operatorname { R a x } } \left[ P _ { \operatorname { T V } } \left( P _ { \mathcal { M } _ { \operatorname { s c } } } ( \cdot \mid s , a ) \| P _ { \mathcal { M } _ { \operatorname { t a r } } } ( \cdot \mid s , a ) \right) \right] } \\ { } & { { } \leq \frac { 2 \gamma } { 1 - \gamma } R _ { \operatorname { R a x } } \sqrt { 1 - \end{aligned}
$$

Similarly for $I _ { 3 } ,$ we get the same upper bound. Combining all bounds together, we get the desired result.

## B Useful Lemmas

**Lemma 1.** Let $R _ { m a x }$ be the maximum (entropy-regularized) return of any trajectory. Then the following inequality holds:

$$
\left| \mathbb { E } _ { \pi , P _ { \mathsf { P r } } } \left[ \sum \gamma ^ { t } r \left( s _ { t } , a _ { t } \right) \right] - \mathbb { E } _ { \pi , P _ { \mathsf { M r } } } \left[ \sum \gamma ^ { t } r \left( s _ { t } , a _ { t } \right) \right] \right| \leq 2 R _ { \operatorname* { m a x } } \sqrt { 1 - e ^ { B - \epsilon } } .
$$

Note that the original result from Eysenbach et al. (2021) was derived within a policy class, $\Pi _ { \mathrm { n o \: e x p l o i t } } ,$ which is defined to be set of policies that have constrained dynamics discrepancy. Since in our case we assume the KL divergence between the source and target dynamics is bounded by $\epsilon - B .$ , the above result is not restricted to the policy class $\Pi _ { \mathrm { n o \: e x p l o i t } }$ anymore.

Proof. This proof is similar to that of Lemma B.2 in Eysenbach et al. (2021), and the only difference is that we use B-H bound for TV distance instead of Pinsker’s inequality in the last step. We repeat the proof here for readers’ reference. We know $z   =   f ( s , a )$ is injective, and apply Holder’s inequality and BretagnolleHuber bound, which is never worse than Pinsker’s inequality (Canonne, 2022), to obtain the desired result:

$$
\begin{aligned} { | \mathbb { E } _ { P _ { \mathsf { w } } } [ \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) ] - \mathbb { E } _ { P _ { \mathsf { w } } } [ \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) ] | } & { { } = | \sum _ { \tau } ( P _ { \mathsf { w } \varepsilon } ( \tau ) - P _ { \mathsf { w } \varepsilon } ( \tau ) ) ( \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) ) | } \\ { } & { { } \leq \| \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) \| _ { \infty } \cdot \| P _ { \mathsf { w } \varepsilon } ( \tau ) - P _ { \mathsf { w } \varepsilon } ( \tau ) \| _ { 1 } } \\ { } & { { } \leq ( \operatorname* { m a x } _ { \tau } \sum \gamma ^ { t } r ( s _ { t } , a _ { t } ) ) \cdot 2 \sqrt { 1 - e ^ { - D _ { \operatorname { K L } } ( P _ { \mathsf { w } } ( \tau ) \| P _ { \mathsf { w } } ( \tau ) ) } } } \\ { } & { { } \leq 2 R _ { \operatorname* { m a x } } \sqrt { 1 - e ^ { B - \epsilon } } . } \\ \end{aligned}
$$

This completes the proof.

**Lemma 2** (Telescoping lemma, Lemma 4.3 from Luo et al. (2019)). . Denote $\mathcal { M } _ { 1 } = ( \mathcal { S } , \mathcal { A } , P _ { 1 } , r , \gamma )$ and $\mathcal { M } _ { 2 } = ( \mathcal { S } , \mathcal { A } , P _ { 2 } , r , \gamma )$ as two MDPs that only differ in their transition dynamics. Then for any policy π, we have

$$
J _ { \mathcal { M } _ { 1 } } ( \pi ) - J _ { \mathcal { M } _ { 2 } } ( \pi ) = \frac { \gamma } { 1 - \gamma } \mathbb { E } _ { \rho _ { \mathcal { M } _ { 1 } } ^ { \pi } ( s , a ) } \left[ \mathbb { E } _ { s ^ { \prime } \sim P _ { 1 } } \left[ V _ { \mathcal { M } _ { 2 } } ^ { \pi } \left( s ^ { \prime } \right) \right] - \mathbb { E } _ { s ^ { \prime } \sim P _ { 2 } } \left[ V _ { \mathcal { M } _ { 2 } } ^ { \pi } \left( s ^ { \prime } \right) \right] \right] .
$$

**Lemma 3.** Denote $\mathcal { M } = ( \mathcal { S } , \mathcal { A } , P , r , \gamma )$ as the underlying MDP. Suppose we have two policies $\pi _ { 1 } , \pi _ { 2 } ,$ then the performance difference of these policies in the MDP gives:

$$
J _ { \mathcal { M } } \left( \pi _ { 1 } \right) - J _ { \mathcal { M } } \left( \pi _ { 2 } \right) = \frac { 1 } { 1 - \gamma } \mathbb { E } _ { \rho _ { \mathcal { M } } ^ { \pi _ { 1 } } \left( s , a \right) , s ^ { \prime } \sim P } \left[ \mathbb { E } _ { a ^ { \prime } \sim \pi _ { 1 } } \left[ Q _ { \mathcal { M } } ^ { \pi _ { 2 } } \left( s ^ { \prime } , a ^ { \prime } \right) \right] - \mathbb { E } _ { a ^ { \prime } \sim \pi _ { 2 } } \left[ Q _ { \mathcal { M } } ^ { \pi _ { 2 } } \left( s ^ { \prime } , a ^ { \prime } \right) \right] \right] .
$$

Proof. This is Lemma B.3 in Lyu et al. (2024a), please check the proof there.

## C Experiment Details

In this section, we provide more details for the experiment settings and hyperparameters in Section 5.

## C.1 Locomotion tasks

In this section, we demonstrate the detailed modification in the MuJoCo xml file to construct the target environment. In the locomotion tasks, we follow the ODRL, providing three dynamics shifts including gravity, friction and morphology shift. In the gravity and friction shift, we consider the shift level with {0.1, 0.5, 2.0, 5.0}. In the morphology shift, we consider the medium and hard level shift.

**Gravity Shift.** Following the ODRL benchmark (Lyu et al., 2024b), we modify the gravity of the environment by editing the gravity attribute. For example, the gravity of the HalfCheetah in the target is modified to 0.5 times the gravity in the source domain with the following code.

```markdown
# gravity
<option gravity="0 0 -4.905" timestep="0.01"/>
```

**Friction Shift.** The friction shift is generated by modifying the friction attribute in the geom elements. The frictional components are adjusted to 0.1, 0.5, 2.0, 5.0 times the frictional components in the source domain, respectively.

**Morphology Shift.** The morphology shift is achieved by modifying the size of specific limbs or torsos of the simulated robot in MuJoCo without altering the state space and action space. Visualizations can be found in Figure 3, Figure 4, Figure 5 and Figure 6.

![](images/page_16_image_4.jpg)

(a) alllegs (M)

![](images/page_16_image_6.jpg)

(b) alllegs (H)

![](images/page_16_image_8.jpg)

(c) halflegs (M)

![](images/page_16_image_10.jpg)

(d) halflegs (H)

Figure 3: Visualization of morphology shift environments for Ant.

![](images/page_16_image_13.jpg)

(a) thigh (M)

![](images/page_16_image_15.jpg)

(b) thigh (H)

![](images/page_16_image_17.jpg)

(c) torso (M)

![](images/page_16_image_19.jpg)

(d) torso (H)

Figure 4: Visualization of morphology shift environments for HalfCheetah.

## C.2 Navigation tasks

In this section, we present the detailed modification in the AntMaze map to construct the target environment. In this setting, we follow the ODRL benchmark and consider the medium size with six different target maps.

![](images/page_17_image_0.jpg)

(a) foot (M)

![](images/page_17_image_2.jpg)

(b) foot (H)

![](images/page_17_image_4.jpg)

(c) torso (M)

![](images/page_17_image_6.jpg)

(d) torso (H)

Figure 5: Visualization of morphology shift environments for Hopper.

![](images/page_17_image_9.jpg)

(a) leg (M)

![](images/page_17_image_11.jpg)

(b) leg (H)

![](images/page_17_image_13.jpg)

(c) torso (M)

![](images/page_17_image_15.jpg)

(d) torso (H)

Figure 6: Visualization of morphology shift environments for Walker2d.

![](images/page_18_image_1.jpg)

(a) antmaze-medium-1

![](images/page_18_image_3.jpg)

(b) antmaze-medium-2

![](images/page_18_image_5.jpg)

(c) antmaze-medium-3

![](images/page_18_image_7.jpg)

(d) antmaze-medium-4

![](images/page_18_image_9.jpg)

(e) antmaze-medium-5

![](images/page_18_image_11.jpg)

(f) antmaze-medium-6

Figure 7: Visualization of the AntMaze map structure. We consider medium size map with 6 different map layouts.

## C.3 Manipulation tasks

In this section, we discuss the detailed modifications in the Adroit environment. In this setting, we follow the ODRL benchmark using the pen and door as the tasks. The pen task is to control the 24-DoF shadow hand robot to twirl a pen, and the door task is to open a door. We consider the two types of dynamics shifts under this environment, denoted as the kinematic shift and the morphology task. We only consider the medium and hard level shift. Visualizations can be found in Figure 8 and Figure 9.

**Kinematic Shift.** The kinematic shift in the Adroit robot hand occurs at all finger joints of the index finger and the thumb. We make constraints on the range of torsos. We use two types of shift levels, denoted as medium and hard level for the kinematic shift.

**Morphology Shift.** The morphology shift in the Adroit robot hand occurs on the fingers. We shrink the sizes of these fingers with the medium and hard levels, which multiply by 0.25 and 0.125 for the size of the

fingers, respectively.

![](images/page_19_image_1.jpg)

(a) broken-joint (M)

![](images/page_19_image_3.jpg)

(b) broken-joint (H)

![](images/page_19_image_5.jpg)

(c) shrink-finger (M)

![](images/page_19_image_7.jpg)

(d) shrink-finger (H)

Figure 8: Visualization of morphology and kinematic shift environments for Adroit Pen.

![](images/page_19_image_10.jpg)

(a) broken-joint (M)

![](images/page_19_image_12.jpg)

(b) broken-joint (H)

![](images/page_19_image_14.jpg)

(c) shrink-finger (M)

![](images/page_19_image_16.jpg)

(d) shrink-finger (H)

Figure 9: Visualization of morphology and kinematic shift environments for Adroit Door.

## C.4 Datasets

Note that we follow D4RL and adopt the normalized score metric to better characterize the agents performance across different tasks. The normalized score in the target domain is defined as:

$$
\mathrm { N S } = \frac { J - J _ { r } } { J _ { e } - J _ { r } } \times 1 0 0 ,
$$

where J denotes the return achieved by the agent in the target domain, and $J _ { r } ,   J _ { e }$ represent the returns obtained by the random and expert policies in the same domain, respectively.

We summarize the reference scores of $J _ { r }$ and $J _ { e }$ under different dynamics shift scenarios in Table 4, Table 5 and Table 6.

## C.5 Technical Details about Baseline Algorithms

In this section, we describe the implementation details of the baseline methods, following the ODRL benchmark (Lyu et al., 2024b). Furthermore, we list the hyperparameter setup used for all methods in Table 7.

Table 4: The referenced minimum and maximum scores for MuJoCo datasets under various dynamics shift scenarios. These reference scores are used to compute normalized performance in the target domain.

| Task Name | Dynamics Shift Type | Reference Min Score (J<sub>r</sub>) | Reference Max Score (J<sub>e</sub>) |
| --- | --- | --- | --- |
| HalfCheetah | Gravity - 0.1 Gravity - 0.5 Gravity - 2.0 Gravity - 5.0 Friction - 0.1 Friction - 0.5 Friction - 2.0 Friction - 5.0 Local | -280.18-280.18-280.18-280.18-280.18-280.18-280.18-280.18-280.18 | 2466.859509.159509.153756.2441696.557357.0711255.9710199.3312135.0 |
| Hopper | Gravity - 0.1 Gravity - 0.5 Gravity - 2.0 Gravity - 5.0 Friction - 0.1 Friction - 0.5 Friction - 2.0 Friction - 5.0 Local | -26.34-26.34-26.34-26.34-26.34-26.34-26.34-26.34-20.272305 | 3234.33234.33234.33234.33234.33234.33234.33234.33234.3 |
| Walker2d | Gravity - 0.1 Gravity - 0.5 Gravity - 2.0 Gravity - 5.0 Friction - 0.1 Friction - 0.5 Friction - 2.0 Friction - 5.0 Local | 10.0810.0810.0810.0810.0810.0810.0810.081.629008 | 2074.905194.715056.453665.393360.184229.355180.044988.844592.3 |
| Ant | Gravity - 0.1 Gravity - 0.5 Gravity - 2.0 Gravity - 5.0 Friction - 0.1 Friction - 0.5 Friction - 2.0 Friction - 5.0 Local | -325.6-325.6-325.6-325.6-325.6-325.6-325.6-325.6-325.6 | 2782.094317.076705.126226.897938.968301.345167.384545.023879.7 |

Table 5: The referenced minimum and maximum scores for AntMaze medium datasets under various dynamics shift scenarios. These reference scores are used to compute normalized performance in the target domain.

| Task Name Dynamics Shift Type | Reference Min Score (J<sub>r</sub>) | Reference Max Score (J<sub>e</sub>) |
| --- | --- | --- |
| 1 | 0.0 | 1.0 |
| 2 | 0.0 | 1.0 |
| 3 | 0.0 | 1.0 |
| AntMaze-medium |  |  |
| 4 | 0.0 | 1.0 |
| 5 | 0.0 | 1.0 |
| 6 | 0.0 | 1.0 |

Table 6: The referenced minimum and maximum scores for Adroit datasets under various dynamics shift scenarios. These reference scores are used to compute normalized performance in the target domain.

| Task Name Dynamics Shift Type | Reference Min Score (J<sub>r</sub>) | Reference Max Score (J<sub>e</sub>) |
| --- | --- | --- |
| broken-joint-medium | -12.17 | 6408.38 |
| broken-joint-hard | -12.17 | 6408.38 |
| shrink-finger-medium | -12.17 | 6408.38 |
| Pen |  |  |
| shrink-finger-hard | -12.17 | 6408.38 |
| broken-joint-medium | -52.34 | 2880.57 |
| broken-joint-hard | -52.34 | 2880.57 |
| shrink-finger-medium | -52.34 | 2880.57 |
| Door |  |  |
| shrink-finger-hard | -52.34 | 2880.57 |

**BOSA (Liu et al., 2024a).** BOSA deals with the OOD state–action pairs through a supported policy optimization and addresses the OOD dynamics issue through a supported value optimization by data filtering. Specifically, the policy is updated by maximizing the following objective function:

$$
\mathcal { L } _ { \mathsf { a c t o r } } = \mathbb { E } _ { s \sim D _ { \mathsf { u c } } \cup D _ { \mathsf { u g } } , a \sim \pi _ { \phi } ( s ) } \big [ Q ( s , a ) \big ] , \quad \mathrm { s . t . } \quad \mathbb { E } _ { s \sim D _ { \mathsf { u c } } \cup D _ { \mathsf { u g } } } \big [ \hat { \pi } _ { \theta _ { \mathsf { o f f i n e } } } ( \pi _ { \phi } ( s ) \mid s ) \big ] > \epsilon .
$$

Here, ϵ is the threshold, $\hat { \pi } _ { \theta _ { \mathrm { o f f i n e } } }$ is the learned policy for the combined offline dataset. The value critic is updated with

$$
\begin{aligned} { \mathcal { L } _ { \mathsf { c r i t i c } } } & { { } = \mathbb { E } _ { ( s , a ) \sim D _ { \mathsf { s c } } } \big [ Q ( s , a ) \big ] } \\ { } & { { } \quad + \mathbb { E } _ { ( s , a , r , s ^ { \prime } ) \sim D _ { \mathsf { s c } } \cup D _ { \mathsf { s g } } , a ^ { \prime } \sim \pi _ { \phi } ( \cdot \mid s ^ { \prime } ) } \Big [ I \left( \hat { p } _ { \mathsf { t g } } ( s ^ { \prime } \mid s , a ) > \epsilon ^ { \prime } \right) \big ( Q _ { \theta _ { i } } ( s , a ) - y \big ) ^ { 2 } \Big ] , } \\ \end{aligned}
$$

where $I ( \cdot )$ is the indicator function, ${ \hat { p } } _ { \mathrm { t r g } } ( s ^ { \prime }   \mid   s , a )   =   :$ argmax $\mathbb { E } _ { ( s , a , s ^ { \prime } ) \sim D _ { \mathsf { t r g } } } \big [ \operatorname { l o g } \hat { p } _ { \mathsf { t r g } } ( s ^ { \prime } \enspace \vert \enspace s , a ) \big ]$ is the estimated target domain dynamics and $\epsilon ^ { \prime }$ is the threshold. The above objective is transformed to a relaxed Lagrangian form for optimization. Both the behavior policy and the dynamics models are modeled by the CVAE. We implement BOSA by following the instructions in the original paper. BOSA is trained for 500K gradient steps in practice by drawing samples from both the source domain dataset and the target domain dataset.

**IQL (Kostrikov et al., 2021).** IQL learns the state value function and state–action value function simultaneously by minimizing the following expectile regression loss function

$$
\mathcal { L } _ { V } = \mathbb { E } _ { ( s , a ) \sim D _ { \mathsf { s r c } } \cup D _ { \mathsf { t r g } } } \big [ L _ { 2 } ^ { \tau } \big ( Q _ { \theta } ( s , a ) - V _ { \psi } ( s ) \big ) \big ] ,
$$

where $L _ { 2 } ^ { \tau } ( u ) = | \tau - I ( u < 0 ) | \| u \| ^ { 2 } ,   I ( \cdot )$ is the indicator function, and θ is the target network parameter. The state–action value function is then updated by

$$
\mathcal { L } _ { Q } = \mathbb { E } _ { ( s , a , r , s ^ { \prime } ) \sim D _ { \operatorname { s c } } \cup D _ { \operatorname { u g } } } \left[ \big ( r ( s , a ) + \gamma V _ { \psi } ( s ^ { \prime } ) - Q _ { \theta } ( s , a ) \big ) ^ { 2 } \right] .
$$

The advantage function is $A ( s , a ) = Q ( s , a ) - V ( s )$ . The policy is optimized by the advantage-weighted behavior cloning

$$
\mathcal { L } _ { \mathsf { a c t o r } } = \mathbb { E } _ { ( s , a ) \sim D _ { \mathsf { s r c } } \cup D _ { \mathsf { t r g } } } \big [ \operatorname { e x p } \big ( \beta \cdot A ( s , a ) \big ) \operatorname { l o g } \pi _ { \phi } ( a \mid s ) \big ] ,
$$

where $\beta$ is the inverse temperature coefficient. We implement IQL by following its official codebase and also train the IQL agent on offline datasets from both domains for 500K gradient steps.

**DARA (Eysenbach et al., 2021).** DARA is the offline version of DARC (Eysenbach et al., 2021). It trains two domain classifiers $q _ { \theta _ { \mathsf { S A S } } } ( \mathsf { t a r g e t } \mid s _ { t } , a _ { t } , s _ { t + 1 } ) , q _ { \theta _ { \mathsf { S A } } } ( \mathsf { t a r g e t } \mid s _ { t } , a _ { t } )$ with the following objectives

$$
\begin{aligned} { \mathcal { L } ( \theta _ { \operatorname { S A S } } ) } & { { } = \mathbb { E } _ { D _ { \mathsf { U w } } } \left[ \operatorname { l o g } q _ { \theta _ { \operatorname { S A S } } } ( \mathsf { t a r g e t } \mid s _ { t } , a _ { t } , s _ { t + 1 } ) \right] + \mathbb { E } _ { D _ { \mathsf { U w } } } \left[ \operatorname { l o g } \left( 1 - q _ { \theta _ { \operatorname { S A S } } } ( \mathsf { t a r g e t } \mid s _ { t } , a _ { t } , s _ { t + 1 } ) \right) \right] , } \\ { \mathcal { L } ( \theta _ { \operatorname { S A } } ) } & { { } = \mathbb { E } _ { D _ { \mathsf { U w } } } \left[ \operatorname { l o g } q _ { \theta _ { \operatorname { S A } } } ( \mathsf { t a r g e t } \mid s _ { t } , a _ { t } ) \right] + \mathbb { E } _ { D _ { \mathsf { u w } } } \left[ \operatorname { l o g } \left( 1 - q _ { \theta _ { \operatorname { S A } } } ( \mathsf { t a r g e t } \mid s _ { t } , a _ { t } ) \right) \right] , } \\ \end{aligned}
$$

to estimate the dynamics gap

$$
\operatorname { l o g } \frac { P _ { \mathcal { M } _ { \operatorname { t a r } } } ( s _ { t + 1 } \mid s _ { t } , a _ { t } ) } { P _ { \mathcal { M } _ { \operatorname { s r c } } } ( s _ { t + 1 } \mid s _ { t } , a _ { t } ) }
$$

between the source domain and the target domain. DARA approximates this term by leveraging the trained classifiers and proposes to modify the source domain rewards as follows

$$
\begin{align*}\hat{r}_{\mathrm{DARA}} &= r - \lambda \times \delta r, \\\delta r(s_t, a_t) &= - \log \frac{q_{\theta_{\mathrm{SAS}}}(\mathrm{target} \mid s_t, a_t, s_{t+1})   q_{\theta_{\mathrm{SA}}}(\mathrm{source} \mid s_t, a_t)}{q_{\theta_{\mathrm{SAS}}}(\mathrm{source} \mid s_t, a_t, s_{t+1})   q_{\theta_{\mathrm{SA}}}(\mathrm{target} \mid s_t, a_t)},\end{align*}
$$

where λ is an important hyperparameter that controls the strength of the reward penalty, which is set to be 0.1 by default. After that, DARA is trained on data from both domains for 500K gradient steps. We implement DARA by following the original paper and clip the reward penalty term to lie in [−10, 10]. We use IQL as the base algorithm for DARA.

**IGDF (Wen et al., 2024).** IGDF captures the dynamics gap between the source domain and the target domain through contrastive learning. It trains a score function $h ( \cdot )$ using $( s , a , s _ { \mathrm { t a r } } ^ { \prime } ) \sim D _ { \mathrm { t a r } }$ from the target domain as positive samples, and mixed transition $( s , a , s _ { \mathrm { s r c } } ^ { \prime } )$ as negative samples, where $( s , a ) \sim D _ { \mathrm { t a r } } ,   s _ { \mathrm { s r c } } ^ { \prime } \sim$ $D _ { \mathrm { s r c } }$ . The score function is optimized via the following contrastive learning objective:

$$
\mathcal { L } _ { \mathsf { c o n t r a s i t i v e } } = - \mathbb { E } _ { ( s , a , s _ { \mathsf { t a r } } ^ { \prime } ) } \mathbb { E } _ { S ^ { \prime - } } \left[ \operatorname { l o g } \frac { h ( s , a , s _ { \mathsf { t a r } } ^ { \prime } ) } { \sum _ { s ^ { \prime } \sim S ^ { \prime - } \cup s _ { \mathsf { t a r } } ^ { \prime } } h ( s , a , s ^ { \prime } ) } \right] ,
$$

where $S ^ { \prime - }$ is a collection of the next states in negative samples. Practically, IGDF adopts two neural networks $\phi ( s , a ) , \psi ( s ^ { \prime } )$ to learn representations of state-action pairs and states, and approximate the score function with a linear parameterization of them:

$$
h ( s , a , s ^ { \prime } ) = \exp \big ( \phi ( s , a ) ^ { \top } \psi ( s ^ { \prime } ) \big ) .
$$

Based on the measured score function, IGDF proposes to filter out source domain data when training value functions:

$$
\mathcal { L } _ { \mathsf { c r i f i c } } = \frac { 1 } { 2 } \mathop { \mathbb { E } _ { D _ { \mathsf { t r } } } } \left[ ( Q _ { \theta } - \mathcal { T } Q _ { \theta } ) ^ { 2 } \right] + \frac { 1 } { 2 } \alpha \cdot h ( s , a , s ^ { \prime } ) \mathop { \mathbb { E } _ { ( s , a , s ^ { \prime } ) \sim D _ { \mathsf { t r } } } } \left[ \mathbf { 1 } \left( h ( s , a , s ^ { \prime } ) > h _ { \xi \% } \right) ( Q _ { \theta } - \mathcal { T } Q _ { \theta } ) ^ { 2 } \right] ,
$$

where $\alpha$ is the importance coefficient for weighting the TD error of the source domain data, and ξ is the data selection ratio akin to that in OTDF. We run IGDF by using its official codebase and use IQL as its backbone.

**OTDF (Lyu et al., 2025).** OTDF performs off-dynamics offline policy adaptation by aligning the transition dynamics of the source and target domains using optimal transport. It first solves the optimal transport problem using

$$
W ( u , u ^ { \prime } ) = \operatorname* { m i n } _ { \mu \in \mathcal { M } } \sum _ { t = 1 } ^ { | D _ { \mathrm { s r c } } | } \sum _ { t ^ { \prime } = 1 } ^ { | D _ { \mathrm { t a r } } | } C ( u _ { t } , u _ { t ^ { \prime } } ^ { \prime } )   \mu _ { t , t ^ { \prime } } ,
$$

given cost function $C .$ Suppose the optimal coupling obtained is $\mu ^ { * }$ , then it defines the deviation between a source domain data point and the target domain dataset as:

$$
d ( u _ { t } ) = - \sum _ { t ^ { \prime } = 1 } ^ { | D _ { \mathrm { t r } } | } C ( u _ { t } , u _ { t ^ { \prime } } ^ { \prime } )   \mu _ { t , t ^ { \prime } } ^ { * } , u _ { t } = ( s _ { t } ^ { \mathrm { s r c } } , a _ { t } ^ { \mathrm { s r c } } , ( s _ { \mathrm { s r c } } ^ { \prime } ) _ { t } ) \sim D _ { \mathrm { s r c } } .
$$

After computing and normalizing d, it trains the value function via

$$
\mathcal { L } _ { Q } = \mathbb { E } _ { ( s , a , s ^ { \prime } ) \sim D _ { \mathsf { U r } } } \Big [ ( Q _ { \theta } - \mathcal { T } Q _ { \theta } ) ^ { 2 } \Big ] + \mathbb { E } _ { ( s , a , s ^ { \prime } ) \sim D _ { \mathsf { u c } } } \Big [ { e x p } ( \hat { d } ) \cdot \mathbf { 1 } ( d > d _ { \xi \% } ) \left( Q _ { \theta } - \mathcal { T } Q _ { \theta } \right) ^ { 2 } \Big ] ,
$$

where $\hat { d }$ is normalized d and $\mathbf { 1 } ( \cdot )$ is the indicator function. It then trains a Conditional Variational Autoencoder (CVAE) using loss function

$$
\mathcal { L } _ { \mathsf { C V A E } } = \mathbb { E } _ { ( s , a ) \sim D _ { \mathsf { U E } } , z \sim E _ { \nu } ( s , a ) } \Big [ ( a - D _ { \varsigma } ( s , z ) ) ^ { 2 } \Big ] + D _ { \mathsf { K L } } \big ( E _ { \nu } ( s , a ) \left\| \right. \mathcal { N } ( 0 , I ) \big ) ,
$$

where $E _ { \nu } ( s , a )$ is the encoder and $D _ { \varsigma } ( s , z )$ is the decoder, to model the target dynamics and generates multiple latent transitions. Finally, they train the policy via

$$
\hat { \mathcal { L } } _ { \pi } = \mathcal { L } _ { \pi } - \beta   \mathbb { E } _ { s \sim D _ { \mathrm { s c } } \cup D _ { \mathrm { t r } } } \Bigg [ \log \Bigg ( \sum _ { i = 1 } ^ { M } \exp \big ( \log \hat { \pi } _ { \mathrm { t a r } } ^ { i } \big ( \pi ( \cdot | s ) | s \big ) \big ) \Bigg ) \Bigg ] ,
$$

where $\hat { \pi } _ { \mathrm { t a r } } ^ { i }$ denotes the i-th constructed Gaussian behavior policy in the target domain. A data selection mechanism filters source samples whose generated transitions closely match the target. We run OTDF using its official codebase.

Table 7: Hyperparameters of LoDADA and baselines.

| Methods | Hyperparameter | Value |
| --- | --- | --- |
| Shared among all methods | Actor network Critic network Learning rate Optimizer Discount factor Replay buffer size Nonlinearity Target update rate Source domain batch size Target domain batch size | (256, 256)(256, 256)3 × 10<sup>-4</sup>Adam0.9910<sup>6</sup>ReLU5 × 10<sup>-3</sup>128128 |
| DARA | Temperature coefficient Maximum log std Minimum log std Classifier network Reward penalty coefficient λ | 0.22-20(256, 256)0.1 |
| BOSA | Temperature coefficient Maximum log std Minimum log std Policy regularization coefficient λ<sub>policy</sub> Transition coefficient λ<sub>transition</sub> Threshold parameter ϵ,ϵ'Value weight ωCVAE ensemble size | 0.22-200.10.1log(0.01)0.11 (behavior), 5 (dynamics) |
| IGDF | Representation dimension Contrastive encoder network Encoder pretraining steps Importance coefficient Data selection ratio ξ | {16, 64}(256, 256)70001.075% |
| OTDF | CVAE training steps CVAE learning rate Number of sampled latents M Gaussian std Cost function Policy coefficient βData selection ratio ξ | 100000.0011√00.1cosine0.580% |
| IQL | Temperature coefficient Maximum log std Minimum log std Inverse temperature βExpectile τ | 0.22-203.00.7 |
| LoDADA | Number of clusters K Diameter threshold Filtering ratio (ξ<sub>1</sub>,ξ<sub>2</sub>,ξ<sub>3</sub>)Input noise std σImportance weight α | {30, 50}{1.5, 5.0}(90%, 80%, 70%)1.01.0 |

## C.6 Technical Details about LoDADA

The LoDADA algorithm (Localized Dynamics-Aware Domain Adaptation), summarized in Algorithm 2, leverages clustering and divergence-based filtering to improve off-dynamics policy learning. First, target domain data are clustered by next-state variables to form clusters, and source samples are assigned to clusters based on proximity to centroids within a diameter threshold. For each cluster, a classifier estimates KL divergence between source and target distributions, and clusters are ranked accordingly. Source samples are then filtered adaptively based on the divergence ranking of their assigned clusters, which are divided into three classes according to their KL divergence: low, medium, and high. Clusters in the low-divergence class, which are most similar to the target dataset, admit the largest proportion $\xi _ { 1 }$ of their source samples; clusters in the medium-divergence class admit a moderate proportion $\xi _ { 2 } ;$ and clusters in the high-divergence classindicating greater dissimilarityadmit only a small fraction $\xi _ { 3 }$

After filtering, each retained source sample is assigned an importance weight derived from its normalized KL estimate, so that samples from more similar clusters have higher influence during training, while samples from less similar clusters are down-weighted. During training, mini-batches from both domains are used to update the value function, compute target values, and optimize the state-action value function with divergence-weighted losses. Finally, the target network is updated, and the policy is optimized on filtered source samples using CVAE, enabling effective adaptation across domains. For the policy regularization weight λ, we find that $\lambda = 0 . 1$ 1 can be used to achieve good performance for all friction experiments, $\lambda = 0 . 5$ for gravity experiments, $\lambda = 1 . 0$ for morphology experiments, and $\lambda \in \{ 0 . 5 , 1 . 0 \}$ for all local perturbation experiments.

In the AntMaze setting, we sweep the number of clusters over {10, 20, 30, 50} and observe that smaller cluster counts consistently yield better performance. We hypothesize that, unlike locomotion tasks in Mu-JoCo environments, the aligned transitions in both the source and target AntMaze environments are concentrated within a small number of clusters (i.e., map position with overlap) induced by the map layout. As a result, using a smaller number of clusters is sufficient and yields better performance. For the policy regularization weight λ, we sweep $\lambda = \{ 0 . 1 , 0 . 5 , 1 . 0 \}$ to achieve the best performance. In the Adroit settings, we follow similar hyperparameters in MuJoCo tasks. We sweep the number of clusters in {30, 50} and the policy regularization weight in $\lambda = \{ 0 . 1 , 1 . 0 \}$

## C.7 Compute Infrastructure

We run the experiment on a single GPU: NVIDIA RTX A5000-24564MiB with 8-CPUs: AMD Ryzen Threadripper 3960X 24-Core. Each experiment requires 12GB RAM and require 20GB available disk space for storage of the data.

## D More Experimental Results

In this section, we provide more experimental results that are omitted from the main text. We present the comprehensive normalized score comparison of LoDADA against other baselines under tasks with morphology shifts.

## D.1 Results under morphology shifts

As shown in Table 8, our method improves the total score to 597.88, yielding a 32.7% improvement over the second best approach OTDF, and a 63% improvement over backbone algorithm IQL. Across the 16

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 LoDADA : Localized Dynamics-Aware Domain Adaptation
1: Input: Source domain data $D _ { s r c } ,$ target domain data $D _ { t a r }$
2: Initialize: Policy $\pi _ { \phi } ,$ value networks $V _ { \psi } , Q _ { \theta } ,$ target $\mathbf { Q }$ function $Q _ { \theta ^ { \prime } }$ , batch size $B ,$ number of clusters $K$
diameter threshold $\delta ,$ critic importance ratio $\alpha .$ , regularization weight $\lambda ,$ filtering ratio $\xi _ { 1 } , \xi _ { 2 } , \xi _ { 3 } ,$ , target
update rate $\eta ,$ CVAE with encoder $E _ { \nu } ( s , a )$ and decoder $D _ { \varsigma } ( s , z )$ , number of sampled latent variables
$M$
3: Train CVAE policy to model the behavior policy in the target domain dataset using
$\mathcal { L } _ { \mathsf { C V A E } } = \mathbb { E } _ { ( s , a ) \sim \mathcal { D } _ { \mathsf { U E } } , z \sim E _ { \nu } ( s , a ) } \big [ \big \| a - D _ { \varsigma } ( s , z ) \big \| _ { 2 } ^ { 2 } + D _ { \operatorname { K L } } \big ( E _ { \nu } ( s , a ) \| \mathcal { N } ( 0 , I ) \big ) \big ]$
4: Cluster $D _ { t a r }$ into $\{ \mathcal { N } ^ { i } \} _ { i = 1 } ^ { K }$ based on $s ^ { \prime } ,$ with centroid $c ^ { i }$ and diameter $d ^ { i }$
5: for each source sample $( s , a , s ^ { \prime } ) \in D _ { s r c }$ do
6: Find nearest centroid $c ^ { i }$ among $\{ \mathcal { N } ^ { i } \} _ { i = 1 } ^ { K }$
7: if dist $\begin{array} { r } { \overline { { \underline { { \mathbf { \ell } } } ( s ^ { \prime } , c ^ { i } ) } } \leq \delta \cdot \frac { 1 } { K } \sum _ { i = 1 } ^ { K } d ^ { i } . } \end{array}$ then
8: Assign $( s , a , s ^ { \prime } )$ to neighborhood $\mathcal { N } ^ { i }$
9: end if
10: end for
11: for $\mathbf { i } \mathbf { = } 1 , 2 . . . , \mathbf { K }$ do
12: Train classifiers $D _ { n } ( z )$ based on Equation (4.1)
13: Calculate cluster estimate of KL divergence $\hat { D } _ { K L } ^ { n }$ based on Equation (4.3)
14: end for
15: Sort $\{ \mathcal { N } ^ { i } \} _ { i = 1 } ^ { K }$ based on $\hat { D } _ { K L } ^ { n }$ from smallest to largest and get $\{ \mathcal { N } ^ { ( j ) } \} _ { j = 1 } ^ { K }$
16: for each neighborhood $\mathcal { N } ^ { ( j ) } , j = 1 , \ldots , K$ do
17: Rank point estimates $\{ d _ { i } ^ { j } \} _ { i = 1 } ^ { | \mathcal { N } _ { 0 } ^ { ( j ) } | }$ of sampled source data
$\begin{array} { r } { \left( 1 , \quad j \leq \lceil K / 3 \rceil , \right. } \end{array}$
18: Admit the top $\xi _ { g ( j ) } \%$ samples, where $g(j)=\begin{cases}2, &amp; \left \lceil K/3 \right \rceil &lt; j \leq \left \lceil 2K/3 \right \rceil\end{cases}$
3, j &gt; ⌈2K/3⌉.
19: end for
20: Normalize point estimate of KL divergence via $\begin{array} { l } { { \hat { d } _ { i } } = \frac { { { d _ { i } } - \operatorname* { m a x } _ { i } { d _ { i } } } } { { \operatorname* { m a x } _ { i } { d _ { i } } - \operatorname* { m i n } _ { i } { d _ { i } } } } , i \in \{ 1 , . . . , | { \tilde { D } _ { s r c } } | \} } \\ \end{array}$
21: for each gradient step do
22: Sample a mini-batch $b _ { \mathrm { s r c } }$ of size $B / 2$ from $\tilde { D } _ { s r c }$ and $b _ { \mathrm { t a r } }$ of size $B / 2$ from $D _ { t a r }$
23: Update the state value function $V _ { \psi }$ via: $\mathcal { L } _ { V } = \mathbb { E } _ { ( s , a ) \sim \tilde { D } _ { s r c } \cup D _ { t a r } } \Big [ L _ { 2 } ^ { \tau } \big ( Q _ { \theta ^ { \prime } } ( s , a ) - V _ { \psi } ( s ) \big ) \Big ]$
24: Compute the target value via: $y = r + \gamma V _ { \psi } ( s ^ { \prime } )$
25: Optimize the state-action value function $Q _ { \theta }$ on $b _ { \mathrm { s r c } } \cup b _ { \mathrm { t a r } }$ via:
$\mathcal { L } _ { Q } = \mathbb { E } _ { D _ { t a r } } [ ( Q _ { \theta } - y ) ^ { 2 } ] + \mathbb { E } _ { ( s , a , s ^ { \prime } , d ) \sim \tilde { D } _ { s r c } } [ \operatorname { e x p } ( - \alpha \cdot \hat { d } _ { i } ) ( Q _ { \theta } - y ) ^ { 2 } ] .$
26: Update the target network via: $\theta ^ { \prime } \leftarrow \eta \theta + ( 1 - \eta ) \theta ^ { \prime }$
27: Decode M actions from the CVAE and construct Gaussian distributions $\{ \hat { \pi } _ { i } ^ { \mathrm { t a r } } ( \cdot \mid s ) \} _ { i = 1 } ^ { M }$
28: Compute the advantage A and optimize the policy $\pi _ { \phi }$ on $b _ { \mathrm { s r c } } \cup b _ { \mathrm { t a r } }$ using
$\mathcal { L } _ { \pi } = \mathbb { E } _ { ( s , a ) \sim \tilde { D } _ { \mathsf { u n } } \cup \mathcal { D } _ { \mathsf { u r } } } \left[ \operatorname { e x p } \left( A \right) \operatorname { l o g } \pi _ { \phi } ( a \mid s ) \right] - \lambda \mathbb { E } _ { s \sim \tilde { D } _ { \mathsf { u n } } \cup \mathcal { D } _ { \mathsf { u r } } } \left[ \operatorname { l o g } \left( \sum _ { i = 1 } ^ { M } \hat { \pi } _ { \mathsf { u n } } ^ { i } \left( \pi _ { \phi } ( \cdot \mid s ) \mid s \right) \right) \right]$
29: end for
</div>

Table 8: Performance comparison on HalfCheetah, Ant, Walker2d, and Hopper environments under morphology shifts across 5 seeds. We use M and H to denote the medium and hard levels of the dynamics shift.

<table><tr><td>Env</td><td>Type</td><td>Level</td><td>BOSA</td><td>IQL</td><td>DARA</td><td>IGDF</td><td>OTDF</td><td>Ours</td></tr><tr><td rowspan="4">HalfCheetah</td><td rowspan="2">morph-thigh</td><td>M</td><td>25.12±4.33</td><td>22.22±1.13</td><td>20.68±2.49</td><td>19.31±4.35</td><td>21.94±6.30</td><td>26.42±3.44</td></tr><tr><td>H</td><td>20.74±3.22</td><td>15.90±1.47</td><td>16.35±0.97</td><td>15.57±2.06</td><td>22.75±2.76</td><td>25.81±5.29</td></tr><tr><td rowspan="2">morph-torso</td><td>M</td><td>0.66±0.90</td><td>1.95±1.69</td><td>1.40±1.66</td><td>1.84±0.37</td><td>3.38±1.30</td><td>9.96±4.07</td></tr><tr><td>H</td><td>16.44±12.82</td><td>30.87±10.00</td><td>29.89±5.88</td><td>28.85±3.89</td><td>26.06±6.00</td><td>23.44±4.82</td></tr><tr><td rowspan="4">Ant</td><td rowspan="2">morph-halflegs</td><td>M</td><td>64.52±7.46</td><td>67.15±4.33</td><td>65.82±5.31</td><td>69.07±5.76</td><td>73.86±0.79</td><td>77.48±0.77</td></tr><tr><td>H</td><td>37.21±6.15</td><td>54.27±5.60</td><td>61.31±5.71</td><td>60.08±2.09</td><td>59.76±9.27</td><td>64.47±4.62</td></tr><tr><td rowspan="2">morph-alllegs</td><td>M</td><td>31.09±7.09</td><td>30.05±7.41</td><td>26.49±4.52</td><td>37.87±17.24</td><td>32.98±4.91</td><td>77.55±3.44</td></tr><tr><td>H</td><td>13.89±1.46</td><td>5.65±3.30</td><td>3.21±3.26</td><td>7.24±1.40</td><td>12.84±2.06</td><td>24.25±0.02</td></tr><tr><td rowspan="4">Walker2d</td><td rowspan="2">morph-torso</td><td>M</td><td>8.63±3.49</td><td>11.44±0.91</td><td>14.80±1.69</td><td>14.16±2.19</td><td>11.47±4.93</td><td>29.67±11.80</td></tr><tr><td>H</td><td>1.93±0.53</td><td>4.78±1.13</td><td>6.86±2.38</td><td>5.38±1.34</td><td>7.05±0.57</td><td>7.76±2.42</td></tr><tr><td rowspan="2">morph-leg</td><td>M</td><td>28.10±8.64</td><td>40.61±4.78</td><td>43.87±6.22</td><td>41.71±10.14</td><td>45.07±10.09</td><td>52.86±8.82</td></tr><tr><td>H</td><td>10.17±1.60</td><td>20.54±5.17</td><td>20.33±3.49</td><td>18.78±3.84</td><td>15.13±3.25</td><td>59.01±1.76</td></tr><tr><td rowspan="4">Hopper</td><td rowspan="2">morph-foot</td><td>M</td><td>12.87±0.09</td><td>25.62±18.89</td><td>20.05±7.32</td><td>14.91±4.52</td><td>22.56±8.65</td><td>13.11±0.05</td></tr><tr><td>H</td><td>9.84±0.17</td><td>10.72±2.84</td><td>25.74±10.70</td><td>18.35±8.08</td><td>66.78±9.79</td><td>67.53±14.03</td></tr><tr><td rowspan="2">morph-torso</td><td>M</td><td>13.43±0.37</td><td>13.66±0.98</td><td>14.70±4.48</td><td>13.06±4.33</td><td>16.84±1.44</td><td>27.81±9.08</td></tr><tr><td>H</td><td>11.28±0.24</td><td>11.30±0.44</td><td>10.82±0.19</td><td>10.66±1.19</td><td>12.23±0.15</td><td>10.75±0.89</td></tr><tr><td>Total</td><td></td><td></td><td>305.92</td><td>366.73</td><td>382.32</td><td>376.84</td><td>450.70</td><td>597.88</td></tr></table>

evaluation tasks (8 environments Œ 2 shift levels), LoDADA achieves best performance in 13 out of 16 tasks. These results indicate that our proposed approach consistently enhances robustness under morphology shifts. Relative to the baseline IQL, our method delivers consistent and significant performance gains across 13 out of 16 tasks.

## D.2 Results on Antmaze with play source dataset

In this section, we present additional experiment results on the AntMaze benchmark using the play source dataset. We follow the same evaluation procedure as in the diverse dataset setting and report normalized target environment performance across 6 AntMaze medium environments.The results are summarized in Table 9. As shown in Table 9, our proposed LoDADA achieves the best overall performance under the play dataset, with a total score of 398.8, outperforming all baseline methods. Compared to the secondbest method, LoDADA improves the total score by 5.3%, demonstrating its robustness under limited state coverage in the source dataset. Our method achieves the best performance on 3 out of 6 target maps and ranks second on 2 additional maps. Specifically, LoDADA performs best on maps {2, 3, 4} and achieves second-best performance on maps {5, 6}.

## D.3 Results on Adroit tasks

We report the performance of our method and baseline approaches on the Adroit manipulation benchmarks in Table 10. As shown in Table 10, our proposed LoDADA consistently outperforms all baseline methods across both the Pen and Door tasks. Overall, LoDADA achieves the highest total score of 402.24, yielding a substantial improvement over the second-best method (OTDF) with a total score of 330.41. This demonstrates the strong robustness of our approach under severe morphology and kinematic mismatches in real-world application. These results indicate that LoDADA generalizes well beyond navigation tasks and achieves strong performance on challenging manipulation benchmarks. By leveraging localized dynamics-

Table 9: Performance comparison on Antmaze tasks under the play offline dataset with dynamics shifts in the map. Source domains remain unchanged; target domains are shifted. We report normalized targetdomain scores (mean s std over five seeds). Best and second-best scores are highlighted in ´ green and blue, respectively.

| Env Shift Level BOSA DARA | IQL | IGDF | OTDF | Ours |
| --- | --- | --- | --- | --- |
| 1 33.6 ± 8.0 52.4 ± 7.8 | 76.4±10.1 | 58.0 ± 12.4 | 56.8 ± 6.87 | 52.8 ± 9.4 |
| 2 25.2 ± 4.6 29.6 ± 6.2 | 46.8 ± 4.1 | 42.4 ± 8.2 | 63.2 ± 7.95 | 67.6±6.7 |
| 3 30.0 ± 8.1 56.4 ± 11.1 | 66.4 ± 6.7 | 64.8 ± 7.0 | 69.6 ± 5.90 | 71.6±3.8 |
| Antmaze Medium |  |  |  |  |
| 4 34.0 ± 8.9 52.8 ± 6.3 | 48.8 ± 6.9 | 58.0 ± 1.4 | 44.8 ± 3.90 | 71.6±6.8 |
| 5 22.8 ± 13.9 34.4 ± 9.3 | 73.6±8.2 | 54.4 ± 6.2 | 55.2 ± 3.03 | 60.8 ± 7.2 |
| 6 12.8 ± 4.8 62.8 ± 3.0 | 66.8 ± 8.1 | 74.8±4.1 | 70.8 ± 5.93 | 74.4 ± 3.0 |
| Total 158.4 288.4 | 378.8 | 352.4 | 360.4 | 398.8 |

Table 10: Performance comparison on the Door and Pen environments under morphology shifts and kinematic shifts across 5 seeds. We use M and H to denote the medium and hard levels of the dynamics shift.

<table><tr><td>Env</td><td>Type</td><td>Level</td><td>BOSA</td><td>IQL</td><td>DARA</td><td>IGDF</td><td>OTDF</td><td>Ours</td></tr><tr><td rowspan="4">Pen</td><td rowspan="2">kin-broken-joint</td><td>M</td><td>42.56±11.31</td><td> $4 5 . 4 6 { \pm } 8 . 5 4$ </td><td> $4 6 . 1 7 { \pm } 6 . 2 6$ </td><td> $5 0 . 7 4 { \pm } 1 1 . 2 0$ </td><td>52.14±6.51</td><td>64.31±11.33</td></tr><tr><td>H</td><td> $1 9 . 3 6 { \pm } 5 . 4 2$ </td><td>_  $\boxed { 2 4 . 0 2 { \pm } 5 . 1 6 }$ </td><td> $2 2 . 4 1 { \pm } 4 . 7 3$ </td><td> $1 8 . 6 2 { \pm } 1 0 . 4 7$ </td><td> $\overline{20.95 \pm 7.23}$ </td><td> $2 8 . 1 6 \pm 1 8 . 0 4$ </td></tr><tr><td rowspan="2">morph-shrink-finger</td><td>M</td><td> $1 0 . 3 3 { \pm } 2 . 7 9$ </td><td> $\overline{15.64{\pm}2.97}$ </td><td> $1 5 . 3 3 { \pm } 2 . 3 9$ </td><td> $1 3 . 1 9 { \pm } 4 . 4 1$ </td><td>18.02±5.64</td><td> $1 9 . 8 8 { \pm } 8 . 0 2$ </td></tr><tr><td>H</td><td> $1 9 . 4 7 { \pm } 5 . 0 1$ </td><td> $1 9 . 4 0 { \pm } 5 . 0 5$ </td><td> $1 8 . 2 4 { \pm } 2 . 5 9$ </td><td> $1 9 . 0 5 { \pm } 3 . 8 7$ </td><td>20.34±2.85</td><td> $3 3 . 0 6 \pm 1 1 . 4 8$ </td></tr><tr><td rowspan="4">Door</td><td rowspan="3">kin-broken-joint</td><td>M</td><td> $2 0 . 6 5 { \pm } 1 0 . 7 2$ </td><td>40.17±7.10</td><td> $3 6 . 8 2 { \pm } 4 . 6 3$ </td><td>37.76±7.02</td><td>39.82±4.75</td><td>55.12±12.50</td></tr><tr><td>H M</td><td> $1 9 . 8 0 { \pm } 1 5 . 6 1$ </td><td> $\overline{52.37{\pm}5.52}$ </td><td> $4 9 . 3 1 { \pm } 5 . 5 3$ </td><td> $5 2 . 6 1 { \pm } 4 . 8 3$ </td><td>58.24±6.37</td><td> $5 9 . 8 1 { \pm } 7 . 2 3$ </td></tr><tr><td></td><td> $4 1 . 0 5 { \pm } 1 5 . 3 6$ </td><td> $5 4 . 8 5 { \pm } 7 . 7 9$ </td><td> $5 4 . 4 9 { \pm } 5 . 8 8$ </td><td> $5 4 . 7 3 { \pm } 5 . 2 8$ </td><td>59.15±4.89</td><td> $7 1 . 4 8 { \pm } 8 . 8 0$ </td></tr><tr><td>morph-shrink-finger</td><td>H</td><td> $3 8 . 9 2 { \pm } 1 8 . 8 5$ </td><td>61.84±4.16</td><td> $5 8 . 9 1 { \pm } 3 . 0 5$ </td><td> $6 1 . 0 7 { \pm } 6 . 8 9$ </td><td> $\overline{61.74{\pm}3.24}$ </td><td> $7 0 . 4 2 { \pm } 4 . 2 6$ </td></tr><tr><td>Total</td><td></td><td></td><td>212.15</td><td>313.75</td><td>301.67</td><td>307.78</td><td>330.41</td><td>402.24</td></tr></table>

aware filtering, our method is able to retain source transitions that align well with the target dynamics, while prior methods relying on global assumption struggle under morphology and kinematic shifts.

## D.4 Time comparison of data filtering methods

To understand what is the merit of LoDADA compared with other filtering methods, we study the runtime for the data filtering process between our method and IGDF (Wen et al., 2024) and OTDF (Lyu et al., 2025). We only compare the runtime of the filtering process instead of the whole training process as all these methods can share the same policy optimization backbone, so the main difference in runtime lies before the training begins. Specifically, we choose ant-gravity-0.5 environment and modify the replay buffer so that it samples without replacement, meaning it will go over the entire dataset per epoch. We fix the batch size to be 32 and number of epochs to be 7000 for fairness. As shown in Table 11, given that the target dataset is fixed, for OTDF, since it computes optimal transport pointwise between source and target datasets, its runtime significantly scales with data size, which makes it data-inefficient especially in real-world scenarios. For IGDF, while its runtime is the least in all three cases, based on results in Table 1 and Table 2, we argue that its performance is the poorest in all three filtering methods, indicating that the efficiency gains come at the cost of substantially degraded policy quality and its filtering mechanism is insufficient to capture reliable transitions under dynamics shifts. This further demonstrates the superiority of our method compared with other filtering methods by balancing model performance and data efficiency.

Table 11: Runtime comparison in Ant-Gravity-0.5 with different numbers of source samples.

| # Sources | IGDF | OTDF | LoDADA |
| --- | --- | --- | --- |
| 1000000 | ∼41.49s | ∼4597.82s | ∼134.62s |
| 100000 | ∼38.71s | ∼628.16s | ∼80.18s |
| 10000 | ∼55.64s | ∼126.39s | ∼72.92s |

## References

ABEL, D., JINNAI, Y., GUO, S. Y., KONIDARIS, G. and LITTMAN, M. (2018). Policy and value transfer in lifelong reinforcement learning. In International conference on machine learning. PMLR. 3

BARDE, P., ROY, J., JEON, W., PINEAU, J., PAL, C. and NOWROUZEZAHRAI, D. (2020). Adversarial soft advantage fitting: Imitation learning without policy optimization. Advances in Neural Information Processing Systems 33 12334–12344. 3

CANONNE, C. L. (2022). A short note on an inequality between kl and tv. arXiv preprint arXiv:2202.07198. 16

CORONATO, A., NAEEM, M., DE PIETRO, G. and PARAGLIOLA, G. (2020). Reinforcement learning for intelligent healthcare applications: A survey. Artificial intelligence in medicine 109 101964. 1

DVURECHENSKY, P., GASNIKOV, A. and KROSHNIN, A. (2018). Computational optimal transport: Complexity by accelerated gradient descent is better than by sinkhorns algorithm. In International conference on machine learning. PMLR. 2

EYSENBACH, B., CHAUDHARI, S., ASAWA, S., LEVINE, S. and SALAKHUTDINOV, R. (2021). Offdynamics reinforcement learning: Training for transfer with domain classifiers. In International Conference on Learning Representations. URL [https://openreview.net/forum?id=eqBwg3AcIAK](https://openreview.net/forum?id=eqBwg3AcIAK) 1, 3, 5, 9, 10, 15, 16, 23

EYSENBACH, B., GUPTA, A., IBARZ, J. and LEVINE, S. (2019). Diversity is all you need: Learning skills without a reward function. In International Conference on Learning Representations. URL [https://openreview.net/forum?id=SJx63jRqFm](https://openreview.net/forum?id=SJx63jRqFm) 3

FU, J., KUMAR, A., NACHUM, O., TUCKER, G. and LEVINE, S. (2020). D4rl: Datasets for deep datadriven reinforcement learning. arXiv preprint arXiv:2004.07219 . 8, 9, 10

GU, J., HE, Y., LIU, Z. and XU, P. (2025). Policy regularized distributionally robust markov decision processes with linear function approximation. arXiv preprint arXiv:2510.14246 . 3

GUO, Y., WANG, Y., SHI, Y., XU, P. and LIU, A. (2024). Off-dynamics reinforcement learning via domain adaptation and reward augmented imitation. In Advances in Neural Information Processing Systems, vol. 37. 2, 3

GUO, Y., YANG, Y., XU, P. and LIU, A. (2026). MOBODY: Model-based off-dynamics offline reinforcement learning. In The Fourteenth International Conference on Learning Representations. URL [https://openreview.net/forum?id=7c0YS3cuno](https://openreview.net/forum?id=7c0YS3cuno) 2, 3

HAARNOJA, T., ZHOU, A., ABBEEL, P. and LEVINE, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In International conference on machine learning. Pmlr. 8, 9

HE, Y., LIU, Z., WANG, W. and XU, P. (2025). Sample complexity of distributionally robust off-dynamics reinforcement learning with online interaction. In Forty-second International Conference on Machine Learning. URL [https://openreview.net/forum?id=pJdMOKqdSV](https://openreview.net/forum?id=pJdMOKqdSV) 1, 3

KAELBLING, L. P., LITTMAN, M. L. and MOORE, A. W. (1996). Reinforcement learning: A survey. Journal of artificial intelligence research 4 237–285. 1

KIRAN, B. R., SOBH, I., TALPAERT, V., MANNION, P., AL SALLAB, A. A., YOGAMANI, S. and PÉREZ, P. (2021). Deep reinforcement learning for autonomous driving: A survey. IEEE transactions on intelligent transportation systems 23 4909–4926. 1

KOSTRIKOV, I., NAIR, A. and LEVINE, S. (2021). Offline reinforcement learning with implicit q-learning. arXiv preprint arXiv:2110.06169 . 3, 7, 9, 23

LEE, J., JEON, W., LEE, B., PINEAU, J. and KIM, K.-E. (2021). Optidice: Offline policy optimization via stationary distribution correction estimation. In International Conference on Machine Learning. PMLR. 3

LEVINE, S., KUMAR, A., TUCKER, G. and FU, J. (2020). Offline reinforcement learning: Tutorial, review, and perspectives on open problems. arXiv preprint arXiv:2005.01643 . 4

LIU, J., ZHANG, H. and WANG, D. (2022). Dara: Dynamics-aware reward augmentation in offline reinforcement learning. arXiv preprint arXiv:2203.06662 . 1, 2, 3

LIU, J., ZHANG, Z., WEI, Z., ZHUANG, Z., KANG, Y., GAI, S. and WANG, D. (2024a). Beyond ood state actions: Supported cross-domain offline reinforcement learning. In Proceedings of the AAAI Conference on Artificial Intelligence, vol. 38. 9, 22

LIU, Y., SWAMINATHAN, A., AGARWAL, A. and BRUNSKILL, E. (2020). Provably good batch off-policy reinforcement learning without great exploration. Advances in neural information processing systems 33 1264–1274. 3

LIU, Z., WANG, W. and XU, P. (2024b). Upper and lower bounds for distributionally robust off-dynamics reinforcement learning. arXiv preprint arXiv:2409.20521 . 3

LIU, Z. and XU, P. (2024). Distributionally robust off-dynamics reinforcement learning: Provable efficiency with linear function approximation. In International Conference on Artificial Intelligence and Statistics. PMLR. 3

LUO, Y., XU, H., LI, Y., TIAN, Y., DARRELL, T. and MA, T. (2019). Algorithmic framework for modelbased deep reinforcement learning with theoretical guarantees. In International Conference on Learning Representations. URL [https://openreview.net/forum?id=BJe1E2R5KX](https://openreview.net/forum?id=BJe1E2R5KX) 16

LYU, J., BAI, C., YANG, J.-W., LU, Z. and LI, X. (2024a). Cross-domain policy adaptation by capturing representation mismatch. In International Conference on Machine Learning. PMLR. 2, 3, 4, 13, 16

LYU, J., XU, K., XU, J., YANG, J.-W., ZHANG, Z., BAI, C., LU, Z., LI, X. ET AL. (2024b). Odrl: A benchmark for off-dynamics reinforcement learning. Advances in Neural Information Processing Systems 37 59859–59911. 7, 8, 17, 20

LYU, J., YAN, M., QIAO, Z., LIU, R., MA, X., YE, D., YANG, J.-W., LU, Z. and LI, X. (2025). Cross-domain offline policy adaptation with optimal transport and dataset constraint. In The Thirteenth International Conference on Learning Representations. 2, 3, 5, 7, 9, 24, 29

MACHADO, M. C., BELLEMARE, M. G. and BOWLING, M. (2017). A laplacian framework for option discovery in reinforcement learning. In International Conference on Machine Learning. PMLR. 3

NACHUM, O., CHOW, Y., DAI, B. and LI, L. (2019). Dualdice: Behavior-agnostic estimation of discounted stationary distribution corrections. Advances in neural information processing systems 32. 3

PENG, X. B., KUMAR, A., ZHANG, G. and LEVINE, S. (2019). Advantage-weighted regression: Simple and scalable off-policy reinforcement learning. arXiv preprint arXiv:1910.00177 . 6

SUTTON, R. S., BARTO, A. G. ET AL. (1998). Reinforcement learning: An introduction, vol. 1. MIT press Cambridge. 1

WANG, R., YANG, Y., LIU, Z., ZHOU, D. and XU, P. (2024). Return augmented decision transformer for off-dynamics reinforcement learning. arXiv preprint arXiv:2410.23450 . 1, 2

WEN, X., BAI, C., XU, K., YU, X., ZHANG, Y., LI, X. and WANG, Z. (2024). Contrastive representation for data filtering in cross-domain offline reinforcement learning. arXiv preprint arXiv:2405.06192 . 2, 3, 5, 9, 10, 23, 29

XU, H., ZHAN, X., LI, J. and YIN, H. (2021). Offline reinforcement learning with soft behavior regularization. arXiv preprint arXiv:2110.07395 . 3

XU, K., BAI, C., MA, X., WANG, D., ZHAO, B., WANG, Z., LI, X. and LI, W. (2023). Cross-domain policy adaptation via value-guided data filtering. Advances in Neural Information Processing Systems 36 73395–73421. 2, 3

YU, T., THOMAS, G., YU, L., ERMON, S., ZOU, J. Y., LEVINE, S., FINN, C. and MA, T. (2020). Mopo: Model-based offline policy optimization. Advances in Neural Information Processing Systems 33 14129–14142. 3