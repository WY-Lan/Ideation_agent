# Privacy Meets Hierarchy: Differentially Private Distributed Trilevel Learning

**Yang Jiao**<sup>1</sup> **Kai Yang**<sup>2,3,4∗</sup>

<sup>1</sup>School of Computer Science and Engineering, Southeast University, Nanjing, China <sup>2</sup>School of Computer Science and Technology, Tongji University, Shanghai, China <sup>3</sup>Shenzhen Loop Area Institute, Shenzhen, China

<sup>4</sup>Shanghai Research Institute for Intelligent Autonomous Systems, Shanghai, China yang.jiao@seu.edu.cn, kaiyang@tongji.edu.cn

## Abstract

Trilevel learning has emerged as a powerful paradigm across various domains in machine learning and networking. In practical scenarios, data is frequently generated and distributed across multiple decentralized nodes. While existing distributed trilevel learning methods circumvent the transmission of raw data, they remain susceptible to privacy leakage. Furthermore, cutting plane methods, which are widely adopted in bilevel and trilevel learning, exhibit analogous intrinsic privacy risks. To address these critical issues, we propose a Differentially Private Distributed Trilevel Optimization (DPDTO) framework. In DPDTO, we first develop a value-function-embedded privacy-preserving cutting plane method for trilevel optimization problems, comprising an inner-layer value function reformulation and an outer-layer cutting plane relaxation. Building upon this, a distributed optimization algorithm is introduced to effectively address trilevel optimization while preserving privacy. Theoretically, we provide a comprehensive analysis for the proposed framework, including asymptotic convergent relaxation, non-asymptotic convergence rate, privacy guarantees, and communication complexity, uncovering a tripartite trade-off among privacy, utility, and complexity in trilevel optimization. Extensive experimental results on two distributed trilevel optimization problems further demonstrate the effectiveness and superiority of the proposed DPDTO.

## 1 Introduction

Trilevel learning/optimization refers to a class of multilevel optimization problems characterized by a three-tiered hierarchical structure [80]. Recently, it has garnered significant attention in machine learning and networking, encompassing applications such as robust hyperparameter optimization [79], domain adaptation [15], distributionally robust optimization [33], and network defense [109]. The general formulation of a trilevel optimization problem can be expressed as:

$$
\begin{array}{l}\min f_{1}(\boldsymbol{x}, \boldsymbol{y}, z) \\ s.t.  \boldsymbol{y} = \arg \min_{\boldsymbol{y}'} f_{2}(\boldsymbol{x}, \boldsymbol{y}', z) \\\quad  s.t.  \boldsymbol{z} = \arg \min_{\boldsymbol{z}'} f_{3}(\boldsymbol{x}, \boldsymbol{y}', z') \\ var.  \quad \boldsymbol{x}, \boldsymbol{y}, z,\end{array}\tag{1}
$$

where $f _ { 1 } , f _ { 2 } , f _ { 3 }$ respectively denote the first-, second-, and third-level objective, $\pmb { x }   \in   \mathbb { R } ^ { d _ { 1 } } , \pmb { y }   \in$ $\mathbb { R } ^ { d _ { 2 } } , z \in \widehat { \mathbb { R } ^ { d _ { 3 } } }$ are the variables. Due to the necessity of solving an embedded bilevel optimization subproblem, even identifying a feasible solution in trilevel optimization is **NP-hard** [43, 62]. Additionally, in practical applications, data is often generated and distributed across various edge nodes [34, 106, 111, 117]. To protect data privacy by avoiding the transmission of raw data, distributed trilevel optimization methods have garnered significant attention [42, 44].

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author: Kai Yang.</span></small>

<table><tr><td></td><td>0</td><td>T</td><td></td><td></td><td colspan=2>Convex    Non-convex   Non-linear  Privacy-guaranteed</td></tr><tr><td>Jiao et al. [2023]</td><td>0</td><td>价</td><td></td><td></td><td rowspan=6 colspan=2></td></tr><tr><td rowspan=5>Chen et al. [2024]Jian et al. [2024]Liu et al. [2025]Jiao et al. [2024]</td><td rowspan=2>0</td><td rowspan=2></td><td rowspan=2></td><td rowspan=2></td><td rowspan=2></td><td></td></tr><tr><td></td></tr><tr><td>0</td><td></td><td></td><td></td></tr><tr><td>0</td><td></td><td></td><td></td></tr><tr><td>0</td><td>价</td><td></td><td></td></tr><tr><td>This work</td><td></td><td colspan=2></td><td></td><td colspan=2>M            M</td></tr></table>

Figure 1: Comparison of the proposed method with state-of-the-art cutting plane methods. Experiments are conducted on the bilevel distributionally robust optimization problem [46], i.e., $\begin{array} { l } { \operatorname* { m i n } _ { \{ p _ { i } , \forall i \} } - \sum _ { i } p _ { i } f _ { i } ( w ) , \operatorname { s . t . } w = \operatorname { a r g } \operatorname* { m i n } _ { w } \sum _ { i } p _ { i } f _ { i } ( w ) } \\ \end{array}$ , using the MNIST, Fashion-MNIST, and ECG200 (from the UCR Time Series Archive) datasets.

However, as demonstrated in previous work, e.g., [105, 77], even without transmitting raw data, there remains a substantial risk of privacy leakage for the private data on each node through the analysis of transmitted information, e.g., gradients [119]. In addition, as the total privacy cost is directly correlated with the number of information queries executed during the optimization process [95, 1], we observe that trilevel optimization is inherently more vulnerable to privacy leakage. Specifically, suppose that the lower-level optimization problem is approximated by performing Q steps of gradient descent (this approximation is widely-used in bilevel and trilevel optimization [60, 37, 38]), singlelevel updates in distributed optimization require only O(1) gradient queries. In contrast, updating the outermost variable requires $\mathcal { O } ( Q )$ queries in bilevel optimization, and escalates to $\mathcal { O } ( Q ^ { 2 } ) \bar { }$ in trilevel optimization. Moreover, providing privacy guarantees for trilevel optimization is important, with motivating applications detailed in Appendix B. Consequently, this raises the first key question of this work: **Can we design an effective differentially private distributed trilevel learning framework?**

Additionally, since cutting plane methods significantly enhance the decomposability of nested problems and provide flexible control over the trade-off between complexity and performance, they are widely adopted in bilevel and trilevel optimization [42, 65, 11, 41, 38]. However, as illustrated in Fig. 1, we observe that existing cutting plane methods are highly susceptible to data privacy leakage. This vulnerability stems from the necessity of transmitting local information to update the cutting plane parameters. Furthermore, existing cutting plane methods for trilevel optimization are all based on nested-layer relaxations, which may incur additional approximation errors. This motivates our second key question: **Is it possible to design a privacy-preserving single-layer cutting plane method with theoretical guarantees?**

To this end, we propose DPDTO, a Differentially Private Distributed Trilevel Optimization framework. Specifically, recognizing that the lower-level problem typically serves as a soft constraint for the upper-level objectives, we first leverage the inner-level value function method to reformulate the trilevel optimization problem into a constrained bilevel optimization problem. Then, a privacypreserving single-layer cutting plane relaxation is introduced. Building upon this, a differentially private distributed algorithm is proposed to efficiently solve trilevel optimization problems while pre-serving privacy. Theoretically, we demonstrate the asymptotic convergent relaxation, non-asymptotic convergence rate, privacy guarantee, and communication complexity for the proposed DPDTO, and discuss a tripartite trade-off among privacy guarantees, optimization utility, and communication complexity. Importantly, due to the intricate hierarchical dependencies in trilevel optimization and the unavoidable bias introduced by clipping [48, 10, 115], naively integrating differential privacy techniques into existing cutting plane methods or trilevel optimization algorithms is ineffective and fails to provide any theoretical guarantees. The contributions of this work can be summarized as:

**1.** In contrast to existing trilevel optimization approaches, a differentially private distributed trilevel optimization framework DPDTO is proposed in this work. To our best knowledge, this is the first work to explore trilevel optimization with differential privacy guarantees.

**2.** To overcome the privacy vulnerabilities inherent in conventional cutting plane methods, we propose a value-function-embedded privacy-preserving cutting plane method for trilevel optimization. The proposed method not only safeguards data privacy but also effectively mitigates approximation errors.

**3.** Comprehensive theoretical guarantees of the proposed framework are provided, encompassing convergent relaxation, non-asymptotic convergence rate, privacy preservation, and communication complexity bounds. Empirically, experimental evaluations on two distributed trilevel optimization problems demonstrate the effectiveness and superior performance of the proposed DPDTO.

## 2 Related Work

## 2.1 Differential Privacy

Although distributed optimization methods are designed to preserve data privacy by allowing model optimization without sharing local data, recent studies have revealed that they remain vulnerable to privacy breaches caused by indirect leakage [77, 105]. Following [75, 70, 13], a randomized mechanism $\mathcal { M } : \mathcal { D } \rightarrow \mathcal { R }$ with domain D and range R is defined to satisfy $( \epsilon , \delta )$ -differential privacy if, for all pairs of adjacent datasets $D , D ^ { \prime } \in \mathcal { D }$ differing by at most one record $( \| D - D ^ { \prime } \| _ { 1 } ^ { \cdot } \leq 1 )$ and for any measurable subset of the output space $S \subseteq { \mathcal { R } }$ , the following probabilistic bound holds:

$$
\begin{array} { r } { \operatorname* { P r } [ \mathcal { M } ( D ) \in S ] \leq \exp ( \epsilon ) \cdot \operatorname* { P r } [ \mathcal { M } ( D ^ { \prime } ) \in S ] + \delta , } \end{array}\tag{2}
$$

where the parameters $\epsilon , \delta > 0$ dictate the privacy level, a smaller ϵ yields stricter privacy, while δ characterizes the probability of the privacy guarantee being violated. To provide privacy guarantees, differential privacy techniques have been widely adopted in the field of distributed optimization. Depending on the network topology, this line of research can be broadly classified into centralized distributed (e.g., [68, 82, 100, 56, 110, 104, 25, 18, 118]) and decentralized differentially private distributed optimization (e.g., [58, 92, 112, 9, 90, 8, 22, 16]). While existing privacy-preserving methods predominantly target single-level problems, the growing prevalence of multilevel optimization [108, 106] necessitates the development of tailored differential privacy frameworks. Recent efforts have begun to bridge this gap, though primarily within the context of bilevel optimization. For instance, to address data privacy in federated meta-learning, the DP-FedMeta architecture was introduced [91]. Similarly, privacy-preserving distributed methods have been developed for non-convex min-max optimization (a special case of bilevel optimization) [77], and decentralized optimization algorithms have been proposed for general bilevel optimization problems in [12]. Nevertheless, these existing approaches are confined to the bilevel paradigm, leaving differentially private distributed trilevel optimization largely **under-explored**. It is worth noting that studying differentially private trilevel optimization is of crucial importance, with motivating applications detailed in Appendix B.

## 2.2 Trilevel Optimization

Trilevel optimization has broad applicability across a diverse range of machine learning domains. For example, [79] formulated a trilevel strategy to concurrently tune hyperparameters and train robust machine learning models. In the realm of late fusion multiview clustering, [55] embedded a min-max paradigm to jointly evaluate perturbation matrices, weight coefficients, and clustering partitions. Besides, TimeAutoAD [40] is proposed to automatically configure the anomaly detection pipeline and optimize the hyperparameters, which can be viewed as a trilevel optimization problem. Beyond these instances, trilevel optimization has found applications in a broad spectrum of problems, including machine translation [31], neural architecture search [2], domain adaptation [15], fairnessaware recommendation [35], image enhancement [26], and out-of-distribution generalization [38]. Since practical applications often involve data scattered across multiple nodes, distributed trilevel optimization has emerged as a crucial strategy to prevent direct data sharing. AFTO [42] established the first algorithmic framework for distributed trilevel optimization by employing a hyper-polyhedral approximation technique. Moreover, a cascaded zeroth-order polynomial approximation strategy was developed in [44], enabling derivative-free solutions for distributed trilevel optimization. However, existing distributed trilevel approaches still face the risk of privacy leakage even without communicating raw data. To mitigate this issue, this work takes the **initial step** in studying distributed trilevel optimization with privacy guarantees and provides comprehensive theoretical guarantees.

## 3 Method

In practical applications of trilevel optimization, data may be distributed across various workers [54, 72, 89]. In order to avoid direct data transmission among various workers, distributed trilevel optimization has recently attracted increasing research attention, which can be formulated as follows:

$$
\begin{array}{l}\min \frac{1}{n} \sum_{i=1}^{n} f_{1,i}(\boldsymbol{x}, \boldsymbol{y}, \boldsymbol{z}) \\ s.t.  \boldsymbol{y} = \arg \min_{\boldsymbol{y}'} \frac{1}{n} \sum_{i=1}^{n} f_{2,i}(\boldsymbol{x}, \boldsymbol{y}', \boldsymbol{z}) \\\quad  s.t.  \boldsymbol{z} = \arg \min_{\boldsymbol{z}'} \frac{1}{n} \sum_{i=1}^{n} f_{3,i}(\boldsymbol{x}, \boldsymbol{y}', \boldsymbol{z}') \\ var.  \quad \boldsymbol{x}, \boldsymbol{y}, \boldsymbol{z},\end{array}\tag{3}
$$

where $f _ { 1 , i } , f _ { 2 , i } , f _ { 3 , i }$ respectively denote the first-, second-, and third-level objective in worker i, n represents the number of workers. While existing distributed trilevel methods avoid transmitting raw data, they still suffer from privacy leakage [119, 77]. In this work, we propose the first differentially private trilevel optimization framework. Detailed discussions on the motivating applications and threat model are provided in Appendix B. For clarity, we outline the proposed framework: First, a value-function-embedded privacy-preserving cutting plane method is proposed in Sec. 3.1, which consists of an inner-level value function reformulation and an outer-level cutting plane relaxation. Then, a differentially private distributed optimization algorithm is introduced in Sec. 3.2 to effectively address the distributed trilevel optimization problems while preserving privacy. Furthermore, comprehensive theoretical guarantees for the proposed framework are provided in Sec. 4.

## 3.1 Value-Function-Embedded Privacy-Preserving Cutting Plane Relaxation

## 3.1.1 Inner-Level Value Function Reformulation

In bilevel and trilevel optimization, the lower-level problem is typically viewed as a constraint for the upper-level ones [14, 103, 38]. Accordingly, the third-level optimization problem in (3) can be formulated as the following constraint: $\begin{array} { r } { \boldsymbol { z } = \underset { \boldsymbol { \mathbf { \hat { \mathbf { \ell } } } } = \arg \operatorname* { m i n } } { \boldsymbol { \mathbf { \ell } } \operatorname { e x p } } \operatorname* { m i n } _ { \boldsymbol { \mathbf { \hat { \ell } } } ^ { \prime } } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \boldsymbol { \mathbf { \hat { \ell } } } _ { 3 , i } ( \boldsymbol { \mathbf { \ell } } , \boldsymbol { \mathbf { \ell } } ^ { \prime } , \boldsymbol { \mathbf { \ell } } ^ { \prime } ) } \end{array}$ . The value function method has proven highly effective in solving bilevel optimization problems by reformulating the lower-level problem as a value function constraint [60, 99, 107]. Motivated by this, we first consider to equivalently reformulate the third-level optimization problem into the following constraint:

$$
\begin{array} { r } { \frac { 1 } { n } \sum _ { i = 1 } ^ { n } f _ { 3 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , z ) - f _ { 3 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , z ^ { * } ) \leq 0 , } \end{array}\tag{4}
$$

where $\begin{array} { r } { \pmb { z } ^ { * } = \arg \operatorname* { m i n } _ { \pmb { z } ^ { \prime } } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } f _ { 3 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , \pmb { z } ^ { \prime } ) } \end{array}$ . Nevertheless, there are two challenges in constructing value function reformulation for trilevel optimization: (1. <u>Complexity</u>) if the exact optimal solution $z ^ { * }$ is needed at each iteration, a distributed optimization problem is required to be solved, which incurs significant computational costs. (2. <u>Privacy</u>) Even without transmitting raw data, the process of obtaining $z ^ { * }$ still faces the risk of privacy leakage, since local information is exchanged when computing $z ^ { * } \left( \mathbf { e . g . } \right.$ , via distributed SGD [102], ADMM [3], or local SGD [86]). To address these challenges, the proposed approach is motivated by three factors: 1) the lower-level problem frequently acts as a soft constraint that tolerates a certain degree of relaxation or approximation without resulting in a meaningless solution [46]. 2) it is common to utilize the results after a single step of gradient descent as an approximation for lower-level optimization, e.g., [83, 20, 61, 78, 87]. 3) A single step approach is more privacy-friendly, as executing multiple gradient steps would necessitate additional communication rounds [42]. Thus, we propose approximating the optimal solution using a differentially private gradient descent step every K iterations, where $K \geq 1$ is a tunable parameter that provides a flexible trade-off between performance and complexity. Specifically, at $t ^ { \mathrm { t \hat { h } } }$ iteration (t mod $K = 0 )$ , worker i computes the differentially private gradients:

$$
\begin{array} { r } { \tilde { \Delta } _ { \pmb { z } } ^ { i , t } = \frac { 1 } { \bar { m } } \sum _ { k = 1 } ^ { \bar { m } } \mathrm { c l i p } _ { c _ { \pmb { z } } } ( \nabla _ { \pmb { z } } f _ { 3 , i } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } , \xi _ { i , k , t } ) ) + \frac { 2 c _ { \pmb { z } } } { \bar { m } } \tilde { v } _ { \pmb { z } } ^ { i , t } , } \end{array}\tag{5}
$$

where $\mathrm { c l i p } _ { c _ { z } } ( \cdot )$ denotes the clipping function with threshold $c _ { z } , \xi _ { i , k , t }$ represents the random variable, m˜ is the batch size, $\tilde { v } _ { \mathbf { z } } ^ { i , t } \sim \mathcal { N } ( 0 , \sigma _ { \mathbf { z } } ^ { 2 } \mathbf { I } _ { d _ { 3 } } )$ is the Gaussian noise, and $\frac { 2 c _ { z } } { \widetilde { m } }$ is the sensitivity. Subsequently, $\tilde { \Delta } _ { z } ^ { i , t } \in \mathbb { R } ^ { d _ { 3 } }$ is sent to the master node. The master then adopts a warm-start strategy [37] to update the value function by computing $\begin{array} { r } { z ^ { * } = z ^ { t } - \eta _ { z } / n \sum _ { i = 1 } ^ { n } \tilde { \Delta } _ { z } ^ { i , t } } \end{array}$ , where $\eta _ { z }$ is the step size. Consequently, we can obtain a value-function-embedded constrained bilevel optimization problem:

$$
\begin{array}{l}\min \frac{1}{n} \sum_{i=1}^{n} f_{1,i}(\boldsymbol{x}, \boldsymbol{y}, \boldsymbol{z}) \\ s.t.  \boldsymbol{y} = \arg \min_{\boldsymbol{y}'} \frac{1}{n} \sum_{i=1}^{n} f_{2,i}(\boldsymbol{x}, \boldsymbol{y}', \boldsymbol{z}) \\\quad  s.t.  \frac{1}{n} \sum_{i=1}^{n} f_{3,i}(\boldsymbol{x}, \boldsymbol{y}', \boldsymbol{z}) - f_{3,i}(\boldsymbol{x}, \boldsymbol{y}', \boldsymbol{z}^*) \leq 0 \\ var.  \quad \begin{array}{c}\boldsymbol{x}, \boldsymbol{y}, \boldsymbol{z}.\end{array}\end{array}\tag{6}
$$

## 3.1.2 Outer-Level Cutting Plane Relaxation

Cutting plane methods have been widely adopted in bilevel and trilevel optimization owing to their efficacy in augmenting the decomposability of nested structures [65, 44], thereby streamlining the development of distributed optimization algorithms [46, 63]. The core idea behind these methods is to approximate the original feasible region using a set of progressively refined cutting planes. Departing from existing cutting plane approaches, the proposed method makes several **key contributions**: 1) To mitigate the data privacy vulnerabilities inherent in existing approaches, we introduce the first privacypreserving cutting plane method. 2) Whereas existing approaches rely on nested-layer cutting plane relaxation for trilevel optimization, a single-layer cutting plane relaxation is employed in the proposed method, effectively reducing approximation errors. 3) In addition, we theoretically demonstrate the proposed method can construct an asymptotic convergent relaxation. Specifically, in problem (6), the lower-level optimization problem can also be regarded as a soft constraint to the upper-level ones. Let functions $\left[ h _ { i } ( \pmb { x } , \pmb { y } ^ { \prime } , z ) \right] = f _ { 3 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , z ) - f _ { 3 , i } ( \bar { \pmb { x } } , \pmb { y } ^ { \prime } , z ^ { * } ) , \forall i ,$ , building upon prior works [107, 81] and applying Lagrangian relaxation, the second-level optimization problem can be formulated as $\begin{array} { r } { \pmb { y } = \arg \operatorname* { m i n } _ { \pmb { y } ^ { \prime } } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } g _ { 2 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , z ) } \end{array}$ , where $g _ { 2 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , \pmb { \dot { z } } ) = f _ { 2 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , \pmb { z } ) + \vartheta h _ { i } ( \pmb { x } , \pmb { y } ^ { \prime } , \pmb { z } )$ and ϑ is the Lagrange multiplier. Furthermore, this problem is equivalent to the constraint $\phi ( \pmb { x } , \pmb { y } , z ) \leq 0$ where $\begin{array} { r } { \tilde { \phi } ( \pmb { x } , \pmb { y } , z ) = | | \pmb { y } - \arg \operatorname* { m i n } _ { \pmb { y } ^ { \prime } } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } g _ { 2 , i } ( \pmb { x } , \pmb { y } ^ { \prime } , z ) | | ^ { 2 } } \end{array}$ . Drawing inspiration from the efficacy of cutting plane methods, we consider to relax the lower-level optimization problem by introducing a set of cutting planes:

$$
\begin{array} { r } { \mathcal { C }   =   \left\{ \boldsymbol { x } ^ { \top } \mathsf { d i a g } ( \boldsymbol { a } _ { x , l } ) \boldsymbol { x }   +   \boldsymbol { y } ^ { \top } \mathsf { d i a g } ( \boldsymbol { a } _ { y , l } ) \boldsymbol { y }   +   \boldsymbol { z } ^ { \top } \mathsf { d i a g } ( \boldsymbol { a } _ { z , l } ) \boldsymbol { z }   +   \boldsymbol { b } _ { x , l } ^ { \top } \boldsymbol { x }   +   \boldsymbol { b } _ { y , l } ^ { \top } \boldsymbol { y }   +   \boldsymbol { b } _ { z , l } ^ { \top } \boldsymbol { z }   \leq   c _ { l } , \forall l \right\} , } \end{array}\tag{7}
$$

where $\begin{array} { r } { \boldsymbol { a } _ { x , l } \in \mathbb { R } ^ { d _ { 1 } } , \boldsymbol { a } _ { y , l } \in \mathbb { R } ^ { d _ { 2 } } , \boldsymbol { a } _ { z , l } \in \mathbb { R } ^ { d _ { 3 } } , \boldsymbol { b } _ { x , l } \in \mathbb { R } ^ { d _ { 1 } } , \boldsymbol { b } _ { y , l } \in \mathbb { R } ^ { d _ { 2 } } , \boldsymbol { b } _ { z , l } \in \mathbb { R } ^ { d _ { 3 } } } \end{array}$ and $c _ { l } \in \mathbb { R } ^ { 1 }$ are the parameters in $l ^ { \mathrm { t h } }$ cutting plane. Nevertheless, similar to the development of the inner-level value function, the construction of outer-level cutting planes also faces challenges regarding complexity and privacy. To address the challenges, we propose a privacy-preserving cutting plane method with theoretical guarantees. The proposed method refines the relaxation by updating the cutting planes every K iterations, a process that involves pruning inactive cutting planes and introducing new ones. Specifically, at the $t ^ { \mathrm { t h } }$ iteration where t mod $K \stackrel { \rightharpoonup } { = } 0$ , worker i first computes:

$$
\begin{array} { r } { \tilde { \Delta } _ { \pmb { y } } ^ { i , t } = \frac { 1 } { \tilde { m } } \sum _ { k = 1 } ^ { \tilde { m } } \mathrm { c l i p } _ { c _ { \pmb { y } } } ( \nabla _ { \pmb { y } } g _ { 2 , i } ( \pmb { x } ^ { t } , \pmb { y } _ { 0 } , \pmb { z } ^ { t } , \xi _ { i , k , t } ) ) + \frac { 2 c _ { \pmb { y } } } { \tilde { m } } \tilde { v } _ { \pmb { y } } ^ { i , t } , } \end{array}\tag{8}
$$

where $\begin{array} { r } { \tilde { v } _ { \pmb { y } } ^ { i , t } \sim \mathcal { N } ( 0 , \sigma _ { \pmb { y } } ^ { 2 } \mathbf { I } _ { d _ { 2 } } ) } \end{array}$ is the Gaussian noise, m˜ is the batch size, cli $\rho _ { c _ { y } } ( \cdot )$ is the clipping function with threshold $c _ { y }$ to bound the sensitivity $\frac { 2 c _ { \mathcal { Y } } } { \widetilde { m } }$ . Subsequently, the local updates $\tilde { \Delta } _ { \pmb { y } } ^ { i , t }   \in   \mathbb { R } ^ { d _ { 2 } }$ are transmitted to the master node, which computes $\begin{array} { r } { \hat { V } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } )   =   \pmb { y } ^ { t }   -   \pmb { y } _ { 0 }   +   \frac { \eta _ { \pmb { y } } } { n } \sum _ { i = 1 } ^ { n } \tilde { \Delta } _ { \pmb { y } } ^ { i , t } } \end{array}$ and $\hat { \phi } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) = | | \hat { V } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) | | ^ { 2 }$ . Next, the term $\begin{array} { r } { \bar { \Delta } ^ { t } = \frac { 2 \eta _ { \pmb y } } { n } \hat { V } ( \pmb x ^ { t } , \pmb y ^ { t } , \pmb z ^ { t } ) \in \mathbb { R } ^ { d _ { 2 } } } \end{array}$ is broadcast back to the workers. Upon receiving this information from the master, each worker i computes the noisy local Hessian-vector product as follows:

$$
\begin{array} { r l } & { H V X _ { i } ^ { t } = \frac { 1 } { \tilde { m } } \sum _ { k = 1 } ^ { \tilde { m } } \nabla _ { x \mathbf { y } } ^ { 2 } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k , t } ) \cdot \boldsymbol { w } _ { i , k } ^ { t } + \frac { 2 L \| \bar { \Delta } ^ { t } \| } { \tilde { m } } \tilde { v } _ { x } ^ { i , t } , } \\ & { H V Z _ { i } ^ { t } = \frac { 1 } { \tilde { m } } \sum _ { k = 1 } ^ { \tilde { m } } \nabla _ { x \mathbf { y } } ^ { 2 } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k , t } ) \cdot \boldsymbol { w } _ { i , k } ^ { t } + \frac { 2 L \| \bar { \Delta } ^ { t } \| } { \tilde { m } } \tilde { v } _ { z } ^ { i , t } , } \\ & { \boldsymbol { w } _ { i , k } ^ { t } = \left\{ \begin{array} { l } { \bar { \Delta } ^ { t } , \mathrm { i f } \left| | \nabla _ { \mathbf { y } } g _ { 2 , i , k , t } | \right| \leq c _ { \mathbf { y } } , } \\ { \frac { c _ { \mathbf { y } } } { | | \nabla _ { \mathbf { y } } g _ { 2 , i , k , t } | | } \left( \bar { \Delta } ^ { t } - \frac { \nabla _ { \mathbf { y } } g _ { 2 , i , k , t } ( \nabla _ { \mathbf { y } } g _ { 2 , i , k , t } ^ { \top } \bar { \Delta } ^ { t } ) } { | | \nabla _ { \mathbf { y } } g _ { 2 , i , k , t } | | ^ { 2 } } \right) , \mathrm { i f } \left| | \nabla _ { \mathbf { y } } g _ { 2 , i , k , t } | \right| > c _ { \mathbf { y } } , } \end{array} \right. } \end{array}\tag{9}
$$

where we denote $\begin{array} { r } { \nabla _ { \pmb { y } } g _ { 2 , i , k , t } = \nabla _ { \pmb { y } } g _ { 2 , i } ( \pmb { x } ^ { t } , \pmb { y } _ { 0 } , \pmb { z } ^ { t } , \xi _ { i , k , t } ) } \end{array}$ for brevity, and $\begin{array} { r } { \tilde { v } _ { \pmb { x } } ^ { i , t } \sim \mathcal { N } ( 0 , \sigma _ { \pmb { x } } ^ { 2 } \mathbf { I } _ { d _ { 1 } } ) } \end{array}$ Once computed, the noisy local Hessian-vector products $H V X _ { i } ^ { t } \in \mathbb { R } ^ { d _ { 1 } }$ and $H V Z _ { i } ^ { t } \in \mathbb { R } ^ { d _ { 3 } }$ are uploaded to the master node, yielding: $\begin{array} { r } { \mathbb { E } [ \frac { 1 } { n } { \sum _ { i = 1 } ^ { n } } H V X _ { i } ^ { t } ]   =   \frac { \partial \hat { \phi } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) } { \partial \pmb { x } } , 2 \hat { V } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } )   =   } \end{array}$ $\begin{array} { r } { \frac { \partial \hat { \phi } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) } { \partial \pmb { y } } , \mathbb { E } [ \frac { 1 } { n } { \sum _ { i = 1 } ^ { n } } H V Z _ { i } ^ { t } ] = \frac { \partial \hat { \phi } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) } { \partial \pmb { z } } } \end{array}$ . Thus, by combining the obtained information in the master, the new differentially private cutting plane $\mathbb { C } _ { \mathrm { D P } } ^ { \mathrm { n e w } }$ will be generated as follows:

$$
\begin{array} { l } { \hat { \phi } ( { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) + \left[ \begin{array} { l } { \frac { 1 } { n } { \sum _ { i = 1 } ^ { n } } H V { X } _ { i } ^ { t } } \\ { 2 \hat { V } ( { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) } \\ { \frac { 1 } { n } { \sum _ { i = 1 } ^ { n } } H V { Z } _ { i } ^ { t } } \\ \end{array} \right] ^ { \top } \left[ \begin{array} { l } { { x } - { x } ^ { t } } \\ { { y } - { y } ^ { t } } \\ { { z } - { z } ^ { t } } \\ \end{array} \right] - \frac { L } { 2 } | | { x } - { x } ^ { t } | | ^ { 2 } } \\ { - \frac { L } { 2 } | | { \bf y } - { \bf y } ^ { t } | | ^ { 2 } - \frac { L } { 2 } | | { z } - { z } ^ { t } | | ^ { 2 } - \eta _ { { \bf y } } ^ { 2 } ( 2 ( 1 + 2 \vartheta ) \sqrt { G _ { f } } D _ { 1 } + D _ { 1 } ^ { 2 } ) - 4 \eta _ { { \bf y } } D _ { 1 } D _ { { \bf y } } } \\ { \leq \eta _ { { \bf y } } \left( 2 D _ { 1 } + 1 6 L \sqrt { D _ { { \bf y } } } \right) D _ { 2 } + \eta _ { { \bf y } } ^ { 2 } \left( 1 6 L ( 1 + 2 \vartheta ) \sqrt { G _ { f } } + 1 2 L D _ { 1 } \right) D _ { 2 } , } \\ \end{array}\tag{10}
$$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 DPDTO: Differentially Private Distributed Trilevel Optimization
Initialization: iteration $t = 0 ,$ variables $\overline { { x ^ { 0 } , y ^ { 0 } , z ^ { 0 } } }$
repeat
for local worker i do
updates local variables $\pmb { x } ^ { i , t + 1 } , \pmb { y } ^ { i , t + 1 } , z ^ { i , t + 1 }$ in Gauss-Seidel manner based on Eqs. (13)-(15);
transmits the computed $\Delta _ { x } ^ { i , t } , \overset { \sim } { \Delta _ { y } ^ { i , t } } , \overset { \sim } { \Delta _ { z } ^ { i , t } }$ to the master.
end for
for master do
updates the global variables according to Eq. (16);
broadcasts the updated global variables $\begin{array} { c } { \boldsymbol { x } = \boldsymbol { y } , ( \boldsymbol { x } , ) , } \\ { \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t + 1 } } \end{array}$ to the workers.
end for
if t mod $K = = 0$ then
updates inner-level value function according to Eqs. (5)-(6);
generates new cutting plane $\mathbb { C } _ { \mathrm { D P } } ^ { \mathrm { n e w } }$ according to Eqs. (8)-(10);
adds new cutting plane and removes inactive cutting plane according to Eq. (11).
end if
$t = t + 1 ;$
until termination.
</div>

where $\begin{array} { r } { D _ { 1 }   =   \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { n \bar { m } ^ { 2 } } } ,   D _ { 2 }   =   \sqrt { D _ { \pmb { x } } } + \sqrt { D _ { \pmb { y } } } + \sqrt { D _ { \pmb { z } } } ,   G _ { f } } \end{array}$ and $L$ are constants, which will be discussed in Sec. $4 , \vartheta$ is the Lagrangian multiplier, and $\eta _ { y }$ is the step-size. Subsequently, the set of cutting planes is updated by adding the new $\mathbb { C } _ { \mathrm { D P } } ^ { \mathrm { n e w } }$ and removing the inactive cutting planes:

$$
\begin{aligned} { \mathcal { C } ^ { t + 1 } = \mathcal { C } ^ { t } \cup \mathbb { C } _ { \operatorname { D P } } ^ { \operatorname { n e w } } , \quad \mathcal { C } ^ { t + 1 } = } & { { } \Big \{ \begin{array} { l l } { \mathcal { C } ^ { t + 1 } \setminus \mathbb { C } _ { \operatorname { D P } } ^ { l } , \operatorname { i f } o _ { l } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) \leq 0 , } \\ { \mathcal { C } ^ { t + 1 } , \operatorname { o t h e r w i s e } , \quad \ \ \ \ } \\ \end{array} } \\ \end{aligned}\tag{11}
$$

where $\rho _ { l } ( \boldsymbol { x } , \boldsymbol { y } , z ) = \boldsymbol { x } ^ { \top } \mathsf { d i a g } ( \boldsymbol { a } _ { x , l } ) \boldsymbol { x } + \boldsymbol { y } ^ { \top } \mathsf { d i a g } ( \boldsymbol { a } _ { y , l } ) \boldsymbol { y } + \boldsymbol { z } ^ { \top } \mathsf { d i a g } ( \boldsymbol { a } _ { z , l } ) \boldsymbol { z } + \boldsymbol { b } _ { x , l } ^ { \top } \boldsymbol { x } + \boldsymbol { b } _ { y , l } ^ { \top } \boldsymbol { y } + \boldsymbol { b } _ { z , l } ^ { \top } \boldsymbol { z } - c _ { l }$ represents the $l ^ { \mathrm { t h } }$ cutting plane constraint. Theoretically, we demonstrate in Theorem 4.3 that the proposed privacy-preserving cutting plane method yields a convergent relaxation of the original feasible region, with detailed discussions presented in Remark D.1. Consequently, the resulting value-function-embedded privacy-preserving cutting plane relaxation problem can be formulated as:

$$
\begin{array} { r l } & { \operatorname* { m i n } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } f _ { 1 , i } ( \pmb { x } , \pmb { y } , z ) } \\ & { \mathrm { s . t . } \left[ \begin{array} { l } { \pmb { x } } \\ { \pmb { y } } \\ { z } \end{array} \right] ^ { \top } \mathrm { d i a g } \left( \left[ \begin{array} { l } { \pmb { a } _ { x , l } } \\ { \pmb { a } _ { y , l } } \\ { \pmb { a } _ { z , l } } \end{array} \right] \right) \left[ \begin{array} { l } { \pmb { x } } \\ { \pmb { y } } \\ { z } \end{array} \right] + \left[ \begin{array} { l } { \pmb { b } _ { x , l } } \\ { \pmb { b } _ { y , l } } \\ { \pmb { b } _ { z , l } } \end{array} \right] ^ { \top } \left[ \begin{array} { l } { \pmb { x } } \\ { \pmb { y } } \\ { z } \end{array} \right] \leq c _ { l } , \forall l } \\ & { \mathrm { v a r . } \qquad \pmb { x } , \pmb { y } , z . } \end{array}\tag{12}
$$

## 3.2 Differentially Private Distributed Optimization

In this section, a differentially private distributed optimization method is proposed to effectively address the trilevel optimization problem. First, inspired by previous studies on bilevel optimization $[ 1 0 7 ,   6 7 ,   8 1 ,   7 ] ,$ we apply Lagrangian relaxation to problem (12) to obtain the Lagrangian function $L_{\lambda}(x,y,z)=\frac{1}{n}\sum_{i}L_{\lambda,i}(x,y,z)=\frac{1}{n}\sum_{i}f_{1,i}(x,y,z)+\sum_{l}\lambda o_{l}(x,y,z)$ , where λ is the Lagrangian multiplier. Due to the use of the cutting plane method, the decomposability of the highly nested trilevel optimization problem is significantly enhanced, thereby enabling it to be solved in a distributed manner. Specifically, in $( t + 1 \tilde { ) } ^ { \mathrm { t h } }$ iteration, at worker $i ,$ the local variables for the three levels are updated in a Gauss-Seidel manner, dictated by the hierarchical dependencies of the optimization problem. It first computes the gradient with respect to variable x and clips it at threshold $c _ { x }$ , then the Gaussian noise $v _ { \pmb { x } } ^ { i , t } \stackrel { \mathbf { r } } { \sim } \mathcal { N } ( 0 , \sigma _ { \pmb { x } } ^ { \mathfrak { T } } \mathbf { I } _ { d _ { 1 } } )$ calibrated to the sensitivity $\frac { 2 c _ { \infty } } { m }$ is added:

$$
\begin{array} { r l } & { g _ { \pmb { x } } ^ { i , t } = \frac { 1 } { m } \sum _ { k = 1 } ^ { m } \mathrm { c l i p } _ { c _ { \pmb { x } } } ( \nabla _ { \pmb { x } } L _ { \lambda , i } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ; \xi _ { i , k } ) ) , } \\ & { \Delta _ { \pmb { x } } ^ { i , t } = g _ { \pmb { x } } ^ { i , t } + \frac { 2 c _ { \pmb { x } } } { m } v _ { \pmb { x } } ^ { i , t } , \pmb { x } ^ { i , t + 1 } = \pmb { x } ^ { t } - \eta _ { \pmb { x } } \Delta _ { \pmb { x } } ^ { i , t } , } \end{array}\tag{13}
$$

where $\eta _ { x }$ is the step-size, $\xi _ { i , k }$ is the random variable, m is the batch size. Exploiting the latest state of the first-level variable, the second-level variable y is updated. Conditioned on $x ^ { i , t + 1 }$ , this step follows an analogous perturbed gradient descent trajectory:

$$
\begin{array} { r l } & { g _ { \pmb { y } } ^ { i , t } = \frac { 1 } { m } \sum _ { k = 1 } ^ { m } \mathrm { c l i p } _ { c _ { \pmb { y } } } ( \nabla _ { \pmb { y } } L _ { \lambda , i } ( \pmb { x } ^ { i , t + 1 } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ; \xi _ { i , k } ) ) , } \\ & { \Delta _ { \pmb { y } } ^ { i , t } = g _ { \pmb { y } } ^ { i , t } + \frac { 2 c _ { \pmb { y } } } { m } v _ { \pmb { y } } ^ { i , t } , \pmb { y } ^ { i , t + 1 } = \pmb { y } ^ { t } - \eta _ { \pmb { y } } \Delta _ { \pmb { y } } ^ { i , t } , } \end{array}\tag{14}
$$

![](images/page_6_chart_0.jpg)

(a) MNIST

![](images/page_6_chart_2.jpg)

(b) QMNIST

![](images/page_6_chart_4.jpg)

(c) Fashion MNIST

Figure 2: The impact of various privacy budget ϵ on test loss in various datasets.

Table 1: The comparisons between the proposed DPDTO with the state-of-the-art methods.

| Dataset | Setting | DPNFL DP+ASPIRE | DP+FAT DP+FBO | LDPDSBO | DP+AFTO | DPDTO |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST | 4 € 8 | 18.89±2.45% 29.86±1.22% 57.04±0.84% 56.15±0.69% 58.12±1.04% 61.64±1.26% 19.72±2.38% 31.05±1.05% 58.93±0.80% 58.79±0.61% 59.70±0.65% 66.31±0.36% |  |  |  | 65.91±0.45% 68.96±0.28% |
| F-MNIST | € = 4 € | 24.22±1.67% 32.31±2.57%52.17±0.34% 52.48±0.45%53.33±0.86% 57.81±0.86% |  |  |  | 62.57±1.38% |
|  | 8 € 二 | 26.55±0.82% 36.26±2.45% 53.72±0.56% 53.41±0.49% 54.71±0.85% 61.11±1.01% |  |  |  | 66.36±1.04% |
| QMNIST | 4 € 8 € = | 19.13±2.23% 29.51±1.20% 56.15±1.11% 55.98±1.07% 56.11±0.63%64.21±1.70% 19.77±2.21% 30.55±1.23% 56.96±0.54%57.17±0.94% 57.56±0.74%66.57±1.35% |  |  |  | \|66.93±0.39% |
| USPS | 1 4 |  |  |  |  | 68.40±0.41% |
|  | € € = 8 | 16.13±1.58% 22.38±2.13% 54.78±0.76%54.83±0.57% 55.82±0.97% 56.73±0.51% 20.29±1.73% 32.47±2.36% 55.74±0.34% 56.54±0.59% 56.81±0.64% 60.96±0.46% |  |  |  | \|60.29±0.60% 63.93±0.48% |

where $\begin{array} { r } { v _ { \pmb { y } } ^ { i , t } \sim \mathcal { N } ( 0 , \sigma _ { \pmb { y } } ^ { 2 } \mathbf { I } _ { d _ { 2 } } ) } \end{array}$ and $\eta _ { y }$ are the Gaussian noise and step-size, respectively. Subsequently, the third-level variable z is updated based on the newly acquired $x ^ { i , t + 1 }$ and $\boldsymbol { y } ^ { i , t + 1 }$

$$
\begin{array} { l } { g _ { \mathbf { z } } ^ { i , t } = \frac { 1 } { m } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ; \xi _ { i , k } ) ) , } \\ { \Delta _ { \mathbf { z } } ^ { i , t } = g _ { \mathbf { z } } ^ { i , t } + \frac { 2 c _ { \mathbf { z } } } { m } v _ { \mathbf { z } } ^ { i , t } , \mathbf { z } ^ { i , t + 1 } = \mathbf { z } ^ { t } - \eta _ { \mathbf { z } } \Delta _ { \mathbf { z } } ^ { i , t } . } \\ \end{array}\tag{15}
$$

Upon the completion of these local computations, the obtained $\Delta _ { \pmb { x } } ^ { i , t } \; \in \; \mathbb { R } ^ { d _ { 1 } } , \; \Delta _ { \pmb { y } } ^ { i , t } \; \in \; \mathbb { R } ^ { d _ { 2 } }$ , and $\Delta _ { \pmb { z } } ^ { i , t } \in \mathbb { R } ^ { d _ { 3 } }$ are transmitted to the master. The master node then performs a global aggregation to update the global model parameters and broadcast back the updated parameters to workers:

$$
\begin{array} { r l } & { \pmb { x } ^ { t + 1 } = \pmb { x } ^ { t } - \eta _ { \pmb { x } } \bar { g } _ { \pmb { x } } ^ { t } , \pmb { y } ^ { t + 1 } = \pmb { y } ^ { t } - \eta _ { \pmb { y } } \bar { g } _ { \pmb { y } } ^ { t } , \pmb { z } ^ { t + 1 } = \pmb { z } ^ { t } - \eta _ { \pmb { z } } \bar { g } _ { \pmb { z } } ^ { t } , } \\ & { \bar { g } _ { \pmb { x } } ^ { t } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \Delta _ { \pmb { x } } ^ { i , t } , \bar { g } _ { \pmb { y } } ^ { t } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \Delta _ { \pmb { y } } ^ { i , t } , \bar { g } _ { \pmb { z } } ^ { t } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \Delta _ { \pmb { z } } ^ { i , t } . } \end{array}\tag{16}
$$

The details of the proposed method are summarized in Algorithm 1, and its theoretical guarantees are provided in the next section.

## 4 Theoretical Analysis

**Assumption 4.1 (Smoothness)** Following the prior work in the related fields, e.g., [93, 120, 30, 49, $6 4 , 4 5 { \cal J } ,$ we assume that the gradient of each level function is L-Lipschitz continuous, that is, for any $w , w ^ { \prime } ,$ , we have $| | \nabla f _ { b , i } ( \dot { \mathbf { w } ) - \nabla f _ { b , i } ( \dot { \mathbf { w } ^ { \prime } } ) } | | \leq L | | \dot { \mathbf { w } } - \dot { \mathbf { w } ^ { \prime } } | | , \dot { b = 1 , 2 , 3 } .$

**Assumption 4.2 (Boundedness and Unbiased Estimation)** Following previous work in related fields, $e . g . ,   [ I 7 ,   7 6 ,   5 3 ,   8 5 ,   5 J ,$ , the optimization variables are assumed to be bounded in the iterative process, $i.e., \quad | | \boldsymbol{x} | |^2 \leq D_{\boldsymbol{x}}, \quad | | \boldsymbol{y} | |^2 \leq D_{\boldsymbol{y}}, \quad | | \boldsymbol{z} | |^2 \leq D_{\boldsymbol{z}}$ . Consistent with prior works, e.g., [114, 59, 92, 74, 57], we assume the gradients are bounded, i. $\begin{array} { r } { \mathit { l e . , } \mathbb { E } [ | | \nabla f _ { b , i } ( \pmb { w } , \xi ) | | ^ { 2 } ] \leq G _ { f } , b = 1 , 2 , 3 , } \end{array}$ and the gradient estimators are assumed to be unbiased, i.e., $\mathbb { E } [ \nabla f _ { b , i } ( \boldsymbol { w } , \xi ) ] = \nabla f _ { b , i } ( \boldsymbol { w } )$ , ∀b, following [13, 75, 32].

**Theorem 4.3 (Asymptotic Convergence of the Cumulative Relaxation)** Let $c ^ { t }$ denote the cumulative feasible region by retaining all generated privacy-preserving cutting planes at $t ^ { \mathrm { t h } }$ iteration. It follows that $c ^ { t }$ is a relaxation of the original feasible region when $\phi ( \cdot )$ is L-smooth, and it converges as more cutting planes are added:

$$
\begin{array} { r l } & { \mathcal { H } = \{ \pmb { x } , \pmb { y } , \pmb { z } | \phi ( \pmb { x } , \pmb { y } , \pmb { z } ) \leq 0 \} \subseteq \mathcal { C } ^ { t } = \{ \pmb { x } , \pmb { y } , \pmb { z } | \mathbb { E } [ o _ { l } ( \pmb { x } , \pmb { y } , \pmb { z } ) ] \leq 0 , \forall l \} , } \\ & { \mathcal { H } \subseteq \operatorname* { l i m } _ { t \rightarrow \infty } \downarrow   \mathcal { C } ^ { t } \subseteq \cdots \subseteq \mathcal { C } ^ { t } \subseteq \mathcal { C } ^ { t - 1 } \subseteq \cdots \subseteq \mathcal { C } ^ { 0 } . } \end{array}\tag{17}
$$

**Proof:** Please refer to Appendix D. More discussions are offered in Remark D.1.

![](images/page_7_chart_0.jpg)

(a) MNIST

![](images/page_7_chart_2.jpg)

(b) QMNIST

![](images/page_7_chart_4.jpg)

(c) Fashion MNIST

Figure 3: The impact of various clipping thresholds with the setting $\epsilon = 4 .$

Table 2: Trade-off among complexity, privacy, and performance. MSE of noised data is reported.

|  | Iran Productivity Boston QSAR Diabetes Heartϵ=2.0 ϵ=0.5 ϵ=2.0 ϵ=0.5 ϵ=2.0 ϵ=0.5 ϵ=2.0 ϵ=0.5 ϵ=2.0 ϵ=0.5 ϵ=2.0 ϵ=0.5 |
| --- | --- |
| K = 1 | 0.1045 0.1086 0.0596 0.0613 0.3817 0.3973 0.6254 0.6732 0.5371 0.5815 0.1677 0.1763 |
| K = 5 | 0.1066 0.1099 0.0698 0.0796 0.3857 0.4012 0.6309 0.6763 0.5416 0.5853 0.1691 0.1782 |
| K = 10 | 0.1148 0.1174 0.0814 0.1094 0.3916 0.4107 0.6418 0.6829 0.5454 0.5930 0.1704 0.1823 |

**Theorem 4.4 (Non-Asymptotic Convergence of DPDTO)** Under Assumptions 4.1 and 4.2, let stepsizes $\begin{array} { r } { \eta _ { \pmb x } = \eta _ { \pmb y } = \eta _ { \pmb z } = \frac { 1 } { \sqrt { T } } , } \end{array}$ we can derive:

$$
\begin{array} { l } { \sum _ { t = 0 } ^ { T - 1 } \frac { | | \nabla L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } } { T } \leq \frac { ( 4 L _ { \lambda } ( \mathbf { x } _ { 0 } , \mathbf { y } _ { 0 } , \mathbf { z } _ { 0 } ) - f ^ { * } ) } { \sqrt { T } } + \left( \frac { 2 G _ { x } ^ { 4 } } { c _ { x } ^ { 2 } } + \frac { 4 G _ { y } ^ { 4 } } { c _ { y } ^ { 2 } } + \frac { 4 G _ { z } ^ { 4 } } { c _ { z } ^ { 2 } } \right) } \\ { + \frac { 2 \hat { L } ^ { 2 } ( c _ { x } ^ { 2 } + c _ { y } ^ { 2 } + c _ { z } ^ { 2 } ) } { \sqrt { T } } + \frac { 8 \hat { L } ^ { 2 } } { \sqrt { T } } \left( \frac { d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { n m ^ { 2 } } + \frac { d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { n m ^ { 2 } } + \frac { d _ { 3 } c _ { z } ^ { 2 } \sigma _ { z } ^ { 2 } } { n m ^ { 2 } } \right) } \\ { + \frac { \hat { L } ^ { 2 } } { T } \left( 1 8 c _ { x } ^ { 2 } + 1 2 c _ { y } ^ { 2 } + \frac { 2 4 d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { n m ^ { 2 } } + \frac { 1 6 d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { n m ^ { 2 } } + \frac { 4 8 d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { m ^ { 2 } } + \frac { 3 2 d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { m ^ { 2 } } \right) , } \\ \end{array}\tag{18}
$$

where $c _ { x } , c _ { y } , c _ { z }$ are clipping thresholds, $d _ { 1 } , d _ { 2 } , d _ { 3 }$ are the dimensions of each level variables, $f ^ { * } =$ min $L _ { \lambda } ( { \pmb x } , { \pmb y } , z )$ , Lˆ is a constant related to L-smoothness, $G _ { x } , G _ { y } , G _ { z }$ are the constants related to the gradient boundedness $G _ { f } ,$ m is the batch size, n is the number of workers in distributed systems. **Proof:** Please refer to Appendix E. And further discussions are provided in Remark E.4.

**Theorem 4.5 (Privacy of DPDTO)** There exist constants $\beta _ { 0 } , \beta _ { 1 }$ for any privacy budget $\epsilon ~ \leq$ $2 \beta _ { 0 } \beta _ { 1 } \left( \begin{matrix} { 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { \mathbf { \dot { \mathit { T } } } } { K } \right\rfloor } \\ \end{matrix} \right)$ with sampling rates $q _ { 1 } = m / M$ and $q _ { 2 } = \tilde { m } / M$ , where M represents the total number of data samples [13, 115], the proposed algorithm is $( \epsilon , \delta )$ -differentially private for any $\delta > 0$ when min $\begin{array} { l } { \left\{ \sigma _ { \mathbf { \mathit { x } } } , \sigma _ { \mathbf { \mathit { y } } } , \sigma _ { \mathbf { \mathit { z } } } \right\} \geq \sqrt { 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { T } { K } \right\rfloor } \frac { 2 \sqrt { \beta _ { 0 } \operatorname { l o g } \left( 1 / \delta \right) } } { \epsilon } } \\ \end{array}$

**Proof:** Please refer to Appendix F. Furthermore, Corollary F.1 provides a detailed characterization of the **tripartite trade-off** among privacy, utility, and complexity.

**Theorem 4.6 (Communication Complexity of DPDTO)** The communication complexity is typically measured as the total number of bits exchanged throughout the entire iterative process [84, 50]. Accordingly, the communication complexity of the proposed method can be formulated as:

$$
6 4 n ( d _ { 1 } + d _ { 2 } + d _ { 3 } ) T + 3 2 n ( d _ { 1 } + 2 d _ { 2 } + 3 d _ { 3 } ) \left\lfloor { T / K } \right\rfloor .\tag{19}
$$

**Proof:** Please refer to Appendix G.

## 5 Experiment

To evaluate the performance of the proposed DPDTO, experiments are conducted on two distributed trilevel optimization problems: distributed distributionally robust optimization and distributed robust hyperparameter optimization. We compare the proposed DPDTO with various methods, including the differentially private distributed single-level method DPNFL [6], as well as state-of-the-art bilevel and trilevel methods integrated with differential privacy technique, i.e., LDPDSBO [12], DP+ASPIRE [46], DP+FAT [121], DP+FBO [107], and DP+AFTO [42]. Please note that a naive combination of distributed trilevel optimization with differential privacy technique (DP+AFTO) is included solely for empirical comparison, as such an approach lacks theoretical guarantees. Due to space limitation, detailed experimental settings are provided in Appendix A.

![](images/page_8_chart_0.jpg)

(a) Iran

![](images/page_8_chart_2.jpg)

(b) Productivity

![](images/page_8_chart_4.jpg)

(c) Boston

Figure 4: The impact of different privacy budget and periodic communication on DPDTO.

![](images/page_8_chart_7.jpg)

(a) Iran

![](images/page_8_chart_9.jpg)

(b) Productivity

![](images/page_8_chart_11.jpg)

(c) Boston

Figure 5: The impact of various clipping thresholds in DRHO problem.

## 5.1 Distributed Distributionally Robust Optimization (DDRO)

Given the established success of DDRO in tackling data heterogeneity [73, 17, 46], an advanced DDRO framework to further counter adversarial vulnerabilities [96] is introduced, which can be formulated as a distributed trilevel optimization problem. Due to space limitation, the problem formulation and detailed experimental settings are offered in Appendix A.1. In line with previous DDRO works [39, 76], the digit recognition tasks using MNIST, QMNIST, Fashion-MNIST, and USPS datasets are considered. To demonstrate two-level robustness, we follow the evaluation standards of [46, 17] by reporting the worst-case worker’s robustness against adversarial attack [69].

**Effectiveness.** First, we evaluate the proposed DPDTO against the state-of-the-art methods. As shown in Table 1, DPDTO achieves superior performance, demonstrating its effectiveness in solving the trilevel optimization problem while preserving privacy. This improvement stems from two key factors. First, unlike the distributed single-level and bilevel methods, the proposed DPDTO is a trilevel optimization framework inherently capable of addressing highly nested problems. Second, compared to state-of-the-art trilevel optimization method DP+AFTO, the proposed method offers two key advantages: 1) it represents the first differentially private trilevel optimization framework with theoretical guarantees for both convergence and privacy. 2) A theoretically guaranteed privacypreserving cutting plane method is proposed, which utilizes a single-layer cutting plane relaxation rather than the nested-layer method in DP+AFTO, thereby effectively reducing approximation errors.

**Impact of privacy budgets and clipping thresholds.** Furthermore, we investigate the impact of various privacy budgets ϵ on the performance of the proposed DPDTO. It can be seen from Fig. 2 that the performance improves when the privacy guarantees are relaxed (i.e., with a larger ϵ), indicating the trade-off between privacy and utility [115]. In addition, we evaluate the performance of DPDTO under various clipping thresholds. As illustrated in Fig. 3, the performance initially improves as the clipping threshold increases within a certain range. This is because an overly small clipping threshold leads to excessive truncation, which introduces additional bias. However, it can also be observed that setting the clipping threshold too large adversely affects the results. Since the sensitivity is directly tied to the clipping threshold, a larger threshold necessitates the injection of more noise to maintain the same level of privacy guarantee, which is consistent with the discussion in [95].

## 5.2 Distributed Robust Hyperparameter Optimization (DRHO)

DRHO [42, 44, 79] provides a principled approach to jointly tuning hyperparameters while simultaneously training a model resilient to perturbations, which is a distributed trilevel optimization problem.

The detailed formulation, experimental setting, and additional results are reported in Appendix A.2. Consistent with the settings of [79, 42], the MSE is reported for both clean and noised test data across various regression datasets: Diabetes, Boston, Iran, Productivity, QSAR, and Heart.

**Impact of privacy budgets and clipping thresholds.** We evaluate DPDTO under various privacy budgets ϵ. As illustrated in Figs. 4 and 11, a relatively larger ϵ yields better convergence, and DPDTO remains effective even when a strong privacy guarantee is required, i.e., ϵ = 0.5. Then, we evaluate the impact of clipping thresholds. It is seen from Figs. 5 and 12 that appropriately increasing the clipping threshold enhances convergence rate, since an excessively small threshold introduces additional bias.

**Effectiveness and efficiency.** Additionally, the results in Figs. 4 and 11 show that DPDTO can be efficiently integrated with periodic communication to further enhance communication efficiency. Besides, we compare DPDTO with the state-of-the-art distributed trilevel learning method DP+AFTO. It is shown in Fig. 10 that DPDTO outperforms DP+AFTO in both effectiveness and efficiency, since DPDTO is the first theoretically guaranteed differentially private trilevel optimization framework, and a privacy-preserving cutting plane method with reduced approximation errors is introduced.

**Tripartite Trade-off among complexity, utility, and privacy.** In DPDTO, we can flexibly adjust K, a parameter governing the update of cutting planes and value function, to balance the trade-off between optimization utility and complexity. As established in Theorem 4.6, the communication complexity is inversely related to K, meaning a larger K reduces the communication overhead. Conversely, the empirical results in Table 2 reveal that a smaller K yields superior optimization utility, as it provides a better value-function-embedded cutting plane relaxation. Furthermore, we observe that higher utility can be achieved with relaxed privacy guarantees. Achieving a stricter privacy guarantee (i.e., a smaller ϵ) necessitates injecting larger noise, which inevitably degrades the utility unless communication constraints are relaxed (e.g., using a smaller K). This intricate interplay highlights a fundamental tripartite trade-off among privacy guarantees, optimization utility, and communication complexity, which is consistent with our analysis in Corollary F.1.

## 6 Conclusion

In this work, we present DPDTO, the first distributed trilevel optimization framework equipped with privacy guarantees. Within this framework, we develop a value-function-embedded privacypreserving cutting plane method, which is then integrated with a distributed optimization algorithm to efficiently solve trilevel optimization problems while safeguarding data privacy. Theoretically, we establish the asymptotic convergent relaxation, non-asymptotic convergence rate, privacy guarantee, and communication complexity for the proposed framework. Extensive experimental results not only demonstrate the effectiveness and superiority of the proposed DPDTO, but also illuminate the tripartite trade-off among privacy, optimization utility, and communication complexity.

## Acknowledgments and Disclosure of Funding

The work of Yang Jiao was supported by the Start-up Research Fund of Southeast University RF1028626120. The work of Kai Yang was supported in part by NSFC under Grant 12371519 and in part by Shenzhen Loop Area Institute under Project FP202602. The authors declare no competing interests.

## References

[1] M. Abadi, A. Chu, I. Goodfellow, H. B. McMahan, I. Mironov, K. Talwar, and L. Zhang. Deep learning with differential privacy. In Proceedings of the 2016 ACM SIGSAC conference on computer and communications security, pages 308–318, 2016.

[2] S. Ali and M. A. Wani. Tri-level optimization for gradient-based neural architecture search. In 2024 International Conference on Machine Learning and Applications (ICMLA), pages 1546–1552. IEEE, 2024.

[3] S. Boyd, N. Parikh, E. Chu, B. Peleato, and J. Eckstein. Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends® in Machine learning, 3(1):1–122, 2011.

[4] D. Byrd and A. Polychroniadou. Differentially private secure multi-party computation for federated learning in financial applications. In Proceedings of the first ACM international conference on AI in finance, pages 1–9, 2020.

[5] J. Cao, R. Jiang, N. Abolfazli, E. Yazdandoost Hamedani, and A. Mokhtari. Projection-free methods for stochastic simple bilevel optimization with convex lower-level problem. Advances in Neural Information Processing Systems, 36, 2024.

[6] L. Chen, X. Ding, Z. Bao, P. Zhou, and H. Jin. Differentially private federated learning on non-iid data: Convergence analysis and adaptive optimization. IEEE Transactions on Knowledge and Data Engineering, 36(9):4567–4581, 2024.

[7] P. Chen, X. Shi, R. Jiang, and J. Wang. Penalty-based methods for simple bilevel optimization under hölderian error bounds. Advances in Neural Information Processing Systems, 37: 140731–140765, 2024.

[8] Q. Chen, Z. Wang, M. Yan, H. Yan, X. Lin, and J. Zhou. Defedgcn: privacy-preserving decentralized federated gcn for recommender system. IEEE Transactions on Services Computing, 18(2):729–742, 2025.

[9] S. Chen, D. Yu, Y. Zou, J. Yu, and X. Cheng. Decentralized wireless federated learning with differential privacy. IEEE Transactions on Industrial Informatics, 18(9):6273–6282, 2022.

[10] X. Chen, S. Z. Wu, and M. Hong. Understanding gradient clipping in private sgd: A geometric perspective. Advances in neural information processing systems, 33:13773–13782, 2020.

[11] X. Chen, Y. Xiong, and K. Yang. Robust beamforming for downlink multi-cell systems: A bilevel optimization perspective. In Proceedings of the AAAI Conference on Artificial Intelligence, 2024.

[12] Z. Chen and Y. Wang. Locally differentially private decentralized stochastic bilevel optimization with guaranteed convergence accuracy. In Forty-first International Conference on Machine Learning, 2024.

[13] A. Cheng, P. Wang, X. S. Zhang, and J. Cheng. Differentially private federated learning with local regularization and sparsification. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 10122–10131, 2022.

[14] R. W. T. Chew, Q. P. Nguyen, and B. K. H. Low. Bilbo: Bilevel bayesian optimization. In International Conference on Machine Learning, pages 10249–10268. PMLR, 2025.

[15] S. K. Choe, W. Neiswanger, P. Xie, and E. Xing. Betty: An automatic differentiation library for multilevel optimization. In The Eleventh International Conference on Learning Representations, 2023.

[16] E. Cyffers, M. Even, A. Bellet, and L. Massoulié. Muffliato: Peer-to-peer privacy amplification for decentralized optimization and averaging. Advances in Neural Information Processing Systems, 35:15889–15902, 2022.

[17] Y. Deng, M. M. Kamani, and M. Mahdavi. Distributionally robust federated averaging. Advances in neural information processing systems, 33:15111–15122, 2020.

[18] S. Denisov, H. B. McMahan, J. Rush, A. Smith, and A. Guha Thakurta. Improved differential privacy for sgd via optimal private linear operators on adaptive streams. Advances in Neural Information Processing Systems, 35:5910–5924, 2022.

[19] A. Fallah, A. Mokhtari, and A. Ozdaglar. Personalized federated learning with theoretical guarantees: A model-agnostic meta-learning approach. Advances in neural information processing systems, 33:3557–3568, 2020.

[20] C. Finn, P. Abbeel, and S. Levine. Model-agnostic meta-learning for fast adaptation of deep networks. In International conference on machine learning, pages 1126–1135. PMLR, 2017.

[21] N. Firdaus and Z. Raza. Densefedcnn: a federated learning-based framework with clientspecific hyperparameter tuning for multi-class brain mri classification. International Journal of Machine Learning and Cybernetics, 17(3):93, 2026.

[22] R. Francis and S. P. Chepuri. Differentially private and communication-efficient decentralized learning using deep quantizers. In ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1–5. IEEE, 2025.

[23] M. Fredrikson, E. Lantz, S. Jha, S. Lin, D. Page, and T. Ristenpart. Privacy in pharmacogenetics: An end-to-end case study of personalized warfarin dosing. In 23rd USENIX Security Symposium, pages 17–32. USENIX Association, 2014.

[24] A. Ganesh, M. Haghifam, T. Steinke, and A. Guha Thakurta. Faster differentially private convex optimization via second-order methods. Advances in Neural Information Processing Systems, 36:79426–79438, 2023.

[25] F. Gao, R. Huang, and J. Yang. Federated online prediction from experts with differential privacy: separations and regret speed-ups. Advances in Neural Information Processing Systems, 37:125547–125587, 2024.

[26] J. Gao and Y. Liu. Enhancing images with coupled low-resolution and ultra-dark degradations: A tri-level learning framework. In Proceedings of the 32nd ACM International Conference on Multimedia, pages 8642–8651, 2024.

[27] T. Giovannelli, G. D. Kent, and L. N. Vicente. A stochastic gradient method for trilevel optimization. arXiv preprint arXiv:2505.06805, 2025.

[28] P. Guo, D. Yang, A. Hatamizadeh, A. Xu, Z. Xu, W. Li, C. Zhao, D. Xu, S. Harmon, E. Turkbey, et al. Auto-fedrl: Federated hyperparameter optimization for multi-institutional medical image segmentation. In European Conference on Computer Vision, pages 437–455. Springer, 2022.

[29] A. Hatamizadeh, H. Yin, P. Molchanov, A. Myronenko, W. Li, P. Dogra, A. Feng, M. G. Flores, J. Kautz, D. Xu, et al. Do gradient inversion attacks make federated learning unsafe? IEEE Transactions on Medical Imaging, 42(7):2044–2056, 2023.

[30] Y. He, J. Hu, X. Huang, S. Lu, B. Wang, and K. Yuan. Distributed bilevel optimization with communication compression. In Proceedings of the 41st International Conference on Machine Learning, pages 17877–17920, 2024.

[31] Y. He, R. Zhang, S. A. Somayajula, and P. Xie. Transformer architecture search for improving out-of-domain generalization in machine translation. Transactions on Machine Learning Research, 2024.

[32] R. Hu, Y. Guo, and Y. Gong. Federated learning with sparsified model perturbation: Improving accuracy under client-level differential privacy. IEEE Transactions on Mobile Computing, 23 (8):8242–8255, 2023.

[33] L. Huang, J. Zhu, D. Zhang, Y. Chen, and Y. Li. A tri-level distributionally robust optimization model against coordinated cyber-physical attacks considering attack resource uncertainties. Electrical Engineering, 107(8):10253–10270, 2025.

[34] M. Huang, D. Zhang, and K. Ji. Achieving linear speedup in non-iid federated bilevel learning. In International conference on machine learning, pages 14039–14059. PMLR, 2023.

[35] X. Huang, J. Lian, H. Wang, H. Liao, D. Lian, and X. Xie. A data-centric multi-objective learning framework for responsible recommendation systems. In Proceedings of the ACM Web Conference 2024, pages 3129–3138, 2024.

[36] J. J. Hull. A database for handwritten text recognition research. IEEE Transactions on pattern analysis and machine intelligence, 16(5):550–554, 1994.

[37] K. Ji, J. Yang, and Y. Liang. Bilevel optimization: Convergence analysis and enhanced design. In International conference on machine learning, pages 4882–4892. PMLR, 2021.

[38] C. Jian, K. Yang, and Y. Jiao. Tri-level navigator: Llm-empowered tri-level learning for time series ood generalization. Advances in Neural Information Processing Systems, 37: 110613–110642, 2024.

[39] Y. Jiao, K. Yang, and D. Song. Distributed distributionally robust optimization with non-convex objectives. Advances in neural information processing systems, 35:7987–7999, 2022.

[40] Y. Jiao, K. Yang, D. Song, and D. Tao. Timeautoad: Autonomous anomaly detection with self-supervised contrastive loss for multivariate time series. IEEE Transactions on Network Science and Engineering, 9(3):1604–1619, 2022.

[41] Y. Jiao, K. Yang, T. Wu, D. Song, and C. Jian. Asynchronous distributed bilevel optimization. In The Eleventh International Conference on Learning Representations, 2023.

[42] Y. Jiao, K. Yang, T. Wu, C. Jian, and J. Huang. Provably convergent federated trilevel learning. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pages 12928–12937, 2024.

[43] Y. Jiao, X. Wang, and K. Yang. Pr-attack: Coordinated prompt-rag attacks on retrievalaugmented generation in large language models via bilevel optimization. In Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval, pages 656–667, 2025.

[44] Y. Jiao, K. Yang, and C. Jian. Dtzo: Distributed trilevel zeroth order learning with provable non-asymptotic convergence. In Forty-second International Conference on Machine Learning, 2025.

[45] Y. Jiao, K. Jiao, K. Yang, N. Aitsaadi, I. Fajjari, et al. First-order constrained trilevel optimization over distributed networks for robust coreset selection. arXiv preprint arXiv:2607.27632, 2026.

[46] Y. Jiao, K. Yang, and D. Song. Federated distributionally robust optimization with non-convex objectives: Algorithm and analysis. IEEE Transactions on Mobile Computing, 25(1): 1219–1235, 2026.

[47] Z. Ke, Y. Ming, X.-P. Nguyen, C. Xiong, and S. Joty. Demystifying domain-adaptive post-training for financial llms. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 31021–31047, 2025.

[48] A. Koloskova, H. Hendrikx, and S. U. Stich. Revisiting gradient clipping: Stochastic bias and tight convergence guarantees. In International Conference on Machine Learning, pages 17343–17363. PMLR, 2023.

[49] B. Kong, S. Zhu, S. Lu, X. Huang, and K. Yuan. Decentralized bilevel optimization: A perspective from transient iteration complexity. Journal of Machine Learning Research, 26 (240):1–64, 2025.

[50] J. H. Korhonen and D. Alistarh. Towards tight communication lower bounds for distributed optimisation. Advances in Neural Information Processing Systems, 34:7254–7266, 2021.

[51] J. Le, D. Zhang, X. Lei, L. Jiao, K. Zeng, and X. Liao. Privacy-preserving federated learning with malicious clients and honest-but-curious servers. IEEE Transactions on Information Forensics and Security, 18:4329–4344, 2023.

[52] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11):2278–2324, 2002.

[53] Y. Lei and K. Tang. Stochastic composite mirror descent: Optimal bounds with high probabilities. Advances in Neural Information Processing Systems, 31, 2018.

[54] A. Li, G. Wang, M. Hu, J. Sun, L. Zhang, L. A. Tuan, and H. Yu. Joint client-and-sample selection for federated learning via bi-level optimization. IEEE Transactions on Mobile Computing, 2024.

[55] M. Li, X. Liu, Y. Zhang, and W. Liang. Late fusion multiview clustering via min-max optimization. IEEE Transactions on Neural Networks and Learning Systems, 35(7):9417–9427, 2023.

[56] Y. Li, S. Wang, and T.-H. Chang. Differentially private federated stochastic primal-dual learning for internet of vehicles. IEEE Internet of Things Journal, 12(11):17034–17050, 2025.

[57] Z. Li, H. Zhao, B. Li, and Y. Chi. Soteriafl: A unified framework for private federated learning with communication compression. Advances in Neural Information Processing Systems, 35: 4285–4300, 2022.

[58] W. Lin, B. Li, and C. Wang. Towards private learning on decentralized graphs with local differential privacy. IEEE Transactions on Information Forensics and Security, 17:2936–2946, 2022.

[59] X. Ling, J. Fu, K. Wang, H. Liu, and Z. Chen. Ali-dpfl: Differentially private federated learning with adaptive local iterations. In 2024 IEEE 25th International Symposium on a World of Wireless, Mobile and Multimedia Networks (WoWMoM), pages 349–358. IEEE, 2024.

[60] B. Liu, M. Ye, S. Wright, P. Stone, and Q. Liu. Bome! bilevel optimization made easy: A simple first-order approach. Advances in Neural Information Processing Systems, 35: 17248–17262, 2022.

[61] H. Liu, K. Simonyan, and Y. Yang. Darts: Differentiable architecture search. In International Conference on Learning Representations, 2018.

[62] R. Liu, J. Gao, J. Zhang, D. Meng, and Z. Lin. Investigating bi-level optimization for learning and vision from a unified perspective: A survey and beyond. IEEE Transactions on Pattern Analysis and Machine Intelligence, 44(12):10045–10067, 2021.

[63] Y. Liu and K. Yang. Asynchronous decentralized federated anomaly detection for 6g networks. IEEE Transactions on Cognitive Communications and Networking, 2025.

[64] Y. Liu, K. Yang, Y. Zhu, K. Yang, C. Jian, W. Ni, X. Ye, and Y. Ouyang. A nested zeroth-order fine-tuning approach for cloud-edge llm agents. In Pacific-Asia Conference on Knowledge Discovery and Data Mining, pages 3–15. Springer, 2025.

[65] Y. Liu, K. Yang, Y. Zhu, K. Yang, and H. Zhao. Argus: Federated non-convex bilevel learning over 6 g space-air-ground integrated network. IEEE Transactions on Network Science and Engineering, pages 1–17, 2025.

[66] A. Lowy and D. Liu. Differentially private bilevel optimization: Efficient algorithms with near-optimal rates. volume 38, pages 27168–27209, 2026.

[67] Z. Lu and S. Mei. First-order penalty methods for bilevel optimization. SIAM Journal on Optimization, 34(2):1937–1969, 2024.

[68] H. Ma, K. Yang, and Y. Jiao. Cellular traffic prediction via byzantine-robust asynchronous federated learning. IEEE Transactions on Network Science and Engineering, 2025.

[69] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu. Towards deep learning models resistant to adversarial attacks. In International Conference on Learning Representations, 2018.

[70] H. B. McMahan, D. Ramage, K. Talwar, and L. Zhang. Learning differentially private recurrent language models. In International Conference on Learning Representations, 2018.

[71] C. Meijer, J. Huang, S. Sharma, E. Lazovik, and L. Y. Chen. Ts-inverse: a gradient inversion attack tailored for federated time series forecasting models. In 2025 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML), pages 110–124. IEEE, 2025.

[72] N. Mitic, A. Pyrgelis, and S. Sav. Privacy-preserving hyperparameter tuning for federated learning. IEEE Transactions on Privacy, 2:1–14, 2025.

[73] M. Mohri, G. Sivek, and A. T. Suresh. Agnostic federated learning. In International Conference on Machine Learning, pages 4615–4625. PMLR, 2019.

[74] T. Murata and T. Suzuki. Diff2: Differential private optimization via gradient differences for nonconvex distributed learning. In International Conference on Machine Learning, pages 25523–25548. PMLR, 2023.

[75] M. Noble, A. Bellet, and A. Dieuleveut. Differentially private federated learning on heterogeneous data. In International conference on artificial intelligence and statistics, pages 10110–10145. PMLR, 2022.

[76] Q. Qian, S. Zhu, J. Tang, R. Jin, B. Sun, and H. Li. Robust optimization over multiple domains. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 33, pages 4739–4746, 2019.

[77] Y. Quan, C. Wang, S. Zhai, M. Fang, and Z. Liu. Enhancing privacy in decentralized minmax optimization: A differentially private approach. In Proceedings of the Twenty-sixth International Symposium on Theory, Algorithmic Foundations, and Protocol Design for Mobile Networks and Mobile Computing, pages 371–380, 2025.

[78] M. Ren, W. Zeng, B. Yang, and R. Urtasun. Learning to reweight examples for robust deep learning. In International conference on machine learning, pages 4334–4343. PMLR, 2018.

[79] R. Sato, M. Tanaka, and A. Takeda. A gradient method for multilevel optimization. Advances in Neural Information Processing Systems, 34:7522–7533, 2021.

[80] A. Shafiei, V. Kungurtsev, and J. Marecek. Trilevel and multilevel optimization using monotone operator theory. Mathematical Methods of Operations Research, 99(1):77–114, 2024.

[81] H. Shen and T. Chen. On penalty-based bilevel gradient descent method. arXiv preprint arXiv:2302.05185, 2023.

[82] Y. Shi, Y. Liu, K. Wei, L. Shen, X. Wang, and D. Tao. Make landscape flatter in differentially private federated learning. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 24552–24562, 2023.

[83] J. Shu, Q. Xie, L. Yi, Q. Zhao, S. Zhou, Z. Xu, and D. Meng. Meta-weight-net: Learning an explicit mapping for sample weighting. Advances in neural information processing systems, 32, 2019.

[84] B. Song, I. Tsaknakis, C.-Y. Yau, H.-T. Wai, and M. Hong. Distributed optimization for overparameterized problems: Achieving optimal dimension independent communication complexity. Advances in Neural Information Processing Systems, 35:6147–6160, 2022.

[85] S. Sra, A. W. Yu, M. Li, and A. Smola. Adadelay: Delay adaptive distributed stochastic optimization. In Artificial Intelligence and Statistics, pages 957–965. PMLR, 2016.

[86] S. U. Stich. Local sgd converges fast and communicates little. In ICLR 2019-International Conference on Learning Representations, 2019.

[87] E. Suonperä and T. Valkonen. Linearly convergent bilevel optimization with single-step inner methods. Computational Optimization and Applications, 87(2):571–610, 2024.

[88] M. Vero, M. Balunovic, D. I. Dimitrov, and M. Vechev. Tableak: Tabular data leakage in federated learning. In International Conference on Machine Learning, pages 35051–35083. PMLR, 2023.

[89] D. Wang, X. Pang, J. Hu, S. Yue, and J. Ren. Two-dimensional stackelberg game-based incentive mechanism for differential private federated learning with non-iid data. IEEE Transactions on Mobile Computing, 2026.

[90] L. Wang, L. Guo, S. Yang, and X. Shi. Differentially private decentralized optimization with relay communication. IEEE Transactions on Information Forensics and Security, 20:724–736, 2024.

[91] N. Wang, Y. Xiao, Y. Chen, N. Zhang, W. Lou, and Y. T. Hou. Squeezing more utility via adaptive clipping on differentially private gradients in federated meta-learning. In Proceedings of the 38th annual computer security applications conference, pages 647–657, 2022.

[92] X. Wang, W. Yang, C. Yao, M. Song, and Y. Wan. Revisiting differentially private algorithms for decentralized online learning. In Forty-second International Conference on Machine Learning, 2025.

[93] Y. Wang, L. Lin, and J. Chen. Communication-efficient adaptive federated learning. In International conference on machine learning, pages 22802–22838. PMLR, 2022.

[94] C. Wei, W. Li, C. Gong, and W. Chen. Dc-sgd: Differentially private sgd with dynamic clipping through gradient norm distribution estimation. IEEE Transactions on Information Forensics and Security, 20:4498–4511, 2025.

[95] K. Wei, J. Li, M. Ding, C. Ma, H. H. Yang, F. Farokhi, S. Jin, T. Q. Quek, and H. V. Poor. Federated learning with differential privacy: Algorithms and performance analysis. IEEE transactions on information forensics and security, 15:3454–3469, 2020.

[96] C. Wu, F. Wu, T. Qi, Y. Huang, and X. Xie. Fedattack: Effective and covert poisoning attack on federated recommendation via hard sampling. In Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 4164–4172, 2022.

[97] M. Xiang, S. Ioannidis, E. Yeh, C. Joe-Wong, and L. Su. Efficient federated learning against heterogeneous and non-stationary client unavailability. Advances in Neural Information Processing Systems, 37:104281–104328, 2024.

[98] H. Xiao, K. Rasul, and R. Vollgraf. Fashion-mnist: a novel image dataset for benchmarking machine learning algorithms. arXiv preprint arXiv:1708.07747, 2017.

[99] Q. Xiao, S. Lu, and T. Chen. An alternating optimization method for bilevel problems under the polyak-łojasiewicz condition. Advances in Neural Information Processing Systems, 36: 63847–63873, 2023.

[100] R. Xie, C. Li, X. Zhou, H. Chen, and Z. Dong. Differentially private federated learning for multitask objective recognition. IEEE Transactions on Industrial Informatics, 20(5): 7269–7281, 2024.

[101] C. Yadav and L. Bottou. Cold case: The lost mnist digits. Advances in neural information processing systems, 32, 2019.

[102] G. Yan, T. Li, S.-L. Huang, T. Lan, and L. Song. Ac-sgd: Adaptively compressed sgd for communication-efficient distributed learning. IEEE Journal on Selected Areas in Communications, 40(9):2678–2693, 2022.

[103] N. Yang and H.-L. Liu. Bilevel evolutionary multi-objective algorithm with multiple lowerlevel search modes. IEEE Transactions on Evolutionary Computation, 2025.

[104] X. Yang, W. Huang, and M. Ye. Dynamic personalized federated learning with adaptive differential privacy. Advances in Neural Information Processing Systems, 36:72181–72192, 2023.

[105] Y. Yang, B. Hui, H. Yuan, N. Gong, and Y. Cao. {PrivateFL}: Accurate, differentially private federated learning via personalized data transformation. In 32nd USENIX Security Symposium (USENIX Security 23), pages 1595–1612, 2023.

[106] Y. Yang, P. Xiao, and K. Ji. Simfbo: Towards simple, flexible and communication-efficient federated bilevel learning. Advances in Neural Information Processing Systems, 36:33027–33040, 2023.

[107] Y. Yang, P. Xiao, S. Ma, and K. Ji. First-order federated bilevel learning. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 22029–22037, 2025.

[108] Y. Yang, G. Long, Q. Lu, L. Zhu, and J. Jiang. Bi-level personalization for federated foundation models: A task-vector aggregation approach. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 27702–27710, 2026.

[109] Y. Yao, T. Edmunds, D. Papageorgiou, and R. Alvarez. Trilevel optimization in power network defense. IEEE Transactions on Systems, Man, and Cybernetics, Part C (Applications and Reviews), 37(4):712–718, 2007.

[110] J. Yuan, S. Wang, S. Wang, Y. Li, X. Ma, A. Zhou, and M. Xu. Privacy as a resource in differentially private federated learning. In IEEE INFOCOM 2023-IEEE Conference on Computer Communications, pages 1–10. IEEE, 2023.

[111] Y. Yuan, Y. Deng, X. Zhang, Y. Zou, Y. Shi, and D. Yu. Federated bilevel learning against model poisoning attacks. IEEE Transactions on Networking, 2025.

[112] X.-Y. Yue, J.-W. Xiao, X.-K. Liu, and Y.-W. Wang. Differentially private linearized admm algorithm for decentralized nonconvex optimization. IEEE Transactions on Information Forensics and Security, 2025.

[113] H. Zhang, C. Li, N. Kan, Z. Zheng, W. Dai, J. Zou, and H. Xiong. Improving generalization in federated learning with model-data mutual information regularization: A posterior inference approach. Advances in Neural Information Processing Systems, 37:136646–136678, 2024.

[114] L. Zhang, T. Zhu, H. Zhang, P. Xiong, and W. Zhou. Fedrecovery: Differentially private machine unlearning for federated learning frameworks. IEEE Transactions on Information Forensics and Security, 18:4732–4746, 2023.

[115] X. Zhang, X. Chen, M. Hong, Z. S. Wu, and J. Yi. Understanding clipping for federated learning: Convergence and client-level differential privacy. In International Conference on Machine Learning, ICML 2022, 2022.

[116] X. Zhang, H. Zhao, W. Zhang, S. Cao, H. Sun, and B. Zhang. Fedsw-tsad: Swgan-based federated time series anomaly detection. Sensors, 25(13):4014, 2025.

[117] Y. Zhang, R. Dhaipule, C. C. Tan, H. Ling, and H. Gao. Federated stochastic bilevel optimization with fully first-order gradients. In Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence, pages 7047–7055, 2025.

[118] P. Zhao, L. Lai, L. Shen, Q. Li, J. Wu, and Z. Liu. A huber loss minimization approach to mean estimation under user-level differential privacy. Advances in Neural Information Processing Systems, 37:130018–130056, 2024.

[119] L. Zhu, Z. Liu, and S. Han. Deep leakage from gradients. Advances in neural information processing systems, 32, 2019.

[120] S. Zhu, B. Kong, S. Lu, X. Huang, and K. Yuan. Sparkle: a unified single-loop primal-dual framework for decentralized bilevel optimization. Advances in Neural Information Processing Systems, 37:62912–62987, 2024.

[121] G. Zizzo, A. Rawat, M. Sinn, and B. Buesser. Fat: Federated adversarial training. In Annual Conference on Neural Information Processing Systems, 2020.

![](images/page_17_chart_0.jpg)

(a) MNIST

![](images/page_17_chart_2.jpg)

(b) QMNIST

![](images/page_17_chart_4.jpg)

(c) Fashion MNIST

Figure 6: The impact of various clipping thresholds on test loss in (a) MNIST, (b) QMNIST, and (c) Fashion MNIST datasets on DDRO problem with setting ϵ = 8.

![](images/page_17_chart_7.jpg)

(a) MNIST

![](images/page_17_chart_9.jpg)

(b) QMNIST

![](images/page_17_chart_11.jpg)

(c) Fashion MNIST

Figure 7: The impact of various privacy budget ϵ on test accuracy in (a) MNIST, (b) QMNIST, and (c) Fashion MNIST datasets on DDRO problem.

## A Experimental Setting & Additional Results

In this section, we provide the experimental settings and additional experimental results in distributed distributionally robust optimization and distributed hyperparameter optimization problems. All experiments were conducted on a server equipped with two NVIDIA 4090 GPUs, and the models were implemented using PyTorch.

## A.1 DDRO

While distributed distributionally robust optimization has been widely recognized for its effectiveness in mitigating data heterogeneity across clients [73, 17, 46], distributed systems remain vulnerable to adversarial attacks. To address this dual challenge, we introduce an advanced distributed distributionally robust optimization framework designed not only to handle data heterogeneity but also to defend against adversarial attacks, which can be formulated as a distributed trilevel optimization problem:

$$
\begin{array} { l } { \operatorname* { m a x } \displaystyle \sum _ { i = 1 } ^ { n } p _ { i } \sum _ { ( x _ { j } , y _ { j } ) \in D _ { i } } \frac { 1 } { | D _ { i } | } \mathcal { L } _ { p } ( \boldsymbol { w } , x _ { j } + \gamma _ { j } ; y _ { j } ) } \\ { \operatorname { s . t . } \displaystyle \boldsymbol { w } = \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \boldsymbol { w } } \sum _ { i = 1 } ^ { n } p _ { i } \sum _ { ( x _ { j } , y _ { j } ) \in D _ { i } } \frac { 1 } { | D _ { i } | } \mathcal { L } _ { p } ( \boldsymbol { w } , x _ { j } + \gamma _ { j } ; y _ { j } ) } \\ { \quad \operatorname { s . t . } \displaystyle \gamma = \mathop { \operatorname { a r g } \operatorname* { m a x } } _ { \boldsymbol { \gamma } } \sum _ { i = 1 } ^ { n } \sum _ { ( x _ { j } , y _ { j } ) \in D _ { i } } \frac { 1 } { | D _ { i } | } \mathcal { L } _ { p } ( \boldsymbol { w } , x _ { j } + \gamma _ { j } ; y _ { j } ) } \\ { \operatorname { v a r . } \displaystyle \qquad \quad \mathbf { p } , \boldsymbol { w } , \gamma , } \\ \end{array}\tag{20}
$$

where $\mathbf { p }   =   [ p _ { 1 } , p _ { 2 } , \cdots , p _ { n } ]$ , w, and $\gamma$ represent the adversarial distribution, model parameters, and adversarial noise, respectively. For a distributed system of n workers, $D _ { i }$ denotes the local dataset at worker i with a sample size of $| D _ { i } |$ , where $( x _ { j } , y _ { j } )$ are the $j ^ { \mathrm { t h } }$ data and label. Adopting the configuration from [75], we set $\delta = 1 / \textstyle \sum | \hat { D _ { i } } |$ in the experiment. In line with previous DDRO studies [46, 76], we evaluate the proposed DPDTO on digit recognition tasks using MNIST [52], QMNIST [101], Fashion-MNIST [98], and USPS [36] datasets. Each worker minimizes the local cross-entropy loss $\mathcal { L } _ { p }$ using a Multilayer Perceptron as the base model. Following the setup of workers and local datasets in previous works on distributed distributionally robust optimization [73, 46], we partition the dataset across five workers according to their class labels, with each worker containing two classes of data. To demonstrate two-level robustness, we follow the evaluation standards of [46, 17] by reporting the worst-case worker’s defense capabilities against a PGD-7 adversarial attack $( \varepsilon = 0 . 0 5 )$ [69]. Each experiment was independently repeated five times, with both the mean and standard deviation reported in Table 1.

![](images/page_18_chart_0.jpg)

(a) MNIST

![](images/page_18_chart_2.jpg)

(b) QMNIST

![](images/page_18_chart_4.jpg)

(c) Fashion MNIST

Figure 8: The impact of various clipping thresholds with the setting ϵ = 4 on test accuracy in (a) MNIST, (b) QMNIST, and (c) Fashion MNIST datasets on DDRO problem.

![](images/page_18_chart_7.jpg)

(a) MNIST

![](images/page_18_chart_9.jpg)

(b) QMNIST

![](images/page_18_chart_11.jpg)

(c) Fashion MNIST

Figure 9: The impact of various clipping thresholds with the setting $\epsilon = 8$ on test accuracy in (a) MNIST, (b) QMNIST, and (c) Fashion MNIST datasets on DDRO problem.

In addition to the results presented in the main text, this section provides several additional experimental results. First, we show the impact of various privacy budget on the test accuracy of the proposed DPDTO in Fig. 7. It can be seen that a relatively larger privacy budget result in better performance. Next, we evaluate the impact of different clipping thresholds on the performance of DPDTO, the experiments are conducted under the setting ϵ = 4 and $\epsilon = 8 .$ . As shown in Figs. 8 and 9, the performance of the proposed method initially improves as the clipping threshold increases within a certain range, since an overly small clipping threshold leads to excessive truncation and introduces additional bias. In addition, setting clipping threshold too large affects the results since more noise is required to be injected to maintain the same level of privacy guarantee [95].

## A.2 DRHO

Robust hyperparameter optimization, introduced by [79], provides a principled approach to jointly tuning hyperparameters while simultaneously training a model resilient to perturbations. Following the previous work [42, 44], the distributed robust hyperparameter optimization is considered in the experiment, which can be expressed as

$$
\begin{array} { r l } & { \operatorname* { m i n } \displaystyle \sum _ { i = 1 } ^ { n } \frac { 1 } { | D _ { i } ^ { \mathrm { v a l } } | } \sum _ { ( \boldsymbol { a } _ { k } , b _ { k } ) \in D _ { i } ^ { \mathrm { v a l } } } | | b _ { k } - \boldsymbol { a } _ { k } ^ { \top } \boldsymbol { \theta } | | ^ { 2 } } \\ & { \mathrm { s . t . } \quad \boldsymbol { \theta } = \underset { \boldsymbol { \theta } ^ { \prime } } { \arg \operatorname* { m i n } } \displaystyle \sum _ { i = 1 } ^ { n } \frac { \sum _ { ( \boldsymbol { a } _ { k } , b _ { k } ) \in D _ { i } ^ { \mathrm { t r } } } | | b _ { k } - ( \boldsymbol { a } _ { k } + \boldsymbol { p } _ { i , k } ^ { \prime } ) ^ { \top } \boldsymbol { \theta } ^ { \prime } | | ^ { 2 } + e ^ { \varphi } | | \boldsymbol { \theta } ^ { \prime } | | ^ { 2 } } { | D _ { i } ^ { \mathrm { t r } } | } } \\ & { \quad \mathrm { s . t . } \quad \underset { \boldsymbol { p } } { \mathrm { s . t . } } \quad \underset { \boldsymbol { p } } { \mathrm { p } } = \underset { \boldsymbol { p } } { \arg \operatorname* { m a x } } \displaystyle \sum _ { i = 1 } ^ { n } \frac { \sum _ { ( \boldsymbol { a } _ { k } , b _ { k } ) \in D _ { i } ^ { \mathrm { t r } } } | | b _ { k } - ( \boldsymbol { a } _ { k } + \boldsymbol { p } _ { i , k } ^ { \prime } ) ^ { \top } \boldsymbol { \theta } ^ { \prime } | | ^ { 2 } - r | | \boldsymbol { p } _ { i , k } ^ { \prime } | | ^ { 2 } } { | D _ { i } ^ { \mathrm { t r } } | } } \\ & { \quad \varphi , \boldsymbol { \theta } , \boldsymbol { \mathbf { p } } , } \end{array}\tag{21}
$$

![](images/page_19_chart_0.jpg)

(a) Iran

![](images/page_19_chart_2.jpg)

(b) Productivity

![](images/page_19_chart_4.jpg)

(c) Boston

![](images/page_19_chart_6.jpg)

(d) Diabetes

![](images/page_19_chart_8.jpg)

(e) Heart

![](images/page_19_chart_10.jpg)

(f) QSAR

Figure 10: Comparison between the proposed DPDTO with the state-of-the-art distributed trilevel optimization method with differential privacy technique, i.e., DP+AFTO, on DRHO problem.

where $\varphi$ and θ represent the hyperparameters and model parameters, respectively. The term p indicates the perturbation noise, which is constrained by a penalty coefficient r. Each worker i $( i = 1 , \ldots , n )$ possesses a training set $D _ { i } ^ { \mathrm { t r } }$ of size $| D _ { i } ^ { \mathrm { t r } } |$ and a validation set $D _ { i } ^ { \mathrm { v a l } }$ of size $| D _ { i } ^ { \mathrm { v a l } } |$ , and $( \boldsymbol { a } _ { k } , \boldsymbol { b } _ { k } )$ stands for the $k ^ { \mathrm { t h } }$ input sample and its associated label.

The proposed DPDTO is evaluated using datasets including Diabetes and Boston following [79], and Heart, Iranian Churn, Productivity Prediction, and QSAR Bioconcentration from UCI Machine Learning Repository<sup>2</sup>. Due to space constraints, we could not include all experimental results in the main text. In this section, we present additional results. First, it is seen from Fig. 10 that the proposed DPDTO outperforms the state-of-the-art distributed trilevel optimization method DP+AFTO. This is because: 1) the proposed DPDTO constitutes the first differentially private trilevel optimization framework that provides theoretical guarantees for both convergence and privacy. 2) A theoretically grounded privacy-preserving cutting plane method is developed, which employs a single-level cutting plane approximation instead of the nested-layer strategy adopted in AFTO, thereby effectively mitigating approximation errors. In addition, it is shown in Fig. 11 that 1) the proposed method can be applied in strong privacy requirement, 2) increasing the privacy budget can result in a better performance, and 3) the periodic communication can be used in the proposed method, which can reduce the communication complexity. Moreover, it can be observed from Fig. 12 that relatively increase the clipping threshold can result in better performance. This occurs because an excessively small clipping threshold leads to severe truncation, thereby introducing additional bias.

## B Motivating Applications & Threat Model

Currently, preserving data privacy has become a critical imperative. For instance, prior work [23] has demonstrated that even when raw datasets are not directly disclosed, publicly accessible trained models remain vulnerable to privacy leakage attacks. Such vulnerabilities pose severe threats to genomic privacy, as adversaries may successfully infer patients’ sensitive genetic markers from the shared models. Similar privacy risks also arise in trilevel optimization. Although existing distributed trilevel methods avoid the direct transmission of raw data, the exchanged intermediate information may still expose sensitive private information, rendering these methods vulnerable to privacy leakage attacks. To address this critical vulnerability, we propose DPDTO, the first differentially private trilevel optimization framework. The proposed method is capable of efficiently solving the trilevel optimization problems in a distributed manner while effectively preserving data privacy. In this section, we first present several motivating applications of this work and subsequently discuss the threat model.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>https://archive.ics.uci.edu/</span></small>

![](images/page_20_chart_0.jpg)

(a) Diabetes

![](images/page_20_chart_2.jpg)

(b) Heart

![](images/page_20_chart_4.jpg)

(c) QSAR

Figure 11: The impact of various privacy budget ϵ and periodic communication on the performance of DPDTO in (a) Diabetes, (b) Heart, and (c) QSAR datasets on DRHO problem.

![](images/page_20_chart_7.jpg)

(a) Diabetes

![](images/page_20_chart_9.jpg)

(b) Heart

![](images/page_20_chart_11.jpg)

(c) QSAR

Figure 12: The impact of various clipping thresholds on the performance of DPDTO in (a) Diabetes, (b) Heart, and (c) QSAR datasets on DRHO problem.

## B.1 Robust Hyperparameter Optimization in Healthcare

In collaborative healthcare networks, hyperparameter optimization is essential for deploying reliable machine learning models [28, 21]. To ensure model reliability against unpredictable data distribution shifts or adversarial perturbations, robust hyperparameter optimization aims to learn robust machine learning models, which is naturally formulated as a trilevel optimization problem [79]. In such scenarios, sensitive patient data are distributed across hospitals. Although existing distributed trilevel optimization methods can be used without directly transferring raw data, they still face severe risks of privacy leakage. For instance, highly sensitive medical data (e.g., chest X-ray images) can be reconstructed from shared gradients via gradient inversion attacks [29]. This vulnerability motivates us to develop a differentially private trilevel optimization framework in this work.

## B.2 Domain Adaptation for Pretraining and Finetuning in Finance

Developing robust predictive models within decentralized financial ecosystems has become a critical trend [4]. To achieve high performance, these systems increasingly depend on the pretrain-finetune paradigm [47]. However, discrepancies between broad pretraining corpora and localized client data may lead to negative transfer. To alleviate negative transfer induced by distribution shifts across regional markets, domain adaptation through data reweighting aims to adaptively adjust the importance of pretraining samples, a process that can be naturally formulated as a trilevel optimization problem [15]. In real-world banking scenarios, proprietary financial records are typically siloed across institutions. While existing distributed trilevel optimization algorithms avoid the direct aggregation of raw data, they may still be vulnerable to potential privacy breaches. Specifically, adversaries can exploit communicated gradient updates to execute inversion attacks, potentially reconstructing highly sensitive tabular attributes, such as income information, credit-related features, and other privacy-critical financial indicators [88]. This security gap motivates us to develop a differentially private trilevel optimization framework.

## B.3 Robust OOD Generalization for Time Series Anomaly Detection

In industrial Internet of Things (IoT) and smart grid scenarios, time series anomaly detection plays a pivotal role in enabling early fault diagnosis and ensuring system reliability [116]. To enhance robustness under distribution shifts, trilevel optimization frameworks have been introduced for time series out-of-distribution (OOD) generalization [38]. In practical deployments, however, sensor data are typically stored locally on edge devices within isolated facility networks. Despite avoiding direct raw data sharing, existing distributed trilevel optimization methods may still expose sensitive time series information through intermediate transmissions during training models [71]. Therefore, investigating a privacy-preserving trilevel optimization framework is highly crucial and holds profound practical significance.

## B.4 Threat Model

In this work, we aim to preserve privacy when solving trilevel optimization problems. The proposed framework provides robust defenses against a variety of adversarial threat models, including: 1) an honest-but-curious server/master that passively exploits individual workers’ local information [51], 2) an untrusted client/worker that passively infers or actively extracts peer workers’ local data [105], and 3) an external adversary observing the final model [75]. Following the setting in [75], this work primarily focuses on record-level differential privacy for the joint dataset. However, the proposed framework can be easily adapted to user-level privacy by appropriately adjusting the sensitivities in Eqs. (5), (8), (13), (14), and (15), as discussed in [75].

## C Discussion

**Relationship with Federated Learning.** Standard federated learning is typically formulated as a distributed single-level optimization problem [113, 97], wherein clients and a central server iteratively communicate to optimize a machine learning model. The proposed DPDTO is closely related to federated learning, it can be conceptualized as differentially private federated trilevel learning. This is because the proposed framework also operates within a distributed setting involving clientserver/worker-master communication, and the periodic communication mechanisms can be effectively integrated into it (as shown by the results in Figs. 4 and 11). The fundamental distinction lies in that this work addresses a trilevel optimization problem, which is generally more challenging than conventional federated learning. In particular, the constraint in trilevel optimization is itself a bilevel optimization problem [27], and even finding a feasible solution in trilevel optimization is NP-hard. By contrast, traditional federated learning is often formulated as an unconstrained single-level optimization problem or single-level optimization problem with consensus constraints.

**Data Heterogeneity.** The proposed DPDTO framework is highly effective in tackling the challenge of data heterogeneity. In recent years, numerous studies have demonstrated that the adverse impacts of data heterogeneity in distributed optimization can be mitigated by leveraging bilevel optimization techniques. For instance, [17, 46] effectively alleviate data heterogeneity by formulating a distributionally robust optimization problem via a bilevel optimization framework. Additionally, [19] successfully addresses this issue by applying bilevel optimization driven meta-learning techniques to federated learning. In this paper, we develop a generalized distributed trilevel optimization framework capable of efficiently solving bilevel and trilevel problems with guaranteed data privacy, which can be naturally leveraged to alleviate the effects of data heterogeneity.

**Selecting Clipping Thresholds.** The clipping thresholds $c _ { x } , c _ { y } ,$ , and $c _ { z }$ control the trade-off between clipping distortion and the magnitude of privacy noise. In practice, these thresholds can be selected following the DC-SGD-E strategy [94]. Specifically, the gradient-norm distribution at each level is estimated using a differentially private histogram. The corresponding clipping threshold is then chosen to minimize the estimated total error, which accounts for both clipping distortion and the variance of the added privacy noise.

**Heterogeneous Privacy Requirements.** DPDTO can naturally accommodate heterogeneous privacy requirements by assigning each worker i an individual privacy budget $( \epsilon _ { i } , \delta _ { i } )$ and worker-specific noise multipliers $\sigma _ { x , i } , \sigma _ { y , i } , \sigma _ { z , i }$ . Specifically, with $q _ { 1 , i }   =   m _ { i } / M _ { i }$ and $q _ { 2 , i }   =   \widetilde { m } _ { i } / M _ { i }$ , the noise

Table 3: Notations and their meanings in this work.

| Notations | Meaning |
| --- | --- |
| n, [n] | Number of workers and worker index set {1,...,n} |
| f<sub>b</sub>,i(·) | Level-b local objective function at worker i, b ∈ [3], i ∈ [n] |
| x,y,z | First-, second-, and third-level optimization variables |
| d<sub>1</sub>,d<sub>2</sub>,d<sub>3</sub> | Dimensions of x,y,z, respectively |
| t, T, K | Current iteration, total iterations, and period of value-function/cutting plane updates |
| M, m, m˜ | Total number of data records and mini-batch sizes |
| ξ<sub>i</sub>,k,t | Random variable |
| ϑ, λ | Lagrange multipliers |
| C<sup>t</sup> | Feasible-region relaxation formed by the cutting planes at iteration t |
| C<sup>n</sup><sub>D</sub><sup>e</sup><sub>P</sub><sup>w</sup> | Newly generated differentially private cutting plane |
| a<sub>x</sub>,l,a<sub>y</sub>,l,a<sub>z</sub>,l | Quadratic coefficients of the l<sup>th</sup> cutting plane |
| b<sub>x</sub>,l,b<sub>y</sub>,l,b<sub>z</sub>,l,c<sub>l</sub> | Linear coefficients and scalar offset of the l<sup>th</sup> cutting plane |
| o<sub>l</sub>(x,y,z) | Constraint-residual function of the l<sup>th</sup> cutting plane |
| L<sub>λ</sub>(·), L<sub>λ</sub>,i(·) | Global and local Lagrangian functions of the cutting plane relaxation |
| clip<sub>cu</sub>(·), c<sub>u</sub> | Gradient-clipping operator and clipping threshold for u ∈ {x,y,z} |
| giu,t,∆iu,t,gtu | Clipped local gradient, privatized local update, and worker average for u ∈ {x,y,z} |
| ∆˜i<sub>y</sub>,t,∆˜iz,t | Privatized local gradients used in cutting plane and value-function updates |
| η<sub>x</sub>,η<sub>y</sub>,η<sub>z</sub> | Step sizes for updating the three level variables |
| v<sup>i</sup><sub>u</sub>,t,v˜i<sub>u</sub>,t,σ<sub>u</sub> | Gaussian noise vectors and corresponding noise multiplier for u ∈ {x,y,z} |
| HVXit,HVZit | Noisy Hessian-vector products for cutting plane construction |
| ϵ,δ | Privacy budget and failure probability of (ϵ,δ)-differential privacy |
| q1 = Mm ,q2 = Mm˜ | Sampling rates for variable updates and value-function/cutting plane updates |
| L | Parameter in L-smoothness |
| D<sub>x</sub>,D<sub>y</sub>,D<sub>z</sub> | Variable bounds in the iterative process |
| G<sub>x</sub>,G<sub>y</sub>,G<sub>z</sub> | Constants related to gradient boundedness G<sub>f</sub> |

multipliers can be calibrated as

$$
\operatorname* { m i n } \{ \sigma _ { x , i } , \sigma _ { y , i } , \sigma _ { z , i } \} \geq \sqrt { 3 q _ { 1 , i } ^ { 2 } T + 4 q _ { 2 , i } ^ { 2 } \left\lfloor { T / K } \right\rfloor } \frac { 2 \sqrt { \beta _ { 0 } \operatorname { l o g } ( 1 / \delta _ { i } ) } } { \epsilon _ { i } } .
$$

Consequently, the complete transcript associated with worker i satisfies $( \epsilon _ { i } , \delta _ { i } ) \text {-} \mathrm { D P } .$ Since workers hold disjoint local datasets, parallel composition provides heterogeneous worker-level privacy guarantees, a uniform system-level guarantee can also be stated as (max<sub>i</sub> ϵ<sub>i</sub>, max<sub>i</sub> δ<sub>i</sub>)-DP.

## D Proof of Theorem 4.3

**Theorem 4.3 (Asymptotic Convergence of the Cumulative Relaxation)** Let $c ^ { t }$ denote the cumulative feasible region by retaining all generated privacy-preserving cutting planes at $t ^ { \mathrm { t h } }$ iteration. It follows that $c ^ { t }$ is a relaxation of the original feasible region when $\phi ( \cdot )$ is L-smooth, and it converges as more cutting planes are added:

$$
\begin{array} { l } { \mathcal { H } = \{ { \bf { \it x } } , { \bf { \it y } } , { \bf { \it z } } | \phi ( { \bf { \it x } } , { \bf { \it y } } , { \bf { \it z } } ) \le 0 \} \subseteq \mathcal { C } ^ { l } = \{ { \bf { \it x } } , { \bf { \it y } } , { \bf { \it z } } | \mathbb { E } [ o _ { l } ( { \bf { \it x } } , { \bf { \it y } } , { \bf { \it z } } ) ] \le 0 , \forall l \} , } \\ { \mathcal { H } \subseteq \operatorname* { l i m } _ { t \to \infty } \downarrow \mathrel { \mathcal { C } ^ { t } } \subseteq \cdots \subseteq \mathcal { C } ^ { t } \subseteq \mathcal { C } ^ { t - 1 } \subseteq \cdots \subseteq \mathcal { C } ^ { 0 } . } \\ \end{array}\tag{22}
$$

**Proof:**

Defining functions $V ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } )$ and $\delta ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } )$ as:

$$
V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) = \boldsymbol { y } ^ { t } - \boldsymbol { y } _ { 0 } + \frac { \eta _ { \boldsymbol { y } } } { n \tilde { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \tilde { m } } \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) ,\tag{23}
$$

$$
\begin{aligned} &\delta(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t})\\ &= \hat{V}(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t}) - V(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t})\\ &= \frac{\eta_{\boldsymbol{y}}}{n \bar{m}} \sum_{i=1}^{n} \sum_{k=1}^{\bar{m}} \Big( \mathrm{clip}_{c_{\boldsymbol{y}}} (\nabla_{\boldsymbol{y}} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k})) - \nabla_{\boldsymbol{y}} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k}) \Big) + \frac{2 \eta_{\boldsymbol{y}} c_{\boldsymbol{y}}}{n \bar{m}} \sum_{i=1}^{n} \tilde{v}_{\boldsymbol{y}}^{i,t}.\\ \end{aligned}\tag{24}
$$

Given that the lower-level optimization problem serves as a soft constraint on the upper-level objective, it is common practice to approximate the lower-level solution using a single gradient descent step [83, 20, 61, 78, 87]. Consequently, we have

$$
\begin{aligned} &\mathbb{E}[\hat{\phi}(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t) - \phi(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)] \\&= \mathbb{E}\left[||V(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t) + \delta(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)||^2 - ||V(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)||^2\right] \\&= \mathbb{E}\left[2\langle V(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t), \delta(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)\rangle + ||\delta(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)||^2\right] \\&\leq 2\mathbb{E}\left[||V(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)||\cdot||\delta(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)||\right] + \mathbb{E}[||\delta(\boldsymbol{x}^t, \boldsymbol{y}^t, \boldsymbol{z}^t)||^2].\\ \end{aligned}\tag{25}
$$

In addition, based on the triangle inequality and Assumption 4.2, we have:

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | \nabla _ { \mathbf { y } } g _ { 2 , i } ( \mathbf { x } ^ { t } , \mathbf { y } _ { 0 } , \mathbf { z } ^ { t } , \xi _ { i , k } ) | | ] } \\ { } & { { } = \mathbb { E } [ | | \nabla _ { \mathbf { y } } f _ { 2 , i } ( \mathbf { x } ^ { t } , \mathbf { y } _ { 0 } , \mathbf { z } ^ { t } , \xi _ { i , k } ) + \vartheta \nabla _ { \mathbf { y } } f _ { 3 , i } ( \mathbf { x } ^ { t } , \mathbf { y } _ { 0 } , \mathbf { z } ^ { t } , \xi _ { i , k } ) - \vartheta \nabla _ { \mathbf { y } } f _ { 3 , i } ( \mathbf { x } ^ { t } , \mathbf { y } _ { 0 } , \mathbf { z } ^ { * } , \xi _ { i , k } ) | | ] } \\ { } & { { } \leq \mathbb { E } [ | | \nabla _ { \mathbf { y } } f _ { 2 , i } ( \mathbf { x } ^ { t } , \mathbf { y } _ { 0 } , \mathbf { z } ^ { t } , \xi _ { i , k } ) | | + \vartheta | | \nabla _ { \mathbf { y } } f _ { 3 , i } ( \mathbf { x } ^ { t } , \mathbf { y } _ { 0 } , \mathbf { z } ^ { t } , \xi _ { i , k } ) | | + \vartheta | | \nabla _ { \mathbf { y } } f _ { 3 , i } ( \mathbf { x } ^ { t } , \mathbf { y } _ { 0 } , \mathbf { z } ^ { * } , \xi _ { i , k } ) | | ] } \\ { } & { { } \leq ( 1 + 2 \vartheta ) \sqrt { G _ { f } } . } \\ \end{aligned}\tag{26}
$$

Applying the triangle inequality yields

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | V ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | ] } \\ { } & { { } \leq \mathbb { E } [ | | { { y } } ^ { t } - { { y } } _ { 0 } | | ] + \frac { \eta _ { { { \bf y } } } } { n \tilde { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \tilde { m } } \mathbb { E } [ | | \nabla _ { { { \bf y } } } g _ { 2 , i } ( { { x } } ^ { t } , { { \bf y } } _ { 0 } , { { z } } ^ { t } , \xi _ { i , k } ) | | ] } \\ { } & { { } \leq 2 \sqrt { D _ { { { \bf y } } } } + \eta _ { { { \bf y } } } ( 1 + 2 \vartheta ) \sqrt { G _ { f } } . } \\ \end{aligned}\tag{27}
$$

Furthermore, it follows that

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | \mathbf { c } { \operatorname { l i p } } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } , \mathbf { y } _ { 0 } , { z } , { \xi } _ { i , k } ) ) - \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } ^ { t } , \mathbf { y } _ { 0 } , { z } ^ { t } , { \xi } _ { i , k } ) | | ^ { 2 } ] } \\ { } & { { } \leq \mathbb { E } [ | | \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } ^ { t } , \mathbf { y } _ { 0 } , { z } ^ { t } , { \xi } _ { i , k } ) - \frac { c _ { \mathbf { y } } } { | | \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } ^ { t } , \mathbf { y } _ { 0 } , { z } ^ { t } , { \xi } _ { i , k } ) | | } \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } ^ { t } , \mathbf { y } _ { 0 } , { z } ^ { t } , { \xi } _ { i , k } ) | | ^ { 2 } ] } \\ { } & { { } = \mathbb { E } [ | | \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } ^ { t } , \mathbf { y } _ { 0 } , { z } ^ { t } , { \xi } _ { i , k } ) | | ^ { 2 } | | 1 - \frac { c _ { \mathbf { y } } } { | | \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } ^ { t } , \mathbf { y } _ { 0 } , { z } ^ { t } , { \xi } _ { i , k } ) | | } | | ^ { 2 } ] } \\ { } & { { } \leq \mathbb { E } [ | | \nabla _ { \mathbf { y } } g _ { 2 , i } ( { x } ^ { t } , \mathbf { y } _ { 0 } , { z } ^ { t } , { \xi } _ { i , k } ) | | ^ { 2 } ] . } \\ \end{aligned}\tag{28}
$$

By combining $\mathbb { E } [ \tilde { v } _ { \pmb { y } } ^ { i , t } ] = 0$ with Eqs. (24)-(28), we can get:

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } = \frac { \eta _ { y } ^ { 2 } } { n ^ { 2 } \tilde { m } ^ { 2 } } \mathbb { E } [ | | \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \tilde { m } } \mathrm { c l p } _ { c _ { \boldsymbol { y } } } ( \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) ) - \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) | | ^ { 2 } ] } \\ { } & { { } + \frac { 4 \eta _ { y } ^ { 2 } c _ { \boldsymbol { y } } ^ { 2 } } { n ^ { 2 } \tilde { m } ^ { 2 } } \mathbb { E } [ | | \sum _ { i = 1 } ^ { n } \tilde { c } _ { \boldsymbol { y } } ^ { i , t } | | ^ { 2 } ] } \\ { } & { { } \leq \frac { \eta _ { y } ^ { 2 } } { n \tilde { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \tilde { m } } \mathbb { E } [ | ( \mathrm { l e l p } _ { c _ { \boldsymbol { y } } } ( \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) ) - \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) | | ^ { 2 } ] } \\ { } & { { } + \frac { 4 \eta _ { y } ^ { 2 } c _ { \boldsymbol { y } } ^ { 2 } } { n ^ { 2 } \tilde { m } ^ { 2 } } \mathbb { E } [ | | \sum _ { i = 1 } ^ { n } \tilde { v } _ { \boldsymbol { y } } ^ { i , t } | | ^ { 2 } ] } \\ { } & { { } \leq \frac { \eta _ { y } ^ { 2 } } { n \tilde { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \tilde { m } } \mathbb { E } [ | | \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) | | ^ { 2 } ] + \frac { 4 \eta _ { y } ^ { 2 } c _ { \boldsymbol { y } } ^ { 2 } } { n ^ { 2 } \tilde { m } ^ { 2 } } \sum _ { i = 1 }  \end{aligned}\tag{29}
$$

Furthermore, it follows from Eq. (29) that $\begin{array} { r } { \mathbb { E } [ | | \delta ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) | | ] \leq \eta _ { \pmb { y } } \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { \pmb { y } } { } ^ { 2 } \sigma _ { \pmb { y } } ^ { 2 } d _ { 2 } } { n \tilde { m } ^ { 2 } } } . } \end{array}$ . By substituting this into Eqs. (25) and (27), we arrive at

$$
\begin{aligned} { } & { { } \mathbb { E } [ \hat { \phi } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) - \phi ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ] } \\ { } & { { } \quad = \mathbb { E } [ | | V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) + \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } - | | V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \quad = \mathbb { E } [ 2 \langle V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) , \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) \rangle + | | \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \quad \leq \mathbb { E } [ 2 | | V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | \cdot | | \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | + | | \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \quad \leq 2 \eta _ { y } \sqrt { ( 1 { + } 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } \sigma _ { y } ^ { 2 } d _ { y } ^ { 2 } } { n \tilde { n } ^ { 2 } } } ( 2 \sqrt { D _ { y } } { + } \eta _ { y } L ( 1 + 2 \vartheta ) \sqrt { G _ { f } } ) { + } \eta _ { y } ^ { 2 } ( ( 1 { + } 2 \vartheta ) ^ { 2 } G _ { f } { + } \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { n \tilde { n } ^ { 2 } } ) } \\ { } & { { } \quad { + } 4 \eta _ { y } \sqrt { ( 1 { + } 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } \sigma _ { y } ^ { 2 } d _ { y } ^ { 2 } } { n \tilde { n } ^ { 2 } } } \sqrt { D _ { y } } } \\ { } & { { } \quad { + } \eta _ { y } ^ { 2 } ( 2 L ( 1 + 2 \vartheta ) \sqrt { G _ { f } } \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y  \end{aligned}\tag{30}
$$

Then, we define $J _ { V } ( { \pmb x } , { \pmb y } , z ) , J _ { \hat { V } } ( { \pmb x } , { \pmb y } , z ) , J _ { \delta } ( { \pmb x } , { \pmb y } , z )$ as:

$$
J _ { V } ( \pmb { x } , \pmb { y } , z ) = \left[ \frac { \partial V ( \pmb { x } , \pmb { y } , z ) } { \partial x } , \frac { \partial V ( \pmb { x } , \pmb { y } , z ) } { \partial y } , \frac { \partial V ( \pmb { x } , \pmb { y } , z ) } { \partial z } \right] ,\tag{31}
$$

$$
J _ { \hat { V } } ( \boldsymbol { x } , \boldsymbol { y } , z ) = \left[ \frac { \partial \hat { V } ( \boldsymbol { x } , \boldsymbol { y } , z ) } { \partial x } , \frac { \partial \hat { V } ( \boldsymbol { x } , \boldsymbol { y } , z ) } { \partial y } , \frac { \partial \hat { V } ( \boldsymbol { x } , \boldsymbol { y } , z ) } { \partial z } \right] ,\tag{32}
$$

$$
J _ { \delta } ( \boldsymbol { x } , \boldsymbol { y } , z ) = J _ { V } ( \boldsymbol { x } , \boldsymbol { y } , z ) - J _ { \dot { V } } ( \boldsymbol { x } , \boldsymbol { y } , z ) = \left[ \frac { \partial \delta ( \boldsymbol { x } , \boldsymbol { y } , z ) } { \partial x } , \frac { \partial \delta ( \boldsymbol { x } , \boldsymbol { y } , z ) } { \partial y } , \frac { \partial \delta ( \boldsymbol { x } , \boldsymbol { y } , z ) } { \partial z } \right] .\tag{33}
$$

Applying the triangle inequality in conjunction with the L-smoothness property, we obtain:

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | J _ { V } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ] } \\ { } & { { } \quad \leq \mathbb { E } \left[ | | \frac { \partial V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) } { \partial \boldsymbol { x } } | | \right] + \mathbb { E } \left[ | | \frac { \partial V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) } { \partial \boldsymbol { y } } | | \right] + \mathbb { E } \left[ | | \frac { \partial V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) } { \partial \boldsymbol { z } } | | \right] } \\ { } & { { } \quad \leq \frac { \eta _ { \mathbf { y } } } { n \tilde { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \tilde { m } } \mathbb { E } [ | | \nabla _ { x y } ^ { 2 } g _ { 2 , i } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t + 1 } , \xi _ { k } ) | | ] + 1 } \\ { } & { { } \quad + \frac { \eta _ { \mathbf { y } } } { n \tilde { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \tilde { m } } \mathbb { E } [ | | \nabla _ { z y } ^ { 2 } g _ { 2 , i } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t + 1 } , \xi _ { k } ) | | ] } \\ { } & { { } \quad = 1 + 2 \eta _ { \mathbf { y } } L , } \\ \end{aligned}\tag{34}
$$

and we have that

$$
\begin{aligned} &\frac{\partial \delta(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t})}{\partial \boldsymbol{x}}\\ &= \frac{\eta_{\boldsymbol{y}}}{n \tilde{m}} \sum_{i=1}^{n} \sum_{k=1}^{\tilde{m}} \frac{\partial \left( \mathrm{clip}_{c_{\boldsymbol{y}}}(\nabla_{\boldsymbol{y}} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k})) - \nabla_{\boldsymbol{y}} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k}) \right)}{\partial \boldsymbol{x}}\\ &= \frac{\eta_{\boldsymbol{y}}}{n \tilde{m}} \sum_{i=1}^{n} \sum_{k=1}^{\tilde{m}} \left( J_{\mathrm{clip}}(\nabla_{\boldsymbol{y}} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k})) \cdot \nabla_{xy}^{2} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k}) \right)\\ &- \frac{\eta_{\boldsymbol{y}}}{n \tilde{m}} \sum_{i=1}^{n} I \cdot \nabla_{xy}^{2} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k})\\ &= \frac{\eta_{\boldsymbol{y}}}{n \tilde{m}} \sum_{i=1}^{n} \sum_{k=1}^{\tilde{m}} \left( (J_{\mathrm{clip}}(\nabla_{\boldsymbol{y}} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k})) - I) \cdot \nabla_{xy}^{2} g_{2,i}(\boldsymbol{x}^{t}, \boldsymbol{y}_{0}, \boldsymbol{z}^{t}, \xi_{i,k}) \right).\\ \end{aligned}\tag{35}
$$

Based on triangle inequality, we can obtain the following inequality:

$$
\begin{aligned} &\mathbb{E}\left[\left\|\frac{\partial\delta(\boldsymbol{x}^{t},\boldsymbol{y}^{t},\boldsymbol{z}^{t})}{\partial\boldsymbol{x}}\right\|\right]\\ &\leq \frac{\eta_{\boldsymbol{y}}}{n\bar{m}}\sum_{i=1}^{n}\sum_{k=1}^{\bar{m}}\mathbb{E}[||J_{\mathrm{clip}}(\nabla_{\boldsymbol{y}}g_{2,i}(\boldsymbol{x}^{t+1},\boldsymbol{y}_{0},\boldsymbol{z}^{t},\xi_{i,k}))-I||\cdot||\nabla_{xy}^{2}g_{2,i}(\boldsymbol{x}^{t},\boldsymbol{y}_{0},\boldsymbol{z}^{t},\xi_{i,k})||].\\ \end{aligned}\tag{36}
$$

Combining the triangle inequality with the boundedness of the clipping operator $( J _ { \mathrm { c l i p } } ( \cdot ) \leq 1 )$ , it follows that:

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | J _ { \operatorname { c l i p } } ( \nabla _ { \pmb { y } } g _ { 2 , i } ( \pmb { x } ^ { t } , \pmb { y } _ { 0 } , \pmb { z } ^ { t } , \xi _ { i , k } ) ) - I | | ] } \\ { } & { { } \leq \mathbb { E } [ | | J _ { \operatorname { c l i p } } ( \nabla _ { \pmb { y } } g _ { 2 , i } ( \pmb { x } ^ { t } , \pmb { y } _ { 0 } , \pmb { z } ^ { t } , \xi _ { i , k } ) ) | | + | | I | | ] } \\ { } & { { } \leq 2 . } \\ \end{aligned}\tag{37}
$$

Integrating the L-smoothness property with Eqs. (36) and (37), we obtain:

$$
\mathbb { E } \left[ \left\| \frac { \partial \delta ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) } { \partial \pmb { x } } \right\| \right] \leq 2 \eta _ { \pmb { y } } L .\tag{38}
$$

Likewise, it can be derived that

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | \frac { \partial \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) } { \partial \boldsymbol { z } } | | ] } \\ { } & { { } = \mathbb { E } [ | | \frac { \eta _ { y } } { n \hat { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \hat { m } } \left( J _ { \operatorname { c l i p } } ( \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) ) - I \right) \cdot \nabla _ { z y } ^ { 2 } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) | | ] } \\ { } & { { } \leq \frac { \eta _ { y } } { n \hat { m } } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { \hat { m } } \mathbb { E } [ | | J _ { \operatorname { c l i p } } ( \nabla _ { \boldsymbol { y } } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) ) - I | | \cdot | | \nabla _ { z y } ^ { 2 } g _ { 2 , i } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } _ { 0 } , \boldsymbol { z } ^ { t } , \xi _ { i , k } ) | | ] } \\ { } & { { } \leq 2 \eta _ { \boldsymbol { y } } L . } \\ \end{aligned}\tag{39}
$$

According to Eq. (36), Eq. (39), and $\begin{array} { r } { \frac { \partial \delta ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) } { \partial \pmb { y } } = \pmb { 0 } } \end{array}$ , we have:

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | J _ { \delta } ( { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) | | ] } \\ { } & { { } \leq \mathbb { E } \left[ \left\| \frac { \partial \delta ( { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) } { \partial { x } } \right\| + \left\| \frac { \partial \delta ( { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) } { \partial { y } } \right\| + \left\| \frac { \partial \delta ( { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) } { \partial { z } } \right\| \right] } \\ { } & { { } \leq 4 \eta _ { { y } } L . } \\ \end{aligned}\tag{40}
$$

Based on the definition of $\nabla \hat { \phi } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } )$ and $\nabla \phi ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } )$ , we have:

$$
\begin{aligned} &\nabla \hat { \phi } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) - \nabla \phi ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } )\\ &= 2 J _ { V } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ^ { \top } \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) + 2 J _ { \delta } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ^ { \top } V ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } )\\ &+ 2 J _ { \delta } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ^ { \top } \delta ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) .\\ \end{aligned}\tag{41}
$$

By combining Eq. (41) with the triangle inequality, we can get:

$$
\begin{aligned} { } & { { } | | \nabla \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) - \nabla \phi ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | } \\ { } & { { } \leq 2 | | J _ { V } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ^ { \top } \delta ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | + 2 | | J _ { \delta } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ^ { \top } V ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | } \\ { } & { { } + 2 | | J _ { \delta } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ^ { \top } \delta ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | } \\ { } & { { } \leq 2 | | J _ { V } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | \cdot | | \delta ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | + 2 | | J _ { \delta } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | \cdot | | V ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | } \\ { } & { { } + 2 | | J _ { \delta } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | \cdot | | \delta ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) | | . } \\ \end{aligned}\tag{42}
$$

Hence, we arrive at the following bound:

$$
\begin{aligned} & | | \nabla \hat { \phi } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) - \nabla \phi ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | \\& \leq \left( 2 \eta _ { \boldsymbol { y } } + 4 \eta _ { \boldsymbol { y } } ^ { 2 } L \right) \cdot \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { \boldsymbol { y } } { } ^ { 2 } \sigma _ { \boldsymbol { y } } ^ { 2 } d _ { 2 } } { n \bar { m } ^ { 2 } } } + 8 \eta _ { \boldsymbol { y } } L \left( 2 \sqrt { D _ { \boldsymbol { y } } } + \eta _ { \boldsymbol { y } } ( 1 + 2 \vartheta ) \sqrt { G _ { f } } \right) \\& + 8 \eta _ { \boldsymbol { y } } ^ { 2 } L \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { \boldsymbol { y } } { } ^ { 2 } \sigma _ { \boldsymbol { y } } ^ { 2 } d _ { 2 } } { n \bar { m } ^ { 2 } } } \\& = \eta _ { \boldsymbol { y } } \left( 2 \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { \boldsymbol { y } } { } ^ { 2 } \sigma _ { \boldsymbol { y } } ^ { 2 } d _ { 2 } } { n \bar { m } ^ { 2 } } } + 1 6 L \sqrt { D _ { \boldsymbol { y } } } \right) \\& + \eta _ { \boldsymbol { y } } ^ { 2 } \left( 8 L ( 1 + 2 \vartheta ) \sqrt { G _ { f } } + 1 2 L \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { \boldsymbol { y } } { } ^ { 2 } \sigma _ { \boldsymbol { y } } ^ { 2 } d _ { 2 } } { n \bar { m } ^ { 2 } } } \right) .\end{aligned}\tag{43}
$$

Consequently, it follows that:

$$
\begin{aligned} { } & { { } \left[ \begin{array} { l } { \mathbb { E } [ \nabla _ { \mathbf { x } } \hat { \phi } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) - \nabla _ { \mathbf { x } } \phi ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { \mathbf { y } } \hat { \phi } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) - \nabla _ { \mathbf { y } } \phi ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { \mathbf { z } } \hat { \phi } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) - \nabla _ { \mathbf { z } } \phi ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) ] } \\ \end{array} \right] ^ { \top } \left[ \begin{array} { l } { \mathbf { x } - \mathbf { x } ^ { t } } \\ { \mathbf { y } - \mathbf { y } ^ { t } } \\ { z - z ^ { t } } \\ \end{array} \right] } \\ { } & { { } \leq | | \nabla \hat { \phi } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) - \nabla \phi ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) | | \cdot ( | | \mathbf { x } - \mathbf { x } ^ { t } | | + | | \mathbf { y } - \mathbf { y } ^ { t } | | + | | z - z ^ { t } | | ) } \\ { } & { { } \leq \eta _ { y } \left( 4 \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { \eta \widetilde { m } ^ { 2 } } } + 3 2 L \sqrt { D _ { \mathbf { y } } } \right) \left( \sqrt { D _ { \mathbf { z } } } + \sqrt { D _ { \mathbf { y } } } + \sqrt { D _ { \mathbf { z } } } \right) } \\ { } & { { } + \eta _ { y } ^ { 2 } \left( 1 6 L ( 1 + 2 \vartheta ) \sqrt { G _ { f } } + 2 4 L \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { \eta \widetilde { m } ^ { 2 } } } \right) \left( \sqrt { D _ { \mathbf { z } } } + \sqrt { D _ { \mathbf { y } } } + \sqrt { D _ { \mathbf { z } } } \right) . } \\ \end{aligned}\tag{44}
$$

For a function satisfying the L-smoothness property, it follows that:

$$
\begin{aligned} &\phi(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t}) + \left[ \begin{array}{c} \nabla_{\boldsymbol{x}} \phi(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t}) \\ \nabla_{\boldsymbol{y}} \phi(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t}) \\ \nabla_{\boldsymbol{z}} \phi(\boldsymbol{x}^{t}, \boldsymbol{y}^{t}, \boldsymbol{z}^{t}) \end{array} \right]^{\top} \left[ \begin{array}{c} \boldsymbol{x} - \boldsymbol{x}^{t} \\ \boldsymbol{y} - \boldsymbol{y}^{t} \\ \boldsymbol{z} - \boldsymbol{z}^{t} \end{array} \right] \\&- \frac{L}{2} ||\boldsymbol{x} - \boldsymbol{x}^{t}||^{2} - \frac{L}{2} ||\boldsymbol{y} - \boldsymbol{y}^{t}||^{2} - \frac{L}{2} ||\boldsymbol{z} - \boldsymbol{z}^{t}||^{2} \leq \phi(\boldsymbol{x}, \boldsymbol{y}, \boldsymbol{z}).\end{aligned}\tag{45}
$$

Based on Eq. (45), we can get

$$
\begin{aligned} { } & { { } \mathbb { E } [ \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ] + [ \begin{array} { l } { \mathbb { E } [ \nabla _ { { { x } } } \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { { { y } } } \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { { { x } } } \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ] } \\ \end{array} ] ^ { \top } [ \begin{array} { l } { { { x } } - { { x } } ^ { t } } \\ { { { y } } - { { y } } ^ { t } } \\ { { { z } } - { { z } } ^ { t } } \\ \end{array} ] } \\ { } & { { } - \frac { L } { 2 } | | { { x } } - { { x } } ^ { t } | | ^ { 2 } - \frac { L } { 2 } | | { { y } } - { { y } } ^ { t } | | ^ { 2 } - \frac { L } { 2 } | | { { z } } - { { z } } ^ { t } | | ^ { 2 } } \\ { } & { { } \leq \phi ( { { x } } , { { y } } , { { y } } , { { z } } ) + \mathbb { E } [ \hat { \phi } ( { { x } } ^ { t } , { { z } } ^ { t } ) , { { y } } ^ { t } , { { z } } ^ { t } ) - \phi ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ] } \\ { } & { { } + [ \begin{array} { l } { \mathbb { E } [ \nabla _ { { { x } } } \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) - \nabla _ { { { x } } } \phi ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { { { y } } } \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) - \nabla _ { { { y } } } \phi ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { { { z } } } \hat { \phi } ( { { x } } ^ { t } , { { y } } ^ { t } , { { z } } ^ { t } ) - \nabla _ { { { z } } } \phi ( { { x } } ^ { t } , { { y } } ^ { t } , \end{array} \end{aligned}\tag{46}
$$

Thus, for any point belongs to the original feasible region $\mathcal { H } = \{ \pmb { x } , \pmb { y } , z | \phi ( \pmb { x } , \pmb { y } , z ) \leq 0 \}$ , it always satisfied that

$$
\begin{aligned} { } & { { } \mathbb { E } [ \hat { \phi } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ] + [ \begin{array} { l } { \mathbb { E } [ \nabla _ { \boldsymbol { x } } \hat { \phi } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { \boldsymbol { y } } \hat { \phi } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ] } \\ { \mathbb { E } [ \nabla _ { \boldsymbol { x } } \hat { \phi } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ] } \\ \end{array} ] ^ { \top } [ \begin{array} { l } { \boldsymbol { x } - \boldsymbol { x } ^ { t } } \\ { \boldsymbol { y } - \boldsymbol { y } ^ { t } } \\ { \boldsymbol { z } - \boldsymbol { z } ^ { t } } \\ \end{array} ] } \\ { } & { { } - \frac { L } { 2 } | | \boldsymbol { x } - \boldsymbol { x } ^ { t } | | ^ { 2 } - \frac { L } { 2 } | | \boldsymbol { y } - \boldsymbol { y } ^ { t } | | ^ { 2 } - \frac { L } { 2 } | | \boldsymbol { z } - \boldsymbol { z } ^ { t } | | ^ { 2 } } \\ { } & { { } \leq 4 \eta _ { y } \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { n \tilde { n } ^ { 2 } } \sqrt { D _ { y } } } } \\ { } & { { } + \eta _ { y } ^ { 2 } ( 2 ( 1 + 2 \vartheta ) \sqrt { G _ { f } } \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { n \tilde { n } ^ { 2 } } } + ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { n \tilde { n } ^ { 2 } } ) } \\ { } & { { } + \eta _ { y } ( 2 \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } d _ { 2 } } { n \tilde { n } ^ { 2 } } } + 1 6 L \sqrt { D _ { y } } ) ( \sqrt { D _ { x } } + \sqrt { D _ { y } } + \sqrt { D _ { z } } ) } \\ { } & { { } + \eta _ { y } ^ { 2 } ( 1 6 L ( 1 + 2 \vartheta ) \sqrt { G _ { f } } + 2 4 L \sqrt { ( 1 + 2 \vartheta ) ^ { 2 } G _ { f } + \frac { 4 c _ { y }  \end{aligned}\tag{47}
$$

Moreover, as $\begin{array} { r c l } { \mathbb { E } [ \frac { 1 } { n } \sum _ { i = 1 } ^ { n } H V X _ { i } ^ { t } ] } & { = } & { \nabla _ { \mathbf { z } } \hat { \phi } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) , \quad 2 \hat { V } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) \quad = \quad \nabla _ { \mathbf { \mathit { y } } } \hat { \phi } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) } \\ \end{array}$ $\begin{array} { r } { \mathbb { E } [ \frac { 1 } { n } \sum _ { i = 1 } ^ { n } H V Z _ { i } ^ { t } ] \; = \; \nabla _ { \pmb { z } } \hat { \phi } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) } \end{array}$ , combining with Eqs. (10) and (47), we can conclude that the proposed privacy-preserving cutting planes can form a relaxation for the original feasible region: $\{ \mathcal { H } \; = \; \bar { \{ \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } | \phi ( \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } ) \; \leq \; 0 \} } \; \subseteq \; \mathcal { C } ^ { t } \; = \; \{ \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } | \mathbb { E } [ o _ { l } ( \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } ) ] \; \leq \; 0 , \bar { \forall } l \}$ . Moreover, we can derive that with additional cutting planes are added, the relaxation is convergent $\mathcal { H } \subseteq \operatorname { l i m } _ { t \to \infty } \downarrow \mathrel { { \mathcal { C } ^ { t } \subseteq \cdots \subseteq \mathcal { C } ^ { t } \subseteq \mathcal { C } ^ { t - 1 } \subseteq \cdots \subseteq \tilde { \mathcal { C } } ^ { 0 } } }$

**Remark D.1** In conventional cutting plane methods $( e . g . ,   [ 4 I ,   6 5 ,   6 3 ,   3 8 ,   4 2 J )$ , the transmission of local information, such as gradients, during the generation of cutting planes poses a potential risk of data privacy leakage. The cutting plane method proposed in this paper provides data privacy guarantees. First, during the computation of $\hat { \phi } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } )$ , we transmit the local information $\tilde { \Delta } _ { y } ^ { i , t }$ protected by differential privacy, thereby ensuring data privacy at this stage. Furthermore, we consider the potential information leakage associated with the transmission of Hessian-vector products [66, 24]. By leveraging the L-smoothness, we establish that the second-order information is bounded: $\begin{array} { r } { | | \frac { 1 } { \tilde { m } } \sum _ { k = 1 } ^ { \tilde { m } } \nabla _ { x \pmb { y } } ^ { 2 } g _ { 2 , i } ( \pmb { x } ^ { t } , \pmb { y } _ { 0 } , \pmb { z } ^ { t } , \xi _ { i , k , t } ) \cdot \pmb { w } _ { i , k } ^ { t } | | \leq \frac { 1 } { \tilde { m } } \sum _ { k = 1 } ^ { \tilde { m } } | | \nabla _ { x \pmb { y } } ^ { 2 } g _ { 2 , i } ( \pmb { x } ^ { t } , \pmb { y } _ { 0 } , \pmb { z } ^ { t } , \xi _ { i , k , t } ) | | } \end{array}$ $| | \pmb { w } _ { i , k } ^ { t } | | \leq L | | \bar { \Delta } ^ { t } | |$ and $\begin{array} { r } { | | \frac { 1 } { \tilde { m } } \sum _ { k = 1 } ^ { \tilde { m } } \nabla _ { \pmb { z } \pmb { y } } ^ { 2 } g _ { 2 , i } ( \pmb { x } ^ { t } , \pmb { y } _ { 0 } , \pmb { z } ^ { t } , \xi _ { i , k , t } ) \cdot \pmb { w } _ { i , k } ^ { t } | | \leq L | | \bar { \Delta } ^ { t } | | , } \end{array}$ , the sensitivity can be expressed as $\frac { 2 L | | \bar { \Delta } ^ { t } | | } { \tilde { m } }$ . Consequently, Gaussian noise is injected during this process to further safeguard data privacy. Meanwhile, we analytically demonstrate in Theorem 4.3 that the proposed method constitutes a convergent relaxation. To the best of our knowledge, our proposed method is the first cutting plane approach equipped with privacy guarantees. It is worth noting that a naive combination of differential privacy techniques with existing cutting plane methods fails to provide any theoretical guarantees (e.g., valid feasible region relaxation). This is primarily because the underlying process is highly complex, involving operations such as clipping, noise injection, and inter-node communication.

## E Proof of Theorem 4.4

**Theorem 4.4 (Non-Asymptotic Convergence of DPDTO)** Under Assumptions 4.1 and 4.2, let step-sizes $\begin{array} { r } { \eta _ { \pmb x } = \eta _ { \pmb y } = \eta _ { \pmb z } = \frac { 1 } { \sqrt { T } } } \end{array}$ , we can derive:

$$
\begin{array} { l } { \sum _ { t = 0 } ^ { T - 1 } \frac { | | \nabla L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } } { T } \leq \frac { ( 4 L _ { \lambda } ( \mathbf { x } _ { 0 } , \mathbf { y } _ { 0 } , \mathbf { z } _ { 0 } ) - f ^ { * } ) } { \sqrt { T } } + \left( \frac { 2 G _ { x } ^ { 4 } } { c _ { x } ^ { 2 } } + \frac { 4 G _ { y } ^ { 4 } } { c _ { y } ^ { 2 } } + \frac { 4 G _ { z } ^ { 4 } } { c _ { z } ^ { 2 } } \right) } \\ { + \frac { 2 \hat { L } ^ { 2 } ( c _ { x } ^ { 2 } + c _ { y } ^ { 2 } + c _ { z } ^ { 2 } ) } { \sqrt { T } } + \frac { 8 \hat { L } ^ { 2 } } { \sqrt { T } } \left( \frac { d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { n m ^ { 2 } } + \frac { d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { n m ^ { 2 } } + \frac { d _ { 3 } c _ { z } ^ { 2 } \sigma _ { z } ^ { 2 } } { n m ^ { 2 } } \right) } \\ { + \frac { \hat { L } ^ { 2 } } { T } \left( 1 8 c _ { x } ^ { 2 } + 1 2 c _ { y } ^ { 2 } + \frac { 2 4 d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { n m ^ { 2 } } + \frac { 1 6 d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { n m ^ { 2 } } + \frac { 4 8 d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { m ^ { 2 } } + \frac { 3 2 d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { m ^ { 2 } } \right) , } \\ \end{array}\tag{48}
$$

where $c _ { x } , c _ { y } , c _ { z }$ are clipping thresholds, $d _ { 1 } , d _ { 2 } , d _ { 3 }$ are the dimensions of each level variables, $f ^ { * } =$ min $L _ { \lambda } ( { \pmb x } , { \pmb y } , z )$ , Lˆ is a constant related to L-smoothness, $G _ { x } , G _ { y } , G _ { z }$ are the constants related to the gradient boundedness $G _ { f }$ , m is the batch size, n is the number of workers in distributed systems.

## Proof:

To facilitate the proof of Theorem 4.4, we first provide three key lemmas as follows.

**Lemma E.1** In $( t + 1 ) ^ { \mathrm { t h } }$ iteration, the discrepancy between the local and global variables is upper bounded as follows:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \mathbf { \mathbf { \mathbf { \mathbf { x } } } } ^ { i , t + 1 } - \mathbf { \mathbf { \mathbf { \mathbf { x } } } } ^ { t + 1 } | | ^ { 2 } ] \leq \eta _ { \mathbf { \mathbf { \mathbf { \mathbf { x } } } } } ^ { 2 } \left( c _ { \mathbf { \mathbf { \mathbf { \mathbf { x } } } } } ^ { 2 } + \frac { d _ { 1 } c _ { \mathbf { \mathbf { \mathbf { \mathbf { x } } } } } ^ { 2 } \sigma _ { \mathbf { \mathbf { \mathbf { \mathbf { x } } } } } ^ { 2 } } { m ^ { 2 } } \right) ,\tag{49}
$$

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \mathbf { y } ^ { i , t + 1 } - \mathbf { y } ^ { t + 1 } | | ^ { 2 } ] \leq \eta _ { \mathbf { y } } ^ { 2 } \left( c _ { \mathbf { y } } ^ { 2 } + \frac { d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { m ^ { 2 } } \right) .\tag{50}
$$

**Proof of Lemma E.1:**

First, according to Eq. (13), Eq. (16), and triangle inequality, we can derive that

$$
\begin{aligned} { } & { { } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \pmb { x } ^ { i , t + 1 } - \pmb { x } ^ { t + 1 } | | ^ { 2 } ] } \\ { } & { { } = \frac { \eta _ { \pmb { x } } ^ { 2 } } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \Delta _ { \pmb { x } } ^ { i , t } - \bar { g } _ { \pmb { x } } ^ { t } | | ^ { 2 } ] } \\ { } & { { } \leq \frac { \eta _ { \pmb { x } } ^ { 2 } } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \Delta _ { \pmb { x } } ^ { i , t } | | ^ { 2 } - | | \bar { g } _ { \pmb { x } } ^ { t } | | ^ { 2 } ] } \\ { } & { { } \leq \frac { \eta _ { \pmb { x } } ^ { 2 } } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \Delta _ { \pmb { x } } ^ { i , t } | | ^ { 2 } ] . } \\ \end{aligned}\tag{51}
$$

Building upon the definition of $\Delta _ { x } ^ { i , t }$ , and $\mathbb { E } \left[ v _ { \pmb { x } } ^ { i , t } \right] = 0$ , we can obtain:

$$
\begin{aligned} { } & { { } \mathbb { E } \left[ | | \Delta _ { \mathbf { z } } ^ { i , t } | | ^ { 2 } \right] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { m } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) + \frac { 2 c _ { \mathbf { z } } } { m } v _ { \mathbf { z } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { m } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) \right\| ^ { 2 } \right] + \mathbb { E } \left[ \left\| \frac { 2 c _ { \mathbf { z } } } { m } v _ { \mathbf { z } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } \leq \mathbb { E } \left[ \frac { 1 } { m } \sum _ { k = 1 } ^ { m } | | \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) | | ^ { 2 } \right] + \frac { 4 c _ { \mathbf { z } } ^ { 2 } } { m ^ { 2 } } \sum _ { k = 1 } ^ { m } \mathbb { E } \left[ | | v _ { \mathbf { z } } ^ { i , t } | | ^ { 2 } \right] } \\ { } & { { } \leq c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { m ^ { 2 } } . } \\ \end{aligned}\tag{52}
$$

Then, by combining Eq. (51) with Eq. (52), we have:

$$
\frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | { { \mathbf { { x } } } } ^ { i , t + 1 } - { { \mathbf { { x } } } } ^ { t + 1 } | | ] \leq \frac { \eta _ { { \mathbf { { z } } } } ^ { 2 } } { n } \sum _ { i = 1 } ^ { n } \left( c _ { { \mathbf { { z } } } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { { \mathbf { { z } } } } ^ { 2 } \sigma _ { { \mathbf { { z } } } } ^ { 2 } } { m ^ { 2 } } \right) \leq \eta _ { { \mathbf { { z } } } } ^ { 2 } \left( c _ { { \mathbf { { z } } } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { { \mathbf { { z } } } } ^ { 2 } \sigma _ { { \mathbf { { z } } } } ^ { 2 } } { m ^ { 2 } } \right) .\tag{53}
$$

Similarly, applying Eqs. (14) and (16) in conjunction with the triangle inequality, we can derive that:

$$
\begin{aligned} { } & { { } \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \mathbf { y } ^ { i , t + 1 } - \mathbf { y } ^ { t + 1 } | | ^ { 2 } ] } \\ { } & { { } = \frac { \eta _ { y } ^ { 2 } } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \Delta _ { y } ^ { i , t } - \bar { g } _ { y } ^ { t } | | ^ { 2 } ] } \\ { } & { { } \leq \frac { \eta _ { y } ^ { 2 } } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \Delta _ { y } ^ { i , t } | | ^ { 2 } ] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { m } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { x } ^ { i , k , t } ) ) + \frac { 2 c _ { \mathbf { y } } } { m } v _ { y } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } \leq \mathbb { E } \left[ \frac { 1 } { m } \sum _ { k = 1 } ^ { m } | | \operatorname { c l i p } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { x } ^ { i , k , t } ) ) | | ^ { 2 } \right] + \frac { 4 c _ { \mathbf { y } } ^ { 2 } } { m ^ { 2 } } \sum _ { k = 1 } ^ { m } \mathbb { E } \left[ | | v _ { \mathbf { y } } ^ { i , t } | | ^ { 2 } \right] } \\ { } & { { } \leq c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { m ^ { 2 } } . } \\ \end{aligned}\tag{54}
$$

**Lemma E.2** Under Assumptions 4.1 and 4.2, we can obtain that the difference in the Lagrangian function between $( t + 1 ) ^ { \mathrm { t h } }$ iteration and $t ^ { \mathrm { t h } }$ iteration is upper bounded by:

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t + 1 } ) ] - \mathbb { E } [ L _ { \lambda } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ] } \\ { } & { { } \leq - \frac { \eta _ { \mathbf { z } } } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] - \frac { \eta _ { \mathbf { y } } } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] - \frac { \eta _ { \mathbf { z } } } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } + \frac { \eta _ { \mathbf { z } } G _ { \mathbf { z } } ^ { 2 } } { 2 c _ { \mathbf { z } } } + \frac { L _ { \mathbf { z } } \eta _ { \mathbf { z } } ^ { 2 } } { 2 } ( c _ { \mathbf { z } } ^ { } { } ^ { 2 } + \frac { d _ { 1 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m } ) + \frac { \eta _ { \mathbf { y } } G _ { \mathbf { y } } ^ { 4 } } { c _ { \mathbf { y } } ^ { 2 } } + \eta _ { \mathbf { y } } L ^ { 2 } ( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \boldsymbol { x } ^ { i , t + 1 } - \boldsymbol { x } ^ { t + 1 } | | ^ { 2 } ] ) } \\ { } & { { } + \frac { L \eta _ { \mathbf { y } } ^ { 2 } } { 2 } ( c _ { \mathbf { y } } ^ { 2 } + \frac { d _ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m } ) + \frac { \eta _ { \mathbf { z } } G _ { \mathbf { z } } ^ { 4 } } { c _ { \mathbf { z } } ^ { 2 } } + \frac { L \eta _ { \mathbf { z } } ^ { 2 } } { 2 } ( c _ { \mathbf { z } } ^ { 2 } + \frac { d _ { 3 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m } ) } \\ { } & { { } + 2 \eta _ { \mathbf { z } } L ^ { 2 } ( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \boldsymbol { x } ^ { i , t + 1  \end{aligned}\tag{55}
$$

## Proof of Lemma E.2:

According to the definition of $\begin{array} { r } { L _ { \lambda } ( \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } ) \left( \mathrm { i . e . } , L _ { \lambda } ( \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } ) = \frac { 1 } { n } \sum _ { i } f _ { 1 , i } ( \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } ) + \lambda \sum _ { l } o _ { l } ( \boldsymbol { x } , \boldsymbol { y } , \boldsymbol { z } ) \right) } \end{array}$ and Assumption 4.1, for any $x _ { 1 } , x _ { 2 } ,$ , we can get:

$$
\begin{aligned} { } & { { } | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } _ { 1 } , \mathbf { y } , z ) - \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } _ { 2 } , \mathbf { y } , z ) | | } \\ { } & { { } = \left| \left| \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( \nabla _ { \mathbf { z } } f _ { 1 , i } ( \mathbf { x } _ { 1 } , \mathbf { y } , z ) - \nabla _ { \mathbf { z } } f _ { 1 , i } ( \mathbf { x } _ { 2 } , \mathbf { y } , z ) \right) + 2 \lambda \sum _ { l } \mathsf { d i a g } ( \mathbf { a } _ { x , l } ) ( \mathbf { x } _ { 1 } - \mathbf { x } _ { 2 } ) \right| \right| } \\ { } & { { } \leq \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left| | \nabla _ { \mathbf { z } } f _ { 1 , i } ( \mathbf { x } _ { 1 } , \mathbf { y } , z ) - \nabla _ { \mathbf { z } } f _ { 1 , i } ( \mathbf { x } _ { 2 } , \mathbf { y } , z ) | \right| + 2 \lambda \left| \left| \mathsf { d i a g } \left( \sum _ { l } \mathbf { a } _ { x , l } \right) ( \mathbf { x } _ { 1 } - \mathbf { x } _ { 2 } ) \right| \right| } \\ { } & { { } \leq L | | \mathbf { x } _ { 1 } - \mathbf { x } _ { 2 } | | + 2 \lambda \left| \left| \sum _ { l } \mathbf { a } _ { x , l } \right| \right| _ { \infty } | | \mathbf { x } _ { 1 } - \mathbf { x } _ { 2 } | | } \\ { } & { { } \leq \hat { L } | | \mathbf { x } _ { 1 } - \mathbf { x } _ { 2 } | | . } \\ \end{aligned}\tag{56}
$$

where the first inequality follows from the triangle inequality, and $\begin{array} { r l r } { \hat { L } } & { { } = } & { L \quad + } \end{array}$ 2λ max $\textstyle \{ \| \sum _ { l } \pmb { a } _ { x , l } \| _ { \infty } , \| \sum _ { l } \dot { \pmb { a } } _ { y , l } \| _ { \infty } , \| \sum _ { l } \pmb { a } _ { z , l } \| _ { \infty } \}$ is a positive constant. Consequently, by virtue of Eq. (56), we obtain:

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t + 1 } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) ] } \\ { } & { { } \leq \mathbb { E } \left[ L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) \right] + \mathbb { E } \left[ \left\langle \nabla _ { \mathbf { \mathit { x } } } L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) , \mathbf { \mathit { x } } ^ { t + 1 } - \mathbf { \mathit { x } } ^ { t } \right\rangle \right] + \frac { \hat { L } } { 2 } \mathbb { E } \left[ | | \mathbf { \mathit { x } } ^ { t + 1 } - \mathbf { \mathit { x } } ^ { t } | | ^ { 2 } \right] } \\ { } & { { } = L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) - \eta _ { \mathbf { \mathit { x } } } \langle \nabla _ { \mathbf { \mathit { x } } } L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ) , \mathbb { E } [ \bar { g } _ { \mathbf { \mathit { x } } } ^ { t } ] \rangle + \frac { \hat { L } \eta _ { \mathbf { \mathit { x } } } ^ { 2 } } { 2 } \mathbb { E } \left[ | | \bar { g } _ { \mathbf { \mathit { x } } } ^ { t } | | ^ { 2 } \right] . } \\ \end{aligned}\tag{57}
$$

Let $\begin{array} { r } { b _ { \pmb { x } } ^ { t } = \mathbb { E } [ \bar { g } _ { \pmb { x } } ^ { t } ] - \nabla _ { \pmb { x } } L _ { \lambda } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } ) } \end{array}$ . By invoking the triangle inequality in conjunction with the fact that E $\left[ v _ { x } ^ { i , t } \right] = 0$ , we arrive at:

$$
\begin{aligned} { } & { { } | | b _ { \mathbf { z } } ^ { t } | | } \\ { } & { { } = \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \left( \mathbb { E } [ \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) ] - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) \right) \right\| } \\ { } & { { } \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \left\| \mathbb { E } [ \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) ] - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) \right\| . } \\ \end{aligned}\tag{58}
$$

Additionally, based on the definition of $L _ { \lambda , i } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } ; \xi _ { \pmb { x } } ^ { i , k , t } )$ , we have that:

$$
\begin{aligned} { } & { { } \mathbb { E } \left[ | | \nabla _ { \mathbf { \mathit { x } } } L _ { \lambda , i } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ; \xi _ { \mathbf { \mathit { x } } } ^ { i , k , t } ) | | ^ { 2 } \right] } \\ { } & { { } \leq 2 \mathbb { E } \left[ | | \nabla _ { \mathbf { \mathit { x } } } f _ { 1 , i } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ; \xi _ { \mathbf { \mathit { x } } } ^ { i , k , t } ) | | ^ { 2 } \right] + 2 \mathbb { E } \left[ | | \nabla _ { \mathbf { \mathit { x } } } \sum _ { l } o _ { l } ( \mathbf { \mathit { x } } ^ { t } , \mathbf { \mathit { y } } ^ { t } , \mathbf { \mathit { z } } ^ { t } ; \xi _ { \mathbf { \mathit { x } } } ^ { i , k , t } ) | | ^ { 2 } \right] } \\ { } & { { } \leq 2 G _ { f } ^ { 2 } + 2 \left( 2 | | \sum _ { l } a _ { x , l } | | _ { \infty } D _ { \mathbf { \mathit { x } } } + | | \sum _ { l } \mathbf { \mathit { b } } _ { x , l } | | \right) ^ { 2 } . } \\ \end{aligned}\tag{59}
$$

Let constant $G _ { \mathbf { x } } \geq \sqrt { 2 G _ { f } ^ { 2 } + 2 \left( 2 \left| \left| { \textstyle \sum _ { l } \mathbf { a } _ { x , l } } \right| \right| _ { \infty } D _ { \mathbf { x } } + \left| \left| { \textstyle \sum _ { l } \mathbf { b } _ { x , l } } \right| \right| \right) ^ { 2 } }$ , and define the indicator function $\mathbb { I } _ { | | \nabla _ { \mathbf { \bar { \varpi } } } L _ { \lambda , i } ( \mathbf { \bar { \varpi } } ^ { t } , \mathbf { \bar { y } } ^ { t } , \mathbf { \bar { z } } ^ { t } ; \xi _ { \mathbf { \bar { \varpi } } } ^ { i , k , t } ) | | > c _ { \mathbf { \bar { \varpi } } } } ,$ by combining the Cauchy-Schwarz inequality with Markov’s inequality, we can derive:

$$
\begin{aligned} { } & { { } \left\| \mathbb { E } [ \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ; \xi _ { \mathbf { z } ^ { t } } ^ { i , k , t } ) ) ] - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) \right\| } \\ { } & { { } \leq \mathbb { E } \left[ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ; \xi _ { \mathbf { z } ^ { t } } ^ { i , k , t } ) | | \cdot \mathbb { I } _ { | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } ^ { t } } ^ { i , k , t } ) | | > c _ { \mathbf { z } } } \right] } \\ { } & { { } \leq \sqrt { \mathbb { E } \left[ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ; \xi _ { \mathbf { z } ^ { t } } ^ { i , k , t } ) | | ^ { 2 } \right] } \sqrt { P ( | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) | | > c _ { \mathbf { z } } ) } } \\ { } & { { } \leq \sqrt { G _ { \mathbf { z } } ^ { 2 } } \sqrt { \frac { \mathbb { E } \left[ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) | | ^ { 2 } \right] } { c _ { \mathbf { z } } ^ { 2 } } } } \\ { } & { { } \leq \frac { G _ { \mathbf { z } } ^ { 2 } } { c _ { \mathbf { z } } } . } \\ \end{aligned}\tag{60}
$$

According to Eq. (58) and Eq. (60), we can obtain:

$$
| | b _ { \pmb { x } } ^ { t } | | \leq \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \frac { 1 } { m } \sum _ { k = 1 } ^ { m } \frac { G _ { \pmb { x } } ^ { 2 } } { c _ { \pmb { x } } } = \frac { G _ { \pmb { x } } ^ { 2 } } { c _ { \pmb { x } } } .\tag{61}
$$

Based on Cauchy-Schwarz inequality and $\mathbb { E } [ | | \sum _ { i = 1 } ^ { n } v _ { \pmb { x } } ^ { i , t } | | ^ { 2 } ] = \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | v _ { \pmb { x } } ^ { i , t } | | ^ { 2 } ]$ , we have:

$$
\begin{aligned} { } & { { } \mathbb { E } \left[ | | \bar { g } _ { \mathbf { z } } ^ { t } | | ^ { 2 } \right] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { z } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) + \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \frac { 2 c _ { \mathbf { z } } } { m } v _ { \mathbf { z } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) \right\| ^ { 2 } \right] + \mathbb { E } \left[ \left\| \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \frac { 2 c _ { \mathbf { z } } } { m } v _ { \mathbf { z } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \mathbb { E } \| \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { z } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) \| ^ { 2 } + \frac { 4 c _ { \mathbf { z } } ^ { 2 } } { n ^ { 2 } m ^ { 2 } } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | v _ { \mathbf { z } } ^ { i , t } | | ^ { 2 } ] } \\ { } & { { } = c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } } { n m ^ { 2 } } . } \\ \end{aligned}\tag{62}
$$

In addition, according to inequality $\begin{array} { r } { - \langle a , b \rangle \leq \frac { 1 } { 2 } | | a | | ^ { 2 } + \frac { 1 } { 2 } | | b | | ^ { 2 } } \end{array}$ , we can obtain:

$$
- \eta _ { \mathbf { z } } \mathbb { E } [ \langle \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) , b _ { \mathbf { z } } ^ { t } \rangle ] \leq \frac { \eta _ { \mathbf { z } } } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) | | ^ { 2 } ] + \frac { \eta _ { \mathbf { z } } } { 2 } | | b _ { \mathbf { z } } ^ { t } | | ^ { 2 } .\tag{63}
$$

Combining Eqs. (57), (62), and (63), we obtain:

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( { { { x } } } ^ { t + 1 } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) ] - \mathbb { E } [ L _ { \lambda } ( { { { x } } } ^ { t } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) ] } \\ { } & { { } \leq - \frac { \eta _ { { { x } } } } { 2 } \mathbb { E } [ | | \nabla _ { { { x } } } L _ { \lambda } ( { { { x } } } ^ { t } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) | | ^ { 2 } ] + \frac { \eta _ { { { x } } } } { 2 } | | { { { b } } } _ { { { x } } } ^ { t } | | ^ { 2 } + \frac { \hat { L } \eta _ { { { x } } } ^ { 2 } } { 2 } \mathbb { E } [ | | \bar { { { { g } } } } _ { { { x } } } ^ { t } | | ^ { 2 } ] } \\ { } & { { } \leq - \frac { \eta _ { { { x } } } } { 2 } \mathbb { E } [ | | \nabla _ { { { x } } } L _ { \lambda } ( { { { x } } } ^ { t } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) | | ^ { 2 } ] + \frac { \eta _ { { { x } } } G _ { { { x } } } ^ { 2 } } { 2 c _ { { { x } } } } + \frac { \hat { L } \eta _ { { { x } } } ^ { 2 } } { 2 } \left( c _ { { { x } } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { { { x } } } ^ { 2 } { { { \sigma } } _ { { { x } } } } ^ { 2 } } { n m ^ { 2 } } \right) . } \\ \end{aligned}\tag{64}
$$

Similarly, for the second-level variable, we first define:

$$
b _ { \mathbf { y } } ^ { t } = \mathbb { E } [ \bar { g } _ { \mathbf { y } } ^ { t } ] - \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) .\tag{65}
$$

According to triangle inequality and E $\left[ v _ { i , k , t } ^ { y } \right] = 0 ,$ we can derive that

$$
\begin{aligned} { } & { { } | | b _ { \mathbf { y } } ^ { t } | | } \\ { } & { { } = \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \left( \mathbb { E } [ \operatorname { c l i p } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) ) ] - \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) \right) \right\| } \\ { } & { { } \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } | | \mathbb { E } [ \operatorname { c l i p } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) ) ] - \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | . } \\ \end{aligned}\tag{66}
$$

Based on the definition of $L _ { \lambda , i } ( \pmb { x } ^ { i , t + 1 } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ; \xi _ { \pmb { y } } ^ { i , k , t } )$ , we have:

$$
\begin{aligned} { } & { { } \mathbb { E } \left[ | | \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | ^ { 2 } \right] } \\ { } & { { } \leq 2 \mathbb { E } \left[ | | \nabla _ { \mathbf { y } } f _ { 1 , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | ^ { 2 } \right] + 2 \mathbb { E } \left[ | | \nabla _ { \mathbf { y } } \sum _ { l } o _ { l } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | ^ { 2 } \right] } \\ { } & { { } \leq 2 G _ { f } ^ { 2 } + 2 \left( 2 | | \sum _ { l } a _ { y , l } | | _ { \infty } D _ { \mathbf { y } } + | | \sum _ { l } b _ { y , l } | | \right) ^ { 2 } . } \\ \end{aligned}\tag{67}
$$

Let $\mathbb { I } _ { | | \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | > c _ { \mathbf { y } } }$ denote the indicator function. By leveraging the Cauchy-Schwarz and Markov’s inequalities, and defining the constant $\begin{array} { r l } { G _ { y } } & { { } \geq } \end{array}$ $\begin{array} { r } { \sqrt { 2 G _ { f } ^ { 2 } + 2 \left( 2 \| \sum _ { l } \pmb { a } _ { y , l } \| _ { \infty } D _ { \pmb { y } } + \| \sum _ { l } \pmb { b } _ { y , l } \| \right) ^ { 2 } } , } \end{array}$ , we obtain:

$$
\begin{aligned} { } & { { } \left\| \mathbb { E } \left[ \operatorname { c l i p } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) ) \right] - \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { z } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) \right\| } \\ { } & { { } \leq \mathbb { E } \left[ | | \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { z } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | \cdot \mathbb { I } _ { | | \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { z } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | > c _ { \mathbf { y } } } \right] } \\ { } & { { } \leq \sqrt { \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { z } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | ^ { 2 } ] } \sqrt { P ( | | \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { z } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) | | > c _ { \mathbf { y } } ) } } \\ { } & { { } \leq \sqrt { G _ { y } ^ { 2 } } \sqrt { \frac { G _ { y } ^ { 2 } } { c _ { \mathbf { y } } ^ { 2 } } } } \\ { } & { { } = \frac { G _ { y } ^ { 2 } } { c _ { \mathbf { y } } } . } \\ \end{aligned}\tag{68}
$$

Thus, by combining Eq. (66) with Eq. (68), we have:

$$
| | | b _ { \pmb { y } } ^ { t } | | \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \frac { G _ { \pmb { y } } ^ { 2 } } { c _ { \pmb { y } } } = \frac { G _ { \pmb { y } } ^ { 2 } } { c _ { \pmb { y } } } .\tag{69}
$$

Additionally, we can also obtain:

$$
\begin{aligned} { } & { { } \mathbb { E } [ \| \bar { g } _ { \mathbf { y } } ^ { t } \| ^ { 2 } ] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) ) + \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \frac { 2 c _ { \mathbf { y } } } { m } v _ { \mathbf { y } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { y } } } ( \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { y } } ^ { i , k , t } ) ) \right\| ^ { 2 } \right] + \mathbb { E } \left[ \left\| \frac { 1 } { n } \frac { 2 c _ { \mathbf { y } } } { m } \sum _ { i = 1 } ^ { n } v _ { \mathbf { y } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } \leq c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { m m ^ { 2 } } . } \\ \end{aligned}\tag{70}
$$

Similarly, according to the definition of $L _ { \lambda } ( x , y , z )$ and Assumption 4.1, for any $\pmb { y } _ { 1 } , \pmb { y } _ { 2 }$ , we can get:

$$
\begin{aligned} &| | \nabla_{\boldsymbol{y}} L_{\lambda}(\boldsymbol{x}, \boldsymbol{y}_1, z) - \nabla_{\boldsymbol{y}} L_{\lambda}(\boldsymbol{x}, \boldsymbol{y}_2, z) | |\\ &= \left| \left| \frac{1}{n} \sum_{i=1}^{n} \left( \nabla_{\boldsymbol{y}} f_{1,i}(\boldsymbol{x}, \boldsymbol{y}_1, z) - \nabla_{\boldsymbol{y}} f_{1,i}(\boldsymbol{x}, \boldsymbol{y}_2, z) \right) + 2 \lambda \sum_{l}  diag (\boldsymbol{a}_{y,l})(\boldsymbol{y}_1 - \boldsymbol{y}_2) \right| \right|\\ &\leq L | | \boldsymbol{y}_1 - \boldsymbol{y}_2 | | + 2 \lambda \left| \left| \sum_{l} \boldsymbol{a}_{y,l} \right| \right|_{\infty} | | \boldsymbol{y}_1 - \boldsymbol{y}_2 | |\\ &\leq \hat{L} | | \boldsymbol{y}_1 - \boldsymbol{y}_2 | |.\\ \end{aligned}\tag{71}
$$

Subsequently, we can obtain:

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( { { \mathbf { \mathit { x } } } } ^ { t + 1 } , { { \mathbf { \mathit { y } } } } ^ { t + 1 } , { { \mathbf { \mathit { z } } } } ^ { t } ) ] } \\ { } & { { } \leq \mathbb { E } [ L _ { \lambda } ( { { \mathbf { \mathit { x } } } } ^ { t + 1 } , { { \mathbf { \mathit { y } } } } ^ { t } , { { \mathbf { \mathit { z } } } } ^ { t } ) ] + \mathbb { E } \left[ \langle \nabla _ { { \mathbf { \mathit { y } } } } L _ { \lambda } ( { { \mathbf { \mathit { x } } } } ^ { t + 1 } , { { \mathbf { \mathit { y } } } } ^ { t } , { { \mathbf { \mathit { z } } } } ^ { t } ) , { { \mathbf { \mathit { y } } } } ^ { t + 1 } - { { \mathbf { \mathit { y } } } } ^ { t } \rangle \right] + \frac { \hat { L } } { 2 } \mathbb { E } [ | | { { \mathbf { \mathit { y } } } } ^ { t + 1 } - { { \mathbf { \mathit { y } } } } ^ { t } | | ^ { 2 } ] } \\ { } & { { } \leq - \eta _ { { \mathbf { \mathit { y } } } } \mathbb { E } \left[ \langle \nabla _ { { \mathbf { \mathit { y } } } } L _ { \lambda } ( { { \mathbf { \mathit { x } } } } ^ { t + 1 } , { { \mathbf { \mathit { y } } } } ^ { t } , { { \mathbf { \mathit { z } } } } ^ { t } ) , \bar { { \mathbf { \mathit { y } } } } _ { { \mathbf { \mathit { y } } } } ^ { t } \rangle \right] + \frac { \hat { L } \eta _ { { \mathbf { \mathit { y } } } } ^ { 2 } } { 2 } \mathbb { E } [ | | \bar { { \mathbf { \mathit { y } } } } _ { { \mathbf { \mathit { y } } } } ^ { t } | | ^ { 2 } ] . } \\ \end{aligned}\tag{72}
$$

According to Eq. (65), we have:

$$
\begin{array} { l } { \mathbb { E } [ \bar { g } _ { \mathbf { y } } ^ { t } ] = b _ { \mathbf { y } } ^ { t } + \frac { 1 } { n } \displaystyle \sum _ { i = 1 } ^ { n } \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , z ^ { t } ) } \\ { + \underbrace { \frac { 1 } { n } \displaystyle \sum _ { i = 1 } ^ { n } \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { t } , z ^ { t } ) - \frac { 1 } { n } \displaystyle \sum _ { i = 1 } ^ { n } \nabla _ { \mathbf { y } } L _ { \lambda , i } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , z ^ { t } ) } _ { e _ { \mathbf { y } } ^ { t } } , } \\ \end{array}\tag{73}
$$

it follows that

$$
\begin{array} { r l } & { - \eta _ { \boldsymbol { y } } \langle \nabla _ { \boldsymbol { y } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) , \mathbb { E } [ \bar { g } _ { \boldsymbol { y } } ^ { t } ] \rangle } \\ & { = - \eta _ { \boldsymbol { y } } | | \nabla _ { \boldsymbol { y } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } - \eta _ { \boldsymbol { y } } \langle \nabla _ { \boldsymbol { y } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) , e _ { \boldsymbol { y } } ^ { t } + b _ { \boldsymbol { y } } ^ { t } \rangle . } \end{array}\tag{74}
$$

According to Young’s inequality, i $\begin{array} { r } { \mathrm {  ~ . e . , ~ } - \langle a , b + c \rangle \leq \left( \frac { 1 } { 4 } | | a | | ^ { 2 } + | | b | | ^ { 2 } \right) + \left( \frac { 1 } { 4 } | | a | | ^ { 2 } + | | c | | ^ { 2 } \right) = \frac { 1 } { 2 } | | a | | ^ { 2 } + } \end{array}$ $| | b | | ^ { 2 } + | | c | | ^ { 2 }$ , we can derive that

$$
\begin{aligned} { } & { { } - \eta _ { \mathbf { y } } \langle \nabla _ { \mathbf { y } } L _ { \lambda } ( { x } ^ { t + 1 } , { y } ^ { t } , { z } ^ { t } ) , \mathbb { E } [ \bar { { g } } _ { \mathbf { y } } ^ { t } ] \rangle } \\ { } & { { } \leq - \eta _ { \mathbf { y } } | | \nabla _ { \mathbf { y } } L _ { \lambda } ( { x } ^ { t + 1 } , { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } + \frac { \eta _ { \mathbf { y } } } { 2 } | | \nabla _ { \mathbf { y } } L _ { \lambda } ( { x } ^ { t + 1 } , { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } + \eta _ { \mathbf { y } } | | { e } _ { \mathbf { y } } ^ { t } | | ^ { 2 } + \eta _ { \mathbf { y } } | | { b } _ { \mathbf { y } } ^ { t } | | ^ { 2 } } \\ { } & { { } = - \frac { \eta _ { \mathbf { y } } } { 2 } | | \nabla _ { \mathbf { y } } L _ { \lambda } ( { x } ^ { t + 1 } , { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } + \eta _ { \mathbf { y } } | | { e } _ { \mathbf { y } } ^ { t } | | ^ { 2 } + \eta _ { \mathbf { y } } | | { b } _ { \mathbf { y } } ^ { t } | | ^ { 2 } . } \\ \end{aligned}\tag{75}
$$

For $| | e _ { \pmb { y } } ^ { t } | | ^ { 2 }$ in Eq. (75), according to Assumption 4.1, we have:

$$
\begin{array} { l } { | | | e _ { \pmb { y } } ^ { t } | | ^ { 2 } } \\ { = | | \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \nabla _ { \pmb { y } } L _ { \lambda , i } ( \pmb { x } ^ { i , t + 1 } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) - \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \nabla _ { \pmb { y } } L _ { \lambda , i } ( \pmb { x } ^ { t + 1 } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) | | ^ { 2 } } \\ { \leq \frac { 1 } { n } \displaystyle \sum _ { i = 1 } ^ { n } | | \nabla _ { \pmb { y } } L _ { \lambda , i } ( \pmb { x } ^ { i , t + 1 } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) - \nabla _ { \pmb { y } } L _ { \lambda , i } ( \pmb { x } ^ { t + 1 } , \pmb { y } ^ { t } , \pmb { z } ^ { t } ) | | ^ { 2 } } \\ { \leq \hat { L } ^ { 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } | | \pmb { x } ^ { i , t + 1 } - \pmb { x } ^ { t + 1 } | | ^ { 2 } \right) . } \\ \end{array}\tag{76}
$$

Consequently, by combining Eq. (69), Eq. (72), Eq. (75) with Eq. (76), we can derive that

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( { { \mathbf { \mathit { x } } } } ^ { t + 1 } , { { \mathbf { \mathit { y } } } } ^ { t + 1 } , { { \mathbf { \mathit { z } } } } ^ { t } ) ] } \\ { } & { { } \leq \mathbb { E } [ L _ { \lambda } ( { { \mathbf { \mathit { x } } } } ^ { t + 1 } , { { \mathbf { \mathit { y } } } } ^ { t } , { { \mathbf { \mathit { z } } } } ^ { t } ) ] - \frac { \eta _ { { \mathbf { \mathit { y } } } } } { 2 } \mathbb { E } [ | | \nabla _ { { \mathbf { \mathit { y } } } } L _ { \lambda } ( { { \mathbf { \mathit { x } } } } ^ { t + 1 } , { { \mathbf { \mathit { y } } } } ^ { t } , { { \mathbf { \mathit { z } } } } ^ { t } ) | | ^ { 2 } ] + \frac { \eta _ { { \mathbf { \mathit { y } } } } G _ { { \mathbf { \mathit { y } } } } ^ { 4 } } { c _ { { \mathbf { \mathit { y } } } } ^ { 2 } } } \\ { } & { { } + \eta _ { { \mathbf { \mathit { y } } } } \hat { L } ^ { 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | { { \mathbf { \mathit { x } } } } ^ { i , t + 1 } - { { \mathbf { \mathit { x } } } } ^ { t + 1 } | | ^ { 2 } ] \right) + \frac { \hat { L } \eta _ { { \mathbf { \mathit { y } } } } ^ { 2 } } { 2 } \left( c _ { { \mathbf { \mathit { y } } } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { { \mathbf { \mathit { y } } } } ^ { 2 } \sigma _ { { \mathbf { \mathit { y } } } } ^ { 2 } } { n m ^ { 2 } } \right) . } \\ \end{aligned}\tag{77}
$$

For the third-level variable z, we define $b _ { z } ^ { t }$ as:

$$
b _ { \boldsymbol { z } } ^ { t } = \mathbb { E } [ \bar { g } _ { \boldsymbol { z } } ^ { t } ] - \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \nabla _ { \boldsymbol { z } } L _ { \lambda , i } ( \boldsymbol { x } ^ { i , t + 1 } , \boldsymbol { y } ^ { i , t + 1 } , \boldsymbol { z } ^ { t } ) .\tag{78}
$$

Likewise, building upon the definition of $\begin{array} { r } { L _ { \lambda , i } ( \pmb { x } ^ { i , t + 1 } , \pmb { y } ^ { i , t + 1 } , \pmb { z } ^ { t } ; \xi _ { z } ^ { i , k , t } ) } \end{array}$ , we can get:

$$
\begin{aligned} { } & { { } \mathbb { E } \left[ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) | | ^ { 2 } \right] } \\ { } & { { } \leq 2 \mathbb { E } \left[ | | \nabla _ { \mathbf { z } } f _ { 1 , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) | | ^ { 2 } \right] + 2 \mathbb { E } \left[ | | \nabla _ { \mathbf { z } } \sum _ { l } o _ { l } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) | | ^ { 2 } \right] } \\ { } & { { } \leq 2 G _ { f } ^ { 2 } + 2 \left( 2 | | \sum _ { l } \mathbf { a } _ { z , l } | | _ { \infty } D _ { \mathbf { z } } + | | \sum _ { l } \mathbf { b } _ { z , l } | | \right) ^ { 2 } . } \\ \end{aligned}\tag{79}
$$

Let constant $G _ { { { \sf z } } } \geq \sqrt { 2 G _ { f } ^ { 2 } + 2 \left( 2 | | \textstyle \sum _ { l } { { \pmb a } } _ { z , l } | | _ { \infty } D _ { { { \sf z } } } + | | \textstyle \sum _ { l } { { \pmb b } } _ { z , l } | | \right) ^ { 2 } } ,$ , based on indicator function $\mathbb { I } _ { | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { z } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) | | > c _ { \mathbf { z } } }$ , Cauchy-Schwarz inequality and Markov’s inequality, we have:

$$
\begin{aligned} { } & { { } | | b _ { \mathbf { z } } ^ { t } | | } \\ { } & { { } = \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \left( \mathbb { E } \left[ \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( t + 1 ) ) \right] - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { z } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ) \right) \right\| } \\ { } & { { } \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \mathbb { E } \left[ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( t + 1 ) | | \cdot \mathbb { I } _ { | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( t + 1 ) | | > c _ { \mathbf { z } } } \right] } \\ { } & { { } \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \sqrt { \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( t + 1 ) | | ^ { 2 } ] } \cdot \sqrt { P ( | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( t + 1 ) | | > c _ { \mathbf { z } } ) } } \\ { } & { { } \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \sqrt { \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( t + 1 ) | | ^ { 2 } ] } \cdot \sqrt { \frac { \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda , i } ( t + 1 ) | | ^ { 2 } ] } { c _ { \mathbf { z } } ^ { 2 } } } } \\ { } & { { } \leq \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \sqrt { G _ { \mathbf { z } } ^ { 2 } } \cdot \sqrt { \frac { G _ { \mathbf { z } } ^ { 2 } } { c _ { \mathbf { z } } ^ { 2 } } } } \\ { } & { { } = \frac { G _ { \mathbf { z } } ^ { 2 } } { c _ { \mathbf { z } } } , } \\ \end{aligned}\tag{80}
$$

where $\begin{array} { r } { \nabla _ { \boldsymbol { z } } L _ { \lambda , i } ( t + 1 ) = \nabla _ { \boldsymbol { z } } L _ { \lambda , i } ( \boldsymbol { x } ^ { i , t + 1 } , \boldsymbol { y } ^ { i , t + 1 } , \boldsymbol { z } ^ { t } ; \xi _ { \boldsymbol { z } } ^ { i , k , t } ) } \end{array}$ . In addition, we have:

$$
\begin{aligned} { } & { { } \mathbb { E } [ \| | \bar { g } _ { \mathbf { z } } ^ { t } | | ^ { 2 } ] } \\ { } & { { } = \mathbb { E } \left[ \left\| \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) \right\| ^ { 2 } \right] + \mathbb { E } \left[ \left\| \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \frac { 2 c _ { \mathbf { z } } } { m } v _ { \mathbf { z } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } \leq \mathbb { E } \left[ \frac { 1 } { n m } \sum _ { i = 1 } ^ { n } \sum _ { k = 1 } ^ { m } \left\| \operatorname { c l i p } _ { c _ { \mathbf { z } } } ( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ; \xi _ { \mathbf { z } } ^ { i , k , t } ) ) \right\| ^ { 2 } \right] + \frac { 4 c _ { \mathbf { z } } ^ { 2 } } { n ^ { 2 } m ^ { 2 } } \mathbb { E } \left[ \left\| \sum _ { i = 1 } ^ { n } v _ { \mathbf { z } } ^ { i , t } \right\| ^ { 2 } \right] } \\ { } & { { } \leq c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 3 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } . } \\ \end{aligned}\tag{81}
$$

According to Assumption 4.1, for any $z _ { 1 } , z _ { 2 } ,$ , we have :

$$
\begin{aligned} { } & { { } | | \nabla _ { { { \mathbf { \mathit { z } } } } } L _ { \lambda } ( { { \mathbf { \mathit { x } } } } , { { \mathbf { \mathit { y } } } } , { { \mathbf { \mathit { z } } } } _ { 1 } ) - \nabla _ { { { \mathbf { \mathit { z } } } } } L _ { \lambda } ( { { \mathbf { \mathit { x } } } } , { { \mathbf { \mathit { y } } } } , { { \mathbf { \mathit { z } } } } _ { 2 } ) | | } \\ { } & { { } \leq L | | { { \mathbf { \mathit { z } } } } _ { 1 } - { { \mathbf { \mathit { z } } } } _ { 2 } | | + 2 \lambda \left| \left| \sum _ { l } { { \mathbf { \mathit { a } } } } _ { z , l } \right| \right| _ { \infty } | | { { \mathbf { \mathit { z } } } } _ { 1 } - { { \mathbf { \mathit { z } } } } _ { 2 } | | } \\ { } & { { } \leq \hat { L } | | { { \mathbf { \mathit { z } } } } _ { 1 } - { { \mathbf { \mathit { z } } } } _ { 2 } | | . } \\ \end{aligned}\tag{82}
$$

Then, the following inequality is obtained:

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t + 1 } , \mathbf { \mathit { y } } ^ { t + 1 } , \mathbf { \mathit { z } } ^ { t + 1 } ) ] - \mathbb { E } [ L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t + 1 } , \mathbf { \mathit { y } } ^ { t + 1 } , \mathbf { \mathit { z } } ^ { t } ) ] } \\ { } & { { } \leq \mathbb { E } \left[ \langle \nabla _ { \mathbf { \mathit { z } } } L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t + 1 } , \mathbf { \mathit { y } } ^ { t + 1 } , \mathbf { \mathit { z } } ^ { t } ) , \mathbf { \mathit { z } } ^ { t + 1 } - \mathbf { \mathit { z } } ^ { t } \rangle \right] + \frac { \hat { L } } { 2 } \mathbb { E } [ | | \mathbf { \mathit { z } } ^ { t + 1 } - \mathbf { \mathit { z } } ^ { t } | | ^ { 2 } ] } \\ { } & { { } = - \eta _ { \mathbf { \mathit { z } } } \mathbb { E } \left[ \langle \nabla _ { \mathbf { \mathit { z } } } L _ { \lambda } ( \mathbf { \mathit { x } } ^ { t + 1 } , \mathbf { \mathit { y } } ^ { t + 1 } , \mathbf { \mathit { z } } ^ { t } ) , \bar { \mathbf { \mathit { g } } } _ { \mathbf { \mathit { z } } } ^ { t } \rangle \right] + \frac { \hat { L } \eta _ { \mathbf { \mathit { z } } } ^ { 2 } } { 2 } \mathbb { E } [ | | \bar { \mathbf { \mathit { g } } } _ { \mathbf { \mathit { z } } } ^ { t } | | ^ { 2 } ] . } \\ \end{aligned}\tag{83}
$$

In addition, it follows from Eq. (78) that:

$$
\begin{aligned} { } & { { } \mathbb { E } [ \bar { g } _ { \mathbf { z } } ^ { t } ] } \\ { } & { { } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ) + b _ { \mathbf { z } } ^ { t } } \\ { } & { { } = \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , \mathbf { z } ^ { t } ) { + } \underbrace { \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { i , t + 1 } , \mathbf { y } ^ { i , t + 1 } , \mathbf { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , \mathbf { z } ^ { t } ) \right) } _ { c _ { \mathbf { z } } ^ { t } } { + } b _ { \mathbf { z } } ^ { t } . } \\ \end{aligned}\tag{84}
$$

$$
\begin{aligned} { \mathrm { A c c o r d i n g ~ t o ~ Y o u n g ' s ~ i n e q u a l i t y } } & { { } - \langle a , b + c \rangle \leq \textstyle \frac { 1 } { 2 } | | a | | ^ { 2 } + | | b | | ^ { 2 } + | | c | | ^ { 2 } , \mathrm { w e ~ o b t a i n } } \\ { } & { { } - \eta _ { z } \langle \nabla _ { z } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , z ^ { t } ) , \nabla _ { z } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , z ^ { t } ) + e _ { z } ^ { t } + b _ { z } ^ { t } \rangle } \\ { } & { { } \leq - \textstyle \frac { \eta _ { z } } { 2 } | | \nabla _ { z } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , z ^ { t } ) | | ^ { 2 } + \eta _ { z } | | e _ { z } ^ { t } | | ^ { 2 } + \eta _ { z } | | b _ { z } ^ { t } | | ^ { 2 } . } \\ \end{aligned}\tag{85}
$$

Moreover, by combining Cauchy-Schwarz inequality with Assumption 4.1, we have:

$$
\begin{aligned} { } & { { } \mathbb { E } [ \| { e } _ { \mathbf { z } } ^ { t } \| ^ { 2 } ] \; = \left\| \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left( \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { i , t + 1 } , { y } ^ { i , t + 1 } , { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { t + 1 } , { y } ^ { t + 1 } , { z } ^ { t } ) \right) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \left\| \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { i , t + 1 } , { y } ^ { i , t + 1 } , { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { t + 1 } , { y } ^ { t + 1 } , { z } ^ { t } ) \right\| ^ { 2 } } \\ { } & { { } \leq \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \left\| \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { i , t + 1 } , { y } ^ { i , t + 1 } , { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { t + 1 } , { y } ^ { i , t + 1 } , { z } ^ { t } ) \right\| ^ { 2 } } \\ { } & { { } + \frac { 2 } { n } \sum _ { i = 1 } ^ { n } \left\| \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { t + 1 } , { y } ^ { i , t + 1 } , { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda , i } ( { x } ^ { t + 1 } , { y } ^ { t + 1 } , { z } ^ { t } ) \right\| ^ { 2 } } \\ { } & { { } \leq 2 \hat { L } ^ { 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | { x } ^ { i , t + 1 } - { x } ^ { t + 1 } | | ^ { 2 } ] \right) + 2 \hat { L } ^ { 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | { y } ^ { i , t + 1 } - { y } ^ { t + 1 } | | ^ { 2 } ] \right) . } \\ \end{aligned}\tag{86}
$$

Thus, we can obtain that

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t + 1 } ) ] } \\ { } & { { } \leq \mathbb { E } [ L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t } ) ] - \frac { \eta _ { \pm } } { 2 } \mathbb { E } [ | | \nabla _ { \boldsymbol { z } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] + \frac { \eta _ { \pm } G _ { \pm } ^ { 4 } } { c _ { \pm } ^ { 2 } } + \frac { \hat { L } \eta _ { \pm } ^ { 2 } } { 2 } \left( c _ { \pm } ^ { 2 } { + } \frac { 4 d _ { 3 } c _ { \pm } ^ { 2 } \sigma _ { \pm } ^ { 2 } } { n m ^ { 2 } } \right) } \\ { } & { { } + 2 \eta _ { \pm } \hat { L } ^ { 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \boldsymbol { x } ^ { i , t + 1 } - \boldsymbol { x } ^ { t + 1 } | | ^ { 2 } ] \right) + 2 \eta _ { \pm } \hat { L } ^ { 2 } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mathbb { E } [ | | \boldsymbol { y } ^ { i , t + 1 } - \boldsymbol { y } ^ { t + 1 } | | ^ { 2 } ] \right) . } \\ \end{aligned}\tag{87}
$$

Consequently, by combining Eq. (64), Eq. (77) with Eq. (87), we can derive:

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t + 1 } ) ] - \mathbb { E } [ L _ { \lambda } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) ] } \\ { } & { { } \leq - \frac { \eta _ { \mathbf { z } } } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \boldsymbol { x } ^ { t } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] - \frac { \eta _ { \mathbf { y } } } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] - \frac { \eta _ { \mathbf { z } } } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \boldsymbol { x } ^ { t + 1 } , \boldsymbol { y } ^ { t + 1 } , \boldsymbol { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } + \frac { \eta _ { \mathbf { z } } G _ { \mathbf { z } } ^ { 2 } } { 2 c _ { \mathbf { x } } } + \frac { \hat { L } \eta _ { \mathbf { z } } ^ { 2 } } { 2 } ( c _ { \mathbf { x } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { x } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } ) + \frac { \eta _ { \mathbf { y } } G _ { \mathbf { y } } ^ { 4 } } { c _ { \mathbf { y } } ^ { 2 } } + \frac { \hat { L } \eta _ { \mathbf { y } } ^ { 2 } } { 2 } ( c _ { \mathbf { y } } ^ { 2 } + \frac { d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } ) } \\ { } & { { } + \eta _ { \mathbf { y } } \hat { L } ^ { 2 } ( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } E [ | | \boldsymbol { x } ^ { i , t + 1 } - \boldsymbol { x } ^ { t + 1 } | | ^ { 2 } ] + \frac { \eta _ { \mathbf { x } } G _ { \mathbf { z } } ^ { 4 } } { c _ { \mathbf { x } } ^ { 2 } } + \frac { \hat { L } \eta _ { \mathbf { z } } ^ { 2 } } { 2 } ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 3 } c _ { \mathbf { x } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } )  } \\ { } & { { }  + 2 \ \end{aligned}\tag{88}
$$

**Lemma E.3** In $( t + 1 ) ^ { \mathrm { t h } }$ iteration, we can bound the negative expected squared norms of the partial gradients of the Lagrangian function with respect to y and z as follows:

(89)

$$
\begin{aligned} { } & { { } - \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] } \\ { \leq } & { { } - \frac { 1 } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] + \hat { L } ^ { 2 } \eta _ { \mathbf { z } } ^ { 2 } \left( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \right) , } \\ { - } & { { } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { z } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] } \\ { \leq } & { { } - \frac { 1 } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] + 2 \hat { L } ^ { 2 } \eta _ { \mathbf { y } } ^ { 2 } \left( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } \right) + 2 \hat { L } ^ { 2 } \eta _ { \mathbf { z } } ^ { 2 } \left( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \right) . } \\ \end{aligned}\tag{90}
$$

## Proof of Lemma E.3:

According to Eq. (16) and Eq. (62), we have:

$$
\mathbb { E } [ | | \boldsymbol { x } ^ { t + 1 } - \boldsymbol { x } ^ { t } | | ^ { 2 } ] = \eta _ { \boldsymbol { x } } ^ { 2 } \mathbb { E } [ | | \bar { g } _ { \boldsymbol { x } } ^ { t } | | ^ { 2 } ] \leq \eta _ { \boldsymbol { x } } ^ { 2 } \left( c _ { \boldsymbol { x } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \boldsymbol { x } } ^ { 2 } \sigma _ { \boldsymbol { x } } ^ { 2 } } { n m ^ { 2 } } \right) .\tag{91}
$$

Based on the inequality $- | | a | | ^ { 2 }   \leq   - { \textstyle \frac { 1 } { 2 } } | | b | | ^ { 2 }   +   | | a   -   b | | ^ { 2 }$ , and let $\begin{array} { r } { a   =   \nabla _ { \pmb { y } } L _ { \lambda } ( \pmb { x } ^ { t + 1 } , \pmb { y } ^ { t } , z ^ { t } ) , b   = } \end{array}$ $\nabla _ { \pmb { y } } L _ { \lambda } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , \pmb { z } ^ { t } )$ , we have

$$
\begin{aligned} { } & { { } - \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( x ^ { t + 1 } , \mathbf { y } ^ { t } , z ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \leq - \frac { 1 } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) | | ^ { 2 } ] + \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( x ^ { t + 1 } , \mathbf { y } ^ { t } , z ^ { t } ) - \nabla _ { \mathbf { y } } L _ { \lambda } ( x ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) | | ^ { 2 } ] . } \\ \end{aligned}\tag{92}
$$

In addition, according to $\hat { L } .$ -smoothness in Eq. (56):

$$
\mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) - \nabla _ { \mathbf { y } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] \leq \hat { L } ^ { 2 } \mathbb { E } [ | | \mathbf { x } ^ { t + 1 } - \mathbf { x } ^ { t } | | ^ { 2 } ] .\tag{93}
$$

Consequently, by combining Eq. (91), Eq. (92) with Eq. (93), we can derive:

$$
\begin{aligned} { } & { { } - \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , z ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \leq - \frac { 1 } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , z ^ { t } ) | | ^ { 2 } ] + \hat { L } ^ { 2 } \eta _ { \mathbf { x } } ^ { 2 } \left( c _ { \mathbf { x } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { x } } ^ { 2 } \sigma _ { \mathbf { x } } ^ { 2 } } { n m ^ { 2 } } \right) . } \\ \end{aligned}\tag{94}
$$

Likewise, by combining Eq. (14) with Eq. (70), it follows that

$$
\mathbb { E } [ | | \mathbf { y } ^ { t + 1 } - \mathbf { y } ^ { t } | | ^ { 2 } ] = \eta _ { \mathbf { y } } ^ { 2 } \mathbb { E } [ | | \bar { g } _ { \mathbf { y } } ^ { t } | | ^ { 2 } ] \leq \eta _ { \mathbf { y } } ^ { 2 } \left( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } \right) .\tag{95}
$$

According to the inequality $\begin{array} { r } { - | | a | | ^ { 2 } \leq - \frac { 1 } { 2 } | | b | | ^ { 2 } + | | a - b | | ^ { 2 } } \end{array}$ and let $a = \nabla _ { \pmb { z } } L _ { \lambda } ( \pmb { x } ^ { t + 1 } , \pmb { y } ^ { t + 1 } , \pmb { z } ^ { t } ) , b =$ $\nabla _ { z } L _ { \lambda } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } )$ , we obtain:

$$
\begin{aligned} { } & { { } - \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \leq - \frac { 1 } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } ] + \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } ] . } \\ \end{aligned}\tag{96}
$$

In addition, we have the following inequality based on the Cauchy-Schwarz inequality and $\hat { L } -$ smoothness in Eq. (56):

$$
\begin{aligned} { } & { { } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , \mathbf { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } = \mathbb { E } [ | | ( \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , \mathbf { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) ) } \\ { } & { { } + ( \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) ) | | ^ { 2 } ] } \\ { } & { { } \leq 2 \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , \mathbf { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } + 2 \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) - \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \leq 2 \hat { L } ^ { 2 } \mathbb { E } [ | | \mathbf { y } ^ { t + 1 } - \mathbf { y } ^ { t } | | ^ { 2 } ] + 2 \hat { L } ^ { 2 } \mathbb { E } [ | | \mathbf { x } ^ { t + 1 } - \mathbf { x } ^ { t } | | ^ { 2 } ] . } \\ \end{aligned}\tag{97}
$$

Consequently, the following inequality is derived:

$$
\begin{aligned} { } & { { } - \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t + 1 } , \mathbf { y } ^ { t + 1 } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } \leq - \frac { 1 } { 2 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , \mathbf { y } ^ { t } , \mathbf { z } ^ { t } ) | | ^ { 2 } ] + 2 L ^ { 2 } \eta _ { \mathbf { y } } ^ { 2 } \left( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } \right) + 2 L ^ { 2 } \eta _ { \mathbf { z } } ^ { 2 } \left( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \right) . } \\ \end{aligned}\tag{98}
$$

Subsequently, we use the obtained Lemmas to derive the Theorem 4.4. By combining Lemma E.2 with Lemma E.3, we can derive:

$$
\begin{aligned} { } & { { } \mathbb { E } [ L _ { \lambda } ( x ^ { t + 1 } , y ^ { t + 1 } , z ^ { t + 1 } ) ] - \mathbb { E } [ L _ { \lambda } ( x ^ { t } , y ^ { t } , z ^ { t } ) ] } \\ { } & { { } \leq - \frac { \eta _ { \mathbf { z } } } { 4 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( x ^ { t } , y ^ { t } , z ^ { t } ) | | ^ { 2 } ] - \frac { \eta _ { \mathbf { y } } } { 4 } \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( x ^ { t } , y ^ { t } , z ^ { t } ) | | ^ { 2 } ] - \frac { \eta _ { \mathbf { z } } } { 4 } \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( x ^ { t } , y ^ { t } , z ^ { t } ) | | ^ { 2 } ] } \\ { } & { { } + \frac { \eta _ { \mathbf { y } } \hat { L } ^ { 2 } \eta _ { \mathbf { z } } ^ { 2 } } { m ^ { 2 } } ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { m m ^ { 2 } } ) + \hat { L } ^ { 2 } \eta _ { \mathbf { z } } \eta _ { \mathbf { y } } ^ { 2 } ( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } ) + \hat { L } ^ { 2 } \eta _ { \mathbf { z } } \eta _ { \mathbf { z } } ^ { 2 } ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { m m ^ { 2 } } ) } \\ { } & { { } + \frac { \eta _ { \mathbf { z } } G _ { \mathbf { z } } ^ { 2 } } { 2 c _ { \mathbf { z } } } + \frac { \hat { L } \eta _ { \mathbf { z } } ^ { 2 } } { 2 } ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } \tau ^ { 2 } } { m m ^ { 2 } } ) + \frac { \eta _ { \mathbf { y } } G _ { \mathbf { y } } ^ { 4 } } { c _ { \mathbf { y } } ^ { 2 } } + \hat { L } ^ { 2 } \eta _ { \mathbf { y } } \eta _ { \mathbf { z } } ^ { 2 } ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf  \end{aligned}\tag{99}
$$

According to the step-size setting, let $\eta _ { x } = \eta _ { y } = \eta _ { z } = \eta$ . Summing Eq. (99) over $t = 0 , \ldots , T - 1$ we obtain

$$
\begin{aligned} { } & { { } \sum _ { t = 0 } ^ { T - 1 } \frac { \eta } { 4 } \left( \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( x ^ { t } , y ^ { t } , z ^ { t } ) | | ^ { 2 } ] + \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( x ^ { t } , y ^ { t } , z ^ { t } ) | | ^ { 2 } ] + \mathbb { E } [ | | \nabla _ { z } L _ { \lambda } ( x ^ { t } , y ^ { t } , z ^ { t } ) | | ^ { 2 } ] \right) } \\ { } & { { } + \mathbb { E } _ { \lambda } ( x _ { 0 } , y _ { 0 } , z _ { 0 } ) - f ^ { * } + \frac { \hat { L } ^ { 2 } \eta ^ { 3 } T } { 2 } \left( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \right) + \hat { L } ^ { 2 } \eta ^ { 3 } T \left( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } \right) } \\ { } & { { } + \hat { L } ^ { 2 } \eta ^ { 3 } T \left( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \right) + \frac { \eta G _ { \mathbf { z } } ^ { 2 } T } { 2 c _ { \mathbf { z } } } + \frac { \hat { L } \eta ^ { 2 } T } { 2 } \left( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \right) + \frac { \eta G _ { \mathbf { y } } ^ { 4 } T } { c _ { \mathbf { y } } ^ { 2 } } } \\ { } & { { } + \hat { L } ^ { 2 } \eta ^ { 3 } T \left( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \right) + \frac { \hat { L } \eta ^ { 2 } T } { 2 } \left( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } \right) + \frac { \eta G _ { \mathbf { z } } ^ { 4 } T } { c _ { \mathbf { z } } ^ { 2 } } } \\ { } & { { } + \frac { \hat { L } \eta \end{aligned}\tag{100}
$$

Thus, we have that

$$
\begin{aligned} { } & { { } \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } ( \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } ] + \mathbb { E } [ | | \nabla _ { \mathbf { y } } L _ { \lambda } ( \mathbf { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } ] + \mathbb { E } [ | | \nabla _ { \mathbf { z } } L _ { \lambda } ( \mathbf { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) | | ^ { 2 } ) } \\ { } & { { } \leq \frac { ( 4 L _ { \lambda } ( x _ { 0 } , y _ { 0 } , z _ { 0 } ) - f ^ { * } ) } { \eta T } + ( \frac { 2 G _ { \mathbf { z } } ^ { 4 } } { c _ { \mathbf { z } } ^ { 2 } } + \frac { 4 G _ { \mathbf { y } } ^ { 4 } } { c _ { \mathbf { y } } ^ { 2 } } + \frac { 4 G _ { \mathbf { z } } ^ { 4 } } { c _ { \mathbf { z } } ^ { 2 } } ) } \\ { } & { { } + 2 \hat { L } ^ { 2 } \eta ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } + c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } + c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 3 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } ) } \\ { } & { { } + \hat { L } ^ { 2 } \eta ^ { 2 } ( 6 \bigg ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { n m ^ { 2 } } \bigg ) { + } 4 \bigg ( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } \bigg ) { + } 1 2 \bigg ( c _ { \mathbf { z } } ^ { 2 } + \frac { 4 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } \sigma _ { \mathbf { z } } ^ { 2 } } { m ^ { 2 } } \bigg ) { + } 8 \bigg ( c _ { \mathbf { y } } ^ { 2 } + \frac { 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } \sigma _ { \mathbf { y }  \end{aligned}\tag{101}
$$

Under the step-size setting $\begin{array} { r } { \eta _ { \pmb x } = \eta _ { \pmb y } = \eta _ { \pmb z } = \eta = \frac { 1 } { \sqrt { T } } } \end{array}$ , we can derive the following bound:

$$
\begin{aligned} { } & { { } \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } | | \nabla L _ { \lambda } ( { { { x } } } ^ { t } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) | | ^ { 2 } } \\ { } & { { } = \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } ( | | \nabla _ { { { \mathbf { z } } } } L _ { \lambda } ( { { { x } } } ^ { t } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) | | ^ { 2 } + | | \nabla _ { { { \mathbf { y } } } } L _ { \lambda } ( { { { x } } } ^ { t } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) | | ^ { 2 } + | | \nabla _ { { { \mathbf { z } } } } L _ { \lambda } ( { { { x } } } ^ { t } , { { { y } } } ^ { t } , { { { z } } } ^ { t } ) | | ^ { 2 } ) } \\ { } & { { } \leq \frac { ( 4 L _ { \lambda } ( { { { x } } } _ { 0 } , { { { y } } } _ { 0 } , { { { z } } } _ { 0 } ) - f ^ { * } ) } { \sqrt { T } } + ( \frac { 2 G _ { x } ^ { 4 } } { c _ { x } ^ { 2 } } + \frac { 4 G _ { y } ^ { 4 } } { c _ { y } ^ { 2 } } + \frac { 4 G _ { z } ^ { 4 } } { c _ { z } ^ { 2 } } ) } \\ { } & { { } + \frac { 2 \hat { L } ^ { 2 } ( c _ { x } ^ { 2 } + c _ { y } ^ { 2 } + c _ { z } ^ { 2 } ) } { \sqrt { T } } + \frac { 8 \hat { L } ^ { 2 } } { \sqrt { T } } ( \frac { d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { n m ^ { 2 } } + \frac { d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { n m ^ { 2 } } + \frac { d _ { 3 } c _ { z } ^ { 2 } \sigma _ { z } ^ { 2 } } { n m ^ { 2 } } ) } \\ { } & { { } + \frac { 1 } { T } \hat { L } ^ { 2 } ( 1 8 c _ { x } ^ { 2 } + 1 2 c _ { y } ^ { 2 } + \frac { 2 4 d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { n m ^ { 2 } } + \frac { 1 6 d _ { 2 } c _ { y } ^ { 2 } \sigma _ { y } ^ { 2 } } { n m ^ { 2 } } + \frac { 4 8 d _ { 1 } c _ { x } ^ { 2 } \sigma _ { x } ^ { 2 } } { m ^ { 2 } } + \frac { 3 2 d _ \end{aligned}\tag{102}
$$

**Remark E.4** In the context of differentially private optimization, the clipping operation inevitably incurs an additional bias [10, 115, 75]. The theoretical results established in Eq. (102) can be decomposed into two primary terms: an optimization bound and a clipping bias. Notably, the optimization term exhibits a convergence rate of $\mathcal { O } ( 1 / \sqrt { T } )$ , matching the performance of state-of-the-art distributed trilevel optimization algorithms [44, 42]. Furthermore, the clipping bias term is shown to be tight, and the convergence neighborhood shrinks as clipping thresholds $c _ { x } , c _ { y } , c _ { z }$ increased, consistent with analyses in [48]. In addition, as indicated by the last two terms in Eq. (102), the proposed DPDTO achieves a speedup with respect to the number of workers n. This indicates that the proposed algorithm scales efficiently, making it suitable for large-scale distributed systems.

## F Proof of Theorem 4.5

**Theorem 4.5 (Privacy of DPDTO)** There exist constants $\beta _ { 0 } , \beta _ { 1 }$ for any privacy budget $\epsilon ~ \leq$ $2 \beta _ { 0 } \beta _ { 1 } \left( 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { \tau } { K } \right\rfloor \right)$ with sampling rates $q _ { 1 } = m / M$ and $q _ { 2 } = \tilde { m } / M$ , where M represents the total number of data samples, the proposed algorithm is $( \epsilon , \delta )$ -differentially private for any $\delta > 0$ when min $\begin{array} { l } { \left\{ \sigma _ { \mathbf { \mathit { x } } } , \sigma _ { \mathbf { \mathit { y } } } , \sigma _ { \mathbf { \mathit { z } } } \right\} \geq \sqrt { 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { T } { K } \right\rfloor } \frac { 2 \sqrt { \beta _ { 0 } \operatorname { l o g } \left( 1 / \delta \right) } } { \epsilon } } \\ \end{array}$

**Proof:**

According to Theorem 1 in [1], given sampling rate q, noise multiplier σ, and the number of iterations T, the log moment satisfies:

$$
\alpha ( \lambda ) \leq \beta _ { 0 } \cdot \lambda \cdot T \frac { q ^ { 2 } } { \sigma ^ { 2 } } .\tag{103}
$$

In the proposed framework, there are two stages that involve the accumulation of the privacy budget. The first occurs at each iteration, where the workers compute and transmit $\Delta _ { \pmb { x } } ^ { i , t } , \dot { \Delta _ { \pmb { y } } ^ { i , t } } , \Delta _ { \pmb { z } } ^ { \dot { i } , t }$ to the master according to Eqs. (13)-(15). In this step, according to the composition of moments (Theorem 2 in [1]), we can get:

$$
\begin{array} { l } { \alpha _ { \mathcal { M } _ { 1 } } ( \lambda ) } \\ { \leq \alpha _ { \mathcal { M } _ { \mathbf { z } } } ( \lambda ) + \alpha _ { \mathcal { M } _ { \mathbf { y } } } ( \lambda ) + \alpha _ { \mathcal { M } _ { \mathbf { z } } } ( \lambda ) } \\ { \leq T \cdot \beta _ { 0 } \frac { q _ { 1 } ^ { 2 } } { \sigma _ { \mathbf { z } } ^ { 2 } } \lambda ^ { 2 } + T \cdot \beta _ { 0 } \frac { q _ { 1 } ^ { 2 } } { \sigma _ { \mathbf { y } } ^ { 2 } } \lambda ^ { 2 } + T \cdot \beta _ { 0 } \frac { q _ { 1 } ^ { 2 } } { \sigma _ { \mathbf { z } } ^ { 2 } } \lambda ^ { 2 } . } \\ \end{array}\tag{104}
$$

In the second stage, the value function and cutting plane are updated every K iterations. Specifically, the value function is updated based on the third-level optimization problem, which requires computing and transmitting $\tilde { \Delta } _ { z } ^ { i , t }$ according to Eq. (5), thus, we can obtain:

$$
\alpha _ { \mathcal { M } _ { 3 } } ( \lambda ) \leq \left\lfloor \frac { T } { K } \right\rfloor \cdot \beta _ { 0 } \frac { q _ { 2 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } \lambda ^ { 2 } .\tag{105}
$$

Then, the outer-level cutting planes are updated to refine the relaxation, which requires computing and transmitting $\tilde { \Delta } _ { y } ^ { i , t }$ according to Eq. (8), it follows that:

$$
\alpha _ { \mathcal { M } _ { 2 } } ( \lambda ) \leq \left\lfloor \frac { T } { K } \right\rfloor \cdot \beta _ { 0 } \frac { q _ { 2 } ^ { 2 } } { \sigma _ { \mathcal { Y } } ^ { 2 } } \lambda ^ { 2 } .\tag{106}
$$

Additionally, the Hessian-vector products HV X<sup>t</sup><sub>i</sub> and HV Z<sup>t</sup><sub>i</sub> will be computed and sent, we have:

$$
\alpha _ { \mathcal { M } _ { h } } ( \lambda ) \leq \left\lfloor \frac { T } { K } \right\rfloor \cdot \beta _ { 0 } \frac { q _ { 2 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } \lambda ^ { 2 } + \left\lfloor \frac { T } { K } \right\rfloor \cdot \beta _ { 0 } \frac { q _ { 2 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } \lambda ^ { 2 } .\tag{107}
$$

Consequently, integrating the composition of moments with Eqs. (104), (105), and (106) yields:

$$
\begin{aligned} { \alpha _ { \mathcal { M } } ( \lambda ) } & { { } \leq T \cdot \beta _ { 0 } \frac { q _ { 1 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } \lambda ^ { 2 } + T \cdot \beta _ { 0 } \frac { q _ { 1 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } \lambda ^ { 2 } + T \cdot \beta _ { 0 } \frac { q _ { 1 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } \lambda ^ { 2 } } \\ { } & { { } + \left\lfloor \frac { T } { K } \right\rfloor \cdot \beta _ { 0 } \frac { q _ { 2 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } \lambda ^ { 2 } + 2 \left\lfloor \frac { T } { K } \right\rfloor \cdot \beta _ { 0 } \frac { q _ { 2 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } \lambda ^ { 2 } + \left\lfloor \frac { T } { K } \right\rfloor \cdot \beta _ { 0 } \frac { q _ { 2 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } \lambda ^ { 2 } . } \\ \end{aligned}\tag{108}
$$

According to the tail bound conversion in Theorem 2 of [1], to ensure that the proposed algorithm achieves (ϵ, δ)-differential privacy, it suffices to satisfy:

$$
\beta _ { 0 } \lambda ^ { 2 } \left( T \cdot \frac { q _ { 1 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } + T \cdot \frac { q _ { 1 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } + T \cdot \frac { q _ { 1 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } + \left\lfloor \frac { T } { K } \right\rfloor \cdot \frac { q _ { 2 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } + 2 \left\lfloor \frac { T } { K } \right\rfloor \cdot \frac { q _ { 2 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } + \left\lfloor \frac { T } { K } \right\rfloor \cdot \frac { q _ { 2 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } \right) \leq \lambda \epsilon / 2 ,\tag{109}
$$

$$
\exp ( - \lambda \epsilon / 2 ) \leq \delta .\tag{110}
$$

In addition, according to Theorem 1 in [1], we need:

$$
\lambda \leq \operatorname* { m i n } \{ \sigma _ { \mathbf { z } } ^ { 2 } \operatorname { l o g } ( \frac { 1 } { \operatorname* { m a x } \{ q _ { 1 } , q _ { 2 } \} \sigma _ { \mathbf { z } } } ) , \sigma _ { \mathbf { y } } ^ { 2 } \operatorname { l o g } ( \frac { 1 } { \operatorname* { m a x } \{ q _ { 1 } , q _ { 2 } \} \sigma _ { \mathbf { y } } } ) , \sigma _ { \mathbf { z } } ^ { 2 } \operatorname { l o g } ( \frac { 1 } { \operatorname* { m a x } \{ q _ { 1 } , q _ { 2 } \} \sigma _ { \mathbf { z } } } ) \} .\tag{111}
$$

Given a constant $\textstyle \beta _ { 1 } \leq \operatorname { l o g } ( \frac { 1 } { \operatorname* { m a x } \{ q _ { 1 } , q _ { 2 } \} \cdot \operatorname* { m a x } \{ \sigma _ { \mathfrak { w } } , \sigma _ { \mathfrak { Y } } , \sigma _ { \mathfrak { z } } \} } )$ , we have that if λ satisfies:

$$
\lambda \leq \beta _ { 1 } \operatorname* { m i n } \{ \sigma _ { \mathbf { x } } ^ { 2 } , \sigma _ { \mathbf { y } } ^ { 2 } , \sigma _ { \mathbf { z } } ^ { 2 } \} ,\tag{112}
$$

then it also satisfies Eq. (111). Defining $\hat { \sigma } ^ { 2 } = \operatorname* { m i n } \{ \sigma _ { x } ^ { 2 } , \sigma _ { y } ^ { 2 } , \sigma _ { z } ^ { 2 } \}$ , we can also derive the following inequality:

$$
T \left( \frac { q _ { 1 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } + \frac { q _ { 1 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } + \frac { q _ { 1 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } \right) + \left\lfloor \frac { T } { K } \right\rfloor \cdot \left( \frac { q _ { 2 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } + \frac { 2 q _ { 2 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } + \frac { q _ { 2 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } \right) \leq \frac { 3 q _ { 1 } ^ { 2 } T } { \hat { \sigma } ^ { 2 } } + \frac { 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { T } { K } \right\rfloor } { \hat { \sigma } ^ { 2 } } .\tag{113}
$$

By setting $\begin{array} { r } { \lambda = \frac { 2 \log ( 1 / \delta ) } { \epsilon } } \end{array}$ , we can get:

$$
\frac { 2 \beta _ { 0 } \operatorname { l o g } ( 1 / \delta ) } { \epsilon } \left( T \cdot \frac { q _ { 1 } ^ { 2 } } { \sigma _ { \mathbf { z } } ^ { 2 } } + T \cdot \frac { q _ { 1 } ^ { 2 } } { \sigma _ { \mathbf { y } } ^ { 2 } } + T \cdot \frac { q _ { 1 } ^ { 2 } } { \sigma _ { \mathbf { z } } ^ { 2 } } + \left\lfloor \frac { T } { K } \right\rfloor \cdot \frac { q _ { 2 } ^ { 2 } } { \sigma _ { \mathbf { z } } ^ { 2 } } + 2 \left\lfloor \frac { T } { K } \right\rfloor \cdot \frac { q _ { 2 } ^ { 2 } } { \sigma _ { \mathbf { z } } ^ { 2 } } + \left\lfloor \frac { T } { K } \right\rfloor \cdot \frac { q _ { 2 } ^ { 2 } } { \sigma _ { \mathbf { y } } ^ { 2 } } \right) \leq \frac { \epsilon } { 2 } ,\tag{114}
$$

that is,

$$
T \left( \frac { q _ { 1 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } + \frac { q _ { 1 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } + \frac { q _ { 1 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } \right) + \left\lfloor \frac { T } { K } \right\rfloor \cdot \left( \frac { q _ { 2 } ^ { 2 } } { \sigma _ { x } ^ { 2 } } + \frac { 2 q _ { 2 } ^ { 2 } } { \sigma _ { z } ^ { 2 } } + \frac { q _ { 2 } ^ { 2 } } { \sigma _ { y } ^ { 2 } } \right) \leq \frac { \epsilon ^ { 2 } } { 4 \beta _ { 0 } \log ( 1 / \delta ) } .\tag{115}
$$

To guarantee that the Eq. (115) holds for all cases, let $\begin{array} { r } { \frac { 3 q _ { 1 } ^ { 2 } T } { \hat { \sigma } ^ { 2 } } + \frac { 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { T } { K } \right\rfloor } { \hat { \sigma } ^ { 2 } } \leq \frac { \epsilon ^ { 2 } } { 4 \beta _ { 0 } \log ( 1 / \delta ) } } \end{array}$ , which yields:

$$
\hat { \sigma } ^ { 2 } \geq \left( 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { T } { K } \right\rfloor \right) \frac { 4 \beta _ { 0 } \operatorname { l o g } ( 1 / \delta ) } { \epsilon ^ { 2 } } .\tag{116}
$$

By combining the setting $\begin{array} { r } { \lambda = \frac { 2 \log ( 1 / \delta ) } { \epsilon } } \end{array}$ with Eq. (116), we can derive that for any privacy budget

$$
\epsilon \leq 2 \beta _ { 0 } \beta _ { 1 } \left( 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { T } { K } \right\rfloor \right) ,\tag{117}
$$

the Eq. (111) is always satisfied. Consequently, we can conclude that there exist constants $\beta _ { 0 } , \beta _ { 1 }$ for any privacy budget $\begin{array} { r } { \epsilon   \leq   2 \beta _ { 0 } \beta _ { 1 } \left( 3 q _ { 1 } ^ { 2 } \dot { T } + 4 \dot { q _ { 2 } ^ { 2 } } \left\lfloor \frac { T } { K } \right\rfloor \right) } \end{array}$ with sampling rates $q _ { 1 }   =   m / M$ and $q _ { 2 } =$ $\tilde { m } / M$ , when min $\textstyle \left\{ \sigma _ { \mathbf { \mathit { x } } } , \sigma _ { \mathbf { \mathit { y } } } , \sigma _ { \mathbf { \mathit { z } } } \right\} \geq \sqrt { 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \left\lfloor \frac { T } { K } \right\rfloor } \frac { 2 \sqrt { \beta _ { 0 } \operatorname { l o g } ( 1 / \delta ) } } { \epsilon }$ , the proposed algorithm is $( \epsilon , \delta )$ differentially private for any $\delta > 0$

**Corollary F.1 (Tripartite Trade-off among Privacy, Utility, and Complexity)** To guarantee that the proposed DPDTO satisfies (ϵ, δ)-differential privacy as defined in Theorem $4 . 5 ,$ we set the noise multipliers as $\begin{array} { r } { \sigma _ { \pmb { x } } ^ { 2 } = \sigma _ { \pmb { y } } ^ { 2 } = \sigma _ { \pmb { z } } ^ { 2 } = \frac { 4 \beta _ { 0 } \log ( 1 / \delta ) } { \epsilon ^ { 2 } } \left( 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \lfloor \frac { T } { K } \rfloor \right) } \end{array}$ . By substituting these values into the convergence bound in Theorem $4 . 4 ,$ we obtain the non-asymptotic convergence rate with the privacy guarantee as follows:

$$
\begin{aligned} { } & { { } \frac { 1 } { T } \sum _ { t = 0 } ^ { T - 1 } \| \nabla L _ { \lambda } ( { x } ^ { t } , { y } ^ { t } , { z } ^ { t } ) \| ^ { 2 } \leq \frac { 4 ( L _ { \lambda } ( { x } _ { 0 } , { y } _ { 0 } , { z } _ { 0 } ) - f ^ { * } ) } { \sqrt { T } } + \left( \frac { 2 G _ { \mathbf { z } } ^ { 4 } } { c _ { \mathbf { z } } ^ { 2 } } + \frac { 4 G _ { \mathbf { y } } ^ { 4 } } { c _ { \mathbf { y } } ^ { 2 } } + \frac { 4 G _ { \mathbf { z } } ^ { 4 } } { c _ { \mathbf { z } } ^ { 2 } } \right) } \\ { } & { { } + \frac { 2 \hat { L } ^ { 2 } ( c _ { \mathbf { z } } ^ { 2 } + c _ { \mathbf { y } } ^ { 2 } + c _ { \mathbf { z } } ^ { 2 } ) } { \sqrt { T } } + \frac { \hat { L } ^ { 2 } ( 1 8 c _ { \mathbf { z } } ^ { 2 } + 1 2 c _ { \mathbf { y } } ^ { 2 } ) } { T } } \\ { } & { { } + \frac { \hat { L } ^ { 2 } \beta _ { 0 } \operatorname { l o g } ( 1 / \delta ) \left( 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \lfloor \frac { T } { K } \rfloor \right) } { \epsilon ^ { 2 } \sqrt { T } n m ^ { 2 } } \left( 3 2 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } + 3 2 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } + 3 2 d _ { 3 } c _ { \mathbf { z } } ^ { 2 } \right) } \\ { } & { { } + \frac { \hat { L } ^ { 2 } \beta _ { 0 } \operatorname { l o g } ( 1 / \delta ) \left( 3 q _ { 1 } ^ { 2 } T + 4 q _ { 2 } ^ { 2 } \lfloor \frac { T } { K } \rfloor \right) } { \epsilon ^ { 2 } T } \left( \frac { 9 6 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } + 6 4 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } } { n m ^ { 2 } } + \frac { 1 9 2 d _ { 1 } c _ { \mathbf { z } } ^ { 2 } + 1 2 8 d _ { 2 } c _ { \mathbf { y } } ^ { 2 } } { m ^ { 2 } } \right) } \\ \end{aligned}\tag{118}
$$

**Discussion:** Corollary F.1 reveals a fundamental tripartite trade-off in the proposed DPDTO among privacy, optimization utility, and communication complexity. First, as indicated by the last two terms of Eq. (118), enforcing stronger privacy guarantees (corresponding to a smaller ϵ) requires injecting more noise, thereby slowing the convergence rate and impairing final performance. Second, the parameter $K$ governs the balance between communication complexity and optimization utility. While a smaller $K$ provides a tighter value-function-embedded cutting plane relaxation and better performance, a larger K reduces communication overhead (as demonstrated in Theorem 4.6). However, a larger K also introduces stale value functions and outdated cutting planes, negatively impacting the overall optimization utility. This complex dynamic underscores a tripartite trade-off among privacy guarantees, optimization utility, and communication complexity.

## G Proof of Theorem 4.6

**Theorem 4.6 (Communication Complexity of DPDTO)** The communication complexity is typically measured as the total number of bits exchanged throughout the entire iterative process [84, 50]. Accordingly, the communication complexity of the proposed method can be formulated as:

$$
6 4 n ( d _ { 1 } + d _ { 2 } + d _ { 3 } ) T + 3 2 n ( d _ { 1 } + 2 d _ { 2 } + 3 d _ { 3 } ) \left\lfloor { T / K } \right\rfloor .\tag{119}
$$

## Proof:

In the proposed method, there are two primary processes involving information exchange: the construction and update of the value-function-embedded privacy-preserving cutting plane relaxation, and the iterative update of variables within the privacy-preserving distributed optimization algorithm. In the first process, at every K iteration, worker i first transmits $\tilde { \Delta } _ { z } ^ { i , t } \in \mathbb { R } ^ { d _ { 3 } }$ to the master. Then, the master computes and broadcasts the updated $\begin{array} { r } { \boldsymbol { z } ^ { * } = \boldsymbol { z } ^ { t } - \frac { \eta _ { \boldsymbol { z } } } { n } \sum _ { i = 1 } ^ { n } \tilde { \Delta } _ { \boldsymbol { z } } ^ { t } \in \mathbb { R } ^ { d _ { 3 } } } \end{array}$ back to the workers. Therefore, the communication complexity of this stage can be expressed as:

$$
\mathcal { I } _ { 1 } = 6 4 n d _ { 3 } \left\lfloor \frac { T } { K } \right\rfloor .\tag{120}
$$

Next, the algorithm proceeds to update the outer-level cutting planes. During this phase, each worker first transmits $\tilde { \Delta } _ { \pmb { y } } ^ { i , t } \in \mathbb { R } ^ { d _ { 2 } }$ to the master node. The master then computes $\begin{array} { r } { \bar { \Delta ^ { t } } = \frac { \bar { 2 } \eta _ { y } } { n } \hat { V } ( \pmb { x } ^ { t } , \pmb { y } ^ { t } , z ^ { t } ) \in } \end{array}$ $\mathbb { R } ^ { d _ { 2 } }$ and broadcasts it back to all workers. Following this, the workers calculate their respective local Hessian-vector products, $H V X _ { i } ^ { t } \in \mathbb { R } ^ { d _ { 1 } }$ and $H V \tilde { Z _ { i } ^ { t } } \in \mathbb { R } ^ { d _ { 3 } }$ , and upload them to the master node to construct the new cutting planes. Consequently, the communication complexity for this stage is given by

$$
\mathcal { I } _ { 2 } = ( 3 2 n d _ { 1 } + 6 4 n d _ { 2 } + 3 2 n d _ { 3 } ) \left\lfloor \frac { T } { K } \right\rfloor .\tag{121}
$$

Regarding the second procedure, at each iteration, each worker i uploads its local updates, that is, $\Delta _ { \pmb { x } } ^ { i , t }   \in   \mathbb { R } ^ { \widetilde { d } _ { 1 } } ,   \Delta _ { \pmb { y } } ^ { i , t }   \in   \mathbb { R } ^ { \widetilde { d } _ { 2 } }$ , and $\Delta _ { \pmb { z } } ^ { i , t }   \in   \mathbb { R } ^ { d _ { 3 } }$ , to the master node. The master then aggregates this received information to update the global variables $\pmb { x } ^ { t + 1 }   \in   \mathbb { R } ^ { d _ { 1 } } ,   \pmb { y } ^ { t + 1 }   \in   \mathbb { R } ^ { d _ { 2 } }$ , and $\boldsymbol { z } ^ { t + 1 }   \in   \mathbb { R } ^ { d _ { 3 } }$ which are subsequently transmitted back to all workers. Thus, the communication complexity for this phase is

$$
\mathcal { I } _ { 3 } = 6 4 n ( d _ { 1 } + d _ { 2 } + d _ { 3 } ) T .\tag{122}
$$

Consequently, according to Eqs. (120), (121), and (122), we can conclude that the overall communication complexity of the proposed method can be expressed as:

$$
\mathcal { I } _ { 1 } + \mathcal { I } _ { 2 } + \mathcal { I } _ { 3 } = 6 4 n ( d _ { 1 } + d _ { 2 } + d _ { 3 } ) T + 3 2 n ( d _ { 1 } + 2 d _ { 2 } + 3 d _ { 3 } ) \left\lfloor \frac { T } { K } \right\rfloor .\tag{123}
$$

## H Limitations

In this work, we propose a distributed trilevel optimization framework with theoretical privacy guarantees. To the best of our knowledge, this is the first work to investigate differentially private trilevel optimization. As discussed in this work, trilevel optimization is more vulnerable to privacy leakage than single-level and bilevel optimization. Similarly, multilevel optimization problems with more than three levels are even more susceptible to privacy leakage. However, since such problems are relatively less common in machine learning applications, they are not considered in this work and are left for future investigation.

## I Broader Impacts

This work has positive societal impacts by enabling efficient and privacy-preserving solutions to distributed trilevel optimization problems, which are widely used in machine learning and networking. The proposed method facilitates the secure, scalable, and collaborative deployment of AI systems in highly sensitive domains, such as healthcare and finance, thereby effectively mitigating the risks of data leakage.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The main claims in the abstract and introduction are supported by the proposed algorithm in Sec. 3, the theoretical analyses in Sec. 4, and the experimental results in Sec. 5. Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The limitations of this work are discussed in Appendix H.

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

Justification: All assumptions are shown in Sec. 4. The complete proofs of the theoretical results are provided in Appendix D, E, F, and G.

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

Justification: The detailed experimental settings are provided in Sec. 5 and Appendix A. Guidelines:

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

Answer: [N/A]

Justification: The principal contribution of this study lies in the theoretical realm.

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

Justification: Please refer to Appendix A.1 and A.2.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: All experiments in this paper were repeated five times. Please refer to the experimental results in Sec. 5.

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

Justification: Detailed information about the computational resources and experimental settings is provided in Appendix A.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: Yes. The research complies with the NeurIPS Code of Ethics.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The societal impacts of this work are discussed in Appendix I.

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

Justification: This paper poses no such risks.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: Yes, all datasets are properly cited and the licenses are respected.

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

Justification: This paper does not release new assets.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: This paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: This paper does not involve crowdsourcing nor research with human subjects Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [N/A]

Justification: The proposed method does not involve LLMs as a component of the core methodology.

## Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.