# Inverse Linear Bandits via Linear Programs

**Ziqing Song** Peking University 2200012912@stu.pku.edu.cn

**Lin F. Yang** University of California, Los Angeles linyang@ee.ucla.edu

**Ruosong Wang** Peking University ruosongwang@pku.edu.cn

## Abstract

Inverse reinforcement learning (IRL) is a well-established paradigm for circumventing the need for explicit reward. In this paper, we study the problem of estimating the reward function from a single sequence of actions (i.e., a demonstration) of a stochastic linear bandit algorithm. Our main result is a unified approach for inverse linear bandits, based on the idea of formulating a linear program by tightly characterizing the confidence intervals of pulled actions. We show that the estimation error of our algorithms matches the information-theoretic lower bound, up to polynomial factors in d and log T, where d is the dimensionality of the feature space and T is the length of the demonstration. Compared to prior approaches, our approach (i) gives a unified reward estimator that works when the demonstrator employs LinUCB or Phased Elimination, two popular algorithms for stochastic linear bandits, while existing estimator only works for Phased Elimination; (ii) does not require access to hyperparameters or internal states of the demonstrator algorithm as required by prior work; and (iii) works for general action sets, while existing estimator requires assumptions on the density and geometry of the action set. We further demonstrate the practicality of our new approach by validating our new algorithms on synthetic data and demonstrations constructed from real-world datasets, where our estimators significantly outperform existing ones.

## 1 Introduction

A central challenge in applying reinforcement learning (RL) to real-world problems is designing a suitable reward function. This process, often called reward engineering, is notoriously difficult and time-consuming [Anderson, 2001]. More importantly, a misspecified reward can lead to undesirable agent behaviors, a phenomenon known as reward hacking [Amodei et al., 2016]. Inverse Reinforcement Learning (IRL) [Ng and Russell, 2000, Abbeel and Ng, 2004] provides a powerful framework to address this challenge by formalizing the concept of learning from demonstration. Instead of manually crafting a reward function, the goal in IRL is to infer the underlying reward function that an expert demonstrator is optimizing. This paradigm has successfully powered applications in domains like robotics and autonomous driving [Abbeel et al., 2010, Ziebart et al., 2008].

Traditional IRL frameworks have largely converged on the assumption that the demonstrator’s policy is optimal[Ng and Russell, 2000, Abbeel and Ng, 2004, Ziebart et al., 2008]. While this provides a powerful learning signal, this stringent assumption introduces two critical challenges. First, it can lead to high sample complexity; when a policy is already (near-)optimal, a single trajectory provides poor directional coverage, often requiring multiple independent demonstrations to recover the reward. Second, it suffers from a well-known non-identifiability issue [Ng and Russell, 2000]: a single optimal policy can be consistent with an entire family of different reward functions, making it difficult to capture the demonstrator’s true intent.

This work adopts a complementary observational regime: rather than assuming access to a static, optimal policy, we observe the actions of a learning agent as it converges toward optimality. While the focus on optimal experts has become the standard paradigm, our setting aligns more closely with the broader historical vision of the field. As noted by Russell [1998], the foundational goal of IRL was to infer reward functions by observing an agent during the learning process, rather than only after it has reached a steady state. The sequence of actions taken by a learning algorithm is information-theoretically richer than a final deterministic policy. In this view, early exploration and suboptimal choices are not noise; they are crucial signals that reveal the relative quality of different actions, allowing us to break the non-identifiability deadlock and reduce sample complexity.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

The practical necessity of this approach is underscored by the widespread deployment of bandit algorithms in modern digital infrastructure, such as recommendation systems and dynamic pricing. For example, in an internal audit of a large-scale recommendation system, where contextual bandit methods are widely studied [Li et al., 2010], the auditor may observe the sequence of displayed items from system logs, but not individual user-level feedback such as clicks, purchases, or dwell time, due to privacy or data-access restrictions. At the same time, the auditor may have access to aggregate statistics, such as average click-through rate or total revenue over the audit period. Such aggregate information can provide a coarse estimate of the optimal one-step reward value, while revealing far less information than the full sequence of individual feedback signals.

Beyond automated systems, this regime offers a pathway towards learning from human experts [Guo et al., 2021]. Humans frequently face bandit-like trade-offs, balancing exploration of new possibilities with exploitation of known successes. While human demonstrators do not explicitly execute rigid mathematical procedures, their natural learning behavior often exhibits the same fundamental properties as high-performance bandit algorithms: they concentrate their efforts on high-value actions as information accumulates. By studying the inverse problem for these algorithms, we establish the theoretical limits of what can be recovered from an adaptive demonstrator, providing a rigorous foundation for distilling complex human intent into interpretable reward models [Brown et al., 2019].

In fact, the issues of sample complexity and identifiability occur even in the much simpler stochastic multi-armed bandit (MAB) setting. To resolve these issues, Guo et al. [2021] introduce the inverse bandit paradigm, where the goal is to estimate the reward structure by observing a single online demonstration of a low-regret algorithm. In particular, when the demonstrator employs Successive Arm Elimination (SAE) [Even-Dar et al., 2006] or Upper Confidence Bound (UCB) [Auer, 2002], Guo et al. [2021] show that the demonstrator’s behavior (i.e., the sequence of arms picked by the demonstrator) would be sufficient to circumvent identifiability issues and the requirement of multiple demonstrations, and optimal reward estimators could be built based on that. A subsequent work [Guha et al., 2024] studied stochastic linear bandits and constructed a reward estimator from a single Phased Elimination demonstration, as a first step toward IRL with large action sets.

Meanwhile, the estimator by Guha et al. [2024] has the following limitations: (i) the estimator only works when the demonstrator employs Phased Elimination [Valko et al., 2014, Lattimore and Szepesvári, 2020]; (ii) the estimator requires assumptions on the density and geometry of the action set; (iii) the estimator requires access to hyperparameters and internal states of the demonstrator algorithm. In fact, the first two limitations have been explicitly discussed by Guha et al. [2024], and weakening these assumptions has been left as an open problem for future work.

In terms of methodology, the estimator by Guha et al. [2024] employs the least squares estimator, and only utilizes actions from the last epoch of the Phased Elimination demonstrator to form the final estimator. On the other hand, actions picked in any epoch of Phased Elimination reveal certain information about the ground truth reward parameter which could be utilized to obtain a more accurate estimate. $\mathbf { E . g . }$ , if an action a is picked in the l-th epoch, then it can be shown that the suboptimality gap of a is at most $2 ^ { - l } .$ In this sense, using only actions from the last epoch is clearly insufficient for extracting all available information from the demonstration. This seems to be a fundamental limitation of the framework employed by Guha et al. [2024], as it is hard to utilize data with different accuracy levels in least squares estimate. This also explains why the estimator by Guha et al. [2024] works only for Phased Elimination, requires assumptions on the action set, and requires access to the internal states of the demonstrator.

In this paper, we show it is possible to address all the above limitations, using a unified approach, for the problem of inverse linear bandits. Our new idea is to formulate a linear program by tightly characterizing the confidence intervals of pulled actions to form the reward estimator. We show that the estimation error of our estimator matches the information-theoretic lower bound, up to polynomial factors in d and log T, where d is the dimensionality of the feature space and T is the length of the demonstration. Moreover, our approach (i) gives a unified reward estimator that works when the demonstrator employs LinUCB [Dani et al., 2008, Chu et al., 2011, Abbasi-Yadkori et al., 2011] or Phased Elimination [Valko et al., 2014, Lattimore and Szepesvári, 2020], two popular algorithms for stochastic linear bandits; (ii) does not require access to hyperparameters or internal states of the demonstrator algorithm; and (iii) works for general action sets. Besides the demonstration (the sequence of arms picked by the demonstrator), the only additional input required by our algorithm is (an approximation of) the best reward, which we show to be necessary for breaking symmetry. We further illustrate the practicality of our new approach by validating our new algorithms on synthetic data and demonstrations constructed from real-world datasets, where our estimators significantly outperform the estimator by Guha et al. [2024].

**Our Contributions.** Below we give a more detailed description of our main contributions.

• We first show that when the demonstrator employs LinUCB or Phased Elimination, for any action a in the action set, the estimation error of any reward estimator is lower bounded by a quantity related to a and the inverse expected feature covariance matrix of the demonstrator. This lower bound serves as a concrete baseline when analyzing specific reward estimators.

• We develop a unified inverse estimator of the reward parameter from a single demonstration from the demonstrator, and the same estimator works when the demonstrator employs LinUCB or Phased Elimination. The estimation error of our estimator matches the aforementioned information-theoretic lower bound, up to polynomial factors in d and log T. Our estimator requires only an approximation of the best reward, does not require access to hyperparameters or internal states of the demonstrator algorithm, and does not place any assumption on the density or geometry of the action set.

• Completing our theory, we perform experiments to validate our new estimators on synthetic data and demonstrations constructed from real-world datasets to illustrate the empirical superiority of our estimator over existing ones.

## 2 Related work.

**Stochastic Linear Bandits.** Stochastic linear bandits were introduced by Abe and Long [1999]. Since its introduction, various algorithms have been proposed [Auer, 2002, Dani et al., 2008, Chu et al., 2011, Abbasi-Yadkori et al., 2011, Agrawal and Goyal, 2013], and we refer readers to the monograph by Lattimore and Szepesvári [2020] for a comprehensive literature review. In this paper, we construct inverse reward estimators when the demonstrator employs LinUCB [Dani et al., 2008, Li et al., 2010, Chu et al., 2011, Abbasi-Yadkori et al., 2011] or Phased Elimination [Valko et al., 2014, Lattimore and Szepesvári, 2020], two popular algorithms for stochastic linear bandits. LinUCB and Phased Elimination could be regarded as generalizations of UCB [Auer, 2002] and SAE [Even-Dar et al., 2006], two demonstrators studied in the multi-armed bandits setting by Gao et al. [2018], to the linear bandits setting. Besides LinUCB and Phased Elimination, other algorithms (e.g., linear Thompson sampling [Agrawal and Goyal, 2013]) exist for linear bandits, and an interesting future direction is to generalize our techniques to handle more demonstrator algorithms.

**IRL.** The framework of IRL is established by [Ng and Russell, 2000, Abbeel and Ng, 2004] to formalize the concept of learning from demonstration. However, non-identifiability is a well-known issue in IRL, and recent research on this issue [Cao et al., 2021, Lindner et al., 2022, Metelli et al., 2023] has emphasized the importance of incorporating more exploration in the expert’s demonstrations. Nevertheless, existing works on IRL mostly focus on demonstrations generated by an optimal policy, though some works also consider sub-optimal experts [Gao et al., 2018, Brown et al., 2019, Poiani et al., 2024]. Jacq et al. [2019] studied the problem of learning from a policy optimization algorithm, though they focus primarily on the empirical aspects.

As mentioned in the introduction, the inverse bandit paradigm was first introduced by Guo et al. [2021], where it has been shown that when the demonstrator employs SAE or UCB, optimal reward estimators could be built based on a single demonstration. This framework was later generalized to linear bandits by Guha et al. [2024]. In this paper, we focus on the same inverse linear bandit setting as Guha et al. [Guha et al., 2024], and our goal is to address the limitations discussed above.

## 3 Problem Formulation

**Stochastic Linear Bandits.** In the stochastic linear bandit setting, in each round $1   \leq   t   \leq   T$ , an algorithm selects an action $a _ { t }$ from the action set $\mathcal { A } \subset \mathbb { R } ^ { d }$ and observes a reward $x _ { t } = \langle a _ { t } , \theta ^ { * } \rangle + \eta _ { t }$ Here, $\theta ^ { * }   \in   \mathbb { R } ^ { d }$ is an unknown parameter with $\| \theta ^ { * } \| _ { 2 }   \leq   \sqrt { d } ,$ the action set $\mathcal { A }$ satisfies $\| a \| _ { 2 }   \leq   1$ for all $a \in { \mathcal { A } } ,$ and the mean rewards are bounded with $\langle a , \theta ^ { * } \rangle \leq 1$ The noise $\eta _ { t }$ is conditionally 1-sub-Gaussian given existing observations. The goal is to minimize the pseudo-regret, $\begin{array} { r } { R _ { T } = \sum _ { t = 1 } ^ { T } \left[ \mu ^ { * } - \left\langle a _ { t } , \theta ^ { * } \right\rangle \right] } \end{array}$ , where $\mu ^ { * } = \operatorname { m a x } _ { a \in \mathcal { A } } \langle a , \theta ^ { * } \rangle$ is the optimal reward value.

We consider two standard stochastic linear bandit algorithms as demonstrators: Phased Elimination and LinUCB. Their pseudocode is deferred to Appendix A.

**Demonstrator I: Phased Elimination.** Phased Elimination [Valko et al., 2014, Lattimore and Szepesvári, 2020] operates in sequential phases $\ell \; = \; 1 , 2 , \ldots , L$ , maintaining an active arm set $\mathcal { A } _ { \ell }$ that shrinks over time. Each phase uses the G-optimal design (see Appendix B for the definition) to determine the allocation of pulls among remaining arms; its forma<u>l pseud</u>ocode is given in Appendix A. This approach is known to achieve a regret bound of $O ( d { \sqrt { T \log T } } )$ [Lattimore and Szepesvári, 2020].

**Demonstrator II: LinUCB.** LinUCB [Dani et al., 2008] follows an optimistic approach by maintaining and updating a regularized least-squares estimate of the reward parameter $\theta ^ { * }$ . At each round, it selects the action with the largest upper confidence bound; its formal pseudocode is given in Appendix A. LinUCB is known to achieve a regret bound of $\mathcal { O } ( d \sqrt { T } \log T )$ [Dani et al., 2008].

**Inverse Linear Bandits.** We now formally define the inverse linear bandit problem. The inverse learner is assumed to have access only to the sequence of actions $( a _ { 1 } , a _ { 2 } , \ldots , a _ { T } )$ produced by a single run of either Phased Elimination or LinUCB. Moreover, we have access to $\mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$ which is an approximation of the optimal reward value. Importantly, the inverse learner does not observe the corresponding rewards $( x _ { 1 } , x _ { 2 } , \ldots , x _ { T } )$ . Given these inputs, the inverse learner outputs an estimate $\hat { \theta }$ of the true reward parameter $\theta ^ { * }$

Remark on the necessity of knowing $\mu .$ We prove in Appendix C that if we have no information about $\mu ^ { * }$ , the demonstrations generated by Phased Elimination or LinUCB could be identical, i.e., follow the same distribution, for different values of $\mu ^ { * }$ . Therefore, it is necessary to know $\mu ^ { * }$ , or at least approximately, to break symmetry and to enable learning the reward parameter $\theta ^ { * }$ . Moreover, similar to prior work [Guo et al., 2021, Guha et al., 2024], when $\mu ^ { * }$ is unknown, we may restrict ourselves to estimating rewards up to additive shift of $\mu ^ { * }$

Remark on aggregate reward information. The side information $\mu$ can be obtained without observing individual rewards. Suppose the inverse learner observes only the aggregate reward $\bar { X } _ { T } =$ $T ^ { - 1 } \textstyle \sum _ { t = 1 } ^ { T } x _ { t }$ . If the demonstrator has pseudo-regret at most $R _ { T } ,$ then $\mathbb { E } [ \bar { X } _ { T } ] = \mu ^ { * }   -   R _ { T } / T$ . Hence, by sub-Gaussian concentration, $\mu { = } \bar { X } _ { T } + R _ { T } / T + O ( \sqrt { \operatorname { l o g } ( 1 / \delta ) / T } )$ satisfies $\mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$ pwith high probability for an appropriate κ. Thus, the average reward can yield a valid estimate of $\mu ^ { * }$ even when the individual rewards $( x _ { 1 } , \ldots , x _ { T } )$ are hidden.

**Estimation objective and notation.** The theoretical metric is $| a ^ { \top } ( \hat { \theta }   -   \theta ^ { * } ) |$ ; experiments report relative parameter error. For $M \succeq 0$ , write $\| v \| _ { M } = ( v ^ { \top } M v ) ^ { 1 / 2 }$ . δP<sub>E</sub> and δ<sub>UCB</sub> are the demonstrators’ failure probabilities. Further details appear in Appendix H.

## 4 Fundamental Limits on Inverse Reward Estimation

In this section, we present an information-theoretic lower bound that applies to any inverse learner. Our lower bound shows that, for a fixed action $a \in \mathcal { A }$ , the estimation error of any estimator is lower bounded by $\Omega ( \| a \| _ { \bar { V } ^ { - 1 } } )$ . Here, $\bar { V }$ is the expected feature covariance matrix of the demonstrator. This lower bound will later serve as a concrete baseline when analyzing specific reward estimators.

**Theorem 4.1.** Consider a $T   \geq   3$ -round linear bandit M with standard Gaussian noise, where $\theta \in \mathbb { R } ^ { d }$ is the true reward parameter and A is the action set. For any demonstrator algorithm, for any action $a \in { \mathcal { A } } ,$ there exists another linear bandit instance $\mathcal { M } _ { a } ^ { \prime }$ with parameter $\theta _ { a } ^ { \prime } \in \mathbb { R } ^ { d }$ and the same action set $\mathcal { A } ,$ such that for any estimator Ψ that maps the sequence of actions $( a _ { 1 } , \ldots , a _ { T } )$ to a parameter estimate $\textstyle \hat { \theta } { = } \Psi ( a _ { 1 } , \ldots , a _ { T } ) , \operatorname* { m a x } _ { \nu \in \{ \theta , \theta _ { a } ^ { \prime } \} } \mathbb { P } _ { \nu } \left( | a ^ { \top } ( \hat { \theta } - \nu ) | \geq \frac { 1 } { 2 } \| a \| _ { \overline { { V } } ^ { - 1 } } \right) \geq \frac { 1 } { 1 2 } .$ , where $\mathbb { P } _ { \nu }$ denotes the probability distribution over action sequences induced by the demonstrator under a linear bandit instance with parameter ν and $\begin{array} { r } { \overline { { V } }   =   I   + \mathbb { E } _ { \theta } \left[ \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top } \right] } \end{array}$ is the expected feature covariance matrix of the demonstrator under instance M.

Moreover, when the demonstrator algorithm employs Phased Elimination or LinUCB with $\delta _ { \mathsf { P E } } \leq$ $1 / T \: { o r } \: \delta _ { \mathsf { U C B } } \leq 1 / T ,$ , the above result holds even if the estimator has access to µ, an approximation of the optimal reward value satisfying $\mu   \in   [ \mu ^ { * } , \mu ^ { * } + \kappa ]$ with $\kappa   =   O \left( d \log T / \sqrt { T } \right)$ . (Proof in Appendix E.)

Our proof is based on the change of distribution argument [Kaufmann et al., 2016]. In our formal proof, we actually prove a stronger statement: even if the estimator has access to the sequence of rewards observed by the demonstrator, the same lower bound still holds. Note that providing more information to the estimator only makes the lower bound stronger. Meanwhile, all our estimators do not rely on access to the sequence of rewards observed by the demonstrator, as stated in Section 3.

Intuitively, $\| a \| _ { \bar { V } ^ { - 1 } }$ quantifies the amount of information the demonstrator has provided for a specific action a. When specializing to the special case of multi-armed bandits, the lower bound in Theorem 4.1 is equivalent to the hardness result in Guo et al. [2021] (which works only for multi-armed bandits). To see this, we may associate each arm in multi-armed bandits with a standard basis vector, in which case our lower bound is equivalent to min $\textstyle \{ \frac { 1 } { \mathbb { E } [ \sqrt { n _ { i } } ] } , 1 \}$ , where $n _ { i }$ is the number of times that the demonstrator algorithm pulls action i. Therefore, Theorem 4.1 could be seen as a generalization of the hardness result in Guo et al. [2021] to the linear bandits setting. Indeed, Theorem 4.1 is also proved using the change of distribution argument Kaufmann et al. [2016], though a different argument is needed to relate the amount of uncertainty to $\| a \| _ { \bar { V } ^ { - 1 } }$

## 5 Warmup: Reward Estimators for Phased Elimination

In this section, we present reward estimators for Phased Elimination (Algorithm 3). These estimators serve as a warmup for the more complicated estimators in Section 6.

The high-level idea behind our estimator is simple: when the demonstrator algorithm is Phased Elimination, if an action $a _ { t }$ is pulled in the ℓ-th phase, by standard analysis, we are certain that $a _ { t } ^ { \top } \theta ^ { * } \in [ \mu ^ { * } - 8 \cdot 2 ^ { - \ell } , \mu ^ { * } ] ,$ , since otherwise a would have already been eliminated in previous phases. Assuming access to $\mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$ , we then know that $a _ { t } ^ { \top } \theta ^ { * } \in [ \mu - 8 \cdot 2 ^ { - \ell } - \kappa , \mu ]$ , which we add into the set of constraints. The final estimate $\hat { \theta } ,$ is simply an arbitrary vector satisfying all the above constraints. Note that all constraints we have imposed are linear constraints w.r.t. the unknown parameters, which means the final program is a linear program (LP) which can be efficiently solved.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 3 Reward Estimator for Phased Elimination
1: Input: sequence of actions executed by the demonstrator $( a _ { 1 } , a _ { 2 } , \ldots , a _ { T } ) , \mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$
2: Set $\hat { \theta }$ to be a vector satisfying
$\forall a _ { t } , \mu - 8 \cdot 2 ^ { - \ell _ { t } } - \kappa \leq \hat { \theta } ^ { \top } a _ { t } \leq \mu ,$
where $\ell _ { t } \geq 1$ is the phase that the action $a _ { t }$ is pulled.
3: return $\hat { \theta }$
</div>

**Analysis of Algorithm 3.**The following theorem characterizes the performance of Algorithm 3.

**Theorem 5.1.** With probability at least $1 \mathrm { ~ - ~ } \delta _ { \mathsf { P E } }$ , the LP in Algorithm 3 has $a$ feasible solution. Moreover, let ˆ<sub>θ</sub> be a feasible solution of the LP in Algorithm 3, for any action $a   \in   \mathcal { A } , \; | a ^ { \top } ( \hat { \theta }   -$ $| \theta ^ { * } ) | \; \leq \; O \left( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } ( L / \delta _ { \mathsf { P E } } ) } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \| a \| _ { \hat { V } ^ { - } }$ 1 , where $\begin{array} { r } { \hat { V }   =   \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top }   +   I . } \end{array}$ . (Proof in Appendix F.1.)

Remark. The $\sqrt { T } \kappa \| a \| _ { \hat { V } ^ { - 1 } }$ term reflects the intrinsic uncertainty caused by only knowing $\mu ^ { * }$ up to accuracy κ; a simple counterexample is given in Appendix D.

Remark on partial observability. The same LP-based guarantee applies if the inverse learner observes only a suffix $( a _ { \tau + 1 } , \ldots , a _ { T } )$ of the trajectory: we impose the constraints only on the observed actions, and replace $\hat { V } = I + \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top } \mathrm { ~ b y ~ } \hat { V } ^ { \mathrm { o b s } } = I + \sum _ { t = \tau + 1 } ^ { T } a _ { t } a _ { t } ^ { \top }$ <sup>in</sup> the bound. Thus missing P Pearly rounds only changes the covariance benchmark and introduces no additional penalty term.

Theorem 5.1 shows that for a fixed action $a ,$ the estimation error of Algorithm 3 is upper bounded by $O \left( { \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } ( L / \delta _ { \mathsf { P E } } ) } + \sqrt { T \kappa ^ { 2 } } } \right) \cdot \| a \| _ { \hat { V } ^ { - 1 } }$ , where $\hat { V }$ is the empirical feature covariance matrix of the demonstrator. On the other hand, the lower bound in Theorem 4.1 shows that the estimation error is lower bounded by $\| a \| _ { \overline { { V } } ^ { - 1 } }$ , where $\overline { { V } }$ is the expected feature covariance matrix of the demonstrator. At this point, a natural question is whether the empirical feature covariance matrix $\hat { V }$ will concentrate around its mean $\overline { { V } } .$ Note that this is a question purely related to the demonstrator algorithm, and has nothing to do with the inverse estimator. In the following theorem, we show that at least for Phased Elimination, it is indeed the case.

**Theorem 5.2.** In Phased Elimination, if the failure probability δPE satisfies d log $^ \textrm { \scriptsize 6 + }$ log $\textstyle \left( \frac { L ( L + 1 ) } { \delta _ { \mathsf { P E } } } \right) \: \geq \: ( 1 \: + \: c ) \left( d \operatorname { l o g } 6 + \operatorname { l o g } \left( \frac { L ( L + 1 ) } { 1 / T } \right) \right)$ for any $c   >   0 ,$ then $\overline { { V } }   \preceq   O ( d ^ { 2 } )$ · Vˆ holds with probability 1 − 1/T. (Proof in Appendix F.2.)

Remark on the constraint on $\delta _ { \mathsf { P E } } ,$ . To show that the empirical feature covariance matrix $\hat { V }$ of Phased Elimination concentrates around its mean, Theorem 5.2 put a constraint on $\delta _ { \mathsf { P E } }$ , which, roughly speaking, requires the algorithm to use a confidence interval with length slightly longer than that when $\bar { \delta _ { \mathsf { P E } } } = \bar { 1 } / T$ . First, such constraint is on the parameter used by the demonstrator algorithm when generating the demonstration, and our inverse reward estimator does not require access to $\delta _ { \mathsf { P E } }$ Moreover, such constraint on $\delta _ { \mathsf { P E } }$ is necessary even in the multi-armed bandit case. To see this, in any phase of the algorithm, for any $a   \in   \dot { \mathcal { A } } ,$ if the upper confidence bound of a is equal to its ground truth mean reward, while the lower confidence bound of $a ^ { * }$ is equal to $\mu ^ { * }$ , then a would be eliminated regardless of the suboptimality gap of $a ,$ in which case the concentration result fails. By slightly increasing the confidence interval, we make sure that Phased Elimination maintains sufficient exploration across all relevant directions in the action set. On the other hand, such requirement only increases the regret bound by a small constant factor. We also note that in practice, exact confidence interval calculation is rarely feasible, and in most cases upper bounds are used, in which case our constraint automatically holds. Moreover, even if the constraint on δ<sub>PE</sub> does not hold, Theorem 5.1 still holds, albeit the estimation error might not match the information-theoretic lower bound in Theorem 4.1 in this case. Finally, we remark that such constraint was also implicitly used in prior work [Guo et al., 2021, Guha et al., 2024], and we choose to make it explicit for transparency.

Combining Theorem 5.1 with Theorem 5.2, it is clear that for any action $a ,$ the estimation error of Algorithm 3 is upper bounded by $O \left( { \sqrt { d ^ { 4 } \operatorname { l o g } T \operatorname { l o g } ( L / \delta _ { \mathsf { P E } } ) } + \sqrt { d ^ { 2 } T \kappa ^ { 2 } } } \right) \cdot \| a \| _ { \overline { { V } } ^ { - 1 } }$ , where $\| a \| _ { \overline { { V } } ^ { - 1 } }$ is the best estimation error of any possible reward estimator. Therefore, Algorithm 3 is no worse than any other estimator up to a factor of $O \left( \sqrt { d ^ { 4 } \operatorname { l o g } T \operatorname { l o g } ( L / \delta _ { \mathsf { P E } } ) } + \sqrt { d ^ { 2 } T \kappa ^ { 2 } } \right)$

**Implementing Algorithm 3.** As mentioned earlier, the constraints in Algorithm 3 form an LP with d variables. Moreover, since there are at most $O ( d ^ { 2 } )$ unique actions pulled at each phase $\ell ,$ the total number of constraints is $O ( d ^ { 2 } L )$ where $L$ is the number of phases of Phased Elimination. Therefore, to implement Algorithm $\dot { 3 } ,$ the only non-trivial part is to calculate $\ell _ { t } ,$ which is the phase that the action $a _ { t }$ is pulled in Phased Elimination. $\ell _ { t }$ could be exactly calculated in many scenarios. For instance, if we have access to certain hyperparameters $( \mathbf { e . g . }$ the failure probability $\delta _ { \mathsf { P E } } )$ of the demonstrator (Algorithm 1), we would know the total number of pulls in each phase, in which case $\ell _ { t }$ could be easily calculated. Moreover, if the G-optimal design of Algorithm 1 has exactly $\frac { d ( d { + } 1 ) } { 2 }$ actions on its support in each phase $\ell ,$ then we could simply set $\ell _ { t } = \ell _ { t - 1 } + 1$ after encountering $\frac { d ( d { + } 1 ) } { 2 }$ unique actions on the sequence of actions executed by the demonstrator $( a _ { 1 } , a _ { 2 } , \ldots , a _ { T } )$ and set $\ell _ { t } = \ell _ { t - 1 }$ otherwise. Algorithm 4 avoids such hyperparameters and implementation details.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 4 Reward Estimator for Phased Elimination
1: Input: sequence of actions executed by the demonstrator $( a _ { 1 } , a _ { 2 } , \ldots , a _ { T } ) , \mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$
2: Solve the LP
$( \hat { \theta } , \hat { C } ) \in \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \theta \in \mathbb { R } ^ { d } , \; C \geq 0 } C \quad \operatorname { s . t . } \quad \mu - C \sqrt { d ^ { 2 } / t } - \kappa \leq \theta ^ { \top } a _ { t } \leq \mu , \; \forall t \in [ T ] .$
3: return $\hat { \theta } .$
</div>

In Algorithm 4, for each action $a _ { t }$ , we add a constraint $\mu - C \cdot \sqrt { d ^ { 2 } / t } - \kappa \leq \hat { \theta } ^ { \top } a _ { t } \leq \mu ,$ , where C is a global parameter. Our approach finds the smallest $C \geq 0$ pso that the $\mathbf { L P }$ is still feasible. The intuit<u>ion behind this a</u>pproach, is that for each action $a _ { t }$ , th<u>e phase ℓ th</u>at $a _ { t }$ is pulled satisfies $2 ^ { - \ell } =$ $O ( \sqrt { d ^ { 2 } \operatorname { l o g } ( \ell / \delta _ { \mathsf { P E } } ) / T } )$ . Therefore, by taking $C   =   O ( \sqrt { \log ( L / \delta _ { \mathsf { P E } } ) } )$ , the LP must be feasible, in p pwhich case Algorithm 4 recovers the constraints in Algorithm 3 (up to constants in the constraints), which implies the estimation error of Algorithm 4 is close to that of Algorithm 3. The following theorem formalizes the above intuition.

**Theorem 5.3.** Let $\hat { \theta }$ be a feasible solution of the LP in Algorithm 4. With probability at least 1 − δ<sub>PE</sub>, for any action $a \: \in \: \mathcal { A } , \; | a ^ { \top } ( \hat { \theta } - \theta ^ { * } ) | \: \leq \: O \left( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } ( L / \delta _ { \mathsf { P E } } ) } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \| a \| _ { \hat { V } ^ { - 1 } } ,$ where $\begin{array} { r } { \hat { V } = \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top } + I . } \end{array}$ (Proof in Appendix $F . 3 . )$

Note that by minimizing $C ,$ we ensure that the constraints are as tight as possible, which could potentially lead to a smaller estimation error. Moreover, for duplicate actions $a _ { t }$ in the sequence, we can keep only the tightest constraint (i.e., the one with the largest lower bound) for each distinct action. Since the number of distinct actions is at most $O ( d ^ { 2 } L )$ in Phased Elimination, the number of constraints is effectively reduced to $O ( d ^ { 2 } L )$ , ensuring computational efficiency.

Compared to Algorithm 3, the main advantage of Algorithm 4 is that it is easy to implement. Clearly, Algorithm 4 does not require hyperparameters or implementation details of the demonstrator algorithm. Moreover, Algorithm 4 adaptively finds the tightest constraints so that the LP is still feasible. This avoids defining exact constants in the linear program (as in Algorithm 3). In Section 7, we further demonstrate that such adaptive constraints lead to better practical performance.

## 6 Unified Inverse Estimator for LinUCB and Phased Elimination

## 6.1 Reward Estimator for LinUCB

In this section, we present reward estimators for LinUCB. The construction follows a similar philosophy to Phased Elimination but adapts to the case when applied to LinUCB.

The key insight is that when LinUCB selects an action $a _ { t }$ at time $t ,$ its UCB value $a _ { t } ^ { \top } \hat { \theta } _ { t - 1 } +$ $\beta _ { t } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } }$ must be at least that of the optimal action. Since the optimal action’s expected reward is $\mu ^ { * }$ , and we have access to $\mu \in [ \mu ^ { * } , \mu ^ { * }   +   \kappa ]$ , we can derive that $a _ { t } ^ { \top } \theta ^ { * }$ must satisfy: $a _ { t } ^ { \top } \theta ^ { * } \; \geq \; \mu \; - \; 2 \beta _ { t } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } \; - \; \kappa .$ This lower bound comes from considering the estimation error of both the selected action and the optimal action, while the upper bound $a _ { t } ^ { \top } \theta ^ { * } \leq \mu$ follows directly from the definition of $\mu ^ { * }$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 5 Reward Estimator for LinUCB
1: Input: sequence of actions executed by the demonstrator $( a _ { 1 } , a _ { 2 } , \ldots , a _ { T } ) , \mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$
2: Solve the LP
$( \hat { \theta } , \hat { C } ) \in \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \theta \in \mathbb { R } ^ { d } , C \geq 0 } C \quad \operatorname { s . t . } \quad \mu - C \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } - \kappa \leq \theta ^ { \top } a _ { t } \leq \mu , \; \forall t \in [ T ] .$
3: return $\hat { \theta } .$
</div>

**Analysis of Algorithm 5.** The following theorem provides a performance guarantee.

**Theorem 6.1.** Let $\hat { \theta }$ be a feasible solution of the LP in Algorithm 5. With probability at least $1 \mathrm { ~ - ~ } \delta _ { \mathsf { U C B } } ,   f _ { } { o r }$ any action a $\begin{aligned} { \iota \: \in \: \mathcal { A } , \; | a ^ { \top } ( \hat { \theta } \: - \: \theta ^ { * } ) | \: \leq \: O \left( \sqrt { d ^ { 2 } \operatorname { l o g } ^ { 2 } T \operatorname { l o g } \delta _ { \mathsf { U C B } } ^ { - 1 } } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \| a \| _ { \hat { V } ^ { - 1 } } , } \\ \end{aligned}$ where $\begin{array} { r } { \hat { V } = \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top } + I . } \end{array}$ (Proof in Appendix G.1.)

Recall that the lower bound in Theorem 4.1 shows that the estimation error is lower bounded by $\| a \| _ { \overline { { V } } ^ { - 1 } }$ , where $\overline { { V } }$ is the expected feature covariance matrix of the demonstrator. Similar to the Phased Elimination case, for LinUCB, we may ask whether the empirical feature covariance matrix $\hat { V }$ will concentrate around its mean $\overline { { V } } ,$ . The next theorem establishes the concentration result for LinUCB.

**Theorem 6.2.** For LinUCB, for any $c > 0 ,$ if δUCB satisfies $\sqrt { d } + \sqrt { 2 \operatorname { l o g } \delta _ { \mathsf { U C B } } ^ { - 1 } + d \operatorname { l o g } ( 1 + \textstyle \frac { T } { d } ) } \geq$ $( 1 + c ) \left( \sqrt { d } + \sqrt { 2 \operatorname { l o g } T + d \operatorname { l o g } ( 1 + \frac { T } { d } ) } \right)$ , then $\overline { { V } } \preceq O ( d ^ { 5 } \log ^ { 5 } T \log \delta _ { \mathsf { U C B } } ^ { - 1 } ) \hat { V }$ holds with probability $1 - \dot { 1 / T } .$ . (Proof in Appendix G.2.)

Remark on Theorem 6.2 and the constraint on $\delta _ { \mathsf { U C B } }$ . Here we also put a constraint on $\delta _ { \mathsf { U C B } }$ for the same reason as the Phased Elimination case. We remark that such constraint was also implicitly used in the multi-armed bandit case in prior work [Guo et al., 2021], and our inverse learner does not require access to $\delta _ { \mathsf { U C B } }$ . We also remark that the proof of Theorem 6.2 is highly non-trivial and is the most technically involved part of the paper. The proof requires structural characterizations of LinUCB by comparing its behavior with Phased Elimination, to prove the final concentration result, which further implies the optimality of our approach (up to polynomial factors in d and log T).

Combining Theorems 6.1 and 6.2, we obtain that the estimation error of Algorithm 5 is bounded by $O \left( \sqrt { d ^ { 7 } \operatorname { l o g } ^ { 7 } T \operatorname { l o g } ^ { 2 } \delta _ { \mathsf { U C B } } ^ { - 1 } } + \sqrt { d ^ { 5 } \operatorname { l o g } ^ { 5 } T \operatorname { l o g } \delta _ { \mathsf { U C B } } ^ { - 1 } T \kappa ^ { 2 } } \right) \| a \| _ { \overline { { V } } ^ { - 1 } }$ . This establishes that the estimation error of our estimator matches the information-theoretic lower bound up to a factor of $O \left( \sqrt { d ^ { 7 } \operatorname { l o g } ^ { 7 } T \operatorname { l o g } ^ { 2 } \delta _ { \mathsf { U C B } } ^ { - 1 } } + \sqrt { d ^ { 5 } \operatorname { l o g } ^ { 5 } T \operatorname { l o g } \delta _ { \mathsf { U C B } } ^ { - 1 } T \kappa ^ { 2 } } \right)$

## 6.2 Unified Reward Estimator

In this section, we present a unified reward estimation framework that simultaneously accommodates both Phased Elimination and LinUCB. This approach addresses the challenge of designing a unified estimator that remains feasible regardless of which algorithm the demonstrator employs.

The key insight is to construct constraints that capture the essential <u>prop</u>erties of both algorithms. For Phased Elimination, the estimation error typically scales as $O ( \sqrt { d ^ { 2 } / t } )$ due to its phased structure and deterministic elimination process. For LinUCB, the error bound involves $O ( \sqrt { d } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } )$ stemming from its confidence-bound based exploration. By taking the maximum of these two quantities, we ensure that the constraints contain the true parameter $\theta ^ { * }$ with high probability, regardless of the demonstrator algorithm used to generate the demonstration.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 6 Unified Reward Estimator for Phased Elimination and LinUCB
1: Input: sequence of actions executed by the demonstrator $( a _ { 1 } , a _ { 2 } , \ldots , a _ { T } ) , \mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$
2: Solve the LP
$( { \hat { \theta } } , { \hat { C } } ) \in$ arg min C s.t. $\mu - C \operatorname* { m a x } \Bigl \{ \sqrt { d } \left\lVert { a _ { t } } \right\rVert _ { V _ { t - 1 } ^ { - 1 } } , \sqrt { d ^ { 2 } / t } \Bigr \} - \kappa \leq \theta ^ { \top } a _ { t } \leq \mu , \; \forall t \in [ T ]$
θ∈Rd, C≥0
3: return $\hat { \theta } .$
</div>

The following theorem establishes the theoretical guarantees for our unified estimator.

![](images/page_8_chart_0.jpg)

(a) d = 8, ord = 1

![](images/page_8_chart_2.jpg)

(b) d = 8, ord = 2

![](images/page_8_chart_4.jpg)

(c) d = 8, ord = 5

![](images/page_8_chart_6.jpg)

(d) d = 16, ord = 1

![](images/page_8_chart_8.jpg)

(e) d = 16, ord = 2

![](images/page_8_chart_10.jpg)

(f) d = 16, ord = 5

![](images/page_8_chart_12.jpg)

(g) MovieLens 25M

![](images/page_8_chart_14.jpg)

(h) Amazon Reviews

Figure 1: Experimental results for Phased Elimination: (a)–(f) simulations with $d   \in   \{ 8 , 1 6 \}$ and different $\ell _ { p }$ action sets; (g)–(h) semi-synthetic datasets.

![](images/page_8_chart_17.jpg)

(a) d = 8, ord = 1

![](images/page_8_chart_19.jpg)

(b) d = 8, ord = 2

![](images/page_8_chart_21.jpg)

(c) d = 8, ord = 5

Figure 2: Comparison between Algorithm 6 and the forward LinUCB estimator under LinUCB demonstrations.

**Theorem 6.3.** For any demonstration generated by either Phased Elimination or LinUCB, any feasible solution ˆ<sub>θ</sub> of Algorithm 6, and any a ∈ A,

$$
| a ^ { \top } ( \hat { \theta } - \theta ^ { * } ) | \leq \left\{ \begin{aligned} { O \bigg ( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } ( L \delta _ { \mathsf { P E } } ^ { - 1 } ) } + \sqrt { T \kappa ^ { 2 } } \bigg ) \left\| a \right\| _ { \hat { V } ^ { - 1 } } , } & { { } \quad { \mathit { f o r \: P h a s e d \: E l i m i n a t i o n } } , } \\ { O \bigg ( \sqrt { d ^ { 2 } \operatorname { l o g } ^ { 2 } T \operatorname { l o g } \delta _ { \mathsf { U C B } } ^ { - 1 } } + \sqrt { T \kappa ^ { 2 } } \bigg ) \left\| a \right\| _ { \hat { V } ^ { - 1 } } , } & { { } \quad { \mathit { f o r \: L i n U C B } } , } \\ \end{aligned} \right.
$$

where $\begin{array} { r } { \hat { V } = \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top } + I . } \end{array}$ (Proof in Appendix G.3).

The unified estimator offers several advantages. First, it provides a single framework that works seamlessly with both Phased Elimination and LinUCB, eliminating the need for algorithm-specific estimators. Second, the estimation error gracefully adapts to the characteristics of the underlying demonstrator algorithm—achieving the O $\biggl ( \sqrt { d ^ { 2 } \operatorname { l o g } ^ { 2 } T \operatorname { l o g } \delta _ { \mathsf { U C B } } ^ { - 1 } } + \sqrt { T \kappa ^ { 2 } } \biggr ) { \cdot } \| a \| _ { \hat { V } ^ { - 1 } }$ bound for Lin-UCB and the $O \left( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } \left( L \delta _ { \mathsf { P E } } ^ { - 1 } \right) } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \| a \| _ { \hat { V } } .$ −1 bound for Phased Elimination. Our approach demonstrates a carefully designed estimator can effectively learn from demonstrations without prior knowledge of the specific algorithm employed by the demonstrator.

## 7 Experiments

The objective of our experiments is to evaluate the performance of our inverse learning algorithms. Since the baseline estimator of Guha et al. [2024] is designed for phased elimination, we first compare our phased-elimination estimators with this baseline. We further evaluate our unified estimator on LinUCB demonstrations to validate its applicability beyond phased elimination. Our evaluation consists of three parts: simulation experiments with phased-elimination demonstrations, simulation experiments with LinUCB demonstrations, and semi-synthetic experiments. For phased elimination experiments, we set the maximum phase L = 8. More details are provided in Appendix I.

![](images/page_9_chart_0.jpg)

(a) $d = 1 6 , \mathrm { o r d } = 1$

![](images/page_9_chart_2.jpg)

(b) d = 16, ord = 2

Figure 3: Comparison of four estimators under Phased Elimination demonstrations.

**Algorithm Implementation Details.** In our experiments, Algorithm 3 is implemented using a modified version; its pseudocode and a preliminary comparison with the standard version are provided in Appendix I. Algorithm 4 is implemented strictly according to the pseudocode in the main text. For LinUCB demonstrations, we use the unified estimator in Algorithm 6. The baseline is implemented using the publicly available code released by Guha et al. [2024] without modifications. All algorithms are evaluated under identical experimental conditions.

**Simulation Experiments for Phased Elimination.** In the simulated environments, we construct action sets by sampling 4000 vectors from the surface of the unit $\ell _ { 1 } , \ell _ { 2 } ,$ , and $\ell _ { 5 }$ balls. We run 100 trials of bandit instances with dimensions $d \in \{ 8 , 1 6 \}$ . For each trial, we execute three algorithms: the baseline of Guha et al. [2024], our Algorithm 3 (modified version), and our Algorithm 4. The relative error of the estimated ˆ<sub>θ</sub> is computed as $\| \hat { \theta } - \theta ^ { \star } \| _ { 2 } / \| \theta ^ { \star } \| _ { 2 }$ at the final round of the last phase. Figure 1 a–f shows log-log plots of relative error versus the total number of rounds T. Across these synthetic settings, our estimators consistently achieve smaller relative error than the baseline.

**Unified Estimator on Phased Elimination.** We compare Guha et al. and Algorithms 3 (modified), 4, and 6 on shared demonstrations across 100 instances per $\ell _ { 1 } / \ell _ { 2 }$ setting with $d   =   1 6$ . Figure 3 plots mean relative parameter error across phases 1–8 against mean per-phase sample count (Time), with shaded two-sided 95% confidence intervals clipped at the axis limits. Algorithms 4 and 6 have comparable mean errors across the tested phases, indicating little additional empirical cost for the unified estimator in these settings.

**Simulation Experiments for LinUCB.** To validate the unified estimator, we additionally generate demonstrations using LinUCB. We use the same synthetic construction as above with $( d , { \mathrm { o r d } } )   \in$ $\{ ( 8 , 1 ) , ( 8 , 2 ) , ( 8 , 5 ) \}$ . Since the estimator of Guha et al. [2024] is specific to phased elimination, it is not applicable here. We compare two estimates of the reward parameter: the inverse estimate $\hat { \theta } _ { \mathrm { i n v } }$ returned by Algorithm 6, which only uses the action sequence, and the forward estimate $\hat { \theta } _ { \mathrm { f w d } }$ maintained by LinUCB, i.e., the least-squares estimate $\hat { \theta } _ { t - 1 }$ in Line 3 of Algorithm 2. We report the relative errors $\| \hat { \theta } _ { \mathrm { i n v } } - \theta ^ { \star } \| _ { 2 } / \| \theta ^ { \star } \| _ { 2 }$ and $\| \hat { \theta } _ { \mathrm { f w d } } - \theta ^ { \star } \| _ { 2 } / \| \theta ^ { \star } \| _ { 2 }$ . The results are shown in Figure 2. Algorithm 6 follows the same decreasing trend as the forward estimator and remains comparable.

**Semi-Synthetic Experiments.** To assess performance in more realistic scenarios, we use the Movie-Lens 25M dataset Lam and Herlocker [2006], Harper and Konstan [2015] and the Amazon Reviews digital music subset Hou et al. [2024]. MovieLens 25M contains 25 million ratings from 162,000 users on 62,000 movies, and the Amazon subset contains reviews and ratings for digital music products. We randomly sampled $u = 6 { , } 0 0 0$ users and $m = 4 { , } 0 0 0$ items from each dataset, along with their associated ratings; see Appendix I for details. As shown in Figure $1 \mathtt { g } \mathtt { - } \mathtt { h } ,$ our estimators also outperform the baseline on both semi-synthetic datasets.

## 8 Conclusion

We present a unified framework for inverse linear bandits that accurately estimates reward functions from single demonstrations, addressing key limitations of prior estimators. Future work includes extending our approach to other linear bandit algorithms like Thompson sampling and nonlinear settings, as well as tightening the d and log T factors.

## Acknowledgments and Disclosure of Funding

The authors report no research funding for this work and no competing interests or relevant financial relationships.

## References

Yasin Abbasi-Yadkori, Dávid Pál, and Csaba Szepesvári. Improved algorithms for linear stochastic bandits. Advances in neural information processing systems, 24, 2011.

Pieter Abbeel and Andrew Y Ng. Apprenticeship learning via inverse reinforcement learning. In Proceedings of the twenty-first international conference on Machine learning, page 1, 2004.

Pieter Abbeel, Adam Coates, and Andrew Y Ng. Autonomous helicopter aerobatics through apprenticeship learning. The International Journal of Robotics Research, 29(13):1608–1639, 2010.

Naoki Abe and Philip M Long. Associative reinforcement learning using linear probabilistic concepts. In ICML, pages 3–11, 1999.

Shipra Agrawal and Navin Goyal. Thompson sampling for contextual bandits with linear payoffs. In International conference on machine learning, pages 127–135. PMLR, 2013.

Dario Amodei, Chris Olah, Jacob Steinhardt, Paul Christiano, John Schulman, and Dan Mané. Concrete problems in ai safety. arXiv preprint arXiv:1606.06565, 2016.

Christopher Madden Anderson. Behavioral models of strategies in multi-armed bandit problems. California Institute of Technology, 2001.

Peter Auer. Using confidence bounds for exploitation-exploration trade-offs. Journal of machine learning research, 3(Nov):397–422, 2002.

Joshua Batson, Daniel A. Spielman, and Nikhil Srivastava. Twice-ramanujan sparsifiers. SIAM Journal on Computing, 41(6):1704–1721, 2012. doi: 10.1137/090771806.

Daniel Brown, Wonjoon Goo, Prabhat Nagarajan, and Scott Niekum. Extrapolating beyond suboptimal demonstrations via inverse reinforcement learning from observations. In International conference on machine learning, pages 783–792. PMLR, 2019.

Haoyang Cao, Samuel Cohen, and Lukasz Szpruch. Identifiability in inverse reinforcement learning. Advances in Neural Information Processing Systems, 34:12362–12373, 2021.

Wei Chu, Lihong Li, Lev Reyzin, and Robert Schapire. Contextual bandits with linear payoff functions. In Proceedings of the fourteenth international conference on artificial intelligence and statistics, pages 208–214. JMLR Workshop and Conference Proceedings, 2011.

Varsha Dani, Thomas P Hayes, and Sham M Kakade. Stochastic linear optimization under bandit feedback. In 21st Annual Conference on Learning Theory, pages 355–366, 2008.

Eyal Even-Dar, Shie Mannor, Yishay Mansour, and Sridhar Mahadevan. Action elimination and stopping conditions for the multi-armed bandit and reinforcement learning problems. Journal of machine learning research, 7(6), 2006.

Yang Gao, Huazhe Xu, Ji Lin, Fisher Yu, Sergey Levine, and Trevor Darrell. Reinforcement learning from imperfect demonstrations. arXiv preprint arXiv:1802.05313, 2018.

Etash Kumar Guha, Jim Thannikary James, Krishna Acharya, Vidya Muthukumar, and Ashwin Pananjady. One shot inverse reinforcement learning for stochastic linear bandits. In The 40th Conference on Uncertainty in Artificial Intelligence, 2024.

Wenshuo Guo, Kumar Krishna Agrawal, Aditya Grover, Vidya Muthukumar, and Ashwin Pananjady. Learning from an exploring demonstrator: Optimal reward estimation for bandits. arXiv preprint arXiv:2106.14866, 2021.

F. Maxwell Harper and Joseph A. Konstan. The movielens datasets: History and context. ACM Transactions on Interactive Intelligent Systems, 5(4), dec 2015. ISSN 2160-6455. doi: 10.1145/ 2827872. URL [https://doi.org/10.1145/2827872](https://doi.org/10.1145/2827872).

Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen, and Julian McAuley. Bridging language and items for retrieval and recommendation. arXiv preprint, 2024. URL [https://arxiv.org/abs/2403.03952](https://arxiv.org/abs/2403.03952). arXiv:2403.03952.

Alexis Jacq, Matthieu Geist, Ana Paiva, and Olivier Pietquin. Learning from a learner. In International Conference on Machine Learning, pages 2990–2999. PMLR, 2019.

Emilie Kaufmann, Olivier Cappé, and Aurélien Garivier. On the complexity of best arm identification in multi-armed bandit models, 2016. URL [https://arxiv.org/abs/1407.4443](https://arxiv.org/abs/1407.4443).

Shyong Lam and Jon Herlocker. Movielens data sets. Technical report, Department of Computer Science and Engineering at the University of Minnesota, 2006.

Tor Lattimore and Csaba Szepesvári. Bandit algorithms. Cambridge University Press, 2020.

Lihong Li, Wei Chu, John Langford, and Robert E Schapire. A contextual-bandit approach to personalized news article recommendation. In Proceedings of the 19th International Conference on World Wide Web, pages 661–670, 2010.

David Lindner, Andreas Krause, and Giorgia Ramponi. Active exploration for inverse reinforcement learning. Advances in Neural Information Processing Systems, 35:5843–5853, 2022.

Alberto Maria Metelli, Filippo Lazzati, and Marcello Restelli. Towards theoretical understanding of inverse reinforcement learning. In International Conference on Machine Learning, pages 24555–24591. PMLR, 2023.

Andrew Y Ng and Stuart J Russell. Algorithms for inverse reinforcement learning. In Proceedings of the Seventeenth International Conference on Machine Learning, pages 663–670, 2000.

Riccardo Poiani, Gabriele Curti, Alberto Maria Metelli, and Marcello Restelli. Inverse reinforcement learning with sub-optimal experts. arXiv preprint arXiv:2401.03857, 2024.

Stuart Russell. Learning agents for uncertain environments. In Proceedings of the eleventh annual conference on Computational learning theory, pages 101–103, 1998.

Michal Valko, Rémi Munos, Branislav Kveton, and Tomáš Kocák. Spectral bandits for smooth graph functions. In International conference on machine learning, pages 46–54. PMLR, 2014.

Brian D Ziebart, Andrew Maas, J Andrew Bagnell, and Anind K Dey. Maximum entropy inverse reinforcement learning. In Proceedings of the 23rd national conference on Artificial intelligence-Volume 3, pages 1433–1438, 2008.

## A Forward Demonstrator Algorithms

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Phased Elimination
Require: $\delta _ { \mathsf { P E } } , T$
1: $\overline { { \ell } } \leftarrow 1 , \mathcal { A } _ { 1 } \leftarrow \mathcal { A } , t _ { 1 } \leftarrow 1$
2: while number of rounds $\leq T$ do
3: $\varepsilon _ { \ell } \gets 2 ^ { - \ell }$
4: $\pi _ { \ell } \leftarrow \mathbf { G } \text {-} \mathbf { O }$ ptimalDesign $( \mathcal { A } _ { \ell } )$
5: for each $a \in \mathcal { A } _ { \ell }$ do
6: $\begin{array} { r } { n _ { \ell } ( a ) \leftarrow \frac { \stackrel { \frown } { 8 d \pi _ { \ell } ( a ) } } { \varepsilon _ { \ell } ^ { 2 } } \left( d \log 6 + \log \left( \frac { \ell ( \ell + 1 ) } { \delta _ { \mathsf { P E } } } \right) \right) } \end{array}$
7: end for
8: Play each $a \in \mathcal { A } _ { \ell }$ exactly $n _ { \ell } ( a )$ times and observe rewards.
9: $V _ { \ell } \leftarrow I _ { d } + \textstyle \sum _ { a \in \mathcal { A } _ { \ell } } n _ { \ell } ( a ) a a ^ { \top }$
10: $\textstyle \hat { \theta } _ { \ell } \leftarrow V _ { \ell } ^ { - 1 } \sum _ { t = t _ { \ell } } ^ { t _ { \ell } + \hat { n _ { \ell } } } a _ { t } x _ { t }$
11: $\mathcal { A } _ { \ell + 1 } \leftarrow \left\{ a \in \mathcal { A } _ { \ell } : \operatorname { m a x } _ { b \in \mathcal { A } _ { \ell } } \langle \hat { \theta } _ { \ell } , b - a \rangle \leq 2 \varepsilon _ { \ell } \right\}$
12: $\ell \leftarrow \ell + 1 \dot { , } t _ { \ell + 1 } \leftarrow t _ { \ell } + n _ { \ell }$
13: end while
</div>

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 LinUCB
Require: $\delta _ { \mathsf { U C B } } , T$
1: $\bar { } V _ { 0 } \leftarrow I _ { d } , b _ { 0 } \leftarrow \mathbf { 0 } _ { d }$
2: for $\lfloor t = 1 \; \mathrm { t o } \; T$ do
3: $\hat { \theta } _ { t - 1 } \leftarrow V _ { t - 1 } ^ { - 1 } b _ { t - 1 }$
4: $\textstyle \sqrt { \beta _ { t } } \leftarrow \sqrt { d } + \sqrt { 2 \operatorname { l o g } \delta _ { \mathsf { U C B } } ^ { - 1 } + d \operatorname { l o g } \left( \frac { d + t } { d } \right) }$
5: $a _ { t } \leftarrow \operatorname { a r g } \operatorname { m a x } _ { a \in \mathcal { A } } \left[ a ^ { \top } \hat { \theta } _ { t - 1 } + \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } \right]$
6: Play $a _ { t }$ and observe $x _ { t } .$
7: $V _ { t } \dot { \leftarrow } V _ { t - 1 } + a _ { t } a _ { t } ^ { \top } , b _ { t } \leftarrow b _ { t - 1 } + x _ { t } a _ { t }$
8: end for
</div>

## B Preliminary lemmas and definitions

**Definition B.1** (G-optimal design). A G-optimal design for an action set A is a function $\pi \quad :$ $\mathcal { A } \to [ 0 , 1 ]$ that minimises $g ( \pi ) = \operatorname { m a x } _ { a \in \mathcal { A } } \| a \| _ { V ( \pi ) } ^ { 2 }$ −1 subject to $\textstyle \sum _ { a \in { \mathcal { A } } } \pi ( a ) = 1$ , where $\textstyle V ( \pi ) = \sum _ { a \in \mathcal { A } } \pi ( a ) a a ^ { \top }$

**Lemma B.2.** For sets $A \subseteq B \subseteq \mathbb { R } ^ { d }$ , let $\pi _ { A }$ be any distribution over A, and let $\pi _ { B }$ be G-optimal designs over B. Then:

$$
V _ { A } ( \pi _ { A } ) \preceq d \cdot V _ { B } ( \pi _ { B } )
$$

Proof of Lemma B.2. By definition of G-optimal design:

$$
\operatorname* { m a x } _ { b \in B } b ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 } b \leq d .
$$

Since $A \subseteq B ,$ for all $a \in A ;$

$$
a ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 } a \leq d
$$

Define the matrix:

$$
M = V _ { B } ( \pi _ { B } ) ^ { - 1 / 2 } V _ { A } ( \pi _ { A } ) V _ { B } ( \pi _ { B } ) ^ { - 1 / 2 }
$$

Compute its trace:

$$
\begin{aligned} { \operatorname { t r a c e } ( M ) } & { { } = \operatorname { t r a c e } \left( V _ { A } ( \pi _ { A } ) V _ { B } ( \pi _ { B } ) ^ { - 1 } \right) } \\ { } & { { } = \operatorname { t r a c e } \left( \sum _ { a \in A } \pi _ { A } ( a ) a a ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 } \right) } \\ { } & { { } = \sum _ { a \in A } \pi _ { A } ( a ) { \operatorname { t r a c e } \left( a a ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 } \right) } } \\ \end{aligned}
$$

Since trace $\begin{array} { r } { \iota ( a a ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 } ) = a ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 } c } \end{array}$ <sub>a</sub>:

$$
\operatorname { t r a c e } ( M ) = \sum _ { a \in A } \pi _ { A } ( a ) a ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 } a \leq \sum _ { a \in A } \pi _ { A } ( a ) \cdot d = d .
$$

The maximum eigenvalue satisfies:

$$
\lambda _ { \operatorname* { m a x } } ( M ) \leq \sum \lambda _ { i } ( M ) = \operatorname { t r a c e } ( M ) \leq d .
$$

Thus $M \preceq d \cdot I ,$ , meaning:

$$
z ^ { \top } M z \leq d \cdot z ^ { \top } z , \quad \forall z \in \mathbb { R } ^ { d }
$$

Substituting M:

$$
\begin{aligned} { z ^ { \top } V _ { B } ( \pi _ { B } ) ^ { - 1 / 2 } V _ { A } ( \pi _ { A } ) V _ { B } ( \pi _ { B } ) ^ { - 1 / 2 } z \leq d \cdot z ^ { \top } z , \quad \forall z } \\ \end{aligned}
$$

Make the substitution $y = V _ { B } ( \pi _ { B } ) ^ { - 1 / 2 } z \: ( \operatorname { s o } z = V _ { B } ( \pi _ { B } ) ^ { 1 / 2 } y ) ;$

$$
\begin{aligned} { y ^ { \top } V _ { A } ( \pi _ { A } ) \thinspace y } & { { } \leq d \cdot \big ( V _ { B } ( \pi _ { B } ) ^ { 1 / 2 } y \big ) ^ { \top } \big ( V _ { B } ( \pi _ { B } ) ^ { 1 / 2 } y \big ) } \\ { } & { { } = d \cdot y ^ { \top } V _ { B } ( \pi _ { B } ) \thinspace y , \qquad \forall \thinspace y \in \mathbb { R } ^ { d } . } \\ \end{aligned}
$$

Therefore:

$$
V _ { A } ( \pi _ { A } ) \preceq d \cdot V _ { B } ( \pi _ { B } )
$$

**Approximate G-optimal design** For our analysis in LinUCB part, we only require the existence of a finite-support ε-approximation of the G-optimal design. Formally, for any action set $\mathcal { A } \subseteq \mathbb { R } ^ { d }$ and any $\varepsilon \in ( 0 , 1 )$ , there exists a weighted subset $\widetilde { \mathcal { S } } \subseteq \mathcal { A }$ with weights $\left\{ \tilde { w } _ { a } \right\} _ { a \in \widetilde { \mathcal { S } } }$ such that

$$
( 1 - \varepsilon ) V ( \pi ^ { * } ) \preceq \sum _ { a \in \widetilde { \mathcal { S } } } \tilde { w } _ { a } \mathop { }  { a } { a } ^ { \top } \preceq ( 1 + \varepsilon ) V ( \pi ^ { * } ) ,
$$

where $V ( \pi ^ { * } )$ denotes the moment matrix of the exact G-optimal design. Moreover, such an $\varepsilon -$ approximate G-optimal design can be chosen with support size

$$
| \widetilde { \mathcal { S } } | = \mathcal { O } \bigg ( \frac { d } { \varepsilon ^ { 2 } } \bigg )   ,
$$

as guaranteed by the spectral sparsification result of Batson et al. [2012]. No explicit construction is required for our algorithm; we only use the fact that such a design exists.

**Lemma B.3.** The following bounds hold for the Phased-elimination algorithm:

$I . \quad t \leq C   d ^ { 2 } \log ( l _ { t } / \delta ) \cdot 4 ^ { l _ { t } }   f o r   a l l   l _ { t } \in [ 2 , L ]$

2. $t \geq c   d \log ( l _ { t } / \delta ) \cdot 4 ^ { l _ { t } }$ for all $l _ { t } \in [ 2 , L ]$

3. For all $\ell \in [ 2 , L ] , f _ { \ell }$ or all $a \in { \mathcal { A } } _ { \ell } ,$ we have $a ^ { T } \hat { \theta } _ { \ell - 1 } \in [ a ^ { T } \theta ^ { * } - \epsilon _ { \ell - 1 } , a ^ { T } \theta ^ { * } + \epsilon _ { \ell - 1 } ]$ Lattimore and Szepesvári [2020]

where c and C are absolute constants.

Proof. We prove the two bounds separately. Let $n _ { \ell }$ denote the total number of rounds in phase ℓ of the algorithm, i.e., $\textstyle n _ { \ell } = \sum _ { a \in \mathcal { A } _ { \ell } } \bar { n _ { \ell } ( a ) }$ . Note that phase indices start from 1, but for $l _ { t } \in \bar { [ } 2 , L ]$ , we consider phases $\ell \geq 2$

**Proof of (1): Upper bound.** From the algorithm, the total number of rounds in phase ℓ is:

$$
n _ { \ell } = \sum _ { a \in \mathcal { A } _ { \ell } } n _ { \ell } ( a ) = \frac { 8 d } { \epsilon _ { \ell } ^ { 2 } } \left( d \operatorname { l o g } 6 + \operatorname { l o g } \left( \frac { \ell ( \ell + 1 ) } { \delta } \right) \right) ,
$$

where $\epsilon _ { \ell } = 2 ^ { - \ell }$ , so $\epsilon _ { \ell } ^ { 2 } = 4 ^ { - \ell }$ , and thus:

$$
n _ { \ell } = 8 d \cdot 4 ^ { \ell } \left( d \operatorname { l o g } 6 + \operatorname { l o g } \left( \frac { \ell ( \ell + 1 ) } { \delta } \right) \right) .
$$

The cumulative time up to phase ℓ is $\begin{array} { r } { T _ { \ell } = \sum _ { k = 1 } ^ { \ell } n _ { k } } \end{array}$ . For $\ell \geq 2 ,$ , we have:

$$
T _ { \ell } = n _ { 1 } + \sum _ { k = 2 } ^ { \ell } n _ { k } .
$$

Note that $n _ { 1 }$ is a constant. For $k \geq 2 ,$ we bound $n _ { k } \colon$

$$
n _ { k } \leq 8 d \cdot 4 ^ { k } \left( d \operatorname { l o g } 6 + \operatorname { l o g } \left( \frac { k ^ { 2 } } { \delta } \right) \right) = 8 d \cdot 4 ^ { k } \left( d \operatorname { l o g } 6 + 2 \operatorname { l o g } k + \operatorname { l o g } ( 1 / \delta ) \right) .
$$

Using geometric series properties:

$$
\sum _ { k = 2 } ^ { \ell } 4 ^ { k } \leq \frac { 4 } { 3 } 4 ^ { \ell } , \quad \sum _ { k = 2 } ^ { \ell } 4 ^ { k } \operatorname { l o g } k \leq \frac { 4 } { 3 } 4 ^ { \ell } \operatorname { l o g } \ell .
$$

Thus:

$$
\sum _ { k = 2 } ^ { \ell } n _ { k } \leq 8 d \left( d \operatorname { l o g } 6 + \operatorname { l o g } ( 1 / \delta ) \right) \cdot \frac { 4 } { 3 } 4 ^ { \ell } + 1 6 d \cdot \frac { 4 } { 3 } 4 ^ { \ell } \operatorname { l o g } \ell .
$$

Combining:

$$
T _ { \ell } \leq n _ { 1 } + \frac { 3 2 } { 3 } d \left( d \operatorname { l o g } 6 + \operatorname { l o g } ( 1 / \delta ) \right) 4 ^ { \ell } + \frac { 6 4 } { 3 } d 4 ^ { \ell } \operatorname { l o g } \ell .
$$

For $d \geq 1$ and $\delta \leq 1$ , we have d log $6 + \log ( 1 / \delta )   \leq   d ^ { 2 } \log ( 6 / \delta )$ and d log $\ell \leq d ^ { 2 }$ log ℓ, so there exists an absolute constant $C _ { 1 }$ such that:

$$
T _ { \ell } \leq C _ { 1 } d ^ { 2 } \operatorname { l o g } ( \ell / \delta ) 4 ^ { \ell } .
$$

Let $l _ { t }$ be the phase at time t, so $t \leq T _ { l _ { t } }$ . Therefore:

$$
\begin{aligned} { t \leq T _ { l _ { t } } \leq C _ { 1 } d ^ { 2 } \operatorname { l o g } ( l _ { t } / \delta ) 4 ^ { l _ { t } } , } \\ \end{aligned}
$$

which proves (1) with $C = C _ { 1 }$

**Proof of (2): Lower bound.** For phase $\ell \geq 2 ,$ we have:

$$
n _ { \ell } \geq 8 d ^ { 2 } \cdot 4 ^ { \ell } .
$$

Taking $c = 8$ immediately we hve:

$$
t \geq c d ^ { 2 } \cdot 4 ^ { \ell _ { t } } ,
$$

which proves (2).

**Lemma B.4.** Lattimore and Szepesvári [2020]The following bounds hold for the LinUCB algorithm:

1. The regret bound: $\hat { R } _ { T } \leq C _ { R } d \sqrt { T } \log T$

2. The confidence parameter: $\sqrt { \beta _ { t } } = \sqrt { d } + \sqrt { 2 \operatorname { l o g } ( 1 / \delta ) + d \operatorname { l o g } \left( \frac { d + t } { d } \right) } .$

3. The sum of squared norms: $\textstyle \sum _ { t = 1 } ^ { T } \| A _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ^ { 2 } \leq 2 d \operatorname { l o g } T .$

## C Proof of Remark on the Necessity of Knowing $\mu ^ { * }$

Consider the scenario where all actions $a   \in   \mathcal { A }$ have their last dimension equal to 1, i.e., $a =$ $[ a _ { 1 } , a _ { 2 } , \ldots , a _ { d - 1 } , 1 ] ^ { \top }$ . Let $\theta^{*} = [\theta_{1}^{*}, \theta_{2}^{*}, \ldots, \theta_{d-1}^{*}, \theta_{d}^{*}]^{\top}$ be the true parameter.

We aim to prove that for any two parameters $\theta ^ { * }$ and $\theta ^ { \prime * }$ such that $\theta _ { i } ^ { * } = \theta _ { i } ^ { \prime * }$ for $i = 1 , \ldots , d - 1$ but $\theta _ { d } ^ { * } \neq \theta _ { d } ^ { \prime * }$ , the distribution of action sequences $a _ { 1 } , \ldots , a _ { T }$ generated by either the Phased Elimination algorithm (Algorithm 1) or the LinUCB algorithm (Algorithm 2) is identical. This implies that the algorithms’ behavior is insensitive to the last dimension of $\theta ^ { * }$ , making it impossible to recover $\mu ^ { * }$ from the action sequence alone.

## C.1 Proof for LinUCB Algorithm

We prove by induction on t that the distribution of $a _ { 1 } , \ldots , a _ { t }$ is independent of $\theta _ { d } ^ { * }$

## C.1.1 Base Case (t = 1)

$\operatorname { A t } t = 1$ , the algorithm initializes $V _ { 0 } = I _ { d }$ and $b _ { 0 } = \mathbf { 0 } _ { d } ,$ so $\hat { \theta } _ { 0 } = V _ { 0 } ^ { - 1 } b _ { 0 } = \mathbf { 0 }$ . The UCB score for an action a is:

$$
a ^ { \top } \hat { \theta } _ { 0 } + \sqrt { \beta _ { 1 } } \| a \| _ { V _ { 0 } ^ { - 1 } } = \sqrt { \beta _ { 1 } } \| a \| _ { 2 } .
$$

Since $a _ { d }   =   1$ for all $a \in { \mathcal { A } } ,$ we have $\| a \| _ { 2 }   =   \sqrt { \| a _ { 1 : d - 1 } \| ^ { 2 } + 1 }$ , which depends only on the first $d - 1$ dimensions of $a .$ Thus, the action selection $a _ { 1 } = \operatorname { a r g } \operatorname { m a x } _ { a \in \mathcal { A } } \sqrt { \beta _ { 1 } } \| a \| _ { 2 }$ is independent of $\theta _ { d } ^ { * } .$ Therefore, the distribution of $a _ { 1 }$ is independent of $\theta _ { d } ^ { * }$

## C.1.2 Inductive Step

Assume that for steps 1 to $t - 1$ , the distribution of $a _ { 1 } , \ldots , a _ { t - 1 }$ is independent of $\theta _ { d } ^ { * }$ . Consider step t. The history $H _ { t } = ( a _ { 1 } , r _ { 1 } , \ldots , a _ { t - 1 } , r _ { t - 1 } )$ is available. The algorithm computes:

$$
V _ { t - 1 } = I _ { d } + \sum _ { s = 1 } ^ { t - 1 } a _ { s } a _ { s } ^ { \top } ,
$$

$$
b _ { t - 1 } = \sum _ { s = 1 } ^ { t - 1 } r _ { s } a _ { s } ,
$$

$$
\hat { \theta } _ { t - 1 } = V _ { t - 1 } ^ { - 1 } b _ { t - 1 } .
$$

The action $a _ { t }$ is chosen as:

$$
a _ { t } = \operatorname { a r g } \operatorname* { m a x } _ { a \in \mathcal { A } } \left[ a ^ { \top } \hat { \theta } _ { t - 1 } + \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } \right] .
$$

By the inductive hypothesis, the distribution of $a _ { 1 } , \ldots , a _ { t - 1 }$ is independent of $\theta _ { d } ^ { * }$ , so the distribution of $V _ { t - 1 }$ is also independent of $\theta _ { d } ^ { * }$ . The reward $r _ { s } = \langle \theta ^ { * } , a _ { s } \rangle + \eta _ { s } = \langle \theta _ { 1 : d - 1 } ^ { * } , a _ { s } ^ { ( 1 ) } \rangle + \theta _ { d } ^ { * } + \eta _ { s }$ , where $a _ { s } ^ { ( 1 ) }$ denotes the first $d - 1$ dimensions of $a _ { s }$ . If $\theta _ { d } ^ { * }$ is changed to $\theta _ { d } ^ { * } + c ,$ all rewards $r _ { s }$ are shifted by $c .$ In linear regression, shifting the response variable by a constant affects only the intercept estimate (here, $\hat { \theta } _ { t - 1 , d } )$ but not the slope estimates $( \hat { \theta } _ { t - 1 , 1 : d - 1 } )$ . Thus, the distribution of $\hat { \theta } _ { t - 1 , 1 : d - 1 }$ is independent of $\theta _ { d } ^ { * }$

Now, the UCB score for action a is:

$$
\begin{aligned} { a ^ { \top } \hat { \theta } _ { t - 1 } + \sqrt { \beta _ { t } } \left\| a \right\| _ { V _ { t - 1 } ^ { - 1 } } } & { { } = \big \langle \hat { \theta } _ { t - 1 , 1 : d - 1 } , \thinspace a ^ { ( 1 ) } \big \rangle + \hat { \theta } _ { t - 1 , d } } \\ { } & { { } \quad + \sqrt { \beta _ { t } } \left\| a \right\| _ { V _ { t - 1 } ^ { - 1 } } . } \\ \end{aligned}
$$

Since $\hat { \theta } _ { t - 1 , d }$ is constant for all $a ,$ it does not affect the arg max. The term $\| a \| _ { V _ { t - 1 } ^ { - 1 } }$ depends on $V _ { t - 1 }$ , whose distribution is independent of $\theta _ { d } ^ { * }$ . Therefore, the action selection $a _ { t }$ depends only on $\langle \hat { \theta } _ { t - 1 , 1 : d - 1 } , a ^ { ( 1 ) } \rangle$ and $\| a \| _ { V _ { t - 1 } ^ { - 1 } }$ , both of which are independent of $\theta _ { d } ^ { * }$ . Hence, the conditional distribution of $a _ { t }$ given $H _ { t }$ is independent of $\theta _ { d } ^ { * }$

By induction, the entire action sequence $a _ { 1 } , \ldots , a _ { T }$ has a distribution independent of $\theta _ { d } ^ { * }$

## C.2 Proof for Phased Elimination Algorithm

The Phased Elimination algorithm operates in phases. We show that the action sequence distribution is independent of $\theta _ { d } ^ { * }$ by considering the phase-by-phase updates.

Let ℓ denote the phase index. The key step is the elimination condition:

$$
\mathcal { A } _ { \ell + 1 } = \left\{ a \in \mathcal { A } _ { \ell } : \operatorname* { m a x } _ { b \in \mathcal { A } _ { \ell } } \langle \hat { \theta } _ { \ell } , b - a \rangle \leq 2 \varepsilon _ { \ell } \right\} .
$$

For any actions $a , b \in \mathcal { A } _ { \ell }$ , we have:

$$
\langle \hat { \theta } _ { \ell } , b - a \rangle = \langle \hat { \theta } _ { \ell , 1 : d - 1 } , b ^ { ( 1 ) } - a ^ { ( 1 ) } \rangle ,
$$

because $b _ { d } - a _ { d } = 0$ . Thus, the elimination decision depends only on $\hat { \theta } _ { \ell , 1 : d - 1 }$

The estimate $\hat { \theta } _ { \ell }$ is computed via linear regression on the rewards collected in phase ℓ. The rewards $r _ { s }   =   \langle \theta ^ { * } , a _ { s } \rangle   +   \eta _ { s }   =   \langle \theta _ { 1 : d - 1 } ^ { * } , a _ { s } ^ { ( 1 ) } \rangle   +   \theta _ { d } ^ { * }   +   \eta _ { s }$ . A change in $\theta _ { d } ^ { * }$ shifts all rewards by a constant, which affects only the intercept estimate $\hat { \theta } _ { \ell , d }$ but not the slope estimates $\hat { \theta } _ { \ell , 1 : d - 1 }$ . Therefore, the distribution of $\hat { \theta } _ { \ell , 1 : d - 1 }$ is independent of $\theta _ { d } ^ { * }$

The G-optimal design $\pi _ { \ell }$ and the sample counts $n _ { \ell } ( a )$ depend only on the action set ${ \mathcal { A } } _ { \ell } ,$ , which is updated based on the elimination condition. Since the elimination condition is independent of $\theta _ { d } ^ { * }$ the action set $\mathcal { A } _ { \ell }$ and thus the sampling distribution are also independent of $\theta _ { d } ^ { * }$

By induction over phases, the entire action sequence distribution is independent of $\theta _ { d } ^ { * }$

## D On the Necessity of the $\sqrt { T } \kappa \| a \| _ { \hat { V } ^ { - 1 } }$ Term

In this section, we give a simple example showing that the dependence on $\sqrt { T } \kappa \| a \| _ { \hat { V } ^ { - 1 } }$ is unavoidable. The key point is that, when the optimal reward value is only known up to accuracy $\kappa ,$ the inverse learner cannot distinguish reward parameters that differ by order κ even if the action sequence is fully observed.

**Proposition D.1.** For any $T \geq 1$ and any $\kappa \in ( 0 , 1 ]$ , there exists a one-dimensional linear bandit instance with a single action such that any inverse estimator incurs error

$$
\Omega \Big ( \sqrt { T } \kappa \| a \| _ { \hat { V } ^ { - 1 } } \Big )
$$

on at least one of two indistinguishable instances.

Proof. Consider the one-dimensional action set $\mathcal { A } = \{ 1 \}$ and let $a = 1$ . Since there is only one action, any demonstrator, including Phased Elimination and LinUCB, generates the same action sequence

$$
a _ { 1 } = a _ { 2 } = \cdots = a _ { T } = 1
$$

regardless of the reward parameter.

Now consider two instances with reward parameters

$$
\theta ^ { ( 1 ) } = 0 , \qquad \theta ^ { ( 2 ) } = \kappa .
$$

Their optimal reward values are

$$
\mu _ { 1 } ^ { * } = 0 , \qquad \mu _ { 2 } ^ { * } = \kappa .
$$

Give the inverse learner the same side information $\mu = \kappa$ in both instances. This is valid because

$$
\mu = \kappa \in [ \mu _ { 1 } ^ { * } , \mu _ { 1 } ^ { * } + \kappa ] \quad \mathrm { a n d } \quad \mu = \kappa \in [ \mu _ { 2 } ^ { * } , \mu _ { 2 } ^ { * } + \kappa ] .
$$

Thus, under the two instances, the inverse learner observes exactly the same input: the same action sequence and the same value of $\mu .$

Let an arbitrary estimator output $\widehat { \theta }$ on this common input. Since the output is the same under both instances, we must have

$$
\operatorname* { m a x } \left\{ | \widehat { \theta } - \theta ^ { ( 1 ) } | , | \widehat { \theta } - \theta ^ { ( 2 ) } | \right\} \geq \frac { | \theta ^ { ( 2 ) } - \theta ^ { ( 1 ) } | } { 2 } = \frac { \kappa } { 2 } .
$$

On the other hand, in this single-action instance,

$$
\hat { V } = I + \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top } = T + 1 , \qquad \| a \| _ { \hat { V } ^ { - 1 } } = \frac { 1 } { \sqrt { T + 1 } } .
$$

Therefore,

$$
\sqrt { T } \kappa \| a \| _ { \hat { V } ^ { - 1 } } = \kappa \sqrt { \frac { T } { T + 1 } } = \Theta ( \kappa ) .
$$

Hence the unavoidable error $\kappa / 2$ is of order $\sqrt { T } \kappa \| a \| _ { \hat { V } ^ { - 1 } }$ . This shows that the $\sqrt { T } \kappa \| a \| _ { \hat { V } ^ { - 1 } }$ dependence cannot in general be removed. □

## E Proof of Theorem 4.1

## E.1 Step 1: Information-Theoretic Lower Bound

We now prove the lower bound for any estimator function Ψ. **Note:** We establish the lower bound for an estimator that observes the full trajectory $\tau = ( a _ { 1 } , r _ { 1 } , \ldots , a _ { T } , r _ { T } )$ . The estimator in the theorem definition observes only the action sequence $( a _ { 1 } , \ldots , a _ { T } )$ , which is a subset of the information in τ .

**Construction of Instances:** Fix an action $a   \in   { \mathcal { A } } .$ Let M be the instance with parameter θ. We construct an alternative instance $\mathcal { M } _ { a } ^ { \prime }$ with parameter $\theta _ { a } ^ { \prime }$ defined as:

$$
\theta _ { a } ^ { \prime } = \theta + \frac { \overline { { V } } ^ { - 1 } a } { \| a \| _ { \overline { { V } } ^ { - 1 } } } ,\tag{1}
$$

where $\begin{array} { r } { \overline { { V } }   =   I   +   \mathbb { E } _ { \theta } [ \sum _ { t = 1 } ^ { T } a _ { t } a _ { t } ^ { \top } ] } \end{array}$ . The separation between the parameters along the direction a is $| a ^ { \top } ( \theta - \theta _ { a } ^ { \prime } ) | = \| a \| _ { \overline { { V } } ^ { - 1 } }$

**Change of Measure:** Let $\mathbb { P } _ { \theta }$ and $\mathbb { P } _ { \theta _ { a } ^ { \prime } }$ denote the probability distributions over trajectories τ induced by θ and $\theta _ { a } ^ { \prime } ,$ , respectively.

The trajectory density is:

$$
\mathbb { P } _ { \theta } ( \tau ) = \pi ( a _ { 1 } ) \prod _ { t = 2 } ^ { T } \pi ( a _ { t } \mid h _ { t - 1 } ) \prod _ { t = 1 } ^ { T } \phi ( r _ { t } - a _ { t } ^ { \top } \theta ) ,
$$

where:

$\pi ( \cdot )$ is the action selection policy.

$\phi ( x ) = ( 2 \pi ) ^ { - 1 / 2 } e ^ { - x ^ { 2 } / 2 }$ is standard Gaussian density.

$\bullet h _ { t - 1 } = ( a _ { 1 } , r _ { 1 } , \ldots , a _ { t - 1 } , r _ { t - 1 } ) \; { \sf i s \; h i s t o r y } .$

The log-likelihood ratio is:

$$
\operatorname { l o g } \frac { d \mathbb { P } _ { \theta } ( \tau ) } { d \mathbb { P } _ { \theta _ { a } ^ { \prime } } ( \tau ) } = \operatorname { l o g } \frac { \pi ( a _ { 1 } ) } { \pi ( a _ { 1 } ) } + \sum _ { t = 2 } ^ { T } \operatorname { l o g } \frac { \pi ( a _ { t } \mid h _ { t - 1 } ) } { \pi ( a _ { t } \mid h _ { t - 1 } ) } + \sum _ { t = 1 } ^ { T } \operatorname { l o g } \frac { \phi ( r _ { t } - a _ { t } ^ { \top } \theta ) } { \phi ( r _ { t } - a _ { t } ^ { \top } \theta _ { a } ^ { \prime } ) } ,
$$

where $\phi$ is the standard Gaussian density. Crucially, since the demonstrator’s policy π depends only on the history $h _ { t - 1 }$ , the policy terms cancel out.

The KL divergence is determined solely by the reward distributions:

$$
\begin{aligned} { D _ { \operatorname { K L } } ( \mathbb { P } _ { \theta } \| \mathbb { P } _ { \theta _ { a } ^ { \prime } } ) } & { { } = \mathbb { E } _ { \mathbb { P } _ { \theta } } \left[ \sum _ { t = 1 } ^ { T } \frac { 1 } { 2 } \left( ( r _ { t } - a _ { t } ^ { \top } \theta _ { a } ^ { \prime } ) ^ { 2 } - ( r _ { t } - a _ { t } ^ { \top } \theta ) ^ { 2 } \right) \right] } \\ { } & { { } = \frac { 1 } { 2 } \mathbb { E } _ { \mathbb { P } _ { \theta } } \left[ \sum _ { t = 1 } ^ { T } ( a _ { t } ^ { \top } ( \theta - \theta _ { a } ^ { \prime } ) ) ^ { 2 } \right] . } \\ \end{aligned}
$$

Substituting $\theta - \theta _ { a } ^ { \prime } = - \overline { { V } } ^ { - 1 } a / \| a \| _ { \overline { { V } } ^ { - 1 } }$ , and using the identity $\begin{array} { r } { \mathbb { E } _ { \mathbb { P } _ { \theta } } [ \sum a _ { t } a _ { t } ^ { \top } ] = \overline { { V } } - I } \end{array}$ , we obtain:

$$
\begin{aligned} { D _ { \operatorname { K L } } ( \mathbb { P } _ { \theta } \| \mathbb { P } _ { \theta _ { a } ^ { \prime } } ) } & { { } = \frac { 1 } { 2 \| a \| _ { \overline { { V } } ^ { - 1 } } ^ { 2 } } ( \overline { { V } } ^ { - 1 } a ) ^ { \top } ( \overline { { V } } - I ) ( \overline { { V } } ^ { - 1 } a ) } \\ { } & { { } = \frac { 1 } { 2 } \left( 1 - \frac { a ^ { \top } \overline { { V } } ^ { - 2 } a } { a ^ { \top } \overline { { V } } ^ { - 1 } a } \right) \leq \frac { 1 } { 2 } \quad . } \\ \end{aligned}
$$

Using Pinsker’s inequality, the total variation distance is bounded by $\textstyle \| \mathbb { P } _ { \theta } - \mathbb { P } _ { \theta _ { a } ^ { \prime } } \| _ { \operatorname { T V } } \leq \sqrt { \frac { 1 } { 2 } D _ { \operatorname { K L } } } \leq$ $\frac { 1 } { 2 }$

**Minimax Probability of Error:** Let ${ \hat { \theta } } = \Psi ( a _ { 1 } , . . . , a _ { T } )$ be the estimate. We consider the event that the estimation error is large:

$$
\mathcal { E } _ { \nu } = \left\{ | a ^ { \top } ( \hat { \theta } - \nu ) | \geq \frac { 1 } { 2 } \| a \| _ { \overline { { V } } ^ { - 1 } } \right\} , \nu \in \{ \theta , \theta _ { a } ^ { \prime } \} .
$$

By the triangle inequality, $\begin{array} { r } { \mathrm { i f } \; | a ^ { \top } ( \hat { \theta } - \theta ) | < \frac { 1 } { 2 } \| a \| _ { \overline { { V } } ^ { - 1 } } } \end{array}$ and $\begin{array} { r } { | a ^ { \top } ( \hat { \theta } - \theta _ { a } ^ { \prime } ) | < \frac { 1 } { 2 } \| a \| _ { \overline { { V } } ^ { - 1 } } } \end{array}$ , then $| \boldsymbol { a } ^ { \top } ( \boldsymbol { \theta } -$ $| \theta _ { a } ^ { \prime } ) | < \| a \| _ { \overline { { V } } ^ { - 1 } }$ , which contradicts the construction of $\theta _ { a } ^ { \prime }$ . Thus:

$$
\mathbb { P } _ { \theta } ( \mathcal { E } _ { \theta } ) + \mathbb { P } _ { \theta _ { a } ^ { \prime } } ( \mathcal { E } _ { \theta _ { a } ^ { \prime } } ) \geq 1 - \| \mathbb { P } _ { \theta } - \mathbb { P } _ { \theta _ { a } ^ { \prime } } \| _ { \operatorname { T V } } \geq 1 - \frac { 1 } { 2 } = \frac { 1 } { 2 } .
$$

Therefore, max $\textstyle \operatorname { t } _ { \nu \in \{ \theta , \theta _ { a } ^ { \prime } \} } \mathbb { P } _ { \nu } ( \mathcal { E } _ { \nu } ) \geq \frac { 1 } { 4 }$

## E.2 Step 2: Availability of the Approximation $\mu$

We now prove the moreover part of the theorem: when the demonstrator algorithm employs Phased Elimination or LinUCB with $\left[ \delta _ { \mathsf { P E } } \leq 1 / T \; \mathsf { o r } \; \delta _ { \mathsf { U C B } } \leq 1 / T \right.$ , the lower bound holds even if an approximation of the best reward $\mu$ satisfying $\mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$ with $\kappa = O \left( d \log T / \sqrt { T } \right)$ is given to the estimator.

First, note that with high probability, the cumulative regret $R _ { T }$ of the demonstrator algorithm is $O ( d { \sqrt { T } } \log T )$ . Specifically, for Phased Elimination or LinUCB with $\delta \; \leq \; 1 / T$ , we have with probability at least $1 - 1 / T , R _ { T } \leq C d \sqrt { T }$ log T for some constant $C .$

The estimator can compute the average reward $\begin{array} { r } { \hat { \mu } _ { T }   =   \frac { 1 } { T } \sum _ { t = 1 } ^ { T } r _ { t } } \end{array}$ . Since the noise is Gaussian, by Gaussian concentration, for any $\delta > 0$

$$
\mathbb { P } \left( | \hat { \mu } _ { T } - \mathbb { E } [ \hat { \mu } _ { T } ] | \geq \sqrt { \frac { 2 \operatorname { l o g } ( 2 / \delta ) } { T } } \right) \leq \delta .
$$

Setting $\delta = 1 / T$ , we have with probability at least $1 - 1 / T ,$

$$
| \hat { \mu } _ { T } - \mathbb { E } [ \hat { \mu } _ { T } ] | \leq \sqrt { \frac { 2 \operatorname { l o g } ( 2 T ) } { T } } = O \left( \sqrt { \frac { \operatorname { l o g } T } { T } } \right) .
$$

Moreover, since $\begin{array} { r } { \mathbb { E } [ \hat { \mu } _ { T } ] = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } a _ { t } ^ { \top } \theta } \end{array}$ and $\mu ^ { * } = \operatorname { m a x } _ { a \in \mathcal { A } } a ^ { \top } \theta$ , we have

$$
| \mathbb { E } [ \hat { \mu } _ { T } ] - \mu ^ { * } | \leq \frac { R _ { T } } { T } .
$$

Thus, with probability at least $1 - 1 / T$ (from the regret bound),

$$
| \mathbb { E } [ \hat { \mu } _ { T } ] - \mu ^ { * } | \leq O \left( \frac { d \operatorname { l o g } T } { \sqrt { T } } \right) .
$$

By the union bound, with probability at least $1 - 2 / T$ , both events hold, and hence

$$
\begin{aligned} { | \hat { \mu } _ { T } - \mu ^ { * } | } & { { } \leq | \hat { \mu } _ { T } - \mathbb { E } [ \hat { \mu } _ { T } ] | + | \mathbb { E } [ \hat { \mu } _ { T } ] - \mu ^ { * } | } \\ { } & { { } \leq O \Bigg ( \sqrt { \frac { \operatorname { l o g } T } { T } } \Bigg ) + O \bigg ( \frac { d \operatorname { l o g } T } { \sqrt { T } } \bigg ) } \\ { } & { { } = O \bigg ( \frac { d \operatorname { l o g } T } { \sqrt { T } } \bigg ) \thinspace . } \\ \end{aligned}
$$

The estimator then sets $\mu   =   \hat { \mu } _ { T } + c$ for some constant $c   =   O ( d \log T / \sqrt { T } )$ to ensure that with high probability, $\mu   \geq   \mu ^ { * }$ and $\mu   \leq   \mu ^ { * } + \kappa$ with $\kappa   =   O ( d \log T / \sqrt { T } )$ . Define the event $E$ that $\mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$ . Then $\mathbb { P } ( E ) \geq 1 - 2 / T$

At last, we account for the failure probability of event E (the approximation of $\mu )$ . The source establishes that conditioned on $E ,$ the max probability is at least $\widetilde { 1 / 4 }$ , the unconditional probability is:

$$
\operatorname* { m a x } _ { \nu \in \{ \theta , \theta _ { a } ^ { \prime } \} } \mathbb { P } _ { \nu } \left( \mathcal { E } _ { \nu } \right) \geq \frac { 1 } { 4 } \left( 1 - \frac { 2 } { T } \right) .
$$

For $T \geq 3$ , we have $( 1 - 2 / T ) \geq 1 / 3$ . Thus:

$$
\operatorname* { m a x } _ { \nu \in \{ \theta , \theta _ { a } ^ { \prime } \} } \mathbb { P } _ { \nu } \left( | a ^ { \top } ( \hat { \theta } - \nu ) | \geq \frac { 1 } { 2 } \| a \| _ { \overline { { V } } ^ { - 1 } } \right) \geq \frac { 1 } { 1 2 } .
$$

## F Proofs for Section 5

**Lemma F.1.** For all phase ℓ and all actions $a   \in   \mathcal { A } _ { \ell } ,   f o r \; \nu   \in   ( 0 , 1 )$ , we can set $\delta _ { \mathsf { P E } }$ so that with probability at least $1 - { \frac { 1 } { T } } ,$ , the following holds:

$$
\langle \hat { \theta } _ { \ell } - \theta ^ { * } , a \rangle \leq \nu \epsilon _ { \ell }
$$

Proof. In phased elimination algorithm, with probability at least $1 - \delta _ { \mathsf { P E } }$ , we have $\langle \hat { \theta } _ { \ell } - \theta ^ { * } , a \rangle \leq \epsilon _ { \ell }$ Set $\delta _ { \mathsf { P E } }$ such that for all $\ell \in [ 1 , L ]$

$$
\frac { 8 d \thinspace \pi _ { \ell } ( a ) } { \epsilon _ { \ell } ^ { 2 } } \Bigg ( d \operatorname { l o g } 6 + \operatorname { l o g } \Bigl ( \frac { \ell ( \ell + 1 ) } { \delta _ { \mathsf { P E } } } \Bigr ) \Bigg ) \geq \frac { 8 d \thinspace \pi _ { \ell } ( a ) } { ( \nu \epsilon _ { \ell } ) ^ { 2 } } \Bigg ( d \operatorname { l o g } 6 + \operatorname { l o g } \Bigl ( \frac { \ell ( \ell + 1 ) } { 1 / T } \Bigr ) \Bigg ) .
$$

Then, with probability at least $1 - { \frac { 1 } { T } }$ , we have:

$$
\langle \hat { \theta } _ { \ell } - \theta ^ { * } , a \rangle \leq \nu \epsilon _ { \ell }
$$

## F.1 Proof of Theorem 5.1

Proof. For any $\ell \geq 2 ,$ for any $a \in \mathcal { A } _ { \ell }$ , from lemma B.3, we know:

$$
a ^ { T } \theta ^ { * } \geq a ^ { T } \hat { \theta } _ { \ell - 1 } - \epsilon _ { \ell - 1 }
$$

Since a is retained to the ℓ-th round, according to the definition of the phased elimination algorithm, we know:

$$
a ^ { T } \hat { \theta } _ { \ell - 1 } \geq \operatorname* { m a x } _ { b \in \mathcal { A } _ { \ell - 1 } } ( b ^ { T } \hat { \theta } _ { \ell - 1 } ) - 2 \epsilon _ { \ell - 1 }
$$

Combining with $\begin{array} { r } { b ^ { T } \hat { \theta } _ { \ell - 1 } \geq b ^ { T } \theta ^ { * } - \epsilon _ { \ell - 1 } } \end{array}$ , we know:

$$
a ^ { T } \theta ^ { * } \geq \operatorname* { m a x } _ { b \in \mathcal { A } _ { \ell - 1 } } ( b ^ { T } \hat { \theta } _ { \ell - 1 } ) - 3 \epsilon _ { \ell - 1 } \geq \operatorname* { m a x } _ { b \in \mathcal { A } _ { \ell - 1 } } ( b ^ { T } \theta ^ { * } ) - 4 \epsilon _ { \ell - 1 } = \mu ^ { * } - 8 \epsilon _ { \ell } \geq \mu - 8 \epsilon _ { \ell } - \kappa
$$

Also, it is obvious that $a ^ { T } \theta ^ { * } \leq \mu ^ { * } \leq \mu ,$ , therefore $\theta ^ { * }$ must be a solution to the system of inequalities. Let $\Delta : = \hat { \theta } - \theta ^ { * }$

From the inequality constraints:

$$
| \langle \Delta , a \rangle | \leq 8 \epsilon _ { \ell } + \kappa \quad \forall l \in [ 1 , L ] , \: \forall a \in \operatorname { S u p p } ( \pi _ { \ell } )
$$

Expand the quadratic form:

$$
\begin{aligned} { \Delta ^ { \top } \hat { V } \Delta } & { { } = \| \Delta \| _ { 2 } ^ { 2 } + \sum _ { \ell = 1 } ^ { L } \sum _ { a \in \operatorname { S u p p } ( \pi _ { l } ) } n _ { \ell } ( a ) \Delta ^ { \top } a a ^ { \top } \Delta } \\ { } & { { } \leq 4 d + \sum _ { \ell = 1 } ^ { L } \sum _ { a \in \operatorname { S u p p } ( \pi _ { l } ) } n _ { \ell } ( a ) \langle \Delta , a \rangle ^ { 2 } } \\ { } & { { } \leq 4 d + \sum _ { l = 1 } ^ { L } \sum _ { a \in \operatorname { S u p p } ( \pi _ { l } ) } T _ { l } ( a ) ( 8 \epsilon _ { l } + \kappa ) ^ { 2 } } \\ \end{aligned}
$$

let $p _ { \ell } = d \log 6 + \log ( \frac { \ell ( \ell + 1 ) } { \delta _ { \mathsf { P E } } } )$

Substitute the allocation function:

$$
n _ { \ell } ( a ) = \frac { 8 d \pi _ { \ell } ( a ) } { \epsilon _ { \ell } ^ { 2 } } p _ { \ell }
$$

$$
\begin{aligned} { \Delta ^ { \top } \hat { V } \Delta } & { { } \leq 4 d + \left( \sqrt { \sum _ { l = 1 } ^ { L } \sum _ { a \in \operatorname { S u p p } ( \pi _ { l } ) } \left[ \frac { 8 d \pi _ { \ell } ( a ) } { \epsilon _ { \ell } ^ { 2 } } p _ { \ell } \right] \cdot 6 4 \epsilon _ { l } ^ { 2 } } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } } \\ { } & { { } \leq 4 d + \left( \sqrt { 5 1 2 d p _ { L } \sum _ { l = 2 } ^ { L } \sum _ { a \in \operatorname { S u p p } ( \pi _ { l } ) } \pi _ { l } ( a ) } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } } \\ { } & { { } \leq 4 d + \left( \sqrt { 5 1 2 d L p _ { L } } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } } \\ { } & { { } = O \left( \left( \sqrt { d ^ { 2 } L \operatorname { l o g } \frac { L } { \delta _ { \mathsf { P E } } } } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } \right) } \\ \end{aligned}
$$

Thus:

$$
\left\| \Delta \right\| _ { \hat { V } } = O \left( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } \frac { L } { \delta _ { \mathsf { P E } } } } + \sqrt { T \kappa ^ { 2 } } \right)
$$

By Cauchy-schwarz:

$$
\langle \Delta , a \rangle \leq \left\Vert { \Delta } \right\Vert _ { \hat { V } } \cdot \left\Vert { a } \right\Vert _ { \hat { V } ^ { - 1 } } = O \left( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } \frac { L } { \delta _ { \mathsf { P E } } } } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \left\Vert { a } \right\Vert _ { \hat { V } ^ { - 1 } }
$$

## F.2 Proof of Theorem 5.2

We define $\begin{array} { r } { V ^ { * } = I + \sum _ { \ell = 1 } ^ { L } V _ { \ell } ^ { * } } \end{array}$ and $\mathcal { A } _ { \ell } ^ { * } ( \ell \in [ 1 , L ] )$ by algorithm 7:

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 7 Algorithm for Phased Elimination proof
1: $\ell \leftarrow 0 , \mathcal { A } _ { 1 } ^ { * } \leftarrow \mathcal { A }$
2: while Number of rounds $\leq T$ do
3: $\varepsilon _ { \ell } \gets 2 ^ { - \ell }$
4: $\pi _ { \ell } ^ { * } \leftarrow \mathbf { G } \cdot$ OptimalDesign $( \mathcal { A } _ { \ell } ^ { * } )$
5: for each $a \in \mathcal { A } _ { \ell } ^ { * }$ do
6: $\begin{array} { r } { n _ { \ell } ^ { * } ( a ) \leftarrow \frac { 8 d \pi _ { \ell } ^ { * } ( a ) } { \epsilon _ { \ell } ^ { 2 } } \left( d \log 6 + \log \left( \frac { \ell ( \ell + 1 ) } { \delta _ { \mathsf { P E } } } \right) \right) } \end{array}$
7: end for
8: Play each a $\mathfrak { u } \in \mathcal { A } _ { \ell }$ exactly $n _ { \ell } ( a )$ times
9: $\textstyle V _ { \ell } ^ { * } \leftarrow \sum _ { a \in \mathcal { A } _ { \ell } ^ { * } } n _ { \ell } ^ { * } ( a ) a a ^ { \top }$
10: $\mathcal { A } _ { \ell + 1 } ^ { * } \leftarrow \{ a \stackrel { \iota } { \in } \mathcal { A } _ { \ell } ^ { * } : \operatorname { m a x } _ { b \in \mathcal { A } _ { \ell } } \langle \theta ^ { * } , b - a \rangle \leq 2 \varepsilon _ { \ell } \}$
11: $\ell \stackrel { \leftrightarrow } { \leftarrow } \overline { { \ell } } + 1$
12: end while
</div>

**Lemma F.2.** For the matrices

$$
V _ { \ell } ^ { * } = \sum _ { a \in \mathcal { A } _ { \ell } ^ { * } } n _ { \ell } ^ { * } ( a )   a a ^ { \top } ,
$$

$$
n _ { \ell } ^ { * } ( a ) = \frac { 8 d \thinspace \pi _ { \ell } ^ { * } ( a ) } { \varepsilon _ { \ell } ^ { 2 } } \Bigg ( d \operatorname { l o g } 6 + \operatorname { l o g } \Bigl ( \frac { \ell ( \ell + 1 ) } { \delta _ { \operatorname { P E } } } \Bigr ) \Bigg ) .
$$

with $\varepsilon _ { \ell } = 2 ^ { - \ell }$ and $\mathcal { A } _ { \ell + 1 } ^ { * } \subseteq \mathcal { A } _ { \ell } ^ { * } ,$ , for any integer $\alpha \geq 1$ we have

$$
V _ { \ell - \alpha } ^ { * } \preceq C _ { \alpha }   V _ { \ell + \alpha } ^ { * } , \qquad C _ { \alpha } = O ( 1 6 ^ { \alpha } ) .
$$

Proof. By definition,

$$
V _ { \ell } ^ { * } = \frac { 8 d } { \varepsilon _ { \ell } ^ { 2 } } \Bigl ( d \operatorname { l o g } 6 + \operatorname { l o g } \textstyle \frac { \ell ( \ell + 1 ) } { \delta _ { \operatorname { P E } } } \Bigr ) \displaystyle \sum _ { a \in \mathcal { A } _ { \ell } ^ { * } } \pi _ { \ell } ^ { * } ( a ) \thinspace a a ^ { \top } .
$$

Since $\varepsilon _ { \ell - \alpha } ^ { - 2 } / \varepsilon _ { \ell + \alpha } ^ { - 2 } = ( \varepsilon _ { \ell + \alpha } / \varepsilon _ { \ell - \alpha } ) ^ { 2 } = 1 6 ^ { \alpha }$ and the logarithmic term changes by at most a constant factor $c _ { \mathrm { l o g } } ,$ the scalar coefficients satisfy

$$
\frac { \frac { 8 d } { \varepsilon _ { \ell - \alpha } ^ { 2 } } \big ( d \operatorname { l o g } 6 + \operatorname { l o g } \frac { ( \ell - \alpha ) ( \ell - \alpha + 1 ) } { \delta _ { \operatorname { P E } } } \big ) } { \frac { 8 d } { \varepsilon _ { \ell + \alpha } ^ { 2 } } \big ( d \operatorname { l o g } 6 + \operatorname { l o g } \frac { ( \ell + \alpha ) ( \ell + \alpha + 1 ) } { \delta _ { \operatorname { P E } } } \big ) } \leq 1 6 ^ { \alpha } c _ { \operatorname { l o g } } .
$$

Moreover, since $\mathcal { A } _ { \ell + \alpha } ^ { * } \subseteq \mathcal { A } _ { \ell - \alpha } ^ { * } ,$ the moment matrices satisfy

$$
\sum _ { a \in \mathcal { A } _ { \ell - \alpha } ^ { * } } \pi _ { \ell - \alpha } ^ { * } ( a ) \thinspace a a ^ { \top } \preceq c _ { \pi } \sum _ { a \in \mathcal { A } _ { \ell + \alpha } ^ { * } } \pi _ { \ell + \alpha } ^ { * } ( a ) \thinspace a a ^ { \top } ,
$$

for some constant $c _ { \pi } \geq 1$ . Combining the two relations yields

$$
V _ { \ell - \alpha } ^ { * } \preceq 1 6 ^ { \alpha } c _ { \log } c _ { \pi }   V _ { \ell + \alpha } ^ { * } ,
$$

and the constants are absorbed into $C _ { \alpha } = O ( 1 6 ^ { \alpha } )$

For any $a \in { \mathcal { A } } ,$ define $\begin{array} { r } { r = \langle \theta ^ { * } , \mu ^ { * } - a \rangle , \gamma = \log _ { 2 } ( \frac { 2 } { r } ) } \end{array}$

In algorithm 7, a is eliminated within $( \gamma - 1 , \gamma + 1 )$ rounds.

Set $\nu = { \frac { 1 } { 1 + c } }$ , and set $h = 2 - 2 \nu$ . Then:

$$
r = h \cdot 2 ^ { - ( \gamma + \log _ { 2 } h / 2 ) }
$$

For $\ell \leq \gamma + \log _ { 2 } h / 2 , \forall a ^ { \prime } \in \mathcal { A } _ { \ell } ,$ by Lemma F.1:

$$
\langle \hat { \theta } _ { l } , a ^ { \prime } - a \rangle \leq | \langle \hat { \theta } _ { \ell } - \theta _ { * } , a ^ { \prime } \rangle | + r + | \langle \hat { \theta } _ { \ell } - \theta _ { * } , a \rangle | \leq 2 \nu \epsilon _ { \ell } + h \epsilon _ { \ell } = 2 \epsilon _ { \ell }
$$

Thus a is eliminated after round $\lfloor \gamma + \log _ { 2 } h / 2 \rfloor$ . Set $\alpha = \lceil - \log _ { 2 } h / 2 + 1 \rceil$

Furthermore, it’s obvious that a is eliminated before round $[ \gamma + 2 ]$ , then a is eliminated within $\left( \gamma - \alpha + 1 , \gamma + \alpha - 1 \right)$ rounds.

For $\ell \in [ \alpha + 1 , T ] , a \in A _ { \ell }$ , we have $a \in A _ { \ell - \alpha } ^ { * }$ (otherwise $\gamma < l - \alpha$ implies $l > \gamma + \alpha )$ . Hence $A _ { l } \subseteq A _ { l - \alpha } ^ { * } .$

Define $V _ { \ell } ( \pi _ { \ell } ) = \textstyle \sum _ { a \in \mathcal { A } _ { \ell } } \pi _ { \ell } ( a ) a a ^ { \top }$ , and $V _ { \ell } ^ { * }$ goes similarly

By Lemma B.2:

$$
V _ { \ell } ( \pi _ { \ell } ) \preceq d \cdot V _ { \ell - \alpha } ^ { * } ( \pi _ { \ell - \alpha } ^ { * } )
$$

Substitute expressions:

$$
\begin{aligned} { V _ { \ell } } & { { } = \frac { 2 d } { \epsilon _ { \ell } ^ { 2 } } \operatorname { l o g } \frac { 6 ^ { d } \ell ( \ell + 1 ) } { \delta _ { \mathsf { P E } } } V _ { l } ( \pi _ { l } ) } \\ { V _ { l - \alpha } ^ { * } } & { { } = \frac { 2 d } { \epsilon _ { \ell - \alpha } ^ { 2 } } \operatorname { l o g } \frac { 6 ^ { d } ( \ell - \alpha ) ( \ell - \alpha + 1 ) } { \delta _ { \mathsf { P E } } } V _ { l - \alpha } ^ { * } ( \pi _ { l - \alpha } ^ { * } ) } \\ \end{aligned}
$$

Obtain:

$$
\begin{aligned} { V _ { l } \preceq d \cdot \frac { \operatorname { l o g } \frac { 6 ^ { d } \ell ( \ell + 1 ) } { \delta _ { \mathsf { P E } } } } { \operatorname { l o g } \frac { 6 ^ { d } ( \ell - \alpha ) ( \ell - \alpha + 1 ) } { \delta _ { \mathsf { P E } } } } \cdot 4 ^ { \alpha } \cdot V _ { \ell - \alpha } ^ { * } } \\ { \preceq d \cdot \underbrace { \frac { \operatorname { l o g } ( l ( l + 1 ) ) } { \operatorname { l o g } ( ( l - \alpha ) ( l - \alpha + 1 ) ) } } _ { \tau _ { 1 } ( l ) } \cdot 4 ^ { \alpha } \cdot V _ { l - \alpha } ^ { * } . } \\ \end{aligned}
$$

let $\begin{array} { r } { \tau _ { 1 } = \operatorname* { s u p } _ { \ell \geq \alpha + 1 } \tau _ { 1 } ( \ell ) < \infty } \end{array}$ obtains:一

$$
\begin{array} { l } { V _ { l } \preceq d \cdot 4 ^ { \alpha } \cdot \tau _ { 1 } \cdot V _ { l - \alpha } ^ { * } , \forall l \in [ \alpha + 1 , T ] } \\ \end{array}
$$

Similarly:

$$
\begin{array} { r } { V _ { l } \succeq d ^ { - 1 } \cdot 4 ^ { - \alpha } \cdot \tau _ { 2 } \cdot V _ { l + \alpha } ^ { * } , \forall l \in [ 1 , T - \alpha ] } \end{array}
$$

for a constant $\tau _ { 2 }$

For $\ell \in [ 1 , \alpha ] ;$

$$
V _ { \ell } \preceq d \cdot 4 ^ { \ell - 1 } \cdot \frac { \operatorname { l o g } ( \ell ( \ell + 1 ) ) } { \operatorname { l o g } 2 } \cdot V _ { 1 } ^ { * } .
$$

Combining terms:

$$
\begin{aligned} { \hat { V } } & { { } = I + \sum _ { l = 1 } ^ { \alpha } V _ { l } + \sum _ { l = \alpha + 1 } ^ { L } V _ { l } } \\ { } & { { } \preceq I + \alpha \cdot d \cdot 4 ^ { \alpha - 1 } \cdot \frac { \operatorname { l o g } ( \alpha ( \alpha + 1 ) ) } { \operatorname { l o g } 2 } \cdot V _ { 1 } ^ { * } } \\ { } & { { } \quad + d \cdot 4 ^ { \alpha } \cdot \tau _ { 1 } \sum _ { l = 1 } ^ { L - \alpha } V _ { l } ^ { * } } \\ { } & { { } \preceq C _ { 1 } d V ^ { * } } \\ \end{aligned}
$$

The lower bound $\hat { V } \succeq C _ { 2 } d ^ { - 1 } V ^ { * }$ follows similarly, where $C 1 , C 2$ are both constants.

Substituting Lemma F.1 we have:

$$
\overline { { V } } \preceq C _ { 1 } d V ^ { * } + T ^ { - 1 } \cdot ( T + 1 ) I
$$

Recall that $\hat { V } \succeq C _ { 2 } d ^ { - 1 } V ^ { * }$ , which completes the proof.

## F.3 Proof of Theorem 5.3

Proof. Set C such that $C \cdot { \sqrt { \frac { d ^ { 2 } } { t } } } \geq 2 ^ { - \ell _ { t } }$

By theorem $5 . 1 , \theta ^ { * }$ is a feasible solution.

According to lemma B.3, $C = O ( \sqrt { \log ( L / \delta _ { \mathsf { P E } } ) } )$ .

Let $\Delta : = \hat { \theta } - \theta ^ { * }$

Similar to theorem 5.1, we have:

$$
\begin{aligned} { \Delta ^ { \top } \hat { V } \Delta } & { { } = \| \Delta \| _ { 2 } ^ { 2 } + \sum _ { t = 1 } ^ { T } \left( C \sqrt { \frac { d ^ { 2 } } { t } } + \kappa \right) ^ { 2 } } \\ { } & { { } \leq 4 d + \left( \sqrt { \sum _ { t = 1 } ^ { T } \frac { C ^ { 2 } d ^ { 2 } } { t } } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } } \\ { } & { { } = O \left( \left( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } \left( \frac { L } { \delta _ { \mathsf { P E } } } \right) } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } \right) } \\ \end{aligned}
$$

By Cauchy-schwarz, we have:

$$
\langle \Delta , a \rangle \leq \| \Delta \| _ { \hat { V } } \cdot \| a \| _ { \hat { V } ^ { - 1 } } = O \left( \sqrt { d ^ { 2 } \operatorname { l o g } T \operatorname { l o g } \left( \frac { L } { \delta _ { \mathsf { P E } } } \right) } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \| a \| _ { \hat { V } ^ { - 1 } }
$$

## G Proofs for Section 6

**Lemma G.1.** For any round t and all actions a, for $\nu \; \in \; ( 0 , 1 )$ , we can set $\delta _ { \mathsf { U C B } }$ so that with probability at least $1 - { \frac { 1 } { T } } ,$ , the following holds:

$$
\langle \theta ^ { * } , a \rangle + \nu \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } \leq \operatorname { U C B } _ { t } ( a ) \leq \langle \theta ^ { * } , a \rangle + 2 \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } .
$$

The lemmas below all happens under the event of Lemma G.1

Proof. With probability at least $1 - \delta _ { \mathsf { U C B } }$ , we have $\theta ^ { * } \in \{ \theta \in \mathbb { R } ^ { d } \mid \| \theta - \hat { \theta } _ { t - 1 } \| _ { V _ { t - 1 } } \leq \sqrt { \beta _ { t } } \}$ Set $\delta _ { \mathsf { U C B } }$ such that:

$$
( 1 - \nu ) \sqrt { \beta _ { t } } \geq \sqrt { d } + \sqrt { 2 \operatorname { l o g } ( T ) + d \operatorname { l o g } \frac { d + t } { d } } .
$$

Then, with probability at least $1 - { \frac { 1 } { T } } ,$ , we have:

$$
\theta ^ { * } \in \{ \theta \in \mathbb { R } ^ { d } \mid \| \theta - \hat { \theta } _ { t - 1 } \| _ { V _ { t - 1 } } \leq ( 1 - \nu ) \sqrt { \beta _ { t } } \} .
$$

The bound on $\operatorname { U C B } _ { t } ( a )$ follows from the definition of the upper confidence bound and the concentration inequality.

**Lemma G.2.** In the UCB algorithm, define:

$$
S : = \left\{ t \in [ 1 , T ] \left\lfloor \Delta _ { a _ { t } } \leq \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } } \right\} , \right.
$$

$$
Q : = \left\{ a \in A \: \middle | \: \Delta _ { a } \leq \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } } \right\} .
$$

There exist constants $c _ { 1 } = 0 . 5$ and $c _ { 2 } = \frac { 2 C _ { R } + 2 } { \nu }$ such that:

1. $| S | \geq c _ { 1 } T .$

2. For all $a \in Q ,   \| a \| _ { \hat { V } ^ { - 1 } } \leq \frac { c _ { 2 } d \operatorname { l o g } T } { \sqrt { T } } .$

Proof. 1. $\mathbf { I f } \; | S | < c _ { 1 } T$ , then the regret would be:

$$
R _ { T } > ( T - c _ { 1 } T ) \cdot \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } } \geq C _ { R } d \sqrt { T } \operatorname { l o g } T .
$$

which contradicts the regret bound in Lemma B.4. Hence, $| S | \geq c _ { 1 } T$

2. For any $t \in S .$ , if for all $a \in Q , \left\| a \right\|_{V_{t-1}^{-1}} \leq \frac{c_2 d \log T}{\sqrt{T}}$ , then since $\hat { V } ^ { - 1 } \preceq V _ { t - 1 } ^ { - 1 }$ , the result follows immediately.

Now, let $c _ { 3 } = 2 .$ . Suppose for contradiction that there exists $a \in Q$ such that $\| a \| _ { \hat { V } ^ { - 1 } } > \frac { c _ { 2 } d \operatorname { l o g } T } { \sqrt { T } }$ Consider two cases:

**Case 1:** There exists $b \in Q$ such that $\| b \| _ { V _ { t - 1 } ^ { - 1 } } \leq \frac { c _ { 3 } d \operatorname { l o g } T } { \sqrt { T } }$ . Then by Lemma G.1:

$$
\operatorname { U C B } _ { t } ( a ) - \operatorname { U C B } _ { t } ( b ) \geq \sqrt { \beta _ { t } } \Big ( \nu \| a \| _ { V _ { t - 1 } ^ { - 1 } } - 2 \| b \| _ { V _ { t - 1 } ^ { - 1 } } \Big ) - \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } } .
$$

Substituting the bounds:

$$
> \frac { d \operatorname { l o g } T } { \sqrt { T } } \left( ( \nu c _ { 2 } - c _ { 3 } ) \sqrt { \beta _ { t } } - 2 C _ { R } \right) > 0 .
$$

Thus, b would not be selected.

**Case 2:** For all $b \in Q , \left\| b \right\| _ { V _ { t - 1 } ^ { - 1 } } > \frac { c _ { 3 } d \log T } { \sqrt { T } } .$

As for both Case 1 and Case 2, the selected action $a _ { t }$ satisfies $\| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } > \frac { c _ { 3 } d \operatorname { l o g } T } { \sqrt { T } }$

But then:

$$
\sum _ { t = 1 } ^ { T } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ^ { 2 } > c _ { 1 } T \cdot \left( \frac { c _ { 3 } d \operatorname { l o g } T } { \sqrt { T } } \right) ^ { 2 } = c _ { 1 } c _ { 3 } ^ { 2 } d ^ { 2 } \operatorname { l o g } ^ { 2 } T .
$$

Since $c _ { 1 } = 0 . 5$ and $c _ { 3 } = 2$ , we have $c _ { 1 } c _ { 3 } ^ { 2 } = 2$ , so:

$$
\sum _ { t = 1 } ^ { T } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ^ { 2 } > 2 d ^ { 2 } \operatorname { l o g } ^ { 2 } T .
$$

which contradicts the sum bound in Lemma B.4 (since $\textstyle \sum _ { t = 1 } ^ { T } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ^ { 2 } \leq 2 d \operatorname { l o g } T )$

Therefore, the assumption is false, and the result holds.

**Lemma G.3.** In the UCB algorithm, there exists a constant $c _ { 4 }   =   \frac { c _ { 2 } / C _ { R } + 1 } { \nu }$ such that after $T$ rounds, for any action a with $\Delta _ { a } > \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } }$ , we have:

$$
\| a \| _ { \hat { V } ^ { - 1 } } \leq c _ { 4 } \Delta _ { a } .
$$

Proof. For any a with $\Delta _ { a } > \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } }$ , assume for contradiction that at time $t , \| a \| _ { V _ { t - 1 } ^ { - 1 } } > c _ { 4 } \Delta _ { a }$ For any $x \in Q ,$ , by Lemma G.1:

$$
\operatorname { U C B } _ { t } ( a ) - \operatorname { U C B } _ { t } ( x ) \geq \langle \theta ^ { * } , a - x \rangle + \sqrt { \beta _ { t } } \left( \frac { 1 } { 2 } \| a \| _ { V _ { t - 1 } ^ { - 1 } } - 2 \| x \| _ { V _ { t - 1 } ^ { - 1 } } \right) .
$$

Using $\langle \theta ^ { * } , a - x \rangle > - \Delta _ { a }$ and the bounds from Lemma G.2:

$$
> \sqrt { \beta _ { t } } \left( \nu c _ { 4 } \Delta _ { a } - 2 \cdot \frac { c _ { 2 } d \operatorname { l o g } T } { \sqrt { T } } \right) - \Delta _ { a } .
$$

Substitute $c _ { 4 } = \frac { c _ { 2 } / C _ { R } + 1 } { \nu }$

$$
\geq \sqrt { \beta _ { t } } \left( ( c _ { 2 } / C _ { R } + 1 ) \Delta _ { a } - 2 \cdot \frac { c _ { 2 } d \operatorname { l o g } T } { \sqrt { T } } \right) - \Delta _ { a } .
$$

Since $\Delta _ { a } > \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } }$ , we have:

$$
> \sqrt { \beta _ { t } } \left( ( c _ { 2 } / C _ { R } + 1 ) \Delta _ { a } - c _ { 2 } \Delta _ { a } / C _ { R } \right) - \Delta _ { a } = \sqrt { \beta _ { t } } \Delta _ { a } - \Delta _ { a } > 0 .
$$

Thus, no action in $Q$ would be selected at time t. But by Lemma G.2, during $[ c _ { 1 } T , T ]$ , at least one action from $Q$ is selected. Hence, there exists some $t \in \dot { [ } c _ { 1 } T , T ]$ such that $\| \widehat { a } \| _ { V _ { t - 1 } ^ { - 1 } } \leq c _ { 4 } \Delta _ { a }$ . Since $\hat { V } ^ { - 1 } \preceq V _ { t - 1 } ^ { - 1 }$ , the result follows. □

**Lemma G.4.** For any selected action $a _ { t }$ at time t with gap $\Delta _ { a } ,$ we have:

$$
\| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } \geq \frac { \Delta _ { a } } { 2 \sqrt { \beta _ { t } } } .
$$

Proof. If action a is selected at time $t ,$ it must satisfy:

$$
\operatorname { U C B } _ { t } ( a ) \geq \operatorname { U C B } _ { t } ( a ^ { * } ) \Rightarrow \langle \hat { \theta } , a \rangle + \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } \geq \langle \hat { \theta } , a ^ { * } \rangle + \sqrt { \beta _ { t } } \| a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } .
$$

Let $E ( t ) = \hat { \theta } _ { t - 1 } - \theta ^ { * }$ . Rearranging terms:

$$
\langle E ( t ) , a - a ^ { * } \rangle - \Delta _ { a } + \sqrt { \beta _ { t } } ( \| a \| _ { V _ { t - 1 } ^ { - 1 } } - \| a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } ) \geq 0 . \quad \operatorname { ( A ) }
$$

By Cauchy-Schwarz inequality:

$$
| \langle E ( t ) , a - a ^ { * } \rangle | \leq \| E ( t ) \| _ { V _ { t - 1 } } \cdot \| a - a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } \leq \sqrt { \beta _ { t } } \| a - a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } .
$$

Substituting into (A):

$$
\sqrt { \beta _ { t } } \| a - a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } - \Delta _ { a } + \sqrt { \beta _ { t } } ( \| a \| _ { V _ { t - 1 } ^ { - 1 } } - \| a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } ) \geq 0 .
$$

By triangle inequality:

$$
\sqrt { \beta _ { t } } ( \| a \| _ { V _ { t - 1 } ^ { - 1 } } + \| a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } ) - \Delta _ { a } + \sqrt { \beta _ { t } } ( \| a \| _ { V _ { t - 1 } ^ { - 1 } } - \| a ^ { * } \| _ { V _ { t - 1 } ^ { - 1 } } ) \geq 0 .
$$

Simplifying:

$$
2 \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } - \Delta _ { a } \geq 0 \Rightarrow \| a \| _ { V _ { t - 1 } ^ { - 1 } } \geq \frac { \Delta _ { a } } { 2 \sqrt { \beta _ { t } } } .
$$

Let $\begin{array} { r } { L = \operatorname* { m i n } \left\{ L \in \mathbb { N } ^ { * } \mid \sum _ { \ell = 1 } ^ { L } d \cdot 4 ^ { \ell } \geq T \right\} } \end{array}$

We define $\begin{array} { r } { V ^ { * } = I + \sum _ { \ell = 1 } ^ { L } V _ { \ell } ^ { * } } \end{array}$ by algorithm 8

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 8 algorithm for UCB proof
1: $\ell \leftarrow 0 , \mathcal { A } _ { 1 } \leftarrow \mathcal { A }$
2: while $\ell \leq L$ do
3: $\pi _ { \ell } \leftarrow \mathrm { A j }$ pproximate G-Optimal Design $( \mathcal { A } _ { \ell } )$
4: for each $a \in \mathcal { A } _ { \ell }$ do
5: $n _ { \ell } ( a ) \leftarrow d \cdot 4 ^ { \ell } \cdot \pi ( a )$
6: end for
7: $V _ { \ell } ^ { * } \gets \textstyle \sum _ { a \in \mathcal { A } _ { \ell } } n _ { \ell } ( a ) a a ^ { \top }$
8: $\mathcal { A } _ { \ell + 1 \atop a } \leftarrow \widetilde { \left\{ a \in \mathcal { A } _ { \ell } : \operatorname* { m a x } _ { b \in \mathcal { A } _ { \ell } } \langle \theta ^ { * } , b - a \rangle \leq 2 ^ { - \ell + 1 } \right\} }$
9: $\ell \leftarrow \ell + 1$
10: end while
</div>

Define the partition:

$P _ { 1 } = \{ t \in [ 1 , T ] \mid \Delta _ { a _ { t } } \in ( 1 , \infty ) \} .$

$\begin{array} { l } { P _ { L } = \{ t \in [ 1 , T ] \mid \Delta _ { a _ { t } } \in [ 0 , 2 ^ { - L + 2 } ) \} . } \\ \end{array}$

• F $\begin{array} { l } { \operatorname { o r } \ell \in [ 2 , L - 1 ] , \mathit { P } _ { \ell } = \{ t \in [ 1 , T ] \mid \Delta _ { a _ { t } } \in [ 2 ^ { - \ell + 1 } , 2 ^ { - \ell + 2 } ) \} } \\ \end{array}$

**Lemma G.5.** For any $\ell \in [ 1 , L - 1 ] ,$ , there exists a constant $c _ { 5 } = 2$ such that:

$$
| P _ { \ell } | \leq c _ { 5 } \beta _ { T } d \operatorname { l o g } T \cdot 4 ^ { \ell } .
$$

Proof. Assume for contradiction that for some $\ell \in [ 1 , L - 1 ] , | P _ { \ell } | > c _ { 5 } \beta _ { T } d \operatorname { l o g } T \cdot 4 ^ { \ell }$

By Lemma G.4, for all $t \in P _ { \ell }$

$$
\| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } \geq \frac { \Delta _ { a _ { t } } } { 2 \sqrt { \beta _ { t } } } \geq \frac { 2 ^ { - \ell + 1 } } { 2 \sqrt { \beta _ { T } } } = \frac { 2 ^ { - \ell } } { \sqrt { \beta _ { T } } } .
$$

Then:

$$
\begin{aligned} { \sum _ { t = 1 } ^ { T } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ^ { 2 } } & { { } > | P _ { \ell } | \cdot \left( \frac { 2 ^ { - \ell } } { \sqrt { \beta _ { T } } } \right) ^ { 2 } } \\ { } & { { } > c _ { 5 } \beta _ { T } d \operatorname { l o g } T \cdot 4 ^ { \ell } \cdot \frac { 4 ^ { - \ell } } { \beta _ { T } } } \\ { } & { { } = c _ { 5 } d \operatorname { l o g } T . } \\ \end{aligned}
$$

With $c _ { 5 } = 2$ , this gives:

$$
\sum _ { t = 1 } ^ { T } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ^ { 2 } > 2 d \operatorname { l o g } T .
$$

which contradicts Lemma B.4. Hence, the assumption is false and the result holds.

**Lemma G.6.** There exists a constant $c _ { 6 } = 4 / 3$ such that:

$$
T < c _ { 6 } d \cdot 4 ^ { L } \quad { a n d } \quad T > 0 . 2 5 d \cdot 4 ^ { L } .
$$

Proof. From the definition of L:

$$
T \leq \sum _ { \ell = 1 } ^ { L } d \cdot 4 ^ { \ell } \leq c _ { 6 } d \cdot 4 ^ { L } .
$$

The lower-bound is obvious:

$$
T > \sum _ { \ell = 1 } ^ { L - 1 } d \cdot 4 ^ { \ell } \geq 0 . 2 5 d \cdot 4 ^ { L } .
$$

**Lemma G.7.** There exists a constant $c _ { 7 }$ such that:

$$
\hat { V } \preceq c _ { 7 } \beta _ { T } d \operatorname { l o g } T \cdot V ^ { * } .
$$

Proof. In the proof below, we apply Lemma 1 to the (possibly approximate) G-optimal design guaranteed. The ε-approximation only affects the constants by a factor $( 1 \pm \varepsilon )$ , which we absorb into the hidden constants.

Define $\textstyle V _ { P _ { \ell } } = \sum _ { t \in P _ { \ell } } a _ { t } a _ { t } ^ { \top }$ , then $\begin{array} { r } { V = I + \sum _ { \ell = 1 } ^ { L } V _ { P _ { \ell } } } \end{array}$

For any $\ell \in [ 1 , L ]$ , since $\{ a _ { t } \mid t \in P _ { \ell } \} \subseteq A _ { l }$ , by Lemma B.2:

$$
\frac { V _ { P _ { \ell } } } { | P _ { \ell } | } \preceq \frac { d V _ { \ell } ^ { * } } { d \cdot 4 ^ { \ell } } = \frac { V _ { \ell } ^ { * } } { 4 ^ { \ell } } .
$$

Thus:

$$
V _ { P _ { \ell } } \preceq \frac { | P _ { \ell } | V _ { \ell } ^ { * } } { 4 ^ { \ell } } .
$$

For $\ell \in [ 1 , L - 1 ]$ , by Lemma G.5:

$$
V _ { P _ { \ell } } \preceq \frac { c _ { 5 } \beta _ { T } d \operatorname { l o g } T \cdot 4 ^ { \ell } V _ { \ell } ^ { * } } { 4 ^ { \ell } } = c _ { 5 } \beta _ { T } d \operatorname { l o g } T \cdot V _ { \ell } ^ { * } .
$$

For $\ell = L .$ , by Lemma G.6:

$$
V _ { P _ { L } } \preceq \frac { T V _ { L } ^ { * } } { 4 ^ { L } } \preceq \frac { c _ { 6 } d \cdot 4 ^ { L } V _ { L } ^ { * } } { 4 ^ { L } } \preceq c _ { 6 } d \cdot V _ { L } ^ { * } .
$$

Let $\begin{array} { l } { c _ { 7 } = \operatorname* { m a x } \left\{ c _ { 5 } , \frac { c _ { 6 } } { \beta _ { T } \operatorname { l o g } T } \right\} } \\ \end{array}$ . Then for all $\ell \in [ 1 , L ]$

$$
V _ { P _ { \ell } } \preceq c _ { 7 } \beta _ { T } d \operatorname { l o g } T \cdot V _ { \ell } ^ { * } .
$$

Summing over ℓ:

$$
\begin{aligned} { \hat { V } } & { { } = I + \sum _ { \ell = 1 } ^ { L } V _ { P _ { \ell } } } \\ { } & { { } \preceq I + c _ { 7 } \beta _ { T } d \operatorname { l o g } T \cdot \sum _ { \ell = 1 } ^ { L } V _ { \ell } ^ { * } } \\ { } & { { } \preceq c _ { 7 } \beta _ { T } d \operatorname { l o g } T \cdot V ^ { * } . } \\ \end{aligned}
$$

**Lemma G.8.** For any symmetric positive definite matrix $V \in \mathbb { R } ^ { d \times d }$ and nonzero vector $a \in \mathbb { R } ^ { d } .$

$$
V \succeq \frac { a a ^ { \top } } { a ^ { \top } V ^ { - 1 } a }
$$

Proof. For any $x \in \mathbb { R } ^ { d }$

$$
x ^ { \top } V x - x ^ { \top } \frac { a a ^ { \top } } { a ^ { \top } V ^ { - 1 } a } x = x ^ { \top } V x - \frac { ( a ^ { \top } x ) ^ { 2 } } { a ^ { \top } V ^ { - 1 } a } .
$$

By the Cauchy-Schwarz inequality for positive definite matrices:

$$
( a ^ { \top } x ) ^ { 2 } \leq ( x ^ { \top } V x ) ( a ^ { \top } V ^ { - 1 } a ) .
$$

Thus:

$$
x ^ { \top } V x - \frac { ( a ^ { \top } x ) ^ { 2 } } { a ^ { \top } V ^ { - 1 } a } \geq 0 .
$$

which completes the proof.

**Lemma G.9.** There exists a constant $c _ { 8 }$ such that for all $\ell \in [ 1 , L ]$ and $a \in P _ { \ell } .$

$$
a ^ { \top } \hat { V } ^ { - 1 } a \leq c _ { 8 } d \operatorname { l o g } ^ { 2 } T \cdot 4 ^ { - \ell } .
$$

Proof. For $\ell = 1$

$$
a ^ { \top } \hat { V } ^ { - 1 } a \leq a ^ { \top } I ^ { - 1 } a = a ^ { \top } a \leq 1 < c _ { 8 } d \operatorname { l o g } ^ { 2 } T \cdot 4 ^ { - 1 } .
$$

For $\ell \in [ 2 , L ]$ and $a \in P _ { \ell }$

**Case 1:** $\mathbf { I f } \; \Delta _ { a } > \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } }$ , by Lemma G.3:

$$
\| a \| _ { \hat { V } ^ { - 1 } } \leq c _ { 4 } \Delta _ { a } < c _ { 4 } \cdot 2 ^ { - \ell + 2 } .
$$

Thus:

$$
a ^ { \top } \hat { V } ^ { - 1 } a \leq 1 6 c _ { 4 } ^ { 2 } \cdot 4 ^ { - \ell } .
$$

**Case 2:** If $\Delta _ { a } \leq \frac { 2 C _ { R } d \operatorname { l o g } T } { \sqrt { T } }$ , by Lemma G.2:

$$
\| a \| _ { \hat { V } ^ { - 1 } } \leq \frac { c _ { 2 } d \operatorname { l o g } T } { \sqrt { T } } .
$$

By Lemma G.6, $T >$ 4d log $k \cdot 4 ^ { L }$ , so:

$$
a ^ { \top } \hat { V } ^ { - 1 } a \leq \frac { c _ { 2 } ^ { 2 } d ^ { 2 } \operatorname { l o g } ^ { 2 } T } { T } < \frac { c _ { 2 } ^ { 2 } d ^ { 2 } \operatorname { l o g } ^ { 2 } T } { 4 d \operatorname { l o g } k \cdot 4 ^ { L } } \leq c _ { 2 } ^ { 2 } d \operatorname { l o g } ^ { 2 } T \cdot 4 ^ { - \ell } .
$$

Taking c<sub>8</sub> = max $\left\{ c _ { 2 } ^ { 2 } , \frac { 1 6 c _ { 4 } ^ { 2 } } { d \log ^ { 2 } T } \right\}$ completes the proof.

**Lemma G.10.** There exists a constant $c _ { 9 } = 2 c _ { 8 }$ such that:

$$
\hat { V } \succeq \frac { 1 } { c _ { 9 } d ^ { 4 } L \operatorname { l o g } ^ { 2 } T } V ^ { * } .
$$

Proof. For any $\ell \in [ 1 , L ]$ and $a \in \operatorname { S u p p } ( \pi _ { l } )$ , by Lemma G.8:

$$
\hat { V } \succeq \frac { a a ^ { \top } } { a ^ { \top } \hat { V } ^ { - 1 } a } .
$$

By Lemma G.9:

Thus:

$$
a ^ { \top } \hat { V } ^ { - 1 } a \leq c _ { 8 } d \operatorname { l o g } ^ { 2 } T \cdot 4 ^ { - \ell } .
$$

$$
a a ^ { \top } \preceq c _ { 8 } d \operatorname { l o g } ^ { 2 } T \cdot 4 ^ { - \ell } \cdot \hat { V } .
$$

The noiseless covariance matrix is:

$$
V _ { \ell } ^ { * } = \sum _ { a \in \operatorname { S u p p } ( \pi _ { l } ) } d \cdot 4 ^ { \ell } \cdot a a ^ { \top } .
$$

Since $| \mathrm { S u p p } ( \pi _ { l } ) | = O ( d )$ by Carathéodory’s theorem:

$$
V _ { \ell } ^ { * } \preceq O ( d ) \cdot d \cdot 4 ^ { \ell } \cdot c _ { 8 } d \operatorname { l o g } ^ { 2 } T \cdot 4 ^ { - \ell } \hat { V } \preceq O ( d ^ { 3 } \operatorname { l o g } ^ { 2 } T ) \hat { V } .
$$

Summing over $\ell ;$

$$
V ^ { * } = \sum _ { \ell = 1 } ^ { L } V _ { \ell } ^ { * } \preceq O ( d ^ { 3 } L \operatorname { l o g } ^ { 2 } T ) \cdot V .
$$

## G.1 Proof of Theorem 6.1

Proof. $\forall t \in [ 1 , T ]$ , By lemma G.1, with probability at least $1 - \delta _ { \mathsf { U C B } }$

$$
\begin{aligned} { a _ { t } ^ { T } \hat { \theta } _ { t - 1 } \in [ a _ { t } ^ { T } \theta ^ { * } - \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } , a _ { t } ^ { T } \theta ^ { * } + \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } ] } \\ \end{aligned}
$$

Similar to the proof of theorem 5.1, we have:

$$
a _ { t } ^ { T } \theta ^ { * } \in [ \mu - 2 \sqrt { \beta _ { t } } \| a \| _ { V _ { t - 1 } ^ { - 1 } } - \kappa , \mu ]
$$

Thus, by setting $C = O ( \sqrt { \beta _ { T } } )$ in algorithm $5 , \theta ^ { * }$ is a feasible solution.

Let $\Delta : = \hat { \theta } - \theta ^ { * }$

Under $C = O ( \sqrt { \beta _ { T } } )$ , we have:

$$
\Delta ^ { \top } \hat { V } \Delta = \sum _ { t = 1 } ^ { T } \langle \Delta , a _ { t } \rangle ^ { 2 }
$$

From the UCB algorithm, we know:

$$
\langle \Delta , a _ { t } \rangle \leq 2 \sqrt { \beta _ { T } } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } + \kappa
$$

Thus:

$$
\Delta ^ { \top } \hat { V } \Delta \leq \sum _ { t = 1 } ^ { T } ( 2 \sqrt { \beta _ { T } } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } + \kappa ) ^ { 2 } .
$$

Using Lemma B.4:

$$
\sum _ { t = 1 } ^ { T } ( 2 \sqrt { \beta _ { T } } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ) ^ { 2 } = 4 \beta _ { T } \sum _ { t = 1 } ^ { T } \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } } ^ { 2 } \leq 8 \beta _ { T } d \operatorname { l o g } T .
$$

Thus:

$$
\Delta ^ { \top } \hat { V } \Delta \leq \left( \sqrt { 8 \beta _ { T } d \operatorname { l o g } T } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } = O \left( \left( \sqrt { d ^ { 2 } \operatorname { l o g } ^ { 2 } T \operatorname { l o g } \left( \frac { 1 } { \delta _ { \mathsf { U C B } } } \right) } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } \right)
$$

For any $a \in A ,$ , by Cauchy-Schwarz:

$$
\langle \Delta , a \rangle \leq \| \Delta \| _ { \hat { V } } \cdot \| a \| _ { V ^ { - 1 } } = O \left( \sqrt { d ^ { 2 } \operatorname { l o g } ^ { 2 } T \operatorname { l o g } \left( \frac { 1 } { \delta _ { \mathsf { U C B } } } \right) } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \| a \| _ { \hat { V } ^ { - 1 } }
$$

## G.2 Proof of Theorem 6.2

Set $\nu = 1 - { \frac { 1 } { 1 + c } }$ in Lemma G.1

Proof. By Lemma G.7:

$$
\overline { { V } } \preceq ( 1 - \delta _ { \mathsf { U C B } } ) c _ { 7 } \beta _ { T } d \operatorname { l o g } T \cdot V ^ { * } + \delta _ { \mathsf { U C B } } ( T + 1 ) I
$$

By Lemma G.10, with probability at least $1 - \delta _ { \mathrm { { L } } }$ <sub>CB</sub>:

$$
\hat { V } \succeq \frac { 1 } { c _ { 9 } d ^ { 3 } L \operatorname { l o g } ^ { 2 } T } V ^ { * }
$$

Combining these inequalities and noting that $V ^ { * } \succeq I$ and $L = O ( \log T )$

$$
\overline { { V } } \preceq O \left( d ^ { 5 } \operatorname { l o g } ^ { 5 } T \operatorname { l o g } \left( \frac { 1 } { \delta _ { \mathsf { U C B } } } \right) \right) \hat { V } .
$$

## G.3 Proof of Theorem 6.3

Proof. Set C such that the algorithm has a feasible solution.

Let $\Delta : = \hat { \theta } - \theta ^ { * }$

We have:

$$
\begin{aligned} { \Delta ^ { \top } \hat { V } \Delta } & { { } \leq \| \Delta \| _ { 2 } ^ { 2 } + \sum _ { t = 1 } ^ { T } \left( C \sqrt { d } \| a \| _ { V _ { t - 1 } ^ { - 1 } } + C \sqrt { \frac { d ^ { 2 } } { t } } + \kappa \right) ^ { 2 } } \\ { } & { { } \leq 4 d + \left( \sqrt { \sum _ { t = 1 } ^ { T } C ^ { 2 } d \| a \| _ { V _ { t - 1 } ^ { - 1 } } } + \sqrt { \sum _ { t = 1 } ^ { T } \frac { C ^ { 2 } d ^ { 2 } } { t } } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } } \\ { } & { { } = O \left( \left( \sqrt { C ^ { 2 } d ^ { 2 } \operatorname { l o g } T } + \sqrt { T \kappa ^ { 2 } } \right) ^ { 2 } \right) } \\ \end{aligned}
$$

By Cauchy-Schwarz, we have:

$$
\langle \Delta , a \rangle \leq \| \Delta \| _ { \hat { V } } \cdot \| a \| _ { \hat { V } ^ { - 1 } } = O \left( \sqrt { C ^ { 2 } d ^ { 2 } \operatorname { l o g } T } + \sqrt { T \kappa ^ { 2 } } \right) \cdot \| a \| _ { \hat { V } ^ { - 1 } }
$$

By the proof of Theorem 5.3 and Theorem 6.1, we have:

1. As for phased elimination, $C = O ( \sqrt { \log ( L / \delta _ { \mathsf { P E } } ) } )$

2. As for LinUCB, $C = O ( \sqrt { \beta _ { T } } )$

Substituting them separately we immediately complete the proof.

## H Additional Analysis and Experiments

## H.1 Structural conditions and scope

Suppose the observed action history yields a selected-action certificate $a _ { t } ^ { \top } \theta ^ { * } \geq \mu ^ { * } - f _ { t } ( a _ { 1 } , \ldots , a _ { t } )$ It gives the linear constraints $\mu - \kappa - f _ { t } ( a _ { 1 } , \ldots , a _ { t } ) \leq a _ { t } ^ { \top } \theta ^ { * } \leq \mu$ The construction is to derive these observable certificates, impose them as LP constraints, and establish a covariance comparison relating empirical prediction bounds to the expected-covariance lower-bound benchmark. These are sufficient structural conditions, not a necessary-and-sufficient characterization. No-regret alone is insufficient: explore-then-commit’s predetermined exploration and repeated empirical-best action do not expose the quantitative reward certificates.

## H.2 Hyperparameters

For fixed $k > 1$ , consistently replace PE accuracy $2 ^ { - \ell } \; \mathrm { { \sf b y } } \; k ^ { - \ell } ,$ and rescale confidence thresholds and sample counts:

$$
n _ { \ell } ( a ) = \Theta _ { k } \bigg ( d \pi _ { \ell } ( a ) k ^ { 2 \ell } \left( d + \operatorname { l o g } \frac { \ell ( \ell + 1 ) } { \delta _ { \mathsf { P E } } } \right) \bigg ) \: .
$$

The phase-length calculation gives $\begin{array} { r } { k ^ { - \ell _ { t } } = O _ { k } ( d \sqrt { \log ( L / \delta _ { \mathsf { P E } } ) / t } ) } \end{array}$ . Thus the unchanged time width in Algorithms 4 and 6 absorbs k into C. For LinUCB, a valid coefficient satisfying $\sqrt { \widetilde { \beta } _ { t } } \leq c \sqrt { \beta _ { t } }$ for ea fixed c is likewise absorbed into C. Consistent confidence and sample-count rescaling is required; arbitrary schedule changes are not covered.

## H.3 Downstream decisions

Let $a ^ { * } \in \operatorname { a r g } \operatorname { m a x } _ { a } a ^ { \top } \theta ^ { * }$ and $\hat { a } \in \operatorname { a r g } \operatorname { m a x } _ { a } a ^ { \top } \hat { \theta }$ . If a simultaneous event gives $| a ^ { \top } ( \hat { \theta } - \theta ^ { * } ) | \leq \epsilon ( a )$ for all $a \in \mathcal { A }$ , then adding and subtracting estimated rewards gives

$$
( a ^ { * } - \hat { a } ) ^ { \top } \theta ^ { * } \leq \epsilon ( a ^ { * } ) + \epsilon ( \hat { a } ) .
$$

Removing the two action-dependent covariance norms requires coverage. Alternatively, return the last PE action, $a _ { T }$ , or the LinUCB action minimizing $u _ { t } = \| a _ { t } \| _ { V _ { t - 1 } ^ { - 1 } }$ . Their confidence-event gaps are at most $8   2 ^ { - \ell _ { T } }$ and $2 \sqrt { 2 \beta _ { T } d \operatorname { l o g } ( 1 + T / d ) / T }$ , respectively. At failure probability $1 / T$ , these have orders $O ( d \sqrt { \log T / T } )$ and $O ( d \log T / { \sqrt { T } } )$ . Neither contains $\kappa ,$ since both follow from forward certificates.

## H.4 Certificate violations

Suppose all failed certificates lie in an unknown set B of size at most $m .$ Enumerate deletion sets $S$ with $| S | \leq m$ , solve each resulting scale LP, and choose the smallest scale. The candidate $S = B$ is feasible at $C _ { 0 }$ , so $\hat { C } \leq C _ { 0 } .$ . For $G = [ T ] \backslash ( B \cup { \hat { S } } )$ , retained constraints give $| a _ { t } ^ { \top } ( \hat { \theta }   -   \theta ^ { * } ) | \leq C _ { 0 } w _ { t }   +   \kappa$ At most 2m unit-norm actions were removed, hence

$$
\hat { V } \preceq ( 1 + 2 m ) \hat { V } _ { G } , \qquad \| a \| _ { \hat { V } _ { G } ^ { - 1 } } \leq \sqrt { 1 + 2 m } \| a \| _ { \hat { V } ^ { - 1 } } .
$$

The deletion argument changes the original covariance rate by this constant factor for fixed $m ,$ at a cost of $O ( T ^ { m } )$ LPs. An intervention invalidating arbitrarily many later certificates is not covered.

## H.5 Metrics and dimension dependence

Guha et al.’s relative Euclidean guarantee uses suitably placed near-optimal actions in prescribed directions, forming a well-conditioned design. Finite, sparse, lower-dimensional, or irregular sets need not meet it. For a redundant representation, take $\widetilde { a } = ( a , 1 , 1 ) / \sqrt { 3 }$ and parameters $\sqrt { 3 } ( \theta , 0 , 0 )$ and $\sqrt { 3 } ( \theta , b , - b )$ , with small nonzero $\theta ,$ e b satisfying the original bound. They give identical rewards and exact optimal values but different parameters. Every estimator therefore satisfies

$$
\operatorname* { m a x } _ { j = 0 , 1 } \mathbb { E } _ { j } \frac { \| \hat { \theta } - \widetilde { \theta } _ { j } \| _ { 2 } } { \| \widetilde { \theta } _ { j } \| _ { 2 } } \geq \frac { \sqrt { 6 } b } { \| \widetilde { \theta } _ { 0 } \| _ { 2 } + \| \widetilde { \theta } _ { 1 } \| _ { 2 } } > 0 .
$$

This does not contradict the stronger geometric assumptions of Guha et al. [2024]. Dimension factors arise from both inverse estimation and covariance comparison and multiply in the final rate; elliptical potential itself contributes a factor d. Dimension-optimality is not claimed.

## H.6 Reward-observing and action-only learning

Let $E _ { \mathrm { f u l l } } ( a )$ and $E _ { \mathrm { a c t } } ( a )$ denote the optimal local-minimax errors with rewards revealed and hidden, respectively. For $\kappa = 0$ , the comparison takes the form

$$
c \| a \| _ { \overline { { V } } ^ { - 1 } } \leq E _ { \operatorname { f u l l } } ( a ) \leq E _ { \operatorname { a c t } } ( a ) \leq \operatorname { p o l y } ( d , \operatorname { l o g } T ) \| a \| _ { \overline { { V } } ^ { - 1 } } .
$$

The lower bound also holds with revealed rewards and is a statistical benchmark, rather than a strict forward/inverse separation. Whether hiding rewards incurs an unavoidable additional gap for these structured demonstrators remains open.

## I Additional Experimental Details

All experiments were run on standard CPU resources; no GPU was required. We did not use specialized hardware.

## I.1 Modified Version of Algorithm 3

In our main Phased Elimination experiments, we use a modified version of Algorithm 3. This version keeps the phase labels $\ell _ { t }$ used in Algorithm 3, but replaces the fixed constant in the constraint width by an adaptively chosen global scaling parameter. Concretely, we solve the following LP.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 9 Modified Version of Algorithm 3
1: Input: sequence of actions executed by the demonstrator $( a _ { 1 } , a _ { 2 } , \ldots , a _ { T } )$ , phase labels
$( \bar { \ell _ { 1 } , \ell _ { 2 } , \ldots , \ell _ { T } } ) , \mu \in [ \mu ^ { * } , \mu ^ { * } + \kappa ]$
2: Solve the LP
$( \hat { \theta } , \hat { C } ) \in \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \theta \in \mathbb { R } ^ { d } , C \geq 0 } C \quad \operatorname { s . t . } \quad \mu - C 2 ^ { - \ell _ { t } } - \kappa \leq \theta ^ { \top } a _ { t } \leq \mu , \; \forall t \in [ T ] .$
3: return ˆθ.
</div>

Compared with the standard version of Algorithm 3, the modified version uses the same phasedependent structure but learns the tightest feasible scale parameter $\hat { C }$ from the observed action sequence. On the high-probability event used in the proof of Theorem 5.1, the standard fixed-constant constraints are feasible. Therefore, the modified version returns constraints that are no looser than the standard fixed-constant implementation.

## I.2 Comparison for the Modified Version

Figure 4 gives explicitly labeled standard and modified Algorithm 3 curves in the $d   =   8 ,   p   =   2$ setting. They are evaluated on a single noiseless trajectory with exact $\mu ;$ the standard LP fixes $C = { \bar { 8 } } ,$ and the modified LP minimizes $C \geq 0$ . Both use $\dot { \theta \in \mathbb { R } ^ { d } }$ and all observed phase constraints. The 14 LPs use HiGHS with feasibility tolerances $1 0 ^ { - 9 }$ ; no uncertainty interval is claimed for this single trajectory.

![](images/page_32_chart_4.jpg)

Figure 4: Standard and modified Algorithm $^ { 3 , }$ evaluated on the same $d = 8 , p = 2$ trajectory.

## I.3 Algorithm Implementation Details

For our experimental evaluation, we implemented the algorithms as follows.

**Standard version of Algorithm 3.** The standard version of Algorithm 3 is implemented exactly as described in the main text, using the phase-dependent constraints with the fixed constant appearing in Algorithm 3.

**Modified version of Algorithm 3.** The modified version of Algorithm 3 is implemented as described in Algorithm 9. This is the version of Algorithm 3 used in the main Phased Elimination experiments.

**Algorithm 4.** Algorithm 4 is implemented exactly as described in the main text. In particular, it does not require the phase labels $\ell _ { t }$ and instead uses the time-dependent width $\sqrt { d ^ { 2 } / t }$

**Algorithm 6.** Algorithm 6 is implemented exactly as described in the main text. We use it for the LinUCB experiments reported in Figure 2.

**Baseline Algorithm.** The baseline algorithm is implemented using the publicly available code released by Guha et al. [2024]. We use their implementation without modifications.

All algorithms are evaluated under identical experimental conditions.

## I.4 Semi-Synthetic Data Generation

Our semi-synthetic experiments follow the methodology described in Section 7 of the main text, with additional implementation details provided here.

**Datasets.** We used two real-world datasets:

• **MovieLens 25M** [Lam and Herlocker, 2006, Harper and Konstan, 2015]: contains 25 million ratings from 162,000 users on 62,000 movies.

• **Amazon Reviews Digital Music** [Hou et al., 2024]: contains reviews and ratings for digital music products from the Amazon platform.

**Data Processing.** We randomly sampled u = 6,000 users and m = 4,000 items from each dataset, along with their associated ratings. For users with multiple ratings on the same item, we averaged their ratings per item.

**Matrix Factorization.** We performed matrix factorization using Alternating Least Squares (ALS) with regularization parameter $\lambda   =   0 . 0 1$ and $d   =   8$ latent factors. The optimization ran for 20 iterations or until convergence with tolerance $1 0 ^ { - 4 }$ . This produced a user embedding matrix $U \in$ $\mathbb { R } ^ { u \times d }$ and an item embedding matrix $M \in \mathbb { R } ^ { m \times d }$

**Bandit Simulation.** For each trial, we randomly selected a user embedding $U _ { i }$ as the true parameter $\theta ^ { * }$ . The item embedding matrix M served as the action set. We ran each algorithm for $L = 8   \mathrm { { \tt p h a s e s } }$ with rewards generated as

$$
\begin{aligned} { r _ { t } = \langle \theta ^ { * } , a _ { t } \rangle + \epsilon _ { t } , \qquad \epsilon _ { t } \sim \mathcal { N } ( 0 , 0 . 0 2 ) . } \\ \end{aligned}
$$

**Evaluation.** We repeated this process for 100 randomly selected users and averaged the relative error

$$
\| \widehat { \boldsymbol { \theta } } - \boldsymbol { \theta } ^ { * } \| _ { 2 } / \| \boldsymbol { \theta } ^ { * } \| _ { 2 }
$$

at the final round of the last phase. The results, presented in Figure 1g–h of the main text, show that our proposed algorithms outperform the baseline.

Both datasets are publicly available research datasets. We use them only to construct semi-synthetic bandit instances and do not attempt to identify users or recover sensitive attributes. We follow the corresponding dataset terms of use.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

## Answer: [Yes]

Justification: The abstract and introduction state the paper’s main contributions: an LP-based inverse estimator, guarantees for Phased Elimination and LinUCB demonstrators, and empirical validation. The scope is restricted to stochastic linear bandits and demonstrations generated by these structured bandit algorithms.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The paper discusses several limitations, including the need for an approximate optimal reward value, the restriction to structured demonstrators such as Phased Elimination and LinUCB, and future extensions to other demonstrators such as Thompson sampling and nonlinear settings.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes]

Justification: The stochastic linear bandit model, demonstrator algorithms, and inverse learner’s observations are specified in Section 3. The main theoretical results are stated in the main text, and the full proofs are provided in the appendices.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

## Answer: [Yes]

Justification: Section 7 and Appendix I describe the experimental setup, including the construction of synthetic action sets, the semi-synthetic data generation procedure, the compared algorithms, the evaluation metric, and the number of trials.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

## Answer: [Yes]

Justification: We provide code in the supplementary material, including implementations of the proposed LP estimators, scripts for generating synthetic and semi-synthetic demonstrations, and plotting scripts for reproducing the main experimental figures. The datasets used in the semi-synthetic experiments are publicly available and cited in the paper; raw datasets are not redistributed.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

## Answer: [Yes]

Justification: Section 7 and Appendix I specify the synthetic action sets, dimensions, number of trials, maximum phase, compared algorithms, semi-synthetic data processing, matrix factorization method, latent dimension, regularization parameter, and evaluation metric.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

## Answer: [Yes]

Justification: The experiments are repeated over independent trials or randomly selected users, and the plots report averaged relative errors with shaded regions indicating variability across runs. The number of repetitions is stated in Section 7 and Appendix I.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

## Answer: [Yes]

Justification: The experiments require only standard CPU resources and no GPU; details are provided in Appendix I.

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

## Answer: [Yes]

Justification: We have reviewed the NeurIPS Code of Ethics and believe the research conforms to it. The paper is primarily theoretical and uses existing public datasets only to construct semi-synthetic experiments.

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

## Answer: [Yes]

Justification: The paper discusses an audit motivation in which inverse reward estimation can help understand or diagnose deployed bandit systems. The same techniques could also be misused to infer proprietary reward signals from observed actions, so the paper restricts its claims to the stated observation model and structured demonstrators.

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

## Answer: [N/A]

Justification: The paper does not release high-risk models, pretrained generative models, or scraped datasets. The experiments use existing public datasets only for semi-synthetic evaluation.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

## Answer: [Yes]

Justification: We cite the original sources for the MovieLens 25M dataset, the Amazon Reviews dataset, and the baseline method of Guha et al. [Guha et al., 2024]. We use these assets only for research experiments, do not redistribute the raw datasets, and follow the corresponding terms of use.

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

## Answer: [N/A]

Justification: The paper does not introduce new datasets, pretrained models, or benchmark assets. The proposed estimators are fully specified in the paper and appendices.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

## Answer: [N/A]

Justification: The paper does not involve crowdsourcing or new research with human subjects. The semi-synthetic experiments use existing public datasets.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

## Answer: [N/A]

Justification: The paper does not conduct new human-subject research and does not collect new user data. Therefore, IRB approval or equivalent review is not applicable.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [N/A]

Justification: The core method development, theory, and experiments do not involve LLMs as an important, original, or non-standard component. Any use of writing or editing assistance does not affect the scientific methodology, experiments, or claims.