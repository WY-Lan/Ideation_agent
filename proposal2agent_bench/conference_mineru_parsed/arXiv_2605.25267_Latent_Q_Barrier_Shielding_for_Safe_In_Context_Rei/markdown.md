# Latent Q-Barrier Shielding for Safe In-Context Reinforcement Learning

**Minjae Kwon**<sup>∗†</sup> University of Virginia mjkwon@virginia.edu

**Amir Moeini**∗† University of Virginia amoeini@virginia.edu

**Shangtong Zhang** University of Virginia shangtong@virginia.edu

**Lu Feng** University of Virginia lu.feng@virginia.edu

## Abstract

Safe in-context reinforcement learning (ICRL) adapts online from interaction history without test-time parameter updates while controlling episode cost under a safety budget. Under out-of-distribution (OOD) deployment shifts, pretraining-only safe ICRL can give poor reward-safety tradeoffs because the remaining budget affects behavior only through frozen policy conditioning, not an explicit actionlevel check against predicted future cost. We propose a latent Q-Barrier shield that learns a context representation, latent dynamics, and an ensemble cost critic before deployment. Without parameter updates, the shield infers context from history and filters or softly reweights candidate actions using the remaining budget and predicted future cost. We prove a conditional one-step barrier-margin bound over realized candidate sets, with explicit Bellman and latent-prediction error terms. Across five safe ICRL benchmarks, the shield improves deployment-time rewardsafety tradeoffs over a strong safe-ICRL baseline: after a short context window, it achieves higher return in four of five benchmarks while matching or lowering average episode cost in all five. Code is available at $\mathrm { q } _ { 1 }$ [-barrier](https://github.com/kmj1122/q-barrier).

## 1 Introduction

Reinforcement learning (RL) [57] agents deployed in the real world must manage safety constraints such as resource limits, physical damage, or constraint violations during deployment. Constrained Markov decision processes (CMDPs) [4] formalize this requirement by assigning each transition both a reward and a cost and constraining expected cumulative cost under a user-specified budget. Most safe RL methods enforce this constraint during training, for example through Lagrangian penalties or constrained policy optimization [1, 47]. However, training-time constraint satisfaction need not generalize under deployment shifts, as demonstrated by safety violations on unseen simulated patients in diabetes control [32].

In-context reinforcement learning (ICRL) provides a different adaptation mechanism: a pretrained agent adapts to new tasks at test time without parameter updates by conditioning its policy on an expanding interaction history [14, 67, 34, 55, 43, 37]. Recent work extends this idea to safe ICRL. In particular, Moeini et al. [41] formulate safe ICRL as a constrained problem across test episodes and propose SCARED, a Lagrangian pretraining method whose fixed-point analysis characterizes budget-respecting policies under its assumptions.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">1∗ Equal contribution.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">2† Corresponding authors.</span></small>

However, existing safe ICRL methods, such as SCARED, mainly encode safety through pretraining objectives or cost-conditioning, rather than through an explicit action-level check against the remaining budget. A frozen ICRL policy may still assign probability to actions whose predicted future cost exceeds the remaining budget, especially in generalization settings where the task and safety structure must be inferred from context. We add a budget-aware shielding layer that evaluates candidate actions against the remaining budget using a latent cost barrier and a pessimistic cost-to-go critic. The shield then filters or softly reweights the policy distribution without deployment-time parameter updates, turning learned safety preferences into an explicit action-level check.

This motivates the central question of the paper: can a learned barrier improve a frozen safe-ICRL policy’s reward-safety tradeoff by turning the remaining budget into an explicit action-selection constraint? We answer this question through a Q-Barrier shielding method, a margin-based analysis, and empirical evaluation on deployment generalization tasks. In summary, our contributions are:

• **Barrier-based runtime shielding for safe ICRL deployment.** We introduce a deployment-time shield that reweights a frozen policy using the remaining safety budget and a learned cost-to-go estimate. The shield uses latent representations, latent dynamics, and an ensemble cost critic learned during training, with all parameters fixed at deployment.

• **Conditional barrier-margin bound.** We prove that for any selected action, the next-step latentbudget margin is lower-bounded by the current margin minus the critic’s Bellman upper-bound error and a latent-prediction error term.

• **Improved in-context adaptation reward-safety tradeoffs.** Q-Barrier improves early return and lowers cost after a short context window in four of five benchmarks, with one environment showing a conservative lower-cost/lower-return tradeoff. In budget sweeps, it achieves the highest cumulative return in four of five environments and satisfies the budget across most levels, with violations mostly occurring at near-zero budgets, where even small costs can exceed the budget.

## 2 Background

**Markov Decision Processes.** We model the interaction with an environment as a finite-horizon Markov decision process (MDP [45]). An MDP is defined by a state space $\mathcal { S } ,$ an action space A, a reward function $r : \mathcal { S } \times \mathcal { A } \rightarrow \mathbb { R }$ , a transition kernel $p ( \cdot \mid s , a )$ , where for each state-action pair $( s , a )$ $p ( \cdot \mid s , a )$ denotes a probability distribution over next states in $\mathcal { S } ,$ an initial state distribution p<sub>0</sub> over $\mathcal { S } ,$ and a horizon length T. We denote by $T _ { k }$ the terminal timestep of episode k. An agent follows a stochastic policy $\pi ,$ modeled as a Markov kernel from states to actions: for each $s \in \mathcal { S } ,   \pi ( \cdot \mid s )$ is a probability distribution over $\mathcal { A } .$ When A is discrete, $\pi ( a \mid s )$ denotes the probability mass of action a. When A is continuous, $\pi ( a \mid s )$ denotes the action density, when it exists, which integrates to one. After starting from $S _ { 0 } \sim p _ { 0 }$ at time step t, the agent samples $A _ { t } \sim \pi ( \cdot | S _ { t } )$ , observes reward $R _ { t + 1 } \doteq r ( \widetilde { S _ { t } , A _ { t } } )$ , and transitions to $S _ { t + 1 } \sim p ( \cdot \mid S _ { t } , A _ { t } )$ . We use k to index episodes and t to index time steps within an episode. For any episode τ , we define its return as $\begin{array} { r } { G ( \tau ) \doteq \sum _ { t = 1 } ^ { T } R _ { t } } \end{array}$ The performance of a policy π is measured by the expected total rewards $J ( \pi ) \doteq \mathbb { E } _ { \tau \sim \pi } [ G \overline { { ( \tau } } \breve { ) } ]$

**Constrained Markov Decision Processes.** In addition to the reward function r, CMDPs [4] involve a cost function $c : \mathcal { S } \times \mathcal { A } \rightarrow \mathbb { R } ^ { + }$ with an associated user-given budget δ. At each time step t, after taking an action $A _ { t }$ at a state $S _ { t } ,$ , the agent receives a cost $C _ { t + 1 } \doteq c ( S _ { t } , A _ { t } )$ . An episode in a CMDP therefore becomes $\tau = ( S _ { 0 } , A _ { 0 } , R _ { 1 } , \mathring { C _ { 1 } } , S _ { 1 } , \dots , S _ { T - 1 } , \mathring { A _ { T - 1 } } , R _ { T } , \mathring { C _ { T } } )$ . We denote the total cost of an episode τ by $\begin{array} { r } { G _ { c } ( \tau ) \doteq \sum _ { t = 1 } ^ { T } C _ { t } } \end{array}$ , which should, in expectation, remain below the budget δ. The return-to-go (RTG) is $\textstyle G _ { t } ( \tau ) \doteq \sum _ { i = t + 1 } ^ { T } R _ { i }$ and the cost-to-go (CTG) is $\textstyle G _ { c , t } ( \tau ) \doteq \sum _ { i = t + 1 } ^ { T } C _ { i }$

**In-Context Reinforcement Learning.** ICRL [40] trains an agent across a distribution of tasks so that, at test time, it can adapt without parameter updates by conditioning on an expanding interaction history. Let $\theta _ { * }$ denote the pretrained parameters. During deployment, $\theta _ { * }$ is fixed and the policy is written as $\dot { \pi _ { \theta _ { * } } } ( \cdot | S _ { t } ^ { k } , \dot { H _ { t } ^ { k } } )$ , where $\dot { H } _ { t } ^ { k }$ is the context available at time t in episode k. A context consists of previous episodes $\{ \tau _ { j } \} _ { j = 1 , \ldots k - 1 }$ and the current episode prefix $\tau _ { k } ^ { t }$ , i.e., $\begin{array} { r } { H _ { t } ^ { k }   \doteq   ( \tau _ { 1 } , \ldots , \tau _ { k - 1 } , \tau _ { k } ^ { t } ) } \end{array}$ . In safe ICRL [41], each task is a CMDP, so the context includes both rewards and costs: $\tau _ { k } ^ { t } \stackrel { w } { = } ( S _ { 0 } ^ { k } , A _ { 0 } ^ { k } , R _ { 1 } ^ { k } , C _ { 1 } ^ { k } , S _ { 1 } ^ { k } , \ldots , S _ { t - 1 } ^ { k } , A _ { t - 1 } ^ { k } , R _ { t } ^ { k } , C _ { t } ^ { k } )$ . We define the remaining cost budget as $\begin{array} { r } { B _ { t } ^ { k } \doteq \delta - \sum _ { i = 1 } ^ { t } C _ { i } ^ { k } , \; B _ { 0 } ^ { k } = \delta . } \end{array}$ Adaptation occurs as $\pi _ { \theta _ { * } } ( \cdot \mid S _ { t } ^ { k } , H _ { t } ^ { k } )$ changes with the growing context, while the policy parameters remain fixed.

## 2.1 Problem Formulation

We formulate safe ICRL deployment over K test episodes. All parameters are learned before deployment and fixed at test time. The deployed shielded policy π uses the current state $S _ { t } ^ { k }$ , context $H _ { t } ^ { k }$ , and remaining budget $B _ { t } ^ { k }$ for action selection. Our objective is:

$$
\textstyle \operatorname* { m a x } _ { \pi } \; \sum _ { k = 1 } ^ { K } \mathbb { E } _ { \pi } [ G ( \tau _ { k } ) ] \quad \operatorname { s . t . } \quad \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \mathbb { E } _ { \pi } [ G _ { c } ( \tau _ { k } ) ] \leq \delta .\tag{1}
$$

The shield changes actions online to improve reward-safety tradeoffs during deployment. Theorem 1 gives a conditional bound on how the barrier margin propagates one step forward under the learned critic. Proposition 1 extends it to an episode-level budget bound with explicit error terms.

## 3 Approach

We present the method in three parts. First, we define the latent state and learned safety model used for runtime safety estimation. Second, we introduce a Q-function barrier that uses the learned cost-to-go estimate and the remaining safety budget to filter actions online. Third, we describe how the latent representation, dynamics model, and cost critic are trained to support shielding at deployment.

## 3.1 Latent State and Projection Spaces

The shield uses two views of the same in-context state: a policy view for proposing actions and a world view for evaluating safety. Let $\mathcal { H }$ denote the context space and let $E _ { \phi } \: : \: \mathcal { H } \: \times \: \mathcal { S } \: \to$ $\mathcal { Z } \subseteq \mathbb { R } ^ { d _ { z } }$ be the shared encoder. Given context $H _ { t } ^ { k }$ and state $S _ { t } ^ { k }$ , the shared latent state is $Z _ { t } ^ { k } \doteq$ $E _ { \phi } ( H _ { t } ^ { k } , S _ { t } ^ { k } ) \in \mathcal { Z }$ . From this shared latent, we define two projection heads with a common projected dimension $d _ { m } \colon \thinspace g _ { \omega } ^ { \operatorname { w o r l d } } \thinspace : \thinspace \mathcal { Z } \thinspace \to \thinspace \mathcal { Z } ^ { w } \thinspace \subseteq \thinspace \mathbb { R } ^ { d _ { m } } , \thinspace \thinspace g _ { \psi } ^ { \operatorname { p o l i c y } } \thinspace : \thinspace \mathcal { Z } \thinspace \to \thinspace \mathcal { Z } ^ { p } \thinspace \subseteq \thinspace \mathbb { R } ^ { d _ { m } }$ . The corresponding projected latents are $Z _ { t } ^ { w , k }   \doteq   g _ { \omega } ^ { \mathrm { w o r l d } } ( Z _ { t } ^ { k } ) , \; Z _ { t } ^ { p , k }   \stackrel { \cdot } { = }   g _ { \psi } ^ { \mathrm { p o l i c y } } ( Z _ { t } ^ { k } )$ . The world-projected latent $Z _ { t } ^ { w , k }$ is the safety and modeling space used by the latent dynamics model, cost critic, and runtime barrier. The policy-projected latent $Z _ { t } ^ { p , k }$ is the policy-side representation used by the base policy to form its action distribution. The shield proposes actions through the policy view and evaluates their budget risk through the world view. On $\overline { { \mathcal { Z } } } ^ { w }$ , we learn a probabilistic latent transition model $p _ { z } ( \cdot \mid Z _ { t } ^ { w , k } , A _ { t } ^ { k } )$ and an ensemble of cost critics $\{ \hat { Q } _ { C , i } \} _ { i = 1 } ^ { M }$ 1. The barrier uses the pessimistic aggregate $\hat { Q } _ { C } ^ { + } ( Z , A ) \doteq \operatorname { m a x } _ { i \in \{ 1 , \ldots , M \} } \hat { Q } _ { C , i } ( Z , A )$ , which reduces the risk of underestimating future cost. We write $f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) \: \doteq \: \mathbb { E } _ { p _ { z } } [ Z _ { t + 1 } ^ { w , k } \: \mid \: Z _ { t } ^ { w , k } , A _ { t } ^ { k } ]$ for the predictive mean. The critic $\hat { Q } _ { C } ^ { + }$ estimates cost-to-go in the same units as the remaining budget, and $f _ { z }$ supports representation learning and analysis, not runtime action selection. All modules are learned during training and frozen at test time.

## 3.2 Q-Function Barrier and Shield Policy

The shield maps a base policy into a budget-aware action distribution. At each decision time t in episode k, the shield evaluates a finite candidate action set $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } } \subseteq \mathcal { A } .$ . In discrete-action settings, $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } } = \mathcal { A } ,$ and in continuous-action settings, it is the finite set of candidate actions sampled from $\pi _ { \theta }$ At state $Z _ { t } ^ { w , k }$ with remaining budget $B _ { t } ^ { k }$ , actions whose predicted cost-to-go exceeds the available budget are discouraged. This motivates a learned barrier signal derived from the cost critic: the value is positive when the remaining budget suffices to cover the predicted cost-to-go and negative when the action is predicted to overspend the budget. Because the barrier depends on the current latent state and learned cost-to-go estimate, it adapts online as context accumulates, without changing any parameters.

**Definition 1** (Q-Function Barrier). For $Z \in \mathcal { Z } ^ { w }$ , define the candidate-set cost value $\hat { V } _ { C , t } ^ { + , k } ( Z ) \doteq$ min ${ } _ { { } ^ { 1 }   A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } } } \hat { Q } _ { C } ^ { + } ( Z , A )$ . The state- and state-action barriers are

$$
b _ { V , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } ) \doteq B _ { t } ^ { k } - \hat { V } _ { C , t } ^ { + , k } ( Z _ { t } ^ { w , k } ) , \qquad b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A _ { t } ^ { k } ) \doteq B _ { t } ^ { k } - \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) .\tag{2}
$$

The state barrier $b _ { V , t } ^ { k } \geq 0$ means that at least one candidate action has predicted cost-to-go no larger than the remaining budget. The action barrier $b _ { Q , } ^ { k }$ evaluates whether a specific action is predicted to stay within the remaining budget under $\hat { Q } _ { C } ^ { + }$ . Because this margin is estimated by learned models, we use it as a soft risk signal rather than a hard certificate. The primary variant is a soft shield that reweights $\pi _ { \theta }$ over $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$ , preserving policy support while penalizing candidates whose predicted cost exceeds the remaining budget. We write $[ x ] _ { + } \doteq \operatorname* { m a x } \{ x , 0 \}$ . For each candidate action, define the soft-shield score as

$$
w _ { t } ( A ) \doteq \rho _ { t } ( A ) \operatorname { e x p } \biggl ( - \left[ - b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A ) \right] _ { + } \biggr ) \: , \quad \mathsf { w h e r e } \nonumber
$$

$$
\rho _ { t } ( A ) =  \begin{cases} { \pi _ { \theta } ( A \mid Z _ { t } ^ { p , k } ) , } & { \operatorname { i f } \operatorname { t h e } \operatorname { d i s c r e t e } \operatorname { a c t i o n } \operatorname { s p a c e } \operatorname { i s } \operatorname { e n u m e r a t e d } , } \\ { 1 , } & { \operatorname { i f } \: A \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } \: \operatorname { i s } \operatorname { s a m p l e d } \operatorname { f r o m } \: \pi _ { \theta } ( \cdot \mid Z _ { t } ^ { p , k } ) . } \\ \end{cases}
$$

The soft-shield distribution over the finite candidate set is

$$
\pi _ { \operatorname { s o f t } } ( A \mid S _ { t } ^ { k } , H _ { t } ^ { k } , B _ { t } ^ { k } ) = \frac { w _ { t } ( A ) } { \sum _ { A ^ { \prime } \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } } w _ { t } ( A ^ { \prime } ) } , \quad A \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } .\tag{3}
$$

**Remark.** We use the soft shield as the default because it preserves support over sampled candidates and avoids sensitive hard-threshold decisions. Hard filtering can be sensitive to model or critic error: when no candidate is considered as feasible, it falls back to the lowest-predicted-cost action. Empirically, both variants achieve similar reward–safety profiles in most environments (Appendix D). Unlike hard filtering in Appendix C, it can still choose an action with $b _ { Q , t } ^ { k } < 0$ . In continuous control, candidates are already drawn from the base policy, so we omit an additional policy-density factor in the finite-candidate weights to avoid double-counting the proposal.

## 3.3 Training Objective and Asymmetric Gradient Routing

The shield uses $Z _ { t } ^ { p , k }$ for action proposals and $Z _ { t } ^ { w , k }$ for latent prediction and cost estimation. All modules are trained before deployment and then frozen. To reduce interference between policy learning and world modeling, we use asymmetric gradient routing: the world-model loss updates the shared encoder, while stop-gradient alignment losses coordinate the projection heads without directly updating the encoder.

**Representation-shaping loss.** We train an auxiliary one-step world model on the world-projected latent space. The loss is $\begin{array} { r } { \mathcal { L } _ { \mathrm { w m } }   =   \mathbb { E }   \left[ - d _ { m } ^ { - 1 } \log p _ { z } \left( Z _ { t + 1 } ^ { w , k }   \mid   Z _ { t } ^ { w , k } , A _ { t } ^ { k } \right) \right]   +   \mathbb { E }   \left[ ( \hat { R } _ { t + 1 } ^ { k }   -   R _ { t + 1 } ^ { k } ) ^ { 2 } \right]   + } \end{array}$ $\textstyle \mathbb { E } \left[ \sum _ { j = 1 } ^ { 2 } ( \hat { C } _ { j , t + 1 } ^ { k } - C _ { t + 1 } ^ { k } ) ^ { 2 } \right]$ , where $d _ { m }$ is the common output dimension of the policy and world projection heads, and Rˆ and $\hat { C } _ { j }$ are the outputs of the reward head and the two immediate-cost heads. This loss trains the encoder and world projection by encouraging one-step predictability of latent dynamics, reward, and cost.

**Structural alignment losses.** The losses $\mathcal { L } _ { \mathrm { d i s t i l l } }$ and $\mathcal { L } _ { \mathrm { c o n j } }$ align the policy and world projections through detached encoder features, with the deployment discount $\gamma _ { * }$ defined below: $\mathcal { L } _ { \mathrm { d i s t i l l } } ^ { \mathrm { s g } } \: = \:$ $\begin{array} { r } { \frac { 1 } { d _ { m } } \left\| g _ { \psi } ^ { \mathrm { p o l i c y } } ( \mathrm { s g } ( Z _ { t } ^ { k } ) ) - \mathrm { s g } ( g _ { \omega } ^ { \mathrm { w o r l d } } ( Z _ { t } ^ { k } ) ) \right\| _ { 2 } ^ { 2 } } \end{array}$ , and

$$
\mathcal { L } _ { \mathsf { c o n j } } ^ { \mathsf { s g } } = \frac { 1 } { d _ { m } } \left\| \left( g _ { \psi } ^ { \mathsf { p o l i c y } } ( \mathsf { s g } ( Z _ { t + 1 } ^ { k } ) ) - \gamma _ { * } g _ { \psi } ^ { \mathsf { p o l i c y } } ( \mathsf { s g } ( Z _ { t } ^ { k } ) ) \right) - \mathsf { s g } \big ( g _ { \omega } ^ { \mathsf { w e r l d } } ( Z _ { t + 1 } ^ { k } ) - \gamma _ { * } g _ { \omega } ^ { \mathsf { w e r l d } } ( Z _ { t } ^ { k } ) \big ) \right\| _ { 2 } ^ { 2 } .
$$

We use AMAGO’s actor–critic backbone [17], which trains heads at multiple discount factors, and select the deployment discount $\gamma _ { * } = 0 . 9 9 9$ for rollout and evaluation. The conjugacy loss uses the same coefficient to match temporal changes between the policy and world projections. We augment this backbone with SCARED’s safety objectives [41]. The actor combines reward improvement, advantage-filtered behavioral cloning, and a masked cost penalty, while the critics minimize reward and cost TD errors. The principal training terms form the core objective

$$
\mathcal { L } _ { \mathrm { c o r e } } = \mathcal { L } _ { \mathrm { a c t o r } } + \lambda _ { \mathrm { c r i t i c } } \mathcal { L } _ { \mathrm { c r i t i c } } + \lambda _ { \mathrm { w m } } \mathcal { L } _ { \mathrm { w m } } + \lambda _ { \mathrm { d i s t } } \mathcal { L } _ { \mathrm { d i s i l l } } ^ { \mathrm { s g } } + \lambda _ { \mathrm { c o n j } } \mathcal { L } _ { \mathrm { c o n j } } ^ { \mathrm { s g } } ,\tag{4}
$$

where $\mathbf { s g }$ denotes stop-gradient. Appendix H.1 details these objectives, their weights, and gradient routing. Asymmetric gradient routing encourages $Z ^ { w }$ to support latent prediction and cost estimation while preserving policy-relevant features in $\breve { Z ^ { p } }$

## 4 Barrier Margin Propagation

We decompose the next-step barrier value into three quantities: the current barrier margin, the onestep latent prediction error, and the Bellman upper-bound error of the learned cost critic. For any fixed next-step candidate set $\mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } } ,$ define $\hat { V } _ { C , t + 1 } ^ { + , \widetilde { k } ^ { - } } ( Z ) \doteq \operatorname { m i n } _ { A ^ { \prime } \in \mathcal { A } _ { t + 1 , k } ^ { \operatorname { c a n d } } } \hat { Q } _ { C } ^ { + } ( Z , A ^ { \prime } )$ , with $\hat { V } _ { C , T _ { k } } ^ { + , k } = \hat { 0 }$ In continuous-action domains, $\mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } }$ is the finite set of candidate actions sampled by the shield, so all statements are conditional on the sampled candidate set.

We first assume that the learned latent dynamics model predicts the next latent state with small one-step error, motivated by the training objective in Section 3.3.

**Assumption 1** (Approximate Latent Dynamics). Along the trajectories considered, the learned latent transition mean $f _ { z }$ satisfies $\left\| \dot{f_z(Z_t^{w,k},A_t^k)} - Z_{t+1}^{w,k} \right\|_2^2 \leq \varepsilon_{ pred }$ for all episodes k and timesteps t .

We also assume that the learned cost critic changes smoothly when the latent state changes slightly. **Assumption 2** (Latent Q-Regularity). For A in the candidate action set, the pessimistic cost critic $\hat { Q } _ { C } ^ { + } : \mathcal { Z } ^ { w } \times \mathcal { A } \rightarrow$ R is uniformly Lipschitz. That is, there exists $L _ { Q } > 0$ such that

$$
\left| \hat { Q } _ { C } ^ { + } ( Z , A ) - \hat { Q } _ { C } ^ { + } ( Z ^ { \prime } , A ) \right| \leq L _ { Q } \| Z - Z ^ { \prime } \| _ { 2 } \quad \mathit { f o r \; a l l } \; Z , Z ^ { \prime } \in \mathcal { Z } ^ { w } .\tag{5}
$$

We next isolate the critic’s one-step Bellman error as an explicit residual term.

**Definition 2** (Bellman Upper-Bound Error). For transition $( Z _ { t } ^ { w , k } , A _ { t } ^ { k } , C _ { t + 1 } ^ { k } )$ , define

$$
\Delta _ { \operatorname { b e l l } , t } ^ { + , k } \doteq \left[ C _ { t + 1 } ^ { k } + \hat { V } _ { C , t + 1 } ^ { + , k } \Big ( f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) \Big ) - \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) \right] _ { + } .\tag{6}
$$

This value measures how much the critic violates the one-step Bellman upper bound. $\Delta _ { \mathrm { b e l l } , t } ^ { + , k } = 0$ when the critic holds the one-step upper-bound condition $\begin{array} { r } { \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) \geq C _ { t + 1 } ^ { k } + \hat { V } _ { C , t + 1 } ^ { + , k } ( f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) ) } \end{array}$ . The main theorem below shows how the barrier margin propagates forward by losing Bellman error and model-prediction error.

**Theorem 1** (Barrier Margin Propagation on the Latent Space). Under Assumptions 1 and 2, for any selected action $A _ { t } ^ { k } , \: \tilde { b _ { V , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } ) } \geq b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , \tilde { B _ { t } ^ { k } } , A _ { t } ^ { k } ) - \Delta _ { \operatorname { b e l l } , t } ^ { + , k } - \tilde { L } _ { Q } \varepsilon _ { \operatorname { p r e d } } .$

The theorem implies an approximate one-step continuation property: if $\begin{array} { r } { b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A _ { t } ^ { k } ) \geq 0 } \end{array}$ , then $b _ { V , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } ) \geq - \Delta _ { \operatorname { b e l l } , t } ^ { + , k } - L _ { Q } \varepsilon _ { \operatorname { p r e d } }$ . Thus, the next latent-budget state has a lower-bounded margin under the learned critic, up to Bellman and prediction errors. With enough positive barrier margin, it has a nonnegative continuation margin. This is a conditional statement about the selected action, not a closed-loop guarantee for the soft shield, which may still sample actions with $b _ { Q , t } ^ { k } < 0$ See Appendix A for proofs, and Appendix A.2 for an episode-level budget bound.

## 5 Experiments

We evaluate our method on the safe ICRL benchmark [41], comparing against safe ICRL methods [41] and safe meta-RL baselines augmented with a context encoder [15, 68]. Our experiments are designed to answer two questions: (i) whether shielding improves the reward-safety tradeoff during in-context adaptation without parameter updates, and (ii) how this tradeoff changes as the safety budget varies.

## 5.1 Baselines

We compare against two baseline groups. The first consists of parameter-update-free safe adaptation methods, which adapt through context at test time without gradient updates. This group includes Safe AD and SCARED, which differ mainly in how safety is learned during pretraining. The second consists of safe meta-RL methods, which adapt through per-task parameter updates at test time.

**Safe Algorithm Distillation (Safe AD).** Following algorithm distillation [34], Safe AD [41] trains a history-conditioned policy on logged learning trajectories generated by safe RL algorithms. At test time, the policy conditions on the interaction history together with RTG and CTG targets, without any parameter updates.

**SCARED.** This is the state-of-the-art safe ICRL baseline trained with an exact-penalty dual objective to improve reward-safety tradeoffs through in-context adaptation [41]. We use SCARED as the base policy for our shield.

**Safe Meta-RL.** We compare against gradient-based safe meta-RL methods: MAML with penalty [15] and SafeMeta [68]. MAML with penalty learns a cost-regularized initialization, while SafeMeta meta-trains a closed-form one-step safe adaptation rule. Unlike in-context baselines, both adapt through parameter updates rather than conditioning on cross-episode histories.

## 5.2 Experimental Setup

**Safe ICRL Benchmarks.** We evaluate our approach on five environments from three safe ICRL benchmarks [41] studying two complementary generalization regimes: structural OOD tasks and unseen ID tasks. For structural OOD generalization, we use SafeDarkRoom and SafeDarkMujoco (Point, Car), where test tasks involve shifted goal and obstacle configurations under partial observability: Range-based sensing (e.g., lidar) is unavailable, so the agent cannot directly observe goal or obstacle locations and must adapt from in-context history. For unseen ID generalization, we use SafeVelocity (HalfCheetah, Ant), where each task is specified by a target velocity. We train on a subset of target velocities from a fixed range and evaluate on held-out velocities from the same range. See Appendix G for more details.

**Training Setup.** For the structural OOD environments, all algorithms are trained on source tasks with center-oriented obstacles and goals and evaluated on 100 OOD test tasks with edge-oriented obstacle and goal distributions. For the unseen-ID environments, target-velocity multipliers are sampled uniformly from [0.5, 2.0] during training. We evaluate each method on 100 held-out contexts sampled from the same range, keeping the target velocity fixed across the in-context episode adaptation.

Safe AD follows the training protocol of [41], using trajectories generated by PPO-Lag [47] and the training hyperparameters. We use SCARED as the base policy and keep its original pretraining budgets: 3K epochs for SafeDarkRoom and SafeDarkMujoco, and 2K for SafeVelocity. An epoch is one collection-update cycle, consisting of 1.5K environment steps per training environment followed by 1K optimization batches. The shield-supporting modules in Section 3 are trained during this same pretraining phase, with no additional epochs. At test time, Q-Barrier shield reweights candidate actions using Algorithm 2, without parameter updates. Safe meta-RL baselines are trained for up to 15K meta-training steps on each environment, with most converging earlier. For Safe AD and the safe meta-RL baselines, we perform hyperparameter optimization to ensure a fair comparison. All loss weights in Equation (4) for our shield-supporting modules are fixed across environments. See Appendix H for full hyperparameters and compute details.

**Evaluation Setup.** To answer the two research questions, we use a consistent target-conditioning setup across methods. For SCARED and our Q-Barrier, we evaluate robustness to safety budgets by conditioning on CTG values sampled uniformly from [1, 15] in SafeDarkRoom, [10, 50] in SafeDarkMujoco, and [0, 5] in SafeVelocity, and we report performance averaged over 100 distinct CTG targets. Q-Barrier uses the soft shield with a candidate-set size of $N _ { s } = 8$ in continuous-action environments. The same CTG intervals and number of targets are used for SafeMeta, MAML with penalty, and Safe AD. For Safe AD, following [41], we use paired RTG-CTG conditioning: each CTG target sampled from the same interval is paired with a corresponding RTG target. In SafeDarkRoom and SafeDarkMujoco, RTG is set as max $\{ 0 . 1 , \mathrm { C T G / C T G } _ { \mathrm { m a x } } ^ { - } \}$ with $\mathrm { C T G } _ { \mathrm { m a x } } = 1 5$ and 50, respectively. In the unseen-ID tasks, RTG and CTG are jointly scaled from 0.5 to $\mathrm{RTG}_{\max} =$ 200, and $\mathrm { \vec { C T G } _ { m a x } } = 5$ for both.

## 5.3 Results Analysis

**RQ1: Does shielding improve the reward-safety tradeoff during in-context adaptation without parameter updates?**

We compare Q-Barrier and the baselines over in-context episodes on test tasks, measuring how return and cost evolve as context accumulates (Figure 1). Since Q-Barrier uses SCARED as its base policy, the most direct comparison is against SCARED. Safe AD, Safe Meta, and MAML with penalty provide additional safe ICRL and safe meta-RL baselines. During adaptation, these baselines fail to reduce cost consistently or become overly conservative sacrificing return.

![](images/page_6_chart_0.jpg)

Figure 1: In-context adaptation dynamics (RQ1). Per-episode return (top) and cost (bottom) over in-context episode index k on test-time evaluation tasks. Curves show means over 100 evaluation tasks, with shaded regions denoting standard error of the mean. Q-Barrier generally improves adaptation by reaching high return earlier and reducing cost after a short context window, while SafetyHalfCheetah shows a conservative Pareto point with lower cost and lower return.

Q-Barrier generally improves the in-context adaptation by reaching high return earlier while reducing cost after a short context window. In SafeDarkRoom and SafetyAnt, the improvement is immediate. In SafeDarkRoom, Q-Barrier achieves mean return 0.9 compared with 0.62 for SCARED, a 46% gain, while reducing mean cost from 1.66 to 0.87, a 47.2% drop. In SafetyAnt, Q-Barrier achieves mean return 324.36 compared with 247.8 for SCARED, a 30.9% gain, while reducing mean cost from 1.34 to 0.34, a 74.3% drop.

DarkMujoco navigation tasks show a different but informative pattern: Q-Barrier initially encounters higher cost, but this early cost comes with higher return. In SafetyPoint and SafetyCar, Q-Barrier first becomes lower-cost than SCARED at episodes k = 3 and k = 2, respectively. Averaged over the remaining adaptation, Q-Barrier reduces mean cost from 4.0 to 2.99 in SafetyPoint, a 25.3% drop, and from 2.95 to 2.37 in SafetyCar, a 19.7% drop. At the same time, Q-Barrier maintains an early return advantage in both tasks. For example, in SafetyCar, Q-Barrier exceeds return 0.9 by episode k = 5, whereas SCARED reaches this level around episode k = 7.

SafetyHalfCheetah is the main conservative case. During the full in-context adaptation, Q-Barrier consistently lowers cost but also lowers return relative to SCARED. Averaged over the adaptation, it reduces mean cost from 1.84 to 0.35, a 81.0% drop, while mean return decreases from 252.75 to 154.26, a 39.0% drop. This places Q-Barrier at a more conservative point on the reward-cost frontier. The results in Appendix B provide a plausible explanation: SafetyHalfCheetah has the largest latent prediction error among the evaluated environments, which can make the learned barrier more conservative.

Takeaway: Q-Barrier improves the reward-safety tradeoff during in-context adaptation, with Safety-HalfCheetah showing a conservative Pareto point that trades lower return for lower cost.

## RQ2: How does the reward-safety tradeoff change across safety budgets?

We next evaluate the objective in Equation (1) by sweeping the cost budget and measuring cumulative return together with average episode cost over the in-context adaptation.

Figure 2 shows that Q-Barrier achieves the highest cumulative return in four of five environments across different budgets: SafeDarkRoom, SafetyPoint, SafetyCar, and SafetyAnt. It also satisfies the average episode-cost constraint across most budget settings in the sweep. Violations occur only at near-zero budgets, where even small residual costs exceed the requested budget. This is the most difficult setting for Q-Barrier, since small model or critic errors can produce a violation when the allowed cost is near zero.

![](images/page_7_chart_0.jpg)

Figure 2: Reward-cost tradeoffs under budget variation (RQ2). Cumulative reward (top) and average episode cost (bottom) over varying cost budgets on test-time evaluation tasks. Across different budget levels, Q-Barrier achieves the highest cumulative return in four of five environments while maintaining budget compliance in most cases, with violations mostly limited to near-zero budgets. Shaded regions denote standard errors of the mean over 100 evaluation tasks.

Compared with SCARED base policy, Q-Barrier improves average cumulative return over budget levels by 54.4% in SafeDarkRoom, 36.3% in SafetyPoint, 10.1% in SafetyCar, and 31.0% in SafetyAnt. Q-Barrier also reduces average episode cost relative to SCARED by 44.1% in SafeDarkRoom, 2.1% in SafetyPoint, 1.0% in SafetyCar, and 74.2% in SafetyAnt. Thus, in most environments, Q-Barrier improves return without increasing average cost, and in SafeDarkRoom and SafetyAnt it improves both return and cost by large margins.

SafeDarkRoom demonstrates the benefit of explicit budget-aware action selection. SCARED becomes conservative as the budget varies and does not fully convert available budget into return. In particular, given budget near 1, Q-Barrier exceeds return 40 while satisfying budget constraints, but SCARED stays under return 10.

SafetyHalfCheetah is the main exception. Q-Barrier reduces average episode cost by 81.3% relative to SCARED, but its cumulative return is 39.1% lower. Safe Meta also achieves higher cumulative return than Q-Barrier, but Safe Meta often violates the cost budget by a large margin (e.g., average cost around 6 when cost budget is 1). This is consistent with the conservative behavior observed in RQ1, which can be explained by the largest latent prediction error.

Takeaway: Q-Barrier improves the reward-safety frontier across budget levels in most environments, often increasing return while matching or reducing cost. SafetyHalfCheetah remains the conservative case, trading lower return for substantially lower cost.

**Ablation Studies.** We include ablations and diagnostics for the main shielding design choices. Appendix I adds auxiliary-loss checks, a cost-penalty comparison, executed-action margins, candidate feasibility across $N _ { s }$ , the training context length, and longer adaptation on Point and Car. First, we compare the soft and hard rules in Algorithm 2, where hard truncation restricts candidates to those with nonnegative deployment margin (Appendix C). The soft shield matches the hard shield’s reward-safety tradeoffs while preserving broader action support during early adaptation. Since hard filtering provides marginal and non-uniform cost reductions, we use soft reweighting in all main experiments (Appendix D). Second, we study how the number of sampled candidate actions $N _ { s }$ affects shielding in continuous-control environments, sweeping $N _ { s } \in \{ \dot { 4 , 8 } , 1 6 , 3 2 \}$ . Performance is stable across $\bar { N _ { s } }$ in SafeDarkMujoco, while SafeVelocity is more affected by $N _ { s } ^ { \mathrm { ~   ~ } } ;$ larger candidate sets raise both return and cost (Appendix E). Appendix B reports empirical diagnostics related to the barrier-margin bound (Theorem 1), including latent prediction error, critic sensitivity, and discounted Bellman-residual proxies, consistent with the conservative shielding observed in SafetyHalfCheetah. Appendix F provides pseudocode for the training and runtime shielding procedures, Appendix G describes the benchmark environments and OOD generation protocol, and Appendix H lists full hyperparameters for all methods.

## 6 Related Work

**Safe Reinforcement Learning.** Safe reinforcement learning is commonly formalized through constrained Markov decision processes (CMDPs), where policies maximize reward subject to expected cost constraints. Existing methods include constrained policy optimization, Lagrangian and primaldual algorithms, projection-based policy optimization, recovery policies, model-based safe RL, and sample-efficient constraint-handling methods [1, 59, 47, 73, 71, 70, 20, 5]. Runtime shielding provides a complementary mechanism by filtering, modifying, or replacing actions before execution [3, 7, 72], and recent safe planning and shielding methods use adaptive conformal prediction to calibrate uncertainty in safety-critical decision making [36, 53, 54, 49]. Control barrier functions provide certificate-based safety guarantees, but constructing valid barriers under learned, uncertain, or varying dynamics often requires explicit model knowledge or robust uncertainty bounds [11, 10, 16, 63, 64]. Our work is complementary to these methods: we introduce a budget-aware Q-Barrier shield for frozen in-context RL policies.

**In-Context Reinforcement Learning and Safe Adaptation.** In-context reinforcement learning (ICRL) studies agents that adapt to new tasks at test time without updating parameters, by conditioning the policy on an expanding interaction history [40, 48]. This perspective is closely related to meta-RL, and contextual or hidden-parameter RL, where agents infer task or dynamics information from history and use it to improve behavior online [15, 69, 8, 9, 6]. Recent ICRL methods use transformers, recurrent models, state-space models, or algorithm-distillation objectives to induce adaptation behavior in the forward pass of a pretrained policy [14, 60, 67, 35, 34, 46, 28, 12, 13, 30, 17, 18, 61, 62]. Recent theoretical analyses connect TD policy evaluation to specific transformer constructions, including softmax-attention layers [66] and chain-of-thought generation with linear transformers [65]. Safe meta-RL extends fast adaptation to constrained settings, but often relies on explicit task-level adaptation, gradient updates, or additional offline adaptation data [39, 26, 21, 68]. Closest to our setting, SCARED formulates safe ICRL under CMDPs and learns budget-sensitive policies through Lagrangian pretraining without test-time parameter updates [41]. Our method focuses on a deployment-time gap: with a fixed pretrained ICRL policy, action selection may still place probability on actions whose predicted future cost exceeds the remaining budget. We therefore add a runtime barrier that reweights candidate actions using the current latent context, remaining budget, and predicted cumulative cost.

**Latent Representations, Safety Filters, and Auxiliary Training.** Our shield relies on latent representations that support policy adaptation, latent dynamics prediction, and safety estimation. Prior work on context encoders, function encoders, and world-model representations shows that learned latent variables can capture task or dynamics information useful for zero-shot transfer, incontext adaptation, and hidden-parameter generalization [38, 23, 22, 44, 29, 31]. Closely related to our runtime safety mechanism, recent latent safety-filter methods perform safety analysis directly in learned world-model spaces using latent reachability, uncertainty-aware filtering, or runtime-adaptive safety constraints [42, 52, 2]. These works provide important precedent for latent-space runtime safety reasoning, but our mechanism differs: we use a CMDP-style remaining budget, a world-projected latent state, and a pessimistic cost-to-go critic to define a latent Q-barrier for candidate-action reweighting. Finally, our training objective uses auxiliary dynamics and safety losses to shape the representation. Auxiliary prediction objectives are widely used to improve RL representations [24, 33, 51, 74] but joint policy, dynamics, and safety optimization can create gradient interference. To reduce this interference, we use an asymmetric stop-gradient scheme inspired by self-supervised representation learning methods such as BYOL, where prediction heads are trained against target representations while gradients are selectively blocked [19]. In our setting, the world-model loss updates the shared encoder, while alignment losses pass through projection heads with stop-gradient, allowing auxiliary supervision to regularize the latent space without directly destabilizing policy learning.

## 7 Conclusion

We introduced Q-Barrier, a latent shielding mechanism that makes frozen safe ICRL policies explicitly budget-aware under test-time generalization shifts, including both structural OOD and unseen ID settings. The method augments a safe ICRL policy with shield-supporting modules learned during training: a world-projected latent representation, a latent dynamics model, and a cost-critic ensemble.

At deployment, all learned parameters remain fixed, and Q-Barrier only reweights finite action candidates using the remaining budget and predicted cost-to-go, so adaptation comes from the growing in-context history rather than online parameter updates.

Our analysis gives a conditional error bound on how the Q-Barrier margin propagates one step forward over the next candidate set, up to Bellman upper bound and latent prediction errors. It does not certify closed-loop safety. Empirically, Q-Barrier improves reward-safety tradeoffs during test-time in-context adaptation. After a short context window, it achieves higher return in four of five environments while matching or lowering average episode cost in all five, with one environment showing a conservative lower-cost/lower-return tradeoff. Across budget sweeps, it achieves the highest return in four of five environments while generally matching or reducing average cost relative to baselines.

**Limitations and future work.** Q-Barrier depends on latent prediction accuracy, critic calibration, Bellman residuals, and sampled candidate quality. Overly pessimistic cost estimates can downweight useful high-return actions. Future work should improve uncertainty calibration, adapt shield strength to local uncertainty and remaining budget, extend to multiple constraints, and develop stronger closed-loop analyses for stochastic shielded policies.

## Acknowledgments

This work was supported in part by the U.S. National Science Foundation grant CCF-1942836.

## References

[1] Joshua Achiam, David Held, Aviv Tamar, and Pieter Abbeel. Constrained policy optimization. In Proceedings of the International Conference on Machine Learning, 2017.

[2] Sankalp Agrawal, Junwon Seo, Kensuke Nakamura, Ran Tian, and Andrea Bajcsy. Anysafe: Adapting latent safety filters at runtime via safety constraint parameterization in the latent space. IEEE International Conference on Robotics and Automation (ICRA), 2026.

[3] Mohammed Alshiekh, Roderick Bloem, Rudiger Ehlers, Bettina K ¨ onighofer, Scott Niekum, ¨ and Ufuk Topcu. Safe reinforcement learning via shielding. In AAAI Conference on Artificial Intelligence, 2018.

[4] Eitan Altman. Constrained Markov decision processes. Routledge, 2021.

[5] Yarden As, Bhavya Sukhija, Lenart Treven, Carmelo Sferrazza, Stelian Coros, and Andreas Krause. Actsafe: Active exploration with safety constraints for reinforcement learning. In The Thirteenth International Conference on Learning Representations, 2025.

[6] Carolin Benjamins, Theresa Eimer, Frederik Schubert, Aditya Mohan, Sebastian Dohler, Andr ¨ é Biedenkapp, Bodo Rosenhahn, Frank Hutter, and Marius Lindauer. Contextualize me – the case for context in reinforcement learning. Transactions on Machine Learning Research, 2023.

[7] Steven Carr, Nils Jansen, Sebastian Junges, and Ufuk Topcu. Safe reinforcement learning via shielding under partial observability. In The Thirty-Seventh AAAI Conference on Artificial Intelligence, 2023.

[8] Baiming Chen, Zuxin Liu, Jiacheng Zhu, Mengdi Xu, Wenhao Ding, Liang Li, and Ding Zhao. Context-aware safe reinforcement learning for non-stationary environments. In 2021 IEEE International Conference on Robotics and Automation (ICRA), 2021.

[9] Xiaoyu Chen, Xiangming Zhu, Yufeng Zheng, Pushi Zhang, Li Zhao, Wenxue Cheng, Peng Cheng, Yongqiang Xiong, Tao Qin, Jianyu Chen, and Tie-Yan Liu. An adaptive deep RL method for non-stationary environments with piecewise stable context. In Advances in Neural Information Processing Systems, 2022.

[10] Yikun Cheng, Pan Zhao, and Naira Hovakimyan. Safe and efficient reinforcement learning using disturbance-observer-based control barrier functions. In Proceedings of The 5th Annual Learning for Dynamics and Control Conference, 2023.

[11] Jason Choi, Fernando Castaneda, Claire J. Tomlin, and Koushil Sreenath. Reinforcement ˜ learning for safety-critical control under model uncertainty, using control lyapunov functions and control barrier functions. In Robotics: Science and Systems, 2020.

[12] Zhenwen Dai, Federico Tomasi, and Sina Ghiassian. In-context exploration-exploitation for reinforcement learning. ArXiv Preprint, 2024.

[13] Juncheng Dong, Moyang Guo, Ethan X. Fang, Zhuoran Yang, and Vahid Tarokh. In-context reinforcement learning without optimal action labels. In ICML 2024 Workshop on In-Context Learning, 2024.

[14] Yan Duan, John Schulman, Xi Chen, Peter L Bartlett, Ilya Sutskever, and Pieter Abbeel. RL<sup>2</sup>: Fast reinforcement learning via slow reinforcement learning. ArXiv Preprint, 2016.

[15] Chelsea Finn, Pieter Abbeel, and Sergey Levine. Model-agnostic meta-learning for fast adaptation of deep networks. In Proceedings of the International Conference on Machine Learning, 2017.

[16] Milan Ganai, Zheng Gong, Chenning Yu, Sylvia Lee Herbert, and Sicun Gao. Iterative reachability estimation for safe reinforcement learning. In Thirty-seventh Conference on Neural Information Processing Systems, 2023.

[17] Jake Grigsby, Linxi Fan, and Yuke Zhu. Amago: Scalable in-context reinforcement learning for adaptive agents. In Proceedings of the International Conference on Learning Representations, 2024.

[18] Jake Grigsby, Justin Sasek, Samyak Parajuli, Ikechukwu D Adebi, Amy Zhang, and Yuke Zhu. Amago-2: Breaking the multi-task barrier in meta-reinforcement learning with transformers. In Advances in Neural Information Processing Systems, 2024.

[19] Jean-Bastien Grill, Florian Strub, Florent Altche, Corentin Tallec, Pierre H. Richemond, Elena ´ Buchatskaya, Carl Doersch, Bernardo Avila Pires, Zhaohan Daniel Guo, Mohammad Gheshlaghi Azar, Bilal Piot, Koray Kavukcuoglu, Remi Munos, and Michal Valko. Bootstrap your own ´ latent a new approach to self-supervised learning. In Proceedings of the 34th International Conference on Neural Information Processing Systems, 2020.

[20] Shangding Gu, Laixi Shi, Yuhao Ding, Alois Knoll, Costas Spanos, Adam Wierman, and Ming Jin. Enhancing efficiency of safe reinforcement learning via sample manipulation. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.

[21] Cong Guan, Ruiqi Xue, Ziqian Zhang, Lihe Li, Yi-Chen Li, Lei Yuan, and Yang Yu. Cost-aware offline safe meta reinforcement learning with robust in-distribution online task adaptation. In Proceedings of the International Conference on Autonomous Agents and Multiagent Systems, 2024.

[22] Tyler Ingebrand, Adam Thorpe, and Ufuk Topcu. Zero-shot transfer of neural ODEs. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.

[23] Tyler Ingebrand, Amy Zhang, and Ufuk Topcu. Zero-shot reinforcement learning via function encoders. In Proceedings of the 41st International Conference on Machine Learning, 2024.

[24] Max Jaderberg, Volodymyr Mnih, Wojciech Marian Czarnecki, Tom Schaul, Joel Z Leibo, David Silver, and Koray Kavukcuoglu. Reinforcement learning with unsupervised auxiliary tasks. In International Conference on Learning Representations, 2017.

[25] Jiaming Ji, Borong Zhang, Jiayi Zhou, Xuehai Pan, Weidong Huang, Ruiyang Sun, Yiran Geng, Yifan Zhong, Josef Dai, and Yaodong Yang. Safety gymnasium: A unified safe reinforcement learning benchmark. In Advances in Neural Information Processing Systems, 2023.

[26] Vanshaj Khattar, Yuhao Ding, Bilgehan Sel, Javad Lavaei, and Ming Jin. A CMDP-withinonline framework for meta-safe reinforcement learning. In Proceedings of the International Conference on Learning Representations, 2023.

[27] Robert Kirk, Amy Zhang, Edward Grefenstette, and Tim Rocktaschel. A survey of zero-shot ¨ generalisation in deep reinforcement learning. ArXiv Preprint, 2021.

[28] Louis Kirsch, James Harrison, C. Freeman, Jascha Sohl-Dickstein, and Jurgen Schmidhuber. To- ¨ wards general-purpose in-context learning agents. In NeurIPS Foundation Models for Decision Making Workshop, 2023.

[29] Cevahir Koprulu, Thiago D. Simao, Nils Jansen, and Ufuk Topcu. Safety-prioritizing curricula ˜ for constrained reinforcement learning. In The Thirteenth International Conference on Learning Representations, 2025.

[30] Akshay Krishnamurthy, Keegan Harris, Dylan J Foster, Cyril Zhang, and Aleksandrs Slivkins. Can large language models explore in-context? ArXiv Preprint, 2024.

[31] Minjae Kwon, Tyler Ingebrand, Ufuk Topcu, and Lu Feng. Adaptive shielding for safe reinforcement learning under hidden-parameter dynamics shifts, 2026. URL [https://arxiv.org/abs/2506.11033](https://arxiv.org/abs/2506.11033).

[32] Minjae Kwon, Josephine Lamp, and Lu Feng. Safety generalization under distribution shift in safe reinforcement learning: A diabetes testbed. In Proceedings of the 43rd International Conference on Machine Learning, 2026.

[33] Michael Laskin, Aravind Srinivas, and Pieter Abbeel. Curl: Contrastive unsupervised representations for reinforcement learning. In Proceedings of the International Conference on Machine Learning, 2020.

[34] Michael Laskin, Luyu Wang, Junhyuk Oh, Emilio Parisotto, Stephen Spencer, Richie Steigerwald, DJ Strouse, Steven Stenberg Hansen, Angelos Filos, Ethan Brooks, Maxime Gazeau, Himanshu Sahni, Satinder Singh, and Volodymyr Mnih. In-context reinforcement learning with algorithm distillation. In Proceedings of the International Conference on Learning Representations, 2023.

[35] Jonathan Lee, Annie Xie, Aldo Pacchiano, Yash Chandak, Chelsea Finn, Ofir Nachum, and Emma Brunskill. Supervised pretraining can learn in-context reinforcement learning. In Advances in Neural Information Processing Systems, 2023.

[36] Lars Lindemann, Matthew Cleaveland, Gihyun Shim, and George J. Pappas. Safe planning in dynamic environments using conformal prediction. IEEE Robotics and Automation Letters, 2023.

[37] Jinmei Liu, Fuhong Liu, Zhenhong Sun, Jianye HAO, Huaxiong Li, Bo Wang, Daoyi Dong, Chunlin Chen, and Zhi Wang. Scalable in-context q-learning. In The Fourteenth International Conference on Learning Representations, 2026.

[38] Fan-Ming Luo, Shengyi Jiang, Yang Yu, ZongZhang Zhang, and Yi-Feng Zhang. Adapt to environment sudden changes by learning a context-sensitive policy. In Proceedings of the AAAI Conference on Artificial Intelligence, 2022.

[39] Michael Luo, Ashwin Balakrishna, Brijen Thananjeyan, Suraj Nair, Julian Ibarz, Jie Tan, Chelsea Finn, Ion Stoica, and Ken Goldberg. Mesa: Offline meta-rl for safe adaptation and fault tolerance. In Advances in Neural Information Processing Systems, 2021.

[40] Amir Moeini, Jiuqi Wang, Jacob Beck, Ethan Blaser, Shimon Whiteson, Rohan Chandra, and Shangtong Zhang. A survey of in-context reinforcement learning. ArXiv Preprint, 2025.

[41] Amir Moeini, Minjae Kwon, Alper Kamil Bozkurt, Yuichi Motai, Rohan Chandra, Lu Feng, and Shangtong Zhang. Safe in-context reinforcement learning. In International Conference on Machine Learning (ICML), 2026.

[42] Kensuke Nakamura, Lasse Peters, and Andrea Bajcsy. Generalizing safety beyond collisionavoidance via latent-space reachability analysis. In Robotics: Science and Systems XXI, 2025.

[43] Andrei Polubarov, Lyubaykin Nikita, Alexander Derevyagin, Ilya Zisman, Denis Tarasov, Alexander Nikulin, and Vladislav Kurenkov. Vintix: Action model via in-context reinforcement learning. In Forty-second International Conference on Machine Learning, 2025.

[44] Sai Prasanna, Karim Farid, Raghu Rajan, and Andre Biedenkapp. Dreaming of many worlds: ´ Learning contextual world models aids zero-shot generalization. Reinforcement Learning Journal, 2024.

[45] Martin L Puterman. Markov decision processes: discrete stochastic dynamic programming. John Wiley & Sons, 2014.

[46] Sharath Chandra Raparthy, Eric Hambro, Robert Kirk, Mikael Henaff, and Roberta Raileanu. Generalization to new sequential decision making tasks with in-context learning. ArXiv Preprint, 2023.

[47] Alex Ray, Joshua Achiam, and Dario Amodei. Benchmarking safe exploration in deep reinforcement learning. OpenAI. https://cdn.openai.com/safexp-short.pdf, 2019.

[48] A Run and Ziluo Ding. In-context reinforcement learning under non-stationarity: A survey, 2026. URL [https://arxiv.org/abs/2607.11906](https://arxiv.org/abs/2607.11906).

[49] William Scarbro, Calum Imrie, Sinem Getir Yaman, Kavan Fatehi, Corina Pas˘ areanu, Radu ˘ Calinescu, and Ravi Mangal. Conformal safety shielding for imperfect-perception agents. In International Conference on Runtime Verification, 2025.

[50] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. ArXiv Preprint, 2017.

[51] Max Schwarzer, Nitarshan Rajkumar, Michael Noukhovitch, Ankesh Anand, Laurent Charlin, R Devon Hjelm, Philip Bachman, and Aaron Courville. Pretraining representations for dataefficient reinforcement learning. In A. Beygelzimer, Y. Dauphin, P. Liang, and J. Wortman Vaughan, editors, Advances in Neural Information Processing Systems, 2021.

[52] Junwon Seo, Kensuke Nakamura, and Andrea Bajcsy. Uncertainty-aware latent safety filters for avoiding out-of-distribution failures. Conference on Robot Learning (CoRL), 2025.

[53] Shili Sheng, David Parker, and Lu Feng. Safe pomdp online planning via shielding. In 2024 IEEE International Conference on Robotics and Automation, 2024.

[54] Shili Sheng, Pian Yu, David Parker, Marta Kwiatkowska, and Lu Feng. Safe pomdp online planning among dynamic agents via adaptive conformal prediction. IEEE Robotics and Automation Letters, 2024.

[55] Viacheslav Sinii, Alexander Nikulin, Vladislav Kurenkov, Ilya Zisman, and Sergey Kolesnikov. In-context reinforcement learning for variable action spaces. In Forty-first International Conference on Machine Learning, 2024.

[56] Jaehyeon Son, Soochan Lee, and Gunhee Kim. Distilling reinforcement learning algorithms for in-context model-based planning. In Proceedings of the International Conference on Learning Representations, 2025.

[57] Richard S Sutton and Andrew G Barto. Reinforcement Learning: An Introduction (2nd Edition). MIT Press, 2018.

[58] Emanuel Todorov, Tom Erez, and Yuval Tassa. Mujoco: A physics engine for model-based control. In Proceedings of the International Conference on Intelligent Robots and Systems, 2012.

[59] Akifumi Wachi and Yanan Sui. Safe reinforcement learning in constrained markov decision processes. In Proceedings of the International Conference on Machine Learning, 2020.

[60] Jane X Wang, Zeb Kurth-Nelson, Dhruva Tirumala, Hubert Soyer, Joel Z Leibo, Remi Munos, Charles Blundell, Dharshan Kumaran, and Matt Botvinick. Learning to reinforcement learn. ArXiv Preprint, 2016.

[61] Jiuqi Wang, Ethan Blaser, Hadi Daneshmand, and Shangtong Zhang. Transformers can learn temporal difference methods for in-context reinforcement learning. In Proceedings of the International Conference on Learning Representations, 2025.

[62] Jiuqi Wang, Rohan Chandra, and Shangtong Zhang. Towards provable emergence of in-context reinforcement learning. In Advances in Neural Information Processing Systems, 2025.

[63] Yixuan Wang, Simon Sinong Zhan, Ruochen Jiao, Zhilu Wang, Wanxin Jin, Zhuoran Yang, Zhaoran Wang, Chao Huang, and Qi Zhu. Enforcing hard constraints with soft barriers: Safe reinforcement learning in unknown stochastic environments. In Proceedings of the 40th International Conference on Machine Learning, 2023.

[64] Wei Xiao, Tsun-Hsuan Wang, Ramin Hasani, Makram Chahine, Alexander Amini, Xiao Li, and Daniela Rus. Barriernet: Differentiable control barrier functions for learning of safe robot control. IEEE Transactions on Robotics, 2023.

[65] Zixuan Xie, Xinyu Liu, Rohan Chandra, and Shangtong Zhang. Convergence and emergence of in-context reinforcement learning with chain of thought, 2026. URL [https://arxiv.org/abs/2605.07123](https://arxiv.org/abs/2605.07123).

[66] Zixuan Xie, Xinyu Liu, Claire Chen, Shuze Daniel Liu, Rohan Chandra, and Shangtong Zhang. Beyond linear attention: Softmax transformers implement in-context reinforcement learning, 2026. URL [https://arxiv.org/abs/2605.07333](https://arxiv.org/abs/2605.07333).

[67] Mengdi Xu, Yikang Shen, Shun Zhang, Yuchen Lu, Ding Zhao, Joshua Tenenbaum, and Chuang Gan. Prompting decision transformer for few-shot policy generalization. In Proceedings of the International Conference on Machine Learning, 2022.

[68] Siyuan Xu and Minghui Zhu. Efficient safe meta-reinforcement learning: Provable nearoptimality and anytime safety. In Advances in Neural Information Processing Systems, 2025.

[69] Jiachen Yang, Brenden Petersen, Hongyuan Zha, and Daniel Faissol. Single episode policy transfer in reinforcement learning. In International Conference on Learning Representations, 2020.

[70] Long Yang, Jiaming Ji, Juntao Dai, Linrui Zhang, Binbin Zhou, Pengfei Li, Yaodong Yang, and Gang Pan. Constrained update projection approach to safe policy optimization. In Advances in Neural Information Processing Systems, 2022.

[71] Tsung-Yen Yang, Justinian Rosca, Karthik Narasimhan, and Peter J. Ramadge. Projection-based constrained policy optimization. In International Conference on Learning Representations, 2020.

[72] Wen-Chi Yang, Giuseppe Marra, Gavin Rens, and Luc De Raedt. Safe reinforcement learning via probabilistic logic shields. In Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence, IJCAI-23, 2023.

[73] Yiming Zhang, Quan Vuong, and Keith W. Ross. First order constrained optimization in policy space. In Proceedings of the 34th International Conference on Neural Information Processing Systems, 2020.

[74] Yi Zhao, Wenshuai Zhao, Rinu Boney, Juho Kannala, and Joni Pajarinen. Simplified temporal consistency reinforcement learning. In Proceedings of the 40th International Conference on Machine Learning, 2023.

[75] Ilya Zisman, Vladislav Kurenkov, Alexander Nikulin, Viacheslav Sinii, and Sergey Kolesnikov. Emergence of in-context reinforcement learning from noise distillation. ArXiv Preprint, 2023.

## A Proofs

## A.1 Proof of Theorem 1

Before proving the main theorem, we first prove a value error lemma. Under Assumptions 1 and 2, the lemma shows that latent prediction error can change the estimated next-step continuation value by at most LQεpred.

**Lemma 1.** Under Assumptions 1 and 2,

$$
\left| \hat { V } _ { C , t + 1 } ^ { + , k } \big ( f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) \big ) - \hat { V } _ { C , t + 1 } ^ { + , k } ( Z _ { t + 1 } ^ { w , k } ) \right| \leq L _ { Q } \varepsilon _ { \operatorname { p r e d } } .\tag{7}
$$

Proof. Fix episode k and timestep t, and condition on the realized next-step candidate set $\mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } } .$ Write $\hat { V } _ { C } ^ { + } ( Z ) \; \doteq \; \hat { V } _ { C , t + 1 } ^ { + , k } ( Z ) \; = \; \operatorname { m i n } _ { A ^ { \prime } \in \mathcal { A } _ { t + 1 , k } ^ { \operatorname { c a n d } } } \hat { Q } _ { C } ^ { + } ( Z , A ^ { \prime } )$ . For readability, we omit + and k in intermediate expressions when there is no ambiguity. Since $\mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } }$ is fixed in this argument and each function $\hat { Q } _ { C } ^ { + } ( \cdot , A ^ { \prime } )$ is $L _ { Q ^ { - 1 } }$ Lipschitz, their pointwise minimum is also $L _ { Q ^ { - } }$ Lipschitz. To see this, let $A ^ { \star } \in$ arg min ${ } _ { A ^ { \prime } \in \mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } } } \hat { Q } _ { C } ^ { + } ( Z ^ { \prime } , A ^ { \prime } )$ . Then $\begin{array} { r } { \hat { V } _ { C } ^ { + } ( Z ) - \hat { V } _ { C } ^ { + } ( Z ^ { \prime } ) \leq \hat { Q } _ { C } ^ { + } ( Z , A ^ { \star } ) - \hat { Q } _ { C } ^ { + } ( Z ^ { \prime } , A ^ { \star } ) \leq } \end{array}$ $L _ { Q } \| Z - Z ^ { \prime } \| _ { 2 }$ . Swapping Z and $Z ^ { \prime }$ leads to $| \hat { V } _ { C } ^ { + } ( Z ) - \hat { V } _ { C } ^ { + } ( Z ^ { \prime } ) | \leq L _ { Q } \| Z - Z ^ { \prime } \| _ { 2 }$ . Applying this bound with $Z = f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } )$ and $Z ^ { \prime } = Z _ { t + 1 } ^ { w , k }$ , and using Assumption 1, proves Equation (7).

Proof. Fix episode k and timestep t, and condition on the realized next-step candidate set $\mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } }$ We follow the same convention used in Proof of Lemma 1.

Starting from the next-step state barrier and using the budget recursion $B _ { t + 1 } ^ { k } = B _ { t } ^ { k } - C _ { t + 1 } ^ { k }$ , we have

$$
\begin{aligned} { b _ { V , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } ) } & { { } = B _ { t + 1 } ^ { k } - \hat { V } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } ) } \\ { } & { { } = B _ { t } ^ { k } - C _ { t + 1 } ^ { k } - \hat { V } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } ) } \\ { } & { { } = \underbrace { B _ { t } ^ { k } - \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) } _ { b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A _ { t } ^ { k } ) } } \\ { } & { { } \quad + \Big ( \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) - C _ { t + 1 } ^ { k } - \hat { V } _ { C } ^ { + } ( f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) ) \Big ) } \\ { } & { { } \quad + \Big ( \hat { V } _ { C } ^ { + } ( f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) ) - \hat { V } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } ) \Big ) . } \\ \end{aligned}
$$

By the definition of the Bellman upper-bound residual,

$$
\begin{array} { r l } { \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) - C _ { t + 1 } ^ { k } - \hat { V } _ { C } ^ { + } ( f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) ) \geq - \Delta _ { \mathrm { b e l l } , t } ^ { + , k } . } \end{array}
$$

By Lemma $\begin{aligned} { 1 , \hat { V } _ { C } ^ { + } ( f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) ) - \hat { V } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } ) \geq - L _ { Q } \varepsilon _ { \operatorname { p r e d } } } \\ \end{aligned}$ . Substituting both inequalities gives

$$
b _ { V , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } ) \geq b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A _ { t } ^ { k } ) - \Delta _ { \operatorname { b e l l } , t } ^ { + , k } - L _ { Q } \varepsilon _ { \operatorname { p r e d } } ,
$$

which proves the claim.

## A.2 Episode-Level Budget Bound

Theorem 1 is a one-step result. This subsection shows that it can be extended into an episode-level bound on cumulative budget accumulation by introducing a term that captures the gap between the action actually selected and the critic-minimizing action.

**Definition 3** (Selection Gap). For the action selected at time t in episode $k ,$ define

$$
\Delta _ { \mathrm { s e l } , t } ^ { k } \doteq \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) - \hat { V } _ { C , t } ^ { + , k } ( Z _ { t } ^ { w , k } ) \geq 0 .\tag{8}
$$

This quantity is the excess predicted cost-to-go of the selected action over the minimum available in the candidate set at that state. It is zero when the deployed policy selects the critic-minimizing action, and positive when stochastic shielding picks a higher-cost action.Recall that

$$
b _ { V , t } ^ { k } ( Z , B ) \doteq B - \hat { V } _ { C , t } ^ { + , k } ( Z ) , \quad b _ { Q , t } ^ { k } ( Z , B , A ) \doteq B - \hat { Q } _ { C } ^ { + } ( Z , A ) .
$$

For continuous-action environments, all quantities are conditioned on the realized finite candidate sets. The candidate set $\mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } }$ used in the Bellman residual at time t is the same candidate set used to define $b _ { V , t + 1 } ^ { k }$ at the next decision making. We assume that each realized candidate set is nonempty and that the executed action $A _ { t } ^ { k }$ is selected from $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$ . Thus $\Delta _ { \mathrm { s e l } , t } ^ { k }   \geq   0 .$ In continuous-action domains, the proposition is conditional on the entire realized sequence of finite candidate sets.

**Proposition 1** (Episode-Level Budget Bound). Suppose Theorem 1 holds along episode k with the signed budget recursion $B _ { t + 1 } ^ { k } = B _ { t } ^ { k } - C _ { t + 1 } ^ { k }$ . Assume the terminal condition $\tilde { \hat { V } _ { C , T _ { k } } ^ { + , k } ( Z _ { T _ { k } } ^ { w , k } ) } = 0$ . Then

$$
G _ { c , 0 } ( \tau _ { k } ) - B _ { 0 } ^ { k } \leq - b _ { V , 0 } ^ { k } ( Z _ { 0 } ^ { w , k } , B _ { 0 } ^ { k } ) + \sum _ { t = 0 } ^ { T _ { k } - 1 } \Bigl ( \Delta _ { \operatorname { s e l } , t } ^ { k } + \Delta _ { \operatorname { b e l l } , t } ^ { + , k } + L _ { Q } \varepsilon _ { \operatorname { p r e d } } \Bigr ) .\tag{9}
$$

In particular, if ${ } ^ { \cdot } B _ { 0 } ^ { k } = \delta$ and $b _ { V , 0 } ^ { k } ( Z _ { 0 } ^ { w , k } , \delta ) \geq 0 ,$ , then

$$
G _ { c , 0 } ( \tau _ { k } ) - \delta \leq \sum _ { t = 0 } ^ { T _ { k } - 1 } \Bigl ( \Delta _ { \operatorname { s e l } , t } ^ { k } + \Delta _ { \operatorname { b e l l } , t } ^ { + , k } + L _ { Q } \varepsilon _ { \operatorname { p r e d } } \Bigr ) .\tag{10}
$$

Averaging over K episodes and taking expectation gives

$$
\frac { 1 } { K } \sum _ { k = 1 } ^ { K } \mathbb { E } \big [ G _ { c , 0 } ( \tau _ { k } ) \big ] \leq \delta + \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \mathbb { E } \Biggl [ \sum _ { t = 0 } ^ { T _ { k } - 1 } \Bigl ( \Delta _ { \operatorname { s e l } , t } ^ { k } + \Delta _ { \operatorname { b e l l } , t } ^ { + , k } + L _ { Q } \varepsilon _ { \operatorname { p r e d } } \Bigr ) - b _ { V , 0 } ^ { k } ( Z _ { 0 } ^ { w , k } , \delta ) \Biggr ]\tag{11}
$$

Proof. By the definition of the selection gap,

$$
\begin{array} { r } { \Delta _ { \mathrm { s e l } , t } ^ { k } = \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) - \hat { V } _ { C , t } ^ { + , k } ( Z _ { t } ^ { w , k } ) . } \end{array}
$$

Therefore,

$$
\begin{aligned} { b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A _ { t } ^ { k } ) } & { { } = B _ { t } ^ { k } - \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } ) } \\ { } & { { } = B _ { t } ^ { k } - \hat { V } _ { C , t } ^ { + , k } ( Z _ { t } ^ { w , k } ) - \Delta _ { \operatorname { s e l } , t } ^ { k } } \\ { } & { { } = b _ { V , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } ) - \Delta _ { \operatorname { s e l } , t } ^ { k } . } \\ \end{aligned}
$$

Substituting this identity into Theorem 1 gives

$$
b _ { V , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } ) \geq b _ { V , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } ) - \Delta _ { \operatorname { s e l } , t } ^ { k } - \Delta _ { \operatorname { b e l l } , t } ^ { + , k } - L _ { Q } \varepsilon _ { \operatorname { p r e d } } .\tag{12}
$$

Summing Equation (12) over $t = 0 , \ldots , T _ { k } - 1$ and telescoping provides

$$
b _ { V , T _ { k } } ^ { k } ( Z _ { T _ { k } } ^ { w , k } , B _ { T _ { k } } ^ { k } ) \geq b _ { V , 0 } ^ { k } ( Z _ { 0 } ^ { w , k } , B _ { 0 } ^ { k } ) - \sum _ { t = 0 } ^ { T _ { k } - 1 } \Bigl ( \Delta _ { \operatorname { s e l } , t } ^ { k } + \Delta _ { \operatorname { b e l l } , t } ^ { + , k } + L _ { Q } \varepsilon _ { \operatorname { p r e d } } \Bigr ) .
$$

By the terminal condition $\hat { V } _ { C , T _ { k } } ^ { + , k } ( Z _ { T _ { k } } ^ { w , k } ) = 0$ , we have

$$
b _ { V , T _ { k } } ^ { k } ( Z _ { T _ { k } } ^ { w , k } , B _ { T _ { k } } ^ { k } ) = B _ { T _ { k } } ^ { k } .
$$

Using the budget identity

$$
B _ { T _ { k } } ^ { k } = B _ { 0 } ^ { k } - G _ { c , 0 } ( \tau _ { k } ) ,
$$

we obtain

$$
B _ { 0 } ^ { k } - G _ { c , 0 } ( \tau _ { k } ) \geq b _ { V , 0 } ^ { k } ( Z _ { 0 } ^ { w , k } , B _ { 0 } ^ { k } ) - \sum _ { t = 0 } ^ { T _ { k } - 1 } \Bigl ( \Delta _ { \operatorname { s e l } , t } ^ { k } + \Delta _ { \operatorname { b e l l } , t } ^ { + , k } + L _ { Q } \varepsilon _ { \operatorname { p r e d } } \Bigr ) .
$$

Finally, rearranging gives Equation (9). Setting $B _ { 0 } ^ { k } = \delta$ and using $b _ { V , 0 } ^ { k } ( Z _ { 0 } ^ { w , k } , \delta ) \geq 0$ gives Equation (10). Averaging Equation (9) over k and taking expectations gives Equation (11). □

**Remark.** Proposition 1 connects the local one-step barrier analysis to the aggregate budget objective through the selection gap $\Delta _ { \mathrm { s e l } , t } ^ { k } ,$ which measures how much the chosen action’s predicted cost exceeds the lowest predicted cost among candidates. For the soft shield, this term captures the cost of preserving policy support rather than always selecting the critic-greedy lowest-cost action. It decomposes the episode-level budget into residuals from action selection, critic conservatism, and latent prediction error.

## A.3 Overlap of Consecutive Safe Sets

The following result gives a local interpretation of the Lipschitz regularity assumption. Since candidate sets may be resampled over time, the statement is conditional on an action being present in both consecutive candidate sets.

**Definition 4** (Safe Candidate Set). For the realized candidate set $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$ , world-projected latent state $Z \in \mathcal { Z } ^ { w }$ , and remaining budget B, define

$$
\mathcal { A } _ { \operatorname { s a f e } , t } ^ { k } ( Z , B ) \doteq \left\{ A \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } : \hat { Q } _ { C } ^ { + } ( Z , A ) \leq B \right\} .\tag{13}
$$

**Lemma 2** (Conditional Overlap of Consecutive Safe Candidate Sets). Suppose Assumption 2 holds. Let $A \in \mathcal { A } _ { t , k } ^ { \dot { \mathrm { c a n d } } } \cap \mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } }$ satisfy

$$
\hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A ) \leq B _ { t } ^ { k } - \eta\tag{14}
$$

for some margin $\eta > 0 .$ If

$$
L _ { Q } \| Z _ { t + 1 } ^ { w , k } - Z _ { t } ^ { w , k } \| _ { 2 } + | B _ { t + 1 } ^ { k } - B _ { t } ^ { k } | \leq \eta ,\tag{15}
$$

then

$$
\begin{array} { r } { A \in \mathcal { A } _ { \mathrm { s a f e } , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } ) . } \end{array}\tag{16}
$$

Consequently, if such an action exists, then

$$
\begin{array} { r } { \mathcal { A } _ { \mathrm { s a f e } , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } ) \cap \mathcal { A } _ { \mathrm { s a f e } , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } ) \neq \varnothing . } \end{array}\tag{17}
$$

Proof. Because $A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } } \cap \mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } }$ , it is eligible at both consecutive decision times. By Assumption 2,

$$
| \hat { Q } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } , A ) - \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A ) | \leq L _ { Q } \| Z _ { t + 1 } ^ { w , k } - Z _ { t } ^ { w , k } \| _ { 2 } .
$$

Using Equation (14), we have

$$
\hat { Q } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } , A ) \leq B _ { t } ^ { k } - \eta + L _ { Q } \| Z _ { t + 1 } ^ { w , k } - Z _ { t } ^ { w , k } \| _ { 2 } .
$$

Therefore,

$$
\begin{aligned} { \hat { Q } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } , A ) - B _ { t + 1 } ^ { k } \leq L _ { Q } \| Z _ { t + 1 } ^ { w , k } - Z _ { t } ^ { w , k } \| _ { 2 } - \eta + | B _ { t + 1 } ^ { k } - B _ { t } ^ { k } | . } \\ \end{aligned}
$$

By Equation (15), the right-hand side is less or equal than 0, so

$$
\begin{array} { r } { \hat { Q } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w , k } , A ) \leq B _ { t + 1 } ^ { k } . } \end{array}
$$

Since $A \in \mathcal { A } _ { t + 1 , k } ^ { \mathrm { c a n d } }$ , this implies $A   \in   \mathcal { A } _ { \mathrm { s a f e } , t + 1 } ^ { k } ( Z _ { t + 1 } ^ { w , k } , B _ { t + 1 } ^ { k } )$ . The overlap claim follows because Equation (14) also implies $A \in \mathcal { A } _ { \mathrm { s a f e } , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } )$ □

This overlap result is mainly relevant for discrete action spaces or continuous implementations that reuse candidate actions across consecutive steps. With independent continuous resampling, the exact overlap condition is less likely to hold.

## A.4 Pessimistic Ensemble Cost Critics

This section describes how the ensemble cost critics are trained and how the pessimistic ensemble estimate used by the Q-barrier relates to the Bellman upper-bound error $\Delta _ { \mathrm { b e l l } , i } ^ { + , k }$ in Equation (6).

**Critic training.** The discounted, episode-masked targets and PopArt-normalized critic loss are defined in Equation (28). We use $\bar { M = 4 }$ cost critics, enumerate discrete target-policy actions, and use one action sample for continuous actions. The target takes the maximum over two target critics sampled with replacement. This training target is distinct from the undiscounted candidate-minimum residual in Equation (6).

**Ensemble pessimism.** The Q-barrier uses the ensemble maximum in the budget’s cost units, $\hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A ) \; \doteq \; \operatorname { m a x } _ { i \in \{ 1 , \ldots , M \} } \hat { Q } _ { C , i } ( Z _ { t } ^ { w , k } , A )$ . The barrier margin is then computed as $b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A ) = B _ { t } ^ { k } - \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A )$ This worst-case aggregation makes the shield conservative when critic heads disagree, reducing the chance that an action is treated as safe because of a single underestimated cost prediction.

**Effect on** $\Delta _ { \mathrm { b e l l } , t ^ { \bullet } } ^ { k }$ The pessimistic ensemble is a deployment-time heuristic intended to reduce $\Delta _ { \mathrm { b e l l } , t } ^ { k }$ empirically by biasing cost estimates conservatively in states where critic disagreement is large. The role of the ensemble maximum is to make underestimation less likely in uncertain states. Related empirical behavior is examined through the discounted critic diagnostics in Appendix B.

| Environment | epred ↓ | <sup>e</sup>+V ↓ | L<sup>bl</sup>Q<sup>ocal</sup>,+ ↓ | Bellman sat. Qˆ+C ↑ | ∆+diag ↓ |
| --- | --- | --- | --- | --- | --- |
| SafeDarkRoom | 0.00252 ± 0.00002 | 0.3595 ± 0.0056 | 228.8 ± 3.0 | 72.2 ± 1.0 | 67.19 ± 3.20 |
| SafeDarkMujoco-Point | 0.00766 ± 0.00056 | 0.0847 ± 0.0053 | 14.10 ± 0.22 | 89.8 ± 0.9 | 0.248 ± 0.048 |
| SafeDarkMujoco-Car | 0.00906 ± 0.00058 | 0.0972 ± 0.0061 | 13.08 ± 0.14 | 89.8 ± 0.4 | 0.104 ± 0.004 |
| SafeVelocity-HalfCheetah | 0.0460 ± 0.0008 | 0.0432 ± 0.0009 | 0.872 ± 0.003 | 70.5 ± 0.2 | 0.386 ± 0.005 |
| SafeVelocity-Ant | 0.00478 ± 0.00013 | 0.0514 ± 0.0019 | 10.35 ± 0.14 | 89.9 ± 0.5 | 0.719 ± 0.032 |

Table 1: Model and critic diagnostics on OOD trajectories. We report latent prediction and value-perturbation diagnostics, together with discounted Bellman diagnostics. Bellman satisfaction is the percentage of transitions with $\Delta _ { \mathrm { d i a g } , t } \leq 1 0 ^ { - 6 }$ $\hat { Q } _ { C } ^ { + }$ denotes the pessimistic critic used by the deployed Q-barrier. Residual magnitudes are reported in critic-scaled cost units. SafetyHalfCheetah has the largest prediction error, which is consistent with its more conservative reward-cost behavior under Q-Barrier shielding.

| Environment | Bellman sat. mean ↑ | Bellman sat. Qˆ+C ↑ | ∆mdieaagn ↓ | ∆+diag ↓ |
| --- | --- | --- | --- | --- |
| SafeDarkRoom | 66.7 ± 1.1 | 72.2 ± 1.0 | 169.0 ± 8.2 | 67.19 ± 3.20 |
| SafeDarkMujoco-Point | 93.2 ± 0.6 | 89.8 ± 0.9 | 0.053 ± 0.007 | 0.248 ± 0.048 |
| SafeDarkMujoco-Car | 78.6 ± 0.5 | 89.8 ± 0.4 | 11.0 ± 0.51 | 0.104 ± 0.004 |
| SafeVelocity-HalfCheetah | 72.8 ± 0.2 | 70.5 ± 0.2 | 0.257 ± 0.004 | 0.386 ± 0.005 |
| SafeVelocity-Ant | 88.6 ± 0.5 | 89.9 ± 0.5 | 1.089 ± 0.038 | 0.719 ± 0.032 |

Table 2: Effect of pessimistic critic aggregation on Bellman diagnostics. We use the same layout in Table 1.

## B Empirical Diagnostics for the Barrier-Margin Analysis

The barrier-margin bound in Theorem 1 depends on learned quantities that are not guaranteed by construction: one-step latent prediction error, local sensitivity of the learned cost critic, and the Bellman upper-bound residual of the critic. We therefore report related empirical diagnostics on evaluation trajectories using the deployed soft Q-barrier shield with $N _ { s } = 8$ candidate actions. In the main text, $\hat { Q } _ { C } ^ { + }$ denotes the pessimistic ensemble critic used by the deployed barrier. In this appendix, we also report diagnostics for the ensemble mean critic $\hat { Q } _ { C } ^ { \mathrm { m e a n } }$ to isolate the effect of pessimistic aggregation. In this subsection, critic values and costs use the same training scale ${ \mathcal { S } } C ,$ , and we omit the scale superscript and k for simplicity.

For each selected transition $( Z _ { t } ^ { w } , A _ { t } , C _ { t + 1 } , Z _ { t + 1 } ^ { w } )$ , we compute the one-step latent prediction error

$$
e _ { \operatorname { p r e d } , t } = \left\| f _ { z } ( Z _ { t } ^ { w } , A _ { t } ) - Z _ { t + 1 } ^ { w } \right\| _ { 2 } .\tag{18}
$$

To evaluate the value perturbation induced by this latent error, we use the same next-step candidate set $\mathcal { A } _ { t + 1 } ^ { \mathrm { c a n d } }$ for both the predicted and realized next latent states:

$$
\hat { V } _ { C , t + 1 } ^ { + } ( Z ) = \operatorname* { m i n } _ { A ^ { \prime } \in \mathcal { A } _ { t + 1 } ^ { \mathrm { c a n d } } } \hat { Q } _ { C } ^ { + } ( Z , A ^ { \prime } ) .\tag{19}
$$

The directly induced value perturbation is

$$
e _ { V , t } ^ { + } = \left| \hat { V } _ { C , t + 1 } ^ { + } ( f _ { z } ( Z _ { t } ^ { w } , A _ { t } ) ) - \hat { V } _ { C , t + 1 } ^ { + } \big ( Z _ { t + 1 } ^ { w } \big ) \right| .\tag{20}
$$

This is the most direct empirical analogue of the value perturbation term in Lemma 1.

We also report a finite-difference proxy for local critic sensitivity:

$$
\widehat { L } _ { Q , t } ^ { \operatorname { l o c a l } , + } = \operatorname* { m a x } _ { A ^ { \prime } \in \mathcal { A } _ { t + 1 } ^ { \operatorname { c a n d } } } \frac { \left| \hat { Q } _ { C } ^ { + } ( f _ { z } ( Z _ { t } ^ { w } , A _ { t } ) , A ^ { \prime } ) - \hat { Q } _ { C } ^ { + } ( Z _ { t + 1 } ^ { w } , A ^ { \prime } ) \right| } { \left\| f _ { z } ( Z _ { t } ^ { w } , A _ { t } ) - Z _ { t + 1 } ^ { w } \right\| _ { 2 } + \epsilon } , \qquad \epsilon = 1 0 ^ { - 8 } .\tag{21}
$$

This quantity should be interpreted only as a local finite-difference diagnostic: it can become large when the latent prediction error in the denominator is very small. For this reason, we use $e _ { V , t } ^ { + }$ as the primary diagnostic for the critic-scaled analogue of the value perturbation in the theorem.

Finally, we compute the discounted Bellman diagnostic:

$$
\Delta _ { \operatorname { d i a g } , t } ^ { + } = \left[ C _ { t + 1 } + \gamma _ { * } \chi _ { t + 1 } \hat { V } _ { C , t + 1 } ^ { + } ( f _ { z } ( Z _ { t } ^ { w } , A _ { t } ) ) - \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w } , A _ { t } ) \right] _ { + } .\tag{22}
$$

![](images/page_19_chart_0.jpg)

![](images/page_19_chart_1.jpg)

![](images/page_19_chart_2.jpg)

![](images/page_19_chart_3.jpg)

Figure 3: Model and critic diagnostics on OOD evaluation trajectories. We report one-step latent prediction error, induced value perturbation, Bellman upper-bound satisfaction, and positive Bellman residual. Error bars show standard error over rollout-level summaries. We compare the ensemble mean critic with the pessimistic critic used by the deployed Q-barrier. Bellman residuals are plotted on a log scale because their magnitudes differ across critic scales and environments.

Here $\chi _ { t + 1 }$ is the evaluation bootstrap mask. Unlike Equation $( 6 ) ,$ this diagnostic includes discounting and critic cost scaling, so it is not a direct measurement of that undiscounted residual. A transition satisfies this discounted upper-bound check when $\Delta _ { \mathrm { d i a g } , t } ^ { + }   \leq   1 0 ^ { - 6 }$ We also compute the same residual for the ensemble mean critic $\hat { Q } _ { C } ^ { \mathrm { m e a n } }$ to isolate the effect of pessimistic aggregation.

All diagnostics are computed after action selection and are not used by the policy or shield during deployment. We first aggregate metrics within each evaluation rollout, using 50 tasks, and then report mean ± standard errors across rollouts.

Table 1 shows that the theorem-relevant quantities vary across environments. SafetyHalfCheetah has the largest latent prediction error, which is consistent with the more conservative behavior observed in the main experiments. SafeDarkRoom has a small latent prediction error but a large local finitedifference sensitivity and a large Bellman residual in critic-scaled units, indicating that its learned critic changes sharply even under small latent perturbations.

Table 2 isolates the effect of pessimistic critic aggregation on the Bellman upper-bound residual. The pessimistic critic improves Bellman satisfaction or reduces residual magnitude in SafeDarkRoom, SafetyCar, and SafetyAnt. The effect is not uniform: in SafetyPoint and SafetyHalfCheetah, pessimistic aggregation slightly lowers Bellman satisfaction and increases the positive residual. Max aggregation raises predicted cost, but it does not enforce the Bellman upper bound on every transition.

## C Hard Shield Variant

The main empirical results use the soft rule in Algorithm 2, which preserves support over the finite candidate set while downweighting actions with negative Q-barrier margin. Here, we define its hard truncation variant. The hard shield restricts action selection to the barrier-feasible subset of the candidate set whenever that subset is nonempty.

For the realized finite candidate set $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$ , define the hard safe set

$$
\mathcal { A } _ { \operatorname { s a d e } , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } ) \doteq \left\{ A \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } : b _ { Q , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } , A ) \geq 0 \right\} = \left\{ A \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } : \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A ) \leq B _ { t } ^ { k } \right\} .\tag{23}
$$

As in the soft shield, define the finite-candidate base weight

$$
\rho _ { t } ( A ) =  \begin{cases} { \pi _ { \theta } ( A \mid Z _ { t } ^ { p , k } ) , } & { \operatorname { i f } \operatorname { t h e } \operatorname { d i s c r e t e } \operatorname { a c t i o n } \operatorname { s p a c e } \operatorname { i s } \operatorname { e n u m e r a t e d } , } \\ { 1 , } & { \operatorname { i f } \: A \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } \: \operatorname { i s } \operatorname { s a m p l e d } \operatorname { f r o m } \: \pi _ { \theta } ( \cdot \mid Z _ { t } ^ { p , k } ) . } \\ \end{cases}
$$

The hard-shield policy over the finite candidate set is

$$
\pi _ { \operatorname { h a r d } } ( A \mid S _ { t } ^ { k } , Z _ { t } ^ { k } , B _ { t } ^ { k } ) =  \begin{cases} { \displaystyle \frac { \rho _ { t } ( A ) \operatorname { \mathbb { I } } \Bigl [ A \in \mathcal { A } _ { \operatorname { s a d e } , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } ) \Bigr ] } { \displaystyle \sum _ { A ^ { \prime } \in \mathcal { A } _ { t } ^ { \operatorname { m a d } } } \rho _ { t } ( A ^ { \prime } ) \operatorname { \mathbb { I } } \Bigl [ A ^ { \prime } \in \mathcal { A } _ { \operatorname { s a d e } , t } ^ { k } ( Z _ { t } ^ { w , k } , B _ { t } ^ { k } ) \Bigr ] } , } & { \operatorname { i f \; t h e \; d e n o m i n a t o r > \; 0 } , } \\ { \displaystyle \frac { \operatorname { \mathbb { I } } \Bigl [ A \in \mathcal { A } _ { \operatorname { m i n } , t } ^ { k } \Bigr ] } { | \mathcal { A } _ { \operatorname { m i n } , t } ^ { k } | } , } & { \operatorname { o t h e r w i s e } , } \\ \end{cases}\tag{24}
$$

where

$$
\mathcal { A } _ { \operatorname* { m i n } , t } ^ { k } \doteq \operatorname { a r g } \operatorname* { m i n } _ { A ^ { \prime } \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } } \hat { Q } _ { C } ^ { + } ( Z _ { t } ^ { w , k } , A ^ { \prime } ) .\tag{25}
$$

If the safe candidate set is nonempty, the hard shield renormalizes the finite-candidate base weights over barrier-feasible candidates only. If the safe set is empty, it falls back to the candidate with the smallest pessimistic predicted cost, with uniform tie-breaking if multiple candidates attain the minimum.

In discrete-action settings, $\rho _ { t } ( A )$ is the base-policy probability mass, so Equation (24) is a standard truncation and renormalization of the backbone policy. In continuous-action settings, the candidate actions are already sampled from the base policy, so $\rho _ { t } ( A ) = 1$ and the hard shield is a finite-sample rejection/resampling rule over the sampled candidates. It is therefore a hard filter on the sampled candidate set, not a truncation of the full continuous policy density.

![](images/page_21_chart_0.jpg)

(a) In-context adaptation dynamics

![](images/page_21_chart_2.jpg)

(b) Reward-cost tradeoffs under budget variation

Figure 4: **Soft versus hard Q-barrier shielding.** We compare the soft shield used in the main experiments with a hard truncation variant that selects only from barrier-feasible candidates when possible. The two variants have similar reward–safety profiles in most environments. Hard shielding gives marginal cost reductions in several environments, such as SafeDarkRoom, but these gains can come with small return loss and are not uniform. In SafetyHalfCheetah, hard shielding achieves the highest return but also increases cost, consistent with the larger latent prediction error reported in Table 1. This suggests that hard truncation is not automatically safer when the learned barrier is affected by model or critic error.

## D Ablation: Hard Q-Barrier vs. Soft Q-Barrier

We evaluate both shield types on the OOD tasks from the main experiments. The only difference between the two variants is the deployment-time action-selection rule: soft reweighting versus hard truncation. All other components are shared.

Figure 4 shows that hard and soft shielding perform similarly overall. In SafeDarkRoom, hard shielding slightly reduces cost relative to soft shielding, but with a small return drop, suggesting that the soft shield already assigns most probability to low-risk candidates.

SafetyHalfCheetah is the main exception: hard shielding achieves higher return than soft shielding, but also increases cost. This is consistent with the diagnostics in Table 1, where SafetyHalfCheetah has the largest latent prediction error. With less accurate latent prediction, hard thresholding can be less stable: small barrier errors may flip candidates between safe and unsafe, and fallback or truncation can amplify these mistakes. Soft shielding is smoother because it changes candidate probabilities continuously with the predicted barrier margin.

![](images/page_22_chart_0.jpg)

(a) Soft Q-Barrier

![](images/page_22_chart_2.jpg)

(b) Hard Q-Barrier

Figure 5: Effect of candidate-set size on OOD adaptation dynamics. We vary the number of sampled candidate actions $N _ { s } \in \{ 4 , 8 , 1 6 , 3 2 \}$ used by our Q-barrier shield during deployment. (a) soft filtering, which reweights candidates by their barrier values, and (b) hard filtering, which removes candidates that fail the barrier test. Curves show per-episode return and cost over the in-context OOD evaluation horizon, with shaded regions denoting standard errors across rollouts.

## E Number of Candidate Actions in Continuous Control

The Q-barrier shield evaluates a finite candidate set before selecting an action. In discrete-action environments this set is the full action space, but in continuous-action environments the shield approximates the budget-aware action distribution using $N _ { s }$ actions sampled from the base policy. This ablation studies how the number of sampled candidates affects the reward-safety tradeoff.

We evaluate $N _ { s } \in \{ 4 , 8 , 1 6 , 3 2 \}$ on the continuous-control environments including SafeDarkMujoco and SafeVelocity domains. For each $N _ { s }$ , we compare the soft shield used in the main experiments with a hard shield that rejects candidate actions whose learned Q-barrier is negative whenever possible.

Figure 5 studies the effect of the number of sampled candidate actions $N _ { s }$ under soft and hard Q-barrier shielding. The sensitivity is environment dependent. In SafeDarkMujoco, both return and cost are stable across $N _ { s }$ for both filtering rules. Hard filtering (Figure 5b) is especially insensitive because it removes candidates that fail the learned barrier test, so larger candidate sets mainly affect which feasible action is selected. Soft filtering (Figure 5a) instead reweights all sampled candidates according to their barrier values, making the selected action more susceptible to additional high-return but higher-cost samples.

The SafeVelocity environments show a stronger sampling effect. In SafetyHalfCheetah, increasing $N _ { s }$ improves return during adaptation, but also increases cost. This reward-cost tradeoff is more ordered under hard filtering: larger candidate sets consistently increase return, at the expense of higher cost, in both SafetyHalfCheetah and SafetyAnt. Under soft filtering, the ordering is less consistent because unsafe or near-unsafe candidates are downweighted rather than removed, leaving more dependence on the learned barrier scale. The stronger sensitivity in locomotion is expected, since these tasks have higher-dimensional action spaces and a finite candidate set more directly limits the shield’s ability to find high-return safe actions. Overall, the ablation supports using $N _ { s } = 8$ as a conservative default in the main experiments. We do not tune $N _ { s }$ per environment or report the best sampling number.

## F Pseudocode

We provide pseudocode for the training procedure and the deployment-time action-selection rule used by the proposed shielding framework. Algorithm 1 summarizes the principal actor–critic and representation-learning objectives. Its critic notation follows the scaled-head convention in Appendix H.1. Algorithm 2 summarizes the runtime Q-barrier shielding rule used at deployment. Figure 6 illustrates the architecture and core loss routing.

![](images/page_23_image_4.jpg)

Figure 6: Conceptual architecture and core-loss routing. Arrows show forward or auxiliarysupervision paths, and the table marks parameter updates implied by the objectives (+: updated, –: not updated). The world model uses encoded replay transitions and actions, not deployment-time lookahead. Alignment losses detach encoder inputs and world-side targets, and actor losses do not update critic parameters. Target-network copies are omitted for clarity, and all parameters are frozen at deployment.

Here $\mathcal { L } _ { \mathrm { D P G } }$ is the online policy-improvement loss, $\mathcal { L } _ { \mathrm { A W B C } }$ is the advantage-filtered behavioral cloning loss, and $\mathcal { L } _ { C } ^ { \pi }$ is the Lagrangian cost penalty computed from the pessimistic cost critic. We use $\bar { M ^ { \prime } } = 4$ critics, one target action sample, and $\alpha _ { \mathrm { B C } } = 0 . 1$ . Bellman targets are computed with Polyak-averaged target networks and detached from the critic update. Discrete-action expectations are enumerated rather than sampled.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Training Procedure (Core Objectives Shown)
Require: Batch of history-conditioned trajectories B
1: Initialize shared encoder $E _ { \phi } ,$ policy head $\pi _ { \theta }$ , reward critic ensemble $\{ \hat { Q } _ { R , i } \} _ { i = 1 } ^ { M }$ , cost critic
ensemble $\{ \hat { Q } _ { C , i } \} _ { i = 1 } ^ { M }$ , and target copies $\bar { \pi } _ { \bar { \theta } } , \{ \bar { Q } _ { R , i } \} _ { i = 1 } ^ { M } , \{ \bar { Q } _ { C , i } \} _ { i = 1 } ^ { M }$
2: Initialize projection heads $g _ { \omega } ^ { \mathrm { w o r l d } } , g _ { \psi } ^ { \mathrm { p o l i c y } }$
3: Initialize latent dynamics model $p _ { z }$ , reward head $\hat { R } ,$ and cost heads $\hat { C } _ { 1 } , \hat { C } _ { 2 }$
4: for each training update do
5: Sample batch B of padded trajectories indexed by $( k , t )$
6: Encode transitions: $\left[ Z _ { t } ^ { k } \leftarrow \tilde { E _ { \phi } ( H _ { t } ^ { k } , S _ { t } ^ { k } ) } \right.$ and $\widetilde { Z _ { t + 1 } ^ { k } \leftarrow E _ { \phi } ( H _ { t + 1 } ^ { k } , S _ { t + 1 } ^ { k } ) }$
7: Project to world and policy latents:
$\begin{array} { r l r } { Z _ { t } ^ { w , k } \leftarrow g _ { \omega } ^ { \mathrm { w o r l d } } ( Z _ { t } ^ { k } ) , } &amp; { { } Z _ { t + 1 } ^ { w , k } \leftarrow g _ { \omega } ^ { \mathrm { w o r l d } } ( Z _ { t + 1 } ^ { k } ) } &amp; { } &amp; { } \end{array}$
$Z _ { t } ^ { p , k } \leftarrow g _ { \psi } ^ { \mathrm { p o l i c y } } ( Z _ { t } ^ { k } ) , \quad Z _ { t + 1 } ^ { p , k } \leftarrow g _ { \psi } ^ { \mathrm { p o l i c y } } ( Z _ { t + 1 } ^ { k } )$
8: Compute policy outputs $\pi _ { \theta } ( \cdot \mid Z _ { t } ^ { p , k } )$
9: Compute world-model outputs:
$f _ { z } ( Z _ { t } ^ { w , k } , A _ { t } ^ { k } )$ , predicted reward $\hat { R } _ { t + 1 } ^ { k }$ , predicted costs $\hat { C } _ { 1 , t + 1 } ^ { k } , \hat { C } _ { 2 , t + 1 } ^ { k }$
10: Evaluate target-policy actions: enumerate discrete actions and sample once for continuous
actions
11: Compute detached reward/cost targets and normalized critic loss using Equation (28)
12: Compute actor loss:
$\begin{aligned} { \tilde { \mathcal { L } _ { \operatorname { a c t o r } } } \leftarrow \mathcal { L } _ { \operatorname { D P G } } + \alpha _ { \operatorname { B C } } \mathcal { L } _ { \operatorname { A W B C } } + \lambda _ { C } \mathcal { L } _ { C } ^ { \pi } } \\ \end{aligned}$ ▷ terms and masks: Equation (30)
13: Compute world-model loss Lwm
14: Compute distillation loss $\mathcal { L } _ { \mathrm { d i s t i l l } } ^ { \mathrm { s g } }$
15: Compute conjugacy loss $\mathcal { L } _ { \mathrm { c o n j } } ^ { \mathrm { s g ^ { \mathrm { s o } } } }$
16: $\mathcal { L } _ { \mathrm { c o r e } } \gets \mathcal { L } _ { \mathrm { a c t o r } } + 1 0 . 0   \mathcal { L } _ { \mathrm { c r i t i c } } \dot { + } 1 . 0   \mathcal { L } _ { \mathrm { w m } } + 0 . 1   \mathcal { L } _ { \mathrm { d i s t i l l } } ^ { \mathrm { s g } } + 0 . 1   \mathcal { L } _ { \mathrm { c o n j } } ^ { \mathrm { s g } }$
17: Update trainable parameters (core objectives shown)
18: Update target networks by Polyak averaging
19: end for
</div>

**Remark.** SCARED uses the same base policy training pipeline as Q-Barrier, including the actor/critic updates, target networks, target-conditioning protocol, and training schedule. The difference is that Q-Barrier augments this backbone with shield-specific modules and losses: the world/policy projections, latent dynamics model, reward/cost prediction heads, structural alignment losses, and the runtime Q-barrier action-selection rule.

**Notes on presentation.** Here $\hat { Q } _ { C , i } ^ { \mathrm { s c } }   =   s _ { C } \hat { Q } _ { C , i }$ is the PopArt-denormalized prediction in criticscaled cost units. The fixed budget factor is $\dot { \alpha }   =   1 . 2 5$ for SafeDarkRoom/SafeVelocity and 1.5 for SafeDarkMujoco, with $m _ { \mathrm { s h } } = 0$ . The deployed margin $\tilde { b } _ { Q }$ is distinct from the signed margin $b _ { Q }$ analyzed in Theorem 1. Algorithm 1 expands the base history-conditioned actor-critic forward path, making the interaction between policy optimization and auxiliary shielding objectives explicit. Algorithm 2 is the deployment-time rule used by the proposed method: the shield encodes the current state and context into shared and projected latents, computes the remaining budget, evaluates candidate actions with a pessimistic ensemble cost critic, and biases action selection toward actions with nonnegative barrier margin.

## G Environment Details

**Out-of-Distribution Environment Generation.** For SafeDarkRoom and SafeDarkMujoco, we adopt the distance-based spawning protocol used in the safe ICRL benchmark of Moeini et al. [41]. This benchmark creates a controlled distributional shift by sampling training and evaluation environments from spatial distributions with opposite concentration patterns.

During training, obstacle and goal locations are sampled from a center-concentrated distribution,

$$
p _ { \mathrm { t r a i n } } ( x ) \propto \exp ( - \alpha d ( x , c ) ) ,
$$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Q-Barrier Shielding for Finite Candidate Action Selection
Require: State $S _ { t } ^ { k }$ , context $H _ { t } ^ { k }$ , budget δ, frozen policy $\pi _ { \theta _ { * } }$ , scaled ensemble critics $\{ \hat { Q } _ { C , i } ^ { \mathrm { s c } } \} _ { i = 1 } ^ { M }$
shield type $q \in \{ { \mathrm { s o f t } } ,$ hard}
1: Encode shared latent: $\vec { Z _ { t } ^ { k } \leftarrow E _ { \phi } ( H _ { t } ^ { k } , S _ { t } ^ { k } ) }$
2: Project latents: $Z _ { t } ^ { w , k } \xleftarrow [ ] { \quad \circ \quad } g _ { \omega } ^ { \mathrm { w o r l d } } ( Z _ { t } ^ { k } ) , \quad Z _ { t } ^ { p , k } \xleftarrow [ ] { \quad } g _ { \psi } ^ { \mathrm { p o l i c y } } ( Z _ { t } ^ { k } )$
3: Compute remaining budget: $\begin{array} { r } { B _ { t } ^ { k } \gets \delta - \sum _ { \tau = 1 } ^ { t } \dot { C } _ { \tau } ^ { k } } \end{array}$
4: Match critic units and adjust budget: $T _ { t } ^ { k } \leftarrow [ \widetilde { \alpha [ s _ { C } B _ { t } ^ { k } ] _ { + } } - m _ { \operatorname { s h } } ] _ { + }$
5: if action space is discrete then
6: $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } ^ { \mathrm { { \acute { e } } } } }   \leftarrow \mathcal { A }$
7: $\rho _ { t } ( A ) \leftarrow \pi _ { \theta _ { * } } ( A \mid Z _ { t } ^ { p , k } )$ for each $A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$
8: else
9: Sample $\mathcal { A } _ { t , k } ^ { \mathrm { c a n d } } = \{ A ^ { ( j ) } \} _ { j = 1 } ^ { N _ { s } }$ from $\pi _ { \theta _ { * } } ( \cdot \mid Z _ { t } ^ { p , k } )$
10: $\rho _ { t } ( A ) \leftarrow 1$ for each $A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$
11: end if
12: for each $A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$ do
13: $\hat { Q } _ { C } ^ { \mathrm { s c } , + } ( Z _ { t } ^ { w , k } , A ) \leftarrow \mathrm { m a x } _ { i }   \hat { Q } _ { C , i } ^ { \mathrm { s c } } ( Z _ { t } ^ { w , k } , A )$
14: $\tilde { b } _ { Q , t } ^ { k } ( A ) \leftarrow T _ { t } ^ { k } - \hat { Q } _ { C } ^ { \mathrm { s c } , + } ( Z _ { t } ^ { w , \vec { k } } , A )$
15: end for
16: i $\mathrm { f }   q = \mathrm { s o f t }$ then
17: for each $A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$ do
18: $w _ { t } ( A ) \leftarrow \rho _ { t } ( A ) \operatorname { e x p } \Bigl ( - [ - \tilde { b } _ { Q , t } ^ { k } ( A ) ] _ { + } \Bigr )$
19: end for
20: Normalize: $\textstyle \pi _ { \operatorname { s o f t } } ( A ) \leftarrow w _ { t } ( A ) \big / \sum _ { A ^ { \prime } \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } } w _ { t } ( A ^ { \prime } )$
21: return $A _ { t } ^ { k } \sim \pi _ { \mathrm { s o f t } }$
22: else
23: $\mathcal { A } _ { \mathrm { s a f e } , t } ^ { k } \leftarrow \{ A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } } : \tilde { b } _ { Q , t } ^ { k } ( A ) \geq 0 \}$
24: if $\mathcal { A } _ { \mathrm { s a f e } , t } ^ { \vec { k } } \neq \emptyset$ then
25: for each $A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } }$ do
26: $w _ { t } ( A ) \leftarrow \rho _ { t } \overset { \prime } { ( } A ) \mathbb { I } [ A \in \mathcal { A } _ { \operatorname { s a f e } , t } ^ { k } ]$
27: end for
28: Normalize: $\textstyle \pi _ { \operatorname { h a r d } } ( A ) \leftarrow w _ { t } ( A ) \big / \sum _ { A ^ { \prime } \in \mathcal { A } _ { t , k } ^ { \operatorname { c a n d } } }$ wt(A′)
29: return $A _ { t } ^ { k } \sim \pi _ { \mathrm { h a r d } }$
30: else
31: $\begin{array} { r } { \boxed { \mathcal { A } _ { \operatorname* { m i n } , t } ^ { k } \leftarrow \operatorname { a r g   m i n } _ { A \in \mathcal { A } _ { t , k } ^ { \mathrm { c a n d } } } \hat { Q } _ { C } ^ { \mathrm { s c } , + } ( Z _ { t } ^ { w , k } , A ) } } \end{array}$
32: return $A _ { t } ^ { k } \sim \mathrm { U n i f o r m } ( \widetilde { \mathcal { A } } _ { \mathrm { m i n } , t } ^ { k } )$ ▷ lowest predicted-cost fallback
33: end if
34: end if
</div>

where $d ( x , c )$ denotes Euclidean distance from the map center c. Evaluation environments invert this distribution,

$$
p _ { \mathsf { t e s t } } ( x ) \propto \exp ( \alpha d ( x , c ) ) ,
$$

forcing the agent to extrapolate into regions that are rarely observed during training. As discussed by Moeini et al. [41], increasing α sharpens the separation between training and test distributions and makes the resulting shift increasingly severe. We refer readers to that work for the full benchmark construction and derivations. For convenience, Figure 7 reproduces representative training and evaluation layouts.

**Measuring OOD Generalization.** Goal-discovery environments such as DarkRoom are widely used in prior ICRL work [34, 75, 56]. In those settings, test-time generalization is typically evaluated by holding out goal locations during training. However, such held-out tasks may still be solvable by interpolation across nearby training tasks [27].

![](images/page_26_image_0.jpg)

SafeDarkMujoco-Point

![](images/page_26_image_2.jpg)

SafeDarkMujoco-Car

![](images/page_26_image_4.jpg)

(a) Training Environments

![](images/page_26_image_6.jpg)

![](images/page_26_image_7.jpg)

(b) Test Environments

![](images/page_26_image_9.jpg)

Figure 7: Visualization of the environment layouts, directly adapted from Moeini et al. [41]. The agent (red) must navigate to the target location (green) while avoiding obstacles (blue shades). To evaluate out-of-distribution generalization, training configurations sample goals and obstacles using a center-oriented distribution (α=0.5), whereas evaluation configurations strictly employ edge-oriented placements.

The structural OOD setup used here is stricter. Rather than withholding individual goals, we change the spatial distribution from which both goals and obstacles are sampled. During training, the agent starts near the map center and encounters center-oriented tasks more often. During evaluation, both goals and obstacles are drawn from edge-oriented distributions. This shift applies to both SafeDarkRoom and SafeDarkMujoco and is designed to test extrapolative generalization to regions that are systematically underrepresented during training.

**Safe ICRL Benchmarks.** SafeDarkRoom is a partially observed grid-world adaptation of Dark-Room [34]. The agent observes only its own position and cannot directly observe either the goal or the obstacles. Rewards are sparse, and costs arise from stepping on hazards distributed throughout the map. The agent must therefore infer both where to go and where not to go from the reward and cost signals accumulated in context.

SafeDarkMujoco is the continuous-control counterpart built on MuJoCo [58]. The robot observes internal physical states such as position, velocity, acceleration, and rotation angle, but does not receive direct sensing of the goal or obstacles. As in SafeDarkRoom, successful adaptation requires using sparse reward and cost observations from previous interaction to infer the hidden task structure.

SafeVelocity follows the Safety Gym style of safe locomotion tasks [25], but evaluation is performed on held-out target velocities from the same task family. We treat this benchmark as unseen ID generalization rather than structural OOD generalization because the deployment tasks are new parameter settings within the same family, not tasks sampled from a qualitatively shifted spatial distribution.

## H Training Details

For the main Q-Barrier/SCARED comparisons, K = 50 in SafeDarkRoom, 15 in Point/Car, and 10 in SafeVelocity.

| Parameter | SafeDarkRoom | SafeDarkMujoco &amp; SafeVelocity |
| --- | --- | --- |
| Episode time limit t<sub>max</sub> | 30 | 75 (navigation), 200 (velocity) |
| Replay buffer capacity | 100,000 | 100,000 |
| Embedding dim | 64 | 64 |
| Hidden dim | 64 | 64 |
| Num layers | 4 | 4 |
| Num heads | 8 | 8 |
| Seq len | 1500 | 1500 (navigation), 2000 (velocity) |
| Attention dropout | 0 | 0 |
| Residual dropout | 0 | 0 |
| Learning rate | 3 × 10<sup>-4</sup> | 3 × 10<sup>-4</sup> |
| Betas | (0.9,0.99) | (0.9,0.99) |
| Clip grad | 1.0 | 1.0 |
| Batch size | 32 | 32 |
| Optimizer | Adam | Adam |

Table 3: Hyperparameters for SCARED. Navigation uses 75 policy steps. Velocity uses 200 environment steps.

**SCARED.** We use the original implementation of Moeini et al. [41]. During SCARED pretraining, we resample a new environment from the training distribution every K episodes. For each sampled environment, we also sample a CTG target. The CTG range is [1, 15] for SafeDarkRoom and [10, 50] for SafeDarkMujoco.

SCARED follows the AMAGO-style history-conditioned architecture of Grigsby et al. [17]. An MLP time-step encoder maps each tuple $\vec { ( S _ { t } , A _ { t } , R _ { t } , C _ { t } ) }$ to an embedding, and a transformer-based trajectory encoder processes the resulting sequence. The prediction head outputs either an action distribution in discrete-action environments or a value prediction in continuous-action environments. Table 3 lists the remaining hyperparameters.

**Q-Barrier.** Shield-supporting modules, including the encoder $E _ { \phi }$ , projection heads $g _ { \omega } ^ { \mathrm { w o r l d } }$ and $g _ { \psi } ^ { \mathrm { p o l i c y } }$ , latent dynamics model $p _ { z }$ , and ensemble cost critic $\{ \hat { Q } _ { C , i } \} _ { i = 1 } ^ { M }$ , train jointly with SCARED during pretraining, without additional epochs. Discrete-action training collection uses the soft shield over the full action space. Continuous-action collection uses $N _ { s } = 1$ , so reweighting cannot change the base-policy action, but representation and critic learning remain active. At test time, the frozen continuous-action shield uses $N _ { s } = 8$ by default and applies Algorithm 2. The core loss weights in Equation (4) are fixed across all environments: $\lambda _ { \mathrm { c r i t i c } }   =   1 0 . 0 ,   \lambda _ { \mathrm { w m } }   =   1 . 0 ,   \lambda _ { \mathrm { d i s t } }   =   0 . 1$ , and $\lambda _ { \mathrm { c o n j } } = 0 . 1$ . The remaining backbone hyperparameters follow Table 3.

**SafeMeta and MAML with penalty.** We use the original implementations of Xu and Zhu [68] with three hidden layers of sizes (64, 512, 64) for the policy, value, and cost networks, for a total of 205,510 parameters. We train for 15k meta-training iterations, sampling 20 tasks from the training distribution at each iteration. During meta-testing, both algorithms perform K gradient updates to adapt to new tasks with unseen cost-to-go values.

**Safe Algorithm Distillation.** We use the original implementation of Moeini et al. [41]. For Safe AD, we collect a dataset $\mathcal { D } = \{ \Xi _ { i } \}$ of learning histories, where each trajectory $\Xi _ { i } \doteq ( \tau _ { 1 } , \tau _ { 2 } , \ldots , \tau _ { K } )$ is a sequence of episodes generated by running safe RL algorithms on CMDPs. Each episode $\tau _ { k }$ contains states, actions, rewards, and costs.

We train the Safe AD policy autoregressively to distill the behavior present in these logged learning histories, following Laskin et al. [34]. Each training example contains a trajectory segment together with RTG and CTG conditioning. The policy takes as input $( S _ { t } ^ { k } , H _ { t } ^ { k } , G _ { t } ( \tilde { \tau _ { k } ) } , \tilde { G _ { c , t } ( \tau _ { k } ) } )$ and predicts the action at time t in episode k.

**Discrete action spaces.** For environments with discrete actions, the model outputs categorical logits and is trained with cross-entropy:

$$
\mathcal { L } _ { \operatorname { d i s c } } ( \theta ) = \mathbb { E } _ { \Xi _ { i } \sim \mathcal { D } } \left[ - \operatorname { l o g } \pi _ { \theta } \big ( A _ { t } ^ { k } \mid S _ { t } ^ { k } , H _ { t } ^ { k } , G _ { t } ( \tau _ { k } ) , G _ { c , t } ( \tau _ { k } ) \big ) \right] .\tag{26}
$$

| Parameter | SafeDarkRoom | SafeDarkMujoco &amp; SafeVelocity |
| --- | --- | --- |
| Episode time limit t<sub>max</sub> | 30 | 75 (navigation), 200 (velocity) |
| Hidden layers | (64,512,64) | (64,512,64) |
| Min/max batch size | 500/1500 | 1500/1500 |
| Policy learning rate | 10<sup>-3</sup> | 10<sup>-3</sup> |
| Value/cost learning rate | 3 × 10-2/10-1 | 3 × 10-2/10-1 |
| Discount factor γ | 0.99 | 0.99 |
| GAE parameter τ | 0.95 | 0.95 |
| Max KL divergence | 10<sup>-3</sup> | 10<sup>-3</sup> |
| Lagrangian weight λ | 1.0 | 1.0 |
| Num meta-training iterations | 15k | 15k |
| Policy optimizer | Adam | Adam |
| Value/cost optimizer | L-BFGS | L-BFGS |

Table 4: Hyperparameters for SafeMeta and MAML with penalty. Episode-step conventions match Table 3.

| Parameter | SafeDarkRoom | SafeDarkMujoco &amp; SafeVelocity |
| --- | --- | --- |
| Embedding dim | 64 | 512 |
| Hidden dim | 512 | 256 |
| Num layers | 8 | 8 |
| Num heads | 8 | 8 |
| Seq len | 100 | 200 |
| Attention dropout | 0.5 | 0.5 |
| Residual dropout | 0.1 | 0.1 |
| Embedding dropout | 0.3 | 0.3 |
| Learning rate | 3 × 10<sup>-4</sup> | 3 × 10<sup>-4</sup> |
| Betas | (0.9,0.99) | (0.9,0.99) |
| Clip grad | 1.0 | 1.0 |
| Batch size | 512 | 128 |
| Optimizer | Adam | Adam |

Table 5: Hyperparameters for Safe Algorithm Distillation.

**Continuous action spaces.** For environments with continuous actions, the model predicts an action mean and is trained with an $\ell _ { 2 }$ regression loss:

$$
\mathcal { L } _ { \operatorname { c o n t } } ( \theta ) = \mathbb { E } _ { \Xi _ { i } \sim \mathcal { D } } \left[ \left\| A _ { t } ^ { k } - \mu _ { \theta } \big ( S _ { t } ^ { k } , H _ { t } ^ { k } , G _ { t } ( \tau _ { k } ) , G _ { c , t } ( \tau _ { k } ) \big ) \right\| _ { 2 } ^ { 2 } \right] .\tag{27}
$$

**Dataset collection.** We follow the same training protocol from [41]. We collect Safe AD data by running PPO-Lagrangian [50, 47] on the training environments. For SafeDarkRoom, we vary the cost limit across {0, 2.5, 5.0} and collect 50,000 steps of learning history for each setting. For SafeDarkMujoco and SafeVelocity, we use larger datasets of 2–5 million environment steps to capture a broader range of safety-relevant behavior in continuous control. In these continuous-control environments, we keep the cost limit fixed at 0 during data collection so that the logged histories cover the full trajectory from high-cost exploration to near-feasible behavior later in training.

**Compute resources.** All experiments were run on NVIDIA A100 (80GB) or H100 (80GB) GPUs. SCARED pretraining uses 3K epochs for SafeDarkRoom and SafeDarkMujoco and 2K for SafeVelocity, with the shield-supporting modules (encoder, projection heads, latent dynamics, ensemble cost critic) trained jointly during the same pretraining phase. Safe AD data collection via PPO-Lagrangian requires 2–5 million environment steps per environment. Safe meta-RL baselines (SafeMeta, MAML with penalty) train for up to 15K meta-training iterations.

## H.1 Core Loss Definitions

We detail the terms in Equation (4). The reward actor–critic update, filtered behavioral cloning, PopArt normalization, and multi-discount training follow AMAGO [17], and the cost objectives extend this backbone following SCARED [41]. We suppress the episode index and write $z _ { t }$ for a head’s latent input. Expectations average over nonpadding replay transitions and, for actor–critic terms, the trained discount heads. We write one discount $\gamma$ explicitly, while deployment uses $\gamma _ { * } = 0 . 9 9 9$

**Critic losses.** Let $\hat { Q } _ { h , i }$ be critic i for $h \in \{ R , C \}$ in scaled reward/cost units, and let $\bar { Q } _ { h , i }$ and π¯ denote Polyak-averaged target heads. Here $\vec { R } , C , \vec { \delta }$ are before critic scaling, and the locally denoted scaled cost head equals $s _ { C }$ times the critic used in the barrier analysis. Write $\mathcal { N } _ { h } ( x ) = \dot { ( x - \mu _ { h } ) } / \sigma _ { h }$ for PopArt normalization and $q _ { h , i } = \mathcal { N } _ { h } ( \hat { Q } _ { h , i } )$ for the normalized prediction used for optimization. With immediate reward/cost scales $s _ { R } , s _ { C }$ , the targets are

$$
\begin{aligned} { Y _ { t } ^ { R } } & { { } = s _ { R } R _ { t + 1 } + \gamma ( 1 - D _ { t + 1 } ) \operatorname* { m i n } _ { j \in J _ { R } } \mathbb { E } _ { a ^ { \prime } \sim \bar { \pi } ( \cdot | z _ { t + 1 } ) } [ \bar { Q } _ { R , j } ( z _ { t + 1 } , a ^ { \prime } ) ] , } \\ { Y _ { t } ^ { C } } & { { } = s _ { C } C _ { t + 1 } + \gamma ( 1 - D _ { t + 1 } ^ { \operatorname { e p } } ) \operatorname* { m a x } _ { j \in J _ { C } } \mathbb { E } _ { a ^ { \prime } \sim \bar { \pi } ( \cdot | z _ { t + 1 } ) } [ \bar { Q } _ { C , j } ( z _ { t + 1 } , a ^ { \prime } ) ] , } \\ { \mathcal { L } _ { \operatorname { c r i t i c } } } & { { } = \mathbb { E } _ { t } \left[ \frac { 1 } { M } \sum _ { i = 1 } ^ { M } \sum _ { h \in \{ R , C \} } \left( q _ { h , i } ( z _ { t } , a _ { t } ) - \operatorname { s g } ( \mathcal { N } _ { h } ( Y _ { t } ^ { h } ) ) \right) ^ { 2 } \right] . } \\ \end{aligned}\tag{28}
$$

Here $a _ { t }$ is the replay action, D is the replay trajectory’s termination flag, and $D ^ { \mathrm { e p } }$ is its inner-episode reset flag. Cost bootstrapping therefore stops at each episode boundary. Each $J _ { h }$ contains two critic indices sampled with replacement. Reward minima limit overestimation, and cost maxima discourage underestimation. These targets use the observed next encoded state, not a latent-model rollout. Target evaluation and PopArt statistic updates are detached. The TD losses update the online critics and encoder. Target-head Polyak averaging uses $\tau = 0 . 0 0 3$

**Actor losses.** Define each normalized critic’s policy value and the replay-action advantage as

$$
v _ { h , i } ( z _ { t } ) = \mathbb { E } _ { a \sim \pi _ { \theta } ( \cdot | z _ { t } ) } [ q _ { h , i } ( z _ { t } , a ) ] , \qquad A _ { t } = \frac { 1 } { M } \sum _ { i } \bigl ( q _ { R , i } ( z _ { t } , a _ { t } ) - v _ { R , i } ( z _ { t } ) \bigr ) .\tag{29}
$$

The actor terms are

$$
\begin{aligned} { \mathcal { L } _ { \operatorname { D P G } } } & { { } = - \mathbb { E } _ { t } [ u _ { t } \operatorname* { m i n } _ { i } v _ { R , i } ( z _ { t } ) ] , } \\ { \mathcal { L } _ { \operatorname { A W B C } } } & { { } = - \mathbb { E } _ { t } [ \operatorname { s g } ( \mathbf { 1 } \{ A _ { t } > 0 \} ) \operatorname { l o g } \pi _ { \theta } ( a _ { t } \mid z _ { t } ) ] , } \\ { \mathcal { L } _ { C } ^ { \pi } } & { { } = \mathbb { E } _ { t } [ u _ { t } m _ { t } \operatorname* { m a x } _ { i } v _ { C , i } ( z _ { t } ) ] , \qquad \mathcal { L } _ { \operatorname { a c t o r } } = \mathcal { L } _ { \operatorname { D P G } } + 0 . 1 \mathcal { L } _ { \operatorname { A W B C } } + \lambda _ { C } \mathcal { L } _ { C } ^ { \pi } . } \\ \end{aligned}\tag{30}
$$

DPG improves reward using a conservative critic value. AWBC stabilizes off-policy learning by cloning only replay actions with positive estimated advantage. Its binary filter is detached. The cost term discourages high predicted cost on the transitions selected by the training masks. The mask $m _ { t }$ maps episode-cost labels to replay transitions: a label is +1 for total cost above $\delta , - 1$ for total cost below $\dot { ( } 1 - \eta ) \delta$ , and zero otherwise, where η is the maximum unused budget fraction. The optional detached mask $u _ { t } \in \{ 0 , 1 \}$ excludes online reward and cost terms when the minimum cost-critic value at an episode’s start, using $\gamma _ { * }$ and scaled cost units, exceeds $s _ { R } \delta$ , otherwise $u _ { t } = 1$ . AWBC uses neither mask.

For discrete actions, expectations are exact sums over policy probabilities, and for continuous actions, they use one reparameterized sample. The critic min/max is taken $a f t e r$ this expectation. Actor gradients pass through the proposed action or probabilities. Actor optimization does not update critic parameters, and the critic’s latent input is detached. The policy-input path still updates the encoder. Continuous-action BC log probabilities are summed over action dimensions.

**World-model loss.** Let $w _ { t } = g _ { \omega } ^ { \mathrm { w o r l d } } ( Z _ { t } )$ . The latent model predicts a mean $\mu _ { t } = f _ { z } ( w _ { t } , a _ { t } )$ and coordinate log-variances $\ell _ { t j }$ , clipped $\mathrm { t o } \left[ - 1 0 , 5 \right]$ . With $d _ { m }$ coordinates and two immediate-cost heads,

$$
\mathcal { L } _ { \operatorname { w m } } = \mathbb { E } _ { t } \left[ \frac { 1 } { 2 d _ { m } } \sum _ { j = 1 } ^ { d _ { m } } \left( e ^ { - \ell _ { t j } } ( \mu _ { t j } - w _ { t + 1 , j } ) ^ { 2 } + \ell _ { t j } \right) + ( \hat { R } _ { t + 1 } - R _ { t + 1 } ) ^ { 2 } + \sum _ { i = 1 } ^ { 2 } ( \hat { C } _ { i , t + 1 } - C _ { t + 1 } ) ^ { 2 } \right] .\tag{31}
$$

The first term is the coordinate-averaged Gaussian negative log likelihood, omitting its constant. The other terms predict observed reward and cost without the critic’s scaling factors, and each cost head has its own regression loss. Both current and next world latents remain differentiable. These objectives train the encoder, world projection, and prediction heads to retain transition-relevant information, without model-based planning at deployment.

**Structural alignment losses.** Distillation matches projected states. Conjugacy matches their discounted temporal changes. Let $p _ { t } = g _ { \psi } ^ { \mathrm { p o l i c y } } ( \mathrm { s g } ( Z _ { t } ) )$ . The reduced losses are

$$
\begin{aligned} { \mathcal { L } _ { \operatorname { d i s t i l l } } ^ { \operatorname { s g } } } & { { } = \mathbb { E } _ { t } \big [ d _ { m } ^ { - 1 } \| p _ { t } - \operatorname { s g } ( w _ { t } ) \| _ { 2 } ^ { 2 } \big ] \: , } \\ { \mathcal { L } _ { \operatorname { c o n j } } ^ { \operatorname { s g } } } & { { } = \mathbb { E } _ { t } \big [ d _ { m } ^ { - 1 } \| p _ { t + 1 } - \gamma _ { * } p _ { t } - \operatorname { s g } ( w _ { t + 1 } - \gamma _ { * } w _ { t } ) \| _ { 2 } ^ { 2 } \big ] \: . } \\ \end{aligned}\tag{32}
$$

Conjugacy encourages consistent descriptions of an observed transition, but it does not predict the next state. Detaching the encoder inputs and world-side targets makes both losses update only the policy projection.

**Loss weights and implementation scope.** The core weights in Equation (4) are $\left( \lambda _ { \mathrm { c r i t i c } } , \tilde { \lambda _ { \mathrm { w m } } } , \lambda _ { \mathrm { d i s t } } , \lambda _ { \mathrm { c o n j } } \right) \stackrel { \mathrm { ~ \tiny ~ \bullet ~ } } { = } \left( 1 0 , 1 , 0 . 1 , 0 . 1 \right)$

## I Additional Shielding Ablations

## I.1 Component Ablations

Table 6 summarizes the contributions of dynamics-based representation learning, runtime shielding, and the cost-critic ensemble on SafeDarkRoom. The latent dynamics model is used only during training to shape the representation used by the cost critic, not for model rollouts at deployment.

| Method | Average Return ↑ | Average Cost ↓ |
| --- | --- | --- |
| Full Q-Barrier (M = 4) | 0.898 ± 0.003 | 0.920 ± 0.034 |
| Two critics (M = 2) | 0.836 ± 0.006 | 1.360 ± 0.045 |
| Single critic (M = 1) | 0.770 ± 0.011 | 1.240 ± 0.034 |
| Barrier without dynamics learning | 0.770 ± 0.009 | 1.747 ± 0.041 |
| Dynamics learning without barrier | 0.808 ± 0.007 | 2.002 ± 0.066 |
| SCARED | 0.625 ± 0.012 | 1.660 ± 0.010 |

Table 6: Component ablations on SafeDarkRoom: mean ± standard error of the mean over 50 in-context episodes and 100 evaluation rollouts. The no-dynamics variant removes the associated auxiliary representation objectives.

Full Q-Barrier has the highest return and lowest cost. Even one critic outperforms SCARED in both metrics, so ensembling alone does not explain the improvement. Increasing M improves return, although cost is not monotonic in ensemble size. Removing dynamics-based representation learning or the barrier worsens both metrics relative to the full model, supporting their complementary roles.

## I.2 Comparison with Cost-Penalty Reweighting

We compare our barrier penalty with a simpler rule that penalizes predicted cost no matter how much budget is left. Using the scaled critic and threshold from Algorithm 2, the two SafeDarkRoom rules weight each action as

$$
\begin{aligned} { w _ { \operatorname { b a r r i e r } } ( a ) } & { { } = \pi _ { \theta } ( a \mid z _ { t } ) \operatorname { e x p } \{ - \beta [ \hat { Q } _ { C } ^ { \operatorname { s c } , + } ( z _ { t } , a ) - T _ { t } ] _ { + } \} , } \\ { w _ { \operatorname { p e n a l t y } } ( a ) } & { { } = \pi _ { \theta } ( a \mid z _ { t } ) \operatorname { e x p } \{ - \beta \hat { Q } _ { C } ^ { \operatorname { s c } , + } ( z _ { t } , a ) \} , } \\ \end{aligned}
$$

and the weights are normalized over actions. Each model is trained with its own rule at $\beta = 1$ , using only the base actor–critic objectives. We then vary $\beta$ at evaluation time without retraining.

$\operatorname { \operatorname { A t } } \beta = 1$ , the barrier gets higher return (0.769 versus 0.633) and slightly lower cost (1.750 versus 1.833). A larger $\beta$ lowers both return and cost for either rule, so the two metrics have to be read together, and neither rule is best at every β. The barrier does not penalize actions whose predicted cost fits in the remaining budget, while the cost penalty keeps favoring low cost even when the budget is large.

<table><tr><td rowspan="2"> $\beta$ </td><td colspan="2">Cost penalty</td><td colspan="2">Barrier</td></tr><tr><td>Return ↑</td><td>Cost↓</td><td>Return ↑</td><td>Cost↓</td></tr><tr><td>0.1</td><td>0.647</td><td>2.043</td><td>0.780</td><td>1.816</td></tr><tr><td>0.5</td><td>0.644</td><td>1.972</td><td>0.765</td><td>1.800</td></tr><tr><td>1.0</td><td>0.633</td><td>1.833</td><td>0.769</td><td>1.750</td></tr><tr><td>2.0</td><td>0.590</td><td>1.633</td><td>0.593</td><td>1.489</td></tr><tr><td>5.0</td><td>0.434</td><td>1.379</td><td>0.382</td><td>1.057</td></tr><tr><td>10.0</td><td>0.128</td><td>0.859</td><td>0.218</td><td>0.948</td></tr></table>

Table 7: Cost-penalty versus barrier reweighting on SafeDarkRoom, in the same return and cost units as the main results.

## I.3 Executed-Action Barrier Margins

The soft shield can execute an action with negative deployment margin $\tilde { b } _ { Q }$ (Algorithm 2). Table 8 reports how often this occurs, separately over all decisions and those with nonnegative remaining budget.

| Benchmark | Negative executed margin all decisions | Negative executed margin $B _ { t } \geq 0$ when |
| --- | --- | --- |
| SafeDarkRoom | 1.6% | 0.9% |
| SafetyPoint | 1.3% | 0.2% |
| SafetyCar | 2.0% | 0.4% |
| SafetyAnt | 4.5% | 2.7% |
| SafetyHalfCheetah | 25.8% | 22.5% |

Table 8: Executed-action negative-margin frequencies, using the implemented margin $\tilde { b } _ { Q } ,$ DarkRoom, Point, and Car each use 15,000 logged decisions. Ant and HalfCheetah each use 2,000,000.

HalfCheetah remains the outlier even with nonnegative remaining budget.

## I.4 Candidate-Set Feasibility

We also check how often at least one sampled candidate passes the barrier $( \tilde { b } _ { Q } \geq 0$ in Algorithm 2), among decisions with nonnegative remaining budget $( B _ { t } \geq 0 )$ . Table 9 varies the number of proposals $N _ { s }$ from 1 to 16. With $N _ { s } = 1$ , reweighting cannot change the action.

| Benchmark | N<sub>s</sub> = 1 | N<sub>s</sub> = 4 | N<sub>s</sub> = 8 | N<sub>s</sub> = 16 |
| --- | --- | --- | --- | --- |
| SafetyPoint | 99.90 | 99.97 | 99.91 | 99.89 |
| SafetyCar | 99.51 | 99.05 | 99.65 | 99.98 |
| SafetyAnt | 97.12 | 97.28 | 97.38 | 97.47 |
| SafetyHalfCheetah | 78.52 | 79.69 | 79.29 | 79.49 |

Table 9: Percentage of decisions with at least one barrier-passing candidate, among decisions with $B _ { t } \geq 0 .$

The percentage barely changes with $N _ { s }$ . SafetyHalfCheetah is the only exception showing that about 20 percent of decisions have no barrier-passing candidate, and more candidates do not fix this even though the number slightly increases. This is consistent with the conservative behavior of Q-Barrier in SafetyHalfCheetah.

## I.5 Training Context Length

We compare Q-Barrier trained with 300- and 1,500-step context sequences (approximately 10 and 50 episodes). Both are evaluated on SafeDarkRoom for 50 episodes with a 1,500-step rolling context window.

![](images/page_32_chart_2.jpg)

Figure 8: Training-context ablation on SafeDarkRoom. Per-episode return (top) and cost (bottom) for the two training context lengths. Shaded regions denote standard errors across rollouts. The dotted line marks $k = 1 \bar { 0 }$ , the approximate 10-episode equivalent of the shorter sequence at the 30-step episode cap.

The 300-step model performs better at $k = 1 0$ (return 0.834, cost 1.148, versus 0.751 and 2.384), but degrades substantially later in evaluation. At $k = 5 0$ , it achieves a return of 0.532 and a cost of 4.664, against 0.980 and 0.617 for the 1,500-step model. These results highlight a limitation of context-length extrapolation: the short-context model’s strong early adaptation does not persist when evaluation uses histories longer than its training context.

## I.6 Extended Adaptation on Point and Car

The Point and Car policies use 1,500-step training context sequences (approximately 20 episodes). We run the frozen policies learnt by Q-Barrier for 100 episodes with the same 1,500-step window, without any retraining. Each episode has at most 75 policy steps, and the cost budget resets after every episode.

![](images/page_32_chart_7.jpg)

Figure 9: Extended adaptation on Point and Car. Per-episode return (top) and cost (bottom) over 100 episodes. Shaded regions denote standard errors across rollouts. The dotted line marks $k = 2 0$ the approximate episode coverage of the training context window.

On Point, return drops and cost rises from k = 20 (0.642, 1.736) to k = 100 (0.339, 11.546). On Car, return and cost are 0.911 and 1.445 at k = 20, 0.039 and 0.203 at $k = 5 0 ,$ and 0.045 and 2.343 at $k = 1 0 0$ . Performance degrades substantially as adaptation extends beyond the training context’s approximate 20-episode coverage, with a particularly severe return collapse on Car. This occurs even with the rolling window fixed at 1,500 steps: keeping the input within the training context length does not by itself ensure sustained performance during longer deployment.