# Markovian Experimental Design under Concept Drift

**Ayberk Yarkın Yıldız**<sup>1</sup> **Lili Su**<sup>1</sup> **Carlee Joe-Wong**<sup>2</sup> **Edmund Yeh**<sup>1</sup> **Stratis Ioannidis**<sup>1 1</sup>Northeastern University, Boston, MA <sup>2</sup>Carnegie Mellon University, Pittsburgh, PA {yildiz.ay,l.su,e.yeh,ioannidis}@northeastern.edu cjoewong@andrew.cmu.edu

## Abstract

We study how to optimally select training samples in the presence of concept drift. We propose a Markovian experimental design framework, in which a learner sequentially collects samples and re-estimates a model through Bayesian linear regression. We show that, when model drift is mean-reverting, i.e., governed by an unknown mean fixed-point coupled with Gaussian deviations, model posterior estimates are determined by a Kalman filter and the system is asymptotically stable. We also show that the steady-state model posterior can be computed as the solution of the so-called Discrete Algebraic Riccati Equation (DARE), and that D-optimal steady-state and myopic sample selection policies can be computed by solving tractable convex optimization problems. We do so by characterizing the curvature of the DARE solution, even though the latter generally has no closed form. Finally, we show that our approach generalizes to the non-linear model setting by replacing the Kalman filter with an extended Kalman filter.

## 1 Introduction

In many practical machine learning (ML) settings, algorithms trained over offline data and deployed in realistic conditions are subject to concept drift [45, 5]: the model, i.e., the relationship between output and input variables, changes as time progresses. Applications in which concept drift is observed, as well as causes for such drifts, are numerous: in recommender systems, concept drift arises due to changes in content popularity and temporal trends [11, 44], in wireless communications, due to slowly varying channel conditions [1, 57, 60], in environmental monitoring, due to seasonal and meteorological cycles [14], in financial forecasting, due to shifting market and volatility regimes [51], and so forth. In practice, concept drift is often addressed by continuously retraining models [33, 10]. The sheer volume of data streams available necessitates retraining over a subset of all data available at a given time. Privacy regulations and consequent data retention practices [15, 67] dictate that data is erased after some time, restricting retraining only to recently collected data. This gives rise to the following question: which subset of the data should one use to improve the quality of a predictive model, in light of (a) the presence of concept drift and (b) the data available at retraining time?

We propose a Markovian experimental design framework that allows us to study this question. In our proposed framework, a learner keeps track of a model drifting according to linear dynamics coupled with Gaussian noise. The learner sequentially selects samples to collect and subsequently re-estimates the model, e.g., via maximum a posteriori estimation over the new data. Our proposed mathematical framework allows us to address the data selection question in a precise and rigorous fashion; in particular, we make the following contributions:

• We model the drift as a specific, mean-reverting Gaussian process: in our drift dynamics, model evolution is characterized by a mean fixed-point coupled with Gaussian deviations. Concretely, the drifting model $\dot { \boldsymbol { \beta } _ { k } \in \mathbb { R } ^ { d } }$ evolves as

$$
\boldsymbol { \beta } _ { k + 1 } = \rho   \boldsymbol { \beta } _ { k } + ( 1 - \rho )   \boldsymbol { \beta } _ { * } + \boldsymbol { w } _ { k } , \qquad \mathrm { w h e r e } \; \rho \in ( 0 , 1 ) , \quad \boldsymbol { w } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma _ { \boldsymbol { w } } ^ { 2 } \mathbf { I } )\tag{1}
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

i.e., oscillating around the (unknown) mean fixed-point β . These dynamics are simple but also relevant from a practical standpoint: in a real-life scenario, the mean fixed-point captures “on-average” or “status-quo” behavior, as it corresponds to the model learned if one ignored the presence of drift. In turn, Gaussian deviations correspond to temporal concept drifts that need to be accounted for.

• We first consider a Bayesian linear regression setting. We show that, under these model dynamics, (a) model posterior estimates are governed by a Kalman filter, (b) the mean fixed-point can be estimated arbitrarily well, and (c) the system is asymptotically stable under stationary selection policies. In particular, the system converges to a steady-state model posterior, whose covariance can be computed as the solution of the so-called Discrete Algebraic Riccati Equation (DARE) [4]. We also prove that D-optimal sample selection policies, both myopic/one-step lookahead as well as in steady state, can be computed efficiently by solving appropriately defined convex optimization problems.

• Finally, we extend our analysis to the non-linear case through the use of an extended Kalman filter (EKF) [8], which linearizes the model function.

From a technical standpoint, even though the DARE for arbitrary drift dynamics does not generally have a closed-form solution, we construct an explicit characterization of the spectrum of its solution under our dynamics. We accomplish this by coupling the eigen-decomposition of the covariance limit under our proposed mean fixed-point dynamics with the eigen-decomposition of the design matrix. This paves the way to optimizing the stationary policy in steady state: armed with this characterization, we prove that the D-optimal design objective is Schur-concave w.r.t. this spectrum, which in turn implies concavity over the positive semi-definite cone. Our mean fixed-point dynamics are also crucial to computing a steady-state policy in the EKF setting, as they enable us to compute the model Jacobian around the mean fixed-point limit.

## 2 Related Work

Experimental design [12, 9, 55, 28], i.e., the process of determining which samples to collect/experiments to conduct prior to model inference, has a long history in both machine learning and statistical inference. In the context of linear regression, the so-called “alphabet” criteria [55, 12] aim at minimizing different scalarizations of the model covariance; Bayesian versions of the latter also exist [12], and the D-optimality criterion we consider here falls under this category. The interest in sequential experimental design procedures, in which experiments are conducted sequentially, can be traced back to seminal works by Wald [68] and Robbins [58]. Bayesian assumptions naturally fit this setting, and many classic sequential experimental design works follow such an approach [12, 18, 48, 3, 17]. Significant computational challenges arise when estimating high-dimensional, non-linear models [23, 29, 30]. Experimental design has also been used in the estimation of model parameters of a dynamical system; see, e.g., [64, 65, 46]. Studied problems and approaches are orthogonal to the ones we consider here, namely, selecting which samples to collect; conversely, they would be useful for estimating parameters governing drift dynamics in our setting (e.g., matrix A in App. E). Nevertheless, both this and the classic regime assume that model parameters to be estimated are fixed, and not subject to concept drift across stages; as a result, our consideration of drift constitutes a significant departure from prior experimental design literature.

The prevalence of concept drifts in real-life settings has given rise to online learning algorithms designed to adapt a model in the presence of drift [45, 71]. This is also a rich research area that, not surprisingly, again traces its roots to Robbins & Monro [59] and includes classic stochastic approximation algorithms [7, 39], window-based and forgetting-factor approaches [72, 36, 43], and ensemble methods [35, 70]. Beyond model adaptation methods, techniques combining drift detection [5, 16] with online learning have been proposed [69, 42, 38, 6]. These methods primarily focus on adapting model parameters to track evolving data distributions. Though studying a rather simple setting (primarily linear regression) compared to the literature on concept drift, our work departs by focusing on the question of how to combine online learning (i.e., model adaptation) with experimental design (i.e., the choice of experiments to conduct/samples to collect).

A more closely related thread considers experimental design for Hidden Markov Models (HMMs), where the model parameters (the hidden state) take one out of finitely many possible values, and transitions are Markovian. Several experimental design techniques for HMMs use objectives akin to ours (e.g., expected information gain [54] or entropy reduction in latent variable models [31]) and study myopic, one-step-ahead policies [54, 31, 56, 66]. Alali & Imani [2] study both steady-state and infinite-horizon policies using deep RL, to approximate a Bayesian lookahead policy for data collection in HMMs. Our approach differs from this line of work by departing from the finite hidden state assumption, considering a dynamical system evolution of drift instead. This leads to an infinite state space, but is also more realistic when model changes are smooth.

Another related thread studies sensor scheduling and selection for Kalman filtering, where one selects which sensors to activate so as to minimize the steady-state estimation error. Dutta et al. [19] give a unified full-horizon formulation solved by mixed-integer programming, without optimality guarantees; Ye et al. [73] study steady-state sensor selection under the trace (A-optimality) criterion, prove it is NP-hard and inapproximable, and resort to greedy heuristics. Our setting differs in two respects. First, our “state” is a drifting learned model with an unknown fixed point $\beta _ { * }$ estimated online, rather than a known-dynamics physical state. Second, we optimize a continuous, fractional design over the simplex rather than a combinatorial subset of sensors; together with our $\rho \mathbf { I }$ plus isotropic-noise structure, this yields a closed-form characterization of the DARE spectrum and a concave steady-state D-optimal objective. As a result, our design is a poly-time solvable convex program, circumventing the above hardness results. We include the greedy Kalman information-gain heuristic [61] as a competitor in our experiments.

To the best of our knowledge, the work closest to ours is a recent paper by Si Salem [62], which considers which samples to retain in an online learning setting. The value of data is captured by a transductive loss which relates to the expected prediction error (Eq. (33)) in our paper. Si Salem [62] provides a data retention algorithm with bounded regret guarantees in this setting. We depart by modeling drift in a Markovian fashion; this implies that estimation via a Kalman filter is optimal and, therefore, no data needs to be retained past the current stage. This also allows us to identify optimal (as opposed to bounded-regret) myopic and steady-state decisions in our setting.

## 3 Markovian Experimental Design under Concept Drift

## 3.1 Problem Setting

We consider a dynamic learning setting in which a learner tries to learn a model subject to concept drift. The learning process, illustrated in Fig. 1, proceeds in stages and, in each stage, the learner chooses a set of experiments to conduct and observes labels governed by the model active at this stage. The learner updates its model estimates using these collected labels and proceeds to the next stage, whereupon the model drifts.

**Dynamic Label Collection.** Given a candidate set of feature vectors $\mathcal { X } _ { k } \subset \mathbb { R } ^ { d }$ with $| \pmb { \mathscr { X } } _ { k } | = p _ { k } \in$ N, the learner selects experiments to conduct at stage k by creating a vector $\pmb { n } _ { k } = [ n _ { i k } ] _ { i = 1 } ^ { p _ { k } } \in \mathbb { N } ^ { p _ { k } }$ with $\pmb { n } _ { k } ^ { \top } \mathbf { 1 } = n _ { k }$ . Under selection vector $n _ { k }$ , the experiments to be conducted correspond to the design matrix $\boldsymbol{X}_{k} \equiv \boldsymbol{X}(\boldsymbol{n}_{k}) \in \mathbb{R}^{n_{k} \times d}$ , where the map $\pmb { X } : \mathbb { N } ^ { p _ { k } } \rightarrow \mathbb { R } ^ { n _ { k } \times d }$ stacks $n _ { i k }$ copies of vector $\pmb { x } _ { i } \in \pmb { \mathcal { X } } _ { k }$ , for $i = 1 , \ldots , p _ { k }$ . The learner collects:

$$
\begin{array} { r } { \pmb { y } _ { k } = h ( \pmb { X } _ { k } , \pmb { \beta } _ { k } ) + \pmb { \epsilon } _ { k } , \quad \mathrm { w h e r e } \; \pmb { \epsilon } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma ^ { 2 } \mathbf { I } ) , } \end{array}\tag{2}
$$

and $h : \mathbb { R } ^ { n _ { k } \times d } \times \mathbb { R } ^ { d _ { \pmb { \beta } } } \rightarrow \mathbb { R } ^ { n _ { k } }$ is a function parameterized by $\beta _ { k } \in \mathbb { R } ^ { d _ { \beta } }$ (a.k.a. the model) at stage k. Our goal is to determine how the learner should (a) choose its design selection policy $\pmb { n } _ { k } \in \mathbb { N } ^ { p _ { k } }$ and (b) estimate $\beta _ { k } \in \mathbb { R } ^ { d _ { \beta } }$ at each stage k, given that the model is subject to drift. We discuss drift next.

**Concept Drift.** A simple way to model drift is via: $\pmb { \beta } _ { k + 1 } = \pmb { \beta } _ { k } + \pmb { w } _ { k }$ , where $\boldsymbol { w } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma _ { w } ^ { 2 } \mathbf { I } )$ with the first model sampled from a known prior, $i.e. , \boldsymbol{\beta}_{1} \stackrel{n+1}{\sim} \mathcal{N}\left(\boldsymbol{\beta}_{0}^{\hat{}}, \mathbf{\Sigma}_{0}\right)$ . Model parameters are thus subject to Gaussian perturbations of variance $\sigma _ { w } ^ { 2 } ,$ capturing temporally-localized trends. A problem with this simple model is that model variance drifts to infinity: this is not realistic in standard training tasks, where both labels and features stay bounded. We thus assume the following dynamics:

$$
\pmb { \beta } _ { k + 1 } = \rho \pmb { \beta } _ { k } + \left( 1 - \rho \right) \pmb { \beta } _ { * } + \pmb { w } _ { k } ,\tag{3}
$$

where $\rho \in ( 0 , 1 )$ is a positive constant, $\boldsymbol { w } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma _ { \boldsymbol { w } } ^ { 2 } \mathbf { I } )$ are i.i.d. perturbations, and $\beta _ { * } \in \mathbb { R } ^ { d _ { \beta } }$ is an (unknown) mean fixed-point.1Intuitively, the dynamics in Eq. (3) capture a model that oscillates around $\beta _ { * }$ . The latter corresponds to mean behavior, or the “status-quo”: it is the model the learner discovers when ignoring temporal drifts altogether (see also Thm. 2 below).

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">1It is easy to see that lim $\scriptstyle \cdot k \to \infty   \mathbb { E } [ { \pmb \beta } _ { k } ] \; = \; { \pmb \beta } _ { * }$ under Eq. (3). Note that, in contrast, lim $^ { 1 }   k \rightarrow \infty   \beta _ { k }$ does not converge in the classic sense: it does, however, converge in distribution to a Gaussian r.v. centered at $\beta _ { * }$</span></small>

![](images/page_3_image_0.jpg)

Figure 1: Markovian experimental design setting. At each stage k, the learner (1) selects a design $\bar { \boldsymbol { X } _ { k } } = \boldsymbol { X } ( \boldsymbol { n } _ { k } )$ from the candidate feature vectors $\pmb { \mathscr { X } } _ { k } , ( 2 )$ collects labels $\pmb { y } _ { k }$ generated by the current model $\beta _ { k } ,$ and (3) updates its model estimates. Between stages, the model drifts via Eq. (3), so a Kalman filter (Thm. 1) propagates the a posteriori estimates of stage $k - 1$ to the a priori estimates of stage k. We study how to perform step (1) optimally, both myopically and in steady state (Sec. 3.3).

**Linear Setting.** Our main focus is the linear setting, where $d _ { \pmb { \beta } } = d , h ( \pmb { X } _ { k } , \pmb { \beta } _ { k } ) \equiv \pmb { X } _ { k } \pmb { \beta } _ { k }$ , and:

$$
\begin{array} { r } { \pmb { y } _ { k } = \pmb { X } _ { k } \pmb { \beta } _ { k } + \pmb { \epsilon } _ { k } , \quad \mathrm { w h e r e } \; \pmb { \epsilon } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma ^ { 2 } \mathbf { I } ) . } \end{array}\tag{4}
$$

We show that, in the linear setting, Maximum a Posteriori (MAP) model estimation corresponds to a Kalman filter, and subsequently select designs using a classic experimental design criterion. For completeness, we review Kalman filters in App. A and experimental design in App. B.

## 3.2 Model Estimation in the Linear Setting

Before we optimize design selection, we first discuss how to estimate $\beta _ { k }$ under arbitrary design selection policies. We will subsequently reason about the quality of such estimates to build optimal design selection policies. As a warm-up (but also instructive) step, we momentarily consider estimation when the mean fixed-point $\beta ,$ in Eq. (3) is known a priori.

**Known** $\beta _ { * }$ . We use the common Kalman filter notation $( \cdot ) _ { k | k ^ { \prime } }$ to denote a quantity estimated at stage k, having access to samples up to stage $k ^ { \prime } \leq k .$ . Then, the Bayesian estimate of $\beta _ { k }$ is as follows: **Theorem 1.** Consider the system evolving via Eqs. (3)–(4). Assume that the mean fixed-point $\beta _ { * }$ is known, and that design matrices $\boldsymbol { X } _ { k } \in \mathbb { R } ^ { \tilde { n } _ { k } \times d }$ are selected by an arbitrary (possibly non-stationary) policy. Then, at stage $k ,$ the posterior distribution of $\beta _ { k }$ after sample collection is Gaussian with mean and covariance given by:

$$
\hat { \boldsymbol { \beta } } _ { k | k } = \hat { \boldsymbol { \beta } } _ { k | k - 1 } + \boldsymbol { K } _ { k } \left( \boldsymbol { y } _ { k } - \boldsymbol { X } _ { k } \hat { \boldsymbol { \beta } } _ { k | k - 1 } \right) , \quad \text { and } \quad \boldsymbol { \Sigma } _ { \boldsymbol { \xi } _ { k | k } } = \left( \mathbf { I } - \boldsymbol { K } _ { k } \boldsymbol { X } _ { k } \right) \boldsymbol { \Sigma } _ { \boldsymbol { \xi } _ { k | k - 1 } } ,\tag{5}
$$

respectively, where $\hat { \boldsymbol { \beta } } _ { k | k - 1 } ,   \boldsymbol { \Sigma } _ { \pmb { \xi } _ { k | k } }$ are the a priori estimates before label collection:

$$
\hat { { \boldsymbol { \beta } } } _ { k | k - 1 } = \rho \hat { { \boldsymbol { \beta } } } _ { k - 1 | k - 1 } + \left( 1 - \rho \right) { \boldsymbol { \beta } } _ { * } , \qquad { ~ a n d ~ } \qquad { \boldsymbol { \Sigma } } _ { { \pmb { \xi } } _ { k | k - 1 } } = \rho ^ { 2 } { \boldsymbol { \Sigma } } _ { { \pmb { \xi } } _ { k - 1 | k - 1 } } + \sigma _ { w } ^ { 2 } { \bf I } ,\tag{6}
$$

and $\kappa _ { k }$ is the so-called Kalman gain:

$$
\boldsymbol { K } _ { k } = \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } \boldsymbol { X } _ { k } ^ { \top } \left( \boldsymbol { X } _ { k } \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } \boldsymbol { X } _ { k } ^ { \top } + \sigma ^ { 2 } \mathbf { I } \right) ^ { - 1 } .\tag{7}
$$

We prove this in App. C. Note that the presence of the $\beta _ { * }$ term in Eq. (3) implies that our setting slightly deviates from the classic Kalman filter setting (see App. A). We nevertheless reduce estimation to the classic setting through an appropriate transformation (namely, by subtracting $\beta _ { * } )$

**Estimating** $\beta _ { * }$ . Next, we turn our attention to the case where $\beta _ { * }$ is not known. We show that $\beta _ { * }$ can be estimated arbitrarily well by averaging per-stage linear regression estimates:

**Theorem 2.** Consider the system evolving via Eqs. (3)–(4). Assume that the eigenvalues of matrices $\{ \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { X } _ { k } \} _ { k = 1 } ^ { \infty }$ are bounded from above as well as bounded away from zero. Then:

$$
\hat { \boldsymbol { \beta } } _ { * } = \frac { 1 } { k } \sum _ { k ^ { \prime } = 1 } ^ { k } \hat { \boldsymbol { \beta } } _ { k ^ { \prime } } ^ { \mathtt { L R } } , \mathit { f o r } \; \hat { \boldsymbol { \beta } } _ { k ^ { \prime } } ^ { \mathtt { L R } } \equiv \Big ( \pmb { X } _ { k ^ { \prime } } ^ { \top } \pmb { X } _ { k ^ { \prime } } \Big ) ^ { - 1 } \pmb { X } _ { k ^ { \prime } } ^ { \top } \pmb { y } _ { k ^ { \prime } }\tag{8}
$$

converges both w.p. 1 and in expectation to the mean fixed-point $\beta _ { * }$ as $k \to \infty$

The proof is in App. D. Combining Thms. 1 and 2, we can estimate the model at stage k using Eqs. (5)–(8), replacing $\beta _ { * }$ with $\hat { \beta } _ { * }$ . Note that, in Thm. 1, $\beta _ { * }$ is used to obtain the posterior mean/MAP estimate $\hat { \beta } _ { k | k }$ but not the posterior covariance $\Sigma _ { \xi _ { k | k } }$ . Hence, the resulting plug-in estimate $\hat { \beta } _ { k | k }$ is asymptotically unbiased and the covariance is correctly estimated for an arbitrary design selection policy, so long as design matrices are well-conditioned.<sup>2</sup> This also implies that we can design experiments that minimize the model covariance without exact knowledge $o f \beta _ { * }$ . We exploit this in identifying optimal myopic and steady-state design selection policies next.

## 3.3 Optimal Design Selection in the Linear Setting

We next turn our attention to the question of how the learner is to perform the experimental design selection (i.e., how the learner picks $n _ { k }$ at every stage). To that end, we use the so-called D-optimality criterion from classic experimental design (see App. B). We describe how to design D-optimal design selection policies in both the myopic and steady-state case.

## 3.3.1 Optimal Myopic Design Selection

We first focus on a myopic policy: the learner optimizes the design selection at stage k in a stage-wise (i.e., one stage at a time) fashion, having access to the past history at stage $k - 1$ . In D-optimal design [55, 9], the learner would select experiments that minimize the log det of the model covariance $\Sigma _ { \xi _ { k | k } } .$ Intuitively, this minimizes the entropy of the (normal) distribution of $\beta _ { k }$ ; it acts as a proxy for the expected prediction error over an unseen sample (see App. B). As in classic experimental design [55, 9], we assume that $n _ { k }$ is large enough so that we can describe the selection through a fractional policy: our first result is that a D-optimal fractional stage-wise design policy can be obtained by solving a convex optimization problem.

**Theorem 3.** Consider the system evolving via Eqs. (3)–(4). The myopic D-optimal fractional policy at stage k can be computed as a solution to the following relaxed optimization problem:

$$
\begin{array} { r l } { \mathit { M a x i m i z e } \colon } & { { } G \left( \pmb { \pi } _ { k } ; \sigma ^ { 2 } , \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } \right) \equiv \log \operatorname* { d e t } \left[ \frac { n _ { k } } { \sigma ^ { 2 } } \pmb { B } ( \pmb { \pi } _ { k } ) + \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \right] , } \end{array}\tag{9a}
$$

$$
{ \it ~ s . t . : ~ } \quad \mathbf { \pi } _ { k } ^ { \top } \mathbf { 1 } \leq 1 , \mathbf { \pi } _ { k } \geq \mathbf { 0 } ,
$$

(9b)

where $\pmb { \pi } _ { k } \in [ 0 , 1 ] ^ { p _ { k } }$ is the fractional policy at stage k ∈ N, $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ) = \sum _ { i = 1 } ^ { p _ { k } } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ , and $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \in$ $\mathbb { R } ^ { d \times d }$ is the inverse of the a priori covariance given by Eq. (6).

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>It also suffices that they are well-conditioned infinitely often, with $\beta _ { * }$ estimated only when they are. Note that this well-conditioning assumption holds throughout our experiments; nevertheless, it can also be enforced without affecting convexity guarantees by adding a small exploration component to the design (see App. E).</span></small>

The proof is in App. E; in fact, we show that this even extends to more general model drift dynamics than Eq. (3). The convexity of Prob. (9) implies that it can be solved with standard convex optimization techniques [9]. Note that the monotonicity of G implies that the upper inequality constraint binds. Moreover, the fractional solution can be rounded to produce an approximate integral solution s.t. $n _ { k }$ ≈ $n _ { k } \cdot \pi _ { k }$ via standard techniques; we review rounding schemes in App. B.

## 3.3.2 Optimal Steady-State Selection

Next, we turn our attention to stationary policies. To that end, we assume hereon that $\pmb { \mathscr { X } } _ { k } = \pmb { \mathscr { X } }$ and $p _ { k } = p \; ( \mathrm { i . e . }$ , experiment options are fixed), and $\pmb { n } _ { k } = \pmb { n } \in \mathbb { N } ^ { p }$ , with $\pmb { n } ^ { \top } \pmb { 1 } = n$ . We seek stationary policies $\pmb { n } \in \mathbb { N } ^ { p }$ that are optimal in steady state. We first establish that a steady state indeed exists.

**Convergence to Steady State.** Under a stationary policy, the system determined by dynamics (3)–(4) is asymptotically stable:

**Theorem 4.** Consider the system evolving via Eqs. (3)–(4) under a stationary policy $\pmb { n } \in \mathbb { N } ^ { p }$ , and assume that $\boldsymbol { X } ( \boldsymbol { n } ) \in \mathbb { R } ^ { n \times d }$ is rank d. Then, as $k \to \infty$ , the error covariance $\Sigma _ { \xi _ { k | k } }$ <sup>converges</sup> to $\overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } \in \mathbb { R } ^ { d \times d }$ that is a solution to the Discrete Algebraic Riccati Equation (DARE):

$$
\begin{array} { r } { \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } = \frac { 1 } { \sigma ^ { 2 } } \pmb { X } ( \pmb { n } ) ^ { \top } \pmb { X } ( \pmb { n } ) + \left( \rho ^ { 2 } \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } + \sigma _ { w } ^ { 2 } \mathbf { I } \right) ^ { - 1 } , } \end{array}\tag{10}
$$

while the Kalman gain $\kappa _ { k }$ converges to:

$$
\begin{array} { r } { \overline { { \boldsymbol { K } } } = \overline { { \boldsymbol { \Sigma } } } _ { \boldsymbol { \xi } } \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \left( \boldsymbol { X } ( \boldsymbol { n } ) \overline { { \boldsymbol { \Sigma } } } _ { \boldsymbol { \xi } } \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } + \sigma ^ { 2 } \mathbf { I } \right) ^ { - 1 } . } \end{array}\tag{11}
$$

The proof is in App. F. Together, Thms. 2 and 4 imply the following. First, given a stationary policy $\pmb { n } \in \mathbb { N } ^ { p }$ , the posterior covariance $\Sigma _ { \xi _ { k | k } }$ converges to the solution of the DARE (10) irrespective of whether $\beta _ { * }$ is known or not. This is because neither $\Sigma _ { \xi _ { k | k } }$ nor the DARE (10) depends on $\beta _ { * }$ Second, this convergence $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } \rightarrow \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } }$ is decoupled from the convergence $\hat { \beta } _ { * } \to \beta _ { * }$ in Thm. 2: the covariance converges irrespective of whether $\hat { \beta } _ { * }$ converges (or is even used in the estimation of $\beta _ { k } )$ while $\hat { \beta } _ { * }$ converges w.p. 1, for any stationary selection policy, as long as rank $( { \pmb X } ( { \pmb n } ) ) = d .$

**Optimal Stationary Policy.** Armed with Thms. 1–4, we seek a stationary policy that minimizes the steady-state covariance, as given by the DARE (10). We stress again that covariance dynamics are identical regardless of whether the mean fixed-point $\beta _ { * }$ is known or estimated via Thm. 2. Formally, we wish to select $\pmb { \pi } \in [ 0 , 1 ] ^ { p }$ that maximizes log det $\left[ \overline { { \Sigma } } _ { \pmb { \xi } } ^ { - 1 } ( \pmb { \pi } ) \right]$ , where, by Thm. 4, $, \overline { { \Sigma } } _ { \xi } ( \pi )$ is the solution to the (relaxed) DARE:

$$
\overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } = \frac { n } { \sigma ^ { 2 } } \pmb { B } ( \pmb { \pi } ) + \left( \rho ^ { 2 } \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } + \sigma _ { w } ^ { 2 } \mathbf { I } \right) ^ { - 1 } ,\tag{12}
$$

with $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ) \equiv \sum _ { i = 1 } ^ { p } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ . Hence, finding the optimal fractional policy in steady state amounts to solving the following maximization problem:

$$
\mathrm { M a x . } \colon G \left( \boldsymbol { \pi } ; \sigma ^ { 2 } , \sigma _ { \boldsymbol { w } } ^ { 2 } \right) \equiv \log \operatorname* { d e t } \left[ \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } ( \boldsymbol { \pi } ) \right] ,\tag{13a}
$$

$$
\operatorname { s . t . : } \mathbf { \pi } ^ { \top } \mathbf { 1 } \leq 1 , \mathbf { \pi } \geq \mathbf { 0 } .\tag{13b}
$$

Note that the map $\pmb { \pi } \mapsto \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } ( \pmb { \pi } )$ is defined implicitly, through the non-linear system of equations in Eq. (12), rather than through an explicit formula. To design a stationary policy that is optimal in steady state, we first try to relate how the steady-state covariance $\overline { { \Sigma _ { \xi } } }$ depends on the stationary fractional policy $\pmb { \pi } \in [ 0 , \dot { 1 } ] ^ { p }$ . To that end, we prove an auxiliary lemma, establishing that matrices $\overline { { \mathbf { \Sigma } } } _ { \xi }$ and $B ( \pi )$ share the same eigenvectors.

**Lemma 1.** Consider $\mathbf { \Sigma } \in \mathbb { R } ^ { d \times d }$ that is a solution to

$$
\mathbf { \Sigma } ^ { - 1 } = \frac { n } { \sigma ^ { 2 } } \pmb { B } + \left( \rho ^ { 2 } \mathbf { \Sigma } + \sigma _ { w } ^ { 2 } \mathbf { I } \right) ^ { - 1 } ,\tag{14}
$$

where $B \in \mathbb { S } _ { + } ^ { d }$ is a PSD matrix. For $i = 1 , \ldots , d ,   l e t   \lambda _ { i } ,   e _ { i } ,$ be the eigenvalues and eigenvectors of B, respectively. Then, $\begin{array} { r } { \mathbf { \Sigma } = \sum _ { i = 1 } ^ { d } \lambda _ { i } ^ { \prime } \boldsymbol { e } _ { i } \boldsymbol { e } _ { i } ^ { \top } } \end{array}$ , where, $, \mathit { f o r } \: i = 1 , \ldots , d ,$

$$
\lambda _ { i } ^ { \prime } = 2 \sigma _ { \mathbf { w } } ^ { 2 } \frac { \sigma ^ { 2 } } { n } \cdot { \left[ \sqrt { \left( \frac { \sigma ^ { 2 } } { n } \left( 1 - \rho ^ { 2 } \right) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) ^ { 2 } + 4 \lambda _ { i } \rho ^ { 2 } \sigma _ { \mathbf { w } } ^ { 2 } \frac { \sigma ^ { 2 } } { n } } + \left( \frac { \sigma ^ { 2 } } { n } \left( 1 - \rho ^ { 2 } \right) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) \right] } ^ { - 1 } .\tag{15}
$$

We stress that Lemma 1, which we prove in App. G, does not generally hold for DARE solutions of arbitrary drift dynamics (see $E q .$ . (29)). One of our main technical contributions is thus to observe that, under dynamics (3), we can solve the DARE explicitly.

Lemma 1 also paves the way for determining the curvature of the D-optimal design objective in steady state. Leveraging this construction, we show that Prob. (13) is a convex optimization problem:

**Theorem 5.** The objective function G : R<sup>p</sup> → R defined in $E q .$ (13a) is non-decreasing and concave.

The proof is in App. H. In light of the intricate relationship between π and $\overline { { \Sigma _ { \xi } } }$ through Lemma 1, the proof is technically challenging; we provide a proof outline at the beginning of App. H. In short, we prove that the D-optimal design objective is non-decreasing and Schur-concave w.r.t. the eigenvalues of $B ( \pi )$ , which in turn implies concavity over the positive semi-definite cone. The same machinery extends to the A-optimality (trace) criterion, which is likewise convex (App. I). An immediate consequence is that the optimal steady-state policy π can be computed efficiently via convex optimization techniques. A key challenge lies in computing the gradient ∇G, as this requires differentiating the steady-state covariance defined implicitly through the DARE system of equations (Eq. (12)). In App. J, we show how the gradient can be computed via the implicit function theorem [37], and solve Prob. (13) efficiently using the Frank–Wolfe algorithm [24].

## 3.4 Non-linear Setting

Our approach generalizes to the case when h is non-linear using the so-called extended Kalman filter (EKF) [8], which linearizes h around the current model estimate at each stage. Formally, the EKF linearizes h through its first-order Taylor approximation, so that

$$
\begin{array} { r } { h ( { \boldsymbol { \mathbf { X } } } _ { k } , { \boldsymbol { \mathbf { \beta } } } _ { k } ) \approx h ( { \boldsymbol { \mathbf { X } } } _ { k } , \hat { { \boldsymbol { \mathbf { \beta } } } } _ { k | k - 1 } ) + { \boldsymbol { \mathbf { H } } } _ { k } ( { \boldsymbol { \mathbf { \beta } } } _ { k } - \hat { { \boldsymbol { \mathbf { \beta } } } } _ { k | k - 1 } ) , } \end{array}\tag{16}
$$

where $\boldsymbol { H } _ { k } = \nabla _ { \boldsymbol { \beta } } h ( \boldsymbol { X } _ { k } , \hat { \boldsymbol { \beta } } _ { k | k - 1 } ) \in \mathbb { R } ^ { n _ { k } \times d _ { \boldsymbol { \beta } } }$ is the Jacobian of $h .$ In practice, this leads to the EKF adaptation equations that, compared to a standard Kalman filter, replace the design matrix $X _ { k }$ with the Jacobian $H _ { k }$ . Our approach naturally extends to this setting, as discussed in App. K. A caveat is that, in the non-linear case, least-squares estimation is non-convex, so the mean fixed-point $\beta _ { * }$ may not be identifiable. Nevertheless, we can still produce a “status-quo” estimate, by minimizing the square-error loss ignoring dynamics. Just as in the linear case, this estimate does not play a role in the design of myopic policies. In contrast to the linear case, however, it does play a role in the design of a steady-state policy as, to compute the steady-state Jacobian, we exploit the fact that the model is centered around $\beta ,$ under the dynamics in Eq. (3). As we discuss in the next section, both of these approximations (the linearization via Eq. (16) and our $\beta ,$ estimate) work very well in practice.

## 4 Numerical Evaluation

## 4.1 Experimental Setup

Our experimental setup, including methods, datasets, and metrics, is described in detail in App. L. We briefly review it here. Our source code is publicly available<sup>3</sup>.

**Datasets.** We use a synthetic dataset and six publicly available datasets, summarized in Table 1. We generate four versions of the synthetic dataset, all consistent with the dynamics in Eqs. (2)–(3), each using a different model function h: a linear model, ResNet [27], a convolutional neural network (CNN), and a multi-layer perceptron (MLP). The Beijing PM2.5 dataset [14] contains 5 years of hourly air quality measurements, where pollution dynamics are driven by seasonal weather patterns and policy interventions. The S&P dataset [51] contains daily stock prices for S&P 500 companies, which drift due to changing market regimes and volatility cycles. The Bike Sharing dataset [21] contains hourly rental counts from Washington, D.C., over 2011–2012; demand patterns drift with seasonal weather and growing ridership adoption. The California Housing dataset [52] contains aggregated 1990 US Census statistics in California; we induce drift by assigning different geographic regions to different stages. The AT&T Downlink and AT&T Uplink datasets contain a multi-carrier cellular study [13], collected via a cross-country drive (from Boston, MA to Los Angeles, CA) measurement campaign, traversing approximately 4,500 km across 13 US states.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>[https://github.com/neu-spiral/MarkovExp](https://github.com/neu-spiral/MarkovExp)</span></small>

Table 1: Dataset features and model parameter dimensions. The dataset-feature block (p: candidate experiments per stage; n: training-set size per stage; d: feature dimension; T: number of stages) is uniform across methods. The non-linear $d _ { \beta }$ block reports the model parameter dimension per architecture (ResNet/CNN/MLP); in the linear setting $\bar { d _ { \beta } } = d .$

| Dataset | D p | ataset n | Feat d | ures T | Non ResNet | -linear CNN | d<sub>β</sub>MLP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic | 40 | 50 | 30 | 2000 | 97 | 98 | 97 |
| Beijing PM2.5 [14] | 19 | 30 | 7 | 1826 | 39 | 33 | 31 |
| S&amp;P 500 [51] | 16 | 25 | 6 | 62 | 39 | 33 | 29 |
| Bike Sharing [21] | 19 | 30 | 8 | 724 | 39 | 33 | 33 |
| California Housing [52] | 40 | 55 | 6 | 412 | 39 | 33 | 29 |
| AT&amp;T Downlink [13] | 16 | 25 | 12 | 335 | 39 | 33 | 41 |
| AT&amp;T Uplink [13] | 16 | 25 | 8 | 328 | 39 | 33 | 33 |

**Methods.** We couple different design selection methods with different model estimation methods. For design selection, we consider five approaches: **Stage-wise Optimal Selection (STG)**, our optimal myopic design, described in Prob. (9); **Stationary Optimal Selection (STS)**, our optimal steady-state design policies for linear and non-linear settings, described in Prob. (13); **Greedy Kalman Information-Gain Selection (GKS)** [61], an external greedy sensor-selection baseline that sequentially selects the candidates of highest one-step information gain; **Adam Selection (ADM)**, which performs projected gradient ascent to solve Prob. (9) at each stage using the Adam optimizer [34]; and **Random Selection (RND)**, which samples feature vectors u.a.r. For model estimation, we adopt four approaches. **Adaptive Estimation (AE)** uses the Kalman filter and mean fixed-point estimates (Eqs. (5)–(8)), as well as their EKF variants (see App. K). We also consider a variant that assumes the mean fixed-point is known (**AE-K**). **Forgetting-factor Recursive Least Squares Estimation (RLS)** [43] is an external recursive baseline that tracks the drift with an exponential forgetting factor and a random-walk time update, without using the mean fixed-point $\beta _ { * }$ Static Estimation (SE) relies on priors and the design matrix along with the observed labels, without employing the recursive Kalman filter equations. Lastly, **Stochastic Gradient Descent Estimation (SGD)** employs a standard SGD update for the model estimation ignoring the impact of drift, run to convergence at each stage. Our methods are **STG-AE** and **STS-AE**.

**Performance Metrics.** We evaluate two metrics. In both synthetic and real datasets, we compute the **test RMSE** between predicted and test labels, evaluated over per-stage hold-out test sets. This metric is directly tied to our design objective: for a fresh input x, the expected prediction error decomposes as $\mathbf { \check { E } } \mathrm { P E } ( \pmb { x } ) = \sigma ^ { 2 } + \pmb { \check { x } } ^ { \top } \pmb { \Sigma } _ { \pmb { \xi } } \pmb { \check { x } }$ (App. B, Eq. (33)), so a design that shrinks the posterior covariance $\Sigma _ { \xi } ,$ equivalently that attains a higher log-determinant objective, lowers the expected test error. This explains why, throughout our experiments, methods with a higher design objective attain a lower test RMSE (see App. M.2). In synthetic experiments, we also measure **Model Error** as the Euclidean distance between the true model $\beta _ { k }$ and its estimate $\hat { \beta } _ { k | k }$ . All metrics are averaged over 100 runs with different random seeds, and we report mean and standard deviation.

## 4.2 Results

Table 2 reports the test RMSE for all methods across the four model architectures (Linear, ResNet, CNN, MLP) and seven datasets; to reduce clutter, we omit -K variants and report them in App. M. Across all settings, our methods STG-AE and STS-AE achieve the lowest test RMSE. Under our optimal selection, adaptive estimation (-AE) is superior to static (-SE), SGD-based, and forgetting-factor RLS (-RLS) estimation, confirming that the (extended) Kalman filter effectively tracks the drifting model. Among design selection strategies, our optimal policies (STG, STS) outperform greedy information-gain (GKS), Adam-based (ADM) and random (RND) selection, with the advantage most pronounced for non-linear models. Comparing architectures, the non-linear models achieve substantially lower error than the linear model on all real-world datasets, e.g., on Beijing PM2.5, the best non-linear method (STS-AE with ResNet, 87.28) improves over the best linear method (133.82) by over 34%. CNN and ResNet perform similarly, while MLP shows slightly higher variance on the synthetic scenario. Model error performance for synthetic scenarios is in App. M.

Table 2: Test RMSE on synthetic and real datasets for Linear, ResNet, CNN, and MLP. Bold indicates the best result per model and underline the second-best. Mean ± std reported over 100 random seeds.

<table><tr><td colspan=11>ModelMethod      Beijing PM2.5  S&amp;P 500   Bike Sharing  Cal. Housing AT&amp;T DownlinkAT&amp;T Uplink  Synthetic</td></tr><tr><td></td><td colspan=10>RND-SGD      $1 4 8 . 4 2 \pm 1 . 2 0$    $2 . 9 5 \pm 0 . 7 5$    $2 8 0 . 7 8 \pm 2 . 1 8$    $4 . 1 1 \pm 0 . 0 4$     $1 5 8 . 6 6 \pm 1 . 8 5$    $2 5 . 4 1 \pm 1 . 2 5$    $7 . 7 5 \pm 0 . 0 9$ </td></tr><tr><td></td><td colspan=3>RND-AE       $1 4 2 . 5 3 \pm 0 . 5 0$    $2 . 7 1 \pm 0 . 7 3$ </td><td colspan=7> $3 . 8 1 \pm 0 . 0 3$                   $2 3 . 0 7 \pm 1 . 1 5$    $4 . 2 2 \pm 0 . 1 8$  $2 6 7 . 7 0 \pm 1 . 0 0$    $3 . 7 2 \pm 0 . 0 1$     $1 4 6 . 3 0 \pm 1 . 6 9$     $2 0 . 7 7 \pm 0 . 9 5$   3.20 ± 0.05</td></tr><tr><td></td><td colspan=2>RND-RLS      $1 4 2 . 4 8 \pm 0 . 5 5$ </td><td> $2 . 6 8 \pm 0 . 7 1$ </td><td colspan=7> $2 6 5 . 5 7 \pm 1 . 0 4$    $3 . 7 6 \pm 0 . 0 3$    147.43 ± 1.71   21.55 ± 0.92   $5 . 4 8 \pm 0 . 1 2$ </td></tr><tr><td></td><td colspan=2>ADM-SGD     $1 4 7 . 9 1 \pm 1 . 1 5$ </td><td> $2 . 5 8 \pm 0 . 6 8$ </td><td colspan=6> $2 8 0 . 6 3 \pm 2 . 1 6$    $3 . 9 4 \pm 0 . 0 5$    153.44 ± 1.75   18.48 ± 1.35</td><td> $7 . 5 7 \pm 0 . 1 2$ </td></tr><tr><td></td><td colspan=2>ADM-SE      143.52 ± 0.76</td><td>2.43 ± 0.59</td><td colspan=6> $2 7 2 . 9 3 \pm 0 . 4 2$   3.76 ± 0.01   149.35 ± 1.25   13.12 ± 1.15</td><td>2.78 ± 0.10</td></tr><tr><td></td><td colspan=2>ADM-AE      $1 4 1 . 4 6 \pm 0 . 7 0$ </td><td> $1 . 7 9 \pm 0 . 5 7$ </td><td>265.40 ± 0.31</td><td></td><td colspan=4> $3 . 7 0 \pm 0 . 0 2$    142.34 ± 1.09   12.17 ± 0.58</td><td>2.74 ± 0.08</td></tr><tr><td>r</td><td colspan=2>ADM-RLS     142.15 ± 0.61</td><td> $1 . 8 4 \pm 0 . 6 2$ </td><td> $2 6 4 . 4 2 \pm 0 . 3 8$ </td><td></td><td colspan=4> $3 . 7 1 \pm 0 . 0 2$    145.31 ± 1.42   12.58 ± 0.74</td><td> $4 . 9 2 \pm 0 . 0 9$ </td></tr><tr><td>e</td><td colspan=2>GKS-SGD      $1 4 6 . 0 5 \pm 1 . 0 1$ </td><td> $2 . 7 4 \pm 0 . 7 1$ </td><td> $2 7 8 . 9 7 \pm 2 . 0 0$  $2 7 1 . 3 4 \pm 0 . 4 8$ </td><td></td><td colspan=4> $3 . 8 8 \pm 0 . 0 6$     $1 5 6 . 1 8 \pm 1 . 8 1$    19.52 ± 1.31 $3 . 7 8 \pm 0 . 0 3$     $1 5 1 . 8 3 \pm 1 . 3 2$ </td><td> $6 . 9 8 \pm 0 . 0 8$  $2 . 9 2 \pm 0 . 1 0$ </td></tr><tr><td></td><td>GKS-AE</td><td>141.65 ± 0.52</td><td>1.88 ± 0.55</td><td> $2 6 3 . 0 1 \pm 0 . 4 1$ </td><td></td><td> $3 . 7 1 \pm 0 . 0 2$ </td><td></td><td colspan=2> $1 7 . 6 3 \pm 1 . 1 7$ 143.51 ± 1.14    $1 5 . 6 7 \pm 0 . 9 3$ </td><td> $2 . 7 9 \pm 0 . 0 9$ </td></tr><tr><td></td><td></td><td></td><td> $1 . 8 1 \pm 0 . 5 1$ </td><td> $2 6 4 . 4 4 \pm 0 . 3 5$ </td><td></td><td> $3 . 7 2 \pm 0 . 0 2$ </td><td></td><td colspan=2>145.57 ± 1.27   16.10 ± 1.08</td><td> $7 . 1 5 \pm 0 . 1 4$ </td></tr><tr><td></td><td>STG-SGD</td><td>143.94 ± 1.01</td><td>2.51 ± 0.59</td><td> $2 7 8 . 9 3 \pm 2 . 0 0$ </td><td></td><td> $3 . 8 9 \pm 0 . 0 3$ </td><td></td><td colspan=2>150.84 ± 1.03   17.85 ± 0.93</td><td> $7 . 5 3 \pm 0 . 1 1$ </td></tr><tr><td></td><td>STG-SE</td><td>143.57 ± 0.69</td><td>2.55 ± 0.63</td><td> $2 7 0 . 5 7 \pm 0 . 4 7$ </td><td></td><td>3.88 ± 0.02</td><td></td><td colspan=2>140.44 ± 1.30   13.18 ± 0.97</td><td>2.76 ± 0.07</td></tr><tr><td></td><td>STG-RLS</td><td>140.53 ± 0.57</td><td>1.79 ± 0.55</td><td>260.73 ± 0.33</td><td></td><td colspan=5> $3 . 7 0 \pm 0 . 0 2$    139.14 ± 0.98   13.05 ± 0.84  5.59 ± 0.17</td></tr><tr><td></td><td>STG-AE (ours)</td><td>138.61 ± 0.60</td><td> $\mathbf { 1 . 6 8 \pm 0 . 5 1 }$ </td><td>252.97 ± 0.39</td><td></td><td colspan=5> $\mathbf { 3 . 6 6 \pm 0 . 0 1 }$    138.97 ± 0.85    $\underline { { 1 1 . 1 0 \pm 0 . 8 1 } }$   2.66 ± 0.08</td></tr><tr><td></td><td colspan=2>STS-AE (ours)  133.82 ± 0.63</td><td>1.75 ± 0.53</td><td colspan=7>244.18 ± 0.31   $\underline { { 3 . 6 8 \pm 0 . 0 1 } }$    132.78 ± 0.90  10.51 ± 0.78 2.56 ± 0.06</td></tr><tr><td></td><td colspan=2>RND-SGD     104.97 ± 1.23</td><td> $1 . 7 8 \pm 0 . 6 6$ </td><td colspan=7>187.55 ± 1.11   $2 . 5 1 \pm 0 . 9 4$    131.90 ± 0.93    $1 3 . 4 6 \pm 1 . 2 3$   1.41 ± 0.09</td></tr><tr><td></td><td>RND-AE</td><td> $9 9 . 2 4 \pm 0 . 3 9$ </td><td> $0 . 7 6 \pm 0 . 0 3$ </td><td>180.01 ± 0.35</td><td></td><td> $1 . 8 5 \pm 0 . 7 0$  $1 . 3 2 \pm 0 . 1 5$ </td><td></td><td colspan=2> $8 . 3 0 \pm 1 . 9 3$ 131.51 ± 0.33    $7 . 6 6 \pm 0 . 2 7$ </td><td>1.29 ± 0.10</td></tr><tr><td></td><td>ADM-SGD</td><td> $9 9 . 8 9 \pm 0 . 7 8$ 107.95 ± 1.21</td><td> $1 . 5 8 \pm 0 . 6 6$ </td><td colspan=4> $\begin{array} { l } { { \bf { 2 8 2 . 5 5 } } = { \bf { 3 1 2 } } } \\ { { \bf { 1 8 7 . 5 5 } } \pm { \bf { 1 . 1 2 } } } \end{array}$    $2 . 5 1 \pm 0 . 9 4$ </td><td colspan=2> $7 . 9 0 \pm 0 . 3 9$ 131.89 ± 0.93   13.17 ± 1.23</td><td> $1 . 3 7 \pm 0 . 0 8$ </td></tr><tr><td></td><td>ADM-SE</td><td> $9 7 . 6 9 \pm 3 . 0 2$ </td><td> $0 . 7 7 \pm 0 . 1 8$ </td><td colspan=4> $1 8 0 . 1 2 \pm 2 . 4 6$    $1 . 8 5 \pm 0 . 7 0$ </td><td colspan=2>130.51 ± 0.99    $8 . 2 1 \pm 1 . 9 8$ </td><td> $2 . 4 6 \pm 0 . 4 7$ </td></tr><tr><td></td><td>ADM-AE</td><td> $9 6 . 3 1 \pm 0 . 3 2$ </td><td> $0 . 7 5 \pm 0 . 0 2$ </td><td colspan=4> $1 7 7 . 8 8 \pm 0 . 3 4$    $1 . 2 3 \pm 0 . 1 2$ </td><td colspan=2>127.44 ± 0.41    $6 . 8 6 \pm 0 . 2 3$ </td><td> $1 . 2 9 \pm 0 . 0 9$ </td></tr><tr><td>e</td><td>ADM-RLS</td><td> $9 7 . 5 0 \pm 0 . 5 5$  $1 0 7 . 5 6 \pm 1 . 3 1$ </td><td> $0 . 7 4 \pm 0 . 0 5$ </td><td> $\underline { { 1 7 5 . 4 6 \pm 0 . 3 8 } }$ </td><td></td><td colspan=2> $\overline { { 1 . 3 0 \pm 0 . 2 1 } }$  $2 . 5 0 \pm 0 . 9 4$ </td><td colspan=2>129.98 ± 0.52   8.07 ± 0.37</td><td> $2 . 1 4 \pm 0 . 3 4$ </td></tr><tr><td></td><td>GKS-SE</td><td> $9 6 . 7 5 \pm 1 . 1 9$ </td><td> $1 . 3 8 \pm 0 . 6 6$  $1 . 0 3 \pm 0 . 1 4$ </td><td> $\overline { { 1 8 7 . 3 4 \pm 1 . 1 9 } }$  $1 8 0 . 5 3 \pm 2 . 3 7$ </td><td></td><td> $1 . 6 9 \pm 0 . 6 0$ </td><td></td><td colspan=2>130.23 ± 0.96   12.14 ± 1.53</td><td>2.47 ± 0.29</td></tr><tr><td></td><td>GKS-AE</td><td>94.89 ± 1.38</td><td> $0 . 8 1 \pm 0 . 0 5$ </td><td>179.93 ± 0.62</td><td></td><td> $1 . 2 9 \pm 0 . 1 9$ </td><td></td><td colspan=2>129.45 ± 0.55   10.95 ± 0.86</td><td>1.11 ± 0.12</td></tr><tr><td></td><td>GKS-RLS</td><td>93.42 ± 1.29 $1 0 3 . 5 5 \pm 1 . 2 9$ </td><td>0.79 ± 0.11</td><td colspan=2>178.13 ± 1.14</td><td>1.32 ± 0.18</td><td></td><td>130.63 ± 0.91</td><td>12.74 ± 0.95</td><td>2.57 ± 0.15</td></tr><tr><td></td><td>STG-SE</td><td>98.91 ± 2.99</td><td> $0 . 7 5 \pm 0 . 1 9$ </td><td colspan=2>179.44 ± 2.47</td><td> $2 . 5 0 \pm 0 . 9 4$ 1.96 ± 0.62</td><td></td><td>129.83 ± 0.97</td><td>8.40 ± 1.93</td><td>2.54 ± 0.45</td></tr><tr><td></td><td>STG-RLS</td><td> $9 5 . 2 6 \pm 0 . 9 8$ </td><td>0.71 ± 0.03</td><td> $1 7 5 . 9 5 \pm 0 . 3 1$ </td><td></td><td colspan=2> $1 . 2 6 \pm 0 . 1 9$ </td><td colspan=2> $1 2 8 . 3 5 \pm 0 . 3 5$     $7 . 9 1 \pm 0 . 4 3$ </td><td> $2 . 2 4 \pm 0 . 1 2$ </td></tr><tr><td></td><td>STG-AE (ours)</td><td>92.22 ± 0.38</td><td> $\underline { { 0 . 6 7 \pm 0 . 0 3 } }$ </td><td>174.81 ± 0.27</td><td></td><td colspan=2>1.24 ± 0.17</td><td colspan=2>123.32 ± 0.29   6.74 ± 0.32</td><td>0.98 ± 0.07</td></tr><tr><td></td><td>STS-AE (ours)</td><td> $\overline { { 8 7 . 2 8 \pm 0 . 3 2 } }$ </td><td>0.60 ± 0.04</td><td>177.88 ± 0.33</td><td></td><td colspan=2> $\mathbf { 1 . 1 9 \pm 0 . 1 6 }$ </td><td colspan=2>122.43 ± 0.35    $\mathbf { \bar { 6 } . 6 0 \pm 0 . 3 4 }$ </td><td>0.89 ± 0.08</td></tr><tr><td></td><td>RND-SGD</td><td>106.66 ± 2.03</td><td> $1 . 9 9 \pm 1 . 1 7$ </td><td colspan=4>187.14 ± 1.64   $2 . 5 9 \pm 1 . 0 5$ </td><td colspan=2>132.06 ± 0.98    $1 3 . 1 1 \pm 1 . 1 6$ </td><td>1.46 ± 0.09</td></tr><tr><td></td><td>RND-SE</td><td>97.66 ± 4.08</td><td>0.80 ± 0.11</td><td colspan=2>181.95 ± 3.17</td><td colspan=2>1.91 ± 0.59</td><td colspan=2>130.27 ± 1.17   8.27 ± 1.98</td><td>2.78 ± 0.52</td></tr><tr><td></td><td>RND-AE</td><td> $9 6 . 3 2 \pm 0 . 2 1$  $9 5 . 8 6 \pm 0 . 5 8$ </td><td>0.76 ± 0.02 $0 . 7 9 \pm 0 . 0 7$ </td><td>180.92 ± 0.19</td><td></td><td> $1 . 3 2 \pm 0 . 1 0$  $1 . 2 8 \pm 0 . 1 5$ </td><td></td><td>131.46 ± 0.30</td><td> $7 . 7 9 \pm 0 . 2 7$  $7 . 9 5 \pm 0 . 3 5$ </td><td> $1 . 3 9 \pm 0 . 0 7$ </td></tr><tr><td></td><td>ADM-SGD</td><td> $1 0 6 . 5 9 \pm 2 . 0 3$ </td><td> $1 . 9 9 \pm 1 . 1 7$ </td><td> $1 8 7 . 2 0 \pm 1 . 5 8$ </td><td></td><td> $2 . 5 9 \pm 1 . 0 5$ </td><td></td><td>132.04 ± 0.99</td><td> $1 3 . 1 1 \pm 1 . 1 6$ </td><td> $1 . 4 5 \pm 0 . 0 9$ </td></tr><tr><td></td><td>ADM-SE</td><td> $9 7 . 6 4 \pm 4 . 0 8$ </td><td> $0 . 7 9 \pm 0 . 0 9$ </td><td> $1 8 0 . 9 9 \pm 3 . 1 3$ </td><td></td><td> $1 . 9 4 \pm 0 . 5 6$ </td><td></td><td> $1 3 0 . 2 7 \pm 1 . 1 7$ </td><td> $8 . 2 3 \pm 2 . 0 1$ </td><td> $3 . 0 1 \pm 0 . 5 4$ </td></tr><tr><td></td><td>ADM-AE</td><td> $9 5 . 2 6 \pm 0 . 2 4$ </td><td> $0 . 7 4 \pm 0 . 0 1$ </td><td>179.96 ± 0.16</td><td></td><td> $1 . 2 5 \pm 0 . 0 9$ </td><td></td><td>128.43 ± 0.25</td><td> $6 . 7 6 \pm 0 . 2 5$ </td><td>1.37 ± 0.07</td></tr><tr><td></td><td>ADM-RLS</td><td> $9 6 . 1 2 \pm 0 . 3 9$  $1 0 4 . 5 1 \pm 2 . 1 1$ </td><td>0.77 ± 0.05 $1 . 9 8 \pm 1 . 1 7$ </td><td> $1 8 0 . 1 1 \pm 0 . 1 9$  $1 8 5 . 6 7 \pm 2 . 1 7$ </td><td></td><td colspan=2> $1 . 2 7 \pm 0 . 0 8$  $2 . 5 8 \pm 1 . 0 1$ </td><td>129.14 ± 0.53</td><td> $7 . 5 1 \pm 0 . 2 9$  $1 3 . 0 5 \pm 1 . 1 1$ </td><td>2.03 ± 0.23 $1 . 3 9 \pm 0 . 0 8$ </td></tr><tr><td></td><td>GKS-SE</td><td> $9 7 . 1 5 \pm 4 . 0 2$ </td><td>0.81 ± 0.08</td><td colspan=2> $1 8 1 . 7 0 \pm 3 . 1 3$ </td><td> $2 . 0 9 \pm 0 . 4 1$ </td><td></td><td>130.43 ± 1.13</td><td> $8 . 3 0 \pm 1 . 7 0$ </td><td> $2 . 6 1 \pm 0 . 3 5$ </td></tr><tr><td></td><td>GKS-AE</td><td> $9 5 . 3 1 \pm 0 . 2 2$ </td><td>0.73 ± 0.03</td><td colspan=2> $1 7 8 . 9 2 \pm 0 . 1 8$ </td><td>1.26 ± 0.15</td><td></td><td>128.45 ± 0.24</td><td>6.89 ± 0.28</td><td> $1 . 3 8 \pm 0 . 0 8$ </td></tr><tr><td></td><td>GKS-RLS</td><td> $9 6 . 0 5 \pm 0 . 6 1$ </td><td>0.76 ± 0.07</td><td colspan=2> $1 7 8 . 4 1 \pm 0 . 1 8$ </td><td> $1 . 2 5 \pm 0 . 1 3$ </td><td></td><td colspan=2>128.34 ± 0.35    $7 . 3 8 \pm 0 . 3 2$ </td><td>2.15 ± 0.28</td></tr><tr><td></td><td>STG-SGD</td><td> $1 0 4 . 5 2 \pm 3 . 1 3$ </td><td> $1 . 9 8 \pm 1 . 1 7$ </td><td colspan=2> $1 8 4 . 8 7 \pm 2 . 6 7$ </td><td> $2 . 5 8 \pm 1 . 0 5$ </td><td></td><td colspan=2> $1 3 1 . 7 1 \pm 0 . 9 9$     $1 3 . 0 5 \pm 1 . 1 0$ </td><td> $1 . 4 2 \pm 0 . 0 8$ </td></tr><tr><td></td><td>STG-SE</td><td> $9 8 . 1 2 \pm 4 . 0 7$ </td><td>0.80 ± 0.14</td><td colspan=2> $1 8 1 . 6 3 \pm 3 . 1 5$ </td><td colspan=2> $2 . 1 2 \pm 0 . 4 8$ </td><td colspan=2> $1 3 0 . 4 2 \pm 1 . 1 3$     $8 . 1 7 \pm 1 . 9 3$ </td><td> $2 . 9 7 \pm 0 . 5 6$ </td></tr><tr><td></td><td>STG-RLS</td><td> $9 4 . 9 8 \pm 0 . 2 5$ </td><td>0.71 ± 0.03</td><td colspan=2>178.98 ± 0.20</td><td colspan=2> $\underline { { 1 . 2 4 \pm 0 . 1 3 } }$ </td><td colspan=2>125.86 ± 0.21    $6 . 4 2 \pm 0 . 2 4$ </td><td> $2 . 0 3 \pm 0 . 2 1$ </td></tr><tr><td></td><td>STG-AE (ours)</td><td> $\underline { { 9 3 . 2 3 \pm 0 . 1 7 } }$ </td><td> $\underline { { 0 . 6 6 \pm 0 . 0 4 } }$ </td><td colspan=2> $\underline { { 1 7 7 . 9 3 \pm 0 . 1 5 } }$ </td><td colspan=2> $\mathbf { 1 . 2 0 \pm 0 . 1 2 }$ </td><td colspan=2> $\underline { { 1 2 3 . 4 7 \pm 0 . 2 6 } }$    5.86 ± 0.22</td><td> $1 . 3 9 \pm 0 . 1 2$ </td></tr><tr><td></td><td>STS-AE (ours)</td><td> $\mathbf { \overline { { 8 8 . 2 3 \pm 0 . 1 3 } } }$ </td><td>0.62 ± 0.04</td><td colspan=4> $\mathbf { 1 7 3 . 9 3 \pm 0 . 1 7 }$    $1 . 2 4 \pm 0 . 1 0$ </td><td colspan=2>121.39 ± 0.27    $\mathbf { \bar { 5 . 7 8 } \pm 0 . 2 6 }$ </td><td> $\mathbf { 1 . 3 5 \pm 0 . 1 0 }$ </td></tr><tr><td></td><td colspan=2>RND-SGD     $1 0 4 . 5 9 \pm 1 . 4 3$ </td><td> $1 . 5 3 \pm 0 . 6 6$ </td><td colspan=4> $1 8 7 . 3 4 \pm 1 . 3 2$    $2 . 4 6 \pm 1 . 0 3$ </td><td colspan=3>134.37 ± 1.49   13.06 ± 1.19  3.93 ± 0.57</td></tr><tr><td></td><td>RND-SE</td><td> $9 6 . 4 6 \pm 5 . 3 7$ </td><td> $0 . 8 2 \pm 0 . 1 3$ </td><td colspan=4> $1 8 1 . 7 5 \pm 2 . 2 2$    $1 . 3 8 \pm 0 . 0 9$ </td><td colspan=3>132.21 ± 1.96    $9 . 9 5 \pm 2 . 3 1$    $4 . 6 1 \pm 0 . 7 4$ </td></tr><tr><td></td><td>RND-AE</td><td> $9 5 . 7 0 \pm 0 . 6 5$ </td><td>0.78 ± 0.03</td><td colspan=4> $1 8 0 . 8 0 \pm 0 . 2 6$    $1 . 3 5 \pm 0 . 1 2$ </td><td colspan=3> $1 2 8 . 3 6 \pm 0 . 3 5$     $9 . 7 4 \pm 0 . 3 4$    $3 . 8 6 \pm 0 . 6 2$ </td></tr><tr><td></td><td>RND-RLS</td><td> $9 6 . 1 0 \pm 0 . 7 8$ </td><td> $0 . 8 0 \pm 0 . 0 4$ </td><td colspan=4> $1 8 0 . 7 9 \pm 0 . 2 9$    $1 . 3 5 \pm 0 . 1 8$ </td><td colspan=3> $1 2 8 . 8 9 \pm 0 . 5 3$     $9 . 8 8 \pm 0 . 3 6$    $4 . 2 7 \pm 0 . 5 0$ </td></tr><tr><td></td><td>ADM-SGD</td><td> $1 0 4 . 5 9 \pm 1 . 4 3$ </td><td> $1 . 5 3 \pm 0 . 6 6$ </td><td colspan=4> $1 8 6 . 3 5 \pm 1 . 3 2$    $2 . 4 3 \pm 1 . 0 3$ </td><td colspan=3> $1 3 2 . 1 9 \pm 1 . 5 0$     $1 3 . 0 2 \pm 1 . 0 9$    $3 . 7 0 \pm 0 . 5 3$ </td></tr><tr><td></td><td>ADM-SE</td><td> $9 4 . 4 6 \pm 5 . 3 7$ </td><td> $0 . 7 9 \pm 0 . 1 3$ </td><td colspan=4> $1 8 0 . 8 0 \pm 2 . 1 4$    $1 . 3 7 \pm 0 . 0 9$ </td><td colspan=3>130.44 ± 1.88    $8 . 8 9 \pm 2 . 3 9$   4.34 ± 0.67</td></tr><tr><td></td><td>ADM-AE</td><td> $9 3 . 6 5 \pm 0 . 7 6$ </td><td> $0 . 7 5 \pm 0 . 0 2$ </td><td colspan=4> $1 7 9 . 9 9 \pm 0 . 3 2$    $1 . 3 4 \pm 0 . 1 1$ </td><td colspan=2>127.46 ± 0.31    $\underline { { 7 . 9 5 \pm 0 . 4 1 } }$ </td><td>3.61 ± 0.55</td></tr><tr><td></td><td>ADM-RLS</td><td> $9 3 . 1 8 \pm 0 . 8 0$ </td><td>0.77 ± 0.03</td><td colspan=4>179.46 ± 0.38   $1 . 3 3 \pm 0 . 1 4$ </td><td colspan=2>128.12 ± 0.38    $\overline { { 8 . 4 0 \pm 0 . 3 9 } }$ </td><td> $4 . 0 6 \pm 0 . 5 0$ </td></tr><tr><td>L</td><td>GKS-SGD</td><td> $1 0 4 . 5 1 \pm 1 . 4 8$ </td><td>1.51 ± 0.62</td><td colspan=4>187.15 ± 1.28  2.42 ± 1.01</td><td colspan=2>132.07 ± 1.30   13.05 ± 1.16</td><td>3.91 ± 0.54</td></tr><tr><td>N</td><td>GKS-SE</td><td> $9 4 . 6 9 \pm 5 . 3 0$ </td><td> $0 . 9 2 \pm 0 . 1 0$ </td><td colspan=4> $1 8 1 . 4 7 \pm 2 . 1 4$    $1 . 3 8 \pm 0 . 1 2$ </td><td colspan=2>130.58 ± 1.81    $8 . 9 1 \pm 1 . 7 1$ </td><td> $4 . 4 8 \pm 0 . 7 1$ </td></tr><tr><td></td><td>GKS-AE</td><td> $9 3 . 8 8 \pm 0 . 8 9$ </td><td> $0 . 8 1 \pm 0 . 0 8$ </td><td colspan=2> $1 7 9 . 8 5 \pm 0 . 3 0$  $1 7 8 . 9 2 \pm 0 . 2 8$ </td><td colspan=2> $1 . 3 4 \pm 0 . 1 1$  $1 . 3 3 \pm 0 . 1 7$ </td><td colspan=2> $1 2 8 . 1 0 \pm 0 . 3 5$     $8 . 4 6 \pm 0 . 3 5$  $1 2 7 . 8 5 \pm 0 . 3 5$     $8 . 5 3 \pm 0 . 3 1$ </td><td> $3 . 5 9 \pm 0 . 5 4$  $4 . 1 8 \pm 0 . 4 7$ </td></tr><tr><td></td><td>STG-SGD</td><td> $9 4 . 1 2 \pm 0 . 7 7$  $1 0 4 . 5 9 \pm 1 . 4 3$ </td><td> $0 . 7 9 \pm 0 . 0 6$  $1 . 5 3 \pm 0 . 6 6$ </td><td colspan=2> $1 8 7 . 0 7 \pm 1 . 4 7$ </td><td colspan=2> $2 . 4 1 \pm 1 . 0 3$ </td><td colspan=2> $1 3 2 . 0 8 \pm 1 . 2 9$     $1 2 . 8 9 \pm 1 . 1 1$ </td><td> $3 . 9 8 \pm 0 . 5 7$ </td></tr><tr><td></td><td>STG-SE</td><td> $9 4 . 3 3 \pm 5 . 3 4$ </td><td>0.76 ± 0.13</td><td> $1 8 1 . 1 4 \pm 2 . 1 4$ </td><td></td><td colspan=2> $1 . 3 7 \pm 0 . 1 0$ </td><td colspan=2>130.18 ± 1.87    $8 . 9 8 \pm 2 . 3 2$ </td><td> $4 . 9 0 \pm 0 . 8 2$ </td></tr><tr><td></td><td>STG-RLS</td><td> $9 2 . 9 8 \pm 0 . 8 0$ </td><td> $0 . 7 4 \pm 0 . 0 3$ </td><td colspan=7> $1 7 8 . 1 2 \pm 0 . 2 9$    $1 . 3 3 \pm 0 . 1 5$    126.65 ± 0.31    $8 . 2 5 \pm 0 . 3 0$    $4 . 0 6 \pm 0 . 5 8$ </td></tr><tr><td></td><td colspan=10>STG-AE (ours)   $\underline { { 9 1 . 6 5 \pm 0 . 8 6 } }$    $\mathbf { 0 . 6 9 \pm 0 . 0 2 }$   $\underline { { 1 7 7 . 9 7 \pm 0 . 3 2 } }$    $\mathbf { 1 . 2 8 \pm 0 . 1 2 }$    124.29 ± 0.34    $8 . 2 1 \pm 0 . 3 3$    $\underline { { 2 . 9 8 \pm 0 . 6 5 } }$ </td></tr><tr><td></td><td colspan=10>STS-AE (ours)   $\overline { { 8 9 . 7 0 \pm 0 . 6 8 } }$    $\underline { { 0 . 7 2 \pm 0 . 0 3 } }$  174.99 ± 0.33   $\underline { { 1 . 3 1 \pm 0 . 1 6 } }$   121.45 ± 0.29    $\mathbf { 7 . 9 0 \pm 0 . 2 9 }$    $\mathbf { \overline { { 2 . 6 3 \pm 0 . 5 7 } } }$ </td></tr></table>

$$
\hat { \beta } _ { * }
$$

$$
\beta _ { * }
$$

$$
\beta _ { * }
$$

$$
\hat { \beta } _ { * }
$$

$$
\beta _ { * }
$$

$$
\beta _ { * }
$$

$$
\sigma _ { w }
$$

![](images/page_9_chart_0.jpg)

(a) Mean fixed-point estimator convergence

![](images/page_9_chart_2.jpg)

(b) Unknown vs. known $\beta _ { * }$ , test RMSE

Figure 2: Representative results for the linear model on the synthetic dataset: (a) estimation error between $\hat { \beta } _ { * }$ and the true mean fixed-point $\beta _ { * } ;   ( \mathsf { b } )$ test RMSE for STS-AE when $\beta _ { * }$ is unknown (estimated online) vs. known. Lower is better; shaded regions represent ±1 standard deviation.

![](images/page_9_chart_5.jpg)

Figure 3: Test RMSE (Eq. (146), top row) and model error (Eq. (149), bottom row) comparisons with respect to different values of $\rho , \sigma ,$ and $\sigma _ { w }$ on the synthetic dataset for the ResNet model; other parameters as in Table 4. Lower is better. Shaded regions represent ±1 standard deviation.

our proposed methods achieve lower test RMSE and model error than the baselines, demonstrating robustness under varying system dynamics. In particular, as $\rho$ decreases (faster drift), the gap between adaptive (-AE) and the (-SE), (-SGD), and (-RLS) baselines widens, highlighting the importance of Kalman-based tracking when drift is strong. Similarly, as $\sigma _ { w }$ increases (larger drift noise), our optimal selection policies (STG, STS) maintain a clear advantage over GKS, ADM and RND, indicating that informed sample selection becomes increasingly valuable when the model changes rapidly. We report the impacts of these parameters on the other models in App. M.

## 5 Conclusion

We propose Markovian Experimental Design, to determine an optimal data selection strategy over a model that is drifting according to linear dynamics coupled with Gaussian noise. The underlying stagewise and steady-state optimization problems can be solved using convex optimization techniques. Several interesting research questions remain open. More complex model drift dynamics, beyond Eq. (3), require reasoning about the concavity of the D-optimality objective, or another scalarization of the covariance, without explicitly solving the discrete algebraic Riccati equation. Another question of interest is whether the end-to-end optimization of the design selection admits a tractable, non-myopic, dynamic policy. Dynamic policies can also be studied in the adversarial setting, akin to Si Salem [62], removing the stochasticity of model dynamics. We discuss limitations in App. N.

## Acknowledgments and Disclosure of Funding

We gratefully acknowledge the support from the National Science Foundation under grants 2106891, 2107062, 2112471, and the National Science Foundation CAREER award under grant 2340482.

## References

[1] Amani Al-Shawabka, Francesco Restuccia, Salvatore D’Oro, Tong Jian, Bruno Costa Rendon, Nasim Soltani, Jennifer Dy, Stratis Ioannidis, Kaushik Chowdhury, and Tommaso Melodia. Exposing the fingerprint: Dissecting the impact of the wireless channel on radio fingerprinting. In IEEE INFOCOM 2020-IEEE Conference on Computer Communications, pages 646–655. IEEE, 2020.

[2] Mohammad Alali and Mahdi Imani. Deep reinforcement learning data collection for Bayesian inference of hidden Markov models. IEEE transactions on artificial intelligence, 2024.

[3] Billy Amzal, Frédéric Y Bois, Eric Parent, and Christian P Robert. Bayesian-optimal design via interacting particle systems. Journal of the American Statistical association, 101(474):773–785, 2006.

[4] Brian DO Anderson and John B Moore. Optimal filtering. Courier Corporation, 2005.

[5] Stephen Bach and Mark Maloof. A Bayesian approach to concept drift. Advances in neural information processing systems, 23, 2010.

[6] Manuel Baena-Garcıa, José del Campo-Ávila, Raul Fidalgo, Albert Bifet, Ricard Gavalda, and Rafael Morales-Bueno. Early drift detection method. In Fourth international workshop on knowledge discovery from data streams, volume 6, pages 77–86, 2006.

[7] Albert Benveniste, Michel Métivier, and Pierre Priouret. Adaptive algorithms and stochastic approximations, volume 22. Springer Science & Business Media, 2012.

[8] Gary Bishop, Greg Welch, et al. An introduction to the Kalman filter. Proc of SIGGRAPH, Course, 8(27599-23175):41, 2001.

[9] Stephen Boyd and Lieven Vandenberghe. Convex optimization. Cambridge university press, 2004.

[10] Julian Bright, Alessandro Cerè, Georgios Schinas, and Theiss Heilker. Automate model retraining with Amazon SageMaker Pipelines when drift is detected. https://aws.amazon.com/blogs/machine-learning/automate-model-retraining-with-amazon-sagemaker-pipelines-when-drift-is-detected/, 2021.

[11] Huanhuan Cao, Enhong Chen, Jie Yang, and Hui Xiong. Enhancing recommender systems under volatile userinterest drifts. In Proceedings of the 18th ACM conference on Information and knowledge management, pages 1257–1266, 2009.

[12] Kathryn Chaloner and Isabella Verdinelli. Bayesian experimental design: A review. Statistical science, pages 273–304, 1995.

[13] Fukun Chen, Moinak Ghoshal, Enfu Nan, Phuc Dinh, Imran Khan, Z Jonny Kong, Y Charlie Hu, and Dimitrios Koutsonikolas. A large-scale study of the potential of multi-carrier access in the 5g era. In International Conference on Passive and Active Network Measurement, pages 469–484. Springer, 2025.

[14] Song Chen. Beijing PM2.5. UCI Machine Learning Repository, 2015. DOI: https://doi.org/10.24432/C5JS49.

[15] Susan Corbett. The retention of personal information online: A call for international regulation of privacy law. Computer Law & Security Review, 29(3):246–254, 2013.

[16] Anton Dries and Ulrich Rückert. Adaptive concept drift detection. Statistical Analysis and Data Mining: The ASA Data Science Journal, 2(5-6):311–327, 2009.

[17] Hovav A Dror and David M Steinberg. Sequential experimental designs for generalized linear models. Journal of the American Statistical Association, 103(481):288–298, 2008.

[18] Christopher C Drovandi, James M McGree, and Anthony N Pettitt. Sequential monte carlo for Bayesian sequentially designed experiments for discrete data. Computational Statistics & Data Analysis, 57(1):320–335, 2013.

[19] Shamak Dutta, Nils Wilde, and Stephen L Smith. A unified approach to optimally solving sensor scheduling and sensor selection problems in kalman filtering. In 2023 62nd IEEE Conference on Decision and Control (CDC), pages 1170–1176. IEEE, 2023.

[20] Ky Fan. On a theorem of Weyl concerning eigenvalues of linear transformations i. Proceedings of the National Academy of Sciences, 35(11):652–655, 1949.

[21] Hadi Fanaee-T and Joao Gama. Event labeling combining ensemble detectors and background knowledge. Progress in Artificial Intelligence, 2(2):113–127, 2014.

[22] William Feller. An introduction to probability theory and its applications, volume 2. John Wiley & Sons, 1991.

[23] Adam Foster, Desi R Ivanova, Ilyas Malik, and Tom Rainforth. Deep adaptive design: Amortizing sequential Bayesian experimental design. In International conference on machine learning, pages 3384–3395. PMLR, 2021.

[24] Marguerite Frank and Philip Wolfe. An algorithm for quadratic programming. Naval research logistics quarterly, 3(1-2):95–110, 1956.

[25] Robert G Gallager. Stochastic processes: Theory for Applications. Cambridge University Press, 2013.

[26] William W Hager. Updating the inverse of a matrix. SIAM review, 31(2):221–239, 1989.

[27] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 770–778, 2016.

[28] Xun Huan, Jayanth Jagalur, and Youssef Marzouk. Optimal experimental design: Formulations and computations. Acta Numerica, 33:715–840, 2024.

[29] Xun Huan and Youssef M Marzouk. Simulation-based optimal Bayesian experimental design for nonlinear systems. Journal of Computational Physics, 232(1):288–317, 2013.

[30] Xun Huan and Youssef M Marzouk. Sequential Bayesian optimal experimental design via approximate dynamic programming. arXiv preprint arXiv:1604.08320, 2016.

[31] Aditi Jha, Zoe C Ashwood, and Jonathan W Pillow. Active learning for discrete latent variable models. Neural computation, 36(3):437–474, 2024.

[32] Rudolph Emil Kalman. A new approach to linear filtering and prediction problems. Journal of basic Engineering, 82(1):35–45, 1960.

[33] Jarek Kazmierczak, Khalid Salama, and Valentin Huerta. MLOps: Continuous delivery and automation pipelines in machine learning. https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning, 2024. Google Cloud Architecture center.

[34] Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.

[35] J Zico Kolter and Marcus A Maloof. Dynamic weighted majority: An ensemble method for drifting concepts. The Journal of Machine Learning Research, 8:2755–2790, 2007.

[36] Ivan Koychev. Gradual forgetting for adaptation to concept drift. In Proceedings of the ECAI 2000 Workshop on Current Issues in Spatio-Temporal Reasoning, 2000.

[37] Steven George Krantz and Harold R Parks. The implicit function theorem: history, theory, and applications. Springer Science & Business Media, 2002.

[38] Ludmila I Kuncheva. Classifier ensembles for changing environments. In International workshop on multiple classifier systems, pages 1–15. Springer, 2004.

[39] Harold J Kushner and G George Yin. Stochastic approximation and recursive algorithms and applications. Springer, 2003.

[40] Lap Chi Lau, Robert Wang, and Hong Zhou. Experimental design using interlacing polynomials. In 2025 Symposium on Simplicity in Algorithms (SOSA), pages 452–464. SIAM, 2025.

[41] Lap Chi Lau and Hong Zhou. A local search framework for experimental design. SIAM Journal on Computing, 51(4):900–951, 2022.

[42] Jinpeng Li, Hang Yu, Zhenyu Zhang, Xiangfeng Luo, and Shaorong Xie. Concept drift adaptation by exploiting drift type. ACM Transactions on Knowledge Discovery from Data, 18(4):1–22, 2024.

[43] Lennart Ljung and Torsten Söderström. Theory and practice of recursive identification. MIT press, 1983.

[44] Andreas Lommatzsch, Benjamin Kille, and Sahin Albayrak. Incorporating context and trends in news recommender systems. In Proceedings of the international conference on web intelligence, pages 1062–1068, 2017.

[45] Jie Lu, Anjin Liu, Fan Dong, Feng Gu, Joao Gama, and Guangquan Zhang. Learning under concept drift: A review. IEEE transactions on knowledge and data engineering, 31(12):2346–2363, 2018.

[46] Horia Mania, Ali Jadbabaie, Devavrat Shah, and Suvrit Sra. Time varying regression with hidden linear dynamics. In Learning for Dynamics and Control Conference, pages 858–869. PMLR, 2022.

[47] Albert W Marshall, Ingram Olkin, and Barry C Arnold. Inequalities: theory of majorization and its applications. Springer, 1979.

[48] Peter Müller, Don A Berry, Andy P Grieve, Michael Smith, and Michael Krams. Simulationbased sequential Bayesian design. Journal of statistical planning and inference, 137(10):3140–3150, 2007.

[49] Kevin P Murphy. Machine learning: a probabilistic perspective. MIT press, 2012.

[50] Aleksandar Nikolov, Mohit Singh, and Uthaipon Tantipongpipat. Proportional volume sampling and approximation algorithms for a-optimal design. Mathematics of Operations Research, 47(2):847–877, 2022.

[51] Cam Nugent. S&P 500 stock data. Kaggle, 2018. [https://www.kaggle.com/datasets/camnugent/sandp500](https://www.kaggle.com/datasets/camnugent/sandp500).

[52] R Kelley Pace and Ronald Barry. Sparse spatial autoregressions. Statistics & Probability Letters, 33(3):291–297, 1997.

[53] Thrasyvoulos Pappas, Alan Laub, and Nils Sandell. On the numerical solution of the discretetime algebraic Riccati equation. IEEE Transactions on Automatic Control, 25(4):631–641, 1980.

[54] Thomas Parr, Karl Friston, and Peter Zeidman. Active data selection and information seeking. Algorithms, 17(3):118, 2024.

[55] Friedrich Pukelsheim. Optimal design of experiments. SIAM, 2006.

[56] Randy J Read, Robert D Oeffner, and Airlie J McCoy. Measuring and using information gained by observing diffraction data. Biological Crystallography, 76(3):238–247, 2020.

[57] Francesco Restuccia, Salvatore D’Oro, Amani Al-Shawabka, Mauro Belgiovine, Luca Angioloni, Stratis Ioannidis, Kaushik Chowdhury, and Tommaso Melodia. Deepradioid: Real-time channel-resilient optimization of deep learning-based radio fingerprinting algorithms. In Proceedings of the twentieth ACM international symposium on mobile ad hoc networking and computing, pages 51–60, 2019.

[58] Herbert Robbins. Some aspects of the sequential design of experiments. Bulletin of the American Mathematical Society, 58(5):527–535, 1952.

[59] Herbert Robbins and Sutton Monro. A stochastic approximation method. The annals of mathematical statistics, pages 400–407, 1951.

[60] Kunal Sankhe, Mauro Belgiovine, Fan Zhou, Shamnaz Riyaz, Stratis Ioannidis, and Kaushik Chowdhury. Oracle: Optimized radio classification through convolutional neural networks. In IEEE INFOCOM 2019-IEEE conference on computer communications, pages 370–378. IEEE, 2019.

[61] Manohar Shamaiah, Siddhartha Banerjee, and Haris Vikalo. Greedy sensor selection: Leveraging submodularity. In 49th IEEE conference on decision and control (CDC), pages 2572–2577. IEEE, 2010.

[62] Tareq Si Salem. Adaptive transductive inference via sequential experimental design with contextual retention. In NeurIPS 2024 Workshop on Bayesian Decision-making and Uncertainty, 2024.

[63] Mohit Singh and Weijun Xie. Approximate positive correlated distributions and approximation algorithms for d-optimal design. In Proceedings of the Twenty-Ninth Annual ACM-SIAM Symposium on Discrete Algorithms, pages 2240–2255. SIAM, 2018.

[64] Arno Strouwen, Bart M Nicolaï, and Peter Goos. Adaptive and robust experimental design for linear dynamical models using Kalman filter. Statistical Papers, 64(4):1209–1231, 2023.

[65] Dries Telen, Dominique Vercammen, Filip Logist, and Jan Van Impe. Robustifying optimal experiment design for nonlinear, dynamic (bio) chemical systems. Computers & chemical engineering, 71:415–425, 2014.

[66] Christopher Tosh, Mauricio Tec, and Wesley Tansey. Targeted active learning for probabilistic models. arXiv preprint arXiv:2210.12122, 2022.

[67] Alexander Tsesis. Data subjects’ privacy rights: regulation of personal data retention and erasure. U. Colo. L. Rev., 90:593, 2019.

[68] Abraham Wald. Sequential analysis. Courier Corporation, 1947.

[69] Ke Wan, Yi Liang, and Susik Yoon. Online drift detection with maximum concept discrepancy. In Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 2924–2935, 2024.

[70] Haixun Wang, Wei Fan, Philip S Yu, and Jiawei Han. Mining concept-drifting data streams using ensemble classifiers. In Proceedings of the ninth ACM SIGKDD international conference on Knowledge discovery and data mining, pages 226–235, 2003.

[71] Shuo Wang, Leandro L Minku, and Xin Yao. A systematic study of online class imbalance learning with concept drift. IEEE transactions on neural networks and learning systems, 29(10):4802–4821, 2018.

[72] Gerhard Widmer and Miroslav Kubat. Learning in the presence of concept drift and hidden contexts. Machine learning, 23(1):69–101, 1996.

[73] Lintao Ye, Sandip Roy, and Shreyas Sundaram. On the complexity and approximability of optimal sensor selection for kalman filtering. In 2018 Annual American Control Conference (ACC), pages 5049–5054. IEEE, 2018.

Table 3: Summary of Notation

<table><tr><td colspan="2">Markovian Experimental Design</td><td colspan="2">Bayesian Linear Regression &amp; Experimental Design</td></tr><tr><td> $n _ { k } \in \mathbb { N }$ </td><td># of samples at stage k</td><td> $n \in \mathbb { N }$ </td><td># of samples</td></tr><tr><td> $\mathcal { X } _ { k } \subset \mathbb { R } ^ { d }$ </td><td>candidate feature vectors at stage k</td><td> $\mathcal { X } \subset \mathbb { R } ^ { d }$ </td><td>candidate feature vectors</td></tr><tr><td> $p _ { k } \in \mathbb { N }$ </td><td> $| \bar { \boldsymbol { x } } _ { k } |$  # of candidate feature vectors</td><td> $p \in \mathbb { N }$ </td><td># of candidate feature vectors |X|</td></tr><tr><td> $\dot { \boldsymbol { \beta } } _ { k } \in \mathbb { R } ^ { d }$ </td><td>model at stage k</td><td> $\bar { \boldsymbol { \beta } } \in \mathbb { R } ^ { d }$ </td><td>model</td></tr><tr><td> $\stackrel { \cdot } { \boldsymbol { X } _ { k } } \stackrel { \kappa } { \in } \mathbb { R } ^ { n _ { k } \times d }$ </td><td>design matrix at stage k</td><td> $\dot { \boldsymbol { X } } \in \mathbb { R } ^ { n \times d }$ </td><td>design matrix</td></tr><tr><td> $\ddot { \pmb y } _ { k } \in \mathbb { R } ^ { n _ { k } }$ </td><td>labels at stage k</td><td> $\pmb { y } \in \mathbb { R } ^ { n }$ </td><td>labels</td></tr><tr><td> $\pmb { n } _ { k } ^ { \cdot \cdot } \in \mathbb { N } ^ { p _ { k } }$ </td><td>integral selection policy at stage k</td><td> $\pmb { n } \in \mathbb { N } ^ { p }$ </td><td>integral selection policy</td></tr><tr><td> $\pmb { \pi } _ { k } \in [ 0 , 1 ] ^ { p _ { k } }$ </td><td>fractional selection policy at stage k</td><td> $\pmb { \pi } \in [ 0 , 1 ] ^ { p }$ </td><td>fractional selection policy</td></tr><tr><td> $\hat { \boldsymbol { \beta } } _ { k } \in \mathbb { R } ^ { d }$ </td><td> $k \: ( \equiv \hat { \boldsymbol { \beta } } _ { k | k } )$  MAP estimate at stage</td><td> $\hat { \boldsymbol { \beta } } \in \mathbb { R } ^ { d }$ </td><td>MAP estimate</td></tr><tr><td> $\pmb { \xi } _ { k } \in \mathbb { R } ^ { d }$ </td><td> $\hat { \beta } _ { k } - \beta _ { k }$  error</td><td> $\pmb { \xi } \in \mathbb { R } ^ { d }$ </td><td> $\hat { \beta } - \beta$  error</td></tr><tr><td> $\boldsymbol { \epsilon } _ { k } \in \mathbb { R } ^ { n _ { k } }$ </td><td>additive i.i.d. noise at stage k</td><td> $\dot { \epsilon } \in \mathbb { R } ^ { n }$ </td><td>additive i.i.d. noise</td></tr><tr><td> $\pmb { w } _ { k } \in \mathbb { R } ^ { d }$ </td><td>Gaussian model drift at stage k</td><td></td><td>Common Notation</td></tr><tr><td> $\boldsymbol { A } \in \mathbb { R } ^ { d \times d }$ </td><td>state transition matrix</td><td> $d \in \mathbb { N }$ </td><td># of features</td></tr><tr><td> $\sigma _ { w } ^ { 2 } \in \mathbb { R } _ { + }$ </td><td>Gaussian model drift variance</td><td> $\sigma ^ { 2 } \in \mathbb { R } _ { + }$ </td><td>additive noise variance</td></tr><tr><td> $\hat { \boldsymbol { \beta } } _ { k | k - 1 } \in \mathbb { R } ^ { d }$ </td><td>MAP estimate at stage k before observing  $( \boldsymbol { X } _ { k } , \boldsymbol { y } _ { k } )$ </td><td> $\beta _ { 0 } \in \mathbb { R } ^ { d }$ </td><td>prior mean</td></tr><tr><td> $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } \in \mathbb { R } ^ { d \times d }$ </td><td>covariance estimate at stage k before ob-  $( \boldsymbol { X } _ { k } , \boldsymbol { y } _ { k } )$  serving</td><td> $\mathbf { \Sigma } _ { 0 } \in \mathbb { R } ^ { d \times d }$ </td><td>prior covariance</td></tr><tr><td> $\hat { \boldsymbol { \beta } } _ { k | k } \in \mathbb { R } ^ { d }$ </td><td> $\mathrm { M A P }$  estimate at stage k after observing  $( \boldsymbol { X } _ { k } , \boldsymbol { y } _ { k } )$ </td><td> $X ( \cdot )$ </td><td>design matrix map (Eq. (38))</td></tr><tr><td> $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } \in \mathbb { R } ^ { d \times d }$ </td><td>covariance estimate at stage k after observ-  $( \boldsymbol { X } _ { k } , \boldsymbol { y } _ { k } )$ </td><td> $\boldsymbol { B } ( \cdot ) \in \mathbb { R } ^ { d \times d }$ </td><td>weighted sum of outer products xixi</td></tr><tr><td> $\overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } \in \mathbb { R } ^ { d \times d }$ </td><td>ing steady-state covariance</td><td></td><td></td></tr><tr><td> $\dot { \boldsymbol { \beta } } _ { * } \in \mathbb { R } ^ { d }$ </td><td>mean fixed-point</td><td> $G \left( \cdot \right)$ </td><td>D-optimal design objective</td></tr><tr><td> $\hat { \boldsymbol { \beta } } _ { * } \in \mathbb { R } ^ { d }$ </td><td>mean fixed-point estimate</td><td></td><td></td></tr><tr><td> $\stackrel { \cdot } { \rho } \in ( 0 , 1 )$ </td><td>interpolation parameter</td><td></td><td></td></tr><tr><td> $\dot { \overline { { \mathbf { K } } } } \in \dot { \mathbb { R } ^ { d \times n } }$ </td><td>steady-state Kalman gain</td><td></td><td></td></tr></table>

## A Dynamical System Estimation using Kalman Filters

For completeness, we review dynamical system estimation via Kalman filters. The topic is classic; we refer the interested reader to Gallager [25] and Anderson & Moore [4], whom we follow in the exposition below.

## A.1 Dynamical System Model

Consider a dynamical system that consists of a sequence of multivariate Gaussian random variables $\{ \beta _ { k } \} _ { k = 1 } ^ { \infty } \in \mathring { \mathbb { R } ^ { d } }$ where $\beta _ { 1 }$ is sampled from a prior normal distribution with mean $\beta _ { 0 }   \in   \mathbb { R } ^ { d }$ and covariance $\mathbf { \Sigma } _ { 0 } \in \mathbb { R } ^ { d \times d } , \mathrm { i . e . , }   \pmb { \beta } _ { 1 } \sim \mathcal { N } \left( \pmb { \beta } _ { 0 } , \pmb { \Sigma } _ { 0 } \right)$ , and $\beta _ { k + 1 }$ evolves from $\beta _ { k }$ for $k \geq 1$ as follows:

$$
\begin{array} { r } { \mathbf { \boldsymbol { \beta } } _ { k + 1 } = \mathbf { \boldsymbol { A } } _ { k } \mathbf { \boldsymbol { \beta } } _ { k } + \mathbf { \boldsymbol { w } } _ { k } , \quad \mathbf { \boldsymbol { w } } _ { k } \sim \mathcal { N } \left( \mathbf { 0 } , \mathbf { \Sigma } _ { \mathbf { \boldsymbol { w } } _ { k } } \right) , } \end{array}\tag{17}
$$

where $\pmb { A } _ { k } \in \mathbb { R } ^ { d \times d }$ is a known state transition matrix and $\pmb { w } _ { k } \in \mathbb { R } ^ { d }$ is the process noise for $k \geq 1$ with covariance matrix $\mathbf { \Sigma } _ { \boldsymbol { w } _ { k } } \in \mathbb { R } ^ { d \times d }$ . In addition, observations $\pmb { y } _ { k } \in \mathbb { R } ^ { n }$ are given by:

$$
\begin{array} { r } { \boldsymbol { y } _ { k } = \boldsymbol { X } _ { k } \boldsymbol { \beta } _ { k } + \boldsymbol { e } _ { k } , \quad \boldsymbol { e } _ { k } \sim \mathcal { N } \left( \mathbf { 0 } , \mathbf { \Sigma } _ { \boldsymbol { e } _ { k } } \right) , } \end{array}\tag{18}
$$

where each measurement matrix yields $\boldsymbol { X } _ { k } = \left[ \boldsymbol { x } _ { i k } ^ { \top } \right] _ { i = 1 } ^ { n } \in \mathbb { R } ^ { n \times d }$ and $e _ { k } \in \mathbb { R } ^ { n }$ is the measurement noise for $k \geq 1$ with covariance matrix $\mathbf { \Sigma } _ { \boldsymbol { e } _ { k } } \in \mathbb { R } ^ { n \times n }$ . Assuming the initial state $\beta _ { 1 }$ and the noise vectors at each stage $w _ { k }$ and $e _ { k }$ are all mutually independent, the Kalman filter computes the MAP estimate of $\beta _ { k }$ at each stage [32, 25]. The Kalman filter is a recursive algorithm for state estimation in systems with uncertain and noisy measurements, optimally combining past observations and a mathematical model to estimate the current state by minimizing the mean squared error between the estimated and true states. Being modeled on a Markov chain, it requires only the estimated state from the previous time step and the current measurement to compute the current estimate, unlike batch estimation techniques that need a history of observations and estimates [32, 25].

## A.2 Estimation

Formally, the notation $\hat { \beta } _ { k | k ^ { \prime } }$ defines each stage estimation of the model vector at stage k given observations up to and including stage $k ^ { \prime } \leq k$ . The respective errors are defined as $\pmb { \xi } _ { k | k ^ { \prime } } = \hat { \pmb { \beta } } _ { k | k ^ { \prime } }   -   \pmb { \beta } _ { k }$ Each stage is represented by $\hat { \beta } _ { k | k }$ and $\Sigma _ { \xi _ { k | k } }$ , which are the a posteriori stage estimate mean and estimate covariance matrix at stage k given the observations up to and including stage k respectively. Kalman filter equations can be divided into two phases, which are a priori (predict) and a posteriori (update) phases. The a priori phase of the Kalman filter equations is defined as [25, 8]:

$$
\hat { \pmb { \beta } } _ { k | k - 1 } = \pmb { A } _ { k } \hat { \pmb { \beta } } _ { k - 1 | k - 1 } ,\tag{19}
$$

$$
\mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } = \mathbf { A } _ { k } \mathbf { \Sigma } _ { \mathbf { \xi } _ { k - 1 | k - 1 } } \mathbf { A } _ { k } ^ { \top } + \mathbf { \Sigma } _ { \mathbf { w } _ { k } } .\tag{20}
$$

After we see the evidence at stage $k ,$ we compute the Kalman gain as [8]:

$$
\begin{aligned} { { \bf K } _ { k } = { \bf \Sigma } _ { { \bf \xi } _ { k | k - 1 } } { \bf X } _ { k } ^ { \top } \left( { \bf X } _ { k } { \bf \Sigma } _ { { \bf \xi } _ { k | k - 1 } } { \bf X } _ { k } ^ { \top } + { \bf \Sigma } _ { { \bf e } _ { k } } \right) ^ { - 1 } , } \\ \end{aligned}\tag{21}
$$

and we update the state and covariance estimate as below, getting the a posteriori estimates at stage k [8]:

$$
\hat { \boldsymbol { \beta } } _ { k | k } = \hat { \boldsymbol { \beta } } _ { k | k - 1 } + \boldsymbol { \mathbf { K } } _ { k } \left( \boldsymbol { \mathbf { y } } _ { k } - \boldsymbol { \mathbf { X } } _ { k } \hat { \boldsymbol { \beta } } _ { k | k - 1 } \right) ,\tag{22}
$$

$$
\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } = \left( \mathbf { I } - \pmb { K } _ { k } \pmb { X } _ { k } \right) \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } .\tag{23}
$$

Here, the Kalman gain $\kappa _ { k }$ balances the contribution of the measurement $X _ { k }$ to minimize the posterior covariance by adjusting the trade-off between model predictions and new observations. By using the Woodbury matrix identity [26] on Eq. (23), the a posteriori covariance is alternatively defined without utilizing the Kalman gain as:

$$
\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } = \left( \pmb { X } _ { k } ^ { \top } \pmb { \Sigma } _ { \pmb { e } _ { k } } ^ { - 1 } \pmb { X } _ { k } + \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \right) ^ { - 1 } .\tag{24}
$$

The a priori estimate at $k = 1$ and the respective covariance are given by [25, 8]:

$$
\hat { \boldsymbol { \beta } } _ { 1 | 0 } = \boldsymbol { \beta } _ { 0 } ,\tag{25}
$$

$$
\mathbf { \Sigma } _ { \pmb { \xi } _ { 1 | 0 } } = \mathbf { \Sigma } _ { 0 } .\tag{26}
$$

The Kalman filter provides an optimal estimation by assuming that the errors $w _ { k }$ and $e _ { k }$ have a normal distribution. Moreover, regardless of the normal distribution, if the noise covariances $\Sigma _ { w _ { k } }$ and $\Sigma _ { e _ { k } }$ are known, then the Kalman filter serves as the optimal linear estimator [8].

## A.3 Steady-State Kalman Filter

We review in this section asymptotic stability results pertaining to Kalman filters. We briefly introduce several definitions first.

**Definition 1.** A Kalman filter described in Eqs. (17)–(26) is time invariant if the system parameters are independent from time, i.e., the process noise covariance $\Sigma _ { w _ { k } }$ and the measurement noise covariance $\boldsymbol { \Sigma } _ { e _ { k } }$ are constant over time, the measurement matrix $X _ { k }$ and the state transition matrix $A _ { k }$ are constant or converge to constant matrices for all k.

**Definition 2** ([4]). A pair of matrices $( F , G )$ is stabilizable if there exists a matrix H such that:

$$
| \lambda _ { i } \left( \pmb { F } + \pmb { G } \pmb { H } \right) | < 1 ,\tag{27}
$$

for all $i ,$ i.e., the matrix $F + G H$ is stable.

**Definition 3** ([4]). A pair of matrices $( F , G )$ is detectable if the dual system pair $\left( \boldsymbol { F } ^ { \top } , \boldsymbol { G } \right)$ is stabilizable (see Def. 2).

Armed with these definitions, we state here a classic convergence theorem regarding the steady state of Kalman filters:

**Theorem 6** ([4]). If the Kalman filter described in $E q s . ~ ( 1 7 )  – ( 2 6 )$ is time invariant (see Def. 1), and asymptotically stable, $i.e.,   |\lambda_{i}^{\cdot}(\boldsymbol{A})| < 1$ , then the covariance and the Kalman gain converge to stationary matrices $\overline { { \mathbf { \Sigma } _ { \xi } } }$ and K respectively. If the Kalman filter is time invariant (see Def. 1) but not necessarily asymptotically stable, i.e., possibly $| \lambda _ { i } ( \boldsymbol { A } ) | \geq 1$ for some i, but the pair $\left( \boldsymbol { A } , \boldsymbol { X } ^ { \top } \right)$ is detectable (Def. 3), and the pair $( A , G )$ is stabilizable for any G with $\boldsymbol { G } \boldsymbol { G } ^ { \top } = \boldsymbol { \Sigma } _ { w }   ( \stackrel { \cdot } { D e f . } 2 ) ,$ , then the covariance and the Kalman gain still converge to stationary matrices $\overline { { \Sigma } } _ { \xi }$ and K respectively.

For both of the conditions, the Kalman filter gain and covariance matrices converge to stationary matrices as $k \to \infty \left[ 4 \right]$ . The steady-state covariance $\Sigma _ { \xi _ { k | k } }$ <sup>converges</sup> to a constant matrix $\overline { { \Sigma } } _ { \xi _ { 1 } }$ , that satisfies the discrete algebraic Riccati equation (DARE) [4]. The equation is derived by equating $( \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } = \mathbf { \Sigma } _ { \pmb { \xi } _ { k - 1 | k - 1 } } )$ via Eqs. (20) and (23):

$$
\mathbf { \overline { { \Sigma } } } _ { \mathbf { \xi } } = A \mathbf { \overline { { \Sigma } } } _ { \mathbf { \xi } } A ^ { \top } + \mathbf { \Sigma } _ { \mathbf { w } } - A \mathbf { \overline { { \Sigma } } } _ { \mathbf { \xi } } X ^ { \top } \left( X \mathbf { \overline { { \Sigma } } } _ { \mathbf { \xi } } X ^ { \top } + \mathbf { \Sigma } _ { \mathbf { e } } \right) ^ { - 1 } X \mathbf { \overline { { \Sigma } } } _ { \mathbf { \xi } } A ^ { \top } ,\tag{28}
$$

where A, X, and $\Sigma _ { e }$ are constant at steady state. Using the Woodbury-applied alternative of the posterior covariance in Eq. (24), the DARE can be re-written as:

$$
\mathbf { \overline { { \Sigma } } } _ { \pmb { \xi } } = \left[ \left( \pmb { A } \mathbf { \overline { { \Sigma } } } _ { \pmb { \xi } } \pmb { A } ^ { \top } + \mathbf { \Sigma } _ { \pmb { w } } \right) ^ { - 1 } + \pmb { X } ^ { \top } \mathbf { \Sigma } _ { \pmb { e } } ^ { - 1 } \pmb { X } \right] ^ { - 1 } .\tag{29}
$$

This equation provides the unique solution for the steady-state covariance [4, 53]. Additionally, the Kalman gain converges to:

$$
\overline { { \mathbf { \mathit { K } } } } = \overline { { \mathbf { \Sigma } } } _ { \mathbf { \xi } } \mathbf { \mathit { X } } ^ { \top } \left( \mathbf { \mathit { X } } \overline { { \mathbf { \Sigma } } } _ { \mathbf { \xi } } \mathbf { \mathit { X } } ^ { \top } + \mathbf { \Sigma } _ { \mathbf { \mathit { e } } } \right) ^ { - 1 } .\tag{30}
$$

## B Bayesian Linear Regression and Experimental Design

In this section, we review the fundamentals of Bayesian Linear Regression and Experimental Design. We also formalize the connection between the expected prediction error (EPE) in Eq. (33) and the D-optimality criterion in Eq. (39). This topic is classic (see, e.g., Boyd & Vandenberghe [9]).

## B.1 Bayesian Linear Regression

In Bayesian linear regression (see, e.g., Murphy [49] and Gallager [25]), a learner is given n samples $( x _ { i } , y _ { i } )$ , where $x _ { i }$ represents the feature vector and $y _ { i }$ is the corresponding label. There exists a model $\beta \in \mathbb { R } ^ { d }$ sampled from prior $\mathcal { N } \left( \pmb { \beta } _ { 0 } , \pmb { \Sigma } _ { 0 } \right)$ such that:

$$
\begin{array} { r } { \pmb { y } = \pmb { X } \pmb { \beta } + \pmb { \epsilon } , \quad \pmb { \epsilon } \sim \mathcal { N } \left( \pmb { 0 } , \sigma ^ { 2 } \pmb { I } \right) , } \end{array}\tag{31}
$$

where $\pmb { y } \; = \; \left[ y _ { i } \right] _ { i = 1 } ^ { n } \; \in \; \mathbb { R } ^ { n }$ is the label vector, $\boldsymbol { X } \; = \; \left[ \boldsymbol { x } _ { i } ^ { \top } \right] _ { i = 1 } ^ { n } \; \in \; \mathbb { R } ^ { n \times d }$ is the design matrix, and $\boldsymbol { \epsilon }   =   \left[ \boldsymbol { \epsilon } _ { i } \right] _ { i = 1 } ^ { n }   \in   \mathbb { R } ^ { n }$ is the noise vector. The maximum a posteriori (MAP) estimate $\hat { \boldsymbol { \beta } } ^ { \mathtt { M A P } } =$ arg $\begin{array} { r } { \operatorname* { m a x } _ { \pmb { \beta } \in \mathbb { R } ^ { d } } \mathbf { P } ( \pmb { \beta } \mid \pmb { X } , \pmb { y } ) } \end{array}$ is:

$$
\hat { \boldsymbol { \beta } } ^ { \mathtt { M A P } } = \pmb { \beta } _ { 0 } + \pmb { \Sigma } _ { 0 } \pmb { X } ^ { \top } ( \pmb { X } \pmb { \Sigma } _ { 0 } \pmb { X } ^ { \top } + \sigma ^ { 2 } \pmb { \mathbf { I } } ) ^ { - 1 } ( \pmb { y } - \pmb { X } \pmb { \beta } _ { 0 } ) .\tag{32}
$$

**Expected Prediction Error (EPE).** Consider the parameter estimate $\hat { \beta }$ generated via Bayesian linear regression (Eq. (32)). Consider also a prediction at a test point $\boldsymbol { x } \in \mathbb { R } ^ { d }$ . Then, the expected prediction error (EPE) at this unseen sample point $( \pmb { x } , y ) \in \mathbb { R } ^ { d } \times \mathbb { R }$ under estimate $\hat { \beta }$ is:

$$
\mathbb { E } \left[ \left( y - \pmb { x } ^ { \top } \hat { \pmb { \beta } } \right) ^ { 2 } \right] = \sigma ^ { 2 } + \pmb { x } ^ { \top } \pmb { \Sigma } _ { \pmb { \xi } } \pmb { x } ,\tag{33}
$$

where $\mathbf { \Sigma } _ { \pmb { \xi } } \in \mathbb { S } _ { + } ^ { d }$ is the covariance of the error $\pmb { \xi } = \hat { \pmb { \beta } } - \pmb { \beta } ,$ i.e.,

$$
\mathbf { \Sigma } _ { \pmb { \xi } } \equiv \operatorname { c o v } \left( \pmb { \xi } \right) = \left( \frac { 1 } { \sigma ^ { 2 } } \pmb { X } ^ { \top } \pmb { X } + \pmb { \Sigma } _ { 0 } ^ { - 1 } \right) ^ { - 1 } .\tag{34}
$$

The first term $\sigma ^ { 2 }$ of the EPE corresponds to irreducible observation noise, while the second term captures the contribution of estimation uncertainty and depends on both the test direction x and the geometry of $\mathbf { \Sigma } _ { \xi }$ . Hence, the eigenvalues of the error covariance $\mathbf { \Sigma } _ { \xi }$ capture the general variability of the EPE across all directions; we elaborate on this below.

**EPE and Eigenvalues of the Covariance.** Let the eigen-decomposition of the error covariance be

$$
\mathbf { \Sigma } _ { \mathbf { \xi } } = \mathbf { U } \mathbf { \Lambda } \mathbf { U } ^ { \top } , \qquad \mathbf { \Lambda } = \operatorname { d i a g } ( \lambda _ { 1 } , \ldots , \lambda _ { d } ) ,\tag{35}
$$

where $\{ \lambda _ { i } \} _ { i = 1 } ^ { d }$ are the eigenvalues of $\mathbf { \Sigma } _ { \xi }$ and $\boldsymbol { U } = [ \boldsymbol { u } _ { 1 } , \ldots , \boldsymbol { u } _ { d } ]$ contains the corresponding orthonormal eigenvectors.

The test point x can then be written as a linear combination of the eigenvectors, i.e.,

$$
\pmb { x } = \sum _ { i = 1 } ^ { d } c _ { i } \pmb { u } _ { i } ,\tag{36}
$$

with the coefficients $c _ { i } = \pmb { u } _ { i } ^ { \top }$ x. Substituting this representation into Eq. (33) yields

$$
\pmb { x } ^ { \top } \pmb { \Sigma } _ { \pmb { \xi } } \pmb { x } = \sum _ { i = 1 } ^ { d } \lambda _ { i } c _ { i } ^ { 2 } .\tag{37}
$$

Equation (37) shows that the EPE depends on how strongly the prediction direction x aligns with the eigenvectors of the error covariance and on the magnitude of the corresponding eigenvalues. Large eigenvalues correspond to directions of high predictive uncertainty, whereas small eigenvalues indicate well-estimated directions. As a result, the eigenvalues of the estimation error covariance capture the variability of the EPE across orthogonal prediction directions.

## B.2 Experimental Design

In experimental design [12, 9, 55], a learner determines which $n \in \mathbb { N }$ specific experiments to conduct in order to accurately estimate the linear model $\beta$ with prior $\mathcal { N } \left( \pmb { \beta } _ { 0 } , \pmb { \Sigma } _ { 0 } \right)$ . Formally, there exists a set of candidate feature vectors $\mathcal { X } = \{ \pmb { x } _ { i } \} _ { i = 1 } ^ { p } \subset \mathbb { R } ^ { d }$ corresponding to p possible experiment settings. The overall process consists of three steps, illustrated in Fig. 4. First, in the design selection step, the learner determines a vector $\pmb { n } = \left[ n _ { i } \right] _ { i = 1 } ^ { p } \in \mathbb { N } ^ { p }$ with $\pmb { n } ^ { \top } \pmb { 1 } \leq n$ , comprising the number of times each experiment is performed. The design matrix is thus:

$$
\begin{aligned} { \mathbf { X } ( \mathbf { n } ) = \left[ \begin{matrix} { \mathbf { \mathit { x } } _ { 1 } ^ { \top } } \\ { \vdots } \\ { \mathbf { \mathit { x } } _ { 1 } ^ { \top } } \\ { \vdots } \\ { \mathbf { \mathit { x } } _ { p } ^ { \top } } \\ { \vdots } \\ { \mathbf { \mathit { x } } _ { p } ^ { \top } } \\ \end{matrix} \right] \left. \begin{aligned} { } & { { } } \\ { } & { { } } \\ { } & { { } } \\ \end{aligned} \right\} \mathbf { \mathit { n } } _ { 1 } } \\ { \left. \begin{aligned} { } & { { } } \\ { } & { { } } \\ { } & { { } } \\ \end{aligned} \right\} \mathbf { \mathit { n } } _ { p } } \\ \end{aligned} \in \mathbb { R } ^ { n \times d } .\tag{38}
$$

In the label collection step, the learner collects the label vector $\pmb { y } = \left[ y _ { i } \right] _ { i = 1 } ^ { n } \in \mathbb { R } ^ { n }$ corresponding to this design matrix, governed by Eq. (31). Finally, in the model estimation step, the learner estimates the model using Bayesian linear regression on the collected labels, i.e., via Eq. (32).

In D-optimal design [55], the selection $\pmb { n }   \in   \mathbb { N } ^ { p }$ is determined by minimizing the log det of the posterior covariance, i.e.,

$$
\operatorname { l o g } \operatorname* { d e t } \left[ \mathbf { \Sigma } _ { \pmb { \xi } } ( \pmb { n } ) \right] = - \operatorname { l o g } \operatorname* { d e t } \left( \frac { 1 } { \sigma ^ { 2 } } \pmb { B } ( \pmb { n } ) + \pmb { \Sigma } _ { 0 } ^ { - 1 } \right) ,\tag{39}
$$

where $\begin{array} { r } { \pmb { B } ( \pmb { n } ) \equiv \sum _ { i = 1 } ^ { p } n _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } \in \mathbb { R } ^ { d \times d } } \end{array}$ . Minimizing this criterion is equivalent to minimizing the entropy of the posterior, as well as the EPE in Eq. (33) in all directions. For large n, a standard approach for computing the optimal design is by solving the following convex relaxation [9]:

$$
\operatorname { \mathsf { M a x } . : } G ( \boldsymbol { \pi } ; \sigma ^ { 2 } , \mathbf { \Sigma } _ { 0 } ) \equiv \log \operatorname* { d e t } \left[ \frac { n } { \sigma ^ { 2 } } \pmb { B } ( \boldsymbol { \pi } ) + \mathbf { \Sigma } _ { 0 } ^ { - 1 } \right]\tag{40a}
$$

$$
\operatorname { s . t . : } \; \mathbf { \pi } ^ { \top } \mathbf { 1 } \leq 1 , \mathbf { \pi } \geq \mathbf { 0 } ,\tag{40b}
$$

where $\boldsymbol { \pi } \: = \: [ \pi _ { i } ] _ { i = 1 } ^ { p } \: \in \: [ 0 , 1 ] ^ { p }$ is a fractional policy and $\begin{array} { r } { \pmb { B } ( \pmb { \pi } )   \equiv   \sum _ { i = 1 } ^ { p } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top }   \in   \mathbb { R } ^ { d \times d } } \end{array}$ . The fractional solution can subsequently be rounded (see below), producing an approximate integral solution s.t. ${ \pmb n } \approx n { \pmb \pi } .$ As the objective $G$ is concave in π, Prob. (40) is a convex optimization problem that can be solved using standard techniques.

![](images/page_18_image_0.jpg)

Figure 4: The classic experimental design setting. A learner having access to a prior distribution $\tilde { \mathcal { N } ( \pmb { \beta } _ { 0 } , \pmb { \Sigma } _ { 0 } ) }$ wishes to determine which experiments to conduct to estimate the (hidden) model $\beta .$ The entire process comprises three steps. In the design selection step, the learner selects n experiments to conduct, resulting in the design matrix $\boldsymbol{X}(\boldsymbol{n}) \in \mathbb{R}^{n \times d}$ . In the label collection step, the corresponding experiments are conducted and labels $\pmb { y } \in \mathbb { R } ^ { n }$ are revealed. In the model estimation step, the model is estimated via maximum a posteriori estimation. Only the covariance of the model prior is used in design selection, while the full prior is used in model estimation. In D-optimal design, the design selection is determined by selecting samples that minimize the entropy of the posterior.

**Rounding Schemes.** Classic experimental design (e.g., Boyd & Vandenberghe [9]) assumes rounding $\pi ^ { * }$ to integer n is deterministic. For large budget n, the relaxation is tight: $n _ { i } = \lfloor n \pi _ { i } ^ { * } \rfloor$ satisfies the budget up to a unit deviation per coordinate, and the information matrix $\textstyle \sum _ { i } n _ { i } { \pmb x } _ { i } { \pmb x } _ { i } ^ { \top }$ is within $O ( 1 / n )$ of the relaxed optimum. For moderate-to-large n, simple rounding is standard and sufficient. There are also more elaborate rounding schemes that preserve feasibility and objective quality. Singh and Xie [63] round via positively correlated distributions for D-design, and Nikolov et al. [50] use proportional volume sampling for A-design. Lau and Zhou [41] unify and improve both for D/A/E-design, including under additional knapsack constraints, and Lau et al. [40] provide deterministic rounding for D/A/E-design that satisfies cardinality constraints with provable approximation guarantees. Even randomized rounding procedures above produce an allocation with high-probability quality guarantees via martingale concentration bounds.

**D-Optimality Criterion vs. EPE.** Rather than optimizing the EPE for a single test direction, the D-optimality criterion aims to control prediction uncertainty uniformly across all directions. This is achieved by considering the determinant of the information matrix $\mathbf { \Sigma } _ { \xi } ^ { - 1 }$ . Since det $( \mathbf { \Sigma } _ { \pmb { \xi } } ^ { - 1 } ) =$ $\textstyle \prod _ { i = 1 } ^ { d } \lambda _ { i } ^ { - 1 }$ , where $\lambda _ { i }$ are the eigenvalues of the error covariance in Eq. (35), it follows that

$$
\operatorname { l o g } \operatorname* { d e t } ( \mathbf { \Sigma } _ { \mathbf { \xi } } ^ { - 1 } ) = - \sum _ { i = 1 } ^ { d } \operatorname { l o g } \lambda _ { i } .\tag{41}
$$

Maximizing Eq. (41) thus penalizes large eigenvalues of the error covariance and promotes a balanced reduction of uncertainty across all eigen-directions. In this sense, the D-optimality criterion summarizes the variability of the expected prediction error over the entire input space, rather than along a single direction. By jointly controlling these eigenvalues through the log-determinant objective, D-optimality thus provides a principled scalar surrogate for minimizing predictive uncertainty when the test distribution is unknown or varies over time.

## C Proof of Theorem 1

For $k \geq 1$ , consider the following transformed model vector:

$$
\tilde { \beta } _ { k } \equiv \beta _ { k } - \beta _ { * } .\tag{42}
$$

Eq. (3) implies that:

$$
\begin{array} { r } { \tilde { \pmb { \beta } } _ { k + 1 } = \rho \tilde { \pmb { \beta } } _ { k } + \pmb { w } _ { k } , \quad \pmb { w } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma _ { \pmb { w } } ^ { 2 } \mathbf { I } ) . } \end{array}\tag{43}
$$

Consider also the following “differential” labels, defined as:

$$
\tilde { \boldsymbol { y } } _ { k } \equiv \boldsymbol { y } _ { k } - \boldsymbol { X } _ { k } \boldsymbol { \beta } _ { * } \stackrel { \mathrm { E q . ~ ( 6 0 ) } } { = } \boldsymbol { X } _ { k } \boldsymbol { \beta } _ { k } - \boldsymbol { X } _ { k } \boldsymbol { \beta } _ { * } + \boldsymbol { \epsilon } _ { k } \stackrel { \mathrm { E q . ( 4 2 ) } } { = } \boldsymbol { X } _ { k } \tilde { \boldsymbol { \beta } } _ { k } + \boldsymbol { \epsilon } _ { k } ,\tag{44}
$$

where $\pmb { y } _ { k }$ is the original vector of collected labels. Eqs. (43)–(44) thus define identical dynamics and observations, respectively, as Eqs. (59)–(60), with $\mathbf { \boldsymbol { A } } = \rho \mathbf { I }$ . Hence, the transformed model $\tilde { \beta } _ { k }$ <sup>can</sup> be estimated using the standard Kalman filter equations. Specifically, the a priori stage estimate of $\tilde { \beta } _ { k }$ is:

$$
\hat { \tilde { \boldsymbol { \beta } } } _ { k | k - 1 } = \rho \hat { \tilde { \boldsymbol { \beta } } } _ { k - 1 | k - 1 } ,\tag{45}
$$

and the a posteriori estimate is:

$$
\hat { \tilde { \boldsymbol { \beta } } } _ { k | k } = \hat { \tilde { \boldsymbol { \beta } } } _ { k | k - 1 } + \boldsymbol { \mathbf { K } } _ { k } \left( \tilde { \boldsymbol { \mathbf { y } } } _ { k } - \boldsymbol { \mathbf { X } } _ { k } \hat { \tilde { \boldsymbol { \beta } } } _ { k | k - 1 } \right) ,\tag{46}
$$

where the error covariance estimates and the Kalman gain are the same as in Eqs. (61b), (62b), and (63). Using Eq. (42), we re-write the a priori phase as:

$$
\begin{aligned}\hat{\boldsymbol{\beta}}_{k | k-1}-\boldsymbol{\beta}_{*} &=\rho\left(\hat{\boldsymbol{\beta}}_{k-1 | k-1}-\boldsymbol{\beta}_{*}\right) \\&=\rho \hat{\boldsymbol{\beta}}_{k-1 | k-1}-\rho \boldsymbol{\beta}_{*} .\end{aligned}\tag{47}
$$

Thus, we have

$$
\hat { \boldsymbol { \beta } } _ { k | k - 1 } = \rho \hat { \boldsymbol { \beta } } _ { k - 1 | k - 1 } + \left( 1 - \rho \right) \boldsymbol { \beta } _ { * } .\tag{48}
$$

Furthermore, we can re-write the a posteriori phase as:

$$
\begin{aligned}\hat{\boldsymbol{\beta}}_{k | k}-\boldsymbol{\beta}_{*} &=\hat{\boldsymbol{\beta}}_{k | k-1}-\boldsymbol{\beta}_{*}+\boldsymbol{K}_{k}\left(\boldsymbol{y}_{k}-\boldsymbol{X}_{k} \boldsymbol{\beta}_{*}-\boldsymbol{X}_{k}\left(\hat{\boldsymbol{\beta}}_{k | k-1}-\boldsymbol{\beta}_{*}\right)\right) \\&=\hat{\boldsymbol{\beta}}_{k | k-1}-\boldsymbol{\beta}_{*}+\boldsymbol{K}_{k}\left(\boldsymbol{y}_{k}-\boldsymbol{X}_{k} \boldsymbol{\beta}_{*}-\boldsymbol{X}_{k} \hat{\boldsymbol{\beta}}_{k | k-1}+\boldsymbol{X}_{k} \boldsymbol{\beta}_{*}\right) \\&=\hat{\boldsymbol{\beta}}_{k | k-1}-\boldsymbol{\beta}_{*}+\boldsymbol{K}_{k}\left(\boldsymbol{y}_{k}-\boldsymbol{X}_{k} \hat{\boldsymbol{\beta}}_{k | k-1}\right) .\end{aligned}\tag{49}
$$

Therefore, we get

$$
\hat { \boldsymbol { \beta } } _ { k | k } = \hat { \boldsymbol { \beta } } _ { k | k - 1 } + \boldsymbol { \mathbf { \mathit { K } } } _ { k } \left( \boldsymbol { \mathbf { \mathit { y } } } _ { k } - \boldsymbol { \mathbf { \mathit { X } } } _ { k } \hat { \boldsymbol { \beta } } _ { k | k - 1 } \right) .\tag{50}
$$

Thus, the parameter $\beta _ { k }$ in the system defined in Eq. (3) can be estimated using the regular Kalman filter equations in Eqs. (5)–(6). □

## D Proof of Theorem 2

From Eq. (3), we can recursively write the model vector as:

$$
\begin{align*}\boldsymbol{\beta}_{k} &= \boldsymbol{\rho}^{k - 1} \boldsymbol{\beta}_{1} + \left( 1 - \boldsymbol{\rho}^{k - 1} \right) \boldsymbol{\beta}_{*} + \sum_{j = 1}^{k - 1} \boldsymbol{\rho}^{k - 1 - j} \boldsymbol{w}_{j} \\&= \boldsymbol{\beta}_{*} + \boldsymbol{\rho}^{k - 1} \left( \boldsymbol{\beta}_{1} - \boldsymbol{\beta}_{*} \right) + \sum_{j = 1}^{k - 1} \boldsymbol{\rho}^{k - 1 - j} \boldsymbol{w}_{j}.\end{align*}\tag{51}
$$

Using the label collection in Eq. (4), the standard linear regression estimate is:

$$
\begin{aligned} { \hat { { \beta } } _ { k } ^ { \mathtt { L R } } } & { { } = \left( \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { X } _ { k } \right) ^ { - 1 } \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { y } _ { k } } \\ { } & { { } = \left( \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { X } _ { k } \right) ^ { - 1 } \boldsymbol { X } _ { k } ^ { \top } \left( \boldsymbol { X } _ { k } { \beta } _ { k } + \boldsymbol { \epsilon } _ { k } \right) } \\ { } & { { } = { \beta } _ { k } + \left( \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { X } _ { k } \right) ^ { - 1 } \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { \epsilon } _ { k } } \\ { } & { { } = { \beta } _ { * } + \rho ^ { k - 1 } \left( { \beta } _ { 1 } - { \beta } _ { * } \right) + \sum _ { j = 1 } ^ { k - 1 } \rho ^ { k - 1 - j } \boldsymbol { w } _ { j } + \left( \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { X } _ { k } \right) ^ { - 1 } \boldsymbol { X } _ { k } ^ { \top } \boldsymbol { \epsilon } _ { k } } \\ \end{aligned}\tag{52}
$$

Taking the sample mean of the estimator, we have:

$$
\begin{aligned}\frac{1}{k} \sum_{k' = 1}^{k} \hat{\boldsymbol{\beta}}_{k'}^{\mathrm{LR}} &= \boldsymbol{\beta}_{*} + \left( \boldsymbol{\beta}_{1} - \boldsymbol{\beta}_{*} \right) \frac{1}{k} \sum_{k' = 1}^{k} \rho^{k' - 1} + \frac{1}{k} \sum_{k' = 1}^{k} \sum_{j = 1}^{k' - 1} \rho^{k' - 1 - j} \boldsymbol{w}_{j'} \\&\quad + \frac{1}{k} \sum_{k' = 1}^{k} \left( \boldsymbol{X}_{k'}^{\top} \boldsymbol{X}_{k'} \right)^{-1} \boldsymbol{X}_{k'}^{\top} \boldsymbol{\epsilon}_{k'}\end{aligned}\tag{53}
$$

Consider the first summation term as

$$
\frac { 1 } { k } \sum _ { k ^ { \prime } = 1 } ^ { k } \rho ^ { k ^ { \prime } - 1 } = \frac { 1 - \rho ^ { k } } { k ( 1 - \rho ) } .\tag{54}
$$

Thus the (deterministic) term

$$
\left( \boldsymbol { \beta } _ { 1 } - \boldsymbol { \beta } _ { * } \right) \frac { 1 } { k } \sum _ { k ^ { \prime } = 1 } ^ { k } \boldsymbol { \rho } ^ { k ^ { \prime } - 1 } = \left( \boldsymbol { \beta } _ { 1 } - \boldsymbol { \beta } _ { * } \right) \frac { 1 - \boldsymbol { \rho } ^ { k } } { k ( 1 - \boldsymbol { \rho } ) }\tag{55}
$$

converges to 0 as $k \to \infty$ . Next, consider the drift noise term:

$$
\frac { 1 } { k } \sum _ { k ^ { \prime } = 1 } ^ { k } \sum _ { j = 1 } ^ { k ^ { \prime } - 1 } \rho ^ { k ^ { \prime } - 1 - j } \underset {} { \mathbf { w } _ { j } = \frac { 1 } { k } } { \sum _ { j = 1 } ^ { k - 1 } \mathbf { w } _ { j } } \sum _ { k ^ { \prime } = j + 1 } ^ { k } \rho ^ { k ^ { \prime } - 1 - j }\tag{56}
$$

$$
= \frac { 1 } { k } { \sum _ { j = 1 } ^ { k - 1 } { { { \pmb w } _ { j } } \frac { { 1 - { \rho ^ { k - j } } } } { { 1 - \rho } } } } .\tag{57}
$$

Quantities $\begin{array} { r } { \pmb { w } _ { j } \frac { 1 - \rho ^ { k - j } } { 1 - \rho } } \end{array}$ are zero-mean random variables with bounded variance, as $\textstyle { \frac { 1 - \rho ^ { k - j } } { 1 - \rho } } <   { \frac { 1 } { 1 - \rho } }$ Hence, the drift noise term in Eq. (56) is the sum of independent, zero-mean, non-identically distributed random variables with bounded variance. It thus satisfies the Kolmogorov criterion for the strong law of large numbers (see Feller [22], p. 269) and thus converges $\mathbf { W } . \mathbf { p }$ . 1 to zero. Convergence in expectation is trivial (as variables $w _ { j }$ are zero-mean).

Lastly, our assumptions on the boundedness of eigenvalues of $( \pmb { X } _ { k ^ { \prime } } ^ { \top } \pmb { X } _ { k ^ { \prime } } ) ^ { - 1 }$ imply that random variables $( \boldsymbol { X } _ { k ^ { \prime } } ^ { \top } \boldsymbol { X } _ { k ^ { \prime } } ) ^ { - 1 } \boldsymbol { X } _ { k ^ { \prime } } ^ { \top } \boldsymbol { \epsilon } _ { k ^ { \prime } }$ are also independent, zero-mean, and have bounded variance, so the term

$$
\frac{1}{k} \sum_{k' = 1}^{k} \left( \boldsymbol{X}_{k'}^{\top} \boldsymbol{X}_{k'} \right)^{-1} \boldsymbol{X}_{k'}^{\top} \boldsymbol{\epsilon}_{k'}\tag{58}
$$

converges as $k \to \infty$ to 0, both w.p. 1 and in expectation, for the same reasons as above.

## E Optimal Myopic/One-Step Lookahead Policies under General Linear Dynamics

In this appendix, we provide an optimal myopic/one-step lookahead policy for general linear dynamics. These dynamics, as described by Eq. (59), generalize the dynamics in Eq. (3), assuming a general linear evolution of drift through matrix A. We show that we can design an optimal myopic/one-step lookahead policy for such general dynamics; the optimal myopic policy when the model evolves via Eq. (3) follows as a consequence (see App. E.1.2).

We note that, if matrix A is unknown, it can be estimated via traditional dynamical system identification techniques (see, e.g., [46]).

## E.1 System Model

We consider a dynamic setting in which time progresses in stages $k = 1 , 2 , \ldots ,$ and the model vector $\beta$ is subject to drift across stages, as illustrated in Fig. 1. Let $\{ \beta _ { k } \} _ { k = 1 } ^ { \infty } \subseteq \mathbb { R } ^ { d }$ denote the models at different stages. The first model $\beta _ { 1 }$ is sampled from a normal prior with mean $\beta _ { 0 } \in \mathbb { R } ^ { d }$ and covariance $\tilde { \pmb { \Sigma } _ { 0 } \in \mathbb { R } ^ { d \times d } } , \mathrm { i . e . } , \pmb { \beta } _ { 1 } \sim \mathcal { N } \left( \mathbf { \dot { \beta } } _ { 0 } , \pmb { \Sigma } _ { 0 } \right)$ , while, for $k \geq 1 , \beta _ { k + 1 }$ evolves from $\beta _ { k }$ as follows:

$$
\begin{array} { r } { \pmb { \beta } _ { k + 1 } = \pmb { A } \pmb { \beta } _ { k } + \pmb { w } _ { k } , \quad \pmb { w } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma _ { \pmb { w } } ^ { 2 } \mathbf { I } ) , } \end{array}\tag{59}
$$

where A is a known time-invariant state transition matrix, and $\pmb { w } _ { k } \in \mathbb { R } ^ { d }$ is the drift noise that is i.i.d. across stages. At each stage, the learner interacts with the environment via the three steps of the standard experimental design setting as presented in App. B.2. However, the process is repeated at each stage k, and both the design selection and model estimation steps are modified; we describe each of these steps in detail below.

**Design Selection and Label Collection.** Given a candidate set of feature vectors $\mathcal { X } _ { k } \subset \mathbb { R } ^ { d }$ with $| \mathcal { X } _ { k } | = p _ { k } \in \mathbb { N } ,$ a learner selects which experiments to conduct at each stage k by creating a vector $\boldsymbol { n } _ { k }   =   [ n _ { i k } ] _ { i = 1 } ^ { p _ { k } }   \in   \mathbb { N } ^ { p _ { k } }$ with $\pmb { n } _ { k } ^ { \top } \mathbf { 1 }   =   n _ { k }$ at each respective stage. Under selection vector $n _ { k } ,$ the experiments to be conducted correspond to the design matrix $\tilde { \boldsymbol { X } } _ { k } \equiv \boldsymbol { X } ( \boldsymbol { n } _ { k } )$ , where $X ( \cdot )$ is as in Eq. (38).

After determining the design matrix, the learner collects labels, obtaining:

$$
\begin{array} { r } { \boldsymbol { y } _ { k } = \boldsymbol { X } _ { k } \boldsymbol { \beta } _ { k } + \boldsymbol { \epsilon } _ { k } , \quad \boldsymbol { \epsilon } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma ^ { 2 } \mathbf { I } ) , } \end{array}\tag{60}
$$

where $\boldsymbol { y } _ { k } = [ y _ { i k } ] _ { i = 1 } ^ { n _ { k } } \in \mathbb { R } ^ { n _ { k } } , \boldsymbol { X } _ { k } \in \mathbb { R } ^ { n _ { k } \times d }$ are the vector of collected labels and the corresponding design matrix, respectively, and $\boldsymbol { \epsilon } _ { k } \in \mathbb { R } ^ { n _ { k } }$ is the (i.i.d.) measurement noise. Note that the initial state $\beta _ { 1 }$ , the random drift vectors at each stage $w _ { k }$ , and $\epsilon _ { k }$ are all assumed to be mutually independent.

**Model Estimation.** Finally, the learner estimates the model $\beta _ { k }$ at stage k given the entire sequence of samples $\{ ( \boldsymbol { X } _ { k ^ { \prime } } , \boldsymbol { y } _ { k ^ { \prime } } ) \} _ { k ^ { \prime } = 1 } ^ { k }$ up to stage k. Thus, departing from the standard experimental design setting, for each $k \geq 1$ , the $\bar { M } A P$ estimate of $\beta _ { k }$ now corresponds to a Kalman filter estimation (see App. A for a review of Kalman filters). In particular, the model estimate at stage k can be adapted from the estimate at stage $k - 1$ , through a series of recursive equations. We use the common Kalman filter notation $( \cdot ) _ { k | k ^ { \prime } }$ to denote a quantity estimated at stage k, having access to samples up to stage $k ^ { \prime } \leq k$ . Then, at stage k, before seeing the samples $( \boldsymbol { X } _ { k } , \boldsymbol { y } _ { k } )$ , the a priori model estimate and its covariance of the model $\beta _ { k }$ at stage k are [25, 8]:

$$
\hat { \pmb { \beta } } _ { k | k - 1 } = \pmb { A } \hat { \pmb { \beta } } _ { k - 1 | k - 1 } ,\tag{61a}
$$

$$
\mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } = \mathbf { A } \mathbf { \Sigma } _ { \mathbf { \xi } _ { k - 1 | k - 1 } } \mathbf { A } ^ { \top } + \sigma _ { w } ^ { 2 } \mathbf { I } .\tag{61b}
$$

After the learner obtains the samples (i.e., the evidence) at stage k, the a posteriori estimate at stage k and its covariance are given by [8]:

$$
\hat { \boldsymbol { \beta } } _ { k | k } = \hat { \boldsymbol { \beta } } _ { k | k - 1 } + \boldsymbol { \mathbf { K } } _ { k } \left( \boldsymbol { \mathbf { y } } _ { k } - \boldsymbol { \mathbf { X } } _ { k } \hat { \boldsymbol { \beta } } _ { k | k - 1 } \right) ,\tag{62a}
$$

$$
\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } = \left( \mathbf { I } - \pmb { K } _ { k } \pmb { X } _ { k } \right) \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ,\tag{62b}
$$

where $\boldsymbol { K } _ { k } \in \mathbb { R } ^ { d \times n _ { k } }$ is the Kalman gain [8]:

$$
\begin{aligned} { \mathbf { \boldsymbol { K } } _ { k } = \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } \mathbf { \boldsymbol { X } } _ { k } ^ { \top } \left( \mathbf { \boldsymbol { X } } _ { k } \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } \mathbf { \boldsymbol { X } } _ { k } ^ { \top } + \sigma ^ { 2 } \mathbf { I } \right) ^ { - 1 } , } \\ \end{aligned}\tag{63}
$$

and initial estimates $( \cdot ) _ { 1 | 0 }$ are given by the prior.

Eqs. (61a)–(63) establish a recursion through which the learner can compute the model posterior mean (Eq. (62a)) and covariance (Eq. (62b)) at the conclusion of each stage; the former $( \hat { \beta } _ { k | k } )$ is also the MAP estimate at stage k. Interestingly, no data retention is required in this setting: the full information obtained from past observations is encapsulated in the model posterior, which becomes a prior for the next stage.

## E.1.1 Optimal Stage-wise Experimental Design

Having described our system model, we turn our attention to the question of how the learner is to perform the experimental design selection (i.e., how should $n _ { k }$ be picked at every stage). We first focus on a greedy/myopic setting: in this setting, the learner optimizes the design selection at stage k in a stage-wise fashion (i.e., one stage at a time), having access to the history of past dynamics through the model posterior at stage $k - 1$

Our first (straightforward) result is that a D-optimal fractional stage-wise design policy can again be obtained by solving an appropriate convex optimization problem.

**Theorem 7.** The greedy D-optimal fractional policy at stage k can be computed as a solution to the following relaxed optimization problem:

$$
\mathit { M a x i m i z e } \colon \quad G \left( \pmb { \pi } _ { k } ; \sigma ^ { 2 } , \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } \right) \equiv \log \operatorname* { d e t } \left[ \frac { n _ { k } } { \sigma ^ { 2 } } \pmb { B } ( \pmb { \pi } _ { k } ) + \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \right] ,\tag{64a}
$$

$$
{ ~ s . t . : ~ } \quad \mathbf { \pi } _ { k } ^ { \top } \mathbf { 1 } \leq 1 , \mathbf { \pi } _ { k } \geq \mathbf { 0 } ,\tag{64b}
$$

where $\pmb { \pi } _ { k } \in [ 0 , 1 ] ^ { p _ { k } }$ is the fractional policy at stage $\begin{array} { r } { k \in \mathbb { N } ,   \pmb { B } ( \pmb { \pi } ) = \sum _ { i = 1 } ^ { p _ { k } } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ , and $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \in$ $\mathbb { R } ^ { d \times d }$ is the inverse of the a priori covariance given by Eq. (61b).

Proof. Using the Woodbury matrix identity [26], the a posteriori covariance in Eq. (62b) can be re-written as:

$$
\mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k } } = \left( \frac { 1 } { \sigma ^ { 2 } } \mathbf { X } _ { k } ^ { \top } \mathbf { X } _ { k } + \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } ^ { - 1 } \right) ^ { - 1 } ,\tag{65}
$$

where $\boldsymbol{X}_{k} \equiv \boldsymbol{X}(\boldsymbol{n}_{k})$ is the design matrix at stage k and $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 }$ is the inverse of the a priori covariance. Thus, given all decisions made by the learner so far, the optimal stage-wise design decision $n _ { k }$ can be found by maximizing the D-optimality criterion, given by:

$$
\operatorname { l o g } \operatorname* { d e t } \left[ \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k } } ^ { - 1 } ( \mathbf { n } _ { k } ) \right] = \operatorname { l o g } \operatorname* { d e t } \left[ \frac { 1 } { \sigma ^ { 2 } } \mathbf { X } ( \mathbf { n } _ { k } ) ^ { \top } \mathbf { X } ( \mathbf { n } _ { k } ) + \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } ^ { - 1 } \right] .\tag{66}
$$

The theorem thus follows by considering the relaxed version of this objective.

Note that, given past decisions prior to stage $k , \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 }$ can be computed recursively, and is thus part of the input to Prob. (64), while the design is fully determined by $\mathbf { n } _ { k } \approx n _ { k } \mathbf { \pi } _ { k }$ . Finally, Prob. (64) has the same form as the classic D-optimal experimental design (cf. Prob. (40)), and can again be solved via standard convex optimization techniques [9].

## E.1.2 Proof of Theorem 3

We conclude this section by determining the optimal myopic/one-step lookahead policies under the model drift described in Eq. (3). Observe that the a posteriori covariance (Eq. (62b)) of the model estimation under the general linear dynamics is exactly the same as the one (Eq. (5)) under the model drift in Eq. (3), from Thm. 1. Thus, the optimal stage-wise design for the dynamics in Eq. (3) can be found similarly by maximizing the D-optimality criterion, given by (66).

An immediate corollary is that Thm. 7 readily extends to this scenario: we can compute the optimal stage-wise policy by solving an instance of Prob. (64). Note that determining the optimal selection policy does not require knowledge of $\beta _ { * } ;$ Prob. (64) receives candidate samples $x ^ { 2 }$ and covariance $\mathbf { \Sigma } _ { \xi _ { k | k - 1 } } ^ { - 1 }$ as input; the latter (by Eqs. (63), (5) and (6)) does not depend on $\beta _ { * }$

## E.1.3 Persistent Excitation

Provided that the set of candidate experiments $\mathcal { X } _ { k } \subset \mathbb { R } ^ { d }$ contains $d$ vectors in general position, persistent excitation can be guaranteed by mixing in a small amount of exploration in the policy. This can be done by policies of the form:

$$
\pmb { \pi } ^ { \varepsilon } = ( 1 - \varepsilon ) \pmb { \pi } + \varepsilon \pmb { \mu }\tag{67}
$$

with an exploration distribution µ satisfying $B ( \pmb { \mu } ) \succ \pmb { 0 }$ . An alternative is to add the convex constraint $B ( \boldsymbol { \pi } ) \succeq \bar { \delta } \mathbf { I }$ to Probs. (9) and (13). As $B ( \pi )$ is affine in $\pi ,$ in both approaches, the convexity of the corresponding optimization problems (Prob. (9) in the stage-wise case, and Prob. (13) in the steady-state case) is preserved.

Note that this is robust to rounding since $B ( \cdot )$ is affine and, hence, Lipschitz. In particular, for $R \geq \operatorname { m a x } _ { \pmb { x } \in \pmb { \mathcal { X } } _ { k } } \| \underset {} { \underset {} { \pmb { x } } { \rVert _ { 2 } } } { \: \: }$ , a rounded design πb with $\| \widehat { \pmb { \pi } } - \pmb { \pi } ^ { \varepsilon } \| _ { 1 } \leq \eta _ { \pi }$ satisfies $\mathbf { \hat { \boldsymbol { B } } } ( \widehat { \boldsymbol { \pi } } ) \succeq ( \delta - R ^ { 2 } \eta _ { \boldsymbol { \pi } } ) \mathbf { I } \succ \mathbf { 0 }$ whenever $\delta > R ^ { 2 } \eta _ { \pi }$ . Hence, adding an exploration term implies that rank $\dot { ( \boldsymbol { X } _ { k } ) } = \boldsymbol { d }$ even under rounding, when the rounding error $\eta _ { \pi }$ is small enough.

## F Proof of Theorem 4

The Markovian experimental design system denoted in Eq. (3) reaches a steady state as the system parameters satisfy the asymptotic conditions that are required to observe convergence in the system. Following Def. 1, the system parameters are defined as $\mathbf { \Sigma } _ { \boldsymbol { w } _ { k } } = \sigma _ { \boldsymbol { w } } ^ { 2 } \mathbf { I } , \mathbf { \Sigma } _ { \boldsymbol { \epsilon } _ { k } } = \tilde { \sigma ^ { 2 } } \mathbf { I }$ , where the state transition matrix is defined as $\mathbf { \nabla } A = \rho \mathbf { I }$ . Additionally, assuming a stationary data collection policy in steady state, $X ( n )$ does not change over the stages. Therefore, the setting is time invariant. Following Thm. 6, the setting is asymptotically stable as $| \lambda _ { i } ( \boldsymbol { A } ) | < 1$ . Then, these settings yield a stationary covariance $\overline { { \mathbf { \Sigma } } } _ { \xi }$ and Kalman gain $\overline { { \kappa } }$

Generalizing beyond the scope of Eq. (3), although the main setting in Eq. (59) is not necessarily asymptotically stable, i.e., $| \lambda _ { i } ( \pmb { A } ) | < \bar { 1 }$ need not hold for all i, we still observe stability in covariance and Kalman gain as the detectability and stabilizability of $\left( \pmb { A } , \pmb { X } ( \pmb { n } ) ^ { \top } \right)$ and $( A , G )$ , for any $G$ with $G G ^ { \top } = \mathbf { \Sigma } _ { w _ { k } }$ , are satisfied, respectively. Following Def. 3, the detectability of $\left( \pmb { A } , \pmb { X } ( \pmb { n } ) ^ { \top } \right)$ follows from the stabilizability of $\left( \boldsymbol { A } ^ { \top } , \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \right)$ by duality. Having assumed $\boldsymbol { X } ( \boldsymbol { n } ) \in \mathbb { R } ^ { n \times d }$ to be rank $d ,$ $\left( \boldsymbol{A}^{\top}, \boldsymbol{X}(\boldsymbol{n})^{\top} \right)$ is stabilizable if the matrix H in Eq. (27) is denoted as:

$$
\pmb { H } = - \left( \pmb { X } ( \pmb { n } ) ^ { \top } \right) ^ { \dagger } \pmb { A } ^ { \top } ,\tag{68}
$$

where $\left( \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \right) ^ { \dagger }$ is the Moore-Penrose pseudo-inverse of $X ( n ) ^ { \top }$ . Substituting H, the equation becomes:

$$
\boldsymbol { A } ^ { \top } + \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \boldsymbol { H } = \boldsymbol { A } ^ { \top } - \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \left( \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \right) ^ { \dagger } \boldsymbol { A } ^ { \top } .\tag{69}
$$

Since $X ( n )$ has rank d, the $d \times n$ matrix $X ( n ) ^ { \top }$ has full row rank, so the projection term satisfies $\boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \left( \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \right) ^ { \dagger } = \mathbf { I }$ . Hence $\begin{aligned}\boldsymbol{A}^{\top} + \boldsymbol{X}(\boldsymbol{n})^{\top} \boldsymbol{H} = \boldsymbol{A}^{\top} - \boldsymbol{A}^{\top} = \mathbf{0}\end{aligned}$ , all of whose eigenvalues lie (trivially) strictly within the unit disk. Thus, Eq. (27) is always satisfied, i.e., $\left( \boldsymbol{A}^{\top}, \boldsymbol{X}(\boldsymbol{n})^{\top} \right)$ is stabilizable, which by duality proves that $\left( \boldsymbol { A } , \boldsymbol { X } ( \boldsymbol { n } ) ^ { \top } \right)$ is detectable. Moreover, following Def. 2, the stabilizability of $( A , G )$ begins by constructing the matrix $G$ as:

$$
\mathbf { \boldsymbol { G } } = \sigma _ { \boldsymbol { w } } \mathbf { I } ,\tag{70}
$$

since $\mathbf { G } \mathbf { G } ^ { \top } = \sigma _ { w } ^ { 2 } \mathbf { I } = \mathbf { \Sigma } _ { w _ { k } } . \mathrm { A s } \; \mathbf { G } = \sigma _ { w } \mathbf { I }$ is full rank where $\sigma _ { w } > 0 , ( A , G )$ is stabilizable if the matrix H in Eq. (27) is denoted as:

$$
\boldsymbol { H } = - \frac { 1 } { \sigma _ { w } } \boldsymbol { A } .\tag{71}
$$

Substituting H, the equation becomes:

$$
\boldsymbol { A } + \boldsymbol { G } \boldsymbol { H } = \boldsymbol { A } + \sigma _ { w } \mathbf { I } \left( - \frac { 1 } { \sigma _ { w } } \boldsymbol { A } \right) = \mathbf { 0 } ,
$$

(72)

whose eigenvalues lie strictly within the unit disk. Thus, Eq. (27) is always satisfied, $\mathrm { i . e . , } \left( \pmb { A } , \pmb { G } \right)$ is stabilizable. 口

## G Proof of Lemma 1

Consider the DARE-like equation:

$$
\mathbf { \Sigma } ^ { - 1 } = \frac { 1 } { \tilde { \sigma } ^ { 2 } } \mathbf { B } + \left( \rho ^ { 2 } \mathbf { \Sigma } + \sigma _ { w } ^ { 2 } \mathbf { I } \right) ^ { - 1 } ,\tag{73}
$$

where $\tilde { \sigma } \equiv \textstyle { \frac { \sigma } { \sqrt { n } } }$ and $B \in \mathbb { S } _ { + } ^ { d }$ is a PSD matrix. Let $\lambda _ { i } , e _ { i }$ be the eigenvalues and eigenvectors of PSD matrix B. We postulate that Eq. (15) is correct, and the eigen-decomposition of the covariance is:

$$
\mathbf { \Sigma } = \sum _ { i = 1 } ^ { d } \lambda _ { i } ^ { \prime } \boldsymbol { e } _ { i } \boldsymbol { e } _ { i } ^ { \top } .\tag{74}
$$

We then show that this satisfies the DARE-like equation (73); the lemma thus follows from the uniqueness of the eigen-decomposition of a PSD matrix.

Assuming Eq. (74) holds, we get the following eigen-decompositions:

$$
\left( \rho ^ { 2 } \mathbf { \Sigma } + \sigma _ { { w } } ^ { 2 } \mathbf { I } \right) ^ { - 1 } = \sum _ { i = 1 } ^ { d } \left( \rho ^ { 2 } \lambda _ { i } ^ { \prime } + \sigma _ { { w } } ^ { 2 } \right) ^ { - 1 } \mathbf { e } _ { i } \mathbf { e } _ { i } ^ { \top } ,\tag{75}
$$

$$
\mathbf { \Sigma } ^ { - 1 } = \sum _ { i = 1 } ^ { d } \lambda _ { i } ^ { \prime - 1 } \boldsymbol { e } _ { i } \boldsymbol { e } _ { i } ^ { \top } ,\tag{76}
$$

and the term involving B satisfies

$$
\frac { 1 } { \tilde { \sigma } ^ { 2 } } \pmb { B } = \frac { 1 } { \tilde { \sigma } ^ { 2 } } \sum _ { i } \lambda _ { i } \pmb { e } _ { i } \pmb { e } _ { i } ^ { \top } .\tag{77}
$$

Re-arranging terms, we re-write Eq. (73) as:

$$
\left( \rho ^ { 2 } \mathbf { \Sigma } + \sigma _ { \mathbf { w } } ^ { 2 } \mathbf { I } \right) ^ { - 1 } - \mathbf { \Sigma } ^ { - 1 } + \frac { 1 } { \tilde { \sigma } ^ { 2 } } \mathbf { B } = \mathbf { 0 } .\tag{78}
$$

Re-writing this using Eqs. (75)–(77), we get:

$$
\begin{aligned} { \left( \rho ^ { 2 } \mathbf { \Sigma } + \sigma _ { \mathbf { w } } ^ { 2 } \mathbf { I } \right) ^ { - 1 } - \mathbf { \Sigma } ^ { - 1 } + \frac { 1 } { \tilde { \sigma } ^ { 2 } } \mathbf { B } } & { { } = \sum _ { i = 1 } ^ { d } \left( \rho ^ { 2 } \lambda _ { i } ^ { \prime } + \sigma _ { \mathbf { w } } ^ { 2 } \right) ^ { - 1 } e _ { i } e _ { i } ^ { \top } - \sum _ { i = 1 } ^ { d } \lambda _ { i } ^ { \prime - 1 } e _ { i } e _ { i } ^ { \top } + \frac { 1 } { \tilde { \sigma } ^ { 2 } } \sum _ { i = 1 } ^ { d } \lambda _ { i } e _ { i } e _ { i } ^ { \top } } \\ { } & { { } = \sum _ { i = 1 } ^ { d } \frac { \lambda _ { i } ^ { \prime } - \rho ^ { 2 } \lambda _ { i } ^ { \prime } - \sigma _ { \mathbf { w } } ^ { 2 } } { \rho ^ { 2 } \lambda _ { i } ^ { \prime 2 } + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } ^ { \prime } } e _ { i } e _ { i } ^ { \top } + \frac { 1 } { \tilde { \sigma } ^ { 2 } } \sum _ { i = 1 } ^ { d } \lambda _ { i } e _ { i } e _ { i } ^ { \top } } \\ { } & { { } = \sum _ { i = 1 } ^ { d } \frac { \tilde { \sigma } ^ { 2 } \lambda _ { i } ^ { \prime } - \rho ^ { 2 } \tilde { \sigma } ^ { 2 } \lambda _ { i } ^ { \prime } - \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } + \rho ^ { 2 } \lambda _ { i } \lambda _ { i } ^ { \prime 2 } + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \lambda _ { i } ^ { \prime } } { \rho ^ { 2 } \tilde { \sigma } ^ { 2 } \lambda _ { i } ^ { \prime 2 } + \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } \lambda _ { i } ^ { \prime } } e _ { i } e _ { i } ^ { \top } } \\ { } & { { } = \mathbf { 0 } . } \\ \end{aligned}\tag{79}
$$

The last equation is equivalent to:

$$
\tilde { \sigma } ^ { 2 } \lambda _ { i } ^ { \prime } - \rho ^ { 2 } \tilde { \sigma } ^ { 2 } \lambda _ { i } ^ { \prime } - \sigma _ { { \mathbf { w } } } ^ { 2 } \tilde { \sigma } ^ { 2 } + \rho ^ { 2 } \lambda _ { i } { \lambda _ { i } ^ { \prime } } ^ { 2 } + \sigma _ { { \mathbf { w } } } ^ { 2 } \lambda _ { i } \lambda _ { i } ^ { \prime } = 0 , \quad i = 1 , \ldots , d .\tag{80}
$$

Re-arranging terms, we get the quadratic equations w.r.t. $\lambda _ { i } ^ { \prime } ;$

$$
{ \lambda _ { i } ^ { \prime } } ^ { 2 } \rho ^ { 2 } \lambda _ { i } + \lambda _ { i } ^ { \prime } \left( \tilde { \sigma } ^ { 2 } \left( 1 - \rho ^ { 2 } \right) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) - \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } = 0 .\tag{81}
$$

In order to solve the quadratic equation, we find $\Delta$ as:

$$
\Delta = \left( \tilde { \sigma } ^ { 2 } \left( 1 - \rho ^ { 2 } \right) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) ^ { 2 } + 4 \rho ^ { 2 } \lambda _ { i } \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } .\tag{82}
$$

Observe that $\Delta \geq 0$ as the eigenvalues of PSD matrix B are always non-negative, i.e., $\lambda _ { i }   \geq   0$ Moreover, we are interested in positive solutions, as the covariance matrix is also PSD. Therefore, taking the positive root of the two distinct real roots, we write the eigenvalues $\lambda _ { i } ^ { \prime }$ of covariance Σ as:

$$
\lambda _ { i } ^ { \prime } = \frac { \sqrt { \left( \tilde { \sigma } ^ { 2 } \left( 1 - \rho ^ { 2 } \right) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) ^ { 2 } + 4 \lambda _ { i } \rho ^ { 2 } \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } } - \left( \tilde { \sigma } ^ { 2 } \left( 1 - \rho ^ { 2 } \right) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) } { 2 \rho ^ { 2 } \lambda _ { i } } .\tag{83}
$$

Rationalizing this expression by multiplying numerator and denominator by the conjugate $\sqrt { \Delta } +$ $\left( \tilde { \sigma } ^ { 2 } ( 1 - \rho ^ { 2 } ) + \sigma _ { w } ^ { 2 } \lambda _ { i } \right)$ , and using $\Delta - \left( \tilde { \sigma } ^ { 2 } ( 1 - \rho ^ { 2 } ) + \sigma _ { \pmb { w } } ^ { 2 } \lambda _ { i } \right) ^ { 2 } = 4 \lambda _ { i } \rho ^ { 2 } \sigma _ { \pmb { w } } ^ { 2 } \tilde { \sigma } ^ { 2 }$ gives the equivalent form

$$
\lambda _ { i } ^ { \prime } = \frac { 2 \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } } { \sqrt { \left( \tilde { \sigma } ^ { 2 } ( 1 - \rho ^ { 2 } ) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) ^ { 2 } + 4 \lambda _ { i } \rho ^ { 2 } \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } } + \left( \tilde { \sigma } ^ { 2 } ( 1 - \rho ^ { 2 } ) + \sigma _ { \mathbf { w } } ^ { 2 } \lambda _ { i } \right) } ,\tag{84}
$$

which is Eq. (15) (recall $\tilde { \sigma } ^ { 2 } ~ = ~ \sigma ^ { 2 } / n )$ The lemma follows by the uniqueness of the eigendecomposition of $\mathbf { \Sigma }   \in   \mathbb { S } _ { + } ^ { d }$ . Note that Eq. (15) is well-defined for every $\lambda_{i}   \geq   0 :$ at $\lambda _ { i }   =   0$ it equals $\sigma _ { w } ^ { 2 } / ( 1 - \rho ^ { 2 } ) > 0$ □

## H Proof of Theorem 5

We begin by giving an outline of the proof. Observe that:

$$
G \left( \boldsymbol { \pi } \right) = \log \det \left[ \overline { { \boldsymbol { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } ( \boldsymbol { \pi } ) \right] = \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } \left( \boldsymbol { \pi } \right) \right) ,\tag{85}
$$

where $g : \mathbb { R } _ { + } \to \mathbb { R } .$ + is the map from $\lambda _ { i } \mapsto \lambda _ { i } ^ { \prime - 1 }$ and $\lambda _ { i } ^ { \prime }$ is given by Eq. (15), and $\lambda _ { i } ( \pmb { \pi } ) , i = 1 , \ldots , d$ are the eigenvalues of $B ( \pi )$ . The proof proceeds as follows:

1. We first show that the map $g : \mathbb { R } _ { + } \to \mathbb { R } _ { + }$ is non-decreasing and concave.

2. As a result, the map $\textstyle \lambda \mapsto \sum _ { i = 1 } ^ { d }$ log $g ( \lambda _ { i } )$ is Schur-concave (see Definition 4).

3. This implies that function $\Phi : \mathbb { S } _ { + } ^ { d } \rightarrow$ R, defined as

$$
\Phi ( \mathbf { \mathit { A } } ) = \textstyle \sum _ { i = 1 } ^ { d } \operatorname { l o g } g ( \lambda _ { i } ( \mathbf { \mathit { A } } ) ) ,\tag{86}
$$

is concave over the positive semi-definite cone $\mathbb { S } _ { + } ^ { d }$ ; moreover, as $g$ is non-decreasing, Φ is non-decreasing in the Loewner order.

4. The theorem then follows from the fact that $G ( \pmb { \pi } )   =   \Phi ( \pmb { B } ( \pmb { \pi } ) )$ , and B is affine and non-decreasing (in the Loewner order) in $\pi .$

We prove each of these four constituent steps below.

Concavity of $g .$ Our first step is to show that $g$ is non-decreasing and concave (see Lemma $2 )$ . Let $\lambda _ { i } , e _ { i }$ be the eigenvalues and eigenvectors of the PSD matrix $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ) = \sum _ { i = 1 } ^ { p } \pi _ { i } \dot { \pmb { x } _ { i } } \pmb { x } _ { i } ^ { \top } } \end{array}$ , and $\lambda _ { i } ^ { \prime }$ (given by Eq. (15)) the eigenvalues of the steady-state covariance $\overline { { \Sigma } } _ { \xi } ;$ correspondingly $g ( \lambda _ { i } ) = 1 / \lambda _ { i } ^ { \prime }$ <sup>are</sup> the eigenvalues of $\overline { { \mathbf { \Sigma } } } _ { \xi } ^ { - 1 }$ . We can thus re-write the objective in Eq. (13a) as:

$$
G \left( \boldsymbol { \pi } \right) \equiv \log \operatorname* { d e t } \left[ \overline { { \boldsymbol { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } ( \boldsymbol { \pi } ) \right]\tag{87}
$$

$$
= \log \left( \prod _ { i = 1 } ^ { d } g \left( \lambda _ { i } \left( \boldsymbol { \pi } \right) \right) \right)\tag{88}
$$

$$
= \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } \left( \boldsymbol { \pi } \right) \right) ,\tag{89}
$$

where the function $g : \mathbb { R } _ { + } \to \mathbb { R } _ { + }$ is

$$
g \left( \lambda \right) = 1 / \lambda ^ { \prime } ( \lambda ) ,\tag{90}
$$

that defines the eigenvalues of the inverse covariance $\overline { { \Sigma } } _ { \xi } ^ { - 1 } ( \pi )$ inside the determinant of the objective.

**Lemma 2.** Function $g : \mathbb { R } _ { + } \to \mathbb { R } _ { + }$ in $E q .$ (90) that is defined as:

$$
g \left( \lambda \right) = 1 / \lambda ^ { \prime } ( \lambda ) ,\tag{91}
$$

is non-decreasing and concave.

Proof. Using the form of $\lambda ^ { \prime }$ in Eq. (15) gives

$$
g ( \lambda ) = \frac { \sqrt { Q ( \lambda ) } + L ( \lambda ) } { 2 \sigma _ { w } ^ { 2 } \tilde { \sigma } ^ { 2 } } ,\tag{92}
$$

where $L ( \lambda ) = \tilde { \sigma } ^ { 2 } ( 1 - \rho ^ { 2 } ) + \sigma _ { w } ^ { 2 } \lambda$ and $Q ( \lambda ) = L ( \lambda ) ^ { 2 } + 4 \lambda \rho ^ { 2 } \sigma _ { w } ^ { 2 } \tilde { \sigma } ^ { 2 }$ . Here L is affine, and $Q(\lambda) =$ $\sigma _ { w } ^ { 4 } \lambda ^ { 2 } + \overleftrightarrow { 2 \sigma _ { w } ^ { 2 } } \tilde { \sigma } ^ { 2 } ( 1 + \rho ^ { 2 } ) \acute { \lambda } + \tilde { \sigma } ^ { 4 } ( 1 - \rho ^ { 2 } ) \acute { 2 }$ is a quadratic with positive leading coefficient, strictly positive for $\lambda \geq 0 ,$ ≥ 0 with discriminant

$$
\Delta _ { Q } = \left( 2 \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } ( 1 + \rho ^ { 2 } ) \right) ^ { 2 } - 4 \sigma _ { \mathbf { w } } ^ { 4 } \tilde { \sigma } ^ { 4 } ( 1 - \rho ^ { 2 } ) ^ { 2 } = 1 6 \rho ^ { 2 } \sigma _ { \mathbf { w } } ^ { 4 } \tilde { \sigma } ^ { 4 } > 0 .\tag{93}
$$

Therefore $( \sqrt { Q } ) ^ { \prime \prime } ( \lambda )   =   - \Delta _ { Q } / \big ( 4 Q ( \lambda ) ^ { 3 / 2 } \big )   <   0 ,$ i.e., $\sqrt { Q }$ is concave; being a positive multiple of the sum of the concave $\sqrt { Q }$ and the affine $L ,   g$ is concave. Finally $L ^ { \prime } ( \lambda )   =   \sigma _ { w } ^ { 2 }   >   0$ and $Q ^ { \prime } ( \lambda ) = 2 \sigma _ { \mathbf { w } } ^ { 4 } \lambda + 2 \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } ( 1 + \rho ^ { 2 } ) > 0 , \mathrm { s o } g ^ { \prime } ( \lambda ) = \left( Q ^ { \prime } ( \lambda ) / ( 2 \sqrt { Q ( \lambda ) } ) + \sigma _ { \mathbf { w } } ^ { 2 } \right) / ( 2 \sigma _ { \mathbf { w } } ^ { 2 } \tilde { \sigma } ^ { 2 } ) > 0 ;$ hence g is non-decreasing. Both properties hold for every $\hat { \lambda } \geq 0$ , including the boundary $\lambda = 0$ □

**Schur-concavity of map** $\textstyle \lambda \: \mapsto \: \sum _ { i = 1 } ^ { d } \operatorname { l o g } g ( \lambda _ { i } )$ . A consequence of Lemma 2 is that the map $\textstyle \lambda \mapsto \sum _ { i = 1 } ^ { d } \operatorname { l o g } g ( \lambda _ { i } )$ is Schur-concave; to show this, we introduce first the definition of Schur-convex and Schur-concave functions:

Definition 4. For x, $\pmb { y } \in \mathbb { R } ^ { n }$ , we say that x majorizes y, i.e., $x \succ y ,$ , if and only if $\pmb { y }$ is in the convex hull of all vectors obtained by permuting the coordinates of x. By the Birkhoff–von Neumann theorem [47], this is equivalent to the following statement: there exists a doubly stochastic matrix D such that $\pmb { y } = \pmb { D } \pmb { x }$ . A function $\phi : \mathbb { R } ^ { n } \rightarrow$ R is Schur-convex if $x \succ y$ implies [47]:

$$
\phi ( { \pmb x } ) \geq \phi ( { \pmb y } ) ,\tag{94}
$$

for all $\pmb { x } , \pmb { y } \in \mathbb { R } ^ { n }$ . Similarly, a function ϕ is Schur-concave if $x \succ y$ implies $\phi ( { \pmb x } ) \leq \phi ( { \pmb y } )$

Armed with this definition, we have the following result:

**Lemma 3.** Function $\phi : \mathbb { R } ^ { d } \rightarrow \mathbb { R }$ defined as

$$
\phi ( \mathbf { \lambda } ) = \sum _ { i = 1 } ^ { d } \log g ( \lambda _ { i } )\tag{95}
$$

is Schur-concave.

Proof. Using convexity composition rules (see Boyd & Vandenberghe [9]), log g is concave as log is concave and non-decreasing and g is concave from Lemma 2. We make use of the following lemma:

**Lemma 4** (Marshall et al. [47]). A function $\phi : \mathbb { R } ^ { n } \to \mathbb { R }$ that is defined as

$$
\phi ( { \pmb x } ) = \sum _ { i = 1 } ^ { n } g ( x _ { i } )\tag{96}
$$

is Schur-concave if the function $g : \mathbb { R } \rightarrow \mathbb { R }$ is concave.

Following this lemma, $\begin{array} { r } { \phi = \sum _ { i = 1 } ^ { d } \log g ( \lambda _ { i } ) } \end{array}$ is Schur-concave as log g is concave.

**Concavity and monotonicity of** Φ **over the PSD cone.** Next, we define a function Φ : $\mathbb { S } _ { + } ^ { d } \rightarrow$ R as

$$
\Phi ( \boldsymbol { A } ) = \sum _ { i = 1 } ^ { d } \log g ( \lambda _ { i } ( \boldsymbol { A } ) ) ,\tag{97}
$$

where $\pmb { A } \in \mathbb { S } _ { + } ^ { d }$ . Recall that $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ) = \sum _ { i = 1 } ^ { p } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ . Thus, we can write the objective function as

$$
G \left( \boldsymbol { \pi } \right) = \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } \left( \boldsymbol { \pi } \right) \right) = \Phi ( \boldsymbol { B } ( \boldsymbol { \pi } ) ) .\tag{98}
$$

Next, we establish the monotonicity and concavity properties of map Φ.

**Lemma 5.** Function Φ : $\mathbb { S } _ { + } ^ { d } \rightarrow$ R in $E q . ~ ( 9 7 )$ that is defined as

$$
\Phi ( \boldsymbol { A } ) = \sum _ { i = 1 } ^ { d } \log g ( \lambda _ { i } ( \boldsymbol { A } ) ) ,\tag{99}
$$

is non-decreasing in the Loewner order (i $. e . ,   \Phi ( { \pmb A } ) \geq \Phi ( { \pmb B } )$ whenever $A \succeq B ,$ , that is, $\pmb { A }   -   \pmb { B } \in \mathbb { S } _ { + } ^ { d } )$ and concave over the positive semi-definite cone $\mathbb { S } _ { + } ^ { d }$

Proof. Since function $\phi ,$ defined in Eq. (95), is Schur-concave by Lemma 3, for all $\boldsymbol { \lambda } , \boldsymbol { \lambda } ^ { \prime } \in \mathbb { R } ^ { d }$ with $\lambda \prec \lambda ^ { \prime }$ , we have:

$$
\mathbf { \lambda } \prec \mathbf { \lambda } ^ { \prime } \quad \Rightarrow \quad \phi ( \mathbf { \lambda } ) \geq \phi ( \mathbf { \lambda } ^ { \prime } ) \quad \Rightarrow \quad \sum _ { i = 1 } ^ { d } \operatorname { l o g } g ( \lambda _ { i } ) \geq \sum _ { i = 1 } ^ { d } \operatorname { l o g } g ( \lambda _ { i } ^ { \prime } ) ,\tag{100}
$$

where the majorization $\succ$ is defined in Definition 4. Moreover, Fan’s theorem [47, 20] states that, for all matrices $\pmb { A } , \pmb { B } \in \mathbb { S } _ { + } ^ { d }$ , we have:

$$
\pmb { \lambda } ( \pmb { A } + \pmb { B } ) \prec \pmb { \lambda } ( \pmb { A } ) + \pmb { \lambda } ( \pmb { B } ) .\tag{101}
$$

Therefore, the following inequality is satisfied

$$
\sum _ { i = 1 } ^ { d } \operatorname { l o g } g ( \lambda _ { i } ( \mathit { \mathbf { A } } + \mathit { \mathbf { B } } ) ) \geq \sum _ { i = 1 } ^ { d } \operatorname { l o g } g ( \lambda _ { i } ( \mathit { \mathbf { A } } ) + \lambda _ { i } ( \mathit { \mathbf { B } } ) )\tag{102}
$$

for all matrices $\pmb { A } , \pmb { B } \in \mathbb { S } _ { + } ^ { d }$ Thus, the function $\Phi$ is concave as:

$$
\begin{aligned} \Phi \left( \theta \boldsymbol { A } + \left( 1 - \theta \right) \boldsymbol { B } \right) &= \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } \left( \theta \boldsymbol { A } + \left( 1 - \theta \right) \boldsymbol { B } \right) \right) \\&\overset { ( 1 0 2 ) } { \geq } \sum _ { i = 1 } ^ { d } \log g \left( \theta \lambda _ { i } \left( \boldsymbol { A } \right) + \left( 1 - \theta \right) \lambda _ { i } \left( \boldsymbol { B } \right) \right) \\&\overset { \text { Lemma 2 } } { \geq } \sum _ { i = 1 } ^ { d } \left( \theta \log g \left( \lambda _ { i } \left( \boldsymbol { A } \right) \right) + \left( 1 - \theta \right) \log g \left( \lambda _ { i } \left( \boldsymbol { B } \right) \right) \right) \\&= \theta \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } \left( \boldsymbol { A } \right) \right) + \left( 1 - \theta \right) \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } \left( \boldsymbol { B } \right) \right) \\&= \theta \Phi \left( \boldsymbol { A } \right) + \left( 1 - \theta \right) \Phi \left( \boldsymbol { B } \right) ,\\ \end{aligned}\tag{103}
$$

where the second inequality follows from the concavity of g. Finally, Φ is non-decreasing in the Loewner order: for $\bar { A , B \in \mathbb { S } _ { + } ^ { d } }$ with $A \succeq B$ , write $\dot { \boldsymbol { A } } = \boldsymbol { B } \dot { + } \boldsymbol { P }$ , where $\pmb { P } = \pmb { A } - \pmb { B } \in \mathbb { S } _ { + } ^ { d }$ . Then

$$
\Phi ( \boldsymbol { A } ) = \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } ( \boldsymbol { B } + \boldsymbol { P } ) \right) \stackrel { ( 1 0 2 ) } { \geq } \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } ( \boldsymbol { B } ) + \lambda _ { i } ( \boldsymbol { P } ) \right) \geq \sum _ { i = 1 } ^ { d } \log g \left( \lambda _ { i } ( \boldsymbol { B } ) \right) = \Phi ( \boldsymbol { B } ) ,\tag{104}
$$

where the second inequality holds as $\lambda _ { i } ( { \pmb P } )   \geq   0$ and log g is non-decreasing (g is positive and non-decreasing by Lemma 2). □

**Concavity and monotonicity of** G. Lemma 5 allows us to prove that the steady-state objective function $\check { G } : \mathbb { R } ^ { p } \to \mathbb { R }$ in Eq. (98) is indeed non-decreasing and concave. To see this, recall from Eq. (98) that we can write the objective as $G ( \pi )   =   \Phi ( \tilde { B } ( \pi ) )$ , where $\Phi   :   \mathbb { S } _ { + } ^ { d }   \to   \mathbb { R }$ is defined in Eq. (97) and $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ) \; = \; \sum _ { i = 1 } ^ { p } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ Observe that $B \; : \; \mathbb { R } ^ { p } \; \to \; \mathbb { S } _ { + } ^ { d }$ is affine in π. Since, by Lemma 5, Φ is concave, function G is concave as a composition of a concave and an affine function. Moreover, B is non-decreasing in the Loewner order: for $\mathbf { 0 } \leq \mathbf { \pi } \leq \mathbf { \pi } ^ { \prime }$ (componentwise), $\begin{array} { r } { { \pmb B } ( { \pmb \pi } ^ { \prime } )   -   { \pmb B } ( { \pmb \pi } )   =   \sum _ { i = 1 } ^ { p } ( \pi _ { i } ^ { \prime }   -   \pi _ { i } )   { \pmb x } _ { i } { \pmb x } _ { i } ^ { \top }   \succeq   { \pmb 0 } } \end{array}$ , as each $\pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } \; \succeq \; \mathbf { 0 }$ . Since, by Lemma 5, Φ is non-decreasing in the Loewner order, $\dot { G ( \pmb { \pi } ^ { \prime } ) }   =   \Phi ( \pmb { B } ( \pmb { \pi } ^ { \prime } ) )   \stackrel { \circ } { \geq }   \Phi ( \pmb { B } ( \pmb { \pi } ) )   =   \dot { G ( \pmb { \pi } ) }$ , i.e., G is non-decreasing. □

## I Extension to A-Optimality

The D-optimality criterion we adopt already tracks the test RMSE closely (the expected prediction error decomposes as $\sigma^{2}+\boldsymbol{x}^{\top}\boldsymbol{\Sigma}_{\xi}\boldsymbol{x}, \mathrm{cf. Eq.}(33)$ . Nonetheless, the same machinery shows that the A-optimality criterion, minimizing the trace (i.e., the total posterior variance) of the steady-state covariance, also yields a convex program.

Using the closed-form spectrum of Lemma 1, the A-optimal steady-state objective is

$$
\operatorname { t r } \overline { { \boldsymbol { \Sigma } } } _ { \pmb { \xi } } ( \pmb { \pi } ) \; = \; \sum _ { i = 1 } ^ { d } \lambda _ { i } ^ { \prime } ( \pmb { \pi } ) \; = \; \sum _ { i = 1 } ^ { d } \phi ( \lambda _ { i } ( \pmb { B } ( \pmb { \pi } ) ) )   , \qquad \phi ( \lambda ) \; : = \; \lambda ^ { \prime } ( \lambda ) \; = \; \frac { 1 } { g ( \lambda ) } ,\tag{105}
$$

where $\lambda _ { i } ^ { \prime }$ are the eigenvalues of $\overline { { \mathbf { \Sigma } } } _ { \xi }$ and $g = 1 / \lambda ^ { \prime }$ is the positive, non-decreasing, concave map of Lemma 2.

**Lemma 6.** The map $\phi ( \lambda ) = 1 / g ( \lambda )$ is non-increasing and convex on $\mathbb { R } _ { + }$

Proof. Since $g > 0$ is non-decreasing, $\phi = 1 / g$ is non-increasing. Since $g > 0$ is concave, $\phi = 1 / g$ is convex: $\phi ^ { \prime \prime } = \big ( 2 ( g ^ { \prime } ) ^ { 2 } - g   g ^ { \prime \prime } \big ) / g ^ { 3 } \geq 0 , \mathrm { a s } \; \dot { g } ^ { \prime \prime } \leq 0$ and $g > 0$ □

Because $\phi$ is convex, the separable symmetric map $\textstyle \lambda \mapsto \sum _ { i = 1 } ^ { d } \phi ( \lambda _ { i } )$ is Schur-convex [47], the exact mirror of the Schur-concavity of $\textstyle \lambda \mapsto \sum _ { i } \log g ( \lambda _ { i } )$ used for D-optimality (Definition 4). Repeating the argument in the proof of Theorem 5 (Fan’s theorem together with the affinity of $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ) = \sum _ { i } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ in π), the objective $\begin{array} { r } { \pmb { \pi } \mapsto \operatorname { t r } \overline { { \pmb { \Sigma } } } _ { \pmb { \xi } } ( \pmb { \pi } ) = \sum _ { i = 1 } ^ { d } \phi ( \lambda _ { i } ( \pmb { B } ( \pmb { \pi } ) ) ) } \end{array}$ is convex over the PSD cone. Hence minimizing the A-optimal objective is a convex program, exactly mirroring the D-optimal case of App. H. Moreover, the implicit-gradient machinery of App. J carries over verbatim, with the log-determinant gradient ∂ log det replaced by the trace gradient ∂ tr.

## J Solving Prob. (13)

In our numerical evaluations, we find the optimal steady-state policy by solving Prob. (13). As established in Thm. 5, this is a convex optimization problem and thus admits efficient standard techniques; in practice, we implemented a solver using the Frank–Wolfe algorithm [24].

Both in this solver and in any optimization approach that uses a gradient evaluation (e.g., projected gradient descent, primal-dual methods, etc.), a key challenge lies in computing the gradient of the objective function in Eq. (13a). This requires differentiating the steady-state covariance defined implicitly through the DARE system of equations (Eq. (12)). We first describe how this gradient is computed efficiently via the implicit function theorem [37], then explain how it is used within the Frank–Wolfe iterations, and evaluate the computational complexity of each iteration within the algorithm.

## J.1 Estimating the Gradient of the Steady-State Objective (13a) via the Implicit Function Theorem

Recall that the steady-state objective is written as $G ( \pmb { \pi } ) = \log \operatorname* { d e t } \big ( \overline { { \pmb { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } ( \pmb { \pi } ) \big )$ . Define the inverse steady-state covariance

$$
\overline { { \boldsymbol { Q } } } ( \boldsymbol { \pi } ) \triangleq \overline { { \boldsymbol { \Sigma } } } _ { \boldsymbol { \xi } } ^ { - 1 } ( \boldsymbol { \pi } ) \in \mathbb { S } _ { + + } ^ { d } ,\tag{106}
$$

so that $G ( \pi )   =   \log \operatorname* { d e t } ( \overline { { Q } } ( \pi ) )$ . The matrix $\overline { { Q } } ( \pi )$ is not available in closed form. Instead, it is defined implicitly as the unique solution to a Riccati-type fixed-point equation. To formalize this dependence, we define the mapping

$$
F ( \boldsymbol { Q } , \boldsymbol { \pi } ) : = \boldsymbol { Q } - \left( \rho ^ { 2 } \boldsymbol { Q } ^ { - 1 } + \sigma _ { \boldsymbol { w } } ^ { 2 } \mathbf { I } \right) ^ { - 1 } - \frac { n } { \sigma ^ { 2 } } \sum _ { i = 1 } ^ { p } \pi _ { i } \boldsymbol { x } _ { i } \boldsymbol { x } _ { i } ^ { \top } .\tag{107}
$$

This formulation corresponds to the information-form steady-state Riccati equation and is algebraically equivalent to Eq. (12). We then note that the inverse steady-state covariance $\overline { { Q } } ( \pi )$ satisfies $F ( \overline { { \boldsymbol { Q } } } ( \boldsymbol { \pi } ) , \boldsymbol { \pi } ) = \mathbf { 0 }$ . For a fixed allocation $\pi ,$ we compute the matrix $\overline { { \mathbf { Q } } } ( \pi )$ numerically via fixed-point iteration applied to the above equation until convergence. Since $F ( \dot { Q } , \pi )$ is continuously differentiable and its Jacobian with respect to $\boldsymbol { Q }$ is invertible at the steady state, the implicit function theorem [37] guarantees that $\overline { { Q } } ( \pi )$ is differentiable with respect to π. Moreover, for each coordinate $\pi _ { j } ,$

$$
\frac { \partial \overline { { \boldsymbol { Q } } } } { \partial \pi _ { j } } = - \left( \frac { \partial F } { \partial \boldsymbol { Q } } \bigg | _ { \overline { { \boldsymbol { Q } } } } \right) ^ { - 1 } \frac { \partial F } { \partial \pi _ { j } } ,\tag{108}
$$

where $\begin{array} { r } { \frac { \partial F } { \partial \pmb { Q } } : \mathbb { S } ^ { d } \rightarrow \mathbb { S } ^ { d } } \end{array}$ denotes a linear operator acting on the space $\mathbb { S } ^ { d }$ of symmetric $d \times d$ matrices. The partial derivative with respect to $\pi _ { j }$ is given explicitly by $\begin{array} { r } { \frac { \partial F } { \partial \pi _ { j } } = - \frac { n } { \sigma ^ { 2 } } \pmb { x } _ { j } \pmb { x } _ { j } ^ { \top } \in \mathbb { S } ^ { d } } \end{array}$ . On the other hand, the Jacobian $\begin{array} { r } { \frac { \partial F } { \partial Q } : \mathbb { S } ^ { d } \rightarrow \mathbb { S } ^ { d } } \end{array}$ admits the following Fréchet representation: for any perturbation $\mathbf { \Delta } \in \mathbb { S } ^ { d }$

$$
\mathbf { \Delta } \mapsto \mathbf { \Delta } - \rho ^ { 2 } M   \overline { { Q } } ^ { - 1 } \mathbf { \Delta }   \overline { { Q } } ^ { - 1 } M , \qquad M = \left( \rho ^ { 2 } \overline { { Q } } ^ { - 1 } + \sigma _ { w } ^ { 2 } \mathbf { I } \right) ^ { - 1 } \in \mathbb { S } _ { + + } ^ { d } .\tag{109}
$$

Consequently, evaluating $\begin{array} { r } { \left( \frac { \partial F } { \partial \pmb { Q } } \right) ^ { - 1 } \pmb { C } \in \mathbb { S } ^ { d } } \end{array}$ for a given $C \in \mathbb { S } ^ { d }$ amounts to solving the two-sided Sylvester (Lyapunov-type) linear matrix equation

$$
\mathbf { \Delta } - \rho ^ { 2 } M   \overline { { Q } } ^ { - 1 } \mathbf { \Delta }   \overline { { Q } } ^ { - 1 } M = \pmb { C } , \qquad \mathbf { \Delta } \in \mathbb { S } ^ { d } ,\tag{110}
$$

which admits a unique solution under standard detectability conditions. Each sensitivity matrix $\begin{array} { r } { \frac { \partial \overline { { Q } } } { \partial \pi _ { j } } \in \mathbb { S } ^ { d } } \end{array}$ is obtained by solving this equation numerically. Finally, applying the chain rule yields the gradient of the steady-state objective:

$$
\frac { \partial G ( \boldsymbol { \pi } ) } { \partial \pi _ { j } } = \mathrm { t r } \bigg ( \overline { { \boldsymbol { Q } } } ^ { - 1 } \frac { \partial \overline { { \boldsymbol { Q } } } } { \partial \pi _ { j } } \bigg ) = \mathrm { t r } \bigg ( \overline { { \boldsymbol { \Sigma } } } _ { \pmb { \xi } } \frac { \partial \overline { { \boldsymbol { Q } } } } { \partial \pi _ { j } } \bigg ) \in \mathbb { R } .\tag{111}
$$

This procedure provides an exact first-order characterization of $\nabla G ( \pmb { \pi } ) \in \mathbb { R } ^ { p }$ , which is subsequently used by the Frank–Wolfe solver.

**Efficient gradient via a single adjoint solve.** Evaluating Eq. (108) separately for each coordinate solves the Lyapunov-type equation above p times, costing $\bar { O ( p   d ^ { 3 } ) }$ . This reduces to a single solve. The operator $\mathbf { \Delta } \mapsto \mathbf { \Delta } - \rho ^ { 2 } M   \overline { { Q } } ^ { - 1 } \mathbf { \Delta }   \overline { { Q } } ^ { - 1 }$ <sub>M</sub> is self-adjoint with respect to the trace inner product (as $M , \overline { { Q } } ^ { - 1 } \in \mathbb { S } ^ { d } )$ , so by the chain rule and $\begin{array} { r } { \frac { \partial F } { \partial \pi _ { j } } = - \frac { n } { \sigma ^ { 2 } } \pmb { x } _ { j } \pmb { x } _ { j } ^ { \top } } \end{array}$

$$
\frac { \partial G ( \boldsymbol { \pi } ) } { \partial \pi _ { j } } = \mathrm { t r } \Big ( \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } }   \frac { \partial \overline { { \mathbf { Q } } } } { \partial \pi _ { j } } \Big ) = -   \mathrm { t r } \Big ( \mathbf { \Lambda }   \frac { \partial F } { \partial \pi _ { j } } \Big ) = \frac { n } { \sigma ^ { 2 } }   \pmb { x } _ { j } ^ { \top } \mathbf { \Lambda }   \pmb { x } _ { j } ,\tag{112}
$$

where the adjoint matrix $\mathbf { \Lambda } \in \mathbb { S } ^ { d }$ is the unique solution of the single Lyapunov-type equation

$$
\mathbf { \Lambda } - \rho ^ { 2 } M   \overline { { Q } } ^ { - 1 } \mathbf { \Lambda }   \overline { { Q } } ^ { - 1 } M = \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } = \overline { { Q } } ^ { - 1 } .\tag{113}
$$

The entire gradient $\nabla G ( \pmb { \pi } ) \in \mathbb { R } ^ { p }$ is thus obtained from one $d \times d$ solve for Λ $( O ( d ^ { 3 } ) )$ followed by $p$ quadratic forms $\pmb { x } _ { j } ^ { \top } \pmb { \Lambda } \pmb { x } _ { j } \; ( O ( p   d ^ { 2 } ) )$ , reducing the per-iteration cost from $O ( p   d ^ { 3 } )$ to $\dot { O } ( d ^ { 3 } + p   d ^ { 2 } )$ .

## J.2 Solving Prob. (13) Using the Frank–Wolfe Algorithm

Using the gradient characterization above, we solve Prob. (13) via the Frank–Wolfe algorithm [24] over the probability simplex

$$
\Delta _ { p } : = \left\{ \pmb { \pi } \in \mathbb { R } _ { \geq 0 } ^ { p } : \sum _ { i = 1 } ^ { p } \pi _ { i } = 1 \right\} .\tag{114}
$$

The algorithm is initialized from a feasible point $\begin{array} { r } { \pmb { \pi } _ { 0 } \in \Delta _ { p } , } \end{array}$ which we take to be the uniform allocation in our experiments. At each Frank–Wolfe iteration t, the objective is linearized around the current iterate $\pi _ { t } ,$ yielding the linear subproblem

$$
\begin{aligned} { \mathbf { s } _ { t } \in \mathop { \operatorname { a r g } \operatorname* { m a x } } _ { \mathbf { s } \in \Delta _ { p } } \nabla G ( \mathbf { \pi } _ { t } ) ^ { \top } \mathbf { s } . } \\ \end{aligned}\tag{115}
$$

Since the feasible set is a simplex, this subproblem admits a closed-form solution: $s _ { t }$ is the unit vector corresponding to the largest component of $\nabla G ( \pmb { \pi } _ { t } ) \in \mathbb { R } ^ { p }$ . That is, the algorithm selects the coordinate $\vec { j ^ { \star } } = \operatorname { a r g } \operatorname { m a x } _ { j } [ \nabla \vec { G ( \mathbf { \pi } } _ { t } ) ] _ { j }$ , and assigns all mass to that index. The iterate is then updated via the convex combination

$$
\begin{array} { r } { \pmb { \pi } _ { t + 1 } = ( 1 - \gamma _ { t } ) \pmb { \pi } _ { t } + \gamma _ { t } \pmb { s } _ { t } , } \end{array}\tag{116}
$$

where the step size $\gamma _ { t } \in [ 0 , 1 ]$ is selected by performing a one-dimensional line search along the Frank–Wolfe direction $s _ { t } - \pi _ { t }$ . In our implementation, we employ exact line search on the original objective $G ( \pi )$ , which we compute using the minimize\_scalar method from scipy.optimize with box constraints [0, 1].

We emphasize, however, that exact line search is not required for the convergence of the Frank–Wolfe algorithm. In practice, comparable performance can be achieved using inexact line search rules (e.g., backtracking or Armijo line search) or standard diminishing step-size schedules. The use of exact line search in our implementation is primarily for numerical stability and ease of implementation, rather than algorithmic necessity. The algorithm terminates when the Frank–Wolfe duality gap

$$
g _ { t } = \nabla G ( \boldsymbol { \pi } _ { t } ) ^ { \top } ( \boldsymbol { s } _ { t } - \boldsymbol { \pi } _ { t } )\tag{117}
$$

falls below a tolerance, indicating approximate first-order stationarity.

## J.3 Computational Complexity

Each Frank–Wolfe iteration is dominated by the cost of evaluating the gradient $\nabla G ( \pmb { \pi } _ { t } )   \in   \mathbb { R } ^ { p }$ Computing the steady-state covariance $\overline { { \Sigma } } _ { \xi } ( \pi _ { t } )$ requires solving a Riccati-type fixed-point equation, which in practice is obtained via fixed-point iteration and involves repeated matrix inversions of dimension $d ,$ incurring a cost of $O ( d ^ { 3 } )$ per iteration.

Given $\overline { { \Sigma } } _ { \xi } ( \pi _ { t } )$ , each coordinate of the gradient requires solving a Lyapunov/Sylvester-type linear matrix equation of dimension $d \times d ,$ yielding a total cost of $O ( p   d ^ { 3 } )$ per gradient evaluation. Using the adjoint formulation of Eqs. (112)–(113), this drops to $O ( d ^ { 3 } \hat { \it + p }   \hat { d ^ { 2 } } ) ;$ : a single $d \times d$ solve for the adjoint Λ followed by $p$ quadratic forms. The remaining $\dot { O ( d ^ { 3 } ) }$ term is the $d \times d$ covariance/DARE operation and becomes the bottleneck only for very high-dimensional $( \mathbf { e . g . }$ , deep) models; there, standard low-rank or diagonal covariance approximations from Bayesian deep learning keep the effective d small. By contrast, the Frank–Wolfe linear subproblem admits a closed-form solution and amounts to identifying the largest component of the gradient, which costs $O ( p )$

When exact line search is used, each step-size selection requires multiple evaluations of the steadystate objective along a single direction. Since each such evaluation involves recomputing the steadystate covariance, the total cost of exact line search introduces an additional multiplicative factor. In practice, this overhead can be avoided by using inexact line search rules or predefined step-size schedules, which preserve convergence guarantees while substantially reducing computational cost.

Overall, the computational complexity of each Frank–Wolfe iteration is dominated by gradient evaluation, while the linear subproblem and update steps incur negligible additional overhead.

## K Non-linear Setting

In this appendix, we provide the full details of the non-linear generalization summarized in Sec. 3.4. Throughout, we consider the system defined by the drift dynamics in Eq. (3) and the non-linear observation model in Eq. (2):

$$
\mathbf { \beta } _ { k + 1 } = \rho \mathbf { \beta } _ { k } + ( 1 - \rho ) \mathbf { \beta } _ { * } + \mathbf { w } _ { k } , \quad \mathbf { w } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma _ { \mathbf { w } } ^ { 2 } \mathbf { I } ) ,\tag{118}
$$

$$
\begin{array} { r } { \pmb { y } _ { k } = h ( \pmb { X } _ { k } , \pmb { \beta } _ { k } ) + \pmb { \epsilon } _ { k } , \quad \pmb { \epsilon } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma ^ { 2 } \mathbf { I } ) , } \end{array}\tag{119}
$$

where $h : \mathbb { R } ^ { n _ { k } \times d } \times \mathbb { R } ^ { d _ { \beta } } \to \mathbb { R } ^ { n _ { k } }$ is a function parameterized by $\beta _ { k } \in \mathbb { R } ^ { d _ { \beta } }$

## K.1 Model Estimation in the Non-linear Setting

As the measurement function h is non-linear, the standard Kalman filter no longer applies. We instead employ the extended Kalman filter (EKF) [8], which linearizes h around the current model estimate at each stage. Formally, the EKF linearizes h through its first-order Taylor approximation, so that

$$
\begin{array} { r } { h ( { \boldsymbol { \mathbf { X } } } _ { k } , { \boldsymbol { \mathbf { \beta } } } _ { k } ) \approx h ( { \boldsymbol { \mathbf { X } } } _ { k } , \hat { { \boldsymbol { \mathbf { \beta } } } } _ { k | k - 1 } ) + { \boldsymbol { \mathbf { H } } } _ { k } ( { \boldsymbol { \mathbf { \beta } } } _ { k } - \hat { { \boldsymbol { \mathbf { \beta } } } } _ { k | k - 1 } ) , } \end{array}\tag{120}
$$

where

$$
\boldsymbol { H } _ { k } = \frac { \partial h ( \boldsymbol { X } _ { k } , \boldsymbol { \beta } ) } { \partial \boldsymbol { \beta } } \Big | _ { \boldsymbol { \beta } = \hat { \boldsymbol { \beta } } _ { k | k - 1 } } \in \mathbb { R } ^ { n _ { k } \times d _ { \boldsymbol { \beta } } }\tag{121}
$$

is the Jacobian matrix. In practice, this leads to the EKF adaptation equations that, compared to a standard Kalman filter, involve replacing the design matrix $X _ { k }$ with the Jacobian $H _ { k }$ . Our approach naturally extends to this setting, as discussed below.

**Known** $\beta _ { * }$ . We can again show that, under our dynamics as well as the approximation in Eq. (120), estimation reduces to an EKF when the mean fixed-point model $\beta _ { * }$ is known.

**Theorem 8.** Consider the system evolving via Eqs. (2)–(3). Assume that the mean fixed-point $\beta _ { * }$ is known. Then, the extended Kalman filter maintains a Gaussian approximation $\mathcal { N } ( \hat { \boldsymbol { \beta } } _ { k | k } , \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } )$ to $\beta _ { k } ,$ , with the posterior mean and covariance:

$$
\hat { \boldsymbol { \beta } } _ { k | k } = \hat { \boldsymbol { \beta } } _ { k | k - 1 } + \boldsymbol { K } _ { k } \left( \boldsymbol { y } _ { k } - h ( \boldsymbol { X } _ { k } , \hat { \boldsymbol { \beta } } _ { k | k - 1 } ) \right) ,\tag{122a}
$$

$$
\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } = \left( \mathbf { I } - \pmb { K } _ { k } \pmb { H } _ { k } \right) \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ,\tag{122b}
$$

respectively, where $\hat { \boldsymbol { \beta } } _ { k | k - 1 } ,   \boldsymbol { \Sigma } _ { \boldsymbol { \xi } _ { k | k - 1 } }$ are the a priori estimates at stage k given in Eq. (6), $\kappa _ { k }$ is the Kalman gain:

$$
\begin{aligned} { \mathbf { \mathit { K } } _ { k } = \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } \mathbf { \mathit { H } } _ { k } ^ { \top } \left( \mathbf { \mathit { H } } _ { k } \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } \mathbf { \mathit { H } } _ { k } ^ { \top } + \sigma ^ { 2 } \mathbf { I } \right) ^ { - 1 } , } \\ \end{aligned}\tag{123}
$$

and $H _ { k }$ is the Jacobian matrix:

$$
\boldsymbol { H } _ { k } = \frac { \partial h ( \boldsymbol { X } _ { k } , \boldsymbol { \beta } ) } { \partial \boldsymbol { \beta } } \Big | _ { \boldsymbol { \beta } = \hat { \boldsymbol { \beta } } _ { k | k - 1 } } \in \mathbb { R } ^ { n _ { k } \times d _ { \boldsymbol { \beta } } } .\tag{124}
$$

Proof. The prediction step follows directly from the dynamics in Eq. (3), which is identical to the linear case (Eq. (6)). For the posterior, we linearize the observation model around $\hat { \beta } _ { k | k - 1 } !$

$$
\begin{array} { r } { h ( { \boldsymbol { \mathbf { X } } } _ { k } , { \boldsymbol { \mathbf { \beta } } } _ { k } ) \approx h ( { \boldsymbol { \mathbf { X } } } _ { k } , \hat { { \boldsymbol { \mathbf { \beta } } } } _ { k | k - 1 } ) + { \boldsymbol { \mathbf { H } } } _ { k } ( { \boldsymbol { \mathbf { \beta } } } _ { k } - \hat { { \boldsymbol { \mathbf { \beta } } } } _ { k | k - 1 } ) . } \end{array}\tag{125}
$$

Under this first-order approximation, the observation model becomes locally linear:

$$
\boldsymbol { y } _ { k } \approx h ( \boldsymbol { X } _ { k } , \hat { \boldsymbol { \beta } } _ { k | k - 1 } ) + \boldsymbol { H } _ { k } ( \boldsymbol { \beta } _ { k } - \hat { \boldsymbol { \beta } } _ { k | k - 1 } ) + \boldsymbol { \epsilon } _ { k } .\tag{126}
$$

Defining the non-linear innovation $\pmb { \nu } _ { k } \equiv \pmb { y } _ { k } - h ( \pmb { X } _ { k } , \hat { \pmb { \beta } } _ { k | k - 1 } )$ and applying the standard Kalman filter update with $H _ { k }$ in place of $X _ { k }$ yields Eqs. (122a)–(122b). The proof of Thm. 1 (App. C) carries over directly, since the transformation $\tilde { \pmb { \beta } } _ { k } = \pmb { \beta } _ { k } - \pmb { \beta } ,$ yields the same structure with $\mathbf { \boldsymbol { A } } = \rho \mathbf { I }$ in the state equation and $H _ { k }$ replacing $X _ { k }$ in the linearized observation equation. □

As in the linear setting, the covariance recursion does not depend on $\beta _ { * }$ ; we can compute the optimal myopic policy without knowing $\beta _ { * }$ . We describe the optimal myopic policies for the non-linear setting in App. K.2.1.

**Estimating** $\beta _ { * }$ . As in the linear setting, we need an estimate of the mean fixed-point $\beta ,$ . We obtain this via cumulative non-linear least squares:

$$
\hat { \pmb { \beta } } _ { * } \in \arg \min _ { \pmb { \beta } \in \mathbb { R } ^ { d } } \sum _ { t = 1 } ^ { k } \left\| \pmb { y } _ { t } - h ( \pmb { X } _ { t } , \pmb { \beta } ) \right\| _ { 2 } ^ { 2 } .\tag{127}
$$

Unlike the linear case (Thm. 2), where the least-squares problem is convex and the estimator provably converges to $\beta _ { * }$ , this non-linear estimation is generally non-convex, so the minimizer may not be unique. In practice, we observe that $\hat { \beta } ,$ stabilizes reliably across all model architectures considered in our experiments (see also Fig. 6 in App. M). We use this estimate as the linearization point for the steady-state design selection below.

## K.2 Optimal Design Selection in the Non-linear Setting

We now describe how to perform D-optimal design selection in the non-linear setting. The key idea is that, under the linearization (120), the Jacobian vectors play the role of the feature vectors in the linear setting: the optimization problems retain the same convex structure, with the Jacobian evaluated at an appropriate linearization point.

## K.2.1 Optimal Myopic Design Selection

At each stage $k ,$ the EKF has computed the a priori estimate $\hat { \beta } _ { k | k - 1 }$ and covariance $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } }$ in Eq. (6). We linearize the observation model around $\hat { \beta } _ { k | k - 1 }$ , which is the best available estimate before observing the data at stage $k .$ For each candidate $\dot { \boldsymbol { x } } _ { i k } \in \mathcal { X } _ { k }$ , define the Jacobian vector:

$$
\boldsymbol { g } ( \boldsymbol { x } _ { i } , \hat { \boldsymbol { \beta } } _ { k | k - 1 } ) = \frac { \partial \boldsymbol { h } ( \boldsymbol { x } _ { i } , \hat { \boldsymbol { \beta } } ) } { \partial \boldsymbol { \beta } } \Bigg | _ { \hat { \boldsymbol { \beta } } _ { k | k - 1 } } \in \mathbb { R } ^ { d _ { \boldsymbol { \beta } } } .\tag{128}
$$

Applying the Woodbury matrix identity to the a posteriori covariance (122b) yields:

$$
\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k } } = \left( \frac { 1 } { \sigma ^ { 2 } } \pmb { H } _ { k } ^ { \top } \pmb { H } _ { k } + \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \right) ^ { - 1 } ,\tag{129}
$$

where, under design vector $n _ { k }$ , we have $\begin{array} { r } { \pmb { H } _ { k } ^ { \top } \pmb { H } _ { k } = \sum _ { i = 1 } ^ { p } n _ { i k }   \pmb { g } _ { i } \pmb { g } _ { i } ^ { \top } } \end{array}$ . The D-optimal myopic design thus amounts to solving:

$$
\begin{aligned} { \mathtt { M a x i m i z e : } \quad G \left( \mathbf { \pi } _ { k } ; \sigma ^ { 2 } , \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } , \hat { \mathbf { \beta } } _ { k | k - 1 } \right) \equiv \operatorname { l o g } \operatorname* { d e t } \left[ \frac { n _ { k } } { \sigma ^ { 2 } } \mathbf { B } ( \mathbf { \pi } _ { k } ; \hat { \mathbf { \beta } } _ { k | k - 1 } ) + \mathbf { \Sigma } _ { \mathbf { \xi } _ { k | k - 1 } } ^ { - 1 } \right] , } \\ \end{aligned}\tag{130a}
$$

$$
\operatorname { s . t . : } \quad \mathbf { \pi } _ { k } ^ { \top } \mathbf { 1 } \leq 1 , \mathbf { \pi } _ { k } \geq \mathbf { 0 } ,\tag{130b}
$$

where $\begin{array} { r } { \pmb { B } ( \pmb { \pi } _ { k } ; \hat { \pmb { \beta } } _ { k | k - 1 } ) = \sum _ { i = 1 } ^ { p _ { k } } \pi _ { i k } \pmb { g } ( \pmb { x } _ { i } , \hat { \pmb { \beta } } _ { k | k - 1 } ) \pmb { g } ( \pmb { x } _ { i } , \hat { \pmb { \beta } } _ { k | k - 1 } ) ^ { \top } } \end{array}$ is the linearized Fisher information. Since $g _ { i }$ is fixed at the current estimate $\hat { \beta } _ { k | k - 1 }$ , the objective is log det of an affine function of $\pi _ { k }$ and is therefore concave. Prob. (130) is thus a convex optimization problem of the same form as the linear case (Prob. (9)), and can be solved using the same techniques. We stress again that, as in the linear case, the myopic policy does not require knowledge of $\left[ \beta _ { * } \right.$

## K.2.2 Optimal Steady-State Selection

For the steady-state analysis, recall that under the dynamics (3), the model $\beta _ { k }$ oscillates around the mean fixed-point $\beta _ { * }$ in steady state. This motivates us to analyze the steady state using the following approximations: first, we linearize the observation model around $\hat { \beta } _ { * }$ , the estimate of the mean fixed-point obtained from (127); second, we treat this linearization as fixed for the purpose of the steady-state analysis. Concretely, we assume that the Jacobian $\boldsymbol { H } _ { k } \approx \boldsymbol { H } \equiv \partial h ( \boldsymbol { X } ( \boldsymbol { n } ) , \boldsymbol { \beta } ) / \partial \boldsymbol { \beta } \big | _ { \hat { \boldsymbol { \beta } } _ { * } }$ is approximately constant across stages. Under this assumption, the EKF covariance recursion becomes a time-invariant linear system, to which the standard convergence theory applies.

**Convergence to Steady State.** Under a stationary selection policy $\pmb { n } \in \mathbb { N } ^ { p }$ and the linearizability assumption above, the EKF covariance recursion becomes time-invariant with state transition matrix $\boldsymbol { A } = \dot { \rho } \mathbf { I }$ , observation matrix H, process noise $\sigma _ { w } ^ { 2 } \mathbf { I }$ , and measurement noise $\sigma ^ { 2 } \mathbf { I }$ . Assuming H has rank $d _ { \beta }$ , Thm. 4 applies directly (with H replacing $X ( n ) ) ;$ the pair $( \rho \mathbf { I } , H )$ is detectable and $( \rho \mathbf { I } , \sigma _ { w } \mathbf { I } )$ is stabilizable, following from the same arguments as in App. F. Hence, the EKF covariance converges to $\overline { { \boldsymbol { \Sigma } } } _ { \pmb { \xi } } \in \mathbb { R } ^ { d _ { \pmb { \beta } } \times d _ { \pmb { \beta } } }$ satisfying the DARE:

$$
\overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } = \frac { 1 } { \sigma ^ { 2 } } \pmb { H } ^ { \top } \pmb { H } + \left( \rho ^ { 2 } \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } + \sigma _ { \pmb { w } } ^ { 2 } \pmb { \mathrm { I } } \right) ^ { - 1 } ,\tag{131}
$$

and the Kalman gain converges to $\begin{array} { r } { \pmb { K } = \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } } \pmb { H } ^ { \top } ( \pmb { H }   \overline { { \mathbf { \Sigma } } } _ { \pmb { \xi } }   \pmb { H } ^ { \top } + \sigma ^ { 2 } \pmb { \mathrm { I } } ) ^ { - 1 } } \end{array}$ . Unlike the linear setting, where the covariance dynamics are fully decoupled from $\beta _ { * }$ , the non-linear DARE (131) depends on $\beta ,$ through the Jacobian H. We use $\hat { \beta } ,$ for two reasons. First, $\beta _ { * }$ is the point around which the model oscillates in steady state (cf. Eq. (3)), making it the most representative linearization point for the long-run behavior. Second, as $\hat { \beta } ,$ stabilizes, the Jacobian $\boldsymbol { H } _ { k } \rightarrow \boldsymbol { H } \equiv \partial h / \partial \boldsymbol { \beta } \big | _ { \boldsymbol { \beta } _ { * } }$ , and the DARE solution converges accordingly.

**Optimal Stationary Policy.** Under the linearizability assumption, the steady-state design optimization takes the same form as in the linear case. For each candidate $x _ { i }$ , define the Jacobian vector:

$$
\boldsymbol { g } ( \boldsymbol { x } _ { i } , \hat { \boldsymbol { \beta } } _ { * } ) = \frac { \partial h ( \boldsymbol { x } _ { i } , \hat { \boldsymbol { \beta } } ) } { \partial \boldsymbol { \beta } } \bigg | _ { \hat { \boldsymbol { \beta } } _ { * } } \in \mathbb { R } ^ { d _ { \boldsymbol { \beta } } } ,\tag{132}
$$

and the linearized Fisher information $\begin{array} { r } { { \pmb B } ( { \pmb \pi } ; { \hat { \pmb \beta } } _ { * } )   =   \sum _ { i = 1 } ^ { p } \pi _ { i } { \pmb g } ( { \pmb x } _ { i } , { \hat { \pmb \beta } } _ { * } ) { \pmb g } ( { \pmb x } _ { i } , { \hat { \pmb \beta } } _ { * } ) ^ { \top } } \end{array}$ . The optimal stationary policy solves:

$$
\begin{array} { r l } { \mathrm { M a x i m i z e : ~ } } & { { } G \left( \pmb { \pi } ; \sigma ^ { 2 } , \sigma _ { \pmb { w } } ^ { 2 } , \hat { \pmb { \beta } } _ { * } \right) \equiv \log \operatorname* { d e t } \left[ \overline { { \pmb { \Sigma } } } _ { \pmb { \xi } } ^ { - 1 } ( \pmb { \pi } ) \right] , } \end{array}\tag{133a}
$$

$$
\begin{aligned} { \operatorname { s . t . : } \quad \mathbf { \pi } ^ { \top } \mathbf { 1 } \leq 1 , \mathbf { \pi } \geq \mathbf { 0 } , } \\ \end{aligned}\tag{133b}
$$

where $\overline { { \Sigma } } _ { \xi } ( \pi )$ solves the relaxed DARE:

$$
\overline { { \boldsymbol { \mathbf { \Sigma } } } } _ { \pmb { \xi } } ^ { - 1 } ( \boldsymbol { \mathbf { \pi } } ) = \frac { n } { \sigma ^ { 2 } } \pmb { B } ( \boldsymbol { \mathbf { \pi } } ; \hat { \boldsymbol { \mathbf { \beta } } } _ { * } ) + \left( \rho ^ { 2 } \overline { { \boldsymbol { \mathbf { \Sigma } } } } _ { \pmb { \xi } } ( \boldsymbol { \mathbf { \pi } } ) + \sigma _ { \pmb { w } } ^ { 2 } \pmb { \mathbf { I } } \right) ^ { - 1 } .\tag{134}
$$

The map $\pmb { \pi } \mapsto \overline { { \pmb { \Sigma } } } _ { \pmb { \xi } } ( \pmb { \pi } )$ is defined implicitly through Eq. (134), precisely as in the linear case. The crucial observation is that, under the linearizability assumption, $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ; \hat { \pmb { \beta } } _ { * } ) = \sum _ { i = 1 } ^ { p } \pi _ { i }   \pmb { g } _ { i } \pmb { g } _ { i } ^ { \top } } \end{array}$ has the same algebraic structure as $\begin{array} { r } { \pmb { B } ( \pmb { \pi } ) = \sum _ { i = 1 } ^ { p } \pi _ { i }   \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ in the linear setting. Thus Lemma 1 applies: the eigenvectors of $\overline { { \mathbf { \Sigma } } } _ { \xi }$ and $B ( \pi ; \hat { \boldsymbol { \beta } } _ { * } )$ are shared, and the eigenvalues of $\overline { { \Sigma _ { \xi } } }$ are given by Eq. (15) as a function of the eigenvalues of $B ( \pi ; \hat { \beta } _ { * } )$ . This paves the way for establishing concavity:

**Corollary 1** (Concavity of the Non-linear Steady-State Objective). Under the linearizability assumption, the objective $G : \dot { \mathbb { R } ^ { p } } \rightarrow$ R defined in (133a) is concave. Consequently, Prob. (133) is a convex optimization problem.

Proof. Under the linearizability assumption, $B ( \pi ; \hat { \beta } _ { * } )$ is positive semi-definite and affine in $\pi ,$ with the same structure as in the linear case. Since Lemma 1 holds for any positive semi-definite matrix B, the eigenvalue characterization in Eq. (15) applies. The proof of Thm. 5 (App. H) then carries over verbatim: the map $g : \lambda _ { i } \mapsto \lambda _ { i } ^ { \prime - 1 }$ remains non-decreasing and concave, the function $\Phi ( \boldsymbol { A } ) = \textstyle \sum _ { i = 1 } ^ { d _ { \beta } } \log g ( \lambda _ { i } ( \boldsymbol { A } ) )$ is Schur-concave, and $G ( \boldsymbol { \pi } ) = \Phi ( \boldsymbol { B } ( \boldsymbol { \pi } ; \hat { \boldsymbol { \beta } } _ { * } ) )$ inherits concavity from the affinity of B in π. □

As a result, under the linearizability assumption, the non-linear steady-state design problem follows the same steps as Thm. 5 in the linear setting, with the Jacobian vectors $\pmb { g } ( \pmb { x } _ { i } , \hat { \pmb { \beta } } _ { * } )$ replacing the feature vectors $\{ x _ { i } \}$ . Consequently, Prob. (133) is a convex optimization problem that can be solved using the optimization approach described in App. J, namely, the Frank–Wolfe algorithm, coupled with implicit differentiation to compute the gradient of the DARE solution w.r.t. the policy π.

## L Experimental Setup

## L.1 Datasets

We perform numerical evaluations over a synthetic dataset as well as over six publicly available datasets spanning environmental monitoring, finance, transportation, housing, and wireless networks, summarized in Table 1. For the real datasets, to enable re-sampling during the label collection stage, we reveal the ground truth label with additive zero-mean Gaussian noise with variance $1 0 ^ { - 1 }$ . For the real datasets, in both the linear and non-linear settings, the system parameters $( \rho , \sigma , \sigma _ { w } )$ are estimated directly from data following the procedure described in App. L.3; the resulting values are summarized in Table 4. In all experiments across all datasets, we run every method 100 times, with a different seed each time, and report the mean and standard deviation of the metrics described in App. L.5.

## L.1.1 Synthetic Dataset

We generate four synthetic datasets that are consistent with the dynamics in Eqs. (2)–(3), using different model functions h. We simulated four functions, namely a linear model, a ResNet model, a convolutional neural network (CNN), and a Multi-Layer Perceptron (MLP); the three non-linear architectures are described in App. L.2. Note that, in the linear case, $d _ { \beta } = d$ . In all cases, the set of candidate experiments $\mathcal { X } _ { k } \subset \mathbb { R } ^ { d } ,$ i.e., the pool of feature vectors from which the learner selects, varies with time. We generate these in an i.i.d. fashion per stage by setting $d = 3 0 ,   p = 4 0$ , and $n = 5 0$ , and sampling x $\boldsymbol { \imath } _ { i k } \in \mathbb { R } ^ { d }$ in $x _ { k }$ from a normal distribution with zero mean and unit variance, $\mathrm { i . e . , } ~ \boldsymbol { x } _ { i k }   \sim   \mathcal { N } \left( \mathbf { 0 } , \mathbf { I } \right)$ We generate the ground truth labels via Eq. (2) under a model $\beta _ { k }$ drifting according to Eq. (3). We set the parameters in the model dynamics (Eq. (3)) as $\rho = 0 . 9$ , and the noise parameters to $\sigma = 0 . 9$ and $\sigma _ { w }   =   0 . 9$ (see Table 4). The prior mean is randomly sampled as $\boldsymbol { \beta } _ { 0 } \sim \mathcal { N } \left( \mathbf { 0 } , \mathbf { I } \right)$ and the prior covariance is constructed as $\mathbf { \Sigma } _ { 0 }   =   c \mathbf { I } ,$ , where $c = 5 0$ The first stage model is sampled as $\pmb { \beta } _ { 1 } \sim \mathcal { N } \left( \pmb { \beta } _ { 0 } , \pmb { \Sigma } _ { 0 } \right)$ . Moreover, the mean fixed-point is randomly sampled as $\bar { \boldsymbol { \beta } } _ { * } \sim \mathcal { N } \left( \mathbf { 0 } , \mathbf { I } \right)$ Beyond the aforementioned set of candidate feature vectors, we create another synthetic set of feature vectors $\boldsymbol { X } _ { k } ^ { \mathrm { t e s t } } = \{ \boldsymbol { x } _ { i k } \} _ { i = 1 } ^ { n / 4 } \subset \mathbb { R } ^ { d }$ , coupled with labels $\pmb { y } ^ { \mathrm { t e s t } } \in \mathbb { R } ^ { n / 4 }$ generated via Eq. (2). We use this test set to measure the predictive performance of our estimates (see also App. L.5). We run these synthetic experiments for a total of $T = 2 0 0 0$ stages.

## L.1.2 Beijing PM2.5 [14].

This dataset consists of hourly air quality measurements collected at a single monitoring station (the US Embassy in Beijing, China) from January 1, 2010 through December 31, 2014, spanning a total of 5 years (60 months). The regression task is to predict the PM2.5 concentration given the remaining air quality and meteorological measurements. Each sample corresponds to a single hourly measurement with $d = 1 2$ features that include date-time information (year, month, day, hour) and meteorological variables. The dataset contains 43824 samples in total, corresponding to roughly 8760 hourly observations per year over the 5-year span.

We pre-process the data by applying ordinal encoding to the categorical feature “combined wind direction”. We handled the missing PM2.5 values (4.72% of the whole data) by imputation using linear interpolation. We group together daily measurements as feature vectors, resulting in 24-hour long stages with 24 samples each. Having a total of 43824 samples in the data, we end up with T = 1826 stages in this scenario. After utilizing the daily measurements, we exclude the date-time information from the data. For each stage, we randomly split 20% of the total measurements as a test set $( \pmb { X } _ { k } ^ { \mathrm { t e s t } } , \pmb { y } ^ { \mathrm { t e s t } } )$ , and the rest are used as the training set: their respective features are utilized as the candidate feature vectors $x _ { k }$ . Thus, the number of experiments becomes $p = 1 9$ at each stage.

## L.1.3 S&P 500 [51].

This dataset contains daily historical stock-price records for all companies listed on the S&P 500 index of the US public equity market, covering a 5-year window from approximately February 2013 through February 2018. The regression task is to predict the next-day closing price given the current day’s trading features. Each sample corresponds to a single trading day for a single stock and includes the trading date, the stock’s ticker name, and $d = 6$ daily price/volume features: open price, high price, low price, close price, adjusted close price, and trading volume. The dataset contains 619040 stock-day records in total across 505 S&P 500 constituents, corresponding to roughly 1260 trading days per stock over the 5-year span. We pre-process the data by selecting a representative subset of stocks and a window of approximately 14 months (62 trading weeks) from the original 5-year coverage, and computing daily returns and normalized volume. We group together weekly trading measurements, resulting in stages of approximately 5 trading days. Each stage pools all available stock measurements for that week. The selected window yields $T = 6 2$ stages. For each stage, we randomly split 20% of the measurements as a test set $( \pmb { X } _ { k } ^ { \mathrm { t e s t } } , \pmb { y } ^ { \mathrm { t e s t } } )$ , and the rest are used as the training set: their respective features are utilized as the candidate feature vectors $x _ { k }$ . The number of candidate experiments is $p = 1 6$ at each stage.

![](images/page_35_image_0.jpg)

Figure 5: Illustration of the AT&T Downlink/Uplink dataset’s measurement route (source: [13]). The trace corresponds to a cross-country drive from Boston, MA to Los Angeles, CA in August 2022, spanning approximately 4,500 km and traversing 13 US states. As the vehicle traverses different regions, cellular network conditions change due to varying base-station density, available technology (4G LTE vs. 5G low/mid/mmWave bands), and terrain, inducing geographic concept drift in the feature–throughput relationship.

## L.1.4 Bike Sharing Demand [21].

This dataset contains hourly bike rental counts from the Capital Bikeshare system in Washington, D.C., USA, spanning two full years from January 1, 2011 through December 31, 2012 (24 months). The regression task is to predict the total number of bike rentals in a given hour given weather and calendar features. Each sample corresponds to a single hourly measurement with $d = 8$ features, including season, holiday indicator, working day indicator, weather situation, normalized temperature, normalized feeling temperature, normalized humidity, and normalized wind speed. The dataset contains 17379 hourly records in total, corresponding to roughly 8690 hourly observations per year over the 2-year span.

We pre-process the data by applying ordinal encoding to the categorical features (season, weather situation). We group together daily measurements as feature vectors, resulting in 24-hour long stages with 24 samples each. After grouping the 17379 hourly records, we obtain $T = 7 2 4$ stages. We exclude the date-time information from the feature set. For each stage, we randomly split 20% of the measurements as a test set $( \pmb { X } _ { k } ^ { \mathrm { t e s t } } , \pmb { y } ^ { \mathrm { t e s t } } )$ , and the rest are used as the training set: their respective features are utilized as the candidate feature vectors $x _ { k } .$ . The number of candidate experiments is $p = 1 9$ at each stage.

## L.1.5 California Housing [52].

This dataset contains aggregated demographic and housing statistics from the 1990 US Decennial Census, covering 20640 census block groups distributed across the entire state of California (all 58 counties). The regression task is to predict the median house value for a block group given the remaining census-derived features. Each sample corresponds to a single block group with $d = 6$ features: median income, housing median age, average number of rooms, average number of bedrooms, block-group population, and average household size. The raw dataset additionally provides each block group’s latitude and longitude, which support geographic ordering. The dataset contains 20640 samples in total, all collected from the 1990 decennial census, yielding an average of 356 block-group observations per California county.

Table 4: Dynamics parameter estimates $( \rho , \sigma , \sigma _ { w } )$ fitted to each model architecture’s residuals on each dataset (see App. L.3). For each real dataset, the underlined value in the ResNet/CNN/MLP columns marks the median across the three non-linear architectures per parameter; this median is the shared estimate used for all non-linear models on that dataset in our experiments.

| Dataset | ρ | Linearσ | σ<sub>w</sub> | ρ | ResNetσ | σ<sub>w</sub> | ρ | CNNσ | σ<sub>w</sub> | ρ | MLPσ | σ<sub>w</sub> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 |
| Beijing PM2.5 [14] | 0.92 | 80.29 | 0.98 | 0.95 | 134.48 | 0.03 | 0.93 | 131.68 | 0.02 | 0.92 | 135.93 | 0.02 |
| S&amp;P 500 [51] | 0.66 | 0.78 | 0.22 | 0.96 | 0.75 | 0.01 | 0.91 | 0.78 | 0.02 | 0.91 | 0.89 | 0.02 |
| Bike Sharing [21] | 0.93 | 156.98 | 29.08 | 0.95 | 263.28 | 0.03 | 0.93 | 261.16 | 0.03 | 0.96 | 261.75 | 0.02 |
| California Housing [52] | 0.94 | 0.79 | 0.01 | 0.95 | 1.19 | 0.02 | 0.91 | 1.22 | 0.01 | 0.91 | 1.21 | 0.02 |
| AT&amp;T Downlink [13] | 0.53 | 183.58 | 684.94 | 0.94 | 363.75 | 0.04 | 0.92 | 364.47 | 0.04 | 0.94 | 360.51 | 0.03 |
| AT&amp;T Uplink [13] | 0.74 | 13.32 | 644.75 | 0.91 | 20.04 | 0.02 | 0.94 | 20.56 | 0.05 | 0.90 | 19.57 | 0.03 |

We induce a natural ordering by sorting block groups geographically (by latitude, north-to-south) and partitioning them into stages of 50 consecutive block groups each. This geographic ordering introduces the drift, as the relationship between housing features and price varies across regions (e.g., the income–price mapping differs substantially between the San Francisco Bay Area and the Central Valley). The dataset yields $T = 4 1 2$ stages. For each stage, we randomly split 20% of the block groups as a test set $( \pmb { \dot { X } } _ { k } ^ { \mathrm { t e s t } } , \pmb { y } ^ { \mathrm { t e s t } } )$ , and the rest are used as the training set: their respective features are utilized as the candidate feature vectors $x _ { k }$ . The number of candidate experiments is $p = 4 0$ at each stage.

## L.1.6 AT&T Downlink and Uplink [13].

This multi-carrier cellular measurement dataset was collected during a cross-country driving campaign from Boston, MA to Los Angeles, CA in August 2022, traversing approximately 4,500 km across 13 US states (Massachusetts, New York, Pennsylvania, Ohio, Indiana, Illinois, Iowa, Nebraska, Wyoming, Colorado, Utah, Nevada, and California) over a multi-day trip and passing through major cities including Buffalo, Cleveland, Columbus, Indianapolis, Chicago, Des Moines, Omaha, Denver, Salt Lake City, and Las Vegas. The corresponding measurement route is illustrated in Fig. 5. Throughout the trip, three smartphones each connected to one of the three major US mobile operators (AT&T, Verizon, and T-Mobile) concurrently logged downlink/uplink throughput at 500 ms intervals together with per-sample signal-quality and cellular-technology indicators (RSRP, RSRQ, SINR, serving frequency band, and 4G/5G technology type). We extract two separate prediction tasks from the AT&T traces: predicting downlink throughput and predicting uplink throughput, yielding the AT&T Downlink and AT&T Uplink datasets, with approximately 6,700 and 6,560 raw measurement samples, respectively, collected over the course of the cross-country trip (roughly 500 samples per traversed state on average).

For the downlink task, each sample has $d = 1 2$ features comprising the cellular signal-quality and technology indicators listed above; for the uplink task, each sample has $d = 8$ features (the uplink direction does not expose a subset of the per-channel KPIs that are available on the downlink). We induce a stage structure by grouping measurements into road segments of approximately equal geographic length, with each segment constituting one stage; as the vehicle traverses regions with varying base station density, technology availability (4G LTE vs. 5G low/mid/mmWave bands), and terrain, the network conditions change substantially across stages, creating natural concept drift in the feature–throughput relationship. The downlink task spans $\bar { T } = 3 3 5$ stages and the uplink task spans $T = 3 2 8$ stages. For each stage, we randomly split 20% of the measurements as a test set $( \mathbf { \hat { X } } _ { k } ^ { \mathrm { t e s t } } , \mathbf { y } ^ { \mathrm { t e s t } } )$ and the rest are used as the training set: their respective features are utilized as the candidate feature vectors $x _ { k }$ . The number of candidate experiments is $p = 1 6$ for both tasks at each stage.

## L.2 Architectures

The three non-linear architectures are parameterized as follows. ResNet is a custom 1D residual network based on the ResNet architecture [27] with 5 convolutional layers, organized as an initial convolution of kernel size 3 from 1 to 2 channels, followed by two residual blocks with 2 and 3 channels, respectively, each containing two convolutions of kernel size 3 (the second block also uses a $1 \times 1$ convolutional shortcut, as its channel count changes), an adaptive average pooling layer reducing the spatial dimension to 1, and a final linear scalar readout. The CNN consists of two 1D convolutional layers with output channels (3, 5) and kernel sizes (3, 5), each followed by a tanh activation, and uses the same adaptive-pool-plus-linear-head readout as the ResNet. Since both convolutional architectures expect a sequence input but our datasets provide d-dimensional feature vectors $\pmb { x } \in \mathbb { R } ^ { d }$ , we feed each vector to the network by reshaping it into a single-channel 1D signal of length d before the convolutions are applied. The MLP, in contrast, takes the feature vector directly and consists of three hidden fully-connected layers of width 2 each with tanh activations followed by a linear scalar output. All three non-linear architectures use tanh activations and bias terms in every linear/convolutional layer; per-architecture parameter counts are reported in Table 1.

Table 5: Methods

| Method | Description |
| --- | --- |
| STS-AE (ours) | Stationary optimal selection, Adaptive estimation |
| STS-AE-K (ours) STG-AE (ours) | SSttaatgieo-nwairsyeooppttiimmaallsseelleeccttiioonn,,AAddaappttiviveeeessttiimmaattiioonn, Known β∗ |
| STG-AE-K (ours) STG-SE | SSttaaggee--wwiissee ooppttiimmaall sseelleeccttiioonn,, AStdaatipctievsetiemsatitmioantion, Known β∗ |
| STG-SGD | Stage-wise optimal selection, SGD estimation |
| ADM-AE | Adam optimized selection, Adaptive estimation |
| ADM-AE-K ADM-SE | AAddaamm ooppttiimmiizzeedd sseelleeccttiioonn,, AStdaatipctievsetiemsatitmioantion, Known β∗ |
| ADM-SGD | Adam optimized selection, SGD estimation |
| RND-AE | Random selection, Adaptive estimation |
| RND-AE-K RND-SE | RRaannddoomm sseelleeccttiioonn,, AStdaatipctievsetiemsatitmioantion, Known β∗ |
| RND-SGD | Random selection, SGD estimation |
| GKS-AE | Greedy Kalman information-gain selection, Adaptive estimation |
| GKS-AE-K GKS-SE | GGrreeeeddyy KKaallmmaann iinnffoorrmmaattiioonn--ggaaiinn sseelleeccttiioonn,, AStdaatipctievsetiemsatitmioantion, Known β∗ |
| GKS-SGD | Greedy Kalman information-gain selection, SGD estimation |
| GKS-RLS | Greedy Kalman information-gain selection, Forgetting-factor RLS estimation |
| RND-RLS | Random selection, Forgetting-factor RLS estimation |
| ADM-RLS | Adam optimized selection, Forgetting-factor RLS estimation |
| STG-RLS | Stage-wise optimal selection, Forgetting-factor RLS estimation |

## L.3 Parameter Estimation

Note that, in the real datasets, there is no ground truth dynamical model $\beta _ { k }$ . As we need $\rho ,   \sigma ^ { 2 }$ and $\sigma _ { w } ^ { 2 }$ in our algorithms, we measure these directly from data as follows. In the linear setting, we produce an estimate $\hat { \beta } _ { * }$ of the mean fixed-point $\beta _ { * }$ by performing linear regression on the burn-in prefix only (the first ⌊0.1 T⌋ stages), and estimate a per-stage $\hat { \beta } _ { k }$ through the linear regression using the p training samples. In the non-linear setting, we instead fit the non-linear model h on the same burn-in prefix via non-linear least squares:

$$
\hat { \pmb { \beta } } _ { * } = \underset { \pmb { \beta } \in \mathbb { R } ^ { d _ { \pmb { \beta } } } } { \arg \operatorname* { m i n } } \sum _ { k = 1 } ^ { K } \left\| \pmb { y } _ { k } - h ( \pmb { X } _ { k } , \pmb { \beta } ) \right\| _ { 2 } ^ { 2 } ,\tag{135}
$$

and estimate a per-stage $\hat { \beta } _ { k }$ by fitting the non-linear model on each stage’s p training samples:

$$
\hat { \boldsymbol { \beta } } _ { k } = \underset { \boldsymbol { \beta } \in \mathbb { R } ^ { d _ { \boldsymbol { \beta } } } } { \arg \min } \left\| \boldsymbol { y } _ { k } - h ( \boldsymbol { X } _ { k } , \boldsymbol { \beta } ) \right\| _ { 2 } ^ { 2 } , \quad k = 1 , \ldots , K .\tag{136}
$$

Then, for both of the settings, considering our dynamics in Eq. (3), observe that residual errors satisfy

$$
\pmb { w } _ { k } \equiv \pmb { \beta } _ { k + 1 } - \rho \pmb { \beta } _ { k } - \left( 1 - \rho \right) \pmb { \beta } _ { * }\tag{137}
$$

Exploiting this relation, we first estimate $\hat { \rho }$ by minimizing the average squared residual via:

$$
\hat { \rho } = \underset { \rho \in [ 0 , 1 ] } { \arg \operatorname* { m i n } } \left[ \frac { 1 } { K - 1 } \sum _ { k = 1 } ^ { K - 1 } \left\| \hat { \boldsymbol { \beta } } _ { k + 1 } - \rho \hat { \boldsymbol { \beta } } _ { k } - \left( 1 - \rho \right) \hat { \boldsymbol { \beta } } _ { * } \right\| ^ { 2 } \right] ,\tag{138}
$$

Table 6: Parameters for Sub-Synthetic Scenarios.

| Param. | Sub-Syn. I | Sub-Syn. II | Description |
| --- | --- | --- | --- |
| <sub>n</sub>p | 4050 | 1520 | ## pseolsescitbelde xca<sub>i</sub>nedaicdhatsetaxg<sub>i</sub>e∈ R<sup>d</sup> |
| d | 30 | 30 | Dimension of x<sub>i</sub> |
| ρ | 0.9 | 0.9 | State transition constant |
| σ | 0.9 | 0.9 | Measurement noise standard deviation |
| σ<sub>w</sub> | 0.9 | 0.9 | Drift noise standard deviation |
| T | 2000 | 2000 | Number of stages |

where $K = \lfloor 0 . 1   T \rfloor$ is the number of burn-in stages (the first 10% of the $T$ total stages), which are excluded from every reported metric; all estimates in this subsection are computed causally on this prefix, using no information from the evaluated stages. After obtaining $\hat { \rho } ,$ we estimate the drift noise variance $\sigma _ { w } ^ { 2 ^ { - } }$ as the average of the mean square error of these estimated residuals:

$$
\hat { \sigma } _ { \mathbf { w } } ^ { 2 } = \frac { 1 } { ( K - 1 ) d _ { \mathbf { \beta } } } \sum _ { k = 1 } ^ { K - 1 } \left\Vert \hat { \mathbf { w } } _ { k } \right\Vert ^ { 2 } , \quad \mathsf { w h e r e } \quad \hat { \mathbf { w } } _ { k } = \hat { \mathbf { \beta } } _ { k + 1 } - \hat { \rho } \hat { \mathbf { \beta } } _ { k } - \left( 1 - \hat { \rho } \right) \hat { \mathbf { \beta } } _ { \ast } , \: k \geq 1 .\tag{139}
$$

Finally, we estimate the measurement noise variance $\sigma ^ { 2 }$ as the average of the corresponding noise residuals:

$$
\hat { \sigma } ^ { 2 } = \frac { 1 } { ( K - 1 ) p } \sum _ { k = 1 } ^ { K - 1 } \left\| \hat { \boldsymbol { e } } _ { k } \right\| ^ { 2 } , \quad \mathrm { w h e r e } \quad \hat { \boldsymbol { e } } _ { k } = \boldsymbol { y } _ { k } - \boldsymbol { \mathcal { X } } _ { k } \hat { \boldsymbol { \beta } } _ { k } , \; k \geq 1.\tag{140}
$$

These parameters are then provided to the design selection algorithms we tested. Note that $( \hat { \rho } , \hat { \sigma } , \hat { \sigma } _ { w } )$ characterize the pair (dataset, model class), and not the dataset alone. By Eq. (137), $w _ { k }$ is the drift of the model parameters, so $\hat { \sigma } _ { w }$ lives in the parameter space of the architecture that is fitted. In addition, Eqs. (138)–(139) plug in the per-stage fits $\hat { \beta } _ { k }$ in place of the unobserved $\beta _ { k } ,$ so the estimation error of these fits is absorbed into $\hat { w } _ { k }$ along with the true drift. This is what produces the large $\hat { \sigma } _ { w }$ that the linear model attains in Table 4 on the datasets where a linear fit is poor, namely 644.75 and 684.94 on the two AT&T tasks and 29.08 on Bike Sharing, against 0.02–0.05 for the non-linear architectures. Fitting a linear model to a strongly non-linear signal yields unstable per-stage coefficients, which inflate $\| \hat { w } _ { k } \|$ The same noisy $\hat { \beta } _ { k }$ also act as regressors in Eq. (138), which in turn attenuates $\hat { \rho }$ towards zero, as observed on the AT&T tasks (0.74 and 0.53, against ≈ 0.9 for the non-linear architectures). These gaps thus reflect how well each model class fits the signal rather than a different underlying data drift.

## L.4 Methods

We explored five design selection methods combined with four estimation methods, as described in Table 5. All of them were used on our datasets with the four model functions we discussed in the context of our synthetic dataset (see App. L.1.1): i.e., the linear, ResNet, CNN, and MLP models.

## L.4.1 Design Selection Methods

We consider the following design selection methods:

• **Stage-wise Optimal Selection (STG):** This selection method refers to our optimal stagewise design policy in App. E.1.1, which is determined by solving the convex optimization Prob. (64). We solve this problem via the cvxpy convex optimization toolbox.

• **Stationary Optimal Selection (STS):** This selection method refers to our optimal steadystate design policies for linear and non-linear settings, described in Sec. 3.3.2 and App. K.2.2. This is computed by solving Probs. (13) and (133). Contrary to the stage-wise optimization problem, computing the objective involves finding a solution to the DARE system of equations (Eqs. (12) and (134)). This prevents us from applying convex optimization solvers, like cvxpy, directly. Thus, we solve this problem with the Frank–Wolfe algorithm by calculating the gradients of the objective functions in Eqs. (13a) and (133a), which involves finding a solution to the DARE system of equations (Eqs. (12) and (134)), using the implicit function theorem [37]. Details of these computations are provided in App. J. Since the objective in Eq. (133a) depends on $\hat { \beta } _ { * } ,$ in our experiments, we re-solve Prob. (133) at each stage to improve the selection as $\hat { \beta } _ { * }$ is refined at each stage.

Table 7: Model error on synthetic data for Linear, ResNet, CNN, and MLP models. Bold indicates the best result per column and underline the second-best. Values are mean ± std over experiment seeds.

| Method | Linear | ResNet | CNN | MLP |
| --- | --- | --- | --- | --- |
| RND-SGD | $1 2 . 4 3 \pm 1 . 1 0$ | $2 . 7 5 \pm 0 . 4 5$ | $3 . 0 6 \pm 0 . 4 3$ | $1 3 . 1 9 \pm 2 . 0 1$ |
| RND-SE | $1 4 . 2 0 \pm 1 . 1 8$ | $8 . 3 8 \pm 1 . 8 7$ | $9 . 9 1 \pm 1 . 9 2$ | $1 5 . 6 2 \pm 2 . 6 1$ |
| RND-AE | $8 . 1 8 \pm 0 . 9 6$ | $2 . 4 7 \pm 0 . 4 2$ | $2 . 4 7 \pm 0 . 3 4$ | $1 2 . 9 7 \pm 2 . 2 2$ |
| RND-RLS | $9 . 4 6 \pm 0 . 9 8$ | $3 . 3 6 \pm 0 . 3 8$ | $3 . 6 1 \pm 0 . 3 8$ | $1 3 . 2 5 \pm 2 . 1 8$ |
| ADM-SGD | $1 2 . 3 3 \pm 1 . 0 7$ | $2 . 5 8 \pm 0 . 4 4$ | $2 . 8 5 \pm 0 . 3 6$ | $1 2 . 4 1 \pm 1 . 9 0$ |
| ADM-SE | $1 1 . 4 5 \pm 1 . 1 2$ | $8 . 0 5 \pm 1 . 7 2$ | $9 . 7 5 \pm 1 . 9 5$ | $1 4 . 6 6 \pm 2 . 3 8$ |
| ADM-AE | $7 . 3 1 \pm 0 . 8 7$ | $2 . 4 3 \pm 0 . 3 7$ | $2 . 3 9 \pm 0 . 3 3$ | $1 2 . 1 1 \pm 1 . 9 7$ |
| ADM-RLS | $8 . 8 9 \pm 0 . 8 1$ | $2 . 9 8 \pm 0 . 3 1$ | $3 . 1 1 \pm 0 . 3 5$ | $1 2 . 3 8 \pm 1 . 9 5$ |
| GKS-SGD | $1 2 . 3 6 \pm 1 . 1 7$ | $2 . 5 1 \pm 0 . 3 8$ | $2 . 8 7 \pm 0 . 3 7$ | $1 2 . 9 4 \pm 2 . 0 5$ |
| GKS-SE | $1 1 . 1 8 \pm 1 . 0 2$ | $8 . 1 1 \pm 1 . 6 8$ | $9 . 5 8 \pm 1 . 6 9$ | $1 4 . 4 9 \pm 2 . 4 5$ |
| GKS-AE | $7 . 4 6 \pm 0 . 8 1$ | $2 . 4 1 \pm 0 . 3 5$ | $2 . 4 5 \pm 0 . 3 4$ | $1 2 . 0 8 \pm 1 . 9 2$ |
| GKS-RLS | $8 . 7 1 \pm 0 . 9 1$ | $3 . 0 1 \pm 0 . 2 9$ | $3 . 0 9 \pm 0 . 3 1$ | $1 2 . 5 5 \pm 2 . 0 3$ |
| STG-SGD | $1 1 . 3 6 \pm 1 . 1 1$ | $2 . 7 1 \pm 0 . 4 1$ | $2 . 8 8 \pm 0 . 3 4$ | $1 3 . 3 9 \pm 2 . 0 3$ |
| STG-SE | $1 0 . 4 7 \pm 0 . 8 4$ | $7 . 9 6 \pm 1 . 6 7$ | $9 . 6 2 \pm 2 . 0 3$ | $1 6 . 6 3 \pm 2 . 9 0$ |
| STG-RLS | $6 . 9 2 \pm 0 . 6 1$ | $2 . 9 2 \pm 0 . 3 9$ | $2 . 9 5 \pm 0 . 3 4$ | $1 1 . 9 6 \pm 2 . 1 4$ |
| STG-AE (ours) | $\underline { { 6 . 3 2 \pm 0 . 4 9 } }$ | $1 . 9 1 \pm 0 . 3 7$ | $2 . 0 3 \pm 0 . 3 6$ |  |
| STS-AE (ours) | $\mathbf { 6 . 1 6 \pm 0 . 4 7 }$ | $\mathbf { \overline { { 1 . 8 2 \pm 0 . 3 4 } } }$ | $\mathbf { 1 . 9 4 \pm 0 . 3 8 }$ | $1 1 . 4 2 \pm 2 . 3 1$ $\mathbf { 1 1 . 1 3 \pm 2 . 0 5 }$ |

**Greedy Kalman Information-Gain Selection (GKS):** This is an external design-selection baseline [61] that sequentially selects the n samples that maximize the one-step information gain. Starting from the a priori precision $\tilde { M = \mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } }$ , at each of the n picks it selects the candidate that maximizes the leverage score $\pmb { x } _ { i } ^ { \top } \pmb { M } ^ { - 1 } \pmb { x } _ { i }$ (in the non-linear setting, the Jacobian row $\pmb { g } ( \pmb { x } _ { i } , \hat { \pmb { \beta } } _ { * } )$ replaces $\scriptstyle { \boldsymbol { x } } _ { i } )$ , increments $n _ { k }$ at that index, and updates $M ^ { - 1 }$ through a rank-one Sherman–Morrison update. Unlike our convex D-optimal designs (STG, STS), this greedy sensor-selection heuristic comes with no optimality guarantee, and thus isolates the benefit of the proposed design criterion.

• **Adam Selection (ADM):** This selection method performs projected gradient ascent to solve Prob. (9) using the Adam optimizer [34]. At each Adam iteration t, the method forms the gradient of the objective in Eq. (9a) with respect to the i-th design variable as

$$
g _ { k } ^ { t , i } = \frac { n _ { k } } { \sigma ^ { 2 } } \pmb { x } _ { i } ^ { \top } \pmb { M } ( \pmb { \pi } _ { k } ^ { t } ) ^ { - 1 } \pmb { x } _ { i } ,\tag{141}
$$

where $\begin{array} { r } { \pmb { M } ( \pmb { \pi } _ { k } ) = \frac { n _ { k } } { \sigma ^ { 2 } } \pmb { B } ( \pmb { \pi } _ { k } ) + \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - } } ^ { - 1 } } \end{array}$ from Eq. (9a). The iterate $\pi _ { k } ^ { t }$ is then updated using an Adam ascent step followed by projection onto the feasible simplex, and this procedure is repeated until convergence.

• **Random Selection (RND):** This selection method refers to random selection, which randomly selects n feature vectors from the candidates to construct the design matrix at each stage. The procedure is similar to the “balls-and-bins” method, by initializing the selection vector $\pmb { n } _ { k } \in \mathbb { N } ^ { p }$ with zero elements, selecting an index uniformly at random, and incrementing the corresponding entry by 1. After repeating this n times, the selection vector is determined.

## L.4.2 Model Estimation

We also consider the following model estimation policies:

![](images/page_40_chart_0.jpg)

(a) ResNet: STS

![](images/page_40_chart_2.jpg)

(b) ResNet: STG

![](images/page_40_chart_4.jpg)

![](images/page_40_chart_5.jpg)

![](images/page_40_chart_6.jpg)

(c) ResNet: ADM

![](images/page_40_chart_8.jpg)

![](images/page_40_chart_9.jpg)

(d) ResNet: GKS

![](images/page_40_chart_11.jpg)

(f) CNN: STS

(g) CNN: STG

(h) CNN: ADM

(e) ResNet: RND

![](images/page_40_chart_16.jpg)

![](images/page_40_chart_17.jpg)

(i) CNN: GKS

(j) CNN: RND

![](images/page_40_chart_20.jpg)

![](images/page_40_chart_21.jpg)

(k) MLP: STS

(l) MLP: STG

![](images/page_40_chart_24.jpg)

![](images/page_40_chart_25.jpg)

![](images/page_40_chart_26.jpg)

![](images/page_40_chart_27.jpg)

![](images/page_40_chart_28.jpg)

(p) Linear: STS

(q) Linear: STG

(m) MLP: ADM

(n) MLP: GKS

(o) MLP: RND

![](images/page_40_chart_34.jpg)

(r) Linear: ADM

![](images/page_40_chart_36.jpg)

(s) Linear: GKS

![](images/page_40_chart_38.jpg)

(t) Linear: RND

Figure 6: Estimation error between the estimation $\hat { \beta } _ { * }$ and the true mean fixed-point $\beta _ { * }$ for the AE methods on the synthetic dataset, across four model architectures (rows, top to bottom: ResNet, CNN, MLP, Linear) and five AE methods (columns, left to right: STS-AE, STG-AE, ADM-AE, GKS-AE, RND-AE). Shaded regions represent ±1 standard deviation from the mean.

• **Adaptive Estimation (AE):** This estimation method refers to estimating the full posterior via Kalman filter and EKF equations in the linear and non-linear settings in Eqs. (5)–(6) and (122a)–(122b) respectively, for both the model $\hat { \beta } _ { k | k }$ and the covariance $\Sigma _ { \xi _ { k | k } }$ <sup>at</sup> each stage. In adaptive estimation, we assume by default that the mean fixed point $\beta _ { * }$ in Eq. (3) is unknown, and therefore use the estimator in Eq. (8); we also consider a sub-case in which the mean fixed point is assumed to be known, denoted by K.

• **Forgetting-factor Recursive Least Squares Estimation (RLS):** This is an external recursiveestimation baseline [43] that tracks the drifting model using a classic exponential forgetting factor $\gamma \in ( 0 , 1 ]$ . Its measurement update coincides with the (E)KF update in Eq. (5), but its time update models the parameters as a plain random walk with multiplicative covariance inflation,

$$
\begin{array} { r } { \hat { \pmb { \beta } } _ { k | k - 1 } = \hat { \pmb { \beta } } _ { k - 1 | k - 1 } , \qquad \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } = \frac { 1 } { \gamma }   \pmb { \Sigma } _ { \pmb { \xi } _ { k - 1 | k - 1 } } , } \end{array}\tag{142}
$$

rather than the mean-reverting dynamics of Eq. (3). It therefore discounts past observations geometrically and does not use the mean fixed-point $\beta _ { * }$ . We set $\gamma = 0 . 9 8$

• **Static Estimation (SE):** This estimation method refers to estimating the model using priors [12] and the design matrix $X _ { k }$ along with the collected labels $\pmb { y } _ { k }$ at each stage, using Eq. (32).

• **Stochastic Gradient Descent Estimation (SGD):** This estimation method employs a standard stochastic gradient descent (SGD) update [59] for the model estimation. Given the design matrix $\boldsymbol { X } _ { k } \stackrel { \sim } { \in } \mathbb { R } ^ { n \times d }$ and the observations $\pmb { y } _ { k } \in \mathbb { R } ^ { n }$ at stage k, the empirical squared loss is:

$$
\mathcal { L } _ { k } ( \pmb { \beta } ) = \frac { 1 } { 2 n } \left\| \pmb { y } _ { k } - \pmb { X } _ { k } \pmb { \beta } \right\| _ { 2 } ^ { 2 } .\tag{143}
$$

The method updates the model estimation at each stage via the SGD step:

$$
\hat { \boldsymbol { \beta } } _ { k | k } = \hat { \boldsymbol { \beta } } _ { k - 1 | k - 1 } - \eta _ { k } \nabla \mathcal { L } _ { k } ( \hat { \boldsymbol { \beta } } _ { k - 1 | k - 1 } ) ,\tag{144}
$$

![](images/page_41_chart_0.jpg)

(a) STS-AE: Linear

![](images/page_41_chart_2.jpg)

(b) STS-AE: ResNet

![](images/page_41_chart_4.jpg)

(c) STS-AE: CNN

![](images/page_41_chart_6.jpg)

(d) STS-AE: MLP

![](images/page_41_chart_8.jpg)

(e) STG-AE: Linear

![](images/page_41_chart_10.jpg)

(f) STG-AE: ResNet

![](images/page_41_chart_12.jpg)

![](images/page_41_chart_13.jpg)

![](images/page_41_chart_14.jpg)

(i) ADM-AE: Linear

(h) STG-AE: MLP

(g) STG-AE: CNN

![](images/page_41_chart_18.jpg)

(j) ADM-AE: ResNet

![](images/page_41_chart_20.jpg)

![](images/page_41_chart_21.jpg)

(k) ADM-AE: CNN

![](images/page_41_chart_23.jpg)

(l) ADM-AE: MLP

![](images/page_41_chart_25.jpg)

(m) GKS-AE: Linear

(n) GKS-AE: ResNet

![](images/page_41_chart_28.jpg)

![](images/page_41_chart_29.jpg)

(o) GKS-AE: CNN

![](images/page_41_chart_31.jpg)

(q) RND-AE: Linear

(p) GKS-AE: MLP

![](images/page_41_chart_34.jpg)

(r) RND-AE: ResNet

![](images/page_41_chart_36.jpg)

(s) RND-AE: CNN

![](images/page_41_chart_38.jpg)

(t) RND-AE: MLP

Figure 7: Unknown vs. known $\beta _ { * }$ test RMSE comparisons across the five AE methods on the synthetic dataset; lower is better. Rows (top to bottom) correspond to the five AE methods: STS-AE, STG-AE, ADM-AE, GKS-AE, RND-AE. Columns (left to right) correspond to the four model architectures: Linear, ResNet, CNN, MLP. Shaded regions represent ±1 standard deviation from the mean.

until convergence, where the gradient is $\begin{array} { r } { \nabla \mathcal { L } _ { k } ( \hat { \boldsymbol { \beta } } _ { k - 1 | k - 1 } ) = - \frac { 1 } { n } \boldsymbol { X } _ { k } ^ { \top } \left( \boldsymbol { \mathbf { y } } _ { k } - \boldsymbol { X } _ { k } \hat { \boldsymbol { \beta } } _ { k - 1 | k - 1 } \right) } \end{array}$ and $\eta _ { k } > 0$ is the learning rate. We run at most 200 epochs per stage, stopping early once the relative change in the loss (or the gradient norm) falls below $1 0 ^ { \underline { { \sim } } 6 }$

## L.5 Performance Metrics

We evaluate the quality of each method (i.e., a combined design selection and estimation process) using the following metrics. In order to display the per-stage metrics into a single number per experiment in Table 2, we take the average over the number of stages T in Table 1.

**Test RMSE.** In both synthetic and real data scenarios, over the test set, we measure the root mean square error (RMSE) between the collected test labels and predicted labels. In particular, at each stage, we collect labels for the test set as:

$$
\begin{array} { r } { \pmb { y } _ { k } ^ { \mathrm { t e s t } } = f ( \pmb { X } _ { k } ^ { \mathrm { t e s t } } , \pmb { \beta } _ { k } ) + \pmb { \epsilon } _ { k } , \quad \pmb { \epsilon } _ { k } \sim \mathcal { N } ( \mathbf { 0 } , \sigma ^ { 2 } \mathbf { I } ) , } \end{array}\tag{145}
$$

![](images/page_42_chart_0.jpg)

![](images/page_42_chart_1.jpg)

(a) STS-AE: Linear

(b) STS-AE: ResNet

![](images/page_42_chart_4.jpg)

(c) STS-AE: CNN

![](images/page_42_chart_6.jpg)

![](images/page_42_chart_7.jpg)

(e) STG-AE: Linear

(d) STS-AE: MLP

![](images/page_42_chart_10.jpg)

(f) STG-AE: ResNet

![](images/page_42_chart_12.jpg)

(g) STG-AE: CNN

![](images/page_42_chart_14.jpg)

(h) STG-AE: MLP

![](images/page_42_chart_16.jpg)

(i) ADM-AE: Linear

![](images/page_42_chart_18.jpg)

(j) ADM-AE: ResNet

![](images/page_42_chart_20.jpg)

![](images/page_42_chart_21.jpg)

(k) ADM-AE: CNN

![](images/page_42_chart_23.jpg)

![](images/page_42_chart_24.jpg)

(m) GKS-AE: Linear

(n) GKS-AE: ResNet

(l) ADM-AE: MLP

![](images/page_42_chart_28.jpg)

![](images/page_42_chart_29.jpg)

![](images/page_42_chart_30.jpg)

(q) RND-AE: Linear

(o) GKS-AE: CNN

(p) GKS-AE: MLP

![](images/page_42_chart_34.jpg)

(r) RND-AE: ResNet

![](images/page_42_chart_36.jpg)

(s) RND-AE: CNN

![](images/page_42_chart_38.jpg)

(t) RND-AE: MLP

Figure 8: Unknown vs. known $\beta _ { * }$ model error comparisons across the five AE methods on the synthetic dataset; lower is better. Rows (top to bottom) correspond to the five AE methods: STS-AE, STG-AE, ADM-AE, GKS-AE, RND-AE. Columns (left to right) correspond to the four model architectures: Linear, ResNet, CNN, MLP. Shaded regions represent ±1 standard deviation from the mean.

where $f ( { \pmb X } , \beta ) = { \pmb X } \beta$ in the linear setting and $f = h$ in the non-linear setting. Predictions are computed as $\boldsymbol { y } _ { k } ^ { \mathrm { p r e d } } = f ( \boldsymbol { X } _ { k } ^ { \mathrm { t e s t } } , \hat { \boldsymbol { \beta } } _ { k | k } )$ . Then, we measure the test RMSE as:

$$
\begin{aligned}\operatorname{Test} \operatorname{RMSE}_{k} &= \sqrt{\frac{1}{n} \sum_{i=1}^{n}\left(y_{i k}^{\operatorname{test}}-y_{i k}^{\operatorname{pred}}\right)^{2}} \\&= \sqrt{\frac{1}{n}\left\|\boldsymbol{y}_{k}^{\operatorname{test}}-\boldsymbol{y}_{k}^{\operatorname{pred}}\right\|_{2}^{2}} .\end{aligned}\tag{146}
$$

To report the average measurement per experiment, we discard the first τ stages as a warm-up (burn-in) period, where $\tau = \lfloor 0 . 1   T \rfloor$ corresponds to 10% of the total number of stages, and average the per-stage test RMSE over the remaining $T - \tau$ stages. Specifically, the mean test RMSE per experiment is:

$$
\overline { { \operatorname { T e s t } \operatorname { R M S E } } } = \frac { 1 } { T - \tau } \sum _ { k = \tau + 1 } ^ { T } \operatorname { T e s t } \operatorname { R M S E } _ { k } .\tag{147}
$$

Table 8: Test RMSE on synthetic and real datasets, comparing each -AE method (unknown $\beta _ { * } )$ with its -K variant (known $\beta _ { * } )$ for the Linear, ResNet, CNN, and MLP models. Bold indicates the best result per model and underline the second-best. The -AE values are reproduced from Table 2. Mean ± std reported over 100 trials with different random seeds.

<table><tr><td>Model</td><td>Method</td><td>Beijing PM2.5</td><td>S&amp;P 500</td><td>Bike Sharing</td><td>Cal. Housing</td><td>AT&amp;T Downlink</td><td>AT&amp;T Uplink</td><td>Synthetic</td></tr><tr><td rowspan="11">ILIinear</td><td>RND-AE</td><td> $1 4 2 . 5 3 \pm 0 . 5 0$ </td><td> $2 . 7 1 \pm 0 . 7 3$ </td><td> $2 6 7 . 7 0 \pm 1 . 0 0$ </td><td> $3 . 7 2 \pm 0 . 0 1$ </td><td> $1 4 6 . 3 0 \pm 1 . 6 9$ </td><td> $2 0 . 7 7 \pm 0 . 9 5$ </td><td> $3 . 2 0 \pm 0 . 0 5$ </td></tr><tr><td>RND-AE-K</td><td> $1 4 2 . 3 9 \pm 0 . 5 2$ </td><td> $2 . 6 8 \pm 0 . 6 1$ </td><td> $2 6 5 . 9 5 \pm 1 . 0 7$ </td><td> $3 . 6 6 \pm 0 . 0 2$ </td><td> $1 4 2 . 1 2 \pm 1 . 5 9$ </td><td> $2 0 . 6 4 \pm 0 . 8 3$ </td><td> $3 . 1 6 \pm 0 . 0 6$ </td></tr><tr><td>ADM-AE</td><td> $1 4 1 . 4 6 \pm 0 . 7 0$ </td><td> $1 . 7 9 \pm 0 . 5 7$ </td><td> $2 6 5 . 4 0 \pm 0 . 3 1$ </td><td> $3 . 7 0 \pm 0 . 0 2$ </td><td> $1 4 2 . 3 4 \pm 1 . 0 9$ </td><td> $1 2 . 1 7 \pm 0 . 5 8$ </td><td> $2 . 7 4 \pm 0 . 0 8$ </td></tr><tr><td>ADM-AE-K</td><td> $1 4 1 . 0 1 \pm 0 . 4 6$ </td><td>1.74 ± 0.51</td><td> $2 6 1 . 4 0 \pm 0 . 3 8$ </td><td>3.48 ± 0.01</td><td>138.98 ± 0.92</td><td>11.19 ± 0.53</td><td> $2 . 6 6 \pm 0 . 0 6$ </td></tr><tr><td>GKS-AE</td><td> $1 4 1 . 6 5 \pm 0 . 5 2$ </td><td> $1 . 8 8 \pm 0 . 5 5$ </td><td> $2 6 3 . 0 1 \pm 0 . 4 1$ </td><td> $3 . 7 1 \pm 0 . 0 2$ </td><td> $1 4 3 . 5 1 \pm 1 . 1 4$ </td><td> $1 5 . 6 7 \pm 0 . 9 3$ </td><td>2.79 ± 0.09</td></tr><tr><td>GKS-AE-K</td><td> $1 4 1 . 2 1 \pm 0 . 5 3$ </td><td> $1 . 8 5 \pm 0 . 5 3$ </td><td> $2 6 1 . 8 6 \pm 0 . 4 0$ </td><td> $3 . 6 2 \pm 0 . 0 2$ </td><td> $1 3 9 . 1 8 \pm 1 . 0 8$ </td><td> $1 4 . 8 8 \pm 0 . 8 7$ </td><td> $2 . 6 8 \pm 0 . 0 8$ </td></tr><tr><td>STG-AE (ours)</td><td> $1 3 8 . 6 1 \pm 0 . 6 0$ </td><td>1.68 ± 0.51</td><td> $2 5 2 . 9 7 \pm 0 . 3 9$ </td><td> $3 . 6 6 \pm 0 . 0 1$ </td><td> $1 3 8 . 9 7 \pm 0 . 8 5$ </td><td> $1 1 . 1 0 \pm 0 . 8 1$ </td><td>2.66 ± 0.08</td></tr><tr><td>STG-AE-K (ours)</td><td> $1 3 8 . 5 0 \pm 0 . 4 1$ </td><td> $\mathbf { \bar { 1 . 6 5 } \pm 0 . 5 2 }$ </td><td> $2 5 0 . 3 1 \pm 0 . 3 4$ </td><td> $\mathbf { 3 . 3 2 \pm 0 . 0 2 }$ </td><td> $1 3 5 . 7 8 \pm 0 . 9 0$ </td><td> $1 0 . 8 8 \pm 0 . 6 9$ </td><td> $2 . 6 2 \pm 0 . 0 7$ </td></tr><tr><td>STS-AE (ours)</td><td> $1 3 3 . 8 2 \pm 0 . 6 3$ </td><td> $1 . 7 5 \pm 0 . 5 3$ </td><td> $2 4 4 . 1 8 \pm 0 . 3 1$ </td><td> $3 . 6 8 \pm 0 . 0 1$ </td><td> $\underline { { 1 3 2 . 7 8 \pm 0 . 9 0 } }$ </td><td> $\underline { { 1 0 . 5 1 \pm 0 . 7 8 } }$ </td><td> $2 . 5 6 \pm 0 . 0 6$ </td></tr><tr><td>STS-AE-K (ours)</td><td> $\mathbf { 1 3 3 . 1 4 \pm 0 . 5 5 }$ </td><td> $1 . 7 1 \pm 0 . 4 9$ </td><td> $\mathbf { 2 4 2 . 7 0 \pm 0 . 2 5 }$ </td><td> $\underline { { 3 . 3 8 \pm 0 . 0 1 } }$ </td><td> $\mathbf { 1 2 9 . 8 3 \pm 0 . 8 7 }$ </td><td> $\mathbf { 1 0 . 3 9 \pm 0 . 7 1 }$ </td><td> $\mathbf { \overline { { 2 . 5 1 \pm 0 . 0 4 } } }$ </td></tr><tr><td>RND-AE RND-AE-K</td><td> $9 9 . 2 4 \pm 0 . 3 9$ </td><td> $0 . 7 6 \pm 0 . 0 3$ </td><td> $1 8 0 . 0 1 \pm 0 . 3 5$ </td><td> $1 . 3 2 \pm 0 . 1 5$ </td><td> $1 3 1 . 5 1 \pm 0 . 3 3$ </td><td> $7 . 6 6 \pm 0 . 2 7$ </td><td> $1 . 2 9 \pm 0 . 1 0$ </td></tr><tr><td rowspan="11">ReNet</td><td></td><td> $9 7 . 2 6 \pm 0 . 4 6$ </td><td> $0 . 7 1 \pm 0 . 0 2$ </td><td> $1 7 7 . 9 1 \pm 0 . 3 2$ </td><td> $1 . 2 6 \pm 0 . 1 1$ </td><td> $1 2 8 . 1 4 \pm 0 . 3 5$ </td><td> $7 . 5 1 \pm 0 . 2 4$ </td><td> $1 . 2 1 \pm 0 . 0 9$ </td></tr><tr><td>ADM-AE</td><td> $9 6 . 3 1 \pm 0 . 3 2$ </td><td> $0 . 7 5 \pm 0 . 0 2$ </td><td> $1 7 7 . 8 8 \pm 0 . 3 4$ </td><td> $1 . 2 3 \pm 0 . 1 2$ </td><td> $1 2 7 . 4 4 \pm 0 . 4 1$ </td><td> $6 . 8 6 \pm 0 . 2 3$ </td><td> $1 . 2 9 \pm 0 . 0 9$ </td></tr><tr><td>ADM-AE-K</td><td> $9 5 . 2 8 \pm 0 . 3 6$ </td><td> $0 . 6 9 \pm 0 . 0 2$ </td><td> $1 7 3 . 4 9 \pm 0 . 3 1$ </td><td> $1 . 2 1 \pm 0 . 1 0$ </td><td> $1 2 3 . 6 3 \pm 0 . 3 5$ </td><td> $6 . 6 8 \pm 0 . 2 4$ </td><td> $1 . 1 8 \pm 0 . 0 9$ </td></tr><tr><td>GKS-AE</td><td> $9 4 . 8 9 \pm 1 . 3 8$ </td><td> $0 . 8 1 \pm 0 . 0 5$ </td><td> $1 7 9 . 9 3 \pm 0 . 6 2$ </td><td> $1 . 2 9 \pm 0 . 1 9$ </td><td> $1 2 9 . 4 5 \pm 0 . 5 5$ </td><td> $1 0 . 9 5 \pm 0 . 8 6$ </td><td> $1 . 1 1 \pm 0 . 1 2$ </td></tr><tr><td>GKS-AE-K</td><td> $9 3 . 1 2 \pm 1 . 3 1$ </td><td> $0 . 7 8 \pm 0 . 0 5$ </td><td> $1 7 6 . 9 8 \pm 0 . 5 9$ </td><td> $1 . 2 1 \pm 0 . 2 0$ </td><td> $1 2 6 . 3 9 \pm 0 . 5 1$ </td><td> $1 0 . 2 4 \pm 0 . 7 1$ </td><td> $1 . 0 6 \pm 0 . 1 1$ </td></tr><tr><td>STG-AE (ours)</td><td> $9 2 . 2 2 \pm 0 . 3 8$ </td><td> $0 . 6 7 \pm 0 . 0 3$ </td><td> $1 7 4 . 8 1 \pm 0 . 2 7$ </td><td> $1 . 2 4 \pm 0 . 1 7$ </td><td></td><td></td><td></td></tr><tr><td>STG-AE-K (ours)</td><td> $9 1 . 4 8 \pm 0 . 2 0$ </td><td> $0 . 6 3 \pm 0 . 0 2$ </td><td>171.48 ± 0.28</td><td> $\underline { { 1 . 1 8 \pm 0 . 1 8 } }$ </td><td> $1 2 3 . 3 2 \pm 0 . 2 9$   $\underline { { 1 2 1 . 6 1 \pm 0 . 3 0 } }$ </td><td> $6 . 7 4 \pm 0 . 3 2$   $6 . 6 3 \pm 0 . 3 1$ </td><td> $0 . 9 8 \pm 0 . 0 7$   $0 . 9 5 \pm 0 . 0 6$ </td></tr><tr><td>STS-AE (ours)</td><td> $\underline { { 8 7 . 2 8 \pm 0 . 3 2 } }$ </td><td> $0 . 6 0 \pm 0 . 0 4$ </td><td> $1 7 7 . 8 8 \pm 0 . 3 3$ </td><td> $\overline { { 1 . 1 9 \pm 0 . 1 6 } }$ </td><td> $1 2 2 . 4 3 \pm 0 . 3 5$ </td><td> $\underline { { 6 . 6 0 \pm 0 . 3 4 } }$ </td><td> $\underline { { 0 . 8 9 \pm 0 . 0 8 } }$ </td></tr><tr><td>STS-AE-K (ours)</td><td> $\mathbf { 8 6 . 5 8 \pm 0 . 3 1 }$ </td><td> $\mathbf { 0 . 5 7 \pm 0 . 0 3 }$ </td><td> $\underline { { 1 7 2 . 6 3 \pm 0 . 2 8 } }$ </td><td> $\mathbf { 1 . 1 5 \pm 0 . 1 5 }$ </td><td> $\mathbf { 1 2 0 . 5 1 \pm 0 . 3 2 }$ </td><td> $\mathbf { 6 . 5 6 \pm 0 . 3 2 }$ </td><td> $\mathbf { 0 . 8 6 \pm 0 . 0 5 }$ </td></tr><tr><td>RND-AE RND-AE-K</td><td> $9 6 . 3 2 \pm 0 . 2 1$ </td><td> $0 . 7 6 \pm 0 . 0 2$ </td><td> $1 8 0 . 9 2 \pm 0 . 1 9$ </td><td> $1 . 3 2 \pm 0 . 1 0$ </td><td> $1 3 1 . 4 6 \pm 0 . 3 0$ </td><td> $7 . 7 9 \pm 0 . 2 7$ </td><td> $1 . 3 9 \pm 0 . 0 7$ </td></tr><tr><td></td><td> $9 4 . 3 6 \pm 0 . 1 8$ </td><td> $0 . 7 3 \pm 0 . 0 1$ </td><td> $1 7 8 . 9 6 \pm 0 . 1 5$ </td><td> $1 . 2 8 \pm 0 . 0 9$ </td><td> $1 2 8 . 8 9 \pm 0 . 2 9$ </td><td> $7 . 1 9 \pm 0 . 2 9$ </td><td> $1 . 3 2 \pm 0 . 0 8$ </td></tr><tr><td rowspan="10">CNN</td><td>ADM-AE</td><td> $9 5 . 2 6 \pm 0 . 2 4$ </td><td> $0 . 7 4 \pm 0 . 0 1$ </td><td> $1 7 9 . 9 6 \pm 0 . 1 6$ </td><td> $1 . 2 5 \pm 0 . 0 9$ </td><td> $1 2 8 . 4 3 \pm 0 . 2 5$ </td><td> $6 . 7 6 \pm 0 . 2 5$ </td><td> $1 . 3 7 \pm 0 . 0 7$ </td></tr><tr><td>ADM-AE-K</td><td> $9 3 . 8 8 \pm 0 . 2 0$ </td><td>0.69 ± 0.01</td><td>175.91 ± 0.13</td><td>1.23 ± 0.08</td><td>126.94 ± 0.26</td><td> $6 . 1 8 \pm 0 . 2 3$ </td><td> $1 . 3 2 \pm 0 . 0 6$ </td></tr><tr><td>GKS-AE</td><td>95.31 ± 0.22</td><td> $0 . 7 3 \pm 0 . 0 3$ </td><td>178.92 ± 0.18</td><td> $1 . 2 6 \pm 0 . 1 5$ </td><td> $\overset { \frown } { 1 2 8 . 4 5 } \pm \overset { \frown } { 0 . 2 4 }$ </td><td>6.89 ± 0.28</td><td>1.38 ± 0.08</td></tr><tr><td>GKS-AE-K</td><td> $9 4 . 1 1 \pm 0 . 2 0$ </td><td> $0 . 6 9 \pm 0 . 0 2$ </td><td> $1 7 5 . 5 8 \pm 0 . 1 5$ </td><td> $1 . 2 3 \pm 0 . 1 1$ </td><td> $1 2 5 . 8 4 \pm 0 . 2 1$ </td><td> $6 . 0 2 \pm 0 . 2 5$ </td><td> $\underline { { 1 . 3 1 \pm 0 . 0 7 } }$ </td></tr><tr><td>STG-AE (ours)</td><td>93.23 ± 0.17</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>STG-AE-K (ours)</td><td></td><td> $0 . 6 6 \pm 0 . 0 4$ </td><td> $1 7 7 . 9 3 \pm 0 . 1 5$ </td><td> $1 . 2 0 \pm 0 . 1 2$ </td><td> $1 2 3 . 4 7 \pm 0 . 2 6$ </td><td> $5 . 8 6 \pm 0 . 2 2$ </td><td> $1 . 3 9 \pm 0 . 1 2$ </td></tr><tr><td>STS-AE (ours)</td><td> $9 1 . 4 2 \pm 0 . 1 8$ </td><td>0.61 ± 0.02</td><td> $1 7 4 . 8 5 \pm 0 . 1 1$ </td><td>1.15 ± 0.08</td><td> $\underline { { 1 2 0 . 9 2 \pm 0 . 3 2 } }$ </td><td>5.80 ± 0.21</td><td>1.31 ± 0.07</td></tr><tr><td>STS-AE-K (ours)</td><td> $\underline { { 8 8 . 2 3 \pm 0 . 1 3 } }$   $\mathbf { \overline { { 8 6 . 4 8 \pm 0 . 1 3 } } }$ </td><td> $\overline { { 0 . 6 2 \pm 0 . 0 4 } }$ </td><td> $1 7 3 . 9 3 \pm 0 . 1 7$ </td><td> $1 . 2 4 \pm 0 . 1 0$ </td><td> $\overline { { 1 2 1 . 3 9 \pm 0 . 2 7 } }$ </td><td> $\underline { { 5 . 7 8 \pm 0 . 2 6 } }$ </td><td> $\overline { { 1 . 3 5 \pm 0 . 1 0 } }$ </td></tr><tr><td>RND-AE</td><td></td><td> $\mathbf { 0 . 5 9 \pm 0 . 0 1 }$ </td><td> $\mathbf { 1 7 0 . 7 4 \pm 0 . 3 1 }$ </td><td> $\underline { { 1 . 1 9 \pm 0 . 0 9 } }$ </td><td> $\mathbf { 1 1 9 . 4 7 \pm 0 . 2 8 }$ </td><td> $\mathbf { 5 . 7 1 \pm 0 . 2 4 }$ </td><td> $\mathbf { 1 . 3 0 \pm 0 . 0 6 }$ </td></tr><tr><td>RND-AE-K</td><td> $9 5 . 7 0 \pm 0 . 6 5$   $9 3 . 4 9 \pm 0 . 6 6$ </td><td>0.78 ± 0.03</td><td> $1 8 0 . 8 0 \pm 0 . 2 6$ </td><td> $1 . 3 5 \pm 0 . 1 2$ </td><td> $1 2 8 . 3 6 \pm 0 . 3 5$ </td><td> $9 . 7 4 \pm 0 . 3 4$ </td><td> $3 . 8 6 \pm 0 . 6 2$ </td></tr><tr><td rowspan="10">MP</td><td></td><td></td><td> $0 . 7 5 \pm 0 . 0 2$ </td><td> $1 7 7 . 8 3 \pm 0 . 2 9$ </td><td> $1 . 3 1 \pm 0 . 1 1$ </td><td> $1 2 6 . 6 5 \pm 0 . 3 4$ </td><td> $9 . 1 8 \pm 0 . 3 2$ </td><td> $3 . 8 0 \pm 0 . 6 0$ </td></tr><tr><td>ADM-AE</td><td> $9 3 . 6 5 \pm 0 . 7 6$ </td><td> $0 . 7 5 \pm 0 . 0 2$ </td><td> $1 7 9 . 9 9 \pm 0 . 3 2$ </td><td> $1 . 3 4 \pm 0 . 1 1$ </td><td> $1 2 7 . 4 6 \pm 0 . 3 1$ </td><td> $7 . 9 5 \pm 0 . 4 1$ </td><td> $3 . 6 1 \pm 0 . 5 5$ </td></tr><tr><td>ADM-AE-K</td><td> $9 2 . 8 5 \pm 0 . 7 3$ </td><td> $0 . 7 1 \pm 0 . 0 2$ </td><td> $1 7 6 . 7 4 \pm 0 . 3 0$ </td><td> $1 . 2 8 \pm 0 . 1 3$ </td><td> $1 2 5 . 1 9 \pm 0 . 2 8$ </td><td> $7 . 9 1 \pm 0 . 3 8$ </td><td> $3 . 5 9 \pm 0 . 5 3$ </td></tr><tr><td>GKS-AE</td><td> $9 3 . 8 8 \pm 0 . 8 9$ </td><td> $0 . 8 1 \pm 0 . 0 8$ </td><td> $1 7 9 . 8 5 \pm 0 . 3 0$ </td><td> $1 . 3 4 \pm 0 . 1 1$ </td><td> $1 2 8 . 1 0 \pm 0 . 3 5$ </td><td> $8 . 4 6 \pm 0 . 3 5$ </td><td> $3 . 5 9 \pm 0 . 5 4$ </td></tr><tr><td>GKS-AE-K</td><td> $9 1 . 7 4 \pm 0 . 8 5$ </td><td> $0 . 7 7 \pm 0 . 0 8$ </td><td> $1 7 5 . 9 4 \pm 0 . 2 6$ </td><td> $1 . 2 9 \pm 0 . 1 0$ </td><td> $1 2 6 . 8 5 \pm 0 . 3 1$ </td><td> $8 . 3 1 \pm 0 . 3 4$ </td><td> $3 . 5 1 \pm 0 . 5 2$ </td></tr><tr><td>STG-AE (ours)</td><td> $9 1 . 6 5 \pm 0 . 8 6$ </td><td> $0 . 6 9 \pm 0 . 0 2$ </td><td> $1 7 7 . 9 7 \pm 0 . 3 2$ </td><td> $1 . 2 8 \pm 0 . 1 2$ </td><td> $1 2 4 . 2 9 \pm 0 . 3 4$ </td><td> $8 . 2 1 \pm 0 . 3 3$ </td><td> $2 . 9 8 \pm 0 . 6 5$ </td></tr><tr><td>STG-AE-K (ours)</td><td> $9 0 . 8 8 \pm 0 . 8 1$ </td><td> $\mathbf { 0 . 6 5 \pm 0 . 0 1 }$ </td><td> $\underline { { 1 7 4 . 4 8 \pm 0 . 2 8 } }$ </td><td> $\mathbf { 1 . 2 4 \pm 0 . 0 9 }$ </td><td> $1 2 2 . 6 7 \pm 0 . 3 2$ </td><td> $8 . 0 9 \pm 0 . 3 2$ </td><td> $2 . 9 4 \pm 0 . 6 3$ </td></tr><tr><td>STS-AE (ours)</td><td> $\underline { { 8 9 . 7 0 \pm 0 . 6 8 } }$ </td><td> $0 . 7 2 \pm 0 . 0 3$ </td><td> $\overline { { 1 7 4 . 9 9 \pm 0 . 3 3 } }$ </td><td> $1 . 3 1 \pm 0 . 1 6$ </td><td> $\underline { { 1 2 1 . 4 5 \pm 0 . 2 9 } }$ </td><td> $\underline { { 7 . 9 0 \pm 0 . 2 9 } }$ </td><td> $2 . 6 3 \pm 0 . 5 7$ </td></tr><tr><td>STS-AE-K (ours)</td><td> $\mathbf { \bar { 8 8 . 3 7 } \pm 0 . 6 9 }$ </td><td> $\underline { { 0 . 6 8 \pm 0 . 0 1 } }$ </td><td> $\mathbf { 1 7 2 . 7 1 \pm 0 . 2 8 }$ </td><td> $\underline { { 1 . 2 7 \pm 0 . 1 1 } }$ </td><td> $\mathbf { 1 1 8 . 9 2 \pm 0 . 2 8 }$ </td><td> $\mathbf { \bar { 7 } . 8 4 \pm 0 . 2 9 }$ </td><td> $\mathbf { \overline { { 2 . 5 6 \pm 0 . 5 3 } } }$ </td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

Note that, as test labels are available in both synthetic and real data scenarios, we report this metric for all experiments.

**Model Error.** In synthetic experiments, where the true model $\beta _ { k }$ is available, we measure the model error at each stage k with the Euclidean distance between the true model $\beta _ { k }$ and the estimator $\hat { \beta } _ { k | k }$ . In particular:

$$
\mathbf { M o d e l \: E r r o r } _ { k } = \left\| { \pmb \beta } _ { k } - { \hat { \pmb \beta } } _ { k | k } \right\| _ { 2 } .\tag{148}
$$

In the non-linear setting, we instead evaluate the discrepancy through the model outputs over the test set:

$$
\mathrm { M o d e l \: E r r o r } _ { k } = \left\| h ( \boldsymbol { X } _ { k } ^ { \mathrm { t e s t } } , \boldsymbol { \beta } _ { k } ) - h ( \boldsymbol { X } _ { k } ^ { \mathrm { t e s t } } , \hat { \boldsymbol { \beta } } _ { k | k } ) \right\| _ { 2 } .\tag{149}
$$

The mean model error per experiment is:

$$
\overline { { \mathbf { M o d e l \: E r r o r } } } = \frac { 1 } { T - \tau } \sum _ { k = \tau + 1 } ^ { T } \mathbf { M o d e l \: E r r o r } _ { k } ,\tag{150}
$$

where $T$ is the number of stages from Table 1. Note that we report this for synthetic experiments only, as we do not have such a true model $\beta _ { k }$ in the real data scenarios.

**Objective Value.** Lastly, for the linear model utilized in synthetic sub-scenarios in App. L.7, we use the objective value at each stage. From Prob. (64), the objective formula for the stage-wise optimal

Table 9: Average per-stage wall-clock time (seconds) of each design-selection method, reported per dataset and model architecture, averaged over estimation variants, stages, and 100 seeds.

| Model | Method | Beijing PM2.5 | S&amp;P 500 | Bike Sharing | Cal. Housing | AT&amp;T Downlink | AT&amp;T Uplink | Synthetic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear | STG STS GKS ADM RND | 00000.....000006008002302 ±±±±± 00000.....000000000061393 | 00000.....000004006024291 ±±±±± 00000.....000000000041192 | 00000.....000006007042381 ±±±±± 00000.....000000000051392 | 00000.....000009008025402 ±±±±± 00000.....000000000051393 | 00000.....000008105033291 ±±±±± 00000.....000000002063393 | 00000.....000006004097241 ±±±±± 00000.....000001003002373 | 00000.....600108201093972 ±±±±± 00000.....000002000015471 |
| ResNet | STG STS GKS ADM RND | 12000.....291218634100029 ±±±±± 03000.....010006656530757 | 11000.....361112713100905 ±±±±± 02000.....010009767650842 | 10000.....251219122106525 ±±±±± 00000.....130004457509745 | 18000.....571219055300472 ±±±±± 06000.....150004988830580 | 11000.....281219953200320 ±±±±± 01000.....150000096680290 | 12000.....221118938100007 ±±±±± 01000.....110001768570819 | 48000.....673426205800640 ±±±±± 57000.....582220055400246 |
| CNN | STG STS GKS ADM RND | 02000.....721207810910353 ±±±±± 02000.....040008265420919 | 01000.....781105200980491 ±±±±± 02000.....040008787670278 | 00000.....751107529884859 ±±±±± 00000.....170001395450816 | 06000.....981217822010625 ±±±±± 04000.....130001688770202 | 01000.....771207510920710 ±±±±± 01000.....040009375510992 | 02000.....721108017950235 ±±±±± 01000.....110001777690365 | 37000.....031319771600552 ±±±±± 64000.....381113032300291 |
| MLP | STG STS GKS ADM RND | 00000.....530006267630904 ±±±±± 00000.....010003533372445 | 00000.....420008466690750 ±±±±± 00000.....000005454400453 | 00000.....740100372624172 ±±±±± 00000.....040004636360433 | 01000.....500005689610008 ±±±±± 00000.....070005144308389 | 10000.....330004667600931 ±±±±± 00000.....110000133300664 | 00000.....630005167692934 ±±±±± 00000.....010004243392076 | 37000.....651202001800105 ±±±±± 78000.....270003167603302 |

design is:

$$
\mathrm { O b j e c t i v e \; V a l u e } _ { k } = \log \operatorname* { d e t } \left[ \frac { n _ { k } } { \sigma ^ { 2 } } \pmb { B } ( \pmb { \pi } _ { k } ) + \pmb { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \right] ,\tag{151}
$$

where $\pmb { \pi } _ { k } \in [ 0 , 1 ] ^ { p _ { k } }$ is the fractional policy at stage $\begin{array} { r } { k \in \mathbb { N } , \pmb { B } ( \pmb { \pi } ) = \sum _ { i = 1 } ^ { p _ { k } } \pi _ { i } \pmb { x } _ { i } \pmb { x } _ { i } ^ { \top } } \end{array}$ , and $\mathbf { \Sigma } _ { \pmb { \xi } _ { k | k - 1 } } ^ { - 1 } \in$ $\mathbb { R } ^ { d \times d }$ is the inverse of the a priori covariance given by Eq. (61b). The mean objective value per experiment is:

$$
\overline { { \mathrm { O b j e c t i v e ~ V a l u e } } } = \frac { 1 } { T - \tau } \sum _ { k = \tau + 1 } ^ { T } \mathrm { O b j e c t i v e ~ V a l u e } _ { k } .\tag{152}
$$

Note that, for the optimal stationary policy (STS-AE), the DARE implies that, if we start with the steady-state covariance $\overline { { \Sigma _ { \xi } } }$ (Thm. 4), as we do, then the covariance remains at this value, and the objective value in Eq. (151) is constant over time.

## L.6 Computing Infrastructure

All computations were performed on a high-performance computing cluster managed by SLURM. The experiments were run on CPU nodes equipped with dual-socket Intel Xeon E5-2680 v2 processors (40 logical cores, 2.80 GHz) and 100 GB of allocated memory per job. Jobs were submitted via sbatch using single-core execution.

Table 9 reports the average per-stage wall-clock time (in seconds) of each design-selection method on this infrastructure, averaged over all stages, estimation variants, and seeds, and reported separately for each dataset and model architecture. The reported times are dominated by the design-selection step; the model-estimation overhead (AE, RLS, SE, SGD) is comparable across selection methods. These times are modest, and since each stage corresponds to a batch of newly collected data, they sit comfortably within a setting where retraining happens periodically.

## L.7 Additional Synthetic Sub-Scenarios (I&II)

In addition to the synthetic experiment in the experimental setup in Sec. 4.1, we consider two synthetic sub-scenarios for the linear setting (Sub-Scenarios I and II), summarized in Table 6, in which we simulate the same dynamics in Eq. (3). In these sub-scenarios, we simulate the linear model in Eq. (4) to analyze the impacts of different setups on our setting.

In particular, in Sub-Scenario I, we set the parameters the same as the main synthetic dataset in Table 1 $( d = 3 0 , p = 4 0 , n = 5 0 )$ , but the set of candidate experiments $\pmb { \mathscr { X } } = \{ \pmb { x } _ { i } \} _ { i = 1 } ^ { p } \subset \mathbb { R } ^ { d }$ is fixed through the stages. In Sub-Scenario II, we set $d = 3 0 , p = 1 5$ , and $n = 2 0 ;$ note that, in this case, $p < d .$

![](images/page_45_chart_0.jpg)

Figure 9: Test RMSE (Eq. (146)) and model error (Eqs. (148)–(149)) comparisons with respect to different values of $\rho , \sigma$ , and $\sigma _ { w }$ on the synthetic dataset, for the CNN (rows 1–2), MLP (rows 3–4), and linear model (rows 5–6). Within each pair of rows, the upper row reports test RMSE and the lower row reports model error. Other parameters as in Table 4. Lower is better. Shaded regions represent ±1 standard deviation from the mean.

We sample $\pmb { x } _ { i k }   \in   \mathbb { R } ^ { d }$ in $x _ { k }$ from a normal distribution with zero mean and unit variance, i.e., $\boldsymbol { x } _ { i k } \sim \mathcal { N } \left( \mathbf { 0 } , \mathbf { I } \right)$ , sampled once in Sub-Scenario I and independently at each stage in Sub-Scenario II. Beyond the aforementioned set of candidate feature vectors, we create another synthetic set of feature vectors $\boldsymbol { X } _ { k } ^ { \mathrm { t e s t } } = \{ \boldsymbol { x } _ { i k } \} _ { i = 1 } ^ { n / 4 } \subset \mathbb { R } ^ { d }$ , coupled with labels $\pmb { y } ^ { \mathrm { t e s t } } \in \mathbb { R } ^ { n / 4 }$ generated via Eq. (2) with the ground truth model $\beta _ { k } .$ . We use this test set to measure the predictive performance of our estimates (see also the performance metrics in Sec. 4.1). In both synthetic scenarios, we set the parameters in the model dynamics $( \mathrm { E q . } ~ ( 3 ) )$ as $\rho = 0 . 9$ , and the noise parameters to $\sigma = 0 . 9$ and $\sigma _ { w } = 0 . 9$

![](images/page_46_chart_0.jpg)

(a) Model error (Eq. (148)) between the estimation $\hat { \beta } _ { k | k }$ and the true model $\beta _ { k } .$ Lower is better.

![](images/page_46_chart_2.jpg)

$$
\boldsymbol { y } _ { k } ^ { \mathrm { { t e s t } } }
$$

$$
\boldsymbol { y } _ { k } ^ { \mathrm { p r e d } }
$$

![](images/page_46_chart_5.jpg)

(c) Objective value (Eq. (151)) measurements. Higher is better (maximization problem).

Figure 10: Performance w.r.t. model error, test RMSE, and objective value for synthetic sub-scenario I as a function of the stage k. Shaded regions represent ±1 standard deviation from the mean. We observe that our methods STG-AE and STS-AE achieve lower model error and test RMSE, as well as higher objective value compared to other methods.

(see Table 6). The prior mean is randomly sampled as $\boldsymbol { \beta } _ { 0 } \sim \mathcal { N } \left( \mathbf { 0 } , \mathbf { I } \right)$ and the prior covariance is constructed as $\mathbf { \Sigma } _ { 0 }   =   c \mathbf { I } ,$ , where $c = 5 0$ The first stage model is sampled as $\mathbf { \tilde { \beta } } _ { 1 } \sim \mathcal { N } \left( \mathbf { \beta } _ { 0 } , \mathbf { \Sigma } _ { 0 } \right)$ Moreover, the mean fixed-point is randomly sampled as $\boldsymbol { \beta } _ { * } \sim \mathcal { N } \left( \mathbf { 0 } , \mathbf { I } \right)$ . We run each scenario for a total of $T = 2 0 0 0$ stages; we repeat this 100 times with different random seeds to compute confidence intervals.

We note that we purposefully design the sub-scenario II to pose a significant challenge for inference, as the number of candidate features is smaller than the dimension $( \mathrm { i . e . } ,   p < d )$ . This makes estimation and tracking of changes due to drift even more challenging. Moreover, the conditions of Thm. 2 are violated; to address this, we regularize the linear estimates in Eq. (8) by adding a small quadratic penalty (i.e., performing ridge regression); this modified estimator still approximates $\beta _ { * }$ quite well in practice, even if the estimator does not converge (see App. M.2.4), learning missing directions as they are revealed. In contrast, in Sub-Scenario I, the conditions of Thm. 2 are always satisfied, as the design matrix is always rank d.

## M Additional Experimental Results

## M.1 Model Error Across Architectures for the Synthetic Scenarios

Recall that, in the synthetic scenarios, we have access to the ground truth models. Table 7 reports the model error on synthetic data across the four model architectures (Linear, ResNet, CNN, MLP) over the synthetic dataset. Our proposed methods STS-AE and STG-AE achieve the lowest error under every architecture, with STS-AE yielding the best overall result on CNN (1.94) and ResNet (1.82). The gap between adaptive (-AE) and the (-SE), (-SGD), and (-RLS) estimation baselines is substantial regardless of the selection strategy, underscoring the importance of Kalman-based parameter tracking when the model drifts. On the selection side, the benefit of optimal design over greedy, random or Adam-based selection is present across all architectures but is especially pronounced for the linear model, where STS-AE (6.16) halves the error of RND-SGD (12.43). We note that it is the margin of the external greedy and the Adam-based baselines over random selection that narrows on the non-linear architectures, rather than ours. On ResNet and CNN, GKS-AE (2.41, 2.45) and ADM-AE (2.43, 2.39) improve upon RND-AE (2.47, 2.47) by at most a few percent, while on the linear model they improve by 9% and 11%, respectively; STS-AE, by contrast, stays 19–26% below all three on both architectures. This is consistent with the fact that neither baseline solves Prob. (9) to optimality. The greedy rule commits the budget to the few candidates of highest leverage, and projected Adam ascent converges to a point that need not be optimal, and the resulting loss is architecture-dependent, whereas our convex solvers attain the optimum by Thms. 3 and 5. Among non-linear architectures, CNN and ResNet consistently track the true parameters more accurately than MLP, likely due to their structural inductive biases (convolutions and skip connections) producing a more favorable loss landscape for the EKF updates.

![](images/page_47_chart_0.jpg)

![](images/page_47_chart_1.jpg)

(a) Sub-scen. I: STS-AE

![](images/page_47_chart_3.jpg)

(b) Sub-scen. I: STG-AE

(c) Sub-scen. ADM-AE

![](images/page_47_chart_6.jpg)

I: (d) Sub-scen. I: GKS-AE

![](images/page_47_chart_8.jpg)

(e) Sub-scen. I: RND-AE

![](images/page_47_chart_10.jpg)

(f) Sub-scen. II: STS-AE

![](images/page_47_chart_12.jpg)

(g) Sub-scen. STG-AE

![](images/page_47_chart_14.jpg)

II:(h) Sub-scen. ADM-AE

![](images/page_47_chart_16.jpg)

II:(i) Sub-scen. GKS-AE

![](images/page_47_chart_18.jpg)

II:(j) Sub-scen. II: RND-AE

Figure 11: Estimation error between the estimation $\hat { \beta } ,$ and the true mean fixed-point $\beta _ { * }$ for the AE methods on the synthetic dataset. Rows (top to bottom) correspond to the two synthetic sub-scenarios: Sub-scenario I and Sub-scenario II. Columns (left to right) correspond to the five AE methods: STS-AE, STG-AE, ADM-AE, GKS-AE, RND-AE. Shaded regions represent ±1 standard deviation from the mean.

## M.2 Additional Synthetic Scenarios

## M.2.1 Convergence of $\hat { \beta } _ { * }$ Across Architectures and Impact of Estimation

We plot the convergence of the mean fixed-point estimator evaluated in (8) and (127) for linear and non-linear model functions, respectively, in Fig. 6 for the synthetic scenario. We report the estimation difference $\| \hat { \boldsymbol { \beta } } _ { * } - \boldsymbol { \beta } _ { * } \| _ { 2 }$ between the estimation $\hat { \beta } _ { * }$ and the true mean fixed-point $\beta _ { * }$ for STG-AE, STS-AE, ADM-AE, GKS-AE, and RND-AE described in Table 5 in Fig. 6: note that estimates are somewhat affected by the selection process, as the latter determines $X _ { k } ;$ this is why we report these across different methods, even though (8) and (127) stay the same. Similarly, for the non-linear setting, we report $\left\| h ( \boldsymbol { X } _ { k } ^ { \mathsf { t e s t } } , \boldsymbol { \beta } _ { * } ) - h ( \boldsymbol { X } _ { k } ^ { \mathsf { t e s t } } , \hat { \boldsymbol { \beta } } _ { * } ) \right\| _ { 2 }$ for the MLP, CNN, and ResNet models in Fig. 6. For all methods, we observe that as k increases, the estimation difference decreases; in particular, our estimator $\hat { \beta } ,$ converges to the true mean fixed-point $\beta _ { * }$

To further assess the estimation quality of $\beta _ { * }$ , in Table 8 and Figs. 7–8, we compare the AE methods with their K variants, in which the mean fixed-point $\beta _ { * }$ is known and used during the model estimation process. For all methods, we observe that the AE methods exhibit very similar performance to their K variants, for all metrics. Across the four model architectures and seven datasets, the gap between each AE method and its K variant is uniformly small, typically within a few percent of the test RMSE, indicating that our estimator $\hat { \beta } ,$ is sufficiently close to the true $\beta _ { * }$ that the downstream design and estimation policies behave nearly identically in both cases. In most cells, the best result per model is a K variant (typically STS-AE-K, with STG-AE-K winning the remaining cases), and the corresponding AE counterpart is the second-best, indicating that our methods sit immediately below their K variants without any baseline able to bridge the gap. The relative ordering across methods is also preserved between the two settings: STS-based methods outperform STG-based ones, which in turn outperform GKS, ADM and RND, irrespective of whether $\beta _ { * }$ is known or estimated. Since the K variants act as an oracle upper bound, the closeness of the AE methods to this bound corroborates the empirical convergence of $\hat { \beta } ,$ shown in Fig. 6, and indicates that our estimation procedure does not meaningfully limit performance in practice.

## M.2.2 Impact of System Parameters

In Fig. 9, for CNN, MLP, and linear models, we report the test RMSE (Eq. (146)) and the model error (Eqs. (148)–(149)) under the impact of varying system parameters $\rho , \sigma ,$ , and $\sigma _ { w }$ for each of them while keeping the others fixed at their default values (see Table 4). Similar to the results for the ResNet model in Fig. 3, our proposed methods achieve lower model error compared to the baselines.

![](images/page_48_chart_0.jpg)

(a) STS-AE: Model error

![](images/page_48_chart_2.jpg)

(b) STS-AE: Test RMSE

![](images/page_48_chart_4.jpg)

(c) STS-AE: Objective

![](images/page_48_chart_6.jpg)

(d) STG-AE: Model error

![](images/page_48_chart_8.jpg)

![](images/page_48_chart_9.jpg)

(e) STG-AE: Test RMSE

![](images/page_48_chart_11.jpg)

(g) ADM-AE: Model error

(f) STG-AE: Objective

![](images/page_48_chart_14.jpg)

(h) ADM-AE: Test RMSE

![](images/page_48_chart_16.jpg)

(i) ADM-AE: Objective

![](images/page_48_chart_18.jpg)

(j) GKS-AE: Model error

![](images/page_48_chart_20.jpg)

![](images/page_48_chart_21.jpg)

![](images/page_48_chart_22.jpg)

(m) RND-AE: Model error

(k) GKS-AE: Test RMSE

(l) GKS-AE: Objective

![](images/page_48_chart_26.jpg)

(n) RND-AE: Test RMSE

![](images/page_48_chart_28.jpg)

(o) RND-AE: Objective

Figure 12: Unknown vs. known $\beta _ { * }$ comparisons across the five AE methods in synthetic sub-scenario I. Rows (top to bottom) correspond to the five AE methods: STS-AE, STG-AE, ADM-AE, GKS-AE, RND-AE. Columns (left to right) correspond to: model error (Eq. (148)) between the estimation $\hat { \beta } _ { k | k }$ and the true model $\beta _ { k } ,$ lower is better; test RMSE (Eq. (146)) between predicted labels $\boldsymbol { y } _ { k } ^ { \mathrm { p r e d } }$ and test labels $\pmb { y } _ { k } ^ { \mathrm { f e s t } }$ , lower is better; objective value (Eq. (151)), higher is better (maximization problem). Shaded regions represent ±1 standard deviation from the mean.

## M.2.3 Results for Sub-Scenario I

In Fig. 10, we plot the three metrics (model error, test RMSE, and objective value) for the STS, STG, GKS, ADM, and RND design selection methods coupled with the different model estimation policies, as described in Table 5. To avoid clutter, we skip the K variants of these algorithms and report their performance below (see Fig. 12). We observe that our methods STS-AE and STG-AE outperform other methods both in model error and test RMSE. Overall, as the total number of possible candidate features p is higher than the feature dimension d in this setting (see Table 6), selection methods play a more important role. In particular, we observe that STG-SE and ADM-SE outperform RND-AE in all three metrics. Overall, adaptive methods (AE) have better results compared to static (SE), SGD, and forgetting-factor RLS methods, highlighting the importance of estimating the full posterior via Kalman filter equations in Eqs. (5)–(6) for both the model $\hat { \beta } _ { k | k }$ and the covariance $\Sigma _ { \xi _ { k | k } }$ <sup>at</sup> each stage. Comparing the design selection methods within the same model estimation policies, conducting an optimal design policy (STS and STG) yields a lower error compared to GKS, ADM and RND selections. Moreover, in Fig. 10c, stage-wise and steady state optimal design selection methods tend to have a higher objective value in comparison due to the same reason above, as they find the maximum value of the function (151) optimally. Additionally, the adaptive methods yield a higher objective value at each stage compared to the static and SGD estimation methods. Figs. 10b and 10c also let us verify empirically the link between our design objective and the metric we report, discussed in Sec. 4.1. At every stage, the ranking of the methods by objective value in Fig. 10c is the reverse of their ranking by test RMSE in Fig. 10b, and we observe no stage at which one method attains both a higher objective value and a higher test RMSE than another. We stress that the objective value of a method is computed from its own posterior covariance estimate, so this agreement is expected only among methods that estimate the covariance consistently. A method whose covariance is badly mis-estimated can report a high objective while predicting poorly, which is why we report the test RMSE rather than the objective as our headline metric in Table 2.

![](images/page_49_chart_0.jpg)

(a) STS-AE: Model error

![](images/page_49_chart_2.jpg)

(b) STS-AE: Test RMSE

![](images/page_49_chart_4.jpg)

(c) STS-AE: Objective

![](images/page_49_chart_6.jpg)

(d) STG-AE: Model error

![](images/page_49_chart_8.jpg)

![](images/page_49_chart_9.jpg)

(e) STG-AE: Test RMSE

(f) STG-AE: Objective

![](images/page_49_chart_12.jpg)

(g) ADM-AE: Model error

![](images/page_49_chart_14.jpg)

(h) ADM-AE: Test RMSE

![](images/page_49_chart_16.jpg)

(i) ADM-AE: Objective

![](images/page_49_chart_18.jpg)

(j) GKS-AE: Model error

![](images/page_49_chart_20.jpg)

![](images/page_49_chart_21.jpg)

![](images/page_49_chart_22.jpg)

(m) RND-AE: Model error

(k) GKS-AE: Test RMSE

(l) GKS-AE: Objective

![](images/page_49_chart_26.jpg)

![](images/page_49_chart_27.jpg)

(n) RND-AE: Test RMSE

(o) RND-AE: Objective

Figure 13: Unknown vs. known $\beta _ { * }$ comparisons across the five AE methods in synthetic sub-scenario II. Rows (top to bottom) correspond to the five AE methods: STS-AE, STG-AE, ADM-AE, GKS-AE, RND-AE. Columns (left to right) correspond to: model error (Eq. (148)) between the estimation $\hat { \beta } _ { k | k }$ and the true model $\beta _ { k } ,$ lower is better; test RMSE (Eq. (146)) between predicted labels $\boldsymbol { y } _ { k } ^ { \mathrm { p r e d } }$ and test labels $\pmb { y } _ { k } ^ { \mathrm { f e s t } }$ , lower is better; objective value (Eq. (151)), higher is better (maximization problem). Shaded regions represent ±1 standard deviation from the mean.

We provide additional results comparing the -K variants of the above methods; we also provide numerical evidence of the convergence of estimator $\hat { \beta } _ { * }$ . In Fig. 11, we report the estimation difference $\| \hat { \boldsymbol { \beta } } _ { * } - \boldsymbol { \beta } _ { * } \| _ { 2 }$ between the estimation $\hat { \beta } _ { * }$ and the true mean fixed-point $\beta _ { * }$ , when designs are selected via STS-AE, STG-AE, ADM-AE, GKS-AE, and RND-AE for Sub-Scenario I. For all methods, we observe that as k increases, the estimation difference decreases rapidly; in particular, our estimator $\hat { \beta } _ { * }$ converges to the true mean fixed-point $\beta _ { * }$

In Fig. 12, we compare AE methods with their K variants, where the real value of the mean fixedpoint β in Eq. (3) is assumed to be known. We report the model error (Eq. (148)), the test RMSE (Eq. (146)), and the objective value (Eq. (151)) in Figs. 12a, 12b, and 12c for the STS-AE method, 12d, 12e, and 12f for the STG-AE method, 12g, 12h, and 12i for the ADM-AE method, 12j, 12k, and 12l for the GKS-AE method, and 12m, 12n, and 12o for the RND-AE method respectively. For all methods, we observe that the AE methods exhibit very similar results to their K variants for all metrics, and that the estimator indeed approximates $\beta _ { * }$ quite well; thus the Euclidean difference between the estimation and the parameter itself converges to 0. Therefore, we justify that for the adaptive methods, we do not have the restriction of the assumption of knowing the true mean fixed-point $\beta _ { * }$

## M.2.4 Results for Sub-Scenario II

In Fig. 14 we plot the three metrics (model error, test RMSE, and objective value) for the STS, STG, GKS, ADM, and RND design selection methods coupled with the different model estimation policies, as described in Table 5. To avoid clutter, we again skip the K variants of these algorithms and report their performance below (see Fig. 13). We observe that our methods STS-AE and STG-AE outperform other methods both in model error and test RMSE. Similar behavior to that in Sub-Scenario I in terms of the superiority of adaptive (-AE) methods is observed in this scenario as well. Our selection methods STS and STG yield a lower error compared to GKS, ADM and RND. Moreover, in Fig. 14c, adaptive methods tend to have a higher objective value in comparison due to the Kalman filter adaptations of the covariance $\Sigma _ { \xi _ { k | k } }$ <sup>at</sup> each stage, where the STS and STG design selections find the maximum value of the function (151) optimally, yielding a higher objective value at each stage compared to GKS, ADM and RND design selections. As observed in Sub-Scenario I, the objective value and the test RMSE remain consistent with each other in this scenario as well. The ranking of the methods by objective value in Fig. 14c is again the reverse of their ranking by test RMSE in Fig. 14b at every stage, so a design that attains a higher objective also yields a lower test error.

We again provide additional results comparing the -K variants, as well as illustrating the convergence of $\hat { \beta } _ { * }$ . Similar to Sub-Scenario I, we plot the convergence of the mean fixed-point estimator evaluated in (8) for AE methods in Fig. 11 for Sub-Scenario II. We report the estimation difference $\| \hat { \boldsymbol { \beta } } _ { * } - \boldsymbol { \beta } _ { * } \| _ { 2 }$ between the estimation $\hat { \beta } ,$ and the true mean fixed-point $\beta ,$ for STS-AE, STG-AE, ADM-AE, GKS-AE, and RND-AE described in Table 5 in Figs. 11f, $1 1 \mathtt { g } ,$ 11h, 11i, and 11j respectively. For all methods, we observe that as k increases, the estimation difference decreases; in particular, our estimator $\hat { \beta } ,$ converges to the true mean fixed-point $\beta _ { * }$

In Fig. 13, we compare AE methods with their K variants. We again observe that for all metrics, AE methods closely track their K variants, and that the estimator approximates $\beta _ { * }$

![](images/page_51_chart_0.jpg)

(a) Model error (Eq. (148)) between the estimation $\hat { \beta } _ { k | k }$ and the true model $\beta _ { k } .$ Lower is better.

![](images/page_51_chart_2.jpg)

(b) Test RMSE (Eq. (146)) between the predicted labels $\boldsymbol { y } _ { k } ^ { \mathrm { p r e d } }$ and test labels $\boldsymbol { y } _ { k } ^ { \mathrm { { t e s t } } }$ . Lower is better.

![](images/page_51_chart_4.jpg)

(c) Objective value (Eq. (151)) measurements. Higher is better (maximization problem).

| STG-AE | (ours) | ADM-AE |  |  | STG-SE |  | RND-SE |  | ADM-SGD |  | GKS-SGD |  | GKS-RLS | RND-RLS |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TS AE | (ours |  | RND-AE |  | ADM-SE |  | TG | -SGD | RND- | -SGD | GKS | SF | GKS | AF | ADM-RLS | STG-RLS |

Figure 14: Performance w.r.t. model error, test RMSE, and objective value for synthetic sub-scenario II as a function of the stage k. Shaded regions represent ±1 standard deviation from the mean.

## N Limitations

Our framework rests on a specific dynamics model in which the parameter $\beta _ { k }$ undergoes Gaussian oscillations around a mean fixed point $\beta _ { * }$ (Eq. (3)). Real-world parameter drift can exhibit richer behavior (level shifts, regime changes, or non-Gaussian innovations) that this model does not capture. The choice is motivated by two considerations: Gaussian oscillations are a standard default when the underlying dynamics are unknown; moreover, deployed model parameters in practice neither diverge nor collapse but rather fluctuate around an operating point, which this model captures compactly. Our modeled dynamics also come with important advantages. To begin with, the resulting DARE characterizing the steady-state covariance (Eq. (10)) admits a closed-form solution, which is what makes Thm. 4 and the steady-state policies analytically tractable. Furthermore, our ability to extend our analysis to the EKF also exploits Eq. (3), as we can linearize the model (i.e., compute the Jacobian) around the mean fixed-point. Extending the framework to richer dynamics, such as regime-switching or heavy-tailed innovations, is left for future work.

Another limitation concerns the non-linear setting. The EKF linearization in Eq. (16) renders the underlying least-squares estimation non-convex, and consequently the mean fixed point $\beta _ { * }$ is not guaranteed to be identifiable in closed form. We approximate it via a “status-quo” estimate that minimizes the squared-error loss while ignoring dynamics; this is an approximation rather than an exact recovery of $\beta _ { * }$ . Empirically, the approximation is sufficient: the convergence plots in Fig. 6 show that $\hat { \beta } ,$ tracks the true mean fixed point closely across all four architectures, Table 8 and Figs. 7–8 show that the methods with unknown mean fixed point $\beta _ { * }$ exhibit very similar performance to their variants in which $\beta _ { * }$ is assumed to be known, and the test RMSE results in Table 2 indicate that this is enough to obtain consistently strong downstream performance. Nevertheless, extending guarantees, e.g., when the mean fixed-point is identifiable, is an interesting open direction.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The claims made in the abstract and introduction are in Section 3, verified with theoretical results.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: We provide our limitations in Appendix N.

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

Justification: We provide proofs for all of our theorems 1, 2, 3, 4, 5, 7, and 8 in Appendices C, D, E, F, H, E.1.1, and K.1 respectively.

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

Justification: We fully disclose all the required information for reproduction in Appendix L. Guidelines:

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

## Answer: [Yes]

Justification: We provide our source code as mentioned in Section 4: [https://github.com/neu-spiral/MarkovExp](https://github.com/neu-spiral/MarkovExp)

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

Justification: We provide all experimental settings and details in Appendix L.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: In all of our numerical evaluations in Section 4 and Appendix M, we report the mean and ±1 standard deviation over 100 random seeds.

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

Justification: We provide our computing infrastructure in Appendix L.6.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: We read the code of ethics and made every effort to follow it in the paper.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [N/A]

Justification: Our work proposes a framework to enable data selection through experimental design in the presence of concept drift. There is no societal impact of the work.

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

Justification: We do not release any new datasets or models. We use publicly available datasets as described in Section 4, which do not pose any risk of misuse beyond their existing public availability.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: We use publicly available datasets as described in Section 4 and properly cite them in the paper. We comply with the licenses and usage terms provided by the original creators.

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

Answer: [Yes]

Justification: Our source code is publicly available at [https://github.com/neu-spiral/MarkovExp](https://github.com/neu-spiral/MarkovExp), with detailed instructions and documentation.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: Our paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: Our paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: Our paper does not involve LLMs as any important, original, or non-standard components.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.