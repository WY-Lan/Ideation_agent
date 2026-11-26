# Post-ADC Inference: Valid Inference After Active Data Collection

**Shuichi Nishino**<strong><sup>1,2</sup></strong> **Tomohiro Shiraishi**<strong><sup>1,2</sup></strong> **Teruyuki Katsuoka**<strong><sup>1</sup></strong>**Ichiro Takeuchi**<strong><sup>1,2 1</sup></strong>**Nagoya University** <strong><sup>2</sup></strong>**RIKEN**

nishino.shuichi.nagoyaml@gmail.com takeuchi.ichiro.n6@f.mail.nagoya-u.ac.jp

## Abstract

The validity of statistical inference depends critically on how data are collected. When data gathered through active data collection (ADC) are reused for a post-hoc inferential task, conventional inference can fail because the sampling is adaptively biased toward regions favored by the collection strategy. This issue is especially pronounced in black-box optimization, where sequential model-based optimization (SMBO) methods such as the tree-structured Parzen estimator (TPE) and Gaussian process upper confidence bound (GP-UCB) preferentially concentrate evaluations in promising regions. We study statistical inference on actively collected data when the inferential target is constructed in a data-dependent manner after data collection. To enable valid inference in this setting, we propose post-ADC inference, a framework that accounts for the biases arising from both the active data collection process and the subsequent data-driven target construction. Our method builds on selective inference and provides valid p-values and confidence intervals that correct for both sources of bias. The framework covers a class of ADC processes satisfying structural conditions, with the statistical model imposing assumptions only on the observation noise and none on the underlying black-box function. Empirical results also show that post-ADC inference provides valid inference for data collected by GP-UCB and TPE.

## 1 Introduction

Quantifying the statistical significance of insights obtained from data fundamentally depends on how the data are collected. In principle, valid statistical inference, such as the computation of p-values or confidence intervals, requires that data be sampled through a procedure aligned with the inferential objective. However, in practice, datasets collected for one task are often reused for another. When the data collection process is biased with respect to the new task, the resulting statistical conclusions may be invalid. This issue becomes particularly critical in settings involving active data collection (ADC). Many statistical methods assume that data are independently and identically distributed (i.i.d.), but this assumption is violated when data are collected adaptively based on past observations. We refer to this setting as post-ADC analysis.

As a proof-of-concept (PoC) of post-ADC analysis, we study black-box optimization problems by sequential model-based optimization (SMBO) methods [1–5]. SMBO is a widely used approach for black-box optimization, in which a surrogate model of the objective function is iteratively updated and used to actively select evaluation points. It has been successfully applied to hyperparameter tuning in machine learning, as well as to optimization problems across various scientific domains. Representative methods include density-based methods such as the tree-structured Parzen estimator (TPE) [3] and Gaussian process-based approaches such as Gaussian process upper confidence bound (GP-UCB) [2]. A common characteristic of these methods is that the collected data are highly biased. For example, in maximization problems, samples tend to concentrate in regions with high observed values, while regions with low values are underexplored. Consequently, the dataset is not an i.i.d. sample from the underlying distribution, but rather the outcome of a goal-directed adaptive process.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

This bias poses a fundamental challenge when such data are used for a post-hoc inferential task. The difficulty is compounded when the inferential target is itself constructed in a data-driven manner from the same adaptively collected data. For example, after an ADC process, one may wish to formulate a new statistical question about the underlying black-box function, such as a two-sample test comparing “high” and “low” regions. However, because the sampling process depends on past observations and the inferential target is defined after observing the resulting dataset, naive statistical inference can yield misleading conclusions, resulting in overconfident or spurious findings. Figure 1 provides a concrete illustration of this setting.

![](images/page_1_chart_2.jpg)

![](images/page_1_chart_3.jpg)

Figure 1: Schematic illustration of a post-ADC analysis. The left panel shows the case where the true black-box function depends on x, indicating underlying differences between regions. In contrast, the right panel shows the case where it does not. Dots indicate data points collected through an SMBO process. Based on observed data, regions with high (green) and low (purple) estimated means are selected, and statistical inference (p-values and confidence intervals) is performed to compare the two regions. Naive inference methods can lead to false-positive findings and miscalibrated confidence intervals, whereas the proposed inference approach provides valid inference.

The goal of this paper is to develop a principled framework for valid statistical inference in post-ADC analysis. Our approach is based on selective inference (SI), which enables valid inference for data-dependent inferential targets by conditioning on the selection event [6–9]. We refer to this framework as post-ADC inference. In SI, inference is performed not by treating the target as fixed in advance, but by conditioning on the fact that it was selected after observing the data. The key novelty of our setting is that selection occurs at two levels: not only is the inferential target constructed from the data, but the data themselves are collected through an adaptive process. We therefore treat the entire pipeline—from the ADC process to the data-driven construction of the inferential target—as a single selection event and perform inference conditional on it. This allows us to properly account for the bias induced by ADC. We show that, for a broad class of ADC algorithms, including GP-UCB and TPE, the conditional distribution of the test statistic can be characterized in a closed form. This enables the construction of valid p-values that control type-I error and confidence intervals with valid coverage, even when the data are reused for different tasks after ADC. The proposed post-ADC inference provides exact finite-sample guarantees of statistical significance and coverage in a finite-candidate setting under Gaussian observation noise with known variance. It applies to a range of ADC procedures and data-dependent target construction rules satisfying structural conditions. Importantly, it requires no assumptions on the underlying black-box function or the quality of the surrogate model.

**Related work.** SMBO is a standard framework for black-box optimization, in which a surrogate model is fitted to past observations and the next evaluation point is selected based on its predictions. Depending on the design of the surrogate model, SMBO methods can be broadly classified into three categories [1–5]. The first category consists of Gaussian process–based methods, which model the objective function with a Gaussian process (GP) surrogate and use acquisition functions, such as expected improvement and GP-UCB, to select evaluation points based on predictive means and uncertainty estimates [1, 2]. The second category consists of density estimation-based methods such as TPE, which use density ratios between high- and low-performing regions and work well with conditional or discrete search spaces [3]. The third category consists of ensemble-based methods such as sequential model-based algorithm configuration (SMAC), which use random forest surrogates and are robust in nonlinear mixed-type spaces [4]. Despite these differences, all concentrate evaluations in regions that past observations make promising, so the collected data are typically not i.i.d. but biased. Existing SMBO research has therefore emphasized optimization performance, sample efficiency, and regret, while the validity of post hoc inference from actively collected data remains underexplored.

SI is a framework for valid statistical inference after hypotheses or targets are selected from the data [6–9]. Early work focused on variable selection in linear regression, including Lasso, marginal screening, and stepwise selection [7–18]. It has since been extended to clustering, change-point detection, and image or deep learning interpretation, yielding error-rate and coverage guarantees for data-driven targets [19–24]. Most SI studies, however, assume a fixed sampling mechanism and address selection only after the dataset is observed. Related work on adaptive experiments and bandits treats sequentially changing data collection, for example in treatment assignment or arm selection [25–27]. For post-ADC analysis, where the surrogate model and acquisition function make the sampling rule highly data-dependent, a principled SI framework remains largely unexplored. In this study, we propose an SI framework that treats the ADC process and the construction of post hoc inferential targets in a unified manner.

**Contributions.** Our contributions are threefold. First, in § 4, we formulate post-ADC inference by conditioning on a unified selection event that combines the ADC process and the data-driven construction of the inferential target, thereby yielding valid selective p-values and confidence intervals. Second, in § 5, we show that, for a class of ADC processes satisfying our structural conditions, the conditional distribution of the test statistic admits a closed-form expression, enabling exact finite-sample computation of these quantities. Third, as PoC studies, we consider the post-ADC setting for data collected by GP-UCB and TPE, and empirically demonstrate that the post-ADC inference produces valid inferential results. For reproducibility, we provide the implementation code at [https://github.com/ni-shu/paper\_post-adc-inference](https://github.com/ni-shu/paper_post-adc-inference).

## 2 Active Data Collection

We consider ADC on a finite candidate set $\mathcal { X } = \{ \pmb { x } ^ { ( 1 ) } , \dots , \pmb { x } ^ { ( M ) } \} \subset \mathbb { R } ^ { d }$ . At step $n \in [ N - 1 ] : =$ $\{ 1 , 2 , \ldots , N { - } 1 \}$ , the algorithm has access to the dataset $\mathcal { D } _ { n } \doteq ( ( \vec { { x } _ { 1 } } , \vec { { y } _ { 1 } } ) , \ldots , ( \vec { { x } _ { n } } , \vec { { y } _ { n } } ) ) \doteq ( \mathcal { X } \times \check { \mathbb { R } } ) ^ { n }$ An ADC algorithm is represented by a sequence of update rules $\mathcal { A } ^ { \mathrm { A D C } } : ( \mathcal { X } \mathbin { \dot { \times } } \mathbb { R } ) ^ { n } \mathbin { \dot { \rightarrow } } \mathcal { X }$ , and the next query point $x _ { n + 1 }$ is given by

$$
\pmb { x } _ { n + 1 } = \mathcal { A } ^ { \mathrm { A D C } } ( \mathcal { D } _ { n } ) .
$$

Often, this update rule is expressed as the maximization of an acquisition score $a ( { \pmb x } ; { \mathcal D } _ { n } )$

$$
\pmb { x } _ { n + 1 } = \arg \operatorname* { m a x } _ { \pmb { x } \in \mathcal { X } } a ( \pmb { x } ; \mathcal { D } _ { n } ) .
$$

The following TPE and GP-UCB are representative examples of ADC algorithms that arise in this form. For notational simplicity, we write $\pmb { x } _ { 1 : n } : = ( \pmb { x } _ { 1 } , \dots , \pmb { x } _ { n } )$ and $\pmb { y } _ { 1 : n } : = ( y _ { 1 } , \dots , y _ { n } ) ^ { \top }$

**Example 1: TPE.** Fix a quantile level $\gamma \in ( 0 , 1 )$ and set $m _ { n } = \lceil \gamma n \rceil$ . For $\pmb { y } _ { 1 : n }$ , let $\mathcal { H } _ { n } ( \pmb { y } _ { 1 : n } ) \subset [ n ]$ denote the indices of the top $m _ { n }$ responses and let $\mathcal { L } _ { n } ( \mathbf { y } _ { 1 : n } ) = \vec { [ n ] } \setminus \dot { \mathcal { H } } _ { n } ( \mathbf { y } _ { 1 : n } )$ denote the remaining indices. Given a positive kernel $\kappa _ { \mathrm { T P E } } : \mathcal { X } \times \mathcal { X } \to ( 0 , \infty )$ , define

$$
g _ { n } ( { { \mathbf { \mathit { x } } } } ) = \frac { 1 } { | \mathcal { H } _ { n } ( { { \mathbf { \mathit { y } } } } _ { 1 : n } ) | } \sum _ { i \in \mathcal { H } _ { n } ( { { \mathbf { \mathit { y } } } } _ { 1 : n } ) } \kappa _ { \operatorname { T P E } } ( { { \mathbf { \mathit { x } } } } , { { \mathbf { \mathit { x } } } } _ { i } ) , \qquad \ell _ { n } ( { { \mathbf { \mathit { x } } } } ) = \frac { 1 } { | \mathcal { L } _ { n } ( { { \mathbf { \mathit { y } } } } _ { 1 : n } ) | } \sum _ { i \in \mathcal { L } _ { n } ( { { \mathbf { \mathit { y } } } } _ { 1 : n } ) } \kappa _ { \operatorname { T P E } } ( { { \mathbf { \mathit { x } } } } , { { \mathbf { \mathit { x } } } } _ { i } ) .
$$

Then, the TPE acquisition score is

$$
a ^ { \mathrm { T P E } } ( { \pmb x } ; { \mathcal D } _ { n } ) = \frac { g _ { n } ( { \pmb x } ) } { \ell _ { n } ( { \pmb x } ) } .\tag{1}
$$

The corresponding ADC algorithm $\mathcal { A } ^ { \mathrm { T P E } }$ is any deterministic maximizer of $a ^ { \mathrm { T P E } } ( \pmb { x } ; \mathcal { D } _ { n } )$ over $\mathcal { X } ,$

**Example 2: GP-UCB.** Suppose the optimizer uses a Gaussian-process surrogate with kernel $k : \mathcal { X } \stackrel { - } { \times } \mathcal { X } \rightarrow \mathbb { R }$ . Then the surrogate posterior mean and variance are

$$
\mu _ { n } ( { { \mathbf { \mathit { x } } } } ; { { \mathbf { \mathit { y } } } } _ { 1 : n } ) = { { \mathbf { \mathit { k } } } } _ { n } ( { { \mathbf { \mathit { x } } } } ) ^ { \top } ( K _ { n } { + } \sigma ^ { 2 } I _ { n } ) ^ { - 1 } { { \mathbf { \mathit { y } } } } _ { 1 : n } , \qquad s _ { n } ^ { 2 } ( { { \mathbf { \mathit { x } } } } ) = k ( { { \mathbf { \mathit { x } } } } , { { \mathbf { \mathit { x } } } } ) { - } { { \mathbf { \mathit { k } } } } _ { n } ( { { \mathbf { \mathit { x } } } } ) ^ { \top } ( K _ { n } { + } \sigma ^ { 2 } I _ { n } ) ^ { - 1 } { { \mathbf { \mathit { k } } } } _ { n } ( { { \mathbf { \mathit { x } } } } ) ,
$$

where $K _ { n } \in \mathbb { R } ^ { n \times n }$ has entries $[ K _ { n } ] _ { i j } = k ( \boldsymbol { x } _ { i } , \boldsymbol { x } _ { j } ) , \boldsymbol { k } _ { n } ( \boldsymbol { x } ) = ( k ( \boldsymbol { x } , \boldsymbol { x } _ { 1 } ) , \ldots , k ( \boldsymbol { x } , \boldsymbol { x } _ { n } ) ) ^ { \top } \in \mathbb { R } ^ { n }$ , and $\sigma ^ { 2 }$ is the response-noise variance. Under this surrogate, the GP-UCB acquisition score is

$$
a ^ { \mathrm { G P - U C B } } ( \pmb { x } ; \mathcal { D } _ { n } ) = \mu _ { n } ( \pmb { x } ; \pmb { y } _ { 1 : n } ) + \kappa s _ { n } ( \pmb { x } ) ,\tag{2}
$$

where $\kappa   >   0$ controls the exploration-exploitation tradeoff. The corresponding ADC algorithm $\mathcal { A } ^ { \mathrm { G P - U C B } }$ is any deterministic maximizer of $a ^ { \mathrm { G P - U C B } } ( \pmb { x } ; \mathcal { D } _ { n } )$ over X .

Examples 1 and 2 illustrate representative ADC algorithms covered by our framework. More generally, the framework applies to a broad class of ADC algorithms, which is formally characterized in Appendix D.2. Roughly speaking, it covers algorithms whose acquisition rules can be decomposed into a sequence of piecewise-linear operations. For rules such as (1) and (2), this condition is satisfied whenever comparisons between candidate query points can be characterized by linear inequalities in the responses $\pmb { y } _ { 1 : n }$ . Consequently, the framework applies to many SMBO algorithms, including the TPE and GP-UCB methods considered here.

We fix a collection budget N and run the ADC algorithm for N queries, producing the collected dataset $\mathcal { D } _ { N }$ . Our goal is not to analyze or improve those ADC methods themselves. Rather, our goal is to carry out statistically valid inference that properly accounts for the data collection bias created by those ADC mechanisms.

## 3 Target of Inference and Difficulty of Naive Inference

To formulate post-ADC inference, we now introduce the data model and the target of inference.

## 3.1 Data Model for Post-ADC Inference

Let $f _ { \star } : \mathcal { X } \to$ R be an unknown non-random objective function. At ADC step i, the algorithm queries a point $x _ { i } \in \mathcal { X }$ and observes

$$
Y _ { i } = f _ { \star } ( \mathbf { \mathbf { \mathbf { \mathbf { x } } } } _ { i } ) + \varepsilon _ { i } , \qquad \varepsilon _ { i } \overset { \operatorname { i . i . d . } } { \sim } \mathcal { N } ( 0 , \sigma ^ { 2 } ) ,\tag{3}
$$

where the noise variance $\sigma ^ { 2 } > 0$ is assumed to be either known or estimable from an independent dataset. Importantly, the validity results below rely only on the noise model in (3) and do not require any assumption on $f _ { \star }$ or on the accuracy of the surrogate model used by the ADC algorithm.

We regard the responses $y _ { 1 } , \ldots , y _ { N }$ observed during ADC in § 2 as realizations of (3). In the following, we use uppercase notation for random variables, $\mathbf { Y } _ { 1 : n } = ( Y _ { 1 } , \ldots , Y _ { n } ) ^ { \top }$ , and lowercase notation for realizations, $\pmb { y } _ { 1 : n }   =   ( y _ { 1 } , \ldots , y _ { n } ) ^ { \top }$ . Similarly, we write the dataset up to step n as $\mathcal { D } _ { n } ( \mathbf { Y } _ { 1 : n } ) = ( ( \mathbf { x } _ { 1 } , Y _ { 1 } ) , \ldots , ( \mathbf { x } _ { n } , Y _ { n } ) )$ when random, and as $\mathcal { D } _ { n } ( \mathbf { y } _ { 1 : n } ) { = \atop \ldots } ( ( \mathbf { x } _ { 1 } , y _ { 1 } ) , \ldots , ( \mathbf { x } _ { n } , y _ { n } ) )$ when realized. Furthermore, for notational simplicity, let $\boldsymbol { Y } = \widehat { \boldsymbol { Y } _ { 1 : N } \in \mathbb { R } ^ { N } }$ denote the full response vector after ADC, and let $\pmb { y } = \pmb { y } _ { 1 : N } \in \mathbb { R } ^ { N }$ denote its realization.

## 3.2 Target of Inference and Validity Goals

We now define a post-ADC target of inference based on the collected data $\mathcal { D } _ { N } ( Y )$ . First, we introduce representative examples of data-driven targets in Examples 1 and 2.

**Example 1: Two-sample inference for high versus low region.** This example is illustrated in Figure 1. The high and low regions are defined as the axis-aligned hypercubes of side length ℓ with the largest and smallest average observed responses, respectively:

$$
\mathcal { I } _ { \mathbf { Y } } \in \mathop { \operatorname { a r g } \operatorname* { m a x } } _ { \mathcal { C } ( \mathfrak { s } ; \ell ) | \mathcal { C } ( \mathfrak { s } ; \ell ) \neq \emptyset , \mathfrak { s } \in \mathbb { R } ^ { d } } \bar { Y } ( \mathcal { C } ) , \qquad \mathcal { J } _ { \mathbf { Y } } \in \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \mathcal { C } ( \mathfrak { s } ; \ell ) | \mathcal { C } ( \mathfrak { s } ; \ell ) \neq \emptyset , \mathfrak { s } \in \mathbb { R } ^ { d } } \bar { Y } ( \mathcal { C } ) ,\tag{4}
$$

where $\ell > 0$ is the side length of the sliding window, $s \in \mathbb { R } ^ { d }$ is a sliding-window anchor, $\mathcal { C } ( \boldsymbol { s } ; \ell ) =$ $\{ t \in [ N ] : \; \textstyle { \boldsymbol { x } } _ { t } \in \prod _ { j = 1 } ^ { d } [ s _ { j } , s _ { j } + \ell ] \}$ is the sliding-window index set, $\begin{array} { r } { \bar { Y } ( \mathcal { C } ) = | \mathcal { C } | ^ { - 1 } \sum _ { t \in \mathcal { C } } Y _ { t } } \end{array}$ is the sample mean over the sliding window ${ \mathcal { C } } ,$ and ∅ is the empty set. The target of inference is then the true mean difference between these two regions:

$$
\Delta _ { \mathbf { Y } } = \frac { 1 } { | \mathcal { I } _ { \mathbf { Y } } | } \sum _ { t \in \mathcal { I } _ { \mathbf { Y } } } f _ { \mathbf { \kappa } } ( \mathbf { x } _ { t } ) - \frac { 1 } { | \mathcal { J } _ { \mathbf { Y } } | } \sum _ { t \in \mathcal { J } _ { \mathbf { Y } } } f _ { \mathbf { \kappa } } ( \mathbf { x } _ { t } ) .
$$

This problem is similar to a standard two-sample test, but differs in that the comparison target is selected in a data-driven manner after the ADC process. For example, in applications such as scientific parameter optimization, this target corresponds to the true performance gap between highand low-performance regions in the parameter space.

**Example 2: One-sample inference for top-**n **performance.** For a given integer $n \in [ N ]$ , let

$$
\mathcal { I } _ { \mathbf { Y } } ^ { \operatorname { t o p } , n } \in \mathop { \operatorname { a r g } \operatorname* { m a x } } _ { \mathcal { S } \subset [ N ] : \; | \mathcal { S } | = n } \sum _ { t \in \mathcal { S } } Y _ { t } .
$$

The target of inference is the average true response over the selected top-n queried points:

$$
\Delta _ { \pmb { Y } } ^ { \mathrm { t o p } } = \frac { 1 } { n } \sum _ { t \in \mathcal { I } _ { \pmb { Y } } ^ { \mathrm { t o p } , n } } f _ { \star } ( \pmb { x } _ { t } ) .
$$

This problem can be viewed as a data-driven one-sample inference problem. For example, in applications such as hyperparameter optimization of machine learning models, this target corresponds to the true performance of the top-n parameter configurations found by ADC.

Both Examples 1 and 2 are special cases of a general class of data-dependent targets of the form

$$
\Delta _ { \boldsymbol { Y } } = \boldsymbol { \eta } _ { \boldsymbol { Y } } ^ { \top } \boldsymbol { \mu } ,\tag{5}
$$

where $\pmb { \mu } = ( f _ { \star } ( \pmb { x } _ { 1 } ) , \dots , f _ { \star } ( \pmb { x } _ { N } ) ) ^ { \top }$ . For Example 1, the weight vector is $\mathbf { \eta } _ { \pmb { Y } } ^ { \mathrm { r e g } } : = | \mathcal { I } _ { \pmb { Y } } | ^ { - 1 } \mathbf { 1 } _ { \mathcal { I } _ { \pmb { Y } } } -$ $| \mathcal { J } _ { \pmb { Y } } | ^ { - 1 } \mathbf { 1 } _ { \mathcal { J } _ { \pmb { Y } } } ,$ where $\mathbf { 1 } _ { \mathcal { C } } \in \{ 0 , 1 \} ^ { N }$ is the indicator vector of ${ \mathcal { C } } \subset [ N ]$ . For Example 2, the weight vector is $\pmb { \eta } _ { \pmb { Y } } ^ { \mathrm { t o p } }   : =   n ^ { - 1 } \mathbf { 1 } _ { \mathcal { I } _ { \pmb { Y } } ^ { \mathrm { t o p } , n } }$ . Note that $\eta _ { Y }$ is a random variable that depends on the data $Y$ Naturally, a test statistic for (5) is defined by

$$
T ( \pmb { Y } ) = \pmb { \eta } _ { \pmb { Y } } ^ { \top } \pmb { Y } .
$$

Examples 1 and 2 show typical data-dependent targets covered by our framework. The common feature behind these examples is that the target is constructed after observing the data, through the map $Y \mapsto \eta _ { Y }$ . Our framework covers a broad class of such target-construction rules, formally defined in Appendix D.2. Informally, the required condition is that the construction of $\eta _ { Y }$ can be described by a sequence of piecewise-linear operations. This condition is satisfied, for example, when the weight vector is chosen through comparisons among the observed responses, as long as those comparisons can be characterized as linear inequalities in $Y$ . Thus, the framework includes a wide range of data-dependent targets, with data-independent targets appearing as a special case. The two examples above satisfy this requirement. Appendix A provides several additional examples.

One inference goal is to construct a valid confidence interval for $\Delta \gamma$ using the test statistic $T ( Y )$ . A valid $( 1 - \alpha )$ -confidence interval $C _ { 1 - \alpha } ^ { \Delta } ( Y )$ should satisfy

$$
\mathbb { P } \big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta } ( \mathbf { Y } ) \big ) = 1 - \alpha .\tag{6}
$$

In Example 1, this corresponds to estimating the true performance difference between the highperformance and low-performance regions, while controlling the miscoverage probability at α.

Another inference goal is to construct a valid p-value for testing the hypotheses:

$$
\operatorname { H } _ { 0 , \mathbf { Y } } : \: \Delta _ { \mathbf { Y } } \leq 0 \qquad \operatorname { v s . } \qquad \operatorname { H } _ { 1 , \mathbf { Y } } : \: \Delta _ { \mathbf { Y } } > 0 .\tag{7}
$$

Formally, a valid p-value should satisfy

$$
\mathbb { P } _ { \operatorname { H } _ { 0 } } ( p \leq \alpha ) \leq \alpha \qquad \mathsf { f o r \; a l l } \; \alpha \in ( 0 , 1 ) .\tag{8}
$$

In Example 1, this tests whether the high-performance region significantly outperforms the lowperformance region, rather than reflecting random fluctuation, while controlling the false finding probability at level α.

Although we have focused here on a one-sided test and a two-sided confidence interval, our framework also covers the corresponding inverted procedures, namely the equal-tailed two-sided test and the lower one-sided confidence interval. Appendix B provides their formal definitions and properties.

## 3.3 Why Naive Inference Fails

The key challenge in this post-ADC analysis is that the same response vector Y is used three times in this workflow. First, Y determines the ADC trajectory $\mathcal { T } _ { \mathbf { Y } } = ( \pmb { x } _ { 1 } , \dots , \pmb { x } _ { N } ) , \mathrm { i . e . }$ ., the sequence of queried locations. Thus, the ADC trajectory may tend to select locations with favorable outcomes for $Y$ . For example, in an ADC procedure such as SMBO for maximization, regions with high observed values tend to be explored more intensively, whereas regions that appear low due to random noise may be left underexplored. Second, after this data-driven trajectory has been determined, the same $Y$ are used to define the regions $\mathcal { I } _ { Y }$ and $\mathcal { I } _ { Y }$ , and hence the weight vector $\eta _ { Y }$ , the target $\Delta \gamma$ , and the hypotheses in (7). The important point is that $\eta _ { Y }$ is itself a function of $Y$ . For example, if the regions are chosen so that the observed difference along the ADC trajectory appears large, then the resulting $\eta _ { Y }$ can reflect not only the underlying signal but also favorable random fluctuations in the observed responses. Finally, the same $Y$ are used to compute the test statistic $T ( Y )$ and to perform inference. Naive post-ADC inference ignores these multiple uses of data and treats the queried locations and the weight vector $\eta _ { Y }$ as if they had been fixed in advance. This is a statistically inappropriate procedure, and the validity guarantees in (8) and (6) are no longer guaranteed to hold. As a result, naive post-ADC inference can exhibit inflated type-I error and confidence intervals whose coverage falls below the nominal level. This is the same selection-bias phenomenon studied throughout the selective-inference literature [7, 8]. We will later confirm these failures empirically in $\S \; 6 .$

## 4 Selective Inference for Post-ADC Analysis

As discussed in § 3.3, the main obstacle in post-ADC inference is that the locations of the queried points, the definition of the inferential target, and the test statistic all depend on the same data Y . We now propose a post-ADC inference framework to overcome this obstacle by leveraging SI principles. The key idea is to condition on the selection event that determines the inferential target. Intuitively, conditioning restricts attention to possible response vectors that would lead the ADC algorithm to query the same points in the same order and select the same inferential target. This accounts for the fact that both the acquisition trajectory and the inferential target depend on the observed data.

## 4.1 Conditioning on the Selection Event

In the setup described in § 3.1 and § 3, the data are used to select both the queried trajectory $\mathcal { T } _ { Y }$ and the data-dependent weight vector $\eta _ { Y }$ that defines the inferential target. To account for the bias induced by these data dependencies, we condition on the entire selection process $\mathcal { E } _ { \mathbf { Y } } = ( \mathcal { T } _ { \mathbf { Y } } , \pmb { \eta } _ { \mathbf { Y } } )$ by its realization $\mathcal { E } _ { y }$ and perform inference conditional on the selection event:

$$
\{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } \} = \{ \mathcal { T } _ { \mathbf { Y } } = \mathcal { T } _ { \mathbf { y } } , \; \mathbf { \eta } _ { \mathbf { Y } } = \mathbf { \eta } _ { \mathbf { y } } \} .
$$

We then consider the conditional distribution of the test statistic given the selection event:

$$
T ( \mathbf { Y } ) \; \big | \; \{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } \} .\tag{9}
$$

This conditioning plays two key roles.

**Conditioning on** $\mathcal { T } _ { Y }$ . If the queried trajectory $\mathcal { T } _ { Y }$ were fixed in advance, then Y follows the fixed-mean Gaussian model:

$$
\begin{array} { r } { \pmb { Y } \sim N ( \pmb { \mu } , \Sigma ) , \qquad \pmb { \mu } = ( f _ { \star } ( \pmb { x } _ { 1 } ) , \dots , f _ { \star } ( \pmb { x } _ { N } ) ) ^ { \top } , \qquad \Sigma = \sigma ^ { 2 } I _ { N } . } \end{array}\tag{10}
$$

Conditioning on $\mathcal { T } _ { \pmb { Y } } = \mathcal { T } _ { \pmb { y } }$ therefore restricts the above Gaussian distribution to the subset of Y that reproduce the same queried trajectory ${ \mathcal { T } } _ { y } .$ Although the resulting conditional distribution is not an ordinary Gaussian distribution, it retains the Gaussian density structure, making it substantially more tractable than the unconditional distribution induced by the ADC process.

**Conditioning on** $\eta _ { Y }$ . This fixes the target of inference $\Delta _ { \pmb { Y } } \; = \; \pmb { \eta } _ { \pmb { Y } } ^ { \top } \pmb { \mu }$ and the corresponding hypotheses in (7). For the Example 1 in $\S \; \bar { 3 } . 2$ , fixing $\eta _ { Y }$ is equivalent to fixing the selected high and low regions. Let $\eta = \eta _ { y }$ and $T _ { \pmb { \eta } } ( \pmb { Y } ) = \dot { \pmb { \eta } } ^ { \top } \pmb { Y } .$ . Then the inferential target in (5) is fixed at $\Delta ^ { \mathrm { s e l } } = \pmb { \eta } ^ { \top } \pmb { \mu }$ and the hypotheses in (7) become $\mathrm { H } _ { 0 } : \Delta ^ { \mathrm { s e l } } \leq 0 \; \mathrm { v s . } \; \mathrm { H } _ { 1 } : \Delta ^ { \mathrm { s e l } } > 0$

Thus, after conditioning on the selection event, the statistic of interest $\eta ^ { \top } Y$ becomes a linear function of $Y$ , while the conditional distribution retains the Gaussian density structure restricted to the selected data space. This allows us to characterize the conditional distribution in (9) in a relatively tractable form in $\S \S 5$

## 4.2 Selective p-Values and Confidence Intervals

The conditional distribution in (9) still involves nuisance parameters in addition to the effect $\Delta ^ { \mathrm { s e l } }$ Under (10), decompose the mean vector as

$$
\mathbf { \mu } = \underbrace { \Delta ^ { \operatorname { s e l } } \frac { \Sigma \mathbf { \eta } } { \mathbf { \eta } ^ { \top } \Sigma \mathbf { \eta } } } _ { \mathrm { p a r a m e t e r \: o f \: i n t e r e s t } } + \underbrace { \left( I _ { N } - \frac { \Sigma \mathbf { \eta } \mathbf { \eta } ^ { \top } } { \mathbf { \eta } ^ { \top } \Sigma \mathbf { \eta } } \right) \mathbf { \mu } } _ { \mathrm { n u i s a n c e \: p a r a m e t e r \: ( d e n o t e d \: a s \: \mathbf { \mu } ^ { \operatorname { n u i } } ) } } .\tag{11}
$$

Thus $\Delta ^ { \mathrm { s e l } }$ is the parameter of interest, while $\pmb { \mu } ^ { \mathrm { n u i } }$ collects the nuisance component orthogonal to the selected weight vector. To identify the conditional distribution in (9), we need to eliminate the nuisance parameter, which is difficult to marginalize out. We therefore condition on its sufficient statistic, namely the residual after projection onto the weight-vector direction:

$$
\mathcal { Q } _ { \mathbf { Y } } = \left( I _ { N } - \frac { \Sigma \mathbf { \eta } \mathbf { \eta } ^ { \top } } { \mathbf { \eta } ^ { \top } \Sigma \mathbf { \eta } } \right) \mathbf { Y } .\tag{12}
$$

A formal statement of this sufficient statistic and its proof are provided in Appendix B.1 and C.1 respectively. Therefore, the conditional test statistic used for inference is

$$
T _ { \mathbf { \eta } } ( \mathbf { Y } ) \mid \left\{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \right\} .\tag{13}
$$

The corresponding cumulative distribution function (CDF) of the statistic is defined as

$$
G _ { \Delta } ^ { \mathrm { s e l } } ( t ) = \mathbb { P } _ { \Delta ^ { \mathrm { s e l } } = \Delta } ( T _ { \pmb { \eta } } ( \pmb { Y } ) \leq t   |   \mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } } , \mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } } )   .\tag{14}
$$

The selective p-value for the directional claim in (7) is evaluated at the boundary value $\Delta ^ { \mathrm { s e l } } = 0 ;$

$$
p _ { \mathrm { s e l } } ( \pmb { y } ) = \mathbb { P } _ { \Delta ^ { \mathrm { s e l } } = 0 } ( T _ { \pmb { \eta } } ( \pmb { Y } ) \geq T _ { \pmb { \eta } } ( \pmb { y } )   |   \mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } } , \mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } } )   .\tag{15}
$$

The same conditional distribution also yields a selective confidence interval:

$$
C _ { 1 - \alpha } ^ { \Delta } ( \pmb { y } ) = \big \{ \Delta \in \mathbb { R } : \alpha / 2 \leq G _ { \Delta } ^ { \operatorname { s e l } } ( T _ { \pmb { \eta } } ( \pmb { y } ) ) \leq 1 - \alpha / 2 \big \} .\tag{16}
$$

Appendix B provides the corresponding complementary one-sided and two-sided selective outputs. At this point the inferential outputs are fully specified by selective-inference principles, but their computation still depends on the conditional distribution in (14). The next section shows that the conditional distribution reduces to a truncated normal distribution that can be evaluated exactly.

## 5 Computing Selective p-Values and Confidence Intervals

In this section, we show that, for a broad class of ADC processes, the conditional distribution of the test statistic in (9) admits a closed-form expression, and thus the selective p-values and confidence intervals can be computed exactly under the finite-sample setup.

## 5.1 Conditional Distribution of the Test Statistic

As discussed in $\S \; 4 ,$ after conditioning on the selection event, the distribution for the data Y retains the Gaussian density structure in (10), and the data-dependent selected weight vector η<sub>Y</sub> is fixed at its realized value η. Consequently, the test statistic follows normal distribution, but truncated to the subset of Y that reproduce the same selection event as the observed data. This observation is formalized in the following lemma.

**Lemma 1.** Assume the Gaussian distribution in (10), and let y be the observed realization of Y with $\eta _ { y } \neq \mathbf { 0 }$ . Fix $\eta = \eta _ { y }$ . Define

$$
\boldsymbol { a } = \mathcal { Q } _ { \boldsymbol { y } } , \qquad \boldsymbol { b } = \frac { \Sigma \boldsymbol { \eta } } { \boldsymbol { \eta } ^ { \top } \Sigma \boldsymbol { \eta } } .
$$

Then every response vector on the resulting one-dimensional slice can be written as

$$
\boldsymbol { Y } ( z ) = \boldsymbol { a } + \boldsymbol { b } z , \qquad z = T ( \boldsymbol { Y } ( z ) ) .\tag{17}
$$

$$
\mathcal { Z } = \left\{ z \in \mathbb { R } : \mathcal { E } _ { \pmb { Y } ( z ) } = \mathcal { E } _ { \pmb { y } } \right\} .
$$

Then the conditional distribution $o f T ( Y )$ given $\mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } }$ and $\mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } }$ is a truncated normal distribution:

$$
T ( \mathbf { Y } ) \mid \{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \} \sim \operatorname { T N } ( \Delta ^ { \operatorname { s e l } } , v _ { \mathbf { \eta } } , \mathcal { Z } )
$$

with mean $\Delta ^ { \mathrm { s e l } }$ and variance $v _ { \pmb { \eta } } = \pmb { \eta } ^ { \top } \Sigma \pmb { \eta } ,$ , truncated to $\mathcal { Z } .$

The proof is given in Appendix C.2. Conditioning on the nuisance statistic restricts the response vector to the one-dimensional line $\boldsymbol{Y}(z) = \boldsymbol{a} + \boldsymbol{b}z$ . Preserving the observed ADC trajectory and selected inferential target further restricts z to $\mathcal { Z } ,$ an interval or a finite union of intervals determined by the selection constraints. Appendix D.1 illustrates this construction through a concrete toy example and schematic illustration, while § 5.2 describes the general computation. The selective CDF in (14) is therefore evaluated using the normal distribution truncated to $\mathcal { Z } .$ . The selective $p -$ value in (15) is computed from the upper tail of this distribution under the boundary null, and the selective confidence interval in (16) is obtained by inverting the same CDF. Furthermore, the selective $p -$ value is valid, in the sense that it controls the type-I error under the null hypothesis $\mathrm { H _ { 0 } }$ in $( 7 )$ . Similarly, the confidence interval achieves the valid coverage for the selected effect $\Delta ^ { \mathrm { s e l } }$ . These results are formally stated in the following theorems.

**Theorem 1.** Under the setup of Lemma 1, suppose that $\mathbb { P } ( \pmb { \eta } _ { \pmb { Y } } \neq \pmb { 0 } ) = 1$ . The p-value defined in (15) satisfies

$$
\mathbb { P } _ { \operatorname { H } _ { 0 } } ( p _ { \operatorname { s e l } } ( \mathbf { Y } ) \leq \alpha ) \leq \alpha , \quad \forall \alpha \in ( 0 , 1 ) .\tag{18}
$$

**Theorem 2.** Under the assumptions of Theorem $I ,$ the confidence interval defined in (16) satisfies

$$
\mathbb { P } \big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta } ( \mathbf { Y } ) \big ) = 1 - \alpha , \quad \forall \alpha \in ( 0 , 1 ) .
$$

Their proofs are given in Appendix C.3. Theorems 1 and 2 show that the proposed post-ADC inference enables us to draw insights from ADC data while controlling the probability of false findings at a pre-specified level α. Proposition 2 in Appendix B.2 further proves the stronger statement that, under the simple null hypothesis $\Delta ^ { \mathrm { s e l } } = 0 ,$ the selective $p -$ value is exactly uniform. Appendix B also provides the formal definition and properties of the two-sided selective test and the one-sided lower confidence interval, which are also valid by the same argument as above.

## 5.2 Computation of the Truncation Set Z

To obtain an exact computational procedure from the conditional distribution above, we must determine the set $\mathcal { Z }$ of statistic values z that reproduce the same observed selection event as the observed data. Due to space limitations, we omit the details of how to compute $\mathcal { Z } ;$ see Appendix D and the accompanying code for the full procedure. Roughly speaking, the piecewise-linearity of ADC algorithms and target-construction rules introduced in $\S 2$ and $\S ~ 3$ and formalized in Appendix D.2 imply that the selection event can be represented in the response space by finitely many linear equalities and inequalities in $Y$ . Restricting those constraints to the one-dimensional slice $\boldsymbol{Y}(z)=\boldsymbol{a}+\boldsymbol{b}z$ from Lemma 1 turns the problem of computing $\mathcal { Z }$ into solving finitely many linear inequalities in z. These structural conditions are satisfied by GP-UCB with fixed hyperparameters and the TPE procedure defined in Section 2, with explicit derivations provided in Appendix D.3. Applicability to other ADC procedures depends on whether their complete decision processes satisfy the same conditions. Appendix F.8 further discusses the framework’s implementability and computational cost, including empirical measurements of inference time and memory usage. Existing SI literature has highlighted the usefulness of randomization for stabilizing inferential outputs [11, 28]. Our framework also accommodates a randomized-response extension, in which independent Gaussian noise is added to the responses used for ADC and target construction, while inference is performed using the original responses. This randomized-response extension retains the validity guarantees and is detailed in Appendix E.

## 6 Experiments

We evaluate post-ADC inference on synthetic and real data, assessing type I error, coverage, and power. Unless stated otherwise, we use dimension $d = 3$ , Gaussian noise variance $\sigma ^ { 2 } = 1 , \bar { N _ { \mathrm { i n i t } } } = \dot { 1 0 }$ , and

$N _ { \mathrm { s t e p s } } = 5 0$ , giving $N = N _ { \mathrm { i n i t } } + N _ { \mathrm { s t e p s } }$ samples. We compare TPE (1) and GP-UCB (2), using the high-region-versus-low-region target from $\S 3 .$ Throughout the experiments, we use the randomizedresponse extension introduced in $\bar { \S }   5 . 2$ . Tests use $\alpha = 0 . 0 5$ , intervals use 0.90 coverage, and rates are estimated from 1,000 independent Monte Carlo replicates per configuration. Implementation details are in Appendix F.1. We compare the proposed method (post-ADC) against two baselines: naive, a Z-test without selection correction, and Bonferroni, which corrects for $| \mathcal { X } | ^ { N _ { \mathrm { s t e p s } } } \cdot 3 ^ { N }$ possible trajectories and region selections.

![](images/page_8_chart_1.jpg)

Type I error rate (TPE)

![](images/page_8_chart_3.jpg)

Type I error rate (GP-UCB)

![](images/page_8_chart_5.jpg)

Coverage rate (TPE)

![](images/page_8_chart_7.jpg)

Coverage rate (GP-UCB)

Figure 2: Empirical type I error and coverage across ADC horizons. post-ADC remains close to the nominal levels, while naive is anti-conservative and Bonferroni is conservative. The dashed lines mark the nominal type I error level $\alpha = 0 . 0 5$ and coverage level 0.90; both are identified as Nominal in the shared legend.

![](images/page_8_chart_10.jpg)

Figure 3: Empirical power. post-ADC gains power as the signal increases across six synthetic objective families, while all Bonferroni results (dashed lines) remain near zero.

Table 1: Empirical rejection probability on four real datasets.

| Acquisition Method | Concrete | Gas Turbine (CO) | Gas Turbine (NOx) | Power Plant |
| --- | --- | --- | --- | --- |
| post-ADC | 0.432 | 0.995 | 0.911 | 0.999 |
| ucb Bonferroni | 0.000 | 0.014 | 0.000 | 0.000 |
| post-ADC | 0.396 | 0.989 | 0.918 | 0.929 |
| tpe Bonferroni | 0.000 | 0.058 | 0.000 | 0.000 |

## 6.1 Type I Error and Coverage

Under the global null $f _ { \star } \equiv 0$ , every data-dependent inferential target has zero effect, allowing us to assess type I error and coverage. We vary $\tilde { N _ { \mathrm { s t e p s } } } \in \{ 2 5 , 5 0 , 7 5 , 1 0 0 \}$ and report the rejection probability at $\alpha = 0 . 0 5$ and coverage of nominal 90% confidence intervals in Figure 2. post-ADC stays near the nominal levels, while naive is anti-conservative and Bonferroni is overly conservative, matching Theorem 1 and Theorem 2. Additional dimensionality and hyperparameter sensitivity analyses are provided in Appendices F.4 and F.5, respectively, while interval-width results are reported in Appendix F.3. We also investigate type I error rates under non-Gaussian observation noise and with plug-in estimation of the observation-noise variance (Appendices F.6 and F.7, respectively). These experiments assess empirical robustness beyond the assumptions underlying our exact finite-sample guarantees.

## 6.2 Power Experiments

To evaluate detection performance beyond the global-null setting, we consider six synthetic objective families (sinc, cosine, chirp, gaussian\_bump, nonsmooth\_peak, negative\_forrester), rescaled to [−1, 1] and multiplied by $a \in \{ 1 , 2 , 4 , 8 \}$ ; functional forms are in Appendix F.2. Because naive is anti-conservative under the null (Figure 2), we compare only post-ADC and Bonferroni in Figure 3. Despite the potential power loss from conditioning on the ADC trajectory and selected inferential target, post-ADC gains power as a increases, whereas Bonferroni remains near zero.

## 6.3 Experiments on Real Data

We use four UCI benchmark datasets as black-box objectives, with dataset, feature-selection, and noise-estimation details in Appendix F.9. For each configuration, we run 1,000 bootstrap replicates. Table 1 gives the d = 1 results; post-ADC detects signal on all datasets, whereas Bonferroni is essentially powerless. Because the true effects are unknown and the observation-noise variance is estimated, these experiments do not directly assess calibration under the exact theoretical assumptions. Instead, they illustrate the empirical behavior of the proposed method in realistic settings with noiseestimation. Analogous results for varying d are in Appendix F.9.

## 7 Discussion and Limitations

We introduced post-ADC inference for valid inference after active data collection. The key issue is that the same noisy observations determine both where ADC samples and which statistical question is later tested. By treating this pipeline as a single selection event, we derive exact selective p-values and confidence intervals under the stated assumptions. This enables post hoc inference with selective type I error control and confidence interval coverage. Several scope restrictions remain important. First, the exact theory assumes a finite candidate set. A prespecified grid can be used to discretize a continuous domain, but the exact guarantee then applies to the ADC procedure and inferential target defined on that grid, rather than to quantities defined over the original continuous domain. Second, the exact finite-sample guarantee assumes Gaussian observation noise with known variance. Our additional experiments examine non-Gaussian noise and plug-in variance estimation, but extending exact finite-sample guarantees to these settings remains open. Third, our exact computational formulation applies to ADC and target-construction rules expressible as compositions of finitely many piecewiselinear maps, and to data-dependent linear inferential targets satisfying our structural conditions. This includes the fixed-hyperparameter GP-UCB and ordering-based TPE variants considered here. Learning GP hyperparameters from the same ADC responses and constructing nonlinear inferential targets are natural directions for extending the framework. For procedures and targets outside these structural conditions, approximate selective-inference approaches based on numerical sampling or importance sampling may provide a possible extension [13]. Finally, we have not systematically analyzed power and interval width jointly as functions of the acquisition horizon and candidate-set size. Since changing the candidate set can alter both the acquisition trajectory and the selected target, these effects need not be monotone. A systematic empirical and theoretical investigation remains an important direction for future work.

## Acknowledgments and Disclosure of Funding

This work was supported by RIKEN Junior Research Associate Program and partially supported by JST CREST (Grant Numbers JPMJCR21D3 and JPMJCR22N2), JSPS KAKENHI (Grant Number JP26H02528), and the RIKEN Center for Advanced Intelligence Project (AIP). The authors declare no competing interests.

## References

[1] Donald R Jones, Matthias Schonlau, and William J Welch. Efficient global optimization of expensive black-box functions. Journal of Global optimization, 13(4):455–492, 1998.

[2] Niranjan Srinivas, Andreas Krause, Sham Kakade, and Matthias Seeger. Gaussian process optimization in the bandit setting: no regret and experimental design. In Proceedings of the 27th International Conference on International Conference on Machine Learning, ICML’10, page 1015–1022, Madison, WI, USA, 2010. Omnipress.

[3] James Bergstra, Rémi Bardenet, Yoshua Bengio, and Balázs Kégl. Algorithms for hyperparameter optimization. In Advances in Neural Information Processing Systems 24, pages 2546–2554, 2011.

[4] Frank Hutter, Holger H. Hoos, and Kevin Leyton-Brown. Sequential model-based optimization for general algorithm configuration. In Carlos A. Coello Coello, editor, Learning and Intelligent Optimization, volume 6683 of Lecture Notes in Computer Science, pages 507–523. Springer, 2011.

[5] Peter I. Frazier. Bayesian optimization. In INFORMS TutORials in Operations Research: Recent Advances in Optimization and Modeling of Contemporary Problems, pages 255–278. INFORMS, 2018.

[6] Yoav Benjamini, Ruth Heller, and Daniel Yekutieli. Selective inference in complex research. Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 367(1906):4255–4271, 2009.

[7] William Fithian, Dennis Sun, and Jonathan Taylor. Optimal inference after model selection. arXiv preprint arXiv:1410.2597, 2014.

[8] Jason D Lee, Dennis L Sun, Yuekai Sun, and Jonathan E Taylor. Exact post-selection inference, with application to the lasso. The Annals of Statistics, 44(3):907–927, 2016.

[9] Ryan J Tibshirani, Jonathan Taylor, Richard Lockhart, and Robert Tibshirani. Exact post-selection inference for sequential regression procedures. Journal of the American Statistical Association, 111(514):600–620, 2016.

[10] Jonathan Taylor and Robert Tibshirani. Post-selection inference for-penalized likelihood models. Canadian Journal of Statistics, 46(1):41–61, 2018.

[11] Xiaoying Tian and Jonathan Taylor. Selective inference with a randomized response. The Annals of Statistics, 46(2):679–710, 2018.

[12] Xiaoying Tian and Jonathan Taylor. Asymptotics of selective inference. Scandinavian Journal of Statistics, 44(2):480–499, 2017.

[13] Fan Yang, Rina Foygel Barber, Prateek Jain, and John Lafferty. Selective inference for groupsparse linear models. In Advances in Neural Information Processing Systems, pages 2469–2477, 2016.

[14] Keli Liu, Jelena Markovic, and Robert Tibshirani. More powerful post-selection inference, with application to the lasso. arXiv preprint arXiv:1801.09037, 2018.

[15] Sangwon Hyun, Max G’sell, and Ryan J Tibshirani. Exact post-selection inference for the generalized lasso path. Electronic Journal of Statistics, 12(1):1053–1097, 2018.

[16] Yoav Benjamini. Selective inference: The silent killer of replicability. 2020.

[17] Jonathan Taylor, Richard Lockhart, Ryan J Tibshirani, and Robert Tibshirani. Post-selection adaptive inference for least angle regression and the lasso. arXiv preprint arXiv:1401.3889, 354, 2014.

[18] William Fithian, Jonathan Taylor, Robert Tibshirani, and Ryan Tibshirani. Selective sequential model selection. arXiv preprint arXiv:1512.02565, 2015.

[19] Lucy L Gao, Jacob Bien, and Daniela Witten. Selective inference for hierarchical clustering. Journal of the American Statistical Association, pages 1–11, 2022.

[20] Vo Nguyen Le Duy, Shogo Iwazaki, and Ichiro Takeuchi. Quantifying statistical significance of neural network-based image segmentation by selective inference. Advances in Neural Information Processing Systems, 35:31627–31639, 2022.

[21] Daiki Miwa, Duy Vo Nguyen Le, and Ichiro Takeuchi. Valid p-value for deep learning-driven salient region. In Proceedings of the 11th International Conference on Learning Representation, 2023.

[22] Tomohiro Shiraishi, Tatsuya Matsukawa, Shuichi Nishino, and Ichiro Takeuchi. Statistical test for feature selection pipelines by selective inference. In Forty-second International Conference on Machine Learning, 2025.

[23] Tatsuya Matsukawa, Tomohiro Shiraishi, Shuichi Nishino, Teruyuki Katsuoka, and Ichiro Takeuchi. Statistical test for auto feature engineering by selective inference. In The 28th International Conference on Artificial Intelligence and Statistics, 2025.

[24] Jelena Markovic, Lucy Xia, and Jonathan Taylor. Unifying approach to selective inference with applications to cross-validation. arXiv preprint arXiv:1703.06559, 2017.

[25] Xinkun Nie, Xiaoying Tian, Jonathan Taylor, and James Zou. Why adaptively collected data have negative bias and how to correct for it. In Proceedings of the Twenty-First International Conference on Artificial Intelligence and Statistics, volume 84 of Proceedings of Machine Learning Research, pages 1261–1269. PMLR, 2018.

[26] Tobias Freidling, Qingyuan Zhao, and Zijun Gao. Selective randomization inference for adaptive experiments. arXiv preprint arXiv:2405.07026, 2024.

[27] Jiafeng Chen and Isaiah Andrews. Optimal conditional inference in adaptive experiments. arXiv preprint arXiv:2309.12162, 2023.

[28] Danijel Kivaranovic and Hannes Leeb. A (tight) upper bound for the length of confidence intervals with conditional coverage. Electronic Journal of Statistics, 18(1):1677–1701, 2024.

[29] Erich Leo Lehmann, Joseph P Romano, et al. Testing statistical hypotheses, volume 3. Springer, 1986.

## A Additional Targets of Inference

The main text already discussed two data-dependent target constructions in § 3.2. Our framework applies more widely to any target construction rule, which is formally defined in Appendix D.2. This subsection collects additional examples of targets that fit our framework, including both datadependent and data-independent targets.

**Data-dependent targets.** We summarize two additional data-dependent weight vector families in Table 2. They all fit the same linear form

$$
\Delta _ { y } = \boldsymbol { \eta } _ { y } ^ { \top } \boldsymbol { \mu } .
$$

Table 2: Additional data-dependent target families beyond the two main-text examples.

| # | Name |  | $\mathcal { I } _ { y }$ |
| --- | --- | --- | --- |
| 1 | Top-n vs. bottom-m | $\mathcal { I } _ { \mathcal { Y } } = \mathop { \operatorname { a r g } \operatorname* { m a x } } _ { \| \mathcal { S } \| = n } \sum _ { t \in \mathcal { S } } y _ { t }$ | $\mathcal { J } _ { \mathcal { Y } } = \mathop { \operatorname { a r g } \operatorname* { m i n } } _ { \| \mathcal { S } \| = m } \sum _ { t \in \mathcal { S } } y _ { t } .$ |
| 2 | Winner vs. runner-up | $\mathcal { I } _ { \pmb { y } } = \{ \hat { i } \} ,$ $\hat { i } = \arg \operatorname* { m a x } _ { t \in [ N ] } y _ { t }$ | $\mathcal { J } _ { \pmb { y } } = \{ \tilde { j } \} ,$ $j = \arg \operatorname* { m a x } _ { t \in [ N ] \setminus \{ \hat { i } \} } y _ { t }$ |

**Data-independent targets.** The framework also covers useful data-independent targets, where the weight vector is fixed once the queried design points are fixed. A first example is the observed GP posterior mean at a target location $\pmb { x } ^ { \circ }$

$$
\widehat { \mu } _ { N } ( \pmb { x } ^ { \circ } ) = \pmb { k } _ { N } ( \pmb { x } ^ { \circ } ) ^ { \top } ( K _ { N } + \sigma ^ { 2 } I _ { N } ) ^ { - 1 } \pmb { y } = ( \pmb { \eta } _ { \mathcal { T } } ^ { \mathrm { G P } } ) ^ { \top } \pmb { y } , \qquad \pmb { \eta } _ { \mathcal { T } } ^ { \mathrm { G P } } : = ( K _ { N } + \sigma ^ { 2 } I _ { N } ) ^ { - 1 } \pmb { k } _ { N } ( \pmb { x } ^ { \circ } ) .
$$

A second example is the observed average response over a pre-specified region $\mathcal { R } \subset \mathbb { R } ^ { d }$

$$
\overline { { y } } ( \mathcal { R } ) = \frac { 1 } { | \mathcal { I } ( \mathcal { R } ) | } \sum _ { t \in \mathcal { I } ( \mathcal { R } ) } y _ { t } = ( \mathbf { \eta } _ { \mathcal { T } } ^ { \mathcal { R } } ) ^ { \top } \mathbf { y } , \qquad \mathcal { I } ( \mathcal { R } ) : = \{ t : \; \mathbf { \mathit { x } } _ { t } \in \mathcal { R } \} ,
$$

provided $| \mathcal { I } ( \mathcal { R } ) | > 0 .$

In these data-independent cases, conditioning remains essential because the ADC trajectory depends on the responses, but the selection event can be simplified to $\{ \mathcal { T } _ { \pmb { Y } } = \mathcal { T } _ { \pmb { y } } \}$ . Our framework still yields valid selective tests and confidence intervals for these simpler targets.

## B Formal Selective Inference Statements

This appendix provides the formal statements about the elimination of the nuisance parameter by conditioning on the residual statistic in (12). It also provides the formal definitions and properties of the selective p-values and confidence intervals. The one-sided selective p-value in (15) and the equal-tailed two-sided selective confidence interval in (16) have already been formally defined in $\S \; \bar { 4 } . 2 .$ Therefore, this appendix focuses on the complementary one-sided selective confidence interval and the two-sided selective test, providing their formal definitions and basic properties.

Throughout, let $G _ { \delta } ^ { \mathrm { s e l } } ( \cdot )$ denote the conditional CDF in (14) evaluated at effect value $\delta .$

## B.1 Elimination of Nuisance Parameter

In $\S \; 4 . 2 ,$ we eliminate the nuisance parameter from the conditional distribution by conditioning on an appropriate residual statistic. We formalize that step here.

**Proposition 1** (Nuisance parameter-elimination by conditioning). Let $\eta = \eta _ { y } ,$ and assume the Gaussian model in (10). Define

$$
\mathcal { Q } _ { \mathbf { Y } } = \left( I _ { N } - \frac { \Sigma \mathbf { \eta } \mathbf { \eta } ^ { \top } } { \mathbf { \eta } ^ { \top } \Sigma \mathbf { \eta } } \right) \mathbf { Y } .
$$

Then, for any fixed q, the conditional distribution of ${ } ^ { \cdot } T _ { \pmb { \eta } } ( \pmb { Y } ) = \pmb { \eta } ^ { \top } \pmb { Y }$ given

$$
\mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } } , \qquad \mathcal { Q } _ { \pmb { Y } } = q
$$

depends on the mean parameter µ only through $\Delta ^ { \mathrm { s e l } } = \pmb { \eta } ^ { \top } \pmb { \mu } .$ . In particular, it does not depend on the nuisance component $\pmb { \mu } ^ { \mathrm { n u i } }$ in (11).

The proof is given in Appendix C.1. Proposition 1 shows that the residual obtained after projecting onto the selected weight-vector direction can be conditioned on to remove the nuisance component from the conditional law of the target statistic. Conditioning on $\mathcal { Q } _ { \boldsymbol { Y } } \: = \: \mathcal { Q } _ { \boldsymbol { y } }$ therefore yields a selective distribution for $T _ { \eta } ( Y )$ that depends on the mean parameter only through $\Delta ^ { \mathrm { s e l } }$ . In this sense, $Q _ { Y }$ plays the role of a sufficient statistic for the nuisance parameter. The elimination of nuisance parameters by conditioning is standard in conditional inference [29], and the same residual statistic appears in classical selective inference for linear regression [8, 9].

## B.2 One-Sided Selective Test

The one-sided selective p-value used in the main text is already defined formally in (15). It tests $\mathrm { H _ { 0 } } : \Delta ^ { \mathrm { s e l } } \leq 0$ versus $\mathrm { H _ { 1 } ^ { \hat { \ell } } : \Delta ^ { s e l } > 0 }$ . Its validity is established in Theorem 1; we also provide the stronger exact-uniformity statement.

**Proposition 2** (Validity of the one-sided selective test). Under the assumptions of Theorem 1, the test that rejects for small values of the induced p-value $p _ { \mathrm { s e l } } ( Y )$ is exactly uniform under the simple null hypothesis and valid for the composite null. In particular, for every $\alpha \in ( 0 , 1 )$

$$
\mathbb { P } _ { \Delta ^ { \operatorname { s e l } } = 0 } ( p _ { \operatorname { s e l } } ( \mathbf { Y } ) \leq \alpha \operatorname { | } \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } ) = \alpha \qquad { a . s . } ,\tag{19}
$$

and hence

$$
\mathbb { P } _ { \Delta ^ { \mathrm { s e l } } = 0 } ( p _ { \mathrm { s e l } } ( \pmb { Y } ) \leq \alpha ) = \alpha .\tag{20}
$$

Consequently,

$$
\mathbb { P } _ { \operatorname { H } _ { 0 } } ( p _ { \operatorname { s e l } } ( \mathbf { Y } ) \leq \alpha \operatorname { | } \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } ) \leq \alpha \qquad { a . s . } ,
$$

and hence

$$
\mathbb { P } _ { \operatorname { H } _ { 0 } } ( p _ { \operatorname { s e l } } ( \mathbf { Y } ) \leq \alpha ) \leq \alpha .
$$

## B.3 One-Sided Selective Confidence Interval

As noted at the end of § 4.1, the same conditional distribution also supports the inversion of the directional selective test to a lower one-sided selective confidence interval.

**Definition 1** (Lower one-sided selective confidence interval). The lower one-sided selective confidence interval for the effect is obtained by inverting the family of one-sided tests $\mathrm { H _ { 0 } } : \Delta ^ { \mathrm { s e l } } \leq \delta$ versus $\mathrm { H } _ { 1 } : \Delta ^ { \mathrm { s e l } } > \delta ,$ , namely

$$
C _ { 1 - \alpha } ^ { \Delta , + } ( \pmb { y } ) = \left\{ \delta \in \mathbb { R } : G _ { \delta } ^ { \mathrm { s e l } } ( T ( \pmb { y } ) ) \leq 1 - \alpha \right\} .\tag{21}
$$

**Proposition 3** (Properties of the lower one-sided selective confidence interval). Under the assumptions of Theorem 1, the set $C _ { 1 - \alpha } ^ { \Delta , + } ( \boldsymbol { y } )$ is a lower interval for each observed response vector y, and the induced interval $C _ { 1 - \alpha } ^ { \Delta , + } ( Y )$ has exact coverage both conditionally and marginally. Writing $\Delta _ { \boldsymbol { Y } } = \boldsymbol { \eta } _ { \boldsymbol { Y } } ^ { \top } \boldsymbol { \mu }$ for the effect, we have

$$
\mathbb { P } \Big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta , + } ( \mathbf { Y } ) \: \Big | \: \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \Big ) = 1 - \alpha \qquad { a . s . } ,\tag{22}
$$

and therefore

$$
\mathbb { P } \Big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta , + } ( \mathbf { Y } ) \Big ) = 1 - \alpha .\tag{23}
$$

## B.4 Two-Sided Selective Test

The same conditional distribution also supports an equal-tailed two-sided selective test of the point null.

**Definition 2** (Equal-tailed two-sided selective test). The equal-tailed two-sided selective p-value for testing $\mathrm { H _ { 0 } } : \dot { \Delta } ^ { \mathrm { s e l } } = 0$ versus $\mathrm { H _ { 1 } } : \Delta ^ { \mathrm { s e l } } \neq 0$ is

$$
p _ { \mathrm { s e l } } ^ { \mathrm { t s } } ( \pmb { y } ) = 2 \operatorname* { m i n } \bigl \{ G _ { 0 } ^ { \mathrm { s e l } } ( T ( \pmb { y } ) )   , 1 - G _ { 0 } ^ { \mathrm { s e l } } ( T ( \pmb { y } ) ) \bigr \}   .
$$

**Proposition 4** (Validity of the equal-tailed two-sided selective test). Under the assumptions of Theorem 1, the test that rejects for small values of $[ p _ { \mathrm { s e l } } ^ { \mathrm { t s } } ( Y )$ is exactly uniform under the point null, both conditionally and marginally. In particular, for every $\left[ \alpha \in (0,1) \right.$

$$
\mathbb { P } _ { \Delta ^ { \mathrm { s e l } } = 0 } \big ( p _ { \mathrm { s e l } } ^ { \mathrm { t s } } ( \boldsymbol { Y } ) \leq \alpha   \big |   \mathcal { E } _ { \boldsymbol { Y } } , \mathcal { Q } _ { \boldsymbol { Y } } \big ) = \alpha \qquad \mathit { a . s . , }\tag{24}
$$

and hence

$$
\mathbb { P } _ { \Delta ^ { \mathrm { s e l } } = 0 } \big ( p _ { \mathrm { s e l } } ^ { \mathrm { t s } } ( \pmb { Y } ) \leq \alpha \big ) = \alpha .\tag{25}
$$

## B.5 Two-Sided Selective Confidence Interval

The equal-tailed two-sided selective confidence interval used in the main text is already defined formally in (16). Equivalently, it can be written as the inversion of the equal-tailed two-sided selective tests:

$$
C _ { 1 - \alpha } ^ { \Delta } ( \pmb { y } ) = \left\{ \delta \in \mathbb { R } : 2 \operatorname* { m i n } \bigl \{ G _ { \delta } ^ { \mathrm { s e l } } ( T ( \pmb { y } ) )   , 1 - G _ { \delta } ^ { \mathrm { s e l } } ( T ( \pmb { y } ) ) \bigr \} \geq \alpha \right\} .\tag{26}
$$

**Proposition 5** (Properties of the two-sided selective confidence interval). Under the assumptions of Theorem 1, the set $C _ { 1 - \alpha } ^ { \Delta } ( y )$ is an interval for each observed response vector y, and the induced interval $C _ { 1 - \alpha } ^ { \Delta } ( Y )$ has exact coverage both conditionally and marginally. Writing $\Delta _ { \pmb { Y } } = \pmb { \eta } _ { \pmb { Y } } ^ { \top } \pmb { \mu } \mathit { f o r }$ the effect, we have

$$
\mathbb { P } \big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta } ( \mathbf { Y } ) \left| \right. \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \big ) = 1 - \alpha \qquad { a . s . , }\tag{27}
$$

and therefore

$$
\mathbb { P } \big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta } ( \mathbf { Y } ) \big ) = 1 - \alpha .\tag{28}
$$

## C Proofs

## C.1 Proof of Proposition 1

Proof. Under the Gaussian model in (10), let

$$
T _ { \pmb { \eta } } ( \pmb { Y } ) = \pmb { \eta } ^ { \top } \pmb { Y } , \qquad v _ { \pmb { \eta } } = \pmb { \eta } ^ { \top } \Sigma \pmb { \eta } ,
$$

and define

$$
\mathcal { Q } _ { \mathbf { Y } } = \left( I _ { N } - \frac { \Sigma \mathbf { \eta } \mathbf { \eta } ^ { \top } } { v _ { \mathbf { \eta } } } \right) \mathbf { Y } .
$$

Then

$$
\operatorname { C o v } ( \mathcal { Q } _ { \mathbf { Y } } , T _ { \mathbf { \eta } } ( \mathbf { Y } ) ) = \left( I _ { N } - \frac { \Sigma \mathbf { \eta } \mathbf { \eta } ^ { \top } } { v _ { \mathbf { \eta } } } \right) \Sigma \mathbf { \eta } = 0 .
$$

Since $( T _ { \pmb { \eta } } ( \pmb { Y } ) , \mathcal { Q } _ { \pmb { Y } } )$ is jointly Gaussian, it follows that $T _ { \eta } ( Y )$ and $Q _ { Y }$ are independent. Moreover,

$$
T _ { \mathbf { \eta } } ( \mathbf { Y } ) \sim N \big ( \Delta ^ { \operatorname { s e l } } , v _ { \mathbf { \eta } } \big ) , \qquad \Delta ^ { \operatorname { s e l } } = \mathbf { \eta } ^ { \top } \mathbf { \mu } .
$$

For any fixed q, every vector z satisfying $\mathcal { Q } _ { z } = q$ can be written as

$$
\boldsymbol { z } = \frac { \Sigma \boldsymbol { \eta } } { v _ { \boldsymbol { \eta } } } t + q , \qquad t = T _ { \boldsymbol { \eta } } ( \boldsymbol { z } ) .
$$

Therefore, after conditioning on both $\mathcal { Q } _ { Y } = q$ and the selection event $\mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } }$ , the conditional density of $T _ { \eta } ( Y )$ is proportional to

$$
\mathbf { 1 } \bigl \{ \mathcal { E } _ { \Sigma \mathbf { \eta } t / v _ { \mathbf { \eta } } + q } = \mathcal { E } _ { \mathbf { y } } \bigr \} \operatorname { e x p } \biggl \{ - \frac { ( t - \Delta ^ { \operatorname { s e l } } ) ^ { 2 } } { 2 v _ { \mathbf { \eta } } } \biggr \} \: .
$$

The normalizing constant depends on the truncation region induced by the selection event, but it depends on the mean parameter only through $\Delta ^ { \mathrm { s e l } }$ . Hence the nuisance parameter is eliminated by conditioning on $Q _ { Y }$ □

## C.2 Proof of Lemma 1

Proof. Fix the observed selection event, and let $\eta = \eta _ { y }$ so that $\mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } }$ implies $\eta _ { Y } = \eta$ . Let $f ^ { \mathrm { p r e } }$ denote densities under the pre-selection Gaussian distribution from $\S \; 4 . \Tilde { 2 }$

For notational simplicity, let $v _ { \pmb { \eta } } = \pmb { \eta } ^ { \top } \Sigma \pmb { \eta }$ , and define

$$
T _ { \pmb { \eta } } ( \pmb { Y } ) : = \pmb { \eta } ^ { \top } \pmb { Y } .
$$

Under the conditioning on $\mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } }$ , we have

$$
\mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \iff \left( I _ { N } - \frac { \Sigma \mathbf { \eta } \mathbf { \eta } ^ { \top } } { v _ { \mathbf { \eta } } } \right) \mathbf { Y } = \mathcal { Q } _ { \mathbf { y } } \iff \mathbf { Y } = \mathbf { a } + \mathbf { b } z
$$

for $z = \pmb { \eta } ^ { \top } \pmb { Y } \in \mathbb { R }$

Hence,

$$
\begin{aligned} { \left\{ \mathbf { Y } \in \mathbb { R } ^ { N } : \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \right\} } & { { } = \left\{ \mathbf { Y } \in \mathbb { R } ^ { N } : \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \mathbf { Y } = \mathbf { a } + \mathbf { b } z , z \in \mathbb { R } \right\} } \\ { } & { { } = \left\{ \mathbf { Y } = \mathbf { a } + \mathbf { b } z \in \mathbb { R } ^ { N } : \mathcal { E } _ { \mathbf { a } + \mathbf { b } z } = \mathcal { E } _ { \mathbf { y } } , \; z \in \mathbb { R } \right\} } \\ { } & { { } = \left\{ \mathbf { Y } = \mathbf { a } + \mathbf { b } z \in \mathbb { R } ^ { N } : z \in \mathcal { Z } \right\} , } \\ \end{aligned}
$$

where

$$
\mathcal { Z } : = \left\{ z \in \mathbb { R } : \mathcal { E } _ { \pmb { a } + \pmb { b } z } = \mathcal { E } _ { \pmb { y } } \right\} .
$$

This proves (17).

Under the pre-selection Gaussian distribution, $T _ { \eta } ( Y )$ and $Q _ { Y }$ are jointly Gaussian. Their covariance is

$$
\operatorname { C o v } ( T _ { \mathbf { \eta } } ( \mathbf { Y } ) , \mathcal { Q } _ { \mathbf { Y } } ) = \mathbf { \eta } ^ { \top } \Sigma \left( I _ { N } - \frac { \Sigma \mathbf { \eta } \mathbf { \eta } ^ { \top } } { v _ { \mathbf { \eta } } } \right) ^ { \top } = \mathbf { 0 } ^ { \top } .
$$

Therefore, $T _ { \eta } ( Y )$ and $Q _ { Y }$ are independent under the pre-selection Gaussian distribution, and hence

$$
\boldsymbol { f } _ { T _ { \boldsymbol { \eta } } ( \boldsymbol { Y } ) , \; \mathcal { Q } _ { \boldsymbol { Y } } } ^ { \mathrm { p r e } } ( t , q ) = \boldsymbol { f } _ { T _ { \boldsymbol { \eta } } ( \boldsymbol { Y } ) } ^ { \mathrm { p r e } } ( t )   \boldsymbol { f } _ { \mathcal { Q } _ { \boldsymbol { Y } } } ^ { \mathrm { p r e } } ( q ) ,
$$

and therefore

$$
\boldsymbol { f } _ { T _ { \boldsymbol { \eta } } ( \boldsymbol { Y } ) | \mathcal { Q } _ { \boldsymbol { Y } } = \mathcal { Q } _ { \boldsymbol { y } } } ^ { \mathrm { p r e } } ( t ) = \boldsymbol { f } _ { T _ { \boldsymbol { \eta } } ( \boldsymbol { Y } ) } ^ { \mathrm { p r e } } ( t ) .
$$

Also,

$T _ { \pmb { \eta } } ( \pmb { Y } ) \sim \mathcal { N } ( \Delta ^ { \mathrm { s e l } } , v _ { \pmb { \eta } } ) \qquad \mathrm { u n d e r \; t h e \; p r e \mathrm { - s e l e c t i o n \; G a u s s i a n \; d i s t r i b u t i o n } } .$

Since

$$
\left\{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \; \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \right\} = \left\{ T _ { \mathbf { \eta } } ( \mathbf { Y } ) \in \mathcal { Z } , \; \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \right\} ,
$$

the actual conditional distribution is obtained by restricting the pre-selection Gaussian density to the set $T _ { \pmb { \eta } } ( \pmb { Y } ) \in \mathcal { Z }$ . Therefore, for $t \in \mathbb { R }$ ,

$$
\begin{aligned} { f _ { \left. T _ { \pmb { \eta } } ( \pmb { Y } ) \right| \mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } } , \left. \mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } } \right. } ( t ) } \\ { = } & { { } \frac { f _ { \left. T _ { \pmb { \eta } } ( \pmb { Y } ) \right| \mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } } } ^ { \mathrm { p r e } } ( t ) \left. \mathbf { 1 } \{ t \in \mathcal { Z } \} \right. } { \displaystyle \int _ { \mathcal { Z } } f _ { \left. T _ { \pmb { \eta } } ( \pmb { Y } ) \right| \mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } } } ^ { \mathrm { p r e } } ( u )   d u } } \\ { = } & { { } \frac { f _ { \left. T _ { \pmb { \eta } } ( \pmb { Y } ) \right. } ^ { \mathrm { p r e } } ( t ) \mathbf { 1 } \{ t \in \mathcal { Z } \} } { \displaystyle \int _ { \mathcal { Z } } f _ { \left. T _ { \pmb { \eta } } ( \pmb { Y } ) \right. } ^ { \mathrm { p r e } } ( u )   d u } } \\ { = } & { { } \left. f _ { \left. \mathrm { T N } \left( \Delta ^ { \mathrm { s e l } } , v _ { \pmb { \eta } } , \mathcal { Z } \right) \right. } ( t ) . \right. } \end{aligned}
$$

Finally, on the event $\mathcal { E } _ { \pmb { Y } } = \mathcal { E } _ { \pmb { y } }$ , we have $\pmb { \eta } _ { \pmb { Y } } = \pmb { \eta } _ { \pmb { y } } = \pmb { \eta } ,$ , and hence

$$
T ( \pmb { Y } ) = T _ { \pmb { \eta } } ( \pmb { Y } ) .
$$

Therefore,

$$
T ( \mathbf { Y } ) \mid \{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \} \sim \operatorname { T N } ( \Delta ^ { \operatorname { s e l } } , v _ { \mathbf { \eta } } , \mathcal { Z } ) .
$$

This proves the claim.

## C.3 Proof of Theorem 1

Proof. Fix the observed selection event and the sufficient statistic for the observable nuisance parameter. By Lemma 1, the conditional distribution of $T ( Y )$ is a truncated normal distribution with mean $\Delta ^ { \mathrm { s e l } }$ , variance $v _ { \eta } ,$ and truncation set ${ \mathcal { Z } } .$ Under the null hypothesis $( 7 )$ , we have $\Delta ^ { \mathrm { s e l } } \leq 0$ . Let $f _ { \Delta , z }$ denote the corresponding density.

For $\Delta _ { 1 } > \Delta _ { 0 }$ and $t \in \mathcal { Z }$ ,

$$
\frac { f _ { \Delta _ { 1 } , \mathcal { Z } } ( t ) } { f _ { \Delta _ { 0 } , \mathcal { Z } } ( t ) } = C ( \Delta _ { 0 } , \Delta _ { 1 } , \mathcal { Z } ) \operatorname { e x p } \biggl ( \frac { ( \Delta _ { 1 } - \Delta _ { 0 } ) t } { v _ { \mathbf { \eta } } } \biggr ) \: ,
$$

where $C ( \Delta _ { 0 } , \Delta _ { 1 } , \mathcal { Z } )$ does not depend on t. Hence this family has a monotone likelihood ratio in the statistic t, and is therefore stochastically increasing in $\Delta$ . In particular, if $\bar { F } _ { \Delta , \mathcal { Z } } ( t ) = \mathbb { P } _ { \Delta } \big ( T \geq t \mid$ $T \in \mathcal { Z } )$ denotes the truncated upper-tail probability, then

$$
\bar { F } _ { \Delta , \mathcal { Z } } ( t ) \leq \bar { F } _ { 0 , \mathcal { Z } } ( t ) \qquad \mathrm { f o r \; a l l \; } \Delta \leq 0 \; \mathrm { a n d \; } t \in \mathcal { Z } .\tag{29}
$$

The selective $p -$ value in (15) is exactly $p _ { \mathrm { s e l } } ( \pmb { y } )   =   \bar { F } _ { 0 , \mathcal { Z } } ( T ( \pmb { y } ) )$ , that is, the upper-tail probability under the least-favorable null value $\Delta ^ { \mathrm { s e l } } = 0$

Now fix $\alpha \in ( 0 , 1 )$ , and let $c _ { \alpha }$ satisfy

$$
\bar { F } _ { 0 , \mathcal { Z } } ( c _ { \alpha } ) = \alpha .
$$

Under the simple null hypothesis $\Delta ^ { \mathrm { s e l } } = 0$ , the conditional distribution of $T ( Y )$ is the truncated normal distribution indexed by $\Delta = 0$ , so the probability-integral transform gives exact uniformity:

$$
\begin{aligned} { \mathbb { P } _ { \Delta ^ { \operatorname { s e l } } = 0 } \big ( p _ { \operatorname { s e l } } ( \mathbf { Y } ) \leq \alpha \left| \right. \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \big ) } & { { } = \mathbb { P } _ { 0 } \big ( T ( \mathbf { Y } ) \geq c _ { \alpha } \mid T ( \mathbf { Y } ) \in \mathcal { Z } \big ) } \\ { } & { { } = \bar { F } _ { 0 , \mathcal { Z } } ( c _ { \alpha } ) = \alpha , } \\ \end{aligned}
$$

which proves the exact-uniformity claims in (19) and (20).

For the composite null $\Delta ^ { \mathrm { s e l } } \leq 0$ , conditionally on the observed selection event and the sufficient statistic for the observable nuisance parameter,

$$
\begin{aligned} { \mathbb { P } _ { \operatorname { H } _ { 0 } } \big ( p _ { \operatorname { s e l } } ( \mathbf { Y } ) \leq \alpha \operatorname { \big | } \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \big ) } & { { } = \mathbb { P } _ { \Delta } \big ( T ( \mathbf { Y } ) \geq c _ { \alpha } \mid T ( \mathbf { Y } ) \in \mathcal { Z } \big ) } \\ { } & { { } = \bar { F } _ { \Delta , \mathcal { Z } } ( c _ { \alpha } ) } \\ { } & { { } \leq \bar { F } _ { 0 , \mathcal { Z } } ( c _ { \alpha } ) = \alpha , } \\ \end{aligned}
$$

where the inequality follows from (29). Taking expectations over the sufficient statistic for the observable nuisance parameter and the selection event preserves the inequality and yields

$$
\mathbb { P } _ { \operatorname { H } _ { 0 } } \big ( p _ { \operatorname { s e l } } ( \mathbf { Y } ) \leq \alpha \big ) \leq \alpha .
$$

This proves (18).

□

## C.4 Proof of Proposition 3, Proposition 4, Theorem $2 ,$ and Proposition 5

Proof. Fix the observed values of $( \mathcal { E } _ { \boldsymbol { Y } } , \mathcal { Q } _ { \boldsymbol { Y } } )$ . By Lemma 1, the conditional distribution of $T ( Y )$ is a truncated normal family with mean parameter $\Delta$ , variance $v _ { \eta } ,$ and truncation set $\mathcal { Z } .$ As in the proof of Theorem 1, this family has a monotone likelihood ratio in the statistic $T ,$ hence is stochastically increasing in $\Delta$ . Therefore, for fixed $T ( \pmb { y } )$ , the conditional CDF $G _ { \Delta } ^ { \mathrm { s e l } } ( T ( { \pmb y } ) )$ is continuous and nonincreasing in $\Delta .$ . Since the conditional distribution shifts to the right as $\Delta$ increases, we also have

$$
G _ { \Delta } ^ { \operatorname { s e l } } ( T ( \boldsymbol { y } ) ) \to 1 \quad \mathrm { a s } \; \Delta \to - \infty , \qquad G _ { \Delta } ^ { \operatorname { s e l } } ( T ( \boldsymbol { y } ) ) \to 0 \quad \mathrm { a s } \; \Delta \to \infty .
$$

Hence the acceptance set in (21) is a lower interval, and the acceptance set in (16) is an interval.

For the two-sided interval, the inversion identity in (26) is immediate from the scalar equivalence

$$
2 \operatorname* { m i n } \{ u , 1 - u \} \geq \alpha \iff \frac { \alpha } { 2 } \leq u \leq 1 - \frac { \alpha } { 2 } .
$$

Now evaluate that interval at the true effect $\Delta = \Delta _ { Y }$ . Because the truncated normal distribution is continuous, the probability integral transform yields

$$
G _ { \Delta _ { \mathbf { Y } } } ^ { \mathrm { s e l } } ( T ( \mathbf { Y } ) ) \sim \mathrm { U n i f } ( 0 , 1 ) \qquad \mathrm { c o n d i t i o n a l l y \; o n \; } ( \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } ) .\tag{30}
$$

Hence

$$
\begin{aligned} { \mathbb { P } \Big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta , + } ( \mathbf { Y } ) \: \Big | \: \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \Big ) } & { { } = \mathbb { P } \big ( G _ { \Delta _ { \mathbf { Y } } } ^ { \operatorname { s e l } } ( T ( \mathbf { Y } ) ) \leq 1 - \alpha \: \big | \: \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \big ) } \\ { } & { { } = 1 - \alpha , } \\ \end{aligned}
$$

which proves (22). Likewise,

$$
\begin{aligned} { \mathbb { P } \big ( \Delta _ { \mathbf { Y } } \in C _ { 1 - \alpha } ^ { \Delta } ( \mathbf { Y } ) \left| \right. \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \big ) } & { { } = \mathbb { P } \Big ( \frac { \alpha } { 2 } \leq G _ { \Delta _ { \mathbf { Y } } } ^ { \operatorname { s e l } } ( T ( \mathbf { Y } ) ) \leq 1 - \frac { \alpha } { 2 } \left| \right. \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \Big ) } \\ { } & { { } = 1 - \alpha , } \\ \end{aligned}
$$

which proves (27).

Taking expectations of (22) and (27) over $( \mathcal { E } _ { \boldsymbol { Y } } , \mathcal { Q } _ { \boldsymbol { Y } } )$ yields (23) and (28). Under the point null $\Delta ^ { \mathrm { s e l } } = 0 .$ , (30) becomes $G _ { 0 } ^ { \mathrm { s e l } } ( T ( \pmb { Y } ) ) \sim \mathrm { U n i f } ( 0 , 1 )$ conditionally on $( \mathcal { E } _ { \boldsymbol { Y } } , \mathcal { Q } _ { \boldsymbol { Y } } )$ . Therefore,

$$
\begin{aligned} { \mathbb { P } _ { \Delta ^ { \operatorname { s e l } } = 0 } \big ( p _ { \operatorname { s e l } } ^ { \operatorname { t s } } ( \mathbf { Y } ) \leq \alpha \operatorname { \big | } \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \big ) } & { { } = \mathbb { P } _ { \Delta ^ { \operatorname { s e l } } = 0 } \Big ( G _ { 0 } ^ { \operatorname { s e l } } ( T ( \mathbf { Y } ) ) \leq \frac { \alpha } { 2 } \operatorname { \big | } \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \Big ) } \\ { } & { { } \quad + \mathbb { P } _ { \Delta ^ { \operatorname { s e l } } = 0 } \Big ( G _ { 0 } ^ { \operatorname { s e l } } ( T ( \mathbf { Y } ) ) \geq 1 - \frac { \alpha } { 2 } \operatorname { \big | } \mathcal { E } _ { \mathbf { Y } } , \mathcal { Q } _ { \mathbf { Y } } \Big ) } \\ { } & { { } = \alpha , } \\ \end{aligned}
$$

which proves (24). Taking expectations yields (25). The statement in Theorem 2 is exactly the marginal coverage property in (28). □

## D Computation of the Interval Set Z

## D.1 A Toy Example

To give intuition for why the conditional distribution in our setting becomes truncated normal, we start with the smallest example that already mirrors the setting summarized in $\S 2$ and $\S ~ 3$ . Fix $\mathcal { X } = \{ \pmb { x } ^ { ( 1 ) } , \pmb { x } ^ { ( 2 ) } , \pmb { x } ^ { ( 3 ) } \}$ and a collection budget $N = 2$ . The first query is always $\pmb { x } _ { 1 } = \pmb { x } ^ { ( 1 ) }$ , and for $\mathcal { D } _ { 1 } = \{ ( \pmb { x } _ { 1 } , Y _ { 1 } ) \}$ define

$$
\mathcal { A } ^ { \operatorname { A D C } } ( \mathcal { D } _ { 1 } ) = \left\{ \begin{matrix} { \pmb { x } ^ { ( 2 ) } , } & { Y _ { 1 } < 0 , } \\ { \pmb { x } ^ { ( 3 ) } , } & { Y _ { 1 } \geq 0 . } \\ \end{matrix} \right.
$$

Equivalently, the queried trajectory is $( { \pmb x } ^ { ( 1 ) } , { \pmb x } ^ { ( 2 ) } )$ when $Y _ { 1 } < 0$ and $( { \pmb x } ^ { ( 1 ) } , { \pmb x } ^ { ( 3 ) } )$ when $Y _ { 1 } \geq 0$ . This is the simplest example of a piecewise-constant ADC map in § 2: for the fixed first query, the update is constant on the two halfspaces $\{ Y _ { 1 } < 0 \}$ and $\{ Y _ { 1 } \geq \bar { 0 } \}$ . As in § 4, once the realized trajectory is fixed, the realized observed response vector is Gaussian, $\boldsymbol{Y} = (Y_1, Y_2)^{\top} \sim N(\boldsymbol{\mu}, I_2)$ , where $Y _ { 2 }$ denotes the second response on the realized branch.

Next define the target-construction map $G : \mathbb { R } ^ { 2 } \rightarrow \mathbb { R } ^ { 2 }$ by selecting the larger observed response:

$$
\pmb { \eta } _ { \pmb { Y } } = G ( \pmb { Y } ) = \left\{ \begin{matrix} { ( 0 , 1 ) ^ { \top } , } & { Y _ { 2 } \geq Y _ { 1 } , } \\ { ( 1 , 0 ) ^ { \top } , } & { Y _ { 1 } > Y _ { 2 } . } \\ \end{matrix} \right.
$$

Then the target and test statistic from $\S \; 3$ are $\Delta _ { \pmb { Y } } = \pmb { \eta } _ { \pmb { Y } } ^ { \top } \pmb { \mu }$ and $T ( \pmb { Y } ) = \pmb { \eta } _ { \pmb { Y } } ^ { \top } \pmb { Y }$ . This is the simplest example of a piecewise-constant target-construction map in § 3, because G is constant on the two halfspaces $\{ Y _ { 2 } \geq Y _ { 1 } \}$ and $\{ Y _ { 1 } > Y _ { 2 } \}$

Now we consider the conditional distribution $T _ { \mathbf { \eta } } ( \mathbf { Y } ) \; \Big | \; \big \{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \; \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \big \}$ in (13).

Because the pair $( \mathcal { T } _ { y } , \eta _ { y } )$ has four possible realizations, the selection event has four branches, each of which corresponds to a different constraint on $Y$ . Figure 4 summarizes these four cases. If $\pmb { \eta } = ( 0 , 1 ) ^ { \top }$ , then $T _ { \pmb { \eta } } ( \pmb { Y } ) = Y _ { 2 }$ and $\mathcal { Q } _ { \mathbf { Y } } = ( Y _ { 1 } , 0 ) ^ { \top }$ , so conditioning on $\mathcal { Q } _ { \pmb { Y } } = \mathcal { Q } _ { \pmb { y } }$ fixes $Y _ { 1 } = y _ { 1 }$ The trajectory condition then contributes only the already-fixed sign of $y _ { 1 }$ , while the remaining event $\eta _ { Y }   =   \eta$ is simply $Y _ { 2 } \; \geq \; y _ { 1 }$ . Hence the admissible set is $\tilde { \mathcal { Z } }   =   [ \dot { y } _ { 1 } , \infty )$ . If $\pmb { \eta }   =   \left( 1 , 0 \right) ^ { \mp }$ then $T _ { \pmb { \eta } } ( \pmb { Y } ) \: = \: Y _ { 1 }$ and $\mathcal { Q } _ { \boldsymbol { Y } } \; = \; ( 0 , Y _ { 2 } ) ^ { \top }$ , so conditioning fixes $Y _ { 2 } \; = \; y _ { 2 }$ The event $\eta _ { Y }   =   \eta$ becomes $Y _ { 1 } > y _ { 2 } ,$ and the trajectory condition contributes $Y _ { 1 } < 0$ when the observed trajectory is $( { \pmb x } ^ { ( 1 ) } , { \pmb x } ^ { ( 2 ) } )$ and $Y _ { 1 } \geq 0$ when it is $( { \pmb x } ^ { ( 1 ) } , { \pmb x } ^ { ( 3 ) } )$ . Therefore $\mathcal { Z } = ( y _ { 2 } , 0 )$ in the former case and $\mathcal { Z } \doteq [ \operatorname* { m a x } \{ 0 , y _ { 2 } \} , \infty )$ in the latter.

| η<sub>y</sub> = (0, 1)⊤ | η<sub>y</sub> = (1, 0)⊤ |
| --- | --- |
| Y<sub>2</sub> ≥ y<sub>1</sub> | y<sub>2</sub> &lt; Y<sub>1</sub> &lt; 0 |
| T<sub>y</sub> = (1, 2) ⇐⇒ | ⇐⇒ |
| Z = [y<sub>1</sub>, ∞) | Z = (y<sub>2</sub>, 0) |
| Y<sub>2</sub> ≥ y<sub>1</sub> | Y<sub>1</sub> ≥ 0, Y<sub>1</sub> > y<sub>2</sub> |
| T<sub>y</sub> = (1, 3) ⇐⇒ | ⇐⇒ |
| Z = [y<sub>1</sub>, ∞) | Z = [max{0, y<sub>2</sub>}, ∞) |

![](images/page_18_image_1.jpg)

Figure 4: Toy example summary. Left: The four possible realizations of the selection event by trajectory and selected weight vector, with each cell showing the corresponding constraint and the truncation set. Right: A schematic illustration for the branch $\mathbf { \tilde { \mathcal { T } } } _ { \pmb { y } } = ( 1 , 2 )$ and $\tilde { \pmb { \eta } _ { y } } = ( 1 , 0 ) ^ { \top }$

Thus

$$
T _ { \mathbf { \eta } } ( \mathbf { Y } ) \mid \left\{ \mathcal { E } _ { \mathbf { Y } } = \mathcal { E } _ { \mathbf { y } } , \; \mathcal { Q } _ { \mathbf { Y } } = \mathcal { Q } _ { \mathbf { y } } \right\} \sim \operatorname { T N } ( \Delta ^ { \operatorname { s e l } } , 1 , \mathcal { Z } ) ,
$$

which is a truncated normal distribution with mean $\Delta ^ { \mathrm { s e l } } = \pmb { \eta } ^ { \top } \pmb { \mu }$ and variance $\pmb { \eta } ^ { \top } I _ { 2 } \pmb { \eta } = 1$ , truncated to the set Z defined above.

This simple example gives intuition for the general case: after conditioning on the selection event and the sufficient statistic for the nuisance parameter, the conditional distribution of the test statistic becomes a one-dimensional Gaussian distribution truncated to a set Z that can be represented by a finite collection of linear inequalities.

## D.2 A Sufficient Condition for Computing Z

Our framework enables the exact computation of Z for a wide class of problems, including many widely used ADC algorithms and target-construction rules, provided that they satisfy the piecewiseconstant properties in Definitions 3 and 4.

**Definition 3** (Piecewise-constant ADC maps considered in this paper). We say that an ADC algorithm $\mathcal { A } ^ { \mathrm { A D C } }$ belongs to the class considered in this paper if, for every stage $n = \dot { 1 } , \dots , N - 1$ and every fixed queried sequence $\pmb { x } _ { 1 : n } \in \mathcal { X } ^ { n }$ , there exists a finite polyhedral partition $\{ Q _ { n , \ell } ( \pmb { x } _ { 1 : n } ) \} _ { \ell = 1 } ^ { L _ { n } ( \pmb { x } _ { 1 : n } ) }$ of $\mathbf { \dot { R } } ^ { n }$ with associated points $\pmb { x } _ { n + 1 , \ell } \in \mathcal { X }$ such that, for each ℓ,

$$
\begin{array} { r } { \mathcal { A } ^ { \mathrm { A D C } } ( \mathcal { D } _ { n } ) = \pmb { x } _ { n + 1 , \ell } \qquad \forall \mathcal { D } _ { n } \in ( \mathcal { X } \times \mathbb { R } ) ^ { n } \quad \mathrm { s u c h ~ t h a t } \quad \pmb { y } _ { 1 : n } \in Q _ { n , \ell } ( \pmb { x } _ { 1 : n } ) . } \end{array}
$$

**Definition 4** (Piecewise-constant target-construction maps considered in this paper). We say that a data-dependent target $\Delta \gamma$ belongs to the target class considered in this paper if its weight vector is defined by a target-construction map

$$
G : \mathbb { R } ^ { N } \to \mathbb { R } ^ { N } , \qquad \pmb { Y } \mapsto \pmb { \eta } _ { \pmb { Y } } ,
$$

that is polyhedral piecewise constant. That is, there exists a finite polyhedral partition $\{ P _ { k } \} _ { k = 1 } ^ { K }$ of $\mathbb { R } ^ { N }$ such that, for each k,

$$
\mathbf { \eta } _ { \mathbf { Y } } = \mathbf { c } _ { k } \qquad \forall \mathbf { Y } \in P _ { k } ,
$$

for some vector $\boldsymbol { c } _ { k } \in \mathbb { R } ^ { N }$ . Data-independent maps are a special case of this definition.

With these definitions in place, we introduce the trajectory map associated with an ADC algorithm,

$$
H _ { \mathcal { A } } : \mathbb { R } ^ { N } \to \mathcal { X } ^ { N } , \qquad \mathbf { Y } \mapsto \mathcal { T } _ { \mathbf { Y } } ,
$$

which returns the queried trajectory produced by the algorithm from the response vector. When the ADC algorithm in § 2 is polyhedral piecewise constant in the sense of Definition 3, the map $H _ { A }$ is itself polyhedral piecewise constant. This geometric property is the key to the proof below.

**Definition 5** (Problems considered in this paper). A post-ADC analysis problem belongs to the class considered in this paper if its target of inference belongs to the target class in Definition 4, its ADC algorithm satisfies Definition 3, and the weight vector η<sub>Y</sub> is nonzero.

**Proposition 6** (Exact computation of the interval set $\mathcal { Z }$ for problems considered in this paper). Fix an observed response vector y with $\eta _ { y } \neq \mathbf { 0 } ,$ , and define the one-dimensional slice $\boldsymbol { Y } ( z ) = \boldsymbol { a } + \boldsymbol { b } z$ as in (17). If the problem belongs to the class considered in this paper with target-construction map $G$ and ADC algorithm A, then

$$
\mathcal { Z } _ { G , \mathcal { A } } = \{ z \in \mathbb { R } : G ( \mathbf { Y } ( z ) ) = G ( \mathbf { y } ) , \: H _ { \mathcal { A } } ( \mathbf { Y } ( z ) ) = H _ { \mathcal { A } } ( \mathbf { y } ) \}
$$

is a finite union of intervals obtained from finitely many linear equalities and inequalities in z. Consequently, $\mathcal { Z } _ { G , \mathcal { A } }$ can be computed exactly by solving finitely many linear constraints.

Proof. For each target-construction cell $P _ { k }$ , the event

$$
\{ \pmb { Y } \in P _ { k } , \; G ( \pmb { Y } ) = G ( \pmb { y } ) \}
$$

is a polyhedron because $P _ { k }$ is polyhedral and G is constant on $P _ { k }$ . Taking the union over finitely many cells shows that the target-construction event

$$
\{ G ( { \pmb Y } ) = G ( { \pmb y } ) \}
$$

is a finite union of polyhedra. By the same reasoning, the trajectory event

$$
\{ H _ { \mathcal { A } } ( \pmb { Y } ) = H _ { \mathcal { A } } ( \pmb { y } ) \}
$$

is a finite union of polyhedra. Their intersection is therefore a finite union of polyhedra in $\mathbb { R } ^ { N }$ Intersecting these polyhedra with the line

$$
\{ { \pmb a } + { \pmb b } z :   z \in \mathbb { R } \}
$$

produces a finite union of intervals on the z-axis, each described by linear equalities and inequalities in z. □

## D.3 Algorithm-Specific Interval Computation Details

This subsection provides more details on how to compute the interval set $\mathcal { Z }$ for the GP-UCB and TPE algorithms.

To compute the interval $[ L _ { z } , U _ { z } ]$ around a seed point $z \in \mathbb { R } .$ , it is enough to derive conditions under which applying the same ADC algorithm recursively to $( { \mathcal { X } } , { \pmb { a } } + { \pmb { b } } r )$ yields the same observed selection event as applying it to $( \mathcal { X } , \boldsymbol { a } + \boldsymbol { b } z )$ . In the main-text setting, the regions $( \mathcal { I } _ { \boldsymbol { a } + \boldsymbol { b } r } , \mathcal { J } _ { \boldsymbol { a } + \boldsymbol { b } r } )$ are determined by order relations among the observed responses, so once the queried trajectory is fixed they can be represented by linear inequalities in r.

The remaining challenge is therefore to characterize when the queried trajectory and the acquisitionscore comparisons from the original ADC run are unchanged. Suppose that the first n ADC steps agree with that run. Then $X _ { n }$ is fixed, and the next queried point $x _ { n + 1 }$ is reproduced whenever

$$
\mathcal { A } ^ { \mathrm { A D C } } ( \mathcal { D } _ { n } ( r ) ) = \pmb { x } _ { n + 1 } .
$$

For acquisition-maximizing ADC algorithms, this is equivalent to

$$
\forall \pmb { x } \in \mathcal { X } , \; a ( \pmb { x } ; \mathcal { D } _ { n } ( r ) ) \leq a ( \pmb { x } _ { n + 1 } ; \mathcal { D } _ { n } ( r ) ) ,
$$

where $\mathcal { D } _ { n } ( r )   =   \{ ( \pmb { x } _ { i } , y _ { i } ( r ) ) \} _ { i = 1 } ^ { n }$ is the restricted dataset formed from the responses $\boldsymbol { y } _ { 1 : n } ( \boldsymbol { r } )   =$ $\boldsymbol { a } _ { n } + \boldsymbol { b } _ { n } \boldsymbol { r } .$

**GP-UCB.** For GP-UCB, the posterior mean has the form

$$
\mu _ { n } ( \mathbf { \mathit { x } } ; \mathbf { \mathit { y } } _ { 1 : n } ( r ) ) = \mathbf { \mathit { k } } _ { n } ( \mathbf { \mathit { x } } ) ^ { \top } ( K _ { n } + \sigma ^ { 2 } I _ { n } ) ^ { - 1 } \mathbf { \mathit { y } } _ { 1 : n } ( r ) ,
$$

which is affine in the restricted response vector $\pmb { y } _ { 1 : n } ( r ) = \pmb { a } _ { n } + \pmb { b } _ { n } r$ . The posterior variance $s _ { n } ^ { 2 } ( x )$ depends only on the queried inputs $x _ { 1 : n }$ and is therefore fixed once the history is fixed. Hence, for every candidate $x \in \bar { \mathcal { X } }$ , the GP-UCB comparison

$$
\mu _ { n } ( \boldsymbol { x } ; \boldsymbol { y } _ { 1 : n } ( r ) ) + \kappa s _ { n } ( \boldsymbol { x } ) \leq \mu _ { n } ( \boldsymbol { x } _ { n + 1 } ; \boldsymbol { y } _ { 1 : n } ( r ) ) + \kappa s _ { n } ( \boldsymbol { x } _ { n + 1 } )
$$

is a linear inequality in r. Intersecting these inequalities over all $x   \in   { \mathcal { X } }$ and over stages $n =$ $1 , \ldots , N - 1$ yields a finite family of linear inequalities that characterizes the GP-UCB part of the selection-event-consistent set along the slice.

**TPE.** Fix $m _ { n }   =   \lceil \gamma n \rceil$ , and let $\mathcal { H } _ { n } ( \boldsymbol { y } )$ and $\mathcal { L } _ { n } ( \boldsymbol { y } )$ denote the upper and lower TPE partitions induced by $y .$ . To keep the same TPE acquisition comparison on the slice in (17), we condition on the quantile-partition event

$$
y _ { i } ( r ) \geq y _ { j } ( r ) \qquad \forall i \in \mathcal { H } _ { n } ( \mathbf { y } ) , \; \forall j \in \mathcal { L } _ { n } ( \mathbf { y } ) .\tag{31}
$$

Because each $y _ { i } ( r )$ has the form $a _ { i } + b _ { i } r , ( 3 1 )$ is again a finite collection of linear inequalities. Up to the probability-zero tie boundary, this conditioning is equivalent to requiring $\mathcal { H } _ { n } ( \tilde { \pmb { y } ( r ) } ) = \tilde { \mathcal { H } _ { n } ( \pmb { y } ) }$ and $\mathcal { L } _ { n } ( \pmb { y } ( r ) ) = \mathcal { L } _ { n } ( \pmb { y } )$

Once the partition is fixed, the TPE score no longer depends on the response magnitudes. Indeed, define

$$
\bar { g } _ { n } ( \boldsymbol { x } ) : = \frac { 1 } { | \mathcal { H } _ { n } ( \boldsymbol { y } ) | } \sum _ { i \in \mathcal { H } _ { n } ( \boldsymbol { y } ) } \kappa _ { \mathrm { T P E } } ( \boldsymbol { x } , \boldsymbol { x } _ { i } ) , \qquad \bar { \ell } _ { n } ( \boldsymbol { x } ) : = \frac { 1 } { | \mathcal { L } _ { n } ( \boldsymbol { y } ) | } \sum _ { i \in \mathcal { L } _ { n } ( \boldsymbol { y } ) } \kappa _ { \mathrm { T P E } } ( \boldsymbol { x } , \boldsymbol { x } _ { i } ) .
$$

Then for every r satisfying (31),

$$
a ^ { \mathrm { T P E } } ( \pmb { x } ; \mathcal { D } _ { n } ( r ) ) = \frac { \bar { g } _ { n } ( \pmb { x } ) } { \bar { \ell } _ { n } ( \pmb { x } ) } ,
$$

which is constant in $r .$ Since $\kappa _ { \mathrm { T P E } } > 0 ,$ , all denominators are positive, and the next-point condition

$$
a ^ { \operatorname { T P E } } ( \boldsymbol { x } ; \mathcal { D } _ { n } ( r ) ) \leq a ^ { \operatorname { T P E } } ( \boldsymbol { x } _ { n + 1 } ; \mathcal { D } _ { n } ( r ) )
$$

is equivalent to the constant inequality

$$
\bar { g } _ { n } ( \pmb { x } ) \bar { \ell } _ { n } ( \pmb { x } _ { n + 1 } ) \leq \bar { g } _ { n } ( \pmb { x } _ { n + 1 } ) \bar { \ell } _ { n } ( \pmb { x } ) .
$$

Thus the TPE contribution to the truncation set is determined by linear quantile-partition constraints together with fixed score comparisons on the finite candidate set.

## E Randomized-Response Extension

This appendix presents a randomized-response variant of the selective distribution in our setting. The randomization replaces the hard-truncation distribution on $\mathcal { Z }$ by a randomized distribution on $\widetilde { \mathcal { Z } } ,$ estabilizes the resulting conditional distribution, and avoids the interval-length instability studied in randomized selective inference [11, 28].

## E.1 Randomized Selection and Conditional Distribution

Throughout this subsection, assume that both the response covariance and the randomization covariance are isotropic:

$$
\Sigma = \sigma ^ { 2 } I _ { N } , \qquad \Gamma = \tau ^ { 2 } I _ { N } .
$$

Let

$$
\mathbf { \Omega } \sim \mathcal { N } ( \mathbf { 0 } , \Gamma )
$$

be independent of $Y$ , where $\tau ^ { 2 } \geq 0$ is a known randomization level, and define the randomized response vector

$$
\begin{array} { r } { \widetilde { \pmb { Y } } = \pmb { Y } + \pmb { \Omega } . } \end{array}
$$

eThe optimizer and target-construction map are now applied to $\widetilde { Y }$ , whereas inference is still carried out for the original responses $Y$ . Let

$$
\widetilde { \pmb { y } } = \pmb { y } + \pmb { \omega }
$$

edenote the randomized response vector corresponding to the realization $( y , \omega )$ , where y and $\omega$ are realizations of $Y$ and Ω, respectively, and fix the resulting weight vector $\eta = \eta _ { \widetilde { y } }$ and corresponding effect $\Delta ^ { \mathrm { s e l , r n d } } = \pmb { \eta } ^ { \top } \pmb { \mu } .$ As in the unrandomized case, let

$$
v _ { \pmb { \eta } } = \pmb { \eta } ^ { \top } \Sigma \pmb { \eta } , \qquad \tau _ { \pmb { \eta } } ^ { 2 } = \pmb { \eta } ^ { \top } \Gamma \pmb { \eta } = \tau ^ { 2 } \| \pmb { \eta } \| _ { 2 } ^ { 2 } .
$$

**Definition 6** (Randomized selection event and the sufficient statistic for the nuisance parameter). Define

$$
\widetilde { \mathcal { E } } _ { \widetilde { Y } } = \big ( \mathcal { T } _ { \widetilde { Y } } , \pmb { \eta } _ { \widetilde { Y } } \big ) ,
$$

with observed value $\widetilde { \mathcal { E } } _ { \widetilde { y } } = \left( \mathcal { T } _ { \widetilde { y } } , \eta _ { \widetilde { y } } \right)$ , and

$$
\widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { Y } } } = \left( I _ { N } - \frac { ( \Sigma + \Gamma ) \mathbf { \eta } \mathbf { \eta } ^ { \top } } { \mathbf { \eta } ^ { \top } ( \Sigma + \Gamma ) \mathbf { \eta } } \right) \widetilde { \mathbf { Y } } = \left( I _ { N } - \frac { \mathbf { \eta } \mathbf { \eta } ^ { \top } } { \mathbf { \eta } ^ { \top } \mathbf { \eta } } \right) \widetilde { \mathbf { Y } } .\tag{32}
$$

The statistic used for inference remains the weight vector in the unrandomized responses,

$$
T ( \pmb { Y } ) = \pmb { \eta } ^ { \top } \pmb { Y } ,
$$

with the weight vector fixed by the randomized selection. Its observed value is $T ( { \pmb y } ) = { \pmb \eta } ^ { \top } { \pmb y } .$

**Proposition 7** (Randomized conditional distribution and CDF). Suppose the selection map belongs to the class considered in Appendix D.2 when viewed as a function of $\widetilde { Y } .$ . Define

$$
\widetilde { \boldsymbol { a } } = \widetilde { \boldsymbol { \mathcal { Q } } } _ { \widetilde { \boldsymbol { y } } } , \qquad \widetilde { \boldsymbol { b } } = \frac { ( \boldsymbol { \Sigma } + \boldsymbol { \Gamma } ) \boldsymbol { \eta } } { \boldsymbol { \eta } ^ { \top } ( \boldsymbol { \Sigma } + \boldsymbol { \Gamma } ) \boldsymbol { \eta } } = \frac { \boldsymbol { \eta } } { \boldsymbol { \eta } ^ { \top } \boldsymbol { \eta } } , \qquad \widetilde { \boldsymbol { Y } } ( z ) = \widetilde { \boldsymbol { a } } + \widetilde { \boldsymbol { b } } z ,\tag{33}
$$

and let

$$
\widetilde { \mathcal { Z } } = \left\{ z \in \mathbb { R } : \widetilde { \mathcal { E } } _ { \widetilde { Y } ( z ) } = \widetilde { \mathcal { E } } _ { \widetilde { \mathcal { Y } } } \right\} .\tag{34}
$$

Then $\widetilde { z }$ is a finite union of intervals. Moreover, if

$$
Z \sim \mathcal { N } ( \Delta ^ { \operatorname { s e l , r n d } } , v _ { \mathbf { \eta } } ) , \qquad R \sim \mathcal { N } ( 0 , \tau _ { \mathbf { \eta } } ^ { 2 } )
$$

are independent, then

$$
\mathcal { L } \Big ( T ( \mathbf { Y } ) \left| \left. \widetilde { \mathcal { E } } _ { \widetilde { \mathbf { Y } } } = \widetilde { \mathcal { E } } _ { \widetilde { \mathbf { y } } } , \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { Y } } } = \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { y } } } \right) = \mathcal { L } \Big ( Z \left| \left. Z + R \in \widetilde { \mathcal { Z } } \right. \right) . \right.\tag{35}
$$

Equivalently, writing

$$
\phi _ { \mu , s ^ { 2 } } ( x ) : = \frac { 1 } { \sqrt { 2 \pi s ^ { 2 } } } \exp \biggl ( - \frac { ( x - \mu ) ^ { 2 } } { 2 s ^ { 2 } } \biggr )
$$

for the $\mathcal { N } ( \mu , s ^ { 2 } )$ density and

$$
w _ { \widetilde { \mathcal { Z } } } ( t ) : = \int _ { \mathbb { R } } \phi _ { 0 , \tau _ { \eta } ^ { 2 } } ( r )   \mathbf { 1 } \{ t + r \in \widetilde { \mathcal { Z } } \}   d r ,
$$

then for every $\Delta   \in   \mathbb { R } , \; \mathit { i f } \; Z _ { \Delta }   \sim   \mathcal { N } ( \Delta , v _ { \pmb { \eta } } )$ is independent of $R ,$ the corresponding randomized selective CDF is

$$
G _ { \Delta , \widetilde { \mathcal { Z } } } ^ { \operatorname { r n d } } ( t ) : = \mathbb { P } \Big ( Z _ { \Delta } \leq t \: \Big | \: Z _ { \Delta } + R \in \widetilde { \mathcal { Z } } \Big ) = \frac { \displaystyle \int _ { - \infty } ^ { t } \phi _ { \Delta , v _ { \eta } } ( u ) \thinspace w _ { \widetilde { \mathcal { Z } } } ( u ) \thinspace d u } { \displaystyle \int _ { \mathbb { R } } \phi _ { \Delta , v _ { \eta } } ( u ) \thinspace w _ { \widetilde { \mathcal { Z } } } ( u ) \thinspace d u } .\tag{36}
$$

Proof. Let $\tilde { \boldsymbol { Y } } = \boldsymbol { Y } + \boldsymbol { \Omega }$ and fix the resulting weight vector $\eta = \eta _ { \widetilde { y } }$

$$
U : = \boldsymbol { \eta } ^ { \top } \widetilde { \boldsymbol { Y } } = \boldsymbol { \eta } ^ { \top } \boldsymbol { Y } + \boldsymbol { \eta } ^ { \top } \boldsymbol { \Omega } = T ( \boldsymbol { Y } ) + R ,
$$

where $R   =   \pmb { \eta } ^ { \top } \pmb { \Omega }   \sim   \mathcal { N } ( 0 , \tau _ { \pmb { \eta } } ^ { 2 } )$ is independent of $T ( \mathbf { Y } )   =   \mathbf { \eta } ^ { \top } \mathbf { Y }   \sim   \mathcal { N } ( \Delta ^ { \mathrm { s e l , r n d } } , v _ { \mathbf { \eta } } )$ . Because $\Sigma = \sigma ^ { 2 } I _ { N }$ and $\Gamma = \tau ^ { 2 } I _ { N }$ , we have

$$
\Sigma + \Gamma = ( \sigma ^ { 2 } + \tau ^ { 2 } ) I _ { N } ,
$$

so the projector in (32) reduces to

$$
P _ { \mathbf { \eta } } : = I _ { N } - \frac { ( \Sigma + \Gamma ) \mathbf { \eta } \mathbf { \eta } ^ { \top } } { \mathbf { \eta } ^ { \top } ( \Sigma + \Gamma ) \mathbf { \eta } } = I _ { N } - \frac { \mathbf { \eta } \mathbf { \eta } ^ { \top } } { \mathbf { \eta } ^ { \top } \mathbf { \eta } } ,
$$

and $\widetilde { \mathcal { Q } } _ { \widetilde { Y } } = P _ { \pmb { \eta } } \widetilde { \pmb { Y } }$ . The direction vector in (33) likewise reduces to its Euclidean form. Also,

$$
\widetilde { \mathbf { \mathit { Y } } } - \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { \mathit { Y } } } } = ( \mathbf { \mathit { I } } _ { N } - P _ { \mathbf { \eta } } ) \widetilde { \mathbf { \mathit { Y } } } = \widetilde { \mathbf { \mathit { b } } } \mathbf { \mathit { U } } .
$$

Hence

$$
\widetilde { \boldsymbol { Y } } = \widetilde { \boldsymbol { Q } } _ { \widetilde { \boldsymbol { Y } } } + \widetilde { \boldsymbol { b } }   \boldsymbol { U } .
$$

Conditioning on $\widetilde { \mathcal { Q } } _ { \widetilde { Y } } = \widetilde { \mathcal { Q } } _ { \widetilde { y } }$ therefore yields the one-dimensional representation

$$
\widetilde { \boldsymbol { Y } } = \widetilde { \boldsymbol { a } } + \widetilde { \boldsymbol { b } } \boldsymbol { u } , \qquad \boldsymbol { u } = \boldsymbol { U } ,
$$

with $\widetilde { \pmb { a } }$ and $\widetilde { b }$ as in (33). Since the selection map belongs to the class considered in Appendix D.2 as a efunction of $\widetilde { Y }$ , intersecting its polyhedral cells with this line shows that $\widetilde { z }$ in (34) is a finite union of eintervals. Therefore,

$$
\widetilde { \mathcal { E } } _ { \widetilde { \mathbf { \mathit { Y } } } } = \widetilde { \mathcal { E } } _ { \widetilde { \mathbf { \mathit { y } } } } \iff U \in \widetilde { \mathcal { Z } } \iff T ( \mathbf { \mathit { Y } } ) + R \in \widetilde { \mathcal { Z } } ,
$$

under the condition $\widetilde { \mathcal { Q } } _ { \widetilde { Y } } = \widetilde { \mathcal { Q } } _ { \widetilde { y } }$

$$
\begin{aligned} { \operatorname { C o v } \Bigl ( T ( \mathbf { Y } ) , \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { Y } } } \Bigr ) } & { { } = \operatorname { C o v } \bigl ( \mathbf { \eta } ^ { \top } \mathbf { Y } , P _ { \mathbf { \eta } } ( \mathbf { Y } + \mathbf { \Omega } ) \bigr ) } \\ { } & { { } = \mathbf { \eta } ^ { \top } { \Sigma } P _ { \mathbf { \eta } } ^ { \top } } \\ { } & { { } = \mathbf { 0 } ^ { \top } , } \\ \end{aligned}
$$

$$
\begin{aligned}\operatorname{Cov}\Bigl( \boldsymbol{R}, \widetilde{\boldsymbol{\mathcal{Q}}}_{\widetilde{\boldsymbol{Y}}} \Bigr) &= \operatorname{Cov}\bigl( \boldsymbol{\eta}^{\top} \boldsymbol{\Omega}, \boldsymbol{P}_{\boldsymbol{\eta}}(\boldsymbol{Y} + \boldsymbol{\Omega}) \bigr) \\&= \boldsymbol{\eta}^{\top} \boldsymbol{\Gamma} \boldsymbol{P}_{\boldsymbol{\eta}}^{\top} \\&= \mathbf{0}^{\top}.\end{aligned}
$$

Thus the jointly Gaussian pair $\left( T ( \mathbf { Y } ) , R \right)$ is independent of $\tilde { Q } _ { \widetilde { Y } }$ . Hence

$$
\begin{aligned} { } & { { } \mathcal { L } \Big ( T ( \mathbf { Y } ) \left| \left. \widetilde { \mathcal { E } } _ { \widetilde { \mathbf { Y } } } = \widetilde { \mathcal { E } } _ { \widetilde { \mathbf { y } } } , \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { Y } } } = \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { y } } } \right) \right. } \\ { } & { { } \qquad = \mathcal { L } \Big ( T ( \mathbf { Y } ) \left| \left. T ( \mathbf { Y } ) + R \in \widetilde { \mathcal { Z } } , \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { Y } } } = \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { y } } } \right) \right. } \\ { } & { { } \qquad = \mathcal { L } \Big ( T ( \mathbf { Y } ) \left| \left. T ( \mathbf { Y } ) + R \in \widetilde { \mathcal { Z } } \right. \right) . } \\ \end{aligned}
$$

Replacing $T ( Y )$ by an equal-distribution copy $Z \sim \mathcal { N } ( \Delta ^ { \mathrm { s e l , r n d } } , v _ { \pmb { \eta } } )$ , independent of $R ,$ gives (35). At this stage the conditioning on $\tilde { Q } _ { \widetilde { Y } }$ has already been removed, so no independence between $Z$ and $\tilde { Q } _ { \widetilde { Y } }$ is needed; $Z$ eis only a copy of $T ( Y )$ used to represent the resulting one-dimensional distribution. eNow fix $\Delta \in \mathbb { R }$ , let $Z _ { \Delta } \sim \mathcal { N } ( \Delta , v _ { \mathbf { \eta } } )$ be independent of $R ,$ and let $t \in \mathbb { R }$ . By Bayes’ rule,

$$
\begin{aligned} { G _ { \Delta , \widetilde { \mathcal { Z } } } ^ { \operatorname { r n d } } ( t ) } & { { } = \mathbb { P } \Big ( Z _ { \Delta } \leq t \: \Big | \: Z _ { \Delta } + R \in \widetilde { \mathcal { Z } } \Big ) } \\ { } & { { } = \frac { \mathbb { P } \Big ( Z _ { \Delta } \leq t , \: Z _ { \Delta } + R \in \widetilde { \mathcal { Z } } \Big ) } { \mathbb { P } \Big ( Z _ { \Delta } + R \in \widetilde { \mathcal { Z } } \Big ) } } \\ { } & { { } = \frac { \displaystyle \int _ { - \infty } ^ { t } \phi _ { \Delta , v _ { \mathbf { \eta } } } ( u ) \: w _ { \widetilde { \mathcal { Z } } } ( u ) \: { d } u } { \displaystyle \int _ { \mathbb { R } } \phi _ { \Delta , v _ { \mathbf { \eta } } } ( u ) \: w _ { \widetilde { \mathcal { Z } } } ( u ) \: { d } u } . } \\ \end{aligned}
$$

This proves (36). Differentiating in t yields the corresponding density

$$
f _ { \Delta , \widetilde { \mathcal { Z } } } ^ { \operatorname { r n d } } ( t ) = \frac { \phi _ { \Delta , v _ { \pm } } ( t )   w _ { \widetilde { \mathcal { Z } } } ( t ) } { \displaystyle \int _ { \mathbb { R } } \phi _ { \Delta , v _ { \pm } } ( u )   w _ { \widetilde { \mathcal { Z } } } ( u )   d u } .
$$

## E.2 Randomized Inferential Outputs

For the observed selection event and the sufficient statistic for the nuisance parameter associated with $\widetilde { Y } .$ , write

$$
G _ { \Delta } ^ { \mathrm { s e l , r n d } } ( t ) = \mathbb { P } _ { \Delta ^ { \mathrm { s e l , r n d } } = \Delta } \Big ( T ( \boldsymbol { Y } ) \leq t \left|   \widetilde { \mathcal { E } } _ { \widetilde { \boldsymbol { Y } } } = \widetilde { \mathcal { E } } _ { \widetilde { \boldsymbol { y } } } , \widetilde { \mathcal { Q } } _ { \widetilde { \boldsymbol { Y } } } = \widetilde { \mathcal { Q } } _ { \widetilde { \boldsymbol { y } } } \right) ,
$$

By Proposition 7, this is exactly the CDF in (36) for the observed selection-consistent set $\widetilde { \mathcal { Z } } .$

**Definition 7** (Randomized selective $p -$ value and confidence interval). The randomized one-sided selective p-value is

$$
\begin{array} { r } { p _ { \mathrm { s e l } } ^ { \mathrm { r n d } } ( \pmb { y } , \pmb { \omega } ) = \mathbb { P } _ { \Delta ^ { \mathrm { s e l , r n d } } = 0 } \Big ( T ( \pmb { Y } ) \geq T ( \pmb { y } ) \left| \: \widetilde { \mathcal { E } } _ { \widetilde { \pmb { Y } } } = \widetilde { \mathcal { E } } _ { \widetilde { \pmb { y } } } , \: \widetilde { \mathcal { Q } } _ { \widetilde { \pmb { Y } } } = \widetilde { \mathcal { Q } } _ { \widetilde { \pmb { y } } } \right) , } \end{array}
$$

and the corresponding equal-tailed randomized selective confidence interval is

$$
C _ { 1 - \alpha } ^ { \Delta , \mathrm { r n d } } ( \pmb { y } , \pmb { \omega } ) = \left\{ \Delta \in \mathbb { R } : \frac { \alpha } { 2 } \leq G _ { \Delta } ^ { \mathrm { s e l , r n d } } ( T ( \pmb { y } ) ) \leq 1 - \frac { \alpha } { 2 } \right\} .\tag{37}
$$

When $\tau ^ { 2 } = 0 ,$ , these expressions reduce to (15) and (16).

**Proposition 8** (Validity of the randomized selective procedures). Under the assumptions of Proposition $7 ,$ the induced randomized selective p-value is exactly uniform under the simple null hypothesis and valid for the composite null. In particular, for every $\alpha \in ( 0 , 1 )$

$$
\mathbb { P } _ { \Delta ^ { \mathrm { s e l , r n d } } = 0 } \Big ( p _ { \mathrm { s e l } } ^ { \mathrm { r n d } } ( \boldsymbol { Y } , \boldsymbol { \Omega } ) \leq \alpha \left|   \widetilde { \mathcal { E } } _ { \widetilde { \boldsymbol { Y } } } , \widetilde { \mathcal { Q } } _ { \widetilde { \boldsymbol { Y } } } \right) = \alpha \qquad \mathit { a . s . }
$$

and therefore

$$
\mathbb { P } _ { \Delta ^ { \mathrm { s e l , r n d } } = 0 } \big ( p _ { \mathrm { s e l } } ^ { \mathrm { r n d } } ( \pmb { Y } , \pmb { \Omega } ) \leq \alpha \big ) = \alpha .
$$

Consequently,

$$
\mathbb { P } _ { \operatorname { H } _ { 0 } } \Big ( p _ { \operatorname { s e l } } ^ { \operatorname { r n d } } ( \mathbf { Y } , \mathbf { \Omega } ) \leq \alpha \left| \: \widetilde { \mathcal { E } } _ { \widetilde { \mathbf { Y } } } , \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { Y } } } \right) \leq \alpha \qquad { a . s . }\tag{38}
$$

and therefore

$$
\mathbb { P } _ { \mathrm { H } _ { 0 } } \big ( p _ { \mathrm { s e l } } ^ { \mathrm { r n d } } ( \boldsymbol { Y } , \boldsymbol { \Omega } ) \leq \alpha \big ) \leq \alpha .\tag{39}
$$

Writing

$$
\Delta _ { \pmb { Y } , \pmb { \Omega } } ^ { \mathrm { r n d } } = \pmb { \eta } _ { \pmb { Y } + \pmb { \Omega } } ^ { \top } \pmb { \mu }
$$

for the effect induced by the randomized responses, we also have

$$
\mathbb { P } \Big ( \Delta _ { \pmb { Y } , \pmb { \Omega } } ^ { \mathrm { r n d } } \in C _ { 1 - \alpha } ^ { \Delta , \mathrm { r n d } } ( \pmb { Y } , \pmb { \Omega } )   \Big |   \widetilde { \mathcal { E } } _ { \widetilde { \pmb { Y } } } , \widetilde { \mathcal { Q } } _ { \widetilde { \pmb { Y } } } \Big ) = 1 - \alpha \qquad a . s .\tag{40}
$$

and hence

$$
\mathbb { P } \Big ( \Delta _ { \pmb { Y } , \pmb { \Omega } } ^ { \mathrm { r n d } } \in C _ { 1 - \alpha } ^ { \Delta , \mathrm { r n d } } ( \pmb { Y } , \pmb { \Omega } ) \Big ) = 1 - \alpha .\tag{41}
$$

Proof. For the validity claim, fix the observed selection event and the sufficient statistic for the nuisance parameter associated with $\widetilde { Y }$ . By (35), the conditional density of $T ( Y )$ under parameter value $\Delta$ is proportional to

$$
\operatorname { e x p } \biggl ( - \frac { ( t - \Delta ) ^ { 2 } } { 2 v _ { \eta } } \biggr ) \: \mathbb { P } \Bigl ( R \in \widetilde { \mathcal { Z } } - t \Bigr ) \: , \qquad \widetilde { \mathcal { Z } } - t : = \left\{ r \in \mathbb { R } : \: t + r \in \widetilde { \mathcal { Z } } \right\} .
$$

The factor $\mathbb { P } ( R \in \widetilde { \mathcal { Z } } - t )$ does not depend on $\Delta .$ Hence, for $\Delta _ { 1 } > \Delta _ { 0 }$

$$
\frac { f _ { \Delta _ { 1 } , \widetilde { { \mathcal { Z } } } } ^ { \operatorname { r n d } } ( t ) } { f _ { \Delta _ { 0 } , \widetilde { { \mathcal { Z } } } } ^ { \operatorname { r n d } } ( t ) } = C ( \Delta _ { 0 } , \Delta _ { 1 } , \widetilde { { \mathcal { Z } } } ) \operatorname { e x p } \biggl ( \frac { ( \Delta _ { 1 } - \Delta _ { 0 } ) t } { v _ { \mathbf { \eta } } } \biggr ) \: ,
$$

where $C ( \Delta _ { 0 } , \Delta _ { 1 } , \widetilde { \mathcal { Z } } )$ is constant in t. Thus the randomized family has a monotone likelihood ratio in $T ,$ e so it is stochastically increasing in $\Delta$ . The same least-favorable-null-value argument used in the proof of Theorem 1 therefore gives (38) and (39).

For the confidence interval, the monotone likelihood ratio property implies that $G _ { \Delta } ^ { \mathrm { s e l , r n d } } ( T ( \pmb { y } ) )$ is monotone in $\Delta ,$ so the acceptance set in (37) is an interval. Evaluating that interval at the true randomized effect $\Delta _ { \mathbf { Y } , \mathbf { \Omega } } ^ { \mathrm { r n d } } ,$ continuity of the conditional distribution gives the probability integral transform

$$
G _ { \Delta _ { \mathbf { Y } , \mathbf { \Omega } } ^ { \mathrm { r n d } } } ^ { \mathrm { s e l , r n d } } ( T ( \mathbf { Y } ) ) \sim \mathrm { U n i f } ( 0 , 1 ) \qquad \mathrm { c o n d i t i o n a l l y \; o n } \; \left( \widetilde { \mathcal { E } } _ { \widetilde { \mathbf { Y } } } , \widetilde { \mathcal { Q } } _ { \widetilde { \mathbf { Y } } } \right) ,
$$

which yields (40). Averaging over $( \widetilde { \mathcal { E } } _ { \widetilde { Y } } , \widetilde { \mathcal { Q } } _ { \widetilde { Y } } )$ gives (41).

## F Experimental Details

## F.1 Detailed Setup

The main experimental settings are described in $\S 6 ;$ this subsection provides the remaining details.

**Candidate grid and region family.** For each dimension $d \in \{ 1 , 2 , 3 \}$ , we use the axis-aligned grid $\mathcal { X } = \{ 0 , \textstyle \frac { \widetilde { 1 } } { m _ { d } - 1 } , \ldots , 1 \} ^ { \widetilde { d } }$ with

$$
m _ { d } : = \operatorname { r o u n d } \Bigl ( m _ { 1 } ^ { 1 / d } \Bigr ) \: , \qquad m _ { 1 } = 1 0 2 4 .
$$

For the high-region-versus-low-region target, we form the family $\mathfrak { C } _ { \ell } = \{ \mathcal { C } ( \pmb { s } ; \ell ) \subset [ N ] : \; \mathcal { C } ( \pmb { s } ; \ell ) \neq$ $\emptyset , \; \pmb { s } \in \mathbb { R } ^ { \bar { d } } \}$ of axis-aligned hypercubes with side length

$$
\ell _ { d } : = \ell _ { 1 } ^ { 1 / d } , \qquad \ell _ { 1 } = 0 . 2 ,
$$

and then construct the selected pair $( \mathcal { I } _ { y } , \mathcal { J } _ { y } )$ via (4).

**Default ADC hyperparameters.** For GP-UCB, the default exploration parameter is $\kappa = 2 ,$ and the surrogate is GP regression with an RBF kernel of variance 1 and dimension-adjusted length scale

$$
\lambda _ { \operatorname { R B F } , d } : = \lambda _ { \operatorname { R B F } , 1 } \sqrt { d } , \qquad \lambda _ { \operatorname { R B F } , 1 } = 0 . 1 ,
$$

with noise variance matched to the response model. For TPE, the default quantile level is $\gamma = 0 . 2$ and the Gaussian-kernel bandwidth is 0.1.

**Computational resources.** All experiments were conducted on a machine equipped with a 48-core AMD EPYC 9474F CPU (3.6 GHz) and 768 GB of memory. However, the proposed inference method can run on a standard laptop or desktop computer. Runtime and memory usage are reported in § F.8.

## F.2 Synthetic Objective Families for the Power Experiment

This subsection provides the six synthetic objective families used in Figure 3. Each family is constructed from a separable one-dimensional template aggregated across coordinates, followed by rescaling to the range $\stackrel { \mathrm { ~ \scriptsize ~ { ~ \scriptsize ~ } ~ } } { [ - 1 , 1 ] }$ over the finite candidate set X .

**Six synthetic objective families and the amplitude parameter** a. Let $u \in [ 0 , 1 ]$ and define the six base one-dimensional functions

$$
\begin{aligned} { g _ { \operatorname { s i n c } } ( u ) } & { { } = \operatorname { s i n c } \bigl ( 1 0 ( u - \textstyle { \frac { 1 } { 2 } } ) \bigr ) , } & { \operatorname { s i n c } ( t ) } & { { } = \frac { \operatorname { s i n } ( \pi t ) } { \pi t } \left( \operatorname { s i n c } ( 0 ) = 1 \right) , } \\ { g _ { \operatorname { c o o } } ( u ) } & { { } = - \operatorname { c o s } ( 2 \pi u ) , } \\ { g _ { \operatorname { s h i r p } } ( u ) } & { { } = \operatorname { s i n } ( 2 \pi u ^ { 2 } ) , } \\ { g _ { \operatorname { b u m p } } ( u ) } & { { } = \operatorname { e x p } \biggl ( - \frac { ( u - 0 . 7 ) ^ { 2 } } { 2 \cdot 0 . 0 8 ^ { 2 } } \biggr ) , } \\ { g _ { \operatorname { p e a k } } ( u ) } & { { } = 1 - | u - 0 . 4 | , } \\ { g _ { \operatorname { n e g F o r } } ( u ) } & { { } = - ( 6 u - 2 ) ^ { 2 } \operatorname { s i n } ( 1 2 u - 4 ) . } \\ \end{aligned}
$$

For $\pmb { x } = ( x _ { 1 } , \dots , x _ { d } ) \in [ 0 , 1 ] ^ { d }$ , define the coordinate-aggregated raw objective

$$
\tilde { f } _ { k } ( \mathbf { { x } } ) = \frac { 1 } { d } \sum _ { j = 1 } ^ { d } g _ { k } ( x _ { j } ) , \qquad k \in \{ \operatorname { s i n c } , \operatorname { c o s } , \operatorname { c h i r p } , \operatorname { b u m p } , \operatorname { p e a k } , \operatorname { n e g F o r } \} .
$$

We then scale each family to the range [−1, 1] over the discrete candidate set $\chi ;$

$$
m _ { k } = \operatorname* { m i n } _ { \mathbf { z } \in \mathcal { X } } \tilde { f } _ { k } ( \mathbf { x } ) , \qquad M _ { k } = \operatorname* { m a x } _ { \mathbf { z } \in \mathcal { X } } \tilde { f } _ { k } ( \mathbf { x } ) , \qquad s _ { k } ( \mathbf { x } ) = \frac { 2 \tilde { f } _ { k } ( \mathbf { x } ) - ( M _ { k } + m _ { k } ) } { M _ { k } - m _ { k } } .
$$

Finally, the amplitude parameter a enters multiplicatively as

$$
f _ { \star } ^ { ( k , a ) } ( { \pmb x } ) = a   s _ { k } ( { \pmb x } ) .
$$

In particular, a = 0 yields the global null $f _ { \star } \equiv 0 .$

![](images/page_25_chart_0.jpg)

![](images/page_25_chart_1.jpg)

Figure 5: Distribution of selective confidence interval lengths (log scale) for $d = 3$ across horizons and acquisition rules.

![](images/page_25_chart_3.jpg)

![](images/page_25_chart_4.jpg)

Figure 6: Type I error under the global null $f _ { \star } \equiv 0$ as the problem dimension varies over d $\in \{ 1 , 2 , 3 \}$ with $N _ { \mathrm { s t e p s } } = 5 0$ fixed. The horizontal dashed line marks the nominal level $\alpha = 0 . 0 5$

## F.3 CI Length

This subsection provides the interval-length analysis that complements the coverage results in $\S \; 6 . 1$ The setting is the same as in $\S 6 . 1 :$ the global null $f _ { \star } \equiv 0$ with $d = 3$ and varying horizon N<sub>steps</sub>. Figure 5 shows the boxplots of interval lengths. Across the displayed settings, the intervals of post-ADC are wider than those of naive, which is consistent with the additional conditioning required for validity. Note that this result does not mean that post-ADC is worse than naive, because naive is anti-conservative and hence does not achieve the nominal coverage level (see Figure 2). Bonferroni intervals are dramatically wider, which aligns with its extreme conservativeness in the type-I error experiment. Increasing the number of ADC steps changes both the observations used for inference and the selection event on which inference is conditioned. Consequently, the width of the selective confidence interval need not decrease monotonically with $N _ { \mathrm { s t e p s } }$

## F.4 Type-I Error vs. Dimension

This subsection complements Figure 2 by fixing $N _ { \mathrm { s t e p s } } \: = \: 5 0$ and varying the dimension over $d \in \{ 1 , 2 , 3 \}$ under the same global-null model $f _ { \star } \equiv \bar { 0 } .$ . Figure 6 reports the resulting empirical rejection probability for GP-UCB and TPE.

post-ADC remains close to the nominal level across the displayed dimensions, while naive remains anti-conservative. As in the main-text null experiment, Bonferroni stays overly conservative throughout this sweep.

## F.5 Type-I Error vs. Acquisition Hyperparameters

We also examine how the null rejection probability changes when the acquisition-rule hyperparameters are varied while holding the remaining experimental conditions fixed at $d = 3$ and $N _ { \mathrm { s t e p s } } = 5 0$ . For GP-UCB, we sweep the exploration parameter κ over the grid from 0.5 to 1024. For TPE, we sweep the quantile level $\gamma$ over the grid $\{ 0 . 1 , 0 . 2 , \ldots , 0 . 8 \}$ . These denser sensitivity sweeps use 1,000 Monte Carlo replicates per setting. Figure 7 summarizes the resulting type-I error curves. Across these sweeps, post-ADC remains close to the nominal level, while naive remains anti-conservative over broad portions of the hyperparameter ranges.

![](images/page_26_chart_0.jpg)

![](images/page_26_chart_1.jpg)

Figure 7: Type I error under the global null $f _ { \star } \equiv 0$ as the acquisition hyperparameters vary, with $\bar { d = 3 }$ and $\widetilde { N _ { \mathrm { s t e p s } } } = 5 0$ fixed. The horizontal dashed line marks the nominal level $\alpha = 0 . 0 5$

## F.6 Non-Gaussian Noise

We investigate the type I error rate of post-ADC under non-Gaussian observation noise. We consider the global null $f _ { \star } \equiv 0$ with $d = 3 ,   N _ { \mathrm { i n i t } } = 1 0$ , and $N _ { \mathrm { s t e p s } } = 5 0$ . We examine the following five noise distribution families:

• skewnorm: Skew-normal distribution.

• exponorm: Exponentially modified normal distribution.

• gennormsteep: Generalized normal distribution with shape parameter $\beta < 2 ,$ yielding a sharper peak than the Gaussian distribution.

• gennormflat: Generalized normal distribution with shape parameter $\beta > 2 ,$ yielding a flatter peak than the Gaussian distribution.

• t: Student’s t-distribution.

The Gaussian distribution is a special or limiting case of each family, and all noise distributions are standardized to have zero mean and unit variance. For each family, we vary the 1-Wasserstein distance $W _ { 1 }$ from the standard Gaussian distribution over {0.01, 0.02, 0.03, 0.04}. We run 1,000 independent Monte Carlo replications per setting and estimate the type I error rate of post-ADC at $\alpha = 0 . 0 5$ . Figure 8 presents the results for the TPE and GP-UCB acquisition rules. Although the empirical rejection rates tend to deviate more from the nominal level as $W _ { 1 }$ increases, they remain generally close to the nominal level over the range examined.

![](images/page_27_chart_0.jpg)

![](images/page_27_chart_1.jpg)

Figure 8: Empirical type I error rates under five non-Gaussian noise distribution families as the 1-Wasserstein distance $W _ { 1 }$ from the standard Gaussian distribution varies. The dashed horizontal line indicates $\alpha = 0 . 0 5$

## F.7 Plug-In Variance Estimation

We examine how plug-in estimation of the observation-noise variance affects the type I error rate under the global null $f _ { \star }   \equiv   0$ with Gaussian observation noise. We set $d   =   3$ and $N _ { \mathrm { i n i t } }   =   1 0$ We estimate the observation-noise variance by maximizing the GP marginal likelihood with an RBF-plus-white-noise kernel using all observations, including both the initial and subsequently collected observations. The resulting estimate is then plugged into the inference procedure. We vary $N _ { \mathrm { s t e p s } } \in \{ 2 5 , 5 0 , 7 5 , 1 0 0 \}$ and evaluate rejection rates at $\alpha \in \{ 0 . 0 5 , 0 . 1 0 , 0 . \bar { 2 0 } \}$ using 1,000 independent Monte Carlo replications per setting. Figure 9 shows the empirical rejection rates. The empirical rejection rates show slight inflation at $N _ { \mathrm { s t e p s } } = 2 5$ , but tend to become more stable and closer to the nominal levels as $\widetilde { { N _ { \mathrm { s t e p s } } } }$ increases.

![](images/page_27_chart_5.jpg)

![](images/page_27_chart_6.jpg)

Figure 9: Empirical type I error rates with plug-in estimation of the observation-noise variance under the global null with Gaussian observation noise, for varying $N _ { \mathrm { s t e p s } }$ and nominal significance levels $\alpha \in \{ 0 . 0 5 , 0 . 1 0 , 0 . 2 0 \}$ . The dashed horizontal lines indicate the nominal levels.

## F.8 Implementability and Computational Cost

**Implementability** Under our structural assumptions, the joint selection event corresponding to the observed ADC trajectory and selected target can be represented as a finite union of polyhedral cells (Proposition 6). After restricting the response vector to the one-dimensional line used for selective inference (Lemma 1), computing the truncation set reduces to solving finitely many linear inequalities in a single scalar variable. Once the procedure-specific inequalities have been generated, they can be processed by a common interval-computation and selective-inference backend. Supporting another ADC procedure satisfying our assumptions therefore requires deriving and implementing its procedure-specific constraint-generation step, as illustrated for GP-UCB and TPE in Appendix D.3, but does not require reimplementing the subsequent truncated-normal inference machinery. The implementation is modular within the supported class, but it is not a black-box wrapper for arbitrary ADC algorithms.

**Computational Cost** The computational cost is governed primarily by the number of inequalities generated by the observed ADC trajectory and target-construction rule. This number generally increases with the number of ADC steps and candidate comparisons performed at each step. Consequently, longer acquisition horizons and larger candidate sets tend to increase runtime. Because the resulting inequalities are one-dimensional, they can be processed sequentially without solving a high-dimensional optimization problem. The main memory costs arise from retaining the quantities required to reproduce the observed decisions and construct the corresponding constraints.

To evaluate the practical scalability of the proposed framework, we measured the inference time and memory usage for computing a single post-ADC p-value. Inference time was measured as wall-clock time, and memory usage was measured as the peak resident set size (RSS) of the process. We used the Gaussian global null $f _ { \star } \equiv 0 ,   d = 3 ,   N _ { \mathrm { i n i t } } \stackrel { \rightharpoonup } { = } 1 0 ,$ , and $N _ { \mathrm { s t e p s } } \in \{ 2 5 , 5 0 , 7 5 , \bar { 1 0 0 } \}$ for both TPE and GP-UCB, with 1,000 independent Monte Carlo replicates per setting. Each experiment was run using a single worker. The computational environment is described in § F.1. Figure 10 shows that both inference time and peak RSS generally increase with the number of ADC steps. Even at $N _ { \mathrm { s t e p s } } = 1 0 0$ , however, the maximum observed peak RSS remains below 1 GB, while the median inference time remains below 10 s for TPE and below 100 s for GP-UCB.

![](images/page_28_chart_2.jpg)

![](images/page_28_chart_3.jpg)

Figure 10: Scalability of post-ADC p-value inference with respect to the number of ADC steps. Left: median inference time, with error bars indicating the interquartile range (logarithmic scale). Right: maximum observed peak resident set size (RSS) across 1,000 replicates for each setting.

## F.9 Real-Data Experiment Details

**Datasets.** We use four UCI regression benchmarks, summarised in Table 3. All datasets are licensed under the CC BY 4.0 license. For each dataset we project the inputs onto a d-dimensional subspace spanned by the top-d features ranked by mutual information with the response; feature sets for each $\vec { d } \in \{ 1 , 2 , 3 \}$ are listed in Table 3. The candidate set X is formed by taking all distinct projected input vectors in the dataset and, if their count exceeds 1024, sub-sampling 1024 uniformly at random. Response noise variance $\sigma ^ { 2 }$ is estimated by maximising the GP marginal likelihood (RBF kernel, length scale fitted jointly) on the full dataset; this $\hat { \sigma } ^ { 2 }$ is then used as the fixed noise level in the inference procedure.

Table 3: Real datasets used in § 6.3. Features are listed in order of mutual-information rank; the top d are used for each value of d.

<table><tbody><tr><td>Dataset</td><td>N</td><td>|X|</td><td>Response</td><td>Top-3 features (rank order)</td></tr><tr><td>Concrete Compressive Strength</td><td>1030</td><td>412</td><td rowspan="4">compressive strength CO emission NOx emission net hourly output</td><td rowspan="4">water, cement, superplasticizer TIT, TEY, CDP TIT, AT, TEY AT, V, AP</td></tr><tr><td>Gas Turbine (CO)</td><td>36733</td><td>1024</td></tr><tr><td>Gas Turbine (NOx)</td><td>36733</td><td>1024</td></tr><tr><td>Combined Cycle Power Plant</td><td>9568</td><td>1024</td></tr></tbody></table>

**Experimental protocol.** For each dataset and each (d, acquisition) combination, we draw 1,000 independent bootstrap replicates. In each replicate, $\vec { N } = N _ { \mathrm { i n i t } } + \vec { N } _ { \mathrm { s t e p s } } = 1 0 + 5 0 = 6 0$ samples are drawn uniformly without replacement from the full dataset and used as the observed responses.

Table 4: Empirical rejection probability on five real datasets with d = 2 and 1,000 bootstrap replicates.

| Acquisition Method | Concrete | Gas Turbine (CO) | Gas Turbine (NOx) | Power Plant |
| --- | --- | --- | --- | --- |
| post-ADC | 0.145 | 0.994 | 0.836 | 1.000 |
| ucb Bonferroni | 0.000 | 0.000 | 0.000 | 0.000 |
| post-ADC | 0.246 | 0.952 | 0.781 | 0.992 |
| tpe Bonferroni | 0.000 | 0.000 | 0.000 | 0.000 |

Table 5: Empirical rejection probability on five real datasets with d = 3 and 1,000 bootstrap replicates.

| Acquisition Method | Concrete | Gas Turbine (CO) | Gas Turbine (NOx) | Power Plant |
| --- | --- | --- | --- | --- |
| post-ADC | 0.166 | 0.999 | 0.741 | 1.000 |
| ucb Bonferroni | 0.000 | 0.003 | 0.000 | 0.000 |
| post-ADC | 0.167 | 0.975 | 0.747 | 0.999 |
| tpe Bonferroni | 0.000 | 0.006 | 0.000 | 0.000 |

The regions $( \mathcal { I } _ { \pmb { y } } , \mathcal { J } _ { \pmb { y } } )$ are constructed exactly as in the synthetic experiments. We compare only post-ADC and Bonferroni.

**Results for** d = 2 **and** d = 3. Tables 4 and 5 report the empirical rejection probabilities for $d = 2$ and d = 3, respectively. The results are consistent with the d = 1 results in Table 1: post-ADC detects signal on datasets with informative structure, while Bonferroni remains essentially powerless throughout.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes].

Justification: The abstract and Introduction state that the paper proposes post-ADC inference, gives valid selective p-values and confidence intervals under Gaussian observation noise, and demonstrates the method on GP-UCB and TPE. These claims are matched by the formal setup and validity results in § 3–§ 5 and by the experiments in § 6.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes].

Justification: § 7 discusses the limitations of the proposed approach.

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

## Answer: [Yes].

Justification: The assumptions are stated in the model and problem setup in § 3.1–§ 5 and formalized in the appendices. Complete proofs for the main validity and reduction statements are provided in Appendices B, C.

## Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes].

Justification: § 6 reports the experimental setup and Appendix F.1 gives the details of the experimental setup to reproduce the results, including the hyperparameters, data preprocessing procedures, and evaluation criteria.

Guidelines:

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

Answer: [Yes].

Justification: Implementation code is provided in the supplementary material. It includes instructions for reproducing the main experimental results and generator scripts for synthetic data. In real-data experiments, we used the UCI benchmark datasets described in Appendix F.9.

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

Answer: [Yes].

Justification: The paper provides all necessary training and test details

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes].

Justification: This study is a paper on a new statistical testing method and properly discusses statistical significance of the results.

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

Answer: [Yes].

Justification: We described the information on computer resources in Appendix F.1.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes].

Justification: The work is methodological research with synthetic experiments and public benchmark datasets, and it does not involve human-subject experiments, private data collection, or release of high-risk models or datasets.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes].

Justification: The work is foundational statistical methodology for valid post-hoc inference after active data collection and has the potential to broadly influence the machine learning community. On the other hand, it does not present significant ethical concerns or foreseeable societal consequences because this work is theoretical and, as of now, has no direct applications that might impact society or raise ethical considerations.

## Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A].

Justification: This study is on the statistical reliability of AI and poses no risk of misuse. The paper does not release pretrained generative models, scraped datasets, or other assets with a high risk of misuse.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes].

Justification: We appropriately credited all the code, data, and models used in this study. Guidelines:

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

Answer: [N/A].

Justification: This paper does not release pretrained generative models, scraped datasets, or other assets.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A].

Justification: The paper does not involve crowdsourcing experiments or research with human subjects.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A].

Justification: The paper does not involve crowdsourcing or human-subject research, so IRB approval or an equivalent review is not applicable.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A].

Justification: The core methodology does not use LLMs as an important, original, or non-standard component.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.