# Validating Causal Abstraction Metrics on Simulated Complex Systems

**Maxime Méloux**<sup>1</sup> **Tiago Pimentel**<sup>2</sup> **François Portet**<sup>1</sup> **Maxime Peyrard**<sup>1 1</sup>Université Grenoble Alpes, CNRS, Grenoble INP, LIG <sup>2</sup>ETH Zürich {melouxm, portetf, peyrardm}@univ-grenoble-alpes.fr tiago.pimentel@inf.ethz.ch

## Abstract

A central goal of science is to produce valid explanations of complex systems: high-level causal accounts that faithfully reflect the behavior of lower-level mechanisms. Yet no consensus exists on how to measure whether a proposed high-level explanation is actually valid. We introduce a benchmark of ten complex systems spanning both discrete and continuous state spaces, as well as static and dynamical regimes, each equipped with consensual ground-truth causal explanations and invalid contrastive conditions. Within a unified causal abstraction framework, we systematically evaluate over thirty candidate metrics drawn from observational, functional, information-theoretic, and causal families. Our results show that only the latter reliably discriminates valid from invalid abstractions, and only when incorporating faithfulness testing over unmapped variables. Building on these findings, we introduce the Causal Abstraction Error (CAE), a continuous validity metric with an explicit faithfulness test, which passes all discrimination tests across every system and can converge with as few as 30 sampled interventions. We offer it as a general-purpose metric for the discovery and validation of high-level explanations.

## 1 Introduction

A central goal of science is to produce **explanations**: not merely descriptions or predictions, but accounts of why phenomena occur [Hempel, 1965, Woodward, 2004]. While the philosophy of science has long debated what explanations are, a working consensus has emerged around a few core desiderata: good scientific explanations should be causally informative [Woodward, 2004, Pearl, 2009, Salmon, 1984], parsimonious [Kitcher, 1989, Batterman and Rice, 2014], and appropriately scoped to the context and level of description at which the target phenomenon is best characterized [Lombrozo, 2006, Potochnik, 2017]. Finding good explanations is particularly difficult when the system under study exhibits what Warren Weaver famously called organized complexity [Weaver, 1991]: systems with many interacting parts that are neither so disordered as to yield to statistical averaging, nor so simple as to admit direct analytic treatment. The appropriate high-level variables for explanation must be discovered, and the class of functions that legitimately aggregate low-level quantities into those variables is itself a subject of inquiry [Hoel et al., 2013, Potochnik, 2017].

This raises a fundamental challenge: what are useful high-level variables, and how should they be defined from lower-level quantities? Different fields studying different classes of complex systems have developed their own candidate answers, such as firing rates and population codes in systems neuroscience [Cunningham and Yu, 2014], or species abundance and trophic levels in ecology [Loreau, 2010]. However, a unified cross-disciplinary methodology for evaluating high-level explanations of complex systems remains elusive. A sobering illustration of why comes from Jonas and Kording [2017], who applied the standard causal and statistical toolkit of neuroscience to a fully observable microprocessor: a relatively simple system engineered for modular, hierarchical organization. In doing so, they failed to recover meaningful high-level properties of this system. The recent success of artificial intelligence (AI) offers a similar account. Similarly to microprocessors, modern AI systems are structurally complex, yet they are fully observable and perfectly manipulable, a rare property in the natural sciences. This privileged epistemic access makes AI systems a methodological laboratory for the science of complex systems [Holtzman et al., 2025], to develop and test explanation discovery procedures in simplified settings. Yet, AI interpretability has also proven sobering, with a large tendency to produce false positive findings and explanations that are unstable and not generalizable [Hewitt and Liang, 2019, Ravichander et al., 2021, Méloux et al., 2025a].

A general metric for evaluating proposed high-level explanations of low-level complex systems is therefore a prerequisite to move forward: without it, the discovery and evaluation of candidates cannot be done rigorously, and progress is hard to measure or transfer across domains. Yet, no such agreed-upon, general metric exists. A growing body of work has begun addressing this gap through the lens of **causal abstraction** [Beckers and Halpern, 2019], the idea that a high-level causal model is a valid explanation of a low-level system if interventions at the high level correspond faithfully to interventions at the low level under a postulated abstraction map. This framework is conceptually appealing and promising, but existing implementations differ in important ways: in whether they treat abstraction as exact or approximate [Beckers et al., 2020], and in how they handle distributions over inputs or over interventions [Geiger et al., 2021, 2025]. Current concrete metric implementations developed in the field of AI interpretability have also been shown to suffer from the global issues of striking false positives and non-generalizable findings [Sutter et al., 2025, Méloux et al., 2025a].

**In this work,** we set out to systematically test, compare, and benchmark a wide range of proposed explanation metrics, observational, information-theoretic, symbolic, and causal, across a diverse collection of idealized complex systems with known, consensual high-level explanations. Rather than confining ourselves to a single domain, we deliberately span systems that vary across multiple dimensions: (i) with discrete versus continuous state spaces, (ii) with static versus temporal dynamics, (iii) with disordered versus structured complexity (in Weaver’s sense). For each system, we manually construct the alignment function mapping low-level variables to high-level ones, implement all pairs within a shared conceptual formalism (causal abstraction) and a unified programmatic API supporting both observational and interventional queries. Finally, we handcraft contrastive perturbations, modifications to either the low-level or high-level model that render the proposed explanation invalid, allowing us to test whether each candidate metric correctly recognizes broken explanations as well as valid ones. This is an empirical test of the practical operationalization of existing conceptual ideas.

Our results provide strong support for the causal abstraction research program, but only for specific distributional variants. We further introduce the Causal Abstraction Error (CAE), an error measure that incorporates a principled treatment of distributional inputs and interventions, a built-in faithfulness measurement, and produces a real-valued degree-of-violation score. The CAE passes all contrastive tests across every system class we examine and outperforms related causal abstraction variants.

## 2 Metrics of Explanation Validity

Following the framework of Pearl [2009] and Beckers and Halpern [2019], we model the studied system as a structural causal model (SCM). Dyer et al. [2024] previously adopted Pearl’s modeling assumption that simulated complex systems belong to this class.

**Definition 2.1 (Structural Causal Model)** A structural causal model is a tuple $\begin{array} { r l } { \mathcal { M } } & { { } = } \end{array}$ $\langle \mathcal { U } ,   \mathcal { V } ,   \mathcal { R } ,   \mathcal { F } ,   P _ { \mathcal { U } } \rangle$ , where U is a set of exogenous variables with joint distribution $P _ { \mathcal { U } } ; \mathcal { V }$ is a set $o f$ endogenous variables; $\mathcal { R } = \{ \mathcal { R } _ { W } \} _ { W \in \mathcal { U } \cup \mathcal { V } }$ assigns a range to every variable; and $\mathcal { F } = \{ f _ { V } \} _ { V \in \mathcal { V } }$ is a set of structural equations, each determining $\bar { V }$ from its direct causes $\operatorname { P a } ( V ) \subseteq { \mathcal { V } }$ and a noise term $\mathcal { U } _ { V } \subseteq \mathcal { U }$ . For any subset $\mathcal { W } \subseteq \mathcal { U } \cup \mathcal { V } ,$ , we write $\mathcal { R } _ { \mathcal { W } }   f _ { } { o r }$ its joint range.

We write $\mathcal { M } ( \mathcal { W } \mid u , \mathrm { d o } )$ for the joint value assumed by the variables $\mathcal { W } \subseteq \mathcal { V }$ in M under exogenous realization $u \in \mathcal { R } _ { \mathcal { U } }$ and intervention do (empty do is the observational case); for a single variable V , we abbreviate $\mathcal { M } ( V \mid u , \mathrm { d o } )$ . For deterministic models, we omit the vacuous dependence on u.

A computational explanation is a surrogate model $\mathcal { E }$ taken from some admissible class $\mathfrak { E } ,$ intended to account for the behavior of M at a relevant level of abstraction. The central question studied in this paper is: Under what conditions is $\mathcal { E }   a$ valid computational explanation of M under $P _ { \mathcal { U } } ?$ Radically different answers to this question have been proposed. We briefly discuss here the ones we evaluate and offer a more in-depth description in Appendix B.

**Observational validity.** The most elementary criterion is observational equivalence: E should reproduce the measurable outputs of M under the natural input distribution. For deterministic settings, this is operationalized via pointwise discrepancy metrics, including MSE, RMSE, $L ^ { 2 }$ , and their normalized variant NMSE, together with the coefficient of determination $R ^ { 2 }$ [Koza, 1994, Ljung, 1999]. Complexity-regularized variants such as AIC [Akaike, 1974], BIC [Schwarz, 1978], MDL [Rissanen, 1978], and Mallows’ $C _ { p }$ [Mallows, 1973, Lee and Ghosh, 2009] penalize explanation complexity to prevent overfitting. When M is stochastic, distributional similarity is measured via measures like KL divergence, the symmetric JS divergence, or the kernel-based MMD [Gretton et al., 2012]; HSIC [Gretton et al., 2005] can further test whether residuals of the explanation are independent of the input, probing global agreement. For dynamical systems, validity must hold over entire trajectories: we evaluate trajectory MSE, dynamic time warping [DTW; Sakoe and Chiba, 1978], temporal autocorrelation matching, and spectral analysis [Percival and Walden, 1993]. Finally, we also consider symbolic regression methods like the SINDy evaluator [Brunton et al., 2016], which scores an explanation by the residual of its governing equations on the observed state derivatives. All observational criteria share a fundamental limitation called equifinality [Valogianni and Padmanabhan, 2022, Collins et al., 2024]: distinct mechanisms can be observationally indistinguishable, yielding explanations that often do not generalize [Ghorbani et al., 2019, Kindermans et al., 2019, Méloux et al., 2025b].

**Functional validity.** Functional criteria require that E additionally reproduce the input–output response profile of M. Variance decomposition via ANOVA or Sobol sensitivity indices [Sobol’, 2001] decomposes output variance into per-input contributions and interactions, with validity requiring agreement between the indices of the high-level model E and the low-level model M. At the local level, the infidelity metric [Yeh et al., 2019], adapted to the two-model setting, measures whether E and M agree on their per-input attribution vectors. This replaces the original single-model attribution formulation with a two-model sensitivity comparison, using E itself as the local linear approximation. LIME [Ribeiro et al., 2016] and SHAP [Lundberg and Lee, 2017] can be understood as proxies for this notion. Globally, relational fidelity [Collins et al., 2024] requires consistency of output differences across all input pairs, ensuring that E preserves the functional geometry of M. However, functional criteria still remain agnostic to internal mechanisms.

**Information-theoretic and representational validity.** A third class of criteria requires that E reproduce the representational structure of M. This can be measured by representational similarity analysis [Kriegeskorte et al., 2008]. Similarly, probing accuracy [Alain and Bengio, 2018, Pimentel et al., 2020] measures whether the variables posited by E are decodable from the internal states of M. The information bottleneck (IB) Lagrangian [Tishby et al., 2000] characterizes valid representations as those achieving an optimal compression–relevance trade-off. Complexity shift [Zenil et al., 2019] measures whether E induces comparable transformations under perturbation, assessed via Kolmogorov complexity. These criteria capture what information is present, but not how it is causally transformed [Elazar et al., 2021, Lasri et al., 2022, Teney et al., 2022].

**Causal and interventional validity.** The strictest criteria require E to correctly reproduce M’s behavior under active interventions. Symbion [Gritti et al., 2020] is a binary-analysis technique that interleaves symbolic and concrete execution, using consistency between symbolic and concrete states to guide analysis through code regions that are difficult to handle symbolically. We draw inspiration from this notion of symbolic–concrete consistency to define a Symbion-inspired validity metric. The causal sensitivity index and the related structural deviation metric [Katende, 2025] measure how much the interventional consistency score between E and M changes when each parameter of E is zeroed-out or perturbed by a fixed fraction, respectively. Mechanistic interpretability [Olah et al., 2020] seeks to recover the sparse circuits [Vig et al., 2020, Meng et al., 2022] implementing a given behavior, with validity defined by output agreement under computational interventions. Finally, ϵ-machines [Crutchfield and Young, 1989, Shalizi and Crutchfield, 2001] define the canonical valid explanation as the minimal sufficient statistic for predicting the next steps of a dynamical system, M, potentially under interventions. The dynamic causal consistency (DCC) criterion [Grosse-Wentrup et al., 2024] offers a practical implementation of this idea.

## 2.1 Zooming in on Causal Abstraction

Causal abstraction aims to provide a mathematical foundation for determining when high-level models can safely be considered as causal proxies for low-level ones [Chalupka et al., 2016, Rubenstein et al.,

2017, Beckers and Halpern, 2019]. It is the central conceptual framework in this work. We explore its formal definitions and the ongoing debates regarding its precise framing.

**Overview.** We denote M as the micro- (or low-level) model and $\mathcal { E }$ as the macro- (or high-level) model. E is now also defined as an SCM. An abstraction between these models is defined by a mapping $\tau : \mathcal { R } ^ { \mathcal { M } } \to \mathcal { R } ^ { \mathcal { E } }$ which specifies how low-level computations in $\mathcal { M }$ translate to high-level ones in E. Zennaro [2022] reviews properties of existing definitions of valid abstractions and their evolution [Rubenstein et al., 2017, Beckers and Halpern, 2019, Beckers et al., 2020, Rischel, 2020, Rischel and Weichwald, 2021, Otsuka and Saigo, 2022]. Two key categories of properties are relevant for us: **formal structural properties** of the mapping itself and **consistency properties**, which ensure that reasoning with either the micro- or the macro-model leads to causally consistent outputs.

**Structural Properties.** Structural properties define constraints on the abstraction mapping $\tau ,$ determining which types of abstraction maps are permissible. Minimal but sufficient properties to model the complex systems we consider are as follows:

**1. Surjective disjoint coarse-graining of variables**: We take the coarse-graining map to be $a { : } \mathcal { V } _ { \mathcal { M } } { \to } \mathcal { V } _ { \mathcal { E } } \cup \{ \Phi \}$ , surjective onto $\mathcal { V } _ { \mathcal { E } }$ , where Φ is a designated dummy sentinel that collects all unmapped micro-variables; the (possibly empty) unmapped set is $a ^ { - 1 } ( \Phi )$ . The map assigns each micro-variable to exactly one macro-variable or to $\Phi ,$ and surjectivity guarantees that every substantive macro-variable is grounded in at least one micro-variable. This corresponds to the **constructive** setting [Beckers and Halpern, 2019], which is widely used [Zennaro et al., $2 0 2 3  a ,$ Kekić et al., 2023, Zhu et al., 2024] and that we adopt throughout. The dummy $\Phi$ carries no structural equation and no value map; it plays an operational role only during sampling, where intervening on it represents interventions on the unmapped micro-variables.

**2. Surjective value mapping**: The coarse-graining map only associates variables (structural). We must also specify how micro-states map to macro-states (contents). This is achieved via a set of **value maps** $\tau _ { X } : \mathcal { R } _ { a ^ { - 1 } ( X ) } ^ { \mathcal { M } } \to \mathcal { R } _ { X } ^ { \mathcal { E } }$ , which determines, for each macro-variable X, how its state arises from the states of its associated micro-variables. We require each value map to be surjective to guarantee that every possible macro-state can be realized from some micro-states.

Finally, the abstraction map τ consists of a surjective (disjoint) coarse-graining map $a ,$ the set of all surjective value maps $( \tau _ { X } )$ , and the noise map $\tau _ { u }$

**Consistency Property.** For a given macro-intervention $\nu = ( X   =   x )$ , applied as $\mathrm { d o } ( \nu )$ , multiple compatible micro-level interventions $\mu = ( a ^ { - 1 } ( X ) = \tau _ { X } ^ { - 1 } ( x ) )$ may exist, applied as do $( \mu )$ , since $\tau _ { X }$ is not typically injective (multiple micro-states may realize the same macro-state). Let $\mu$ be one such micro-intervention. We overload τ to the induced map on interventions, lifting targets via a and values via $\tau _ { X }$ .Then, the consistency property requires that ${ \boldsymbol { \tau } } ^ { \prime } \mathbf { S }$ noise-variable map $\widetilde { \tau _ { u } : \mathcal { R } _ { \mathcal { U } } ^ { \mathcal { M } } \to \mathcal { R } _ { \mathcal { U } } ^ { \mathcal { E } } }$ satisfy, for every compatible pair of interventions $( \nu , \mu )$ and every $u \in \cal { R } _ { U _ { M } } , E ( V _ { E } | \tau _ { u } ( u ) , \mathrm { \hat { d o } } ( \nu ) ) =$ $\tau ( \mathcal { M } ^ { ' } ( \mathcal { V } _ { \mathcal { M } } | u , \dot { \operatorname { d o } } ( \mu ) ) )$ . This pointwise counterfactual consistency requires both models to coincide for every exogenous realization. When $\mathcal { E }$ is deterministic, this equation reduces to $\mathcal { E } ( \mathcal { V } _ { \mathcal { E } } \mid \mathrm { d o } ( \nu ) ) =$ $\tau ( \mathcal { M } ( \dot { \mathcal { V } _ { \mathcal { M } } } \mid \tilde { u , \operatorname { d o } } ( \mu ) ) )$ , which is the primary criterion implemented in this work. This is typically visualized via a commuting diagram [Beckers and Halpern, 2019]:

$$
\begin{array} { c } { \mathcal { E } ( X ) \xrightarrow { \quad \operatorname { d o } ( \nu ) \quad } \mathcal { E } ( Y ) } \\ { \tau _ { X } \mathord { \uparrow \vphantom { \mathcal { E } ( X ) } \begin{array} { c } { \quad \operatorname { d o } ( \nu ) } \\ { \quad \tau _ { Y } \mathord { \uparrow \vphantom { \mathcal { E } ( X ) } } } \\ \end{array}  } } \\ { \mathcal { M } ( a ^ { - 1 } ( X ) ) \xrightarrow { \operatorname { d o } ( \mu ) } \mathcal { M } ( a ^ { - 1 } ( Y ) ) } \\ \end{array}
$$

**Measuring Consistency Errors.** From the consistency requirement, it is possible to derive an error measure, quantifying how far a macro-model (and its associated abstraction map) is from being a valid causal abstraction of a given micro-model. A general formulation of such a measure is given by:

$$
E _ { \tau } ( \nu , \mu ) = D \big ( \mathcal { E } ( \mathcal { Y } \mid \operatorname { d o } ( \nu ) ) , \; \tau _ { \mathcal { Y } } \big ( \mathcal { M } ( a ^ { - 1 } ( \mathcal { Y } ) \mid \operatorname { d o } ( \mu ) ) \big ) \big ) \: ,
$$

where $\mathcal { V } \subseteq \mathcal { V } _ { \mathcal { E } }$ is a set of macro-variables (scored jointly), and $D$ is a pointwise dissimilarity metric $( \mathrm { e . g . ,   M S E } )$ in the deterministic setting, or a distributional divergence for stochastic models. The function $E _ { \tau } ( \nu , \mu )$ quantifies the degree of consistency violation for a given macro-intervention ν and one associated micro-intervention $\mu .$ Different approaches have been proposed to define a global consistency error: Zennaro et al. [2023a] adopts the worst-case error over $( \nu , \mu )$ , defining $\begin{array} { r } { E _ { \tau } = \operatorname* { s u p } _ { \nu , \mu } E _ { \tau } ( \nu , \mu ) } \end{array}$ and using the Jensen-Shannon divergence as the choice for $D .$ Then, Zhu et al. [2024] and Kekic et al. ´ [2023] employ the Kullback-Leibler divergence and compute the expectation over interventions, facilitating sample-based approximations. A different approach is interchange intervention accuracy (IIA; Geiger et al., 2022), developed especially for neural networks. IIA requires a variable correspondence (a coarse-graining) and a mechanism to copy the micro-state realizing a source macro-value into a target run, but it does not require a full surjective value map with invertible preimages, and it checks consistency only at output variables. Even perfect IIA therefore does not certify causal abstraction in the general sense, since intermediate variables may still violate consistency [Méloux et al., 2025a, Sutter et al., 2025].

**Faithfulness.** The standard definition of causal abstraction does not require all low-level variables in $\mathcal { V } _ { M }$ to be mapped: $a ^ { - 1 } ( \Phi )$ may be non-empty. This is natural for AI interpretability, where explanations often posit that only a small subset of a neural network is relevant to a behavior [Olah et al., 2020, Conmy et al., 2023], and similar sparsity assumptions appear in biological systems [Rochefort et al., 2009, Meunier et al., 2010]. Yet, declaring excluded components causally irrelevant is a strong empirical claim, that must be tested. In circuit discovery, this is captured by **faithfulness**: unmapped neurons should be intervened on to verify that they do not influence the proposed circuit computation [Hanna et al., 2024]. Existing operationalizations of causal abstraction largely take the relevant variable set as modeler-provided, rather than testing whether excluded variables are genuinely inert [Zennaro et al., 2023a, Kekic et al. ´ , 2023, Zhu et al., 2024]. Faithfulness checks reject explanations that incorrectly assume away causal influence from omitted components.

## 3 The Causal Abstraction Error

Building upon existing causal alignment error measures [Zennaro et al., 2023a, Kekic et al. ´ , 2023, Zhu et al., 2024], we define a new metric that explicitly captures faithfulness in causal abstraction. We first define what we term an instance-level abstraction error (IAE):

$$
\scriptstyle \operatorname { I A E } \left( \mathcal { M } \stackrel { \tau } { \to } \mathcal { E } , \mathcal { Y } \; \mid \; u , \; \operatorname { d o } ( \mu , \nu ) \right) = D \left( \mathcal { E } ( \mathcal { Y } \; \mid \; \tau _ { u } ( u ) , \; \operatorname { d o } ( \nu ) ) , \; \tau _ { \mathcal { Y } } \left( \mathcal { M } ( a ^ { - 1 } ( \mathcal { Y } ) \; \mid \; u , \; \operatorname { d o } ( \mu ) ) \right) \right)\tag{1}
$$

where ${ \mathcal { Y } } \subseteq { \mathcal { V } } _ { \mathcal { E } }$ is a set of macro-variables (scored jointly), and D is a dissimilarity over $\mathcal { R } _ { \mathcal { Y } } ^ { \varepsilon }$ . In words, this metric computes whether, given a controlled exogenous value u and intervention $\mathrm { d o } ( \mu , \nu )$ the two SCMs produce compatible outputs for variables $\bar { y }$ at a counterfactual level. However, this is an instance-level error. In practice, we are interested in how our high-level explanation performs across several exogenous values and interventions. We thus define two variants of **causal abstraction error** (CAE) that differ in how we aggregate these values:

$$
{ } _ { \mathsf { C A E } _ { \downarrow } ^ { \mathsf { A g g } } } ( \mathcal { M } \overset { \tau } { \to } \mathcal { E } , \mathcal { Y } ) = \mathsf { A g g } _ { \nu \sim P _ { I } , \mu \sim P _ { \tau ^ { - 1 } ( \nu ) } , u \sim P _ { \mathcal { U } _ { \mathcal { M } } } } \Big [ \mathsf { I A E } \left( \mathcal { M } \overset { \tau } { \to } \mathcal { E } , \mathcal { Y } \mid u , \operatorname { d o } ( \mu , \nu ) \right) \Big ]\tag{2a}
$$

$$
{ } _ { \mathsf { C A E } _ { \uparrow } ^ { \mathsf { A g g } } } ( \mathcal { M } \overset { \tau } { \to } \mathcal { E } , \mathcal { Y } ) = \mathsf { A g g } _ { \mu \sim P _ { I } , \; u \sim P _ { \mathcal { U } _ { \mathcal { M } } } } \left[ \operatorname { I A E } \left( \mathcal { M } \overset { \tau } { \to } \mathcal { E } , \mathcal { Y } \mid u , \operatorname { d o } ( \mu , \nu ) \right) \right]\tag{2b}
$$

where $P _ { I }$ denotes a distribution over interventions on the set of micro- or macro-variables (in the ↑ and the ↓ variant, respectively); and $P _ { \tau ^ { - 1 } ( \nu ) }$ denotes a distribution over micro-interventions $\mu$ compatible with $\nu , \mathrm { i . e . }$ , for which $\nu = \tau ( \mu )$ CAE thus aggregates IAE values using a function Agg which operates over the indexed variables $( \nu , \mu , u )$ through distributions $P _ { I } , P _ { \tau ^ { - 1 } ( \nu ) } ,$ , and $P _ { \mathcal { U M } } ;$ this function can be, e.g., the expectation, supremum, infimum, or combinations thereof. Notably, the aggregation over exogenous variables $u \sim P _ { \mathcal { U } _ { \mathcal { M } } }$ could be folded with the dissimilarity metric $D$ and replaced by a distributional divergence instead (e.g., JSD, KL, MMD) for stochastic models, computing e.g. $\operatorname { K L } \bigl ( \mathcal { E } ( \mathcal { Y } \mid \operatorname { d o } ( \tau ( \mu ) ) ) , \tilde { \tau } _ { \mathcal { Y } } \bigl ( \mathcal { M } ( a ^ { - 1 } ( \mathcal { Y } ) \mid \operatorname { d o } ( \mu ) ) \bigr ) \bigr )$ , where u is marginalized out; in that case, CAE would measure causal consistency at the intervention (instead of counterfactual) level.

In the top-down variant $( \downarrow )$ , macro-interventions are grounded to compatible micro-interventions via $\tau _ { X } ^ { - 1 }$ ; in the bottom-up one (↑), micro-interventions are drawn directly and lifted to the macro level via $\tau _ { X }$ . Note that these two approaches are equivalent in their zero set; however, their non-zero estimates may differ due to sampling decisions. Both arguments of $D$ lie in the macro-variable range $\mathcal { R } _ { \mathcal { Y } } ,$ avoiding ill-posedness from $\tau _ { \mathcal { Y } }$ being non-injective. Faithfulness is integrated in both variants: $P _ { I }$ can select the dummy macro-variable $\bar { \Phi }$ as an intervention target $( \mathbf { o r } ,$ in the ↑ variant, it can target the unmapped micro-variables $a ^ { - 1 } ( \Phi ) )$ , which the proposed explanation claims are causally inert. We also define non-faithful variants, denoted by the subscript $\mathrm { N F } ^ { \vdots }$ in those, $P _ { I }$ excludes Φ.

**Relation to Zennaro et al. [2023b].** That work defines four related metrics; ISIL and IC are the closest to CAE↓ and CAE↑ respectively. Beyond the faithfulness consideration, three differences are worth noting. First, their metrics aggregate by supremum; ours use expectation, which is easier to estimate by sampling. Second, their framework is restricted to finite variable domains, whereas CAE handles continuous value maps directly. Third, their stochastic treatment prevents compositionality of valid abstractions from being preserved, which is not the case for the CAE (see Appendix D).

## 3.1 Practical Estimation

In all of our experiments, we use the expectation E, approximated by the empirical mean, as the aggregation operator Agg in CAE’s definition. Both CAE variants thus use expectations amenable to Monte Carlo estimation. The formalism samples only exogenous variables u $\dot { \in \mathcal { R } } _ { \mathcal { U } } ^ { \mathcal { M } } ;$ the macro-level exogenous variables enter only through the mapping $\tau _ { u }$ . In our systems, E is deterministic, making $\tau _ { u }$ vacuous (the identity, as there is no macro-exogenous noise to map), so each Monte Carlo sample is determined solely by the draw of the intervention $( \nu , \mu )$ together with any sampled u $\in \mathcal { R } _ { \mathcal { U } } ^ { \mathcal { M } }$ For models M that are internally stochastic (e.g., the Lennard–Jones gas), additional simulator randomness is generated independently for each model evaluation. Since our implementation does not specify a coupling map for this internal randomness across the micro- and macro-level models, the resulting comparison is distributional rather than pointwise. Accordingly, these experiments instantiate the interventional interpretation of CAE (the folded-divergence form) rather than a counterfactual interpretation, which would require a well-defined coupling $\tau _ { u }$ that identifies corresponding exogenous realizations across the two levels. We return to this limitation in Section 6.1.

**Sampling macro-interventions** $( P _ { I }$ **in** $\mathrm { C A E _ { \downarrow } ) . }$ **.** We define $P _ { I }$ as the following hierarchical distribution. First draw a cardinality $k \sim \operatorname { U n i f o r m } \dot { \{ 1 , \dots , \operatorname* { m i n } ( | \mathcal { V } _ { \mathcal { E } } |$ , max\_interventions)}; then draw the target set S uniformly among all size-k subsets of $\nu _ { \varepsilon } ;$ finally draw intervention values $\mathbf { x } _ { S }$ with each x<sub>V</sub> $( V \in { \mathcal { S } } )$ i.i.d. uniform on the domain $\mathcal { R } _ { V }$ . We draw n such interventions $\{ \nu ^ { ( i ) } \} _ { i = 1 } ^ { n } \sim P _ { I }$

Sampling compatible micro-interventions $( P _ { \tau ^ { - 1 } ( \nu ) }$ in $\mathrm { C A E _ { \downarrow } ) , }$ **.** For each macro-intervention ν on variables $\mathcal { S } ,$ we sample a compatible micro-intervention by applying the inverse value map to each intervened variable: for $V \in { \mathcal { S } }$ with intervened value $x _ { V }$ , we compute the preimage $\tau _ { V } ^ { - 1 } \bar { ( } x _ { V } )$ and sample a micro-state from it, which corresponds to the construction from Zennaro et al. [2023a].

**Sampling micro-interventions** $( P _ { I }$ **in** $$\mathrm { C A E } _ { \uparrow } ) .$$ **.** We draw n micro-interventions $\{ \mu ^ { ( i ) } \} _ { i = 1 } ^ { n }   \sim   P _ { I }$ directly, using the same multi-node scheme as above but operating over micro-variable domains. The corresponding macro-intervention is obtained by applying $\tau _ { X }$ to the intervened micro-state.

**Testing faithfulness.** We test faithfulness by augmenting the macro-intervention pool with the dummy Φ. At each sample, Φ is included in the selected intervention targets with a custom probability. When selected, we first ground the substantive interventions to micro-values as usual, then overwrite the micro-value of each unmapped variable with sampled noise before executing $\mathcal { M }$ (in the ↑ variant, $a ^ { - 1 } ( \Phi )$ is instead included directly in the micro-intervention pool): Gaussian noise for continuous variables, uniform $\{ - 1 , 0 , 1 \}$ perturbations for integers, and random resampling for Booleans. Since Φ is a sentinel, it induces no intervention on the macro side: any shift in the abstracted output relative to the unperturbed run reflects a causal influence of $a ^ { - 1 } ( \Phi )$ and increases the consistency error.

## 4 A Benchmark of Simulated Complex Systems

A central obstacle in evaluating explanation-validity metrics is the lack of naturally occurring systems paired with objective ground-truth explanations. Human judgment is an inadequate substitute: an explanation can be plausible (convincing to a human) without being faithful (an accurate account of the underlying mechanism), and users often prefer the former even when it is incomplete or misleading [Jacovi and Goldberg, 2020, Ancona et al., 2019, Herman, 2017]. Further, existing benchmarks typically evaluate desirable properties of explanation methods (sparsity, stability, localization, or causal robustness) rather than whether an explanation recovers a known valid high-level causal account. For instance, SAEBench [Karvonen et al., 2025] scores sparse autoencoders on feature disentanglement and reconstruction quality, and RAVEL [Huang et al., 2024] measures how cleanly interventions isolate targeted attributes; both ask whether a method behaves well by some proxy, not whether its output matches a ground-truth mechanism. The distinction matters because a method can score well on stability or sparsity while still recovering the wrong causal structure.

We address both issues above by constructing a benchmark of idealized complex systems whose high-level explanations are known and analytically justified at the relevant abstraction level. This benchmark enables us to verify two desired properties for a target metric: it should assign near-zero error to correct explanations, and it should detect controlled failures produced by invalid explanations. A key contribution of this work is the manual alignment of these heterogeneous systems with their high-level explanations integrated within a common framework. The benchmark spans many systems chosen to cover different abstraction types, yet all systems admit clean causal-abstraction representations and, more strongly, constructive causal abstractions. This provides a reusable resource and a nontrivial empirical demonstration of the breadth of the causal abstraction program. For each system, we provide the high-level model, low-level implementation, abstraction map, and manually crafted invalid contrastive scenarios. Full details are given in Appendix E; Table 1 summarizes the systems.

Table 1: Benchmark systems. Each row is a manually aligned ground-truth abstraction pair (M, E, τ ). The benchmark spans discrete (D) and continuous (C) state spaces, static and dynamical regimes, and local, spatial, and global constructive maps. Structure describes how each macroobservable is formed from the micro-state; for “aggregation” and “observables”, this is performed within M’s measurement, with τ acting as the identity on the resulting macro-variables. Rows shaded in light blue are dynamical systems. For every pair, we also provide invalid contrastive conditions by perturbing the model, the map, or the validity regime; full details are in Appendix E.

<table><tbody><tr><td rowspan="2">System</td><td rowspan="2">Low level M</td><td rowspan="2">High level E</td><td colspan="2">Constructive abstraction map τ</td></tr><tr><td>Type</td><td>Structure</td></tr><tr><td>Gas</td><td>Lennard-Jones particles</td><td>Ideal gas / VdW law</td><td>C → C</td><td>global / aggregation</td></tr><tr><td>Predator-prey</td><td>Agent-based model</td><td>Lotka-Volterra ODE</td><td>D → C</td><td>global / aggregation</td></tr><tr><td>Heat equation 1D</td><td>Brownian particles</td><td>1D heat equation</td><td>C → C</td><td>spatial / binning</td></tr><tr><td>Heat equation 2D</td><td>Phonon/lattice simulation</td><td>2D heat equation</td><td>C → C</td><td>spatial / smoothing</td></tr><tr><td>Ising model</td><td>MD/Monte-Carlo simulator</td><td>Nearest-neighbor Ising model</td><td>C → C</td><td>global / observables</td></tr><tr><td>Tracr transformer</td><td>Compiled transformer states</td><td>Symbolic sort-rank program</td><td>D → D</td><td>local / decoding</td></tr><tr><td>Gene regulatory network</td><td>Multi-valued GRN</td><td>Binary Wg-Fz rule</td><td>D → D</td><td>local / threshold</td></tr><tr><td>Logic circuit</td><td>Wire-level Boolean circuit</td><td>Multi-bit gate circuit</td><td>D → D</td><td>local / functional</td></tr><tr><td>Transistor circuit</td><td>SPICE/MOSFET voltages</td><td>Boolean gate network</td><td>C → D</td><td>local / threshold</td></tr><tr><td>MOS 6502 CPU</td><td>Transistor-level sim.</td><td>Gate-level sim.</td><td>D → D</td><td>local / functional</td></tr><tr><td>MOS 6502 CPU</td><td>Transistor-level sim.</td><td>ISA-level sim.</td><td>D → D</td><td>local / functional</td></tr><tr><td>MOS 6502 CPU</td><td>Transistor-level sim.</td><td>ISA-level sim.</td><td>D → D</td><td>local / functional</td></tr></tbody></table>

## 5 Results

We evaluate metrics along three dimensions in sequence: classification performance under high sampling, discrimination of structurally invalid abstractions in controlled experiments, and sampling efficiency as a function of model size.

**Benchmarking Metrics.** We begin by asking which metrics can, in principle, separate valid from invalid abstractions when sampling is not a constraint. We evaluate all metrics in the asymptotic regime on every (valid, invalid) abstraction pair in the benchmark, with full results reported in Appendices A.1 and A.2. These results motivate two principled thresholds: after normalization, a metric should score at most 0.10 on a valid abstraction and at least 0.15 on an invalid one. Figure 1 uses these thresholds to assess the classification performance of each metric across the benchmark.

Coverage (applicability) immediately eliminates a large subset of candidates. Temporal metrics (TrajMSE, DTW, Autocorr, Spectral, SINDy) are defined only for dynamical systems; Symbion requires finite discrete label spaces; $C _ { p }$ requires a linear proxy model with a well-defined noise floor; and structural deviation and the causal sensitivity index fail to produce scores on most benchmark systems. Among metrics with broad coverage, information-theoretic scores (IB and CIB Lagrangian) and several functional metrics, such as Sobol indices, structural deviation, and causal sensitivity indices, perform poorly on valid abstractions: they are sensitive to distributional details unrelated to causal consistency and assign high error even to valid abstractions. For invalid abstractions, some metrics attain reasonable precision, but at the cost of low recall. This combination of poor calibration and limited applicability eliminates many candidate metrics from further consideration. Conversely, causal abstraction metrics consistently achieve the highest AUROC and maximum coverage.

![](images/page_7_image_0.jpg)

Figure 1: Precision, recall, and AUROC of each metric, computed over all valid and invalid abstractions of the benchmark (higher is better). Applicability denotes the fraction of abstractions for which each metric was able to be evaluated; by design, many metrics are only applicable to a restricted class of systems. Metric normalization, implementation, and hyperparameters are reported in Appendix F.

**Detection of Controlled Failure Cases.** Classification performance under unlimited sampling does not capture whether a metric can detect the specific structural failures that motivate causal abstraction. We therefore turn to six controlled experiments, each designed to expose a subtle violation that is observationally indistinguishable from the valid condition or manifests only under targeted interventions. The six settings are illustrated in Figure 2 and described in more detail in Appendix C. Figure 3 then reports, for each experiment and metric, whether a Mann–Whitney U test over 100 runs reveals a statistically significant difference between the valid and invalid condition.

![](images/page_7_image_4.jpg)

Figure 2: Causal graphs and abstraction maps for the six controlled experiments. Each panel shows E (top, uppercase) and M (bottom, lowercase). Gray dashed arrows are the abstraction map τ . Red marks what changes in the invalid condition; light gray dashed arrows mark edges present in the valid condition that are removed in the invalid condition. Dashed gray circles are Φ (unmapped) variables; a dashed red circle is a Φ variable introduced only in the invalid condition. X and Y correspond to inputs and outputs of the models, respectively. Each variable is assumed to be perturbed by exogenous noise u, suppressed in the diagrams for visual clarity; refer to Appendix C for details.

![](images/page_7_image_6.jpg)

Figure 3: Controlled failure modes. Each cell reports whether a metric significantly separates the valid and invalid abstraction over 100 runs using a Mann–Whitney U test. CAE is the only family that detects all six targeted invalidities.

The results show that among the metrics that do apply, none of the observational, functional, or information-theoretic criteria achieve consistent discrimination across the six experiments. This is expected: each invalid abstraction is observationally indistinguishable from the valid one or fails only under specific interventional conditions, which are precisely the failure modes that causal abstraction was designed to detect. Within the causal abstraction family, results are more nuanced. IIA only succeeds in detecting the violations in Experiments 4 and 5. Both CAE<sub>NF</sub> variants fail in Experiment 1 and 2; only the CAE variants successfully detect the violations.

![](images/page_8_chart_0.jpg)

![](images/page_8_chart_1.jpg)

![](images/page_8_chart_2.jpg)

![](images/page_8_chart_3.jpg)

![](images/page_8_chart_4.jpg)

Figure 4: How quickly do metrics detect bad abstractions over good ones? For different numbers of sampled interventions $n ,$ we compute each metric 100 times on selected valid and invalid abstractions. We apply a Mann–Whitney U test to the two sets of scores (valid and invalid) and report the fraction of runs for which the results differ significantly $( p < 0 . 0 5 )$ . Note that both NF variants overlap in the leftmost and rightmost plots. Full results are given in Appendix A.

Together, the benchmark results and controlled experiments narrow the candidate set to four metrics. IIA is excluded because, despite broad coverage, it fails to detect the violations in Experiments 3 and 6 where other causal abstraction metrics succeed. The remaining candidates are ${ \mathrm { C A E } } _ { \downarrow }$ and $CAE _{ 个 },$ which we carry forward as the primary metrics. Their faithfulness-free counterparts, CAE↓NF and CAE↑NF, are retained as ablations to isolate the contribution of faithfulness testing.

**Statistical Power.** Having narrowed the candidate set to four metrics, we ask how many interventions each requires to reliably detect an invalid abstraction. Convergence results are reported in Appendix A.3. Figure 4 reports statistical power across selected systems and controlled experiments.

Statistical power converges to nearly 100% within 30 interventions for most systems and all four metrics. Two exceptions stand out. For the gas simulation, power increases more slowly, consistent with the higher variance noted above. Experiment 2 (XOR leak) illustrates the usefulness of faithfulness testing: metrics that include it detect the invalid abstraction as n grows, while their faithfulness-free counterparts consistently fail. The noise condition on the GRN system illustrates the value of top-down sampling: $\mathbf { C A E } _ { \downarrow }$ and $\mathrm { C A E _ { \downarrow N F } }$ can reliably detect the invalid abstraction after 25–30 interventions, while bottom-up metrics converge more slowly. For Experiment 5 (unreachable intermediate states), the picture reverses: faithfulness-aware metrics converge more slowly and exhibit lower power than plain CAE<sub>NF</sub>. CAE↓NF already probes unreachable states by sampling from the full abstract label domain; faithfulness augmentation additionally injects perturbations into unmapped Φ variables, which occasionally push $\mathcal { M }$ into the same micro-region as the unreachable states, inflating the valid-condition score and shrinking the discrimination gap. Faithfulness testing therefore does not miss the invalid abstraction here, but reduces specificity on the valid side.

**Scaling.** Power curves on fixed systems do not reveal how detection cost scales as the high-level model E grows. To answer this question, we construct a controlled scaling experiment using Tracr [Lindner et al., 2023], a compiler that translates RASP programs into exact transformer weights. We compile a sort-rank program for each sequence length $\ell \in$ {2, 3, 4, 5, 6, 8, 10, 12, 15}, yielding transformers of increasing size that compute the rank of each token in the input sequence. The valid high-level model (E) encodes the correct formula $\mathrm{rank}_{i} \widetilde{=} \left| \{ j \neq i : \mathrm{token}_{j} < \right.$ $\{ \mathrm { t o k e n } _ { i } \} \big |$ for all positions i, while the wrong model encodes a specific incorrect hypothesis: the minimumvalued token at position 0 always receives the maximum rank rather than rank 0. This error triggers exactly when $\mathrm { t o k e n _ { 0 } }$ is the minimum element of the sequence, an event with probability $1 / \ell$ under uniform sampling of distinct tokens. The expected number of interventions to observe at least one triggering event therefore grows linearly with ℓ, and analytic calculation gives $n _ { 9 5 \% } \approx 2 . 5 \ell$ for 95% power.

![](images/page_8_chart_11.jpg)

Figure 5: Minimum number of interventions required to reach 95% detection power as a function of $| \mathcal { V } _ { \mathcal { E } } |$ , measured on Tracr sort-rank programs of increasing sequence length (100 runs per length). See details in Appendix A.4.

Figure 5 shows the empirically measured required n for CAE and CAE<sub>NF</sub> as a function of $| \mathcal { E } | = 2 \ell$ (token inputs plus rank outputs). All four metrics follow the predicted linear trend closely. This confirms that the sampling budget is governed primarily by the rarity of the triggering condition in the abstract domain, not by the internal complexity of the transformer. In practice, a wrong explanation that diverges from the correct one on a fraction p of inputs requires $O ( 1 / p )$ interventions to detect with fixed confidence: rare but systematic errors in proposed explanations remain detectable at a cost proportional to their rarity, independent of model depth or width.

## 6 Discussion

This paper asks when a high-level explanation of a low-level system should be trusted. Our benchmark turns this into an empirical stress test: given valid and invalid abstraction pairs, which metrics separate them? The main result is that observational agreement, distribution matching, representational similarity, compression, symbolic fit, and input-output sensitivity can be useful diagnostics, but not validity criteria. Across heterogeneous systems, causal-abstraction metrics are the most reliable. However, our results also show that operationalization matters: not all causal metrics succeed and different implementations fail in different ways. The proposed CAE metrics, which combine multi-node interventions with built-in faithfulness tests, are the only metrics that pass all tests. This makes CAE a natural objective for explanation discovery. Symbolic, gradient-based, evolutionary, and human-guided search procedures all need a criterion that rewards causally valid abstractions. In particular, future work should study adaptive intervention sampling to quickly detect invalid abstraction, CAE-based abstraction discovery, and community extensions of the benchmark. We release the benchmark and all metric implementations on [GitHub](https://github.com/MelouxM/CAE) and [PyPI](https://pypi.org/project/causal-abstraction-eval/) to support this direction.

## 6.1 Limitations

**Validity of a given triple vs. discovery of good triples.** CAE evaluates a specified $( \mathcal { M } , \mathcal { E } , \tau ) ;$ it does not by itself prevent gerrymandered abstraction maps that are made complex enough to pass, the abstraction analogue of the non-linear representation dilemma [Sutter et al., 2025, Méloux et al., 2025a]. Three ingredients mitigate but do not eliminate this: constructive (disjoint) coarse-graining restricts τ to surjective variable partitions; faithfulness testing penalizes maps that silently assume away causal influence; and multi-node interventions probe interaction terms that single-variable checks miss. A complete account of which valid abstractions are also good explanations (parsimony, level-appropriateness) is beyond a consistency metric and remains future work.

**Handling of exogenous noise.** All macro-models in our benchmark are deterministic, and the reported results use $\tau _ { u }$ as the identity. The implementation optionally supports a stochastic high-level model E that carries an exogenous distribution $P _ { M } ;$ its noise is marginalized out and consumed by the distributional divergences (JSD, KL, MMD), instantiating the interventional interpretation of CAE (Section 3.1). The counterfactual regime, with a nontrivial coupling $\tau _ { u }$ that identifies corresponding exogenous realizations across the micro- and macro-levels, is out of scope and left for future work.

**Design choices and inductive bias.** The benchmark necessarily involves design choices that can be debated: systems, valid abstractions, invalid contrasts, and sampled interventions. We mitigate this by trying to span diverse domains and abstraction types, but future versions should include community-contributed systems and possibly blind evaluations.

## Acknowledgements

This work was partially conducted within French research unit UMR 5217 and was partially supported by CNRS (grant ANR-22-CPJ2-0036-01) and by MIAI@Grenoble-Alpes (grant ANR-19-P3IA-0003). It was granted access to the HPC resources of IDRIS under the allocation 2025-AD011014834 made by GENCI.

## References

Hirotugu Akaike. A new look at the statistical model identification. IEEE transactions on automatic control, 19(6):716–723, 1974.

Guillaume Alain and Yoshua Bengio. Understanding intermediate layers using linear classifier probes, 2018. URL [https://arxiv.org/abs/1610.01644.](https://arxiv.org/abs/1610.01644)

Marco Ancona, Enea Ceolini, Cengiz Öztireli, and Markus Gross. Gradient-based attribution methods. Explainable AI: Interpreting, explaining and visualizing deep learning, pages 169–191, 2019.

Khai Loong Aw, Syrielle Montariol, Badr AlKhamissi, Martin Schrimpf, and Antoine Bosselut. Instruction-tuning aligns llms to the human brain, 2024. URL [https://arxiv.org/abs/2312.00575](https://arxiv.org/abs/2312.00575).

Robert Axtell, Robert Axelrod, Joshua M. Epstein, and Michael D. Cohen. Aligning simulation models: A case study and results. Computational & Mathematical Organization Theory, 1(2): 123–141, Feb 1996. ISSN 1572-9346. doi: 10.1007/BF01299065. URL [https://doi.org/10.1007/BF01299065](https://doi.org/10.1007/BF01299065).

Robert W Batterman and Collin C Rice. Minimal model explanations. Philosophy of Science, 81(3): 349–376, 2014.

Sander Beckers and Joseph Y. Halpern. Abstracting causal models. Proceedings of the AAAI Conference on Artificial Intelligence, 33(01):2678–2685, Jul. 2019. doi: 10.1609/aaai.v33i01. 33012678. URL [https://ojs.aaai.org/index.php/AAAI/article/view/4117.](https://ojs.aaai.org/index.php/AAAI/article/view/4117)

Sander Beckers, Frederick Eberhardt, and Joseph Y. Halpern. Approximate causal abstractions. In Ryan P. Adams and Vibhav Gogate, editors, Proceedings of The 35th Uncertainty in Artificial Intelligence Conference, volume 115 of Proceedings of Machine Learning Research, pages 606–615. PMLR, 22–25 Jul 2020. URL [https://proceedings.mlr.press/v115/beckers20a.html](https://proceedings.mlr.press/v115/beckers20a.html).

Yonatan Belinkov. Probing classifiers: Promises, shortcomings, and advances. Computational Linguistics, 48(1):207–219, March 2022. doi: 10.1162/coli\_a\_00422. URL [https://aclanthology.org/2022.cl-1.7/](https://aclanthology.org/2022.cl-1.7/).

A. Annie Steffy Beula, Geno Peter, Albert Alexander Stonier, K. Ezhil Vignesh, and Vivekananda Ganji. Behaviour analysis of modeling and model evaluating methods in system identification for a multiprocess station. Complexity, 2024(1):7741473, 2024. doi: https://doi.org/10.1155/2024/7741473. URL [https://onlinelibrary.wiley.com/doi/abs/10.1155/2024/7741473.](https://onlinelibrary.wiley.com/doi/abs/10.1155/2024/7741473)

Trenton Bricken, Adly Templeton, Joshua Batson, Brian Chen, Adam Jermyn, Tom Conerly, Nick Turner, Cem Anil, Carson Denison, Amanda Askell, Robert Lasenby, Yifan Wu, Shauna Kravec, Nicholas Schiefer, Tim Maxwell, Nicholas Joseph, Zac Hatfield-Dodds, Alex Tamkin, Karina Nguyen, Brayden McLean, Josiah E Burke, Tristan Hume, Shan Carter, Tom Henighan, and Christopher Olah. Towards monosemanticity: Decomposing language models with dictionary learning. Transformer Circuits Thread, 2023. https://transformer-circuits.pub/2023/monosemantic-features/index.html.

Steven L. Brunton, Joshua L. Proctor, and J. Nathan Kutz. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. Proceedings of the National Academy of Sciences of the United States of America, 113(15):3932–3937, April 2016. ISSN 0027-8424. doi: 10.1073/pnas.1517384113. URL [https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4839439/](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4839439/).

Krzysztof Chalupka, Frederick Eberhardt, and Pietro Perona. Multi-level cause-effect systems. In Arthur Gretton and Christian C. Robert, editors, Proceedings of the 19th International Conference on Artificial Intelligence and Statistics, volume 51 of Proceedings of Machine Learning Research, pages 361–369, Cadiz, Spain, 09–11 May 2016. PMLR. URL [https://proceedings.mlr.press/v51/chalupka16.html](https://proceedings.mlr.press/v51/chalupka16.html).

Andrew Collins, Matthew Koehler, and Christopher Lynch. Methods that support the validation of agent-based models: An overview and discussion. Journal of Artificial Societies and Social Simulation, 27(1):11, 2024. ISSN 1460-7425. doi: 10.18564/jasss.5258. URL [http://jasss.soc.surrey.ac.uk/27/1/11.html.](http://jasss.soc.surrey.ac.uk/27/1/11.html)

Arthur Conmy, Augustine Mavor-Parker, Aengus Lynch, Stefan Heimersheim, and Adrià Garriga-Alonso. Towards automated circuit discovery for mechanistic interpretability. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine, editors, Advances in Neural Information Processing Systems, volume 36, pages 16318–16352. Curran Associates, Inc., 2023. URL [https://proceedings.neurips.cc/paper\_files/paper/2023/file/34e1dbe95d34d7ebaf99b9bcaeb5b2be-Paper-Conference.pdf.](https://proceedings.neurips.cc/paper_files/paper/2023/file/34e1dbe95d34d7ebaf99b9bcaeb5b2be-Paper-Conference.pdf)

James P. Crutchfield and Karl Young. Inferring statistical complexity. Phys. Rev. Lett., 63:105–108, Jul 1989. doi: 10.1103/PhysRevLett.63.105. URL [https://link.aps.org/doi/10.1103/PhysRevLett.63.105](https://link.aps.org/doi/10.1103/PhysRevLett.63.105).

RI Cukier, CM Fortuin, Kurt E Shuler, AG Petschek, and J Ho Schaibly. Study of the sensitivity of coupled reaction systems to uncertainties in rate coefficients. i theory. The Journal of chemical physics, 59(8):3873–3878, 1973.

Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, and Lee Sharkey. Sparse autoencoders find highly interpretable features in language models, 2023. URL [https://arxiv.org/abs/2309.08600](https://arxiv.org/abs/2309.08600).

John P Cunningham and Byron M Yu. Dimensionality reduction for large-scale neural recordings. Nature neuroscience, 17(11):1500–1509, 2014.

Junlan Dong and Jinghui Zhong. Recent advances in symbolic regression. ACM Comput. Surv., 57 (11), June 2025. ISSN 0360-0300. doi: 10.1145/3735634. URL [https://doi.org/10.1145/3735634](https://doi.org/10.1145/3735634).

Joel Dyer, Nicholas Bishop, Yorgos Felekis, Fabio Massimo Zennaro, Anisoara Calinescu, Theodoros Damoulas, and Michael Wooldridge. Interventionally consistent surrogates for complex simulation models. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 21814–21841. Curran Associates, Inc., 2024. doi: 10.52202/079017-0686. URL [https://proceedings.neurips.cc/paper\_files/paper/2024/file/26b8e3dc3a21fcd660d80c63b767f324-Paper-Conference.pdf.](https://proceedings.neurips.cc/paper_files/paper/2024/file/26b8e3dc3a21fcd660d80c63b767f324-Paper-Conference.pdf)

Bradley Efron and Charles Stein. The jackknife estimate of variance. The Annals of Statistics, pages 586–596, 1981.

Yanai Elazar, Shauli Ravfogel, Alon Jacovi, and Yoav Goldberg. Amnesic probing: Behavioral explanation with amnesic counterfactuals. Transactions of the Association for Computational Linguistics, 9:160–175, 2021. doi: 10.1162/tacl\_a\_00359. URL [https://aclanthology.org/2021.tacl-1.10/](https://aclanthology.org/2021.tacl-1.10/).

Michael E. Fisher. Renormalization group theory: Its basis and formulation in statistical physics. Rev. Mod. Phys., 70:653–681, Apr 1998. doi: 10.1103/RevModPhys.70.653. URL [https://link.aps.org/doi/10.1103/RevModPhys.70.653.](https://link.aps.org/doi/10.1103/RevModPhys.70.653)

Atticus Geiger, Hanson Lu, Thomas Icard, and Christopher Potts. Causal Abstractions of Neural Networks, October 2021. URL [http://arxiv.org/abs/2106.02997.](http://arxiv.org/abs/2106.02997) arXiv:2106.02997 [cs].

Atticus Geiger, Zhengxuan Wu, Hanson Lu, Josh Rozner, Elisa Kreiss, Thomas Icard, Noah Goodman, and Christopher Potts. Inducing causal structure for interpretable neural networks. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato, editors, Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings of Machine Learning Research, pages 7324–7338. PMLR, 17–23 Jul 2022. URL [https://proceedings.mlr.press/v162/geiger22a.html.](https://proceedings.mlr.press/v162/geiger22a.html)

Atticus Geiger, Duligur Ibeling, Amir Zur, Maheep Chaudhary, Sonakshi Chauhan, Jing Huang, Aryaman Arora, Zhengxuan Wu, Noah Goodman, Christopher Potts, and Thomas Icard. Causal abstraction: A theoretical foundation for mechanistic interpretability. Journal of Machine Learning Research, 26(83):1–64, 2025. URL [http://jmlr.org/papers/v26/23-0058.html.](http://jmlr.org/papers/v26/23-0058.html)

H Georgi. Effective Field Theory. Annual Review of Nuclear and Particle Science, 43(1):209–252, December 1993. ISSN 0163-8998, 1545-4134. doi: 10.1146/annurev.ns.43.120193.001233. URL [https://www.annualreviews.org/doi/10.1146/annurev.ns.43.120193.001233.](https://www.annualreviews.org/doi/10.1146/annurev.ns.43.120193.001233)

Mor Geva, Jasmijn Bastings, Katja Filippova, and Amir Globerson. Dissecting recall of factual associations in auto-regressive language models. In Houda Bouamor, Juan Pino, and Kalika Bali, editors, Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 12216–12235, Singapore, December 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.emnlp-main.751. URL [https://aclanthology.org/2023.emnlp-main.751](https://aclanthology.org/2023.emnlp-main.751).

Amirata Ghorbani, Abubakar Abid, and James Zou. Interpretation of neural networks is fragile. Proceedings of the AAAI Conference on Artificial Intelligence, 33(01):3681–3688, Jul. 2019. doi: 10.1609/aaai.v33i01.33013681. URL [https://ojs.aaai.org/index.php/AAAI/article/view/4252](https://ojs.aaai.org/index.php/AAAI/article/view/4252).

M.L. Glasser. Second virial coefficient for a lennard-jones (2n-n) system in d dimensions and confined to a nanotube surface. Physics Letters A, 300(4):381–384, 2002. ISSN 0375-9601. doi: https://doi.org/10.1016/S0375-9601(02)00814-9. URL [https://www.sciencedirect.com/science/article/pii/S0375960102008149.](https://www.sciencedirect.com/science/article/pii/S0375960102008149)

Arthur Gretton, Olivier Bousquet, Alex Smola, and Bernhard Schölkopf. Measuring statistical dependence with hilbert-schmidt norms. In Sanjay Jain, Hans Ulrich Simon, and Etsuji Tomita, editors, Algorithmic Learning Theory, pages 63–77, Berlin, Heidelberg, 2005. Springer Berlin Heidelberg. ISBN 978-3-540-31696-1.

Arthur Gretton, Karsten M. Borgwardt, Malte J. Rasch, Bernhard Schölkopf, and Alexander Smola. A kernel two-sample test. Journal of Machine Learning Research, 13(25):723–773, 2012. URL [http://jmlr.org/papers/v13/gretton12a.html.](http://jmlr.org/papers/v13/gretton12a.html)

Fabio Gritti, Lorenzo Fontana, Eric Gustafson, Fabio Pagani, Andrea Continella, Christopher Kruegel, and Giovanni Vigna. Symbion: Interleaving symbolic with concrete execution. In 2020 IEEE Conference on Communications and Network Security (CNS), pages 1–10, 2020. doi: 10.1109/ CNS48642.2020.9162164.

Moritz Grosse-Wentrup, Akshey Kumar, Anja Meunier, and Manuel Zimmer. Neuro-cognitive multilevel causal modeling: A framework that bridges the explanatory gap between neuronal activity and cognition. PLOS Computational Biology, 20(12):1–32, 12 2024. doi: 10.1371/journal. pcbi.1012674. URL [https://doi.org/10.1371/journal.pcbi.1012674.](https://doi.org/10.1371/journal.pcbi.1012674)

Michael Hanna, Sandro Pezzelle, and Yonatan Belinkov. Have faith in faithfulness: Going beyond circuit overlap when finding model mechanisms. arXiv preprint arXiv:2403.17806, 2024.

James V Haxby, M Ida Gobbini, Maura L Furey, Alumit Ishai, Jennifer L Schouten, and Pietro Pietrini. Distributed and overlapping representations of faces and objects in ventral temporal cortex. Science, 293(5539):2425–2430, 2001.

Carl Gustav Hempel. Aspects of Scientific Explanation and Other Essays in the Philosophy of Science. The Free Press, New York, 1965.

Bernease Herman. The promise and peril of human evaluation for model interpretability. arXiv preprint arXiv:1711.07414, 2017.

John Hewitt and Percy Liang. Designing and interpreting probes with control tasks. In Kentaro Inui, Jing Jiang, Vincent Ng, and Xiaojun Wan, editors, Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 2733–2743, Hong Kong, China, November 2019. Association for Computational Linguistics. doi: 10.18653/v1/D19-1275. URL [https://aclanthology.org/D19-1275/.](https://aclanthology.org/D19-1275/)

Erik P. Hoel, Larissa Albantakis, and Giulio Tononi. Quantifying causal emergence shows that macro can beat micro. Proceedings of the National Academy of Sciences, 110(49):19790–19795, 2013. doi: 10.1073/pnas.1314922110. URL [https://www.pnas.org/doi/abs/10.1073/pnas.1314922110](https://www.pnas.org/doi/abs/10.1073/pnas.1314922110).

Ari Holtzman, Peter West, and Luke Zettlemoyer. Generative models as a complex systems science: How can we make sense of large language model behavior? Journal of Social Computing, 6(2): 75–94, 2025. doi: 10.23919/JSC.2025.0009. URL [https://www.sciopen.com/article/10.23919/JSC.2025.0009](https://www.sciopen.com/article/10.23919/JSC.2025.0009).

Jing Huang, Zhengxuan Wu, Christopher Potts, Mor Geva, and Atticus Geiger. RAVEL: Evaluating interpretability methods on disentangling language model representations. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar, editors, Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 8669–8687, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.470. URL [https://aclanthology.org/2024.acl-long.470/.](https://aclanthology.org/2024.acl-long.470/)

Guilherme Seidyo Imai Aldeia, Hengzhe Zhang, Geoffrey Bomarito, Miles Cranmer, Alcides Fonseca, Bogdan Burlacu, William G. La Cava, and Fabrício Olivetti de França. Call for action: towards the next generation of symbolic regression benchmark. In Proceedings of the Genetic and Evolutionary Computation Conference Companion, GECCO ’25 Companion, page 2529–2538, New York, NY, USA, 2025. Association for Computing Machinery. ISBN 9798400714641. doi: 10.1145/3712255. 3734309. URL [https://doi.org/10.1145/3712255.3734309.](https://doi.org/10.1145/3712255.3734309)

Alon Jacovi and Yoav Goldberg. Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness? In Dan Jurafsky, Joyce Chai, Natalie Schluter, and Joel Tetreault, editors, Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 4198–4205, Online, 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.acl-main.386. URL [https://aclanthology.org/2020.acl-main.386.](https://aclanthology.org/2020.acl-main.386)

Eric Jonas and Konrad Paul Kording. Could a neuroscientist understand a microprocessor? PLoS computational biology, 13(1):e1005268, 2017.

Adam Karvonen, Can Rager, Johnny Lin, Curt Tigges, Joseph Bloom, David Chanin, Yeu-Tong Lau, Eoin Farrell, Callum McDougall, Kola Ayonrinde, Matthew Wearden, Arthur Conmy, Samuel Marks, and Neel Nanda. Saebench: A comprehensive benchmark for sparse autoencoders in language model interpretability, 2025. URL [https://arxiv.org/abs/2503.09532.](https://arxiv.org/abs/2503.09532)

Ronald Katende. Causal operator discovery in partial differential equations via counterfactual physics-informed neural networks, 2025. URL [https://arxiv.org/abs/2506.20181.](https://arxiv.org/abs/2506.20181)

Armin Kekic, Bernhard Schölkopf, and Michel Besserve. Targeted reduction of causal models. ´ arXiv preprint arXiv:2311.18639, 2023.

Been Kim, Martin Wattenberg, Justin Gilmer, Carrie Cai, James Wexler, Fernanda Viegas, and Rory Sayres. Interpretability beyond feature attribution: Quantitative testing with concept activation vectors (tcav), 2018. URL [https://arxiv.org/abs/1711.11279.](https://arxiv.org/abs/1711.11279)

Pieter-Jan Kindermans, Sara Hooker, Julius Adebayo, Maximilian Alber, Kristof T. Schütt, Sven Dähne, Dumitru Erhan, and Been Kim. The (Un)reliability of Saliency Methods, pages 267–280. Springer International Publishing, Cham, 2019. ISBN 978-3-030-28954-6. doi: 10.1007/ 978-3-030-28954-6\_14. URL [https://doi.org/10.1007/978-3-030-28954-6\_14.](https://doi.org/10.1007/978-3-030-28954-6_14)

Philip Kitcher. Explanatory unification and the causal structure of the world. In Philip Kitcher and Wesley C. Salmon, editors, Scientific Explanation, pages 410–505. Univ of Minnesota Pr, 1989.

John R Koza. Genetic programming as a means for programming computers by natural selection. Statistics and computing, 4(2):87–112, 1994.

Philip A Kragel, Leonie Koban, Lisa Feldman Barrett, and Tor D Wager. Representation, pattern information, and brain signatures: from neurons to neuroimaging. Neuron, 99(2):257–273, 2018.

János Kramár, Tom Lieberum, Rohin Shah, and Neel Nanda. Atp\*: An efficient and scalable method for localizing llm behaviour to components, 2024. URL [https://arxiv.org/abs/2403.00745](https://arxiv.org/abs/2403.00745).

Nikolaus Kriegeskorte, Marieke Mur, and Peter A Bandettini. Representational similarity analysisconnecting the branches of systems neuroscience. Frontiers in systems neuroscience, 2:249, 2008.

Mikel Landajuela, Chak Shing Lee, Jiachen Yang, Ruben Glatt, Claudio P Santiago, Ignacio Aravena, Terrell Mundhenk, Garrett Mulcahy, and Brenden K Petersen. A unified framework for deep symbolic regression. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, Advances in Neural Information Processing Systems, volume 35, pages 33985–33998. Curran Associates, Inc., 2022. URL [https://proceedings.neurips.cc/paper\_files/paper/2022/file/dbca58f35bddc6e4003b2dd80e42f838-Paper-Conference.pdf.](https://proceedings.neurips.cc/paper_files/paper/2022/file/dbca58f35bddc6e4003b2dd80e42f838-Paper-Conference.pdf)

Karim Lasri, Tiago Pimentel, Alessandro Lenci, Thierry Poibeau, and Ryan Cotterell. Probing for the usage of grammatical number. In Smaranda Muresan, Preslav Nakov, and Aline Villavicencio, editors, Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 8818–8831, Dublin, Ireland, May 2022. Association for Computational Linguistics. doi: 10.18653/v1/2022.acl-long.603. URL [https://aclanthology.org/2022.acl-long.603/.](https://aclanthology.org/2022.acl-long.603/)

Hyeyoung Lee and Sujit Ghosh. Performance of information criteria for spatial models. Journal of statistical computation and simulation, 79:93–106, 01 2009. doi: 10.1080/00949650701611143.

David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Tom McGrath, and Vladimir Mikulik. Tracr: Compiled transformers as a laboratory for interpretability. Advances in Neural Information Processing Systems, 36:37876–37899, 2023.

Lennart Ljung. System Identification. John Wiley & Sons, Ltd, 1999. ISBN 9780471346081. doi: https://doi.org/10.1002/047134608X.W1046. URL [https://onlinelibrary.wiley.com/doi/abs/10.1002/047134608X.W1046.](https://onlinelibrary.wiley.com/doi/abs/10.1002/047134608X.W1046)

Tania Lombrozo. The structure and function of explanations. Trends in cognitive sciences, 10(10): 464–470, 2006.

Michel Loreau. From populations to ecosystems: Theoretical foundations for a new ecological synthesis (MPB-46). Princeton University Press, 2010.

Scott M Lundberg and Su-In Lee. A unified approach to interpreting model predictions. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, Advances in Neural Information Processing Systems, volume 30. Curran Associates, Inc., 2017. URL [https://proceedings.neurips.cc/paper\_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf.](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf)

C. L. Mallows. Some comments on cp. Technometrics, 15(4):661–675, 1973. ISSN 00401706. URL [http://www.jstor.org/stable/1267380.](http://www.jstor.org/stable/1267380)

N. M. Mangan, J. N. Kutz, S. L. Brunton, and J. L. Proctor. Model selection for dynamical systems via sparse regression and information criteria. Proceedings of the Royal Society A: Mathematical, Physical and Engineering Sciences, 473(2204):20170009, August 2017. ISSN 1471-2946. doi: 10.1098/rspa.2017.0009. URL [http://dx.doi.org/10.1098/rspa.2017.0009.](http://dx.doi.org/10.1098/rspa.2017.0009)

Thomas McGrath, Matthew Rahtz, Janos Kramar, Vladimir Mikulik, and Shane Legg. The hydra effect: Emergent self-repair in language model computations, 2023. URL [https://arxiv.org/abs/2307.15771](https://arxiv.org/abs/2307.15771).

Maxime Méloux, Giada Dirupo, François Portet, and Maxime Peyrard. The dead salmons of ai interpretability. arXiv preprint arXiv:2512.18792, 2025a.

Maxime Méloux, François Portet, and Maxime Peyrard. Mechanistic interpretability as statistical estimation: A variance analysis of eap-ig. arXiv preprint arXiv:2510.00845, 2025b.

Kevin Meng, David Bau, Alex Andonian, and Yonatan Belinkov. Locating and editing factual associations in GPT. Advances in Neural Information Processing Systems, 35, 2022.

David Meunier, Renaud Lambiotte, and Edward T Bullmore. Modular and hierarchically modular organization of brain networks. Frontiers in neuroscience, 4:200, 2010.

Giovanni Monea, Maxime Peyrard, Martin Josifoski, Vishrav Chaudhary, Jason Eisner, Emre Kıcıman, Hamid Palangi, Barun Patra, and Robert West. A glitch in the matrix? locating and detecting language model grounding with fakepedia, 2024. URL [https://arxiv.org/abs/2312.02073](https://arxiv.org/abs/2312.02073).

Max D Morris. Factorial sampling plans for preliminary computational experiments. Technometrics, 33(2):161–174, 1991.

Kenneth A Norman, Sean M Polyn, Greg J Detre, and James V Haxby. Beyond mind-reading: multi-voxel pattern analysis of fmri data. Trends in cognitive sciences, 10(9):424–430, 2006.

Chris Olah, Nick Cammarata, Ludwig Schubert, Gabriel Goh, Michael Petrov, and Shan Carter. Zoom in: An introduction to circuits. Distill, 2020. doi: 10.23915/distill.00024.001. https://distill.pub/2020/circuits/zoom-in.

Jun Otsuka and Hayato Saigo. On the equivalence of causal models: A category-theoretic approach. In Conference on Causal Learning and Reasoning, pages 634–646. PMLR, 2022.

Judea Pearl. Causality: Models, Reasoning and Inference. Cambridge University Press, USA, 2nd edition, 2009. ISBN 052189560X.

Donald B Percival and Andrew T Walden. Spectral analysis for physical applications. cambridge university press, 1993.

Brenden K Petersen, Mikel Landajuela, T Nathan Mundhenk, Claudio P Santiago, Soo K Kim, and Joanne T Kim. Deep symbolic regression: Recovering mathematical expressions from data via risk-seeking policy gradients. arXiv preprint arXiv:1912.04871, 2019.

Tiago Pimentel, Josef Valvoda, Rowan Hall Maudslay, Ran Zmigrod, Adina Williams, and Ryan Cotterell. Information-theoretic probing for linguistic structure. In Dan Jurafsky, Joyce Chai, Natalie Schluter, and Joel Tetreault, editors, Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 4609–4622, Online, July 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.acl-main.420. URL [https://aclanthology.org/2020.acl-main.420/](https://aclanthology.org/2020.acl-main.420/).

Angela Potochnik. Idealization and the Aims of Science. University of Chicago Press, Chicago, 2017.

Abhilasha Ravichander, Yonatan Belinkov, and Eduard Hovy. Probing the probing paradigm: Does probing accuracy entail task relevance? In Paola Merlo, Jorg Tiedemann, and Reut Tsarfaty, editors, Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume, pages 3363–3377, Online, April 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.eacl-main.295. URL [https://aclanthology.org/2021.eacl-main.295](https://aclanthology.org/2021.eacl-main.295).

Marco Tulio Ribeiro, Sameer Singh, and Carlos Guestrin. "why should i trust you?": Explaining the predictions of any classifier. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’16, page 1135–1144, New York, NY, USA, 2016. Association for Computing Machinery. ISBN 9781450342322. doi: 10.1145/2939672.2939778. URL [https://doi.org/10.1145/2939672.2939778.](https://doi.org/10.1145/2939672.2939778)

Eigil F Rischel and Sebastian Weichwald. Compositional abstraction error and a category of causal models. In Uncertainty in Artificial Intelligence, pages 1013–1023. PMLR, 2021.

Eigil Fjeldgren Rischel. The category theory of causal models. Master’s thesis, University of Copenhagen, 2020.

J. Rissanen. Modeling by shortest data description. Automatica, 14(5):465–471, 1978. ISSN 0005-1098. doi: https://doi.org/10.1016/0005-1098(78)90005-5. URL [https://www.sciencedirect.com/science/article/pii/0005109878900055.](https://www.sciencedirect.com/science/article/pii/0005109878900055)

Nathalie L Rochefort, Olga Garaschuk, Ruxandra-Iulia Milos, Madoka Narushima, Nima Marandi, Bruno Pichler, Yury Kovalchuk, and Arthur Konnerth. Sparsification of neuronal activity in the visual cortex at eye-opening. Proceedings of the National Academy of Sciences, 106(35): 15049–15054, 2009.

Fernando E. Rosas, Bernhard C. Geiger, Andrea I Luppi, Anil K. Seth, Daniel Polani, Michael Gastpar, and Pedro A. M. Mediano. Software in the natural world: A computational approach to hierarchical emergence, 2024. URL [https://arxiv.org/abs/2402.09090.](https://arxiv.org/abs/2402.09090)

P. K. Rubenstein, S. Weichwald, S. Bongers, J. M. Mooij, D. Janzing, M. Grosse-Wentrup, and B. Schölkopf. Causal consistency of structural equation models. In Proceedings of the 33rd Conference on Uncertainty in Artificial Intelligence (UAI), page ID 11, August 2017. URL [http://auai.org/uai2017/proceedings/papers/11.pdf.](http://auai.org/uai2017/proceedings/papers/11.pdf) \*equal contribution.

Maria Ryskina, Greta Tuckute, Alexander Fung, Ashley Malkin, and Evelina Fedorenko. Language models align with brain regions that represent concepts across modalities. In Second Conference on Language Modeling, 2025. URL [https://openreview.net/forum?id=2JohTFaGbW.](https://openreview.net/forum?id=2JohTFaGbW)

Hiroaki Sakoe and Seibi Chiba. Dynamic programming algorithm optimization for spoken word recognition. IEEE transactions on acoustics, speech, and signal processing, 26(1):43–49, 1978.

Wesley C. Salmon. Scientific Explanation and the Causal Structure of the World. Princeton University Press, 1984. ISBN 9780691072937. URL [http://www.jstor.org/stable/j.ctv173f2gh.](http://www.jstor.org/stable/j.ctv173f2gh)

Andrea Saltelli, Stefano Tarantola, and KP-S Chan. A quantitative model-independent method for global sensitivity analysis of model output. Technometrics, 41(1):39–56, 1999.

Lucas Sánchez, Claudine Chaouiya, and Denis Thieffry. Segmenting the fly embryo: logical analysis of the role of the segment polarity cross-regulatory module. The International Journal of Developmental Biology, 52(8):1059–1075, 2008. ISSN 0214-6282. doi: 10.1387/ijdb.072439ls. URL [https://ijdb.ehu.eus/article/072439ls.](https://ijdb.ehu.eus/article/072439ls)

Michael Schmidt and Hod Lipson. Distilling free-form natural laws from experimental data. science, 324(5923):81–85, 2009.

Martin Schrimpf, Idan Asher Blank, Greta Tuckute, Carina Kauf, Eghbal A Hosseini, Nancy Kanwisher, Joshua B Tenenbaum, and Evelina Fedorenko. The neural architecture of language: Integrative modeling converges on predictive processing. Proceedings of the National Academy of Sciences, 118(45):e2105646118, 2021.

Gideon Schwarz. Estimating the dimension of a model. The annals of statistics, pages 461–464, 1978.

Cosma Rohilla Shalizi and James P. Crutchfield. Computational Mechanics: Pattern and Prediction, Structure and Simplicity. Journal of Statistical Physics, 104(3):817–879, August 2001. ISSN 1572-9613. doi: 10.1023/A:1010388907793. URL [https://doi.org/10.1023/A:1010388907793](https://doi.org/10.1023/A:1010388907793).

Francisco N. F. Q. Simoes, Mehdi Dastani, and Thijs van Ommen. The causal information bottleneck and optimal causal variable abstractions, 2025. URL [https://arxiv.org/abs/2410.00535.](https://arxiv.org/abs/2410.00535)

I.M Sobol’. Global sensitivity indices for nonlinear mathematical models and their monte carlo estimates. Mathematics and Computers in Simulation, 55(1):271–280, 2001. ISSN 0378-4754. doi: https://doi.org/10.1016/S0378-4754(00)00270-6. URL [https://www.sciencedirect.com/science/article/pii/S0378475400002706](https://www.sciencedirect.com/science/article/pii/S0378475400002706). The Second IMACS Seminar on Monte Carlo Methods.

Denis Sutter, Julian Minder, Thomas Hofmann, and Tiago Pimentel. The non-linear representation dilemma: Is causal abstraction enough for mechanistic interpretability?, 2025. URL [https://arxiv.org/abs/2507.08802](https://arxiv.org/abs/2507.08802).

Aaquib Syed, Can Rager, and Arthur Conmy. Attribution patching outperforms automated circuit discovery, 2023. URL [https://arxiv.org/abs/2310.10348.](https://arxiv.org/abs/2310.10348)

Wassim Tenachi, Rodrigo Ibata, and Foivos I. Diakogiannis. Deep symbolic regression for physics guided by units constraints: Toward the automated discovery of physical laws. The Astrophysical Journal, 959(2):99, December 2023. ISSN 1538-4357. doi: 10.3847/1538-4357/ad014c. URL [http://dx.doi.org/10.3847/1538-4357/ad014c.](http://dx.doi.org/10.3847/1538-4357/ad014c)

Damien Teney, Maxime Peyrard, and Ehsan Abbasnejad. Predicting is not understanding: Recognizing and addressing underspecification in machine learning. In Computer Vision – ECCV 2022: 17th European Conference, Tel Aviv, Israel, October 23–27, 2022, Proceedings, Part XXIII, page 458–476, Berlin, Heidelberg, 2022. Springer-Verlag. ISBN 978-3-031-20049-6. doi: 10.1007/ 978-3-031-20050-2\_27. URL [https://doi.org/10.1007/978-3-031-20050-2\_27.](https://doi.org/10.1007/978-3-031-20050-2_27)

Naftali Tishby, Fernando C. Pereira, and William Bialek. The information bottleneck method, 2000. URL [https://arxiv.org/abs/physics/0004057.](https://arxiv.org/abs/physics/0004057)

Silviu-Marian Udrescu and Max Tegmark. Ai feynman: a physics-inspired method for symbolic regression, 2020. URL [https://arxiv.org/abs/1905.11481.](https://arxiv.org/abs/1905.11481)

Guillermo Vallejo, Ellián Tuero-Herrero, José Carlos Núñez, and Pedro Rosário. Performance evaluation of recent information criteria for selecting multilevel models in behavioral and social sciences. International Journal of Clinical and Health Psychology, 14(1):48–57, 2014. ISSN 1697-2600. doi: https://doi.org/10.1016/S1697-2600(14)70036-5. URL [https://www.sciencedirect.com/science/article/pii/S1697260014700365.](https://www.sciencedirect.com/science/article/pii/S1697260014700365)

Konstantina Valogianni and Balaji Padmanabhan. Causal abms: Learning plausible causal models using agent-based modeling. In Thuc Duy Le, Lin Liu, Emre Kıcıman, Sofia Triantafyllou, and Huan Liu, editors, Proceedings of The KDD’22 Workshop on Causal Discovery, volume 185 of Proceedings of Machine Learning Research, pages 3–29. PMLR, 15 Aug 2022. URL [https://proceedings.mlr.press/v185/valogianni22a.html.](https://proceedings.mlr.press/v185/valogianni22a.html)

Jesse Vig, Sebastian Gehrmann, Yonatan Belinkov, Sharon Qian, Daniel Nevo, Yaron Singer, and Stuart Shieber. Investigating gender bias in language models using causal mediation analysis. In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin, editors, Advances in Neural Information Processing Systems, volume 33, pages 12388–12401. Curran Associates, Inc., 2020. URL [https://proceedings.neurips.cc/paper\_files/paper/2020/file/92650b2e92217715fe312e6fa7b90d82-Paper.pdf.](https://proceedings.neurips.cc/paper_files/paper/2020/file/92650b2e92217715fe312e6fa7b90d82-Paper.pdf)

Sandra Wachter, Brent D. Mittelstadt, and Chris Russell. Counterfactual explanations without opening the black box: Automated decisions and the GDPR. CoRR, abs/1711.00399, 2017. URL [http://arxiv.org/abs/1711.00399.](http://arxiv.org/abs/1711.00399)

Tor D Wager, Lauren Y Atlas, Martin A Lindquist, Mathieu Roy, Choong-Wan Woo, and Ethan Kross. An fmri-based neurologic signature of physical pain. New England Journal of Medicine, 368(15):1388–1397, 2013.

Warren Weaver. Science and complexity. In Facets of systems science, pages 449–456. Springer, 1991.

Jim Woodcock, Peter Gorm Larsen, Juan Bicarregui, and John Fitzgerald. Formal methods: Practice and experience. ACM Comput. Surv., 41(4), October 2009. ISSN 0360-0300. doi: 10.1145/ 1592434.1592436. URL [https://doi.org/10.1145/1592434.1592436.](https://doi.org/10.1145/1592434.1592436)

James Woodward. Making Things Happen: A Theory of Causal Explanation. Oxford University Press, 01 2004. ISBN 9780195155273. doi: 10.1093/0195155270.001.0001. URL [https://doi.org/10.1093/0195155270.001.0001.](https://doi.org/10.1093/0195155270.001.0001)

Chih-Kuan Yeh, Cheng-Yu Hsieh, Arun Sai Suggala, David I. Inouye, and Pradeep Ravikumar. On the (in)fidelity and sensitivity for explanations, 2019. URL [https://arxiv.org/abs/1901.09392](https://arxiv.org/abs/1901.09392).

Rafael Yuste. Circuit neuroscience: the road ahead. Frontiers in neuroscience, 2:1038, 2008.

H. Zenil, N. A. Kiani, F. S Abrahão, and J. N. Tegnér. Algorithmic Information Dynamics. Scholarpedia, 15(7):53143, 2020. doi: 10.4249/scholarpedia.53143. revision #203921.

Hector Zenil, Narsis A. Kiani, Francesco Marabita, Yue Deng, Szabolcs Elias, Angelika Schmidt, Gordon Ball, and Jesper Tegnér. An algorithmic information calculus for causal discovery and reprogramming systems. iScience, 19:1160–1172, 2019. ISSN 2589-0042. doi: https://doi.org/10.1016/j.isci.2019.07.043. URL [https://www.sciencedirect.com/science/article/pii/S2589004219302706](https://www.sciencedirect.com/science/article/pii/S2589004219302706).

Hector Zenil, Narsis A. Kiani, and Jesper Tegnér. References, page 310–321. Cambridge University Press, 2023.

Fabio Massimo Zennaro. Abstraction between structural causal models: A review of definitions and properties. arXiv preprint arXiv:2207.08603, 2022.

Fabio Massimo Zennaro, Máté Drávucz, Geanina Apachitei, W Dhammika Widanage, and Theodoros Damoulas. Jointly learning consistent causal abstractions over multiple interventional distributions. In Conference on Causal Learning and Reasoning, pages 88–121. PMLR, 2023a.

Fabio Massimo Zennaro, Paolo Turrini, and Theodoros Damoulas. Quantifying Consistency and Information Loss for Causal Abstraction Learning. In Electronic proceedings of IJCAI 2023, volume 5, pages 5750–5757, August 2023b. doi: 10.24963/ijcai.2023/638. URL [https://www.ijcai.org/proceedings/2023/638.](https://www.ijcai.org/proceedings/2023/638) ISSN: 1045-0823.

Hanwei Zhang, Felipe Torres Figueroa, and Holger Hermanns. Saliency Maps Give a False Sense of Explanability to Image Classifiers: An empirical evaluation across methods and metrics. In Vu Nguyen and Hsuan-Tien Lin, editors, Proceedings of the 16th Asian Conference on Machine Learning, volume 260 of Proceedings of Machine Learning Research, pages 479–494. PMLR, 05–08 Dec 2025. URL [https://proceedings.mlr.press/v260/zhang25a.html.](https://proceedings.mlr.press/v260/zhang25a.html)

Yuchen Zhu, Sergio Hernan Garrido Mejia, Bernhard Schölkopf, and Michel Besserve. Unsupervised causal abstraction. In NeurIPS 2024 Causal Representation Learning Workshop, 2024.

## A Additional results

This section contains multiple additional figures for results described in the main body of the work, as well as a new experiment on convergence rates.

## A.1 Validity on Correct Abstractions

Figure 6 shows the scores produced by each baseline metric when applied to the correct abstractions in our benchmark.

![](images/page_19_image_4.jpg)

Figure 6: Error scores obtained by baseline metrics when applied to valid abstractions across benchmark systems. Scores are normalized to the [0, 1] range, where 0 denotes no error and 1 maximal error. Gray cells denote computation failure or NaN results for the metric.

Note that most benchmark systems use an identity-style coarse-graining in which every microvariable is either mapped or declared internal, leaving the unmapped set $\Phi = \emptyset$ . For these systems, the faithfulness test has no Φ-variable to perturb and is therefore vacuous, so the faithful $\left(  CAE _{\uparrow},  CAE _{\downarrow} \right)$ and non-faithful $\left(  CAE _{\uparrow  NF },  CAE _{\downarrow  NF } \right)$ variants coincide up to sampling noise; their separate entries should not be read as independent evidence. Only the logic circuit and the GRN have a non-empty Φ and thus a substantive faithfulness test.

## A.2 Discrimination Power on Invalid Abstractions

We report in Figure 7 the results of the discrimination measurement in 5, applied to all systems (including controlled experiments) and metrics.

## A.3 Power Curves

Figure 8 contains the full results of the power experiments in 5, computed across all invalid abstractions for all systems.

Figure 9 shows how the score estimates produced by each causal metric stabilize for different numbers of sampled interventions.

Estimates stabilize quickly across most systems: 30 sampled interventions are generally sufficient to obtain a stable score, with the gas simulation generally requiring more samples due to the higher variance of the molecular dynamics estimator. No metric stands out as substantially slower to converge than the others. However, differences between sampling directions emerge. For the GRN with a reversed causal rule, top-down metrics $\mathrm { ( C A E _ { \downarrow } }$ and $\mathrm { C A E } _ { \downarrow \mathrm { N F } } )$ , which intervene directly on the abstract states that expose the mis-specification, score higher than their bottom-up counterparts, which only draw micro-states reachable from the input distribution. For the GRN noise condition, bottom-up metrics score higher than top-down ones on valid abstractions: sampling generates interventions near the boundaries of the value-map subspaces, and noisy outputs of $\bar { \mathcal { M } }$ are more likely to be misclassified after abstraction. Top-down sampling stays in the interior of each subspace, reducing the noise. The separation is notably strong in Experiment 1 (hidden confounder): CAE<sub>NF</sub> variants score near zero, while faithfulness-augmented variants detect the invalid abstraction (score near one). This demonstrates that faithfulness testing is critical, independently of the sampling direction.

![](images/page_20_image_0.jpg)

Figure 7: Discriminatory power of baseline metrics when applied to invalid abstractions compared to valid ones. For each cell, we report three values (from top to bottom): Cohen’s d, computed on the scores obtained by the metric on the invalid vs. valid abstractions; the score obtained on the invalid condition; the significance level, computed on a Mann–Whitney U test applied between the valid and invalid condition scores. Gray cells denote computation failure or NaN results for the metric. Stars represent p-values: p<0.05 (\*), p<0.01 (\*\*) and p<0.001 (\*\*\*).

## A.4 Tracr power curves

We provide here extended results for the Tracr sort-rank scaling experiment.

Figure 10 displays the full detection power curves across different sequence lengths. Figure 11 provides the minimal sample counts required to achieve a 95% detection threshold.

## B Extended Background: Metrics of Explanation Validity

We survey the principal classes of metrics used to evaluate whether a computational explanation E is a valid account of a target system M. Throughout, $u \sim P _ { \mathcal { U } }$ denotes an exogenous input drawn from the natural input distribution, and validity is assessed relative to the observable or internal behavior of M. We organize criteria by the type of evidence they require: observational, functional, information-theoretic, or causal.

## B.1 Observational Validity

The most elementary criterion for explanation validity is observational equivalence: E is valid insofar as it reproduces the measurable outputs of M under the natural input distribution.

![](images/page_21_chart_0.jpg)

Figure 8: How quickly do metrics detect bad abstractions over good ones? For different numbers of sampled interventions n, we compute each metric 100 times on selected valid and invalid abstractions. We apply a Mann–Whitney U test to the two sets of scores (valid and invalid) and report the fraction of runs for which the results differ significantly $( \mathfrak { p } _ { 2 } < 0 . 0 5 )$

![](images/page_22_chart_0.jpg)

Figure 9: Convergence rate: For different numbers of sampled interventions n, we compute each metric 100 times on selected invalid abstractions.

![](images/page_23_chart_0.jpg)

Figure 10: Detection power vs. the number of sampled interventions n across different sequence lengths for the Tracr sort-rank programs. The curves show the empirical probability of successfully detecting the invalid condition (where rank<sub>0</sub> = ℓ − 1 when token<sub>0</sub> is the minimum).

![](images/page_23_chart_2.jpg)

Figure 11: Minimum number of sampled interventions required to achieve 95% detection power on the Tracr sort-rank experiment, evaluated across different metrics (rows) and sequence lengths (columns). Numbers between brackets represent Wilson confidence intervals.

**Pointwise reconstruction accuracy.** In deterministic or regression settings, observational validity is operationalized as low expected point-to-point discrepancy between the outputs of $\mathcal { E }$ and $\mathcal { M }$ Standard metrics include the mean squared error $\mathrm { M S E } \stackrel { \mathbf { r } } { = } \mathbb { E } _ { u } ^ { \mathbf { \hat { } } } [ \| \mathcal { M } ( u ) - \mathcal { E } ( u ) \| ^ { 2 } ]$ , the root mean squared error RMSE, the $\ell _ { 2 }$ distance $L _ { 2 }$ , and the normalized variant NMSE, which removes the dependence on output scale. The coefficient of determination $R ^ { 2 }$ provides an interpretable measure of the fraction of variance explained. These criteria underlie classical system identification [Ljung, 1999] and general-purpose symbolic regression [Koza, 1994, Schmidt and Lipson, 2009, Petersen et al., 2019, Landajuela et al., 2022], where model selection is performed by minimizing reconstruction error on held-out data.

**Complexity-regularized accuracy.** Accuracy-only criteria permit arbitrarily complex explanations that overfit the observed data. Standard practice augments the reconstruction objective with a complexity penalty $\Omega ( \mathcal { E } )$ , yielding criteria such as AIC [Akaike, 1974], BIC [Schwarz, 1978], and minimum description length [Mangan et al., 2017, Dong and Zhong, 2025]. ${ \it M a l l o w s } ^ { \prime } \; C _ { p }$ statistic [Mallows, 1973, Vallejo et al., 2014, Beula et al., 2024, Lee and Ghosh, 2009] provides a related bias–variance decomposition, penalizing the number of free parameters: $C _ { p } = \mathrm { \hat { R } S S } / \hat { \sigma } ^ { 2 } -$ $n + 2 p ,$ , where RSS is the residual sum of squares, $p$ the number of parameters, and $\hat { \sigma } ^ { 2 }$ an estimate of noise variance. In our setting, $C _ { p }$ is applied to a linear proxy fitted between the predictions of $\mathcal { E }$ and the outputs of $\mathcal { M }$ so that it simultaneously penalizes residual mismatch and model complexity in a cross-model comparison: $\mathbf { p }$ is set to twice the number of variables in $\mathcal { E }$ (one slope and one intercept per variable), and $\Gamma _ { \sigma ^ { 2 } }$ is estimated from the residuals of this proxy. Physics-inspired approaches embed domain-specific inductive biases, such as dimensional homogeneity, separability, known invariances, directly into the admissible hypothesis class, as in AI Feynman [Udrescu and Tegmark, 2020] and related frameworks [Tenachi et al., 2023, Imai Aldeia et al., 2025]. We also employ a SINDy-style evaluator [Brunton et al., 2016], which scores an explanation by how well its governing equations predict the empirical trajectory one epoch ahead. High residual indicates that the governing equations of $\mathcal { E }$ do not faithfully reproduce the system’s epoch-level dynamics.

**Distributional equivalence.** When $\mathcal { M }$ is stochastic or the output of interest is a distributional quantity, pointwise comparison is insufficient. Observational validity is then defined by proximity between the output marginals $P _ { \mathcal { E } ( u ) }$ and $P _ { \mathcal { M } ( u ) }$ . The KL divergence $\check { D } _ { \operatorname { K L } } ( P _ { \mathcal { M } } \| P _ { \mathcal { E } } )$ and the symmetric Jensen–Shannon divergence $\vec { D _ { \mathrm { J S } } }$ measure discrepancy in a model-based sense. The maximum mean discrepancy $\operatorname { M M D } ^ { 2 } ( \mathcal { M } , \mathcal { E } ) = \| \mu _ { P _ { \mathcal { M } } } - \mu _ { P _ { \mathcal { E } } } \| _ { \mathcal { H } } ^ { 2 }$ , where $\mu _ { P }$ is the kernel mean embedding of $P$ in a reproducing kernel Hilbert space H [Gretton et al., 2012], provides a nonparametric alternative. The Hilbert–Schmidt independence criterion (HSIC) [Gretton et al., 2005] evaluates statistical dependence between residuals $\widetilde { \mathcal { M } } ( u ) - \mathcal { E } ( u )$ and the input u; a low HSIC indicates that errors are independent of the input, reflecting global rather than locally compensating agreement. These criteria subsume the docking paradigm in agent-based modeling [Axtell et al., 1996, Collins et al., 2024], where models are accepted as equivalent when they reproduce the same aggregate distributional patterns.

**Temporal fidelity.** For dynamical systems only, observational validity must be assessed over entire trajectories rather than marginal snapshots. Trajectory MSE measures the average squared deviation between state sequences $\{ \tilde { x } _ { t } ^ { \mathcal { M } } \}$ and $\{ x _ { t } ^ { \mathcal { E } } \}$ over a common time horizon. Dynamic time warping (DTW) [Sakoe and Chiba, 1978] generalizes this to temporally misaligned trajectories by computing the minimum-cost elastic alignment: $\begin{array} { r } { \mathrm { D T W } ( \mathbf { x } ^ { \mathcal { M } } , \mathbf { x } ^ { \mathcal { E } } ) \stackrel { \cdot } { = } \operatorname* { m i n } _ { \pi } ^ { \bullet } \sum _ { ( i , j ) \in \pi } d ( x _ { i } ^ { \mathcal { \check { M } } } , x _ { j } ^ { \mathcal { E } } ) } \end{array}$ , where π ranges over admissible warping paths. Temporal autocorrelation matching assesses whether $\mathcal { E }$ reproduces the autocorrelation structure $\rho ^ { \mathcal { M } } ( \tau ) \dot { } = \mathbb { E } [ x _ { t } x _ { t + \tau } ]$ of M across lags τ ; failure indicates that $\mathcal { E }$ does not capture the system’s memory structure. Spectral analysis compares the power spectral densities obtained via the Fourier transform of the respective autocorrelation functions [Percival and Walden, 1993]; agreement in dominant frequencies, harmonic structure, and spectral entropy indicates that the explanation captures the characteristic temporal modes of $\mathcal { M } .$

**Limitation: equifinality.** All observational criteria share a fundamental limitation: they are insensitive to the causal mechanisms generating the data. Distinct explanations may induce indistinguishable output distributions, a phenomenon termed equifinality [Valogianni and Padmanabhan, 2022, Collins et al., 2024]. Observationally valid models can violate the causal structure of $\mathcal { M }$ while remaining empirically accurate, leading to explanations that are unstable under distribution shift [Ghorbani et al.,

2019, Kindermans et al., 2019, Zhang et al., 2025] and fragile to mechanistic perturbations [Méloux et al., 2025b,a, Katende, 2025].

## B.2 Functional Validity

Functional validity strengthens observational equivalence by requiring that $\mathcal { E }$ reproduce not only the outputs of M but also its input–output response profile: how outputs vary as inputs are systematically modified. These criteria are most naturally applied to static or quasi-static input–output systems, though several generalizations to dynamical settings exist.

**Variance decomposition and global sensitivity.** Variance decomposition decomposes the total output variance $\operatorname { V a r } [ { \mathcal { M } } ( u ) ]$ into contributions attributable to individual inputs and their interactions via the ANOVA expansion [Efron and Stein, 1981, Saltelli et al., 1999]. Sobol sensitivity indices [Sobol’, 2001] formalize this as $\mathring { S } _ { i } = \operatorname { V a r } [ \mathbb { E } [ \mathcal { M } ( u ) \mid u _ { i } ] ] / { \operatorname { V a r } [ \mathcal { M } ( u ) ] }$ (first-order) and analogously for higherorder terms (interactions between input coordinates). Under this validity criterion, $\bar { \mathcal { E } }$ is deemed valid if its Sobol indices $\hat { S } _ { i }$ agree with those of $\mathcal { M }$ up to an acceptable tolerance, ensuring global functional coherence in how uncertainty in each input propagates to the output. Related global sensitivity methods including FAST [Cukier et al., 1973, Saltelli et al., 1999] and Morris screening [Morris, 1991] provide computationally cheaper approximations to the same underlying sensitivity structure.

**Local attribution fidelity.** A complementary notion evaluates agreement between $\mathcal { E }$ and M in a neighborhood of a fixed input $u _ { 0 }$ . The infidelity metric Yeh et al. [2019] is defined as

$$
\operatorname { I N F D } ( \mathcal { E } , u _ { 0 } ) = \mathbb { E } _ { \delta u } \Big [ \big ( \delta u ^ { \top } \phi ( \mathcal { E } , u _ { 0 } ) - [ \mathcal { M } ( u _ { 0 } ) - \mathcal { M } ( u _ { 0 } - \delta u ) ] \big ) ^ { 2 } \Big ] \: ,
$$

where $\phi ( \mathcal { E } , u _ { 0 } )$ is the attribution vector of $\mathcal { E }$ at $u _ { 0 }$ and δu is drawn from a perturbation distribution. Low infidelity indicates that the explanation’s attributions accurately predict the actual output changes of M under local perturbations. We adapt infidelity to compare output sensitivities between $\mathcal { E }$ and $\mathcal { M }$ directly, without requiring attribution vectors. LIME Ribeiro et al. [2016] constructs a locally faithful surrogate by minimizing a locally weighted reconstruction error around $u _ { 0 } ,$ , and SHAP Lundberg and Lee [2017] defines attributions via Shapley values, which satisfy a consistent axiomatic decomposition of the output into per-feature contributions; both can be interpreted as proxies for local attribution fidelity.

**Structural deviation and causal sensitivity index.** While standard sensitivity indices quantify statistical influence under passive sampling, a complementary family of metrics evaluates the sensitivity of explanatory validity to the structural parameters of $\dot { \mathcal { E } }$ itself [Katende, 2025]. The structural deviation metric perturbs each parameter of E by a small amount and measures the resulting change in alignment score, identifying which parameters are most important for the explanation’s validity. The causal sensitivity index applies a harder test: each parameter is zeroed out in turn, and the drop in alignment score is recorded, providing a global decomposition of validity across the components of $\mathcal { E } .$ Together, these metrics support model diagnosis by distinguishing robust explanatory components from those whose perturbation or removal would invalidate the abstraction.

**Counterfactual and relational fidelity.** Counterfactual validity [Wachter et al., 2017] requires that $\mathcal { E }$ reproduce the minimal perturbations δu that change the class label or output regime of M: the decision boundaries of E must coincide with those of M in the relevant neighborhood. Relational fidelity [Collins et al., 2024] measures the Pearson correlation between $\Delta _ { \mathcal { E } } \tilde { ( u , u ^ { \prime } ) } = \mathcal { E } ( u ^ { \prime } ) - \mathcal { E } ( u )$ and $\widetilde { \Delta _ { \mathcal { M } } } ( u , u ^ { \prime } ) = \tau _ { \mathcal { Y } } ( \mathcal { M } ( u ^ { \prime } ) ) - \tau _ { \mathcal { Y } } ( \mathcal { M } ( u ) )$ over sampled pairs $( u , u ^ { \prime } )$ , computed independently per output dimension and averaged. A score of 0 (after normalization) indicates perfect agreement in relational structure.

**Limitation: structural underdetermination.** Functional criteria remain agnostic to internal mechanisms. Distinct models can exhibit identical global sensitivity profiles, local attributions, and counterfactual boundaries while relying on entirely different underlying structures. Functional validity therefore does not uniquely identify the causal organization of $\mathcal { M } ,$ and multiple mechanistically incompatible explanations may be simultaneously admissible.

## B.3 Information-Theoretic and Representational Validity

Another class of criteria requires that E reproduce not only the input–output behavior of M but also the structure of its internal representations: how information is encoded, compressed, and transmitted across the system.

**Representational alignment and probing accuracy.** A first approach tests whether the abstract variables posited by $\bar { \mathcal { E } }$ are linearly decodable from the internal states of M. In the case of neural networks, given a representation $\dot { h ( u ) } \in \mathbb { R } ^ { d }$ extracted from a nominated layer of $\mathcal { M } ,$ probing accuracy measures the performance of a linear classifier or regressor trained to predict an explanatory variable from $h ( u )$ [Alain and Bengio, 2018]. For real neural networks, neuroscience commonly refers to these practices as multivariate pattern analysis [Haxby et al., 2001, Norman et al., 2006] or brain signatures [Wager et al., 2013, Kragel et al., 2018]. High probing accuracy indicates that the feature is explicitly represented in $\mathcal { M } \mathrm { { s } }$ internal geometry [Ravichander et al., 2021, Belinkov, 2022]. For systems with continuous identity value maps, where all samples share a single abstract label, probing accuracy is trivially maximal and reflects the smoothness of the micro-model’s representation rather than the discriminality of abstract categories. Supervised concept-level probing is instantiated by Concept Activation Vectors [Kim et al., 2018]; unsupervised variants based on sparse autoencoders (SAEs) [Cunningham et al., 2023, Bricken et al., 2023] recover a dictionary of monosemantic features without requiring labeled concepts. Representational similarity analysis (RSA) [Kriegeskorte et al., 2008] generalizes this by comparing representational dissimilarity matrices between $\mathcal { E }$ and M [Schrimpf et al., 2021], without committing to a specific linear structure [Aw et al., 2024, Ryskina et al., 2025].

**Information bottleneck and causal information bottleneck Lagrangians.** The information bottleneck (IB) framework characterizes valid representations as those achieving an optimal trade-off between compression of the input and preservation of information relevant to the output [Tishby et al., 2000]. However, standard IB relies on observational mutual information, rendering it sensitive to spurious correlations in the input distribution. The causal information bottleneck (CIB) [Simoes et al., 2025] strengthens this by replacing observational relevance with causal relevance measured under interventions over inputs, so that $\breve { \mathcal { E } }$ is assessed by its capacity to preserve causally invariant predictive information. Operationally, the IB Lagrangian is evaluated using the observational mutual information $I ( \mathcal { E } ( u ) ; \mathcal { M } ( \bar { u } ) )$ , whereas the CIB Lagrangian replaces this with the interventional relevance $H ( \vec { Y } ) - \widehat { H } _ { c } ( \vec { Y } \mid \operatorname { d o } ( T ) )$ ; this distinction is relevant when the input distribution contains spurious correlations that increase the apparent observational relevance of $\hat { \mathcal { E } }$

**Complexity shift.** Algorithmic information dynamics (AID) [Zenil et al., 2019, 2020, 2023] evaluates explanations in terms of changes in algorithmic complexity induced by interventions. The complexity shift metric is defined as the discrepancy between the change in Kolmogorov complexity K of the output under perturbation of M versus the corresponding change in $\mathcal { E } ;$

$$
\Delta K _ { \mathcal { M } } ( u , \delta u ) = K ( \mathcal { M } ( u + \delta u ) ) - K ( \mathcal { M } ( u ) ) , \qquad \operatorname { C S } ( \mathcal { E } ) = \mathbb { E } \big [ \big | \Delta K _ { \mathcal { M } } - \Delta K _ { \mathcal { E } } \big | \big ] \: .
$$

Low complexity shift indicates that $\mathcal { E }$ produces mechanistically comparable transformations under perturbation. In practice, Kolmogorov complexity is approximated via compression algorithms or block decomposition methods [Zenil et al., 2019], introducing estimation variance.

**Limitation: mechanistic underdetermination.** Information-theoretic criteria capture what information is present and how it is organized across variables, but not how that information is causally transformed by the system’s dynamics. Distinct mechanisms can yield identical probing accuracies, identical IB optima, and identical complexity-shift profiles [Méloux et al., 2025a]. Moreover, most of these criteria, except in their explicitly causal variants, are grounded in observational regimes [Teney et al., 2022].

## B.4 Causal and Interventional Validity

The strictest class of criteria requires that $\mathcal { E }$ correctly reproduce the behavior of $\mathcal { M }$ under active interventions. Informally, let $\mathcal { I }$ be a class of interventions on $\mathcal { M } ,$ and let $\mathcal { M } ^ { ( i ) }$ and $\mathcal { E } ^ { ( i ) }$ denote the respective post-intervention systems for $i \in \mathcal { I }$ . Then $\mathcal { E }$ is interventionally valid relative to $\mathcal { I }$ if $P _ { \mathcal { M } ^ { ( i ) } } ( Y ) \: \approx \: P _ { \mathcal { E } ^ { ( i ) } } ( \hat { Y } ) , \: \forall \: i \in \mathcal { I } ,$ where $Y$ and $\hat { Y }$ are corresponding output variables under a fixed variable correspondence. Unlike observational criteria, this requirement is closed under the causal operator: agreement must hold across a family of intervention regimes.

**Behavioral causal consistency and macroscopic invariance.** A prerequisite for interventional validity is that the abstraction map τ must be well-defined with respect to the dynamics: distinct micro-states sharing the same abstract label must produce the same abstract output under intervention, regardless of the micro-realization. In the Neuro-Cognitive Multilevel Causal Modeling framework [Grosse-Wentrup et al., 2024], this is formalized as behavioral causal consistency (BCC): for every pair $x _ { 1 } , x _ { 2 } \in \tau ^ { - 1 } ( c ) , P ( B [ t ] | \operatorname { d o } ( X [ t ] = x _ { 1 } ) ) = P ( B [ t ] | \operatorname { d o } ( X [ t ] = x _ { 2 } ) )$ . The same requirement appears independently in statistical physics under the name macroscopic invariance: a coarse-graining is admissible only when all micro-configurations within a macro-state are observationally equivalent at the macro-level [Fisher, 1998]. BCC and macroscopic invariance differ in scope: macroscopic invariance tests each variable in isolation, intervening on a single variable while leaving others unspecified, whereas BCC tests each variable within a complete system state drawn from the joint distribution. Operationally, these are assessed by sampling pairs of micro-states with the same abstract label and verifying that their abstracted outputs of M agree under intervention.

**Dynamic causal consistency.** The dynamic causal consistency (DCC) criterion, introduced in the Neural Causal Model framework for dynamical systems [Grosse-Wentrup et al., 2024], requires that interventions on $\mathcal { E }$ correctly predict the next-step internal states of $\mathcal { M }$ . Formally, DCC is satisfied if $\mathcal { E } ^ { ( i ) } ( u _ { t } ) \approx h _ { \mathcal { M } } ( u _ { t + 1 } )$ for all interventions $i \in \mathcal { I }$ and time steps t, where $h _ { \mathcal { M } } ( \cdot )$ denotes the corresponding internal state of M. DCC thus enforces step-wise causal coherence between the explanation’s dynamics and those of the target system. It is a dynamical extension of behavioral causal consistency (BCC): where BCC requires that same-label micro-states produce identical behavioral outputs under intervention, DCC additionally requires that micro-states sharing the same abstract label at time t must also do so at t + 1 under the system dynamics. We evaluate this using exact label matching on the abstracted next state.

**Constructive and formal verification.** The strongest guarantees arise in settings where $\mathcal { E }$ can be analytically derived from or formally verified against M. In physics, renormalization group methods and effective field theory [Fisher, 1998, Georgi, 1993] construct coarse-grained explanations that provably preserve long-distance or low-energy observables. In computer science, formal verification [Woodcock et al., 2009] establishes that an implementation M satisfies a high-level specification E for all inputs, yielding universal behavioral equivalence guarantees. Symbion [Gritti et al., 2020] provides a useful source of inspiration through its use of agreement between symbolic and concrete execution as a consistency check. Adapting this idea to the explanation setting, we treat the explanatory model $\mathcal { E }$ as an abstract representation of the target model M and measure validity by the extent to which their behaviors agree. In our evaluation, we implement a discrete analog suited to finite abstract domains: we exhaustively enumerate all combinations of abstract input labels, execute both models, and measure the fraction of input combinations for which they disagree on any output. In causal agent-based modeling [Valogianni and Padmanabhan, 2022], explanations are constructed to satisfy domain-theoretic structural constraints.

**Mechanistic interpretability.** Developed primarily in AI, mechanistic interpretability (MI) aims to reverse-engineer networks into human-interpretable algorithms [Olah et al., 2020]. MI assumes that for a given behavior of interest, a sparse subset of the network executes the relevant algorithm. This subset, often referred to as a circuit, is a key research target of modern AI interpretability methods Vig et al. [2020], Meng et al. [2022], Monea et al. [2024], Kramár et al. [2024], Conmy et al. [2023], Geva et al. [2023], Syed et al. [2023]. It is loosely inspired by neuroscience, which also seeks to uncover neural circuits underlying observed behaviors Yuste [2008]. A circuit is valid if it reproduces the network output under interventions on the computation, whether they are part or not of the circuit [Hanna et al., 2024]. Interchange intervention accuracy (IIA) [Geiger et al., 2022] generalizes this perspective: it requires that pairwise interchange interventions on the network’s internal representations and the high-level model produce consistent outputs. Unlike IC [Zennaro et al., 2023b] and its variants, IIA evaluates interventional consistency without requiring a fully specified abstraction map over variables.

**Computational mechanics and** ϵ**-machines.** A more general perspective is provided by computational mechanics, in which valid explanations correspond to causally closed macro-level representations. The ϵ-machine framework [Crutchfield and Young, 1989, Shalizi and Crutchfield, 2001] defines the canonical valid explanation as the minimal sufficient statistic for predicting M: the set of causal states $\mathcal { S }$ such that future behavior is conditionally independent of the past given S. An explanation is valid under this criterion if its state space is isomorphic to the ϵ-machine of M, ensuring that no micro-level information would improve predictive accuracy. Related perspectives interpret valid explanations as programs implemented by the underlying system, whose macro-level dynamics are self-contained and interventionally sufficient [Rosas et al., 2024].

**Limitations** While causal and interventional criteria provide the strongest notion of validity, existing formulations face practical limitations in complex, stochastic settings. Constructive approaches require strong domain-specific assumptions. Mechanistic interpretability operates at the wrong level of abstraction, viewing low-level components as variables of the high-level explanation and, thus, suffers from causal overdetermination [McGrath et al., 2023, Méloux et al., 2025a]. Finally, computational mechanics and ϵ-machines are subsumed by the more general framework of causal abstraction.

## C Controlled Experiments

We describe below the six controlled experiments from Figure 2. These highlight subtle ways in which abstraction can fail: aside from the strongest causal abstraction metrics, baseline metrics generally fail to detect the errors in these claimed abstractions.

Each panel in this appendix shows the full structural model, including the exogenous noise variables $u _ { \bullet }$ . Every endogenous variable carries its own exogenous noise. The noise abstraction map $\tau _ { u }$ is the identity: each micro-noise $u _ { v }$ maps to the macro-noise of the corresponding variable. For Φ variables (unmapped by $\tau )$ , the noise has no macro counterpart, so $\tau _ { u }$ is undefined and the corresponding noise is held at zero under the valid abstraction. As in Figure 2, E is drawn on top (uppercase) and M on the bottom (lowercase), gray dashed arrows are τ , dashed gray circles are Φ variables, and red marks what changes in the invalid condition.

![](images/page_28_image_5.jpg)

Figure 12: Experiments 1 to 3.

**Experiment 1: Hidden confounder.** The macro-model posits that initial prey and predator populations determine the final populations (Lotka-Volterra dynamics). M introduces an unmapped resource variable r (a Φ variable) that multiplicatively scales the final prey population output by a factor of $1 + \gamma r$ , where $\gamma$ is the coupling strength and r is the resource level. This creates a hidden confounder that the macro-model cannot account for. The confounder enters through the exogenous noise $u _ { r }$ of the unmapped variable, which has no image under $\tau _ { u } .$ A valid metric should detect that the abstraction fails under perturbations to this resource variable. In the valid condition $\gamma = 0 ,$ , so the factor is 1 and the resource is inert.

**Experiment 2: XOR backup path.** The macro-model posits $X \to M \to Y$ , with two Φ variables $a , b$ (declared causally inert). In the valid M, the XOR path is structurally disconnected $( y = m = x )$ so perturbing a and b has no effect regardless of their values. In the invalid M, Y is computed as m $\lor \left( a \oplus b \right)$ , where $m$ is the micro-variable corresponding to $M ;$ a hidden XOR backup path to $Y$ fires only when the $\phi$ variables are independently perturbed through their noise $u _ { a } , u _ { b }$ . This experiment specifically tests faithfulness: structural metrics that do not probe $\phi$ variables cannot detect the violation.

**Experiment 3: Wrong intermediate variable.** M implements the chain $x \to m = 2x \to z =$ $m + 3$ . The valid E matches this exactly. The invalid E posits $m   =   3 x$ with a compensating downstream equation $( z = { \textstyle { \frac { 2 } { 3 } } } m + 3 )$ , so that $z = 2 x + 3$ in both cases. The intermediate m is wrong, but the output is identical under observation.

![](images/page_29_image_1.jpg)

Figure 13: Experiments 4 to 6.

**Experiment 4: Spurious mediator.** M is fork-structured: $x \rightarrow m$ and $x \rightarrow y$ independently, so y does not depend on m. The invalid $\mathcal { E }$ incorrectly posits the chain $x \rightarrow m \rightarrow y$ . Specifically, $m = 2 x + 1$ and $y = 3x + 2$ in $\mathcal { M } ;$ the invalid chain $\mathcal { E }$ posits $y = 1 . 5 m + 0 . 5$ , which reproduces $y = 3x + 2$ observationally but fails under interventions on m.

**Experiment 5: Unreachable states.** Both $\mathcal { E }$ and M share the chain $X \to M \to Y$ with $M \in$ $\{ \bar { 0 , 1 , 2 , 3 } \}$ . The dynamics of M only ever produce $M \in \{ 0 , 2 \}$ from any input $X \in \{ 0 , 1 \}$ . The valid E uses the threshold $M \geq 2 ;$ the invalid $\mathcal { E }$ uses $M \geq 1$ , so they disagree only at $M = 1$ , which is never reached from natural inputs. In micro-space, $\mathcal { M }$ uses a threshold of 1.5 to cleanly separate the $M \in \{ 0 , 1 \}$ subspaces from the {2, 3} subspaces.

**Experiment 6: Wrong causal direction.** M implements the chain $x \rightarrow m \rightarrow y$ (so y depends on m). The invalid $\mathcal { E }$ posits the fork $x \to m , x \to y$ (treating x as the common cause of both, ignoring $m \rightarrow y )$ . Specifically, $m = 2 x + 1$ and $y = 1.5m + 0.5 \;  in  \; \mathcal{M};$ the invalid fork $\mathcal { E }$ posits $y = 3x + 2$ reproducing $y = 3x + 2$ observationally but failing under interventions on m.

## D Compositionality of CAE

## D.1 Compositionality

Scientific knowledge is often organized in hierarchies: a coarse macro-model $\mathcal { M } ^ { C }$ abstracts a mesomodel $\mathcal { M } ^ { B }$ , which in turn abstracts a micro-model $\mathcal { M } ^ { A }$ . The following proposition shows that, under the compatibility assumption stated below (Assumption D.1), CAE degrades gracefully across abstraction chains: intermediate errors accumulate at most additively.

**Assumption D.1 (Compatible intervention distributions)** The intervention distributions $P _ { I } ^ { A } ,   P _ { I } ^ { B }$ $P _ { I } ^ { C }$ are compatible across levels:

• For CAE↓: the marginal of $\nu _ { B }$ induced by $\nu _ { C }   \sim   P _ { I } ^ { C } , \; \nu _ { B }   \sim   P _ { \nu _ { C } }$ equals $P _ { I } ^ { B } ,$ ; and the marginal of $\mu _ { A }$ induced by $\nu _ { B }   \sim   P _ { I } ^ { B } , \; \mu _ { A }   \sim   P _ { \nu _ { B } } ^ { A B }$ equals $P _ { I } ^ { A } ,$ ; and for every $\nu _ { C } ,$ , the conditional distribution of $\mu _ { A }$ induced by $\nu _ { B } \sim P _ { \nu _ { C } } ^ { B C } ,   \mu _ { A } \sim P _ { \nu _ { B } } ^ { A B }$ equals $P _ { \nu _ { C } } ^ { A C }$ , i.e. the chain of compatible micro-interventions composes correctly.

• For $CAE _{ 个 }.$ : the pushforward $( \tau _ { A B } ) _ { * } P _ { I } ^ { A } = P _ { I } ^ { B }$

A sufficient condition for the conditional compatibility is that each $P _ { I }$ is uniform over intervention subsets and values, and that $\tau _ { A B } ,$ <sup>τ</sup>BC are surjections with equal-measure fibers $( e . g .$ , uniform surjections in discrete settings, or measure-preserving maps in continuous ones).

**Proposition D.1 (Compositionality)** Let $\mathcal { M } ^ { A } ,   \mathcal { M } ^ { B } ,   \mathcal { M } ^ { C }$ be SCMs with abstraction maps $\tau _ { A B }$ and <sup>τ</sup>BC , and let $\tau _ { A C } = \tau _ { B C } \circ \tau _ { A B }$ . Under Assumption D.1 and $D = D _ { \mathrm { T V } }$ , both variants satisfy

$$
{ } _ { \mathtt { C A E } } \big ( \mathcal { M } ^ { A } , \mathcal { M } ^ { C } , \tau _ { A C } \big ) \; \leq \; { } _ { \mathtt { C A E } } \big ( \mathcal { M } ^ { A } , \mathcal { M } ^ { B } , \tau _ { A B } \big ) + { } _ { \mathtt { C A E } } \big ( \mathcal { M } ^ { B } , \mathcal { M } ^ { C } , \tau _ { B C } \big ) \: .\tag{3}
$$

When ${ \scriptstyle \mathrm { C A E } } ( { \mathcal { M } } ^ { A } , { \mathcal { M } } ^ { B } , \tau _ { A B } ) = 0$ the bound is tight and equality holds.

**Proof D.1** We prove each variant in turn; both rely on the triangle inequality for $D _ { \mathrm { T V } }$ and the data processing inequality (DPI) for deterministic maps.

$\mathrm { C A E } _ { \downarrow }$ . Fix a C-level intervention $\nu _ { C } ,$ , draw a compatible B-level intervention $\nu _ { B } \sim P _ { \nu _ { C } }$ , and draw a compatible A-level intervention $\mu _ { A } \sim P _ { \nu _ { B } }$ . Since $\tau _ { A C } = \tau _ { B C } \circ \tau _ { A B }$ , transitivity of compatibility gives $\mu _ { A } \in \tau _ { A C } ^ { - 1 } ( \nu _ { C } )$ . By the conditional compatibility condition in Assumption $D . I ,$ sampling via the chain $\nu _ { B } \sim P _ { \nu _ { C } } ^ { B C } , \: \mu _ { A } \sim P _ { \nu _ { B } } ^ { A B }$ yields the correct conditional distribution $P _ { \nu _ { C } } ^ { A C }$ , so the triple expectation below is precisely CAE $\overline { { \mathrm { s } } } _ { \downarrow } ^ { A C }$ . Define three distributions over $Y _ { C } .$ :

$$
\begin{aligned} { P } & { { } : = \mathcal { M } ^ { C } ( Y _ { C } \mid \operatorname { d o } _ { \nu _ { C } } ) \: , } \\ { Q } & { { } : = \tau _ { Y } ^ { B C } \big ( \mathcal { M } ^ { B } ( Y _ { B } \mid \operatorname { d o } _ { \nu _ { B } } ) \big ) \: , } \\ { R } & { { } : = \tau _ { Y } ^ { A C } \big ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) \big ) = \tau _ { Y } ^ { B C } \big ( \tau _ { Y } ^ { A B } \big ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) \big ) \big ) \: . } \\ \end{aligned}
$$

By the triangle inequality, $D _ { \operatorname { T V } } ( P , R ) \leq D _ { \operatorname { T V } } ( P , Q ) + D _ { \operatorname { T V } } ( Q , R )$ . Since $\tau _ { Y } ^ { B C }$ is deterministic, the DPI gives

$$
D _ { \operatorname { T V } } ( Q , R ) \; \leq \; D _ { \operatorname { T V } } \big ( \mathcal { M } ^ { B } ( Y _ { B } \mid \operatorname { d o } _ { \nu _ { B } } ) , \; \tau _ { Y } ^ { A B } \big ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) \big ) \big ) \: .
$$

Combining and taking expectations over $\nu _ { C } \sim P _ { I } ^ { C } , \nu _ { B } \sim P _ { \nu _ { C } } , \mu _ { A } \sim P _ { \nu _ { B } }$

$$
\begin{aligned} { \operatorname { C A E } _ { \downarrow } ^ { A C } \leq \underbrace { \mathbb { E } _ { \nu _ { C } } \mathbb { E } _ { \nu _ { B } \mid \nu _ { C } } \left[ D _ { \operatorname { T V } } ( P , \; Q ) \right] } _ { ( I ) } + \underbrace { \mathbb { E } _ { \nu _ { C } } \mathbb { E } _ { \nu _ { B } \mid \nu _ { C } } \mathbb { E } _ { \mu _ { A } \mid \nu _ { B } } \left[ D _ { \operatorname { T V } } \big ( \mathcal { M } ^ { B } ( Y _ { B } \mid \operatorname { d o } _ { \nu _ { B } } ) , \; \tau _ { Y } ^ { A B } \big ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) \big ) \big ) \right] } _ { ( I I ) } . } \\ \end{aligned}\tag{II}
$$

Term (I) equals $\mathrm { C A E } _ { \downarrow } ^ { B C }$ directly, since $\mu _ { A }$ does not appear. For term (II), Assumption D.1 guarantees that the marginal of νB under $( \nu _ { C }   \sim   P _ { I } ^ { C } ,   \nu _ { B }   \sim   P _ { \nu _ { C } } )$ is $P _ { I } ^ { B }$ , and the marginal of $\mu _ { A }$ under $( \nu _ { B } \sim P _ { I } ^ { B } , \thinspace \mu _ { A } \sim P _ { \nu _ { B } } )$ is $P _ { I } ^ { A } ,$ , so term (II) equals $\mathrm { C A E } _ { \downarrow } ^ { \vec { A B } } ,$ , yielding (3).

CAE↑. Draw $\mu _ { A } \sim P _ { I } ^ { A }$ and define $\nu _ { B } : = \tau _ { A B } ( \mu _ { A } ) , \nu _ { C } : = \tau _ { B C } ( \nu _ { B } ) = \tau _ { A C } ( \mu _ { A } )$ deterministically. Define:

$$
\begin{aligned} { P } & { { } : = \mathcal { M } ^ { C } ( Y _ { C } \mid \operatorname { d o } _ { \nu _ { C } } ) \thinspace , } \\ { Q } & { { } : = \tau _ { Y } ^ { B C } \big ( \mathcal { M } ^ { B } ( Y _ { B } \mid \operatorname { d o } _ { \nu _ { B } } ) \big ) \thinspace , } \\ { R } & { { } : = \tau _ { Y } ^ { A C } \big ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) \big ) \thinspace . } \\ \end{aligned}
$$

By the triangle inequality, $D _ { \operatorname { T V } } ( P , R ) \leq D _ { \operatorname { T V } } ( P , Q ) + D _ { \operatorname { T V } } ( Q , R )$ . The DPI applied to $\tau _ { Y } ^ { B C }$ gives

$$
D _ { \operatorname { T V } } ( Q , R ) \; \leq \; D _ { \operatorname { T V } } \bigl ( \mathcal { M } ^ { B } ( Y _ { B } \mid \operatorname { d o } _ { \nu _ { B } } ) , \; \tau _ { Y } ^ { A B } \bigl ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) \bigr ) \bigr ) \: .
$$

Taking expectations over $\mu _ { A } \sim P _ { I } ^ { A }$

$$
\begin{aligned} { { } _ { \operatorname { C A E } _ { \uparrow } ^ { { A C } } } \leq \underbrace { \mathbb { E } _ { \mu _ { A } } \big [ D _ { \operatorname { T V } } ( P , \: Q ) \big ] } _ { ( I ) } + \underbrace { \mathbb { E } _ { \mu _ { A } } \big [ D _ { \operatorname { T V } } \big ( \mathcal { M } ^ { B } ( Y _ { B } \mid \operatorname { d o } _ { \nu _ { B } } ) , \; \tau _ { Y } ^ { A B } \big ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) \big ) \big ) \big ] } _ { ( I I ) } . } \\ \end{aligned}
$$

Term (II) equals $CAE _{ 忄 }^{AB}$ directly. For term (I), Assumption D.1 gives $( \tau _ { A B } ) _ { * } P _ { I } ^ { A }   =   P _ { I } ^ { B }$ , so the marginal of $\nu _ { B } = \tau _ { A B } ( \mu _ { A } )$ is $P _ { I } ^ { B }$ , and term (I) equals $CAE _{ 忄 }^{BC}$ , yielding (3).

**Tightness.** We consider both variants. When $\mathrm { C A E } _ { T V } ^ { A B } = 0 ,$ , the AB consistency error vanishes almost surely in each case, so $\tau _ { Y } ^ { A B } ( \mathcal { M } ^ { A } ( Y _ { A } \mid \operatorname { d o } _ { \mu _ { A } } ) ) = \overleftrightarrow { \mathcal { M } ^ { B } } ( Y _ { B } \mid \operatorname { d o } _ { \nu _ { B } } )$ a.s., and therefore $Q = R   a . s$ It follows that $D _ { \operatorname { T V } } ( P , R ) { = } D _ { \operatorname { T V } } ( P , Q ) \; { a . s . } ,$ , and taking expectations gives $\mathtt { C A E } _ { T V } ^ { A C } = \mathtt { C A E } _ { T V } ^ { B C } ,$ , so equality holds in (3) for both variants.

**Remark D.1 (Extension to KL divergence)** The triangle inequality does not hold for KL divergence in general. For any three distributions $P ,   Q ,   R ;$

$$
D _ { \operatorname { K L } } ( P \| R ) = D _ { \operatorname { K L } } ( P \| Q ) + D _ { \operatorname { K L } } ( Q \| R ) + \Delta ( P , Q , R ) ,
$$

where $| \Delta ( P , Q , R ) | ~ \leq ~ 2 \mathop { { D } _ { \operatorname { T V } } } ( P , Q ) \thinspace \cdot \thinspace \lVert \operatorname { l o g } ( Q / R ) \rVert _ { \infty } .$ If the densities of Q and R satisfy ∥ log $\| d \widehat { Q } / \widehat { d R } ) \| _ { \infty } \; \stackrel { \sim } { \leq } \; \alpha \; \mathit { f o r }$ some $f _ { } { i n i t e } \alpha \; > \; 0 ( i . e .$ the log-density ratio is uniformly bounded), then $| \Delta ( P , Q , R ) |   \leq   2 \alpha   D _ { \mathrm { T V } } ( P , Q )$ , and Pinsker’s inequality $( D _ { \mathrm { T V } }   \leq   \sqrt { D _ { \mathrm { K L } } / 2 } ) \; g i v e s \; | \Delta |   =$ $O \bigg ( \sqrt { \mathrm { { \tt C A E } } _ { K L } ^ { B C } } \bigg )$ , so

$$
{ } _ { \operatorname { \mathtt { C A E } } _ { K L } } \bigl ( \mathcal { M } ^ { A } , \mathcal { M } ^ { C } \bigr ) \; \leq \; { } _ { \operatorname { \mathtt { C A E } } _ { K L } } \bigl ( \mathcal { M } ^ { A } , \mathcal { M } ^ { B } \bigr ) + { } _ { \operatorname { \mathtt { C A E } } _ { K L } } \bigl ( \mathcal { M } ^ { B } , \mathcal { M } ^ { C } \bigr ) + O \biggl ( \sqrt { { } _ { \operatorname { \mathtt { C A E } } _ { K L } } \bigl ( \mathcal { M } ^ { B } , \mathcal { M } ^ { C } \bigr ) } \biggr ) \: ,
$$

under the same compatibility assumption. The qualitative conclusion is unchanged: well-controlled intermediate abstractions yield a well-controlled composed abstraction.

## E Benchmark Systems

For each system, we describe the high-level model E, the low-level model M, the abstraction map τ , the invalid conditions used to test discrimination, and key implementation details. All metrics are evaluated on a fixed number N of samples and averaged over $n _ { \mathrm { r u n s } }$ . Their values, given below, were chosen to keep computational costs similar across systems.

## E.1 Logic Circuit

A 2-bit ripple-carry adder evaluated at the wire level (M) and the gate level (E). This is the simplest discrete-to-discrete abstraction in the benchmark.

• E: An SCM with integer-valued variables: two 2-bit operands $( \mathtt { A } , \mathtt { B } \in \{ 0 , \dots , 3 \} )$ , a 1-bit carry-in, a 1-bit internal carry, a 2-bit sum output, and a 1-bit carry-out. Each variable is a deterministic Boolean arithmetic function of its parents.

• M: A Boolean netlist simulator over individual wire states. Each wire carries a float value in $\{ 0 . 0 , 1 . 0 \}$ , and gates are simulated by iterating until stable. Interventions force specific wire values before propagation.

• **Abstraction map:** The coarse-graining map groups pairs of 1-bit wires or single wires into variables of E. The value map maps each integer label to the Cartesian product of unit-width subspaces: $( - 0 . 1 , 0 . 1 )$ for bit-0 and (0.9, 1.1) for bit-1. Internal gate wires are declared as internal variables and excluded from the Φ set. Because every wire is either explicitly coarse-grained or declared internal, the Φ set is empty.

## • Invalid conditions:

(i) Fail: E replaces XOR with OR in both the internal-carry and the sum logic.

(ii) Inverted internal: E inverts Internal\_Carries but compensates downstream, so the final output is correct, but the intermediate is wrong.

(iii) Noise: Gaussian noise $( \sigma = 0 . 4 )$ is added to wire voltages.

• **Implementation details:** Metrics are evaluated over $N = 1 0 0 0$ samples and averaged over 100 runs.

## E.2 Transistor Circuit

A CMOS half-adder (sum + carry) simulated at the SPICE transistor level (M) and the Boolean gate level (E). This tests a continuous-to-discrete abstraction in which thresholding continuous voltages yields Boolean gate values.

• E: A Boolean gate network with variables $\{ a , b , \mathtt { s u m } , \mathtt { c a r r y } \} \in \{ 0 , 1 \}$ , implementing XOR for sum and AND for carry.

• M: A PySpice SPICE simulation of the CMOS half-adder topology. The topology uses four NAND gates and one inverter to implement the half-adder, and produces continuous node voltages for all circuit nodes (inputs, outputs, internal NAND wires, transistor junctions, and power rail). Internal nodes are declared as internal variables and excluded from the Φ set.

• **Abstraction map:** The coarse-graining map associates $\{ a , b ,$ sum, carry} nodes to the corresponding variables of $\bar { \mathcal { E } }$ . The value map maps label 0 to voltages in $( - 0 . 5 , 0 . 5 \dot { ) }   \mathbf { \dot { V } }$ and label 1 to (4.5, 5.5) V. Voltages outside these ranges are unmapped.

## • Invalid conditions:

(i) Fail: E uses OR instead of XOR for sum.

(ii) Noise: Gaussian noise $( \sigma = 1 . 5 \; \mathrm { V } )$ is added to all circuit nodes (inputs, outputs, internal wires, and the power rail).

• **Implementation details:** Metrics are evaluated over $N = 2 5 0$ samples and averaged over 50 runs.

## E.3 Gas Simulation

An N-particle Lennard-Jones fluid (M) evaluated against the ideal gas law or Van der Waals equation of state (E). This is an extreme example of global aggregation: every variable of $\mathcal { E }$ aggregates over all N particles. A detailed case study of this system is provided in Appendix $\mathrm { G }$

$\mathcal { E } ;$ The ideal gas law $P V = N T$ (reduced units) or the Van der Waals equation $( P + a \rho ^ { 2 } ) ( 1 / \rho -$ $b ) = T$ , with causal variables $\{ P , V , T \}$ . Unless specified, the causal graph is reduced to the acyclic $( \acute { V } , T ) \rightarrow P$ forward macroscopic mapping (NVT ensemble).

• M: An N-body molecular dynamics simulation using the 12-6 Lennard-Jones potential $( N = 1 2 8$ particles), velocity-Verlet integration, Langevin thermostat, and Berendsen barostat. Long-range tail corrections are applied analytically to the pressure virial to account for truncation of the potential at cutoff $r _ { c } = 3 . 0 \sigma$ in reduced units. M outputs the measured P, T, V alongside particle positions and velocities. An energy minimization step (steepest descent, up to 500 iterations) is applied after lattice initialization to remove particle overlaps before dynamics begin.

• **Abstraction map:** The coarse-graining map is the identity on $\{ P , V , T \}$ (these are directly computed macroscopic observables returned by the simulator: T via kinetic energy, P via the virial theorem, $\mathbf { V } = \mathbf { B o x } \mathbf { L e n g t h } ^ { 3 } )$ . The value map is the identity. The underlying particle substrate (positions, velocities, box length) is the state $\mathcal { M }$ integrates; it is not part of the macro description and is excluded from $\tau _ { X } , \mathrm { s o } \; \Phi = \emptyset$ and the gas system carries no faithfulness test.

## • Invalid conditions:

(i) Wrong α: the ideal gas $\mathcal { E }$ uses an incorrect temperature exponent.

(ii) High density: particle density is raised outside the ideal gas regime.

(iii) Low temperature: temperature is reduced to a regime where the ideal gas law breaks down.

• **Implementation details:** Van der Waals parameters a, b are calibrated against LJ fluid isotherms at the Boyle temperature $( T ^ { * }   \approx   3 . 4 2 )$ [Glasser, 2002]. Metrics are evaluated over $N   =   1 0$ samples and averaged over 20 runs; a custom sampler initializes lattice configurations and hands equilibration to $\mathcal { M } .$

## E.4 Predator-Prey Dynamics

An agent-based model of predator-prey dynamics (M), with optional spatial, stochastic, and aging variants, evaluated against the Lotka-Volterra ODE system (E). The valid baseline used for calibration is the non-spatial configuration. The abstraction is a continuous identity mapping over total population counts: M outputs aggregate agent counts, which are the macro-variables.

$\mathcal { E } ;$ The Lotka-Volterra equations, with parameters $\{ \alpha , \beta , \delta , \gamma \}$ calibrated against the ideal (non-spatial, deterministic) ABM. The LV equations are integrated via the forward Euler method over 50 steps, matching the ABM’s timestep count.

• M: An agent-based model (ABM) of predator-prey dynamics in which individual prey and predators are tracked. Each timestep, births, predation events, and deaths are computed from per-capita probabilities. The simplest configuration (non-spatial, deterministic rates, no aging) approximates the LV equations and is used for calibration.

• **Abstraction map:** The coarse-graining map is the identity on {prey\_t, predator\_t, final\_populations}. The value map is the identity.

• **Invalid conditions:** (i) Wrong α: prey reproduction rate in E is 1.5 times higher than in M. (ii) Spatial: M uses spatial dynamics on a 20 × 20 grid, where agents move to and interact with neighboring cells.

(iii) Stochastic: M uses stochastic (binomial demographic) reproduction. The noise is meanunbiased (its expectation equals the deterministic per-capita rate) so this is a zero-mean-shift, variance-only contrastive that mean-based baselines under-detect.

(iv) Aging: agents have finite lifespans.

(v) Noise: Gaussian noise (σ = 5) on output populations.

(vi) Complex: all three M extensions simultaneously active.

• **Implementation details:** Metrics are evaluated over N = 50 samples and averaged over 100 runs. LV parameters are calibrated via grid search.

## E.5 Heat Equation (1D)

Brownian particle diffusion (M) is abstracted to a finite-difference heat equation (E). This tests a spatial aggregation abstraction.

• E: A finite-difference heat equation solver on a uniform grid of K bins, parameterized by the physical diffusion coefficient α (distinct from the solver’s internal dimensionless update coefficient α $\Dot { \Delta } t / \Delta x ^ { 2 } )$ . The finite-difference solver uses Neumann boundary conditions (zero flux at both walls), consistent with the reflective particle boundaries in M.

• M: A system of $N   =   1 0 0 0$ Brownian particles diffusing in a 1D box [0, L] with reflective boundaries over 200 time steps.

• **Abstraction map:** The value map bins particle positions into a normalized density histogram (one bin per cell in E), and grounding samples particle positions from that histogram as a probability density function.

## • Invalid conditions:

(i) Fail: the diffusion coefficient in E is set to a wrong value of zero

(ii) Noise: Gaussian noise $( \sigma = 0 . 1 5 )$ on the outputs of M.

• **Implementation details:** Metrics are evaluated over $N = 3 0$ samples and averaged over 50 runs. K = 50 bins. The diffusion coefficient $\alpha = 0 . 1$ is set to a known value matching the particle simulation’s diffusion constant. Initial conditions are sampled as random Gaussian profiles (mean $\sim \mathrm { U } ( 0 . 3 , 0 . 7 )$ , width $\sim \mathrm { U } ( 0 . 0 5 , 0 . 1 5 ) )$ ), grounded to particle positions and re-abstracted to obtain E-compatible inputs.

## E.6 Heat Equation (2D)

A phonon lattice model (M) is abstracted to a 2D heat PDE (E). This tests a spatial aggregation abstraction.

• E: A 2D heat PDE solver with Neumann boundaries and a calibrated diffusion coefficient α.

• M: $\mathrm { A }   1 6 \times 1 6$ phonon lattice model with harmonic springs, phonon scattering (rate $p _ { \mathrm { s c a t t e r } } = 0 . 2 )$ and $N _ { \mathrm { a v g } } = 1 0$ simulation averages per sample.

• **Abstraction map:** The value map abstracts the kinetic energy map via Gaussian smoothing $( \sigma = 0 . 0 5 \times \mathrm { G r i d S i z e } )$ and normalization; grounding uses a parameterized Gaussian source. The source parameters (source\_x, source\_y, source\_E) use identity grounding.

## • Invalid conditions:

(i) Fail: the diffusion coefficient in E is set to a wrong value of 10× the calibrated value (ii) Noise: Gaussian noise $( \sigma = 5 0 )$ on the output of M.

• **Implementation details:** Metrics are evaluated over $N = 5$ samples and averaged over 10 runs. The diffusion coefficient α is calibrated via scalar optimization. The explicit Euler PDE solver uses adaptive sub-stepping: when the stability criterion $\alpha \Delta t / \Delta x ^ { 2 } > 0 . 2$ is violated, the time step is subdivided accordingly.

## E.7 Ising Model

A hybrid molecular-dynamics/Monte-Carlo simulator in which atomic positions can evolve via Newtonian dynamics when the vibrational temperature is $> 0 .$ , and spins are updated via Metropolis sweeps with distance-dependent coupling $\widetilde { J _ { \mathrm { e f f } } } = J _ { 0 } \exp ( - \lambda | \boldsymbol { r } - \boldsymbol { r } _ { 0 } | )$ . The motivating question is whether the rigid-lattice abstraction remains valid once atoms vibrate (which would shift $J _ { \mathrm { e f f } } ) ;$ in this benchmark, we evaluate M at vibrational temperature 0, so atoms stay on their lattice sites and $J _ { \mathrm { e f f } } = J _ { 0 }$ , isolating the abstraction’s validity for the static lattice.

$\mathcal { E } \colon \mathbf { A }$ rigid $L \times L$ Ising model simulated via Metropolis-Hastings MCMC with coupling constant J. The causal variables are {Temperature, ExternalField, PredictedMagnetization}, all continuous.

• M: A hybrid molecular-dynamics/Monte-Carlo simulator in which atomic positions evolve via Newtonian dynamics when vibrational temperature $> 0$ , and spins are updated via Metropolis sweeps with distance-dependent coupling $J _ { \mathrm { e f f } } = J _ { 0 } \exp ( - \lambda | \boldsymbol { r } - \boldsymbol { r } _ { 0 } | )$

• **Abstraction map:** The coarse-graining map is the identity on all three continuous variables. The value map is the identity.

• **Invalid conditions:**

(i) Fail: the coupling constant in E is set to $J = 2$ (double the true value).

(ii) Noise: Gaussian noise $( \sigma = 0 . 0 5 )$ on the magnetization output of M.

• **Implementation details:** $L = 8$ and the vibrational temperature is fixed to 0 for all conditions (rigid lattice), so the invalid conditions are the coupling change $( J = 2 )$ and the output noise above rather than a vibrational-breakdown regime. Metrics are evaluated over $N = \bar { 3 0 }$ samples and averaged over 150 runs. Sampling is performed over [Temperature, ExternalField].

## E.8 Tracr Transformer

A transformer mechanistically compiled from a RASP sort-rank program (M) evaluated against the symbolic program itself (E). In this system, M is a neural network.

• E: A symbolic sort-rank program over sequences of length $\ell = 3 ;$ rank<sub>i</sub> $= | \{ j \neq i$ : tokenj < token<sub>i</sub>}|. Variables: token ${ \bf \Phi } _ { i } \in \{ 1 , \ldots , 5 \}$ and rank<sub>i</sub> $\in \{ 0 , \ldots , 4 \}$ (the value map and rank prior use five labels; only $\{ 0 , 1 , 2 \}$ are reachable for $\ell = 3 )$

$\mathcal { M } ;$ The Tracr-compiled JAX transformer, exposing two multi-dimensional micro-variables: tokens $\in \mathbb { R } ^ { \ell }$ (float encoding of token indices) and ranks $\in \mathbb { R } ^ { \ell }$ (float encoding of rank values).

• **Abstraction map:** The coarse-graining map slices token<sub>i</sub> → tokens[i] and ran $\Bbbk _ { i } \rightarrow$ ranks[i]. The value map uses $[ ( v - 1 ) - \widetilde { 0 . 5 } , \widetilde { ( v - 1 ) + 0 . 5 } ]$ for token label v (tokens are 0-indexed internally: label $v = 1 \rightarrow 0 . 0 , \overset { \frown } { v } = 5 \overset { \frown } { \rightarrow } 4 . 0 )$ and $[ \dot { r - 0 . 5 } , \dot { r } + 0 . 5 ]$ for rank label r. Tracr guarantees lossless round-trip encoding: grounding and abstraction are exact inverses for integer labels.

## • Invalid conditions:

(i) Fail: E uses > instead of < in the rank comparison (reversed ranks).

(ii) Noise: Gaussian noise $( \sigma = 0 . 3 )$ on the residual stream before read-out.

• **Implementation details:** Metrics are evaluated over $N = 1 0 0$ samples and 150 runs. The sequence length is $\ell = 3 ,$ the vocabulary $\{ 1 , \ldots , 5 \}$ . Inputs are formed as [BOS] + [vocab\_labels]; the BOS output position is discarded from the decoded result.

## E.9 Gene Regulatory Network (GRN)

The segment polarity gene regulatory network of Sánchez et al. [2008] (M) evaluated against a simple two-variable Boolean causal rule (E). M is a multi-valued network (not a continuous ODE model) to which we apply one synchronous update step.

• E: A two-variable Boolean SCM: wg\_ ${ \tt | s r c \in \{ 0 , 1 \} }$ (Wg signal active?) → fz\_tgt ∈ {0, 1} (target Fz on?). Rule: $\mathtt { f z \_ t g t } = \mathtt { w g \_ s r c } .$

• **Low-level model:** One synchronous update step of the 6-cell segment polarity network. Variables are multi-valued (e.g. $\dot { \mathbf { W g } } \in \{ 0 , 1 , 2 \} )$ ), and updates follow GINsim logical parameter semantics. Micro-variables exposed: wg\_c2 (Wg level in cell 2, input) and fz\_c1, fz\_c3, fz\_c4, fz\_c5 (Fz in various cells, outputs).

• **Abstraction map:** The coarse-graining map links [wg\_c2] → wg\_src and $\left[ \mathtt { f z \_ c l } , \mathtt { f z \_ c 3 } \right] \rightarrow$ fz\_tgt (true neighbors of cell 2). The value map (WgFzValueMap) thresholds: wg\_src = 1 iff wg\_ $\_ c 2 \geq 1 . 9$ (effectively = 2 for integer-valued states); fz\_tgt = 1 iff any target $\mathrm { F z } > 0 . 5$

## • Invalid conditions:

(i) Wrong map: the coarse-graining links [fz\_c4, fz\_c5] (non-neighbors) instead of [fz\_c1, fz\_c3].

(ii) Wrong E: the causal rule is reversed $( \mathtt { f z \_ t g t } = 1 - \mathtt { w g \_ s r c } )$

(iii) Noise: Gaussian noise (σ = 0.4) on Fz outputs.

• **Implementation details:** Metrics are evaluated over N = 200 samples and averaged over 200 runs. Sampling is performed over [wg\_src].

## E.10 MOS 6502 CPU

The MOS 6502 CPU, modeled at three discrete abstraction levels: the Visual6502 digital netlist, the manually extracted gate-level implementation, and a corresponding ISA-level simulation. All three levels are discrete and differ in their internal simulator fidelity: the transistor level uses binary switch segments, the gate level uses Boolean gate outputs, and the ISA level uses integer register and flag values (0–255). The causal variables exposed to the abstraction are, at every level, the shared integer register/flag interface (so a and τ<sub>X</sub> are identity on these values, see the abstraction-map note below); individual transistor segments or gate signals are never themselves abstraction variables. We evaluate abstractions between those three layers independently.

• **Highest-level model (ISA):** The ISA semantics of selected 6502 instructions, expressed as a causal SCM over register variables (accumulator, index registers, status flags) implemented by the ISA simulator ([ivop/fake6502](https://github.com/ivop/fake6502), commit 09fc542).

• **Intermediate-level model (gate):** A gate-level simulator ([ivop/break6502](https://github.com/ivop/break6502), commit 922af64), which implements the decoder PLA and datapath at the Boolean gate level.

• **Lowest-level model (transistor):** A transistor-level digital logic simulator ([mist64/perfect6502](https://github.com/mist64/perfect6502), commit 6c1f1a5), extracted directly from the 6502 CPU via the [Visual6502](http://visual6502.org/) project. This implements a segment model in which each transistor is a binary switch.

• **Abstraction maps:** All simulators share the same interface: integer register values 0–255 per variable. The coarse-graining map and value maps are both effectively identity on these integer values. All simulators mask the processor status register P with 0xCF (clearing bits 4 and 5) before comparison, since bit 4 (the B-flag) only reflects how P was pushed and is not a persistent flag; bit 5 is unused/hardwired 1. Without this mask, all status-affecting instructions would appear to disagree.

## • Invalid conditions:

(i) Broken gate ↔ ISA: accumulator bit 7 is stuck at 0 in M.

(ii) Broken transistor ↔ gate: same fault applied at the transistor level.

(iii) Broken transistor ↔ ISA: the same accumulator bit 7 stuck-at-0 fault at the transistor level, evaluated against the ISA high-level model.

• **Implementation details:** The abstraction is evaluated on a reduced set of single-instruction tests covering implied and immediate addressing modes. Metrics are evaluated over N = 200 samples and averaged over 100 runs (per condition).

## F Baseline Metric Implementation Details

We document design choices, normalization functions, and known limitations for the baseline metrics. All metrics receive the same sampler, n samples, and output variable list as the CAE variants.

**Observational metrics (MSE, RMSE, NMSE,** $R ^ { 2 } , L ^ { 2 }$ **, JSD, KL, MMD, HSIC, VarDecomp).** These are evaluated via a task wrapper that restricts interventions to root variables only and compares outputs at the designated output nodes. For the asymmetric or normalized metrics (KL, NMSE, $R ^ { 2 }$ $L ^ { 2 } \bar { ) }$ , the high-level model $\mathcal { E }$ is the normalization reference: KL computes $\operatorname { K L } ( { \mathcal { E } } \mathop { \| } { \mathcal { M } } )$ , and NMSE, $R ^ { 2 }$ , and $L ^ { \tilde { 2 } }$ divide by the variance (resp. squared norm) of $\mathcal { E } ^ { \prime } \mathbf { s }$ outputs.

JSD/KL: Uses adaptive histogram binning into $\lceil \log _ { 2 } n + 1 \rceil$ bins, capped at 20. KL adds Laplace smoothing $( \varepsilon = 1 \dot { 0 } ^ { - 1 0 } )$ . When samples collapse to a point mass, JSD returns 0. The adaptive bin count depends on $n ,$ so the metric definition (and not only its estimate) varies with sample size; their power curves therefore conflate estimator variance with this definitional drift.

MMD: Uses an RBF kernel and bandwidth $\sigma = \sqrt { \operatorname { \mathsf { m e d i a n } } ( \| x _ { i } - x _ { j } \| ^ { 2 } ) / 2 }$ from the pooled sample (median heuristic). The unbiased $\widehat { \mathrm { M M D } } ^ { 2 }$ estimator is clipped to $[ 0 , \infty )$ , then passed through tanh.

HSIC: Measures whether the residuals $R   =   \mathcal { M } ( u )   -   \mathcal { E } ( u )$ are statistically independent of the outputs of $\mathcal { E }$ (used as a proxy for the inputs u). The centered kernel alignment estimator ${ \widehat { \mathrm { H S I C } } } =$ $\mathrm { t r } ( \dot { H } K _ { X } H \cdot \dot { H } K _ { R } H ) / ( n - \dot { 1 } ) ^ { 2 }$ is computed, where $K _ { X }$ is the RBF kernel matrix of the outputs of $\mathcal { E }$ and $K _ { R }$ is the RBF kernel matrix of residuals; both kernel matrices are centered by $H = I - \mathbf { 1 } \mathbf { 1 } ^ { \top } / n$ The estimator is normalized by the product of the Frobenius norms of HKXH and $H K _ { R } H$ . Requires $\geq 2 0$ samples; returns NaN below this threshold.

$R ^ { 2 } ,$ : Normalized as $( 1 - R ^ { 2 } ) / 2 ,$ clipped to [0, 1].

VarDecomp: Reports $\mathrm { V a r } ( y - \hat { y } ) / \mathrm { V a r } ( y )$ , which is robust to constant offsets. This is a fraction-of-variance-unexplained statistic, not a Sobol/ANOVA partition.

$L ^ { 2 } ;$ Reports the relative squared error mean $( \| y   -   \hat { y } \| ^ { 2 } / \| y \| ^ { 2 } )$ — an NMSE-like ratio, not a Euclidean distance — passed through tanh.

**Temporal metrics (TrajMSE, DTW, Autocorr, Spectral, SINDy).** These are implemented for the predator-prey system in a way that rolls out both $\mathcal { E }$ and M from shared initial conditions.

DTW: Standard dynamic programming with Euclidean local cost, normalized by the sum of sequence lengths $| s _ { 1 } | + | \dot { s _ { 2 } } |$

SINDy: For each sampled trajectory, we extract consecutive macro-step pairs $( X _ { t } , X _ { t + 1 } )$ from the trajectory of $\mathcal { M } \left( \mathbf { A B M } \right)$ , where each step corresponds to one full model epoch. The observed epoch change is $\dot { X } _ { t } = X _ { t + 1 } - X _ { t }$ The predicted change in $\mathcal { E }$ is $\hat { \dot { X } } _ { t } = \nu ( X _ { t } ) - X _ { t }$ , where $\nu ( X _ { t } )$ runs the LV equations for one full epoch starting from the actual ABM state $X _ { t }$ . Only steps where both species exceed 1 individual are scored. The normalized Frobenius residual $\| \dot { X } - \hat { \dot { X } } \| _ { F } \mathop { / } \| \dot { X } \| _ { F }$ is mapped through tanh(·).

**Sobol first-order indices:** The Saltelli estimator shares the same A and B sample matrices for $\mathcal { E }$ and M, making indices directly comparable. The metric reports mean $| S _ { i } ^ { \mathcal { E } } - \overset { \star } { S } _ { i } ^ { \mathcal { M } } |$ over input variables. In several benchmark systems, we evaluate Sobol indices on fewer than $1 0 0 \times k$ samples due to the shared compute budget; reported Sobol scores should therefore be read as under-sampled estimates, not as evidence that the metric is inherently uninformative.

**Infidelity (two-model attribution adaptation):** For each abstract input variable $i ,$ a finitedifference perturbation of size $\delta _ { i }$ is applied to the abstract label: $\delta _ { i } \; \doteq \; \operatorname* { m a x } ( \delta _ { \mathrm { f r a c } }   \cdot   | x _ { i } | ,   \delta _ { \mathrm { m i n } } )$ for continuous labels (with $\delta_{\mathrm{frac}} = 0.1, \delta_{\min} = 10^{-3}$ and $\delta _ { i } \: = \: 1$ for discrete (integer) labels. Both $\mathcal { E }$ and abstracted M are evaluated at the original and perturbed inputs; per-input attributions $\phi _ { i }   =   ( \mathrm { o u t p u t } _ { \mathrm { p e r t u r b e d } }   -   \mathrm { o u t p u t } _ { \mathrm { o r i g i n a l } } ) / \delta _ { i }$ are computed for each model and compared by squared difference, averaged over input variables; multi-dimensional outputs are first mean-collapsed to a per-variable scalar before forming $\phi _ { i }$ . The metric is normalized via tanh. For the 6502 CPU, only register inputs $\{ A , X , Y , S , P \}$ are perturbed; opcode and operand bytes are excluded because a perturbation of $\delta = 1$ changes the instruction identity, producing spurious attribution disagreement even for correct abstractions.

**Relational fidelity:** Pearson r per output dimension, averaged, mapped to $( 1 - r ) / 2 \in [ 0 , 1 ]$

**Mallows’** $C_{p}  \text{: } p = 2 \times$ the number of scored output variables of $\mathcal { E } ;   \hat { \sigma } ^ { 2 }$ is estimated as the mean variance of the outputs of M across output dimensions, serving as a reference noise floor. Normalized as tanh(max $( 0 , \tilde { C _ { p } } - p ) / n )$

**Structural deviation and causal sensitivity index:** Structural deviation perturbs each parameter of $\mathcal { E }$ by 1% relative and measures $| \mathrm { C A E } _ { \uparrow \mathrm { N F } } ( \mathcal { E } _ { \mathrm { p e r t u r b } } ) - \mathrm { C A E } _ { \uparrow \mathrm { N F } } ( \mathcal { E } _ { \mathrm { b a s e } } ) |$ . Causal sensitivity zeros each parameter instead, but measures the same quantity. Neither metric divides by the baseline CAE↑NF<sup>score</sup>.

**IB vs. CIB Lagrangian:** IB uses passive co-occurrence statistics for both $I ( X ; T )$ and $I ( T ; Y ) ;$ a spurious correlate of Y in $\mathcal { M }$ can inflate $I ( T ; Y )$ even without causal influence. CIB replaces $I ( \dot { T } ; Y )$ with ${ \tt ~ C A E _ { \uparrow N F } } ( Y \; \mid \; \mathrm { d o } ( T ) )$ , estimated as $\vec { H ( } Y ) { - } H _ { c } ( Y | \operatorname { d o } ( T ) )$ where the conditional entropy averages over 20 label bins under direct interventions. Both Lagrangians are normalized to $[ 0 , 1 ] )$ : the IB result is shifted by $\beta H ( Y )$ and divided by $H ( X ) + \beta H ( \tilde { Y } )$ ; the CIB result is shifted $\bar { \beta }$ and divided by $H ( X ) + { \dot { \beta } } ,$ , where $\left[ H ( \cdot ) \right.$ denotes histogram entropy of the respective variable.

**Complexity shift:** For each sample, both the original input x and a Gaussian-perturbed input $x + \bar { \varepsilon } ( \varepsilon \stackrel { \sim } { \sim } \mathcal { N } ( 0 , 0 . 0 1 ^ { 2 } ) )$ are run through both models. The complexity shift for each model is $( K ( \mathsf { o u t p u t } _ { x + \varepsilon } ) \dot { - } K ( \mathsf { o u t p u t } _ { x } ) ) / K ( \mathsf { i n p u t } )$ , where $K ( \cdot )$ denotes the zlib level-9 compressed byte length. The metric reports the absolute difference between the mean complexity shifts of E and $\mathcal { M }$ Because the proxy depends on float formatting and output dimensionality, complexity-shift values are not comparable across systems and are interpreted only within-system as an ordinal signal.

**Symbion:** Exhaustively enumerates all root-variable label combinations; applicable only to systems with finite discrete label spaces.

**Macroscopic invariance vs. BCC:** Both compare abstracted outputs of $\mathcal { M }$ for two micro-states that share the same abstract label. Macroscopic invariance perturbs a single variable in isolation: it intervenes on one variable at a time, drawing two micro-states from the subspace of each label while leaving the rest of the state unspecified. BCC instead tests consistency within a complete system state: each iteration draws a joint label assignment over all mapped input (root) variables, grounds the whole state to a micro-realization, then re-grounds it to a second micro-realization of the same complete label vector, and compares the abstracted outputs read from the non-root behavioral variables. For both discrete and continuous value maps, BCC skips pairs whose grounding is the identity, as these are trivially consistent.

**DCC:** Always uses hard label equality for the next-state comparison.

**IIA:** The interchange copies raw micro-values of M from the source run (not grounded preimages of the source abstract label). This tests whether the actual internal micro-state of M is causally exchangeable, which is a stronger condition than checking any preimage of the source label. This distinction vanishes for identity value maps.

**Probing:** The probe is trained on $n _ { \mathrm { t r a i n } }$ samples (default 200, overridden per system) and evaluated on a held-out test set. When the probe is scored with hard label matching (Tracr), its predictions are rounded to the nearest integer label before scoring; when it is scored with MSE (logic circuit and GRN, whose integer labels are treated as regression targets, as well as the continuous identity value maps), the probe is a standard linear regression whose continuous predictions are compared to the labels without rounding.

## F.1 Computation Costs

All experiments were run on a consumer-grade laptop equipped with 16 GB of RAM and an Intel i5-13600H CPU. The computation time required to produce experimental results is estimated as such:

• Evaluation of baseline metrics on benchmark systems for valid and invalid abstraction: approx. 100 hours, of which nearly half was allocated to system 3 (gas simulation)

• Measurements of statistical power and convergence: approx. 50 hours, of which half for system 3

## • Scaling laws for Tracr: Approx. 5 hours

In addition, functional tests were implemented and run to check for correctness of the CPU implementations. Their total runtime is estimated at approx. 50 hours.

Finally, preliminary experiments, including debugging and prototyping, are estimated to have required twice as much compute as the production of final results (approx. 300 hours).

## G Case Study: Gas simulation (system 3)

We report additional experiments for the gas simulation system, which tests whether thermodynamic laws emerge as valid causal abstractions of a Lennard-Jones fluid simulation. Unless otherwise stated, experiments are performed at the Boyle temperature $T _ { \mathrm { B o y l e } } \approx 3 . 4 1 8$ [Glasser, 2002] and with a low density of $\rho = 0 . 0 5$ , where inter-particle interactions are rare and ideal thermodynamic behavior is expected.

We evaluate two high-level models: the ideal gas law $( \mathrm { I G L } , P V \propto T )$ and the Van der Waals equation (VdW, $( P + a \rho ^ { 2 } ) \overset { \mathcal { C } } { ( 1 / \rho - b ) } \propto T )$ . These models represent successive levels of physical refinement: the IGL assumes non-interacting point particles, while VdW is a historical correction that explicitly accounts for finite particle volume and pairwise attraction. Neither is exact, but they serve as a useful pair to test whether CAE can discriminate the quality of competing valid abstractions.

For each equation, we consider three causal directions corresponding to different thermodynamic ensembles: NVT $( P \gets f ( V , T ) )$ , NPT $( V \gets f ( P , T ) )$ , and a non-standard inverse problem PVT $( T \gets f ( P , V ) )$ , implemented via a proportional-gain temperature controller.

## G.1 Valid Abstractions

Table 2 confirms that both models achieve near-zero CAE across all three causal directions in the dilute limit. This demonstrates that at low density, the validity of the statistical mechanical mapping matters more than the precise choice of equation of state. The VdW equation is marginally more faithful across most conditions, reflecting its tighter fit to the LJ fluid.

| CAE | NVT (P ← f(V,T)) | NPT (V ← f(P,T)) | PVT (T ← f(P,V)) |
| --- | --- | --- | --- |
| Ideal gas law | 0.0231 | 0.0397 | 0.0278 |
| Van der Waals equation | 0.0135 | 0.0520 | 0.0435 |

Table $2 \mathrm { { : } C A E _ { \downarrow } }$ for two high-level gas models across three causal directions (10 samples per evaluation).

## G.2 Destructive Perturbations

We next systematically violated the physical assumptions required for thermodynamic laws to emerge from particle dynamics. Results are shown in Figure 14 and Table 3.

**Density sweep (**ρ**).** Increasing density from $\rho = 0 . 0 5$ to $\rho = 0 . 8 5$ in NVT mode introduces progressively stronger inter-particle interactions. The IGL error rises steadily, while VdW remains below 0.05 for significantly longer, exploiting its explicit correction terms. Both abstractions effectively fail (error ≈ 1) for $\rho > 0 . 4 5$

**Temperature sweep (**T**).** At low temperatures $( T   <   1 . 0 )$ , particles cluster in attractive wells, violating the homogeneity assumptions of both laws, and both fail (error ≈ 0.8). As temperature increases, VdW recovers faster, reaching its minimum around $T \approx 2 . 5$ . The IGL minimum falls in [3.25, 3.75], consistent with the Boyle temperature where attractive and repulsive contributions cancel [Glasser, 2002]. Both models remain valid at high temperatures $( T > 4 . \bar { 0 }$ , error < 0.1) where kinetic energy dominates.

**Distorted exponent (**α**).** Replacing the IGL’s temperature dependence with $P \propto T ^ { \alpha }$ and sweeping $\alpha \in [ 0 . 5 , 1 . 5 ]$ tests sensitivity to functional form. The CAE correctly identifies the physical ground truth, reaching near zero at $\alpha = 1 . 0$ and increasing monotonically away from it: sub-linear deviations $( \alpha < 1 )$ degrade error nearly linearly (reaching $\approx 0 . 7$ at $\alpha = 0 . 5 )$ , while super-linear deviations are penalized more gradually $( \approx 0 . 4 2$ at $\alpha = 1 . 5 )$ .

![](images/page_39_chart_1.jpg)

![](images/page_39_chart_2.jpg)

![](images/page_39_chart_3.jpg)

Figure 14: Average ${ \mathrm { C A E } } _ { \downarrow }$ for IGL and VdW under (a) increasing density, (b) varying temperature exponent α, and (c) varying initial temperature T. All experiments in NVT mode, 10 samples per evaluation. Shaded areas denote $\pm 1 \sigma$

| CAE↓ | NVT (P ← f(V,T)) | NPT (V ← f(P,T)) | PVT (T ← f(P,V)) |
| --- | --- | --- | --- |
| Ideal gas law | 0.5920 | 0.5432 | 0.5497 |
| Van der Waals equation | 0.5892 | 0.5478 | 0.5551 |

Table 3: ${ \mathrm { C A E } } _ { \downarrow }$ for both models in non-equilibrium conditions (10 samples per evaluation).

Together, these results illustrate that $\mathbf { C A E } _ { \downarrow }$ behaves as a graded physical validity score: it correctly validates both abstractions in their regime of applicability, distinguishes the more faithful VdW model at intermediate densities and temperatures, and detects violations as soon as the underlying physical assumptions break down.