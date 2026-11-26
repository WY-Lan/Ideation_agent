# The Pokémon Theorem: Fairness Criteria Can’t Catch ’Em All

**Daniel Matsui Smola** Department of Computer Science University of Washington Seattle, WA daniel@matsuismola.com

**Alex Smola** Boson AI Santa Clara, CA smola@boson.ai

## Abstract

Debates around algorithmic fairness rarely end. Models considered “fair” by one criterion are soon shown to be unfair by another. We prove that this is unavoidable. Satisfying any finite checklist of fairness criteria never certifies fairness itself, since the model may always violate yet another criterion. We call this the Pokémon theorem: you can’t catch them all. In fact, trying to catch all criteria recovers the classical impossibility theorems. Since these violations come from differences between the groups’ data, a natural remedy would be to make the data fair by learning fair features. Unfortunately, this, too, is impossible: features that scrub out sensitive group information also scrub out all predictive signal. While exact fairness is out of reach, approximate fairness is not. We derive the Pareto frontier between fairness and predictive signal for approximately fair features, and show how to attain it.

## 1 Introduction

Fairness of a model is usually assessed with a checklist of fairness criteria that compare how it treats two groups (e.g., men and women). A practitioner might require that the model makes positive decisions at equal rates for both groups, makes errors at equal rates for both groups, and gives scores that are calibrated within each group. Yet it has long been known that such criteria can be incompatible. In the 1960s and 1970s, researchers proposed several definitions of fairness for educational and employment tests, and showed that they cannot all hold at the same time [Darlington, 1971, Thorndike, 1971, Cole, 1973, Petersen and Novick, 1976]. The debate remains unresolved sixty years later [Hutchinson and Mitchell, 2019].

The debate intensified in 2016 with COMPAS, an algorithm used by US courts that gives each defendant a risk score predicting how likely they are to reoffend. ProPublica found that Black defendants who did not reoffend were labeled high risk nearly twice as often as white defendants [Angwin et al., 2016]. Northpointe, the developer of COMPAS, replied that the score was calibrated: among defendants with the same score, the same fraction reoffended in both groups [Dieterich et al., 2016]. Kleinberg, Mullainathan and Raghavan [KMR; Kleinberg et al., 2017] showed that these two fairness criteria are incompatible: when the groups reoffend at different rates (unequal base rates), no score can be calibrated within each group and also have equal error rates for both groups, unless it predicts perfectly. This result, together with that of Chouldechova [2017], started the modern study of impossibility results in fairness.

Since then, many more fairness criteria have been proposed, along with many more impossibility theorems [Pleiss et al., 2017, Zhao and Gordon, 2022, Barocas et al., 2023, Stewart et al., 2024]. Each theorem shows that a particular combination of criteria cannot hold together. Is the problem specific to these combinations, or does it affect any finite checklist of criteria?

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

We prove that satisfying any finite checklist of criteria cannot certify that an algorithm is fair, which is why this sixty-year-old debate has remained unresolved. The proof uses mean embeddings in a reproducing kernel Hilbert space (RKHS) to express the difference between the two groups’ data distributions and each fairness criterion as vectors. Each criterion measures a dot product with this difference vector; a value of zero means that the criterion detects no difference between the groups and is satisfied. All criteria on a checklist can therefore be satisfied while the groups differ in directions orthogonal to the subspace the criteria span. If the two groups’ data distributions were identical, the difference vector would be zero, and every criterion would be satisfied whatever the algorithm, as long as it does not use the group. Unfairness thus originates in the data, not in the algorithm. This raises a second question: can we learn features that scrub group information, yet retain predictive signal?

## We answer both questions through the following contributions:

1. **Pokémon Theorem.** No finite checklist of fairness criteria can certify fairness. We characterize the worst-case residual unfairness after the best m criteria are satisfied. These best criteria are the leading eigendirections of the data’s covariance operator, pooled over both groups (Section 3).

2. **Recovering Classical Impossibilities.** Escaping the Pokémon theorem requires a dense checklist of criteria. We show that requiring one recovers the classical impossibility theorems, including KMR. With only the best m criteria, the same conclusions hold approximately, with an error that shrinks as m grows (Section 4).

3. **Impossibility of Fair Feature Learning.** Fair representation learning seeks features that scrub group information, so that every model built on them is fair, while retaining predictive signal. We show that these two goals are incompatible when base rates differ (Section 5).

4. **Approximate Fairness.** While exact fairness is impossible, approximate fairness is not: features that scrub group information only partially can retain predictive signal. We derive the Pareto frontier between fairness and predictive signal. The more the base rates differ, the more fairness must be given up for the same signal. We also give a rule that attains this frontier (Section 6).

## 2 Background

## 2.1 Fairness Criteria as Expectations

Each individual has features $X \in { \mathcal { X } }$ , an outcome $Y \in \{ 0 , 1 \}$ , such as whether a defendant reoffends, and a group $G \in \{ a , b \}$ . Write $P _ { g }$ for the distribution of X in group $g .$ The base rate $p _ { g } : = \operatorname* { P r } [ Y =$ $1 \mid G = g ]$ is the fraction of positive outcomes in group g, and $\Delta p : = p _ { a } - p _ { b }$ is the base-rate gap. We assume $\operatorname* { P r } [ G = g ] > 0$ and $0 < p _ { g } < 1$ for both groups.

Many fairness criteria compare the expectation of a test function $c : \mathcal { X } \to \mathbb { R }$ in the two groups. A criterion is satisfied when the two expectations are equal,

$$
\mathbb { E } [ c ( X ) \mid G = a ] - \mathbb { E } [ c ( X ) \mid G = b ] \; = \; 0 .\tag{1}
$$

For example, demographic parity requires a classifier ${ \hat { Y } } = f ( X )$ to select both groups at equal rates; its test function is $\bar{c(x)} = \mathbf{1}[f(x) = 1]$ [Dwork et al., 2012]. Other criteria compare the groups within each outcome class or involve the outcome itself; we introduce them in Section 3.3. For fixed $c _ { \flat }$ the map $P \mapsto \mathbb { E } _ { P } [ c ( X ) ]$ is linear in the distribution $P ,$ even when c is nonlinear in x. We will use kernels to exploit this linearity. Nonlinear criteria are handled in Section 3.3, and learned features $Z = \Phi ( X )$ in place of X are handled in Section 5.

## 2.2 Kernels and Mean Embeddings

Fix a positive-definite kernel $k   :   \mathcal { X }   \times   \mathcal { X }   \rightarrow$ R with RKHS H and feature map $\phi   :   \mathcal { X }   \rightarrow   \mathcal { H }$ The reproducing property gives $f ( x )   =   \langle f ,   \phi ( x ) \rangle _ { \mathcal { H } }$ for $f \in \mathcal { H }$ , and $k ( x , x ^ { \prime } ) = \widetilde { \langle \phi ( x ) ,   \phi ( x ^ { \prime } ) \rangle _ { \mathcal { H } } }$ [Aronszajn, 1950, Schölkopf and Smola, 2001]. On a compact X , k is universal if H is dense in C(X ), so every continuous function can be uniformly approximated by RKHS functions [Steinwart, 2001].

For a distribution P on X with $\mathbb { E } _ { P } [ \sqrt { k ( X , X ) } ] < \infty ,$ , the mean embedding is $\mu _ { P } : = \mathbb { E } _ { P } [ \phi ( X ) ] \in \mathcal { H }$ The reproducing property yields $\widetilde { \mathbb { E } } _ { P } [ \widetilde { f } ( X ) ] \widetilde { = } \langle f , \mu _ { P } \rangle _ { \mathcal { H } }$ [Gretton et al., 2012]. The kernel k is characteristic when $\mu _ { P } = \mu _ { Q }$ holds if and only if $P = Q$ [Sriperumbudur et al., 2010]; universality implies characteristic [Gretton et al., 2012], and Gaussian, Laplace and Matérn kernels on $\mathbb { R } ^ { d }$ are characteristic. The maximum mean discrepancy (MMD) between P and Q is

$$
\operatorname { M M D } ( P , Q ) \; = \; \operatorname* { s u p } _ { \| f \| _ { \mathcal { H } } \leq 1 } \bigl ( \mathbb { E } _ { P } [ f ( X ) ] - \mathbb { E } _ { Q } [ f ( X ) ] \bigr ) \; = \; \| \mu _ { P } - \mu _ { Q } \| _ { \mathcal { H } } ,\tag{2}
$$

where the witness function $f ^ { \star }   =   ( \mu _ { P } - \mu _ { Q } ) / \| \mu _ { P } - \mu _ { Q } \| _ { \mathcal { H } }$ attains the supremum for $\mu _ { P } \neq \mu _ { Q }$ [Gretton et al., 2012]. For a characteristic kernel, MMD $\iota ( \widehat { P } , Q ) = 0$ if and only if $P = Q$

## 2.3 Fairness Criteria as Directions

Write the mean embedding of $P _ { g }$ and the conditional mean discrepancy between the groups as

$$
\mu _ { g } \; : = \; \mathbb { E } [ \phi ( X ) \mid G = g ] , \qquad \delta \; : = \; \mu _ { a } - \mu _ { b } .\tag{3}
$$

For a criterion whose test function lies in the RKHS, $c ( x ) = \langle v ,   \phi ( x ) \rangle _ { \mathcal { H } }$ , the reproducing property gives

$$
\mathbb { E } [ c ( X ) \mid G = a ] - \mathbb { E } [ c ( X ) \mid G = b ] \; = \; \langle v , \thinspace \delta \rangle _ { \mathcal { H } } .\tag{4}
$$

Satisfying the criterion means $\langle v ,   \delta \rangle _ { \mathcal { H } }   =   0 ;$ its direction v is orthogonal to $\delta .$ By construction, $\widetilde{\mathrm{MMD}(P_a, P_b)} = \| \delta \|_{\mathcal{H}}$ is the largest difference between the groups that any criterion with $\| v \| _ { \mathcal { H } } \leq 1$ can detect. For a characteristic kernel, $\delta = 0$ means that the groups’ distributions of X are equal, so every criterion that compares them is satisfied. Criteria that compare other distributions have their own discrepancies; those within each outcome class (Section 3.3) use the class-conditional versions

$$
\mu _ { y , g } \; : = \; \mathbb { E } [ \phi ( X ) \mid Y = y , G = g ] , \qquad \delta _ { y } \; : = \; \mu _ { y , a } - \mu _ { y , b } ,\tag{5}
$$

where $\delta _ { y }$ is the conditional mean discrepancy between the groups among individuals with outcome y.

## 2.4 Related Work

Kleinberg et al. [2017], Chouldechova [2017] and Pleiss et al. [2017] show that calibration and equal error rates are incompatible when base rates differ. Stewart et al. [2024] show that equal error rates are also incompatible with a weaker form of calibration, and Barocas et al. [2023] show that every pair among demographic parity, equal error rates and calibration is incompatible. Each result fixes a combination of criteria. We consider every finite checklist, and recover these results as the checklist grows (Section 4). Kearns et al. [2018] show that auditing a few subgroups can miss unfairness on others; we vary the criteria instead of the subgroups.

Fair representation learning seeks features that scrub group information while retaining predictive signal [Zemel et al., 2013, Edwards and Storkey, 2016, Louizos et al., 2016, Madras et al., 2018, Deka and Sutherland, 2023]. Zhao and Gordon [2022] show that, when base rates differ, any classifier built on such features must make errors, and Lechner et al. [2021] show that no features can be fair for every downstream task. We show that, when base rates differ, scrubbing group information both overall and within each outcome class removes all predictive signal (Section 5). Menon and Williamson [2018] and Wei and Niethammer [2022] study the frontier between fairness and accuracy for a single classifier. We solve the Pareto frontier between fairness and predictive signal for features, whose slope is set by the base-rate gap (Section 6).

Kernel methods have so far been used to enforce fairness [Pérez-Suay et al., 2017, 2023, Donini et al., 2018, Wei et al., 2023]. We use the same embeddings to show what finitely many constraints cannot certify.

## 3 The Pokémon Theorem

## 3.1 Qualitative Theorem

We return to the question raised in the introduction: is the problem specific to particular combinations of criteria, or does it affect any finite checklist? We prove that it affects any finite checklist, even when every criterion on it is satisfied exactly. We call this the Pokémon theorem: gotta catch ’em all, but another criterion always escapes.

**Theorem 3.1** (Pokémon theorem). Let k be a characteristic kernel with RKHS H, and suppose the groups differ, $P _ { a } \neq P _ { b }$ . Let the checklist consist of m criteria with test functions $c _ { i } ( x ) = \langle v _ { i } ,   \phi ( x ) \rangle _ { \mathcal { H } _ { i } }$ all of which are satisfied:

$$
\mathbb { E } [ c _ { i } ( X ) \mid G = a ] - \mathbb { E } [ c _ { i } ( X ) \mid G = b ] \; = \; \langle v _ { i } , \: \delta \rangle _ { \mathcal { H } } \; = \; 0 \qquad \mathit { f o r \: a l l } \: i = 1 , \ldots , m ,
$$

or equivalently $\delta \perp V$ with $V : = \operatorname { s p a n } \{ v _ { 1 } , \ldots , v _ { m } \}$ . Then there is a criterion $v _ { m + 1 } \in \mathcal { H }$ , orthogonal $t o V ,$ , that is violated: $\langle v _ { m + 1 } ,   \delta \rangle _ { \mathcal { H } } > 0$ . An explicit choice is the MMD witness $v _ { m + 1 } : = \delta / \| \delta \| _ { \mathcal { H } } ,$ for which

$$
\langle v _ { m + 1 } , \: \delta \rangle _ { \mathcal { H } } \; = \; \| \delta \| _ { \mathcal { H } } \; = \; \operatorname { M M D } ( P _ { a } , P _ { b } ) .\tag{6}
$$

Proof. Satisfying every criterion places δ in $V ^ { \perp } ,$ . Since the kernel is characteristic and $P _ { a } \neq P _ { b } ,$ $\delta \neq 0$ . Hence $\delta / \| \delta \| _ { \mathcal { H } }$ is a unit vector in $V ^ { \perp }$ with $\langle \delta / \| \delta \| _ { \mathcal { H } } , \thinspace \delta \rangle _ { \mathcal { H } } = \| \delta \| _ { \mathcal { H } } > 0$ 口

**Implications.** Satisfying every criterion on a checklist does not make an algorithm fair. For every finite checklist, groups that satisfy it yet differ exist (Lemma B.1). Whenever the groups’ data distributions differ, some other criterion is violated, and satisfying it as well only leads to another, since the theorem applies to every finite checklist. Unlike the classical impossibilities, this holds even when the groups have equal base rates.

## 3.2 Quantitative Theorem

Satisfying more criteria should nonetheless buy us something. How large can the remaining unfairness be if we satisfy the best m criteria?

When every criterion is satisfied, $\delta \perp V ,$ and the largest violation of any criterion with $\| v \| _ { \mathcal { H } } \leq 1$ is $\| \delta \| _ { \mathcal { H } } = \operatorname { \dot { M M D } } ( P _ { a } , P _ { b } )$ , attained by the witness. We call it the residual unfairness.

Although H is infinite-dimensional, the variation of the data may concentrate in relatively few directions. The covariance operator of the data, pooled over both groups, ranks these directions by variance:

$$
\Sigma \; : = \; \mathbb { E } _ { Q } \big [ ( \phi ( X ) - \mu _ { Q } ) \otimes ( \phi ( X ) - \mu _ { Q } ) \big ] , \qquad Q \; : = \; { \textstyle \frac { 1 } { 2 } } ( P _ { a } + P _ { b } ) .\tag{7}
$$

For bounded $k ,$ the eigendecomposition of Σ gives eigenvalues $\lambda _ { 1 } \geq \lambda _ { 2 } \geq \cdots \geq 0$ and orthonormal eigenvectors $e _ { 1 } , e _ { 2 } , \ldots$ . on its positive spectrum. We first use a standard source condition [Caponnetto and De Vito, 2007]:

**(A1) Source condition.** $\delta = \Sigma ^ { r } \imath$ with $\| u \| _ { \mathcal { H } } \leq R ,$ for fixed $r , R > 0$

This limits how much of the difference between the groups can lie in directions of small variance; with $r   =   1 / 2$ it holds for every pair of groups (Section B.3). These vectors form the ellipsoid $B _ { r } ( R ) : = \{ \dot { \Sigma } ^ { r } u : \| u \| _ { \mathcal { H } } \leq R \}$ , with semi-axes $R \lambda _ { j } ^ { r }$ . The supremum below ranges over every vector in this ellipsoid (Section B.3).

**Theorem 3.2** (Optimal residual). Under **(A1)**,

$$
\operatorname* { i n f } _ { \operatorname { d i m } V \leq m } \; \operatorname* { s u p } _ { \delta \in B _ { r } ( R ) , \; \delta \perp V } \; \| \delta \| _ { \mathcal { H } } \; = \; R \lambda _ { m + 1 } ^ { r } ,\tag{8}
$$

attained by the m optimal criteria $e _ { 1 } , \ldots , e _ { m } .$

Proof sketch. Satisfying the first m eigendirections removes the m longest axes of the ellipsoid, leaving a residual of at most the next longest semi-axis, $R \lambda _ { m + 1 } ^ { r } . \mathrm { ~ B y ~ }$ pigeonhole, any m-dimensional subspace leaves a direction in the span of the first $m + 1$ eigenvectors unchecked. The ellipsoid extends at least $R \lambda _ { m + 1 } ^ { r }$ along this direction, giving the matching lower bound (Section B.2).

Thus, satisfying the best m criteria restricts the worst-case residual unfairness to $R \lambda _ { m + 1 } ^ { r }$ . To determine how quickly it decays as we add criteria, we make a second standard assumption:

**(A2) Polynomial eigendecay.** $\lambda _ { j } \asymp j ^ { - \alpha }$ for some $\alpha > 1$

**Corollary 3.3** (Rate with more criteria). Under $( A I )$ and **(A2)**, the optimal residual in (8) satisfies $R \lambda _ { m + 1 } ^ { r } \stackrel { \circ } { = } \Theta ( \stackrel { \circ } { R } m ^ { - \alpha r } )$ .

**Implications.** The optimal residual is the Kolmogorov m-width of the source class [Pinkus, 1985]. As we add criteria, the residual unfairness decays at rate $m ^ { - \alpha r }$ ; faster spectral decay (larger α) or a smoother difference between the groups (larger r) makes it decay faster. Nevertheless, the worst case remains nonzero for every finite m, even when all criteria are satisfied.

## 3.3 Other Criteria

**Inexact criteria.** Practical criteria hold only up to a tolerance, $| \langle v _ { i } ,   \delta \rangle _ { \mathcal { H } } |   \leq   \varepsilon$ . These readings constrain only the part of the difference that the checklist sees, $P _ { V } \delta ,$ , where $P _ { V }$ is the orthogonal projection onto V . For orthonormal criteria, Pythagoras gives

$$
\| P _ { V ^ { \perp } } \delta \| _ { \mathcal { H } } ^ { 2 } \; = \; \operatorname { M M D } ^ { 2 } ( P _ { a } , P _ { b } ) - \| P _ { V } \delta \| _ { \mathcal { H } } ^ { 2 } \; \geq \; \operatorname { M M D } ^ { 2 } ( P _ { a } , P _ { b } ) - m \varepsilon ^ { 2 } .\tag{9}
$$

Thus, if $\operatorname { M M D } ( P _ { a } , P _ { b } ) > \sqrt { m } \thinspace \varepsilon ,$ a criterion orthogonal to the checklist is still violated (Section B.4).

**Different distributions.** Criteria can also be linear in distributions other than that of X:

• equal error rates compare the distribution of X conditioned on the outcome $Y = y$ in the two groups;

• calibration of a score $S = s ( X )$ within each group, $\mathbb { E } [ ( Y - S )   h ( S ) | G = g ] = 0$ for every bounded function $h ,$ involves the joint distribution of $( { \hat { X , Y } } )$

The Pokémon theorem applies to each, with δ replaced by the conditional mean discrepancy of the corresponding distributions (Section B.5).

**Nonlinear criteria.** Criteria such as predictive parity, which compares a ratio of two expectations, are nonlinear in the distribution. A von Mises expansion, a Taylor expansion in the distribution, writes such a criterion $T$ as a series in differences of expectations $\left[ \Delta _ { j } : = \mathbb { E } [ c _ { j } \mid G = a ] - \mathbb { E } [ c _ { j } \mid G = b ] \right.$ namely $\textstyle T ( P _ { a } ) - T ( P _ { b } ) = \sum _ { j } a _ { j } \Delta _ { j } + \frac { 1 } { 2 } \sum _ { j , k } b _ { j k } \Delta _ { j } \Delta _ { k } + \cdots$ [Fernholz, 1983]. Each $\Delta _ { j }$ is a linear criterion. If finitely many appear, they form a finite checklist, and satisfying it makes every term zero even when the groups differ.

**Infinite criteria.** A checklist may also contain infinitely many criteria. If their span is not dense in H, an orthogonal complement remains, and any difference between the groups that lies there satisfies every criterion. (Think of Hilbert’s hotel: checking every other eigendirection still leaves infinitely many unchecked.) Calibration is such a family: it has infinitely many criteria, one for every bounded function h, yet each depends only on the score and the outcome, so groups whose features differ beyond the score satisfy all of them (Section B.6). A dense infinite checklist does certify; Section 4 shows where requiring one leads.

## 4 Recovering Classical Impossibilities

Section 3 showed that a finite checklist cannot certify fairness, and that an infinite checklist that is not dense can leave differences between the groups unchecked. A dense infinite checklist leaves none. What happens $i f$ we use a dense infinite checklist to certify fairness? We show that it certifies one of the three traditional notions of fairness, each of which can hold on its own. When base rates differ, however, no useful score (other than a perfect one) satisfies any two of them at once. This recovers the classical impossibility theorems, including KMR from the introduction.

## 4.1 Three Notions of Fairness

The classical results concern a score $S   \in   [ 0 , 1 ]$ computed from the features $X ,$ such as the risk score of COMPAS. Each fairness criterion uses one of three distributions of the score: its overall distribution, its distribution conditioned on the outcome, or its joint distribution with the outcome. Write $\mu _ { g }$ for the mean embedding of the score’s distribution in group $g , \mu _ { y , g }$ for that of its distribution in group g conditioned on $Y = { \bar { y } } ,$ and $\delta : = \mu _ { a } - \mu _ { b }$ and $\delta _ { y } : = \mu _ { y , a } - \mu _ { y , b } ^ { - 1 } ,$ as in Section 2.3 with S in place of X. A dense infinite checklist for one of the three distributions certifies the corresponding traditional notion of fairness [Barocas et al., 2023]:

(C1) Independence: S has the same distribution in both groups, $\delta = 0$ . The dense checklist of equal selection rates $\operatorname* { P r } [ S > t \mid G = g ]$ at every threshold t certifies it.

(C2) Separation: S has the same distribution in both groups conditioned on each outcome, $\delta _ { 0 } =$ $\delta _ { 1 } = 0$ . The dense checklist of equal error rates $\operatorname* { P r } [ \tilde { S > t } \mid Y = y , G = g ]$ at every threshold t certifies it.

(C3) Sufficiency: a score means the same in both groups. Among individuals with score s, the fraction of positive outcomes is the same in both groups, $f ( s )$ . The checklist $\mathbb { E } [ \left( Y - f ( S ) \right) h ( S )$ $\bar { G = g } ] = 0$ , for every bounded function h of the score, certifies it. These criteria use the joint distribution of $( S , Y ) \dot { }$ and are checked within each group. Calibration is the case $f ( s ) = s$

These checklists are dense among functions of the score, though not among functions of the features (Section 3.3), so they certify properties of the score only. When S can take infinitely many values, the Pokémon theorem shows that finitely many thresholds certify neither independence nor separation (Lemma B.1).

Each notion can hold on its own. A constant score satisfies independence (C1), and a perfect score, $S = Y$ , satisfies separation (C2) and sufficiency (C3). Both are degenerate: a constant score carries no predictive signal, and a perfect score requires an outcome that can be predicted without error. We call a score useful if it carries predictive signal. Can a useful score (other than a perfect one) satisfy any two of the notions at once?

## 4.2 Why Any Two Notions Conflict

When base rates differ, no useful score (other than a perfect one) satisfies any two of the notions at once:

**Theorem 4.1** (Any two notions). Suppose the base rates differ, $p _ { a } \neq p _ { b }$

(i) A score that satisfies independence (C1) and separation (C2) carries no predictive signal (the score is independent of Y ).

(ii) Only a perfect score satisfies separation (C2) and sufficiency $(C3) \colon f(S) = Y$ almost surely, and $S \stackrel { \_ } { = } \tilde { Y } \mathit { i f } S$ is calibrated.

(iii) No score satisfies independence (C1) and sufficiency (C3).

Proof sketch. The law of total expectation connects the three distributions of the score: $\mu _ { g } \; = \;$ $p _ { g }   \mu _ { 1 , g } + \left( 1 - p _ { g } \right) \mu _ { 0 , g }$ . Subtracting the groups gives

$$
\delta \; = \; p _ { a } \: \delta _ { 1 } + \left( 1 - p _ { a } \right) \delta _ { 0 } + \left( p _ { a } - p _ { b } \right) \omega , \qquad \omega \; : = \; \mu _ { 1 , b } - \mu _ { 0 , b } ,\tag{10}
$$

where ω, the predictive signal, is the difference between the score’s distributions in the two outcome classes of group b.

(i): Independence (C1) asks for $\delta = 0$ , and separation (C2) for $\delta _ { 0 } = \delta _ { 1 } = 0$ . Together they leave $\left( p _ { a } - p _ { b } \right) \omega = 0$ in (10), so $\omega = 0 ;$ thus the score carries no predictive signal.

(ii) and (iii): Since $f ( s )$ is the fraction of positive outcomes at score s, sufficiency (C3) fixes each group’s average of $f ( \dot { S } )$ at its base rate, $\mathbb { E } [ f ( S ) \mid G = g ] = p _ { g }$ (iii) then follows, as independence (C1) makes these averages equal, which requires $p _ { a } = p _ { b }$ . Under separation (C2), the same law of total expectation gives $\widetilde { p _ { a } - p _ { b } } \: = \: \widetilde { ( p _ { a } - p _ { b } ) } \left( \widetilde { \mathbb { E } } [ f ( S ) \: \mid \: Y \: = \: 1 ] \: \widetilde { - \: \mathbb { E } } [ f ( S ) \: \mid \: Y \: = \: 0 ] \right)$ . Since $f ( S ) \in [ 0 , \dot { 1 } ]$ , this forces $f ( S ) = Y$ , which proves (ii) (Section C). □

The proofs of (ii) and (iii) use only averages of f(S). (ii) becomes KMR for a calibrated score, $f ( s ) = s$ . KMR requires only equal average scores within each outcome class instead of separation: **Theorem 4.2** (KMR, Kleinberg et al., 2017). Suppose $p _ { a } \neq p _ { b }$ . If S is calibrated within each group and has equal average scores in both groups within each outcome class, then $S = Y$ almost surely.

Statements (i) and (iii) are incompatibilities identified by Barocas et al. [2023], and (ii) strengthens their result for separation and sufficiency (Section C). Stewart et al. [2024] weaken calibration in KMR to equal gaps between average score and base rate in the two groups; our proof of (ii) covers this case. The result of Chouldechova [2017], that a binary classifier generally cannot have both equal error rates and equal positive predictive values, follows in the same way (Section C).

**Finitely many criteria.** As in Section 3.2, the best m criteria of a notion are the leading eigendirections of the covariance operator of the corresponding distribution of the score, pooled over both groups. With only these, the conclusions of Theorem 4.1 hold approximately, with an error that shrinks as m grows. For example, a calibrated score that satisfies the best m criteria of separation has

$$
\mathbb { E } \big [ | S - Y | \bigm | G = g \big ] \; \leq \; \frac { 1 } { \sqrt { m + 1 } \left| p _ { a } - p _ { b } \right| } .
$$

This follows from Theorem 3.2 with the characteristic kernel min $( s , s ^ { \prime } )$ on scores (Corollary C.2). In this way, the Pokémon theorem gives an approximate KMR: the more of these criteria a calibrated score satisfies, the closer it must be to a perfect score.

**Implications.** The Pokémon theorem is an insufficiency: a finite checklist of satisfied criteria certifies nothing. The classical results are incompatibilities: certain criteria cannot hold together. The insufficiency leads to the incompatibilities, and in this sense, the Pokémon theorem is the source of the classical impossibilities. Escaping the Pokémon theorem requires dense checklists, and when base rates differ, certifying any two notions with them forces a score without predictive signal or a perfect score, or allows no score at all.

## 5 The Impossibility of Fair Feature Learning

We now turn to the second question of the introduction: can we learn features that scrub group information, yet retain predictive signal? Since unfairness originates in the data rather than in the algorithm, a natural remedy is to change the data. Fair representation learning learns an encoder $\bar { \Phi : \mathcal { X } } \rightarrow \mathcal { Z }$ whose features $Z = \Phi ( X )$ scrub the sensitive group information, so that any model built on them inherits fairness for free. Many different methods pursue this goal, using prototypes, adversaries, variational autoencoders, and MMD penalties [Zemel et al., 2013, Edwards and Storkey, 2016, Louizos et al., 2016, Madras et al., 2018, Deka and Sutherland, 2023, Jovanovic et al., 2023]. ´ Why are there so many methods? We show that when base rates differ, it is impossible to learn truly fair features that retain predictive signal.

**What fair features need.** For any model built on $Z$ to inherit fairness, the distribution of $Z$ must be insensitive to the group: $Z$ must satisfy independence (C1) (often called parity), the same distribution in both groups, and separation (C2), the same distribution in both groups within each outcome class. To be useful, Z must also retain predictive signal: different distributions in the two outcome classes.

**Theorem 5.1** (Impossibility of fair feature learning). Suppose the base rates differ, $p _ { a } \neq p _ { b } .$ . If the features $Z = \dot { \Phi } ( \dot { X } )$ satisfy independence (C1) and separation (C2), they carry no predictive signal.

Proof sketch. This is Theorem 4.1(i) with $Z$ in place of S (Section D.1).

**Implications.** This closes the door on fair feature learning as usually posed: when base rates differ, features that make every model built on them fair carry no predictive signal. It also explains the variety of methods: each approximates, in its own way, a goal that no method can reach. Useful features must give up some independence or some separation. How much predictive signal can features keep if they give up only a little fairness? Section 6 answers this question.

## 6 Approximate Fairness

Features that give up some fairness can retain predictive signal, but only in proportion to the unfairness they permit. We prove this bound and give a simple rule that attains it.

We write $\mu _ { g } ,   \mu _ { y , g } ,   \delta$ and $\delta _ { y }$ as in Section $4 ,$ with the features $Z$ in place of the score $S$ and a bounded characteristic kernel on $\mathcal { Z } ,$ . We measure how far the features are from independence (C1) by $\varepsilon : = \| \delta \| _ { \mathcal { H } }$ , and how far they are from separation (C2) by $\rho : = \operatorname * { m a x } _ { y } \| \delta _ { y } \| _ { \mathcal { H } }$ . Their predictive signal in group g is $\omega _ { g } : = \mu _ { 1 , g } - \mu _ { 0 , g } ,$ , the difference between their distributions in the two outcome classes, so that $\omega _ { b }$ is the ω of (10).

**Theorem 6.1** (Fairness and predictive signal). Suppose $p _ { a } \neq p _ { b }$ . In each group g,

$$
\| \omega _ { g } \| _ { \mathcal { H } } \; \leq \; \frac { \varepsilon + \rho } { | p _ { a } - p _ { b } | } .\tag{11}
$$

Proof sketch. $\mathbf { B y } \left( 1 0 \right)$ with $Z$ in place of $S , \left( p _ { a } - p _ { b } \right) \omega _ { b } = \delta - p _ { a } \delta _ { 1 } - \left( 1 - p _ { a } \right) \delta _ { 0 }$ . Taking norms gives $\left| p _ { a } - p _ { b } \right| \| \omega _ { b } \| _ { \mathcal { H } } \leq \varepsilon + \rho$ , and exchanging the groups gives the bound for $\omega _ { a }$ (Section D.2).

**Implications.** To keep predictive signal of size $\| \omega _ { g } \| _ { \mathcal { H } } ,$ , features must allow unfairness $\varepsilon + \rho$ of at least $| p _ { a } - p _ { b } | \cdot \| \omega _ { g } \| _ { \mathcal { H } } .$ The more the base rates differ, the more fairness must be given up for the same signal. Theorem 5.1 is the case $\varepsilon = \rho = 0$ , where the bound forces the predictive signal to zero.

This bound limits every encoder. Can we attain this bound? Let $\| \omega \| _ { \mathrm { s e p } }$ be the supremum of $\| \omega _ { g } \|$ H over features that satisfy separation (C2).

**Proposition 6.2** (The bound is attained). Suppose $p _ { a } \neq p _ { b }$ . For every $\beta < \left| p _ { a } - p _ { b } \right| \| \omega \| _ { \mathrm { s e p } } ,$ , there exist (randomized) features with $\rho = 0$ and $\varepsilon = \beta$ whose predictive signal is $\| \omega _ { a } \| _ { \mathcal { H } } = \| \omega _ { b } \| _ { \mathcal { H } } =$ $\beta / | p _ { a } - p _ { b } |$

Proof sketch. Features that satisfy separation $( \rho   =   0 )$ lie exactly on the bound: (10) leaves $\delta =$ $\left( p _ { a } - p _ { b } \right) \omega _ { b } , \operatorname { s o } \varepsilon = \left| p _ { a } - p _ { b } \right| \| \omega _ { g } \| _ { \mathcal { H } } .$ To lower their independence violation $\varepsilon ,$ replace the features by a constant value $z _ { 0 }$ for a random fraction $1 - \lambda$ of individuals. This shrinks every difference between their distributions by the factor $\lambda ,$ so ε and the signal $\| \omega _ { g } \| _ { \mathcal { H } }$ shrink together, $\rho$ stays zero, and the features stay on the bound. Starting from separated features with signal close to $\| \omega \| _ { \mathrm { s e p } }$ reaches every point below it (Section D.2). 口

**Implications.** $\mathrm { U p } \; \mathrm { t o } \; \| \omega \| _ { \mathrm { s e p } } ,$ the Pareto frontier between unfairness $\varepsilon + \rho$ and predictive signal $\| \omega _ { g } \| _ { \mathcal { H } }$ is the straight line of Theorem 6.1, and the construction above attains every point on it. Beyond $\| \omega \| _ { \mathrm { s e p } }$ , more signal requires giving up separation, and the frontier depends on the data.

**Computing the frontier.** For a binary decision, these quantities are familiar rates, up to a common constant: ε is the gap in selection rates between the groups, $\rho$ is the larger of the gaps in true- and false-positive rates, and $\| \omega _ { g } \| _ { \mathcal { H } } \; \mathrm { i s } \; | \operatorname { T P R } _ { g } - \operatorname { F P R } _ { g }$

For decisions based on a score, the frontier is then the solution of a linear program:

(1) Estimate $\operatorname* { P r } [ Y = 1 \mid X ]$ , with scores computed on rows the model was not fit to.

(2) In each group $g ,$ predict a positive outcome, $\hat { Y }   =   1$ , when the score exceeds a threshold $t ,$ where t is drawn at random, with probabilities $w _ { g , t } ,$ , from the values the score takes on group $g ^ { \prime } \mathbf { s }$ held-out data. The selection rates, $\mathrm { T P R } _ { g }$ and $\mathrm { \hat { F } P R } _ { g }$ are then averages of the rates at each threshold, so they are linear in the weights $w _ { g , t }$

(3) For each budget $\beta ,$ maximize $\mathrm { T P R } _ { g } - \mathrm { F P R } _ { g }$ subject to $\varepsilon + \rho \leq \beta$

With $\rho = 0$ imposed, the program gives the most informative separated decision, at $\| \omega \| _ { \mathrm { s e p } } ,$ and replacing it by a constant decision for a random fraction of individuals traces the straight line below it. With $\rho > 0$ allowed, larger budgets trace the rest of the frontier, which bends below the line beyond $\| \omega \| _ { \mathrm { s e p } }$ . Section 7 computes this frontier on three datasets and compares common fairness methods with it. Hardt et al. [2016] use the same rules, a separate randomized threshold in each group, to minimize error under equal error rates.

## 7 Experiments

We measure the residual left by the best $m$ criteria (Theorem 3.2), how close fair feature methods come to the bound of Theorem $\dot { 6 } . 1$ , and the frontier of Section 6 on three datasets: Adult Income (men and women), COMPAS (Black and white defendants) and ACS PUMS income data from California (white and non-white respondents). Section E gives the methods and further results.

**Residual after the best** $m$ **criteria.** How much unfairness remains after satisfying the best m criteria? Figure 1A takes the best m criteria (the leading eigendirections of the pooled covariance $\Sigma ,$ Theorem 3.2) and measures the true residual unfairness: the share of $\operatorname { M M D } ^ { 2 } ( P _ { a } , P _ { b } )$ that these criteria do not see. The red line is the worst-case residual presented in Theorem 3.2, computed from the estimated eigenvalues of $\Sigma$ with $r = 1 / 2$ and $R = 2 .$ . This source condition holds for any two groups (Proposition B.2), and we see the worst case (red line) bound the true residual (blue line) across all three datasets. We can also see that the worst-case lines are roughly straight on the log–log

Frontier (fit) ● Post-processing

(A) How much unfairness remains after satisfying the best m criteria?

![](images/page_8_chart_2.jpg)

![](images/page_8_chart_3.jpg)

![](images/page_8_chart_4.jpg)

(B) Do fair feature methods respect the bound of Theorem 6.1?

![](images/page_8_chart_6.jpg)

![](images/page_8_chart_7.jpg)

![](images/page_8_chart_8.jpg)

(C) Does the linear program attain the bound?

![](images/page_8_chart_10.jpg)

![](images/page_8_chart_11.jpg)

![](images/page_8_chart_12.jpg)

Figure 1: (A) True residual unfairness after the best m criteria (blue) and the worst-case residual of Theorem 3.2 (red). (B) Predictive signal vs. unfairness of fair feature methods, one point per setting of their fairness weight. (C) The frontier from the linear program, fit on training and validation rows (line) and measured on test rows (circles). In (B) and (C), the red line is the bound of Theorem 6.1, and no rule can lie in the shaded region above it. Test-row values are averaged over ten random splits of each dataset, and blue bands are 95% intervals.

plot, which is the case under polynomial eigendecay **(A2)**. Residuals inside the gray band are too small to measure. On COMPAS, the residual falls into this band after only two criteria.

**Fair features.** Do fair feature methods respect the bound of Theorem $6 . I ?$ Theorem 6.1 says that features can gain predictive signal only by giving up fairness: moving up in Figure 1B (more predictive signal) requires moving right (more unfairness). The red line draws this bound, ma $\mathrm { x } _ { g }   \| \omega _ { g } \| _ { \mathcal { H } }   =$ $( \varepsilon + \rho ) / | p _ { a } - p _ { b } |$ , and no features can lie above it. Its slope is steepest on ACS PUMS, whose base rates differ least. We train adversarial [Edwards and Storkey, 2016], variational [Louizos et al., 2016] and LFR [Zemel et al., 2013] fair feature encoders, each with a weight that trades fairness against accuracy. This weight scales the adversary’s loss, an MMD penalty between the groups, or LFR’s parity term. For each value of the weight, Figure 1B plots the predictive signal that the features retain against the unfairness they allow, measured on a classifier trained on the features. As Theorem 6.1 guarantees, every point lies below the red line; most lie well below it.

**Computing the frontier.** Does the linear program attain the bound? Figure 1C computes the frontier with the linear program from Section 6, on scores from gradient-boosted trees [Chen and Guestrin, 2016] or a neural network, whichever predicts better on validation data. We fit the program on training and validation rows (line), and measure the same rules on test rows (circles). The frontier follows the bound (red line) up to the black point $\| \omega \| _ { \mathrm { s e p } }$ , the most signal a rule keeps with exact separation $( \rho = 0 )$ , as Proposition 6.2 guarantees. Beyond it, more signal requires giving up separation. The gray band shows where a rule exactly on the bound would land on the test rows by chance. Exact separation costs the group that is harder to predict nothing: on all 30 pairs of dataset and split, $\| \omega \| _ { \mathrm { s e p } }$ equals the most signal any threshold rule on the score achieves in that group. Beyond the black point, the extra signal comes only from the group that is easier to predict. Exponentiated gradient [Agarwal et al., 2018], optimizing the same objective, lands near the frontier at tight tolerances, and post-processing [Hardt et al., 2016] solves the same program. The gray points repeat the fair feature methods of panel B.

## 8 Discussion

**Scope and open problems.** We consider two groups and a binary outcome; individual and causal notions of fairness lie outside this framework. A finite-dimensional class of criteria, such as all linear combinations of d features, can be certified by d criteria; the Pokémon theorem concerns equality of the groups’ distributions (Section B.1). Learned features are often reused for tasks whose outcomes are unknown when the features are learned. Separation depends on each task’s outcome, and no features that allow accurate predictions are fair for every task [Lechner et al., 2021]; which features are best for a family of tasks remains open.

**Fairness as budget allocation.** Exact fairness is impossible, but that does not let algorithm designers off the hook. The difference δ between the groups acts as an unfairness budget. A designer decides how to spend it: on predictive signal, or on fairness criteria. The two compete. By the law of total expectation (10),

$$
\delta \; = \; p _ { a } \: \delta _ { 1 } + \left( 1 - p _ { a } \right) \delta _ { 0 } + \left( p _ { a } - p _ { b } \right) \omega ,
$$

so the budget splits between differences within each outcome class and the predictive signal ω. Keeping signal of size $\| \omega \| \varkappa$ therefore leaves unfairness $\varepsilon { + } \rho$ of at least $\lvert p _ { a } { - } p _ { b } \lvert \cdot \lVert \omega \lVert _ { \mathcal { H } }$ (Theorem 6.1). Which criteria to spend it on depends on the social setting: equal error rates may matter most in criminal justice, and equal selection rates in hiring. Following a checklist blindly can use up the budget on criteria that matter little in the application. A fair model needs more than a satisfied checklist: it needs criteria chosen deliberately for the people it affects.

## Acknowledgments and Disclosure of Funding

We thank Yu-Xiang Wang for suggesting that a connection between the Pokémon theorem and KMR should exist, and Ryan Tibshirani for helpful comments and feedback on the manuscript. This work received no external funding. The authors declare no competing interests.

## References

Alekh Agarwal, Alina Beygelzimer, Miroslav Dudík, John Langford, and Hanna Wallach. A reductions approach to fair classification. In Proceedings of the 35th International Conference on Machine Learning (ICML 2018), volume 80 of Proceedings of Machine Learning Research, pages 60–69. PMLR, 2018. URL [https://proceedings.mlr.press/v80/agarwal18a.html.](https://proceedings.mlr.press/v80/agarwal18a.html)

Julia Angwin, Jeff Larson, Surya Mattu, and Lauren Kirchner. Machine bias. ProPublica, May 2016. URL [https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing.](https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing)

N. Aronszajn. Theory of reproducing kernels. Transactions of the American Mathematical Society, 68(3):337–404, 1950. doi: 10.1090/S0002-9947-1950-0051437-7.

Solon Barocas, Moritz Hardt, and Arvind Narayanan. Fairness and Machine Learning: Limitations and Opportunities. MIT Press, 2023. URL [https://fairmlbook.org/](https://fairmlbook.org/).

Rachel K. E. Bellamy, Kuntal Dey, Michael Hind, Samuel C. Hoffman, Stephanie Houde, Kalapriya Kannan, Pranay Lohia, Jacquelyn Martino, Sameep Mehta, Aleksandra Mojsilovic, Seema Nagar, ´ Karthikeyan Natesan Ramamurthy, John Richards, Diptikalyan Saha, Prasanna Sattigeri, Moninder Singh, Kush R. Varshney, and Yunfeng Zhang. AI Fairness 360: An extensible toolkit for detecting and mitigating algorithmic bias. IBM Journal of Research and Development, 63(4/5):4:1–4:15, 2019. doi: 10.1147/JRD.2019.2942287.

Yoav Benjamini and Yosef Hochberg. Controlling the false discovery rate: A practical and powerful approach to multiple testing. Journal of the Royal Statistical Society, Series B (Methodological), 57(1):289–300, 1995. doi: 10.1111/j.2517-6161.1995.tb02031.x.

Andrea Caponnetto and Ernesto De Vito. Optimal rates for the regularized least-squares algorithm. Foundations of Computational Mathematics, 7(3):331–368, 2007. doi: 10.1007/ s10208-006-0196-8.

Tianqi Chen and Carlos Guestrin. XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2016), pages 785–794. ACM, 2016. doi: 10.1145/2939672.2939785.

Alexandra Chouldechova. Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. Big Data, 5(2):153–163, 2017. doi: 10.1089/big.2016.0047.

Nancy S. Cole. Bias in selection. Journal of Educational Measurement, 10(4):237–255, 1973. doi: 10.1111/j.1745-3984.1973.tb00802.x.

Richard B. Darlington. Another look at “cultural fairness”. Journal of Educational Measurement, 8 (2):71–82, 1971. doi: 10.1111/j.1745-3984.1971.tb00908.x.

Namrata Deka and Danica J. Sutherland. MMD-B-Fair: Learning fair representations with statistical testing. In Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS), volume 206 of Proceedings of Machine Learning Research, pages 9564–9576, 2023. URL [https://proceedings.mlr.press/v206/deka23a.html.](https://proceedings.mlr.press/v206/deka23a.html)

William Dieterich, Christina Mendoza, and Tim Brennan. COMPAS risk scales: Demonstrating accuracy equity and predictive parity. Technical report, Northpointe Inc., July 2016.

Frances Ding, Moritz Hardt, John Miller, and Ludwig Schmidt. Retiring adult: New datasets for fair machine learning. In Advances in Neural Information Processing Systems 34 (NeurIPS 2021), pages 6478–6490, 2021. URL [https://proceedings.neurips.cc/paper\_files/paper/2021/file/32e54441e6382a7fbacbbbaf3c450059-Paper.pdf.](https://proceedings.neurips.cc/paper_files/paper/2021/file/32e54441e6382a7fbacbbbaf3c450059-Paper.pdf)

Michele Donini, Luca Oneto, Shai Ben-David, John S. Shawe-Taylor, and Massimiliano Pontil. Empirical risk minimization under fairness constraints. In Advances in Neural Information Processing Systems 31 (NeurIPS 2018), pages 2796–2806, 2018. URL [https://papers.neurips.cc/paper/7544-empirical-risk-minimization-under-fairness-constraints.](https://papers.neurips.cc/paper/7544-empirical-risk-minimization-under-fairness-constraints)

Cynthia Dwork, Moritz Hardt, Toniann Pitassi, Omer Reingold, and Richard Zemel. Fairness through awareness. In Proceedings of the 3rd Innovations in Theoretical Computer Science Conference (ITCS ’12), pages 214–226. ACM, 2012. doi: 10.1145/2090236.2090255.

Harrison Edwards and Amos Storkey. Censoring representations with an adversary. In International Conference on Learning Representations (ICLR 2016), 2016. URL [https://openreview.net/forum?id=ByuP8yZRb](https://openreview.net/forum?id=ByuP8yZRb).

Luisa Turrin Fernholz. von Mises Calculus for Statistical Functionals, volume 19 of Lecture Notes in Statistics. Springer, 1983. doi: 10.1007/978-1-4612-5604-5.

Arthur Gretton, Karsten M. Borgwardt, Malte J. Rasch, Bernhard Schölkopf, and Alexander Smola. A kernel two-sample test. Journal of Machine Learning Research, 13(25):723–773, 2012. URL [https://jmlr.org/papers/v13/gretton12a.html.](https://jmlr.org/papers/v13/gretton12a.html)

Zaïd Harchaoui, Francis Bach, and Éric Moulines. Testing for homogeneity with kernel Fisher discriminant analysis. In Advances in Neural Information Processing Systems 20, pages 609–616, 2008.

Moritz Hardt, Eric Price, and Nati Srebro. Equality of opportunity in supervised learning. In Advances in Neural Information Processing Systems 29 (NIPS 2016), pages 3315–3323, 2016. URL [https://papers.neurips.cc/paper/6374-equality-of-opportunity-in-supervised-learning.](https://papers.neurips.cc/paper/6374-equality-of-opportunity-in-supervised-learning)

Ben Hutchinson and Margaret Mitchell. 50 years of test (un)fairness: Lessons for machine learning. In Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\* 2019), pages 49–58, 2019. doi: 10.1145/3287560.3287600.

Nikola Jovanovic, Mislav Balunovi ´ c, Dimitar Iliev Dimitrov, and Martin Vechev. FARE: Provably ´ fair representation learning with practical certificates. In Proceedings of the 40th International Conference on Machine Learning (ICML 2023), volume 202 of PMLR, pages 15401–15420, 2023. URL [https://proceedings.mlr.press/v202/jovanovic23a.html.](https://proceedings.mlr.press/v202/jovanovic23a.html)

Faisal Kamiran and Toon Calders. Data preprocessing techniques for classification without discrimination. Knowledge and Information Systems, 33(1):1–33, 2012. doi: 10.1007/s10115-011-0463-8.

Michael Kearns, Seth Neel, Aaron Roth, and Zhiwei Steven Wu. Preventing fairness gerrymandering: Auditing and learning for subgroup fairness. In Proceedings of the 35th International Conference on Machine Learning (ICML), volume 80 of Proceedings of Machine Learning Research, pages 2564–2572, 2018. URL [https://proceedings.mlr.press/v80/kearns18a.html.](https://proceedings.mlr.press/v80/kearns18a.html)

Jon Kleinberg, Sendhil Mullainathan, and Manish Raghavan. Inherent trade-offs in the fair determination of risk scores. In 8th Innovations in Theoretical Computer Science Conference (ITCS 2017), volume 67 of LIPIcs, pages 43:1–43:23. Schloss Dagstuhl–Leibniz-Zentrum für Informatik, 2017. doi: 10.4230/LIPIcs.ITCS.2017.43.

Tosca Lechner, Shai Ben-David, Sushant Agarwal, and Nivasini Ananthakrishnan. Impossibility results for fair representations. arXiv preprint arXiv:2107.03483, 2021.

Christos Louizos, Kevin Swersky, Yujia Li, Max Welling, and Richard Zemel. The variational fair autoencoder. In International Conference on Learning Representations (ICLR 2016), 2016. URL [https://iclr.cc/archive/www/2016.html.](https://iclr.cc/archive/www/2016.html)

David Madras, Elliot Creager, Toniann Pitassi, and Richard Zemel. Learning adversarially fair and transferable representations. In Proceedings of the 35th International Conference on Machine Learning (ICML 2018), volume 80 of PMLR, pages 3384–3393, 2018. URL [https://proceedings.mlr.press/v80/madras18a.html.](https://proceedings.mlr.press/v80/madras18a.html)

Aditya Krishna Menon and Robert C. Williamson. The cost of fairness in binary classification. In Proceedings of the 1st Conference on Fairness, Accountability and Transparency (FAT\* 2018), volume 81 of Proceedings of Machine Learning Research, pages 107–118. PMLR, 2018. URL [https://proceedings.mlr.press/v81/menon18a.html.](https://proceedings.mlr.press/v81/menon18a.html)

Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Köpf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. PyTorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems 32 (NeurIPS 2019), pages 8024–8035, 2019. URL [https://papers.nips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library.](https://papers.nips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library)

Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, and Édouard Duchesnay. Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12(85):2825–2830, 2011. URL [https://jmlr.org/papers/v12/pedregosa11a.html.](https://jmlr.org/papers/v12/pedregosa11a.html)

Adrián Pérez-Suay, Valero Laparra, Gonzalo Mateo-García, Jordi Muñoz-Marí, Luis Gómez-Chova, and Gustau Camps-Valls. Fair kernel learning. In Machine Learning and Knowledge Discovery in Databases (ECML-PKDD 2017), Part I, volume 10534 of Lecture Notes in Computer Science, pages 339–355. Springer, 2017. doi: 10.1007/978-3-319-71249-9\_21.

Adrián Pérez-Suay, Paula Gordaliza, Jean-Michel Loubes, Dino Sejdinovic, and Gustau Camps-Valls. Fair kernel regression through cross-covariance operators. Transactions on Machine Learning Research, 2023. URL [https://openreview.net/forum?id=MyQ1e1VQQ3.](https://openreview.net/forum?id=MyQ1e1VQQ3)

Nancy S. Petersen and Melvin R. Novick. An evaluation of some models for culture-fair selection. Journal of Educational Measurement, 13(1):3–29, 1976. doi: 10.1111/j.1745-3984.1976.tb00178. x.

Allan Pinkus. n-Widths in Approximation Theory, volume 7 of Ergebnisse der Mathematik und ihrer Grenzgebiete, 3. Folge. Springer-Verlag, Berlin, 1985. doi: 10.1007/978-3-642-69894-1.

John C. Platt. Probabilities for SV machines. In Alexander J. Smola, Peter L. Bartlett, Bernhard Schölkopf, and Dale Schuurmans, editors, Advances in Large-Margin Classifiers, pages 61–74. MIT Press, Cambridge, MA, 2000. doi: 10.7551/mitpress/1113.003.0008.

Geoff Pleiss, Manish Raghavan, Felix Wu, Jon Kleinberg, and Kilian Q. Weinberger. On fairness and calibration. In Advances in Neural Information Processing Systems 30 (NIPS 2017), pages 5680–5689, 2017. URL [https://papers.neurips.cc/paper/7151-on-fairness-and-calibration.](https://papers.neurips.cc/paper/7151-on-fairness-and-calibration)

Bernhard Schölkopf and Alexander J. Smola. Learning with Kernels: Support Vector Machines, Regularization, Optimization, and Beyond. MIT Press, Cambridge, MA, 2001. ISBN 9780262194754. doi: 10.7551/mitpress/4175.001.0001. URL [https://mitpress.mit.edu/9780262194754/learning-with-kernels/](https://mitpress.mit.edu/9780262194754/learning-with-kernels/).

Bharath K. Sriperumbudur, Arthur Gretton, Kenji Fukumizu, Bernhard Schölkopf, and Gert R. G. Lanckriet. Hilbert space embeddings and metrics on probability measures. Journal of Machine Learning Research, 11(50):1517–1561, 2010. URL [https://jmlr.org/papers/v11/sriperumbudur10a.html](https://jmlr.org/papers/v11/sriperumbudur10a.html).

Ingo Steinwart. On the influence of the kernel on the consistency of support vector machines. Journal of Machine Learning Research, 2:67–93, 2001. URL [https://jmlr.org/papers/v2/steinwart01a.html](https://jmlr.org/papers/v2/steinwart01a.html).

Rush T. Stewart, Benjamin Eva, Shanna Slank, and Reuben Stern. An impossibility theorem for base rate tracking and equalized odds. Analysis, 84(4):778–787, 2024. doi: 10.1093/analys/anae039.

Robert L. Thorndike. Concepts of culture-fairness. Journal of Educational Measurement, 8(2):63–70, 1971. doi: 10.1111/j.1745-3984.1971.tb00907.x.

Hilde Weerts, Miroslav Dudík, Richard Edgar, Adrin Jalali, Roman Lutz, and Michael Madaio. Fairlearn: Assessing and improving fairness of AI systems. Journal of Machine Learning Research, 24(257):1–8, 2023. URL [https://www.jmlr.org/papers/v24/23-0389.html.](https://www.jmlr.org/papers/v24/23-0389.html)

Shaokui Wei, Jiayin Liu, Bing Li, and Hongyuan Zha. Mean parity fair regression in RKHS. In Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS 2023), volume 206 of PMLR, pages 4602–4628, 2023. URL [https://proceedings.mlr.press/v206/wei23a.html](https://proceedings.mlr.press/v206/wei23a.html).

Susan Wei and Marc Niethammer. The fairness–accuracy Pareto front. Statistical Analysis and Data Mining: The ASA Data Science Journal, 15(3):287–302, 2022. doi: 10.1002/sam.11560.

Richard Zemel, Yu Wu, Kevin Swersky, Toniann Pitassi, and Cynthia Dwork. Learning fair representations. In Proceedings of the 30th International Conference on Machine Learning (ICML 2013), volume 28 of PMLR, pages 325–333, 2013. URL [https://proceedings.mlr.press/v28/zemel13.html](https://proceedings.mlr.press/v28/zemel13.html).

Han Zhao and Geoffrey J. Gordon. Inherent tradeoffs in learning fair representations. Journal of Machine Learning Research, 23(57):1–26, 2022. URL [https://www.jmlr.org/papers/v23/21-1427.html](https://www.jmlr.org/papers/v23/21-1427.html).

## A Kernels in Brief

This appendix explains the kernel tools of Section 2.2 for readers who are new to them; Schölkopf and Smola [2001] and Gretton et al. [2012] give full treatments.

**Feature map and reproducing property.** A kernel $k ( x , x ^ { \prime } )$ measures how similar two individuals are. The Gaussian kernel $k(x,x^{\prime}) = \exp(-\|x - x^{\prime}\|^2 / (2\sigma^2))$ , for example, is close to 1 when x and $x ^ { \prime }$ are close and decays to 0 as they move apart. $\mathbf { A }$ positive-definite kernel is an inner product between features, $k ( x , x ^ { \prime } )   =   \langle \phi ( x ) ,   \check { \phi } ( x ^ { \prime } ) \rangle _ { \mathcal { H } }$ , where the feature map $\phi$ takes values in a Hilbert space $\mathcal { H } ,$ the RKHS. The elements of $\dot { \mathcal { H } }$ are functions on $\mathcal { X } ,$ , and evaluating one is again an inner product, $f ( x ) = \langle f ,   \phi ( x ) \rangle _ { \mathcal { H } }$ . This reproducing property makes every test function $f \in \bar { \mathcal { H } }$ a vector in the same space as the features. For the Gaussian kernel, H is infinite-dimensional, and its functions approximate every continuous function on a compact set.

**Mean embeddings and characteristic kernels.** Averaging the features over a distribution $P$ gives its mean embedding $\mu _ { P }   =   \mathbb { E } _ { P } [ \phi ( X ) ]$ , a single vector that represents $P ,$ and the expectation of any $f \in \mathcal { H } \mathrm { i s } \mathbb { E } _ { P } [ f ( X ) ] = \langle f , \hat { \mu _ { P } } \rangle _ { \mathcal { H } }$ . How much of $P$ the mean embedding records depends on the kernel. For the linear kernel $k ( x , x ^ { \prime } ) = x ^ { \top } x ^ { \prime } ,   \phi ( x ) = x$ , and $\mu _ { P }$ is the ordinary mean, which many distributions share. A kernel is characteristic when the mean embedding records the whole distribution: $\mu _ { P }   =   \mu _ { Q }$ only if $P   =   Q$ The Gaussian, Laplace and Matérn kernels on $\mathbb { R } ^ { d }$ are characteristic. With a characteristic kernel, the difference $\delta = \mu _ { a } - \mu _ { b }$ is zero exactly when the groups’ distributions are equal.

**MMD and the witness.** The MMD is the length of this difference, $\operatorname { M M D } ( P , Q ) = \| \mu _ { P } - \mu _ { Q } \| _ { \mathcal { H } }$ By the Cauchy–Schwarz inequality, it is the largest difference in expectation that a test function with $\| \dot { f } \| _ { \mathcal { H } } \leq 1$ can detect, and the witness, the unit vector along $\mu _ { P } - \mu _ { Q }$ , detects it. The MMD can be estimated from kernel evaluations alone. The unbiased estimate of $\dot { \mathrm { M } } \mathrm { M } \mathrm { D } ^ { 2 } ( P , Q )$ averages $k$ over pairs of distinct points within each sample, adds the two averages, and subtracts twice the average over pairs drawn across the two samples [Gretton et al., 2012].

**Covariance operator.** For a distribution $Q ,$ the covariance operator $\Sigma   =   \mathbb { E } _ { Q } [ ( \phi ( X ) - \mu _ { Q } ) \otimes$ $( \phi ( X ) - \mu _ { Q } ) ]$ , with $\left( f \otimes f ^ { \prime } \right) v : = \langle f ^ { \prime } ,   v \rangle _ { \mathcal { H } }   \dot { f } ,$ generalizes the covariance matrix: for a test function $\stackrel { \frown } { v } \in \mathcal { H } , \: \langle v , \stackrel { \frown } { \Sigma } v \rangle _ { \mathcal { H } }$ is the variance of $\dot { v ( X ) }$ under $Q .$ For a bounded kernel, Σ has eigenvalues $\lambda _ { 1 } \geq \lambda _ { 2 } \geq \cdots \geq 0$ with a finite sum, and orthonormal eigenvectors $e _ { 1 } , e _ { 2 } , \ldots$ Among unit test functions orthogonal to $e _ { 1 } , \ldots , e _ { j - 1 }$ , the eigenvector $e _ { j }$ has the largest variance, $\lambda _ { j }$ . Since the eigenvalues have a finite sum, they decay, and a few directions carry most of the variation. On n samples, they are the eigenvalues of the centered kernel matrix divided by $n ,$ as in kernel principal component analysis [Schölkopf and Smola, 2001].

## B Proofs for Section 3

This appendix proves the results of Section 3. Throughout, k is a bounded measurable kernel with separable RKHS H, so that mean embeddings and covariance operators exist, and $\kappa ^ { 2 } : = \operatorname { s u p } _ { x } k ( x , x )$

## B.1 Groups That Satisfy a Checklist yet Differ

Theorem 3.1 assumes that the groups differ. The lemma below shows that, for every finite checklist, there are two groups that satisfy it yet differ, by an amount we can choose. It reweights one group by a function that every criterion misses: m criteria and the total probability impose only $m + 1$ conditions, so a reweighting with $m + 2$ free values exists.

**Lemma B.1** (Realizability). Let k be a bounded characteristic kernel on a separable metric space $\mathcal { X } ,$ and let $P$ be a distribution on X whose support contains infinitely many points. For every finite checklist $v _ { 1 } , \ldots , v _ { m } \in \mathcal { H } ,$ , there is $\gamma _ { \mathrm { m a x } }   >   0$ such that, for every $\gamma   \in   ( 0 , \gamma _ { \mathrm { m a x } } ]$ , there are group distributions $P _ { a }   =   P$ and $P _ { b } \neq P _ { a }$ that satisfy every criterion, $\langle v _ { i } ,   \delta \rangle _ { \mathcal { H } }   =   0 ,$ , and have $\mathrm { M M D } ( P _ { a } , P _ { b } ) = \gamma$ . The distribution $P _ { b }$ has a bounded, nonnegative density with respect to $P .$

Proof. The criteria are bounded functions, since $| v _ { i } ( x ) | = | \langle v _ { i } , \thinspace \phi ( x ) \rangle _ { \mathcal { H } } | \leq \kappa \| v _ { i } \| _ { \mathcal { H } }$

A reweighting that every criterion misses. Choose $m { + } 2$ distinct points in the support of $P ,$ and disjoint open balls $A _ { 1 } , \ldots , A _ { m + 2 }$ around them; each ball has $P ( A _ { j } ) \stackrel { \_ } { > } 0 .$ A step function $\begin{array} { r } { h = \sum _ { j } \tilde { c _ { j } } \mathbf { 1 } _ { A _ { j } } } \end{array}$ must satisfy $\begin{array} { r } { \int h   d P = 0 } \end{array}$ and $\begin{array} { r } { \int v _ { i }   h   d P = 0 \; \mathrm { f o r } \; i = 1 , \ldots , m } \end{array}$ . These are $m + 1$ homogeneous linear equations in the $m + 2$ unknowns $c _ { j } ,$ , so they have a nonzero solution.

The reweighted groups satisfy every criterion. For $0   <   t   \leq   1 / \| h \| _ { \infty } ,$ , let $P _ { a } : = P$ and $d P _ { b } : =$ $( 1 + t h )   \tilde { d P }$ . Since ${ \dot { 1 } } + t h   { \dot { \geq } }   0$ and $\begin{array} { r } { \int h   d P   =   0 ,   P _ { b } } \end{array}$ is a probability distribution, and $P _ { b } \neq P _ { a }$ because $h \neq 0$ on a set of positive probability. The difference between the groups is $\delta = - t   g _ { h }$ with $\textstyle g _ { h } : = \int \phi \mathop { \dot { h } } \mathop { } \mathopen { d } P , \operatorname { s o } \left\langle { v _ { i } , \mathop { \dot { \delta \rangle _ { \mathcal { H } } } } } \right. = - t \mathop { \dot { \int } } v _ { i } \mathop { \dot { h } } \mathop { } \mathopen { d } P = 0$ for every i.

The difference is nonzero and can have any size up $t o ~ \gamma _ { \mathrm { m a x } } .$ . Write $h = h ^ { + } - h ^ { - }$ for its positive and negative parts. Since $\begin{array} { r } { \int h   d P = 0 } \end{array}$ , both parts have the same mass $c _ { 0 } > 0 ,$ so $Q ^ { \pm } : = c _ { 0 } ^ { - 1 } h ^ { \pm }   d P$ are probability distributions. They live on disjoint sets, so they differ, and since k is characteristic, $g _ { h } = c _ { 0 } \left( \mu _ { Q ^ { + } } - \mu _ { Q ^ { - } } \right) \neq 0$ Hence $\operatorname { M M D } ( \check { P } _ { a } , P _ { b } ) { = } t \| g _ { h } \| _ { \mathcal { H } } ^ { \cdot }$ takes every value in $( 0 , \gamma _ { \mathrm { m a x } } ]$ as t ranges over $[ 0 , 1 / \| \dot { h } \| _ { \infty } ]$ , with $\gamma _ { \operatorname* { m a x } } : = \| g _ { h } \| _ { \mathcal { H } } / \| h \| _ { \infty }$ □

**Scope of the lemma.** The kernel enters only to show that the groups differ in MMD; the criteria need only be bounded. The lemma therefore also holds for test functions outside H, such as a classifier’s decisions or the threshold indicators $\mathbf { 1 } [ s > t ]$ of a score, and within an outcome class, by reweighting the distribution of X given $Y = y$ in one group. Applied to a score that takes infinitely many values, it shows that finitely many thresholds certify neither independence (C1) nor separation (C2) (Section 4.1). The assumption of infinite support cannot be dropped. If $P$ takes only d values, $d - 1$ criteria that, together with the constant function, span all functions on these values certify $P _ { a } = P _ { b }$ among distributions on them. Likewise, a kernel with a D-dimensional feature map, such as the linear kernel on $\mathbb { R } ^ { D }$ , is not characteristic when X has more than $D   +   1$ points. Then D criteria that span its directions certify only that D expectations agree: the lemma, applied to these D coordinates, gives groups that agree on all of them yet differ.

**What a checklist certifies.** Certifying a class of criteria differs from certifying that the groups have equal distributions. A finite-dimensional class is certified by criteria that span it; the d averages of the input features, for example, certify every criterion that is linear in the features. Equal distributions cannot be certified by finitely many criteria when the data take infinitely many values, and this is what the Pokémon theorem concerns (Section 8). Section E.7 measures both on the three datasets. The witness of Theorem 3.1 shows that the groups’ distributions differ; whether the difference matters for a particular decision depends on the application.

## B.2 Proof of Theorem 3.2 and Corollary 3.3

The proof computes the residual left by the leading eigendirections, then shows that no other m criteria leave less. For a bounded kernel and separable H, Σ is positive and trace-class. Its eigenvectors $e _ { j }$ with positive eigenvalues span the closure of its range, which contains the ellipsoid $B _ { r } ( R )$ . If Σ has rank at most $m ,$ then $\lambda _ { m + 1 } = 0$ , and criteria that span its range force $\delta = 0$ , so both sides of (8) vanish. Otherwise $\lambda _ { m + 1 } > 0$

Upper bound. Let $V _ { m } : = \operatorname { s p a n } \{ e _ { 1 } , \ldots , e _ { m } \}$ , and let $\delta = \Sigma ^ { r } u \in B _ { r } ( R )$ satisfy every criterion in $V _ { m }$ . With $u _ { j } : = \langle u ,   e _ { j } \rangle _ { \mathcal { H } } ,$ the criteria give $\langle e _ { j } ,   \delta \rangle _ { \mathcal { H } } = \lambda _ { j } ^ { r } u _ { j } = 0$ for $j \leq m$ , so

$$
\| \delta \| _ { \mathcal { H } } ^ { 2 } \; = \; \sum _ { j > m } \lambda _ { j } ^ { 2 r } u _ { j } ^ { 2 } \; \leq \; \lambda _ { m + 1 } ^ { 2 r } \| u \| _ { \mathcal { H } } ^ { 2 } \; \leq \; R ^ { 2 } \lambda _ { m + 1 } ^ { 2 r } ,
$$

with equality at $\delta = R \lambda _ { m + 1 } ^ { r } e _ { m + 1 }$

Lower bound. Let V be any subspace with dim $V \leq m$ . The span of $e _ { 1 } , \ldots , e _ { m + 1 }$ has dimension $m + 1$ , so it contains a unit vector $\textstyle w = \sum _ { j \leq m + 1 } w _ { j } e _ { j }$ orthogonal to V . The vector $\delta ^ { \star } : = R \lambda _ { m + 1 } ^ { r } w$ satisfies every criterion in V and has norm $R \lambda _ { m + 1 } ^ { r }$ . It lies in $B _ { r } ( R )$ , since $\delta ^ { \star }   =   \Sigma ^ { r } u$ with $u =$ $R \textstyle \sum _ { j \leq m + 1 } \dot { w } _ { j } ( \lambda _ { m + 1 } / \lambda _ { j } ) ^ { r } e _ { j }$ , and

$$
\| u \| _ { \mathcal { H } } ^ { 2 } \; = \; R ^ { 2 } \sum _ { j \leq m + 1 } w _ { j } ^ { 2 } \Big ( \frac { \lambda _ { m + 1 } } { \lambda _ { j } } \Big ) ^ { 2 r } \; \leq \; R ^ { 2 } .
$$

The two bounds prove (8). Dropping the requirement $\delta \perp V$ and measuring the part of δ orthogonal to V gives the same value, which is the Kolmogorov m-width of the ellipsoid [Pinkus, 1985]. Under $\tilde { ( \mathbf { A 2 } ) , \lambda _ { m + 1 } ^ { r } } \asymp ( m + 1 ) ^ { - \alpha r } \asymp m ^ { - \alpha r }$ , which proves Corollary 3.3.

## B.3 When the Source Condition Holds

The source condition **(A1)** limits how much of the difference between the groups can lie in directions of small variance. With $r = 1 / 2$ , it holds for every pair of groups, with a radius set by how different they are. Let $h : = d P _ { a } / d Q - \dot { d P _ { b } } / d Q$ be the difference between the groups’ densities with respect to their average $\begin{array} { r } { Q = \frac { 1 } { 2 } ( P _ { a } + P _ { b } ) } \end{array}$ . Each density lies between 0 and 2, because $\textstyle Q \geq { \frac { 1 } { 2 } } P _ { g } , { \mathrm { s o } } \left| h \right| \stackrel { \cdot } { \leq } 2$ Proposition B.2 (The source condition holds with $r = 1 / 2 )$ . The difference between the groups is $\delta = \Sigma ^ { 1 / 2 } u$ with $\| u \| _ { \mathcal { H } } \leq \| h \| _ { L ^ { 2 } ( Q ) }$ , and

$$
\| h \| _ { L ^ { 2 } ( Q ) } ^ { 2 } \; = \; 2 \int \frac { ( d P _ { a } - d P _ { b } ) ^ { 2 } } { d ( P _ { a } + P _ { b } ) } \; \leq \; 4 \operatorname { T V } ( P _ { a } , P _ { b } ) \; \leq \; 4 ,
$$

where TV is the total variation distance. Hence **(A1)** holds with $r = 1 / 2$ and $R = 2 ,$ = 2 for every pair of groups.

Proof. Define Γg $: = \mathbb { E } _ { Q } [ g ( X ) \left( \phi ( X ) - \mu _ { Q } \right) ]$ for $g \in L ^ { 2 } ( Q )$ . Its adjoint is $\Gamma ^ { * } v = \langle v ,   \phi ( \cdot ) - \mu _ { Q } \rangle _ { \mathcal { H } }$ so $\Gamma \mathring { \Gamma } ^ { * }   =   \Sigma$ . Since $\mathbb { E } _ { Q } [ h ] = 0 , \; \delta = \mathbb { E } _ { Q } [ h ( X )   \phi ( X ) ]$ = Γh. The polar decomposition gives $\Gamma = \Sigma ^ { 1 / 2 } W$ with $\| W \| \leq 1$ , so $\delta = \Sigma ^ { 1 / 2 } u$ with $u = W h$ and $\| u \| _ { \mathcal { H } } \leq \| h \| _ { L ^ { 2 } ( Q ) }$ . The identity for $\| h \| _ { L ^ { 2 } ( Q ) } ^ { 2 }$ follows from $d Q = { \textstyle { \frac { 1 } { 2 } } } d ( P _ { a } + P _ { b } )$ , and $| h | \leq 2$ gives $\begin{array} { r } { \| h \| _ { L ^ { 2 } ( Q ) } ^ { 2 } \leq 2   \widehat { \mathbb { E } _ { Q } } | h | = 2 \int | d P _ { a } - } \end{array}$ $\left| d P _ { b } \right| = \overset { \leftrightarrow } { 4 } \operatorname { T V } ( P _ { a } , P _ { b } )$ □

For a characteristic kernel, the radius is exact, $\| \Sigma ^ { - 1 / 2 } \delta \| _ { \mathcal { H } } = \| h \| _ { L ^ { 2 } ( Q ) }$ [Harchaoui et al., 2008], so no smaller radius works for $r = 1 / 2$

**When the worst case is attained.** Theorem 3.2 takes the worst case over every vector in the ellipsoid $B _ { r } ( R )$ , and not every such vector is a difference between two distributions. For the best m criteria, a pair of distributions attains the worst case when the eigenfunctions are bounded. Let $\psi _ { j } : = \langle \phi ( \cdot ) - \mu _ { Q } ,   e _ { j } \rangle _ { \mathcal { H } } / \lambda _ { j } ^ { 1 / 2 }$ . These functions have mean zero and are orthonormal in $L ^ { 2 } ( Q )$ Suppose $| \psi _ { m + 1 } | \leq M$ . Then $P _ { a } ^ { ^ { ^ { \prime } } } : = \left( 1   +   \psi _ { m + 1 } / M \right) Q$ and $P _ { b } : = \left( 1   -   \psi _ { m + 1 } / M \right) Q$ are distributions whose average is $Q ,$ , so their pooled covariance is Σ. Their difference is $\delta = ( 2 / M )   \Gamma \psi _ { m + 1 } =$ $\left( 2 / M \right) \lambda _ { m + 1 } ^ { 1 / 2 } e _ { m + 1 }$ . It satisfies the criteria $e _ { 1 } , \ldots , e _ { m }$ , and its residual unfairness $\left( 2 / M \right) \lambda _ { m + 1 } ^ { 1 / 2 }$ equals the worst case of Theorem 3.2 over $B _ { 1 / 2 } ( R )$ with $R = 2 / M$ . Since $\psi _ { m + 1 }$ has unit norm in $L ^ { 2 } ( Q ) ,   M \geq 1$ , so this radius is at most the radius 2 of Proposition B.2. Without a bound on the eigenfunctions, no pair of distributions need attain the worst case over the ellipsoid.

## B.4 Inexact Criteria

When criteria hold only up to a tolerance, $\left| \langle v _ { i } , \thinspace \delta \rangle _ { \mathcal { H } } \right| \thinspace \leq \thinspace \varepsilon ,$ , they bound only the part $P _ { V } \delta$ of the difference that the checklist sees. Pythagoras gives $\| P _ { V ^ { \perp } } \delta \| _ { \mathcal { H } } ^ { 2 } = \mathrm { M M D } ^ { 2 } ( P _ { a } , P _ { b } ) - \| P _ { V } \delta \| _ { \mathcal { H } } ^ { 2 }$ , which is (9). For orthonormal criteria, $\begin{array} { r } { \widetilde { \| P _ { V } \delta \| _ { \mathcal { H } } ^ { 2 } } \; = \; \sum _ { i = 1 } ^ { m } \langle v _ { i } , \overset { \cdot \cdot \cdot } { \delta } \rangle _ { \mathcal { H } } ^ { 2 } \; \leq \; m \varepsilon ^ { 2 } } \end{array}$ . For criteria that are not orthonormal, let $K _ { i j } : = \langle v _ { i } ,   v _ { j } \rangle _ { \mathcal { H } }$ be their Gram matrix and $z _ { i } : = \langle v _ { i } ,   \delta \rangle _ { \mathcal { H } }$ their readings. Then $\| P _ { V } \delta \| _ { \mathcal { H } } ^ { 2 } = z ^ { \top } K ^ { \dagger } z$ , where $K ^ { \dagger }$ is the Moore–Penrose pseudoinverse, so $\| P _ { V } \delta \| _ { \mathcal { H } } \leq \varepsilon \sqrt { m / \lambda _ { \operatorname* { m i n } } ^ { + } ( K ) }$ where $\lambda _ { \operatorname* { m i n } } ^ { + } ( K )$ is the smallest positive eigenvalue of $K .$ Whenever the residual is nonzero, the unit vector $\widetilde { P _ { V ^ { \perp } } } \delta / \| P _ { V ^ { \perp } } \delta \| _ { \mathcal { H } }$ is a criterion orthogonal to the checklist, and it detects a difference of $\| P _ { V ^ { \perp } } \delta \| _ { \mathcal { H } }$ between the groups.

## B.5 Criteria in Different Distributions

Section 3.3 applies the Pokémon theorem to criteria that compare distributions other than that of X. Each criterion compares the expectation of a test function between the groups under one of three distributions. By the reproducing property, each comparison is an inner product with the difference between the groups’ mean embeddings of that distribution.

**The distributions of** X **and of** X **given** Y . Demographic parity compares $\mathbb { E } [ c ( X )   \mid   G   =   g ]$ between the groups, with $c(x) = \mathbf{1}[\tilde{f}(x) = 1]$ . Equal error rates compare $\mathbb { E } [ c ( X ) \mid Y = y , G = g ]$ with the same $c ;$ the true-positive rate for $y \; = \; 1$ and the false-positive rate for $y \; = \; 0$ . For $c = \langle v ,   \phi ( \cdot ) \rangle _ { \mathcal { H } }$ , the comparisons are $\langle v ,   \delta \rangle _ { \mathcal { H } }$ and $\langle v ,   \delta _ { y } \rangle _ { \mathcal { H } } ,$ , with $\delta _ { y }$ from (5).

**The joint distribution of** $( X , Y )$ . Calibration involves the outcome itself, so it needs a kernel on pairs $( x , y )$ . We use $k ( ( x , y ) , ( x ^ { \prime } , y ^ { \prime } ) ) : = k ( x , x ^ { \prime } )   { \bf 1 } [ y = y ^ { \prime } ]$ . Its feature map is $\psi ( x , y ) : = \phi ( x ) { \otimes } e _ { y } ,$ with $e _ { 0 } , e _ { 1 }$ the standard basis of $\mathbb { R } ^ { 2 } ,$ and its RKHS consists of the functions $f ( x , y ) = f _ { y } ( x )$ with $f _ { 0 } , f _ { 1 } \in \mathcal { H }$ . Write $\nu _ { g } : = \mathbb { E } [ \psi ( X , Y ) \mid G = g ]$ for the mean embedding of group $g ^ { \prime } \mathbf { s }$ joint distribution. Its two parts are Pr $[ Y   =   y   \mid   G   =   g ]   \mu _ { y , g }$ for $y = 0 , 1$ , the embeddings of the distribution of X jointly with $Y = y .$ . If k is injective on finite signed measures, as the Gaussian, Laplace and Matérn kernels are, each part determines that distribution, so the kernel on pairs is characteristic.

Calibration of a score $S   =   s ( X )$ within group $g ,   \mathbb { E } [ Y   \mid   S , G   =   g ]   =   S$ , holds if and only if $\mathbb { E } [ c _ { h } ( X , Y ) | G = g ] = 0$ for every bounded function h, where $c _ { h } ( \dot { x } , y )   : =   \left( y   -   s ( x ) \right) h ( s ( x ) )$ since $\big [ \mathbb { E } [ \widehat { c } _ { h } ( \widehat { X } , Y ) \mid \widehat { G } = g ] = \mathbb { E } [ \left( \mathbb { E } [ \dot { Y } \mid S , G = g ] - S \right) h ( S ) \mid G = \dot { g } ]$ . It suffices to check h in any class that is dense in $L ^ { 2 }$ of the distribution of S in group g. When $x \mapsto \left( y - s ( x ) \right) h ( s ( x ) )$ lies in H for $y = 0 , 1$ , the test function $c _ { h }$ lies in the RKHS on pairs, and $\mathbb { E } [ c _ { h } ( X , Y ) \mid \widetilde { G } = g ] = \langle c _ { h } , \nu _ { g } \rangle$ Calibration within both groups then gives $\langle c _ { h } ,   \nu _ { a } - \nu _ { b } \rangle = 0$ for every such h. Calibration is therefore a family of criteria in the joint distribution, and the Pokémon theorem applies to it with $\nu _ { a } - \nu _ { b }$ in place of $\delta .$ Its member $h \equiv 1$ says that each group’s average score equals its base rate. Section B.6 shows that this family, although infinite, certifies nothing beyond the score.

## B.6 Infinitely Many Criteria

Satisfying every criterion in a family $C \subset \mathcal { H }$ makes $\delta$ orthogonal to the closed span of C. If this span is all of H, then $\delta   =   0$ , and for a characteristic kernel $P _ { a }   =   P _ { b } { : }$ a dense family certifies. If instead some eigenvector $e _ { j }$ of the covariance operator of a distribution $Q$ is orthogonal to every criterion in ${ \bar { C } } ,$ the family certifies nothing, however many criteria it contains. With $\psi _ { j }$ as in Section B.3, $| \psi _ { j } | \leq 2 \kappa / \lambda _ { j } ^ { 1 / 2 }$ , so for $0 < t \leq \lambda _ { j } ^ { 1 / 2 } / ( 2 \kappa )$ the distributions $P _ { a } : = \left( 1 + t   \psi _ { j } \right) Q$ and $P _ { b } : = \left( 1 - t   \psi _ { j } \right) Q$ exist. They differ, with $\delta = 2 t \lambda _ { j } ^ { 1 / 2 } e _ { j }$ , and satisfy every criterion in $C$

Density is sufficient for certification but not necessary. For a kernel that is injective on finite signed measures, the family $\{ c \in \mathcal { H } : c ( x _ { 0 } ) = 0 \}$ is not dense, since $\phi ( x _ { 0 } )$ is orthogonal to it, yet it certifies. Satisfying it forces $\delta = t   \phi ( x _ { 0 } )$ for some $t \in \mathbb { R }$ , the mean embedding of t times the point mass at $x _ { 0 }$ . Injectivity then makes $\dot { P _ { a } - P _ { b } }$ equal to t times this point mass, and since both groups have total mass one, $t = 0$

**Calibration.** Calibration of a score $S = s ( X )$ within each group is the family $\mathbb { E } [ \left( Y - S \right) h ( S ) \mid$ $G = g ] = 0$ over bounded functions h (Section B.5). It contains infinitely many criteria, but each depends on the data only through the pair $( S , Y )$ . The proposition below shows that two groups can agree on every such criterion yet have different features.

**Proposition B.3** (Criteria that see only the score and the outcome). Let s be measurable, and let π be a joint distribution $o f ( X , Y )$ under which X carries information beyond $( S , Y ) .$ : some bounded test function c has $\operatorname* { P r } _ { \pi } [ \widehat { c ( X ) } \neq \mathbb { E } _ { \pi } [ c ( X ) \mid S , Y ] ] > 0 .$ . Then there is a joint distribution $\pi ^ { \prime }$ that gives every bounded function $\dot { o f } ( S , Y )$ the same expectation as π, but a different distribution of X.

Proof. Let $\bar { c } ( S , Y )   : =   \mathbb { E } _ { \pi } [ c ( X )   \mid   S , Y ]$ and $h ( x , y )   : =   c ( x )   -   \bar { c } ( s ( x ) , y )$ . Then h is bounded, nonzero on a set of positive probability, and $\mathbb { E } _ { \pi } [ \widehat { h \mid S } , Y ] = \widehat { 0 } .$ . For $0 \stackrel { \cdot } { < } t \leq 1 / \| h \| _ { \infty } ,$ let $d \pi ^ { \prime } : =$ $( 1 + t h )$ dπ, a probability distribution. For every bounded function $\xi \; \mathrm { o f } \; ( S , Y ) \hat { , } \; \hat { \mathbb { E } } _ { \pi ^ { \prime } } [ \xi ( S , Y ) ]   =$ $\dot { \mathbb { E } } _ { \pi } [ \xi ( S , Y ) ] + \dot { t } \thinspace \mathbb { E } _ { \pi } [ \xi ( S , \dot { Y } ) \thinspace \mathbb { E } _ { \pi } [ h \mid S , Y ] ] = \mathbb { E } _ { \pi } [ \dot { \xi } ( S , Y ) ]$

Under $\pi ^ { \prime } ,$ the distribution of X has density $1 + t \left( c ( x ) - T c ( x ) \right)$ with respect to that under π, where $T c ( x ) : = \mathbb { E } _ { \pi } [ \bar { c } ( S , Y ) \mid X = x ]$ . I $\operatorname { I f } T c = c ,$ then $\begin{array} { r } { \hat { \mathbb { E } } _ { \pi } [ c ( X ) ^ { 2 } ] \stackrel { \sim } { = } \mathbb { E } _ { \pi } [ c ( X ) \bar { c } ( S , Y ) ] = \mathbb { E } _ { \pi } [ \bar { c } ( S , Y ) ^ { 2 } ] } \end{array}$ so $\mathbb { E } _ { \pi } [ ( c ( X ) - \bar { c } ( S , \widehat { Y } ) ) ^ { 2 } ]   =   0$ , contrary to the assumption. Hence the two distributions of $X$ differ. □

Taking π and $\pi ^ { \prime }$ as the joint distributions of the two groups, both groups have the same base rate, the same distribution of scores and the same error rates at every threshold. Every calibration criterion takes the same value in both groups, so the score is calibrated in one group exactly when it is calibrated in the other. Yet their features differ, and with a characteristic kernel the Pokémon witness detects the difference.

## C Proofs for Section 4

This appendix proves the results of Section 4. Throughout, $S   \in   [ 0 , 1 ]$ is a score, the kernel on scores is bounded and characteristic, and $\mu _ { g } , \mu _ { y , g } , \delta$ and $\delta _ { y }$ are the mean embeddings of the score’s distributions, as in Section 4.1. For each group $g , \bar { g }$ denotes the other group. Identity (10) also holds with a and b exchanged,

$$
\delta \; = \; p _ { b } \: \delta _ { 1 } + \left( 1 - p _ { b } \right) \delta _ { 0 } + \left( p _ { a } - p _ { b } \right) ( \mu _ { 1 , a } - \mu _ { 0 , a } ) ,\tag{12}
$$

as substituting $\mu _ { y , b } = \mu _ { y , a } - \delta _ { y }$ into $\delta = \mu _ { a } - \mu _ { b }$ shows.

## C.1 Dense Checklists Certify the Three Notions

Section 4.1 states that a dense checklist for each distribution of the score certifies the corresponding notion. Write $P _ { a }$ and $P _ { b }$ for the groups’ distributions of S, and $Q : = { \textstyle { \frac { 1 } { 2 } } } ( P _ { a } + P _ { b } )$

Independence $( C I ) .$ . The difference $P _ { a } - P _ { b }$ has a density with respect to Q that is bounded by 2 in absolute value and integrates to zero. The constant function and the indicators $\mathbf { 1 } [ s   >   t ]$ span the step functions, which are dense in $L ^ { 2 } ( Q )$ . Equal selection rates at every threshold make the density orthogonal in $L ^ { 2 } ( Q )$ to each of these functions, hence to all of $L ^ { 2 } ( Q )$ , so it is zero. The two distributions are equal, and $\bar { \delta } = 0$

Separation (C2). The same argument within each outcome class shows that equal error rates at every threshold give $\delta _ { 0 } = \delta _ { 1 } = 0$

Sufficiency (C3). For every bounded h, $\mathbb { E } [ \left( Y \: - \: f ( S ) \right) h ( S ) \; \mid \; G \: = \: g ] \: = \: \mathbb { E } [ \left( \mathbb { E } [ Y \; \mid \; S , G \: = \right.$ $\left[ g \right] \ddot{-} f(S) \dot{)}   h(S) \mid G = g \}$ . This vanishes for every h if and only if E $[ Y \mid { \hat { S } } , G = { \hat { g } } ] = f ( { \dot { S } } )$ almost surely.

## C.2 Proofs of Theorems 4.1 and 4.2

**Averages of the score.** Parts (ii) and (iii) of Theorem 4.1 and Theorem 4.2 use only averages of the score. Write $\bar { S } _ { y , g } : = \mathbb { E } [ S \mid Y = y , G = g ]$ for the average score in outcome class y of group g. Its distances from a perfect score, $\operatorname { F N R } _ { g } : = 1 - \bar { S } _ { 1 , g }$ and $\operatorname { F P R } _ { g } : = \bar { S } _ { 0 , g } ,$ are the score’s error rates; for a binary decision they are the usual false-negative and false-positive rates. Let $d _ { y } : = \bar { S } _ { y , a } - \bar { S } _ { y , b }$ be the difference between the groups’ average scores in class y, and $\beta _ { g } : = p _ { g } - \mathbb { E } [ S \mid G \stackrel { \circ } { = } g ]$ the gap between group $g ^ { \prime } \mathbf { s }$ base rate and its average score. Calibration within group g gives $\beta _ { g } = 0$

The law of total expectation gives $p _ { g } - \beta _ { g } = \mathbb { E } [ S \mid G = g ] = p _ { g }   \bar { S } _ { 1 , g } + ( 1 - p _ { g } )   \bar { S } _ { 0 , g }$ for each group. For $g = a$ , substitute $\bar { S } _ { y , b } = \bar { S } _ { y , a } \stackrel { \cdot } { - } d _ { y }$ into the equation for b and subtract it from the equation for a. This gives $( p _ { a } - p _ { b } ) ( \bar { S } _ { 1 , a } - \bar { S } _ { 0 , a } ) + p _ { b } \mathop { d _ { 1 } } + ( 1 - p _ { b } ) \mathop { d _ { 0 } } = ( p _ { a } - p _ { b } ) - ( \beta _ { a } - \beta _ { b } )$ , and since $\bar { S } _ { 1 , a } - \bar { S } _ { 0 , a } = 1 - \mathrm { F N R } _ { a } - \mathrm { F P R } _ { a }$

$$
\left( p _ { a } - p _ { b } \right) \left( \operatorname { F N R } _ { g } + \operatorname { F P R } _ { g } \right) \; = \; \left( \beta _ { a } - \beta _ { b } \right) + p _ { \bar { g } }   d _ { 1 } + \left( 1 - p _ { \bar { g } } \right) d _ { 0 } .\tag{13}
$$

The case $g = b$ is symmetric.

**Proof of Theorem 4.1.** (i) Independence and separation give $\delta   =   \delta _ { 0 }   =   \delta _ { 1 }   =   0 ,$ , so (10) leaves $\left( p _ { a } - p _ { b } \right) \omega = 0$ , and $\mu _ { 1 , b } = \mu _ { 0 , b } .$ Since the kernel is characteristic, S has the same distribution in the two outcome classes of group b. By separation, the same holds in group a, so the four distributions of S given Y and G are equal. The distribution of S given $Y = y$ mixes those of the two groups, so it is the same for $y = 0$ and $y = 1$ , and S is independent of Y .

(ii) Let $T : = f ( S ) \in [ 0 , 1 ]$ . Sufficiency gives $\mathbb { E } [ Y \mid T , G = g ] = \mathbb { E } [ \mathbb { E } [ Y \mid S , G = g ] \mid T , G = g ] =$ $T ,$ so T is calibrated within each group, and $\dot { \beta _ { a } } = \dot { \beta } _ { b } = 0$ for T. Separation of S implies separation of T, a function of S, so $d _ { 0 } = \tilde { d _ { 1 } } = \tilde { 0 }$ for T. Then (13) for T gives $\mathrm { F N R } _ { g } + \mathrm { F P \dot { R } } _ { g } = 0$ in each group. Both terms are nonnegative, so $\mathbb { E } [ 1 - T \mid Y = 1 , G = g ] \stackrel { \circ } { = } 0$ and $\mathbb { E } [ \mathring { T } \mid Y = \mathring { 0 } , G = g ] = 0$ and since $T \in [ 0 , 1 ] , T = Y$ almost surely. A calibrated score has $f ( s ) = s ,$ so $S = Y$

(iii) Sufficiency gives $\mathbb { E } [ f ( S )   |   G   =   g ]   =   \mathbb { E } [ Y   |   G   =   g ]   =   p _ { g }$ , and independence makes these averages equal, so $p _ { a } = p _ { b }$ □

**Proof of Theorem** $4 . 2 ,$ **and the version of Stewart et al. [2024].** KMR assume calibration within each group, so $\beta _ { a } = \beta _ { b } = 0$ , and equal average scores within each outcome class, so $d _ { 0 } = d _ { 1 } = 0$ Then (13) gives $\mathrm { F N R } _ { g } + \mathrm { F P R } _ { g }   =   0$ , and $\bar { S } = Y$ almost surely as in (ii). The proof uses only $\beta _ { a } = \beta _ { b } ,$ so it also proves the theorem of Stewart et al. [2024], who replace calibration by equal gaps between average score and base rate in the two groups. □

**Relation to the original statements.** Kleinberg et al. [2017] state their theorem for binned, possibly randomized scores, and conclude that the instance admits perfect prediction; their proof shows that the score itself is perfect. In Barocas et al. [2023], (i) and (iii) of Theorem 4.1 are Propositions 3 and 2. Their Proposition 4 states that separation and sufficiency cannot both hold when every event of $( G , S , Y )$ has positive probability, an assumption that excludes perfect scores; (ii) shows that the perfect score is the only exception.

**Equal error rates and equal predictive values.** For a binary decision $\hat { Y }$ that is positive with positive probability, separation means common true- and false-positive rates TPR and FPR in both groups. Equal positive predictive value means $\mathbb { E } [ \left( Y   -   \mathrm { P P V } \right) \hat { Y }   \mid   G   =   g ]   =   0$ in both groups, a criterion linear in the distribution. Since $\mathbb { E } [ Y \hat { Y }   \mid   G   =   g ]   =   p _ { g }$ TPR and $\mathbb { E } [ \hat { Y }   \mid   G   =   g ]   =$ $p _ { g }   \mathrm { T P R }   +   \left( 1 - p _ { g } \right)$ FPR, it reads $\begin{array} { r } { \frac { p _ { g } } { 1 - p _ { g } } \operatorname { T P R } \dot { ( 1 - \mathrm { P P V } ) } = \dot { \mathrm { F P R } } \dot { \mathrm { P P V } } } \end{array}$ . The right side is the same in both groups, so when $p _ { a } \neq p _ { b }$ , TPR $\mathring{(}1 -  PPV  ) = 0;$ either $\mathrm { T P R } = 0 .$ , or $\mathrm { P P V } = 1$ and $\mathrm { F P R } = 0$ This is the result of Chouldechova [2017]: unless a decision has no true positives or no false positives, equal error rates and equal predictive values are incompatible when base rates differ.

## C.3 Approximate Impossibilities

When the criteria hold only up to tolerances, the conclusions of Theorem 4.1 hold approximately, with an error proportional to the tolerances. The gaps $\beta _ { g }$ and $d _ { y }$ measure how far calibration and equal class averages are from holding, and $\| \delta \| _ { \mathcal { H } }$ and $\| \bar { \delta _ { y } } \| _ { \mathcal { H } }$ how far independence and separation are.

**Theorem C.1** (Approximate impossibilities). Let $S \in [ 0 , 1 ]$ , use any bounded kernel on scores for (i), and suppose $p _ { a } \neq p _ { b }$ . For each group g:

(i) Independence and separation: $\begin{array} { r } { | p _ { a }   -   p _ { b } |   \cdot   \| \mu _ { 1 , g }   -   \mu _ { 0 , g } \| _ { \mathcal { H } } \leq \| \delta \| _ { \mathcal { H } }   +   p _ { \bar { g } }   \| \delta _ { 1 } \| _ { \mathcal { H } }   +   ( 1   -   p _ { \bar { g } } )   \| \delta _ { 0 } \| _ { \mathcal { H } } . } \end{array}$

(ii) Separation and calibration: $| p _ { a } - p _ { b } |   \cdot   \mathbb { E } \big [ | S   -   Y | \big | G = g \big ] \leq | \beta _ { a }   -   \beta _ { b } |   +   p _ { \bar { g } }   | d _ { 1 } |   +   ( 1   -   p _ { \bar { g } } )   | d _ { 0 } | .$

(iii) Independence and calibration: $| p _ { a } - p _ { b } | \leq | \mathbb { E } [ S \mid G = a ] - \mathbb { E } [ S \mid G = b ] | + | \beta _ { a } - \beta _ { b } | .$

Proof. (i) Take norms in (10) for $g = b$ and in (12) for $g = a$ . (ii) Take absolute values in (13), and use $\hat { \mathbb { E } } [ | S - Y | \mid G = g ] = p _ { g } \operatorname { F N R } _ { g } + ( 1 - p _ { g } ) \operatorname { F P R } _ { g } \hat { \leq } \operatorname { F N R } _ { g } + \operatorname { F P R } _ { g }$ . (iii) The definition of $\beta _ { g }$ gives $\overset { \sim } { p _ { a } } - p _ { b } \overset { \sim } { = } ( \mathbb { E } [ S \mid G = a ] - \mathbb { E } [ S \mid G = \overset { \sim } { b } ] ) + ( \ddot { \beta } _ { a } - \beta _ { b } )$ 口

With all tolerances zero, these give Theorem 4.1(i), and (ii) and (iii) for a calibrated score. If each group’s average score is within η of its base rate, then $| \beta _ { a } - \beta _ { b } | \leq 2 \eta$ . By Markov’s inequality, (ii) also bounds the tail, $\operatorname* { P r } [ | S - Y | > t \mid G = g ] \leq ( | \beta _ { a } - \beta _ { b } | + p _ { \bar { g } } | d _ { 1 } | + ( 1 - p _ { \bar { g } } ) | d _ { 0 } | ) / ( | p _ { a } - p _ { b } | \thinspace t )$ Approximate forms of KMR appear in Kleinberg et al. [2017, Theorem 1.2] and Pleiss et al. [2017, Theorem 9], with multiplicative tolerances; (ii) is linear in the tolerances. Part (iii) appears in the proof of Theorem 8 of Zhao and Gordon [2022] for a binary classifier, and part (i) sharpens Theorem 6.1 for a score.

## C.4 Impossibilities with the Best m Criteria

A score that satisfies only the best m criteria of a notion satisfies that notion up to a tolerance, and Theorem 3.2 bounds the tolerance. To make the bound explicit, we need a kernel on scores whose covariance operators have a bounded trace and which measures average scores. The kernel min $( s , s ^ { \prime } )$ has both properties.

**The kernel** min $\iota ( s , s ^ { \prime } )$ . On [0, 1], min $\textstyle { \boldsymbol { \iota } } ( s , s ^ { \prime } )   =   \int _ { 0 } ^ { 1 } \mathbf { 1 } [ t   <   s ]   \mathbf { 1 } [ t   <   s ^ { \prime } ]   d t$ , so this kernel has the feature map $s \mapsto \mathbf { 1 } _ { [ 0 , s ) }$ into $L ^ { 2 } [ 0 , 1 ]$ . Its RKHS consists of the functions f with $f ( 0 )   =   0$ and $f ^ { \prime } \in L ^ { 2 } [ 0 , 1 ]$ , with $\begin{array} { r } { \| f \| _ { \mathcal { H } } ^ { 2 } = \int _ { 0 } ^ { 1 } f ^ { \prime } ( t ) ^ { 2 }   d t } \end{array}$ , and $k ( s , s ) \leq 1$ . The mean embedding of a distribution of S is $\begin{array} { r } { \mu ( t ) = \mathbb { E } [ \operatorname* { m i n } ( S , t ) ] = \int _ { 0 } ^ { t } \operatorname* { P r } [ S > \tau ]   d \tau } \end{array}$ . It determines $\operatorname* { P r } [ S > \tau ]$ for every τ , so the kernel is characteristic. The covariance operator of any distribution of S has trace $\textstyle \int _ { 0 } ^ { 1 } \operatorname* { P r } [ S > t ] ( 1 - \operatorname* { P r } [ S >$ $t ] )   d t   \leq   1 / 4$ . Finally, $\iota ( s ) : = s = k ( s , 1 )$ has $\| \iota \| _ { \mathcal { H } } = 1$ and $\langle \iota ,   \mu \rangle _ { \mathcal { H } } \stackrel { \sim } { = } \mathbb { E } [ S ]$ , so MMDs bound differences of average scores: $| d _ { y } | \leq \| \dot { \delta } _ { y } \| _ { \mathcal { H } }$ and $\big | \hat { \mathbb { E } } [ S \mid G = a ] - \hat { \mathbb { E } } [ \hat { S } \mid G = \hat { b } ] \big | \leq \| \delta \| _ { \mathcal { H } }$

**The best** m **criteria.** The best m criteria of independence (C1) are the m leading eigendirections of the covariance operator of the score’s distribution, pooled over both groups. Those of separation (C2) are, for each y, the m leading eigendirections of the covariance operator of its distribution given $Y = y ,$ pooled over both groups.

**Corollary C.2** (Impossibilities with the best m criteria). Use the kernel min $\iota ( s , s ^ { \prime } )$ on scores, let $\eta _ { m } : = 1 / \sqrt { m + 1 }$ , and suppose $p _ { a } \neq p _ { b }$ . For each group g:

(i) If S satisfies the best m criteria of independence (C1) and of separation (C2), its predictive signal in group g satisfies $| p _ { a } - p _ { b } | \cdot \| \mu _ { 1 , g } - \mu _ { 0 , g } \| _ { \mathcal { H } } \leq 2 \eta _ { m } .$

(ii) $_ { I f } S$ satisfies the best m criteria of separation (C2), then $| p _ { a } - p _ { b } | \cdot \mathbb { E } \big [ | S - Y | \big | G = g \big ] \leq$ $| \beta _ { a } - \beta _ { b } | + \eta _ { m }$ . For a calibrated score, $\beta _ { a } = \beta _ { b } = 0$

(iii) If S satisfies the best m criteria of independence (C1), then $| p _ { a } - p _ { b } | \leq | \beta _ { a } - \beta _ { b } | + \eta _ { m }$

Proof. By Theorem C.1 and the bounds on $| d _ { y } |$ and on the difference of average scores above, it suffices to show $\| \delta \| _ { \mathcal { H } } \leq \eta _ { m }$ and $\| \delta _ { y } \| _ { \mathcal { H } } \leq \eta _ { m } ^ { \cdot }$ . Satisfying the best m criteria of independence places δ orthogonal to the leading m eigenvectors of the covariance operator Σ of $Q = { \textstyle { \frac { 1 } { 2 } } } ( P _ { a } + P _ { b } )$ , the pooled distribution of S. By Proposition $\mathbf { B } . 2 ,   \delta = \Sigma ^ { 1 / 2 } v$ with $\| u \| _ { \mathcal { H } } \leq 2$ , so the upper bound of Theorem 3.2 gives $\| \delta \| _ { \mathcal { H } } \leq 2 \lambda _ { m + 1 } ( \Sigma ) ^ { 1 / 2 }$ . Since $\left( m + 1 \right) \lambda _ { m + 1 } \leq \lambda _ { 1 } + \cdots + \lambda _ { m + 1 } \leq \operatorname { t r } \Sigma \leq 1 / 4 ,$ this is at most $\textstyle 2 \cdot { \frac { 1 } { 2 } } ( m + 1 ) ^ { - 1 / 2 } = \eta _ { m }$ . The same argument, applied to the distributions of S given $Y = y , \mathrm { g i v e s } \; \| \delta _ { y } \| _ { \mathcal { H } } ^ { 2 } \leq \eta _ { m } .$ □

As $m \to \infty , ( \mathrm { i } )$ gives Theorem 4.1(i), and (ii) and (iii) give Theorem 4.1(ii) and (iii) for a calibrated score. The bounds shrink at the rate $m ^ { - 1 / 2 } , \mathrm { o r } \: m ^ { - \alpha / 2 }$ under **(A2)**. The best m criteria depend on the score’s own distributions, so the corollary describes the best possible checklist. It is a result about rates: it shows how quickly the conclusions of Theorem 4.1 return as a score satisfies more of the best criteria. Its bounds hold for every score and do not adapt to the data, so they are not a certificate for a particular score.

## D Proofs for Sections 5 and 6

This appendix proves the results of Sections 5 and 6. Throughout, the kernel on the feature space $\mathcal { Z }$ is bounded and characteristic, and H denotes its RKHS. As in Section $6 , \mu _ { g } , \mu _ { y , g } , \delta$ and $\delta _ { y }$ are the mean embeddings of the distributions of the features $Z = \Phi ( X )$ , not of $X$ , and $\omega _ { g } : = \mu _ { 1 , g } - \mu _ { 0 , g } .$ Identities (10) and (12) hold for Z as for S, since their derivation uses only the law of total expectation.

## D.1 Proof of Theorem 5.1

The proof is that of Theorem 4.1(i), with the features Z in place of the score S. Independence (C1) and separation (C2) give $\delta = \delta _ { 0 } = \delta _ { 1 } = 0 , \mathrm { s o }   ( 1 0 )$ leaves $\left( p _ { a } - p _ { b } \right) \omega _ { b } = 0$ . Since $p _ { a } \neq p _ { b } , \mu _ { 1 , b } = \mu _ { 0 , b } ,$ and since the kernel is characteristic, Z has the same distribution in the two outcome classes of group b. By separation, the same holds in group a, so the four distributions of Z given $Y$ and G are equal, and Z is independent of Y . Hence every function f of the features with $\tilde { \mathbb { E } } | f ( Z ) | < \infty$ has $\mathbb { E } [ f ( Z ) \mid Y = 1 ] = \dot { \mathbb { E } } [ f ( Z ) \mid Y = 0 ]$ , within each group and overall: no model built on $Z$ separates the two outcome classes, even on average. □

## D.2 Proofs of Theorem 6.1 and Proposition 6.2

**Proof of Theorem 6.1.** By (10) and (12),

$$
\left( p _ { a } - p _ { b } \right) \omega _ { b } \; = \; \delta - p _ { a } \: \delta _ { 1 } - \left( 1 - p _ { a } \right) \delta _ { 0 } , \qquad \left( p _ { a } - p _ { b } \right) \omega _ { a } \; = \; \delta - p _ { b } \: \delta _ { 1 } - \left( 1 - p _ { b } \right) \delta _ { 0 } .
$$

Taking norms, with $\| \delta \| _ { \mathcal { H } } = \varepsilon$ and $\| \delta _ { y } \| _ { \mathcal { H } } \leq \rho ,$ gives $| p _ { a }   -   p _ { b } |   \| \omega _ { g } \| _ { \mathcal { H } } \leq \varepsilon   +   p _ { \bar { g } }   \rho   +   ( 1   -   p _ { \bar { g } } )   \rho = \varepsilon   +   \rho$ for each group g, where $\bar { g }$ is the other group. This is (11). □

**Proof of Proposition 6.2.** Separated features lie on the bound. Let $Z$ satisfy separation, so $\mu _ { y , a }   =   \mu _ { y , b }$ for each $y ,$ and both groups have the same signal $\omega   : =   \omega _ { a }   =   \omega _ { b }$ . Then (10) gives $\delta = (p_a - p_b)   \omega,    so   \rho = 0    and   \varepsilon = |p_a - p_b|   \|\omega\|_{\mathcal{H}}$

Mixing with a constant shrinks every difference. Fix $z _ { 0 }   \in   \mathcal { Z }$ and $\lambda \in [ 0 , 1 ]$ , and let $Z ^ { \prime }$ equal $Z$ with probability $\lambda$ and $z _ { 0 }$ otherwise, using a coin independent of $( X , Y , G )$ . Each distribution of $Z ^ { \prime }$ overall or given $Y$ and $G ,$ mixes the corresponding distribution of $Z$ with the point mass at $z _ { 0 } .$ . Its mean embedding is therefore $\lambda \mu + \left( 1 - \lambda \right) \bar { \phi } ( z _ { 0 } )$ , where $\mu$ is that of $Z$ and $\phi$ is the feature map of the kernel on $\mathcal { Z } ,$ . Every difference between two of these mean embeddings is multiplied by $\lambda { \dot { : } } Z ^ { \prime }$ satisfies separation, its independence violation is λε, and its signal is $\lambda \left\| \omega \right\| _ { \mathcal { H } }$ in both groups.

Every point below $\| \omega \| _ { \mathrm { s e p } }$ is reached. Let $\beta < \left| p _ { a } - p _ { b } \right| \| \omega \| _ { \operatorname { s e p } }$ . By the definition of the supremum, there are separated features $Z$ with $\| \omega \| _ { \mathcal { H } } \: > \: \beta / | p _ { a } \: - \: p _ { b } |$ Mixing them with $\lambda \: : = \: \tilde { \beta / ( | p _ { a } - }$ $\left| p _ { b } \right| \| \omega \| _ { \mathcal { H } } )   <   1$ gives features with $\rho   =   0 ,   \varepsilon   =   \beta$ , and signal $\beta / | p _ { a } - p _ { b } |$ in both groups. By Theorem 6.1, no features with $\varepsilon + \rho \leq \beta$ have more signal in either group. □

## D.3 Error of Classifiers with Equal Error Rates

For a binary decision that satisfies separation, (10) ties the gap in selection rates to the decision’s signal, and this gives a lower bound on its error. Menon and Williamson [2018] characterize the Bayes-optimal trade-off between accuracy and fairness for given constraints; the following bound holds for every distribution.

**Corollary D.1** (Error under equal error rates). Suppose $p _ { a } \neq p _ { b } ,$ , and let $p : = \operatorname* { P r } [ Y = 1 ]$ . Let a decision $\hat { Y } \in \{ 0 , 1 \}$ satisfy separation, with true- and false-positive rates TPR and FPR common to both groups, and let $\Delta _ { \mathrm { s e l } } : = \lvert \operatorname* { P r } [ \hat { Y } = 1 \mid G = a ] - \operatorname* { P r } [ \hat { Y } = 1 \mid G = b ] \rvert$ be its gap in selection rates. Then

$$
\operatorname* { P r } [ \hat { Y } \neq Y ] \; \geq \; \operatorname* { m i n } ( p , 1 - p ) \left( 1 - \frac { \Delta _ { \operatorname { s e l } } } { | p _ { a } - p _ { b } | } \right) \Bigr . ,\tag{14}
$$

with equality when $p \leq 1 / 2$ and $\mathrm { F P R } = 0 ,   o r   p \geq 1 / 2$ and TPR = 1.

Proof. By the law of total expectation, $\operatorname* { P r } [ \hat { Y } \; = \; 1 \; \mid \; G \; = \; g ] \; = \; \operatorname { F P R } + p _ { g } \left( \mathrm { T P R - F P R } \right)$ , so $\Delta _ { \mathrm { s e l } } \stackrel { \circ } { = } | \stackrel { \circ } { p _ { a } } - p _ { b } |   |   \mathrm { T P R } - \mathrm { F P R } \stackrel { \circ } { | }$ . The error is

$p \left( 1   -   \mathrm { T P R } \right)   +   \left( 1   -   p \right)   \mathrm { F P R } \; \geq \; \operatorname* { m i n } ( p , 1   -   p ) \left( 1   -   \mathrm { T P R }   +   \mathrm { F P R } \right) \; \geq \; \operatorname* { m i n } ( p , 1   -   p ) \left( 1   -   \mid   \mathrm { T P R }   -   \mathrm { F P R } \mid \right)$ which is (14). Both inequalities are equalities under the stated conditions. □

## E Experimental Details

This appendix describes the two experiments of Section 7: E1, the residual after the best m criteria (Figure 1A), and E2, fairness and predictive signal (Figure 1B and C). Full protocols and the adversarial reviews of both experiments are released with the code.

## E.1 Data, Splits and Intervals

**Datasets.** Adult Income (UCI) predicts income above \$50K, with men and women as the groups $( | \Delta p | = . 1 9 9 )$ . COMPAS (ProPublica) predicts two-year recidivism, with Black and white defendants as the groups, after the standard filters (5,278 rows, $\left| \Delta p \right| = . 1 3 2 )$ . ACS PUMS uses the ACSIncome task on California 2018 data from folktables [Ding et al., 2021], with white and non-white respondents as the groups $( | \Delta p | = . 0 8 6 )$ . The group is a function of the race column, so we remove that column from the features. The two experiments use ACS PUMS differently. For each seed, E1 draws a subsample of at most 20,000 rows, stratified by outcome and group (all rows on COMPAS), and one-hot encodes the ACS features. E2 uses numeric features on all 195,665 ACS rows.

**Splits and intervals.** Both experiments use the same ten seeds. In E2, each seed splits a dataset into training, validation and test rows (70/15/15), stratified by outcome and group. Intervals are 95% two-level bootstrap intervals of the mean over seeds $(B \stackrel{\cdot}{=} 1000;$ seeds, then rows stratified by outcome and group). Seeds re-split the same rows, so these intervals are conditional on the dataset. On COMPAS, whose seeds share most of their rows, E1 instead uses half-widths from 200 resamples of the whole dataset.

## E.2 Reading Figure 1

**Two held-out statistics.** E2 can average its test-row values over seeds in two ways. The 10-seed mixture applies the rule of a randomly chosen seed. The mean over seeds averages what each seed’s fitted rule does, which noise biases upward. A single fitted rule lies between the two. All test-row marks in Figure 1 are 10-seed mixtures, and we never compare a value of one statistic with a value of the other.

**Panel A.** The blue line is the residual share $r ( m )$ of Section E.3 after the top m eigendirections, averaged over seeds, with its 95% interval. The red line is the worst case of Theorem 3.2 with $r = 1 / 2$ and $R = 2$ (Proposition B.2); on this axis it is $4 \lambda _ { m + 1 } / \operatorname { M M D } ^ { 2 } ( P _ { a } , P _ { b } )$ , with the eigenvalues estimated on separate rows. It is a worst case over all pairs of groups with this pooled covariance, not a prediction for this pair, so the panel does not test the theorem. The blue line stops where it falls into the gray noise level. ACS PUMS uses one-hot features without race.

**Panels B and C.** Both axes are in the decision units of Section 6, measured on test rows, and the red line is the bound of Theorem 6.1. The bound holds on any set of rows, so that no point lies above it follows by algebra and is not evidence for the theorem. In panel B, each point is one encoder at one setting of its fairness weight, and a logistic regression trained on its features, thresholded at $1 / 2$ makes the decisions. In panel $\mathbf { C } ,$ the line is the frontier of the linear program on the rows it is fit to, and the circles apply the same rules to test rows; compare methods with the circles, not with the line. The black point is $\| \omega \| _ { \mathrm { s e p } }$ on the fit rows. Below it, the circles are rescalings of one rule (Proposition 6.2) and give a single test. The gray band is where a rule exactly on the bound, refit on each seed, lands on test rows with probability 95%; it stops at $\| \omega \| _ { \mathrm { s e p } } ,$ beyond which no rule lies on the bound. The triangles are exponentiated gradient at tolerances .005 and .02, the diamond is post-processing, and the gray points repeat panel B (Section E.4).

## E.3 E1: Residual After the Best m Criteria

**Protocol.** We use a Gaussian kernel on standardized features with the median bandwidth $( 0 . 5 \times$ and 2× in Figure 3), and pool the groups with equal weights, $Q = { \textstyle { \frac { 1 } { 2 } } } ( P _ { a } + P _ { b } )$ . Each seed splits its rows three times into a part A with half of the rows, which estimates the eigendirections, and parts $B _ { 1 }$ and $B _ { 2 }$ with a quarter each, which give two estimates $\hat { \delta } _ { 1 }$ and $\hat { \delta } _ { 2 }$ of the difference between the groups. For orthonormal eigendirections $q _ { 1 } , \ldots , q _ { m }$ estimated on A, the residual share is

$$
r ( m ) \; = \; 1 - \frac { \sum _ { l \leq m } \langle \hat { \delta } _ { 1 } , \thinspace q _ { l } \rangle _ { \mathcal { H } } \langle \hat { \delta } _ { 2 } , \thinspace q _ { l } \rangle _ { \mathcal { H } } } { \widehat { \operatorname { M M D } } _ { U } ^ { 2 } } ,
$$

where $\widehat { \mathrm { M M D } _ { U } ^ { 2 } }$ is the unbiased estimate on $B _ { 1 } \cup B _ { 2 }$ . Given $A ,$ the numerator and the denominator are unbiased, so $r ( m )$ can fall below zero when the true residual is below the noise. The noise level is the 90th percentile of the captured share, in absolute value, over 999 permutations of the group labels within $B _ { 1 }$ and $B _ { 2 }$ . The witness is the difference between the groups estimated on $A ,$ used as a single criterion and evaluated on $B _ { 1 } \cup B _ { 2 }$

**Results.** The top m eigendirections leave 10% of $\mathrm { M M D ^ { 2 } }$ after 12 [12, 14] criteria on Adult, 2 [2, 3] on COMPAS and 30 [30, 31] on ACS PUMS. They leave 1% after 29 [28, 32] criteria on Adult; on COMPAS and ACS PUMS, 1% is not resolved above the noise level. The worst case first falls below 1 at $m = 1 1$ on Adult, 8 on COMPAS and 39 on ACS PUMS. The witness, a single criterion built for the pair, leaves .0056 [.0039, .0074] of $\mathrm { M M D ^ { 2 } }$ on Adult, $. 0 1 7 \: ( \pm . 0 3 7 )$ on COMPAS and .042 [.024,.058] on ACS PUMS, which is .83 to .93 of its expected estimation noise at every setting. A checklist that does not see the pair thus needs 2 to 30 criteria to leave 10%, while one criterion built for the pair leaves only noise. With numeric features on ACS PUMS, as in E2, the top m eigendirections leave 10% after 6 [6, 6] criteria and 1% after 17 [14, 20].

**Input features as criteria.** Figure 2 uses criteria a practitioner might check: equal averages of the input features, added one at a time. These criteria are not directions in the Gaussian RKHS, so we measure what they leave without projecting them onto it. Let $h   =   d P _ { a } / d Q - d P _ { b } / d Q$ as in Section B.3, and let $h ^ { \dot { \prime } }$ be the result of the smallest $\chi ^ { 2 }$ change to h that equalizes the first m feature averages. We report the share of $\operatorname { M M D } ^ { 2 } ( P _ { a } , P _ { b } )$ left by the signed pair $\left( 1 \pm h ^ { \prime } / 2 \right) Q$ . This pair is not two distributions: some rows carry negative weight, and each side holds less than full mass. With all features on the list, the share is .0059 on Adult, .023 on COMPAS and .030 on ACS PUMS with numeric features, where the pair keeps .44, .90 and .90 of its mass. Divided by the squared mass, every full list leaves about 3 to 7% of $\mathrm { M M D ^ { 2 } }$ , or 17 to 26% of the MMD; the upper end, one-hot ACS PUMS, is biased upward by its fit of 550 columns. Only ACS PUMS with numeric features is clearly above its noise level: Adult is at its level, and COMPAS and one-hot ACS PUMS are below theirs. The order of the features matters. On Adult, the list leaves 10% after 34 features in column order, but after 4 when the feature with the largest difference comes first, an order that already sees the pair.

**How much do the averages of the input features leave?**

Top-m eigendirections Input features, column orderLargest difference first Worst case (Theorem 3.2) Noise level

![](images/page_23_chart_4.jpg)

Figure 2: Input features as criteria. Orange shows the share of $\mathrm { M M D ^ { 2 } }$ left by the signed pair $( \bar { 1 \pm h ^ { \prime } } / 2 )   Q$ after the smallest $\chi ^ { 2 }$ change that equalizes the first m feature averages; that pair is not two distributions and can hold well under full mass. Solid uses the data’s column order, which is arbitrary; dotted takes the largest difference first, an order that sees this pair. Blue repeats Figure 1A, the star is the witness, and the dashed line is the worst case of Theorem 3.2. Curves stop at the larger of the noise level and the witness’s residual. Vertical marks are 95% intervals at grid points. Values can exceed 1: removing a subgroup can unmask a difference it was offsetting. The steep end on ACS PUMS comes from the order: the first place-of-birth columns arrive after 390 occupation columns.

## E.4 E2: Fairness and Predictive Signal

**Protocol.** Every method fits on the same labeled rows, training and validation, and test rows are used only to evaluate. The base model is chosen by validation log-loss, unanimously over seeds: gradient-boosted trees [Chen and Guestrin, 2016] on Adult and ACS PUMS, and a neural network on COMPAS. The features never contain the group; the rules use it. The program of Section 6 is fit on 5-fold out-of-fold scores. On test rows, a rule applies to each fold model’s score and averages the decisions. Below $\| \omega \| _ { \mathrm { s e p } }$ the rule is the blend of Proposition 6.2; above it, the program maximizes the signal of one group, then <u>that of the o</u>ther. The noise band is that of an exactly efficient rule refit on each seed, widened by $\sqrt { 1 + n _ { T } / n _ { F } }$ for $n _ { T }$ test and $n _ { F }$ fit rows.

**Results.** The best signal any threshold rule on the score achieves in the two groups is .633 [.631,.635] and .730 [.727, .733] on Adult, .369 [.362, .374] and .306 [.298, .314] on COMPAS, and .644

Half the median bandwidth

![](images/page_24_chart_1.jpg)

Figure 3: Other bandwidths. Figure 1A at 0.5× and 2× the median bandwidth. COMPAS has no band: whole-dataset resamples exist only at 1×, and bands over seeds are too narrow there.

[.643, .645] and .636 [.636, .637] on ACS PUMS. On all 30 pairs of dataset and seed, $\| \omega \| _ { \mathrm { s e p } }$ equals the smaller of the two. The ratio of the smaller to the larger, .868 [.863, .873], .829 [.803, .856] and.989 [.987, .991], is below that of a common ROC curve for both groups $( p = . 0 0 1$ , .007 and .027). It measures how differently predictable the groups are, not the cost of fairness. At $\| \omega \| _ { \mathrm { s e p } } ,$ held-out unfairness is 1.09, 1.87 and 1.005 times $| \Delta \bar { p } |$ times the rule’s held-out signal for the mixture, and 1.17, 2.60 and 1.10 times for the mean over seeds. Against the noise band, the one-sided p-values are.11, .11 and .90 for the mixture, and .045, .045 and .72 for the mean over seeds. On COMPAS the test has little power: it would pass a rule at about 2.4 times the efficient unfairness, against about 1.15 times on Adult and 1.2 times on ACS PUMS, so the data cannot say whether COMPAS’s rule is efficient.

**Methods.** Post-processing [Hardt et al., 2016] with a balanced objective solves the same program at $\| \omega \| _ { \mathrm { s e p } }$ Exponentiated gradient [Agarwal et al., 2018] runs with demographic parity and with equalized odds over a grid of tolerances, with the group among its features. With a balanced objective and tolerances up to .02, it reaches the program’s signal at .95 to 1.08 times the program’s unfairness on Adult, .97 to 1.45 times on COMPAS and 1.04 to 1.89 times on ACS PUMS; the intervals on COMPAS are wide, from [.49, 1.35] to [.76, 1.71]. Looser tolerances, where active, reach 2.3, 8.3 and 1.8 times. With its default objective, accuracy, it ties a program that minimizes error under equalized odds, and under demographic parity on Adult its error is .014 to .019 higher.

The encoders are adversarial debiasing [Edwards and Storkey, 2016], a variational encoder with an MMD penalty [Louizos et al., 2016], and LFR [Zemel et al., 2013], each trained on training rows over a grid of fairness weights. LFR is fit with exact gradients of the objective of the aif360 implementation [Bellamy et al., 2019], which appends the group to the features. Run on a score fit to each encoder’s features, the program keeps, at each method’s best setting, .952, .931 and .978 (adversarial, variational, LFR) of the signal it keeps on the input features on Adult, 1.04, 1.00 and 1.06 on COMPAS, and 1.004, .995 and .977 on ACS PUMS. The COMPAS values are within noise of 1 and carry the upward bias of a maximum over groups. The program uses the group, so these ratios show that the features keep the inputs’ signal, not that they remove the group; they are not evidence about Theorem 5.1.

## E.5 Choices Made After Seeing Results

• The 10-seed mixture, and its noise band for a rule refit on each seed, were adopted after seeing the figures. This moved two marginal results to not rejected: the test at $\| \omega \| _ { \mathrm { s e p } } \; \bar { \mathrm { g i v e s } } \; p = . 0 4 5$ on Adult and COMPAS for the mean over seeds, and $p = . 1 1$ for the mixture. The two statistics test different things.

• The program is fit on training and validation rows. The plan fit it on validation rows alone, and we changed this after exponentiated gradient exceeded the validation-only frontier on COMPAS. That frontier, fit on 791 rows, lies outside the noise band on COMPAS by about what its sample size predicts.

• The balanced objective for post-processing and exponentiated gradient, and the program that minimizes error.

• The rule for including encoders, the exact-gradient fit of LFR, and showing only tolerances up to.02 in the figure.

• In E1: the ridge-free residual for input features, after the ridge image failed its control (Section E.7); one-hot ACS PUMS as the main setup; the witness; the whole-dataset resamples on COMPAS; the order with the largest difference first; the floor of the input-feature curve, the larger of the noise level and the witness’s residual; reading “far more” as at least twice as much; and moving the input-feature curve to the appendix.

## E.6 Predictions That Failed

• A list of the input features’ averages leaves far more than the top m eigendirections at every m. The planned test could not fail, because the ridge image passes on complete lists. On the ridge-free measure, adopted afterwards, the list leaves less than the top eigendirection at $m = 1$ on COMPAS and ACS PUMS at every bandwidth, by .14 to .42 of $\mathrm { \bar { M M D ^ { 2 } } }$ . On Adult, the list leaves at least twice as much at 35 of 38 resolved values of m.

• The frontier is a ceiling for held-out methods. Exponentiated gradient exceeds it on ACS PUMS, with intervals below zero at all four tight tolerances, and on Adult by point estimate. Only the line of Theorem 6.1 is a bound.

• Standard methods need more unfairness at tight tolerances. This was mostly a mismatch of objectives.

• The share of the largest signal kept by $\| \omega \| _ { \mathrm { s e p } }$ measures the cost of separation. It measures how differently predictable the groups are. On COMPAS, an earlier run with five seeds gave .87; with ten seeds it is .83 [.80, .86].

## E.7 Experiments from the Review

During review we ran four further experiments, each with five seeds.

**Finite-dimensional checklists.** A linear kernel has a d-dimensional feature map, so d criteria exhaust it (Section B.1). On subsamples of about 5,000 rows, the residual after the d linear criteria was zero to numerical precision on every dataset and seed, while d eigendirections of a Gaussian kernel, chosen greedily to capture as much of the difference as possible, still left .001 to .112 of $\mathrm { M M D ^ { 2 } }$ . After the groups were matched so that all d feature averages agreed exactly, a Gaussian MMD test still separated them on all three datasets $( p = . 0 0 1$ with 999 permutations), with an $\mathrm { M M D ^ { 2 } }$

23 to 88 times the bias that the matching introduces. Satisfying every linear criterion certified that d averages agree, not that the distributions do.

**Input features against the best criteria.** The comparison of input features with the top eigendirections that we reported during review (.230, .495 and .606 of $\mathrm { M M \bar { D } ^ { 2 } }$ captured, the last from a list that contained the race column) used the kernel ridge image of the features, which reads .71 to .85 on COMPAS even for a complete list and so cannot show what a checklist leaves; the ridge-free measure of Section E.3 replaces it.

**Stability of the witness.** The estimated witness moves by at most $2 \| \hat { \delta } - \delta \| _ { \mathcal { H } } / \| \delta \| _ { \mathcal { H } }$ , so it is stable when the MMD is large compared with the sampling error. We refit it on resamples of growing size, using the continuous features of each dataset. At the largest sizes (16,000, 4,000 and 8,000 rows), its cosine with a resampled witness was at least .998, .997 and .985 on Adult, COMPAS and ACS PUMS, against about .7 with randomly permuted group labels. The loss 1 − cos fell roughly as $1 / n$ on Adult and COMPAS (log–log slopes within .16 of −1), and more slowly on ACS PUMS, whose groups differ least (slopes −.66 to −.81); witnesses fit on disjoint samples gave more variable slopes. The witness scores correlate most with hours worked on Adult (.83), age on COMPAS (−.74) and age on ACS PUMS (.89); these are descriptive associations.

**Tail bound.** Our comparison of the tail bound of Section C.3 with the realized $\operatorname* { P r } [ | S - Y | > t ]$ , on synthetic data and on scores for the three datasets, checked the computation rather than the theorem, since with tolerances estimated on the same rows the bound holds by algebra and Markov’s inequality.

## E.8 Code and Reproducibility

The pipeline is implemented in Python 3.12 with dependencies pinned by uv. It ran on one workstation with four RTX 4090 GPUs and 64 CPU cores, using 64-bit eigendecompositions. Code, protocols and figure scripts will be released under the MIT license on publication.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and the contribution list in Section 1 name exactly the three theoretical results proved in the paper: (i) the recovery of the classical impossibility results, including the Kleinberg–Mullainathan–Raghavan theorem, from the same geometry (Theorem 4.1, Section 4); (ii) the qualitative and quantitative Pokémon theorems (Theorem 3.1, Theorem 3.2, Section 3); and (iii) the fair-feature-learning impossibility with its approximate version and binary-classifier corollary (Theorems 5.1 and 6.1 and Corollary D.1, Sections 5 and 6). Each claim is stated in its natural regime (characteristic kernel, binary $G , \Delta p \neq 0 )$ and we do not claim anything that the theorems do not deliver.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? [Yes]

Answer: [Yes]

Justification: Section 8 “Scope and future extensions” enumerates the main restrictions: binary protected attribute $G \in \{ a , b \}$ , binary or real-valued Y , scalar score S, characteristickernel regime, and the base-rate-gap hypothesis $\Delta p \neq 0 .$ Each restriction is flagged as conventional rather than essential, and the dimensional-transition caveat (Pokémon theorem inverting at finite dim H), the Indep+Sufficiency resistance to mean-level relaxation, and the universal-kernel sharpening of Theorem 5.1 are named as open items. Individual, causal, and counterfactual fairness are explicitly out of scope.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes]

Justification: Every theorem, corollary, and lemma is numbered and cross-referenced, with its assumptions stated in the theorem body (and, for the quantitative Pokémon theorem, in the labelled assumptions **(A1)** source condition and **(A2)** polynomial eigendecay). Proof sketches are in the main text immediately after the corresponding statements; full proofs are in the appendix: Section B.2 (quantitative Pokémon, Kolmogorov m-width), Section D.1 (fair-feature-learning impossibility, with the characteristic-kernel distributional lift spelled out), Section D.2 (the $( \varepsilon + \rho ) / | \Delta p |$ bound), Section D.3 (binary-classifier Pareto bound including the corner-case analysis), and Section C (recovering the classical impossibilities).

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: Section 7 gives a compact protocol and Section E gives the full specification. Datasets (Adult Income, COMPAS, ACS PUMS) are named with their sources and SHA-256-verified download paths; the 70/15/15 train/val/test split is stratified on $( Y , G )$ and is deterministic given the seed. Kernels (Gaussian RBF with median heuristic on a 5,000-point subsample), the $n = 1 0 { , } 0 0 0$ kernel-matrix subsampling cap, the top-200 eigendecomposition, the five fixed seeds {42, 123, 456, 789, 1011}, the $B = 1 0 0 0$ bootstrap resamples, the 999-permutation tests, and the BH-FDR correction at $q = 0 . 0 5$ are all documented. All hyperparameter sweeps (ExpGrad ϵ grid, Fair-VAE λ<sub>MMD</sub> grid, adversarial $\lambda _ { \mathrm { a d v } }$ grid, LFR A<sub>z</sub> grid), optimiser (Adam, learning rate $1 0 ^ { - 3 } )$ , training schedule (100 epochs, 10-epoch warmup), gates (mode-collapse filter, ρ-based near-separation gate), and aggregation choices are stated in Sections E.3 to E.4.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: All three datasets are publicly available and are fetched programmatically from their canonical sources (UCI, ProPublica, the folktables package [Ding et al., 2021]) with SHA-256 verification, as documented in Section E.1. The full experimental pipeline is implemented in Python 3.12 under a uv-pinned lockfile (Section E.8); code, preprocessing scripts, and figure-generation scripts will be released publicly on GitHub under an MIT licence upon acceptance.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

Answer: [Yes]

Justification: Section 7 summarises the protocol inline with the three illustrations. Section E spells out the details: dataset preprocessing (standardisation of continuous features, one-hot encoding of categorical features, filters, subsample sizes), train/val/test split fractions and stratification, empirical base rates, the median-heuristic kernel-bandwidth computation and its robustness to 0.5×, 1×, 2× multipliers, bootstrap and permutation protocols, and per-method hyperparameters (sweep grids, optimiser, learning rates, epochs, architecture widths for Fair-VAE and adversarial debiasing). Hyperparameters are swept rather than tuned, so no validation-based tuning enters the main figures.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: The top row of Figure 1 shows mean ± one standard deviation over five random seeds for the m-width residual decay. The middle row carries percentile bootstrap 95% confidence intervals (B = 1000) on the test error for each near-separation classifier, and the 1 of 46 CI violation on ACS PUMS is reported explicitly. The bottom row plots each encoder’s point estimate with the fixed ρ-gate counted in the legend. MMD and HSIC comparisons in the appendix use 999-permutation tests with Benjamini–Hochberg FDR correction [Benjamini and Hochberg, 1995] at q = 0.05; methods and parameters are detailed in Section E.1.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [Yes]

Justification: Section E.8 describes the compute: all experiments ran on a workstation with four RTX 4090 GPUs, with kernel eigendecompositions in 64-bit precision.

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: We conduct no human-subjects research and collect no new data; we use public benchmarks (Adult, COMPAS, ACS PUMS) under their licenses.

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: Section 8 discusses the impact: the results show that no checklist certifies fairness, so designers must choose which criteria matter for the people affected. A possible negative reading is that fairness is hopeless; Section 6 counters it by showing that approximate fairness is attainable and how to compute the best trade-off.

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: The paper releases no pretrained models, no scraped data, and no contentgeneration system. The released artefacts are reproduction code and preprocessing scripts for the three public benchmarks; these carry no dual-use or misuse risk.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: Every dataset, algorithm, and software library used is cited at its point of first appearance: Adult Income is fetched from the UCI ML Repository; COMPAS from the ProPublica public release (propublica/compas-analysis); ACS PUMS via the folktables package [Ding et al., 2021]. Method citations include Kleinberg et al. [2017], Chouldechova [2017], Pleiss et al. [2017], Hardt et al. [2016], Dwork et al. [2012], Kamiran and Calders [2012], Agarwal et al. [2018], Platt [2000], Zemel et al. [2013], Louizos et al. [2016], Edwards and Storkey [2016]. Software citations include Pedregosa et al. [2011] (BSD-3), Chen and Guestrin [2016] (Apache-2.0), Paszke et al. [2019] (BSD-style), Weerts et al. [2023] (MIT), and Bellamy et al. [2019] (Apache-2.0). All assets are used under their declared licences.

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [Yes]

Justification: The only new asset is the reproduction code, including dataset loaders, kernel utilities, and figure-generation scripts. The code is documented inline; Section E gives all settings needed to reproduce the main experiments. Code will be released publicly on GitHub upon acceptance. No new datasets or pretrained models are introduced.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper involves no crowdsourcing and no research with human subjects. It analyses pre-existing, publicly released tabular benchmarks.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper involves no human-subjects research. No IRB approval is required; no individual participants are studied.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [N/A]

Justification: LLMs were not used as a component of the core methodology. All theoretical results, proofs, and experimental protocols were designed independently of LLM assistance.