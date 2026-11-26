# Prediction-Only Distillation in Linear and Logistic Regression

Hien Dang† hiendang@utexas.edu

Pratik Patil† pratikpatil@utexas.edu

Alessandro Rinaldo† alessandrorinaldo@utexas.edu

## Abstract

Self-distillation (SD) is typically studied when the student is retrained on the teacher’s original training inputs. In many practical deployments, however, the labeled training data are no longer available, and one has access only to the trained predictor and fresh unlabeled covariates. We study SD in this prediction-only regime through a fresh-X prediction-mixed scheme: a pure-distilled student is trained on fresh covariates pseudo-labeled by the teacher, and the final predictor is an affine combination of the teacher and student predictions. For ridge regression under proportional asymptotics, we derive deterministic equivalents for the optimally mixed prediction risk under general anisotropic covariance and deterministic signal. We show that this risk is strictly smaller than the teacher risk for almost every pair of teacher and student regularization levels, including when the fresh covariates are out-of-distribution and even when their covariance is isotropic. We further show that the optimal mixing weight cannot be identified from unlabeled data alone, but can be consistently estimated in a single post-training step using a small independent labeled calibration set, without additional model fitting. Finally, for binary logistic regression, we show that prediction mixing can outperform both the teacher and the pure-distilled classifier.

## 1 Introduction

Knowledge distillation (KD) has become a fundamental technique in modern machine learning (Buciluă et al., 2006; Ba and Caruana, 2014; Hinton et al., 2015). In its original formulation, KD transfers knowledge from a high-capacity teacher to a more compact student and allows the student to achieve comparable performance with fewer parameters. This paradigm has since been extended to self-distillation, in which a model is retrained using its own predictions while retaining the same architecture (Furlanello et al., 2018; Zhang et al., 2022). Extensive empirical evidence suggests that self-distillation can improve generalization (Ahn et al., 2019; Chen et al., 2017, 2022; Gou et al., 2021).

Self-distillation (SD) is typically studied when the student is retrained on the teacher’s original training data. In many practical deployments, however, those labeled data are no longer available: one can query a trained predictor but cannot access its training data or parameters. We instead assume access to a stream of fresh unlabeled covariates, which may be out-of-distribution (OOD) relative to the teacher’s training covariates. We refer to this regime as the prediction-only setting. It arises naturally in post-deployment adaptation and model reuse, particularly when the original training data cannot be retained or shared because of privacy, safety, or storage constraints (Nayak et al., 2019; Liang et al., 2022). This setting raises a basic question:

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">†Department of Statistics and Data Sciences, University of Texas, Austin, TX 78712, USA.</span></small>

![](images/page_1_image_0.jpg)

Figure 1: Schematic of the prediction-only setting and fresh-X prediction-mixed SD. Solid arrows indicate training steps; dashed arrows indicate other information flows.

Can fresh, potentially OOD, unlabeled data be used to improve a fixed predictor, even when its original training data are unavailable?

A natural approach is to train a student on fresh unlabeled covariates using the teacher’s predictions as pseudo-labels. Because no ground-truth labels are used, this procedure yields a pure-distilled (PD) student (Lopez-Paz et al., 2015). Pure-distillation has been studied in several settings, including high-dimensional ridgeless regression (Ildiz et al., 2025), ridge regression (Moniri and Hassani, 2025), random-feature ridge regression (Wu et al., 2026), and Gaussian mixture models (Carmon et al., 2019; Takanami et al., 2025; Saglietti and Zdeborová, 2022). Perhaps surprisingly, the PD student can outperform its teacher. Such gains are not guaranteed, however, and the PD student can instead perform substantially worse; see, for example, Figure 2.

Recent work on same-X ridge SD establishes strict-improvement guarantees (Das and Sanghavi, 2023; Pareek et al., 2024; Dang et al., 2026; Lecoiu et al., 2026). In ridge regression, the optimally mixed student lies on the affine path between the teacher and the PD student; this observation suggests directly combining their predictions as the final output. We call this affine combination predictor the prediction-mixed self-distillation (PMSD) student. Its mixing weight is real-valued and need not lie in [0, 1], so the combination need not be convex. The method is illustrated in Figure 1.

This approach is operationally attractive: it requires no access to the original labeled data and reduces adaptation to a one-dimensional post hoc aggregation problem, with no additional model fitting. Establishing an analogous strict-improvement guarantee in the fresh-X setting is theoretically nontrivial. The same-X result relies on geometric identities induced by the shared design, and these identities disappear when the student is trained on a fresh design independent of the teacher’s design. Before turning to theory, Figure 2 provides an empirical preview of the fresh-X setting on the UCI Blog Feedback dataset. In both the in-distribution and out-of-distribution settings, the optimally mixed PMSD student outperforms the teacher and the PD student.

This empirical preview motivates three theoretical and practical questions:

1. Under what conditions can the PMSD student improve upon the teacher and the PD student?

2. How does its performance depend on the amount of fresh unlabeled data?

3. Can the optimal mixing weight be tuned when the teacher’s training data are unavailable?

![](images/page_2_chart_0.jpg)

(a) Fresh unlabeled covariates follow the teacher’s training distribution.

![](images/page_2_chart_2.jpg)

(b) Fresh unlabeled covariates are sampled i.i.d. from the isotropic Gaussian distribution $\mathcal { N } ( 0 , I _ { p } )$

Figure 2: Strict improvement of the PMSD student. Test squared prediction risks of the ridge teacher $( R ,$ in blue), the fresh-X pure-distilled student $( R _ { \mathsf { p d } }$ , in light blue), and the optimally mixed PMSD student $( R _ { \mathsf { p m s d } }$ , in olive), plotted as functions of the teacher’s ridge penalty $\lambda _ { t }$ . The oracle optimal mixing weight $\xi ^ { \star }$ is shown in red. Setting: UCI Blog Feedback data with $n _ { t } = 2 6 1 9$ $n _ { s } = 5 2 4 0$ , and $p = 2 8 0$ . We use the representative choice $\lambda _ { s } = \lambda _ { t }$ . Experiments with alternative choices of $\lambda _ { s } ,$ including values optimally tuned over a grid, are presented in Section I.1.

Our main contributions, which also provide an outline of the paper, are as follows:

• High-dimensional characterization for ridge regression (Section 3). We first derive exact oracle identities for the optimal PMSD mixing weight (Proposition 3.1). Under proportional asymptotics, we then characterize the PMSD risk and optimal mixing weight under general anisotropic covariance and deterministic signal (Theorem 3.2).

• Strict improvement and non-monotonicity (Section 4). Using these deterministic equivalents, we show that the PMSD student strictly improves upon the teacher for almost every pair of regularization levels $( \lambda _ { t } , \lambda _ { s } )$ used by the teacher and the PD student (Propositions 4.1 and 4.2). Thus, strict improvement is generic even when $\lambda _ { t }$ is unknown or $\lambda _ { s }$ is not optimally tuned, provided that the mixing weight is chosen optimally.

In the same-λ isotropic setting, we also highlight a phenomenon absent from same-X self-distillation: at fixed regularization, the PMSD risk is generically non-monotone in the unlabeled aspect ratio, so more unlabeled data need not improve performance (Section 4.3).

• Consistent data-dependent tuning (Section 5). We show that the teacher’s outputs and fresh unlabeled covariates alone do not identify the oracle mixing weight. We then prove that a small independent labeled calibration sample enables consistent estimation in a single post-training step, without additional model fitting (Theorem 5.1).

• Gains in logistic regression (Section 6). Finally, we extend the analysis beyond regression under squared loss by studying binary logistic regression. We show that prediction mixing can strictly outperform both the teacher and the PD student (Theorems 6.1–6.3).

## 2 Related work

Same-X self-distillation. A recent line of work studies self-distillation (SD) in regression settings where the original labeled data are available and the student is retrained on the same design. Mobahi et al. (2020) interpret repeated SD as a regularization mechanism in Hilbert space. Das and Sanghavi (2023) and Pareek et al. (2024) analyze one-step and repeated SD for linear models under fixed-design assumptions. Under random design, Dang et al. (2026) establish pointwise strict improvement guarantees, proportional asymptotic results, and a tuning method for ridge regression. Lecoiu et al. (2026) further show that, for spiked covariance matrices with s spikes, s rounds of self-distillation attain optimal performance among spectral shrinkage estimators. Their results motivate using a different regularization level in each round of self-distillation. Our paper studies a different regime: the prediction-only fresh-X setting, where the original labeled sample is unavailable and the same-design geometric identities no longer apply. We instead ask whether prediction mixing can improve the teacher when its training data and regularization level $\lambda _ { t }$ are unknown and the student penalty $\lambda _ { s } > 0$ is arbitrary. Such pointwise guarantees are important because finding the optimal ridge penalty can be challenging. For example, Stephenson et al. (2021) show that the leave-one-out cross-validation loss is generally neither convex nor quasi-convex as a function of the ridge penalty λ.

Fresh-X pseudo-labeling and pure-distillation. Empirical work shows that training on unlabeled data using pseudo-labels generated by the teacher can improve performance (Xie et al., 2020; Pham et al., 2021). On the theoretical side, pure-distillation on fresh unlabeled covariates has been studied in high-dimensional ridgeless regression (Ildiz et al., 2025) and ridge regression (Moniri and Hassani, 2025). Wu et al. (2026) analyze scaling laws for the teacher and the PD student in random feature ridge regression. These works often consider a student that is stronger than the teacher, for example because it is more overparameterized or has a better regularization mechanism; this regime is known as “weak-to-strong” distillation (Burns et al., 2023). Although the PD student can outperform the teacher, such gains are not guaranteed. For example, in high-dimensional ridge regression, Moniri and Hassani (2025) show that when the teacher is over-regularized, the PD student cannot improve upon it and may perform worse; see Figure 2 for this phenomenon. These works focus primarily on the benefits of pure-distillation in teacher–student transfer, whereas we ask whether combining predictions from the teacher and the PD student can guarantee an improvement over the teacher. We also study how the PMSD risk depends on the fresh unlabeled sample size and how to calibrate the optimal mixing weight post hoc.

Theory of self-distillation in classification. A substantial literature studies the benefits of retraining on the teacher’s pseudo-labels in classification. This includes linear probing on frozen feature backbones (Das and Sanghavi, 2023; Jeong and Chung, 2025) and logistic regression on Gaussian mixture data (Carmon et al., 2019; Javanmard et al., 2025; Das et al., 2025; Takanami et al., 2025; Saglietti and Zdeborová, 2022). In the Gaussian mixture setting, Das et al. (2025) show that retraining with the teacher’s hard labels can improve accuracy under certain conditions on the label noise rate and sample size. In a different direction, Carmon et al. (2019) show that training a student with the teacher’s hard labels on unlabeled data can improve robustness to adversarial examples. For binary and multiclass classification with frozen feature backbones (i.e., linear probing), Das and Sanghavi (2023); Jeong and Chung (2025) show that the pure-distilled student, trained only on the teacher’s soft labels, can tolerate higher label noise rates and improve accuracy over the teacher. Our logistic regression analysis and linear probing experiments (see Section 6) are complementary: we study a prediction mixing mechanism that can improve upon both the teacher and the pure-distilled student.

## 3 Ridge regression

In this section, we introduce prediction-mixed distillation for ridge regression, derive its structural risk decomposition, and obtain deterministic equivalents under proportional asymptotics.

## 3.1 Setup and preliminaries

Let $f _ { \lambda _ { t } } : \mathbb { R } ^ { p } \to \mathbb { R }$ be the teacher ridge predictor trained on an unknown labeled dataset $\mathcal { D } _ { \mathrm { l a b } } : =$ $( X , y ) \in \mathbb { R } ^ { n _ { t } \times p } \times \mathbb { R } ^ { n _ { t } }$ . Here, $X \in \mathbb { R } ^ { n _ { t } \times p }$ is the design matrix with i.i.d. p-dimensional observations $x _ { i } \in \mathbb { R } ^ { p }$ as its rows, and $y \in \mathbb { R } ^ { n _ { t } }$ is the vector of corresponding scalar ground-truth labels $y _ { i } ,$ for $i   =   1 , \ldots , n _ { t }$ . Denote the regularization parameter used by the teacher by $\lambda _ { t }   >   0$ (potentially depending on $\mathcal { D } _ { \mathrm { l a b } } )$ . That is, the teacher ridge predictor is the random function

$$
x \in \mathbb { R } ^ { p } \mapsto f _ { \lambda _ { t } } ( x ) : = x ^ { \top } \operatornamewithlimits { a r g m i n } _ { \beta \in \mathbb { R } ^ { p } } \big \{ \| y - X \beta \| _ { 2 } ^ { 2 } / n _ { t } + \lambda _ { t } \| \beta \| _ { 2 } ^ { 2 } \big \} .\tag{1}
$$

In the prediction-only regime considered here, we can query the teacher at any input but need not know the explicit form of $f _ { \lambda _ { t } }$ or its regularization parameter $\lambda _ { t }$ . Thus, we observe only the teacher’s predictions at the queried points.

Given a fresh sample of unlabeled covariates $\mathcal { D } _ { \mathrm { u n l a b } } : = \widetilde { X } \in \mathbb { R } ^ { n _ { s } \times p }$ consisting of $n _ { s }$ i.i.d. observations that may be out-of-distribution (OOD) relative to the teacher’s training distribution, we query the teacher on this unlabeled set and denote its predictions by $\widehat { y } _ { \lambda _ { t } } : = f _ { \lambda _ { t } } ( \widetilde { X } ) \in \mathbb { R } ^ { n _ { s } }$ . The pure-distilled (PD) student $f _ { \mathsf { p d } , \lambda _ { s } }$ is the ridge predictor trained on $( \widetilde { X } , \widehat { y } _ { \lambda _ { t } } )$ with penalty $\lambda _ { s } > 0 ^ { 1 }$

$$
x \in \mathbb { R } ^ { p } \mapsto f _ { \mathsf { p d } , \lambda _ { s } } ( x ) : = x ^ { \top } \operatornamewithlimits { a r g m i n } _ { \beta \in \mathbb { R } ^ { p } } \big \{ \| \widehat { y } _ { \lambda _ { t } } - \widetilde { X } \beta \| _ { 2 } ^ { 2 } / n _ { s } + \lambda _ { s } \| \beta \| _ { 2 } ^ { 2 } \big \} .\tag{2}
$$

A natural approach to improving the student’s predictive performance is to combine the teacher’s queried predictions with the student’s own PD predictions. We focus on affine mixing strategies, in which the student deploys an affine combination of the available predictions. Specifically, for a mixing parameter $\xi \in \mathbb { R }$ , the prediction-mixed self-distillation (PMSD) student predictor is given by

$$
x \in \mathbb { R } ^ { p } \mapsto f _ { \mathsf { p m s d } , \lambda _ { t } , \lambda _ { s } , \xi } ( x ) : = ( 1 - \xi ) f _ { \lambda _ { t } } ( x ) + \xi f _ { \mathsf { p d } , \lambda _ { s } } ( x ) .\tag{3}
$$

We consider affine rather than convex combinations because negative weights or weights exceeding one may be preferable. Indeed, empirical and theoretical work shows that the optimal mixing weight lies outside the unit interval in many settings (Das and Sanghavi, 2023; Pareek et al., 2024; Dang et al., 2026).

Let $( x _ { 0 } , y _ { 0 } )$ denote an independent test point drawn from the teacher’s training distribution, corresponding to the out-of-sample in-distribution setting. For any predictor $f ,$ define the conditional squared prediction risk

$$
R ( f ) : = \mathbb { E } \big [ ( y _ { 0 } - f ( x _ { 0 } ) ) ^ { 2 } \mid \mathcal { D } _ { \operatorname { l a b } } , \mathcal { D } _ { \operatorname { u n l a b } } \big ] .\tag{4}
$$

For convenience, denote $R ( \lambda _ { t } ) : = R ( f _ { \lambda _ { t } } ) ,   R _ { \mathsf { p d } } ( \lambda _ { s } ) : = R ( f _ { \mathsf { p d } , \lambda _ { s } } )$ , and $R _ { \mathsf { p m s d } } ( \lambda _ { t } , \lambda _ { s } , \xi ) : = R ( f _ { \mathsf { p m s d } , \lambda _ { t } , \lambda _ { s } , \xi } )$ When the regularization parameters are clear from context, we use the shorthand R, $R _ { \mathsf { p d } }$ , and $R _ { \mathsf { p m s d } } .$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>For brevity, we omit the dependence on $\lambda _ { t }$ in the notation for the PD student when the context is clear.</span></small>

## 3.2 Optimal prediction-mixed risk decomposition

We first decompose the optimally mixed PMSD risk in terms of three key quantities: the teacher risk $R ( \lambda _ { t } )$ , the PD student risk $R _ { \mathsf { p d } } ( \lambda _ { s } )$ , and the teacher-student residual correlation

$$
C ( \lambda _ { t } , \lambda _ { s } ) : = \mathbb { E } \big [ ( y _ { 0 } - f _ { \lambda _ { t } } ( x _ { 0 } ) ) ( y _ { 0 } - f _ { \mathsf { p d } , \lambda _ { s } } ( x _ { 0 } ) ) \mid \mathcal { D } _ { \mathrm { l a b } } , \mathcal { D } _ { \mathrm { u n l a b } } \big ] .
$$

Let $\xi ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) \in \operatorname { a r g m i n } _ { \xi \in \mathbb { R } } R _ { \mathsf { p m s d } } ( \lambda _ { t } , \lambda _ { s } , \xi )$ denote the optimal mixing weight, and let $R _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) : =$ $R _ { \mathsf { p m s d } } ( \lambda _ { t } , \lambda _ { s } , \xi ^ { \star } )$ denote the corresponding optimal PMSD risk.

Proposition 3.1 (Optimal prediction-mixed decomposition). Suppose that $\lambda _ { t } ,   \lambda _ { s }$ , and $D ( \lambda _ { t } , \lambda _ { s } ) : =$ $R ( \lambda _ { t } ) + R _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 C ( \lambda _ { t } , \lambda _ { s } )$ are strictly positive. Then,

$$
\begin{aligned} { \xi ^ { * } ( \lambda _ { t } , \lambda _ { s } ) } & { { } = \frac { R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) } { D ( \lambda _ { t } , \lambda _ { s } ) } , } \\ { R _ { \mathsf { p e n s d } } ^ { * } ( \lambda _ { t } , \lambda _ { s } ) } & { { } = R ( \lambda _ { t } ) - \frac { ( R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) ) ^ { 2 } } { D ( \lambda _ { t } , \lambda _ { s } ) } = R _ { \mathsf { p d } } ( \lambda _ { s } ) - \frac { ( R _ { \mathsf { p d } } ( \lambda _ { s } ) - C ( \lambda _ { t } , \lambda _ { s } ) ) ^ { 2 } } { D ( \lambda _ { t } , \lambda _ { s } ) } . } \\ \end{aligned}\tag{5}
$$

The decomposition implies that $\begin{array} { r } { R _ { \mathsf { p m s d } } ^ { \star } \leq \operatorname* { m i n } \{ R , R _ { \mathsf { p d } } \} } \end{array}$ . The gain over the teacher is determined by the magnitude of $R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } )$ , while the sign of this difference determines the sign of $\xi ^ { \star }$ , which may therefore be negative. The denominator is the mean squared difference between the teacher and the PD student:

$$
D ( \lambda _ { t } , \lambda _ { s } ) = R ( \lambda _ { t } ) + R _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 C ( \lambda _ { t } , \lambda _ { s } ) = \mathbb { E } \big [ ( f _ { \lambda _ { t } } ( x _ { 0 } ) - f _ { \mathsf { p d } , \lambda _ { s } } ( x _ { 0 } ) ) ^ { 2 } \mid \mathcal { D } _ { \operatorname { l a b } } , \mathcal { D } _ { \operatorname { u n l a b } } \big ] \geq 0 .
$$

It is zero if and only if $f _ { \lambda _ { t } }$ and $f _ { \mathsf { p d } , \lambda _ { s } }$ coincide almost surely on the test distribution, in which case $R _ { \mathsf { p m s d } } \equiv R \equiv R _ { \mathsf { p d } }$ for all ξ, so any $\xi$ is trivially optimal. Hence the assumption $D > 0$ is mild.

## 3.3 Proportional asymptotics under general anisotropic covariance

In this subsection, we derive deterministic equivalents for the optimal mixing weight and the conditional PMSD risk in the proportional asymptotic regime, where $n _ { t } , n _ { s } , p \to \infty$ at the same rate.

Throughout, we assume that the teacher’s training data $\{ ( x _ { i } , y _ { i } ) \} _ { i = 1 } ^ { n _ { t } }$ are i.i.d. samples from a distribution satisfying the standard assumptions used in the random matrix analysis of highdimensional regression (Hastie et al., 2022; Bartlett et al., 2021). We further assume that the fresh unlabeled covariates $\{ \widetilde { x } _ { i } \} _ { i = 1 } ^ { n _ { s } }$ are i.i.d. samples whose population covariance matrix is simultaneously diagonalizable with the population covariance matrix of the teacher’s covariates $\{ x _ { i } \} _ { i = 1 } ^ { n _ { t } } ;$ equivalently, the two covariance matrices commute. This assumption of simultaneous diagonalizability across covariate sources has also been considered in the transfer learning literature (Mallinar et al., 2024; Song et al., 2024).

Assumption A (Data distribution). We assume the following about the data distribution.

(a) The training covariates $X \sim P _ { x } ^ { \otimes n _ { t } }$ <sub>admit</sub> the representation $X = Z \Sigma _ { t } ^ { 1 / 2 }$ , where $\Sigma _ { t } \in \mathbb { R } ^ { p \times p }$ is deterministic and positive definite, with eigenvalues bounded away from 0 and $\infty$ , and $Z \in \mathbb { R } ^ { n _ { t } \times p }$ has i.i.d. entries with mean $0 ,$ variance 1, and uniformly bounded $(4 + \mu)  -th$ moment for some $\mu > 0$

(b) The fresh unlabeled covariates $\widetilde { X } \sim \widetilde { P } _ { x } ^ { \otimes n _ { s } }$ <sub>admit</sub> the representation $\widetilde { X } = \widetilde { Z } \Sigma _ { s } ^ { 1 / 2 }$ , where $\Sigma _ { s } \in \mathbb { R } ^ { p \times p }$ is deterministic and positive definite, with eigenvalues bounded away from 0 and $\infty$ . Moreover,

![](images/page_6_chart_0.jpg)

(a) Theoretical versus empirical risks and mixing weights.

![](images/page_6_chart_2.jpg)

(b) Same-λ balanced regime with $\gamma _ { t } = \gamma _ { s }$

Figure 3: Setting: $\Sigma _ { t } = \Sigma _ { s }$ and $\lambda _ { t } = \lambda _ { s } = \lambda$ . Both panels use an AR1 covariance design, and the true signal $\beta$ aligns with the top eigenvectors of $\Sigma _ { t }$ . We set $p = 2 0 0$ $n _ { t } = n _ { s } = 4 0 0$ , and $\sigma ^ { 2 } = 1$ in both panels; the right panel has $r ^ { 2 } = 1$ . Similar figures with $\Sigma _ { t } \neq \Sigma _ { s }$ and $\lambda _ { t } \neq \lambda _ { s }$ appear in Section I.3.

$\widetilde { Z } \in \mathbb { R } ^ { n _ { s } \times p }$ has i.i.d. entries with mean 0, variance 1, and uniformly bounded $( 4 + \widetilde { \mu } )$ -th moment for some $\widetilde { \mu } > 0$

(c) $\Sigma _ { t }$ and $\Sigma _ { s }$ are simultaneously diagonalizable, i.e., there exists an orthogonal matrix $U \in \mathbb { R } ^ { p \times p }$ such that $\Sigma _ { t } = U ^ { \top } \operatorname { d i a g } ( \sigma _ { 1 } , \ldots , \sigma _ { p } ) U$ and $\Sigma _ { s } = U ^ { \top } \operatorname { d i a g } ( \widetilde { \sigma } _ { 1 } , \ldots , \widetilde { \sigma } _ { p } ) U$

(d) The training labels $y \sim P _ { y }$ have mean 0 and uniformly bounded $( 4 + \nu )$ -th moment for some $\nu > 0$

Key quantities and notation. We define the population projection and variance parameters as $\beta : = \Sigma _ { t } ^ { - 1 } \mathbb { E } [ x y ]$ and $\sigma ^ { 2 } : = \operatorname { V a r } ( y - x ^ { \top } \beta )$ , respectively. The signal energy is $r ^ { 2 } : = \| \beta \| _ { 2 } ^ { 2 }$ and snr := $r ^ { 2 } / \sigma ^ { 2 }$ . Denote the labeled and unlabeled data aspect ratios $\gamma _ { t } : = p / n _ { t }$ and $\gamma _ { s } : = p / n _ { s } ,$ respectively. We introduce several scalar quantities to characterize the limiting risk. Let ${ \overline { { \operatorname { t r } } } } ( A ) : = \operatorname { t r } ( A ) / p$ denote the normalized trace. For any fixed $\lambda _ { t } > 0$ and $\lambda _ { s } > 0$ , define $\kappa _ { t } = \kappa _ { t } ( \lambda _ { t } ) > 0$ and $\kappa _ { s } = \kappa _ { s } ( \lambda _ { s } ) > 0$ as the unique solutions to the corresponding fixed-point equations,

$$
\kappa _ { t } = \lambda _ { t } + \gamma _ { t } \kappa _ { t } \overline { { \operatorname { t r } } } \big ( \Sigma _ { t } ( \Sigma _ { t } + \kappa _ { t } I _ { p } ) ^ { - 1 } \big ) \quad { \operatorname { a n d } } \quad \kappa _ { s } = \lambda _ { s } + \gamma _ { s } \kappa _ { s } \overline { { \operatorname { t r } } } \big ( \Sigma _ { s } ( \Sigma _ { s } + \kappa _ { s } I _ { p } ) ^ { - 1 } \big ) ,\tag{6}
$$

respectively, and let $G _ { t } = ( \Sigma _ { t } + \kappa _ { t } I _ { p } ) ^ { - 1 }$ and $G _ { s } = ( \Sigma _ { s } + \kappa _ { s } I _ { p } )$ <sup>−1</sup> be the associated resolvents. For fixed $\left( \Sigma _ { t } , \gamma _ { t } \right)$ and $( \Sigma _ { s } , \gamma _ { s } )$ , the maps $\lambda _ { t } \mapsto \kappa _ { t }$ and $\lambda _ { s } \mapsto \kappa _ { s }$ are both one-to-one on $( 0 , \infty )$ . Finally, for $i , j \geq 0$ , define the mixed signal-covariance alignment and trace functionals as

$$
q _ { i , j } : = \beta ^ { \top } G _ { t } ^ { i } G _ { s } ^ { j } \Sigma _ { t } \thinspace \beta , \qquad \widetilde { q } _ { i , j } : = \beta ^ { \top } G _ { t } ^ { i } G _ { s } ^ { j } \Sigma _ { s } \thinspace \beta , \qquad t _ { i , j } : = \gamma _ { t } \overline { { \operatorname { t r } } } ( \Sigma _ { t } ^ { 2 } G _ { t } ^ { i } G _ { s } ^ { j } ) ,\tag{7}
$$

and set $b _ { t } : = ( 1 - t _ { 2 , 0 } ) ^ { - 1 }$ and $b _ { s } : = \big ( \gamma _ { s }   \overline { { \operatorname { t r } } } ( \Sigma _ { s } \Sigma _ { t } G _ { s } ^ { 2 } ) \big ) / \big ( 1 - \gamma _ { s }   \overline { { \operatorname { t r } } } ( \Sigma _ { s } ^ { 2 } G _ { s } ^ { 2 } ) \big )$

Our first result states that the three oracle ingredients in Proposition 3.1 have deterministic equivalents, in the sense defined in Section C.5, under general anisotropic covariance and deterministic signal. The exact closed forms are more algebraically involved than those for same-X ridge distillation in Dang et al. (2026) because they involve two coupled resolvents, but remain explicit in terms of finitely many traces of functions of $( G _ { t } , G _ { s } , \Sigma _ { t } , \Sigma _ { s } )$ and finitely many quadratic forms $\beta ^ { \top } f ( \Sigma _ { t } , \Sigma _ { s } ) \beta$

Theorem 3.2 (General anisotropic risk asymptotics). Under Assumption $\mathrm { A } ,$ for fixed $\lambda _ { t } > 0$ and $\lambda _ { s }   >   0$ 9 as $n _ { t } , n _ { s } , p   \to   \infty$ with $0 <$ lim inf $\gamma _ { t } \leq$ lim sup $\gamma _ { t }   <   \infty$ and $0 <$ lim inf $\gamma _ { s } \leq$ lim sup $\gamma _ { s } < \infty$ , we have

$$
R ( \lambda _ { t } ) \overset { \operatorname { p } } { \to } \mathcal { R } ( \lambda _ { t } ) , \qquad R _ { \operatorname { \mathsf { p d } } } ( \lambda _ { s } ) \overset { \operatorname { p } } { \to } \mathcal { R } _ { \operatorname { \mathsf { p d } } } ( \lambda _ { s } ) , \qquad C ( \lambda _ { t } , \lambda _ { s } ) \overset { \operatorname { p } } { \to } \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) ,\tag{8}
$$

where

$$
\mathcal { R } ( \lambda _ { t } ) = \sigma ^ { 2 } + \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 0 } ,
$$

$$
\begin{aligned} { \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \sigma ^ { 2 } + \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 0 } - \kappa _ { s } ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } ) , } \\ \end{aligned}
$$

$$
\mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) = \kappa _ { s } ^ { 2 } \Big ( q _ { 0 , 2 } + b _ { s } \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } ( q _ { 1 , 2 } + b _ { s } \widetilde { q } _ { 1 , 2 } ) + \kappa _ { t } ^ { 2 } ( q _ { 2 , 2 } + b _ { s } \widetilde { q } _ { 2 , 2 } )
$$

$$
\begin{aligned} { } & { { } + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \operatorname { \overline { { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) \Big ) - \mathcal { R } ( \lambda _ { t } ) + 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) . } \\ \end{aligned}
$$

In the nontrivial case $r ^ { 2 } + \sigma ^ { 2 } > 0$ the limiting denominator $\mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ strictly larger than 0, and

$$
\xi ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) \overset { \operatorname { p } } { \to } \frac { \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } { \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } ,\tag{9}
$$

$$
R _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) \overset { \operatorname { p } } { \to } \mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) : = \mathcal { R } ( \lambda _ { t } ) - \frac { \big ( \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \big ) ^ { 2 } } { \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } .\tag{10}
$$

As shown in Figure $3 { \mathrm { a } } .$ , the theoretical predictions closely align with the empirical risks even at moderate values of $n _ { t } ,   n _ { s } ,$ , and $p .$

## 4 Strict improvement and non-monotonicity

Using the risk characterization from Section 3, we now study two qualitative questions: when the PMSD student strictly improves upon the teacher and the pure-distilled student, and how its optimal risk depends on the amount of fresh unlabeled data.

## 4.1 Strict improvement over the teacher

Leveraging the deterministic equivalents from Theorem 3.2, we study when the PMSD student strictly improves upon the teacher. Equation (10) shows that the PMSD risk is asymptotically strictly less than the teacher risk whenever

$$
\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \neq 0 ,\tag{11}
$$

and the two risks coincide otherwise. Thus, characterizing when the PMSD student fails to improve upon the teacher amounts to understanding when $\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ vanishes.

Since $\Sigma _ { t }$ and $\Sigma _ { s }$ are simultaneously diagonalizable, let $\Sigma _ { t } \: = \: U ^ { \top } \operatorname { d i a g } ( \sigma _ { 1 } , \ldots , \sigma _ { p } ) U$ and $\Sigma _ { s } \; = \;$ $U ^ { \top } \operatorname { d i a g } ( \widetilde { \sigma } _ { 1 } , \ldots , \widetilde { \sigma } _ { p } ) U$ be their eigendecompositions. Define the squared signal-covariance alignment by $v _ { i } : = ( ( U \beta ) _ { i } ) ^ { 2 }$ for $i \in [ p ]$ . Let m and $\widetilde { m } ( 1 \leq m , \widetilde { m } \leq p )$ denote the number of distinct eigenvalues of $\Sigma _ { t }$ and $\Sigma _ { s }$ , respectively. Write $\{ \widetilde { \sigma } _ { ( 1 ) } , \ldots , \widetilde { \sigma } _ { ( \widetilde { m } ) } \}$ for the corresponding set of distinct eigenvalues of $\Sigma _ { s }$ , with $\widetilde { \sigma } _ { ( 1 ) } \leq \cdots \leq \widetilde { \sigma } _ { ( \widetilde { m } ) }$ . The term $\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ can be rewritten as follows (see Section D.2):

$$
\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \sum _ { i = 1 } ^ { p } \frac { c _ { i } } { \widetilde { \sigma } _ { i } + \kappa _ { s } } = \sum _ { j = 1 } ^ { \widetilde { m } } \frac { d _ { j } } { \widetilde { \sigma } _ { ( j ) } + \kappa _ { s } } ,\tag{12}
$$

where

$$
c _ { i } : = \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } \bigg ( \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } - v _ { i } \bigg ) , \qquad i = 1 , \dots , p ,\tag{13}
$$

$$
d _ { j } : = \sum _ { k : \widetilde { \sigma } _ { k } = \widetilde { \sigma } _ { ( j ) } } c _ { k } , \qquad j = 1 , \ldots , \widetilde { m } .\tag{14}
$$

For a fixed and unknown $\lambda _ { t } > 0$ used by the teacher, we are interested in the choices of $\lambda _ { s } > 0$ for which the PMSD student strictly improves upon the teacher. Hence, we study the cardinality of the set of $\lambda _ { s }$ for which there is no strict improvement at a given $\lambda _ { t } ,$ which we call the “student-tie” set:

$$
\Lambda _ { s } ( \lambda _ { t } ) : = \{ \lambda _ { s } > 0 : \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = 0 \} .
$$

Fix $\lambda _ { t }$ and suppose that $\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ is not identically zero as a function of $\lambda _ { s } .$ Setting the right-hand side of (12) to zero and clearing the denominators gives

$$
\sum _ { j = 1 } ^ { \widetilde { m } }   d _ { j } \prod _ { k \neq j } ( \widetilde { \sigma } _ { ( k ) } + \kappa _ { s } ) = 0 ,
$$

which is a polynomial equation in $\kappa _ { s }$ of degree at most $\widetilde { m } - 1$ . The one-to-one correspondence between $\lambda _ { s }$ and $\kappa _ { s }$ in equation (6) implies that there are at most $\widetilde { m } - 1$ values of $\lambda _ { s }$ for which $\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = 0$ . Therefore, $| \Lambda _ { s } ( \lambda _ { t } ) | \leq \widetilde { m } - 1$ in this case.

On the other hand, if, for a given $\lambda _ { t }$ , the gap $\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ is identically zero as a function of $\lambda _ { s } ,$ then the PMSD student cannot improve upon the teacher for any choice of $\lambda _ { s }$ . Equivalently, $\Lambda _ { s } ( \lambda _ { t } ) = \mathbb { R } ^ { + }$ . We call this the “teacher-degeneracy” set:

$$
\Lambda _ { t } : = \{ \lambda _ { t } > 0 : \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = 0 \mathrm { ~ f o r ~ a l l ~ } \lambda _ { s } > 0 \} .
$$

Proposition 4.1 (Upper bound on teacher-degeneracy set size). $\lambda _ { t }$ belongs to $\Lambda _ { t }$ if and only if $d _ { j }   =   0$ for every $j   \in   [ \widetilde { m } ]$ , where the $d _ { j }$ are defined in (14). Moreover, in the nontrivial case $\stackrel { \circ } { r ^ { 2 } + \sigma ^ { 2 } } > 0$ , a crude upper bound on $| \Lambda _ { t } |$ is 4m − 1, where m is the number of distinct eigenvalues of $\Sigma _ { t }$

Generally, this degeneracy condition requires $\lambda _ { t }$ to satisfy a specific system of $\widetilde { m }$ equations determined jointly by the covariance structure of $\Sigma _ { t } ,$ the signal-covariance alignment, and the noise variance $\sigma ^ { 2 }$ The bound on $| \Lambda _ { t } |$ is crude, as it uses only the weaker necessary condition

$$
\sum _ { j = 1 } ^ { \widetilde { m } } d _ { j } = 0 ,
$$

which holds whenever $\lambda _ { t } \in \Lambda _ { t }$ . When $\lambda _ { t } \notin \Lambda _ { t } ,$ we further bound the size of the “student- $\mathrm { t i e } ^ { \flat }$ set $\Lambda _ { s } ( \lambda _ { t } )$ as follows.

Proposition 4.2 (Upper bound on student-tie set size). For any $\lambda _ { t } \notin \Lambda _ { t } ,$ , the cardinality of $\Lambda _ { s } ( \lambda _ { t } )$ is bounded above by the number of sign changes in the sequence $\{ d _ { 1 } , \ldots , d _ { \widetilde { m } } \}$ after deleting zero entries, where the $d _ { j }$ are defined in (14).

Thus, under the mild nondegeneracy condition $\lambda _ { t } \notin \Lambda _ { t } ,$ the deterministic equivalent of the optimal PMSD risk is strictly smaller than that of the teacher for almost every $\lambda _ { s } .$ Equivalently, the two risks can tie only at finitely many values of $\lambda _ { s }$ for each fixed $p .$ When $\Sigma _ { s }$ has p distinct eigenvalues,

$$
d _ { j } = c _ { j } = \frac { \kappa _ { t } \sigma _ { j } ^ { 2 } } { ( \sigma _ { j } + \kappa _ { t } ) ^ { 2 } } \bigg ( \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } - v _ { j } \bigg ) , \quad j = 1 , \ldots , p ,
$$

Thus, many sign changes in the sequence $\{ d _ { 1 } , \ldots , d _ { p } \}$ can occur only if the sequence $\{ v _ { 1 } , \ldots , v _ { p } \}$ oscillates repeatedly across the exact threshold $\frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } { + } \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } }$ , which is typically a restrictive configuration. For common covariance-signal models, we obtain the following stronger guarantees.

## 4.1.1 In-distribution fresh unlabeled covariates

First, consider fresh unlabeled covariates drawn from the teacher’s training distribution, so that $\Sigma _ { s } = \Sigma _ { t }$

Corollary 4.3. Assume $\Sigma _ { s } = \Sigma _ { t }$ . The following guarantees of strict improvement hold.

(a) For an isotropic design $\Sigma _ { t } = I _ { p }$ with $r ^ { 2 } > 0$ , when

$$
\lambda _ { t } \notin \Lambda _ { t } = \{ \gamma _ { t } \sigma ^ { 2 } / r ^ { 2 } \} ,
$$

we have $\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) < \mathcal { R } ( \lambda _ { t } )$ for all $\lambda _ { s } > 0$

(b) For a spiked covariance model with s spikes, when

$$
\lambda _ { t } \notin \Lambda _ { t } = \{ \lambda : d _ { j } ( \lambda ) = 0 { \mathrm { ~ f o r ~ e v e r y ~ } } j \in [ s + 1 ] \} ,
$$

the inequality $\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) < \mathcal { R } ( \lambda _ { t } )$ fails for at most s values of $\lambda _ { s } > 0$

(c) For $\Sigma _ { t } = U ^ { \top } \operatorname { d i a g } ( \sigma _ { 1 } , \ldots , \sigma _ { p } ) U$ with p distinct eigenvalues satisfying $\sigma _ { 1 } < \cdots < \sigma _ { p } ,$ suppose the signal alignment is monotone along the spectrum and that there exists an i such that

$$
v _ { i } \neq \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } .
$$

Then $\lambda _ { t } \notin \Lambda _ { t } ,$ , and $\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) < \mathcal { R } ( \lambda _ { t } )$ fails for at most one $\lambda _ { s } > 0$

For example, in the isotropic design setting, the “teacher-degeneracy” set is the singleton $\Lambda _ { t } = \{ \lambda _ { t } ^ { \star } \}$ where $\lambda _ { t } ^ { \star } = \gamma _ { t } \sigma ^ { 2 } / r ^ { 2 }$ is the ridge-optimal value. Consequently, the PMSD student does not strictly improve upon the optimally tuned teacher, but it does improve for every other $\lambda _ { t } > 0$ and any choice of $\lambda _ { s } > 0$ . Figure 2a illustrates this property on the Blog Feedback dataset, using fresh unlabeled covariates taken from the same data pool as the teacher’s data (but with different samples).

As another consequence of Theorem 3.2, when the fresh sample size matches the teacher’s sample size and the same regularization is used, fresh-X prediction mixing recovers the tangent identity that drives strict improvement in same-X, same-λ ridge self-distillation in Dang et al. (2026).

Corollary 4.4 (Same-λ balanced regime). Assume $\Sigma _ { s } = \Sigma _ { t }$ . If $\lambda _ { t } = \lambda _ { s } = \lambda$ and $\gamma _ { s } = \gamma _ { t }$ , then $\kappa _ { s } = \kappa _ { t } = \kappa$ and the fresh-X optimal mixing asymptotically matches the same-X ridge geometry. In

![](images/page_10_chart_0.jpg)

![](images/page_10_chart_1.jpg)

(a) $n _ { t } = 4 0 0 ,   n _ { s } = 8 0 0 ,   p = 9 9 .$

(b) $n _ { t } = 2 6 1 9 ,   n _ { s } = 5 2 4 0 ,   p = 2 8 0 .$

Figure 4: PMSD using fresh covariates from an isotropic Gaussian distribution on realworld regression tasks. $\mathrm { A t }$ each value of $\lambda _ { t }$ , the student penalty $\lambda _ { s }$ is tuned separately over a grid for the PD and PMSD students.

particular,

$$
\mathcal { R } ( \lambda ) - \mathcal { C } ( \lambda , \lambda ) = - \frac { \kappa } { 2 b _ { t } ^ { 2 } }   \mathcal { R } ^ { \prime } ( \lambda ) .\tag{15}
$$

Hence, whenever $\mathcal { R } ^ { \prime } ( \lambda ) \neq 0 ,   \mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda , \lambda ) < \mathcal { R } ( \lambda ) \mathrm { ~ a n d ~ } \mathrm { s i g n } \big ( \xi ^ { \star } ( \lambda , \lambda ) \big ) = - \mathrm { s i g n } \big ( \mathcal { R } ^ { \prime } ( \lambda ) \big )$

The deterministic limiting risks and the sign rule for the mixing weight in this same-λ balanced regime are illustrated in Figure 3b: (i) the PMSD and teacher risks coincide only at the teacher’s stationary point, and (ii) the sign of the optimal mixing weight is opposite to the sign of the derivative of the teacher risk curve.

## 4.1.2 Out-of-distribution fresh unlabeled covariates

In many settings, we may not know $\Sigma _ { t }$ or have access to fresh covariates from the same distribution as the teacher’s training data. A simple and practical alternative is to sample the fresh unlabeled covariates from an isotropic distribution, which commutes with any $\Sigma _ { t }$ . In this case, we obtain the following strict improvement guarantee.

Corollary 4.5. Assume $\Sigma _ { s } = I _ { p }$ . For any $\lambda _ { t } > 0$ such that $\textstyle \sum _ { i = 1 } ^ { p } c _ { i } \neq 0$ , we have $\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) <$ $\mathcal { R } ( \lambda _ { t } )$ for all $\lambda _ { s } > 0$

To see this, setting $\Sigma _ { s } = I _ { p }$ in equation (12) gives

$$
\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \frac { \sum _ { i = 1 } ^ { p } c _ { i } } { 1 + \kappa _ { s } } .\tag{16}
$$

Thus, if $\begin{array} { r } { d _ { 1 } = \sum _ { i = 1 } ^ { p } c _ { i } \neq 0 } \end{array}$ , strict improvement holds for every $\lambda _ { s } > 0$ . If $d _ { 1 } = 0$ , the two risks tie for all $\lambda _ { s }$ . For example, Corollary 4.3 shows that when $\Sigma _ { t } = I _ { p } ,$ , this degeneracy occurs only at the ridge-optimal value $\lambda _ { t } ^ { \star }$ . More generally, the “teacher-degeneracy” condition can be rewritten as

$$
\sum _ { i = 1 } ^ { p } \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } \bigg ( \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } - v _ { i } \bigg ) = 0 ,\tag{17}
$$

which is a polynomial in $\kappa _ { t }$ with degree at most 4m − 1 (see Section D.1).

We now compare the “teacher-degeneracy” condition with the stationary points of the teacher risk function to see whether isotropic fresh covariates can improve upon a tuned teacher. By equation (58), the stationary condition $\mathcal { R } ^ { \prime } ( \lambda _ { t } ) = 0$ is equivalent to

$$
\sum _ { i = 1 } ^ { p } \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 3 } } \bigg ( \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } - v _ { i } \bigg ) = 0 .\tag{18}
$$

Therefore, strict improvement over a teacher at its stationary point fails if and only if both equations (17) and (18) hold. Equivalently,

$$
\frac { \displaystyle \sum _ { i = 1 } ^ { p } \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } v _ { i } } { \displaystyle \sum _ { i = 1 } ^ { p } \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } } = \frac { \displaystyle \sum _ { i = 1 } ^ { p } \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 3 } } v _ { i } } { \displaystyle \sum _ { i = 1 } ^ { p } \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 3 } } } = \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } .\tag{19}
$$

In general, this imposes a strong alignment condition: two different weighted averages of the squared signal-alignment values $\{ v _ { i } \} _ { i = 1 } ^ { p }$ must equal the same threshold. Thus, we expect this simultaneous equality to be non-generic unless the covariance or signal alignment has special structure.

We illustrate the benefit of the PMSD student using isotropic fresh unlabeled covariates on real-world regression tasks in Figure 4. Additional experiments appear in Section I.1.

## 4.2 Strict improvement over the pure-distilled student

To compare the PMSD student with the pure-distilled student, we use a decomposition analogous to equation (10):

$$
\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \frac { \big ( \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \big ) ^ { 2 } } { \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } .\tag{20}
$$

Thus, the PMSD student strictly improves upon the PD student whenever

$$
\mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \neq 0 .
$$

Since this condition is quite involved, we specialize to the isotropic design setting, where it admits a clean characterization.

Proposition 4.6 (Strict improvement over the PD student). Assume $\Sigma _ { t } = \Sigma _ { s } = I _ { p }$ and $r ^ { 2 } + \sigma ^ { 2 } > 0$ Then, for any $\lambda _ { t } > 0$ , there are at most two values of $\lambda _ { s } > 0$ satisfying $\mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = 0$

Consequently, in the isotropic setting, the PMSD student strictly improves upon the PD student for all but at most two choices of $\lambda _ { s } > 0$

## 4.3 Non-monotonicity in the amount of unlabeled data

A natural question is whether increasing the amount of fresh unlabeled data always improves the PMSD student. In the proportional regime, this amounts to fixing the labeled aspect ratio $\gamma _ { t }$ and studying the optimal PMSD risk as a function of $\gamma _ { s }$ , where smaller $\gamma _ { s }$ corresponds to more unlabeled data. We specialize to the same-λ isotropic setting for this analysis. Surprisingly, for a fixed $\lambda _ { t } = \lambda _ { s } = \lambda$ , the optimal PMSD risk is not globally monotone in $\gamma _ { s }$ . Non-monotone risk profiles as functions of aspect ratio are well documented in high-dimensional prediction, and subsamplingand aggregation-based procedures can sometimes restore monotonicity (Patil et al., 2022a, 2023). The phenomenon here is different: the labeled training sample and teacher remain fixed, while only the amount of fresh unlabeled data varies. Even so, the optimal PMSD risk has a simple one-dimensional structure and is unimodal in $\gamma _ { s } .$ See Section H.1 for the formal result and Figure 5 for illustrations from synthetic and real data experiments.

![](images/page_12_chart_0.jpg)

(a) Ridge regression on the Blog Feedback dataset with $p = 2 8 0$ , $n _ { t } = 2 6 1 9$

![](images/page_12_chart_2.jpg)

![](images/page_12_chart_3.jpg)

(b) Linear probing on Caltech-101 using pretrained $\mathrm { R e s N e t { - } 3 4 }$ features with $p   =   5 1 2 .$ $n _ { t }   =   1 5 0 0$ $n _ { \mathrm { c a l } } = 5 0 0$ , and corruption rate $\rho = 0 . 4 ;$ see Section 6 for definitions.

(c) Same-λ isotropic design and isotropic signal. Setting: $\lambda = 0 . 2$ $p   =   4 0 0$ $n _ { t }   =   8 0 0$ , and $r ^ { 2 } =$ $\sigma ^ { 2 } = 1$

Figure 5: Non-monotonicity of the PMSD risk with the amount of fresh unlabeled data in the same- $\cdot \lambda ,$ in-distribution setting.

## 5 Data-dependent tuning

The results in Section 4 demonstrate the benefits of fresh-X distillation with optimal prediction mixing $\xi ^ { \star }$ . However, the deterministic equivalents in Theorem 3.2 depend on population quantities that are unknown in practice, such as the covariance spectrum and signal-covariance alignment. In this section, we study how to tune the mixing weight ξ. We show that fresh unlabeled samples alone are insufficient, whereas an independent labeled calibration set facilitates consistent tuning.

Recall that the optimal oracle mixing weight from Proposition 3.1 depends on residual correlations with the unknown response. Thus, in the fully prediction-only regime, unlabeled covariates and teacher outputs alone are insufficient to identify $\xi ^ { \star }$ . This is an information-theoretic limitation, not a computational one. To see this, fix the observed teacher predictor $f$ and the induced fresh-X PD student $f _ { \mathsf { p d } }$ . These predictors are observable in the prediction-only setting, while the response law is not. Consider two response models with the same covariate distribution: $y = f(x) + \varepsilon$ and $y   =   f _ { \mathsf { p d } } ( x ) + \varepsilon ,$ , where $\varepsilon$ is mean-zero noise independent of $x .$ Their oracle mixing weights are $\xi ^ { \star }   =   0$ and $\xi ^ { \star } = 1$ , respectively. Therefore, no estimator based only on unlabeled samples and teacher queries can be uniformly consistent for $\xi ^ { \star }$ . We give a formal non-identifiability statement in Section H.2.

However, ξ⋆can be consistently estimated using an independent labeled calibration set $\mathcal { D } _ { \mathrm { c a l } } : =$ $\{ ( x _ { i } ^ { \mathrm { c a l } } , y _ { i } ^ { \mathrm { c a l } } ) \} _ { i = 1 } ^ { n _ { \mathrm { c a l } } }$ , which is used only for evaluation and not retraining. Conditional on the teacher predictor and fresh unlabeled data, both f and $f _ { \mathsf { p d } }$ are fixed predictors. For an independent test point $( x , y )$ drawn from the target distribution, define the residuals $e : = y - f ( x )$ and $e ^ { \mathsf { p d } } : = y - f _ { \mathsf { p d } } ( x )$ Define the calibration residuals

![](images/page_13_chart_0.jpg)

![](images/page_13_chart_1.jpg)

![](images/page_13_chart_2.jpg)

(a) $p = 5 1 2 ,$ $n _ { t } = 2 0 0 0$ $n _ { s } = 4 0 0 0 ,$ ,(b) p = 280, $n _ { t } = 2 6 1 9$ $n _ { s } = 5 2 4 0 ,$ (c) $p \; = \; 5$ $n _ { t } \; = \; 1 5 0 .$ $n _ { s } \; = \; 1 5 0 ,$ $n _ { \mathrm { c a l } } = 2 0 0 .$ <sup>n</sup>cal = 524. <sup>n</sup>cal = 76.

Figure 6: PMSD risk estimated using a small calibration set of size $n _ { \mathrm { c a l } }$ on real datasets. We use the same-λ setting with $\lambda _ { t } = \lambda _ { s } = \lambda$

$$
\widehat { e } _ { i } : = y _ { i } ^ { \mathrm { c a l } } - f ( x _ { i } ^ { \mathrm { c a l } } ) \quad \mathrm { a n d } \quad \widehat { e } _ { i } ^ { \mathsf { p d } } : = y _ { i } ^ { \mathrm { c a l } } - f _ { \mathsf { p d } } ( x _ { i } ^ { \mathrm { c a l } } ) ,
$$

and estimate the three oracle quantities by

$$
\widehat { R } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } ( \widehat { e } _ { i } ) ^ { 2 } , \qquad \widehat { R } _ { \mathsf { p d } } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } ( \widehat { e } _ { i } ^ { \mathsf { p d } } ) ^ { 2 } , \qquad \widehat { C } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } \widehat { e } _ { i } \widehat { e } _ { i } ^ { \mathsf { p d } } .
$$

Define the one-shot plug-in calibration estimators of $\xi ^ { \star }$ and $R _ { \mathsf { p m s d } } ^ { \star }$ by

$$
\widehat { \xi } _ { \mathrm { c a l } } ^ { \star } : = \frac { \widehat { R } ^ { \mathrm { c a l } } - \widehat { C } ^ { \mathrm { c a l } } } { \widehat { R } ^ { \mathrm { c a l } } + \widehat { R } _ { \mathsf { p d } } ^ { \mathrm { c a l } } - 2 \widehat { C } ^ { \mathrm { c a l } } } , \quad \mathrm { a n d } \quad \widehat { R } _ { \mathsf { p m s d , c a l } } ^ { \star } : = \widehat { R } ^ { \mathrm { c a l } } - \frac { ( \widehat { R } ^ { \mathrm { c a l } } - \widehat { C } ^ { \mathrm { c a l } } ) ^ { 2 } } { \widehat { R } ^ { \mathrm { c a l } } + \widehat { R } _ { \mathsf { p d } } ^ { \mathrm { c a l } } - 2 \widehat { C } ^ { \mathrm { c a l } } } .\tag{21}
$$

The next result establishes their consistency.

Theorem 5.1 (Calibration consistency). Fix the teacher and the fresh unlabeled sample, and suppose the oracle denominator $D : = R   +   R _ { \mathsf { p d } }   -   2 C$ is bounded away from zero. If the calibration sample is independent, $n _ { \mathrm { c a l } } \to \infty$ and the conditional variances of $( e ) ^ { 2 } ,   ( e ^ { \mathsf { p d } } ) ^ { 2 }$ and $e e ^ { \mathsf { p d } }$ are uniformly bounded, then

$$
\widehat { \xi } _ { \operatorname { c a l } } ^ { \star } - \xi ^ { \star } \xrightarrow { \operatorname { p } } 0 , \qquad \widehat { R } _ { \operatorname { p m s d } , \operatorname { c a l } } ^ { \star } - R _ { \operatorname { p m s d } } ^ { \star } \xrightarrow { \operatorname { p } } 0 .
$$

Moreover, the same convergence holds uniformly over any fixed finite collection of candidate students under the corresponding uniform conditions.

The assumptions required for consistency are minimal. Because the calibration set estimates only the risk and residual correlation of fixed predictors, no asymptotic condition involving $p / n _ { \mathrm { c a l } }$ is required. For consistency, $n _ { \mathrm { c a l } }$ need only diverge, regardless of the growth rate of $p .$ Computationally, tuning ξ is inexpensive: after training the PD student once, (21) requires only evaluating the two predictors on the calibration points and computing three empirical averages. The uniform finite-candidate statement also allows the same calibration set to choose among finitely many student penalties $\lambda _ { s }$ or unlabeled sample sizes $n _ { s } .$ . Figure 6 illustrates calibration-based tuning with small labeled samples on real datasets. Reducing the label cost of this calibration step through alternative sampling or model-assisted evaluation schemes is a natural direction for future work (Fogliato et al., 2024).

## 6 Logistic regression

We now turn to the fresh-X prediction-only setting for logistic regression with cross-entropy loss. Our goal is to show that the PMSD student can strictly outperform both the teacher and the PD student.

Setting. A theoretical analysis of self-distillation for classification is more challenging than for regression. To streamline the presentation, we adopt the setting of Das and Sanghavi (2023); Jeong and Chung (2025), which we review here. We study a binary classification problem in which each instance $x \in \mathcal { X }$ has a ground-truth label $y(x) \in \{0,1\}$ . Let $\mathcal { P }$ denote the underlying distribution on $\mathcal { X } .$ We have access to an unlabeled dataset $\mathcal { D } _ { \mathrm { u n l a b } } = \{ x _ { i } \} _ { i = 1 } ^ { 2 n }$ consisting of 2n i.i.d. draws from $\mathcal { P }$ . The corresponding labels $y _ { i } : = y ( x _ { i } )$ are deterministic functions of the instances but are unobserved. We assume that the dataset is balanced and index the observations so that $y _ { i } = 1$ for $i \in \mathcal { S } _ { 1 } : = \{ 1 , \ldots , n \}$ and $y _ { i } = 0$ for $i \in \mathcal { S } _ { 0 } : = \{ n + 1 , \ldots , 2 n \}$

Teacher. We have access to a teacher classifier that returns a hard label ${ \widehat { y } } ( x )   \in   \{ 0 , 1 \}$ for any $x \in \mathcal { X }$ . Although its form is unknown, we can query its predictions. Suppose that its population classification error is the same within each class and equals an unknown $\rho \in ( 0 , 1 )$ :

$$
\mathbb { P } _ { x \sim \mathcal { P } } \big ( \widehat { y } ( x ) \neq y ( x ) \mid y ( x ) = 0 \big ) = \mathbb { P } _ { x \sim \mathcal { P } } \big ( \widehat { y } ( x ) \neq y ( x ) \mid y ( x ) = 1 \big ) = \rho .
$$

Following Das and Sanghavi (2023), let $\widehat { n } : = \lfloor n \rho \rfloor$ and assume that the teacher makes $\widehat { n }$ errors in each class. After reindexing the observations within each class, write the teacher’s labels on $\mathcal { D } _ { \mathrm { u n l a b } }$ as

$$
\widehat { y } _ { i } : = \widehat { y } ( x _ { i } ) =  \begin{cases} { 1 - y _ { i } } & { { \operatorname { f o r } } i \in \underbrace { \{ 1 , \ldots , \widehat { n } \} } _ { S _ { 1 , \operatorname { b a d } } } \cup \underbrace { \{ n + 1 , \ldots , n + \widehat { n } \} } _ { S _ { 0 , \operatorname { b a d } } } , } \\ { y _ { i } } & { { \operatorname { f o r } } i \in \underbrace { \{ \widehat { n } + 1 , \ldots , n \} } _ { \mathcal { S } _ { 1 , \operatorname { g o o d } } } \cup \underbrace { \{ n + \widehat { n } + 1 , \ldots , 2 n \} } _ { \mathcal { S } _ { 0 , \operatorname { g o o d } } } . } \\ \end{cases}
$$

Thus, $| \mathcal { S } _ { 1 , \mathrm { b a d } } | = | \mathcal { S } _ { 0 , \mathrm { b a d } } | = \widehat { n } ,$ , and the fraction of incorrect labels in each class converges to $\rho$ as $n \to \infty$

Students. We assume a feature map $\phi : \mathcal { X } \rightarrow \mathcal { H }$ , where $\mathcal { H }$ is a Hilbert space, and keep $\phi$ fixed throughout. We train a linear classifier in H on the teacher’s hard pseudo-labels $\{ \widehat { y } _ { i } \} _ { i = 1 } ^ { 2 n }$ using ℓ<sub>2</sub>-regularized logistic loss:

$$
\theta _ { \mathsf { p d } } : = \operatornamewithlimits { a r g m i n } _ { \theta } \frac { 1 } { 2 n } \sum _ { i = 1 } ^ { 2 n } \operatorname { C E } \bigl ( \widehat { y } _ { i } , \sigma ( \langle \theta , \phi ( x _ { i } ) \rangle ) \bigr ) + \frac { \lambda } { 2 } \| \theta \| ^ { 2 } ,\tag{22}
$$

where $\operatorname { C E } ( q , { \widehat { q } } ) : = - q \log ( { \widehat { q } } )   -   ( 1   -   q ) \log ( 1   -   { \widehat { q } } )$ is the binary cross-entropy loss and $\sigma ( z ) : = ( 1   +   e ^ { - z } ) ^ { - 1 }$ is the sigmoid function. The resulting PD student’s soft prediction is $y _ { \mathsf { p d } } ( x ) : = \sigma ( \langle \theta _ { \mathsf { p d } } , \phi ( x ) \rangle ) \in ( 0 , 1 )$ This setting corresponds to linear probing in neural networks, where a learnable linear layer and sigmoid activation are placed on top of a frozen feature backbone. Given a mixing weight $\xi \in \mathbb { R }$ , the PMSD classifier is

$$
y _ { \mathsf { p m s d } , \xi } ( x ) = \mathbb { I } \big \{ ( 1 - \xi ) \widehat { y } ( x ) + \xi y _ { \mathsf { p d } } ( x ) \geq 0 . 5 \big \} .
$$

(23)

We make the following assumption on the feature map $\phi$ and the unlabeled dataset $\mathcal { D } _ { \mathrm { u n l a b } }$

Assumption B (Feature norm and correlation structure). The features have unit norm, $\| \phi ( x ) \| = 1$ for all $x \in \mathcal { X }$ . Let $\Phi \in \mathbb { R } ^ { 2 n \times 2 n }$ denote the Gram matrix on $\mathcal { D } _ { \mathrm { u n l a b } }$ , with $[ \Phi ] _ { i j } : = \langle \phi ( x _ { i } ) , \phi ( x _ { j } ) \rangle$ . We assume that $[ \Phi ] _ { i j } = 0$ when $y _ { i } \neq y _ { j }$ and $[ \Phi ] _ { i j } = c \in ( 0 , 1 )$ when $y _ { i } = y _ { j }$ and $i \neq j$

This assumption, formulated by Das and Sanghavi (2023), is technically convenient because it makes the data separable with respect to their unobserved ground-truth classes, thereby ensuring the existence of a perfect classifier. Moreover, Jeong and Chung (2025) empirically validate this assumption on six real datasets: CIFAR-100, Caltech-101, Caltech-256, Flowers-102, Food-101, and Stanford Cars. They use features from a ResNet-34 pretrained on ImageNet; see their Figure 1 and Appendix D.2.

Goal. Given a soft prediction rule $y _ { \theta }   :   \mathcal { X }   \to   [ 0 , 1 ]$ , an instance x is classified correctly when $y ( x ) = \mathbb { I } \{ y _ { \theta } ( x ) \geq 0 . 5 \}$ . By construction, the teacher’s accuracy on $\mathcal { D } _ { \mathrm { u n l a b } }$ converges to $100(1 - \rho)\%$ We show in Theorem 6.1 that, when $\rho$ is sufficiently close to 0.5 from below, the PD student trained by (22) also achieves only $100(1 - \rho)\%$ accuracy as $n \to \infty$ . Our goal is to construct a PMSD classifier as in (23) that achieves asymptotic 100% accuracy and thus perfectly recovers the true labels in the limit.

Prior work (Das and Sanghavi, 2023; Jeong and Chung, 2025) characterizes conditions on $\rho$ and λ under which the PD student $y _ { \mathsf { p d } }$ itself achieves this goal. These works refer to the result as “100% population accuracy” because the generalization gap vanishes for finite-dimensional linear classifiers as $n \to \infty$ (Kakade et al., 2008; Koltchinskii and Panchenko, 2002).

Theorem 6.1. Let $\overline { { \lambda } } _ { n } : = 2 n \lambda$ and suppose that $\bar { \lambda } _ { n } \to \bar { \lambda } \in ( 0 , \infty )$ as $n \to \infty$ Under Assumption B, there exists a threshold $\rho _ { 0 } = \rho _ { 0 } ( c , \bar { \lambda } ) \in ( 0 , 0 . 5 )$ such that, for every $\rho \in ( \rho _ { 0 } , 0 . 5 )$ , the PD student $y _ { \mathsf { p d } }$ has $100(1 - \rho)\%$ population accuracy. On the other hand, for every $\rho < 0 . 5 ,$ there exists $\xi \geq 0$ such that the PMSD student $y _ { \mathsf { p m s d } , \xi }$ achieves 100% population accuracy.

Self-distillation has been observed to induce label averaging among highly correlated instances (Jeong and Chung, 2025). When $\rho$ is small, the PD student can therefore correct mislabeled samples by aggregating labels from correctly classified neighbors, although incorrect neighbors also reduce its confidence on correctly labeled samples. Relative to the teacher, the student can thus trade confidence for accuracy. As $\rho$ approaches 0.5 from below, however, incorrectly labeled neighbors increasingly mislead the student, and its predictions no longer cross the classification threshold on the mislabeled samples. Choosing $\xi > 1$ extrapolates beyond the PD student’s soft prediction and can amplify this corrective direction, although an excessively large ξ may hurt performance. We illustrate this behavior with synthetic experiments in Figures 18 and 20.

## 6.1 Soft teacher–student prediction mixing

Theorem 6.1 mixes the teacher’s hard label with the PD student’s soft prediction and strictly improves upon both when $\rho _ { 0 } < \rho < 0 . 5$ . We now consider mixing soft predictions from both models. Specifically, we treat the PD student $y _ { \mathsf { p d } } ( \cdot ) = \sigma ( \langle \theta _ { \mathsf { p d } } , \phi ( \cdot ) \rangle )$ defined by (22) as a teacher that produces soft labels. Using its predictions on $\mathcal { D } _ { \mathrm { u n l a b } }$ , we train a second PD student $y _ { \mathsf { p d } } ^ { ( 2 ) } ( \cdot ) = \sigma ( \langle \theta _ { \mathsf { p d } } ^ { ( 2 ) } , \phi ( \cdot ) \rangle )$

with the same regularization parameter λ:

$$
\theta _ { \mathsf { p d } } ^ { ( 2 ) } : = \operatornamewithlimits { a r g m i n } _ { \theta } \frac { 1 } { 2 n } \sum _ { i = 1 } ^ { 2 n } \operatorname { C E } \bigl ( y _ { \mathsf { p d } } ( x _ { i } ) , \sigma ( \langle \theta , \phi ( x _ { i } ) \rangle ) \bigr ) + \frac { \lambda } { 2 } \| \theta \| ^ { 2 } .\tag{24}
$$

For a mixing weight $\xi \in \mathbb { R }$ , the resulting PMSD classifier thresholds the affine combination of the two soft predictions:

$$
y _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) } ( x ) = \mathbb { I } \big \{ ( 1 - \xi ) y _ { \mathsf { p d } } ( x ) + \xi y _ { \mathsf { p d } } ^ { ( 2 ) } ( x ) \geq 0 . 5 \big \} .\tag{25}
$$

Previous results (Theorem 5 of Das and Sanghavi (2023) and Theorem 4.1 of Jeong and Chung (2025)) show that, as $n \to \infty ,$ the second student $y _ { \mathsf { p d } } ^ { ( 2 ) }$ can tolerate a higher label noise rate $\rho$ than its teacher $y _ { \mathsf { p d } }$ , subject to $\rho < 0 . 5$ . Specifically, there exists a threshold $\rho _ { 1 }$ with $0 < \rho _ { 0 } < \rho _ { 1 } < 0 . 5$ such that (i) for $\rho _ { 0 } < \rho < \rho _ { 1 }$ , the student $y _ { \mathsf { p d } } ^ { ( 2 ) }$ attains 100% accuracy while the teacher $y _ { \mathsf { p d } }$ has $100(1 - \rho)\%$ accuracy, and (ii) for $\rho _ { 1 } < \rho < 0 . \dot { 5 }$ , both achieve $100(1 - \rho)\%$ accuracy. In contrast, we show that, for every $\rho < 0 . 5 ,$ an appropriate mixing parameter $\xi \geq 0$ allows the PMSD classifier $y _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) }$ in (25) to attain 100% accuracy.

Theorem 6.2. Let $\bar { \lambda } _ { n } : = 2 n \lambda$ and suppose that $\bar { \lambda } _ { n } \to \bar { \lambda } \in ( 0 , \infty )$ as $n \to \infty$ Under Assumption B, for every $\rho < 0 . 5$ there exists $\xi \geq 0$ such that the PMSD student $y _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) }$ achieves 100% population accuracy.

When $\rho > 0 . 5$ , incorrectly labeled neighbors outnumber correctly labeled ones. The resulting label averaging prevents the student from correcting misclassified samples and also causes it to misclassify samples that the teacher labeled correctly. In fact, both $y _ { \mathsf { p d } }$ and $y _ { \mathsf { p d } } ^ { ( 2 ) }$ achieve 0% population accuracy as $n \to \infty$ . Nevertheless, the PMSD student $y _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) }$ can achieve asymptotic 100% population accuracy. See Figures 19 and 21 for synthetic illustrations with $\rho > 0 . 5$

Theorem 6.3. Under Assumption B, let $\rho > 0 . 5$ and take the regularization parameter to be a sequence $\lambda _ { n } = \Theta ( 1 )$ Then, as $n \to \infty$ both $\mathcal { Y } _ { \mathsf { P } } \mathsf { d }$ and $y _ { \mathsf { p d } } ^ { ( 2 ) }$ achieve 0% population accuracy. On the other hand, there exists $\xi > 1$ such that the PMSD student $y _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) }$ achieves 100% population accuracy.

In this regime, the first PD student $y _ { \mathsf { p d } }$ misclassifies both the samples that the original teacher labeled correctly and those it labeled incorrectly. Although the soft predictions of the second student $y _ { \mathsf { p d } } ^ { ( 2 ) }$ move in the correct direction relative to those of $\mathcal { Y } _ { \mathsf { P } \mathsf { d } }$ , the shift is insufficient to alter the induced hard predictions. With an appropriate mixing weight $\xi > 1$ , the PMSD student amplifies this corrective signal and extrapolates far enough to change the final predictions.

## 6.2 Linear probing experiments on real datasets

To illustrate the performance of PMSD, we consider multiclass classification with ℓ<sub>2</sub>-regularized cross-entropy loss on Caltech-101, Caltech-256 (Griffin et al., 2007), and CIFAR-100 (Krizhevsky, 2009). For each dataset, we train a linear classifier with a softmax output on frozen features from a ResNet-34 pretrained on ImageNet. We use this setup for both the teacher and the pure-distilled student: the teacher is trained on corrupted one-hot labels, whereas the student is trained on the teacher’s soft pseudo-labels using the same λ. Table 1 reports the test accuracies of the teacher, PD student, and PMSD student. We estimate the mixing weight $\xi$ on a small calibration set using a fine grid over [−20, 20]. Additional results across datasets and corruption levels appear in Section I.2; experimental details are provided in Section J.

Table 1: Test classification accuracy on CIFAR-100 with hierarchical corruption $\rho = 0 . 2$ . The mixing weight is tuned over the grid [−20, 20] for all linear probing experiments.

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 52.8 | 52.9 | 52.9 | 53.2 | 54.0 | 56.1 | 57.7 | 50.4 | 35.9 |
| PD student (%) | 53.1 | 53.8 | 55.0 | 56.1 | 57.3 | 56.8 | 47.3 | 20.8 | 2.3 |
| Optimal PMSD student (%) | 54.5 | 54.9 | 55.6 | 56.6 | 57.4 | 57.3 | 59.0 | 54.1 | 43.1 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 10.5 | 4.1 | 2.1 | 1.3 | 0.9 | 0.7 | -17.8 | -15.0 | -20.0 |

## 7 Discussion

In this section, we discuss several possible extensions, compare the PMSD student with the same-X loss-mixed SD student, and examine the limitations of our proposed PMSD approach in the prediction-only regime, with a focus on high-dimensional ridge regression. This comparison clarifies both the advantages and the limitations of prediction-only distillation.

## 7.1 Negative regularization

Our analysis extends readily to negative regularization parameters $\lambda _ { t }$ and $\lambda _ { s } ,$ provided they are bounded below to prevent the risk from diverging. Negative regularization can be optimal on real datasets (Kobak et al., 2020) and has since been studied in the high-dimensional ridge regression literature (Wu and Xu, 2020; Patil et al., 2021, 2024). Under this extension, the strict improvement results in Section 4.1 remain essentially unchanged. In particular, Proposition 4.1 and Proposition 4.2 hold regardless of the signs of $\lambda _ { t }$ and $\lambda _ { s } ;$ the cardinality of the student-tie set is controlled by the number of real-valued solutions to a polynomial equation in $\kappa _ { s }$ . Although the correspondence between $\lambda _ { s }$ and $\kappa _ { s }$ need not be one-to-one under negative regularization, each value of $\kappa _ { s }$ determines at most one value of $\lambda _ { s }$ through (6).

## 7.2 Fresh-X prediction-mixed versus same-X loss-mixed SD

Fresh-X PMSD and the same-X loss-mixed SD methods studied by Das and Sanghavi (2023); Pareek et al. (2024); Dang et al. (2026); Lecoiu et al. (2026) operate with different information and therefore have different performance limits. Consider a teacher whose regularization parameter $\lambda _ { t }$ is mistuned for the target risk. A same-X student can reuse the original labeled sample to correct the teacher, whereas prediction-only PMSD can use only the teacher’s predictions on fresh unlabeled covariates. Consequently, fresh unlabeled data need not recover information lost in the teacher, regardless of the fresh sample size. Figure 7 illustrates both the benefits and the limitations of PMSD relative to same-X loss mixing.

In the one-spike covariance model, Lecoiu et al. (2026) show that same-X loss-mixed SD, with jointly optimized $\lambda _ { t } ,   \lambda _ { s } ,$ and $\xi \in \mathbb { R }$ and with negative regularization allowed, is optimal within the spectral shrinkage class given the labeled sample $\mathcal { D } _ { \mathrm { l a b } } = ( X , y )$ . Once additional fresh unlabeled data $\mathcal { D } _ { \mathrm { u n l a b } }$ are available, the fresh-X PMSD student, which uses only the teacher’s ridge predictions, can nevertheless outperform this optimal same-X student; see Figure 7a. The gains are especially pronounced in the overparameterized regime $p > n _ { t }$

![](images/page_18_chart_0.jpg)

(a) One-spike covariance model.

![](images/page_18_chart_2.jpg)

(b) Isotropic covariance model.

Figure 7: Fresh-X PMSD versus same-X loss-mixed SD. Setting: $p = 4 0 0 ,   n _ { t } = 2 0 0 ,   n _ { s } = 4 0 0 0 ,$ and $\Sigma _ { t } = \Sigma _ { s }$ . The $n _ { s }$ fresh unlabeled samples are used only by the fresh-X PD and PMSD students. For each value of $\left| \lambda _ { t } \right|$ on the x-axis, we evaluate both signs of the teacher regularization, tune $\lambda _ { s }$ over a grid on [−100, 100] in each case, and report the smaller risk. The signal is $\beta = a u _ { 1 } + \sqrt { r ^ { 2 } - a ^ { 2 } } v ,$ where $a = 1 . 7 ,   r = 2 ,   u _ { 1 }$ is the principal direction of $\Sigma _ { t }$ , and v is orthogonal to $u _ { 1 }$

The comparison reverses in the isotropic design setting, where the optimally tuned teacher is optimal within the spectral shrinkage class. Because the same-X loss-mixed student is itself a spectral shrinkage estimator (Lecoiu et al., 2026), it cannot outperform the optimally tuned teacher. If the given teacher is mistuned, however, the same-X student can attain the optimal ridge risk by setting $\lambda _ { s } = \lambda _ { t } ^ { \star }$ and effectively ignoring the teacher’s predictions while using the original training data. In contrast, PMSD relies only on the mistuned teacher’s predictions on fresh unlabeled covariates. It can substantially improve upon this teacher but generally cannot attain the optimal ridge risk or outperform the optimally tuned teacher; see Figure 7b. Figure 17 presents a similar comparison for an AR1 design.

## 7.3 Optimal fresh-X covariance structure

Our framework also raises a natural design question: given the teacher predictor, from which distribution should the fresh unlabeled covariates be sampled to minimize the PMSD risk? Within the class of covariances $\Sigma _ { s }$ that are simultaneously diagonalizable with $\Sigma _ { t }$ , this amounts to maximizing the teacher-to-PMSD risk reduction in Theorem 3.2,

$$
\mathcal { R } ( \lambda _ { t } ) - \mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = \frac { \big ( \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \big ) ^ { 2 } } { \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } .\tag{26}
$$

Because this quantity also depends on $\lambda _ { t }$ and $\lambda _ { s } ,$ the optimal choice $\Sigma _ { s } ^ { \star }$ generally varies with the regularization parameters. Jointly optimizing $\Sigma _ { s }$ and $\lambda _ { s }$ for a given teacher is considerably more involved, and we leave this problem for future work.

We instead consider the underparameterized regime $\gamma _ { t } , \gamma _ { s } < 1$ and the post-asymptotic ridgeless limit $\lambda _ { t } , \lambda _ { s } \rightarrow 0$ . Recall that $\Sigma _ { t } = U ^ { \top } \operatorname { d i a g } ( \sigma _ { 1 } , \ldots , \sigma _ { p } ) U , \: \Sigma _ { s } = U ^ { \top } \operatorname { d i a g } ( \widetilde { \sigma } _ { 1 } , \ldots , \widetilde { \sigma } _ { p } ) U .$ , and $v _ { i } = ( ( U \beta ) _ { i } ) ^ { 2 }$

For each $i \in [ p ]$ , define $w _ { i } = \widetilde { \sigma } _ { i } ^ { - 1 }$ and let $w = ( w _ { 1 } , \ldots , w _ { p } ) ^ { \top }$ . The limiting risk reduction in (26) is invariant under the rescaling $\Sigma _ { s } \mapsto c \Sigma _ { s }$ for $c > 0$ , so we impose the normalization $\textstyle p ^ { - 1 } \sum _ { i = 1 } ^ { p } w _ { i } = 1$ Define

$$
s _ { i } : = \sigma _ { i } v _ { i } + \frac { \sigma ^ { 2 } \gamma _ { t } } { p ( 1 - \gamma _ { t } ) } , \quad t _ { i } : = \frac { \gamma _ { s } } { 2 p ( 1 - \gamma _ { s } ) } \bigg ( v _ { i } + \frac { \sigma ^ { 2 } \gamma _ { t } } { p \sigma _ { i } ( 1 - \gamma _ { t } ) } \bigg ) , \quad i = 1 , \dots , p ,
$$

and

$$
S = \operatorname { d i a g } ( s _ { 1 } , \ldots , s _ { p } ) , \quad t = ( t _ { 1 } , \ldots , t _ { p } ) ^ { \top } , \quad \theta = ( \sigma _ { 1 } , \ldots , \sigma _ { p } ) ^ { \top } .
$$

Proposition 7.1. Under Assumption A, further assume that $\gamma _ { t } , \gamma _ { s } < 1$ and $\sigma ^ { 2 } > 0$ , and consider the ridgeless limit $\lambda _ { t } , \lambda _ { s } \to 0$ . Then maximizing the risk reduction in (26) over the spectrum $\{ \widetilde { \sigma } _ { 1 } , \ldots , \widetilde { \sigma } _ { p } \}$ of the positive definite matrix $\Sigma _ { s }$ is equivalent, up to positive rescaling, to the optimization problem

$$
\begin{aligned}\underset{w \in \mathbb{R}_{+}^{p}}{ minimize } \quad & w^{\top} \big( S + t \theta^{\top} + \theta t^{\top} \big) w, \\ subject to  \quad & 1_{p}^{\top} w = p,\end{aligned}\tag{27}
$$

where $w _ { i } = \widetilde { \sigma } _ { i } ^ { - 1 }$ for $i \in [ p ]$

This is a linearly constrained quadratic program in w and can be solved numerically using standard quadratic programming methods. In general, the spectrum of the optimal $\Sigma _ { s } ^ { \star }$ depends on the teacher covariance, the signal-covariance alignment, the noise level, and the data aspect ratios. In particular, matching the teacher covariance need not be optimal: $\Sigma _ { s } ^ { \star }$ need not be proportional to $\Sigma _ { t }$ . This differs from a recent result on optimal labeled-data selection for ridgeless estimators (Rezaei et al., 2025), reflecting the different role of the fresh sample in our prediction-only setting.

Together with our calibration and logistic regression results, these observations outline the scope of PMSD: prediction mixing can exploit fresh unlabeled data to improve a fixed teacher, and a small labeled sample can make this improvement operational, but PMSD cannot in general recover the information in the original labeled sample. Optimizing the fresh covariate distribution beyond the simultaneously diagonalizable ridgeless setting is a natural direction for future work.

## Acknowledgments

We thank Sujay Sanghavi, Adel Javanmard, Peter Müeller, Antonio Linero, Edward George, and participants in the Best of Statistical Science (“BOSS”) Workshop for helpful discussions.

## Bibliography

Sungsoo Ahn, Shell Xu Hu, Andreas Damianou, Neil D. Lawrence, and Zhenwen Dai. Variational information distillation for knowledge transfer. In Conference on Computer Vision and Pattern Recognition, 2019. URL [https://arxiv.org/abs/1904.05835](https://arxiv.org/abs/1904.05835).

Sina Alemohammad, Josue Casco-Rodriguez, Lorenzo Luzi, Ahmed Imtiaz Humayun, Hossein Babaei, Daniel LeJeune, Ali Siahkoohi, and Richard Baraniuk. Self-consuming generative models go MAD. In International Conference on Learning Representations, 2023. URL [https://arxiv.org/abs/2307.01850](https://arxiv.org/abs/2307.01850).

Jimmy Ba and Rich Caruana. Do deep nets really need to be deep? In Advances in Neural Information Processing Systems, 2014. URL [https://arxiv.org/abs/1312.6184](https://arxiv.org/abs/1312.6184).

Soham Bakshi and Sunrit Chakraborty. From collapse to improvement: Statistical perspectives on the evolutionary dynamics of iterative training on contaminated sources. arXiv: 2602.10531, 2026. URL [https://arxiv.org/abs/2602.10531](https://arxiv.org/abs/2602.10531).

Peter L. Bartlett, Andrea Montanari, and Alexander Rakhlin. Deep learning: A statistical viewpoint. Acta Numerica, 30:87–201, 2021. URL [https://arxiv.org/abs/2103.09177](https://arxiv.org/abs/2103.09177).

Pierre C. Bellec, Jin-Hong Du, Takuya Koriyama, Pratik Patil, and Kai Tan. Corrected generalized cross-validation for finite ensembles of penalized estimators. Journal of the Royal Statistical Society Series B: Statistical Methodology, 87(2):289–318, 2025. URL [https://pratikpatil.io/papers/cgcv.pdf](https://pratikpatil.io/papers/cgcv.pdf).

Thomas F. Brooks, D. Stuart Pope, and Michael A. Marcolini. Airfoil Self-Noise. UCI Machine Learning Repository, 1989. URL [https://archive.ics.uci.edu/dataset/291/airfoil+self+noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise).

Cristian Buciluă, Rich Caruana, and Alexandru Niculescu-Mizil. Model compression. In International Conference on Knowledge Discovery and Data Mining, 2006. URL [https://www.cs.cornell.edu/\~caruana/compression.kdd06.pdf](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf).

Collin Burns, Pavel Izmailov, Jan Hendrik Kirchner, Bowen Baker, Leo Gao, Leopold Aschenbrenner, Yining Chen, Adrien Ecoffet, Manas Joglekar, Jan Leike, Ilya Sutskever, and Jeff Wu. Weak-to-strong generalization: Eliciting strong capabilities with weak supervision. arXiv: 2312.09390, 2023. URL [https://arxiv.org/abs/2312.09390](https://arxiv.org/abs/2312.09390).

Krisztian Buza. BlogFeedback. UCI Machine Learning Repository, 2014. URL [https://archive.ics.uci.edu/ml/datasets/BlogFeedback](https://archive.ics.uci.edu/ml/datasets/BlogFeedback).

Richard H. Byrd, Peihuang Lu, Jorge Nocedal, and Ciyou Zhu. A limited-memory algorithm for bound-constrained optimization. SIAM Journal on Scientific Computing, 16(5):1190–1208, 1995. URL [https://doi.org/10.1137/0916069](https://doi.org/10.1137/0916069).

Yair Carmon, Aditi Raghunathan, Ludwig Schmidt, John C. Duchi, and Percy S. Liang. Unlabeled data improves adversarial robustness. In Advances in Neural Information Processing Systems, 2019. URL [https://arxiv.org/abs/1905.13736](https://arxiv.org/abs/1905.13736).

Defang Chen, Jian-Ping Mei, Hailin Zhang, Can Wang, Yan Feng, and Chun Chen. Knowledge distillation with the reused teacher classifier. In Conference on Computer Vision and Pattern Recognition, 2022. URL [https://arxiv.org/abs/2203.14001](https://arxiv.org/abs/2203.14001).

Guobin Chen, Wongun Choi, Xiang Yu, Tony Han, and Manmohan Chandraker. Learning efficient object detection models with knowledge distillation. In Advances in Neural Information Processing Systems, 2017. URL [https://proceedings.neurips.cc/paper\_files/paper/2017/file/e1e32e235eee1f970470a3a6658dfdd5-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2017/file/e1e32e235eee1f970470a3a6658dfdd5-Paper.pdf).

Hien Dang, Pratik Patil, and Alessandro Rinaldo. Optimal unconstrained self-distillation in ridge regression: Strict improvements, precise asymptotics, and one-shot tuning. In International Conference on Machine Learning, 2026. URL [https://pratikpatil.io/papers/sd-ridge.pdf](https://pratikpatil.io/papers/sd-ridge.pdf).

Rudrajit Das and Sujay Sanghavi. Understanding self-distillation in the presence of label noise. In International Conference on Machine Learning, 2023. URL [https://arxiv.org/abs/2301.13304](https://arxiv.org/abs/2301.13304).

Rudrajit Das, Inderjit S. Dhillon, Alessandro Epasto, Adel Javanmard, Jieming Mao, Vahab Mirrokni, Sujay Sanghavi, and Peilin Zhong. Retraining with predicted hard labels provably increases model accuracy. In International Conference on Machine Learning, 2025. URL [https://arxiv.org/abs/2406.11206](https://arxiv.org/abs/2406.11206).

Elvis Dohmatob, Yunzhen Feng, and Julia Kempe. Model collapse demystified: The case of regression. In Advances in Neural Information Processing Systems, 2024. URL [https://arxiv.org/abs/2402.07712](https://arxiv.org/abs/2402.07712).

Elvis Dohmatob, Yunzhen Feng, Arjun Subramonian, and Julia Kempe. Strong model collapse. In International Conference on Learning Representations, 2025. URL [https://arxiv.org/abs/2410.04840](https://arxiv.org/abs/2410.04840).

Riccardo Fogliato, Pratik Patil, Mathew Monfort, and Pietro Perona. A framework for efficient model evaluation through stratification, sampling, and estimation. In European Conference on Computer Vision, 2024. URL [https://pratikpatil.io/papers/efficient-model-evaluation.pdf](https://pratikpatil.io/papers/efficient-model-evaluation.pdf).

Tommaso Furlanello, Zachary Lipton, Michael Tschannen, Laurent Itti, and Anima Anandkumar. Born again neural networks. In International Conference on Machine Learning, 2018. URL [https://arxiv.org/abs/1805.04770](https://arxiv.org/abs/1805.04770).

Anvit Garg, Sohom Bhattacharya, and Pragya Sur. Preventing model collapse under overparametrization: Optimal mixing ratios for interpolation learning and ridge regression. In International Conference on Learning Representations, 2026. URL [https://arxiv.org/abs/2509.22341](https://arxiv.org/abs/2509.22341).

Matthias Gerstgrasser, Rylan Schaeffer, Apratim Dey, Rafael Rafailov, Tomasz Korbak, Henry Sleight, Rajashree Agrawal, John Hughes, Dhruv Bhandarkar Pai, Andrey Gromov, Daniel A. Roberts, Diyi Yang, David L. Donoho, and Sanmi Koyejo. Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data. In Conference on Language Modeling, 2024. URL [https://arxiv.org/abs/2404.01413](https://arxiv.org/abs/2404.01413).

Jianping Gou, Baosheng Yu, Stephen J. Maybank, and Dacheng Tao. Knowledge distillation: A survey. International Journal of Computer Vision, 129(6):1789–1819, 2021. URL [https://doi.org/10.1007/s11263-021-01453-z](https://doi.org/10.1007/s11263-021-01453-z).

Gregory Griffin, Alex Holub, and Pietro Perona. Caltech-256 object category dataset. CaltechDATA, 2007. URL [https://doi.org/10.22002/D1.20087](https://doi.org/10.22002/D1.20087).

Trevor Hastie, Andrea Montanari, Saharon Rosset, and Ryan J. Tibshirani. Surprises in highdimensional ridgeless least squares interpolation. Annals of Statistics, 50(2):949–986, 2022. URL [https://arxiv.org/abs/1903.08560](https://arxiv.org/abs/1903.08560).

Hengzhi He, Shirong Xu, and Guang Cheng. Recursive learning without collapse: A weighting-based stabilization framework. Journal of the Royal Statistical Society Series B: Statistical Methodology, page qkag099, 2026. URL [https://arxiv.org/abs/2502.18049](https://arxiv.org/abs/2502.18049).

Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Conference on Computer Vision and Pattern Recognition, 2016. URL [https://arxiv.org/abs/1512.03385](https://arxiv.org/abs/1512.03385).

Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. Distilling the knowledge in a neural network. arXiv: 1503.02531, 2015. URL [https://arxiv.org/abs/1503.02531](https://arxiv.org/abs/1503.02531).

M. Emrullah Ildiz, Halil Alperen Gozeten, Ege Onur Taga, Marco Mondelli, and Samet Oymak. High-dimensional analysis of knowledge distillation: Weak-to-strong generalization and scaling laws. In International Conference on Learning Representations, 2025. URL [https://arxiv.org/abs/2410.18837](https://arxiv.org/abs/2410.18837).

Adel Javanmard, Rudrajit Das, Alessandro Epasto, and Vahab Mirrokni. Self-boost via optimal retraining: An analysis via approximate message passing. In Advances in Neural Information Processing Systems, 2025. URL [https://arxiv.org/abs/2505.15195](https://arxiv.org/abs/2505.15195).

Hyeonsu Jeong and Hye Won Chung. Rethinking self-distillation: Label averaging and enhanced soft label refinement with partial labels. In International Conference on Learning Representations, 2025. URL [https://arxiv.org/abs/2402.10482](https://arxiv.org/abs/2402.10482).

Sham M. Kakade, Karthik Sridharan, and Ambuj Tewari. On the complexity of linear prediction: Risk bounds, margin bounds, and regularization. In Advances in Neural Information Processing Systems, 2008. URL [https://dl.acm.org/doi/10.5555/2981780.2981879](https://dl.acm.org/doi/10.5555/2981780.2981879).

Antti Knowles and Jun Yin. Anisotropic local laws for random matrices. Probability Theory and Related Fields, 169(1–2):257–352, 2017. URL [https://arxiv.org/abs/1410.3516](https://arxiv.org/abs/1410.3516).

Dmitry Kobak, Jonathan Lomond, and Benoit Sanchez. The optimal ridge penalty for real-world high-dimensional data can be zero or negative due to the implicit ridge regularization. Journal of Machine Learning Research, 21(169):1–16, 2020. URL [https://jmlr.org/papers/v21/19-844.html](https://jmlr.org/papers/v21/19-844.html).

Vladimir Koltchinskii and Dmitry Panchenko. Empirical margin distributions and bounding the generalization error of combined classifiers. Annals of Statistics, 30(1):1–50, 2002. URL [https://arxiv.org/abs/math/0405343](https://arxiv.org/abs/math/0405343).

Takuya Koriyama, Pratik Patil, Jin-Hong Du, Kai Tan, and Pierre C. Bellec. Precise asymptotics of bagging regularized M-estimators. Annals of Statistics, 54(2):796–833, 2026. URL [https://pratikpatil.io/papers/subagging-asymptotics.pdf](https://pratikpatil.io/papers/subagging-asymptotics.pdf).

Alex Krizhevsky. Learning multiple layers of features from tiny images. Technical report, University of Toronto, 2009. URL [https://www.cs.toronto.edu/\~kriz/learning-features-2009-TR.pdf](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf).

Radu Lecoiu, Debarghya Mukherjee, and Pragya Sur. Self-distillation is optimal among spectral shrinkage estimators in spiked covariance models. arXiv: 2605.17778, 2026. URL [https://arxiv.org/abs/2605.17778](https://arxiv.org/abs/2605.17778).

Jian Liang, Dapeng Hu, Jiashi Feng, and Ran He. DINE: Domain adaptation from single and multiple black-box predictors. In Conference on Computer Vision and Pattern Recognition, 2022. URL [https://openaccess.thecvf.com/content/CVPR2022/html/Liang\_DINE\_Domain\_Adaptation\_From\_Single\_and\_Multiple\_Black-Box\_Predictors\_CVPR\_2022\_paper.html](https://openaccess.thecvf.com/content/CVPR2022/html/Liang_DINE_Domain_Adaptation_From_Single_and_Multiple_Black-Box_Predictors_CVPR_2022_paper.html).

David Lopez-Paz, Léon Bottou, Bernhard Schölkopf, and Vladimir Vapnik. Unifying distillation and privileged information. arXiv: 1511.03643, 2015. URL [https://arxiv.org/abs/1511.03643](https://arxiv.org/abs/1511.03643).

Neil Rohit Mallinar, Austin Zane, Spencer Frei, and Bin Yu. Minimum-norm interpolation under covariate shift. In International Conference on Machine Learning, 2024. URL [https://arxiv.org/abs/2404.00522](https://arxiv.org/abs/2404.00522).

Hossein Mobahi, Mehrdad Farajtabar, and Peter L. Bartlett. Self-distillation amplifies regularization in Hilbert space. In Advances in Neural Information Processing Systems, 2020. URL [https://arxiv.org/abs/2002.05715](https://arxiv.org/abs/2002.05715).

Behrad Moniri and Hamed Hassani. On the mechanisms of weak-to-strong generalization: A theoretical perspective. In Advances in Neural Information Processing Systems, 2025. URL [https://arxiv.org/abs/2505.18346](https://arxiv.org/abs/2505.18346).

Gaurav Kumar Nayak, Konda Reddy Mopuri, Vaisakh Shaj, Venkatesh Babu Radhakrishnan, and Anirban Chakraborty. Zero-shot knowledge distillation in deep networks. In International Conference on Machine Learning, 2019. URL [https://proceedings.mlr.press/v97/nayak19a.html](https://proceedings.mlr.press/v97/nayak19a.html).

Divyansh Pareek, Simon S. Du, and Sewoong Oh. Understanding the gains from repeated self-distillation. In Advances in Neural Information Processing Systems, 2024. URL [https://arxiv.org/abs/2407.04600](https://arxiv.org/abs/2407.04600).

Pratik Patil and Jin-Hong Du. Generalized equivalences between subsampling and ridge regularization. In Advances in Neural Information Processing Systems, 2023. URL [https://pratikpatil.io/papers/generalized-equivalences.pdf](https://pratikpatil.io/papers/generalized-equivalences.pdf).

Pratik Patil, Yuting Wei, Alessandro Rinaldo, and Ryan J. Tibshirani. Uniform consistency of cross-validation estimators for high-dimensional ridge regression. In International Conference on Artificial Intelligence and Statistics, 2021. URL [https://pratikpatil.io/papers/ridgecv-combined.pdf](https://pratikpatil.io/papers/ridgecv-combined.pdf).

Pratik Patil, Arun Kumar Kuchibhotla, Yuting Wei, and Alessandro Rinaldo. Mitigating multiple descents: A model-agnostic framework for risk monotonization. arXiv: 2205.12937, 2022a. URL [https://pratikpatil.io/papers/risk-monotonization.pdf](https://pratikpatil.io/papers/risk-monotonization.pdf).

Pratik Patil, Alessandro Rinaldo, and Ryan J. Tibshirani. Estimating functionals of the outof-sample error distribution in high-dimensional ridge regression. In International Conference on Artificial Intelligence and Statistics, 2022b. URL [https://pratikpatil.io/papers/functionals-combined.pdf](https://pratikpatil.io/papers/functionals-combined.pdf).

Pratik Patil, Jin-Hong Du, and Arun Kumar Kuchibhotla. Bagging in overparameterized learning: Risk characterization and risk monotonization. Journal of Machine Learning Research, 24(319): 1–113, 2023. URL [https://pratikpatil.io/papers/bagging.pdf](https://pratikpatil.io/papers/bagging.pdf).

Pratik Patil, Jin-Hong Du, and Ryan J. Tibshirani. Optimal ridge regularization for out-of-distribution prediction. In International Conference on Machine Learning, 2024. URL [https://pratikpatil.io/papers/ridge-ood.pdf](https://pratikpatil.io/papers/ridge-ood.pdf).

Hieu Pham, Zihang Dai, Qizhe Xie, and Quoc V. Le. Meta pseudo labels. In Conference on

Computer Vision and Pattern Recognition, 2021. URL [https://arxiv.org/abs/2003.10580](https://arxiv.org/abs/2003.10580).

Kamiar Rahnama Rad and Arian Maleki. A scalable estimate of the out-of-sample prediction error via approximate leave-one-out cross-validation. Journal of the Royal Statistical Society Series B: Statistical Methodology, 82(4):965–996, 2020. URL [https://academic.oup.com/jrsssb/article/82/4/965/7056054](https://academic.oup.com/jrsssb/article/82/4/965/7056054).

Michael Redmond. Communities and Crime. UCI Machine Learning Repository, 2002. URL [https://archive.ics.uci.edu/ml/datasets/Communities+and+Crime](https://archive.ics.uci.edu/ml/datasets/Communities+and+Crime).

Parham Rezaei, Filip Kovačević, Francesco Locatello, and Marco Mondelli. High-dimensional analysis of synthetic data selection. In International Conference on Learning Representations, 2025. URL [https://arxiv.org/abs/2510.08123](https://arxiv.org/abs/2510.08123).

Francisco Rubio and Xavier Mestre. Spectral convergence for a general class of random matrices. Statistics and Probability Letters, 81(5):592–602, 2011. URL [https://www.sciencedirect.com/science/article/abs/pii/S0167715211000113](https://www.sciencedirect.com/science/article/abs/pii/S0167715211000113).

Luca Saglietti and Lenka Zdeborová. Solvable model for inheriting the regularization through knowledge distillation. In Mathematical and Scientific Machine Learning Conference, 2022. URL [https://arxiv.org/abs/2012.00194](https://arxiv.org/abs/2012.00194).

Rylan Schaeffer, Joshua Kazdan, Alvan Caleb Arulandu, and Sanmi Koyejo. Position: Model collapse does not mean what you think. arXiv: 2503.03150, 2025. URL [https://arxiv.org/abs/2503.03150](https://arxiv.org/abs/2503.03150).

Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Nicolas Papernot, Ross Anderson, and Yarin Gal. AI models collapse when trained on recursively generated data. Nature, 631(8022):755–759, 2024. URL [https://www.nature.com/articles/s41586-024-07566-y](https://www.nature.com/articles/s41586-024-07566-y).

Yanke Song, Sohom Bhattacharya, and Pragya Sur. Generalization error of min-norm interpolators in transfer learning. arXiv: 2406.13944, 2024. URL [https://arxiv.org/abs/2406.13944](https://arxiv.org/abs/2406.13944).

Will Stephenson, Zachary Frangella, Madeleine Udell, and Tamara Broderick. Can we globally optimize cross-validation loss? Quasiconvexity in ridge regression. In Advances in Neural Information Processing Systems, 2021. URL [https://arxiv.org/abs/2107.09194](https://arxiv.org/abs/2107.09194).

Kaito Takanami, Takashi Takahashi, and Ayaka Sakata. The effect of optimal self-distillation in noisy Gaussian mixture model. In Advances in Neural Information Processing Systems, 2025. URL [https://arxiv.org/abs/2501.16226](https://arxiv.org/abs/2501.16226).

Alexander Wei, Wei Hu, and Jacob Steinhardt. More than a toy: Random matrix models predict how real-world neural representations generalize. In International Conference on Machine Learning, 2022. URL [https://arxiv.org/abs/2203.06176](https://arxiv.org/abs/2203.06176).

Denny Wu and Ji Xu. On the optimal weighted ℓ<sub>2</sub> regularization in overparameterized linear regression. In Advances in Neural Information Processing Systems, 2020. URL [https://proceedings.neurips.cc/paper/2020/hash/72e6d3238361fe70f22fb0ac624a7072-Abstract.html](https://proceedings.neurips.cc/paper/2020/hash/72e6d3238361fe70f22fb0ac624a7072-Abstract.html).

Diyuan Wu, Lehan Chen, Theodor Misiakiewicz, and Marco Mondelli. Improved scaling laws via weak-to-strong generalization in random feature ridge regression. In International Conference on Machine Learning, 2026. URL [https://arxiv.org/abs/2603.05691](https://arxiv.org/abs/2603.05691).

Qizhe Xie, Minh-Thang Luong, Eduard Hovy, and Quoc V. Le. Self-training with Noisy Student improves ImageNet classification. In Conference on Computer Vision and Pattern Recognition, 2020. URL [https://arxiv.org/abs/1911.04252](https://arxiv.org/abs/1911.04252).

Linfeng Zhang, Chenglong Bao, and Kaisheng Ma. Self-distillation: Towards efficient and compact neural networks. IEEE Transactions on Pattern Analysis and Machine Intelligence, 44(8): 4388–4403, 2022. URL [https://ieeexplore.ieee.org/document/9381661](https://ieeexplore.ieee.org/document/9381661).

## Supplement

This supplement accompanies the paper “Prediction-Only Distillation in Linear and Logistic Regression”. It contains additional details, illustrations, and proofs of all the theoretical results. The supplement is organized as follows.

- A Notation 29
- B Further related work 29
- C Proofs in Section 3 30
- C.1 Preliminaries 30
- C.2 Proof of Proposition 3.1 30
- C.3 Deterministic equivalents for the proof of Theorem 3.2 . . 31
- C.4 Proof of Theorem 3.2 . . 32
- C.5 Background on deterministic equivalents . . . 36
- D Proofs in Section 4 37
- D.1 Proof of Proposition 4.1 37
- D.2 Proof of Proposition 4.2 38
- D.3 Proof of Corollary 4.3 39
- D.4 Proof of Corollary 4.4 40
- D.5 Proof of Corollary 4.5 41
- D.6 Proof of Proposition 4.6 41
- E Proofs in Section 5 42
- E.1 Proof of Theorem 5.1 . . 42
- E.2 Vector-valued predictors . . 45
- F Proofs in Section 6 45
- F.1 Preliminaries . 45
- F.2 Proof of Theorem 6.1 . 47
- F.3 Proof of Theorem 6.2 . 50
- F.4 Proof of Theorem 6.3 . 51
- G Proof in Section 7 53

- G.1 Proof of Proposition 7.1 53
- H Additional theoretical results 55
- H.1 Non-monotonicity in the fresh unlabeled sample size 55
- H.2 Non-identifiability of tuning without labeled data 58
- I Additional experiments 60
- I.1 Real-world regression tasks with different student regularization levels 60
- I.2 Linear probing experiments on real datasets . . 63
- I.3 Synthetic experiments for ridge regression 67
- I.4 Synthetic experiments for logistic regression 69
- J Experiment details 71
- J.1 Ridge regression experiments 71
- J.2 Linear probing experiments 72
- J.3 Synthetic experiments 73

## A Notation

General. We denote vectors by lowercase letters and matrices by uppercase letters. We use blackboard letters for standard number systems: N denotes the positive integers, R the real numbers, and R the extended real line.

For a positive integer n, we write $[ n ] : = \{ 1 , \ldots , n \}$ . For $x , y \in \mathbb { R }$ , we write x $\wedge   y : = \operatorname* { m i n } \{ x , y \}$ and $x \vee y : = \operatorname* { m a x } \{ x , y \}$ . For an event or set $A ,   \mathbb { 1 } _ { A }$ denotes its indicator.

Linear algebra. For a vector $x ,   \| x \| _ { 2 }$ denotes its Euclidean norm; when the subscript is omitted for simplicity, ∥x∥ has the same meaning. For a matrix $X \in \mathbb { R } ^ { n \times p } ,   X ^ { \top } \in \mathbb { R } ^ { p \times n }$ denotes its transpose and $X ^ { \dagger } \in \mathbb { R } ^ { p \times n }$ its Moore–Penrose pseudoinverse. For a square matrix $A \in \mathbb { R } ^ { p \times p } ,   \mathrm { t r } ( A )$ denotes its trace and ${ \overline { { \operatorname { t r } } } } ( A ) : = \operatorname { t r } ( A ) / p$ its normalized trace. If A is invertible, $A ^ { - 1 }$ denotes its inverse. For a symmetric positive semidefinite matrix $\Sigma ,   \Sigma ^ { 1 / 2 }$ denotes its principal square root. The $p \times p$ identity matrix is denoted by $I _ { p } ,$ , or simply by I when its dimension is clear. For a matrix $X ,   \| X \| _ { \mathrm { o p } }$ denotes the operator norm induced by the Euclidean vector norm, and $\| X \| _ { F }$ denotes the Frobenius norm. For a matrix $M ,   \| M \| _ { \mathrm { t r } }$ denotes its trace norm, equal to the sum of its singular values.

Asymptotics. For $Y \geq 0$ , we write $X   =   O _ { \alpha } ( Y )$ if $| X |   \leq   C _ { \alpha } Y$ , where $C _ { \alpha }$ may depend on the ambient parameter α but not on the other parameters under consideration. We use $O _ { p }$ for the corresponding probabilistic order notation. The notation $\Theta ( 1 )$ denotes a quantity whose absolute value is bounded above and away from zero by constants independent of the asymptotic index. We write $X _ { n } \xrightarrow { \mathrm { p } } X$ for convergence in probability and $X _ { n } \xrightarrow { \mathrm { a . s . } } X$ for almost sure convergence. When the mode of convergence is clear from context, we write $X _ { n } \to Y _ { n }$ to mean $| X _ { n } - Y _ { n } | \to 0$ in that mode. We use C and $C ^ { \prime }$ for generic positive absolute constants whose values may change from line to line.

## B Further related work

Retraining on synthetic labels and model collapse. Beyond a single round of pure-distillation, recent work studies how recursively training on model-generated data can degrade performance, a phenomenon known as model collapse (Shumailov et al., 2024; Alemohammad et al., 2023; Dohmatob et al., 2024; Gerstgrasser et al., 2024; Schaeffer et al., 2025; Dohmatob et al., 2025). He et al. (2026) and Garg et al. (2026) study infinitely repeated schemes for ridge and ridgeless regression that mix ground-truth and synthetic labels with a fixed weight $w \in [ 0 , 1 ]$ to prevent such degradation. Bakshi and Chakraborty (2026) studies an extension of this iterative training framework to the next-token prediction setting, using a mixture of real and synthetic data at the population level. Dohmatob et al. (2025) use the term “strong model collapse” when a model trained on synthetic data has worse population risk than one trained only on ground-truth data. Our setting differs in two respects: we study a fixed, finite distillation procedure using fresh unlabeled covariates, and the final predictor mixes predictions rather than recursively replacing ground-truth data with synthetic data. Accordingly, our results concern the benefits of post hoc prediction mixing, rather than the long-run stability of repeated synthetic training; see Sections 4 and 6.

Risk estimation and tuning. Our calibration analysis in Section 5 connects to the literature on out-of-sample risk estimation for high-dimensional ridge regression and related models, including analyses based on leave-one-out and generalized cross-validation (Rad and Maleki, 2020; Patil et al., 2021, 2022b; Wei et al., 2022). Risk estimation has also been studied for finite ensembles of penalized estimators and subagged regularized M-estimators (Bellec et al., 2025; Koriyama et al., 2026). Unlike those settings, PMSD combines two predictors linked through pseudo-labeling, and our goal is to estimate their residual correlation and optimal mixing weight using a small independent labeled calibration sample, without retraining either model.

## C Proofs in Section 3

## C.1 Preliminaries

Define the empirical covariance matrices for the teacher’s training covariates and the student’s fresh covariates, together with their resolvents, by

$$
\widehat { \Sigma } : = \frac { 1 } { n _ { t } } X ^ { \top } X , \qquad \widetilde { \Sigma } : = \frac { 1 } { n _ { s } } \widetilde { X } ^ { \top } \widetilde { X } , \qquad Q _ { \lambda _ { t } } : = ( \widehat { \Sigma } + \lambda _ { t } I _ { p } ) ^ { - 1 } , \qquad \widetilde { Q } _ { \lambda _ { s } } : = ( \widetilde { \Sigma } + \lambda _ { s } I _ { p } ) ^ { - 1 } .
$$

The teacher coefficient is $\beta _ { \lambda _ { t } } : = Q _ { \lambda _ { t } } X ^ { \top } y / n _ { t }$ . The fresh-X pure-distilled (PD) coefficient is

$$
\beta _ { \mathsf { p d } , \lambda _ { s } } : = \widetilde { Q } _ { \lambda _ { s } } \mathop { \widetilde { \Sigma } } \beta _ { \lambda _ { t } } = \big ( I _ { p } - \lambda _ { s } \widetilde { Q } _ { \lambda _ { s } } \big ) \beta _ { \lambda _ { t } } .
$$

The prediction-mixed student family is

$$
f _ { \mathsf { p m s d } , \lambda _ { t } , \lambda _ { s } , \xi } ( x ) = ( 1 - \xi ) f _ { \lambda _ { t } } ( x ) + \xi f _ { \mathsf { p d } , \lambda _ { s } } ( x ) , \qquad f _ { \lambda _ { t } } ( x ) = x ^ { \top } \beta _ { \lambda _ { t } } , f _ { \mathsf { p d } , \lambda _ { s } } ( x ) = x ^ { \top } \beta _ { \mathsf { p d } , \lambda _ { s } } .
$$

Recall the in-distribution risks and correlation

$$
R ( \lambda _ { t } ) : = \mathbb { E } [ ( y _ { 0 } - f _ { \lambda _ { t } } ( x _ { 0 } ) ) ^ { 2 } \mid \mathcal { D } _ { \operatorname { l a b } } ] , \qquad R _ { \mathsf { p d } } ( \lambda _ { s } ) : = \mathbb { E } [ ( y _ { 0 } - f _ { \mathsf { p d } , \lambda _ { s } } ( x _ { 0 } ) ) ^ { 2 } \mid \mathcal { D } _ { \operatorname { l a b } } , \mathcal { D } _ { \operatorname { u n l a b } } ] ,
$$

$$
C ( \lambda _ { t } , \lambda _ { s } ) : = \mathbb { E } [ ( y _ { 0 } - f _ { \lambda _ { t } } ( x _ { 0 } ) ) ( y _ { 0 } - f _ { \mathsf { p d } , \lambda _ { s } } ( x _ { 0 } ) ) \mid \mathcal { D } _ { \operatorname { l a b } } , \mathcal { D } _ { \operatorname { u n l a b } } ] ,
$$

$$
R _ { \mathsf { p m s d } } ( \lambda _ { t } , \lambda _ { s } , \xi ) = \mathbb { E } [ ( y _ { 0 } - f _ { \mathsf { p m s d } , \lambda _ { t } , \lambda _ { s } , \xi } ( x _ { 0 } ) ) ^ { 2 } \mid \mathcal { D } _ { \operatorname { l a b } } , \mathcal { D } _ { \operatorname { u n l a b } } ] ,
$$

Denote the deterministic equivalents of the first three quantities by $\mathcal { R } ( \lambda _ { t } ) ,   \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } )$ , and $\mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ respectively. Also define $D ( \lambda _ { t } , \lambda _ { s } ) : = R ( \lambda _ { t } ) + R _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 C ( \lambda _ { t } , \lambda _ { s } ) \geq 0 .$

Recall the random-design model in Assumption A. The population L<sub>2</sub>-projection coefficient, residual, and residual variance are

$$
\beta : = \mathbb { E } [ x x ^ { \top } ] ^ { - 1 } \mathbb { E } [ x y ] = \Sigma _ { t } ^ { - 1 } \mathbb { E } [ x y ] , \qquad \varepsilon : = y - x ^ { \top } \beta , \qquad \sigma ^ { 2 } : = \mathbb { E } [ \varepsilon ^ { 2 } ] .
$$

Then $\mathbb { E } [ x \varepsilon ] = 0$ (equivalently, $\mathbb { E } [ z   \varepsilon ] = 0 )$ and $\mathbb { E } [ \varepsilon ] = 0$ . Throughout, we consider in-distribution prediction: the test pair $( x _ { 0 } , y _ { 0 } )$ is an independent copy of $( x , y )$ , so $y _ { 0 } = \boldsymbol { x } _ { 0 } ^ { \top } \boldsymbol { \beta } + \varepsilon _ { 0 }$ , with $\mathbb { E } [ x _ { 0 } \varepsilon _ { 0 } ] = 0$ and $\mathbb { E } [ \varepsilon _ { 0 } ^ { 2 } ] = \sigma ^ { 2 }$

## C.2 Proof of Proposition 3.1

Proof of Proposition 3.1. Let $e : = y _ { 0 } { - } f _ { \lambda _ { t } } ( x _ { 0 } )$ and $e _ { \mathsf { p d } } : = y _ { 0 } { - } f _ { \mathsf { p d } , \lambda _ { s } } ( x _ { 0 } )$ . Since $y _ { 0 } { - } f _ { \mathsf { p m s d } , \lambda _ { t } , \lambda _ { s } , \xi } ( x _ { 0 } ) =$ $( 1 - \xi ) e + \xi e _ { \mathrm { p d } }$ , we have

$$
\begin{aligned} { R _ { \mathsf { p m s d } } ( \lambda _ { t } , \lambda _ { s } , \xi ) } & { { } = ( 1 - \xi ) ^ { 2 } R ( \lambda _ { t } ) + \xi ^ { 2 } R _ { \mathsf { p d } } ( \lambda _ { s } ) + 2 \xi ( 1 - \xi ) C ( \lambda _ { t } , \lambda _ { s } ) } \\ { } & { { } = R ( \lambda _ { t } ) - 2 \xi ( R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) ) + \xi ^ { 2 } D ( \lambda _ { t } , \lambda _ { s } ) . } \\ \end{aligned}\tag{28}
$$

If $D ( \lambda _ { t } , \lambda _ { s } ) \; > \; 0$ , this is a strictly convex quadratic in $\xi$ with unique minimizer $\xi ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) \; = \;$ $( R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) ) / D ( \lambda _ { t } , \lambda _ { s } )$ . Substitution gives

$$
R _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = R ( \lambda _ { t } ) - \frac { ( R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) ) ^ { 2 } } { D ( \lambda _ { t } , \lambda _ { s } ) } .\tag{29}
$$

Equivalently, expanding the same quadratic around $\xi = 1$ gives

$$
R _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = R _ { \mathsf { p d } } ( \lambda _ { s } ) - \frac { ( R _ { \mathsf { p d } } ( \lambda _ { s } ) - C ( \lambda _ { t } , \lambda _ { s } ) ) ^ { 2 } } { D ( \lambda _ { t } , \lambda _ { s } ) } ,
$$

which proves both identities in Proposition 3.1.

## C.3 Deterministic equivalents for the proof of Theorem 3.2

Fix $\lambda _ { t } > 0$ . Let $\kappa _ { t } = \kappa _ { t } ( \lambda _ { t } ) > 0$ denote the teacher fixed-point solution

$$
\kappa _ { t } = \lambda _ { t } + \gamma _ { t } \kappa _ { t } \overline { { \operatorname { t r } } } \big ( \Sigma _ { t } ( \Sigma _ { t } + \kappa _ { t } I _ { p } ) ^ { - 1 } \big ) ,\tag{30}
$$

and define

$$
G _ { t } : = ( \Sigma _ { t } + \kappa _ { t } I _ { p } ) ^ { - 1 } .
$$

Likewise, let $\kappa _ { s } = \kappa _ { s } ( \lambda _ { s } ) > 0$ denote the PD student fixed-point solution

$$
\kappa _ { s } = \lambda _ { s } + \gamma _ { s } \kappa _ { s } \overline { { \operatorname { t r } } } \big ( \Sigma _ { s } ( \Sigma _ { s } + \kappa _ { s } I _ { p } ) ^ { - 1 } \big ) ,\tag{31}
$$

and define

$$
G _ { s } : = ( \Sigma _ { s } + \kappa _ { s } I _ { p } ) ^ { - 1 } .
$$

For $i , j \geq 0$ , define the mixed signal-covariance alignment and trace functionals by

$$
q _ { i , j } : = \beta ^ { \top } G _ { t } ^ { i } G _ { s } ^ { j } \Sigma _ { t } \thinspace \beta , \qquad \widetilde { q } _ { i , j } : = \beta ^ { \top } G _ { t } ^ { i } G _ { s } ^ { j } \Sigma _ { s } \thinspace \beta , \qquad t _ { i , j } : = \gamma _ { t } \overline { { \operatorname { t r } } } ( \Sigma _ { t } ^ { 2 } G _ { t } ^ { i } G _ { s } ^ { j } ) ,\tag{32}
$$

and set

$$
b _ { t } : = ( 1 - t _ { 2 , 0 } ) ^ { - 1 } , \quad b _ { s } : = \frac { \gamma _ { s } \: \overline { { \operatorname { t r } } } ( \Sigma _ { s } \Sigma _ { t } G _ { s } ^ { 2 } ) } { 1 - \gamma _ { s } \: \overline { { \operatorname { t r } } } ( \Sigma _ { s } ^ { 2 } G _ { s } ^ { 2 } ) } .
$$

Lemma C.1 (Deterministic equivalents with a deterministic insertion). Let $A \in \mathbb { R } ^ { p \times p }$ be deterministic, symmetric, uniformly bounded in operator norm, and commuting with $\Sigma _ { t }$ . Define

$$
\tau _ { A } : = \gamma _ { t } \overline { { \operatorname { t r } } } ( \Sigma _ { t } G _ { t } A G _ { t } ) .
$$

Then, for each fixed $\lambda _ { t } > 0$

$$
\lambda _ { t } Q _ { \lambda _ { t } } A \asymp \kappa _ { t }   G _ { t } A ,\tag{33}
$$

$$
\lambda _ { t } ^ { 2 } Q _ { \lambda _ { t } } A Q _ { \lambda _ { t } } \asymp \kappa _ { t } ^ { 2 } G _ { t } A G _ { t } + \kappa _ { t } ^ { 2 } b _ { t } \mathop { \tau _ { A } } G _ { t } \Sigma _ { t } G _ { t } ,\tag{34}
$$

and

$$
{ \frac { 1 } { n _ { t } } } \operatorname { t r } ( A { \widehat { \Sigma } } Q _ { \lambda _ { t } } ^ { 2 } ) \xrightarrow { \mathrm { p } } b _ { t }   \tau _ { A } ,\tag{35}
$$

where $b _ { t } : = ( 1 - t _ { 2 , 0 } ) ^ { - 1 }$ and $t _ { 2 , 0 } = \gamma _ { t }   \overline { { \mathrm { t r } } } ( \Sigma _ { t } ^ { 2 } G _ { t } ^ { 2 } )$

Proof of Lemma C.1. The first display (33) follows immediately from the scaled resolvent deterministic equivalent

$$
\lambda _ { t } Q _ { \lambda _ { t } } \asymp \kappa _ { t } G _ { t }
$$

by right-multiplying with the bounded deterministic matrix A.

For (34), we repeat the $2 \times 2$ block linearization used in Lemma B.9 of Dang et al. (2026), with A as the off-diagonal coupling matrix. Concretely, define

$$
\mathbb { H } ( J ) : = \left( \begin{matrix} { \widehat { \Sigma } + \lambda _ { t } I _ { p } } & { J A } \\ { J A } & { \widehat { \Sigma } + \lambda _ { t } I _ { p } } \\ \end{matrix} \right) , \qquad \mathbb { G } ( J ) : = \mathbb { H } ( J ) ^ { - 1 } .
$$

Differentiating at $J = 0$ gives

$$
- ( \mathbb { G } ^ { \prime } ( 0 ) ) _ { 1 2 } = Q _ { \lambda _ { t } } A Q _ { \lambda _ { t } } .
$$

On the deterministic-equivalent side, the same linearization yields a self-consistent equation for the off-diagonal block whose solution is

$$
\lambda _ { t } ^ { 2 } Q _ { \lambda _ { t } } A Q _ { \lambda _ { t } } \asymp \kappa _ { t } ^ { 2 } G _ { t } A G _ { t } + \kappa _ { t } ^ { 2 } b _ { t } \mathop { \tau _ { A } } G _ { t } \Sigma _ { t } G _ { t } ,
$$

where the scalar correction factor is

$$
b _ { t } = ( 1 - t _ { 2 , 0 } ) ^ { - 1 } , \qquad t _ { 2 , 0 } = \gamma _ { t } \overline { { \operatorname { t r } } } ( \Sigma _ { t } ^ { 2 } G _ { t } ^ { 2 } ) .
$$

Finally, using the exact identity

$$
\widehat { \Sigma } Q _ { \lambda _ { t } } ^ { 2 } = Q _ { \lambda _ { t } } - \lambda _ { t } Q _ { \lambda _ { t } } ^ { 2 } ,
$$

we have

$$
\frac { 1 } { n _ { t } } \operatorname { t r } ( A \widehat { \Sigma } Q _ { \lambda _ { t } } ^ { 2 } ) = \gamma _ { t } \overline { { \operatorname { t r } } } ( A Q _ { \lambda _ { t } } ) - \lambda _ { t } \gamma _ { t } \overline { { \operatorname { t r } } } ( A Q _ { \lambda _ { t } } ^ { 2 } ) .
$$

Let

$$
s _ { A } ( \lambda _ { t } ) : = \gamma _ { t } \overline { { \operatorname { t r } } } ( A Q _ { \lambda _ { t } } ) .
$$

By (33),

$$
s _ { A } ( \lambda _ { t } ) \xrightarrow { \operatorname { p } } \gamma _ { t }   \frac { \kappa _ { t } } { \lambda _ { t } } \overline { { \operatorname { t r } } } ( A G _ { t } ) .
$$

Differentiating this equivalent and using $\kappa _ { t } ^ { \prime } ( \lambda _ { t } ) = b _ { t }$ and $G _ { t } ^ { \prime } ( \lambda _ { t } ) = - \kappa _ { t } ^ { \prime } ( \lambda _ { t } ) G _ { t } ^ { 2 } = - b _ { t } G _ { t } ^ { 2 }$ gives

$$
\frac { 1 } { n _ { t } } \operatorname { t r } ( A \widehat { \Sigma } Q _ { \lambda _ { t } } ^ { 2 } ) = s _ { A } ( \lambda _ { t } ) + \lambda _ { t } s _ { A } ^ { \prime } ( \lambda _ { t } ) \overset { \operatorname { p } } { \to } \gamma _ { t } b _ { t } \overline { { \operatorname { t r } } } \big ( A G _ { t } ( I _ { p } - \kappa _ { t } G _ { t } ) \big ) .
$$

Since $I _ { p } - \kappa _ { t } G _ { t } = \Sigma _ { t } G _ { t }$ , and A commutes with $\Sigma _ { t }$ and $G _ { t }$ , this becomes

$$
\gamma _ { t } b _ { t } \overline { { \operatorname { t r } } } ( A G _ { t } \Sigma _ { t } G _ { t } ) = \gamma _ { t } b _ { t } \overline { { \operatorname { t r } } } ( \Sigma _ { t } G _ { t } A G _ { t } ) = b _ { t } \thinspace \tau _ { A } .
$$

## C.4 Proof of Theorem 3.2

Proof of Theorem 3.2. By Theorem 3.1 of Dang et al. (2026), the teacher risk has the deterministic equivalent

$$
\mathcal { R } ( \lambda _ { t } ) = \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 0 } + \sigma ^ { 2 } .\tag{36}
$$

The next two lemmas give

$$
\begin{aligned} { R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) } & { { } \overset { \operatorname { p } } { \to } \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } \big ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } \big ) , } \\ { D ( \lambda _ { t } , \lambda _ { s } ) } & { { } \overset { \operatorname { p } } { \to } \mathcal { D } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } ^ { 2 } \big ( q _ { 0 , 2 } + b _ { s } \widetilde { q _ { 0 , 2 } } - 2 \kappa _ { t } ( q _ { 1 , 2 } + b _ { s } \widetilde { q _ { 1 , 2 } } ) + \kappa _ { t } ^ { 2 } ( q _ { 2 , 2 } + b _ { s } \widetilde { q _ { 2 , 2 } } ) } \\ { } & { { } \quad + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \: \overline { { \operatorname { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) \big ) . } \\ \end{aligned}
$$

Since $\mathcal { D } ( \lambda _ { t } , \lambda _ { s } ) = \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ , these identities yield closed-form expressions for $\mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } )$ and $\mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$

$$
\mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \sigma ^ { 2 } + \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 0 } - \kappa _ { s } ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } ) ,\tag{37}
$$

$$
\begin{aligned} { \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) = \kappa _ { s } ^ { 2 } \big ( } & { { } q _ { 0 , 2 } + b _ { s } \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } ( q _ { 1 , 2 } + b _ { s } \widetilde { q } _ { 1 , 2 } ) + \kappa _ { t } ^ { 2 } ( q _ { 2 , 2 } + b _ { s } \widetilde { q } _ { 2 , 2 } ) } \\ { } & { { } + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \: \overline { { \operatorname { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) \big ) - \mathcal { R } ( \lambda _ { t } ) + 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) . } \\ \end{aligned}\tag{38}
$$

In the nontrivial case $r ^ { 2 } + \sigma ^ { 2 } > 0$ , we have the scalars $\kappa _ { t } , \kappa _ { s } , b _ { t } , b _ { s } , q _ { 2 , 0 } , t _ { 2 , 2 } > 0$ , and

$$
\begin{aligned} { q _ { 0 , 2 } - 2 \kappa _ { t } q _ { 1 , 2 } + \kappa _ { t } ^ { 2 } q _ { 2 , 2 } } & { { } = \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } v _ { i } } { ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) ^ { 2 } } \left( 1 - \frac { 2 \kappa _ { t } } { \sigma _ { i } + \kappa _ { t } } + \frac { \kappa _ { t } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } \right) } \\ { } & { { } = \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } v _ { i } } { ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) ^ { 2 } } \left( \frac { \sigma _ { i } } { \sigma _ { i } + \kappa _ { t } } \right) ^ { 2 } } \\ { } & { { } = \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 3 } v _ { i } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) ^ { 2 } } \geq 0 , } \\ \end{aligned}
$$

$$
\begin{aligned} { \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } \widetilde { q } _ { 1 , 2 } + \kappa _ { t } ^ { 2 } \widetilde { q } _ { 2 , 2 } } & { { } = \sum _ { i = 1 } ^ { p } \frac { \widetilde { \sigma } _ { i } v _ { i } } { ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) ^ { 2 } } \left( 1 - \frac { 2 \kappa _ { t } } { \sigma _ { i } + \kappa _ { t } } + \frac { \kappa _ { t } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } \right) } \\ { } & { { } = \sum _ { i = 1 } ^ { p } \frac { \widetilde { \sigma } _ { i } v _ { i } } { ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) ^ { 2 } } \left( \frac { \sigma _ { i } } { \sigma _ { i } + \kappa _ { t } } \right) ^ { 2 } } \\ { } & { { } = \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } \widetilde { \sigma } _ { i } v _ { i } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) ^ { 2 } } \geq 0 . } \\ \end{aligned}
$$

Then, the limiting denominator $\mathcal { D } ( \lambda _ { t } , \lambda _ { s } ) = \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } )$ is strictly larger than 0 since

$$
\begin{aligned} { } & { { } \kappa _ { s } ^ { 2 } \Big ( q _ { 0 , 2 } + b _ { s } \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } ( q _ { 1 , 2 } + b _ { s } \widetilde { q } _ { 1 , 2 } ) + \kappa _ { t } ^ { 2 } ( q _ { 2 , 2 } + b _ { s } \widetilde { q } _ { 2 , 2 } ) + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \overline { { \operatorname { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) \Big ) } \\ { } & { { } = \underbrace { \kappa _ { s , 0 } ^ { 2 } \Big ( q _ { 0 , 2 } - 2 \kappa _ { t } q _ { 1 , 2 } + \kappa _ { t } ^ { 2 } q _ { 2 , 2 } } _ { \geq 0 } + \underbrace { b _ { s } ( \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } \widetilde { q } _ { 1 , 2 } + \kappa _ { t } ^ { 2 } \widetilde { q } _ { 2 , 2 } ) } _ { \geq 0 } + \underbrace { b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \overline { { \operatorname { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) } _ { \geq 0 } \Big ) . } \\ \end{aligned}
$$

Substituting these deterministic equivalents into the oracle identities in Proposition 3.1 gives

$$
\begin{aligned} { \xi ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) } & { { } \overset { \operatorname { p } } { \to } \frac { \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } { \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } , } \\ { R _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) } & { { } \overset { \operatorname { p } } { \to } \mathcal { R } ( \lambda _ { t } ) - \frac { \big ( \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \big ) ^ { 2 } } { \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } . } \\ \end{aligned}
$$

Lemma C.2 (Deterministic equivalent for $R - C )$ . Under Assumption $\mathrm { A } .$ , as $n _ { t } , n _ { s } , p \to \infty$ with

$$
0 < \operatorname* { l i m } \operatorname* { i n f } \gamma _ { t } \leq \operatorname* { l i m } \operatorname* { s u p } \gamma _ { t } < \infty , \qquad 0 < \operatorname* { l i m } \operatorname* { i n f } \gamma _ { s } \leq \operatorname* { l i m } \operatorname* { s u p } \gamma _ { s } < \infty ,
$$

for each fixed $\lambda _ { t } > 0$ and $\lambda _ { s } > 0$

$$
R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) \stackrel { \operatorname { p } } { \to } \kappa _ { s } \big ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } \big ) .\tag{39}
$$

Proof of Lemma C.2. Recall that

$$
\beta _ { \lambda _ { t } } : = Q _ { \lambda _ { t } } X ^ { \top } y / n _ { t } , \qquad \beta _ { \mathsf { p d } , \lambda _ { s } } : = \widetilde { Q } _ { \lambda _ { s } } \widetilde { \Sigma } \: \beta _ { \lambda _ { t } } = ( I _ { p } - \lambda _ { s } \widetilde { Q } _ { \lambda _ { s } } ) \beta _ { \lambda _ { t } } ,
$$

Therefore,

$$
R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) = ( \beta _ { \lambda _ { t } } - \beta ) ^ { \top } \Sigma _ { t } ( \beta _ { \lambda _ { t } } - \beta _ { \mathsf { p d } , \lambda _ { s } } ) = \lambda _ { s } \left( \beta _ { \lambda _ { t } } - \beta \right) ^ { \top } \Sigma _ { t } \widetilde { Q } _ { \lambda _ { s } } \beta _ { \lambda _ { t } } .\tag{40}
$$

By the fresh sample resolvent deterministic equivalent,

$$
\lambda _ { s } \widetilde { Q } _ { \lambda _ { s } } \asymp \kappa _ { s } G _ { s } ,
$$

hence

$$
R ( \lambda _ { t } ) - C ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } \left( \beta _ { \lambda _ { t } } - \beta \right) ^ { \top } \Sigma _ { t } G _ { s } \beta _ { \lambda _ { t } } + o _ { p } ( 1 ) .\tag{41}
$$

Now expand

$$
\beta _ { \lambda _ { t } } - \beta = - \lambda _ { t } Q _ { \lambda _ { t } } \beta + Q _ { \lambda _ { t } } X ^ { \top } \varepsilon / n _ { t } , \qquad \beta _ { \lambda _ { t } } = ( I _ { p } - \lambda _ { t } Q _ { \lambda _ { t } } ) \beta + Q _ { \lambda _ { t } } X ^ { \top } \varepsilon / n _ { t } .
$$

With $A _ { s } : = \Sigma _ { t } G _ { s }$ , this gives

$$
( \beta _ { \lambda _ { t } } - \beta ) ^ { \top } A _ { s } \beta _ { \lambda _ { t } } = - \lambda _ { t }   \beta ^ { \top } Q _ { \lambda _ { t } } A _ { s } \beta + \lambda _ { t } ^ { 2 } \beta ^ { \top } Q _ { \lambda _ { t } } A _ { s } Q _ { \lambda _ { t } } \beta + \frac { 1 } { n _ { t } ^ { 2 } } \varepsilon ^ { \top } X Q _ { \lambda _ { t } } A _ { s } Q _ { \lambda _ { t } } X ^ { \top } \varepsilon + \operatorname { L i n } ( \lambda _ { t } ) ,\tag{42}
$$

where $\operatorname { L i n } ( \lambda _ { t } )$ is linear in ε. By the same leave-one-out concentration argument used in Lemma B.3 of Dang et al. (2026), we have Lin $\iota ( \lambda _ { t } ) = o _ { p } ( 1 )$

Apply Lemma C.1 with $A _ { s } = \Sigma _ { t } G _ { s }$ . Because $A _ { s }$ commutes with $\Sigma _ { t }$ ,

$$
\tau _ { A _ { s } } = \gamma _ { t } \mathrm { \overline { { t r } } } ( \Sigma _ { t } ^ { 2 } G _ { t } ^ { 2 } G _ { s } ) = t _ { 2 , 1 } .
$$

Also,

$$
\beta ^ { \top } G _ { t } A _ { s } \beta = \beta ^ { \top } G _ { t } \Sigma _ { t } G _ { s } \beta = q _ { 1 , 1 } , \qquad \beta ^ { \top } G _ { t } A _ { s } G _ { t } \beta = \beta ^ { \top } G _ { t } ^ { 2 } \Sigma _ { t } G _ { s } \beta = q _ { 2 , 1 } .
$$

Therefore,

$$
\begin{aligned} { - \lambda _ { t } \thinspace \beta ^ { \top } Q _ { \lambda _ { t } } } & { { } A _ { s } \beta \xrightarrow { \operatorname { p } } - \kappa _ { t } \thinspace q _ { 1 , 1 } , } \\ { \lambda _ { t } ^ { 2 } \beta ^ { \top } Q _ { \lambda _ { t } } A _ { s } Q _ { \lambda _ { t } } } & { { } \beta \xrightarrow { \operatorname { p } } \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } \thinspace q _ { 2 , 0 } , } \\ \end{aligned}
$$

and

$$
\frac { 1 } { n _ { t } ^ { 2 } } \varepsilon ^ { \top } X Q _ { \lambda _ { t } } A _ { s } Q _ { \lambda _ { t } } X ^ { \top } \varepsilon \stackrel { \operatorname { p } } { \to } \sigma ^ { 2 } \cdot \frac { 1 } { n _ { t } } \operatorname { t r } ( A _ { s } \widehat { \Sigma } Q _ { \lambda _ { t } } ^ { 2 } ) \stackrel { \operatorname { p } } { \to } \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } .
$$

Thus,

$$
\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } \big ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } \big ) .
$$

Lemma C.3 (Deterministic equivalent for D). Under Assumption A, as $n _ { t } , n _ { s } , p \rightarrow$ ∞ with

$$
0 < \operatorname* { l i m } \operatorname* { i n f } \gamma _ { t } \leq \operatorname* { l i m } \operatorname* { s u p } \gamma _ { t } < \infty , \qquad 0 < \operatorname* { l i m } \operatorname* { i n f } \gamma _ { s } \leq \operatorname* { l i m } \operatorname* { s u p } \gamma _ { s } < \infty ,
$$

for each fixed $\lambda _ { t } > 0$ and $\lambda _ { s } > 0$

$$
\begin{aligned} { D ( \lambda _ { t } , \lambda _ { s } ) \overset { \mathbb { P } } { \to } \mathcal { D } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } ^ { 2 } \big ( } & { { } q _ { 0 , 2 } + b _ { s } \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } ( q _ { 1 , 2 } + b _ { s } \widetilde { q } _ { 1 , 2 } ) + \kappa _ { t } ^ { 2 } ( q _ { 2 , 2 } + b _ { s } \widetilde { q } _ { 2 , 2 } ) } \\ { } & { { } + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \operatorname { \overline { { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) \big ) , } \\ \end{aligned}\tag{43}
$$

where $b _ { s } = \big ( \gamma _ { s }   \overline { { \mathrm { t r } } } ( \Sigma _ { s } \Sigma _ { t } G _ { s } ^ { 2 } ) \big ) / \big ( 1 - \gamma _ { s }   \overline { { \mathrm { t r } } } ( \Sigma _ { s } ^ { 2 } G _ { s } ^ { 2 } ) \big )$

Proof of Lemma C.3. We first note the exact identities

$$
\beta _ { \mathsf { p d } , \lambda _ { s } } = ( I _ { p } - \lambda _ { s } \widetilde { Q } _ { \lambda _ { s } } ) \beta _ { \lambda _ { t } } , \qquad \beta _ { \lambda _ { t } } - \beta _ { \mathsf { p d } , \lambda _ { s } } = \lambda _ { s } \widetilde { Q } _ { \lambda _ { s } } \beta _ { \lambda _ { t } } ,
$$

where $\widetilde { Q } _ { \lambda _ { s } } : = ( \widetilde { \Sigma } + \lambda _ { s } I _ { p } ) ^ { - 1 }$ and $\widetilde { \Sigma } = \widetilde { X } ^ { \top } \widetilde { X } / n _ { s }$ . Writing $e _ { \lambda _ { t } } : = \beta _ { \lambda _ { t } } - \beta$ , we have

$$
D ( \lambda _ { t } , \lambda _ { s } ) = ( \beta _ { \lambda _ { t } } - \beta _ { \mathsf { p d } , \lambda _ { s } } ) ^ { \top } \Sigma _ { t } ( \beta _ { \lambda _ { t } } - \beta _ { \mathsf { p d } , \lambda _ { s } } ) = \lambda _ { s } ^ { 2 } \beta _ { \lambda _ { t } } ^ { \top } \widetilde { Q } _ { \lambda _ { s } } \Sigma _ { t } \widetilde { Q } _ { \lambda _ { s } } \beta _ { \lambda _ { t } } .
$$

Applying the fresh-sample analogue of Lemma C.1 with $A   =   \Sigma _ { t }$ , which commutes with $\Sigma _ { s }$ by Assumption A, gives

$$
\lambda _ { s } \widetilde { Q } _ { \lambda _ { s } } \asymp \kappa _ { s } G _ { s } , \qquad \lambda _ { s } ^ { 2 } \widetilde { Q } _ { \lambda _ { s } } \Sigma _ { t } \widetilde { Q } _ { \lambda _ { s } } \asymp \kappa _ { s } ^ { 2 } G _ { s } ^ { 2 } \Sigma _ { t } + \kappa _ { s } ^ { 2 } \frac { \gamma _ { s } \: \overline { { \operatorname { t r } } } ( \Sigma _ { s } \Sigma _ { t } G _ { s } ^ { 2 } ) } { 1 - \gamma _ { s } \: \overline { { \operatorname { t r } } } ( \Sigma _ { s } ^ { 2 } G _ { s } ^ { 2 } ) } G _ { s } \Sigma _ { s } G _ { s } .
$$

Hence,

$$
\begin{aligned} { D ( \lambda _ { t } , \lambda _ { s } ) } & { { } = \beta _ { \lambda _ { t } } ^ { \top } A _ { 2 } \beta _ { \lambda _ { t } } + o _ { p } ( 1 ) , } \\ { A _ { 2 } } & { { } : = \kappa _ { s } ^ { 2 } G _ { s } ^ { 2 } \Sigma _ { t } + \kappa _ { s } ^ { 2 } b _ { s } G _ { s } \Sigma _ { s } G _ { s } , } \\ \end{aligned}\tag{44}
$$

where we denote

$$
b _ { s } : = \frac { \gamma _ { s } \operatorname { \overline { { t r } } } ( \Sigma _ { s } \Sigma _ { t } G _ { s } ^ { 2 } ) } { 1 - \gamma _ { s } \operatorname { \overline { { t r } } } ( \Sigma _ { s } ^ { 2 } G _ { s } ^ { 2 } ) } .
$$

Note that

$$
e _ { \lambda _ { t } } = \beta _ { \lambda _ { t } } - \beta = - \lambda _ { t } Q _ { \lambda _ { t } } \beta + Q _ { \lambda _ { t } } X ^ { \top } \varepsilon / n _ { t } .
$$

For any deterministic positive semidefinite insertion A that commutes with $\Sigma _ { t } .$ , Lemma C.1 gives

$$
e _ { \lambda _ { t } } ^ { \top } A e _ { \lambda _ { t } } \overset { \operatorname { p } } { \to } \kappa _ { t } ^ { 2 } \beta ^ { \top } G _ { t } A G _ { t } \beta + b _ { t } \operatorname { \gamma } _ { t } \overline { { \operatorname { t r } } } ( A \Sigma _ { t } G _ { t } ^ { 2 } ) \left( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } \right) ,
$$

and

$$
e _ { \lambda _ { t } } ^ { \top } A \beta \xrightarrow { \operatorname { p } } - \kappa _ { t }   \beta ^ { \top } G _ { t } A \beta ,
$$

where linear terms in ε are $\rho _ { p } ( 1 )$ by the same leave-one-out concentration argument used in Lemma B.3 of Dang et al. (2026).

Using $\beta _ { \lambda _ { t } } = \beta + e _ { \lambda _ { t } }$ , we therefore obtain

$$
e _ { \lambda _ { t } } ^ { \top } A \beta _ { \lambda _ { t } } = e _ { \lambda _ { t } } ^ { \top } A \beta + e _ { \lambda _ { t } } ^ { \top } A e _ { \lambda _ { t } } \xrightarrow { \operatorname { p } } - \kappa _ { t } \beta ^ { \top } G _ { t } A \beta + \kappa _ { t } ^ { 2 } \beta ^ { \top } G _ { t } A G _ { t } \beta + b _ { t } \operatorname { \gamma } _ { t } \overline { { \operatorname { t r } } } ( A \Sigma _ { t } G _ { t } ^ { 2 } ) \left( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } \right) ,
$$

and

$$
\begin{aligned} { \beta _ { \lambda _ { t } } ^ { \top } A \beta _ { \lambda _ { t } } } & { { } = \beta ^ { \top } A \beta + 2 e _ { \lambda _ { t } } ^ { \top } A \beta + e _ { \lambda _ { t } } ^ { \top } A e _ { \lambda _ { t } } } \\ { \xrightarrow { \operatorname { p } } \beta ^ { \top } A \beta - 2 \kappa _ { t } \beta ^ { \top } G _ { t } A \beta } & { { } + \kappa _ { t } ^ { 2 } \beta ^ { \top } G _ { t } A G _ { t } \beta + b _ { t } \operatorname { \gamma } _ { t } \overline { { \operatorname { t r } } } ( A \Sigma _ { t } G _ { t } ^ { 2 } ) \big ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } \big ) . } \\ \end{aligned}
$$

Substituting $A = A _ { 2 }$ yields

$$
\beta ^ { \top } A _ { 2 } \beta = \kappa _ { s } ^ { 2 } q _ { 0 , 2 } + \kappa _ { s } ^ { 2 } b _ { s } \widetilde { q } _ { 0 , 2 } , \qquad \beta ^ { \top } G _ { t } A _ { 2 } \beta = \kappa _ { s } ^ { 2 } q _ { 1 , 2 } + \kappa _ { s } ^ { 2 } b _ { s } \widetilde { q } _ { 1 , 2 } , \qquad \beta ^ { \top } G _ { t } A _ { 2 } G _ { t } \beta = \kappa _ { s } ^ { 2 } q _ { 2 , 2 } + \kappa _ { s } ^ { 2 } b _ { s } \widetilde { q } _ { 2 , 2 } ,
$$

and

$$
\gamma _ { t } \operatorname { \overline { { t r } } } ( A _ { 2 } \Sigma _ { t } G _ { t } ^ { 2 } ) = \kappa _ { s } ^ { 2 } t _ { 2 , 2 } + \kappa _ { s } ^ { 2 } b _ { s } \gamma _ { t } \operatorname { \overline { { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) .
$$

Finally,

$$
\begin{aligned} { \mathcal { D } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } ^ { 2 } \big ( } & { { } q _ { 0 , 2 } + b _ { s } \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } ( q _ { 1 , 2 } + b _ { s } \widetilde { q } _ { 1 , 2 } ) + \kappa _ { t } ^ { 2 } ( q _ { 2 , 2 } + b _ { s } \widetilde { q } _ { 2 , 2 } ) } \\ { } & { { } + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \operatorname { \overline { { t r } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) \big ) . } \\ \end{aligned}
$$

This proves (43).

## C.5 Background on deterministic equivalents

We use an anisotropic (bilinear-form) notion of deterministic equivalent.

Definition 1 (Deterministic equivalent). Let $A = A _ { p }$ be a (possibly random) $p \times p$ matrix and $\overline { { A } } = \overline { { A } } _ { p }$ a deterministic $p \times p$ matrix. We write $A \asymp \overline { { A } }$ if, for every pair of deterministic vectors $u = u _ { p }$ and $v = v _ { p }$ with $\| u \| _ { 2 } , \| v \| _ { 2 } = O ( 1 )$

$$
u ^ { \top } ( A - { \overline { { A } } } ) v \stackrel { \mathrm { p } } { \rightarrow } 0 .
$$

If $A ( \theta ) , { \overline { { A } } } ( \theta )$ depend on a parameter $\theta$ in an open set $\Theta ,$ we write $A ( \theta ) \asymp \overline { { A } } ( \theta )$ uniformly on compact subsets $o f   \Theta$ if the convergence above holds uniformly over $\theta$ in any compact $K \subset \Theta$

This notion implies trace convergence whenever operator norms are uniformly bounded. In particular, if $A \asymp \overline { { A } }$ and $\| A \| _ { \mathrm { o p } } , \| { \overline { { A } } } \| _ { \mathrm { o p } } = O _ { \mathbb { P } } ( 1 )$ , then ${ \overline { { \operatorname { t r } } } } ( A ) - { \overline { { \operatorname { t r } } } } ( { \overline { { A } } } ) \xrightarrow { \operatorname { p } } 0$

We will also use that uniform deterministic equivalents can be differentiated.

Lemma C.4 (Differentiate a deterministic equivalent). Let $A ( z )$ be random and $\overline { { A } } ( z )$ deterministic, both analytic in a complex neighborhood $U$ of $z _ { 0 }$ . If $A ( z ) \asymp \overline { { A } } ( z )$ locally uniformly on $U$ , then $A ^ { \prime } ( z _ { 0 } ) \asymp \overline { { A ^ { \prime } } } ( z _ { 0 } )$

Proof. For any deterministic u and $v ,$ apply Cauchy’s integral formula to $u ^ { \top } ( A ( z ) - \overline { { A } } ( z ) ) v$ on a sufficiently small circle around $z _ { 0 }$ contained in U. Local uniform convergence makes the resulting contour integral $\rho _ { p } ( 1 )$ □

For the next two lemmas, let ${ \widehat { \Sigma } } = X ^ { \top } X / n$ be a generic sample covariance matrix with population covariance $\Sigma$ and aspect ratio $\gamma = p / n$ , and let $\dot { Q _ { \lambda } } = ( \widehat { \Sigma } + \lambda I _ { p } ) ^ { - 1 }$ . A standard anisotropic local law for sample-covariance resolvents gives the following deterministic equivalent; see, e.g., (Rubio and Mestre, 2011; Knowles and Yin, 2017; Patil and Du, 2023).

Lemma C.5 (Scaled resolvent deterministic equivalent). Under Assumption $\mathrm { A } ,$ for each fixed $\lambda > 0$

$$
\lambda Q _ { \lambda } \asymp \kappa ( \lambda )   ( \Sigma + \kappa ( \lambda ) I _ { p } ) ^ { - 1 } = \kappa G ,\tag{45}
$$

where $\kappa = \kappa ( \lambda ) > 0$ is the unique solution to

$$
\kappa \; = \; \lambda + \gamma   \kappa \overline { { \operatorname { t r } } } \big ( \Sigma ( \Sigma + \kappa I _ { p } ) ^ { - 1 } \big ) ,\tag{46}
$$

and $G = ( \Sigma + \kappa I _ { p } ) ^ { - 1 }$ . The equivalence extends locally uniformly to a complex neighborhood of each $\lambda > 0$ and, in particular, holds uniformly for $\lambda$ in compact subsets of $( 0 , \infty )$

Define

$$
t _ { 2 } ( \lambda ) : = \gamma \operatorname { \overline { { t r } } } ( \Sigma ^ { 2 } G ^ { 2 } ) , \qquad b ( \lambda ) : = \frac { 1 } { 1 - t _ { 2 } ( \lambda ) } .
$$

Lemma C.6 (Derivative of the fixed-point solution). The map $\lambda \mapsto \kappa ( \lambda )$ is differentiable for $\lambda > 0$ and

$$
\kappa ^ { \prime } ( \lambda ) = b ( \lambda ) = \frac { 1 } { 1 - t _ { 2 } ( \lambda ) } .
$$

Proof. Differentiate (46) and use $I _ { p } - \kappa G = \Sigma G$ to obtain

$$
\kappa ^ { \prime } ( \lambda ) \big ( 1 - \gamma   \overline { { \mathrm { t r } } } ( \Sigma ^ { 2 } G ^ { 2 } ) \big ) = 1 .
$$

## D Proofs in Section 4

## D.1 Proof of Proposition 4.1

Proof of Proposition 4.1. For fixed $\lambda _ { t } ,$ define

$$
H ( \kappa _ { s } ) : = \sum _ { j = 1 } ^ { \widetilde { m } } \frac { d _ { j } } { \widetilde { \sigma } _ { ( j ) } + \kappa _ { s } } .
$$

As $\lambda _ { s }$ ranges over $( 0 , \infty )$ , the corresponding fixed-point solution $\kappa _ { s }$ ranges over an interval. Thus, $\lambda _ { t } \in \Lambda _ { t }$ if and only if H vanishes throughout this interval. Clearing the denominators gives

$$
\sum _ { j = 1 } ^ { \widetilde { m } } d _ { j } \prod _ { k \neq j } ( \widetilde { \sigma } _ { ( k ) } + \kappa _ { s } ) = 0 .
$$

The left-hand side is a polynomial that vanishes on an interval and is therefore identically zero. For any $j \in [ \widetilde { m } ]$ , evaluating it at $\kappa _ { s } = - \widetilde { \sigma } _ { ( j ) }$ yields

$$
d _ { j } \prod _ { k \neq j } ( \widetilde { \sigma } _ { ( k ) } - \widetilde { \sigma } _ { ( j ) } ) = 0 .
$$

The eigenvalues $\widetilde { \sigma } _ { ( 1 ) } , \ldots , \widetilde { \sigma } _ { ( \widetilde { m } ) }$ are distinct, so $d _ { j } = 0$ . Conversely, if every $d _ { j } = 0$ , then H is identically zero and $\lambda _ { t } \in \Lambda _ { t }$

We provide a crude upper bound on the cardinality of $\Lambda _ { t }$ using only the weaker necessary condition,

$$
\sum _ { j = 1 } ^ { \widetilde { m } } d _ { j } = \sum _ { i = 1 } ^ { p } c _ { i } = 0 .
$$

This condition is equivalent to

$$
\begin{aligned} { } & { { } \sum _ { i = 1 } ^ { p } \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } \bigg ( \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } - v _ { i } \bigg ) = 0 , } \\ { } & { { } \Leftrightarrow \quad \frac { b _ { t } } { n _ { t } } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } - \kappa _ { t } \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } v _ { i } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } = 0 . } \\ \end{aligned}\tag{47}
$$

For convenience, write $\kappa _ { t }$ as κ. Let m be the number of distinct eigenvalues of $\Sigma _ { t }$ , denoted by $\{ \sigma _ { ( 1 ) } , \ldots , \sigma _ { ( m ) } \}$ . Define

$$
P ( \kappa ) : = \prod _ { j = 1 } ^ { m } ( \sigma _ { ( j ) } + \kappa ) ,
$$

$$
Q ( \kappa ) : = \sum _ { i = 1 } ^ { p } \sigma _ { i } ^ { 2 } \prod _ { j : \sigma _ { ( j ) } \neq \sigma _ { i } } ( \sigma _ { ( j ) } + \kappa ) ^ { 2 } ,
$$

$$
R ( \kappa ) : = \sum _ { i = 1 } ^ { p } \sigma _ { i } v _ { i } \prod _ { j : \sigma _ { ( j ) } \neq \sigma _ { i } } ( \sigma _ { ( j ) } + \kappa ) ^ { 2 } ,
$$

$$
S ( \kappa ) : = \sum _ { i = 1 } ^ { p } \sigma _ { i } ^ { 2 } v _ { i } \prod _ { j : \sigma _ { ( j ) } \neq \sigma _ { i } } ( \sigma _ { ( j ) } + \kappa ) ^ { 2 } .
$$

Then

$$
\begin{aligned} { \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa ) ^ { 2 } } } & { { } = \frac { Q ( \kappa ) } { P ( \kappa ) ^ { 2 } } , \quad \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } v _ { i } } { ( \sigma _ { i } + \kappa ) ^ { 2 } } = \frac { S ( \kappa ) } { P ( \kappa ) ^ { 2 } } , \quad q _ { 2 , 0 } = \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } v _ { i } } { ( \sigma _ { i } + \kappa ) ^ { 2 } } = \frac { R ( \kappa ) } { P ( \kappa ) ^ { 2 } } , } \\ { } & { { } b _ { t } = \frac { 1 } { 1 - t _ { 2 , 0 } } = \frac { 1 } { 1 - \frac { 1 } { n _ { t } } \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa ) ^ { 2 } } } = \frac { P ( \kappa ) ^ { 2 } } { P ( \kappa ) ^ { 2 } - Q ( \kappa ) / n _ { t } } . } \\ \end{aligned}
$$

Substituting these identities into the degeneracy condition and clearing the denominator gives

$$
\frac { Q ( \kappa ) } { n _ { t } } \big ( \kappa ^ { 2 } R ( \kappa ) + \sigma ^ { 2 } P ( \kappa ) ^ { 2 } \big ) - \kappa S ( \kappa ) ( P ( \kappa ) ^ { 2 } - Q ( \kappa ) / n _ { t } ) = 0 .\tag{48}
$$

By construction, deg $P = m$ and deg Q, deg R, deg $S \leq 2 m   -   2$ , so this polynomial has degree at most $4 m - 1$ . When $\beta \neq 0$ , its leading coefficient is $\begin{array} { r } { - \sum _ { i = 1 } ^ { p } \sigma _ { i } ^ { 2 } v _ { i } < 0 } \end{array}$ . If $\beta = 0$ and $\sigma ^ { 2 } > 0$ , the polynomial reduces to $\sigma ^ { 2 } Q ( \kappa ) P ( \kappa ) ^ { 2 } / n _ { t }$ and is again nonzero. Thus, in the nontrivial case $r ^ { 2 } + \sigma ^ { 2 } > 0$ , the degeneracy condition has at most 4m − 1 solutions. Because $\lambda _ { t } \mapsto \kappa _ { t }$ is one-to-one, the same bound applies to the corresponding values of $\lambda _ { t }$

## D.2 Proof of Proposition 4.2

Proof of Proposition 4.2. By Lemma C.2,

$$
\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } \big ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } \big ) .
$$

The equation $\mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = 0$ is therefore equivalent to

$$
- \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } = 0 .\tag{49}
$$

Recall the eigendecompositions $\Sigma _ { t } = U ^ { \top } \operatorname { d i a g } ( \sigma _ { 1 } , \ldots , \sigma _ { p } ) U$ and $\Sigma _ { s } = U ^ { \top } \operatorname { d i a g } ( \widetilde { \sigma } _ { 1 } , \ldots , \widetilde { \sigma } _ { p } ) U$ , and the squared signal-covariance alignment $v _ { i } = ( ( U \beta ) _ { i } ) ^ { 2 }$ . Equation (49) becomes

$$
\begin{aligned} { } & { { } \sum _ { i = 1 } ^ { p } \biggl ( \frac { - \kappa _ { t } \sigma _ { i } v _ { i } } { ( \sigma _ { i } + \kappa _ { t } ) ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) } + \frac { \kappa _ { t } ^ { 2 } \sigma _ { i } v _ { i } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) } + ( \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } ) \frac { 1 } { n _ { t } } \frac { \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } ( \widetilde { \sigma } _ { i } + \kappa _ { s } ) } \biggr ) = 0 } \\ { } & { { } \Leftrightarrow \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } \bigl [ - \kappa _ { t } v _ { i } + ( \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } ) / n _ { t } \bigr ] } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } \frac { 1 } { \widetilde { \sigma } _ { i } + \kappa _ { s } } = 0 . } \\ \end{aligned}\tag{50}
$$

For $i \in [ p ]$ , define $\begin{array} { r } { c _ { i } : = \frac { \kappa _ { t } \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } } [ \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } - v _ { i } ] } \end{array}$ . Then (50) becomes

$$
H ( \kappa _ { s } ) : = \sum _ { i = 1 } ^ { p } \frac { c _ { i } } { \widetilde { \sigma } _ { i } + \kappa _ { s } } = \sum _ { j = 1 } ^ { \widetilde { m } } \frac { d _ { j } } { \widetilde { \sigma } _ { ( j ) } + \kappa _ { s } } = 0 ,\tag{51}
$$

where $\begin{array} { r } { d _ { j } : = \sum _ { k :   \widetilde { \sigma } _ { k } = \widetilde { \sigma } _ { ( j ) } } c _ { k } } \end{array}$

Let $j _ { 1 } < \cdots < j _ { K }$ index the nonzero entries of $( d _ { 1 } , \ldots , d _ { \widetilde { m } } )$ , and let M be the number of sign changes in $( d _ { j _ { 1 } } , \ldots , d _ { j _ { K } } )$ . Because $\lambda _ { t } \notin \Lambda _ { t }$ , Proposition 4.1 ensures that $K \geq 1$ . Suppose, for contradiction, that H has $r > M$ distinct positive roots $0 < x _ { 1 } < \dots < x _ { r }$

Let I contain the indices a at which $d _ { j _ { a } }$ and $d _ { j _ { a + 1 } }$ have opposite signs. For each $a \in \mathcal { I }$ , choose $\eta _ { a } \in ( \widetilde { \sigma } _ { ( j _ { a } ) } , \widetilde { \sigma } _ { ( j _ { a + 1 } ) } )$ and set

$$
Q ( t ) : = c _ { 0 } \prod _ { a \in \mathcal { I } } ( t - \eta _ { a } ) ,
$$

where the sign of $c _ { 0 } \neq 0$ is chosen so that

$$
\operatorname { s i g n } Q ( \widetilde { \sigma } _ { ( j _ { a } ) } ) = \operatorname { s i g n } d _ { j _ { a } } , \qquad a = 1 , \ldots , K .
$$

This construction gives $\deg ( Q ) = M \leq r - 1$ . Define

$$
P ( t ) : = \frac { Q ( t ) } { \prod _ { \ell = 1 } ^ { r } ( t + x _ { \ell } ) } .
$$

Since $\deg ( Q ) \leq r - 1$ , P has the partial fraction decomposition

$$
P ( t ) = \sum _ { \ell = 1 } ^ { r } \frac { y _ { \ell } } { t + x _ { \ell } } , \qquad y _ { \ell } : = \frac { Q ( - x _ { \ell } ) } { \prod _ { k \neq \ell } ( x _ { k } - x _ { \ell } ) } .
$$

Indeed,

$$
Q ( t ) = \sum _ { \ell = 1 } ^ { r } y _ { \ell } \prod _ { k \neq \ell } ( t + x _ { k } ) ,
$$

because the two polynomials have degree at most $r - 1$ and agree at $t = - x _ { 1 } , \ldots , - x _ { r }$

Since $x _ { \ell } > 0$ , the denominator of $P ( \widetilde { \sigma } _ { ( j ) } )$ is positive. Thus, $d _ { j } P ( \widetilde { \sigma } _ { ( j ) } ) > 0$ for every nonzero $d _ { j } ,$ , and

$$
\sum _ { j = 1 } ^ { \widetilde { m } } d _ { j } P ( \widetilde { \sigma } _ { ( j ) } ) > 0 .
$$

On the other hand,

$$
\sum _ { j = 1 } ^ { \widetilde { m } } d _ { j } P ( \widetilde { \sigma } _ { ( j ) } ) = \sum _ { \ell = 1 } ^ { r } y _ { \ell } \sum _ { j = 1 } ^ { \widetilde { m } } \frac { d _ { j } } { \widetilde { \sigma } _ { ( j ) } + x _ { \ell } } = \sum _ { \ell = 1 } ^ { r } y _ { \ell } H ( x _ { \ell } ) = 0 ,\tag{52}
$$

which is a contradiction. Therefore, H has at most M positive roots.

## D.3 Proof of Corollary 4.3

Proof of Corollary 4.3. We consider the following cases.

(a) Isotropic design: equation (51) has no solution if $\textstyle \sum _ { i = 1 } ^ { p } c _ { i } \neq 0$ . Consequently, $\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) <$ $\mathcal { R } ( \lambda _ { t } )$ for all $\lambda _ { s } > 0$

If $\textstyle \sum _ { i = 1 } ^ { p } c _ { i } = 0$ , then $H ( \kappa _ { s } ) \equiv 0$ and $\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = \mathcal { R } ( \lambda _ { t } )$ for all $\lambda _ { s } > 0$ . Since $\begin{array} { r } { \sum _ { i } v _ { i } = \| \beta \| _ { 2 } ^ { 2 } = } \end{array}$ $r ^ { 2 } .$ , this degeneracy condition is equivalent to

$$
{ } - \kappa _ { t } r ^ { 2 } + \gamma _ { t } ( \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } ) = 0 ,\tag{53}
$$

where

$$
q _ { 2 , 0 } = \frac { r ^ { 2 } } { ( 1 + \kappa _ { t } ) ^ { 2 } } , \quad b _ { t } = \frac { ( 1 + \kappa _ { t } ) ^ { 2 } } { ( 1 + \kappa _ { t } ) ^ { 2 } - \gamma _ { t } } ,\tag{54}
$$

$$
\kappa _ { t } = \lambda _ { t } + \gamma _ { t } \frac { \kappa _ { t } } { 1 + \kappa _ { t } } .\tag{55}
$$

From (55),

$$
\lambda _ { t } = \kappa _ { t } - \gamma _ { t } \frac { \kappa _ { t } } { 1 + \kappa _ { t } } = \frac { \kappa _ { t } ( 1 + \kappa _ { t } - \gamma _ { t } ) } { 1 + \kappa _ { t } } .\tag{56}
$$

Since $( 1 + \kappa _ { t } ) ^ { 2 } - \gamma _ { t } > 0$ for $\lambda _ { t } > 0$ , equation (53) can be rewritten as

$$
\begin{aligned} { } & { { } - \kappa _ { t } r ^ { 2 } + \gamma _ { t } \frac { r ^ { 2 } \kappa _ { t } ^ { 2 } + \sigma ^ { 2 } ( 1 + \kappa _ { t } ) ^ { 2 } } { ( 1 + \kappa _ { t } ) ^ { 2 } - \gamma _ { t } } = 0 } \\ { } & { { } \Leftrightarrow \; \kappa _ { t } \big [ ( 1 + \kappa _ { t } ) ^ { 2 } - \gamma _ { t } \big ] = \gamma _ { t } \bigg ( \kappa _ { t } ^ { 2 } + \frac { \sigma ^ { 2 } } { r ^ { 2 } } ( 1 + \kappa _ { t } ) ^ { 2 } \bigg ) } \\ { } & { { } \Leftrightarrow \; \kappa _ { t } ( 1 + \kappa _ { t } ) ( 1 + \kappa _ { t } - \gamma _ { t } ) = \gamma _ { t } \frac { \sigma ^ { 2 } } { r ^ { 2 } } ( 1 + \kappa _ { t } ) ^ { 2 } } \\ { } & { { } \Leftrightarrow \; \frac { \kappa _ { t } ( 1 + \kappa _ { t } - \gamma _ { t } ) } { 1 + \kappa _ { t } } = \gamma _ { t } \frac { \sigma ^ { 2 } } { r ^ { 2 } } . } \\ \end{aligned}\tag{57}
$$

Comparing (56) and (57) shows that the only value satisfying the degeneracy condition is the ridge-optimal $\dot { \lambda _ { t } ^ { \star } } : = \dot { \gamma _ { t } } \sigma ^ { 2 } / r ^ { 2 }$

(b) Spiked covariance model with s spikes: here, $m = s + 1$ , so the sequence $\{ d _ { 1 } , \ldots , d _ { m } \}$ has at most $m - 1 = s$ sign changes. The claim follows from Proposition 4.2.

(c) $\Sigma _ { t }$ with p distinct eigenvalues: we have

$$
d _ { j } = c _ { j } = \frac { \kappa _ { t } \sigma _ { j } ^ { 2 } } { ( \sigma _ { j } + \kappa _ { t } ) ^ { 2 } } \Bigg ( \underbrace { \frac { \kappa _ { t } ^ { 2 } b _ { t } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } } { \kappa _ { t } n _ { t } } } _ { v _ { 0 } } - v _ { j } \Bigg ) .
$$

Since $( v _ { 1 } , \ldots , v _ { p } )$ is monotone and at least one $v _ { i }   \neq   v _ { 0 }$ , not all the $d _ { j }$ vanish, so $\lambda _ { t } \notin \Lambda _ { t }$ by Proposition 4.1. Moreover, $( v _ { 1 } , \ldots , v _ { p } )$ can cross the threshold $v _ { 0 }$ at most once (due to monotonicity), so $( d _ { 1 } , \ldots , d _ { p } )$ has at most one sign change after its zero entries are removed. The claim follows from Proposition 4.2.

## D.4 Proof of Corollary 4.4

Proof of Corollary $4 . 4$ . Since $\lambda _ { t } = \lambda _ { s } = \lambda$ and $\gamma _ { t } = \gamma _ { s }$ , we have $\kappa _ { t } = \kappa _ { s } = \kappa$ and $G _ { t } = G _ { s }$ . Thus, by Lemma C.2,

$$
\mathcal { R } ( \lambda ) - \mathcal { C } ( \lambda , \lambda ) = \kappa \big ( - \kappa q _ { 2 , 0 } + \kappa ^ { 2 } q _ { 3 , 0 } + b _ { t }   t _ { 3 , 0 } \big ( \kappa ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } \big ) \big ) .
$$

Differentiating

$$
\mathcal { R } ( \lambda ) = \sigma ^ { 2 } + \kappa ^ { 2 } b _ { t } \thinspace q _ { 2 , 0 } + \sigma ^ { 2 } u _ { 2 } , \qquad u _ { 2 } = t _ { 2 , 0 } b _ { t } ,
$$

and using the identities

$$
\kappa ^ { \prime } ( \lambda ) = b _ { t } , \qquad q _ { 2 , 0 } ^ { \prime } ( \lambda ) = - 2 b _ { t } q _ { 3 , 0 } , \qquad t _ { 2 , 0 } ^ { \prime } ( \lambda ) = - 2 b _ { t } t _ { 3 , 0 } , \qquad b _ { t } ^ { \prime } ( \lambda ) = - 2 b _ { t } ^ { 3 } t _ { 3 , 0 } , \qquad u _ { 2 } ^ { \prime } ( \lambda ) = - 2 b _ { t } ^ { 3 } t _ { 3 , 0 } ,
$$

we obtain

$$
\mathcal { R } ^ { \prime } ( \lambda ) = - 2 b _ { t } ^ { 2 } \big ( - \kappa q _ { 2 , 0 } + \kappa ^ { 2 } q _ { 3 , 0 } + b _ { t }   t _ { 3 , 0 } \big ( \kappa ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } \big ) \big ) .\tag{58}
$$

Therefore,

$$
\mathcal { R } ( \lambda ) - \mathcal { C } ( \lambda , \lambda ) = - \frac { \kappa } { 2 b _ { t } ^ { 2 } }   \mathcal { R } ^ { \prime } ( \lambda ) .
$$

The strict-improvement and sign claims now follow from Proposition 3.1.

## D.5 Proof of Corollary 4.5

Proof of Corollary 4.5. When $\Sigma _ { s } = I _ { p } ,$ all $\widetilde { \sigma } _ { i }$ equal 1, so (51) becomes

$$
H ( \kappa _ { s } ) = \frac { \sum _ { i = 1 } ^ { p } c _ { i } } { 1 + \kappa _ { s } } .
$$

If the numerator is nonzero, $H ( \kappa _ { s } ) = 0$ has no solution; hence, strict improvement holds for every $\lambda _ { s } > 0$ □

## D.6 Proof of Proposition 4.6

Proof of Proposition $\phi . \mathcal { O } .$ The oracle decomposition in Proposition 3.1 gives

$$
\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \frac { \big ( \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \big ) ^ { 2 } } { \mathcal { R } ( \lambda _ { t } ) + \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - 2 \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) } .\tag{59}
$$

Thus, $\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) \leq \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } )$ , with strict inequality if and only if $\mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \neq 0$

We now characterize this difference. For every $\lambda _ { t } , \lambda _ { s } > 0$

$$
\mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \mathcal { D } ( \lambda _ { t } , \lambda _ { s } ) - \big ( \mathcal { R } ( \lambda _ { t } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) \big ) .\tag{60}
$$

Subtracting the deterministic equivalent for $R - C$ in Lemma C.2 from that for D in Lemma C.3 gives

$$
\begin{aligned} { \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } ^ { 2 } \big ( } & { { } q _ { 0 , 2 } + b _ { s } \widetilde { q } _ { 0 , 2 } - 2 \kappa _ { t } ( q _ { 1 , 2 } + b _ { s } \widetilde { q } _ { 1 , 2 } ) + \kappa _ { t } ^ { 2 } ( q _ { 2 , 2 } + b _ { s } \widetilde { q } _ { 2 , 2 } ) } \\ { } & { { } + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ( t _ { 2 , 2 } + b _ { s } \gamma _ { t } \: \overline { { \iota _ { t } } } ( \Sigma _ { t } \Sigma _ { s } G _ { t } ^ { 2 } G _ { s } ^ { 2 } ) \big ) \big ) } \\ { } & { { } - \kappa _ { s } \big ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } \big ) . } \\ \end{aligned}\tag{61}
$$

When $\Sigma _ { s } = \Sigma _ { t } .$ , we have $\widetilde { q } _ { i , j } = q _ { i , j }$ and $1 + b _ { s } = 1 / ( 1 - \gamma _ { s }   \overline { { \mathrm { t r } } } ( \Sigma _ { t } ^ { 2 } G _ { s } ^ { 2 } ) )$ . Hence,

$$
\begin{aligned} { \mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = \kappa _ { s } ^ { 2 } } & { { } ( 1 + b _ { s } ) \big ( q _ { 0 , 2 } - 2 \kappa _ { t } q _ { 1 , 2 } + \kappa _ { t } ^ { 2 } q _ { 2 , 2 } + b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) t _ { 2 , 2 } \big ) } \\ { } & { { } \quad - \kappa _ { s } \big ( - \kappa _ { t } q _ { 1 , 1 } + \kappa _ { t } ^ { 2 } q _ { 2 , 1 } + \kappa _ { t } ^ { 2 } b _ { t } t _ { 2 , 1 } q _ { 2 , 0 } + \sigma ^ { 2 } b _ { t } t _ { 2 , 1 } \big ) . } \\ \end{aligned}\tag{62}
$$

Setting the right-hand side of (62) to zero and simplifying gives

$$
\frac { \kappa _ { s } } { 1 - \frac { \gamma _ { s } } { p } \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { s } ) ^ { 2 } } } \cdot \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 3 } v _ { i } + \frac { \gamma _ { t } } { p } \sigma _ { t } ^ { 2 } b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } ( \sigma _ { i } + \kappa _ { s } ) ^ { 2 } } = \sum _ { i = 1 } ^ { p } \frac { \sigma _ { i } ^ { 2 } } { ( \sigma _ { i } + \kappa _ { t } ) ^ { 2 } ( \sigma _ { i } + \kappa _ { s } ) } \biggl ( - \kappa _ { t } v _ { i } + \frac { \gamma _ { t } } { p } b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \biggr ) .
$$

Under the isotropic design $\Sigma _ { t } = \Sigma _ { s } = I _ { p }$ , this simplifies to

$$
\begin{aligned} { } & { { } \frac { \kappa _ { s } ( 1 + \kappa _ { s } ) ^ { 2 } } { ( 1 + \kappa _ { s } ) ^ { 2 } - \gamma _ { s } } \cdot \frac { r ^ { 2 } + \gamma _ { t } b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) } { ( 1 + \kappa _ { t } ) ^ { 2 } ( 1 + \kappa _ { s } ) ^ { 2 } } = \frac { - \kappa _ { t } r ^ { 2 } + \gamma _ { t } b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) } { ( 1 + \kappa _ { t } ) ^ { 2 } ( 1 + \kappa _ { s } ) } } \\ { } & { { } \Leftrightarrow \big [ r ^ { 2 } + \gamma _ { t } b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ] \kappa _ { s } ( 1 + \kappa _ { s } ) = \big [ - \kappa _ { t } r ^ { 2 } + \gamma _ { t } b _ { t } ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } ) \big ] \big [ ( 1 + \kappa _ { s } ) ^ { 2 } - \gamma _ { s } \big ] } \\ { } & { { } \Leftrightarrow ( 1 + \kappa _ { t } ) r ^ { 2 } \kappa _ { s } ^ { 2 } + \big [ ( 1 + 2 \kappa _ { t } ) r ^ { 2 } - \gamma _ { t } b _ { t } \big ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } \big ) \big ] \kappa _ { s } + ( 1 - \gamma _ { s } ) \big [ \kappa _ { t } r ^ { 2 } - \gamma _ { t } b _ { t } \big ( \kappa _ { t } ^ { 2 } q _ { 2 , 0 } + \sigma ^ { 2 } \big ) \big ] = 0 . } \\ \end{aligned}
$$

The left-hand side is a polynomial of degree at most two in $\kappa _ { s }$ . In the nontrivial case $r ^ { 2 } + \sigma ^ { 2 } > 0$ , it is not identically zero: if $r ^ { 2 } > 0$ , its quadratic coefficient is $( 1 + \kappa _ { t } ) r ^ { 2 } > 0$ , while if $r ^ { 2 } = 0$ and $\sigma ^ { 2 } > 0 .$ , its linear coefficient is $- \gamma _ { t } b _ { t } \sigma ^ { 2 } < 0$ . Therefore, for any fixed $\lambda _ { t } > 0 ,$ there are at most two values of $\kappa _ { s }$ , and hence at most two corresponding choices of $\lambda _ { s } ,$ for which $\mathcal { R } _ { \mathsf { p d } } ( \lambda _ { s } ) - \mathcal { C } ( \lambda _ { t } , \lambda _ { s } ) = 0$

## E Proofs in Section 5

## E.1 Proof of Theorem 5.1

We prove a slightly more general finite-candidate version of Theorem 5.1. This version is useful when the same calibration set is used to choose among finitely many student regularization parameters $\lambda _ { s } .$ , unlabeled sample sizes $n _ { s } ,$ , or other finite hyperparameter choices.

The argument is straightforward: once the teacher and fresh-X pure-distilled student are fixed, calibration estimates only the risks and residual correlation of two fixed predictors. Thus, no high-dimensional condition on $p / n _ { \mathrm { c a l } }$ is needed.

Let $\mathcal { G }$ denote the sigma-field generated by the deployed teacher, the fresh unlabeled covariates, and all fitted pure-distilled students under consideration. Conditionally on $\mathcal { G }$ , the teacher and student predictors are fixed functions. For a single candidate $f _ { \mathsf { p d } }$ , let $( X _ { i } ^ { \mathrm { c a l } } , Y _ { i } ^ { \mathrm { c a l } } ) _ { i = 1 } ^ { n _ { \mathrm { c a l } } }$ be an independent labeled calibration sample drawn from the target test distribution. Define

$$
e _ { i } : = Y _ { i } ^ { \mathrm { c a l } } - f ( X _ { i } ^ { \mathrm { c a l } } ) , \qquad e _ { i } ^ { \mathsf { p d } } : = Y _ { i } ^ { \mathrm { c a l } } - f _ { \mathsf { p d } } ( X _ { i } ^ { \mathrm { c a l } } ) .
$$

The oracle quantities are

$$
R : = \mathbb { E } [ ( e ) ^ { 2 } \mid \mathcal { G } ] , \qquad R _ { \mathsf { p d } } : = \mathbb { E } [ ( e ^ { \mathsf { p d } } ) ^ { 2 } \mid \mathcal { G } ] , \qquad C : = \mathbb { E } [ e ^ { } e ^ { \mathsf { p d } } \mid \mathcal { G } ] ,
$$

where $( e , e ^ { \mathsf { p d } } )$ denotes an independent test residual pair. The calibration estimates are

$$
\widehat { R } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } ( e _ { i } ) ^ { 2 } , \qquad \widehat { R } _ { \mathsf { p d } } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } ( e _ { i } ^ { \mathsf { p d } } ) ^ { 2 } , \qquad \widehat { C } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } e _ { i } e _ { i } ^ { \mathsf { p d } } .
$$

We first prove the following finite-candidate result.

Theorem E.1 (Calibration consistency, finite-candidate version). Fix a finite collection of candidate pure-distilled students

$$
f _ { \mathsf { p d } } ^ { ( 1 ) } , \ldots , f _ { \mathsf { p d } } ^ { ( J ) }
$$

with $J < \infty$ , and condition on $\mathcal { G } .$ For each $j \in [ J ]$ , define

$$
R _ { \mathsf { p d } , j } : = \mathbb { E } [ ( e _ { j } ^ { \mathsf { p d } } ) ^ { 2 } \mid \mathcal { G } ] , \qquad C _ { j } : = \mathbb { E } [ e ^ { } e _ { j } ^ { \mathsf { p d } } \mid \mathcal { G } ] , \qquad D _ { j } : = R + R _ { \mathsf { p d } , j } - 2 C _ { j } ,
$$

where $e _ { j } ^ { \mathsf { p d } } : = Y - f _ { \mathsf { p d } } ^ { ( j ) } ( X )$ for an independent target-distribution pair $( X , Y )$ . For the calibration observations, let

$$
e _ { i , j } ^ { \mathsf { p d } } : = Y _ { i } ^ { \mathrm { c a l } } - f _ { \mathsf { p d } } ^ { ( j ) } ( X _ { i } ^ { \mathrm { c a l } } ) ,
$$

and define

$$
\widehat { R } _ { \mathsf { p d } , j } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } ( e _ { i , j } ^ { \mathsf { p d } } ) ^ { 2 } , \qquad \widehat { C } _ { j } ^ { \mathrm { c a l } } : = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } e _ { i } e _ { i , j } ^ { \mathsf { p d } } .
$$

Assume that there exists $d _ { 0 } > 0$ such that

$$
\operatorname* { m i n } _ { j \in [ J ] } D _ { j } \geq d _ { 0 } ,
$$

and that the conditional variances of

$$
( e ) ^ { 2 } , \qquad ( e _ { j } ^ { \mathsf { p d } } ) ^ { 2 } , \qquad e e _ { j } ^ { \mathsf { p d } } , \qquad j \in [ J ] ,
$$

are bounded uniformly over $j \in [ J ]$ . Then, as $n _ { \mathrm { c a l } } \to \infty$

$$
\operatorname* { m a x } _ { j \in [ J ] } \bigl | \widehat { \xi } _ { \operatorname { c a l } , j } ^ { \star } - \xi _ { j } ^ { \star } \bigr | \overset { \operatorname { p } } { \to } 0 , \qquad \operatorname* { m a x } _ { j \in [ J ] } \bigl | \widehat { R } _ { \operatorname { \mathsf { p m s d } } , \operatorname { c a l } , j } ^ { \star } - R _ { \operatorname { \mathsf { p m s d } } , j } ^ { \star } \bigr | \overset { \operatorname { p } } { \to } 0 ,
$$

where

$$
\xi _ { j } ^ { \star } : = \frac { R - C _ { j } } { D _ { j } } , \qquad R _ { \mathsf { p m s d } , j } ^ { \star } : = R - \frac { ( R - C _ { j } ) ^ { 2 } } { D _ { j } } ,
$$

and $\widehat { \xi } _ { \mathrm { c a l } , j } ^ { \star } ,   \widehat { R } _ { \mathsf { p m s d } , \mathrm { c a l } , j } ^ { \star }$ are the corresponding plug-in calibration estimates. In particular, Theorem 5.1 follows by taking $\tilde { J } = 1$

Proof. We first establish consistency of the three empirical quantities. For the teacher risk estimate, conditional on $\mathcal { G } ,$

$$
\mathbb { E } [ \widehat { R } ^ { \mathrm { c a l } } \mid \mathcal { G } ] = R , \qquad \mathrm { V a r } ( \widehat { R } ^ { \mathrm { c a l } } \mid \mathcal { G } ) = \frac { 1 } { n _ { \mathrm { c a l } } } \operatorname { V a r } ( ( e ) ^ { 2 } \mid \mathcal { G } ) .
$$

The assumed variance bound and Chebyshev’s inequality give

$$
{ \widehat { R } } ^ { \mathrm { c a l } } - R \xrightarrow { \mathrm { p } } 0 .
$$

The same argument, followed by a union bound over the fixed candidate set, gives

$$
\operatorname* { m a x } _ { j \in [ J ] } \bigl | \widehat { R } _ { \mathsf { p d } , j } ^ { \mathrm { c a l } } - R _ { \mathsf { p d } , j } \bigr | \stackrel { \mathrm { p } } { \to } 0 , \qquad \operatorname* { m a x } _ { j \in [ J ] } \bigl | \widehat { C } _ { j } ^ { \mathrm { c a l } } - C _ { j } \bigr | \stackrel { \mathrm { p } } { \to } 0 .
$$

Therefore,

$$
\operatorname* { m a x } _ { j \in [ J ] } \bigl | \widehat { D } _ { j } ^ { \mathrm { c a l } } - D _ { j } \bigr | \stackrel { \mathrm { p } } { \to } 0 , \qquad \widehat { D } _ { j } ^ { \mathrm { c a l } } : = \widehat { R } ^ { \mathrm { c a l } } + \widehat { R } _ { \mathsf { p d } , j } ^ { \mathrm { c a l } } - 2 \widehat { C } _ { j } ^ { \mathrm { c a l } } .
$$

Since minj $D _ { j } \geq d _ { 0 }$ , we have

$$
\operatorname* { m i n } _ { j \in [ J ] } \widehat { D } _ { j } ^ { \mathrm { c a l } } \geq d _ { 0 } / 2
$$

with probability tending to one.

Thus, with probability tending to one, every plug-in denominator is bounded away from zero. Applying the continuous mapping theorem to each candidate and taking the maximum over the fixed finite set yields

$$
\operatorname* { m a x } _ { j \in [ J ] } \bigl | \widehat { \xi } _ { \operatorname { c a l } , j } ^ { \star } - \xi _ { j } ^ { \star } \bigr | \overset { \operatorname { p } } { \to } 0 , \qquad \operatorname* { m a x } _ { j \in [ J ] } \bigl | \widehat { R } _ { \operatorname { \mathsf { p m s d } } , \operatorname { c a l } , j } ^ { \star } - R _ { \operatorname { \mathsf { p m s d } } , j } ^ { \star } \bigr | \overset { \operatorname { p } } { \to } 0 .
$$

□

This finite-candidate consistency statement immediately implies that calibration can also be used for finite hyperparameter selection.

Corollary E.2 (Selecting among finitely many candidates). Under the assumptions of Theorem E.1, let

$$
\widehat { j } \in \operatornamewithlimits { a r g m i n } _ { j \in [ J ] } \widehat { R } _ { \mathsf { p m s d } , \mathsf { c a l } , j } ^ { \star } .
$$

Then

$$
R _ { \mathsf { p m s d } , \widehat { j } } ^ { \star } - \operatorname* { m i n } _ { j \in [ J ] } R _ { \mathsf { p m s d } , j } ^ { \star } \overset { \operatorname { p } } { \to } 0 .
$$

If the oracle minimizer $j ^ { \star } \in$ argminj $R _ { \mathsf { p m s d } , j } ^ { \star }$ is unique and separated by a positive gap, then

$$
\mathbb { P } ( \widehat { j } = j ^ { \star } ) \to 1 .
$$

Proof. Let $\Delta _ { \operatorname { c a l } } : = \operatorname { m a x } _ { j \in [ J ] } | \widehat { R } _ { \mathsf { p m s d } , \operatorname { c a l } , j } ^ { \star } - R _ { \mathsf { p m s d } , j } ^ { \star } |$ . By Theorem E.1, $\Delta _ { \mathrm { c a l } } \xrightarrow { \mathrm { p } }$ 0. By definition of $\widehat { j } .$ ,

$$
\widehat { R } _ { \mathsf { p m s d } , \mathrm { c a l } , \widehat { j } } ^ { \star } \leq \widehat { R } _ { \mathsf { p m s d } , \mathrm { c a l } , j } ^ { \star } \qquad \mathrm { f o r ~ e v e r y ~ } j \in [ J ] .
$$

Let $j ^ { \star } \in$ argminj $R _ { \mathsf { p m s d } , j } ^ { \star } .$ Then

$$
R _ { \mathsf { p m s d } , \widehat { j } } ^ { \star } \leq \widehat { R } _ { \mathsf { p m s d } , \mathsf { c a l } , \widehat { j } } ^ { \star } + \Delta _ { \mathsf { c a l } } \leq \widehat { R } _ { \mathsf { p m s d } , \mathsf { c a l } , j ^ { \star } } ^ { \star } + \Delta _ { \mathsf { c a l } } \leq R _ { \mathsf { p m s d } , j ^ { \star } } ^ { \star } + 2 \Delta _ { \mathsf { c a l } } .
$$

Thus

$$
0 \leq R _ { \mathsf { p m s d } , \widehat { j } } ^ { \star } - \operatorname* { m i n } _ { j \in [ J ] } R _ { \mathsf { p m s d } , j } ^ { \star } \leq 2 \Delta _ { \operatorname { c a l } } \xrightarrow { \operatorname { p } } 0 .
$$

If the minimizer is unique, let

$$
g : = \operatorname* { m i n } _ { j \neq j ^ { \star } } \bigl ( R _ { \mathsf { p m s d } , j } ^ { \star } - R _ { \mathsf { p m s d } , j ^ { \star } } ^ { \star } \bigr ) > 0
$$

denote its separation gap. The event $\Delta _ { \mathrm { c a l } } < g / 2$ then forces ${ \hat { j } } = j ^ { \star }$ . This event has probability tending to one. □

## E.2 Vector-valued predictors

The same calibration method extends directly to vector-valued prediction, which is used in our squared-loss linear-probing experiments. Suppose $Y \in \mathbb { R } ^ { K }$ and predictors $f : \mathcal { X } \rightarrow \mathbb { R } ^ { K }$ are evaluated by squared risk

$$
R ( f ) : = \mathbb { E } \big [ \| Y - f ( X ) \| _ { 2 } ^ { 2 } \big ] .
$$

For two fixed predictors f and $f _ { \mathsf { p d } }$ , define vector residuals

$$
e : = Y - f ( X ) , \qquad e ^ { \mathsf { p d } } : = Y - f _ { \mathsf { p d } } ( X ) ,
$$

and set

$$
R : = \mathbb { E } [ \| e \| _ { 2 } ^ { 2 } ] , \qquad R _ { \mathsf { p d } } : = \mathbb { E } [ \| e ^ { \mathsf { p d } } \| _ { 2 } ^ { 2 } ] , \qquad C : = \mathbb { E } [ \langle e , e ^ { \mathsf { p d } } \rangle ] .
$$

Then the same affine-risk expansion gives

$$
\xi ^ { \star } = \frac { R - C } { R + R _ { \mathsf { p d } } - 2 C } , \qquad R _ { \mathsf { p m s d } } ^ { \star } = R - \frac { ( R - C ) ^ { 2 } } { R + R _ { \mathsf { p d } } - 2 C } .
$$

The calibration estimates are obtained by replacing scalar squares and products with squared Euclidean norms and inner products:

$$
\widehat { R } ^ { \mathrm { c a l } } = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } \| e _ { i } \| _ { 2 } ^ { 2 } , \quad \widehat { R } _ { \mathsf { p d } } ^ { \mathrm { c a l } } = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } \| e _ { i } ^ { \mathsf { p d } } \| _ { 2 } ^ { 2 } , \quad \widehat { C } ^ { \mathrm { c a l } } = \frac { 1 } { n _ { \mathrm { c a l } } } \sum _ { i = 1 } ^ { n _ { \mathrm { c a l } } } \langle e _ { i } , e _ { i } ^ { \mathsf { p d } } \rangle .
$$

The proof of Theorem E.1 applies directly under the corresponding finite-variance assumptions on

$$
\| e \| _ { 2 } ^ { 2 } , \qquad \| e ^ { \mathsf { p d } } \| _ { 2 } ^ { 2 } , \qquad \langle e , e ^ { \mathsf { p d } } \rangle .
$$

A note on the computational cost: The calibration estimator is “one-shot” in the following sense. For a fixed candidate student $f _ { \mathsf { p d } }$ , after training $f _ { \mathsf { p d } }$ once on fresh pseudo-labels, tuning $\xi$ requires only

$$
\big ( f ( x _ { i } ^ { \mathrm { c a l } } ) , f _ { \mathsf { p d } } ( x _ { i } ^ { \mathrm { c a l } } ) , y _ { i } ^ { \mathrm { c a l } } \big ) _ { i = 1 } ^ { n _ { \mathrm { c a l } } } ,
$$

followed by three empirical averages and the closed-form plug-in formula. There is no retraining over candidate mixing weights $\xi .$ If one considers finitely many candidate students, such as different student penalties $\lambda _ { s }$ or different fresh unlabeled sample sizes $n _ { s }$ , each student must be trained once, but the same calibration set can evaluate all candidates by Corollary E.2.

## F Proofs in Section 6

## F.1 Preliminaries

For readability, we write $\rho$ in the finite sample systems below. When $n \rho$ is not an integer, this notation denotes $\rho _ { n } : = \lfloor n \rho \rfloor / n ;$ since $\rho _ { n } \rightarrow \rho ,$ this does not affect the limiting conclusions.

Recall the training objective for the student classifier based on the teacher’s hard labels:

$$
\theta _ { \mathsf { p d } } : = \operatornamewithlimits { a r g m i n } _ { \theta } \underbrace { \frac { 1 } { 2 n } \sum _ { i = 1 } ^ { 2 n } \operatorname { C E } ( \widehat { y } _ { i } , \sigma ( \langle \theta , \phi ( x _ { i } ) \rangle ) ) + \frac { \lambda } { 2 } \| \theta \| ^ { 2 } } _ { \mathcal { L } _ { 1 } ( \theta ) } .\tag{63}
$$

The loss can be rewritten as

$$
\mathcal { L } _ { 1 } ( \theta ) = \frac { 1 } { 2 n } \sum _ { i = 1 } ^ { 2 n } \Bigl ( \operatorname { l o g } \left( 1 + e ^ { \langle \theta , \phi ( x _ { i } ) \rangle } \right) - \widehat { y } _ { i } \langle \theta , \phi ( x _ { i } ) \rangle \Bigr ) + \frac { \lambda } { 2 } \| \theta \| ^ { 2 } ,\tag{64}
$$

$$
\nabla \mathcal { L } _ { 1 } ( \theta ) = \frac { 1 } { 2 n } \sum _ { i = 1 } ^ { 2 n } \Big ( \sigma ( \langle \theta , \phi ( x _ { i } ) \rangle ) - \widehat { y } _ { i } \Big ) \phi ( x _ { i } ) + \lambda \theta .\tag{65}
$$

Setting $\nabla \mathcal { L } _ { 1 } ( \theta ) = 0$ gives

$$
\theta _ { \mathsf { p d } } = \sum _ { i = 1 } ^ { 2 n } \underbrace { \frac { 1 } { 2 n \lambda } \Big ( \widehat { y } _ { i } - \sigma ( \langle \theta _ { \mathsf { p d } } , \phi ( x _ { i } ) \rangle ) \Big ) } _ { : = \alpha ( x _ { i } , \widehat { y } _ { i } ) } \phi ( x _ { i } ) = \sum _ { i = 1 } ^ { 2 n } \alpha ( x _ { i } , \widehat { y } _ { i } ) \phi ( x _ { i } ) .\tag{66}
$$

It follows that

$$
y _ { \mathsf { p d } } ( x _ { i } ) = \sigma ( \langle \theta _ { \mathsf { p d } } , \phi ( x _ { i } ) \rangle ) = \widehat { y } _ { i } - 2 n \lambda \alpha ( x _ { i } , \widehat { y } _ { i } ) .\tag{67}
$$

The following result characterizes these coefficients.

Lemma F.1 (Adapted from Lemma 2 of Das and Sanghavi (2023)). Under Assumption B, let $\bar { \lambda } _ { n } : = 2 n \lambda$ . Then

$$
\alpha ( x _ { i } , \widehat { y } _ { i } ) =  \begin{cases} { - \widehat { \alpha } _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 1 , \operatorname { b a d } } , } \\ { \alpha _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 1 , \operatorname { g o o d } } , } \\ { \widehat { \alpha } _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 0 , \operatorname { b a d } } , } \\ { - \alpha _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 0 , \operatorname { g o o d } } . } \\ \end{cases}  .
$$

Here, $\alpha _ { n } \geq 0$ and $\widehat { \alpha } _ { n } \geq 0$ solve

$$
\left\{ \begin{aligned} { \sigma \Big ( c n ( \alpha _ { n } - ( \alpha _ { n } + \widehat { \alpha } _ { n } ) \rho ) - ( 1 - c ) \widehat { \alpha } _ { n } \Big ) } & { { } = \bar { \lambda } _ { n } \widehat { \alpha } _ { n } } \\ { \sigma \Big ( c n ( \alpha _ { n } - ( \alpha _ { n } + \widehat { \alpha } _ { n } ) \rho ) + ( 1 - c ) \alpha _ { n } \Big ) } & { { } = 1 - \bar { \lambda } _ { n } \alpha _ { n } } \\ \end{aligned} \right. .\tag{68}
$$

By Lemma F.1, the student predictions on the training set are

$$
y _ { \mathsf { p d } } ( x _ { i } ) =  \begin{cases} { \bar { \lambda } _ { n } \widehat { \alpha } _ { n } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 1 , \mathrm { b a d } } , } \\ { 1 - \bar { \lambda } _ { n } \alpha _ { n } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 1 , \mathrm { g o o d } } , } \\ { 1 - \bar { \lambda } _ { n } \widehat { \alpha } _ { n } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 0 , \mathrm { b a d } } , } \\ { \bar { \lambda } _ { n } \alpha _ { n } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 0 , \mathrm { g o o d } } . } \end{cases}\tag{69}
$$

For $\mathcal { Y } _ { \mathsf { p d } }$ to achieve 100% training accuracy with respect to the ground-truth labels, we require $\overline { { \lambda } } _ { n } \dot { \alpha } _ { n } > 0 . 5$ and $\bar { \lambda } _ { n } \alpha _ { n } < 0 . 5$

In Section 6.1, we train a second student on the first student’s soft labels $y _ { \mathsf { p d } } ( \cdot )$ over the same unlabeled set $\mathcal { D } _ { \mathrm { u n l a b } }$ . Its training objective is

$$
\theta _ { \mathsf { p d } } ^ { ( 2 ) } : = \operatornamewithlimits { a r g m i n } _ { \theta } \underbrace { \frac { 1 } { 2 n } \sum _ { i = 1 } ^ { 2 n } \operatorname { C E } ( y _ { \mathsf { p d } } ( x _ { i } ) , \sigma ( \langle \theta , \phi ( x _ { i } ) \rangle ) ) + \frac { \lambda } { 2 } \| \theta \| ^ { 2 } } _ { \mathcal { L } _ { 2 } ( \theta ) } .\tag{70}
$$

Setting $\nabla \mathcal { L } _ { 2 } ( \theta ) = 0$ gives

$$
\theta _ { \mathsf { p d } } ^ { ( 2 ) } = \sum _ { i = 1 } ^ { 2 n } \underbrace { \frac { 1 } { 2 n \lambda } \Big ( y _ { \mathsf { p d } } ( x _ { i } ) - \sigma ( \langle \theta _ { \mathsf { p d } } ^ { ( 2 ) } , \phi ( x _ { i } ) \rangle ) \Big ) } _ { : = \beta _ { i } } \phi ( x _ { i } ) = \sum _ { i = 1 } ^ { 2 n } \beta _ { i } \phi ( x _ { i } ) .\tag{71}
$$

The following lemma characterizes the coefficients $\beta _ { i }$

Lemma F.2 (Adapted from Lemma 3 of Das and Sanghavi (2023)). Under Assumption B, let $\bar { \lambda } _ { n } : = 2 n \lambda$ . Then

$$
\beta _ { i } =  \begin{cases} { - \widehat { \beta } _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 1 , \operatorname { b a d } } , } \\ { \beta _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 1 , \operatorname { g o o d } } , } \\ { \widehat { \beta } _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 0 , \operatorname { b a d } } , } \\ { - \beta _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 0 , \operatorname { g o o d } } } \\ \end{cases}  .\tag{72}
$$

Here, $\beta _ { n }$ and $\widehat { \beta } _ { n }$ solve

$$
\left\{ \begin{aligned} { \sigma \big ( { c n } ( \beta _ { n } - ( \beta _ { n } + \widehat { \beta } _ { n } ) \rho ) - ( 1 - c ) \widehat { \beta } _ { n } \big ) } & { { } = \bar { \lambda } _ { n } \widehat { \alpha } _ { n } + \bar { \lambda } _ { n } \widehat { \beta } _ { n } } \\ { \sigma \big ( { c n } ( \beta _ { n } - ( \beta _ { n } + \widehat { \beta } _ { n } ) \rho ) + ( 1 - c ) \beta _ { n } \big ) } & { { } = 1 - \bar { \lambda } _ { n } \alpha _ { n } - \bar { \lambda } _ { n } \beta _ { n } , } \\ \end{aligned} \right.\tag{73}
$$

where $( \alpha _ { n } , \widehat { \alpha } _ { n } )$ solve (68). If $\overline { { \lambda } } _ { n } \widehat { \alpha } _ { n } < 0 . 5$ and $\overline { { \lambda } } _ { n } \alpha _ { n } < 0 . 5$ , then $\beta _ { n } , \widehat { \beta } _ { n } \geq 0$

By Lemma F.2, the second student’s predictions on the training set are

$$
y _ { \mathsf { p d } } ^ { ( 2 ) } ( x _ { i } ) =  \begin{cases} { \bar { \lambda } _ { n } \widehat { \alpha } _ { n } + \bar { \lambda } _ { n } \widehat { \beta } _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 1 , \operatorname { b a d } } , } \\ { 1 - \bar { \lambda } _ { n } \alpha _ { n } - \bar { \lambda } _ { n } \beta _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 1 , \operatorname { g o o d } } , } \\ { 1 - \bar { \lambda } _ { n } \widehat { \alpha } _ { n } - \bar { \lambda } _ { n } \widehat { \beta } _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 0 , \operatorname { b a d } } , } \\ { \bar { \lambda } _ { n } \alpha _ { n } + \bar { \lambda } _ { n } \beta _ { n } } & { \operatorname { f o r } \: i \in \mathcal { S } _ { 0 , \operatorname { g o o d } } . } \\ \end{cases}\tag{74}
$$

For $y _ { \mathsf { p d } } ^ { ( 2 ) }$ to achieve 100% training accuracy, we require $\overline { { \lambda } } _ { n } ( \widehat { \alpha } _ { n } + \widehat { \beta } _ { n } ) > 0 . 5$ and $\bar { \lambda } _ { n } ( \alpha _ { n } + \beta _ { n } ) < 0 . 5$ To distinguish the affine scores from the thresholded classifiers in (23) and (25), define

$$
s _ { \mathsf { p m s d } , \xi } ( x ) : = ( 1 - \xi ) \widehat { y } ( x ) + \xi y _ { \mathsf { p d } } ( x ) , \qquad s _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) } ( x ) : = ( 1 - \xi ) y _ { \mathsf { p d } } ( x ) + \xi y _ { \mathsf { p d } } ^ { ( 2 ) } ( x ) .
$$

## F.2 Proof of Theorem 6.1

Proof of Theorem 6.1. We first show that when $\bar { \lambda } _ { n } \to \bar { \lambda } \in ( 0 , \infty )$ , there exists $\rho _ { 0 } \in ( 0 , 0 . 5 )$ such that $y _ { \mathsf { p d } }$ has $100(1 - \rho)\%$ population accuracy for every $\rho \in ( \rho _ { 0 } , 0 . 5 )$ , matching the teacher.

$$
\left\{ \begin{aligned} { \sigma \Big ( c n ( \alpha _ { n } - ( \alpha _ { n } + \widehat { \alpha } _ { n } ) \rho ) - ( 1 - c ) \widehat { \alpha } _ { n } \Big ) } & { { } = \bar { \lambda } _ { n } \widehat { \alpha } _ { n } } \\ { \sigma \Big ( c n ( \alpha _ { n } - ( \alpha _ { n } + \widehat { \alpha } _ { n } ) \rho ) + ( 1 - c ) \alpha _ { n } \Big ) } & { { } = 1 - \bar { \lambda } _ { n } \alpha _ { n } } \\ \end{aligned} \right.\tag{75}
$$

The regularized logistic objective is strictly convex, and the feature spans for the two classes are orthogonal, so this system has a unique solution $( \alpha _ { n } , \widehat { \alpha } _ { n } )$ . Because the sigmoid takes values in (0, 1), both $\alpha _ { n }$ and $\widehat { \alpha } _ { n }$ are strictly positive.

Let $T _ { n } : = \alpha _ { n } - ( \alpha _ { n } + \widehat { \alpha } _ { n } ) \rho$ . Suppose, for contradiction, that $\widehat { \alpha } _ { n } \leq \alpha _ { n }$ . Using $\sigma ( z ) = 1 - \sigma ( - z )$ and the monotonicity of the sigmoid,

$$
\begin{aligned} { } & { { } \sigma ( c n T _ { n } - ( 1 - c ) \widehat { \alpha } _ { n } ) = \overline { { \lambda } } _ { n } \widehat { \alpha } _ { n } \leq \overline { { \lambda } } _ { n } \alpha _ { n } = \sigma ( - c n T _ { n } - ( 1 - c ) \alpha _ { n } ) } \\ { } & { { } \Rightarrow \quad c n T _ { n } - ( 1 - c ) \widehat { \alpha } _ { n } \leq - c n T _ { n } - ( 1 - c ) \alpha _ { n } } \\ { } & { { } \Rightarrow \quad 2 c n T _ { n } \leq ( 1 - c ) ( \widehat { \alpha } _ { n } - \alpha _ { n } ) \leq 0 . } \\ \end{aligned}\tag{76}
$$

This is impossible because $\rho < 0 . 5$ and $\widehat { \alpha } _ { n } \leq \alpha _ { n }$ imply $T _ { n } > 0$ . Hence, $\widehat { \alpha } _ { n } > \alpha _ { n }$ . Moreover,

$$
\overline { { \lambda } } _ { n } ( \widehat { \alpha } _ { n } + \alpha _ { n } ) = \sigma ( c n T _ { n } - ( 1 - c ) \widehat { \alpha } _ { n } ) + 1 - \sigma ( c n T _ { n } + ( 1 - c ) \alpha _ { n } ) \leq 1 ,
$$

because $\alpha _ { n } , \widehat { \alpha } _ { n } \geq 0$

Since $\bar { \lambda } _ { n } \rightarrow \bar { \lambda } > 0$ and $\overline { { \lambda } } _ { n } \alpha _ { n } , \overline { { \lambda } } _ { n } \widehat { \alpha } _ { n } \in ( 0 , 1 )$ , the sequence $( \alpha _ { n } , \widehat { \alpha } _ { n } )$ is bounded. Fix $\rho \in ( 0 , 0 . 5 )$ and let

$$
r : = \frac { \rho } { 1 - \rho } \in ( 0 , 1 ) .
$$

Pass to an arbitrary convergent subsequence, still indexed by n, with limit $( \alpha , { \widehat { \alpha } } )$ . Then $0 \leq \alpha \leq { \widehat { \alpha } }$ $\bar { \lambda } ( \alpha + \widehat { \alpha } ) \leq 1$ , and

$$
T : = \operatorname* { l i m } _ { n } T _ { n } = \alpha - ( \alpha + \widehat { \alpha } ) \rho .
$$

We claim that $T = 0$

• If $T > 0$ , both sigmoid arguments in (75) diverge to +∞. Hence, $\bar { \lambda } \widehat { \alpha } = 1 - \bar { \lambda } \alpha = 1$ , so $\widehat { \alpha } > 0$ and $\alpha = 0$ , contradicting $T > 0$

• If $T < 0$ , both arguments diverge to −∞. Hence, $\bar { \lambda } \widehat { \alpha } = 1 - \bar { \lambda } \alpha = 0$ , so $\widehat { \alpha } = 0$ and $\alpha = 1 / \bar { \lambda } > 0$ contradicting $0 \leq \alpha \leq { \widehat { \alpha } }$

Therefore, $T = 0$ , and every subsequential limit satisfies

$$
\alpha = r { \widehat { \alpha } } .\tag{77}
$$

The sequence $n T _ { n }$ is also bounded. Otherwise, pass to a subsequence along which it diverges to +∞ $\mathrm { o r } \mathrm { ~ - } \infty$ and then to a further subsequence along which $( \alpha _ { n } , \widehat { \alpha } _ { n } )$ converges. In the first case, (75) gives $\bar { \lambda } \hat { \alpha } = 1$ and $\bar { \lambda } \alpha = 0 ;$ in the second, it gives $\bar { \lambda } \hat { \alpha } = 0$ and $\bar { \lambda } \alpha = 1$ . Both conclusions contradict (77) because $r > 0$

Consequently, every subsequence of $( \alpha _ { n } , \widehat { \alpha } _ { n } , n T _ { n } )$ has a further convergent subsequence. Let $( \alpha , \widehat { \alpha } , N )$ be any such subsequential limit. Taking limits in (75) gives

$$
\left\{ \begin{aligned} { \sigma \Big ( c N - ( 1 - c ) \widehat { \alpha } \Big ) } & { { } = \bar { \lambda } \widehat { \alpha } } \\ { \sigma \Big ( c N + ( 1 - c ) \alpha \Big ) } & { { } = 1 - \bar { \lambda } \alpha } \\ \end{aligned} \right. \quad \Leftrightarrow \quad \left\{ \begin{aligned} { \sigma \Big ( c N - ( 1 - c ) \widehat { \alpha } \Big ) } & { { } = \bar { \lambda } \widehat { \alpha } } \\ { \sigma \Big ( - c N - ( 1 - c ) \alpha \Big ) } & { { } = \bar { \lambda } \alpha . } \\ \end{aligned} \right.\tag{78}
$$

We now show that this subsequential limit is unique. Let $\mathrm { l o g i t } ( u )   : =   \log \{ u / ( 1 - u ) \}$ . The first equation in (78) implies $0 < \bar { \lambda } \widehat { \alpha } < 1$ , so the logit below is well defined. The first equation in (78) gives

$$
c N = \mathrm { l o g i t } ( \bar { \lambda } \widehat { \alpha } ) + ( 1 - c ) \widehat { \alpha } .
$$

Substituting this identity and $\alpha = r { \widehat { \alpha } }$ into the second equation gives

$$
g _ { r } ( \widehat { \alpha } ) : = \sigma \bigl ( - \operatorname { l o g i t } ( \overline { { \lambda } } \widehat { \alpha } ) - ( 1 - c ) ( 1 + r ) \widehat { \alpha } \bigr ) - \overline { { \lambda } } r \widehat { \alpha } = 0 .\tag{79}
$$

On $h \in ( 0 , 1 / \bar { \lambda } )$ , the function $g _ { r } ( h )$ is strictly decreasing, with

$$
\lim _ { h \downarrow 0 } g _ { r } ( h ) = 1 , \qquad \lim _ { h \uparrow 1 / \bar { \lambda } } g _ { r } ( h ) = - r .
$$

Thus, (79) has a unique solution, denoted $h _ { r }$ . It follows that every subsequential limit is the same:

$$
\widehat { \alpha } = h _ { r } , \qquad \alpha = r h _ { r } , \qquad N = N _ { r } : = \frac { \operatorname { l o g i t } ( \bar { \lambda } h _ { r } ) + ( 1 - c ) h _ { r } } { c } .
$$

Therefore, the full sequence $( \alpha _ { n } , \widehat { \alpha } _ { n } , n T _ { n } )$ converges to $( r h _ { r } , h _ { r } , N _ { r } )$

It remains to study the limit as $\rho \uparrow 0 . 5$ , or equivalently as $r \uparrow 1$ . The unique zero $h _ { r }$ of $g _ { r }$ depends continuously on $r \in ( 0 , 1 ]$ , because $g _ { r } ( h )$ is continuous in $( r , h )$ and strictly decreasing in h. Indeed, if $r _ { k } \rightarrow r ,$ the endpoint limits above ensure that every subsequential limit of $h _ { r _ { k } }$ lies in $( 0 , 1 / \bar { \lambda } )$ and solves $g _ { r } ( h ) = 0 ;$ ; uniqueness then forces that limit to equal $$h _ { r } . \mathrm { ~ A t ~ } r = 1$$ , the continuous extension of the limiting equations in (78) becomes

$$
\sigma ( c N _ { 1 } - ( 1 - c ) h _ { 1 } ) = \overline { { \lambda } } h _ { 1 } , \qquad \sigma ( - c N _ { 1 } - ( 1 - c ) h _ { 1 } ) = \overline { { \lambda } } h _ { 1 } .
$$

The strict monotonicity of the sigmoid implies $N _ { 1 } = 0$ , and the first equation then gives

$$
0 < \bar { \lambda } h _ { 1 } = \sigma ( - ( 1 - c ) h _ { 1 } ) < 0 . 5 .
$$

Consequently,

$$
N _ { r } \to 0 , \qquad h _ { r } \to h _ { 1 } > 0 \qquad \mathrm { a s } \rho \uparrow 0 . 5 .
$$

Hence, there exists $\rho _ { 0 } \in ( 0 , 0 . 5 )$ such that, for every $\rho \in ( \rho _ { 0 } , 0 . 5 )$

$$
c N _ { r } - ( 1 - c ) h _ { r } < 0 , \qquad \bar { \lambda } h _ { r } < 0 . 5 .
$$

Since $\alpha = r h _ { r } < h _ { r }$ , we also have $\bar { \lambda } \alpha < 0 . 5$ . Equation (69) therefore shows that $y _ { \mathsf { p d } }$ misclassifies exactly the samples in $\mathcal { S } _ { 1 , \mathrm { b a d } }$ and $\mathcal { S } _ { 0 , \mathrm { b a d } }$ , and hence has $100(1 - \rho)\%$ population accuracy.

Mixing achieves 100% accuracy for all $\rho < 0 . 5$ . We now prove the second statement of the theorem. Under the assumed regime $\bar { \lambda } _ { n } \to \bar { \lambda } \in ( 0 , \infty )$ , we can choose $\xi \; \mathrm { s o }$ that thresholding the affine score $( 1 - \xi ) \widehat { y } ( x ) + \xi y _ { \mathsf { p d } } ( x )$ yields 100% population accuracy as $n \to \infty$ . The limiting affine scores are

$$
s _ { \mathsf { p m s d } , \xi } ( x _ { i } ) = ( 1 - \xi ) \widehat { y } _ { i } + \xi y _ { \mathsf { p d } } ( x _ { i } ) =  \begin{cases} { \xi \bar { \lambda } \widehat { \alpha } } & { \operatorname { f o r } \; i \in \mathcal { S } _ { 1 , \mathsf { b d a } } , } \\ { 1 - \xi \bar { \lambda } \alpha } & { \operatorname { f o r } \; i \in \mathcal { S } _ { 1 , \mathsf { g o o d } } , } \\ { 1 - \xi \bar { \lambda } \widehat { \alpha } } & { \operatorname { f o r } \; i \in \mathcal { S } _ { 0 , \mathsf { b d a d } } , } \\ { \xi \bar { \lambda } \alpha } & { \operatorname { f o r } \; i \in \mathcal { S } _ { 0 , \mathsf { g o o d } } . } \\ \end{cases}
$$

Since $\widehat { \alpha } > \alpha$ , there are three algebraic cases:

• If $\bar { \lambda } \widehat { \alpha } > 0 . 5 > \bar { \lambda } \alpha$ , then (69) shows that the PD student already achieves $1 0 0 \%$ accuracy as $n \to \infty$ , so we choose $\xi = 1$

$\mathrm { I f } \; 0 . 5 \geq \bar { \lambda } \widehat { \alpha } > \bar { \lambda } \alpha$ , choose $\xi > 1$ such that $\xi \bar { \lambda } \widehat { \alpha } > 0 . 5$ and $\xi \bar { \lambda } \alpha < 0 . 5$ . Such a choice exists because $\widehat { \alpha } > \alpha$

• The case $\bar { \lambda } \widehat { \alpha } > \bar { \lambda } \alpha \geq 0 . 5$ is impossible because $\bar { \lambda } ( \widehat { \alpha } + \alpha ) \leq 1$

## F.3 Proof of Theorem 6.2

Proof of Theorem 6.2. As established in the proof of Theorem 6.1,

$$
\alpha = r \widehat { \alpha } , \qquad r : = \frac { \rho } { 1 - \rho } \in ( 0 , 1 ) , \qquad \overline { { \lambda } } ( \widehat { \alpha } + \alpha ) \leq 1 .
$$

In particular, $\widehat { \alpha } > \alpha > 0$ . Write

$$
P : = \bar { \lambda } \widehat { \alpha } , \qquad Q : = \bar { \lambda } \alpha = r P .
$$

If $P > 0 . 5$ , then $Q   <   0 . 5$ because $P + Q \leq 1$ . Thus, $y _ { \mathsf { p d } }$ already achieves 100% accuracy, and choosing $\xi = 0$ recovers the classifier induced by $y _ { \mathsf { p d } }$ . It remains to consider

$$
0 < Q < P \leq 0 . 5 .\tag{80}
$$

This includes the boundary case $P = 0 . 5$

The equations in (73) imply

$$
0 < \bar { \lambda } _ { n } ( \widehat { \alpha } _ { n } + \widehat { \beta } _ { n } ) < 1 , \qquad 0 < \bar { \lambda } _ { n } ( \alpha _ { n } + \beta _ { n } ) < 1 .
$$

Hence, $( \beta _ { n } , \widehat { \beta } _ { n } )$ is bounded. Let $( \beta , { \widehat { \beta } } )$ be an arbitrary subsequential limit, and define

$$
W _ { n } : = \beta _ { n } - ( \beta _ { n } + \widehat { \beta } _ { n } ) \rho , \qquad W : = \operatorname* { l i m } _ { n } W _ { n } = ( 1 - \rho ) \beta - \rho \widehat { \beta } .
$$

We claim that $W = 0$ . If $W > 0$ , both sigmoid arguments in (73) diverge to +∞, giving

$$
P + \bar { \lambda } \widehat { \beta } = 1 , \qquad Q + \bar { \lambda } \beta = 0 .
$$

Thus, $\widehat { \beta } > 0$ and $\beta < 0$ , contradicting $W > 0.\  If \ W < 0$ , both arguments diverge to $- \infty$ , giving

$$
P + \bar { \lambda } \widehat { \beta } = 0 , \qquad Q + \bar { \lambda } \beta = 1 .
$$

Thus, $\widehat { \beta } < 0$ and $\beta > 0$ , contradicting $W < 0$ . Therefore, every subsequential limit satisfies

$$
\beta = r { \widehat { \beta } } .\tag{81}
$$

The sequence n $W _ { n }$ is bounded as well. Otherwise, pass to a subsequence along which it diverges $to $+ \infty$ or $- \infty$$ and then to a further subsequence along which $( \beta _ { n } , \widehat { \beta } _ { n } )$ converges. The limiting equations would again force $\beta$ and $\widehat { \beta }$ to have opposite signs, contradicting (81). Consequently, every subsequence of $( \beta _ { n } , \widehat { \beta } _ { n } , n W _ { n } )$ has a further convergent subsequence.

Let $( \beta , \widehat { \beta } , M )$ be any such subsequential limit. Using (77) and (81), the limiting equations are

$$
\left\{ \begin{aligned} { \sigma ( c M - ( 1 - c ) \widehat { \beta } ) } & { { } = \bar { \lambda } ( \widehat { \alpha } + \widehat { \beta } ) , } \\ { \sigma ( - c M - ( 1 - c ) r \widehat { \beta } ) } & { { } = \bar { \lambda } r ( \widehat { \alpha } + \widehat { \beta } ) . } \\ \end{aligned} \right.\tag{82}
$$

In particular, $0 < \bar { \lambda } ( \widehat { \alpha } + \widehat { \beta } ) < 1$ , so the logit below is well defined. The first equation implies

$$
c M = \mathrm { l o g i t } \big ( \overline { { { \lambda } } } ( \widehat { { \alpha } } + \widehat { { \beta } } ) \big ) + ( 1 - c ) \widehat { { \beta } } .
$$

For $h \in \left( - \widehat { \alpha } , 1 / \bar { \lambda } - \widehat { \alpha } \right)$ , define

$$
k _ { r } ( h ) : = \sigma \bigl ( - \operatorname { l o g i t } \bigl ( \overline { { \lambda } } ( \widehat { \alpha } + h ) \bigr ) - ( 1 - c ) ( 1 + r ) h \bigr ) - \overline { { \lambda } } r ( \widehat { \alpha } + h ) .\tag{83}
$$

Substituting the expression for M into the second equation in (82) shows that $k _ { r } ( \widehat { \beta } )   =   0$ . The function $k _ { r }$ in (83) is strictly decreasing, with

$$
\operatorname* { l i m } _ { h \downarrow - \widehat { \alpha } } k _ { r } ( h ) = 1 , \qquad \operatorname* { l i m } _ { h \uparrow 1 / \overline { { \lambda } } - \widehat { \alpha } } k _ { r } ( h ) = - r .
$$

Thus, $k _ { r } ( h ) = 0$ has a unique solution, denoted $b _ { r }$ . Moreover,

$$
k _ { r } ( 0 ) = 1 - P - Q > 0 ,
$$

where the strict inequality follows from (80) and $Q = r P < P$ . Therefore,

$$
b _ { r } > 0 , \qquad \widehat { \beta } = b _ { r } , \qquad \beta = r b _ { r } < b _ { r } .
$$

The value of M is then uniquely determined by the first equation in (82). Hence, the full sequence $( \beta _ { n } , \widehat { \beta } _ { n } , n W _ { n } )$ converges to this unique limit.

The limiting affine scores are

$$
s _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) } ( x _ { i } ) =  \begin{cases} { P + \xi \bar { \lambda } b _ { r } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 1 , \mathrm { b a d } } , } \\ { 1 - Q - \xi \bar { \lambda } r b _ { r } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 1 , \mathrm { g o o d } } , } \\ { 1 - P - \xi \bar { \lambda } b _ { r } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 0 , \mathrm { b a d } } , } \\ { Q + \xi \bar { \lambda } r b _ { r } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 0 , \mathrm { g o o d } } . } \end{cases}
$$

Choose ξ such that

$$
\frac { 0 . 5 - P } { \bar { \lambda } b _ { r } } < \xi < \frac { 0 . 5 - Q } { \bar { \lambda } r b _ { r } } .
$$

This interval is nonempty because $P > Q$ and $b _ { r } > r b _ { r } > 0 ;$ its lower endpoint is zero when $P = 0 . 5$ This choice makes the first two scores exceed 0.5 and the last two fall below 0.5, proving the claim. □

## F.4 Proof of Theorem 6.3

Proof of Theorem 6.3. For this proof, write $\lambda _ { n }$ for the regularization parameter at sample size n, so that $\bar { \lambda } _ { n } = 2 n \lambda _ { n }$ and $\lambda _ { n } = \Theta ( 1 )$ . Let $T _ { n } : = \alpha _ { n } - ( \alpha _ { n } + \widehat { \alpha } _ { n } ) \rho .$ The equations in (68) force $\alpha _ { n } , \widehat { \alpha } _ { n } > 0$ We first show that $\alpha _ { n } > \widehat { \alpha } _ { n }$ when $\rho > 0 . 5$ . Suppose instead that $\alpha _ { n } \leq \widehat { \alpha } _ { n }$ . Using $\sigma ( z ) = 1 - \sigma ( - z )$ and the monotonicity of the sigmoid, we have

$$
\begin{aligned} { } & { { } \sigma ( - c n T _ { n } - ( 1 - c ) \alpha _ { n } ) = \overline { { \lambda } } _ { n } \alpha _ { n } \leq \overline { { \lambda } } _ { n } \widehat { \alpha } _ { n } = \sigma ( c n T _ { n } - ( 1 - c ) \widehat { \alpha } _ { n } ) } \\ { } & { { } \Rightarrow \quad - c n T _ { n } - ( 1 - c ) \alpha _ { n } \leq c n T _ { n } - ( 1 - c ) \widehat { \alpha } _ { n } } \\ { } & { { } \Rightarrow \quad 2 c n T _ { n } \geq ( 1 - c ) ( \widehat { \alpha } _ { n } - \alpha _ { n } ) \geq 0 , } \\ \end{aligned}
$$

which is a contradiction because $T _ { n } = ( 1 - \rho ) \alpha _ { n } - \rho \widehat { \alpha } _ { n } < 0$ (recall that $\rho > 0 . 5 )$ . Thus, we must have $\alpha _ { n } > \widehat { \alpha } _ { n }$

Because $\lambda _ { n } = \Theta ( 1 )$ , we have $\bar { \lambda } _ { n } \to \infty$ . Define the scaled coefficients

$$
A _ { n } : = \bar { \lambda } _ { n } \alpha _ { n } , \qquad \widehat { A } _ { n } : = \bar { \lambda } _ { n } \widehat { \alpha } _ { n } , \qquad N _ { n } : = n T _ { n } .
$$

The equations in (68) imply $A _ { n } , \widehat { A } _ { n } \in ( 0 , 1 )$ , so $\alpha _ { n } , \widehat { \alpha } _ { n } \rightarrow 0$ . Moreover,

$$
2 \lambda _ { n } N _ { n } = ( 1 - \rho ) A _ { n } - \rho \widehat { A } _ { n } .\tag{84}
$$

Hence, $( A _ { n } , \widehat { A } _ { n } , N _ { n } )$ is bounded.

Starting from an arbitrary subsequence, pass to a further subsequence along which

$$
( A _ { n } , \widehat { A } _ { n } , N _ { n } , \lambda _ { n } ) \to ( A , \widehat { A } , N , \lambda _ { \star } ) , \qquad \lambda _ { \star } \in ( 0 , \infty ) .
$$

Taking limits in (68) gives

$$
\widehat { A } = \sigma ( c N ) , \qquad A = \sigma ( - c N ) , \qquad A + \widehat { A } = 1 .\tag{85}
$$

Since $\left| \alpha _ { n } > \widehat { \alpha } _ { n } \right.$ , we have $$A \geq { \widehat { A } } . { \mathrm { ~ I f ~ } } N > 0$$ , then (85) gives ${ \hat { A } } > A .$ , a contradiction. If $N = 0$ , then $A = { \widehat { A } } = 0 . 5$ , whereas (84) gives

$$
0 = { \frac { 1 - 2 \rho } { 2 } } ,
$$

again a contradiction because $\rho > 0 . 5$ . Therefore,

$$
N < 0 , \qquad \widehat { A } < 0 . 5 < A .\tag{86}
$$

The original subsequence was arbitrary, so every subsequential limit satisfies (86). Consequently, for all sufficiently large $n ,   \widehat { A } _ { n } < 0 . 5 < A _ { n }$ . By (69), the first PD student therefore has asymptotic 0% population accuracy.

For the second student, define

$$
B _ { n } : = \bar { \lambda } _ { n } \beta _ { n } , \qquad \widehat { B } _ { n } : = \bar { \lambda } _ { n } \widehat { \beta } _ { n } , \qquad M _ { n } : = n \big ( ( 1 - \rho ) \beta _ { n } - \rho \widehat { \beta } _ { n } \big ) .
$$

Equation (73) implies

$$
0 < \widehat { A } _ { n } + \widehat { B } _ { n } < 1 , \qquad 0 < A _ { n } + B _ { n } < 1 ,
$$

so $( B _ { n } , \widehat { B } _ { n } )$ is bounded and $\beta _ { n } , \widehat { \beta } _ { n } \rightarrow 0$ . We also have the exact identity

$$
2 \lambda _ { n } M _ { n } = ( 1 - \rho ) B _ { n } - \rho \widehat { B } _ { n } ,\tag{87}
$$

which shows that $M _ { n }$ is bounded.

Passing to a further subsequence if necessary, suppose that

$$
( B _ { n } , \widehat { B } _ { n } , M _ { n } ) \to ( B , \widehat { B } , M ) .
$$

Taking limits in (73) gives

$$
\widehat { A } + \widehat { B } = \sigma ( c M ) , \qquad A + B = \sigma ( - c M ) .\tag{88}
$$

Combining these equations with $A + { \widehat { A } } = 1$ yields

$$
B + { \widehat { B } } = 0 .
$$

(89)

Taking limits in (87) and using (89) gives

$$
2 \lambda _ { \star } M = B .\tag{90}
$$

We claim that $B < 0 < { \widehat { B } } .$ . If $B > 0$ , then (90) gives $M > 0$ . On the other hand, $A + B > A > 0 . 5 .$ so (88) gives $M < 0$ , a contradiction. If $B = 0$ , then $\hat { B } = M = 0$ , and (88) gives $A = { \widehat { A } } = 0 . 5$ contradicting (86). Therefore, $B < 0 < \widehat { B }$ , and (90) gives $M < 0$ . It follows from (88) that

$$
\widehat{A} + \widehat{B} < 0.5 < A + B.\tag{91}
$$

Because the original subsequence was arbitrary, for all sufficiently large $n ,   \widehat { A } _ { n } + \widehat { B } _ { n } < 0 . 5 < A _ { n } + B _ { n }$ Equation (74) therefore shows that the second PD student also has asymptotic 0% population accuracy.

At any subsequential limit, the affine scores are

$$
s _ { \mathsf { p m s d } , \xi } ^ { ( 2 ) } ( x _ { i } ) =  \begin{cases} { \widehat { A } + \xi \widehat { B } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 1 , \mathrm { b a d } } , } \\ { 1 - A - \xi B } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 1 , \mathrm { g o o d } } , } \\ { 1 - \widehat { A } - \xi \widehat { B } } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 0 , \mathrm { b a d } } , } \\ { A + \xi B } & { \mathrm { f o r ~ } i \in \mathcal { S } _ { 0 , \mathrm { g o o d } } . } \end{cases}
$$

Thus, it suffices to choose

$$
\xi > \operatorname* { m a x } \biggl \{ \frac { 0 . 5 - \widehat { A } } { \widehat { B } } , \frac { A - 0 . 5 } { - B } \biggr \} .\tag{92}
$$

Both ratios in (92) exceed 1 because

$$
\widehat{A} + \widehat{B} < 0.5 < A + B.
$$

Finally, let K denote the compact set of all subsequential limits of $( A _ { n } , \widehat { A } _ { n } , B _ { n } , \widehat { B } _ { n } )$ . On $\kappa ,$ we have $$\widehat { B } > 0$ and $- B > 0$$ , so the two ratios in (92) are continuous and have a finite maximum. Choosing ξ larger than this maximum gives $\xi > 1$ and makes all four groups classify correctly for all sufficiently large n. Hence, the PMSD student has asymptotic 100% population accuracy. □

## G Proof in Section $7$

## G.1 Proof of Proposition 7.1

Proof of Proposition 7.1. Let

$$
W : = \Sigma _ { s } ^ { - 1 } = U ^ { \top } \operatorname { d i a g } ( w _ { 1 } , \ldots , w _ { p } ) U .
$$

For $a \in \{ t , s \}$ , the fixed-point equation can be rewritten as

$$
\lambda _ { a } = \kappa _ { a } \big ( 1 - \gamma _ { a } \operatorname { \overline { { t r } } } ( \Sigma _ { a } ( \Sigma _ { a } + \kappa _ { a } I _ { p } ) ^ { - 1 } \big ) \big ) .
$$

Because

$$
0 \leq \overline { { \operatorname { t r } } } \big ( \Sigma _ { a } ( \Sigma _ { a } + \kappa _ { a } I _ { p } ) ^ { - 1 } \big ) \leq 1
$$

and $\gamma _ { a } < 1$ , the factor in parentheses is bounded below by $1 - \gamma _ { a } > 0$ . Hence,

$$
0 < \kappa _ { a } \leq \frac { \lambda _ { a } } { 1 - \gamma _ { a } } ,
$$

so

$$
\kappa _ { t } , \kappa _ { s } \to 0 \qquad \mathrm { a s ~ } \lambda _ { t } , \lambda _ { s } \to 0 .
$$

It follows that

$$
G _ { t } \to \Sigma _ { t } ^ { - 1 } , \qquad G _ { s } \to \Sigma _ { s } ^ { - 1 } = W , \qquad b _ { t } \to \frac { 1 } { 1 - \gamma _ { t } } .
$$

Moreover,

$$
b _ { s } = \frac { \gamma _ { s } \: \overline { { \operatorname { t r } } } ( \Sigma _ { s } \Sigma _ { t } G _ { s } ^ { 2 } ) } { 1 - \gamma _ { s } \: \overline { { \operatorname { t r } } } ( \Sigma _ { s } ^ { 2 } G _ { s } ^ { 2 } ) } \to \frac { \gamma _ { s } } { 1 - \gamma _ { s } } \: \overline { { \operatorname { t r } } } ( \Sigma _ { t } W ) .\tag{93}
$$

Recall that the risk reduction has the form $( \mathcal { R }   -   \mathcal { C } ) ^ { 2 } / \mathcal { D }$ . Substituting these limits into the expressions for $\mathcal { R } - \mathcal { C }$ and D in Theorem 3.2, we obtain

$$
\operatorname* { l i m } _ { \lambda _ { t } , \lambda _ { s } \to 0 } \frac { \mathcal { R } - \mathcal { C } } { \kappa _ { s } } = \frac { \sigma ^ { 2 } \gamma _ { t } } { 1 - \gamma _ { t } } \operatorname { \overline { { t r } } } ( W ) ,\tag{94}
$$

and

$$
\begin{aligned} { \operatorname* { l i m } _ { \lambda _ { t } , \lambda _ { s } \to 0 } \frac { \mathcal { D } } { \kappa _ { s } ^ { 2 } } } & { { } = \beta ^ { \top } W \Sigma _ { t } W \beta + \frac { \gamma _ { s } } { 1 - \gamma _ { s } } \operatorname { \overline { { t r } } } ( \Sigma _ { t } W ) \beta ^ { \top } W \beta } \\ { } & { { } \quad + \frac { \sigma ^ { 2 } \gamma _ { t } } { 1 - \gamma _ { t } } \Big \{ \operatorname { \overline { { t r } } } ( W ^ { 2 } ) + \frac { \gamma _ { s } } { 1 - \gamma _ { s } } \operatorname { \overline { { t r } } } ( \Sigma _ { t } W ) \operatorname { \overline { { t r } } } ( \Sigma _ { t } ^ { - 1 } W ) \Big \} . } \\ \end{aligned}\tag{95}
$$

After canceling the common factor $\kappa _ { s } ^ { 2 } ,$ the limiting risk reduction is the square of the right-hand side of (94) divided by the right-hand side of (95).

We next express the right-hand side of (95) in terms of w. In the common eigenbasis of $\Sigma _ { t }$ and $\Sigma _ { s }$ , we have

$$
\beta ^ { \top } W \Sigma _ { t } W \beta = \sum _ { i = 1 } ^ { p } \sigma _ { i } v _ { i } w _ { i } ^ { 2 } , \qquad \beta ^ { \top } W \beta = \sum _ { i = 1 } ^ { p } v _ { i } w _ { i } ,
$$

and

$$
\overline { { \operatorname { t r } } } ( \Sigma _ { t } W ) = \frac { 1 } { p } \sum _ { i = 1 } ^ { p } \sigma _ { i } w _ { i } , \qquad \overline { { \operatorname { t r } } } ( W ^ { 2 } ) = \frac { 1 } { p } \sum _ { i = 1 } ^ { p } w _ { i } ^ { 2 } , \qquad \overline { { \operatorname { t r } } } ( \Sigma _ { t } ^ { - 1 } W ) = \frac { 1 } { p } \sum _ { i = 1 } ^ { p } \frac { w _ { i } } { \sigma _ { i } } .
$$

Substituting these identities into (95) gives

$$
\sum _ { i = 1 } ^ { p } \biggl ( \sigma _ { i } v _ { i } + \frac { \sigma ^ { 2 } \gamma _ { t } } { p ( 1 - \gamma _ { t } ) } \biggr ) w _ { i } ^ { 2 } + \frac { \gamma _ { s } } { p ( 1 - \gamma _ { s } ) } \biggl ( \sum _ { i = 1 } ^ { p } \sigma _ { i } w _ { i } \biggr ) \biggl ( \sum _ { i = 1 } ^ { p } v _ { i } w _ { i } \biggr ) + \frac { \sigma ^ { 2 } \gamma _ { t } } { p ( 1 - \gamma _ { t } ) } \cdot \frac { \gamma _ { s } } { p ( 1 - \gamma _ { s } ) } \biggl ( \sum _ { i = 1 } ^ { p } \sigma _ { i } w _ { i } \biggr ) \biggl ( \sum _ { i = 1 } ^ { p } \frac { w _ { i } } { \sigma _ { i } } \biggr ) .
$$

By the definitions of $S ,   t ,$ and θ, this expression equals

$$
w ^ { \top } \big ( S + t \theta ^ { \top } + \theta t ^ { \top } \big ) w .
$$

The squared numerator determined by (94) and the denominator in (95) are both homogeneous of degree two in w. We may therefore impose the normalization $1 _ { p } ^ { \top } w = p ,$ , under which ${ \overline { { \operatorname { t r } } } } ( W ) = 1$ and the squared numerator equals the positive constant $\tau _ { t } ^ { 2 }$ . Hence, maximizing the limiting risk reduction is equivalent to

$$
\begin{aligned}\underset{w \in \mathbb{R}_{+}^{p}}{ minimize } \quad & w^{\top} \big( S + t \theta^{\top} + \theta t^{\top} \big) w, \\ subject to  \quad & 1_{p}^{\top} w = p.\end{aligned}
$$

□

## H Additional theoretical results

## H.1 Non-monotonicity in the fresh unlabeled sample size

In this subsection, we consider the isotropic and same-λ setting, i.e., $\lambda _ { t } = \lambda _ { s } = \lambda$ . We demonstrate that the optimal fresh-X PMSD risk is not globally monotone in $\gamma _ { s }$ . Instead, it has a simple one-dimensional structure and is unimodal in $\gamma _ { s }$

Assume $\Sigma _ { t } = \Sigma _ { s } = I _ { p }$ and $\beta \sim \mathcal { N } ( 0 , ( r ^ { 2 } / p ) I _ { p } )$ , where $r ^ { 2 } > 0$ , and let

$$
\lambda ^ { \star } : = \gamma _ { t } \frac { \sigma ^ { 2 } } { r ^ { 2 } } .
$$

For the labeled sample, let $\kappa _ { t } = \kappa _ { t } ( \lambda )$ be the unique positive solution to

$$
\kappa _ { t } = \lambda + \frac { \gamma _ { t } \kappa _ { t } } { 1 + \kappa _ { t } } ,
$$

and set

$$
b _ { t } : = \Big ( 1 - \frac { \gamma _ { t } } { ( 1 + \kappa _ { t } ) ^ { 2 } } \Big ) ^ { - 1 } .
$$

For the fresh unlabeled sample, let $\kappa _ { s } = \kappa _ { s } ( \lambda )$ be the unique positive solution to

$$
\kappa _ { s } = \lambda + \frac { \gamma _ { s } \kappa _ { s } } { 1 + \kappa _ { s } } ,
$$

and define

$$
c _ { s } : = \Big ( 1 - \frac { \gamma _ { s } } { ( 1 + \kappa _ { s } ) ^ { 2 } } \Big ) ^ { - 1 } .
$$

Let $\overline { { \mathcal { R } } } ( \lambda ) : = \mathcal { R } ( \lambda ) - \sigma ^ { 2 }$ denote the excess teacher risk. Define the excess PD-student risk $\overline { { \mathcal { R } } } _ { \mathsf { p d } }$ and the excess correlation $\bar { \mathcal { C } }$ similarly.

In the isotropic model, the limiting teacher risk in (36) simplifies to

$$
\overline { { \mathcal { R } } } ( \lambda ) = \frac { b _ { t } } { ( 1 + \kappa _ { t } ) ^ { 2 } } \big ( r ^ { 2 } \kappa _ { t } ^ { 2 } + \sigma ^ { 2 } \gamma _ { t } \big ) .\tag{96}
$$

Define also

$$
\Theta _ { t } ( \lambda ) : = \overline { { \mathcal { R } } } ( \lambda ) - r ^ { 2 } \frac { \kappa _ { t } } { 1 + \kappa _ { t } } , \qquad T _ { t } ( \lambda ) : = \overline { { \mathcal { R } } } ( \lambda ) + r ^ { 2 } \frac { 1 - \kappa _ { t } } { 1 + \kappa _ { t } } .\tag{97}
$$

We are now ready to state the key result in this subsection.

Proposition H.1 (Dependence of optimal PMSD risk on $\gamma _ { s } )$ . In the isotropic setting, for each fixed $\lambda > 0$

$$
\overline { { \mathcal { R } } } _ { \mathsf { p m s d } } ^ { \star } ( \lambda ; \gamma _ { s } ) : = \mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda ; \gamma _ { s } ) - \sigma ^ { 2 } = \overline { { \mathcal { R } } } ( \lambda ) - \frac { \Theta _ { t } ( \lambda ) ^ { 2 } } { T _ { t } ( \lambda ) } \frac { 1 } { c _ { s } ( \lambda ) } .\tag{98}
$$

Equivalently,

$$
\overline { { \mathcal { R } } } _ { \mathsf { p m s d } } ^ { \star } ( \lambda ; \gamma _ { s } ) = \overline { { \mathcal { R } } } ( \lambda ) - K _ { t } ( \lambda ) \frac { 1 } { c _ { s } ( \lambda ) } , \qquad K _ { t } ( \lambda ) : = \frac { \Theta _ { t } ( \lambda ) ^ { 2 } } { T _ { t } ( \lambda ) } \geq 0 .\tag{99}
$$

Moreover:

(a) if $\lambda = \lambda ^ { \star }$ , then $K _ { t } ( \lambda ) = 0$ and

$$
\mathcal { R } _ { \mathsf { p m s d } } ^ { \star } ( \lambda ; \gamma _ { s } ) \equiv \mathcal { R } ( \lambda ) \qquad \mathrm { f o r ~ a l l ~ } \gamma _ { s } > 0 ;
$$

(b) if $\lambda \neq \lambda ^ { \star }$ , then

$$
\frac { \partial } { \partial \gamma _ { s } } \overline { { \mathcal { R } } } _ { \mathsf { p m s d } } ^ { * } ( \lambda ; \gamma _ { s } ) = - K _ { t } ( \lambda ) \: \frac { 4 ( \gamma _ { s } - \lambda - 1 ) } { \big ( \gamma _ { s } + \lambda + 1 + \sqrt { ( \gamma _ { s } + \lambda - 1 ) ^ { 2 } + 4 \lambda } \big ) ^ { 2 } \sqrt { ( \gamma _ { s } + \lambda - 1 ) ^ { 2 } + 4 \lambda } } .\tag{100}
$$

Hence $\gamma _ { s } \mapsto \overline { { \mathcal { R } } } _ { \mathsf { p m s d } } ^ { \star } ( \lambda ; \gamma _ { s } )$ is strictly increasing on $( 0 , 1 + \lambda )$ , strictly decreasing on $( 1 + \lambda , \infty )$ and has a unique maximum at

$$
\gamma _ { s } = 1 + \lambda .
$$

In particular, the optimal PMSD risk is not globally monotone in the amount of unlabeled data. Since smaller $\gamma _ { s } = p / n _ { s }$ corresponds to more unlabeled data, Proposition H.1 shows that adding more fresh unlabeled data is not uniformly beneficial. For fixed $\lambda \neq \lambda ^ { \star }$

• if $\gamma _ { s } < 1 + \lambda$ , then decreasing $\gamma _ { s }$ (adding more unlabeled data) decreases the optimal PMSD risk;

• if $\gamma _ { s } > 1 + \lambda$ , then decreasing $\gamma _ { s }$ initially increases the optimal PMSD risk, until the turning point $\gamma _ { s } = 1 + \lambda$ is reached.

Thus, the fresh-X PMSD risk is unimodal, not monotone, in the amount of unlabeled data.

Proof of Proposition H.1. Let

$$
\Delta _ { \lambda } : = \beta _ { \lambda } - \beta , \qquad \Delta _ { \mathsf { p d } , \lambda } : = \beta _ { \mathsf { p d } , \lambda } - \beta .
$$

All limits below are taken in the proportional asymptotic regime with $\gamma _ { t }$ and $\gamma _ { s }$ fixed. In the isotropic in-distribution setting,

$$
\overline { { \mathcal { R } } } ( \lambda ) = \operatorname* { l i m } \mathbb { E } \| \Delta _ { \lambda } \| _ { 2 } ^ { 2 } , \qquad \overline { { \mathcal { C } } } ( \lambda ) = \operatorname* { l i m } \mathbb { E } \langle \Delta _ { \lambda } , \Delta _ { \mathsf { p d } , \lambda } \rangle , \qquad \overline { { \mathcal { R } } } _ { \mathsf { p d } } ( \lambda ) = \operatorname* { l i m } \mathbb { E } \| \Delta _ { \mathsf { p d } , \lambda } \| _ { 2 } ^ { 2 } .
$$

Let $M _ { u } : = \widetilde { \Sigma } ( \widetilde { \Sigma } + \lambda I _ { p } ) ^ { - 1 }$ . Then

$$
\beta _ { \mathsf { p d } , \lambda } = M _ { u } \beta _ { \lambda } ^ { } , \qquad \Delta _ { \mathsf { p d } , \lambda } = M _ { u } \Delta _ { \lambda } + ( M _ { u } - I _ { p } ) \beta .
$$

Because $\widetilde { \Sigma }$ is independent of the labeled sample, $M _ { u }$ is independent of $( \Delta _ { \lambda } , \beta )$ . Under isotropy, $M _ { u }$ is orthogonally invariant, and therefore

$$
\Delta _ { \lambda } ^ { \top } M _ { u } \Delta _ { \lambda } \to s _ { u } \left\| { \Delta _ { \lambda } } \right\| _ { 2 } ^ { 2 } , \qquad \Delta _ { \lambda } ^ { \top } M _ { u } ^ { 2 } \Delta _ { \lambda } \to s _ { 2 , u } \left\| { \Delta _ { \lambda } } \right\| _ { 2 } ^ { 2 } ,
$$

$$
\Delta _ { \lambda } ^ { \top } M _ { u } \beta \to s _ { u } \left\langle { \Delta _ { \lambda } , \beta } \right\rangle , \qquad \beta ^ { \top } ( M _ { u } - I _ { p } ) ^ { 2 } \beta \to \left( { 1 - 2 s _ { u } + s _ { 2 , u } } \right) \| \beta \| _ { 2 } ^ { 2 } ,
$$

where

$$
s _ { u } = \operatorname* { l i m } \frac { 1 } { p } \operatorname { t r } ( M _ { u } ) = \frac { 1 } { 1 + \kappa _ { s } } , \quad s _ { 2 , u } = \operatorname* { l i m } \frac { 1 } { p } \operatorname { t r } ( M _ { u } ^ { 2 } ) ,
$$

and

$$
1 - 2 s _ { u } + s _ { 2 , u } = \operatorname* { l i m } \frac { 1 } { p } \operatorname { t r } \bigl ( ( I _ { p } - M _ { u } ) ^ { 2 } \bigr ) = \frac { \kappa _ { s } ^ { 2 } c _ { s } } { ( 1 + \kappa _ { s } ) ^ { 2 } } .
$$

Similarly, on the labeled side,

$$
s _ { t } = \frac { 1 } { 1 + \kappa _ { t } } , \qquad \langle \Delta _ { \lambda } , \beta \rangle \to - r ^ { 2 } ( 1 - s _ { t } ) = - r ^ { 2 } \frac { \kappa _ { t } } { 1 + \kappa _ { t } } .
$$

Consequently,

$$
T _ { t } ( \lambda ) = \operatorname* { l i m } \mathbb { E } \| \beta _ { \lambda } \| _ { 2 } ^ { 2 } > 0 .
$$

Expanding the fresh-X correlation term gives

$$
\overline { { \mathcal { C } } } ( \lambda ) = s _ { u } \: \overline { { \mathcal { R } } } ( \lambda ) + ( s _ { u } - 1 ) \operatorname* { l i m } \langle \Delta _ { \lambda } , \beta \rangle = s _ { u } \: \overline { { \mathcal { R } } } ( \lambda ) + r ^ { 2 } ( 1 - s _ { u } ) ( 1 - s _ { t } ) .
$$

Therefore,

$$
\begin{aligned} { \overline { { \mathcal { R } } } ( \lambda ) - \overline { { \mathcal { C } } } ( \lambda ) } & { { } = ( 1 - s _ { u } ) ( \overline { { \mathcal { R } } } ( \lambda ) - r ^ { 2 } ( 1 - s _ { t } ) ) } \\ { } & { { } = \left( 1 - s _ { u } \right) \Theta _ { t } ( \lambda ) . } \\ \end{aligned}\tag{101}
$$

Next, expanding the fresh-X PD risk gives

$$
\overline { { \mathcal { R } } } _ { \mathsf { p d } } ( \lambda ) = s _ { 2 , u } \overline { { \mathcal { R } } } ( \lambda ) + r ^ { 2 } \big ( 1 - s _ { 2 , u } + 2 s _ { t } ( s _ { 2 , u } - s _ { u } ) \big ) .
$$

Hence the discrepancy denominator is

$$
\begin{aligned} { \overline { { \mathcal { D } } } ( \lambda ) } & { { } : = \overline { { \mathcal { R } } } ( \lambda ) + \overline { { \mathcal { R } } } _ { \mathsf { p d } } ( \lambda ) - 2 \overline { { \mathcal { C } } } ( \lambda ) } \\ { } & { { } = ( 1 - 2 s _ { u } + s _ { 2 , u } ) ( \overline { { \mathcal { R } } } ( \lambda ) + r ^ { 2 } ( 2 s _ { t } - 1 ) ) } \\ { } & { { } = \left( 1 - 2 s _ { u } + s _ { 2 , u } \right) T _ { t } ( \lambda ) . } \\ \end{aligned}
$$

Using

$$
1 - s _ { u } = \frac { \kappa _ { s } } { 1 + \kappa _ { s } } , \qquad 1 - 2 s _ { u } + s _ { 2 , u } = \frac { \kappa _ { s } ^ { 2 } c _ { s } } { ( 1 + \kappa _ { s } ) ^ { 2 } } ,
$$

we obtain

$$
\frac { ( \overline { { \mathcal { R } } } ( \lambda ) - \overline { { \mathcal { C } } } ( \lambda ) ) ^ { 2 } } { \overline { { \mathcal { D } } } ( \lambda ) } = \frac { \Theta _ { t } ( \lambda ) ^ { 2 } } { T _ { t } ( \lambda ) } \cdot \frac { 1 } { c _ { s } ( \lambda ) } .
$$

Substituting this into the oracle decomposition

$$
\overline { { \mathcal { R } } } _ { \mathsf { p m s d } } ^ { \star } ( \lambda ) = \overline { { \mathcal { R } } } ( \lambda ) - \frac { ( \overline { { \mathcal { R } } } ( \lambda ) - \overline { { \mathcal { C } } } ( \lambda ) ) ^ { 2 } } { \overline { { \mathcal { D } } } ( \lambda ) }
$$

proves (98).

To identify the flat case, note that

$$
\Theta _ { t } ( \lambda ) = \overline { { \mathcal { R } } } ( \lambda ) - r ^ { 2 } ( 1 - s _ { t } ) = r ^ { 2 } \lambda ^ { 2 } m _ { 2 , t } ( \lambda ) + \sigma ^ { 2 } \gamma _ { t } \big ( m _ { 1 , t } ( \lambda ) - \lambda m _ { 2 , t } ( \lambda ) \big ) - r ^ { 2 } \lambda m _ { 1 , t } ( \lambda ) ,
$$

where

$$
m _ { k , t } ( \lambda ) : = \int \frac { 1 } { ( u + \lambda ) ^ { k } } \mathop { } \mathopen { } d F _ { \operatorname { M P } , \gamma _ { t } } ( u ) , \qquad k \in \{ 1 , 2 \} ,
$$

are the labeled resolvent moments. Rearranging,

$$
\Theta _ { t } ( \lambda ) = ( \sigma ^ { 2 } \gamma _ { t } - r ^ { 2 } \lambda ) \big ( m _ { 1 , t } ( \lambda ) - \lambda m _ { 2 , t } ( \lambda ) \big ) .
$$

Since

$$
m _ { 1 , t } ( \lambda ) - \lambda m _ { 2 , t } ( \lambda ) = \int \frac { u } { ( u + \lambda ) ^ { 2 } } \mathop { } \mathopen { } d F _ { \operatorname { M P } , \gamma _ { t } } ( u ) > 0 ,
$$

we have $\Theta _ { t } ( \lambda ) = 0$ if and only if

$$
\lambda = \lambda ^ { \star } : = \gamma _ { t } \frac { \sigma ^ { 2 } } { r ^ { 2 } } .
$$

This proves part (a).

For part (b), when $\lambda \neq \lambda ^ { \star }$ we have $K _ { t } ( \lambda ) > 0$ , so it remains to differentiate $1 / c _ { s }$ . Using the explicit isotropic root

$$
\kappa _ { s } = \frac { \lambda + \gamma _ { s } - 1 + \sqrt { ( \lambda + \gamma _ { s } - 1 ) ^ { 2 } + 4 \lambda } } { 2 } ,
$$

we obtain

$$
\frac { 1 } { c _ { s } } = 1 - \frac { \gamma _ { s } } { ( 1 + \kappa _ { s } ) ^ { 2 } } = 1 - \frac { 4 \gamma _ { s } } { \big ( \gamma _ { s } + \lambda + 1 + \sqrt { ( \gamma _ { s } + \lambda - 1 ) ^ { 2 } + 4 \lambda } \big ) ^ { 2 } } .
$$

Direct differentiation yields

$$
\frac { \partial } { \partial \gamma _ { s } } \Big ( \frac { 1 } { c _ { s } } \Big ) = \frac { 4 ( \gamma _ { s } - \lambda - 1 ) } { \big ( \gamma _ { s } + \lambda + 1 + \sqrt { ( \gamma _ { s } + \lambda - 1 ) ^ { 2 } + 4 \lambda } \big ) ^ { 2 } \sqrt { ( \gamma _ { s } + \lambda - 1 ) ^ { 2 } + 4 \lambda } } .
$$

Substituting into

$$
\frac { \partial } { \partial \gamma _ { s } } \overline { { \mathcal { R } } } _ { \mathsf { p m s d } } ^ { \star } ( \lambda ; \gamma _ { s } ) = - K _ { t } ( \lambda ) \frac { \partial } { \partial \gamma _ { s } } \Big ( \frac { 1 } { c _ { s } } \Big )
$$

proves (100) and the sign characterization.

## H.2 Non-identifiability of tuning without labeled data

Recall that, for squared prediction risk with test covariance $\Sigma \succ 0$ , the oracle weight is

$$
\xi ^ { \star } = \frac { R - C } { D } = \frac { \langle \beta _ { \lambda _ { t } } - \beta , \beta _ { \lambda _ { t } } - \beta _ { \mathsf { p d } , \lambda _ { s } } \rangle _ { \Sigma } } { \| \beta _ { \lambda _ { t } } - \beta _ { \mathsf { p d } , \lambda _ { s } } \| _ { \Sigma } ^ { 2 } } ,
$$

provided $D ( \lambda _ { t } , \lambda _ { s } ) > 0$ . Thus, for known $\Sigma ,$ the denominator depends only on the observable pair $( \beta _ { \lambda _ { t } } , \beta _ { \mathsf { p d } , \lambda _ { s } } )$ , whereas the numerator still depends on the unknown target parameter $\beta .$

Proposition H.2 (Non-identifiability of $\xi ^ { \star }$ without labels). Fix $\lambda _ { t } , \lambda _ { s } > 0 ,$ a teacher ridge predictor $\beta _ { \lambda _ { t } } \in \mathbb { R } ^ { p }$ , and a fresh unlabeled design $\widetilde { X } \in \mathbb { R } ^ { n _ { s } \times p }$ . Let

$$
\begin{array} { r } { \beta _ { \mathsf { p d } , \lambda _ { s } } : = ( \widetilde { X } ^ { \top } \widetilde { X } / n _ { s } + \lambda _ { s } I _ { p } ) ^ { - 1 } ( \widetilde { X } ^ { \top } \widetilde { X } / n _ { s } ) \beta _ { \lambda _ { t } } , \qquad \delta : = \beta _ { \lambda _ { t } } - \beta _ { \mathsf { p d } , \lambda _ { s } } . } \end{array}
$$

Assume $\| \delta \| _ { \Sigma } ^ { 2 } > 0$ . For any $\eta \in \mathbb { R }$ , define a test model by

$$
x _ { 0 } \sim P _ { x } { ~ \mathrm { w i t h } ~ } \mathbb { E } [ x _ { 0 } x _ { 0 } ^ { \top } ] = \Sigma , \qquad y _ { 0 } = x _ { 0 } ^ { \top } \beta _ { \eta } + \varepsilon _ { 0 } , \qquad \beta _ { \eta } : = \beta _ { \lambda _ { t } } - \eta   \delta ,
$$

where $\varepsilon _ { 0 }$ is independent of $x _ { 0 }$ with mean 0 and variance $\sigma ^ { 2 }$ . Then, even if Σ is known, the observable pair $( \beta _ { \lambda _ { t } } , \widetilde { X } )$ is the same for every η, whereas

$$
\xi _ { \eta } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = \eta , \qquad R _ { \mathsf { p m s d } , \eta } ^ { \star } = \sigma ^ { 2 } .
$$

In particular, $\xi ^ { \star } ( \lambda _ { t } , \lambda _ { s } )$ is not identifiable from $( \beta _ { \lambda _ { t } } , \widetilde { X } )$

As an immediate corollary, there is no uniformly consistent estimator of $\xi ^ { \star }$ based only on the teacher and unlabeled sample. Indeed, any measurable rule $\widehat { \xi } = \widehat { \xi } ( \beta _ { \lambda _ { t } } , \widetilde { X } )$ takes the same value for the setting in Proposition H.2, whereas the target $\xi _ { \eta } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = \eta$ can be changed arbitrarily.

Proof of Proposition H.2. Since $\beta _ { \lambda _ { t } }$ and $\widetilde { X }$ are fixed, the induced pure-distilled coefficient $\beta _ { \mathsf { p d } , \lambda _ { i } }$ <sup>s</sup> is also fixed, so the observables do not depend on $\eta .$ Now note that

$$
\beta _ { \lambda _ { t } } - \beta _ { \eta } = \eta   \delta , \qquad \beta _ { \mathsf { p d } , \lambda _ { s } } - \beta _ { \eta } = ( \eta - 1 ) \delta .
$$

Therefore,

$$
R _ { , \eta } ( \lambda _ { t } ) - \sigma ^ { 2 } = \eta ^ { 2 } \| \delta \| _ { \Sigma } ^ { 2 } , \qquad C _ { \eta } ( \lambda _ { t } , \lambda _ { s } ) - \sigma ^ { 2 } = \eta ( \eta - 1 ) \| \delta \| _ { \Sigma } ^ { 2 } ,
$$

and hence

$$
R _ { , \eta } ( \lambda _ { t } ) - C _ { \eta } ( \lambda _ { t } , \lambda _ { s } ) = \eta \| \delta \| _ { \Sigma } ^ { 2 } , \qquad D _ { \eta } ( \lambda _ { t } , \lambda _ { s } ) = \| \delta \| _ { \Sigma } ^ { 2 } .
$$

This gives $\xi _ { \eta } ^ { \star } ( \lambda _ { t } , \lambda _ { s } ) = \eta$ . Finally, the optimally mixed coefficient satisfies

$$
( 1 - \xi _ { \eta } ^ { \star } ) \beta _ { \lambda _ { t } } + \xi _ { \eta } ^ { \star } \beta _ { \mathsf { p d } , \lambda _ { s } } = ( 1 - \eta ) \beta _ { \lambda _ { t } } + \eta \beta _ { \mathsf { p d } , \lambda _ { s } } = \beta _ { \eta } ,
$$

so at $\xi = \eta$ the predictor matches the truth exactly and the risk is the irreducible noise level $\sigma ^ { 2 }$ . □

## I Additional experiments

Code for reproducing the results is available at [https://github.com/hhd357/prediction\_only\_mixing\_distillation](https://github.com/hhd357/prediction_only_mixing_distillation).

## I.1 Real-world regression tasks with different student regularization levels

We report additional ridge regression results on Communities and Crime and Blog Feedback. For each dataset, we compare fresh covariates drawn from the teacher’s training distribution with fresh covariates drawn from an isotropic Gaussian distribution, fixing or tuning $\lambda _ { s }$ as in the captions.

## I.1.1 Communities and Crime

![](images/page_59_chart_5.jpg)

(a) Fresh unlabeled covariates are drawn from the same distribution as the teacher’s training covariates.

![](images/page_59_chart_7.jpg)

(b) Fresh unlabeled covariates are drawn i.i.d. from $\mathcal { N } ( 0 , I _ { p } )$

Figure 8: Communities and Crime with $n _ { t } = 4 0 0$ $n _ { s } = 8 0 0$ , and $p = 9 9$ . The student regularization is fixed at $\lambda _ { s } = 0 . 1$ for all values of $\lambda _ { t }$ .

![](images/page_59_chart_10.jpg)

(a) Fresh unlabeled covariates are drawn from the same distribution as the teacher’s training covariates.

![](images/page_59_chart_12.jpg)

(b) Fresh unlabeled covariates are drawn i.i.d. from $\mathcal { N } ( 0 , I _ { p } )$

Figure 9: Communities and Crime with $n _ { t } = 4 0 0 ,   n _ { s } = 8 0 0$ , and $p = 9 9$ . The student regularization is fixed at $\lambda _ { s } = 1$ for all values of $\lambda _ { t }$

![](images/page_60_chart_0.jpg)

![](images/page_60_chart_1.jpg)

(a) Fresh unlabeled covariates are drawn from the same distribution as the teacher’s training covariates.

(b) Fresh unlabeled covariates are drawn i.i.d. from $\dot { \mathcal { N } } ( 0 , I _ { p } )$

Figure 10: Communities and Crime with $n _ { t } = 4 0 0 ,   n _ { s } = 8 0 0$ , and $p = 9 9$ . At each value of $\lambda _ { t } ,$ the student regularization $\lambda _ { s }$ is tuned separately over a grid for the PD and PMSD students.

## I.1.2 Blog Feedback

![](images/page_60_chart_6.jpg)

(a) Fresh unlabeled covariates are drawn from the same distribution as the teacher’s training covariates.

![](images/page_60_chart_8.jpg)

(b) Fresh unlabeled covariates are drawn i.i.d. from $\mathcal { N } ( 0 , I _ { p } )$

Figure 11: Blog Feedback with $n _ { t } = 2 6 1 9 ,   n _ { s } = 5 2 4 0$ , and $p = 2 8 0$ . The student regularization is fixed at $\lambda _ { s } = 0 . 1$ for all values of $\lambda _ { t }$

![](images/page_61_chart_0.jpg)

(a) Fresh unlabeled covariates are drawn from the same distribution as the teacher’s training covariates.

![](images/page_61_chart_2.jpg)

(b) Fresh unlabeled covariates are drawn i.i.d. from $\mathcal { N } ( 0 , I _ { p } )$

Figure 12: Blog Feedback with $n _ { t } = 2 6 1 9 ,   n _ { s } = 5 2 4 0$ , and $p = 2 8 0$ . The student regularization is fixed at $\lambda _ { s } = 1$ for all values of $\lambda _ { t } .$

![](images/page_61_chart_5.jpg)

(a) Fresh unlabeled covariates are drawn from the same distribution as the teacher’s training covariates.

![](images/page_61_chart_7.jpg)

(b) Fresh unlabeled covariates are drawn i.i.d. from $\mathcal { N } ( 0 , I _ { p } )$

Figure 13: Blog Feedback with $n _ { t } = 2 6 1 9 ,   n _ { s } = 5 2 4 0$ , and $p = 2 8 0 . \mathrm { A t }$ each value of $\lambda _ { t } .$ , the student regularization $\lambda _ { s }$ is tuned separately over a grid for the PD and PMSD students.

## I.2 Linear probing experiments on real datasets

The following tables report test classification accuracy and the estimated optimal mixing weight across regularization levels. In every experiment, the mixing weight is selected using a calibration set over the grid [−20, 20]; see Section J for the dataset and training details.

## I.2.1 Caltech-101

Table 2: Test classification accuracy on Caltech-101 with random corruption rate $\rho = 0 . 2 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 68.7 | 68.7 | 68.8 | 68.9 | 69.5 | 70.9 | 72.8 | 68.4 | 46.0 |
| PD student (%) | 68.9 | 69.7 | 71.4 | 72.4 | 73.6 | 71.9 | 63.5 | 42.7 | 27.0 |
| Optimal PMSD student (%) | 68.9 | 70.8 | 71.5 | 72.4 | 73.4 | 72.5 | 72.8 | 76.1 | 63.0 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 5.5 | 2.5 | 1.1 | 0.9 | 0.9 | 0.7 | -0.1 | -20.0 | -17.8 |

Table 3: Test classification accuracy on Caltech-101 with random corruption rate $\rho = 0 . 4 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 62.5 | 62.6 | 62.6 | 62.9 | 63.5 | 65.3 | 69.3 | 67.4 | 45.6 |
| PD student (%) | 62.7 | 63.3 | 65.2 | 67.7 | 69.4 | 68.4 | 61.6 | 41.3 | 26.2 |
| Optimal PMSD student (%) | 63.1 | 65.6 | 66.8 | 68.3 | 69.6 | 68.9 | 69.2 | 72.7 | 63.0 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 4.9 | 5.5 | 2.2 | 1.4 | 1.1 | 0.9 | -0.1 | -4.2 | -18.6 |

Table 4: Test classification accuracy on Caltech-101 with random corruption rate $\rho = 0 . 6 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 49.3 | 49.3 | 49.3 | 49.6 | 50.1 | 52.2 | 57.1 | 59.8 | 36.2 |
| PD student (%) | 49.6 | 50.0 | 51.6 | 54.1 | 57.4 | 58.3 | 52.5 | 33.4 | 23.5 |
| Optimal PMSD student (%) | 49.5 | 52.4 | 54.3 | 55.9 | 57.0 | 58.2 | 57.2 | 65.5 | 60.4 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 0.8 | 8.4 | 3.2 | 1.6 | 1.7 | 1.0 | 0.2 | -10.6 | -20.0 |

## I.2.2 Caltech-256

Table 5: Test classification accuracy on Caltech-256 with random corruption rate $\rho = 0 . 2 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 65.0 | 65.1 | 65.2 | 65.5 | 66.6 | 67.5 | 61.5 | 35.8 | 14.1 |
| PD student (%) | 65.7 | 66.5 | 68.0 | 68.6 | 67.8 | 58.4 | 28.4 | 11.4 | 6.0 |
| Optimal PMSD student (%) | 66.9 | 67.7 | 68.2 | 68.5 | 68.1 | 68.0 | 67.6 | 50.8 | 25.6 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 5.6 | 2.7 | 1.2 | 0.9 | 0.5 | -1.9 | -20.0 | -20.0 | -20.0 |

Table 6: Test classification accuracy on Caltech-256 with random corruption rate $\rho = 0 . 4 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 56.8 | 56.8 | 57.0 | 57.5 | 58.4 | 60.3 | 55.0 | 33.4 | 13.0 |
| PD student (%) | 57.4 | 58.2 | 59.7 | 60.9 | 60.3 | 49.3 | 25.5 | 10.4 | 5.4 |
| Optimal PMSD student (%) | 59.0 | 59.5 | 60.3 | 61.2 | 60.4 | 60.6 | 61.5 | 45.7 | 23.5 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 7.4 | 2.8 | 1.6 | 1.2 | 0.6 | -0.8 | -20.0 | -20.0 | -20.0 |

Table 7: Test classification accuracy on Caltech-256 with random corruption rate $\rho = 0 . 6 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 43.5 | 43.6 | 43.9 | 44.4 | 45.6 | 48.0 | 45.1 | 27.5 | 11.6 |
| PD student (%) | 44.1 | 44.9 | 46.7 | 48.3 | 48.0 | 39.4 | 19.6 | 9.5 | 3.8 |
| Optimal PMSD student (%) | 45.8 | 46.5 | 47.5 | 48.6 | 47.6 | 48.3 | 51.5 | 39.6 | 21.5 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 6.0 | 2.5 | 1.9 | 1.1 | 0.6 | -2.1 | -20.0 | -20.0 | -19.4 |

## I.2.3 CIFAR-100 (random corruption)

Table 8: Test classification accuracy on CIFAR-100 with random corruption rate $\rho = 0 . 2$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 53.8 | 53.9 | 54.0 | 54.4 | 55.2 | 57.1 | 58.2 | 50.6 | 35.9 |
| PD student (%) | 54.0 | 54.6 | 55.4 | 56.8 | 57.9 | 56.9 | 46.4 | 18.4 | 2.4 |
| Optimal PMSD student (%) | 55.0 | 55.3 | 55.9 | 56.9 | 57.9 | 57.6 | 59.7 | 54.8 | 44.2 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 6.6 | 2.4 | 1.5 | 1.2 | 0.9 | 0.7 | -20.0 | -20.0 | -20.0 |

Table 9: Test classification accuracy on CIFAR-100 with random corruption rate $\rho = 0 . 4$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 47.8 | 47.9 | 48.0 | 48.5 | 49.8 | 52.7 | 54.2 | 45.4 | 31.7 |
| PD student (%) | 48.3 | 49.3 | 50.6 | 52.3 | 54.0 | 52.6 | 39.9 | 16.0 | 2.3 |
| Optimal PMSD student (%) | 50.5 | 50.6 | 51.5 | 53.3 | 54.0 | 53.5 | 56.1 | 49.5 | 40.3 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 6.9 | 4.4 | 2.1 | 1.5 | 1.0 | 0.8 | -20.0 | -14.4 | -20.0 |

Table 10: Test classification accuracy on CIFAR-100 with random corruption rate $\rho = 0 . 6$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 38.0 | 38.0 | 38.1 | 38.6 | 40.1 | 43.9 | 46.3 | 37.3 | 24.3 |
| PD student (%) | 38.3 | 39.1 | 41.0 | 43.6 | 46.4 | 44.7 | 30.5 | 13.6 | 3.3 |
| Optimal PMSD student (%) | 40.9 | 41.6 | 43.0 | 45.4 | 46.9 | 44.9 | 48.2 | 43.1 | 34.0 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 10.2 | 4.8 | 2.5 | 1.7 | 1.3 | 0.5 | -1.7 | -20.0 | -20.0 |

## I.2.4 CIFAR-100 (hierarchical corruption)

Table 11: Test classification accuracy on CIFAR-100 with hierarchical corruption rate $\rho = 0 . 4 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 44.9 | 45.0 | 45.0 | 45.3 | 46.3 | 49.5 | 51.1 | 42.7 | 28.4 |
| PD student (%) | 45.2 | 46.1 | 47.6 | 50.0 | 51.6 | 50.9 | 39.4 | 17.5 | 4.4 |
| Optimal PMSD student (%) | 47.0 | 47.6 | 48.9 | 49.9 | 51.6 | 50.9 | 53.5 | 47.0 | 35.9 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 13.0 | 5.7 | 2.5 | 2.1 | 1.3 | 0.9 | -15.6 | -20.0 | -20.0 |

Table 12: Test classification accuracy on CIFAR-100 with hierarchical corruption rate $\rho = 0 . 6 .$

| Regularization level λ | 10<sup>-4</sup> | 10<sup>-3.5</sup> | 10<sup>-3</sup> | 10<sup>-2.5</sup> | 10<sup>-2</sup> | 10<sup>-1.5</sup> | 10<sup>-1</sup> | 10<sup>-0.5</sup> | 10<sup>0</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (%) | 31.3 | 31.3 | 31.5 | 31.8 | 32.5 | 35.8 | 39.0 | 32.5 | 22.4 |
| PD student (%) | 31.4 | 32.2 | 33.4 | 35.4 | 38.4 | 39.1 | 29.5 | 15.3 | 3.8 |
| Optimal PMSD student (%) | 33.6 | 34.0 | 35.3 | 37.0 | 38.7 | 39.2 | 40.3 | 36.9 | 27.8 |
| Estimated optimal mixing weight ξ<sup>b</sup>⋆ | 13.0 | 4.8 | 2.4 | 1.8 | 1.5 | 1.0 | -4.3 | -15.6 | -20.0 |

![](images/page_66_chart_0.jpg)

## I.3 Synthetic experiments for ridge regression

We next compare the empirical performance of PMSD with its theoretical predictions under several covariance and regularization settings.

## I.3.1 Empirical versus theoretical predictions

![](images/page_66_chart_4.jpg)

Figure 14: Empirical and theoretical results when $\Sigma _ { t }$ follows an AR1 covariance model, $\Sigma _ { s } = 1 0 I _ { p } ,$ and $\lambda _ { t }   =   \lambda _ { s }$ . The signal $\beta$ aligns with the top eigenvectors of $\Sigma _ { t }$ . Both panels use $p   =   2 0 0$ $n _ { t } = n _ { s } = 4 0 0$ , and $\sigma ^ { 2 } = 1 ;$ the right panel has $r ^ { 2 } = 1$

![](images/page_66_chart_6.jpg)

![](images/page_66_chart_7.jpg)

![](images/page_66_chart_8.jpg)

Figure 15: Empirical and theoretical results when $\Sigma _ { t } = \Sigma _ { s }$ follow the same AR1 covariance model and $\lambda _ { s } = 1$ . The signal $\beta$ aligns with the top eigenvectors of $\Sigma _ { t }$ . Both panels use $p = 2 0 0 ,   n _ { t } = n _ { s } = 4 0 0$ and $\sigma ^ { 2 } = 1$ ; the right panel has $r ^ { 2 } = 1$

![](images/page_67_chart_0.jpg)

![](images/page_67_chart_1.jpg)

Figure 16: Empirical and theoretical results when $\Sigma _ { t }$ follows an AR1 covariance model, $\Sigma _ { s } = 1 0 I _ { p } ,$ , and $\lambda _ { s } = 1$ . The signal $\beta$ aligns with the top eigenvectors of $\Sigma _ { t }$ . Both panels use $p = 2 0 0 ,   n _ { t } = n _ { s } = 4 0 0$ , and $\sigma ^ { 2 } = 1$ ; the right panel has $r ^ { 2 } = 1$

## I.3.2 Comparison with the same-X SD student

![](images/page_67_chart_4.jpg)

Figure 17: Comparison with the same-X SD student when $p   =   4 0 0 ,   n _ { t }   =   2 0 0 ,   n _ { s }   =   4 0 0 0$ , and $\Sigma _ { t } = \Sigma _ { s }$ follow an AR1 covariance model. At each value of $\left| \lambda _ { t } \right|$ on the x-axis, we evaluate the teacher regularizations $\lambda _ { t }$ and $- \lambda _ { t }$ , tune $\lambda _ { s }$ over a grid on [−100, 100] in each case, and report the lower risks. The signal is $\beta = a u _ { 1 } + \sqrt { r ^ { 2 } - a ^ { 2 } } v$ , where $a = 1 . 7 ,   r = 2 ,   u _ { 1 }$ is the leading eigenvector of $\Sigma _ { t } ,$ and v is orthogonal to $u _ { 1 }$

## I.4 Synthetic experiments for logistic regression

## I.4.1 Constant feature correlation

![](images/page_68_chart_2.jpg)

![](images/page_68_chart_3.jpg)

Figure 18: Synthetic logistic regression with constant feature correlation $c = 0.25,   \lambda = 0.01$ , and $n = 5 0 0$ samples per class; here, $\rho < 0 . 5$

![](images/page_68_chart_5.jpg)

![](images/page_68_chart_6.jpg)

Figure 19: Synthetic logistic regression with constant feature correlation $c = 0.25,   \lambda = 10$ , and $n = 1 5 0 0$ samples per class; here, $\rho > 0 . 5$

## I.4.2 Uniform feature correlation

![](images/page_69_chart_1.jpg)

![](images/page_69_chart_2.jpg)

Figure 20: Synthetic logistic regression with uniform feature correlation (defined in Section J.3), $\lambda = 0 . 0 1$ , and $n = 5 0 0$ samples per class; here, $\rho < 0 . 5$

![](images/page_69_chart_4.jpg)

![](images/page_69_chart_5.jpg)

Figure 21: Synthetic logistic regression with uniform feature correlation (defined in Section J.3), $\lambda = 1 0$ , and $n = 1 5 0 0$ samples per class; here, $\rho > 0 . 5$

## J Experiment details

## J.1 Ridge regression experiments

For the real-world ridge regression experiments in the left panel of Figure 2 and the middle and right panels of Figure 6, we use UCI Communities and Crime (Redmond, 2002), UCI Blog Feedback (Buza, 2014), and UCI Airfoil (Brooks et al., 1989). We divide each dataset into a teacher training set, a fresh unlabeled set, a calibration set, and a test set, with the sizes specified below or in the corresponding figure captions. After handling missing values as described below, we center and standardize all variables using the means and standard deviations computed on the teacher training set.

UCI Communities and Crime. The UCI Communities and Crime dataset (Redmond, 2002) combines socioeconomic data from multiple sources. It consists of 1,994 samples with 127 covariates. The response, “ViolentCrimesPerPop,” is the rate of violent crimes per 100,000 population. We remove 5 nonpredictive identifiers and 23 covariates from the LEMAS survey that contain 1,675 missing values across the 1,994 samples. The remaining 99 covariates have no missing values and are used in our experiments.

UCI Blog Feedback. The UCI Blog Feedback dataset (Buza, 2014) was constructed from crawled and processed HTML documents of blog posts. We use its training split, which contains 52,397 samples, and reserve 30% of these samples for testing. The sizes of the teacher training, fresh unlabeled, and calibration sets are given in the corresponding figure captions.

UCI Airfoil. The UCI Airfoil Self-Noise dataset (Brooks et al., 1989) contains aerodynamic and acoustic measurements from NASA tests of two- and three-dimensional airfoil blade sections. The continuous response is the sound pressure level, measured in decibels. The dataset contains $n = 1 5 0 3$ samples and $p = 5$ covariates: frequency, attack-angle, free-stream-velocity, chord-length, and suction-side-displacement-thickness. We reserve 30% of the samples for testing. The sizes of the teacher training, fresh unlabeled, and calibration sets are given in the corresponding figure captions.

CIFAR-10. The CIFAR-10 dataset (Krizhevsky, 2009) consists of 32 × 32 color images from 10 classes, with 50,000 training images and 10,000 test images. We use subsets of the training and test splits, with sizes specified in Figure 6.

For the CIFAR-10 ridge regression experiment in the left panel of Figure 6, we extract 512-dimensional features using a ResNet-18 (He et al., 2016) pretrained on ImageNet and available in PyTorch. We perform no additional data preprocessing and fit ridge regression to these frozen representations. The resulting predictor is a vector-valued function $f : \mathbb { R } ^ { 5 1 \overset { \cdot } { 2 } } \rightarrow \mathbb { R } ^ { 1 0 }$ . Using the one-hot label vector $y   \in   \mathbb { R } ^ { 1 0 }$ as the response, we define the aggregate squared risk by summing over the 10 output dimensions:

$$
R ( f ) = \mathbb { E } _ { ( x , y ) } \biggl [ \sum _ { k = 1 } ^ { 1 0 } ( y _ { k } - f _ { k } ( x ) ) ^ { 2 } \biggr ] ,\tag{102}
$$

where $f _ { k } : \mathbb { R } ^ { 5 1 2 } \rightarrow \mathbb { R }$ is the ridge predictor for the kth component of the one-hot response.

## J.2 Linear probing experiments

For the linear probing experiments on Caltech-101, Caltech-256, and CIFAR-100, we extract features using a ResNet-34 (He et al., 2016) pretrained on ImageNet and available in PyTorch. We then train a linear classifier with a softmax output on top of these frozen features. Results appear in the right panel of Figure 2, Table 1, and Section I.2.

Training details. The teacher is trained by minimizing cross-entropy against the corrupted onehot labels. The PD student is trained by minimizing cross-entropy against the teacher’s softmax predictions. Each linear classifier is trained for 200 epochs using stochastic gradient descent with momentum 0.9 and a learning-rate decay factor of 0.98. The initial learning rates are 0.001 for the teacher and 0.05 for the student. We perform no data preprocessing, and all experiments are run on an NVIDIA T4 GPU.

Caltech-101. Caltech-101 (Griffin et al., 2007) is an object recognition dataset with 101 object categories plus a background category. It contains approximately 9,000 images, with 40 to 800 images per category, and is therefore highly imbalanced. We draw disjoint subsets containing $n _ { t } = 1 5 0 0$ teacher training samples, $n _ { s } = 4 5 0 0$ fresh unlabeled samples, $n _ { \mathrm { c a l } } = 5 0 0$ calibration samples, and 2,000 test samples.

Caltech-256. Caltech-256 (Griffin et al., 2007) contains 30,607 images spanning 256 object categories. We draw disjoint subsets containing $n _ { t } = 5 0 0 0$ teacher training samples, $n _ { s } = 1 5 0 0 0$ fresh unlabeled samples, $n _ { \mathrm { c a l } } = 1 0 0 0$ calibration samples, and 6,000 test samples.

CIFAR-100. CIFAR-100 (Krizhevsky, 2009) contains 60,000 images from 100 classes. These classes are grouped into 20 superclasses, each containing five related fine-grained classes; for example, beaver, dolphin, otter, seal, and whale belong to the same superclass. We draw disjoint subsets containing $n _ { t } = 5 0 0 0$ teacher training samples, $n _ { s } = 1 5 0 0 0$ fresh unlabeled samples, $n _ { \mathrm { c a l } } = 1 0 0 0$ calibration samples, and 9,000 test samples.

Random corruption. Under random label corruption with rate $\rho ,$ we select a fraction $\rho$ of the teacher’s training samples uniformly at random and replace each label with one drawn uniformly from the remaining classes.

Hierarchical corruption. This scheme models errors between semantically similar classes. Because only CIFAR-100 provides the required superclass structure, we use hierarchical corruption only for this dataset. At corruption rate $\rho ,$ we select a fraction $\rho$ of the teacher’s training samples uniformly at random and replace each label with one drawn uniformly from the other classes in the same superclass.

## J.3 Synthetic experiments

## J.3.1 Ridge regression

For the synthetic ridge experiments in Figure 3 and the additional experiments in Section I.3, we use the following covariance and signal models.

• Isotropic covariance: $\Sigma = I _ { p }$

• One-spike covariance: $\Sigma = I _ { p } + 5 v v ^ { \top }$ , where $v = g / \| g \| _ { 2 }$ and $g \sim \mathcal { N } ( 0 , I _ { p } )$

• AR1 covariance: $\Sigma _ { i j } = \rho ^ { | i - j | }$ for all i, j, with correlation parameter $\rho = 0 . 2 5$

• Isotropic signal: $\beta \sim \mathcal { N } ( 0 , ( r ^ { 2 } / p ) I _ { p } )$

• Top-aligned signal: let $m \in ( 0 , 1 )$ be the alignment proportion, $a \in ( 0 , 1 )$ the alignment factor, and $k   =   \lfloor m p \rfloor$ , where $1   \leq   k   \leq   p - 1$ . If $V   =   [ v _ { 1 } , \ldots , v _ { p } ]$ contains the eigenvectors of Σ in decreasing order of their eigenvalues, define

$$
\Sigma _ { \beta } : = p V \operatorname { d i a g } \Bigl ( \underbrace { \frac { a } { k } , \ldots , \frac { a } { k } } _ { k } , \underbrace { \frac { 1 - a } { p - k } , \ldots , \frac { 1 - a } { p - k } } _ { p - k } \Bigr ) V ^ { \top } , \qquad \beta \sim \mathcal { N } \Bigl ( 0 , \frac { r ^ { 2 } } { p } \Sigma _ { \beta } \Bigr ) .
$$

Thus, a proportion a of the expected signal energy lies in the top k eigendirections. In Figure 3, we set $m = 0 . 1$ and $a = 0 . 9$

The empirical curves in Figure 3 are averaged over 30 independent simulations.

## J.3.2 Logistic regression

For the synthetic logistic regression experiments, we follow Das and Sanghavi (2023) and construct a block-diagonal kernel matrix

$$
K : = \operatorname { d i a g } ( K _ { 1 } , K _ { 0 } ) \in \mathbb { R } ^ { 2 n \times 2 n } ,
$$

where the two blocks correspond to the ground-truth classes and have zero cross-class correlation. Each block has unit diagonal. In the constant feature-correlation setting, every off-diagonal entry equals $c = 0 . 2 5$ . In the uniform feature-correlation setting, the off-diagonal entries are taken from $( 1 / n ) Z Z ^ { \top }$ , where the entries of $Z \in \mathbb { R } ^ { n \times n }$ are drawn independently from the uniform distribution on $[ 0 . 3 , 0 . 7 ]$ . The second block is constructed analogously. Both constructions yield a positive semidefinite kernel matrix.

We train kernel logistic regression in the dual parameterization. For pseudo-labels $q = ( q _ { 1 } , \ldots , q _ { 2 n } ) \in$ $[ 0 , 1 ] ^ { 2 n }$ and dual variables $\alpha \in \mathbb { R } ^ { 2 n }$ , let $f = K \alpha$ and apply the sigmoid componentwise to obtain ${ \widehat { p } } = \sigma ( f )$ . We minimize the regularized binary cross-entropy objective

$$
\mathcal { L } _ { q } ( \alpha ) \; = \; - \frac { 1 } { 2 n } \sum _ { i = 1 } ^ { 2 n } \Bigl [ q _ { i } \operatorname { l o g } \widehat { p } _ { i } + ( 1 - q _ { i } ) \operatorname { l o g } ( 1 - \widehat { p } _ { i } ) \Bigr ] + \frac { \lambda } { 2 } \: \alpha ^ { \top } K \alpha .\tag{103}
$$

For the first PD student, $q _ { i } = \widehat { y } _ { i }$ is the teacher’s hard pseudo-label; for the second PD student, $q _ { i } = y _ { \mathsf { p d } } ( x _ { i } )$ is the first student’s soft prediction. This is the dual form of the training objectives in Equations (22) and (24). We minimize it using L-BFGS-B (Byrd et al., 1995) with analytic gradients and initialize at $\alpha = 0$