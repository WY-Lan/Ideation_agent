# Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning

**Oriol Vendrell-Gallart Nima Negarandeh Ramin Bostanabad** Department of Mechanical and Aerospace Engineering University of California, Irvine Irvine, CA 92617 {ovendrel,nnegaran,raminb}@uci.edu

## Abstract

Neural operators provide fast surrogates for PDEs but their deterministic predictions limit their use in tasks requiring uncertainty quantification (UQ), especially under geometric variability. Existing approaches primarily model uncertainty in network parameters, largely overlooking the geometry-aware representations learned by the operator itself. We propose REEF-GP (Residual on Embedded Features Gaussian Process), a post-hoc UQ framework that fits a GP to the residuals of a frozen neural operator whose internal embeddings define the kernel feature space. Rather than learning a separate feature map, REEF-GP adapts the operator’s intrinsic coordinate-feature representations to construct geometry-aware uncertainties. To ensure stability and scalability on unstructured domains, REEF-GP incorporates spectral-normalized projections, heteroscedastic geometry-aware noise, and efficient subset-based training that avoids restrictive low-rank approximations. Across five PDE benchmarks with varying geometries, REEF-GP preserves predictive accuracy while achieving calibrated uncertainty estimates competitive with deep ensembles but at a fraction of their cost. Our approach remains robust under geometric distribution shift, with uncertainty concentrating in physically meaningful regions (e.g., shock fronts). Our results demonstrate that accurate and scalable post-hoc UQ for neural operators can be achieved directly in their learned feature space, offering a practical alternative to parameter-centric approaches.

## 1 Introduction

Neural operators are increasingly used to approximate the solution of partial differential equations (PDEs) in domains such as climatology [1, 2], fluid dynamics [3, 4], plasma physics [5, 6], and solid mechanics [7, 8, 9]. Driven by this growing adoption, recent years have seen substantial advances in their architectural design and training strategies to bridge the accuracy gap with traditional solvers while improving scalability and accommodating PDE solutions over varying geometries. In this regard, Transolver and its extensions [10, 11, 12] stand out as prominent examples that leverage transformer-based backbones to achieve high accuracy, scale effectively to large problems, and natively operate on point clouds or mesh-based datasets.

Despite recent successes, most neural operators are built deterministically and provide point estimates that overlook uncertainties. This limitation hinders their adoption in scientific applications where UQ is critical [13, 14] or in downstream tasks that rely on probabilistic predictions (e.g., adaptive data collection [15]). Existing methods for addressing this issue broadly fall into train-time and post-hoc categories. Train-time approaches include the gold-standard deep ensembles [16], where predictions of multiple independent models are combined together; Bayesian approximations via stochastic regularization techniques such as MC Dropout [17]; and inherently probabilistic models like DINOZAUR [18], which uses a diffusion multiplier to introduce stochasticity to Fourier neural operators (FNOs) [3].

In contrast to train-time UQ, post-hoc methods add probabilistic components to a pretrained model at inference time. This alternative is particularly attractive since training neural operators can be an expensive and resource-intensive process, especially for inherently probabilistic variants. Last-layer Laplace approximation [19] is a popular and generic post-hoc technique that has been recently applied to operator learning [20]. Our method belongs to this post-hoc category but, unlike Laplace approximation, it builds Gaussian processes (GPs) [21] whose mean and kernel functions are constructed around a pretrained neural operator, see Figure 1.

Kernel methods and GPs [22, 23, 24] have recently been used for operator learning and benefit from theoretical guarantees and connections to Bayesian inference [25]. However, they suffer from scalability issues related to dataset size and dimensionality, especially in the case of mesh-based data. Additionally, Bayesian inference in infinite-dimensional spaces is inherently brittle [26]: unlike in finite settings, if the assumed prior is even slightly misspecified regarding the operator’s regularity, the posterior may converge to an incorrect solution with high confidence rather than contracting to the truth. Consequently, standard approximations unaware of the underlying infinite dimensional nature of the problem introduce inductive biases that are liable to yield uncalibrated predictions. Reliable UQ therefore requires not just approximating the posterior of a fixed model, but actively learning from data the prior that best describes the geometry of the operator [27].

We introduce REEF-GP, a novel post-hoc UQ framework that models the discrepancy of a frozen pretrained neural operator with respect to the true solution as a function of both spatial coordinates and latent geometric features. Our main contributions are as follows:

• We design a geometry-aware deep kernel that leverages the internal representations of a pretrained operator. These hidden layers encode deformed representations of the input geometry and REEF-GP reuses them rather than imposing a prior of its own.

• We develop training and inference procedures based on stochastic subset optimization and product of experts to make REEF-GP practical at the scale of operator learning datasets.

• We demonstrate competitive calibration on five challenging 2D and 3D benchmarks, including settings with geometric distribution shift.

## 2 Background and Related Work

## 2.1 Geometry-Aware Operator Learning

Let U and V be two Banach spaces of functions defined on a reference bounded domain $\Omega \subset \mathbb { R } ^ { d }$ where d denotes the spatial dimension. Each PDE instance is associated with a continuous geometric descriptor $a \in { \mathcal { A } } ,$ which corresponds to a specific physical domain $D _ { a } \subseteq \Omega$ . For any input function and geometry pair $( u , a ) \in \mathcal { U } \times \mathcal { A }$ , the corresponding PDE solution $v \in \mathcal { V }$ is defined on $D _ { a }$ and satisfies the governing equations:

$$
\begin{aligned} { \mathcal { P } ( v , u ) ( \mathbf { x } ) } & { { } = 0 , \quad \mathbf { x } \in D _ { a } , } \\ { \mathcal { B } ( v , u ) ( \mathbf { x } ) } & { { } = 0 , \quad \mathbf { x } \in \partial D _ { a } , } \\ \end{aligned}\tag{1}
$$

where $\mathcal { P }$ and $\mathcal { B }$ denote the differential and boundary operators, respectively. Assuming a unique solution operator $\mathcal { G } ^ { \dagger }$ exists, we can write:

$$
\mathcal { G } ^ { \dagger } : \mathcal { U } \times \mathcal { A } \to \mathcal { V } .\tag{2}
$$

**Neural Operators.** Under this framework, the objective is to learn the infinite-dimensional operator $\mathcal { G } ^ { \dagger }$ given some data. To this end, these models construct a parametric operator $\mathcal { G } _ { \theta }$ that approximates $\mathcal { G } ^ { \dagger }$ by minimizing the empirical risk over the dataset D containing M triplets $\{ ( u _ { i } , a _ { i } , v _ { i } ) \} _ { i = 1 } ^ { M } ,$ where $v _ { i }   =   \mathcal { G } ^ { \dagger } ( u _ { i } , a _ { i } )$ . While $\mathcal { G } ^ { \dagger }$ acts on continuous spaces, in practice we only have access to discrete numerical evaluations $\{ ( \mathbf { u } _ { i } , \mathbf { a } _ { i } , \mathbf { v } _ { i } ) \} _ { i = 1 } ^ { M }$ . For a given instance, the continuous domain is discretized as a mesh or point cloud $\mathbf { a } _ { i } = \{ \mathbf { x } _ { j } \} _ { j = 1 } ^ { N } \subset D _ { a _ { i } }$ and $\mathbf { v } _ { i } = \{ v _ { i } ( \mathbf { x } _ { i , j } ) \} _ { j = 1 } ^ { N } \in \mathbb { R } ^ { N }$ collects the corresponding nodal solution values.

![](images/page_2_image_0.jpg)

Figure 1: REEF-GP architecture. $\mathcal { G } _ { \theta }$ is a frozen neural operator that maps the input functions $u ,$ a to the output function $v .$ REEF-GP models $\mathcal { G } _ { \theta } { } ^ { \prime } \mathrm { s }$ residual discrepancy by operating on the concatenation (C) of $\mathbf { u } , \mathbf { x } ,$ h in the functional regression form (F). Internally, it transforms $( \rho )$ the learned geometryaware embeddings of $\mathcal { G } _ { \theta } \mathrm { { ` s } }$ internal layers $( \mathbf { h _ { 1 } } , \mathbf { h _ { l } } , \mathbf { h _ { L } } )$ to a new space where the kernel operates. In this example, the embedding in the feature-coordinate kernel space tears off the geometry exactly at the shock wave locations. The discrepancy δ is added to the base prediction after recovering (R) the point cloud form to obtain the output distribution.

A large body of work in operator learning has focused on designing architectures that can represent solution operators across discretizations and geometries. Early spectral approaches such as FNOs are particularly effective on regular discretizations [3] but more recent geometry-aware variants accommodate irregular domains, meshes, and point clouds [9, 28, 10]. Transformer-based architectures such as Transolver are especially relevant in this setting as they natively operate on general geometries and preserve spatially aligned hidden states that can later be exploited for UQ.

## 2.2 Gaussian Processes

GPs [21] provide a principled Bayesian framework for regression, yielding closed-form posteriors with calibrated uncertainty estimates. We apply them to operator learning via a functional regression perspective [22]: instead of directly learning $\mathcal { G } ^ { \dagger }$ , which outputs an infinite-dimensional function, we learn its evaluation functional, so the pointwise evaluation of the operator is represented by a finite-dimensional surrogate

$$
\widetilde { \mathcal { G } } ^ { \dagger } : \mathbb { R } ^ { d _ { u } } \times \mathbb { R } ^ { d _ { a } } \times \Omega \to \mathbb { R } , \qquad ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) \mapsto v ( \mathbf { x } ) ,\tag{3}
$$

where $\mathbf { u } \in \mathbb { R } ^ { d _ { u } }$ and $\mathbf { a } \in \mathbb { R } ^ { d _ { a } }$ are discrete encodings of the input function u and geometry $a ,$ and $\mathbf { x } \in D _ { a }$ is a query coordinate. Operator learning thus reduces to scalar regression over an augmented input $\mathbf { z } = ( \mathbf { u } , \mathbf { a } , \mathbf { x } )$ . The complete derivation is provided in Appendix A. Given M samples each evaluated at N spatial points, the training set contains $M N$ pairs $\{ ( \mathbf { z } _ { i } , v _ { i } ) \} _ { i = 1 } ^ { M N } = \{ \mathbf { Z } , \mathbf { \dot { v } } \}$ , where each $\mathbf { z } _ { i } = ( \mathbf { u } _ { s ( i ) } , \mathbf { a } _ { s ( i ) } , \mathbf { x } _ { i } )$ and $s ( i )$ identifies the sample to which point i belongs. A GP prior over the latent function f(z) takes the form

$$
f ( \mathbf { z } ) \sim \mathcal { G P } \big ( m ( \mathbf { z } ; \mathbf { \beta } ) , \; k ( \mathbf { z } , \mathbf { z } ^ { \prime } ; \mathbf { \phi } ) \big ) ,\tag{4}
$$

with parametric mean and covariance functions $m ( \cdot )$ and $k ( \cdot , \cdot )$ . Given noisy observations $v _ { i } =$ $f ( \mathbf { z } _ { i } ) + \epsilon$ with $\epsilon \sim \mathcal { N } ( 0 , \lambda ^ { 2 } )$ , the hyperparameters $\{ \overleftrightarrow { \beta } , \phi , \lambda ^ { 2 } \}$ are typically optimized via maximum likelihood estimation. The posterior mean and covariance at a test input $\mathbf { z } _ { * }$ then admit the closed forms $\begin{aligned} { \bar { m } ( \mathbf { z } _ { * } ) = } & { { } m ( \mathbf { z } _ { * } ) + k ( \mathbf { z } _ { * } , \tilde { \mathbf { Z } } ) ( \mathbf { K } + \lambda ^ { 2 } \mathbf { I } ) ^ { - 1 } ( \mathbf { v } - m ( \mathbf { Z } ) ) } \\ \end{aligned}$ and $\bar { k } ( \mathbf { z } _ { * } , \mathbf { \check { z } } _ { * } ^ { \prime } ) { = } k ( \mathbf { z } _ { * } , \mathbf { z } _ { * } ^ { \prime } ) - k ( \mathbf { z } _ { * } , \mathbf { Z } ) ( \mathbf { K } +$ $\lambda ^ { 2 } \dot { \mathbf { I } } ) ^ { - 1 } k ( \mathbf { Z } , \dot { \mathbf { z } } _ { * } ^ { \prime } )$

**Scalability and Kernel Design.** Standard GPs are fundamentally limited by their $\mathcal { O } ( N ^ { 3 } )$ time and $\mathcal { O } ( N ^ { \check { 2 } } )$ memory complexity, making exact inference intractable for operator learning where datasets can easily contain millions of discretization points. Moreover, commonly used scalable GP approximations can introduce structural assumptions that are poorly matched to geometry-varying PDE surrogates. For instance, tensor-product kernels [29, 30] are naturally tied to regular grids and impose separable covariance structure, which can be restrictive for non-stationary and anisotropic solution fields on irregular domains. Likewise, inducing-point approximations such as Nyström [31], SGPR [32], and SVGP [33] rely on low-rank approximations that can limit the GP’s flexibility.

Prior GP-based approaches to operator learning involve fixed-geometry settings [23, 22] where the input dimensionality remains moderate and Kronecker structure can be exploited for scalability. These advantages disappear with geometric variability. A natural alternative is deep kernel learning (DKL) which, when combined with scalable approximations, has enabled GPs to address large-scale and high-dimensional problems. However, in settings governed by strong structural constraints (e.g., PDE-driven problems) kernel design is critical for achieving both expressivity and well-calibrated uncertainty [34]. In this work, we address this challenge by leveraging the learnt embeddings of a pretrained neural operator, thus encoding geometry and physics-aware structure directly into the GP.

## 2.3 Scalable Uncertainty Quantification for Neural Operators

From a Bayesian perspective, UQ in deep networks such as neural operators amounts to characterizing the predictive distribution induced by uncertain model parameters or representations. In principle, this requires marginalizing over a posterior involving millions of parameters. Since this is computationally intractable, practical UQ relies on scalable approximations that are either train-time or post-hoc.

**Train-time UQ.** These methods consider uncertainties during training, typically via weight-space stochasticity or repeated retraining as in deep ensembles [16]. Computationally efficient alternatives include SWAG [35], which performs approximate Bayesian model averaging using weight trajectories collected during training, and Monte Carlo (MC) dropout [17], where uncertainty is estimated via repeated stochastic forward passes with dropout activated at inference time. These ideas have also been adapted to operator learning; for example, Probabilistic Neural Operator (PNO) [36, 37] uses dropout during training to generate functional samples and optimize an energy-score objective. In broader deep-learning settings, related architectural modifications such as Spectral-normalized GPs [38] have also been proposed to improve uncertainty estimation.

**Post-hoc UQ.** To preserve the computational efficiency of deterministic training, post-hoc methods augment a frozen pretrained base model for UQ. The most widely used approach is the Laplace approximation [39, 40, 19], which fits a local Gaussian posterior around the maximum a posteriori (MAP) estimate of the weights (for scalability, this strategy is often restricted to the last layer). Laplace approximation has also been explored for neural operators [41, 42], and more recently LUNO [20] applies it to the internal spectral representations and propagates them through a linearized upstream network. Beyond operator learning, Deep Vecchia Ensembles (DVE) [43] move from weight-space to feature-space by fitting a GP on internal neural representations.

While train-time methods benefit from rich epistemic exploration, they are prohibitively expensive for large-scale operator learning on unstructured meshes. In contrast, post-hoc UQ methods are cheaper but beyond DVE they mostly rely on local weight-space approximations instead of fully exploiting the geometry-aware structure encoded in the pretrained operator. These limitations motivate uncertainty models that operate directly in the coordinate and feature space of frozen neural operators.

## 3 Method: REEF-GP

Most existing UQ methods for neural operators act in weight space, either during training or through post-hoc local approximations. With REEF-GP (Figure 1) we pursue a complementary perspective: rather than perturbing the model parameters, we model the structural inadequacy of a pretrained neural operator directly in the input-coordinate space induced by the operator and its internal representations. More specifically, we approach the problem from the perspective of the Kennedy–O’Hagan (KOH) discrepancy framework [44]. While KOH was originally introduced for Bayesian calibration of computer models and fusing high- and low-fidelity datasets [45, 46], we reformulate it for post-hoc

UQ in operator learning. We treat the pretrained neural operator $\mathcal { G } _ { \theta }$ as a deterministic computer model whose parameters remain strictly frozen. Since $\mathcal { G } _ { \theta }$ is an approximation to $\mathcal { G } ^ { \dagger }$ , there exists a residual discrepancy between the two which we interpret as model inadequacy.

Building on the functional regression view introduced in Section 2.2, we write the true solution evaluated at a spatial query coordinate $\mathbf { x } \in D _ { a }$ as:

$$
v ( \mathbf { x } ) = \mathcal { G } _ { \theta } ( \mathbf { u } , \mathbf { a } ) ( \mathbf { x } ) + \delta ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) + \epsilon ,\tag{5}
$$

where $\delta ( \cdot )$ denotes the model inadequacy and ϵ captures stochastic variability or observational noise. Unlike classical KOH formulations which treat the computer model as a black box, we exploit its internal structure. A neural operator can be written as a composition of L latent transformations:

$$
\mathcal { G } _ { \theta } ( \mathbf { u } , \mathbf { a } ) = \mathcal { L } _ { L } \circ \mathcal { L } _ { L - 1 } \circ \cdots \circ \mathcal { L } _ { 1 } ( \mathbf { u } , \mathbf { a } ) .\tag{6}
$$

Therefore, $\delta ( \cdot )$ is the result of cumulative approximation errors propagated through the network’s internal states (this observation is consistent with the representational limits and spectral bias in deep learning [47]). Additionally, recent analyses indicate that compared to the highly constrained output layer, intermediate representations often contain strictly richer and less-compressed information regarding the underlying physics [48, 43]. In the case of operator learning, we demonstrate this multiscale representation with a detailed layer-wise analysis in Appendix C, where we also illustrate the layer-wise geometry deformation using t-SNE [49].

Motivated by this multiscale error structure, we enrich the discrepancy model with hidden representations extracted from the frozen $\mathcal { G } _ { \theta }$ . Let $\mathbf { h } _ { l } ( \mathbf { u } , \mathbf { a } , \mathbf { x } )$ denote the spatially aligned hidden feature at layer l and query coordinate x. We select $L ^ { \prime } \leq L$ informative layers (the selection procedure is described in Appendix B.1 with ablations in Appendix D.1) and concatenate them into the augmented state $\textstyle \mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) = \bigoplus _ { l = 1 } ^ { L ^ { \prime } } \mathbf { h } _ { l } ( \mathbf { u } , \mathbf { a } , \mathbf { x } )$ . We then refine the discrepancy model by replacing the black-box correction term with a feature-aware alternative defined on the coordinate-feature state:

$$
v ( \mathbf { x } ) = \mathcal { G } _ { \theta } ( \mathbf { u } , \mathbf { a } ) ( \mathbf { x } ) + \delta ( \mathbf { u } , \mathbf { x } , \mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) ) + \epsilon .\tag{7}
$$

This yields a discrepancy model conditioned on location and the local regime given by the operator.

## 3.1 Probabilistic Discrepancy Modeling

To obtain calibrated uncertainties, we model the feature-aware discrepancy probabilistically by first decomposing it into two parts: a latent noiseless residual correction function $f ( \cdot )$ and a heteroscedastic noise term $\varepsilon ( \cdot )$ that accounts for the unexplained variability:

$$
\delta ( \mathbf { u } , \mathbf { x } , \mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) ) = f ( \mathbf { u } , \mathbf { x } , \mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) ) + \varepsilon ( \mathbf { u } , \mathbf { x } , \mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) ) .\tag{8}
$$

Then, we place a zero-mean GP prior over the residual, that is $f \sim \mathcal { G P } ( 0 , k _ { \phi } ( \bar { \mathbf { z } } , \bar { \mathbf { z } } ^ { \prime } ) )$ where ¯z is the augmented state $\mathbf { \bar { z } } = ( \mathbf { u } , \mathbf { x } , \mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) )$ and $k _ { \phi }$ is the kernel with hyperparameters $\phi$ . Next, we jointly model the unresolved error and the independent observational noise as:

$$
\begin{array} { r } { \varepsilon ( \mathbf { \bar { z } } ) + \epsilon \sim \mathcal { N } \big ( 0 , \sigma _ { \boldsymbol { \psi } } ^ { 2 } ( \mathbf { \bar { z } } ) + \sigma _ { n } ^ { 2 } \big )   , } \end{array}\tag{9}
$$

where $\sigma _ { n } ^ { 2 }$ is a global observation-noise term modeled as $\epsilon \sim \mathcal { N } ( 0 , \sigma _ { n } ^ { 2 } )$ . Although many PDE benchmarks are effectively deterministic, retaining $\sigma _ { n } ^ { 2 }$ allows our framework to accommodate stochastic simulators or measurement noise in experimental settings. Moreover, we parametrize $\sigma _ { \psi } ^ { 2 }$ by a spectralnormalized [38] dense network that maps ¯z to a strictly positive value. The spectral normalization mitigates feature collapse which, in turn, enables a GP to surrogate $\delta ( \cdot )$

With the independent Gaussian priors and Equations 8 and 9, the marginal prior for the solution value at a query point x is:

$$
v ( \mathbf { x } ) \sim \mathcal { N } \Big ( \mathcal { G } _ { \theta } ( \mathbf { u } , \mathbf { a } ) ( \mathbf { x } ) , \; k _ { \phi } ( \mathbf { \bar { z } } , \mathbf { \bar { z } } ) + \sigma _ { \psi } ^ { 2 } ( \mathbf { \bar { z } } ) + \sigma _ { n } ^ { 2 } \Big ) .\tag{10}
$$

The kernel design, hyperparameter estimation, and inference are detailed in the next sections.

## 3.2 Kernel Design for Infinite-dimensional Inference

The rationale behind defining the discrepancy δ as a function of the operator’s internal state is rooted in a fundamental theoretical challenge: the inherent brittleness of Bayesian inference in infinite-dimensional spaces [26]. In finite-dimensional settings, posterior contraction is often robust to moderate prior misspecification, but in function spaces even mild mismatch between the prior regularity and the target operator can lead to highly confident yet incorrect inference.

To avoid imposing a misspecified prior, we draw inspiration from Kernel Flows (KF) [27] which advocates for learning the kernel geometry from data without the need of relying on physics informed priors [50]. Our key modification is to avoid learning the manifold from scratch: we assume that the pretrained neural operator has already deformed the original input-geometry space into a physicsaware latent representation through its hidden layers. In Appendix C we provide a more formal motivation for this latent geometry and its connection to KF and DKL.

We therefore construct a deep kernel [34] over the augmented state (see Appendix B.2 for architecture details). To respect the distinct topological roles of spatial location, input constraints, and latent operator state, we leverage kernel closure properties and define the covariance as the product kernel:

$$
k _ { \phi } ( \mathbf { \bar { z } } , \mathbf { \bar { z } } ^ { \prime } ) = k _ { \mathsf { s p a c e } } ( \mathbf { x } , \mathbf { x } ^ { \prime } ) \cdot k _ { \mathsf { f u n } } ( \mathbf { u } , \mathbf { u } ^ { \prime } ) \cdot k _ { \mathsf { l a t e n t } } ( \mathbf { h } , \mathbf { h } ^ { \prime } ) .\tag{11}
$$

Here, $k _ { \mathrm { s p a c e } }$ acts on physical coordinates, $k _ { \mathrm { f u n } }$ acts on the input function representation when present, and $k _ { \mathrm { l a t e n t } }$ acts on the hidden operator embeddings. For the latent component, we further define:

$$
k _ { \mathrm { l a t e n t } } ( \mathbf { h } , \mathbf { h } ^ { \prime } ) = k _ { \mathrm { b a s e } } ( \rho ( \mathbf { h } ) , \rho ( \mathbf { h } ^ { \prime } ) )   ,\tag{12}
$$

where $k _ { \mathrm { b a s e } }$ is a stationary kernel and $\rho ( \cdot )$ is a warping function parameterized with a spectralnormalized MLP. This construction yields a non-stationary prior in the original coordinate space: spatial correlations are modulated by similarity in the learned latent state, allowing the discrepancy model to adapt to different local physical regimes while remaining anchored to the pretrained operator’s internal geometry.

## 3.3 Scalable Training

Under the functional regression formulation of Section 2.2, the training set contains MN elements. In operator learning MN is often in the order of millions and so exact GP training is infeasible due to $\mathcal { O } ( ( M N ) ^ { 3 } )$ time and $\mathcal { O } ( ( M N ) ^ { 2 } )$ memory requirements. Hence, again inspired by KF [27], we develop a stochastic subset strategy that jointly optimizes all model hyperparameters. At each optimization step, we randomly sample a subset of $\bar { N _ { s } } \ll M N$ points and evaluate δ defined as the $N _ { s }$ -dimensional vector of structural residuals with entries $\delta _ { i } = v ( \mathbf { x } _ { i } ) - \mathcal { G } _ { \theta } ( \mathbf { u } _ { s ( i ) } , \mathbf { a } _ { s ( i ) } ) ( \mathbf { x } _ { i } )$ . Then, we update the hyperparameters using mini-batch negative log marginal likelihood as the loss:

$$
\mathcal { L } ( \phi , \mathbf { \psi } ) = \frac { 1 } { 2 } \mathbf { \delta } ^ { \top } \mathbf { K } _ { \phi \mathbf { \psi } } ^ { - 1 } \mathbf { \delta } + \frac { 1 } { 2 } \operatorname { l o g } | \mathbf { K } _ { \phi \mathbf { \psi } } | + \frac { N _ { s } } { 2 } \operatorname { l o g } ( 2 \pi ) ,\tag{13}
$$

where $\mathbf { K } _ { \phi \psi } = k _ { \phi } ( \mathbf { \bar { Z } } , \mathbf { \bar { Z } } ) + \mathrm { d i a g } \Big ( \sigma _ { \psi } ^ { 2 } ( \mathbf { \bar { Z } } ) \Big ) + \sigma _ { n } ^ { 2 } \mathbf { I }$ is the tractable $N _ { s } \times N _ { s }$ joint covariance matrix evaluated at the augmented states Z¯. By drawing random $N _ { s }$ -sized subsets at each epoch, we strictly decouple the memory constraints from the true mesh resolution N. In our studies, this training procedure combined with spectral normalization and heteroscedastic noise remains stable. The implementation, empirical validation and optimization settings are detailed in Appendix B.4.

We highlight that the KF loss introduced in [27] discards UQ and focuses on building kernel interpolants whose accuracy is robust to the training data size. We borrow the notion of robustness behind KF loss and extend it to accommodate UQ. In Appendix C we further elaborate in this regard and detail how REEF-GP differs from standard DKL with inducing points.

## 3.4 Inference via Generalized Product of Experts

Conditioning the GP on MN training points is infeasible for fast inference. To address this issue, we use generalized Product of Experts (gPoE) [51] where we first randomly draw K support subsets of the data to construct K independent GP experts that share the same hyperparameters. We then aggregate their predictive means and variances in precision space to obtain the posterior of our discrepancy surrogate. Finally, this posterior is added to the frozen base operator’s prediction to form the final predictive distribution. This formulation strictly bounds the test-time memory footprint to $\mathcal { O } ( N _ { s } ^ { 2 } )$ per expert. Full mathematical details of the gPoE aggregation are provided in Appendix B.5.

## 4 Experiments

**Base Neural Operator.** We use Transolver [10] as the base deterministic neural operator in all experiments. Unlike operators with global spectral filters (e.g., FNOs), Transolver preserves pointwise spatial correspondence between blocks. This allows us to extract the spatially-aligned hidden features h(u, a, x) required for our augmented state. By keeping the base architecture fixed, we isolate the effects of our UQ formulation. Hyperparameter configurations are detailed in Appendix E.

**Benchmarks.** We use a combination of 2D (Elasticity, Airfoil, and Pipe) and 3D (ShapeNet Car and Ahmed Body) datasets involving point clouds. In the main text we present results on the representative 2D Airfoil and 3D ShapeNet Car benchmarks; full results across all five datasets are reported in Appendix I. Dataset details are included in Appendix F.

**Baselines.** We compare REEF-GP against six UQ baselines: (1) Deep Ensembles, (2) MC Dropout, (3) PNO, (4) Input Perturbation, (5) Laplace Approximation (LUNO-LA), and (6) Deep Vecchia Ensemble (DVE-spatial). All baselines use the same pretrained Transolver architecture. Implementation details are provided in Appendix G and evaluation metrics are defined in Appendix H.

## 4.1 Results

Table 1 reports the evaluation metrics on the two representative benchmarks. Results on the remaining three cases are deferred to Appendix I (Table 10) and are consistent with the trends discussed here.

**Predictive accuracy is preserved.** REEF-GP does not degrade the base operator’s predictive accuracy in any of the five datasets (Tables 1, 10), and rL2 remains identical or very similar to the deterministic baseline. LUNO-LA also has this attractive property but Perturbation and all the train-time methods (MC Dropout, PNO, and DVE-spatial) incur substantial rL2 penalties relative to Base. The only method that (expectedly) improves rL2 over Base is Deep Ensembles but at the cost of substantial additional computation.

Table 1: Evaluation metrics on representative 2D (Airfoil) and 3D (ShapeNet Car) benchmarks. Lower is better (↓). Best in bold, second best underlined. Base is the deterministic Transolver without UQ; rankings exclude Base. REEF-GP is our approach. Metrics are defined in Appendix H.

| Method | rL2 ↓ | NLL ↓ | CRPS ↓ | NIS ↓ | ES ↓ |
| --- | --- | --- | --- | --- | --- |
| Airfoil (2D) | (%) |  | (×10<sup>-4</sup>) | (×10<sup>-2</sup>) |  |
| Base (no UQ) | 1.24 ±0.12 | - | - | - | - |
| Ensemble | 1.06 | -3.46 | 28.63 | 3.89 | 0.35 |
| MC Dropout | 1.58 ±0.21 | -3.38 ±0.15 | 44.88 ±5.66 | 5.55 ±0.91 | 0.55 ±0.08 |
| PNO | 2.32 ±1.40 | -3.28 ±0.65 | 74.27 ±56.12 | 8.26 ±6.39 | 0.79 ±0.47 |
| Perturbation | 3.33 ±0.19 | -3.32 ±0.05 | 81.05 ±5.67 | 9.71 ±0.66 | 1.08 ±0.06 |
| LUNO-LA | 1.24 ±0.12 | -3.07 ±0.82 | 38.70 ±2.50 | 6.19 ±0.54 | 0.47 ±0.04 |
| DVE-spatial | 2.09 ±0.25 | 19.98 ±7.32 | 88.41 ±12.53 | 25.89 ±3.09 | 0.92 ±0.10 |
| REEF-GP | 1.24 ±0.12 | -3.51 ±0.06 | 39.80 ±2.35 | 5.69 ±0.47 | 0.45 ±0.05 |
| ShapeNet Car (3D) | (%) |  |  |  |  |
| Base (no UQ) | 8.62 ±0.13 | - | - | - | - |
| Ensemble | 7.73 | 4.16 | 1.88 | 30.28 | 194.57 |
| MC Dropout | 9.04 ±0.59 | 17.21 ±4.21 | 2.52 ±0.26 | 67.96 ±9.04 | 267.68 ±17.66 |
| PNO | 13.76 ±1.74 | 4.98 ±1.52 | 3.53 ±0.50 | 51.10 ±12.17 | 337.16 ±43.04 |
| Perturbation | 8.62 ±0.13 | 13.44 ±1.14 | 2.28 ±0.03 | 50.82 ±1.10 | 224.73 ±3.97 |
| LUNO-LA | 8.62 ±0.13 | 33.55 ±23.43 | 2.47 ±0.13 | 73.47 ±14.91 | 271.32 ±12.10 |
| DVE-spatial | 13.08 ±0.26 | 11.22 ±3.03 | 3.76 ±0.10 | 96.17 ±10.43 | 396.70 ±6.79 |
| REEF-GP | 8.52 ±0.14 | 2.84 ±0.09 | 2.05 ±0.03 | 28.81 ±1.65 | 224.31 ±4.18 |

![](images/page_7_image_0.jpg)

![](images/page_7_image_1.jpg)

![](images/page_7_image_2.jpg)

![](images/page_7_image_3.jpg)

![](images/page_7_image_4.jpg)

![](images/page_7_image_5.jpg)

![](images/page_7_image_6.jpg)

![](images/page_7_image_7.jpg)

![](images/page_7_image_8.jpg)

![](images/page_7_image_9.jpg)

![](images/page_7_image_10.jpg)

![](images/page_7_image_11.jpg)

![](images/page_7_image_12.jpg)

![](images/page_7_image_13.jpg)

![](images/page_7_image_14.jpg)

![](images/page_7_image_15.jpg)

![](images/page_7_image_16.jpg)

![](images/page_7_image_17.jpg)

![](images/page_7_image_18.jpg)

![](images/page_7_image_19.jpg)

Figure 2: Predictive standard deviation fields on representative 2D (Airfoil) and 3D (ShapeNet Car) benchmarks. Top two rows show an airfoil sample and bottom two rows a car sample. For each sample the rows show in order: ground truth, base prediction, base error and the standard deviation of a sample for each of the UQ baselines.

**UQ matches Deep Ensembles on 3D benchmarks.** On ShapeNet Car, REEF-GP achieves NLL of 2.84, outperforming even Deep Ensembles (4.16) and reducing NLL by an order of magnitude relative to the strongest post-hoc competitor LUNO-LA (33.55). On Ahmed Body, our NLL is tied with the Deep Ensembles (Table 10). Regarding the rest of the metrics and datasets, REEF-GP is competitive to either the best or second-best performing baselines.

**Spatially coherent uncertainty maps.** Aggregate metrics can be inconclusive when best values shift across datasets and scoring rules. In geometric operator learning, spatial consistency between predicted uncertainty and prediction error is itself a meaningful signal. Figure 8 shows per-method standard deviation fields on Airfoil and ShapeNet Car alongside the base operator’s prediction and error. Our uncertainty concentrates around the shock fronts on Airfoil and the front bumper region on Car, closely tracking where the operator’s error is largest. Calibration is therefore not just numerically tight but spatially meaningful.

**Cost-quality tradeoff.** Figure 3 compares compute cost across all UQ methods on Airfoil and ShapeNet Car. REEF-GP achieves training overhead an order of magnitude lower than Deep Ensembles and competitive with all post-hoc baselines. Eval time and train memory are competitive across methods, with REEF-GP sitting close to the median. The only tradeoff is in eval memory, where REEF-GP carries an $\mathcal { O } ( N _ { s } ^ { 2 } )$ cost from per-expert kernel matrices; absolute values nonetheless remain well within commodity GPU memory.

![](images/page_8_chart_0.jpg)

Figure 3: Compute costs on representative 2D and 3D benchmarks: Train overhead, evaluation time, peak train memory, and peak evaluation memory on Airfoil (2D) and ShapeNet Car (3D). All axes use log scale. REEF-GP’s train and evaluation times are competitive but its memory requirements are higher. We define training overhead as the additional wall-clock time required to add UQ capabilities to a pretrained deterministic base Transolver.

## 4.2 Ablation Studies

We conduct five ablations using the Airfoil benchmark to dissect the impact of each architectural and methodological choice; full results, tables, and visualizations are deferred to Appendix D. (i) **Layer selection** (Appendix D.1): our CKA-based three-layer selection $\{ L _ { 0 } , l ^ { * } , L _ { \mathrm { l a s t } } \}$ matches concatenating the entire 8-layer Transolver stack at significantly lower memory cost, and substantially outperforms single-layer variants. (ii) **Size of training data** (Appendix D.2): REEF-GP adapts gracefully to base operators of varying quality, with the predicted uncertainty correctly inflating to track the operator’s deteriorating accuracy as $M _ { \mathrm { t r a i n } }$ decreases from 750 to 50, while the $\mathbf { G P s }$ rL2 closely follows the base operator’s across two orders of magnitude in training-set size (Figure 11). (iii) **Stochastic subset size** (Appendix D.3): performance is essentially insensitive to the per-expert support size $N _ { s }$ across two orders of magnitude (from 500 to 25,000), with overlapping error bars on every probabilistic metric. We adopt $N _ { s } = 5 { , } 0 0 0$ as a middle-of-the-range default that balances conditioning quality against the cubic Cholesky cost. (iv) **Number of gPoE experts** (Appendix D.4): calibration is essentially insensitive to the expert count $K \in \{ 1 , \bar { 5 , 1 0 } \}$ . (v) **Heteroscedastic vs. homoscedastic noise** (Appendix D.5): both noise models yield comparable aggregate metrics, but the heteroscedastic variant produces sharper, error-localized uncertainty fields, motivating its use as our default.

## 4.3 Geometric Out-Of-Distribution (OOD) Robustness

To assess whether REEF-GP remains well-calibrated under geometric distribution shift, we partition each test set into four quartiles by maximum mean discrepancy (MMD) distance from the training distribution, ranging from Q1 (closest) to Q4 (most geometrically novel). A reliable UQ method should produce stable calibration across quartiles, inflating its predicted uncertainty as test geometries drift away from training. Across all benchmarks, REEF-GP provides the second-best rL2 (after Deep Ensemble) and its NLL negligibly changes from Q1 to Q4, while LUNO-LA’s NLL and Perturbation’s NLL significantly increase. Full per-quartile rL2 and NLL metrics, MMD construction details, and per-method comparisons are reported in Appendix J and Table 11.

## 5 Conclusions

Our results show that the coordinate–feature space induced by a pretrained neural operator can be used for post-hoc UQ. By fitting REEF-GP directly on the neural operator’s internal representations, we obtain calibrated uncertainty maps that match deep ensemble across five benchmarks but at a fraction of the training cost of a neural operator. The resulting uncertainty is also spatially interpretable: it concentrates around shock fronts and other regions where the operator’s approximation is known to break down, and it remains stable as test geometries drift away from the training distribution. We view this as evidence that the geometry a neural operator learns while solving a PDE already encodes much of what is needed to quantify its own uncertainty, opening a complementary axis to parameter-centric approaches and a natural starting point for UQ on increasingly large geometry-aware operators.

**Limitations and future work.** REEF-GP relies on neural operators whose hidden states preserve pointwise spatial correspondence, as in Transolver; extending it to backbones with latent or spectral internal representations (e.g., FNO) is left for future work. Our current experiments involve stationary problems with single-output responses. Time-dependent or vector-valued solutions require explicit inclusion of time as an input and multi-output GP extensions. These are natural next steps given the modular post-hoc design of REEF-GP. Finally, although training overhead is an order of magnitude lower than deep ensembles, peak evaluation memory scales as $\mathcal { O } ( N _ { s } ^ { 2 } )$ per expert, which is the dominant cost on large 3D meshes.

## References

[1] Jaideep Pathak, Shashank Subramanian, Peter Harrington, Sanjeev Raja, Ashesh Chattopadhyay, Morteza Mardani, Thorsten Kurth, David Hall, Zongyi Li, Kamyar Azizzadenesheli, Pedram Hassanzadeh, Karthik Kashinath, and Animashree Anandkumar. Fourcastnet: A global datadriven high-resolution weather model using adaptive fourier neural operators, 2022.

[2] Boris Bonev, Thorsten Kurth, Christian Hundt, Jaideep Pathak, Maximilian Baust, Karthik Kashinath, and Anima Anandkumar. Spherical fourier neural operators: learning stable dynamics on the sphere. In Proceedings of the 40th International Conference on Machine Learning, ICML’23. JMLR.org, 2023.

[3] Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, and Anima Anandkumar. Fourier neural operator for parametric partial differential equations, 2021.

[4] Md Ashiqur Rahman, Robert Joseph George, Mogab Elleithy, Daniel Leibovici, Zongyi Li, Boris Bonev, Colin White, Julius Berner, Raymond A. Yeh, Jean Kossaifi, Kamyar Azizzadenesheli, and Anima Anandkumar. Pretraining codomain attention neural operators for solving multiphysics PDEs. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.

[5] Vignesh Gopakumar, Stanislas Pamela, Lorenzo Zanisi, Zongyi Li, Anima Anandkumar, and MAST Team. Fourier neural operator for plasma modelling, 2023.

[6] N. Carey, L. Zanisi, S. Pamela, V. Gopakumar, J. Omotani, J. Buchanan, J. Brandstetter, F. Paischer, G. Galletti, and P. Setinek. Neural operator surrogate models of plasma edge simulations: feasibility and data efficiency, 2025.

[7] Mohammad S. Khorrami, Pawan Goyal, Jaber R. Mianroodi, Bob Svendsen, Peter Benner, and Dierk Raabe. A physics-encoded fourier neural operator approach for surrogate modeling of divergence-free stress fields in solids, 2025.

[8] Dhananjeyan Jeyaraj, Hamidreza Eivazi, Jendrik-Alexander Tröger, Stefan Wittek, Stefan Hartmann, and Andreas Rausch. A neural operator based hybrid microscale model for multiscale simulation of rate-dependent materials, 2025.

[9] Zongyi Li, Daniel Zhengyu Huang, Burigede Liu, and Anima Anandkumar. Fourier neural operator with learned deformations for pdes on general geometries. J. Mach. Learn. Res., 24(1), January 2023.

[10] Haixu Wu, Huakun Luo, Haowen Wang, Jianmin Wang, and Mingsheng Long. Transolver: A fast transformer solver for pdes on general geometries, 2024.

[11] Huakun Luo, Haixu Wu, Hang Zhou, Lanxiang Xing, Yichen Di, Jianmin Wang, and Mingsheng Long. Transolver++: An accurate neural solver for pdes on million-scale geometries, 2025.

[12] Hang Zhou, Haixu Wu, Haonan Shangguan, Yuezhou Ma, Huikun Weng, Jianmin Wang, and Mingsheng Long. Transolver-3: Scaling up transformer solvers to industrial-scale geometries, 2026.

[13] S. Chandra Mouli, Danielle C. Maddix, Shima Alizadeh, Gaurav Gupta, Andrew Stuart, Michael W. Mahoney, and Yuyang Wang. Using uncertainty quantification to characterize and improve out-of-domain learning for pdes, 2024.

[14] Apostolos F. Psaros, Xuhui Meng, Zongren Zou, Ling Guo, and George Em Karniadakis. Uncertainty quantification in scientific machine learning: Methods, metrics, and comparisons. Journal of Computational Physics, 477:111902, 2023.

[15] Daniel Musekamp, Marimuthu Kalimuthu, David Holzmüller, Makoto Takamoto, and Mathias Niepert. Active learning for neural PDE solvers. In The Thirteenth International Conference on Learning Representations, 2025.

[16] Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell. Simple and scalable predictive uncertainty estimation using deep ensembles. In Proceedings of the 31st International Conference on Neural Information Processing Systems, NIPS’17, page 6405–6416, Red Hook, NY, USA, 2017. Curran Associates Inc.

[17] Yarin Gal and Zoubin Ghahramani. Dropout as a bayesian approximation: representing model uncertainty in deep learning. In Proceedings of the 33rd International Conference on International Conference on Machine Learning - Volume 48, ICML’16, page 1050–1059. JMLR.org, 2016.

[18] Albert Matveev, Sanmitra Ghosh, Aamal Hussain, James-Michael Leahy, and Michalis Michaelides. Light-weight diffusion multiplier and uncertainty quantification for fourier neural operators, 2025.

[19] Erik Daxberger, Agustinus Kristiadi, Alexander Immer, Runa Eschenhagen, Matthias Bauer, and Philipp Hennig. Laplace redux - effortless bayesian deep learning. In M. Ranzato, A. Beygelzimer, Y. Dauphin, P.S. Liang, and J. Wortman Vaughan, editors, Advances in Neural Information Processing Systems, volume 34, pages 20089–20103. Curran Associates, Inc., 2021.

[20] Emilia Magnani, Marvin Pförtner, Tobias Weber, and Philipp Hennig. Linearization turns neural operators into function-valued gaussian processes. In Forty-second International Conference on Machine Learning, 2025.

[21] Carl Edward Rasmussen and Christopher K. I. Williams. Gaussian Processes for Machine Learning. The MIT Press, 11 2005.

[22] Carlos Mora, Amin Yousefpour, Shirin Hosseinmardi, Houman Owhadi, and Ramin Bostanabad. Operator learning with gaussian processes. Computer Methods in Applied Mechanics and Engineering, 434:117581, 2025.

[23] Pau Batlle, Matthieu Darcy, Bamdad Hosseini, and Houman Owhadi. Kernel methods are competitive for operator learning. Journal of Computational Physics, 496, 2024.

[24] Matthew Lowery, John Turnage, Zachary Morrow, John D Jakeman, Akil Narayan, Shandian Zhe, and Varun Shankar. Kernel neural operators (knos) for scalable, memory-efficient, geometrically-flexible operator learning. arXiv preprint arXiv:2407.00809, 2024.

[25] Pau Batlle, Yifan Chen, Bamdad Hosseini, Houman Owhadi, and Andrew M Stuart. Error analysis of kernel/gp methods for nonlinear and parametric pdes. Journal of Computational Physics, 520:113488, 2025.

[26] Houman Owhadi, Clint Scovel, and Tim Sullivan. On the brittleness of bayesian inference. SIAM Review, 57(4):566–582, 2015.

[27] Houman Owhadi and Gene Ryan Yoo. Kernel flows: From learning kernels from data into the abyss. Journal of Computational Physics, 389:22–47, 2019.

[28] Zongyi Li, Nikola Borislavov Kovachki, Chris Choy, Boyi Li, Jean Kossaifi, Shourya Prakash Otta, Mohammad Amin Nabian, Maximilian Stadler, Christian Hundt, Kamyar Azizzadenesheli, and Anima Anandkumar. Geometry-informed neural operator for large-scale 3d PDEs. In Thirty-seventh Conference on Neural Information Processing Systems, 2023.

[29] Andrew Gordon Wilson and Hannes Nickisch. Kernel interpolation for scalable structured gaussian processes (kiss-gp). In Proceedings of the 32nd International Conference on Machine Learning - Volume 37, ICML’15, page 1775–1784. JMLR.org, 2015.

[30] Shandian Zhe, Wei Xing, and Robert M. Kirby. Scalable high-order gaussian process regression. In Kamalika Chaudhuri and Masashi Sugiyama, editors, Proceedings of the Twenty-Second International Conference on Artificial Intelligence and Statistics, volume 89 of Proceedings of Machine Learning Research, pages 2611–2620. PMLR, 16–18 Apr 2019.

[31] Christopher Williams and Matthias Seeger. Using the nyström method to speed up kernel machines. In T. Leen, T. Dietterich, and V. Tresp, editors, Advances in Neural Information Processing Systems, volume 13. MIT Press, 2000.

[32] Michalis Titsias. Variational learning of inducing variables in sparse gaussian processes. In David van Dyk and Max Welling, editors, Proceedings of the Twelfth International Conference on Artificial Intelligence and Statistics, volume 5 of Proceedings of Machine Learning Research, pages 567–574, Hilton Clearwater Beach Resort, Clearwater Beach, Florida USA, 16–18 Apr 2009. PMLR.

[33] James Hensman, Alexander Matthews, and Zoubin Ghahramani. Scalable Variational Gaussian Process Classification. In Guy Lebanon and S. V. N. Vishwanathan, editors, Proceedings of the Eighteenth International Conference on Artificial Intelligence and Statistics, volume 38 of Proceedings of Machine Learning Research, pages 351–360, San Diego, California, USA, 09–12 May 2015. PMLR.

[34] Andrew Gordon Wilson, Zhiting Hu, Ruslan Salakhutdinov, and Eric P. Xing. Deep kernel learning. In Arthur Gretton and Christian C. Robert, editors, Proceedings of the 19th International Conference on Artificial Intelligence and Statistics, volume 51 of Proceedings of Machine Learning Research, pages 370–378, Cadiz, Spain, 09–11 May 2016. PMLR.

[35] Wesley J. Maddox, Timur Garipov, Pavel Izmailov, Dmitry Vetrov, and Andrew Gordon Wilson. A simple baseline for Bayesian uncertainty in deep learning. Curran Associates Inc., Red Hook, NY, USA, 2019.

[36] Christopher Bülte, Philipp Scholl, and Gitta Kutyniok. Probabilistic predictions with fourier neural operators. In NeurIPS 2024 Workshop on Bayesian Decision-making and Uncertainty, 2024.

[37] Christopher Bülte, Philipp Scholl, and Gitta Kutyniok. Probabilistic neural operators for functional uncertainty quantification. Transactions on Machine Learning Research, 2025.

[38] Jeremiah Zhe Liu, Shreyas Padhy, Jie Ren, Zi Lin, Yeming Wen, Ghassen Jerfel, Zachary Nado, Jasper Snoek, Dustin Tran, and Balaji Lakshminarayanan. A simple approach to improve single-model deep uncertainty via distance-awareness. Journal of Machine Learning Research, 24(42):1–63, 2023.

[39] David J. C. MacKay. Bayesian interpolation. Neural Computation, 4(3):415–447, 05 1992.

[40] Hippolyt Ritter, Aleksandar Botev, and David Barber. A scalable laplace approximation for neural networks. In International Conference on Learning Representations, 2018.

[41] Emilia Magnani, Nicholas Krämer, Runa Eschenhagen, Lorenzo Rosasco, and Philipp Hennig. Approximate bayesian neural operators: Uncertainty quantification for parametric pdes. CoRR, abs/2208.01565, 2022.

[42] Tobias Weber, Emilia Magnani, Marvin Pförtner, and Philipp Hennig. Uncertainty quantification for fourier neural operators. In ICLR 2024 Workshop on AI4DifferentialEquations In Science, 2024.

[43] Felix Jimenez and Matthias Katzfuss. Vecchia gaussian process ensembles on internal representations of deep neural networks. In Yingzhen Li, Stephan Mandt, Shipra Agrawal, and Emtiyaz Khan, editors, Proceedings of The 28th International Conference on Artificial Intelligence and Statistics, volume 258 of Proceedings of Machine Learning Research, pages 3403–3411. PMLR, 03–05 May 2025.

[44] Marc C. Kennedy and Anthony O’Hagan. Bayesian calibration of computer models. Journal of the Royal Statistical Society Series B: Statistical Methodology, 63(3):425–464, 01 2002.

[45] Dave Higdon, Marc Kennedy, James C. Cavendish, John A. Cafeo, and Robert D. Ryne. Combining field data and computer simulations for calibration and prediction. SIAM Journal on Scientific Computing, 26(2):448–466, 2004.

[46] J Loeppky, Derek Bingham, and W Welch. Computer model calibration or tuning in practice. Technometrics, submitted for publication, 2006.

[47] Nasim Rahaman, Aristide Baratin, Devansh Arpit, Felix Draxler, Min Lin, Fred Hamprecht, Yoshua Bengio, and Aaron Courville. On the spectral bias of neural networks. In Kamalika Chaudhuri and Ruslan Salakhutdinov, editors, Proceedings of the 36th International Conference on Machine Learning, volume 97 of Proceedings of Machine Learning Research, pages 5301–5310. PMLR, 09–15 Jun 2019.

[48] Oscar Skean, Md Rifat Arefin, Dan Zhao, Niket Nikul Patel, Jalal Naghiyev, Yann LeCun, and Ravid Shwartz-Ziv. Layer by layer: Uncovering hidden representations in language models. In Forty-second International Conference on Machine Learning, 2025.

[49] Laurens van der Maaten and Geoffrey Hinton. Visualizing data using t-sne. Journal of Machine Learning Research, 9(86):2579–2605, 2008.

[50] Michail Spitieris and Ingelin Steinsland. Bayesian calibration of imperfect computer models using physics-informed priors. Journal of Machine Learning Research, 24(108):1–39, 2023.

[51] Yanshuai Cao and David J. Fleet. Generalized product of experts for automatic and principled fusion of gaussian process predictions, 2015.

[52] Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey E. Hinton. Similarity of neural network representations revisited. CoRR, abs/1905.00414, 2019.

[53] B. MacDonald, P. Ranjan, and H. Chipman. Gpfit: An r package for fitting a gaussian process model to deterministic simulator outputs. Journal of Statistical Software, 64(12):1–23, 2015.

[54] Amin Yousefpour, Zahra Zanjani Foumani, Mehdi Shishehbor, Carlos Mora, and Ramin Bostanabad. Gp+: A python library for kernel-based learning via gaussian processes. Advances in Engineering Software, 195:103686, 2024.

[55] Hao Chen, Lili Zheng, Raed Al Kontar, and Garvesh Raskutti. Gaussian process parameter estimation using mini-batch stochastic gradient descent: Convergence guarantees and empirical benefits. Journal of Machine Learning Research, 23(227):1–59, 2022.

[56] Xianjin Yang and Houman Owhadi. A mini-batch method for solving nonlinear pdes with gaussian processes, 2024.

[57] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Proceedings of the 31st International Conference on Neural Information Processing Systems, NIPS’17, page 6000–6010, Red Hook, NY, USA, 2017. Curran Associates Inc.

[58] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition, 2015.

[59] Dan Hendrycks and Kevin Gimpel. Gaussian error linear units (gelus), 2023.

[60] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization, 2019.

[61] Angel X. Chang, Thomas Funkhouser, Leonidas Guibas, Pat Hanrahan, Qixing Huang, Zimo Li, Silvio Savarese, Manolis Savva, Shuran Song, Hao Su, Jianxiong Xiao, Li Yi, and Fisher Yu. Shapenet: An information-rich 3d model repository, 2015.

[62] Nobuyuki Umetani and Bernd Bickel. Learning three-dimensional flow for interactive aerodynamic design. ACM Trans. Graph., 37(4), July 2018.

[63] Murat Seckin Ayhan and Philipp Berens. Test-time data augmentation for estimation of heteroscedastic aleatoric uncertainty in deep neural networks. In Medical Imaging with Deep Learning, 2018.

## A Operator Learning with Gaussian Processes

We adopt the functional regression perspective of [22] as opposed to the operator-valued approach of [23] (we note that neither works study the UQ properties of GPs in the context of operator learning). Specifically, instead of learning the map $\mathcal { G } ^ { \dagger }$ directly (which outputs an infinite-dimensional function), we learn the evaluation functional associated with the operator. Formally, we define a real-valued bilinear form $\tilde { \mathcal { G } } ^ { \dagger }$ acting on the input space and the dual space of the output:

$$
\tilde { \mathcal { G } } ^ { \dagger } : ( \mathcal { U } \times \mathcal { A } ) \times \mathcal { V } ^ { * } \to \mathbb { R } , \quad ( ( u , a ) , \varphi ) \mapsto \langle \varphi , \mathcal { G } ^ { \dagger } ( u , a ) \rangle _ { \mathcal { V } ^ { * } \times \mathcal { V } } ,\tag{14}
$$

where $\mathcal { V } ^ { * }$ is the dual space of $\mathcal { V }$ and $\langle \cdot , \cdot \rangle$ denotes the duality pairing. In particular, by choosing $\varphi$ to be the Dirac delta functional $\delta _ { \mathbf { x } }$ centered at $\mathbf { x } \in D _ { a }$ , the pairing recovers the pointwise evaluation of the solution field:

$$
\tilde { \mathcal { G } } ^ { \dagger } ( ( u , a ) , \delta _ { \mathbf { x } } ) = \langle \delta _ { \mathbf { x } } , v \rangle = v ( \mathbf { x } ) .\tag{15}
$$

This transformation effectively converts the operator learning problem into a scalar regression task, where the spatial coordinate x becomes an input variable. The process can be extended to vectorvalued cases by either repeating the above process or solving a multi-output regression problem.

In practice, we only have access to finite discretizations. Let $\mathcal { E } _ { u } : \mathcal { U } \rightarrow \mathbb { R } ^ { d _ { u } }$ be a bounded linear observation operator that extracts discrete $d _ { u }$ dimensional features from the continuous input function $( \mathbf { e . g . }$ , sensor measurements or nodes of a mesh in computer simulations) such that $\mathbf { \bar { u } }   =   \mathcal { E } _ { u } ( u )$ Similarly, let $\mathcal { E } _ { a } : \mathcal { A } \rightarrow \mathbb { R } ^ { d _ { a } }$ denote a discretization operator that produces the discrete $d _ { a }$ -dimensional representation of the geometry such that $\mathbf { a } = \mathcal { E } _ { a } ( a )$ . Consequently, the infinite-dimensional functional $\tilde { \mathcal { G } } ^ { \dagger }$ is approximated by a finite-dimensional surrogate:

$$
f : \mathbb { R } ^ { d _ { u } } \times \mathbb { R } ^ { d _ { a } } \times \Omega \to \mathbb { R } , \quad ( \mathbf { u } , \mathbf { a } , \mathbf { x } ) \mapsto v ( \mathbf { x } ) .\tag{3}
$$

This formulation allows us to treat the triplet $\mathbf { z } = ( \mathbf { u } , \mathbf { a } , \mathbf { x } )$ as the joint input to a regression model. By placing a GP prior over $f , \operatorname { i . e . , } f ( \mathbf { z } ) \sim \mathcal { G P } ( m ( \vec { \mathbf { z } } ) , k ( \mathbf { z } , \vec { \mathbf { z } ^ { \prime } } ) )$ , we can infer the solution value $v ( \mathbf { x } )$ at any query point x within the irregular domain $D _ { a } ,$ while naturally obtaining uncertainty estimates via the GP posterior.

## B Implementation Details of REEF-GP

This appendix details our design choices as well as training and inference algorithms that can be used to instantiate REEF-GP and reproduce our results. GitHub link will be available after review.

## B.1 Layer Selection

REEF-GP requires an augmented state ¯z that aggregates hidden features $\mathbf { h } _ { l } ( \mathbf { u } , \mathbf { a } , \mathbf { x } )$ from $L ^ { \prime }$ selected layers of a frozen base neural operator (Transolver in this case). Naively concatenating all $L = 8$ Transolver layers would produce a very high-dimensional representation that increases the costs while providing negligible gains as these representations have redundancies. Internal Transolver layers exhibit strong feature correlation so consecutive blocks contribute overlapping information, see Figure 4. We therefore select a small subset of layers that jointly span the network’s representational hierarchy: an early layer (preserving raw geometric structure), a late layer (encoding the predicted physics), and a middle layer that is maximally distinct from both. Below, we provide a heuristic for choosing the middle layer which has been used in all our studies. Unlike DVE, we observe that not all layers are needed, see ablation studies in Table 3.

**CKA-based middle layer selection.** For the middle layer, we use a centered kernel alignment (CKA) [52] criterion to identify the block whose representation is jointly most distinct from the first and last layers. We pass a batch of B samples through the frozen Transolver and extract the hidden state at each candidate layer l. Flattening across the batch and spatial dimensions yields $\mathbf { H } _ { l } \in \mathbb { R } ^ { ( B \cdot N ) \times D _ { h } }$ . We randomly subsample $P _ { s } = 5 { , } 0 0 0$ rows and center each subsampled tensor before computing CKA. For two centered matrices X and Y, linear CKA is:

$$
\operatorname { C K A } ( \mathbf { X } , \mathbf { Y } ) = \frac { \| \mathbf { Y } ^ { \top } \mathbf { X } \| _ { F } ^ { 2 } } { \| \mathbf { X } ^ { \top } \mathbf { X } \| _ { F } \cdot \| \mathbf { Y } ^ { \top } \mathbf { Y } \| _ { F } } .\tag{16}
$$

![](images/page_14_chart_0.jpg)

Figure 4: Layer-wise CKA similarity across benchmarks. For each candidate Transolver layer H<sub>l</sub>, we plot CKA similarity to the input layer $\mathbf { H } _ { 0 }$ (solid) and to the output layer $\mathbf { H } _ { L }$ (dashed) as a function of depth. Intermediate layers are jointly distinct from both endpoints and our middle-layer selection chooses the maximally distinct one.

The middle layer l∗is then chosen to minimize the combined similarity to the boundary layers:

$$
\begin{aligned} { l ^ { * } = \operatorname { a r g } \operatorname* { m i n } _ { l \in \{ 1 , \ldots , L - 1 \} } \big [ \operatorname { \mathbf { C K A } } ( \mathbf { H } _ { l } , \mathbf { H } _ { 0 } ) + \operatorname { \mathbf { C K A } } ( \mathbf { H } _ { l } , \mathbf { H } _ { L } ) \big ] . } \\ \end{aligned}\tag{17}
$$

This procedure runs once per dataset and seed, takes negligible time relative to GP training, and selects three layers in total: $\{ \vec { L _ { 0 } , l ^ { * } } , L _ { \mathrm { l a s t } } \}$ . Their outputs are concatenated along the feature dimension to form $\mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } )$ . Hidden dimensions vary per dataset (Table 8), so the resulting augmented state has dimension $3 D _ { h }$

## B.2 Deep Kernel Design

The GP prior on f in Equation 3 has a deep kernel that operates on three input types (spatial coordinates x, discretized input function u, and the selected embeddings h from Transolver).

**Latent feature projection.** We project the high-dimensional augmented state h through a learned MLP $\rho : \mathbb { R } ^ { 3 D _ { h } } \xrightarrow { \mathbf { r } } \mathring { \mathbb { R } } ^ { D _ { l } }$ that mixes the three layers and projects them into a compact latent space for the kernel. The network consists of two spectrally normalized linear layers with a ReLU activation:

$$
\rho ( \mathbf { h } ) = W _ { 2 } \cdot \operatorname { \mathsf { R e L U } } ( W _ { 1 } \mathbf { h } )\tag{18}
$$

Spectral normalization bounds the Lipschitz constant of $\rho ,$ preventing the projection from collapsing the input geometry manifold and preserving the latent distance metric for the kernel [38].

**Kernel composition.** The composite kernel is a product of three base kernels:

$$
k _ { \phi } ( \overline { { \mathbf { z } } } , \overline { { \mathbf { z } } } ^ { \prime } ) = \sigma ^ { 2 } \cdot k _ { \mathsf { s p a c e } } ( \mathbf { x } , \mathbf { x } ^ { \prime } ) \cdot k _ { \mathsf { f u n } } ( \mathbf { u } , \mathbf { u } ^ { \prime } ) \cdot k _ { \mathsf { l a t e n t } } ( \rho ( \mathbf { h } ) , \rho ( \mathbf { h } ^ { \prime } ) ) ,\tag{19}
$$

where $\sigma ^ { 2 }$ is a learned global outputscale, $k _ { \mathrm { s p a c e } }$ acts on physical coordinates $( d = 2 \; \mathrm { o r } \; 3 ) ,   k _ { \mathrm { f u n } }$ acts on the discretized input function when present (e.g., tension traction on the top edge for Elasticity), and $k _ { \mathrm { l a t e n t } }$ acts on the projected augmented state. The function-dimension factor $k _ { \mathrm { f u n } }$ is omitted when no input function is present. We use radial basis function (RBF) with automatic relevance determination (ARD) lengthscales as the base kernel across all the datasets. Additionally, as recommended in [53, 54], change of variable is used so that the lengthscales w are all optimized in the $\log _ { 1 0 } \mathrm { { - s p a c e } }$ $\begin{array} { r } { \mathrm { e . g . , } \; k _ { \mathrm { s p a c e } } ( \mathbf { x } , \mathbf { x } ^ { \prime } ) = \exp \left( - \sum _ { r = 1 } ^ { d } 1 0 ^ { w _ { r } } ( x _ { r } - x _ { r } ^ { \prime } ) ^ { 2 } \right) } \end{array}$ . To ensure numerical stability, we restrict the search interval to $[ - 5 , 3 ]$

**Hyperprior Design.** To avoid overfitting, we place Gaussian priors on the lengthscales and logprocess variance:

$$
w _ { \mathsf { s p a c e } } \sim \mathcal { N } ( - 1 . 5 ,   0 . 5 ^ { 2 } ) ,
$$

$$
w _ { \tt f u n } \sim \mathcal { N } ( 0 . 0 ,   0 . 5 ^ { 2 } ) ,
$$

$$
w _ { \mathrm { l a t e n t } } \sim \mathcal { N } ( - 1 . 0 ,   0 . 5 ^ { 2 } ) ,
$$

$$
\operatorname { l o g } \sigma ^ { 2 } \sim \mathcal { N } ( 0 . 0 , 0 . 5 ^ { 2 } ) .
$$

These priors are fixed across all experiments. No prior is used for the parameters of $\rho ( \cdot )$

## B.3 Heteroscedastic Noise Likelihood

The structural error ε and the observational noise ϵ are functionally indistinguishable from the GP’s perspective as both contribute to the diagonal of the covariance matrix. They are jointly absorbed into a single input-dependent noise variance $\sigma _ { \psi } ^ { 2 } ( \mathbf { \bar { z } } ) + \sigma _ { n } ^ { 2 }$ parametrized by an MLP as:

$$
\sigma _ { \mathbf { \psi } } ^ { 2 } ( \mathbf { \bar { z } } ) + \sigma _ { n } ^ { 2 } = \mathrm { S o f t p l u s } \big ( g _ { \mathbf { \psi } } ( \mathbf { \bar { z } } ) \big ) + \sigma _ { \mathrm { m i n } } ^ { 2 } ,\tag{20}
$$

where $g _ { \psi }$ is a 3-layer MLP with hidden dimensions [64, 32], output dimension of 1, GELU activations, layer normalization at the input, and spectral normalization on each linear layer. We set $\sigma _ { \mathrm { m i n } } ^ { 2 } = 1 0 ^ { - 3 }$ to ensure numerical conditioning of the covariance matrix. The final linear layer’s bias is initialized $\mathrm { t o } \mathrm { ~ } { - 3 . 0 }$ so that $\sigma _ { \psi } ^ { 2 }$ starts at a small value. The MLP receives the same input representation used by the kernel $\{ \mathbf { x } , \mathbf { u } , \dot { \mathbf { h } } \}$ and it returns a diagonal noise covariance:

$$
p ( v ( \mathbf { x } ) \mid f ( \mathbf { \bar { z } } ) ) = \mathcal { N } \big ( f ( \mathbf { \bar { z } } ) , \; \sigma _ { \mathbf { \psi } } ^ { 2 } ( \mathbf { \bar { z } } ) + \sigma _ { n } ^ { 2 } \big ) .\tag{21}
$$

## B.4 Training

The full functional regression problem has $M N   \in   [ 5 \times 1 0 ^ { 5 } , 5 \times 1 0 ^ { 6 } ]$ training points across our benchmarks, making exact $\mathbf { G P } ^ { \vec { 1 } }$ training intractable. To circumvent this, we draw inspiration from Kernel Flows (KF) [27] and employ stochastic subsampling. While KF loss typically minimizes an RKHS stability metric, we directly minimize the mini-batch negative marginal log-likelihood (NLL) which, unlike KF loss, also prioritizes uncertainty calibration. Although optimizing on mini-batches yields a biased estimator of the full-data NLL, recent works have successfully leveraged random mini-batches [27, 55, 56] and our empirical studies demonstrate similar trends, see Figure 5. We train using a fixed max-iteration budget and the configurations detailed in Table 2.

Table 2: Hyperparameter configurations for our method across benchmarks. Almost the same configuration is used for all five datasets with minimal per-task tuning, demonstrating robustness across varied geometries and physical regimes.

| Hyperparameter | Elasticity | Airfoil | Pipe | ShapeNet Car | Ahmed Body |
| --- | --- | --- | --- | --- | --- |
| Latent dim D<sub>l</sub> | 64 | 64 | 64 | 64 | 64 |
| Spatial kernel k<sub>space</sub> | RBF | RBF | RBF | RBF | RBF |
| Input function kernel k<sub>fun</sub> | RBF | - | - | - | RBF |
| Latent kernel k<sub>latent</sub> | RBF | RBF | RBF | RBF | RBF |
| Subset size N<sub>s</sub> | 5,000 | 5,000 | 5,000 | 5,000 | 5,000 |
| Number of experts K | 5 | 5 | 5 | 5 | 5 |
| Eval chunk size N<sub>q</sub> | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 |
| Max iterations | 500 | 500 | 500 | 500 | 500 |
| NN learning rate η<sub>nn</sub> | 2 × 10<sup>-3</sup> | 2 × 10<sup>-3</sup> | 2 × 10<sup>-4</sup> | 2 × 10<sup>-3</sup> | 2 × 10<sup>-3</sup> |
| GP learning rate η<sub>gp</sub> | 5 × 10<sup>-2</sup> | 5 × 10<sup>-2</sup> | 1 × 10<sup>-3</sup> | 5 × 10<sup>-2</sup> | 5 × 10<sup>-2</sup> |
| Weight decay (NN) | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> |

**Numerical stability.** GP marginal likelihood and predictive computations are performed using exact Cholesky decomposition (jitter $1 0 ^ { - 6 } )$ when the kernel remains positive definite, and we fall back to conjugate gradient (CG) approximation if it becomes mildly ill-conditioned during training. With a support set of $N _ { s } = 5 0 0 0 \; \mathrm { \widetilde { p o i n t s } } ,$ Cholesky is computationally feasible $( O ( N _ { s } ^ { 3 } )$ cost). We additionally clip gradients to a maximum norm of 10 before each optimizer step.

![](images/page_16_chart_0.jpg)

![](images/page_16_chart_1.jpg)

![](images/page_16_chart_2.jpg)

![](images/page_16_chart_3.jpg)

![](images/page_16_chart_4.jpg)

Figure 5: NLL loss curves across benchmarks for five seeds. Solid lines represent the mean NLL, with shaded regions indicating one standard deviation. To prevent overfitting of the GP hyperparameters, we continuously track the validation loss and employ early stopping. The optimal stopping point, where validation loss reaches its minimum, is marked by the dotted vertical line and point in each subplot.

**Reproducibility details.** Base Transolver models are previously trained using NVIDIA A100 GPUs (40 GB). All post-hoc UQ method fitting and inference for both our method and the baselines are performed on a single workstation equipped with an NVIDIA RTX 6000 Ada Generation GPU (48 GB). This split reflects realistic deployment: the deterministic operator is trained once leveraging HPC resources, while the post-hoc UQ component is fit and queried on a workstation. All experiments use float32 precision. Baselines for MC Dropout, PNO, Perturbation, LUNO-LA, and DVE-spatial share the same Transolver backbone described in Appendix E. Random seeds {0, 1, 2, 3, 4} are used across all experiments.

## B.5 Inference

At inference time, conditioning on the full support set of MN training points remains computationally prohibitive. We employ a uniformly weighted generalized Product of Experts (gPoE) [51]: K random support subsets of size $N _ { s }$ condition K GP experts, each producing a posterior predictive mean $\bar { \delta } _ { k } ( \bar { \mathbf { z } } _ { * } )$ and variance $\sigma _ { k } ^ { 2 } ( \mathbf { \bar { z } } _ { * } )$ at a query point $\mathbf { \bar { z } } _ { * }   =   ( \mathbf { u } _ { * } , \mathbf { x } _ { * } , \mathbf { h } ( \mathbf { u } _ { * } , \mathbf { a } _ { * } , \mathbf { x } _ { * } ) )$ . Unlike mixture aggregation, gPoE combines experts multiplicatively in precision space, yielding a closed-form Gaussian:

$$
\frac { 1 } { \sigma _ { * } ^ { 2 } ( \overline { { \mathbf { z } } } _ { * } ) } = \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \frac { 1 } { \sigma _ { k } ^ { 2 } ( \overline { { \mathbf { z } } } _ { * } ) } , \qquad \bar { \delta } _ { * } ( \overline { { \mathbf { z } } } _ { * } ) = \sigma _ { * } ^ { 2 } ( \overline { { \mathbf { z } } } _ { * } ) \cdot \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \frac { \bar { \delta } _ { k } ( \overline { { \mathbf { z } } } _ { * } ) } { \sigma _ { k } ^ { 2 } ( \overline { { \mathbf { z } } } _ { * } ) } .\tag{22}
$$

The aggregated discrepancy is added back to the frozen base operator to form the final predictive distribution:

$$
v ( \mathbf { x } _ { * } ) \sim \mathcal { N } \Big ( \mathcal { G } _ { \theta } ( \mathbf { u } _ { * } , \mathbf { a } _ { * } ) ( \mathbf { x } _ { * } ) + \bar { \delta } _ { * } ( \mathbf { \bar { z } } _ { * } ) , \; \sigma _ { * } ^ { 2 } ( \mathbf { \bar { z } } _ { * } ) \Big ) .\tag{23}
$$

This formulation bounds the test-time memory footprint strictly to $\mathcal { O } ( N _ { s } ^ { 2 } )$ per expert, circumventing the $\mathcal { O } ( ( M N ) ^ { 2 } )$ requirement of the full support set, while remaining exact within each expert’s local approximation. The GP experts use the same hyperparameters and only differ in their conditioning data.

**Memory complexity at inference.** The dominant memory cost is the $\mathcal { O } ( N _ { s } ^ { 2 } )$ kernel matrix stored once per expert (re-used across all query batches). Query points are processed in chunks of $N _ { q } =$ 10,000 to bound peak memory; this gives a worst-case per-batch peak of $\mathcal { O } ( N _ { s } \cdot N _ { q } )$ ).

## C Deformation Flow of the Geometry

In Section 3.2 we introduce a deep kernel formulation that relies on the frozen internal representations of a pretrained neural operator rather than learning a feature map from scratch. This design connects two established lines of work: deep kernel learning (DKL) [34], which composes a stationary kernel with a learned feature extractor, and KF [27], which constructs data-dependent kernels through iterative, flow-based deformations of the input space. Mechanically, REEF-GP is closest to DKL but conceptually several of our design choices are inspired by KF. The remainder of this appendix formalizes these connections and empirically analyzes the layer-wise geometry deformation of the Transolver backbone.

**Residual Networks as KF.** KF constructs a deep kernel by evaluating a base kernel $K _ { 1 }$ on a deformed input space. For two input states z and $\mathbf { z } ^ { \prime } .$ , the kernel takes the form $K ( { \bf z } , { \bf z } ^ { \prime } ) \; = \;$ $K _ { 1 } ( F _ { L } ( \mathbf { z } ) , F _ { L } \hat { ( } \mathbf { z } ^ { \prime } ) )$ where $F _ { L }$ is a flow map learned via a sequence of incremental deformations:

$$
F _ { l + 1 } ( \mathbf { z } ) = F _ { l } ( \mathbf { z } ) + \tau \thinspace G _ { l + 1 } ( F _ { l } ( \mathbf { z } ) ) ,\tag{24}
$$

with τ acting as a discrete step size and $G _ { l + 1 }$ a transformation in the span of kernel evaluations. This incremental update mirrors the residual blocks within Transolver [10] and motivates us to leverage its internal geometry-aware representations.

Transolver is built upon transformer blocks [57] with residual connections [58]. Let $\mathbf { h } _ { l }$ denote the latent state at layer l corresponding to a spatial coordinate x. The layer-wise update reads:

$$
\mathbf { h } _ { l + 1 } = \mathbf { h } _ { l } + \mathcal { F } _ { \mathsf { a t t n } } ( \mathbf { h } _ { l } ) + \mathcal { F } _ { \mathsf { M L P } } ( \mathbf { h } _ { l } + \mathcal { F } _ { \mathsf { a t t n } } ( \mathbf { h } _ { l } ) ) ,\tag{25}
$$

where $\mathcal { F } _ { \mathrm { a t m } }$ is the Physics-Attention mechanism. Structurally, Transolver executes a discrete flow mapping that deforms the original coordinate and input space $\mathcal { U } \times \mathcal { A } \times \Omega$ into a structured latent manifold. We do not claim that Transolver is a KF model (it is trained via empirical risk minimization against the PDE solution, not the KF stability loss) but the layer-wise update has the same residualflow geometry, which is what suggests that the intermediate hidden states carry useful information beyond the final embedding alone.

Figures 6 and 7 show the t-SNE representation of the internal embeddings of all the Transolver layers for two airfoil samples. The network learns to deform the geometry into latent representations that resolve the physics of the problem.

![](images/page_17_image_9.jpg)

Figure 6: Deformation flow of the geometry for an airfoil sample with shock waves above and below the airfoil. Each panel shows the two-dimensional t-SNE representations of the pointwise embeddings of the initial geometry at each of the 8 layers of the Transolver backbone. Across depth, the network progressively deforms the original geometry into a latent manifold, supporting the view that intermediate layers consistently encode geometry-aware structure.

![](images/page_18_image_0.jpg)

Figure 7: Deformation flow of the geometry for an airfoil sample with a shock wave below the airfoil. Each panel shows the two-dimensional t-SNE representations of the pointwise embeddings of the initial geometry at each of the 8 layers of the Transolver backbone.

**Relation to DKL.** Using learned internal representations inside a stationary kernel with learnable hyperparameters is essentially the same as DKL. However, two design choices distinguish REEF-GP from a standard DKL pipeline, and both follow from the post-hoc UQ goal. First, the feature extractor is not trained jointly with the GP: $\mathcal { G } _ { \theta }$ has already produced a physics-aware deformation by solving the PDE under empirical risk minimization, and we reuse that deformation rather than relearning one. The internal layers deform the geometry into a manifold where the physical dynamics are smoothly resolvable, but the resulting embeddings are not, on their own, adapted to provide UQ.

![](images/page_18_image_3.jpg)

![](images/page_18_image_4.jpg)

![](images/page_18_image_5.jpg)

![](images/page_18_image_6.jpg)

![](images/page_18_image_7.jpg)

![](images/page_18_image_8.jpg)

![](images/page_18_image_9.jpg)

![](images/page_18_image_10.jpg)

Figure 8: Feature map from Transolver embeddings to the GP kernel space. Top: airfoil sample with shock waves at both upper and lower surfaces. Bottom: airfoil sample with shock wave at the lower surface. The first three columns show t-SNE projections of the three CKA-selected Transolver layers used to construct the augmented state $\mathbf { h } ( \mathbf { u } , \mathbf { a } , \mathbf { x } )$ ; the rightmost column shows the embedding after the spectral-normalized projection $\rho ( \cdot )$ used inside the kernel. The GP kernel space tears precisely at the shock wave region, indicating that the projection reshapes the operator’s latent geometry into a metric space where uncertainty can localize around physically meaningful error regions.

Second, scaling DKL to operator learning datasets $( M N \sim 1 0 ^ { 6 } )$ typically relies on sparse approximations such as inducing points [32, 33], which impose a low-rank covariance structure that can constrain calibration in ways that are difficult to control without additional regularization. We take a different route, again inspired by KF: rather than committing to a fixed low-rank structure, we condition on random subsets of the training data at every step (Appendix B.4). KF itself was designed for interpolation and explicitly discards UQ information, so we keep its stochastic-subset philosophy while replacing the RKHS-stability loss with a mini-batch negative log marginal likelihood that retains the calibration signal.

**Adapting the Flow for UQ.** The Transolver embeddings are shaped by predictive accuracy, not by the geometry a stationary kernel would prefer for UQ. We therefore need to compress them into a new latent space whose role is to calibrate uncertainty rather than to relearn the flow. Figure 8 illustrates the mechanism. Through the layer selection algorithm we choose three internal representations that are maximally distinct, project them through a spectral-normalized MLP, and use the resulting embedding to augment the input features before feeding them to the stationary kernel. The projection yields a geometry-aware embedding suited for UQ: as seen in Figure 8, the representation tears off at the shock wave regions, bringing some interpretability to the metric space used to quantify uncertainty.

## D Ablation Studies

We use the Airfoil benchmark for the ablation studies. This dataset is sufficiently challenging to surface meaningful differences between design choices, while remaining feasible to retrain across many configurations. The training details and hardware used are described in Appendix B.4.

## D.1 Layer Selection

We compare four strategies for constructing the augmented state h: (i) using only the input layer $L _ { 0 } ,$ (ii) only the output layer $L _ { \mathrm { l a s t } } ,$ (iii) concatenating the full stack of all layers, and (iv) our default CKA-based selection of three layers $\{ L _ { 0 } , l ^ { * } , \bar { L } _ { \mathrm { l a s t } } \}$ . Results are reported in Table 3 and visualized in Figure 9. Single-layer variants $( L _ { 0 }$ $L _ { \mathrm { l a s t } }$ alone) underperform across all probabilistic metrics, with $L _ { 0 }$ alone being the weakest. Our CKA-selected three-layer combination is statistically indistinguishable from concatenating the full stack (overlapping error bars on every metric), at lower memory and compute cost.

## D.2 Number of Training Samples

We jointly vary the number of training samples used to train the base Transolver and learn the GP discrepancy model. The test set is held fixed across all configurations. As the operator is trained on more data, its predictions become more accurate, leaving smaller residuals for the GP to model.

Table 3: Layer selection ablation. Effect of the layer set used to construct the augmented state h. Lower is better (↓). $L _ { 0 }$ uses only the input layer; $L _ { \mathrm { l a s t } }$ only the output; All layers concatenates the entire stack; REEF-GP selects $\{ L _ { 0 } , \vec { l ^ { * } } , L _ { \mathrm { l a s t } } \}$ via CKA. Best per metric in bold, second best underlined.

| Method | rL2↓ | NLL↓ | CRPS↓ | NIS↓ | ES↓ |
| --- | --- | --- | --- | --- | --- |
| Airfoil (2D) | (%) |  | $( \times 1 0 ^ { - 4 } )$ | $( \times 1 0 ^ { - 3 } )$ |  |
| REEF-GP | $\mathbf { 1 . 2 4 } \pm 0 . 1 2$ | $\underline { { - 3 . 5 1 } } \pm 0 . 0 6$ 二1 | $\underline { { 3 9 . 8 0 } } \pm 2 . 3 5$ | $\underline { { 5 6 . 8 9 } } \pm 4 . 6 6$ | $\mathbf { 0 . 4 5 } \pm 0 . 0 5$ |
| $L _ { \mathrm { l a s t } } \; \mathrm { o n l y }$ | $\mathbf { 1 . 2 4 } \pm 0 . 1 2$ | $- 3 . 3 6 \pm 0 . 1 2$ | $4 0 . 2 5 \pm 2 . 4 1$ | $6 0 . 7 0 \pm 5 . 1 0$ | $\underline { { 0 . 4 6 } } \pm 0 . 0 5$ |
| L0 only | $\mathbf { 1 . 2 4 } \pm 0 . 1 2$ | $- 2 . 7 5 \pm 0 . 1 4$ | $4 0 . 8 9 \pm 2 . 4 6$ | $6 7 . 7 2 \pm 5 . 5 0$ | $\underline { { 0 . 4 6 } } \pm 0 . 0 5$ |
| All layers $( L _ { 0 } \dots L _ { \mathrm { l a s t } } )$ | $\mathbf { 1 . 2 4 } \pm 0 . 1 2$ | $- \mathbf { 3 . 5 4 } \pm 0 . 0 6$ | $\mathbf { 3 9 . 7 1 } \pm 2 . 4 0$ | $\mathbf { 5 5 . 9 9 } \pm 4 . 7 4$ | $\mathbf { 0 . 4 5 } \pm 0 . 0 5$ |

![](images/page_20_image_0.jpg)

Figure 9: Layer-selection ablation on Airfoil. Top: ground truth field, base prediction, absolute error. Bottom: predicted standard deviation under four layer-selection variants. All variants concentrate uncertainty around the shock front; the CKA-selected three-layer combination (REEF-GP) closely matches the full-stack baseline at reduced time and memory costs.

We observe that REEF-GP adapts gracefully to base operators of varying quality, recovering wellcalibrated uncertainty in both data-rich and data-poor regimes. Results are reported in Table 4 and visualized in Figure 10 and Figure 11.

Table 4: Training samples ablation on Airfoil. Effect of the number of training samples used to fit our GP discrepancy model. Lower is better (↓). Best per metric in bold, second best underlined.

| Method | rL2 ↓ | NLL ↓ | CRPS ↓ | NIS ↓ | ES ↓ |
| --- | --- | --- | --- | --- | --- |
| Airfoil (2D) | (%) |  | (×10<sup>-3</sup>) | (×10<sup>-2</sup>) |  |
| M<sub>train</sub> = 50 | 9.68 ±0.80 | 0.34 ±1.87 | 32.55 ±3.04 | 62.16 ±11.72 | 3.70 ±0.38 |
| M<sub>train</sub> = 150 | 3.92 ±1.14 | -2.17 ±0.63 | 11.22 ±2.75 | 18.45 ±5.47 | 1.49 ±0.42 |
| M<sub>train</sub> = 250 | 2.18 ±0.68 | -3.07 ±0.06 | 6.35 ±1.46 | 9.11 ±0.87 | 0.80 ±0.22 |
| M<sub>train</sub> = 500 | 1.24 ±0.12 | -3.51 ±0.06 | 3.98 ±0.24 | 5.69 ±0.47 | 0.45 ±0.05 |
| M<sub>train</sub> = 750 | 1.03 ±0.03 | -3.60 ±0.02 | 3.46 ±0.04 | 5.06 ±0.08 | 0.38 ±0.01 |

## D.3 Stochastic Training Subset Size

We ablate the per-expert support-set size $N _ { s }$ used both during stochastic training (each gradient step conditions the GP on a random size- $N _ { s }$ subset of the training residuals) and during inference (each gPoE expert is conditioned on an independent size- $N _ { s }$ subset). Larger $N _ { s }$ provides each GP with more conditioning data per step, at the cost of $\mathcal { O } ( N _ { s } ^ { 3 } )$ per Cholesky factorization. Results are reported in Table 5 and visualized in Figure 12. We observe that REEF-GP recovers the same calibration quality across two orders of magnitude in $N _ { s }$ (from 500 to 25,000). Figure 12 confirms this visually for a random test sample: the predicted uncertainty fields are nearly identical across all five subset sizes, concentrating around the shock front in every variant. Following these observations, we adopt $N _ { s } = 5 0 0 0$ as a middle-of-the-range default that balances conditioning quality against the cubic cost of Cholesky factorization.

## D.4 Number of Experts

We compare three values of K, the number of GP experts used in the $\mathrm { g P o E }$ inference scheme: $K = 1$ our default $K = 5 ,$ and $K = 1 0$ . Results on Airfoil are reported in Table 6 and visualized in Figure 13. Calibration is essentially insensitive to $K$ on this benchmark: all three settings produce statistically indistinguishable metrics.

0.03 0.05

![](images/page_21_image_1.jpg)

Base Prediction

![](images/page_21_image_3.jpg)

Base Error

![](images/page_21_image_5.jpg)

![](images/page_21_image_6.jpg)

![](images/page_21_image_7.jpg)

![](images/page_21_image_8.jpg)

![](images/page_21_image_9.jpg)

![](images/page_21_image_10.jpg)

![](images/page_21_image_11.jpg)

![](images/page_21_image_12.jpg)

![](images/page_21_image_13.jpg)

![](images/page_21_image_14.jpg)

![](images/page_21_image_15.jpg)

![](images/page_21_image_16.jpg)

![](images/page_21_image_17.jpg)

![](images/page_21_image_18.jpg)

![](images/page_21_image_19.jpg)

![](images/page_21_image_20.jpg)

![](images/page_21_image_21.jpg)

![](images/page_21_image_22.jpg)

Figure 10: Training samples ablation on Airfoil. Each row corresponds to a different training-set size $M _ { \mathrm { t r a i n } } ,$ applied jointly to the base Transolver and the GP discrepancy model. Columns: ground truth field, base prediction, absolute error of the base prediction, and predicted standard deviation. As $M _ { \mathrm { t r a i n } }$ decreases, the base operator’s error grows; REEF-GP correctly inflates its predicted uncertainty to track this growth, with the spatial structure of the predicted standard deviation closely matching the spatial structure of the error.

![](images/page_21_chart_24.jpg)

Figure 11: Relative L2 error vs. training-set size on Airfoil. Both curves show mean across 5 seeds with shaded ±1 standard deviation. REEF-GP closely follows the base Transolver’s accuracy across two orders of magnitude in $M _ { \mathrm { t r a i n } }$ , confirming that adding GP-based uncertainty quantification does not degrade predictive performance.

Table 5: Subset-size ablation on Airfoil. Effect of the per-expert support-set size $N _ { s }$ used at inference. For the results in text we use $N _ { s }$ = 5000. Lower is better (↓).

| Method | rL2 ↓ NLL ↓ CRPS ↓ NIS ↓ ES ↓ |
| --- | --- |
| Airfoil (2D) | (%) (×10-4) (×10-3) |
| N<sub>s</sub> = 500 | 1.24 ±0.12 -3.50 ±0.08 39.91 ±2.39 57.00 ±5.53 0.45 ±0.05 |
| N<sub>s</sub> = 1000 | 1.24 ±0.12 -3.50 ±0.08 39.87 ±2.41 56.81 ±5.92 0.45 ±0.05 |
| N<sub>s</sub> = 5000 | 1.24 ±0.12 -3.51 ±0.06 39.80 ±2.35 56.89 ±4.66 0.45 ±0.05 |
| N<sub>s</sub> = 10000 | 1.24 ±0.12 -3.51 ±0.06 39.80 ±2.36 56.94 ±4.64 0.45 ±0.05 |
| N<sub>s</sub> = 25000 | 1.24 ±0.12 -3.51 ±0.06 39.80 ±2.38 57.30 ±4.68 0.45 ±0.05 |

![](images/page_22_image_2.jpg)

![](images/page_22_image_3.jpg)

Figure 12: Subset-size ablation on Airfoil. Top: ground truth field, base prediction, absolute error. Bottom: predicted standard deviation under five subset sizes $N _ { s } .$ All variants concentrate uncertainty around the shock front.

## D.5 Heteroscedastic vs. Homoscedastic Noise

We compare our heteroscedastic noise model $\sigma _ { \psi } ^ { 2 } ( \mathbf { \bar { z } } )$ , which is input-dependent and parameterized by an MLP, against a homoscedastic baseline that fits a single scalar noise variance. Results are reported in Table 7 and visualized in Figure 14. The two noise models yield comparable aggregate metrics, with overlapping error bars on every probabilistic score. The qualitative difference is spatial: both models concentrate uncertainty around the shock front, but the heteroscedastic model produces a sharper, higher-magnitude uncertainty signal localized to the error region, while the homoscedastic model assigns non-negligible uncertainty across regions where the operator’s error is small, with a compressed numerical range overall. We adopt the heteroscedastic model as our default as it provides more structurally meaningful uncertainties.

Table 6: Number of gPoE experts ablation on Airfoil. Effect of the number of GP experts K used in the generalized Product of Experts inference scheme. Lower is better (↓).

| Method | rL2 ↓ NLL ↓ CRPS ↓ NIS ↓ ES ↓ |
| --- | --- |
| Airfoil (2D) | (%) (×10-4) (×10-3) |
| K = 1 | 1.24 ±0.12 -3.51 ±0.06 39.82 ±2.36 56.90 ±4.65 0.45 ±0.05 |
| K = 5 | 1.24 ±0.12 -3.51 ±0.06 39.80 ±2.35 56.89 ±4.66 0.45 ±0.05 |
| K = 10 | 1.24 ±0.12 -3.51 ±0.06 39.80 ±2.35 56.89 ±4.66 0.45 ±0.05 |

![](images/page_23_image_0.jpg)

![](images/page_23_image_1.jpg)

![](images/page_23_image_2.jpg)

![](images/page_23_image_3.jpg)

![](images/page_23_image_4.jpg)

![](images/page_23_image_5.jpg)

Figure 13: Number of gPoE experts ablation on Airfoil. Top: ground truth field, base prediction, absolute error. Bottom: predicted standard deviation under three values of K, the number of GP experts in the gPoE inference scheme.

Table 7: Heteroscedastic vs. homoscedastic noise ablation on Airfoil. Effect of the noise model used in the GP likelihood. Heteroscedastic uses an input-dependent variance $\sigma _ { \psi } ^ { 2 } ( \bar { \bf z } )$ ; homoscedastic uses a single scalar variance.

| Method | rL2↓ | NLL↓ | CRPS↓ | NIS↓ | ES↓ |
| --- | --- | --- | --- | --- | --- |
| Airfoil (2D) | (%) |  | $( \times 1 0 ^ { - 4 } )$ | $( \times 1 0 ^ { - 3 } )$ |  |
| Heteroscedastic | $1 . 2 4 \pm 0 . 1 2$ | $- 3 . 5 1 \pm 0 . 0 6$ | $3 9 . 8 0 \pm 2 . 3 5$ | $5 6 . 8 9 \pm 4 . 6 6$ | $0 . 4 5 \pm 0 . 0 5$ |
| Homoscedastic | $1 . 2 4 \pm 0 . 1 2$ | $- 3 . 4 1 \pm 0 . 1 4$ | $3 8 . 8 2 \pm 2 . 6 6$ | $5 8 . 8 4 \pm 5 . 8 4$ | $0 . 4 5 \pm 0 . 0 5$ |

![](images/page_23_image_9.jpg)

![](images/page_23_image_10.jpg)

![](images/page_23_image_11.jpg)

![](images/page_23_image_12.jpg)

![](images/page_23_image_13.jpg)

Figure 14: Heteroscedastic vs. homoscedastic noise ablation on Airfoil. Top: ground truth, base prediction, absolute error. Bottom: predicted standard deviation under each noise model. The heteroscedastic model concentrates uncertainty around the shock front where the operator’s error is largest.

## E Base Neural Operator Configuration

To ensure a rigorous evaluation of our post-hoc UQ framework, we train a deterministic Transolver [10] model as required for each of the benchmark tasks and baseline configurations. The architecture is configured based on the original setup to achieve near state-of-the-art predictive accuracy.

**Transolver.** The model architecture consists of a sequence of tranformer blocks that rely on a Physics-Attention mechanism that adaptively groups the discretized spatial domain into learnable slices. Table 8 details the specific configurations used for the evaluated benchmarks. Across all tasks, we use the GELU [59] activation function and optimize the network using AdamW [60]. The learning rate is decayed using a OneCycle learning rate scheduler to ensure stable convergence. We use the relative $L ^ { 2 }$ error as the loss function. All models are trained for a fixed number of epochs, with results averaged over five random seeds to ensure statistical robustness.

Table 8: Architecture and hyperparameter configurations. The base Transolver slightly varies across the benchmarks.

| Hyperparameter | Elasticity | Airfoil | Pipe | ShapeNet Car | Ahmed Body |
| --- | --- | --- | --- | --- | --- |
| Hidden channels (D<sub>h</sub>) | 128 | 128 | 128 | 256 | 256 |
| Transformer layers (L) | 8 | 8 | 8 | 8 | 8 |
| Physics slices (S) | 64 | 64 | 64 | 32 | 32 |
| Attention heads (H) | 8 | 8 | 8 | 8 | 8 |
| Epochs | 500 | 500 | 500 | 500 | 500 |
| Batch size | 1 | 4 | 4 | 1 | 1 |
| Initial learning rate | 1 × 10<sup>-3</sup> | 1 × 10<sup>-3</sup> | 1 × 10<sup>-3</sup> | 1 × 10<sup>-3</sup> | 1 × 10<sup>-3</sup> |
| Weight decay | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> | 1 × 10<sup>-4</sup> |

**Dataset Splits for UQ Evaluation.** While standard operator learning benchmarks often assume abundant data, the value of UQ is most pronounced in data-constrained environments where the surrogate model is forced to generalize. To rigorously test the calibration of REEF-GP and the baselines under these conditions, we evaluate all main experiments using a reduced data split. Table 9 shows the data splits for each dataset.

Table 9: Dataset splits. The number of samples slightly varies across the five benchmarks.

|  | Elasticity | Airfoil | Pipe | ShapeNet Car | Ahmed Body |
| --- | --- | --- | --- | --- | --- |
| Train (M<sub>train</sub>) | 500 | 500 | 500 | 500 | 400 |
| Validation (M<sub>val</sub>) | 100 | 100 | 100 | 100 | 50 |
| Test (M<sub>test</sub>) | 250 | 250 | 250 | 250 | 100 |

## F Benchmarks

We use three 2D datasets and two 3D datasets to evaluate REEF-GP against competing methods detailed in Appendix G.

**Elasticity.** This benchmark provides the stress field of an elastic material subject to a tension traction t applied on the top edge of a unit cell with an irregular shape void in the interior [9]. There are a total of M = 2000 samples. For each sample the input domain is discretized as a point cloud comprising N = 972 spatial nodes.

**Airfoil.** This benchmark provides the resulting Mach number field from a transonic flow over 2D airfoil geometries, governed by the Euler equation [9]. The spatial domain is discretized into a structured mesh around the airfoil which we fix to N = 2820 points per sample. There are a total of M = 2490 samples.

**Pipe.** This benchmark provides the fluid velocity through a pipe of changing shape [9]. The input domain is discretized via $N = 1 2 9 \times 2 7$ spatial points and there are a total of $\bar { [ M = 2 3 1 0 }$ samples.

**ShapeNet Car.** This benchmark provides the surface pressure field resulting from turbulent aerodynamic flow over diverse 3D vehicle geometries extracted from the "car" category of ShapeNet [61], governed by the Navier-Stokes equations [62]. The input domain for each vehicle surface is discretized as an unstructured point cloud, which we fix to $N = 3 5 0 0$ spatial points per sample. There are a total of $M = 8 8 9$ samples.

**Ahmed Body.** This benchmark provides vehicle aerodynamics simulations based on the Ahmedbody shapes [28]. There are a total of M = 551 shapes and we fix the spatial points to $N = 5 0 0 0$ per sample. As additional inputs we consider the inlet velocity and Reynolds number as they change across samples.

## G UQ Baselines Configuration

To assess the performance of our post-hoc UQ framework, we compare it against six established UQ methodologies. To ensure a fair and rigorous comparison, all baselines are implemented using the exact same base Transolver architecture and evaluated over the same dataset splits.

**Deep Ensembles.** We ensemble 5 independent Transolver models, each of them trained from scratch using the same hyperparameters but initialized with a different random seed. The final predictive mean and variance are computed empirically from the ensemble’s 5 distinct forward passes. While highly accurate, this method incurs a 5× multiplier in total training cost.

**Monte Carlo (MC) Dropout.** Following standard practices, dropout is injected directly into the transformer blocks. Specifically, within the Physics-Attention mechanism, dropout is applied in two distinct locations: first, directly to the attention matrix after the softmax operation (randomly dropping query-key connections prior to multiplication with the value matrix), and second, to the output of the linear projection immediately following the deslicing step, before the tensor is passed to subsequent network components. We use a standard dropout rate of $p = 0 . 1$ . At inference time, dropout is kept active, and we draw 50 stochastic forward passes to compute the predictive mean and variance.

**Probabilistic Neural Operator (PNO).** PNO [37] extends the MC Dropout approach by optimizing the network directly for probabilistic evaluation during training. Using Transolver as the base architecture with the identical dropout locations described above, we implement PNO by modifying the training objective. Instead of the deterministic relative $L ^ { 2 }$ error, PNO minimizes the empirical Energy Score (ES) defined in Equation 30 on the training set. To balance computational feasibility with stable training, we use $K \stackrel { \cdot } { = } 5$ forward passes during training, and $K \stackrel { \triangledown } { = } 5 0$ forward passes during evaluation.

**Function-Valued Laplace Approximation (LUNO-LA).** We implement a last-layer Laplace approximation derived from the LUNO framework [20] using the laplace-torch library [19]. LUNO leverages the concept of currying to translate weight-space uncertainty into a continuous, function-valued Gaussian Process over the spatial domain. Because Transolver relies on standard pointwise linear projections in its final layers (rather than complex spectral convolutions), the network mapping is inherently linear with respect to the last layer’s weights. Thus, applying a Laplace approximation to the final layer natively yields the exact LUNO covariance kernel $\dot { \left[ \right.} k ( x , \dot { x ^ { \prime } } )  \left. = \right.$ $\mathbf { h } ( x ) ^ { \top } \Sigma \mathbf { h } ( x ^ { \prime } )$ , where h(x) are the spatially-aligned Transolver features and Σ is the weight posterior covariance computed using a full Hessian structure. In our experiments we find that utilizing all spatial points makes covariance construction and inversion memory-prohibitive and unstable, preventing convergence to a robust solution. To overcome this bottleneck and ensure well-conditioned covariance inversion, we uniformly subsample a maximum of 50k spatial points across the dataset during optimization. The prior precision of the Laplace approximation is optimized via grid search on a validation set.

**Input Perturbation.** Drawing on test-time data augmentation [63] and initial-condition perturbation [1], we derive predictive uncertainty from a fully trained, deterministic Transolver model’s sensitivity to input variations. At inference time, we inject independent and identically distributed (i.i.d.) Gaussian noise $( \sigma _ { n } = 1 0 ^ { - 2 } )$ directly into the input tensors. For each test sample, we execute 50 independent forward passes, sampling a new noise mask for the inputs prior to each pass. The final predictive mean and variance are computed empirically across these 50 stochastic forward passes.

**Deep Vecchia Ensemble (DVE-spatial).** We adapt the Deep Vecchia Ensemble (DVE) [43], utilizing the author’s original implementation, which constructs an ensemble of GPs over the internal hidden-layer representations of a trained neural network. The original DVE computes the nearestneighbor conditioning sets for its Vecchia approximation using distances strictly in the intermediate feature space. However, in dense spatial and operator learning tasks, geometrically neighboring points frequently exhibit nearly identical embeddings, which leads to severely ill-conditioned covariance matrices. To evaluate DVE as a viable baseline in our setting, we adapt it into DVE-spatial by concatenating the physical spatial coordinates to the intermediate embeddings prior to computing the distance metrics. Although DVE was designed for standard regression rather than operator learning and it might require further specialized modifications for this domain, it serves as a highly relevant benchmark for UQ applied directly within a network’s feature space. Because the layer-wise nearest-neighbor searches and GP inference are computationally expensive, we configure DVE-spatial to balance its cost based on its default settings. Specifically, we restrict the Vecchia nearest-neighbor conditioning set size to $m = 8$ and utilize an approximate nearest neighbor search by partitioning the feature space into 500 cells and searching across the 15 closest cells for each query.

## H Metrics

We evaluate predictive accuracy with the relative $L ^ { 2 }$ error, and probabilistic calibration with four standard scoring rules: NLL, CRPS, NIS, and ES. Throughout, $M _ { \mathrm { t e s t } }$ denotes the number of test instances; for instance $i ,   \mathbf { v } _ { i }   \in   \mathbb { R } ^ { N }$ is the ground-truth nodal solution with entries $v _ { i , j }$ , and the predictive distribution at node $j$ is Gaussian with mean $\mu _ { i , j }$ and variance $\sigma _ { i , j } ^ { 2 }$

**Relative** $L ^ { 2 }$ **Error.** Quantifies the predictive accuracy of the operator:

$$
\mathrm { r L 2 } = \frac { 1 } { M _ { \mathrm { t e s t } } } \sum _ { i = 1 } ^ { M _ { \mathrm { t e s t } } } \frac { \| \mathcal { G } ^ { \dagger } ( u _ { i } , a _ { i } ) - \mathcal { G } _ { \theta } ( \mathbf { u } _ { i } , \mathbf { a } _ { i } ) \| _ { \mathcal { V } } } { \| \mathcal { G } ^ { \dagger } ( u _ { i } , a _ { i } ) \| _ { \mathcal { V } } } ,\tag{26}
$$

where $\| \cdot \| _ { \mathcal { V } }$ is the $L ^ { 2 }$ norm over the physical domain.

**Negative Log-Likelihood (NLL).** A strictly proper scoring rule that penalizes both miscalibration and overconfidence:

$$
\mathrm { N L L } = \frac { 1 } { M _ { \mathsf { t e s t } } N } \sum _ { i = 1 } ^ { M _ { \mathsf { t e s t } } } \sum _ { j = 1 } ^ { N } \left[ \frac { 1 } { 2 } \log ( 2 \pi \sigma _ { i , j } ^ { 2 } ) + \frac { ( v _ { i , j } - \mu _ { i , j } ) ^ { 2 } } { 2 \sigma _ { i , j } ^ { 2 } } \right] .\tag{27}
$$

**Continuous Ranked Probability Score (CRPS).** A probabilistic generalization of the mean absolute error. For Gaussian predictives it admits the closed form:

$$
\operatorname { C R P S } = \frac { 1 } { M _ { \mathsf { t e s t } } N } \sum _ { i = 1 } ^ { M _ { \mathsf { t e s t } } } \sum _ { j = 1 } ^ { N } \sigma _ { i , j } \Big [ z _ { i , j } \big ( 2 \Phi ( z _ { i , j } ) - 1 \big ) + 2 \phi ( z _ { i , j } ) - \textstyle \frac { 1 } { \sqrt { \pi } } \Big ] \: ,\tag{28}
$$

with standardized error $z _ { i , j } = ( v _ { i , j } - \mu _ { i , j } ) / \sigma _ { i , j }$ , and $\Phi ,$ ϕ the standard-normal CDF and PDF.

**Negatively Oriented Interval Score (NIS).** Evaluates the quality of central prediction intervals. For confidence level $1 - \alpha$ , let $L _ { i , j }$ and $U _ { i , j }$ be the predicted lower and upper bounds at node j:

$$
\operatorname { N I S } = \frac { 1 } { M _ { \mathsf { t e s t } } N } \sum _ { i = 1 } ^ { M _ { \mathsf { t e s } } } \sum _ { j = 1 } ^ { N } \left[ ( U _ { i , j } - L _ { i , j } ) + \frac { 2 } { \alpha } ( L _ { i , j } - v _ { i , j } ) _ { + } + \frac { 2 } { \alpha } ( v _ { i , j } - U _ { i , j } ) _ { + } \right] ,\tag{29}
$$

where $( x ) _ { + } = \operatorname* { m a x } ( x , 0 )$ . The first term rewards sharpness; the latter two penalize miscoverage. We report NIS at $\alpha = 0 . 0 5$

**Energy Score (ES).** A multivariate proper scoring rule, estimated by Monte Carlo with $K = 5 0$ samples $\mathbf { v } _ { i } ^ { ( k ) }$ drawn from the predictive:

$$
\operatorname { E S } = \frac { 1 } { M _ { \mathsf { t e s t } } } \sum _ { i = 1 } ^ { M _ { \mathsf { t e s t } } } \left[ \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \| \mathbf { v } _ { i } ^ { ( k ) } - \mathbf { v } _ { i } \| _ { 2 } - \frac { 1 } { 2 K ( K - 1 ) } \sum _ { k \neq k ^ { \prime } } \| \mathbf { v } _ { i } ^ { ( k ) } - \mathbf { v } _ { i } ^ { ( k ^ { \prime } ) } \| _ { 2 } \right] .\tag{30}
$$

The first term rewards accuracy; the second penalizes overconfidence by rewarding sample diversity.

## I Additional Results

This section presents the results of REEF-GP and the UQ baselines on the remaining three benchmarks: Elasticity (2D), Pipe (2D), and Ahmed Body (3D). The quantitative results are reported in Table 10, while spatial uncertainty visualizations and compute cost trade-offs are provided in Figures 15–17 and Figure 18, respectively.

**Consistent preservation of predictive accuracy.** REEF-GP successfully preserves the predictive accuracy of the base Transolver across all three additional datasets. As shown in Table 10, the rL2 of REEF-GP matches that of the deterministic Base model perfectly. In contrast, train-time modifications such as MC Dropout, PNO, and DVE-spatial consistently suffer from degraded rL2 performance.

**Competitive probabilistic performance.** REEF-GP remains highly competitive across all probabilistic metrics. Most notably, on the complex 3D Ahmed Body dataset, REEF-GP achieves an NLL of 4.21, effectively tying with the computationally expensive Deep Ensembles (4.20) while outperforming all other post-hoc and train-time baselines. On the 2D benchmarks (Elasticity and Pipe), REEF-GP yields well-calibrated posteriors with NLL and CRPS scores closely tracking the top-performing methods.

**Spatial alignment of uncertainty.** Figures 15, 16, and 17 further confirm the spatial coherence of REEF-GP. The predicted standard deviation tracks the localized prediction errors of the base operator, although in Elasticity benchmark our REEF-GP uncertainty is quite regular across the entire domain.

**Cost-quality tradeoff.** Figure 18 compares the compute cost across all UQ methods on all available benchmarks. It confirms that REEF-GP consistently achieves a training overhead an order of magnitude lower than Deep Ensembles while remaining competitive on evaluation time and train memory. The only tradeoff is in evaluation memory, although it remains well within commodity GPU memory.

![](images/page_27_image_9.jpg)

![](images/page_27_image_10.jpg)

![](images/page_27_image_11.jpg)

![](images/page_27_image_12.jpg)

![](images/page_27_image_13.jpg)

![](images/page_27_image_14.jpg)

![](images/page_27_image_15.jpg)

![](images/page_27_image_16.jpg)

![](images/page_27_image_17.jpg)

![](images/page_27_image_18.jpg)

Figure 15: Predictive standard deviation fields on Elasticity. The rows show in order: ground truth, base prediction, base error and the standard deviation of a sample for each of the UQ baselines.

Table 10: Evaluation metrics for the three benchmarks not in the main text. Lower is better (↓). Best in bold, second best underlined. Rankings exclude Base. See Appendix H for the definition of the metrics.

| Method | rL2 ↓ | NLL ↓ | CRPS ↓ | NIS ↓ | ES ↓ |
| --- | --- | --- | --- | --- | --- |
| Elasticity (2D) | (%) |  |  |  |  |
| Base (no UQ) | 1.68 ±0.16 | - | - | - | - |
| Ensemble | 1.24 | 2.45 | 1.30 | 13.88 | 53.73 |
| MC Dropout | 1.58 ±0.12 | 19.87 ±3.22 | 2.06 ±0.14 | 59.76 ±4.89 | 97.29 ±7.60 |
| PNO | 2.39 ±0.14 | 3.08 ±0.07 | 2.65 ±0.15 | 30.58 ±2.04 | 118.18 ±7.12 |
| Perturbation | 2.17 ±0.14 | 2.85 ±0.05 | 2.43 ±0.10 | 29.13 ±0.71 | 125.12 ±4.99 |
| LUNO-LA | 1.68 ±0.16 | 2.80 ±0.36 | 1.85 ±0.18 | 25.32 ±5.82 | 87.82 ±10.50 |
| DVE-spatial | 5.25 ±0.23 | 10.48 ±0.73 | 6.36 ±0.30 | 162.11 ±10.59 | 317.43 ±15.28 |
| REEF-GP | 1.68 ±0.16 | 2.83 ±0.10 | 1.97 ±0.15 | 25.94 ±2.70 | 86.37 ±7.96 |
| Pipe (2D) | (%) |  | (×10<sup>-4</sup>) | (×10<sup>-3</sup>) | (×10<sup>-2</sup>) |
| Base (no UQ) | 0.52 ±0.02 | - | - | - | - |
| Ensemble | 0.42 | -6.32 | 2.61 | 3.68 | 3.38 |
| MC Dropout | 0.64 ±0.03 | -5.58 ±0.08 | 5.12 ±0.20 | 6.96 ±0.28 | 5.78 ±0.29 |
| PNO | 0.77 ±0.05 | -5.12 ±0.05 | 7.77 ±0.36 | 11.07 ±0.51 | 7.68 ±0.46 |
| Perturbation | 2.49 ±0.25 | -4.22 ±0.10 | 21.18 ±1.59 | 26.35 ±0.81 | 22.28 ±1.35 |
| LUNO-LA | 0.52 ±0.02 | -4.63 ±0.15 | 10.11 ±1.30 | 16.61 ±2.16 | 8.63 ±0.90 |
| DVE-spatial | 3.69 ±0.89 | 0.60 ±1.60 | 33.98 ±8.33 | 69.72 ±12.12 | 35.29 ±7.82 |
| REEF-GP | 0.52 ±0.02 | -4.73 ±0.02 | 8.19 ±0.09 | 13.85 ±0.29 | 7.21 ±0.16 |
| Ahmed Body (3D) | (%) |  |  |  | (×10<sup>3</sup>) |
| Base (no UQ) | 6.62 ±0.05 | - | - | - | - |
| Ensemble | 5.98 | 4.20 | 6.27 | 104.01 | 1.03 |
| MC Dropout | 6.94 ±0.42 | 15.10 ±5.25 | 8.96 ±1.42 | 227.43 ±37.79 | 1.34 ±0.07 |
| PNO | 11.59 ±0.94 | 8.38 ±1.68 | 15.43 ±1.63 | 244.62 ±30.07 | 1.81 ±0.15 |
| Perturbation | 7.51 ±0.14 | 6.88 ±0.80 | 8.43 ±0.11 | 144.79 ±3.94 | 1.24 ±0.02 |
| LUNO-LA | 6.62 ±0.05 | 16.95 ±10.78 | 8.07 ±0.32 | 206.69 ±50.88 | 1.34 ±0.09 |
| DVE-spatial | 13.54 ±1.59 | 7.90 ±1.72 | 17.66 ±1.52 | 400.41 ±24.53 | 2.65 ±0.24 |
| REEF-GP | 6.63 ±0.05 | 4.21 ±0.08 | 8.88 ±0.79 | 136.68 ±3.12 | 1.19 ±0.01 |

![](images/page_28_image_2.jpg)

![](images/page_28_image_3.jpg)

![](images/page_28_image_4.jpg)

![](images/page_28_image_5.jpg)

![](images/page_28_image_6.jpg)

![](images/page_28_image_7.jpg)

![](images/page_28_image_8.jpg)

![](images/page_28_image_9.jpg)

![](images/page_28_image_10.jpg)

![](images/page_28_image_11.jpg)

Figure 16: Predictive standard deviation fields on Pipe. The rows show in order: ground truth, base prediction, base error and the standard deviation of a sample for each of the UQ baselines.

![](images/page_29_chart_0.jpg)

![](images/page_29_chart_1.jpg)

![](images/page_29_chart_2.jpg)

![](images/page_29_chart_3.jpg)

![](images/page_29_chart_4.jpg)

![](images/page_29_chart_5.jpg)

![](images/page_29_chart_6.jpg)

![](images/page_29_chart_7.jpg)

![](images/page_29_chart_8.jpg)

![](images/page_29_chart_9.jpg)

Figure 17: Predictive standard deviation fields on Ahmed. The rows show in order: ground truth, base prediction, base error and the standard deviation of a sample for each of the UQ baselines.

![](images/page_29_chart_11.jpg)

![](images/page_29_chart_12.jpg)

![](images/page_29_chart_13.jpg)

![](images/page_29_chart_14.jpg)

Figure 18: Compute costs on all benchmarks: Train overhead (the additional time needed on top of a trained base operator to enable UQ), evaluation time, peak train memory, and peak evaluation memory on all benchmarks. REEF-GP maintains an excellent balance between training overhead and inference speed, while peak evaluation memory is higher.

## J Geometric OOD

**Maximum Mean Discrepancy (MMD).** Given two point clouds X and Y, each comprising P points, the squared MMD is defined as:

$$
{ M M D } ^ { 2 } ( \mathcal { X } , \mathcal { Y } ) = \frac { 1 } { P ^ { 2 } } \sum _ { i = 1 } ^ { P } \sum _ { j = 1 } ^ { P } k ( x _ { i } , x _ { j } ) + \frac { 1 } { P ^ { 2 } } \sum _ { i = 1 } ^ { P } \sum _ { j = 1 } ^ { P } k ( y _ { i } , y _ { j } ) - \frac { 2 } { P ^ { 2 } } \sum _ { i = 1 } ^ { P } \sum _ { j = 1 } ^ { P } k ( x _ { i } , y _ { j } )\tag{31}
$$

where $k ( \cdot , \cdot )$ denotes the Gaussian (Radial Basis Function) kernel, given by $\begin{array} { r l } { k ( x , y ) } & { { } = } \end{array}$ exp $\textstyle \left( - { \frac { | | x - y | | ^ { 2 } } { 2 l ^ { 2 } } } \right)$ . To appropriately scale the kernel to the data distribution, the lengthscale parameter l is determined via a median heuristic computed as the median of the pairwise $L _ { 2 }$ distances sampled from the training point clouds.

Table 11: OOD robustness across MMD-based geometric quantiles. Test samples are partitioned into four groups by MMD distance from the training distribution: Q1 (closest, in-distribution) through Q4 (furthest, most geometrically novel). For each method we report rL2 (↓) and NLL (↓); rL2 in percent. Best in bold, second best underlined.

<table><tr><td rowspan="2">Method</td><td colspan="2">Q1</td><td colspan="2">Q2</td><td colspan="2">Q3</td><td colspan="2">Q4</td></tr><tr><td>rL2 (%)</td><td>NLL</td><td>rL2 (%)</td><td>NLL</td><td>rL2 (%)</td><td>NLL</td><td>rL2 (%)</td><td>NLL</td></tr><tr><td colspan="9">Elasticity (2D)</td></tr><tr><td>Ensemble</td><td>1.08</td><td>2.59</td><td>1.09</td><td>2.23</td><td>1.35</td><td>2.43</td><td>1.42</td><td>2.56</td></tr><tr><td>MC Dropout</td><td>1.39 ±0.11</td><td> $1 9 . 0 4 \pm 3 . 4 8$ </td><td> $\underline { { 1 . 4 2 } } \pm 0 . 1 2$ </td><td> $1 9 . 6 6 \pm 3 . 3 2$ </td><td> $\underline { { 1 . 7 2 } } \pm 0 . 1 3$ </td><td> $2 0 . 0 5 \pm 2 . 9 3$ </td><td> $\underline { { 1 . 8 1 } } \pm 0 . 1 2$ </td><td>20.76 ±3.22</td></tr><tr><td>PNO</td><td>2.20 ±0.15</td><td> $2 . 9 3 \pm 0 . 0 9$ </td><td> $2 . 2 3 \pm 0 . 1 3$ </td><td>3.00 ±0.07</td><td>2.51 ±0.15</td><td>3.14 ±0.08</td><td> $2 . 6 2 \pm 0 . 1 3$ </td><td>3.25 ±0.06</td></tr><tr><td>Perturbation</td><td>1.99 ±0.13</td><td> $\underline { { 2 . 7 1 } } \pm 0 . 0 4$ </td><td> $2 . 0 1 \pm 0 . 1 4$ </td><td>2.75 ±0.04</td><td> $2 . 3 0 \pm 0 . 1 4$ </td><td> $\underline { { 2 . 9 1 } } \pm 0 . 0 7$ </td><td> $2 . 4 0 \pm 0 . 1 6$ </td><td> $3 . 0 2 \pm 0 . 0 7$ </td></tr><tr><td>LUNO-LA</td><td>1.49 ±0.15</td><td> $\mathbf { 2 . 5 9 \pm } 0 . 2 8$ </td><td> $1 . 5 2 \pm 0 . 1 6$ </td><td>2.60 ±0.30</td><td> $1 . 8 2 \pm 0 . 1 6$ </td><td> $2 . 9 3 \pm 0 . 4 1$ </td><td> $1 . 9 2 \pm 0 . 1 8$ </td><td> $3 . 0 9 \pm 0 . 4 6$ </td></tr><tr><td>DVE-spatial</td><td> $4 . 7 8 \pm 0 . 1 9$ </td><td> $9 . 6 9 \pm 0 . 5 9$ </td><td> $4 . 8 9 \pm 0 . 2 0$ </td><td>9.68 ±0.69</td><td> $5 . 4 4 \pm 0 . 2 7$ </td><td> $1 0 . 7 1 \pm 0 . 8 2$ </td><td> $5 . 8 8 \pm 0 . 2 7$ </td><td>11.88 ±0.84</td></tr><tr><td>REEF-GP</td><td>1.49 ±0.15</td><td>2.73 ±0.09</td><td>1.52 ±0.16</td><td>2.69 ±0.08</td><td>1.82 ±0.16</td><td>2.92 ±0.11</td><td>1.92 ±0.18</td><td>2.97 ±0.13</td></tr><tr><td colspan="9">Airfoil (2D)</td></tr><tr><td>Ensemble</td><td>0.85</td><td>-3.60</td><td>0.95</td><td>-3.56</td><td>1.13</td><td>-3.49</td><td>1.31</td><td>-3.19</td></tr><tr><td>MC Dropout</td><td>1.38 ±0.22</td><td> $- 3 . 4 9 \pm 0 . 1 3$ </td><td>1.40 ±0.19</td><td>-3.45 ±0.13</td><td>1.60 ±0.18</td><td>−3.36 ±0.14</td><td> $1 . 9 4 \pm 0 . 2 7$ </td><td>−3.22 ±0.20</td></tr><tr><td>PNO</td><td>2.06 ±1.40</td><td>-3.36 ±0.65</td><td>2.12 ±1.31</td><td>-3.36 ±0.63</td><td>2.39 ±1.47</td><td>-3.26 ±0.68</td><td>2.73 ±1.41</td><td>−3.13 ±0.63</td></tr><tr><td>Perturbation</td><td>3.20 ±0.19</td><td> $- 3 . 3 5 \pm 0 . 0 5$ </td><td>3.13 ±0.16</td><td>-3.36 ±0.05</td><td></td><td> $3 . 4 1 \pm 0 . 1 9 \quad - 3 . 3 1 \pm 0 . 0 5$ </td><td> $3 . 6 0 \pm 0 . 2 2$ </td><td>-3.23 ±0.06</td></tr><tr><td>LUNO-LA</td><td>1.03 ±0.10</td><td> $- 3 . 3 7 \pm 0 . 5 2$ </td><td>1.13 ±0.13</td><td>-3.28 ±0.57</td><td></td><td> $\underline{1.30} \pm 0.11 \quad -2.92 \pm 1.04$ </td><td>1.51 ±0.17</td><td>−2.68 ±1.16</td></tr><tr><td>DVE-spatial</td><td>1.88 ±0.27</td><td> $1 7 . 3 6 \pm 6 . 5 5$ </td><td>1.97 ±0.26</td><td>18.01 ±6.45</td><td>2.14 ±0.25</td><td>20.48 ±7.39</td><td>2.38 ±0.20</td><td>24.14 ±9.44</td></tr><tr><td>REEF-GP</td><td>1.03 ±0.10</td><td>−3.61 ±0.05</td><td>1.13 ±0.13</td><td>-3.56 ±0.07</td><td>1.30 ±0.11</td><td>-3.47 ±0.07</td><td>1.51 ±0.17</td><td>-3.41 ±0.07</td></tr><tr><td colspan="9">Pipe (2D)</td></tr><tr><td>Ensemble</td><td>0.38</td><td>-6.27</td><td>0.31</td><td>-6.63</td><td>0.39</td><td>-6.58</td><td>0.60</td><td>-5.80</td></tr><tr><td>MC Dropout</td><td>0.54 ±0.05</td><td>-5.59 ±0.06</td><td>0.52 ±0.04</td><td>-5.80 ±0.04</td><td>0.68 ±0.07</td><td>-5.68 ±0.11</td><td>0.84 ±0.02</td><td>-5.25 ±0.16</td></tr><tr><td>PNO</td><td>0.65 ±0.06</td><td>-5.20 ±0.04</td><td>0.63 ±0.05</td><td>-5.20 ±0.04</td><td>0.77 ±0.06</td><td>-5.15 ±0.04</td><td>1.04 ±0.07</td><td>-4.92 ±0.07</td></tr><tr><td>Perturbation</td><td>2.06 ±0.19</td><td>-4.33 ±0.08</td><td>2.48 ±0.24</td><td>-4.29 ±0.09</td><td>2.48 ±0.26</td><td>-4.22 ±0.11</td><td>2.97 ±0.30</td><td>-4.05 ±0.11</td></tr><tr><td>LUNO-LA</td><td>0.47 ±0.05</td><td>−4.69 ±0.15</td><td>0.40 ±0.03</td><td>−4.67 ±0.16</td><td>0.49 ±0.06</td><td>−4.64 ±0.16</td><td>0.72 ±0.03</td><td>−4.54 ±0.14</td></tr><tr><td>DVE-spatial</td><td>3.34 ±0.95</td><td> $0 . 1 2 \pm 1 . 0 4$ </td><td>3.73 ±0.84</td><td>0.72 ±1.77</td><td>3.55 ±0.90</td><td> $0 . 2 6 \pm 1 . 5 4$ </td><td>4.13 ±0.88</td><td>1.31 ±2.16</td></tr><tr><td>REEF-GP</td><td>0.47 ±0.05</td><td> $- 4 . 7 2 \pm 0 . 0 5$ </td><td>0.40 ±0.03</td><td>-4.85 ±0.03</td><td>0.49 ±0.06</td><td>−4.79 ±0.05</td><td>0.72 ±0.03</td><td>-4.57 ±0.03</td></tr><tr><td colspan="9">ShapeNet Car (3D)</td></tr><tr><td>Ensemble</td><td>5.81</td><td>3.13</td><td>6.84</td><td>4.26</td><td>8.55</td><td>4.48</td><td>9.77</td><td>4.81</td></tr><tr><td>MC Dropout</td><td>7.19 ±0.74</td><td>14.77 ±4.73</td><td>8.02 ±0.53</td><td>21.25 ±5.54</td><td>9.84 ±0.54</td><td>17.03 ±3.67</td><td>11.15 ±0.57</td><td>15.86 ±3.09</td></tr><tr><td>PNO</td><td>12.50 ±1.71</td><td>4.35 ±1.24</td><td>12.08 ±1.45</td><td>4.54 ±1.21</td><td>14.61 ±1.83</td><td>5.01 ±1.47</td><td>15.89 ±2.03</td><td>6.04 ±2.19</td></tr><tr><td>Perturbation</td><td>6.65 ±0.13</td><td> $6 . 6 1 \pm 0 . 6 5$ </td><td> $7 . 6 2 \pm 0 . 1 3$ </td><td>10.79 ±1.14</td><td>9.48 ±0.15</td><td>15.17 ±1.70</td><td>10.79 ±0.13</td><td>21.41 ±1.77</td></tr><tr><td>LUNO-LA</td><td>6.59 ±0.11</td><td> $1 9 . 7 9 \pm 1 3 . 4 7$ </td><td> $7 . 6 4 \pm 0 . 1 3$ </td><td>30.44 ±21.51</td><td>9.51 ±0.17</td><td>37.41 ±25.97</td><td>10.79 ±0.12</td><td>46.99 ±33.15</td></tr><tr><td>DVE-spatial</td><td>10.67 ±0.29</td><td> $8 . 2 7 \pm 1 . 9 0$ </td><td> $1 1 . 1 2 \pm 0 . 2 7$ </td><td>9.66 ±2.65</td><td>14.17 ±0.23</td><td>12.30 ±3.51</td><td>16.46 ±0.29</td><td>14.75 ±4.15</td></tr><tr><td>REEF-GP</td><td>6.47 ±0.12</td><td>2.29 ±0.02</td><td> $\underline { { 7 . 5 4 } } \pm 0 . 1 4$ </td><td>2.68 ±0.09</td><td>9.42 ±0.18</td><td>3.00 ±0.11</td><td>10.71 ±0.14</td><td>3.42 ±0.17</td></tr><tr><td colspan="9">Ahmed Body (3D)</td></tr><tr><td>Ensemble</td><td>5.16</td><td>3.90</td><td>6.35</td><td>4.77</td><td>5.83</td><td>4.03</td><td>6.60</td><td>4.09</td></tr><tr><td>MC Dropout</td><td>6.21 ±0.46</td><td>10.75 ±3.22</td><td>7.21 ±0.46</td><td>18.75 ±5.92</td><td>6.71 ±0.39</td><td>13.13 ±3.39</td><td>7.61 ±0.43</td><td>17.75 ±8.58</td></tr><tr><td>PNO</td><td>11.05 ±1.05</td><td>5.86 ±0.80</td><td>11.63 ±0.95</td><td>12.70 ±3.55</td><td>11.61 ±0.78</td><td>5.13 ±0.52</td><td>12.07 ±1.10</td><td>9.84 ±2.26</td></tr><tr><td>Perturbation</td><td>6.74 ±0.26</td><td>5.42 ±0.45</td><td>7.98 ±0.13</td><td>7.97 ±1.15</td><td>7.15 ±0.18</td><td>6.47 ±0.68</td><td>8.15 ±0.17</td><td>7.66 ±1.39</td></tr><tr><td>LUNO-LA DVE-spatial</td><td>5.74 ±0.12</td><td>10.12 ±5.77</td><td>6.94 ±0.08</td><td>26.00 ±17.84</td><td>6.48 ±0.16</td><td>9.45 ±5.13</td><td>7.33 ±0.23</td><td>22.22 ±14.74</td></tr><tr><td></td><td>13.17 ±1.52</td><td> $8 . 0 2 \pm 1 . 4 9$ </td><td> $1 3 . 9 3 \pm 1 . 6 8$ </td><td>8.93 ±2.19</td><td>13.00 ±1.48</td><td>6.14 ±1.12</td><td>14.05 ±1.69</td><td>8.50 ±2.10</td></tr><tr><td>REEF-GP</td><td>5.82 ±0.15</td><td>4.06 ±0.15</td><td> $\underline { { 6 . 9 2 } } \pm 0 . 0 9$ </td><td>4.34 ±0.08</td><td>6.49 ±0.17</td><td>4.01 ±0.16</td><td>7.29 ±0.23</td><td> $\underline { { 4 . 4 2 } } \pm 0 . 0 6$ </td></tr></table>

![](images/page_31_image_0.jpg)

Ground Truth

**OOD Evaluation Results.** Table 11 reports the quantitative performance of all baselines partitioned across the four geometric MMD quartiles. A robust UQ method should seamlessly scale its predictive uncertainty as the test geometry deviates from the training manifold, resulting in a stable NLL even as the deterministic error (rL2) naturally increases.

Across all benchmarks, REEF-GP demonstrates strong out-of-distribution stability. For instance, in the ShapeNet Car dataset, as geometries shift from Q1 (most similar to the training samples) to Q4 (most different from training samples), REEF-GP’s NLL increases only slightly and it remains the best-calibrated method in every quartile. In contrast, other post-hoc methods suffer calibration collapse under identical shifts: Perturbation’s NLL and and LUNO-LA’s NLL more than triple between Q1 and Q4, and similar trends are observed on the Ahmed Body benchmark. Furthermore, REEF-GP consistently delivers competitive metrics with deep ensembles.

**Qualitative OOD Uncertainty.** Figures 19 through 22 and Figures 23 through 26 visualize the spatial distribution of uncertainty for the 3D benchmarks as the test geometries become increasingly distinct from the training set (progressing towards Q4). REEF-GP’s predicted uncertainty remains coherent with the base model error regions over the geometry.

![](images/page_31_chart_5.jpg)

Base Prediction

![](images/page_31_chart_7.jpg)

Base Error

Ensemble

![](images/page_31_image_10.jpg)

MC Dropout

Perturbation

![](images/page_31_chart_13.jpg)

![](images/page_31_chart_14.jpg)

LUNO-LA

![](images/page_31_chart_16.jpg)

![](images/page_31_chart_17.jpg)

DVE-spatial

![](images/page_31_chart_19.jpg)

![](images/page_31_image_20.jpg)

![](images/page_31_chart_21.jpg)

Figure 19: Predictive standard deviation fields on a test Car sample from Q1.

Ground Truth

![](images/page_31_image_24.jpg)

Base Prediction

![](images/page_31_image_26.jpg)

Base Error

![](images/page_31_image_28.jpg)

Ensemble

![](images/page_31_image_30.jpg)

![](images/page_31_image_31.jpg)

![](images/page_31_image_32.jpg)

![](images/page_31_image_33.jpg)

DVE-spatial

Figure 20: Predictive standard deviation fields on a test Car sample from Q2.

MC Dropout

![](images/page_31_image_37.jpg)

![](images/page_31_chart_38.jpg)

Ground Truth

Ensemble

LUNO-LA

![](images/page_32_image_3.jpg)

Base Prediction

PNO

![](images/page_32_chart_6.jpg)

Base Error

![](images/page_32_image_8.jpg)

Ensemble

Perturbation

MC Dropout

![](images/page_32_image_12.jpg)

![](images/page_32_image_13.jpg)

LUNO-LA

![](images/page_32_chart_15.jpg)

REEF-GP

![](images/page_32_image_17.jpg)

DVE-spatial

![](images/page_32_chart_19.jpg)

![](images/page_32_image_20.jpg)

![](images/page_32_image_21.jpg)

Figure 21: Predictive standard deviation fields on a test Car sample from Q3.

Ground Truth

![](images/page_32_chart_24.jpg)

Base Prediction

![](images/page_32_chart_26.jpg)

Base Error

![](images/page_32_image_28.jpg)

Ensemble

![](images/page_32_image_30.jpg)

MC Dropout

Perturbation

![](images/page_32_image_33.jpg)

![](images/page_32_chart_34.jpg)

![](images/page_32_image_35.jpg)

![](images/page_32_image_36.jpg)

DVE-spatial

![](images/page_32_image_38.jpg)

![](images/page_32_chart_39.jpg)

Figure 22: Predictive standard deviation fields on a test Car sample from Q4.

![](images/page_32_chart_41.jpg)

![](images/page_32_chart_42.jpg)

Perturbation

![](images/page_32_chart_44.jpg)

Base Error

![](images/page_32_chart_46.jpg)

LUNO-LA

![](images/page_32_chart_48.jpg)

![](images/page_32_chart_49.jpg)

DVE-spatial

![](images/page_32_chart_51.jpg)

MC Dropout

![](images/page_32_chart_53.jpg)

![](images/page_32_image_54.jpg)

REEF-GP

Figure 23: Predictive standard deviation fields on a test Ahmed sample from Q1.

![](images/page_32_chart_57.jpg)

Ensemble

60 120

Ground Truth

![](images/page_33_image_5.jpg)

Base Prediction

![](images/page_33_image_7.jpg)

Base Error

MC Dropout

DVE-spatial

LUNO-LA

Perturbation

![](images/page_33_image_11.jpg)

![](images/page_33_image_12.jpg)

![](images/page_33_image_13.jpg)

![](images/page_33_image_14.jpg)

![](images/page_33_image_15.jpg)

![](images/page_33_chart_16.jpg)

DVE-spatial

![](images/page_33_image_18.jpg)

![](images/page_33_image_19.jpg)

Figure 24: Predictive standard deviation fields on a test Ahmed sample from Q2.

![](images/page_33_image_21.jpg)

![](images/page_33_chart_22.jpg)

Base Error

Perturbation

![](images/page_33_image_25.jpg)

![](images/page_33_chart_26.jpg)

MC Dropout

![](images/page_33_image_28.jpg)

![](images/page_33_image_29.jpg)

LUNO-LA

![](images/page_33_image_31.jpg)

![](images/page_33_image_32.jpg)

DVE-spatial

![](images/page_33_image_34.jpg)

REEF-GP

![](images/page_33_image_36.jpg)

Figure 25: Predictive standard deviation fields on a test Ahmed sample from Q3.

![](images/page_33_image_38.jpg)

Base Prediction

![](images/page_33_image_40.jpg)

![](images/page_33_image_41.jpg)

![](images/page_33_image_42.jpg)

Ensemble

![](images/page_33_image_44.jpg)

![](images/page_33_image_45.jpg)

![](images/page_33_image_46.jpg)

![](images/page_33_image_47.jpg)

MC Dropout

![](images/page_33_image_49.jpg)

Figure 26: Predictive standard deviation fields on a test Ahmed sample from Q4.

![](images/page_33_chart_51.jpg)