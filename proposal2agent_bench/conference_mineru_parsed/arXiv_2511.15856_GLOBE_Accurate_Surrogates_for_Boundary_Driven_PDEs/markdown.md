# GLOBE: Accurate Surrogates for Boundary-Driven PDEs via Domain-Inspired Architectures and Equivariance

Peter Sharpe

NVIDIA psharpe@nvidia.com

## Abstract

We introduce GLOBE, a nonlinear neural surrogate for boundary-driven, homogeneous, weakly nonlinear PDEs that draws inductive bias from boundaryelement methods and equivariant ML, representing solutions as superpositions of learnable Green’s-function-like kernels evaluated from boundary faces to targets. The architecture is translation-, rotation-, and parity-equivariant; discretizationinvariant; and units-invariant via rigorous nondimensionalization. On AirFRANS (steady incompressible RANS over NACA airfoils), a compact ∼117 k-parameter GLOBE model has lower mean-squared error than published values for the strongest reported ML surrogates on both the interpolation and low-data splits, in single-run comparisons under the released AirFRANS normalization. The model evaluates fields at arbitrary points, handles non-watertight meshes, and generalizes under Reynolds number and angle-of-attack distribution shifts. We further introduce a hierarchical Barnes-Hut acceleration that exploits the kernel’s far-field decay to reduce evaluation cost from quadratic to near-linear in the number of boundary elements, with a tunable opening angle that recovers exact dense evaluation in the zero-angle limit. Quantitative validation focuses on 2D AirFRANS; on 3D DrivAerML cars, GLOBE predicts surface and volume fields on the full meshes, and we compare it with a matched Transolver baseline. Together, these results show that boundary-element-inspired inductive biases can substantially improve the accuracy of ML surrogates for boundary-driven PDEs while scaling to large 3D meshes.

## 1 Introduction

## 1.1 Motivation: The Computational Challenge of CFD and the Need for Surrogates

Computational fluid dynamics (CFD) is essential to modern engineering, from aerospace and automotive design to energy systems and climate modeling. In aerospace and automotive applications, the engineering quantities of interest (e.g., time-averaged lift, drag, surface pressure) are typically steady-state, so flows are modeled with either the Reynolds-averaged Navier-Stokes (RANS) equations or higher-fidelity (and inherently unsteady) large-eddy simulation (LES) methods, from which a time-averaged solution is extracted. Either way, industrial simulations routinely consume days to weeks of supercomputer time. Several structural features of the underlying PDEs drive this cost. First, the PDE’s nonlinearity makes iterative methods most practical,<sup>1</sup> yet these introduce the possibility of convergence failures and unfavorable speed-stability tradeoffs. Second, the PDE’s elliptic character (discussed in Section 1.3) demands global information propagation and solution relaxation; this directly drives high computational cost, which acceleration techniques such as multigrid or tailored initialization [Sharpe et al., 2025] only partially mitigate. Third, at the high Reynolds numbers typical of industrial interest, thin boundary layers develop on no-slip walls; these high-gradient regions dominate force predictions and hence must be resolved, yet doing so requires many degrees of freedom. This expense has motivated rapid growth in machine-learning surrogate models for PDE solution operators. However, many existing ML surrogates do not structurally enforce fundamental physical requirements: they may break under coordinate transformations (lacking translation, rotation, or parity equivariance), depend on arbitrary discretization choices, lack unit consistency, or employ local receptive fields that limit generalization for elliptic PDEs. Architecturally enforcing these requirements can improve generalization beyond narrow training distributions, which is critical for industrial deployment.

## 1.2 Inspiration from Classical Boundary-Element Methods for PDEs

Advanced numerical methods for aerodynamics provide instructive architectural guidance. Integral boundary layer (IBL) methods such as XFOIL by Drela [1989] achieve 100- to 1,000-fold computational speedups over volumetric RANS by discretizing only boundaries via boundaryelement methods (BEM), exploiting the linear, homogeneous structure of potential flow. This boundary-centric formulation with global information transfer through boundary-only integrals encodes powerful inductive biases for fluid dynamics, and indeed more broadly to many PDEs as shown by Martinsson [2020]. In this work, we combine such domain-inspired architectural ideas with equivariant ML and the flexibility of learned representations. The long-term goal is to extend the accuracy and speed benefits of IBL methods to complex 3D cases where analytical IBL extensions have long remained elusive. Section E provides additional background on IBL methods and their relevance to the GLOBE architecture introduced in Section 2.

## 1.3 Design Desiderata for Physics Models

To motivate the architectural choices in this work, we identify three categories of design desiderata for physics models: (1) physical conservation laws and symmetries, namely translation-, rotation-, and parity-equivariance following from Noether’s theorem; (2) representation invariances, namely discretization-invariance (numerical consistency) and units-invariance (dimensional consistency); and (3) problem-specific constraints, such as a receptive field matching PDE information flow (global for elliptic PDEs) and explicit boundary-condition encoding. By architecturally enforcing these exact constraints rather than hoping to learn them from data, we reduce the hypothesis space to physically plausible functions, improving data efficiency and out-of-distribution generalization. A comprehensive discussion with detailed justifications and architectural implications is provided in Section A.

## 1.4 Related Work: ML Surrogate Models for PDEs

ML surrogate approaches differ in their tradeoffs between unstructured-mesh handling, discretization invariance, and geometric symmetries (see Section B for a structured comparison). CNNs need structured grids; GNNs handle irregular domains but lack discretization-invariance and require many layers for global coupling on elliptic PDEs; neural operators achieve discretization invariance but often still use localized kernels; neural fields [Serrano et al., 2023, Catalani et al., 2025b] evaluate at arbitrary points but typically compress boundary and problem information into fixed-size global latents. Closer to GLOBE are neural surrogates that use boundary integral or Green’s-function structure: BI-GreenNet [Lin et al., 2023], BENO [Wang et al., 2024], Neural Green’s Functions [Yoo et al., 2025], BINO [Wu et al., 2026], PIBNet [Marsal and Chaillat, 2025], BI-DeepONet [Meng et al., 2024], and Neural FMM [Fognini et al., 2025]. Separately, equivariance-aware PDE surrogates include Lie-symmetry data augmentation [Brandstetter et al., 2022], G-FNO [Helwig et al., 2023], and the synergistic geometric/physical-constraint work of Huang and Greenberg [2025]. GLOBE differs by simultaneously enforcing Euclidean equivariance (translation, rotation, parity), unitsinvariance, and discretization-invariance as structural constraints, while learning kernels end-to-end without analytical fundamental solutions or eigendecompositions, and by maintaining geometryattached per-face latents rather than a single global latent representation. Section B provides a detailed comparison.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Referring to outer-loop iterations for PDE linearization, which wrap any inner-loop iterations that are used to solve the linearized system itself.</span></small>

## 1.5 Contributions and Paper Organization

## This paper’s primary contributions are:

• A first-principles review of design desiderata for physics models, and guidance for constructing architectures that respect these (Section 1.3).

• A new domain-inspired ML architecture for boundary-driven PDE surrogate modeling that respects these attributes, **GLOBE** (Green’s-function-Like Operator for Boundary Element PDEs; Section 2).

• Detailed evaluation on AirFRANS (2D RANS over NACA airfoils): comprehensive accuracy comparisons against state-of-the-art surrogates on the official Full and Scarce splits, plus Reynolds and angle-of-attack extrapolation tasks and a non-watertight-mesh robustness study (Sections 3, 4 and J).

• A 3D evaluation on DrivAerML car aerodynamics, in which surface and volume GLOBE models train on full-size cars and predict on the full meshes via the dual-tree Barnes-Hut acceleration, with integrated-drag accuracy and a comparison against a matched Transolver baseline (Sections 3.2 and M).

• A dual-tree Barnes-Hut acceleration scheme that exploits the kernel’s structurally enforced far-field decay to break the $\mathcal { O } ( N _ { s } ^ { 2 } )$ scaling barrier while recovering exact dense evaluation, and its equivariance guarantees, as $\theta \rightarrow 0$ (Section C.6).

• Ablation studies of the Padé-approximant kernel and the dual-tree Barnes-Hut acceleration on AirFRANS (Section N).

• An open-source reference implementation of both the model and case studies, released as part of NVIDIA PhysicsNeMo ([https://github.com/NVIDIA/physicsnemo](https://github.com/NVIDIA/physicsnemo), under examples/cfd/external\_aerodynamics/globe/).

## Novel technical contributions include:

• **Equivariant kernel functions** maintaining exact translation, rotation, and parity symmetries via invariant feature engineering and local basis reprojection.

• **Padé-approximant MLPs** whose bounded rational-function structure is motivated by Green’s-function behavior.

• **Multiscale kernel composition** encoding multiple characteristic length scales (viscous, geometric, and learned combinations).

• **Communication hyperlayers** that propagate boundary-condition (BC) information between partitions, replacing the traditional BEM linear solve with learned long-range message passing.

• **Rigorous nondimensionalization** throughout the data pipeline, ensuring units-invariance and physical consistency.

## 2 GLOBE Model Architecture

We now introduce **GLOBE**: Green’s-function-Like Operator for Boundary Element PDEs. The architecture synthesizes three key insights: (1) for linear homogeneous PDEs, solutions can be exactly represented as superpositions of Green’s functions; for nonlinear PDEs, learnable kernel superpositions can approximate solutions when the PDE operator is weakly nonlinear or exhibits approximately linear behavior in significant domain regions; (2) for boundary-driven problems, discretizing only boundaries (not interiors) dramatically reduces degrees of freedom while maintaining global information flow; and (3) neural networks can learn kernel shapes that generalize Green’s function concepts to settings where analytical forms are unknown or do not exist.

While the theoretical framework is general, in this work we develop and evaluate GLOBE specifically for aerodynamic flows, where the vorticity-free regions of subsonic external flows are well-approximated by linear potential flow theory (Section E). GLOBE itself is nonlinear: the linear BEM analogy provides an inductive bias rather than assuming a linear RANS operator, and only the final aggregation over sources is linear. More broadly, the architecture targets PDEs with the following characteristics:

• **Homogeneous governing equations:** no spatially varying forcing terms or material properties

• **Boundary-driven physics and focus:** quantities of interest are primarily driven by and/or measured at boundaries (e.g., boundary layers, stress concentrations)

• **Elliptic or mixed character:** requiring global information propagation for a solver to be well-posed

• **Weak or regional nonlinearity:** PDEs where the governing operator is linear or exhibits approximately linear behavior in significant portions of the domain

• **Multiscale structure:** PDEs exhibiting diverse phenomena at multiple characteristic length scales

This profile encompasses several important problem classes in computational engineering. Our quantitative validation here focuses on 2D external aerodynamics (AirFRANS), together with a 3D evaluation on DrivAerML. While the same architectural principles apply to other boundary-driven elliptic problems (e.g., static structural analysis, heat conduction, and electrostatics), evaluating them in those domains remains future work.

GLOBE maps from boundary meshes (partitioned by boundary condition type), global parameters, and reference length scales to scalar and vector fields at arbitrary query points (see Section D for a diagram). While similar to neural-field architectures, GLOBE differs by maintaining per-face latents rather than compressing to a global vector, enabling Euclidean equivariance and avoiding global bottlenecks. More generally, GLOBE has more in common with boundary-element-method solvers than existing ML surrogates, drawing heavy inspiration from aerodynamic panel methods (a classical 2D/3D potential-flow technique that discretizes only the body surface) and integral boundary layer methods [Katz and Plotkin, 2004, Drela, 1989, 2013a].

## 2.1 Architecture Overview

GLOBE predicts fields on arbitrary query points in space, given one or more boundary meshes partitioned by BC type. The architecture is organized in three levels, from bottom to top:

• At the lowest level, the centroid of each face of a boundary mesh acts as a source point that influences every target point in an all-to-all manner via a learned **kernel function** K. This kernel is shared across all faces. The model’s physical symmetries and invariances are enforced within this kernel, described in Section 2.2.

• At the middle level, GLOBE implements a **multiscale composition** of multiple kernel functions, whose influences are linearly superimposed. Each individual kernel is still shared across boundary faces, and is associated with a different reference length scale $\ell _ { i }$ . These length scales are derived from combinations of dimensional constants within the PDE governing equations, and should be given as model inputs. This multiscale composition is described in Section 2.3.

• At the top level, GLOBE implements a stack of **communication hyperlayers**, which is a sequence of these multiscale kernel compositions. These hyperlayers pass latent scalar and vector fields from all boundaries to all other boundaries, prior to the final evaluation at user-chosen query points. These hyperlayers are also used to compute the **source strength** values associated with each face, which are used to linearly weight the contributions of each source face to each target point in the subsequent hyperlayer. This is described in Section 2.4.

![](images/page_4_image_0.jpg)

Figure 1: GLOBE architecture. The model operates at three hierarchical levels. Top: Communication hyperlayers propagate latent information between boundary partitions before final evaluation. Middle: Each hyperlayer contains multiscale kernels operating at different reference length scales, with outputs summed. Bottom: Individual kernels evaluate all-to-all source-to-target influences through invariant feature engineering, Padé-approximant networks, far-field decay envelopes, and equivariant vector reprojection, then aggregate over sources weighted by strengths and face areas.

Figure 1 depicts the overall architecture. Boundary meshes are merged by BC type; within each hyperlayer, the kernel is evaluated from every source BC to targets taken from either (a) other boundary face centers (to propagate latent variables) or (b) user query points (final layer). Outputs across source BC types are summed. After the final prediction, a learnable calibration (affine for scalar fields, linear for vector fields<sup>2</sup>) is applied.

**Mathematical properties.** The architecture satisfies the design desiderata of Section 1.3: translation-, rotation-, and parity-equivariance through relative positions and local reprojection onto carefully constructed vector bases; discretization-invariance via area-weighted boundary integrals; and units-invariance through rigorous nondimensionalization. More detailed discussion of these properties is provided in Section H. Additionally, GLOBE’s all-to-all boundary-to-target evaluation (Equation (1)) provides a true global receptive field: every query point receives information from every boundary face, directly fulfilling elliptic PDE requirements. For parabolic and hyperbolic PDEs, global receptive fields remain beneficial (allowing the model to learn long-range couplings if present) without imposing structural limitations. Communication hyperlayers (Section 2.4)

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>Required to preserve rotation-equivariance.</span></small>

further enable boundary-to-boundary information exchange, mediating the kind of global boundary coupling that traditional boundary-element methods achieve through dense linear solves.

## 2.2 Kernel Functions

A GLOBE model represents PDE solutions as superpositions of learnable kernel functions $\kappa ,$ inspired by Green’s functions. Each kernel computes influence values from source boundary faces to target points. Visual illustrations are provided in Section F; detailed mathematical formulations are in Section C. The kernel evaluation proceeds through the following steps:

1. **Inputs.** Gather scalars $\xi$ and vectors V for each source-target pair, including the nondimensionalized relative position $\boldsymbol { r } _ { t s } = ( \boldsymbol { x } _ { t } - \boldsymbol { x } _ { s } ) / \ell$ and source normal $\hat { \boldsymbol { n } } _ { s }$ . Using only relative positions ensures translation-equivariance.

2. **Invariant feature engineering** (Section C.1). Transform vectors into rotationally invariant scalars using smoothlog(kv<sub>i</sub>k) and magnitude-weighted Legendre polynomial features on pairwise angles, preserving $C ^ { \infty }$ continuity. Here, smoothlog ${ \bar { ( } } x { \bar { ) } }   =   { \bar { ( } } 1   -   e ^ { - x } { \bar { ) } }   \cdot   \ln ( 1   +   x )$ is a smooth nonlinear compression that preserves $C ^ { \infty }$ continuity at zero.

3. **Padé-approximant MLP processing** (Section C.2). Process invariant features through a rational-function-structured network of the form sgn $\dot { \left( \phi _ { n } \right) } \left| \phi _ { n } \right| ^ { N } / ( 1 + | \phi _ { d } | ^ { D } )$ , where $\phi _ { n } , \phi _ { d }$ are independent MLPs (Equation (5)). This rational form is motivated by Green’s-function structure, and the denominator ensures bounded Lipschitz constants; the algebraic far-field decay itself is imposed by the envelope of the next step, not by the Padé form.

4. **Far-field decay constraint** (Section C.3). Scale outputs by a Lamb-Oseen-inspired envelope (Equation (6)) that drives self-influence to zero at $\boldsymbol { r } = \mathbf { 0 }$ and enforces $\sim 1 / r ^ { d - 1 }$ decay at large distances, with $d   \in   \{ 2 , 3 \}$ . This enables stable spatial extrapolation and justifies the far-field cluster approximation used in Section C.6.

5. **Vector reprojection** (Section C.4). Reconstruct physical vector outputs by projecting latent channels onto local basis vectors derived from input directions, restoring rotational equivariance.

6. **Aggregation over sources.** Sum contributions from all $N _ { s }$ source faces, weighted by source strengths $w _ { s }$ and face areas $a _ { s } ;$

$$
\mathcal { K } _ { t }   =   \sum _ { s = 1 } ^ { N _ { s } } w _ { s }   a _ { s }   \mathcal { K } _ { t s } .\tag{1}
$$

Area weighting ensures discretization-invariance as the boundary mesh is refined (converging to a boundary integral).

## 2.3 Multiscale Kernel Functions

Many physical systems exhibit multiple characteristic lengths. In GLOBE, each user-provided reference length $\ell _ { i }$ defines a parallel kernel branch $\mathcal { K } ^ { ( i ) }$ that shares the kernel architecture of Section $2 . 2$ and its inputs but has independent learnable parameters and an effective reference length $\ell _ { i } ^ { \mathrm { e f f } } = \ell _ { i }   \exp ( \alpha _ { i } )$ , where $\alpha _ { i }$ is a learned scalar. Because the relative position feature is normalized by $\ell _ { i } ^ { \mathrm { e f f } }$ , each branch effectively “zooms” the same geometric interaction to a different scale. The branches’ outputs are linearly superposed (Equation (8)), extending Equation (1) to a multiscale kernel that respects discretization-invariance and units-invariance. To expose scale relationships to the network, every pair $( \ell _ { i } , \ell _ { j } )$ contributes a unitless feature ln $( \ell _ { i } / \ell _ { j } )$ appended to the global scalar input. (Encoding individual length values directly would break units-invariance.) This introduces an inductive bias toward scale similarity: the network behaves equivariantly under absolute scale changes so long as all nondimensional parameters $( \mathbf { e . g . }$ ., Reynolds number, Mach number) are fixed.<sup>3</sup> Detailed equations and guidance on choosing {ℓ<sub>i</sub>} for a given PDE are deferred to Section C.5.

## 2.4 Communication Hyperlayers

The top level stacks H communication hyperlayers that exchange latent information between boundary-condition (BC) partitions in an all-to-all manner before the final interior evaluation. Each hyperlayer contains one multiscale kernel per source BC type (e.g., one for all “no slip” faces, another for all “free slip” faces), enabling GLOBE to learn BC-type-specific behavior, such as boundary-layer presence or absence. The hyperlayers also produce the per-branch source strengths $w _ { s } ^ { ( k ) }$ that weight Equation (1).

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>Strictly, this scale-equivariance requires that all relevant length scales (i.e., those identified by Buckingham π analysis of the governing-equation parameters) are encoded as reference lengths.</span></small>

For each of H hyperlayers, the multiscale kernel of every source BC is evaluated at all boundary face centers (grouped by target BC), passing latent scalars and vectors plus updated source strengths to the next hyperlayer. The final hyperlayer evaluates at the user-specified query points to produce the physical output fields, followed by a learned per-field calibration (an affine transformation for scalars and a scalar multiplier for vectors, preserving rotational equivariance). The first hyperlayer initializes all source strengths to one and the per-face latent channels to empty sets. Per-hyperlayer pseudocode and notation are deferred to Section C.7.

**Inductive bias.** The hyperlayer architecture is inspired by the linear solve $A { \pmb w } = { \pmb b }$ in traditional BEM. We replace this solve with learned message passing because (a) direct solves are $\mathcal { O } ( N _ { s } ^ { 3 } )$ and iterative solves explode autodiff memory; (b) BC-residual evaluation requires symbolic PDE knowledge; and (c) hyperlayers enable direct boundary-to-boundary coupling – e.g., letting freestream information propagate directly to a body boundary without requiring high-magnitude long-range kernels. Section C.7 provides additional rationale.

**Hierarchical acceleration.** The dense $\mathcal { O } \big ( N _ { s } ^ { 2 }   +   N _ { s } N _ { t } \big )$ kernel evaluation is accelerated by a dual-tree Barnes-Hut scheme that exploits the kernel’s guaranteed far-field decay (Equation (6)). The same kernel evaluates both individual source-target pairs and cluster-centroid pairs, dropping asymptotic cost to $\mathcal { O } ( n \log n )$ in $n _ { \operatorname* { m a x } } = \operatorname* { m a x } ( \bar { N _ { s } } , \bar { N _ { t } } )$ while recovering the dense result as $\theta \rightarrow 0$ Its axis-aligned cluster bounding boxes break exact rotational equivariance at finite θ, by a small amount controlled by θ. The full algorithm, including the opening criterion, area-weighted monopole aggregates, and the target-side expansion option, is described in Section C.6.

## 3 Experiments

## 3.1 AirFRANS (2D RANS over NACA airfoils)

We evaluate GLOBE on AirFRANS [Bonnet et al., 2023], comprising 1,000 steady incompressible RANS solutions over NACA airfoils with Reynolds numbers in $[ 2 , 6 ]   \widetilde { \times   } 1 0 ^ { 6 }$ and angles of attack from $- 5 ^ { \circ }$ to $1 5 ^ { \circ }$ . We adopt the four official evaluation regimes: **Full** (800 train / 200 test, i.i.d.), **Scarce** (200 train / 200 test), **Reynolds extrapolation** (train on Re $\in   [ \dot { 3 } , 5 ] \times 1 0 ^ { 6 } )$ , and **Angle-of-attack (AoA) extrapolation** (train on $\alpha \in [ - 2 . 5 ^ { \circ } , 1 2 . 5 ^ { \circ } ] )$ .

Inputs to GLOBE consist of the airfoil boundary mesh (labeled no\_slip), the freestream direction $U _ { \infty } / | \pmb { U } _ { \infty } |$ , and reference lengths (chord $c _ { \mathrm { r e f } }$ and viscous scale $\delta _ { F S }$ , defined in Section I.1). The model predicts nondimensional velocity, pressure coefficient, total pressure coefficient, turbulent viscosity ratio, and wall-shear stress at arbitrary query points. All fields are rigorously nondimensionalized; detailed preprocessing equations and methodological choices (including exclusion of signed distance fields and treatment of redundant output channels) are provided in Section I.1. Training details and hyperparameters are in Section I.2.

## 3.2 DrivAerML: 3D Car Aerodynamics

We also apply GLOBE to DrivAerML [Ashton et al., 2024], a dataset of 3D CFD solutions over parametrically varied DrivAer cars in a wind tunnel, with ∼8.8 M surface cells and ∼150 M volume cells per car. We train on 400 cars and evaluate on 34 held-out validation cars. A surface model predicts pressure and wall-shear stress at the surface cells, and a volume model predicts velocity and pressure at the volume cells; both take the car and the wind-tunnel floor as boundaries and train on samples of 50 000 prediction points per step with the dual-tree Barnes-Hut acceleration of Section C.6. Single models reach mean relative $L _ { 2 }$ errors of 8.9% for surface pressure, 9.7% for wall-shear stress, 8.3% for velocity, and 6.7% for volume pressure, with $R ^ { 2 }   \stackrel { \mathrm { ~ \tiny ~ \bar { ~ } ~ } } { = }   0 . 9 7 6$ for the drag coefficient integrated from the predicted surface fields (Figure 2). A Transolver [Wu et al., 2024] trained and evaluated the same way reaches 4.1%, 6.2%, 5.3%, and 3.8%, with $R ^ { 2 } = 0 . 9 8 7$ (Table 12). These are single-seed validation results with checkpoints selected on the same cars; Section M adds three-seed ensembles and inference costs.

![](images/page_7_image_0.jpg)

Figure 2: GLOBE surface model on the DrivAerML validation car with the median surface-pressure error (relative $L _ { 2 }$ error 8.7% for pressure and 9.4% for wall-shear stress). Top: the boundary input is a sample of 50 000 faces of the car surface (dots), plus the floor patches (not drawn); GLOBE predicts at all 9.28 M surface faces. Bottom: pressure coefficient $C _ { p }$ and wall-shear-stress coefficient magnitude $| C _ { f } |$ from CFD (truth), GLOBE, and their difference. Truth and GLOBE share one color range per field. The largest errors are at sharp features: the wheels, the grille and front-bumper edges, and the mirrors. Figure 19 adds a rear view.

## 4 Results and Discussion

For each of the four AirFRANS tasks in Section 3.1, we train a unique GLOBE model, with full training details and hyperparameter values in Section I.2. The following sections discuss the accuracy of these models, both quantitatively and qualitatively.

## 4.1 Error Metrics

**Metric definitions.** All AirFRANS tables use the official test cases, all original volume-mesh nodes as query points, the same surface masks, pointwise MSE within each case, and equal averaging across cases, as in the released AirFRANS evaluator. The GLOBE rows divide each field’s MSE by one point-pooled training-set variance per field, as the released evaluator does. Earlier versions of this work reported case-normalized scores, which divide each case’s MSE by that case’s truth-field variance; Section K defines both metrics and lists those scores. The denominator does not affect training or checkpoint selection, which use a separate Huber objective. External values are as reported in the cited works: these are comparisons against published values, not controlled reruns with matched code, seeds, or training budgets. All AirFRANS GLOBE results are single-run point estimates, so we draw no conclusions from small differences. Physically nondimensionalized metrics (using $| U _ { \infty } |$ for velocity, $\textstyle { \frac { 1 } { 2 } } \rho | U _ { \infty } | ^ { 2 }$ for pressure) are reported in Section L.

Table 1: AirFRANS Full (interpolation) task: mean squared error on the official test cases, normalized by the training-set field variance as in the released AirFRANS evaluator (Section K); lower is better. External values are as reported in the cited works (not rerun). GLOBE values are single-run point estimates. Metrics with (–) were not reported in the associated citation.

<table><tr><td rowspan="2">Model</td><td colspan="4">Mean Squared Error, “Full&quot; task</td></tr><tr><td> $\bar { u } _ { x }$ </td><td> $\bar { u } _ { y }$ </td><td>p</td><td> $\bar { p } _ { s }$ </td></tr><tr><td>GLOBE (our work)</td><td> $\mathbf { 0 . 0 0 4 2 } \times 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 0 2 1 } \times 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 0 2 3 } \times 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 0 7 0 } \times 1 0 ^ { - 2 }$ </td></tr><tr><td>enf2enf [Catalani et al., 2025a]</td><td></td><td></td><td> $0 . 1 1 0 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 3 2 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>CORAL [Serrano et al., 2023, Catalani et al., 2025a]</td><td></td><td></td><td> $0 . 3 5 0 0 \times 1 0 ^ { - 2 }$ </td><td> $1 . 2 0 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>Transolver [Wu et al., 2024]</td><td></td><td></td><td> $0 . 3 7 0 0 \times 1 0 ^ { - 2 }$ </td><td> $1 . 4 2 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>MeshGraphNet [Pfaff et al., 2021, Catalani et al., 2025a]</td><td></td><td></td><td> $2 . 1 4 0 0 \times 1 0 ^ { - 2 }$ </td><td> $3 . 8 7 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GINO [Li et al., 2023, Catalani et al., 2025a]</td><td></td><td></td><td>2.9700 ×10−2</td><td>4.8200 ×10−2</td></tr><tr><td>MLP [Bonnet et al., 2023]</td><td> $0 . 9 4 9 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 9 7 8 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 7 3 7 0 \times 1 0 ^ { - 2 }$ </td><td> $1 1 . 3 0 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GraphSAGE [Bonnet et al., 2023</td><td> $0 . 8 3 2 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 9 9 4 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 6 6 1 0 \times 1 0 ^ { - 2 }$ </td><td> $6 . 6 2 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>PointNet [Bonnet et al., 2023]</td><td> $3 . 5 0 0 0 \times 1 0 ^ { - 2 }$ </td><td> $3 . 6 4 5 0 \times 1 0 ^ { - 2 }$ </td><td> $1 . 1 5 1 0 \times 1 0 ^ { - 2 }$ </td><td> $9 . 2 5 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GUNet [Bonnet et al., 2023]</td><td> $1 . 5 1 7 0 \times 1 0 ^ { - 2 }$ </td><td> $2 . 0 2 8 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 6 5 7 0 \times 1 0 ^ { - 2 }$ </td><td> $3 . 8 6 0 0 \times 1 0 ^ { - 2 }$ </td></tr></table>

Table 2: AirFRANS Scarce (low-data) task: mean squared error on the official test cases, normalized by the training-set field variance as in Table 1; lower is better. External values are as reported in the cited works (not rerun). GLOBE values are single-run point estimates.

<table><tr><td rowspan="2">Model</td><td colspan="4">Mean Squared Error, “Scarce&quot; task</td></tr><tr><td> $\bar { u } _ { x }$ </td><td> $\bar { u } _ { y }$ </td><td> $\bar { p }$ </td><td> ${ \bar { p } } _ { s }$ </td></tr><tr><td>GLOBE (our work)</td><td> $\mathbf { 0 . 0 2 3 8 \times } 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 1 4 8 \times } 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 4 9 6 \times } 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 1 8 8 9 \times } 1 0 ^ { - 2 }$ </td></tr><tr><td>MARIO [Catalani et al., 2025b]</td><td> $0 . 1 5 2 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 1 1 3 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 2 4 0 0 \times 1 0 ^ { - 2 }$ </td><td> $2 . 7 0 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>Transolver [Wu et al., 2024, Catalani et al., 2025b]</td><td> $2 . 1 0 5 0 \times 1 0 ^ { - 2 }$ </td><td> $2 . 1 0 8 0 \times 1 0 ^ { - 2 }$ </td><td> $4 . 4 3 4 0 \times 1 0 ^ { - 2 }$ </td><td> $2 3 . 6 7 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>MLP [Bonnet et al., 2023]</td><td> $1 . 6 4 7 0 \times 1 0 ^ { - 2 }$ </td><td> $1 . 4 5 1 0 \times 1 0 ^ { - 2 }$ </td><td> $3 . 9 0 4 0 \times 1 0 ^ { - 2 }$ </td><td> $2 1 . 9 2 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GraphSAGE [Bonnet et al., 2023]</td><td> $1 . 4 5 7 0 \times 1 0 ^ { - 2 }$ </td><td> $1 . 4 5 4 0 \times 1 0 ^ { - 2 }$ </td><td> $4 . 6 9 6 0 \times 1 0 ^ { - 2 }$ </td><td> $1 9 . 4 5 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>PointNet [Bonnet et al., 2023]</td><td> $3 . 1 1 1 0 \times 1 0 ^ { - 2 }$ </td><td> $2 . 7 7 6 0 \times 1 0 ^ { - 2 }$ </td><td> $3 . 2 9 4 0 \times 1 0 ^ { - 2 }$ </td><td> $1 8 . 2 7 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GUNet [Bonnet et al., 2023]</td><td> $1 . 7 4 9 0 \times 1 0 ^ { - 2 }$ </td><td> $1 . 8 2 5 0 \times 1 0 ^ { - 2 }$ </td><td> $3 . 3 8 8 0 \times 1 0 ^ { - 2 }$ </td><td> $1 4 . 7 3 0 0 \times 1 0 ^ { - 2 }$ </td></tr></table>

**Comparison with modern surrogates.** As seen in Tables 1 and 2, GLOBE has the lowest error of the listed models on every reported field. On the Full split, the strongest reported model is enf2enf by Catalani et al. [2025a], for which only pressure metrics are available; its reported volume- and surface-pressure errors are roughly 48× and 46× those of GLOBE. On the Scarce split, where the latest state-of-the-art models have been benchmarked by Catalani et al. [2025b], the reported errors of the next-best model, MARIO, are roughly 6.4×, 7.7×, 4.8×, and 14.3× those of GLOBE on $\bar { u } _ { x } ,   \bar { u } _ { y } ,   \bar { p } ,$ and $\bar { p } _ { s } ,$ and those of Transolver [Wu et al., 2024] are roughly $9 0 { \times } { - } 1 4 0 { \times }$ The original AirFRANS baselines [Bonnet et al., 2023] remain in the tables as historical context (on Full, their best per-field errors are roughly 200×–550× those of GLOBE); because comparisons against weak baselines can overstate progress [McGreivy and Hakim, 2024], we emphasize the modern ones.

On the extrapolation splits, the only published comparison set is the AirFRANS dataset baselines [Bonnet et al., 2023]. Relative to the best of these in each field, GLOBE’s errors are lower by roughly 126×–380× on Reynolds-number extrapolation and 11×–46× on angle-of-attack extrapolation, including roughly 31× and 46× on AoA volume and surface pressure (Section J.1). The higher absolute errors in AoA extrapolation likely reflect that angle-of-attack changes induce global shifts in flow topology (stagnation point movement, wake trajectory), causing more severe physics changes than the boundary layer thickening associated with Reynolds number variation.

Qualitative visualizations demonstrating sharp boundary-layer gradients, coherent wake structures, and robust extrapolation are provided in Section J.2. Additionally, GLOBE demonstrates robustness to severely decimated boundary meshes (50% face removal with destroyed topological connectivity), with errors about 10× those of the intact-mesh Full model and of the same order as the Scarce model’s (Section J.3). This tests robustness to missing faces, not convergence under mesh refinement, which we did not study.

**Ablations and execution cost.** Single-component ablations on the AirFRANS Scarce split (Section N) show that, among the substitutions we tested, replacing the Padé-approximant kernel with a same-depth-and-width MLP produces the largest degradation, inflating total validation loss by roughly 90× in a single run. Because the Padé variant has ${ \sim } 2 \times$ as many parameters, this does not separate rational parameterization from capacity, conditioning, or optimization; the boundary-only representation, hyperlayers, multiscale branches, and equivariance were not individually ablated. Ablations also characterize the accuracy of the dual-tree Barnes-Hut scheme of Section C.6 as a function of the opening angle θ and the far-field target expansion option. The Barnes-Hut scheme drops asymptotic cost from $\mathcal { O } ( N _ { s } ^ { 2 } + N _ { s } N _ { t } )$ to O(n log n) in $n _ { \mathrm { m a x } } = \operatorname* { m a x } ( N _ { s } , N _ { t } )$ , recovers the dense result as $\theta \rightarrow 0 .$ , and enables training on full-size DrivAerML cars (Section 3.2).

## 5 Conclusions

By combining boundary-element structure with exact Euclidean equivariance, GLOBE achieves strong accuracy on 2D AirFRANS with a compact ∼117 k-parameter model. In single-run comparisons against published results, GLOBE attains lower error than the strongest reported surrogates on both the interpolation and low-data splits, as well as the published baselines on the Reynolds-number and angle-of-attack extrapolation splits. To scale beyond dense $\mathcal { O } ( N _ { s } ^ { 2 } )$ evaluation, a dual-tree Barnes-Hut scheme exploits the kernel’s far-field decay to reduce cost to O(n log n), recovering exact dense evaluation as θ → 0 and enabling end-to-end training on large 3D DrivAerML meshes (Section 3.2). Ablation studies (Section N) show that replacing the Padé- approximant kernel with a standard MLP of the same depth and width sharply degrades validation loss (though without isolating the cause from parameter count or conditioning) and quantify the accuracy–speed tradeoff of the Barnes-Hut approximation; a mesh-decimation study (Section J.3) further shows tolerance to missing boundary faces and broken connectivity.

**Limitations and future work.** GLOBE is nonlinear, but its inductive bias is drawn from linear boundary-element structure; we expect it to be least suitable for flows with strong separation, large topology changes, or regimes outside the training distribution. All AirFRANS results are single-run point estimates, and on AirFRANS we did not evaluate integrated lift, drag, or pitching-moment coefficients, so pointwise MSE alone does not establish accuracy for aerodynamic design. On DrivAerML, GLOBE’s field errors are 1.5–2.2× those of a matched Transolver, and its volume inference is about 6× slower. Separately, even in mostly attached flows, large shifts in global flow topology (stagnation-point movement, wake trajectory) move the test cases far from the training distribution, leading to higher errors on AoA extrapolation than on Reynoldsnumber extrapolation. The far-field decay envelope assumes algebraic asymptotic behavior, missing logarithmic, exponential, or strongly anisotropic regimes. The current Barnes-Hut configuration uses a zeroth-order source-side monopole approximation; higher-order multipole expansions and a CUDA-implemented tree traversal are natural follow-ups. Closing the gap on 3D cars and transferability to other PDE domains (structural analysis, heat transfer, electrostatics, volumetricsource-term PDEs) are reserved for future work; see Section O.

## Broader Impacts

This paper aims to advance machine learning for scientific computing. Once validated on integrated design quantities, more accurate surrogate models could help accelerate engineering design in aerospace, automotive, and energy and reduce CFD’s computational energy footprint. Aerodynamic surrogates are also inherently dual-use; our intended use is open civil and scientific applications.

## Acknowledgments and Disclosure of Funding

We thank Corey Adams for valuable feedback and paper review, and the NVIDIA CSRG team for maintaining supercomputing resources that enabled this research. This work was funded by NVIDIA, the author’s employer.

## References

Eytan J Adler, Alasdair Christison Gray, and Joaquim R.R.A. Martins. To CFD or not to CFD? Comparing RANS and viscous panel methods for airfoil shape optimization. In Congress of the International Council of the Aeronautical Sciences (ICAS 2022), Stockholm, Sweden, September 2022.

Neil Ashton, Charles Mockett, Marian Fuchs, Louis Fliessbach, Hendrik Hetmann, Thilo Knacke, Norbert Schonwald, Vangelis Skaperdas, Grigoris Fotiadis, Astrid Walle, Burkhard Hupertz, and Danielle Maddix. DrivAerML: High-Fidelity Computational Fluid Dynamics Dataset for Road-Car External Aerodynamics, August 2024.

Simon Batzner, Albert Musaelian, Lixin Sun, Mario Geiger, Jonathan P. Mailoa, Mordechai Kornbluth, Nicola Molinari, Tess E. Smidt, and Boris Kozinsky. E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials. Nature Communications, 13(1): 2453, May 2022. ISSN 2041-1723. doi: 10.1038/s41467-022-29939-5.

Florent Bonnet, Ahmed Jocelyn Mazari, Paola Cinnella, and Patrick Gallinari. AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier-Stokes Solutions, June 2023.

Albert Bou, Matteo Bettini, Sebastian Dittert, Vikash Kumar, Shagun Sodhani, Xiaomeng Yang, Gianni De Fabritiis, and Vincent Moens. TorchRL: A data-driven decision-making library for PyTorch, 2023.

Johannes Brandstetter, Max Welling, and Daniel E. Worrall. Lie point symmetry data augmentation for neural PDE solvers. In International Conference on Machine Learning, pages 2241–2256. PMLR, 2022.

Giovanni Catalani, Michael Bauerheim, Frédéric Tost, Xavier Bertrand, and Joseph Morlier. Geometry aware inference of steady state PDEs using Equivariant Neural Fields representations, September 2025a.

Giovanni Catalani, Jean Fesquet, Xavier Bertrand, Frédéric Tost, Michael Bauerheim, and Joseph Morlier. Towards scalable surrogate models based on Neural Fields for large scale aerodynamic simulations, May 2025b.

James G. Coder and Mark D. Maughmer. Comparisons of Theoretical Methods for Predicting Airfoil Aerodynamic Characteristics. Journal of Aircraft, 51(1):183–191, January 2014. ISSN 0021-8669, 1533-3868. doi: 10.2514/1.C032232.

P. Curie. Sur la symétrie dans les phénomènes physiques, symétrie d’un champ électrique et d’un champ magnétique. Journal de Physique Théorique et Appliquée, 3(1):393–415, 1894. ISSN 0368-3893. doi: 10.1051/jphystap:018940030039300.

Mark Drela. XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils. In C. A. Brebbia, S. A. Orszag, and Thomas J. Mueller, editors, Low Reynolds Number Aerodynamics, volume 54, pages 1–12, Indiana, USA, 1989. Springer. ISBN 978-3-540-51884-6 978-3-642-84010-4. doi: 10.1007/978-3-642-84010-4\_1.

Mark Drela. A User’s Guide to MSES 3.05. July 2007.

Mark Drela. Flight Vehicle Aerodynamics. page 270, 2013a. ISSN 978-0262526449.

Mark Drela. Three-Dimensional Integral Boundary Layer Formulation for General Configurations. In 21st AIAA Computational Fluid Dynamics Conference, San Diego, CA, June 2013b. American Institute of Aeronautics and Astronautics. doi: 10.2514/6.2013-2437.

Mark Drela. Aerodynamics of Viscous Fluids. Massachusetts Institute of Technology, Cambridge, Massachusetts, pre-publication draft edition, 2019.

Nicole Feng and Keenan Crane. A Heat Method for Generalized Signed Distance. ACM Transactions on Graphics, 43(4):1–19, July 2024. ISSN 0730-0301, 1557-7368. doi: 10.1145/ 3658220.

Emilio McAllister Fognini, Marta M. Betcke, and Ben T. Cox. Learning Green’s operators through hierarchical neural networks inspired by the fast multipole method, 2025.

Fabian B Fuchs, Daniel E Worrall, Volker Fischer, and Max Welling. SE(3)-Transformers: 3D Roto-Translation Equivariant Attention Networks. NeurIPS 2020, 2020.

Mario Geiger. cuEquivariance. GitHub repository, 2025. URL [https://github.com/NVIDIA/cuEquivariance](https://github.com/NVIDIA/cuEquivariance). Version 0.7.0, accessed 2025-10-14.

Mario Geiger and Tess Smidt. E3nn: Euclidean Neural Networks, July 2022.

Jacob Helwig, Xuan Zhang, Cong Fu, Jerry Kurtin, Stephan Wojtowytsch, and Shuiwang Ji. Group equivariant Fourier neural operators for partial differential equations. In International Conference on Machine Learning, volume 202, pages 12907–12930. PMLR, 2023.

Yunfei Huang and David S. Greenberg. Geometric and physical constraints synergistically enhance neural PDE surrogates. In International Conference on Machine Learning, volume 267, pages 25265–25310. PMLR, 2025.

Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks, 2024. URL [https://kellerjordan.github.io/posts/muon/](https://kellerjordan.github.io/posts/muon/).

John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, Kathryn Tunyasuvunakool, Russ Bates, Augustin Žídek, Anna Potapenko, Alex Bridgland, Clemens Meyer, Simon A. A. Kohl, Andrew J. Ballard, Andrew Cowie, Bernardino Romera-Paredes, Stanislav Nikolov, Rishub Jain, Jonas Adler, Trevor Back, Stig Petersen, David Reiman, Ellen Clancy, Michal Zielinski, Martin Steinegger, Michalina Pacholska, Tamas Berghammer, Sebastian Bodenstein, David Silver, Oriol Vinyals, Andrew W. Senior, Koray Kavukcuoglu, Pushmeet Kohli, and Demis Hassabis. Highly accurate protein structure prediction with AlphaFold. Nature, 596(7873):583–589, August 2021. ISSN 0028-0836, 1476-4687. doi: 10.1038/s41586-021-03819-2.

Tero Karras. Maximizing parallelism in the construction of BVHs, octrees, and k-d trees. In Proceedings of the Fourth ACM SIGGRAPH / Eurographics Conference on High-Performance Graphics (HPG ’12), pages 33–37. Eurographics Association, 2012.

Joseph Katz and Allen Plotkin. Low-Speed Aerodynamics, Second Edition. Journal of Fluids Engineering, 126(2):293–294, March 2004. ISSN 0098-2202, 1528-901X. doi: 10.1115/1. 1669432.

Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton. ImageNet classification with deep convolutional neural networks. Communications of the ACM, 60(6):84–90, May 2017. ISSN 0001-0782, 1557-7317. doi: 10.1145/3065386.

Zongyi Li, Nikola Borislavov Kovachki, Chris Choy, Boyi Li, Jean Kossaifi, Shourya Prakash Otta, Mohammad Amin Nabian, Maximilian Stadler, Christian Hundt, Kamyar Azizzadenesheli, and Anima Anandkumar. Geometry-Informed Neural Operator for Large-Scale 3D PDEs, September 2023.

Guochang Lin, Fukai Chen, Pipi Hu, Xiang Chen, Junqing Chen, Jun Wang, and Zuoqiang Shi. BI-GreenNet: Learning Green’s functions by boundary integral network. Communications in Mathematics and Statistics, 11(1):103–129, 2023.

Liyuan Liu, Haoming Jiang, Pengcheng He, Weizhu Chen, Xiaodong Liu, Jianfeng Gao, and Jiawei Han. On the Variance of the Adaptive Learning Rate and Beyond, October 2021.

Rémi Marsal and Stéphanie Chaillat. PIBNet: a physics-inspired boundary network for multiple scattering simulations, 2025.

Per-Gunnar Martinsson. Fast Direct Solvers for Elliptic PDEs. Number 96 in CBMS-NSF Regional Conference Series in Applied Mathematics. Society for Industrial and Applied Mathematics, Philadelphia, PA, 2020. ISBN 978-1-61197-603-8.

Nick McGreivy and Ammar Hakim. Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations. Nature Machine Intelligence, 6 (10):1256–1269, September 2024. ISSN 2522-5839. doi: 10.1038/s42256-024-00897-5.

Bin Meng, Yutong Lu, and Ying Jiang. Solving partial differential equations in different domains by operator learning method based on boundary integral equations, 2024.

J. Morgado, R. Vizinho, M.A.R. Silvestre, and J.C. Páscoa. XFOIL vs CFD performance predictions for high lift low Reynolds number airfoils. Aerospace Science and Technology, 52:207–214, May 2016. ISSN 12709638. doi: 10.1016/j.ast.2016.02.031.

Tobias Pfaff, Meire Fortunato, Alvaro Sanchez-Gonzalez, and Peter W. Battaglia. Learning Mesh-Based Simulation with Graph Networks, June 2021.

Louis Serrano, Lise Le Boudec, Armand Kassaï Koupaï, Thomas X. Wang, Yuan Yin, Jean-Noël Vittaut, and Patrick Gallinari. Operator Learning with Neural Fields: Tackling PDEs on General Geometries, November 2023.

Peter Sharpe and R. John Hansman. NeuralFoil: An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning, March 2025.

Peter Sharpe, Rishikesh Ranade, Kaustubh Tangsali, Mohammad Amin Nabian, Ram Cherukuri, and Sanjay Choudhry. Accelerating Transient CFD through Machine Learning-Based Flow Initialization, June 2025.

Tess E Smidt. Euclidean Symmetry and Equivariance in Machine Learning. September 2020.

Nathaniel Thomas, Tess Smidt, Steven Kearnes, Lusann Yang, Li Li, Kai Kohlhoff, and Patrick Riley. Tensor field networks: Rotation- and translation-equivariant neural networks for 3D point clouds, May 2018.

Haixin Wang, Jiaxin Li, Anubhav Dwivedi, Kentaro Hara, and Tailin Wu. BENO: Boundaryembedded neural operators for elliptic PDEs. In International Conference on Learning Representations, 2024.

Rui Wang, Robin Walters, and Rose Yu. Incorporating symmetry into deep dynamics models for improved generalization. In International Conference on Learning Representations, 2021.

C. S. Wu, E. Ambler, R. W. Hayward, D. D. Hoppes, and R. P. Hudson. Experimental Test of Parity Conservation in Beta Decay. Physical Review, 105(4):1413–1415, February 1957. ISSN 0031-899X. doi: 10.1103/PhysRev.105.1413.

Haixu Wu, Huakun Luo, Haowen Wang, Jianmin Wang, and Mingsheng Long. Transolver: A Fast Transformer Solver for PDEs on General Geometries, June 2024.

Zhengyu Wu, Jun Liu, and Wei Wang. A boundary integral-based neural operator for mesh deformation, 2026.

Seungwoo Yoo, Kyeongmin Yeo, Jisung Hwang, and Minhyuk Sung. Neural Green’s functions. In Advances in Neural Information Processing Systems, 2025.

Shun Zhang. Three-Dimensional Integral Boundary Layer Method for Viscous Aerodynamic Analysis. PhD thesis, Massachusetts Institute of Technology, Cambridge, Massachusetts, 2022.

## A Design Desiderata for Physics Models

This appendix provides detailed discussion of the design desiderata for physics models, summarized in the main text and in Table 3.

Table 3: Design desiderata for physics models and their architectural implications.

<table><tr><td>Attribute</td><td>Physical Basis</td><td>Architectural Implication</td></tr><tr><td colspan="3">Physical Conservation Laws &amp; Symmetries</td></tr><tr><td>Translation-equivariance</td><td>Conservation of momentum</td><td>Use only relative spatial information; no absolute coordinates</td></tr><tr><td>Rotation-equivariance</td><td>Conservation of angular momentum</td><td>Vectors via local basis reprojection, not channel concatenation</td></tr><tr><td>Parity-equivariance</td><td>Euclidean symmetry group</td><td>Proper handling of vectors vs. pseudovectors</td></tr><tr><td colspan="3">Representation Invariances</td></tr><tr><td>Discretization-invariance</td><td>Numerical consistency</td><td>Predictions must converge as mesh is refined</td></tr><tr><td>Units-invariance</td><td>Physical consistency</td><td>Operate in unitless space via nondimensionalization</td></tr><tr><td colspan="3">Problem-Specific Constraints (examples for PDEs)</td></tr><tr><td>Receptive field structure</td><td>PDE well-posedness</td><td>Global receptive field for elliptic PDEs; match characteristic speeds for</td></tr><tr><td>Boundary condition encoding</td><td>PDE well-posedness</td><td>hyperbolic PDEs Explicit BC type labels as inputs</td></tr></table>

## A.1 Physical Conservation Laws and Symmetries

These requirements follow directly from fundamental physics via Noether’s theorem, which connects conservation laws to continuous symmetries.

**Translation-equivariance.** By Noether’s theorem, conservation of momentum follows from translational symmetry; any proposed physics model must therefore exhibit translational symmetry: if all inputs are translated in space, outputs should be identically translated. Architecturally, this requires using only relative spatial information – any use of absolute coordinates in the core learned encoding of a model breaks this symmetry.

**Rotation-equivariance.** Conservation of angular momentum requires rotational symmetry. While rare in ML surrogates for PDEs, rotation-equivariant architectures have achieved remarkable successes in other domains [Thomas et al., 2018, Fuchs et al., 2020, Jumper et al., 2021, Batzner et al., 2022], with libraries such as e3nn [Geiger and Smidt, 2022] enabling implementation. Common sources of violations include treating vector components as concatenated scalar channels (which implicitly fixes an arbitrary global Cartesian frame) or using traditional convolutional layers on structured grids. If a trained model does not produce identical output when the grid is rotated, it lacks rotational equivariance.

**Parity-equivariance (reflection / chirality).** Almost all physical laws are equivariant under parity.<sup>4</sup>Intuitively, a pair of vortices spinning clockwise and counterclockwise must have exactly identical decay rates. Combining parity symmetry with translation- and rotation-equivariance forms the Euclidean symmetry group. Structurally embedding Euclidean symmetry substantially improves data efficiency and generalizability [Geiger and Smidt, 2022, Batzner et al., 2022, Zhang, 2022, Sharpe and Hansman, 2025, Geiger, 2025]. While equivariant ML research has historically focused on materials science, chemistry, and biology, these symmetries are equally relevant in computeraided engineering (CAE), where their incorporation into PDE surrogates remains rare.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>4</sup>With the exception of the weak interaction at subatomic scales [Wu et al., 1957].</span></small>

**On the infeasibility of data augmentation for equivariance learning.** An alternative to equivariant architecture design is data augmentation, which avoids specialized architectural constructions. However, augmentation yields only approximate symmetry and is computationally prohibitive on large 3D datasets. For example, the DrivAerML dataset [Ashton et al., 2024] comprises 31 TB of 3D CFD data before augmentation, and learning 3D rotational symmetry via augmentation requires roughly a 500× increase in dataset size and training compute [Smidt, 2020]. Compounding this across continuous translations and rotations over SE(3) is impractical at scale.

## A.2 Representation Invariances

In addition to respecting physical symmetries, any valid physics model must produce results that are independent of arbitrary choices in how we represent and discretize the problem.

**Discretization-invariance (numerical consistency).** For a valid solver, discretization error must approach zero as mesh resolution increases – this is numerical consistency in CFD. Architecturally, this requires that the model’s predictions converge to a well-defined limit independent of the specific mesh used. CNNs and GNNs tie their representations to specific discretizations; neural operators and neural fields achieve this property by parameterizing continuous functions.

**Units-invariance.** Another fundamental requirement is invariance to the choice of physical units. The same physical scenario, whether represented in SI or Imperial units, should yield the same physical solution. This necessitates dimensional consistency throughout the entire modeling pipeline. Notably, most ML surrogates violate this principle during data preprocessing, before the model architecture is even considered – for example, by concatenating features with incompatible units (such as combining velocities, [L][T]<sup>−1</sup>, with lengths, [L]). A practical way to achieve units-invariance is to learn in unitless spaces via rigorous nondimensionalization, as in Sharpe and Hansman [2025].

## A.3 Problem-Specific Constraints

These requirements vary depending on the PDE type and problem formulation, but are equally critical for learning valid solution operators.

**PDE information flow and receptive fields.** Beyond the symmetries discussed above, any valid physics model must respect the information flow structure dictated by the PDE itself. Different PDE types<sup>5</sup>impose fundamentally different requirements on how information propagates through space:

Elliptic PDEs (e.g., steady-state aerodynamics, electrostatics, static structural analysis) exhibit global coupling: every point in the domain is meaningfully influenced by every boundary condition and source term. Mathematically, well-posedness requires that boundary data at any location can affect the solution at any other location. For a surrogate model, this necessitates a global receptive field: the model’s output at a query point depends on information from the entire domain.

Parabolic PDEs (e.g., heat diffusion, most unsteady problems) exhibit infinitely fast spatial information propagation, but with rapid decay of influence with distance. For small time steps ∆t, local receptive fields can provide reasonable approximations; however, large-timestep solution operators still require spatially distant information access.

Hyperbolic PDEs (e.g., wave propagation, inviscid compressible flow) have finite characteristic speeds. Information travels along characteristic curves at well-defined wave speeds. A valid solver must resolve these characteristics: the receptive field at time t must encompass all points reachable via characteristics originating from initial/boundary data. This requirement is in some ways an analogue of the Courant-Friedrichs-Lewy (CFL) condition in explicit time-stepping: if the numerical receptive field fails to capture physical wave propagation, the solver becomes fundamentally unstable or inaccurate.

Architectures with local or limited-range receptive fields cannot satisfy well-posedness requirements for PDEs requiring global coupling. Vanilla GNNs, for instance, require a number of messagepassing layers proportional to the mesh graph diameter to propagate information globally, which does not scale to fine meshes. Many neural operator implementations similarly employ localized kernels (ball queries, k-NN) that lack global coupling.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>5</sup>Here, we restrict this classification discussion to second-order-and-higher PDEs, as these form the vast majority of computationally expensive PDEs used in engineering applications.</span></small>

When such architectures nonetheless achieve strong benchmark performance on elliptic PDEs despite these architectural limitations, it suggests they may be learning correlations with problemspecific features (mesh patterns, geometric heuristics) rather than the underlying PDE physics. For example, a local GNN applied to aerodynamics might learn that fine mesh cells correlate with boundary layer regions and hence lower velocities, or that distance to a boundary (measured by neighbor-hops) correlates with pressure gradients. Such patterns can produce good metrics on validation sets from the same distribution but fail catastrophically under genuine distribution shift to different geometries, flow regimes, or mesh strategies. For applications requiring robust out-of-distribution generalization, architecturally ensuring that receptive fields match the PDE’s intrinsic information flow provides stronger guarantees than relying on training data to implicitly capture these patterns.

**Explicit boundary condition encoding.** A related and equally fundamental issue is that many PDE problem encodings in the ML literature fail to encode any boundary condition (BC) type information whatsoever, rendering the learning task mathematically ill-posed: it is not possible to truly learn a PDE’s solution operator if the boundary conditions are not provided. Consider an automotive aerodynamics case with mixed BCs: no-slip (vehicle body) and free-slip (ground plane). Without explicit BC labels, models either a) cannot distinguish boundary condition differences, leading to inaccurate solutions, or b) worse, they infer boundary condition types from nearby geometry, learning spurious correlations (e.g., “flat surfaces tend to be road surfaces, which tend to be slip walls”) that also fail catastrophically under distribution shift. Proper generalization requires BC types as explicit inputs, ensuring physically grounded learning rather than dataset artifacts.

## A.4 Architecture Design Philosophy for ML Surrogates for PDEs

The prevalence of architectures in the field of ML for PDEs that violate these requirements reflects a mismatch between the domains where modern ML has historically achieved its greatest successes and the requirements of modeling physics-governed systems. While breakthroughs in perception, language, and game-playing have naturally influenced and advanced PDE surrogates, these domains differ fundamentally from physics in their treatment of structure and generalization. For example, symmetries can be useful heuristics in computer vision,<sup>6</sup> but the inevitable exceptions and edge cases limit the usefulness of structurally enforcing these symmetries.

By contrast, in physics, conservation laws and coordinate invariances are exact, universal mathematical constraints. Hence, by encoding these symmetries, we reduce the hypothesis space to physically plausible functions, improving data efficiency and out-of-distribution accuracy. In CAE applications, this out-of-distribution generalization is particularly crucial, due to adverse selection bias: engineers reach for new simulations precisely when encountering scenarios that are far from any previously analyzed case. ML benchmarks with i.i.d. train/test splits may therefore inadvertently reward architectures that achieve high in-distribution accuracy through mechanisms that preclude practical generalization (encoding absolute position, architecture-specific discretizations, local receptive fields), as discussed by McGreivy and Hakim [2024].

As the field matures toward foundation-model aspirations, we believe that incorporating physical structure at the architectural level is essential. Foundation models must generalize across vast ranges of geometries, flow regimes, and boundary conditions. Models that violate conservation laws, break under coordinate transformations, or depend on arbitrary discretization choices are fundamentally learning correlations in the training distribution rather than underlying physics. If a model violates basic physical requirements known to be exact, it has likely learned dataset-specific patterns rather than a general solution operator, regardless of its performance on held-out test sets from the same distribution.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>6</sup>For example, see the data augmentation techniques in Krizhevsky et al. [2017].</span></small>

## B Related Work Comparison

Table 4 provides a structured comparison of ML surrogate approaches for PDEs.

Table 4: ML surrogate approaches for PDEs and their characteristics.

| Method | Key Strengths | Key Limitations |
| --- | --- | --- |
| CNNs / UNets | Hierarchical features; efficient on structured grids | Structured grids only; lack geometric symmetries; costly interpolation for unstructured meshes |
| GNNs | Handle unstructured meshes; effective for parabolic PDEs | Local receptive fields require O(diameter) layers for elliptic PDEs; typically lack rotation equivariance |
| Neural Operators | Discretization invariance; function-space mappings; well-suited for heterogeneous PDEs that are chiefly driven by field forcing functions | Often use localized kernels to incorporate geometry information, limiting information flow; limited ability to incorporate boundary information for boundary-driven problems |
| Neural Fields | Arbitrary query points; continuous representations; discretization invariance | Global compression bottleneck; limited geometric equivariance |

## B.1 BEM-Inspired Neural Surrogates

A growing body of work integrates boundary integral or Green’s function structure into neural architectures. We summarize the most relevant approaches and clarify how GLOBE differs.

**BI-GreenNet** [Lin et al., 2023] learns Green’s functions for Poisson and Helmholtz equations by combining known fundamental solutions with boundary integral networks. The requirement for explicit fundamental solutions to remove singularities limits applicability to PDEs where such solutions are analytically available. GLOBE learns kernel functions entirely end-to-end without requiring analytical Green’s functions or fundamental solutions.

**BENO** [Wang et al., 2024] addresses elliptic PDEs with complex geometries and inhomogeneous boundary values using dual GNN branches for interior sources and boundary values, coupled with a Transformer encoder over the boundary nodes. While inspired by Green’s functions, BENO relies on graph connectivity and attention mechanisms rather than kernel superposition. GLOBE avoids graph structure entirely, operating on unordered face clouds with all-to-all kernel evaluation.

**Neural Green’s Functions** [Yoo et al., 2025] learns solution operators for linear PDEs by decomposing the Green’s function via eigendecompositions of the differential operator. This provides strong generalization across source and boundary functions, as well as across unseen geometries within a fixed shape category (one model is trained per category in their experiments), but requires the PDE operator to admit such decomposition. GLOBE imposes no such requirement.

**Neural FMM** [Fognini et al., 2025] integrates the hierarchical computation flow of the fast multipole method into neural networks for learning Green’s operators of elliptic PDEs. GLOBE similarly equips a neural kernel with a hierarchical acceleration scheme (dual-tree Barnes-Hut; Section C.6), but the two approaches differ in several respects: Neural FMM embeds the multi-level FMM hierarchy into the network parameterization itself, whereas GLOBE leaves the kernel parameterization unchanged and applies the spatial tree decomposition to the kernel evaluation; GLOBE’s acceleration is enabled by a structurally enforced far-field decay envelope (Equation (6)) rather than a trained-in hierarchical structure; and GLOBE simultaneously enforces Euclidean equivariance, discretization-invariance, and units-invariance, which Neural FMM does not target.

**BI-DeepONet / BI-TDONet** [Meng et al., 2024] formulate operator learning based on boundary integral equations, enabling trained models to predict solutions across different 2D domains without retraining; like BI-GreenNet, the framework requires the analytical fundamental solution of the PDE class to construct the BIE kernel. **BINO** [Wu et al., 2026] learns boundary-integral Green’s traction kernels for mesh deformation, demonstrating generalization across boundary conditions. **PIBNet** [Marsal and Chaillat, 2025] combines a physics-inspired graph-construction strategy (favoring short-range edges motivated by Green’s-function decay) with a multiscale graph neural network to approximate BEM boundary solution traces for 3D multiple scattering problems.

**Key distinctions of GLOBE.** While these works share the insight that boundary integral formulations provide useful inductive bias, GLOBE differs in several important respects: (1) it enforces exact Euclidean equivariance (translation, rotation, and parity) throughout the architecture, which no prior BEM-neural hybrid achieves; (2) it enforces units-invariance and discretizationinvariance as additional structural constraints; (3) it uses communication hyperlayers for boundaryto-boundary coupling rather than traditional BEM linear solves or global latent compression; and (4) it operates on unordered boundary face clouds without requiring graph connectivity, mesh topology, or analytical fundamental solutions.

## B.2 Physics-Constrained Neural PDE Surrogates

Incorporating physical priors into neural PDE solvers is an active research direction. Brandstetter et al. [2022] exploit Lie point symmetries of PDEs for data augmentation, reporting sampleefficiency gains of roughly ×4 to ×16 across the 1D evolution equations they study; this is complementary to GLOBE’s approach of structural enforcement, which provides exact (rather than approximate) symmetry preservation. Wang et al. [2021] similarly demonstrate that incorporating equivariances (rotation, uniform motion, and scaling) into deep dynamics models yields large improvements in generalization on Rayleigh-Bénard convection and ocean-current data; their work focuses on convolutional dynamics models (ResNet and U-Net variants) on regular grids, with each model enforcing a single symmetry at a time, while GLOBE integrates multiple simultaneous equivariances with a boundary-element formulation operating on unstructured surface meshes. G-FNO [Helwig et al., 2023] extends Fourier neural operators with group equivariance to rotations, translations, and reflections in the frequency domain, though it operates on structured grids. Most recently, Huang and Greenberg [2025] systematically demonstrate that combining geometric symmetries with physical constraints (e.g., divergence-free conditions) yields synergistic improvements on fluid dynamics problems. GLOBE shares the philosophy that structural enforcement of physical constraints is preferable to learning them from data, while extending this principle to boundary-driven formulations with a broader set of simultaneously enforced invariances (Euclidean equivariance, discretization-invariance, and units-invariance).

## C Kernel Function Formulation

This appendix provides detailed mathematical formulations for the kernel function components summarized in Section 2.2.

The kernel function operates on source-target pairs, with all positional information entering through the relative position vector from the source face center to the target point, nondimensionalized by a reference length scale ℓ to preserve units-invariance:

$$
\boldsymbol { r } _ { t s }   =   \frac { \boldsymbol { x } _ { t } - \boldsymbol { x } _ { s } } { \ell } \in \mathbb { R } ^ { d } .\tag{2}
$$

## C.1 Invariant Engineered Features

The scalar collection ξ can be used directly as model inputs. However, the vector collection V cannot be used directly without breaking rotational equivariance. We therefore transform these vectors into rotationally invariant features. (Rotational equivariance is later restored by vector reprojection in Section C.4.)

One possible rotationally invariant feature is the magnitude $\| v _ { i } \|$ . However, this has two issues: (a) very large magnitudes can dominate the scalar collection, saturating downstream steps, and (b) the magnitude function breaks $C ^ { 1 }$ continuity near the zero vector, violating continuous differentiability.<sup>7</sup>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>7</sup>While not strictly required for forward evaluation, smooth derivatives are valuable for downstream tasks such as gradientbased aerodynamic shape optimization.</span></small>

Instead, we encode the value smoothlog $( \| \boldsymbol { v } _ { i } \| )$ for each vector $v _ { i }$ as an additional scalar in the collection ξ. Here, we define the function smoothlog $: \mathbb { R } ^ { 1 } \rightarrow \mathbb { R } ^ { 1 }$ as

$$
\operatorname { s m o o t h l o g } ( x ) = ( 1 - e ^ { - x } ) \cdot \operatorname { l n } ( 1 + x ) ,\tag{3}
$$

which is crafted to have several desirable properties on the domain $x \geq 0$ (as is the case when applied to the raw magnitude values):

• smoothlog $( x ) \sim x ^ { 2 }$ as $x \to 0$

• smoothl $\log ( x ) \sim \ln ( x )$ as $x \to \infty$

• smoothlog(x) is monotonically increasing for $x > 0$ , and hence forms a bijection with x

• smoothlog(x) is $C ^ { \infty }$ continuous for all $x \geq 0 ,$ , with higher-degree derivatives that grow relatively slowly with degree

• smoothlog(x) can be efficiently and accurately computed using the expm1 and log1p special functions

Figure 3 illustrates these asymptotic properties.

![](images/page_18_chart_9.jpg)

![](images/page_18_chart_10.jpg)

Figure 3: The smoothlog(x) function and its derivative, with near- and far-field asymptotic limits shown as dashed lines.

Next, we compute additional engineered features by considering every possible unordered pair of vectors $v _ { a }$ and $v _ { b }$ in the collection $V$ . For each such pair, we evaluate the magnitude-weighted spherical harmonic features

$$
\operatorname { s m o o t h l o g } ( \left\| { { \mathbf { { v } } } } _ { a } \right\| \cdot \left\| { { \mathbf { { v } } } } _ { b } \right\| ) \cdot \operatorname { P } _ { i } ( \operatorname { c o s } ( \theta _ { a b } ) ) \thinspace ,\tag{4}
$$

where $\mathrm { P } _ { i }$ is the i-th Legendre polynomial (for $i = 1 , 2 , \ldots , n _ { \mathrm { h a r m o n i c s } } ,$ a hyperparameter), and $\theta _ { a b }$ is the angle between vectors $v _ { a }$ and $v _ { b }$ . These are added to the collection $\xi .$ Multiplication by smoothl $\operatorname { \tilde { b g } } ( \| \boldsymbol { v } _ { a } \| \cdot \| \boldsymbol { v } _ { b } \| )$ is necessary to preserve $C ^ { \infty }$ continuity: without this scaling, $\theta _ { a b }$ can change discontinuously as either vector crosses zero. Effectively, Equation (4) forms a Legendrepolynomial expansion on the pairwise angle (the axisymmetric/ $^ { \prime } m { = } 0$ component of a sphericalharmonic expansion in 3D), weighted by a nonlinear function of the magnitudes.

At this point, all relevant information has been gathered and encoded into a collection of scalars ξ. As scalar-valued quantities, these are inherently rotationally invariant (in addition to translationinvariant), facilitating further processing.

## C.2 Padé-Approximant MLPs

At this stage, the scalar collection $\xi$ could be processed by a standard multilayer perceptron (MLP). However, we find empirically that using a custom Padé-approximant MLP instead yields substantial improvements in model accuracy and training speed.

We introduce what we call a “Padé-approximant $\mathrm { M L P ^ { \prime \prime } }$ as a learnable mapping of the form:

$$
\mathrm { P a d } \mathfrak { e } \left( \pmb { \xi } \right) \; = \; \frac { \mathrm { s g n } ( \phi _ { n } \left( \pmb { \xi } \right) )   \left| \phi _ { n } \left( \pmb { \xi } \right) \right| ^ { N } } { 1 + \left| \phi _ { d } \left( \pmb { \xi } \right) \right| ^ { D } } .\tag{5}
$$

Here, $\phi _ { n }$ and $\phi _ { d }$ are independent learnable MLPs with $C ^ { \infty }$ differentiable activations (SiLU in the reference implementation); N and D are the integer-valued orders of the numerator and denominator, respectively. The numerator uses sign-preserving exponentiation, while the denominator uses magnitude-only exponentiation; when combined with the constant term, this ensures that the denominator is always ≥ 1, preventing arbitrarily large Lipschitz constants.

We typically set $N = 2$ and $D = 2;$ while other choices can be made, the property $N = D$ is quite useful as it ensures that the Padé-approximant layer asymptotes to a constant value in the far-field limit, for any direction in the input space ξ. This will later aid in careful control of the asymptotic behavior of the kernel function, as discussed in Section C.3.

The motivation stems from Green’s function structure: these typically exhibit rational-functionlike behavior with algebraic singularities near sources and algebraic decay at infinity (e.g., 1/r for 3D Poisson). While standard MLPs are universal approximators, Padé-approximant MLPs provide explicit inductive bias toward this functional form. The algebraic far-field decay of the kernel, however, comes from the explicitly imposed envelope of Section C.3, not from the Padé parameterization, and our ablation (Section N.1) does not isolate which property of the Padé form helps. Section G provides visualizations demonstrating the expressivity of randomly initialized Padé-approximant MLPs compared to standard MLPs.

## C.3 Far-Field Decay Constraint

To bias the model toward physically plausible decay with distance, we then scale all the raw outputs of the Padé-approximant MLP by a function of the relative position vector $\boldsymbol { r } _ { t s } ;$

$$
g \big ( \left\| \mathbf { r } _ { t s } \right\| \big ) { = } \frac { 1 - e ^ { - \left\| \mathbf { r } _ { t s } \right\| ^ { 2 } } } { \left( \left\| \mathbf { r } _ { t s } \right\| ^ { 2 } + 1 \right) ^ { ( d - 1 ) / 2 } } ,\tag{6}
$$

where d is the number of spatial dimensions (2 or 3), yielding $\sim 1 / r$ decay in 2D and $\sim 1 / r ^ { 2 }$ in 3D as $\| \boldsymbol { r } _ { t s } \| \to \infty$ in any direction.

This introduces two useful effects. First, self-influence at $\boldsymbol { r } _ { t s }   =   \mathbf { 0 }$ is driven to zero, encouraging kernels to share influence across faces and preventing overly compact support (the “bed-of-nails interpolant” failure mode in radial basis interpolation). The chosen decay is inspired by the vorticity profile of the Lamb-Oseen vortex. Second, the far-field decay encodes an inductive bias toward the inverse square law: a common large-distance behavior of particle-mediated interactions (or alternatively, Gauss’s law for fields with conserved fluxes) that is observed across a vast array of physical systems, while still allowing the model to learn deviations where appropriate (e.g., advection-dominated regimes).

This also introduces favorable generalization properties in spatial extrapolation. When a GLOBE model is queried with target points that are much more distant from PDE boundaries than any target points seen in the training data, the kernel function cannot extrapolate wildly: “in the absence of other information, physical phenomena tend to zero at infinity.” Additionally, this guaranteed farfield decay enables the formulation of infinite far-field boundary conditions, where boundary effects naturally vanish at large distances without requiring explicit far-field boundary meshes.

## C.4 Vector Reprojection for Rotational Equivariance

The Padé-approximant MLP outputs a latent vector z that is not a physical-space vector; its dimensionality typically far exceeds d. Interpreting any subset of channels as a physical vector would implicitly select an arbitrary global Cartesian frame, breaking rotational symmetry. Therefore, while individual channels of z can be directly interpreted as physical scalar fields, constructing physical vector outputs requires a separate procedure.

To illustrate how we can achieve this, consider the simplified case of constructing a single physical vector u associated with the pairwise interaction between a source face and a target point. We fundamentally need to project channel(s) of z onto a local basis vector set with non-arbitrary directionality to preserve rotational symmetry. A convenient source of non-arbitrary directionality can be found in the set of vectors V that were gathered as inputs to the kernel function. We then assemble a set of basis vectors<sup>8</sup> $\boldsymbol { B } = [ \boldsymbol { b } _ { 1 } , \boldsymbol { b } _ { 2 } , \ldots , \boldsymbol { b } _ { n } ]$ by including the following components:

1. Base direction:

• The radial unit vector **rˆ** from the source face to the target point.

2. For each non-r input vector $v _ { i }$ with unit direction ${ \hat { v } } _ { i } !$

(a) Add the axis direction $\hat { v } _ { i }$

(b) In the 2D case $( d = 2 ) ;$ include a dipole-like direction $e _ { \kappa }$ (projection of $- \hat { v } _ { i }$ onto the line orthogonal to **rˆ**).

(c) In the 3D case $( d = 3 ) ;$ include a polar/meridional direction $e _ { \theta }$ (projection of $- \hat { v } _ { i }$ onto the plane orthogonal to **rˆ**).

(d) Finally, scale each of the above basis vectors (steps within this enumeration) by smoothlog $( \| \boldsymbol { v } _ { i } \| )$ . Similar to the use of smoothlog(·) in Section $\mathrm { C . 1 }$ , this is subtly required to preserve $C ^ { \infty }$ continuity of the resulting field, and has the side benefit of mitigating saturation effects.

Optional tangential/vortex basis vectors. The above construction preserves parity symmetry. However, for physical phenomena that are strongly linked to vorticity, additional tangential basis vectors can provide useful inductive bias: in 2D, a tangential direction $e _ { \theta }$ orthogonal to $\hat { r } ;$ i n 3D, an azimuthal direction $e _ { \phi }$ orthogonal to both **rˆ** and $e _ { \theta }$ . These directions are pseudovectors rather than true vectors, so including them naïvely breaks parity symmetry. A parity-preserving implementation is possible but requires explicit tracking of vector versus pseudovector semantics throughout the architecture, which is not yet implemented in the reference code. Consequently, these tangential/vortex-like directions are disabled by default, though users may enable them for applications where the inductive bias outweighs the loss of exact parity equivariance. They are disabled in every reported AirFRANS and DrivAerML configuration, and we have not measured the accuracy change from enabling them.

## C.5 Multiscale Kernel Composition

This appendix collects the formal definitions for the multiscale kernel composition summarized in Section 2.3. For each user-provided reference length $\ell _ { i } ,$ a separate kernel branch $\mathcal { K } ^ { ( i ) }$ is instantiated with effective reference length

$$
\ell _ { i } ^ { \mathrm { e f f } } \; = \; \ell _ { i }   \exp ( \alpha _ { i } ) ,\tag{7}
$$

where: ℓ<sub>i</sub> = user-provided reference length for branch i

α<sub>i</sub> = learned scalar that fine-tunes the scale during training

The relative position fed into branch i is normalized by $\ell _ { i } ^ { \mathrm { e f f } }$ (compare Equation (2)), so each branch “zooms” the same geometric interaction to a different scale. Letting g Kts $\mathcal { K } _ { t s } ^ { ( k ) }$ denote the output of branch k for source-target pair $( t , s )$ , the multiscale field is

$$
\begin{aligned} { \boldsymbol { u } _ { t } \; = \; \sum _ { k } \: \sum _ { s = 1 } ^ { N _ { s } } w _ { s } ^ { ( k ) } \: a _ { s } \: \mathcal { K } _ { t s } ^ { ( k ) } , } \\ \end{aligned}\tag{8}
$$

where: $\boldsymbol { u } _ { t } \: = \:$ final field value (scalar or vector) at target point t

k = kernel branch index, one per reference length scale

$w _ { s } ^ { ( k ) }$ = per-source, per-branch strength produced by the communication hyperlayers (Section 2.4)

a = area of source face s

which extends Equation (1) from a single kernel to a superposition across multiple kernel branches. In the reference implementation, evaluation supports optional chunking over target points to control memory<sup>9</sup> without changing results.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>8</sup>Strictly speaking, this is not a true basis in the linear algebra sense, as (a) we typically have more basis vectors than spatial dimensions, and (b) the collection may not always span all of $\mathbb { R } ^ { d } \; ( \mathbf { c . g . } ,$ if every vector in $V$ is the zero vector). This is not problematic for our approach, though the resulting reprojection is generally not invertible.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>9</sup>At training time, chunking has no effect on memory due to the need to store intermediate primals; memory reduction there is better achieved by downsampled training. At inference time, chunking can drive peak memory to extremely low levels (700 MB at chunk size 128 query points) due to the independence of pairwise interactions.</span></small>

**Choosing reference lengths.** The set $\{ \ell _ { i } \}$ should be guided by the governing physics. For maximum generalizability, these should be fundamental length scales from the governing equations. In external aerodynamics, candidates include:

• The viscous length $\nu / U _ { \infty }$

• A characteristic length such as chord $c _ { \mathrm { r e f } }$

• Boundary layer thickness estimates $( \mathrm { e . g . , } ~ \delta \approx 5 c / \sqrt { \mathrm { R e } }$ for laminar)

• For rarefied flows, mean free path λ

In practice, 2–4 scales suffice; the learnable $\alpha _ { i }$ adapt initial choices during training.

## C.6 Hierarchical Acceleration via Dual-Tree Barnes-Hut

The dense all-to-all kernel evaluation incurs $\mathcal { O } ( N _ { s } ^ { 2 } + N _ { s } N _ { t } )$ complexity (analogous to transformer self-attention). GLOBE mitigates this with a dual-tree Barnes-Hut scheme that exploits the kernel’s guaranteed far-field decay (Section C.3). The same neural kernel evaluates both individual and cluster-centroid interactions. However, the cluster tree uses axis-aligned bounding boxes, which break exact rotational equivariance (by a small error that depends on the opening angle $\theta ) ;$ exact equivariance of the dense construction is recovered as $\theta \rightarrow 0$ . Tuning the opening angle θ smoothly interpolates between $\mathcal { O } ( n$ log n) approximate evaluation at moderate θ (typically $\bar { [ \theta \in [ 0 . 5 , 1 . 5 ] ) }$ and exact evaluation at $\theta = \dot { 0 }$

**Monopole approximation.** For a target t and a cluster $C _ { S }$ of source faces, the exact kernel sum

$$
\sum _ { s \in C _ { S } } w _ { s } \mathop { a _ { s } } \mathcal { K } ( \mathbf { x } _ { t } , \mathbf { x } _ { s } , { \operatorname { d a t a } } _ { s } )
$$

is approximated by a single kernel evaluation at the cluster centroid using area-weighted aggregates of the per-source data:

$$
\sum _ { s \in C _ { S } } w _ { s } \: a _ { s } \: \mathcal { K } ( \mathbf { \mathit { x } } _ { t } , \mathbf { \mathit { x } } _ { s } , \operatorname { d a t a } _ { s } ) \; \approx \; W _ { C _ { S } } \: A _ { C _ { S } } \: \mathcal { K } \big ( \mathbf { \mathit { x } } _ { t } , \: \bar { \mathbf { \mathit { x } } } _ { C _ { S } } , \: \overline { { \operatorname { d a t a } } } _ { C _ { S } } \big ) \: ,\tag{9}
$$

where $\bar { \pmb { \mathscr { x } } } _ { C _ { S } }$ is the area-weighted source centroid, dat $\mathrm { a } _ { C _ { S } }$ is the area-weighted average of source features (normals, latents), $\textstyle A _ { C _ { S } } \: = \: \sum _ { s \in C _ { S } } a _ { s }$ is the total cluster area, and $\textstyle W _ { C _ { S } } \: = \: \sum _ { s \in C _ { S } } w _ { s }$ is the summed strength. Area-weighting (rather than strength-weighting) is used for two reasons. First, correctness: unlike the mass weights in classical N-body Barnes-Hut, per-source strengths $w _ { s }   \in   \mathbb { R }$ are signed, so a strength-weighted centroid $\textstyle \sum _ { s } w _ { s } \dot { a _ { s } { \pmb x } _ { s } } / \sum _ { s } w _ { s } a _ { s }$ is undefined (and illconditioned nearby) for any cluster whose strengths nearly cancel – even though such clusters can carry meaningful far-field content (e.g., the dipole field of two equal-and-opposite sources is nonzero despite zero net strength). Areas $a _ { s } \; > \; 0$ are positive by construction, so the areaweighted centroid is unconditionally well-defined, and clusters with $W _ { C _ { S } } \approx 0$ correctly contribute (near-)zero to the monopole, with the missing dipole-and-higher content recovered as the cluster is opened during traversal. Second, reusability: areas are fixed geometric properties, so the same aggregate is reusable across all kernel branches in a multiscale composition (Section C.5) and across communication hyperlayers in which strengths change while geometry does not. This is a zerothorder monopole approximation in the source coordinate, with the area-weighted geometric centroid and the summed strength factor handled separately rather than fused into a single strength-weighted centroid; classical higher-order multipole expansions in the source coordinate (FMM-style) are a natural extension and are left as future work.

**Spatial data structure.** Source and target points are independently organized into binary radix trees built from Morton-code-sorted positions [Karras, 2012], with axis-aligned bounding boxes (AABBs) propagated bottom-up. Each leaf holds a single point, and each internal node stores the area-weighted aggregates of its subtree. Tree construction is O(N log N) time, O(N) memory, and is performed once per forward pass; the resulting tree depends only on geometry and is shared across all multiscale branches and hyperlayers.

**Dual-tree traversal and the opening criterion.** Starting from the root pair, the traversal classifies pairs of (target node, source node) at each level using an AABB-distance acceptance criterion that

accounts for the spatial extent of both nodes:

$$
( D _ { T } + D _ { S } ) ^ { 2 } \; < \; \theta ^ { 2 }   r ^ { 2 } ,\tag{10}
$$

where $D _ { T } , D _ { S }$ are the AABB diagonals of the target and source nodes and r is the minimum distance between the two AABBs (zero if they overlap). The squared-form is used to avoid division when $r   =   0 ;$ in that overlap case the criterion always fails, so overlapping nodes are never declared far-field. The criterion is equivalent to the more familiar $( D _ { T } + \widetilde { D _ { S } ) } / \widetilde { r < \theta }$ when $r > 0$ . When the criterion holds, the pair is recorded as far-field and evaluated via Equation (9). When it fails and at least one node is internal, the larger node is split and the children are re-tested. When it fails and both nodes are leaves, the underlying points are expanded into the Cartesian product of individual (target, source) pairs that are evaluated exactly. The combined-diameter form (rather than the single-tree $D / r$ test of classical Barnes-Hut) is appropriate because the broadcast approximation also assumes the kernel is roughly constant across the target node, which degrades when the target node is large relative to inter-node distance.

**Order of expansion: expand\_far\_targets.** The default zeroth-order configuration evaluates each far-field node pair once at $( \bar { \pmb { x } } _ { C _ { T } } , \bar { \pmb { x } } _ { C _ { S } } )$ and broadcasts the result to all targets in $C _ { T }$ via a scatter-add. This introduces a target-side approximation that can produce visible blocky artifacts when target clusters are large. An optional flag expand\_far\_targets=True keeps the source-side aggregates but evaluates the kernel at every individual target $\pmb { x } _ { t } \in C _ { T }$ paired with the same source aggregate – eliminating the target-side approximation at the cost of more kernel evaluations per farfield pair. This is not a higher-order multipole expansion in the FMM sense (no dipole/quadrupole terms are introduced); the source side is still treated by zeroth-order monopole approximation. Empirically, expand\_far\_targets=True is the more accurate default at large $N _ { s }$

**Acceptance criterion semantics.** The parameter θ follows the standard Barnes-Hut convention: $\theta = 0$ forces all interactions to be exact, larger θ admits more approximations. Typical operating values are $\theta \in [ 0 . 5 , 1 . 5 ]$ for production use, with $\theta = 1 . 0$ as the default. As $\theta \rightarrow 0 .$ , the dual-tree output converges to the exact dense result, while the kernel’s far-field decay envelope bounds the approximation error from distant clusters.

**Cross-BC plans and reuse.** For models with multiple boundary-condition partitions, a separate dual-interaction plan is computed for every (source BC, destination BC) pair $\stackrel { \star } { - } B ^ { 2 }$ plans for B BC types. Communication hyperlayers reuse all plans across all H layers because the geometry (and hence the trees) does not change between hyperlayers; only the source aggregates are recomputed when latents update. Final-prediction plans (boundary-to-volume) are built once at evaluation time. With B small (typically 1–4 in practice), the additional traversal cost is negligible.

**Complexity.** Table 5 summarizes the asymptotic costs.

Table 5: Asymptotic complexity of the dual-tree Barnes-Hut acceleration applied to GLOBE’s kernel evaluation, with comparison to the dense baseline. Here $N = \operatorname* { m a x } ( N _ { s } , \widetilde { N _ { t } } )$ and $n _ { \mathrm { f a r } }$ is the number of far-field node pairs (typically $\mathcal { O } ( N )$ for well-separated geometries). The dense baseline memory assumes unchunked evaluation; with target-side chunking it drops to O(chunk) per call (matching the Barnes-Hut near-field row), at constant time cost.

|  | Time | Memory |
| --- | --- | --- |
| Dense baseline | $\mathcal { O } ( N _ { s } N _ { t } )$ | $\mathcal { O } ( N _ { s } N _ { t } )$ |
| Tree construction | O(N log N) | O(N) |
| Aggregate computation | O(N) | O(N) |
| Dual-tree traversal | O(N log N) | O(N log N) |
| Near-field evaluation | O(N log N) | O(chunk) |
| Far-field evaluation | $\mathcal { O } ( n _ { \mathrm { f a r } } )$ | $\mathcal { O } ( n _ { \mathrm { f a r } } )$ |
| Far-field broadcast (zeroth-order) | $\hat { \mathcal { O } } ( N ) ^ { \hat { } }$ | $\dot { \mathcal { O } } ( N ) \dot { }$ |
| Barnes-Hut total | O(N log N) | O(N log N) |

**Tree visualization.** Figure 4 illustrates the spatial decomposition produced by GLOBE’s cluster tree on a representative point set, with all depths drawn simultaneously to expose the recursive AABB nesting and parent-child structure that drive the dual-tree traversal.

![](images/page_23_image_1.jpg)

Figure 4: Hierarchical AABB decomposition produced by GLOBE’s cluster tree (Section $\mathbf { C } . 6 ) ,$ on a synthetic 2D point cloud. Each AABB is the bounding box of its subtree, drawn at a height proportional to its tree depth (root at the top, leaves at the bottom); color encodes depth.

**Caveats and future directions.** (i) The dual-tree traversal is currently implemented in Python; an accelerated kernel for the traversal stage would close most of the remaining gap to the kernelevaluation cost. (ii) Memory efficiency relies on gradient checkpointing in the kernel evaluation; we omit further engineering details that are not central to the algorithm. (iii) Higher-order sourceside multipole expansions (true FMM) and an analogous higher-order target-side expansion remain natural follow-ups. (iv) Decimation-robust training (Section J.3) is complementary to hierarchical acceleration: training on decimated meshes and evaluating with Barnes-Hut on full meshes provides a practical workflow for large 3D geometries.

## C.7 Hyperlayer Design Rationale

The architecture of the communication hyperlayers is inspired by the linear solve step of traditional boundary-element methods. There, the strengths w associated with each Green’s function kernel are obtained by solving a linear system of the form $\begin{array} { r } { \pmb { A } \pmb { w }   =   \pmb { b } , } \end{array}$ where A corresponds to influence coefficients between Green’s functions and is typically square and dense; b are the boundary condition residuals in the $\pmb { w }   =   \mathbf { 0 }$ case. While future work could explore using this linear solve step, we choose to use this hyperlayer architecture instead for several reasons:

• A linear solve would dominate computational cost as the number of boundary faces grows, as in traditional boundary-element methods: a direct solve requires $\mathcal { O } ( N _ { s } ^ { \check { 3 } } )$ time, while unrolling an iterative solve through automatic differentiation requires storing every intermediate iterate in memory. Implicit differentiation via a custom vector–Jacobian product avoids storing iterates, but adds implementation complexity and yields approximate gradients when the forward solve is truncated.

• This linear solve step requires symbolic knowledge of the governing PDEs (to evaluate boundary condition residuals). This is not necessarily a problem, though it does increase implementation complexity, especially since the need for symbolics has so far been avoided in this architecture.

• Hyperlayers propagate boundary-condition values between boundaries. Consider an external aerodynamics problem posed with an explicit far-field “freestream” boundary mesh at a large finite distance from the body (rather than an implicit infinite far field as in Section C.3), where the freestream velocity is prescribed as a Dirichlet condition on the outer boundary. Without boundary-to-boundary communication, the near-field flow around the body would have to be driven directly by kernels evaluated from the distant outer boundary. With communication hyperlayers, the freestream boundary instead passes its state to the body surface, which then governs the near-field flow locally without requiring large long-range kernel weights.

## D Architecture Diagrams

Figure 5 illustrates the input-output mapping of a GLOBE model.

A set of scalar, dimensional reference lengths {ℓ<sub>i</sub>}, obtained through combinations of dimensional parameters in the governing equations (via Buckingham π theorem or domain expertise)

![](images/page_24_image_4.jpg)

Figure 5: The input-output mapping of a GLOBE model. Inputs consist of boundary meshes partitioned by boundary condition type, global scalar and vector parameters, reference length scales, and query point locations. Outputs are scalar and vector fields evaluated at the query points.

## E Detailed Background on Integral Boundary Layer Methods

For 2D aerodynamic flows without massive separation, specialized integral boundary layer (IBL) methods such as XFOIL and MSES by Drela [1989, 2007] provide an existence proof that dramatically faster and more accurate methods are possible. IBL methods decompose the flow into a thin boundary layer and an inviscid outer region, which are then coupled. The inviscid outer flow can be modeled as a potential flow (a linear homogeneous PDE) and discretized using the boundaryelement method (BEM), which represents only the boundary geometry rather than the entire volume [Martinsson, 2020]. This yields 100–1000× reductions in degrees of freedom and runtime relative to volumetric RANS, and on their target attached-flow problems IBL methods often achieve higher accuracy than RANS CFD [Coder and Maughmer, 2014, Morgado et al., 2016, Adler et al., 2022].

At high Reynolds numbers and with mostly attached flows, thin shear layer approximations apply, as described in detail by Drela [2013a, 2019]. The boundary layers when represented in integral form are governed by the von Kármán momentum integral equation, which is parabolic in the streamwise coordinate and hence far more tractable than the full RANS system, as in Drela [1989].

This boundary-centric formulation is the conceptual ancestor of GLOBE: explicitly decomposing the flow into boundary and outer regions, with global information transfer mediated through boundary-only integrals, is a powerful inductive bias that we adopt and extend. Unlike analytical IBL methods, however, GLOBE does not rely on closed-form decompositions specific to 2D attached flow; the kernel functions are learned end-to-end and the architecture extends naturally to 3D and to mixed boundary conditions. Extending classical IBL itself to 3D has long remained elusive despite considerable effort [Drela, 2013b, Zhang, 2022]; GLOBE sidesteps this difficulty by replacing analytical decomposition with learned kernel superposition.

## F Illustrations of Kernel Functions

In this appendix we visualize an example kernel function K, which aids in demonstrating some of the kernel’s key mathematical properties, as well as its expressive range. While the example shown here is in 2D for ease of visualization, all constructions and guarantees (translation/rotation/parity equivariance, discretization invariance, and far-field behavior) are identical in 3D; see Sections 2.2 to 2.3 for descriptions on the minor architectural changes associated with this.

Each figure shows a scalar field ϕ and a vector field u produced by K when evaluated from boundary face “sources” to a dense set of “target” points (Equation (2)) in physical space $( \mathbb { R } ^ { 2 } )$ The axes in all figures represent the x- and y-coordinates of the target points in nondimensional spatial coordinates (i.e., divided by the reference length ℓ, as discussed in Section C). For simplicity, and to facilitate a later discussion on symmetry, all visualizations use kernel functions that do not include any global scalars or global vectors as inputs; only per-source vectors (when present) are provided. The parameters of the kernel function’s learned Padé-approximant MLP core are their initial pseudorandomly generated values, and are the same for the kernels across all figures.

**Single source at the origin.** We begin with a single source at the origin. The source carries a vector-valued input (e.g., the unit normal of the boundary face, or a vector-valued boundary condition), which participates in the invariant feature construction (Section C.1) and later vector reprojection (Section C.4). Figure 6 shows the resulting fields, with the source denoted by a black dot and its associated vector-valued input denoted by a black arrow. The envelope in Section C.3 enforces two asymptotic properties: (i) self-influence vanishes at the origin via the $( 1 - e ^ { - \| \boldsymbol { r } _ { t s } \| ^ { 2 } } )$ factor, avoiding overly localized kernels; and (ii) influence decays as $\sim 1 / r$ in 2D and $\sim 1 / r ^ { 2 }$ in 3D as $\| \boldsymbol { r } _ { t s } \| \to \infty$ , ensuring bounded far-field behavior and stable spatial extrapolation.

![](images/page_25_image_5.jpg)

![](images/page_25_image_6.jpg)

Figure 6: Single-source kernel evaluation in 2D. The source (black dot) is located at the origin and carries a vector input (black arrow). The far-field envelope (Section C.3) drives self-influence to zero and enforces inverse-distance decay.

**Equivariance under translation and rotation.** If we translate and rotate all inputs (the source location and any associated vectors), the outputs translate and rotate exactly. This follows directly from using only the relative position vector $\boldsymbol { r } _ { t s } = ( \boldsymbol { x } _ { t } - \boldsymbol { x } _ { s } ) / \ell$ (Equation (2)) and invariant scalar features; rotational information is reintroduced solely via local reprojection (Section C.4). Because no global vectors or scalars are present and the single source vector in Figures 6 to 7 is vertical, the input set is invariant under the reflection $x \mapsto - x ,$ and parity equivariance therefore implies mirrorsymmetric outputs. Figure 7 shows the same single-source pattern after a rigid transformation of the inputs; the fields are correspondingly transformed, confirming exact translation- and rotationequivariance.

![](images/page_26_chart_1.jpg)

![](images/page_26_chart_2.jpg)

Figure 7: Equivariance demonstration. Rigidly translating/rotating the inputs (source point and its vector) rigidly translates/rotates the output fields without distortion (Section C.4).

**Breaking left-right symmetry with an additional vector.** Up to now, the configuration has one source-associated vector. The fields are left-right symmetric because, with no global vectors or scalars and a vertical source vector, the inputs are invariant under left-right reflection; parityequivariance then mandates symmetry. To explicitly break this invariance, we provide a second source-associated vector (here oriented toward the right), so the input set is no longer reflectionsymmetric. The resulting outputs need not be mirror-symmetric, as shown in Figure 8. This behavior follows from the invariant feature construction together with equivariant vector reprojection; the network receives no absolute coordinate frame, and directionality enters only through bases derived from the input vectors (Section C.4).

Note, however, that the resulting fields of Figure 8 are not simply a superposition of the kernel functions evaluated twice with different source-associated input vectors – the two input vectors mutually interact in a manner that is, in general, nonlinear with respect to the input vectors.

![](images/page_26_chart_6.jpg)

![](images/page_26_chart_7.jpg)

Figure 8: Adding a second source-associated vector breaks left-right symmetry, yielding richer, directional patterns (Section C.4).

**Necessary radial symmetry without vector information.** Conversely, if no source-associated vectors are provided, there is no directional information with which to break symmetry – this is a direct consequence of the symmetry principle described by Curie [1894]. The only geometric input is ${ r _ { t s } } ^ { \prime } \mathrm { s }$ magnitude, and the learned core only processes (rotationally invariant) scalars; therefore both ϕ and u must be radially symmetric. Figure 9 illustrates the resulting radially symmetric fields. Once again, this symmetry is a consequence of the model’s invariants rather than an explicit hand-coded constraint.

![](images/page_27_image_0.jpg)

![](images/page_27_chart_1.jpg)

Figure 9: With no source-associated input vectors, the scalar and vector outputs are necessarily radially symmetric. Directionality cannot be inferred without directional inputs.

**Superposition of multiple sources.** The final aggregation over sources (Equation (1)) linearly superimposes influences weighted by per-face strengths $w _ { s }$ and face areas $a _ { s }$ . Figure 10 shows four sources placed along a parametric curve, each with its own associated vector. To preserve total influence, each source’s effective strength is reduced $( \propto 1 / 4 )$ , mimicking the area scaling one would obtain from a coarser boundary discretization.

![](images/page_27_image_4.jpg)

![](images/page_27_chart_5.jpg)

Figure 10: Superposition from four sources placed along a parametric curve, with per-source strengths reduced to preserve total influence (cf. area weighting in Equation (1)).

**Refinement and discretization invariance.** Refining the parametric sampling to twenty sources (each again with reduced strength to maintain the same total) yields fields that closely match those in Figure 10. This mirrors mesh refinement in practice: as boundary faces are subdivided, areas $a _ { s }$ decrease and the weighted sum converges. In the limit of vanishing face areas, the discrete contraction in Equation $\begin{array} { r } { \widetilde { ( 1 ) } , \sum _ { s } w _ { s }   a _ { s }   \mathcal { K } _ { t s } , } \end{array}$ converges to the exact boundary surface integral $\begin{array} { r } { \int _ { \partial \Omega } w ( \pmb { x } _ { s } )   \mathcal { K } ( \pmb { x } _ { t } , \pmb { x } _ { s } )   \mathrm { d } A _ { s } } \end{array}$ . Figure 11 shows this convergence in action, empirically illustrating the discretization-invariance discussed in Equation (1).

![](images/page_28_chart_0.jpg)

![](images/page_28_chart_1.jpg)

Figure 11: Refinement of Figure 10 to twenty sources. Despite the increased sampling density, the summed fields converge, demonstrating discretization-invariance under face-area weighting (Equation (1)).

## Illustrations of Padé-Approximant MLPs

This appendix visualizes the functional behavior of randomly initialized Padé-approximant MLPs introduced in Section C.2. We use the notation Padé $[ N / D ]$ to denote a Padé MLP with numerator order N and denominator order D, mirroring mathematical convention from traditional polynomialbased Padé approximants.

To illustrate the diversity of functional forms that can be learned by Padé-approximant MLPs, Figure 12 shows 25 random initializations of a Padé [1/3] MLP. For comparison, Figure 13 shows 25 random initializations of a standard MLP with the same layer sizes and activations.

While both types of MLPs satisfy the universal approximation theorem, the classes of functions that these networks most readily express are quite different. We suggest that the functional forms expressed by Padé-approximant MLPs may be better suited for representing typical Green’s functions arising in physics-based PDEs.

![](images/page_28_chart_7.jpg)

Figure 12: 25 random initializations of $\mathsf { a } \; \mathbb { R } ^ { 1 } \to \mathbb { R } ^ { 1 }$ Padé $[ 1 / 3 ]$ MLP with layer sizes [1, 64, 64, 1] and SiLU activations on each subnetwork, with each network represented as a different line.

![](images/page_29_chart_0.jpg)

Figure 13: 25 random initializations of a $\mathbb { R } ^ { 1 } \rightarrow \mathbb { R } ^ { 1 }$ standard MLP with layer sizes [1, 64, 64, 1] and SiLU activations, with each network represented as a different line.

## H Discussion of GLOBE’s Mathematical Properties

We now formally establish that GLOBE satisfies the design desiderata of Section 1.3.

**Translation-equivariance.** All positional information enters the kernel through the relative position $\boldsymbol { r } _ { t s } \; = \; ( \boldsymbol { x } _ { t }   -   \boldsymbol { x } _ { s } ) / \ell$ (Equation (2)). Under translation ${ \pmb x } \; \mapsto \; { \pmb x } \; { \pmb + } \; { \pmb c } ,$ we have $r _ { t s } \mapsto$ $\big [ ( { \pmb x } _ { t } + { \pmb c } ) - ( { \pmb x } _ { s } + { \pmb c } ) \big ] / \ell   =   { \pmb r } _ { t s }$ , unchanged. All subsequent operations depend only on $\boldsymbol { r } _ { t s }$ and other translation-invariant quantities (normals, boundary data), so translating all inputs translates outputs identically.

**Rotation-equivariance.** The kernel processes only rotationally invariant scalars: magnitudes smoothlog(kv<sub>i</sub>k) and pairwise angles via Legendre polynomials. Physical vectors are reconstructed by reprojecting onto local bases derived from input vectors (Section C.4). Under rotation R, each input vector transforms as $\boldsymbol { v } _ { i } \; \mapsto \; \mathcal { R } \boldsymbol { v } _ { i }$ , but magnitudes and angles remain invariant. The basis vectors transform as $\pmb { b } _ { j } \mapsto \mathscr { R } \pmb { b } _ { j }$ , and the reprojection $\textstyle \sum _ { j } c _ { j } { \pmb b } _ { j } { \: \mapsto \: } \sum _ { j } c _ { j } ( { \cal R } { \pmb b } _ { j } ) { \: = \: } { \cal R } \left( \sum _ { j } c _ { j } { \pmb b } _ { j } \right)$ <sub>yields</sub> exact equivariance. The final calibration (linear for vectors) preserves this property.

**Parity-equivariance.** The architecture respects parity when the optional tangential/vortex basis vectors $- e _ { \theta }$ in 2D and $e _ { \phi }$ in 3D – are disabled (these are pseudovectors), as is the default. With only true vectors in the reprojection basis (radial, axis, dipole directions), all bases transform correctly under reflection, and the Legendre polynomial features are parity-even. Full parity preservation including tangential bases requires tracking vector vs. pseudovector semantics (Section C.4); this is left as future work. Tangential bases are disabled in every reported configuration. AirFRANS uses dense evaluation, so its predictions come from the parity-equivariant dense path; DrivAerML uses the approximate hierarchical path, for which we have not measured an empirical parity tolerance.

**Numerical checks and scope.** The arguments above establish equivariance of the dense construction in exact arithmetic. Separately, the reference implementation’s unit tests check translations, $\mathrm { ~ a ~ 6 0 ^ { \circ } ~ }$ rotation, and a Householder reflection for 2D and 3D scalar and vector cases; all 18 tests pass at $\mathtt { r t o l } = \mathtt { a t o l } = 1 0 ^ { - 5 }$ The Barnes-Hut path is not exactly rotation-equivariant at finite θ (Section C.6), and discretization-invariance below is an argument about the continuum limit: the decimation study of Section J.3 tests robustness to missing faces, not convergence under mesh refinement.

**Discretization-invariance.** The aggregation in Equation (1) weights each source by its face area $a _ { s } .$ . As the boundary mesh is refined with $a _ { s } \to 0$ , the discrete sum $\textstyle \sum _ { s } w _ { s } a _ { s } \mathcal { K } _ { t s }$ converges to the continuous boundary integral $\begin{array} { r } { \int _ { \partial \Omega } w ( \pmb { x } _ { s } ) \mathcal { K } ( \pmb { x } _ { t } , \pmb { x } _ { s } )   \mathrm { d } A _ { s } } \end{array}$ . The kernel itself is meshindependent (parameterized by continuous positions), so predictions converge to a well-defined limit as discretization is refined.

**Units-invariance.** All positional features are nondimensionalized by reference lengths $\ell _ { i } , \mathrm { A l l }$ input scalars and vectors must be dimensionless, a requirement that should be enforced during data preprocessing. Our implementation for the AirFRANS case study (Sections 3.1 and I.1) demonstrates one approach to ensuring this property. Kernel operations preserve dimensionlessness throughout, and physical units are recovered only during post-processing. Therefore, the entire forward pass operates in a unitless regime, guaranteeing units-invariance.

## I Experimental Details

## I.1 Preprocessing and Nondimensionalization Details

We use the preprocessed AirFRANS meshes and follow a strictly unitless pipeline. For each sample, we load the internal VTU and the two VTP boundaries (freestream and airfoil) and construct an explicit boundary mesh for the airfoil with a no\_slip BC using the face centers and normals. Let $U _ { \infty } ^ { - }$ denote the mean freestream velocity on the freestream boundary, with magnitude $\| U _ { \infty } \| ,$ , density $\rho \overset { \infty } { = } 1   \mathrm { k g / m ^ { 3 1 0 } }$ , and kinematic viscosity $\nu = 1 . 5 6 \times 1 0 ^ { - 5 }   \mathrm { m ^ { 2 } / s }$ . We define the dynamic pressure $\begin{array} { r } { \dot { | q } _ { \infty } = \frac { 1 } { 2 } \overset { \circ \cdot } { \rho } | \pmb { U } _ { \infty } | ^ { 2 } } \end{array}$ and compute the following nondimensional fields on the internal point set:

$$
\begin{aligned} { \frac { \pmb { U } } { | \pmb { U } _ { \infty } | } , \quad \frac { \Delta \pmb { U } } { | \pmb { U } _ { \infty } | } } & { { } = \frac { \pmb { U } - \pmb { U } _ { \infty } } { | \pmb { U } _ { \infty } | } , } \\ { C _ { p } } & { { } = \frac { p } { q _ { \infty } } , \qquad C _ { p t } = \frac { p + q } { q _ { \infty } } , \quad q = q _ { \infty } \left\| \frac { \pmb { U } } { | \pmb { U } _ { \infty } | } \right\| ^ { 2 } , } \\ { \ln \bigl ( 1 + \nu _ { t } / \nu \bigr ) } & { { } , \qquad \pmb { C } _ { F , \mathrm { s h e a r } } = \frac { 2 \nu   \pmb { S }   \hat { \pmb { n } } _ { w } } { q _ { \infty } } , } \end{aligned}
$$

where $\begin{array} { r } { \pmb { S } = \frac { 1 } { 2 } ( \nabla \pmb { U } + \nabla \pmb { U } ^ { T } ) } \end{array}$ is the symmetric strain-rate tensor and $\hat { n } _ { w }$ are per-point airfoil normals sampled at the surface-only points.

During training, we mask out all points in the dataset with obviously non-physical total pressures $( C _ { p t } \stackrel { \sim } { > } 1 . 0 2 )$ , as these denote significant violations of energy conservation – this affects 0.003% of points across the entire dataset.

Reference lengths provided to GLOBE are $\ell \; \in \; \{ c _ { \mathrm { r e f } } , \delta _ { F S } \}$ , where $c _ { \mathrm { r e f } }$ is the airfoil chord and $\delta _ { F S } = \sqrt { \nu   c _ { \mathrm { r e f } } / | U _ { \infty } | }$ is a freestream viscous thickness scale.

**On excluding signed distance fields.** While AirFRANS includes signed distance fields (SDFs), we deliberately exclude them as model input features. SDF features pose two fundamental problems in PDE surrogate modeling: (1) SDFs have no direct physical role in the governing equations, as they are purely geometric constructs. If proximity information were physically meaningful, better approaches would use fields derived from physical PDEs, such as the signed heat method of Feng and Crane [2024]. (2) More critically, SDFs are inherently non-smooth: gradients exhibit discontinuities at equidistant loci (medial axes/surfaces), violating the $C ^ { \infty }$ continuity that GLOBE’s kernel architecture maintains. The relative position $\boldsymbol { r } _ { t s }$ (Equation (2)) provides sufficient geometric information without these pathologies.

**On redundant output fields, gradients, and self-consistency.** Several output fields are not independent: for example, given velocity and $C _ { p }$ , one can infer $C _ { p t }$ (and conversely), and wall-shear vectors could be obtained from velocity gradients.<sup>11</sup> Therefore, it would be possible to implement a Sobolev-style objective to enforce these relationships implicitly through the loss.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">10<sub>While</sub> some secondary sources report $\rho   =   1 . 2 0 4   \mathrm { k g } / \mathrm { m } ^ { 3 }$ , the OpenFOAM cases in AirFRANS are configured with $\rho = 1$ . This choice preserves constant far-field total pressure, consistent with incompressible flow assumptions.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">11<sub>Specifically</sub>, one can differentiate the velocity field to obtain the velocity gradient tensor, apply the Newtonian constitutive relation to form the viscous stress tensor, and contract with the surface normal to obtain the wall-shear stress vector.</span></small>

However, we find that directly predicting both underlying and derived quantities yields measurably better accuracy and faster convergence, mirroring empirical observations in Sobolev training, where such redundancy stabilizes optimization and improves fidelity in sharp-gradient regions (e.g., near-wall shear). A further practical benefit is trustworthiness assessment during extrapolation: redundant channels enable lightweight “self-inconsistency” diagnostics at inference (e.g., comparing the explicitly predicted $C _ { p t }$ to the value implied by U and $C _ { p } )$ . Elevated self-inconsistency flags untrustworthy predictions, an important consideration for CAE workflows that is often underemphasized in ML surrogate literature. Conversely, computing derived quantities from a minimal set of primary fields via exact differential relations could further strengthen the physical inductive bias, and remains an interesting direction for future work.

## I.2 Hyperparameters and Training Details

**Implementation note: TensorDict data structure.** The reference implementation uses the TENSORDICT data structure developed by Bou et al. [2023] to pass data between components. GLOBE differs from most other ML architectures for PDEs in that it explicitly tracks tensorial semantics (distinguishing physical scalars from physical vectors) throughout the network, as required for rotational equivariance. Inputs and outputs of various components are therefore commonly dictionaries of scalars and vectors, rather than the single large concatenated tensor typical in other model architectures. This tends to result in many code patterns where an operation is performed for each tensor leaf of a dictionary, causing a speed penalty due to GPU kernel launch overhead. Fortunately, TENSORDICT allows such operations to be fused into a single launch, yielding significant speedups.<sup>12</sup>

**Implementation used for the reported results.** The reported AirFRANS models were trained with a pre-release implementation of GLOBE, while the Full and Scarce results are evaluated with the public NVIDIA PhysicsNeMo implementation (commit e3dae21a3 with two minor compatibility fixes). Because the public release reorders the internal kernel-network features, loading pre-release checkpoints requires only a deterministic permutation of each kernel network’s first-layer input columns and last-layer output rows. Under exact (θ = 0) float32 evaluation, the two implementations agree to within $\dot { 2 \times 1 0 ^ { - 4 } }$ relative error across all Full and Scarce metrics, matching to every reported digit; only the wall-shear rows of Table 11 differ, as their ground truth depends on the velocity-gradient reconstruction during preprocessing.

**Training protocol.** During training, we employ dynamic subsampling of prediction points: on each iteration, a limited number of prediction points are randomly chosen to be the query points for training (default: 2,048). The loss is a rotationally invariant per-field Huber objective<sup>13</sup> with scales $\big \{ \Delta \widetilde { U } / | U _ { \infty } | : 1 , \; C _ { p } \stackrel { \cdot } { : } 1 , \; C _ { p t } : 1 , \; \operatorname { l n } ( 1 + \nu _ { t } / \nu ) \stackrel { \cdot } { : } 5 , \; C _ { F , \operatorname { s h e a r } } \stackrel { \cdot } { : } 1 0 ^ { - 2 } \big \}$ , applied after masking invalid ground-truth entries. Optimization uses a combined optimizer: Muon by Jordan et al. [2024] for matrix-shaped parameters and RAdamW by Liu et al. [2021] for all other parameters, with ReduceLROnPlateau scheduling. The base learning rate of $1 0 ^ { - 3 }$ is scaled by $\sqrt { n _ { \operatorname { G P U } } n _ { q } / 2 0 4 8 } ,$ where $n _ { q }$ is the number of query points per iteration. This initial learning rate is set at the start of training and retained across checkpoint resumptions; for the Full and Scarce runs, which launched on 32 GPUs with $n _ { q } = 2 0 4 8 , \mathrm { i t   i s   } 1 0 ^ { - 3 } \times \sqrt { 3 2 } \approx 5 . 6 6 \times 1 0 ^ { - 3 }$ . The scheduler’s minimum learning rate is 1/64 of this scaled value $( 8 . 8 4 \times 1 0 ^ { - 5 } )$ . We train in float32, without automatic mixed precision, and use torch.compile in the max-autotune mode (i.e., including CUDA Graphs) for the Full and Scarce models. The Full and Scarce models were trained on NVIDIA H100 GPUs (Full: 32 GPUs, increased to 80 late in training; Scarce: 32 GPUs). Distributed data-parallel training is used when multiple GPUs are available, and parallelization experiments show near-linear scaling of train-time effective throughput with increasing accelerator count, even at the largest-benchmarked configuration with 128 GB200 GPUs. Validation follows the official split per regime and uses the official prediction set (i.e., without any subsampling or masking) for both the accuracy metrics and qualitative visualizations in Section 4.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">12<sub>In</sub> benchmarks on GB200 systems on the AirFRANS task (Section 3.1), TENSORDICT fused operations gave a 1.7× training-epoch speedup over an equivalent implementation using Python dictionaries, with torch.compile enabled in both cases.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">13<sub>Chosen</sub> to reduce sensitivity to any remaining numerical artifacts in the CFD training data; for vector fields, the Huber threshold is applied to the vector norm rather than componentwise to preserve rotational invariance.</span></small>

Table 6 lists all hyperparameters used in the main AirFRANS experiments. These values were selected through systematic but limited exploration: we compared 2-layer (128 neurons) versus 3-layer (64 neurons) architectures, swept learning rate over $\{ \mathrm { 1 0 ^ { - 2 } , 1 0 ^ { - 3 } , \vec { 1 } 0 ^ { - 4 } } \}$ , and explored three weight decay values. No extensive hyperparameter tuning was performed; the reported configuration represents a reasonable baseline rather than an exhaustively optimized setup, suggesting that further improvements may be possible with more thorough search. In total, these hyperparameters lead to a model with 117,282 trainable parameters.

Table 6: Hyperparameters for AirFRANS experiments. The learning-rate and hardware rows are those of the Full and Scarce runs.

| Hyperparameter | Value |
| --- | --- |
| Architecture |  |
| Number of communication hyperlayers (H) | 2 |
| Hidden layer sizes | [64, 64, 64] |
| Number of latent scalars per hyperlayer | 12 |
| Number of latent vectors per hyperlayer | 6 |
| Number of spherical harmonics (n<sub>harmonics</sub>) | 1 |
| Padé numerator order (N) | 2 |
| Padé denominator order (D) | 2 |
| Reference lengths | {c<sub>ref</sub>,δ<sub>FS</sub>} |
| Training |  |
| Query points per iteration | 2,048 |
| Boundary face downsampling ratio Learning rate (base) | 11.00-(3N×o √do3w2n≈sam5.p6l6in×g)10-3 |
| Weight decay | 10<sup>-4</sup> |
| Scheduler | ReduceLROnPlateau |
| Patience | 400 epochs |
| Factor | 0.5 |
| Min LR | 8.84 × 10<sup>-5</sup> (base LR/64) |
| Optimizer | Muon (matrices) + RAdamW (others) |
| Precision | float32 (no AMP) |
| Training hardware | NVIDIA H100, 32-80 GPUs |
| Huber loss delta | 1.0 |

## I.3 Computational Efficiency on AirFRANS

We report the execution cost of GLOBE during both training and inference. These are execution measurements of GLOBE alone, not a comparison with CFD or other surrogates.

**Training efficiency (AirFRANS).** Training was performed using distributed data parallelism; with the pre-release implementation, we observed near-linear throughput scaling when tested up to the largest-benchmarked configuration of 128 NVIDIA GB200 GPUs. This efficient scaling is enabled by the dense compute intensity of the $\mathcal { O } ( n _ { \mathrm { s r c } } ^ { 2 } )$ boundary-to-boundary interactions, which dominates communication overhead.

With the pre-release implementation on 40 GB200 GPUs and the Full split (Section 3.1), we record a training epoch time of 6.83 seconds, or 0.341 GPU-seconds per training sample across the 800 training cases. Validation is substantially faster because it requires only a forward pass without storing intermediate activations for backpropagation, taking 0.083 GPU-seconds per validation sample (at 2,048 subsampled query points). With the public NVIDIA PhysicsNeMo implementation (float32, 2,048 query points, leaf size 512), the Full-split epoch loop – including the validation pass, logging, and checkpointing – takes 16.9 seconds on 40 GB300 GPUs and 9.2 seconds on 80 GB300 GPUs.

**Inference efficiency (AirFRANS).** Full-field inference is slower than a training-time validation pass because it queries every vertex of the volume mesh $( { \sim } 1 8 0 \; \times \; 1 0 ^ { 3 }$ points) rather than a 2,048-point subsample. On a single GB200 GPU, the pre-release implementation requires 2.326 seconds per test case. On a single GB300 GPU in float32 $( \theta = 0 ,$ leaf\_size=512, prediction\_chunk\_size=32768), full-mesh inference takes 3.4 seconds per case with the public NVIDIA PhysicsNeMo implementation and 3.20 seconds with the pre-release implementation.

Inference memory footprint can be driven down to very low levels by chunking over query points. With the pre-release implementation and a chunk size of 128 points, peak memory consumption is held to approximately 700 MB, allowing deployment on consumer-grade hardware.

## J Extended Results

This appendix provides extended results including extrapolation task performance, qualitative visualizations, and non-watertight mesh experiments.

## J.1 Reynolds and Angle-of-Attack Extrapolation

Tables 7 and 8 report performance on the extrapolation tasks. GLOBE maintains strong accuracy even when evaluated on Reynolds numbers and angles of attack outside the training distribution.

Table 7: AirFRANS Reynolds (extrapolation) task: mean squared error on the official test cases, normalized by the training-set field variance as in Table 1; lower is better. External values are as reported in the cited works (not rerun). GLOBE values are single-run point estimates.

|  | M | ean Squared Er | ror, "Reynolds" | task |
| --- | --- | --- | --- | --- |
| Model | u¯x | u¯y | p¯ | p¯s |
| GLOBE (our work) | 0.0601 ×10<sup>-2</sup> | 0.0165 ×10<sup>-2</sup> | 0.0144 ×10<sup>-2</sup> | 0.0473 ×10<sup>-2</sup> |
| MLP [Bonnet et al., 2023] | 9.5050 ×10<sup>-2</sup> | 4.9240 ×10<sup>-2</sup> | 4.3000 ×10<sup>-2</sup> | 208.9800 ×10<sup>-2</sup> |
| GraphSAGE [Bonnet et al., 2023] | 7.5580 ×10<sup>-2</sup> | 3.4980 ×10<sup>-2</sup> | 3.8260 ×10<sup>-2</sup> | 17.9700 ×10<sup>-2</sup> |
| PointNet [Bonnet et al., 2023] | 9.4220 ×10<sup>-2</sup> | 7.1290 ×10<sup>-2</sup> | 4.0110 ×10<sup>-2</sup> | 20.1300 ×10<sup>-2</sup> |
| GUNet [Bonnet et al., 2023] | 8.3830 ×10<sup>-2</sup> | 5.2500 ×10<sup>-2</sup> | 4.4830 ×10<sup>-2</sup> | 20.5900 ×10<sup>-2</sup> |

Table 8: AirFRANS Angle of Attack (extrapolation) task: mean squared error on the official test cases, normalized by the training-set field variance as in Table 1; lower is better. External values are as reported in the cited works (not rerun). GLOBE values are single-run point estimates.

<table><tr><td rowspan="2">Model</td><td colspan="4">Mean Squared Error, “Angle of Attack&quot; task</td></tr><tr><td> $\bar { u } _ { x }$ </td><td> $\bar { u } _ { y }$ </td><td>p</td><td> $\bar { p } _ { s }$ </td></tr><tr><td>GLOBE (our work)</td><td> ${ \bf 0 . 4 1 5 8 } \times 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 2 1 1 6 \times } 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 3 5 3 6 \times } 1 0 ^ { - 2 }$ </td><td> $\mathbf { 1 . 2 6 6 5 \times } 1 0 ^ { - 2 }$ </td></tr><tr><td>MLP [Bonnet et al., 2023]</td><td> $6 . 9 6 5 0 \times 1 0 ^ { - 2 }$ </td><td> $1 0 . 6 3 0 0 \times 1 0 ^ { - 2 }$ </td><td> $1 1 . 7 1 1 0 \times 1 0 ^ { - 2 }$ </td><td> $8 7 . 6 2 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GraphSAGE [Bonnet et al., 2023]</td><td> $4 . 4 3 5 0 \times 1 0 ^ { - 2 }$ </td><td> $9 . 4 0 0 0 \times 1 0 ^ { - 2 }$ </td><td> $1 0 . 9 0 8 0 \times 1 0 ^ { - 2 }$ </td><td> $7 6 . 3 8 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>PointNet [Bonnet et al., 2023]</td><td> $8 . 6 8 0 0 \times 1 0 ^ { - 2 }$ </td><td> $1 5 . 7 9 6 0 \times 1 0 ^ { - 2 }$ </td><td> $1 6 . 2 3 7 0 \times 1 0 ^ { - 2 }$ </td><td> $5 8 . 4 6 0 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GUNet [Bonnet et al., 2023]</td><td> $5 . 6 8 9 0 \times 1 0 ^ { - 2 }$ </td><td> $1 0 . 3 4 2 0 \times 1 0 ^ { - 2 }$ </td><td> $1 4 . 8 8 7 0 \times 1 0 ^ { - 2 }$ </td><td> $6 9 . 6 7 0 0 \times 1 0 ^ { - 2 }$ </td></tr></table>

## J.2 Qualitative Field Visualizations

Figures 14 to 17 show GLOBE predictions on official test cases from each of the four tasks, demonstrating sharp boundary-layer gradients, coherent wake structures, and maintained accuracy even under extrapolation.<sup>14</sup>

## J.3 Non-Watertight Mesh Training

A critical challenge in industrial CAE workflows is the preprocessing required to prepare CAD geometry for simulation. In many cases, defeaturing (the manual removal or simplification of small geometric features) is the most time-consuming step in traditional simulation pipelines. Even after defeaturing, practitioners frequently encounter issues with non-watertight meshes: small gaps, overlapping faces, or topological inconsistencies that cause traditional CFD solvers to fail or require further manual intervention. For ML surrogates to achieve practical deployment in industry, they must be robust to such geometric imperfections rather than requiring the idealized meshes typical of academic benchmarks.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">14<sub>Test</sub> cases were selected systematically (first in alphabetical order for Full/Scarce; first low-Reynolds and first high-AoA sample for extrapolation splits) rather than cherry-picked for low error.</span></small>

![](images/page_34_image_0.jpg)

Figure 14: GLOBE model predictions on the first test case of the Full split. Rows show the nondimensional velocity magnitude $| U | / | U _ { \infty } |$ , pressure coefficient $C _ { p } ,$ and turbulent viscosity ratio $\nu _ { t } / \nu ;$ columns show ground truth, GLOBE prediction, and error (prediction minus truth). Each field and each error uses a fixed color range, shared with Figure 15. Insets zoom in on the leading edge for $| U | / | U _ { \infty } |$ and $C _ { p } ,$ , and on the trailing edge and wake for $\nu _ { t } / \nu .$

We expect GLOBE to tolerate boundary mesh imperfections because of its boundary-elementmethod-like formulation. Because the kernel evaluation treats each boundary face centroid as an independent source point, with influences aggregated via area-weighted summation (Equation (1)), the architecture has no explicit dependence on topological connectivity, shared vertices, or edge relationships between faces. Unlike volume-mesh-based methods or graph neural networks that rely on explicit connectivity, GLOBE operates on a cloud of oriented surface elements. This suggests that small gaps, overlaps, or topological defects should degrade performance gracefully rather than catastrophically.

To test this hypothesis, we trained a model on the Full split after corrupting each training airfoil’s boundary mesh in two steps: (1) randomly deleting 50% of the boundary faces, and (2) doubling the area of each remaining face by scaling its vertices radially outward from its centroid, preserving the total boundary area in Equation (1). The mesh is passed to the model as an unordered set of faces without connectivity.

This perturbation introduces both large gaps where faces were removed and self-intersections and disconnected edges where the remaining faces were expanded, yielding non-watertight meshes that standard mesh-based CFD solvers cannot accept without repair.

Despite this severe degradation of input quality, GLOBE produces reasonable predictions. Table 9 compares performance on the official test cases across three configurations: the standard Full model, the decimated-mesh model, and the Scarce model (included as a data-scarcity reference point). While errors increase under decimation (as expected when discarding half the boundary information), the model remains functional, with errors of the same order as the Scarce model’s.

![](images/page_35_image_0.jpg)

Figure 15: GLOBE model predictions on the first test case of the Scarce split (the same case as Figure 14). Rows show the nondimensional velocity magnitude $| U | / | U _ { \infty } | ,$ pressure coefficient $C _ { p } ,$ and turbulent viscosity ratio $\nu _ { t } / \nu ;$ columns show ground truth, GLOBE prediction, and error (prediction minus truth). Each field and each error uses a fixed color range, shared with Figure 14. Insets zoom in on the leading edge for $| U | / | U _ { \infty } |$ and $C _ { p } ,$ and on the trailing edge and wake for $\nu _ { t } / \nu$ . With 200 training samples (one-quarter of the Full split), the boundary-layer and wake profiles remain well resolved.

Table 9: Robustness to non-watertight meshes: GLOBE trained on severely decimated boundary meshes (50% of faces randomly removed, remaining faces doubled in area via vertex expansion, destroying topological connectivity) compared to baseline Full and Scarce models. Training uses decimated meshes; evaluation on the official test cases uses intact meshes. Metrics are casenormalized mean squared error, $E ^ { \mathrm { c a s e } }$ (Section K), as in Table 10.

<table><tr><td></td><td colspan="4">Mean Squared Error</td></tr><tr><td>Model</td><td> $\bar { u } _ { x }$ </td><td> $\bar { u } _ { y }$ </td><td> $\bar { p }$ </td><td> ${ \bar { p } } _ { s }$ </td></tr><tr><td>GLOBE (Full)</td><td> $0 . 0 0 4 7 \times 1 0 ^ { - 2 }$ </td><td> $0 . 0 0 3 9 \times 1 0 ^ { - 2 }$ </td><td> $0 . 0 0 3 1 \times 1 0 ^ { - 2 }$ </td><td> $0 . 0 0 3 9 \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GLOBE (Full, decimated)</td><td> $\mathbf { 0 . 0 5 1 0 } \times 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 4 0 2 } \times 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 3 1 1 \times } 1 0 ^ { - 2 }$ </td><td> $\mathbf { 0 . 0 3 3 6 } \times 1 0 ^ { - 2 }$ </td></tr><tr><td>GLOBE (Scarce)</td><td> $0 . 0 2 0 8 \times 1 0 ^ { - 2 }$ </td><td> $0 . 0 1 8 0 \times 1 0 ^ { - 2 }$ </td><td> $0 . 0 2 8 6 \times 1 0 ^ { - 2 }$ </td><td> $0 . 0 3 9 2 \times 1 0 ^ { - 2 }$ </td></tr></table>

Figure 18 shows a representative test case predicted by the decimated-mesh model. Even when trained exclusively on meshes with 50% missing faces and severe topological defects, the model recovers coherent flow structures, sharp boundary-layer gradients, and physically plausible wakes. This suggests that GLOBE may tolerate minor geometric imperfections in CAD-derived meshes.

Beyond handling defeaturing artifacts, this decimation robustness also provides a near-term path to scalability for large-scale 3D datasets. Training on heavily downsampled boundary meshes does not catastrophically degrade accuracy, which is useful when scaling to 3D geometries with millions of boundary faces.

![](images/page_36_image_0.jpg)

Figure 16: GLOBE model predictions on a test case from the Reynolds extrapolation split. Rows show ground truth, GLOBE predictions, and error; columns show velocity magnitude, pressure, and turbulent viscosity in dimensional units. Ground-truth and predicted fields share a color scale within each column, while the error panels use a separate scale per figure. Here, the largest errors occur in the boundary layer and thin wake.

![](images/page_37_image_0.jpg)

Figure 17: GLOBE model predictions on a test case from the AoA extrapolation split. Rows show ground truth, GLOBE predictions, and error; columns show velocity magnitude, pressure, and turbulent viscosity in dimensional units. Ground-truth and predicted fields share a color scale within each column, while the error panels use a separate scale per figure. At this angle of attack, just above the training range, the model captures the leading-edge suction peak and shifted stagnation point, with the largest errors concentrated in the suction peak, upper-surface boundary layer, and thickened wake.

![](images/page_38_image_0.jpg)

Figure 18: GLOBE model predictions on a test case when trained on severely decimated meshes (50% boundary face removal). Rows show ground truth, GLOBE predictions, and error; columns show velocity magnitude, pressure, and turbulent viscosity in dimensional units. Truth and prediction share a color scale per field; error panels use their own scale, which differs between figures. Despite training exclusively on topologically invalid meshes with massive gaps and intersections, the model recovers the main flow features.

## K AirFRANS Error-Metric Definitions

For field $j$ and C test cases, the case-normalized score is

$$
E _ { j } ^ { \mathrm { c a s e } } = \frac { 1 } { C } \sum _ { c = 1 } ^ { C } \frac { \mathrm { M S E } _ { c , j } } { s _ { c , j } ^ { 2 } } ,\tag{11}
$$

where $\mathrm { M S E } _ { c , j }$ is the pointwise mean squared error of field $j$ over the evaluation nodes of case $c _ { \flat }$ and $s _ { c , j }$ is the sample standard deviation of the ground-truth field over those nodes. The released AirFRANS evaluator instead normalizes targets by a training-global mean $\mu _ { \mathrm { t r a i n } , j }$ and population standard deviation $\sigma _ { \mathrm { t r a i n } , j } ,$ pooled over all points of the training statistic subset; the mean cancels from prediction errors, giving

$$
E _ { j } ^ { \mathrm { r e f } } = \frac { 1 } { C } \sum _ { c = 1 } ^ { C } \frac { \mathrm { M S E } _ { c , j } } { \sigma _ { \mathrm { t r a i n } , j } ^ { 2 } } .\tag{12}
$$

For surface pressure, the numerator is restricted to surface nodes, while the denominator remains the training-set volume-pressure variance. Both evaluators use the official test cases, all original volume-mesh nodes, the same surface masks, and equal weighting of cases; the denominator is the only material difference. $E ^ { \mathrm { c a s e } }$ is invariant to any case-dependent rescaling of the fields, since the scale cancels between numerator and denominator, whereas $E ^ { \mathrm { r e f } }$ is not; we therefore computed E<sup>ref</sup> directly in the released evaluator’s dimensional representation, from the same fixed predictions. The GLOBE rows of Tables 1, 2, 7 and 8 report $E ^ { \mathrm { r e f } }$ . Earlier versions of this work reported $E ^ { \mathrm { c a s e } }$ Table 10 lists those values for the same models, and Table 9 also uses $E ^ { \mathrm { c a s e } }$ . Published baselines use the released evaluator’s denominator, so only $E ^ { \mathrm { r e f } }$ is compared with them: under $E ^ { \mathrm { c a s e } }$ , for example, GLOBE’s AoA volume-pressure error appears close to the best baseline’s, whereas under $E ^ { \mathrm { r e f } }$ it is roughly 31× lower. MARIO and enf2enf also use training-global output normalization in their released pipelines, but exact statistic subsets and other preprocessing choices are not controlled across repositories, so this aligns the error denominator only.

Table 10: Case-normalized scores $E ^ { \mathrm { c a s e } }$ (Equation (11)) of the GLOBE models in Tables 1, 2, 7 and 8; lower is better.

| Task | u¯x | u¯y | p¯ | p¯s |
| --- | --- | --- | --- | --- |
| Full | 0.0047 ×10<sup>-2</sup> | 0.0039 ×10<sup>-2</sup> | 0.0031 ×10<sup>-2</sup> | 0.0039 ×10<sup>-2</sup> |
| Scarce | 0.0208 ×10<sup>-2</sup> | 0.0180 ×10<sup>-2</sup> | 0.0286 ×10<sup>-2</sup> | 0.0392 ×10<sup>-2</sup> |
| Reynolds | 0.1897 ×10<sup>-2</sup> | 0.0811 ×10<sup>-2</sup> | 0.2446 ×10<sup>-2</sup> | 0.2903 ×10<sup>-2</sup> |
| AoA | 0.9706 ×10<sup>-2</sup> | 1.1928 ×10<sup>-2</sup> | 11.3786 ×10<sup>-2</sup> | 21.8215 ×10<sup>-2</sup> |

## L Physically Nondimensionalized Performance Metrics

As discussed in Section 4.1, the primary results in Tables 1 to 2 normalize errors by training-set field variances (Section K) to enable comparison with values reported by prior work on AirFRANS. However, this approach obscures physical meaning. Here we report performance using proper physical nondimensionalization, where velocity fields are normalized by the freestream velocity magnitude $| U _ { \infty } |$ , pressure by the dynamic pressure $\textstyle { \frac { 1 } { 2 } } \rho | { \pmb U } _ { \infty } | ^ { 2 }$ (yielding the pressure coefficient $\dot { C _ { p } \mathrm { j } }$ and turbulent viscosity by the kinematic viscosity $\nu .$

Table 11 presents mean squared error (MSE) and mean absolute error (MAE) on the official test cases of both the Full and Scarce splits using these physically meaningful nondimensional quantities. Unlike Tables 1 to 2, values are reported without the ${ \times } 1 0 ^ { - 2 }$ multiplier (which was used in the main tables only for consistency with AirFRANS reporting style). We report MAE as the primary metric: it provides direct physical interpretability in the base units of each field. For example, an MAE of $2 . \dot { 1 } \times 1 0 ^ { - 3 }$ on $\overline { { C _ { p } ^ { - } } }$ indicates that typical errors are ±0.0021 in pressure coefficient – immediately meaningful to practitioners. In contrast, MSE values require taking the square root for physical interpretation, and overweight outliers in ways that may not align with engineering significance.

Table 11: GLOBE model performance on the official AirFRANS test cases, reported using physical nondimensionalization. All fields are nondimensionalized by physical characteristic scales $\dot { ( | \boldsymbol { U } _ { \infty } | }$ for velocity, $\textstyle { \frac { 1 } { 2 } } \rho | U _ { \infty } | ^ { 2 }$ for pressure). These metrics provide physically interpretable performance assessment, in contrast to the variance-normalized metrics in Tables 1 to 2. The shear-stress ground truth is derived from velocity gradients and wall normals, so it depends on the gradient reconstruction; the $C _ { F , \mathrm { s h e a r } }$ values use the public implementation’s preprocessing.

<table><tr><td rowspan="3">Field</td><td colspan="2">Full Dataset</td><td colspan="2">Scarce Dataset</td></tr><tr><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td></tr><tr><td colspan="5">Nondimensional velocity</td></tr><tr><td> $U _ { x } / | \pmb { U } _ { \infty } |$ </td><td> $9 . 5 3 \times 1 0 ^ { - 6 }$ </td><td> $1 . 5 7 \times 1 0 ^ { - 3 }$ </td><td> $4 . 5 3 \times 1 0 ^ { - 5 }$ </td><td> $2 . 3 8 \times 1 0 ^ { - 3 }$ </td></tr><tr><td> $U _ { y } / | \pmb { U } _ { \infty } |$ </td><td> $5 . 4 5 \times 1 0 ^ { - 6 }$ </td><td> $1 . 1 4 \times 1 0 ^ { - 3 }$ </td><td> $4 . 6 2 \times 1 0 ^ { - 5 }$ </td><td> $2 . 1 1 \times 1 0 ^ { - 3 }$ </td></tr><tr><td colspan="5">Pressure coefficient</td></tr><tr><td> $C _ { p }$ </td><td> $3 . 4 9 \times 1 0 ^ { - 5 }$ </td><td> $2 . 0 7 \times 1 0 ^ { - 3 }$ </td><td> $1 . 3 0 \times 1 0 ^ { - 3 }$ </td><td> $5 . 0 2 \times 1 0 ^ { - 3 }$ </td></tr><tr><td> $C _ { p } \; ( \mathrm { s u r f a c e \; o n l y } )$ </td><td> $1 . 0 6 \times 1 0 ^ { - 4 }$ </td><td> $3 . 7 1 \times 1 0 ^ { - 3 }$ </td><td> $6 . 0 4 \times 1 0 ^ { - 3 }$ </td><td> $1 . 0 9 \times 1 0 ^ { - 2 }$ </td></tr><tr><td> $C _ { p t }$ </td><td> $2 . 5 9 \times 1 0 ^ { - 5 }$ </td><td> $1 . 7 3 \times 1 0 ^ { - 3 }$ </td><td> $5 . 1 9 \times 1 0 ^ { - 4 }$ </td><td> $3 . 4 1 \times 1 0 ^ { - 3 }$ </td></tr><tr><td> $C _ { p t } \; ( \mathrm { s u r f a c e \; o n l y } )$ </td><td> $1 . 5 4 \times 1 0 ^ { - 4 }$ </td><td> $5 . 0 8 \times 1 0 ^ { - 3 }$ </td><td> $8 . 3 2 \times 1 0 ^ { - 3 }$ </td><td> $1 . 4 7 \times 1 0 ^ { - 2 }$ </td></tr><tr><td colspan="5">Turbulent viscosity ratio</td></tr><tr><td> $\ln ( 1 + \nu _ { t } / \nu )$ </td><td> $1 . 9 7 \times 1 0 ^ { - 3 }$ </td><td> $8 . 3 0 \times 1 0 ^ { - 3 }$ </td><td> $6 . 2 4 \times 1 0 ^ { - 3 }$ </td><td> $1 . 4 0 \times 1 0 ^ { - 2 }$ </td></tr><tr><td colspan="5">Skin friction coefficient (surface only)</td></tr><tr><td> $C _ { F , \mathrm { s h e a r } , x }$ </td><td> $1 . 0 7 \times 1 0 ^ { - 8 }$ </td><td> $3 . 7 8 \times 1 0 ^ { - 5 }$ </td><td> $5 . 4 3 \times 1 0 ^ { - 8 }$ </td><td> $7 . 1 7 \times 1 0 ^ { - 5 }$ </td></tr><tr><td> $C _ { F , \mathrm { s h e a r } , y }$ </td><td> $1 . 8 6 \times 1 0 ^ { - 8 }$ </td><td> $4 . 8 4 \times 1 0 ^ { - 5 }$ </td><td> $1 . 4 0 \times 1 0 ^ { - 7 }$ </td><td> $9 . 4 4 \times 1 0 ^ { - 5 }$ </td></tr></table>

**Interpretation.** These physically nondimensionalized metrics reveal GLOBE’s strong performance in aerodynamically meaningful terms. On the Full split, velocity MAE is $\sim 1 . 4 \stackrel { \sim } { \times } 1 0 ^ { - 3 }$ (0.14% of freestream), pressure coefficient MAE is $2 . 1 \times 1 0 ^ { \bar { - } 3 }$ in the volume and $3 . 7 \times 1 0 ^ { - 3 }$ on the surface, and skin friction MAE is $\sim   4 . 3 \times 1 0 ^ { - 5 } .$ The Scarce split shows graceful degradation with roughly 2–3× higher MAE errors despite 4× less training data. These pointwise errors do not by themselves establish the accuracy of integrated design quantities such as lift, drag, or pitching moment, which we did not evaluate on AirFRANS.

In contrast, the variance-normalized metrics in Tables 1 to 2 obscure this physical interpretation: without knowing dataset statistics, one cannot infer whether a given error magnitude corresponds to 0.1%, 1%, or 10% physical error. This demonstrates why physical nondimensionalization should be standard practice for ML surrogates in engineering domains, and is indeed longstanding practice in the fluid dynamics literature.

## M DrivAerML: 3D Car Aerodynamics

**Data.** DrivAerML [Ashton et al., 2024] is a public dataset of 500 scale-resolving CFD simulations of parametrically varied DrivAer cars in a wind tunnel, with ∼8.8 M surface cells and ∼150 M volume cells per car. We train on 400 cars and report errors on 34 held-out validation cars. The car body and wheels are stationary no-slip walls; the floor is slip upstream of $x = - 2 . 3 4$ m and no-slip downstream.

**Models.** Separate surface and volume GLOBE models share one architecture: the car, the slip floor patch, and the no-slip floor patch are separate boundary partitions; the kernel networks have [512, 512, 512] hidden layers, with 16 latent scalars and 8 latent vectors per hyperlayer and 4 spherical-harmonic terms; there are 2 communication hyperlayers; and the dual-tree Barnes-Hut acceleration (Section C.6) runs at $\theta   =   1 . 5$ with target-side expansion enabled. Each model has 12.2M parameters. The surface model predicts pressure and wall-shear stress at surface cells, with an area-weighted loss; the volume model predicts velocity, pressure, and turbulent viscosity at volume cells, with loss weights 1.25, 0.67, and 0.1. At each training step, both models take a random sample of 50 000 car-surface faces plus the two floor patches as boundary input and evaluate 50 000 sampled prediction points per car; at inference, the 50 000-face boundary sample is drawn once per car with a fixed seed while all surface or volume cells are queried in 50 000-point chunks. Training uses a

Huber loss, Muon for matrix-shaped parameters and AdamW for the rest, a learning rate of $3 \times 1 0 ^ { - 3 }$ that decays by 10× every 200 epochs, and weight decay $1 0 ^ { - 4 }$ , in bfloat16 with torch.compile. Each model trains on one node of 4 GB300 GPUs for about 49 h (3.84 s per step, median), until the learning rate reaches its floor after about 430 epochs; the checkpoint with the lowest validation loss is kept.

**Baseline.** Transolver [Wu et al., 2024] is trained on the same data, as separate surface and volume models with the same checkpoint selection, using 16 layers of width 512 (47.2M parameters per model), 100 000 points per step in float32, and up to 500 epochs.

**Metrics.** For each validation car, we compute the relative $L _ { 2 }$ error of surface pressure and wallshear stress over all surface cells, weighted by cell area, and of velocity and pressure over all volume cells, weighted equally, then average over the 34 cars. The drag coefficient is integrated from each car’s predicted surface pressure and wall-shear stress, and $R ^ { 2 }$ is computed across the 34 cars.

Table 12: DrivAerML validation errors over 34 held-out cars: mean relative $L _ { 2 }$ error (%) of surface pressure $p _ { s }$ , wall-shear stress $\tau _ { w } ,$ volume velocity U, and volume pressure $p _ { v }$ (lower is better), and $R ^ { 2 }$ of the integrated drag coefficient $C _ { D }$ across cars (higher is better). Ensembles average the predictions of three seeds. Checkpoints are selected on the same cars.

| Model | p<sub>s</sub> | τ<sub>w</sub> | U | p<sub>v</sub> | R<sup>2</sup>(C<sub>D</sub>) |
| --- | --- | --- | --- | --- | --- |
| GLOBE, one seed | 8.87 | 9.67 | 8.29 | 6.74 | 0.976 |
| GLOBE, 3-seed ensemble | 7.67 | 8.67 | 7.36 | 5.89 | 0.959 |
| Transolver, one seed | 4.11 | 6.15 | 5.26 | 3.81 | 0.987 |
| Transolver, 3-seed ensemble | 3.88 | 5.97 | 4.97 | 3.57 | 0.989 |

**Results and cost.** Table 12 shows that GLOBE’s field errors are 1.5–2.2× those of Transolver, while both predict the drag coefficient with $R ^ { 2 } > 0 . 9 5$ . On one GB300 GPU, GLOBE predicts all surface cells of a car in about 165 s and all volume cells in about 2750 s; the Transolver volume model takes about 475 s with the same prediction code. Figure 19 shows the surface predictions of Figure 2 from front and rear three-quarter views.

![](images/page_42_image_0.jpg)

Figure 19: The predictions of Figure 2 (same car, model, and color ranges) from front and rear three-quarter views.

## N Ablation Studies

This appendix reports two single-component ablation campaigns on the AirFRANS Scarce split (the fastest-to-train regime, with 200 training samples). The reported metric is the per-epoch total validation loss – the sum of the five scaled component losses optimized during training: $\Delta U / \left\| \pmb { U } _ { \infty } \right\|$ $C _ { p } , C _ { p _ { t } } , \ln ( 1   +   \nu _ { t } / \nu )$ , and $C _ { F , \mathrm { s h e a r } } ,$ with scale factors 1.0, 1.0, 1.0, 5.0, and 0.01 respectively. Lower is better. Both campaigns were run with the pre-release implementation of GLOBE (Section I.2). The two campaigns were run several weeks apart and are therefore each anchored to their own internal reference row rather than a shared global baseline; within each campaign, all rows share identical hardware, optimizer, and training-budget settings.

## N.1 Padé Kernel vs. MLP Kernel

Table 13 contrasts the reference Padé-approximant kernel network $( N   =   D   =   2 )$ with a plain MLP of equivalent width and depth. Among the substitutions we tested, this produces the largest degradation: in a single run, the standard-MLP variant trains unstably and fails to descend below an order-of-magnitude-higher loss plateau, inflating total validation loss by roughly 90×. Because the Padé-approximant block contains two independent MLPs $( \phi _ { n }$ and $\phi _ { d } )$ , it carries ∼2× the trainable parameters of the standard-MLP comparison at this width and depth. This ablation therefore shows that replacing the Padé network with a plain MLP of the same width and depth severely degrades training, though it does not isolate the mechanism (rational approximation, parameter count, conditioning, or optimization); the algebraic far-field decay is imposed by the envelope of

Section C.3 in both variants. Retraining an MLP-kernel GLOBE with stabilization (e.g., a lower learning rate or gradient clipping) would be a useful additional study.

Table 13: Padé vs. MLP kernel network on the AirFRANS Scarce split. Lower total validation loss is better.

| Configuration | Total validation loss |
| --- | --- |
| Reference GLOBE (Padé kernel) | 0.00159 |
| MLP kernel (no Padé) | 0.14144 |

## N.2 Hierarchical Acceleration: Opening Angle θ and Far-Field Target Expansion

Table 14 characterizes the accuracy of the dual-tree Barnes-Hut scheme as a function of the opening angle θ and the expand\_far\_targets flag. With expand\_far\_targets = False, both source and target sides of a far-field interaction are monopole-approximated; with expand\_far\_targets = True, the target side is evaluated at individual points while the source side retains the monopole approximation (see Section C.6 for definitions).

Table 14: Hierarchical-acceleration ablation on AirFRANS-scarce: opening angle θ and the expand\_far\_targets flag. The dense reference $( \theta   =   0 )$ recovers exact evaluation. Lower total validation loss is better.

| θ | expand_far_targets | Total validation loss |
| --- | --- | --- |
| 0 (dense reference) | - | 0.00162 |
| 0.5 | False | 0.01310 |
| 1.0 | False | 0.01964 |
| 0.5 | True | 0.00365 |
| 1.0 | True | 0.00311 |
| 2.0 | True | 0.00496 |

With expand\_far\_targets = False, even moderate opening angles increase validation loss by ∼8× at $\theta = 0 . 5$ and ${ \sim } 1 \dot { 2 } \times$ at $\theta = 1 . 0 ,$ indicating that approximating both source and target clusters by their centroids is too coarse on AirFRANS-scale meshes. With expand\_far\_targets = True, by contrast, total validation loss remains within 2–3× of the dense reference across $\theta \in$ {0.5, 1.0, 2.0} and varies little across that range; the small difference between $\theta   =   0 . 5$ (0.00365) and θ = 1.0 (0.00311) is within single-seed run-to-run variation.

Target-side expansion (expand\_far\_targets = True) is also used for the DrivAerML models in Section M. Source-side monopole approximation remains the dominant remaining error mechanism; lifting it to a higher-order multipole expansion (e.g., dipole, quadrupole) is left as future work.

## O Expanded Limitations

This appendix expands on the limitations summarized in the main-paper Conclusions (Section 5).

**Volumetric source terms and spatially varying coefficients.** The GLOBE architecture represents PDE solutions as superpositions of kernel evaluations from boundary faces, deliberately matching boundary-driven elliptic PDE structure (Section A). PDEs governed by interior source terms, spatially varying material coefficients, or distributed body forces are not captured by a boundary-only representation. In principle the architecture could be extended to handle such cases by introducing volumetric source “faces” as an additional BC partition with non-trivial 3D source data, but the current formulation does not do this and we have not evaluated it.

**Strongly nonlinear regimes.** GLOBE is nonlinear: its learned source representations, communication hyperlayers, and kernels are nonlinear functions of the geometry, boundary conditions, and global parameters, and only the final source aggregation is additive. Its inductive bias is nonetheless drawn from linear boundary-element structure, which suits flows where much of the domain is well-approximated by superpositions of localized influences (e.g., vorticity-free regions of subsonic external flow, well-approximated by linear potential flow, and weakly coupled boundary layers). We expect it to be less well-suited to regimes dominated by strongly nonlinear interactions: massive separation, deep stall, transonic shock-boundary-layer interactions, etc.

**Rigidity of the far-field decay envelope.** The Lamb-Oseen-style envelope (Equation (6)) hardcodes algebraic ∼ $1 / r ^ { d - 1 }$ decay, which matches the velocity fields induced by single-layer sources (equivalently, the leading-order behavior of double-layer/dipole potentials) for the elliptic PDEs we target (Laplace, Stokes, screened Helmholtz, etc.). While this is required for the Barnes-Hut far-field assumption to hold, it may be overly rigid for some PDEs – e.g., logarithmic 2D Laplace potentials or strongly anisotropic decays. We leave exploration of alternatives for future work.

**Distribution shifts in flow topology.** Even for mostly attached flows, large changes in global flow topology can move test cases far from the training distribution, which accounts for the higher errors on AoA extrapolation in Table 8 (Section 4.1).

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and Sections 1.3 and 2 state the contributions; the headline accuracy claims are quantified in Tables 1, 2 and 12, and the architectural-attribute claims are formally proved in Section H.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Answer: [Yes]

Justification: A dedicated Limitations paragraph in Section 5 discusses scope of evaluation (2D AirFRANS, plus a 3D DrivAerML validation study in which GLOBE trails a matched Transolver baseline), single-run point estimates, the absence of integrated force and moment metrics on AirFRANS, far-field decay envelope assumptions, $\left[ \mathcal { O } ( N _ { s } ^ { 2 }   +   N _ { s } N _ { t } ) \right.$ complexity scaling without hierarchical acceleration, and the expected weakness of the boundary-element inductive bias in strongly nonlinear regimes.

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

Justification: Section H provides formal proofs of translation-, rotation-, and parityequivariance, plus discretization- and units-invariance, with assumptions stated alongside each proof; supporting derivations are in Section C.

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

Justification: Sections I.1 and I.2 (Table 6) document the AirFRANS preprocessing, hyperparameters, and training protocol, and Section M documents the DrivAerML models, baseline, and evaluation; both datasets [Bonnet et al., 2023, Ashton et al., 2024] are public.

Guidelines:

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

Answer: [Yes]

Justification: The AirFRANS dataset [Bonnet et al., 2023] is publicly available; the GLOBE reference implementation is released open-source as part of NVIDIA PhysicsNeMo ([https://github.com/NVIDIA/physicsnemo](https://github.com/NVIDIA/physicsnemo), under examples/cfd/external\_aerodynamics/globe/), along with environment specifications and example training scripts.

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

Answer: [Yes]

Justification: AirFRANS splits (Section 3.1), hyperparameters (Table 6), and training details (Muon + RAdamW optimizer, Huber loss, float32 training; Section I.2) are specified alongside the DrivAerML splits, models, and training protocol (Sections 3.2 and M).

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

## Answer: [No]

Justification: Tables 1, 2, 7 and 8 report single-run point estimates per regime, matching prior AirFRANS literature (Table 12 adds three-seed ensembles on DrivAerML). Multi-seed error bars across all four AirFRANS regimes exceeded our compute budget, so we label AirFRANS results as single-run point estimates and draw no conclusions from small differences.

## Guidelines:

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

Justification: Section I.3 reports, for the pre-release implementation, training throughput on 40–128 NVIDIA GB200 GPUs (0.341 GPU-seconds per training sample), per-sample inference time (2.326 s on a single GB200), and chunked-inference memory (∼700 MB at chunk size 128), plus epoch and inference times of the public implementation on GB300 GPUs; Section M reports the DrivAerML training hardware and inference times on GB300 GPUs. The reported Full and Scarce models were trained on 32–80 NVIDIA H100 GPUs (Section I.2).

## Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The work develops PDE surrogate models for engineering simulation using only public synthetic CFD data; it does not involve human subjects or sensitive personal data. Like other aerodynamic analysis tools, the surrogate is dual-use, as noted in the Broader Impacts section; our intended use is open civil and scientific applications.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The Broader Impacts section discusses positive impacts (once validated on integrated design quantities, faster engineering design cycles in aerospace, automotive, and energy systems and reduced computational energy associated with traditional CFD) and notes that aerodynamic surrogates are inherently dual-use; our intended use is open civil and scientific applications.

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

Justification: The released artifact is a numerical surrogate for aerodynamic flowfields trained on public synthetic CFD data; it is neither a generative model with content-misuse risk nor a scraped dataset, so dedicated safeguards are not applicable.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: The AirFRANS [Bonnet et al., 2023] and DrivAerML [Ashton et al., 2024] datasets are cited at point of use; each is used in compliance with its license.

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

Justification: The new asset introduced is the GLOBE reference implementation; its architecture is documented in Section 2, hyperparameters in Table 6, training protocol in Section I.2, and preprocessing equations in Section I.1. The code is released open-source in NVIDIA PhysicsNeMo ([https://github.com/NVIDIA/physicsnemo](https://github.com/NVIDIA/physicsnemo), under examples/cfd/external\_aerodynamics/globe/), with a README and example scripts.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The work uses only public synthetic CFD data; no crowdsourcing or humansubjects research was conducted.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: As noted above, no human subjects were involved in this work, so IRB review was not applicable.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: LLMs are not a component of the core methods, models, or analyses presented in this paper; the GLOBE architecture is a kernel-based neural surrogate for PDEs.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.