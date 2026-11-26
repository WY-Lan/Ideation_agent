# Soft-Radial Projection for Constrained End-to-End Learning

**Philipp J. Schneider Daniel Kuhn**

EPFL

{philipp.schneider, daniel.kuhn}@epfl.ch

## Abstract

Constrained end-to-end learning trains neural networks whose outputs must satisfy feasibility constraints, such as resource, budget, or operational limits. While projection and optimization layers guarantee constraint satisfaction, boundarybased projections can introduce unfavorable optimization geometry: regions of the unconstrained output space are mapped to the same active face of the feasible set. This makes the resulting map locally rank-deficient, suppressing gradients in constrained directions and potentially impairing optimization—a bottleneck known as gradient saturation. We propose Soft-Radial Projection $( S R P ) ,$ a differentiable reparameterization layer that maps unconstrained network outputs into the relative interior of a convex feasible set by smoothly rescaling rays from a strictly feasible anchor point. Unlike hard radial or orthogonal projections, the resulting map is one-to-one and has a full-rank Jacobian almost everywhere, while guaranteeing strict feasibility. We prove that constrained networks equipped with SRP retain universal approximation guarantees. For polytopes and balls, the layer admits a closed-form forward pass, while for general convex sets, the ray–boundary intersection reduces to a one-dimensional search. Experiments on decision-focused learning benchmarks demonstrate strong solution quality at low computational cost, with particularly favorable results in portfolio optimization and substantially lower inference latency than differentiable optimization layers in the evaluated settings.

## 1 Introduction

Many decision-making systems operate under hard constraints during both training and deployment— for example, safety envelopes in autonomous driving, actuator limits in robotics [1], or budget and capacity constraints in operations. While neural networks are powerful function approximators, they are not inherently constraint-aware, and naive usage can lead to infeasible outputs precisely in scenarios where constraint violations have serious consequences. We formalize constrained learning objectives and propose a strict-interior projection layer that enforces feasibility by construction.

**Setup.** Let $\mathcal { Z } \subseteq \mathbb { R } ^ { d }$ be the input space, $\mathcal { Y } \subseteq \mathbb { R } ^ { n }$ the target space, and $\mathcal { C } \subseteq \mathbb { R } ^ { n }$ the feasible set of decisions, assumed closed and convex with a nonempty interior. This assumption is without loss of generality, as we can restrict the ambient space to the affine hull of the convex set and formulate all rank and Jacobian statements in the corresponding coordinates. Data are drawn from a distribution P on $\mathcal { Z } \times \mathcal { Y }$ with marginal $\mathbb { P } _ { Z }$ on $\mathcal { Z } .$ We define the policy space Π as the set of all measurable mappings $\pi : \mathcal { Z } \rightarrow \mathbb { R } ^ { n }$ that map an input z to a decision.

**Supervised learning.** Let $( z , y ) \sim \mathbb { P }$ . We learn an optimal policy by solving

$$
\left\{ \mathbb { E } _ { ( z , y ) \sim \mathbb { P } } \big [ \ell \big ( \pi ( z ) , y \big ) \big ] : \pi ( z ) \in \mathcal { C } \: \mathsf { f o r } \: \mathbb { P } _ { Z } \mathtt { - a . e . } \: z \right\} ,\tag{1}
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

where $\ell : \mathcal { C } \times \mathcal { Y } \rightarrow \mathbb { R }$ is a chosen loss. This formulation covers standard regression tasks as well as imitation learning, where the label y represents a hindsight-optimal decision $\pi ^ { \star } ( z )$ . In such cases, ℓ quantifies the distance to the optimal decision or a regret surrogate.

**Task-driven learning.** Without labels, we measure performance directly via a task cost $c : \mathcal { Z } { \times } \mathcal { C } \to$ R and optimize

$$
\operatorname* { m i n } _ { \pi \in \Pi } \quad \left\{ \mathbb { E } _ { z \sim \mathbb { P } _ { Z } } \big [ c \big ( z , \pi ( z ) \big ) \big ] : \pi ( z ) \in \mathcal { C } \; \mathsf { f o r } \; \mathbb { P } _ { Z } \mathtt { - a . e . } \; z \right\} .\tag{2}
$$

This formulation aligns the training objective with the downstream operational cost, thereby circumventing the potential objective mismatch inherent in surrogate supervised targets [2–5].

**Feasibility by construction.** A common way to enforce feasibility is to compose an unconstrained candidate map $g : \mathcal { Z } \to \mathbb { R } ^ { n }$ with a fixed constraint-enforcement map Proj : $\mathbb { R } ^ { n } \to { \mathcal { C } } ,$ yielding a feasible policy $\tilde { \pi } ( z ) = \operatorname { P r o j } ( g ( z ) )$ . This avoids penalties and post-hoc repair, but the geometry of Proj strongly affects optimization. Boundary-valued maps, such as orthogonal projections or hard radial/gauge projections, enforce feasibility by collapsing infeasible points onto ∂C. As a result, they are typically many-to-one outside the feasible set and can induce rank-deficient Jacobians, suppressing gradient components in the collapsed directions.

The standard example is the orthogonal projection $\begin{array} { r } { P ( u ) = \arg \operatorname* { m i n } _ { v \in \mathcal { C } } \| u - v \| ^ { 2 } } \end{array}$ . Related hard radial and gauge-based layers project along rays from an interior anchor to the boundary [6–8]. These constructions are computationally attractive and form an important basis for our work. However, these maps remain many-to-one outside the feasible set: hard radial and gauge-based projections collapse points along exterior rays, while orthogonal projection collapses points along outward normal directions. Consequently, the gradient-saturation phenomenon illustrated in Figure 1 is not specific to the orthogonal projection.

![](images/page_1_chart_6.jpg)

(a) Orthogonal projection $P ( u )$

![](images/page_1_image_8.jpg)

(b) Soft-radial projection $p ( u )$ into Int(C).

Figure 1: Impact of projection geometry on optimization. Comparison of (a) Orthogonal and (b) Soft-Radial Projection on a 2D constrained task (target ×). Main plots visualize the trajectory of the unconstrained candidate (◦) versus the feasible decision (+). Insets show the coordinate grid warping (A) and training loss (B). Soft-radial projection preserves nonzero radial derivatives for infeasible inputs.

**Soft-Radial Projection to the interior.** We propose Soft-Radial Projection (SRP), a strict-interior alternative to hard radial clipping. Starting from the same ray-based geometry as gauge and radial projection layers, SRP replaces boundary clipping with a soft radial contraction that maps every u ∈ R<sup>n</sup> into Int(C). Under mild assumptions, the resulting map is injective, defines a homeomorphism $p : \mathbb { R } ^ { n } \to { \widehat { \operatorname { I n t } ( { \mathcal { C } } ) } }$ , and has an invertible Jacobian wherever it is differentiable, avoiding the manyto-one collapse of hard radial, gauge-based, and orthogonal projections. For polytopes and balls, SRP admits a closed-form forward pass, while for general convex sets, the ray–boundary intersection reduces to a one-dimensional search.

**Related work.** The challenge of obtaining feasibility guarantees for neural networks has attracted broad interest, from safety-critical control [9] to decision-focused analytics [10]. Existing methodologies split into optimization-based layers [e.g., 11–13], which differentiate through iterative solvers, and constructive layers that enforce feasibility by design [e.g., 14–16, 8]. Most closely related are rayand gauge-based constructive layers, such as RAYEN [8] and the ray-projection method of Konstantinov and Utkin [14], which also exploit radial geometry. Our contribution is to replace hard boundary clipping with a strict-interior homeomorphic reparameterization, preserving the computational appeal of ray-based enforcement while avoiding the rank-deficient projection Jacobians induced by clipping. A detailed comparison is provided in Appendix A.

**Contributions.** Our main contributions are:

• We introduce Soft-Radial Projection (SRP), a ray-based enforcement layer for closed convex sets that replaces boundary clipping with a homeomorphic reparameterization of $\mathbb { R } ^ { n }$ onto Int(C).

• We prove that SRP has an invertible Jacobian almost everywhere and establish value equivalence, interior stationarity, bounded-latent value gaps, and constrained universal approximation.

• We demonstrate strong solution quality at low computational cost on decision-focused learning benchmarks, with particularly favorable results in portfolio optimization.

We proceed by formally introducing the soft-radial projection mechanism.

**Notation.** We use $\| u \|$ for the Euclidean norm of vectors and $\| A \|$ for the spectral norm of matrices. For functions $\psi : \hat { \mathcal { Z } } \stackrel { \cdot \cdot } { \rightarrow } \mathbb { R } ^ { n }$ , we denote the uniform norm by $\textstyle \| \psi \| _ { \infty } : = \operatorname* { s u p } _ { z \in \mathcal { Z } } \| \psi ( z ) \|$ . We write $\operatorname { I n t } ( { \mathcal { C } } )$ and $\partial \mathcal { C }$ for the interior and boundary of the feasible set. The Jacobian of a differentiable map ϕ is denoted by $J _ { \phi }$ . We reserve u for unconstrained vectors (pre-projection) and use x or $\pi ( z )$ for feasible vectors in $\mathcal { C }$

## 2 Soft-Radial Projection Layer

Many models output a raw vector in $\mathbb { R } ^ { n }$ that must satisfy hard constraints at inference time— $- e . g .$ , neural networks and decoders, control policies, differentiable optimization layers, or amortized solvers. We place a soft-radial projection $\stackrel { \circ } { l a y e r } p : \mathbb { R } ^ { n } \to \mathrm { I n t } ( \mathcal { C } )$ downstream of such modules so that, regardless of how the raw output is produced (even if infeasible), the final decision lies in the feasible set.

Concretely, we instantiate the unconstrained candidate $g$ as a parameterized map $g _ { \theta } : \mathcal { Z } \to \mathbb { R } ^ { n }$ $( e . g . , \mathbf { a }$ neural network). Given the raw output $u   =   g _ { \theta } ( z )$ , we set the policy as $\pi _ { \theta }   =   p \circ g _ { \theta }$ which ensures $\pi _ { \theta } ( z ) \in \mathrm { I n t } ( { \mathcal C } )$ during training and deployment without penalty tuning or post-hoc repair. The learning objectives (1) and (2) are then instantiated by composing with $p$ $( \mathit { e . g . , } \: \ell ( \pi _ { \theta } ( z ) , y ) \: \mathrm { o r } \: c ( z , \pi _ { \theta } ( z ) ) )$ . This composition turns any base predictor into a constraintsatisfying model while keeping gradients usable for end-to-end training. The remainder of this section develops the geometry and regularity of $p$ needed for gradient-based methods. We first formalize the soft-radial projection $p$ and its raywise components. The construction relies on a smooth contraction toward an anchor point, mapping the entire ambient space into the interior of $\bar { \mathcal { C } }$ while retaining differentiability almost everywhere.

![](images/page_2_image_10.jpg)

Figure 2: Geometric intuition. For an infeasible input $u ,$ the ray from anchor $u _ { 0 }$ through u intersects the boundary ∂C at the hard radial projection $q ( u )$ Our soft-radial mapping $p ( u )$ strictly enforces feasibility by smoothly interpolating along the segment $[ u _ { 0 } , q ( u ) ]$ via the radial weight r.

**Definition 2.1** (Soft-Radial Projection). Let $\mathcal { C } \subseteq \mathbb { R } ^ { n }$ be a closed, convex set with nonempty interior, and fix an anchor point $u _ { 0 } \in \dot { \operatorname { I n t } } ( \mathcal { C } )$ . Let $r : \mathbb { R } _ { + } \to [ 0 , 1 )$ be continuous and strictly increasing with $r(0) > 0$ and $\begin{array} { r } { \operatorname* { l i m } _ { \rho \to \infty } r ( \rho ) = 1 } \end{array}$

For any $u \in \mathbb { R } ^ { n }$ , the soft-radial projection of u onto $\mathcal { C }$ is

$$
p ( u ) \; = \; u _ { 0 } \; + \; r \big ( \| u - u _ { 0 } \| ^ { 2 } \big ) \: \big ( q ( u ) - u _ { 0 } \big ) ,
$$

where the hard radial projection $q ( u )$ is defined by $q ( u ) = u   { \mathrm { i f } }   u \in { \mathcal { C } } ,$ and $q ( u ) = u _ { 0 } + \alpha ^ { \star } ( u ) ( u - u _ { 0 } )$ otherwise, with the scaling factor $\widehat { \alpha ^ { \star } } ( u ) = \operatorname* { s u p } \{ \widehat { \alpha \in [ 0 , 1 ] } : u _ { 0 } + \alpha ( u - \widehat { u _ { 0 } } ) ^ { \prime } \in \mathcal { C } \} \in [ 0 , \hat { 1 } ]$

Remark 2.2. The mapping $q$ projects u onto C along the ray emanating from the anchor $u _ { 0 } ,$ , in contrast to the usual Euclidean (orthogonal) projection. The soft-radial projection $p$ then interpolates between $u _ { 0 }$ and $q ( u )$ , with interpolation factor governed by $r ( \| u - u _ { 0 } \| ^ { 2 } )$ (see $\mathrm { F i g . } ~ 2 )$ . If we drop the strict-interior requirement and allow $r \equiv 1$ , then $p ( u ) = q ( u )$ and the soft-radial projection takes the form of the hard radial projection.

**Coordinate convention.** The construction of $\Gamma _ { p }$ is invariant under translations of both the input and the constraint set: replacing u by $u - u _ { 0 }$ and C by $\mathcal { C } - \{ u _ { 0 } \}$ leaves the construction unchanged up to translation. Hence, throughout the subsequent geometric and optimization analysis and the corresponding proofs, we work in translated coordinates and assume without loss of generality that $0 \in \mathrm { I n t } ( \mathcal { C } )$ is the anchor. Under this convention, $q ( u ) = u$ for $u \in \mathcal { C } , q ( u ) = \alpha ^ { \star } ( u ) i$ u otherwise, and $p(u) = \widetilde{r(\|u\|^2)}q(u)$ . The general-anchor form is recovered by translating back by $u _ { 0 }$

**Regularity of components.** We first record basic properties of the ray map q and the scalar $\alpha ^ { \star }$ These facts will be used later to build a raywise parametrization of $\operatorname { I n t } ( { \dot { \mathcal { C } } } )$ and to analyze $\ell \circ p$ with first-order methods. In particular, continuity and local Lipschitz continuity of $q$ provide the regularity needed for the subsequent analysis of $p .$

**Lemma 2.3.** (Ray intersection and continuity). Let $\mathcal { C } \subset \mathbb { R } ^ { n }$ be nonempty, closed, and convex with nonempty interior, and assume $0 \in \operatorname { I n t } ( { \mathcal { C } } )$ For any u $\iota   \in   \mathbb { R } ^ { n }$ , the set $\{ \alpha \in [ 0 , 1 ] : \alpha u \in \mathcal { C } \}$ is a nonempty closed interval $[ 0 , \alpha ^ { \star } ( u ) ]$ for a unique $\alpha ^ { \star } ( u )   \in   [ 0 , 1 ]$ , and $q ( u )   \in   \mathcal { C }$ Moreover, $\alpha ^ { \star }$ is globally Lipschitz continuous and q is locally Lipschitz (and therefore differentiable almost everywhere by Rademacher’s theorem; see, $e . g . ,   I I 7 J ,$ Thm. $3 . I . 6 )$

**Structural properties of** $p .$ We now analyze the global geometry of $p .$ A critical requirement is that $p$ must preserve the representational capacity of the model $g .$ Unlike orthogonal projections, which suffer from dimensional collapse by mapping the exterior space onto the boundary surface (a many-to-one mapping), our construction guarantees that $p$ induces a one-to-one parametrization of Int(C) by strictly rescaling radii along rays emanating from the origin.

**Assumption 2.4** (Radial monotonicity). The function $r : \mathbb { R } _ { + } \to [ 0 , 1 )$ is $C ^ { 1 }$ , strictly increasing with $r ^ { \prime } ( \rho ) > 0$ for all $\rho > 0$ , and satisfies $r(0) > 0$ and lim $\scriptstyle 1 _ { \rho \to \infty }   r \left( \rho \right) \; = \; 1$

Assumption 2.4 ensures that the soft-radial projection is strictly monotonic along rays, providing the topological foundation for the one-to-one mapping. This prevents distinct points on the same ray from collapsing to the same interior location. Specifically, the scalar map $t   \mapsto   r ( t ^ { 2 } ) t$ has derivative $\begin{array} { r } { \frac { d } { d t } \big [ \tilde { r ( t ^ { 2 } ) t } \big ] \quad = \quad r ( t ^ { 2 } ) + 2 t ^ { 2 } r ^ { \prime } ( t ^ { 2 } ) } \end{array}$ . Since $r$ and $r ^ { \prime }$ are positive, this derivative is strictly positive for all $t \geq 0$ . Beyond the boundary in a direction $v ,$ the radial profile is $r ( t ^ { 2 } ) \bar { t } ( v )$ , whose derivative $2 t   r ^ { \prime } ( t ^ { 2 } ) \bar { t } ( v )$ is also strictly positive. Thus, $p$ is strictly monotone along each ray and, since it preserves ray directions, is injective.

The mapping $p$ admits a radial decomposition into angular and radial components, simplifying the analysis. Since the projection preserves the direction of the ray $\mathbb { R } _ { + } v$ (the angular component), its behavior is characterized by its action on the scalar distance from the origin—the radial component.

**Definition 2.5** (Boundary distance). Fix a unit direction $v \in \mathbb { R } ^ { n } \left( \left\| v \right\| = 1 \right)$ . We define the boundary distance $\bar { t } ( v )   \in   ( 0 , \infty ]$ as the distance from the origin to the boundary of $\mathcal { C }$ along $v ,$ given by $\bar { t } ( v ) : = \operatorname* { s u p } \{ t \geq 0 : t v \in \mathcal { C } \}$

With the boundary established, the radial profile of the projection is defined by the function $\psi _ { v }$ . This map distinguishes between the interior regime, where the ray remains within ${ \mathcal { C } } ,$ and the exterior regime, where the input is scaled relative to the boundary.

**Definition 2.6** (Scalar projection map). For a fixed unit direction $v ,$ define the map $\psi _ { v } : [ 0 , \infty ) \to$ $[ 0 , \infty )$ by $\psi _ { v } ( t ) : = r ( t ^ { \bar { 2 } } )$ min $\{ t , \bar { t } ( v ) \bar { \} }$ .

By construction, the soft-radial projection satisfies $p ( t v ) = \psi _ { v } ( t ) v$ . With this decomposition, we now establish the regularity of these components. The following lemma verifies that the boundary distance varies continuously with direction and that the scalar projection is strictly monotonic—properties that are essential for proving the soft-radial projection is a global bijection.

**Lemma 2.7.** (Regularity of components). The boundary distance map $\bar { t }$ is continuous on the unit sphere $\{ v : \| v \| = 1 \}$ (with values in $( 0 , \infty ] )$ . Moreover, under Assumption $2 . 4 ,$ for any unit direction v, the scalar map ψ<sub>v</sub> is continuous and strictly increasing, and its range is exactly $[ \dot { 0 , t } ( v ) )$

The raywise analysis in Lemma 2.7 provides the sufficient conditions to characterize the global topology of $p .$ We now formally state the main result: $p$ is a homeomorphism, acting as a reversible deformation of the entire ambient space $\mathbb { R } ^ { n }$ onto the feasible interior Int(C).

**Theorem 2.8.** (Homeomorphism). Under Assumption $2 . 4 ,$ the soft-radial projection $p : \mathbb { R } ^ { n } \to \operatorname { I n t } ( { \mathcal { C } } )$ is a homeomorphism.

This theorem establishes a continuous, bijective correspondence between the latent output space $\mathbb { R } ^ { n }$ and the feasible interior Int(C), with a continuous inverse.

**Differential regularity.** Finally, to enable gradient-based learning, we establish differentiability of the soft-radial projection and full-rank Jacobians wherever differentiable.

**Theorem 2.9.** (Differentiability and invertibility). Under Assumption $2 . 4 ,$ the soft-radial projection p is differentiable almost everywhere on $\mathbb { R } ^ { n }$ . The Jacobian $J _ { p } ( u )$ is invertible at every point u where it exists.

The invertibility of $J _ { p }$ ensures that the mapping has full rank almost everywhere. Consequently, softradial projection avoids the rank deficiency characteristic of orthogonal and hard radial projections.

## 3 Optimization Guarantees

After establishing the geometry of the projection layer, we now analyze its implications for unconstrained optimization. Consider a standard constrained task where we seek to minimize a loss $\ell ( x )$ over the feasible set ${ \mathcal { C } } .$ By equipping the model with the soft-radial projection, we transform this problem into the unconstrained minimization of the composite objective $f ( u ) : = \ell ( p ( u ) )$ , where $u \in \mathbb { R } ^ { n }$ denotes the unconstrained candidate vector, for instance the model output $u = g ( z )$

Rather than developing specialized optimization algorithms, our goal is to translate the geometric properties of $p$ into first-order optimization properties of the composite objective. Similar unconstrained-training viewpoints appear in prior optimization-layer and enforcement-layer approaches [11, 13, 8, 16]. Our specific contribution is to characterize what the strict-interior soft-radial geometry implies for optimal value equivalence, interior stationarity, the value gap under bounded latent norms, and the inherent failure of global PL-type bounds.

**Optimal value equivalence.** Our first requirement is that the unconstrained formulation should preserve the value of the original constrained problem. Since $p$ is a homeomorphism from $\mathbb { R } ^ { n }$ onto Int(C), the unconstrained parametrization covers exactly the feasible interior. Continuity of ℓ then ensures that optimizing over the interior has the same infimum as optimizing over the closed feasible set.

**Theorem 3.1.** (Equivalence of optimal values). $L e t   \ell : \mathcal { C } \to \mathbb { R }$ be continuous. With $f : = \ell \circ p ,$ we have

$$
\operatorname* { i n f } _ { u \in \mathbb { R } ^ { n } } f ( u ) \; = \; \operatorname* { i n f } _ { x \in \operatorname { I n t } ( { \mathcal { C } } ) } \ell ( x ) \; = \; \operatorname* { i n f } _ { x \in { \mathcal { C } } } \ell ( x ) .
$$

Moreover, arg min $f \neq \emptyset$ if and only $i f$ arg minC ℓ intersects Int(C). In that case, $u ^ { \star } \in$ arg min $f   i f$ and only $\mathit { i f }   p ( u ^ { \star } ) \in \mathrm { a r g }$ min<sub>C</sub> ℓ.

**First-order correspondence.** Beyond agreement of optimal values, optimization algorithms require that first-order stationarity of the unconstrained objective $f = \ell \circ p$ be interpretable in terms of firstorder conditions for the original constrained problem. Since $\overline { { p ( \mathbb { R } ^ { n } ) } } \subset \mathrm { I n t } ( \mathcal { C } )$ , the correspondence we establish is necessarily an interior one: it relates stationary points of $f$ to points $x \in \mathrm { I n t } ( \mathcal { C } )$ satisfying $\nabla \ell ( x ) = 0$

**Proposition 3.2.** (Correspondence of stationary points). Assume ℓ is $C ^ { 1 }$ on Int $( \mathcal { C } )$ . Wherever p is differentiable, with $f = \ell \circ p$ we have $\nabla f ( u ) = J _ { p } ( u ) ^ { \top } \nabla \ell \big ( p ( u ) \big )$ .

Since $J _ { p } ( u )$ is invertible almost everywhere by Theorem 2.9, the stationary conditions are equivalent at such points $\nabla f ( u )   =   0   \Longleftrightarrow   \nabla \ell \big ( p ( u ) \big )   =   0$ . Thus, the full-rank Jacobian ensures that the unconstrained landscape introduces no projection-induced spurious stationary points within the feasible interior wherever $p$ is differentiable. If the constrained problem has no interior minimizer, any minimizing sequence for $f$ must satisfy $\| u _ { k } \| \to \infty$ , since the soft-radial projection approaches boundary optima only asymptotically.

**Value gap under bounded latent norm.** As reaching a boundary minimizer strictly requires the unconstrained prediction to diverge, we must consider practical scenarios where network outputs are constrained by a latent norm budget $M .$ , for instance through weight decay, clipping, or architectural limits. This restricts the reachable objective values to $\widetilde { \ell _ { M } ^ { \star } } \; : = \; \operatorname* { i n f } _ { \| u \| \leq M } \widetilde { f ( u ) }$ Proposition 3.3 quantifies the resulting suboptimality gap relative to the true constrained minimum $\begin{array} { r } { \ell ^ { \star } : = \operatorname* { i n f } _ { x \in \mathcal { C } } \ell ( x ) } \end{array}$

**Proposition 3.3.** (Value gap under a latent norm budget). Assume the problem admits a boundary minimizer $x ^ { \star } \in$ arg min $\operatorname { l } _ { x \in { \mathcal { C } } } \ell ( x ) \cap \partial { \mathcal { C } }$ with $x ^ { \star }   =   \bar { t } \bar { \left( v ^ { \star } \right) }   v ^ { \star }$ for some unit vector $v ^ { \star }$ , and assume that ℓ is globally L-Lipschitz on C. Define the boundary deficit $\delta _ { M } ( v )   : =   \bar { t } ( v )   -   \psi _ { v } ( M )$ . Then $0 \leq \ell _ { M } ^ { \star } - \ell ^ { \star } \leq L   \delta _ { M } ( v ^ { \star } )$ . In particular, $\mathit { i f }   M \geq \bar { t } ( v ^ { \star } )$ , then $\delta _ { M } ( v ^ { \star } ) = ( 1 - r ( M ^ { 2 } ) ) \bar { t } ( v ^ { \star } )$ , and hence $\begin{array} { r } { \ddot { 0 } \leq \ell _ { M } ^ { \star } - \ell ^ { \star } \leq \dot { L } ( \dot { 1 } - r ( M ^ { 2 } ) )   \bar { t } ( v ^ { \star } ) } \end{array}$

Proposition 3.3 makes the trade-off explicit: any mechanism ensuring sup $\| g _ { \theta } ( z ) \| \leq M$ restricts the attainable decisions and induces at most $L   \dot { \delta } _ { M } ( v ^ { \star } )$ suboptimality. Once $M \geq { \bar { t } } ( v ^ { \star } )$ , the bias is controlled directly by the radial saturation error $1 - r \dot { ( } M ^ { 2 } )$ . Conversely, if the constrained problem admits an interior minimizer $x ^ { \circ }   \in   \mathrm { I n t } ( { \mathcal { C } } )$ , then $u ^ { \circ }   \mathrel { \mathop : } =   \overset { \cdot } { p } { } ^ { - 1 } ( x ^ { \circ } )$ has finite norm, so any budget $M \geq \| u ^ { \circ } \|$ incurs no bias.

**Global optimality for convex losses.** When ℓ is convex, any interior stationary point is globally optimal. Since $p ( \mathbb { R } ^ { n } ) \; = \; \mathrm { I n t } ( \mathcal { C } )$ and Proposition 3.2 establishes the equivalence of stationary conditions wherever $J _ { p }$ is invertible, stationary points of $f$ at such locations correspond to global minimizers of ℓ over ${ \mathcal { C } } .$

**Corollary 3.4.** (Global optimality of interior stationary points for convex losses). Assume ℓ is convex and $C ^ { 1 }$ on Int(C), and let $f : = \ell \circ p .$ . If p is differentiable at u and $\nabla f ( u ) = 0 ,$ , then $p ( u )$ is a global minimizer of ℓ over C.

Remark (Anchor). At the anchor $u _ { 0 } \in \operatorname { I n t } ( \mathcal { C } )$ we have $J _ { p } ( u _ { 0 } ) \; = \; r ( 0 ) I ,$ hence $\nabla f ( u _ { 0 } ) =$ $r ( 0 )   \nabla \ell ( u _ { 0 } )$ . Thus, the condition $r(0) > 0$ in Assumption 2.4 prevents the anchor from becoming an artificial stationary point.

**On PL-type conditions and bounded iterates.** Because the soft-radial map saturates as $\| u \| \to \infty$ gradients can become arbitrarily small even when the objective value remains bounded away from its infimum. This rules out a global Polyak–Łojasiewicz (PL) inequality in general.

**Lemma 3.5.** (Absence of a global PL inequality in general). Even $\mathit { i f } \mathcal { C } : = B _ { 1 } ( 0 ) ,   \ell ( x ) : = \| x \| ^ { 2 }$ and $u _ { 0 } : = 0$ , there exists no function r satisfying Assumption 2.4 such that $f = \ell \circ p$ satisfies a global PL inequality on $\mathbb { R } ^ { n }$

Although the global PL condition fails, this obstruction is global. In practice, optimization is confined to a bounded region, for example through weight decay, clipping, trust regions, or projected updates. On bounded subsets of its input space, p is locally Lipschitz and differentiable a.e. with a fullrank Jacobian wherever differentiable. Consequently, whenever the composite training objective $F ( \theta ) : = \mathbb { E } _ { z } \big [ \ell ( p ( g _ { \theta } ( z ) ) ) \big ]$ satisfies the usual compactness, smoothness, and integrability assumptions, it falls within standard stochastic first-order frameworks, yielding nonconvex SGD convergence in the smooth regime. In the nonsmooth regime, standard stochastic subgradient results guarantee convergence to Clarke-stationary points under local-Lipschitzness and standard stochastic-oracle assumptions [18, Cor. 5.9]. Importantly, smoothness of $F$ is an assumption on the expected composite objective itself; it is not guaranteed merely because the input distribution is absolutely continuous, since the network outputs may still concentrate on nonsmooth regions of $p .$ We defer the formal regularity assumptions, proof intuition, and precise statement of Proposition 3.6 to Appendix B.2.

**Robustness to degeneracy.** A potential concern is the degenerate scenario where the network output distribution concentrates on a nondifferentiable set of the soft-radial map. In this case, the analysis of convergence requires additional assumptions from nonsmooth optimization, as discussed above. Unlike orthogonal projections that collapse exterior regions onto lower-dimensional boundary faces, soft-radial projection maps strictly to the interior and maintains an invertible Jacobian wherever differentiable. This avoids the rank deficiency characteristic of orthogonal projections, while accounting for the possibility of nondifferentiable network outputs.

## 4 Constrained Universal Approximation

We next demonstrate that soft-radial projection preserves the expressivity of the base model. While constrained universality has been established for input-dependent affine layers [16] and probabilistic transformer constructions [19], our guarantee relies on a distinct topological mechanism: the global homeomorphism $p : \mathbb { R } ^ { n } \to \operatorname { I n t } ( { \mathcal { C } } )$ . Let $\mathcal { Z } \subset \mathbb { R } ^ { d }$ be compact and let $\tilde { \mathcal { G } } : = \{ g _ { \theta }   :   \mathcal { Z } \to \mathbb { R } ^ { n } \}$ be a universal approximator in $C ( \mathcal { Z } , \dot { \mathbb { R } ^ { n } } )$ , such as sufficiently wide or deep neural networks $[ 2 0 , 2 \dot { 1 } ]$ . We show that the constrained class $p \circ { \mathcal { G } }$ can uniformly approximate any continuous target $h : \mathcal { Z } \to \mathcal { C }$ Since p maps strictly into the open set Int(C), the key point is to handle targets whose image intersects the boundary $\partial \mathcal { C }$

**Theorem 4.1.** (Universal approximation on $\mathcal { C } )$ . Let $\mathcal { Z } \subset \mathbb { R } ^ { d }$ be compact and let $\mathcal { G }$ be a universal approximator on $\mathcal { Z } .$ For every continuous function $h : \mathcal { Z } \to \mathcal { C }$ and every $\varepsilon   >   0 ,$ , there exists a function $g \in { \mathcal { G } }$ such that the constrained predictor p ◦ g satisfies s $\operatorname { u p } _ { z \in \mathcal { Z } } \|   p ( g ( z ) ) - h ( z )   \| \; \leq \; \varepsilon .$

Proof intuition. The argument proceeds by density and composition. Convexity of $\mathcal { C }$ ensures that strictly interior functions are dense in $C ( \mathcal { Z } , \mathcal { C } )$ , so any target h admits a uniformly close interior approximation $h _ { \varepsilon }$ . Since $p$ is a homeomorphism onto Int $( { \mathcal { C } } ) { \bar { } }$ , there exists a continuous pre-image $\phi$ such that $p \circ \phi = h _ { \varepsilon }$ . The result follows by applying the universality of $\mathcal { G }$ to approximate $\phi .$

Remark (Unbounded sets $\mathcal { C } ) .$ . Compactness of $\mathcal { Z }$ ensures that $h ( \mathcal { Z } )$ is bounded even if $\mathcal { C }$ is unbounded. Consequently, the relevant pre-images in $\mathbb { R } ^ { n }$ remain within a compact subset, where uniform approximation bounds apply.

**Approximation stability.** Uniform error bounds transfer to the constrained model up to a constant factor. Let $K \subset \mathbb { R } ^ { n }$ be compact and let $L _ { K }$ be a Lipschitz constant of $p$ on $K$ . For any continuous $\phi : \mathcal { Z } \to \mathbb { R } ^ { n }$ and any $g \in { \mathcal { G } }$ satisfying $\phi ( \mathcal { Z } ) , g ( \mathcal { Z } ) \bar { \subset } K$ , we have $\textstyle \operatorname* { s u p } _ { z \in \mathcal { Z } } \| p ( g ( z ) ) - p ( \phi ( z ) ) \| \leq$ $L _ { K } \operatorname { s u p } _ { z \in \mathcal { Z } } \| g ( z ) - \phi ( z ) \|$ . Thus, composition with p preserves the expressivity of $\mathcal { G }$ and transfers uniform error bounds from G to the constrained class $p \circ { \mathcal { G } }$ , up to the Lipschitz factor $L _ { K }$

## 5 Numerical Experiments

While Section 1 emphasized safety, strict constraints are equally critical in operations where violations are prohibitive. We evaluate our framework on formulation (2) via portfolio optimization and ridesharing dispatch; see Appendix C for extended experimental details. For our implementation, we treat the projection as a differentiable layer, allowing us to train the model end-to-end by backpropagating gradients directly through the projection operation to the base network $g _ { \theta } .$

## 5.1 Implementation Details

A critical computational advantage of the soft-radial projection is that the hard radial scaling factor, $\alpha ^ { \star } ( u )$ , often admits an efficient closed-form solution. This contrasts sharply with standard layers based on orthogonal projection $\begin{array} { r } { ( \operatorname* { m i n } _ { v \in \mathcal { C } } \| u - v \| ^ { 2 } ) } \end{array}$ . While orthogonal projection onto a single ball or simplex admits efficient direct algorithms, projection onto polyhedral sets formed by intersecting linear constraints generally requires solving a constrained quadratic program (QP) for every sample in the batch. These QPs typically lack closed-form solutions, necessitating iterative numerical solvers—such as Dykstra’s algorithm for intersections of convex sets [22, 23] or ADMM for splitting complex composite constraints [24]—that significantly slow down the forward pass. For constraint families admitting closed-form radial scaling, our method circumvents this bottleneck by replacing the iterative QP with a direct, vectorized calculation.

**Choice of radial contraction** $r .$ Recall from Definition 2.1 that the radial contraction r maps the squared distance $\rho   : =   \| u - u _ { 0 } \| ^ { 2 }$ to a scaling factor in [0, 1). We parameterize this contraction using smooth sigmoidal mappings satisfying Assumption 2.4. Fixing parameters $\varepsilon   \in   ( 0 , 1 )$ and $\lambda > 0$ , we consider three families: (Rational) $r ( \rho ) = \varepsilon + ( 1 - \varepsilon ) \rho / ( \rho + \lambda )$ , (Exponential) $r ( \rho ) =$ $\varepsilon + ( 1 - \varepsilon ) ( 1 - e ^ { - \rho / \lambda } )$ , and (Hyperbolic) $r ( \rho )   =   \varepsilon + ( 1 - \varepsilon ) \operatorname { t a n h } ( \rho / \lambda )$ While all three forms guarantee strict interior feasibility, they differ in their asymptotic saturation rate (see Appendix C.1). Inside ${ \mathcal { C } } ,$ the radial derivative $\dot { r ( \rho ) } + \dot { 2 } \rho   r ^ { \prime } ( \rho )$ remains bounded away from zero, ensuring that the Jacobian retains full rank, including at the anchor $u _ { 0 }$ . Along rays with finite boundary distance, the radial derivative tends to zero as the unconstrained input moves farther beyond the feasible boundary.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Code: [https://github.com/RAO-EPFL/SRP](https://github.com/RAO-EPFL/SRP)</span></small>

**Computing the radial map.** The evaluation of $p ( u )$ reduces to computing the scaling factor $\alpha ^ { \star } ( u )$ of the hard radial projection $q ( u ) = u _ { 0 } + \alpha ^ { \star } ( u ) ( \widehat { u - u _ { 0 } } )$ . By construction, $\alpha ^ { \star } ( u ) = \bar { 1 }$ for feasible inputs, while for infeasible inputs $\alpha ^ { \star } ( u )$ determines the intersection of the ray from $u _ { 0 }$ through u with the boundary $\partial \mathcal { C }$

Case 1: Polyhedra (Linear constraints). For sets defined by linear inequalities $A x \leq b \; ( e . g .$ , the simplex or capped simplex), the hard radial scaling factor is obtained exactly without iteration. Since u<sub>0</sub> is strictly interior $( b - A u _ { 0 } > 0 )$ , we obtain

$$
\alpha ^ { \star } ( u ) = \operatorname* { m i n } \left\{ 1 , \operatorname* { m i n } _ { i : \: a _ { i } ^ { \top } ( u - u _ { 0 } ) > 0 } \frac { b _ { i } - a _ { i } ^ { \top } u _ { 0 } } { a _ { i } ^ { \top } ( u - u _ { 0 } ) } \right\} ,
$$

where the inner minimum is $+ \infty$ if the index set is empty. The computation is fully parallelizable and requires $\mathcal { O } ( m n )$ operations for a dense constraint matrix $A \in \mathbb { R } ^ { \tilde { m } \times n }$

Case 2: Euclidean balls. For spherical constraints $\| x - c \| _ { 2 } \leq R$ , the positive root $t ^ { \star }$ of $\| ( u _ { 0 } +$ $\| t ( u - u _ { 0 } ) ) - c \| ^ { 2 } = R ^ { 2 }$ admits an analytic solution, yielding $\alpha ^ { \star } ( u ) = \operatorname* { m i n } \{ 1 , t ^ { \star } \}$ for $u \neq u _ { 0 }$ , with $\alpha ^ { \star } ( u _ { 0 } ) = 1$

Case 3: General convex sets. For a general convex set $\{ x   \in   \mathbb { R } ^ { n }   :   h ( x )   \leq   0 \}$ with convex $h ,$ computing $\alpha ^ { \star } ( u )$ reduces to a one-dimensional search along the ray, with $\dot { \phi } ( \dot { t } ) = h \dot { ( } u _ { 0 } + t ( u - u _ { 0 } ) )$ $\operatorname { I f } u \in { \mathcal { C } }$ , then $\overleftrightarrow { \alpha ^ { \star } ( u ) } = 1$ . Otherwise, convexity ensures that the feasible values of $\dot { t } \in [ 0 , \dot { 1 } ]$ form an interval containing zero, whose endpoint $\alpha ^ { \star } ( u )$ can be determined by bisection.

**Choice of the interior point** $u _ { 0 } .$ Any $u _ { 0 } \in \operatorname { I n t } ( { \mathcal { C } } )$ is sufficient for the construction, but conditioning depends on the margin $\delta : = \mathrm { d i s t } ( u _ { 0 } , \partial \mathcal { C } )$ . Smaller margins weaken the Lipschitz bounds for the radial map, motivating the use of high-slack anchors in practice, such as barycenters for simplices, normalized cap vectors for capped simplices, Chebyshev centers for general polytopes, or analytic/barrier centers when available.<sup>2</sup>

**Baselines.** To provide insights with different neural network architectures, we consider for $g _ { \theta } ( z )$ a multi-layer perceptron (MLP) and a Long Short-Term Memory (LSTM) [25] architecture. To benchmark the efficacy of the soft-radial projection, we compare against state-of-the-art constraint enforcement layers $( \operatorname { P r o j } ( g _ { \theta } ( z ) ) )$ across four categories:

• Softmax (Simplex): For standard simplex constraints, we utilize the Softmax function with temperature scaling τ . While computationally cheap, it does not generalize to arbitrary convex sets.

• Orthogonal projection: We compare against the standard Euclidean projection. As discussed in Section 1, this method is idempotent—preserving the landscape for already-feasible points—but suffers from gradient saturation when inputs lie outside C.

• Gauge/radial projection: We compare against RAYEN [8], a hard gauge-based layer that maps infeasible outputs along rays to $\partial \mathcal { C }$ . Unlike SRP, it lacks a soft interior contraction and is many-to-one outside the feasible set.

• Optimization-based layers: We evaluate adapted versions of Deep Constraint Completion and Correction (DC3) [13], which enforces feasibility via gradient-based corrections, and HardNet [16], a recent architecture specialized for affine constraints.<sup>3</sup>

## 5.2 Portfolio Optimization

We consider a financial market with N assets over a finite horizon T. Let $( \Omega , \mathcal { F } , \mathbb { P } )$ be a probability space equipped with a filtration $( \mathcal { F } _ { t } ) _ { t \geq 0 }$ . At each time step t, the agent observes signals z<sub>t</sub>–comprising raw returns augmented with rolling volatility and correlation to the market proxy computed over lookback H—and selects a portfolio weight vector $w _ { t } \in \mathcal { C } \subset \mathbb { R } ^ { N }$ . Between steps $t - 1$ and t, simple asset returns $y _ { t } \in \mathbb { R } ^ { N }$ induce a passive drift, evolving weights to $w _ { t - 1 } ^ { + } = ( \operatorname { d i a g } ( \mathbb { 1 } + y _ { t } )   w _ { t - 1 } ) / ( ( \mathbb { 1 } +$ $y _ { t } ) ^ { \top } w _ { t - 1 } )$ . We account for the transaction cost incurred when selecting $w _ { t }$ at time t and the portfolio return realized over the subsequent period. The objective is to maximize the Sharpe ratio of the resulting net returns $R _ { t + 1 } ^ { \mathrm { n e t } }$

$$
\operatorname* { m a x } _ { \theta } \quad \frac { \mathbb { E } [ R _ { t + 1 } ^ { \mathsf { a s t } } ] } { \sqrt { \operatorname { V a r } ( R _ { t + 1 } ^ { \mathsf { a s t } } ) } } \quad \operatorname { s . t . } \quad R _ { t + 1 } ^ { \mathsf { a s t } } = w _ { t } ^ { \top } y _ { t + 1 } - \frac { \gamma } { 2 } \| w _ { t } - w _ { t - 1 } ^ { + } \| _ { 1 } , \quad w _ { t } = \operatorname { P r o j } _ { \mathcal { C } } ( g _ { \theta } ( z _ { t } ) ) \quad \forall t .\tag{3}
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>We isolate anchor sensitivity and boundary optima in Appendix C.3.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>App. C.2 describes the implementation of the respective models for the capped simplex.</span></small>

Here, $\gamma$ is the transaction cost parameter and the $L _ { 1 }$ norm captures turnover costs.<sup>4</sup> We employ the component-wise capped simplex, which generalizes the standard simplex by enforcing asset-specific capacities $c \in ( N ^ { - \overbrace { 1 } } , 1 ] ^ { N }$ to control risk concentration $\mathcal { C } \; = \; \big \{ w \in \mathring { \mathbb { R } } _ { + } ^ { N } \; \big | \; \mathring { \mathbb { 1 } } ^ { \top } w = 1 , \; \overset { \circ } { w } \leq c \big \}$

**Results analysis.** Table 1 evaluates the net Sharpe ratio and turnover of an LSTM policy trained end-to-end under various constraint enforcement methods. On the standard simplex (∆), the Softmax baseline achieves a Sharpe ratio of 0.65 without the

Table 1: Portfolio results for the Global dataset, aggregated over five seeds $( \mathrm { m e a n } \pm \mathrm { s t d } )$ with $N = 1 1$ assets, per-asset capacity $c = 0 . 2 5$ , and transaction cost of 10 bps. DC3 and HardNet include evaluation-time feasibility correction; see App. C.2.

<table><tr><td>Set</td><td>Method</td><td>SR (Net)↑</td><td>Turnover↓</td><td>Training [s]↓</td><td>Inference [ms]↓</td></tr><tr><td> $\Delta$ </td><td>Softmax</td><td>0.65 (0.09)</td><td>0.11 (0.02)</td><td>11.16 (0.19)</td><td>0.34 (0.08)</td></tr><tr><td rowspan="5">C</td><td>O-Proj</td><td>0.44 (0.13)</td><td>0.16 (0.02)</td><td>46.29 (0.97)</td><td>5.81 (0.19)</td></tr><tr><td>DC3</td><td>0.25 (0.18)</td><td>0.23 (0.01)</td><td>23.52 (0.41)</td><td>8.44 (0.36)</td></tr><tr><td>HardNet</td><td>0.46 (0.21)</td><td>0.16 (0.04)</td><td>17.27 (0.92)</td><td>6.87 (0.10)</td></tr><tr><td>RAYEN</td><td>0.60 (0.06)</td><td>0.11 (0.01)</td><td>14.09 (0.25)</td><td>0.68 (0.01)</td></tr><tr><td>SRP</td><td>0.70 (0.06)</td><td>0.04 (0.02)</td><td>14.73 (0.14)</td><td>0.76 (0.01)</td></tr></table>

additional per-asset capacity constraints. Under the capped simplex (C), O-Proj achieves a Sharpe ratio of 0.44, while the adapted HardNet and DC3 baselines attain 0.46 and 0.25, respectively. Conversely, our soft-radial projection achieves the highest mean Sharpe ratio (0.70), with low turnover (0.04) and substantially lower inference cost than the correction-based methods. Notably, the hard gauge-based RAYEN matches our computational efficiency by design but yields a lower Sharpe ratio (0.60) with higher turnover. Overall, soft-radial projection combines the low latency of ray-based enforcement with the best observed solution quality on this task.

## 5.3 Ride-Sharing Dispatch

To demonstrate generalizability, we apply our framework to ride-sharing dispatch with a time-varying budget. Unlike the fixed portfolio sum, the available fleet size $S _ { t } \in \mathbb { N } _ { + }$ fluctuates over time, causing the feasible set $\mathcal { C } _ { t }$ to expand and contract. In practice, such constraints enforce per-zone capacity limits $( e . g .$ , congestion or emissions control) [26, 27]. At each time step t, the agent observes a demand history window $z _ { t }$ (augmented with sine/cosine encodings for day and week) and a current supply proxy $S _ { t }$ . We seek an allocation $a _ { t } \in \mathbb { R } _ { + } ^ { N }$ over $N$ zones to maximize the served rate for the upcoming interval. We optimize the empirical average:

$$
\operatorname* { m a x } _ { \theta } \; \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \left[ \frac { \sum _ { i = 1 } ^ { N } \operatorname* { m i n } _ { \tau } ( a _ { i , t } , d _ { i , t } ) } { \sum _ { i = 1 } ^ { N } d _ { i , t } } \right] \qquad \operatorname { s . t . } \qquad a _ { t } = \operatorname { P r o j } _ { \mathcal { C } _ { t } } ( g _ { \theta } ( z _ { t } ) ) \quad \forall t .\tag{4}
$$

where $d _ { t }$ is the realized demand in the interval following the observation window. We replace the hard minimum with the smooth SoftMin, min $\begin{array} { r } { { \bf \Gamma } _ { \tau } ( x , y ) = - \tau \log ( e ^ { - x / \tau } + e ^ { - y / \tau } ) } \end{array}$ , to maintain non-zero gradients even when supply exceeds demand $( a _ { i , t }   >   d _ { i , t } )$ . The constraint set is a scaled capped simplex $\mathcal { C } _ { t }   =   \left\{ a \in \mathbb { R } _ { + } ^ { N } \; \middle | \; \mathbb { 1 } ^ { \top } a = S _ { t } , \; a \leq \kappa S _ { t } \right\}$ We implement Proj via a scaling transformation (homothety): the network output is normalized by $S _ { t }$ , projected onto the canonical unit capped simplex, and subsequently rescaled by $S _ { t }$ . This effectively maps the dynamic constraint geometry to a fixed reference polytope.

**Results analysis.** Table 2 evaluates the served rate (demand fulfillment) of an MLP policy. Unlike the highly stochastic portfolio domain, the ride-sharing environment exhibits more regular demand patterns, allowing the unconstrained Softmax baseline to achieve a served rate of 0.84. Under dynamic capacity constraints $\dot { ( \mathcal { C } _ { t } ) }$ , DC3, HardNet,

Table 2: Ride-sharing dispatch results, aggregated over five random seeds (mean ± std), for the top $N = 1 5 0$ activity zones and zone capacity $\kappa = 0 . 1 ;$ see App. C.6.

<table><tr><td>Set</td><td>Method</td><td>Served Rate↑</td><td>Training [s]↓</td><td>Inference [ms]↓</td></tr><tr><td> $\Delta _ { t }$ </td><td>Softmax</td><td>0.84 (0.00)</td><td>12.53 (0.72)</td><td>0.34 (0.06)</td></tr><tr><td rowspan="5"> $\mathcal { C } _ { t }$ </td><td>O-Proj</td><td>0.72 (0.01)</td><td>80.25 (4.11)</td><td>10.65 (0.33)</td></tr><tr><td>DC3</td><td>0.84 (0.00)</td><td>61.39 (1.30)</td><td>17.15 (2.04)</td></tr><tr><td>HardNet</td><td>0.84 (0.00)</td><td>44.88 (0.69)</td><td>13.57 (0.74)</td></tr><tr><td>RAYEN</td><td>0.84 (0.00)</td><td>17.92 (0.65)</td><td>0.79 (0.07)</td></tr><tr><td>SRP</td><td>0.84 (0.00)</td><td>15.52 (0.30)</td><td>0.89 (0.01)</td></tr></table>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>4</sup>During training, we approximate the $L _ { 1 }$ norm using the smooth Pseudo-Huber loss; evaluation uses exact turnover.</span></small>

RAYEN, and our soft-radial projection all match this performance (0.84). This demonstrates that soft-radial projection achieves the best observed solution quality while enforcing feasibility at a fraction of the computational cost of correction-based methods. Conversely, orthogonal projection underperforms (0.72), consistent with the loss of gradient information along directions suppressed by active constraints. Finally, while hard gauge-based methods such as RAYEN perform equally well in this structured setting, our soft-radial mapping additionally guarantees injectivity and a full-rank Jacobian almost everywhere, avoiding the many-to-one collapse characteristic of boundary-valued radial projections.

## 6 Conclusion

This paper introduced Soft-Radial Projection to address the gradient saturation associated with boundary-valued projection layers. By constructing a radial homeomorphism to the interior of a convex set, we guarantee strict feasibility and preserve model expressivity (Theorem 4.1) without relying on iterative optimization for common constraint families. Empirically, the method achieves competitive solution quality at low computational cost, with particularly strong results in portfolio optimization. These findings establish Soft-Radial Projection as an efficient alternative to conventional projection layers for enforcing hard constraints in end-to-end learning.

**Limitations.** While Soft-Radial Projection applies to general convex feasible sets, input-dependent constraints introduce additional computational overhead when the interior anchor and hard radial projection must be computed for each instance. Furthermore, boundary optima are approached asymptotically, introducing a trade-off between approximation accuracy and gradient conditioning. Since Soft-Radial Projection is not idempotent, the method is designed for end-to-end training rather than post-hoc correction of pretrained predictions. Developing efficient implementations for inputdependent constraints and further understanding this trade-off offer promising directions for future research.

## Acknowledgments

We thank Yves Rychener for his valuable insights and contributions to the initial conceptualization of this work. This work was supported as part of NCCR Automation, a National Centre of Competence in Research, funded by the Swiss National Science Foundation (grant number 51NF40\_225155).

## References

[1] Lukas Brunke, Melissa Greeff, Adam W Hall, Zhaocong Yuan, Siqi Zhou, Jacopo Panerati, and Angela P Schoellig. [Safe learning in robotics: From learning-based control to safe reinforcement learning](https://doi.org/10.1146/annurev-control-042920-020211). Annual Review of Control, Robotics, and Autonomous Systems, 5(1):411–444, 2022.

[2] Priya Donti, Brandon Amos, and J Zico Kolter. [Task-based end-to-end model learning in stochastic optimization](https://papers.nips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html). In Advances in Neural Information Processing Systems, volume 30, pages 5490–5500. Curran Associates, Inc., 2017.

[3] Adam N Elmachtoub and Paul Grigas. [Smart “predict, then optimize”](https://doi.org/10.1287/mnsc.2020.3922). Management Science, 68(1):9–26, 2022.

[4] Yves Rychener, Daniel Kuhn, and Tobias Sutter. [End-to-end learning for stochastic optimization: A Bayesian perspective](https://proceedings.mlr.press/v202/rychener23a). In International Conference on Machine Learning, pages 29455–29472, 2023.

[5] Abhilash Reddy Chenreddy and Erick Delage. [End-to-end conditional robust optimization](https://openreview.net/forum?id=Oe9ngGi8Gh). In Uncertainty in Artificial Intelligence, pages 736–748, 2024.

[6] Daniel Tabas and Baosen Zhang. [Safe and efficient model predictive control using neural networks: An interior point approach](https://doi.org/10.1109/CDC51059.2022.9993046). In 2022 IEEE 61st Conference on Decision and Control (CDC), pages 1142–1147. IEEE, 2022.

[7] Zakaria Mhammedi. [Efficient projection-free online convex optimization with membership oracle](https://proceedings.mlr.press/v178/mhammedi22a.html). In Conference on Learning Theory, pages 5314–5390, 2022.

[8] Jesus Tordesillas, Jonathan P How, and Marco Hutter. [Rayen: Imposition of hard convex constraints on neural networks](https://arxiv.org/abs/2307.08336). arXiv preprint arXiv:2307.08336, 2023.

[9] Javier Garcıa and Fernando Fernández. [A comprehensive survey on safe reinforcement learning](https://jmlr.org/papers/v16/garcia15a.html). Journal of Machine Learning Research, 16(42):1437–1480, 2015.

[10] James Kotary, Ferdinando Fioretto, Pascal Van Hentenryck, and Bryan Wilder. [End-to-end constrained optimization learning: A survey](https://doi.org/10.24963/ijcai.2021/610). In International Joint Conference on Artificial Intelligence, pages 4475–4482, 2021. Survey Track.

[11] Brandon Amos and J Zico Kolter. [Optnet: Differentiable optimization as a layer in neural networks](https://proceedings.mlr.press/v70/amos17a.html). In International Conference on Machine Learning, pages 136–145. PMLR, 2017.

[12] A. Agrawal, B. Amos, S. Barratt, S. Boyd, S. Diamond, and Z. Kolter. [Differentiable convex optimization layers](https://papers.nips.cc/paper_files/paper/2019/hash/9ce3c52fc54362e22053399d3181c638-Abstract.html). In Advances in Neural Information Processing Systems, pages 9562–9574. Curran Associates, Inc., 2019.

[13] Priya L Donti, David Rolnick, and J Zico Kolter. [DC3: A learning method for optimization with hard constraints](https://openreview.net/forum?id=V1ZHVxJ6dSS). In International Conference on Learning Representations, 2021.

[14] Andrei V Konstantinov and Lev V Utkin. [A new computationally simple approach for implementing neural networks with output hard constraints](https://doi.org/10.1134/S1064562423701077). In Doklady Mathematics, volume 108, pages S233–S241. Springer, 2023.

[15] Enming Liang, Minghua Chen, and Steven H. Low. [Homeomorphic projection to ensure neural-network solution feasibility for constrained optimization](http://jmlr.org/papers/v25/23-1577.html). Journal of Machine Learning Research, 25(329):1–55, 2024.

[16] Youngjae Min and Navid Azizan. [HardNet: Hard-constrained neural networks with universal approximation guarantees](https://arxiv.org/abs/2410.10807). arXiv preprint arXiv:2410.10807, 2024.

[17] Herbert Federer. Geometric Measure Theory, volume 153 of Grundlehren der mathematischen Wissenschaften. Springer-Verlag, Berlin, Germany, 1969.

[18] Damek Davis, Dmitriy Drusvyatskiy, Sham Kakade, and Jason D Lee. [Stochastic subgradient method converges on tame functions](https://doi.org/10.1007/s10208-018-09409-5). Foundations of Computational Mathematics, 20(1): 119–154, 2020.

[19] Anastasis Kratsios, Behnoosh Zamanlooy, Tianlin Liu, and Ivan Dokmanic. [Universal approxi-](https://openreview.net/forum?id=JGO8CvG5S9) ´ [mation under constraints is possible with transformers](https://openreview.net/forum?id=JGO8CvG5S9). In International Conference on Learning Representations, 2022.

[20] George Cybenko. [Approximation by superpositions of a sigmoidal function](https://doi.org/10.1007/BF02551274). Mathematics of Control, Signals and Systems, 2(4):303–314, 1989.

[21] Kurt Hornik. [Approximation capabilities of multilayer feedforward networks](https://doi.org/10.1016/0893-6080%2891%2990009-T). Neural Networks, 4(2):251–257, 1991.

[22] Richard L Dykstra. [An algorithm for restricted least squares regression](https://doi.org/10.2307/2288193). Journal of the American Statistical Association, 78(384):837–842, 1983.

[23] James P. Boyle and Richard L. Dykstra. [A method for finding projections onto the intersection of convex sets in Hilbert spaces](https://doi.org/10.1007/978-1-4613-9940-7_3). In Richard Dykstra, Tim Robertson, and Farroll T. Wright, editors, Advances in Order Restricted Statistical Inference, pages 28–47, New York, NY, 1986. Springer New York.

[24] Stephen Boyd, Neal Parikh, Eric Chu, Borja Peleato, and Jonathan Eckstein. Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends® in Machine Learning, 3(1):1–122, 2010.

[25] Sepp Hochreiter and Jürgen Schmidhuber. [Long short-term memory](https://doi.org/10.1162/neco.1997.9.8.1735). Neural Computation, 9 (8):1735–1780, 1997.

[26] Javier Alonso-Mora, Samitha Samaranayake, Alex Wallar, Emilio Frazzoli, and Daniela Rus. [On-demand high-capacity ride-sharing via dynamic trip-vehicle assignment](https://doi.org/10.1073/pnas.1611675114). Proceedings of the National Academy of Sciences, 114(3):462–467, 2017.

[27] Gioele Zardini, Nicolas Lanzetti, Marco Pavone, and Emilio Frazzoli. [Analysis and control of autonomous mobility-on-demand systems](https://doi.org/10.1146/annurev-control-042920-012811). Annual Review of Control, Robotics, and Autonomous Systems, 5(1):633–658, 2022.

[28] R. Tyrrell Rockafellar and Roger J.-B. Wets. [Variational Analysis](https://doi.org/10.1007/978-3-642-02431-3). Springer, 2009.

[29] Panagiotis D Grontas, Antonio Terpin, Efe C Balta, Raffaello D’Andrea, and John Lygeros. [Pinet: Optimizing hard-constrained neural networks with orthogonal projection layers](https://openreview.net/forum?id=EJ680UQeZG). In International Conference on Learning Representations, 2026.

[30] Gonzalo E Constante-Flores, Hao Chen, and Can Li. [Enforcing Hard Linear Constraints in Deep Learning Models with Decision Rules](https://openreview.net/forum?id=gjiCml2CNG). In Advances in Neural Information Processing Systems, volume 38. Curran Associates, Inc., 2025.

[31] Ke Deng, Hanwen Zhang, Jin Lu, and Haijian Sun. [HoP: Homeomorphic polar learning for hard constrained optimization](https://arxiv.org/abs/2502.00304). arXiv preprint arXiv:2502.00304, 2025.

[32] Pablo Márquez-Neila, Mathieu Salzmann, and Pascal Fua. [Imposing hard constraints on deep networks: Promises and limitations](https://infoscience.epfl.ch/entities/publication/e9a398fa-e422-4472-a028-94c90e25e061). arXiv preprint arXiv:1706.02025, 2017. CVPR 2017 Workshop on Negative Results in Computer Vision.

[33] Ralph Tyrell Rockafellar. Convex Analysis. Princeton University Press, Princeton, NJ, 1970.

[34] L.E.J. Brouwer. Über Abbildung von Mannigfaltigkeiten. Mathematische Annalen, 71:97–115, 1912.

[35] Saeed Ghadimi and Guanghui Lan. [Stochastic first-and zeroth-order methods for nonconvex stochastic programming](https://doi.org/10.1137/120880811). SIAM Journal on Optimization, 23(4):2341–2368, 2013.

[36] Léon Bottou, Frank E. Curtis, and Jorge Nocedal. [Optimization methods for large-scale machine learning](https://doi.org/10.1137/16M1080173). SIAM Review, 60(2):223–311, 2018.

[37] Frank H. Clarke. [Optimization and Nonsmooth Analysis](https://doi.org/10.1137/1.9781611971309.fmopen_in_new), volume 5 of Classics in Applied Mathematics. SIAM, Philadelphia, PA, 1990.

[38] Zihao Zhang, Stefan Zohren, and Stephen Roberts. [Deep learning for portfolio optimization](https://doi.org/10.3905/jfds.2020.1.042). Journal of Financial Data Science, 2(4):8–20, 2020.

[39] Harry Markowitz. [Portfolio selection](https://doi.org/10.2307/2975974). Journal of Finance, 7(1):77–91, 1952.

[40] Richard O Michaud. [The Markowitz optimization enigma: Is ‘optimized’ optimal?](https://doi.org/10.2469/faj.v45.n1.31) Financial Analysts Journal, 45(1):31–42, 1989.

[41] Joshua Brodie, Ingrid Daubechies, Christine De Mol, Domenico Giannone, and Ignace Loris. [Sparse and stable Markowitz portfolios](https://doi.org/10.1073/pnas.0904287106). Proceedings of the National Academy of Sciences, 106 (30):12267–12272, 2009.

[42] Mark HA Davis and Andrew R Norman. [Portfolio selection with transaction costs](https://doi.org/10.1287/moor.15.4.676). Mathematics of Operations Research, 15(4):676–713, 1990.

[43] Hongtai Zeng, Chao Yang, Yanzhen Zhou, Cheng Yang, and Qinglai Guo. [GLinSAT: The general linear satisfiability neural network layer by accelerated gradient descent](https://doi.org/10.52202/079017-3896). Advances in Neural Information Processing Systems, 37:122584–122615, 2024.

[44] Haoyu Zhu, Yao Zhang, Jiashen Ren, and Qingchun Hou. [T-SKM-Net: Trainable neural network framework for linear constraint satisfaction via sampling Kaczmarz-Motzkin method](https://doi.org/10.1609/aaai.v40i17.38459). Proceedings of the AAAI Conference on Artificial Intelligence, 40(17):14431–14439, 2026.

[45] Sogol Babaeinejadsarookolaee, Adam Birchfield, Richard D Christie, Carleton Coffrin, Christopher DeMarco, Ruisheng Diao, Michael Ferris, Stephane Fliscounakis, Scott Greene, Renke Huang, et al. [The power grid library for benchmarking AC optimal power flow algorithms](https://arxiv.org/abs/1908.02788). arXiv preprint arXiv:1908.02788, 2019.

## A Related Work

Enforcing hard constraints in neural networks is a fundamental challenge in safety-critical learning, requiring architectures that guarantee output feasibility without compromising optimization stability. Optimization over the space of constrained functions is generally intractable. However, we can simplify the task-driven formulation (2) by leveraging the Interchangeability Principle [28, Theorem 14.60]. Applied to this setting, the principle establishes that minimizing the expected cost is equivalent to minimizing the cost pointwise for almost every input z, formally $\operatorname { i n f } _ { \pi \in \Pi , \: \pi ( z ) \in \mathcal { C } } \tilde { \mathbb { E } _ { z \sim \mathbb { P } _ { Z } } [ c ( z , \pi ( z ) ) ] } = \mathbb { E } _ { z \sim \mathbb { P } _ { Z } } \tilde { [ \operatorname* { i n f } _ { x \in \mathcal { C } } c ( z , x ) ] }$ . This equivalence motivates solving feasibility pointwise by reparameterizing the decision policy: we optimize an unconstrained candidate function $g : \mathcal { Z } \rightarrow \mathbb { R } ^ { n }$ composed with a fixed projection operator, such that $\pi ( z ) = \operatorname { P r o j } ( g ( z ) )$

The literature can be categorized by the mechanism of enforcement—ranging from soft relaxations and iterative solvers to rigorous geometric constructions. Table 3 summarizes the properties of representative state-of-the-art approaches.

Broadly, constraint layers are distinguished by their dependency on the input context. Inputindependent constraints involve a feasible set C that is fixed across all samples (e.g., static actuator limits or portfolio weights), whereas input-dependent constraints involve a dynamic geometry C(z) conditioned on the input. Our work primarily targets the former, establishing a rigorous geometric framework for fixed convex sets. While strict constraint satisfaction is essential, the quality of the learning signal—specifically, the ability of backpropagation to provide informative gradients in high-noise regimes—remains under-explored. Existing approaches prioritize inference speed and feasibility during training and execution. However, convergence behavior toward the true solution and the ultimate optimality gap are less understood, particularly when the enforcement layer significantly alters the unconstrained network output. While this review is not exhaustive—with ongoing developments ranging from accelerated orthogonal projections [29] to the use of decision rules for constraint enforcement [30]—different applications and noise profiles often demand alternatives to standard orthogonal projection to maintain superior optimization properties.

Table 3: Comparison with state-of-the-art constraint layers. We position Soft-Radial Projection among constructive geometric layers that guarantee feasibility without high-dimensional iterative solvers.

| Method | Constraint Scope | Input Dep. | Satisfaction | Computation | Gradient Landscape | Univ. Approx. |
| --- | --- | --- | --- | --- | --- | --- |
| Soft-Penalty | Any | Yes | No (Penalty) | Closed-Form | Smooth (infeasible) | Yes |
| DC3 [13] | General | Yes | Approx.⋆ | Iterative (GD) | Step-size sensitive | Unknown |
| RAYEN [8] | Convex (Lin/QC/SOC/LMI) | Limited | Strict | Closed-Form | Clipped / Flat | Unknown |
| HardNet-Aff [16] | Affine | Yes | Strict | Closed-Form | Saturated (Boundary) | Yes |
| HP [15] | Ball-Homeomorphic | Yes | Strict | Bisection | Iterative search | Yes |
| HoP (Polar) [31] | Star-Convex | Yes | Strict (Int.) | Closed-Form† | Polar stagnation | Unknown |
| RP [14] | Convex (Lin/Quad) | Limited | Strict (Int.) | Closed-Form | Smooth (Saturating) | Unknown |
| SRP (Ours) | Convex | No‡ | Strict (Int.) | C.-F. / 1D Root | Full-rank Jacobian a.e. | Yes |

⋆Asymptotic (linear constraints); heuristic/approximate otherwise; truncated correction in practice.

†HoP requires a per-sample interior anchor and a ray–boundary intersection query.

‡Current focus is on fixed sets C, though formulation supports dynamic anchors.

## A.1 Approximation and Optimization Approaches

**Soft penalties and activations.** The most straightforward approach, favored by many industry practitioners, relaxes strict constraints into the training objective. Penalty-based methods augment the loss function with a regularization term proportional to the magnitude of constraint violations [32]. While this preserves the smoothness of the optimization landscape, it fundamentally fails to guarantee feasibility during inference, particularly in high-dimensional spaces where the volume of the feasible set relative to the ambient space can become negligible. Similarly, standard activation functions (e.g., Sigmoid, Softmax) offer computationally efficient bounds for elementary box or simplex constraints but lack the topological expressivity to model complex coupled constraints or polyhedral boundaries.

**Differentiable optimization and iterative correction.** To ensure strict satisfaction, a second family of methods embeds optimization solvers directly into the network architecture. Differentiable optimization layers, such as OptNet [11] and CVXPYLayers [12], compute the orthogonal projection of a prediction onto C by solving a convex program during the forward pass. DC3 [13] instead utilizes a completion–correction scheme, where equality constraints are satisfied via variable completion and inequality violations are reduced through iterative gradient-based correction. While mathematically general, these approaches introduce significant computational overhead. Furthermore, backpropagating through these layers typically relies on implicit differentiation, which assumes the inner solver has reached a stationary point. When truncated for real-time efficiency (e.g., fixed-iteration limits), this assumption is violated, leading to conflict-prone gradient updates where the descent direction of the task loss contradicts the incomplete constraint correction.

## A.2 Constructive Geometric Layers

To circumvent the computational cost of iterative solvers, recent research focuses on “Feasibility by Construction” via closed-form surjective mappings Proj : $\mathbb { R } ^ { n } \to { \mathcal { C } }$ . We classify these geometric approaches into three distinct families:

**Gauge and boundary projections.** RAYEN [8] enforces convex constraints by selecting a fixed interior point and rescaling a predicted direction so that the endpoint remains feasible; the mapping is identity when the step stays inside the set, and otherwise returns the first ray–boundary intersection. HardNet-Aff [16] targets input-dependent affine inequalities via a closed-form pseudoinverse-based correction that clamps violated constraints to their bounds while moving in directions parallel to already-satisfied constraint boundaries. While both layers are computationally efficient, their piecewise ray/clamping structure can suppress learning signals when constraints are active (e.g., RAYEN becomes insensitive to step magnitude after rescaling, and HardNet-Aff can attenuate gradient components in constraint-normal directions). This suppression can bias training toward boundary-feasible outputs and reduce interior exploration.

**Topological diffeomorphisms.** To utilize the set’s interior, topological methods reshape the output space. Homeomorphic Projection (HP) [15] learns a bi-Lipschitz invertible neural network (INN) that approximates a minimum-distortion homeomorphism between the constraint set and a unit ball. At inference, HP maps an infeasible prediction into the ball via the INN inverse and then performs a k-step bisection along the ray to the ball center, requiring repeated INN forward evaluations and feasibility checks; the resulting boundary-feasible point trades computation for accuracy through the bisection depth and depends on the learned mapping distortion. Polar coordinate methods like HoP [31] attempt an analytic solution but introduce polar stagnation, singularities at the origin where angular components are undefined, resulting in numerical instability near the geometric center.

**Radial interior mappings.** Closely related to our work, Konstantinov and Utkin [14] propose a “ray-projection” layer that constructs feasible points by scaling a direction vector r from an interior anchor. While effective, this requires a specialized architecture that learns separate polar coordinates $( g ( r , s ) )$ rather than a direct map of the ambient Euclidean space. Furthermore, these constructions typically do not furnish a global bijection between R<sup>n</sup> and Int(C), potentially resulting in saturating radial behavior due to the choice of bounded scaling functions (e.g., sigmoids).

**Our contribution: Soft-radial projection.** We propose a drop-in reparameterization layer for fixed closed convex sets with a non-empty interior. Our mapping acts directly on the unconstrained ambient prediction u $\in \mathbb { R } ^ { n }$ as a unified radial homeomorphism $\widetilde { \mathbb { R } } ^ { n } \rightarrow \mathrm { I n t } ( \mathcal { C } )$ . For standard convex geometries—such as balls, ellipsoids, and boxes—the mapping admits a closed-form solution. For general convex sets, we utilize an efficient monotonic 1D root-finding procedure. Crucially, we ensure the mapping is differentiable with an invertible Jacobian almost everywhere, preventing the rank-collapse characteristic of boundary projections. This avoids exact projection-induced rank collapse, although the radial derivative diminishes as the unconstrained input moves farther beyond the feasible boundary. The construction also preserves the universal approximation property of the base network (Theorem 4.1).

## B Proofs

In the following sections, we provide complete proofs for the theoretical results. To facilitate readability, we restate each claim prior to its proof.

## B.1 Proofs of Section 2

We begin by establishing the regularity of the individual projection components.

**Lemma 2.3.** (Ray intersection and continuity). Let $\mathcal { C } \subset \mathbb { R } ^ { n }$ be nonempty, closed, and convex with nonempty interior, and assume $0 \in \mathrm { I n t } ( \dot { \mathcal { C } } )$ For any $u \in \mathbb { R } ^ { n }$ , the set $\{ \alpha \in [ 0 , 1 ] : \alpha u \in \mathcal { C } \}$ is a nonempty closed interval $[ 0 , \alpha ^ { \star } ( u ) ]$ for a unique $\dot { \alpha ^ { \star } } ( u )   \in   [ 0 , 1 ]$ , and $q ( u )   \in   { \mathcal { C } } .$ Moreover, $\alpha ^ { \star }$ is globally Lipschitz continuous and q is locally Lipschitz (and therefore differentiable almost everywhere by Rademacher’s theorem; see, $e . g . ,   I I 7 J ,$ Thm. 3.1.6).

Proof. Ray feasibility and intersection. Fix $u \in \mathbb { R } ^ { n }$ and consider scalars $\alpha \in [ 0 , 1 ]$ such that $\alpha u \in \mathcal { C }$ The map $\alpha \mapsto \alpha u$ is continuous and $\mathcal { C }$ is closed, so the set of feasible $\alpha \in [ 0 , \vec { 1 } ]$ is closed in $[ 0 , 1 ]$ and nonempty (since $\alpha = 0$ is always feasible). Convexity of C implies this set is convex in $\overline { { \mathbb { R } } } ,$ and any nonempty closed convex subset of R is an interval; hence it is of the form $[ 0 , \alpha ^ { \star } ( u ) ]$ for a unique $\alpha ^ { \star } ( u ) \in [ 0 , 1 ]$

Global Lipschitz continuity of α. Let $\gamma _ { \mathcal { C } } : \mathbb { R } ^ { n } \to [ 0 , \infty )$ denote the Minkowski functional (gauge) of ${ \mathcal { C } } ,$

$$
\gamma _ { \mathcal { C } } ( x ) : = \operatorname* { i n f } \{ t > 0 : x \in t \mathcal { C } \} .
$$

Standard properties of the gauge (see, e.g., Rockafellar [33], Thm. 14.5 and Chap. 13) imply that $\gamma \mathcal { C }$ is sublinear (convex and positively homogeneous) and finite on $\mathbb { R } ^ { n }$ when $0 \in \operatorname { I n t } ( { \mathcal { C } } )$ . Because $0 \in \operatorname { I n t } ( { \mathcal { C } } )$ , there exists $\delta > 0$ with $\left[ B ( 0 , \delta ) \right] \subset \mathcal { C }$ , which yields $\gamma _ { \mathcal { C } } ( x ) \leq \| x \| / \delta$ for all x and, by subadditivity of $\gamma \mathcal { C }$

$$
\gamma _ { \mathcal { C } } ( x ) - \gamma _ { \mathcal { C } } ( y ) \leq \gamma _ { \mathcal { C } } ( x - y ) \leq \frac { \| x - y \| } { \delta } \quad \forall \; x , y \in \mathbb { R } ^ { n } ,
$$

and

$$
\gamma _ { \mathcal { C } } ( y ) - \gamma _ { \mathcal { C } } ( x ) \leq \gamma _ { \mathcal { C } } ( y - x ) \leq \frac { \| y - x \| } { \delta } \quad \forall \; x , y \in \mathbb { R } ^ { n } .
$$

Taking the maximum of the two inequalities shows

$$
| \gamma _ { \mathcal { C } } ( x ) - \gamma _ { \mathcal { C } } ( y ) | \leq \frac { \| x - y \| } { \delta } \quad \forall \; x , y \in \mathbb { R } ^ { n } ,
$$

so $\gamma \mathcal { C }$ is Lipschitz with constant $1 / \delta .$

For $u   \neq   0 ,$ , the feasibility of $\alpha u   \in   \mathcal { C }$ is equivalent to $\alpha   \leq   1 / \gamma _ { \mathcal { C } } ( u )$ Therefore, the feasible $\alpha   \in   [ 0 , 1 ]$ form the interval $[ 0 , \operatorname* { m i n } \{ 1 , 1 / \gamma _ { \mathcal { C } } ( u ) \} ]$ , implying that $\alpha ^ { \star } ( u )   =   \operatorname* { m i n } \bigl ( 1 , 1 / \gamma _ { \mathcal { C } } ( u ) \bigr )$ , for $u \neq 0$ , while for $u = 0$ we clearly have $\alpha ^ { \star } ( u ) = 1$ . Define a helper function $\psi : [ 0 , \infty ) \to ( 0 , 1 ]$ by $\psi ( t ) : = \operatorname* { m i n } ( 1 , 1 / t )$ for $t > 0$ and $\psi ( 0 ) : = \dot { 1 }$ . The function $\psi$ is 1–Lipschitz on $[ 0 , \infty )$ , so for all $u , v \in \mathbb { R } ^ { n }$

$$
\begin{aligned} { | \alpha ^ { \star } ( u ) - \alpha ^ { \star } ( v ) | } & { { } = | \psi ( \gamma _ { \mathcal { C } } ( u ) ) - \psi ( \gamma _ { \mathcal { C } } ( v ) ) | } \\ { } & { { } \leq | \gamma _ { \mathcal { C } } ( u ) - \gamma _ { \mathcal { C } } ( v ) | \leq \frac { \| u - v \| } { \delta } . } \\ \end{aligned}
$$

Thus $\alpha ^ { \star }$ is globally Lipschitz with constant $1 / \delta .$

Local Lipschitz continuity $o f q .$ We now bound the variation of $q ( u ) = \alpha ^ { \star } ( u ) u$ on bounded sets. Let $R > 0$ and assume $\| v \| \stackrel { \cdot } { \leq } \mathring { R }$ and $\| u \| \leq R$ . Then

$$
\begin{aligned} { \| q ( u ) - q ( v ) \| } & { { } = \| \alpha ^ { \star } ( u ) u - \alpha ^ { \star } ( v ) v \| } \\ { } & { { } \leq \| \alpha ^ { \star } ( u ) ( u - v ) \| + \| v ( \alpha ^ { \star } ( u ) - \alpha ^ { \star } ( v ) ) \| } \\ { } & { { } \leq \| u - v \| + \| v \| \cdot | \alpha ^ { \star } ( u ) - \alpha ^ { \star } ( v ) | } \\ { } & { { } \leq \| u - v \| + \frac { \| v \| } { \delta } \left\| u - v \right\| } \\ { } & { { } \leq \Big ( 1 + \frac { R } { \delta } \Big ) \| u - v \| . } \\ \end{aligned}
$$

Hence $q$ is $( 1 + R / \delta )$ –Lipschitz on the ball $\{ u : \| u \| \leq R \}$ , which implies that $q$ is locally Lipschitz on $\mathbb { R } ^ { n }$ , completing the proof. □

Next, we analyze the structural properties of the constructed projection map.

**Lemma 2.7.** (Regularity of components). The boundary distance map t¯is continuous on the unit sphere $\{ v : \| v \| = \bar { 1 } \}$ (with values in $( 0 , \infty ] )$ . Moreover, under Assumption $2 . 4 , f _ { } { o r }$ any unit direction $v ,$ the scalar map $\psi _ { v }$ is continuous and strictly increasing, and its range is exactly $[ \dot { 0 , t } ( v ) )$ .

Proof. Continuity of $\bar { t } .$ We relate $\bar { t } ( v )$ to the Minkowski functional (gauge) $\gamma \mathcal { C }$ . By definition, $\overline { { t } } ( v ) \dot { = } 1 / \gamma _ { \mathcal { C } } ( v )$ (with the convention $1 / 0 = \infty )$ . Since $\gamma \mathcal { C }$ is continuous on $\bar { \mathbb { R } ^ { n } }$ (Lemma 2.3) and the inversion map is continuous on $[ 0 , \infty ) ^ { \dot { } }$ into $( 0 , \infty ]$ , the composition $v \mapsto { \bar { t } } ( v )$ is continuous on the unit sphere.

Properties of $[ \psi _ { v } ]$ . For $t \leq { \bar { t } } ( v )$ , we have $\psi _ { v } ( t ) = r ( t ^ { 2 } ) t$ . Strict monotonicity on this interval was established immediately following Assumption 2.4. For $\dot { t } > \bar { t } ( v )$ (which implies $\bar { t } ( v ) < \infty )$ , we have $\psi _ { v } ( t ) = r ( t ^ { 2 } ) \bar { t } ( v )$ , which is strictly increasing simply because r is increasing. Continuity holds at $t = { \bar { t } } ( v )$ as both expressions coincide. Finally, since $\psi _ { v } ( 0 ) = 0$ and $\begin{array} { r } { \operatorname* { l i m } _ { t \to \infty } \psi _ { v } ( t ) = \bar { t } ( v ) } \end{array}$ , the range is exactly $[ 0 , \bar { t } ( v ) )$ □

Building on these established properties, we prove that $p$ is indeed a homeomorphism.

**Theorem 2.8.** (Homeomorphism). Under Assumption $2 . 4 ,$ the soft-radial projection $p : \mathbb { R } ^ { n } \rightarrow$ Int(C) is a homeomorphism.

Proof. We first establish that $p$ is a bijection.

Injectivity. Let $u _ { 1 } , u _ { 2 } \in \mathbb { R } ^ { n }$ with $p ( u _ { 1 } ) = p ( u _ { 2 } )$ . Since $p$ preserves directions $( i . e . ,   p ( u ) \in \mathbb { R } _ { + } u )$ $u _ { 1 }$ and $u _ { 2 }$ must lie on the same ray, so $u _ { i }   =   t _ { i } v$ for some unit vector v and $t _ { i } \geq 0 .$ The scalar map $\psi _ { v }$ from Definition $2 . 6$ satisfies $p ( t _ { i } v ) = \psi _ { v } ( t _ { i } ) v$ . By Lemma $2 . 7 , \psi _ { v }$ is strictly increasing, so $\psi _ { v } ( t _ { 1 } ) = \psi _ { v } ( t _ { 2 } )$ implies $t _ { 1 } = t _ { 2 }$ , and hence $u _ { 1 } = u _ { 2 }$

Surjectivity. Let $x \in \operatorname { I n t } ( { \mathcal { C } } )$ . If $x = 0 , x = p ( 0 )$ . If $x \neq 0 ,$ set $v = x / \| x \|$ and $s = \| x \|$ . Since $x \in$ Int $( \mathcal { C } )$ , we strictly have $s   <   \bar { t } ( v )$ . By Lemma 2.7, the continuous scalar map $\psi _ { v }$ has range $[ 0 , \bar { t } ( v ) )$ . By the Intermediate Value Theorem, there exists a unique t such that $\psi _ { v } ( t ) = s ,$ , yielding $p ( t v ) = x$ . Moreover, $p$ is continuous on $\mathbb { R } ^ { n }$ as it is composed of the continuous scaling function r (Assumption $2 . 4 )$ and the continuous hard radial projection $q$ (Lemma 2.3). Thus, $p$ is a continuous bijection from $\mathbb { R } ^ { n }$ onto Int $( \mathcal { C } )$

Continuity of Inverse. Since $p$ is a continuous injection from $\mathbb { R } ^ { n }$ into an open subset of $\mathbb { R } ^ { n }$ , the Invariance of Domain theorem [34] guarantees that $p$ is an open map. Because $p$ is a continuous bijection that maps open sets to open sets, it is a homeomorphism between $\dot { \mathbb { R } } ^ { n }$ and its image Int(C). □

Finally, we analyze the differentiability of $p ,$ establishing that it is a diffeomorphism almost everywhere.

**Theorem 2.9.** (Differentiability and invertibility). Under Assumption 2.4, the soft-radial projection $p$ is differentiable almost everywhere on $\mathbb { R } ^ { n }$ . The Jacobian $J _ { p } ( u )$ is invertible at every point u where it exists.

Proof. By Lemma 2.3, q is locally Lipschitz and therefore differentiable almost everywhere by Rademacher’s theorem. Since r is $\dot { C } ^ { 1 }$ and strictly positive, the identities $p ( u ) = r ( \| u \| ^ { \sharp } ) q ( u )$ and $q ( u ) = p ( u ) / r ( \| u \| ^ { 2 } )$ show that $p$ and $q$ have the same domain of differentiability. Whenever $J _ { p } ( u )$ exists, the product rule gives

$$
J _ { p } ( u ) \; = \; r ( \| u \| ^ { 2 } ) \thinspace J _ { q } ( u ) \; + \; 2 \thinspace r ^ { \prime } ( \| u \| ^ { 2 } ) \thinspace q ( u ) \thinspace u ^ { \top } .\tag{5}
$$

At a boundary point $u = t _ { 0 } v$ with $\| v \| = 1$ and $t _ { 0 } = \bar { t } ( v )$ , the left and right derivatives of the radial profile $\psi _ { v }$ differ by $r ( t _ { 0 } ^ { 2 } ) > 0$ . Hence $p$ is not differentiable on $\partial \mathcal { C }$ . We now examine the Jacobian in the interior and exterior of the feasible set.

Interior points. For $u \in \operatorname { I n t } ( { \mathcal { C } } )$ we have $q ( u ) = u$ and $J _ { q } ( u ) = I$ , hence

$$
J _ { p } ( u ) = r ( \| u \| ^ { 2 } )   I + 2   r ^ { \prime } ( \| u \| ^ { 2 } )   u u ^ { \top } .
$$

For $\begin{array} { r } { u \neq 0 , } \end{array}$ this matrix has eigenvector $u / \| u \|$ , with corresponding eigenvalue $r ( \| u \| ^ { 2 } ) +$ $2   \| u \| ^ { 2 }   \dot { r ^ { \prime } } ( \| u \| ^ { 2 } )$ and all vectors orthogonal to u are eigenvectors with eigenvalue $r ( \| u \| ^ { 2 } )$ . Assumption 2.4 gives $r ( \rho ) > 0$ and $r ( \rho ) + 2 \rho   r ^ { \prime } ( \rho ) > 0$ for all $\rho \geq 0 ,$ , so $J _ { p } ( u ) \succ 0$ is invertible for all $u \in$ Int $\widetilde { ( \mathcal { C } ) \setminus \{ 0 \} }$ . At the origin, q coincides with the identity in a neighborhood of 0 (because $0 \in$ Int(C)), so $\tilde { J _ { q } ( 0 ) } = I$ and the rank-one term vanishes, giving $\left[ J _ { p } ( 0 ) = \bar { r } ( 0 )   I \right.$ , which is invertible since $r(0) > 0$

Exterior points. For $u \notin { \mathcal { C } } ,$ the gauge $\gamma _ { \mathcal { C } } ( u )   >   1$ and $q ( u )   =   u / \gamma _ { \mathcal { C } } ( u )   \in   \partial \mathcal { C }$ . Fix such a point where $p$ is differentiable. Then q is differentiable, and the identity $\widehat { \gamma _ { \mathcal { C } } ( u ) }   =   \| u \| / \| q ( u ) \|$ , valid throughout the exterior, implies that the gauge is differentiable there as well. Write $\lambda : = \gamma _ { \mathcal { C } } ( u ) > 1$ Differentiating the exterior expression for q yields

$$
J _ { q } ( u ) \; = \; \frac { 1 } { \lambda } I - \frac { 1 } { \lambda ^ { 2 } }   u \: \nabla \gamma _ { \mathcal { C } } ( u ) ^ { \top } .
$$

We establish that $J _ { p } ( u )$ is invertible by showing its kernel is trivial. Let $h \in \mathbb { R } ^ { n }$ satisfy $J _ { p } ( u ) h = 0$ We decompose $h$ with respect to the subspace $W = \{ w \in \mathbb { R } ^ { n } \mid u ^ { \top } w = 0 \}$ . Any h can be uniquely written as $h = h _ { W } + \beta u$ , where $h _ { W } \in W$ and $\beta \in \mathbb { R }$

First, we compute the product of $J _ { q } ( u )$ with the radial component. Since $\gamma \mathcal { C }$ is positively homogeneous of degree 1 by definition, Euler’s homogeneous function theorem implies $\nabla \gamma _ { \mathcal { C } } ( u ) ^ { \top } u =$ $\gamma _ { \mathcal { C } } ( u ) = \lambda$ . Using this relation, we find

$$
J _ { q } ( u ) u \; = \; \frac { 1 } { \lambda } u - \frac { 1 } { \lambda ^ { 2 } } u \underbrace { ( \nabla \gamma _ { \mathcal { C } } ( u ) ^ { \top } u ) } _ { \lambda } \; = \; \frac { 1 } { \lambda } u - \frac { 1 } { \lambda } u \; = \; 0 .
$$

For the orthogonal component $h _ { W }$ , we have

$$
J _ { q } ( u ) h _ { W } \; = \; \frac { 1 } { \lambda } h _ { W } - \frac { \nabla \gamma _ { \mathcal { C } } ( u ) ^ { \top } h _ { W } } { \lambda ^ { 2 } } u .
$$

Substituting $h = h _ { W } + \beta u$ and the expression for $J _ { p } ( u ) \left( 5 \right)$ into the condition $J _ { p } ( u ) h = 0$ yields

$$
\begin{array} { r } { r ( \| u \| ^ { 2 } ) J _ { q } ( u ) h _ { W } + 2 \beta \| u \| ^ { 2 } r ^ { \prime } ( \| u \| ^ { 2 } ) q ( u ) \; = \; 0 . } \end{array}
$$

Substituting the expansion of $J _ { q } ( u ) h _ { W }$ allows us to group terms proportional to u. The equation becomes

$$
\frac { r ( \| u \| ^ { 2 } ) } { \lambda } h _ { W } \; + \; \mu u = 0 ,
$$

where $\mu \in \mathbb { R }$ captures all radial coefficients:

$$
\mu = 2 \beta \| u \| ^ { 2 } r ^ { \prime } ( \| u \| ^ { 2 } ) \frac { 1 } { \lambda } - \frac { r ( \| u \| ^ { 2 } ) \nabla \gamma _ { \mathcal { C } } ( u ) ^ { \top } h _ { W } } { \lambda ^ { 2 } } .
$$

Projecting the vector equation onto the subspace $W$ eliminates $\mu u ,$ yielding

$$
\frac { r ( \| u \| ^ { 2 } ) } { \lambda } h _ { W } = 0 .
$$

Since $r > 0$ and $\lambda > 1$ , we must have $h _ { W } = 0 .$ Consequently, the radial term must also vanish, so $\mu u = 0$ , implying $\mu = 0$ . With $h _ { W } = 0$ , the expression for $\mu$ simplifies to

$$
2 \beta \| u \| ^ { 2 } r ^ { \prime } ( \| u \| ^ { 2 } ) \frac { 1 } { \lambda } = 0 .
$$

Assumption 2.4 ensures $r ^ { \prime } ( \rho ) > 0$ for $\rho > 0$ , so we must have $\beta = 0$ . Thus $h = 0 .$ , proving that $J _ { p } ( u )$ is invertible. Combining the results for interior and exterior points, we conclude that $p$ is differentiable almost everywhere and $J _ { p } ( u )$ is invertible wherever it exists. □

## B.2 Proofs of Section 3

We begin by establishing the equivalence of the optimal values between the unconstrained composite optimization $f ( u )$ and the constrained optimization objective.

**Theorem 3.1.** (Equivalence of optimal values). Let $\ell : \mathcal { C } \to \mathbb { R }$ be continuous. With $f : = \ell \circ p ,$ we have

$$
\operatorname* { i n f } _ { u \in \mathbb { R } ^ { n } } f ( u ) \; = \; \operatorname* { i n f } _ { x \in \operatorname { I n t } ( { \mathcal { C } } ) } \ell ( x ) \; = \; \operatorname* { i n f } _ { x \in { \mathcal { C } } } \ell ( x ) .
$$

Moreover, arg min $f \neq \emptyset   i f$ and only if arg min<sub>C</sub> ℓ intersects Int(C). In that case, $u ^ { \star } \in$ arg min $f   i f$ and only $\mathit { i f }   p ( u ^ { \star } ) \in \arg$ min<sub>C</sub> ℓ.

Proof. By bijectivity of $p : \mathbb { R } ^ { n } \to \operatorname { I n t } ( { \mathcal { C } } )$

$$
\operatorname* { i n f } _ { u \in \mathbb { R } ^ { n } } f ( u ) = \operatorname* { i n f } _ { x \in \operatorname { I n t } ( \mathcal { C } ) } \ell ( x ) .
$$

Since $u _ { 0 } \in \mathrm { I n t } ( \mathcal { C } )$ and C is convex, for any $x \in \mathcal { C }$ and $\varepsilon \in ( 0 , 1 ] , x _ { \varepsilon } : = ( 1 - \varepsilon ) x + \varepsilon u _ { 0 } \in \mathrm { I n t } ( \mathcal { C } )$ and $x _ { \varepsilon } \to x \; { \mathrm { a s } } \; { \dot { \varepsilon } } \; { \dot { \downarrow } } \; 0$ . By continuity, $\ell ( x _ { \varepsilon } ) \stackrel { \cdot } { \to } \ell ( x )$ , hence i $\operatorname { n f } _ { \operatorname { I n t } ( { \mathcal { C } } ) } \ell \leq \ell ( x )$ for all $x \in { \mathcal { C } } .$ , implying $\operatorname { i n f } _ { \operatorname { I n t } ( \mathcal { C } ) } \ell \leq \operatorname { i n f } _ { \mathcal { C } } \ell .$ Since Int $\mathfrak { i } ( \mathcal { C } ) \subseteq \mathcal { C } ,$ , we also have in $\operatorname { f } _ { \mathcal { C } } \ell \leq \operatorname { \widetilde { i n f } } _ { \operatorname { I n t } ( \mathcal { C } ) } \ell .$ Thus the optimal values coincide.

Finally, arg min $f \neq \emptyset$ holds if and only if there exists $x ^ { \star } \in \operatorname { I n t } ( { \mathcal { C } } )$ with $\textstyle \ell ( x ^ { \star } ) = \operatorname* { i n f } _ { x \in { \mathcal { C } } } \ell ( x )$ , in which case $\widehat { u ^ { \star } = p ^ { - 1 } ( x ^ { \star } ) }$ exists and satisfies $u ^ { \star } \in$ arg min $f .$ Conversely, if $u ^ { \star } \in$ arg min $f$ , then $p ( u ^ { \star } ) \in \mathrm { I n t } ( \mathcal { C } )$ satisfies $\begin{array} { r } { \dot { \ell } ( p ( u ^ { \star } ) ) = \operatorname* { i n f } _ { x \in \mathcal { C } } \ell ( x ) , i . e . , \dot { p } ( u ^ { \star } ) \in } \end{array}$ arg min<sub>C</sub> ℓ ∩ Int(C). □

Next, we establish the equivalence of stationary points between the two objectives.

**Proposition 3.2.** (Correspondence of stationary points). Assume ℓ is $C ^ { 1 }$ on Int(C). Wherever p is differentiable, with $f = \ell \circ p$ we have $\nabla f ( u ) = J _ { p } ( u ) ^ { \top }   \nabla \ell \big ( p ( u ) \big )$

Proof. The gradient identity follows from the chain rule, using that $p ( u )   \in   \mathrm { I n t } ( { \mathcal { C } } )$ for all u. If $J _ { p } ( u )$ is invertible and $\nabla f ( u )   =   J _ { p } ( u ) ^ { \top } \nabla \ell ( p ( u ) )   =   0$ , then $\nabla \ell ( p ( u ) )   =   0$ . The converse is immediate. □

**Value gap under bounded latent norm.** As discussed in Section 3, when the optimizer lies on the boundary $\partial \mathcal { C }$ , exact attainment under a strict-interior parameterization requires an unbounded latent norm. This is a structural property of any homeomorphism $p : \mathbb { R } ^ { n } \rightarrow$ Int(C): if a sequence $x _ { k }   \in   \mathrm { I n t } ( { \mathcal { C } } )$ converges to $x   \in   \partial \mathcal { C }$ , then necessarily $\| p ^ { - 1 } ( x _ { k } ) \| \to \infty$ Otherwise, a bounded subsequence $u _ { k _ { j } } : = \widetilde { p ^ { - 1 } } ( x _ { k _ { j } } )$ would have a convergent subsequence with limit $u \in \mathbb { R } ^ { n }$ , and continuity of p would imply $p ( u ) = x \in \partial \mathcal { C }$ , contradicting $p ( \mathbb { R } ^ { n } ) = \operatorname { I n t } ( { \mathcal { C } } )$

The practically relevant question is therefore the suboptimality induced by a bounded latent budget. Following the coordinate convention in Section 2, we work in translated coordinates and assume the anchor is at the origin. Hence, for every unit vector v, we have

$$
p ( t v ) = \psi _ { v } ( t ) v , \qquad \psi _ { v } ( t ) = r ( t ^ { 2 } ) \operatorname* { m i n } \{ t , \bar { t } ( v ) \} ,
$$

where $\bar { t } ( v )$ denotes the distance to the boundary along direction v. For a budget $M > 0$ , define the latent budget set $B _ { M } : = \{ u \in \mathbb { R } ^ { n } : \| u \| \leq M \}$ , the reachable feasible set $\mathcal { C } _ { M } : = p ( B _ { M } )$ , and the restricted optimal value

$$
\ell _ { M } ^ { \star } : = \operatorname* { i n f } _ { x \in \mathcal { C } _ { M } } \ell ( x ) = \operatorname* { i n f } _ { \| u \| \leq M } \ell ( p ( u ) ) .
$$

**Proposition** $3 . 3 .$ (Value gap under a latent norm budget). Assume the problem admits a boundary minimizer $x ^ { \star } \in$ arg min ${ } _ { x \in { \mathcal { C } } }   \ell ( x ) \cap \partial { \mathcal { C } }$ with $x ^ { \star }   =   \bar { t } ( v ^ { \star } )   v ^ { \star }$ for some unit vector $v ^ { \star } ,$ , and assume that ℓ is globally L-Lipschitz on C. Define the boundary deficit $\delta _ { M } ( v )   : =   \bar { t } ( v )   -   \psi _ { v } ( M )$ . Then $0 \leq \ell _ { M } ^ { \star } - \ell ^ { \star } \leq L   \delta _ { M } ( v ^ { \star } )$ . In particular, $\mathit { i f }   M \geq \bar { t } ( v ^ { \star } )$ , then $\delta _ { M } ( v ^ { \star } ) = ( 1 - r ( M ^ { 2 } ) ) \bar { t } ( v ^ { \star } )$ , and hence $\begin{array} { r } { \widehat { 0 } \leq \ell _ { M } ^ { \star } - \ell ^ { \star } \leq \widehat { L } ( \widehat { 1 } - r ( M ^ { 2 } ) )   \bar { t } ( v ^ { \star } ) } \end{array}$

Proof. Let $x _ { M } : = p ( M v ^ { \star } ) = \psi _ { v ^ { \star } } ( M )   v ^ { \star }$ . Since $M v ^ { \star } \in B _ { M }$ , we have $x _ { M } \in \mathcal { C } _ { M } , \mathrm { s o } \; \ell _ { M } ^ { \star } \leq \ell ( x _ { M } )$ Moreover, since $\mathcal { C } _ { M } \subseteq \mathcal { C }$ , we have $\ell ^ { \star } \leq \ell _ { M } ^ { \star }$ . Using also $\ell ^ { \star } = \ell ( x ^ { \star } )$ , we obtain

$$
\begin{array} { l l } { 0 \leq \ell _ { M } ^ { \star } - \ell ^ { \star } \leq \ell ( x _ { M } ) - \ell ( x ^ { \star } ) \leq L \| x _ { M } - x ^ { \star } \| . } \\ \end{array}
$$

Because $x _ { M }$ and $x ^ { \star }$ lie on the same ray, $\begin{array} { r } { \| x _ { M } - x ^ { \star } \| = \bar { t } ( v ^ { \star } ) - \psi _ { v ^ { \star } } ( M ) = \delta _ { M } ( v ^ { \star } ) } \end{array}$ . If $M \geq { \bar { t } } ( v ^ { \star } )$ then $\psi _ { v ^ { \star } } ( M ) \; = \; r ( M ^ { 2 } ) \bar { t } ( v ^ { \star } )$ , which gives $\delta _ { M } ( v ^ { \hat { \star } } ) \; = \; ( 1 - r ( M ^ { 2 } ) ) \dot { \bar { t } } ( v ^ { \star } )$ and hence the stated specialization. □

The same argument also shows that no value gap is induced when the constrained problem admits an interior minimizer that is reachable under the budget. Indeed, if $x ^ { \circ } \in \operatorname { a r g } \operatorname { m i n } _ { x \in \mathcal { C } } \ell ( x ) \cap \operatorname { I n t } ( \mathcal { C } )$ then $u ^ { \circ } : = p ^ { - 1 } ( x ^ { \circ } )$ has finite norm. Hence, for every $M \geq \| u ^ { \circ } \|$ , we have $x ^ { \circ } \in \mathcal { C } _ { M }$ and therefore $\ell _ { M } ^ { \star } = \ell ^ { \star }$

We then extend this analysis to show that stationary points of the composite objective correspond to global minimizers of the constrained problem.

**Corollary 3.4.** (Global optimality of interior stationary points for convex losses). Assume ℓ is convex and $C ^ { 1 }$ on Int(C), and let $f : = \ell \circ p .$ If p is differentiable at u and $\nabla f ( u ) = 0 ,$ , then $p ( u )$ is a global minimizer of ℓ over C.

Proof. Let p be differentiable at u with $\nabla f ( u ) = 0$ . Then $J _ { p } ( u )$ is invertible by Theorem 2.9. By Proposition 3.2, $\nabla \ell ( p ( u ) ) = 0$ . Since $p ( u ) \in \operatorname { I n t } ( { \mathcal { C } } )$ and ℓ is convex, $\nabla \ell ( p ( u ) ) = 0$ implies that $p ( u )$ is a global minimizer of ℓ over Int(C), and hence over C by continuity. □

We now investigate the convergence rate and demonstrate the absence of a global Polyak-Łojasiewicz (PL) condition, which necessitates a more nuanced convergence analysis.

**Lemma 3.5.** (Absence of a global PL inequality in general). Even $\mathit { i f } \mathcal { C } : = B _ { 1 } ( 0 ) ,   \ell ( x ) : = \| x \| ^ { 2 }$ and $u _ { 0 } : = 0$ , there exists no function r satisfying Assumption $2 . 4$ such that $f = \ell \circ p$ satisfies a global PL inequality on $\mathbb { R } ^ { n }$

Proof. The unique minimizer of ℓ over C is $x ^ { \star } = 0 .$ , and the corresponding optimal value $\ell ^ { \star } = 0$ Fix a unit vector v and consider $u ( t ) : = t v$ with $t \geq 0$ . For $\mathcal { C } = \hat { B _ { 1 } } ( 0 )$ the hard radial projection is $q ( u ) = u { \mathrm { ~ i f ~ } } \| u \| \leq 1$ and $q ( u ) \stackrel { \leftrightarrow } { = } u / \| u \|$ otherwise; hence for $t \geq 1$ we have $q ( u ( t ) ) = v$ and therefore

$$
p ( u ( t ) ) \; = \; r ( t ^ { 2 } )   v , \qquad f ( u ( t ) ) \; = \; \| p ( u ( t ) ) \| ^ { 2 } \; = \; r ( t ^ { 2 } ) ^ { 2 } .
$$

Since $r ( t ^ { 2 } ) \to 1 \; { \mathrm { a s } } \; t \to \infty$ , we obtain

$$
f \big ( u ( t ) \big ) - f ^ { \star } \; = \; r ( t ^ { 2 } ) ^ { 2 } \; \to \; 1 \quad ( t \to \infty ) ,
$$

so along this ray the suboptimality converges to a strictly positive constant. Next, compute the gradient for $t > 1$ . On $\{ \| u \dot { \| } > 1 \}$ , the hard radial projection $q ( u ) = u / \| u \|$ has Jacobian

$$
J _ { q } ( u ) \; = \; \frac { 1 } { \| u \| } \Big ( I - \frac { u u ^ { \top } } { \| u \| ^ { 2 } } \Big ) ,
$$

so at $u ( t ) = t v$

$$
J _ { q } ( u ( t ) ) \; = \; \frac { 1 } { t } \big ( I - v v ^ { \top } \big ) .
$$

Substituting the expression for the Jacobian $J _ { p } ( u )$ given in (5), we obtain for $t > 1$

$$
J _ { p } ( u ( t ) ) = \frac { r ( t ^ { 2 } ) } { t } ( I - v v ^ { \top } ) \: + \: 2 t \thinspace r ^ { \prime } ( t ^ { 2 } ) \thinspace v v ^ { \top } .
$$

By Proposition 3.2, the gradient is given by $\nabla f ( u ) = J _ { p } ( u ) ^ { \top } \nabla \ell ( p ( u ) )$ . Since $\ell ( x ) = \| x \| ^ { 2 }$ implies $\nabla \ell ( x ) = 2 x$ , and specifically $p ( u ( t ) ) = r ( t ^ { 2 } ) v$ , we obtain

$$
\nabla f ( u ( t ) ) \; = \; J _ { p } ( u ( t ) ) ^ { \top } \big ( 2 r ( t ^ { 2 } ) v \big ) \; = \; 2 r ( t ^ { 2 } ) J _ { p } ( u ( t ) ) v ,
$$

where the last equality follows from the symmetry of $J _ { p } ( u ( t ) )$ . When applying the Jacobian matrix to the vector $v ,$ the tangential term vanishes because $( I - v v ^ { \top } ) v = 0$ . Only the radial term remains

$$
J _ { p } ( u ( t ) ) v \; = \; \left( 2 t r ^ { \prime } ( t ^ { 2 } ) v v ^ { \top } \right) v \; = \; 2 t r ^ { \prime } ( t ^ { 2 } ) v .
$$

Substituting this back yields the final gradient norm

$$
\| \nabla f ( u ( t ) ) \| \; = \; \| 2 r ( t ^ { 2 } ) \cdot 2 t r ^ { \prime } ( t ^ { 2 } ) v \| \; = \; 4 \mathop { t } r ( t ^ { 2 } ) \mathop { r ^ { \prime } ( t ^ { 2 } ) } .
$$

It remains to show the existence of a sequence $t _ { k } ~ \rightarrow ~ \infty$ such that $t _ { k } r ^ { \prime } ( t _ { k } ^ { 2 } ) ~ \rightarrow ~ 0$ Since $\begin{array} { r } { \operatorname* { l i m } _ { \rho \to \infty } r ( \rho )   =   1 } \end{array}$ , we have $\begin{array} { r } { \int _ { 0 } ^ { \infty } r ^ { \prime } ( \rho )   d \rho   =   1   -   r ( 0 )   <   \infty } \end{array}$ We claim there exists a sequence $\rho _ { k } \to \infty$ such that ${ \sqrt { \rho _ { k } } }   r ^ { \prime } { \left( \rho _ { k } \right) } ^ { \circ }   \to   0 .$ . Indeed, if not, then there exist $\varepsilon > 0$ and $\rho _ { 0 } \geq 0$ such that ${ \sqrt { \rho } }   r ^ { \prime } ( \rho ) \geq \varepsilon$ for all $\rho \geq \rho _ { 0 }$ , which implies

$$
\int _ { 0 } ^ { \infty } r ^ { \prime } ( \rho )   d \rho \; \geq \; \varepsilon \int _ { \rho _ { 0 } } ^ { \infty } \frac { d \rho } { \sqrt { \rho } } \; = \; \infty ,
$$

a contradiction. Setting $t _ { k }   : =   \sqrt { \rho _ { k } }$ yields $t _ { k } \to \infty$ and $t _ { k } r ^ { \prime } ( t _ { k } ^ { 2 } )   \rightarrow   0$ . Along $u ( t _ { k } )   =   t _ { k } v$ we therefore have $\| \nabla f ( u ( \tilde { t } _ { k } ) \tilde { ) } \| \to \overset { \pmb { \mathbf { v } } } { 0 }$ while $f ( u ( t _ { k } ) ) - f ^ { \star } \to 1$ . Consequently, no $\mu > 0$ can satisfy a global PL inequality $\| \widehat { \nabla f ( u ) } \| ^ { 2 } \geq 2 \mu \left( f ( u ) - \widehat { f ^ { \star } } \right)$ for all $u \in \mathbb { R } ^ { n }$ □

Although the global PL condition fails in general (Lemma 3.5), this does not preclude standard first-order guarantees on compact iterate sets. The key distinction is between generic differentiability and smoothness. Since the soft-radial map is locally Lipschitz, exact nondifferentiability events are typically avoided under continuous sampling assumptions; this justifies ordinary backpropagation at generic iterates. However, almost-everywhere differentiability is weaker than the L-smoothness required by the classical smooth SGD rate. When iterates may cross boundary or active-face switching surfaces of the soft-radial map, the natural regularity class is nonsmooth. Proposition 3.6 therefore states the compact-iterate nonsmooth guarantee, while the usual smooth SGD guarantee is recovered only as a special case when the reachable latent outputs remain in a compact region on which the soft-radial map is $C ^ { 2 }$ ; see, $e . g .$ , Ghadimi and Lan [35], Bottou et al. [36], Clarke [37], and Davis et al. [18].

Generic differentiability. Let $\Sigma _ { p }$ denote the set of points where the projection $p$ is non-differentiable. Because $p$ is locally Lipschitz (Lemma 2.3), Rademacher’s theorem dictates that $\Sigma _ { p }$ has a Lebesgue measure of zero. Let $\Phi ( \theta , z ) : = g _ { \theta } ( z )$ represent the unconstrained network mapping. Assuming the parameters and inputs $( \theta , z )$ possess a joint density, and that the network mapping is non-degenerate (i.e., its Jacobian maintains full rank, rank $D _ { ( \theta , z ) } \Phi = n$ almost everywhere), the coarea formula guarantees that the network’s output $\Phi ( \theta , z )$ has a distribution absolutely continuous with respect to Lebesgue measure. Because the network’s output distribution is absolutely continuous and the non-differentiable set $\Sigma _ { p }$ has zero volume, it follows that $\mathbb { P } ( g _ { \theta } ( z ) \in \Sigma _ { p } ) = 0$ Under these assumptions, backpropagation through $p$ is well-defined almost surely. For standard fully connected networks with a free output bias, this non-degenerate condition is immediate because the derivative of $g _ { \theta } ( z )$ with respect to the output bias has full row rank. If the law of $\theta _ { t }$ remains absolutely continuous along training and fresh samples $z _ { t }$ are drawn from a density, the same argument applies at every finite iterate. This absolute-continuity preservation holds, for example, under full-dimensional additive continuous noise, or may be imposed as an assumption on the stochastic update map. Importantly, this almost-sure differentiability statement does not imply L-smoothness of the population objective; a locally Lipschitz function can be differentiable almost everywhere while still having gradient jumps.

**Assumption B.1** (Compact stochastic approximation regime). The iterates generated by stochastic subgradient descent remain in a compact set $K \subset \mathbb { R } ^ { \tilde { d _ { \theta } } }$ The objective $\bar { F ( \theta ) }   : =   \mathbb { E } _ { z } [ \check { \ell } ( p ( g _ { \theta } ( z ) ) ) ]$ is locally Lipschitz and tame on a neighborhood of $K$ , and is bounded below on $\bar { K }$ . Moreover, the stochastic oracle satisfies the standard measurability, bounded-noise, and subgradient-oracle conditions of tame nonsmooth stochastic approximation.

**Proposition 3.6.** (Compact-iterate nonsmooth convergence). Suppose Assumption B.1 holds. Then stochastic subgradient descent with step sizes $\begin{array} { r } { \eta _ { t }   \rightarrow   0 , \; \sum _ { t } \eta _ { t }   =   \infty , \; \sum _ { t } \dot { \eta } _ { t } ^ { 2 }   <   \infty } \end{array}$ satisfies the subsequential convergence guarantee of Davis et al. ${ \mathit { I I 8 ,   C o r ~ 5 . 9 1 } }$ almost surely, every accumulation point $o f \left\{ \theta _ { t } \right\}$ is Clarke stationary. Equivalently, for every convergent subsequence $\theta _ { t _ { j } }   \rightarrow \bar { \theta } ,   0 \in$ $\partial ^ { \circ } F ( { \bar { \theta } } )$ a.s., where ${ \hat { \mathcal { O } } } ^ { \circ } F$ denotes the Clarke subdifferential.

Proof. By Lemma 2.3, the soft-radial map $p$ is locally Lipschitz. Therefore, whenever $g _ { \theta }$ and ℓ are locally Lipschitz on compact sets, the single-sample composite $\theta \mapsto \ell ( p ( g _ { \theta } ( z ) ) )$ is locally Lipschitz on compact parameter sets. In the empirical finite-sum setting,

$$
F ( \theta ) = \frac { 1 } { m } \sum _ { i = 1 } ^ { m } \varphi _ { i } ( \theta ) , \qquad \varphi _ { i } ( \theta ) : = \ell ( p ( g _ { \theta } ( z _ { i } ) ) ) ,
$$

local Lipschitzness is preserved under finite summation, so $F$ is locally Lipschitz on a neighborhood of $K$ . For general population expectations, local Lipschitzness can be verified using a uniform or integrable Lipschitz envelope, or assumed directly as in the proposition.

Tameness is also preserved under finite compositions and finite sums, provided the functions involved are definable in a common o-minimal structure. This covers standard semialgebraic settings, including ReLU networks, polyhedral feasible sets, and algebraic radial maps. Logistic sigmoid and tanh-type activations can be handled in o-minimal structures containing the exponential function; otherwise, tameness should be verified or assumed directly.

On compact sets where the summands have a common Lipschitz constant, Clarke subgradients are uniformly bounded. Together with the compact-iterate, measurability, bounded-noise, and subgradient-oracle assumptions stated in the proposition, the tame nonsmooth stochastic approximation result of Davis et al. [18, Cor. 5.9] applies. Hence every accumulation point of the stochastic subgradient iterates is Clarke stationary almost surely. □

Smooth special case. The classical smooth SGD convergence rate can be recovered under a stronger "compact-patch" condition, which ensures the network’s outputs remain within a smooth region of the projection layer. Let $V \supset K$ be an open convex neighborhood around the compact iterate set $K ,$ and let $\mathcal { Z }$ be compact with $\operatorname { s u p p } ( \mathbb { P } _ { Z } ) \subseteq \mathcal { Z }$ . We define the reachable latent set as $\mathcal { U } _ { V } : = \{ g _ { \theta } ( z )$ $\theta \in \overline { { V } } , z \in \mathcal { Z } \}$ . Suppose $\mathcal { U } _ { V }$ is compactly contained in an open set $U$ where the projection is twice continuously differentiable $( p \in C ^ { 2 } ( U ) )$ . Furthermore, assume the loss ℓ is $C ^ { 2 }$ on a neighborhood of $p ( \mathcal { U } _ { V } )$ , and that the network $g _ { \theta }$ has uniformly bounded first and second derivatives with respect to $\theta$ on $\overline { { V } } \times \mathcal { Z }$ . Under these conditions, the composite objective $F$ has a bounded Hessian on $V ,$ making $F$ globally $L$ -smooth on $V$ for some finite $L$ . To see why, let $h ( u ) : = \ell ( p ( u ) )$ . For a fixed input $z ,$ define the sample loss as $\psi _ { z } ( \theta ) : = h ( g _ { \theta } ( z ) )$ . Applying the chain rule yields the gradient and Hessian:

$$
\begin{aligned} { \nabla _ { \theta } \psi _ { z } ( \theta ) = D _ { \theta } g _ { \theta } ( z ) ^ { \top } \nabla h ( g _ { \theta } ( z ) ) , } \\ { \nabla _ { \theta \theta } ^ { 2 } \psi _ { z } ( \theta ) = D _ { \theta } g _ { \theta } ( z ) ^ { \top } \nabla ^ { 2 } h ( g _ { \theta } ( z ) ) D _ { \theta } g _ { \theta } ( z ) + \sum _ { i } \partial _ { i } h ( g _ { \theta } ( z ) ) \: \nabla _ { \theta \theta } ^ { 2 } g _ { \theta , i } ( z ) . } \\ \end{aligned}
$$

Because of our compactness and bounded-derivative assumptions, all terms on the right-hand side are uniformly bounded on $\overline { { V } } \times \mathcal { Z }$ . This allows us to interchange differentiation and expectation, proving that $\nabla ^ { 2 } \dot { F }$ is uniformly bounded on $V$ . Consequently, if the stochastic-gradient oracle is unbiased and has bounded variance on $K$ , the standard nonconvex SGD bound of Ghadimi and Lan [35] applies. For a horizon-dependent constant step size $\eta _ { t } \equiv \eta = \Theta \big ( T ^ { - 1 / 2 } \big )$ with $\eta \leq 1 / L$ , we obtain

$$
\operatorname* { m i n } _ { 0 \leq t < T } \mathbb { E } \| \nabla F ( \theta _ { t } ) \| ^ { 2 } = \mathcal { O } ( T ^ { - 1 / 2 } ) .
$$

Geometric intuition. This compact-patch condition is fundamentally geometric. For smooth convex bodies, such as balls and ellipsoids, the ray-boundary intersection varies smoothly wherever it is transverse. However, for polyhedral sets—such as boxes, simplices, and capped simplices—the active boundary face changes depending on the ray direction, making $p$ only piecewise smooth. In these cases, the smooth SGD guarantee only holds while the reachable set $\mathcal { U } _ { V }$ stays a positive distance away from the boundary-switching and active-face switching surfaces. If the training iterates cross these surfaces, the objective becomes nonsmooth, and the Clarke-stationary guarantee detailed in Proposition 3.6 becomes the appropriate theoretical framework.

## B.3 Proofs of Section 4

Finally, we prove that the constrained model inherits the universal approximation capabilities of the underlying unconstrained architecture.

**Theorem 4.1.** (Universal approximation on $\mathcal { C } )$ . Let $\mathcal { Z } \subset \mathbb { R } ^ { d }$ be compact and let G be a universal approximator on $\mathcal { Z } .$ For every continuous function $h : \mathcal { Z } \to \mathcal { C }$ and every $\varepsilon   >   0 ,$ , there exists a function $g \in { \mathcal { G } }$ such that the constrained predictor $p \circ g$ satisfies $\textstyle \operatorname* { s u p } _ { z \in \mathcal { Z } } \| \thinspace p ( g ( z ) ) - h ( z ) \thinspace \| \; \leq \; \varepsilon .$

Proof. Without loss of generality, we assume $0 \in \operatorname { I n t } ( { \mathcal { C } } )$ serves as the anchor point (see Coordinate Convention in Section $2 )$ . Throughout this proof, we denote the uniform norm of a function $\psi : \mathcal { Z } \to$ $\mathbb { R } ^ { n }$ by $\begin{array} { r } { \| \psi \| _ { \infty } : = \operatorname* { s u p } _ { z \in \mathcal { Z } } \| \psi ( z ) \| } \end{array}$ . We separate the interior and boundary cases.

Interior case. Assume the target image satisfies $h ( \mathcal { Z } )   \subset   \mathrm { I n t } ( \mathcal { C } )$ . Since $p   :   \mathbb { R } ^ { n }   \to   \mathrm { I n t } ( { \mathcal { C } } )$ is a homeomorphism (Theorem 2.8), the function $\phi : = \overleftarrow { p ^ { - 1 } } \circ h : \overleftrightarrow { \mathcal { Z } } \rightarrow \mathbb { R } ^ { n }$ is continuous. Since $\mathcal { Z }$ is compact, the image $\phi ( \mathcal { Z } )$ is compact. Fix any $\delta _ { 0 }   >   0 ( e . g . ,   \delta _ { 0 }   =   1 )$ and define the compact δ<sub>0</sub>-thickening

$$
K : = \big \{ \xi \in \mathbb { R } ^ { n } \mid \operatorname { d i s t } \bigl ( \xi , \phi ( \mathcal { Z } ) \bigr ) \leq \delta _ { 0 } \big \} ,
$$

where dist $\begin{array} { r } { . ( \xi , A ) : = \operatorname* { i n f } _ { a \in A } \| \xi - a \| } \end{array}$ . By the local Lipschitz continuity of $p$ on the compact set $K ,$ there exists a constant $L _ { K } < \infty$ such that $\| p ( a ) - \dot { p } ( b ) \|   \leq   L _ { K } \| a - b \|$ for all $a , b \in \bar { K }$ . By the universality of $\mathcal { G } ,$ there exists a function $g \in { \mathcal { G } }$ such that

$$
\| g - \phi \| _ { \infty } \; \leq \; \delta , \qquad \delta : = \operatorname* { m i n } \Bigl \{ \delta _ { 0 } , \; \frac { \varepsilon } { L _ { K } } \Bigr \} .
$$

This implies $g ( \mathcal { Z } ) \subset K$ . Consequently, for all $z \in \mathcal { Z } ;$

$$
\begin{aligned} { \left\| p ( g ( z ) ) - h ( z ) \right\| } & { { } = \left\| p ( g ( z ) ) - p ( \phi ( z ) ) \right\| } \\ { } & { { } \leq L _ { K } \left\| g ( z ) - \phi ( z ) \right\| } \\ { } & { { } \leq L _ { K } \operatorname { \delta } \; \leq \; \varepsilon , } \\ \end{aligned}
$$

which implies $\| p \circ g - h \| _ { \infty } \leq \varepsilon ,$ proving the claim for the interior case.

Boundary case. For a general target $h : \mathcal { Z } \to \mathcal { C }$ , we define a strictly interior approximation $h _ { \varepsilon }$ by shrinking $h$ towards the anchor. Define the shrink operator $S _ { \tau } ( x ) : = ( 1 - \tau ) x$ . Since C is convex and $0 \in \overline { { \operatorname { I n t } } } ( \mathcal { C } )$ , we have $S _ { \tau } ( \mathcal { C } ) \subset \operatorname { I n t } ( \mathcal { C } )$ for any $\tau \in ( 0 , 1 )$ . Let $\dot { D } : = \| h \| _ { \infty } < \infty$ . If $D = 0 ,$ , then $h \equiv 0$ , and the interior case applies directly. Otherwise, we select a shrinkage factor τ sufficiently small to ensure $h _ { \varepsilon }$ remains within $\varepsilon / 2$ of $h .$ Specifically, set:

$$
\tau : = \operatorname* { m i n } \Bigl \{ { \textstyle \frac { 1 } { 2 } } , \; \frac { \varepsilon } { 2 D } \Bigr \} \in ( 0 , 1 ) , \qquad h _ { \varepsilon } : = S _ { \tau } \circ h .
$$

The uniform distance between the original and shrunken target is bounded by

$$
\| h _ { \varepsilon } - h \| _ { \infty } \; = \; \operatorname* { s u p } _ { z \in \mathcal { Z } } \| ( 1 - \tau ) h ( z ) - h ( z ) \| \; = \; \tau D \; \leq \; \frac { \varepsilon } { 2 } .
$$

Since the new target satisfies $h _ { \varepsilon } ( \mathcal { Z } ) \subset \operatorname { I n t } ( \mathcal { C } )$ , we can invoke the Interior case result with precision $\varepsilon / 2$ . This guarantees the existence of a function $g \in { \mathcal { G } }$ such that

$$
\| p \circ g - h _ { \varepsilon } \| _ { \infty } \leq \frac { \varepsilon } { 2 } .
$$

Finally, applying the triangle inequality yields the total error bound

$$
\| p \circ g - h \| _ { \infty } \; \leq \; \underbrace { \| p \circ g - h _ { \varepsilon } \| _ { \infty } } _ { \leq \varepsilon / 2 } \; + \; \underbrace { \| h _ { \varepsilon } - h \| _ { \infty } } _ { \leq \varepsilon / 2 } \; \leq \; \varepsilon .
$$

## C Extended Numerical Results

In this section, we first provide additional insights into the model parameters, specifically how the radial contraction function $r ( \cdot )$ and the scale parameter λ influence the effective optimization landscape. Next, we provide implementation details for the competitor algorithms, DC3 [13] and HardNet [16], which were adjusted to accommodate the (capped) simplex constraints considered in our experiments. We then detail the architectures and hyperparameters utilized within our study. Finally, we provide the experimental details needed to reproduce the reported benchmarks.

**Computational resources.** All experiments reported in the paper were run on a shared compute cluster using containerized single-GPU jobs. Each job was allocated one NVIDIA A100-SXM4-80GB GPU and 16 CPU cores. Training times (s) and inference times (ms) are reported for each experiment where applicable.

**Affine-hull parametrization.** For simplex and capped-simplex constraints, the feasible set lies in the affine hyperplane defined by the budget equality. For $\mathcal { C } ^ { \dot { } } \subseteq \{ w \in \mathbb { R } ^ { N } : \dot { \mathbb { 1 } } ^ { \top } w = 1 \}$ , where N denotes the number of assets or zones, a raw network output $u = \dot { g } _ { \theta } ( z ) \in \mathbb { R } ^ { N }$ defines the centered direction

$$
d = ( u - u _ { 0 } ) - \frac { 1 } { N } \mathbf { 1 } \mathbf { 1 } ^ { \top } ( u - u _ { 0 } ) .
$$

The ray search is then performed along $u _ { 0 } + t d .$ Since $\mathbf { 1 } ^ { \top } d = 0 ,$ , the entire ray remains in the affine hyperplane $\mathbf { 1 } ^ { \top } w = 1$ , and the boundary computation only needs to enforce the inequality constraints. The portfolio and ride-sharing experiments use this parametrization; ride-sharing applies it in the normalized unit-budget capped simplex before rescaling by the time-varying supply $\widehat { S _ { t } }$

## C.1 Sensitivity Analysis: Radial Contraction and Scaling

In Sec. 5.1 we introduced radial contraction functions $r ( \cdot )$ satisfying the properties of Assumption 2.4. For completeness, we restate them here. With fixed parameters $\varepsilon \in ( 0 , 1 )$ and $\lambda > 0$ , we consider three families:

$$
r ( \rho ) = \varepsilon + ( 1 - \varepsilon ) \frac { \rho } { \rho + \lambda }\tag{6}
$$

$$
r ( \rho ) = \varepsilon + ( 1 - \varepsilon ) \big ( 1 - e ^ { - \rho / \lambda } \big )\tag{7}
$$

$$
r ( \rho ) = \varepsilon + ( 1 - \varepsilon ) \operatorname { t a n h } ( \rho / \lambda )\tag{8}
$$

The rational radial contraction decays polynomially $( \mathcal { O } ( \rho ^ { - 1 } ) )$ , whereas the exponential and hyperbolic forms exhibit exponential decay. Consequently, the rational form preserves larger gradient magnitudes for predictions falling far outside the feasible set $( \rho \gg 1 )$ , which helps mitigate the vanishing gradient problem for extreme outliers.

Similar to the problem illustrated in Fig. 1, we evaluate the role of $r ( \cdot )$ in terms of warping the effective loss landscape $( \mathbf { A } ) ,$ influencing the training loss (B), and determining the convergence to the target $x ^ { * }$ . Figures 3, 4, and 5 visualize the effective loss landscape for the rational (6), exponential $( 7 )$ , and hyperbolic (8) functions, respectively. Furthermore, we illustrate in Fig. 6 how the minimum scaling threshold $\varepsilon$ modifies the landscape geometry surrounding the chosen anchor $u _ { 0 }$

![](images/page_22_chart_10.jpg)

(a) $\lambda = 0 . 5 .$

![](images/page_22_chart_12.jpg)

(b) $\lambda = 1 . 0 .$

![](images/page_22_chart_14.jpg)

(c) λ = 2.0

Figure 3: Soft-radial projection p(u) with rational radial contraction (6).

![](images/page_23_chart_0.jpg)

(a) λ = 0.5.

![](images/page_23_chart_2.jpg)

(b) λ = 1.0.

![](images/page_23_chart_4.jpg)

(c) λ = 2.0.

Figure 4: Soft-radial projection p(u) with exponential radial contraction (7).

![](images/page_23_chart_7.jpg)

(a) λ = 0.5.

![](images/page_23_chart_9.jpg)

(b) λ = 1.0.

![](images/page_23_chart_11.jpg)

(c) λ = 2.0.

Figure 5: Soft-radial projection p(u) with hyperbolic radial contraction (8).

![](images/page_23_chart_14.jpg)

(a) $\varepsilon = 0 . 0 0 1$

![](images/page_23_chart_16.jpg)

(b) $\varepsilon = 0 . 0 1$

![](images/page_23_chart_18.jpg)

(c) $\varepsilon = 0 . 1 .$

Figure 6: Soft-radial projection p(u) for varying minimum scaling threshold ε.

## C.2 Adaptation of Competitor Methods to Capped Simplex Constraints

We explain the adaptation of the competitor methods with respect to the capped simplex introduced in the portfolio setting and formally defined as

$$
\mathcal { C } \; = \; \Big \{ w \in \mathbb { R } ^ { N } \; \big | \; 0 \leq w , \; \mathbb { 1 } ^ { \top } w = 1 , \; w \leq c \Big \} ,
$$

where w is the portfolio weight and c is a cap on the weight.

**HardNet.** The HardNet framework [16] enforces feasibility by appending a differentiable projection layer to an unconstrained predictor $\dot { g _ { \theta } } : \mathcal { Z } \rightarrow \mathbb { R } ^ { N }$ . Given an input $z \in \mathcal { Z }$ and raw output u $\cdot : = g _ { \theta } ( z )$ the method considers input-dependent affine constraints of the form

$$
\underline { { b } } ( z ) \leq A ( z ) w \leq \bar { b } ( z ) .
$$

Min and Azizan [16] derive a closed-form projection for this case, denoted HardNet-Aff :

$$
P _ { \operatorname { H N } } ( u ; z ) \; = \; u \; + \; A _ { \operatorname { R } } ^ { \dagger } ( z ) \Big ( \operatorname { R e L U } \big ( \underline { { b } } ( z ) - A ( z ) u \big ) - \operatorname { R e L U } \big ( A ( z ) u - \bar { b } ( z ) \big ) \Big ) ,\tag{9}
$$

where $A _ { \mathrm { R } } ^ { \dagger } ( z )   : =   A ( z ) ^ { \top } \big ( A ( z ) A ( z ) ^ { \top } \big ) ^ { - 1 }$ is the Moore–Penrose right pseudoinverse. This closed form assumes that $A ( z )$ has full row rank (Assumption 5 in [16]), describing an underdetermined system. In our portfolio setting, the feasible set is a capped simplex; stacking the equality constraint with the 2N bound constraints yields an overdetermined affine system. Consequently, the matrix $\boldsymbol { A } \boldsymbol { A } ^ { \top }$ is singular and the right-pseudoinverse expression in (9) is not directly applicable. We therefore use a least-squares relaxation of the HardNet correction. This involves defining a (signed) violation vector

$$
v ( u ; z ) \; : = \; \operatorname { R e L U } \big ( \underline { { b } } ( z ) - A u \big ) - \operatorname { R e L U } \big ( A u - \bar { b } ( z ) \big ) .\tag{10}
$$

Since the resulting static constraint matrix A has full column rank in our construction, we compute a least-squares correction direction via the $l e \hat { H }$ pseudoinverse

$$
\Delta ( u ; z ) \; : = \; \operatorname { a r g } \operatorname* { m i n } _ { \Delta \in \mathbb { R } ^ { N } } \; \| A \Delta - v ( u ; z ) \| ^ { 2 } \; = \; A _ { \operatorname { L } } ^ { \dagger } v ( u ; z ) , \qquad A _ { \operatorname { L } } ^ { \dagger } : = ( A ^ { \top } A ) ^ { - 1 } A ^ { \top } .\tag{11}
$$

We then set $\tilde { w }   : =   u   +   \Delta ( u ; z )$ A conceptually broader but computationally slower alternative proposed by the authors for general convex constraints is to embed the projection as a differentiable convex optimization layer [12], referred to as HardNet-Cvx. To remove any remaining numerical residuals during evaluation, we additionally apply an exact orthogonal projection onto the capped simplex, $w = P ( \tilde { w } )$ , to guarantee w $\in \mathcal { C }$

**Symmetric DC3 for the capped simplex.** We adapt the Deep Constraint Completion and Correction (DC3) framework [13] to ${ \mathcal { C } } .$ Standard DC3 selects $N - 1$ independent variables and defines the remaining coordinate as dependent via the equality constraint. Applied directly to the raw network output $u \: = \: g _ { \theta } ( z )$ , this introduces an asymmetry: the dependent coordinate absorbs the entire sum deviation, often producing unstable magnitudes and gradients. To mitigate this, we employ a symmetric initialization that first distributes the sum deviation evenly by orthogonally projecting u onto the simplex hyperplane $\mathcal { H } : = \{ w \in \mathbb { R } ^ { N } : \mathbf { 1 } ^ { \top } w = 1 \}$ . Concretely, we set

$$
w ^ { ( 0 ) } \; : = \; P _ { \mathcal { H } } ( u ) \; = \; u - \frac { 1 } { N } \big ( \mathtt { 1 } ^ { \top } u - 1 \big ) \mathtt { 1 } \; \in \; \mathcal { H } .\tag{12}
$$

We then take the first $N - 1$ coordinates as free variables $\xi : = ( w _ { 1 } ^ { ( 0 ) } , \ldots , w _ { N - 1 } ^ { ( 0 ) } ) ^ { \top } \in \mathbb { R } ^ { N - 1 }$ and enforce the equality constraint through a completion map

$$
w ( \xi ) \; : = \; \left[ \begin{matrix} { \xi } \\ { 1 - \mathbb { 1 } ^ { \top } \xi } \\ \end{matrix} \right] ,\tag{13}
$$

which ensures $\mathbf { 1 } ^ { \top } w ( \xi ) = 1$ for all $\xi .$ To correct violations of the bound constraints $0 \leq w \leq c ,$ we minimize a squared hinge-residual energy

$$
\mathcal { V } ( \xi ) \; : = \; \sum _ { i = 1 } ^ { N } \Big ( \operatorname { R e L U } \big ( - w _ { i } ( \xi ) \big ) ^ { 2 } + \operatorname { R e L U } \big ( w _ { i } ( \xi ) - c _ { i } \big ) ^ { 2 } \Big ) ,\tag{14}
$$

via an unrolled gradient descent loop on the free variables

$$
\xi ^ { ( t + 1 ) } \; = \; \xi ^ { ( t ) } - \eta \mathop { \nabla _ { \xi } } \mathopen { } \mathcal { V } \big ( \xi ^ { ( t ) } \big ) , \qquad t = 0 , \ldots , L - 1 .\tag{15}
$$

The final output is given by $w ^ { ( L ) } = w ( \xi ^ { ( L ) } )$ . Gradients are backpropagated through the completion map (13), properly accounting for the dependence of the dependent coordinate on the free variables. Similar to the HardNet implementation, we apply an orthogonal projection during evaluation to ensure strict feasibility.

For the standard simplex, orthogonal projection uses a sorting-based threshold algorithm; for the capped simplex, it uses bisection on the dual threshold. For network-constrained polytopes, we use Dykstra’s algorithm with feasibility tolerance $1 0 ^ { - 6 }$

## C.3 Controlled Geometry Benchmarks

The application benchmarks combine several sources of difficulty: data noise, architecture choice, loss geometry, and constraint enforcement. We therefore include two controlled benchmarks whose purpose is to isolate the geometry of the projection layer itself. Both are amortized convex quadratic programs over the same type of affine polytope, $\mathcal { C } = \{ x \in \mathbb { R } ^ { n } : A _ { \mathrm { e q } } x = b _ { \mathrm { e q } } ,   A _ { \mathrm { i n e q } } x \leq \vec { b _ { \mathrm { i n e q } } } \}$ . The feasible set is known exactly, and each sample has a known constrained optimizer. We can therefore vary one geometric property at a time while keeping the data-generating process fixed, and evaluate methods by optimality gap, training time, and inference latency.

**Boundary-margin benchmark.** The first benchmark varies the distance between the downstream optimizer and the boundary. For each sample, we draw a direction from an interior reference point and place the quadratic minimizer at a prescribed relative margin η from ∂C. Smaller values of η generate instances whose optimum lies closer to a boundary face. This is the regime in which boundary-valued enforcement maps, such as hard radial maps or orthogonal projections, can lose informative gradients by mapping many infeasible predictions to the same face. The projection anchor u<sub>0</sub> is fixed throughout, so changes in the results reflect sensitivity to the location of the optimum rather than changes in anchor quality.

Table 4: Boundary-margin sensitivity results aggregated over five seeds (mean ± std).

| η | Method | Rel. gap↓ | Training [s]↓ | Inference [ms]↓ |
| --- | --- | --- | --- | --- |
| 0.1 | O-Proj | 0.07(0.01) | 689.43(50.03) | 135.40(52.87) |
| 0.1 | DC3 | 0.07(0.01) | 33.35(0.59) | 25.74(2.72) |
| 0.1 | HardNet | 0.07(0.01) | 3.15(0.10) | 1.17(0.15) |
| 0.1 | RAYEN | 0.03(0.00) | 2.60(0.47) | 1.10(0.23) |
| 0.1 | SRP | 0.02(0.00) | 3.43(0.16) | 1.27(0.32) |
| 0.01 | O-Proj | 0.07(0.01) | 800.86(40.53) | 180.47(73.27) |
| 0.01 | DC3 | 0.07(0.01) | 33.48(1.60) | 27.73(2.34) |
| 0.01 | HardNet | 0.07(0.01) | 2.75(0.07) | 0.99(0.05) |
| 0.01 | RAYEN | 0.03(0.00) | 2.56(0.38) | 0.93(0.16) |
| 0.01 | SRP | 0.03(0.00) | 2.67(0.17) | 0.90(0.09) |
| 0.0 | O-Proj | 0.07(0.01) | 803.97(19.46) | 224.84(104.72) |
| 0.0 | DC3 | 0.07(0.01) | 33.99(1.57) | 34.54(8.36) |
| 0.0 | HardNet | 0.07(0.01) | 2.67(0.13) | 0.96(0.11) |
| 0.0 | RAYEN | 0.03(0.00) | 2.60(0.42) | 0.94(0.21) |
| 0.0 | SRP | 0.03(0.00) | 2.10(0.15) | 0.69(0.02) |

**Anchor-conditioning benchmark.** The second benchmark holds the feasible set, data distribution, and constrained optima fixed, and varies only the interior anchor $u _ { 0 }$ used by radial methods. We move the anchor toward ∂C through an anchor-slack parameter $\delta ,$ with smaller δ indicating a lower-slack anchor. Since the underlying quadratic programs do not change, variation across this table should be interpreted as conditioning induced by the projection geometry, not as a change in statistical or optimization difficulty.

**Boundary optima and matched hard-radial control.** To examine the effect of finite latent norm budgets when optimal solutions lie on the feasible boundary, we consider 1,024 quadratic optimization instances over a fixed polytope in $\mathbb { R } ^ { 1 2 }$ with intrinsic dimension eight, four equality constraints, and 32 inequalities. Each instance has an optimum on a designated facet, with boundary-pressure parameter $\beta = 1$ SRP uses the rational contraction with $\lambda = 1$ and $\varepsilon = 0 . 0 5$ . As a control, we introduce a matched hard-radial projection (Matched HR) that applies the same latent norm budget M and contracts the hard-radial output toward the anchor by $r ( M ^ { 2 } )$ . This matches the limiting interior margin of SRP while retaining the many-to-one behavior of hard radial projection. Both methods use a two-layer MLP of width 64, trained for 50 epochs over five seeds. Performance is measured by the test-set mean objective gap, normalized by the improvement from the anchor to the constrained optimum.

Table 5: Anchor-sensitivity results aggregated over five seeds (mean ± std).

| δ | Method | Rel. gap↓ | Training [s]↓ | Inference [ms]↓ |
| --- | --- | --- | --- | --- |
| 0.1 | O-Proj | 0.07(0.01) | 561.24(24.90) | 168.92(64.50) |
| 0.1 | DC3 | 0.07(0.01) | 46.58(9.42) | 34.53(20.08) |
| 0.1 | HardNet | 0.07(0.01) | 11.36(3.12) | 6.58(4.51) |
| 0.1 | RAYEN | 0.04(0.00) | 7.95(1.11) | 1.93(1.15) |
| 0.1 | SRP | 0.04(0.00) | 8.06(2.62) | 2.38(1.31) |
| 0.01 | O-Proj | 0.07(0.01) | 571.92(17.42) | 205.95(74.30) |
| 0.01 | DC3 | 0.07(0.01) | 43.76(6.59) | 50.04(24.16) |
| 0.01 | HardNet | 0.07(0.01) | 2.52(0.07) | 0.77(0.30) |
| 0.01 | RAYEN | 0.05(0.01) | 3.86(1.18) | 0.95(0.52) |
| 0.01 | SRP | 0.04(0.00) | 2.89(0.45) | 0.78(0.15) |

Table 6: Relative regret for boundary-optimum instances under different latent norm budgets M, aggregated over five seeds (mean ± std). Lower is better.

| M | Matched HR | SRP |
| --- | --- | --- |
| 1 | 0.4454(0.0035) | 0.4446(0.0034) |
| 2 | 0.1979(0.0048) | 0.1962(0.0038) |
| 4 | 0.0937(0.0057) | 0.0962(0.0044) |
| 8 | 0.0632(0.0060) | 0.0711(0.0047) |
| 16 | 0.0554(0.0060) | 0.0654(0.0046) |

Table 6 shows that relative regret decreases with the latent norm budget for both methods. Matched HR achieves lower mean regret for larger budgets, illustrating that injectivity alone does not guarantee superior optimization performance when the optimum lies on the boundary. Without an explicit latent norm budget, SRP achieves a relative regret of 0.0636 (0.0046), compared with 0.0529 (0.0061) for RAYEN.

**End-to-end training and fine-tuning.** To assess the applicability of SRP to pretrained neural networks, we compare direct end-to-end training with unconstrained pretraining followed by finetuning on 1,024 quadratic optimization instances over a fixed polytope in $\left[ \mathbb { R } ^ { 1 2 } \right.$ with intrinsic dimension eight. Direct end-to-end training optimizes the constrained model for 50 epochs. Alternatively, the base network is pretrained for 20 epochs to predict the reduced coordinates of the constrained optimizers using mean squared error, followed by 30 epochs of end-to-end fine-tuning. A third setting evaluates the pretrained network immediately after attaching the constraint layer, without fine-tuning (zero-shot). Results are aggregated over five seeds. Performance is measured by the test-set mean objective gap relative to the absolute optimal objective value, using a different normalization from the anchor-relative regret reported above.

Table 7 shows that end-to-end training and fine-tuning achieve comparable performance, with substantially larger objective gaps under zero-shot evaluation. SRP achieves lower mean gaps than RAYEN under both training strategies, whereas RAYEN performs better when the projection layer is applied without fine-tuning. These results demonstrate that SRP supports both direct end-to-end training and the adaptation of pretrained predictors.

Table 7: Relative objective gap under different training strategies, aggregated over five seeds (mean ± std).

<table><tr><td>Method</td><td>Training protocol</td><td>Relative gap↓</td></tr><tr><td rowspan="3">SRP</td><td>End-to-end (50 epochs)</td><td>0.0264 (0.0022)</td></tr><tr><td>Pretrained, zero-shot</td><td>0.2373 (0.0225)</td></tr><tr><td>Pretrained, fine-tuned (20+30 epochs)</td><td>0.0292 (0.0032)</td></tr><tr><td rowspan="3">RAYEN</td><td>End-to-end (50 epochs)</td><td>0.0312 (0.0030)</td></tr><tr><td>Pretrained, zero-shot</td><td>0.1762 (0.0301)</td></tr><tr><td>Pretrained, fine-tuned (20+30 epochs)</td><td>0.0361 (0.0049)</td></tr></table>

## C.4 Portfolio and Ride-Sharing Hyperparameters

Table 8 summarizes the hyperparameters used in the main experiments, distinguishing between the portfolio optimization and ride-sharing dispatch task. For both domains, we perform a grid search to select the optimal configuration based on validation performance. As noted earlier, for HardNet and DC3, we apply a final orthogonal projection to the candidate solution during evaluation only. This ensures feasibility of the reported decisions; the projection is not applied during training. Reported inference times include the evaluation-time correction.

Table 8: Hyperparameter settings for portfolio optimization and ride-sharing dispatch experiments.

| Parameter | Portfolio Optimization | Ride-Sharing Dispatch |
| --- | --- | --- |
| Architecture &amp; Training |  |  |
| Base Architecture | LSTM | MLP |
| Hidden Units | {32, 64} |  |
| Dropout Rate | {0.1, 0.2} |  |
| Optimizer | Adam |  |
| Learning Rate | $\{ 1 \times 1 0 ^ { - 4 } , 5 \times 1 0 ^ { - 4 } \}$ |  |
| Lookback Horizon (H) | {10, 30} | 24 |
| Batch Size | 64 | 128 |
| Training Epochs | 50 | 100 |
| Projection Layer Hyperparameters |  |  |
| Softmax Temperature (τ) | {0.1, 0.5, 1.0, 2.0} |  |
| Soft-radial λ | {0.5, 1.0, 2.0, 5.0, 10.0} |  |
| Soft-radial ε | 0.05 |  |
| Soft-radial r(·) | {Rational, Exponential, Hyperbolic } |  |
| HardNet LS-correction iterations |  |  |
| DC3 Steps |  | {1, 3, 5} |
| DC3 Learning Rate |  | {1, 3, 5} |
|  |  | {10−2, 10−1} |
| DC3 Momentum | {0.5, 0.9} |  |

**Results analysis.** Table 4 shows that moving the constrained optimizer toward the boundary does not degrade the radial methods: RAYEN and SRP remain stable across all margins and achieve lower relative gaps than the projection and repair baselines. Table 5 isolates a different effect. When the radial anchor is moved closer to the boundary, we observe a mild degradation, consistent with poorer conditioning of the ray-boundary map for low-slack anchors.

## C.5 Extended Analysis: Portfolio Optimization

## C.5.1 Discussion: Deep Portfolio Optimization vs. Classical Approaches

The formulation presented in Section 5.2 represents a deep portfolio optimization problem [38], which fundamentally differs from the classical mean-variance optimization framework [39].

**Predict-then-optimize vs. end-to-end learning.** Classical mean-variance optimization typically operates in a “predict-then-optimize” framework: one first estimates the expected return vector $\mu \in \mathbb { R } ^ { \tilde { N } }$ and the covariance matrix $\tilde { \Sigma } \in \mathbb { S } _ { + } ^ { N }$ , and then solves a quadratic program to maximize $w ^ { \top } \mu   -   \dot { \zeta } w ^ { \top } \Sigma w$ This two-step process suffers from two major limitations. First, it separates the prediction error from the optimization cost; a small error in estimating Σ can lead to drastically suboptimal portfolios (a phenomenon formally known as the “error maximization” property of Markowitz [40]). Second, while standard sample estimators neglect temporal dependencies (implicitly assuming i.i.d. returns), more advanced dynamic estimators $( e . g .$ , generalized autoregressive conditional heteroskedasticity (GARCH) model) often impose rigid parametric structures that fail to capture the complex, non-linear interactions between assets that recurrent neural network architectures in the form of $g _ { \theta }$ are designed to exploit.

**Parameter sensitivity and convexity.** A significant hurdle in classical frameworks is the sensitivity to the risk-aversion parameter $\zeta ,$ which requires frequent recalibration. Our formulation bypasses this by directly maximizing the Sharpe ratio—a scale-invariant metric that eliminates the need for a subjective risk-return trade-off coefficient. While the static Sharpe ratio maximization is a quasiconcave problem that can be reformulated as a Second-Order Cone Program (SOCP) for global convergence, parameterizing the weights via a neural network $g _ { \theta }$ introduces non-convexity. We accept this trade-off to leverage the representational power of deep learning; the model can ingest complex state histories to generate non-linear weight mappings, far surpassing the constraints of the linear-quadratic assumptions in traditional finance.

**Transaction cost as temporal regularization.** Finally, we address the cost of trading. Classical frameworks often use static $L _ { 2 }$ regularization to prevent overfitting or $L _ { 1 }$ regularization to enforce sparsity [41]. However, these spatial constraints fail to penalize policy volatility: a network can satisfy strict sparsity constraints while still oscillating wildly between assets over time.

To enforce temporal consistency, we explicitly model transaction costs via the term $\textstyle \frac { \gamma } { 2 } \| w _ { t } - w _ { t - 1 } ^ { + } \| _ { 1 }$ Unlike static penalties, this targets the velocity of the portfolio turnover. Crucially, costs are computed relative to the drifted portfolio $w _ { t - 1 } ^ { + } ,$ ensuring that passive price movements do not incur penalties. Let $w _ { t - 1 }$ be the weights at $t - 1$ . Over the interval $( t - 1 , t ]$ , simple asset returns y<sub>t</sub> cause these weights to evolve naturally into the drifted weights $w _ { t - 1 } ^ { + } = ( \operatorname { d i a g } ( \mathtt { 1 } + y _ { t } ) \thinspace w _ { t - 1 } ) / ( ( \mathtt { 1 } + y _ { t } ) ^ { \top } w _ { t - 1 } )$ The numerator captures asset-specific growth, while the denominator renormalizes the sum.

Remark C.1 (Cost normalization). The factor $1 / 2$ normalizes the $L _ { 1 }$ distance to represent one-way turnover (the fraction of portfolio value actively replaced). Thus, γ represents the effective cost per unit of turnover.

This formulation has a profound effect on the learning dynamics. By including this cost directly in the objective, the gradient signal penalizes high-frequency control noise. The policy learns a valid economic trade-off: it naturally creates a hysteresis effect, where the portfolio weights exhibit inertia against small market fluctuations. This recovers the classical no-trade zone behavior predicted by Davis and Norman [42]: rebalancing is only performed if the expected Sharpe ratio gain strictly outweighs the explicit cost of the action.

## C.5.2 Descriptive Statistics

In Table 9, we provide descriptive statistics for the asset universes included in our analysis. We evaluate performance across three distinct portfolios, each representing a different difficulty level and correlation structure:

• Global: The Global portfolio consists of 11 highly liquid exchange-traded products that provide broad exposure to global equities, fixed income, commodities, and real estate. It represents a macro-allocation problem characterized by lower average cross-asset correlation.

• Sectors: The Sectors dataset comprises the 11 primary Global Industry Classification Standard (GICS) sectors. It serves as a standard industry benchmark with high inter-asset correlation, effectively representing the broader US equity market.

• Liquid: The Liquid collection contains a selection of 50 high-volume individual stocks. This universe captures the higher volatility and idiosyncratic risk associated with individual stock picking.

Returns are derived from Yahoo Finance adjusted closing prices to account for corporate actions, such as splits and dividends, and are partitioned chronologically to strictly prevent look-ahead bias. The training set spans from 2010/01/01 to 2018/12/31, covering the post-financial-crisis recovery.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>5</sup>We note that survivorship bias is not compensated for within our analysis, and assets with missing data are omitted from the study.</span></small>

The validation set, used for hyperparameter tuning, covers 2019/01/01 to 2020/12/31. The test set extends from 2021/01/01 to 2025/12/31.

Table 9 reports the annualized mean and median returns alongside annualized volatility. To fully characterize the risk profile and market dynamics, we also include the Maximum Drawdown (Max DD), the average pairwise correlation between assets (ϱ¯), the lag-1 autocorrelation (AC(1)), and the Kolmogorov-Smirnov $p -$ value (p<sub>KS</sub>). As shown in the table, the test period exhibits significantly higher volatility and maximum drawdown compared to the training period, reflecting more turbulent market conditions. This distribution shift is quantified by $p _ { \mathrm { K S } } ;$ for the Global, Liquid, and Sectors universes, $p _ { \mathrm { K S } }   <   0 . 0 5$ in the test set, rejecting the null hypothesis that the test data follows the training distribution. This confirms that our evaluation effectively tests the model’s generalization to out-of-distribution market regimes.

Table 9: Summary statistics. Returns, Volatility, and Drawdown are in percentages. ϱ¯ is average correlation. p<sub>KS</sub> tests for regime shift.

| Universe | Split | µ(%) | Median (%) | σ (%) | MaxDD (%) | ϱ¯ | AC(1) | p<sub>KS</sub> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Global Global Global | Train Val Test | 7.307.469.30 | 11.8414.2213.60 | 17.4715.6822.34 | ---112938...384776 | 0.350.320.46 | ---000...000324705 | 0.6070.011 |
| Liquid Liquid Liquid | Train Val Test | 19.1219.7116.95 | 14.7230.7616.93 | 24.9825.4031.44 | ---113680...115116 | 0.380.390.40 | ---000...000228198 | 0.3190.019 |
| Sectors Sectors Sectors | Train Val Test | 13.469.7513.99 | 20.1726.7222.01 | 17.0517.1524.57 | ---131868...694117 | 0.700.580.65 | ---000...010300773 | 0.8260.007 |

## C.5.3 Implementation Details

In the portfolio optimization setting, we augment raw asset returns with rolling volatility and rolling correlation to a cross-sectional market proxy (defined as the mean return across the asset universe). These features are computed over the lookback horizon H and normalized using training-set statistics to prevent look-ahead bias. We acknowledge that achieving state-of-the-art financial performance typically requires a broader set of predictive signals (alphas). However, our primary objective is to evaluate the stability of the learning process under the high noise-to-signal ratio characteristic of financial time series, rather than to maximize the Sharpe ratio through signal engineering.

**Anchor selection.** For portfolio constraints on the standard simplex, we use the barycenter $u _ { 0 } =$ $\mathbf { 1 } / N$ . For capped-simplex constraints with cap vector c, we use

$$
( u _ { 0 } ) _ { i } = \frac { c _ { i } } { \sum _ { j } c _ { j } } \quad \forall i .
$$

Provided that the capped simplex has nonempty relative interior, this point lies in the relative interior of the feasible set. The construction is deterministic, depends only on the constraint set, and reduces to the barycenter whenever the cap vector is constant.

**Smooth transaction-cost approximation.** As discussed in Sec. 5.2, the $L _ { 1 }$ transaction-cost term in (3) is non-differentiable at zero, which can make gradient-based optimization less stable. We therefore replace the exact $L _ { 1 }$ norm with a smooth Charbonnier/Pseudo-Huber approximation,

$$
L _ { \delta } ( w _ { t } , w _ { t - 1 } ^ { + } ) = \sum _ { i = 1 } ^ { N } \left( \sqrt { \delta ^ { 2 } + ( w _ { i , t } - w _ { i , t - 1 } ^ { + } ) ^ { 2 } } - \delta \right) ,\tag{16}
$$

where $\delta   >   0$ controls the smoothness of the approximation. $\mathrm { A s } ~ \delta \rightarrow 0$ , this penalty converges pointwise to $\lVert w _ { t }   -   w _ { t - 1 } ^ { + } \rVert _ { 1 }$ , thereby preserving the intended transaction-cost structure while providing stable gradients during training.

## C.5.4 Additional Empirical Results

In Section 5, we presented results for the Sharpe ratio maximization formulation defined in (3). Table 11 reports LSTM results across all three asset universes, while Table 12 reports the corresponding Transformer results. Consistent with our findings in Section 5, our soft-radial projection achieves strong financial performance across different datasets and network architectures. We further compare against GLinSAT [43] and T-SKM-Net [44] on the Global dataset in Table 10.

Table 10: Additional portfolio optimization results for GLinSAT and T-SKM-Net on the Global dataset using an LSTM policy, aggregated over five seeds $( \mathrm { m e a n } \pm \mathrm { s t d } )$ . Both methods enforce the capped-simplex constraints.

<table><tr><td>Universe</td><td>Set</td><td>Method</td><td>SR (Net)↑</td><td>Turnover↓</td><td>Training [s]↓</td><td>Inference [ms]↓</td></tr><tr><td rowspan="2">Global</td><td rowspan="2">C</td><td>GLinSAT</td><td>0.68 (0.03)</td><td>0.02 (0.01)</td><td>1815.99 (435.36)</td><td>361.51 (90.96)</td></tr><tr><td>T-SKM-Net</td><td>0.43 (0.08)</td><td>0.18 (0.01)</td><td>228.72 (0.73)</td><td>35.90 (1.25)</td></tr></table>

Table 11: Portfolio optimization results for the LSTM policy over five seeds (mean ± std). The Global results reproduce Table 1 for completeness.

<table><tr><td>Universe</td><td>Set</td><td>Method</td><td>SR (Net)↑</td><td>Turnover↓</td><td>Training [s]↓</td><td>Inference [ms]↓</td></tr><tr><td>Global</td><td>∆</td><td>Softmax</td><td>0.65 (0.09)</td><td>0.11 (0.02)</td><td>11.16 (0.19)</td><td>0.34 (0.08)</td></tr><tr><td rowspan="5">Global</td><td rowspan="5">C</td><td>O-Proj</td><td>0.44 (0.13)</td><td>0.16 (0.02)</td><td>46.29 (0.97)</td><td>5.81 (0.19)</td></tr><tr><td>DC3</td><td>(0.18) 0.25</td><td>(0.01) 0.23</td><td>(0.41) 23.52</td><td>8.44 (0.36)</td></tr><tr><td>HardNet</td><td>(0.21) 0.46</td><td>0.16 (0.04)</td><td>17.27 (0.92)</td><td>6.87 (0.10)</td></tr><tr><td>RAYEN</td><td>0.60 (0.06)</td><td>(0.01) 0.11</td><td>14.09 (0.25)</td><td>0.68 (0.01)</td></tr><tr><td>SRP</td><td>0.70 (0.06)</td><td>0.04 (0.02)</td><td>14.73 (0.14)</td><td>0.76 (0.01)</td></tr><tr><td>Liquid</td><td>∆</td><td>Softmax</td><td>0.70 (0.13)</td><td>0.14 (0.02)</td><td>10.94 (0.22)</td><td>0.33 (0.07)</td></tr><tr><td rowspan="5">Liquid</td><td rowspan="5">C</td><td>O-Proj</td><td>0.64 (0.07)</td><td>0.22 (0.01)</td><td>56.01 (1.18)</td><td>6.61 (1.17)</td></tr><tr><td>DC3</td><td>0.59 (0.07)</td><td>0.23 (0.01)</td><td>27.84 (0.14)</td><td>(0.82) 6.62</td></tr><tr><td>HardNet</td><td>(0.10) 0.59</td><td>(0.00) 0.20</td><td>29.49 (0.35)</td><td>7.52 (1.18)</td></tr><tr><td>RAYEN</td><td>(0.05) 0.85</td><td>(0.00) 0.12</td><td>14.97 (1.50)</td><td>0.71 (0.10)</td></tr><tr><td>SRP</td><td>0.87 (0.05)</td><td>0.08 (0.01)</td><td>14.56 (0.28)</td><td>0.75 (0.10)</td></tr><tr><td>Sectors</td><td>∆</td><td>Softmax</td><td>0.70 (0.12)</td><td>0.12 (0.04)</td><td>11.60 (0.30)</td><td>0.33 (0.07)</td></tr><tr><td rowspan="5">Sectors</td><td rowspan="5">C</td><td>O-Proj</td><td>0.82 2 (0.01)</td><td>0.01 (0.00)</td><td>51.53 (1.34)</td><td>6.11 (0.87)</td></tr><tr><td>DC3</td><td>0.81 (0.02)</td><td>0.01 (0.00)</td><td>28.71 (0.73)</td><td>6.92 (1.13)</td></tr><tr><td>HardNet</td><td>0.82 (0.01)</td><td>0.01 (0.00)</td><td>26.44 (0.39)</td><td>6.13 (0.69)</td></tr><tr><td>RAYEN</td><td>(0.01) 0.82</td><td>0.01 (0.00)</td><td>14.31 (0.43)</td><td>(0.04) 0.66</td></tr><tr><td>SRP</td><td>(0.00) 0.83</td><td>0.00 (0.00)</td><td>14.21 (0.18)</td><td>0.74 (0.15)</td></tr></table>

## C.6 Extended Analysis: Ride-Sharing Dispatch

Our taxi dataset is derived from the publicly available records of the NYC Taxi and Limousine Commission (TLC) for the period of January to June 2024. To ensure a robust evaluation of temporal generalization, the data is split chronologically into 70% training, 15% validation, and 15% testing sets. To capture the multi-scale periodicity of urban mobility, we represent temporal states using cyclical sine-cosine encodings for both daily and weekly cycles. Unlike categorical indicators that create artificial boundaries at midnight, this continuous representation allows the policy network g<sub>θ</sub> to learn smooth, time-dependent transition boundaries. This enables the model to proactively align fleet distribution with anticipated demand peaks, maximizing the global served rate within the constraints of the time-varying supply $S _ { t }$

**Anchor selection.** For the normalized taxi capped simplex $\{ u \geq 0 : \mathbb { 1 } ^ { \top } u = 1 , \; u _ { i } \leq \kappa \; \forall i \}$ , the reported settings use N = 150 zones and satisfy $N \kappa > 1$ . Hence the barycenter $\bar { u } _ { 0 } = \mathbb { 1 } / N$ is strictly feasible. The anchor in allocation coordinates is $u _ { 0 , t } = S _ { t } \bar { u } _ { 0 }$

In Section 5 (Table 2), we presented results for an MLP model subject to the scaled capped simplex with $\kappa = 0 . 1$ . Here, we introduce a more challenging experimental setting with $\kappa = 0 . 0 2$ . This tighter constraint creates a significantly more difficult allocation problem, requiring the distribution of the fleet across all N = 150 zones with strictly limited per-zone capacity. For completeness, we also provide results for projection onto the standard simplex. While this baseline serves as a reference point consistent with Table 2, we observe a clear deterioration in performance among the constrained models under this stricter regime, characterized by a lower volume of served customers $( c f .$ Table 13). Consistent with the $\kappa = 0 . 1$ regime, soft-radial projection, RAYEN, DC3, and HardNet all achieve the best observed served rate (0.69), while orthogonal projection attains a lower served rate. These results extend the favorable performance of soft-radial projection to more restrictive capacity constraints.

Table 12: Portfolio optimization results for the Transformer policy over five seeds (mean ± std).

<table><tr><td>Universe</td><td>Set</td><td>Method</td><td>SR (Net)↑</td><td>Turnover↓</td><td>Training [s]↓</td><td>Inference [ms]↓</td></tr><tr><td>Global</td><td>∆</td><td>Softmax</td><td>0.32 (0.18)</td><td>0.21 (0.09)</td><td>16.20 (0.10)</td><td>0.73 (0.14)</td></tr><tr><td rowspan="5">Global</td><td rowspan="5">C</td><td>O-Proj</td><td>0.51 (0.20)</td><td>0.10 (0.07)</td><td>51.52 (1.35)</td><td>(0.52) 6.08</td></tr><tr><td>DC3</td><td>0.52 (0.10)</td><td>0.17 (0.04)</td><td>40.54 (0.40)</td><td>8.57 (0.52)</td></tr><tr><td>HardNet</td><td>(0.07) 0.48</td><td>0.04 (0.07)</td><td>34.63 (1.24)</td><td>7.25 (0.91)</td></tr><tr><td>RAYEN</td><td>(0.11) 0.46</td><td>(0.02) 0.10</td><td>18.34 (0.40)</td><td>1.07 (0.01)</td></tr><tr><td>SRP</td><td>0.56 (0.09)</td><td>0.15 (0.07)</td><td>18.99 (0.44)</td><td>1.09 (0.03)</td></tr><tr><td>Liquid</td><td>∆</td><td>Softmax</td><td>–0.03 (0.25)</td><td>0.41 (0.14)</td><td>17.24 (0.21)</td><td>0.73 (0.04)</td></tr><tr><td rowspan="5">Liquid</td><td rowspan="5"></td><td>O-Proj</td><td>0.68 (0.14)</td><td>0.11 (0.03)</td><td>56.76 (0.48)</td><td>6.72 (0.97)</td></tr><tr><td>DC3</td><td>0.64 (0.15)</td><td>(0.05) 0.16</td><td>34.17 (1.32)</td><td>7.55 (1.04)</td></tr><tr><td>HardNet</td><td>0.73 (0.18)</td><td>(0.03) 0.06</td><td>35.49 (0.51)</td><td>7.55 (1.21)</td></tr><tr><td>RAYEN</td><td>(0.07) 0.79</td><td>(0.03) 0.10</td><td>20.92 (0.51)</td><td>(0.08) 1.11</td></tr><tr><td>SRP</td><td>0.80 (0.05)</td><td>0.10 (0.02)</td><td>20.18 (0.21)</td><td>1.14 (0.12)</td></tr><tr><td>Sectors</td><td>∆</td><td>Softmax</td><td>0.67 (0.15)</td><td>0.01 (0.01)</td><td>17.86 (0.54)</td><td>0.80 (0.15)</td></tr><tr><td rowspan="5">Sectors</td><td rowspan="5">C</td><td>O-Proj</td><td>0.80 (0.02)</td><td>(0.01) 0.01</td><td>57.20 (1.03)</td><td>6.60 (1.01)</td></tr><tr><td>DC3</td><td>0.80 (0.01)</td><td>0.01 (0.00)</td><td>46.94 (0.85)</td><td>(1.30) 9.83</td></tr><tr><td>HardNet</td><td>0.82 (0.01)</td><td>(0.00) 0.01</td><td>35.21 (0.32)</td><td>7.95 (1.15)</td></tr><tr><td>RAYEN</td><td>(0.01) 0.80</td><td>(0.00) 0.01</td><td>21.11 (0.57)</td><td>(0.13) 1.12</td></tr><tr><td>SRP</td><td>(0.00) 0.83</td><td>0.00 (0.00)</td><td>21.05 (0.38)</td><td>(0.24) 1.35</td></tr></table>

Table 13: Ride-sharing dispatch results aggregated over five seeds (mean ± std).

<table><tr><td>Set</td><td>Method</td><td>Served Rate↑</td><td>Training [s]↓</td><td>Inference [ms]↓</td></tr><tr><td>∆</td><td>Softmax</td><td>0.84 (0.00)</td><td>13.05 (1.47)</td><td>0.36 (0.04)</td></tr><tr><td rowspan="5"> $\kappa = 0 . 0 2$ </td><td>O-Proj</td><td>0.64 (0.00)</td><td>74.92 (2.93)</td><td>9.65 (0.81)</td></tr><tr><td>DC3</td><td>0.69 (0.00)</td><td>42.49 (1.35)</td><td>12.53 (1.55)</td></tr><tr><td>HardNet</td><td>0.69 (0.00)</td><td>42.65 (0.55)</td><td>10.81 (1.24)</td></tr><tr><td>RAYEN</td><td>(0.00) 0.69</td><td>16.33 (0.60)</td><td>0.85 (0.06)</td></tr><tr><td>SRP</td><td>(0.00) 0.69</td><td>15.24 (0.37)</td><td>0.92 (0.09)</td></tr></table>

## C.7 Network-Constrained Quadratic Programs

To evaluate the layer’s capacity to handle structured polyhedral sets, we benchmark on two networkconstrained operational tasks: Min-Cost Flow and DC Optimal Power Flow (DC-OPF). Unlike standard simplex projections, feasibility in these domains enforces strict physical conservation laws and asset capacities, yielding complex intersections of affine equalities and inequalities.

Both tasks are formulated as amortized convex quadratic programs. A neural policy observes a temporal window of dynamic cost features and predicts a candidate control vector in reduced coordinates, which the constraint layer subsequently projects into the feasible polytope. This setup strictly isolates the layer’s ability to preserve informative gradients across active constraint boundaries while benchmarking the resulting optimality gap, strict feasibility, and forward-pass latency.

## C.7.1 Min-Cost Flow

The min-cost flow benchmark represents a capacitated allocation problem on a directed graph $\mathcal { G } = ( \mathcal { V } , \mathcal { E } )$ . The decision variable is the vector of edge flows $x \in \mathbb { R } ^ { m }$ , where $m = | \mathcal { E } |$ . Feasibility requires flow conservation at every node: apart from prescribed sources and sinks, the policy cannot create or destroy mass. It must also respect lower and upper capacity bounds on every edge. Across samples, the graph, supplies, demands, and capacities remain fixed, while the quadratic and linear edge costs vary.

For each sample $t ,$ we consider the convex quadratic min-cost flow problem

$$
\begin{aligned} { \operatorname* { m i n } _ { x \in \mathbb { R } ^ { m } } \quad } & { { } \frac { 1 } { 2 } x ^ { \top } Q _ { t } x + c _ { t } ^ { \top } x } \\ { \operatorname { s . t . } \quad } & { { } \sum _ { e \in \delta ^ { + } ( i ) } x _ { e } - \sum _ { e \in \delta ^ { - } ( i ) } x _ { e } = b _ { i } , \quad \forall i \in \mathcal { V } , } \\ { } & { { } \underline { { x } } _ { e } \leq x _ { e } \leq \overline { { x } } _ { e } , \quad \forall e \in \mathcal { E } . } \\ \end{aligned}\tag{17}
$$

Here, $\delta ^ { + } ( i )$ and $\delta ^ { - } ( i )$ denote the sets of outgoing and incoming edges at node i. The vector $b \in \mathbb { R } ^ { | \mathcal { V } | }$ represents node supplies and demands and satisfies $\mathbf { 1 } ^ { \top } b = 0$ . The bounds $\underline { { x } } , \overline { { x } } \in \mathbb { R } ^ { m }$ represent edge capacities. These conditions strictly define the feasible set C.

**Sample-dependent objective generation.** Let $q ^ { ( 0 ) } , c ^ { ( 0 ) } \in \mathbb { R } ^ { m }$ denote base edge costs with $q _ { e } ^ { ( 0 ) } > 0$ To avoid trivial, unstructured instances, we generate a temporally correlated cost sequence using an autoregressive process defined by a global latent factor $g _ { t } = \rho g _ { t - 1 } + \sigma _ { g } \varepsilon _ { t }$ and edge-specific factors $h _ { t , e } = \rho h _ { t - 1 , e } + \sigma _ { h } \eta _ { t , e } \: { \operatorname { f o r } } \: e \in \mathcal { E }$ , where $\varepsilon _ { t }$ and $\eta _ { t , e }$ are drawn from standard normal distributions. Here, $\rho \in [ 0 , 1 )$ controls temporal persistence, while $\sigma _ { g }$ and $\sigma _ { h }$ set the volatility of the global and component-specific shocks. The sample-dependent cost coefficients are generated via multiplicative log-normal perturbations, $q _ { t , e } = q _ { e } ^ { ( 0 ) } \exp ( g _ { t }   +   h _ { t , e } )$ and $c _ { t , e } = c _ { e } ^ { ( 0 ) } \exp ( g _ { t }   +   h _ { t , e } )$ , with the quadratic term set as $Q _ { t } = \mathrm { d i a g } ( q _ { t } )$ . This dynamic construction prevents the network from memorizing a static optimal solution, formulating the task as a true amortized prediction problem.

**Observed features and prediction task.** Because costs span multiple orders of magnitude and the min-cost flow construction uses positive edge costs, the policy network observes log-transformed quadratic and linear cost coefficients. Given a small numerical stability constant $\epsilon > 0 ,$ , we define the stacked feature vector $\phi _ { t } = \left( \log ( q _ { t } + \epsilon \mathbb { 1 } ) , \log ( c _ { t } + \epsilon \mathbb { 1 } ) \right) \in \mathbb { R } ^ { 2 m }$ . A neural network maps a lookback window of these features to a candidate flow in reduced coordinates, which the projection layer subsequently maps into ${ \mathcal { C } } .$

Table 14: Min-cost-flow results on synthetic transport graphs with $| \mathcal { V } | \in \{ 8 , 1 2 \}$ nodes, aggregated over five seeds (mean ± std).

| \|V\| | Method | Rel. gap↓ | Training [s]↓ | Inference [ms]↓ |
| --- | --- | --- | --- | --- |
| 8 | O-Proj | 0.10(0.03) | 789.49(44.37) | 456.27(125.75) |
| 8 | RAYEN | 1.51(0.09) | 1.72(0.13) | 1.09(0.14) |
| 8 | SRP | 1.52(0.11) | 1.52(0.28) | 0.96(0.19) |
| 12 | O-Proj | 0.06(0.04) | 1354.76(65.17) | 695.99(171.10) |
| 12 | RAYEN | 1.11(0.09) | 1.85(0.09) | 1.08(0.14) |
| 12 | SRP | 1.08(0.09) | 2.03(0.14) | 1.09(0.12) |

## C.7.2 DC Optimal Power Flow

The DC-OPF benchmark evaluates amortized dispatch using the linearized DC power-flow approximation on standard PGLib test cases [45]. The decision variable $x \in \mathbb { R } ^ { n }$ represents the vector of generator outputs. A feasible dispatch must exactly match total demand, respect generation operating ranges, and maintain induced line flows below their thermal limits. These residuals have direct operational meaning: mismatches violate power balance, while line-limit violations correspond to overloaded transmission lines.

**Fixed-demand variant.** The first variant keeps the PGLib network, base load vector, and all operational limits fixed across samples. The quadratic and linear generation-cost coefficients vary over time (using the same autoregressive construction as in min-cost flow, with scenario-specific parameter values). For each sample t, we solve

$$
\begin{aligned} { \operatorname* { m i n } _ { x \in \mathbb { R } ^ { n } } \quad } & { { } \frac { 1 } { 2 } x ^ { \top } Q _ { t } x + c _ { t } ^ { \top } x } \\ { \operatorname { s . t . } \quad } & { { } \mathbf { 1 } ^ { \top } x = D , } \\ { } & { { } \underline { { x } } \leq x \leq \overline { { x } } , } \\ { } & { { } - \overline { { f } } \leq F ( C x - d ) \leq \overline { { f } } . } \\ \end{aligned}\tag{18}
$$

Here, $D \in \mathbb { R }$ denotes total demand, $C \in \mathbb { R } ^ { b \times n }$ maps generation to nodal injections, $d \in \mathbb { R } ^ { b }$ is the demand vector, $F \in \mathbb { R } ^ { \ell \times b }$ maps nodal injections to line flows, and $\overline { { f } } \in \mathbb { R } ^ { \ell }$ represents line capacities.

Table 15: DC-OPF results aggregated over five seeds (mean ± std).

| Scenario | Method | Rel. gap↓ | Training [s]↓ | Inference [ms]↓ |
| --- | --- | --- | --- | --- |
| 14 Bus | O-Proj | 0.00(0.00) | 12.88(1.80) | 13.60(3.40) |
| 14 Bus | RAYEN | 0.00(0.00) | 4.62(0.84) | 3.19(1.45) |
| 14 Bus | SRP | 0.00(0.00) | 4.90(0.96) | 3.07(1.29) |
| 118 Bus | O-Proj | 0.01(0.00) | 7473.10(106.65) | 2821.26(64.62) |
| 118 Bus | RAYEN | 0.03(0.00) | 1.94(0.08) | 0.68(0.06) |
| 118 Bus | SRP | 0.03(0.00) | 3.67(1.18) | 0.85(0.09) |

**Dynamic-demand variant.** To test stability under a dynamic feasible polytope, we allow the total load level to vary over time. The base demand vector is scaled as $d _ { t } = s _ { t } d ,$ where the load scale $s _ { t }$ follows a clipped log-autoregressive process log $s _ { t } = \rho$ log $s _ { t - 1 } + \sigma \xi _ { t }$ , bounded within the interval [s, s¯]. Here, $\rho$ controls persistence in aggregate demand and $\sigma$ controls the magnitude of load fluctuations. If an extreme sampled scale does not admit a strict interior point, we linearly revert it toward the nominal scale $s = 1$ until strict feasibility is recovered. Consequently, the feasible set $\mathcal { C } _ { t }$ becomes sample-dependent in both the power-balance and line-flow constraints.

The policy observes log-transformed quadratic costs and signed-log-transformed linear costs, augmented with log $s _ { t }$ in the dynamic-demand setting. We compute a strictly feasible particular point $x _ { p } ( s _ { t } )$ to parameterize the equality set as $x = x _ { p } ( s _ { t } ) + B \xi$ , where the columns of $\left[ B \in \mathbb { R } ^ { n \times { \bar { ( } } n - 1 ) } \right.$ form a basis for the null space of the power-balance row $\mathbb { 1 } ^ { \top }$ and $\xi \in \mathbb { R } ^ { n - 1 }$ denotes reduced coordinates. For radial methods, this point also serves as the ray anchor; for projection and repair methods, it serves only as the affine offset. To avoid solving an anchor problem at every training step, these strict particular points are precomputed over a uniform grid (4 points) of load scales and linearly interpolated during training.

Table 16 reports the dynamic-demand IEEE 14 Bus case for RAYEN and SRP using a 4-point anchor grid. We omit orthogonal projection in this dynamic variant because each changing feasible polytope would require solving a separate projection problem at inference time, making the comparison dominated by solver overhead rather than by the geometry of the learned feasibility layer. Both methods remain feasible across the test set and achieve comparable objective gaps, while retaining substantially lower latency than the orthogonal-projection baseline in the fixed-demand setting.

Table 16: Dynamic-demand DC-OPF results aggregated over five seeds (mean ± std).

| Scenario | Method | Rel. gap↓ | Training [s]↓ | Inference [ms]↓ | Feas. Rate | Anchor Precompute [ms]↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 14 Bus | RAYEN | 0.01 (0.00) | 2.50 (1.78) | 1.88 (1.61) | 1.00 (0.00) | 5.79 (0.51) |
| 14 Bus | SRP | 0.00 (0.00) | 3.38 (2.63) | 2.48 (1.80) | 1.00 (0.00) | 7.87 (4.84) |

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: See Section 1.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: See Section 6.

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

Justification: Please refer to Sections 2–4, as well as the Appendix B.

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

Justification: See Details in Section 5 and Appendix C.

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

## Answer: [Yes]

Justification: The source code is accessible at [https://anonymous.4open.science/r/soft-radial-projection-e2e-neurips/.](https://anonymous.4open.science/r/soft-radial-projection-e2e-neurips/)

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

Justification: Refer to Section 5 and Appendix C.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: See Section 5 and Appendix C.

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

Justification: See Section 5 and Appendix C.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: Our work conforms in every respect with the NeurIPS Code of Ethics.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [N/A]

Justification: The work addresses the fundamental problem of modeling optimization problems subject to constraints.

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

Justification: Our paper does not pose a risk of misuse.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: The data and frameworks used in this paper are cited; see Section 5 and Appendix C.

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

Justification: We provide an anonymized repository containing the code used to validate our results.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The research does not involve research with human subjects.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The research does not involve research with human subjects.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: The methods of this research do not involve LLMs.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.