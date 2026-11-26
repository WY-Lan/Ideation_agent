# Causal Discovery over Clusters of Variables with Latent Confounding

**Tara V Anand** Department of Biomedical Informatics Columbia University tara.v.anand@columbia.edu

**Adèle H Ribeiro** Institute of Medical Informatics University of Münster adele.ribeiro@uni-muenster.de

**Jin Tian** Mohamed bin Zayed University of Artificial Intelligence jin.tian@mbzuai.ac.ae

**George Hripcsak** Department of Biomedical Informatics Columbia University gh13@cumc.columbia.edu

**Elias Bareinboim** Causal Artificial Intelligence Laboratory Columbia University eb@cs.columbia.edu

## Abstract

Causal discovery is the task of leveraging observational data to uncover causal relationships between variables. Recent work has extended these methods to operate over clusters of variables to improve scalability in high-dimensions and enable reasoning over higher-level entities. These approaches have been limited by strong assumptions including causal sufficiency. In this work, we introduce an approach for causal discovery over clusters in non-Markovian systems. First, we extend theory of graphical models in a knowledge-based context, to motivate introduction of a novel graphical equivalence class that can accommodate unobserved confounding. Then, we present a sound algorithm for causal discovery of learnable relationships between clusters of variables.

## 1 Introduction

Causal discovery is the task of using observational data to learn about causal relationships between variables [11, 18]. In causal inference, assumptions about the data-generating process are commonly represented with a causal diagram, a type of acyclic directed mixed graph (ADMG) [12, 16, 4, 13]. Because multiple causal diagrams can encode the same conditional independences, causal discovery aims to uncover a graphical Markov equivalence class of possible models, which encodes the constraints found in the data. Constraint-based methods assume faithfulness, that the observed independences reflect the true graphical structure of the model. Some algorithms, like PC [18, 7], also assume causal sufficiency, that there is no unobserved confounding in the system. When latent confounding may be present, alternative approaches are needed such as FCI [17, 23] where the associated Markov equivalence class is called a partial ancestral graph (PAG).

Existing causal discovery algorithms face scalability limitations and operate over individual variables, which may not correspond to domain-relevant entities, for example, pixels versus objects in an image. Therefore, causal discovery over clusters of variables is of interest, not only to learn relationships over semantically meaningful entities, but also as a strategy to reduce effective dimensionality.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

![](images/page_1_image_0.jpg)

(a) G<sub>1</sub>

![](images/page_1_image_2.jpg)

(b) G<sub>C1</sub>

![](images/page_1_image_4.jpg)

(c) $\mathcal { P } _ { G _ { 1 } }$

![](images/page_1_image_6.jpg)

(d) G<sub>2</sub>

![](images/page_1_image_8.jpg)

(e) G<sub>C2</sub>

![](images/page_1_image_10.jpg)

(f) $\mathcal { P } _ { \mathbf { C } _ { 2 } }$

Figure 1: (a): an ADMG with indicated clusters. (b): a C-DAG of which $G _ { 1 }$ is in the class. (c): an attempted graphical equivalence class for (b). (d): an ADMG with marked clusterings. (e):the C-DAG corresponding to (d). (f): an attempted representation over clusters where arrowheads are used to indicate independence information; the differing roles of Z in the triplets X, Z, W and Y, Z, W make such a representation impossible.

Prior work introduced cluster directed acyclic graphs (C-DAGs) to represent knowledge-based relationships between user-defined clusters [1], and αC-DAGs add independence arcs to explicitly denote conditional independences and inform discovery under causal sufficiency by the algorithm CLOC [2]. Other related work focuses on leveraging clusters as intermediates for variable-level causal discovery, or on other strong assumptions of structure internal to and between clusters (e.g. all variables in adjacent clusters are connected by the same edge types) [19, 10, 5, 6, 22, 8, 3, 15, 9, 21, 20]. While αC-DAGs and CLOC [2] address causal discovery over clusters, reliance on Markovian assumptions limits feasibility in real-world settings and the representation and algorithm break down in the presence of latent confounding. This paper generalizes those contributions to the non-Markovian case by introducing new graphical semantics, new graphical equivalence classes and a corresponding discovery algorithm.

We illustrate the need for a novel causal discovery algorithm over clusters in non-Markovian settings through observing the result from naively applying FCI and CLOC over clusters with latent confounding. Consider the C-DAG $G _ { \mathbf { C } _ { 1 } }$ in Figure 1, where X ⊥̸ Y and X ⊥̸ Y|W. $G _ { 1 }$ illustrates an ADMG with demarcated clusters that is in the class of $G _ { \mathbf { C _ { 1 } } } .   \dot { G _ { 1 } }$ encodes that X ⊥ Y, which is not perceptible in the $\mathrm{C} - \mathrm{DAG}, \mathcal{P}_{G_1}$ uses the notation of PAGs to represent the independence information encoded in $G _ { 1 }$ , however, this representation contradicts the true edge orientations and implied ancestrality. Specifically, W appears as a non-ancestor of X and Y, contradicting the true relationships of $G _ { 1 }$ where W is in fact an ancestor of both X and Y. Applying FCI with tests over the sets of variables in each cluster would result in $\mathcal { P } _ { G _ { 1 } }$ with the application of rule 0 (collider search). This example illustrates how FCI can incorrectly infer ancestrality when applied directly to clusters. If CLOC, the causal discovery algorithm for Markovian clusters, were to be applied in this case, the resulting graph would be similar, with arrowheads incorrectly oriented towards W (and tails at X and Y). Causal diagram 1d, associated C-DAG 1e and incomplete equivalence class 1f illustrate another example of unlearnable edges between clusters, discussed further in Appendix B.1. When the goal is to graphically represent an equivalence class over clusters, edge orientations fail to accurately encode both (in)dependence structure and ancestrality.

**Summary of Contributions.** We introduce a novel graphical equivalence class that captures both independence information and ancestrality for clusters of variables in the presence of latent confounding. We define requisite preliminary graphs, and propose a sound algorithm to learn this equivalence class from observational data. Specifically we contribute the following:

1. In section 2, we extend αC-DAGs for latent confounding (Definition 2.2), extend the d-separation criterion (Definition 2.3), and prove it is sound and complete (Theorem 2.4).

2. In section 3, we define cluster maximal ancestral graphs (αC-MAGs), which capture ancestral relationships among clusters while preserving independence information. We further define cluster-partial ancestral graphs (αC-PAGs) to represent a Markov equivalence class of αC-MAGs (Definition 3.11).

3. Finally, in section 4 we introduce a sound causal discovery algorithm over clusters, LC-CLOC, to learn an αC-PAG from data, evaluated with experiments in section 5.

## 1.1 Preliminaries

**Notation.** A single variable is denoted by a (non-boldface) uppercase letter X and its realized value by a small letter x. A boldfaced uppercase letter X denotes a set (or a cluster) of variables. We use kinship relations, defined via edges in the graph. We denote by $P a ( \mathbf { X } ) _ { G } , C h ( \mathbf { X } ) _ { G } , A n ( \mathbf { X } ) _ { G }$ , and $D e ( \mathbf { X } \bar { ) } _ { G }$ , the sets of parents, children, ancestors, and descendants in graph G, respectively. A triplet $\langle V _ { i } , \dot { V _ { k } } , V _ { j } \rangle$ is active if 1) $V _ { k }$ is a collider and $V _ { k }$ or any of its descendants are in Z or 2) $V _ { k }$ is a non-collider and is not in Z. A path $p$ is active given (or conditioned on) Z if every triplet on $p$ is active relative to Z. Otherwise, p is said to be inactive. Given a graph G, X and Y are d-separated by Z if every path between X and Y is inactive given Z. We denote this d-separation by $( \mathbf { X } \perp \mathbf { \bar { Y } } \mid \mathbf { Z } ) _ { G } ^ { \cdot }$

**Learned Equivalence Classes.** A partial ancestral graph (PAG) $\mathcal { P }$ can have edges of type $^ { \circ - \circ ,   \circ \longrightarrow }$ →, and ↔. Circle marks indicate orientations that vary across the equivalence class. Arrowhead or tail marks are common for all members of the class represented by the PAG. A consecutive triplet of vertices $\langle X , Z , Y \rangle$ is unshielded if X and Y are not adjacent. If X and Y are adjacent, the triplet is shielded. In a triplet $\langle X , Z , Y \rangle$ , Z is a definite collider if edges from X and Y are into it $( { \bar { X } } \ast \rightarrow Z \longleftrightarrow Y ) . ~ Z$ is a definite non-collider if at least one edge is out of it or both edges have circle marks at Z and the triplet is unshieleded. Otherwise, Z has a non-definite status.

α**C-DAG (Markov)** [2] Given a DAG G(V, E) and partition $\mathbf { C } = \{ \mathbf { C } _ { 1 } , \ldots , \mathbf { C } _ { n } \}$ of V, construct a graph $G _ { \mathbf { C } } ( \mathbf { C } , \mathbf { E } _ { \mathbf { C } } , \mathbf { \mathcal { A } } )$ over C as follows: An edge $\mathbf { C } _ { i } \rightarrow \mathbf { C } _ { j }$ is in $\mathbf { E } _ { \mathbf { C } } \mathrm { ~ i f ~ } \exists$ some $V _ { i } \in \mathbf { C } _ { i }$ and $V _ { j } \in \mathbf { C } _ { j }$ such that $V _ { i } \stackrel { \cdot } { \in } P a ( V _ { j } )$ in G; The set of independence arcs $\mathcal { A }$ is defined over all triplets $\langle \mathbf { \mathring { C } } _ { i } , \mathbf { C } _ { k } \mathbf { \mathring { } } , \mathbf { C } _ { j } \rangle$ , by Def. A.3. For each arc trajectory, separation marks are added according to Def. A.6. For each path, connection marks are added according to Def. A.7. If for all pairs of clusters $\mathbf { C } _ { i } , \mathbf { C } _ { j }$ where there exists an edge $\mathbf { C } _ { i } \rightarrow \mathbf { C } _ { j } ,$ there is no directed path from $\mathbf { C } _ { j }$ to $\mathbf { C } _ { i } ,$ then C is an admissible partition of V and $G _ { \mathbf { C } }$ is a cluster DAG with independence arcs, or an $\alpha C \text { - } D A G ,$ compatible with G. Def. A.8 details d-separation criteria over $\alpha  C-D \bar{ A }  Gs$ . More background in Appendix (A).

## 2 αC-DAGs: Generalized for Latent Confounding

αC-DAGs [2] use independence arcs, drawn per graphical triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ and separation/connection marks to explicitly represent independence relationships, while edges denote causal relationships (see Appendix A for details). In a Markov context, there are three independence arcs: marginally-connecting, conditionallyconnecting, and never-connecting. When latent confounding exists, the independence arcs/marks must be revised. In this section, we amend the graphical notation and extend reasoning tools for αC-DAGs with latent confounding as a prerequisite for defining the Markov equivalence class under latent confounding and motivating our causal discovery approach. Figure 2 illustrates the four independence arcs needed in a non-Markov context, formalized in Definition 2.1. The new always-connecting

![](images/page_2_image_5.jpg)

Figure 2: Independence arcs and associated marginal/conditional (in)dependences.

independence arc represents, for a triplet $\bar { \langle } \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ , when $\mathbf { X } \not \perp \mathbf { Y } ; \mathbf { X } \not \perp \mathbf { Y } | \mathbf { Z }$ . The asterisks denote that edges may have either arrowheads or tails.

**Definition 2.1** (Independence Arcs). Consider a graph $\mathbf { G } _ { C }$ over clusters $\mathbf { C } = \langle \mathbf { C } _ { 0 } , . . . , \mathbf { C } _ { n } \rangle$ . For any unshielded triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ (or manipulated unshielded triplet (Def. $A.2) \left\langle \mathbf{C}_{i}, \mathbf{C}_{k}, \mathbf{C}_{j} \right\rangle^{-\mathbf{C}_{i} \mathbf{C}_{j}}$ let S equal a (possibly empty) set of clusters $\mathbf { S }   \subset   ( \mathbf { C } \setminus \{ \mathbf { C } _ { i } , \mathbf { C } _ { j } \} )$ that is a minimal separating set, such that $\dot { \bf C } _ { i } \perp     \dot { \bf C } _ { j } | { \bf S } ,$ if such a set exists. For a triplet $\langle \mathbf { C } _ { i } , \mathbf { \widetilde { C } } _ { k } , \mathbf { C } _ { j } \rangle$ , the independence arc, $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } } \in \mathcal { A } _ { \mathsf { r } }$ that is drawn from some point on the edge between $\mathbf { C } _ { i }$ and $\mathbf { C } _ { k }$ to some point on the edge between $\mathbf { C } _ { j }$ and $\mathbf { C } _ { k } ,$ , can be determined in the following way:

1. marginally-connecting iff $\mathbf { C } _ { k } \in \mathbf { S } .$ . Consequently, $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } | \mathbf { S } \setminus \mathbf { C } _ { k }$ and $\mathbf { C } _ { i } \perp     \perp \mathbf { C } _ { j } | \mathbf { S } .$

2. conditionally-connecting $\mathit { i f f }   \mathbf { C } _ { k } \notin \mathbf { S }$ and $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } | \mathbf { S } \cup \mathbf { C } _ { k }$

3. never-connecting iff $\mathbf { ^ { \cdot } C } _ { k } \notin \mathbf { S }$ and $\mathbf { C } _ { i } \perp     \perp \mathbf { C } _ { j } | \mathbf { S } \cup \mathbf { C } _ { k }$

4. always-connecting iff no set $\mathbf { S }$ exists. Consequently, $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j }$ and $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } | \mathbf { C } _ { k }$

![](images/page_3_image_0.jpg)

(a) G<sub>1</sub>

![](images/page_3_image_2.jpg)

(b) $G _ { \mathbf { C } _ { 1 } }$

![](images/page_3_image_4.jpg)

(c) M<sub>C1</sub>

![](images/page_3_image_6.jpg)

(d) P<sub>C1</sub>

Figure 3: $G _ { 1 }$ is an ADMG, $G _ { \mathbf { C } _ { 1 } }$ its corresponding αC-DAG, $\mathcal { M } _ { \mathbf { C } _ { 1 } }$ the αC-MAG corresponding to $G _ { \mathbf { C } _ { 1 } }$ , and $\mathcal { P } _ { \mathbf { C } }$ the corresponding αC-PAG.

Shielded triplets are annotated according to the behavior of their respective manipulated triplets. For each triplet in a graph, exactly one criterion applies, so each triplet is annotated by a single independence arc.

As is in the Markov case, independence arcs alone do not fully represent all conditional (in)dependences. Separation marks and connection marks complete the representation, and are retained in the non-Markovian case. Connection marks apply unchanged, while separation marks require modification in the presence of latent confounding. For always-connecting arcs, three cases require separation marks: 1) only the marginal connection is disputed, 2) only the conditional connection is disputed, or 3) both connections are disputed. Case 1 is represented by a separation mark with an overlined subscript, $\mathcal { Q } _ { \overline { { \mathbf { X } } } }$ . Case 2 uses an underlined subscript $\mathcal { Q } \underline { { \mathbf { x } } }$ . Case 3 uses the standard notation, $\mathcal { D } \mathbf { x }$ . This albeit complex notation is introduced for completeness, since αC-DAGs prove useful in their own right. However, many tasks do not require this complete representation. The formal definition and a worked example are provided in Appendix B.2, Definition B.1 and Example 4, respectively.

With these revisions, we now provide a complete definition for non-Markov αC-DAGs.

**Definition 2.2** (αC-DAGs with Latent Confounding). Given an ADMG $G ( \mathbf { V } , \mathbf { E } )$ and a partition $\mathbf { C } = \{ \mathbf { C } _ { 1 } , \ldots , \mathbf { C } _ { k } \} \; { o f } \; \mathbf { V } ,$ construct a graph $G _ { \mathbf { C } } ( \mathbf { C } , \mathbf { \widetilde { E } _ { C } } , \mathbf { \mathcal { A } } )$ over C. The set of edges E<sub>C</sub> is defined as follows: An edge $\mathbf { C } _ { i }   \rightarrow   \mathbf { C } _ { j }$ is in $\mathbf { E _ { C } }$ if there exists some $V _ { i }   \in   \mathbf { C } _ { i }$ and $\bar { V _ { j } } \in   { \bf C } _ { j }$ such that $V _ { i } \in P a ( V _ { j } )$ in $G ;$ A dashed bidirected edge $\mathbf { C } _ { i } \longleftrightarrow \mathbf { C } _ { j }$ is in $\mathbf { E _ { C } }$ if there exists some $V _ { i } \in \mathbf { C } _ { i }$ and $V _ { j } \in \mathring { \mathbf { C } _ { j } }$ such that $V _ { i } \longleftarrow \dashrightarrow V _ { j }$ in G. The set of independence arcs A is defined over the set of triplets $\langle \mathbf { C } _ { i } , \mathbf { \tilde { C } } _ { k } , \mathbf { C } _ { j } \rangle$ , according to Definition 2.1. For each arc trajectory in $G _ { \mathbf { C } } ,$ separation marks are added according to Definition B.1. For each path in $G _ { \mathbf { C } } ,$ , connection marks are added according to Definition A.7. If for all pairs of clusters $\mathbf { C } _ { i } , \dot { \mathbf { C } } _ { j }$ where there exists an edge $\mathbf { C } _ { i } \rightarrow \mathbf { C } _ { j } ,$ there is no directed path $\mathbf { C } _ { j } \rightarrow . . . \rightarrow \mathbf { C } _ { i } ,$ then we say that C is an admissible partition of V. We then call $G _ { \mathbf { C } }$ a cluster-DAG with independence arcs, or an αC-DAG, compatible with G.

An admissible partition can be informed by background knowledge, such as temporal ordering or measurement stages, which may rule out directed cycles between clusters. However, arbitrary partitions of an acyclic variable-level graph need not be admissible.

The additional semantics for the non-Markov case also motivate a revised d-separation criterion, which we show is sound and complete in αC-DAGs with latent confounding.

**Definition 2.3** (d-separation over αC-DAGs with Latent Confounding.). A path p<sub>C</sub> in an α-C-DAG, $G _ { \mathbf { C } }$ , is said to be d-separated (or blocked) by a set of clusters $\mathbf { Z } \subset \mathbf { C } ^ { \vec { } }$ if and only if its corresponding arc trajectory a (Def. A.4) contains an independence arc $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ <sup>that</sup> is:

1. an always-connecting arc and (a) there exists a separation mark $\mathcal { D } \mathbf { c } _ { x }$ on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ where $\mathbf { C } _ { x }$ is on p<sub>C</sub>, (b) there exists a separation mark $\oslash _ { \mathbf { C } _ { \overline { { x } } } } { o n } \; \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ where $\mathbf { C } _ { x }$ is on p<sub>C</sub> and $\mathbf { C } _ { k } \notin \mathbf { Z } ,$ or (c) there exists a separation mark $\oslash _ { \mathbf { C } _ { \underline { { x } } } } { o n } \; \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ where $\mathbf { C } _ { x }$ is on $p _ { \mathbf { C } }$ and $\dot { \mathbf { C } _ { k } \in \mathbf { Z } } ,$

2. a marginally-connecting arc and $\left( a \right) \mathbf{C}_{k}$ is in Z or (b) there exists a separation mark $\textcircled{Z} { \bf c } _ { a }$ on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ where $\mathbf { C } _ { x } ^ { - }$ is on p<sub>C</sub>,

3. a conditionally-connecting arc and $\left( a \right) \mathbf { C } _ { k }$ is not in Z nor is any true descendant $\mathbf { C } _ { d }   o f \mathbf { C } _ { k }$ (with directed and connection path $\mathbf { C } _ { k } \rightarrow . . . \rightarrow \mathbf { C } _ { d } )$ in $\mathbf { Z } ,$ (b) there exists a separation mark on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } } \oslash _ { \mathbf { C } _ { i } }$ where $\mathbf { C } _ { x }$ is on pC, or (c) for any connection mark $\oplus \mathbf { c } _ { \circ }$ on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } } ,$ $\mathbf { C } _ { x }$ is not in Z, or

4. a never-connecting arc and for any connection mark $\Phi \mathbf { C } _ { x }$ on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { j } , \mathbf { C } _ { k } } , \thinspace \mathbf { C } _ { x } \notin \mathbf { Z } .$

A set of clusters Z is said to d-separate two sets of clusters X, $\mathbf { Y } \subset \mathbf { C } ,$ denoted by $( \mathbf { X } \perp   \mathbf { Y } \mid \mathbf { Z } ) _ { G _ { \mathbf { C } } } ,$ if and only if Z blocks every path from a cluster in X to a cluster in Y.

**Example 1.** Consider $G _ { \mathbf { C } _ { 1 } }$ in Fig. 3(b). There are three paths between A and D: ⟨A, B, C, D⟩ and two paths through E, differing in the edge between B and E. The conditionally-connecting independence arc on ⟨B, C, D⟩ indicates that the first path is inactive with a null conditioning set, while the latter two share an arc trajectory containing a never-connecting arc on ⟨B, E, D⟩, indicating that they are both inactive. Thus, A and D are d-separated. A detailed derivation is provided in Appendix B.2.

**Theorem 2.4.** [Soundness and completeness of d-separation in $\alpha C - DAGs$ with latent confounding.] In an αC-DAG $G _ { \mathbf { C } } ,$ let $\{ \mathbf { X } , \mathbf { Z } , \mathbf { Y } \} \stackrel { \cdot } { \in } \mathbf { C } .$ . X and Y are d-separated by Z in $G _ { \mathbf { C } } ,$ if and only if for any ADMG, G, compatible with $G _ { \mathbf { C } } , \mathbf { X }$ and Y are d-separated by Z in G.

## 3 Graphical Equivalence Classes of αC-DAGs: αC-MAGs and $\alpha \mathbf { C } \mathbf { - P A G s }$

The goal of our causal discovery algorithm is to recover a graphical equivalence class over clusters of αC-DAGs with the same induced independence structure and ancestral relationships. This corresponds to a cluster analogue of a partial ancestral graph (PAG), which we call a cluster-PAG, or αC-PAG. We first define cluster maximal ancestral graphs (αC-MAGs) as a precursor to αC-PAGs.

αC-MAGs represent classes of αC-DAGs that share the same partition of variables, conditional independences, and ancestral relationships over clusters. We assume no selection bias. As in maximal ancestral graphs (MAGs), αC-MAGs have at most one edge between vertices that is either directed (→) or bidirected (↔). Each unshielded triplet is labeled with one of three independence arcs: marginally-connecting, conditionally-connecting, or never-connecting. Always-connecting arcs in an αC-DAG induce shielded triplets in the corresponding αC-MAG. For shielded triplets, independence arcs are determined by the composite manipulated unshielded triplets. Separation and connection marks are added as needed. A true directed cycle occurs when $\mathbf { C } _ { B } \rightarrow \mathbf { C } _ { A }$ is in $G _ { \mathbf { C } }$ and $\mathbf { C } _ { A } \in { A n } _ { G _ { \mathbf { C } } } ( \mathbf { C } _ { B } )$ . A true almost directed cycle occurs when $\mathbf { C } _ { B } \leftrightarrow \mathbf { C } _ { A }$ is in $G _ { \mathbf { C } }$ and $\mathbf { C } _ { A } \in { A n } _ { G _ { \mathbf { C } } } ( \mathbf { C } _ { B } )$ Ancestrality requires a directed path with marginally- or always-connecting arcs and no separation marks. For αC-MAGs, m-separation extends from d-separation, determined by adjacencies, independence arcs, and their marks. The construction of an αC-MAG relies on the concept of a primitive inducing path, defined for cluster graphs, below, with the αC-MAG construction procedure following in Def. 3.3 and an example construction in Appendix B.3.

**Definition 3.1** (Primitive Inducing Path over Clusters.). Let X and Y be two clusters with some path $p _ { c }$ between them. Let $p _ { v }$ and $p _ { v } ^ { \prime }$ be two possibly distinct paths over variables such that $p _ { v }$ (and $| p _ { v } ^ { \prime } \rangle$ are analogous (Def. A.5) to $p _ { c }$ . If each non-endnode variable on $p _ { v }$ is a collider, and each variable on $p _ { v } ^ { \prime }$ is an ancestor of a variable in either X or Y, then $p _ { c }$ is a primitive inducing path over clusters.

**Remark 3.2.** In $\alpha C \text { - } D A G s ,$ triplet ⟨X, Z, Y⟩ with an always-connecting arc forms a primitive inducing path.

**Definition 3.3** (Procedure for construction of αCluster Mixed Ancestral Graphs (αC-MAGs)).

**Input:** αC-DAG, G<sub>C</sub> over partition $\mathbf { C } = \langle \mathbf { C } _ { 1 } , . . . , \mathbf { C } _ { n } \rangle$

**Output:** αC-MAG, $\mathcal { M } _ { G _ { \mathbf { C } } }$

1. $\mathbf { C } _ { i } , \mathbf { C } _ { j } \in \mathbf { C }$ are adjacent in $\mathcal { M } _ { G _ { \mathbf { C } } } \mathit { i f f } .$ a primitive inducing path exists between them in $G _ { \mathbf { C } }$

2. For each pair of adjacent clusters $\mathbf { C } _ { i } , \mathbf { C } _ { j } \in \mathcal { M } _ { G _ { \mathbf { C } } } ,$ , orient the edge as:

(a) $\mathbf { C } _ { i } \rightarrow \mathbf { C } _ { j } \; \mathit { i f } \; \mathbf { C } _ { i } \in A n _ { G } ( \mathbf { C } _ { j } )$ and $\mathbf { C } _ { j } \notin A n _ { G } ( \mathbf { C } _ { i } )$

(b) $\mathbf { C } _ { i } \leftrightarrow \mathbf { C } _ { j } \: \mathit { i f } \: \mathbf { C } _ { i } \notin { A n } _ { G } ( \mathbf { C } _ { j } )$ and $\mathbf { C } _ { j } \notin { A n } _ { G } ( \mathbf { C } _ { i } )$

3. For each (possibly manipulated) unshielded triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ in $\mathcal { M } _ { G _ { \mathbf { C } } }$

(a) if present in $G _ { \mathbf { C } } ,$ add the independence arc $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ <sup>from</sup> $G _ { \mathbf { C } }$ with any separation or connection marks

(b) Otherwise:

i. if manipulated, assign a never-connecting arc ii. else, consider all paths $p   =   \langle { \bf C } _ { i } , . . . , { \bf C } _ { k } , { \bf C } _ { j } \rangle   \in   G _ { \bf C }$ where $p ^ { \prime }   =   \langle { \bf C } _ { i } , { \bf C } _ { k } \rangle   \in$ $\mathcal { M } _ { G _ { \mathbf { C } } } .$

A. $If \forall p,   \mathbf{C}_i \perp \mathbf{C}_j$ and $\mathbf { C } _ { i } \perp \mathbf { C } _ { j } | \mathbf { C } _ { k } ,   \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ is never-connecting . B. $If \forall p, \mathbf{C}_i \perp \mathbf{C}_j$ and $\exists p ^ { \prime } \mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } | \mathbf { C } _ { k } ,   \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ is conditionally-connecting. C. $\mathit { I f }   \exists p ^ { \prime } , \mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } \; a n d   \forall p \mathbf { C } _ { i } \perp \mathbf { C } _ { j } | \mathbf { C } _ { k } ,   \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ is marginally-connecting. 4. Add any new marks by definitions B.1 and A.7.

**Example (Constructing an** α**C-MAG).** In Figure $3 , G _ { 1 }$ is a causal diagram in the class of αC-DAG $G _ { \mathbf { C } _ { 1 } }$ . We generate $\alpha  C-MAG  \mathcal{M}_{ C }$ as follows. Identifying inducing paths in $G _ { \mathbf { C } _ { 1 } }$ yields the edges of $\mathcal { M } _ { \mathbf { C } _ { 1 } }$ , matching $G _ { \mathbf { C } _ { 1 } }$ with the added edge $\mathbf { A } \to \mathbf { E } .$ , from the always-connecting arc on and inducing path of $\langle \mathbf { A } , \mathbf { B } , \mathbf { \bar { E } } \rangle$ These edges are oriented according to ancestrality by $G _ { \mathbf { C } _ { 1 } }$ , and independence arcs are added to $\mathcal { M } _ { \mathbf { C } _ { 1 } }$ from $G _ { \mathbf { C } _ { 1 } }$ . Adding edge $\mathbf { A } \rightarrow \bar { \mathbf { E } }$ creates new triplets: $\langle \mathbf { \dot { E } } , \mathbf { A } , \mathbf { B } \rangle , \langle \mathbf { \dot { A } } , \mathbf { E } , \mathbf { B } \rangle$ and $\langle \mathbf { A } , \mathbf { E } , \mathbf { D } \rangle$ . The triplets $\langle \mathbf { E } , \check { \mathbf { A } } , \mathbf { B } \rangle$ and $\langle \mathbf { \tilde { A } } , \mathbf { E } , \mathbf { B } \rangle$ arise from a shielded triplet and are assigned a never-connecting arc. Triplet ⟨A, E, D⟩ is unshielded, and since (A, E) appears only in $\mathcal { M } _ { \mathbf { C } _ { 1 } }$ we consider paths $\langle \mathbf { \tilde { A } } , \dots , \mathbf { \tilde { E , D } } \rangle$ , of which there is one, namely $\langle \mathbf { A } , \mathbf { \dot { B } } , \mathbf { E } , \mathbf { \dot { D } } \rangle$ . The never-connecting arc on triplet ⟨B, E, D⟩ implies the path is inactive marginally and conditionally on E, so $\langle \mathbf { A } , \mathbf { E } , \mathbf { D } \rangle$ is assigned a never-connecting arc.

MAGs are ancestral and maximal. We extend these properties to clusters and αC-MAGs.

**Definition 3.4** (Ancestrality in αC-MAGs). An αC-MAG is ancestral if it contains 1) no true directed cycles and 2) no true almost directed cycles.

**Definition 3.5** (Maximality in αC-MAGs). An αC-MAG is maximal if there exists a set of clusters that m-separates every pair of non-adjacent clusters.

Maximality is closely related to inducing paths. If an inducing path exists between X and Y, no set m-separates them, so an edge between them must be present in the αC-MAG.

**Remark 3.6.** An αC-MAG cannot have an always-connecting arc on an unshielded triplets.

An αC-PAG will ultimately be defined to represent the Markove equivalence class of αC-MAGs. For MAGs over variables, two graphs are Markov equivalent if they encode the same m-separations. We extend a similar notion of Markov equivalence over clusters for αC-MAGs.

**Definition 3.7** (Cluster Markov equivalence). Two $\alpha C - MAGs   \mathcal{M}_{1},   \mathcal{M}_{2}$ (with the same partition C and variables V) are cluster Markov equivalent if for any three disjoint sets of clusters $( \mathbf { X } ,   \mathbf { Y } ,   \mathbf { Z } ) _ { : }$ , X and Y are m-separated by Z in $\mathcal { M } _ { 1 }$ if and only if X and Y are m-separated by Z in $\mathcal { M } _ { 2 }$

Since m-separation in αC-MAGs is determined by independence arcs, separation marks, and connection marks, we obtain the following proposition.

**Theorem 3.8.** Two αC-MAGs $\mathcal { M } _ { \mathrm { 1 } } , \mathcal { M } _ { \mathrm { 2 } }$ (with the same partition C of the same set of variables V) are cluster Markov equivalent iff they share the same adjacencies, independence arcs on unshielded and discriminated manipulated unshielded triplets, and separation and connection marks.

The definition of a discriminated manipulated unshielded triplet follows the definition of a discriminating path over clusters, as below.

**Definition 3.9** (Discriminating path over clusters). In an αC-MAG, a path between X and $\mathbf { Y } , p =$ $\langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \dot { \mathbf { Y } } \rangle$ , is a discriminating path for V if p includes at least three edges; V is a non-endpoint vertex on p and is adjacent to Y on $p ; \mathbf { X }$ is not adjacent to Y, and for every vertex $\mathbf { Q } _ { i }$ between X and $\mathbf { V } , \mathcal { A } _ { \mathbf { X } , \mathbf { Q } _ { i } , \mathbf { Y } }$ is a marginally-connecting arc with no separation marks subscripted with a vertex on p and $\mathcal { A } _ { \mathbf { X } , \mathbf { Q } _ { i } , \mathbf { Q } _ { i + 1 } }$ is a conditionally-connecting arc with no separation marks subscripted with a vertex on p.

**Definition 3.10** (Discriminated Manipulated Unshielded Triplets (Non-Markov)). For a shielded triplet ⟨X, Z, Y⟩ where Y is adjacent to some W and X and Z are not adjacent to W, if A<sub>Z</sub>,Y,W is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, or if A<sub>Z</sub>,Y,W is marginally-connecting and A<sub>X</sub>,Y,W is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } ^ { - \mathbf { X } \mathbf { Y } } }$ is a discriminated manipulated unshielded triplet. $\mathit { I f } \: p = \langle \mathbf { \widetilde { X } } , . . . , \mathbf { W } , \mathbf { \widetilde { V } } , \mathbf { \widetilde { Y } } \rangle$ is a discriminating path for $\mathbf { V } ,   \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - } \mathbf { W } \mathbf { Y } }$ is a discriminated manipulated unshielded triplet.

When all clusters are singletons containing just one variable, these definitions reduce to standard Markov equivalence for MAGs, where equivalence is characterized by adjacencies, unshielded colliders, and discriminating paths.

We now define αC-PAGs. Similarly to PAGs over variables, αC-PAGs may have edges of type $$\mathsf { O } { \mathrm {  —  } } \mathsf { O } ,$$ $\xrightarrow { } \xrightarrow { } , \xrightarrow { }$ , and ↔. Circle marks indicate orientations that vary across the equivalence class. As with αC-MAGs, αC-PAGs are annotated by independence arcs, separation marks, and connection marks. Section 2 shows that independence arcs do not generally constrain edge orientations. The exception is when Z in a triplet ⟨X, Z, Y⟩ is a singleton, where orientation determination reduces to the variable case. Accordingly, αC-PAGs’ cluster sizes, assessed by the partition can inform orientations.

**Definition 3.11** (αCluster Partial Ancestral Graph). Let $[ \mathcal { G } _ { C } ]$ be the cluster Markov equivalence class of an αC-MAG G<sub>C</sub> , and let $\mathbf { C } = \langle \mathbf { C } _ { 1 } , . . . , \mathbf { C } _ { n } \rangle$ be the partition of variables into clusters. A cluster partial ancestral graph $( \alpha C - P A G ) f o r [ \mathcal { G } _ { C } ]$ is a graph $\mathcal { P } _ { C }$ such that:

1. $\mathcal { P } _ { C }$ has the same adjacencies as any member of $[ \mathcal { G } _ { C } ]$

2. An independence arc is in $\mathcal { P } _ { C }$ iff shared by all αC-MAGs in $[ \mathcal { G } _ { C } ]$

3. $\mathcal { P } _ { C }$ has the same separation and connection marks as any member of $[ \mathcal { G } _ { C } ]$

4. every non-circle orientation in P is an invariant mark in $[ \mathcal { G } _ { C } ]$

Every circle orientation in $\mathcal { P } _ { C }$ corresponds to a variant orientation in [G<sub>C</sub> ]. $\mathcal { P } _ { C }$ is then a maximally informative αC-PAG for [G<sub>C</sub> ].

## 4 An Algorithm for Causal Discovery Over Clusters with Latent Confounding

With the definitions for a Markov equivalence class of αC-DAGs with latent confounding established, an algorithm for constructing the graphical equivalence class can be developed. We call this algorithm LC-CLOC, for latent-confounding CLOC. In this proposed causal discovery algorithm over clusters in non-Markovian systems, there are three phases, as with CLOC and with similarities to FCI. Starting with a completely connected graph over clusters, with each edge of type $$\mathsf { O } { \mathrm {  —  } } \mathsf { O } _ { \mathrm { ; } }$$ in the first phase of the algorithm, edges between two nodes, X and Y, are iteratively removed wherever it is possible to determine some separating set of clusters S such that X ⊥ Y|S. This results in the skeleton of the graph. In the second phase, independence arcs are added by the arc determination rules, defined below, which follow from definitions 2.1 and 3.10, and connection and separation marks are added to independence arcs. In the final phase, logical rules inform orientation of edges. These rules include modifications of those from FCI at the variable level when relevant clusters are of size one, as well as modification of certain rules from CLOC. We note that having some clusters with only one variable is necessary for learning to occur.

**Remark 4.1.** If all clusters contain more than one variable, it is not possible to learn any orientations.

This is because when a cluster has more than one variable, there is no independence test that by itself determines orientations. However, independence tests paired with knowledge of a previously made orientation can inform subsequent orientations. Therefore, when some clusters are of size one, it is often possible for many orientations to be made. The rules for adding independence arcs to the skeleton are enumerated below.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 LC-CLOC: Algorithm for Learning an αC-PAG
Input :Admissible partition $\boxed { \mathbf { C } = \{ \mathbf { C } _ { 1 } , . . . , \mathbf { C } _ { n } \} , P ( \mathbf { C } ) }$
Output :αC-PAG, P
1. Form complete graph P over C with ◦−◦ edges.
for X, $\mathbf { Y } \in \mathbf { C }$ do
for $\mathbf { S } \subseteq \mathbf { C } \setminus \{ \mathbf { X } , \mathbf { Y } \}$ do
if X ⊥ $\hat { \mathbf { Y } } | \mathbf { S }$ then
SepSet ← S, SepFlag ← T rue, break
if SepFlag = T rue then
Remove the edge between X, Y in $\mathcal { P }$
2. Determine independence arcs for unshielded triplets by applying rules $\mathcal { A } \mathcal { R } _ { 1 } \textrm { - } \mathcal { A } \mathcal { R } _ { 3 }$ until
none apply.
3. Apply separation marks and connection marks by definitions B.1 and A.7.
4. Apply rules $\mathcal { A R } _ { 4 } \textsf { - } \mathcal { A R } _ { 1 5 }$ until none apply
5. Apply orientation rule $\mathcal { R } _ { 0 }$ until no more cases apply.
6. Apply orientation rules $\mathcal { R } _ { 1 } \textrm { - } \mathcal { R } _ { 8 }$ until none apply.
</div>

## Independence arc determination rules:

$\mathcal { A } \mathcal { R } _ { 1 } ;$ For an unshielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ draw a conditionally-connecting arc if $\mathbf { Z } \notin S e p s e t ( \mathbf { X } , \mathbf { Y } )$ and $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Z } \cup { S e p S e t } ( \tilde { \mathbf { X } } , \mathbf { Y } )$

$\mathcal { A } \mathcal { R } _ { 2 } ;$ For an unshielded triplet ⟨X, Z, Y⟩ draw a marginally-connecting arc if $\mathbf { Z } \in { S e p s e t } ( \mathbf { X } , \mathbf { Y } )$

$\mathcal { A } \mathcal { R } _ { 3 } ;$ For an unshielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ draw a never-connecting arc for remaining unmarked unshielded triplets.

Following application of these rules, separation and connection marks are added as applicable.

For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W } { \multimap } \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, if $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { v } }$ W is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, evaluate the following:

$\mathcal { A R } _ { 4 } \mathbf { : } \operatorname { I f } \mathbf { Z } \notin { S e p S e t } ( \mathbf { X } , \mathbf { W } ) , \mathbf { X }$ ⊥̸ W $\left| \mathbf { Y } \cup S e p S e t \underline { { ( \mathbf { X } } } , \mathbf { W } \right)$ , and $\mathbf { X } \not \perp \mathbf { W } | \mathbf { Z } , \mathbf { Y } \cup { S e p S e t } ( \mathbf { X } , \mathbf { W } )$ then draw an always-connecting arc for $\langle \mathbf { X } , \mathbf { Z } , \mathbf { \dot { Y } } \rangle ^ { - \mathbf { \dot { X } } \mathbf { \dot { Y } } }$

$\mathcal { A R } _ { 5 } ;$ If $\mathbf { Z } \notin { S e p S e t } ( \mathbf { X } , \mathbf { W } \underline { { ) } } ,$ and X $\mathbb { { { M } } } { \bf ~ { W } } | { \bf { Z } } { \it ~ { \cup } ~ } { S e p S e t } ( { \bf { X } } , { \bf { W } } )$ , then draw a conditionallyconnecting arc for $\langle \mathbf { X } , \mathbf { Z } , \mathbf { \hat { Y } } \rangle ^ { - \mathbf { \hat { X } } \mathbf { Y } }$

$\mathcal { A R } _ { 6 } \mathbf { : } \; \mathbf { I f } \; \mathbf { Z } \in { S e p S e t } ( \mathbf { X } , \mathbf { W } )$ , then draw a marginally-connecting arc for $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

$\mathcal { A } \mathcal { R } _ { 7 } ;$ Draw a never-connecting arc for any unmarked $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W } { \multimap } \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, if A<sub>Z</sub>,Y,W is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, evaluate the following:

$\mathcal { A } \mathcal { R } _ { 8 } ;$ If Z ∈/ SepSet(X, W), X ⊥̸ $\mathbf { W } | { S e p S e t } ( \mathbf { X } , \mathbf { W } ) \setminus Y$ , and X $\mathbb { \perp } \mathbf { W } | \mathbf { Z } \cup { S e p S e t } ( \mathbf { X } , \mathbf { W } ) \setminus Y ,$ then draw an always-connecting arc for $\langle \hat { \mathbf { X } , \mathbf { Z } , \hat { \mathbf { Y } } } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

$\mathcal { A R } _ { 9 } \mathbf { : } \operatorname { I f } \mathbf { Z } \notin { S e p S e t } ( \mathbf { X } , \mathbf { W } )$ , and $\mathbf { X } \not \perp \mathbf { W } | \underset {} { \mathbf { Z } } { \cup } { S e p S e t } ( \mathbf { X } , \mathbf { Y } )$ , then draw a conditionally-connecting arc for $\langle \mathbf { X } , \mathbf { \acute { Z } } , \mathbf { \acute { Y } } \rangle ^ { - \mathbf { X } \mathbf { \acute { Y } } }$

$\mathcal { A R } _ { 1 0 } \mathbf { : } \operatorname { I f } \mathbf { Z } \in { S e p S e t } ( \mathbf { X } , \mathbf { W } )$ , then draw a marginally-connecting arc for $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

$\mathcal { A R } _ { 1 1 } ;$ Draw a never-connecting arc for any unmarked $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

If $\mathbf { \nabla } \cdot p = \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V where $\mathbf { Q }$ is the set of all nodes between X and $\mathbf { V } ,$ evaluate the following:

$\mathcal { A R } _ { 1 2 } \mathbf { : } \; \mathbf { I f } \; \mathbf { X } \; \not \perp \mathbf { Y } | \mathbf { Q }$ and $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } }$ is always-connecting.

AR<sub>13</sub>: If X ⊥ Y|Q and $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } }$ −**WY** is marginally-connecting.

AR<sub>14</sub>: If X ⊥̸ Y|Q and $\mathbf { X } \perp    \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } }$ is conditionally-connecting.

$\mathcal { A R } _ { 1 5 } \mathbf { : } \; \operatorname { I f } \mathbf { X } \perp \mathbf { Y } | \mathbf { Q } \; \mathbf { a n d } \; \mathbf { X } \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } }$ −**WY** is never-connecting.

Following the application of rules for placing the independence arcs and separation/connection marks, edges can be oriented using a combination of rules that apply to clusters of size 1 as well as clusters of any size. The complete list of orientation rules follows two additional definitions. Asterisks (e.g. $\ast \overline { { \phantom { \ast \ast } } } \ast , \ast \overline { { \phantom { \ast \ast } } } )$ indicate that any orientation may be possible.

**Definition 4.2** (Uncovered path). A path over clusters is uncovered if every consecutive triplet on the path is unshielded and not marked by a never-connecting arc.

**Definition 4.3** (Possibly directed path). A path over clusters between X and Y is possibly directed (or causal) from X to Y if there is no arrowhead on the path pointing towards X and all triplets on the path are marked with a marginally-connecting arc with no separation marks subscripted with a node on the path.

$\mathcal { R } _ { 0 } ;$ For a triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ , if $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is conditionally-connecting, and $| \mathbf { Z } | = 1$ , then orient the triplet as $\mathbf { X } \stackrel { \cdot } { \longleftrightarrow } \mathbf { Z } \stackrel { \cdot } { \longleftrightarrow } \mathbf { Y }$

$\mathcal { R } _ { 1 } \colon \mathrm { I f } \: \mathbf { X } \ast \rightarrow \mathbf { Z } \circ \neg \ast \mathbf { Y }$ , X and Y are not adjacent, and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is marginally-connecting, then orient the triplet as $\mathbf { X } \longleftrightarrow \mathbf { Z } \rightarrow \mathbf { Y }$

$\mathcal { R } _ { 2 } \colon \mathrm { I f }   \mathbf { X } \to \mathbf { Z }   * \to \mathbf { Y }   \mathrm { o r }   \mathbf { X }   * \to \mathbf { Z } \to \mathbf { Y }$ and $\mathbf { X } { \leftrightarrow } \mathbf { Y }$ and there are no never-connecting independence arcs on the composite manipulated unshielded triplets, then orient $\mathbf { X }   { \mathrel { \mathop { * } } = }   \circ   \mathbf { Y }$ as $\mathbf { X } \stackrel { \circ } { \longleftrightarrow } \mathbf { Y }$

$\mathcal { R } _ { 3 } ;$ $\ell _ { 3 } \colon \mathrm { I f } \; \mathbf { X } \ast \mathord \dashrightarrow \mathbf { Z } \longleftrightarrow \mathbf { Y } ,   \mathbf { X } \ast \mathord \dashrightarrow \mathbf { W } \circ \mathord \dashrightarrow \mathbf { Y }$ , X and Y are not adjacent, $\mathbf { W } \mathbin { \ast \neg \circ } \mathbf { Z } ,$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { W } , \mathbf { Y } }$ is marginally-connecting, then orient $\mathbf { W } \ast \neg \circ \mathbf { Z }$ as $\mathbf { W } \longleftrightarrow \mathbf { Z }$

$\mathcal { R } _ { 4 } \mathbf { : } \operatorname { I f } \mathbf { X } \circ \neg \circ \mathbf { Z } \circ \neg \circ \mathbf { Y }$ and $\mathbf { X } \longleftrightarrow \mathbf { Y }$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } ^ { - \mathbf { X Y } } }$ is marginally-connecting or always-connecting, orient $\mathbf { X }   \circ   -   \circ   \mathbf { Z }$ as $\mathbf { X } \longleftrightarrow \mathbf { Z } .$

$\mathcal { R } _ { 5 }$ : If $\mathbf { X } * \neg * \mathbf { Z } * \neg * \mathbf { Y } , \mathbf { Z } - \mathbf { W }$ , X and W are not adjacent, Y and W are not adjacent, and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is never-connecting or conditionally-connecting with connection mark $\Phi \mathfrak { D }$ such that $\mathbf { W } \in \mathcal { D }$ , then orient Z − W as $\tilde { \mathbf { Z } } \rightarrow \mathbf { W }$

$\mathcal { R } _ { 6 } \colon \mathrm { I f } \; \mathbf { X } \to \mathbf { Z } \to \mathbf { Y } ,   \mathbf { X } \circ \longrightarrow \mathbf { Y } ,$ , and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ −XY is marginally-connecting or always-connecting, orient $\mathbf { X } \circ   \longrightarrow \mathbf { Y }$ as $\mathbf { X } \rightarrow \mathbf { Y }$

$\mathcal { R } _ { 7 } \mathrm { : ~ I f ~ } \mathbf { X } \circ \mathrm { \longrightarrow } ~ \mathbf { Y } ,   p = \langle \mathbf { X } , \mathbf { Z } , \mathbf { W } , . . . \mathbf { Y } \rangle$ is an uncovered possibly directed path from X to Y such that Y and Z are not adjacent, and $\mathcal { A } _ { \mathbf { Z } , \mathbf { X } , \mathbf { Y } }$ is marginally-connecting, orient $\mathbf { X } \circ \longrightarrow \mathbf { Y } \; \mathrm { a s } \; \mathbf { X } \rightarrow \mathbf { Y }$ $\mathcal { R } _ { 8 } \mathrm { : ~ } \mathsf { S u p p o s e } \; \mathbf { X } \circ \longrightarrow \mathbf { Y } , \mathbf { Z } \rightarrow \mathbf { Y } \leftarrow \mathbf { W } , p _ { 1 }$ is an uncovered possibly directed path from X to Z, and p<sub>2</sub> is an uncovered possibly directed path from X to W. Let V be the vertex adjacent to X on $p _ { 1 }$ (V could be Z) and T be the vertex adjacent to X on p<sub>2</sub> (T could be W). If V and Z (T and W) are distinct, let $\mathcal { A } _ { \mathbf { V } , \mathbf { Z } , \mathbf { Y } } \left( \mathcal { A } _ { \mathbf { T } , \mathbf { W } , \mathbf { Y } } \right)$ be marginally-connecting with no separation mark subscripted by a variable on $p _ { 1 } \; ( p _ { 2 } )$ . If V and T are distinct and not adjacent, and A<sub>T</sub>,X,Y and $\mathcal { A } _ { \mathbf { V } , \mathbf { X } , \mathbf { Y } }$ are marginally-connecting or always-connecting, then orient $\mathbf { X } \circ   \longrightarrow \mathbf { Y }$ as $\mathbf { X } \rightarrow \mathbf { \dot { Y } }$

The procedure for LC-CLOC, leveraging these rules, is outlined in Algorithm 1. It will be clear from the orientation rules, that if there are no clusters of size 1, it is not possible to get the initial orientations required for downstream orientation rules to apply. LC-CLOC introduces a combination of new orientation rules and modifications of rules from FCI, which we show are sound for learning constraints for an αC-PAG. While we conjecture that the algorithm is complete, we have yet to prove its completeness, which is an area for future work.

**Theorem 4.4.** [Soundness of Independence Arc Rules, Orientation Rules and LC-CLOC] The rules for independence arc assignment and edge orientations as well as the procedure of LC-CLOC are sound.

## 5 Experiments

We evaluate the accuracy and efficiency of LC-CLOC in comparison to three alternative approaches. The "FCI-then-Cluster" approach applies FCI over all variables, and then clusters are imposed over the PAG. Details of this approach and considerations for accuracy are explored further in Appendix C. Naive-FCI runs FCI directly over clusters, treating each cluster as a node and using block conditional independence tests. CLOC is the Markovian cluster causal discovery algorithms which assumes no latent confounding. We evaluate randomly generated non-Markovian cluster graphs. Each graph consists of k clusters with $k \in \{ 3 , 5 , 7 , 1 0 , \widetilde { 1 5 } \}$ where a fraction $\rho _ { s } \in \{ 0 . 2 , 0 . 4 , 0 . 6 , 0 . 8 \}$ of clusters are singletons (containing only one variable) and the remaining clusters contain $b \in \{ 2 , \dot { 4 } , 8 , 1 2 , 1 6 \}$ variables. A random C-DAG is expanded to a variable-level diagram including latent confounding. We generate 50 graphs per configuration. For oracle evaluation, conditional independence is determined by d-separation in the ground-truth ADMG over variables. LC-CLOC, Naive-FCI and CLOC condition on sets of whole clusters and FCI-then-cluster conditions on sets of variables. For finitesample evaluation, Gaussian data are generated from a linear SEM and block conditional independence tests are applied at sample sizes $n \in \{ 5 0 0 , \; 2 { , } 0 0 0 , \; 1 0 { , } 0 0 0 , \; 5 0 { , } 0 0 0 \}$ . The cluster-level methods use block CI tests (Wilks’ Λ) and FCI-then-Cluster uses Fisher-z tests, all with $\alpha = 0 . 0 0 1$ . Our evaluation metrics include algorithm runtime and the number of conditional independence test performed for comparisons between LC-CLOC and FCI-then-Cluster. Accuracy is evaluated across all four algorithms and is measured by Structural Hamming Distance (SHD) and number of misoriented edge directions. For oracle evaluation, each algorithm’s output αC-PAG is compared to the ground truth cluster-level ancestral graph to assess how much of the graph is possible to recover. For finite-sample evaluation of SHD, each algorithm’s output αC-PAG is compared to the corresponding oracle $\alpha \mathbf { C } -$ PAG to assess sensitivity to conditional independence estimation error. Misorientations are counted against the ground truth diagram.

Our results show that LC-CLOC requires substantially fewer conditional independence tests and results in shorter runtime than FCI-then-cluster across all settings. The gap widens with increasing cluster count and base variables per cluster. The gap narrows as the fraction of singleton clusters increases. Both methods scale mildly with sample size. All algorithms recover comparable structure at small k. At larger k, LC-CLOC’s oracle SHD exceeds those of all other methods, however, these differences consist exclusively of unoriented edges, rather than misoriented errors. By contrast, Naive-FCI and CLOC result in many misoriented errors. As the percent of clusters that are singletons increases, SHD converges for LC-CLOC and FCI-then-Cluster. LC-CLOC has the lowest SHD between its estimated and oracle αC-PAGs at every sample size, indicating that it is robust to errors in multivariate conditional independence tests.

![](images/page_9_chart_0.jpg)

![](images/page_9_chart_1.jpg)

![](images/page_9_chart_2.jpg)

![](images/page_9_image_3.jpg)

**Real-world evaluation.** We evaluate LC-CLOC on the Sachs protein-signaling dataset [14], comprising measurements of 11 proteins and phospholipids with an expert-derived reference causal graph. Across three partitions (4, 6, and 8 clusters), we compare LC-CLOC with FCI-then-Cluster, evaluating SHD relative to the clustered expert graph, orientation errors, CI test counts, and runtime. Both algorithms achieve identical SHD across partitions, but differ in orientation errors: LC-CLOC leaves more marks unoriented while producing no misoriented marks, whereas FCI-then-Cluster produces misoriented marks. LC-CLOC also requires fewer CI tests and achieves lower runtime across all partitions. Full results are reported in Appendix C.3.

![](images/page_9_chart_6.jpg)

![](images/page_9_chart_7.jpg)

![](images/page_9_chart_8.jpg)

(c)

![](images/page_9_chart_10.jpg)

(d)

Figure 4: Runtime, conditional independence count, and SHD experimental results.

**Sensitivity to inadmissible**

**partitions.** We evaluate LC-

CLOC on synthetic ADMGs with partitions that induce directed cycles at the cluster level. Across 25 generated ADMGs per configuration, we assess whether inferred edge orientations are correct, incorrect, or undetermined relative to variable-level ancestry. Although many orientations remain correct, inadmissible partitions can produce incorrect orientations, highlighting the importance of the admissibility assumption (Appendix C.4).

## 6 Conclusions

In this paper we introduce theoretical foundations for causal discovery over clusters where latent confounding between variables is permitted. We also propose a sound algorithm for learning the graphical equivalence class over clusters under non-Markovianity and illustrate how this algorithm offers scalability improvements over FCI. Limitations of our approach include standard assumptions in constraint-based causal discovery including faithfulness which many be violated in practice. Moreover, clustering introduces an inherent tradeoff between scalability and representation fidelity; clusters can enable tractable discovery, but may obscure variable-level relationships, so utility depends on domain. Still, the foundations introduced here provide the first framework for learning over clusters, offering flexibility within this tradeoff to improve feasibility of causal discovery in high-dimensional domains.

## Acknowledgments and Disclosure of Funding

This research was supported in part by the National Science Foundation (NSF), Office of Naval Research (ONR), Air Force Office of Scientific Research (AFOSR), U.S. Department of Energy (DOE), Amazon, JPMorgan, and the Alfred P. Sloan Foundation, as well as the National Library of Medicine grants T15LM007079 and R01LM006910.

## References

[1] Tara V. Anand, Adèle H. Ribeiro, Jin Tian, and Elias Bareinboim. Causal effect identification in cluster dags. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 37, pages 12172–12179. AAAI Press, 2023. doi: 10.1609/aaai.v37i10.26435.

[2] TV Anand, AH Ribeiro, J Tian, G Hripcsak, and E Bareinboim. Causal discovery over clusters of variables in markovian systems. In Proceedings of the Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025.

[3] Bryan Andrews, Peter Spirtes, and Gregory F. Cooper. On the completeness of causal discovery in the presence of latent confounding with tiered background knowledge. In Silvia Chiappa and Roberto Calandra, editors, Proceedings of the Twenty Third International Conference on Artificial Intelligence and Statistics, volume 108 of Proceedings of Machine Learning Research, pages 4002–4011. PMLR, 26–28 Aug 2020. URL [https://proceedings.mlr.press/v108/andrews20a.html](https://proceedings.mlr.press/v108/andrews20a.html).

[4] Elias Bareinboim and Judea Pearl. Causal inference and the data-fusion problem. Proceedings of the National Academy of Sciences, 113(27):7345–7352, 2016.

[5] Shaofan Chen, Yuzhong Peng, Guoyuan He, Hao Zhang, Li Cai, and Chengdong Wei. Cdsc: Causal decomposition based on spectral clustering. Information Sciences, 657: 119985, 2024. ISSN 0020-0255. doi: https://doi.org/10.1016/j.ins.2023.119985. URL [https://www.sciencedirect.com/science/article/pii/S0020025523015700.](https://www.sciencedirect.com/science/article/pii/S0020025523015700)

[6] Wei Chen, Yunjin Wu, Ruichu Cai, Yueguo Chen, and Zhifeng Hao. Ccsl: A causal structure learning method from multiple unknown environments. ArXiv, abs/2111.09666, 2021. URL [https://api.semanticscholar.org/CorpusID:244346148.](https://api.semanticscholar.org/CorpusID:244346148)

[7] C Meek. Causal inference and causal explanation with background knowledge. In P. Besnard and S. Hanks, editors, Uncertainty in Artificial Intelligence 11, pages 403–410. Morgan Kaufmann, San Francisco, 1995.

[8] Xueyan Niu, Xiaoyun Li, and Ping Li. Learning cluster causal diagrams: An informationtheoretic approach. In Lud De Raedt, editor, Proceedings of the Thirty-First International Joint Conference on Artificial Intelligence, IJCAI-22, pages 4871–4877. International Joint Conferences on Artificial Intelligence Organization, 7 2022. doi: 10.24963/ijcai.2022/675. URL [https://doi.org/10.24963/ijcai.2022/675.](https://doi.org/10.24963/ijcai.2022/675) Main Track.

[9] Pekka Parviainen and Samuel Kaski. Learning structures of bayesian networks for variable groups. International Journal of Approximate Reasoning, 88:110–127, 2017. ISSN 0888-613X. doi: https://doi.org/10.1016/j.ijar.2017.05.006. URL [https://www.sciencedirect.com/science/article/pii/S0888613X17303134.](https://www.sciencedirect.com/science/article/pii/S0888613X17303134)

[10] Sepideh Pashami, Anders Holst, Juhee Bae, and Sławomir Nowaczyk. Causal discovery using clusters from observational data. In Proceedings of the FAIM’18 Workshop on CausalML, Stockholm, Sweden, July 2018. FAIM. URL [https://urn.kb.se/resolve?urn=urn:nbn:se:hh:diva-39216](https://urn.kb.se/resolve?urn=urn:nbn:se:hh:diva-39216). Refereed Conference Paper.

[11] Judea Pearl. Causality, 1999.

[12] Judea Pearl. Causality: Models, Reasoning, and Inference. Cambridge University Press, NY, USA, 2nd edition, 2000.

- [13] Jonas Peters, Dominik Janzing, and Bernhard Schölkopf. Elements of Causal Inference:
- Foundations and Learning Algorithms. Adaptive Computation and Machine Learning. MIT
- Press, 2017.
- [14] Karen Sachs, Omar Perez, Dana Pe’er, Douglas A. Lauffenburger, and Garry P. Nolan. Causal
- protein-signaling networks derived from multiparameter single-cell data. Science, 308(5721):
- 523–529, 2005. doi: 10.1126/science.1105809. URL [https://www.science.org/doi/](https://www.science.org/doi/abs/10.1126/science.1105809)
- [abs/10.1126/science.1105809](https://www.science.org/doi/abs/10.1126/science.1105809).
- [15] Eran Segal, Dana Pe’er, Aviv Regev, Daphne Koller, and Nir Friedman. Learning module
- networks. Journal of Machine Learning Research, 6(19):557–588, 2005. URL [http://jmlr.](http://jmlr.org/papers/v6/segal05a.html)
- [org/papers/v6/segal05a.html](http://jmlr.org/papers/v6/segal05a.html).
- [16] P Spirtes, C N Glymour, and R Scheines. Causation, Prediction, and Search. MIT Press,
- Cambridge, MA, 2nd edition, 2000.
- [17] Peter Spirtes. Directed Cyclic Graphical Representation of Feedback. In P.Besnard and S Hanks,
- editors, Proceedings of the Eleventh Conference on Uncertainty in Artificial Intelligence, pages
- 491–498. Morgan Kaufmann, San Mateo, CA, 1995.
- [18] Peter Spirtes, Clark N Glymour, and R Scheines. Causation, Prediction, and Search. Springer-
- Verlag, New York, 1993.
- [19] Chandler Squires, Annie Yun, Eshaan Nichani, Raj Agrawal, and Caroline Uhler. Causal
- structure discovery between clusters of nodes induced by latent factors. In Bernhard Schölkopf,
- Caroline Uhler, and Kun Zhang, editors, Proceedings of the First Conference on Causal Learning
- and Reasoning, volume 177 of Proceedings of Machine Learning Research, pages 669–687.
- PMLR, 11–13 Apr 2022. URL [https://proceedings.mlr.press/v177/squires22a.](https://proceedings.mlr.press/v177/squires22a.html)
- [html](https://proceedings.mlr.press/v177/squires22a.html).
- [20] Jonas Wahl, Urmi Ninad, and Jakob Runge. Vector causal inference between two groups of
- variables. In Proceedings of the Thirty-Seventh AAAI Conference on Artificial Intelligence and
- Thirty-Fifth Conference on Innovative Applications of Artificial Intelligence and Thirteenth
- Symposium on Educational Advances in Artificial Intelligence, AAAI’23/IAAI’23/EAAI’23.
- AAAI Press, 2023. ISBN 978-1-57735-880-0. doi: 10.1609/aaai.v37i10.26450. URL [https:](https://doi.org/10.1609/aaai.v37i10.26450)
- [//doi.org/10.1609/aaai.v37i10.26450.](https://doi.org/10.1609/aaai.v37i10.26450)
- [21] Jonas Wahl, Urmi Ninad, and Jakob Runge. Journal of Causal Inference, 12(1):20230041, 2024.
- doi: doi:10.1515/jci-2023-0041. URL [https://doi.org/10.1515/jci-2023-0041.](https://doi.org/10.1515/jci-2023-0041)
- [22] Raanan Yehezkel and Boaz Lerner. Bayesian network structure learning by recursive autonomy
- identification. Journal of Machine Learning Research, 10(53):1527–1570, 2009. URL [http:](http://jmlr.org/papers/v10/yehezkel09a.html)
- [//jmlr.org/papers/v10/yehezkel09a.html.](http://jmlr.org/papers/v10/yehezkel09a.html)
- [23] Jiji Zhang. On the completeness of orientation rules for causal discovery in the presence of
- latent confounders and selection bias. Artificial Intelligence, 172(16):1873–1896, 11 2008.
- **A Background and Supporting Definitions 13**
- **B Extended Discussion 14**
- B.1 Motivation and Intuition 14
- B.2 d-separation in non-Markov αC-DAG 15
- B.3 αC-MAG Semantics 17
- **C Additional Experimental Details and Results 19**
- C.1 Experimental Setup and Design 19
- C.2 Additional Results . 20
- C.3 Real-World Evaluation: Sachs Dataset 20
- C.4 Sensitivity to Inadmissible Partitions 21

## A Background and Supporting Definitions

In this section, we provide formal definitions pertaining to C-DAGs and αC-DAGs from [1, 2] for convenience.

**Definition A.1** (Cluster DAG or C-DAG). Given an ADMG G(V, E) (a DAG with bidirected edges) and a partition $\mathbf { \dot { C } } = \{ \mathbf { C } _ { 1 } , \ldots , \mathbf { C } _ { k } \}$ of V, construct a graph $G _ { \mathbf { C } } ^ { ' } ( \mathbf { C } , \mathbf { \widetilde { E } _ { C } } )$ over C with a set of edges $\mathbf { E _ { C } }$ defined as follows:

1. An edge $\mathbf { C } _ { i } \rightarrow \mathbf { C } _ { j }$ is in $\mathbf { E _ { C } }$ if exists some $V _ { i } \in \mathbf { C } _ { i }$ and $V _ { j } \in \mathbf { C } _ { j }$ such that $V _ { i } \in P a ( V _ { j } )$ in $G ;$

2. A dashed bidirected edge $\mathbf { C } _ { i } \longleftrightarrow \mathbf { C } _ { j }$ is in $\mathbf { E _ { C } }$ if exists some $V _ { i } \in \mathbf { C } _ { i }$ and $V _ { j } \in \mathbf { C } _ { j }$ such that $V _ { i } \longleftrightarrow V _ { j }$ in G.

$\mathit { I f } G _ { \mathbf { C } } ( \mathbf { C } , \mathbf { E } _ { \mathbf { C } } )$ contains no cycles, then we say that C is an admissible partition of V. We then call $G _ { \mathbf { C } }$ a cluster DAG, or C-DAG, compatible with G.

**Definition A.2** (Manipulation of a shielded triplet). Given a shielded triplet over clusters $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ its manipulation involves removing the edge between $\mathbf { C } _ { i }$ and $\mathbf { C } _ { j } ,$ corresponding to removal of any edges between variables in these clusters. After manipulation, the shielded triplet becomes unshielded and this manipulated unshielded triplet is referenced as $\langle \dot { \mathbf { C } _ { i } } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle ^ { - \mathbf { C } _ { i } \vec { \mathbf { C } _ { j } } }$

**Definition A.3** (Independence Arcs). Consider a graph $\mathbf { G } _ { C }$ over clusters $\mathbf { C } = \langle \mathbf { C } _ { 0 } , . . . , \mathbf { C } _ { n } \rangle$ . For any unshielded triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ (or manipulated unshielded triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { \hat { C } } _ { j } \rangle ^ { - \mathbf { C } _ { i } \mathbf { C } _ { j } } \rangle$ let S equal a (possibly empty) set of clusters $\mathbf { S } \subset ( \dot { \mathbf { C } } \setminus \{ \mathbf { C } _ { i } , \mathbf { C } _ { j } \} )$ such that $\mathbf { C } _ { i } \mathop { \dot { \perp } } \mathbf { C } _ { j } | \mathbf { S } ,$ if such a set exists. For a triplet $\langle \dot { \mathbf { C } _ { i } } , \dot { \mathbf { C } _ { k } } , \widehat { \mathbf { C } } _ { j } \rangle$ , an independence arc, $\dot { \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } } } \in \mathcal { A } _ { \mathsf { x } }$ can be drawn from some point on the edge between $\mathbf { C } _ { i }$ and $\mathbf { C } _ { k }$ to some point on the edge between $\mathbf { C } _ { j }$ and $\mathbf { C } _ { k }$ in the following way:

1. A marginally-connecting independence arc $o f \cdots -$ is drawn if and only if $\mathbf { C } _ { k } \; \in \; \mathbf { S } .$ Consequently, $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } \tilde { | } \mathbf { S } \setminus \tilde { \mathbf { C } _ { k } }$ and $\mathbf { C } _ { i } \perp   \mathbf { C } _ { j } \mathbf { \dot { | S | } }$

2. A conditionally-connecting independence arc $of 一   \|  一$ is drawn if and only $\mathit { i f }   \mathbf { C } _ { k } \notin \mathbf { S }$ and $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } | \mathbf { S } \cup \mathbf { C } _ { k }$

3. A never-connecting independence arc $o f \mathrm { ~ - ~ } | | \mathrm { ~ - ~ }$ is drawn if and only $\mathit { i f } \; \mathbf { C } _ { k } \notin \mathbf { S }$ and $\mathbf { C } _ { i } \perp \mathbf { C } _ { j } | \mathbf { S } \cup \mathbf { C } _ { k }$

Shielded triplets are annotated according to the behavior of their respective manipulated triplets.

**Definition A.4** (Arc Trajectory). Given a graph $\mathbf { G } _ { C _ { 1 } }$ , for some path over clusters $\langle \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } , . . . , \mathbf { C } _ { n } \rangle$ , the arc trajectory refers to the sequence of independence arcs for each triplet along the path, $\mathbf { a } = \langle \mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } } , . . . , \mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } } \rangle$

**Definition A.5** (Analogous Paths). Given a C-DAG G<sub>C</sub> and a compatible DAG G, we define a simple path in G over variables, $p = \langle V _ { 1 } , V _ { 2 } , V _ { 3 } , . . . , V _ { m } \rangle$ to be considered analogous to a path in $G _ { \mathbf { C } }$ over clusters $p _ { \mathbf { C } } = \langle \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } , . . . , \mathbf { C } _ { n } \rangle$ (and p<sub>C</sub> analogous to p) if and only if the following hold: 1) for every variable $\bar { V } _ { i }$ on p, V<sub>i</sub> is in some cluster $\mathbf { C } _ { i }$ on p<sub>C</sub>, 2) for every cluster $\dot { C } _ { j }$ on $p _ { \mathbf { C } } ,$ , there exists some variable $V _ { j } \in \mathbf { C } _ { j }$ where $V _ { j }$ is on $p ,$ and 3) for any variable $\dot { V _ { n } } \in \mathbf { C } _ { n } ,$ there does not exist any variable that appears after $V _ { n }$ on p that is in a cluster before $\mathbf { C } _ { n }$ on $p _ { \mathbf { C } } .$

**Definition A.6** (**Separation Marks**). Let G be a DAG, and let G<sub>C</sub> denote a possible C-DAG for G. Consider a path p<sub>C</sub> in $G _ { \mathbf { C } }$ over clusters $\langle \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } , . . . , \mathbf { C } _ { n } \rangle$ and its corresponding arc trajectory $\mathbf { a } = \langle \mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } } , . . . \mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } } \rangle$ such that:

1. there is no arc $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { i + 1 } , \mathbf { C } _ { i + 2 } } \in$ a that is a never-connecting arc,

2. there is no d-connecting path p in G over variables relative to some set of clusters $\mathbf { Z } ,$ analogous to $p _ { \mathbf { C } }$

3. there exists a d-connecting path $p ^ { \prime }$ in $G$ over variables relative to some set of clusters $\mathbf { Z } ^ { \prime }$ that is analogous to the path $\hat { p _ { \mathbf { C } } ^ { \prime } } = \langle \mathbf { C } _ { 1 } , . . . , \mathbf { C } _ { n - 1 } \rangle$ in $G _ { \mathbf { C } } ,$ and

4. there exists a d-connecting path $p ^ { \prime \prime }$ in $G$ over variables relative to some set $\mathbf { Z } ^ { \prime \prime }$ of clusters that is analogous to the path $p _ { \mathbf { C } } ^ { { ' } ^ { \prime } } = \langle \mathbf { C } _ { 2 } , . . . , \mathbf { C } _ { n } \rangle$ in $G _ { \mathbf { C } } ,$

<table><tbody><tr><td rowspan="6">Independence Information</td><td colspan="12">Structure Over Clusters</td></tr><tr><td></td><td colspan="3">Non-collider</td><td colspan="3">Collider</td><td colspan="5">Inducing Path</td></tr><tr><td>X ⊥̸ Y X ⊥ Y | Z</td><td colspan="3">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (a) G<sub>1</sub></td><td colspan="3"></td><td colspan="5">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (b) G<sub>2</sub></td></tr><tr><td>X ⊥ Y X ⊥̸ Y | Z</td><td colspan="3"></td><td colspan="3">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (c) G<sub>3</sub></td><td colspan="5">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (d) G<sub>4</sub></td></tr><tr><td>X ⊥̸ Y X ⊥̸ Y | Z</td><td colspan="3"></td><td colspan="3"></td><td colspan="5">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (e) G<sub>5</sub></td></tr><tr><td>X ⊥ Y X ⊥ Y | Z</td><td colspan="3">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (f) G<sub>6</sub></td><td colspan="3">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (g) G<sub>7</sub></td><td colspan="5">Z<sub>1</sub> Z<sub>2</sub> Z<sub>3</sub> X Y (h) G<sub>8</sub></td></tr></tbody></table>

Figure 5: Eight ADMGs with indicated partitions representing triplets of non-colliders, colliders, and inducing paths over clusters, with possible independence information sets.

Then, a separation mark, $\textcircled{Z} { \bf c } _ { 1 }$ <sup>is</sup> placed on the arc $\mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } }$ , and a separation mark, $\textcircled{Z} { \bf c } _ { n }$ is placed on the arc $\mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } }$

**Definition A.7** (Connection Marks). Let G be an ADMG and let $G _ { \mathbf { C } }$ denote a possible C-DAG for G with independence arcs. Consider a triplet over clusters in $G _ { \mathbf { C } } , \langle \mathbf { C } _ { i } , \mathbf { \bar { C } } _ { k } , \mathbf { C } _ { j } \rangle$ , and its corresponding independence arc, $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ Consider the case where $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ is a neverconnecting or conditionally-connecting independence arc and say that there exists a path p in G over variables through the triplet $\langle V _ { i } , . . . , V _ { k } , . . . V _ { j } \rangle$ such that $V _ { i } \in \dot { \mathbf { C } } _ { i } ,   V _ { k } \in \mathbf { C } _ { k } ,$ and $V _ { j } \in \mathbf { C } _ { j }$ . Then $\forall V _ { k } ^ { \prime } \in \mathbf { C } _ { k }$ and on $p ,$ where $\bar { V } _ { k } ^ { \prime }$ is a collider, let D be the set of clusters that 1) are children $o f \mathbf { C } _ { k }$ in $G _ { \mathbf { C } }$ and 2) include descendants of all colliders along the path, $\mathbf { ( D = \bigcup \{ C _ { d } : V _ { d } \in C _ { d } \} }$ where $V _ { d } \notin \{ \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \}$ and $V _ { d } \in C h ( \tilde { V _ { k } } ) )$ . Then the connection mark ⊕D is added to $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$

**Definition A.8** (**d-separation over** α**C-DAGs.**). A path pC in an αC-DAG, $G _ { \mathbf { C } ; }$ , is said to be dseparated (or blocked) by a set of clusters $\mathbf { Z } \subset \mathbf { C }$ if and only if its corresponding arc trajectory a contains an independence arc $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ that is:

1. a marginally-connecting independence arc and $\left( a \right) \mathbf{C}_{k}$ is in Z or (b) there exists a separation mark $\mathcal { D } \mathbf { c } _ { \mathfrak { a } }$ on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ where $\mathbf { C } _ { x }$ is on $p _ { \mathbf { C } }$

2. a conditionally-connecting independence arc and (a) $\mathbf { C } _ { k }$ is not in Z nor is any true descendant $\mathbf { C } _ { d } \: o f \mathbf { C } _ { k }$ (with directed and connecting path $\mathbf { C } _ { k } \rightarrow . . . \rightarrow \mathbf { C } _ { d } )$ in Z, and (b) for any connection mark $\Phi \mathbf { C } _ { x }$ $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } } , \mathbf { C } _ { x }$ is not in Z or (c) there exists a separation mark on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } } \oslash _ { \mathbf { C } _ { x } }$ where $\mathbf { C } _ { x }$ is on p<sub>C</sub>.

3. a never-connecting independence arc and for connection mark ⊕C on $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } } , \mathbf { C } _ { x } \notin \mathbf { Z }$ .

## B Extended Discussion

## B.1 Motivation and Intuition

The motivation for the extension and introduction of αC-DAGs and αC-MAGs/αC-PAGs, respectively stems from the challenge of representing independence information and ancestrality together over clusters. This challenge can also be understood by noting that the innovation of causal discovery stems from the connection between independence relationships among variables, testable from an observational dataset, and the structure of edges between the nodes corresponding to these variables in the associated causal diagram. For example, for some unshielded triplet over variables $\langle X , Z , Y \rangle$ where X and $Y$ are adjacent to Z and not adjacent to each other, a collider structure $( X { \stackrel { \cdot } { \longmapsto } } { \stackrel { \cdot } { Z } } { \stackrel { \cdot } { \longleftarrow } } \circ { \stackrel { \cdot } { Y } } )$ always implies that $\dot{X}  业  Y$ and $X \not\perp Y | Z.$ With clusters, there is a tension between edge orientations and their implied independence relationships, where the familiar alignment of graphical structure and statistical independence is inapplicable. To witness, consider the $\mathbf { \tilde { A } D M G } , \mathbf { \tilde { G } } _ { 1 }$ in Figure 1d with a cluster partition as indicated by the circled groups of variables. $G _ { \mathbf { C } _ { 1 } }$ is the corresponding C-DAG and $\mathcal { P } _ { \mathbf { C } _ { 1 } }$ is an attempt at representing an equivalence class of models sharing the same independences and dependences over clusters. The independence $\mathbf { X } \perp   \mathbf { Y }$ can be accurately represented with the collider structure $\mathbf { X } \circ   \longrightarrow \mathbf { Z } \longleftarrow   \circ \mathbf { Y }$ . However, the appropriate orientations for the edge between Z and W are unclear. $\mathbf { X } \perp \mathbf { W }$ would imply $\mathbf { W } \circ \longrightarrow \widetilde { \mathbf { Z } } ,$ yet this structure would contradict the implications of the dependence Y ⊥̸ W. If instead the edge were oriented as $\mathbf { W } \gets \circ \mathbf { Z }$ or $\mathbf { W } \circ - \circ \mathbf { Z } ,$ the dependence between Y and W would be correctly conveyed, but the dependence $\mathbf { X } \not \perp \mathbf { W } | \mathbf { Z }$ would be misrepresented. While graphical equivalence classes typically only include one edge between each pair of nodes, an attempt to include both the edges $\mathbf { \widetilde { W } } \circ \longrightarrow \mathbf { Z }$ and $\mathbf { W } \longleftarrow \circ \: \mathbf { Z } \: ( \bar { \mathrm { o r } \: \mathbf { W } } \: \circ \bar { \mathrm { - o } } \: \mathbf { Z } )$ would still result in ambiguity regarding which edge(s) to consider in analysis of a particular triplet.

Another way to understand the need for independence arcs and an extension of the Markov case arcs, is through observing that any direction of ancestrality could exist for multiple pairs of marginal and conditional (in)dependences. Consider the ADMGs $G _ { 3 }$ and $G _ { 7 }$ in Figure 5. Both graphs correspond to a C-DAG with three nodes forming a collider structure, but are each associated with their own (in)dependence information: for $\widetilde { G _ { 3 } , \mathbf { X } } \perp     \perp \mathbf { Y } ; \mathbf { X } \not \perp     \mathbf { Y } | \mathbf { Z }$ as is usual with colliders, and for $G _ { 7 }$ $\mathbf { X } \perp \mathbf { \check { Y } } ; \mathbf { X } \perp \mathbf { Y } | \mathbf { Z }$ which never occurs over variables. The collider triplet over clusters with latent confounding, then, can not be mapped to a single pair of marginal and conditional (in)dependences, as in the Markovian or variable case. In Figure $\overline { { 5 } } , G _ { 1 }$ and $G _ { 6 }$ both map to a C-DAG with three nodes forming a non-collider structure. As with the Markov case, it is possible to observe either $\mathbf { X } \not \perp \mathbf { Y } ; \mathbf { X } \perp \mathbf { Y } | \mathbf { Z }$ or X ⊥ $\mathbf { Y } ; \mathbf { X } \perp \mathbf { Y } | \mathbf { Z }$ for a non-collider triplet over clusters, and the structure cannot be singularly associated with independence information. Finally we consider an unshielded triplet as an inducing path. For variables, a triplet as an inducing path could appear either as a fork, with bidirected edges between the center and each adjacent node, or as a chain, with at least one bidirected edge between the center node and the adjacent node with an arrowhead into it. A bidirected edge between the center node and the adjacent node with a tail from it is allowed, but not necessary. In Figure 5, ADMGs $G _ { 2 } , G _ { 4 } , G _ { 5 }$ and $G _ { 8 }$ all correspond to a C-DAG with three nodes and what appears to be an inducing path structure, however they each correspond to different marginal and conditional (in)dependences. Notably, the inducing path structure corresponding to $\mathbf{X} \not\perp  \mathbf{Y}; \mathbf{X} \not\perp  \mathbf{Y} | \mathbf{Z}$ has no analog in a Markov context, motivating the need for a new independence arc.

Overall, Figure 5 summarizes possible combinations of structure and independence information. This chart can be compared with Figure 6 which illustrates examples comparing possible combinations of structure and independence information for graphs only involving variables and no clusters, where the one-to-one alignment of structure and independence information is clearly illustrated.

## B.2 d-separation in non-Markov αC-DAG

Independence arcs allow for a new representation of d-separation. Where latent confounding is allowed, for an isolated triplet with clusters $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ , the triplet is active (d-connecting) relative to the (possibly empty) set of cluster vertices Z if $\overset { \circ } { \operatorname { a } ) } \langle \mathbf { C } _ { i } , \widetilde { \mathbf { C } _ { k } } , \mathbf { C } _ { j } \rangle$ is marked with an alwaysconnecting independence arc, b) $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ is marked with a marginally-connecting independence arc and $\mathbf { C } _ { k } \notin \mathbf { Z }$ or c) $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { \dot { C } } _ { j } \rangle$ is marked with a conditionally-connecting independence arc and $\mathbf { C } _ { k } \in \mathbf { Z }$ . Otherwise, $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { \hat { C } } _ { j } \rangle$ is d-separated relative to $\mathbf { Z } .$ Beyond an isolated triplet in an $\alpha  C-DAG$ , recall that a sequence of independence arcs corresponding to a path over edges is called an arc trajectory (Def. A.4). With latent confounding, there may be multiple paths over the same sequence of nodes $( \mathrm { e . g . } ~ \mathbf { A } \leftarrow \mathbf { B } \leftarrow \mathbf { E }$ and $\mathbf { A } \leftarrow \mathbf { B } \leftrightarrow \mathbf { E }$ in $G _ { \mathbf { C } _ { 2 } }$ of Figure 3). However these paths share the same unique arc trajectory. Each arc trajectory must be evaluated to determine if two clusters are d-separated in an αC-DAG.

**Example 2.** Consider the example in Figure 3 where $G _ { 1 }$ is an ADMG, and $G _ { \mathbf { C } _ { 1 } }$ is an $\alpha C \text { - } D A G ,$ where $G _ { 1 }$ is in the class of $G _ { \mathbf { C } _ { 1 } }$ . To determine whether A and D are d-separated $( \mathbf { A } \perp \mathbf { D } ) ,$ , the possible paths between A and D are identified, of which there are three: $\mathbf { A }   \rightarrow   \mathbf { B }   \rightarrow   \mathbf { C }   \xleftarrow { \cdot }   \mathbf { D } _ { i }$ $\mathbf { \bar { A } }   \rightarrow   \mathbf { \bar { B } }   \rightarrow   \mathbf { E }   \rightarrow   \mathbf { D } ,$ , and $\mathbf { A }   \rightarrow   \mathbf { B }   \leftrightarrow   \vec { \mathbf { E } }   \rightarrow   \vec { \mathbf { D } }$ . Consider the first path. The arc trajectory corresponding to this path is $\langle \mathcal { A } _ { \mathbf { A } , \mathbf { B } , \mathbf { C } } , \mathcal { A } _ { \mathbf { B } , \mathbf { C } , \mathbf { D } } \rangle$ . Because there is no conditioning set in the query, only $\mathcal { A } _ { \mathbf { A } , \mathbf { B } , \mathbf { C } }$ indicates an active triplet but not $\mathcal { A } _ { \mathbf { B } , \mathbf { C } , \mathbf { D } }$ , and therefore A and D are not connected along this path as all independence arcs in the arc trajectory must be active for two variables to be connected. Considering the second path, the arc trajectory is $\langle \mathcal { A } _ { \mathbf { A } , \mathbf { B } , \mathbf { E } } , \mathcal { A } _ { \mathbf { B } , \mathbf { E } , \mathbf { D } } \rangle$ . While $\mathcal { A } _ { \mathbf { A } , \mathbf { B } , \mathbf { E } }$ is an always-connecting arc, $\mathcal { A } _ { \mathbf { B } , \mathbf { E } , \mathbf { D } }$ is a never-connecting arc, so A and D are not connected by this path either. The third path has the same arc trajectory as the second. Therefore, we can conclude that A ⊥ D.

<table><tr><td rowspan=6>noe ndon</td><td colspan=4>Structure Over Variables</td></tr><tr><td></td><td>Non-collider</td><td>Collider</td><td>Inducing Path</td></tr><tr><td>XY $\mathbf { X } \perp ^ { ' } \mathbf { Y } \mid \mathbf { Z }$ </td><td><img src="images/page_15_table_image_0_1.jpg"/> $\mathrm { ( a ) } ~ G _ { 1 }$ </td><td></td><td></td></tr><tr><td>XY $\mathbf { X } \not \perp \mathbf { Y } \mid \mathbf { Z }$ </td><td></td><td><img src="images/page_15_table_image_0_2.jpg"/> $\mathtt { ( c ) } \: G _ { 2 }$ </td><td></td></tr><tr><td> ${ \underset { \mathbf { X } } { \overset { \mathbf { X } } { \not \vdash } } } { \overset { \mathbf { \mathbb { { Y } } } } { \mathbf { Y } } }   |   \mathbf { z }$ </td><td></td><td></td><td><img src="images/page_15_table_image_0_3.jpg"/> $\mathrm { ( h ) } \; G _ { 3 }$ </td></tr><tr><td> $\begin{array}{c}\mathbf{X}  卫  \mathbf{Y} \\\underline{\mathbf{X}  卫  \mathbf{Y} \mid \mathbf{Z}}\end{array}$ </td><td></td><td></td><td></td></tr></table>

Figure 6: Three ADMGs representing triplets of non-colliders, colliders, and inducing paths over variables, with possible independence information sets.

Separation marks enrich independence arcs to offer a complete representation (with connection marks) of independence in more complex graphs. Below is the formal and complete definition of separation marks for αC-DAGs with latent confounding.

**Example 3.** Consider clusters $\mathbf { A } \; = \; \{ A _ { 1 } \}$ $\mathbf { B }   =   \{ B _ { 1 } , B _ { 2 } \} , \; \mathbf { C }   =   \{ C _ { 1 } , C _ { 2 } \}$ , and $\mathbf { D } \: = \: \{ D _ { 1 } \}$ with variable-level paths $A _ { 1 }   \rightarrow   B _ { 1 }   \rightarrow   \vec { C _ { 1 } }$ and $\stackrel { \cdot } { B _ { 2 } } \rightarrow \stackrel { \cdot } { C _ { 2 } } \stackrel { \cdot } { \rightarrow } \stackrel { \cdot } { D _ { 1 } }$ The cluster graph contains $\mathbf { A } \rightarrow \mathbf { B } \rightarrow \mathbf { C } \rightarrow \mathbf { D }$ , and both consecutive triplets have marginally-connecting arcs. Nevertheless, no variable-level path connects A and D. Separation marks on the arc trajectory encode this information, which cannot be determined from the independence arcs alone.

**Definition B.1** (Separation Marks). Let G be an ADMG and let G<sub>C</sub> denote a possible C-DAG for G. Consider a path p<sub>C</sub> in G<sub>C</sub> over clusters $\langle \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } , . . . , \mathbf { C } _ { n } \rangle$ and its corresponding arc trajectory $\left( \mathit { D e f . A . 4 } \right) \mathbf { a } = \left\langle \mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } } , . . . \mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } } \right\rangle$ such that:

1. there is no arc $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { i + 1 } , \mathbf { C } _ { i + 2 } } \in$ a that is a never-connecting arc,

2. there is no d-connecting path p in G over variables relative to some set of clusters Z, that is analogous to p<sub>C</sub>,

3. there exists a d-connecting path p′in G over variables relative to some set of clusters $\mathbf { Z } ^ { \prime }$ that is analogous to the path $p _ { \mathbf { C } } ^ { \prime } = \langle \mathbf { C } _ { 1 } , . . . , \mathbf { C } _ { n - 1 } \rangle$ in $G _ { \mathbf { C } }$ , and

4. there exists a d-connecting path p′′ in G over variables relative to some set $\mathbf { Z } ^ { \prime \prime }$ of clusters that is analogous to the path $p _ { \mathbf { C } } ^ { { ' } ^ { \prime } } = \langle \mathbf { C } _ { 2 } , . . . , \mathbf { C } _ { n } \rangle$ in G<sub>C</sub>.

Then, a separation mark, $\textcircled{Z} { \bf c } _ { 1 }$ <sup>is</sup> placed on the arc $\mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } }$ , and a separation mark, $\textcircled{Z} { \bf c } _ { n }$ is placed on the arc $\mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } } .$

Now consider a path p<sub>C</sub> in G<sub>C</sub> over clusters $\langle \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } , . . . , \mathbf { C } _ { n } \rangle$ and its corresponding arc trajectory $\mathbf { a } = \langle \mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } } , . . . \mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } } \rangle$ such that:

1. there is no arc $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { i + 1 } , \mathbf { C } _ { i + 2 } } \in \mathfrak { e }$ that is a never-connecting arc,

2. there exists a path p in G over variables that is analogous to p<sub>C</sub>, and

![](images/page_16_image_0.jpg)

![](images/page_16_image_1.jpg)

(b) $G _ { \mathbf { C } _ { 1 } }$

Figure 7: An αC-DAG $G _ { \mathbf { C } _ { 1 } }$ and a compatible ADMG $G _ { 1 }$ , illustrating the three types of separation marks that can annotate always-connecting independence arcs. Independence arcs between R, W, Q, and Y are omitted for clarity. Independence arcs are shown in blue.

3. $\mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } }$ is an always-connecting arc.

Then,:

1. if there exists some p that is a connecting-path, and there are no collider-paths, the separation mark $\textcircled{Z}  \underline { { \mathbf { C } _ { n } } }$ is placed on $\mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } } ,$ , and a separation mark $\textcircled{Z} { \bf C _ { 1 } }$ is placed on the arc $\mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } }$

2. if there exists some p that is a collider-path, and there are no connecting-paths, the separation mark $\textcircled{Z}  \overline { { \mathbf { C } _ { n } } }$ is placed on $\mathcal { A } _ { \mathbf { C } _ { 1 } , \mathbf { C } _ { 2 } , \mathbf { C } _ { 3 } }$ , and a separation mark $\textcircled{Z}  \overline { { \mathbf { C } _ { 1 } } }$ is placed on the arc $\mathcal { A } _ { \mathbf { C } _ { n - 2 } , \mathbf { C } _ { n - 1 } , \mathbf { C } _ { n } }$

**Example 4.** Consider Figure 7, where $G _ { \mathbf { C } _ { 1 } }$ is an αC-DAG, and $G _ { 1 }$ is in its class. Triplets ⟨X, Z, W⟩, ⟨Z, W, Q⟩, ⟨Z, W, R⟩, and ⟨Z, W, Y⟩ are annotated with always-connecting arcs. There is a collider path and no connecting path over variables between X and Y so separation marks with overlined subscripts are placed on A<sub>X</sub>,Z,W and $\mathcal { A } _ { \mathbf { Z } , \mathbf { W } , \mathbf { Y } ^ { \cdot } }$ . There is a connecting path and no collider path over variables between X and Q, so separation marks with underlined subscripts are placed on $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { W } }$ and A<sub>Z</sub>,W,Q. There are no paths over variables between X and R, so separation marks with standard subscripts are placed on $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { W } }$ and $\mathcal { A } _ { \mathbf { Z } , \mathbf { W } , \mathbf { R } }$

## B.3 αC-MAG Semantics

## B.3.1 Inducing Paths

The semantics of αC-MAGs depends critically on inducing paths. Definition 3.1 for inducing paths over clusters can be understood by considering the C-DAG, $G _ { \mathbf { C } }$ in Figure 8. If the definition of an inducing path over variables (see Def. B.2 below) is applied to the clusters, it may appear as if there is an inducing path between X and Y in $G _ { \mathbf { C } } . G _ { 1 } , G _ { 2 }$ , and $G _ { 3 }$ in Figure 8 illustrate three possible

![](images/page_16_image_12.jpg)

(a) G<sub>C</sub> C-DAG

![](images/page_16_image_14.jpg)

(b) G<sub>1</sub>

![](images/page_16_image_16.jpg)

(c) G<sub>2</sub>

![](images/page_16_image_18.jpg)

(d) $G _ { 3 }$

Figure 8: C-DAG $G _ { C }$ with three compatible DAGs $G _ { 1 } , G _ { 2 }$ and $G _ { 3 } . \; G _ { C }$ appears to have an inducing path and $G _ { 1 }$ has a true inducing path over variables. $G _ { 2 }$ does not have an inducing path over variables, but the paths between X and Y through cluster Z cause behavior at the cluster level that is indistinguishable from that of an inducing path. While the edges over the clusters for $G _ { 3 }$ create the appearance over clusters of what is familiarly interpreted as an inducing path, over variables it is clear that there are no inducing paths and the independence information does not behave as an inducing path.

ADMGs with different relationships internal to cluster $\mathbf { Z } ,$ and include the independence arcs that would mark the triplet in a compatible αC-DAG. In Figure 8b, $p _ { v } = p _ { v } ^ { \prime }$ between X and Y such that every node on $p _ { v }$ is a collider and an ancestor of either X or Y. In Figure $8 \mathtt { c } , p _ { v } \neq p _ { v } ^ { \prime }$ , but there does exist a path $p _ { v }$ between X and Y through Z where each node is a collider, and there is another path $p _ { v } ^ { \prime }$ where each node is an ancestor of either X or Y. $G _ { 2 }$ has the same independence and indescernible ancestral information over clusters as $G _ { 1 }$ and will therefore have the same αC-MAG representation. By contrast, $G _ { 3 } ,$ , while having a path $p _ { v } ^ { \prime }$ where all nodes on the path are ancestors of either X or $\mathbf { Y }$ has no path $p _ { v }$ from X to Y through Z where every node on the path is a collider and so $G _ { 3 }$ has different independence information from $G _ { 1 }$ and $G _ { 2 }$ . Definition 3.1 for inducing paths over clusters will represent only and all triplets where X ⊥̸ Y, X ⊥̸ Y|Z; that is, where there is no separating set over clusters. Therefore inducing paths are composed only of always-connecting independence arcs.

**Definition B.2** (Inducing Path (over variables)). Given X, $Y \in \mathbf { V } , \mathbf { L } \subseteq \mathbf { V } \setminus \{ X , Y \}$ , an inducing path between X, Y relative to L is a path between X and Y on which every vertex not in L is a collider on the path and every collider is an ancestor of either X or Y .

## B.3.2 αC-MAG Construction

Definition 3.3 describes how an αC-DAG can be transformed into an αC-MAG. An example of this process can be found below.

**Example 5.** In Figure 3, $G _ { 1 }$ is a causal diagram in the class of αC-DAG GC . We generate αC-MAG, $\mathcal { M } _ { \mathbf { C } _ { 1 } }$ , as follows. Identifying inducing paths in GC, yields the edges of MC, matching GC with the added edge A → E, from the always-connecting arc on and inducing path of ⟨A, B, E⟩. These edges are oriented according to ancestrality by ${ \dot { G } } _ { \mathbf { C } } ,$ and independence arcs are added to M<sub>C</sub> from $G _ { \mathbf { C } }$ . Adding edge A → E creates new triplets: ⟨E, A, B⟩, ⟨A, E, B⟩, and ⟨A, E, D⟩. The triplets ⟨E, A, B⟩ and ⟨A, E, B⟩ arise from a shielded triplet and are assigned a never-connecting arc. Triplet ⟨A, E, D⟩ is unshielded, and since (A, E) appears only in $\mathcal { M } _ { \mathbf { C } }$ we consider paths $\langle \mathbf { A } , . . . , \mathbf { E } , \mathbf { D } \rangle$ of which there is one, namely ⟨A, B, E, D⟩. The never-connecting arc on triplet ⟨B, E, D⟩ implies the path is inactive marginally and conditionally on E, so $\langle \mathbf { A } , \mathbf { E } , \mathbf { D } \rangle$ is assigned a never-connecting arc.

## B.3.3 Ancestrality in αC-MAGs

αC-MAGs have the property of being ancestral, a property that is redefined for a cluster context in Definition 3.4. An example illustrating the definition is below.

## B.3.4 Discriminating Paths in αC-MAGs

Markov equivalent αC-MAGs are informed by discriminating paths, which are redefined for a cluster context in Definition 3.9. An example illustrating the definition is below.

**Example 6.** Figure 9 illustrates two graphs, both of which are ancestral. The independence arcs inform ancestral relationships, and in the case of $\mathcal { M } _ { \mathbf { C } _ { 2 } }$ , this allows for edges which create the appearance of an almost-directed cycle by edge orientations, but is in fact not a true almost-directed cycle, because A ∈/ An(D), as indicated by the independence arcs.

**Example 7.** Figure 10 illustrates a canonical example of a discriminating path structure with representation over clusters. Edges with asterisks are used to indicate any possible orientation. Let Q be the set of all nodes between X and V. $\mathit { I f }   \mathbf { X } \perp \mathbf { Y } | \mathbf { Q }$ and $\mathbf { X } \perp     \perp \mathbf { Y } | \{ \mathbf { \widetilde { Q } } , \mathbf { V } \}$ , A<sub>W</sub>,V,Y−**WY** must be a never-connecting arc. If X ⊥ Y|Q and X $\mathbb { \mathbb { 1 } }   \mathbf { Y } | \{ \mathbf { Q } , \mathbf { V } \}$ , AW,V,Y−WY must be a conditionallyconnecting arc. If X ⊥̸ Y|Q and $\mathbf { X } \perp     \perp \mathbf { Y } | \{ \mathbf { Q } , \mathbf { V } \} ,   \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } }$ −**WY** must be a marginally-connecting arc. $\bar{If\ \mathbf{X}\parallel\ \mathbf{Y}\mid\mathbf{Q}}$ and $\overrightarrow { \mathbf { X } } \not \perp \mathbf { Y } | \{ \mathbf { Q } , \mathbf { V } \} , \; \widetilde { \mathcal { A } } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } } .$ −**WY** must be a an always-connecting arc. If $| \mathbf { V } | = 1$ , logic similar to that of the unshielded collider case will hold, in that $\mathit { i f }   \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } }$ −**WY** is a conditionally-connecting arc, V will be a collider node.

![](images/page_17_image_11.jpg)

(a) M<sub>C1</sub>

![](images/page_17_image_13.jpg)

(b) M<sub>C2</sub>

Figure 9: $\mathcal { M } _ { \mathbf { C } _ { 1 } }$ and $\mathcal { M } _ { \mathbf { C } _ { 2 } }$ are cluster graphs that are ancestral.

![](images/page_18_image_0.jpg)

Figure 10: A discriminating path over clusters between X and Y for V

## B.3.5 Interpretation of αC-MAGs

The interpretation of αC-MAGs follows from its construction definition. An αC-MAG can be understood to convey the following information:

$\mathbf { C } _ { i } \rightarrow \mathbf { C } _ { j }$ means that ∃ $\mathbf { V } _ { i } \in \mathbf { C } _ { i }$ that is a cause of some $\mathbf { V } _ { j } \in \mathbf { C } _ { j }$ , but there is no $\mathbf { V } _ { j } ^ { \prime } \in \mathbf { C } _ { j }$ that is a cause of any $\mathbf { V } _ { i } ^ { \prime } \in \mathbf { C } _ { i }$

$\mathbf { C } _ { i } \leftrightarrow \mathbf { C } _ { j }$ means that there is no $\mathbf { V } _ { i } \in \mathbf { C } _ { i }$ that is a cause of any $\mathbf { V } _ { j } \in \mathbf { C } _ { j }$ , and there is no $\mathbf { V } _ { j } ^ { \prime } \in \mathbf { C } _ { j } ^ { \mathrm { ~ l ~ } }$ that is a cause of any $\mathbf { V } _ { i } ^ { \prime } \in \mathbf { C } _ { i }$

## C Additional Experimental Details and Results

## C.1 Experimental Setup and Design

All experiments were run on a machine with CPU: Intel i9 Chip, 32 GB of RAM, and macOS operating system. A single core was used for the experiments. Algorithms are implemented in Python.

**Graph generation.** For each configuration, we generated a random C-DAG over k clusters using an Erdos–Rényi skeleton with edge density 0.2, then expanded it to a variable-level DAG. A fraction ˝ $\rho _ { s }   \in   0 . 2 , 0 . 4 , 0 . 6 , 0 . 8$ of clusters were forced to be singletons (one variable); the remainder each contained b variables. Intra-cluster variable graphs were random DAGs with edge density 0.4 and an independent 20% edge-retention dropout $( p _ { \mathrm { k e e p } }   =   0 . 8 )$ . Inter-cluster latent confounders were added to 70% of adjacent cluster pairs $( \rho _ { L } = 0 . 7 )$ , each represented by a single latent variable with directed edges into both clusters; when a latent confounder was added between two clusters, each direct variable-level edge between them was independently dropped with probability 0.2. Intra-cluster latent confounders were also added, with the fraction of confounded adjacent variable pairs drawn uniformly per cluster. We evaluated $k \in 3 , 5 , 7 , 1 0$ , 15 clusters with $b \in 2 , 4 , 8 , 1 2$ , 16 variables per non-singleton cluster, yielding graphs ranging from a handful to a few dozen observed variables. Each configuration was repeated for $R = 5 0$ independent random seeds.

**Algorithm Implementation.** LC-CLOC uses Wilks’ Lambda independence test and FCI-then-cluster uses a Fisher-Z correlation test. FCI-then-cluster runs the standard FCI algorithm at the variable level and projects the resulting PAG to cluster-level marks. The clustering procedure is shown below.

**Definition C.1** (**Clustered PAG.**). Given a PAG, P over variables V, and a partition $\mathbf { C } =$ $\{ \mathbf { C } _ { 1 } , . . . , \mathbf { C } _ { n } \} \; o f \mathbf { V }$ , construct a graph $\mathcal { P } _ { \mathbf { C } }$ over C as follows.

• An edge between $\mathbf { C } _ { i }$ and $\mathbf { C } j$ exists in $\mathcal { P } _ { \mathbf { C } }$ if and only if there exist $V _ { i } \in \mathbf { C } _ { i }$ and $V _ { j } \in \mathbf { C } _ { j }$ such that $V _ { i }$ and $V _ { j }$ are adjacent in $\mathcal { P } .$

![](images/page_19_chart_0.jpg)

Figure 11: Stratified SHD Results

• For each ordered cluster pair $( \mathbf { C } _ { i } , \mathbf { C } _ { j } )$ , let $\mathcal { M } _ { i j }$ be the multiset of marks at the $\mathbf { C } _ { i } .$ -end collected over all inter-cluster variable edges $\mathring { V _ { i } } { - } V _ { j }$ with $V _ { i } \in \mathbf { C } _ { i } ,   V _ { j } \in \mathbf { C } _ { j }$ . The mark placed at $\mathbf { C } _ { i }$ on the cluster-level edge $\mathbf { C } _ { i } \mathbf { \overline { { \quad } } } \mathbf { C } _ { j }$ is resolved by priority as follows:

$\mathit { I f } \mathcal { M } _ { i j }$ contains both an arrowhead (→) and a tail (−), the mark is set to ◦. Otherwise the mark of highest priority is used, where arrowhead> tail $> \mathrm { ~  ~ O ~ } ,$

We note that the graphical object created by the procedure above, which we refer to as a clustered PAG, determined by the FCI-then-Cluster approach, is distinct from an αC-PAG. In particular, edges that should be variant in a cluster Markov equivalence class may be oriented in the clustered PAG, due to some feature of the distribution over variables.

## C.2 Additional Results

Figure 11 shows SHD results stratified for the data and oracle analyses, as well as across cluster counts, sample size, base variables per cluster, and percent of singleton clusters. Panel (c) shows clearly how for a given k clusters, as the percent of singleton clusters increases, the difference between the SHD of the two approaches decreases. The SHD remains constant for a given k even while the base number of variables per cluster increases, showing robustness with large clusters.

## C.3 Real-World Evaluation: Sachs Dataset

We evaluate LC-CLOC on the Sachs protein-signaling dataset [14], which contains measurements of 11 proteins and phospholipids in human cells and an expert-derived causal graph. We consider three partitions of the variables into 4, 6, and 8 clusters, corresponding to average cluster sizes of 2.75, 1.83, and 1.375 variables, respectively.

For each partition, we compare LC-CLOC with FCI-then-Cluster. We compute structural Hamming distance (SHD) relative to the clustered expert-derived reference graph, and report its component errors: false-positive and false-negative edges, wrong endpoint marks, unoriented marks, and misoriented marks. We additionally report the number of conditional independence (CI) tests and runtime in seconds.

As shown in Table 1, LC-CLOC and FCI-then-Cluster achieve identical SHD for all three partitions. However, the algorithms differ in their orientation errors. LC-CLOC produces no misoriented marks, but leaves more endpoint marks unoriented. In contrast, FCI-then-Cluster produces one misoriented mark in each partition.

These results are consistent with the more conservative orientation behavior of LC-CLOC: it avoids making certain orientation claims that FCI-then-Cluster makes incorrectly in this benchmark. Furthermore, LC-CLOC requires fewer CI tests (9–31 versus 63) and achieves lower runtime across all partitions, despite the small number of variables.

Table 1: Performance on the Sachs protein-signaling dataset. SHD is computed relative to the clustered expert-derived reference graph. FP and FN denote false-positive and false-negative edges; WM denotes wrong marks; UO and MO denote unoriented and misoriented marks, respectively.

<table><tr><td colspan="2">Partition</td><td rowspan="2"></td><td rowspan="2"></td><td colspan="5">Error components</td><td colspan="2">Efficiency</td></tr><tr><td>K Avg. size</td><td>Algorithm</td><td>SHD FP</td><td>FN</td><td>WM</td><td>UO</td><td>MO</td><td>CI tests</td><td>Time (s)</td></tr><tr><td rowspan="2">4</td><td>2.75</td><td>LC-CLOC</td><td>7</td><td>0</td><td>3</td><td>4</td><td>4</td><td>0</td><td>9</td><td>0.017</td></tr><tr><td rowspan="2"></td><td>FCI-then-Cluster</td><td>7</td><td>0</td><td>3</td><td>4</td><td>3</td><td>1</td><td>63</td><td>0.040</td></tr><tr><td>1.83</td><td>LC-CLOC</td><td>13</td><td>0</td><td>5</td><td>8</td><td>8</td><td>0</td><td>22</td><td>0.020</td></tr><tr><td rowspan="2">6 8</td><td></td><td>FCI-then-Cluster</td><td>13</td><td>0</td><td>5</td><td>8</td><td>7</td><td>1</td><td>63</td><td>0.037</td></tr><tr><td>1.375</td><td>LC-CLOC</td><td>16</td><td>0</td><td>8</td><td>8</td><td>8</td><td>0</td><td>31</td><td>0.026</td></tr><tr><td rowspan="2"></td><td rowspan="2"></td><td>FCI-then-Cluster</td><td>16</td><td>0</td><td>8</td><td>8</td><td>7</td><td>1</td><td>63</td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.039</td></tr></table>

## C.4 Sensitivity to Inadmissible Partitions

We evaluate the sensitivity of LC-CLOC to violations of the admissible partition assumption. We randomly generate acyclic directed mixed graphs (ADMGs) and construct partitions of their variables that induce directed cycles at the cluster level. We then assess the validity of edge orientations in the learned αC-PAG relative to the underlying variable-level ADMG.

We classify inferred directed edges between clusters as correct, incorrect, or undetermined. A directed edge X → Y is considered correct if at least one variable in X is an ancestor of a variable in Y, and no variable in Y is an ancestor of any variable in X. If ancestral relationships exist in both directions due to the cyclic partition, the orientation is classified as undetermined. Otherwise, the orientation is incorrect.

A bidirected edge X ↔ Y is considered correct if no variable in either cluster is an ancestor of any variable in the other cluster, and incorrect otherwise.

Because cluster Markov equivalence classes are not currently defined for partitions inducing directed cycles, the accuracy of unoriented edges in the learned αC-PAG cannot be directly assessed. We therefore restrict our evaluation to the validity of oriented edges.

Table 2 reports the average number of correct, incorrect, and undetermined directed edges, as well as correct and incorrect bidirected edges, across 25 randomly generated ADMGs per configuration.

Table 2: Sensitivity of LC-CLOC to inadmissible partitions. Results are average counts of inferred edge orientations over 25 randomly generated ADMGs per configuration. “Dir.” and “Bidir.” denote directed and bidirected edges, respectively.

<table><tr><td colspan="4">Graph configuration</td><td colspan="3">Directed edges</td><td colspan="2">Bidirected edges</td></tr><tr><td># Vars</td><td># Clusters</td><td>Density</td><td># Confounders</td><td>Correct</td><td>Undetermined</td><td>Incorrect</td><td>Correct</td><td>Incorrect</td></tr><tr><td>14</td><td>10</td><td>0.22</td><td>3</td><td>0.40</td><td>0.04</td><td>0.04</td><td>0.00</td><td>0.00</td></tr><tr><td>14</td><td>10</td><td>0.22</td><td>8</td><td>0.44</td><td>0.00</td><td>0.04</td><td>0.32</td><td>0.00</td></tr><tr><td>14</td><td>10</td><td>0.35</td><td>3</td><td>1.68</td><td>0.04</td><td>0.00</td><td>0.12</td><td>0.00</td></tr><tr><td>20</td><td>14</td><td>0.20</td><td>5</td><td>2.04</td><td>0.08</td><td>0.08</td><td>0.16</td><td>0.00</td></tr><tr><td>20</td><td>14</td><td>0.20</td><td>12</td><td>3.40</td><td>0.20</td><td>0.32</td><td>0.88</td><td>0.04</td></tr></table>

As shown in Table 2, LC-CLOC recovers valid orientations even when the partition induces a directed cycle. However, incorrect directed orientations occur in four of the five configurations, and an incorrect bidirected orientation occurs in the configuration with 20 variables and 12 confounders. The average number of correct directed orientations exceeds the number of incorrect orientations in every configuration. These results illustrate that violations of admissibility can invalidate orientation guarantees, although some inferred orientations remain correct.

## D Proofs

**Theorem 2.4.** [Soundness and completeness of d-separation in αC-DAGs with latent confounding.] In an αC-DAG $G _ { \mathbf { C } } ,$ , let $\{ \mathbf { X } , \mathbf { Z } , \mathbf { Y } \} \stackrel { \cdot } { \in } \mathbf { C }$ . X and Y are d-separated by Z in $G _ { \mathbf { C } } ,$ , if and only if for any ADMG, G, compatible with $G _ { \mathbf { C } }$ , X and Y are d-separated by Z in G.

Proof. First we prove the soundness of d-separation by showing that if X and Y are d-separated by Z in $G _ { \mathbf { C } } ,$ then, in any ADMG, $G ,$ compatible with $\dot { G _ { \mathbf { C } } , \mathbf { X } }$ and Y are d-separated by Z in G. We show by contradiction. Assume X and Y are d-separated by Z in $G _ { \mathbf { C } }$ but in some compatible ADMG, G, there exists a path p between a variable $X \in \mathbf { X }$ and $\dot { Y } \in \mathbf { Y }$ that is active when the set of variables contained in cluster $\mathbf { \nabla } \cdot \mathbf { Z }$ are conditioned on. By the preservation of paths and adjacencies, no connection is destroyed through clustering, so p in G is contained in a path p<sub>C</sub> of $G _ { \mathbf { C } }$ between clusters X and Y. Since X and Y are d-separated by Z in $G _ { \mathbf { C } }$ , pC is blocked, and X and Y are not adjacent. Therefore, by definition 2.3, there is at least one triplet of clusters in p<sub>C</sub> that indicates a block on the path. Let this triplet be $\langle \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } \rangle$ , and let its associated independence arc be $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ where $\mathbf { C } _ { m }$ is distinct from X and Y. Consider the subpath $p _ { i j }$ of p contained in the triplet $\langle \mathbf { C } _ { i } , \mathbf { \dot { C } } _ { m } , \mathbf { C } _ { j } \rangle$ in p<sub>C</sub>. Since p is active by assumption, every subpath of p is active, including $p _ { i j }$ . The triplet $\langle \mathbf { C } _ { i } , \mathbf { \hat { C } } _ { m } , \mathbf { C } _ { j } \rangle$ indicates a block on the path either if $1 )   \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ <sup>is</sup> a never connecting arc with no connection marks $\Phi \mathbf { C } _ { d }$ such that $\mathbf { C } _ { d } \in \mathbf { Z } , 2 )$ if $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a marginally-connecting arc where $\mathbf { C } _ { m } \in \mathbf { Z } , 3 )$ if $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a conditionally-connecting arc such that $\mathbf { C } _ { m } \notin \mathbf { Z }$ and with no connection mark $\Phi \mathbf { C } _ { d }$ such that $\dot { \mathbf { C } } _ { d } \notin \mathbf { Z }$ or 4) if there is a separation mark $\oslash _ { \mathbf { C } _ { x } } , \oslash _ { \mathbf { C } _ { \overline { { x } } } } , \: \mathbf { o r } \oslash _ { \mathbf { C } _ { \underline { { x } } } } \: \mathbf { o n } \: \mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ such that $\mathbf { C } _ { x }$ is on pC and $\mathbf { C } _ { m } \in \mathbf { Z }$ for $\textcircled{Z} { \bf c } _ { \overline { { x } } }$ and $\mathbf { C } _ { m } \notin \mathbf { Z }$ for $\textcircled{Z}  \mathbf { c } _ { \underline { { x } } } .$ Cases 1-3 follow from the Markov case. In case 4, definition B.1 states that if $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ <sup>is</sup> an always-connecting path, if $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a marginally-connecting arc such that $\mathbf { C } _ { m } \notin \mathbf { Z } ,$ or if $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a conditionally-connecting arc such that $\mathbf { \dot { C } } _ { m } \in \mathbf { Z } ,$ , then $p _ { i j }$ may be active, but since $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is marked with a separation mark, there must exist some sub-path $p _ { i x }$ of p from some $V _ { i } \in \mathbf { C } _ { i }$ to some $V _ { x } \in \mathbf { C } _ { x }$ such that $\mathbf { C } _ { x }$ is on p<sub>C</sub> that is inactive. Therefore, p must be inactive, there is a contradiction, and we conclude that if X and Y are d-separated by Z in $G _ { \mathbf { C } _ { 1 } }$ , then, in any ADMG, G, compatible with $G _ { \mathbf { C } }$ , X and $\mathbf { Y }$ are d-separated by Z in G.

Then, we prove the completeness of d-separation by showing that if X and Y are d-separated by Z in an ADMG G, then X and Y are d-separated by Z in a compatible αC-DAG $G _ { \mathbf { C } }$ . We prove by contradiction. Assume all paths from some $X \in \mathbf { \dot { X } }$ to some $\dot { Y } \in \mathbf { Y }$ are blocked by Z in some ADMG G, but X and Y are not d-separated by Z in $G _ { \mathbf { C } }$ , i.e. $( \mathbf { X } \not \perp \mathbf { Y } | \mathbf { Z } ) _ { G _ { \mathbf { C } } }$ . If all paths from any $X \in \mathbf { X }$ to any $Y \in \mathbf { Y }$ are inactive by Z, then by preservation of paths and adjacencies, X and Y are not adjacent in $G _ { \mathbf { C } }$ . No connections are destroyed through clustering so any p in G is contained in a path $p _ { \mathbf { C } }$ of $G _ { \mathbf { C } }$ between clusters X and Y. Because X ⊥̸ Y|Z in $G _ { \mathbf { C } }$ , by Definition 2.3, there must exist some path $p _ { \mathbf { C } }$ such that 1) for any triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { \dot { C } } _ { j } \rangle$ on $p _ { \mathbf { C } }$ , the independence arc $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ marking it must not be marked by a separation mark $\mathcal { D } \mathbf { c } _ { l }$ where $\mathbf { C } _ { k }$ is on $p _ { \mathbf { C } } , 2 )$ for all marginally-connecting arcs $\mathbf { C } _ { m } \notin \mathbf { Z } , 3 )$ for all conditionally connecting arcs $\mathbf { C } _ { m } \in \mathbf { Z } ,$ or $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is marked with a connection mark $\Phi \mathbf { C } _ { d }$ <sup>and</sup> $\mathbf { C } _ { d }$ or a true descendant is in Z, 4) for all never-connecting arcs, $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is marked by a connection mark $\Phi \mathbf { C } _ { d }$ <sup>and</sup> $\mathbf { C } _ { d }$ or a true descendant is in Z.

For all paths p from some $X \in \mathbf { X }$ to some $Y \in \mathbf { Y }$ in G to be blocked, there must exist at least one triplet $\langle \bar { V _ { i } } , V _ { m } , V _ { j } \rangle$ , contained either within 1 cluster $( \mathsf { i . e . } \; \langle V _ { i } , V _ { m } , V _ { j } \rangle \in \mathbf { C } _ { m } )$ or between $2 \; ( \mathbf { i . e . }$ $\langle V _ { i } , \widetilde { V _ { m } } \rangle \in \widetilde { \mathbf { C } _ { m } } , \widetilde { V _ { j } } \in \widetilde { \mathbf { C } } _ { j } \: { o r } \: V _ { i } \in \mathbf { C } _ { i } , \langle V _ { m } , V _ { j } \rangle \in \mathbf { C } _ { m } )$ or 3 clusters (i.e. $V _ { i } \in \mathbf { C } _ { i } , V _ { m } \in \mathbf { C } _ { m } , V _ { j } \in$ $\mathbf { C } _ { j } )$ on $p _ { \mathbf { C } }$ , that is blocked.

1. If the triplet is a non-collider, $V _ { i } \mathrel { \mathop { * \lnot } } \mathrel { \mathop { * } } V _ { m } \mathrel { \mathop { * \to } } V _ { j }$ , then $V _ { m }$ must be in Z, which implies that $\mathbf { C } _ { m } \in \mathbf { Z }$ . As there could be multiple paths through a cycle, the triplet over clusters, $\langle \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } \rangle$ could still be marked by any independence arc.

(a) If $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a marginally-connecting arc or never-connecting arc, because $\mathbf { C } _ { m } \in \mathbf { Z }$ there is a contradiction with the implications of $( \mathbf { X } \not \perp \mathbf { Y } | \mathbf { Z } ) _ { G _ { \mathbf { C } } }$

(b) If $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a conditionally-connecting arc or an always-connecting arc, then there must exist a different path, $p ^ { \prime } ,$ , over variables through the triplet from some some $V _ { i } ^ { \prime } \in \mathbf { C } _ { i }$ to $V _ { j } ^ { \prime } \in \mathbf { C } _ { j }$ through $\mathbf { C } _ { m }$ that is a collider path. Because $\mathbf { C } _ { m } \in \mathbf { Z }$ , either there is no $X \in \mathbf { X }$ or $Y \in \mathbf { Y }$ on $p ^ { \prime }$ or there must be another triplet, $V _ { q } , V _ { r } , V _ { w }$ , on $p ^ { \prime }$ that is blocked.

2. If the triplet is a collider, $V _ { i } \leftrightsquigarrow V _ { m } \longleftrightarrow V _ { j }$ , then $V _ { m }$ nor any of its descendants, $V _ { d }$ can be in Z, implying that $C _ { m } \notin \mathbf { Z }$ and $C _ { d } \notin \mathbf { Z }$ where $V _ { d } \in \mathbf { C } _ { d }$ and $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is marked with the connection mark $\Phi \mathbf { C } _ { d }$

(a) If $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a marginally-connecting arc or an always connecting arc, then there must exist a different path, $p ^ { \prime } ,$ over variables through the triplet from some some $V _ { i } ^ { \prime } \in \mathbf { C } _ { i } \; \mathrm { t o } \; V _ { j } ^ { \prime } \in \mathbf { C } _ { j }$ through $\mathbf { C } _ { m }$ that is a connecting path. Because $\mathbf { C } _ { m } \notin \mathbf { Z } ,$ either there is no $\vec { X \in \mathbf { X } }$ or $Y \in \mathbf { Y }$ on $p ^ { \prime }$ or there must be another triplet, $V _ { q } , V _ { r } , V _ { w }$ , on $p ^ { \prime }$ that is blocked.

(b) If $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ is a conditionally-connecting arc or a never-connecting arc, because $\mathbf { C } _ { m } \notin \mathbf { Z } ,$ and where there is a connection mark $\oplus _ { \mathbf { C } _ { d } } , \mathbf { C } _ { d } \notin \mathbf { Z }$ , there is a contradiction with the implications of $( \mathbf { X } \not \perp \mathbf { Y } | \mathbf { Z } ) _ { G _ { \mathbf { C } } }$

For any path $p ^ { \prime }$ with a blocked triplet $\langle V _ { q } , V _ { r } , V _ { w } \rangle$ , either one of the conditions above leading to a contradiction (case 1a or 2b) applies, or there is a contradiction because a separation mark must exist along the path p<sub>C</sub>. By definition B.1, the separation mark would be required because by assumption, all paths between any $X \in \mathbf { X }$ and $Y \in \mathbf { Y }$ are blocked by $\mathbf { Z }$ in G, so it is not possible for there to be a d-connecting path relative to Z in $G$ analogous to p<sub>C</sub> in $\mathbf { G } _ { C }$ . However, $p$ is a d-connecting path relative to Z analogous to $p _ { \mathbf { C } } ^ { \prime } = \langle \mathbf { C } _ { i } , . . . , \mathbf { C } _ { r } \rangle$ and $p ^ { \prime }$ is a d-connecting path relative to Z analogous to $p _ { \mathbf { C } } ^ { \prime \prime } = \langle \mathbf { C } _ { m } , . . . , \mathbf { C } _ { w } ^ { \tilde { } } \rangle$ , so by definition B.1, the criteria is met and a separation must be placed.

If X and Y are d-separated by Z in $G ,$ it is also possible that there is no path from any $X \in \mathbf { X }$ to some $Y \in \mathbf { Y }$ , and Z would equal the empty set. In this case, by preservation of adjacencies, for any triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } \rangle$ along $p _ { \mathbf { C } }$ , there must be some $V _ { i } \in \mathbf { C } _ { i } ^ { \cdot }$ adjacent to some $\dot { V _ { m } } \in \mathbf { C } _ { m }$ , and some $\dot { V } _ { m } ^ { \prime } \in \dot { \mathbf { C } _ { m } }$ adjacent to some $V _ { j } \in \mathbf { C } _ { j }$ Then, there must exist some such triplet where $V _ { m }$ is not adjacent to $\bar { V _ { m } ^ { \prime } }$ . If for all $V _ { m }$ and $V _ { m } ^ { \prime }$ in $C _ { m } ,   V _ { m }$ and $V _ { m } ^ { \prime }$ are not adjacent, then $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { m } , \mathbf { C } _ { j } }$ must be marked with a never-connecting arc in $G _ { \mathbf { C } }$ with no connection mark, and there would be a contradiction with the implications of $( \mathbf { \tilde { X } } \not \perp \mathbf { Y } | \mathbf { Z } ) _ { G _ { \mathbf { C } } } ^ { \mathbf { \tilde { } } }$ . Otherwise, because $\mathbf { X }$ and Y are d-separated by Z in $G ,$ there must exist some connecting subpaths of $p _ { \mathbf { C } } , \mathbf { C } _ { i } , . . . , \mathbf { C } _ { n }$ and $\mathbf { C } _ { i + 1 } , . . . , \mathbf { C } _ { n } + \bar { 1 }$ such that $\mathbf { C } _ { i } \perp     \perp \mathbf { C } _ { n + 1 }$ , which, by definition B.1, necessitates a separation mark and then there would be a contradiction with the implications of $( \mathbf { X } \not \perp \mathbf { Y } | \mathbf { Z } ) _ { G _ { \mathbf { C } } }$ □

**Remark 3.2.** In αC-DAGs, triplet ⟨X, Z, Y⟩ with an always-connecting arc forms a primitive inducing path.

Proof. This remark follows directly from definition 2.1.

We prove that the graph yielded by definition 3.3 is in fact ancestral and maximal by definitions 3.4 and 3.5, respectively.

Proof. By definition 3.4, the graphical output of definition 3.3 must not include any true directed cycles or any true almost directed cycles. Consider an αC-MAG $\mathcal { M } _ { G _ { \mathbf { C } } }$ corresponding to αC-DAG $\check { G } _ { \mathbf { C } } . \mathrm { ~ I f ~ } \check { \mathcal { M } _ { G _ { \mathbf { C } } } }$ contains a true directed cycle, then by definition 3.3, there must be a cycle in the corresponding αC-DAG. However, this is impossible by the assumption of an admissible partition for the αC-DAG. By definition 3.3, it is also impossible to have a true almost directed cycle because if there exists some pair of variables, A, B for which there exists an apparent directed path from A to B, but $\mathbf { A } \leftrightarrow \mathbf { B }$ are connected by a bidirected edge, there must be an independence arc on the path that is not marginally-connecting and/or there is a separation mark such that there is no true directed path, and then there is no true almost directed cycle. If there is a true directed path from A to B, there would be a violation of definition 3.3 as $\dot { \mathbf { A } \in A n ( \mathbf { B } ) }$ so it should be $\mathbf { A } \rightarrow \bar { \mathbf { B } }$ □

**Remark 3.6.** An αC-MAG cannot have an always-connecting arc on an unshielded triplets.

Proof. This remark follows directly from remark 3.2 and definition 3.3.

We introduce three additional remarks that will inform subsequent proofs.

**Remark D.1.** In an αC-DAG, marginally-connecting and always-connecting independence arcs always imply a non-collider structure in the corresponding αC-MAG.

Proof. We prove by contradiction. Consider an unshielded triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ such that $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ is a marginally-connecting, or always-connecting independence arc. We show that orienting the triple as $\mathbf { C } _ { i } \dot { * \to } \mathbf { C } _ { k } \dot { \longleftrightarrow } \mathbf { C } _ { j }$ necessarily leads to a contradiction. By the definitions of marginally-connecting and always-connecting independence arcs, we have $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } ^ { \cdot } | \mathbf { S } \setminus \mathbf { C } _ { k }$ , where S is a minimal separating set for $\dot { \mathbf { C } } _ { i }$ and $\mathbf { C } _ { j }$ . Assume that the structure over clusters forms a collider, $\mathbf { C } _ { i } \stackrel { } { * \longrightarrow } \mathbf { C } _ { k } \stackrel { \cdot } { \longleftrightarrow } \mathbf { C } _ { j } ^ { \cdot }$ There must exist at least one connecting path, $p$ between $\mathbf { C } _ { i }$ and $\mathbf { C } _ { j }$ through $\mathbf { C } _ { k }$ . Since the edge between $\mathbf { C } _ { i }$ and $\mathbf { C } _ { k }$ is assumed to have an arrowhead into $\mathbf { C } _ { k } ,$ there must be a pair of nodes $V _ { i } \in \mathbf { C } _ { i }$ and $V _ { k } \in \mathbf { C } _ { k }$ on p such that $V _ { i } \longleftrightarrow V _ { k }$ . By the admissibility of the partition and definition $3 . 3 ,$ a n edge of the form $\bar { V } _ { i ^ { \prime } } \leftarrow V _ { k ^ { \prime } }$ can not exist $\forall \mathbf { \check { \mathit { V } } } _ { i ^ { \prime } } \in \mathbf { C } _ { i } , V _ { k ^ { \prime } } \in \mathbf { \check { C } } _ { k }$ . To have a connecting path, there may be no collider on $p ,$ so every subsequent edge between $V _ { k } , V _ { k + 1 } \in \mathbf { C } _ { k }$ along the path $p$ must be of the form $V _ { k } \rightarrow \bar { V _ { k + 1 } }$ . Because $\mathbf { C } _ { k } \xleftarrow { } \mathbf { C } _ { j }$ , there must also exist some $V _ { j } \in \mathbf { \bar { C } } _ { j }$ and some $V _ { k } ^ { \prime } \in \mathbf { C } _ { k }$ such that $V _ { k } ^ { \prime } \leftarrow V _ { j }$ where $V _ { k } ^ { \prime }$ is on $p .$ Because of the assumption of the admissibility of the partition and by definition $\dot { 3 } . 3$ , there can be no edge $V ^ { \prime } k \rightarrow V _ { i }$ . Then there must exist a collider and there is a contradiction. Therefore, the triplet $\widetilde { \langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle }$ must be a non-collider. □

**Remark D.2.** In an $\alpha C \text { - } D A G ,$ a conditionally-connecting independence arc annotating triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ could imply either a collider or a non-collider structure in its corresponding αC-MAG whenever $| \hat { \mathbf { C } } _ { k } | > 1$ and always implies a collider structure when $| \mathbf { C } _ { k } | = 1$

Proof. Consider an unshielded triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ in an αC-DAG $G _ { \mathbf { C } }$ such that $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ is a conditionally-connecting independence arc. This implies that $\mathbf { C } _ { i } \perp \mathbf { C } _ { j } | \mathbf { S } \setminus \mathbf { C } _ { k } ; \mathbf { C } _ { i } \not \perp \widetilde { \mathbf { C } _ { j } | \mathbf { C } _ { k } } \cup \mathbf { S }$ where S is a minimal separating set for $\mathbf { C } _ { i }$ and $\mathbf { C } _ { j }$ then there must exist some collider path $p =$ $V _ { i } , . . . , V _ { k } , . . . , V _ { j }$ in the underlying ADMG G where $\acute { V } _ { i } \in \mathbf { C } _ { i } , V _ { k } \in \mathbf { C } _ { k }$ , and $V _ { j } \in \mathbf { C } _ { j } ,$ such that every non-endpoint node is a collider, and there can be no connecting paths from $\dot { \mathbf { C } } _ { i }$ to $\dot { \mathbf { C } } _ { j }$ through $\mathbf { C } _ { k }$

We first prove that when $| \mathbf { C } _ { k } | = 1$ , a conditionally-connecting arc implies a collider structure in the αC-MAG. If $| \mathbf { C } _ { k } | = \dot { 1 }$ , then there must exist some path, $\bar { p } = \langle V _ { i } , \bar { V _ { k } } , V _ { j } \rangle$ in $G$ where $V _ { i } \in \mathbf { C } _ { i } ,$ $V _ { k } \in \mathbf { C } _ { k }$ and $V _ { j } \in \mathbf { C } _ { j }$ in $G _ { \mathbf { C } }$ , such that every non-endpoint node is a collider for $\mathbf { C } _ { i } \not \perp \mathbf { C } _ { j } | \mathbf { C } _ { k } \cup \mathbf { S }$ to hold. Since $V _ { k }$ is the only non-endpoint node on $p ,$ it must be a collider. Because $V _ { k }$ is the only node in $\mathbf { C } _ { k }$ , if $V _ { k }$ were an ancestor of either $V _ { i }$ or $V _ { j }$ , then there would be a connecting path from $\mathbf { C } _ { i }$ to $\mathbf { C } _ { j }$ through $\mathbf { C } _ { k }$ and there would be a contradiction. Therefore, $V _ { k }$ is a definite non-ancestor of $V _ { i }$ and $\bar { V } _ { j }$ , and $\mathbf { C } _ { k }$ is a definite non-ancestor of $\mathbf { C } _ { i }$ and $\mathbf { C } _ { j }$ in the associated αC-MAG.

Next we show that when $| \mathbf { C } _ { k } | > 1$ , a conditionally-connecting arc could imply either a collider or non-collider structure in the corresponding $\alpha  C-MAC.If   |  C _k | > 1$ , then there must exist some path, $p   =   \langle V _ { i } , . . . , V _ { k _ { 1 } } , . . . , V _ { k _ { n } } , . . . , V _ { j } \rangle$ in $G$ where $V _ { i }   \in   \mathbf { C } _ { i } ,   \{ \widehat { V } _ { k _ { 1 } } , . . . , V _ { k _ { n } } \}   \subseteq   \mathbf { C } _ { k }$ and $V _ { j }   \in   \mathbf { C } _ { j }$ in $G _ { \mathbf { C } }$ , such that every non-endpoint node is a collider so that $\widetilde { \mathbf { C } _ { i } } \not \perp \mathbf { C } _ { j } \widetilde { | } \widetilde { \mathbf { C } } _ { k } \cup \S$ holds. Subpath $p ^ { \prime } = \langle V _ { k _ { 1 } } , . . . , V _ { k _ { 1 } } \rangle$ must then have all vertices connected with bidirected edges. The edges between $V _ { i }$ and $V _ { k _ { 1 } }$ and between $V _ { k _ { n } }$ and $V _ { j }$ would need to be oriented such that $V _ { k _ { 1 } } ^ { ^ - }$ and $V _ { k _ { \tau } }$ are colliders, which could be either through directed edges, or bidirected edges. If the edges between $V _ { i }$ and $V _ { k _ { 1 } }$ and between $V _ { k _ { n } }$ and $\bar { V _ { j } }$ were directed, they must be directed as $V _ { i }   \rightarrow   V _ { k _ { 1 } }$ and $V _ { k _ { n } }   \leftarrow   V _ { j }$ respectively, to preserve the collider path. In this case, edges in both the $\alpha  C-DAG$ and $\alpha \tilde{ C } - MA\tilde{ G }$ would be oriented as $\mathbf { C } _ { i } \to \mathbf { C } _ { k } \leftarrow \mathbf { \dot { C } } _ { j } ,$ creating a collider structure. However, if the edges on p between $V _ { i }$ and $V _ { k _ { 1 } }$ and between $V _ { k _ { n } }$ and $V _ { j }$ are bidirected, then there is a possibility of directed edges, between these or other variables in $\mathbf { C } _ { i }$ and $\mathbf { C } _ { k }$ , and $\mathbf { C } _ { k }$ and $\mathbf { C } _ { j }$ . If $\exists V _ { i ^ { \prime } } \in \mathbf { C } _ { i } , \exists \vec { V _ { k ^ { \prime } } } \in \mathbf { C } _ { k }$ such that $V _ { k ^ { \prime } } \in A n ( V _ { i ^ { \prime } } )$ or if $\exists V _ { j ^ { \prime } } \in \mathbf { C } _ { j } , \exists V _ { k ^ { \prime } } \in \mathbf { C } _ { k }$ such that $V _ { k ^ { \prime } } \in \mathring { A n ( { V _ { j ^ { \prime } } } ) }$ , then triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ could be oriented as a non-collider in the corresponding αC-MAG.

**Remark D.3.** In an αC-DAG, a never-connecting independence arc could imply either a collider or a non-collider structure in a corresponding αC-MAG.

Proof. Consider a triplet $\langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle$ such that $\mathcal { A } _ { \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } }$ is a never-connecting independence arc. This implies that $\mathbf { C } _ { i } \perp \dot { \mathbf { C } _ { j } } | \mathbf { S } \setminus \mathbf { C } _ { k } ; \ddot { \mathbf { C } } _ { i } \perp \mathbf { C } _ { j } | \mathbf { S } \cup \dot { \mathbf { C } _ { k } }$ , where S is a minimal separating set for $\mathbf { C } _ { i }$ and $\mathbf { C } _ { j }$ . Then either there is no path from any $\overline { { V _ { i } } } \in \mathbf { C } _ { i }$ to some $V _ { j } \in \mathbf { C } _ { j }$ through $\mathbf { C } _ { k }$ , or every such path p must include at least 4 nodes, $p = \vec { V _ { i } , . . . , V _ { k _ { 1 } } , V _ { k _ { 2 } } , . . . , V _ { j } }$ where $\vec { V _ { i } } \in \vec { \mathbf { C } _ { i } } , \vec { V _ { k _ { 1 } } } , \vec { V _ { k _ { 2 } } } , \in \vec { \mathbf { C } _ { k } }$ , and $\mathbf { \dot { \nabla } } V _ { j } \in \mathbf { C } _ { j }$ , such that there is at least one collider triplet that is not an inducing path and at least one non-collider triplet that is not an inducing path on p. Consider the latter case. Let p be a path of exactly 4 nodes $\langle V _ { i } , V _ { k _ { 1 } } , V _ { k _ { 2 } } , V _ { j } \rangle$ such that $V _ { i } \in \widetilde { \mathbf { C } _ { i } } , V _ { k _ { 1 } } , V _ { k _ { 2 } } , \in \mathbf { C } _ { k }$ and $V _ { j } \in \mathbf { C } _ { j }$ Either $V _ { k _ { 1 } }$ is a collider node and $V _ { k _ { 2 } }$ is a non-collider node or $V _ { k _ { 1 } }$ is a non-collider node and $\bar { V } _ { k _ { 2 } }$ is a collider node. In the first case, $V _ { i } \mathrel { \mathop { * \to } } V _ { k _ { 1 } } \mathrel { \mathop { \longleftrightarrow } } V _ { k _ { 2 } } \to V _ { j }$ or $V _ { i } \mathrel { \mathop : } \longrightarrow V _ { k _ { 1 } } \leftarrow V _ { k _ { 2 } } \longleftrightarrow V _ { j }$ In the second case, $V _ { i } \ast \hookrightarrow V _ { k _ { 1 } } \to V _ { k _ { 2 } } \longleftrightarrow V _ { j }$ or $V _ { i } \xleftarrow { } \bar { V _ { k _ { 1 } } } \xleftarrow { } \bar { V _ { k _ { 2 } } } \xleftarrow { } V _ { j }$ . Then $\langle \bar { \mathbf { C } _ { i } } , \mathbf { C } _ { k } , \bar { \mathbf { C } _ { j } } \rangle$ may be either a collider or a non-collider. Adding any additional node, $V _ { k _ { i } + 1 }$ , to p creates additional collider and/or non-collider nodes, but still allows for collider and non-collider structures over clusters. Now consider where there is no path from any $V _ { i } \in \mathbf { C } _ { i }$ to some $V _ { j } \in \mathbf { C } _ { j }$ through $\mathbf { C } _ { k }$ . Then the direction of any edge $V _ { i } \ast \multimap V _ { k }$ or $\bar { V _ { k } ^ { \prime } } \mathop { * \multimap * } V _ { j }$ can be in any direction such that $\bar { \langle \mathbf { C } _ { i } , \mathbf { C } _ { k } , \mathbf { C } _ { j } \rangle }$ may be either a collider or a non-collider. □

**Remark 4.1.** If all clusters contain more than one variable, it is not possible to learn any orientations.

Proof. The proof follow from remarks D.1, D.2, D.3. Because marginally-connecting and alwaysconnecting independence arcs are always non-colliders, and non-colliders can be oriented many ways, and because conditionally-connecting and never-connecting arcs could be oriented as either colliders or non-colliders, knowing the independence arc for a triplet does not provide sufficient information to orient any edges if the clusters have more than one variable. □

**Theorem 3.8.** Two $\alpha C - MAGs   \mathcal{M}_{1},   \mathcal{M}_{2}$ (with the same partition C of the same set of variables V) are cluster Markov equivalent iff they share the same adjacencies, independence arcs on unshielded and discriminated manipulated unshielded triplets, and separation and connection marks.

Proof. Adjacencies inform for which pairs of clusters there is no separating set. If an adjacency exists in $\mathcal { M } _ { 1 }$ but not $\mathcal { M } _ { 2 }$ then there is an m-separation in $\mathcal { M } _ { 2 }$ not in $\mathcal { M } _ { 1 }$ . If all adjacencies are shared, then the same pairs of variables in the two graphs do not have a separating set.

It follows naturally from the definition of d-separation, which extends to αC-MAGs, that the same independence arcs on unshielded triplets including the same separation and connection marks, are required for paths (common between the two graphs given the same adjacencies) comprised of these triplets to share the same status of being connecting or blocked. Regarding shielded triplets, if a component manipulated unshielded triplet, $\langle \mathbf { X } , \mathbf { Z } , \vec { \mathbf { Y } } \rangle ^ { - \mathbf { X } \mathbf { Y } }$ is discriminated, then there exists some pair of clusters, A, B for which their marginal and conditional independence or dependence would change depending on the independence arc $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } ^ { - \mathbf { X } \mathbf { Y } } }$ . These cases are described and the proofs are shown below for the independence arc determination rules 4-15.

If one of these cases (described in independence arc determination rules 4-15) does not apply for $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } ^ { - \mathbf { X } \mathbf { Y } } }$ , then all d-separations in the graph will be the same regardless of the independence arc annotating the manipulated unshielded triplet. Given the shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ in isolation, no independence arcs can be determined for the manipulated unshielded triplets as all clusters are always dependent on each other. If there is an additional variable W such that Y and W are adjacent and X, Z and W are not, then not all triplets in the graph are shielded, potentially allowing for an independence arc to be determined. However, $\mathrm { i f ~ 1 ) } \; \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ are both marginallyconnecting, 2) $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ are both conditionally connecting, $\stackrel { \cdot } { \mathrm { o r } } 3 )   \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } }$ ,W is always connecting or never-connecting, then the paths $p _ { 1 }   =   \langle \mathbf { X } , \mathbf { \dot { Y } } , \mathbf { W } \rangle$ and $p _ { 2 }   =   \langle \mathbf { X } , \mathbf { \hat { Z } } , \mathbf { Y } , \mathbf { W } \rangle$ will always be blocked or open under the same conditions (with the given conditioning set) regardless of the independence arc of $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$ Then, $\langle \mathbf { X } , \mathbf { \hat { Z } } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { \hat { Y } } }$ can have any independence arc and the d-separations in the graph won’t change. In all cases, whether or not cluster Y blocks the path determines if X and Z (and any upstream clusters on the path) are connected to W (and any downstream clusters on the path).

The other context where a manipulated unshielded triplet may be discriminated is in the context of a discriminating path, where a similar logic applies.

For the proof of soundness of LC-CLOC, first we prove the soundness and completeness of the independence arc determination rules and the soundness of the edge orientation rules. The proof for the soundness of LC-CLOC follows.

The independence arc determination rules are sound and complete for independence arc assignment. The soundness for rules $\mathcal { A } \mathcal { R } _ { 1 } , \mathcal { A } \mathcal { R } _ { 2 }$ , and $\mathcal { A R } _ { 3 }$ follow directly from definition 2.1. Proofs for the soundness of the remaining independence arc determination rules follow.

Consider a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ and manipulated unshielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$ . In isolation, no independence arc can be assigned to $\langle \mathbf { \dot { X } } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X Y } }$ as the information flow through the manipulated unshielded triplet cannot be isolated from edge $\mathbf { X }   \mathbf { \smile }   \mathbf { V }$ . Therefore, to determine an arc for a manipulated unshielded triplet, at least one more node must be connected to the corresponding shielded triplet. Call this node W such that W is adjacent to Y, $\mathbf { Y }   \circ   -   \circ   \mathbf { W }$ and W is not adjacent to X. With this structure, there are two paths between X and W. Let $p _ { 1 }   =   \langle \mathbf { X } , \mathbf { Y } , \mathbf { W } \rangle$ and let $p _ { 2 } = \langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } , \mathbf { W } \rangle$

$\mathcal { A } \mathcal { R } _ { 4 } ;$ For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W }   \circ   \neg   \circ   \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, if $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, $\mathbf { Z } \notin \widetilde { { S e p S e t } } ( \mathbf { X } , \mathbf { W } )$ , X $\not \perp \check { \mathbf { W } } | \mathbf { Y } \cup$ $\widehat { { S e p S e t } ( \mathbf { X } , \mathbf { W } ) }$ , and X $\dot { \mathbb { { { M } } } } \mathbf { { W } } | \mathbf { { Z } } , \mathbf { { Y } } \; \widetilde { \cup } \; { S e p S e t } ( \widehat { \mathbf { { X } } } , \widehat { \mathbf { { W } } } )$ , then draw an always-connecting arc for $\langle \hat { \mathbf { X } , \mathbf { Z } , \hat { \mathbf { Y } } } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

Proof. If $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either marginallyconnecting or never-connecting. If $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting or never-connecting, then $p _ { 1 }$ is blocked conditional on Y. On $p _ { 2 } ,$ triplet $\langle \mathbf { Z } , \mathbf { Y } , \mathbf { \bar { W } } \rangle$ is active when conditioning on Y. Then, if $\mathbf { X } \not \perp \mathbf { W } | \mathbf { Y }$ and $\mathbf { X } \not \perp \mathbf { W } | \mathbf { Y } , \mathbf { Z } ,$ then there must be a connecting path and a collider path from $\mathbf { X }$ to Y through Z, and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be always-connecting. □

$\mathcal { A R } _ { 5 } ;$ For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W }   \mathbb { \mathbb { \mathbb { \mathbb { O } } } }   \mathbb { \mathbb { \mathbb { O } } }   \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, if $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, $\mathbf { Z } \notin \widetilde { { S e p S e t } } ( \mathbf { X } , \mathbf { W } )$ , and $\mathbf{X} \not\perp \mathbf{W} | \mathbf{Z} \cup$ $\widetilde { { S e p S e t } } ( \mathbf { X } , \mathbf { W } )$ , then draw a conditionally-connecting arc for $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

Proof. If $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either marginallyconnecting or never-connecting. If $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting or never-connecting, then $p _ { 1 }$ is blocked conditional on Y. On $p _ { 2 } ,$ triplet $\langle \mathbf { Z } , \mathbf { \bar { Y } } , \mathbf { \bar { W } } \rangle$ is active when conditioning on Y. Then, $if   \mathbf{X} \not\perp \mathbf{W} | \mathbf{Z}$ there must be a collider path (and no connecting path) from X to Y through Z and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be conditionally-connecting. □

$\mathcal { A } \mathcal { R } _ { 6 } ;$ For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W }   \circ   \neg   \circ   \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, $\operatorname { i f } \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, and $\mathbf { Z } \in \widetilde { { S e p S e t } } ( \mathbf { X } , \mathbf { W } )$ , then draw a marginally-connecting arc for $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

Proof. $\operatorname { I f } \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either marginallyconnecting or never-connecting. If $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting or never-connecting, then $p _ { 1 }$ is blocked conditional on Y. On $p _ { 2 } ,$ , triplet $\langle \mathbf { Z } , \mathbf { Y } , \mathbf { W } \rangle$ is active when conditioning on Y. Then, if $\mathbf { X } \not \perp \mathbf { W } | \mathbf { Y }$ and $\mathbf { X } \perp     \perp \mathbf { W } | \mathbf { Y } , \mathbf { Z } ,$ , then there must be a connecting path (and no collider path) from X to Y through Z and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be marginally-connecting. □

$\mathcal { A } \mathcal { R } _ { 7 } ;$ For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W }   \mathbb { \mathbb { \mathbb { \mathbb { O } } } }   \mathbb { \mathbb { \mathbb { O } } }   \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, if $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then draw a never-connecting arc for any unmarked $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \dot { \mathbf { X Y } } }$

Proof. $\operatorname { I f } \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either marginallyconnecting or never-connecting. If $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting or never-connecting, then $p _ { 1 }$ is blocked conditional on Y. On $p _ { 2 }$ , triplet $\langle \mathbf { Z } , \mathbf { Y } , \mathbf { \bar { W } } \rangle$ is active when conditioning on Y. Then, if $\mathbf { X } \perp   \mathbf { W } | \mathbf { Y }$ and $\mathbf { X } \perp     \perp \mathbf { W } | \mathbf { Y } , \mathbf { Z } ,$ then there must be no connecting path and no collider path from X to Y through Z and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be never-connecting. □

$\mathcal { A R } _ { 8 }$ : For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W } \circ - \circ \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, $\mathrm { i f } \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, $\mathbf { Z } ^ { ^ { \mathbf { C } } } \notin \dot { \mathit { S e p S e t } } ( \mathbf { X } , \mathbf { W } ) , \; \mathbf { X } .$ ⊥̸ $\mathbf { \hat { W } } | S e p S e t ( \mathbf { X } , \mathbf { \widehat { W } } ) \setminus Y$ , and $\mathbf { X } \not \models \mathbf { W } | \mathbf { Z } \cup \tilde { { S e p S e t } } ( \mathbf { X } , \mathbf { \hat { W } } ) \setminus Y$ , then draw an always-connecting arc for $\langle \hat { \mathbf { X } , \mathbf { Z } , \hat { \mathbf { Y } } } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

Proof. $\operatorname { I f } \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either conditionallyconnecting or never-connecting. If $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting or never-connecting, then $p _ { 1 }$ is blocked with no conditioning set. On $p _ { 2 } ,$ triplet $\langle \mathbf { Z } , \mathbf { \dot { Y } } , \mathbf { W } \rangle$ is active with no conditioning set. Then, $\operatorname { i f } \mathbf { X } \not \perp \mathbf { W }$ and $\mathbf { X } \not \perp \mathbf { W } | \mathbf { Z } ,$ there must be a connecting and a collider path from X to Y through Z and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be always-connecting. □

$\mathcal { A } \mathcal { R } _ { 9 } ;$ For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W }   \circ   \neg   \circ   \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, if $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } }$ ,W is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, $\mathbf { Z } \notin \widetilde { { S e p S e t } } ( \mathbf { \hat { X } } , \mathbf { W } )$ , and $\mathbf { X } \not \perp \mathbf { \check { W } } | \mathbf { Z } \cup$ $S e p S e t ( \mathbf { X } , \mathbf { Y } )$ , then draw a conditionally-connecting arc for $\dot { \langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X Y } } }$

Proof. If $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either conditionallyconnecting or never-connecting. I $\operatorname { f } \mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting or never-connecting, then $p _ { 1 }$ is blocked with no conditioning set. On $p _ { 2 } ,$ triplet $\langle \mathbf { Z } , \mathbf { \dot { Y } } , \mathbf { W } \rangle$ is active with no conditioning set. Then, if $\mathbf { : X \perp W }$ and $\mathbf { X } \not \perp \mathbf { W } | \mathbf { Z } ,$ , there must be a collider path and no connecting path from X to Y through Z and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be conditionally-connecting. □

$\mathcal { A R } _ { 1 0 } ;$ For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W }   \mathbb { \mathbb { \mathbb { \mathbb { O } } } }   \mathbb { \mathbb { \mathbb { O } } }   \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, if $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, and $\mathbf { Z } \dot { \in } \dot { { S e p S e t } } ( \mathbf { X } , \mathbf { W } )$ , then draw a marginally-connecting arc for $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle ^ { - \mathbf { X } \mathbf { Y } }$

Proof. If $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either conditionallyconnecting or never-connecting. $\operatorname { I f } \mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting or never-connecting, then $p _ { 1 }$ is blocked with no conditioning set. On $p _ { 2 } ,$ triplet $\langle \mathbf { Z } , \mathbf { \dot { Y } } , \mathbf { W } \rangle$ is active with no conditioning set. Then, if X ⊥̸ W and $\mathbf { X } \perp   \mathbf { W } | \widetilde { \mathbf { Z } , }$ there must be a connecting and no collider path from X to Y through Z and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be marginally-connecting. □

$\mathcal { A R } _ { 1 1 } ;$ For a shielded triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle$ with $\mathbf { W }   \mathbb { \mathbb { \mathbb { \mathbb { O } } } }   \mathbb { \mathbb { \mathbb { O } } }   \mathbf { Y }$ and where $\{ \mathbf { X } , \mathbf { Z } \}$ and W are not adjacent, $\operatorname* { i f } \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then draw a never-connecting arc for any unmarked $\langle \mathbf { X } , \mathbf { Z } , \mathbf { \tilde { Y } } \rangle ^ { - \mathbf { \tilde { X Y } } }$

Proof. $\operatorname { I f } \mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is not, then $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is either conditionallyconnecting or never-connecting. If $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ is conditionally-connecting or never-connecting, then $p _ { 1 }$ is blocked with no conditioning set. On $p _ { 2 } ,$ triplet $\langle \mathbf { Z } , \mathbf { \dot { Y } } , \mathbf { W } \rangle$ is active with no conditioning set. Then, if X ⊥ W and $\mathbf { X } \perp   \mathbf { W } | \mathbf { Z } ,$ there must be no connecting and no collider path from X to Y through Z and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ must be never-connecting. □

$\mathcal { A R } _ { 1 2 } \mathrm { : ~ I f ~ } p   =   \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V where Q is the set of all nodes between X and $\dot { \mathbf { V } } , \mathrm { i f }   \mathbf { X }   \not \perp   \mathbf { Y } | \mathbf { Q }$ and $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \widetilde { \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } } }$ is always-connecting.

Proof. If $p = \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V, then conditioning on all nodes Q between X and V on p blocks all paths $\langle \mathbf { X } , \mathbf { Q } _ { i } , \widetilde { \mathbf { Y } \rangle }  \forall \mathbf { Q } _ { i } \: \in \: \mathbf { Q }$ and opens path $\langle \mathbf { \check { X } } , . . . , \mathbf { W } , \mathbf { V } \rangle$ . If $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q }$ and $\mathbf{X}  业  \mathbf{Y} \bar{\mid} \mathbf{Q}, \mathbf{V}$ , then there must be a connecting path and a collider path from W to Y through V and $\mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } }$ must be always-connecting. □

$\mathcal { A R } _ { 1 3 } \mathrm { : ~ I f ~ } p   =   \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V where Q is the set of all nodes between X and $\dot{\mathbf{V}},  if   \dot{\mathbf{X}} \perp \dot{\mathbf{Y}} | \dot{\mathbf{Q}}$ and $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \widetilde { \mathcal { A } } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } }$ is marginally-connecting.

Proof. $\mathrm { I f } \; p = \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V, then conditioning on all nodes Q between X and V on p blocks all paths $\langle \mathbf { X } , \mathbf { Q } _ { i } , \mathbf { \tilde { Y } } \rangle \forall \mathbf { Q } _ { i }   \in   \mathbf { Q }$ and opens path $\langle \mathbf { \tilde { X } } , . . . , \mathbf { W } , \mathbf { V } \rangle$ . If $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q }$ and $\mathbf { X } \perp \bar { \mathbf { Y } } | \mathbf { Q } , \mathbf { V }$ , then there must be a connecting path and no collider path from W to Y through V and $\mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } }$ −**WY** must be marginally-connecting. □

$\mathcal { A R } _ { 1 4 } { : } \mathrm { \bf ~ I f ~ } p   =   \langle { \bf X } , . . . , { \bf W } , { \bf V } , { \bf Y } \rangle$ is a discriminating path for V where $\mathbf { Q }$ is the set of all nodes between X and V, if X ⊥ Y|Q and $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \widetilde { \mathcal { A } } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } }$ −**WY** is conditionally-connecting.

Proof. $\mathrm { I f } \; p = \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V, then conditioning on all nodes $\mathbf { Q }$ between X and V on p blocks all paths $\langle \mathbf { X } , \mathbf { Q } _ { i } , \mathbf { \widetilde { Y } } \rangle \forall \mathbf { Q } _ { i } \in \mathbf { Q }$ and opens path $\langle \mathbf { \check { X } } , . . . , \mathbf { W } , \mathbf { V } \rangle$ . If $\mathbf { X } \perp   \mathbf { Y } | \mathbf { Q }$ and $\mathbf { X } \not \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V }$ , then there must be no connecting path and a collider path from W to Y through V and $\mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } }$ must be conditionally-connecting. □

$\mathcal { A R } _ { 1 5 } \mathrm { : ~ I f ~ } p   =   \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V where $\mathbf { Q }$ is the set of all nodes between X and V, if X ⊥ Y|Q and $\mathbf { X } \perp \mathbf { Y } | \mathbf { Q } , \mathbf { V } , \mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } }$ is never-connecting.

Proof. $\mathrm { I f } \; p = \langle \mathbf { X } , . . . , \mathbf { W } , \mathbf { V } , \mathbf { Y } \rangle$ is a discriminating path for V, then conditioning on all nodes Q between X and V on p blocks all paths $\langle \mathbf { X } , \mathbf { Q } _ { i } , \mathbf { \widetilde { Y } } \rangle \forall \mathbf { Q } _ { i } \in \mathbf { Q }$ and opens path $\langle \mathbf { \tilde { X } } , . . . , \mathbf { W } , \mathbf { V } \rangle$ . If $\mathbf { X } \perp   \mathbf { Y } | \mathbf { Q }$ and $\mathbf { X } \perp \mathbf { Y } \bar { | } \mathbf { Q } , \mathbf { V }$ , then there must be no connecting path and no collider path from W to Y through V and $\mathcal { A } _ { \mathbf { W } , \mathbf { V } , \mathbf { Y } ^ { - \mathbf { W } \mathbf { Y } } }$ must be never-connecting. □

We then prove that when none of the independence arc determination rules applies, it is not possible to determine the independence arc for the manipulated unshielded triplet.

Proof. There are three component manipulated unshielded triplets in a shielded triplet. In isolation, it is impossible to determine the arcs for the shielded triplet. However, with at least one additional node connected to the structure, we can leverage a path over four or more nodes to determine the arc in some cases. Consider a shielded triplet $\mathbf { \tilde { \langle } X , \hat { Z } , Y \rangle }$ with W adjacent to Y and not adjacent to $\mathbf { Z } \mathrm { ~ o r ~ } \mathbf { X } .$ Let $p _ { 1 }   =   \langle \mathbf { X } , \mathbf { Y } , \mathbf { W } \rangle$ and let $p _ { 2 }   \stackrel { \cdot } { = }   \langle \mathbf { X } , \vec { \mathbf { Z } } , \mathbf { Y } , \mathbf { W } \rangle$ If $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ is never-connecting, then, whether $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is marginally-connecting, conditionally-connecting, or never-connecting, p<sub>2</sub> will always be inactive. Therefore $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ cannot be determined. If $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ are conditionally-connecting, then to isolate $\dot { p } _ { 2 } , \mathbf { Y }$ should not be conditioned on so that $p _ { 1 }$ is inactive, but then $p _ { 2 }$ will also be blocked. If $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ are marginally-connecting, then to isolate $p _ { 2 } , \mathbf { Y }$ needs to be conditioned on to block $p _ { 1 }$ , but then $p _ { 2 }$ will also be blocked. Whether $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is marginally-connecting, conditionally-connecting, or never-connecting, $p _ { 2 }$ will always be inactive. Therefore $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } ^ { - \mathbf { X } \mathbf { Y } } }$ cannot be determined.

The discriminating path follows a structure corresponding to $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ being marginally-connecting and $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ being conditionally-connecting. With this structure, $\mathcal { A } _ { \mathbf { Z } , \mathbf { X } , \mathbf { Y } ^ { - \mathbf { Z Y } } }$ can be determined. If $\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { W } }$ (or any analogous triplets on the discriminating path) is not conditionally-connecting, or $\mathcal { A } _ { \mathbf { Z } , \mathbf { Y } , \mathbf { W } }$ (or any analogous triplets on the discriminating path) is not marginally-connecting, then $\mathcal { A } _ { \mathbf { Z } , \mathbf { X } , \mathbf { Y } ^ { - \mathbf { Z } \mathbf { Y } } }$ cannot be determined.

$\mathcal { A } _ { \mathbf { X } , \mathbf { Y } , \mathbf { Z } ^ { - \mathbf { Z } \mathbf { X } } }$ can never be determined in this context because there is no simple path between $\mathbf { X }$ and Z beyond the shielded triplet. □

Next we show the proof for the soundness of each orientation rule.

$\mathcal { R } _ { 0 } ;$ For a triplet $\langle \mathbf { X } , \mathbf { Z } , \mathbf { Y } \rangle , \mathrm { i f } \mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is conditionally-connecting, and $| \mathbf { Z } | = 1$ , then orient the triplet as $\mathbf { X } \stackrel { \cdot } { \longleftrightarrow } \mathbf { Z } \stackrel { \cdot } { \longleftrightarrow } \mathbf { Y }$

Proof. The proof follows directly from remark D.2.

$\mathcal { R } _ { 1 }$ : If $\mathbf { X } \longleftrightarrow \mathbf { Z } \circ - * \mathbf { Y } ,$ , X and $\mathbf { Y }$ are not adjacent, and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is marginally-connecting or always-connecting, then orient the triplet as $\mathbf { X } \stackrel { \cdot } { \longleftrightarrow } \mathbf { Z } \rightarrow \mathbf { Y }$

Proof. The proof follows directly from remark D.1.

$\mathcal { R } _ { 2 } \colon \mathrm { I f } \; \mathbf { X } \to \mathbf { Z } \ast \mapsto \mathbf { Y } \; \mathrm { o r } \; \mathbf { X } \ast \mapsto \mathbf { Z } \to \mathbf { Y } \; \mathrm { a n d } \; \mathbf { X } \ast \mathrm { - \circ Y } , \mathrm { t h e n \; o r i e n t } \; \mathbf { X } \ast \mathrm { - \circ Y } \; \mathrm { a s } \; \mathbf { X } \ast \mapsto \mathbf { Y } .$

Proof. The soundness of the rule comes from observing that if $\mathbf { X } \longleftrightarrow \mathbf { Y } ,$ a cycle or almost-directed cycle over clusters would be induced violating the properties of $\alpha  C-MAGs$ and $\alpha  C-PAGs,$ and violating the admissible partition criteria for the underlying αC-DAG. □

$\mathcal { R } _ { 3 } \colon \mathrm { I f } \; \mathbf { X } \ast \longrightarrow \mathbf { Z } \longleftrightarrow \mathbf { Y } ,   \mathbf { X } \ast \neg \circ \mathbf { W } \circ \neg \ast \mathbf { Y } ,$ X and Y are not adjacent, $\mathbf { W } \mathbin { \ast \neg \circ } \mathbf { Z } ,$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { W } , \mathbf { Y } }$ is marginally-connecting, then orient $\mathbf { W } \ast \neg \circ \mathbf { Z }$ as $\mathbf { W } \longleftrightarrow \mathbf { Z }$

Proof. The soundness of the rule comes from observing that if $\mathbf { W } \longleftrightarrow \mathbf { Z } .$ , then by two applications of rule $\stackrel { \cdot } { 2 } , \mathbf { Y } \ast \rightarrow \mathbf { W } , \mathbf { X } \ast \rightarrow \mathbf { W }$ , there would be a collider at W. Since $\mathcal { A } _ { \mathbf { X } , \mathbf { W } , \mathbf { Y } }$ is marginally-connecting, there is a contradiction by remark D.1. □

$\mathcal { R } _ { 4 } \mathbf { : } \operatorname { I f } \mathbf { X } \circ \neg \circ \mathbf { Z } \circ \neg \circ \mathbf { Y }$ and $\mathbf { X } \longleftrightarrow \mathbf { Y }$ and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ −**XY** is marginally-connecting or always-connecting, and orient $\mathbf { X } \circ \neg \circ \mathbf { Z } \; \mathrm { a s } \; \mathbf { X } \longleftrightarrow \mathbf { Z } .$

Proof. $\operatorname { I f } \mathbf { X }   { \multimap } \mathbf { Z }$ were oriented as $\mathbf { X } \rightarrow \mathbf { Z } ,$ then, due to the independence arc, X must be an ancestor of $\bar { \bf Y }$ and there would be a contradiction. Therefore, it must be that $\mathbf { X } \longleftrightarrow \mathbf { Z }$ □

$\mathcal { R } _ { 5 } ;$ If $\mathbf { X } * \neg * \mathbf { Z } * \neg * \mathbf { Y } , \mathbf { Z } - \mathbf { W }$ , X and W are not adjacent, Y and W are not adjacent, and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ is never-connecting or conditionally-connecting with connection mark ⊕D such that $\mathbf { W } \in \mathcal { D }$ , then orient $\mathbf { Z } - \mathbf { W }$ as $\mathbf { Z } \rightarrow \mathbf { W }$

Proof. The soundness of the rule comes from the definition of a connection mark, $\oplus _ { \mathcal { D } } ,$ where any cluster $\mathbf { W } \in \mathcal { D }$ must be a descendant of a collider, such that $\mathbf { Z } \rightarrow \mathbf { W }$ □

$\mathcal { R } _ { 6 } \colon \mathrm { I f } \; \mathbf { X } \to \mathbf { Z } \to \mathbf { Y } , \mathbf { X } \circ \longrightarrow \mathbf { Y }$ , and $\mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } ^ { - \mathbf { X } \mathbf { Y } } }$ is marginally-connecting or always-connecting, orient $\mathbf { X } \circ   \longrightarrow$ Y as $\mathbf { X } \rightarrow \mathbf { Y }$

Proof. $\operatorname { I f } \mathcal { A } _ { \mathbf { X } , \mathbf { Z } , \mathbf { Y } }$ −**XY** is marginally-connecting or always-connecting, then X is a true ancestor of Y, so if $\mathbf { X } \stackrel { \sim } { \longrightarrow } \mathbf { Y }$ were oriented as $\mathbf { X } \leftrightarrow \mathbf { Y }$ there would be a contradiction. □

$\mathcal { R } _ { 7 } \mathrm { : } \mathrm { \bf ~ I f } \mathrm { \bf ~ X } \circ \mathrm { \longrightarrow } \mathrm { \bf ~ Y } ,   p = \langle \mathrm { \bf X } , \mathrm { \bf Z } , \mathrm { \bf W } , . . . \mathrm { \bf Y } \rangle$ is an uncovered partially directed path from X to Y such that Y and Z are not adjacent, and $\mathcal { A } _ { \mathbf { Z } , \mathbf { X } , \mathbf { Y } }$ is marginally-connecting, orient $\mathbf { X } \circ \longrightarrow \mathbf { Y } \; \mathrm { a s } \; \mathbf { X } \rightarrow \mathbf { Y }$

Proof. By definition of an uncovered possibly directed path, there can be no collider along path $p .$ Then either the path is directed from X to Y such that $\mathbf { X } \; \in \; A n ( \mathbf { Y } )$ and so $\mathbf { X } \rightarrow \mathbf { \hat { Y } }$ , or $\mathbf { \bar { X } } \notin A n ( \mathbf { Y } )$ and there is an arrowhead into $\mathbf { X } \; \mathrm { s o } \; \mathbf { X } \rightarrow \mathbf { Y }$ to avoid a collider that would contradict the independence arc. □

$\mathcal { R } _ { 8 } ;$ Suppose $\mathbf { X } \circ \longrightarrow \mathbf { Y } , \mathbf { Z } \rightarrow \mathbf { Y } \leftarrow \mathbf { W } , p _ { 1 }$ is an uncovered possibly directed path from X to $\mathbf { Z } ,$ and p<sub>2</sub> is an uncovered possibly directed path from X to W. Let V be the vertex adjacent to X on p<sub>1</sub> (V could be Z) and T be the vertex adjacent to X on $p _ { 2 }$ (T could be W). If V and Z (T and W) are distinct, let $\mathcal { A } _ { \mathbf { V } , \mathbf { Z } , \mathbf { Y } } \left( \mathcal { A } _ { \mathbf { T } , \mathbf { W } , \mathbf { Y } } \right)$ be marginally-connecting with no separation mark subscripted by a variable on p<sub>1</sub> (p<sub>2</sub>). If V and T are distinct and not adjacent, and A<sub>T</sub>,X,Y and $\mathcal { A } _ { \mathbf { V } , \mathbf { X } , \mathbf { Y } }$ are marginally-connecting or always-connecting, then orient $\mathbf { X }   \dot { \bigcirc } \longrightarrow \mathbf { Y }$ as $\mathbf { X } \rightarrow \mathbf { \hat { Y } }$

Proof. If the edges between either V and X or T and X are oriented with arrowheads into X, then there would be a collider structure that would contradict the marginally- or always-connecting arc of $\mathcal { A } _ { \mathbf { T } , \mathbf { X } , \mathbf { Y } } \; \mathbf { o r } \; \mathcal { A } _ { \mathbf { V } , \mathbf { X } , \mathbf { Y } }$ . If neither edge is into X, then X is a definite ancestor of $\dot { \textbf { Y } } ,$ so $\mathbf { X } \rightarrow \bar { \mathbf { Y } }$ □

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: Claims are detailed in contributions section 1, which points to sections of each contribution.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: Discussed in Section 6 (Conclusions)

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

Justification: Proofs are found in Appendix D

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

Justification: All experimental details included in Section 5 and Appendix C.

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

## Answer: [No]

Justification: Code will be made available if accepted, to preserve anonymity during review. Guidelines:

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

Justification: All experimental details included in Section 5 and Appendix C.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: See results figures in Section 5 and Appendix C.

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

Justification: See Appendix C.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: Code of ethics reviewed and research conforms.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The positive societal impact is discussed throughout the paper. We believe there is no negative societal impact of the work as it does not pose any surveillance, privacy, security risks etc.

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

Justification: The contribution does not pose such risks.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: All relevant work is cited throughout the paper.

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

Answer: [N/A]

Justification: No new assets are released.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: No human subjects research was conducted.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: No human subjects research was conducted.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: LLMs are not part of the research or methods of this work.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.