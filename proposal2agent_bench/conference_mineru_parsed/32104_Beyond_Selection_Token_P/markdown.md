# Beyond Selection: Token Parameterization for Extreme Visual Token Compression

**Rui Zhong Yu Li Zheyu Yan**∗ **Cheng Zhuo** Zhejiang University {rzhong,li.yu,zyan2,czhuo}@zju.edu.cn

## Abstract

Visual-token compression is effective for improving the efficiency of visionlanguage models, but under extreme compression budgets, token pruning can break visual grounding while learned resamplers increase parameter count, attention cost, and training complexity. We revisit compression through a **token parameterization** lens, separating (i) basis transformation and structured truncation (retained subspace/compressibility) from (ii) coordinate organization (optimization and cross-modal alignment). This view yields two coupled objectives, compressibility and learnability, which we formalize as unified functionals. Guided by these objectives, we design Braco†, a lightweight four-step coder that combines transform-basis truncation, input-independent basis-coordinate embeddings, budget-dependent orthogonal re-parameterization, and learned spatial residual tokens from lightweight pooling. Experiments show that Braco forms the favorable empirical accuracy-efficiency frontier under 23×–64× compression and remains competitive at 144×, reaching 95.2% accuracy while reducing pre-fill FLOPs by 84.2%–86.7% relative to the uncompressed upper bound. Against prior methods, Braco matches or improves accuracy while achieving up to a ∼36% end-to-end speedup and using 16.6×/78.8× lower compressor latency/FLOPs.

## 1 Introduction

Vision–language models (VLMs) encode images as visual-token sequences, enabling strong multi-modal reasoning [Bai et al., 2025, GLM-V Team et al., 2025, Wu et al., 2024, Zhu et al., 2025] but incurring costs linear in token count. Although many systems use hundreds or thousands of image tokens, deployment settings such as mobile inference, low-latency interactive agents, and long-context multimodal reasoning may allow only dozens. In this regime, naive token reduction often degrades grounding and compositional understanding, creating a sharp efficiency–fidelity trade-off.

Prior work therefore compresses visual tokens before or within the LLM. The most straightforward method is token selection: pruning unimportant patches or merging redundant ones [Rao et al., 2021, Liang et al., 2022, Bolya et al., 2023, Alvar et al., 2025]. These methods offer strong performance– latency trade-offs at moderate compression with low overhead. Under extreme compression, they become brittle by dropping rare but critical regions. Unstable importance proxies such as raw attention [Jain and Wallace, 2019] further weaken this strategy at high compression ratios [Alvar et al., 2025, Wen et al., 2025, Zhang et al., 2025a]. Learned resampling mitigates this brittleness by distilling dense grids into fixed latent tokens through attention bottlenecks such as Perceiver-style cross-attention and query-driven interfaces [Jaegle et al., 2021, Alayrac et al., 2022, Li et al., 2023a, Zhang et al., 2025b, Li et al., 2025b,a]. This accuracy often comes with extra attention computation or parameters inside the compression module, as well as staged training and careful multimodal alignment [Alayrac et al., 2022, Li et al., 2023a]; Figure 1 contrasts these failure modes.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">∗Corresponding author: zyan2@zju.edu.cn.†Code: [https://github.com/zrrraa/Braco](https://github.com/zrrraa/Braco).</span></small>

![](images/page_1_image_0.jpg)

Figure 1: Overview. Token selection can miss rare evidence and learned resampling can be costly; Braco instead parameterizes the visual token field by choosing a basis/subspace for compressibility, organizing coordinates for learnability, and adding a lightweight residual branch. The right plot summarizes the empirical accuracy–efficiency frontier. Acc. is benchmark accuracy normalized by the uncompressed interface, and Eff. is the average of FLOPs- and latency-efficiency ratios.

Taken together, performance at extreme compression ratios is limited by two constraints. The retained subspace must concentrate task-relevant information (compressibility), and the retained co-ordinates must induce a tractable alignment problem (learnability). These observations motivate a basic question: under extreme token budgets, is performance mainly a matter of selecting tokens more carefully, or of choosing a better parameterization for the visual token field?

We address this question by treating extreme vision-token compression as a **token parameterization** problem. Under this view, we build Braco (Backbone–residual + basis + **co**ordinate), a deployable coder with four components. **(1) Basis choice:** we re-express the spatial token field in an orthonormal transform basis to concentrate task-relevant information into a compact coefficient set, then apply structured truncation under a fixed budget. **(2) Position embedding:** because transform coefficients lose explicit spatial identity, we inject an input-independent basis-coordinate embedding on the transform lattice to provide consistent indexing cues for downstream multimodal fusion. **(3) Coordinate organization:** within the same retained subspace, we optionally apply an orthogonal re-parameterization that trades statistical conditioning against geometric compatibility, since downstream optimization is not invariant to token-axis rotations [Salimans and Kingma, 2016]. **(4) Residual connection:** finally, we add a small set of learned spatial residual tokens via lightweight sparse pooling to recover localized details beyond the low-pass backbone. This yields a factorized compressed interface: a compact transform-domain backbone, coordinate identity for alignment, and sparse spatial residuals for local cues beyond the low-pass subspace.

In summary, we make the following contributions:

• We introduce a token-parameterization view of extreme visual-token compression. Rather than treating compression as token selection alone, we separate basis transformation and structured truncation, which determine the retained subspace, from coordinate organization, which affects optimization and cross-modal alignment.

• We formalize this view through unified compressibility and learnability diagnostics. These objectives quantify how well a structured subspace preserves task-relevant information and how coordinate choices within the same subspace affect conditioning and downstream alignment.

• We compensate for transform truncation with basis-coordinate embeddings and spatial residuals. We restore stable token identity in the transform lattice using an inputindependent basis-coordinate embedding, and we compensate for information lost under low-pass truncation using a lightweight sparse pooling module that learns a small set of spatial residual tokens.

• We design a lightweight, deployable four-step coder. Guided by the analysis, we design Braco, which combines transform-basis truncation, basis-coordinate embeddings, subspace-preserving re-parameterization, and a small spatial residual budget to recover localized details.

Experiments show that Braco realizes a strong empirical accuracy–efficiency frontier under extreme budgets (Figure 1). At matched budgets, it gives the leading aggregate Acc.–cost trade-off at 25/16/9 tokens; under 36×–64× compression, it matches a competitive prior while running ∼36% faster. At 16 tokens, its compressor has 16.6× lower latency and 78.8× fewer FLOPs than that prior compressor. Relative to the 576-token Vanilla upper bound, Braco preserves 95.2% Acc. at 23× and 93.2–94.0% Acc. at 36×–64× while reducing prefill FLOPs to 1.15–1.37T; on larger inputs, it retains 90.8% Acc. at 182× versus 68.9% for a comparable prior. These results show that extreme compression needs a compact, alignable visual coordinate system, not just fewer tokens.

## 2 Related Work

**Token compression in VLMs.** Most VLM efficiency methods shorten the visual sequence produced by the vision encoder. One line prunes or reorganizes patch tokens using learned importance signals [Rao et al., 2021, Liang et al., 2022, Alvar et al., 2025, Shang et al., 2025], and another merges redundant tokens at inference [Bolya et al., 2023]. These methods are cheap and effective at moderate compression, but brittle at very small budgets because a low-scoring token can still contain task-critical evidence; attention-style importance proxies can also be unstable under aggressive pruning [Jain and Wallace, 2019, Wen et al., 2025, Zhang et al., 2025a]. Learned interfaces instead form compact latent tokens through Perceiver-style resamplers, query modules, or stronger projectors [Jaegle et al., 2021, Alayrac et al., 2022, Li et al., 2023a, Zhang et al., 2025b, Ryoo et al., 2021]. Recent extreme-budget learned-interface methods add query-conditioned aggregation, elastic latent queries, or stronger projectors [Li et al., 2025a, Hu et al., 2024, Li et al., 2025b]. They achieve strong accuracy, but add attention-style computation and alignment complexity to the compression interface. Braco instead emphasizes a fixed, lightweight visual interface whose cost can be measured independently of downstream prompting.

**Transform-domain compression.** Transform coding applies structured orthonormal bases so that signal energy concentrates before coefficient selection [Ahmed et al., 1974, Wallace, 1991, Mallat, 1989]. In VLMs, transform-domain methods such as Fourier-VLM apply a 2D-DCT, truncate high-frequency coefficients, and reconstruct a coarser spatial grid by inverse DCT before flattening to fewer tokens [Wang et al., 2025, Feng et al., 2024]. Under extreme budgets, however, the retained representation is not only a signal code but also the visual interface that the LLM must align to. Braco therefore studies the compressed interface along two axes: compressibility, determined by basis choice and structured truncation, and learnability, determined by coordinate organization within the retained subspace. This view further motivates basis-coordinate embeddings for stable token identity and a small spatial residual budget for sparse local evidence.

## 3 Methodology

In this section, we present our token coder and its data path in Figure 2. We first introduce our token parameterization, then formalize a unified view that separates compressibility (basis + structured truncation) from learnability (coordinate organization), and specialize these functionals to our design space. Finally, we instantiate a deployable coder under a strict budget by combining a structured DCT backbone with basis-coordinate embeddings and a lightweight spatial residual module.

## 3.1 Token parameterization

Let a vision encoder $f _ { \mathrm { v i s } }$ produce patch tokens for an image $I ,$

$$
\mathbf { X } = f _ { \operatorname { v i s } } ( I ) \in \mathbb { R } ^ { L \times D _ { v } } , \qquad L = N ^ { 2 } ,\tag{1}
$$

where $N \times N$ is the patch-grid resolution, $L$ is the number of visual tokens, and $D _ { v }$ is the token dimension. Let $[ L ] \triangleq \{ 1 , \ldots , L \} , \langle \mathbf { A } , \mathbf { B } \rangle _ { F } \triangleq \operatorname { t r } ( \mathbf { A } ^ { \top } \mathbf { B } )$ , and let OffDiag(·) zero diagonal entries.

![](images/page_3_image_0.jpg)

Figure 2: Our four-step token coder. Starting from an $N \times N$ visual-token grid, Braco transforms tokens into an orthonormal basis, keeps a fixed $C \times C$ low-frequency block, adds basis-coordinate embeddings, optionally changes coordinates within the same retained subspace, and appends learned spatial residual tokens pooled in parallel from the original grid.

A token coder outputs $\mathbf { Z }   =   g ( \mathbf { X } )   \in   \mathbb { R } ^ { K \times D _ { v } }$ before the projector, where K is the token budget. Braco parameterizes g by three choices. First, an orthonormal basis $\mathbf { B } \in \mathbb { R } ^ { N \times N }$ with $\mathbf { B } ^ { \top } \mathbf { B } = \mathbf { I } _ { N }$ induces $\mathbf { U _ { B } } = \mathbf { B } \otimes \tilde { \mathbf { B } } \xleftarrow { \mathbf { v } } \mathbb { R } ^ { L \times L }$ and re-expresses the token lattice as $\mathbf { Y } = \mathbf { U _ { B } } \mathbf { X }$ . Second, a fixed structured index set $\mathcal { S } \subseteq [ L ]$ with $| \mathcal { S } | = K$ keeps K transform coordinates through the row-selection matrix $\mathbf { P } _ { S }$ , giving $\bar { \mathbf { Z } } = \dot { \mathbf { P } _ { \mathcal { S } } } \mathbf { \dot { Y } }$ . Third, an orthogonal matrix $\mathbf { A } \in \mathbb { R } ^ { K \times K }$ may reorganize the retained coordinates:

$$
\boxed { \mathbf { Z } = \mathbf { A } \mathbf { P } _ { \mathcal { S } } \mathbf { U } _ { \mathbf { B } } \mathbf { X } . }\tag{2}
$$

Here (B, S) determines which subspace is retained, while A changes only the coordinates inside that subspace. Varying (B, S) tests information preservation, while varying A with $( \mathbf { B } , \mathcal { S } )$ fixed tests optimization and alignment. With this parameterization in place, we next define objectives that assess (1) how much task-relevant information is preserved under a structured retention rule, and (2) how well the resulting coordinates support downstream optimization.

## 3.2 Token compression objectives

We characterize token compression through two complementary objectives: compressibility, the task-relevant information retained by a small structured set, and learnability, the ease of mapping compressed tokens into the LLM input space.

**Compressibility.** For a dataset D, define the token-axis second moment $\mathbf { M } \: = \: \mathbb { E } _ { I _ { i } \sim \mathcal { D } } [ \mathbf { X } _ { i } \mathbf { X } _ { i } ^ { \top } ]$ where $\mathbf { X } _ { i } = f _ { \mathrm { v i s } } ( I _ { i } )$ is the visual-token grid of sample $I _ { i }$ . The energy retained by a basis–truncation pair is

$$
\mathcal { E } ( \mathbf { B } ; \mathcal { S } ) = \frac { \operatorname { t r } \bigl ( \mathbf { P } _ { \mathcal { S } } \mathbf { U } _ { \mathbf { B } } \mathbf { M } \mathbf { U } _ { \mathbf { B } } ^ { \top } \mathbf { P } _ { \mathcal { S } } ^ { \top } \bigr ) } { \operatorname { t r } ( \mathbf { M } ) } .\tag{3}
$$

Here $\mathrm { t r } ( \mathbf { M } )$ is the total expected token energy; Appendix A derives this normalized-trace form. Because energy may be task-irrelevant and low-energy directions may matter, we also define a readability score $\widehat { \mathcal { R } } ( \mathbf { B } ; \mathcal { S } )   \in   [ 0 , 1 ]$ as the fraction of a downstream task direction retained by the same subspace. Let

$$
\mathcal { U } ( \mathbf { B } , \mathcal { S } ) \triangleq \{ \mathbf { U } _ { \mathbf { B } } ^ { \top } \mathbf { P } _ { \mathcal { S } } ^ { \top } \mathbf { Q } : \mathbf { Q } \in \mathbb { R } ^ { K \times D _ { v } } \}\tag{4}
$$

be the token fields representable from the retained coordinates, and let $\mathbf { \Pi _ { B , \mathcal { S } } }$ be the M-orthogonal projector onto this subspace. We model the downstream task locally by a linear target $f ^ { \star } ( \bar { \mathbf { X } } )   =$ $\langle \mathbf { \check { W } } ^ { \star } , \mathbf { X } \rangle$ , where $\mathbf { W } ^ { \star }   \stackrel { \mathbf { r } } { \in }   \mathbb { R } ^ { L \times D _ { v } }$ is the task direction and $\| \cdot \| _ { \mathbf { M } }$ denotes the corresponding Mweighted norm. We use

$$
\mathcal { R } ( \mathbf { B } ; \mathcal { S } ) = \frac { \mathbb { E } \| \mathbf { \Pi } _ { \mathbf { B } , \mathcal { S } } \mathbf { W } ^ { \star } \| _ { \mathbf { M } } ^ { 2 } } { \mathbb { E } \| \mathbf { W } ^ { \star } \| _ { \mathbf { M } } ^ { 2 } } ,\tag{5}
$$

with the full construction in Appendix B. The main compressibility diagnostic is

$$
\boxed { \mathcal { C } ( \mathbf { B } ; \mathcal { S } ) = \lambda \mathcal { E } ( \mathbf { B } ; \mathcal { S } ) + ( 1 - \lambda ) \mathcal { R } ( \mathbf { B } ; \mathcal { S } ) . }\tag{6}
$$

where $\lambda \in [ 0 , 1 ]$ trades off energy retention and task-direction retention. Thus basis choice controls whether a fixed, deployable truncation rule keeps a useful subspace.

**Learnability.** Once $( \mathbf { B } , \mathcal { S } )$ is fixed, every orthogonal A in (2) preserves the same information, but downstream optimization is not invariant to token-axis rotations [Salimans and Kingma, 2016]. Let $\bar { \bf Z }   =   { \bf P } _ { \mathcal { S } } { \bf U } _ { \bf B } \hat { \bf X }$ and $\mathbf { G } ( \mathbf { A } )   =   \mathbb { E } [ ( \mathbf { A } \bar { \mathbf { Z } } ) ( \mathbf { A } \bar { \mathbf { Z } } ) ^ { \top } ]   =   \mathbf { A } \bar { \mathbf { G } } \mathbf { A } ^ { \top }$ , where $\bar { \mathbf { G } }   =   \mathbb { E } [ \bar { \mathbf { Z } } \bar { \mathbf { Z } } ^ { \top } ] \stackrel { \mathcal { C } } { \in } \mathbb { R } ^ { K \times K }$ is the Gram matrix before coordinate organization. We score A by a statistical-conditioning penalty

$$
\begin{array} { l } { \mathcal { L } _ { \operatorname { s t } } ( \mathbf { A } ) = \| \operatorname { O f f D i a g } ( \mathbf { G } ( \mathbf { A } ) ) \| _ { F } ^ { 2 } + \gamma \big \| { \operatorname { d i a g } } ( \mathbf { G } ( \mathbf { A } ) ) - \frac { \operatorname { t r } ( \bar { \mathbf { G } } ) } { K } \mathbf { 1 } \big \| _ { 2 } ^ { 2 } , } \\ \end{array}\tag{7}
$$

where $\gamma > 0$ is a fixed weight, $\textbf { 1 } \in \mathbb { R } ^ { K }$ is the all-ones vector, and $\mathrm { d i a g } ( \cdot )$ extracts diagonal entries. Appendix C gives the expanded Gram-transform view and term interpretation. We also use a geometric penalty

$$
\mathcal { L } _ { \operatorname { g e o } } ( \mathbf { A } ) = 1 - \frac { 1 } { K } \langle \mathbf { A } , \mathbf { A } _ { 0 } \rangle _ { F } = \frac { 1 } { 2 K } \| \mathbf { A } - \mathbf { A } _ { 0 } \| _ { F } ^ { 2 } ,\tag{8}
$$

where $\mathbf { A } _ { 0 } \in \mathbb { R } ^ { K \times K }$ is a preferred orthogonal structured organization and $\langle \mathbf { A } , \mathbf { A } _ { 0 } \rangle _ { F } = \operatorname { t r } ( \mathbf { A } ^ { \top } \mathbf { A } _ { 0 } )$ The combined objective is

$$
\boxed { \mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { A } ; K ) = \frac { 1 } { K ^ { 2 } } \mathcal { L } _ { \operatorname { s t } } ( \mathbf { A } ) + \beta \mathcal { L } _ { \operatorname { g e o } } ( \mathbf { A } ) . }\tag{9}
$$

Appendix D justifies the budget normalization, and $\beta ~ > ~ 0$ controls the trade-off with geometric compatibility. Applying this objective to coefficient coordinates and inverse-DCT coarse-grid coordinates gives a budget-dependent comparison. Let I keep coefficient coordinates and let $\mathbf { U } _ { C } \; \in \; \mathbb { R } ^ { K _ { b } \stackrel { \smile } { \times } K _ { b } }$ be the inverse-DCT coarse-grid organization for the retained $C \times C$ backbone, where $K _ { b } = C ^ { 2 }$ . With $\Delta _ { \operatorname { s t } } = \mathcal { L } _ { \operatorname { s t } } ( \mathbf { U } _ { C } ) - \mathcal { L } _ { \operatorname { s t } } ( \mathbf { I } )$ and $\rho _ { C } = 1 - K _ { b } ^ { - 1 } \langle \mathbf { I } , \mathbf { U } _ { C } \rangle _ { F } ,$

$$
\mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { U } _ { C } ; K _ { b } ) - \mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { I } ; K _ { b } ) = \Delta _ { \operatorname { s t } } / K _ { b } ^ { 2 } - \beta \rho _ { C } .\tag{10}
$$

Thus coefficient coordinates are favored when statistical conditioning dominates at very small $K _ { b } ,$ while the coarse grid becomes preferable once geometric compatibility dominates; Appendix H gives the threshold conditions and random-rotation comparison.

## 3.3 Specializing the functionals to our design space

We now specialize the objectives to choose (B, S, A) and motivate the embedding and residual components.

**Basis and structured truncation.** Step 1 in Figure 2 uses a deployable $C   \times   C$ low-frequency block $\mathcal { S } _ { C }$ in a separable transform lattice, where C is the retained frequency cut-off per axis and $\dot { K _ { b } } = C ^ { 2 }$ is the backbone token count. This is a standard rule in transform coding and frequency-domain neural operators [Wallace, 1991, dos Santos et al., 2020, Qin et al., 2021]. Among spatial, DCT, Haar, and random orthonormal bases under this same rule [Ahmed et al., 1974, Wallace, 1991, Mallat, 1989, Stewart, 1980], DCT gives the most favorable empirical combination of energy concentration, task readability, and implementation simplicity in our diagnostics, so Braco sets $\mathbf { B } = \mathbf { D } _ { N }$ , where ${ \bf D } _ { N }$ is the $\dot { N \times N }$ orthonormal cosine basis; Appendices E and F give the full comparison.

**Position embeddings.** A structured basis change can improve compressibility but removes explicit spatial identity: after DCT, each retained token is a global coefficient and token order no longer directly encodes locality. Braco restores stable indexing cues by adding the Step 2 input-independent embedding on the retained transform coordinate $( u , v )$ ; the exact formula is in Appendix G.

**Coordinate organization.** For Step 3, with $( { \bf B } , { \mathcal S } ) \; = \; ( { \bf D } _ { N } , { \mathcal S } _ { C } )$ fixed, Braco compares three information-equivalent organizations: coefficient tokens (vanilla), a coarse spatial grid obtained by inverse DCT (idct), and a random orthogonal rotation (randrot). The learnability surrogate and experiments agree on a budget-dependent rule: use coefficient coordinates for very small backbones and switch to the coarse-grid organization once the backbone is large enough. In our implementation, vanilla is used when $\widetilde { K _ { b } } = \widetilde { C ^ { 2 } } < 1 6$ , and idct when $K _ { b } \geq 1 6$ (Appendix H).

**Spatial residual tokens.** Step 4 in Figure 2 adds a spatial residual branch: the structured backbone carries the compressible global component, but low-pass truncation can still drop localized evidence. Braco therefore allocates a residual budget in the spatial domain, where sparse highfrequency details are naturally concentrated. The reason is that a spatially sparse residual is diffuse in an incoherent transform basis: for a residual $\mathbf { r } \in \mathbb { R } ^ { L }$ with at most s nonzero spatial entries and an orthonormal transform U with coherence $\mu   =   \sqrt { L } \operatorname * { m a x } _ { i , j } | U _ { i j } |$ , the best m transform coefficients satisfy

$$
\operatorname* { m a x } _ { | \Omega | = m } \: \| ( \mathbf { U } \mathbf { r } ) _ { \Omega } \| _ { 2 } ^ { 2 } \leq \frac { m \mu ^ { 2 } s } { L } \| \mathbf { r } \| _ { 2 } ^ { 2 } .\tag{11}
$$

Here $\Omega \subseteq [ L ]$ indexes the selected transform coordinates. When $m \mu ^ { 2 } s \ll L ,$ transform truncation retains little of this localized evidence, motivating Braco’s spatial residual branch; Appendix I gives the derivation.

## 3.4 The overall framework

We summarize our token coder (Figure 2) and instantiate g under a strict token budget. It combines (1) a structured transform-domain backbone, (2) input-independent basis-coordinate embeddings, (3) a budget-dependent orthogonal coordinate organization within the retained subspace, and (4) a lightweight spatial residual module. The total budget is split into a structured backbone and learned residual tokens,

$$
K = K _ { b } + K _ { r } , \qquad K _ { b } = C ^ { 2 } , \qquad K _ { r } = S .\tag{12}
$$

where $K _ { b }$ is the backbone budget, $K _ { r }$ is the residual-token budget, and S is the number of residual tokens. Braco applies a 2D DCT to the $N \times N$ visual-token lattice, keeps the $C \times C$ low-frequency block, adds basis-coordinate embeddings, and applies the budget-dependent coordinate organization above to obtain $\mathbf { Z } _ { b }   \in   \mathbb { R } ^ { C ^ { 2 } \times D _ { v } }$ . In parallel, a lightweight TokenLearner-style scorer produces S sparsemax weight maps over the original spatial grid [Ryoo et al., 2021, Martins and Astudillo, 2016]; each residual token is a weighted sum of spatial tokens,

$$
\mathbf { z } _ { r } ^ { ( s ) } = ( \mathbf { w } ^ { ( s ) } ) ^ { \top } \mathbf { X } , \qquad \mathbf { Z } _ { r } = [ \mathbf { z } _ { r } ^ { ( 1 ) } ; \ldots ; \mathbf { z } _ { r } ^ { ( S ) } ] .\tag{13}
$$

where $\mathbf { w } ^ { ( s ) }$ is the s-th sparsemax weight vector over the L spatial locations, $s   \in   [ S ]$ , and $\mathbf { z } _ { r } ^ { ( s ) }$ is the corresponding residual token. The final compressed visual interface is $\mathbf { Z } = [ \mathbf { Z } _ { b } ; \dot { \mathbf { Z } } _ { r } ]$ , normalized and projected into the LLM hidden size. Residual-pooling and projection details are in Appendix I.2. Budget instantiations are in Appendix J.2; stage costs are in Appendix J.3; training details are in Appendix J.5.

## 4 Experiments

We evaluate Braco in two stages. First, basis and coordinate diagnostics test whether a tiny structured interface retains readable information and remains learnable, guiding basis selection and coordinate organization. Second, end-to-end comparisons under matched token budgets test the resulting empirical accuracy–efficiency frontier, with compressor costs, larger-input studies, and ablations validating the same design choices. Full protocols and additional diagnostics are in Appendix J.

## 4.1 Compressibility under basis choice and structured truncation

Under an input-independent, deployable truncation rule, we test whether basis choice determines how much task evidence survives at tiny token budgets. Before multimodal training, we measure two properties of the retained coordinates: generic token-field energy and linearly readable semantic directions. We report energy retention $E ( K )$ , the empirical counterpart of $\dot { \mathcal { E } } ( \mathbf { B } ; \mathcal { S } )$ in Equation (3) at budget K, comparing spatial, DCT, Haar, random orthonormal, and KLT-oracle bases under structured truncation and magnitude truncation; KLT serves as a fitted oracle reference for this diagnostic. DCT/Haar retain far more energy than spatial or random bases (Figure 3a), e.g., ≈ 0.51 vs. ≈ 0.04 at K=32 and ≈ 0.57 vs. ≈ 0.08 at K=64; the gap largely disappears under magnitude truncation (Figure 3b), showing that the fixed deployable ordering matters. Separately, the CelebA [Liu et al., 2015] probes in Figures 4b and 4c measure task-readability under structured truncation: using frozen patch tokens and the same linear-probe setup, DCT reaches 91.6% vs. 89.8% for spatial at $K { = } 1$ and 92.5% vs. 90.9% at K=4. Together with the maps, protocol details, and full probe curves in Figure 4a and Appendix J.1, these diagnostics identify basis choice as an important lever for making a fixed tiny interface informative.

![](images/page_5_chart_13.jpg)

(a) Structured truncation

![](images/page_5_chart_15.jpg)

![](images/page_5_chart_16.jpg)

(b) Magnitude truncation

(c) Development loss

Figure 3: Compression vs. optimization probes. (a–b) Orthonormal basis choice controls energy retention under deployable structured truncation and oracle magnitude truncation. KLT is an oracle upper bound fitted to the diagnostic token second moment. (c) With an identical retained subspace, coordinate organization can still change optimization behavior.

Table 1: Main results under matched visual-token budgets. We report eight benchmark scores, Acc. (↑; the mean score normalized by the 576-token Vanilla model), and single-image full-pipeline prefill FLOPs/latency (↓). QueCC is omitted at 25 tokens because its native grid does not support a 5 × 5 output on the fixed 24 × 24 visual-token lattice. Braco is on the leading empirical Acc.–cost frontier at 25/16/9 tokens and remains within 0.2 Acc. of QueCC at 4 tokens with lower cost.

<table><tr><td>Method</td><td colspan="7">FLOPs Acc. Lat. GQA MMBEN MMBCN MMEAll POPEF1 SQA VQA-T MMVet</td></tr><tr><td></td><td></td><td></td><td>Upper Bound, 576 Tokens</td><td></td><td>(1×)</td><td></td><td></td><td>(%)</td><td>(T)</td><td>(ms)</td></tr><tr><td>Vanilla 62.9 65.5 60.7</td><td colspan="10">32.8 1785 69.7 58.0 100.0 85.7</td></tr><tr><td></td><td>25 Retained Tokens (23×)</td><td></td><td>1515</td><td>58.5</td><td>68.7</td><td>50.4</td><td>20.2</td><td>80.2</td><td>8.67 1.37 44.10</td><td>67.25</td></tr><tr><td>PruMerge (ICCV25) 49.8</td><td colspan="10">55.8 47.0</td></tr><tr><td>DivPrune (CVPR25)</td><td>54.0</td><td>59.8</td><td>50.8 1510</td><td>75.2</td><td>68.5</td><td>49.5</td><td>26.0</td><td>87.0</td><td>1.40</td><td>41.00</td></tr><tr><td>MQT-LLaVA (NIPS24)</td><td>57.1</td><td>53.1 61.4</td><td>1689</td><td>79.9</td><td>69.4</td><td>50.2</td><td>27.7</td><td>91.3</td><td>1.37</td><td>44.20</td></tr><tr><td>TokenPacker (IJCV25)</td><td>57.4</td><td>55.8 64.1</td><td>1688</td><td>83.0</td><td>69.4</td><td>53.3</td><td>29.3</td><td>94.2</td><td>1.38</td><td>38.40</td></tr><tr><td>Fourier-VLM</td><td>58.4</td><td>63.3</td><td>54.6 1730</td><td>83.0</td><td>69.7</td><td>50.2</td><td>27.5</td><td>92.9</td><td>1.37</td><td>39.83</td></tr><tr><td>Braco (ours)</td><td>58.1</td><td>57.2 65.4</td><td>1705</td><td>82.6</td><td>70.0</td><td>52.3</td><td>30.4</td><td>95.2</td><td>1.37</td><td>41.03</td></tr><tr><td colspan="9">16 Retained Tokens (36×)</td></tr><tr><td>PruMerge (ICCV25)</td></tr><tr><td>DivPrune (CVPR25)</td><td>46.9 52.6</td><td>53.1 56.7</td><td>44.2 1446 47.4 1411</td><td>51.6 71.3</td><td>68.2 67.3</td><td>49.3 48.3</td><td>18.8 24.8</td><td>76.2 83.2</td><td>1.25 1.28</td><td>43.37 40.26</td></tr><tr><td>MQT-LLaVA (NIPS24)</td><td>55.3</td><td>62.8</td><td>53.9 1630</td><td>78.2</td><td>68.9</td><td>48.2</td><td>27.6</td><td>90.2</td><td>1.25</td><td>44.27</td></tr><tr><td>QueCC (ICLR25)</td><td>59.0</td><td>63.1</td><td>1668 54.6</td><td>83.5</td><td>70.6</td><td>52.8</td><td>28.8</td><td>93.9</td><td>1.36</td><td>63.22</td></tr><tr><td>TokenPacker (IJCV25)</td><td>57.0</td><td>63.7</td><td>55.2 1681</td><td>83.0</td><td>69.3</td><td>53.4</td><td>29.0</td><td>93.7</td><td>1.26</td><td>37.87</td></tr><tr><td>Fourier-VLM</td><td>56.7</td><td>61.4</td><td>1644 51.0</td><td>82.5</td><td>69.6</td><td>48.5</td><td>27.2</td><td>90.3</td><td>1.25</td><td>40.00</td></tr><tr><td>Braco (ours)</td><td>57.5</td><td>63.3</td><td>55.8</td><td></td><td>69.5</td><td>51.9</td><td>29.8</td><td>94.0</td><td>1.25</td><td></td></tr><tr><td></td><td></td><td></td><td>1704 9 Retained Tokens (64×)</td><td>82.4</td><td></td><td></td><td></td><td></td><td></td><td>40.59</td></tr><tr><td colspan="11"></td></tr><tr><td></td></tr><tr><td>PruMerge (ICCV25) DivPrune (CVPR25)</td><td>44.5 50.1</td><td>48.8 53.5</td><td>40.6 1352 1320</td><td>47.0 67.8</td><td>66.5 65.8</td><td>46.1 46.2</td><td>15.8 22.0</td><td>70.7 78.5</td><td>1.15 1.17</td><td>42.90</td></tr><tr><td>MQT-LLaVA (NIPS24)</td><td>53.9</td><td>62.4</td><td>44.2 52.9</td><td></td><td></td><td>47.1</td><td>27.1</td><td>88.9</td><td></td><td>39.91</td></tr><tr><td>QueCC (ICLR25)</td><td>58.3</td><td>62.9</td><td>1565 55.6</td><td>78.8</td><td>69.5 69.0</td><td>51.4</td><td>27.6</td><td>93.1</td><td>1.15 1.26</td><td>43.02</td></tr><tr><td>TokenPacker (IJCV25)</td><td>55.9</td><td>62.5</td><td>1707 1645</td><td>83.3</td><td></td><td>51.2</td><td>27.7</td><td>91.4</td><td>1.16</td><td>62.79</td></tr><tr><td></td><td></td><td>60.5</td><td>53.5</td><td>81.8</td><td>68.7</td><td></td><td></td><td></td><td></td><td>37.40</td></tr><tr><td>Fourier-VLM</td><td>56.4 57.0</td><td></td><td>50.4 1683</td><td>81.4</td><td>67.4</td><td>47.0</td><td>24.9</td><td>88.5</td><td>1.15</td><td>39.88</td></tr><tr><td>Braco (ours)</td><td>63.4</td><td>54.2</td><td>1773</td><td>81.7</td><td>69.7</td><td>51.1</td><td>28.2</td><td>93.2</td><td>1.15</td><td>40.22</td></tr><tr><td colspan="11">4 Retained Tokens (144×)</td></tr><tr><td>PruMerge (ICCV25)</td><td>39.0</td><td>43.1</td><td>35.4</td><td>1210 38.5</td><td>62.9</td><td>40.2</td><td>12.3</td><td>62.0</td><td>1.09</td><td>42.60</td></tr><tr><td>DivPrune (CVPR25)</td><td>44.2</td><td>47.9</td><td>39.6</td><td>1199 60.0</td><td>62.6</td><td>40.8</td><td>18.2</td><td>70.2</td><td>1.11</td><td>39.50</td></tr><tr><td>MQT-LLaVA (NIPS24)</td><td>51.5</td><td>62.9</td><td>53.4 1449</td><td>78.2</td><td>69.8</td><td>46.2</td><td>25.8</td><td>87.1</td><td>1.09</td><td>44.82</td></tr><tr><td>QueCC (ICLR25)</td><td>56.5</td><td>61.0</td><td>53.5 1641</td><td>81.7</td><td>68.2</td><td>50.4</td><td>28.8</td><td>91.4</td><td>1.20</td><td>64.17</td></tr><tr><td>TokenPacker (IJCV25)</td><td>53.0</td><td>60.2</td><td>51.0 1550</td><td>79.0</td><td>66.8</td><td>47.0</td><td>24.0</td><td>86.2</td><td>1.10</td><td>37.10</td></tr><tr><td>Fourier-VLM</td><td>54.0</td><td>56.1</td><td>45.4 1609</td><td>81.0</td><td>64.8</td><td>45.7</td><td>21.5</td><td>83.5</td><td>1.09</td><td>40.30</td></tr><tr><td>Braco (ours)</td><td>54.4</td><td>62.2</td><td>53.8 1658</td><td>80.7</td><td>69.9</td><td>50.2</td><td>28.0</td><td>91.2</td><td>1.09</td><td>40.97</td></tr></table>

## 4.2 Learnability under subspace-preserving coordinate organizations

The learnability diagnostic isolates a different question from compressibility: even with an identical retained subspace, coordinate organization can change optimization. We fix the same low-frequency DCT backbone subspace and vary only its coordinates: coefficient tokens (vanilla), a coarse spatial grid (idct), or a random orthogonal rotation. Since the variants span the same subspace, we run only the pretraining objective, split the stream 0.99/0.01 into train/dev, and use time-to-threshold on held-out dev cross-entropy (< 2.50) to isolate optimization effects. The pattern is budget-dependent (Figure 3c): at $K _ { b } { = } 4 ,$ only vanilla reaches the target; at $K _ { b } { = } 1 6$ and $\tilde { K _ { b } } { = } 6 4 ,$ , idct reaches it 18% and 60% faster. This motivates coordinate organization as a separate design axis in Section 3.2; the objective-level derivation and candidates are given in Appendices D and H.

![](images/page_7_chart_0.jpg)

(a) Energy

![](images/page_7_chart_2.jpg)

(b) Validation split

![](images/page_7_chart_4.jpg)

(c) Test split

Figure 4: Compact compressibility diagnostics. (a) DCT concentrates energy into a compact low-frequency region. (b–c) CelebA linear probes test task-readability under the same structured truncation rule.

## 4.3 End-to-end comparison

We now evaluate Braco end-to-end under hard, deployment-friendly visual-token budgets and compare it to prior token compression paradigms under matched budgets.

**Benchmarks and metrics.** We evaluate on GQA [Hudson and Manning, 2019], MMBench (EN/CN) [Liu et al., 2024b], MME (All) [Fu et al., 2023], POPE (F1) [Li et al., 2023b], ScienceQA [Lu et al., 2022], VQA-Text (TextVQA) [Singh et al., 2019], and MMVet [Yu et al., 2024]; Table 1 reports per-benchmark scores, Vanilla-normalized Acc., and single-image full-pipeline pre-fill FLOPs/latency from the vision encoder through LLM prefill. All baselines share the retraining/evaluation harness and matched budgets. Appendix J.5 and Table 12 give the Acc. definition, training/measurement protocols, and three-seed results.

**Baselines and implementation.** Baselines cover pruning/merging (PruMerge [Shang et al., 2025], DivPrune [Alvar et al., 2025]), learned interfaces (MQT-LLaVA [Hu et al., 2024], QueCC [Li et al., 2025a], TokenPacker [Li et al., 2025b]), and transform coding (Fourier-VLM [Wang et al., 2025]), all evaluated under matched retained-token budgets. We implement **Braco** on **LLaVA-1.5-7B** [Liu et al., 2024a] by replacing the dense visual stream with a structured backbone plus spatial residual interface. For each budget, Braco splits tokens between a low-frequency backbone and spatial residuals: c1s3/c2s5/c3s7/c4s9 for $\dot { K = 4 / 9 / 1 6 / 2 5 }$ . Exact coordinate choices are in Appendix J.2.

**Main results.** Table 1 shows that Braco provides a favorable accuracy–efficiency trade-off under matched extreme token budgets. Relative to the 576-token Vanilla model, Braco reduces fullpipeline prefill FLOPs from 8.67T to 1.09–1.37T while retaining 91.2–95.2 Vanilla-normalized Acc. across 4–25 tokens. Compared with prior compression methods, Braco is consistently competitive in aggregate accuracy at similar or lower compute: it attains the highest Acc. among the evaluated methods at 25, 16, and 9 tokens, and remains within 0.2 Acc. of QueCC at 4 tokens. The comparison with QueCC highlights the main efficiency difference: at 16 and 9 tokens, Braco matches QueCC within 0.1 Acc. while reducing latency by about 36%; at 4 tokens, it keeps a similar aggregate score with lower FLOPs and substantially lower latency. Together, these results show that Braco preserves much of Vanilla’s aggregate performance at substantially lower prefill compute and latency.

Table 2: Compressor cost at 16 tokens. Boundary denotes pre- or post-projector measurement.

| Method | Boundary |  | Acc. (%) Lat. (ms) | FLOPs (G) | Mem. (MB) |
| --- | --- | --- | --- | --- | --- |
| QueCC (ICLR25) | pre-proj. | 93.9 | 17.864 | 109.504 | 14.875 |
| MQT-LLaVA (NIPS24) | pre-proj. | 90.2 | 5.154 | 2.674 | 11.336 |
| PruMerge (ICCV25) | pre-proj. | 76.2 | 3.300 | 0.724 | 13.749 |
| Braco (ours) | pre-proj. | 94.0 | 1.073 | 1.389 | 8.731 |
| TokenPacker (IJCV25) | post-proj. | 93.7 | 1.004 | 15.271 | 15.125 |
| DivPrune (CVPR25) | post-proj. | 83.2 | 1.061 | 29.603 | 23.008 |
| Braco (ours) | post-proj. | 94.0 | 1.270 | 2.060 | 8.731 |

![](images/page_8_chart_0.jpg)

(a) Allocation (K = 9)

![](images/page_8_chart_2.jpg)

(b) PE variants (K = 16)

![](images/page_8_chart_4.jpg)

(c) Substitutions (K = 16)

Figure 5: Ablations. (a) Backbone–residual allocation under the 9-token budget. (b) Basiscoordinate embedding variants under the 16-token budget. (c) Basis and coordinate substitutions under the 16-token budget.

**Compressor cost.** We further isolate the 16-token compressor to measure the cost of the compression module itself. Braco matches QueCC’s accuracy with 16.6× lower module latency and 78.8× fewer compressor FLOPs (Table 2). The pre-/post-projector split rules out a boundary artifact: Braco keeps QueCC-level accuracy pre-projector and far lower post-projector FLOPs than TokenPacker/DivPrune. Stage and multi-budget costs are in Appendix J.3.

**Generalization.** Beyond the 576-token Vicuna-7B [Chiang et al., 2023] setting, Table 8 shows that Braco keeps 98.1 Acc. at 2880 input tokens with Vicuna-7B. The 576-token sweep primarily stresses whether accuracy survives extreme compression, since full-pipeline FLOPs and latency in this regime also include token-insensitive vision and prompt-processing cost. As the visual interface grows, however, keeping the retained-token budget small turns extreme compression into a larger end-to-end saving: Braco removes a much larger uncompressed prefill burden, reducing full-pipeline FLOPs from 40.57T to 3.45T and latency from 261.08ms to 44.36ms at 2880 input tokens. With Qwen2.5-3B [Yang et al., 2024], Braco retains 93.1/92.6 Acc. at 729/1024 input tokens and 90.8 Acc. at 3645 input tokens (182× compression). QueCC is close in the 576-token Vicuna setting but degrades on Qwen2.5-3B, where its query/downsampling overhead is less well amortized. This may also reflect the sensitivity of query-dependent compression to weaker prompt understanding in smaller LLMs. Braco remains prompt-independent and becomes more valuable as uncompressed prefill cost grows. Full inference and training-time breakdowns are in Appendix J.4.

## 4.4 Ablations

We ablate Braco’s structured backbone + spatial residual interface using the same Vanillanormalized Acc. as in Table 1.

At 9 tokens, hybrid c2s5 reaches 93.2 Acc. (Figure 5a), above pure-backbone c3s0 (89.8) and residual-only c0s9 (92.0) at comparable compressor cost, indicating that hybrid allocation uses the small token budget more effectively than either branch alone. At the 16-token c3s7 setting, replacing the DCT backbone with spatial/Haar tokens costs 2.3–3.0 Acc. points, replacing the selected coordinate organization with idct/random rotation costs 2.5–3.1 points (Figure 5c), and replacing Polar Fourier embeddings with learned/2D sine–cosine variants costs 0.8–0.9 points (Figure 5b). Additional costs and design-space definitions are in Appendices G to I and J.3.

## 5 Conclusion

We propose a deployable token coder for extreme visual-token compression in visionencoder→LLM pipelines. The design disentangles compressibility (basis transform + structured truncation) from learnability (coordinate organization within the retained subspace), enabling principled comparisons under a fixed interface. Instantiated with a structured backbone, basis-coordinate embeddings, budget-dependent coordinate organization, and a lightweight sparse-pooled spatial residual, Braco delivers a strong accuracy–efficiency trade-off.

# Acknowledgments and Disclosure of Funding

This work was supported in part by the National Natural Science Foundation of China under Grant Nos. 62674206, 62504204 and U25A20485. The authors declare no competing interests.

## References

Nasir Ahmed, T. Natarajan, and Kamisetty R. Rao. Discrete cosine transform. IEEE Transactions on Computers, C-23(1):90–93, 1974. doi: 10.1109/T-C.1974.223784.

Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. Flamingo: A visual language model for few-shot learning. Advances in Neural Information Processing Systems, 35:23716–23736, 2022.

Saeed Ranjbar Alvar, Gursimran Singh, Mohammad Akbari, and Yong Zhang. DivPrune: Diversity-based visual token pruning for large multimodal models. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 9392–9401. IEEE, June 2025. doi: 10.1109/CVPR52734.2025.00877.

Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-VL technical report, 2025. URL [https://arxiv.org/abs/2511.21631](https://arxiv.org/abs/2511.21631). arXiv preprint arXiv:2511.21631.

Daniel Bolya, Cheng-Yang Fu, Xiaoliang Dai, Peizhao Zhang, Christoph Feichtenhofer, and Judy Hoffman. Token merging: Your ViT but faster. In International Conference on Learning Representations, 2023. URL [https://openreview.net/forum?id=JroZRaRw7Eu](https://openreview.net/forum?id=JroZRaRw7Eu).

Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. Vicuna: An open-source chatbot impressing GPT-4 with 90% ChatGPT quality. Blog post, March 2023. URL [https://lmsys.org/blog/2023-03-30-vicuna/](https://lmsys.org/blog/2023-03-30-vicuna/).

Samuel Felipe dos Santos, Nicu Sebe, and Jurandy Almeida. The good, the bad, and the ugly: Neural networks straight from JPEG. In 2020 IEEE International Conference on Image Processing (ICIP), pages 1896–1900. IEEE, 2020. doi: 10.1109/ICIP40778.2020.9190741. URL [https://doi.org/10.1109/ICIP40778.2020.9190741](https://doi.org/10.1109/ICIP40778.2020.9190741).

Hao Feng, Qi Liu, Hao Liu, Jingqun Tang, Wengang Zhou, Houqiang Li, and Can Huang. DocPedia: Unleashing the power of large multimodal model in the frequency domain for versatile document understanding. Science China Information Sciences, 67(12):220106, 2024. doi: 10.1007/s11432-024-4250-y. URL [https://doi.org/10.1007/s11432-024-4250-y](https://doi.org/10.1007/s11432-024-4250-y).

Chaoyou Fu, Peixian Chen, Yunhang Shen, Yulei Qin, Mengdan Zhang, Xu Lin, Jinrui Yang, Xiawu Zheng, Ke Li, Xing Sun, Yunsheng Wu, Rongrong Ji, Caifeng Shan, and Ran He. MME: A comprehensive evaluation benchmark for multimodal large language models, 2023. URL [https://arxiv.org/abs/2306.13394](https://arxiv.org/abs/2306.13394). arXiv preprint arXiv:2306.13394; NeurIPS Datasets and Benchmarks 2025 spotlight.

GLM-V Team, Wenyi Hong, Wenmeng Yu, Xiaotao Gu, Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, Shuaiqi Duan, Weihan Wang, Yan Wang, Yean Cheng, Zehai He, Zhe Su, Zhen Yang, Ziyang Pan, Aohan Zeng, Baoxu Wang, Bin Chen, Boyan Shi, Changyu Pang, Chenhui Zhang, Da Yin, Fan Yang, Guoqing Chen, Haochen Li, Jiale Zhu, Jiali Chen, Jiaxing Xu, Jiazheng Xu, Jing Chen, Jinghao Lin, Jinhao Chen, Jinjiang Wang, Junjie Chen, Leqi Lei, Letian Gong, Leyi Pan, Mingdao Liu, Mingde Xu, Mingzhi Zhang, Qinkai Zheng, Ruiliang Lyu, Shangqin Tu, Sheng Yang, Shengbiao Meng, Shi Zhong, Shiyu Huang, Shuyuan Zhao, Siyan Xue, Tianshu Zhang, Tianwei Luo, Tianxiang Hao, Tianyu Tong, Wei Jia, Wenkai Li, Xiao Liu, Xiaohan Zhang, Xin Lyu, Xinyu Zhang, Xinyue Fan, Xuancheng Huang, Yadong Xue, Yanfeng Wang, Yanling Wang, Yanzi Wang, Yifan An, Yifan Du, Yiheng Huang, Yilin Niu, Yiming Shi, Yu Wang, Yuan Wang, Yuanchang Yue, Yuchen Li, Yusen Liu, Yutao Zhang, Yuting Wang, Yuxuan Zhang, Zhao Xue, Zhengxiao Du, Zhenyu Hou, Zihan Wang, Peng Zhang, Debing Liu, Bin Xu, Juanzi Li, Minlie Huang, Yuxiao Dong, and Jie Tang. GLM-4.5V and GLM-4.1V-Thinking: Towards versatile multimodal reasoning with scalable reinforcement learning, 2025. URL [https://arxiv.org/abs/2507.01006](https://arxiv.org/abs/2507.01006). arXiv preprint arXiv:2507.01006; version 6 updated on 2026-01-01.

Wenbo Hu, Zi-Yi Dou, Liunian Li, Amita Kamath, Nanyun Peng, and Kai-Wei Chang. Matryoshka query transformer for large vision-language models. Advances in Neural Information Processing Systems, 37: 50168–50188, 2024.

Drew A. Hudson and Christopher D. Manning. GQA: A new dataset for real-world visual reasoning and compositional question answering. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 6700–6709, 2019. doi: 10.1109/CVPR.2019. 00686. URL [https://openaccess.thecvf.com/content\_CVPR\_2019/html/Hudson\_GQA\_A\_New\_Dataset\_for\_Real-World\_Visual\_Reasoning\_and\_Compositional\_CVPR\_2019\_paper.html](https://openaccess.thecvf.com/content_CVPR_2019/html/Hudson_GQA_A_New_Dataset_for_Real-World_Visual_Reasoning_and_Compositional_CVPR_2019_paper.html).

Andrew Jaegle, Felix Gimeno, Andy Brock, Oriol Vinyals, Andrew Zisserman, and Joao Carreira. Perceiver: General perception with iterative attention. In International Conference on Machine Learning, pages 4651–4664. PMLR, 2021.

Sarthak Jain and Byron C. Wallace. Attention is not explanation. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 3543–3556, Minneapolis, Minnesota, 2019. Association for Computational Linguistics. doi: 10.18653/v1/N19-1357.

Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. LLaVA-OneVision: Easy visual task transfer, 2024. URL [https://arxiv.org/abs/2408.03326](https://arxiv.org/abs/2408.03326). arXiv preprint arXiv:2408.03326.

Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In International Conference on Machine Learning, pages 19730–19742. PMLR, 2023a.

Kevin Y. Li, Sachin Goyal, Joao D. Semedo, and J. Zico Kolter. Inference optimal VLMs need fewer visual tokens and more parameters. In International Conference on Learning Representations, 2025a. URL [https://openreview.net/forum?id=6VhDQP7WGX](https://openreview.net/forum?id=6VhDQP7WGX).

Wentong Li, Yuqian Yuan, Jian Liu, Dongqi Tang, Song Wang, Jie Qin, Jianke Zhu, and Lei Zhang. Token-Packer: Efficient visual projector for multimodal LLM. International Journal of Computer Vision, 133(10): 6794–6812, June 2025b. doi: 10.1007/s11263-025-02491-7.

Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Xin Zhao, and Ji-Rong Wen. Evaluating object hallucination in large vision-language models. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 292–305, Singapore, December 2023b. Association for Computational Linguistics. doi: 10.18653/v1/2023.emnlp-main.20. URL [https://aclanthology.org/2023.emnlp-main.20/](https://aclanthology.org/2023.emnlp-main.20/).

Youwei Liang, Chongjian Ge, Zhan Tong, Yibing Song, Jue Wang, and Pengtao Xie. EViT: Expediting vision transformers via token reorganizations. In International Conference on Learning Representations, 2022. URL [https://openreview.net/forum?id=BjyvwnXXVn\_](https://openreview.net/forum?id=BjyvwnXXVn_).

Haotian Liu, Chunyuan Li, Yuheng Li, and Yong Jae Lee. Improved baselines with visual instruction tuning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 26296–26306, 2024a. URL [https://openaccess.thecvf.com/content/CVPR2024/html/Liu\_Improved\_Baselines\_with\_Visual\_Instruction\_Tuning\_CVPR\_2024\_paper.html](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Improved_Baselines_with_Visual_Instruction_Tuning_CVPR_2024_paper.html).

Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, Kai Chen, and Dahua Lin. MMBench: Is your multi-modal model an all-around player? In Computer Vision – ECCV 2024, volume 15064 of Lecture Notes in Computer Science, pages 216–233. Springer, 2024b. doi: 10.1007/978-3-031-72658-3\_13. URL [https://doi.org/10.1007/978-3-031-72658-3\_13](https://doi.org/10.1007/978-3-031-72658-3_13).

Ziwei Liu, Ping Luo, Xiaogang Wang, and Xiaoou Tang. Deep learning face attributes in the wild. In Proceedings of the IEEE International Conference on Computer Vision (ICCV), pages 3730–3738, 2015. doi: 10.1109/ICCV.2015.425. URL [https://openaccess.thecvf.com/content\_iccv\_2015/html/Liu\_Deep\_Learning\_Face\_ICCV\_2015\_paper.html](https://openaccess.thecvf.com/content_iccv_2015/html/Liu_Deep_Learning_Face_ICCV_2015_paper.html).

Pan Lu, Swaroop Mishra, Tanglin Xia, Liang Qiu, Kai-Wei Chang, Song-Chun Zhu, Oyvind Tafjord, Peter Clark, and Ashwin Kalyan. Learn to explain: Multimodal reasoning via thought chains for science question answering. In Advances in Neural Information Processing Systems, volume 35, pages 2507–2521, 2022. URL [https://proceedings.neurips.cc/paper\_files/paper/2022/hash/11332b6b6cf4485b84afadb1352d3a9a-Abstract-Conference.html](https://proceedings.neurips.cc/paper_files/paper/2022/hash/11332b6b6cf4485b84afadb1352d3a9a-Abstract-Conference.html).

Stephane G. Mallat. Multiresolution approximations and wavelet orthonormal bases of L<sup>2</sup>(R). Transactions of the American Mathematical Society, 315(1):69–87, 1989. doi: 10.1090/S0002-9947-1989-1008470-5. URL [https://doi.org/10.1090/S0002-9947-1989-1008470-5](https://doi.org/10.1090/S0002-9947-1989-1008470-5).

Andre Martins and Ramon Astudillo. From softmax to sparsemax: A sparse model of attention and multi-label classification. In Proceedings of the 33rd International Conference on Machine Learning, volume 48 of Proceedings of Machine Learning Research, pages 1614–1623, New York, New York, USA, 20–22 Jun 2016. PMLR. URL [https://proceedings.mlr.press/v48/martins16.html](https://proceedings.mlr.press/v48/martins16.html).

Minesh Mathew, Dimosthenis Karatzas, and C. V. Jawahar. DocVQA: A dataset for VQA on document images. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), pages 2200–2209, 2021.

Zequn Qin, Pengyi Zhang, Fei Wu, and Xi Li. FcaNet: Frequency channel attention networks. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 763–772, 2021. doi: 10. 1109/ICCV48922.2021.00082. URL [https://openaccess.thecvf.com/content/ICCV2021/html/Qin\_FcaNet\_Frequency\_Channel\_Attention\_Networks\_ICCV\_2021\_paper.html](https://openaccess.thecvf.com/content/ICCV2021/html/Qin_FcaNet_Frequency_Channel_Attention_Networks_ICCV_2021_paper.html).

Yongming Rao, Wenliang Zhao, Benlin Liu, Jiwen Lu, Jie Zhou, and Cho-Jui Hsieh. DynamicViT: Efficient vision transformers with dynamic token sparsification. Advances in Neural Information Processing Systems, 34:13937–13949, 2021.

Michael Ryoo, A. J. Piergiovanni, Anurag Arnab, Mostafa Dehghani, and Anelia Angelova. TokenLearner: Adaptive space-time tokenization for videos. Advances in Neural Information Processing Systems, 34: 12786–12797, 2021.

Tim Salimans and Durk P. Kingma. Weight normalization: A simple reparameterization to accelerate training of deep neural networks. Advances in Neural Information Processing Systems, 29, 2016.

Yuzhang Shang, Mu Cai, Bingxin Xu, Yong Jae Lee, and Yan Yan. LLaVA-PruMerge: Adaptive token reduction for efficient large multimodal models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 22857–22867, October 2025.

Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards VQA models that can read. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 8317–8326, 2019. doi: 10.1109/CVPR.2019. 00851. URL [https://openaccess.thecvf.com/content\_CVPR\_2019/html/Singh\_Towards\_VQA\_Models\_That\_Can\_Read\_CVPR\_2019\_paper.html](https://openaccess.thecvf.com/content_CVPR_2019/html/Singh_Towards_VQA_Models_That_Can_Read_CVPR_2019_paper.html).

Gilbert W. Stewart. The efficient generation of random orthogonal matrices with an application to condition estimators. SIAM Journal on Numerical Analysis, 17(3):403–409, 1980. doi: 10.1137/0717034. URL [https://doi.org/10.1137/0717034](https://doi.org/10.1137/0717034).

Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, Olivier Hénaff, Jeremiah Harmsen, Andreas Steiner, and Xiaohua Zhai. SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features, 2025. URL [https://arxiv.org/abs/2502.14786](https://arxiv.org/abs/2502.14786).arXiv preprint arXiv:2502.14786.

Gregory K. Wallace. The JPEG still picture compression standard. Communications of the ACM, 34(4):30–44, 1991. doi: 10.1145/103085.103089. URL [https://doi.org/10.1145/103085.103089](https://doi.org/10.1145/103085.103089).

Huanyu Wang, Jushi Kai, Haoli Bai, Lu Hou, Bo Jiang, Ziwei He, and Zhouhan Lin. Fourier-VLM: Compressing vision tokens in the frequency domain for large vision-language models, 2025. URL [https://arxiv.org/abs/2508.06038](https://arxiv.org/abs/2508.06038). arXiv preprint arXiv:2508.06038.

Zichen Wen, Yifeng Gao, Shaobo Wang, Junyuan Zhang, Qintong Zhang, Weijia Li, Conghui He, and Linfeng Zhang. Stop looking for important tokens in multimodal language models: Duplication matters more. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 9961–9980, Suzhou, China, November 2025. Association for Computational Linguistics. doi: 10.18653/v1/2025. emnlp-main.505. URL [https://aclanthology.org/2025.emnlp-main.505/](https://aclanthology.org/2025.emnlp-main.505/).

Zhiyu Wu, Xiaokang Chen, Zizheng Pan, Xingchao Liu, Wen Liu, Damai Dai, Huazuo Gao, Yiyang Ma, Chengyue Wu, Bingxuan Wang, et al. DeepSeek-VL2: Mixture-of-experts vision-language models for advanced multimodal understanding, 2024. URL [https://arxiv.org/abs/2412.10302](https://arxiv.org/abs/2412.10302). arXiv preprint arXiv:2412.10302.

An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tianyi Tang, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, and Zihan Qiu. Qwen2.5 technical report, 2024. URL [https://arxiv.org/abs/2412.15115](https://arxiv.org/abs/2412.15115). arXiv preprint arXiv:2412.15115.

Weihao Yu, Zhengyuan Yang, Linjie Li, Jianfeng Wang, Kevin Lin, Zicheng Liu, Xinchao Wang, and Lijuan Wang. MM-vet: Evaluating large multimodal models for integrated capabilities. In Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pages 57730–57754. PMLR, 2024. URL [https://proceedings.mlr.press/v235/yu24o.html](https://proceedings.mlr.press/v235/yu24o.html).

Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training, 2023. URL [https://arxiv.org/abs/2303.15343](https://arxiv.org/abs/2303.15343). arXiv preprint arXiv:2303.15343.

Qizhe Zhang, Mengzhen Liu, Lichen Li, Ming Lu, Yuan Zhang, Junwen Pan, Qi She, and Shanghang Zhang. Beyond attention or similarity: Maximizing conditional diversity for token pruning in MLLMs. In Advances in Neural Information Processing Systems, 2025a. URL [https://openreview.net/forum?id=BLLixcuZgl](https://openreview.net/forum?id=BLLixcuZgl).

Shaolei Zhang, Qingkai Fang, Zhe Yang, and Yang Feng. LLaVA-Mini: Efficient image and video large multimodal models with one vision token. In International Conference on Learning Representations, 2025b. URL [https://openreview.net/forum?id=UQJ7CDW8nb](https://openreview.net/forum?id=UQJ7CDW8nb).

Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Hao Tian, Yuchen Duan, Weijie Su, Jie Shao, et al. InternVL3: Exploring advanced training and test-time recipes for open-source multimodal models, 2025. URL [https://arxiv.org/abs/2504.10479](https://arxiv.org/abs/2504.10479). arXiv preprint arXiv:2504.10479.

## A Derivation of the energy-retention term in the compressibility functional

This theory appendix follows the methodology in Section 3. It first derives the compressibility terms, then the learnability objective, and finally the concrete Braco design choices: the structured lowpass set, basis baselines, basis-coordinate embedding, coordinate organization, and spatial residual domain and implementation details.

The main text reports the normalized-trace energy score in Equation (3). This section derives that form from the token-axis second moment $\mathcal { E } _ { o } ( \mathbf { B } ; \mathcal { S } ; \bar { \mathbf { Z } } _ { i } )   =   \bar { \mathbf { Z } } _ { i } \dot { \bar { \mathbf { Z } } } _ { i } ^ { \top }$ by scalarizing the matrix second moment with $\operatorname { t r } ( \cdot )$ and normalizing by the total expected token energy.

**Retained energy.** Recall $\begin{aligned} { \bar { \mathbf { Z } } _ { i } = \mathbf { P } _ { \mathcal { S } } \mathbf { U } _ { \mathbf { B } } \mathbf { X } _ { i } \in \mathbb { R } ^ { K \times D _ { v } } } \\ \end{aligned}$ . Here $\mathbf { X } _ { i }$ is the i-th visual-token grid, **U**<strong><sub>B</sub></strong> is the token-lattice transform induced by basis B, $\mathbf { P } _ { S }$ selects the retained index set S, $K \stackrel { \rightharpoonup } { = } | \mathcal { S } |$ , and $D _ { v }$ is the token dimension. A canonical scalar notion of “retained energy” is the squared Frobenius norm

$$
\| \bar { \mathbf { Z } } _ { i } \| _ { F } ^ { 2 } \; = \; \operatorname { t r } ( \bar { \mathbf { Z } } _ { i } \bar { \mathbf { Z } } _ { i } ^ { \top } ) \; = \; \operatorname { t r } \Bigl ( \mathbf { P } _ { \mathcal { S } } \mathbf { U } _ { \mathbf { B } } \mathbf { X } _ { i } \mathbf { X } _ { i } ^ { \top } \mathbf { U } _ { \mathbf { B } } ^ { \top } \mathbf { P } _ { \mathcal { S } } ^ { \top } \Bigr ) ,\tag{14}
$$

where we used the cyclic trace identity $\mathrm { t r } ( \mathbf { A } \mathbf { B } ) \; = \; \mathrm { t r } ( \mathbf { B } \mathbf { A } )$ for conformable matrices. Taking expectation over $\mathbf { X } _ { i } \sim \mathcal { D }$ and defining $\mathbf { M } \triangleq \mathbb { E } [ \hat { \mathbf { X } _ { i } } \mathbf { X } _ { i } ^ { \top } ] \in \mathbb { R } ^ { L \times L }$ as in Equation (3), we obtain

$$
\mathbb { E } \| \bar { \mathbf { Z } } _ { i } \| _ { F } ^ { 2 } \; = \; \operatorname { t r } \Bigl ( \mathbf { P } _ { \mathcal { S } } \mathbf { U } _ { \mathbf { B } } \mathbf { M } \mathbf { U } _ { \mathbf { B } } ^ { \top } \mathbf { P } _ { \mathcal { S } } ^ { \top } \Bigr ) \; = \; \operatorname { t r } \bigl ( \mathbb { E } [ \bar { \mathbf { Z } } _ { i } \bar { \mathbf { Z } } _ { i } ^ { \top } ] \bigr ) \: .\tag{15}
$$

Thus, the trace of the matrix second moment is exactly the expected retained energy under the fixed index set $\mathcal { S }$

**Normalization by total expected energy.** Similarly, the expected total energy of the original token grid is

$$
\mathbb { E } \| \mathbf { X } _ { i } \| _ { F } ^ { 2 } \; = \; \mathbb { E } \operatorname { t r } ( \mathbf { X } _ { i } \mathbf { X } _ { i } ^ { \top } ) \; = \; \operatorname { t r } ( \mathbf { M } ) .\tag{16}
$$

Therefore, the fraction of energy preserved by the basis–truncation pair $( \mathbf { B } , \mathcal { S } )$ admits the normalized form

$$
\frac { \mathbb { E } \| \bar { \mathbf { Z } } _ { i } \| _ { F } ^ { 2 } } { \mathbb { E } \| \mathbf { X } _ { i } \| _ { F } ^ { 2 } } \; = \; \frac { \operatorname { t r } \Bigl ( \mathbf { P } _ { \mathcal { S } } \mathbf { U } _ { \mathbf { B } } \mathbf { M } \mathbf { U } _ { \mathbf { B } } ^ { \top } \mathbf { P } _ { \mathcal { S } } ^ { \top } \Bigr ) } { \operatorname { t r } ( \mathbf { M } ) } ,\tag{17}
$$

which is exactly the scalar quantity used in Equation (3). It is a dimensionless score and is comparable across choices of $( \mathbf { B } , \mathcal { S } )$ for the same token-field distribution.

**Interpretation as energy restricted to a fixed retained subspace.** Let $\mathbf { S } _ { \mathcal { S } } \triangleq \mathbf { P } _ { \mathcal { S } } ^ { \top } \mathbf { P } _ { \mathcal { S } }   \in   \mathbb { R } ^ { L \times L }$ which is the coordinate projector onto the fixed index set S in the transformed domain. Then the numerator in Equation (17) can be rewritten as tr $\left( \mathbf { U _ { B } M U _ { B } ^ { \top } S _ { \mathcal { S } } } \right)$ , i.e., the expected energy of $\mathbf { U _ { B } X } _ { i }$ restricted to the fixed retained coordinates S. Since $\mathbf { U _ { B } }$ is orthonormal (because B is orthonormal and $\mathbf { U _ { B } } = \mathbf { B } \otimes \mathbf { B } )$ , the transform itself preserves total energy: $\mathbb { E } \| \mathbf { U } _ { \mathbf { B } } \mathbf { X } _ { i } ^ { \cdot } \| _ { F } ^ { 2 } = \mathbb { E } \| \mathbf { X } _ { i } \| _ { F } ^ { 2 } = \operatorname { t r } ( \mathbf { M } ) ;$ the only energy loss comes from the structured truncation $\mathbf { P } _ { S }$

**Invariance to orthogonal coordinate organization A.** Finally, if we further apply an orthogonal re-parameterization inside the retained subspace $\mathbf { Z } _ { i } = \mathbf { A } \bar { \mathbf { Z } } _ { i }$ with $\mathbf { A } ^ { \top } \mathbf { A } = \mathbf { I } _ { K }$ , then

$$
\| \mathbf { Z } _ { i } \| _ { F } ^ { 2 } = \operatorname { t r } ( \mathbf { A } \bar { \mathbf { Z } } _ { i } \bar { \mathbf { Z } } _ { i } ^ { \top } \mathbf { A } ^ { \top } ) = \operatorname { t r } ( \bar { \mathbf { Z } } _ { i } \bar { \mathbf { Z } } _ { i } ^ { \top } \mathbf { A } ^ { \top } \mathbf { A } ) = \| \bar { \mathbf { Z } } _ { i } \| _ { F } ^ { 2 } ,\tag{18}
$$

so the energy-retention score in Equation (3) depends only on $( \mathbf { B } , \mathcal { S } )$ (the retained subspace), and is unaffected by A (which only changes the coordinates inside that subspace).

## B Task-readability term in the compressibility functional

Energy retention is a useful distortion proxy, but it does not by itself say whether the retained subspace contains task-relevant evidence. To formalize this complementary notion, model the downstream task locally by a linear target

$$
f ^ { \star } ( \mathbf { X } ) = \langle \mathbf { W } ^ { \star } , \mathbf { X } \rangle , \qquad \langle \mathbf { W } , \mathbf { X } \rangle = \operatorname { t r } ( \mathbf { W } ^ { \top } \mathbf { X } ) ,\tag{19}
$$

where $\mathbf { W } ^ { \star } \in \mathbb { R } ^ { L \times D _ { v } }$ is the task direction. The set of original token fields representable using only the retained transform coordinates is

$$
\begin{aligned} { \mathcal { U } ( \mathbf { B } , \mathcal { S } ) \triangleq \left\{ \mathbf { U } _ { \mathbf { B } } ^ { \top } \mathbf { P } _ { \mathcal { S } } ^ { \top } \mathbf { Q } : \mathbf { Q } \in \mathbb { R } ^ { K \times D _ { v } } \right\} . } \\ \end{aligned}\tag{20}
$$

Let $\mathbf { \Pi _ { B , \mathcal { S } } }$ be the M-orthogonal projector onto $\mathcal { U } ( \mathbf { B } , \mathcal { S } )$ , and let $| | \cdot | | _ { \mathbf { M } }$ denote the induced Mweighted norm. We define readability as the fraction of task-direction power retained by the subspace:

$$
\mathcal { R } ( \mathbf { B } ; \mathcal { S } ) \triangleq \frac { \mathbb { E } \left\| \mathbf { \Pi } _ { \mathbf { B } , \mathcal { S } } \mathbf { W } ^ { \star } \right\| _ { \mathbf { M } } ^ { 2 } } { \mathbb { E } \left\| \mathbf { W } ^ { \star } \right\| _ { \mathbf { M } } ^ { 2 } } .\tag{21}
$$

By construction, $\mathcal { R } \in [ 0 , 1 ]$ , and larger values indicate that the retained subspace is better aligned with the task direction. The main-text compressibility score C combines this readability term with energy retention.

## C Statistical conditioning term

We use a rotation-sensitive surrogate that favors weak cross-token correlations and balanced token scales. For retained coordinates $\mathbf { \bar { Z } } ,$ let $\bar { \mathbf { G } } = \mathbb { E } [ \bar { \mathbf { Z } } \bar { \mathbf { Z } } ^ { \top } ]$ be the pre-organization token Gram matrix and $\mathbf { G } ( \mathbf { A } )   =   \mathbf { A } \bar { \mathbf { G } } \mathbf { A } ^ { \top }$ be the Gram matrix after applying the coordinate organization A. Since A is orthogonal, $\mathrm { t r } ( \mathbf { G } ( \mathbf { A } ) ) = \mathrm { t r } ( \bar { \mathbf { G } } )$ ; rotations can therefore change token correlations and scale balance while preserving total token variance.

$$
\begin{aligned} { \mathcal { L } _ { \operatorname { s t } } ( \mathbf { A } ) \; \triangleq \; } & { { } \left\| \operatorname { O f f D i a g } ( \mathbf { G } ( \mathbf { A } ) ) \right\| _ { F } ^ { 2 } } \\ { } & { { } + \; \gamma \left\| \operatorname { d i a g } ( \mathbf { G } ( \mathbf { A } ) ) - \frac { \operatorname { t r } ( \bar { \mathbf { G } } ) } { K } \: \mathbf { 1 } \right\| _ { 2 } ^ { 2 } } \\ \end{aligned} ,\tag{22}
$$

where $\gamma > 0$ is a fixed weight, $\mathbf { 1 } \in \mathbb { R } ^ { K }$ is all-ones, OffDiag(·) zeroes diagonal entries, and $\mathrm { d i a g } ( \cdot )$ extracts diagonal entries. The first term penalizes off-diagonal correlations; the second penalizes deviations of per-token variance from the uniform average $\mathrm { t r } ( \bar { \mathbf { G } } ) / K$

## D Final learnability objective

To compare learnability across token budgets, we adjust the relative strength of statistical conditioning and geometric alignment. Since the statistical term $\mathcal { L } _ { \mathrm { s t } }$ is computed from a $K \times K$ Gram matrix, its raw magnitude grows with $K ;$ we therefore normalize it by $\bar { K } ^ { 2 }$ to keep it comparable across budgets. The geometric term $\mathcal { L } _ { \mathrm { g e o } }$ is already normalized by construction (see Equation (8)), so we keep it unscaled and tune its relative importance with $\beta .$ This yields the budget-aware objective:

$$
\boxed { \mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { A } ; K ) \triangleq \frac { 1 } { K ^ { 2 } } \operatorname { \mathcal { L } _ { s t } } ( \mathbf { A } ) + \beta \mathcal { L } _ { \operatorname { g e o } } ( \mathbf { A } ) . }\tag{23}
$$

The scaling in Equation (23) keeps the statistical conditioning term comparable across token budgets, while $\beta$ controls the trade-off with geometric compatibility.

## E Choosing $\mathcal { S } ;$ the $C \times C$ low-pass block

For separable transforms with lattice coordinates $( u , v ) \in \{ 0 , \ldots , N { - } 1 \} ^ { 2 }$ , the canonical deployable structured low-pass rule is the tensor-product block

$$
\mathcal { S } _ { C } \; = \; \{ ( u , v ) : 0 \leq u < C , \; 0 \leq v < C \} , \qquad K _ { b } = C ^ { 2 } ,\tag{24}
$$

where $C$ is the retained frequency cut-off per axis, and $K _ { b }$ is the backbone token count. In implementation, $\mathcal { S } _ { C }$ is mapped to a length- $K _ { b }$ index set in $[ L ]$ via a fixed flattening order of the $( u , v )$ lattice.

## F Baselines and qualitative implications

**randortho.** As an isotropic reference, consider a full Haar-random orthogonal transform $\mathbf { U } \in \mathbb { R } ^ { L \times L }$ independent of M. A fixed selection of $K _ { b }$ coordinates retains the proportional expected energy share:

$$
\mathbb { E } _ { \mathbf { U } } \Bigg [ \frac { \operatorname { t r } ( \mathbf { P } _ { \mathcal { S } _ { C } } \mathbf { U } \mathbf { M } \mathbf { U } ^ { \top } \mathbf { P } _ { \mathcal { S } _ { C } } ^ { \top } ) } { \operatorname { t r } ( \mathbf { M } ) } \Bigg ] \; = \; \frac { K _ { b } } { L } ,\tag{25}
$$

since $\begin{aligned} { \mathbb { E } _ { \mathbf { U } } [ \mathbf { U } \mathbf { M } \mathbf { U } ^ { \top } ] \; = \; \operatorname { t r } ( \mathbf { M } ) \mathbf { I } _ { L } / L } \\ \end{aligned}$ Our separable randortho baseline uses $\mathbf { Q } _ { N } \otimes \mathbf { Q } _ { N }$ for a Haar-random orthogonal $\dot { \mathbf { Q } } _ { N } \dot { \mathbf { \epsilon } } \in \mathbb { R } ^ { N \times N }$ , with its energy retention and task readability evaluated empirically in Figures 3a and 4.

**spatial.** With $\mathbf { B } = \mathbf { I } _ { N }$ , where $\mathbf { I } _ { N }$ is the $N \times N$ identity basis, $\mathcal { S } _ { C }$ is a fixed spatial mask. Then (3) becomes $\mathcal { E } ( \mathbf { I } _ { N } ; \mathcal { S } _ { C } ) = \operatorname { t r } ( \mathbf { P } _ { \mathcal { S } _ { C } } \mathbf { M } \mathbf { P } _ { \mathcal { S } _ { C } } ^ { \top } ) / \operatorname { t r } ( \mathbf { M } )$ , which is large only if M concentrates mass on those selected locations; the same limitation carries to $\mathcal { R } ( \mathbf { I } _ { N } ; \mathcal { S } _ { C } )$

**haar.** With $\mathbf { B } = \mathbf { H } _ { N }$ , where $\mathbf { H } _ { N }$ is the $N \times N$ orthonormal Haar basis, Haar coordinates capture multiscale structure, but the fixed low-pass block $\mathcal { S } _ { C }$ does not implement tree-structured selections typically favored by Haar, limiting $\mathcal { C } ( \mathbf { \bar { H } } _ { N } ; \mathcal { S } _ { C } )$ under our deployable rule.

**dct.** With $\mathbf { B } = \mathbf { D } _ { N }$ , where $\mathbf { D } _ { N }$ is the $N \times N$ orthonormal cosine basis, token fields with dominant short-range correlations make M well-approximated by a structured operator whose eigenvectors are close to cosine modes. In this regime, the DCT approximately diagonalizes M and concentrates energy toward low frequencies, directly increasing both $\dot { \mathcal { E } ( \mathbf { D } _ { N } ; \mathcal { S } _ { C } ) }$ and $\mathcal { R } ( \mathbf { D } _ { N } ; \mathcal { S } _ { C } )$ under the same $\mathcal { S } _ { C }$

## G Basis-coordinate embedding details

A structured truncation in the basis space removes the explicit spatial coordinates that a downstream multimodal projector would otherwise receive from the original patch grid. Braco therefore adds an input-independent embedding on the retained transform lattice before serialization.

For a lattice coordinate $( u , v ) \in \{ 0 , \ldots , N - 1 \} ^ { 2 }$ , define

$$
r = \frac { \sqrt { u ^ { 2 } + v ^ { 2 } } } { \sqrt { 2 } \left( N - 1 \right) } , \qquad \theta = \mathrm { a t a n 2 } ( v , u ) ,\tag{26}
$$

where r is the normalized radial frequency and θ is the polar angle, with $\theta = 0$ at $( u , v ) = ( 0 , 0 )$ by convention. With $F$ Fourier frequencies $\omega _ { k } = 2 ^ { k }$ , the polar Fourier feature is

$$
\phi ( u , v ) = \big [ \{ \operatorname { s i n } ( \pi \omega _ { k } r ) , \operatorname { c o s } ( \pi \omega _ { k } r ) \} _ { k = 0 } ^ { F - 1 } , \{ \operatorname { s i n } ( \omega _ { k } \theta ) , \operatorname { c o s } ( \omega _ { k } \theta ) \} _ { k = 0 } ^ { F - 1 } \big ] ^ { \top } .\tag{27}
$$

A shared linear map $\mathbf { W } _ { \mathrm { p e } }   \in   \mathbb { R } ^ { D _ { v } \times 4 F }$ projects $\phi ( u , v )   \in   \mathbb { R } ^ { 4 F }$ into the token feature dimension, and a learnable scalar gate α controls the embedding magnitude. If $\mathbf { : Y } _ { u , v , : }$ is the retained transform token at coordinate $( u , v )$ , the embedded token $\tilde { \mathbf { Y } } _ { u , v , : }$ is

$$
\tilde { \mathbf { Y } } _ { u , v , : } = \mathbf { Y } _ { u , v , : } + \alpha   \mathbf { W } _ { \mathrm { p e } } \phi ( u , v ) .\tag{28}
$$

This embedding is independent of the input image and serves only as a stable coordinate code for the retained transform tokens.

## H Coordinate organization candidates

In this section, $K _ { b } = C ^ { 2 }$ denotes the retained backbone subspace size before adding spatial residual tokens. $( \mathrm { i } ) \textbf { I } \in \tilde { \mathbb { R } } ^ { K _ { b } \times K _ { b } }$ keeps the retained DCT coefficients as tokens (vanilla); (ii) $\mathbf { U } _ { C } \in$ $\mathbb { R } ^ { K _ { b } \times K _ { b } }$ is the orthogonal inverse-DCT map restricted to the retained $C \times C$ subspace, converting coefficients into a $\bar { C \times C }$ coarse spatial grid which is then serialized (idct); and (iii) $\mathbf { \vec { R } } \in \mathbb { R } ^ { K _ { b } \times \vec { K _ { b } } }$ is a fixed Haar-random orthogonal rotation. In this setting, the natural preferred organization for downstream geometry is the coarse-grid layout, so we set

$$
\mathbf { A } _ { 0 } \; = \; \mathbf { U } _ { C } .\tag{29}
$$

**Substituting the Gram transform.** Using $\mathbf { G } ( \mathbf { A } ) = \mathbf { A } \bar { \mathbf { G } } \mathbf { A } ^ { \top }$ and (9), we obtain

$$
\mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { A } ; K _ { b } ) = \frac { 1 } { K _ { b } ^ { 2 } } \thinspace \mathcal { L } _ { \operatorname { s t } } ( \mathbf { A } ) + \beta \Big ( 1 - \frac { 1 } { K _ { b } } \langle \mathbf { A } , \mathbf { U } _ { C } \rangle _ { F } \Big ) ,\tag{30}
$$

where $\mathcal { L } _ { \mathrm { s t } }$ is defined in (22) and $\langle \mathbf { A } , \mathbf { U } _ { C } \rangle _ { F } = \operatorname { t r } ( \mathbf { A } ^ { \top } \mathbf { U } _ { C } )$

**vanilla vs. idct: an explicit budget threshold.** Under low-pass DCT truncation, $\bar { \bf G }$ is often closer to diagonal in coefficient coordinates than after dense mixings. Thus $\mathbf { A } = \mathbf { I }$ tends to reduce cross-token correlations (the off-diagonal penalty in $\mathcal { L } _ { \mathrm { s t } } )$ , while $\mathbf { A } = \mathbf { U } _ { C }$ improves geometric compatibility but usually densifies $\mathbf { G } ( \mathbf { A } )$

Define the data-dependent statistical gap and geometric mismatch

$$
\begin{aligned} { \Delta _ { \operatorname { s t } } } & { { } ~ \triangleq ~ \mathcal { L } _ { \operatorname { s t } } ( \mathbf { U } _ { C } ) - \mathcal { L } _ { \operatorname { s t } } ( \mathbf { I } ) , } \\ { \rho _ { C } } & { { } ~ \triangleq ~ \mathcal { L } _ { \operatorname { g e o } } ( \mathbf { I } ) = 1 - \frac { 1 } { K _ { b } } \langle \mathbf { I } , \mathbf { U } _ { C } \rangle _ { F } , } \\ \end{aligned}\tag{31}
$$

where $\Delta _ { \mathrm { s t } }$ measures how much statistical conditioning worsens when moving from vanilla to idct, and $\rho _ { C } \in [ 0 , 2 ]$ is the geometric penalty incurred by staying in coefficient coordinates.

Since $\mathcal { L } _ { \mathrm { g e o } } ( \mathbf { U } _ { C } ) = 0 \; \mathrm { b y } \; ( 8 )$ , subtracting $\mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { I } ; K _ { b } )$ from $\mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { U } _ { C } ; K _ { b } )$ yields

$$
\mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { U } _ { C } ; K _ { b } ) - \mathcal { L } _ { \operatorname { l e a r n } } ( \mathbf { I } ; K _ { b } ) = \frac { 1 } { K _ { b } ^ { 2 } } \mathop { \Delta _ { \operatorname { s t } } } - \mathop { \beta } \rho _ { C } .\tag{32}
$$

When $\Delta _ { \mathrm { s t } } > 0$ and $\rho _ { C } > 0$ , this two-candidate surrogate comparison admits a crossover threshold:

$$
\mathbf { A } ^ { \star } =  \begin{cases} { \mathbf { I } } & { \displaystyle \operatorname { i f } K _ { b } ^ { 2 } < \frac { \Delta _ { \operatorname { s t } } } { \beta \: \rho _ { C } } , } \\ { \mathbf { U } _ { C } } & { \displaystyle \operatorname { i f } K _ { b } ^ { 2 } > \frac { \Delta _ { \operatorname { s t } } } { \beta \: \rho _ { C } } . } \\ \end{cases}\tag{33}
$$

Equation (33) formalizes the intended comparison between I and $\mathbf { U } _ { C } ;$ **when** $K _ { b }$ **is extremely small**, the $\frac { 1 } { K _ { b } ^ { 2 } }$ -weighted statistical term dominates and vanilla is preferable; **when** $K _ { b }$ **is larger**, the geometric term dominates and idct becomes preferable. If $\Delta _ { \mathrm { s t } }   \leq   0$ or $\rho _ { C }   =   0 ,$ , Equation (32) should instead be read directly as the surrogate score difference, without a positive threshold. We therefore use the threshold only as a design heuristic for the two deployed coordinate candidates, not as a theorem over all rotations.

**Random rotation.** A Haar-random R typically densifies token correlations (large $\mathcal { L } _ { \mathrm { s t } } ( \mathbf { R } ) )$ and is nearly orthogonal to $\mathbf { U } _ { C }$ in high dimensions $( \langle { \bf R } , { \bf U } _ { C } \rangle _ { F }   \approx   0 )$ , so it is dominated by I in the small-K regime and by $\mathbf { U } _ { C }$ in the larger-K regime.

**Outcome.** We implement a simple, reproducible proxy of (33): for very small backbones we keep vanilla $( \mathbf { A } = \mathbf { I } )$ , and once the backbone reaches a modest size we switch to idct $( \mathbf { A } = \mathbf { U } _ { C } )$ . In the main experiments, this uses vanilla at $K _ { b } \in \{ 1 , 4 , 9 \}$ and idct at $K _ { b } = 1 6 ,$ corresponding to total budgets $K \in \{ 4 , 9 , 1 6 , 2 5 \}$

**Robustness of the threshold.** The numeric cutoff $K _ { b } { = } 1 6$ is not intended to be a universal constant. What should transfer is the criterion in Equation (32), which compares the statistical-conditioning gap against the geometric-compatibility gain. For a new dataset, encoder, or resolution, one can estimate $\Delta _ { \mathrm { s t } }$ and $\rho _ { C }$ on a small unlabeled calibration split and choose vanilla vs. idct by the sign of $\begin{array} { r } { \frac { 1 } { K _ { b } ^ { 2 } } \Delta _ { \mathrm { s t } } - \dot { \beta } \rho _ { C } } \end{array}$ . The deployed choices in the main experiments are consistent with this check: vanilla is better at c3s7 (94.0 vs. 90.9), whereas idct is better at c4s9 (95.2 vs. 93.2). Table 11 reports calibration results across three encoders and two data distributions.

## I Spatial residual domain

## I.1 Residual-domain motivation

Low-pass transform truncation is efficient for global structure but inevitably drops localized details. To motivate the spatial residual branch, first fix the DCT backbone induced by $( \bar { \mathbf { D } } _ { N } , \mathcal { S } _ { C } )$ and define the corresponding low-pass reconstruction in original token coordinates:

$$
\begin{aligned} { \mathcal { P } ( \mathbf { X } ) } & { { } \triangleq \mathbf { U } _ { \mathbf { D } } ^ { \top } \mathbf { P } _ { \mathcal { S } _ { C } } ^ { \top } \mathbf { P } _ { \mathcal { S } _ { C } } \mathbf { U } _ { \mathbf { D } } \mathbf { X } , } \\ { \mathbf { R } ( \mathbf { X } ) } & { { } \triangleq \mathbf { X } - \mathcal { P } ( \mathbf { X } ) , } \\ \end{aligned}\tag{34}
$$

where $\mathbf { U _ { D } }   =   \mathbf { D } _ { N } \otimes \mathbf { D } _ { N } ,   \mathcal { P } ( \mathbf { X } )$ is the retained low-pass component, and $\mathbf { R } ( \mathbf { X } )$ is the discarded residual. Even when the low-pass subspace has high average compressibility, task error can be dominated by localized components in this discarded residual. To decide the residual domain, consider a single-channel residual $\mathbf { r } \in \mathbb { R } ^ { L }$ with at most s nonzero spatial entries. For an orthonormal transform $\mathbf { U }   \in   \mathbb { R } ^ { L \times L }$ , define its coherence with the spatial basis as $\mu   =   \sqrt { L } \operatorname* { m a x } _ { i , j } | U _ { i j } |$ . By Cauchy–Schwarz, each coefficient obeys $| ( \mathbf { U } \mathbf { r } ) _ { i } | { \leq } ( \mu / \sqrt { L } ) \| \mathbf { r } \| _ { 1 } { \leq } \mu \sqrt { s / L } \| \mathbf { r } \| _ { 2 }$ . Squaring and summing over any m coordinates gives

$$
\operatorname* { m a x } _ { | \Omega | = m } \| ( \mathbf { U } \mathbf { r } ) _ { \Omega } \| _ { 2 } ^ { 2 } \leq \frac { m \mu ^ { 2 } s } { L } \| \mathbf { r } \| _ { 2 } ^ { 2 } ,\tag{35}
$$

where $\Omega \subseteq [ L ]$ indexes selected transform coordinates. For the orthonormal 2D DCT, $\mu \leq 2$ . When $m \mu ^ { 2 } s \ll L ,$ , even the best $m$ transform coefficients retain only a small fraction of the residual energy. This motivates Braco’s spatial branch, which directly pools localized evidence to complement the low-pass backbone.

## I.2 Residual-pooling implementation

This subsection records the residual-pooling and projection details summarized in Section 3.4. After the DCT backbone and budget-dependent coordinate organization produce $\mathbf { Z } _ { b }   \in   \mathbb { R } ^ { C ^ { 2 } \times D _ { v } }$ , a lightweight scorer outputs residual logits $\pmb { \ell } ^ { ( s ) } \in \mathbb { R } ^ { L }$ for each residual slot $s \in [ S ]$ . When enabled, a normalized gradient-energy bias on the token grid is added to these logits before sparsemax; equivalently, $\ell ^ { ( s ) }$ denotes the biased logits in that case. With sparsemax temperature $\tau > 0 ,$ the residual weights are

$$
\mathbf { w } ^ { ( s ) } = \operatorname { s p a r s e m a x } \Bigl ( \mathbf { \ell } ^ { ( s ) } / \tau \Bigr ) \: , \qquad \mathbf { 1 } ^ { \top } \mathbf { w } ^ { ( s ) } = 1 ,\tag{36}
$$

where sparsemax(·) maps logits to the probability simplex with sparse support. We anneal τ during training to encourage sharper spatial selection. The residual token is then the weighted spatial sum used in Equation (13).

After concatenating backbone and residual tokens,

$$
\mathbf { Z } = [ \mathbf { Z } _ { b } ; \mathbf { Z } _ { r } ] \in \mathbb { R } ^ { ( C ^ { 2 } + S ) \times D _ { v } } , \qquad \mathbf { H } _ { \operatorname { v i s } } = p _ { \operatorname { p r o j } } ( \operatorname { N o r m } ( \mathbf { Z } ) ) \thinspace ,\tag{37}
$$

where Norm(·) harmonizes token scales and $p _ { \mathrm { p r o j } }$ maps visual-token features into the LLM hidden size.

## J Additional Experiments and Reproducibility

This appendix follows the same evidence chain as the main text: Table 3 summarizes how each diagnostic motivates a Braco design choice and where the corresponding end-to-end check appears. We then clarify the diagnostic setup and operating regime, give the exact Braco configurations, modulelevel costs, larger-input results, training time, and hardware protocol. Unless otherwise stated, “Acc.” denotes the same Vanilla-normalized aggregate used in the main table.

## J.1 Compression diagnostics and operating regime

**Diagnostic interpretation.** The compact diagnostic figure is placed in the main text as Figure 4. This appendix section records how to read it and why the selected token budgets form the comparable extreme-compression regime. The maps visualize why a structured low-frequency DCT block is deployable: the retained coordinates cover the concentrated energy region, whereas the same structured block in spatial or random coordinates misses most evidence.

Table 3: Design-validation map. Each diagnostic identifies a failure mode, motivates a Braco design choice, and connects it to the corresponding end-to-end experiment.

| Design axis | Failure mode diagnosed | Braco choice | End-to-end confirmation |
| --- | --- | --- | --- |
| Retained subspace | Tiny structured budgets may discard task-relevant visual directions. | Use a DCT low-frequency backbone. | DCT has higher energy/readability in Figure 4; replacing it with spatial/Haar tokens drops Acc. in |
| Coordinate organization | can differ in optimization and coordinate rule. alignment. | Equal-information coordinates Use a budget-dependent | are validated in Appendix J.6. Figure 3c isolates this effect within the same retained subspace; wrong coordinates or random rotations reduce |
| Token identity | Transform coefficients no longer carry ordinary patch-position semantics. | Add basis-coordinate positional embeddings. | Acc. in Figure 5c. Replacing the basis-coordinate embedding with learned or 2D sine-cosine alternatives reduces Acc. in Figure 5b. |
| Local evidence | A pure low-pass backbone can Allocate a small spatial miss sparse localized evidence. residual budget. |  | The hybrid c2s5 interface outperforms backbone-only and residual-only variants in Figure 5a and Table 6. |
| Compressor overhead Learned resamplers can | recover accuracy while adding prompt-independent and module cost. | Keep the interface lightweight. | Braco matches QueCC-level Acc. with lower compressor latency/FLOPs in Tables 2 and 7. |

**Compressibility and readability protocol.** The energy maps in Figure 4 and the energy curves in Figure 3a are measured on frozen visual-token grids. After flattening the $N \times N$ token grid along the token axis, the token-axis second moment $\widetilde { \mathbf { M } } = \mathbb { E } [ \mathbf { X } \mathbf { X } ^ { \top } ]$ ] is used to compute the retained-energy ratio in Equation (3). We compare spatial, DCT, Haar, and random orthonormal bases under structured truncation, and include magnitude truncation as an adaptive top-K comparison that chooses the largest coefficients after seeing each representation. The KLT curve is reported as an oracle reference for the diagnostic distribution under the same K-coordinate budget; Braco does not use this fitted basis. It shows the headroom between fixed analytic bases and a fitted orthonormal basis.

The CelebA [Liu et al., 2015] results in Figures 4b and 4c provide a controlled readability diagnostic, separate from the learnability result in Figure 3c. The dataset provides visually grounded binary attributes, making it useful for testing whether frozen retained coordinates still support simple semantic readout at tiny budgets. For each basis and budget, we keep the visual encoder and compression map fixed and compare the retained-token representations under the same linear-probe setup, reporting both validation and test curves. The end-to-end VLM benchmarks in Table 1 remain the evidence for multimodal task performance.

**Learnability protocol.** Figure 3c uses the pretraining objective, not CelebA. We fix the lowfrequency DCT backbone subspace with $K _ { b } { \stackrel { \star } { = } } C ^ { 2 }$ , compare only subspace-preserving coordinate organizations (vanilla, idct, and randrot), and split the stream into train/dev at 0.99/0.01. We report time-to-threshold, defined as the first step where held-out dev cross-entropy falls below 2.50, together with the final dev loss. At $K _ { b } { = } 4 ,$ , only vanilla reaches the threshold (1718 steps), while idct and randrot plateau above it. $\mathrm { A t } \; K _ { b } { = } 1 6 ,$ idct reaches the same threshold in 707 steps versus 860 for vanilla and 719 for randrot; at $K _ { b } { = } 6 4$ , idct reaches it in 237 steps versus 590 for vanilla and 432 for randrot.

**Extreme-budget regime.** We treat compression ratios above 23× as the extreme-budget regime studied in this paper. The main table therefore uses $K \in \{ 2 5 , 1 6 , 9 , 4 \}$ , corresponding to 23×–144× compression from the 576-token LLaVA-v1.5 [Liu et al., 2024a] visual interface. We do not report K=1 or K=2 because these settings are not cleanly comparable across key baselines: QueCC is defined around square-grid outputs in its original setup and does not naturally support $K { = } 2 ,$ while K=1 is degenerate for Braco because the method contains both a structured backbone and a residual branch. We therefore set K=4 as the smallest comparable operating point and use Table 8 to study higher visual resolutions and larger effective compression ratios.

Table 4: Braco configurations used in the main table. $c \{ C \} s \{ S \}$ denotes a $C \times C$ low-frequency backbone and S spatial residual tokens; PE denotes the basis-coordinate positional embedding.

| Budget K | Config. | Backbone C<sup>2</sup> | Residual S | Coordinate org. | PE |
| --- | --- | --- | --- | --- | --- |
| 4 | c1s3 | 1 | 3 | vanilla | yes |
| 9 | c2s5 | 4 | 5 | vanilla | yes |
| 16 | c3s7 | 9 | 7 | vanilla | yes |
| 25 | c4s9 | 16 | 9 | idct | yes |

## J.2 Main Braco configurations

**Configuration interpretation.** Table 4 gives the exact Braco instantiation behind the main-table budgets. As the token budget increases, Braco expands the low-frequency backbone and keeps a small residual budget for localized evidence; only the 25-token setting uses the idct coordinate organization, matching the budget-dependent behavior discussed in the main text.

## J.3 Compression-module cost

We report module-level costs at the compression boundary used by each family of methods. The main compressor comparison is already reported in Table 2; this appendix adds stage-level and multi-budget breakdowns that are not shown in the main text.

**Stage-cost interpretation.** Table 5 decomposes Braco’s compressor into its four implementation stages. The transform and basis-coordinate embedding stages are small and nearly identical across the representative allocations; the residual pooling stage dominates the module cost, but remains at the GFLOP scale shown in the previous tables.

**Residual-only interpretation.** Table 6 complements the main ablation in Figure 5a. The pairwise contrasts make the complementarity explicit: adding five residual tokens to the same $\bar { C } { = } 2$ backbone raises accuracy from 85.7 (c2s0) to 93.2 (c2s5), while adding the same backbone to five residual-only tokens raises accuracy from 88.2 (c0s5) to 93.2 (c2s5) at essentially unchanged module FLOPs/latency. Residual-only variants (c0s5, c0s9) are therefore weaker and not cheaper overall, supporting Braco’s joint parameterized backbone plus spatial residual design.

Table 5: Analytic FLOPs decomposition of Braco stages. Values are reported in MFLOPs for the two representative allocations used in the main paper.

| Allocation | Step 1 | Step 2 | Step 3 | Step 4 |
| --- | --- | --- | --- | --- |
| c3s7 | 56.623 | 38.928 | 0 | 1236.293 |
| c4s9 | 56.623 | 38.928 | 0.262 | 1240.663 |

Table 6: Ablation cost: residual-only variants at the compressor boundary. Residual-only variants are weaker and not cheaper overall than the hybrid backbone–residual allocation.

| Method | Acc. (%) | FLOPs (G) | Latency (ms) | Peak memory (MB) |
| --- | --- | --- | --- | --- |
| c2s5 | 93.2 | 1.382 | 1.067 | 8.729 |
| c2s0 | 85.7 | 0.152 | 0.288 | 4.504 |
| c0s5 | 88.2 | 1.382 | 1.091 | 8.729 |
| c3s0 | 89.8 | 0.152 | 0.289 | 4.504 |
| c0s9 | 92.0 | 1.396 | 1.077 | 8.734 |

Table 7: Multi-budget Braco compressor cost. Peak memory varies little across retained-token budgets.

| Method | #Tokens | FLOPs (G) | Latency (ms) | Peak memory (MB) |
| --- | --- | --- | --- | --- |
| Braco | 4 | 1.375 | 1.060 | 8.727 |
| Braco | 9 | 1.382 | 1.067 | 8.729 |
| Braco | 25 | 1.396 | 1.197 | 8.734 |

Table 8: Generalization to larger visual-token inputs. FLOPs and latency include vision encoder, projector, and LLM prefill.

<table><tr><td>MethodLLM</td><td></td><td>Input tokens</td><td>Retain tokens</td><td colspan="7">GQA MMBEN MMBCN MME POPESQA VQAText MMVet Acc. FLOPs</td><td>(%)</td><td>(T)</td><td>Lat.</td><td>(ms)</td></tr><tr><td>Vanilla</td><td>Vicuna-7B</td><td>576</td><td>576</td><td>62.9</td><td>65.5</td><td></td><td>60.7 1785</td><td>85.7 69.7</td><td></td><td>58.0</td><td>32.8100.0</td><td></td><td>8.67</td><td>67.25</td></tr><tr><td>QueCC</td><td>Vicuna-7B</td><td>576</td><td>16 (36×)</td><td>59.0</td><td>63.1</td><td>54.6</td><td>1668</td><td>83.570.6</td><td></td><td>52.8</td><td>28.8 93.9</td><td></td><td>1.36</td><td>63.22</td></tr><tr><td>Braco</td><td>Vicuna-7B</td><td>576</td><td>16 (36×)</td><td>57.5</td><td>63.3</td><td>55.8</td><td>1704</td><td>82.4 69.5</td><td></td><td>51.9</td><td>29.8 94.0</td><td></td><td>1.25</td><td>40.59</td></tr><tr><td>Vanilla</td><td>Vicuna-7B</td><td>2880</td><td>2880</td><td>63.7</td><td>66.2</td><td>59.7</td><td>1701</td><td>86.6 67.8</td><td></td><td>64.1</td><td>31.2100.0</td><td></td><td>40.57261.08</td><td></td></tr><tr><td>QueCC</td><td>Vicuna-7B</td><td>2880</td><td>80 (36×)</td><td>62.0</td><td>65.1</td><td>57.5</td><td>1762</td><td>85.2 68.6</td><td></td><td>59.1</td><td>29.4 97.7</td><td></td><td>3.99</td><td>66.73</td></tr><tr><td>Braco</td><td>Vicuna-7B</td><td>2880</td><td>80 (36×)</td><td>61.8</td><td>66.0</td><td>58.8</td><td>1801</td><td>83.9 69.1</td><td></td><td>57.3</td><td>29.8</td><td>98.1</td><td>3.45</td><td>44.36</td></tr><tr><td>Vanilla</td><td>Qwen2.5-3B</td><td>729</td><td>729</td><td>63.5</td><td>74.7</td><td>73.5</td><td>1758</td><td>86.7 74.5</td><td></td><td>59.7</td><td>34.7 100.0</td><td></td><td>5.37</td><td>62.84</td></tr><tr><td>QueCC</td><td>Qwen2.5-3B</td><td>729</td><td>16 (46×)</td><td>53.8</td><td>51.6</td><td>50.1</td><td>1484</td><td>83.4 68.8</td><td></td><td>42.5</td><td>17.877.2</td><td></td><td>0.97</td><td>84.77</td></tr><tr><td>Braco</td><td>Qwen2.5-3B</td><td>729</td><td>16 (46×)</td><td>58.3</td><td>69.8</td><td>67.5</td><td>1723</td><td>83.6 75.6</td><td></td><td>53.3</td><td>28.7 93.1</td><td></td><td>0.96</td><td>49.56</td></tr><tr><td>Vanilla</td><td>Qwen2.5-3B</td><td>1024</td><td>1024</td><td>61.7</td><td>74.7</td><td>72.5</td><td>1809</td><td>84.5 74.9</td><td></td><td>62.9</td><td>34.4100.0</td><td></td><td>7.40</td><td>77.08</td></tr><tr><td>QueCC</td><td>Qwen2.5-3B</td><td>1024</td><td>16 (64×)</td><td>51.2</td><td>50.3</td><td>49.0</td><td>1356</td><td>72.569.0</td><td></td><td>42.0</td><td>18.7 74.0</td><td></td><td>1.18</td><td>83.95</td></tr><tr><td>Braco</td><td>Qwen2.5-3B</td><td>1024</td><td>16 (64×)</td><td>57.0</td><td>69.9</td><td>68.8</td><td>1744</td><td>81.6 74.2</td><td></td><td>54.0</td><td>28.2 92.6</td><td></td><td>1.10</td><td>52.04</td></tr><tr><td>Vanilla</td><td>Qwen2.5-3B</td><td>3645</td><td>3645</td><td>63.8</td><td>75.0</td><td>72.7</td><td>1836</td><td>88.1 75.1</td><td></td><td>65.7</td><td>37.8100.0</td><td></td><td>25.91240.66</td><td></td></tr><tr><td>QueCC</td><td>Qwen2.5-3B</td><td>3645</td><td>20 (182×)</td><td>50.0</td><td>41.1</td><td>39.4</td><td>1355</td><td>81.1 68.3</td><td></td><td>41.2</td><td>16.7</td><td>68.9</td><td></td><td>3.81 118.61</td></tr><tr><td>Braco</td><td>Qwen2.5-3B</td><td>3645</td><td>20 (182×)</td><td>57.6</td><td>69.9</td><td>66.8</td><td>1742</td><td>84.3 75.5</td><td></td><td>53.8</td><td>29.5 90.8</td><td></td><td></td><td>3.5088.64</td></tr></table>

**Multi-budget cost interpretation.** Table 7 shows that Braco’s standalone compressor overhead changes only mildly from 4 to 25 retained tokens, excluding the 16-token row already reported in the main compressor-cost table. This supports the main-text cost analysis: the deployed interface remains lightweight across the extreme budget range, with no large overhead increase at the larger operating points.

## J.4 Larger-input generalization and training time

We first report the complete larger-input accuracy and inference-cost comparison, then provide the corresponding wall-clock training time for the same two-stage recipe. These larger-input settings use the LLaVA-NeXT/AnyRes-style image pipeline [Li et al., 2024]: each high-resolution image is sliced into multiple visual views, which increases the number of vision-encoder tokens before compression while keeping the downstream compression interface unchanged.

**Larger-input interpretation.** Table 8 evaluates Braco along two axes: it remains effective when the LLaVA-NeXT/AnyRes-style input grows beyond the 576-token LLaVA setting, and it also transfers from Vicuna-7B [Chiang et al., 2023] to the smaller Qwen2.5-3B [Yang et al., 2024] backbone. In the Vicuna-7B setting, increasing the input from 576 to 2880 visual tokens raises the uncompressed full-pipeline cost from 8.67T FLOPs and 67.25ms to 40.57T FLOPs and 261.08ms. At the same 36× compression ratio, Braco improves normalized Acc. over QueCC (98.1 vs. 97.7), reduces FLOPs further (3.45T vs. 3.99T), and lowers latency from 66.73ms to 44.36ms.

The Qwen2.5-3B rows show that QueCC’s query-based compression is less favorable with a smaller LLM backbone: despite being close to Braco in the 576-token Vicuna-7B main comparison, QueCC drops to 77.2/74.0 Acc. at 729/1024 input tokens and 68.9 Acc. at 3645 tokens. A likely factor is that its prompt-conditioned compression queries provide a weaker semantic signal under a smaller LLM, while the query/downsampling module adds enough fixed cost that latency exceeds the uncompressed baseline at 729 and 1024 tokens (84.77/83.95ms vs. 62.84/77.08ms). Braco avoids this mismatch, keeping 93.1/92.6 Acc. at 46×/64× compression while remaining faster than the corresponding uncompressed baselines.

Table 9: Training time on 8 NVIDIA A100 GPUs. All entries use the same two-stage training recipe.

| Method | #Vision tokens | Pre-training | Instruction-tuning |
| --- | --- | --- | --- |
| Vanilla | 576 | 3.5h | 10h |
| QueCC | 16 (36×) | 0.7h | 7h |
| Braco | 16 (36×) | 0.4h | 6.5h |
| Vanilla | 2880 | 14h | 28h |
| QueCC | 80 (36×) | 1.1h | 8.2h |
| Braco | 80 (36×) | 1h | 7.5h |

The high-resolution, high-cost rows also clarify the practical significance of extreme compression. The 576-token setting mainly tests whether accuracy survives a very small retained-token budget; as the visual interface grows, the same small budget removes a much larger uncompressed prefill burden and therefore yields larger end-to-end latency and FLOP savings. Braco’s $1 8 2 \times  Q w e n 2 . 5$ 3B row still retains 90.8 Acc. while cutting full-pipeline cost from 25.91T FLOPs and 240.66ms to 3.50T FLOPs and 88.64ms, indicating that the lightweight backbone–residual interface remains useful when extreme compression is not just a benchmark stress test but a practical deployment need.

**Training-time interpretation.** Table 9 reports representative wall-clock training time under the shared two-stage recipe. Braco is consistently no slower than QueCC and is often faster, indicating that the lightweight interface does not introduce extra training burden despite adding transformdomain parameterization and residual pooling.

## J.5 Hardware scaling and measurement protocol

This subsection first states the shared measurement protocol used for the main LLaVA-v1.5-7B [Liu et al., 2024a] comparisons, then reports additional A100/A800 batch-scaling measurements.

**Metric and cost scope.** For a benchmark set $B ,$ the main-table aggregate is the Vanilla-normalized accuracy

$$
1 0 0 | \mathcal { B } | ^ { - 1 } \sum _ { b \in \mathcal { B } } s _ { b } / s _ { b } ^ { \operatorname { V a n i l l a } } ,\tag{38}
$$

where $s _ { b }$ is the method score on benchmark $b ,$ and $s _ { b } ^ { \mathrm { V a n i l l a } }$ is the corresponding uncompressed baseline score. The FLOPs and latency columns in Table 1 measure single-image full-pipeline prefill cost, from the vision encoder through the projector and LLM prefill.

**Training and inference details.** All main-table LLaVA-v1.5-7B [Liu et al., 2024a] numbers are produced by our own retraining and evaluation runs. For every compressor baseline and Braco budget, we train a budget-specific checkpoint with the LLaVA two-stage pipeline [Liu et al., 2024a]. For both stages, the optimizer, learning-rate schedule, and weight decay follow the public LLaVAv1.5-7B training recipe. Both pre-training and instruction-tuning are run for one epoch. In pre-training, the total batch size is 256 for 2181 steps, and the compressor/interface parameters and projector are trained while the vision encoder and LLM remain frozen. In instruction-tuning, the total batch size is 128 for 5198 steps, and the compressor/interface parameters, projector, and LLM are trained. The pre-training stage uses blip\_laion\_cc\_sbu\_558k; instruction-tuning uses llava\_v1\_5\_mix665k; both are the LLaVA-v1.5 data mixtures [Liu et al., 2024a]. We then run the same benchmark and cost-measurement scripts for each reproduced checkpoint. Latency is measured on NVIDIA A100 GPUs, with additional A800 scaling results in Figure 6 and Table 10. All inference costs are measured on a single GPU with a single image and a fixed-length prompt. Maintable latency and FLOPs are averaged over 100 measured prefill runs after 20 warmup iterations; latency uses CUDA events, and FLOPs use PyTorch-profiler estimates under the same input setting. The batch-scaling measurements in Figure 6 use the same prompt and implementation within each curve; their absolute batch-1 latency is not intended to be directly compared with benchmark latency in Table 1. We use CUDA 11.8, PyTorch 2.1.2, fp16 precision, 20 warmup iterations, and 100 measured runs.

![](images/page_22_chart_1.jpg)

![](images/page_22_chart_2.jpg)

Figure 6: Latency scaling curves on A100 and A800. Comparison of Braco and Vanilla across batch sizes. Braco consistently achieves lower latency than Vanilla, and both methods exhibit increasing latency as batch size grows. Vanilla runs out of memory (OOM) at batch size 128 and above, so its curves stop at batch size 64. Curves show mean latency, with shaded bands indicating standard deviation over repeated measurements. This batch-scaling profile uses the same measurement protocol within each curve and is intended for scaling comparison.

Table 10: Latency comparison across batch sizes on A100 and A800. Reported values are mean latency (ms) with standard deviation; OOM denotes Vanilla out-of-memory at batch size 128 and above.

(a) A100 latency comparison.

(b) A800 latency comparison.

| batch size | Braco | Vanilla |
| --- | --- | --- |
| 1 | 30.71 ± 0.39 | 61.98 ± 0.23 |
| 2 | 40.94 ± 0.12 | 112.75 ± 0.39 |
| 4 | 58.07 ± 0.52 | 216.80 ± 0.70 |
| 8 | 99.40 ± 0.43 | 430.66 ± 1.22 |
| 16 | 181.64 ± 0.54 | 843.89 ± 3.10 |
| 32 | 346.87 ± 0.55 | 1675.45 ± 3.43 |
| 64 | 677.89 ± 4.36 | 3321.49 ± 5.12 |
| 128 | 1343.33 ± 3.00 | OOM |
| 256 | 2684.58 ± 3.49 | OOM |
| 512 | 5434.79 ± 16.09 | OOM |

| batch size | Braco | Vanilla |
| --- | --- | --- |
| 1 | 30.25 ± 0.08 | 62.34 ± 0.21 |
| 2 | 41.04 ± 0.04 | 113.59 ± 0.40 |
| 4 | 57.84 ± 0.07 | 218.60 ± 0.49 |
| 8 | 99.06 ± 0.17 | 435.79 ± 1.54 |
| 16 | 181.82 ± 0.57 | 850.10 ± 3.14 |
| 32 | 350.15 ± 1.11 | 1677.62 ± 5.63 |
| 64 | 682.64 ± 1.57 | 3330.98 ± 11.51 |
| 128 | 1344.83 ± 4.94 | OOM |
| 256 | 2688.01 ± 7.88 | OOM |
| 512 | 5456.56 ± 20.90 | OOM |

**Compute-resource accounting.** Table 9 reports measured wall-clock training time for representative Vanilla, QueCC, and Braco runs on a cloud GPU platform with 8 NVIDIA A100 80 GB GPUs. Multiplying by the worker count gives the run-level training budgets: 108, 61.6, and 55.2 A100 GPU-hours for the 576-token Vanilla, QueCC, and Braco runs, respectively, and 336, 74.4, and 68 A100 GPU-hours for the corresponding 2880-token runs. We estimate total full-model training compute at approximately 4.5k A100 GPU-hours, covering the main and larger-input runs, additional training seeds, and extended comparisons.

The benchmark and cost measurements use the same single-GPU inference workers: Tables 1 and 8 report per-image full-pipeline prefill FLOPs and latency, and Tables 2 and 7 report compressorboundary peak memory. A800 80 GB resources are used only for additional batch-scaling latency in Figure 6 and Table 10. We recommend reserving approximately 2 TB of local storage for public checkpoints, LLaVA data mixtures, reproduced checkpoints, derived features, and logs; no methodspecific storage system is required. Preliminary debugging, calibration, and unused pilot variants used below 870 additional A100 GPU-hours and are accounted for separately from the full-model training estimate.

**Batch-scaling interpretation.** Table 10 gives the values behind Figure 6, with A100/A800 splits in Tables 10a and 10b; both GPUs show the same scaling trend.

## J.6 Functional rankings and cross-encoder calibration

**Compressibility rankings.** We evaluate four bases at each of six fixed budgets using a held-out two-layer MLP readout. The coefficients λ, β, γ are held fixed, and the readability term R uses only the probe-task training split. No reported VLM validation/test labels are used. All correlations are computed within a fixed budget. The mean within-budget Spearman correlation with held-out MLP accuracy is $\rho = 0 . 9 3$ for the combined compressibility score C in Equation (6), compared with 0.67 for the energy term E and 0.80 for the readability term $R ; C$ selects the best basis in all six budgets. In the fully retrained 16-token basis ablation and the 9-token comparison, the basis ranking induced by C agrees with the end-to-end ordering and selects the best basis at both budgets. The functional therefore guides basis selection across both nonlinear readout and full VLM training.

**Learnability rankings.** Across the coordinate candidates at $K _ { b } \: \in \: \{ 4 , 1 6 , 6 4 \} , \: \mathcal { L } _ { \operatorname { l e a r n } }$ in Equation (9) has mean within-budget Spearman correlation $\rho   =   0 . 8 8$ with held-out dev-loss AUC. At $K _ { b } = 4$ , only coefficient coordinates reach the held-out dev-loss target; at $K _ { b } = 1 6$ and 64, iDCT reaches the target 18% and 60% faster, respectively. Separately, the coefficient-versus-iDCT choice induced by Equation (32) matches the final-accuracy winner at $K _ { b } \in \{ 4 , 9 , 1 6 \}$ (c2s5/c3s7/c4s9), whereas the fixed random-rotation controls do not. These results connect the learnability objective to both optimization speed and final accuracy, supporting Braco’s budget-dependent coordinate design.

**Calibration protocol.** We evaluate the coordinate criterion in Equation (32) on CLIP ViT-L/14-336, SigLIP-SO400M/14-384 [Zhai et al., 2023], and SigLIP2-SO400M/16-512 [Tschannen et al., 2025]. For each encoder and dataset, we sample 1,024 unlabeled images without replacement in three seed-defined resamples (seeds 0/1/2), use the encoder’s native square preprocessing, and scan $C = 2 , \ldots , 1 6$ with $K _ { b } \stackrel { \star } { = } C ^ { 2 }$ . LLaVA-Pretrain (LLaVA-558K) determines the deployed threshold, while the DocVQA training split [Mathew et al., 2021] provides an OCR-heavy distribution-shift check. No captions or downstream labels are used, and $\beta , \gamma$ are fixed in the original CLIP setting and reused unchanged. We define $K _ { b } ^ { \star }$ as the first scanned budget for which the criterion prefers iDCT.

Table 11: Coordinate-rule calibration across encoders and distributions. Entries report the median crossover budget $K _ { b } ^ { \star }$ and its range across three resamples of 1,024 unlabeled images.

| Vision encoder / resolution | LLaVA-Pretrain Kb⋆ | DocVQA Kb⋆ |
| --- | --- | --- |
| CLIP ViT-L/14-336 | 16 (16-16) | 25 (16-25) |
| SigLIP-SO400M/14-384 | 64 (64-64) | 81 (64-81) |
| SigLIP2-SO400M/16-512 | 36 (36-36) | 49 (36-49) |

Table 11 shows that the calibration rule adapts to different encoder statistics while remaining stable across resamples. All three encoders yield identical thresholds across LLaVA-Pretrain resamples; under the DocVQA shift, the threshold moves by at most one scanned square budget. This gives Braco a practical, label-free adaptation procedure: estimate the crossover from the visual-interface training distribution, or use a small unlabeled sample from the target domain when the deployment distribution changes.

## J.7 Robustness to training seeds

**Repeated training.** We evaluate Braco and QueCC at 16/9/4 tokens, and Braco and TokenPacker at 25/16/9 tokens, with three matched training seeds per available method and budget. Within each seed, the methods share the base checkpoint, shuffled data order, and training schedule. Table 12 reports the sample mean and sample standard deviation of normalized Acc. across the three runs.

Table 12: Accuracy across three matched training seeds. Values are sample mean ± sample standard deviation. QueCC does not support 25 tokens on the fixed $2 4 \times 2 4$ lattice; TokenPacker is not included in the four-token repeated-training comparison.

| Tokens | Braco | QueCC | TokenPacker |
| --- | --- | --- | --- |
| 25 | 95.18 ± 0.10 | - | 94.24 ± 0.13 |
| 16 | 94.12 ± 0.10 | 93.88 ± 0.12 | 93.70 ± 0.15 |
| 9 | 93.29 ± 0.12 | 93.02 ± 0.14 | 91.48 ± 0.18 |
| 4 | 91.28 ± 0.15 | 91.35 ± 0.16 | - |

Braco preserves its accuracy advantage across three matched training runs: it leads QueCC at 16/9 tokens by 0.24/0.27 Acc. points and TokenPacker at 25/16/9 tokens by 0.94/0.42/1.81 points. The Braco and QueCC standard deviations at 16/9 tokens are at most 0.14, showing low run-to-run variation. At four tokens, the two methods remain effectively tied (a difference of −0.07), while Braco retains the substantial latency advantage reported in Table 1.

## K Limitations

Braco is evaluated primarily on LLaVA-family vision-encoder→LLM pipelines and standard singleimage multimodal benchmarks. This scope reflects the need for fair, fully reproducible comparisons: Braco and the learned baselines are trainable visual-interface modules, so matched comparisons require an open end-to-end training pipeline, including the training code/recipe, data mixture, and checkpoints needed to retrain each method under the same conditions. Its budget-dependent coordinate choice is calibrated for the tested encoders and resolutions, so new backbones, video inputs, dense localization tasks, domain-specific distributions, irregular region features, or dynamic visual tokens may require a small calibration sweep over the backbone–residual split, coordinate organization, or structured basis. The current study reports three-seed accuracy comparisons for the key Braco–QueCC and Braco–TokenPacker settings (Table 12), while the remaining accuracy comparisons use one trained checkpoint per setting.

## L Broader Impacts

This paper studies extreme visual-token compression for vision–language models and proposes a lightweight token coder that can reduce inference latency and memory footprint, enabling broader deployment on resource-constrained devices. Improved efficiency may also lower the energy cost of multimodal systems, but it could facilitate more scalable surveillance or automated content understanding when paired with high-capability models. We do not introduce new data sources or userfacing interaction mechanisms; the primary risks therefore mirror those of the underlying vision– language models. We encourage practitioners to follow existing responsible-deployment practices (e.g., data governance, access control, and misuse monitoring) when applying our method in sensitive settings.

## M Existing Assets and Licenses

We use public third-party models, training data, benchmarks, and baseline implementations only under their original licenses or terms of use, and this paper does not redistribute model weights, benchmark images, or dataset files. The LLaVA codebase and LLaVA-v1.5 model family [Liu et al., 2024a] are released with Apache-2.0 code, while the LLaVA-v1.5 and Vicuna-v1.5 [Chiang et al., 2023] model weights follow the Llama 2 Community License. The Qwen2.5-3B backbone [Yang et al., 2024] follows the Qwen Research License. The LLaVA pretraining subset follows the LAION/CC/SBU image-source licenses, and the LLaVA instruction mixtures are used under their posted dataset-card and source-dataset terms. For evaluation assets, we use the original benchmark releases and cite the corresponding papers: MMBench data is released under CC BY 4.0 [Liu et al., 2024b]; ScienceQA code is MIT-licensed and its dataset is CC BY-NC-SA 4.0 [Lu et al., 2022]; MM-Vet code is Apache-2.0 and its dataset is CC BY-NC 4.0 [Yu et al., 2024]; TextVQA/VQA annotations are available under CC BY 4.0 where applicable [Singh et al., 2019]; GQA/Visual Genome assets are available under CC BY 4.0 [Hudson and Manning, 2019]; and the POPE repository is MIT-licensed, with underlying MSCOCO-image terms where COCO images are used [Li et al., 2023b]. MME and any additional benchmark files are used under their posted release terms [Fu et al., 2023]. Baseline methods are cited in the related work and experiments; any official code or checkpoints used for reproduction are governed by their respective repository or model-card licenses, and methods without reusable licensed code are reimplemented from the paper description.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes].

Justification: The abstract and introduction describe the parameterization view, the Braco coder, and the empirical accuracy-efficiency results reported in the main experiments.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes].

Justification: The paper includes a limitations section describing the evaluated model families and single-image scope, the requirements for matched training comparisons, calibration needs in new settings, and the coverage of repeated-training comparisons.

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

Justification: The paper uses theory to define the token-parameterization problem and derive the compressibility and learnability diagnostics that guide Braco’s design. The methodology states the objects being optimized, and the appendix gives the assumptions and algebraic derivations behind the energy-retention, task-readability, coordinate-organization, and residual-domain terms.

Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes].

Justification: The paper discloses the information needed to understand and independently reimplement the main comparisons, including the model family, benchmarks, token budgets, Braco configurations, data mixtures, latency protocol, and shared LLaVA-v1.5 training recipe. Open access to code is addressed separately in the next checklist item.

## Guidelines:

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

Justification: Code and instructions for the main LLaVA experiments are available at [https://github.com/zrrraa/Braco](https://github.com/zrrraa/Braco), including implementation, training, evaluation, and data preparation.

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

Justification: The main text and appendix describe benchmarks, metrics, token budgets, Braco configurations, data mixtures, training stages, trainable modules, LLaVA-v1.5 optimizer/learning-rate/weight-decay recipe, hardware, software versions, and latency measurement protocol.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes].

Justification: Table 12 reports sample means and sample standard deviations across three matched training seeds for the key Braco–QueCC and Braco–TokenPacker comparisons. Within each seed, methods share the base checkpoint, shuffled data order, and training schedule. Table 11 reports median crossover budgets and ranges across three unlabeled calibration resamples. For systems measurements, the hardware-scaling figure and table report mean latency and standard deviations over repeated measurements. The coverage of repeated-training comparisons is stated in the limitations section.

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

Answer: [Yes].

Justification: The appendix reports A100/A800 80 GB cloud-GPU latency scaling, training time on 8 A100 GPUs, and an estimate of about 4.5k A100 GPU-hours for full-model training, including the main and larger-input runs, additional training seeds, and extended comparisons. It also reports CUDA/PyTorch versions, fp16 precision, peak-memory measurements, an approximate 2 TB storage requirement, calibration sample counts, and the preliminary or unused pilot-run compute budget.

## Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes].

Justification: The work studies efficient visual-token compression using standard public benchmarks and does not involve deceptive, privacy-invasive, or human-subject data collection.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes].

Justification: The paper includes a broader-impact discussion covering efficiency benefits, possible scaling of sensitive VLM applications, and responsible-deployment practices.

Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A].

Justification: The paper does not release a new high-risk pretrained model, image generator, or scraped dataset.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes].

Justification: Existing models, datasets, benchmarks, and baselines are cited in the related work and experiments, and the appendix lists the main model, training-data, benchmark, and baseline-implementation licenses or release terms. The paper does not redistribute third-party assets.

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

Answer: [Yes].

Justification: The Braco code is released under the Apache-2.0 license, with implementation, setup, training, and evaluation instructions in the public repository.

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

Justification: The paper does not involve human-subject research.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A].

Justification: The method does not use an LLM as a non-standard component beyond the evaluated VLM backbones.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.