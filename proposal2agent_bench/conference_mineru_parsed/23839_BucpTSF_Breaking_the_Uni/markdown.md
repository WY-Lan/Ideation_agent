# BucpTSF: Breaking the Uniform Computation Paradigm in Time-Series Forecasting

**Hua Wang** School of Computer and Artificial Intelligence Ludong University Yantai 264025, China hwa229@163.com

**Jinghao Lu** School of Computer and Artificial Intelligence Ludong University Yantai 264025, China ljh@m.ldu.edu.cn

**Fan Zhang**<sup>∗</sup> School of Computer Science and Technology Shandong Technology and Business University Yantai 264005, China zhangfan@sdtbu.edu.cn

## Abstract

Real-world time series typically exhibit non-uniform information density across temporal positions, frequency structures, and forecasting horizons: critical dynamics are concentrated in local segments, different frequency components carry different structural information, and different horizons require different modeling complexity. However, most existing methods still allocate computation approximately uniformly across these dimensions, leading to redundant computation in low-information regions and insufficient modeling of key patterns. To address this, we propose BucpTSF, an information-density-driven structured framework for time series forecasting. Specifically, BucpTSF reorganizes raw sequences into hierarchically heterogeneous multi-level token representations through informationdensity-aware temporal representation reorganization, captures key cross-token dependencies with low overhead via frequency-selective structured token interaction, and further introduces horizon-conditioned structured extrapolation to adaptively balance dynamic modeling and structural extrapolation bias for different horizons, thereby improving the accuracy and stability of long-term forecasting. Extensive experiments on real-world datasets demonstrate that BucpTSF achieves strong and competitive forecasting performance across diverse settings, supporting the effectiveness of structured non-uniform modeling for time-series forecasting. **Code Repository:** [https://github.com/SIXLJH/BucpTSF](https://github.com/SIXLJH/BucpTSF)

## 1 Introduction

Time series forecasting is a fundamental task in machine learning with important applications in domains such as energy, transportation, climate, and finance Lu et al. [2025], Wang et al. [2024a]. Recent advances in Transformers, patch-based modeling, and multi-scale representation learning have substantially improved the modeling of complex temporal dependencies Kim et al. [2024]. However, most existing methods still implicitly follow a uniform computation allocation paradigm, applying roughly the same modeling complexity across temporal positions, frequency structures, and forecasting horizons Zhang et al. [2026], Xiao et al. [2026a]. This assumption mismatches the structure of real-world time series, whose information density often varies significantly across local temporal regions, frequency scales, and prediction horizons. This raises a key question: can computation be preferentially allocated to more informative temporal tokens, frequency patterns, and horizons, rather than uniformly over the entire sequence Wang et al. [2026a], Yao et al. [2026], Xiao et al. [2026b]?

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author.</span></small>

Such non-uniformity is common in practice. In power and traffic forecasting, stable periodic trends often coexist with localized bursts, which are concentrated in a few critical periods; similarly, shortterm prediction relies more on complex local dynamics, whereas long-term prediction is more about smooth structural extrapolation Zhang et al. [2024], Xiao and Hou [2026]. As shown in Fig. 1, temporal information density is typically highly concentrated, with a small number of local windows carrying most informative dynamics; meanwhile, spectral importance is not necessarily aligned with spectral energy, and low-amplitude high-frequency components may still contain key predictive cues Song et al. [2024], Wang et al. [2026b]. Therefore, imposing uniform modeling complexity over the entire sequence and all horizons leads to redundant computation in low-information regions and insufficient modeling of key dynamics Jiao et al. [2026], Wang et al. [2026c], Zhou et al. [2026].

![](images/page_1_chart_2.jpg)

Figure 1: Left: Temporal information density is highly non-uniform, with a small fraction of local windows carrying most informative dynamics. Right: Spectral importance is not equivalent to spectral energy, and low-energy high-frequency components may still provide critical forecasting cues.

To address this issue, we propose BucpTSF (Breaking the Uniform Computation Paradigm for Time-Series Forecasting), an information-density-driven structured forecasting framework. BucpTSF realizes non-uniform computation allocation through three complementary stages. First, it reorganizes raw sequences into hierarchically heterogeneous multi-level token representations. Second, it performs frequency-selective token interaction in the spectral domain to capture structurally meaningful dynamic dependencies. Third, it uses horizon-conditioned structured extrapolation to adaptively balance expressive dynamic modeling and extrapolation bias, improving the stability and generalization of long-term forecasting.

In summary, our key contributions are as follows:

• We identify the implicit uniform computation allocation assumption in existing time-series forecasting models and argue for allocating modeling capacity according to temporal, spectral, and horizon-wise information density.

• We propose BucpTSF, which implements non-uniform computation allocation via temporal representation reorganization, frequency-selective structured token interaction, and horizonconditioned structured extrapolation.

Extensive experiments on more than ten public real-world datasets demonstrate that BucpTSF achieves strong and competitive forecasting performance across diverse longterm and short-term forecasting settings, while comprehensive ablation studies validate the complementary contributions of the proposed components.

## 2 Related Work

Prior work related to BucpTSF mainly falls into three lines: temporal representation reorganization, structured and frequency-aware token interaction, and horizon-aware forecasting. A more comprehensive discussion is provided in Appendix.

**Temporal Representation Reorganization for Time-Series Forecasting** Existing forecasting methods improve input representations through decomposition, rearrangement, and tokenization. Autoformer and TimesNet show that restructuring raw sequences into more structured spaces can ease pattern disentanglement and temporal modeling Wu et al. [2021, 2022]. PatchTST, iTransformer, and TimeXer further demonstrate that the definition and organization of tokens strongly affect forecasting performance and information integration efficiency Nie et al. [2022], Liu et al. [2023a], Wang et al. [2024a]. WaveToken goes one step further by treating tokenization itself as a core modeling component in a wavelet-based time–frequency space Masserano et al. [2025]. Different from these methods, BucpTSF reorganizes raw sequences into hierarchically heterogeneous tokens to explicitly support subsequent non-uniform computation allocation.

**Structured and Frequency-Aware Token Interaction** A second line of work focuses on making token interaction more structured and efficient. Informer and Pyraformer reduce the cost of dense attention through sparse or organized connectivity patterns Zhou et al. [2021], Liu et al. [2021]. ETSformer and FEDformer incorporate temporal priors or frequency-domain modeling into token interaction, while Fredformer highlights the frequency bias of Transformer-based forecasting models toward dominant low-frequency components Woo et al. [2022], Zhou et al. [2022], Piao et al. [2024]. Pathformer further introduces adaptive pathways for structured multi-scale interaction Chen et al. [2024]. In contrast, BucpTSF adopts a lightweight interaction operator with explicit spectral selectivity, aiming to concentrate modeling capacity on more informative cross-token dependencies.

**Horizon-Aware Forecasting and Structured Extrapolation** Recent long-horizon forecasting methods also suggest that different forecasting steps may not require the same prediction complexity. DLinear and TSMixer show that strong forecasting performance can arise from simple prediction heads or lightweight backbones when the inductive bias is appropriate Zeng et al. [2023], Ekambaram et al. [2023]. FITS, MixLinear, and OLinear further support the value of compact and structured extrapolation, especially for long-range forecasting Xu et al. [2023], Ma et al. [2024], Yue et al. [2025]. However, these methods typically apply a largely uniform prediction form across all horizons. BucpTSF instead explicitly introduces horizon-conditioned structured extrapolation, allowing the balance between dynamic modeling and structural extrapolation to vary with the forecasting horizon.

## 3 Method

## 3.1 Problem Formulation and Method Overview

Given a multivariate time series $\begin{aligned} { \mathbf { X } = \{ x _ { 1 } , x _ { 2 } , \ldots , x _ { L } \} \in \mathbb { R } ^ { L \times C } } \\ \end{aligned}$ of length L with C variables, where $x _ { t }   \in   \mathbb { R } ^ { C }$ denotes the multivariate observation at time step t, the goal of time-series forecasting is to predict the values of the next H time steps from the historical observations X, yielding the forecast sequence $\begin{aligned} { \hat { \mathbf { Y } } = \{ \hat { x } _ { L + 1 } , \hat { x } _ { L + 2 } , \ldots , \hat { x } _ { L + H } \} \in \mathbb { R } ^ { H \times C } } \\ \end{aligned}$ . Formally, this corresponds to learning a mapping $f _ { \theta } : \mathbb { R } ^ { L \times C } \rightarrow \mathbb { R } ^ { H \times C }$ such that $\hat { \mathbf { Y } } = f _ { \theta } ( \mathbf { X } )$ , where θ denotes the model parameters.

Most existing forecasting methods use approximately uniform modeling complexity across temporal positions, frequency structures, and forecasting horizons, whereas real-world time series are typically highly non-uniform along these dimensions. This motivates allocating representation, interaction, and prediction capacity according to the information density of different structural components.

As illustrated in Fig. 2, BucpTSF is an information-density-driven structured forecasting framework with three stages: **(1) Information-Density-Aware Temporal Representation Reorganization**, which converts raw sequences into hierarchically heterogeneous tokens through multi-resolution decomposition, patching, and tokenization; **(2) Frequency-Selective Structured Token Interaction**, which emphasizes informative cross-token dependencies via frequency-selective interactions; and **(3) Horizon-Conditioned Structured Extrapolation**, which adaptively balances a high-capacity dynamic branch and a low-complexity structured extrapolation branch across forecasting horizons.

![](images/page_3_image_1.jpg)

Figure 2: Overview of BucpTSF, which allocates computation non-uniformly through representation reorganization, structured token interaction, and horizon-conditioned extrapolation.

## 3.2 Information-Density-Driven Computation Allocation Principle

As illustrated in Fig. 3, forecasting-relevant structure varies across temporal locations, spectral modes, and prediction horizons. This motivates a design preference to allocate effective modeling capacity according to structural informativeness:

$$
C ( t , s , h ) \propto I ( t , s , h ) ,\tag{1}
$$

where t, s, and h index temporal position, frequency scale, and horizon, respectively. Equation (1) is a conceptual architectural principle, not a fitted proportionality constraint: I(t, s, h) is neither directly observed nor explicitly supervised, and no uniquely identifiable density ground truth is assumed.

BucpTSF implements this preference with three differentiable structural proxies: RR reorganizes multiresolution temporal tokens, FSI learns frequency-dependent interaction strengths over those tokens, and HSE changes the relative contribution of nonlinear dynamics and structured extrapolation across future steps. Accordingly, C(t, s, h) refers to effective representational capacity, interaction strength, and prediction bias, not per-sample floating-point operations. For fixed input and prediction lengths, BucpTSF uses a fixed computational graph without token pruning, early exit, or conditional execution; its FLOPs do not adapt to individual samples. The alignment of RR/FSI responses with independently measured predictive utility is examined in Appendix B.9.

## 3.3 Information-Density-Aware Temporal Representation Reorganization

To expose the structural heterogeneity entangled in the raw temporal domain, we first map the input sequence into a hierarchical representation space via a reversible multiresolution transform.

![](images/page_4_image_0.jpg)

Figure 3: Motivation and principle of BucpTSF. (a) Uniform computation allocation applies similar complexity to all structures, causing wasted computation and weak modeling of critical dynamics. (b) Information density in real-world time series is non-uniform across temporal, spectral, and horizon dimensions. (c) BucpTSF reallocates model capacity through representation reorganization, structured token interaction, and horizon-conditioned extrapolation.

For the input sequence $\mathbf { X } \in \mathbb { R } ^ { L \times C }$ , we define a reversible multiresolution transform

$$
\mathcal { T } : \mathbb { R } ^ { L \times C } \to \left\{ \mathbf { Z } _ { 0 } , \mathbf { Z } _ { 1 } , \ldots , \mathbf { Z } _ { K } \right\} ,\tag{2}
$$

which yields

$$
( \mathbf { Z } _ { 0 } , \mathbf { Z } _ { 1 } , \ldots , \mathbf { Z } _ { K } ) = \mathcal { T } ( \mathbf { X } ) .\tag{3}
$$

Here, $\mathbf { Z } _ { 0 } \in \mathbb { R } ^ { L _ { 0 } \times C }$ denotes the low-frequency approximation component that captures the dominant long-range trend, while $\mathbf{Z}_{k} \in \mathbb{R}^{L_{k} \times C} \left( \bar{k} = 1, \ldots, K \right)$ denotes the high-frequency detail component at the k-th level, capturing local fluctuations and transient variations at different scales. This decomposition separates the raw sequence into subspaces with different structural complexity.

For unified modeling, we further apply patchification to each resolution component. For the k-th component $\mathbf { Z } _ { k } ,$ , the i-th patch is defined as

$$
\mathbf { P } _ { k , i } = \mathbf { Z } _ { k } [ i : i + p , : ] \in \mathbb { R } ^ { p \times C } ,\tag{4}
$$

where p denotes the patch length and i denotes the starting temporal index. We then project each patch into a shared latent space:

$$
\mathbf { E } _ { k , i } = \operatorname { v e c } ( \mathbf { P } _ { k , i } ) W _ { e } + b _ { e } ,\tag{5}
$$

where $W _ { e } \in \mathbb { R } ^ { ( p C ) \times d }$ is the patch embedding matrix, $b _ { e } \in \mathbb { R } ^ { d }$ is the bias term, and d denotes the token embedding dimension.

The resulting token sequence at the k-th resolution is

$$
\mathbf { E } _ { k } = \{ \mathbf { E } _ { k , 1 } , \mathbf { E } _ { k , 2 } , \ldots , \mathbf { E } _ { k , N _ { k } } \} \in \mathbb { R } ^ { N _ { k } \times d } ,\tag{6}
$$

where $N _ { k }$ denotes the number of tokens at the k-th resolution. The entire input sequence is therefore reorganized into a hierarchical token set

$$
\mathcal { E } = \{ \mathbf { E } _ { 0 } , \mathbf { E } _ { 1 } , \ldots , \mathbf { E } _ { K } \} .\tag{7}
$$

This reorganization disentangles low- and high-frequency structures and provides a unified multi-scale token interface for subsequent structured interaction and prediction.

## 3.4 Frequency-Selective Structured Token Interaction

After representation reorganization, we obtain hierarchical token sequences at different resolutions, $\mathcal { E } = \{ \widetilde { \mathbf { E } _ { 0 } } , \ldots , \mathbf { E } _ { K } \}$ . Instead of performing dense pairwise interaction among all tokens, we model their dependencies through a frequency-selective operator, since relations among patch-level tokens often exhibit structured periodic and modulation patterns.

For a token sequence at an arbitrary resolution level,

$$
\mathbf { E } \in \mathbb { R } ^ { N \times d } ,\tag{8}
$$

where N denotes the number of tokens at that level and d denotes the token embedding dimension, we first apply a discrete Fourier transform along the token dimension to obtain the frequency representation

$$
\mathbf { F } = { \mathcal { F } } ( \mathbf { E } ) ,\tag{9}
$$

where $\mathcal { F } ( \cdot )$ denotes the Fourier transform operator and $\mathbf { F } \in \mathbb { C } ^ { N \times d }$ is the complex-domain spectral representation.

In the frequency domain, we introduce a learnable complex filter

$$
H \in \mathbb { C } ^ { N \times 1 } ,\tag{10}
$$

which is broadcast along the embedding dimension, and modulate the spectrum via

$$
\mathbf { F } ^ { \prime } = H \odot \mathbf { F } ,\tag{11}
$$

where $\odot$ denotes element-wise multiplication. This filter emphasizes informative frequency modes and suppresses weak or noisy ones, thereby focusing interaction capacity on structurally meaningful inter-token dependencies.

We then map the modulated spectrum back to the token space and take its real part:

$$
\mathbf { E } ^ { \prime } = \operatorname { R e } \bigl ( \mathcal { F } ^ { - 1 } ( \mathbf { F } ^ { \prime } ) \bigr )   ,\tag{12}
$$

where $\mathcal { F } ^ { - 1 } ( \cdot )$ denotes the inverse Fourier transform. To preserve the original token information and improve training stability, we further adopt a residual update

$$
\tilde { \mathbf { E } } = \mathbf { E } + \alpha ( \mathbf { E } ^ { \prime } - \mathbf { E } ) ,\tag{13}
$$

where α is a learnable scalar coefficient controlling the strength of frequency interaction.

Unlike Fourier processing applied directly to raw series, FSI modulates modes along the token axis after multiresolution reorganization and restores the resulting token representation through an inverse transform and residual update. The Fourier transform and complex filtering are established operators; the contribution here is their role in structured inter-token interaction within the coordinated RR–FSI–HSE framework, rather than a new transform or a sample-dependent hard-selection rule.

## 3.5 Horizon-Conditioned Structured Extrapolation

After representation reorganization and structured token interaction, the model already has strong temporal representations. However, different forecasting horizons require different prediction complexity: short horizons depend more on complex local dynamics, whereas long horizons benefit more from smooth structural extrapolation. We therefore introduce a horizon-conditioned structured extrapolation mechanism to adaptively balance these two predictive biases.

Let the backbone output after the above modules be

$$
\mathbf { Y } _ { b } \in \mathbb { R } ^ { H \times C } ,\tag{14}
$$

where $\mathbf { Y } _ { b }$ denotes the nonlinear prediction for the next H time steps. Owing to its strong expressiveness, this branch is better suited for modeling short-term complex dynamics and nonlinear multiscale patterns.

We additionally introduce a low-rank structured extrapolation branch:

$$
\mathbf { Y } _ { l } = W _ { u } W _ { d } \mathbf { X } ,\tag{15}
$$

where $W _ { d }   \in   \mathbb { R } ^ { r \times L }$ is a down-projection matrix, $W _ { u }   \in   \mathbb { R } ^ { H \times r }$ is an up-projection matrix, and r denotes the low-rank dimension with $r \ll \operatorname* { m i n } ( L , H )$ . Accordingly, $\mathbf { Y } _ { l } ^ { \mathbf { T } } \dot { \in } \mathbb { R } ^ { \check { H } \times C }$ is the prediction produced by the structured extrapolation branch. Compared with the nonlinear backbone, this branch favors smoother forecasts with stronger inductive bias and is therefore more suitable for distant horizons.

To adapt the predictive bias across horizons, we define a monotonically increasing gating function

$$
\beta ( h ) = 1 - \operatorname { e x p } ( - \lambda h ) , \qquad h \in \{ 1 , 2 , \ldots , H \} ,\tag{16}
$$

where $\lambda \geq 0$ is a learnable nonnegative parameter. Since $\beta ( h )$ increases with $h ,$ the model relies more on the backbone at near horizons and gradually increases the contribution of the structured extrapolation branch at far horizons.<sup>2</sup>

The parameter λ is learned for each dataset–horizon configuration, whereas $\beta ( h )$ is monotone only within that fixed configuration. This structural prior does not imply monotonic error reductions as the prediction horizon grows, nor is a monotone gate necessarily optimal for every process. Appendix B.10 reports the learned gate behavior for ETTh1 and Traffic.

The final prediction is

$$
\hat { \mathbf { Y } } = ( \mathbf { 1 } - \mathbf { \beta } ) \odot \mathbf { Y } _ { b } + \mathbf { \beta } \odot \mathbf { Y } _ { l } ,\tag{17}
$$

where $\boldsymbol { \beta } \in \mathbb { R } ^ { H \times 1 }$ is the horizon-wise gating vector composed of $\beta ( h )$ and broadcast along the variable dimension, and $\odot$ denotes element-wise scaling. This fusion yields horizon-varying predictive complexity and completes non-uniform computation allocation at the prediction level.

## 4 Experiments

We evaluate **BucpTSF** on multiple benchmarks covering long-term forecasting and short-term traffic forecasting, with diverse dynamic complexity and variable scales. We further conduct ablation studies and targeted analyses to examine the roles of representation reorganization, structured token interaction, and horizon-conditioned prediction. For representative datasets, we also evaluate BucpTSF under three random seeds, with standard deviations no larger than 0.002, as reported in Appendix B.8. <sup>3</sup>

## 4.1 Experimental Setup and Baselines

**Datasets.** We conduct experiments on three representative settings: (1) standard long-term forecasting benchmarks, including ETT, Weather, Electricity, and Traffic; (2) low-dimensional datasets with complex dependency structures; and (3) short-term traffic forecasting benchmarks, including the PeMS series.

**Baselines.** For long-term forecasting, we compare BucpTSF with recent strong baselines, including TimeBase Huang et al. [2025], AMD Hu et al. [2025], SparseTSF Lin et al. [2024], TimeMixer Wang et al. [2024b], iTransformer Liu et al. [2023b], DeformableTST Luo and Wang [2024], and PatchTST Nie et al. [2022]. For short-term traffic forecasting, we follow the standard evaluation protocol and compare against representative methods. We adopt mean squared error (MSE) and mean absolute error (MAE) as the main evaluation metrics.

**Result provenance.** For Table 1, the TimeBase and SparseTSF entries are published comparisons reported by TimeBase, AMD is taken from its official results, and the other baseline entries follow the TimeBridge Liu et al. [2024] comparison. Baselines in Table 2 are published comparisons reported by TimeBase. For the PEMS results in Table 3, we independently reproduced all compared models using the same preprocessing, splits, look-back/prediction lengths, metrics, and evaluation pipeline. Published baseline values should not be interpreted as runs reproduced in our environment.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>We compare alternative horizon gating functions, including uniform, linear, and MLP-based gates, in Appendix B.5.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>The selection of hyperparameters and the details of all datasets are presented in the appendix B.</span></small>

Table 1: Long-term forecasting performance on traditional datasets, averaged over prediction lengths H ∈ {96, 192, 336, 720}. The best results are highlighted in bold.

<table><tr><td rowspan="3">Models</td><td rowspan="3">H</td><td colspan="2">Ours</td><td colspan="2"> $2 0 2 5 ( l _ { \mathrm { w c i g h t } } )$ </td><td colspan="2"> $2 0 2 4 ( l _ { \mathrm { w c i g h t } } )$ </td><td colspan="2">2025</td><td colspan="8">2023-2024</td></tr><tr><td colspan="2">BucpTSF</td><td colspan="2">TimeBase</td><td colspan="2">SparseTSF</td><td colspan="2">AMD</td><td colspan="2">iTransformer</td><td colspan="2">DeformableTST</td><td colspan="2">TimeMixer</td><td colspan="2">PatchTST</td></tr><tr><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td></tr><tr><td>ETTm1</td><td>Avg</td><td>0.343</td><td>0.373</td><td>0.357</td><td>0.381</td><td>0.362</td><td>0.384</td><td>0.347</td><td>0.376</td><td>0.362</td><td>0.391</td><td>0.348</td><td>0.383</td><td>0.356</td><td>0.380</td><td>0.353</td><td>0.376</td></tr><tr><td>ETTm2</td><td>Avg</td><td>0.250</td><td>0.311</td><td>0.251</td><td>0.314</td><td>0.253</td><td>0.317</td><td>0.254</td><td>0.316</td><td>0.269</td><td>0.329</td><td>0.257</td><td>0.319</td><td>0.257</td><td>0.318</td><td>0.256</td><td>0.317</td></tr><tr><td>ETTh1</td><td>Avg</td><td>0.384</td><td>0.414</td><td>0.396</td><td>0.415</td><td>0.407</td><td>0.419</td><td>0.407</td><td>0.424</td><td>0.439</td><td>0.448</td><td>0.404</td><td>0.423</td><td>0.427</td><td>0.441</td><td>0.413</td><td>0.434</td></tr><tr><td>ETTh2</td><td>Avg</td><td>0.328</td><td>0.381</td><td>0.347</td><td>0.398</td><td>0.344</td><td>0.387</td><td>0.351</td><td>0.392</td><td>0.374</td><td>0.406</td><td>0.328</td><td>0.377</td><td>0.349</td><td>0.397</td><td>0.324</td><td>0.381</td></tr><tr><td>WTH</td><td>Avg</td><td>0.219</td><td>0.254</td><td>0.219</td><td>0.263</td><td>0.244</td><td>0.286</td><td>0.223</td><td>0.263</td><td>0.233</td><td>0.271</td><td>0.222</td><td>0.262</td><td>0.226</td><td>0.264</td><td>0.226</td><td>0.264</td></tr><tr><td>Traffic</td><td>Avg</td><td>0.385</td><td>0.265</td><td>0.418</td><td>0.279</td><td>0.414</td><td>0.280</td><td>0.394</td><td>0.272</td><td>0.397</td><td>0.282</td><td>0.391</td><td>0.278</td><td>0.409</td><td>0.279</td><td>0.391</td><td>0.264</td></tr><tr><td>ECL</td><td>Avg</td><td>0.157</td><td>0.250</td><td>0.167</td><td>0.258</td><td>0.168</td><td>0.262</td><td>0.159</td><td>0.254</td><td>0.164</td><td>0.261</td><td>0.161</td><td>0.261</td><td>0.185</td><td>0.284</td><td>0.159</td><td>0.253</td></tr></table>

Table 2: The long-term prediction performance of BucpTSF on low-dimensional datasets

<table><tbody><tr><td rowspan="2">Models</td><td rowspan="2">H</td><td colspan="2">BucpTSF(ours)</td><td colspan="2">TimeBase</td><td colspan="2">SparseTSF</td><td colspan="2">TimeMixer</td><td colspan="2">FITS</td><td colspan="2">iTransformer</td><td colspan="2">DLinear</td><td colspan="2">PatchTST</td></tr><tr><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td></tr><tr><td>AQshunyi</td><td>Avg</td><td>0.669</td><td>0.490</td><td>0.675</td><td>0.506</td><td>0.760</td><td>0.546</td><td>0.736</td><td>0.536</td><td>0.763</td><td>0.548</td><td>0.723</td><td>0.520</td><td>0.757</td><td>0.572</td><td>0.691</td><td>0.503</td></tr><tr><td>AQWan</td><td>Avg</td><td>0.771</td><td>0.481</td><td>0.779</td><td>0.499</td><td>0.826</td><td>0.526</td><td>0.822</td><td>0.521</td><td>0.813</td><td>0.519</td><td>0.843</td><td>0.538</td><td>0.883</td><td>0.560</td><td>0.810</td><td>0.513</td></tr><tr><td>CzeLan</td><td>Avg</td><td>0.207</td><td>0.247</td><td>0.225</td><td>0.262</td><td>0.241</td><td>0.292</td><td>0.234</td><td>0.282</td><td>0.250</td><td>0.304</td><td>0.245</td><td>0.297</td><td>0.242</td><td>0.290</td><td>0.229</td><td>0.276</td></tr><tr><td>Temp</td><td>Avg</td><td>0.181</td><td>0.333</td><td>0.187</td><td>0.338</td><td>0.295</td><td>0.413</td><td>0.302</td><td>0.423</td><td>0.315</td><td>0.442</td><td>0.302</td><td>0.423</td><td>0.292</td><td>0.418</td><td>0.291</td><td>0.406</td></tr><tr><td>Wind</td><td>Avg</td><td>0.933</td><td>0.695</td><td>0.940</td><td>0.709</td><td>1.014</td><td>0.737</td><td>1.044</td><td>0.758</td><td>1.023</td><td>0.746</td><td>1.025</td><td>0.748</td><td>1.018</td><td>0.739</td><td>0.968</td><td>0.703</td></tr></tbody></table>

## 4.2 Long-Term Time-Series Forecasting

As shown in Table 1 and Table 2, BucpTSF achieves strong and competitive forecasting performance across diverse long-term forecasting benchmarks, attaining the best results on multiple datasets while remaining comparable to the strongest baselines on others. These results suggest that coordinating heterogeneous temporal representations, frequency-selective interactions, and horizon-conditioned extrapolation can effectively capture diverse temporal dynamics. The favorable performance on both standard benchmarks and low-dimensional datasets further indicates that the proposed framework is applicable across different variable scales and dependency structures. Overall, the results provide empirical support for structured non-uniform modeling as an effective approach to long-term timeseries forecasting.

## 4.3 Short-Term Time-Series Forecasting

As shown in Table 3, BucpTSF achieves the best or highly competitive results on short-term forecasting tasks across multiple datasets. On traffic benchmarks such as PEMS, which feature strong high-frequency dynamics, complex short-range dependencies, and pronounced cross-variable coupling, BucpTSF more effectively captures critical local patterns by allocating modeling capacity according to information density across temporal regions, frequency structures, and forecasting horizons. These results further demonstrate that the proposed non-uniform computation allocation mechanism is effective not only for long-horizon extrapolation, but also for multivariate short-term forecasting with complex local dynamics.

Table 3: Short-term forecasting performance on the PEMS datasets, averaged over prediction lengths H ∈ {12, 24, 48, 96}. The best results are highlighted in bold.

<table><tbody><tr><td rowspan="2">Models</td><td rowspan="2">H</td><td colspan="2">BucpTSF</td><td colspan="2">Twins*</td><td colspan="2">itrans*</td><td colspan="2">RLinear</td><td colspan="2">PatchTST</td><td colspan="2">Cross*</td><td colspan="2">TiDE</td><td colspan="2">TimesNet</td></tr><tr><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td></tr><tr><td>PEMS03</td><td>Avg</td><td>0.090</td><td>0.195</td><td>0.109</td><td>0.219</td><td>0.116</td><td>0.226</td><td>0.495</td><td>0.472</td><td>0.180</td><td>0.304</td><td>0.169</td><td>0.272</td><td>0.376</td><td>0.379</td><td>0.159</td><td>0.262</td></tr><tr><td>PEMS04</td><td>Avg</td><td>0.097</td><td>0.203</td><td>0.111</td><td>0.219</td><td>0.121</td><td>0.232</td><td>0.526</td><td>0.491</td><td>0.195</td><td>0.307</td><td>0.209</td><td>0.317</td><td>0.353</td><td>0.420</td><td>0.130</td><td>0.241</td></tr><tr><td>PEMS07</td><td>Avg</td><td>0.089</td><td>0.192</td><td>0.094</td><td>0.196</td><td>0.100</td><td>0.204</td><td>0.505</td><td>0.478</td><td>0.211</td><td>0.303</td><td>0.235</td><td>0.315</td><td>0.380</td><td>0.440</td><td>0.125</td><td>0.226</td></tr><tr><td>PEMS08</td><td>Avg</td><td>0.122</td><td>0.198</td><td>0.133</td><td>0.222</td><td>0.151</td><td>0.234</td><td>0.529</td><td>0.487</td><td>0.280</td><td>0.321</td><td>0.268</td><td>0.307</td><td>0.441</td><td>0.464</td><td>0.193</td><td>0.271</td></tr></tbody></table>

\* indicates a Transformer-based model.

## 4.4 Ablation Study

As shown in Table 4 and Fig. 4, RR, FSI, and HSE each improve over Base, their pairwise combinations yield further gains, and the complete model performs best on all four ablation datasets. The uniform variants remain weaker than the full model, supporting the benefit of heterogeneous representation, interaction, and horizon-specific fusion beyond module stacking. Fig. 4(C) shows positive but non-monotonic gains across all 16 evaluated dataset–horizon settings. Relative to Base,

BucpTSF reduces average MSE by 16.3%, 14.9%, 9.6%, and 46.4% on ETTh1, ETTm1, AQWan, and PEMS03, respectively. Fig. 4(D) illustrates the accuracy–complexity trade-off; the associated complexity index should not be confused with input-dependent FLOPs.

**Mechanistic and resource checks.** To evaluate whether the structural proxies respond to useful forecasting evidence, we measure the loss increase when temporal regions or spectral modes are occluded, and correlate this utility with the corresponding model responses. Across six settings, the mean Spearman correlations are 0.497 (temporal) and 0.549 (spectral); these are alignment diagnostics, not estimates of a supervised information-density ground truth (Appendix B.9). Matched inference measurements and learned gate trajectories are reported in Appendices B.11 and B.10, respectively.

Table 4: Ablation results averaged over forecasting horizons (MSE, lower is better).

| Dataset | Base +RR | +FSI | +HSE | +RR+FSI | +RR+HSE | +FSI+HSE | U-RR | U-FSI | U-HSE | BucpTSF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | 0.459 0.418 | 0.415 | 0.425 | 0.399 | 0.406 | 0.399 | 0.394 | 0.398 | 0.390 | 0.384 |
| ETTm1 | 0.403 0.372 | 0.367 | 0.380 | 0.355 | 0.361 | 0.356 | 0.351 | 0.354 | 0.348 | 0.343 |
| AQWan | 0.853 0.804 | 0.798 | 0.808 | 0.784 | 0.794 | 0.790 | 0.784 | 0.782 | 0.778 | 0.771 |
| PEMS03 | 0.168 0.135 | 0.131 | 0.139 | 0.118 | 0.126 | 0.122 | 0.116 | 0.119 | 0.112 | 0.090 |

![](images/page_8_chart_4.jpg)

![](images/page_8_chart_5.jpg)

![](images/page_8_chart_6.jpg)

![](images/page_8_chart_7.jpg)

Figure 4: Effectiveness and feasibility analysis of BucpTSF. (A) Relative gains of compositional ablations over the Base backbone across datasets. (B) Topological visualization of module contributions from Base to the full BucpTSF. (C) Horizon-wise relative improvements of BucpTSF over Base, showing consistent gains across different forecasting lengths. (D) Performance–complexity trade-off, indicating that BucpTSF achieves a more favorable Pareto position than both compositional and uniform variants.

## 4.5 Mechanistic Validation and Computational Efficiency

**Predictive-utility alignment.** To test whether the structural responses capture forecasting-relevant information, we occlude a temporal region or spectral mode k and measure the corresponding increase in prediction loss:

$$
U _ { k } = \mathcal { L } ( \hat { \mathbf { Y } } _ { - k } , \mathbf { Y } ) - \mathcal { L } ( \hat { \mathbf { Y } } , \mathbf { Y } ) ,\tag{18}
$$

where $\hat { \mathbf { Y } } _ { - k }$ denotes the prediction with component k masked. We compute Spearman’s rank correlation between $U _ { k }$ and the temporal representation response or learned spectral-filter magnitude.

Table 5: Mechanistic validation and matched inference efficiency of BucpTSF. (a) Spearman correlations between occlusion utility and model responses; (b) resource measurements on ETTh1 (L = 512, H = 720, batch size 1).

(a) Predictive-utility alignment

| Dataset | H | Temporal ρ | Spectral ρ |
| --- | --- | --- | --- |
| AQWan | 96 | 0.397 | 0.433 |
| AQWan | 192 | 0.686 | 0.729 |
| ETTh1 | 96 | 0.748 | 0.638 |
| ETTh1 | 192 | 0.367 | 0.476 |
| PEMS03 | 12 | 0.399 | 0.595 |
| PEMS03 | 24 | 0.385 | 0.422 |
| Mean | - | 0.497 | 0.549 |

(b) Matched inference efficiency

| Metric P | atchTST B | ucpTSF |
| --- | --- | --- |
| Parameters (M) | 6.30 | 3.91 |
| MACs (M) | 225 | 182 |
| Peak memory (MB) | 672 | 79 |
| Latency (ms) | 10.0 | 3.8 |

Each setting uses 128 test samples with seed 42. Table 5 (left) reports positive correlations for all six settings, with mean coefficients of 0.497 (temporal) and 0.549 (spectral). These results support the alignment of RR/FSI responses with predictive utility; they do not establish an explicitly estimated information-density function.

**Matched inference resources.** Table 5 (right) compares BucpTSF with PatchTST under the same ETTh1 setting (L = 512, H = 720, batch size 1, same GPU). BucpTSF uses fewer parameters and MACs, lower peak inference memory, and shorter latency in this setting. This reflects the practical efficiency of its fixed computational graph, not sample-dependent FLOPs allocation.

## 5 Limitations

Although BucpTSF achieves strong empirical performance across diverse forecasting benchmarks, it introduces additional architectural components compared with minimal forecasting backbones. Moreover, our evaluation mainly focuses on standard public benchmarks and selected low-dimensional datasets, while broader deployment scenarios with distribution shift, missing values, or streaming constraints remain to be further explored.

## Conclusion and Future Work

We proposed BucpTSF, an information-density-driven structured framework for time-series forecasting, which implements non-uniform modeling across representation, interaction, and prediction through temporal representation reorganization, frequency-selective interaction, and horizonconditioned structured extrapolation. Extensive experiments on long-term and short-term forecasting benchmarks demonstrate that BucpTSF achieves strong and competitive forecasting performance across diverse settings, supporting the effectiveness of structured non-uniform modeling for timeseries forecasting.

Future work may proceed in three directions: developing more explicit and interpretable informationdensity estimation mechanisms, extending the framework to more challenging settings such as missing values, irregular sampling, distribution shift, and exogenous variables, and improving efficiency for ultra-long sequences and extremely high-dimensional inputs to achieve a better performance– complexity trade-off. We hope this work provides a useful perspective on adaptive computation allocation in time-series forecasting.

## Acknowledgment

This work was supported in part by the following: the National Natural Science Foundation of China under Grant Nos. U24A20328, U24A20219, 62272281, the Natural Science Foundation of Shandong Province under Grant No. ZR2026MS1059, the Youth Innovation Technology Project of Higher School in Shandong Province under Grant No. 2023KJ212, and the Yantai Natural Science Foundation under Grant No. 2024JCYJ034.

**Competing Interests.** The authors declare no competing interests.

## References

Jinghao Lu, Fan Zhang, Xiaofeng Zhang, Yujuan Sun, and Hua Wang. Mcnr: Multiscale feature-based latent data component extraction linear regression model. Expert Systems with Applications, 292: 128634, 2025.

Yuxuan Wang, Haixu Wu, Jiaxiang Dong, Guo Qin, Haoran Zhang, Yong Liu, Yunzhong Qiu, Jianmin Wang, and Mingsheng Long. Timexer: Empowering transformers for time series forecasting with exogenous variables. Advances in Neural Information Processing Systems, 37:469–498, 2024a.

Dongbin Kim, Jinseong Park, Jaewook Lee, and Hoki Kim. Are self-attentions effective for time series forecasting? Advances in Neural Information Processing Systems, 37:114180–114209, 2024.

Jiayu Zhang, Chuangxin Zhao, Canran Xiao, Ruibo Duan, Wenyi Mo, Haoyu Gao, and Wenshuo Wang. Pi-cca: Prompt-invariant cca certificates for replay-free continual multimodal learning. In The Fourteenth International Conference on Learning Representations, 2026.

Canran Xiao, Liaoyuan Fan, Yanbin Li, Jing Tang, and Peilai Yu. Path matters: Unveiling geometric implicit bias via curvature-aware sparse view optimization. In International Conference on Learning Representations, volume 2026, pages 125264–125292, 2026a.

Hua Wang, Jinghao Lu, and Fan Zhang. Idealtsf: Can non-ideal data contribute to enhancing the performance of time series forecasting models? In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 26224–26232, 2026a.

Zhen Yao, Bo Lang, Zhihao Zheng, Haoyan Xu, Zhengtao Yao, Zhikang Dong, and Mooi Choo Chuah. From semantic to reasoing: A survey of language-guided segmentation in the multimodal era. 2026.

Canran Xiao, Jiabao Dou, Zhiming Lin, Zong Ke, and Liwei Hou. From points to coalitions: Hierarchical contrastive shapley values for prioritizing data samples. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 15995–16003, 2026b.

Jiawen Zhang, Shun Zheng, Xumeng Wen, Xiaofang Zhou, Jiang Bian, and Jia Li. Elastst: Towards robust varied-horizon forecasting with elastic time-series transformer. Advances in Neural Information Processing Systems, 37:119174–119197, 2024.

Canran Xiao and Liwei Hou. Prototype-aligned federated soft-prompts for continual web personalization. In Proceedings of the ACM Web Conference 2026, pages 6743–6754, 2026.

Yuchen Song, Min Zhang, Xiaotian Jiang, Fan Zhang, Cheng Ju, Shanguo Huang, Alan Pak Tao Lau, and Danshi Wang. Srs-net: a universal framework for solving stimulated raman scattering in nonlinear fiber-optic systems by physics-informed deep learning. Communications engineering, 3 (1):109, 2024.

Hua Wang, Xianhao Jiao, and Fan Zhang. PESD-TSF: A period-aware and explicit structured decomposition framework for long-term time series forecasting. In Tong Zhang, Miroslav Dudik, Martin Jaggi, Alekh Agarwal, Sharon Li, Dale Schuurmans, Jerry Zhu, Felix Berkenkamp, Hanze Dong, and Alberto Bietti, editors, Proceedings of the 43rd International Conference on Machine Learning, volume 306 of Proceedings of Machine Learning Research, pages 127230–127252. PMLR, 06–11 Jul 2026b. URL [https://proceedings.mlr.press/v306/wang26cs.html](https://proceedings.mlr.press/v306/wang26cs.html).

Xianhao Jiao, Fan Zhang, and Hua Wang. Timescalex: Multiscale decomposition and fusion learning for long-term time series forecasting. Applied Soft Computing, 201:115581, 2026.

Hua Wang, Jinghao Lu, and Fan Zhang. Eeo-tfv: Escape-explore optimizer for web-scale timeseries forecasting and vision analysis. In Proceedings of the ACM Web Conference 2026, pages 7271–7282, 2026c.

Heng Zhou, Jing Tang, Jusheng Zhang, Yanshu Li, Canran Xiao, Liwei Hou, Zong Ke, and Jiawei Yao. Comem: Compositional concept-graph memory for vision–language adaptation. In International Conference on Learning Representations, volume 2026, pages 20009–20032, 2026.

Haixu Wu, Jiehui Xu, Jianmin Wang, and Mingsheng Long. Autoformer: Decomposition transformers with auto-correlation for long-term series forecasting. Advances in neural information processing systems, 34:22419–22430, 2021.

Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, and Mingsheng Long. Timesnet: Temporal 2d-variation modeling for general time series analysis. In The Eleventh International Conference on Learning Representations, 2022.

Yuqi Nie, Nam H Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam. A time series is worth 64 words: Long-term forecasting with transformers. In The Eleventh International Conference on Learning Representations, 2022.

Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, and Mingsheng Long. itransformer: Inverted transformers are effective for time series forecasting. In The Twelfth International Conference on Learning Representations, 2023a.

Luca Masserano, Abdul Fatir Ansari, Boran Han, Xiyuan Zhang, Christos Faloutsos, Michael W Mahoney, Andrew Gordon Wilson, Youngsuk Park, Syama Sundar Rangapuram, Danielle C Maddix, et al. Enhancing foundation models for time series forecasting via wavelet-based tokenization. In International Conference on Machine Learning, pages 43248–43275. PMLR, 2025.

Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, Hui Xiong, and Wancai Zhang. Informer: Beyond efficient transformer for long sequence time-series forecasting. In Proceedings of the AAAI conference on artificial intelligence, volume 35, pages 11106–11115, 2021.

Shizhan Liu, Hang Yu, Cong Liao, Jianguo Li, Weiyao Lin, Alex X Liu, and Schahram Dustdar. Pyraformer: Low-complexity pyramidal attention for long-range time series modeling and forecasting. In International conference on learning representations, 2021.

Gerald Woo, Chenghao Liu, Doyen Sahoo, Akshat Kumar, and Steven Hoi. Etsformer: Exponential smoothing transformers for time-series forecasting. arXiv preprint arXiv:2202.01381, 2022.

Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, and Rong Jin. Fedformer: Frequency enhanced decomposed transformer for long-term series forecasting. In International conference on machine learning, pages 27268–27286. PMLR, 2022.

Xihao Piao, Zheng Chen, Taichi Murayama, Yasuko Matsubara, and Yasushi Sakurai. Fredformer: Frequency debiased transformer for time series forecasting. In Proceedings of the 30th ACM SIGKDD conference on knowledge discovery and data mining, pages 2400–2410, 2024.

Peng Chen, Yingying Zhang, Yunyao Cheng, Yang Shu, Yihang Wang, Qingsong Wen, Bin Yang, and Chenjuan Guo. Pathformer: Multi-scale transformers with adaptive pathways for time series forecasting. In ICLR 2024: The Twelfth International Conference on Learning Representations., 2024.

Ailing Zeng, Muxi Chen, Lei Zhang, and Qiang Xu. Are transformers effective for time series forecasting? In Proceedings of the AAAI conference on artificial intelligence, volume 37, pages 11121–11128, 2023.

Vijay Ekambaram, Arindam Jati, Nam Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam. Tsmixer: Lightweight mlp-mixer model for multivariate time series forecasting. In Proceedings of the 29th ACM SIGKDD conference on knowledge discovery and data mining, pages 459–469, 2023.

Zhijian Xu, Ailing Zeng, and Qiang Xu. Fits: Modeling time series with 10k parameters. In The Twelfth International Conference on Learning Representations, 2023.

Aitian Ma, Dongsheng Luo, and Mo Sha. Mixlinear: Extreme low resource multivariate time series forecasting with 0.1 k parameters. arXiv preprint arXiv:2410.02081, 2024.

Wenzhen Yue, Yong Liu, Hao Wang, Haoxuan Li, Xianghua Ying, Ruohao Guo, Bowei Xing, and Ji Shi. Olinear: A linear model for time series forecasting in orthogonally transformed domain. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025.

Qihe Huang, Zhengyang Zhou, Kuo Yang, Zhongchao Yi, Xu Wang, and Yang Wang. Timebase: The power of minimalism in efficient long-term time series forecasting. In Forty-second International Conference on Machine Learning, 2025.

Yifan Hu, Peiyuan Liu, Peng Zhu, Dawei Cheng, and Tao Dai. Adaptive multi-scale decomposition framework for time series forecasting. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 17359–17367, 2025.

Shengsheng Lin, Weiwei Lin, Wentai Wu, Haojun Chen, and Junjie Yang. Sparsetsf: Modeling long-term time series forecasting with 1k parameters. arXiv preprint arXiv:2405.00946, 2024.

Shiyu Wang, Haixu Wu, Xiaoming Shi, Tengge Hu, Huakun Luo, Lintao Ma, James Y Zhang, and JUN ZHOU. Timemixer: Decomposable multiscale mixing for time series forecasting. In The Twelfth International Conference on Learning Representations, 2024b.

Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, and Mingsheng Long. itransformer: Inverted transformers are effective for time series forecasting. arXiv preprint arXiv:2310.06625, 2023b.

Donghao Luo and Xue Wang. Deformabletst: Transformer for time series forecasting without over-reliance on patching. Advances in Neural Information Processing Systems, 37:88003–88044, 2024.

Peiyuan Liu, Beiliang Wu, Yifan Hu, Naiqi Li, Tao Dai, Jigang Bao, and Shu-tao Xia. Timebridge: Non-stationarity matters for long-term time series forecasting. arXiv preprint arXiv:2410.04442, 2024.

## A Extended Related Work

In this appendix, we provide a more detailed discussion of the work most related to BucpTSF. We organize the literature into three lines: temporal representation reorganization, structured and frequency-aware token interaction, and horizon-aware forecasting with structured extrapolation.

## A.1 Temporal Representation Reorganization for Time-Series Forecasting

Existing studies have improved forecasting performance by reorganizing input time-series representations from multiple perspectives, including decomposition, rearrangement, patching, and tokenization. Autoformer embeds series decomposition into the network and progressively separates trend and seasonal components, alleviating pattern entanglement in long-term forecasting Wu et al. [2021]. TimesNet reshapes one-dimensional time series into two-dimensional tensors and models both intraperiod and inter-period variations, showing that complex temporal dynamics can become easier to model after appropriate structural reorganization Wu et al. [2022]. These methods suggest that how the raw sequence is reorganized already has a substantial influence on subsequent forecasting effectiveness.

Another line of work focuses on how tokens should be defined and organized. PatchTST partitions time series into fixed-length patches and treats each patch as a token, demonstrating that patch-level tokenization can preserve local semantics while reducing attention cost Nie et al. [2022]. iTransformer further changes the tokenization direction by treating variables rather than temporal positions as tokens, showing that token granularity and organization are themselves critical design choices for forecasting Liu et al. [2023a]. For exogenous-variable settings, TimeXer combines patch-wise self-attention and variate-wise cross-attention, and introduces a global endogenous token to bridge exogenous information, further highlighting the importance of token-space organization for efficient information integration Wang et al. [2024a].

More recent work has begun to treat tokenization itself as a core modeling object. WaveToken constructs a wavelet-based tokenizer, allowing representations to be learned in a time-localized frequency space rather than through uniform partitioning in the original time domain Masserano et al. [2025]. Overall, prior methods improve temporal representation quality from different angles, but their primary goal is still to learn better representations. In contrast, BucpTSF reorganizes the raw sequence into a hierarchically heterogeneous token space so that subsequent modeling capacity can be allocated in a non-uniform and structure-aware manner.

## A.2 Structured and Frequency-Aware Token Interaction

In terms of token interaction, existing forecasting models have mainly evolved along three directions: sparse connectivity, multi-scale structural modeling, and frequency-domain interaction. Informer introduces ProbSparse attention to reduce the time and memory cost of long-sequence attention, reflecting an early recognition that not all token interactions are equally important Zhou et al. [2021]. Pyraformer adopts a pyramidal attention graph to model temporal dependencies under different receptive fields, replacing dense all-to-all interaction with more organized structural connections Liu et al. [2021]. These methods suggest that token dependencies need not be modeled through uniform dense interaction.

Another line of work incorporates temporal priors and frequency structures into token interaction. ETSformer integrates exponential smoothing into Transformer-style forecasting and explicitly models level, growth, and seasonality through exponential smoothing attention and frequency attention Woo et al. [2022]. FEDformer extends interaction into the frequency domain, captures global structures in spectral representations, and combines decomposition-based modeling of trend and residual components Zhou et al. [2022]. Fredformer further points out the frequency bias of Transformer-based forecasters, namely their tendency to prefer dominant low-frequency components while overlooking low-amplitude but informative high-frequency patterns Piao et al. [2024]. This observation suggests that token interaction should not only be efficient, but also explicitly frequency-selective.

More recent research explores more flexible forms of structured interaction. Pathformer dynamically selects modeling pathways across multi-scale patches while considering both temporal resolution and temporal distance, reflecting a shift from static global mixing to more structured, conditional, and pathaware interaction design Chen et al. [2024]. Overall, existing methods have significantly improved token interaction, but many still rely on relatively heavy attention mechanisms or complicated multi-branch architectures. Different from these works, BucpTSF uses a lightweight structured interaction operator with explicit spectral selectivity, aiming to more directly allocate modeling capacity to structurally meaningful cross-token relations.

## A.3 Horizon-Aware Forecasting and Structured Extrapolation

For long-horizon forecasting, an increasing number of studies have begun to revisit a key question: should different forecasting horizons share the same prediction complexity? One representative line of work emphasizes the importance of structured extrapolation bias. DLinear shows that even a very simple direct multi-step forecasting form can achieve strong long-horizon performance when equipped with appropriate linear inductive bias through trend-residual decomposition Zeng et al. [2023]. Similarly, TSMixer replaces heavy attention modules with MLP-based mixing along temporal and feature dimensions, further suggesting that forecasting performance may depend less on increasingly complex backbones and more on how the prediction mapping itself is organized Ekambaram et al. [2023].

Another line of work supports a similar view from frequency-domain or low-resource perspectives. FITS formulates forecasting as interpolation in the complex frequency domain and obtains competitive performance with very few parameters by discarding less important high-frequency components, suggesting that long-range prediction often benefits from compact and structured extrapolation mechanisms Xu et al. [2023]. MixLinear combines intra-segment and inter-segment variations in the time domain with low-dimensional frequency filtering, further supporting the view that long-horizon forecasting benefits more from structured bias than from uniformly high complexity Ma et al. [2024]. OLinear learns linear forecasting in an orthogonal transform domain, reflecting a recent shift from asking whether linear extrapolation works to asking in which representation space linear extrapolation is most effective Yue et al. [2025].

Taken together, these studies advance long-term forecasting from the perspectives of linear modeling, frequency-domain extrapolation, and lightweight prediction architectures, and jointly suggest that different horizons may require different modeling strategies. However, most of them still apply a relatively uniform prediction form across all future steps. In contrast, BucpTSF explicitly introduces horizon-conditioned structured extrapolation, allowing the model to retain stronger dynamic modeling capacity for near horizons while injecting stronger structural extrapolation bias for far horizons, thereby improving the stability and generalization of long-range forecasting.

## B Extended Experiments

**Computational resources.** All experiments are conducted on NVIDIA RTX 4080 16GB and NVIDIA A800 80GB GPUs. We mainly use RTX 4080 for smaller datasets and ablation studies, while A800 is used for datasets with higher dimensionality or longer sequences to ensure stable training. All models are trained and evaluated under the same experimental protocol for fair comparison.

**Broader impacts.** BucpTSF aims to improve the accuracy, stability, and computational efficiency of time-series forecasting models under complex dynamic scenarios, which may bring positive impacts in real-world applications. For example, in energy management, traffic scheduling, environmental monitoring, and industrial operation, more reliable forecasting models can help improve resource utilization, reducea operational costs, and support timely risk warning. In addition, the perspective of information-density-driven non-uniform computation allocation may provide useful insights for designing more efficient time-series models.

At the same time, time-series forecasting models may also introduce potential risks when deployed in practice. First, forecasting results may be used in high-impact decision-making scenarios, such as power dispatching, traffic control, or financial analysis, where model errors, data bias, or distribution shifts could lead to unreliable decisions. Second, if the training data contain sensitive behavioral patterns or personal information, privacy protection and data compliance should be carefully considered. Moreover, improving forecasting efficiency may reduce the cost of large-scale deployment, but it may also encourage over-reliance on automated prediction systems. Therefore, in practical applications, model outputs should be used carefully together with domain expertise, anomaly monitoring, and human oversight.

## B.1 Dataset Descriptions

Table 6 summarizes the datasets used in our experiments. The benchmark suite covers three representative forecasting settings: standard long-term forecasting, low-dimensional forecasting with complex dependency patterns, and short-term traffic forecasting. For standard long-term forecasting, we include widely used datasets from the ETT family, Weather, Electricity, and Traffic, which cover different domains, sampling frequencies, variable dimensions, and temporal dynamics. These datasets are used to evaluate whether BucpTSF can consistently model both global trends and local fluctuations under conventional long-horizon forecasting protocols.

In addition to standard benchmarks, we further evaluate BucpTSF on several low-dimensional datasets, including AQShunyi, AQWan, CzeLan, Temp, and Wind. These datasets have smaller or moderate variable dimensions, but may still contain complex local dynamics, heterogeneous temporal patterns, or non-stationary variations. They are therefore useful for examining whether the proposed information-density-driven design remains effective when the challenge comes less from the number of variables and more from the structure of temporal dependencies.

For short-term forecasting, we use the PEMS series, including PEMS03, PEMS04, PEMS07, and PEMS08. These datasets are collected from traffic sensor networks and exhibit strong high-frequency dynamics, short-range temporal dependencies, and cross-variable coupling. We evaluate them under prediction lengths {12, 24, 48, 96} to test the ability of BucpTSF to capture complex local patterns in multivariate short-term forecasting.

Overall, the selected datasets span different domains, dimensions, sampling frequencies, and forecasting horizons. This diversity allows us to evaluate BucpTSF under a broad range of temporal structures and to verify whether its non-uniform computation allocation mechanism generalizes beyond a single dataset type or prediction setting. All datasets used in this work are publicly available benchmark datasets. We follow their commonly adopted academic usage and preprocessing protocols, and cite the corresponding original papers or benchmark sources. No proprietary or restricted-access datasets are used.

## B.2 Hyperparameter Settings

To facilitate reproducibility, we report the dataset-specific hyperparameter settings of BucpTSF in Table 7. These hyperparameters correspond to the core implementation choices shared by the methodological design and the code, including the token embedding dimension, multiresolution decomposition configuration, patching strategy, optimization settings, and regularization parameters.

Table 6: Dataset descriptions used in our experiments. Dim denotes the number of variables, and Horizon denotes the prediction lengths. Size gives the reported (train, validation, test) split where available and the total sequence length otherwise. For PEMS, the split counts are raw chronological time steps before sliding-window construction, following the 6:2:2 protocol of iTransformer.

| Task | Dataset | Dim | Horizon | Size | Frequency | Information |
| --- | --- | --- | --- | --- | --- | --- |
| Long-term Forecasting | ETTm1ETTm2ETTh1ETTh2Electricity Traffic Weather | 777732186221 | {96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720} | (34465, 11521, 11521)(34465, 11521, 11521)(8545, 2881, 2881)(8545, 2881, 2881)(18317, 2633, 5261)(12185, 1757, 3509)(36792, 5271, 10540) | 15min15min1hour1hour1hour1hour10min | Temperature Temperature Temperature Temperature Electricity Transportation Weather |
| Low-dimensional Forecasting | AQShunyi AQWan CzeLan Temp Wind | 1111111847 | {96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720}{96, 192, 336, 720} | 3506435064199341168848673 | 1hour1hour30min3hours15min | Air quality Air quality Low-dimensional series Temperature Wind |
| Short-term Forecasting | PEMS03PEMS04PEMS07PEMS08 | 358307883170 | {12, 24, 48, 96}{12, 24, 48, 96}{12, 24, 48, 96}{12, 24, 48, 96} | (15724, 5242, 5242)(10195, 3398, 3399)(16934, 5645, 5645)(10713, 3571, 3572) | 5min5min5min5min | Transportation Transportation Transportation Transportation |

Table 7: Dataset-specific hyperparameter settings of BucpTSF.

| Dataset | d_model | tfactor | dfactor | wavelet | level | patch_len | stride | batch_siz | e lr | lradj | dropout | emb_drop | patience | epochs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | 256 | 5 | 8 | db2 | 2 | 8 | 8 | 256 | 2.000e-4 | type3 | 0.40 | 0.10 | 12 | 60 |
| ETTh2 | 256 | 5 | 5 | db2 | 2 | 16 | 8 | 256 | 4.000e-4 | type3 | 0.00 | 0.10 | 12 | 30 |
| ETTm1 | 256 | 5 | 3 | db2 | 1 | 48 | 24 | 256 | 1.000e-3 | type3 | 0.40 | 0.20 | 12 | 80 |
| ETTm2 | 256 | 3 | 8 | bior3.1 | 1 | 48 | 24 | 256 | 7.000e-4 | type3 | 0.40 | 0.00 | 12 | 80 |
| Weather | 256 | 3 | 7 | db3 | 2 | 16 | 8 | 32 | 9.000e-4 | type3 | 0.40 | 0.10 | 12 | 60 |
| Electricity | 32 | 3 | 5 | sym3 | 2 | 16 | 8 | 32 | 3.000e-3 | type3 | 0.10 | 0.00 | 12 | 100 |
| Traffic | 16 | 3 | 5 | db3 | 1 | 16 | 8 | 16 | 1.000e-3 | type3 | 0.05 | 0.05 | 12 | 60 |
| AQShunyi | 256 | 3 | 5 | db2 | 1 | 48 | 32 | 256 | 9.000e-4 | type3 | 0.40 | 0.00 | 3 | 60 |
| AQWan | 256 | 3 | 5 | db2 | 1 | 48 | 32 | 256 | 9.000e-4 | type3 | 0.40 | 0.00 | 3 | 60 |
| CzeLan | 8 | 3 | 7 | db2 | 2 | 48 | 8 | 32 | 3.000e-3 | type3 | 0.10 | 0.00 | 12 | 100 |
| Temp | 8 | 5 | 8 | db2 | 2 | 8 | 8 | 256 | 2.000e-4 | type3 | 0.40 | 0.10 | 12 | 60 |
| Wind | 256 | 5 | 5 | db3 | 2 | 16 | 8 | 256 | 2.000e-4 | type3 | 0.05 | 0.20 | 12 | 30 |
| PEMS03 | 32 | 3 | 5 | sym3 | 2 | 16 | 8 | 32 | 3.000e-3 | type3 | 0.10 | 0.00 | 12 | 100 |
| PEMS04 | 32 | 3 | 5 | sym3 | 2 | 16 | 8 | 32 | 3.000e-3 | type3 | 0.10 | 0.00 | 12 | 100 |
| PEMS07 | 32 | 3 | 5 | sym3 | 2 | 16 | 8 | 32 | 3.000e-3 | type3 | 0.10 | 0.00 | 12 | 100 |
| PEMS08 | 64 | 3 | 5 | sym3 | 2 | 16 | 8 | 32 | 3.000e-3 | type3 | 0.10 | 0.00 | 12 | 100 |

## B.3 Extended Long-Term Forecasting Results

In the main text, we report the averaged long-term forecasting performance across all prediction horizons to provide a compact comparison with existing baselines. To complement the averaged results, Table 8 provides the complete horizon-wise performance of BucpTSF on the traditional long-term forecasting benchmarks, including ETTm1, ETTm2, ETTh1, ETTh2, Weather, Traffic, and Electricity.

Overall, BucpTSF maintains stable performance across different prediction lengths. As expected, the prediction error generally increases as the forecasting horizon becomes longer, since long-horizon forecasting requires the model to extrapolate more uncertain future dynamics. Nevertheless, BucpTSF shows a relatively smooth degradation from short to long horizons on most datasets, indicating that the proposed horizon-conditioned structured extrapolation mechanism helps improve long-range forecasting stability.

Across the ETT datasets, BucpTSF obtains consistently strong results under all horizons, demonstrating its ability to capture both short-term fluctuations and long-term temporal structures. On Weather, Traffic, and Electricity, the model also remains stable as the horizon increases, suggesting that information-density-driven representation reorganization and frequency-selective token interaction are effective across different variable scales and temporal patterns. These detailed results further support the averaged comparisons reported in the main text and show that the advantage of BucpTSF is not limited to a specific prediction length.

Table 8: The long-term prediction performance of BucpTSF on traditional datasets.

<table><tr><td colspan=2>Ours</td><td colspan=9> $2 0 2 5 ( l _ { \mathrm { w e i g h t } } )$   2024(lweight)    2025                       2023-2024</td></tr><tr><td rowspan=2>Models   H</td><td>BucpTSF(ours)</td><td colspan=9>TimeBase   SparseTSF    AMD    iTransformer DeformableTST  TimeMixer   PatchTST</td></tr><tr><td>MSE MAE</td><td>MSE MAE</td><td>MSEMAE</td><td colspan=2>MSEMAE</td><td colspan=2>MSE MAE</td><td>MSE MAE</td><td>MSE MAE</td><td>MSE MAE</td></tr><tr><td>96192</td><td>0.277 0.3330.321 0.361</td><td>0.3110.3510.3380.371</td><td>0.3140.359</td><td colspan=2>0.2840.339</td><td colspan=2>0.3000.353</td><td>0.291 0.347</td><td>0.293 0.3450.3350.372</td><td>0.293 0.3460.3330.370</td></tr><tr><td>ETTm1   336</td><td>0.356 0.382</td><td>0.3640.386</td><td>0.3680.386</td><td colspan=2>0.3610.383</td><td colspan=2>0.3740.398</td><td>0.359 0.390</td><td>0.3680.386</td><td>0.3690.369</td></tr><tr><td rowspan=2>720Avg</td><td rowspan=2>0.416 0.4170.343 0.373</td><td>0.4130.414</td><td>0.4190.413</td><td colspan=2>0.421 0.418</td><td colspan=2>0.4290.430</td><td>0.418 0.423</td><td>0.4260.417</td><td>0.4160.420</td></tr><tr><td>0.3570.381</td><td>0.3620.384</td><td colspan=2>0.3470.376</td><td colspan=2>0.3620.391</td><td>0.348 0.383</td><td>0.3560.380</td><td>0.3530.376</td></tr><tr><td>96192ETTm2  336</td><td>0.160 0.2490.215 0.2890.271 0.325</td><td>0.1620.2560.2180.2930.2700.328</td><td>0.1670.2590.2190.2970.271 0.330</td><td colspan=2>0.1670.2580.221 0.2950.2700.327</td><td colspan=2>0.1750.2660.2420.3120.2820.340</td><td>0.169 0.2580.229 0.2990.280 0.333</td><td>0.1650.2560.2250.2980.2770.332</td><td rowspan=2>0.1660.2560.2230.2960.2740.3290.3620.385</td></tr><tr><td rowspan=2>720Avg</td><td>0.352 0.379</td><td>0.3520.380</td><td>0.3530.380</td><td colspan=2>0.3560.382</td><td colspan=2>0.3780.398</td><td>0.349  0.384</td><td>0.3600.387</td></tr><tr><td>0.250 0.311</td><td>0.2510.314</td><td>0.253 0.317</td><td colspan=2>0.2540.316</td><td colspan=2>0.2690.329</td><td>0.257 0.319</td><td>0.2570.318</td><td>0.2560.317</td></tr><tr><td rowspan=5>96192ETTh1   336720Avg</td><td rowspan=5>0.347 0.3840.380 0.4060.399 0.4320.409 0.4340.384 0.414</td><td>0.3490.3840.3870.410</td><td>0.3620.3890.4040.412</td><td colspan=2>0.3690.397</td><td colspan=2>0.3860.405</td><td>0.369 0.396</td><td>0.3720.4010.4130.430</td><td>0.3700.4000.413 0.429</td></tr><tr><td>0.4080.418</td><td>0.435 0.428</td><td colspan=2>0.4180.427</td><td colspan=2>0.4490.460</td><td>0.391 0.414</td><td>0.4380.450</td><td>0.4220.440</td></tr><tr><td rowspan=3>0.4390.4460.3960.415</td><td rowspan=3>0.4260.4480.4070.419</td><td rowspan=3 colspan=2>0.439 0.4540.407 0.424</td><td rowspan=3 colspan=2>0.4950.4870.4390.448</td><td>495 0.487</td><td>0.447 0.464</td><td></td><td></td></tr><tr><td rowspan=2>0.404 0.423</td><td></td><td></td></tr><tr><td>0.4860.4840.4270.441</td><td>0.4470.4680.4130.434</td></tr><tr><td rowspan=3>96192ETTh2   336720Avg</td><td rowspan=3>0.263 0.3310.307 0.3630.346 0.3980.396 0.4320.328 0.381</td><td>0.2920.3450.3390.387</td><td>0.2940.3460.3400.377</td><td colspan=2>0.2740.3370.351 0.383</td><td colspan=2>0.2970.3480.3710.403</td><td>0.272 0.3340.325 0.369</td><td>0.281 0.3510.3490.387</td><td rowspan=2>0.2740.3370.3140.3820.329 0.384</td></tr><tr><td rowspan=2>0.3580.4100.4000.4480.3470.398</td><td rowspan=2>0.360 0.3980.383 0.4250.3440.387</td><td rowspan=2 colspan=2>0.3750.4110.402 0.4380.351 0.392</td><td rowspan=2 colspan=2>0.4040.4280.4240.4440.3740.406</td><td rowspan=2>0.319 0.3730.395 0.4330.328 0.377</td><td>0.3660.413</td></tr><tr><td>0.401 0.4360.3490.397</td><td>0.379 0.4220.3240.381</td></tr><tr><td rowspan=2>96192Weather  336720Avg</td><td rowspan=2>0.144 0.1880.185 0.2300.238 0.2720.310 0.3260.219 0.254</td><td>0.1460.1980.1850.241</td><td>0.1740.2310.2160.267</td><td colspan=2>0.1450.1980.1900.240</td><td colspan=2>0.1590.2080.2000.248</td><td>0.146 0.1980.191 0.239</td><td>0.147 0.1980.1920.243</td><td rowspan=2>0.1490.1980.1940.2410.2450.2820.314 0.3340.2260.264</td></tr><tr><td>0.2360.2810.3090.3310.2190.263</td><td>0.2600.2990.3250.3450.2440.286</td><td colspan=2>0.2420.2800.3150.3320.2230.263</td><td colspan=2>0.2530.2890.3210.3380.2330.271</td><td>0.241 0.2800.310 0.3310.222 0.262</td><td>0.2470.2840.3180.3300.2260.264</td></tr><tr><td rowspan=2>96192Traffic   336720Avg</td><td rowspan=2>0.355 0.2480.372 0.2550.388 0.2680.426 0.2880.385 0.265</td><td rowspan=2>0.3940.2670.4030.2710.4170.2780.4560.2980.4180.279</td><td>0.3890.2680.3990.2720.4170.2790.4490.299</td><td colspan=2>0.3660.2590.3810.2650.3970.2730.4300.292</td><td colspan=2>0.3630.2650.3850.2730.3960.2770.4450.312</td><td>0.355 0.2610.380 0.2710.393 0.2810.434 0.300</td><td>0.3690.2570.4000.2720.4070.2720.4610.316</td><td rowspan=2>0.3600.2490.379 0.2560.3920.2640.4320.2860.3910.264</td></tr><tr><td>0.4140.280</td><td colspan=2>0.3940.272</td><td colspan=2>0.3970.282</td><td>0.391 0.278</td><td>0.4090.279</td></tr><tr><td rowspan=5>96192Electricity 336720Avg</td><td rowspan=5>0.128 0.2220.144 0.2360.160 0.2550.196 0.2880.157 0.250</td><td rowspan=5>0.1390.2310.1530.2450.1690.2620.207 0.2940.1670.258</td><td>0.1390.2390.1550.250</td><td colspan=2>0.1290.2250.1480.242</td><td colspan=2>0.1380.2370.157 0.256</td><td>0.132 0.2340.148 0.248</td><td>0.1530.2560.1680.269</td><td rowspan=5>0.1290.2220.1470.2400.163 0.2590.197 0.2900.159 0.253</td></tr><tr><td rowspan=4>0.171 0.2600.2080.3000.168 0.262</td><td colspan=2>0.258</td><td colspan=2>0.167 0.264</td><td>0.165 0.266</td><td>0.189 0.291</td></tr><tr><td rowspan=3 colspan=2>0.195 0.2890.1590.254</td><td></td><td></td><td rowspan=3>0.197 0.2960.161  0.261</td><td></td></tr><tr><td></td><td></td><td rowspan=2>0.2280.3200.1850.284</td></tr><tr><td colspan=2>0.164 0.261</td></tr></table>

Table 9: Long-term forecasting results on additional datasets. The best results are highlighted in bold.

| Models | Metric | BucpT MSE | SF(ours) MAE | TimeBa MSE | se (2025) MAE | SparseT MSE | SF (2024 MAE | ) TimeMi MSE | xer (2024 MAE | ) FITS (2024) iTransfo MSE MAE MSE | rmer (2024 MAE | ) DLinea MSE | r (2023) MAE | PatchT MSE | ST (2023) MAE | TimesN MSE | et (2023) MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AQshunyi | 96192336720Avg | 0.6140.6560.6810.7250.669 | 0.4630.4800.4970.5180.490 | 0.6290.6610.6830.7250.675 | 0.4890.5000.5100.5230.506 | 0.7510.7740.7520.7630.760 | 0.5530.5510.5440.5370.546 | 0.7030.7200.7470.7720.736 | 0.5340.5240.5460.5410.536 | 0.759 0.555 0.6860.774 0.553 0.7280.755 0.544 0.7320.763 0.538 0.7440.763 0.548 0.723 | 0.5080.5200.5290.5240.520 | 0.7510.7710.7580.7480.757 | 0.5790.5710.5800.5590.572 | 0.6430.6920.6950.7320.691 | 0.4760.5010.5140.5200.503 | 0.7590.7850.8020.8070.788 | 0.5600.5570.5660.5540.559 |
| AQWan | 96192336720Avg | 0.7080.7520.7800.8450.771 | 0.4540.4700.4870.5110.481 | 0.7260.7610.7830.8470.779 | 0.4770.4920.5020.5240.499 | 0.7580.8510.8100.8830.826 | 0.4860.5420.5310.5460.526 | 0.7620.7790.8570.8910.822 | 0.4840.4920.5590.5490.521 | 0.795 0.510 0.7980.765 0.485 0.7850.861 0.564 0.8180.831 0.517 0.9710.813 0.519 0.843 | 0.5110.5010.5370.6040.538 | 0.8350.8840.8420.9720.883 | 0.5310.5580.5500.6000.560 | 0.7350.7920.8040.9090.810 | 0.4670.5000.5250.5610.513 | 0.8280.8070.8100.9820.857 | 0.5270.5100.5290.6060.543 |
| CzeLan | 96192336720Avg | 0.1680.1850.2100.2650.207 | 0.2130.2300.2540.2900.247 | 0.1770.2110.2430.2690.225 | 0.2240.2500.2760.2970.262 | 0.2040.2270.2390.2920.241 | 0.2630.2740.3050.3250.292 | 0.1820.2160.2460.2910.234 | 0.2330.2590.3120.3220.282 | 0.208 0.268 0.2020.242 0.292 0.2330.247 0.316 0.2390.303 0.338 0.3050.250 0.304 0.245 | 0.2590.2820.3050.3400.297 | 0.1870.2260.2380.3150.242 | 0.2390.2710.3010.3490.290 | 0.1840.2140.2290.2880.229 | 0.2360.2570.2900.3190.276 | 0.2040.2560.2740.2990.258 | 0.2620.3080.3470.3320.312 |
| Temp | 96192336720Avg | 0.1340.1470.1690.2730.181 | 0.2810.2960.3180.4350.333 | 0.1420.1550.1760.2740.187 | 0.2860.3050.3230.4370.338 | 0.1490.1680.2200.6420.295 | 0.3000.3230.3730.6540.413 | 0.1580.1630.2490.6370.302 | 0.3160.3120.4210.6430.423 | 0.168 0.338 0.1550.181 0.351 0.1680.223 0.381 0.2320.689 0.699 0.6520.315 0.442 0.302 | 0.3100.3240.3950.6630.423 | 0.1650.1740.2460.5840.292 | 0.3290.3350.4170.5900.418 | 0.1450.1660.2210.6320.291 | 0.2910.3190.3740.6390.406 | 0.1550.1870.2360.6360.304 | 0.3090.3580.4000.6420.427 |
| Wind | 96192336720Avg | 0.7750.9010.9831.0730.933 | 0.6080.6820.7250.7660.695 | 0.7850.9020.9971.0750.940 | 0.6260.6900.7370.7820.709 | 0.7960.9491.1821.1271.014 | 0.5890.6980.8510.8080.737 | 0.9081.0401.0391.1891.044 | 0.6690.7640.7470.8510.758 | 0.787 0.581 0.8240.910 0.674 1.0541.100 0.795 1.0251.295 0.932 1.1961.023 0.746 1.025 | 0.6090.7790.7420.8630.748 | 0.8240.9611.0221.2661.018 | 0.6070.7070.7340.9070.739 | 0.8020.9441.0431.0840.968 | 0.5910.6940.7500.7760.703 | 0.8921.0081.1851.3201.101 | 0.6570.7410.8530.9460.799 |

## B.4 Short-Term Forecasting Results on PEMS

Table 10 reports the full short-term forecasting results on the PEMS datasets under prediction lengths {12, 24, 48, 96}. Overall, BucpTSF achieves the best average performance on all four datasets in terms of both MSE and MAE, demonstrating its effectiveness in short-term traffic forecasting scenarios. Compared with Transformer-based and MLP-based baselines, BucpTSF consistently obtains lower errors across most forecasting horizons, indicating that the proposed non-uniform computation allocation is not only effective for long-term forecasting, but also beneficial for modeling short-range temporal dependencies.

On PEMS03 and PEMS04, BucpTSF achieves the best results at nearly all horizons. The improvements are especially clear in the average results, where BucpTSF obtains lower MSE and MAE than Twins, iTransformer, PatchTST, Crossformer, TiDE, and TimesNet. This suggests that BucpTSF can more effectively capture local traffic dynamics and short-term temporal variations. Since short-term traffic forecasting is highly sensitive to abrupt changes and local fluctuations, the strong performance of BucpTSF indicates that representation reorganization and frequency-selective interaction help preserve informative local structures while avoiding redundant uniform computation.

On PEMS07 and PEMS08, BucpTSF also maintains highly competitive and generally superior performance. For PEMS07, BucpTSF achieves the best average MSE and MAE, and consistently performs best across most horizons. For PEMS08, BucpTSF obtains the best average results, although Twins slightly outperforms BucpTSF on the MSE metric at horizon 96. This indicates that BucpTSF remains robust as the forecasting horizon increases, while also showing that some baselines may still be competitive on specific long-horizon short-term settings. Nevertheless, the average results confirm that BucpTSF provides a more stable overall performance across different prediction lengths.

These results further support the generality of BucpTSF. Unlike methods that rely on uniform token mixing or fixed prediction structures, BucpTSF adaptively allocates modeling capacity across temporal representations, frequency components, and forecasting horizons. Such a design is particularly useful for traffic forecasting, where different sensors and time steps may exhibit heterogeneous temporal patterns. Therefore, the short-term forecasting results in Table 10 complement the longterm forecasting experiments and verify that BucpTSF can achieve strong performance under both short-range and long-range prediction settings.

Table 10: Short-term forecasting performance on the PEMS datasets with prediction lengths of {12, 24, 48, 96}. The best results are highlighted in bold.

| Models H BucpT | SF(ours) | Twins* iTrans* RLinear PatchTST Cross* TiDE TimesNet |
| --- | --- | --- |
| MSE | MAE | MSE MAE MSE MAE MSE MAE MSE MAE MSE MAE MSE MAE MSE MAE |
| 12 0.060 | 0.163 | 0.065 0.169 0.069 0.175 0.126 0.236 0.099 0.216 0.090 0.203 0.178 0.305 0.085 0.192 |
| 24 0.075 | 0.180 | 0.086 0.196 0.097 0.208 0.246 0.334 0.142 0.312 0.121 0.202 0.371 0.318 0.118 0.223 |
| PEMS03 48 0.098 | 0.208 | 0.121 0.234 0.131 0.243 0.551 0.529 0.211 0.319 0.202 0.317 0.463 0.355 0.206 0.315 |
| 96 0.127 | 0.227 | 0.165 0.276 0.168 0.279 1.057 0.787 0.269 0.370 0.262 0.367 0.490 0.539 0.228 0.317 |
| Avg 0.090 | 0.195 | 0.109 0.219 0.116 0.226 0.495 0.472 0.180 0.304 0.169 0.272 0.376 0.379 0.159 0.262 |
| 12 0.072 | 0.175 | 0.077 0.181 0.081 0.188 0.138 0.252 0.105 0.224 0.098 0.218 0.219 0.340 0.087 0.195 |
| 24 0.086 | 0.190 | 0.095 0.204 0.099 0.211 0.258 0.348 0.153 0.275 0.131 0.256 0.292 0.330 0.108 0.215 |
| PEMS04 48 0.103 | 0.208 | 0.120 0.231 0.133 0.247 0.572 0.544 0.229 0.339 0.205 0.336 0.409 0.478 0.136 0.250 |
| 96 0.128 | 0.239 | 0.150 0.261 0.172 0.283 1.137 0.820 0.291 0.389 0.402 0.457 0.492 0.532 0.190 0.303 |
| Avg 0.097 | 0.203 | 0.111 0.219 0.121 0.232 0.526 0.491 0.195 0.307 0.209 0.317 0.353 0.420 0.130 0.241 |
| 12 0.058 | 0.155 | 0.060 0.158 0.067 0.167 0.118 0.235 0.095 0.207 0.094 0.200 0.173 0.304 0.082 0.181 |
| 24 0.073 | 0.172 | 0.079 0.181 0.086 0.189 0.242 0.341 0.150 0.262 0.139 0.247 0.271 0.383 0.101 0.204 |
| PEMS07 48 0.101 | 0.204 | 0.104 0.209 0.110 0.214 0.562 0.541 0.253 0.340 0.311 0.369 0.446 0.495 0.134 0.238 |
| 96 0.125 | 0.236 | 0.132 0.236 0.138 0.244 1.096 0.795 0.346 0.404 0.396 0.442 0.628 0.577 0.181 0.279 |
| Avg 0.089 | 0.192 | 0.094 0.196 0.100 0.204 0.505 0.478 0.211 0.303 0.235 0.315 0.380 0.440 0.125 0.226 |
| 12 0.073 | 0.168 | 0.075 0.174 0.080 0.183 0.133 0.247 0.168 0.232 0.165 0.214 0.227 0.343 0.112 0.212 |
| 24 0.096 | 0.187 | 0.106 0.206 0.118 0.221 0.249 0.343 0.224 0.281 0.215 0.260 0.318 0.409 0.141 0.238 |
| PEMS08 48 0.132 | 0.202 | 0.167 0.258 0.186 0.265 0.569 0.544 0.321 0.354 0.315 0.355 0.497 0.510 0.198 0.283 |
| 96 0.188 | 0.235 | 0.184 0.251 0.221 0.267 1.166 0.814 0.408 0.417 0.377 0.397 0.721 0.592 0.320 0.351 |
| Avg 0.122 | 0.198 | 0.133 0.222 0.151 0.234 0.529 0.487 0.280 0.321 0.268 0.307 0.441 0.464 0.193 0.271 |

\* indicates a Transformer-based model.

## B.5 Ablation

**Detailed ablation protocol.** To more systematically validate the roles of the components in BucpTSF, we further report full horizon-wise ablation results in the appendix (Table 11). Unlike the main text, which only reports the average MSE across forecasting horizons, the appendix presents the detailed results of each dataset at all forecasting lengths, enabling a finer-grained analysis of how different modules contribute under short-, medium-, and long-horizon settings. This organization, where the main text provides averaged results while the appendix provides the full horizon-wise results, allows us to present the overall conclusion compactly in the main paper while avoiding the risk that averaged values obscure the variation of model behavior across different horizons.

The ablation design in this section is motivated by two main considerations. First, we aim to evaluate the individual contributions of RR, FSI, and HSE, as well as their combinational effects. To this end, we adopt a compositional-style ablation protocol, starting from Base and progressively introducing

Table 11: Full ablation results of BucpTSF across all forecasting horizons in terms of MSE (lower is better). For ETTh1, ETTm1, and AQWan, we report results on horizons {96, 192, 336, 720}; for PEMS03, we report results on horizons {12, 24, 48, 96}. Base denotes the minimal BucpTSF backbone with single-scale patch embedding, uniform token mixing, and a shared prediction head. RR, FSI, and HSE denote representation reorganization, frequency-selective interaction, and horizonconditioned structured extrapolation, respectively.

<table><tr><td rowspan="2">Model</td><td colspan="4">ETTh1</td><td colspan="4">ETTm1</td><td colspan="4">AQWan</td><td colspan="4">PEMS03</td></tr><tr><td>96</td><td>192</td><td>336</td><td>720</td><td>96</td><td>192</td><td>336</td><td>720</td><td>96</td><td>192</td><td>336</td><td>720</td><td>12</td><td>24</td><td>48</td><td>96</td></tr><tr><td colspan="10">Compositional ablation</td><td colspan="3"></td><td colspan="4"></td></tr><tr><td>Base</td><td>0.407</td><td>0.445</td><td>0.471</td><td>0.514</td><td>0.339</td><td>0.374</td><td>0.428</td><td>0.471</td><td>0.808</td><td>0.842</td><td>0.860</td><td>0.903</td><td>0.112</td><td>0.149</td><td>0.187</td><td>0.223</td></tr><tr><td>+RR</td><td>0.381</td><td>0.419</td><td>0.430</td><td>0.441</td><td>0.300</td><td>0.350</td><td>0.384</td><td>0.452</td><td>0.746</td><td>0.788</td><td>0.801</td><td>0.881</td><td>0.089</td><td>0.110</td><td>0.148</td><td>0.193</td></tr><tr><td>+ FSI</td><td>0.387</td><td>0.411</td><td>0.424</td><td>0.436</td><td>0.296</td><td>0.346</td><td>0.381</td><td>0.445</td><td>0.739</td><td>0.781</td><td>0.796</td><td>0.876</td><td>0.086</td><td>0.104</td><td>0.143</td><td>0.189</td></tr><tr><td>+ HSE</td><td>0.391</td><td>0.425</td><td>0.437</td><td>0.445</td><td>0.309</td><td>0.359</td><td>0.396</td><td>0.457</td><td>0.758</td><td>0.792</td><td>0.812</td><td>0.869</td><td>0.094</td><td>0.112</td><td>0.152</td><td>0.199</td></tr><tr><td>+ RR + FSI</td><td>0.362</td><td>0.391</td><td>0.419</td><td>0.423</td><td>0.286</td><td>0.332</td><td>0.369</td><td>0.431</td><td>0.723</td><td>0.769</td><td>0.787</td><td>0.857</td><td>0.074</td><td>0.092</td><td>0.130</td><td>0.177</td></tr><tr><td>+ RR + HSE</td><td>0.374</td><td>0.401</td><td>0.420</td><td>0.429</td><td>0.293</td><td>0.340</td><td>0.376</td><td>0.436</td><td>0.734</td><td>0.774</td><td>0.797</td><td>0.870</td><td>0.081</td><td>0.101</td><td>0.136</td><td>0.184</td></tr><tr><td>+ FSI + HSE</td><td>0.369</td><td>0.394</td><td>0.412</td><td>0.421</td><td>0.285</td><td>0.334</td><td>0.371</td><td>0.433</td><td>0.725</td><td>0.773</td><td>0.793</td><td>0.867</td><td>0.077</td><td>0.096</td><td>0.135</td><td>0.179</td></tr><tr><td colspan="10">Uniformity check</td><td colspan="4"></td><td colspan="4"></td></tr><tr><td>Uniform-RR</td><td>0.361</td><td>0.389</td><td>0.410 0.416</td><td></td><td>0.282</td><td>0.329</td><td>0.365</td><td>0.427</td><td>0.719</td><td>0.766</td><td>0.792</td><td>0.859</td><td>0.073</td><td>0.093</td><td>0.125</td><td>0.171</td></tr><tr><td>Uniform-FSI</td><td>0.364</td><td>0.391</td><td>0.413</td><td>0.422</td><td>0.288</td><td>0.327</td><td>0.370</td><td>0.431</td><td>0.720</td><td>0.761</td><td>0.794</td><td>0.852</td><td>0.075</td><td>0.099</td><td>0.129</td><td>0.174</td></tr><tr><td>Uniform-HSE</td><td>0.356</td><td>0.383</td><td>0.404</td><td>0.417</td><td>0.280</td><td>0.329</td><td>0.362</td><td>0.422</td><td>0.713</td><td>0.763</td><td>0.781</td><td>0.855</td><td>0.068</td><td>0.089</td><td>0.123</td><td>0.166</td></tr><tr><td>BucpTSF</td><td>0.3470.3800.3990.409</td><td></td><td></td><td></td><td></td><td>0.277 0.321 0.356 0.416 0.708 0.752 0.780 0.845</td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.060 0.075 0.098 0.127</td><td></td><td></td><td></td></tr></table>

RR, FSI, and HSE, followed by comparisons between pairwise combinations and the full model. Compared with a simple “w/o” strategy, this design is more suitable for analyzing whether the modules exhibit complementarity: if a module produces more substantial gains only when combined with other modules, then its role is not merely an isolated improvement, but rather a synergistic contribution with the other components. In other words, this protocol answers not only whether each individual module is effective, but also whether the full model is superior to any of its partial combinations, thereby providing stronger support for the overall design motivation of BucpTSF.

Second, we further introduce three uniformized variants, namely Uniform-RR, Uniform-FSI, and Uniform-HSE, to examine whether the performance gains truly come from information-density-driven non-uniform computation allocation, rather than simply from adding extra structures. Specifically, Uniform-RR preserves the multi-level representation structure but removes hierarchical heterogeneity; Uniform-FSI preserves the frequency-domain interaction framework but removes frequency selectivity; and Uniform-HSE preserves the dual-branch prediction structure but removes the horizon-varying adaptive fusion. By comparing these uniformized variants with the full model, we can more directly verify the central claim of this work: the advantage of BucpTSF does not merely come from “using some form of representation reorganization, frequency-domain interaction, or dual-branch prediction,” but from the non-uniform modeling capability jointly realized by these modules across temporal positions, frequency structures, and forecasting horizons.

In addition, there is another important reason for reporting the full horizon-wise results in the appendix: the effect of each module may vary across forecasting horizons. For example, the gain brought by HSE is often more pronounced at longer horizons, while FSI may play a stronger role on datasets with more complex high-frequency dynamics. Similarly, RR may become more critical on datasets with higher dimensionality or stronger structural heterogeneity. Therefore, although averaged results are sufficient to support the main conclusions in the paper, they are not sufficient to fully reveal the detailed impact of different modules under different settings. The complete appendix tables provide this fine-grained evidence and allow a more comprehensive analysis of the collaborative effects of BucpTSF at the representation, interaction, and prediction levels.

Overall, the full ablation results in the appendix are intended to further support the proposed design from three aspects: **(i)** single-module and two-module combinations validate the independent contributions and complementarity of RR, FSI, and HSE; **(ii)** the uniform variants verify whether information-density-driven non-uniform computation allocation is the key source of the performance gain; and **(iii)** the full horizon-wise results reveal how the role of each module varies across forecasting horizons and dataset characteristics. Based on this protocol, Table 11 presents the complete ablation results of BucpTSF under all experimental settings.

Table 12: Ablation on horizon gating functions in HSE. Results are reported at prediction horizon 96. Lower is better.

| Gate Type | ETTh1 | ETTm1 | AQWan | PEMS03 |
| --- | --- | --- | --- | --- |
| Uniform Gate | 0.353 | 0.283 | 0.714 | 0.135 |
| Linear Gate | 0.350 | 0.280 | 0.717 | 0.133 |
| MLP Gate | 0.355 | 0.281 | 0.710 | 0.131 |
| Exp Gate (Ours) | 0.347 | 0.277 | 0.708 | 0.127 |

**Ablation on horizon gating functions.** To justify the design of the horizon-conditioned structured extrapolation module, we further compare different gating functions for balancing the nonlinear backbone prediction and the low-rank structured extrapolation branch. Specifically, we consider four variants: Uniform Gate, which uses a shared constant fusion weight for all horizons; Linear Gate, which increases the extrapolation weight linearly with the forecasting horizon; MLP Gate, which predicts horizon-wise fusion weights from horizon embeddings; and the proposed Exp Gate, defined as β(h) = 1 − exp(−λh).

As shown in Table 12, the proposed exponential gate achieves the best overall performance while introducing only one learnable scalar parameter. Compared with the uniform gate, the exponential gate explicitly models the increasing need for structured extrapolation at farther horizons. Compared with the linear gate, it provides a learnable and smoother horizon-dependent transition. Although the MLP gate is more expressive, it introduces additional parameters and can overfit or produce less stable horizon-wise fusion, especially on smaller datasets. These results suggest that the proposed exponential gate offers a favorable balance between simplicity, inductive bias, and forecasting accuracy.

## B.6 Controlled information-density experiment.

To further validate the design motivation of our method from a mechanistic perspective, we construct a controlled synthetic forecasting experiment and systematically vary the information density of the input sequences. Specifically, we design four sequence settings, corresponding to low information density (Low-ID), stronger local dynamics (Local-Dynamics), more complex frequency structures (Spectral-Complexity), and high information density with both localized bursts and high-frequency complexity (High-ID). Based on these settings, we compare the relative gain of density-aware forecasting over uniform forecasting under different forecasting horizons. The results are shown in Fig. 5.

We observe that density-aware forecasting consistently outperforms uniform forecasting across all settings. More importantly, the gain is not constant, but increases systematically as the information density of the sequence becomes higher. Specifically, from Low-ID to High-ID, the relative improvement increases steadily across almost all horizons, indicating that information-density-driven non-uniform modeling becomes more beneficial when local temporal dynamics and frequency structures are more complex. Meanwhile, the relative gain generally decreases as the forecasting horizon becomes longer, but remains positive even at longer horizons. This suggests that the density-aware mechanism is not only effective for short-term forecasting, but can also provide sustained benefits over longer prediction ranges.

These results provide direct evidence for the core hypothesis of this work: when structural complexity becomes more non-uniform along temporal and spectral dimensions, uniform computation allocation becomes less efficient, whereas information-density-driven non-uniform modeling can better adapt to such heterogeneity and yield more stable performance improvements.

Table 13: Efficiency comparison between BucpTSF and TimeMixer on ETTh1. BucpTSF achieves lower forecasting errors with substantially fewer GFLOPs.

<table><tr><td rowspan="2"></td><td colspan="3">BucpTSF</td><td colspan="3">TimeMixer</td></tr><tr><td>MSE T</td><td>MAE</td><td>GFLOPs</td><td>MSE</td><td>MAE</td><td>GFLOPs</td></tr><tr><td>96</td><td>0.347</td><td>0.384</td><td>0.239</td><td>0.372</td><td>0.401</td><td>2.774</td></tr><tr><td>192</td><td>0.380</td><td>0.406</td><td>0.257</td><td>0.413</td><td>0.430</td><td>3.281</td></tr><tr><td>336</td><td>0.399</td><td>0.432</td><td>0.343</td><td>0.438</td><td>0.450</td><td>4.040</td></tr><tr><td>720</td><td>0.409</td><td>0.434</td><td>0.505</td><td>0.486</td><td>0.484</td><td>6.066</td></tr></table>

Relative gain of density-aware forecasting over uniform forecasting (%)

![](images/page_20_chart_3.jpg)

Figure 5: Relative gain of density-aware forecasting over uniform forecasting in the controlled synthetic experiment. The vertical axis corresponds to four synthetic sequence settings with increasing information density, while the horizontal axis corresponds to different forecasting horizons. As local dynamics and spectral complexity increase, density-aware forecasting brings increasingly larger gains, providing controlled experimental evidence for information-density-driven non-uniform computation allocation.

## B.7 Computational Efficiency and Robustness

We further evaluate the computational efficiency of BucpTSF in terms of giga floating-point operations (GFLOPs), a hardware-independent metric for computational cost. Following the same setting as TimeMixer on the ETTh1 dataset, we report the MSE, MAE, and GFLOPs under prediction lengths of 96, 192, 336, and 720. The comparison is shown in Table 13.

As shown in Table 13, BucpTSF consistently requires substantially fewer GFLOPs than TimeMixer across all prediction horizons. Specifically, BucpTSF uses only 0.239, 0.257, 0.343, and 0.505 GFLOPs for horizons 96, 192, 336, and 720, respectively, while TimeMixer requires 2.774, 3.281, 4.040, and 6.066 GFLOPs. This corresponds to about a 12× reduction in computational cost on average. Meanwhile, BucpTSF also achieves lower MSE and MAE across all horizons, indicating that the proposed information-density-driven non-uniform computation allocation improves computational efficiency without sacrificing forecasting accuracy.

## B.8 Robustness to Random Seeds

To evaluate the robustness of BucpTSF, we run the model with three different random seeds and report the mean and standard deviation of MSE and MAE. Results are averaged over all forecasting horizons for each dataset: ETTh1, ETTh2, Traffic, ECL, and AQWan are averaged over {96, 192, 336, 720}, while PEMS03 is averaged over {12, 24, 48, 96}. As shown in Table 14, BucpTSF exhibits small performance variance across different random seeds, with all standard deviations no larger than 0.002. This indicates that the proposed framework is stable and robust to random initialization.

Table 14: Robustness of BucpTSF under three random seeds. Results are reported as mean±standard deviation over three runs. Lower is better.

<table><tr><td rowspan="2">Metric</td><td colspan="2">ETTh1</td><td colspan="2">ETTh2</td><td colspan="2"> $\mathrm { T r a f f i c }$ </td></tr><tr><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td></tr><tr><td>Mean±Std.</td><td>0.384±0.000</td><td>0.414±0.001</td><td>0.328±0.001</td><td> $0 . 3 8 1   \pm   0 . 0 0 1$ </td><td>0.385±0.002</td><td>0.264±0.001</td></tr><tr><td rowspan="2">Metric</td><td>ECL</td><td></td><td>AQWan</td><td></td><td>PEMS03</td><td></td></tr><tr><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td></tr><tr><td>Mean±Std.</td><td>0.157±0.002</td><td>0.250±0.002</td><td>0.771±0.002</td><td>0.481±0.001</td><td>0.090±0.000</td><td>0.195±0.000</td></tr></table>

Table 15: Occlusion-based predictive utility versus temporal/spectral proxy responses. Spearman rank correlations (higher is stronger alignment).

| Dataset | Horizon | Temporal ρ | Spectral ρ |
| --- | --- | --- | --- |
| AQWan | 96 | 0.397 | 0.433 |
| AQWan | 192 | 0.686 | 0.729 |
| ETTh1 | 96 | 0.748 | 0.638 |
| ETTh1 | 192 | 0.367 | 0.476 |
| PEMS03 | 12 | 0.399 | 0.595 |
| PEMS03 | 24 | 0.385 | 0.422 |
| Mean | - | 0.497 | 0.549 |

## B.9 Alignment of Structural Proxies with Predictive Utility

To probe whether the model responses reflect forecasting usefulness rather than merely signal amplitude, we perform an occlusion-based diagnostic. For a temporal region or spectral mode k, define its utility as

$$
U _ { k } = \mathcal { L } ( \hat { \mathbf { Y } } _ { - k } , \mathbf { Y } ) - \mathcal { L } ( \hat { \mathbf { Y } } , \mathbf { Y } ) ,\tag{19}
$$

where $\hat { \mathbf { Y } } _ { - k }$ is obtained by masking component k and L is the forecasting loss. We calculate Spearman’s rank correlation between $U _ { k }$ and the corresponding temporal representation response or learned spectral-filter magnitude. Each setting uses 128 test samples with seed 42, following the rebuttal protocol.

All correlations are positive in the six examined settings, suggesting that more influential components generally elicit stronger learned responses. This supports the RR/FSI proxies as empirical mechanisms consistent with the proposed design principle, but does not imply identification of a unique information-density function or per-sample FLOP allocation.

## B.10 Learned Horizon-Gate Behavior

The gate $\beta ( h ) = 1 - \exp ( - \lambda _ { H } h )$ uses a nonnegative $\lambda _ { H }$ trained separately for each dataset and forecast length H. Table 16 reports the learned transition rate, cumulative quantity $\lambda _ { H } H$ , final gate $\beta ( H )$ , and mean of $\beta ( h )$ over $h = 1 , \ldots , H$ . While λ<sub>H</sub> tends to decrease for larger H, the endpoint and mean gate can increase, reflecting a slower per-step transition over a longer forecasting interval. This monotonicity applies within each fitted gate, not to error improvements across different horizon lengths.

A monotone gate is an inductive bias, not a universal property of forecasting data: sequences with persistent bursts or abrupt late changes might benefit from non-monotone alternatives.

## B.11 Matched Inference Efficiency

We additionally compare resource requirements under a matched ETTh1 setting (look-back length 512, prediction length 720, inference batch size 1, measured on the same GPU). Unlike the GFLOPs comparison in Table 13, this experiment reports parameter count, multiply–accumulate operations (MACs), peak inference memory, and end-to-end inference latency. These reflect fixed-graph efficiency rather than a sample-dependent computation mechanism.

Table 16: Learned horizon-gate behavior. Rounded values from the rebuttal; each H corresponds to a separately trained configuration.

| Dataset | H | λ<sub>H</sub> | λ<sub>H</sub>H | β(H) | Mean β |
| --- | --- | --- | --- | --- | --- |
| ETTh1 | 96 | 0.00623 | 0.598 | 0.45 | 0.25 |
| ETTh1 | 192 | 0.00452 | 0.868 | 0.58 | 0.33 |
| ETTh1 | 336 | 0.00358 | 1.203 | 0.70 | 0.42 |
| ETTh1 | 720 | 0.00238 | 1.714 | 0.82 | 0.52 |
| Traffic | 96 | 0.00832 | 0.799 | 0.55 | 0.31 |
| Traffic | 192 | 0.00562 | 1.079 | 0.66 | 0.39 |
| Traffic | 336 | 0.00425 | 1.428 | 0.76 | 0.47 |
| Traffic | 720 | 0.00295 | 2.124 | 0.88 | 0.59 |

Table 17: Matched ETTh1 inference-efficiency comparison (L = 512, H = 720, batch size 1). Measurements reported in the rebuttal.

| Model | Params (M) | MACs (M) | Peak memory (MB) | Latency (s) |
| --- | --- | --- | --- | --- |
| PatchTST | 6.30 | 225 | 672 | 0.0100 |
| BucpTSF | 3.91 | 182 | 79 | 0.0038 |

Under this setting, BucpTSF has lower values for all four reported resource metrics than PatchTST. The comparison is specific to the chosen dataset, horizon, and evaluation environment and does not establish minimal compute across all forecasting methods or settings.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and introduction summarize the main contributions and scope of BucpTSF, including information-density-driven non-uniform computation allocation, representation reorganization, frequency-selective interaction, and horizon-conditioned structured extrapolation. The claims are supported by the experimental results in the main paper and additional results in the appendix.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes]

Justification: We discuss the limitations of BucpTSF in the paper, including its additional architectural complexity compared with minimal forecasting backbones and the fact that the empirical validation is conducted on commonly used forecasting benchmarks rather than all possible real-world deployment scenarios.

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

Answer: [N/A]

Justification: The paper does not present formal theoretical results such as theorems or lemmas requiring proofs. The proposed method is validated primarily through empirical experiments.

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

Justification: The paper describes the model architecture, datasets, evaluation metrics, forecasting horizons, baseline comparisons, and implementation details needed to reproduce the main experimental results. Additional experimental details and full horizon-wise results are provided in the appendix.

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

Justification: We provide anonymized code and instructions in the supplemental material, including data preparation, training, and evaluation scripts for reproducing the main experimental results. The datasets used in this work are publicly available forecasting benchmarks.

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

Justification: The paper specifies the datasets, forecasting horizons, evaluation metrics, baseline methods, and training configurations used in the experiments. Additional implementation and hyperparameter details are included in the appendix.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: We report the mean and standard deviation over multiple runs for the key experiments supporting the main claims. The corresponding results and calculation protocol are provided in the experimental section or appendix.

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

Justification: We provide the computational environment used for the experiments, including the GPU types and memory. We also report GFLOPs-based efficiency comparisons in the appendix to characterize the computational cost of BucpTSF.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The research uses public forecasting datasets and does not involve human subjects, private personal data, or high-risk data collection. We have reviewed the NeurIPS Code of Ethics and believe the work conforms to it.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The paper discusses potential positive impacts of improved time-series forecasting, such as better decision-making in energy, traffic, and environmental monitoring, as well as possible risks from inaccurate predictions or misuse in high-stakes applications.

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

Justification: The paper does not release high-risk generative models, scraped datasets, or assets with a high risk of misuse. Therefore, specific safeguards for controlled release are not applicable.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes].

Justification: The paper uses standard public time-series forecasting benchmark datasets and properly cites their original sources or commonly adopted benchmark protocols. To the best of our knowledge, these datasets are publicly available for academic research. We follow their standard usage and preprocessing protocols and do not redistribute any restricted or proprietary assets.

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

Justification: The paper does not introduce or release new datasets, benchmarks, or other standalone assets. The contribution is a forecasting model and its empirical evaluation on existing datasets.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing, user studies, or experiments with human subjects.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing or human-subject research, so IRB approval or equivalent review is not applicable.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: The core method development, experiments, and scientific claims in this work do not involve LLMs as an important, original, or non-standard component. Any use of language tools, if any, was limited to writing, editing, or formatting and did not affect the methodology or experimental results.

## Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.