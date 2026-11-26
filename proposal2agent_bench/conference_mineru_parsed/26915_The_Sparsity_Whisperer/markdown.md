# The Sparsity Whisperer

**Linghao Kong** MIT linghao@mit.edu

**Inimai Subramanian** MIT inimai@mit.edu

**Micah Adler** MIT micah432@mit.edu

**Dan Alistarh** IST Austria dan.alistarh@ist.ac.at

**Dan Gutfreund** IBM dgutfre@us.ibm.com

**Nir Shavit** MIT & Red Hat AI shanir@mit.edu

## Abstract

Pruning reduces the inference cost of large language models, but existing criteria primarily preserve large activations or reconstruct layer outputs. We argue that this overlooks a key computation performed by particularly sparsity-sensitive neurons in the MLP up and gate projections: separating similar inputs into dissimilar outputs. This suggests that effective pruning should preserve not only activations, but also the differences between outputs more broadly. We introduce a family of difference-informed pruning methods built upon this principle. Wisp+ is a neuronwise, update-free method that prioritizes the input pairs each neuron separates most strongly relative to their distance. Wisp provides a more efficient layerwise alternative that scores weights using shared input-difference norms. Finally, Whisper extends global difference preservation to second-order reconstruction using a lightly regularized difference Hessian. Across Llama 2 and 3.1 models from 7B to 405B parameters, our second-order variant consistently improves over strong reconstruction-based baselines, while our update-free variants improve over activation-aware baselines, especially in constrained settings. The improvements over Wanda and SparseGPT extend to structured sparsity, downstream evaluations, and other model families. Augmenting stronger techniques such as RIA and ALPS with our difference-informed criteria yields further improvements, shifting the overall accuracy-runtime frontier outward at negligible additional cost. These results suggest that preserving output differences is a broadly useful and composable signal for post-training LLM sparsification.

## 1 Introduction

As large language models (LLMs) continue to scale, their computational costs increasingly constrain deployment. This has made post-training compression an important tool for reducing inference cost while preserving the capabilities of pretrained models [Lin et al., 2024, Frantar et al., 2022, Han et al., 2015, Sun et al., 2024, Zhang et al., 2024a, Liu et al., 2023, Lee et al., 2024]. Weight sparsity [LeCun et al., 1989, Hassibi and Stork, 1992] is one such form of compression, removing parameters by setting selected weights to zero, which reduces the number of stored nonzero weights and offers a path to inference acceleration on hardware and kernels that exploit sparsity [Mishra et al., 2021, Macko and Boža, 2025]. We study pruning in the one-shot setting, where a pretrained model is sparsified using only a small calibration set and no subsequent finetuning. This setting is well suited for LLMs, where the cost of retraining makes the choice of pruning criterion particularly important.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Code available at [https://github.com/Shavit-Lab/Whisper.](https://github.com/Shavit-Lab/Whisper)</span></small>

Existing one-shot pruning methods differ primarily in how they estimate weight saliency. Magnitude pruning [Hagiwara, 1994], the simplest approach, removes weights with the smallest absolute values, but degrades LLM performance sharply. Input-aware methods such as Wanda [Sun et al., 2024], and refinements such as RIA [Zhang et al., 2024a], scale weight values by activation statistics from a small calibration set and leave the remaining weights unchanged. SparseGPT [Frantar and Alistarh, 2023] has become a canonical second-order baseline for one-shot LLM pruning. It uses calibration inputs to form an approximate Hessian for a layerwise reconstruction problem, estimates the error induced by pruning individual weights, and updates the remaining weights to compensate. More recent methods such as ALPS [Meng et al., 2024] improve this reconstruction stage through stronger optimization. Together, these methods form a strong set of practical baselines, but they use calibration data primarily to estimate which weights support large activations or local reconstruction. This raises the question of whether other structure in the calibration set can provide useful saliency information.

A clue for such additional structure comes from Wasserstein neurons, a recently identified subpopulation of neurons that are unusually difficult to sparsify [Sawmya et al., 2025, Kong et al., 2026]. Unlike ordinary neurons, these units are characterized not primarily by large activations or large weight magnitudes, but by their input-output geometry: they tend to map similar input vectors to dissimilar output scalars. Prior work shows that this behavior is strongly associated with the Wasserstein distance (WD) of a neuron’s output distribution to a Gaussian baseline, thus terming high-WD units as Wasserstein neurons. These neurons’ sensitivity to pruning is especially apparent at higher sparsities and in more constrained settings. This suggests that pruning criteria may benefit from accounting for the geometry of the differences between output values more generally, rather than relying only on activation magnitude or reconstruction error.

Motivated by this insight, we develop a family of one-shot pruning methods that use output differences as an explicit saliency signal in the MLP up and gate projections, where Wasserstein neurons concentrate. The neuronwise variant of Wasserstein-Inspired Saliency Pruning (Wisp+) replaces Wanda’s activation-magnitude statistic with a saliency based on the pairs of calibration inputs that each neuron separates most strongly relative to their distance, leaving the surviving weights unchanged. Its more efficient layerwise counterpart, Wisp, instead uses a shared statistic based on pairwise input differences across the layer. The second-order method, Wasserstein-inspired Hessian-Informed Separation-Preserving Error Reconstruction (Whisper), retains SparseGPT’s weight updates but replaces its reconstruction geometry in the same projections with a Hessian constructed from pairwise input differences to preserve differences in output. Attention and down projections retain the corresponding baseline method, so our methods alter only the relevant criteria without changing model architecture or introducing additional optimization. We also use Wisp, Wisp+ and Whisper to denote their underlying difference-informed saliency statistics and Hessian geometry when incorporated into other pruning methods: while introduced through Wanda and SparseGPT, these components also improve the stronger RIA and ALPS formulations.

![](images/page_1_chart_3.jpg)

Performance of different pruning methods on the Llama 2 family

![](images/page_1_chart_5.jpg)

![](images/page_1_chart_6.jpg)

Figure 1: Unstructured sparsity scaling on Llama 2. Perplexity is shown for Llama 2 7B, 13B, and 70B as unstructured sparsity increases from 50% to 75% (lower is better). Wisp and Wisp+ consistently improve over Wanda in the no-update setting, while Whisper improves over SparseGPT at every sparsity and model size. The gains grow as pruning becomes more aggressive, suggesting that preserving pairwise output differences becomes increasingly important at high sparsity. Numbers written next to values indicate absolute perplexity improvement of Whisper over SparseGPT.

Empirically, we find that preserving output differences improves one-shot pruning across sparsity regimes, model scales, model families, and pruning formulations. On unstructured sparsity sweeps over the Llama 2 family, Wisp and Wisp+ consistently improve over Wanda and close the gap to SparseGPT, while Whisper improves over SparseGPT at every tested sparsity from 50% to 75%, with the largest gains appearing at higher sparsities (Figure 1). The same pattern holds under 2:4 structured sparsity and on downstream Open LLM Leaderboard v1-like evaluations: Wisp+ is the strongest no-update method, and Whisper obtains the best overall perplexity (PPL) and mean downstream score across the Llama 2 and 3.1 families (Table 2). The gains generalize to Mistral and Qwen models (Table 5), and they do not come from hidden runtime costs: Wisp runs at Wanda speed, Wisp+ remains faster than SparseGPT, and Whisper runs at approximately SparseGPT speed (Table 11). Moreover, the difference-informed signal composes with stronger pruning techniques: augmenting RIA with Wisp or Wisp+ improves RIA across all tested settings, while augmenting ALPS with Whisper improves ALPS in all but one setting, with negligible additional pruning time (Section 4.7). Together, these results show that output differentiation improves both update-free saliency pruning and second-order reconstruction, from canonical baselines to stronger recent methods. This consistency distinguishes the signal from method-specific saliency or solver refinements and supports separation preservation as a general principle for one-shot LLM sparsification.

## 2 Related Work

**Post-training compression** The high cost of LLM inference has motivated post-training compression methods such as quantization [Lin et al., 2024, Ashkboos et al., 2024, Frantar et al., 2022], activation sparsity [Lee et al., 2024, Liu et al., 2023], and weight sparsity. We focus on one-shot weight pruning, where a pretrained model is sparsified using a small calibration set and no subsequent finetuning. This setting avoids retraining cost, but makes the pruning criterion especially important.

**Canonical one-shot pruning backbones** SparseGPT [Frantar and Alistarh, 2023], building on the Optimal Brain Surgeon/Compression framework [Hassibi and Stork, 1992, Frantar and Alistarh, 2022], formulates pruning as a layerwise sparse reconstruction problem. Given calibration inputs, it forms an approximate Hessian $\dot { \mathbf { H } = \mathbf { X } \mathbf { X } ^ { T } }$ , prunes weights according to estimated reconstruction cost, and updates the remaining weights to compensate for pruning error. Wanda [Sun et al., 2024] instead provides a simpler first-order alternative, scoring weights by $| \mathbf { W } _ { i j } | \cdot \| \mathbf { X } _ { j } \| _ { 2 }$ and pruning without weight updates. These methods define two canonical practical regimes for one-shot LLM pruning: Wanda-style update-free saliency pruning and SparseGPT-style second-order reconstruction with weight updates. Our methods intervene directly in the calibration geometry of these regimes: Wisp and Wisp+ replace Wanda’s activation statistic with difference-informed saliencies, while Whisper replaces SparseGPT’s standard Hessian with a difference-informed second moment.

**Stronger pruning formulations** Recent methods strengthen Wanda- and SparseGPT-style pruning while remaining within comparable pruning paradigms. RIA [Zhang et al., 2024a] refines update-free saliency through normalized weight importance and activation statistics, while ALPS [Meng et al., 2024] improves sparse reconstruction through a stronger but costlier optimization procedure and post-processing. We therefore use RIA and ALPS as stronger recent baselines and test composability: RIA-Wisp and RIA-Wisp+ replace RIA’s activation statistic with difference-informed statistics, while ALPS-Whisper replaces ALPS’s reconstruction Hessian with our difference-informed geometry. Other approaches, including gradient-based scoring [Das et al., 2023], pruning-and-growing mask refinement [Zhang et al., 2024b], and symbolic saliency search [Dong et al., 2024] are more orthogonal to our intervention. To the best of our knowledge, prior work has not studied replacing activationbased reconstruction geometry with one that explicitly preserves pairwise output differences.

**Wasserstein neurons and interpretability-guided sparsity** Our work builds upon the findings of Sawmya et al. [2025] on Wasserstein neurons. They are a subpopulation of transformer MLP neurons concentrated within the up and gate projections whose output distributions have large WD from a Gaussian baseline and that map similar inputs to dissimilar outputs, a behavior quantified by their mapping difficulty metric, explained in more detail in Section A.6. These high-WD neurons are disproportionately sensitive to weight sparsification, with fragility increasing at higher sparsity. Prior work proposed Sparse Expansion to mitigate this high-sparsity fragility by routing inputs to multiple sparse experts, but doing so expands the sparse weights across 16 experts, making it better suited as a analytical framework than as a practical pruning method. In contrast, our methods add no additional components, instead converting output differentiation into practical pruning criteria.

## 3 Methodology

We first introduce Wisp+, which most directly captures the neuron-specific input-differentiating behavior that motivated our approach. We then develop Wisp, a more efficient layerwise formulation, and Whisper, which extends global difference preservation to second-order reconstruction.

For all three methods, we apply difference-informed criteria only to the MLP up and gate projections, where Wasserstein neurons are concentrated, retaining the corresponding baseline methods for attention and down projections. This choice is supported by our component-wise ablations, which show that the benefits of difference-informed pruning are concentrated in these projections (Table 4).

## 3.1 Wisp+: Neuronwise difference-informed saliency

Recent work suggests that individual Wasserstein neurons specialize in differentiating distinct subsets of input pairs [Kong et al., 2026]. We therefore begin by constructing a neuron-specific saliency that prioritizes the input pairs each neuron separates most strongly relative to their distance.

Consider a linear layer $\mathbf { W } \; \in \; \mathbb { R } ^ { n \times m }$ with n output neurons and m input channels. Let $\mathbf { X } =$ $[ \mathbf { x } _ { 1 } , \ldots , \mathbf { x } _ { s } ] \in \mathbb { R } ^ { m \times \vec { s } }$ denote the calibration inputs to the layer, where each column $\mathbf { x } _ { \ell } \in \mathbb { R } ^ { m }$ is one input vector. We write $\mathbf { X } _ { j } \in \mathbb { R } ^ { s }$ for the j-th input channel across the s calibration samples.

Let π be a random permutation of $\{ 1 , \ldots , s \}$ and let $\mathbf { X } _ { \pi } = [ \mathbf { x } _ { \pi ( 1 ) } , \ldots , \mathbf { x } _ { \pi ( s ) } ]$ be the corresponding column-permuted calibration matrix. We define $\Delta \mathbf { X } = \mathbf { \widetilde { X } } - \mathbf { \widetilde { X } } _ { \pi } ,$ so that the ℓ-th column is the sampled pairwise difference $\Delta \mathbf { X } _ { : , \ell } = \mathbf { x } _ { \ell } - \mathbf { x } _ { \pi ( \ell ) }$ . More details on sampling choices in Section A.3. For neuron i, let $y _ { i , \ell } = \mathbf { w } _ { i } \mathbf { x } _ { \ell }$ denote its scalar output on calibration input $\mathbf { x } _ { \ell } .$ . The output difference induced by the ℓ-th sampled pair is $\Delta y _ { i , \ell } = y _ { i , \ell } - y _ { i , \pi ( \ell ) } = \mathbf { w } _ { i } \Delta \mathbf { X } _ { : , \ell } .$ We score each sampled pair by the output separation induced per unit input distance: $\begin{array} { r } { r _ { i , \ell } = \frac { | \Delta y _ { i , \ell } | } { \| \Delta \mathbf { X } _ { : , \ell } \| _ { 2 } } } \end{array}$ . We then select the top K pair indices for neuron i: $\mathcal { P } _ { i } = \operatorname { T o p K } _ { \ell \in \{ 1 , \ldots , s \} } r _ { i , \ell } .$ In all experiments in the main text, $K = 0 . 0 0 5 s$

Given this neuron-specific pair set, we estimate which input channels are most involved in the separations that neuron i performs. For input channel $j ,$ we compute the average absolute channel difference over the selected pairs: $\textstyle \frac { 1 } { | \mathcal { P } _ { i } | } \sum _ { \ell \in \mathcal { P } _ { i } } ^ { \phantom { | \mathcal { P } _ { i } | } 1 } | \Delta \mathbf { X } _ { j , \ell } |$ We use an $\ell _ { 1 }$ statistic over the selected difference vectors as it performs better empirically than the corresponding $\ell _ { 2 }$ statistic in the neuronwise setting. The neuronwise difference-informed saliency is then $\begin{array} { r } { \mathbf { \widetilde { S } } _ { i j } ^ { \mathrm { W i s p + } } = \mathbf { \widetilde { | W } } _ { i j } | \cdot \frac { 1 } { | \mathcal { P } _ { i } | } \sum _ { \ell \in \mathcal { P } _ { i } } | \Delta \mathbf { X } _ { j , \ell } | } \end{array}$

Thus, Wisp+ prioritizes weights associated with the specific input pairs that each neuron maps unusually far apart relative to their distance. We further validate this connection to the motivating behavior by showing that Wisp+ assigns greater saliency to weights in Wasserstein neurons and better preserves their mapping difficulty under pruning (Figure $^ { 2 \mathrm { c , d ) } }$ . Additional ablations for the choice of K and neuron specialization proportion are provided in Section A.7.

Wisp+ is a first-order, no-update method. While it has additional cost arising from selecting neuronspecific pairs and computing the corresponding saliencies, it remains faster than SparseGPT in both asymptotic complexity and total pruning time (Tables 1 and 11).

## 3.2 Wisp: Layerwise difference-informed saliency

While Wisp+ directly targets neuron-specific input differentiation, preserving output differences more generally can also provide a useful pruning signal. We therefore introduce Wisp, a simpler and more efficient layerwise alternative that avoids neuron-specific pair selection and does not update weights.

For a pair of inputs $\mathbf { x } _ { 1 }$ and $\mathbf { x } _ { 2 } ,$ , their output difference under a linear layer is $\mathbf{W}\mathbf{x}_{1} - \mathbf{W}\mathbf{x}_{2} =$ $\mathbf { W } ( \mathbf { x } _ { 1 } - \mathbf { x } _ { 2 } )$ . Thus, preserving pairwise output differences after pruning amounts to preserving the layer outputs induced by differences between inputs.

Using the same calibration inputs and sampled differences $\Delta \mathbf { X }$ defined above, the output difference induced for neuron i by the ℓ-th pair is $\begin{array} { r } { \Delta y _ { i , \ell } = \mathbf { w } _ { i } \Delta \mathbf { X } _ { : , \ell } = \sum _ { j = 1 } ^ { m } \mathbf { W } _ { i j } \Delta \mathbf { X } _ { j , \ell } } \end{array}$ . Thus, the contribution of weight $\mathbf { W } _ { i j }$ to pairwise output separation across sampled pairs has magnitude proportional to $| \mathbf { W } _ { i j } | \cdot \| \Delta \mathbf { X } _ { j } \| _ { 2 }$ . We therefore define the layerwise difference-informed saliency $\mathbf { S } _ { i j } ^ { \mathrm { W i s p } } = | \mathbf { W } _ { i j } |$ $\| \Delta \mathbf { X } _ { j } \| _ { 2 }$ . More formally, this score also follows from a difference-preservation objective in which pruning is chosen to preserve W∆X rather than the ordinary layer outputs WX (Section A.2). Under a diagonal approximation and without updates to the surviving weights, pruning $\mathbf { W } _ { i j }$ incurs cost $\mathbf { W } _ { i j } ^ { 2 } \| \Delta \mathbf { X } _ { j } \| _ { 2 } ^ { 2 }$ . Ranking by the square root of this cost yields the saliency above.

Interestingly, the pairwise difference statistics underlying Wisp capture centered activation variation in expectation, up to a constant factor, yielding a deterministic implementation with nearly identical performance (Section A.4). We retain the pairwise framework because it directly expresses outputdifference preservation and enables Wisp+’s neuron-specific pair selection, which cannot be captured by a single, shared global statistic.

To connect general difference preservation more directly to the motivating behavior of separating similar inputs, we also evaluate nearest-neighbor pairing for Wisp. This improves performance particularly under constrained sparsity, while Wisp+ generally improves further through neuronspecific pair selection (Figure 2b). These more targeted approaches incur additional computational cost, so we retain Wisp with random pairing as the efficient layerwise method (Section A.3).

## 3.3 Whisper: Difference-informed Hessian reconstruction

The layerwise difference statistic ∆X also defines a natural second-order pruning objective. SparseGPT seeks to preserve the layer output WX on calibration inputs, yielding the standard Hessian $\mathbf { H } = \mathbf { X } \mathbf { X } ^ { T }$ . By contrast, our goal is to preserve the layer’s pairwise output separations, W∆X, where ∆X contains sampled differences between calibration inputs, constructed as before. Replacing the standard reconstruction target WX with the separation-preservation target $\mathbf { W } \Delta \mathbf { X }$ yields the difference Hessian $\mathbf { H } _ { \Delta } = \Delta \mathbf { \tilde { X } } \Delta \mathbf { X } ^ { T }$ . Thus, while Wisp can be viewed as a first-order diagonal approximation to preserving $\mathbf { W } \Delta \mathbf { X }$ , the full second-order analogue is obtained by using $\mathbf { H } _ { \Delta }$ in place of H. We provide the derivation in Section A.1. Similarly, this difference Hessian is equivalent up to scale to a centered covariance formulation, yielding a deterministic implementation of Whisper that closely matches the performance of our sampled formulation (Section A.4).

In practice, using only $\mathbf { H } _ { \Delta }$ can be unstable, as reconstruction overemphasizes preserving relative pairwise differences while discarding information about the absolute calibration output values. We therefore lightly regularize the difference Hessian with the standard activation Hessian. Let $\begin{array} { r } { \mu   =   \frac { \mathrm { t r } ( \mathbf { H } ) } { m } } \end{array}$ and $\begin{array} { r } { \mu _ { \Delta } = \frac { \mathrm { t r } ( \mathbf { H } _ { \Delta } ) } { m } } \end{array}$ . We first rescale $\mathbf { H } _ { \Delta }$ to match the average diagonal scale of H, and then define $\begin{array} { r } { \widetilde { \mathbf { H } }   =   \gamma \mathbf { H } + ( 1 - \gamma ) \frac { \mu } { \mu _ { \Delta } } \mathbf { H } _ { \Delta } } \end{array}$ where $\gamma$ is small, equal to 0.01 in all experiments. This interpolation preserves the difference-informed geometry while retaining a small amount of the standard reconstruction objective. More details about this regularization can be found in Section A.5.

Whisper uses $\widetilde { \mathbf { H } }$ as a drop-in replacement for the SparseGPT Hessian. The pruning score becomes $\mathbf { S } _ { i j } ^ { \widetilde { \mathrm { W h i s p e r } } } = | \mathbf { W } _ { i j } | ^ { 2 } / \Big [ ( \widetilde { \mathbf { H } } + \lambda \mathbf { I } ) ^ { - 1 } \Big ] _ { i }$ and the remaining weights are updated using the same reconstruction procedure as SparseGPT. $\overset { \mathcal { I } \mathcal { I } } { \lambda } = 0 . 0 1$ across all experiments for SparseGPT and Whisper.

We provide the pseudocode for our methods in Section A.10 and summarize the pruning metrics and complexities of our and prior methods below. Note that for Wisp and Wisp+, we follow the precedent established by Wanda and prune each neuron to the same sparsity level, as we do for Wanda itself.

| Method | Weight Update | Calibration | Pruning Metric S<sub>ij</sub> | Complexity |
| --- | --- | --- | --- | --- |
| Magnitude | ✗ | ✗ | \|W<sub>ij</sub>\| | O(1) |
| Wanda | ✗ | ✓ | \|W<sub>ij</sub>\| · ∥X<sub>j</sub>∥2 | O(d2hidden) |
| Wisp | ✗ | ✓ | \|W<sub>ij</sub>\| · ∥∆X<sub>j</sub>∥2 | O(d2hidden) |
| Wisp+ | ✗ | ✓ | \|W<sub>ij</sub>\| · \|P1i\| P<sub>ℓ</sub>∈P<sub>i</sub> \|∆X<sub>j</sub>,ℓ\| | O(d2hidden) |
| SparseGPT | ✓ | ✓ | \|W<sub>ij</sub>\|<sup>2</sup>/-(H + λI)<sup>-1</sup>jj | O(d3hidden) |
| Whisper | ✓ | ✓ | \|Wij\|2/h(He + λI)-1<sup>i</sup><sub>jj</sub> | O(d3hidden) |

Table 1: Comparison of difference-informed pruning methods with existing LLM pruning algorithms.

## 3.4 Evaluation protocol

We evaluate on Llama 2 (7B, 13B, 70B) [Touvron et al., 2023], Llama 3.1 (8B, 70B, 405B) [Dubey et al., 2024], Mistral 7B v0.3 [Jiang et al., 2023], Qwen3 (8B, 14B) [Yang et al., 2025], and Granite 4.1 (8B, 30B) [IBM Research, 2026]. For all methods, we use 128 sequences of 4096 tokens from the WikiText-2 [Merity et al., 2016] training set for calibration. Wisp, Wisp+, and Whisper form pairs within each calibration sequence rather than across the full set for memory efficiency, and per-sequence saliency is aggregated. We prune each linear layer to the same sparsity, skipping pruning the embedding layer and final language modeling head as is standard practice. We test both unstructured and 2:4 sparsity [Mishra et al., 2021], where two of every four consecutive weights are pruned for hardware acceleration. We use NVIDIA H100 and L40S GPUs for our experiments.

For language modeling, we report perplexity on the WikiText-2 test set. For downstream performance, we use the Language Model Evaluation Harness [Gao et al., 2024] to evaluate the sparsified models on an Open LLM Leaderboard v1-like task suite: ARC Challenge (25-shot) [Clark et al., 2018], MathQA (0-shot) [Amini et al., 2019], HellaSwag (10-shot) [Zellers et al., 2019], MMLU (5-shot) [Hendrycks et al., 2020], TruthfulQA-MC (0-shot) [Lin et al., 2022], and WinoGrande (5-shot) [Sakaguchi et al., 2021]. In all tables, lower perplexity and higher benchmark score indicate better performance.

## 4 Experimental Results

## 4.1 Language modeling capability scaling under unstructured sparsity

Figure 1 shows perplexity across the Llama 2 family as sparsity increases from 50% to 75%, with raw values in Table 12. For all three models, the same ordering emerges. Whisper consistently performs the best overall, improving over SparseGPT. Among methods without weight updates, Wisp and Wisp+ consistently outperform Wanda, with Wisp+ usually yielding the stronger performance.

The gains are more modest at lower sparsity, where all input-aware methods remain close, but grow as pruning becomes more aggressive. In particular, Wisp+ meaningfully reduces the performance gap from the baselines with and without weight updates, quantified as $\frac{\tilde{\mathrm{PPL}}_{\mathrm{Wanda}} - \mathrm{PPL}_{Wisp+}}{\mathrm{PPL}_{\mathrm{Wanda}} - \mathrm{PPL}_{\mathrm{SpareGPT}}}$ . At 65% sparsity, Wisp+ closes 68% of the Wanda-SparseGPT gap on Llama 2 7B, 78% on Llama 2 13B, and 67% on Llama 2 70B. Thus, although Wisp+ performs no weight updates, it recovers a large fraction of the benefit normally obtained by moving from first-order pruning to second-order reconstruction.

The difference-informed second-order method yields the strongest overall performance, with Whisper improving over SparseGPT at every reported sparsity and model size. These improvements are obtained using the same SparseGPT mask selection and weight-update rule, changing only the Hessian geometry in the MLP up and gate projections. Overall, as the number of remaining weights decreases, it becomes increasingly important to preserve directions along which outputs are separated.

## 4.2 Scaling across the Llama families

We measure the WikiText-2 perplexity and downstream benchmark scores for the Llama 2 and 3.1 families at 2:4 sparsity, 50% unstructured sparsity, and 65% unstructured sparsity (Table 2). The same pattern once again appears across both model families and across all sparsity settings. Among methods with weight updates, Whisper consistently improves over SparseGPT, yielding the best perplexity score in all reported configurations and the best benchmark score in all but one, in which Wisp and Wisp+ outperform it. Among methods without weight updates, Wisp improves over Wanda in nearly every setting, and Wisp+ usually improves further.

At 2:4 sparsity, Wisp+ is the best no-update method for all models for both language modeling and downstream performance, indicating that the difference-informed statistic provides a stronger saliency signal even under structured settings. Overall, the reconstruction-based Whisper yields the best perplexity and downstream performance for every model.

The gains become more pronounced at higher sparsity. At 65% unstructured sparsity, Wisp+ substantially improves over Wanda across all models, while Whisper improves over SparseGPT in both perplexity and mean downstream score. These results are consistent with the motivating hypothesis: as sparsity increases, preserving output-separation structure becomes increasingly important. At 50% sparsity, the models are less stressed, but the same ordering mostly persists. Whisper still obtains the lowest perplexity for every model, and its downstream mean is best or near-best across the table. This suggests that the difference-informed Hessian is not only useful in extreme pruning regimes, but also improves more practically relevant one-shot pruning settings. Raw scores provided in Section A.11.

|  |  |  | 7B | Lla1 | ma 2 3B | 7 | 0B |  | L8B | lama 3.17 | 0B | 405B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Method | Sparsity | PPL | Mean | PPL | Mean | PPL | Mean | PPL | Mean | PPL | Mean | PPL |
| Dense |  | 5.12 | 53.22 | 4.57 | 57.01 | 3.12 | 65.17 | 5.84 | 61.52 | 2.64 | 70.62 | 1.34 |
| Magnitude |  | 54.39 | 38.16 | 8.32 | 43.93 | 6.33 | 54.83 | 765.3 | 32.77 | 1.1e3 | 39.34 | 10.55 |
| Wanda |  | 10.53 | 39.39 | 7.79 | 43.94 | 4.97 | 57.13 | 18.87 | 36.81 | 7.84 | 56.76 | 4.60 |
| Wisp | 2:4 | 9.52 | 40.41 | 7.36 | 45.49 | 4.86 | 57.57 | 17.65 | 38.03 | 7.61 | 57.82 | 4.53 |
| Wisp+ |  | 9.20 | 40.79 | 7.24 | 46.00 | 4.81 | 57.79 | 16.70 | 38.40 | 7.51 | 58.01 | 4.50 |
| SparseGPT |  | 8.18 | 41.19 | 6.69 | 44.93 | 4.71 | 57.05 | 11.19 | 41.62 | 6.78 | 56.98 | 4.20 |
| Whisper |  | 7.56 | 41.98 | 6.29 | 46.60 | 4.51 | 58.39 | 10.18 | 42.24 | 6.40 | 58.22 | 4.06 |
| Magnitude |  | 14.89 | 45.25 | 6.37 | 51.12 | 4.99 | 60.54 | 150.9 | 38.66 | 17.91 | 54.14 | 40.27 |
| Wanda |  | 6.31 | 47.41 | 5.47 | 52.87 | 3.91 | 62.52 | 8.76 | 50.79 | 5.29 | 64.97 | 2.75 |
| Wisp | 50% | 6.25 | 47.65 | 5.42 | 53.28 | 3.89 | 62.81 | 8.62 | 51.31 | 5.25 | 64.92 | 2.73 |
| Wisp+ |  | 6.25 | 47.91 | 5.42 | 53.21 | 3.88 | 62.76 | 8.50 | 51.25 | 5.23 | 64.95 | 2.72 |
| SparseGPT |  | 6.09 | 48.35 | 5.34 | 52.84 | 3.81 | 62.66 | 7.80 | 53.16 | 4.94 | 65.77 | 2.59 |
| Whisper |  | 6.04 | 48.62 | 5.28 | 53.14 | 3.77 | 62.96 | 7.64 | 53.49 | 4.93 | 65.97 | 2.57 |
| Magnitude |  | 3.7e4 | 32.76 | 26.24 | 35.87 | 13.73 | 47.02 | 3.4e4 | 33.19 | 8.3e3 | 32.60 | 1.1e4 |
| Wanda |  | 18.81 | 33.92 | 11.33 | 36.72 | 5.89 | 54.31 | 36.48 | 32.44 | 9.83 | 49.41 | 5.64 |
| Wisp | 65% | 14.61 | 35.19 | 9.59 | 38.90 | 5.60 | 55.64 | 34.90 | 32.89 | 9.25 | 51.17 | 5.51 |
| Wisp+ |  | 13.17 | 36.05 | 9.04 | 39.71 | 5.44 | 55.83 | 30.09 | 33.10 | 9.01 | 51.55 | 5.48 |
| SparseGPT |  | 10.64 | 38.36 | 8.41 | 41.11 | 5.22 | 55.76 | 14.51 | 38.95 | 7.29 | 55.34 | 4.86 |
| Whisper |  | 9.46 | 39.67 | 7.54 | 42.57 | 4.83 | 57.71 | 13.07 | 39.37 | 6.88 | 56.00 | 4.68 |

Table 2: Performance on Llama 2 and 3.1. Bold indicates best overall performance and underline indicates best performance without weight updates. We report only perplexity for Llama 3.1 405B due to the prohibitive cost of downstream evaluation at this scale. Results collected over three trials.

## 4.3 Task-level behavior on Llama 2 70B

| Method | Sparsity | PPL | Mean | ARC-C | MathQA | HS | MMLU | TQA | WinoG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense |  | 3.12 | 65.17 | 67.32 | 38.32 | 87.27 | 69.65 | 44.82 | 83.66 |
| Magnitude |  | 6.33 | 54.83 | 55.97 | 30.35 | 78.36 | 50.73 | 39.90 | 73.64 |
| Wanda |  | 4.97 | 57.13 | 59.50 | 31.89 | 78.63 | 55.96 | 38.73 | 78.08 |
| Wisp | 2:4 | 4.86 | 57.57 | 59.16 | 31.98 | 79.41 | 56.92 | 39.63 | 78.32 |
| Wisp+ |  | 4.81 | 57.79 | 59.04 | 32.19 | 79.72 | 57.45 | 39.77 | 78.56 |
| SparseGPT |  | 4.71 | 57.05 | 58.96 | 32.51 | 78.20 | 57.26 | 37.43 | 77.95 |
| Whisper |  | 4.51 | 58.39 | 60.69 | 32.45 | 79.91 | 58.82 | 39.65 | 78.80 |

Table 3: Performance on Llama 2 70B at 2:4 sparsity. Bold indicates best performance and underline indicates best performance without weight updates. Results collected over three trials.

We provide a detailed task breakdown for Llama 2 70B. The improvements in Table 2 arise from multiple benchmarks rather than being driven by a single task.

## 4.4 Localizing and preserving input differentiation

Having established the benefits of difference-informed pruning, we investigate how increasingly targeted pair selection affects performance and whether Wisp+ preserves the neuron-specific input differentiation that motivates our approach.

First, the difference-informed saliencies remain correlated with Wanda due to their shared dependence on weight magnitude, but exhibit substantial off-diagonal variation (Figure 2a). We next examine whether input similarity itself contributes to the pruning signal by comparing Wisp with ∆X formed from random and from nearest-neighbor pairing. The latter consistently improves perplexity in more constrained settings, with Wisp+ generally improving further through neuron-specific, output-aware selection (Figure 2b). These results reinforce the motivating role of input differentiation, although more targeted pair selection increases pruning time. We therefore retain random-pair Wisp as the primary layerwise first-order method, as it captures much of the benefit at lower cost (Section A.3).

![](images/page_7_chart_0.jpg)

![](images/page_7_chart_1.jpg)

![](images/page_7_chart_2.jpg)

![](images/page_7_chart_3.jpg)

Figure 2: Analysis of difference-informed pruning and input differentiation. Saliency comparison of Wisp, nearest-neighbor Wisp, and Wisp+ against Wanda (a). Perplexity in the Llama 2 family as pair selection becomes more targeted (b). Preservation of mapping difficulty (MD) in Wasserstein neurons under increasing sparsity (c). Wisp+ weight saliency distributions for Wasserstein versus randomly chosen neurons (d). (a,c,d) Analysis performed in second gate projection of Llama 3.1 8B. MD is used only for diagnostic analysis, not pruning. Error bars indicate one standard error of the mean.

We next investigate whether these criteria preserve the motivating neuron-specific behavior. Following Kong et al. [2026], we define Wasserstein neurons as those with the top 1% mapping difficulty (MD), which measures their ability to separate similar inputs. We use the formulation established in prior work, with implementation details in Section A.6. Under pruning, Wisp+ preserves MD most effectively, particularly at high sparsity (Figure 2c). In contrast, Wisp and its nearest-neighbor variant track Wanda more closely, since their shared layerwise statistics do not explicitly target the separations performed by individual neurons. Thus, improvements in overall perplexity need not translate directly into preservation of this neuron-specific diagnostic.

Finally, we examine whether Wisp+ localizes saliency to weights in Wasserstein neurons. Compared to an equal number of randomly selected neurons, Wasserstein neurons exhibit a substantially heavier tail of high-saliency weights (Figure 2d). While prior work used Wasserstein distance and MD to identify these neurons [Sawmya et al., 2025], Wisp+ provides weight-level saliency associated with their behavior. Together, these results show that Wisp+ not only improves pruning performance but also better preserves the motivating phenomenon, without using MD directly in its pruning criterion.

## 4.5 Component-wise comparisons

We validate where difference-informed pruning is most useful. For each component type, we prune only that component in Llama 2 7B at 2:4 sparsity and compare the corresponding standard and difference-informed criteria in terms of final perplexity. The gains are concentrated in the MLP gate and up projections, especially when both are pruned together. This matches the motivation from Wasserstein neurons, which are most prominently observed there [Sawmya et al., 2025]. Other components are less consistent: the MLP down projection worsens under difference-informed saliency, and attention shows mixed behavior, with a small gain for Wisp+ but not for Wisp or Whisper. We therefore use the difference-informed criteria only for the MLP gate and up projections throughout the paper, and retain the corresponding baseline method for attention and down projections.

| Component | % of all parameters | Wanda | Wisp | Wisp+ | SparseGPT | Whisper |
| --- | --- | --- | --- | --- | --- | --- |
| MLP gate | 22.3% | 5.8410 | 5.8162 | 5.7224 | 5.4557 | 5.4203 |
| MLP up | 22.3% | 5.5759 | 5.5704 | 5.5724 | 5.4686 | 5.4696 |
| MLP gate + up | 44.6% | 6.7854 | 6.6412 | 6.5035 | 6.0176 | 5.9018 |
| MLP down | 22.3% | 5.6289 | 5.6762 | 5.7318 | 5.5273 | 5.5414 |
| Attention | 33.1% | 6.7038 | 6.7617 | 6.6270 | 5.7504 | 5.7743 |

Table 4: Component-wise comparison of standard and difference-informed pruning criteria. Values report WikiText-2 test perplexity. Results are averaged over three trials.

## 4.6 Generalization to Mistral and Qwen

We next evaluate whether the gains generalize beyond the Llama families. Table 5 reports 2:4 sparsity results for Mistral 7B v0.3, Qwen3 8B Base, and Qwen3 14B Base.

<table><tr><td rowspan="2">Method</td><td colspan="2">Mistral 7B v0.3</td><td colspan="2">Qwen3 8B Base</td><td colspan="2">Qwen3 14B Base</td></tr><tr><td>PPL</td><td>Mean</td><td>PPL</td><td>Mean</td><td>PPL</td><td>Mean</td></tr><tr><td>Dense</td><td>4.95</td><td>60.56</td><td>6.51</td><td>68.25</td><td>5.95</td><td>71.70</td></tr><tr><td>Magnitude</td><td>13.49</td><td>42.12</td><td>754.4</td><td>31.92</td><td>121.3</td><td>41.57</td></tr><tr><td>Wanda</td><td>9.64</td><td>41.49</td><td>11.33</td><td>50.31</td><td>8.81</td><td>56.66</td></tr><tr><td>Wisp</td><td>8.97</td><td>42.74</td><td>11.18</td><td>50.49</td><td>8.68</td><td>56.65</td></tr><tr><td>Wisp+</td><td>8.64</td><td>43.05</td><td>10.86</td><td>50.46</td><td>8.55</td><td>57.03</td></tr><tr><td>SparseGPT</td><td>7.47</td><td>44.79</td><td>9.04</td><td>51.12</td><td>7.80</td><td>57.82</td></tr><tr><td>Whisper</td><td>6.91</td><td>45.97</td><td>8.82</td><td>51.45</td><td>7.65</td><td>58.11</td></tr></table>

Table 5: Performance on Mistral 7B v0.3, Qwen3 8B Base, and Qwen3 14B Base at 2:4 sparsity. Bold indicates best performance and underline indicates best performance without weight updates. Results collected over three trials.

These results show that the benefit of preserving input differentiation is not specific to Llama 2 or Llama 3.1. The improvements transfer across architectures and model families, including both Mistral and Qwen models. This supports the view that pairwise input separation provides a general calibration signal for post-training sparsification. Additional results on Granite 4.1 in Section A.11.5.

## 4.7 Composability with stronger pruning methods

We next test whether difference-informed pruning composes with stronger methods. RIA augments Wanda-style pruning with row and column normalized weight importance and modified activation scaling. We form RIA-Wisp and RIA-Wisp+ by retaining RIA’s weight normalization while replacing its activation statistic in the MLP gate and up projections with the corresponding Wisp or Wisp+ difference statistic. Similarly, ALPS improves second-order pruning through a stronger sparsereconstruction optimizer. We form ALPS-Whisper by retaining the complete ALPS procedure and hyperparameters while replacing its standard Hessian in the gate and up projections with the Whisper regularized difference-informed Hessian, using the same $\gamma = 0 . 0 1$ . More details in Section A.9.

|  | Ll | ama 2 7 | B | Ll | ama 2 1 | 3B | Ll | ama 2 7 | 0B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Method | 2:4 | 50% | 65% | 2:4 | 50% | 65% | 2:4 | 50% | 65% |
| RIA | 10.24 | 6.25 | 18.23 | 7.48 | 5.39 | 10.22 | 4.91 | 3.84 | 5.79 |
| RIA-Wisp | 9.57 | 6.22 | 15.83 | 7.19 | 5.38 | 9.30 | 4.85 | 3.83 | 5.59 |
| RIA-Wisp+ | 9.34 | 6.21 | 14.52 | 7.13 | 5.37 | 8.94 | 4.81 | 3.83 | 5.46 |
| ALPS | 7.22 | 5.88 | 8.24 | 6.11 | 5.17 | 6.80 | 4.50 | 3.74 | 4.80 |
| ALPS-Whisper | 7.04 | 5.89 | 7.94 | 5.97 | 5.15 | 6.54 | 4.41 | 3.72 | 4.66 |

Table 6: Composability with stronger pruning methods on WikiText-2. Difference-informed variants improve RIA in all settings and ALPS in all but one. Bold indicates best performance and underline indicates best performance without weight updates. Results are averaged over three trials.

Across Llama 2 7B, 13B, and 70B at 2:4, 50%, and 65% sparsity, RIA-Wisp improves upon RIA in all nine settings with negligible pruning time overhead. RIA-Wisp+ improves further, showing that difference-informed saliency is complementary to RIA’s weight normalization. ALPS-Whisper similarly improves ALPS in eight of nine settings with at most 1.5% additional pruning time; the sole exception differs by only 0.01 perplexity for Llama 2 7B at 50% sparsity. Figure 3 illustrates the resulting accuracy-runtime tradeoff at 2:4 sparsity. In particular, on Llama 2 70B, Whisper nearly matches ALPS (4.51 compared to 4.50 perplexity) while requiring only 20% total pruning time, and ALPS-Whisper further reduces perplexity to 4.41 at essentially the same cost as ALPS. Thus, difference-informed criteria are not specific to Wanda or SparseGPT, but improve stronger pruning formulations and shift the overall accuracy-runtime frontier. Full results provided in Section A.11.6.

Perplexity vs. end-to-end pruning time on the Llama 2 family at 2:4 sparsity

![](images/page_9_chart_1.jpg)

![](images/page_9_chart_2.jpg)

![](images/page_9_chart_3.jpg)

Figure 3: Difference-informed pruning shifts the accuracy-runtime frontier outward. Perplexity vs. end-to-end pruning time is shown for the Llama 2 family at 2:4 sparsity (lower-left is better). Orange markers denote baseline pruning methods, while blue markers denote their difference-informed counterparts. Filled markers denote Pareto-efficient methods and hollow markers denote dominated methods. Lines connect Pareto-efficient points within each group, and the shaded region highlights the improvement in attainable accuracy-runtime tradeoffs. Results collected over three trials.

## 5 Limitations

Our experiments focus on dense pretrained language models and one-shot pruning without subsequent finetuning. This is the standard setting for many LLM sparsity studies, since dense models provide a controlled benchmark for comparing pruning criteria without additional architectural or systems complications. Extending the method to mixture of experts (MoE) models is an interesting direction, but MoE sparsification generally requires more engineering around routing and load balancing. Because MoE architectures allocate a larger fraction of parameters to expert MLP up and gate projections, difference-informed pruning may be especially useful there. Similarly, our techniques only modify the saliencies of the up and gate projections, and we do not propose changes to the down or attention projections. Despite this restriction, we observe consistent performance. We also do not study post-pruning finetuning or recovery training. Finetuning could improve all pruning methods, but it would also act as a confound. We therefore isolate the pure one-shot setting, where differences between methods can be attributed directly to the pruning criterion or reconstruction geometry.

## Conclusion and Discussion

Across sparsity patterns, model scales, model families, and pruning formulations, our results show that one-shot pruning benefits from preserving pairwise output differences. Wisp+ demonstrates that accounting for how individual neurons differentiate similar inputs improves pruning, while also better preserving this motivating behavior. Wisp shows that a simpler layerwise difference statistic also improves Wanda at essentially the same cost. Whisper extends global difference preservation to second-order pruning by replacing SparseGPT’s activation Hessian with a lightly regularized difference-informed Hessian. Across our primary Wanda and SparseGPT comparisons, Whisper obtains the lowest perplexity in every pruned setting and improves downstream averages across Llama, Mistral, and Qwen models. Composing these criteria with RIA and ALPS shifts the accuracy-runtime frontier outward: RIA-Wisp and RIA-Wisp+ improve RIA and ALPS-Whisper improves ALPS in nearly every setting with negligible additional pruning time. Together, these results establish difference-informed pruning as a broadly effective principle for one-shot LLM sparsification, improving performance across backbones, saliency formulations, and reconstruction solvers.

More broadly, our findings suggest that pruning criteria may benefit by being tailored to the computation performed by each model component. The MLP up and gate projections appear to rely on maintaining differences between outputs, and preserving this behavior improves sparsification. Other components may require different preservation principles. We hope this work motivates the development of component-specific pruning criteria that preserve not only large activations or reconstruction fidelity, but also the functional role each component plays in the model.

## Acknowledgments

The authors would like to thank Nima Dehmamy, Daniel Weidele, Eldar Kurtic, Alexandre Mar- ´ ques, Rebecca Lin, Timothy Gomez, and Shashata Sawmya for providing insightful feedback and constructive discussions during the development of this work.

This project was supported by an MIT-IBM Watson AI Lab grant, by Jane Street, by Lightspeed, and by the MIT UROP Office. Computational resources were provided by the MIT Office of Research Computing and Data.

## References

Aida Amini, Saadia Gabriel, Shanchuan Lin, Rik Koncel-Kedziorski, Yejin Choi, and Hannaneh Hajishirzi. Mathqa: Towards interpretable math word problem solving with operation-based formalisms. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 2357–2367, 2019.

Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L Croci, Bo Li, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. Quarot: Outlier-free 4-bit inference in rotated llms. arXiv preprint arXiv:2404.00456, 2024.

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge. arXiv preprint arXiv:1803.05457, 2018.

Rocktim Jyoti Das, Mingjie Sun, Liqun Ma, and Zhiqiang Shen. Beyond size: How gradients shape pruning decisions in large language models. arXiv preprint arXiv:2311.04902, 2023.

Peijie Dong, Lujun Li, Zhenheng Tang, Xiang Liu, Xinglin Pan, Qiang Wang, and Xiaowen Chu. Pruner-zero: Evolving symbolic pruning metric from scratch for large language models. In Proceedings of the 41st International Conference on Machine Learning. PMLR, 2024.

Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Elias Frantar and Dan Alistarh. Optimal brain compression: A framework for accurate post-training quantization and pruning. Advances in Neural Information Processing Systems, 35:4475–4488, 2022.

Elias Frantar and Dan Alistarh. Sparsegpt: Massive language models can be accurately pruned in one-shot. In International Conference on Machine Learning, pages 10323–10337. PMLR, 2023.

Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. Gptq: Accurate post-training quantization for generative pre-trained transformers. arXiv preprint arXiv:2210.17323, 2022.

Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Alain Le Noac’h, Haonan Li, Kyle McDonell, Niklas Muennighoff, Chris Ociepa, Jason Phang, Laria Reynolds, Hailey Schoelkopf, Aviya Skowron, Lintang Sutawika, Eric Tang, Anish Thite, Ben Wang, Kevin Wang, and Andy Zou. The language model evaluation harness, 07 2024. URL [https://zenodo.org/records/12608602.](https://zenodo.org/records/12608602)

Masafumi Hagiwara. A simple and effective method for removal of hidden units and weights. Neurocomputing, 6(2):207–218, 1994.

Song Han, Jeff Pool, John Tran, and William Dally. Learning both weights and connections for efficient neural network. Advances in neural information processing systems, 28, 2015.

Babak Hassibi and David Stork. Second order derivatives for network pruning: Optimal brain surgeon. Advances in neural information processing systems, 5, 1992.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. arXiv preprint arXiv:2009.03300, 2020.

IBM Research. Granite 4.1 llms: How they’re built. [https://huggingface.co/blog/ibm-granite/granite-4-1](https://huggingface.co/blog/ibm-granite/granite-4-1), 2026.

Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. Mistral 7b. arXiv preprint arXiv:2310.06825, 2023.

Linghao Kong, Angelina Ning, Micah Adler, and Nir Shavit. Negative pre-activations differentiate syntax. In The Fourteenth International Conference on Learning Representations, 2026.

Yann LeCun, John Denker, and Sara Solla. Optimal brain damage. Advances in neural information processing systems, 2, 1989.

Je-Yong Lee, Donghyun Lee, Genghan Zhang, Mo Tiwari, and Azalia Mirhoseini. Cats: Contextuallyaware thresholding for sparsity in large language models. arXiv preprint arXiv:2404.08763, 2024.

Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. Awq: Activation-aware weight quantization for on-device llm compression and acceleration. Proceedings of Machine Learning and Systems, 6: 87–100, 2024.

Stephanie Lin, Jacob Hilton, and Owain Evans. Truthfulqa: Measuring how models mimic human falsehoods. In Proceedings of the 60th annual meeting of the association for computational linguistics (volume 1: long papers), pages 3214–3252, 2022.

Zichang Liu, Jue Wang, Tri Dao, Tianyi Zhou, Binhang Yuan, Zhao Song, Anshumali Shrivastava, Ce Zhang, Yuandong Tian, Christopher Re, et al. Deja vu: Contextual sparsity for efficient llms at inference time. In International Conference on Machine Learning, pages 22137–22176. PMLR, 2023.

Vladimír Macko and Vladimír Boža. Macko: Sparse matrix-vector multiplication for low sparsity. arXiv preprint arXiv:2511.13061, 2025.

Xiang Meng, Kayhan Behdin, Haoyue Wang, and Rahul Mazumder. Alps: Improved optimization for highly sparse one-shot pruning for large language models. Advances in Neural Information Processing Systems, 37:37594–37625, 2024.

Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. arXiv preprint arXiv:1609.07843, 2016.

Asit Mishra, Jorge Albericio Latorre, Jeff Pool, Darko Stosic, Dusan Stosic, Ganesh Venkatesh, Chong Yu, and Paulius Micikevicius. Accelerating sparse deep neural networks. arXiv preprint arXiv:2104.08378, 2021.

Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. Communications of the ACM, 64(9):99–106, 2021.

Shashata Sawmya, Linghao Kong, Ilia Markov, Dan Alistarh, and Nir N Shavit. Wasserstein distances, neuronal entanglement, and sparsity. In The Thirteenth International Conference on Learning Representations, 2025.

Mingjie Sun, Zhuang Liu, Anna Bair, and J. Zico Kolter. A simple and effective pruning approach for large language models. In The Twelfth International Conference on Learning Representations, 2024.

Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. arXiv preprint arXiv:2307.09288, 2023.

An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.

Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. Hellaswag: Can a machine really finish your sentence? arXiv preprint arXiv:1905.07830, 2019.

Yingtao Zhang, Haoli Bai, Haokun Lin, Jialin Zhao, Lu Hou, and Carlo Vittorio Cannistraci. Plugand-play: An efficient post-training pruning method for large language models. In The Twelfth International Conference on Learning Representations, 2024a.

Yuxin Zhang, Lirui Zhao, Mingbao Lin, Yunyun Sun, Yiwu Yao, Xingjia Han, Jared Tanner, Shiwei Liu, and Rongrong Ji. Dynamic sparse no training: Training-free fine-tuning for sparse LLMs. In The Twelfth International Conference on Learning Representations, 2024b.

## A Appendix

## A.1 Difference preservation objective

Consider a linear layer with dense weights W and sparse weights $\widehat { \mathbf { W } }$ . Standard layerwise reconstruction methods such as SparseGPT aim to preserve the layer output on calibration inputs:

$$
\operatorname* { m i n } _ { \widehat { \mathbf { W } } } \left\| \mathbf { W } \mathbf { X } - \widehat { \mathbf { W } } \mathbf { X } \right\| _ { F } ^ { 2 }
$$

Writing $\mathbf { E } = \mathbf { W } - \widehat { \mathbf { W } }$ , this becomes

$$
\| \mathbf { E } \mathbf { X } \| _ { F } ^ { 2 } = \operatorname { t r } ( \mathbf { E } \mathbf { X } \mathbf { X } ^ { T } \mathbf { E } ^ { T } )
$$

Letting $\mathbf { e } _ { i }$ denote row i of $\mathbf { E } ,$ we can equivalently write this objective as

$$
\| \mathbf { E } \mathbf { X } \| _ { F } ^ { 2 } = \sum _ { i = 1 } ^ { n } \mathbf { e } _ { i } \mathbf { X } \mathbf { X } ^ { T } \mathbf { e } _ { i } ^ { T } .
$$

Thus, for each output row, the reconstruction objective is a quadratic form whose curvature matrix is:

$$
\mathbf { H } = \mathbf { X } \mathbf { X } ^ { T }
$$

Our goal is instead to preserve the layer’s ability to separate paired calibration inputs. Let

$$
\Delta \mathbf { X } = \mathbf { X } - \mathbf { X } _ { \pi }
$$

be the matrix of sampled pairwise differences. The corresponding objective is

$$
\min_{\widehat{\mathbf{W}}} \left\| \mathbf{W} \Delta \mathbf{X} - \widehat{\mathbf{W}} \Delta \mathbf{X} \right\|_F^2 = \min_{\widehat{\mathbf{W}}} \| \mathbf{E} \Delta \mathbf{X} \|_F^2
$$

Expanding gives

$$
\| \mathbf { E } \Delta \mathbf { X } \| _ { F } ^ { 2 } = \operatorname { t r } \left( \mathbf { E } \Delta \mathbf { X } \Delta \mathbf { X } ^ { T } \mathbf { E } ^ { T } \right) = \sum _ { i = 1 } ^ { n } \mathbf { e } _ { i } \Delta \mathbf { X } \Delta \mathbf { X } ^ { T } \mathbf { e } _ { i } ^ { T }
$$

Thus, preserving pairwise output differences yields the difference curvature matrix

$$
\mathbf { H } _ { \Delta } = \Delta \mathbf { X } \Delta \mathbf { X } ^ { T }
$$

This, with the addition of light regularization, is the Hessian used by Whisper.

Since Whisper otherwise follows the SparseGPT update rule, replacing H by the regularized difference Hessian $\begin{array} { r } { \widetilde { \mathbf { H } } = \gamma \mathbf { H } + ( 1 - \gamma ) \frac { \mu } { \mu _ { \Delta } } \mathbf { H } _ { \Delta } } \end{array}$ directly yields the score

$$
\mathbf { S } _ { i j } ^ { \mathrm { W h i s p e r } } = \frac { | \mathbf { W } _ { i j } | ^ { 2 } } { \left[ ( \widetilde { \mathbf { H } } + \lambda \mathbf { I } ) ^ { - 1 } \right] _ { j j } } ,
$$

## A.2 Diagonal approximation and Wisp

The same difference-preservation objective also yields the first-order Wisp saliency under a diagonal approximation to the curvature. For one output row i, the difference-preserving reconstruction error is

$$
\mathbf { e } _ { i } \mathbf { H } _ { \Delta } \mathbf { e } _ { i } ^ { T }
$$

with the Hessian of differences

$$
\mathbf { H } _ { \Delta } = \Delta \mathbf { X } \Delta \mathbf { X } ^ { T }
$$

where $\mathbf { e } _ { i } = \mathbf { w } _ { i } - \widehat { \mathbf { w } } _ { i }$ . If we ignore cross-channel interactions by approximating

$$
\mathbf { H } _ { \Delta } \approx \operatorname { d i a g } ( \mathbf { H } _ { \Delta } )
$$

then the row-wise objective becomes

$$
\sum _ { j = 1 } ^ { m } e _ { i j } ^ { 2 } ( \mathbf { H } _ { \Delta } ) _ { j j }
$$

Since

$$
( \mathbf { H } _ { \Delta } ) _ { j j } = \sum _ { \ell = 1 } ^ { s } ( \Delta \mathbf { X } _ { j , \ell } ) ^ { 2 } = \| \Delta \mathbf { X } _ { j } \| _ { 2 } ^ { 2 } .
$$

the diagonal reconstruction error is

$$
\sum _ { j = 1 } ^ { m } ( \mathbf { W } _ { i j } - \widehat { \mathbf { W } } _ { i j } ) ^ { 2 } \| \Delta \mathbf { X } _ { j } \| _ { 2 } ^ { 2 }
$$

In a no-update pruning rule, removing weight $\mathbf { W } _ { i j }$ sets $\widehat { \mathbf { W } } _ { i j } = 0$ , and therefore incurs diagonal cost

$$
\mathbf { W } _ { i j } ^ { 2 } \| \Delta \mathbf { X } _ { j } \| _ { 2 } ^ { 2 }
$$

Ranking weights by this cost is equivalent to ranking by its square root,

$$
| | \mathbf { W } _ { i j } | | \| \Delta \mathbf { X } _ { j } \| _ { 2 }
$$

which is precisely the Wisp saliency. This is directly analogous to the diagonal reconstruction view of Wanda, with the activation norm $\| \mathbf { X } _ { j } \| _ { 2 }$ replaced by the difference norm $\| \Delta \mathbf { X } _ { j } \| _ { 2 }$

## A.3 Sampling approach details

To test whether additional samples of pairwise differences improves performance, we increase the number of independent random permutations to obtain $N \in \tilde { \{ s , 2 s , 4 s , 8 s } }$ , 16s} pairs per calibration sequence of length s, keeping $\tilde { K } = 0 . 0 0 5 N$ for Wisp+.

<table><tr><td rowspan="2">Method</td><td colspan="5">Sampled pairs per sequence</td></tr><tr><td>S</td><td>2s</td><td>4s</td><td>8s</td><td>16s</td></tr><tr><td>Wisp</td><td>9.52</td><td>9.54</td><td>9.52</td><td>9.54</td><td>9.52</td></tr><tr><td>Wisp+</td><td>9.20</td><td>9.21</td><td>9.21</td><td>9.20</td><td>9.23</td></tr><tr><td>Whisper</td><td>7.56</td><td>7.57</td><td>7.55</td><td>7.56</td><td>7.54</td></tr></table>

Table 7: One permutation per calibration sequence is sufficient in practice. We report WikiText-2 perplexity for Llama 2 7B at 2:4 sparsity. Results are averaged over three trials.

Performance remains essentially unchanged across all pair counts for Wisp, Wisp+, and Whisper, indicating that one permutation $\bar { ( } N = s )$ is sufficient in practice and more computationally efficient.

Furthermore, to directly isolate whether input similarity itself contributes to the pruning signal, even without Wisp+’s neuron-specific saliency, we run the following nearest neighbor pairing ablation for Wisp. For a calibration sequence containing activation vectors $\mathbf { x } _ { 1 } , \mathbf { x } _ { 2 } , \ldots \mathbf { x } _ { s }$ , rather than forming ∆X using a random permutation to create pairs as in Section 3.2, we now directly find the nearest neighbor of each $\mathbf { x } _ { i }$ via the $L _ { 2 }$ norm: $n ( i ) = \mathrm { \small \sf { a r g m i n } } _ { j \in \{ 1 , 2 , . . . s \} , j \neq i } | | \mathbf { x } _ { i } - \mathbf { x } _ { j } | | _ { 2 }$

We then form $\Delta \mathbf { x } _ { i } ^ { N N } = \mathbf { x } _ { i } - \mathbf { x } _ { n ( i ) }$ and thus construct $\Delta \mathbf { X } _ { N N } = [ \mathbf { x } _ { 1 } - \mathbf { x } _ { n ( 1 ) } , \mathbf { x } _ { 2 } - \mathbf { x } _ { n ( 2 ) } , \ldots \mathbf { x } _ { s } -$ $\mathbf { x } _ { n ( s ) } ]$ . This preserves the same number of pairwise differences as the random-permutation implementation. All other aspects of Wisp and the evaluation protocol remain unchanged for this diagnostic ablation. We report WikiText-2 perplexity averaged over three trials.

<table><tr><td rowspan="2">Method</td><td colspan="3">Llama 2 7B</td><td colspan="3">Llama 2 13B</td><td colspan="3">Llama 2 70B</td></tr><tr><td>2:4</td><td>50%</td><td>65%</td><td>2:4</td><td>50%</td><td>65%</td><td>2:4</td><td>50%</td><td>65%</td></tr><tr><td>Wisp with random pairs</td><td>9.52</td><td>6.25</td><td>14.61</td><td>7.36</td><td>5.42</td><td>9.59</td><td>4.86</td><td>3.89</td><td>5.60</td></tr><tr><td>Wisp with nearest neighbors</td><td>9.42</td><td>6.26</td><td>14.14</td><td>7.27</td><td>5.41</td><td>9.33</td><td>4.84</td><td>3.88</td><td>5.53</td></tr><tr><td>Wisp+</td><td>9.20</td><td>6.25</td><td>13.17</td><td>7.24</td><td>5.42</td><td>9.04</td><td>4.81</td><td>3.88</td><td>5.44</td></tr></table>

Table 8: Nearest neighbor pairing ablation on the Llama 2 family. Replacing random pairs in Wisp with nearest neighbor input activation pairs consistently improves perplexity in the more constrained 2:4 and 65% sparsity settings, while performance remains similar at 50% sparsity. Wisp+ generally improves further through neuron-specific, output-aware pair selection. Results are averaged over three trials.

| Method | Llama 2 7B | Llama 2 13B | Llama 2 70B |
| --- | --- | --- | --- |
| Wisp with random pairs | 51.3 s | 87.3 s | 434 s |
| Wisp with nearest neighbors | 84.0 s | 139 s | 573 s |
| Wisp+ | 144 s | 258 s | 1476 s |

Table 9: More targeted pair selection improves performance at increased pruning cost. Results are averaged over three trials.

Nearest neighbor pairing improves Wisp at 2:4 and 65% sparsity while remaining comparable at 50%, showing that emphasizing differences between similar inputs strengthens the layerwise statistic in more constrained settings. However, this incurs a 30% to 65% increase in pruning time; we therefore do not use nearest neighbor pairing in our primary experiments. Wisp+ generally improves further through neuron-specific, output-aware pair selection. Overall, these results support the difference-informed framework: the progression from global difference preservation to increasingly targeted preservation of input separation improves performance, with a corresponding tradeoff in computational cost.

## A.4 Centering interpretation of random pairing

The random-pair statistics used by Wisp and Whisper admit an equivalent centered interpretation at the second-moment level. Let

$$
\bar { \mathbf { x } } = \frac { 1 } { s } \mathbf { X } \mathbf { 1 }
$$

denote the mean calibration input and define the centered calibration matrix

$$
\mathbf { X } _ { c } = \mathbf { X } - \bar { \mathbf { x } } \mathbf { 1 } ^ { T }
$$

Recall that $\Delta \mathbf { X } = \mathbf { X } - \mathbf { X } _ { \pi } ,$ , where π is a uniformly sampled random permutation of the calibration inputs. Taking the expectation over π gives

$$
\begin{aligned} { \mathbb { E } _ { \pi } \left[ \Delta \mathbf { X } \Delta \mathbf { X } ^ { T } \right] } & { { } = \mathbb { E } _ { \pi } \left[ ( \mathbf { X } - \mathbf { X } _ { \pi } ) ( \mathbf { X } - \mathbf { X } _ { \pi } ) ^ { T } \right] } \\ { } & { { } = \mathbf { X } \mathbf { X } ^ { T } + \mathbb { E } _ { \pi } \left[ \mathbf { X } _ { \pi } \mathbf { X } _ { \pi } ^ { T } \right] - \mathbb { E } _ { \pi } \left[ \mathbf { X } \mathbf { X } _ { \pi } ^ { T } \right] - \mathbb { E } _ { \pi } \left[ \mathbf { X } _ { \pi } \mathbf { X } ^ { T } \right] } \\ \end{aligned}
$$

Permuting the columns does not change their second moment, so

$$
\mathbf { X } _ { \pi } \mathbf { X } _ { \pi } ^ { T } = \mathbf { X } \mathbf { X } ^ { T }
$$

Moreover, each permuted column is uniformly distributed over the columns of X, and therefore

$$
\mathbb { E } _ { \pi } \left[ \mathbf { X } \mathbf { X } _ { \pi } ^ { T } \right] = \mathbb { E } _ { \pi } \left[ \mathbf { X } _ { \pi } \mathbf { X } ^ { T } \right] = s \bar { \mathbf { x } } \bar { \mathbf { x } } ^ { T }
$$

It follows that

$$
\mathbb { E } _ { \pi } \left[ \Delta \mathbf { X } \Delta \mathbf { X } ^ { T } \right] = 2 \left( \mathbf { X } \mathbf { X } ^ { T } - s \bar { \mathbf { x } } \bar { \mathbf { x } } ^ { T } \right) { } = 2 \mathbf { X } _ { c } \mathbf { X } _ { c } ^ { T }
$$

Thus, the random-pair difference Hessian is a stochastic estimator of twice the centered secondmoment matrix.

For Wisp, taking the diagonal gives

$$
\mathbb { E } _ { \pi } \left[ \| \Delta \mathbf { X } _ { j } \| _ { 2 } ^ { 2 } \right] = 2 \| \mathbf { X } _ { c , j } \| _ { 2 } ^ { 2 }
$$

The corresponding expected diagonal pruning cost is therefore

$$
2 \mathbf { W } _ { i j } ^ { 2 } \| \mathbf { X } _ { c , j } \| _ { 2 } ^ { 2 }
$$

Ranking weights by the square root of this cost yields

$$
\sqrt { 2 } | \mathbf { W } _ { i j } | \| \mathbf { X } _ { c , j } \| _ { 2 }
$$

which has the same ordering as the deterministic centered saliency

$$
\mathbf { S } _ { i j } ^ { \mathsf { C e n t e r e d \: W i s p } } = | \mathbf { W } _ { i j } | \| \mathbf { X } _ { c , j } \| _ { 2 }
$$

The common factor $\sqrt { 2 }$ does not affect pruning decisions.

The same equivalence holds for Whisper. Let

$$
\mathbf { H } _ { c } = \mathbf { X } _ { c } \mathbf { X } _ { c } ^ { T } , \qquad \mu _ { c } = \frac { \operatorname { t r } ( \mathbf { H } _ { c } ) } { m }
$$

Since the expected random-pair Hessian is $2 \mathbf { H } _ { c } ,$ its trace scale is also multiplied by two. Consequently, the factor cancels under the normalization used by Whisper:

$$
\frac { \mu } { 2 \mu _ { c } } \left( 2 \mathbf { H } _ { c } \right) = \frac { \mu } { \mu _ { c } } \mathbf { H } _ { c }
$$

The deterministic centered form of the regularized Hessian is therefore

$$
\widetilde { \mathbf { H } } _ { c } = \gamma \mathbf { H } + ( 1 - \gamma ) \frac { \mu } { \mu _ { c } } \mathbf { H } _ { c }
$$

which has the same normalized geometry as the expected random-pair construction.

Hence, random pairing and direct centering represent the same global second-moment statistic up to a constant factor: random pairing estimates it stochastically, whereas centering computes it deterministically. This identity also holds when the statistics are constructed separately within each calibration sequence and subsequently aggregated.

To assess whether the two formulations also match in practice, we compare their pruning performance across Llama 2 scales and sparsity settings.

<table><tr><td></td><td colspan="3">Llama 2 7B</td><td colspan="3">Llama 2 13B</td><td colspan="3">Llama 2 70B</td></tr><tr><td>Method</td><td>2:4</td><td>50%</td><td>65%</td><td>2:4</td><td>50%</td><td>65%</td><td>2:4</td><td>50%</td><td>65%</td></tr><tr><td>Wisp</td><td>9.52</td><td>6.25</td><td>14.61</td><td>7.36</td><td>5.42</td><td>9.59</td><td>4.86</td><td>3.89</td><td>5.60</td></tr><tr><td>Centered Wisp</td><td>9.53</td><td>6.25</td><td>14.56</td><td>7.36</td><td>5.42</td><td>9.58</td><td>4.86</td><td>3.89</td><td>5.60</td></tr><tr><td>Whisper</td><td>7.56</td><td>6.04</td><td>9.46</td><td>6.29</td><td>5.28</td><td>7.54</td><td>4.51</td><td>3.77</td><td>4.83</td></tr><tr><td>Centered Whisper</td><td>7.56</td><td>6.04</td><td>9.45</td><td>6.28</td><td>5.28</td><td>7.51</td><td>4.50</td><td>3.77</td><td>4.82</td></tr></table>

Table 10: Centered implementations closely match the random-pair formulations of Wisp and Whisper across Llama 2 scales and sparsities. Results are averaged over three trials.

The centered variants closely match the random-pair formulations because they deterministically compute the same second-moment geometry, up to a common factor that does not affect pruning. We retain pairwise output-difference preservation as the conceptual framework because explicit pairs naturally support both Wisp+’s neuron-specific selection and similarity-focused constructions such as the nearest neighbor pairing ablation in Table 8. Accordingly, the primary experiments use the random-pair formulation, while the centered variants provide deterministic implementations of the global Wisp and Whisper statistics. We provide both implementations in the code.

## A.5 Regularizing $\mathbf { H } _ { \Delta }$ with $\gamma$

In practice, using only $\mathbf { H } _ { \Delta }$ may be ill-conditioned and may overemphasize preserving differences at the expense of preserving absolute outputs. We therefore combine the difference Hessian with the standard activation Hessian:

$$
\widetilde { \mathbf { H } } = \gamma \mathbf { H } + ( 1 - \gamma ) \frac { \mu } { \mu _ { \Delta } } \mathbf { H } _ { \Delta }
$$

where $\begin{array} { r } { \mu = \frac { \mathrm { t r } ( \mathbf { H } ) } { m } } \end{array}$ and $\begin{array} { r } { \mu _ { \Delta } = \frac { \mathrm { t r } ( \mathbf { H } _ { \Delta } ) } { m } } \end{array}$ . This corresponds to the regularized objective

$$
\gamma \| \mathbf { E } \mathbf { X } \| _ { F } ^ { 2 } + ( 1 - \gamma ) \frac { \mu } { \mu _ { \Delta } } \| \mathbf { E } \Delta \mathbf { X } \| _ { F } ^ { 2 }
$$

which preserves pairwise separations while retaining a small amount of the standard reconstruction objective. We conduct experiments for the choice of $\Gamma \gamma$ below, both on the level of an individual layer and end to end. Note that $\gamma = 1$ is equivalent to using the baseline SparseGPT algorithm.

First, we evaluate the reconstruction error for both regular outputs WX and the outputs of pairwise differences of inputs W∆X for different values of γ in Whisper at 2:4 sparsity. We find that using smaller $\gamma$ minimizes the mean square error (MSE) of reconstructing W∆X with the sparse weights $\widehat { \mathbf { W } }$ , with $\gamma = 1$ having the highest MSE (Figure 4a). However, this comes at the cost of worse reconstruction of WX itself, with decreasing MSE for WX as $\gamma$ increases (Figure 4b).

When we compute the mean of the outputs for each neuron $i ,$ mean $\mathbf { w } _ { i } \mathbf { X } _ { i }$ , and compare them to the mean of the outputs under sparsity, mean $\widehat { \mathbf { w } } _ { i } \mathbf { X } _ { i }$ , we observe that lower γ causes a greater shift in the means in favor of preserving the differences (Figure 4c).

Overall, this suggests that, while using a smaller $\gamma$ will better preserve outputs of pairwise input differences, $\textbf { a } \gamma$ that is too small sacrifices reconstruction of the regular outputs and systematically misaligns the neuronwise means, ultimately causing worse end to end recovery. We thus choose $\gamma = 0 . 0 1$ for all experiments in the main paper, which has a balance of low MSE for the outputs of pairwise differences of inputs, low MSE for the outputs of regular inputs, and high alignment between neuronwise dense output means and neuronwise pruned output means.

![](images/page_18_chart_9.jpg)

![](images/page_18_chart_10.jpg)

![](images/page_18_chart_11.jpg)

Figure 4: Effect of $\gamma$ for an individual layer. Reconstruction error for the outputs of the pairwise input differences (a). Reconstruction error for the regular outputs (b). Coefficient of determination of the neuronwise sparse output means compared to the neuronwise dense output means (c). The $\gamma$ used for all experiments in the main paper, 0.01, is marked, as well as the effective $\gamma$ for SparseGPT of 1. Analysis performed in the second gate projection of Llama 3.1 8B. The layer is pruned to 2:4 sparsity.

![](images/page_19_chart_0.jpg)

Figure 5: Effect of $\gamma$ for different transformer components. Perplexity when sparsifying only the MLP gate projection in every transformer block (a), only the MLP up projection in every transformer block (b), both the MLP gate and up projections in every transformer block (c), only the MLP down projection in every transformer block (d), and attention projections in every transformer block (e). (a-e) Analysis performed in Llama 2 7B. Perplexity for end to end sparsification of Llama 2 7B, Llama 2 13B, and Llama 3.1 8B with different $\gamma$ in Whisper (f). The γ used for all experiments in the main paper, 0.01, is marked, as well as the effective $\gamma$ for SparseGPT of 1. Layers and models pruned to 2:4 sparsity.

We also measure end to end perplexity when sparsifying individual components in each transformer block, with different γ values. We do so in Llama 2 7B at 2:4 sparsity.

For the MLP gate and up projections, both separately and jointly, we observe a decrease in perplexity compared to $\gamma = 1$ (SparseGPT) as γ decreases. This improvement in performance occurs up to a point, after which perplexity once again rises (Figure 5a-c). This likely corresponds to the point in which the reconstruction of W∆X comes at too high of a cost to the reconstruction of WX itself, as observed in Figure 4.

However, for the MLP down and attention projections, we observe that the overall perplexity for any $\gamma < 1 . 0$ is worse than $\gamma = 1$ , which aligns with the observation that Wasserstein neurons themselves are concentrated in the up and gate projections [Sawmya et al., 2025, Kong et al., 2026].

We then measure perplexity for different models when sparsifying them end to end to 2:4 sparsity for different γ with Whisper. We find that decreasing γ improves performance, with perplexity decreasing consistently, up to a point. For γ below ≈ 0.001, we see perplexity increase and performance degrade. We thus use $\gamma = 0 . 0 1$ for all Whisper experiments in the main paper. Optimizing γ per model or per layer remains interesting future work.

## A.6 Mapping difficulty definition

Mapping difficulty is a metric proposed by prior work [Sawmya et al., 2025] to measure the ability of a neuron to differentiate similar inputs. We use it only to select for Wasserstein neurons for ablation analyses and as a validation that Wisp+ preserves this ability, but do not use it directly to design our pruning algorithms. We provide the formulation below:

Consider a linear layer $\mathbf { W } \; \in \; \mathbb { R } ^ { n \times m }$ with n output neurons and m input channels. Let $\mathbf { X } =$ $[ \mathbf { x } _ { 1 } , \ldots , \mathbf { x } _ { s } ] \in \mathbb { R } ^ { m \times \widetilde { s } }$ denote the calibration inputs to the layer, where each column $\mathbf { x } _ { \ell } \in \mathbb { R } ^ { m }$ is one input vector.

Let π be a random permutation of $\{ 1 , \ldots , s \}$ and let $\mathbf { X } _ { \pi } = [ \mathbf { x } _ { \pi ( 1 ) } , \ldots , \mathbf { x } _ { \pi ( s ) } ]$ be the corresponding column-permuted calibration matrix. We define $\Delta \mathbf { X } = \mathbf { \widehat { X } } - \mathbf { \widehat { X } } _ { \pi } ,$ so that the ℓ-th column is the sampled pairwise difference $\Delta \mathbf { X } _ { : , \ell } = \mathbf { x } _ { \ell } - \mathbf { x } _ { \pi ( \ell ) }$ . For neuron i, the output difference induced by this pair is $\Delta y _ { i , \ell } = \mathbf { w } _ { i } \Delta \mathbf { X } _ { : , \ell } .$

Compute the $\ell _ { 2 }$ norm for each of the ℓ pairwise difference of input vectors, $\| \Delta \mathbf { X } _ { : , \ell } \| _ { 2 }$ . This is normalized by the maximum $N _ { x } = \operatorname* { m a x } _ { \ell \in \{ 1 , \ldots , s \} } \| \Delta \mathbf { X } _ { : , \ell } \| _ { 2 }$ to bound the norms between 0 and 1.

For each neuron $i ,$ compute the $\ell _ { 1 }$ norm for each pairwise difference in output scalars, $| \Delta y _ { i , \ell } | =$ $\left| \mathbf { w } _ { i } \Delta \mathbf { X } _ { : , \ell } \right|$ . This is normalized by the median $\hat { N _ { y , i } } = \operatorname* { m e d i a n } _ { \ell \in \{ 1 , \ldots , s \} } | \Delta y _ { i , \ell } |$ to account for differences in scales between neurons scales between neurons.

The mapping difficulty of each neuron is then defined as the average of the per-pair ratio of the normalized output differences to the normalized input differences:

$$
\mathbf { M D } _ { i } = \operatorname * { m e a n } _ { \ell \in \{ 1 , . . . , s \} } ( \frac { | \Delta y _ { i , \ell } | } { N _ { y , i } } ) / ( \frac { \| \Delta \mathbf { X } _ { : , \ell } \| _ { 2 } } { N _ { x } } )
$$

This measures the degree of separation in output space that a neuron must provide for incoming inputs.

## A.7 From Wisp to Wisp+

For Wisp+, to better understand how the choice of K, the number of pairs each neuron is specialized on, impacts performance, we sweep K and measure end to end perplexity in Llama 2 7B at 2:4 sparsity. For $K = s ,$ with s being the total number of samples of pairwise differences, this essentially reduces to Wisp, with $\ell _ { 1 }$ instead of $\ell _ { 2 }$ norm. As the fraction of s that K comprises decreases, we observe a consistent decrease in perplexity, suggesting that increasing specialization yields increasing performance (Figure 6a). We use $K = 0 . 0 0 5 s$ in all experiments for Wisp+ in the main body.

We also investigate how changing the number of neurons that are specialized within Wisp+ impacts performance. We again measure end to end perplexity in Llama 2 7B at 2:4 sparsity, using $K =$ 0.005s. For each gate and up projection, we sweep the proportion of neurons that we apply the Wisp+ saliency to, and apply Wisp to the remainder. For a fraction of 1.0, this is equivalent to Wisp+, and for a fraction of 0.0, this is equivalent to Wisp.

To choose the neurons that we apply Wisp+ to within each layer, we order them by their mapping difficulty. For all specialization fractions, we specialize the neurons with the highest mapping difficulty first to understand whether specialization most helps neurons that significantly separate similar inputs, or whether it helps in general. We follow the formulation of mapping difficulty established by Sawmya et al. [2025], which we describe in Section A.6. We use this metric purely to understand the behavior of this algorithm under this ablation, and the metric does not factor into the pruning algorithms presented in the main body.

We observe that specializing neurons with higher mapping difficulty yields the largest marginal gains. Perplexity drops most steeply when moving from no specialization to specializing the neurons with the highest mapping difficulties. However, the improvement is not confined exclusively to this top subset. Perplexity continues to decrease as a larger fraction of neurons is specialized, suggesting that input differentiation is a broader property shared by many neurons in the gate and up projections, rather than a capability localized only to the Wasserstein neurons. At the same time, the curve flattens once most neurons have been specialized: the final gains from including the neurons with the lowest mapping difficulties, especially the bottom 20%, are small. Thus, specialization is generally beneficial, but exhibits diminishing returns in the regime of least input separation. For consistency, we specialize all neurons in Wisp+ in the main experiments.

![](images/page_21_chart_5.jpg)

![](images/page_21_chart_6.jpg)

Figure 6: Effect of specialization degree on Wisp+ performance. Decreasing the proportion of all pairs that are specialized upon increases performance (a). Increasing the proportion of neurons that are specialized increases performance (b). Analysis performed in Llama 2 7B at 2:4 sparsity.

## A.8 Runtime

We report wall-clock pruning time for an entire model on an NVIDIA H100 GPU. The proposed methods do not introduce hidden computational blowups.

| Model | Wanda | Wisp | Wisp+ | SparseGPT | Whisper |
| --- | --- | --- | --- | --- | --- |
| Llama 2 7B | 48.7 s | 51.3 s | 144 s | 348 s | 374 s |
| Llama 2 13B | 83.3 s | 87.3 s | 258 s | 615 s | 670 s |
| Llama 2 70B | 420 s | 434 s | 1476 s | 3279 s | 3520 s |

Table 11: Wall-clock time of each pruning method in seconds. Results collected over three trials.

Wisp has essentially the same runtime as Wanda, indicating that the layerwise difference statistic improves it while staying in the same practical cost regime. Wisp+ is slower than Wisp because it selects neuron-specific pairs that are highly differentiated, but it remains substantially faster than SparseGPT. This makes Wisp+ an intermediate point on the accuracy-cost frontier: it is more accurate than Wanda-style pruning while remaining cheaper than second-order reconstruction. Finally, Whisper has nearly the same runtime as SparseGPT. Since Whisper uses the same mask selection and weight update procedure as SparseGPT, this small overhead is from constructing $\mathbf { H } _ { \Delta }$ . The accuracy gains therefore come from changing the reconstruction geometry, not from a more expensive solver.

## A.9 Composability with RIA and ALPS

To assess our difference-informed criteria in terms of their composability with and applicability to more recent pruning methods, we augment RIA [Zhang et al., 2024a] and ALPS [Meng et al., 2024] to form RIA-Wisp, RIA-Wisp+, and ALPS-Whisper.

RIA is a stronger first-order baseline than Wanda that uses the following saliency

$$
\mathbf { S } _ { i j } ^ { \operatorname { R I A } } = ( \frac { | \mathbf { W } _ { i j } | } { \| \mathbf { W } _ { : j } \| _ { 1 } } + \frac { | \mathbf { W } _ { i j } | } { \| \mathbf { W } _ { i : } \| _ { 1 } } ) \cdot ( \| \mathbf { X } _ { j } \| _ { 2 } ) ^ { a }
$$

which normalizes weight importance across both rows and columns and scales activations. We augment RIA with the Wisp and Wisp+ activation saliencies to yield RIA-Wisp, with criterion:

$$
( \frac { | \mathbf { W } _ { i j } | } { \| \mathbf { W } _ { : j } \| _ { 1 } } + \frac { | \mathbf { W } _ { i j } | } { \| \mathbf { W } _ { i : } \| _ { 1 } } ) \cdot ( \| \Delta \mathbf { X } _ { j } \| _ { 2 } ) ^ { a }
$$

as well as RIA-Wisp+, with criterion:

$$
( \frac { | \mathbf { W } _ { i j } | } { \| \mathbf { W } _ { : j } \| _ { 1 } } + \frac { | \mathbf { W } _ { i j } | } { \| \mathbf { W } _ { i : } \| _ { 1 } } ) \cdot ( \frac { 1 } { | \mathcal { P } _ { i } | } \sum _ { \ell \in \mathcal { P } _ { i } } | \Delta \mathbf { X } _ { j , \ell } | ) ^ { a }
$$

with $a = 0 . 5$ for all three techniques, following the original RIA implementation. Like Wisp and Wisp+, these saliencies are applied only to the up and gate projections, leaving the original RIA saliency for the down and attention projections.

ALPS is a stronger reconstruction-based method than SparseGPT. For dense weights W and sparse weights $\widehat { \mathbf { W } }$ , it directly optimizes the ridge-regularized layerwise reconstruction objective

$$
\min_{\widehat{\mathbf{W}}} \frac{1}{2} \| (\mathbf{W} - \widehat{\mathbf{W}})\mathbf{X} \|_F^2 + \frac{\lambda_2}{2} \| \mathbf{W} - \widehat{\mathbf{W}} \|_F^2 \qquad  s.t.  \quad \| \widehat{\mathbf{W}} \|_0 \leq k
$$

The corresponding curvature matrix is

$$
\mathbf { H } _ { \mathrm { A L P S } } = \mathbf { X } \mathbf { X } ^ { T } + \lambda _ { 2 } \mathbf { I }
$$

ALPS first uses the alternating direction method of multipliers (ADMM) to jointly search for the sparse support and update the surviving weights, alternating between a reconstruction update and projection onto the target sparsity pattern. Once the support stabilizes, it fixes the mask and uses preconditioned conjugate gradient (PCG) to further optimize the surviving weights.

To form ALPS-Whisper, we retain this complete optimization procedure and all original ALPS hyperparameters, but replace the standard activation curvature in the MLP gate and up projections with our regularized difference-informed curvature, using the same $\gamma = 0 . 0 1$ as Whisper

$$
\widetilde { \mathbf { H } } = \gamma \mathbf { H } + ( 1 - \gamma ) \frac { \mu } { \mu _ { \Delta } } \mathbf { H } _ { \Delta } , \qquad \mathbf { H } = \mathbf { X } \mathbf { X } ^ { T } , \qquad \mathbf { H } _ { \Delta } = \Delta \mathbf { X } \Delta \mathbf { X } ^ { T }
$$

Accordingly, ALPS-Whisper uses

$$
\mathbf { H } _ { \mathrm { A L P S - W h i s p e r } } = \widetilde { \mathbf { H } } + \lambda _ { 2 } \mathbf { I }
$$

throughout both the ADMM and PCG stages, while retaining the standard ALPS curvature for all other projections. Thus, ALPS improves the optimization of the sparse reconstruction problem, whereas Whisper changes its geometry from primarily preserving absolute layer outputs to primarily preserving their differences.

We observe that the difference-informed variants consistently improve their corresponding RIA and ALPS formulations with little additional cost, demonstrating composability with both stronger first-order saliency methods and stronger second-order reconstruction optimizers. Full results are reported in Section A.11.6.

## A.10 Pseudocode for Wisp, Wisp+, Whisper

Consider a linear layer with weight matrix $\mathbf { W } \in \mathbb { R } ^ { n \times m }$ , where n is the number of output neurons and m is the number of input channels. Let $\mathbf { X } = [ \mathbf { x } _ { 1 } , \ldots , \mathbf { x } _ { s } ] \in \mathbb { R } ^ { m \times s }$ denote the calibration inputs to the layer, where s is the number of calibration samples and each column $\mathbf { x } _ { \ell } \in \mathbb { R } ^ { m }$ is one input vector. Note that for Wisp and Wisp+, we follow the precedent established by Wanda and prune each neuron to the same sparsity level, as we do for Wanda itself [Sun et al., 2024].

All three routines are applied only to the MLP up and gate projections. For attention projections and MLP down projections, we retain the corresponding standard baseline method: Wanda for first-order update-free pruning and SparseGPT for second-order pruning with weight updates.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Wisp: Layerwise Difference-Informed Saliency
Require:
Inputs: Calibration activations $\begin{array} { r } { \mathbf { X } = [ \mathbf { x } _ { 1 } , \ldots , \mathbf { x } _ { s } ] \in \mathbb { R } ^ { m \times s } } \end{array}$
Weights: Layer weights $\mathbf { W } \in \mathbb { R } ^ { n \times m ^ { ' } }$
Ensure: Saliency matrix $\mathbf { S } ^ { \mathrm { W i s p } } \in \mathbb { R } ^ { n \times m }$
1: Sample a random permutation π of $\{ 1 , \ldots , s \}$
2: Construct $\mathbf { X } _ { \pi } = [ \tilde { \mathbf { x } } _ { \pi ( 1 ) } , \ldots , \mathbf { x } _ { \pi ( s ) } ]$
3: Compute sampled pairwise differences $\Delta \mathbf { X } \leftarrow \mathbf { X } - \mathbf { X } _ { \pi }$
4: for $j = 1 , \ldots , m$ do
5: Compute channel difference statistic $d _ { j } \gets \| \Delta \mathbf { X } _ { j , : } \| _ { 2 }$
6: end for
7: for $i = 1 , \ldots , n$ do
8: for $j = 1 , \ldots , m$ do
9: $\mathbf { \widetilde { S } } _ { i j } ^ { \mathrm { W i s p } } \leftarrow | \mathbf { \widetilde { W } } _ { i j } | \cdot d _ { j }$
10: end for
11: end for
12: return SWisp
</div>

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Wisp+: Neuronwise Difference-Informed Saliency
Require:
Inputs: Calibration activations $\begin{array} { r } { \mathbf { X } = [ \mathbf { x } _ { 1 } , \ldots , \mathbf { x } _ { s } ] \in \mathbb { R } ^ { m \times s } } \end{array}$
Weights: Layer weights $\mathbf { W } \in \mathbb { R } ^ { n \times m ^ { ^ { \mathrm { c } } } }$
Hyperparameters: Number of selected pairs K, by default $K = 0 . 0 0 5 s$
Ensure: Saliency matrix $\mathbf { S } ^ { \mathrm { W i s p + } } \in \mathbb { R } ^ { n \times m }$
1: Sample a random permutation π of $\{ 1 , \ldots , s \}$
2: Construct $\mathbf { X } _ { \pi } = [ \tilde { \mathbf { x } } _ { \pi ( 1 ) } , \ldots , \mathbf { x } _ { \pi ( s ) } ]$
3: Compute sampled pairwise differences $\Delta \mathbf { X } \leftarrow \mathbf { X } - \mathbf { X } _ { \pi }$
4: for $\bar { \ell } = 1 , \ldots , s$ do
Compute input-pair distance $d _ { \ell } \gets \| \Delta \mathbf { X } _ { : , \ell } \| _ { 2 }$
6: end for
7: for $i = 1 , \ldots , n$ do
8: for $\ell = 1 , \ldots , s$ do
9: Compute output separation $\Delta y _ { i , \ell } \gets \mathbf { w } _ { i } \Delta \mathbf { X } _ { : , \ell }$
10: Compute normalized separation $r _ { i , \ell } \leftarrow \frac { | \Delta \widehat { y _ { i , \ell } } | } { d _ { \ell } }$ , ignore sample if $d _ { \ell } = 0$
11: end for
12: Select neuron-specific pairs
$\mathcal { P } _ { i } \leftarrow \operatorname { T o p K } _ { \ell \in \{ 1 , \ldots , s \} } r _ { i , \ell }$
13: for $j = 1 , \ldots , m$ do
14: Compute selected channel statistic
$a _ { i j } \leftarrow \frac { 1 } { | \mathcal { P } _ { i } | } \sum _ { \ell \in \mathcal { P } _ { i } } | \Delta \mathbf { X } _ { j , \ell } |$
15: $\mathbf { S } _ { i j } ^ { \mathrm { W i s p + } } \leftarrow | \mathbf { W } _ { i j } | \cdot a _ { i j }$
16: end for
17: end for
18: return $\mathbf { \hat { S } } ^ { \mathrm { W i s p + } }$
</div>

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 3 Whisper: Difference-Informed Hessian Reconstruction
Require:
Inputs: Calibration activations $\mathbf { X } = [ \mathbf { x } _ { 1 } , \ldots , \mathbf { x } _ { s } ] \in \mathbb { R } ^ { m \times s }$
Weights: Layer weights $\mathbf { W } \in \mathbb { R } ^ { n }$ ×m
Hyperparameters: Target sparsity $\rho ,$ regularization factor $\gamma$ (by default $\gamma = 0 . 0 1 )$ , damping λ
Ensure: Pruned and reconstructed weights $\mathbf { W } ^ { \prime }$
1: Sample a random permutation π of $[ \{ 1 , \ldots , s \}$
2: Construct $\mathbf { X } _ { \pi } = [ \tilde { \mathbf { x } } _ { \pi ( 1 ) } , \ldots , \mathbf { x } _ { \pi ( s ) } ]$
3: Compute sampled pairwise differences $\Delta \mathbf { X } \leftarrow \mathbf { X } - \mathbf { X } _ { \pi }$
4: Compute standard activation Hessian H $\leftarrow \mathbf { X } \mathbf { X } ^ { T }$
5: Compute difference Hessian $\mathbf { H } _ { \Delta } \leftarrow \Delta \mathbf { X } \Delta \mathbf { X } ^ { T }$
6: Compute average diagonal scales
$\mu \leftarrow \frac { \mathrm { t r } ( \mathbf { H } ) } { m } , \qquad \mu _ { \Delta } \leftarrow \frac { \mathrm { t r } ( \mathbf { H } _ { \Delta } ) } { m }$
7: Form regularized difference-informed Hessian
$\widetilde { \mathbf { H } } \gets \gamma \mathbf { H } + ( 1 - \gamma ) \frac { \mu } { \mu _ { \Delta } } \mathbf { H } _ { \Delta }$
8: Compute damped inverse Hessian
$\mathbf { G } \leftarrow \left( \widetilde { \mathbf { H } } + \lambda \mathbf { I } \right) ^ { - 1 }$
9: for $i = 1 , \ldots , n$ do
10: for $j = 1 , \ldots , m$ do
11: Compute pruning score
$\mathbf { S } _ { i j } ^ { \mathrm { W h i s p e r } } \leftarrow \frac { | \mathbf { W } _ { i j } | ^ { 2 } } { \mathbf { G } _ { j j } }$
12: end for
13: end for
14: Select weights to prune according to $\mathbf { S } ^ { \mathrm { W h i s p e r } }$ and target sparsity $\rho$
15: Reconstruct remaining weights using the SparseGPT iterative mask and weight update rule with
Hessian He
16: Let $\mathbf { W } ^ { \prime }$ denote the resulting sparse reconstructed weights
17: return $\mathbf { W } ^ { \prime }$
</div>

## A.11 Raw perplexity and benchmark evaluation values

## A.11.1 Sparsity sweep for Llama 2

<table><tr><td>Method</td><td>50%</td><td>55%</td><td>60%</td><td>65%</td><td>70%</td><td>75%</td></tr><tr><td colspan="7">Llama 2 7B</td></tr><tr><td>Magnitude Wanda Wisp Wisp+ SparseGPT Whisper</td><td>14.90 6.31 6.25 6.26 6.09</td><td>59.26 7.12 6.93 6.89 6.67</td><td>3.7e3 9.21 8.44 8.27 7.86</td><td>3.7e4 18.69 14.55 13.19 10.60</td><td>5.2e4 60.12 43.56 36.00 15.89</td><td>4.8e4 287.6 228.05 169.09 26.70</td></tr><tr><td colspan="7">6.50 7.35 9.39 6.05 Llama 2 13B 26.25</td></tr><tr><td colspan="7">6.37 7.83 Magnitude 11.22</td></tr><tr><td>Wanda Wisp</td><td>5.47 5.42</td><td>6.02 5.88</td><td>7.27 6.86</td><td>11.40 9.58</td><td>275.2 33.48 21.94</td><td>7.8e3 82.05 72.72</td></tr><tr><td>Wisp+ SparseGPT</td><td>5.42</td><td>5.86</td><td>6.76</td><td>9.06</td><td>18.93</td><td>56.28</td></tr><tr><td>Whisper</td><td>5.33 5.29</td><td>5.76 5.62</td><td>6.59 6.24</td><td>8.43 7.49</td><td>11.96 10.44</td><td>20.36 17.17</td></tr><tr><td colspan="7"></td></tr><tr><td></td><td>4.99</td><td>6.14</td><td>Llama 2 70B 8.20</td><td></td><td></td><td></td></tr><tr><td colspan="7">Magnitude</td></tr><tr><td>Wanda</td><td>3.91</td><td>4.27</td><td>4.80</td><td>13.73 5.88</td><td>1.5e3 8.75</td><td>2.5e4 17.95</td></tr><tr><td>Wisp</td><td>3.89</td><td>4.22</td><td>4.70</td><td>5.60</td><td>7.91</td><td></td></tr><tr><td></td><td>3.89</td><td>4.20</td><td>4.66</td><td></td><td></td><td>14.84</td></tr><tr><td>Wisp+</td><td></td><td></td><td></td><td>5.44</td><td>7.39</td><td>13.04</td></tr><tr><td>SparseGPT</td><td>3.81</td><td>4.10</td><td>4.52</td><td>5.22</td><td>6.72</td><td>9.48</td></tr><tr><td>Whisper</td><td>3.77</td><td>4.01</td><td>4.35</td><td>4.81</td><td>5.74</td><td>8.10</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

Table 12: Language modeling performance on Llama 2 family for different unstructured sparsities. Bold indicates best performance and underline indicates best performance without weight updates. Raw values for Figure 1.

A.11.2 Perplexity and evaluations for Llama 2

$$
5 4 . 3 9
$$

$$
1 0 . 5 3 \pm 0 . 0 2
$$

$$
3 8 . 1 6
$$

$$
3 9 . 3 9 \pm 0 . 0 2
$$

$$
3 0 . 2 9
$$

$$
3 4 . 1 9 \pm 0 . 2 7
$$

$$
2 3 . 0 \bar { 8 }
$$

$$
9 . 5 2 \pm 0 . 0 1
$$

$$
4 0 . 4 1 \pm 0 . 0 5
$$

$$
2 3 . 3 1 \pm 0 . 0 3
$$

$$
4 7 . 2 4
$$

$$
2 7 . 0 5
$$

$$
5 3 . 2 7 \pm 0 . 1 1
$$

$$
3 5 . 7 8 \pm 0 . 0 8
$$

$$
\underline { { \underline { { \mathbf { 4 2 . 2 3 } } } } }
$$

$$
2 7 . 9 1 \pm 0 . 2 3
$$

$$
\dot { \mathrm { W i s p } + }
$$

$$
2 3 . 8 1 \pm 0 . 1 7
$$

$$
\underline { { 9 . 2 0 \pm 0 . 0 0 } }
$$

$$
3 9 . \overline { { 8 9 \pm 0 } } . 1 2
$$

$$
\underline { { 4 0 . 7 9 \pm 0 . 0 7 } }
$$

$$
5 7 . 8 0 \pm 0 . 4 2
$$

$$
5 6 . 5 8 \pm 0 . 1 4
$$

$$
\underline { { 3 6 . 7 2 \pm 0 . 2 0 } }
$$

$$
\underline { { 2 8 . 8 8 \pm 0 . 0 7 } }
$$

$$
\underline { { 2 3 . 9 3 \pm 0 . 1 4 } }
$$

$$
\underline { { 5 7 . 8 1 \pm 0 . 0 8 } }
$$

$$
\overline { { 8 . 1 8 \pm 0 . 0 1 } }
$$

$$
3 8 . 6 3 \pm 0 . 2 0
$$

$$
\overline { { 4 1 . 1 9 \pm 0 . 0 5 } }
$$

$$
5 8 . 7 7 \pm 0 . 3 9
$$

$$
\overline { { 2 7 . 8 0 \pm 0 . 3 8 } }
$$

$$
\overline { { 3 7 . 7 1 \pm 0 . 5 5 } }
$$

$$
\mathbf { \overline { { 2 4 . 7 7 \pm 0 . 2 3 } } }
$$

$$
3 8 . 5 8 \pm 0 . 2 3
$$

$$
\overline { { 5 5 . 2 6 \pm 0 . 1 0 } }
$$

$$
\underline { { 5 9 . 8 8 \pm 0 . 2 1 } }
$$

$$
2 8 . 7 4 \pm 0 . 4 1
$$

$$
\mathbf { W h i s p e r }
$$

$$
\mathbf { 4 1 . 9 8 \pm 0 . 1 0 }
$$

$$
\mathbf { 7 . 5 6 \pm 0 . 0 1 }
$$

$$
\mathbf { 3 8 . 5 9 \pm 0 . 5 4 }
$$

$$
3 7 . 4 5 \pm 0 . 1 2
$$

$$
2 4 . 1 3 \pm 0 . 2 5
$$

$$
\overline { { 6 3 . 2 2 \pm 0 . 7 2 } }
$$

$$
\mathbf { 5 8 . 1 8 \pm 0 . 0 3 }
$$

$$
\mathbf { 2 9 . 4 4 \pm 0 . 3 5 }
$$

$$
3 7 . 0 6 \pm 0 . 1 8
$$

$$
\mathbf { 6 4 . 4 6 \pm 0 . 5 2 }
$$

$$
1 4 . 8 9
$$

$$
6 . 3 1 \pm 0 . 0 0
$$

$$
4 7 . 4 1 \pm 0 . 0 8
$$

$$
4 2 . 8 3
$$

$$
2 4 . 0 \overline { { 5 \quad } }
$$

$$
4 7 . 4 7 \pm 0 . 3 0
$$

$$
\overline{ 尃 }67.01
$$

$$
\mathrm { W i s p }
$$

$$
2 9 . 3 2
$$

$$
2 6 . 0 0 \pm 0 . 0 7
$$

$$
7 2 . 0 1 \pm 0 . 0 4
$$

$$
\underline { { 3 2 . 4 0 \pm 0 . 4 4 } }
$$

$$
3 7 . 2 7 \pm 0 . 0 7
$$

$$
4 8 . 0 1 \pm 0 . 2 5
$$

$$
\underline { { 6 9 . 3 2 \pm 0 . 1 4 } }
$$

$$
\overline { { 6 . 2 5 \pm 0 . 0 0 } }
$$

$$
4 7 . 9 1 \pm 0 . 0 2
$$

$$
7 2 . 7 6 \pm 0 . 0 2
$$

$$
\overline { { 6 . 0 9 \pm 0 . 0 0 } }
$$

$$
\underline { { \mathbf { 4 8 . 4 9 \pm 0 . 1 6 } } }
$$

$$
\overline { { 4 8 . 3 5 \pm 0 . 0 8 } }
$$

$$
3 8 . 0 3 \pm 0 . 0 9
$$

$$
2 6 . 6 8 \pm 0 . 1 0
$$

$$
\boxed { 4 7 . 0 4 \pm 0 . 5 3 }
$$

$$
\mathbf { \underline { { 7 3 . 4 2 \pm 0 . 0 5 } } }
$$

$$
3 2 . 0 2 \pm 0 . 0 9
$$

$$
\mathbf { 6 . 0 4 \pm 0 . 0 0 }
$$

$$
\mathbf { \overline { { 2 6 . 7 3 \pm 0 . 2 2 } } }
$$

$$
\mathbf { 4 8 . 6 2 \pm 0 . 1 6 }
$$

$$
3 8 . 0 8 \pm 0 . 1 9
$$

$$
\boxed { 7 1 . 7 2 \pm 0 . 0 3 }
$$

$$
6 8 . 7 5 \pm 0 . 3 3
$$

$$
4 6 . 9 6 \pm 0 . 4 6
$$

$$
\mathbf { 3 6 . 3 9 \pm 0 . 2 0 }
$$

$$
2 6 . 7 1 \pm 0 . 2 3
$$

$$
7 3 . 0 6 \pm 0 . 0 8
$$

$$
3 5 . 8 9 \pm 0 . 3 5
$$

$$
3 7 . 4 7 \pm 0 . 4 9
$$

$$
\mathbf { 7 0 . 7 2 \pm 0 . 1 6 }
$$

$$
3 8 . 5 9 \pm 0 . 4 1
$$

$$
7 0 . 5 3 \pm 0 . 4 4
$$

$$
3 6 9 2 5 . 5 8
$$

$$
3 2 . 7 6
$$

$$
2 6 . 9 6
$$

$$
1 8 . 8 1 \pm 0 . 0 8
$$

$$
3 3 . 9 2 \pm 0 . 0 8
$$

$$
1 9 . 1 \overline { { 3 } }
$$

$$
2 4 . 2 6 \pm 0 . 3 7
$$

$$
\vdash _ { 2 5 . 8 3 }
$$

$$
\mathrm { W i s p }
$$

$$
2 3 . 6 3 \pm 0 . 0 9
$$

$$
1 4 . 6 1 \pm 0 . 0 4
$$

$$
2 4 . 2 0
$$

$$
\underline { { \mathbf { 5 1 . 0 9 } } }
$$

$$
3 5 . 1 9 \pm 0 . 1 4
$$

$$
3 5 . 2 8 \pm 0 . 1 1
$$

$$
2 7 . 0 2 \pm 0 . 0 3
$$

$$
2 3 . 9 0 \pm 0 . 1 8
$$

$$
\underline { { \mathbf { 2 7 . 5 1 \pm 0 . 0 4 } } }
$$

$$
4 0 . \overline { { 3 6 \pm 0 } } . 0 7
$$

$$
5 2 . 4 6 \pm 0 . 1 5
$$

$$
4 1 . 4 4 \pm 0 . 2 5
$$

$$
\underline { { 1 3 . 1 7 \pm 0 . 0 2 } }
$$

$$
\overline { { 2 7 . 0 8 \pm 0 . 1 6 } }
$$

$$
\mathrm { W i s p + }
$$

$$
\underline { { 3 6 . 0 5 \pm 0 . 0 7 } }
$$

$$
3 8 . 1 9 \pm 0 . 2 2
$$

$$
5 3 . 5 4 \pm 0 . 3 2
$$

$$
\underline { { 2 8 . 2 4 \pm 0 . 3 1 } }
$$

$$
\underline { { 2 3 . 9 1 \pm 0 . 0 8 } }
$$

$$
\underline { { 4 4 . 7 4 \pm 0 . 0 7 } }
$$

$$
2 7 . 4 8 \pm 0 . 0 8
$$

$$
\overline { { 1 0 . 6 4 \pm 0 . 0 4 } }
$$

$$
\tilde { \mathsf { S p a r s e G P T } }
$$

$$
\underline { { 5 4 . 4 6 \pm 0 . 3 2 } }
$$

$$
3 7 . 4 9 \pm 0 . 0 8
$$

$$
\overline { { 3 8 . 3 6 \pm 0 . 1 0 } }
$$

$$
\overline { { 3 1 . 8 8 \pm 0 . 1 7 } }
$$

$$
\overline { { 2 4 . 0 9 \pm 0 . 0 0 } }
$$

$$
\overline { { 4 7 . 6 4 \pm 0 . 1 1 } }
$$

$$
\mathbf { 3 4 . 7 6 \pm 0 . 3 8 }
$$

$$
2 7 . 4 8 \pm 0 . 3 0
$$

$$
\mathbf { W h i s p e r }
$$

$$
\mathbf { 3 9 . 6 7 \pm 0 . 2 1 }
$$

$$
\mathbf { 9 . 4 6 \pm 0 . 0 2 }
$$

$$
3 8 . 6 1 \pm 0 . 3 4
$$

$$
\mathbf { 2 4 . 1 0 \pm 0 . 3 4 }
$$

$$
\overline { { 6 0 . 4 6 \pm 0 . 3 6 } }
$$

$$
\mathbf { 5 2 . 1 6 \pm 0 . 1 9 }
$$

$$
2 7 . 2 1 \pm 0 . 5 0
$$

$$
3 8 . 6 5 \pm 0 . 7 5
$$

$$
\mathbf { 6 1 . 1 7 \pm 0 . 2 4 }
$$

Table 13: Language modeling and evaluation performance for Llama 2 7B. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 2.

$$
7 . 7 9 \pm 0 . 0 1
$$

$$
4 3 . 9 4 \pm 0 . 0 4
$$

$$
7 . 3 6 \pm 0 . 0 1
$$

$$
3 9 . 7 3 \pm 0 . 2 0
$$

$$
2 5 . 8 4 \pm 0 . 1 6
$$

$$
4 1 . 7 0 \pm 0 . 2 5
$$

$$
6 2 . \overline { { 1 4 \pm 0 } } . 1 4
$$

$$
3 4 . 7 0 \pm 0 . 1 6
$$

$$
3 7 . 1 3 \pm 0 . 0 6
$$

$$
6 5 . 0 1 \pm 0 . 0 5
$$

$$
6 4 . 0 9 \pm 0 . 2 5
$$

$$
\begin{array} { c } { { 2 0 . 0 8 = 0 . 0 8 } } \\ { { 4 6 . 0 0 \pm 0 . 0 5 } } \end{array}
$$

$$
3 5 . 3 6 \pm 0 . 1 4
$$

$$
6 7 . 1 4 \pm 0 . 1 6
$$

$$
\overline { { 2 6 . 0 5 \pm 0 . 1 9 } }
$$

$$
\overline { { 6 . 6 9 \pm 0 . 0 2 } }
$$

$$
\overline { { 4 4 . 9 3 \pm 0 . 2 6 } }
$$

$$
\overline { { 4 0 . 5 3 \pm 0 . 1 0 } }
$$

$$
\begin{array} { c } { 3 7 . 7 3 \pm 3 7 2 3 } \\ { 3 7 . 5 3 \pm 0 . 1 4 } \\ \end{array}
$$

$$
6 6 . 1 1 \pm 0 . 1 2
$$

$$
2 6 . 0 7 \pm 0 . 3 0
$$

$$
3 6 . 8 0 \pm 0 . 2 2
$$

$$
\mathbf { 6 . 2 9 \pm 0 . 0 1 }
$$

$$
6 1 . 6 5 \pm 0 . 3 1
$$

$$
\mathbf { 4 6 . 6 0 \pm 0 . 1 6 }
$$

$$
\overline { { 3 6 . 5 6 \pm 0 . 6 8 } }
$$

$$
\mathbf { 4 3 . 0 3 \pm 1 . 1 6 }
$$

$$
\overline { { 6 7 . 9 6 \pm 0 . 2 3 } }
$$

$$
\mathbf { 2 6 . 3 8 \pm 0 . 2 9 }
$$

$$
6 5 . 4 1 \pm 0 . 0 9
$$

$$
\mathbf { 3 7 . 4 1 \pm 0 . 3 3 }
$$

$$
3 8 . 0 7 \pm 0 . 4 6
$$

$$
\mathbf { 6 9 . 3 2 \pm 0 . 3 0 }
$$

$$
5 1 . 1 2
$$

$$
4 9 . 4 9
$$

$$
5 2 . 8 7 \pm 0 . 0 4
$$

$$
5 3 . 3 3 \pm 0 . 0 9
$$

$$
4 3 . 9 6
$$

$$
2 9 . 3 2 \pm 0 . 1 3
$$

$$
\underline { { \mathbf { 3 9 . 4 5 } } }
$$

$$
7 6 . 8 3 \pm 0 . 0 3
$$

$$
\underline { { 5 . 4 2 \pm 0 . 0 0 } }
$$

$$
\underline { { \mathbf { 5 3 . 2 8 \pm 0 . 0 4 } } }
$$

$$
4 7 . 5 9 \pm 0 . 1 2
$$

$$
\underline { { \mathbf { 5 4 . 1 2 \pm 0 . 1 0 } } }
$$

$$
\underline { { \mathbf { 2 9 . 4 0 \pm 0 . 1 1 } } }
$$

$$
7 7 . 5 3 \pm 0 . 0 3
$$

$$
3 6 . \overline { { 2 4 \pm 0 } } . 0 6
$$

$$
\underline { { \mathbf { 4 7 . 7 3 \pm 0 . 0 9 } } }
$$

$$
\overline { { 5 . 4 2 \pm 0 . 0 0 } }
$$

$$
7 3 . 9 0 \pm 0 . 2 5
$$

$$
\overline { { \mathrm { ~ 5 3 . 2 1 \pm 0 . 0 2 ~ } } }
$$

$$
\dot { \mathrm { W i s p + } }
$$

$$
\mathbf { \underline { { 5 4 . 1 2 \pm 0 . 0 8 } } }
$$

$$
3 6 . 7 6 \pm 0 . 0 9
$$

$$
\boxed { 2 9 . 3 2 \pm 0 . 1 0 }
$$

$$
\mathbf { \underline { { 7 8 . 0 3 \pm 0 . 0 9 } } }
$$

$$
\overline { { 5 . 3 4 \pm 0 . 0 0 } }
$$

$$
\overline { { \phantom { \frac { 1 } { 4 7 . 6 2 \pm 0 . 1 0 } } } }
$$

$$
7 4 . 1 6 \pm 0 . 0 9
$$

$$
5 2 . 8 4 \pm 0 . 0 9
$$

$$
\overline { { 5 2 . 9 9 \pm 0 . 0 5 } }
$$

$$
2 8 . 7 8 \pm 0 . 1 0
$$

$$
3 5 . 9 9 \pm 0 . 1 7
$$

$$
\overline { { 7 6 . 3 8 \pm 0 . 0 7 } }
$$

$$
4 6 . 0 5 \pm 0 . 2 3
$$

$$
\mathbf { \underline { { 7 4 . 1 9 \pm 0 . 2 0 } } }
$$

$$
\mathbf { 5 . 2 8 \pm 0 . 0 0 }
$$

$$
5 3 . 4 4 \pm 0 . 1 5
$$

$$
5 3 . 1 4 \pm 0 . 1 0
$$

$$
2 9 . 1 1 \pm 0 . 0 5
$$

$$
3 9 . 0 3 \pm 0 . 2 0
$$

$$
7 7 . 4 8 \pm 0 . 0 7
$$

$$
4 6 . 4 2 \pm 0 . 1 3
$$

$$
\boxed { 7 3 . 8 5 \pm 0 . 3 1 }
$$

$$
3 9 . 1 4 \pm 0 . 4 8
$$

$$
7 3 . 2 7 \pm 0 . 3 0
$$

$$
1 1 . 3 3 \pm 0 . 0 6
$$

$$
3 6 . 7 2 \pm 0 . 0 9
$$

$$
2 9 . 6 9 \pm 0 . 2 1
$$

$$
3 8 . 9 0 \pm 0 . 1 3
$$

$$
9 . 5 9 \pm 0 . 0 1
$$

$$
2 5 . 2 0 \pm 0 . 2 8
$$

$$
4 5 . 4 2 \pm 0 . 1 7
$$

$$
3 2 . 9 1 \pm 0 . 4 5
$$

$$
2 7 . 6 3 \pm 0 . 0 4
$$

$$
2 5 . 4 3 \pm 0 . 0 5
$$

$$
3 7 . \overline { { 1 9 \pm 0 } } . 1 5
$$

$$
5 1 . 6 7 \pm 0 . 0 1
$$

$$
\underline { { 3 9 . 7 1 \pm 0 . 0 9 } }
$$

$$
\underline { { 9 . 0 4 \pm 0 . 0 1 } }
$$

$$
2 7 . 8 5 \pm 0 . 2 2
$$

$$
\underline { { 3 4 . 6 7 \pm 0 . 2 5 } }
$$

$$
5 5 . 1 7 \pm 0 . 3 0
$$

$$
\underline { { \mathbf { 2 5 . 4 4 \pm 0 . 0 5 } } }
$$

$$
3 7 . 1 4 \pm 0 . 1 5
$$

$$
\underline { { 5 3 . 7 7 \pm 0 . 0 9 } }
$$

$$
\overline { { 4 1 . 1 1 \pm 0 . 0 9 } }
$$

$$
\overline { { 8 . 4 1 \pm 0 . 0 1 } }
$$

$$
\underline { { 2 7 . 9 4 \pm 0 . 3 7 } }
$$

$$
5 8 . 4 3 \pm 0 . 2 2
$$

$$
\overline { { 3 7 . 4 9 \pm 0 . 2 2 } }
$$

$$
3 6 . 7 6 \pm 0 . 2 4
$$

$$
\boxed { 2 4 . 8 4 \pm 0 . 2 8 }
$$

$$
\overline { { 5 4 . 6 1 \pm 0 . 2 8 } }
$$

$$
\mathbf { 7 . 5 4 \pm 0 . 0 2 }
$$

$$
\mathbf { 4 2 . 5 7 \pm 0 . 1 3 }
$$

$$
\underline { { 5 9 . 6 9 \pm 0 . 2 5 } }
$$

$$
\mathbf { 3 8 . 9 1 \pm 0 . 7 1 }
$$

$$
\overline { { 2 9 . 9 9 \pm 0 . 5 3 } }
$$

$$
2 5 . 2 5 \pm 0 . 1 9
$$

$$
\mathbf { 5 8 . 6 4 \pm 0 . 1 8 }
$$

$$
3 7 . 7 3 \pm 0 . 1 1
$$

$$
\mathbf { 3 0 . 7 6 \pm 0 . 6 5 }
$$

$$
3 7 . 7 4 \pm 0 . 3 3
$$

$$
\overline { { 6 2 . 0 1 \pm 0 . 2 3 } }
$$

$$
\mathbf { 6 4 . 0 9 \pm 0 . 2 3 }
$$

Table 14: Language modeling and evaluation performance for Llama 2 13B. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 2.

<table><tr><td>Method</td><td>Perplexity</td><td>Mean</td><td>ARC Challenge</td><td>MathQA</td><td>HellaSwag</td><td>MMLU</td><td>TruthfulQA</td><td>WinoGrande</td></tr><tr><td>Dense</td><td>3.12</td><td>65.17</td><td>67.32</td><td>38.32</td><td>87.27</td><td>69.65</td><td>44.82</td><td>83.66</td></tr><tr><td colspan="9">2:4 Sparsity</td></tr><tr><td>Magnitude</td><td>6.33</td><td>54.83</td><td> $5 5 . 9 7$ </td><td>30.35</td><td>78.36</td><td> $5 0 . 7 3$ </td><td>39.90</td><td>73.64</td></tr><tr><td>Wanda</td><td> $4 . 9 7 \pm 0 . 0 0$ </td><td> $5 7 . 1 3 \pm 0 . 0 4$ </td><td> $\underline { { 5 9 . 5 0 \pm 0 . 0 6 } }$ </td><td> $3 1 . 8 9 \pm 0 . 1 7$ </td><td> $7 8 . 6 3 \pm 0 . 0 1$ </td><td> $5 5 . 9 6 \pm 0 . 0 9$ </td><td> $3 8 . \overline { { 7 3 \pm 0 } } . 1 5$ </td><td> $7 8 . 0 8 \pm 0 . 0 7$ </td></tr><tr><td>Wisp</td><td> $4 . 8 6 \pm 0 . 0 0$ </td><td> $5 7 . 5 7 \pm 0 . 0 4$ </td><td> $\overline { { 5 9 . 1 6 \pm 0 . 1 5 } }$ </td><td> $3 1 . 9 8 \pm 0 . 0 7$ </td><td> $7 9 . 4 1 \pm 0 . 0 5$ </td><td> $5 6 . 9 2 \pm 0 . 1 6$ </td><td> $3 9 . 6 3 \pm 0 . 1 1$ </td><td> $7 8 . 3 2 \pm 0 . 1 6$ </td></tr><tr><td>Wisp+</td><td> $4 . 8 1 \pm 0 . 0 0$ </td><td> $\underline { { 5 7 . 7 9 \pm 0 . 0 4 } }$ </td><td> $5 9 . 0 4 \pm 0 . 0 5$ </td><td> $\underline { { 3 2 . 1 9 \pm 0 . 0 2 } }$ </td><td> $\underline { { 7 9 . 7 2 \pm 0 . 1 1 } }$ </td><td> $\underline { { 5 7 . 4 5 \pm 0 . 1 7 } }$ </td><td> $3 9 . 7 7 \pm 0 . 2 1$ </td><td> $\underline { { 7 8 . 5 6 \pm 0 . 2 3 } }$ </td></tr><tr><td>SparseGPT Whisper</td><td> $\overline { { 4 . 7 1 \pm 0 . 0 1 } }$ </td><td> $\overline { { 5 7 . 0 5 \pm 0 . 0 4 } }$ </td><td> $5 8 . 9 6 \pm 0 . 0 5$ </td><td> $\mathbf { 3 2 . 5 1 \pm 0 . 3 2 }$ </td><td> $\overline { { 7 8 . 2 0 \pm 0 . 1 4 } }$ </td><td> $\overline { { 5 7 . 2 6 \pm 0 . 3 1 } }$ </td><td> $3 7 . 4 3 \pm 0 . 3 8$ </td><td> $\overline { { 7 7 . 9 5 \pm 0 . 1 4 } }$ </td></tr><tr><td></td><td> $\mathbf { 4 . 5 1 \pm 0 . 0 0 }$ </td><td> $\mathbf { 5 8 . 3 9 \pm 0 . 0 3 }$ </td><td> $\mathbf { 6 0 . 6 9 \pm 0 . 4 4 }$ </td><td> $3 2 . 4 5 \pm 0 . 2 5$ </td><td> $\mathbf { 7 9 . 9 1 \pm 0 . 1 3 }$ </td><td> $\mathbf { 5 8 . 8 2 \pm 0 . 2 3 }$ </td><td> $3 9 . 6 5 \pm 0 . 4 7$ </td><td> $\mathbf { 7 8 . 8 0 \pm 0 . 2 7 }$ </td></tr><tr><td colspan="9">50% Sparsity</td></tr><tr><td>Magnitude</td><td>4.99</td><td>60.54</td><td>62.54</td><td>34.04</td><td>83.47</td><td>62.24</td><td>42.11</td><td>78.85</td></tr><tr><td>Wanda</td><td> $3 . 9 1 \pm 0 . 0 0$ </td><td> $6 2 . 5 2 \pm 0 . 0 3$ </td><td> $\underline { { \mathbf { 6 6 . 3 8 \pm 0 . 1 7 } } }$ </td><td> $3 4 . 6 6 \pm 0 . 0 9$ </td><td> $8 4 . 9 0 \pm 0 . 0 3$ </td><td> $6 4 . 3 5 \pm 0 . 1 2$ </td><td> $4 2 . 8 3 \pm 0 . 0 7$ </td><td> $8 1 . 9 8 \pm 0 . 1 4$ </td></tr><tr><td>Wisp</td><td> $3 . 8 9 \pm 0 . 0 0$ </td><td> $\underline { { 6 2 . 8 1 \pm 0 . 0 2 } }$ </td><td> $\boxed { 6 6 . 1 5 \pm 0 . 1 6 }$ </td><td> $3 4 . 8 0 \pm 0 . 0 4$ </td><td> $8 5 . 1 7 \pm 0 . 0 6$ </td><td> $\underline { { 6 4 . 9 3 \pm 0 . 0 5 } }$ </td><td> $\underline { { 4 3 . 4 5 \pm 0 . 0 7 } }$ </td><td> $8 2 . 3 7 \pm 0 . 3 0$ </td></tr><tr><td>Wisp+</td><td> $3 . 8 8 \pm 0 . 0 0$ </td><td> $\overline { { 6 2 . 7 6 \pm 0 . 0 5 } }$ </td><td> $6 5 . 9 6 \pm 0 . 1 8$ </td><td> $\underline { { 3 4 . 8 5 \pm 0 . 0 8 } }$ </td><td> $\underline { { 8 5 . 2 3 \pm 0 . 0 2 } }$ </td><td> $\overline { { 6 4 . 7 6 \pm 0 . 0 9 } }$ </td><td>43.33 ± 0.14</td><td> $\mathbf { 8 2 . 4 5 \pm 0 . 0 5 }$ </td></tr><tr><td>SparseGPT</td><td> $\overline { { 3 . 8 1 \pm 0 . 0 1 } }$ </td><td> $6 2 . 6 6 \pm 0 . 1 5$ </td><td> $6 6 . 3 3 \pm 0 . 3 3$ </td><td> $\overline { { 3 4 . 9 6 \pm 0 . 1 3 } }$ </td><td> $\overline { { 8 4 . 9 3 \pm 0 . 0 7 } }$ </td><td> $6 4 . 8 1 \pm 0 . 1 6$ </td><td> $4 2 . 7 6 \pm 0 . 5 3$ </td><td> $\overline { { 8 2 . 1 9 \pm 0 . 1 9 } }$ </td></tr><tr><td>Whisper</td><td> $\mathbf { 3 . 7 7 \pm 0 . 0 0 }$ </td><td> $\mathbf { 6 2 . 9 6 \pm 0 . 0 8 }$ </td><td> $6 6 . 2 7 \pm 0 . 4 9$ </td><td> $\mathbf { 3 5 . 1 5 \pm 0 . 3 6 }$ </td><td> $\mathbf { 8 5 . 2 4 \pm 0 . 0 2 }$ </td><td>65.12 ± 0.08</td><td> $\mathbf { 4 3 . 5 3 \pm 0 . 4 1 }$ </td><td> $\mathbf { 8 2 . 4 5 \pm 0 . 2 3 }$ </td></tr><tr><td colspan="9">65% Sparsity</td></tr><tr><td>Magnitude Wanda</td><td>13.73</td><td>47.02</td><td>48.55</td><td>26.87</td><td>70.63</td><td> $3 1 . 4 5$ </td><td>39.99</td><td>64.64</td></tr><tr><td>Wisp</td><td>5.89 ± 0.01</td><td>54.31 ± 0.12</td><td>55.75 ± 0.12</td><td>31.64 ± 0.01</td><td> $7 3 . 4 5 \pm 0 . 0 8$ </td><td>51.37 ± 0.24</td><td> $3 6 . \overline { { 4 0 \pm 0 } } . 0 9$ </td><td>77.27 ± 0.18</td></tr><tr><td>Wisp+</td><td> $5 . 6 0 \pm 0 . 0 0$ </td><td> $5 5 . 6 4 \pm 0 . 0 1$ </td><td> $5 6 . 6 8 \pm 0 . 1 7$ </td><td> $3 1 . 6 0 \pm 0 . 1 1$ </td><td> $7 5 . 4 1 \pm 0 . 0 1$ </td><td> $\overset { \circ } { 5 } \overset { \leftrightarrow } { 3 . 0 7 } \pm \overset { \circ } { 0 . 1 1 }$ </td><td> $3 8 . 4 9 \pm 0 . 2 3$ </td><td> $7 8 . 5 8 \pm 0 . 1 6$ </td></tr><tr><td>SparseGPT</td><td> $\underline { { 5 . 4 4 \pm 0 . 0 0 } }$ </td><td> $\underline { { 5 5 . 8 3 \pm 0 . 0 0 } }$ </td><td> $5 7 . 1 4 \pm 0 . 2 5$ </td><td> $\underline { { 3 1 . 7 1 \pm 0 . 1 2 } }$ </td><td> $\underline { { 7 5 . 9 0 \pm 0 . 0 6 } }$ </td><td> $\overline { { 5 2 . 9 6 \pm 0 . 0 5 } }$ </td><td> $3 8 . 5 4 \pm 0 . 1 4$ </td><td> $7 8 . 7 4 \pm 0 . 1 7$ </td></tr><tr><td>Whisper</td><td> $\overline { { 5 . 2 2 \pm 0 . 0 1 } }$ </td><td> $\overline { { 5 5 . 7 6 \pm 0 . 0 8 } }$ </td><td> $\overline { { 5 7 . 2 5 \pm 0 . 3 6 } }$ </td><td> $\mathbf { 3 1 . 7 6 \pm 0 . 2 5 }$ </td><td> $\overline { { 7 5 . 7 1 \pm 0 . 1 0 } }$   $\mathbf { 7 8 . 7 2 \pm 0 . 0 6 }$ </td><td> $5 3 . 5 3 \pm 0 . 1 2$ </td><td> $3 8 . 5 6 \pm 0 . 4 2$ </td><td> $\overline { { 7 7 . 7 7 \pm 0 . 2 5 } }$ </td></tr><tr><td></td><td> $\mathbf { 4 . 8 3 \pm 0 . 0 1 }$ </td><td> $\mathbf { 5 7 . 7 1 \pm 0 . 0 2 }$ </td><td> $\mathbf { 6 0 . 1 8 \pm 0 . 1 0 }$ </td><td> $3 1 . 7 5 \pm 0 . 1 6$ </td><td></td><td> $\mathbf { 5 5 . 6 8 \pm 0 . 2 3 }$ </td><td> $\mathbf { 4 0 . 5 6 \pm 0 . 4 9 }$ </td><td> $\mathbf { 7 9 . 3 7 \pm 0 . 1 6 }$ </td></tr></table>

Table 15: Language modeling and evaluation performance for Llama 2 70B. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Tables 2 and 3.

A.11.3 Perplexity and evaluations for Llama 3.1

$$
6 1 . 5 2
$$

$$
7 6 5 . 3 2
$$

$$
1 8 . 8 7 \pm 0 . 0 2
$$

$$
3 2 . 7 7
$$

$$
3 6 . 8 1 \pm 0 . 1 5
$$

$$
1 7 . 6 5 \pm 0 . 1 4
$$

$$
2 2 . 7 8
$$

$$
3 8 . 0 3 \pm 0 . 1 2
$$

$$
2 7 . 9 6 \pm 0 . 0 8
$$

$$
2 4 . 8 5 \pm 0 . 3 8
$$

$$
3 0 . 0 6 \pm 0 . 0 8
$$

$$
2 9 . 8 5
$$

$$
2 5 . 4 4
$$

$$
\underline { { 4 2 . 7 7 } }
$$

$$
4 4 . 8 7 \pm 0 . 1 9
$$

$$
\underline { { 1 6 . 7 0 \pm 0 . 0 6 } }
$$

$$
2 5 . 0 7 \pm 0 . 1 0
$$

$$
3 8 . \overline { { 0 8 \pm 0 } } . 1 2
$$

$$
2 9 . 4 7 \pm 0 . 2 3
$$

$$
3 8 . 4 0 \pm 0 . 1 0
$$

$$
5 5 . 6 7 \pm 0 . 5 1
$$

$$
\underline { { 3 1 . 0 9 \pm 0 . 4 0 } }
$$

$$
4 7 . 5 0 \pm 0 . 1 3
$$

$$
3 8 . 1 5 \pm 0 . 3 0
$$

$$
\underline { { 3 0 . 8 1 \pm 0 . 3 1 } }
$$

$$
\overline { { 1 1 . 1 9 \pm 0 . 0 8 } }
$$

$$
5 6 . 6 2 \pm 0 . 2 1
$$

$$
\overline { { 4 1 . 6 2 \pm 0 . 2 4 } }
$$

$$
2 4 . 9 8 \pm 0 . 0 6
$$

$$
\overline { { 3 5 . 4 4 \pm 0 . 2 0 } }
$$

$$
\underline { { 4 8 . 4 9 \pm 0 . 0 3 } }
$$

$$
3 0 . 3 8 \pm 0 . 4 4
$$

$$
3 7 . 8 7 \pm 0 . 1 0
$$

$$
\mathbf { 2 5 . 9 9 \pm 0 . 3 3 }
$$

$$
\underline { { 5 7 . 6 2 \pm 0 . 4 7 } }
$$

$$
\mathbf { 4 2 . 2 4 \pm 0 . 2 6 }
$$

$$
\mathbf { 1 0 . 1 8 \pm 0 . 0 4 }
$$

$$
\mathbf { 3 6 . 0 1 \pm 0 . 8 6 }
$$

$$
\overline { { 5 2 . 6 1 \pm 0 . 4 6 } }
$$

$$
3 4 . 5 3 \pm 0 . 9 9
$$

$$
2 5 . 7 2 \pm 0 . 4 4
$$

$$
3 7 . 8 3 \pm 0 . 3 7
$$

$$
\mathbf { 5 5 . 6 3 \pm 0 . 2 6 }
$$

$$
\mathbf { 6 3 . 3 3 \pm 0 . 0 7 }
$$

$$
\mathbf { 3 4 . 7 8 \pm 0 . 2 6 }
$$

$$
3 8 . 0 1 \pm 0 . 5 8
$$

$$
6 3 . 3 0 \pm 0 . 1 2
$$

$$
1 5 0 . 8 9
$$

$$
3 1 . 9 8
$$

$$
\underline { { 4 7 . 6 7 } }
$$

$$
8 . 7 6 \pm 0 . 0 1
$$

$$
5 0 . 7 9 \pm 0 . 0 4
$$

$$
5 1 . 3 1 \pm 0 . 0 5
$$

$$
\overline { { 4 5 . 9 3 \pm 0 . 3 6 } }
$$

$$
\underline { { 8 . 5 0 \pm 0 . 0 1 } }
$$

$$
\overline { { 3 1 . 5 5 \pm 0 . 1 6 } }
$$

$$
\overline { { 5 1 . 2 5 \pm 0 . 0 7 } }
$$

$$
6 9 . 7 0 \pm 0 . 0 4
$$

$$
4 5 . 7 9 \pm 0 . 2 7
$$

$$
5 1 . 4 3 \pm 0 . 1 0
$$

$$
3 1 . 3 9 \pm 0 . 1 8
$$

$$
3 8 . 4 6 \pm 0 . 2 7
$$

$$
7 0 . 0 1 \pm 0 . 1 1
$$

$$
\overline { { 7 . 8 0 \pm 0 . 0 1 } }
$$

$$
5 3 . 1 6 \pm 0 . 2 1
$$

$$
\overline { { 5 0 . 7 3 \pm 0 . 3 1 } }
$$

$$
4 9 . 4 3 \pm 0 . 5 3
$$

$$
7 0 . 7 7 \pm 0 . 1 1
$$

$$
\mathbf { 3 2 . 4 0 \pm 0 . 2 8 }
$$

$$
3 8 . 4 4 \pm 0 . 3 3
$$

$$
\overline { { 7 2 . 5 6 \pm 0 . 1 0 } }
$$

$$
\mathbf { 5 3 . 4 9 \pm 0 . 0 3 }
$$

$$
\mathbf { 7 . 6 4 \pm 0 . 0 0 }
$$

$$
5 4 . 4 5 \pm 0 . 2 2
$$

$$
\mathbf { 5 0 . 4 0 \pm 0 . 1 6 }
$$

$$
\underline { { 7 1 . 1 1 \pm 0 . 0 8 } }
$$

$$
3 2 . 2 7 \pm 0 . 3 8
$$

$$
3 8 . 7 3 \pm 0 . 6 0
$$

$$
\mathbf { 7 3 . 9 5 \pm 0 . 1 3 }
$$

$$
\mathbf { 5 4 . 5 2 \pm 0 . 3 4 }
$$

$$
3 9 . 1 9 \pm 0 . 1 1
$$

$$
\mathbf { \bar { 7 } 1 . 4 0 \pm 0 . 4 2 }
$$

$$
7 0 . 6 4 \pm 0 . 2 1
$$

$$
3 3 9 2 9 . 2 1
$$

$$
\underline { { 3 3 . 1 9 } }
$$

$$
2 5 . 6 0
$$

$$
3 6 . 4 8 \pm 0 . 3 3
$$

$$
3 2 . \overline { { 4 4 \pm 0 } } . 0 3
$$

$$
2 5 . 0 3
$$

$$
2 1 . \overline { { 0 8 \pm 0 } } . 3 4
$$

$$
2 3 . 1 4 \pm 0 . 0 6
$$

$$
\underline { { \mathbf { 4 9 . 3 4 } } }
$$

$$
3 1 . 9 5 \pm 0 . 0 5
$$

$$
3 2 . 8 9 \pm 0 . 0 2
$$

$$
2 6 . 7 7 \pm 0 . 2 2
$$

$$
3 4 . 9 0 \pm 0 . 4 2
$$

$$
2 1 . 6 2 \pm 0 . 1 6
$$

$$
4 1 . 7 4 \pm 0 . 0 6
$$

$$
2 4 . 2 1 \pm 0 . 0 4
$$

$$
3 2 . 4 6 \pm 0 . 2 1
$$

$$
4 9 . 9 9 \pm 0 . 2 7
$$

$$
3 3 . 1 0 \pm 0 . 0 7
$$

$$
2 7 . 0 0 \pm 0 . 2 9
$$

$$
\underline { { 3 0 . 0 9 \pm 0 . 2 9 } }
$$

$$
2 2 . 5 0 \pm 0 . 1 2
$$

$$
4 1 . 8 4 \pm 0 . 1 1
$$

$$
\overline { { 2 3 . 8 6 \pm 0 . 1 2 } }
$$

$$
5 0 . 2 0 \pm 0 . 1 4
$$

$$
\underline { { 3 3 . 5 0 \pm 0 . 2 2 } }
$$

$$
3 8 . 9 5 \pm 0 . 1 3
$$

$$
\overline { { 1 4 . 5 1 \pm 0 . 0 9 } }
$$

$$
\underline { { 2 7 . 0 2 \pm 0 . 1 6 } }
$$

$$
3 0 . 5 7 \pm 0 . 4 7
$$

$$
\mathbf { 2 5 . 9 6 \pm 0 . 4 0 }
$$

$$
4 1 . 4 3 \pm 0 . 0 8
$$

$$
\overline { { 4 7 . 0 6 \pm 0 . 0 2 } }
$$

$$
\mathbf { 3 9 . 3 7 \pm 0 . 2 8 }
$$

$$
\mathbf { 1 3 . 0 7 \pm 0 . 0 7 }
$$

$$
5 0 . 2 8 \pm 0 . 4 5
$$

$$
\mathbf { 3 2 . 5 9 \pm 0 . 7 8 }
$$

$$
\mathbf { 2 9 . 7 1 \pm 0 . 1 6 }
$$

$$
2 5 . 3 3 \pm 0 . 0 6
$$

$$
\mathbf { 5 0 . 0 5 \pm 0 . 0 2 }
$$

$$
4 0 . 9 1 \pm 0 . 3 9
$$

$$
2 8 . 9 8 \pm 1 . 0 4
$$

$$
\mathbf { 5 9 . 4 6 \pm 0 . 6 2 }
$$

$$
4 0 . 2 1 \pm 0 . 3 2
$$

$$
5 9 . 0 6 \pm 0 . 1 3
$$

Table 16: Language modeling and evaluation performance for Llama 3.1 8B. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 2.

<table><tr><td>Method</td><td>Perplexity</td><td>Mean</td><td>ARC Challenge</td><td>MathQA</td><td> $\mathrm { H e l l a S w a g }$ </td><td>MMLU</td><td>TruthfulQA</td><td>WinoGrande</td></tr><tr><td>Dense</td><td>2.64</td><td>70.62</td><td>69.88</td><td>51.76</td><td>88.03</td><td>78.86</td><td>49.74</td><td>85.48</td></tr><tr><td colspan="9">2:4 Sparsity</td></tr><tr><td>Magnitude</td><td> $1 0 8 9 . 3 8$ </td><td>39.34</td><td> $2 4 . 5 7$ </td><td> $2 1 . 9 8 ^ { - }$ </td><td> $\ulcorner _ { 4 5 . 9 0 }$ </td><td> $3 3 . 8 2$ </td><td>42.40</td><td>67.40</td></tr><tr><td>Wanda</td><td> $7 . 8 4 \pm 0 . 0 2$ </td><td> $5 6 . 7 6 \pm 0 . 0 5$ </td><td> $5 7 . 3 1 \pm 0 . 1 2$ </td><td>35.11 ± 0.07</td><td> $7 2 . 7 9 \pm 0 . 2 3$ </td><td> $5 9 . 5 3 \pm 0 . 5 7$ </td><td> $4 0 . \overline { { 3 5 \pm 0 } } . 4 3$ </td><td>75.48 ± 0.25</td></tr><tr><td>Wisp</td><td> $7 . 6 1 \pm 0 . 0 2$ </td><td> $5 7 . 8 2 \pm 0 . 1 0$ </td><td> $5 8 . 1 9 \pm 0 . 1 5$ </td><td> $3 5 . 1 1 \pm 0 . 3 2$ </td><td> $7 5 . 7 6 \pm 0 . 2 2$ </td><td> $6 0 . 2 2 \pm 0 . 2 7$ </td><td> $4 2 . 0 6 \pm 0 . 4 2$ </td><td> $7 5 . 5 6 \pm 0 . 4 2$ </td></tr><tr><td>Wisp+</td><td> $7 . 5 1 \pm 0 . 0 1$ </td><td> $\underline { { 5 8 . 0 1 \pm 0 . 1 7 } }$ </td><td> $\underline { { 5 8 . 2 2 \pm 0 . 2 1 } }$ </td><td> $3 5 . 5 0 \pm 0 . 1 0$ </td><td> $\mathbf { 7 6 . 0 1 \pm 0 . 2 5 }$ </td><td> $6 0 . 6 6 \pm 0 . 2 4$ </td><td> $4 1 . 8 3 \pm 0 . 7 3$ </td><td> $7 5 . 8 2 \pm 0 . 4 1$ </td></tr><tr><td>SparseGPT Whisper</td><td> $\overline { { 6 . 7 8 \pm 0 . 0 1 } }$ </td><td> $\overline { { 5 6 . 9 8 \pm 0 . 3 9 } }$ </td><td> $\overline { { 5 6 . 2 6 \pm 0 . 6 0 } }$ </td><td> $\overline { { 3 6 . 1 7 \pm 0 . 2 6 } }$ </td><td> $\boxed { 7 1 . 9 0 \pm 0 . 9 2 }$ </td><td> $\overline { { 6 1 . 2 4 \pm 0 . 4 0 } }$ </td><td> $4 0 . 0 4 \pm 0 . 4 4$ </td><td> $\overline { { 7 6 . 3 0 \pm 0 . 5 0 } }$ </td></tr><tr><td></td><td> $\mathbf { 6 . 4 0 \pm 0 . 0 2 }$ </td><td> $\mathbf { 5 8 . 2 2 \pm 0 . 6 1 }$ </td><td> $\mathbf { 5 8 . 7 6 \pm 0 . 8 3 }$ </td><td> $\mathbf { 3 6 . 5 3 \pm 0 . 6 8 }$ </td><td> $7 4 . 1 8 \pm 1 . 5 9$ </td><td> $\mathbf { 6 2 . 5 9 \pm 0 . 1 9 }$ </td><td> $4 0 . 3 9 \pm 0 . 6 9$ </td><td> $\mathbf { 7 6 . 8 5 \pm 0 . 3 7 }$ </td></tr><tr><td colspan="9">50% Sparsity</td></tr><tr><td>Magnitude</td><td>17.91</td><td>54.14</td><td> $5 7 . 3 4$ </td><td>27.40</td><td>66.98</td><td> $6 6 . 1 4$ </td><td>41.26</td><td>65.75</td></tr><tr><td>Wanda</td><td> $5 . 2 9 \pm 0 . 0 0$ </td><td> $\underline { { 6 4 . 9 7 \pm 0 . 0 7 } }$ </td><td> $6 4 . 9 3 \pm 0 . 3 0$ </td><td> $\underline { { \mathbf { 4 4 . 8 1 \pm 0 . 0 1 } } }$ </td><td> $\underline { { 8 1 . 8 3 \pm 0 . 1 6 } }$ </td><td> $7 3 . 1 8 \pm 0 . 1 1$ </td><td> $\underline { { 4 2 . 8 7 \pm 0 . 2 5 } }$ </td><td> $\underline { { 8 2 . 1 9 \pm 0 . 1 4 } }$ </td></tr><tr><td>Wisp</td><td> $5 . 2 5 \pm 0 . 0 0$ </td><td> $\overline { { 6 4 . 9 2 \pm 0 . 0 6 } }$ </td><td> $6 5 . 6 7 \pm 0 . 2 1$ </td><td> $\boxed { 4 4 . 3 3 \pm 0 . 1 1 }$ </td><td> $\overline { { 8 1 . 1 3 \pm 0 . 1 7 } }$ </td><td> $\mathbf { \underline { { 7 3 . 6 0 \pm 0 . 0 4 } } }$ </td><td> $\overline { { 4 2 . 7 5 \pm 0 . 2 1 } }$ </td><td> $\overline { { 8 2 . 0 3 \pm 0 . 2 7 } }$ </td></tr><tr><td>Wisp+</td><td> $\underline { { 5 . 2 3 \pm 0 . 0 0 } }$ </td><td> $6 4 . 9 5 \pm 0 . 0 8$ </td><td> $\underline { { 6 5 . 9 6 \pm 0 . 0 9 } }$ </td><td> $4 4 . 7 7 \pm 0 . 3 7$ </td><td> $8 1 . 2 5 \pm 0 . 1 2$ </td><td> $\boxed { 7 3 . 4 7 \pm 0 . 0 1 }$ </td><td> $4 2 . 8 3 \pm 0 . 3 2$ </td><td> $8 1 . 4 3 \pm 0 . 0 9$ </td></tr><tr><td>SparseGPT</td><td> $\overline { { 4 . 9 4 \pm 0 . 0 0 } }$ </td><td>65.77 ± 0.05</td><td> $\overline { { 6 5 . 7 6 \pm 0 . 3 0 } }$ </td><td> $4 4 . 4 8 \pm 0 . 2 6$ </td><td> $8 3 . 5 6 \pm 0 . 2 7$ </td><td> $7 3 . 0 7 \pm 0 . 0 5$ </td><td> $4 4 . 5 7 \pm 0 . 1 3$ </td><td> $\mathbf { 8 3 . 1 9 \pm 0 . 1 2 }$ </td></tr><tr><td>Whisper</td><td> $\mathbf { 4 . 9 3 \pm 0 . 0 1 }$ </td><td> $\mathbf { 6 5 . 9 7 \pm 0 . 1 0 }$ </td><td> $\mathbf { 6 6 . 1 8 \pm 0 . 4 1 }$ </td><td> $4 4 . 7 8 \pm 0 . 1 2$ </td><td>84.37 ± 0.24</td><td> $7 3 . 4 4 \pm 0 . 0 4$ </td><td> $\mathbf { 4 4 . 5 8 \pm 0 . 6 8 }$ </td><td> $8 2 . 4 8 \pm 0 . 0 9$ </td></tr><tr><td colspan="9">65% Sparsity</td></tr><tr><td>Magnitude</td><td> $8 3 3 1 . 9 0$ </td><td> $3 2 . 6 0$ </td><td> $2 6 . 8 8$ </td><td> $1 9 . 7 \overline { { 3 } } ^ { - }$ </td><td>26.68</td><td> $2 3 . 1 9$ </td><td>48.58</td><td>50.51</td></tr><tr><td>Wanda</td><td>9.83 ± 0.10</td><td>49.41 ± 0.14</td><td> $4 9 . 0 6 \pm 0 . 4 9$ </td><td> $3 2 . 4 7 \pm 0 . 1 8$ </td><td> $5 8 . 4 3 \pm 0 . 3 5$ </td><td> $4 7 . 7 6 \pm 0 . 3 6$ </td><td> $3 9 . 7 7 \pm 0 . 2 1$ </td><td> $6 8 . 9 8 \pm 0 . 4 6$ </td></tr><tr><td>Wisp Wisp+</td><td> $9 . 2 5 \pm 0 . 0 3$ </td><td> $5 1 . 1 7 \pm 0 . 3 2$ </td><td> $5 1 . 5 9 \pm 0 . 1 2$ </td><td> $3 2 . 4 7 \pm 0 . 1 4$ </td><td> $6 1 . 9 1 \pm 0 . 5 0$ </td><td> $\underline { { 5 0 . 1 5 \pm 0 . 5 9 } }$ </td><td>41.57 ± 0.42</td><td> $6 9 . 3 2 \pm 0 . 3 7$ </td></tr><tr><td> $\tilde { \mathsf { S p a r s e G P T } }$ </td><td> $\underline { { 9 . 0 1 \pm 0 . 0 6 } }$ </td><td> $\underline { { 5 1 . 5 5 \pm 0 . 2 1 } }$ </td><td> $\underline { { 5 1 . 9 1 \pm 0 . 7 0 } }$ </td><td> $\underline { { 3 3 . 0 4 \pm 0 . 2 2 } }$ </td><td> $\underline { { 6 2 . 1 6 \pm 0 . 7 7 } }$ </td><td> $\overline { { 5 0 . 0 5 \pm 0 . 3 7 } }$ </td><td> $4 1 . 7 2 \pm 0 . 1 6$ </td><td> $\underline { { 7 0 . 4 3 \pm 0 . 3 5 } }$ </td></tr><tr><td>Whisper</td><td> $\overline { { 7 . 2 9 \pm 0 . 0 3 } }$   $\mathbf { 6 . 8 8 \pm 0 . 0 1 }$ </td><td> $\overline { { 5 5 . 3 4 \pm 0 . 2 0 } }$   $\mathbf { 5 6 . 0 0 \pm 0 . 1 7 }$ </td><td> $\mathbf { 5 4 . 7 2 \pm 0 . 8 6 }$   $5 4 . 2 7 \pm 0 . 1 3$ </td><td> $\mathbf { 3 4 . 0 9 \pm 0 . 2 0 }$   $3 3 . 6 1 \pm 0 . 2 0$ </td><td> $\overline { { 7 0 . 5 7 \pm 0 . 6 4 } }$   $\mathbf { 7 3 . 6 2 \pm 0 . 2 2 }$ </td><td> $5 6 . 5 1 \pm 0 . 6 3$   $\mathbf { 5 8 . 5 7 \pm 0 . 7 2 }$ </td><td> $3 9 . 8 6 \pm 0 . 8 4$ </td><td> $\overline { { 7 6 . 2 7 \pm 0 . 4 1 } }$ </td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td> $3 9 . 2 5 \pm 0 . 4 2$ </td><td> $\mathbf { 7 6 . 6 6 \pm 0 . 3 7 }$ </td></tr></table>

| Method | Perplexity |
| --- | --- |
| Dense | 1.34 |
| Magnitude | 2:4 Sparsity10.55 |
| Wanda | 4.60 ± 0.00 |
| Wisp | 4.53 ± 0.00 |
| Wisp+ | 4.50 ± 0.00 |
| SparseGPT | 4.20 ± 0.01 |
| Whisper | 4.06 ± 0.01 |
| Magnitude | 50% Sparsity40.27 |
| Wanda | 2.75 ± 0.00 |
| Wisp | 2.73 ± 0.00 |
| Wisp+ | 2.72 ± 0.00 |
| SparseGPT | 2.59 ± 0.00 |
| Whisper | 2.57 ± 0.00 |
| Magnitude | 65% Sparsity11214.91 |
| Wanda | 5.64 ± 0.00 |
| Wisp | 5.51 ± 0.01 |
| Wisp+ | 5.48 ± 0.01 |
| SparseGPT | 4.86 ± 0.00 |
| Whisper | 4.68 ± 0.01 |

Table 18: Language modeling performance for Llama 3.1 405B. We report only perplexity due to the prohibitive cost of downstream evaluations at this scale. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 2.

A.11.4 Perplexity and evaluations for Mistral 7B v0.3 and Qwen3

| Method | PPL | Mean | ARC-C | MathQA | HS | MMLU | TQA | WinoG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 4.95 | 60.56 | 60.41 | 35.51 | 83.05 | 63.58 | 42.61 | 78.22 |
| Magnitude | 13.49 | 42.12 | 38.05 | 25.33 | 60.10 | 28.87 | 38.56 | 61.80 |
| Wanda | 9.64 ± 0.04 | 41.49 ± 0.10 | 37.12 ± 0.18 | 27.20 ± 0.12 | 55.71 ± 0.16 | 31.24 ± 0.35 | 37.08 ± 0.04 | 60.56 ± 0.39 |
| Wisp | 8.97 ± 0.03 | 42.74 ± 0.07 | 38.20 ± 0.17 | 27.40 ± 0.15 | 58.08 ± 0.04 | 32.62 ± 0.26 | 38.14 ± 0.10 | 61.98 ± 0.23 |
| Wisp+ | 8.64 ± 0.03 | 43.05 ± 0.04 | 38.94 ± 0.15 | 26.97 ± 0.11 | 58.79 ± 0.04 | 33.74 ± 0.41 | 37.92 ± 0.12 | 61.96 ± 0.30 |
| SparseGPT | 7.47 ± 0.03 | 44.79 ± 0.39 | 41.33 ± 0.23 | 27.26 ± 0.32 | 59.19 ± 0.17 | 38.25 ± 1.23 | 38.56 ± 0.37 | 64.14 ± 0.33 |
| Whisper | 6.91 ± 0.03 | 45.97 ± 0.21 | 43.23 ± 0.58 | 26.71 ± 0.10 | 62.27 ± 0.15 | 39.73 ± 0.71 | 39.29 ± 0.18 | 64.61 ± 0.14 |

Table 19: Language modeling and evaluation performance for Mistral 7B v0.3 at 2:4 sparsity. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 5.

| Method | PPL | Mean | ARC-C | MathQA | HS | MMLU | TQA | WinoG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 6.51 | 68.25 | 68.00 | 54.34 | 79.63 | 78.79 | 52.33 | 76.40 |
| Magnitude | 754.43 | 31.92 | 21.08 | 19.63 | 27.10 | 24.46 | 48.11 | 51.14 |
| Wanda | 11.33 ± 0.02 | 50.31 ± 0.08 | 47.38 ± 0.40 | 39.21 ± 0.17 | 56.16 ± 0.12 | 56.80 ± 0.20 | 40.83 ± 0.25 | 61.48 ± 0.16 |
| Wisp | 11.18 ± 0.00 | 50.49 ± 0.10 | 47.64 ± 0.27 | 38.96 ± 0.08 | 56.43 ± 0.05 | 57.75 ± 0.12 | 40.85 ± 0.17 | 61.30 ± 0.50 |
| Wisp+ | 10.86 ± 0.01 | 50.46 ± 0.08 | 47.24 ± 0.06 | 38.62 ± 0.14 | 56.80 ± 0.11 | 57.40 ± 0.16 | 41.32 ± 0.12 | 61.40 ± 0.48 |
| SparseGPT | 9.04 ± 0.02 | 51.12 ± 0.18 | 49.37 ± 0.53 | 35.68 ± 0.45 | 59.23 ± 0.15 | 54.50 ± 0.85 | 42.25 ± 0.28 | 65.67 ± 0.25 |
| Whisper | 8.82 ± 0.01 | 51.45 ± 0.12 | 49.72 ± 0.36 | 35.81 ± 0.13 | 60.23 ± 0.10 | 55.08 ± 0.35 | 42.72 ± 0.53 | 65.11 ± 0.16 |

Table 20: Language modeling and evaluation performance for Qwen3 8B Base at 2:4 sparsity. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 5.

| Method | PPL | Mean | ARC-C | MathQA | HS | MMLU | TQA | WinoG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 5.95 | 71.70 | 69.20 | 61.78 | 82.50 | 82.23 | 55.07 | 79.40 |
| Magnitude | 121.28 | 41.57 | 39.08 | 24.86 | 40.91 | 45.66 | 45.48 | 53.43 |
| Wanda | 8.81 ± 0.00 | 56.66 ± 0.14 | 55.38 ± 0.23 | 42.12 ± 0.67 | 64.98 ± 0.05 | 65.55 ± 0.33 | 42.53 ± 0.09 | 69.40 ± 0.21 |
| Wisp | 8.68 ± 0.00 | 56.65 ± 0.03 | 54.92 ± 0.17 | 42.42 ± 0.21 | 65.45 ± 0.14 | 66.00 ± 0.27 | 41.94 ± 0.15 | 69.19 ± 0.22 |
| Wisp+ | 8.55 ± 0.00 | 57.03 ± 0.16 | 55.75 ± 0.11 | 42.94 ± 0.65 | 65.57 ± 0.10 | 66.42 ± 0.23 | 41.99 ± 0.12 | 69.51 ± 0.09 |
| SparseGPT | 7.80 ± 0.01 | 57.82 ± 0.08 | 57.17 ± 0.87 | 40.70 ± 0.32 | 67.03 ± 0.08 | 66.11 ± 0.09 | 44.13 ± 0.10 | 71.80 ± 0.30 |
| Whisper | 7.65 ± 0.01 | 58.11 ± 0.12 | 57.25 ± 0.65 | 40.08 ± 0.39 | 68.34 ± 0.05 | 66.37 ± 0.17 | 44.58 ± 0.41 | 72.03 ± 0.47 |

Table 21: Language modeling and evaluation performance for Qwen3 14B Base at 2:4 sparsity. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 5.

## A.11.5 Perplexity for Granite 4.1

| Method 0% | 2:4 | Sparsity50% | 65% |
| --- | --- | --- | --- |
| Dense 6.53 |  |  |  |
| Magnitude | 297.40 | 244.80 | 1620449.25 |
| Wanda | 12.06 ± 0.01 | 8.59 ± 0.00 | 16.60 ± 0.02 |
| Wisp | 11.69 ± 0.01 | 8.58 ± 0.01 | 15.68 ± 0.03 |
| Wisp+ | 11.52 ± 0.02 | 8.56 ± 0.01 | 14.98 ± 0.02 |
| SparseGPT | 9.80 ± 0.00 | 8.19 ± 0.01 | 12.84 ± 0.07 |
| Whisper | 9.56 ± 0.01 | 8.09 ± 0.00 | 11.27 ± 0.06 |

Table 22: Language modeling performance for Granite 4.1 8B Base. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean.

| Method 0% | 2:4 | Sparsity50% | 65% |
| --- | --- | --- | --- |
| Dense 5.29 |  |  |  |
| Magnitude | 28.98 | 40.08 | 140585.61 |
| Wanda | 8.41 ± 0.00 | 6.69 ± 0.00 | 9.89 ± 0.01 |
| Wisp | 8.36 ± 0.00 | 6.69 ± 0.01 | 9.87 ± 0.02 |
| Wisp+ | 8.35 ± 0.00 | 6.70 ± 0.01 | 9.65 ± 0.03 |
| SparseGPT | 7.56 ± 0.01 | 6.46 ± 0.01 | 8.44 ± 0.01 |
| Whisper | 7.49 ± 0.01 | 6.45 ± 0.00 | 8.17 ± 0.01 |

Table 23: Language modeling performance for Granite 4.1 30B Base. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean.

A.11.6 Perplexity for Llama 2 with stronger pruning formulations

<table><tr><td></td><td colspan="3"></td><td></td></tr><tr><td>Method</td><td>2:4</td><td> $\frac{ Sparsiny }{50\%}$ </td><td>65%</td><td>Time (s)</td></tr><tr><td>RIA</td><td> $1 0 . 2 4 \pm 0 . 0 1$ </td><td> $6 . 2 5 \pm 0 . 0 0$ </td><td> $1 8 . 2 3 \pm 0 . 0 3$ </td><td>53.0</td></tr><tr><td>RIA-Wisp</td><td> $9 . 5 7 \pm 0 . 0 1$ </td><td> $6 . 2 2 \pm 0 . 0 0$ </td><td> $1 5 . 8 3 \pm 0 . 0 1$ </td><td>56.0</td></tr><tr><td>RIA-Wisp+</td><td> $9 . 3 4 \pm 0 . 0 1$ </td><td> $6 . 2 1 \pm 0 . 0 0$ </td><td> $1 4 . 5 2 \pm 0 . 0 4$ </td><td>149</td></tr><tr><td>ALPS</td><td> $\overline { { 7 . 2 2 \pm 0 . 0 2 } }$ </td><td> $\overline { { 5 . 8 8 \pm 0 . 0 1 } }$ </td><td> $\overline { { 8 . 2 4 \pm 0 . 0 3 } }$ </td><td>1059</td></tr><tr><td>ALPS-Whisper</td><td> $\mathbf { 7 . 0 4 \pm 0 . 0 1 }$ </td><td> $5 . 8 9 \pm 0 . 0 1$ </td><td> $\mathbf { 7 . 9 4 \pm 0 . 0 1 }$ </td><td>1017</td></tr></table>

Table 24: Language modeling performance for Llama 2 7B with stronger pruning methods. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 6.

| Method |  | Sparsity $\overline { { 5 0 \% } }$ | 65% | Time (s) |
| --- | --- | --- | --- | --- |
| RIA | 2:4 $7 . 4 8 \pm 0 . 0 1$ | $5 . 3 9 \pm 0 . 0 0$ | $1 0 . 2 2 \pm 0 . 0 2$ | 94.3 |
| RIA-Wisp | $7 . 1 9 \pm 0 . 0 1$ | $5 . 3 8 \pm 0 . 0 0$ | $9 . 3 0 \pm 0 . 0 1$ | 94.3 |
| RIA-Wisp+ | $7 . 1 3 \pm 0 . 0 1$ | $\underline { { 5 . 3 7 \pm 0 . 0 0 } }$ | $\underline { { 8 . 9 4 \pm 0 . 0 0 } }$ | 265 |
| ALPS | $\overline { { 6 . 1 1 \pm 0 . 0 1 } }$ | $\overline { { 5 . 1 7 \pm 0 . 0 0 } }$ | $\overline { { 6 . 8 0 \pm 0 . 0 1 } }$ | 2302 |
| ALPS-Whisper | $\mathbf { 5 . 9 7 \pm 0 . 0 1 }$ | $\mathbf { 5 . 1 5 \pm 0 . 0 1 }$ | $\mathbf { 6 . 5 4 \pm 0 . 0 1 }$ | 2232 |

Table 25: Language modeling performance for Llama 2 13B with stronger pruning methods. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 6.

<table><tr><td></td><td colspan="3"></td><td></td></tr><tr><td>Method</td><td>2:4</td><td> $\frac{ Sparsiny }{50\%}$ </td><td>65%</td><td>Time (s)</td></tr><tr><td>RIA</td><td> $4 . 9 1 \pm 0 . 0 0$ </td><td> $3 . 8 4 \pm 0 . 0 0$ </td><td> $5 . 7 9 \pm 0 . 0 0$ </td><td>472</td></tr><tr><td>RIA-Wisp</td><td> $4 . 8 5 \pm 0 . 0 0$ </td><td> $3 . 8 3 \pm 0 . 0 0$ </td><td> $5 . 5 9 \pm 0 . 0 0$ </td><td>462</td></tr><tr><td>RIA-Wisp+</td><td> $\underline { { 4 . 8 1 \pm 0 . 0 0 } }$ </td><td> $\overline { { 3 . 8 3 \pm 0 . 0 0 } }$ </td><td> $\underline { { 5 . 4 6 \pm 0 . 0 1 } }$ </td><td>1516</td></tr><tr><td>ALPS</td><td> $\overline { { 4 . 5 0 \pm 0 . 0 1 } }$ </td><td> $\overline { { 3 . 7 4 \pm 0 . 0 0 } }$ </td><td> $\overline { { 4 . 8 0 \pm 0 . 0 1 } }$ </td><td>17407</td></tr><tr><td>ALPS-Whisper</td><td> $\mathbf { 4 . 4 1 \pm 0 . 0 1 }$ </td><td> $\mathbf { 3 . 7 2 \pm 0 . 0 0 }$ </td><td> $\mathbf { 4 . 6 6 \pm 0 . 0 1 }$ </td><td>17623</td></tr></table>

Table 26: Language modeling performance for Llama 2 70B with stronger pruning methods. Bold indicates best performance and underline indicates best performance without weight updates. Results acquired over three trials. Error indicates one standard error of the mean. Raw values for Table 6.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The claims made in the abstract and introduction are supported by the methodology derivations and empirical results across different LLM families.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The paper discusses limitations in Section 5.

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

Justification: The paper does not present formal theoretical results such as theorems or lemmas. It includes algebraic derivations motivating the proposed objective and Hessian construction, but these are methodological derivations rather than theoretical results requiring separately stated assumptions and proofs.

## Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: The paper describes in detail all algorithms, including the selected hyperparameters, implemented in the main text, as well as provides the pseudocode in Section A.10. Guidelines:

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

Answer: [Yes]

Justification: The complete codebase, including reproduction instructions, is provided at [https://github.com/Shavit-Lab/Whisper.](https://github.com/Shavit-Lab/Whisper)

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

Justification: All relevant calibration data, hyperparameter values, and task details are explained in the paper.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: Error bars are defined in the full empirical result tables found in the appendix in Section A.11.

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

Justification: The paper includes the GPU specifications used, as well as the wall clock times for various algorithms to run in Table 11.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The paper follows the NeurIPS Code of Ethics.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [No]

Justification: The paper focuses on one-shot pruning and sparsification methods and does not include a dedicated broader impacts discussion. The work is methodological and not tied to a specific deployment setting. Its most direct potential positive impact is improved efficiency and accessibility of model inference, while potential negative impacts are indirect and would arise primarily through enabling more efficient deployment of existing models rather than introducing new model capabilities or application specific risks.

## Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: The paper does not release new pretrained models, generative systems, or scraped datasets that pose a high risk of misuse. The released artifact is an algorithmic pruning method and eventual codebase, so safeguards for controlled release of high-risk models or datasets are not applicable.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: All prior methods and data used are explicitly cited.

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

Justification: The paper does not introduce new datasets, pretrained models, or benchmark assets. It proposes an algorithmic method for improving sparsification of existing pretrained LLMs, so asset documentation requirements are not applicable.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve any crowdsourcing nor research with human subjects.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

## Answer: [N/A]

Justification: The paper does not involve any crowdsourcing nor research with human subjects.

## Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: The paper’s contributions are entirely original. LLM usage is limited to editing and formatting purposes.

## Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.