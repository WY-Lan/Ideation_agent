# From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs

**Yuchuan Tian**<sup>1</sup>**, Yuchen Liang**<sup>2</sup>**, Shuo Zhang**<sup>2</sup>**, Yingte Shu**<sup>1</sup>, **Guangwen Yang**<sup>2</sup>**, Wei He**<sup>2</sup>**, Sibo Fang**<sup>2</sup>**, Tianyu Guo**<sup>2</sup>**, Kai Han**<sup>2</sup>, **Chao Xu**<sup>1</sup>**, Hanting Chen**<sup>2†</sup>#**, Xinghao Chen**<sup>2</sup>#**, Yunhe Wang**<sup>2</sup>#

1 State Key Lab of General AI, School of Intelligence Science and Technology, Peking University. 2 Huawei Technologies. †Project Lead. #Corresponding Author.

## Abstract

Diffusion language models (DLMs) can generate multiple tokens in parallel, but training large DLMs from scratch remains expensive. A practical alternative is to adapt off-the-shelf autoregressive (AR) checkpoints into diffusion models, reusing their linguistic and reasoning capabilities. Existing adaptation recipes either modify logits and grow attention masks toward full-sequence diffusion, or directly fine-tune AR weights under a block-diffusion objective, leaving two questions underexplored: what diffusion paradigm should AR-to-DLM adaptation target, and what transition path preserves AR knowledge most effectively? We argue that Block-Diffusion is a natural destination because AR decoding corresponds to block size one at the level of attention and generation order, while larger blocks introduce controlled intra-block bidirectionality and parallel generation. Based on this view, we propose a context-causal adaptation path that keeps committed context strictly causal, a one-pass parallel training formulation with auxiliary AR guidance, and a gradual block-size curriculum. Across several AR initializations and model scales, these components improve average adaptation performance over random mask annealing and direct fine-tuning. Scaling the recipe yields NBDIFF-7B, which supports 32K-token contexts and achieves the strongest average performance among the compared diffusion LLM baselines on general, math, and code benchmarks. Project Page: [https://github.com/YuchuanTian/NBDiff](https://github.com/YuchuanTian/NBDiff)

## 1 Introduction

Large language models (LLMs) are rapidly permeating real-world applications because of their strong generative capability. However, the dominance of autoregressive (AR) LLMs is built on a fundamental trade-off: powerful left-to-right causal generation at the cost of strictly sequential, token-by-token decoding. This trade-off creates an inference bottleneck that limits the decoding speed of AR LLMs. In contrast, diffusion language models (DLMs) offer a promising alternative by enabling parallel token updates and reducing sequential dependencies; this work focuses on adaptation quality rather than a full end-to-end speed benchmark.

Current diffusion approaches for language have largely converged on masked diffusion, with two dominant paradigms. Full-Sequence Diffusion [20, 34] starts from a fully masked sequence and denoises to a complete output where all tokens attend bidirectionally. Block-Diffusion [1, 6] decodes one block at a time: tokens are bidirectional within the active block, while blocks themselves follow left-to-right causal order, yielding a semi-autoregressive workflow. Training masked diffusion is intrinsically harder than AR pretraining because, unlike AR–where every token contributes a next-token-prediction loss–only masked tokens provide supervision, which slows optimization. Yet masked diffusion and AR models are similar in input–output format and transformer architecture. This naturally motivates the question: can we leverage powerful off-the-shelf AR checkpoints and rapidly adapt them into diffusion models, preserving their knowledge while avoiding the cost of training a DLM from scratch?

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

Existing adaptation methods leave important design choices unresolved. Early attempts use logit shifts and random attention-mask growth toward Full-Sequence Diffusion [8, 34]. More recent block-wise adaptations largely transplant an AR checkpoint into a Block-Diffusion training recipe [6], without isolating which parts of the AR computation should remain causal and which parts should become bidirectional. This raises two concrete questions: what should the target diffusion paradigm be, and how should an AR checkpoint be moved toward that target without destroying the inductive biases that made it strong?

Our approach is grounded in a simple observation: Block-Diffusion can serve as both the target and the transition space for AR-to-DLM adaptation. At the level of attention structure and generation order, AR generation corresponds to the degenerate Block-Diffusion case with block size b=1; the objectives are not identical, which motivates the auxiliary AR guidance introduced below. Increasing the block size then becomes a controlled way to move from nexttoken prediction to next-block denoising. Under this unified view, we introduce a context-causal attention mask that preserves the AR inductive bias in committed context, a parallel training formulation with auxiliary AR guidance, and a gradual block-size curriculum. Together, these

![](images/page_1_chart_3.jpg)

Figure 1: NBDIFF-7B-INSTRUCT versus diffusion baselines. Larger radius is better; the model has the highest macro average in Table 3.

choices progressively unlock bidirectional attention and parallel decoding only inside the active generation block, while keeping the left-to-right semantics seen at inference time.

Our novelty is not Block-Diffusion itself, but an AR-initialized adaptation recipe that makes the transition explicit: keep prefix states causal, expose only the active block to bidirectional denoising, use the clean branch for auxiliary AR supervision, and increase the block size as training proceeds.

Our contributions are as follows:

1. We formulate AR-to-DLM adaptation as a transition within the Block-Diffusion family, where AR decoding corresponds to block size b=1 at the level of attention and generation order, and the target model corresponds to a larger generation block.

2. We propose a context-causal mechanism for adaptation, an efficient parallel training strategy with auxiliary AR loss, and a gradual block-size growth curriculum. Ablations show that these components improve average performance over direct fine-tuning and random mask annealing.

3. We scale the recipe to NBDIFF-7B. In the corresponding base and instruction comparisons, NBDIFF-7B-BASE and NBDIFF-7B-INSTRUCT achieve the highest macro averages among evaluated diffusion baselines on general, math, and code benchmarks (Figure 1), while supporting 32K-token contexts.

## 2 Related Work

**Discrete diffusion language models.** Diffusion has been extended to categorical spaces, showing that discrete denoising objectives can effectively model text and clarifying connections to classical LM training, including transition design and absorbing states [2]. Two dominant paradigms have since emerged. Masked diffusion iteratively reveals tokens, enabling controllable generation with competitive likelihoods without left-to-right decoding [17], while recent MDLM variants substantially close the perplexity gap to AR LMs using simplified training recipes [23]. Absorbing-state diffusion instead corrupts tokens toward a sink symbol; recent analyses relate its objective to conditional modeling, calibration, and sampling behavior [21]. At scale, systems trained from scratch such as LLaDA demonstrate that masked-diffusion-style pretraining can rival strong AR baselines and extend naturally to multimodal instruction tuning [20, 35], establishing the viability of DLMs at billion-parameter scale.

![](images/page_2_image_0.jpg)

Figure 2: Generation paradigms. Full-sequence adaptation moves toward globally bidirectional denoising; Block-Diffusion keeps bidirectionality within each block; our context-causal variant keeps committed context causal and denoises only the active block bidirectionally.

**Recent trend: Block-Diffusion, adaptation from AR, and test-time scaling.** While Full-Sequence Diffusion provides fully bidirectional context, it is computationally inefficient for long texts and misaligned with left-to-right inductive biases. Attempts to amortize this cost via intermediate-state caching improve efficiency but do not fundamentally resolve the issue [18, 19, 31]. Block-Diffusion addresses this by fixing past context while denoising the current block bidirectionally, enabling parallel token updates and unbounded-length generation with tunable quality–efficiency trade-offs [10, 1]. Beyond training from scratch, several works adapt pretrained AR models into diffusion-style decoders, often at the block level, reporting objective connections, practical conversion recipes, and hybrid AR–diffusion paradigms that preserve AR quality while enabling parallel generation [8, 6, 31, 30]. In parallel, diffusion-based reasoning systems explore inference-time scaling or reinforcement learning to improve multi-step reasoning, particularly for math and code, but remain limited by short contexts or underutilized AR priors [33, 26, 13, 9, 36, 25, 27]. In contrast, our approach adapts strong AR models into block-diffusion generators through a structured curriculum that targets 32K-context adaptation and reasoning-oriented benchmarks.

## 3 Rethinking AR-to-DLM Adaptation

## 3.1 Revisiting Previous Adaptation

Prior adaptation work [8] mainly focuses on adapting an AR checkpoint into a Full-Sequence Diffusion model. It identifies the attention mismatch between causal AR decoding and bidirectional diffusion denoising, and proposes random annealing of the attention mask from a lower-triangular causal mask to a full bidirectional mask.

This strategy creates a transition, but the intermediate states are difficult to interpret. During training, early positions may receive access to a random subset of future tokens that will not be available under a coherent generation procedure. Such partially future-aware contexts can weaken alignment between training and inference, especially when adaptation starts from a checkpoint whose representations were learned under strict causality.

This motivates our central design question: can adaptation be made both structured and train–inference aligned by choosing an intermediate paradigm whose limiting case is the original AR model?

## 3.2 Block-Diffusion and its Advantages

Unlike previous adaptation methods [8] that target Full-Sequence Diffusion, recent diffusion LLMs [6, 30] increasingly adopt Block-Diffusion [1]. Block-Diffusion is more compatible with efficient longform generation because it sits between Full-Sequence Diffusion and AR: generation proceeds left-to-right across blocks while remaining bidirectional within a block (Figure 2). Specifically, tokens within the same block attend to each other bidirectionally, whereas attention across blocks is strictly causal. Decoding is performed block by block, with all tokens in the active block updated in parallel.

We analyze this choice from three perspectives: training stability, inference efficiency, and compatibility with AR initialization.

**Training advantages: more stable long-sequence training.** AR models excel at long-sequence reasoning, yet many diffusion LLMs operate at modest context lengths (e.g., LLaDA [20]=1K, Dream [34]=512), raising the question of how sequence length impacts DLM training. We therefore pretrain Full-Sequence Masked Diffusion and Block-Diffusion under identical corpora at 1K/2K/4K/8K sequence lengths and compare their training losses (Figure 3). For fair comparison, we adjust batch size with sequence length so that each training iteration consumes the same number of tokens. As context grows, the full-sequence model exhibits increasingly large loss oscillations, whereas Block-Diffusion remains consistently stable. At longer lengths the block-diffusion loss is also lower, suggesting that larger training sequence lengths can reduce loss when the denoising problem remains well-conditioned.

![](images/page_3_chart_9.jpg)

![](images/page_3_chart_10.jpg)

Figure 3: Training loss under longer sequences. In this pilot, full-sequence diffusion (left) becomes more oscillatory as sequence length grows, while Block-Diffusion (right) remains smoother under the same token budget.

We hypothesize the instability of masked Full-Sequence Diffusion stems from the combinatorial explosion of the masking space: as sequence length increases, (i) the number of masked tokens per step can vary drastically, and (ii) the effective decoding/denoising orders proliferate, complicating optimization [14]. In contrast, Block-Diffusion constrains the space by fixing a constant block size, which regularizes the denoising schedule, preserves left-to-right structure, and stabilizes gradients, thereby improving long-sequence training stability in our loss-curve experiments. We use this pilot as motivation for the adaptation target, not as a proof that Block-Diffusion dominates under all masking schedules or model families.

**Inference advantages: KV-cache reuse.** Unlike Full-Sequence Diffusion, where the whole sequence must be processed at each inference step, Block-Diffusion keeps previous blocks fixed and denoises only the active block. It can therefore reuse the KV-cache from committed blocks and pass only the active block through repeated refinement, reducing the amount of computation implied by the sampling procedure. Although generation remains causal across blocks, bidirectional attention within the active block still enables parallel token updates. In our main model, we use block size b=32, larger than the block size used in some same-scale DLMs [6], to expose more intra-block parallelism; we analyze the inference quality–throughput trade-off across block sizes in Appendix B.

**Adaptation advantages: a smaller mismatch from AR.** Block-Diffusion also makes adaptation from AR checkpoints easier to structure. Instead of forcing a global jump from causal attention to full-sequence bidirectionality, we treat Block-Diffusion as the destination. Preserving left-to-right semantics at the block level while relaxing bidirectionality only inside the active block better matches the AR inductive bias. The blockwise semi-AR structure also enables the parallel training formulation introduced below, improving data utilization during adaptation.

We next design a transition path that keeps this Block-Diffusion target fixed and changes only how quickly the AR model is exposed to larger bidirectional blocks.

## 4 Designing the Adaptation Path

## 4.1 How Should the Unmasked Context Attend?

Comparing Block-Diffusion and AR, the key adaptation challenge is the attention pattern inside the active generation block. AR can be viewed as Block-Diffusion with b=1 at the level of attention and generation order (Sec. 1); adaptation therefore grows the active-block attention mask from one token to the target block size. A second, less obvious choice concerns the already decoded context: how should tokens in the unmasked context $( x _ { \leq s _ { K } } )$ attend to each other? We analyze two attention pathways:

• **Block-Causal (widely used in Block-Diffusion [1] / D2F [28] / SDAR [6]).** Tokens have bidirectional attention within every block (both past/committed blocks and the active block), and causal flow across blocks (each token can see all tokens in earlier blocks). This maximizes intra-block interaction everywhere, not only in the active block.

• **Context-Causal (our preferred setting).** The context (prompt + already generated/committed blocks) remains strictly causal: each token only attends to itself and predecessors. Only the last (active) block is given bidirectional attention to support diffusion-style refinement; future blocks are hidden.

To examine the two schemes, we adapt two Block-Diffusion models from the same AR checkpoint, training each for 2000 iterations with either Block-Causal or Context-Causal attention. We then evaluate them on math and coding benchmarks. The results are shown in Table 1.

Table 1: **Context attention in AR adaptation.** In this 2000-step pilot, keeping committed context causal gives higher math/code scores than block-causal prefix attention.

| Scheme | GSM8K MATH HumanEval MBPP Avg |  |  |  |
| --- | --- | --- | --- | --- |
| Block-Causal | 60.1 | 1.6 | 24.4 | 39.4 31.4 |
| Context-Causal | 68.8 | 36.8 | 41.5 | 47.4 48.6 |

**Empirical takeaway and intuition.** In these preliminary single-run adaptation experiments, **Context-Causal** outperforms Block-Causal by large margins: accuracy is higher when the context keeps strict causality and only the active block is bidirectional.

We attribute this to: (i) inductive-bias alignment with AR pretraining, which keeps prefix KV states closer to the source AR model by preserving causal self-attention in the context; and (ii) generationparadigm consistency: although the active block is refined bidirectionally (no fixed order inside the block), the overall decoding remains left-to-right across blocks. Block-causal prefix states are legal at inference, but they require cached prefix representations to move away from the AR checkpoint’s causal hidden-state distribution. Context-Causal localizes the diffusion mismatch to the active block (see Appendix B for direct decoding-order evidence on GSM8K).

![](images/page_5_chart_1.jpg)

Figure 4: Parallel training mask. A noised view and clean view are concatenated; noised tokens denoise within their block while reading earlier clean blocks, and the clean branch stays causal for auxiliary AR loss.

## 4.2 Training Parallelism

The naive block-diffusion recipe is data-inefficient: random cropping wastes the remaining tokens of each sequence, and only a small subset of masked tokens inside the last block contributes to the loss. Unlike AR pretraining–where every token can supervise next-token prediction–switching to next-block prediction sharply reduces token utilization. We therefore restructure training so that all blocks provide learning signal in a single forward pass.

To reach this goal, we concatenate the clean (unmasked) sequence after the noised sequence and enforce a structured attention mask that lets the noised side condition on the clean side. The mask (Figure 4) has four quadrants: (upper-left, $\mathbf { M } _ { \mathrm { B D } } )$ block-diagonal self-attention within the noised view (bidirectional inside each noised block); (upper-right, $\bar { \mathbf { M } } _ { \mathrm { O B C } } )$ attention from noised tokens to earlier clean blocks, so denoising conditions on stable context; (lower-left) zeros, preventing the clean sequence from reading the noised view (matching inference); and (lower-right, $\mathbf { M } _ { \mathrm { C C } } )$ strictly causal self-attention within the clean sequence. Relative to prior block-diffusion training masks [1], we replace block-causal attention with context-causal attention in this lower-right quadrant, preserving the AR inductive bias in the context while enabling intra-block bidirectionality only where generation happens. Appendix A gives the detailed formulation. This design trades a longer concatenated forward pass for denser supervision: more blocks provide loss in one call, and the clean branch can also support the auxiliary AR objective below.

## 4.3 AR Loss Guidance

While our one-pass parallel recipe enables efficient Block-Diffusion training, the diffusion loss is only applied to logits on the noised (active) blocks; logits on the clean-context branch of the concatenated sequence mainly serve as conditioning signals. Meanwhile, our adaptation follows a path from Block-Diffusion with b=1 (i.e., AR at the level of attention and generation order) to a target block size, and we would like this path to remain anchored to the AR behavior rather than drifting too far away. To this end, we introduce an auxiliary AR objective as a lightweight constraint, which is naturally attached to the clean-context branch because it already follows strictly causal self-attention. This turns otherwise unused context predictions into supervised next-token targets, improving token utilization without changing diffusion-side conditioning.

Let $\mathcal { C } ^ { - }$ index clean-context positions with a valid successor token, $x _ { i }$ be the ground-truth token at position $i ,$ and $\mathbf { M } _ { \mathrm { C C } }$ denote the context-causal mask; we attach a standard LM head and define an autoregressive objective over the context as

$$
\mathcal { L } _ { \operatorname { A R } } ( \theta ) = \mathbb { E } \Bigg [ - \sum _ { i \in \mathcal { C } ^ { - } } \operatorname { l o g } p _ { \theta } \negthinspace ( x _ { i + 1 } \mid x _ { \leq i } ; \thinspace \mathbf { M } _ { \operatorname { C C } } \big ) \Bigg ] .\tag{1}
$$

Let $\mathcal { L } _ { \mathrm { M D M } } ( \theta )$ be the masked/block-diffusion denoising loss computed on the noised view under $\mathbf { M } _ { \mathrm { a l l } }$ (as in Eq. (5)); we then train with an affine combination controlled by $\lambda   \geq   0 ;$

$$
\mathcal { L } _ { \operatorname { t o t a l } } ( \theta ) = \mathcal { L } _ { \operatorname { M D M } } ( \theta ) + \lambda \operatorname { \mathcal { L } _ { A R } } ( \theta ) .\tag{2}
$$

![](images/page_6_image_2.jpg)

Figure 5: Gradual block growth. The curriculum starts from b=1 and increases the active block size until reaching the target $b _ { \mathrm { m a x } } .$

In practice, we set $\lambda = 0 . 5$ so that the number of tokens participating in the MDM and AR losses is kept at a comparable scale throughout adaptation (see Appendix B for a sensitivity study on λ). Overall, $\mathcal { L } _ { \mathrm { A R } }$ provides a simple guidance signal along the AR→Block-Diffusion path and reuses logits already produced by the clean-context branch in our parallel training formulation.

## 4.4 Gradual Block Growth

After determining the attention path and guidance objective, we make adaptation smoother by growing the generation block size (Figure 5). Since AR corresponds to Block-Diffusion with b=1 at the level of attention and generation order, the curriculum starts from single-token blocks and ends at the target block size. The model therefore moves gradually from next-token prediction toward next-block refinement. This monotonic growth retains left-to-right causality while progressively introducing intra-block bidirectionality, narrowing the procedural gap and easing optimization.

Starting from block size b=1 (AR), we grow b by integer powers of a base r until capped at $b _ { \mathrm { m a x } } ;$ we use $r { = } 2$ in all experiments and give the exact schedule in Appendix A. This curriculum aligns early optimization with the AR inductive bias, then gradually unlocks intra-block bidirectionality and parallel supervision. At every plateau, training and inference use the same context-causal mask family.

## 5 Experiments

This section evaluates whether the proposed adaptation path improves over direct fine-tuning and random attention-mask annealing. We test our method on off-the-shelf model weights of different sizes, including Qwen3-4B-Base, Qwen3-8B-Base [32], and openPangu-Embedded-7B [4].

**Experiment setup.** For all adaptation comparisons, we use sequence length ℓ=8k and global batch size B=1024; the learning rate is 1e−5 with the Adam optimizer. Each run is trained for 4000 iterations, consuming approximately 30B tokens. The gradual-growth phase is completed by iteration 2500, after which training continues at the target block size. For the Qwen3 series, we use the FineWeb-100B [22] dataset. For openPangu, we use a large, high-quality 700B-token internal dataset.

**Comparison with existing baselines.** Building on the logit shift introduced in DiffuLLaMA [8], we compare against two adaptation baselines. “Annealed Attention Mask” [8] randomly grows the autoregressive causal attention mask toward the target diffusion attention mask. Because our training uses structured masks, we instantiate this baseline as random interpolation between the structured masks for b=1 and b=32. Since $\mathbf { M } _ { \mathrm { B D } }$ and $\mathbf { M } _ { \mathrm { O B C } }$ are coupled, we chain their randomness so each token does not attend to the same position twice. “Plain fine-tuning” directly trains with the target attention mask.

Table 2: Adaptation comparison. Ours achieves the highest average among adapted diffusion models for each source checkpoint; component ablations are shown for openPangu-7B. \* denotes base Qwen3 checkpoints re-evaluated with the same lm\_eval harness for consistency; boldface marks the best adapted DLM in each group.

| Method | GSM8K | MATH | HumanEval | MBPP | Avg |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B-Base |  |  |  |  |  |
| Source AR* | 85.22 | 46.92 | 31.70 | 67.80 | 57.91 |
| Annealed Attention Mask [8] | 76.57 | 28.66 | 25.61 | 59.40 | 47.56 |
| Plain fine-tuning | 72.18 | 24.84 | 31.10 | 56.80 | 46.23 |
| Ours | 79.83 | 32.26 | 27.44 | 61.60 | 50.28 |
| Qwen3-8B-Base |  |  |  |  |  |
| Source AR* | 85.80 | 53.00 | 32.30 | 69.40 | 60.12 |
| Annealed Attention Mask [8] | 80.67 | 25.76 | 39.02 | 49.80 | 48.81 |
| Plain fine-tuning | 78.32 | 24.22 | 42.68 | 58.20 | 50.85 |
| Ours | 82.26 | 34.68 | 31.71 | 64.40 | 53.26 |
| openPangu-7B |  |  |  |  |  |
| Source AR | 75.80 | 41.50 | 47.00 | 52.20 | 54.13 |
| Annealed Attention Mask [8] | 70.05 | 35.46 | 26.83 | 45.00 | 44.34 |
| Plain fine-tuning | 72.63 | 36.14 | 39.63 | 47.40 | 48.95 |
| + Gradual Growth | 76.27 | 37.50 | 40.85 | 46.40 | 50.26 |
| + AR loss | 75.13 | 43.30 | 40.24 | 53.20 | 52.97 |
| + AR loss &amp; Gradual Growth (Ours) | 76.57 | 44.06 | 44.51 | 54.60 | 54.94 |

As shown in Table 2, our method achieves the highest average score among the adapted diffusion models for each source checkpoint. On openPangu-7B, our adapted Block-Diffusion model preserves the source AR checkpoint’s overall capability and slightly improves the average score from 54.13 to 54.94, with gains on GSM8K, MATH, and MBPP. On Qwen3-4B-Base and Qwen3-8B-Base, although the 4000-step adaptations on the public FineWeb-100B corpus remain below the extensively pretrained source AR checkpoints (see Appendix B for a matched continued-AR control on the same corpus), our method retains substantially more capability than random mask annealing or direct target-mask fine-tuning under this budget.

**Contribution of adaptation.** In Table 2, we ablate gradual block-size growth and the auxiliary AR loss on top of the plain fine-tuning baseline on openPangu-7B. Adding gradual block-size growth alone improves the average score from 48.95 to 50.26 (+1.31), while adding auxiliary AR loss alone lifts the average to 52.97 (+4.02), with the largest gains on MATH and MBPP. Combining both components further raises the average to 54.94, indicating that a smoother progression from next-token to next-block generation and AR-guided supervision provide complementary benefits, especially for coding and multi-step reasoning benchmarks.

## 6 NBDiff-7B

We further test whether the adaptation method scales to a stronger 7B-class DLM. Starting from the openPangu-Embedded-7B [4] base checkpoint, we adapt it into a diffusion language model using the training data associated with that release. The resulting model is NBDIFF-7B.

## 6.1 Setup

**Training.** We adapt openPangu-Embedded-7B in three stages. The 8K stage trains for 84,000 iterations with global batch size B=1024, processing about 700B tokens and producing an intermediate checkpoint. The 32K extension trains with B=128 for 23,800 iterations (about 100B tokens), yielding NBDIFF-7B-BASE. The final 32K SFT stage uses 10B tokens for 10 epochs (about 17,000 iterations), yielding NBDIFF-7B-INSTRUCT. We sample diffusion time uniformly, match train/inference mask families at each curriculum plateau, and otherwise follow the openPangu-Embedded-7B default optimizer/system configuration.

**Inference.** We follow Fast-DLLM-v2 [30]: generation proceeds left-to-right by b=32 blocks, with bidirectional refinement inside the active block. We use the standard configuration for general benchmarks, greedy decoding for math, and p=0.9, T=1 for code. Large-scale numbers are singlerun descriptive comparisons; we additionally report decoding throughput comparisons against the source AR model in Appendix B.

Table 3: NBDIFF-7B-INSTRUCT versus instruction-tuned DLMs. Avg is the unweighted mean over listed benchmarks; \* denotes a non-official replication.

|  | LLaDA-MoE | LLaDA2.0-mini | Dream-v0 | SDAR | Ours-7B |
| --- | --- | --- | --- | --- | --- |
| Benchmark | 7B-A1B | preview 16BA1B | Instruct-7B | 8B | Instruct |
| General |  |  |  |  |  |
| MMLU | 67.2 | 72.5 | 67.0 | 78.6 | 82.9 |
| MMLU-Pro | 44.6 | 49.2 | 43.3 | 56.9 | 71.9 |
| CMMLU | 64.3 | 67.5 | 58.8 | 75.7 | 79.8 |
| CEval | 63.9 | 66.5 | 58.0 | 72.7* | 72.5 |
| IFEval | 59.3 | 62.5 | 62.5 | 61.4 | 60.8 |
| Math |  |  |  |  |  |
| GSM8K | 82.4 | 89.0 | 81.0 | 91.3 | 91.0 |
| MATH | 58.7 | 73.5 | 39.2 | 78.6 | 84.0 |
| Coding |  |  |  |  |  |
| MBPP | 70.0 | 77.8 | 58.8 | 72.0 | 87.6 |
| HumanEval | 61.6 | 80.5 | 55.5 | 78.7 | 89.0 |
| Avg | 63.6 | 71.0 | 58.2 | 74.0 | 79.9 |

## 6.2 Evaluation

We evaluate general capabilities on MMLU [11], MMLU-Pro [29], CEVAL [12], CMMLU [16], and IFEval [37]; math on GSM8K [7] and MATH [15]; and code on MBPP [3] and HumanEval [5]. Entries are percentages and Avg is the unweighted mean. Unless marked with \*, baseline numbers are taken from cited reports; prompt templates, evaluation harnesses, and decoding settings may differ across reports.

NBDIFF-7B-INSTRUCT achieves the highest macro average (79.9) among the compared instructiontuned diffusion baselines (Table 3), while NBDIFF-7B-BASE shows the same pattern in Appendix B. It leads on MMLU, MMLU-Pro, CMMLU, MATH, MBPP, and HumanEval; ranks second on CEval and GSM8K; and remains competitive on IFEval. These results indicate that the adapted diffusion model retains broad capability from its AR initialization and benefits from instruction tuning.

## 7 Limitations and Broader Impact

**Limitations.** Claims are bounded by the evaluated model families, datasets, and budget. We report single-run 7B results, restrict the highest-average claim to the compared diffusion baselines in Tables 3 and 4, do not include dedicated long-context retrieval benchmarks, and use some internal scaled-training data. Cross-paper results may also differ in prompts, evaluation harnesses, and decoding settings.

**Broader impact.** The method lowers the cost of converting strong AR checkpoints into diffusion LLMs, but the resulting generators can still be misused for harmful or deceptive text and inherit fairness, privacy, and factuality issues from source models and data. Releases should include usage documentation, model cards, license notes, and safety guidance.

## 8 Conclusion

We present an AR-to-Block-Diffusion adaptation framework that keeps committed context causal, trains all blocks in parallel with auxiliary AR guidance, and grows the active block size from b=1 to the target. Scaling this recipe yields NBDIFF-7B, which achieves the strongest average performance among the compared diffusion LLM baselines on general, math, and code benchmarks. The results suggest that structured AR-to-DLM adaptation is a practical alternative to training diffusion LLMs from scratch when strong AR checkpoints are available.

## Acknowledgement

This work is supported by the National Natural Science Foundation of China under grant No. 62276007. This work is funded by Peking University-BHP Carbon and Climate Wei-Ming PhD Scholars Program (Program Name: Research on Low-Carbon and Energy-Efficient Large Model Architectures; Program Number: WM202505). We are very grateful to Yulong Li, Xuechun Wang, Renjie Jiang, Chen Chen and Hang Zhou for their generous help.

## References

[1] Marianne Arriola, Aaron Gokaslan, Justin T. Chiu, Zhihan Yang, Zhixuan Qi, Jiaqi Han, Subham Sekhar Sahoo, and Volodymyr Kuleshov. Block diffusion: Interpolating between autoregressive and diffusion language models. In ICLR, 2025. URL [https://arxiv.org/abs/2503.09573](https://arxiv.org/abs/2503.09573).

[2] Jacob Austin, Daniel D. Johnson, Jonathan Ho, Daniel Tarlow, and Rianne van den Berg. Structured denoising diffusion models in discrete state-spaces. In NeurIPS, 2021. URL [https://arxiv.org/abs/2107.03006](https://arxiv.org/abs/2107.03006).

[3] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. arXiv preprint arXiv:2108.07732, 2021.

[4] Hanting Chen, Yasheng Wang, Kai Han, Dong Li, Lin Li, Zhenni Bi, Jinpeng Li, Haoyu Wang, Fei Mi, Mingjian Zhu, Bin Wang, Kaikai Song, Yifei Fu, Xu He, Yu Luo, Chong Zhu, Quan He, Xueyu Wu, Wei He, Hailin Hu, Yehui Tang, Dacheng Tao, Xinghao Chen, and Yunhe Wang. Pangu embedded: An efficient dual-system llm reasoner with metacognition, 2025. URL [https://arxiv.org/abs/2505.22375](https://arxiv.org/abs/2505.22375).

[5] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code. 2021.

[6] Shuang Cheng, Yihan Bian, Dawei Liu, Yuhua Jiang, Yihao Liu, Linfeng Zhang, Wenhai Wang, Qipeng Guo, Kai Chen, Biqing Qi, and Bowen Zhou. Sdar: A synergistic diffusion–autoregression paradigm for scalable sequence generation. arXiv preprint arXiv:2510.06303, 2025. URL [https://arxiv.org/abs/2510.06303](https://arxiv.org/abs/2510.06303).

[7] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.

[8] Shansan Gong, Shivam Agarwal, Yizhe Zhang, Jiacheng Ye, Lin Zheng, Mukai Li, Chenxin An, Peilin Zhao, Wei Bi, Jiawei Han, Hao Peng, and Lingpeng Kong. Scaling diffusion language models via adaptation from autoregressive models, 2025. URL [https://arxiv.org/abs/2410.17891](https://arxiv.org/abs/2410.17891).

[9] Shansan Gong, Ruixiang Zhang, Huangjie Zheng, Jiatao Gu, Navdeep Jaitly, Lingpeng Kong, and Yizhe Zhang. Diffucoder: Understanding and improving masked diffusion models for code generation, 2025. URL [https://arxiv.org/abs/2506.20639](https://arxiv.org/abs/2506.20639).

[10] Xiaochuang Han, Sachin Kumar, and Yulia Tsvetkov. Ssd-lm: Semi-autoregressive simplex-based diffusion language model for text generation and modular control, 2023. URL [https://arxiv.org/abs/2210.17432](https://arxiv.org/abs/2210.17432).

[11] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. Proceedings of the International Conference on Learning Representations (ICLR), 2021.

[12] Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang, Tangjun Su, Junteng Liu, Chuancheng Lv, Yikai Zhang, Jiayi Lei, Yao Fu, Maosong Sun, and Junxian He. C-eval: A multi-level multi-discipline chinese evaluation suite for foundation models, 2023. URL [https://arxiv.org/abs/2305.08322](https://arxiv.org/abs/2305.08322).

[13] Xiangqi Jin, Yuxuan Wang, Yifeng Gao, Zichen Wen, Biqing Qi, Dongrui Liu, and Linfeng Zhang. Thinking inside the mask: In-place prompting in diffusion llms, 2025. URL [https://arxiv.org/abs/2508.10736](https://arxiv.org/abs/2508.10736).

[14] Jaeyeon Kim, Kulin Shah, Vasilis Kontonis, Sham Kakade, and Sitan Chen. Train for the worst, plan for the best: Understanding token ordering in masked diffusions, 2025. URL [https://arxiv.org/abs/2502.06768](https://arxiv.org/abs/2502.06768).

[15] Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models, 2022. URL [https://arxiv.org/abs/2206.14858](https://arxiv.org/abs/2206.14858).

[16] Haonan Li, Yixuan Zhang, Fajri Koto, Yifei Yang, Hai Zhao, Yeyun Gong, Nan Duan, and Timothy Baldwin. Cmmlu: Measuring massive multitask language understanding in chinese, 2023.

[17] Xiang Lisa Li, John Thickstun, Ishaan Gulrajani, Percy Liang, and Tatsunori B. Hashimoto. Diffusion-lm improves controllable text generation. In NeurIPS, 2022. URL [https://arxiv.org/abs/2205.14217](https://arxiv.org/abs/2205.14217).

[18] Zhiyuan Liu, Yicun Yang, Yaojie Zhang, Junjie Chen, Chang Zou, Qingyuan Wei, Shaobo Wang, and Linfeng Zhang. dllm-cache: Accelerating diffusion large language models with adaptive caching. arXiv preprint arXiv:2506.06295, 2025.

[19] Xinyin Ma, Runpeng Yu, Gongfan Fang, and Xinchao Wang. dkv-cache: The cache for diffusion language models. arXiv preprint arXiv:2505.15781, 2025.

[20] Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, and Chongxuan Li. Large language diffusion models. arXiv preprint arXiv:2502.09992, 2025. URL [https://arxiv.org/abs/2502.09992](https://arxiv.org/abs/2502.09992).

[21] Jingyang Ou, Shen Nie, Kaiwen Xue, Fengqi Zhu, Jiacheng Sun, Zhenguo Li, and Chongxuan Li. Your absorbing discrete diffusion secretly models the conditional distributions of clean data. arXiv preprint arXiv:2406.03736, 2024. URL [https://arxiv.org/abs/2406.03736](https://arxiv.org/abs/2406.03736).

[22] Guilherme Penedo, Hynek Kydlícek, Loubna Ben allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, ˇ Leandro Von Werra, and Thomas Wolf. The fineweb datasets: Decanting the web for the finest text data at scale, 2024. URL [https://arxiv.org/abs/2406.17557](https://arxiv.org/abs/2406.17557).

[23] Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T Chiu, Alexander Rush, and Volodymyr Kuleshov. Simple and effective masked diffusion language models, 2024. URL [https://arxiv.org/abs/2406.07524](https://arxiv.org/abs/2406.07524).

[24] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V Le, Ed H Chi, Denny Zhou, and Jason Wei. Challenging big-bench tasks and whether chain-of-thought can solve them. arXiv preprint arXiv:2210.09261, 2022.

[25] Xiaohang Tang, Rares Dolga, Sangwoong Yoon, and Ilija Bogunovic. wd1: Weighted policy optimization for reasoning in diffusion language models, 2025. URL [https://arxiv.org/abs/2507.08838](https://arxiv.org/abs/2507.08838).

[26] Guanghan Wang, Yair Schiff, Subham Sekhar Sahoo, and Volodymyr Kuleshov. Remasking discrete diffusion models with inference-time scaling, 2025. URL [https://arxiv.org/abs/2503.00307](https://arxiv.org/abs/2503.00307).

[27] Guanghan Wang, Yair Schiff, Gilad Turok, and Volodymyr Kuleshov. d2: Improved techniques for training reasoning diffusion language models, 2025. URL [https://arxiv.org/abs/2509.21474](https://arxiv.org/abs/2509.21474).

[28] Xu Wang, Chenkai Xu, Yijie Jin, Jiachun Jin, Hao Zhang, and Zhijie Deng. Diffusion llms can do fasterthan-ar inference via discrete diffusion forcing, 2025. URL [https://arxiv.org/abs/2508.09192](https://arxiv.org/abs/2508.09192).

[29] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. arXiv preprint arXiv:2406.01574, 2024.

[30] Chengyue Wu, Hao Zhang, Shuchen Xue, Shizhe Diao, Yonggan Fu, Zhijian Liu, Pavlo Molchanov, Ping Luo, Song Han, and Enze Xie. Fast-dllm v2: Efficient block-diffusion large language model. arXiv preprint arXiv:2509.26328, 2025. URL [https://arxiv.org/abs/2509.26328](https://arxiv.org/abs/2509.26328).

[31] Chengyue Wu, Hao Zhang, Shuchen Xue, Zhijian Liu, Shizhe Diao, Ligeng Zhu, Ping Luo, Song Han, and Enze Xie. Fast-dllm: Training-free acceleration of diffusion llm by enabling kv cache and parallel decoding, 2025. URL [https://arxiv.org/abs/2505.22618](https://arxiv.org/abs/2505.22618).

[32] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. URL [https://arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388).

[33] Jiacheng Ye, Shansan Gong, Liheng Chen, Lin Zheng, Jiahui Gao, Han Shi, Chuan Wu, Xin Jiang, Zhenguo Li, Wei Bi, and Lingpeng Kong. Diffusion of thoughts: Chain-of-thought reasoning in diffusion language models, 2024. URL [https://arxiv.org/abs/2402.07754](https://arxiv.org/abs/2402.07754).

[34] Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, and Lingpeng Kong. Dream 7b: Diffusion large language models, 2025. URL [https://arxiv.org/abs/2508.15487](https://arxiv.org/abs/2508.15487).

[35] Zebin You, Shen Nie, Xiaolu Zhang, Jun Hu, Jun Zhou, Zhiwu Lu, Ji-Rong Wen, and Chongxuan Li. Llada-v: Large language diffusion models with visual instruction tuning. arXiv preprint arXiv:2505.16933, 2025. URL [https://arxiv.org/abs/2505.16933](https://arxiv.org/abs/2505.16933).

[36] Siyan Zhao, Devaansh Gupta, Qinqing Zheng, and Aditya Grover. d1: Scaling reasoning in diffusion large language models via reinforcement learning, 2025. URL [https://arxiv.org/abs/2504.12216](https://arxiv.org/abs/2504.12216).

[37] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911, 2023.

## A Methodology Details

**Reproducibility details.** Unless otherwise stated, all adaptation experiments use target block size $b _ { \mathrm { m a x } } { = } 3 2 ,$ auxiliary-loss weight $\lambda {=} 0.5,$ uniform diffusion-time sampling, and the tokenizer and architecture of the source AR checkpoint. We report single-run results with fixed training and evaluation seeds. The released configuration will specify the source checkpoint revision, tokenizer revision, optimizer betas, epsilon, weight decay, gradient clipping, numerical precision, hardware type/count, and evaluation commands.

**Block-growth schedule.** Let s be the global training step, ∆ the interval between growth events, s0 an optional warmup, $b _ { 0 } { = } 1$ , and $b _ { \mathrm { m a x } }$ the inference target. We grow the active block size as

$$
b ( s ) \; = \; \operatorname* { m i n } \Bigl \{ \: b _ { \operatorname* { m a x } } , \; b _ { 0 } \cdot r ^ { \left\lfloor \frac { \operatorname* { m a x } ( 0 , \; s - s _ { 0 } ) } { \Delta } \right\rfloor } \Bigr \} .\tag{3}
$$

This holds b constant on plateaus $\left[ s _ { 0 } + k \Delta , \; s _ { 0 } + ( k { + } 1 ) \Delta \right)$ and multiplies it by r at growth events until capped by $b _ { \mathrm { m a x } }$

**Attention mask for parallel training.** The naive block-diffusion recipe is data-inefficient: random cropping wastes the remaining tokens of each sequence, and only a small subset of masked tokens inside the last block contributes to the loss. Unlike AR pretraining–where every token can supervise next-token prediction–switching to next-block prediction sharply reduces token utilization. We therefore restructure training so that all blocks provide learning signal in a single forward pass.

We seek to model all blockwise conditionals in parallel using a single transformer call. Instead of invoking the denoiser B times, we concatenate a noised view $x _ { t }$ (partitioned into blocks) with the clean sequence x:

$$
x _ { \operatorname { a l l } } \; = \; x _ { t } \oplus x \quad ( \operatorname { l e n g t h } 2 L ) .
$$

A structured attention mask $\mathbf { M } _ { \mathrm { a l l } } \in \{ 0 , 1 \} ^ { 2 L \times 2 L }$ updates all token representations in one shot:

$$
\mathbf { M } _ { \operatorname { a l l } } = \left[ \begin{matrix} { \mathbf { M } _ { \operatorname { B D } } } & { \mathbf { M } _ { \operatorname { O B C } } } \\ { \mathbf { 0 } } & { \mathbf { M } _ { \operatorname { C C } } } \\ \end{matrix} \right] .\tag{4}
$$

Within the noised view $x _ { t } .$ , attention is restricted to be block-wise (block-diagonal):

$$
[ \mathbf { M } _ { \mathrm { B D } } ] _ { i j } =  \begin{cases} { 1 , } & { i \; \mathrm { a n d } \; j \; \mathrm { a r e } \; \mathrm { i n } \; \mathrm { t h e \; s a m e \; b l o c k } , } \\ { 0 , } & { \mathrm { o t h e r w i s e } . } \end{cases}
$$

From noised tokens to the clean context, we allow only earlier clean blocks as conditioning (offset block-causal):

$$
[ \mathbf { M } _ { \mathrm { O B C } } ] _ { i j } = \left\{ \begin{aligned} { 1 , \quad } & { { } \mathrm { c l e a n \; p o s i t i o n \; } j \; \mathrm { l i e s \; i n \; a \; b l o c k } , } \\ { } & { { } \mathrm { s t r i c t l y \; b e f o r e \; t h e \; b l o c k \; o f \; } i , } \\ { 0 , \quad } & { { } \mathrm { o t h e r w i s e } . } \end{aligned} \right.
$$

Inside the clean context, we keep strict left-to-right causality (context-causal):

$$
[ \mathbf { M } _ { \mathrm { C C } } ] _ { i j } = \left\{ \begin{matrix} { 1 , } & { j \leq i , } \\ { 0 , } & { j > i . } \end{matrix} \right.
$$

The lower-left tile is zero so the clean context never reads from the noised view, matching inference-time semantics.

Let B index all blocks and $\mathcal { M } _ { t }$ be the step-dependent visibility inside the noised view. Under Eq. (4), one forward pass supplies gradients for all masked tokens across all blocks:

$$
\begin{aligned} { \mathcal { L } _ { \operatorname { p a r a l l e l } } ( \theta ) = \mathbb { E } } & { { } \Biggl [ - \sum _ { B \in \mathcal { B } } \sum _ { i \in B : \: \mathcal { M } _ { t } ( i ) = 0 } } \\ { } & { { } \operatorname { l o g } p _ { \theta } \bigl ( x _ { i } \mid x _ { t } , x ; \: \mathbf { M } _ { \operatorname { a l l } } \bigr ) \bigr ] \: . } \\ \end{aligned}\tag{5}
$$

Processing $x _ { t }$ and x jointly amortizes KV-cache construction and maximizes per-step token utilization. Figure 4 illustrates the mask for $\dot { L { = } 1 6 }$ and block size $$b { = } 4 ;$$ the main experiments use $\scriptstyle { \left[ b = 3 2 \right. }$

## B Other Experiments

**NBDiff-7B-Base.** We also measure the performance of NBDIFF-7B-BASE. Table 4 compares NBDIFF-7B-BASE against strong 7B diffusion baselines. Beyond the main benchmarks, we include BBH (BIG-Bench Hard) [24], a curated set of difficult tasks targeting abstraction, compositionality, and complex reasoning. Overall,

NBDIFF-7B-BASE attains the highest macro average in this comparison, surpassing Dream-v0-Base-7B and both LLaDA bases. On general knowledge, it leads on MMLU (70.1), MMLU-Pro (59.1), CMMLU (77.3), CEval (73.0), and BBH (77.3). In math, NBDIFF-7B-BASE ranks first on both GSM8K (78.8) and MATH (46.0), indicating strong multi-step and competition-style reasoning. In coding, it is runner-up, behind Dream-v0 [34] but ahead of the LLaDA [20] baselines. Taken together, these results show that an adapted diffusion-style LLM can be competitive across diverse evaluations, with particularly clear gains on harder general-reasoning and Chinese benchmarks.

Table 4: NBDIFF-7B-BASE versus base DLMs. Avg is the unweighted mean over listed benchmarks; NBDIFF-7B-BASE has the highest macro average in this comparison.

|  | LLaDA-8B | LLaDA-MoE-7B | Dream-v0 | Ours-7B |
| --- | --- | --- | --- | --- |
| Benchmark | Base | A1B-Base | Base-7B | Base |
| General |  |  |  |  |
| MMLU | 65.9 | 64.6 | 69.5 | 70.1 |
| MMLU-Pro | 41.8 | 39.2 | 48.2 | 59.1 |
| CMMLU | 69.9 | 65.7 | 60.9 | 77.3 |
| CEval | 70.5 | 65.6 | 59.2 | 73.0 |
| BBH | 49.8 | 52.7 | 57.9 | 77.3 |
| Math |  |  |  |  |
| GSM8K | 70.7 | 66.4 | 77.8 | 78.8 |
| MATH | 27.3 | 36.1 | 39.6 | 46.0 |
| Coding |  |  |  |  |
| MBPP | 38.2 | 52.4 | 56.2 | 55.8 |
| HumanEval | 33.5 | 45.7 | 57.9 | 50.0 |
| Avg | 52.0 | 54.3 | 58.6 | 65.3 |

Table 5: Base versus SFT AR initialization. SFT initialization improves HumanEval and the macro average, while base initialization is stronger on GSM8K, MATH, and MBPP.

| Scheme | GSM8K MATH HumanEval MBPP Avg |  |  |  |
| --- | --- | --- | --- | --- |
| Qwen3-8B-Base | 82.26 | 34.68 | 31.71 | 64.4053.26 |
| Qwen3-8B | 81.05 | 32.24 | 42.68 | 61.6054.39 |

**Base vs. SFT AR weight initialization.** We attempted adapting both a pretrained base AR checkpoint and an instruction-tuned (SFT) checkpoint into our DLM, with the comparison summarized in Table 5. The SFT-initialized model has a slightly higher average (54.39 vs. 53.26), driven mainly by HumanEval, while the base-initialized model performs slightly better on GSM8K, MATH, and MBPP. We hypothesize two causes. First, objective alignment may matter: the base model is trained purely on next-token prediction, which better complements our masked-diffusion objective and auxiliary AR loss, whereas SFT shifts the likelihood landscape toward instruction formats and response conventions. Second, format priors introduced by SFT, such as headings, disclaimers, and verbosity, may be helpful for chat but can become spurious targets during diffusion adaptation.

Table 6: Same-data continued AR control on Qwen3-8B-Base. Both continued runs are trained on FineWeb-100B for 4000 steps under identical optimizer settings.

| Backbone Variant | GSM8K | MATH | HumanEval | MBPP | Avg |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B-Base Source AR* | 85.80 | 53.00 | 32.30 | 69.40 | 60.12 |
| Qwen3-8B-Base Continued AR | 81.10 | 38.30 | 18.30 | 65.60 | 50.83 |
| Qwen3-8B-Base Adapted BlockDiff (Ours) | 82.26 | 34.68 | 31.71 | 64.40 | 53.26 |

**Same-data continued AR control.** Because Qwen3-8B-Base was pretrained on a large-scale proprietary mixture whereas our adaptation in Table 2 uses the public FineWeb-100B corpus for 4000 steps, we include a matched autoregressive continuation control to isolate the effect of the adaptation corpus and training budget (Table 6). Specifically, we continually pretrain the same Qwen3-8B-Base checkpoint with the standard nexttoken AR objective using the exact same FineWeb-100B data, 4000-step budget, optimizer configuration, and evaluation protocol. Both continued models remain below the original Source AR checkpoint, reflecting the limited 4000-step budget and the distribution shift toward FineWeb-100B. Importantly, our adapted Block-Diffusion model achieves a higher macro average than Continued AR (53.26 vs. 50.83), demonstrating that its performance is not merely an artifact of additional exposure to FineWeb-100B and that our transition recipe effectively preserves source capabilities while unlocking parallel block decoding.

Table 7: Downstream quality and inference throughput versus source AR. NBDIFF-7B-BASE uses confidence-threshold sampling (CT=0.92, block size b=32, small-block size 1, 512-token generation cap) and achieves a 2.04× decoding speedup over greedy AR decoding on openPangu-7B.

| Sampler | GSM8K | MATH | HumanEval | MBPP | Avg | Output tok/s/GPU |
| --- | --- | --- | --- | --- | --- | --- |
| Source AR (greedy) | 75.80 | 41.50 | 47.00 | 52.20 | 54.13 | 56.94 |
| NBDiff-7B-Base (CT=0.92) | 77.56 | 46.56 | 60.37 | 49.60 | 58.52 | 116.31 |

**Inference efficiency versus source AR.** To evaluate whether Block-Diffusion adaptation delivers practical inference acceleration alongside capability preservation, we compare NBDIFF-7B-BASE against its openPangu-7B source AR checkpoint in both downstream accuracy and decoding throughput (Table 7). We evaluate NBDIFF-7B-BASE using a standard confidence-threshold sampler with threshold CT=0.92, block size b=32, small-block size 1, and a 512-token generation cap, and compare it against greedy decoding of the source AR model. Under this operating point, NBDIFF-7B-BASE improves the four-benchmark average from 54.13 to 58.52 while reaching 116.31 output tokens/s/GPU compared with 56.94 tokens/s/GPU for greedy AR decoding, yielding a 2.04× wall-clock throughput speedup.

Table 8: Inference block-size quality–efficiency trade-off. Evaluated on NBDIFF-7B-BASE with fixed confidence threshold CT=0.98 across varying inference block sizes b.

| Block Size b | GSM8K | MATH | HumanEval | MBPP | Avg | Output tok/s/GPU |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 79.91 | 46.90 | 57.32 | 49.80 | 58.48 | 84.39 |
| 16 | 79.08 | 47.46 | 59.15 | 49.60 | 58.82 | 90.33 |
| 32 | 77.63 | 46.82 | 59.76 | 49.60 | 58.45 | 93.08 |
| 64 | 78.92 | 47.42 | 59.15 | 49.00 | 58.62 | 87.65 |
| 128 | 80.44 | 47.72 | 60.37 | 50.20 | 59.68 | 57.94 |

**Inference block-size quality–efficiency trade-off.** To motivate our default target block size of b=32, we evaluate the existing NBDIFF-7B-BASE checkpoint under fixed confidence-threshold decoding (CT=0.98) while varying the inference block size b ∈ {8, 16, 32, 64, 128} (Table 8). The resulting throughput exhibits a non-monotonic profile governed by two competing factors. When the block size is small (b=8, 16), the decoder has fewer candidate positions that can be selected and committed in parallel at each refinement step, mildly constraining parallel decoding throughput. Conversely, when the block size is very large (b=64, 128), the KV states of already resolved tokens inside the active block cannot yet be frozen into the committed prefix cache, so iterative refinement repeatedly recomputes a much longer active block. Block size b=32 achieves the highest throughput (93.08 output tokens/s/GPU) while maintaining competitive accuracy across benchmarks, providing the best balance between parallel decoding flexibility and KV-cache reuse efficiency.

Table 9: Sensitivity to the auxiliary AR-loss weight λ. Matched 2000-step adaptation pilot varying λ in $\mathcal { L } _ { \mathrm { t o t a l } } = \mathcal { L } _ { \mathrm { M D M } } + \lambda \mathcal { L } _ { \mathrm { A R } }$

| λ | GSM8K | MATH | HumanEval | MBPP | Avg |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 71.19 | 36.76 | 28.05 | 40.60 | 44.15 |
| 0.5 | 73.31 | 40.96 | 34.15 | 41.00 | 47.36 |
| 1.0 | 72.33 | 41.54 | 32.93 | 43.20 | 47.50 |
| 2.0 | 72.93 | 41.80 | 24.39 | 41.40 | 45.13 |

**Sensitivity to the auxiliary AR-loss weight** λ. Table 9 reports a matched 2000-step sensitivity pilot over the auxiliary AR weight $\lambda \in \{ 0 . 0 , 0 . 5 , 1 . 0 , \bar { 2 } . 0 \}$ in Eq. (2). Introducing moderate AR guidance $\stackrel{\frown}{(\lambda = 0.5}$ and λ=1.0) yields similar overall averages (47.36 and 47.50) and substantially outperforms the unguided baseline λ=0.0 (44.15) across all four benchmarks. Increasing the weight further to λ=2.0 over-constrains optimization toward the clean AR branch and degrades coding accuracy on HumanEval (24.39, average 45.13). We therefore use λ=0.5 in our main adaptation experiments as a balanced default.

Table 10: Decoding-order distance from left-to-right AR generation on GSM8K. Lower mean Levenshtein distance indicates closer alignment with causal left-to-right token commitment.

| Method | Mean Levenshtein Distance ↓ |
| --- | --- |
| Block-Causal | 14.42 |
| Context-Causal | 8.43 |

**Direct evidence for Context-Causal attention via decoding order.** To test whether Context-Causal attention preserves a stronger left-to-right inductive bias from the source AR model without degenerating into strictly sequential decoding, we analyze token commitment trajectories on GSM8K using the same confidencebased sampler for both Block-Causal and Context-Causal models (Table 10). For each generated block, we record the order in which token positions are committed and compute its Levenshtein distance from the strictly left-to-right position sequence (1, 2, . . . , b) used by AR decoding. Context-Causal reduces the mean Levenshtein distance from 14.42 (Block-Causal) to 8.43, providing direct empirical evidence that its decoding dynamics remain closer to the source AR inductive bias. At the same time, the distance remains well above zero, confirming that Context-Causal does not hard-code left-to-right decoding and still commits high-confidence tokens non-autoregressively within the active block.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and Sec. 1 state the adaptation pathway, context-causal mechanism, parallel training, gradual block growth, and NBDIFF-7B claims. These claims are supported by the method description in Sec. 4, the experiments in Sec. 5 and Sec. 6, and additional results in Appendix B.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: Sec. 7 discusses limitations including the evaluated model families, fixed target block size, possible sensitivity to architectures/tokenizers/masking schedules/samplers, single-run large-scale evaluations, baseline comparability, and internal-data reproducibility constraints.

Guidelines:

• The answer [N/A] means that the paper has no limitation while the answer [No] means that the paper has limitations, but those are not discussed in the paper.

• The authors are encouraged to create a separate “Limitations” section in their paper.

• The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

• The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

• The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

• If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

• While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [N/A]

Justification: The paper presents method definitions, objectives, and mask formulations, but it does not state formal theoretical results as theorems or lemmas requiring proofs.

Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [No]

Justification: The paper reports important setup details in Sec. 5, Sec. 6, and Appendix A, including model families, sequence lengths, batch sizes, learning rate, optimizer, data volumes, masking, and sampling choices. However, exact reproduction is not fully specified because some training data are internal or only described by reference to another release, and exact scripts, commands, environment, and complete evaluation settings are not included in the paper.

Guidelines:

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

Answer: [No]

Justification: The paper states that code and checkpoints will be released upon publication, and public assets such as FineWeb-100B and benchmark datasets are cited. At submission time, however, no anonymized code URL or complete data/preparation instructions are provided, and a large internal dataset limits faithful reproduction of the main results.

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

Justification: Sec. 5 and Sec. 6 specify the source checkpoints, datasets, sequence lengths, batch sizes, learning rate, optimizer, training iterations, token counts, block size, masking strategy, and inference sampling choices used for the reported experiments. The appendix further specifies the parallel-training attention mask and loss formulation.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [No]

Justification: The benchmark tables report point estimates only. Sec. 6 explicitly states that the experiment results are single-run outcomes, and no error bars, confidence intervals, or significance tests are reported.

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

Answer: [No]

Justification: The paper reports sequence lengths, batch sizes, iterations, and token volumes, but it does not specify hardware type, number of workers, memory, wall-clock runtime, or total compute resources for the experiments.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: Based on the manuscript, the work uses existing models, datasets, and public benchmarks for language-model adaptation and evaluation, and it does not involve human-subject experiments or identify any special deviation from the NeurIPS Code of Ethics. The paper does not include information that would indicate non-conformance.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: Sec. 7 discusses positive impacts such as cheaper conversion of AR checkpoints into diffusion LLMs and support for 32K-token contexts. It also discusses negative risks including misuse for harmful or deceptive text and inherited fairness, privacy, and factuality issues, along with releasedocumentation and safety-guidance intentions.

Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [No]

Justification: The paper introduces and evaluates NBDIFF-7B, a generative language model, but it does not describe safeguards, access controls, usage restrictions, safety filters, or other responsible-release measures for the planned release.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [No]

Justification: The paper cites the existing checkpoints, datasets, benchmarks, and related implementations used in the work. It does not explicitly state asset versions, licenses, or terms of use for these assets.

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

Answer: [No]

Justification: The paper introduces NBDIFF-7B and states that code and checkpoints will be released upon publication, but the manuscript does not provide structured asset documentation such as model or code cards, license information, intended-use guidance, or release limitations.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not describe any crowdsourcing experiments or research with human subjects.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing or human-subject research, so IRB approval or equivalent participant-risk disclosure is not applicable.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [Yes]

Justification: The core method adapts off-the-shelf AR LLM checkpoints into diffusion language models, and the paper identifies the source model families in Sec. 5 and Sec. 6. No additional LLM use outside the core model-adaptation methodology is described.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.