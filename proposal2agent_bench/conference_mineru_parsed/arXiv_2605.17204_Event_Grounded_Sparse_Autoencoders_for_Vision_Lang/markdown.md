# Event-Grounded Sparse Autoencoders for Vision-Language-Action Policies

**Xinchen Jin Aditya Chatterjee Pranav Kumar Rohan Paleja** Department of Computer Science, Purdue University West Lafayette, IN 47907 {jin548, chatte59, kumar649, rpaleja}@purdue.edu

## Abstract

Vision-Language-Action (VLA) policies translate language and visual inputs into robot actions, where their hidden representations directly shape closed-loop behavior. However, mechanistic interpretability tools from language and vision-language models do not transfer cleanly to VLAs: outputs are robot actions rather than human-readable tokens, and validating internal changes requires expensive closedloop rollouts. We propose an event-grounded interpretability pipeline that anchors SAE feature analysis to behavioral events rather than text contexts. We extract keyframes from end-effector trajectories and cluster them within each task using visual, robot-state, and temporal cues. The resulting events guide SAE feature ranking, with optional VLM annotations providing descriptions of the events. To our knowledge, our pipeline is among the first to ground SAE-based VLA analysis in closed-loop behavioral events. Across two simulation architectures and a real-robot study, event-grounded ranking yields the strongest causal effects on OpenVLA and transfers to the continuous action chunks of π<sub>0</sub>.5. SAE is a sparse but imperfect intervention basis: usability varies with architecture and intervention site, and aggressive intervention reveals safety and interpretability limits. Overall, event-grounded SAE analysis emerges as a practical starting point for behavioranchored VLA interpretability, motivating future work on SAE analysis beyond end-effector motion, finer-grained closed-loop evaluation, and safe interventions for high-stakes VLA deployments.

## 1 Introduction

Vision-Language-Action (VLA) models map language instructions and visual observations to robot actions and are increasingly deployed in closed-loop physical settings [1, 2, 3]. Because VLA outputs are actions that directly drive robot motion rather than the human-readable tokens emitted by language and vision-language models, hidden representations in a VLA are not only useful for predicting next actions but also directly shape what the robot does next: small internal changes can translate into different closed-loop trajectories, contact events, or failure modes. What these representations encode therefore matters both for interpretability research and for safely deploying VLA policies in the real world [4, 5].

Mechanistic interpretability has matured in language and vision-language models, where intermediate representations can be related to human-readable tokens through tools such as the logit lens or sparse autoencoder (SAE) feature decoding [6, 7]. These methods exploit two properties of language model outputs: (i) candidate features can be named by projecting internal directions into vocabulary space [8, 9] or by inspecting their high-activating text contexts [10, 11]; (ii) text-based activation examples enable scalable automated explanation and validation [12, 13]. Neither property transfers cleanly to VLAs. First, feature naming is harder: the logit lens does not transfer, since VLA actions live in a control space rather than the language vocabulary. Second, behavioral validation is harder:

closed-loop evaluation is expensive, and an action change on its own does not distinguish noise from meaningful effect. Unlike a language model, where the output token gives a direct semantic readout, a VLA produces a semantic outcome only after many correct downstream steps. These constraints motivate grounding VLA feature analysis in recurring behavioral events from rollouts, rather than in projections to the language vocabulary. Recent work has begun to study the internal representations of VLA policies [14, 15, 16, 17, 18, 19]. In the concurrent work of Swann et al. [14], candidate SAE features are first selected from activation statistics and then labeled by manually aligning their activation traces with rollout video. Behavior thus enters at the interpretation stage, where manual labeling requires per-feature effort and visual co-occurrence does not by itself establish a feature’s causal role. Our pipeline instead scores every alive SAE feature against external behavioral events, rather than a subset selected from activation statistics.

We use SAEs because they decompose superposed activations [20] into a sparse basis whose features can be enumerated and scored individually [10, 21], and because SAE training is unsupervised. To select features worth testing, our pipeline uses SAE-independent behavioral signals (Figure 1): we extract kinematic keyframes via Automatic Waypoint Extraction [22], cluster into events, score features against clusters, and validate features through closed-loop interventions. Extraction and scoring are automatic, so the pipeline scales beyond per-feature manual labeling. Our contributions are:

• **An automated, event-grounded SAE pipeline for VLAs.** We extract kinematic keyframes from rollouts, cluster them into task-local events, and score every alive SAE feature against these events without per-feature manual labeling. The event anchors are independent of SAE activations; feature ranking then scores SAE activations conditioned on these external behavioral events.

• **Architecture- and site-dependent intervention behavior.** The same pipeline yields qualitatively different results: on OpenVLA, individual event-aligned features measurably drop closed-loop success; on π<sub>0</sub>.5, the PaliGemma VLA backbone barely responds to single-feature edits while the action expert collapses under nearly any score-based ranking. Intervention sites are architecturespecific and do not transfer directly.

• **Behavioral evaluation beyond binary success.** Across simulation and a real-robot study, we show that single-feature interventions can change robot motion in ways that binary success rates do not capture. Although these interventions cannot cleanly isolate causal variables, the findings motivate finer-grained evaluation metrics and methods.

## 2 Background and Related Work

**Mechanistic Interpretability of LLMs and VLMs.** In LLMs, prior work has studied how information is stored and transformed across layers and components [23, 24], and used tools such as the logit lens to inspect how predictions evolve over depth by projecting intermediate activations through the unembedding matrix [6, 8, 9]. These methods rely on the discrete, human-readable output vocabulary, which makes intermediate representations relatively easy to inspect and validate. The same advantage largely carries over to text-generating VLMs, and similar analyses have begun to uncover multimodal circuits and representations [25, 26].

**Sparse Autoencoders.** A line of interpretability work from Anthropic identified superposition in neural networks [20], introduced sparse autoencoders (SAEs) as a means of recovering more interpretable latent features from activations [10], and later scaled this framework to large language models, showing that SAE features can capture abstract, multilingual, and safety-relevant concepts and support causal interventions [21]. A growing body of work has applied SAEs to interpret LLMs more broadly [11, 12, 27, 13], and similar ideas have recently been extended to VLMs [28, 29, 30]. In both settings, feature semantics can often be inferred from activating text or images and from model outputs, and feature validation can draw on large, semantically annotated corpora.

**Mechanistic Interpretability of VLAs.** Applying these tools to VLAs raises new challenges, since outputs are actions and intervention quality must be assessed through closed-loop behavior. Moreover, studies of robot policies suggest that successful task execution need not reflect generalizable task understanding [31, 32]. Policy representations therefore need not form clean, transferable semantic abstractions, so perfectly disentangled SAE features should not be assumed. Non-SAE approaches include FFN-direction analysis for physical quantities such as end-effector speed and height [15] and text-latent intervention for task redirection [16]. Several recent works apply SAEs to VLA policies:

Khan et al. [17] derive SAE steering directions from input pairs that differ in the target action, and Grant et al. [18] find that per-token SAE processing is essential for preserving VLA action fidelity. Buurmeijer et al. [19] take a complementary linear-probe approach to observe and steer VLA features. Most directly comparable to our pipeline, concurrent work by Swann et al. [14] classifies features as general or memorized using a classifier trained on activation-derived statistics. Unlike these works, which start from a prespecified target behavior or from SAE activation statistics, our pipeline scores SAE features against SAE-independent behavioral events extracted from rollouts.

![](images/page_2_image_1.jpg)

Figure 1: This figure shows the 4 stages of the event-grounded SAE pipeline: (1) SAE training (Sec. 3.1); (2) kinematic keyframe extraction (Sec. 3.2); (3) task-local event clustering with VLM annotation (Sec. 3.3); (4) closed-loop validation through residual-preserving latent edits (Sec. 3.5).

## 3 Method

Our pipeline turns closed-loop VLA rollouts into an SAE-based, event-grounded basis for causal feature analysis (Figure 1). Each upstream stage is anchored by a signal independent of the SAE activations being analyzed: candidate features are proposed from kinematic key moments that align with human intuition about a task’s salient steps. The remainder of this section covers SAE training (Section 3.1), kinematic keyframe extraction (Section 3.2), event clustering (Section 3.3), feature ranking (Section 3.4), and closed-loop intervention (Section 3.5), together giving a way to discover, score, and causally test SAE features without manual per-feature labeling.

## 3.1 SAE Training and Fidelity Evaluation

SAEs decompose dense hidden activations into a higher-dimensional sparse basis whose features are intended to be more interpretable than individual neurons [10, 20] (Stage (1) of Figure 1). Given a hidden state $\textbf { h } \in \mathbb { R } ^ { d }$ , the encoder produces a sparse code $\mathbf{z} = \mathrm{Enc}(\mathbf{h}) =$ BatchTopK $( W _ { \mathrm { e n c } } \mathbf { h } + \mathbf { b } _ { \mathrm { e n c } } ) \in \mathbb { R } ^ { m }$ with $m \geq d .$ The BatchTopK operator retains only the top kB pre-activations and zeros the rest, where B is the minibatch size and k is the average per-example active budget [33]. This architectural top-k constraint replaces the $L _ { 1 }$ sparsity penalty of earlier SAEs. The decoder reconstructs as $\hat { \bf h }   =   \mathrm { D e c } ( { \bf z } )   =   W _ { \mathrm { d e c } } { \bf z } + { \bf b } _ { \mathrm { d e c } } ,$ , and we train both jointly to minimize $\begin{array} { r } { \mathcal { L } _ { \mathrm { S A E } } = \frac { 1 } { B } \sum _ { i = 1 } ^ { B } \| \mathbf { h } ^ { ( i ) } - \hat { \mathbf { h } } ^ { ( i ) } \| _ { 2 } ^ { 2 } + \lambda _ { \mathrm { a u x } } \mathcal { L } _ { \mathrm { a u x } } , } \end{array}$ where $\mathcal { L } _ { \mathrm { a u x } }$ is the AuxK loss that revives dead features [7].

We train one BatchTopK SAE per (architecture stream, suite, layer) combination on per-token residualstream activations from closed-loop rollouts. Activations are not mean-pooled across tokens before training. SAE quality is assessed through two criteria: offline diagnostics and closed-loop behavioral fidelity. The offline diagnostics are the fraction of variance explained (FVE), the alive fraction, and the average $L _ { 0 }$ . Behavioral fidelity is the closed-loop success rate (SR) under a reconstruction-only hook that replaces the hidden state at layer ℓ with its reconstruction ĥ. We call SR measured under this hook Hooked SR. Hooked SR selects the layer for downstream discovery and intervention.

## 3.2 Kinematic Keyframe Extraction

We use Automatic Waypoint Extraction (AWE) [22] to identify candidate event anchors (Stage (2) of Figure 1). AWE compresses a trajectory into a sparse ordered subsequence of waypoints under a reconstruction-error budget η, controlling the tradeoff between waypoint sparsity and trajectory fidelity. Concretely, AWE picks the smallest waypoint set such that linear interpolation between consecutive waypoints stays within η of the original trajectory at every timestep. Given a rollout, we apply AWE to the end-effector position trajectory and treat the resulting waypoints as kinematic keyframes, candidate temporal anchors for downstream event analysis. Because AWE depends only on end-effector motion, the resulting keyframes are independent of SAE activations, semantic labels, and feature scores, providing a representation-independent proposal mechanism for candidate events. For each keyframe at timestep $t _ { i } ,$ , we construct a local observation bundle: a five-frame image strip around $t _ { i } ,$ a short video clip, and metadata including task description, episode index, success label, waypoint rank, and exact timestep. Figure 9 shows four representative bundles. One limitation is that using only end-effector motion limits the method to kinematically salient events. A physical or semantic change that leaves the end-effector trajectory unchanged, such as object slip or a switch in which object is manipulated, would need proposal signals beyond end-effector motion. Object motion, contact, and force proposals remain future work.

## 3.3 Event Clustering

To score SAE features against recurring event types rather than individual keyframes, we group keyframe bundles into task-local event clusters (Stage (3) of Figure 1). Clustering on end-effector position alone is insufficient: semantically distinct events can occur at spatially nearby positions, such as a grasp and a subsequent release when source and target locations are close, or two passes through the same region in opposite directions. We therefore form each cluster descriptor by concatenating a normalized visual embedding of the image strip (v), a normalized robot state vector with end-effector position and gripper status (s), and a normalized temporal-progress scalar (p), with tunable weights controlling the relative contribution of each component (Appendix B).

We cluster descriptors task-locally with agglomerative clustering at a fixed cosine-distance threshold, discarding clusters whose member episodes cover less than half of the task’s rollout episodes. The retained clusters serve as event units for the feature ranking of Section 3.4. For illustration, Figure 2 visualizes the resulting clusters in end-effector position space for four $\pi _ { 0 . 5 }$ LIBERO tasks.

To help interpret which behavioral events (e.g., approach, contact, release) SAE features respond to, we additionally annotate each cluster for OpenVLA on LIBERO with a short phrase and coarse phase label. We obtain these annotations by querying a vision-language model (VLM) on exemplar keyframe bundles, following the phase taxonomy of Chen et al. [34]. Appendix C provides the prompt template, and Appendix F shows the annotated clusters and event-aligned feature scores. These labels support post-hoc inspection, but their text is not used to compute feature-ranking scores.

## 3.4 Feature Ranking Strategies

A trained SAE provides a sparse feature basis, but interpreting which of its many features are behaviorally meaningful is a separate problem [35]. Because closed-loop intervention tests are costly, we rank SAE features to select a small candidate set for evaluation. The event clusters from Section 3.3 provide a behavioral reference independent of SAE activations.

We compare three hypotheses about which features influence behavior: features whose activation changes at recurring events (event-aligned ranking), features that are highly active near these events (window-mean ranking), and features that are highly active throughout the task (task-mean ranking).

(c) task-mean

We also include a random-alive ranking as a baseline. Figure 3 illustrates these rankings, and Appendix D gives the score formulas.

![](images/page_4_chart_2.jpg)

![](images/page_4_chart_3.jpg)

![](images/page_4_chart_4.jpg)

Figure 2: Example $\pi _ { 0 . 5 }$ keyframe clusters in end-effector position space for four LIBERO tasks. Each color is a task-local event cluster.

![](images/page_4_chart_6.jpg)

![](images/page_4_chart_7.jpg)

Figure 3: Schematic of the four ranking strategies. Each panel shows the activation shape scored highly by the corresponding ranking, with the gray band marking the event window centered at $t _ { i } .$

**Event-aligned ranking.** For each keyframe in an event cluster at timestep $t _ { i } ,$ the event-aligned score measures how well a feature’s activation trace inside $\mathbf { a } \pm w$ window matches one of three templates: a pulse spiking at $t _ { i } \; ( \mathbf { e . g . }$ , a momentary recognition), or a step-up/step-down marking a state transition (e.g., gripper opening or closing). The window mean is subtracted before matching, so the score reflects temporal shape rather than baseline activation level. Window scores are averaged within each event and rollout under the best-matching template, then averaged across rollouts so that a single rollout contributing many nearby keyframes does not dominate.

**Window-mean ranking.** The window-mean ranking shares event windows with the event-aligned ranking and scores features by their average activation within each window. It tests whether features with high average activation near events tend to be causally important.

**Task-mean ranking.** The task-mean ranking scores features by their average activation across all rollout timesteps in the suite. It tests whether features with high average activation during a task (regardless of when, or near which event) tend to be causally important.

**Random-alive ranking.** As a sanity check, we also include a random ranking: we uniformly sample K features from the set of alive SAE features (those that fire in at least one rollout of the suite), excluding any feature already selected by the event-aligned, window-mean, or task-mean rankings. This exclusion ensures the random baseline measures the effect of generic alive features, not features that happen to overlap with score-based rankings. The ranking serves as a baseline: if the score-based rankings did not outperform this baseline, they would carry no useful signal.

## 3.5 Intervention Modes

To test the causal role of selected SAE features, we intervene on hidden representations during inference and measure the effect on closed-loop behavior (Stage (4) of Figure 1). We use two intervention modes. The first is the reconstruction-only hook from Section 3.1, used to assess SAE fidelity. The second, described below, is a residual-preserving latent edit that modifies a chosen subset of features without disturbing the rest of the hidden state. The goal is to steer behavior rather than overwrite it completely.

**Residual-preserving latent edits.** Let h $\in \mathbb { R } ^ { d }$ be the hidden state at the intervention site and $\mathbf { z } = \operatorname { E n c } ( \bar { \mathbf { h } } ) \in \mathbb { R } ^ { m }$ its SAE code. We modify a target subset of latent features S by scaling them by a factor α:

$$
z _ { i } ^ { \prime } = \left\{ \begin{matrix} { \alpha   z _ { i } } & { i \in S , } \\ { z _ { i } } & { i \notin S . } \\ \end{matrix} \right.\tag{1}
$$

With this parameterization, $\alpha = 0$ zeroes the targeted features, $\alpha \in ( 0 , 1 )$ softly suppresses them, $\alpha = 1$ recovers z (no edit), and $\alpha > 1$ amplifies them. We update the hidden state by adding the change in the SAE reconstruction, $\mathbf { h } ^ { \prime } = \mathbf { \bar { h + \mathrm { D e c } ( \mathbf { z } ^ { \prime } ) } } - \mathrm { D e c } ( \mathbf { \bar { z } } )$ . For the linear decoder, the added perturbation is $\begin{array} { r } { ( \alpha - 1 ) \sum _ { i \in S } z _ { i } \mathbf { d } _ { i } } \end{array}$ , where $\mathbf { d } _ { i }$ is the decoder vector of feature i. Each selected feature therefore contributes in proportion to its current activation. Adding only the reconstruction difference preserves the part of the original hidden state not captured by the SAE.

## 4 Experiments

## 4.1 Setup and SAE Fidelity

We evaluate the pipeline on OpenVLA [1] (discrete action tokens) and $\pi _ { \mathrm { 0 . 5 } } ~ [ 3 ]$ (continuous action chunks) on the four LIBERO suites [36], with 50 closed-loop rollouts per task for activation collection. We train one BatchTopK SAE [33] per (stream, suite, layer) at active budget k=64 on the post-block residual streams of OpenVLA, the $\pi _ { 0 . 5 }$ PaliGemma vision-language backbone (PG), and the $\pi _ { 0 . 5 }$ action expert (AE).

Table 1 reports SAE sizes, offline diagnostics (FVE, alive fraction, average $L _ { 0 } )$ , and Hooked SR (10 rollouts per task) per (stream, layer). Offline diagnostics and Hooked SR remain stable across SAE training seeds (Appendix L). Full hyperparameters appear in Appendix A, and sanity checks on hook location and information retention in Appendix O.

<table><tbody><tr><td>Policy stream Layer</td><td>SAE size</td><td colspan="3">FVE ↑ Alive% Avg L<sub>0</sub></td><td>Raw SR (%)</td><td>Hooked SR (%)</td></tr><tr><td>OpenVLA residual 0162431</td><td>4096→327684096→327684096→327684096→32768</td><td>0.9110.9990.9980.995</td><td>94.1%3.1%3.4%8.0%</td><td>63.663.464.363.8</td><td>68.0±14.3%</td><td>0.0±0.0%0.0±0.0%0.2±0.5%34.8±24.5%</td></tr><tr><td>π<sub>0</sub>.5 <sup>PG</sup> <sup>backbone</sup> <sup>0</sup></td><td>2048→2048</td><td>0.982</td><td>99.9%</td><td>63.2</td><td>96.8±2.7%</td><td>96.5±4.0%</td></tr><tr><td>5</td><td>2048→2048</td><td>0.987</td><td>100.0%</td><td>63.0</td><td></td><td>96.5±6.4%</td></tr><tr><td>11</td><td>2048→2048</td><td>0.963</td><td>100.0%</td><td>63.0</td><td></td><td>97.8±3.9%</td></tr><tr><td>16</td><td>2048→2048</td><td>0.996</td><td>99.9%</td><td>64.3</td><td></td><td>95.8±2.2%</td></tr><tr><td>π<sub>0</sub>.5 <sup>action</sup> <sup>expert</sup> <sup>0</sup></td><td>1024→1024</td><td>0.997</td><td>40.6%</td><td>64.0</td><td>96.4±2.6%</td><td>96.5±2.5%</td></tr><tr><td>5</td><td>1024→1024</td><td>0.997</td><td>14.8%</td><td>64.0</td><td></td><td>95.8±3.9%</td></tr><tr><td>11</td><td>1024→1024</td><td>0.984</td><td>84.9%</td><td>64.0</td><td></td><td>95.8±2.2%</td></tr><tr><td>17</td><td>1024→1024</td><td>0.959</td><td>96.7%</td><td>63.9</td><td></td><td>97.2±2.9%</td></tr></tbody></table>

Table 1: This table reports suite-averaged offline SAE diagnostics and closed-loop fidelity for each policy stream and layer, with means ± standard deviations taken across the four LIBERO suites. Raw SR is the no-hook policy success rate. Hooked SR is the success rate when the SAE reconstruction replaces the hidden state at the corresponding layer. PG layer 17 is omitted because the final PG prefix output is discarded after KV-cache construction.

**SAE quality and fidelity differ sharply across VLA architectures.** Alive fractions vary widely across model and layer (Table 1): OpenVLA drops from 94% at layer 0 to 3–8% at deeper layers, π<sub>0</sub>.5 PG saturates near 100% throughout, and AE ranges from 14% to 97%. Despite this heterogeneity, all SAEs reach high reconstruction $\mathrm { ( F V E \geq 0 . 9 1 }$ , mostly ≥ 0.96). High reconstruction quality, however, does not necessarily preserve closed-loop performance: OpenVLA Hooked SR is near zero at layers 0, 16, and 24 and only 34.8% at layer 31 (vs. a 68.0% baseline), while $\pi _ { 0 . 5 }$ sustains ≥ 95% Hooked SR at every probed PG and AE layer. Neither FVE nor alive fraction alone predicts Hooked SR, so we use Hooked SR to assess behavioral fidelity.

**Why early-layer OpenVLA hooks fail.** OpenVLA decodes each action as seven tokens over 256 quantization bins, so small reconstruction errors at early layers can shift selected bins and compound across closed-loop steps. Failed rollouts typically collapse to near-zero actions and stay there, since the policy receives no observation change to drive it out of this self-reinforcing stall. $\pi _ { 0 . 5 }$ avoids this failure: its continuous flow-matching action chunks are more robust to small reconstruction perturbations than discrete-token outputs, consistent with Grant et al. [18]’s observations on actiontoken structure. Layer 31 sits closest to the OpenVLA action head and leaves least room for amplification, so we use it for all subsequent OpenVLA discovery and intervention experiments.

## 4.2 Keyframe Extraction and Event Clustering

We extract keyframes and cluster them within each task using the methods in Sections 3.2 and 3.3. Table 2 summarizes the resulting keyframe and event-cluster statistics. Most raw event types survive the 50% episode-coverage filter as recurring clusters, and counts are comparable across the two policies on each suite, indicating similar end-effector kinematics despite the different action interfaces.

| Source | Suite | Keyframes/rollout | Clusters | Recurring |
| --- | --- | --- | --- | --- |
| OpenVLA | LIBERO-Spatial | 4.15 | 48 | 36 |
| OpenVLA | LIBERO-Object | 4.25 | 58 | 39 |
| OpenVLA | LIBERO-Goal | 3.86 | 50 | 37 |
| OpenVLA | LIBERO-10 | 6.14 | 74 | 61 |
| π0.5 | LIBERO-Spatial | 4.11 | 46 | 36 |
| π0.5 | LIBERO-Object | 4.75 | 47 | 45 |
| π0.5 | LIBERO-Goal | 3.88 | 44 | 35 |
| π0.5 | LIBERO-10 | 6.91 | 63 | 56 |

Table 2: Keyframe and event-cluster statistics. Keyframes/rollout: AWE-proposed kinematic keyframes per rollout. Clusters: total task-local event clusters per suite. Recurring: clusters that pass the 50% episode-coverage filter and enter the suite-level rankings (§3.4).

Recurring clusters span manipulation phases (approach, contact/grasp, transport, release, withdrawal) and enter the event-aligned and window-mean rankings in Section 3.4. VLM-assigned phrase and phase labels make each cluster human-readable: Figure 9 shows per-cluster keyframe bundles, and Figure 7 overlays the phase labels onto the rows of the event-feature score heatmaps. Together these views show whether a feature scores highly for one specific event (a single row) or across multiple phases.

## 4.3 Closed-Loop Causal Intervention and Validation

Closed-loop intervention experiments test which SAE features actually drive policy behavior. We focus on single-feature interventions throughout this section, since multi-feature edits entangle effects across features and obscure attribution. We compare two intervention modes: hard zero-out (α=0), which silences a feature entirely and provides a clean on/off readout of feature causality; and soft intervention $( \alpha \in [ 0 , 1 ] )$ , which sweeps edit strength continuously and is motivated by the saturation we observe under hard zero-out.

We begin with hard zero-out, the strongest single-feature intervention available under our protocol. For each (policy, layer, suite), we compare four feature ranking strategies from Section 3.4: EVENT-ALIGNED, WINDOW-MEAN, TASK-MEAN, and a RANDOM-ALIVE ranking that uniformly samples from alive features after excluding all top selections of the other three rankings. For each ranking we take the top K features (K=5 for OpenVLA, $K { = } 3 \; \mathrm { f o r } \; \pi _ { 0 . 5 } )$ and apply the residual-preserving latent edit of Section 3.5 to each feature separately at edit strength $\alpha   =   0 .$ . We report $\Delta \mathrm { S R } =$ $\mathrm { S R } _ { \alpha = 0 } \mathrm { ~ - ~ } \mathrm { S R } _ { \mathrm { b a s e l i n e } }$ (negative values indicate a drop), averaged across the K features. Rollout budgets are detailed in Appendix A. A ranking is behaviorally informative when its top features produce more negative ∆SR than the RANDOM-ALIVE ranking. We also compare SAE interventions with norm-matched interventions along non-SAE directions (Appendix K).

**Cross-architecture results.** Table 3 shows three distinct intervention regimes. For OpenVLA layer 31, the event-aligned ranking produces the largest SR drop, well separated from the randomalive ranking, while window-mean and task-mean rankings fall in between. Temporal event alignment thus adds useful information beyond feature activation magnitude alone. Within the OpenVLA event-aligned ranking, the top three features carry nearly all of the SR drop (per-feature breakdown in Appendix I), suggesting that a small set of high-weight features dominates the closed-loop signal.

The $\pi _ { 0 . 5 }$ PaliGemma backbone stream behaves very differently: across all probed layers and ranking strategies, single-feature edits leave SR close to baseline, suggesting limited direct leverage under the residual-preserving zero-out protocol. These results suggest that modifying multiple features may be needed to affect PG behavior (see Appendix H for a joint zero-out probe). By contrast, the action-expert stream collapses under the same protocol, with top-ranked AE features driving SR to near zero across most (layer, ranking) combinations. This collapse is specific to the scored rankings: random-alive features reduce SR by only 0.7–23.4 points, against 81.2–96.4 points for the three score-based rankings (Table 3). Qualitative failure examples show that the SR drops correspond to visible closed-loop degradation rather than only minor trajectory deviations (Appendix G). We read the AE results as evidence of broad causal sensitivity rather than event-specific selectivity. Neither $\pi _ { 0 . 5 }$ stream shows comparable top-K concentration: PG drops stay flat across ranks, and AE drops are uniformly deep across top-1/2/3. This is consistent with the architectural roles: the PaliGemma backbone carries vision-language information that reaches the action expert only indirectly through the KV-cache, while AE features directly modulate the residual stream that produces the action chunk.

<table><tr><td>Policy stream</td><td>Layer</td><td>Baseline SR (%)</td><td colspan="4">Zero-out SR (%) with ∆SR in parentheses</td></tr><tr><td></td><td></td><td></td><td>Event-aligned</td><td>Window-mean</td><td>Task-mean</td><td>Random-alive</td></tr><tr><td>OpenVLA residual</td><td>31</td><td>68.0%</td><td>48.8% (-19.2)</td><td>63.8% (-4.2)</td><td>63.5% (-4.5)</td><td>68.7% (+0.7)</td></tr><tr><td>PG backbone  $\pi _ { 0 . 5 }$ </td><td>0</td><td>96.8%</td><td>94.7% (-2.2)</td><td>95.5% (-1.4)</td><td>96.0% (-0.9)</td><td>96.2% (-0.7)</td></tr><tr><td></td><td>5</td><td>96.8%</td><td>96.0% (-0.9)</td><td>95.8% (-1.0)</td><td>96.7% (-0.2)</td><td>96.3% (-0.5)</td></tr><tr><td></td><td>11</td><td>96.8%</td><td>94.2% (-2.7)</td><td>94.7% (-2.2)</td><td>94.0% (-2.8)</td><td>95.8% (-1.0)</td></tr><tr><td></td><td>16</td><td>96.7%</td><td>96.0% (-0.7)</td><td>96.7% (+0.0)</td><td>95.2% (-1.5)</td><td>96.3% (-0.3)</td></tr><tr><td>action expert  $\pi _ { 0 . 5 }$ </td><td>0</td><td>96.4%</td><td>0.0% (-96.4)</td><td>0.0% (-96.4)</td><td>0.0% (-96.4)</td><td>95.7% (-0.7)</td></tr><tr><td></td><td>5</td><td>96.4%</td><td>0.8% (-95.6)</td><td>0.2% (-96.2)</td><td>0.2% (-96.2)</td><td>73.0% (-23.4)</td></tr><tr><td></td><td>11</td><td>96.4%</td><td>0.0% (-96.4)</td><td>0.2% (-96.2)</td><td>0.0% (-96.4)</td><td>88.3% (-8.1)</td></tr><tr><td></td><td>17</td><td>96.4%</td><td>15.2% (-81.2)</td><td>0.0% (-96.4)</td><td>0.0% (-96.4)</td><td>89.3% (-7.1)</td></tr></table>

Table 3: Closed-loop SR after zeroing selected SAE features. Mean SR (%) is followed in parentheses by $\Delta \mathrm { S R } = \mathrm { S R } _ { \alpha = 0 } - \mathrm { S R } _ { \mathrm { b a s e l i n e } }$ in percentage points (negative indicates lower success). Each entry averages over the top K features per ranking.

For both OpenVLA and the $\pi _ { 0 . 5 }$ action expert, a target/off-target probe on event-selected features finds nearly identical SR drops (Appendix J), suggesting many top-ranked features participate in shared manipulation computations across tasks within a suite.

| Setting | Event ∩ Window | Event ∩ Task | Window ∩ Task |
| --- | --- | --- | --- |
| π<sub>0</sub>.5 <sup>all</sup> | 48.0% | 48.0% | 97.0% |
| π<sub>0</sub>.5 <sup>AE</sup> | 43.7% | 43.7% | 93.7% |
| π<sub>0</sub>.5 <sup>PG</sup> | 52.0% | 52.0% | 100.0% |
| OpenVLA layer 31 | 5.0% | 5.0% | 95.0% |

Table 4: This table reports average top-K feature overlap as a percentage of K between ranking strategies. RANDOM-ALIVE overlap with the other three rankings is zero by construction. Windowmean and task-mean nearly coincide; event-aligned selects largely distinct features.

**Soft intervention:** α **as a controllable dial.** The hard zero-out failures and the AE saturation in Table 3 both arise from a single hyperparameter: the edit strength α = 0. To trace how behavior changes with intervention magnitude, we sweep α continuously between 0 (full zero-out) and 1 (identity). Figure 4a shows that for $\pi _ { 0 . 5 }$ AE on LIBERO-10, SR transitions monotonically between collapse and baseline at every probed layer, so adjusting α allows intermediate levels of disruption rather than only the two extremes of no edit and collapse. The transition is steep, however: SR rises rapidly over a narrow band of $\alpha ,$ so binary SR responds more like a switch than a gradual dial, without describing how the robot’s motion changes. This makes real-robot tuning sensitive to small mis-calibrations: a slightly too-aggressive α can push the policy into the arm-instability failure mode visualized in Figure 10. Beyond intervention strength, we examine intervention timing and duration in Appendix M.

**Beyond binary success: adjusting object lift.** To examine behavioral changes not captured by task success alone, we measure maximum bowl lift on two LIBERO bowl-placement tasks, both of which require lifting the bowl before placement. This complements prior work measuring end-effector height under VLA steering [15]. We scale ranked and randomly sampled features in the $\pi _ { 0 . 5 }$ action expert at layer 5 over $\alpha   \in   [ 0 , 2 ]$ . Among the screened features, amplifying randomly sampled feature 948 on LIBERO-Goal and ranking-selected feature 846 on LIBERO-Spatial increases bowl lift across multiple scales (Figure 4b). At $\alpha   =   1 . 5 .$ , mean lift increases by 6.1 cm and 7.2 cm relative to no intervention, with 30/30 and 20/20 successful trials, respectively. Beyond the success– failure transition above, increasing lift height while preserving task success shows that feature edits can change how the robot performs a task. Inducing a new behavior with a single-feature edit is harder, since successful execution requires coordinating multiple actions under changing observations (Appendix N).

![](images/page_8_chart_1.jpg)

(a) LIBERO-10 suppression.

![](images/page_8_chart_3.jpg)

(b) Bowl-lift scaling at layer 5.

Figure 4: Suppressing and amplifying $\pi _ { 0 . 5 }$ action-expert features. (a) Change in success rate on LIBERO-10 at four layers, one curve per ranking. (b) Feature scaling on LIBERO-Goal task 1 (left) and LIBERO-Spatial task 7 (right), each with three ranked and three randomly sampled features. The upper plots show changes in maximum bowl lift relative to the same-state no-edit rollout, including failures; the lower plots show task success. Bold curves highlight features whose amplification increases bowl lift. Shading indicates 95% confidence intervals.

**Case study: ranking overlap.** We also characterize what each ranking selects (Table 4). Windowmean and task-mean rankings nearly coincide: features highly active in event windows tend to be highly active throughout the task. Event-aligned rankings, in contrast, select largely distinct features, showing that temporal change does not require high baseline magnitude. The same ranking strategies also select different feature sets across architectures: event-aligned and magnitude rankings are almost disjoint on OpenVLA layer 31 but overlap by ∼50% on $\pi _ { 0 . 5 }$ . Appendix L examines how stable these selections are across rollout samples and SAE training seeds.

## 4.4 Real-Robot Demonstration and Steering Safety

**Setup.** A single-arm Mobile ALOHA platform with a wrist-mounted and a third-person camera runs a LoRA-finetuned [37] $\pi _ { 0 . 5 }$ [3] on a chip-approach task. Each rollout is conditioned on either “Approach the red chips” or “Approach the yellow chips” with counterbalanced layouts so successful behavior requires visual localization rather than trajectory replay. We analyze SAE features in the $\pi _ { 0 . 5 }$ action expert, using SAEs trained on real-robot rollouts. Appendix E gives the hardware details and a baseline reproduction of Häon et al. [15]’s FFN value-vector projection.

**Steering effects depend on layer and strength.** For all hardware trials, we restrict the tested range of SAE feature scales because aggressive or poorly tuned interventions can collapse behavior in simulation (Figure 4a) and induce large real-robot motions, posing risks to the robot and nearby personnel. Figure 5 shows SAE scaling measurably alters color-conditioned approach behavior, with the strongest layer-dependent effect at action-expert layer 17 (stronger suppression moves the end-effector farther from the prompted cluster); earlier layers are noisier. Selected SAE features can therefore affect real-robot prompt-following, with effect magnitude depending on layer, feature, and feature scale. These interventions probe causal sensitivity. Achieving reliable control over which color target the robot approaches and establishing safe limits on SAE feature scales for physical deployment remain future work.

![](images/page_9_image_0.jpg)

![](images/page_9_chart_1.jpg)

Figure 5: Real-robot steering. Left: The chip-approach setup with a perturbed trajectory (orange dashed arrow). Right: End-effector distance to the prompted chip cluster versus SAE feature scale at three action-expert layers. Lower distances indicate more faithful prompt-following. Error bars show standard deviations, faint dots show individual trials, and the gray band shows the range of distances observed without intervention.

## 5 Limitations and Conclusion

**Limitations.** (i) Finer-grained feature steering: we identify features that influence execution and can scale them to adjust motion. However, these features may represent motion patterns shared across tasks, making it difficult to isolate individual behavioral variables. Choosing a feature and a strength for a desired change remains an open problem. (ii) Feature semantics: VLM labels describe event clusters, but the semantic meaning of individual SAE features remains unclear. These labels are used mainly for visualization, while their use in feature ranking and semantic validation remains unexplored. (iii) Behavioral evaluation: binary SR does not reveal how behavior changes. Lift height and approach distance provide finer readouts, but broader benchmarks are needed to test whether edits reliably achieve specified motion changes safely across scenes. The cost of closed-loop rollouts limits the coverage of these tests.

**Conclusion.** We introduce event-grounded SAE analysis as a behavior-anchored approach to VLA mechanistic interpretability. By linking kinematic keyframes, task-local event clusters, and eventaligned ranking, the pipeline scores every alive SAE feature without per-feature labeling and selects candidates for closed-loop causal testing. Across OpenVLA and $\pi _ { 0 . 5 }$ in simulation, and on a real-robot LoRA-finetuned $\pi_{0.5},$ it reveals architecture- and site-dependent intervention effects. Scaling selected SAE features can adjust lift height in simulation and approach distance on a physical robot. Eventgrounded SAE analysis, anchored in behavioral events defined independently of SAE activations, provides a starting point for studying and adjusting VLA behavior. Future work could extend event proposals beyond end-effector motion, move VLM-derived event semantics from visualization into ranking and intervention, replace binary success with finer-grained behavioral metrics, and develop safety-calibrated interventions for physical deployment. Together, these steps move toward more transparent and controllable VLA policies for real-world robotics.

## Acknowledgments and Disclosure of Funding

We have no external funding or competing interests to disclose.

## References

[1] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan P Foster, Pannag R Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. Open-VLA: An open-source vision-language-action model. In 8th Annual Conference on Robot Learning, 2024. URL [https://openreview.net/forum?id=ZMnD6QZAE6.](https://openreview.net/forum?id=ZMnD6QZAE6)

[2] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, Laura Smith, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, and Ury Zhilinsky. π<sub>0</sub>: A vision-language-action flow model for general robot control. In Proceedings of Robotics: Science and Systems (RSS), Los Angeles, CA, USA, June 2025. doi: 10.15607/RSS.2025.XXI.010.

[3] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. π<sub>0</sub>.5: a visionlanguage-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.

[4] Rohan Paleja, Yaru Niu, Andrew Silva, Chace Ritchie, Sugju Choi, and Matthew Gombolay. Learning interpretable, high-performing policies for autonomous driving. In Robotics: Science and Systems (RSS), 2022.

[5] Rohan Paleja, Muyleng Ghuy, Nadun Ranawaka Arachchige, Reed Jensen, and Matthew Gombolay. The utility of explainable AI in ad hoc human-machine teaming. In M. Ranzato, A. Beygelzimer, Y. Dauphin, P.S. Liang, and J. Wortman Vaughan, editors, Advances in Neural Information Processing Systems, volume 34, pages 610–623. Curran Associates, Inc., 2021. URL [https://proceedings.neurips.cc/paper\_files/paper/2021/file/05d74c48b5b30514d8e9bd60320fc8f6-Paper.pdf.](https://proceedings.neurips.cc/paper_files/paper/2021/file/05d74c48b5b30514d8e9bd60320fc8f6-Paper.pdf)

[6] nostalgebraist. Interpreting GPT: The logit lens, 2020. URL [https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong blog post.

[7] Leo Gao, Tom Dupre la Tour, Henk Tillman, Gabriel Goh, Rajan Troll, Alec Radford, Ilya Sutskever, Jan Leike, and Jeffrey Wu. Scaling and evaluating sparse autoencoders. In The Thirteenth International Conference on Learning Representations, 2025. URL [https://openreview.net/forum?id=tcsZt9ZNKD.](https://openreview.net/forum?id=tcsZt9ZNKD)

[8] Mor Geva, Avi Caciularu, Kevin Wang, and Yoav Goldberg. Transformer feed-forward layers build predictions by promoting concepts in the vocabulary space. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, pages 30–45, 2022.

[9] Guy Dar, Mor Geva, Ankit Gupta, and Jonathan Berant. Analyzing transformers in embedding space. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 16124–16170, 2023.

[10] Trenton Bricken, Adly Templeton, Joshua Batson, Brian Chen, Adam Jermyn, Tom Conerly, Nick Turner, Cem Anil, Carson Denison, Amanda Askell, et al. Towards monosemanticity: Decomposing language models with dictionary learning. Transformer Circuits Thread, 2023. URL [https://transformer-circuits.pub/2023/monosemantic-features/index.html.](https://transformer-circuits.pub/2023/monosemantic-features/index.html)

[11] Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, and Lee Sharkey. Sparse autoencoders find highly interpretable features in language models. In The Twelfth International Conference on Learning Representations, 2024. URL [https://openreview.net/forum?id=F76bwRSLeK](https://openreview.net/forum?id=F76bwRSLeK).

[12] Steven Bills, Nick Cammarata, Dan Mossing, Henk Tillman, Leo Gao, Gabriel Goh, Ilya Sutskever, Jan Leike, Jeff Wu, and William Saunders. Language models can explain neurons in language models. [https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html,](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html) 2023.

[13] Gonçalo Santos Paulo, Alex Troy Mallen, Caden Juang, and Nora Belrose. Automatically interpreting millions of features in large language models. In Forty-second International Conference on Machine Learning, 2025. URL [https://openreview.net/forum?id=EemtbhJOXc.](https://openreview.net/forum?id=EemtbhJOXc)

[14] Aiden Swann, Lachlain McGranahan, Hugo Buurmeijer, Monroe Kennedy III, and Mac Schwager. Sparse autoencoders reveal interpretable and steerable features in VLA models. arXiv preprint arXiv:2603.19183, 2026.

[15] Bear Häon, Kaylene Caswell Stocking, Ian Chuang, and Claire Tomlin. Mechanistic interpretability for steering vision-language-action models. In 9th Annual Conference on Robot Learning, 2025. URL [https://openreview.net/forum?id=YvsUD8C9QS.](https://openreview.net/forum?id=YvsUD8C9QS)

[16] Quanyi Li. Task reconstruction and extrapolation for $\pi _ { 0 }$ using text latent. arXiv preprint arXiv:2505.03500v4, 2025.

[17] Momin Ahmad Khan, Novak Boskov, Fatima M. Anwar, and Manzoor A. Khan. Controlling vision–language–action policies through sparse latent directions. In Mechanistic Interpretability Workshop at NeurIPS 2025, 2025. URL [https://openreview.net/forum?id=wtf3ww1EOL](https://openreview.net/forum?id=wtf3ww1EOL).

[18] Bryce Grant, Xijia Zhao, and Peng Wang. Not all features are created equal: A mechanistic study of vision-language-action models. arXiv preprint arXiv:2603.19233v1, 2026.

[19] Hugo Buurmeijer, Carmen Amo Alonso, Aiden Swann, and Marco Pavone. Observing and controlling features in vision-language-action models. arXiv preprint arXiv:2603.05487, 2026.

[20] Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, Robert Lasenby, Dawn Drain, Carol Chen, et al. Toy models of superposition. arXiv preprint arXiv:2209.10652, 2022.

[21] Adly Templeton, Tom Conerly, Jonathan Marcus, Jack Lindsey, Trenton Bricken, Brian Chen, Adam Pearce, Craig Citro, Emmanuel Ameisen, Andy Jones, Hoagy Cunningham, Nicholas L Turner, Callum McDougall, Monte MacDiarmid, C. Daniel Freeman, Theodore R. Sumers, Edward Rees, Joshua Batson, Adam Jermyn, Shan Carter, Chris Olah, and Tom Henighan. Scaling monosemanticity: Extracting interpretable features from Claude 3 Sonnet. Transformer Circuits Thread, 2024. URL [https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html.](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)

[22] Lucy Xiaoyang Shi, Archit Sharma, Tony Z. Zhao, and Chelsea Finn. Waypoint-based imitation learning for robotic manipulation. In 7th Annual Conference on Robot Learning, 2023. URL [https://openreview.net/forum?id=X0cmlTh1Vl.](https://openreview.net/forum?id=X0cmlTh1Vl)

[23] Kevin Meng, David Bau, Alex Andonian, and Yonatan Belinkov. Locating and editing factual associations in GPT. Advances in Neural Information Processing Systems, 35:17359–17372, 2022.

[24] Mor Geva, Jasmijn Bastings, Katja Filippova, and Amir Globerson. Dissecting recall of factual associations in auto-regressive language models. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 12216–12235, 2023.

[25] Clement Neo, Luke Ong, Philip Torr, Mor Geva, David Krueger, and Fazl Barez. Towards interpreting visual information processing in vision-language models. In The Thirteenth International Conference on Learning Representations, 2025. URL [https://openreview.net/forum?id=chanJGoa7f](https://openreview.net/forum?id=chanJGoa7f).

[26] Anirudh Phukan, Divyansh, Harshit Kumar Morj, Vaishnavi, Apoorv Saxena, and Koustava Goswami. Beyond logit lens: Contextual embeddings for robust hallucination detection & grounding in VLMs. In Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 9661–9675, 2025.

[27] David Chanin, James Wilken-Smith, Tomáš Dulka, Hardik Bhatnagar, Satvik Golechha, and Joseph Isaac Bloom. A is for absorption: Studying feature splitting and absorption in sparse autoencoders. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025. URL [https://openreview.net/forum?id=R73ybUciQF.](https://openreview.net/forum?id=R73ybUciQF)

[28] Hantao Lou, Changye Li, Jiaming Ji, and Yaodong Yang. SAE-V: Interpreting multimodal models for enhanced alignment. In Forty-second International Conference on Machine Learning, 2025. URL [https://openreview.net/forum?id=S4HPn5Bo6k.](https://openreview.net/forum?id=S4HPn5Bo6k)

[29] Mateusz Pach, Shyamgopal Karthik, Quentin Bouniot, Serge Belongie, and Zeynep Akata. Sparse autoencoders learn monosemantic features in vision-language models. In The Thirtyninth Annual Conference on Neural Information Processing Systems, 2025. URL [https://openreview.net/forum?id=DaNnkQJSQf.](https://openreview.net/forum?id=DaNnkQJSQf)

[30] Isabel Papadimitriou, Huangyuan Su, Thomas Fel, Sham M. Kakade, and Stephanie Gil. Interpreting the linear structure of vision-language model embedding spaces. In Second Conference on Language Modeling, 2025. URL [https://openreview.net/forum?id=qPsmGjpq1j.](https://openreview.net/forum?id=qPsmGjpq1j)

[31] Chengyang He, Xu Liu, Gadiel Mark Sznaier Camps, Joseph Bruno, Guillaume Adrien Sartoretti, and Mac Schwager. Demystifying robot diffusion policies: Action memorization and a simple lookup table alternative. In The Fourteenth International Conference on Learning Representations, 2026. URL [https://openreview.net/forum?id=PL0tJOfm7I.](https://openreview.net/forum?id=PL0tJOfm7I)

[32] Yu Fang, Yuchun Feng, Dong Jing, Jiaqi Liu, Yue Yang, Zhenyu Wei, Daniel Szafir, and Mingyu Ding. When vision overrides language: Evaluating and mitigating counterfactual failures in VLAs. arXiv preprint arXiv:2602.17659, 2026.

[33] Bart Bussmann, Patrick Leask, and Neel Nanda. BatchTopK sparse autoencoders. In NeurIPS 2024 Workshop on Scientific Methods for Understanding Deep Learning, 2024. URL [https://openreview.net/forum?id=d4dpOCqybL.](https://openreview.net/forum?id=d4dpOCqybL)

[34] Kaiyuan Chen, Shuangyu Xie, Zehan Ma, Pannag R Sanketi, and Ken Goldberg. Robo2VLM: Improving visual question answering using large-scale robot manipulation data. In The Thirtyninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2025. URL [https://openreview.net/forum?id=OChorZcZnY.](https://openreview.net/forum?id=OChorZcZnY)

[35] Dong Shu, Xuansheng Wu, Haiyan Zhao, Daking Rai, Ziyu Yao, Ninghao Liu, and Mengnan Du. A survey on sparse autoencoders: Interpreting the internal mechanisms of large language models. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng, editors, Findings of the Association for Computational Linguistics: EMNLP 2025, pages 1690–1712, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-335-7. doi: 10.18653/v1/2025.findings-emnlp.89. URL [https://aclanthology.org/2025.findings-emnlp.89/](https://aclanthology.org/2025.findings-emnlp.89/).

[36] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. LIBERO: Benchmarking knowledge transfer for lifelong robot learning. Advances in Neural Information Processing Systems, 36:44776–44791, 2023.

[37] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In International Conference on Learning Representations, 2022. URL [https://openreview.net/forum?id=nZeVKeeFYf9](https://openreview.net/forum?id=nZeVKeeFYf9).

[38] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In 2023 IEEE/CVF International Conference on Computer Vision (ICCV), pages 11941–11952. IEEE, 2023.

[39] Zipeng Fu, Tony Z. Zhao, and Chelsea Finn. Mobile ALOHA: Learning bimanual mobile manipulation using low-cost whole-body teleoperation. In 8th Annual Conference on Robot Learning, 2024. URL [https://openreview.net/forum?id=FO6tePGRZj.](https://openreview.net/forum?id=FO6tePGRZj)

## A SAE Training Details

We train one BatchTopK SAE per policy stream, LIBERO suite, and layer using closed-loop activation collections from 50 rollouts per task. OpenVLA examples are residual states from autoregressive action-token forwards. PG examples are residual states from the PaliGemma prefix-prefill pass. AE examples are residual states from action-expert denoising forwards over predicted action chunks. We use the training settings in Table 5a, except for the OpenVLA SAEs on LIBERO-Spatial at layers 0, 16, and 31, which use a learning rate of $\bar { 5 \times 1 0 ^ { - 5 } }$ , 4,000 training steps, and a batch size of 4,096.

**Hook locations.** All SAEs are trained and applied at post-block residual states. For OpenVLA, the hook is placed after each selected language-model transformer block during action-token decoding. For PG, the hook is placed after each selected PaliGemma prefix block during the prefix-prefill pass. PG layer 17 is excluded because the final prefix hidden state is discarded after KV-cache construction, so a post-block intervention at PG layer 17 cannot affect the action expert. For AE, the hook is placed after each selected action-expert block during denoising. AE activations are indexed by the policy query timestep, denoising step, and action-token offset. Action-token offset j is aligned to environment timestep t + j.

| Hyperparameter | Value |  |
| --- | --- | --- |
| OpenVLA layers PG layers | {0, 16, 24, 31} {0, 5, 11, 16} |  |
| AE layers | {0, 5, 11, 17} | Value Hyperparameter |
| OpenVLA SAE size | 4096 → 32768 | AWE error budget η 0.05 |
| PG SAE size | 2048 → 2048 | 5 Scoring window radius w |
| AE SAE size | 1024 → 1024 | 1.0 |
| Active budget k | 64 |  |
| Learning rate | 1 × 10−4 | 0.5 0.4 |
| Batch size Optimizer | 40,000 Adam |  |
| Training steps | 15k OpenVLA; 10k PG/AE | 0.18 Cosine threshold (agglomerative) |
| Warmup steps | 1,000 | 0.5 Cluster coverage threshold |
| Decay start | 80% of training |  |
| Activation normalization | Enabled float32 | (b) Clustering hyperparameters. |

(a) SAE training hyperparameters.

Table 5: Reproducibility hyperparameters. (a) SAE training (size denotes activation dimension → dictionary size). (b) Keyframe extraction and event clustering.

**Rollout counts.** For each task, we use 50 rollouts to collect training activations, 50 to evaluate the unmodified π<sub>0</sub>.5 policy, and 10 to evaluate the unmodified OpenVLA policy. Reconstruction-only evaluations use 10 rollouts per task for each SAE. Single-feature interventions use 5 rollouts per task for each selected feature and intervention strength. Experiments ran on NVIDIA A100 GPUs, with each SAE requiring a few GPU-hours to train.

**PaliGemma attention-valid analysis.** We also evaluate PaliGemma statistics and feature rankings using only attention-valid positions from the two available image views and the prompt text, excluding the absent camera block and text padding. The SAEs remain those trained on all collected positions. We repeat the analysis across four LIBERO suites at layers 0, 5, 11, and 16. Suite-averaged FVE ranges from 0.852 to 0.995 across these layers. Using the resulting rankings, single-feature zero-out gives mean SRs of 94.5–96.3% across layer–ranking combinations, averaged over suites and selected features, compared with 96.8% without intervention. These results are consistent with the main-text finding that single-feature zero-out leaves PaliGemma task success close to baseline.

## B Clustering Hyperparameters

This appendix details the kinematic keyframe extraction (Section 3.2) and event clustering (Section 3.3) stages. The hyperparameter values are given in Table 5b.

**Hyperparameter selection.** We calibrated the descriptor weights $\lambda _ { v } , \lambda _ { s } , \lambda _ { p }$ so that the recurringcluster count per task stays on the order of the typical AWE waypoint count per rollout, keeping clusters aligned with the kinematic event scale of the underlying trajectories. The visual descriptor averages the embeddings of the five strip frames from a frozen SigLIP vision encoder [38] (google/siglip-base-patch16-224). Within each task, we standardize the robot state (3-D end-effector position and gripper command) and rollout progress, then normalize the visual and state descriptors. Their weighted concatenation with rollout progress is normalized before clustering. The relative ordering $\lambda _ { v }   >   \lambda _ { s }   >   \lambda _ { p }$ reflects the intuition that visual scene context is the most discriminative signal, end-effector state breaks ties between visually similar moments, and temporal progress provides a weak ordering prior.

## C VLM Cluster Annotation Prompt

This appendix gives an abridged version of the prompt template used by the VLM cluster annotation step (Section 3.3). We use gemini-3.1-pro-preview as the VLM. The template is filled per cluster with the task instruction, the cluster identifier, the episode coverage, and the number of clips and frames-per-clip drawn from the cluster’s keyframe bundles. The phase taxonomy is adapted from Chen et al. [34].

You are labeling a recurring event in a robot manipulation task.

```txt
You will be shown <N> image sequences from different rollout
episodes of the same task. Each sequence contains <F> images in
chronological order. All sequences were clustered automatically
and are intended to depict the same recurring event type. Treat
each sequence as one short clip; the model input is therefore a
small batch of clips.
Task instruction: "<task description>"
Cluster id: <cluster id>
Episode coverage: <coverage fraction>
Your job is to assign one canonical phrase describing the shared
event across the sequences. Focus on the common event across clips,
not small differences between episodes. Prefer a dynamic event
description (e.g., releasing, approaching) over a static state
description. If the later frames make the event clearer, prioritize
them when choosing the phrase and phase.
Choose exactly one phase label from the closed set:
pre_grasp, immobilization, contact, detach, post_grasp,
transition.
Return JSON with exactly two keys:
{
"phrase": <short canonical event phrase>,
"phase": <one label from the set above>
}
The top-level JSON value must be a single object, not a list.
Output exactly one short human-readable phrase. Do not include
any keys other than "phrase" and "phase", and do not include
markdown fences.
```

## D Feature Ranking Score Definitions

This appendix gives the per-episode and per-cluster score formulas for the four ranking strategies described in Section 3.4. The final scores for event-aligned, window-mean, and task-mean ranking are $S _ { \mathrm { e v e n t } } ,   S _ { \mathrm { w i n d o w } } ,$ , and $S _ { \mathrm { t a s k } }$ , respectively.

**Notation.** A rollout is one execution of the policy on a task. A keyframe is a timestep selected by AWE, with an event window covering w steps on either side for measuring feature activations. An event is a retained event cluster from Section 3.3, that is, a group of similar keyframes from rollouts of the same task. An event may include keyframes from several rollouts, possibly several from the same rollout, so we average window scores first within each rollout and then across rollouts. We describe the scores for one SAE feature at a time. Let $\bar { z } _ { t }$ be its activation at environment step t, averaged over the encoded vectors aligned to that step (Appendix $\mathbf { A } )$

**Window scores.** Event-aligned ranking compares each event window with three temporal templates over offsets $\delta \in \{ - w , \ldots , w \}$ , shown in Equation 2.

$$
q _ { \operatorname { p u l s e } } ( \delta ) = 1 - \frac { | \delta | } { w + 1 } , \quad q _ { \operatorname { u p } } ( \delta ) = \left\{ \begin{matrix} { - 1 , } & { \delta < 0 , } \\ { + 1 , } & { \delta \geq 0 , } \\ \end{matrix} \right. \quad q _ { \operatorname { d o w n } } = - q _ { \operatorname { u p } } .\tag{2}
$$

Each template is mean-centered and normalized to unit $\ell _ { 2 }$ norm, giving q˜. Mean-centering ensures that a constant activation contributes zero, separating temporal change from activation level. The score of window i under template $q$ retains only positive projections, $\begin{array} { r } { \widetilde { s _ { i } ^ { q } } = \mathrm { R e L U } \left( \sum _ { \delta = - w } ^ { w } \tilde { q } ( \delta )   \bar { z } _ { t _ { i } + \delta } \right) } \end{array}$ Window-mean ranking instead uses the mean activation in the window, $\begin{array} { r } { \mu _ { i } = \frac { 1 } { 2 w + 1 } \sum _ { \delta = - w } ^ { w } \bar { z } _ { t _ { i } + \delta } . } \end{array}$

**Score aggregation.** For a fixed event e in rollout $r ,$ let $n$ be the number of its keyframe windows. Event-aligned ranking averages the window scores separately for the pulse, step-up, and step-down templates, then keeps the highest average, $c _ { r }$ . Window-mean ranking averages the window means to obtain $m _ { r }$ . Equation 3 gives both rollout-level scores.

$$
c _ { r } = \operatorname* { m a x } _ { q } \left( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } s _ { i } ^ { q } \right) , \qquad m _ { r } = \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \mu _ { i } .\tag{3}
$$

The same event may appear in several rollouts, each providing scores $c _ { r }$ and $m _ { r }$ . Let $R _ { e }$ be the number of rollouts containing event $e ,$ indexed here by $r   =   1 , \ldots , R _ { e }$ . The event-level scores $c _ { e }$ and $m _ { e }$ average over these rollouts, so each rollout containing the event receives equal weight (Equation 4).

$$
c _ { e } = \frac { 1 } { R _ { e } } \sum _ { r = 1 } ^ { R _ { e } } c _ { r } , \qquad m _ { e } = \frac { 1 } { R _ { e } } \sum _ { r = 1 } ^ { R _ { e } } m _ { r } .\tag{4}
$$

Finally, let M be the number of retained events across the suite and $N _ { e }$ the total number of keyframes belonging to event e across rollouts. The suite-level score $S _ { \mathrm { e v e n t } }$ gives each event equal weight, whereas $S _ { \mathrm { w i n d o w } }$ weights each event by its keyframe count (Equation 5).

$$
S _ { \operatorname { e v e n t } } = \frac { 1 } { M } \sum _ { e = 1 } ^ { M } c _ { e } , \qquad S _ { \operatorname { w i n d o w } } = \frac { \sum _ { e = 1 } ^ { M } N _ { e } m _ { e } } { \sum _ { e = 1 } ^ { M } N _ { e } } .\tag{5}
$$

**Task-mean ranking.** Task-mean ranking does not use events. We pool the timesteps from all rollouts in the suite and reindex them as $t = 1 , \ldots , T$ , where T is their total number. The score in Equation 6 gives every timestep equal weight.

$$
S _ { \mathrm { t a s k } } = \frac { 1 } { T } \sum _ { t = 1 } ^ { T } \bar { z } _ { t } .\tag{6}
$$

For the three score-based rankings, we select the top-K features by suite-level score as the candidate set evaluated in the intervention experiments. When selecting candidates for a single task, we compute the scores using only that task’s rollouts and events.

**Random-alive ranking.** A uniform sample of K features from the set of alive SAE features in the suite, excluding any feature already selected by the other three rankings.

## E Real-Robot Setup

This appendix describes the hardware, sensing, deployment, and logging configuration for the real-robot study in Section 4.4.

## E.1 Hardware, Sensing, and Deployment

The Mobile ALOHA platform [39] controls a single follower arm over a $1 3 . 5 \times 3 0$ in tabletop workspace (Figure 5, left). Two Intel RealSense cameras provide RGB observations at $6 4 0 \times 4 8 0$ and 30 Hz: a wrist-mounted egocentric view on the active arm, and a third-person view from roughly 60 in above the workspace. Policy inputs are joint-position state, images resized to $2 2 4 \times 2 2 4$ , and the natural-language prompt.

We deploy the LoRA-finetuned $\pi _ { 0 . 5 }$ via the OpenPI server/client pattern: a websocket server hosts the policy, and the real-robot client handles sensing and action execution at 30 Hz. Each rollout runs for up to 300 control steps, with the client requesting a new action chunk every 50 steps (matching the chunk horizon $H = 5 0 )$ . At episode start, the arm is interpolated to the first predicted action over 5 s. Between episodes it returns to a captured home pose.

Per-step logs include task and episode identifiers, prompt, executed actions, gripper state, timestamps, and end-effector state (reconstructed via forward kinematics). For interpretability analysis, we record $\pi _ { 0 . 5 }$ action-expert activations during inference and align them to environment timesteps via $t _ { \mathrm { e n v } } = t _ { \mathrm { c h u n k } } + j$ for $j \in \{ 0 , \ldots , H - 1 \}$ . The hardware SAEs are trained on these activations at layers $0 , 5 , 1 1$ , and 17, with 8,192 features, $k = 6 4$ , learning rate $1 0 ^ { - 4 }$ , 15,000 steps, and batch size 40,000.

## E.2 Value-Vector Steering Baseline

We evaluate the value-vector method of Häon et al. [15] using the same fine-tuned $\pi _ { 0 . 5 }$ policy and Mobile ALOHA chip-approach setup as in Section 4.4. For red-, yellow-, and random-vector steering, we keep the instruction fixed as “Approach the chips.” In the prompt-only baselines, we instead use “Approach the red chips.” or “Approach the yellow chips.” and do not modify the policy’s internal activations.

We project rows of the $\pi _ { 0 . 5 }$ PaliGemma backbone’s feed-forward output matrices, with low-rank adaptation weights merged, into token embedding space and select six directions associated with each color, using the seed words red, crimson, scarlet, and reddish for red and yellow, gold, golden, amber, and yellowish for yellow. We compare these directions with six random vectors using the same steering coefficient of 10. Each condition uses 10 rollouts with balanced chip layouts.

Prompt-only baselines produce clearer color-conditioned behavior, while value-vector steering is more variable and overlaps the random-vector baseline (Figure 6). In our experiments, value-vector steering did not consistently shift the robot’s motion toward the corresponding color target.

![](images/page_16_chart_8.jpg)

Figure 6: Value-vector steering preference score $\Delta d = d _ { \mathrm { y e l l o w } } - d _ { \mathrm { r e d } }$ , using minimum distances to the two chip clusters. Positive values indicate closer approach to red and negative values to yellow. Boxes show medians and quartiles across 10 rollouts, and dots mark individual rollouts.

## F Event-Aligned Feature Score Visualization

We examine whether high event-aligned scores are concentrated in a small set of features shared across tasks, or whether different tasks have distinct high-scoring features.

![](images/page_17_image_2.jpg)

Figure 7: Event-aligned score matrices for OpenVLA layer 31. Side strips identify tasks and VLM-assigned manipulation phases.

![](images/page_17_image_4.jpg)

Figure 8: Event-aligned score matrices for the $\pi _ { 0 . 5 }$ PaliGemma backbone (left) and action expert (right). Each matrix stacks events from four suites, identified by side color strips. PaliGemma scores use attention-valid prefix positions (Appendix A).

Figures 7 and 8 show event-aligned score matrices across four LIBERO suites for OpenVLA layer 31, π<sub>0</sub>.5 PaliGemma layers 0, 5, 11, and 16, and action-expert layers 0, 5, 11, and 17. Rows represent event clusters (Section 3.3), and columns represent the top 60 features ranked by maximum event score separately for each suite and SAE. Colors show event-aligned scores on a shared scale across suites for each model, layer, and component. VLM phase annotations are provided only for OpenVLA.

In OpenVLA and the $\pi _ { 0 . 5 }$ PaliGemma backbone, high scores are concentrated in a few features across events, whereas in the action expert they are spread across many features. At action-expert layer 17, high-scoring features vary more across events than at earlier layers.

One hypothesis is that event-related information is initially concentrated in a few features, becomes more broadly distributed during action computation, and is organized into more event-selective features near the action output. Under this interpretation, early action-expert features may participate in shared computations across events, whereas later features may differentiate particular aspects of motion. To examine whether this shared involvement also extends across tasks, Appendix J compares intervention effects on the task used for feature selection and a different task. These heatmaps guide feature discovery, with behavioral effects evaluated through closed-loop zero-out experiments in Section 4.3. Figure 9 shows representative keyframe bundles from the event clusters.

![](images/page_18_image_2.jpg)

Figure 9: This figure shows four representative OpenVLA task-local event clusters. Each row shows one keyframe bundle as a five-frame strip at offsets {−4, −2, 0, 2, 4} around the keyframe timestep, with the cluster’s VLM-assigned phrase and phase label.

## G Zero-Out Failure Examples

Figure 10 shows representative zero-out failures on both architectures: the OpenVLA case disrupts target localization, grasping, and placement, while the $\pi _ { 0 . 5 }$ action-expert case destabilizes the arm trajectory until rollout timeout. Figure 11 reports an additional gallery of paired baseline and zero-out rollout snapshots.

## H Joint Dropout Probe (PaliGemma Backbone)

Joint zero-out of 16 random active PG features (Table 6) shows two patterns. (1) PG is markedly more robust than AE: at layers 5, 11, and 16, even 16 features dropped at once give moderate SR drops, far smaller than the near-total collapses single AE features induce in Table 3. At layer 0, the same dropout is severe, and LIBERO-Goal falls to 8% SR. (2) Within PG, the effect concentrates at early layers and weakens with depth until the same intervention has essentially no effect at layer 16. This trend is consistent with how the action expert reads the prefix: a post-block edit at PG layer ℓ can affect only the keys and values of later prefix layers, so edits at deeper layers reach fewer action-expert layers.

LIBERO-Object, event-aligned f19249 zero-out: pick up the cream cheese and place it in the basket

![](images/page_19_image_1.jpg)

(a) OpenVLA layer 31, event-aligned f19249 on LIBERO-Object pick up the cream cheese and place it in the basket: the baseline succeeds while zero-out fails target localization, grasping, and placement. LIBERO-Spatial, pi0.5 AE L17 f980 zero-out: pick up the black bowl next to the ramekin and place it on the plate

![](images/page_19_image_3.jpg)

(b) $\pi _ { 0 . 5 }$ action-expert layer 17, event-aligned f980 on LIBERO-Spatial pick up the black bowl next to the ramekin and place it on the plate: the baseline completes in 97 steps while zero-out destabilizes the arm and times out at 220 steps.

Figure 10: Representative zero-out failures on both VLA architectures show that the SR drops in Table 3 correspond to visible closed-loop degradation rather than only minor trajectory deviations.

| Suite | PG layer | Baseline SR (%) | Dropout SR (%) | ∆SR (pp) |
| --- | --- | --- | --- | --- |
| LIBERO-Spatial | 051116 | 98.098.098.097.8 | 66.7±6.886.7±3.898.0±1.6100.0±0.0 | -31.3-11.3+0.0+2.2 |
| LIBERO-Object | 051116 | 98.898.898.898.8 | 53.3±4.788.7±7.796.0±1.6100.0±0.0 | -45.5-10.1-2.8+1.2 |
| LIBERO-Goal | 051116 | 97.897.897.896.8 | 8.0±1.679.3±2.596.7±0.996.0±1.6 | -89.8-18.5-1.1-0.8 |
| LIBERO-10 | 051116 | 92.892.892.893.2 | 77.3±2.584.0±3.380.0±7.194.7±0.9 | -15.5-8.8-12.8+1.5 |

Table 6: This table reports closed-loop success after randomly dropping 16 active PaliGemma SAE features. Values are percentages. Dropout SR reports the mean success rate ± standard deviation across three random seeds. ∆SR is computed as $\mathrm { S R _ { d r o p o u t }   -   S R _ { b a s e l i n e } }$ in percentage points. Negative values indicate lower success after intervention.

LIBERO-10, f505 zero-out: put both the alphabet soup and the tomato sauce in the basket

![](images/page_20_image_1.jpg)

Figure 11: Additional rollout snapshots compare baseline and single-feature zero-out runs. Each pair shows the effect of ablating one event-score-selected OpenVLA layer-31 SAE feature. Failures range from localized degradation (poor target localization, mistimed gripper) to larger control changes (e.g., LIBERO-Goal turn on the stove with feature f16646 induces markedly larger arm excursions).

## I Per-Feature Top-K Zero-Out Breakdown

This appendix shows per-feature ∆SR across top-K ranks for all three SAE streams. Figure 12 visualizes the OpenVLA layer-31 and $\pi _ { 0 . 5 }$ PG/AE breakdowns. Table 7 reports the corresponding $\pi _ { 0 . 5 }$ PG and AE per-feature drops in detail. All values are mean $\Delta \mathrm { S R } = \mathrm { \tilde { S R } } _ { \alpha = 0 } - \mathrm { S R } _ { \mathrm { b a s e l i n e } }$ in percentage points, averaged over the four LIBERO suites. Negative values indicate lower success after intervention. Each rank is a separate run that zeroes only the feature at that rank.

![](images/page_21_chart_2.jpg)

![](images/page_21_chart_3.jpg)

![](images/page_21_chart_4.jpg)

Event-aligned Window-mean Task-mean Random-alive

Figure 12: This figure shows per-feature ∆SR (percentage points) under zero-out for the three SAE streams. Left: OpenVLA layer 31 (top-1 to top-5). Middle: $\pi _ { 0 . 5 }$ PG, layer-averaged across {0, 5, 11, 16} (top-1 to top-3). Right: π<sub>0</sub>.5 AE, layer-averaged across {0, 5, 11, 17} (top-1 to top-3). Each panel uses an independent y-scale to preserve within-stream structure.

| Laye | r Ranking | Rank 1 | Rank 2 | Rank 3 |
| --- | --- | --- | --- | --- |
| 0 | Event-aligned Window-mean Task-mean Random-alive | -1.4-1.4-1.4-0.4 | -1.4-1.4+0.1+0.6 | -3.9-1.4-1.4-2.4 |
| 5 | Event-aligned Window-mean Task-mean Random-alive | -2.4-0.4+0.2-0.9 | +0.1-0.9-0.4+0.2 | -0.4-1.9-0.4-0.9 |
| 11 | Event-aligned Window-mean Task-mean Random-alive | -3.4-1.9-4.9-1.9 | -1.4-1.9+0.6-0.9 | -3.4-2.8-4.4-0.4 |
| 16 | Event-aligned Window-mean Task-mean Random-alive | -0.2+0.4-3.1-1.2 | -0.7-0.7-0.7-0.2 | -1.1+0.4-0.7+0.4 |

| Layer Ranking | Rank 1 | Rank 2 | Rank 3 |
| --- | --- | --- | --- |
| 0 Event-aligned | -96.4 | -96.4 | -96.4 |
| Window-mean | -96.4 | -96.4 | -96.4 |
| Task-mean | -96.4 | -96.4 | -96.4 |
| Random-alive | +0.6 | -1.9 | -0.9 |
| 5 Event-aligned | -94.4 | -95.9 | -96.4 |
| Window-mean | -96.4 | -95.9 | -96.4 |
| Task-mean | -96.4 | -95.9 | -96.4 |
| Random-alive | -23.9 | -24.9 | -21.4 |
| 11 Event-aligned | -96.4 | -96.4 | -96.4 |
| Window-mean | -95.9 | -96.4 | -96.4 |
| Task-mean | -96.4 | -96.4 | -96.4 |
| Random-alive | -24.9 | -0.4 | +1.1 |
| 17 Event-aligned | -75.4 | -96.4 | -71.9 |
| Window-mean | -96.4 | -96.4 | -96.4 |
| Task-mean | -96.4 | -96.4 | -96.4 |
| Random-alive | -23.4 | +1.6 | +0.6 |

(a) $\pi _ { 0 . 5 } \; \mathbf { P } \mathbf { G }$ (PaliGemma backbone).

(b) $$\pi _ { 0 . 5 }$ AE$ (action expert).

Table 7: Per-feature $\Delta \mathrm { S R } = \mathrm { S R } _ { \alpha = 0 } - \mathrm { S R } _ { \mathrm { b a s e l i n e } }$ (percentage points) for $\pi _ { 0 . 5 }$ zero-out interventions, broken down across the top-3 features per ranking and averaged over the four LIBERO suites. (a) PG drops stay within roughly 5 pp across all rows. (b) AE event-aligned, window-mean, and task-mean entries cluster near the policy-collapse floor (≈ −96), leaving the differences among the top-3 features largely indistinguishable.

## J Effects of Feature Suppression on Target and Off-Target Tasks

We corrected a task mapping error in the original OpenVLA evaluation and extended the target/offtarget comparison to $\pi _ { 0 . 5 } .$ To test whether event-selected features have task-specific effects, we select the highest-scoring feature from each of 30 sampled LIBERO-10 event clusters per model. We suppress each feature on the task that supplied the cluster (target) and on a different task (off-target),

using 15 initial states per task. We zero out OpenVLA layer-31 features and scale $\pi _ { 0 . 5 }$ action-expert layer-11 features by $\alpha = 0 . 7$ to avoid saturation, following the strength sweep in Figure 4a. For each task, we compare success with unmodified rollouts from the same initial states.

| Model (site, α) | Target SR | Off-target SR | Difference (pp) |
| --- | --- | --- | --- |
| OpenVLA L31, α = 0 | 37.6% (55.3%) | 40.2% (57.6%) | -0.4 [-6.9, 6.0] |
| π<sub>0</sub>.5 <sup>AE</sup> <sup>L11</sup>, α = 0.7 | 70.7% (94.7%) | 70.7% (97.6%) | +2.9 [-1.6, 7.3] |

Table 8: This table compares target and off-target suppression on LIBERO-10. Parentheses give baseline SRs from the same initial states. Difference is target minus off-target SR change, with 95% bootstrap confidence intervals, computed by resampling within each task, in brackets.

The updated results support the same qualitative conclusion as originally reported. Target and offtarget SR drops are similar: 17.8 versus 17.3 percentage points for OpenVLA and 24.0 versus 26.9 for the $\pi _ { 0 . 5 }$ action expert (Table 8). This pattern suggests that many event-selected features participate in manipulation roles shared across tasks, such as reaching, grasping, transport, and release.

## K Comparison with Non-SAE Interventions

We test whether directions obtained without an SAE have similar behavioral effects when the perturbation magnitude matches SAE feature suppression. We evaluate OpenVLA residual layer 31 and the $\pi _ { 0 . 5 }$ action expert at layer 17 on five tasks from each of the four LIBERO suites, with ten initial states per task. The SAEs for this comparison are trained separately, on the same hidden states used to fit PCA and ICA.

We compare six interventions with the unmodified policy (Table 9). Each direction is selected per task before evaluation, from activation traces averaged within each environment step.

**Selected SAE feature.** We select the highest-scoring feature in the full dictionary using eventaligned ranking and scale its activation by $\alpha = 0 . 6$ . The residual-preserving edit in Section 3.5 gives the modified hidden state h<sup>e</sup>.

**Hidden coordinate.** We rank the activation traces of all hidden coordinates and select one coordinate axis.

**PCA direction.** We fit the 64 principal components with largest variance in centered hidden states and rank their projection traces.

**ICA direction.** We whiten the 64 PCA components and fit 64 components with FastICA. We rank their activation traces and use the selected component’s mixing direction in the original hidden space. **Random orthogonal direction.** We use QR decomposition of 64 Gaussian vectors to construct 64 mutually orthogonal unit directions and rank their projection traces.

**Difference in means.** We subtract the mean hidden state outside event windows from the mean inside event windows, giving one direction per task without ranking.

For each non-SAE direction, let v be its selected unit direction, with its sign chosen so that projections are higher on average inside event windows than outside. At the current hidden state h, we compute the magnitude of the counterfactual SAE edit, $\delta = \| \widetilde { \mathbf { h } } - \mathbf { h } \| _ { 2 }$ , and apply the update in Equation 7, recomputing δ at every step.

$$
\mathbf { h } ^ { \prime } = \mathbf { h } - \delta \mathbf { v } .\tag{7}
$$

In the $\pi _ { 0 . 5 }$ action expert, suppressing the selected SAE feature reduces success the most, and every non-SAE direction also reduces success. In OpenVLA, no intervention moves success outside the confidence interval of the unmodified policy.

| Intervention | OpenVLA L31 SR (%) | π<sub>0</sub>.5 <sup>AE</sup> <sup>L17</sup> <sup>SR</sup> (%) |
| --- | --- | --- |
| No edit | 72.0 [66.5, 77.5] | 99.0 [97.5, 100.0] |
| Selected SAE feature | 72.5 [67.0, 78.0] | 77.0 [74.0, 80.0] |
| Hidden coordinate | 71.0 [65.5, 76.5] | 83.0 [81.0, 84.5] |
| PCA direction | 73.0 [67.5, 78.5] | 79.5 [78.5, 80.0] |
| ICA direction | 73.0 [67.5, 78.5] | 84.0 [82.5, 85.0] |
| Random orthogonal | 70.5 [65.0, 76.0] | 89.0 [86.0, 91.5] |
| Difference in means | 72.5 [67.0, 78.0] | 90.5 [87.5, 93.0] |

Table 9: Success rates when SAE and non-SAE directions are edited with matched perturbation norms, with 95% bootstrap confidence intervals in brackets. Each model is evaluated on 20 tasks with ten initial states per task, and SAE suppression uses $\alpha = 0 . 6$

## L Ranking and SAE Stability

**Sampling and clustering stability.** We test whether changing the rollout sample changes which features rank highly on LIBERO-Spatial, keeping each SAE fixed. With event clusters fixed, we draw rollout samples with replacement within each task and recompute the rankings 1,000 times. In a second test, we randomly retain 80% of the rollouts from each task and repeat both clustering and ranking, doing this 200 times. We compare each resulting ranking with the ranking computed from all original rollouts.

Rankings change little in both tests, with PaliGemma rankings changing the least (Table 10). For the action expert, however, similar overall rankings do not always select the same top features: the new top-3 typically includes 2 of the original top-3 features.

<table><tr><td rowspan="2">Model/component</td><td rowspan="2">K</td><td colspan="2">Fixed clusters</td><td colspan="2">Reclustering</td></tr><tr><td>Spearman</td><td>Top-K retained</td><td>Spearman</td><td>Top-K retained</td></tr><tr><td>OpenVLA layer 31</td><td>5</td><td>0.989</td><td>5 [4, 5]</td><td>0.994</td><td>5 [4, 5]</td></tr><tr><td>PaliGemma layer 5  $\pi _ { 0 . 5 }$ </td><td>3</td><td>0.997</td><td>3 [3, 3]</td><td>0.999</td><td>3 [3, 3]</td></tr><tr><td>π0.5 action expert layer 17</td><td>3</td><td>0.951</td><td>2 [2, 3]</td><td>0.977</td><td>2 [2, 3]</td></tr></table>

Table 10: Event-aligned ranking stability on LIBERO-Spatial. The table reports median values over repeated sampling. Top-K retained counts how many original top-K features are selected again, with brackets showing the middle 95% of results.

**SAE training stability.** We train 3 SAEs with different random seeds on LIBERO-Goal at each of two sites: OpenVLA layer 31 and the $\pi _ { 0 . 5 }$ action-expert layer 17. For OpenVLA, FVE ranges from 0.9950 to 0.9951, mean $L _ { 0 }$ from 64.48 to 64.75, and the alive-feature fraction from 9.6% to 10.3%. For the action expert, the corresponding ranges are 0.9602–0.9608, 63.96–64.00, and 94.4%–95.5%. We also evaluate one SAE per site with a reconstruction-only hook. OpenVLA achieves a Hooked SR of 38%, compared with a Raw SR of 65%. The action expert achieves 95%, compared with 97%. To further assess variation across training seeds, we additionally evaluate separately trained SAEs and the unmodified policy on the same 100 LIBERO-Goal task and initial-state assignments. Hooked SR is $3 2 \pm 2 . 6 \%$ for OpenVLA and 98 ± 1.0% for the action expert (mean ± standard deviation across training seeds). The corresponding Raw SRs are 76% and 98%, respectively. Offline diagnostics and Hooked SR therefore remain stable across training seeds.

We assess ranking stability across SAE training seeds. Sparse decompositions are not unique: one SAE may represent a direction with a single feature, while another represents it with several correlated features [10, 20, 27]. We therefore match features across SAEs by their decoder directions and compare their event-aligned rankings. Across seed pairs, 0–2 of the top-5 features match. Across the 10 LIBERO-Goal tasks, the median pairwise Spearman correlation is 0.917 (range 0.903–0.923) for OpenVLA and 0.891 (range 0.873–0.920) for the action expert. We further test whether the action-expert suppression in Section 4.3 persists on new initial states and with independently trained SAEs. The original LIBERO-Goal experiment evaluated five initial states per task. Here we use ten new initial states per task, giving 100 task and initial-state assignments that are also disjoint from those used for ranking. We use the original $\pi _ { 0 . 5 }$ action-expert layer-17 SAE and two additional SAEs trained with different random seeds. For each SAE, we independently select its top-3 features and evaluate each feature’s zero-out alongside the unmodified policy on these assignments. For the original SAE, selection recovers the same top-3 features, and the two features that previously caused complete failure again give 0% SR. Across the three SAEs, mean SR reductions range from 67.0 to 88.7 percentage points, compared with 69.4 points on LIBERO-Goal in the original experiment. The action-expert suppression effect therefore persists on new initial states and across independently trained SAEs.

## M Finite-Window Feature Suppression

The experiments in Section 4.3 apply feature edits throughout each rollout. Persistent perturbations may accumulate and drive the policy toward states rarely visited during unmodified rollouts. We compare full-rollout suppression with suppression in shorter windows to examine how intervention timing and duration affect task success.

We test the $\pi _ { 0 . 5 }$ action expert at layer 17 on three tasks from each of four LIBERO suites. Each task uses 15 initial states where the unmodified policy succeeds and one top-ranked feature selected by event-aligned ranking (Section 3.4). All interventions use $\alpha   =   0$ . Windows are fixed before intervention using the corresponding successful unmodified rollout as a reference. Table 11 compares five conditions.

**Before completion (10 steps).** We suppress the selected feature in a window ending at reference task completion, with a planned duration of 10 environment steps.

**Before completion (30 steps).** We extend this window backward to 30 steps, keeping its endpoint and the selected feature unchanged.

**Earlier (30 steps).** We choose a 30-step interval entirely before the final 30-step window, maximizing summed activation of the selected feature in the reference rollout. We suppress the feature within this earlier interval.

**Full rollout.** We suppress the same selected feature throughout the rollout.

**Random (30 steps).** We suppress one fixed random feature per suite in the same final 30-step window used for the selected feature.

<table><tr><td>Suite</td><td>Task ID</td><td colspan="2">Before completion</td><td>Earlier</td><td>Full rollout</td><td>Random</td></tr><tr><td></td><td></td><td>10 steps</td><td>30 steps</td><td>30 steps</td><td></td><td>30 steps</td></tr><tr><td>Spatial</td><td>1</td><td>53.3%</td><td>46.7%</td><td>0.0%</td><td>0.0%</td><td>100.0%</td></tr><tr><td></td><td>5</td><td>86.7%</td><td>73.3%</td><td>33.3%</td><td>0.0%</td><td>100.0%</td></tr><tr><td>Object</td><td>7</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>100.0%</td></tr><tr><td></td><td>1</td><td>100.0%</td><td>93.3%</td><td>73.3%</td><td>0.0%</td><td>100.0%</td></tr><tr><td></td><td>5</td><td>86.7%</td><td>60.0%</td><td>6.7%</td><td>0.0%</td><td>86.7%</td></tr><tr><td></td><td>7</td><td>100.0%</td><td>100.0%</td><td>86.7%</td><td>0.0%</td><td>100.0%</td></tr><tr><td>Goal</td><td>1</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>100.0%</td></tr><tr><td></td><td>5</td><td>80.0%</td><td>40.0%</td><td>80.0%</td><td>0.0%</td><td>100.0%</td></tr><tr><td>LIBERO-10</td><td>7</td><td>93.3%</td><td>93.3%</td><td>26.7%</td><td>0.0%</td><td>100.0%</td></tr><tr><td></td><td>1</td><td>66.7%</td><td>33.3%</td><td>80.0%</td><td>0.0%</td><td>93.3%</td></tr><tr><td></td><td>5</td><td>40.0%</td><td>13.3%</td><td>13.3%</td><td>0.0%</td><td>26.7%</td></tr><tr><td></td><td>7</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>0.0%</td><td>93.3%</td></tr><tr><td>Mean</td><td></td><td>83.9%</td><td>71.1%</td><td>58.3%</td><td>16.7%</td><td>91.7%</td></tr></table>

Table 11: Task success under full and windowed feature suppression $( \alpha = 0 )$ in the $\pi _ { 0 . 5 }$ action expert at layer 17. Each entry uses 15 initial states on which the unmodified policy succeeds. Window durations denote planned environment steps. Task IDs are zero-based within each suite.

From Table 11, we observe that intervening at different stages of a rollout can produce different effects on task success. Across the tested tasks, full-rollout suppression is more disruptive on average than finite-window suppression. These observations motivate future work on adaptive steering that adjusts intervention timing and duration to the policy’s ongoing behavior.

## N Effects of Feature Edits on Robot Motion

We report additional experiments conducted during the rebuttal phase on object lift and end-effector motion. The lift experiments use different SAEs and features from those in Figure 4b. We vary the activation scale from 0× to 2× for two features selected from event-aligned rankings at π<sub>0</sub>.5 action-expert layer 5: feature 21 on LIBERO-Goal “put the bowl on the stove” and feature 628 on LIBERO-Object “pick up the milk and place it in the basket.” At each scale, we measure the maximum height each object is lifted on the same 30 previously unused initial states per task.

For feature 21, bowl lift shows an overall upward trend as the scale increases through 1.5× (Holmadjusted $p = 2 \times 1 0 ^ { - 5 } )$ , but does not increase at every scale (Table 12). At 1.5×, maximum bowl lift is 0.945 cm higher than with no intervention (95% CI [0.431, 1.458]) and 2.244 cm higher than when a random feature is amplified by the same factor ([1.621, 2.825]), with no reliable changes in task success, timeout, or trajectory instability. At the same scale, amplifying feature 628 increases milk lift over no intervention but not over amplification of a random feature (−0.398 cm, [−0.825, 0.021]). Together with the main-text experiments, these results show that feature amplification can adjust robot motion, while reliably selecting a feature and scale for a desired change remains an open problem.

| Scale | Bowl lift vs. 1× (cm, 95% CI) | SR |
| --- | --- | --- |
| 0× | -14.080 [-14.464,-13.676] | 0/30 |
| 0.5× | -0.461 [-0.944,0.035] | 29/30 |
| 1× (unchanged) | 0 | 30/30 |
| 1.5× | +0.945 [0.431,1.458] | 29/30 |
| 2× | +0.594 [0.092,1.106] | 30/30 |

Table 12: Maximum bowl lift under scaling of $\pi _ { 0 . 5 }$ action-expert layer-5 feature 21 on LIBERO-Goal “put the bowl on the stove,” relative to the same initial state with no intervention. Each scale uses 30 previously unused initial states.

**End-effector motion.** In OpenVLA layer 31 on LIBERO-Spatial, we measure how far the endeffector trajectory deviates from the unmodified rollout on the same task and initial state. Across 250 feature–episode pairs per group, zeroing event-aligned features causes 5.37 cm more deviation than zeroing random-alive features (95% CI [4.69, 6.09]). Among rollout pairs where both the unmodified and edited rollouts succeed, mean deviation is 4.47 cm for event-aligned features and 1.84 cm for random-alive features, computed over each group’s successful pairs. Feature edits can therefore change the trajectory even when the task succeeds. Our zero-out results show that changing a feature can change policy behavior, but do not establish that the feature alone produces its assigned behavior.

**Amplification under an unrelated instruction.** The lift experiments above adjust a motion the policy already performs. To test whether amplification can produce the motion without the task instruction, we use an unrelated non-manipulation instruction. The unmodified policy still completed “put the bowl on the stove” in 9 of 30 LIBERO-Goal rollouts. Amplifying feature 21 did not increase bowl lift over no intervention (−4.124 cm, 95% CI [−7.090, −1.074]) or over the mean of ten matched random features for each initial state (+0.587 cm, [−1.094, 2.335]). We therefore do not claim instruction-free induction.

## O Success Prediction and Hook-Site Comparison

**Success predictability of mean-pooled SAE codes in OpenVLA.** As a static sanity check on top of the reconstruction results in Section 4.1, we ask whether mean-pooled SAE activations carry rollout-level outcome information. For each rollout we form $\begin{array} { r } { \bar { z } = ( 1 / T ) \sum _ { t = 1 } ^ { T } z _ { t } \in \mathbb { R } ^ { m } } \end{array}$ and train an L<sub>2</sub>-regularized logistic-regression probe to predict the binary success label with 5-fold stratified cross-validation. Table 13 compares the SAE probe against raw hidden states, task-identity, and shuffled labels. The picture is consistent with reconstruction fidelity: SAE codes retain behaviorally-relevant signal but are not lossless.

**Behavioral comparison of intervention hook sites.** We also compare two natural SAE hook sites on OpenVLA LIBERO-Spatial layer 31: the MLP output (after the MLP block) and the residual stream (after the residual addition; used throughout the main paper). Table 14 reports Hooked SR alongside Zero-out SR. The MLP-output SAE preserves higher fidelity while the residual-stream SAE yields a larger SR drop under zero-out. We use the residual stream for the main experiments, given our focus on behavioral sensitivity to single-feature edits, consistent with work on residual-stream SAEs in language models [21, 7] and VLAs [17, 14].

| Suite | SAE | Raw hidden | Task-id only | Shuffled labels |
| --- | --- | --- | --- | --- |
| LIBERO-Spatial | 0.794 | 0.976 | 0.550 | 0.498 |
| LIBERO-Object | 0.926 | 0.942 | 0.636 | 0.498 |
| LIBERO-Goal | 0.837 | 0.896 | 0.627 | 0.576 |
| LIBERO-10 | 0.791 | 0.893 | 0.538 | 0.484 |

Table 13: Balanced accuracy of trajectory-level success-prediction probes (5-fold cross-validation).

| Hook site | Layer | Hooked SR ↑ | Zero-out SR ↓ |
| --- | --- | --- | --- |
| MLP output | 31 | 0.83 ± 0.17 | 0.752 ± 0.060 |
| Residual stream | 31 | 0.67 ± 0.25 | 0.516 ± 0.272 |

Table 14: Behavioral comparison of SAE intervention sites on LIBERO-Spatial. Hooked SR is mean $\pm   \mathrm { S D }$ across tasks (10 rollouts per task). Zero-out SR is mean ± SD across the top-5 event-aligned features, each zeroed separately $( \alpha = 0 )$ with 5 rollouts per task.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The claims in the abstract and Section 1 are empirically supported by the experiments in Section 4.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes]

Justification: Section 5 discusses limitations in isolating individual behavioral variables, interpreting SAE feature semantics, and evaluating behavior with binary success. The cost of closed-loop rollouts also limits test coverage.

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

## Answer: [N/A]

Justification: The paper presents an empirical pipeline and intervention study and contains no theoretical results requiring assumptions or proofs.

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

Justification: The pipeline is described in Section 3, with hyperparameters and per-stream details in the appendices. We use openly available pretrained policies (OpenVLA, π<sub>0</sub>.5) and the open LIBERO benchmark.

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

Answer: [Yes]

Justification: Code, intervention scripts, and links to trained SAE checkpoints are publicly available at [https://github.com/xc-j/Event-SAE](https://github.com/xc-j/Event-SAE). The underlying pretrained policies (OpenVLA, π<sub>0</sub>.5) and the LIBERO benchmark are already openly available.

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

Justification: Setup is described in Section 4.1, with full hyperparameters and configurations in the appendices (SAE training, clustering, VLM prompt, real-robot setup).

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: Standard deviations are reported in Figure 5, Tables 1, 6, and 14, and Appendix L. Confidence intervals are reported in Figure 4, Tables 8 and 9, and Appendix N. Table 10 reports central 95% ranges of top-K retention over repeated sampling.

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

Justification: Appendix A reports NVIDIA A100 GPUs, a few GPU-hours of training per SAE, and rollout budgets for the main experiments.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: The research conforms with the NeurIPS Code of Ethics. It uses publicly available models and benchmarks. The real-robot study runs in a controlled lab setting with no human subjects or personally identifying data.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: Our work is among the early studies of mechanistic interpretability in VLA policies. Positive impacts include better understanding of robot policies and the potential to adjust robot behavior through feature-level interventions, which may support more transparent control and safer deployment. Potential negative impacts include safety risks from poorly tuned interventions, which can produce large robot motions (Section 4.4).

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

Justification: The paper does not release high-risk generative models or scraped datasets. Released artifacts are interpretability tooling for existing public VLA policies (OpenVLA, π<sub>0</sub>.5).

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: All external assets (pretrained policies OpenVLA and π<sub>0</sub>.5, the SigLIP vision encoder, the LIBERO benchmark, the AWE algorithm, and the Mobile ALOHA hardware platform) are cited at first use and used in accordance with their original licenses.

## Guidelines:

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

Justification: The public repository at [https://github.com/xc-j/Event-SAE](https://github.com/xc-j/Event-SAE) provides training configurations, usage instructions, license information, and links to trained SAE checkpoints.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing or research with human subjects.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

## Answer: [N/A]

Justification: The paper does not involve research with human subjects, so no IRB approval is required.

## Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

## Answer: [Yes]

Justification: We use a vision-language model (gemini-3.1-pro-preview) to assign phrase and phase labels to event clusters. The labels are visualization aids and do not feed the SAE feature ranking. Details and the prompt template are in Appendix C.

## Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.