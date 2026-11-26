# Localize Any Object in X-Ray Security Scans without Human Annotation

**Yaqi Cai**<sup>1</sup>**, Mingxuan Liu**<sup>1</sup>**, Lorenzo Vaquero**<sup>2</sup>**, Ning Wang**<sup>3</sup>**, Nan Pu**<sup>4</sup>, **Feng Xue**<sup>1∗</sup>**, Elisa Ricci**<sup>1,2</sup>**, Nicu Sebe**<sup>1 1</sup>University of Trento <sup>3</sup>Dalian University of Technology <sup>2</sup>Fondazione Bruno Kessler <sup>4</sup>Hefei University of Technology

![](images/page_0_image_2.jpg)

Figure 1: Any-object localization in X-ray screening. Top: Point-prompted segmentation on challenging X-ray cases, including hazard objects, unseen objects, common objects with diverse shapes, multi-part instances, and highly transparent items. The green dot indicates the point prompt. Different colors denote predicted masks. Bottom: Radar plots of AP50, AP75, and $\mathbf { \hat { A } P _ { 5 0 } ^ { 9 5 ^ { \circ } } }$ on six benchmarks (Det-Compass, CLCXray, DvXray, PIXray, HiXray, PIDray), comparing SAM2, SAM3, UnSAMv2, and LAO-X (Ours). LAO-X consistently achieves the strongest performance.

## Abstract

Universal object localization in X-ray security inspection is critical for automated threat detection in safety-critical venues. However, unlike everyday RGB images that dominate web-scale visual data, X-ray scans exhibit distinct color patterns, ambiguous boundaries, and compositional structures caused by volumetric superposition. These gaps hinder the direct zero-shot transfer of dense perception foundation models trained on web-scale RGB data. Moreover, annotated X-ray data is scarce and requires expert labeling, limiting both the training of generalizable X-ray native models and the adaptation of RGB foundation models for X-ray data via fine-tuning. Given these challenges, the bright promise of highly generalizable perception models, enabled by data scaling laws in the RGB domain, remains largely out of reach for X-ray inspection. To this end, we introduce LAO-X, a self-supervised adaptation framework that Locates Any Object in X-ray scans using diverse synthesized image–annotation pairs with granularity-aware supervision. LAO-X first designs a saliency-guided X-ray object mining module to separate diverse object instances, which are then used for physics-guided synthesis in the absorbance domain. LAO-X further incorporates an occlusion-controlled curriculum strategy to fine-tune a Segment Anything Model 2 (SAM2) localizer, progressively adapting it to X-ray scans with increasing object counts and overlap levels. Experiments on six X-ray benchmarks show that LAO-X substantially improves category-agnostic localization, achieving 2% to 23% mAP gains over SAM2 and X-ray specific baselines in heavily cluttered scenarios, entirely without human-annotated labels. Code is available at [https://github.com/yaqicai/LAO-X.](https://github.com/yaqicai/LAO-X)

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>corresponding author</span></small>

## 1 Introduction

X-ray security screening is a critical safeguard for detecting concealed dangerous items in safetysensitive scenarios, such as airports and large public events [37]. Although X-ray imaging enables non-intrusive inspection, it still relies on well-trained professionals to manually examine cluttered and overlapping contents. The consistent expansion of global mobility and logistics poses the demand for fast and reliable inspection systems, challenging operational efficiency. Meanwhile, advances in manufacturing technologies facilitate the creation of irregular and previously unseen threats (e.g., 3D-printed weapons), further complicating generalized object detection [11].

Traditional automated X-ray screening methods typically rely on fully-supervised detectors [6, 20, 27] trained on pre-defined categories. However, the high cost of expert annotation limits the diversity of object categories and scanning scenes, making these models brittle to unknown objects and domain shifts across scanners. In contrast, RGB vision has entered the foundation-model era, with methods such as the Segment Anything Model (SAM) series [4, 17, 32] pre-trained at scale to learn transferable objectness priors and segment “anything” in a zero-shot manner. However, such RGB-based foundation models remain unreliable on X-ray imagery, where surface textures and visible boundaries are replaced by density cues, transparency, and projective superposition (Fig. 1).

The generalized localization capability of SAM-based foundation models is derived from diverse objects and comprehensive mask annotations in large-scale RGB datasets. In X-ray security screening, however, acquiring scans requires specialized equipment, and exhaustively annotating existing scans is impractical due to clutter, weak boundaries, severe overlap, and scanner-dependent appearance. As a result, existing X-ray datasets lack the category diversity and dense mask supervision required to train a generalized localizer from human annotations. At the same time, directly reusing RGB objectness priors is insufficient, since X-ray objects are not defined by visible surfaces alone but by projected density patterns under physical superposition. Facing these challenges, a central question arises: Can we adapt the “localize any object” capability of RGB foundation models to X-ray security screening without manual X-ray training annotations?

We answer this question with **LAO-X**, a self-supervised framework for Locating Any Object in X-ray scans. LAO-X adapts the base localizer SAM2 [32] to the X-ray modality using physicsguided pseudo samples generated and annotated entirely from unlabeled X-ray data. The adaptation requires no manually annotated X-ray masks, boxes, points, or category labels, while leveraging CLIP, CutLER, and SAM2 as generic pretrained priors. Specifically, LAO-X first mines salient foreground regions from unlabeled classification scans and extracts object-centric masks to construct an X-ray object bank. Then, we design physics-guided X-ray inspection synthesis to recompose the mined objects into controllable scenes in accordance with the Beer–Lambert law [38]. Since a synthesized X-ray object can provide both a reliable local component and a holistic instance extent, we organize the generated pseudo masks along a local-to-holistic granularity scale: holistic instance masks supervise object-level localization, while over-segmented local component masks provide complementary fine-structure supervision under weak boundaries and overlap. Finally,

LAO-X trains a granularity-conditioned SAM2 [45] under an occlusion-controlled curriculum [9], progressively increasing scene complexity from sparse objects to severe superposition. This design converts unlabeled X-ray scans into structured, physics-aware supervision, enabling stable categoryagnostic localization on real scans without manual labels. Extensive experiments on X-ray security screening datasets demonstrate the superiority of LAO-X. Our method achieves state-of-the-art performance in both mAP and AR, surpassing baselines such as SAM3 [4] and domain-specific open-vocabulary detectors like RAXO [12] by up to **23.48%** points across objects from over 300 categories. Qualitatively, LAO-X produces cleaner boundaries under complex attenuation and recovers finer structures across multi-scale threats. Overall, our contributions are threefold:

• We address an underexplored foundation for X-ray security perception: localizing objects before recognizing them. Unlike closed-set or open-vocabulary detectors that rely on predefined or prompted semantics, our setting targets category-agnostic X-ray objectness without category names, text prompts, visual exemplars, or target-domain annotations.

• We propose a systematic X-ray synthesis-and-labeling pipeline that converts unlabeled scans into physics-consistent image-annotation pairs. It mines object-centric regions, recomposes them in the Beer-Lambert absorbance domain, and generates structured local-to-holistic pseudo masks without human labels.

• We evaluate LAO-X on six test-only X-ray benchmarks to assess cross-dataset generalization from unlabeled source scans. without manual X-ray training annotations, LAO-X achieves stronger category-agnostic localization than promptable foundation models and self-supervised segmentation baselines, and also transfers effectively to threat-item benchmarks.

## 2 Related Work

**Object Detection in X-Ray Security Screening.** Conventional automated X-ray security inspection methods typically follow a fully supervised paradigm [6, 20, 27]. These methods operate under a closed-set assumption [35, 40, 42], which learn to localize predefined categories from expert annotations. However, existing benchmarks such as CLCXray [46] and PIXray [26] contain fewer than 20 categories, largely due to the high cost of annotating complex X-ray scans with severe overlap. As a result, fully supervised methods often exhibit limited generalization when encountering out-of-distribution objects and scenes. To address evolving object distributions in luggage screening, recent works explore open-vocabulary detection with large-scale vision-language models such as CLIP [31]. OVXD [23] adapts CLIP to X-ray imagery using three learnable adapters that aggregate visual cues. RAXO [12] replaces the text-based classifiers of RGB detectors with X-ray visual class descriptors built from in-house and web-retrieved samples. X-SSL [29] combines zero-shot proposals, multimodal clustering, and knowledge distillation for self-supervised threat localization. Despite covering broader categories, open-vocabulary methods still require category names or visual exemplars at inference time. In contrast, our LAO-X enables category-agnostic object localization in X-ray images by learning localization priors from physics-guided synthesized samples. By removing the dependence on text prompts, web retrieval, and target-domain annotations, LAO-X shifts the focus from semantic recognition to physics-grounded localization under X-ray superposition.

**Foundation Models for Universal Localization.** Promptable segmentation foundation models have reshaped generic object localization. The Segment Anything Model (SAM) [17] and its variants (SAM2 [32], SAM3 [4]) achieve strong zero-shot, class-agnostic segmentation by converting sparse prompts (e.g., points) into masks, benefiting from large-scale pre-training, such as on SA-1B [17] (11M images, 1B masks). Despite strong generalization on natural images, SAM becomes unreliable under extreme object superposition, weak boundaries, and low-density materials [13]. A common solution involves domain adaptation via supervised fine-tuning or lightweight adapters [7, 8, 22], but these methods require substantial labeled data, which is impractical for X-ray imagery. Recent works explore multi-granularity segmentation [19, 47] and unsupervised signals for foundation models [45]. However, their assumptions remain largely rooted in RGB imagery, where object boundaries and part-whole structures are visually separable. This highlights the need for localization priors that are not only category-agnostic, but also aware of the physics-induced structural ambiguities of X-ray imaging.

![](images/page_3_image_0.jpg)

Figure 2: Overview of LAO-X. Giving an unlabeled X-ray scan, we first extract foreground objects to build an item bank. Then synthesize and annotate images with randomly sampled objects to simulate realistic X-ray overlapping. Finally, we train the model with an occlusion curriculum, which enables multi-granularity localization on X-ray images without manual labels.

**Self-Supervised Segmentation and Pseudo-Labeling.** Self-supervised visual features, especially those from ViTs, often exhibit object-aligned structures and have been widely used for label-free segmentation and proposal generation [5, 30, 36]. CutLER [43] leverages normalized cuts [34] to discover object masks, while SOHES [3], UnSAM [44], and UnSAMv2 [45] further learn multi-granularity predictions from hierarchical pseudo-labels generated through divide-and-conquer pipelines. These methods provide useful unsupervised signals, but they largely rely on RGB-style appearance grouping and visible-surface objectness. Such assumptions are poorly suited to X-ray scans, where objects are projected through nonlinear attenuation and multiple items may occupy the same pixels. Rather than discovering objects directly from arbitrary cluttered scans, LAO-X constructs self-supervision from mined salient X-ray objects and uses a physics-guided generator to synthesize superposed training samples.

## 3 Method

As shown in Fig. 2, LAO-X consists of three main components. First, we develop a **saliency-guided X-ray object mining** module to localize foreground objects from unlabeled scans by contrasting instance-specific regions against trivial backgrounds, thereby deriving an X-ray object bank of object-centric samples. Then, we propose **physics-guided X-ray inspection synthesis and labeling** to synthesize cluttered baggage scans with physics-guided density, which been further annotated with holistic–part pseudo labels. Finally, we introduce a **granularity supervision with occlusioncontrollable training** framework to fine-tune a granularity-conditioned model with the synthesized data in an curriculum manner to enable universal object localization in realistic X-ray scenes. Overall, LAO-X is fully automatic and self-supervised, requiring no manual annotations.

## 3.1 Saliency-guided X-ray Object Mining

The variation of objects is the core for training models of universal object localization in X-ray scans. However, standard unsupervised object discovery (e.g., MaskCut [43]) often fails to capture such objectness since faint, low-attenuation items blend into the background, while complex objects with high intensity variations appear fragmented. Thus, following MuSc [21], we propose Saliency-guided X-ray Object Mining (SXOM) to separate foreground object of various density and structures via a saliency scoring mechanism, and further enhanced by Dual-Gated Saliency Masking (DGSM) (See the top of Fig. 2).

Specifically, let $\mathcal { T } = \{ T _ { n } \} _ { n = 1 } ^ { | \mathcal { T } | }$ be an unlabeled X-ray dataset where each sample $T _ { n } = ( \mathbf { H } _ { n } , \mathbf { L } _ { n } , I _ { n } )$ consists of the high-energy density map $\mathbf { H } _ { n }$ , the low-energy density map $\mathbf { L } _ { n }$ , and a pseudo-RGB image $I _ { n }$ that obtained by mapping densities to color. We first extract patch features $\stackrel { \mathbf { \Gamma } } { P _ { n } } \stackrel { \mathbf { \Gamma } } { = } \{ p _ { n } ^ { m } \} _ { m = 1 } ^ { M }$ using a frozen encoder $\widetilde { \phi ( \cdot ) } : \widetilde { \mathbb { R } ^ { H \times W \times 3 } } \to$ Rd×d×M . Then, to quantify the objectness, we define the saliency score as the average of the smallest $K = \lceil X \cdot ( | \mathcal { T } | - \dot { 1 } ) \rceil$ distances between patch features:

$$
s _ { n } ^ { m } = \frac { 1 } { K } \sum _ { i = 1 } ^ { K } \big ( \mathsf { s o r t } ( d _ { n , k } ^ { m } ) _ { k \neq n } \big ) _ { i } , \; d _ { n , k } ^ { m } = \operatorname* { m i n } _ { 1 \leq j \leq M } \| p _ { n } ^ { m } - p _ { k } ^ { j } \| _ { 2 } ,\tag{1}
$$

where $d _ { n , k } ^ { m }$ is the the nearest neighbor for patch feature $p _ { n } ^ { m }$ in image $I _ { k }$ .

consequently, we upsample these scores into an image-level saliency map $S _ { n } \in [ 0 , 1 ] ^ { H \times W }$ , which reveal the location of foreground objects. However, the raw saliency maps are often coarse due to internal object heterogeneity and density variation. Hereby, we propose a Dual-Gated Saliency Masking (DGSM) module to refine $S _ { n }$ via two sigmoid-based gates with thresholds $\tau _ { 1 } , \tau _ { 2 } ;$

$$
G _ { \tt s h a r p } = \sigma ( k \: \cdot \: ( S _ { n } - \tau _ { 1 } \operatorname* { m a x } S _ { n } ) ) , \quad G _ { \tt s o f t } = \sigma ( k \: \cdot \: ( S _ { n } - \tau _ { 2 } \operatorname* { m a x } S _ { n } ) ) .\tag{2}
$$

$G _ { \mathrm { s h a r p } }$ identifies confident object cores, while $G _ { \mathrm { s o f t } }$ captures the broader extent. We fuse these into an adaptive weight map $\begin{array} { r } { W _ { n } = \frac { 1 } { 2 } ( \mathrm { n o r m } ( S _ { n } ^ { 3 } \odot G _ { \mathrm { s o f t } } ) + G _ { \mathrm { s h a r p } } ) } \end{array}$ , where the cubic term $S _ { n } ^ { 3 }$ suppresses remaining background noise. We then generate a saliency-enhanced image $I _ { n } ^ { \mathrm { f u s e } } = ( I _ { n } + C _ { n } ) \mathop { \odot } _ { \sim } W _ { n } ,$ making the foreground significantly more distinct for better mining, where $C _ { n } \; \stackrel { \frown } { \in } \; [ 0 , 1 ] ^ { H \times W \times \vdots }$ 3 denotes the JET-colorized heatmap of the saliency map $S _ { n }$

With the enhanced X-ray image, we can easily extract a clean instance mask $Y _ { n }$ by adopting any off-the-shelf segmenter $\psi ( \cdot )$ . Finally, we crop all aligned modalities to form an **X-ray Item Bank** $\mathcal { B } = \left\{ \mathcal { O } _ { n } \right\} _ { n = 1 } ^ { | \mathcal { B } | }$ , where each entry is a quadruple:

$$
\mathcal { O } _ { n } = ( \mathbf { H } _ { n } \odot Y _ { n } , \mathbf { L } _ { n } \odot Y _ { n } , I _ { n } \odot Y _ { n } , Y _ { n } ) = ( \hat { \mathbf { H } } _ { n } , \hat { \mathbf { L } } _ { n } , \hat { I } _ { n } , Y _ { n } ) .\tag{3}
$$

This bank B serves as the source for the controllable synthesis and pseudo-labeling described in Sec. 3.2, which contains dual-energy density maps $( \hat { \mathbf { H } } , \hat { \mathbf { L } } )$ and an isolated object in pseudo-RGB image Î with the corresponding mask Y

## 3.2 Physics-guided X-ray Inspection Synthesis and Labeling

Real baggage scans are heavily cluttered: objects overlap extensively, and their appearance changes follow X-ray transmission physics rather than alpha blending. Moreover, manually fully annotate Xray images is impractical due to the characteristics of X-rays, such as volume superposition, blurred boundaries, and low-attenuation targets. Hence, we propose a Physics-guided X-ray Inspection Synthesis and Labeling (PXISL) process to simulate the real-world X-ray imagery with the X-ray item bank B. PXISL provides physics-guided density superposition and multi-granular holistic–part pseudo labels for both object-level and complementary fine-structure supervision to train LAO-X.

Given the X-ray item bank B, we synthesize a cluttered scan by placing N sampled items $\{ \mathcal { O } _ { i } | \mathcal { O } _ { i } \in$ $\mathcal { B } \} _ { i = 1 } ^ { N }$ onto a real background $( \mathbf { H } ^ { \mathsf { b g } ^ { \cdot } } , \mathbf { L } ^ { \mathsf { b g } } )$ . For each sampled item, we generate a placement transform $\mathcal { I } _ { i }$ with controllable position and random data augmentation. Hence, the canvas-aligned maps is defined as: $( \bar { \mathbf { H } } _ { i } , \bar { \mathbf { L } } _ { i } , \bar { Y } _ { i } ) = \mathcal { J } _ { i } ( \hat { \mathbf { H } } _ { n _ { i } } , \hat { \mathbf { L } } _ { n _ { i } } , Y _ { n _ { i } } )$ , where $\bar { Y } _ { i }$ indicates the placed region on the canvas. To simulate the realistic X-ray scans, we project the density into the absorbance domain following the Beer–Lambert law [38], i.e., absorbance is additive in log-transmittance for overlap. For each density map $e \in \{ H , L \}$ , we convert intensities to absorbance:

$$
A _ { e } ^ { \mathsf { b g } } = - \log \biggl ( \frac { e ^ { \mathsf { b g } } } { \alpha } + \epsilon \biggr )   , \quad A _ { e } ^ { ( i ) } = - \log \Bigl ( \frac { \bar { e } _ { i } } { \alpha } + \epsilon \Bigr )   ,\tag{4}
$$

where $\bar { e } _ { i } \in \{ \bar { H } _ { i } , \bar { L } _ { i } \}$ , α is the incident intensity, and ϵ is a small constant. The overall intensities is calculated by converting the composite absorbance:

$$
A _ { e } ^ { \tt s y n } = A _ { e } ^ { \tt b g } + \sum _ { i = 1 } ^ { N } \Big ( \bar { Y } _ { i } \odot A _ { e } ^ { ( i ) } \Big ) , \qquad e ^ { \tt s y n } = \alpha \operatorname { e x p } ( - A _ { e } ^ { \tt s y n } ) .\tag{5}
$$

Finally, we render the pseudo-RGB visualization as $I ^ { \mathrm { s y n } } \; = \; f _ { \mathrm { c o l o r } } ( H ^ { \mathrm { s y n } } , L ^ { \mathrm { s y n } } )$ , where $f _ { \mathrm { c o l o r } }$ is a standard density to color mapping function. With this controllable synthesis process, we can adjust the complexity of synthesized scans via object number N and the overlap ratio between objects. Furthermore, we obtain the instance-level masks $\{ \bar { Y } _ { i } \} _ { i = 1 } ^ { N }$ under this controllable synthetic process.

Nevertheless, holistic masks alone are not sufficient for X-ray overlaps, which are often **Matryoshka**like [18]: a visible “part” can itself correspond to an entire object (or a meaningful subcomponent), so the learner must handle different mask granularities. To obtain object-consistent part masks, we run a segment model $\overline { { \psi } } ( \cdot )$ on the synthesized pseudo-RGB image $I ^ { \mathrm { s y n } }$ to produce an over-segmentation $\{ \tilde { R } _ { j } \} _ { j = 1 } ^ { J }$ , and filter out masks that deviated from the foreground area:

$$
\mathcal { R } ^ { \operatorname { s y n } } = \{ \; R _ { j } \; | \; R _ { j } \subseteq Y ^ { \operatorname { s y n } } \; \} , \quad \operatorname { w h e r e } \; Y ^ { \operatorname { s y n } } = \bigcup _ { i = 1 } ^ { N } \bar { Y } _ { i } ,\tag{6}
$$

which preserves local mask with natural visual cues. Then, we design a composite granularity labeling strategy to encourage model learn the relationship between holistic objects and the components. Following UnSAMv2 [45], we define a normalized granularity score for each part mask $R _ { j } ;$

$$
g _ { j } = 0 . 1 + 0 . 9 \cdot \frac { \sqrt { | R _ { j } | } - s _ { \operatorname* { m i n } } } { s _ { \operatorname* { m a x } } - s _ { \operatorname* { m i n } } } , \quad s _ { \operatorname* { m a x } } = \operatorname* { m a x } _ { R \in \mathcal { R } ^ { \eta \mathsf { n } } } \sqrt { | R | } , \; s _ { \operatorname* { m i n } } = \operatorname* { m i n } _ { R \in \mathcal { R } ^ { \gamma \mathsf { n } } } \sqrt { | R | } .\tag{7}
$$

Then, we further assign $g = 1$ to each holistic instance mask $\bar { Y } _ { i } .$ , and remove redundant masks with highly overlap. Overall, each synthesized sample is paired with a label pool:

$$
\begin{array} { r } { \mathcal { G } ^ { \tt s y n } = \{ ( \bar { Y } _ { i } , 1 ) \} _ { i = 1 } ^ { N } \; \cup \; \{ ( R _ { j } , g _ { j } ) \} _ { R _ { j } \in \mathcal { R } ^ { \tt s y n } } . } \end{array}\tag{8}
$$

which been further used to train the granularity-conditioned SAM2 in Sec. 3.3

## 3.3 Granularity Supervision with Occlusion-Controllable Training

Now we can transfer the “localize any object” ability from RGB foundation models by fine-tuning SAM2 with the controllable synthesized scans and the corresponding holistic–part label pool. Note that, the inherent domain gap between natural RGB and X-ray images comes from the complexity of overlapped structure and low texture visual cues. To address this, we adopt an occlusion-controlled curriculum and granularity-conditioned annotations, which together stabilize adaptation with objectlevel and complementary fine-structure supervision from single objects to severe overlap.

**Occlusion-controlled curriculum.** Our synthesis controls difficulty of curriculum via (i) the number of pasted items N and (ii) an overlap cap γ (maximum overlap between instance masks defined by IoU). We generate tiers $\{ \mathcal { D } ^ { ( t ) } \} _ { t = 1 } ^ { T }$ with fixed $( N ^ { ( t ) } , \gamma ^ { ( t ) } )$ and train from easy to hard settings (Model training in Sec. 4.1), progressively increasing clutter and superposition.

**Granularity-conditioned SAM2 training.** Follow UnSAMv2 [45], we augment SAM2 with a lightweight granularity encoder that injects a continuous $g \in ( 0 , 1 ]$ into the mask prediction pathway, enabling mask prediction at the requested granularity. We train on synthesized scans paired with our multi-granularity label pool (holistic masks with $g { = } 1$ and part masks with $g { < } 1 )$ , which teaches SAM2 to localize both whole instances and meaningful regions under Matryoshka-like X-ray overlaps.

## 4 Experiments

## 4.1 Implementation Details

**Physics-guided synthesis:** For foreground saliency extraction (Section 3.1), we use a frozen CLIP image encoder [31] with ViT-L/14 [10] as the feature extractor ϕ. For the saliency computation (Eq. (1)), we set $X = 3 0 \%$ and for the dual-gated masking (Eq. (2)), we set $\tau _ { 1 } = 0 . 8 , \tau _ { 2 } = 0 . 6$ , and $k = 5$ . Following UnSAMv2 [45], we use CutLER [43] with a Cascade Mask R-CNN [2] object detector as the off-the-shelf segment model. We generate 18,000 synthetic training scenes using the physics-guided Beer–Lambert [38] composition in Section 3.2 by sampling objects uniformly from the mined item bank and applying geometric transforms (e.g., translation, scaling, rotation).

**Model training:** We adopt a pretrained SAM2-small [32] as the base model for LAO-X and adapt the granularity-conditioned SAM2 design from UnSAMv2 [45] to learn from holistic and part pseudo labels. We fine-tune the fourier encoder, its corresponding granularity mask token, and the transformer block in the mask decoder using LoRA [15] of rank 8 while freezing the rest of the parameters. The batch size is set to 16, and we adopt AdamW [25] with weight decay of 1e-5, and we use cosine scheduler to adjust learning rate during training. All experiments are run on 8 NVIDIA H100 GPUs (80GB). More details of occlusion-controllable curriculum learning can be found in the Appendix E.

Table 1: AP on DET-COMPASS and Five Real-World X-ray Datasets. The best results are marked in bold, and the second-best results are underlined.

<table><tr><td>Method</td><td colspan="2">DET-COMPASS</td><td colspan="2">CLCXray</td><td colspan="2">DvXray</td><td colspan="2"></td><td colspan="2">PIXray</td><td colspan="2">HXray</td><td colspan="2">PIDray</td></tr><tr><td>RAXO100</td><td> $\mathrm { A P _ { 5 0 } }$   $\mathrm { A P _ { 7 5 } }$  54.2048.8047.90</td><td> $\mathrm { A P _ { 5 0 } ^ { 9 5 } }$   $\mathrm { A P _ { 5 0 } }$ </td><td> $\mathrm { A P _ { 7 5 } }$  29.6024.40</td><td>AP950</td><td> $\mathrm { A P _ { 5 0 } }$ </td><td> $\mathrm { A P _ { 7 5 } }$ </td><td> $\mathrm { A P _ { 5 0 } ^ { 9 5 } }$ </td><td> $\mathrm { A P _ { 5 0 } }$ </td><td> $\mathrm { A P _ { 7 5 } }$ </td><td>AP95</td><td> $\mathrm { A P _ { 5 0 } }$   $\mathrm { A P _ { 7 5 } }$ </td><td>AP950</td><td> $\mathrm { A P _ { 5 0 } }$ </td><td>AP95 AP75</td></tr><tr><td>RAXO000</td><td>19.8016.80</td><td>16.10 9.70</td><td>7.50</td><td>22.20 7.10</td><td>14.10</td><td>26.6024.1022.60 12.90</td><td>12.40</td><td>45.0039.0036.90 19.80</td><td>16.80</td><td>27.20 16.10 13.00</td><td>19.40 8.70</td><td>17.10 7.90</td><td>21.40 17.10</td><td>17.90 16.50 14.30 13.40</td></tr><tr><td>SAM2 SAM3</td><td>36.10 29.13 11.46</td><td>29.74 9.69</td><td>17.7514.73</td><td>12.80</td><td>10.38 11.77</td><td>9.72</td><td>8.87 8.55</td><td>6.33 12.04</td><td>5.45 9.98</td><td>5.14 9.05</td><td>18.9911.22</td><td>10.58</td><td>1.97</td><td>1.13 1.16</td></tr><tr><td>UnSAMv2</td><td>9.93</td><td>28.14</td><td>21.74</td><td>18.93</td><td>19.58</td><td>9.82</td><td>14.05</td><td></td><td></td><td></td><td>24.3212.15</td><td>12.77</td><td>7.21 3.66</td><td>3.79</td></tr><tr><td></td><td>33.25 27.90</td><td>27.44 30.71</td><td>20.22</td><td>19.06</td><td></td><td>15.34</td><td></td><td>22.54 17.72</td><td>16.97</td><td>43.16</td><td>21.14</td><td>22.26</td><td>4.79 9.57</td><td>4.94</td></tr><tr><td>LAO-X</td><td>63.39 55.73</td><td>53.33 37.61</td><td>27.44</td><td>25.29</td><td>23.56</td><td>18.33</td><td>16.87</td><td>30.2622.40</td><td>21.37</td><td>43.35</td><td>21.75</td><td>22.47</td><td>11.61</td><td>5.16 5.65</td></tr></table>

Table 2: AR on DET-COMPASS and Five Real-World X-ray Datasets. Measuring item coverage for high confidence predictions.

Table 3: Segmentation Metrics on PIXray and PIDray.

| Method | DET-CAR<sub>1</sub> | OMPASSAR<sub>10</sub> | CLCAR<sub>1</sub> | XrayAR<sub>10</sub> | DvXAR<sub>1</sub> | rayAR<sub>10</sub> | PIXAR<sub>1</sub> | rayAR<sub>10</sub> | HiXAR<sub>1</sub> | rayAR<sub>10</sub> | PIDAR<sub>1</sub> | rayAR<sub>10</sub> |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAM2 | 40.49 | 47.99 | 19.52 | 29.72 | 19.60 | 25.66 | 5.36 | 21.63 | 8.91 | 28.04 | 5.94 | 8.63 |
| SAM3 | 14.11 | 52.10 | 23.03 | 51.41 | 17.82 | 34.93 | 5.01 | 35.95 | 9.59 | 38.92 | 8.76 | 35.68 |
| UnSAMv2 | 42.88 | 48.64 | 21.84 | 33.73 | 25.46 | 33.66 | 14.70 | 34.83 | 17.51 | 34.84 | 13.62 | 23.34 |
| LAO-X | 68.48 | 82.46 | 28.63 | 50.20 | 30.54 | 46.44 | 13.52 | 51.86 | 16.70 | 34.97 | 12.54 | 37.06 |

<table><tbody><tr><td rowspan="2">Method</td><td colspan="2">PIXray</td><td colspan="2">PIDray</td></tr><tr><td>mIoU</td><td>F1</td><td>mIoU</td><td>F1</td></tr><tr><td>SAM2</td><td>24.68</td><td>28.15</td><td>15.15</td><td>19.08</td></tr><tr><td>SAM3</td><td>44.16</td><td>49.79</td><td>46.48</td><td>57.24</td></tr><tr><td>UnSAMv2</td><td>51.52</td><td>60.20</td><td>38.24</td><td>48.87</td></tr><tr><td>LAO-X</td><td>64.06</td><td>71.86</td><td>50.37</td><td>61.17</td></tr></tbody></table>

**Datasets:** We use 1621 images in COMPASS-XP [14] as the X-ray scan classification dataset T for mining objects and synthesizing training data. Following prior X-ray evaluation practice [12], we report results on six datasets. DET-COMPASS [12] and five prohibited-item datasets (i.e., CLCXray [46], DvXray [27], PIXray [26], HiXray [39] and PIDray [41]). All six datasets are test-only for LAO-X, as we do not use any of their images for mining, synthesis, or training.

**Evaluation Protocol:** We evaluate category-agnostic localization with standard MS-COCO box metrics [24]. For SAM-style segmenters, predicted masks are converted to tight bounding boxes. Since several X-ray benchmarks provide only partial annotations, we restrict evaluation to predictions near annotated targets, i.e., only consider predictions which center fall inside any expanded GT boxes by 1.5×. COCO matching and aggregation are then applied unchanged, reporting $\mathrm { A P _ { 5 0 } , A P _ { 7 5 } } ,$ mAP, and $\mathbf { A R } _ { 1 / 1 0 }$ . For PIXray and PIDray, which provide pixel-level masks, we also report standard segmentation metrics, mIoU and F1, in Tab. 3. Note that, RAXO [12] results are adopted from the original paper under the conventional MS-COCO evaluation.

## 4.2 Comparison with the State of the Art

We compare LAO-X with recent X-ray detection and universal segmentation baselines. RAXO [12] is an open-vocabulary X-ray detector that builds dataset-specific class descriptors from either in-house X-ray data $( \mathrm { R A X \check { O } _ { 0 } ^ { 1 0 0 } } )$ or Internet data $( \mathrm { R A X O _ { 1 0 0 } ^ { 0 } } )$ . Unlike RAXO, LAO-X uses no target category names, text queries, web retrieval, or target-domain annotations. We also evaluate SAM2 [32] and SAM3 [4] as strong RGB promptable segmentation baselines. Finally, UnSAMv2 [45] is fine-tuned on the same COMPASS-XP [14] images but without our object mining, physics-guided synthesis, or occlusion curriculum, isolating the gains from LAO-X’s X-ray-specific self-supervised adaptation.

**Quantitative results.** Tabs. 1 and 2 summarize bbox localization results on DET-COMPASS and five real-world X-ray benchmarks. Overall, LAO-X improves both localization precision and object coverage under limited predictions. On exhaustively annotated DET-COMPASS, LAO-X achieves the best $\mathrm { A P _ { 5 0 } ,   A P _ { 7 5 } }$ , and mAP, with {63.39%, 55.73%, 53.33%}, substantially outperforming all baselines. On the five prohibited-item datasets, LAO-X consistently surpasses promptable segmentation baselines in $\mathbf { A } \mathbf { P } _ { 5 0 } ^ { \bar { 9 } 5 } ,$ , e.g.increasing UnSAMv2 from 19.06% to 25.29% on CLCXray. It also achieves the best $\mathrm { A R } _ { 1 0 } ^ { \mathrm { ~ \scriptsize ~ \widehat { ~ } ~ } }$ on four of six benchmarks, e.g.improving over SAM3 from 34.93% to 46.44% on DvXray. These results show that LAO-X effectively adapts SAM-style localization to X-ray superposition through physics-guided synthesis and occlusion-controlled fine-tuning. RAXO remains a strong semantic detector on prohibited-item benchmarks, while LAO-X surpasses it on

![](images/page_7_image_0.jpg)

Figure 3: Comparison of masks with top-5 confidence across real-world X-ray datasets. To highlight the predicted mask, we convert the original image to a grayscale image in our visualizations. LAO-X produces more potential objects with high confident, e.g., segment the bottle in row 1.

Table 4: Ablation study for our proposed curriculum training strategy for different combinations of synthetic scenes (Easy/Hard/Extreme) and combination of all samples used for curriculum learning.

|  | Easy | Hard Extreme | Curriculu | CLCXray DvXray PIXray HiXray m AP50 AP75 AP9550 AR1 AR10 AP50 AP75 AP9550 AR1 AR10 AP50 AP75 AP9550 AR1 AR10 AP50 AP75 AP9550 AR1 AR10 AP50 | AP<sub>75</sub> | PIDray Average AP9550 AR1 AR10 AP50 AP75 AP9550 AR1 AR10 |
| --- | --- | --- | --- | --- | --- | --- |
| (1) | ✓ | ✓ ✓ |  | 38.41 28.47 25.21 27.82 40.62 19.99 14.73 13.69 25.63 41.81 24.15 16.57 16.13 9.01 46.77 42.86 22.02 22.33 17.94 33.73 10.28 | 4.70 | 5.09 11.68 36.18 27.14 17.30 16.49 18.41 39.82 |
| (2) | ✓ |  | ✓ | 35.29 24.84 22.92 26.84 38.92 16.69 12.90 11.66 22.96 35.09 21.17 15.27 14.75 8.00 40.51 45.07 23.42 23.65 18.46 35.11 8.30 | 2.90 | 3.58 9.65 27.38 25.76 16.11 15.58 17.54 34.90 |
| (3) | ✓ | ✓ | ✓ | 36.85 27.07 24.16 27.62 36.83 20.86 15.56 14.46 26.89 41.19 25.93 18.48 17.80 10.81 46.70 44.39 22.29 23.08 17.04 34.91 9.58 | 3.94 | 4.47 11.09 32.90 27.61 17.48 16.83 18.75 36.45 |
| (4) | ✓ | ✓ ✓ | ✓ | 37.61 27.44 25.29 28.63 50.20 23.56 18.33 16.87 30.54 46.44 30.26 22.40 21.37 13.52 51.86 43.35 21.75 22.47 16.70 34.97 11.61 | 5.16 | 5.65 12.54 37.06 29.28 19.01 18.33 20.38 44.11 |

DET-COMPASS and achieves the best AP on CLCXray and HiXray, highlighting complementary advantages beyond vocabulary-driven detection.

For PIXray and PIDray, which provide pixel-level masks, we further report standard **segmentation metrics** in Tab. 3. LAO-X achieves the best mIoU and F1 on both datasets, e.g.improving over the strongest baseline by more than 10% on PIXray, reaching 64.06%/71.86%. This confirms that LAO-X learns more precise object structure from curriculum training on synthesized scans.

**Qualitative comparison.** Fig. 3 visualizes the top-5 confident predictions. RGB foundation models show a clear X-ray domain gap: SAM2 misses overlapped or low-density objects, such as bottles in the first and third rows, while SAM3 often produces oversized noisy regions spilling into the background. UnSAMv2 improves X-ray-oriented localization but still struggles with heavy superposition, causing unstable extents and incomplete instance separation. In contrast, LAO-X produces more objectaligned high-confident masks, preserving fine structures and separating overlapping items more consistently. Notably, in the third row, LAO-X accurately segments the plastic jug, bullet, and air pump, including the foot peg and valve head. These items are not explicitly boxed by manual annotations, suggesting stronger class-agnostic localization beyond labeled targets.

## 4.3 Ablation Study

**Occlusion-controllable curriculum:** To isolate occlusion-controllable training, we compare LAO-X trained on all synthetic scenes at once with the stage-wise Easy → Hard → Extreme schedule. Tab. 4 shows that curriculum training improves localization across all metrics. Comparing Rows (1) and (4), LAO-X raises mAP from 16.49% to 18.33% over direct training on mixed synthetic samples, indicating that mixed-complexity scenes are less effective for adapting RGB-pretrained SAM-style models to X-rays. Rows (2)–(4) further show consistent gains as occlusion increases gradually, with mAP rising from 15.58% to 16.83% and finally to 18.33%. This confirms that the object number N and occlusion level γ serve as effective curriculum-difficulty measures. Overall, progressively increasing occlusion provides a smoother adaptation path, stabilizing optimization from isolated objects to densely overlapped baggage scans and improving recall under X-ray superposition.

![](images/page_8_image_0.jpg)

Figure 4: Granularity comparison with UnSAMv2. Green overlays are predicted masks at the queried granularity g (shown under each column; same image prompt, only g changes). UnSAMv2 is unstable and may collapse to over-segmenting large regions, while LAO-X follows g more consistently, transitioning from part-level (smaller g) to holistic masks (larger g) under heavy overlap.

![](images/page_8_image_2.jpg)

Figure 5: Visualization of Saliency Response.

![](images/page_8_chart_4.jpg)

Figure 6: Object bank construction comparison.

**Interactive segmentation comparison:** We study the capabilities of LAO-X for interactive segmentation by querying images with the same point prompt yet different granularity values g. As shown in Fig. 4, UnSAMv2 exhibits brittle granularity behavior: changing g can trigger abrupt and often incorrect mask shifts (e.g., expanding to background/baggage regions) or fail to produce meaningful part-level masks under overlap. In contrast, LAO-X responds to g in a stable and monotonic manner: smaller g yields compact part-like regions, while a larger g progressively expands toward holistic object masks, all while preserving plausible boundaries and instance separation in cluttered scans. This qualitative study highlights the benefit of our holistic-part supervision and occlusion-controllable curriculum for learning reliable granularity-conditioned localization in X-ray.

**Additional analysis of saliency mining.** Fig. 5 visualizes the saliency response across various scenes, showing that our scoring mechanism can highlight foreground items with diverse densities, especially for weak attenuation, and complex internal structures. Although such responses are effective across different X-ray scenes, we construct the object bank from COMPASS-XP as it contains richer object categories together with dual-energy scans, offering more diverse density patterns for physics-guided synthesis. Fig. 6 further compares object mining quality on DET-COMPASS. Except for CutLER-N3, which predicts 3 masks, each method produces one mask per image. LAO-X achieves the best mAP and AR, outperforming direct CutLER and MuSc, which indicates that DGSM improves the accuracy and completeness of mined object masks, providing a cleaner object bank for subsequent synthesis.

## 5 Conclusion

In this paper, we present LAO-X, a self-supervised framework for Localizing Any Object in X-ray security scans without manual annotations. LAO-X first mines object-centric items from unlabeled scans via saliency-guided object extraction, then recomposes them with physics-guided synthesis to train a granularity-conditioned SAM2 with an occlusion-controllable curriculum. This pipeline turns unlabeled X-ray data into structured supervision and enables reliable localization of both whole and parts of objects under severe superposition. Experiments on six X-ray benchmarks show consistent improvements over RGB foundation models and self-supervised baselines in precision, recall, and mask quality. One limitation is the domain gap caused by the pseudo-color mapping of different scanners, which future work could address by learning a color-mapping sampling model to enhance the synthesis process and improve robustness across scanners. By reducing the need for expensive expert annotation, LAO-X can help human operators localize unusual or previously unseen objects in cluttered baggage and improve inspection efficiency. However, since X-ray screening is safety-critical and both missed threats and false alarms have practical consequences, LAO-X should serve as an assistive tool rather than the sole basis for security decisions, and its deployment requires human oversight, validation on the target scanner, and continuous monitoring for failure cases. We hope LAO-X can serve as a strong and practical baseline for universal X-ray perception and stimulate future work on scalable X-ray localization.

**Acknowledgement.** This work was supported by the EU Horizon projects ELIAS (No. 101120237) and ELLIOT (No. 101214398) and the FIS2 project GUIDANCE (No. FIS2023-03251).

## References

[1] E. Benedykciuk, M. Denkowski, and K. Dmitruk. Material classification in x-ray images based on multi-scale cnn. Signal, Image and Video Processing, 15(6):1285–1293, 2021.

[2] Z. Cai and N. Vasconcelos. Cascade r-cnn: High quality object detection and instance segmentation. IEEE Transactions on Pattern Analysis and Machine Intelligence, 43(5):1483–1498, 2019.

[3] S. Cao, J. Gu, J. Kuen, H. Tan, R. Zhang, H. Zhao, A. Nenkova, L. Gui, T. Sun, and Y.-X. Wang. Sohes: Self-supervised open-world hierarchical entity segmentation. In International Conference on Learning Representations, volume 2024, pages 16717–16738, 2024.

[4] N. Carion, L. Gustafson, Y.-T. Hu, S. Debnath, R. Hu, D. Suris Coll-Vinent, C. Ryali, K. V. Alwala, H. Khedr, A. Huang, et al. Sam 3: Segment anything with concepts. In International Conference on Learning Representations, volume 2026, pages 138846–138923, 2026.

[5] M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, and A. Joulin. Emerging properties in self-supervised vision transformers. In IEEE/CVF International Conference on Computer Vision, pages 9650–9660, 2021.

[6] A. Chang, Y. Zhang, S. Zhang, L. Zhong, and L. Zhang. Detecting prohibited objects with physical size constraint from cluttered x-ray baggage images. Knowledge-Based Systems, 237: 107916, 2022.

[7] K. Chen, C. Liu, H. Chen, H. Zhang, W. Li, Z. Zou, and Z. Shi. Rsprompter: Learning to prompt for remote sensing instance segmentation based on visual foundation model. IEEE Transactions on Geoscience and Remote Sensing, 2024.

[8] T. Chen, L. Zhu, C. Deng, R. Cao, Y. Wang, S. Zhang, Z. Li, L. Sun, Y. Zang, and P. Mao. Samadapter: Adapting segment anything in underperformed scenes. In IEEE/CVF International Conference on Computer Vision, pages 3367–3375, 2023.

[9] Q. Dai and S. Yang. Curriculum point prompting for weakly-supervised referring image segmentation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13711–13722, 2024.

[10] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv:2010.11929, 2020.

[11] M. Fey. 3D printing and international security: risks and challenges of an emerging technology, volume 144. DEU, 2017.

[12] P. Garcia-Fernandez, L. Vaquero, M. Liu, F. Xue, D. Cores, N. Sebe, M. Mucientes, and E. Ricci. Superpowering open-vocabulary object detectors for x-ray vision. In IEEE/CVF International Conference on Computer Vision, pages 20770–20779, 2025.

[13] Y. F. A. Gaus, N. Bhowmik, B. K. Isaac-Medina, and T. P. Breckon. Performance evaluation of segment anything model with variational prompting for application to non-visible spectrum imagery. In IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops, pages 3142–3152, 2024.

[14] L. Griffin, M. Caldwell, and J. Andrews. Compass-xp dataset. Computational Security Science Group, UCL, pages 4700–4708, 2019.

[15] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen, et al. Lora: Low-rank adaptation of large language models. International Conference on Learning Representations, 1(2):3, 2022.

[16] S. U. Khan, I. U. Khan, I. Ullah, N. Saif, and I. Ullah. A review of airport dual energy x-ray baggage inspection techniques: Image enhancement and noise reduction. Journal of X-ray Science and Technology, 28(3):481–505, 2020.

[17] A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson, T. Xiao, S. Whitehead, A. C. Berg, W.-Y. Lo, et al. Segment anything. In IEEE/CVF International Conference on Computer Vision, pages 4015–4026, 2023.

[18] A. Kusupati, G. Bhatt, A. Rege, M. Wallingford, A. Sinha, V. Ramanujan, W. Howard-Snyder, K. Chen, S. Kakade, P. Jain, et al. Matryoshka representation learning. Advances in Neural Information Processing Systems, 35:30233–30249, 2022.

[19] F. Li, H. Zhang, P. Sun, X. Zou, S. Liu, C. Li, J. Yang, L. Zhang, and J. Gao. Segment and recognize anything at any granularity. In European Conference on Computer Vision, pages 467–484. Springer, 2024.

[20] M. Li, T. Jia, H. Wang, B. Ma, H. Lu, S. Lin, D. Cai, and D. Chen. Ao-detr: Anti-overlapping detr for x-ray prohibited items detection. IEEE Transactions on Neural Networks and Learning Systems, 36(7):12076–12090, 2024.

[21] X. Li, Z. Huang, F. Xue, and Y. Zhou. Musc: Zero-shot industrial anomaly classification and segmentation with mutual scoring of the unlabeled images. In International Conference on Learning Representations, volume 2024, pages 2172–2197, 2024.

[22] Y. Li, M. Hu, and X. Yang. Polyp-sam: Transfer sam for polyp segmentation. In Medical Imaging 2024: Computer-Aided Diagnosis, volume 12927, pages 759–765. SPIE, 2024.

[23] S. Lin, T. Jia, H. Wang, B. Ma, M. Li, and D. Chen. Detection of novel prohibited item categories for real-world security inspection. Engineering Applications of Artificial Intelligence, 144:110110, 2025.

[24] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick. Microsoft coco: Common objects in context. In European Conference on Computer Vision, pages 740–755. Springer, 2014.

[25] I. Loshchilov and F. Hutter. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101, 2017.

[26] B. Ma, T. Jia, M. Su, X. Jia, D. Chen, and Y. Zhang. Automated segmentation of prohibited items in x-ray baggage images using dense de-overlap attention snake. IEEE Transactions on Multimedia, 25:4374–4386, 2022.

[27] B. Ma, T. Jia, M. Li, S. Wu, H. Wang, and D. Chen. Toward dual-view x-ray baggage inspection: A large-scale benchmark and adaptive hierarchical cross refinement for prohibited item discovery. IEEE Transactions on Information Forensics and Security, 19:3866–3878, 2024.

[28] R. D. Macdonald. Design and implementation of a dual-energy x-ray imaging system for organic material detection in an airport security application. In Machine Vision Applications in Industrial Inspection IX, volume 4301, pages 31–41. SPIE, 2001.

[29] Y. Michael, M. Alansari, A. Ahmed, N. Werghi, and A. Henschel. X-ssl: Self-supervised x-ray threat detection with zero-shot and multi-modal learning. Information Processing & Management, 63(1):104339, 2026.

[30] M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov, P. Fernandez, D. Haziza, F. Massa, A. El-Nouby, et al. Dinov2: Learning robust visual features without supervision. arXiv preprint arXiv:2304.07193, 2023.

[31] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, et al. Learning transferable visual models from natural language supervision. In International Conference on Machine Learning, pages 8748–8763. PmLR, 2021.

[32] N. Ravi, V. Gabeur, Y.-T. Hu, R. Hu, C. Ryali, T. Ma, H. Khedr, R. Rädle, C. Rolland, L. Gustafson, et al. Sam 2: Segment anything in images and videos. In International Conference on Learning Representations, volume 2025, pages 28085–28128, 2025.

[33] V. Rebuffel and J.-M. Dinten. Dual-energy x-ray imaging: benefits and limits. Insight-non-destructive testing and condition monitoring, 49(10):589–594, 2007.

[34] J. Shi and J. Malik. Normalized cuts and image segmentation. IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(8):888–905, 2000.

[35] H. Sima, B. Chen, C. Tang, Y. Zhang, and J. Sun. Multi-scale feature attention-detection transformer: Multi-scale feature attention for security check object detection. IET Computer Vision, 18(5):613–625, 2024.

[36] O. Siméoni, H. V. Vo, M. Seitzer, F. Baldassarre, M. Oquab, C. Jose, V. Khalidov, M. Szafraniec, S. Yi, M. Ramamonjisoa, et al. Dinov3. arXiv preprint arXiv:2508.10104, 2025.

[37] A. Singh and Dhiraj. Advancements in machine learning techniques for threat item detection in x-ray images: a comprehensive survey. International Journal of Multimedia Information Retrieval, 13(4):40, 2024.

[38] D. F. Swinehart. The beer-lambert law. Journal of chemical education, 39(7):333, 1962.

[39] R. Tao, Y. Wei, X. Jiang, H. Li, H. Qin, J. Wang, Y. Ma, L. Zhang, and X. Liu. Towards real-world x-ray security inspection: A high-quality benchmark and lateral inhibition module for prohibited items detection. In IEEE/CVF International Conference on Computer Vision, pages 10923–10932, 2021.

[40] R. Tao, H. Li, T. Wang, Y. Wei, Y. Ding, B. Jin, H. Zhi, X. Liu, and A. Liu. Exploring endogenous shift for cross-domain detection: A large-scale benchmark and perturbation suppression network. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 21157–21167. IEEE, 2022.

[41] B. Wang, L. Zhang, L. Wen, X. Liu, and Y. Wu. Towards real-world prohibited item detection: A large-scale x-ray benchmark. In IEEE/CVF International Conference on Computer Vision, pages 5412–5421, 2021.

[42] R. Wang, Y. Shi, and M. Cai. Optimization and research of suspicious object detection algorithm in x-ray image. In 2023 IEEE 6th Information Technology, Networking, Electronic and Automation Control Conference (ITNEC), volume 6, pages 1357–1361. IEEE, 2023.

[43] X. Wang, R. Girdhar, S. X. Yu, and I. Misra. Cut and learn for unsupervised object detection and instance segmentation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 3124–3134, 2023.

[44] X. Wang, J. Yang, and T. Darrell. Segment anything without supervision. Advances in Neural Information Processing Systems, 37:138731–138755, 2024.

[45] J. Yu, T. Darrell, and X. Wang. Unsamv2: Self-supervised learning enables segment anything at any granularity. arXiv preprint arXiv:2511.13714, 2025.

[46] C. Zhao, L. Zhu, S. Dou, W. Deng, and L. Wang. Detecting overlapped objects in x-ray security imagery by a label-aware mechanism. IEEE Transactions on Information Forensics and Security, 17:998–1009, 2022.

[47] Y. Zhao, K. Li, Z. Cheng, P. Qiao, X. Zheng, R. Ji, C. Liu, L. Yuan, and J. Chen. Graco: Granularity-controllable interactive segmentation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 3501–3510, 2024.

## Overview

In this appendix, we provide additional descriptions of the following contents:

• Implementation Details (Section A).

• Partial-Annotation Evaluation Protocol and Sensitivity Analysis (Section B).

• Segmentation evaluation on real X-ray inspection dataset (Section C).

• Pseudo label of holistic/partial objects and their combination (Section D).

• Synthetic Scene Complexity and Data Scale (Section E).

• Qualitative comparison of mask localization performance (Section F).

• Quantitative and Qualitative analysis of interactive mask prediction across multi-granularity (Section G).

• Failure Cases and Limitations (Section H).

• Broader Impact discussion (Section I).

## A More on Implementation Details

**Implementation Details of Promptable Segmentation Baselines.** We evaluate SAM2 [32] and SAM3 [4] in the automatic mask generation setting for zero-shot X-ray promptable instance segmentation. Meanwhile, we calibrate their mask thresholds on each dataset’s validation split and reporting the best validated results for fairness. No ground-truth boxes, points, masks, or category texts are used as prompts. Instead, each model internally samples a regular grid of point prompts over the input image and generates a set of candidate masks, which are then filtered by the model’s predicted mask quality, stability score, binarization threshold, and non-maximum suppression.

For SAM2, we use the SAM2.1 small checkpoint with the Ultralytics SAM interface. Images are resized to a square resolution of $1 0 2 4 \times 1 0 2 4$ , and automatic mask generation uses the default point grid. For SAM3, we use the official image model with the HuggingFace mask-generation pipeline. Images are processed in RGB format, and the automatic mask generation pipeline samples a denser point grid. We use point-prompt automatic generation only, without text prompts, ground-truth annotations, or multi-scale crop inference.

Since mask binarization and confidence filtering can strongly affect automatic mask generation results, we calibrate the relevant thresholds on the validation split of each dataset while keeping the remaining generation settings fixed. All predictions are saved in COCO instance segmentation format, and predicted masks are converted to tight bounding boxes for box-level evaluation. For class-agnostic evaluation, all predicted instances are assigned to a single foreground category.

**Dual-energy X-ray imaging.** X-ray security scanners can be implemented with different acquisition modes, each providing a distinct trade-off between deployability, geometric coverage, and material awareness. Single-energy transmission imaging records only line-integrated attenuation, and is therefore simple and widely used, but it entangles material thickness, density, and composition in a single response. Dual-energy X-ray imaging mitigates this ambiguity by acquiring low-energy and high-energy measurements, whose energy-dependent attenuation differences provide material-related cues such as effective atomic number and density, and are commonly used to render pseudo-color maps for security screening [1, 16, 28, 33].

In contrast, dual-view or multi-view systems improve geometric coverage by imaging baggage from multiple projection angles, but do not by themselves provide material decomposition unless combined with spectral sensing. CT-based EDS further reconstructs volumetric structure and can provide stronger three-dimensional analysis, at the cost of more specialized hardware and deployment constraints, while backscatter imaging offers complementary surface-sensitive contrast but is not a replacement for transmission-based high-energy and low-energy measurements. Thus, dual-energy channels provide valuable physics-grounded material cues when available, but their accessibility is scanner-dependent rather than universal. In our PXISL module, using dual-energy maps allows Beer–Lambert composition to be performed independently in the high- and low-energy absorbance domains, preserving material-dependent attenuation during synthesis. When only single-energy X-ray scans are available, Eqs. 4 and 5 naturally reduce to a single-channel density-map-based synthesis by applying the same absorbance-domain addition to the available attenuation map.

Table 5: Computational cost and curriculum overhead on eight NVIDIA H100 GPUs (80 GB). The single-stage control uses the merged 18,000 synthetic scenes with an approximately matched number of optimization updates. Peak memory is reported per GPU. Clean wall time excludes measured startup overhead, including data-loader worker initialization. These measurements cover model training only.

| Stage | Objects per image | Images per epoch | Epochs | Updates | Peak memory per GPU (GB) | Startup time (h) | Total wall time (h) | Clean wall time (h) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Easy | 2-4 | 4,000 | 80 | 20,000 | 22 | 0.62 | 2.70 | 2.08 |
| Hard | 4-7 | 6,000 | 64 | 24,000 | 22 | 0.49 | 3.47 | 2.98 |
| Extreme | 6-9 | 8,000 | 48 | 24,000 | 22 | 0.38 | 3.47 | 3.09 |
| Full curriculum | 2-9 | 18,000 | 192† | 68,000 | 22 | 1.49 | 9.64 | 8.15 |
| Single-stage | 2-9 | 18,000 | 60 | 67,500 | 22 | 0.48 | 8.94 | 8.46 |

† The curriculum epoch count is the sum of the stage-specific epochs over different training sets, rather than 192 epochs over all 18,000 scenes.

Table 6: Ablation study of pseudo-labeling granularity. We evaluate the performance of holistic instance masks, over-segmented local parts, and the proposed unified LAO-X strategy across five X-ray benchmarks.

<table><tr><td rowspan="2">Labeling Strategy</td><td colspan="3">CLCXray</td><td colspan="3">DvXray</td><td colspan="3"> $\mathbf { P K r a y }$ </td><td colspan="3">HiXray</td><td colspan="3">PIDray</td></tr><tr><td> $\mathrm { A P _ { 5 0 } }$ </td><td> $\mathrm { A P _ { 7 5 } }$ </td><td>AP950</td><td> $\mathrm { A P _ { 5 0 } }$ </td><td>AP75</td><td>AP90</td><td> $\mathrm { A P _ { 5 0 } }$ </td><td> $\mathrm { A P _ { 7 5 } }$ </td><td>AP950</td><td> $\mathrm { A P _ { 5 0 } }$ </td><td> $\mathrm { A P _ { 7 5 } }$ </td><td>AP95</td><td> $\mathrm { A P _ { 5 0 } }$ </td><td> $\mathrm { A P _ { 7 5 } }$ </td><td>AP95</td></tr><tr><td colspan="10">Standard COCO evaluation</td><td colspan="7"></td></tr><tr><td>Holistic Object</td><td>17.46</td><td>13.65</td><td>12.24</td><td>3.97</td><td>2.91</td><td>3.16</td><td>15.04</td><td>11.48</td><td>11.04</td><td>16.73</td><td>8.74</td><td>8.83</td><td>6.49</td><td>2.98</td><td></td><td>2.72</td></tr><tr><td>Partial Object</td><td>18.72</td><td>15.57</td><td>13.23</td><td>5.05</td><td>4.59</td><td>4.02</td><td>8.81</td><td>6.41</td><td>6.52</td><td>26.03</td><td>13.57</td><td>13.66</td><td>5.89</td><td></td><td>2.40</td><td>2.80</td></tr><tr><td>LAO-X</td><td>23.90</td><td>18.40</td><td>16.16</td><td>4.81</td><td>4.32</td><td>3.77</td><td></td><td>16.03</td><td>11.93 11.38</td><td></td><td>26.30</td><td>13.67</td><td>13.80</td><td>5.42</td><td>2.48</td><td>2.68</td></tr></table>

**Computational Cost and Curriculum Overhead.** As shwon in Table 5, we compare the Easy → Hard → Extreme curriculum with single-stage training on the merged synthetic dataset. Both settings use the same model architecture, loss functions, global batch size, and hardware, with approximately matched training budgets of 68k and 67.5k updates, respectively. The complete curriculum requires 9.64 hours, corresponding to 77.12 H100 GPU-hours, compared with 8.94 hours for single-stage training. This represents an additional 0.70 hours, or approximately 7.8% of wall-clock time. The difference is primarily attributable to startup overhead accumulated over more stage-specific epochs: 1.49 hours for the curriculum versus 0.48 hours for the single-stage control. After subtracting this overhead, the measured training times are comparable, at 8.15 and 8.46 hours. Peak GPU memory remains 22 GB in both settings. Thus, the curriculum introduces a modest scheduling overhead without changing the model architecture or increasing peak memory requirements. These measurements cover model training; object-bank construction and offline scene synthesis are outside the scope of this comparison.

## B Partial-Annotation Evaluation Protocol and Sensitivity Analysis

Protocol definition. Several X-ray benchmarks annotate only selected target categories, leaving other objects unlabeled. Standard full-image evaluation can therefore count valid predictions of unlabeled objects as false positives. To reduce this effect, our region-filtered protocol retains a predicted box only if its center lies within at least one expanded ground-truth box. Each ground-truth box is expanded about its center by multiplying its width and height by a factor α, with $\alpha = 1 . 5$ in the main experiments. COCO matching and metric aggregation are then applied without modification. This procedure evaluates localization around annotated targets and should be distinguished from unrestricted full-image evaluation, since predictions outside the retained regions do not contribute to the reported metrics. Sensitivity to region filtering. We evaluate SAM2, SAM3, UnSAMv2, and LAO-X under standard full-image evaluation and three expansion factors, α ∈ 1.25, 1.5, 1.75. LAO-X achieves the highest $\mathrm { A P _ { 5 0 } }$ and $\mathbf { \tilde { A } } \mathbf { P } _ { 5 0 } ^ { 9 5 }$ in all 16 dataset–metric–protocol combinations. Relative to the default protocol, the complete ordering of the four methods is preserved in 15 of these 16 combinations. Nevertheless, the protocol affects both absolute scores and improvement margins. On CLCXray, LAO-X exceeds the strongest baseline by 4.91 $\mathrm { A P _ { 5 0 } ^ { 9 5 } }$ points under full-image evaluation, compared with 6.23 points under the default 1.5× filter. Across the three expansion factors, its $\mathrm { A P _ { 5 0 } ^ { 9 5 } }$ advantage ranges from 5.52 to 6.23 points. These results show that LAO-X’s leading performance among the evaluated segmenters is not specific to the default filter, while the magnitude of its advantage remains protocol-dependent. Unmatched predictions and false discoveries. On CLCXray, at a score threshold of 0.9 and matching IoU of 0.5, the default filter removes 70.8%–76.2% of unmatched predictions across the four methods. Because annotations are incomplete, these removed predictions may include both genuine errors and correctly localized but unlabeled objects. Their removal should therefore not be interpreted as a measured reduction in the true false-positive rate. We additionally compare LAO-X and SAM2 at a matched false discovery rate on DET-COMPASS, defining FDR = FP/(TP + FP). At an FDR of 70.42%, LAO-X recalls 85.11% of annotated objects, compared with 54.37% for SAM2. This operating-point comparison provides complementary evidence that LAO-X recovers more annotated objects at the same proportion of false discoveries. Partial annotations nevertheless prevent a complete assessment of full-image errors on datasets such as CLCXray.

Table 7: Sensitivity to the partial-annotation evaluation protocol on DET-COMPASS and CLCXray. Each entry reports box $\mathbf { \dot { A P } _ { 5 0 } } \mathrm { ~ / ~ } \mathbf { A P } _ { 5 0 } ^ { 9 5 } .$ Full-image evaluation applies standard COCO evaluation without region filtering. The other columns retain predictions whose box centers lie within at least one ground-truth box expanded by the indicated factor. The 1.5× setting is used in the main comparison. The best result in each column within each dataset is shown in bold.

| Method | Full image | 1.25× | 1.5× (main) | 1.75× |
| --- | --- | --- | --- | --- |
| DET-COMP | ASS |  |  |  |
| SAM2 | 26.23 / 22.43 | 37.86 / 31.01 | 36.10 / 29.74 | 34.58 / 28.62 |
| SAM3 | 7.87 / 6.90 | 13.37 / 11.18 | 11.46 / 9.69 | 10.39 / 8.86 |
| UnSAMv2 | 18.47 / 16.25 | 37.49 / 30.62 | 33.25 / 27.44 | 30.11 / 25.07 |
| LAO-X | 55.39 / 46.91 | 64.86 / 54.46 | 63.39 / 53.33 | 62.62 / 52.75 |
| CLCXray |  |  |  |  |
| SAM2 | 8.33 / 6.05 | 20.68 / 14.90 | 17.75 / 12.80 | 15.88 / 11.47 |
| SAM3 | 12.42 / 8.47 | 33.07 / 22.20 | 28.14 / 18.93 | 24.70 / 16.65 |
| UnSAMv2 | 17.11 / 11.25 | 34.36 / 21.15 | 30.71 / 19.06 | 28.29 / 17.70 |
| LAO-X | 23.90 / 16.16 | 42.06 / 28.07 | 37.61 / 25.29 | 34.33 / 23.22 |

Table 8: Run-to-run variance of LAO-X. We train LAO-X three times with different random seeds and evaluate each run under the default 1.5× protocol. We report the mean ± standard deviation over the three runs, together with the single run reported in Tab. 1.

| Dataset | Result | $\mathrm { A P _ { 5 0 } }$ | $\mathrm { A P _ { 7 5 } }$ | $\mathrm { A P _ { 5 0 } ^ { 9 5 } }$ | $\mathbf { A R _ { 1 } }$ | $\mathbf { A } \mathbf { R } _ { 1 0 }$ |
| --- | --- | --- | --- | --- | --- | --- |
| DET-COMPASS | Tab. 1 Mean ± std | 63.39 64.28±0.89 | 55.73 56.07±0.35 | 53.33 54.15±0.81 | 68.48 69.47±0.99 | 82.46 82.33 ± 0.13 |
| CLCXray | Tab. 1 $\mathrm { M e a n \pm s t d }$ | 37.61 $3 5 . 7 2 \pm 1 . 8 9$ | 27.44 $2 6 . 2 1 \pm 1 . 2 3$ | 25.29 $2 3 . 9 4 \pm 1 . 3 5$ | 28.63 $2 7 . 8 3 \pm 0 . 8 0$ | 50.20 $4 9 . 2 0 \pm 1 . 0 0$ |

**Variance across training runs.** To assess run-to-run variability, we train LAO-X three times with different random seeds, keeping the object bank, synthesis, curriculum, and all other settings fixed, and evaluate each run under the default 1.5× protocol. Tab. 8 reports the mean and standard deviation on DET-COMPASS and CLCXray. The standard deviation is at most 1.89 points across all metrics and is below one point for most entries. On DET-COMPASS, the mean $\mathrm { A P _ { 5 0 } }$ of LAO-X (64.28) exceeds the strongest segmentation baseline in Tab. 1 (SAM2, 36.10) by 28.18 points, about 15× the largest standard deviation. On CLCXray, the mean $\mathrm { A P _ { 5 0 } }$ (35.72) exceeds the strongest baseline (UnSAMv2, 30.71) by 5.01 points, and the mean $\mathrm { A P _ { 5 0 } ^ { 9 5 } }$ (23.94) exceeds it (19.06) by 4.88 points, about 2.7× and 3.6× the corresponding standard deviations. These margins indicate that the improvements reported in the main comparison are not attributable to a particular training run.

## C Segmentation evaluation on real X-ray inspection dataset

We select PIXray and PIDray to evaluate segmentation since they provide pixel-level masks for hazardous objects. Tab. 9 reports COCO-style mask metrics. Across both datasets, LAO-X delivers the best overall segmentation quality: it achieves the highest mIoU / F1 on PIXray (64.06% / 71.86%)

Table 9: Segmentation evaluation results on PIXray and PIDray (using standard COCO metric).

|  |  |  | PIXray |  |  |  |  | PIDray |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Method | AR<sub>1</sub> | AR<sub>10</sub> | AP<sub>50</sub> | AP<sub>75</sub> | AP<sup>9</sup><sub>5</sub><sup>5</sup><sub>0</sub> | AR<sub>1</sub> | AR<sub>10</sub> | AP<sub>50</sub> | AP<sub>75</sub> | AP<sup>9</sup><sub>5</sub><sup>5</sup><sub>0</sub> |
| SAM2 | 0.64 | 20.42 | 3.48 | 3.22 | 2.85 | 3.18 | 8.19 | 0.89 | 0.53 | 0.51 |
| SAM3 | 0.60 | 29.74 | 6.54 | 5.41 | 4.88 | 2.24 | 21.62 | 2.57 | 1.04 | 1.19 |
| UnSAMv2 | 10.70 | 29.20 | 13.60 | 11.02 | 10.41 | 5.81 | 15.61 | 3.80 | 1.59 | 1.83 |
| LAO-X | 6.85 | 41.94 | 15.29 | 11.80 | 10.93 | 4.35 | 24.14 | 3.79 | 1.78 | 1.88 |

Table 10: Sensitivity analysis of synthesis parameters. The table reports performance variations across different object counts (N) and overlap ratios $( \gamma )$ within the extreme curriculum stage.

<table><tr><td colspan="10">Synthetic parameter Objects (N)</td><td colspan="3">PIXray AP05</td><td colspan="3">AR10 AP50</td><td colspan="3">HiXray APOS AR</td><td colspan="3">PIDray AP75</td><td colspan="7">AR</td></tr><tr><td>(LAO-X) 6-9</td><td>Overlap (7) [0.0,0.5]</td><td>APT5 AP9 37.38 37.3</td><td>ApoS</td><td>AR</td><td>20</td><td></td><td>APT5 18.33</td><td>AR 30.54</td><td>AR10 低</td><td>AP50</td><td></td><td>21.37</td><td>AR 13.52</td><td>51.86</td><td>APT5 43.35</td><td></td><td>AR1 16.70</td><td></td><td>AP50</td><td></td><td>APOS 5.65</td><td>AR 12.5522</td><td>10</td><td>AP50 29.28</td><td></td><td>APT5</td><td>AP06 18.33</td><td>AR</td></tr><tr><td></td><td>[0.0,0.5]</td><td>2742</td><td></td><td></td><td></td><td></td><td></td><td>X</td><td></td><td></td><td></td><td>20.97</td><td></td><td>6</td><td>43.86</td><td></td><td></td><td></td><td></td><td>5.16 5.20</td><td>5.62</td><td></td><td></td><td></td><td></td><td>19.01 19.</td><td>18.7. 3.4</td><td>20.38</td></tr><tr><td></td><td>[0.0,0.5]</td><td>39.01</td><td></td><td>27.8</td><td></td><td></td><td>18.7</td><td>312000</td><td></td><td>9. 30.13</td><td>22.16</td><td></td><td></td><td>50.78</td><td></td><td></td><td></td><td></td><td></td><td>5.37</td><td></td><td></td><td>37.46 37.16</td><td>293930</td><td></td><td></td><td>20.85</td><td></td></tr><tr><td></td><td>10.0.91</td><td>36.59 27.06</td><td></td><td></td><td>41.36</td><td>23.16 23.19</td><td></td><td>29.95 30.14</td><td>45,.28</td><td></td><td></td><td>21.2200 21.2 20.42</td><td></td><td>50.93</td><td>22.31 21.91</td><td></td><td></td><td>3527</td><td>10.7.6</td><td></td><td>5.78</td><td>12119 12.76</td><td>38.05</td><td></td><td></td><td>18.10 18.07</td><td>20.03 20.14</td><td>43.47 42.13</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>18.97</td><td></td><td></td><td></td><td></td><td></td><td></td><td>41.11.0 4.4</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

and PIDray (50.37% / 61.17%), outperforming UnSAMv2 by large margins. COCO metrics further show that LAO-X improves object coverage under clutter, reaching the best $\mathbf { A } \mathbf { R } _ { 1 0 }$ on both PIXray (41.94% vs. 29.20%) and PIDray (24.14% vs. 15.61%). On PIXray, LAO-X also yields the highest precision $( \mathrm { A P _ { 5 0 } } \mathrm { : }$ 15.29%, $\mathrm { A P _ { 5 0 } ^ { 9 5 } } ;$ 10.93%). On PIDray, LAO-X remains comparable on $\mathrm { A P _ { 5 0 } }$ (3.79% vs. 3.80%) while improving stricter metrics $( \mathrm { A P _ { 7 5 } } ;$ 1.78% vs. 1.59%; $\bar { \mathbf { A } } \bar { \mathbf { P } } _ { 5 0 } ^ { 9 5 } ;$ 1.88% vs. 1.83%), indicating more accurate masks when localized. Overall, the consistent gains in both region-based and COCO-style metrics confirm that LAO-X produces cleaner masks with higher coverage on real-world X-ray scans.

## D Pseudo label of holistic/partial objects and their combination

To evaluate the impact of multi-granularity supervision, we compare training with holistic masks derived from saliency-guided mining (Holistic), over-segmented local components (Part), and our combined strategy (LAO-X). As shown in Tab. 6, LAO-X significantly outperforms holistic or part pseudo-labels across most benchmarks. For instance, on CLCXray, LAO-X achieves 23.90% $\mathrm { A P _ { 5 0 } }$ markedly higher than Holistic (17.46%) or Part (18.72%) alone. This improvement is even more evident in HiXray, where $\mathrm { A P _ { 5 0 } }$ increases from 16.73% to 26.30% (+9.57). These results demonstrate that holistic and part-level annotations provide complementary information: while part labels handle internal complexity, for example in DvXray (5.05% $\mathrm { A P _ { 5 0 } ) }$ , our integrated approach ensures the most robust and precise localization across various distribution of X-ray targets. By effectively merging these multi-granularity cues, LAO-X learns the complex, multi-overlapped structures inherent in security scans.

## E Synthetic Scene Complexity and Data Scale

**Occlusion-Controlled Curriculum.** Our occlusion-controlled curriculum learning strategy (Section 3.3) consists of Easy / Hard / Extreme stages, increasing both the number of pasted items N of $\{ [ 2 , 4 ] \; / \; [ 4 , 7 ] \; / \; [ 6 , 9 ] \}$ and the overlap level γ of $\{ [ 0 . 0 , 0 . \tilde { 0 5 } ] \; / \; [ 0 . 0 , 0 . 3 ] \; / \; [ 0 . 0 , \tilde { 0 . 5 } ] \}$ , where the learning rate and training epochs is set for $\{ 1 . 6 \times 1 0 ^ { - 4 } \mathbin { \ddot { / } } 1 . 2 \times 1 0 ^ { - 4 } \mathbin { \dot { / } } 1 . 0 \times 1 0 ^ { - 4 } \}$ , and {80 / 64 / 48}. We train sequentially by stages and reset the optimizer at the start of each stage.

**Sensitivity to Object Count and Overlap.** Moreover, we evaluate framework sensitivity to synthesis complexity by varying the object count (N) and overlap ratio (γ) during the extreme stage. As illustrated in Tab. 10, performance remains remarkably stable across these configurations, with AP metrics fluctuating only marginally as N increases up to 15 or γ expands to 0.9. Notably, increasing N and γ naturally provides a higher volume of both holistic and part annotations for training. This indicates that leveraging a denser set of supervision signals has the potential to further improve model performance. However, comparing these results with the ablation of curriculum tiers in Table 4 (Main paper) of curriculum learning reveals that the staged design of the curriculum is a much more significant factor than specific stage hyper-parameters. This strengthen our conclusion that the sequential transition from simple to heavily cluttered scenes is the primary driver for optimization stability and generalization in the projective X-ray domain.

Table 11: Effect of synthetic data scale on CLCXray. We compare 4,500 and 18,000 synthetic scenes while preserving the Easy/Hard/Extreme proportions, stage-specific epoch counts, and learning-rate schedule. Results use the default $1 . 5 \times$ region-filtered evaluation protocol. Since the number of epochs is fixed, the reduced-data configuration also uses fewer optimization updates. The best results are shown in bold.

|  | Easy / Hard / Extreme |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |
| Training data | scenes | AP<sub>50</sub> | AP75 | AP<sup>9</sup><sub>5</sub><sup>5</sup><sub>0</sub> | AR<sub>1</sub> | AR<sub>10</sub> |
| 4,500 scenes (25%) | 1,000 / 1,500 / 2,000 | 34.19 | 24.48 | 22.46 | 26.83 | 40.27 |
| 18,000 scenes (100%) | 4,000 / 6,000 / 8,000 | 37.61 | 27.44 | 25.29 | 28.63 | 50.20 |

**Effect of Synthetic Data Scale.** We examine the effect of reducing the synthetic training set from 18,000 to 4,500 scenes. The reduced setting uses 1,000, 1,500, and 2,000 scenes in the Easy, Hard, and Extreme stages, respectively, preserving their relative proportions. We retain the same synthesis parameters, model configuration, stage-specific epoch counts, and learning-rate schedule. On CLCXray, the reduced setting achieves 22.46 $\mathbf { \tilde { A } } \mathbf { P } _ { 5 0 } ^ { 9 5 }$ , compared with 25.29 for the full dataset, a decrease of 2.83 points. $\mathrm { A P _ { 5 0 } }$ decreases from 37.61 to 34.19, while AR $\mathbf { A R } _ { 1 0 }$ decreases from 50.20 to 40.27, indicating a larger reduction in object coverage when multiple predictions are allowed. These results show that the full training configuration benefits from the larger synthetic dataset, while the reduced configuration retains substantial localization performance. Since the number of epochs is fixed, reducing the dataset also reduces the number of optimization updates. This experiment therefore measures the effect of data scale under a fixed-epoch schedule, rather than isolating data diversity under a fixed computational budget.

## F Qualitative Comparison of Mask Localization Performance.

Figs. 7 and 8 provide additional top-5 confident mask predictions across real-world X-ray datasets, where the original scans are converted to grayscale to make the predicted masks easier to inspect. SAM2 often produces sparse or incomplete masks, especially for low-contrast and overlapped objects, while SAM3 tends to generate larger but noisy regions that frequently spill into background or merge nearby structures. UnSAMv2 improves the objectness of predicted regions, but its mask extents remain unstable under heavy superposition and complex baggage layouts. In contrast, LAO-X produces more object-aligned top-confidence masks, with cleaner boundaries, better instance separation, and stronger preservation of fine structures. These visualizations also show that LAO-X can recover plausible objects beyond the manually annotated prohibited items, supporting its ability to learn a more general X-ray localization prior rather than only fitting labeled target categories.

## G Quantitative and Qualitative Analysis of Interactive Multi-Granularity Segmentation.

**Quantitatively analysis:** Fig. 10 analyzes how the queried granularity $g   \in   [ 0 . 1 , 1 . 0 ]$ affects localization accuracy of LAO-X. On DET-COMPASS, $\mathrm { A P _ { 5 0 } }$ increases almost monotonically with $g ,$ indicating that larger granularity encourages holistic masks that better align with fully annotated boxes. On real-world prohibited-item benchmarks, the optimal $g$ is dataset-dependent: PIDray favors coarse predictions (best around $g \approx 0 . 8 )$ , while on PIXray, performance varies non-monotonically with granularity, with a local peak around $g = 0 . 3$ and the highest $\mathrm { A P _ { 5 0 } }$ at $g = 1 . 0$ Though the inherent distribution of object scale shifts across different datasets, the proposed methods maintain strong capability at granularity 1.0. Overall, the sweep confirms that granularity is a practical control knob: LAO-X can adapt its output scale to different datasets and labeling regimes, and we report the optimal g for each benchmark in all quantitative comparisons.

**Qualitative analysis:** We evaluate the interactive segmentation capabilities of LAO-X by querying images with the same point prompt across different granularity values $g .$ As shown in Figs. 9, 11 and 12, UnSAMv2 exhibits unstable behavior where changing g often triggers incorrect mask shifts, such as expanding into the background or failing to define distinct parts under overlap. In contrast, LAO-X responds to $g$ in a stable and monotonic manner: a smaller g produces compact part-level regions, while a larger g progressively expands toward the holistic object mask. This consistency, even in cluttered scans, confirms that our multi-granularity supervision enables the model to learn reliable, scale-conditioned localization priors for X-ray security imagery.

Table 12: Localization of low-attenuation objects. We report LAO-X’s box $\mathrm { A P _ { 5 0 } }$ on the full DET-COMPASS evaluation set and its official invisible subset. The lower performance on the invisible subset highlights the difficulty of localizing objects with extremely weak attenuation cues.

| Evaluation set | $\mathrm { A P _ { 5 0 } }$ |
| --- | --- |
| DET-COMPASS, full set | 63.39 |
| DET-COMPASS, invisible subset | 26.69 |

Table 13: Localization under extreme overlap on the PIDray Hidden subset. LAO-X achieves the highest box AP and $\mathrm { A R _ { 1 } }$ among the evaluated methods, while its lower $\mathrm { A R _ { 1 0 } }$ than SAM3 and UnSAMv2 indicates incomplete recovery of heavily superposed instances. The best results are shown in bold.

| Method | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>50</sub>:95 | AR<sub>1</sub> | AR<sub>10</sub> |
| --- | --- | --- | --- | --- | --- |
| SAM2 | 0.03 | 0.02 | 0.02 | 0.34 | 0.36 |
| SAM3 | 4.18 | 2.13 | 2.27 | 7.74 | 31.35 |
| UnSAMv2 | 3.84 | 1.18 | 1.61 | 8.05 | 19.59 |
| LAO-X | 5.87 | 2.60 | 2.98 | 11.92 | 14.60 |

## H Failure Cases and Limitations

**Low-attenuation objects.** As shwon in Table 12, very weak attenuation remains a challenging regime for LAO-X. On the official invisible subset of DET-COMPASS, LAO-X achieves $2 6 . 6 9 \: \mathrm { A P _ { 5 0 } }$ substantially below its 63.39 $\mathrm { A P _ { 5 0 } }$ on the full evaluation set. Objects made primarily of thin plastic, fabric, or paper may provide attenuation cues close to the background, making their boundaries difficult to distinguish. In such cases, LAO-X may produce fragmented masks or miss the object entirely. These results qualify the scope of category-agnostic localization: removing a predefined semantic vocabulary does not eliminate the difficulty of recovering objects with weak image evidence.

**Extreme overlap.** As shwon in Table 13, on the PIDray Hidden subset, where target objects are heavily superposed with surrounding contents, LAO-X achieves the highest $\mathrm { A P _ { 5 0 } ,   A P _ { 7 5 } ,   A P _ { 5 0 } ^ { 9 5 } }$ , and $\mathbf { A R } _ { 1 }$ among the evaluated methods. However, its $\mathbf { A } \mathbf { R } _ { 1 0 }$ is 14.60, below SAM3 at 31.35 and UnSAMv2 at 19.59. Thus, stronger AP and top-ranked object coverage do not imply that LAO-X recovers all instances when more predictions are permitted. Typical errors include merging neighboring objects into a single region, predicting only a component of an object, and missing instances whose attenuation patterns are dominated by overlapping contents. The low absolute AP across all methods further highlights the difficulty of this setting.

Scope of synthesis and deployment. PXISL recomposes real X-ray object measurements and backgrounds in the absorbance domain, preserving the additive attenuation structure used by our synthesis model. It does not explicitly simulate scattering, beam hardening, detector noise, calibration differences, or scanner-specific pseudo-color mappings. Consequently, performance across the evaluated datasets does not guarantee robustness to every scanner or operating condition. Together with the failure cases above and the limitations of partial annotations, this motivates using LAO-X as an assistive localization front end for downstream recognition and human inspection. Practical use requires validation and calibration on the target scanner, human oversight, and monitoring of missed objects and other failure modes.

## I Broader Impact

The primary motivation of this work is to improve open-world object localization in X-ray security screening. By adapting a promptable localization model to X-ray scans without manual X-ray training annotations, LAO-X will support beneficial applications such as assisting human operators, improving inspection efficiency, and helping identify unusual or previously unseen objects in cluttered baggage.

Because LAO-X learns from unlabeled X-ray data and physics-guided synthetic samples, it may reduce the need for expensive expert annotation and make X-ray perception research more scalable.

At the same time, X-ray security screening is a safety-critical application. Incorrect predictions may have practical consequences: false negatives may miss dangerous items, while false positives may increase unnecessary manual inspection or delay passengers. The method may also be affected by scanner differences, dataset bias, unusual object configurations, or changes in operating conditions. For these reasons, LAO-X should be used as an assistive tool rather than as the sole basis for security decisions. Responsible deployment requires human oversight, careful validation on the target scanner and environment, clear communication of system uncertainty, and continuous monitoring for failure cases after deployment.

![](images/page_20_image_0.jpg)

Figure 7: More on comparison of masks with top-5 confidence across real-world X-ray datasets. To highlight the predicted mask, we convert the original image to a grayscale image in our visualizations.

![](images/page_21_image_0.jpg)

Figure 8: More on comparison of masks with top-5 confidence across real-world X-ray datasets. To highlight the predicted mask, we convert the original image to a grayscale image in our visualizations.

![](images/page_22_image_0.jpg)

Figure 9: Granularity comparison with UnSAMv2 on CLCXray. Green overlays are predicted masks at the queried granularity g (shown under each column; same image prompt, only g changes). UnSAMv2 is unstable and may collapse to over-segmenting large regions, while LAO-X follows g more consistently, transitioning from part-level (smaller g) to holistic masks (larger g) under heavy overlap.

![](images/page_22_chart_2.jpg)

![](images/page_22_chart_3.jpg)

![](images/page_22_chart_4.jpg)

Figure 10: Granularity sweep of LAO-X. $\mathrm { A P _ { 5 0 } }$ as a function of the queried granularity $g \in [ 0 . 1 , 1 . 0 ]$ on DET-COMPASS and real-world X-ray benchmarks.

![](images/page_23_image_0.jpg)

(a) DvXray

![](images/page_23_image_2.jpg)

(b) HiXray

Figure 11: More on Granularity comparison with UnSAMv2 on DvXray and HiXray.

![](images/page_24_image_0.jpg)

(a) PIXray

![](images/page_24_image_2.jpg)

(b) PIDray

Figure 12: More on Granularity comparison with UnSAMv2 on PIXray and PIDray.

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The abstract and introduction claim a self-supervised framework for categoryagnostic X-ray object localization without human annotations. These claims are supported by the method in Sec. 3, the implementation and evaluation protocol in Sec. 4, and the quantitative and qualitative results on six X-ray benchmarks.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: The conclusion discusses limitations related to scanner-dependent pseudocolor mappings and future work on color-mapping sampling for more robust synthesis. Appendix A also discusses scanner-dependent availability of dual-energy channels and how the synthesis reduces to single-channel absorbance-domain composition when only single-energy scans are available.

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

Justification: The paper does not present formal theoretical results, theorems, or proofs. The mathematical expressions describe the proposed saliency computation, Beer–Lambert-based synthesis, and granularity labeling used in the empirical method.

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

Justification: The paper specifies the training data source, evaluation datasets, saliencymining procedure, synthesis equations, curriculum stages, model backbone, trainable modules, optimizer, learning rates, batch size, and evaluation protocol in Sec. 3, Sec. 4, and Appendix A. Baseline implementation details for SAM2 and SAM3 are further provided in Appendix A.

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

Justification: Source code and execution instructions will be made publicly available upon publication. The experiments use publicly available datasets and models where applicable, and the paper provides sufficient methodological and experimental details to support reproduction.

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

Justification: The implementation details specify the unlabeled training source, test-only datasets, frozen CLIP encoder, CutLER configuration, number of synthetic scenes, SAM2- small backbone, LoRA rank, optimizer, weight decay, batch size, scheduler, learning rates, epochs, object-count ranges, overlap ranges, and evaluation metrics. Additional segmentation and baseline details are given in the appendix.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

## Answer: [No]

Justification: In line with prior X-ray detection and segmentation works, and due to the computational cost of the full training and evaluation pipeline, we report single-run results without error bars or confidence intervals.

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

Justification:The paper reports that experiments were run on 8 NVIDIA H100 GPUs with 80GB memory. The total compute cost is estimated to be approximately 50 GPU hours.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: We have reviewed the NeurIPS Code of Ethics and believe that this work conforms to it. The work uses existing X-ray datasets, focuses on assistive security-screening research, and discusses safety-critical deployment considerations.

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: The paper discusses broader impacts in Appendix I. It describes potential benefits for assisting X-ray security screening and reducing expert annotation needs, while also noting safety-critical risks such as false negatives, false positives, scanner-domain shifts, and the need for human oversight and target-environment validation.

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

Justification: The paper does not release a new dataset or a high-risk pretrained model. The released artifact is source code for research reproduction, while all component models and datasets remain subject to their original usage terms.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer:[Yes]

Justification: All models and datasets used in this work, including COMPASS-XP, DET-COMPASS, CLCXray, DvXray, PIXray, HiXray, PIDray, CLIP, SAM2, SAM3, CutLER, UnSAMv2, and LoRA, are cited in the manuscript. The released code will document the corresponding licenses and usage terms of these assets.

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

Justification: The only new asset released is the LAO-X source code, which will be made publicly available upon publication. Sufficient methodological detail to reimplement the method independently is provided in Section 3 and Appendix A.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing experiments or research with human subjects. It uses existing X-ray datasets and self-supervised training from unlabeled scans.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper does not involve human subjects, crowdsourcing, or participant studies, so IRB approval is not applicable.

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: The core method does not use LLMs as a methodological component. Any use of LLMs is solely for grammar and formatting assistance.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.