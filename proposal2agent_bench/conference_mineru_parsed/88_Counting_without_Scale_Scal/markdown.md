# Counting Without Scale: Scale-Consistent Error Correction for Crowd Counting

**Yi-Kuan Hsieh** Department of Artificial Intelligence National Yang Ming Chiao Tung University Tainan, Taiwan (R.O.C.) yikuan0725@gmail.com

**Xin Li** Department of Computer Science State University of New York at Albany Albany, NY, USA xin.li@mail.wvu.edu

**Kuan-Chuan Peng** Mitsubishi Electric Research Labs (MERL) Cambridge, MA, USA kpeng@merl.com

**Ming-Ching Chang** Department of Electrical & Computer Engineering State University of New York at Albany Albany, NY, USA mingching@gmail.com

**Chi-Chia Sun** Department of Electronic & Computer Engineering National Taiwan University of Science and Technology Taipei, Taiwan (R.O.C.) chichiasun@ntust.edu.tw

**Yu-Chee Tseng** Department of Artificial Intelligence National Yang Ming Chiao Tung University Tainan, Taiwan (R.O.C.) yc0405@gmail.com

**Jun-Wei Hsieh** Department of Artificial Intelligence National Yang Ming Chiao Tung University Tainan, Taiwan (R.O.C.) jwhsieh@nycu.edu.tw

## Abstract

Crowd counting is a vital computer vision task with wide-ranging applications, from public surveillance to urban planning. A persistent challenge is achieving scale invariance despite noisy labels, as humans often make counting errors with similar objects. Most existing methods struggle to maintain consistency and robustness when testing images differ in scale from the training data. We propose ScaLe-aware Invariance and Correcting Errors (SLICE) for robust crowd counting, a novel scaleaware loss function that improves scale invariance, enabling consistent and robust predictions under varying scales and annotation noise. The loss function combines two components: a scale-invariance term that applies multiscale supervision to enforce consistency across density maps of the same scene, and an error correction term that addresses inevitable annotation noise by modeling label uncertainty with probabilistic methods such as a mixture of Gaussians. SLICE is modelagnostic and integrates easily into existing crowd counting architectures without extra computational overhead during inference. Extensive experiments on five benchmark datasets show that SLICE greatly improves scale invariance and cross-dataset generalization, achieving the state-of-the-art results in challenging scenarios. Using CrowdDiff, Steerer, and CrowdFormer as baselines, SLICE lowers mean absolute error (MAE) by 5–7% by addressing annotation noise and scale variation.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding author: jwhsieh@nycu.edu.tw</span></small>

![](images/page_1_image_0.jpg)

Figure 1: Overview of our proposed crowd counting framework SLICE: A new scale-invariance loss promotes consistency across density maps generated at different scales of the same scene. A scale-aware correction term models annotation uncertainty using a mixture of Gaussians, ensuring reliable predictions despite resolution changes. The input image of size W × H is processed by a CNN- or Transformer-based model to generate density maps at multiple scales $( W / 2 \times H / 2 , W \times H$ and 2W × 2H).

Applying the scale-invariance term across multiple scales further cuts MAE by up to 15%.

## 1 Introduction

Two fundamental challenges, namely scale variation and annotation noise, limit the generalization and robustness of current crowd counting models. Scale variation occurs when people in the same scene appear at different sizes due to perspective distortion, camera angles, and varying distances [10, 36, 40]. For example, individuals closer to the camera look much larger than those farther away, though each contributes equally to the count. While humans naturally maintain consistent estimates across scales and viewpoints, most AI models struggle to generalize beyond the scales seen in training. When analyzing the same scene at different zoom levels, models often produce inconsistent counts, revealing their sensitivity to scale. This highlights the need for scale-invariant models that perform consistently across diverse real-world settings.

Annotation noise presents another major challenge [33]. Large datasets frequently contain inaccurate or inconsistent labels. This is especially true in dense crowds, where manual annotation is error-prone and automated methods, such as L2-norm [17, 32, 2] or Bayesian Loss [21], can be unreliable. This is partly because humans find counting many similar objects difficult, often losing track of which ones have been counted. Such noisy labels can mislead models during training, reducing accuracy. To address annotation noise, [33] proposed a training framework that models noise probabilistically and adjusts the loss function. While effective, their method focuses on fixed-scale training and does not solve the problem of scale invariance.

To address the aforesaid issues, we propose the ScaLe-aware Invariance and Correcting Errors (SLICE), a scale-aware loss function for robust crowd counting. SLICE is motivated by two key ideas. Inspired by self-supervised crowd counting methods [19, 38, 1], we enforce scale invariance as a self-supervision constraint, requiring consistent counting results across multiscale representations of the same scene. A similar insight appears in AutoScale [40], where the counting module learns to scale dense regions based on camera distance. Unlike AutoScale, we use resampling-based data augmentation to enforce cross-scale consistency. To handle spatial variation in density maps and annotation noise, we propose a scale-aware error correction module. This module uses probabilistic models like mixtures of Gaussians to explicitly capture uncertainty from scale variations and manual annotations for error correction. We hypothesize that scale invariance and error correction can complement each other in a self-supervised way.

SLICE improves crowd counting models’ robustness to both scale variation and annotation noise. SLICE encourages scale-invariant counting by using predicted heatmaps at multiple resolutions for each training image. We introduce a **scale-invariance loss** term to promote consistency across density maps generated from different scales of the same scene [10]. Since accurately locating each person’s head center is challenging, especially for small or distant subjects, annotation noise is unavoidable. To address this, we introduce a **scale-aware correction term** that models annotation errors by incorporating uncertainty through probabilistic models like mixtures of Gaussians [9]. With these two terms, SLICE is model-agnostic, needs no architecture change, and integrates easily with existing CNN-, transformer-, and diffusion-based crowd-counting models.

Extensive experiments on multiple benchmark datasets show that SLICE significantly improves performance under varying levels of scale variation and annotation noise. These results validate the efficacy of our scale-invariant training strategy and highlight its potential to make crowd counting more reliable in real-world, unconstrained environments. Our main contributions are summarized below:

• **Scale-aware learning framework**: We propose SLICE, a scale-aware loss function that makes crowd counting models more robust to scale variation and annotation noise. This encourages the model to learn consistent counting patterns across scales, improving generalization without relying on scale-specific assumptions.

• **Generalization across scales without architectural changes**: Unlike previous methods that depend on specific architectures like multi-column networks or scale-aware attention, SLICE is architecture-agnostic and easily integrates with existing CNN-based or generative models. This makes it practical and scalable.

• **Robust supervision via scale-consistent loss**: To handle real-world label noise, we adopt a scale-consistent supervision strategy inspired by prior work on noise modeling. Combining scale invariance with error correction helps reduce the impact of noisy labels by jointly supervising predictions at multiple resolutions.

• **Consistent performance gain across models and datasets**: We conduct extensive experiments using CrowdDiff, Steerer, and CrowdFormer as baselines on five benchmark datasets. Table 2 shows that SLICE reduces mean absolute error (MAE) by 5–7% by addressing annotation errors and scale variation. Applying the scale-invariance term across multiple scales further reduces MAE by up to 15%.

## 2 Our proposed method – SLICE

## 2.1 Crowd counting density map

Traditional crowd counting methods often treat the task as a density regression problem [33, 16, 30]. Given an input image I with $N$ people, let $\mathbf { H } _ { i }$ be the true head location of the i-th person. At any pixel location x in $\widetilde { \mathcal { Z } } ,$ the crowd density $\mathbf { D } ( x )$ is computed as the sum of Gaussian kernels centered at the annotated head position.

During training, a model learns to predict the density map D from the input image I using a regression function $f ( \mathcal { I } )$ . The learning objective is typically defined using the mean squared error (MSE) loss, $\mathcal { L } ( \mathbf { D } , f ( \mathcal { \mathring { I } } ) ) = | \mathbf { D } - f ( \mathcal { I } ) | ^ { 2 } ,$ , or a Bayesian loss [21]. The final crowd count is estimated by summing the predicted density values over all pixels in the image. However, prior works [16, 30, 33] use a fixed variance β for all instances, disregarding the fact that head sizes vary with perspective. To overcome this, we propose a scale-aware formulation using a mixture of S Gaussian kernels with variances $\{ \beta _ { s } \} _ { s = 1 } ^ { S }$ . The revised density is:

$$
\begin{aligned} { \mathbf { D } ( x ) } & { { } = \frac { 1 } { S } \sum _ { i = 1 } ^ { N } \sum _ { s = 1 } ^ { S } \mathcal { N } ( x \mid \mathbf { H } _ { i } , \beta _ { s } \mathbf { I } ) } & { = \frac { 1 } { S } \sum _ { s = 1 } ^ { S } \mathbf { D } _ { s } ( x ) , } \\ \end{aligned}\tag{1}
$$

where $\mathbf { D } _ { s } ( x ) \thinspace = \thinspace \textstyle \sum _ { i = 1 } ^ { N } \mathcal { N } ( x \thinspace \thinspace \vert \thinspace \thinspace \mathbf { H } _ { i } , \beta _ { s } \mathbf { I } )$ is the i-th Gaussian kernel at scale s. Given a predicted density map $\mathbf { D } _ { s } ( x )$ for image $\mathcal { I } _ { s }$ , the total count $N _ { s }$ is computed as $\textstyle N _ { s } = \sum _ { x _ { j } \in \mathcal { I } _ { s } } \mathbf { D } _ { s } ( x _ { j } ) ^ { \prime }$

## 2.2 Crowd counting scale-invariance loss

Previous crowd counting studies typically assume a fixed input resolution, such as $W \times H$ . Consequently, prior models and loss functions are generally designed to operate effectively only at this single scale. When applied to images with other resolutions, their performance often degrades significantly. To adapt to multiple scales, prior works typically require retraining on more images of varying sizes, which substantially increases training time and does not guarantee consistent accuracy.

(a)

![](images/page_3_image_1.jpg)

(b)

![](images/page_3_chart_3.jpg)

Figure 2: Modeling uncertainty for crowd counting: (a) Inaccurate annotations lead to biased mean (red dots deviating from the human face centers). (b) Varying camera distance yields a positively skewed head-size distribution $\beta ,$ reflecting variance change.

To address this limitation, we propose a novel **Scale-Invariance Loss** $\mathcal { L } _ { S I }$ specifically designed to enhance the model’s robustness to scale changes without requiring additional multi-scale training. As illustrated in Fig. 1, our method SLICE generates density maps at multiple resolutions $\widehat { \big ( \frac { W } { 2 } \times \frac { H } { 2 } }$ $W \times H .$ and $2 W \times 2 H )$ from a single input image. The red arrows indicate the mutual supervision mechanism between different scales, ensuring consistency across them. $\mathcal { L } _ { S I }$ is defined as:

$$
\mathcal { L } _ { S I } = \| N _ { s _ { 1 } } - N _ { s _ { 2 } } \| + \| N _ { s _ { 2 } } - N _ { s _ { 3 } } \| + \| N _ { s _ { 3 } } - N _ { s _ { 1 } } \| ,\tag{2}
$$

where $N _ { s _ { i } }$ for $i = 1 , 2 , 3$ denote the predicted number of people, respectively. The definition of $N _ { s }$ is provided in Eq. (5). From a practical standpoint, no single resolution should be given priority over another. The counting task is inherently invariant to the scale of observation, including arbitrary resolutions (e.g., fractional sampling rates), and each scale provides equally informative signals. Accordingly, the training objective should enforce this principle by assigning equal weight to all terms in Eq. 5. A key advantage of SLICE is that it requires training at only one resolution $( W \times H )$ and produces a prediction heatmap of the same resolution during inference. The proposed scale-invariance term naturally enforces cross-scale consistency, enabling the model to achieve high accuracy without relying on additional multi-scale data augmentation or retraining.

## 2.3 Scale-aware modeling of noisy annotations

We address the uncertainty in manual annotations of human head positions, as illustrated in Fig. 2(a). Such point-wise annotation inaccuracies introduce significant noise into the training data for imagebased crowd density estimation. In [9], a scale-aware annotation error model was proposed. It represents head density in single-scale images using a mixture of Gaussian distributions, requiring estimation of the mixing weights $w _ { s }$ . Inspired by [9], we propose a novel annotation error model that forgoes the need to estimate mixing weights. Instead, our method SLICE constructs a scale-aware error correction term directly from each scale image $\mathcal { I } _ { s }$ , thereby simplifying the model and reducing parameter dependence. This streamlined formulation improves both correction efficiency and stability across scales. Throughout the remainder of this paper, all symbolic notation aligns with that used in [9].

Let $\tilde { \mathbf { H } } _ { i }$ denote the annotated head position of the i-th person with potential error, and $\varepsilon _ { i }$ denote the corresponding noise, such that $\tilde { \mathbf { H } } _ { i } = \mathbf { H } _ { i } + \boldsymbol { \varepsilon } _ { i }$ . We assume $\varepsilon _ { i } \overset { i . i . d } { \sim } \mathcal { N } ( 0 , \alpha \mathbf { I } )$ , where α denotes the annotation noise variance. Given a Gaussian kernel with variance $\beta _ { s }$ placed at each head location, we define $q _ { i } = x - \mathbf { H } _ { i }$ , the offset from pixel x to the true head position. When annotation noise is considered, the density at pixel x is modeled as:

$$
\begin{aligned} { \mathbb { D } ( x ) } & { { } = \frac { 1 } { S } \sum _ { i = 1 } ^ { N } \sum _ { s = 1 } ^ { S } \mathcal { N } ( x \mid \tilde { \mathbf { H } } _ { i } , \beta _ { s } \mathbf { I } ) } \\ { } & { { } = \frac { 1 } { S } \sum _ { i = 1 } ^ { N } \sum _ { s = 1 } ^ { S } \mathcal { N } ( q _ { i } \mid \varepsilon _ { i } , \beta _ { s } \mathbf { I } ) . } \\ \end{aligned}\tag{3}
$$

Let $\phi _ { i } ^ { s } ( x ) = \mathcal { N } ( q _ { i } \mid \varepsilon _ { i } , \beta _ { s } \mathbf { I } )$ which denotes the i-th Gaussian kernel at the i-th location and at scale s. Let $\begin{array} { r } { \mathbb { D } _ { s } ( x ) = \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { s } ( x ) } \end{array}$ , the full density is:

$$
\mathbb { D } ( x ) = \frac { 1 } { S } \sum _ { s = 1 } ^ { S } \mathbb { D } _ { s } ( x ) .\tag{4}
$$

Let $\mathcal { I } _ { s }$ be the image domain rescaled for scale $s ,$ with $J _ { s }$ pixels. For each pixel $x _ { j } \in \mathcal { I } _ { s }$ , the scalespecific density vector is $\mathbb { D } _ { s } = [ \mathbb { D } _ { s } ( x _ { 1 } ) , \ldots , \mathbb { D } _ { s } ( x _ { J _ { s } } ) ]$ . The total count $N _ { s } ^ { - }$ at scale s is computed as:

$$
N _ { s } = \sum _ { x _ { j } \in \mathcal { I } _ { s } } \mathbb { D } _ { s } ( x _ { j } ) .\tag{5}
$$

We then approximate the random variable $\mathbb { D } _ { s }$ using a multivariate Gaussian $\hat { p } ( \mathbb { D } _ { s } ) \sim \mathcal { N } ( \mu _ { s } , \Sigma _ { s } )$ with mean:

$$
\begin{aligned} { \mu _ { s } } & { { } = \mathbb { E } [ \mathbb { D } _ { s } ] = \sum _ { i = 1 } ^ { N } \mathbb { E } [ \mathcal { N } ( q _ { i } \mid \varepsilon _ { i } , \beta _ { s } \mathbf { I } ) ] } \\ { } & { { } = \sum _ { i = 1 } ^ { N } \mathcal { N } ( q _ { i } \mid 0 , ( \alpha + \beta _ { s } ) \mathbf { I } ) = \sum _ { i = 1 } ^ { N } \mu _ { i } ^ { s } , } \\ \end{aligned}\tag{6}
$$

where $\begin{aligned} { \mu _ { i } ^ { s } = \mathcal { N } ( q _ { i } \mid 0 , ( \alpha + \beta _ { s } ) \mathbf { I } ) } \\ \end{aligned}$ . The variance is:

$$
\begin{aligned} { \Sigma _ { s } ^ { 2 } } & { { } = \operatorname { V a r } ( \mathbb { D } _ { s } ) = \mathbb { E } [ \mathbb { D } _ { s } ^ { 2 } ] - \mathbb { E } [ \mathbb { D } _ { s } ] ^ { 2 } , } \\ { } & { { } \approx \sum _ { i = 1 } ^ { N } \left[ \frac { 1 } { 4 \pi \beta _ { s } } \mathcal { N } ( q _ { i } \mid 0 , ( \beta _ { s } / 2 + \alpha ) \mathbf { I } ) - ( \mu _ { i } ^ { s } ) ^ { 2 } \right] . } \\ \end{aligned}\tag{7}
$$

We derive the full covariance matrix $\Sigma _ { s }$ between pixels $x _ { j }$ and $x _ { k }$ . Since $\begin{array} { r } { \mathbb { D } _ { s } ( x ) = \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { s } ( x ) } \end{array}$ , the diagonal of the scale-aware convairance matrix is:

$$
\begin{aligned} { \Sigma _ { x _ { j } , x _ { k } } ^ { s } } & { { } = \operatorname { C o v } ( \mathbb { D } _ { s } ( x _ { j } ) , \mathbb { D } _ { s } ( x _ { k } ) ) } \\ { } & { { } = \sum _ { i = 1 } ^ { N } \left[ \Omega _ { i } ^ { s } ( x _ { j } , x _ { k } ) - \mu _ { i } ^ { s } ( x _ { j } ) \mu _ { i } ^ { s } ( x _ { k } ) \right] , } \\ \end{aligned}\tag{8}
$$

where $\begin{array} { r } { \Omega _ { i } ^ { s } ( x _ { j } , x _ { k } ) = \mathbb { E } [ \phi _ { i } ^ { s } ( x _ { j } ) \phi _ { i } ^ { s } ( x _ { k } ) ] } \end{array}$ . This scale-aware probabilistic framework offers a principled way to model the expected density with uncertainty and spatial correlation arising from annotation noise and object scale.

## 2.4 Scale-invariant correction loss function

To ensure that the predicted density map near each annotation satisfies the condition of density values summing to 1, we define the regularizer $\mathcal { R } _ { i } ^ { s }$ for the i-th annotation point as:

$$
\mathcal { R } _ { i } ^ { s } = \left| \sum _ { j } \mathbb { D } _ { s } ( x _ { j } ) \frac { \phi _ { i } ^ { s } ( x _ { j } ) } { \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { s } ( x _ { j } ) } - 1 \right| ,\tag{9}
$$

where $\mathbb { D } _ { s } ( x _ { j } )$ is the j-th term of $\mathbb { D } _ { s } .$ Let $\bar { \mathbb { D } } _ { s } = \mathbb { D } _ { s } - \mu _ { s }$ . The Scale-aware Correction loss function $( \mathcal { L } _ { S C } )$ is:

$$
\mathcal { L } _ { S C } ^ { s } = \bar { \mathbb { D } } _ { s } ^ { T } ( \hat { \Sigma } ^ { s } ) ^ { - 1 } \bar { \mathbb { D } } _ { s } + \sum _ { i = 1 } ^ { N } \mathcal { R } _ { i } ^ { s } ,\tag{10}
$$

where $\hat { \Sigma } ^ { s }$ is the low-rank approximation of $\operatorname { E q . }$ (8) and the second term is the accumulation of regularization terms from Eq. (9). In the previous section, we explored the design of scale-aware correction under annotation errors; however, no adjustments were made for scale invariance. A straightforward approach to addressing this issue, as illustrated in Fig. 1, is to leverage the fact that scale-aware estimation inherently produces density maps at different scales. By enforcing mutual supervision between these scale-specific density maps, we ensure that their estimated counts remain consistent across different scales. This design effectively mitigates the issue where variations in resolution lead to discrepancies in estimated crowd counts. At the beginning, $N _ { s }$ is estimated from Is based on $\mathcal { L } _ { S C } ^ { s } .$ . The final result N is fine-tuned by optimizing the final loss function:

Table 1: MAE and MSE (lower is better) increase significantly when tested at different resolutions compared to the original for CrowdDiff, Steerer, and CrowdFormer on five datasets. The red values mark the best results.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Sizes</td><td colspan="2">QNRF</td><td colspan="2">SHHA</td><td colspan="2">SHHB</td><td colspan="2">NWPU</td><td colspan="2">JHU-CROWD++</td></tr><tr><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td></tr><tr><td rowspan="3">CrowdDiff [25]</td><td>(H, W)</td><td>68.9</td><td>125.6</td><td>47.4</td><td>75.0</td><td>5.7</td><td>8.2</td><td>57.8</td><td>221.2</td><td>47.3</td><td>198.9</td></tr><tr><td>(2H, 2W)</td><td>75.8</td><td>146.7</td><td>59.2</td><td>89.3</td><td>6.5</td><td>9.2</td><td>63.1</td><td>255.4</td><td>58.3</td><td>221.9</td></tr><tr><td>(H/2, W/2)</td><td>80.4</td><td>159.8</td><td>56.3</td><td>86.1</td><td>6.7</td><td>9.4</td><td>61.5</td><td>245.1</td><td>57.6</td><td>218.7</td></tr><tr><td rowspan="3">Steerer [8]</td><td>(H, W)</td><td>74.3</td><td>128.3</td><td>54.5</td><td>86.9</td><td>5.8</td><td>8.5</td><td>63.7</td><td>309.8</td><td>54.3</td><td>238.3</td></tr><tr><td>(2H, 2W)</td><td>87.6</td><td>154.4</td><td>62.3</td><td>98.4</td><td>6.9</td><td>9.7</td><td>70.2</td><td>339.1</td><td>67.1</td><td>266.4</td></tr><tr><td>(H/2, W/2)</td><td>85.2</td><td>148.9</td><td>64.7</td><td>99.5</td><td>6.4</td><td>9.1</td><td>74.3</td><td>354.8</td><td>65.7</td><td>260.9</td></tr><tr><td rowspan="3">CrowdFormer [42]</td><td>(H, W)</td><td>78.8</td><td>136.1</td><td>56.9</td><td>97.4</td><td>5.7</td><td>9.6</td><td>67.1</td><td>301.6</td><td>59.8</td><td>274.2</td></tr><tr><td>(2H, 2W)</td><td>91.7</td><td>189.8</td><td>68.4</td><td>113.8</td><td></td><td>6.8</td><td>11.3 74.2</td><td>340.5</td><td>69.1</td><td>310.8</td></tr><tr><td>(H/2, W/2)</td><td>90.3</td><td>180.1</td><td>70.3</td><td>115.6</td><td>6.7</td><td>10.8</td><td>76.7</td><td>355.3</td><td>67.8</td><td>307.4</td></tr></table>

$$
\mathcal { L } = \lambda \mathcal { L } _ { S I } + \sum _ { s = 1 } ^ { S } \mathcal { L } _ { S C } ^ { s } ,\tag{11}
$$

where $\mathcal { L } _ { S I }$ is defined in Eq. (2) and λ controls the tradeoff between scale-invariance constraint and error correction consistency enforcement. The term $\mathcal { L } _ { S I }$ allows density maps of different scales to supervise each other and serve as a supervisory and check-and-balance function. Ablation studies on λ are reported in the supplementary material.

## 3 Experimental results

We evaluated the effectiveness of the proposed scale-invariant loss by applying it to several State-of-the-Art (SoTA) crowd counting models based on CNNs, diffusion models, and Transformers. These three representative models—CrowdDiff [25], Steer [8], and CrowdFormer [42]—corresponding to diffusion-based, CNN-based, and Transformer-based SoTA crowd counting methods, respectively, are selected in this paper for performance evaluation and comparison. These models represent the current SoTA in their respective categories. We did not include comparisons to CLIP-based models such as CLIP-EBC, because they leverage CLIP’s text encoder and thus deviate from our image-only setting; our definition of scale invariance is designed for pure visual models rather than language-supervised hybrids. For each model, we conducted a comparative analysis between variants trained with and without our loss function to assess its impact on performance across different input scales. Experiments were performed on six public benchmark datasets: UCF-QNRF [13], UCF CC 50 [12], NWPU-Crowd [37], ShanghaiTech Part A [43], ShanghaiTech Part B [43], and JHU-CROWD++ [31]. The results show that our method SLICE is model-agnostic and that incorporating our loss consistently enhances scale robustness and improves counting accuracy across diverse model architectures. All training stage parameters are listed in Appendix Table 5. All training is performed on a machine with NVIDIA RTX 4090 GPU.

## 3.1 Model training parameters

SLICE was pre-trained on ImageNet [6] using the Adam optimizer. Given the varying image dimensions in the datasets, we crop patches of a fixed size at random locations and then augment the data by random horizontal flipping with a probability of 0.5. We specify the learning rates used during training for each dataset in Table 5. To stabilize the training loss change, we use batch sizes of 12. The learning rates and batch sizes were selected according to the complexity of each dataset. For more complex datasets, larger updates to the model’s weights are needed to ensure convergence during training. In contrast, simpler datasets require smaller learning rates to avoid overshooting the optimal point during gradient descent. For the ShanghaiTech and JHU datasets, higher learning rates were chosen due to their greater complexities and diversities. Similar to other SoTA methods [8, 25], we use mean absolute error (MAE) and mean squared error (MSE) as evaluation metrics.

Table 2: Comparison of MAE and MSE (the lower the better) under different input resolutions, with and without the proposed Scale-Invariance (SI) and Scale-aware Correction (SC) terms. The colored values mark the best results in each case.

<table><tr><td rowspan="2">Models</td><td rowspan="2">Rows SI SC</td><td rowspan="2"></td><td rowspan="2">Sizes</td><td colspan="2">QNRF</td><td colspan="2">SHHA</td><td colspan="2">SHHB NWPU</td><td colspan="2">JHU-CROWD++</td><td colspan="2">Improv. Ratio</td></tr><tr><td></td><td>MAE MSE MAE MSE</td><td></td><td></td><td></td><td></td><td>MAE MSE MAE MSE MAE</td><td>MSE</td><td>MAE</td><td>MSE</td></tr><tr><td rowspan="5">CrowdDiff</td><td>1</td><td></td><td>(H, W)</td><td></td><td>68.9125.6 47.4</td><td>75.0</td><td>5.7</td><td>8.2</td><td></td><td>57.8 221.2 47.3</td><td>198.9</td><td></td><td></td></tr><tr><td>2</td><td>x x</td><td>(H/2, W/2)</td><td></td><td>75.8146.7 59.2</td><td>89.3</td><td>6.5</td><td>9.2</td><td>63.1</td><td>255.4 58.3</td><td>221.9</td><td></td><td></td></tr><tr><td>3</td><td></td><td>(2H, 2W)</td><td></td><td>80.4 159.8 56.3</td><td>86.1</td><td>6.7</td><td>9.4</td><td>61.5</td><td>245.1 57.6</td><td>218.7</td><td>1</td><td></td></tr><tr><td>4</td><td></td><td>(H, W)</td><td>67.3</td><td>106.5 45.7</td><td>73.1</td><td>5.5</td><td>7.6</td><td>55.7</td><td>204.946.1</td><td>184.7</td><td>+3.1 % +7.9 %</td><td></td></tr><tr><td></td><td>x √</td><td>(H/2, W/2)</td><td>73.1</td><td>139.6 57.3</td><td>86.6</td><td>6.3</td><td>8.7</td><td>61.4</td><td>243.8 57.5</td><td>218.1</td><td>+2.7 %</td><td>+3.9 %</td></tr><tr><td rowspan="7">[25]</td><td>5 6</td><td></td><td>(2H, 2W)</td><td>73.8</td><td>143.6 57.5</td><td>88.1</td><td>6.2</td><td>8.5</td><td>59.8</td><td>231.2 56.4</td><td>215.8</td><td>+3.6 %</td><td>+4.8 %</td></tr><tr><td></td><td></td><td></td><td>68.0</td><td></td><td>74.1</td><td>5.4</td><td>6.9</td><td></td><td></td><td>176.3</td><td></td><td></td></tr><tr><td>7</td><td>L x</td><td>(H, W) (H/2, W/2)</td><td>68.9</td><td>119.3 46.8 46.3 123.2</td><td>72.9</td><td>5.7</td><td>7.3</td><td>54.9</td><td>55.9 209.7 45.1 197.6 45.3</td><td>178.1</td><td></td><td>+3.1 % +7.7 % +15.6 % +19.7 %</td></tr><tr><td>8 9</td><td></td><td>(2H, 2W)</td><td>68.7</td><td>122.4 46.5</td><td>73.8</td><td>5.6</td><td>7.1</td><td>56.7</td><td>210.5 45.2</td><td>177.1</td><td></td><td>+15.5 % +19.6 %</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>10 11</td><td>V V</td><td>(H, W) (H/2, W/2)</td><td>65.7 65.5</td><td>98.4 43.4 43.9</td><td>65.3 66.2</td><td>5.1 5.2</td><td>6.5 6.6</td><td>52.9</td><td>173.5 43.6</td><td>171.8</td><td></td><td>+7.9 % +18.1 %</td></tr><tr><td>12</td><td></td><td>(2H, 2W)</td><td>65.9</td><td>97.8 44.2 99.1</td><td>66.7</td><td>5.1</td><td>6.6</td><td>53. 52.7 170.2 43.4</td><td>177.4 43.1</td><td>169.4 170.8</td><td></td><td>+20.2 % +28.3 % +20.4 % +28.5 %</td></tr><tr><td rowspan="6">Steerer</td><td>13</td><td></td><td>(H, W)</td><td>74.3</td><td></td><td>86.9</td><td>5.8</td><td>8.5</td><td>63.7 309.8 54.3</td><td></td><td>238.3</td><td></td><td></td></tr><tr><td>14</td><td>x x</td><td>(H/2, W/2)</td><td>87.6</td><td>128.3 54.5 154.4 62.3</td><td>98.4</td><td>6.9</td><td>9.7</td><td>70.2</td><td>339.1 67.1</td><td>266.4</td><td></td><td></td></tr><tr><td>15</td><td></td><td>(2H, 2W)</td><td>85.2 148.9 64.7</td><td></td><td>99.5</td><td>6.4</td><td>9.1</td><td>74.3</td><td>354.8 65.7</td><td>260.9</td><td></td><td></td></tr><tr><td></td><td></td><td>(H, W)</td><td>72.5 116.352.7</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>16 17</td><td>V x</td><td>(H/2, W/2)</td><td>84.3 142.1 60.3</td><td></td><td>83.3 94.8</td><td>5.5 6.3</td><td>8.1 8.8</td><td>61.2 69.3</td><td>278.9 52.9 308.5 65.9</td><td>217.7 248.1</td><td>+3.4 % +7.3 %</td><td></td></tr><tr><td>18</td><td></td><td>(2H, 2W)</td><td></td><td>83.6 137.9 61.5</td><td>96.1</td><td>6.5</td><td>9.1</td><td></td><td>319.4 63.3</td><td>235.7</td><td>+3.7 %</td><td>+7.3 % +6.0 %</td></tr><tr><td rowspan="7">[8]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>71.7</td><td></td><td></td><td>+2.4 %</td><td></td></tr><tr><td>19</td><td></td><td>(H, W)</td><td>74.1</td><td>125.7 54.0</td><td>84.3</td><td>5.6</td><td>8.0</td><td>62.9</td><td>301.4 54.2</td><td>236.9</td><td></td><td>+1.2 % +2.8 %</td></tr><tr><td>20</td><td>x V</td><td>(H/2, W/2)</td><td>74.3</td><td>128.6 54.1</td><td>84.7</td><td>5.5</td><td>7.8</td><td>63.1</td><td>303.7 54.4</td><td>238.5</td><td></td><td>+15.5 % +14.2 %</td></tr><tr><td>21</td><td></td><td>(2H, 2W)</td><td>74.2</td><td>127.4 53.9</td><td>84.1</td><td>5.7</td><td>8.2</td><td>63.8</td><td>301.6 55.1</td><td>244.5</td><td></td><td>+14.1 % +12.2 %</td></tr><tr><td>22</td><td></td><td>(H, W)</td><td>71.5 109.7 51.3</td><td></td><td>81.7</td><td>5.3</td><td>7.5</td><td>59.8 271.3 52.7</td><td></td><td>213.4</td><td></td><td>+5.4 % +11.0 %</td></tr><tr><td>23</td><td></td><td>(H/2, W/2)</td><td>71.3</td><td>108.4 51.1</td><td>81.2</td><td>5.4</td><td>7.6</td><td>60.3</td><td>274.6 53.1</td><td>215.3</td><td>+18.6 % +21.4 %</td><td></td></tr><tr><td>24</td><td></td><td>(2H, 2W)</td><td></td><td>71.6 110.9 51.5</td><td>82.1</td><td>5.3</td><td>7.6</td><td>60.7</td><td>277.9 53.4</td><td>218.6</td><td>+18.1 % +19.4 %</td><td></td></tr><tr><td rowspan="6">CrowdFormer.</td><td>25</td><td></td><td>(H, W)</td><td>78.8 136.1 56.9</td><td></td><td>97.4</td><td>5.7</td><td>9.6</td><td>67.1</td><td>301.6 59.8</td><td>274.2</td><td></td><td></td></tr><tr><td>26</td><td>x x</td><td>(2H, 2W)</td><td>91.7</td><td>189.8 68.4 113.8</td><td></td><td>6.8</td><td>11.3</td><td>74.2</td><td>340.5 69.1</td><td>310.8</td><td></td><td></td></tr><tr><td>27</td><td></td><td>(H/2, W/2)</td><td>90.3</td><td>180.1 70.3 115.6</td><td></td><td>6.7</td><td>10.8</td><td>76.7</td><td>355.3 67.8</td><td>307.4</td><td>1</td><td></td></tr><tr><td>28 29</td><td>x V</td><td>(H, W) (H/2, W/2)</td><td>75.3 87.4 172.9 65.9</td><td>126.4 54.7</td><td>91.5</td><td>5.4 105.7</td><td>9.0 10.4</td><td>64.9</td><td>288.3 56.6</td></table>

## 3.2 Analyses of scale-invariance and error correction terms in crowd counting models

To investigate the impact of input resolution on crowd counting performance, we evaluate several models under three different input scales: the original resolution (H, W), an up-sampled resolution (2H, 2W), and a down-sampled resolution $( H / \tilde { 2 } , W / 2 )$ . Table 1 shows that most existing crowd counting models and loss functions are developed and evaluated solely under a fixed input size, typically $5 1 2 \times 5 1 2$ . However, we argue that an ideal AI model should exhibit scale-invariance—that is, it should maintain consistent counting performance regardless of input scale—mimicking the human visual system, which can perceive quantities consistently across different levels of zoom. Our experimental results confirm this hypothesis: current models, including CrowdDiff [25], Steerer [8], and CrowdFormer [42], show significant performance degradation when evaluated on either upscale or downscale versions of the input image, compared to the original resolution. For example, for the QNRF dataset, CrowdDiff increases MSE from 125.6 to 146.7 and 159.8 for the up-sampled resolution (2H, 2W) and the down-sampled resolution $( H / 2 , W / 2 )$ , respectively. Similarly, for the same dataset, Steerer increases MSE from 128.3 to 154.4 and 148.9 for the up-sampled resolution (2H, 2W) and the down-sampled resolution $( H / 2 , W / 2 )$ , respectively.

To further validate the efficacy of the proposed scale-invariance term, we conduct a comprehensive analysis across multiple crowd counting models under different input resolutions, as shown in Table 2. Specifically, we compare the baseline models (CrowdDiff [25], Steerer [8], CrowdFormer[42]) with their corresponding variants trained with our scale-invariance loss. Each model is evaluated at three input resolutions: the original resolution $( H , W )$ , a down-sampled version $( H / 2 , W / 2 )$ , and an up-sampled version (2H, 2W). As shown in Rows 1-3, Rows 13-15, and Rows 25-27 of Table 2, CrowdDiff [25], Steerer [8], and CrowdFormer [42] exhibit noticeable degradation in MAE and MSE when evaluated on inputs with doubled or halved spatial dimensions. After introducing our scale-invariance (SI) term into the training process, we observe significant improvements in MAE and MSE across different datasets (see Rows 7-9, Rows 19-21, and Rows 31-33). For example, the CrowdDiff model optimized with the SI loss function achieves highly consistent results across all resolutions (Rows 7-9) with minimal variance in both MAE and MSE across datasets. Similarly, for the Steerer [8] and CrowdFormer [42] models, the scale-invariance term also demonstrates stable performance improvements.

Table 3: Evaluation of the proposed Scale-Invariance and Scale-aware Correction terms added to different loss functions, tested at various input resolutions on five benchmark datasets using the Steerer [8] model. The results show how each term improves MAE and MSE across scales, highlighting the robustness and generalization of our method.

<table><tr><td>Loss</td><td>SIS</td><td>CI</td><td>nput Res.</td><td>QNRFMAE MSE</td><td>SHHAMAE MSE</td><td>SHHBMAE MSE</td><td>NWPUMAE MSE</td><td>JHU-CROWD++MAE   MSE</td></tr><tr><td rowspan=11>BL[21]</td><td rowspan=3>X</td><td rowspan=3>X</td><td rowspan=3>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=3>85.8 150.699.6198.498.2192.7</td><td rowspan=3>61.999.674.3114.573.7109.5</td><td>8.3 13.1</td><td>66.3 321.8</td><td>67.7   258.5</td></tr><tr><td rowspan=2>9.6 15.49.8 16.9</td><td>76.5 348.9</td><td>74.6   289.4</td></tr><tr><td>75.2 341.4</td><td>76.2   293.1</td></tr><tr><td rowspan=2>X</td><td rowspan=2></td><td rowspan=2>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=2>82.4 136.995.1 161.593.7 159.8</td><td rowspan=2>57.889.468.5104.569.9106.4</td><td>7.8 12.28.9 13.7</td><td>64.7 302.774.6 325.1</td><td>63.6   233.872.4   258.7</td></tr><tr><td>9.2 14.6</td><td>73.3 317.6</td><td>74.8   266.1</td></tr><tr><td rowspan=3></td><td rowspan=3>X</td><td rowspan=3>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=3>84.7 145.985.1 151.583.5143.8</td><td rowspan=3>57.892.458.194.559.996.4</td><td rowspan=3>7.8 11.27.9 11.78.1 12.1</td><td>64.9314.5</td><td>65.6   233.8</td></tr><tr><td>65.3317.7</td><td rowspan=2>66.4   248.765.8   236.1</td></tr><tr><td>65.1 321.6</td></tr><tr><td rowspan=3>V</td><td rowspan=3>V</td><td rowspan=3>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=3>80.7 132.481.1 133.781.2 134.1</td><td rowspan=3>56.386.656.687.456.687.0</td><td>6.2 10.3</td><td>62.6187.9</td><td rowspan=3>57.2   224.557.7   229.657.5   227.8</td></tr><tr><td rowspan=2>6.4 10.56.6 10.7</td><td>62.9192.2</td></tr><tr><td>63.2197.8</td></tr><tr><td rowspan=11>NoiseCC[33]</td><td rowspan=3>X</td><td rowspan=3>X</td><td rowspan=3>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=3>78.6154.889.2184.786.22176.7</td><td rowspan=3>59.196.971.3134.570.7128.5</td><td rowspan=3>6.4 9.17.3 10.97.1 9.9</td><td>69.2330.7</td><td rowspan=2>56.4   253.868.3   297.6</td></tr><tr><td>83.5369.1</td></tr><tr><td>84.3 378.4</td><td>66.5   280.7</td></tr><tr><td rowspan=3>X</td><td rowspan=3></td><td rowspan=3>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=3>74.7 135.185.1 167.586.4 169.5</td><td rowspan=3>57.9 90.468.8124.667.5121.8</td><td rowspan=3>6.2 8.86.9 9.46.8 9.3</td><td>67.3 318.1</td><td rowspan=2>54.7   238.365.3   279.1</td></tr><tr><td>78.4352.6</td></tr><tr><td>77.4 347.5</td><td>64.1   265.8</td></tr><tr><td rowspan=2></td><td rowspan=2>X</td><td rowspan=2>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=2>76.3 150.777.2 155.476.8153.1</td><td rowspan=2>57.594.258.194.957.393.8</td><td rowspan=2>6.2 8.86.4 9.16.3 8.9</td><td>67.7 321.467.9323.7</td><td rowspan=2>55.3   242.955.9   245.456.2   249.6</td></tr><tr><td>68.1 323.9</td></tr><tr><td rowspan=3>V</td><td rowspan=3></td><td rowspan=3>(H,W)(H/2,W/2)(2H,2W)</td><td rowspan=3>73.1 128.873.4 130.573.8 131.4</td><td rowspan=3>55.384.455.684.955.785.1</td><td rowspan=3>5.9 8.56.1 8.76.2 8.7</td><td>65.2 305.7</td><td rowspan=3>53.2   224.653.9   228.154.6   223.5</td></tr><tr><td>65.7 308.4</td></tr><tr><td>65.4 306.2</td></tr><tr><td colspan=2></td><td colspan=7>BL = Bayesian loss    SI = Scale-Invariance    SC =Scale-awareCorrection</td></tr></table>

Table 4: Comparison of MAE and MSE (the lower the better) between our proposed Scale-invariant Correction Loss (SCL) in our method SLICE against the Scale-Aware Loss (SAL) from [9] across various input resolutions on five benchmark datasets.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Input Resolution</td><td colspan="2">QNRF</td><td colspan="2">SHHA</td><td colspan="2">SHHB</td><td colspan="2">NWPU</td><td colspan="2">JHU-CROWD++</td></tr><tr><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td><td>MAE</td><td>MSE</td></tr><tr><td rowspan="3">Scale-Aware Loss (SAL) [9]</td><td>(H, W)</td><td>73.9</td><td>121.7</td><td>52.1</td><td>76.6</td><td>6.1</td><td>9.7</td><td>70.0</td><td>211.4</td><td>53.6</td><td>201.5</td></tr><tr><td>(2H, 2W)</td><td>83.8</td><td>146.7</td><td>59.2</td><td>89.3</td><td>6.7</td><td>10.2</td><td>80.1</td><td>255.4</td><td>58.3</td><td>221.9</td></tr><tr><td>(H/2, W/2)</td><td>84.4</td><td>159.8</td><td>58.3</td><td>86.1</td><td>6.7</td><td>10.4</td><td>79.5</td><td>245.1</td><td>57.6</td><td>218.7</td></tr><tr><td rowspan="2">Scale-invariant Correction Loss</td><td>(H, W)</td><td>71.5</td><td>109.7</td><td>51.3</td><td>71.7</td><td>5.3</td><td>7.5</td><td>59.8</td><td>181.3</td><td>52.7</td><td>190.4</td></tr><tr><td>(2H, 2W)</td><td>71.3</td><td>108.4</td><td>51.1</td><td>71.2</td><td>5.4</td><td>7.6</td><td>60.3</td><td>185.4</td><td>52.6</td><td>189.6</td></tr><tr><td>(SCL)</td><td>(H/2, W/2)</td><td>71.6</td><td>110.9</td><td>51.5</td><td>72.1</td><td>5.3</td><td>7.6</td><td>60.7</td><td>189.7</td><td>52.8</td><td>191.1</td></tr></table>

In real-world scenarios, most training datasets contain annotation errors in head locations. To address this inherent annotation noise, we propose an error correction term in addition to the SI term. For the CrowdDiff method [25], comparing Rows 4–6 to Rows 1–3 reveals substantial improvements in both MAE and MSE across various datasets and resolutions when the Scale-aware Correction (SC) term is applied. Similarly, Rows 16–18 show significant performance gains for the Steerer method [8] under the same conditions. The CrowdFormer model [42] also shows comparable improvements when the SC term is incorporated.

Further accuracy enhancements can be achieved by combining both the SI and SC terms. For the CrowdDiff model, individual application of the SI and SC terms yields a 3.1% improvement in MAE (see Rows 4 and 7). However, when both terms are jointly optimized, the MAE improvement increases to 7.9% (see Row 10). The gains are even more pronounced in terms of MSE, where joint integration leads to an 18.1% improvement compared to the individual contributions (Rows 4 and 7 vs. Row 10). Similar trends are observed for the Steerer and CrowdFormer models, with consistent MAE and MSE improvements across different datasets and resolutions when both terms are integrated.

These findings strongly support our hypothesis that explicitly incorporating scale consistency and error correction during training significantly enhances the robustness of crowd counting models. By aligning predictions across varying resolutions, the models become less sensitive to changes in input size—an essential characteristic for real-world deployment, where image resolutions can be highly variable. Furthermore, the experiments confirm that SLICE is model-agnostic and can be seamlessly integrated into existing crowd counting frameworks without introducing any additional inference-time computational overhead.

## 3.3 Parameter setup for the annotation variance $\beta _ { s }$

As suggested in [9], given an initial $\beta _ { s } ,$ subsequent values can be computed recursively using $\beta _ { s + 1 } = \beta _ { s } / 2 ,$ , based on the pooling operation that halves the feature map size and thus effectively reduces the head size in the feature space. To better understand the influence of $\beta _ { s }$ on model performance, we treat $\beta _ { 1 }$ as a tunable hyperparameter. In Table 2, CrowdDiff [25] achieves the lowest MAE and MSE, making it the baseline for evaluating the effect of $\beta _ { 1 }$ . Our supplement contains the results of the ablation study on $\beta _ { 1 } . \; \mathbf { A s } \; \beta _ { 1 }$ increases from 2 to 10, both the MAE and MSE metrics decrease, reaching their minimum at $\beta _ { 1 } = 8$ in all data sets (see Table 1 in the supplement). This suggests that $\beta _ { 1 } = 8$ yields optimal performance. However, further increases beyond 8 result in rising MAE and MSE values, indicating that excessively large $\beta _ { 1 }$ values may degrade accuracy.

## 3.4 Impact of Scale-Invariance Term on Different Loss Functions.

To evaluate the generalization of the proposed Scale-Invariance (SI) and Scale-aware Correction (SC) terms, we integrate them into two widely used loss functions: Bayesian loss [21] and NoiseCC loss [33], and assess their performance across multiple input resolutions and benchmark datasets using the Steerer [8] model. As shown in Table $^ { 3 , }$ adding the SI term consistently improves MAE and MSE compared to the original losses across different scales. In particular, incorporating both SI and SC into the Bayesian loss significantly boosts accuracy on both downsampled and upsampled inputs, showing strong robustness to scale variation. Similarly, for NoiseCC, the SI and SC terms reduce the performance drop typically seen at non-original resolutions. These results confirm the effectiveness and generalization of our scale-aware design across different loss functions in crowd counting.

## 3.5 Ablation study on annotation-error loss functions

In [9], a Gaussian Mixture Model (GMM) is employed to model annotation noise, leading to the development of a scale-aware loss function for crowd counting. In contrast, SLICE uses a scaleinvariant correction loss that enhances crowd counting performance without relying on GMM.

Let N denote the estimated number of heads in the original image I, and $N _ { s }$ represent the estimated count in the downscaled version of $\mathcal { I }$ at scale $s .$ The fundamental distinction between the scaleaware loss (SAL) function in [9] and SLICE lies in their respective constraints: the former enforces $\begin{array} { r } { N = \sum _ { s = 1 } ^ { S } w _ { s } N _ { s } } \end{array}$ , where $w _ { s }$ are weights satisfying $\textstyle \sum _ { s = 1 } ^ { S } { \stackrel { \rightharpoonup } { w _ { s } } } = 1$ , whereas SLICE requires $N = N _ { s }$ for all s. Table 4 presents a comparative analysis of our proposed **Scale-invariant Correction Loss (SCL)** against the **Scale-Aware Loss (SAL)** from [9] across various input resolutions on five benchmark datasets. The evaluation metrics include Mean Absolute Error (MAE) and Mean Squared Error (MSE), with lower values indicating superior counting accuracy. SLICE consistently achieves the lowest MAE at the original resolution (H, W) and significantly reduces errors across other resolutions. These findings underscore the limitations of existing methods like SAL in handling scale variations, while SLICE effectively addresses this challenge.

## 4 Conclusion

We propose ScaLe-aware Invariance and Correcting Errors (SLICE) for robust crowd counting, a novel scale-invariant loss function that addresses the challenge of scale variation without needing fixed input resolutions or multiple models. SLICE uses a scale-consistency term, enabling networks to learn robust, scale-adaptive representations. This loss integrates seamlessly with various architectures and existing objectives, consistently improving performance on standard benchmarks. Extensive experiments across diverse datasets confirm that SLICE mitigates scale-induced performance drops with minimal computational overhead. These results underscore the value of scale-invariant training for enhancing generalization and robustness, paving the way for future advances in scale-adaptive dense prediction.

**Limitations** SLICE improves scale robustness without adding inference-time overhead, but it requires multi-scale predictions during training and therefore increases training cost. Its performance also depends on scale-related hyperparameters, such as the annotation noise variance and Gaussian kernel variance, which may require tuning under extreme perspective changes or very small head sizes. Moreover, our experiments focus on image-based crowd counting; extending the framework to video, generic object counting, and multimodal settings is left for future work.

**Future works** include exploring automatic parameter selection for α and $\beta _ { s }$ through data-driven learning. A truly scale-invariant crowd counting framework will be agostic to the backbone architecture $( \mathbf { e . g . }$ , via transformer or diffusion models). It is also worth investigating the extension of this work from crowd counting to automatic counting of generic objects (e.g., fruits and vehicles) and from still image to video-based dynamic counting (e.g., cell growth rate and traffic pattern estimation).

## Acknowledgments and Disclosure of Funding

Kuan-Chuan Peng was exclusively supported by MERL. We thank Xin Li and Ming-Ching Chang for their collaboration. The other authors gratefully acknowledge the assistance provided by the Advanced Technology Diversified Integration Development Project for Unmanned Vehicles at NCSIST.

## References

[1] Deepak Babu Sam, Abhinav Agarwalla, Jimmy Joseph, Vishwanath A Sindagi, R Venkatesh Babu, and Vishal M Patel. Completely self-supervised crowd counting via distribution matching. In European Conference on Computer Vision, pages 186–204. Springer, 2022.

[2] Xinkun Cao, Zhipeng Wang, Yanyun Zhao, and Fei Su. Scale aggregation network for accurate and efficient crowd counting. In Proceedings of the European conference on computer vision (ECCV), pages 734–750, 2018.

[3] Jian Cheng, Haipeng Xiong, Zhiguo Cao, and Hao Lu. Decoupled two-stage crowd counting and beyond. IEEE Transactions on Image Processing, 30:2862–2875, 2021.

[4] Jing-an Cheng, Wenzhe Zhai, Qilei Li, and Mingliang Gao. Crowd counting via lightweight neural networks: a literature review. Measurement Science and Technology, 36(7):072001, jul 2025.

[5] Zhi-Qi Cheng, Qi Dai, Hong Li, Jingkuan Song, Xiao Wu, and Alexander G Hauptmann. Rethinking spatial invariance of convolutional networks for object counting. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 19638–19648, 2022.

[6] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A largescale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pages 248–255. Ieee, 2009.

[7] Junyu Gao, Qi Wang, and Yuan Yuan. Scar: Spatial-/channel-wise attention regression networks for crowd counting. Neurocomputing, 363:1–8, 2019.

[8] Tao Han, Lei Bai, Lingbo Liu, and Wanli Ouyang. Steerer: Resolving scale variations for counting and localization via selective inheritance learning. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 21848–21859, 2023.

[9] Yi-Kuan Hsieh, Jun-Wei Hsieh, Xin Li, Yu-Ming Zhang, Yu-Chee Tseng, and Ming-Ching Chang. Scale-aware crowd counting network with annotation error modeling. IEEE Transactions on Image Processing, 34:2750–2764, 2025.

[10] Siyu Huang, Xi Li, Zhi-Qi Cheng, Zhongfei Zhang, and Alexander Hauptmann. Stacked pooling: Improving crowd counting by boosting scale invariance. arXiv preprint arXiv:1808.07456, 2018.

[11] Siyu Huang, Xi Li, Zhongfei Zhang, Fei Wu, Shenghua Gao, Rongrong Ji, and Junwei Han. Body structure aware deep crowd counting. IEEE Transactions on Image Processing, 27(3):1049–1059, 2017.

[12] Haroon Idrees, Imran Saleemi, Cody Seibert, and Mubarak Shah. Multi-source multi-scale counting in extremely dense crowd images. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 2547–2554, 2013.

[13] Haroon Idrees, Muhmmad Tayyab, Kishan Athrey, Dong Zhang, Somaya Al-Maadeed, Nasir Rajpoot, and Mubarak Shah. Composition loss for counting, density map estimation and localization in dense crowds. In Proceedings of the European Conference on Computer Vision (ECCV), pages 532–546, 2018.

[14] Muhammad Asif Khan, Hamid Menouar, and Ridha Hamila. Lcdnet: a lightweight crowd density estimation model for real-time video surveillance. Journal of Real-Time Image Processing, 20(2):29, 2023.

[15] Muhammad Asif Khan, Hamid Menouar, and Ridha Hamila. Revisiting crowd counting: State-of-the-art, trends, and future perspectives. Image and Vision Computing, 129:104597, 2023.

[16] Victor Lempitsky and Andrew Zisserman. Learning to count objects in images. Advances in neural information processing systems, 23:1324–1332, 2010.

[17] Yuhong Li, Xiaofan Zhang, and Deming Chen. Csrnet: Dilated convolutional neural networks for understanding the highly congested scenes. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 1091–1100, 2018.

[18] Wei Lin, Chenyang Zhao, and Antoni B. Chan. Point-to-region loss for semi-supervised pointbased crowd counting. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 29363–29373, June 2025.

[19] Weizhe Liu, Nikita Durasov, and Pascal Fua. Leveraging self-supervision for cross-domain crowd counting. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5341–5352, 2022.

[20] Xialei Liu, Joost Van De Weijer, and Andrew D Bagdanov. Leveraging unlabeled data for crowd counting by learning to rank. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 7661–7669, 2018.

[21] Zhiheng Ma, Xing Wei, Xiaopeng Hong, and Yihong Gong. Bayesian loss for crowd count estimation with point supervision. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 6142–6151, 2019.

[22] Baoyang Mu, Feng Shao, Zhengxuan Xie, Hangwei Chen, Zhongjie Zhu, and Qiuping Jiang. Misf-net: Modality-invariant and -specific fusion network for rgb-t crowd counting. IEEE Transactions on Multimedia, 27:2593–2607, 2025.

[23] Baoyang Mu, Feng Shao, Zhengxuan Xie, Long Xu, and Qiuping Jiang. Rgbt-booster: Detailboosted fusion network for rgb-thermal crowd counting with local contrastive learning. IEEE Internet of Things Journal, 12(11):18331–18349, 2025.

[24] Akshita Patwal, Manoj Diwakar, Vikas Tripathi, and Prabhishek Singh. Crowd counting analysis using deep learning: A critical review. Procedia Computer Science, 218:2448–2458, 2023.

[25] Yasiru Ranasinghe, Nithin Gopalakrishnan Nair, Wele Gedara Chaminda Bandara, and Vishal M Patel. Crowddiff: Multi-hypothesis crowd density estimation using diffusion models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12809–12819, 2024.

[26] Viresh Ranjan, Boyu Wang, Mubarak Shah, and Minh Hoai. Uncertainty estimation and sample selection for crowd counting. In Proceedings of the Asian Conference on Computer Vision, 2020.

[27] Avinash Rohra, Baoqun Yin, Hazrat Bilal, Aakash Kumar, Munawar Ali, and Yang Li. Msffnet: multi-scale feature fusion network with semantic optimization for crowd counting. Pattern Analysis and Applications, 28(1):21, 2025.

[28] David Ryan, Simon Denman, Sridha Sridharan, and Clinton Fookes. Scene invariant crowd counting. In 2011 International Conference on Digital Image Computing: Techniques and Applications, pages 237–242. IEEE, 2011.

[29] Zan Shen, Yi Xu, Bingbing Ni, Minsi Wang, Jianguo Hu, and Xiaokang Yang. Crowd counting via adversarial cross-scale consistency pursuit. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 5245–5254, 2018.

[30] Vishwanath A. Sindagi and Vishal M. Patel. Generating high-quality crowd density maps using contextual pyramid cnns. In Proceedings of the IEEE International Conference on Computer Vision (ICCV), Oct 2017.

[31] Vishwanath A Sindagi, Rajeev Yasarla, and Vishal M Patel. Pushing the frontiers of unconstrained crowd counting: New dataset and benchmark method. In Proceedings of the IEEE International Conference on Computer Vision, pages 1221–1231, 2019.

[32] Jia Wan and Antoni Chan. Adaptive density map generation for crowd counting. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 1130–1139, 2019.

[33] Jia Wan and Antoni Chan. Modeling noisy annotations for crowd counting. Advances in Neural Information Processing Systems, 33:3386–3396, 2020.

[34] Boyu Wang, Huidong Liu, Dimitris Samaras, and Minh Hoai. Distribution matching for crowd counting. arXiv preprint arXiv:2009.13077, 2020.

[35] Mingjie Wang, Hao Cai, Yong Dai, and Minglun Gong. Dynamic mixture of counter network for location-agnostic crowd counting. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pages 167–177, 2023.

[36] Mingjie Wang, Hao Cai, Jun Zhou, and Minglun Gong. Interlayer and intralayer scale aggregation for scale-invariant crowd counting. Neurocomputing, 441:128–137, 2021.

[37] Qi Wang, Junyu Gao, Wei Lin, and Xuelong Li. Nwpu-crowd: A large-scale benchmark for crowd counting. IEEE transactions on Pattern Analysis and Machine Intelligence, 43(6):2141–2149, 2021.

[38] Rui Wang, Yixue Hao, Long Hu, Jincai Chen, Min Chen, and Di Wu. Self-supervised learning with data-efficient supervised fine-tuning for crowd counting. IEEE Transactions on Multimedia, 25:1538–1546, 2023.

[39] Zhen Wang, Yuelei Li, Jia Wan, and Nuno Vasconcelos. Diffusion-based data augmentation for object counting problems. In ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1–5. IEEE, 2025.

[40] Chenfeng Xu, Dingkang Liang, Yongchao Xu, Song Bai, Wei Zhan, Xiang Bai, and Masayoshi Tomizuka. Autoscale: Learning to scale for crowd counting. International Journal of Computer Vision, 130(2):405–434, 2022.

[41] Maochen Yang, Zekun Li, Jian Zhang, Lei Qi, and Yinghuan Shi. Taste more, taste better: Diverse data and strong model boost semi-supervised crowd counting. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 24440–24451, June 2025.

[42] Shaopeng Yang, Weiyu Guo, and Yuheng Ren. Crowdformer: An overlap patching vision transformer for top-down crowd counting. In IJCAI, volume 1, page 2, 2022.

[43] Yingying Zhang, Desen Zhou, Siqin Chen, Shenghua Gao, and Yi Ma. Single-image crowd counting via multi-column convolutional neural network. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 589–597, 2016.

## A Related work on crowd counting

**Crowd counting, scale robustness, and generative modeling.** Crowd counting aims to estimate the number of people in an image or video, and has broad applications in urban planning, public safety, traffic monitoring, and event management [15, 24, 4]. Early approaches mainly relied on detection- or regression-based pipelines, while recent methods commonly formulate crowd counting as density map estimation using deep neural networks [26, 34]. Despite substantial progress, crowd counting remains challenging because of severe occlusion, large perspective-induced scale variations, complex backgrounds, and non-uniform crowd distributions [14]. Recent surveys further indicate that modern crowd counting models increasingly need to balance accuracy with computational efficiency, especially for real-time or edge-device deployment [4].

Scale variation is one of the central difficulties in crowd counting. To address this issue, [10] introduced multi-kernel and stacked pooling operations to improve scale robustness without adding extra parameters, while [7] proposed a single-column architecture with inter-layer and intra-layer scale aggregation to extract scale-invariant features. Scene-invariant counting has also been studied from the perspective of camera calibration and local features to improve transferability across environments [28]. Beyond feature aggregation, [29] proposed Adversarial Cross-Scale Consistency Pursuit (ACSCP), which combines adversarial learning with a cross-scale consistency constraint so that the count estimated from local patches remains coherent with the count estimated from their larger region. More recently, MSFFNet uses grouped VGG features, contrast-based multi-scale fusion, and semantic optimization to enhance head localization while suppressing background noise [27]. These methods show that scale robustness is not only a matter of using larger receptive fields, but also requires consistent feature fusion and reliable density-map supervision across scales.

Diffusion and generative models have recently been explored for crowd counting and data augmentation. CrowdDiff adopts conditional diffusion to predict density maps and alleviate limitations of conventional regression-based methods [25]. Diffusion-based augmentation has also been used to synthesize crowd images for improving model robustness [39]. In semi-supervised crowd counting, [41] further showed that generic augmentations such as Mixup may damage the spatial structure of crowd scenes and distort density maps. To better exploit unlabeled data, they proposed Taste More Taste Better (TMTB), which performs background inpainting augmentation while preserving foreground crowd regions, and combines a Visual State Space Model backbone with an anti-noise classification head to provide more robust supervision [41]. These works suggest that generative models are useful for crowd counting only when the spatial correspondence between images, point annotations, and density maps is carefully preserved.

**Multi-modal crowd counting.** RGB-only crowd counting often suffers under low illumination, heavy occlusion, and cluttered backgrounds. To improve robustness in such unconstrained scenarios, recent studies have explored RGB-D and RGB-T crowd counting, where depth or thermal images provide complementary spatial or radiation cues. For RGB-T crowd counting, MISF-Net decomposes RGB and thermal features into modality-invariant and modality-specific components through similarity and difference supervision, and further uses reconstruction supervision to avoid biased feature decomposition [22]. It also introduces a modality-invariant fusion module with different receptive fields to better adapt to pedestrian head-size variations [22]. RGBT-Booster focuses on another limitation of RGB-T counting: insufficient extraction of low-level head details and incomplete reduction of modality gaps. It introduces detail auxiliary branches for RGB and thermal streams, an enhanced detail fusion module, and local contrastive learning to bridge modality differences at local feature locations [23]. These RGB-T methods demonstrate that multi-modal crowd counting requires more than direct feature concatenation; effective fusion should consider both modality complementarity and modality discrepancy.

Table 5: Detailed parameters used for training on the six datasets were fixed and kept consistent across different based models.

| Dataset | learning rate | batch size | crop size |
| --- | --- | --- | --- |
| UCF-QRNF | 1e-5 | 12 | 512 × 512 |
| UCF CC 50 | 1e-5 | 12 | 512 × 512 |
| NWPU | 1e-5 | 12 | 512 × 512 |
| ShanghaiTech A | 1e-4 | 12 | 512 × 512 |
| ShanghaiTech B | 1e-4 | 12 | 512 × 512 |
| JHU | 1e-4 | 12 | 512 × 512 |

**Semi-supervised and point-based crowd counting.** Because dense crowd images require hundreds or thousands of point annotations, reducing annotation cost has become an important research direction. Learning-to-rank methods exploit unlabeled images by using relative count constraints between image crops and full images [20]. Recent semi-supervised methods often rely on teacher-student learning and pseudo labels, but pseudo-label quality remains a key bottleneck. For density-based semi-supervised counting, [41] improves unlabeled-data utilization through inpainting augmentation and anti-noise classification. For point-based crowd counting, [18] observed that directly applying point-to-point supervision to pseudo labels is ill-posed because pseudo-label confidence is not properly propagated to background pixels. They therefore proposed a Point-to-Region (P2R) loss, where each pseudo point supervises a local region rather than a single pixel, allowing foreground and nearby background pixels to share a more reliable confidence assignment [18]. This line of work indicates that semi-supervised crowd counting depends not only on generating pseudo labels, but also on designing supervision schemes that prevent local over-activation and background misclassification.

**Annotation deviation and loss function.** Crowd-counting datasets typically use point-wise or dotted annotations to mark each person in an image. Unlike bounding boxes, point annotations do not provide explicit size information, which makes it difficult to define the spatial extent of each person and to measure annotation deviation. To address this problem, [43] estimates head size by computing the average distance from each head point to its three nearest neighbors and using it to determine the Gaussian kernel width. The impact of body structure on counting accuracy was further studied in [11]. Locally connected Gaussian kernels were introduced in [5] to relax strict pixel-level invariance, and a decoupled two-stage framework was proposed in [3] to alleviate annotation-related issues. DM-Count formulates density-map supervision as distribution matching and uses Optimal Transport to measure the discrepancy between predicted and ground-truth density maps [34]. Location-agnostic crowd counting has also been explored to reduce the dependence on exact point locations [35]. More recently, a scale-aware loss was proposed to explicitly model annotation errors and generate finer density maps under scale variations [9]. Together with recent semi-supervised losses such as P2R [18], these studies show that loss design is crucial for handling the inherent uncertainty of point-level crowd annotations.

## B Experimental setting

## Overview

In this appendix, we provide additional ablation studies and experiments to complement the main paper. § C presents the ablation study on initial Gaussian variance. § D describes the ablation study on our scale-invariance term. $\S$ E evaluates the generalization of the scale invariance term integrated into SAL.

Table 6: Ablation study on the effects of the Gaussian annotation variance $\beta _ { 1 }$ on MAE and MSE metrics using the CrowdDiff [25] method on various datasets with the same 512×512 input resolution. The best result is highlighted in red, and the second-best is in blue.

| Datasets | β<sub>1</sub> | 2 4 6 8 10 12 14 |
| --- | --- | --- |
| QNRF | MAE MSE | 71.3 69.4 67.7 65.7 67.1 68.4 70.3114.6 109.3 104.1 98.4 102.2 106.8 111.6 |
| SHHA | MAE MSE | 46.6 45.2 44.7 43.4 44.5 45.9 46.869.9 68.5 67.2 65.3 66.9 68.9 70.4 |
| SHHB | MAE MSE | 5.7 5.6 5.3 5.1 5.2 5.4 5.47.3 7.0 6.9 6.5 6.6 6.8 6.9 |
| NWPU | MAE MSE | 57.9 56.8 54.5 52.9 54.1 54.9 55.7207.2 196.8 183.3 173.5 181.7 184.4 191.6 |
| JHU-CROWD++ | MAE MSE | 48.3 47.5 46.2 43.6 45.8 46.5 47.9202.8 196.6 187.1 171.8 178.7 189.2 198.9 |

Table 7: Evaluation of alternative scale-invariance by comparing full-image counting with Non-overlapping Patches and Overlapping Patches strategies, with and without our proposed loss, under different resolutions across five benchmark datasets.

| Method | Input Resolution | QNRF MAE MSE | SHHA MAE MSE | SHHB MAE MSE | NWPU MAE MSE | JHU-CROWD++ MAE MSE |
| --- | --- | --- | --- | --- | --- | --- |
| Full image | (H,W)(H/2,W/2)(2H,2W) | 71.5 109.771.3 108.471.6 110.9 | 51.3 81.751.1 81.251.5 82.1 | 5.3 7.55.4 7.65.3 7.6 | 59.8 271.360.3 274.660.7 277.9 | 52.7 213.453.1 215.353.4 218.6 |
| Non-overlapping Patches | (H,W)(H/2,W/2)(2H,2W) | 76.3 128.389.6 147.490.4 151.8 | 56.5 93.966.3 108.465.7 107.1 | 5.8 8.56.9 9.76.7 9.4 | 67.7 309.878.2 339.181.5 345.1 | 57.3 248.376.3 281.675.6 278.7 |
| Non-overlapping Patches + Ours | (H,W)(H/2,W/2)(2H,2W) | 74.1 115.774.3 118.674.2 117.4 | 54.0 84.354.1 84.753.9 84.1 | 5.6 8.05.5 7.85.7 8.2 | 62.9 281.463.1 293.763.8 296.6 | 54.2 229.954.4 231.554.5 232.1 |
| Overlapping Patches | (H,W)(H/2,W/2)(2H,2W) | 83.6 144.199.3 165.698.4 162.7 | 59.9 102.469.5 114.871.3 121.5 | 6.3 9.07.8 11.77.2 10.8 | 73.3 324.185.1 350.487.2 358.7 | 68.7 264.880.3 299.381.5 305.7 |
| Overlapping Patches + Ours | (H,W)(H/2,W/2)(2H,2W) | 78.6 125.179.1 131.578.5 134.8 | 57.9 92.458.8 94.659.1 95.4 | 6.2 8.86.3 9.06.3 9.0 | 68.3 308.168.5 311.669.8 313.7 | 64.7 248.365.1 253.465.3 254.7 |

## C Ablation Study on Initial Gaussian Variance

To validate our choice of setting $\beta _ { 1 } = 8$ in the main method, we conduct an ablation study using the CrowdDiff framework [25], as summarized in Table 6. Following the formulation in [9], the Gaussian variances $\beta _ { s }$ at each scales is derived recursively $\beta _ { s + 1 } = \beta _ { s } \bar { / 2 }$ . We vary $\beta _ { 1 }$ from 2 to 14 while keeping all other settings fixed, and report the resulting MAE and MSE on five benchmark datasets.

Results in Table 6 show that increasing $\beta _ { 1 }$ from 2 to 8 consistently improves performance, achieving the lowest MAE and MSE when $\beta _ { 1 } \; = \; 8$ across all datasets. Further increasing $\beta _ { 1 }$ degrades performance, likely due to over-smoothing from excessively wide Gaussian kernels. These findings validate the choice of $\beta _ { 1 } = 8$ for accurate density estimation in our main experiments.

## D Ablation study on the scale-invariance term

To further assess the effectiveness of our loss under scale transformations, we design an alternative evaluation protocol that tests scale-invariance via partial image views. Specifically, we compare the predicted count from a full image with counts aggregated from two patch-based inference strategies:

• Non-overlapping Patches: the image is split into two disjoint regions (e.g., two $( H , W / 2 )$ patches).

• Overlapping Patches: the image is split into two partially overlapping regions (e.g., two (H, 2W/3) patches), and the overlapping area is adjusted to avoid double-counting.

In both cases, the sum of patch-level predictions should match the full-image count.

Table 8: Generalization evaluation of the Scale-Invariance term integrated into SCALE-AWARE LOSS (SAL). Color values mark the best results across different input resolutions.

| Loss SI Input Res. | QNRF SHHA MAE MSE MAE MSE | SH MAE | HB MSE | NWPU JHU-C MAE MSE MAE | ROWD++ MSE |
| --- | --- | --- | --- | --- | --- |
| (H, W) | 73.9 121.7 52.1 76.6 | 6.1 | 9.7 | 70.0 211.4 53.6 | 201.5 |
| ✕ (H/2, W/2) | 84.4 159.8 58.3 86.1 | 6.7 | 10.4 | 79.5 245.1 57.6 | 218.7 |
| (2H, 2W) | 83.8 146.7 59.2 89.3 | 6.7 | 10.2 | 80.1 255.4 58.3 | 221.9 |
| SAL |  |  |  |  |  |
| (H, W) | 72.3 114.7 51.5 75.4 | 5.7 | 8.8 | 68.5 204.3 52.9 | 196.4 |
| [9] ✓ (H/2,W/2) | 72.7 118.3 51.6 75.9 | 5.6 | 8.6 | 69.3 207.6 53.1 | 198.3 |
| (2H,2W) | 72.6 117.6 51.5 75.6 | 5.9 | 8.9 | 69.1 206.5 53.0 | 197.6 |

SI = Scale-Invariance

Table 7 shows that models trained without our loss suffer notable accuracy drops, especially with resolution changes and patch-based inference. This inconsistency is due to duplicated or missed heads near patch boundaries, particularly in dense scenes like NWPU. Sparse datasets like SHHB are less affected. In contrast, models trained with our proposed loss demonstrate strong robustness across all settings. Even under aggressive cropping and scaling, the prediction errors remain stable, and accuracy is preserved. This validates the ability of our loss to regularize the model toward scale-consistent behavior and handle local-region inconsistencies during inference.

**Clarification:** In the Non-overlapping Patches setting, two disjoint regions are used to estimate local counts, which are then summed. In the Overlapping Patches setting, two partially overlapping regions are used, and their predictions are summed and adjusted by subtracting the predicted count in the overlapping area. This approximates a more realistic multi-view aggregation process but still introduces potential redundancy or loss, which our method helps mitigate.

## E Evaluating the Generalization of the Scale-Invariance Term Integrated into SAL

To assess the generalizability of our proposed Scale-Invariance term $( \mathcal { L } _ { \mathrm { S I } } )$ , we integrate it into the SCALE-AWARE LOSS (SAL) framework [9]. As shown in Table 8, at the original resolution (H, W), the SAL loss achieves relatively low MAE since it matches the training scale. However, without the inclusion of our $\mathcal { L } _ { \mathrm { S I } } ,   \mathrm { S A L }$ struggles to maintain performance at other resolutions such as (2H, 2W) and $( H / 2 , W / 2 )$ , showing its limitation in handling scale variation.

When combined with our $\mathcal { L } _ { \mathrm { S I } } , \mathrm { M A E }$ significantly improves across these resolutions, proving that our method boosts robustness to resolution changes. This confirms that our approach generalizes well and maintains consistent performance across scales without retraining for each resolution.

## NeurIPS Paper Checklist

The checklist is designed to encourage best practices for responsible machine learning research, addressing issues of reproducibility, transparency, research ethics, and societal impact. Do not remove the checklist: **The papers not including the checklist will be desk rejected.** The checklist should follow the references and follow the (optional) supplemental material. The checklist does NOT count towards the page limit.

Please read the checklist guidelines carefully for information on how to answer these questions. For each question in the checklist:

• You should answer [Yes], [No], or [N/A].

• [N/A] means either that the question is Not Applicable for that particular paper or the relevant information is Not Available.

• Please provide a short (1–2 sentence) justification right after your answer (even for [N/A]).

**The checklist answers are an integral part of your paper submission.** They are visible to the reviewers, area chairs, senior area chairs, and ethics reviewers. You will also be asked to include it (after eventual revisions) with the final version of your paper, and its final version will be published with the paper.

The reviewers of your paper will be asked to use the checklist as one of the factors in their evaluation. While [Yes] is generally preferable to [No], it is perfectly acceptable to answer [No] provided a proper justification is given (e.g., error bars are not reported because it would be too computationally expensive” or “we were unable to find the license for the dataset we used”). In general, answering [No] or [N/A] is not grounds for rejection. While the questions are phrased in a binary way, we acknowledge that the true answer is often more nuanced, so please just use your best judgment and write a justification to elaborate. All supporting evidence can appear either in the main paper or the supplemental material, provided in appendix. If you answer [Yes] to a question, in the justification please point to the section(s) where related material for the question can be found.

IMPORTANT, please:

• **Delete this instruction block, but keep the section heading “NeurIPS Paper Checklist"**,

• **Keep the checklist subsection headings, questions/answers and guidelines below.**

• **Do not modify the questions and only use the provided macros for your answers**.

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: Please see abstract and introduction.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: Please see limitations.

## Guidelines:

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

Justification: [N/A]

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

Justification: Please see methodology and experiments.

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

Justification: [N/A]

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

Justification: Please see section 3.1, 3.2, 3.3, 3.4 and appendix.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [No]

Justification: We use the common result report on ImageNet, COCO datasets and ADE20K datasets, which does not include error bars.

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

Justification: Please see experiments.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification: Our paper did not deviate from the NeurIPS Code of Ethics

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [N/A]

Justification: There is no societal impact of the work performed.

Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: The paper poses no such risks.

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: Please see experiments.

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

Justification: The paper does not release new assets.

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing nor research with human subjects. Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: LLM has little to do with our research.

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.