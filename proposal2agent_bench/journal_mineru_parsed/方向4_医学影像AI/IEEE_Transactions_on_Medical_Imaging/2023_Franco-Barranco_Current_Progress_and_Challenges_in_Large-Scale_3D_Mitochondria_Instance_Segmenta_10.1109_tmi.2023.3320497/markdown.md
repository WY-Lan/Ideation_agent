Published in final edited form as: IEEE Trans Med Imaging. 2023 December ; 42(12): 3956–3971. doi:10.1109/TMI.2023.3320497.

# Current Progress and Challenges in Large-Scale 3D Mitochondria Instance Segmentation

## Daniel Franco-Barranco,

Department of Computer Science and Artificial Intelligence, University of the Basque Country (UPV/EHU), 20018 San Sebastián, Spain, and also with the Donostia International Physics Center (DIPC), 20018 San Sebastián, Spain

## Zudi Lin,

Harvard John A. Paulson School of Engineering and Applied Sciences (SEAS), Harvard University, Allston, MA 02134 USA

## Won-Dong Jang,

Harvard John A. Paulson School of Engineering and Applied Sciences (SEAS), Harvard University, Allston, MA 02134 USA

## Xueying Wang,

Department of Molecular and Cellular Biology, Harvard University, Cambridge, MA 02138 USA

## Qijia Shen,

Wellcome Centre for Integrative Neuroimaging, FMRIB, Nuffield Department of Clinical Neurosciences, University of Oxford, OX3 9DU Oxford, U.K.

## Wenjie Yin,

Department of Molecular and Cellular Biology, Harvard University, Cambridge, MA 02138 USA

## Yutian Fan,

Department of Molecular and Cellular Biology, Harvard University, Cambridge, MA 02138 USA

## Mingxing Li,

Department of Electronic Engineering and Information Science (EEIS), University of Science and Technology of China, Anhui 230026, China

## Chang Chen,

Department of Electronic Engineering and Information Science (EEIS), University of Science and Technology of China, Anhui 230026, China

## Zhiwei Xiong [Member, IEEE],

Department of Electronic Engineering and Information Science (EEIS), University of Science and Technology of China, Anhui 230026, China

## Rui Xin,

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work is licensed under a Creative Commons Attribution 4.0 License. For more information, see [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Corresponding authors: Donglai Wei; Daniel Franco-Barranco. donglai.wei@bc.edu; daniel\_franco001@ehu.eus.</span></small>

Institute of Image Processing and Pattern Recognition, Department of Automation, Shanghai Jiao Tong University, Shanghai 200240, China

## Hao Liu,

Institute of Image Processing and Pattern Recognition, Department of Automation, Shanghai Jiao Tong University, Shanghai 200240, China

## Huai Chen,

Institute of Image Processing and Pattern Recognition, Department of Automation, Shanghai Jiao Tong University, Shanghai 200240, China

## Zhili Li,

National Engineering Laboratory for Brain-Inspired Intelligence Technology and Application, University of Science and Technology of China, Anhui 230026, China

## Jie Zhao,

National Engineering Laboratory for Brain-Inspired Intelligence Technology and Application, University of Science and Technology of China, Anhui 230026, China

## Xuejin Chen [Member, IEEE],

National Engineering Laboratory for Brain-Inspired Intelligence Technology and Application, University of Science and Technology of China, Anhui 230026, China

## Constantin Pape,

European Molecular Biology Laboratory (EMBL), 69117 Heidelberg, Germany. He is now with the Institute for Computer Science, Georg-August-Universität Göttingen, Göttingen, Germany

## Ryan Conrad,

Center for Molecular Microscopy, Center for Cancer Research, National Cancer Institute, National Institutes of Health, Bethesda, MD 20892 USA, and also with the Cancer Research Technology Program, Frederick National Laboratory for Cancer Research, Frederick, MD 21701 USA

## Luke Nightingale,

The Francis Crick Institute, NW1 1AT London, U.K.

## Joost de Folter,

The Francis Crick Institute, NW1 1AT London, U.K.

## Martin L. Jones,

The Francis Crick Institute, NW1 1AT London, U.K.

## Yanling Liu,

Advanced Biomedical Computational Science Group, Frederick National Laboratory for Cancer Research, Frederick, MD 21701 USA

## Dorsa Ziaei,

Advanced Biomedical Computational Science Group, Frederick National Laboratory for Cancer Research, Frederick, MD 21701 USA

## Stephan Huschauer,

resides in 8400 Winterthur, Switzerland

**Ignacio Arganda-Carreras**,

Department of Computer Science and Artificial Intelligence, University of the Basque Country (UPV/EHU), 20018 San Sebastián, Spain, also with the Donostia International Physics Center (DIPC), 20018 San Sebastián, Spain, also with the IKERBASQUE, Basque Foundation for Science, 48009 Bilbao, Spain, and also with the Biofisika Institute, 48940 Leioa, Spain

**Hanspeter Pfister [Fellow, IEEE]**,

Harvard John A. Paulson School of Engineering and Applied Sciences (SEAS), Harvard University, Allston, MA 02134 USA

**Donglai Wei**

Computer Science Department, Boston College, Chestnut Hill, MA 02467 USA

## Abstract

In this paper, we present the results of the MitoEM challenge on mitochondria 3D instance segmentation from electron microscopy images, organized in conjunction with the IEEE-ISBI 2021 conference. Our benchmark dataset consists of two large-scale 3D volumes, one from human and one from rat cortex tissue, which are 1,986 times larger than previously used datasets. At the time of paper submission, 257 participants had registered for the challenge, 14 teams had submitted their results, and six teams participated in the challenge workshop. Here, we present eight top-performing approaches from the challenge participants, along with our own baseline strategies. Posterior to the challenge, annotation errors in the ground truth were corrected without altering the final ranking. Additionally, we present a retrospective evaluation of the scoring system which revealed that: 1) challenge metric was permissive with the false positive predictions; and 2) size-based grouping of instances did not correctly categorize mitochondria of interest. Thus, we propose a new scoring system that better reflects the correctness of the segmentation results. Although several of the top methods are compared favorably to our own baselines, substantial errors remain unsolved for mitochondria with challenging morphologies. Thus, the challenge remains open for submission and automatic evaluation, with all volumes available for download.

## Keywords

Mitochondria; electron microscopy; 3D instance segmentation; connectomics; brain

## I. Introduction

MITOCHONDRIA are the primary energy providers for cell activities, thus essential for metabolism. Quantification of the size and geometry of mitochondria is not only crucial to basic neuroscience research, $e . g .$ neuron type identification [1], but also informative to clinical studies, $e . g .$ , bipolar disorder [2] and diabetes [3]. High-resolution imaging technologies like electron microscopy (EM) have been used to reveal their detailed 3D geometry at the nanometer level with the terabyte data scale [4]. Consequently, to enable an in-depth biological analysis, we need high-throughput and robust 3D mitochondria instance segmentation methods. Publicly accessible datasets that can exemplify the challenges are also of essential importance for understanding the empirical gain of segmentation approaches in this field.

The goal of this study is to (1) analyze the current progress in the mitochondria segmentation task based on the results of the Large-scale 3D Mitochondria Instance Segmentation challenge $\mathrm { ( M i t o E M ) _ { \circ } ^ { 1 } }$ at the IEEE International Symposium on Biomedical Imaging (ISBI) 2021, and (2) present an in-depth analysis of the state-of-the-art evaluation metrics for identifying mitochondria instance segmentation errors, that reveals the difficulties of the current approaches and can be used as a guide for the creation of the next generation mitochondria segmentation models. To the best of our knowledge, MitoEM was the first open comparison of mitochondria instance segmentation algorithms on EM volumes. Moreover, we describe the associated annotated dataset of two 3D EM image stacks at the scale of $( 3 2 . 8 \times 3 2 . 8 \times 3 0 \mu m )$ , which are freely available from the challenge website, and are two of a few large-scale 3D image volumes suitable for testing instance segmentation algorithms.

## A. Previous Works

**1) Mitochondria Segmentation Datasets:** The de facto benchmark dataset for evaluating methods of mitochondria segmentation from EM images is the EPFL Hippocampus dataset [5], referred to as the Lucchi dataset in this paper. This dataset includes two EM image volumes along with corresponding binary segmentation masks. Subsequently, Kasthuri et al. [6] provided annotation for mitochondria masks for selected regions within a 3-cylinder volume. Additionally, Casser et al. [7] improved the annotation quality for both datasets through the implementation of a consistent annotation protocol for mask boundaries. Despite these efforts, the datasets remain small in size, less than 0.3 Gigavoxels and $( 5 ~ \mu \mathrm { m } ) ^ { 3 }$ physically, which does not adequately capture the complexity of mitochondria morphology. The complete image stack measures $2 0 4 8 \times 1 5 3 6 \times 1 0 6 5$ voxels, yet only approximately 35% of it was manually annotated, comprising two sub-volumes, each with dimensions of $1 0 2 4 \times 7 6 8 \times 1 6 5$ voxels. Furthermore, the provided binary masks are not easily converted into instance segmentation masks, which are necessary for detailed biological analysis as the instances of mitochondria can be connected to each other.

**2) Instance Segmentation Evaluation Metrics:** The evaluation of instance segmentation results can be done at either the pixel level or the instance level. The pixellevel metrics assume high-quality ground truth instance masks and measure the correctness of the pixel grouping with a clustering-based criterion, such as the Rand index [8]. However, as dataset sizes grow, it becomes increasingly difficult to manually refine all masks for pixellevel accuracy. As a result, instance-level metrics are more commonly used for large-scale datasets. For each predicted instance mask, if its intersection-over-union (IoU) score with a ground truth mask is higher than a predefined threshold, it is considered a true positive. Similarly, predictions that fall below the IoU threshold are considered false positives, while ground truth predictions without a match with the true positive prediction are considered false negatives. For biomedical image datasets, metrics based on true positives, false positives, and false negative rates, such as accuracy are widely used in the literature [9], [10], [11]. In the case of natural 2D images, popular methods like Mask R-CNN-based approaches, typically predict the confidence for each instance detection, and the average

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Challenge website: [https://mitoem.grand-challenge.org](https://mitoem.grand-challenge.org/)</span></small>

precision (AP) metric is used to average results over different detection thresholds [12], [13]. In addition, instances are usually divided into small/medium/large groups for separate evaluations. Wei et al. [14] provided an efficient implementation of the AP metric for instances inside 3D volumes. To further break down the analysis of instance matching results, Ka et al. [15] proposed association metrics, categorizing them into one-to-one, oversegmentation, under-segmentation, many-to-many, missing, and background. In summary, the combination of these metrics and categories allows for a comprehensive evaluation of instance segmentation methods in the context of biomedical imaging applications. While these metrics are often used individually, their collective utilization provides a more thorough assessment of performance.

**3) Machine Learning Methods:** Despite the advances in large-scale instance segmentation for neurons from EM images [16], [17], similar efforts for mitochondria have been largely overlooked in the field. The lack of a large-scale, public dataset has led to the majority of recent mitochondria (semantic) segmentation methods being benchmarked on the Lucchi dataset [5], where mitochondria instances are small in number, simple in morphology, and relatively sparse in distribution. Even in non-public datasets [18], [19], the complexity of mitochondrial shapes is limited by the small size of the dataset and the use of non-mammalian tissue. In the field of mitochondria semantic segmentation, previous studies have employed a variety of techniques to segment the Lucchi dataset. Early works have leveraged traditional image processing and machine learning techniques [20], [21], [22], [23], while recent methods made use of 2D or 3D deep learning architectures for mitochondria segmentation [7], [24], [25], [26]. Furthermore, Liu et al. [27] proposed an instance segmentation approach by means of a modified Mask R-CNN [28], while Xiao et al. [29] achieved instance segmentation through a tracking approach. However, it remains uncertain how the performance of these methods, developed on small datasets, would extend to larger datasets $( e . g . , ( 3 0 \: \mu m ) ^ { 3 }$ cube) for neuroscience analysis, where mitochondria exhibit more complex variations in appearance and shape.

## II. MitoEM Challenge

## A. Dataset

The basis for this challenge is our previously released large-scale 3D mitochondria instance segmentation benchmark, known as the MitoEM dataset [14]. The MitoEM dataset comprises two 3D EM image stacks, each measuring $3 2 . 8 \times 3 2 . 8 \times 3 0 \: \mu m$ in size, with a voxel dimension of $8 \times 8 \times 3 0$ nm. These image stacks originate from distinct sources, one from adult rat brain tissue (MitoEM-R) and the other from adult human brain tissue (MitoEM-H). Notably, the MitoEM dataset represents a substantial increase in scale, being approximately 1,986 times $\mathbf { l a r g e r } _ { \mathbf { \hat { \theta } } ^ { 2 } } ^ { 2 }$ than the previous Lucchi benchmark [5]. From the 1, 000 consecutive slices of each stack, ground-truth mitochondria instance labels were provided for the first 500 slices and split into training (400 slices) and validation (100 slices) subsets. The annotations of the remaining 500 slices of each volume were kept private and

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>Calculated by comparing the size of the MitoEM dataset with that of the Lucchi benchmark as follows: $( ( 4 0 9 6 \times 4 0 9 6 \times 1 0 0 0 ) ( 8 \times 8$ × 30))/((165 × 1024 × 768)(5 × 5 × 5)) ≈ 1986.</span></small>

used as the test set. For information regarding the dataset acquisition and annotation strategy, we refer readers to Wei et al. [14].

**1) Improved Annotation (V2):** After the initial release of the MitoEM dataset, we identified three consistent categories of annotation errors (as depicted in Fig. 1). These errors include instances of organelles with a similar dark appearance that were mistakenly labeled as mitochondria, instances of neighboring mitochondria that were falsely merged into a single mitochondrion, and instances of mitochondria-on-a-string (MOAS) [30] that were occasionally incomplete due to their thin microtubule connections. According to the findings reported by Zhang et al. [30], MOAS have been identified as a novel phenotype that exhibits increased prevalence during disease progression and the accumulation of mutations in both rat and human brain analyses. Therefore, accurate segmentation of this type of mitochondria, without inducing any splitting, holds significant importance in understanding its role and implications in cellular biology.

To rectify these annotation errors, we engaged the expertise of three neuroscience specialists with in-depth knowledge of EM images and mitochondria morphology. Each expert independently scrutinized the previous annotations, meticulously comparing them to the visual information depicted in the EM images. In cases where discrepancies or differences of opinion arose among the experts, collaborative discussions were held to resolve these issues and reach a consensus. Through this collaborative effort, we consolidated the necessary changes, resulting in a more accurate and reliable ground truth for the challenge.

Consequently, the number of confirmed instances in the MitoEM-H dataset was reduced from 24.5K to 19K, while in the MitoEM-R dataset, it was reduced from 14.4K to 10.8K. These revised annotations were subsequently updated and uploaded to the Grand Challenge platform in December 2021, and all participating methods were re-evaluated accordingly. Notably, despite the modifications in the annotations, the overall rankings on the leaderboard remained largely unaltered.

## B. Evaluation Metric

In our initial release of the challenge, we used the evaluation metric proposed by Wei et al. [14], which computes the AP-75 score for small/medium/large groups of instances based on the instance size. However, upon conducting an analysis of the errors in the challenge submissions, we recognized the need to make certain improvements to the evaluation metric.

**1) Improved Metric: From AP to Accuracy:** We found that the AP-based metrics that were originally designed for top-down instance segmentation methods, such as Mask RCNN [28], are not well-suited for our challenge. In our case, most submission methods employed a bottom-up approach for instance segmentation, in which there is no estimation of the detection confidence score for each instance. To address this issue, Wei et al. [14] approximated the confidence score with the size of the instance, which can lead to unintuitive evaluation results, as further discussed in Section IV. After careful consideration, we decided to adopt the popular accuracy metric [10] for evaluating the challenge submissions. This metric matches prediction instances with ground truth instances, providing a more intuitive evaluation of the methods’ performance.

**2) Improved Instance Grouping: From Volume to Cable Length:** In our initial release of the challenge, we used a splitting rule based on the volume to categorize mitochondria instances into small, medium, and large groups. However, we noticed that this approach was not effective for correctly categorizing complex mitochondria instances, such as the MOAS. For that reason, we opted for the cable $\mathrm { l e n g t h } ^ { 3 }$ instead, using length thresholds of 1 $\mu \mathrm { m }$ and 4 $\mu \mathrm { m }$ to split the mitochondria into three groups: small, medium and large (as in the original MitoEM release). Under this new categorization, the number of small, medium, and large mitochondria instances are respectively: 5106, 3608, and 164 in MitoEM-H and 1292, 3832 and 524 in MitoEM-R. A visualization of the mitochondria of each new split is depicted in Fig. 2. Notably, all instances classified as MOAS are now grouped within the large category, aligning with our previous expectations. A fast inspection reveals that (1) the human tissue contains many more small mitochondria than the rat tissue, and (2) the large mitochondria from the human tissue are notably thinner than those of the rat tissue. It is important to note that these differences between human and rat tissues may not be generally extrapolated, as making such statements would require additional samples and references to establish reference ranges.

All these changes in the evaluation became effective in July 2022 in the Grand Challenge platform. In contrast to the improved annotation, these modifications resulted in significant alterations in the leaderboard as described in Section V.

## C. Organization

The challenge was accepted to ISBI 2021 in October 2020 and officially announced in November 2020. This announcement was accompanied by the creation of a dedicated website and the preparation of an evaluation system. The two image volumes, MitoEM-R and MitoEM-H, were made immediately available to participants to enable them to begin developing their methods. Participants performed the segmentation on their own computers. The challenge was widely advertised and was open to any interested participants. A total of 257 individuals registered for the challenge and 14 teams submitted their results. For comparison, we also used two “internal submissions” corresponding to our 2D and 3D baseline methods (U2D-BC and U3D-BC, Section III-A). To lower the barrier of entry for the challenge, an initial version of the code of U3D-BC was made publicly available. The teams were also asked to submit a description of their method. Eight teams were invited to a workshop on April 13, during the ISBI 2021 conference, and to participate in the writing of this article. The winners of the challenge were announced at this workshop.

Some of the teams that participated in the challenge did not register for the conference or participate in the workshop. However, six teams did submit short papers and presented their methods. The results announced at the workshop (ranked using the original AP-75 metric) are given in Table V in the Appendix. Those results may be based on updated submissions. After the workshop, the challenge has remained open to submissions and all image volumes, as well as their ground-truth labels, are available for download. The testing labels continue to be confidential.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>Cable length is defined as the skeleton length of the instance, i.e., total length of all branches, taking into account each axes resolution, e.g., 8 × 8 × 30 for (x, y, z) axes in MitoEM. We use Kimimaro [31] for the skeletonization.</span></small>

## III. Summary of Segmentation Methods

In this section, we present our proposed baseline methods together with the evaluated segmentation methods submitted by the eight teams who successfully completed the challenge. An overview of the principal components of each method, including our baseline methods, can be found in Table I. Detailed information about the algorithms employed by each team is provided in their respective manuscripts, which were submitted according to the MitoEM challenge policies. These manuscripts are available on the challenge webpage under the “manuscripts” tab.

## A. Open-Source Baseline Methods

To enhance the accessibility of our challenge, we have developed and released two open-source baseline methods: U2D-BC and U3D-BC. These methods are designed to handle 2D and 3D input images, respectively. Both approaches make use of a U-Netbased architecture [36] to predict binary foreground segmentation masks and instance contours masks (referred to as BC in the methods’ name). Following the prediction, the two outputs are thresholded and combined. Next, a connected components operation is applied to generate distinct, non-touching mitochondria instance seeds. Subsequently, a marker-controlled watershed algorithm [37] is applied, using three key components: 1) the inverted foreground probabilities as the input image (representing the topography to be flooded), 2) the generated instance seeds as the marker image (defining starting points for the flooding process), and 3) a binarized version of the foreground probabilities as the mask image (constraining the extent of object expansion). The collective implementation of these components facilitates the creation of individual mitochondria instances (see Fig. 3 for a visual representation).

**1) U2D-BC:** The core architecture of the U2D-BC method consists of a 5-level U-Net. The initial level of the U-Net comprises 16 filters, which are doubled in each subsequent level. Dropout regularization is applied in each block, with the dropout rate gradually increasing from 0.1 to 0.3 (in the bottleneck layer), and then decreasing back to 0.1 in the upsampling layers. Exponential linear units (ELU) [38] are employed as activation functions. To perform upsampling in the decoder, transposed convolutions are used, following the approach proposed in [26]. The model was trained using an input size of 256 × 256 and optimized until convergence, approximately 180 epochs, over a reduced version of the dataset (20% of training data) with stochastic gradient descent (SGD) using a fixed learning rate of 0.002. The reduced training set was created by selecting one image every four slices along the z-axis. This decision was based on the repetitive nature of the slices along this axis, where no significant 3D information would be lost in the process. The intention behind using a smaller training dataset for the U2D-BC model was to expedite the training process and provide a baseline 2D network for competitors to build upon. We further applied median filtering in the y-z axes to improve the network output predictions. The model was implemented with BiaPy [39] and can be reproduced based on the tutorial provided by the challenge organizers.<sup>4</sup>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">4 [https://biapy.readthedocs.io/en/latest/tutorials/mitoem.html](https://biapy.readthedocs.io/en/latest/tutorials/mitoem.html)</span></small>

**2) U3D-BC:** The U3D-BC method utilizes a 5-level residual U-Net architecture, inspired by Lee et al. [40]. The model incorporates batch normalization as a regularization technique and employs ELUs as activation functions. Transposed convolutions are used for upsampling. To account for the anisotropy of the datasets, the model is trained with an input size of $2 2 5 \times 2 2 5 \times 1 7$ for the $X ,   Y _ { 2 }$ and z axes. Notably, feature maps are not downsampled or upsampled along the z-dimension, and each residual block consists of a combination of 2D and 3D convolutions [40]. The model was optimized for 150 epochs over the entire training data, with an initial learning rate of 0.04 and cosine learning-rate scheduling [41]. We also applied Gaussian blending and test-time augmentations (self-ensemble) to improve the prediction quality. The model was implemented with PyTorch Connectomics [42] and can be reproduced based on the tutorial provided by the challenge organizers.

In comparison to our previous work [14], we made improvements to the implementation details in order to achieve superior results. Specifically, we have incorporated a number of additional data augmentation techniques, including misalignment (which simulates xy-plane displacement during data acquisition in microscopes), CutBlur [43], CutNoise, and motionblur. These augmentations supplement the brightness, flip, elastic transform, and missing parts augmentations used in the original MitoEM paper [14]. Furthermore, we increased the probability and intensity of all augmentations to enhance the robustness of the models.

## B. Participants’ Methods

The following methods by the participant teams produced successful results that were submitted to the challenge. Notice that the method names used here may differ from the team names found on the MitoEM webpage.

**VIDAR** (USTC)<sup>6</sup> [32]: The VIDAR method proposed by the authors consists of two specialized networks: Res-UNet-R and Res-UNet-H. Both networks are designed to predict instance boundaries and semantic masks of mitochondria. Inspired by the 3D U-Net [44], both architectures incorporate residual blocks. However, the initial convolution is performed only in 2D to account for the anisotropic resolution of the input data. The encoding and decoding paths of both networks have five levels, with the number of filters per level set as follows: 28, 36, 48, 64, and 80. In the Res-UNet-R, the decoder simultaneously outputs the semantic mask and the instance boundary. On the other hand, the Res-UNet-H contains two separate decoders, one for each output. To address class imbalance, a weighted binary cross-entropy loss function is utilized during training. The authors also employ a multi-scale training strategy, dividing the training into two stages with progressively larger input images, first $2 5 6 \times 2 5 6 \times 3 2$ , and then $3 2 0 \times 3 2 0 \times 3 6$ . For pre-processing, the authors apply denoising using their own image restoration network [45], which is trained on patches of size $2 5 6 \times 2 5 6 \times$ 3. During testing, coarse noisy regions in the test sets are manually selected and restored using the trained interpolation network before performing segmentation. Finally, the semantic masks and instance boundaries are used to synthesize a

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">5 [https://connectomics.readthedocs.io/en/latest/tutorials/mito.html](https://connectomics.readthedocs.io/en/latest/tutorials/mito.html)6<sub>M</sub>. Li, C. Chen, Z. Xiong.</span></small>

3D affinity volume, which enables hierarchical agglomeration [46] for extracting individual instances.

**IIPPR** $\mathrm { ( S J T U ) ^ { 7 } } _ { 1 }$ The submissions of this team were based on the U3D-BC baseline method provided by the challenge organizers. The main difference from the original U3D-BC configuration is the input size of $2 5 6 \times 2 5 6 \times 3 2$ with an overlap of $1 2 8 \times 1 2 8 \times 1 6$ . To separate touching instances, ground truth masks were eroded using $\mathtt { a }   3 \times 3$ kernel, while instance contours were extracted through morphological erosion with a $7 \times 7$ kernel. For MitoEM-H, they used threshold values of 0.7, 0.6, and 0.6 to extract seeds, instance contours, and foreground, respectively. For MitoEM-R, they used threshold values of 0.85, 0.6, and 0.8. Moreover, they removed all objects with fewer than 1024 voxels based on the fact that all mitochondria instances in the challenge volumes are at least 2000 voxels in size.

**VGG** (NEL-BITA)<sup>8</sup> [33]: This team used a contrastive learning [47], [48] framework, employing a representative voxel sampling strategy and a loss function that combines a voxel-wise similarity term to increase the similarity of voxels from the same class and the separability of voxels from different classes. Additionally, an inter-frame consistency term is included to enhance the sensitivity of the 3D model to changes in image content from frame to frame. The backbone network used is a classic 3D U-Net [44], which outputs binary masks and boundary maps. A marker-controlled watershed [37] algorithm is then applied to extract the final instances. Feature maps are extracted from the last two layers of the backbone decoder to capture voxel features and build positive and negative pairs based on their classes. This enables the use of contrastive learning to maximize the similarity between feature vectors of the same class while minimizing the similarity between feature vectors of different classes. Similarly, the consistency loss term is designed to enhance the feature similarity between voxels belonging to the same class at the same position in adjacent slices and contrastively decrease the similarity between voxels from different classes.

**EMBL** (Heidelberg)<sup>9</sup>: A 5-level 3D U-Net [44]. The network predicts foreground probabilities and long-range affinity maps [40], specifically targeting pixel distances of 1, 3, and 9 along the x- and y-axes, and 1, 2, and 3 along the z-axis, taking into account the dataset’s anisotropy. For the same reason, no pooling is performed across the z-axis in the first two pooling layers of the 3D U-Net. The network is trained using the Dice score as the loss function. For obtaining an instance segmentation based on the foreground and affinity predictions, Mutex Watershed [49] is applied in parallel on the predictions of subvolumes of the entire dataset. To segment only mitochondria, the segmentation algorithm is applied solely to the foreground mask obtained

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">7<sub>R</sub>. Xin, H. Liu, H. Chen.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">8<sub>Z</sub>. Li, J. Zhao, X. Chen.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">9<sub>C</sub>. Pape.</span></small>

by thresholding the foreground probability predictions at 0.5. Finally, the wholevolume instance segmentation is obtained by solving a Multicut clustering problem [50].

**CEM-PDL** (NIH)10: A Panoptic-DeepLab model [51] with a ResNet50 [52] backbone is trained to perform instance segmentation in 2D slices. More specifically, the model has three outputs: semantic masks, instance centers, and instance center regressions (offset from each pixel to its corresponding center). Instances are obtained by simple post-processing (assigning each pixel to the closest predicted center). The backbone network uses weights pre-trained on CEM500K [53], a large dataset of EM images. Training is performed on patches of size $5 1 2 \times 5 1 2$ and the inference is applied to the full-size image $( 4 0 9 6 \times 4 0 9 6 )$ . Several post-processing methods are used including z-filtering, 2D watershed to split false mergers, and the Hungarian algorithm [54] and the Intersection-over-Area merging strategy to merge false splits. This method has been further developed since submission to the MitoEM challenge into an open-source model called MitoNet [34].

**FCI** $( \mathrm { L o n d o n } ) ^ { 1 1 }$ [35]: Four separate convolutional neural networks were trained to predict mitochondria binary masks in MitoEM-H, mitochondria boundaries in MitoEM-H, mitochondria binary masks in MitoEM-R, and mitochondria boundaries in MitoEM-R, respectively. All networks share a common architecture based on a 5-level 3D U-Net [44] with Inception-like blocks [55], 32 initial filters and a dropout rate of 0.3. The input size for the networks is $2 5 6 \times 2 5 6 \times 1 2$ and the loss function used was a smoothed Dice coefficient (or F-measure). Weights were initialized using a nuclear envelope segmentation model trained on crowd-sourced citizen science annotations [56]. The training sets of MitoEM-R and MitoEM-H were both divided into 16 equally sized stacks. Due to memory constraints, one training stack was presented per epoch. An initial model was trained to predict binary masks on both human and rat data, which was then fine-tuned on MitoEM-R and subsequently on MitoEM-H. The final weights from the MitoEM-R binary mask model served as the initial weights for the MitoEM-R boundary prediction model, and the weights from this model were used as initialization for the model predicting boundaries in MitoEM-H. To improve boundary predictions, the team combined predictions from all three views of the volumes after reslicing the data in the and  planes and interpolating the -scale from 30nm to 10nm, resulting in a voxel size of $8 \times 8 \times 10 \mathrm{nm}$ [56]. Individual instances were then extracted using marker-controlled watershed [37] after creating seeds by subtracting the boundary masks from the binary masks.

**ABCS** $( \mathrm { F N L } ) ^ { 1 2 } \mathrm { : }$ The ABCS team trained two simplified 3D versions of the original U-Net architecture [36] to simulate different fields of view. The first network had an input size of $1 2 8 \times 1 2 8 \times 6 4 ,$ , and the second network had an input size of $2 5 6 \times 2 5 6 \times 6 4$ . Each $4 0 9 6 \times 4 0 9 6 \times 1 0 0 0$ volume was vertically split into four quadrants, resulting in four quadrants of size $1 0 2 4 \times 1 0 2 4 \times 5 0 0$ as sub-volumes for four-fold cross-validation training. During each fold of the cross-validation training, three out of the four quadrants were used as the training set, and the remaining quadrant was used as the validation set. Training and validation samples were randomly extracted from the corresponding quadrants at runtime and fed to the GPU. To account for boundary conditions, the original volumes were padded with blank pixels along all three axes. Basic data augmentation techniques, including flipping in all three axes, were applied during training. During inference, ensemble prediction with patch overlap was performed. Blank paddings were added to the two testing volumes as required by the sample extraction process. The combined segmentation outputs from both trained networks showed slightly better performance compared to the individual networks.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">10<sub>R</sub>. Conrad. 11<sub>L</sub>. Nightingale, J. de Folter, M. L. Jones 12<sub>Y</sub>. Liu, D. Ziaei.</span></small>

**H2RNet** (Zurich)13: The H2RNet method is a hybrid instance segmentation approach that combines 2D and 3D processing. Initially, the method performs a segmentation on individual 2D slices of the volume using a modified HRNet [57] network. The HRNet has two heads, one for predicting the energy surface and the other for estimating the curvature of mitochondria in each 2D slice. The outputs of both heads are fused to obtain the final prediction. The input size of the network is set to $2 5 6 \times 2 5 6 ,$ but during inference, a patch size of 1024 $\times 1 0 2 4$ is used to minimize border effects or artifacts from reassembled image crops. For training, a weighted mean-square-error loss function is employed. The weights are determined based on the frequency of a given value for the energy head, and bending loss [58] is used to compute the weights for the contour head. Unlike some other methods, H2RNet does not require watershed post-processing in 2D, as a cut-off from the learned surface energy is used as a hyper-parameter in the prediction. Due to computational limitations, the 2D predictions are downsampled before applying marker-controlled watershed [37] in 3D to connect regions across sections. The connected regions are then upsampled using nearest-neighbor interpolation.

## IV. Hits and Misses of Current Evaluation Metrics

Instead of using a single set of metrics, as it is common practice in the literature of 3D instance segmentation of biomedical images, we decided to perform an in-depth analysis of the most commonly used metrics to create a compact and informative error report to debug 3D instance segmentation methods. Moreover, this analysis allowed us to decide on the optimal metric to finally base the challenge ranking on.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">13<sub>S</sub>. Huschauer.</span></small>

## A. State-of-the-Art 3D Instance Segmentation Metrics

There are three commonly used sets of metrics for the 3D instance segmentation task: AP-based, matching-based, and association-based.

**1) AP-Based Metric:** The AP metric [12] relies on the calculation of other metrics such as IoU, precision, and recall. Let an instance be set of pixels/voxels belonging to an object, then the IoU measures the overlap between two instances $( A , B )$ and can be calculated as

$$
IoU(A,B)=\frac{\left |  A\cap B\right | }{\left |  A\cup B\right | }\tag{1}
$$

where ∣ . ∣ denotes the number of pixels (in 2D) or voxels (in 3D). Precision and recall are then defined as

$$
p r e c i s i o n = \frac { T P } { T P + F P } ,\tag{2}
$$

$$
recall = \frac{TP}{TP + FN}\tag{3}
$$

where the true positive (T P), false positive (FP), and false negative (FN) values depend on a predefined IoU threshold value (to consider two overlapping instances the same) and a probability confidence threshold (to consider the instance a mitochondrion). More specifically, a predicted instance is considered a TP if its IoU value with a ground truth instance is larger than the IoU threshold value, otherwise it is considered a FP. Moreover, ground truth instances without matching predictions are considered FN. For a fixed IoU threshold, a precision-recall curve can be created for a set of different confidence threshold values. The AP is the area under the precision-recall curve:

$$
A   P = \int _ { 0 } ^ { 1 }   p ( r )   d r .\tag{4}
$$

where $p$ is precision and r recall. The trade-off between precision and recall will decrease the precision-recall curve monotonically, as increasing one will decrease the other. Nevertheless, this rule does not occur consistently, resulting in a zigzag pattern. Henceforth, precision at each recall level r is interpolated by taking the maximum precision when the corresponding recall exceeds $r \dot { . }$

$$
p _ { \mathit { i n t e r p } } ( r ) = \operatorname* { m a x } _ { \widetilde { r } : \widetilde { r } \geq r } p ( \widetilde { r } )\tag{5}
$$

where $p ( \widetilde { r } )$ is the measured precision at recall r . Then, the AP is commonly approximated as the mean precision $( p )$ at a set of eleven equally spaced recall (r) levels (from 0.0 to 1.0 with 0.1 increments):

$$
A   P = \frac { 1 } { 1 1 } \sum _ { r \; \in \; \{ 0 , 0 . 1 ,   \ldots , 1 \} } p _ { ^ { i n t e r p } } ( r )\tag{6}
$$

In the present scenario, we employ AP-75, a metric that quantifies the $\mathbf { A P }$ computed at a threshold of 75% of the minimum IoU required to classify a detection as a TP (following [14]), otherwise the ground truth instance is considered a FN and the prediction a FP. In this manner, the IoU is calculated at pixel level but whereas a TP, FP and FN is defined at instance level.

A drawback of the AP metric is that it requires sorting predictions by confidence, which is not provided by most bottom-up segmentation approaches. Wei et al. [14] heuristically used the instance size as the prediction confidence, which can lead to undesirable biases for method ranking.

**2) Matching-Based Metrics:** Metrics based on matching focus on quantifying correctly predicted instances, transforming instance segmentation results into an object detection framework. In this paradigm, the emphasis shifts from uniquely labeled instances to detecting the presence or absence of instances. This transformation is achieved by establishing a criterion for instance overlap, commonly measured through IoU. Unlike traditional segmentation evaluations that rely on nuanced pixel-level overlaps, this approach simplifies assessment by classifying instances as successful (TP) based on a predefined IoU threshold. This aligns with decision-making processes in detection problems, providing a streamlined and robust evaluation strategy.

These metrics can combine informative statistics, $i e ,$ TP/FP/FN, into a single value to rank the methods. More specifically, we use accuracy, which is defined as follows:

$$
accuracy = \frac{TP}{TP + FP + FN}\tag{7}
$$

To decide which predicted instance corresponds to a ground truth instance we make the following definitions. Let us assume we have two sets: one consisting of the predicted instances, denoted by ${ \mathcal { P } } ,$ and another set containing the ground truth instances, denoted by G. The mathematical representation of the scenario can be expressed as follows:

$$
\mathcal { P } = \{ p _ { 1 } , p _ { 2 } , p _ { 3 } , \ldots , p _ { n } \}\tag{8}
$$

where $p _ { i }$ are the predicted instances and n is the number of instances in the predicted set.

$$
\mathcal { G } = \{ g _ { 1 } , g _ { 2 } , g _ { 3 } , \ldots , g _ { m } \}\tag{9}
$$

where $g _ { j }$ are the ground truth instances and m is the number of instances in the ground truth set.

Following previous work [9], [10], in order to decide the optimal assignment of predicted and ground truth instances, we use the Hungarian algorithm [54] whereby an instance cannot be assigned to multiple ground-truth instances (and vice versa). In our case, the optimal assignment is given by the following cost

$$
m i n \sum _ { i } \sum _ { j } C _ { i , j } X _ { i , j }\tag{10}
$$

where $X$ is a boolean matrix, wherein an element $X _ { i , j }$ is true if and only if row i is assigned to column $j _ { z }$ and $C$ is the cost matrix, defined as:

$$
C ( i , j ) = \frac { - ( I o U ( g _ { j } , p _ { i } ) > \; = T ) - I o U ( g _ { j } , p _ { i } ) } { ( 2 * N ) }\tag{11}
$$

where $T$ is the threshold $0 . 7 5 ,$ as in AP-75, and N is the number of assignments (minimum between the number of predicted instances and the number of ground truth instances).

**3) Association-Based Metrics:** Many segmentation methods need to set hyperparameters to control the ratio between false-split and false-merge errors. Thus, a pie chart displaying the proportion of different types of segmentation association error [15] is critical for a more interpretable result understanding. Using the previously computed IoU values as in the matching-based metrics, the set of pairs of associated regions between $p _ { i }$ and $g _ { j }$ can be defined as follows:

$$
\mathcal { A } = \{ ( p _ { i } , g _ { j } ) \mid I o U ( p _ { i } , g _ { j } ) > 0 , p _ { i } \in \mathcal { P } , g _ { j } \in \mathcal { G } \}\tag{12}
$$

Let us define the two sets $\mathcal { A } ( g _ { j } )   =   \{ p _ { i } \mid ( p _ { i } , g _ { j } )   \in   \mathcal { A } \}$ and $\mathcal { A } ^ { \prime } ( p _ { i } ) = \{ g _ { j } \mid ( p _ { i } , g _ { j } ) \in \mathcal { A } \}$ corresponding to the ground truth instances $g _ { j }$ associated with predicted instances $p _ { i }$ and predicted instances $p _ { i }$ associated with ground truth instances $g _ { j _ { 2 } }$ respectively. Then, different cases of resulting reciprocal mapping are considered:

One-to-one, when there is an exact match between $g _ { j }$ and $p _ { i } \colon \mathcal { A } ( g _ { j } ) = \{ p _ { i } \}$ and $\mathcal { A } ^ { \prime } ( p _ { i } ) = \{ g _ { j } \}$

Over-segmentation, when one instance in the ground truth is divided into two or more in the prediction: $\mid \mathcal { A } ( g _ { j } ) \mid > 1 a n d \forall p _ { i } \in \mathcal { A } ( g _ { j } ) , \mathcal { A } ^ { \prime } ( p _ { i } ) = \{ g _ { j } \}$

Under-segmentation, when two or more instances in the ground truth are merged in the prediction: $\mid \mathcal { A } ^ { \prime } ( p _ { i } ) \mid > 1 a n d \forall g _ { j } \in \mathcal { A } ^ { \prime } ( p _ { i } ) , \mathcal { A } ( g _ { j } ) = \{ p _ { i } \}$

Missing, for instances of the ground truth that are not captured in the prediction: $\mathcal { A } ( g _ { j } ) = \emptyset$

Background, for instances associated with the background, i.e. false positives: $\mathcal { A } ^ { \prime } ( p _ { i } ) = \emptyset$

Many-to-many, all other cases.

In summary, background associations are typically expressed as a percentage of the total number of predicted instances, whereas the remaining associations are expressed as a percentage of the total number of ground truth instances. Consequently, the cumulative percentage of these non-background associations amounts to 100%.

## B. Discussion on 3D Instance Segmentation Metrics

To better understand the pros and cons of each metric, we created a toy example with ground truth mitochondria instances of different sizes and realistic model predictions (see Fig. 4). The ground truth volume contains only six instances: one large (MOAS type), three medium, and two small mitochondria based on their cable lengths. The prediction presents an over-segmentation of small and medium instances, a merger of two mitochondria, and several split errors in the MOAS. The corresponding AP-75, association, and accuracy values are shown in Table II.

**1) AP-75 Overvalues Small-Size Instances:** In our ISBI challenge, we developed an efficient implementation of AP-75 for 3D volumes. Due to the lack of confidence prediction for each instance, we sorted mitochondria instances by size, resulting in small instances having the lowest confidence values. Therefore, when a small instance is merged with a medium one in the prediction, the small instance is considered an FN. Additionally, the large instance in the ground truth is split into several instances that do not reach the minimum IoU of 75% with the ground truth, so most of those instances are considered as medium FPs. This means the large mitochondrion is only matched with the blue instance that represents its bottom part (since it is the largest among all pieces). Although the prediction contains several small FPs, as well as more small and medium FPs considering the rest of the MOAS pieces not matched with it (e.g. all but the blue instance), the AP-75 values for small instances are still high. Note that other drawbacks of the AP metric were discussed in recent papers [59] from different angles.

**2) Accuracy Metric Provides a Good Overall Evaluation:** As shown in Table II, the association metrics are useful for understanding the fate of the ground truth instances in the prediction but do not provide information on the overlap between the prediction and the ground truth. On the other hand, the matching metrics do provide this information by considering a prediction as a TP if the IoU with ground truth is greater than 75%. However, the association metrics have multiple values, rather than just a single one, which complicates the direct comparison of the performance of different methods. For example, it is not clear whether a low under-segmentation rate is better or worse than a low over-segmentation rate, or whether many-to-many is worse than the previous two. These questions depend on the specific task at hand. Therefore, it is useful to have a single number, such as accuracy, to enable easy comparison of the performance of different models. In the toy example, there are many small FPs in the prediction, as previously mentioned, which results in low values for all matching metrics except recall. For medium instances, only the one merged with the small instance is not considered a TP due to its low IoU (< 0.75).

**3) Association Metrics Provide a Detailed Breakdown of Errors:** Examining the association metrics helps us to understand where and how the prediction fails. A missing

value of zero in all cases indicates that all ground truth instances have been captured by the prediction. More specifically, out of the two small mitochondria in the ground truth, one has been correctly predicted and is labeled as one-to-one. The other one was merged with a medium mitochondrion, resulting in both small and medium being labeled as undersegmentation. The remaining three medium mitochondria are also labeled as one-to-one. Also, the ground truth MOAS that was divided into medium-sized pieces in the prediction is labeled as over-segmentation.

## V. Analysis of Current Progress on MitoEM

In this section, we leverage on the evaluation metrics defined in the previous section to analyze in detail the performance of the participant and baseline methods in the challenge.

## A. Overall Performance

**1) Matching-Based Evaluation:** The matching metric values corresponding to the top submissions of all methods on the leaderboard are presented in Table III. The IIPPR method demonstrates superior performance compared to VIDAR in most cases, except for recall. This trend is also observed in other methods, where high recall comes at the cost of precision. For instance, U3D-BC, VGG, and U2D-BC exhibit much higher recall than precision values, indicating a larger number of false positives. A detailed breakdown analysis of matching-based metrics for each instance category (small, medium, and large) can be found in Table VI in the Appendix. Notably, all methods exhibit better segmentation of small and medium mitochondria compared to large mitochondria in both MitoEM-R and MitoEM-H datasets. Furthermore, it is evident that segmenting large mitochondria in MitoEM-H is more challenging than in MitoEM-R, as confirmed by visual inspection in Fig. 2.

**2) Association-Based Evaluation:** Table IV presents the association metric values for all ranked methods, including our own baseline methods. The absolute numbers of association types per instance category for each participant method is illustrated in Fig. 10 in the Appendix. In both human and rat tissues, the IIPPR method achieves the highest one-to-one value, representing the percentage of correctly associated ground truth instances. Furthermore, as shown in Table $\mathrm { I V } _ { z }$ IIPPR exhibits very low over-segmentation values, in contrast to other methods such as U3D-BC, EMBL, or VGG. This aligns with their previously observed high recall values (Table III), which are a result of a larger number of false positive instances. However, accurately assessing the methods solely based on the percentage of correctly assigned instances (one-to-one value) is insufficient, as it can be accompanied by a high number of background associations, as observed in the VGG or U2D-BC methods.

To gain further insights into the types of association errors made by the top three methods (IIPPR, VIDAR, and EMBL), we present two analyses in Fig. 6: (1) an overview of the errors relative to the ground truth instances, and (2) their absolute magnitudes for method comparison. Generally, Fig. 6 reveals that the relative magnitude of missing instances is similar among the top three methods for both tissues. However, the absolute magnitudes indicate better performance for IIPPR and VIDAR compared to EMBL. The top methods tend to exhibit over-segmentation rather than under-segmentation (except for IIPPR in human tissue). This highlights the challenges faced by these methods in accurately segmenting the most difficult instances in MitoEM, particularly the MOAS-type mitochondria. This observation is also supported by the high number of over-segmentation associations for large mitochondria, as illustrated in Fig. 10 in the Appendix. Some visual examples of over-segmentation of MOAS specifically for the top two methods are shown in Fig. 5. Additionally, examples of common errors for all methods in all mitochondria categories are shown in Fig. 9 in the Appendix.

## B. Comparison Across Skeleton Length

Overall, the complexity of mitochondria is influenced by the length of the skeleton. The length of the skeleton can vary depending on the type and size of the cell in which the mitochondria are located. Based on the overall performance of the methods, we have identified a clear issue of over-segmentation of large mitochondria in both tissues. However, we have not yet considered the number of instances that the splitting or merging of instances involve. Therefore, it is important to compare the number of instances associated with over-segmentation, under-segmentation, and many-to-many associations to determine which type of error has the most significant impact.

Let us define the sets $\mathcal { O S } ( \mathcal { A } ) ,   \mathcal { U S } ( \mathcal { A } ) ,$ and $\mathcal { M } \mathcal { M } ( \mathcal { A } )$ corresponding to the over-segmentation, under-segmentation and many-to-many associations in $\mathcal { A } _ { z }$ respectively. We then define the subset S of association splits as

$$
\begin{array} { c } { \mathcal { S } = \{ ( p _ { i } , g _ { j } ) \mid ( p _ { i } , g _ { j } ) \in \mathcal { O S } ( \mathcal { A } )   o r } \\ { ( p _ { i } , g _ { j } ) \in \mathcal { M M } ( \mathcal { A } ) , \mid \mathcal { A } ^ { \prime } ( p _ { i } ) \mid \geq \mid \mathcal { A } ( g _ { j } ) \mid \}   . } \end{array}\tag{13}
$$

Similarly, we define the subset ℳ of association mergers as:

$$
\begin{array} { r } { \mathcal { M } = \{ ( p _ { i } , g _ { j } ) \mid ( p _ { i } , g _ { j } ) \in \mathcal { U S } ( \mathcal { A } )   o r \quad } \\ { ( p _ { i } , g _ { j } ) \in \mathcal { M M } ( \mathcal { A } ) , \mid \mathcal { A } ^ { \prime } ( p _ { i } ) \mid < \mid \mathcal { A } ( g _ { j } ) \mid \}   . } \end{array}\tag{14}
$$

To compare the number of instances in each subset, we use $\| \mathcal { S } \| _ { h }$ and $\| \mathcal { M } \| _ { s } ,$ where $\left\| . \right\| _ { P }$ is the number of elements related to prediction instances in the subset $( i.e. $\mid \mathcal { A } ^ { \prime } ( p _ { i } ) \mid$$ ) and ‖ . ‖g is the number of elements related to ground truth instances in the subset $( \mathrm { i . e . } \mid { \mathcal { A } } ( g _ { j } ) \mid )$ . In Fig. 7, we present the number of split and merger instances as a function of the cable length (measured in the ground truth instances) for both MitoEM-H and MitoEM-R, focusing on the results of the top two methods (VIDAR and IIPPR). It can be observed that, in all cases, the number of instances associated with splits tends to increase with cable length, while the number of instances associated with mergers remains relatively low across different lengths. This observed trend can be attributed to the presence of MOAS-type mitochondria, where larger structures tend to consist of a higher quantity of smaller constituent elements. Furthermore, it is worth noting that the results for MOAS in human tissue exhibit a greater number of splits compared to rat tissue. This discrepancy is likely due to the thicker connections present in rat MOAS within this specific dataset, as depicted in the middle of Fig. 7, which make them easier to segment in 3D. However, it is important to acknowledge that these differences in size may not be representative of all humans and rats. Therefore, further investigation and a larger sample size would be necessary to validate and establish reference ranges for mitochondrial sizes in these species.

Fig. 8 provides a detailed analysis to identify the types of mitochondria that exhibit the highest failure rates for the top three methods. When considering the absolute number of cumulative association errors (missing, over-segmentation, under-segmentation, and manyto-many), the results align with the ranking presented in Table III, with IIPPR performing the best, followed by VIDAR, and finally EMBL. However, in terms of false negatives, VIDAR outperforms IIPPR. This finding is consistent with the results discussed in Section V-A, which indicate that VIDAR is capable of identifying more instances, albeit at the expense of higher false positive rates and lower precision.

## VI. Discussion on Remaining Challenges

Despite the notable improvements achieved during the competition, there are still several challenges that the research community needs to address.

## A. Model Challenge

In the current setting of full-supervised learning with a 40-10-50% data split, the IIPPR method serves as a strong baseline, achieving an overall accuracy score of 0.770. However, for practical deployment on recent petabyte-scale datasets [17], instance segmentation methods must achieve even higher accuracy to make the proofreading process feasible at scale (preferably above 0.9 based on our own proofreading experience). In addition to the inherent challenges posed by the datasets, such as complex geometries and crowded instances, there remains an open challenge in accurately segmenting “large” instances, particularly MOAS instances with super-thin connections, as they often result in oversegmentation. To address this issue, the VIDAR team at USTC’s lab has proposed the use of knowledge distillation training [60] as a potential solution. Furthermore, while the majority of methods show significantly better performance for “small” instances compared to “large” instances in terms of accuracy, all methods demonstrate much better results for “medium” instances (refer to Table III in the Appendix). This observation holds true even when the dataset contains a larger number of “small” instances than “medium” instances, as observed in the case of MitoEM-H. This indicates that the current architectures are more suitable for a specific length of mitochondria, leaving room for improvement in designing methods that can handle various lengths effectively.

## B. Limited Label Challenge

While the challenge was conducted within a fully supervised learning framework, it is important to acknowledge that in practical scenarios, the availability of labeled data is often limited to around 5-10% of the entire volume. Therefore, it is crucial to develop data-efficient methods that can achieve high accuracy with a limited amount of annotation. This includes exploring new data augmentation techniques [61], investigating unsupervised learning approaches [62], exploring semi-supervised learning methods, and leveraging active learning strategies. By addressing the limited label challenge, we can enable the

development of models that effectively utilize a small amount of labeled data to achieve accurate segmentation results. We believe that our MitoEM dataset can also serve as a valuable resource for simulating and evaluating these learning settings.

## C. Proofreading Challenge

Regarding the suitability of a scoring system based on accuracy, one should assess the purpose of the segmentation result and its subsequent processing. In particular, for large datasets such as MitoEM, the current strategy assumes a proofreading phase after automatic segmentation. In that sense, a metric that does not penalize false positive predictions as much as false negative ones may be the most appropriate. In fact, eliminating false positives is proven much faster than correcting false negatives when proofreading 3D instances [63]. In a more general framework, the association and matching metrics provided by our in-depth analysis help us complete the big picture in terms of evaluation.

## VII. Conclusion

In this paper, we present the results of the ISBI 2021 challenge on MitoEM, the first large-scale instance mitochondria segmentation challenge that thoroughly benchmarks stateof-the-art methods in the field. To gain insight into the common errors of the proposed methods and identify current challenges that remain unresolved, we analyze the performance of the methods using various types of evaluation metrics.

The release of MitoEM had the dual goal of attracting new computer vision researchers to the problem of EM mitochondria segmentation and pushing the state of the art forward. We believe that the challenge was successful in this regard, as the participants improve over our own initial baseline methods. Furthermore, the competition received a very positive reaction from the community and had good attendance at its corresponding workshop at ISBI 2021.

After conducting a comprehensive analysis of the challenge results, we identified consistent annotation errors and addressed them by releasing an updated version of the ground truth labels (V2). Furthermore, through a thorough examination of the state-of-the-art evaluation metrics, we identified issues with the evaluation system based on the AP-75 metric and updated the challenge and method ranking using accuracy, which is a more robust metric that takes into account false negatives and over-segmentations more effectively. Nevertheless, the current accuracy values are still insufficient for fully automatic segmentation, therefore the challenge remains open for submissions.

Finally, we would like to highlight the potential of our large-scale annotated dataset for a wide range of applications beyond its original purpose. The dataset can be used for tasks such as deep feature pre-training, 3D shape analysis, and testing novel approaches including active learning or domain adaptation. The availability of this dataset provides valuable opportunities for researchers to explore new directions and tackle various challenges in the field of mitochondria segmentation.

As future work, we will consider expanding the MitoEM dataset to create new interations of the challenge using the newly proposed score system, and thus enhancing the limited generalizability of the results produced on only two EM datasets.

## Acknowledgment

The authors would like to thank the Grand Challenge Team for providing the platform that enables public access, challenge organization, and automatic evaluation.

This work was supported in part by NSF under Award IIS-1835231; in part by NIH under Award 5U54CA225088-03; in part by the University of the Basque Country (UPV/EHU) under Grant GIU19/027; in part by Ministerio de Ciencia, Innovación y Universidades, MCIN/AEI/10.13039/501100011033, under Grant PID2021-126701OB-I00; in part by The Francis Crick Institute which receives its core funding from Cancer Research U.K. under Grant FC001999; in part by the U.K. Medical Research Council under Grant FC001999; in part by the Wellcome Trust under Grant FC001999; and in part by the Frederick National Laboratory for Cancer Research under NIH Contract 75N91019D00024.

## Appendix

The original challenge leaderboard, which initially ranked the methods based on AP-75 performance, is presented in Table V. For a detailed breakdown analysis of matching-based metrics per mitochondria category, we refer to Table VI, which showcases the results of the top-performing submissions from both the participant and baseline methods.

Fig. 9 illustrates visual examples of common segmentation errors made by each participant method. The examples cover all mitochondria categories and tissues, allowing for a visual inspection of the errors made by different methods.

Additionally, to provide a comprehensive understanding of the associations per mitochondria category (small, medium, and large), we present the distribution of associations in Fig. 10 for the best submissions among all participant methods.

## References

[1]. Schubert PJ, Dorkenwald S, Januszewski M, Jain V, and Kornfeld J, “Learning cellular morphology with neural networks,” Nature Commun, vol. 10, no. 1, Jun. 2019.

[2]. Kasahara T et al. , “Depression-like episodes in mice harboring mtDNA deletions in paraventricular thalamus,” Mol. Psychiatry, vol. 21, no. 1, pp. 39–48, Jan. 2016. [PubMed: 26481320]

[3]. Zeviani M and Di Donato S, “Mitochondrial disorders,” Brain, vol. 127, no. 10, pp. 2153–2172, 2004. [PubMed: 15358637]

[4]. Motta A et al. , “Dense connectomic reconstruction in layer 4 of the somatosensory cortex,” Science, vol. 366, no. 6469, Nov. 2019, Art. no. eaay3134. [PubMed: 31649140]

[5]. Lucchi A, Smith K, Achanta R, Knott G, and Fua P, “Supervoxel-based segmentation of mitochondria in EM image stacks with learned shape features,” IEEE Trans. Med. Imag, vol. 31, no. 2, pp. 474–486, Feb. 2012.

[6]. Kasthuri N et al. , “Saturated reconstruction of a volume of neocortex,” Cell, vol. 162, no. 3, pp. 648–661, Jul. 2015, doi: 10.1016/j.cell.2015.06.054. [PubMed: 26232230]

[7]. Casser V, Kang K, Pfister H, and Haehn D, “Fast mitochondria detection for connectomics,” in Proc. Med. Imag. Deep Learn, 2020, pp. 111–120.

[8]. SNEMI3D EM Segmentation Challenge and Dataset. Accessed: Jul. 5, 2023. [Online]. Available: [https://snemi3d.grand-challenge.org/](https://snemi3d.grand-challenge.org/)

[9]. Schmidt U, Weigert M, Broaddus C, and Myers G, “Cell detection with star-convex polygons,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI). Cham, Switzerland: Springer, 2018, pp. 265–273.

[10]. Weigert M, Schmidt U, Haase R, Sugawara K, and Myers G, “Star-convex polyhedra for 3D object detection and segmentation in microscopy,” in Proc. IEEE Winter Conf. Appl. Comput. Vis. (WACV), Mar. 2020, pp. 3655–3662.

[11]. Stringer C, Wang T, Michaelos M, and Pachitariu M, “Cellpose: A generalist algorithm for cellular segmentation,” Nature Methods, vol. 18, no. 1, pp. 100–106, Jan. 2021. [PubMed: 33318659]

[12]. Everingham M, Van Gool L, Williams CKI, Winn J, and Zisserman W, “The PASCAL Visual Object Classes (VOC) challenge,” Int. J. Comput. Vis, vol. 88, no. 2, pp. 303–338, Sep. 2010.

[13]. Lin T-Y et al., “Microsoft COCO: Common objects in context,” in Proc. Euro. Conf. Comput. Vis. (ECCV). Cham, Switzerland: Springer, 2014, pp. 740–755.

[14]. Wei D et al., “MitoEM dataset: Large-scale 3D mitochondria instance segmentation from EM images,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI). Cham, Switzerland: Springer, 2020, pp. 66–76.

[15]. Kar A, Petit M, Refahi Y, Cerutti G, Godin C, and Traas J, “Bench-marking of deep learning algorithms for 3D instance segmentation of confocal image datasets,” PLoS Comput. Biol, vol. 18, no. 4, Apr. 2022, Art. no. e1009879. [PubMed: 35421081]

[16]. Januszewski M et al. , “High-precision automated reconstruction of neurons with flood-filling networks,” Nature Methods, vol. 15, no. 8, pp. 605–610, Aug. 2018. [PubMed: 30013046]

[17]. Shapson-Coe A et al. , “A connectomic study of a petascale fragment of human cerebral cortex,” bioRxiv, May 2021.

[18]. (2018). Automated Segmentation Mitochondria ER in Cortical Cells. Accessed: Feb. 1, 2023. [Online]. Available: [https://ariadne.ai/case/segmentation/organelles/CorticalCells/](https://ariadne.ai/case/segmentation/organelles/CorticalCells/)

[19]. Dorkenwald S et al. , “Automated synaptic connectivity inference for volume electron microscopy,” Nature Methods, vol. 14, no. 4, pp. 435–442, Apr. 2017. [PubMed: 28250467]

[20]. Smith K, Carleton A, and Lepetit V, “Fast ray features for learning irregular shapes,” in Proc. IEEE 12th Int. Conf. Comput. Vis., Oct. 2009, pp. 397–404.

[21]. Vázquez-Reina A, Gelbart M, Huang D, Lichtman J, Miller E, and Pfister H, “Segmentation fusion for connectomics,” in Proc. Int. Conf. Comput. Vis., Nov. 2011, pp. 177–184.

[22]. Lucchi A, Li Y, Smith K, and Fua P, “Structured image segmentation using kernelized features,” in Proc. Eur. Conf. Comput. Vis. (ECCV). Cham, Switzerland: Springer, 2012, pp. 400–413.

[23]. Lucchi A et al. , “Learning structured models for segmentation of 2-D and 3-D imagery,” IEEE Trans. Med. Imag, vol. 34, no. 5, pp. 1096–1110, May 2015.

[24]. Oztel I, Yolcu G, Ersoy I, White T, and Bunyak F, “Mitochondria segmentation in electron microscopy volumes using deep convolutional neural network,” in Proc. IEEE Int. Conf. Bioinf. Biomed. (BIBM), Nov. 2017, pp. 1195–1200.

[25]. Cheng H-C and Varshney A, “Volume segmentation using convolutional neural networks with limited training data,” in Proc. IEEE Int. Conf. Image Process. (ICIP), Sep. 2017, pp. 590–594.

[26]. Franco-Barranco D, Muáoz-Barrutia A, and Arganda-Carreras I, “Stable deep neural network architectures for mitochondria segmentation on electron microscopy volumes, Neuroinformatics, vol. 20, no. 2, pp. 437–450, Apr. 2022. [PubMed: 34855126]

[27]. Liu J, Li W, Xiao C, Hong B, Xie Q, and Han H, “Automatic detection and segmentation of mitochondria from SEM images using deep neural network,” in Proc. 40th Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC), Jul. 2018, pp. 628–631.

[28]. He K, Gkioxari G, Dollár P, and Girshick R, “Mask R-CNN,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Oct. 2017, pp. 2961–2969.

[29]. Xiao C et al. , “Automatic mitochondria segmentation for EM data using a 3D supervised convolutional network,” Frontiers Neuroanatomy, vol. 12, p. 92, Nov. 2018.

[30]. Zhang L et al. , “Altered brain energetics induces mitochondrial fission arrest in Alzheimer’s disease,” Sci. Rep, vol. 6, Jan. 2016, Art. no. 18725. [PubMed: 26729583]

[31]. Silversmith W, Bae JA, Li PH, and Wilson A, “Kimimaro: Skeletonize densely labeled 3D image segmentations,” Sep. 2021.

[32]. Li M, Chen C, Liu X, Huang W, Zhang Y, and Xiong Z, “Advanced deep networks for 3D mitochondria instance segmentation,” in Proc. IEEE 19th Int. Symp. Biomed. Imag. (ISBI), Mar. 2022, pp. 1–5.

[33]. Li Z, Chen X, Zhao J, and Xiong Z, “Contrastive learning for mitochondria segmentation,” in Proc. 43rd Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC), Nov. 2021, pp. 3496–3500.

[34]. Conrad R and Narayan K, “Instance segmentation of mitochondria in electron microscopy images with a generalist deep learning model trained on a diverse dataset,” Cell Syst., vol. 14, no. 1, pp. 58–71, Jan. 2023. [PubMed: 36657391]

[35]. Nightingale L et al. , “Automatic instance segmentation of mitochondria in electron microscopy data,” bioRxiv, May 2021.

[36]. Ronneberger O, Fischer P, and Brox T, “U-Net: Convolutional networks for biomedical image segmentation,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI). Cham, Switzerland: Springer, 2015, pp. 234–241.

[37]. Meyer F, “Topographic distance and watershed lines,” Signal Process., vol. 38, no. 1, pp. 113–125, Jul. 1994.

[38]. Clevert D, Unterthiner T, and Hochreiter S, “Fast and accurate deep network learning by exponential linear units (ELUs),” in Proc. 4th Int. Conf. Learn. Represent. (ICLR), 2016, pp. 1–14.

[39]. Franco-Barranco D, Andrés-San Román JA, Gómez-Gálvez P, Escudero LM, Muñoz-Barrutia A, and Arganda-Carreras I, “BiaPy: A ready-to-use library for bioimage analysis pipelines,” in Proc. IEEE 20th Int. Symp. Biomed. Imag. (ISBI), Apr. 2023, pp. 1–5.

[40]. Lee K, Zung J, Li P, Jain V, and Sebastian Seung H, “Superhuman accuracy on the SNEMI3D connectomics challenge,” 2017, arXiv:1706.00120.

[41]. He T, Zhang Z, Zhang H, Zhang Z, Xie J, and Li M, “Bag of tricks for image classification with convolutional neural networks,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2019, pp. 558–567.

[42]. Lin Z, Wei D, Lichtman J, and Pfister H, “PyTorch connectomics: A scalable and flexible segmentation framework for EM connectomics,” 2021, arXiv:2112.05754.

[43]. Yoo J, Ahn N, and Sohn K-A, “Rethinking data augmentation for image super-resolution: A comprehensive analysis and a new strategy,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2020, pp. 8372–8381.

[44]. Çiçek Ö, Abdulkadir A, Lienkamp SS, Brox T, and Ronneberger O, “3D U-Net: Learning dense volumetric segmentation from sparse annotation,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI). Cham, Switzerland: Springer, 2016, pp. 424–432.

[45]. Deng S, Huang W, Chen C, Fu X, and Xiong Z, “A unified deep learning framework for ssTEM image restoration,” IEEE Trans. Med. Imag, vol. 41, no. 12, pp. 3734–3746, Dec. 2022.

[46]. Funke J et al. , “Large scale image segmentation with structured loss based deep learning for connectome reconstruction,” IEEE Trans. Pattern Anal. Mach. Intell, vol. 41, no. 7, pp. 1669–1680, Jul. 2019. [PubMed: 29993708]

[47]. He K, Fan H, Wu Y, Xie S, and Girshick R, “Momentum contrast for unsupervised visual representation learning,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2020, pp. 9726–9735.

[48]. Chen T, Kornblith S, Norouzi M, and Hinton G, “A simple framework for contrastive learning of visual representations,” in Proc. Int. Conf. Mach. Learn. (ICML), 2020, pp. 1597–1607.

[49]. Wolf S et al. , “The Mutex Watershed and its objective: Efficient, parameter-free graph partitioning,” IEEE Trans. Pattern Anal. Mach. Intell, vol. 43, no. 10, pp. 3724–3738, Oct. 2021. [PubMed: 32175858]

[50]. Pape C, Beier T, Li P, Jain V, Bock DD, and Kreshuk A, “Solving large multicut problems for connectomics via domain decomposition,” in Proc. IEEE Int. Conf. Comput. Vis. Workshops (ICCVW), Oct. 2017, pp. 1–10.

[51]. Cheng B et al., “Panoptic-DeepLab: A simple, strong, and fast baseline for bottom-up panoptic segmentation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2020, pp. 12472–12482.

[52]. He K, Zhang X, Ren S, and Sun J, “Deep residual learning for image recognition,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2016, pp. 770–778.

[53]. Conrad R and Narayan K, “CEM500K, a large-scale heterogeneous unlabeled cellular electron microscopy image dataset for deep learning,” eLife, vol. 10, Apr. 2021, Art. no. e65894. [PubMed: 33830015]

[54]. Crouse DF, “On implementing 2D rectangular assignment algorithms,” IEEE Trans. Aerosp. Electron. Syst, vol. 52, no. 4, pp. 1679–1696, Aug. 2016.

[55]. Szegedy C et al., “Going deeper with convolutions,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2015, pp. 1–9.

[56]. Spiers H et al. , “Deep learning for automatic segmentation of the nuclear envelope in electron microscopy data, trained with volunteer segmentations,” Traffic, vol. 22, no. 7, pp. 240–253, Jul. 2021. [PubMed: 33914396]

[57]. Wang J et al. , “Deep high-resolution representation learning for visual recognition,” IEEE Trans. Pattern Anal. Mach. Intell, vol. 43, no. 10, pp. 3349–3364, Oct. 2021. [PubMed: 32248092]

[58]. Wang H, Xian M, and Vakanski A, “Bending loss regularized network for nuclei segmentation in histopathology images,” in Proc. IEEE 17th Int. Symp. Biomed. Imag. (ISBI), Apr. 2020, pp. 1–5.

[59]. Jena R et al., “Beyond mAP: Towards better evaluation of instance segmentation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2023, pp. 11309–11318.

[60]. Liu X, Hu B, Huang W, Zhang Y, and Xiong Z, “Efficient biomedical instance segmentation via knowledge distillation,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI). Cham, Switzerland: Springer, 2022, pp. 14–24.

[61]. Chen Q, Li M, Li J, Hu B, and Xiong Z, “Mask rearranging data augmentation for 3D mitochondria segmentation,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI). Cham, Switzerland: Springer, 2022, pp. 36–46.

[62]. Huang W, Liu X, Cheng Z, Zhang Y, and Xiong Z, “Domain adaptive mitochondria segmentation via enforcing inter-section consistency,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI). Cham, Switzerland: Springer, 2022, pp. 89–98.

[63]. Dorkenwald S et al. , “FlyWire: Online community for whole-brain connectomics,” Nature Methods, vol. 19, no. 1, pp. 119–128, Jan. 2022. [PubMed: 34949809]

![](images/page_24_image_6.jpg)

![](images/page_24_image_7.jpg)

![](images/page_24_image_8.jpg)

(a)

![](images/page_24_image_10.jpg)

![](images/page_24_image_11.jpg)

Fig. 1.

Common annotation errors in the initial MitoEM dataset [14] (v1): (a) organelles that look similar to mitochondria and where often false positives are created, (b) false merges of mitochondrion, and (c) incomplete segmentation. Those errors were fixed after another round of expert proofreading (v2).

![](images/page_25_image_6.jpg)

Fig. 2. Visualization of MitoEM-H and MitoEM-R datasets splitting categories based on cable length. From left to right: original 3D EM images, and their corresponding meshes of small $( \mathrm { l e n g t h } \leq 1 \mu \mathrm { m } )$ , medium $( 1 \mu \mathrm { m } < \mathrm { l e n g t h } < 4 \mu \mathrm { m } )$ , and large $( \mathrm { l e n g t h } \geq 4 \mu \mathrm { m } )$ mitochondria of human (top) and rat tissue (bottom).

![](images/page_26_image_6.jpg)

Fig. 3.

Processing pipelines of our open-source baseline methods (U2D-BC/U3D-BC). The model predicts foreground and contour probabilities that are fused to create three inputs for a marker-controlled watershed [37] to produce individual instances.

![](images/page_27_image_6.jpg)

Fig. 4. Synthetic example of mitochondria instance segmentation. Left to right: ground truth instances, same instances color-coded by size (small in red, medium in blue and large in green), model prediction, matching errors (FP in blue and TP in green) and association errors (one-to-one in green, background in blue, over-segmentation in yellow and undersegmentation in magenta).

![](images/page_28_image_6.jpg)

3D visualization of MOAS instances for error inspection. We show the ground truth and segmentation results from the two top-performing models (IIPPR and VIDAR) in one MOAS instance per dataset. Different colors represent different instances.

![](images/page_29_image_6.jpg)

Summary of association errors in MitoEM for the top three methods: IIPPR, VIDAR, and EMBL. The pie charts illustrate the proportions of association errors relative to the ground truth instances. The bar plots below depict the absolute magnitudes of the association errors (left), and the total number of false positives (FP) and false negatives (FN) for each method (right).

![](images/page_30_chart_6.jpg)

Fig. 7.

Split vs. merger instances distribution for the top two methods (VIDAR and IIPPR) on the MitoEM-H (top) and MitoEM-R (bottom) test sets. Each data point represents the number of instances for mitochondria of different lengths, with vertical lines indicating the standard deviation. The size of each data point is proportional to the number of instances within that length bin. Representative instances of various cable lengths are displayed in the middle and connected to their respective bins by dashed lines. The skeleton length is evenly divided into 15 bins and measured in the ground truth instances.

![](images/page_31_chart_6.jpg)

MitoEM-H

![](images/page_31_chart_8.jpg)

![](images/page_31_chart_9.jpg)

MitoEM-R

![](images/page_31_chart_11.jpg)

Fig. 8.

Summary of the absolute number of error types per instance category for the three topperforming methods. The errors shown include cumulative association (i.e., missing, oversegmentation, under-segmentation and many-to-many) errors (on the left) and false negatives (on the right) for each method.

![](images/page_32_image_6.jpg)

g. . Some examples of common segmentation errors by the analyzed methods in small, medium and large mitochondria of MitoEM-H and MitoEM-R tissue from the test set. Every instance is given a unique color. The scale bar represents 0.5 μm.

![](images/page_33_chart_6.jpg)

Fig. 10.

Distribution of types of associations for all participant methods on the MitoEM-H (top) and MitoEM-R (bottom) test sets for small (left), medium (center) and large (right) mitochondria. The methods are ordered from left to right by lowest-to-highest value of AP-75.

ABLE

CONNECTED COMPONENTS, HUA— HUNGARIAN ALGORITHM. (†) REUSE U3D-BC CODE X WATERSHED AND MULTICU DESCENT, HA — HIERARCHICAL AGGLOMERATION, MCWS — MARKER-CONTROLLED WATERSHED, MWSMC — MUTEX WATERSHED AND MULTICUT, CC — ENTROPY, WBCE — WEIGHTED BINARY CROSS-ENTROPY, MSE — MEAN SQUARED ERROR, WMSE — WEIGHTED MSE, SGD — STOCHASTIC GRADIENT OVERVIEW OF THE MitoEM PARTICIPANT METHODS. BASELINE METHODS FROM THE CHALLENGE ORGANIZERS ARE ALSO SHOWN (MARKED WITH \*). CE — CROSS

| Method | Avcaoildaeble | arcMhiotedcetlure | sIhnappuet | fuLncotsison | Optimizer | Comnneethctoidvity | Pre-/post-processing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VIDAR [32] | ✓ | Residual U-Net | 3D | WBCE | Adam | HA | Denoising as pre-processing |
| IIPPR | ✓(t) | Residual U-Net | 3D | BCE+Dice | Adam | MCWS | Ensemble+Blending inference, size filtering |
| U3D-BC* | ✓ | Residual U-Net | 3D | BCE+Dice | SGD | MCWS | Aggressive DA |
| U2D-BC* | ✓ | U-Net | 2D | BCE | SGD | MCWS | Aggressive DA+YZ-Filtering |
| VGG [33] |  | U-Net | 3D | CE+Contrastive | SGD | MCWS | None |
| EMBL | ✓ | U-Net | 3D | Dice | Adam | MWSMC | None |
| CEM-PDL [34] | ✓ | Panoptic-DeepLab | 2D | WBCE+MSE | AdamW | HUA | CEM500K pretraining, Z-filtering… |
| FCI [35] | ✓ | U-Net | 3D | Dice | Adam | MCWS | Tri-axis prediction |
| ABCS |  | U-Net | 3D | Dice | Adam | CC | Ensemble |
| H2RNet |  | Hybrid-HRNet | 2D | WMSE | Adam | MCWS | Morphological closing, size filtering |

TABLE II

AP-BASED, MATCHING-BASED AND ASSOCIATION-BASED METRICS EVALUATION OF THE SYNTHETIC EXAMPLE OF Fig. 4. ASSOCIATION METRICS ARE EXPRESSED IN %

<table><tr><td colspan="2"></td><td>Small</td><td>Medium</td><td>Large</td><td>Total</td></tr><tr><td>AP-based</td><td>AP-75 ↑</td><td>0.51</td><td>0.44</td><td>0.00</td><td>0.22</td></tr><tr><td rowspan="3">Matching metrics</td><td>Precision ↑</td><td>0.06</td><td>0.67</td><td>0.00</td><td>0.12</td></tr><tr><td>Recall ↑</td><td>0.50</td><td>0.67</td><td>0.00</td><td>0.50</td></tr><tr><td>Accuracy ↑</td><td>0.05</td><td>0.50</td><td>0.00</td><td>0.10</td></tr><tr><td rowspan="6">Association metrics</td><td>One-to-one ↑</td><td>50.0</td><td>66.7</td><td>0.00</td><td>50.0</td></tr><tr><td>Missing ↓</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr><tr><td>Over-segmentation ↓</td><td>0.00</td><td>0.00</td><td>100</td><td>16.7</td></tr><tr><td>Under-segmentation ↓</td><td>50.0</td><td>33.3</td><td>0.00</td><td>33.3</td></tr><tr><td>Many-to-many ↓</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr><tr><td>Background ↓</td><td></td><td>一</td><td></td><td>65.4</td></tr></table>

TABLE III

MATCHING-BASED METRICS OF ALL METHODS ON THE MitoEM CHALLENGE LEADERBOARD. THE RANKINGS PRESENTED IN THIS TABLE ARE ORDERED BY OVERALL ACCURACY, THUS DIFFERING FROM THE ORIGINAL CHALLENGE LEADERBOARD, AS DISCUSSED IN THE MANUSCRIPT. THE BASELINE METHODS FROM THE CHALLENGE ORGANIZERS (MARKED WITH \*) ARE SHOWN BUT NOT INCLUDED IN THE RANKING. THE BEST SCORES ARE SHOWN IN BOLD

<table><tr><td rowspan="2">Method</td><td rowspan="2">Rank</td><td colspan="3">MitoEM-H</td><td colspan="4">MitoEM-R</td></tr><tr><td>Prec.↑</td><td>Rec.↑</td><td>Acc.↑</td><td>Prec.↑</td><td>Rec.↑</td><td>Acc.↑</td><td>Total Acc.</td></tr><tr><td>IIPPR</td><td>1</td><td>0.814</td><td>0.913</td><td>0.755</td><td>0.824</td><td>0.943</td><td>0.785</td><td>0.770</td></tr><tr><td>VIDAR</td><td>2</td><td>0.785</td><td>0.926</td><td>0.739</td><td>0.638</td><td>0.948</td><td>0.616</td><td>0.678</td></tr><tr><td>U3D-BC*</td><td></td><td>0.706</td><td>0.916</td><td>0.663</td><td>0.663</td><td>0.913</td><td>0.623</td><td>0.643</td></tr><tr><td>EMBL</td><td>3</td><td>0.740</td><td>0.879</td><td>0.672</td><td>0.637</td><td>0.906</td><td>0.597</td><td>0.635</td></tr><tr><td>VGG</td><td>4</td><td>0.658</td><td>0.911</td><td>0.619</td><td>0.697</td><td>0.905</td><td>0.649</td><td>0.634</td></tr><tr><td>CEM-PDL</td><td>5</td><td>0.734</td><td>0.794</td><td>0.617</td><td>0.721</td><td>0.860</td><td>0.645</td><td>0.631</td></tr><tr><td>FCI</td><td>6</td><td>0.741</td><td>0.754</td><td>0.596</td><td>0.669</td><td>0.771</td><td>0.558</td><td>0.577</td></tr><tr><td>H2RNet</td><td>7</td><td>0.636</td><td>0.698</td><td>0.499</td><td>0.709</td><td>0.811</td><td>0.608</td><td>0.554</td></tr><tr><td>ABCS</td><td>8</td><td>0.628</td><td>0.766</td><td>0.526</td><td>0.675</td><td>0.694</td><td>0.520</td><td>0.523</td></tr><tr><td>U2D-BC*</td><td></td><td>0.435</td><td>0.925</td><td>0.420</td><td>0.354</td><td>0.911</td><td>0.342</td><td>0.381</td></tr></table>

ABLE I

COLLECTIVELY ADD UP TO 100%. THE BEST SCORES ARE INDICATED IN BOLD ALL PREDICTED INSTANCES, WHILE THE REMAINING ASSOCIATION VALUES ARE CALCULATED RELATIVE TO THE NUMBER OF GROUND TRUTH INSTANCES AND ‘OVER-SEGMENTATION’, ‘UNDER-SEGMENTATION’, AND ‘MANY-TO-MANY’ ASSOCIATIONS, RESPECTIVELY. THE ‘BACKGROUND’ PERCENTAGE IS CALCULATED RELATIVE TO WITH \*) ARE SHOWN BUT NOT INCLUDED IN THE RANKING. THE TERMS ‘CORRECT’, ‘MISSING’, ‘OVER’, ‘UNDER’, AND ‘MANY’ REPRESENT ‘ONE-TO-ONE’, ‘MISSING’, ASSOCIATION-BASED METRICS (IN %) OF ALL METHODS ON THE MitoEM CHALLENGE LEADERBOARD. BASELINE METHODS FROM CHALLENGE ORGANIZERS (MARKED

<table><tbody><tr><td rowspan="2"></td><td rowspan="2">Accuracy</td><td></td><td></td><td>MitoE</td><td>M-H</td><td></td><td></td><td></td><td></td><td>MitoE</td><td>M-R</td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Method</td><td>Rank</td><td>Correct↑</td><td>Missing↓</td><td>Over↓</td><td>Under↓</td><td>Many↓</td><td>Back↓</td><td>Correct↑</td><td>Missing↓</td><td>Over↓</td><td>Under↓</td><td>Many↓</td><td>Back↓</td></tr><tr><td>IIPPR</td><td>1</td><td>93.07</td><td>1 .93</td><td>1.99</td><td>2.87</td><td>0. 1 4</td><td>8.48</td><td>94.92</td><td>0.4 1</td><td>2.97</td><td>1 .66</td><td>0.04</td><td>5 .25</td></tr><tr><td>VIDAR</td><td>2</td><td>92.6 1</td><td>1 .89</td><td>3 .62</td><td>1.76</td><td>0.12</td><td>1 1 .77</td><td>93 .89</td><td>0.46</td><td>3 .98</td><td>1 .52</td><td>0. 1 4</td><td>24.39</td></tr><tr><td>U3D-BC*</td><td></td><td>9 1 .82</td><td>1 .22</td><td>4. 1 0</td><td>2.65</td><td>0.2 1</td><td>1 7.43</td><td>90.95</td><td>0.5 1</td><td>4.97</td><td>4.07</td><td>0.50</td><td>1 5 .26</td></tr><tr><td>EMBL</td><td>3</td><td>87.55</td><td>3 .39</td><td>4.89</td><td>3 .77</td><td>0.39</td><td>1 0.22</td><td>79.62</td><td>1 .3 8</td><td>1 7.0</td><td>1.17</td><td>0.8 1</td><td>6.62</td></tr><tr><td>VGG</td><td>4</td><td>90.82</td><td>0.78</td><td>4. 1 6</td><td>3 .86</td><td>0.3 8</td><td>22.46</td><td>90.67</td><td>0.55</td><td>3 .67</td><td>4.75</td><td>0.37</td><td>1 5 .54</td></tr><tr><td>CEM-PDL</td><td>5</td><td>89.4</td><td>3 .32</td><td>2.96</td><td>4.05</td><td>0.26</td><td>7.98</td><td>88.05</td><td>0.62</td><td>6.32</td><td>4.2 1</td><td>0.80</td><td>7.28</td></tr><tr><td>FCI</td><td>6</td><td>85 .23</td><td>7.5 1</td><td>3 .09</td><td>3 .9 1</td><td>0.26</td><td>5 .87</td><td>84.86</td><td>1 .84</td><td>5 .49</td><td>6.94</td><td>1 .04</td><td>5 .36</td></tr><tr><td>H2RNet</td><td>7</td><td>79.88</td><td>7.07</td><td>8.49</td><td>4. 1 0</td><td>0.45</td><td>5.35</td><td>84.54</td><td>1 .43</td><td>5 .8 1</td><td>7.03</td><td>1 . 1 9</td><td>3.85</td></tr><tr><td>ABCS</td><td>8</td><td>76.02</td><td>2.65</td><td>3 .47</td><td>1 6.9</td><td>0.97</td><td>1 8. 1</td><td>67.76</td><td>0.74</td><td>2.76</td><td>25 .62</td><td>3 . 1 2</td><td>1 0.76</td></tr><tr><td>U2D-BC*</td><td></td><td>9 1 .32</td><td>0.32</td><td>6. 1 0</td><td>2.05</td><td>0.2 1</td><td>49.05</td><td>88.6</td><td>0.09</td><td>7. 1 5</td><td>3 .43</td><td>0.73</td><td>52.02</td></tr></tbody></table>

ABLE

ORGANIZERS (MARKED WITH \*) ARE DISPLAYED BUT WERE NOT INCLUDED IN THE RANKING FROM THOSE PRESENTED IN THE PRESENT MANUSCRIPT DUE TO THE MODIFICATION OF THE EVALUATION METRIC. THE BASELINE METHODS FROM THE CHALLENGE WITH THE HIGHEST SCORES DISPLAYED IN BOLD. THE RANKINGS PRESENTED IN THIS TABLE ALIGN WITH THE ORIGINAL CHALLENGE LEADERBOARD, BUT DEVIATE THE MitoEM CHALLENGE LEADERBOARD AS ANNOUNCED AT THE WORKSHOP AT ISBI 2021. THE METHODS ARE RANKED ACCORDING TO THEIR AP-75 SCORES,

<table><tr><td rowspan="2">Method</td><td rowspan="2">AP-75 Rank</td><td colspan="4">MitoEM-H</td><td colspan="4">MitoEM-R</td><td rowspan="2">Overal 1</td></tr><tr><td>Small</td><td>Medium</td><td>Large</td><td>All</td><td>Small</td><td>Medium</td><td>Large</td><td>All</td></tr><tr><td>VIDAR</td><td>1</td><td>0.835</td><td>0.905</td><td>0.420</td><td>0.827</td><td>0.727</td><td>0.955</td><td>0.550</td><td>0.850</td><td>0.839</td></tr><tr><td>IIPPR</td><td>2</td><td>0.807</td><td>0.884</td><td>0.328</td><td>0.796</td><td>0.815</td><td>0.941</td><td>0.517</td><td>0.842</td><td>0.819</td></tr><tr><td>U3D-BC*</td><td></td><td>0.799</td><td>0.885</td><td>0.331</td><td>0.790</td><td>0.780</td><td>0.896</td><td>0.505</td><td>0.811</td><td>0.801</td></tr><tr><td>VGG</td><td>3</td><td>0.794</td><td>0.854</td><td>0.333</td><td>0.786</td><td>0.788</td><td>0.885</td><td>0.425</td><td>0.790</td><td>0.788</td></tr><tr><td>EMBL</td><td>4</td><td>0.783</td><td>0.837</td><td>0.389</td><td>0.762</td><td>0.773</td><td>0.896</td><td>0.444</td><td>0.779</td><td>0.771</td></tr><tr><td>U2D-BC*</td><td></td><td>0.741</td><td>0.885</td><td>0.349</td><td>0.779</td><td>0.623</td><td>0.879</td><td>0.433</td><td>0.751</td><td>0.765</td></tr><tr><td>CEM-PDL</td><td>5</td><td>0.642</td><td>0.742</td><td>0.249</td><td>0.644</td><td>0.730</td><td>0.834</td><td>0.194</td><td>0.674</td><td>0.659</td></tr><tr><td>ABCS</td><td>7</td><td>0.655</td><td>0.669</td><td>0.295</td><td>0.636</td><td>0.709</td><td>0.586</td><td>0.304</td><td>0.572</td><td>0.604</td></tr><tr><td>FCI</td><td>6</td><td>0.610</td><td>0.745</td><td>0.345</td><td>0.620</td><td>0.598</td><td>0.710</td><td>0.270</td><td>0.582</td><td>0.601</td></tr><tr><td>H2RNet</td><td>8</td><td>0.574</td><td>0.541</td><td>0.216</td><td>0.474</td><td>0.656</td><td>0.764</td><td>0.260</td><td>0.605</td><td>0.540</td></tr></table>

ABLE V

ESPECTIVEL ORGANIZERS (MARKED WITH \*) ARE SHOWN BUT NOT INCLUDED IN THE RANKING. BOLD AND UNDERLINED NUMBERS DENOTE THE 1ST AND 2ND SCORES, MATCHING-BASED METRICS OF ALL METHODS ON THE MitoEM CHALLENGE LEADERBOARD PER CATEGORY. THE BASELINE METHODS FROM THE CHALLENGE

<table><tr><td rowspan="2">Method</td><td rowspan="2">Accuracy Rank</td><td colspan="4">MitoEM-H</td><td colspan="3">MitoEM-R</td></tr><tr><td>Category</td><td>Precision ↑</td><td>Recall ↑</td><td>Accuracy ↑</td><td>Precision ↑</td><td>Recall ↑</td><td>Accuracy ↑</td></tr><tr><td>IIPPR</td><td>1</td><td>large</td><td>0.148</td><td>0.543</td><td>0.132</td><td>0.397</td><td>0.779</td><td>0.357</td></tr><tr><td rowspan="5">VIDAR</td><td></td><td>medium</td><td>0.930</td><td>0.934</td><td>0.872</td><td>0.969</td><td>0.967</td><td>0.938</td></tr><tr><td></td><td>small</td><td>0.811</td><td>0.910</td><td>0.750</td><td>0.753</td><td>0.938</td><td>0.717</td></tr><tr><td>2</td><td>large</td><td>0.172</td><td>0.549</td><td>0.151</td><td>0.353</td><td>0.794</td><td>0.323</td></tr><tr><td></td><td>medium</td><td>0.916</td><td>0.946</td><td>0.870</td><td>0.961</td><td>0.974</td><td>0.936</td></tr><tr><td></td><td>small</td><td>0.758</td><td>0.924</td><td>0.713</td><td>0.362</td><td>0.933</td><td>0.353</td></tr><tr><td rowspan="2">U3D-BC*</td><td></td><td>large</td><td>0.131</td><td>0.537</td><td>0.118</td><td>0.268</td><td>0.763</td><td>0.247</td></tr><tr><td></td><td>medium</td><td>0.890</td><td>0.933</td><td>0.836</td><td>0.936</td><td>0.934</td><td>0.878</td></tr><tr><td rowspan="3">EMBL</td><td>3</td><td>small</td><td>0.662</td><td>0.917</td><td>0.625</td><td>0.479</td><td>0.910</td><td>0.457</td></tr><tr><td></td><td>large</td><td>0.108</td><td>0.549</td><td>0.099</td><td>0.231</td><td>0.725</td><td>0.212</td></tr><tr><td></td><td>medium</td><td>0.853</td><td>0.905</td><td>0.783</td><td>0.786</td><td>0.940</td><td>0.748</td></tr><tr><td rowspan="3">VGG</td><td>4</td><td>small</td><td>0.756</td><td>0.871</td><td>0.680</td><td>0.629</td><td>0.878</td><td>0.578</td></tr><tr><td></td><td>large</td><td>0.109</td><td>0.506</td><td>0.099</td><td>0.323</td><td>0.708</td><td>0.285</td></tr><tr><td></td><td>medium</td><td>0.884</td><td>0.915</td><td>0.818</td><td>0.938</td><td>0.927</td><td>0.873</td></tr><tr><td rowspan="3">CEM-PDL</td><td>5</td><td>small</td><td>0.603</td><td>0.922</td><td>0.574</td><td>0.494</td><td>0.919</td><td>0.473</td></tr><tr><td></td><td>large</td><td>0.164</td><td>0.427</td><td>0.134</td><td>0.232</td><td>0.519</td><td>0.191</td></tr><tr><td></td><td>medium</td><td>0.834</td><td>0.849</td><td>0.727</td><td>0.900</td><td>0.901</td><td>0.819</td></tr><tr><td rowspan="3">FCI</td><td>6</td><td>small</td><td>0.711</td><td>0.768</td><td>0.585</td><td>0.652</td><td>0.878</td><td>0.597</td></tr><tr><td></td><td>large</td><td>0.167</td><td>0.470</td><td>0.141</td><td>0.229</td><td>0.540</td><td>0.191</td></tr><tr><td></td><td>medium</td><td>0.821</td><td>0.831</td><td>0.703</td><td>0.833</td><td>0.813</td><td>0.699</td></tr><tr><td rowspan="4">H2RNet</td><td></td><td>small</td><td>0.733</td><td>0.709</td><td>0.564</td><td>0.624</td><td>0.741</td><td>0.513</td></tr><tr><td>7</td><td>large</td><td>0.117</td><td>0.341</td><td>0.096</td><td>0.214</td><td>0.515</td><td>0.178</td></tr><tr><td></td><td>medium</td><td>0.580</td><td>0.692</td><td>0.461</td><td>0.865</td><td>0.852</td><td>0.752</td></tr><tr><td>small</td><td></td><td>0.734</td><td>0.715</td><td>0.568</td><td>0.733</td><td>0.812</td><td>0.626</td></tr><tr><td>ABCS</td><td>8</td><td>large</td><td>0.134</td><td>0.537</td><td>0.120</td><td>0.381</td><td>0.548</td><td>0.290</td></tr></table>

<table><tr><td rowspan="2">Method</td><td rowspan="2">Accuracy Rank</td><td colspan="4">MitoEM-H</td><td colspan="3">MitoEM-R</td></tr><tr><td>Category</td><td>Precision ↑</td><td>Recall ↑</td><td>Accuracy ↑</td><td>Precision ↑</td><td>Recall ↑</td><td>Accuracy ↑</td></tr><tr><td rowspan="5">U2D-BC*</td><td></td><td>medium</td><td>0.776</td><td>0.787</td><td>0.641</td><td>0.808</td><td>0.684</td><td>0.588</td></tr><tr><td></td><td>small</td><td>0.592</td><td>0.758</td><td>0.498</td><td>0.556</td><td>0.784</td><td>0.482</td></tr><tr><td></td><td>large</td><td>0.166</td><td>0.530</td><td>0.145</td><td>0.213</td><td>0.708</td><td>0.196</td></tr><tr><td></td><td>medium</td><td>0.865</td><td>0.937</td><td>0.818</td><td>0.906</td><td>0.930</td><td>0.848</td></tr><tr><td></td><td>small</td><td>0.328</td><td>0.929</td><td>0.320</td><td>0.137</td><td>0.936</td><td>0.135</td></tr></table>