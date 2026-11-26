Published in final edited form as: IEEE Trans Med Imaging. 2024 January ; 43(1): 529–541. doi:10.1109/TMI.2023.3312524.

# Clinically-Inspired Multi-Agent Transformers for Disease Trajectory Forecasting From Multimodal Data

**Huy Hoang Nguyen**, Research Unit of Health Sciences and Technology, University of Oulu, 90220 Oulu, Finland

**Matthew B. Blaschko**,

Center for Processing Speech and Images, KU Leuven, 3000 Leuven, Belgium

**Simo Saarakkala**,

Research Unit of Health Sciences and Technology, University of Oulu, 90220 Oulu, Finland; Department of Diagnostic Radiology, Oulu University Hospital, 90220 Oulu, Finland

**Aleksei Tiulpin [Member, IEEE]**

Research Unit of Health Sciences and Technology, University of Oulu, 90220 Oulu, Finland; Neurocenter Oulu, Oulu University Hospital, 90220 Oulu, Finland

## Abstract

Deep neural networks are often applied to medical images to automate the problem of medical diagnosis. However, a more clinically relevant question that practitioners usually face is how to predict the future trajectory of a disease. Current methods for prognosis or disease trajectory forecasting often require domain knowledge and are complicated to apply. In this paper, we formulate the prognosis prediction problem as a one-to-many prediction problem. Inspired by a clinical decision-making process with two agents–a radiologist and a general practitioner – we predict prognosis with two transformer-based components that share information with each other. The first transformer in this framework aims to analyze the imaging data, and the second one leverages its internal states as inputs, also fusing them with auxiliary clinical data. The temporal nature of the problem is modeled within the transformer states, allowing us to treat the forecasting problem as a multi-task classification, for which we propose a novel loss. We show the effectiveness of our approach in predicting the development of structural knee osteoarthritis changes and forecasting Alzheimer’s disease clinical status directly from raw multi-modal data. The proposed method outperforms multiple state-of-the-art baselines with respect to performance and calibration, both of which are needed for real-world applications. An open-source implementation of our method is made publicly available at [https://github.com/Oulu-IMEDS/CLIMATv2](https://github.com/Oulu-IMEDS/CLIMATv2).

## Keywords

Deep Learning; knee; osteoarthritis; prognosis prediction

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work is licensed under a Creative Commons Attribution 4.0 License. For more information, see [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Corresponding author: Huy Hoang Nguyen. huy.nguyen@oulu.fi.</span></small>

## I. Introduction

RECENT developments in Machine Learning (ML) suggest that it is soon to be tightly integrated into many fields, including healthcare [1], [2]. One particular subfield of ML Deep Learning (DL) has advanced the most, as it opened the possibility to make predictions from high-dimensional data. In medicine, this impacted the field of radiology, in which highly trained human readers identify pathologies in medical images. The full clinical pipeline, however, aims to assess the condition of a patient as a whole, and eventually prescribe the most relevant treatment for a disease [3], [4]. Using DL in this broad scope by integrating multimodal data has the potential to provide even further advances in medical applications.

Clinical diagnosis is made by specialized treating physicians or general practitioners. These doctors are not radiologists and rather use the services of the latter in decision-making. One of the typical problems that such doctors face is to make a prognosis [5], [6], which can be formalized as disease trajectory forecasting (DTF). This is an especially relevant task in degenerative disorders, often seen in musculoskeletal and nervous systems. This work studies DTF for knee osteoarthritis (OA) – the most common musculoskeletal disorder [7], and Alzheimer’s disease (AD) – the leading cause of dementia [8].

Among all the joints in the body, OA is mostly prevalent in the knee. Knee OA is characterized by the appearance of osteophytes, and the narrowing of joint space [9], which in the clinical setting are usually imaged using X-ray (radiography) [10]. The disease severity is graded according to the Kellgren-Lawrence system [11] from 0 (no OA) to 4 (end-stage OA), or Osteoarthritis Research Society International (OARSI) atlas criteria [12]. Unfortunately, OA is progressive over time (see Figure 2) and no cure has yet been developed for OA. However, diagnosing OA at an early stage may allow the slowing down of the disease, for example using behavioral interventions [13].

Individuals with AD have difficulties with reading, learning, and even performing daily activities. AD is fatally progressive and caused more than 120, 000 deaths in the United States in 2019; however, no effective cure for it has been made available [8]. The benefits of early AD diagnosis are similar to OA – the progression of the disease can be delayed, and patients may be assigned relevant care in a timely manner [14].

In both of the aforementioned fields – OA and AD, there is a lack of studies on prognosis prediction. From an ML perspective, a more conventional setup is to predict whether the patient has the disease at present or a specific point of time in the future [15], [16], [17], [18], [19], [20], [21]. However, prognosis prediction aims to answer whether and how the disease would evolve over time. Furthermore, in a real-life situation, the treating physician makes the prognosis while interacting with a radiologist or other stakeholders who can provide information (e.g. blood tests or radiology reports) about the patient’s condition. This also largely differentiates the diagnostic task from predicting a prognosis.

In this paper, we present an extended version of our earlier work on automatic DTF [22], where we proposed a Clinically-Inspired Multi-Agent Transformers (CLIMAT) framework, aiming to mimic the interaction process between a general practitioner / treating physician and a radiologist. In our system, a radiologist module, consisting of a feature extractor (convolutional neural network; CNN) and a transformer, analyses the input imaging data and then provides an output state of the transformer representing a radiology report to the general practitioner – corresponding module (purely transformer-based). The latter fuses this information with auxiliary patient data, and makes the prognosis prediction. We graphically illustrate the described idea in Figure 1.

Compared to the conference version [22], we have enhanced our framework, such that the module corresponding to the general practitioner does not only perform prognosis, but is also encouraged to make diagnostic predictions consistent with a radiologist module. The earlier version of CLIMAT relies on a simplifying assumption in relation to the independence between the diagnostic label task and non-imaging data. The introduced update helps the framework to expand out of the knee osteoarthritis domain, and be more realistic, thereby allowing our method to be applied in fields where diagnosis could rely on both imaging and non-imaging data. Moreover, we equip the framework with a new loss Calibrated Loss based on Upper Bound (CLUB) – that aims to maintain the performance while improving the calibration of the framework’s predictions. Finally, we have also expanded the application of our framework to the case of AD.

## To summarize, our contributions are the following:

**1.** We propose CLIMATv2, a clinically-inspired transformer-based framework that can learn to forecast disease severity from multi-modal data in an end-to-end manner. The main novelty of our approach is the incorporation of prior knowledge of the decision-making process into the model design.

**2.** We derive the CLUB loss, an upper bound on a temperature-scaled cross-entropy (TCE), and apply it to the DTF problem we have at hand. Experimentally, we show that CLUB provides better calibration and yields similar or better balanced accuracy than the competitive baselines.

**3.** From a clinical perspective, our results show the feasibility to perform finegrained prognosis of knee OA and AD directly from raw multi-modal 2D and 3D data.

## II. Related Work

## A. Knee Osteoarthritis Prognosis

The attention of the literature has gradually been shifting from diagnosing the current OA severity of a knee to predicting whether degenerative changes will happen within a specified time frame. While some studies [15], [16], [17] aimed to predict whether knee OA progresses within a specified duration, others [18], [19] tried to predict if a patient will undergo a total knee replacement (TKR) surgery at some point in the future. However, the common problem of the aforementioned studies is that the scope of knee OA progression is limited to a single period of time or outcome, which substantially differentiates our work from the prior art.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>In the sequel we write general practitioner, which, however, does not restrict our modeling approach.</span></small>

## B. Alzheimer’s Disease Prognosis

Compared to the field of OA, a variety of approaches have been proposed to process longitudinal data in the AD field. Lu et al. [21] utilized a fully-connected network (FCN) to predict AD progression within a time frame of 3 years from magnetic resonance imaging (MRI) and fluorodeoxyglucose positron emission tomography (FDG-PET) scans. Ghazi et al. [23] and Jung et al. [20] used different long-short-term memory (LSTM)-based models to predict AD clinical statuses from scalar MRI biomarkers. Albright et al. [24] took into account various combinations of scalar measures and clinical variables to predict changes in AD statuses using FCNs and recurrent neural networks (RNN). In contrast to the prior art relying on either raw imaging data or scalar measures, our method enables learning from raw imaging scans, imaging-based measurements, and other scalar variables simultaneously. Additionally, whereas FCN and sequential networks were widely used in the literature, we propose to use a transformer-based framework to perform the AD clinical status prognosis task. Furthermore, we use FCN, two well-known sequential models – gated recurrent unit (GRU) and LSTM – as our reference approaches.

## C. Transformers for Vision Tasks

Although originally developed in the field of natural language processing [25], [26], transformer-based architectures have recently been applied also in vision tasks. Dosovitskiy et al. [27] pioneered the use of transformer-based architectures without a CNN for image classification problems. Girdhar et al. [28] and Arnab et al. [29] studied the same family of architectures to perform video recognition tasks. However, Hassani et al. [30] pointed out such pure transformers require a significantly large amount of imaging data to perform well. The reason is that transformers do not have well-informed inductive biases, which are strengths of CNNs. Thus, our method relies on [30] due to medium dataset sizes.

## D. Multimodal Data Processing With Transformers

Transformers have been empirically robust in learning various categories of tasks from sequential data such as text or tabular data [25], [31]. However, in medical imaging, it is common to acquire multiple modalities comprising both raw images (e.g. plain radiographs, MRI, or PET scans) and tabular data, which are challenging for a single transformer. Recent work has shown that multiple transformers are needed to for such multiple modalities [32]. Therefore, similar to our previous version [22], this study adapts the idea of using multiple transformers in our framework to perform DTF from multiple modalities.

## III. Methods

## A. The CLIMAT Framework: A Conceptual Overview

As mentioned earlier, we base our framework on multi-agent decision-making processes in a clinical setting. In many applications, this can be considered information passing between two agents – a radiologist and a general practitioner [33]. While the radiologist specializing in imaging diagnosis is in charge of producing radiology reports, the general practitioner

relies on various modalities including the radiologic findings to forecast the severity of a certain disease. We model such collaboration by the concept presented in Figure 1.

Specifically, the radiologist analyzes a medical image $x _ { 0 }$ (e.g. radiograph or PET image) of a patient to provide an interpretation with rich visual description and annotations, allowing the diagnosis of the current stage $y _ { 0 } ^ { R }$ of the disease. Subsequently, the general practitioner relies on (i) the clinical data m<sub>0</sub> (e.g. questionnaires or symptomatic assessments) with a further interpretation if needed, (ii) the provided radiology report, and (iii) the referenced diagnosis of the radiologist $y _ { 0 } ^ { R }$ to predict the course of the disease $y _ { 0 : T ^ { * } }$

We implement the concept proposed above in the CLIMATv2 framework (see Figure 4 and Section III-B). CLIMATv2 comprises three primary transformer-based blocks– namely Radiologist (R), Context (C), and General Practitioner (P). Firstly, assume that we obtain visual features learned from the imaging data $\boldsymbol { x } _ { 0 } .$ Then, the block R acts as the radiologist to perform visual reasoning from the visual features and predict the current stage $\hat { y } _ { 0 } ^ { R }$ of a disease. The other two blocks are responsible for context extracting and prognosis predicting. As such, the block C aims to extract a context embedding from clinical variables $\boldsymbol { m } _ { 0 } .$ . Subsequently, the block P utilizes the combination of the context embedding and the output states of the block R to forecast the disease trajectory $\hat { y } _ { 0 : T }$

In this work, we have two major upgrades to CLIMATv1 [22]. Firstly, we do not assume anymore that $y _ { 0 }$ and $m _ { 0 }$ are independent, as this does not hold in many medical imaging domains, e.g. for OA [34]. Namely, in the current version of CLIMAT, both the blocks R and P have now been allowed to make diagnosis predictions simultaneously, making sure that the learned embeddings contain information on $y _ { 0 } .$ Furthermore, we encourage their predictions to be consistent with the final module of our model. Secondly, besides performance, in this work, we take into account model calibration, which allows us to gain better insights into the reliability of models’ predictions [35]. To facilitate better calibration within our proposed framework, we propose a novel loss, called CLUB, presented in Section III-C.

## B. Technical Realization

**1) Transformer:** A transformer encoder comprises a stack of L multi-head self-attention layers, whose input is a sequence of vectors $\left\{ \boldsymbol { s } _ { i } \right\} _ { i = 1 } ^ { N }$ where $\pmb { s } _ { i } \in \mathbb { R } ^ { 1 \times C } ,$ and $C$ is the feature size. As such, a transformer is formulated as [25]

$$
\pmb { h } _ { 0 } = [ \pmb { E } _ { [ C L S ] } , s _ { 1 } , \dots , s _ { N } ] + \pmb { E } _ { [ P O S ] } ,\tag{1}
$$

$$
z _ { l - 1 } = \mathrm { M S A } ( \mathrm { L N } ( \pmb { h } _ { l - 1 } ) ) + \pmb { h } _ { l - 1 } ,\tag{2}
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>Hereinafter, we use the terms block and transformer interchangeably.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">IEEE Trans Med Imaging. Author manuscript; available in PMC 2024 February 21.</span></small>

$$
\boldsymbol { h } _ { l } = \mathrm { M L P } ( \mathrm { L N } ( z _ { l - 1 } ) ) + z _ { l - 1 } , \quad l = \{ 1 , . . . , L \}\tag{3}
$$

$$
\bar { h } = h _ { L }\tag{4}
$$

where $E _ { [ C L S ] }$ is a learnable token, $\pmb { E } _ { [ P O S ] }$ is a learnable positional embedding, and h¯ represents features extracted from the last layer. MLP is a multi-layer perceptron (i.e. a fully-connected network), LN is the layer normalization [36], and MSA(·) is a multi-head self-attention (MSA) layer [25]. The self-attention mechanism relies on the learning of query, key, value parameter matrices, denoted by $\pmb { W } _ { l } ^ { Q } ,   \pmb { W } _ { l } ^ { K }$ , and $W _ { l } ^ { V }$ with $l = 1 , . . . , L$ , respectively. Initially, we simultaneously set $Q _ { \mathrm { 0 } } , K _ { \mathrm { 0 } } ,$ and $V _ { \mathrm { 0 } }$ to $h _ { 0 }$ defined in Eq. (1). When iterating through layers $l = 1 , . . . , L _ { \mathrm { i } }$ we update the states as follows

$$
\begin{array} { r } { \pmb { Q } _ { l } = \pmb { Q } _ { l - 1 } \pmb { W } _ { l } ^ { Q } } \\ { \pmb { K } _ { l } = \pmb { K } _ { l - 1 } \pmb { W } _ { l } ^ { K } } \\ { \pmb { V } _ { l } = \pmb { V } _ { l - 1 } \pmb { W } _ { l } ^ { V } } \end{array}\tag{5}
$$

Finally, the self-attention is established thanks to the scaled dot-product function applied to $Q _ { l } , K _ { l ; }$ and $V _ { l _ { 2 } }$ and defined as

$$
\mathrm{Attention}(\boldsymbol{Q}_{l}, \boldsymbol{K}_{l}, \boldsymbol{V}_{l}) = \mathrm{Softmax}\left(\frac{\boldsymbol{Q}_{l} \boldsymbol{K}_{l}^{\mathrm{T}}}{\sqrt{d_{k}}}\right) \boldsymbol{V}_{l},\tag{6}
$$

where $d _ { k }$ is the feature dimension of $\pmb { Q } _ { l } .$ In essence, $Q _ { l } \pmb { K } _ { l } ^ { \mathbb { T } }$ represents the association between all pairs of queries and keys. The normalization based on $d _ { k }$ is critical to address the case where the magnitude of entries in $Q _ { l } K _ { l } ^ { \intercal }$ is too large. The essential part that produces the attention is the utilization of softmax, which allows for the creation of a normalized heatmap over the association of $Q _ { l }$ and $K _ { l } .$ Subsequently, by adding more sets of learnable weights $\pmb { W } _ { l } ^ { Q } , \pmb { W } _ { l } ^ { K } ,$ , and $W _ { l } ^ { V } ,$ we can obtain MSA by concatenating different output heads of attention. Precisely, the MSA mechanism is formulated as follows

$$
\begin{aligned}\mathrm{head}_{l}^{h} &= \mathrm{Attention}(\boldsymbol{Q}_{l}, \boldsymbol{K}_{l}, \boldsymbol{V}_{l}), \quad h = 1, \ldots, H, \\\mathrm{MSA}(\cdot) &= \mathrm{Concat}(\mathrm{head}_{l}^{1}, \ldots, \mathrm{head}_{l}^{H}) \boldsymbol{W}_{l}^{O},\end{aligned}
$$

where $H$ is the number of heads, and $W _ { l } ^ { O }$ represents learning parameters associated with the H output heads.

The three main blocks in our framework are transformer-based networks (see Figure 4). While the blocks R and C have only 1 [CLS] token, the block P can include K [CLS] tokens to allow for multi-target predictions. The hyperparameter K is introduced in the block P to ensure that there are enough output heads for multi-task predictions. We typically set K to 1 or $T   + 1$ . In the case $K = T + 1$ , each output head has a corresponding [CLS] token.

**2) Multimodal Feature Extraction:** Our framework is able to handle multimodal imaging and non-imaging data. As input data can be clinical variables, raw images (i.e. 2D or 3D images), and biomarkers extracted by human experts or specialized software, we have distinct feature extraction modules for different input formats. Specifically, we use the feed-forward network (FFN), 2D-CNN, and 3D-CNN-based architectures for scalar or 1D inputs, 2D, and 3D images, respectively. As such, we pre-define common feature lengths $C _ { X }$ and $C _ { M }$ for all imaging and non-imaging embeddings, respectively. Each FFN-based feature extractor consists of a linear layer, a GELU activation [37], layer normalization [36], and has an output shape of $1 \times C _ { X } { \mathrm { ~ o r ~ } } 1 \times C _ { M }$ depending on the type of input data. In the CNN-based modules, we first unroll their output feature maps into sequences of feature vectors per image super-pixel or super-voxel, then linearly project them into a $C _ { X }$ -dimensional space.

**3) Radiologist Module:** The Radiologist block is a transformer network with $L _ { R }$ layers and is responsible for processing all imaging features previously extracted in Section III-B.2. For the input data preparation, we concatenate all features of different imaging modalities to form a sequence of length N that contains $C _ { X } \mathrm { - d i m e n s i o n a l }$ image representations. Subsequently, we propagate this sequence through the transformer R. To this end, the visual embedding $\bar { \boldsymbol { h } } _ { R } \in \mathbb { R } ^ { ( N \: + \: 1 )   \times \: C _ { X } }$ produced by its last layer serves two purposes: representing radiology reports and visual features for diagnosis predictions. For the former, we subsequently combine $\bar { h } _ { R }$ with non-imaging embeddings to constitute inputs for the General Practitioner block (see Section III-B.5). For the latter, following a common practice in [38], [39], and [40], we perform an average pooling onto $\bar { h } _ { R }$ to generate a $C_{X} - \mathrm{dimensionall}$ vector. Afterward, we pass the resulting vector through an FFN comprised of a linear layer, a GELU activation [37], and a layer normalization [36] to predict the current stage $y _ { 0 } ^ { R }$ of the disorder (see Figure 4).

**4) Clinical Context Embedding Module:** Here, we aim to mimic the comprehension of a general practitioner over different clinical modalities (e.g. questionnaires, extra tests, and risk factors). As such, we take a single [CLS] embedding followed by M clinical vector representations extracted in Section III-B.2 to form the input sequence for the Context block (see Figure 4). The underlying architecture of the block is a transformer-based network. After passing the input sequence through the transformer C with $L _ { c }$ layers, we merely use the first feature vector $\bar { h } _ { C } ^ { 0 }$ of the last feature maps $h _ { L _ { C } }$ as a common contextual token representing all the non-imaging modalities.

**5) General Practitioner Module:** As soon as the contextual token of length $C _ { M }$ is acquired from the Context block, we concatenate N + 1 copies of the token $\bar { h } _ { C } ^ { 0 }$ into the last states $\bar { h } _ { R }$ of the transformer R to generate a sequence of $N + 1$ mixed feature vectors with a feature size of $C _ { X } + C _ { M } .$ . We then process the obtained sequence using Eq. (1) to have the sequence of $\left( K + N + 1 \right)$ feature vectors. Here, we utilize the third transformer-based module to simulate the analysis of the general practitioner over all sources of data for prognosis predictions. Specifically, after passing the input sequence through the transformer $\mathrm { P } _ { z }$ we utilize the first $T + 1$ vector representations of the last layer to forecast the disease severity trajectory $( \widehat { y } _ { 0 } , . . . , \widehat { y } _ { T } )$ . Predicting disease severity at each time point requires a common or distinct FFN, which comprises a layer normalization followed by two fully connected layers separated by a GELU activation [37].

## C. Calibrated Loss Based on Upper Bound for Multi-Task

**1) Motivations and Formulation:** Compared to CLIMATv1 [22], we aim to optimize not only the performance but also the calibration of our model’s predictions. $\mathrm { A s }$ CLIMATv2 simultaneously predicts a sequence of $T + 1$ targets with different difficulties, we treat it as a multi-task predictive model. The temporal information here is contained within the transformer states. Inspired by [41], to harmonize all the tasks, we propose the CLUB loss (abbreviated from Calibrated Loss Upper Bound). However, unlike [41], which relies on the ‘not always true’ assumption that $\frac{1}{\sigma} \sum_{c'} \exp \left( \frac{1}{\sigma^2} f_c(x) \right) = \left( \sum_{c'} \exp \left( f_c(x) \right) \right) \frac{1}{\sigma^2}$ , where $\sigma$ is a noise factor and $f _ { c ^ { \prime } } ( . )$ is the c′-th element of the logits produced by a parametric function $f ,$ we theoretically derive CLUB as an upper bound of temperature-scaled cross-entropy (CE) loss. Consider the t-th task with $t \in \{ 0 . . . T \}$ , let $\mathbf { f } _ { t } = ( f _ { t , 1 } , \ldots , f _ { t , N _ { n } ^ { t } } ) ^ { \top } \in \mathbb { R } ^ { N _ { c } ^ { t } }$ denote predicted logits of CLIMATv2 (i.e. an output of the transformer P) on task $t _ { z }$ where $N _ { c } ^ { t }$ is the number of classes of the t-th target. Let $\boldsymbol { g } _ { t } = ( g _ { t , 1 } , \ldots , g _ { t , N _ { c } ^ { t } } ) ^ { \top } = \exp ( \boldsymbol { f } _ { t } )$ . Similar to [41], we model the affection of noise $\sigma _ { t }$ onto the prediction of $\Gamma y _ { t }$ in the scaled form Softmax $\mathbb { X } \bigg ( \frac { 1 } { \sigma _ { t } ^ { 2 } + \varepsilon } \pmb { f } _ { t } \bigg ) ,$ where $\varepsilon \in \mathbb { R } .$ is needed to ensure the scaled softmax to be valid for all $\sigma _ { t } \in \mathbb { R }$ . For convenience, we temporarily eliminate the t index from all notations. By denoting $\tau = \frac { 1 } { \sigma ^ { 2 } + \varepsilon } \in \mathbb { R } _ { + }$ , we rewrite the scaled softmax as

$$
\mathrm{Softmax}\left( \tau f \right) = \left( \frac{g_{1}^{\tau}}{\sum_{c^{\prime}} g_{c^{\prime}}^{\tau}}, \ldots, \frac{g_{N_{c}}^{\tau}}{\sum_{c^{\prime}} g_{c^{\prime}}^{\tau}} \right)^{\top} \in \left[ 0, 1 \right]^{N_{c}},\tag{7}
$$

where $c , c ^ { \prime }$ are class indices, and $\tau   \in   \mathbb { R } .$ + is a noise factor.

Without the loss of generality, c is assumed to be the ground truth class of a certain input x. τ is the inverse temperature that can smoothen $\left( \tau   \leq   1 \right)$ or sharpen $( \tau   >   1 )$ predicted probabilities. Here, one can observe that $( \sum _ { c ^ { \prime } } g _ { c ^ { \prime } } ^ { \tau } ) ^ { \cfrac { 1 } { \tau } }$ can be seen as an absolutely homogeneous function or an ℓ<sub>τ</sub>-norm ‖g‖τ in a Lebesgue space, when τ belongs to (0, 1) or [1, ∞), respectively. Therefore, a TCE loss can be formulated as

$$
\mathcal { L } _ { \mathrm { T C E } } = - \log \frac { g _ { c } ^ { \tau } } { \left\| g \right\| _ { \tau } ^ { \tau } } ,
$$

(8)

where c is the true class. When $\tau = 1$ , the TCE loss becomes the vanilla CE loss

$$
\mathcal { L } _ { \mathrm { C E } } = - \log \frac { g _ { c } } { \left\| \boldsymbol { g } \right\| _ { 1 } }   .\tag{9}
$$

For the purpose of improving calibration, we are interested in the case of $\tau \in ( 0 , 1 ] \; [ 3 5 ]$ allowing us to apply the reverse Hölder’s inequality to have $\| \boldsymbol { g } \| _ { \tau } \leq N _ { c } ^ { ( 1 - \tau ) / \tau } \| \boldsymbol { g } \| _ { 1 }$ . Then, we can derive an upper bound of $\mathcal { L } _ { \mathrm { T C E } _ { 2 } }$ called the CLUB loss, as

$$
\begin{align*}\mathcal{L}_{\mathrm{CLUB}} \triangleq & - \tau \log \frac{g_c}{\|g\|_1} + (1 - \tau) \log N_c \\= & \tau \mathcal{L}_{\mathrm{CE}} + (1 - \tau) \log N_c, \quad \tau \in [0,1],\end{align*}
$$

where the equality holds if and only $\mathrm { i f }   \tau = 1$ . Unlike $\mathcal { L } _ { \mathrm { T C E } _ { 2 } }$ our CLUB loss directly depends on ‖g‖1 rather than ‖g‖τ. Eq. (10) indicates that $\mathcal { L } _ { \mathrm { C L U B } }$ is a convex combination between the CE loss (9) and log log $N _ { c _ { 2 } }$ which takes into account the task complexity in terms of the number of classes.

**2) Performance and Calibration Optimization:** In our setting, we consider each $\tau _ { t }$ associated with task t as a learnable parameter. As the model’s parameters θ and ${ \tau _ { t } } ^ { \prime }   \mathbf { s }$ are independent, we can respectively derive the gradients of $\mathcal { L } _ { \mathrm { C L U B } } ( t )$ w.r.t. θ and ${ \tau _ { t } } ^ { \prime }   \mathbf { S }$ as follows

$$
\frac { \partial \mathcal { L } _ { \mathrm { C L U B } } ( t ) } { \partial \theta } = \tau _ { t } \frac { \partial \mathcal { L } _ { \mathrm { C E } } ( t ) } { \partial \theta } , \quad t = 0 \ldots T ,\tag{10}
$$

$$
\frac { \partial \mathcal { L } _ { \mathrm { C L U B } } ( t ) } { \partial \tau _ { t } } = \mathcal { L } _ { \mathrm { C E } } ( t ) - \log N _ { c } , \quad t = 0 \ldots T ,\tag{11}
$$

where $\mathcal { L } _ { \mathrm { C E } } ( t )$ and $\mathcal { L } _ { \mathrm { C L U B } } ( t )$ are the CE and CLUB losses on the t-th task, respectively. Whereas the optimization w.r.t. θ essentially aims to improve the performance of our model, learning τ<sub>t</sub>’s directly impacts its calibration quality. Eqs. (10) and (11) indicate that ${ \tau _ { t } } ^ { \prime }   \mathbf { s }$ can be seen as learnable coefficients of different tasks.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Input: T : the number of future time points
Input: $\left\{ \sigma _ { t } \right\} _ { t = 0 } ^ { T } ;$ noise parameters
Input: ε $\in \mathbb { R } _ { + }$ : hyperparameter
$1 \rho _ { t } \leftarrow \frac { 1 } { \sigma _ { t } ^ { 2 } + \varepsilon } \quad t = 0 . . . T$
$2 \; \mathbf { f o r } \; t = 0 , . . . , T \; \mathbf { d o }$
$\widetilde{\rho}_{t}=\frac{\exp(\rho_{t})}{\sum_{t^{\prime}=0}^{T}\exp(\rho_{t^{\prime}})}$
4 end
$5 \rho_{\max} \leftarrow \operatorname{Max}\left( \left\{ \tilde{\rho}_{t} \right\}_{t=0}^{T} \right)$
$6 \tau _ { t } \leftarrow \frac { \widetilde { \rho } _ { t } } { \rho _ { \mathrm { m a x } } } \ t = 0 . . . T$
</div>

Algorithm 1 Constraint of $T _ { t } < 1 , t \mathrm { ~ - ~ } 0 . . . \mathrm { ~ T ~ }$

To effectively constrain $\tau _ { t } \leq 1$ and avoid a trivial solution where $\forall t   \in   \{ 0 , . . . , T \} ,   \tau _ { t }   = 1$ , we constrain the learnable parameters $\left\{ \tau _ { t } \right\} _ { t = 0 } ^ { T }$ using Algorithm 1. Specifically, Line 1 guarantees that $\rho _ { t } ^ { \mathrm { ~ \bf ~ \dot { ~ } } } \mathrm { ~ s ~ }$ are valid for any $\sigma _ { t } ^ {   ^ { \prime } } \mathbf { S } .$ Lines 2 to 4 prevent all the ${ \tau _ { t } } ^ { \prime }   \mathbf { s }$ from converging to the obvious value 1. Lines 5 and $6$ re-scales $\tau _ { t } ^ {   ^ { \prime } } \mathbf { S }$ such that merely ones with the maximum values become 1. This last step is necessary to avoid ${ \tau _ { t } } ^ { \flat }   \mathbf { S }$ values being small inversely proportionally to the number of tasks.

## D. Multi-Task Learning for Disease Trajectory Forecasting

In practice, it is highly common to have data not fully annotated. Thus, our framework should allow for handling missing targets by design. As such, our multi-task loss can tackle such an impaired condition with ease by using an indicator function to mask out targets without annotation. Formally, we minimize the following prognosis forecasting loss

$$
\mathcal { L } _ { \mathrm { p r o g } } = \frac { 1 } { \sum _ { t = 0 } ^ { T } \mathbb { I } _ { t } } \sum _ { t = 0 } ^ { T } \mathbb { I } _ { t } \mathcal { L } _ { \mathrm { C L U B } } ( t ) ,\tag{12}
$$

where $\mathbb { I } _ { t }$ is an indicator function for task $t .$

While the radiologist has strong expertise in imaging diagnosis, in relation to prognosis, the general practitioner has more advantages due to the access to multimodal data, such as the patient’s background. On the other hand, general practitioners are also able to assess images to some extent. We incorporate the corresponding prior into our learning framework by enforcing consistency in predictions between the two agents:

$$
\mathcal { L } _ { \mathrm { c o n s } } = \left\| \boldsymbol { f } _ { 0 } ^ { R } - \boldsymbol { f } _ { 0 } \right\| _ { 1 } ,\tag{13}
$$

where $f _ { 0 } ^ { R }$ and $f _ { 0 }$ indicate logits of the blocks R and P for diagnosis predictions, respectively. It is worth noting that while $\mathcal { L } _ { \mathrm { p r o g } }$ operates solely on annotated targets, $\mathcal { L } _ { \mathrm { c o n s } }$ optimizes all targets.

To optimize the whole framework, we minimize the final loss ℒ as follows

$$
\mathcal { L } = \mathcal { L } _ { \mathrm { p r o g } } + \lambda \mathcal { L } _ { \mathrm { c o n s } } ,\tag{16}
$$

where $\lambda \in \mathbb { R } _ { + }$ is a consistency regularization coefficient.

## IV. Experiments

## A. Data

In this study, we conducted experiments on two public datasets for knee OA and AD. The overall description and subject selection of the two datasets and corresponding tasks can be seen in Figure 5 and Table I The details of data pre-processing and prognosis prediction tasks are presented as follows.

**1) Knee OA Structural Prognosis Prediction:** We conducted experiments on the Osteoarthritis Initiative (OAI) cohort, pub-icly available at [https://nda.nih.gov/oai/](https://nda.nih.gov/oai/). 4, 796 participants from 45 to 79 years old participated in the OAI cohort, which consisted of a baseline, and follow-up visits after 12, 18, 24, 30, 36, 48, 60, 72, 84, 96, 108, 120, and 132 months. In the present study, we used all knee images that were acquired with large imaging cohorts: the baseline, and the 12, 24, 36, 48, 72, and 96-month follow-ups.

As the OAI dataset includes data from five acquisition centers, we used data from 4 centers for training and validation, and considered data from the left-out one as an independent test set. On the former set, we performed a 5-fold cross-validation strategy.

Following [15] and [42], we utilized the BoneFinder tool [43] to extract a pair of knees regions from each bilateral radiograph, and pre-process each of them. Subsequently, we resized each pre-processed image to $2 5 6 \times 2 5 6$ pixels (pixel spacing of 0.5mm), and horizontally flipped it if that image corresponds to a right knee.

We utilized the Kellgren-Lawrence (KL) as well as OARSI grading systems to assess knee OA severity. The KL system classifies knee OA into 5 levels from 0 to 4, proportional to the OA severity increase. The OARSI system consists of 6 sub-systems – namely lateral/medial joint space (JSL/JSM), osteophytes in the lateral/medial side of the femur (OSFL/OSFM), and osteophytes in the lateral/medial side of the tibia (OSTL/OSTM). And according to that the furthest targets in KL, JSL, and JSM were 8 years from the baseline while it was 4 years for the other grading aspects.

Regarding the KL grading system, we grouped KL-0 and KL-1 into the same class as they are clinically similar, and added TKR knees as the fifth class. As a result, there were 5 classes in KL, and there were 4 severity levels in each of the OARSI sub-systems. Following [15] and [22], we utilized age, sex, body mass index (BMI), history of injury, history of surgery, and total Western Ontario and McMaster Universities Arthritis Index (WOMAC) as clinical variables. We quantized the continuous variables, and presented each of them by a 4-element one-hot vector depending on the relative position of its value in the interval created by the minimum and the maximum.

For clinical relevance, we did not perform knee OA prognosis predictions on knees that underwent TKR or were diagnosed with the highest grade in any OARSI sub-system. In addition, we ignored one single entry whose pair of knees were improperly localized from its lateral radiograph by the BoneFinder tool. To have more training samples, we generated multiple entries from the longitudinal record of each participant by considering imaging and non-imaging data at different follow-up visits (except for the last one) as additional inputs.

**2) AD Clinical Status Prognosis Prediction:** We applied our framework to forecast the Alzheimer’s disease (AD) clinical status from multi-modal data on the Alzheimer’s Disease Neuroimaging Initiative (ADNI) cohort, which is available at [https://ida.loni.usc.edu](https://ida.loni.usc.edu). The recruitment was done at 57 sites around America and Canada, and there were 2, 577 male and female participants from 55 to 90 enrolled in the cohort. The participants underwent a series of tests such as clinical evaluation, neuropsychological tests, genetic testing, lumbar puncture, MRI, and PET imaging at a baseline and follow-up visits at 1, 2, and 4-year periods.

In this study, we used raw FDG-PET scans, MRI measures, cognitive tests, clinical history, and risk factors as predictor variables. The raw FDG-PET scans were pre-processed by the dataset owner, and were then standardized to voxel dimensions of $160 \times 160 \times 160 \left( 1.5 \times \right.$ $1 . 5 \times 1 . 5 m m ^ { 3 }$ voxel spacing) using the NiBabel library [44]. To be in line with the OAI dataset, we applied the same technique to convert scalar inputs to one-hot encoding vectors with a length of 4. In querying subjects, while we only selected entries whose raw FDG-PET scans were available, the other input variables were allowed to be missing.

Our objective was to forecast the AD clinical statuses of participants’ brains – cognitively normal (CN), mild cognitive impairment (MCI) or probable AD – in the next 4 years. Since the amount of the queried data was substantially limited (see Table I), we sampled entries from follow-up examinations to increase the amount of training data, and performed 10-fold cross-validation on this task.

## B. Experimental Setup

**1) Implementation Details:** We trained and evaluated our method and the reference approaches using V100 Nvidia GPUs. Each experimental setting was performed on a single GPU with 12GB. We implemented all the methods using the PyTorch framework [45], and trained each of them with the same set of configurations and hyperparameters. For each problem, we used the Adam optimizer [46]. The learning rates of 1e − 4 and 1e − 5 were set for the OA and AD-related tasks, respectively.

To extract visual representations of 2D images, we utilized the ResNet18 architecture [47] whose weights were pretrained on the ImageNet dataset [48]. We used a batch size of

128 for the knee OA experiments. Regarding 3D images, we chose the 3D-ShuffleNet2 architecture because it was well-balanced between efficiency and performance as shown in [49], which allowed us to train each model with a batch size of 36 on a single consumerlevel GPU. We utilized 3D-ShuffleNet2’s weights previously pretrained on the Kinetics-600 dataset [50]. Moreover, we used a common feature extraction architecture with a linear layer, a ReLU activation, and a layer normalization [36] for all scalar numerical and categorical inputs. We provide the detailed description of the input variables in Tables II and III.

**2) Baselines:** For fair comparisons, our baselines were models that had the same feature extraction modules for multi-modal data, as described in Section IV-B.1, but utilized different architectures to perform discrete time series forecasting. As such, we compared our method to baselines with the forecasting module using fully-connected network (FCN), GRU [51], LSTM [52], multi-modal transformer (MMTF) [31], Reformer [53], Informer [54], Autoformer [55], or CLIMAT [22]. While FCN, MMTF, Reformer, Informer, Autoformer, and CLIMAT are parallel models, GRU and LSTM are sequential approaches. Among the transformer-based methods both versions of CLIMAT have a modular structure of transformers rather than using a flat structure as in MMTF, Reformer, Informer, and Autoformer.

**3) Metrics:** As data from both OAI and ADNI were imbalanced, balanced accuracy (BA) [56] was a must metric in our experiments. As there were only 3 classes in the AD clinical status prognosis prediction task, we also utilized the one-vs-one multi-class area under the ROC Curve (mAUCROC) [57] as another metric. To quantitatively measure calibration, we used expected calibration error (ECE) [35], [58]. We reported means and standard errors of each metric computed over 5 runs with different random seeds.

To perform analyses of the statistical significance of our results, we utilized the two-sided Wilcoxon signed-rank test to validate the advantage of our method compared to each baseline [59]. We equally split the test set into 20 subsets without overlapping patients. For such a subset, we computed metrics averaged over 5 random seeds per method. The statistical testing was done patient-wise by comparing our method with every baseline individually. In the case of the OAI dataset, for all patients, we did two rounds of hypothesis testing: one for the left and one for the right knee, respectively. Subsequently, we applied the Bonferroni correction to adjust the significance thresholds for multiple comparisons $( p   =$ 0.025 due to two knees per patient) [60].

## C. Ablation Studies

**1) Overview:** We conducted a thorough ablation study to investigate the effects of different components in our CLIMATv2 architecture on the OAI dataset. The empirical results are presented in Table IV and summarized in the following subsections.

**2) Effect of the Transformer** $\mathbf { P } ^ { \flat } \mathbf { S }$ **Depth:** Firstly, we searched for an optimal depth of the transformer P. The results show that the transformer P with a depth of 4 provides the best performance, yielding 0.2 % gain in averaged BA compared to depths of 2 and 4. The

average BA (over 4 years) indicates a substantial boost in performance. We, therefore, use the depth of 4 for the transformer P in the sequel.

**3) Effect of the Number of [CLS] Embeddings and FFNs in the Transformer P:** Then, we simultaneously validated two components: using single or multiple [CLS] embeddings, and using common or separate FFN in the transformer P. Of 4 combinations of settings, the quantitative results suggest that the transformer should have 9 individual [CLS] embeddings, each of which corresponds to an output head, and merely use one common FFN to make predictions at different time points.

**4) Effect of the Consistency Term:** To validate the necessity of the $\mathcal { L } _ { \mathrm { c o n s } }$ term, we conducted an experiment on a set of λ values {0, 0.25, 0.5, 0.75, 1}. The empirical evidence in Table IV shows that a λ of 0.5 resulted in the best performance, which was 0.7% higher than the setting without $\mathcal { L } _ { \mathrm { c o n s } } .$ We further validated the effects of the consistency term on other knee OA grading criteria as well as the AD status forecasting task. The empirical results in Table V consistently demonstrate that the term $\mathcal { L } _ { \mathrm { c o n s } }$ has a positive impact on performance, albeit with the trade-off of calibration. A consistency coefficient λ of 0.5 is the most optimal setting in terms of performance across the tasks. Specifically, we observed BA gains of 1.7%, 0.6%, and 0.5% with trade-off ECEs of 0.4%, 0.8%, and 0.4% for JSL, JSM, and AD, respectively.

**5) Average Pooling for Image Representation:** In contrast to the previous version, we adopted a conventional approach used in prior studies [38], [39], [40], which involves performing an average pooling over the output sequence of the Radiologist block to constitute an imaging feature vector for diagnosis prediction $\hat { y } _ { 0 } ^ { R } .$ According to Table IV, such an approach results in a gain of 1.1% BA compared to the baseline, which solely utilized the first vector of the sequence generated by the block R.

**6) Multimodal Channel-Wise Concatenation:** We conducted an ablation study on the combination of multimodal embeddings. As such, we compared our channel-wise approach to a sequence-wise baseline that simply concatenates imaging embeddings and a projected version of non-imaging ones. For the baseline, we utilized a linear projection layer to ensure that imaging and non-imaging embeddings are in the same $C _ { X }$ -dimensional space. We reported the K-fold cross-validation results in Table VI. On the knee OA-related tasks, our approach tends to have positive benefits on both performance and calibration Specifically, the performance gains were 2.3%, 2.0%, and 0.5% for KL, JSL, and JSM, respectively. Except for JSL with an increase of 0.1% ECE, the approach results in calibration improvements of 2.5% and 3.2 for KL and JSM, respectively. On the AD-related task, the channel-wise approach leads to improvements of 1.1% BA and 0.2% ECE.

**7) Effectiveness of CLUB Loss:** We compared the CLUB loss to CE itself, multi-task loss (MTL) [41], focal loss (FL) [61], and adaptive focal loss (AFL) [62]. Whereas the first two baselines and our loss are based on CE loss, the remaining ones are related to FL. In Figure 6, we graphically visualize the trade-off between performance and calibration, in which the best in both aspects are expected to locate close to the top-left corners. We

observe that our model trained with FL-related losses was substantially worse calibrated compared to the settings with any CE-based loss. Among the losses based on CE, the proposed CLUB helped our model to achieve the best ECEs in all three OA grading systems with insubstantial drops in performance.

## D. Performance and Calibration Comparisons to Competitive Baselines

**1) Knee OA Structural Prognosis Prediction:** In Figure 7, we graphically present comparisons between both versions of CLIMAT and the baselines in the 7 different knee OA grading scales.

In general, both versions of CLIMAT outperformed the other baselines in forecasting the knee OA progression within the first 4 years across the knee OA grading systems. That is consistent with the observation of [22] in KL. We observe that LSTM is the most competitive baseline across the grading systems. Compared to LSTM, on average of the first 4 years, our model achieved 1.3%, 1.7%, 1.9%, 2.3%, 0.7%, 4.4%, and 2.4% higher BAs while having 1.9%, 0.1%, 0.02%, 6.5%, 3.6%, 1.4%, and 4.1% lower ECEs in KL, JSL, JSM, OSFL, OSFM, OSTL, and OSTM, respectively. On average, Informer was the most competitive transformer-based baseline. Compared to Informer, CLIMATv2 achieved BA improvements of 0.4%, 0.3%, 1.6%, 0.6%, 0.4%, 1.2%, and 1.8% in KL, JSL, JSM, OSFL, OSFM, OSTL, and OSTM, respectively. Except for KL and OSFM, our model had lower ECEs with differences of 0.3%, 0.1%, 1.5%, 1.2%, and 0.4% in JSL, JSM, OSFL, OSTL, and OSTM, respectively. Moreover, in comparison to CLIMATv1 [22], on average for the first 4 years, the newer version performed better in KL, JSM, OSFL, and OSTL with BA improvements of 0.1%, 0.4%, 0.5%, and 0.2%, respectively, whereas it reached 0.1%, 0.5%, and 0.3% lower BAs in JSL, OSFM, and OSTM, respectively. Regarding the calibration aspect, CLIMATv2 obtained lower ECEs compared to CLIMATv1 in JSL, JSM, OSFM, and OSTM with differences of 0.1%, 0.3%, 0.2%, and 0.4%, respectively.

**2) Alzheimer’s Disease Status Prognosis Prediction:** We reported the quantitative results in Table VII. Regarding performance, both the CLIMAT methods achieved the best performances across the prediction targets, in which CLIMATv2 was top-1 at the first 2 years in both BA and mROCAUC. Compared to the transformer-based baseline MMTF, our method outperformed by 2.2%, 1.8%, and 2.2% BAs at years 1, 2, and 4, respectively. In calibration, CLIMATv2 yielded substantially lower ECEs than all the references at every prediction target. That observation was supported by the statistical test results in Table VII.

## E. Attention Maps Over Multiple Modalities

The self-attention mechanism of the transformers in CLIMATv2 allowed us to visualize attention maps over imaging and non-imaging modalities when our model made a prediction at a specific target. Specifically, we used Softmax $\left( \left( \boldsymbol { Q } _ { L } \boldsymbol { K } _ { L } ^ { \intercal } \right/ \sqrt { d _ { k } } \right) )$ , where $Q _ { L } , K _ { L }$ are query and key matrices of the last layer $L _ { z }$ respectively, and $d _ { k }$ is the feature dimension of the key matrix, as attention maps [25]. While we utilized the softmax output corresponding to $\bar { h } _ { C } ^ { 0 }$ in the transformer F for clinical variables, we took the softmax output in computing $\bar { h } _ { P } ^ { t }$ with

$t   =   0 , . . . , T$ in the transformer P to visualize attention maps on imaging modalities. Here, we set t = 1, corresponding to the forecast of a disease severity 1 year from the baseline.

**1) Knee OA Structural Prognosis:** In Figure 9, we visualized attention maps over different input modalities across 7 grading criteria. As such, in Figure 9a, we displayed a healthy knee at the baseline overlaid by 7 corresponding saliency maps. For differentiation, we also provided colored ellipses. Figure 9b shows the heatmap over the 6 clinical variables on each grading criterion. Values on each row sum up to 1. In this particular case, we observe that the model has paid the most attention to the intercondylar notch, together with BMI and WOMAC [63].

**2) AD Clinical Status Prognosis:** As imaging data consisted of 3D FDG-PET scans as well as the other imaging measurements, we had to separate them into Figures 10a and 10b. We can observe that an attention sphere locates around the posterior cingulate cortex, the inferior frontal gyrus, and the middle gyrus [64]. Figure 10b shows accumulated attention weights corresponding to the FDG-PET feature vectors alongside ones of the other imaging measurements. The reason that imaging variables were assigned a substantially higher importance is that the number of the 3D visual embeddings was dominant compared to the others (i.e. 125 versus 6). In Figure 10c, high attention can be observed on the percent forgetting score of the Rey Auditory Verbal Learning Test (RAVLT), RAVLT immediate, the AD assessment score 11-item (ADAS11), Clinical Dementia Rating Scale-Sum of Boxes (CDRSB), Mini-Mental State Exam (MMSE), and Functional Activities Questionnaire (FAQ).

## V. Conclusion

In this paper, we proposed a novel general-purpose transformer-based method to forecast the trajectory of a disease’s stage from multimodel data. We applied our method to two real-world applications, that are related to OA and AD. Our framework provides tools to integrate multi-modal data and has interpretation capabilities through self-attention.

In comparison with the prior version, CLIMATv2 has two primary upgrades. First, we have eliminated the assumption of independence between non-imaging data $m _ { 0 }$ and diagnostic predictions $y _ { 0 }$ used in CLIMATv1 [22] since it does not hold not only in OA and AD, but also in other diseases. Specifically, Liu et al. [34] provided empirical evidence of the benefit of the inclusion of non-imaging data in the knee OA grading task. The study conducted by Bird et al. [65] indicated a link between human genes and AD while Li et al. [66] showed that a blood test can detect the existence of amyloid-beta plaques in the human brain, which is strongly associated with AD status. Second, we have proposed the CLUB loss, which allowed us to optimize for both performance and calibration.

There are some limitations in this study, which are worth mentioning. First, we used common DL architectures as imaging and non-imaging feature extractors. While such a standardized procedure resulted in fair comparisons, better results could have been obtained with e.g. Neural Architecture Search methods [67]. Furthermore, a wider range of DL modules could have been considered, but this could substantially increase the use of

computing resources. Specifically, to obtain results in this work, it required roughly 400 GPU hours for experiments in Table VII and 525 GPU hours in Figure 7 for every method, respectively.

The second limitation of the present study, is that attention maps produced by transformers act as human-friendly signals of our model, and should be carefully used in practice with expert knowledge in the domain. Transformers may highlight areas not associated with the body part, which can be seen in Figure 11 as well as in other studies [68], [69], [70].

Lastly, we primarily utilized the transformer proposed by [27]. More efficient and advanced transformers such as [53], [54], [55], and [71] could be further investigated to integrate into the framework.

To conclude, to our knowledge, this is not only the first study in the realm of OA, but also the first work on AD clinical status prognosis prediction from the multi-modal setup that includes raw 3D scans and scalar variables. The developed method can be of interest to other fields, where forecasting of calibrated disease trajectory is of interest. An implementation of our method is made publicly available at [https://github.com/Oulu-IMEDS/CLIMATv2](https://github.com/Oulu-IMEDS/CLIMATv2).

## Acknowledgment

The OAI is a public-private partnership comprised of five contracts (N01-AR-2-2258; N01-AR-2-2259; N01- AR-2-2260; N01-AR-2-2261; N01-AR-2-2262) funded by the National Institutes of Health, a branch of the Department of Health and Human Services, and conducted by the OAI Study Investigators. Private funding partners include Merck Research Laboratories; Novartis Pharmaceuticals Corporation, GlaxoSmithKline; and Pfizer, Inc. Private sector funding for the OAI is managed by the Foundation for the National Institutes of Health.

Data collection and sharing for this project was funded by the Alzheimer’s Disease Neuroimaging Initiative (ADNI) (National Institutes of Health Grant U01 AG024904) and DOD ADNI (Department of Defense award number W81XWH-12-2-0012). ADNI is funded by the National Institute on Aging, the National Institute of Biomedical Imaging and Bioengineering, and through generous contributions from the following: AbbVie, Alzheimer’s Association; Alzheimer’s Drug Discovery Foundation; Araclon Biotech; BioClinica, Inc.; Biogen; Bristol-Myers Squibb Company; CereSpir, Inc.; Cogstate; Eisai Inc.; Elan Pharmaceuticals, Inc.; Eli Lilly and Company; EuroImmun; F. Hoffmann-La Roche Ltd and its affiliated company Genentech, Inc.; Fujirebio; GE Healthcare; IXICO Ltd.; Janssen Alzheimer Immunotherapy Research & Development, LLC.; Johnson & Johnson Pharmaceutical Research & Development LLC; Lumosity; Lundbeck; Merck & Co., Inc.; Meso Scale Diagnostics, LLC; NeuroRx Research; Neurotrack Technologies; Novartis Pharmaceuticals Corporation; Pfizer Inc.; Piramal Imaging; Servier; Takeda Pharmaceutical Company; and Transition Therapeutics. The Canadian Institutes of Health Research is providing funds to support ADNI clinical sites in Canada. Private sector contributions are facilitated by the Foundation for the National Institutes of Health ([www.fnih.org](http://www.fnih.org)). The grantee organization is the Northern California Institute for Research and Education, and the study is coordinated by the Alzheimer’s Therapeutic Research Institute at the University of Southern California. ADNI data are disseminated by the Laboratory for Neuro Imaging at the University of Southern California.

The authors wish to acknowledge CSC—IT Center for Science, Finland, for generous computational resources. Dr. Claudia Lindner is acknowledged for providing BoneFinder. Phuoc Dat Nguyen is acknowledged for discussions about transformers.

This work was supported in part by the Alzheimer’s Disease Neuroimaging Initiative (ADNI) under the National Institutes of Health Grant (U01 AG024904) and under the Department of Defense Award (W81XWH-12-2-0012); in part by the strategic funding of the University of Oulu, Infotech Oulu Focus Institute, and Sigrid Juselius Foundation, Finland; in part by the Academy of Finland under the Profi6 336449 funding program; and in part by the Alfred Kordelinin Foundation under Grant 220211; and in part by the Flemish Government under the “Onderzoeksprogramma Artificiële Intelligentie (AI) Vlaanderen” Program.

## References

[1]. Desai RJ, Wang SV, Vaduganathan M, Evers T, and Schneeweiss S, “Comparison of machine learning methods with traditional models for use of administrative claims with electronic medical records to predict heart failure outcomes,” JAMA Netw. Open, vol. 3, no. 1, Jan. 2020, Art. no. e1918962. [PubMed: 31922560]

[2]. Boutet A et al. , “Predicting optimal deep brain stimulation parameters for Parkinson’s disease using functional MRI and machine learning,” Nature Commun., vol. 12, no. 1, pp. 1–13, 2021. [PubMed: 33397941]

[3]. Cheerla A and Gevaert O, “Deep learning with multimodal representation for pancancer prognosis prediction,” Bioinformatics, vol. 35, no. 14, pp. i446–i454, Jul. 2019. [PubMed: 31510656]

[4]. Tran KA, Kondrashova O, Bradley A, Williams ED, Pearson JV, and Waddell N, “Deep learning in cancer diagnosis, prognosis and treatment selection,” Genome Med., vol. 13, no. 1, pp. 1–17, Dec. 2021. [PubMed: 33397400]

[5]. Milanez-Almeida P, Martins AJ, Germain RN, and Tsang JS, “Cancer prognosis with shallow tumor RNA sequencing,” Nature Med., vol. 26, no. 2, pp. 188–192, Feb. 2020. [PubMed: 32042193]

[6]. Mei X et al. , “Artificial intelligence–enabled rapid diagnosis of patients with COVID-19,” Nat. Med, vol. 26, no. 8, pp. 1224–1228, Aug. 2020. [PubMed: 32427924]

[7]. Glyn-Jones S et al. , “Osteoarthritis,” Lancet, vol. 386, no. 9991, pp. 376–387, 2015. [PubMed: 25748615]

[8]. Alzheimer’s Association, “2021 Alzheimer’s disease facts and figures,” Alzheimer’s Dementia, J. Alzheimer’s Assoc., vol. 17, no. 3, pp. 327–406, 2021.

[9]. Heidari B, “Knee osteoarthritis prevalence, risk factors, pathogenesis and features: Part I,” Caspian J. Internal Med, vol. 2, no. 2, p. 205, 2011. [PubMed: 24024017]

[10]. Lee LS, Chan PK, Fung WC, Chan VWK, Yan CH, and Chiu KY, “Imaging of knee osteoarthritis: A review of current evidence and clinical guidelines,” Musculoskeletal Care, vol. 19, no. 3, pp. 363–374, Sep. 2021. [PubMed: 33387447]

[11]. Kellgren JH and Lawrence JS, “Radiological assessment of osteoarthrosis,” Ann. Rheumatic Diseases, vol. 16, no. 4, pp. 494–502, Dec. 1957.

[12]. Altman RD and Gold GE, “Atlas of individual radiographic features in osteoarthritis, revised,” Osteoarthritis Cartilage, vol. 15, pp. A1–A56, 2007. [PubMed: 17320422]

[13]. Rezuş E, Burlui A, Cardoneanu A, Macovei LA, Tamba BI, and Rezuş C, “From pathogenesis to therapy in knee osteoarthritis: Bench-to-bedside,” Int. J. Mol. Sci, vol. 22, no. 5, p. 2697, Mar. 2021. [PubMed: 33800057]

[14]. Rasmussen J and Langerman H, “Alzheimer’s disease—Why we need early diagnosis,” Degenerative Neurolog. Neuromuscular Disease, vol. 9, p. 123, Jan. 2019.

[15]. Tiulpin A et al. , “Multimodal machine learning-based knee osteoarthritis progression prediction from plain radiographs and clinical data,” Sci. Rep, vol. 9, no. 1, pp. 1–11, Dec. 2019. [PubMed: 30626917]

[16]. Widera P et al. , “Multi-classifier prediction of knee osteoarthritis progression from incomplete imbalanced longitudinal data,” Sci. Rep, vol. 10, no. 1, pp. 1–15, May 2020. [PubMed: 31913322]

[17]. Guan B et al. , “Deep learning risk assessment models for predicting progression of radiographic medial joint space loss over a 48-MONTH follow-up period,” Osteoarthritis Cartilage, vol. 28, no. 4, pp. 428–437, Apr. 2020. [PubMed: 32035934]

[18]. Leung K et al. , “Prediction of total knee replacement and diagnosis of osteoarthritis by using deep learning on knee radiographs: Data from the osteoarthritis initiative,” Radiology, vol. 296, no. 3, pp. 584–593, Sep. 2020. [PubMed: 32573386]

[19]. Tolpadi AA, Lee JJ, Pedoia V, and Majumdar S, “Deep learning predicts total knee replacement from magnetic resonance images,” Sci. Rep, vol. 10, no. 1, pp. 1–12, Apr. 2020. [PubMed: 31913322]

[20]. Jung W, Mulyadi AW, and Suk H-I, “Unified modeling of imputation, forecasting, and prediction for ad progression,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent. Cham, Switzerland: Springer, 2019, pp. 168–176.

[21]. Lu D, Popuri K, Ding GW, Balachandar R, and Beg MF, “Multimodal and multiscale deep neural networks for the early diagnosis of Alzheimer’s disease using structural MR and FDG-PET images,” Sci. Rep, vol. 8, no. 1, pp. 1–13, 2018. [PubMed: 29311619]

[22]. Nguyen HH, Saarakkala S, Blaschko MB, and Tiulpin A, “CLIMAT: Clinically-inspired multi-agent transformers for knee osteoarthritis trajectory forecasting,” in Proc. IEEE 19th Int. Symp. Biomed. Imag. (ISBI), Mar. 2022, pp. 1–5.

[23]. Ghazi MM et al. , “Training recurrent neural networks robust to incomplete data: Application to Alzheimer’s disease progression modeling,” Med. Image Anal, vol. 53, pp. 39–46, Apr. 2019. [PubMed: 30682584]

[24]. Albright J, “Forecasting the progression of Alzheimer’s disease using neural networks and a novel preprocessing algorithm,” Alzheimer’s Dementia, Transl. Res. Clin. Interventions, vol. 5, no. 1, pp. 483–491, Jan. 2019.

[25]. Vaswani A et al. , “Attention is all you need,” in Proc. Adv. Neural Inf. Process. Syst, 2017, pp. 5998–6008.

[26]. Devlin J, Chang M-W, Lee K, and Toutanova K, “BERT: Pre-training of deep bidirectional transformers for language understanding,” 2018, arXiv:1810.04805.

[27]. Dosovitskiy A et al. , “An image is worth 16×16 words: Transformers for image recognition at scale,” 2020, arXiv:2010.11929.

[28]. Girdhar R, João Carreira J, Doersch C, and Zisserman A, “Video action transformer network,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2019, pp. 244–253.

[29]. Arnab A, Dehghani M, Heigold G, Sun C, Lučić M, and Schmid C, “ViViT: A video vision transformer,” 2021, arXiv:2103.15691.

[30]. Hassani A, Walton S, Shah N, Abuduweili A, Li J, and Shi H, “Escaping the big data paradigm with compact transformers,” 2021, arXiv:2104.05704.

[31]. Hu S, Fridgeirsson E, van Wingen G, and Welling M, “Transformer-based deep survival analysis,” in Proc. AAAI Spring Symp. Survival Predict.-Algorithms, Challenges, Appl., 2021, pp. 132–148.

[32]. Radford A et al., “Learning transferable visual models from natural language supervision,” in Proc. Int. Conf. Mach. Learn., 2021, pp. 8748–8763.

[33]. Jans L, Bosmans J, Verstraete K, and Achten R, “Optimizing communication between the radiologist and the general practitioner,” JBR-BTR, vol. 96, no. 6, pp. 388–390, 2013. [PubMed: 24617188]

[34]. Liu L et al. , “A joint multi-modal learning method for early-stage knee osteoarthritis disease classification,” Heliyon, vol. 9, no. 4, Apr. 2023, Art. no. e15461. [PubMed: 37123973]

[35]. Guo C, Pleiss G, Sun Y, and Weinberger KQ, “On calibration of modern neural networks,” in Proc. Int. Conf. Mach. Learn., 2017, pp. 1321–1330.

[36]. Ba JL, Kiros JR, and Hinton GE, “Layer normalization,” 2016, arXiv:1607.06450.

[37]. Hendrycks D and Gimpel K, “Gaussian error linear units (GELUs),” 2016, arXiv:1606.08415.

[38]. Chu X, Tian Z, Zhang B, Wang X, and Shen C, “Conditional positional encodings for vision transformers,” 2021, arXiv:2102.10882.

[39]. Pan Z, Zhuang B, Liu J, He H, and Cai J, “Scalable vision transformers with hierarchical pooling,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), Oct. 2021, pp. 367–376.

[40]. Park N and Kim S, “How do vision transformers work?” 2022, arXiv:2202.06709.

[41]. Cipolla R, Gal Y, and Kendall A, “Multi-task learning using uncertainty to weigh losses for scene geometry and semantics,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., Jun. 2018, pp. 7482–7491.

[42]. Tiulpin A and Saarakkala S, “Automatic grading of individual knee osteoarthritis features in plain radiographs using deep convolutional neural networks,” Diagnostics, vol. 10, no. 11, p. 932, Nov. 2020. [PubMed: 33182830]

[43]. Lindner C, Thiagarajah S, Wilkinson JM, Consortium TA, Wallis GA, and Cootes TF, “Fully automatic segmentation of the proximal femur using random forest regression voting,” IEEE Trans. Med. Imag, vol. 32, no. 8, pp. 1462–1472, Aug. 2013.

[44]. Brett M et al. , “Nipy/NiBabel,” Github, Tech. Rep, 2020. [Online]. Available: [https://github.com/nipy/nibabel](https://github.com/nipy/nibabel), doi: 10.5281/zenodo.7633628.

[45]. Paszke A et al. , “PyTorch: An imperative style, high-performance deep learning library,” 2019, arXiv:1912.01703.

[46]. Kingma DP and Ba J, “Adam: A method for stochastic optimization,” 2014, arXiv:1412.6980.

[47]. He K, Zhang X, Ren S, and Sun J, “Deep residual learning for image recognition,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2016, pp. 770–778.

[48]. Deng J, Dong W, Socher R, Li L-J, Li K, and Fei-Fei L, “ImageNet: A large-scale hierarchical image database,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., Jun. 2009, pp. 248–255.

[49]. Köpüklü O, Kose N, Gunduz A, and Rigoll G, “Resource efficient 3D convolutional neural networks,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. Workshop (ICCVW), Oct. 2019, pp. 1910–1919.

[50]. Carreira J and Zisserman A, “Quo vadis, action recognition? A new model and the kinetics dataset,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jul. 2017, pp. 4724–4733.

[51]. Cho K, van Merrienboer B, Bahdanau D, and Bengio Y, “On the properties of neural machine translation: Encoder–decoder approaches,” 2014, arXiv:1409.1259.

[52]. Hochreiter S and Schmidhuber J, “Long short-term memory,” Neural Comput., vol. 9, no. 8, pp. 1735–1780, Nov. 1997. [PubMed: 9377276]

[53]. Kitaev N, Kaiser Ł, and Levskaya A, “Reformer: The efficient transformer,” 2020, arXiv:2001.04451.

[54]. Zhou H et al., “Informer: Beyond efficient transformer for long sequence time-series forecasting,” in Proc. AAAI Conf. Artif. Intell., 2021, vol. 35, no. 12, pp. 11106–11115.

[55]. Chen M, Peng H, Fu J, and Ling H, “AutoFormer: Searching transformers for visual recognition,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), Oct. 2021, pp. 12250–12260.

[56]. Brodersen KH, Ong CS, Stephan KE, and Buhmann JM, “The balanced accuracy and its posterior distribution,” in Proc. 20th Int. Conf. Pattern Recognit., Aug. 2010, pp. 3121–3124.

[57]. Hand DJ and Till RJ, “A simple generalisation of the area under the ROC curve for multiple class classification problems,” Mach. Learn, vol. 45, no. 2, pp. 171–186, 2001.

[58]. Naeini MP, Cooper G, and Hauskrecht M, “Obtaining well calibrated probabilities using Bayesian binning,” in Proc. 29th AAAI Conf. Artif. Intell., 2015, pp. 1–12.

[59]. Wilcoxon F, “Individual comparisons by ranking methods,” in Breakthroughs in Statistics. Cham, Switzerland: Springer, 1992, pp. 196–202.

[60]. Dunn OJ, “Multiple comparisons among means,” J. Amer. Stat. Assoc, vol. 56, no. 293, pp. 52–64, Mar. 1961.

[61]. Lin T-Y, Goyal P, Girshick R, He K, and Dollár P, “Focal loss for dense object detection,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Oct. 2017, pp. 2999–3007.

[62]. Mukhoti J, Kulharia V, Sanyal A, Golodetz S, Torr PHS, and Dokania PK, “Calibrating deep neural networks using focal loss,” 2020, arXiv:2002.09437.

[63]. León HO, Blanco CER, Guthrie TB, and Martínez OJN, “Intercondylar notch stenosis in degenerative arthritis of the knee,” Arthroscopy, J. Arthroscopic Rel. Surg, vol. 21, no. 3, pp. 294–302, Mar. 2005.

[64]. Hallam B, Chan J, Costafreda SG, Bhome R, and Huntley J, “What are the neural correlates of meta-cognition and anosognosia in Alzheimer’s disease? A systematic review,” Neurobiol. Aging, vol. 94, pp. 250–264, Oct. 2020. [PubMed: 32679396]

[65]. Bird TD, “Genetic factors in Alzheimer’s disease,” New England J. Med, vol. 352, no. 9, pp. 862–864, 2005. [PubMed: 15745976]

[66]. Li Y et al. , “Validation of plasma amyloid-β 42/40 for detecting Alzheimer disease amyloid plaques,” Neurology, vol. 98, no. 7, pp. e688–e699, 2022. [PubMed: 34906975]

[67]. Elsken T, Metzen JH, and Hutter F, “Neural architecture search: A survey,” J. Mach. Learn. Res, vol. 20, no. 1, pp. 1997–2017, 2019.

[68]. Petit O, Thome N, Rambour C, Themyr L, Collins T, and Soler L, “U-Net transformer: Self and cross attention for medical image segmentation,” in Proc. Int. Workshop Mach. Learn. Med. Imag. Cham, Switzerland: Springer, 2021, pp. 267–276.

[69]. Odusami M, Maskeliūnas R, and Damaševičius R, “An intelligent system for early recognition of Alzheimer’s disease using neuroimaging,” Sensors, vol. 22, no. 3, p. 740, Jan. 2022. [PubMed: 35161486]

[70]. Rao Y, Chen G, Lu J, and Zhou J, “Counterfactual attention learning for fine-grained visual categorization and re-identification,” in Proc. IEEE/CVF Int. Conf Comput. Vis. (ICCV), Oct. 2021, pp. 1005–1014.

[71]. Yang X, Zhang H, Qi G, and Cai J, “Causal attention for vision-language tasks,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2021, pp. 9842–9852.

![](images/page_21_image_6.jpg)

Fig. 1.

The concept of CLIMATv2 was inspired by a multi-agent decision-making system with a radiologist and a general practitioner. All types of imaging data of disease are handled by the radiologist. The general practitioner then utilizes a report description produced by the radiologist and the context of clinical variables to forecast a future trajectory of the disease.

![](images/page_22_image_6.jpg)

(a)BL - KL 0

![](images/page_22_image_8.jpg)

(b) Y3 - KL 1

![](images/page_22_image_10.jpg)

(c) Y6 - KL 3

![](images/page_22_image_12.jpg)

(d) Y8 - TKR

Fig. 2.

Radiographs of a patient with knee OA progressed in 8 years. The orange arrow indicates joint space narrowing. The disease progressed from Kellgren-Lawrence (KL) grade 0 at the baseline (BL) to 3 in 6 years. At the 8th year, the patient underwent a total knee replacement (TKR) surgery.

![](images/page_23_image_6.jpg)

(a) Axial

![](images/page_23_image_8.jpg)

(b) Coronal

![](images/page_23_image_10.jpg)

(c) Sagittal

Fig. 3.

The three projections of a 3D FDG-PET scan, which is converted to the jet colormap for demonstration purposes. The red regions are associated with high concentrations of the FDG radioactive tracer in the brain.

![](images/page_24_image_6.jpg)

(a) CLIMATv1 [22]

![](images/page_24_image_8.jpg)

(b) CLIMATv2

Fig. 4.

The CLIMAT framework (best viewed in color). There are N and M input imaging and non-imaging feature vectors, respectively. The first feature vector $\bar { h } _ { C } ^ { 0 }$ of the last layer of the transformer C is appended to every output vector of $\bar { h } _ { R }$ to form the input for the transformer P All the blue blocks are transformer-based networks. [CLS] and [POS] embeddings are in white and orange, respectively.

![](images/page_25_image_6.jpg)

(a) OAI dataset

![](images/page_25_image_8.jpg)

Fig. 5. Subject selection in our study.

![](images/page_26_chart_6.jpg)

(a) Joint space narrowing

![](images/page_26_chart_8.jpg)

(b) Osteophyte in femur

![](images/page_26_chart_10.jpg)

(c) Osteophyte in tibia

Fig. 6.

Performance and calibration comparisons between CLUB and other baselines. All the measures are on the medial side. The losses can be categorized into groups: (1) FL and AFL, and (2) CE, MTL, and CLUB, which are based on cross-entropy and focal loss, respectively.

![](images/page_27_chart_6.jpg)

(a) Kellgren-Lawrence (KL)

![](images/page_27_chart_8.jpg)

(b) Lateral joint space (JSL)

![](images/page_27_chart_10.jpg)

(c) Medial joint space (JSM)

![](images/page_27_chart_12.jpg)

(d) Lateral oste. in femur (OSFL)

Fig. 7.

![](images/page_27_chart_15.jpg)

(e) Medial oste. in femur (OSFM)

![](images/page_27_chart_17.jpg)

(f) Lateral oste. in tibia (OSTL)

![](images/page_27_chart_19.jpg)

(g) Medial oste. in tibia (OSTM)

Performance comparisons between our CLIMAT models and other baselines on the knee osteoarthritis prognosis task via different types of grading (means and standard errors over 5 random seeds). \* and \*\* indicate the statistically significant differences between CLIMATv2 compared to each baseline via Wilcoxon signed-rank tests $( p   <   0 . 0 5$ and $p   <   0 . 0 0 1$ respectively). As the statistical tests were conducted on both knees, p-value thresholds were adjusted to 0.025 and 0.0005, respectively.

![](images/page_28_image_6.jpg)

![](images/page_28_image_7.jpg)

Fig. 8. Calibration comparisons on the knee OA prognosis predictions. (a) Averaged ECEs over the first 4 years. (b) Averaged ECEs over 8 years.

![](images/page_29_image_6.jpg)

(a) A knee with attention maps

![](images/page_29_chart_8.jpg)

(b) Contributions of the variables

Fig. 9.

An example of progression from a healthy knee at baseline to early osteoarthritis. Our model identified the changes in the intercondylar notch, sex, and symptomatic status.

![](images/page_30_image_6.jpg)

![](images/page_30_chart_7.jpg)

(b) FDG-PETand imaging variables

(a) Attention maps on an axial FDG-PET slice

![](images/page_30_chart_10.jpg)

(c) Importances of other variables

Fig. 10.

Interpretability of our method’s prediction on a selective sample from the ADNI dataset.

Fi 11 g. .

![](images/page_31_image_7.jpg)

![](images/page_31_image_8.jpg)

![](images/page_31_image_9.jpg)

(a) Cases with attention maps primarily overlapping with brain regions

![](images/page_31_image_11.jpg)

![](images/page_31_image_12.jpg)

![](images/page_31_image_13.jpg)

(b) Cases with attention maps overlapping with both brain and background regions

Attention maps on axial FDG-PET slices. Three axial slices on each row belong to the same PET scan.

TABLE I

Dataset Statistics. Subjects Are Patient Knee joints, and Patient brains for OAI, and ADNI, Respectively

| Dataset | Task | # subjects |
| --- | --- | --- |
| OAI | OA structural prognosis | 8,953 |
| ADNI | AD clinical status prognosis | 1,307 |

TABLE II

Input Variables for Forecasting Knee OA Severity Grades

<table><tbody><tr><td>Group</td><td>Variable name</td><td>Data type</td></tr><tr><td>Raw imaging</td><td>Knee X-ray</td><td>2D</td></tr><tr><td rowspan="6">Clinical Variables</td><td>Age</td><td>Numerical</td></tr><tr><td>WOMAC</td><td>Numerical</td></tr><tr><td>Sex</td><td>Categorical</td></tr><tr><td>Injury</td><td>Categorical</td></tr><tr><td>Surgery</td><td>Categorical</td></tr><tr><td>BMI</td><td>Numerical</td></tr></tbody></table>

TABLE III

Input Variables for Forecasting Clinical Statuses of Alzheimer’s Disease. See Sec. IV-E.2 for Acronyms

<table><tbody><tr><td>Group</td><td>Variable name</td><td>Data type</td></tr><tr><td>Raw imaging</td><td>FDG-PET</td><td>3D</td></tr><tr><td rowspan="6">MRI measures</td><td>Hippocampus</td><td>Numerical</td></tr><tr><td>Whole brain</td><td>Numerical</td></tr><tr><td>Entorhinal</td><td>Numerical</td></tr><tr><td>Fusiform gyrus</td><td>Numerical</td></tr><tr><td>Mid. temp. gyrus</td><td>Numerical</td></tr><tr><td>Intracranial vol.</td><td>Numerical</td></tr><tr><td rowspan="5">Clinical variables</td><td>Sex</td><td>Categorical</td></tr><tr><td>Marriage</td><td>Categorical</td></tr><tr><td>Race</td><td>Categorical</td></tr><tr><td>Ethnicity</td><td>Categorical</td></tr><tr><td>Education</td><td>Numerical</td></tr><tr><td rowspan="4">Cognitive tests</td><td>CDRSB</td><td>Numerical</td></tr><tr><td>ADAS11</td><td>Numerical</td></tr><tr><td>MMSE</td><td>Numerical</td></tr><tr><td>RAVLT</td><td>1D</td></tr><tr><td rowspan="5">Cerebrospinal fluid</td><td>A-Beta</td><td>Numerical</td></tr><tr><td>Tau</td><td>Numerical</td></tr><tr><td>Ptau</td><td>Numerical</td></tr><tr><td>Moca</td><td>Numerical</td></tr><tr><td>Ecog</td><td>1D</td></tr><tr><td rowspan="2">Risk factors</td><td>Apolipoprotein E4</td><td>Numerical</td></tr><tr><td>Age</td><td>Numerical</td></tr></tbody></table>

TABLE IV

Hyperparameter and Model Selection Based on CV Performances on the KL-based Knee OA Prognosis Prediction Task. BA\* Indicates the Averages of BAs of the Targets at the Baseline and the First 4 Years

<table><tr><td>Depth</td><td># of [CLS]</td><td> $\mathbf { F F N _ { 0 : \mathit { T } } }$ </td><td>λ</td><td>Image rep.</td><td>BA* (%)</td></tr><tr><td>2</td><td></td><td></td><td></td><td></td><td>59.2</td></tr><tr><td>4</td><td>9</td><td>Separate</td><td>0.5</td><td>Average pool</td><td>59.4</td></tr><tr><td>6</td><td></td><td></td><td></td><td></td><td>59.2</td></tr><tr><td rowspan="4">4</td><td>1</td><td>Common</td><td></td><td></td><td>58.3</td></tr><tr><td>9</td><td>Common</td><td>0.5</td><td>Average pool</td><td>59.8</td></tr><tr><td>1</td><td>Separate</td><td></td><td></td><td>59.7</td></tr><tr><td>9</td><td>Separate</td><td></td><td></td><td>59.4</td></tr><tr><td rowspan="5">4</td><td></td><td></td><td>0.0</td><td></td><td>59.1</td></tr><tr><td></td><td></td><td>0.25</td><td></td><td>58.9</td></tr><tr><td>9</td><td>Common</td><td>0.5</td><td>Average pool</td><td>59.8</td></tr><tr><td></td><td></td><td>0.75</td><td></td><td>56.1</td></tr><tr><td></td><td></td><td>1.0</td><td></td><td>56.7</td></tr><tr><td>4</td><td>9</td><td>Common</td><td>0.5</td><td>Average pool [CLS] head</td><td>59.8 58.7</td></tr></table>

TABLE V

Effect of the Consistency Term on Performance and Calibration (K-Fold Cross-Validation). Reported Results Are Averages of BAs and ECEs Over the First 4 Years

| Grading | JSL | JSM | AD |
| --- | --- | --- | --- |
| λ | BA ECE | BA ECE | BA ECE |
| Without ℒ<sub>cons</sub> <sub>0</sub> | 63.2 1.4 | 64.7 8.8 | 86.8 7.5 |
| 0.250.50With ℒ<sub>cons</sub>0.751 | 63.1 1.564.9 1.864.8 1.864.6 1.7 | 64.5 8.765.3 9.665.1 9.565.2 9.5 | 86.8 8.387.3 7.987.3 8.186.7 9.2 |

TABLE VI

Ablation Study on Imaging and non-imaging Combination With k-Fold Cross-Validation (K = 5 and K = 10 for OAI and ADNI, Respectively). Channel-Wise Approach (Ours) Is Compared to the Sequence-Wise Approach, Concatenating Imaging Embeddings Produced by the Block R With Projected Non-Imaging Embeddings Outputted by the Block C. Reported Results Are Averaged BAs and ECEs Over the First 4 Years

| Grading | Setting | BA (%, ↑) | ECE (%, ↓) |
| --- | --- | --- | --- |
| KL | Channel-wise Sequence-wise | 59.857.5 | 14.717.2 |
| JSL | Channel-wise Sequence-wise | 64.962.9 | 1.81.7 |
| JSM | Channel-wise Sequence-wise | 65.364.7 | 9.612.8 |
| AD | Channel-wise Sequence-wise | 87.386.2 | 7.98.1 |

TABLE VII

CV Performance and Calibration Comparisons on the ADNI Data (Mean and Standard Errors Over 5 Random Seeds). The Best Performances With and Without Substantial Differences Are Indicated by Bold and Underlined Values, respectively. The Substantial Improvement Is Determined by Whether the Best Performance Overlaps With Any Other method’s. \* and \*\* Indicate the Statistically Significant Differences Between CLIMATv2 vs. Each Baseline via Wilcoxon signed-Rank Tests $\mathrm{P} < 0.05   and   ***p < 0.001$ Respectively)

| Year | Method | BA (%, ↑) | mROCAUC (%, ↑) | ECE (%, ↓) |
| --- | --- | --- | --- | --- |
| 1 | FCN GRU LSTM MMTF Reformer Informer AutoformerCLIMATv1CLIMATv2 | 87.6±0.2**87.1±0.3**87.9±0.2**88.2±1.080.8±1.0**78.4±1.5**85.2±0.3**90.1±0.190.4±0.1 | 96.6±0.1**96.6±0.1**96.8±0.1**96.4±0.8*93.6±0.7**93.1±0.6**96.0±0.1**97.6±0.1*98.0±0.1 | 9.5±0.3**8.6±0.4*8.7±0.3**23.3±0.4**9.6±0.3**10.0±0.4**7.8±0.2*6.7±0.26.5±0.1 |
| 2 | FCN GRU LSTM MMTF Reformer Informer AutoformerCLIMATv1CLIMATv2 | 85.5±0.2*85.1±0.2*85.7±0.3*85.4±0.678.8±0.9**78.1±1.3**83.7±0.3**87.2±0.087.2±0.2 | 95.7±0.1*95.6±0.1*95.7±0.2*95.3±0.792.5±0.6**92.9±0.4**95.2±0.1**96.6±0.096.6±0.1 | 9.2±0.2*9.7±0.2*9.3±0.722.3±0.4**9.2±0.2*8.6±0.18.6±0.29.1±0.2*7.9±0.3 |
| 4 | FCN GRU LSTM MMTF Reformer Informer AutoformerCLIMATv1CLIMATv2 | 80.7±0.3*81.7±0.181.0±0.7*80.6±0.776.7±0.9**71.6±0.9**80.5±0.3**83.0±0.282.8±0.1 | 93.7±0.193.8±0.193.5±0.293.0±0.690.5±0.5**87.4±0.3**93.3±0.1**94.5±0.194.2±0.1 | 9.6±0.3*12.6±0.4**12.4±0.6**17.9±0.3**11.1±0.5*12.6±0.3**9.5±0.29.6±0.3*9.2±0.2 |