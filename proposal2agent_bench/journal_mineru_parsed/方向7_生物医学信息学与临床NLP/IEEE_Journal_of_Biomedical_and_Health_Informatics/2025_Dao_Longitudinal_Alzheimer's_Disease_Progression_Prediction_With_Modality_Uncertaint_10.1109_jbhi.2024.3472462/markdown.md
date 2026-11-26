Published in final edited form as: IEEE J Biomed Health Inform. 2025 January ; 29(1): 259–272. doi:10.1109/JBHI.2024.3472462.

# Longitudinal Alzheimer’s Disease Progression Prediction With Modality Uncertainty and Optimization of Information Flow

**Duy-Phuong Dao [Member, IEEE]**, Department of Artificial Intelligence Convergence, Chonnam National University, Gwangju 61186, South Korea

**Hyung-Jeong Yang [Member, IEEE]**, Department of Artificial Intelligence Convergence, Chonnam National University, Gwangju 61186, South Korea

**Jahae Kim**, Department of Artificial Intelligence Convergence, Chonnam National University, Gwangju 61186, South Korea; Department of Nuclear Medicine, Chonnam National University Hospital, Gwangju 61469, South Korea

**Ngoc-Huynh Ho [Member, IEEE]** Department of Artificial Intelligence Convergence, Chonnam National University, Gwangju 61186, South Korea

**for the Alzheimer’s Disease Neuroimaging Initiative**

## Abstract

Alzheimer’s disease (AD) is a global neurode-generative disorder that affects millions of individuals worldwide. Actual AD imaging datasets challenge the construction of reliable longitudinal models owing to imaging modality uncertainty. In addition, they are still unable to retain or obtain important information during disease progression from previous to followup time points. For example, the output values of current gates in recurrent models should be close to a specific value that indicates the model is uncertain about retaining or forgetting information. In this study, we propose a model which can extract and constrain each modality into a common representation space to capture intermodality interactions among different modalities associated with modality uncertainty to predict AD progression. In addition, we provide an auxiliary function to enhance the ability of recurrent gate robustly and effectively in controlling the flow of information over time using longitudinal data. We conducted comparative analysis on data from the Alzheimer’s Disease Neuroimaging Initiative database. Our model outperformed other methods across all evaluation metrics. Therefore, the proposed model provides a promising solution for addressing modality uncertainty challenges in multimodal longitudinal AD progression prediction.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work is licensed under a Creative Commons Attribution 4.0 License. For more information, see [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Corresponding authors: Hyung-Jeong Yang; Jahae Kim. hjyang@jnu.ac.kr; jhbt0607@hanmail.net.</span></small>

## Keywords

Multimodal longitudinal data; modality uncertainty; variational autoencoder; recurrent gate; Alzheimer’s disease progression

## I. Introduction

ALZHEIMER’S disease (AD) represents a growing global health challenge with profound social and economic implications. It is the most common form of dementia, affecting millions of individuals worldwide. Recent estimates [1], [2] have shown that the number of Alzheimer’s cases has reached a staggering figure globally, with millions of new diagnoses each year. The impact of Alzheimer’s on daily life is profound, not only for those directly affected but also for their families and caregivers. However, there are treatments available only for the early-onset stages of AD, including normal cognitive (NC) and mild cognitive impairment (MCI) [3], [4]. Therefore, proactive measures in diagnosing and anticipating AD progression are essential for developing an optimal treatment plan for patients at early stages.

Recently, the integration of multimodal data in deep-learning models has become increasingly prevalent and has exhibited several advantages across various domains. In particular, the combination of neuroimaging modalities, including positron emission tomography (PET) and magnetic resonance imaging (MRI), has yielded significant performance improvement in many applications in the medical field such as diagnosis [5], [6], [7], segmentation [8], and survival analysis [9]. Therefore, most researchers [10], [11], [12], [13], [14] combine information from unimodal neuroimaging (MRI or PET) to diagnose the clinical status or predict the AD progression. Moreover, other researchers [15], [16], [17], [18] have demonstrated superior performance diagnostic outcomes when using multimodal neuroimaging MRI and PET data. However, these methods cannot solve the issue of modality uncertainty in practice, primarily because this may be due to the high cost of medical imaging. Additionally, when using longitudinal multimodal data, it is common to encounter several types of missing data, such as arbitrary missing modalities, partially missing visits, and completely missing visits. These missing data, regarded as modality uncertainty issue, can adversely affect the quality and reliability of disease prediction.

To address this data uncertainty issue, previous methods have applied various variational autoencoders [19], [20] or generative adversarial networks (GANs) [21] to learn correlations among modalities for AD diagnosis. However, these methods are not designed for disease progression, especially for AD predictions using longitudinal data. In addition, these methods cannot reconstruct the observed modality and generate the missing modality, which is essential for supporting the learning of more meaningful feature representations.

Additionally, longitudinal data are commonly processed with recurrent neural networks (RNNs), such as long short-term memory (LSTM) networks. The LSTM mechanism is specifically designed to tackle the vanishing gradient problem, enabling the capture of long-term dependencies in sequential data. Specifically, the forget gate is responsible for determining which information needs to be discarded or retained from the cell state.

However, when the training data are not well-scaled, the output values of the forget gate may not be distributed well [22]. This can impact the model’s ability to learn and retain information over long sequences. Therefore, the conventional forget gate should be reformulated to enhance the ability to remember valuable information and alleviate irrelevant ones. In this study, we propose a model that can extract and constrain each tested modality into a common representation space to capture intermodality interactions among different modalities considering modality uncertainty. It is an end-to-end longitudinal multimodal disease progression prediction network (LMDP-Net) used to predict AD progression in the followup years. In addition, we introduce a novel auxiliary function to enhance the learning of temporal longitudinal representation which effectively retains optimal information flow over the time points. The contributions of this study can be summarized as follows:

The modality uncertainty problem is solved to allow predictions of the followup years using multimodal neuroimaging, biomarkers, genetics, and demographics. Our model, known as LMDP-Net, can operate in diverse practical situations, such as those associated with current visit information only, and with past and current visit information cases associated with data ambiguity.

We propose a module (called Multimodal Neuroimaging Representation Fusion (M3VAE)) to learn the fused image representation from multimodal neuroimaging data, which include MRI and PET images. This module handles the modality ambiguity problem by merging all observed image representations with the same distribution as it learns and transforms the latent representation of each modality into a common distribution.

We propose an encoding module (called IRLSTM) to maintain and update the cell state over time by integrating an auxiliary function into the forget gate of the LSTM mechanism. This module enables the model to capture long-term dependencies effectively and robustly in longitudinal data cases.

We conduct comprehensive experiments on the data collected from the AD Neuroimaging Initiative (ADNI) database, which is the largest AD database. The experimental results demonstrate that our proposed method outperforms the state-of-the-art methods in terms of all the evaluation metrics.

The subsequent sections of this paper are organized as follows: Section II provides an overview of previous studies related to predictions on disease progression. The specifics of the proposed model are outlined in Section III. Section IV presents the experiment results, along with a comparison to existing methods. Section V provides the visualization, analysis, and discussion. Finally, Section VI encapsulates our findings and conclusions.

## II. Related Work

In this section, we present a thorough review of previous research endeavors focused on disease progression prediction. Sukkar et al. [23] used four input features, including the hippocampus volumes, changes in the hippocampus between successive visits, ventricular volumes, and changes in the ventricles between successive visits. Six Hidden Markov Models were employed to predict the status of AD in six subsequent visits. Doody et al. [24] estimated the correlations between different cognitive scores using the effects of linear regression models. However, these approaches did not consider the data uncertainty challenge or the use of imaging data.

Recently, several RNN-based approaches [25], [26], [27], [28], [29], [30] have been proposed to handle uncertain variables in sequential data. GRU-D model [29] employed two trainable decays, one for combining the global mean values and the last predicted values from the previous visit to impute the uncertain values while the other was integrated into the GRU model to decrease influences of historical information when these were missing. MRNN model [30] employed a bidirectional RNN, which incorporated hidden states from both forward and backward directions to impute uncertain values and predict disease status. BRIST model [27] imputed the uncertain values by considering the temporal and multivariate relations among input features. The imputed values were then fed into the encoding module of a bidirectional RNN model to predict the subsequent variables and clinical status. LSTM-T model [28] adapted the imputation module of the BRIST [27] model to impute the uncertain values and incorporated the masking vector into the encoding module of the vanilla LSTM to inform the model in which the imputed values were derived from (imputation module).

Ho et al. [26] proposed a multi-task learning (called BiPro) to address three issues including biomarker forecasting, uncertain value imputation, and prediction of disease status. They imputed the uncertain values by incorporating both statistical and dynamic features. Additionally, others [31], [32], [33] leveraged the capability of GANs in capturing the complex distribution and temporal dependencies of input features in time-series data for imputing uncertain values. However, the encoding modules of these aforementioned methods are based on variants of RNNs including GRU and LSTM. These RNN models summarize information from the current input and the previous hidden state via gated weights. Therefore, the current information is prone to lose impact as it propagates through several consecutive time points. To address this issue, we reformulated the recurrent gate (e.g., the forget gate in LSTM) to enable the model to retain more useful information from the previous time points while alleviating the irrelevant one.

Another issue is that the aforementioned approaches do not include imaging modality features as part of the input features. In contrast, the integration of imaging modalities significantly enhances the diagnostic capabilities available to medical experts. Lei et al. [34] proposed a feature selection model using extracted MRI features to predict clinical scores. Ouyang et al. [35] combined respectively convolutional neural network (CNN) and RNN mechanisms to extract latent features from MRI and predict disease status. Ho et al. [36] et al. employed biomarkers, demographics, cognitive scores, and MRI to predict disease progression using a stacked polynomial attention network. However, these approaches only considered MRI as an imaging modality and did not use PET images that can detect early biological changes in the brain associated with AD, such as the accumulation of beta-amyloid plaques and tau tangles.

Several studies incorporated both MRI and PET to diagnose the disease status. However, to the best of our knowledge, the study by Xu et al. [37] is the first study that combined multimodal imaging data to predict the disease status in followup years, despite the arbitrarily missing imaging modalities. This method stacked the imaging modality uncertainty issue by finding a latent representation that can reconstruct input modalities at each time point and each patient using degradation modules. However, we have determined that this method is not suitable for practical applications. This is because the degradation modules still need to update parameters to find a suitable latent presentation before predicting new input data after the completion of model training.

MVAE [38] and MMVAE [39] models have proposed the learning of the fused latent representation from multimodal data and reconstruction of the input data. They used a dedicated encoder for each modality and regularized the latent features of each modality into a well-known distribution before merging them. The fused latent feature inherits this well-known distribution by ensuring that all latent features follow the same distribution. Even when some modalities are missing, the distribution of the fused latent feature remains unchanged, thus enabling it to be used for reconstructing the input data. Consequently, these methods can address the modality uncertainty issue. However, they are associated with certain limitations; MVAE struggles to merge latent spaces from one or a subset of all modalities, while MMVAE excels in cross-modality generation but falls short in producing a sharp distribution in the latent space from multimodal data. In this study, we propose a model to learn effectively a fused latent representation that can address the aforementioned drawbacks. Our proposed method can produce sharper distributions of the latent space from both unimodal and arbitrary subsets of all available modalities. We employ the product-of-expert method (PoE) [40] to generate the latent spaces with a sharp distribution and then fed them into multiple decoders to reconstruct all modalities.

## III. Proposed Methods

In this section, we describe our model to predict longitudinal AD progression (LMDP-Net) that consists of four main modules: M3VAE, Imputation, Encoding (IRLSTM), and Prediction. M3VAE is used to extract the fused latent representation of multimodal neuroimaging to solve the issues pertaining to the absence of any specific image modalities. The Imputation module aims to fill in information about missing visits and followup visits. IRLSTM is used to enhance the ability to remember valuable information by reformulating the forget gate. Finally, the Prediction module uses the learned information from the Encoding module to predict the clinical status and estimate the bioinformatics of the patient during followup visits. The overall architecture of our proposed method is illustrated in Fig. 1.

## A. Notations

To enhance comprehension, we summarize the primary symbols and notations employed in this study and their descriptions, in Table I. We first hypothesize that the current visit of an individual is the $T ^ { t h }$ visit. We denote the recorded data as $X ^ { m o d } = \{ x _ { 1 } ^ { m o d } , x _ { 2 } ^ { m o d } , \ldots , x _ { T + K } ^ { m o d } \}$ , where $x _ { t } ^ { m o d }$ represents the recorded data at the $t ^ { t h }$ visit, and mod indicates the type of data. For each individual, we denote MRI and PET as imaging modalities $X ^ { i m g } ,$ while biomarkers, genetics, and demographics are denoted as non-image features $X ^ { o t h e r }$ . Let $Y = \{ y _ { 1 } , \ldots , y _ { T } , y _ { T + 1 } , \ldots , y _ { T + K } \}$ represent the diagnosis set at (T+F) visits, where T-1 is the number of historical visits and F is the number of followup visits.

Let $\delta _ { t }$ denote the latency from the last observed visit until the $t ^ { t h }$ visit. We provide a masking vector $m _ { t } \in \{ 0 , 1 \}$ to represent which elements are observed at the $t ^ { t h }$ visit. The variables $\delta _ { t }$ and mt are defined as follows (see (1) and (2)),

$$
m _ { t , e } ^ { m o d } = \left\{ \begin{aligned} & 1 \text { if } x _ { t , e } = 1 \\ & 0 \text { otherwise } \end{aligned} \right.\tag{1}
$$

$$
\delta _ { t , e } = \left\{ \begin{aligned} & s _ { t } - s _ { t - 1 } + \delta _ { t - 1 , e } \text { if } t > 1 , m _ { t - 1 , e } ^ { m o d } = 0 \\ & s _ { t } - s _ { t - 1 } \quad \text { else if } t > 1 , m _ { t - 1 , e } ^ { m o d } = 1 \\ & 0 \quad \text { else if } t = 1 \end{aligned} \right.\tag{2}
$$

where $m _ { t ,   e } ,   \delta _ { t ,   e } ,   s _ { t } ,$ and mod are the mask, interval time, timestamp of $\cdot e ^ { t h }$ input element at $t ^ { t h }$ and type of input data, respectively. Fig. 2 shows an example of the notations.

## B. Modality Uncertainty

This module aims to extract the latent representation of multimodal neuroimaging by focusing on MRI and PET, as shown in Fig. 3. We assume that if the MRI is uncertain (missing), the PET image will take on the role of the uncertain MRI. Therefore, the latent representations of the MRI and PET should be similar or approximate. To address the problem of multimodal imaging uncertainty, we first extracted latent representation from each modality using each modality-specific encoder. These were transformed into a common parameterized distribution (e.g., Gaussian distribution) that is parameterized by a resampled mean $\mu _ { t } ^ { ( i m g ,   c ) }$ and resampled standard deviation $\sigma _ { t } ^ { ( i m g ,   c ) }$ (see (3) and (4)).

$$
\mu _ { t } ^ { ( i m g ,   c ) } = W _ { \mu } ^ { ( c ) } ( \Phi _ { ( c ) } ( x _ { t } ^ { ( i m g ,   c ) } ) )\tag{3}
$$

$$
\sigma _ { t } ^ { ( i m g ,   c ) } = W _ { \sigma } ^ { ( c ) } ( \Phi _ { ( c ) } ( ( x _ { t } ^ { ( i m g ,   c ) } ) )\tag{4}
$$

We then adopted the PoE method [40] for merging by generating a fused latent representation (see (5), (6), and (7)). The fused latent representation is also expected to conform to a Gaussian distribution when merging all modality-specific latent representations as all these representations are assumed to adhere to a Gaussian distribution. Therefore, the fused latent representation still exhibits the properties of a Gaussian distribution even when an imaging modality is missing.

$$
{ T _ { t } ^ { ( i m g ,   c ) } = { ( \sigma _ { t } ^ { ( i m g ,   c ) } ) } ^ { - 2 } }\tag{5}
$$

$$
\sigma _ { t } ^ { ( f u s e d ,   n ) } = \left( \sum T _ { t } ^ { ( i m g ,   c ) } m _ { t } ^ { ( i m g ,   c ) } \right) ^ { - 0 . 5 }\tag{6}
$$

$$
\mu _ { t } ^ { ( f u s e d , n ) } = \left( \sum \mu _ { t } ^ { ( i m g , c ) } T ^ { ( i m g , c ) } m _ { t } ^ { ( i m g , c ) } \right) \left( \sigma _ { t } ^ { ( f u s e d , n ) } \right) ^ { 2 }\tag{7}
$$

where $\mu _ { t } ^ { ( i m g ,   c ) }$ and $\sigma _ { t } ^ { ( i m g ,   c ) }$ are the sampled mean and standard deviation of latent features of the $c ^ { t h }$ modality at the $t ^ { t h }$ visit, respectively, $\Phi _ { ( c ) }$ is a set of trainable parameters of an encoder for the $c ^ { t h }$ modality, and $W _ { \mu } ^ { ( c ) }$ and $W _ { \sigma } ^ { ( c ) }$ are trainable parameters for the sampling mean and standard deviation from the output of encoder for the $c ^ { t h }$ modality.

Moreover, to extract the fused latent representation in a more meaningful way, we sampled multiple fused latent representations $z _ { t } ^ { ( f u s e d ,   n ) }$ using $\mu _ { t } ^ { ( f u s e d ,   n ) }$ and $\sigma _ { t } ^ { ( f u s e d ,   n ) }$ (see (8)), where n denotes a binary code among $2 ^ { C } - 1$ binary codes. For example, with two imaging modalities, we will extract the fused latent representations $\bar { z } _ { t } ^ { ( f u s e d ,   0 1 ) } , \; \bar { z } _ { t } ^ { ( f u s e d ,   1 0 ) }$ , and $Z _ { t } ^ { ( f u s e d , 1 1 ) }$ that are only associated with the $1 ^ { s t }$ imaging modality, $2 ^ { n d }$ imaging modality, and combinations of the $1 ^ { s t }$ and $2 ^ { n d }$ imaging modalities, respectively. Finally, we sequentially fed each one of elements of $\{ z _ { t } ^ { ( f u s e d ,   0 1 ) } ; z _ { t } ^ { ( f u s e d ,   1 0 ) } ; z _ { t } ^ { ( f u s e d ,   1 1 ) } \}$ into the modality-specific decoders $\Theta _ { ( c ) }$ to reconstruct the input images (see (9)). This ensures that our module can reconstruct both the observed and uncertain modalities using arbitrary combinations of the observed modalities. Therefore, we can extract and fuse all the observed imaging modalities into a fused latent representation effectively.

$$
\boldsymbol { z } _ { t } ^ { ( f u s e d ,   n ) } = \boldsymbol { \mu } _ { t } ^ { ( f u s e d ,   n ) } + \boldsymbol { \sigma } _ { t } ^ { ( f u s e d ,   n ) } \odot \mathcal { N } ( 0 , 1 )\tag{8}
$$

$$
\hat { x } _ { t } ^ { ( c ,   n ) } = \Theta _ { ( c ) } ( z _ { t } ^ { ( f u s e d ,   n ) } )\tag{9}
$$

where $\Theta _ { ( c ) }$ is the decoder of $c ^ { t h }$ modality, $\mathcal { N } ( 0 , 1 )$ is a Gaussian distribution, and $\hat { \boldsymbol { x } } _ { t } ^ { ( c , n ) }$ is the $c ^ { t h }$ reconstructed modality from a set of input modalities with binary code n.

Additionally, it is important to note that the $\mu _ { t } ^ { ( f u s e d ) }$ will be used for downstream tasks instead of $\boldsymbol { \mathcal { Z } } _ { t } ^ { ( f u s e d ,   n ) }$ because $\boldsymbol { \mathcal { Z } } _ { t } ^ { ( f u s e d ,   n ) }$ introduces randomness $\mathcal { N } ( 0 , 1 )$ , thus leading to more diverse representations for the same input. The fused sampled mean latent representation $\mu _ { t } ^ { ( f u s e d ) }$ for the downstream task can be selected as follows (see (10)),

$$
\mu_{t}^{(fused)} = \left\{ \begin{aligned} &\mu_{t}^{(fused,10)}   if MRI is observed, PET is missing,  \\ &\mu_{t}^{(fused,01)}   if MRI is missing, PET is observed,  \\ &\mu_{t}^{(fused,11)}   if MRI and PET are observed \end{aligned} \right.\tag{10}
$$

We concatenate the fused image feature representation $\mu _ { t } ^ { ( f u s e d ) }$ and non-image features $x _ { t } ^ { ( o t h e r ) }$ (e.g., biomarkers, demographics, and genetics) as longitudinal input $x _ { t } .$ Additionally, we use the diagnosis $y _ { t }$ as the input by concatenating with $x _ { t } .$ This assists our model in knowing the disease status and its progression from past visits. We use the predicted values from the previous visit and the masking vector m<sub>t</sub> to impute the other modalities’ uncertain values. It is important to note that we used the global mean to impute uncertain values without using this imputation module on the first visit. The way to measure imputed values is described as follows (see (11)-(15)):

$$
x _ { t } = [ \mu _ { t } ^ { ( f u s e d ) } , x _ { t } ^ { ( o t h e r ) } ]\tag{11}
$$

$$
\widetilde { u } _ { t } = [ x _ { t } , y _ { t } ]\tag{12}
$$

$$
m _ { t } = \left[ m _ { t } ^ { ( i m g ) } , m _ { t } ^ { ( o t h e r ) } , m _ { t } ^ { ( y ) } \right]\tag{13}
$$

$$
\widehat { u } _ { t } = [ \widehat { x } _ { t   -   1 } , \widehat { y } _ { t   -   1 } ]\tag{14}
$$

$$
u _ { t } = m _ { t } \odot \widetilde { u } _ { t } + ( 1 - m _ { t } ) \odot \widehat { u } _ { t }\tag{15}
$$

where [,] denotes the concatenation operation and ⊙ denotes the element-wise multiplication.

## C. Optimization of Information Flow

We modeled an auxiliary function to enhance the ability of recurrent gates robustly and effectively in controlling the flow of information over time using longitudinal data. The auxiliary function is integrated into the forget gate for temporal feature learning in longitudinal data, as shown in Fig. 4. It robustly addresses the aforementioned issue, including the capability of the forget gate to distinguish between observed and imputed data. We employed a hidden decay weight $\gamma _ { h _ { t } , \mathbf { \Sigma } }$ derived from the interval time $\delta _ { t _ { 2 } }$ to estimate the estimated current hidden state $\hat { h } _ { t }$ . If the value of δ<sub>t</sub> is high, the value of $\gamma _ { h _ { t } }$ will be low, and vice versa. Therefore, this property helps the model to filter knowledge from previous visits to optimize the information flow. The value of $\hat { h } _ { t }$ is estimated as follows (see (16) and (17)):

$$
\gamma _ { h _ { t } } = e ^ { \displaystyle - ( \operatorname* { m a x } ( 0 , W _ { \gamma _ { h } } \delta _ { t } + b _ { \gamma _ { h } } ) ) }\tag{16}
$$

$$
\hat { h } _ { t } = h _ { t - 1 } \odot \gamma _ { h _ { t } }\tag{17}
$$

where $W _ { \gamma _ { h } }$ and $b _ { \gamma _ { h } }$ are weight and bias parameters, respectively.

Then, the masking vector $m _ { t }$ is incorporated into the calculations of the gates to have information about observed or uncertain data. The mathematical expressions for the update functions of the proposed module are given by the following equations (see (18)-(20)):

$$
\hat { c } _ { t } = \sigma ( W _ { u c } u _ { t } + W _ { h c } \hat { h } _ { t } + W _ { m c } m _ { t } + b _ { c } )\tag{18}
$$

$$
\boldsymbol { o } _ { t } = \sigma ( \boldsymbol { W } _ { u o } \boldsymbol { u } _ { t } + \boldsymbol { W } _ { h o } \hat { \boldsymbol { h } } _ { t } + \boldsymbol { W } _ { m o } \boldsymbol { m } _ { t } + \boldsymbol { b } _ { o } )\tag{19}
$$

$$
f _ { t } = \sigma ( W _ { u f } u _ { t } + W _ { h f } \hat { h } _ { t } + W _ { m f } m _ { t } + b _ { f } )\tag{20}
$$

Typically, the updated cell state $c _ { t }$ is formulated as follows (see (21)):

$$
c _ { t } = f _ { t } \odot c _ { t - 1 } + ( 1 - f _ { t } ) \odot \widehat { c } _ { t }\tag{21}
$$

However, as mentioned, the output values of the forget gate should be closer to zero or one to ensure improved discarding or retaining of information from the previous state.

Therefore, we provide a formula that combines the forget gate and an auxiliary function $\psi ( f _ { t } )$ to calculate the new forget gate $g _ { t } = f _ { t } + \psi ( f _ { t } )$ . The new forget gate $g _ { t }$ should have similar properties as those of the Sigmoid function [22], [25]:

**1.** Differentiability: It is differentiable everywhere, which is crucial for gradient-based optimization algorithms. Differentiability enables the use of backpropagation for training neural networks.

**2.** Boundedness: The new forget gate g<sub>t</sub> maps its input to the range [0, 1] to control the flow of information.

**3.** Monotonicity: The $g _ { t }$ value must be monotonically increasing in the range [0, 1].

**4.** Symmetricity: It should be symmetric around 0.5in terms of geometric sense that may be preferred for creating balanced and harmonious patterns.

To ensure that the new forget gate $g _ { t }$ value is closer to zero or one, the auxiliary function $\psi ( f _ { t } )$ should be positive when $f _ { t } > 0 . 5 _ { \mathrm { i } } ^ { \mathrm { s } }$ otherwise, $\psi ( f _ { t } )$ should be negative when $f _ { t } < 0 . 5 .$ We observed that $\psi ( f _ { t } ) = - \sin ( f _ { t } \pi )$ cos $( f _ { t } \pi )$ perfectly satisfies the above condition. It also meets the Differentiability property. However, it is important to note that the output values of $f _ { t }$ and $g _ { t }$ are between zero and one. Therefore, the absolute value of $\psi ( f _ { t } )$ must be lower than min $( f _ { v } , 1 - f _ { t } ) ,$ , or equivalently, $\psi ( f _ { t } ) \in [ - 0 . 5 , 0 . 5 ] ,$ , to satisfy the Boundedness property. Unfortunately, the value of the function $- s i n ( f _ { t } \pi )$ cos( $( f _ { t } \pi )$ is not always in the range [−0.5, 0.5], as shown in Fig. 5(a). Hence, we need to identify a factor $\beta$ to reduce the value $\mathbf { o f }   -   s i n ( f _ { t } \pi )$ cos( $( f _ { t } \pi )$ by dividing it by $\beta .$ We assumed that $g_{t}=f_{t}-\frac{\sin(f_{t}\pi)\cos(f_{t}\pi)}{\beta}$ satisfies the Boundedness property. The function $g _ { t }$ is required to be monotonically increasing; therefore, the derivative of $\Gamma _ { g _ { t } }$ is always non-negative over an interval (meaning that $g _ { t } ^ { ' } = 1 - \frac { \pi   \cos ( 2 \pi f _ { t } ) } { \beta } >   = 0$ over $f _ { t } \in [ 0 , 1 ] )$ . Therefore, $\beta$ must be greater than or equal to π to satisfy both Boundedness and Monotonicity properties. We set $\beta = \pi$ so that the value of $g _ { t }$ is as close to zero or one as possible. Consequently, the new forget gate $g _ { t _ { 2 } }$ shown in Fig. 5, is formed as follows (see (22)):

$$
g_{t}=f_{t}-\frac{\sin(f_{t}\pi)\cos(f_{t}\pi)}{\pi}\tag{22}
$$

$$
c _ { t } = g _ { t } \odot c _ { t - 1 } + ( 1 - g _ { t } ) \odot \hat { c } _ { t }
$$

The current cell $c _ { t }$ and hidden state ℎ<sub>t</sub> are calculated as follows (see (23) and (24)):

(23)

$$
h _ { t } = o _ { t } \odot t a n h ( c _ { t } )\tag{24}
$$

where the hidden state $h _ { t }$ serves as a summary of the information processed by the IRLSTM up to time step t. It is used as input to the next time step t+1. In addition, the prediction module uses the hidden state ℎ<sub>t</sub> as input to forecast the variables of the subsequent visits including the estimated diagnosis $\hat { y } _ { t + 1 }$ and the estimated multimodal data $\hat { x } _ { t + 1 } .$ The forecasting data generated by these predictions can serve as input for the subsequent visit, particularly in cases in which there are uncertain data. The prediction module is defined as follows (see (25) and (26)),

$$
\hat { x } _ { t + 1 } = W _ { g } h _ { t } + u _ { t }\tag{25}
$$

$$
\hat { y } _ { t + 1 } = S o f t m a x ( W _ { y } h _ { t } + b _ { y } )\tag{26}
$$

Our proposed method consists of multiple tasks such as the prediction of progression, imputation, and imaging representation learning. Therefore, the overall objective function is the combination of multiple loss functions, described as follows (see (27)-(30)):

$$
L _ { t o t a l } = L _ { p } + L _ { i } + L _ { f }\tag{27}
$$

$$
L _ { p } = \; - \; \sum _ { t \; = \; 2 } ^ { T \; + \; K } ( y _ { t } \; \log \; \widehat { y } _ { t } ) .\tag{28}
$$

$$
\begin{aligned} &L_{i}=\sum_{t = 2}^{T + K}\mid \widehat{x}_{t}^{(Bio)}-x_{t}^{(Bio)}\mid\\ &L_{f}=-\sum_{t = 1}^{T + K}\sum_{n = 1}^{2^{C}-1}\mathbb{E}_{q_{\Phi}}\ln\ p_{\Theta}\big(x_{t}^{(mg,n)}\mid z_{t}^{(fixed,n)}\big)\\ &-\sum_{t = 1}^{T + K}\sum_{n = 1}^{2^{C}-1}KL\big[q_{\Phi}\big(z_{t}^{(fixed,n)}\mid x_{t}^{(mg,n)}\big)\parallel p_{\Theta}\big(z_{t}^{(fixed,n)}\big)\big]\big)\\ \end{aligned}\tag{29}
$$

with

$$
\begin{array} { r l } & { \mathbb { E } _ { q _ { \Phi } } \ln p _ { \Theta } \big ( x _ { t } ^ { ( i m g , n ) } \mid z _ { t } ^ { ( f u s e d , n ) } \big ) } \\ & { \quad = \mathbb { E } _ { q _ { \Phi } } \ln \big [ p _ { \Theta } \big ( x _ { t } ^ { ( i m g , 1 ) } \mid z _ { t } ^ { ( f u s e d , n ) } \big ) p _ { \Theta } \big ( x _ { t } ^ { ( i m g , 2 ) } \mid z _ { t } ^ { ( f u s e d , n ) } \big ) \big ] } \\ & { \quad = \; - M S E \big ( x _ { t } ^ { ( i m g , 1 ) } ; \widehat { x } _ { t } ^ { ( 1 , n ) } \big ) - M S E \big ( x _ { t } ^ { ( i m g , 2 ) } ; \widehat { x } _ { t } ^ { ( 2 , n ) } \big ) } \end{array}
$$

and

IEEE J Biomed Health Inform. Author manuscript; available in PMC 2025 March 04.

$$
\begin{array} { r l } & { K L \big [ q _ { \Phi } \big ( z _ { t } ^ { ( f u s e d ,   n ) } \mid x _ { t } ^ { ( i n g ,   n ) } \big ) \parallel p _ { \Theta } \big ( z _ { t } ^ { ( f u s e d ,   n ) } \big ) \big ] } \\ & { \quad \approx K L \big [ \mathcal { N } \big ( \mu _ { t } ^ { ( f u s e d ,   n ) } , \sigma _ { t } ^ { ( f u s e d ,   n ) } \big ) \parallel \mathcal { N } ( 0 , I ) \big ] } \\ & { \quad = \cfrac { 1 } { 2 } \bigg ( \big ( \mu _ { t } ^ { ( f u s e d ,   n ) } \big ) ^ { 2 } + \sigma _ { t } ^ { ( f u s e d ,   n ) } - \ln ~ \sigma _ { t } ^ { ( f u s e d ,   n ) } - 1 \bigg ) } \end{array}\tag{30}
$$

where $L _ { p } , L _ { i } ,$ and $L _ { f }$ are the disease progression prediction, imputation, and multimodal feature representation learning losses, respectively; MSE and KL are the mean-square error and Kullback-Leibler divergence losses, respectively, and $q _ { \Phi } ( . )$ and $p _ { \Theta } ( . )$ are the encoder and decoder modules, respectively.

## IV. Experimental Results and Analysis

## A. Materials and Settings

In our study, we employed the ADNIMERGE dataset (obtained from the Alzheimer’s Disease Neuroimaging Initiative (ADNI) database<sup>1</sup>) encompassing data from four public datasets, namely ADNI-G0, ADNI-1, ADNI-2, and ADNI-3. The ADNIMERGE dataset includes various types of data, such as demographic, exam and assessment, genetic, biomarker, and imaging obtained from 2430 participants across different sites from more than 16,340 visits. Our experiment involved demographics, biomarkers, genetic, and imaging (MRI and PET) data. Demographic information included age, gender, and education. Imaging data involved the use of both PET and MRI. Biomarkers consisted of six measurable indicators extracted from longitudinal T1-weighted MRI, providing detailed volumes of brain regions, such as Ventricles, Hippocampus, WholeBrain, Entorhinal, Fusiform, and MidTemp. By combining information from both MRI and biomarkers, we can leverage the complementary strengths of each type of data. The APOE4 biomarker was chosen as a genetic biomarker because it is associated with an increased risk of developing AD [41].

We initially limited the prediction of annual progression from baseline visits up to 5 (followup) years (i.e., M0, M12, M24, M36, M48, and M60) based on [42]. The selected participants had a minimum of two available visits along with the clinical diagnosis (including the baseline visit). We excluded participants with reversible diagnoses, specifically those who transitioned from mild cognitive impairment (MCI) to cognitive normal (CN) or from AD to either MCI or CN. Consequently, we acquired data for a total of 1369 patients with 5768 observed visits, comprising 971 stable patients and 398 progressive patients. The details of the cleaned dataset are outlined in Table II.

Demographic data (Dg): The database only provides the age of participants at the baseline visit. Therefore, we gradually increased the age based on interval time between the baseline visit and subsequent visit. In addition, education and age are numerical variables, we standardized them by calculating the mean and standard deviation (also called z-score normalization). The gender was converted to a one-hot encoding vector.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Data used in the preparation of this article were obtained from the Alzheimer’s Disease Neuroimaging Initiative (ADNI) database ([adni.loni.usc.edu](http://adni.loni.usc.edu)). The ADNI was launched in 2003 as a public-private partnership, led by Principal Investigator Michael W. Weiner, MD. The primary goal of ADNI has been to test whether serial magnetic resonance imaging (MRI), positron emission tomography (PET), other biological markers, and clinical and neuropsychological assessment can be combined to measure the progression of mild cognitive impairment (MCI) and early Alzheimer’s disease (AD).</span></small>

Genetic data (Gen): The APOE4 is encoded to a one-hot encoding vector.

Biomarker data (Bio): To deal with variability in brain size among different patients, we first normalized six biomarkers by dividing them by individual intracranial volumes. We applied the z-score normalization.

Imaging data: Based on [21], we employed image registration, cropping, and normalization as the primary preprocessing steps. Initially, the MRI and PET were registered to the MNI152 [43], [44] standard brain template using $\mathrm { S P M 1 } 2 ^ { 2 }$ in MATLAB R2021a. The size of the registered image was relatively large (matrix: $1 8 2 \times 2 1 8 \times 1 8 2$ voxels). As a result, the boundary regions of the image were discarded to reduce the size and eliminate irrelevant information related to the brain structure. The size of the cropped MRI and PET were $1 2 8 \times 1 6 0 \times 1 2 8 .$ Lastly, we scaled the voxel values to a range (values between zero and one) using min-max normalization.

We employed various evaluation metrics to demonstrate the effectiveness of our proposed model. For uncertain modality reconstruction, we used mean-square error (MSE) and peak signal-to-noise ratio (PSNR). For biomarker imputation, we used meanabsolute error (MAE) and mean relative error (MRE). For the prediction of AD progression, we used four common metrics, namely accuracy (Acc), precision (Pre), recall (Rec), and mean area under the receiver operating characteristic curve (mAUC).

We conducted comprehensive experiments using the Intel Xeon Gold 6326 central processing unit and Nvidia RTX A6000 graphics processing unit to train and test our proposed model and other existing models. The Adam optimizer [45] with a learning rate of 0.002 was employed to update all the model parameters. When training, we initialize the hidden state $h _ { 0 }$ with zeros. We randomly masked the diagnosis of the current visit and gathered all the information from the $( T + 1 ) ^ { t h }$ visit onward (t can be $\{ \mathrm { T } + 1 , \mathrm { T } + 2 , . . . , \mathrm { T } + \mathrm { K } \} )$ . This allows our proposed model to use both historical and current information to predict progression in K followup visits. We included all the patients diagnosed with AD during their first visit in the training set because our goal was to predict disease progression in patients at early stages of AD. We applied a 5-fold cross-validation technique for training and testing the performance. Importantly, we used the same settings mentioned above for all competing models for fair comparisons.

## B. Uncertainty Performance

We initially assessed the performance of reconstructing uncertain modalities by estimating MSE and PSNR. Our experiments were conducted under two conditions: reconstructing modalities (i) from MRI only and (ii) from PET only. We compared the proposed method with other multimodal fusion techniques, including concatenation, summation (MMVAE), and multiplication (MVAE), which are used to fuse multimodal data in latent spaces. The Table III shows that our method has better results compared with the competing methods across all scenarios. Besides, to understand the process of our multimodal fusion method, we visualize the distribution of the latent space before and after applying the PoE method, as illustrated in Fig. 6.As can be seen in the figure, before applying PoE, there are multiple distributions, each representing a different expert’s opinion. These distributions can be broad, with each expert providing a different perspective or partial information about the data. However, after applying PoE, the individual distributions are multiplied together to form a single, combined distribution. The mean $\mu ^ { ( f u s e d ) }$ and standard deviation $\sigma ^ { ( f u s e d ) }$ of the fused latent space are mostly close to 0 and 1, respectively.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>[Online]. Available: [https://www.fil.ion.ucl.ac.uk/spm/software/spm12/](https://www.fil.ion.ucl.ac.uk/spm/software/spm12/)</span></small>

We also conducted a comparison against existing methods by focusing on the two metrics of MAE and MRE to evaluate the performance of our proposed method in biomarker imputation tasks. The results in Table IV demonstrate that our proposed method has the lowest values for different input combinations. This indicates that the imputed values generated by our model are closer to the actual values than those produced by the existing methods. It is noteworthy that our imputation module was inspired by MinimalRNN; however, our model significantly outperforms the MinimalRNN model in terms of the MAE and MRE metrics. This observation indicates that our encoding module excels in learning and capturing essential information, surpassing the capabilities of the MinimalRNN’s counterpart.

## C. Effect of Auxiliary Function on Information Flow

We investigate herein the extent to which the masking vector and the auxiliary function can enhance the performance of longitudinal data prediction. Accordingly, we decomposed each component separately and performed training using all possible combinations. Table V demonstrates that integrating the masking vector can help the model identify the nonmissing input data. Furthermore, our proposed auxiliary function, combined with the masking vector, has shown superior performance compared with the vanilla LSTM model across various input data combinations, as indicated by all the evaluation metrics. Additionally we visualize the distribution of the output values of the forget gate with and without the auxiliary function, as shown in Fig. 7. Fig. 7 shows that the output values of the forget gate are redistributed and stretched closer to zero and one after integrating our novel auxiliary function. This makes the model more effective in retaining important and discarding irrelevant information. From the results reported in Table V and Fig. 7, we can conclude that our novel auxiliary can enhance the capacity of the LSTM model robustly.

## D. Comparison of Disease Progression Predictions

When evaluating the effectiveness of our proposed method in predicting disease progression, we conducted a comprehensive comparison with existing approaches. We employed the accuracy, precision, recall, and mAUC metrics as four key performance indicators. We also conducted experiments using different input data. As shown in Table VI, our LMDP-Net method achieves the outcomes of $0 . 6 2 2 2 \pm 0 . 0 1 2 8 ,   0 . 6 3 3 8 \pm 0 . 0 1 3 8 ,   0 . 6 2 9 5 \pm 0 . 0 1 6 0 ,$ and $0 . 7 8 9 9 \pm 0 . 0 1 3 0$ in terms of accuracy, precision, recall, and mAUC values when using biomarker, demographic, genetics, and multimodal imaging data. These values are

significantly higher than those achieved by existing methods. Our method also outperforms competing methods across all evaluation metrics for various input combinations. Moreover, Table VI reveals that the combination of multimodal neuroimaging data, biomarkers, genetics, and demographics significantly enhances the performance of predicting disease progression compared with the performance when only non-imaging data are used.

Additionally, we also employed t-tests to assess the proposed model quantitatively. As depicted in Table VI, our proposed method exhibits significant differences compared with all competing methods and metrics, concerning accuracy, recall, and mAUC (except for the MVAE model).

## V. Visualization, Analysis, and Discussion

In this section, we visualize the predicted biomarkers and the disease progression over the five follow-up years. Additionally, we discuss our findings regarding the use of multimodal data, the incorporation of past-visit information, and the inclusion of current diagnoses as part of the input data.

## A. Effects Following the Incorporation of Past-Visit Information

We explored the effects of information from the past visits by conducting experiments by increasing the number of past visits. As shown in Table VII, the prediction performance robustly improved across all evaluation metrics. It is important to note that using only data from the current visit results in lower performance, as we assume that the clinical diagnosis from the current visit was not available. However, by incorporating information from the past visits and the current visit, the model can inherit the clinical diagnosis from the previous method. Consequently, performance is enhanced by utilizing data from both the previous and current visits. This reveals that our proposed method can be applied in practice in many situations, including the patients’ first, second, third, and subsequent visits.

## B. Effects of Using Diagnosis At the Current Visit

To investigate the effect of diagnosis, we conducted experiments with and without using it at the current visit. As shown in Table VIII, the use of a diagnosis at the current visit yields significant performance enhancements compared with the scenario in which it was not used, thus improving accuracy and precision by more than 20%, and recall and mAUC by 14%. Therefore, we can use the actual diagnosis from the current visit at the inference stage. However, the diagnosis was not used in the current visit when the model was trained because the majority of training samples had a stable disease status (not progressing). If we use the diagnosis from the current visit, the model may exhibit a bias by predominantly learning from the diagnosis information, without taking into account other information such as biomarkers, genetics, demographics, and multimodal imaging data.

## C. Comparison Between Unimodal and Multimodal Neuroimaging Data in AD Progression Predictions

We compared the performances of the cases in which using unimodal and multimodal imaging data were used to explore the effects of multimodal neuroimaging data. The listings in Table IX show that the use of multimodal data significantly enhanced performance compared with that of unimodal data across all evaluation metrics. Moreover, we observed that the use of PET images yielded better performances compared with those associated of MRI. These observations may help medical experts and patients choose a good option to predict AD progression.

## D. Experiments on Different Hidden State Sizes

This experiment examines the performance of the proposed model with different hidden state sizes. We selected hidden state sizes of 64, 128, and 256, as shown in Table X. As shown in Table X, the hidden state size of 128 achieved the best performance. The other settings, with hidden state sizes of 64 and 256, exhibited lower accuracy and higher variance in their results. However, their performances were still superior to those of other existing methods (refer to Table VI).

## E. Visualization of the Predicted Biomarkers

We visualized the predicted biomarkers in five followup visits after the first visit. As shown in Fig. 8, the predicted biomarker values based on our LMDP-Net model agreed closely with the actual values, compared with those obtained based on the competing methods. Furthermore, although there may be noise causing fluctuations in the actual values (e.g., in biomarkers such as Entorhinal, Fusiform, Midtemp, and Hippocampus) that affect the training process, the trajectory of our predicted values remains smoother than those of other methods. Additionally, we observed a consistent trend in which the volumes of all biomarkers tended to decrease over time, except the ventricle, which increased over time. Notably, our method accurately predicts this trend without any deviation, thus demonstrating its robust performance in capturing the longitudinal changes in biomarker volumes over time.

## F. Visualization of the Disease Progression in the Followup Years

We visualized the predicted progression of disease status during five followup visits following the first visit, as shown in Fig. 9. We observed that our proposed model predicts the progression more accurately compared with other methods. The predicted trajectories of the proposed method are more consistent and closer to the actual progression than those of competing methods. Furthermore, the predicted disease progression from our proposed model do not reverse from MCI to CN or from AD to MCI and CN, as observed in the GRU-D(CN-CN and MCI-AD cases), LSTM-T(CN-CN and MCI-AD cases), and CNN-BRNN(CN-CN and CN-AD cases) models. This ensures that our proposed model demonstrates a higher level of stability and reliability in longitudinal predictions.

## VI. Conclusion

In this study, we proposed a model with modality uncertainty and optimal information flow to predict disease progression in followup years using non-imaging and multimodal neuroimaging data. Our model effectively addressed the challenge of arbitrary missing modalities and introduced an auxiliary function to enhance the forget gate’s capacity in a conventional LSTM model. We observed that the combination of multimodal imaging and non-imaging data could result in improving the prediction performance. The comprehensive results showed that our proposed model outperformed existing models across all evaluation metrics. Finally, the experimental results demonstrated that our method can be applied in real-world scenarios without being adversely affected by any uncertain data.

However, our proposed method employs the PoE-based fusion method, which is computationally expensive because it requires training multiple independent encoderdecoder networks simultaneously. Additionally, the model is challenging to train due to potential issues of imbalance among modalities, leading to overfitting on the dominant modalities. Finally, our current method sets an equal weight for each task, and auxiliary tasks had the same importance as the main task. Consequently, emphasizing the main task among the auxiliary tasks has potential for us to achieve higher performance and more focused optimization, thereby improving overall model robustness and efficiency. Therefore, our future work will address the issue by adjusting dynamically the weights during the training process.

## Acknowledgment

Data used in preparation of this article were obtained from the Alzheimer’s Disease Neuroimaging Initiative (ADNI) database ([adni.loni.usc.edu](http://adni.loni.usc.edu)). As such, the investigators within the ADNI contributed to the design and implementation of ADNI and/or provided data but did not participate in analysis or writing of this report. A complete listing of ADNI investigators can be found at: [http://adni.loni.usc.edu/wp-content/uploads/how\_to\_apply/ADNI\_Acknowledgement\_List.pdf](http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf)

Private sector contributions are facilitated by the Foundation for the National Institutes of Health ([www.fnih.org](http://www.fnih.org/)).The grantee organization is the Northern California Institute for Research and Education, and the study is coordinated by the Alzheimer’s Therapeutic Research Institute at the University of Southern California. ADNI data are disseminated by the Laboratory for Neuro Imaging at the University of Southern California.

This work was supported in part by the National Research Foundation of Korea (NRF) funded by the Korea Government (MSIT) under Grant RS-2023-00208397, in part by Institute of Information & communications Technology Planning & Evaluation (IITP) under the Artificial Intelligence Convergence Innovation Human Resources Development under Grant IITP-2023-RS-2023-00256629 funded by the Korea Government (MSIT), in part by HCRI under Grant 23038, Chonnam National University Hwasun Hospital Institute for Biomedical Science, and in part by the MSIT(Ministry of Science and ICT), Korea, through the ITRC(Information Technology Research Center) support Program (IITP-2024-RS-2024-00437718) supervised by the IITP(Institute for Information & Communications Technology Planning & Evaluation). Data collection and sharing for this project was suppored by the Alzheimer’s Disease Neuroimaging Initiative (ADNI) (National Institutes of Health Grant U01 AG024904) and DOD ADNI Department of Defense under Award Number W81XWH-12-2-0012. ADNI was supported by the National Institute on Aging, the National Institute of Biomedical Imaging and Bioengineering, and through generous contributions from the following: AbbVie, Alzheimer’s Association; Alzheimer’s Drug Discovery Foundation; Araclon Biotech; BioClinica, Inc.; Biogen; Bristol-Myers Squibb Company; CereSpir, Inc.; Cogstate; Eisai Inc.; Elan Pharmaceuticals, Inc.; Eli Lilly and Company; EuroImmun; F. Hoffmann-La Roche Ltd and its affiliated company Genentech, Inc.; Fujirebio; GE Healthcare; IXICO Ltd.; Janssen Alzheimer Immunotherapy Research & Development, LLC.; Johnson & Johnson Pharmaceutical Research & Development LLC.; Lumosity; Lundbeck; Merck & Company, Inc.; Meso Scale Diagnostics, LLC.; NeuroRx Research; Neurotrack Technologies; Novartis Pharmaceuticals Corporation; Pfizer Inc.; Piramal Imaging; Servier; Takeda Pharmaceutical Company; and Transition Therapeutics. The ADNI clinical sites in Canada was supported by the Canadian Institutes of Health Research.

## References

[1]. Li X, Feng X, Sun X, Hou N, Han F, and Liu Y, “Global, regional, and national burden of Alzheimer’s disease and other dementias, 1990–2019,” Front. Aging Neurosci, vol. 14, 2022, Art. no. 937486. [PubMed: 36299608]

[2]. Nichols E et al. , “Estimation of the global prevalence of dementia in 2019 and forecasted prevalence in 2050: An analysis for the global burden of disease study 2019,” Lancet Public Health, vol. 7, no. 2, pp. e105–e125, 2022. [PubMed: 34998485]

[3]. Gauthier S et al. , “Why has therapy development for dementia failed in the last two decades?,” Alzheimer’s Dement., vol. 12, no. 1, pp. 60–64, 2016. [PubMed: 26710325]

[4]. Livingston G et al. , “Dementia prevention, intervention, and care,” Lancet, vol. 390, no. 10113, pp. 2673–2734, 2017. [PubMed: 28735855]

[5]. Shi J, Zheng X, Li Y, Zhang Q, and Ying S, “Multimodal neuroimaging feature learning with multimodal stacked deep polynomial networks for diagnosis of Alzheimer’s disease,” IEEE J. Biomed. Health Inform, vol. 22, no. 1, pp. 173–183, Jan. 2018. [PubMed: 28113353]

[6]. Weiner M and Khachaturian Z, “The use of mri and pet for clinical diagnosis of dementia and investigation of cognitive impairment: A consensus report,” Alzheimer’s Assoc. Chicago, IL, vol. 1, pp. 1–15, 2005.

[7]. Iagaru A et al. PET/MRI in Oncology: Current Clinical Applications. Berlin, Germany: Springer, 2018.

[8]. Liedes J et al. , “Automatic segmentation of head and neck cancer from pet-MRI data using deep learning,” J. Med. Biol. Eng, vol. 43, no. 5, pp. 532–540, 2023.

[9]. Martens RM et al. , “Multiparametric functional MRI and 18 F-FDG-PET for survival prediction in patients with head and neck squamous cell carcinoma treated with (chemo) radiation,” Eur. Radiol, vol. 31, pp. 616–628, 2021. [PubMed: 32851444]

[10]. Martí-Juan G et al. , “MC-RVAE: Multi-channel recurrent variational autoencoder for multimodal alzheimer’s disease progression modelling,” NeuroImage, vol. 268, 2023, Art. no. 119892. [PubMed: 36682509]

[11]. Qiu S et al. , “Multimodal deep learning for Alzheimer’s disease dementia assessment,” Nature Commun, vol. 13, no. 1, 2022, Art. no. 3404. [PubMed: 35725739]

[12]. Mirabnahrazam G et al. , “Predicting time-to-conversion for dementia of Alzheimer’s type using multi-modal deep survival analysis,” Neurobiol. Aging, vol. 121, pp. 139–156, 2023. [PubMed: 36442416]

[13]. Rahim N, El-Sappagh S, Ali S, Muhammad K, Ser JD, and Abuhmed T, “Prediction of Alzheimer’s progression based on multimodal deep-learning-based fusion and visual explainability of time-series data,” Inf. Fusion, vol. 92, pp. 363–388, 2023.

[14]. Raza M, Awais M, Ellahi W, Aslam N, Nguyen HX, and Le-Minh H, “Diagnosis and monitoring of Alzheimer’s patients using classical and deep learning techniques,” Expert Syst. With Appl, vol. 136, pp. 353–364, 2019.

[15]. El-Sappagh S, Abuhmed T, Islam SR, and Kwak KS, “Multimodal multitask deep learning model for Alzheimer’s disease progression detection based on time series data,” Neurocomputing, vol. 412, pp. 197–215, 2020.

[16]. Hao X et al. , “Multi-modal neuroimaging feature selection with consistent metric constraint for diagnosis of alzheimer’s disease,” Med. Image Anal, vol. 60, 2020, Art. no. 101625. [PubMed: 31841947]

[17]. Ning Z, Xiao Q, Feng Q, Chen W, and Zhang Y, “Relation-induced multi-modal shared representation learning for Alzheimer’s disease diagnosis,” IEEE Trans. Med. Imag, vol. 40, no. 6, pp. 1632–1645, Jun. 2021.

[18]. Odusami M, Maskeliūnas R, Damaševičius R, and Misra S, “Explainable deep-learning-based diagnosis of alzheimer’s disease using multimodal input fusion of pet and MRI images,” J. Med. Biol. Eng, vol. 43, no. 3, pp. 291–302, 2023.

[19]. Chen Y, Pan Y, Xia Y, and Yuan Y, “Disentangle first, then distill: A unified framework for missing modality imputation and Alzheimer’s disease diagnosis,” IEEE Trans. Med. Imag, vol. 42, no. 12, pp. 3566–3578, Dec. 2023.

[20]. Zhou T, Liu M, Thung K-H, and Shen D, “Latent representation learning for Alzheimer’s disease diagnosis with incomplete multi-modality neuroimaging and genetic data,” IEEE Trans. Med. Imag, vol. 38, no. 10, pp. 2411–2422, Oct. 2019.

[21]. Gao X, Shi F, Shen D, and Liu M, “Task-induced pyramid and attention GAN for multimodal brain image imputation and classification in Alzheimer’s disease,” IEEE J. Biomed. Health Inform, vol. 26, no. 1, pp. 36–43, Jan. 2022. [PubMed: 34280112]

[22]. Gu A, Gulcehre C, Paine T, Hoffman M, and Pascanu R, “Improving the gating mechanism of recurrent neural networks,” in Proc. Int. Conf. Mach. Learn, PMLR, 2020, pp. 3800–3809.

[23]. Sukkar R, Katz E, Zhang Y, Raunig D, and Wyman BT, “Disease progression modeling using hidden markov models,” in Proc. Annu. Int. Conf. IEEE Eng. Med. Biol. Soc, 2012, pp. 2845–2848.

[24]. Doody RS, Pavlik V, Massman P, Rountree S, Darby E, and Chan W, “Predicting progression of Alzheimer’s disease,” Alzheimer’s Res. Ther, vol. 2, pp. 1–9, 2010. [PubMed: 20122289]

[25]. Dao D-P, Ho N-H, Kim J, and Yang H-J, “Improving recurrent gate mechanism for time-to-conversion prediction of Alzheimer’s disease,” in Proc. 9th Int. Conf. Smart Media Appl., 2020, pp. 66–71.

[26]. Ho N-H, Yang H-J, Kim J, Dao D-P, Park H-R, and Pant S, “Predicting progression of Alzheimer’s disease using forward-to-backward bidirectional network with integrative imputation,” Neural Netw., vol. 150, pp. 422–439, 2022. [PubMed: 35364417]

[27]. Cao W, Wang D, Li J, Zhou H, Li L, and Li Y, “Brits: Bidirectional recurrent imputation for time series,” in Proc. Adv. Neural Inf. Process. Syst, 2018, vol. 31, pp. 6776–6786.

[28]. Jung W et al. , “Deep recurrent model for individualized prediction of Alzheimer’s disease progression,” NeuroImage, vol. 237, 2021, Art. no. 118143. [PubMed: 33991694]

[29]. Che Z, Purushotham S, Cho K, Sontag D, and Liu Y, “Recurrent neural networks for multivariate time series with missing values,” Sci. Rep, vol. 8, no. 1, 2018, Art. no. 6085. [PubMed: 29666385]

[30]. Yoon J, Zame WR, and van der Schaar M, “Estimating missing data in temporal data streams using multi-directional recurrent neural networks,” IEEE Trans. Biomed. Eng, vol. 66, no. 5, pp. 1477–1490, May 2019. [PubMed: 30296210]

[31]. Luo Y et al. , “Multivariate time series imputation with generative adversarial networks,” in Proc. Adv. Neural Inf. Process. Syst, 2018, vol. 31, pp. 1603–1614.

[32]. Kachuee M, Karkkainen K, Goldstein O, Darabi S, and Sarrafzadeh M, “Generative imputation and stochastic prediction,” IEEE Trans. Pattern Anal. Mach. Intell, vol. 44, no. 3, pp. 1278–1288, Mar. 2022. [PubMed: 32894706]

[33]. Yang S, Dong M, Wang Y, and Xu C, “Adversarial recurrent time series imputation,” IEEE Trans. Neural Netw. Learn. Syst, vol. 34, no. 4, pp. 1639–1650, Apr. 2023. [PubMed: 32749970]

[34]. Lei B, Hou W, Zou W, Li X, Zhang C, and Wang T, “Longitudinal score prediction for Alzheimer’s disease based on ensemble correntropy and spatial–temporal constraint,” Brain Imag. Behav, vol. 13, pp. 126–137, 2019.

[35]. Ouyang J et al. , “Longitudinal pooling & consistency regularization to model disease progression from MRIS,” IEEE J. Biomed. Health Inf, vol. 25, no. 6, pp. 2082–2092, Jun. 2021.

[36]. Ho N-H, Jeong Y-H, and Kim J, “Multimodal multitask learning for predicting MCI to ad conversion using stacked polynomial attention network and adaptive exponential decay,” Sci. Rep, vol. 13, no. 1, 2023, Art. no. 11243. [PubMed: 37433809]

[37]. Xu L et al. , “Multi-modal sequence learning for Alzheimer’s disease progression prediction with incomplete variable-length longitudinal data,” Med. Image Anal, vol. 82, 2022, Art. no. 102643. [PubMed: 36208572]

[38]. Wu M and Goodman N, “Multimodal generative models for scalable weakly-supervised learning,” in Proc. Adv. Neural Inf. Process. Syst, 2018, vol. 31, pp. 5580–5590.

[39]. Shi Y et al. , “Variational mixture-of-experts autoencoders for multi-modal deep generative models,” in Proc. Adv. Neural Inf. Process. Syst, 2019, vol. 32, pp. 15718–15729.

[40]. Cao Y and Fleet DJ, “Generalized product of experts for automatic and principled fusion of Gaussian process predictions,” 2014, arXiv:1410.7827

[41]. Bryant E, “Study reveals how apoe4 gene may increase risk for dementia,” Nat. Inst. Aging, 2021. [Online]. Available: [https://www.nia.nih.gov/news/study-reveals-how-apoe4-gene-may-increase-risk-dementia](https://www.nia.nih.gov/news/study-reveals-how-apoe4-gene-may-increase-risk-dementia)

[42]. Zandifar A et al. , “MRI and cognitive scores complement each other to accurately predict Alzheimer’s dementia 2 to 7 years before clinical onset,” NeuroImage: Clin., vol. 25, 2020, Art. no. 102121. [PubMed: 31931400]

[43]. Fonov V et al. , “Unbiased average age-appropriate atlases for pediatric studies,” Neuroimage, vol. 54, no. 1, pp. 313–327, 2011. [PubMed: 20656036]

[44]. Fonov VS, Evans AC, McKinstry RC, Almli CR, and Collins D, “Unbiased nonlinear average age-appropriate brain templates from birth to adulthood,” NeuroImage, vol. 47, 2009, Art. no. S102.

[46]. Nguyen M et al. , “Predicting Alzheimer’s disease progression using deep recurrent neural networks,” NeuroImage, vol. 222, 2020, Art. no. 117203. [PubMed: 32763427]

[45]. Kingma DP and Ba J, “Adam: A method for stochastic optimization,” 2014, arXiv:1412.6980

![](images/page_20_image_6.jpg)

Fig. 1. Overall architecture of longitudinal multimodal disease progression prediction network (LMDP-Net).

Sequence X (3 features)

| 20 | nan | 35 | 49 | nan |
| --- | --- | --- | --- | --- |
| nan | nan | 27 | 35 | 70 |
| 15 | 31 | 48 | nan | nan |

Timestamps S

Masking M

| 1 | 0 | 1 |  | 0 |
| --- | --- | --- | --- | --- |
|  | 0 | 1 | 1 | 1 |
| 1 | 1 | 1 | 0 | 0 |

Time Interval δ

| 0 | 6 | 13 | 18 | 25 |
| --- | --- | --- | --- | --- |

|  |  | 13 | 5 | 7 |
| --- | --- | --- | --- | --- |
|  | 6 | 13 | 5 | 7 |
| 0 | 6 | 7 | 5 | 12 |

Fig. 2.

An example of multivariate sequence with uncertain values.

![](images/page_22_image_6.jpg)

g. . Architecture of multimodal neuroimaging representation fusion module (M3VAE) at $t ^ { t h }$ visit.

Fig. 4.

![](images/page_23_image_7.jpg)

Architecture of encoding module (IRLSTM).

Fig. 5.

![](images/page_24_chart_7.jpg)

![](images/page_24_chart_8.jpg)

(a) Auxiliary function. Note that the value of auxiliary function should be greater than lower bound and smaller than upper bound. (b) Forget-gate outputs before and after incorporating the auxiliary function.

![](images/page_25_chart_6.jpg)

Visualization of the distribution before and after applying PoE method. Rows denote the input modalities, and columns denote the distribution of latent spaces.

![](images/page_26_chart_6.jpg)

Fi 7 g. .

Distribution of output values of the forget gate before and after the integration of the auxiliary function.

![](images/page_27_chart_6.jpg)

Fig. 8.

Visualization of predicted biomarkers in five followup visits after the first visit.

![](images/page_28_chart_6.jpg)

![](images/page_28_chart_7.jpg)

![](images/page_28_chart_8.jpg)

![](images/page_28_chart_9.jpg)

CN-AD

![](images/page_28_chart_11.jpg)

Fig. 9.

Visualization of class probability for predicted diagnoses in five followup visits following the first visit. There are five cases: stable CN (CN-CN), stable MCI (MCI-MCI), transition from CN to MCI (CN-MCI), transition from MCI to AD (MCI-AD), and transition from CN to AD (CN-AD).

Table of Notations

TABLE I

| Symbol | Description |
| --- | --- |
| T-l | Number of previous visits until current visit |
| K | Number of followup visits from current visit |
| y<sub>t</sub> | Diagnosis at the t<sup>tℎ</sup> visit |
| x<sub>t</sub>(otℎer) | Input non-imaging data (biomarker, demographic, and genetic) at t<sup>tℎ</sup> visit |
| x<sub>t</sub>(img,<sup>c</sup>) | Input c<sup>tℎ</sup> imaging modality at t<sup>tℎ</sup> visit |
| mtmod | Masking vector of input data at t<sup>tℎ</sup> visit with mod denotes imaging or non-imaging data |
| δ<sub>t</sub> | Time interval from last observed data until t<sup>tℎ</sup> visit |
| μ<sub>t</sub>(img,<sup>c</sup>) | Sampled mean latent representation of c<sup>tℎ</sup> imaging modality at t<sup>tℎ</sup> visit |
| σ<sub>t</sub>(img,<sup>c</sup>) | Sampled standard deviation of latent representation of c<sup>tℎ</sup> imaging modality at t<sup>tℎ</sup> visit |
| z<sub>t</sub>(fused,<sup>n</sup>) | Fused latent representation of n<sup>tℎ</sup> imaging combination at t<sup>tℎ</sup> visit |
| μ<sub>t</sub>(fused,<sup>n</sup>) | Fused mean latent representation of n<sup>tℎ</sup> imaging combination at t<sup>tℎ</sup> visit |
| σ<sub>t</sub>(fused,<sup>n</sup>) | Fused standard deviation of latent representation of n<sup>tℎ</sup> imaging combination at t<sup>tℎ</sup> visit |
| x(<sub>t</sub><sup>c,n</sup>) | Reconstructed image of ctℎ imaging modality from the μt(fused,n) at ttℎ visit |
| n | The binary code which denotes combinations of input modalities (e.g., 01, 10, or 11 where 0 is missing and 1 is observed) |
| x<sub>t</sub> | Input data (combination of imaging and non-imaging data) at t<sup>tℎ</sup> visit |
| u<sub>t</sub> | Combination of input data and diagnosis at t<sup>tℎ</sup> visit |
| u<sub>t</sub> | Estimated imputed data at t<sup>tℎ</sup> visit |
| u<sub>t</sub> | Imputed input data at t<sup>tℎ</sup> visit |
| γ<sub>ℎt</sub> | Decay weight of hidden state at t<sup>tℎ</sup> visit |
| ℎ<sub>t</sub> | Hidden state at t<sup>tℎ</sup> visit |
| ℎ<sub>t</sub> | Estimated hidden state at t<sup>tℎ</sup> visit |
| o<sub>t</sub> | Output gate of IRLSTM model at t<sup>tℎ</sup> visit |
| f<sub>t</sub> | Forget gate of IRLSTM model at t<sup>tℎ</sup> visit |
| c<sub>t</sub> | Estimated cell state of IRLSTM model at t<sup>tℎ</sup> visit |
| c<sub>t</sub> | Cell state of IRLSTM model at t<sup>tℎ</sup> visit |
| g<sub>t</sub> | New forget gate of IRLSTM model at t<sup>tℎ</sup> visit |

TABLE II

Data Statistics

|  | # |  | # (missingrate%) |
| --- | --- | --- | --- |
| Patients Visits stable CN stable MCI AD from CN to MCI from MCI to AD from CN to AD | 136957684263611841012898 | #MRI #PET #Diagnosis #Ventricles #Hippocampus #WholeBrain #Entorhinal #Fusiform #MidTemp | 4452 (45.8)1826 (77.8)5667 (31.0)4313 (47.5)4013 (51.1)4455 (45.8)3745 (54.4)3745 (54.4)3745 (54.4) |

TABLE III

Uncertain Imaging Modality Reconstruction Comparison

| Uncertain modality | Method | PSNR ↑ | MSE ↓ |
| --- | --- | --- | --- |
| PET | Concatenation MVAE [38] MMVAE [39] M3VAE | 18.4843 ± 0.112318.9613 ± 0.113318.7317 ± 0.325419.0194 ± 0.1488 | 0.0144 ± 0.00030.0131 ± 0.00030.0139 ± 0.00100.0130 ± 0.0005 |
| MRI | Concatenation MVAE [38] MMVAE [39] M3VAE | 18.8408 ± 0.514019.0561 ± 0.095018.9029 ± 0.225219.1276 ± 0.2019 | 0.0135 ± 0.00170.0128 ± 0.00030.0132 ± 0.00060.0126 ± 0.0007 |

Best results are marked in boldface.

are marked in boldface; \* denotes a significan

ABLE I

| Data input | Method | MAE (ml) ↓ | MRE (%) ↓ |
| --- | --- | --- | --- |
| Bio | GRU-D [29] LSTM-T [28] MinimalRNN [46] BiPro [26] LMDP-Net (IRLSTM) | 5 .647 1 ± 0.3067 <sup>*</sup>4.4 1 1 2 ± 0.2774 <sup>*</sup>3 .8784 ± 0.35424. 1 207 ± 0.45533.8504 ± 0.2823 | 7.5235 ± 0.4493 <sup>*</sup>6.3 1 27 ± 0.3 1 36 <sup>*</sup>5 .7082 ± 0.28755 .9002 ± 0.2700 <sup>*</sup>5.6359 ± 0.2021 |
| Bio+Dg+Gen | GRU-D [29] LSTM-T [28] MinimalRNN [46] BiPro [26] LMDP-Net (IRLSTM) | 5 .5422 ± 0.3055 <sup>*</sup>4. 1 287 ± 0.2454 <sup>*</sup>3 .9373 ± 0.3 1 634.0700 ± 0.48403.8368 ± 0.2881 | 7.3789 ± 0.2946 <sup>*</sup>6.0 1 5 1 ± 0.27 1 7 <sup>*</sup>5 .7233 ± 0.25995 .974 1 ± 0.3026 <sup>*</sup>5.6338 ± 0.2877 |
| MRI+Bio+Dg+Gen | CNN-BRNN [ 1 3] | 5 .67 1 3 ± 0.3005 <sup>*</sup> | 7.5433 ± 0.28 1 9 <sup>*</sup> |
| PET+MRI+Bio+Dg+Gen | LMDP-Net (M3VAE+IRLSTM) | 3.9917 ± 0.3798 | 5.7774 ± 0.251 1 |

arker Imputation Comp

ABLE

<table><tr><td>Data Input</td><td>Method</td><td>Acc ↑</td><td>Pre ↑</td><td>Rec ↑</td><td>mAUC ↑</td></tr><tr><td rowspan="4">Bio</td><td>LSTM</td><td>0.5375 ± 0.0109</td><td>0.5363 ± 0.0090</td><td>0.5716 ± 0.0070</td><td>0.7328 ± 0.0083</td></tr><tr><td>LSTM-Mask</td><td>0.5502 ± 0.0165</td><td>0.5479 ± 0.0189</td><td>0.5783 ± 0.0220</td><td>0.7399 ± 0.0081</td></tr><tr><td>IRLSTM (β = 2π)</td><td>0.5581 ± 0.0109</td><td>0.5533 ± 0.0104</td><td>0.5779 ± 0.0118</td><td>0.7409 ± 0.0062</td></tr><tr><td>IRLSTM (β = π)</td><td>0.5612 ± 0.0116</td><td>0.5563 ± 0.0134</td><td>0.5818 ± 0.0097</td><td>0.7410 ± 0.0076</td></tr><tr><td rowspan="4">Bio+Dg+Gen</td><td>LSTM</td><td>0.5796 ± 0.0163</td><td>0.5745 ± 0.0166</td><td>0.5976 ± 0.0144</td><td>0.7601 ± 0.0065</td></tr><tr><td>LSTM-Mask</td><td>0.5846 ± 0.0070</td><td>0.5803 ± 0.0082</td><td>0.6096 ± 0.0079</td><td>0.7650 ± 0.0095</td></tr><tr><td>IRLSTM (β = 2π)</td><td>0.5877 ± 0.0127</td><td>0.5857 ± 0.0155</td><td>0.6042 ± 0.0123</td><td>0.7661 ± 0.0094</td></tr><tr><td>IRLSTM (β = π)</td><td>0.5886 ± 0.0223</td><td>0.5853 ± 0.0224</td><td>0.6085 ± 0.0187</td><td>0.7656 ± 0.0059</td></tr><tr><td rowspan="4">PET+MRI+Bio+Dg+Gen</td><td>LSTM</td><td>0.6018 ± 0.0189</td><td>0.6070 ± 0.0167</td><td>0.6049 ± 0.0247</td><td>0.7763 ± 0.0173</td></tr><tr><td>LSTM-Mask</td><td>0.6058 ± 0.0204</td><td>0.6239 ± 0.0400</td><td>0.6059 ± 0.0093</td><td>0.7763 ± 0.0155</td></tr><tr><td>IRLSTM (β = 2π)</td><td>0.6132 ± 0.0200</td><td>0.6168 ± 0.0148</td><td>0.6309 ± 0.0219</td><td>0.7839 ± 0.0173</td></tr><tr><td>IRLSTM (β = π)</td><td>0.6222 ± 0.0128</td><td>0.6338 ± 0.0138</td><td>0.6295 ± 0.0160</td><td>0.7899 ± 0.0130</td></tr></table>

esults are marked in bol

of Different Components in IR

arc marked in boldface; \* denotes a significant

ABLE V

| Data Input | Method | Acc ↑ | Pre ↑ | Rec ↑ | mAUC ↑ |
| --- | --- | --- | --- | --- | --- |
| Bio | GRU-D [29] LSTM-T [28] MinimalRNN [46] BiPro [26] LMDP-Net (IRLSTM) | 0.5495 ± 0.0 1 70 <sup>*</sup>0.5460 ± 0.0 1 08 <sup>*</sup>0.55 1 1 ± 0.007 1 <sup>*</sup>0.5574 ± 0.0 1 23 <sup>*</sup>0.5612 ± 0.01 16 | 0.5470 ± 0.0 1 77 <sup>*</sup>0.5449 ± 0.0 1 5 1 <sup>*</sup>0.5470 ± 0.0098 <sup>*</sup>0.5595 ± 0.0077 <sup>*</sup>0.5563 ± 0.0134 | 0.5723 ± 0.0 1 50 <sup>*</sup>0.5760 ± 0.009 1 <sup>*</sup>0.573 1 ± 0.007 1 <sup>*</sup>0.5674 ± 0.0 1 72 <sup>*</sup>0.5818 ± 0.0097 | 0.735 1 ± 0.0097 <sup>*</sup>0.7379 ± 0.0093 <sup>*</sup>0.7203 ± 0.0083 <sup>*</sup>0.7407 ± 0.0 1 27 <sup>*</sup>0.7410 ± 0.0076 |
| Bio+Dg+Gen | GRU-D [29] LSTM-T [28] MinimalRNN [46] BiPro [26] LMDP-Net (IRLSTM) | 0.5750 ± 0.0 1 22 <sup>*</sup>0.5703 ± 0.0088 <sup>*</sup>0.5680 ± 0.0203 <sup>*</sup>0.5847 ± 0.0 1 66 <sup>*</sup>0.5886 ± 0.0223 | 0.5722 ± 0.0069 <sup>*</sup>0.5645 ± 0.0088 <sup>*</sup>0.566 1 ± 0.02 1 1 <sup>*</sup>0.5867 ± 0.0219 <sup>*</sup>0.5853 ± 0.0224 | 0.5934 ± 0.0 1 28 <sup>*</sup>0.5907 ± 0.0082 <sup>*</sup>0.5885 ± 0.0 1 85 <sup>*</sup>0.5876 ± 0.0 1 1 3 <sup>*</sup>0.6085 ± 0.0187 | 0.7632 ± 0.0095 <sup>*</sup>0.7572 ± 0.004 1 <sup>*</sup>0.7549 ± 0.009 1 <sup>*</sup>0.7650 ± 0.0087 <sup>*</sup>0.7656 ± 0.0059 |
| MR1 +Bio+Dg+Gen | CNN-BRNN [ 1 3] | 0.5947 ± 0.0209 <sup>*</sup> | 0.5955 ± 0.02 1 1 <sup>*</sup> | 0.6000 ± 0.0 1 6 1 <sup>*</sup> | 0.7654 ± 0.0 1 78 <sup>*</sup> |
| PET+MRI+Bio+Dg+Gen | Concatenation+IRLSTM MMVAE [39]+IRLSTM MVAE [3 8]+IRLSTM LMDP-Net (M3VAE+IRLSTM) | 0.5923 ± 0.0234 <sup>*</sup>0.603 1 ± 0.0226 <sup>*</sup>0.6 1 4 1 ± 0.0 1 820.6222 ± 0.0128 | 0.6058 ± 0.0298 <sup>*</sup>0.6060 ± 0.020 1 <sup>*</sup>0.6 1 88 ± 0.0 1 30 <sup>*</sup>0.6338 ± 0.0138 | 0.5978 ± 0.0259 <sup>*</sup>0.6093 ± 0.02770.6 1 8 1 ± 0.0 1 970.6295 ± 0.0160 | 0.7709 ± 0.0250 <sup>*</sup>0.7683 ± 0.0222 <sup>*</sup>0.7854 ± 0.0 1 360.7899 ± 0.0130 |

s Prediction Compa

Effect of Using the Information of Current and T-1 Past Visits

| T-l years | Acc ↑ | Pre ↑ | Rec ↑ | mAUC ↑ |
| --- | --- | --- | --- | --- |
| 0 | 0.6222 ± 0.0 1 28 | 0.633 8 ± 0.0 1 3 8 | 0.6295 ± 0.0 1 60 | 0.7899 ± 0.0 1 30 |
| 1 | 0.843 8 ± 0.0 1 26 | 0.8339 ± 0.0 1 64 | 0.80 1 6 ± 0.0 1 90 | 0.9407 ± 0.0076 |
| 2 | 0.87 1 1 ± 0.0 1 50 | 0.8702 ± 0.02 1 7 | 0.83 1 5 ± 0.0229 | 0.9547 ± 0.0078 |
| 3 | 0.9060 ± 0.0090 | 0.9074 ± 0.0 1 53 | 0.8780 ± 0.0080 | 0.9675 ± 0.0043 |
| 4 | 0.9 1 66 ± 0.0063 | 0.9 1 97 ± 0.0 1 1 7 | 0.89 1 2 ± 0.0043 | 0.9723 ± 0.003 1 |

ABLE VI

|  | Acc ↑ | Pre ↑ | Rec ↑ | mAUC ↑ |
| --- | --- | --- | --- | --- |
| Without | 0.6222 ± 0.0 1 28 | 0.633 8 ± 0.0 1 3 8 | 0.6295 ± 0.0 1 60 | 0.7899 ± 0.0 1 30 |
| With | 0.8348 ± 0.0 1 24 | 0.8306 ± 0.0 1 34 | 0.7855 ± 0.0 1 56 | 0.9400 ± 0.0063 |

Effects of Using and Not Using Diagnoses At the Current Visit (The Ttℎ Visit)

ABLE I

ificance of bold values denote bes

Comparison Between Unimodal and Multimodal Neuroimaging Data in the Prediction of AD Progression (AE is the Autoencoder Model)

| Data Input | Method | Acc ↑ | Pre ↑ | Rec ↑ | mAUC ↑ |
| --- | --- | --- | --- | --- | --- |
| MRI+Bio+Dg+Gen | AE+IRLSTM | 0.5890 ± 0.0 1 56 | 0.594 1 ± 0.0 1 7 1 | 0.5995 ± 0.0 1 23 | 0.7645 ± 0.0 1 25 |
| MRI+PET+Bio+Dg+Gen | LMDP-Net | 0.6182 ± 0.0138 | 0.6303 ± 0.0162 | 0.6257 ± 0.0174 | 0.7867 ± 0.0145 |
| PET+Bio+Dg+Gen | AE+IRLSTM | 0.6 1 3 8 ± 0.0309 | 0.6229 ± 0.0372 | 0.6344 ± 0.02 1 0 | 0.7776 ± 0.0227 |
| MRI+PET+Bio+Dg+Gen | LMDP-Net | 0.6327 ± 0.0335 | 0.6594 ± 0.0217 | 0.6244 ± 0.0560 | 0.7942 ± 0.0301 |

ificance of bold values denote bes

rison on Different Hidden Stat

| Hidden state size | Acc ↑ | Pre ↑ | Rec ↑ | mAUC ↑ |
| --- | --- | --- | --- | --- |
| 64 | 0.6 1 39 ± 0.0 1 69 | 0.6 1 54 ± 0.0 1 67 | 0.6262 ± 0.0 1 45 | 0.7823 ± 0.0 1 66 |
| 1 28 | 0.6222 ± 0.0128 | 0.6338 ± 0.0138 | 0.6295 ± 0.0160 | 0.7899 ± 0.0130 |
| 256 | 0.6 1 69 ± 0.0 1 55 | 0.6270 ± 0.02 1 7 | 0.6 1 5 1 ± 0.0076 | 0.7853 ± 0.0 1 77 |