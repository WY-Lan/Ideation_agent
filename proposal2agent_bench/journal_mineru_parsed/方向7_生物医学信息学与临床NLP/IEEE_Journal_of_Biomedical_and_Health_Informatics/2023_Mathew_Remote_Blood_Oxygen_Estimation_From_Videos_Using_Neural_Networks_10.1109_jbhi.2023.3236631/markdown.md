Published in final edited form as: IEEE J Biomed Health Inform. 2023 August ; 27(8): 3710–3720. doi:10.1109/JBHI.2023.3236631.

# Remote Blood Oxygen Estimation From Videos Using Neural Networks

**Joshua Mathew**, Department of Electrical and Computer Engineering, NC State University, Raleigh, NC 27695 USA. He is now with Novant Health, Winston Salem, NC 27103 USA

**Xin Tian**, Department of Electrical and Computer Engineering, University of Maryland, College Park, MD 20742 USA. She is now with Meta Inc., Menlo Park, CA 94025 USA

**Chau-Wai Wong [Member, IEEE]**, Department of Electrical and Computer Engineering, Forensic Sciences Cluster, and Secure Computing Institute, NC State University, Raleigh, NC 27695 USA

**Simon Ho**, Physical Therapy and Rehabilitation Science, University of Maryland School of Medicine, Baltimore, MD 21201 USA

**Donald K. Milton**, Maryland Institute for Applied Environmental Health, School of Public Health, University of Maryland, College Park, MD 20742 USA

**Min Wu [Fellow, IEEE]** Department of Electrical and Computer Engineering, University of Maryland, College Park, MD 20742 USA

## Abstract

Peripheral blood oxygen saturation $\mathrm { ( S p O _ { 2 } ) }$ is an essential indicator of respiratory functionality and received increasing attention during the COVID-19 pandemic. Clinical findings show that COVID-19 patients can have significantly low $\mathrm { S p O } _ { 2 }$ before any obvious symptoms. Measuring an individual’s $\mathrm { S p O } _ { 2 }$ without having to come into contact with the person can lower the risk of cross contamination and blood circulation problems. The prevalence of smartphones has motivated researchers to investigate methods for monitoring $\mathrm { S p O } _ { 2 }$ using smartphone cameras. Most prior schemes involving smartphones are contact-based: They require using a fingertip to cover the phone’s camera and the nearby light source to capture reemitted light from the illuminated tissue. In this paper, we propose the first convolutional neural network based noncontact $\mathrm { S p O } _ { 2 }$ estimation scheme using smartphone cameras. The scheme analyzes the videos of an individual’s hand for physiological sensing, which is convenient and comfortable for users and can protect their privacy and allow for keeping face masks on. We design explainable neural network architectures inspired by the optophysiological models for $\mathrm { S p O } _ { 2 }$ measurement and demonstrate the explainability by visualizing the weights for channel combination. Our proposed models outperform the state-of-the-art model that is designed for contact-based $\mathrm { S p O } _ { 2 }$ measurement, showing the potential of the proposed method to contribute to public health. We also analyze the impact of skin type and the side of a hand on $\mathrm { S p O } _ { 2 }$ estimation performance.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work is licensed under a Creative Commons Attribution 4.0 License. For more information, see [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Corresponding author: Chau-Wai Wong. chauwai.wong@ncsu.edu. Joshua Mathew and Xin Tian contributed equally to this work.</span></small>

## Keywords

Convolutional neural networks; machine learning; remote mobile sensing; $\mathrm { S p O } _ { 2 }$ monitoring

## I. Introduction

Peripheral blood oxygen saturation $( \mathrm { S p O } _ { 2 } )$ is an important physiological parameter that represents the level of oxygenation in the blood and reflects the adequacy of respiratory function [1]. The estimation and monitoring of $\mathrm { S p O } _ { 2 }$ are essential for the assessment of lung function and the treatment of chronic pulmonary diseases. It has been reported that COVID-19 patients can present with clinically significant hypoxemia or drop in blood oxygen saturation, yet many do not exhibit respiratory symptoms [2], [3]. This highlights the importance of early detection of changes in $\mathrm { S p O } _ { 2 }$ to facilitate timely management of asymptomatic patients with clinical deterioration. Conventional $\mathrm { S p O } _ { 2 }$ measurement methods rely on contact-based sensing, including fingertip pulse oximetry and its variants in smartwatches and smartphones [4], [5], [6], [7]. These contact-based methods present the risk of cross contamination between individuals using the same measurement device. An additional issue with contact-based methods is limb perfusion, especially in the digits. Circulation to the fingers and toes is often impaired in many cardiovascular and pulmonary diseases, which complicates measurement of $\mathrm { S p O } _ { 2 } .$ . Also, pulse oximeters may not be widely available in marginalized communities and some undeveloped countries [8].

To provide a more comfortable and unobtrusive way to monitor $\mathrm { S p O } _ { 2 }$ that could be adopted in health screening and telehealth, a growing number of studies have investigated $\mathrm { S p O } _ { 2 }$ measurement using videos [9], [10], [11], [12], [13], [14], [15], [16], [17], which allows for $\mathrm { S p O } _ { 2 }$ estimation without contact. However, $\mathrm { S p O } _ { 2 }$ measurement using cameras in a contactless way, especially from smartphones, is challenging, because 1) the physiological signal is much weaker when acquired in a contactless setting compared the contact-based setting, and 2) the broadband absorption nature of the smartphone camera sensors lowers the optical selectivity to derive $\mathrm { S p O } _ { 2 } .$ . Most prior art resorts to explicit feature extraction as a variant of the principle of pulse oximeters. Contrarily, in this paper, we introduce explainable convolutional neural network (CNN) models to extract features from all the three color channels holistically for $\mathrm { S p O } _ { 2 }$ measurement from contactless videos captured using consumer-grade smartphone cameras. To the best of our knowledge, there is no prior work that remotely monitors $\mathrm { S p O } _ { 2 }$ with regular RGB cameras using neural networks.

The overview of our proposed system for contactless $\mathrm { S p O } _ { 2 }$ monitoring using CNN from smartphones videos is shown in Fig. 1. First, the region of interest (ROI), including the palm and the back of the hand, is extracted from the smartphone captured videos. Second, the ROI is spatially averaged to produce $\mathrm { R } , \mathrm { G } ,$ and B time series. Next, the three time series are fed into an optophysiology-inspired CNN for $\mathrm { S p O } _ { 2 }$ estimation, which is designed based on the light–tissue interaction principle applied to physiological sensing and is aimed for better explainability of our proposed CNN. We consider the hand region in this work as a proof-of-concept. Compared to using the face for $\mathrm { S p O } _ { 2 }$ measurement as most of the prior art did [14], [16], recording hand videos raises less privacy concern and is a safer way for health condition screening and data collection during the COVID-19 pandemic according to the mask-wearing guidelines.

The contributions of our work are summarized as follows:

To the best of our knowledge, this is the first work to use the synergy of all color channels and optophysiology-inspired **neural networks** to address the challenging problem of **contactless** $\mathrm { S p O } _ { 2 }$ sensing using consumer-grade RGB cameras.

Through a data-driven approach and visualization of the weights for the RGB channel combinations, we demonstrate the explainability of our model and that the choice of the color band learned by the neural network is consistent with the suggested color bands used in the optophysiological methods.

We analyze the impact of the two sides of the hand and different skin tones on the quality of $\mathrm { S p O } _ { 2 }$ estimation.

We achieve more accurate $\mathrm { S p O } _ { 2 }$ prediction with our optophysiologically inspired neural network structures when compared to the state-of-the-art neural network structure designed for this problem.

## II. Background and Related Work

## A. Blood Oxygen Saturation and the Ratio-of-Ratios Principle

The protein molecule hemoglobin (Hb) in the blood carries oxygen from the lungs to the tissues of the body. The level of blood oxygen saturation $( \mathrm { S p O } _ { 2 } )$ represents the ratio of oxygenated hemoglobin $\mathrm{(HbO_{2})}$ to total hemoglobin and indicates the adequacy of respiratory function [1]. The normal range of $\mathrm { S p O } _ { 2 }$ is 95% to 100% [1]. $\mathrm { S p O } _ { 2 }$ is an important indicator of the ability of the respiratory system to meet metabolic demands. An abnormal drop in $\mathrm { S p O } _ { 2 }$ can serve as an early warning sign of inadequate oxygenation and clinical deterioration [1]. A convenient and noninvasive way to continuously measure $\mathrm { S p O } _ { 2 }$ is pulse oximetry [4].

Pulse oximeters utilize the principle of the ratio of ratios that was first proposed by Aoyagi in the early 1970s [4], and pulse oximeters are commonly used today in hospitals, clinics, and homes. The ratio-of-ratios method leverages the optical absorbance difference of Hb and $\mathrm{HbO}_{2}$ at two wavelengths, which conventionally are at red and infrared wavelengths as indicated in Fig. 2. For the commonly seen pulse oximeters, lights at the two wavelengths are emitted through the fingertip. The transmitted light, interacted and attenuated by the blood and tissue, and received by an optical sensor, conveys information about pulsatile

blood volume. The pulsatile blood volume at the two wavelengths is further processed to produce an $\mathrm { S p O } _ { 2 }$ estimation. Specifically, $\mathrm { S p O } _ { 2 }$ is proved to be approximately linear to the ratio-of-ratios, which is computed as the ratio between the quotients of pulsatile/AC component and relatively stationary/DC component of transmitted pulse signals at red and infrared wavelengths [4].

## B. Video Based $\mathbf { s p O _ { 2 } }$ Measurement

With the prevalence of smartphones, researchers have investigated methods of monitoring $\mathrm { S p O } _ { 2 }$ using smartphones, most of which are contact-based and require the fingertips to be pushed against the illuminated light source and the built-in camera [5], [6], [7], [19], [20], so that the diffusely reflected light by the fingertip is captured by the camera. In this setup, an adapted ratio-of-ratios model is utilized with the red and blue (or green) channels of color videos in lieu of the traditional narrowband red and infrared wavelengths. Those contact-based measurements can cause a sense of burning after several minutes of contact with the illuminated flashlight and is not suitable for sensitive skin or prolonged use.

Contactless $\mathrm { S p O } _ { 2 }$ measurement from videos, with weaker acquired pulse signal than contact sensing, are investigated to mitigate the issues from contact-based measurement. Based on the setup of cameras and light sources, existing noncontact, video-based $\mathrm { S p O } _ { 2 }$ estimation methods can be grouped into two main categories and both categories leverage the differences in the optical characteristics of Hb and $\mathrm{HbO}_{2}.$ Methods from the first category utilize monochromatic sensing similar to conventional pulse oximetry. They use either high-end monochromatic cameras with selected optical filters or controlled monochromatic light sources $[ 9 ] { , } [ 1 0 ] { , } [ 1 1 ] { , } [ 1 2 ]$ . The monochromatic light sources and sensors are selected so that they can have accurate control of the absorption effect of hemoglobins for precise $\mathrm { S p O } _ { 2 }$ measurement. The other category uses consumer-grade RGB cameras that are more accessible than the monochrome setup, such as digital webcams and smartphone cameras [14], [15], [16], [17]. $\mathrm { S p O } _ { 2 }$ measurement using those cameras are more challenging because compared to the narrowband photosensors in pulse oximeters, each $\mathrm { R } , \mathrm { G } ,$ and B channel of the regular photographic cameras used by smartphones today senses a much wider range of wavelengths, so the aggregation of the broadband signals lowers the difference of optical sensing between oxygenated vs. deoxygenated hemoglobins, making it much less optically selective compared to the narrowband sensing systems. To address the issue in this challenging scenario, most previous noncontact $\mathrm { S p O } _ { 2 }$ measurement sticked to the explicit feature extraction and linear regression as the variants of the two-color-channel based ratioof-ratios methods[14],[15],[16], [17]. In contrast, we address this issue by utilizing all the three color channels strategically. More specifically, in this paper, we use neural networks to distill the $\mathrm { S p O } _ { 2 }$ information from color channels in a holistic way.

## C. Deep Learning Aided Camera-Based Physiological Monitoring

Deep learning has demonstrated promising performance in camera-based physiological measurements, such as heart rate, breathing rate, and body temperature [21], [22], [23], [24]. An end-to-end convolutional attention network was proposed in [22] to estimate the blood volume pulse from face videos. Frequency analysis is then conducted on the estimated pulse signal for heart rate and breathing rate tracking. The study in [21] demonstrates that

the heart rate can be directly inferred using a convolutional network with spatial-temporal representations of the face videos as its input. Mobile applications have been developed to utilize CNNs to measure body temperature from facial images [24].

Deep learning for $\mathrm { S p O } _ { 2 }$ monitoring from videos is still in the early stage. Ding et al. [7] recently proposed a convolutional neural network architecture for contact-based $\mathrm { S p O } _ { 2 }$ monitoring with smartphone cameras. Even though the work in [7] showed better performance than the conventional ratio-of-ratios method, their technique requires the users fingertips to be in contact with the illuminated flashlight and camera, which not only may lead to a sense of burning for a continuous period of time but also raises sanitation concerns, especially if the sensing device is shared by multiple participants during pandemics. Inspired by the optophysiological model for $\mathrm { S p O } _ { 2 }$ measurement [5], [10], [25], we develop a deep learning architecture to monitor $\mathrm { S p O } _ { 2 }$ in a contactless way with regular RGB cameras, which has the potential to be adopted in health screening and telehealth.

Table I compares our proposed method with existing $\mathrm { S p O } _ { 2 }$ measurement methods. We detail the uniqueness of our method as follows. Our contact-free method helps reduce the germ transfer and discomfort caused by the heat from contact with the flashlight on. It uses the hand as the ROI for better privacy protection. Its smartphone cameras based sensing is ubiquitous and convenient to use. Its neural network’s structure was inspired from light–tissue interaction principles, which makes it more explainable as compared to black box style neural networks. Lastly, the proposed method adopts an implicit way of feature extraction and model fitting instead of strictly following the conventional ratio-of-ratios principle, which can better cope with the more challenging scenario of $\mathrm { { } ^ { \prime } S p O _ { 2 } }$ sensing.

## III. Proposed Method for $\mathbf { S p O _ { 2 } }$ From Videos

We aim to estimate $\mathrm { S p O } _ { 2 }$ levels using a hand video based on the fact that the color of the skin changes subtly when red cells in the blood flow carry/release oxygen. Our proposed method, as illustrated at a high level in Fig. 1, extracts three color time-series from the skin area of the hand video. The extracted time series are then fed to optophysiology-inspired neural networks designed to achieve more explainable and accurate $\mathrm { S p O } _ { 2 }$ predictions.

## A. Extraction of Skin Color Signals

The physiological information related to $\mathrm { S p O } _ { 2 }$ is embedded in the color of the reflected reemitted light from a person’s skin. Hence, a preprocessing step that precisely extracts the color information from the skin area is crucial to the design of an effective $\mathrm { S p O } _ { 2 }$ estimation method. For each participant’s video, we aim to extract the $\mathrm { R } , \mathrm { G } ,$ and B time series and refer to these 1-D time series as skin color signals. We first need to locate the ROI of the skin pixels from the video. We have found that it is most effective to discriminate the skin pixels from the background along the Cr axis of the YCbCr color space [26].

We use Otsu’s method [27] to determine a threshold that best separates the skin pixels from the background by minimizing the variance within the skin and non-skin classes. Once the ROI corresponding to the hand is located, the R, G, and B time series are generated by spatially averaging over the values of skin pixels for each frame of the video.

The skin color signals are split up into 10-second segments using a sliding window with a step size/stride of 0.2 seconds to serve as the inputs for neural networks. From an optophysiological perspective, the reflected/reemitted light from the skin for the duration of one cycle of heartbeat, i.e., 0.5–1 seconds for a heart rate of 60–120 bpm, should contain almost the complete information necessary to estimate the instantaneous $\mathrm { S p O } _ { 2 } \left[ 4 \right]$ . In our system design, we use longer segments to add resilience against sensing noise. Since the segment length is one order of magnitude longer than the minimally required length to contain the $\mathrm { S p O } _ { 2 }$ information, we can use a fully-connected or convolutional structure to adequately capture the temporal dependencies without resorting to a recurrent neural network structure.

## B. Neural Network Architectures

The previous neural network work for $\mathrm { S p O } _ { 2 }$ prediction mainly explored prediction, but not the model explainability [7]. Explainability/interpretability is highly desirable in many applications yet often not sufficiently addressed, partly due to the black box nature of neural networks. From a healthcare standpoint, explainability is a key factor that should be taken into account at the beginning of the design of a system. Explainability is important for physiological and healthcare based applications to validate and provide strong justifications to users/clinicians that the proposed approach has a sound rationale and is trustworthy. We have learned this firsthand from discussions with collaborating medical professionals. Confirming that the neural network model is learning clinically relevant information will help ensure that the estimation capability can be replicated by others. This can be concerning if the performance varies too significantly across different subjects. Explainability may also be necessary for legal, certification, and regulatory purposes. Explainability in publiclyfunded research is also widely sought by governmental funding agencies to cope with taxpayers’ increasing expectations of transparency.

To extract features from the skin color signals and estimate $\mathrm { S p O } _ { 2 } ,$ we propose three physiologically motivated neural network structures. These structures are inspired by domain knowledge-driven physiological sensing methods and designed to be physically explainable. For heart rate sensing [21], [28] and respiratory rate sensing [29], the RGB skin color signals are often combined first followed by temporal feature extraction, as is done in the plane-orthogonal-to-skin (POS) algorithm [30]. In contrast, for conventional $\mathrm { S p O } _ { 2 }$ sensing methods such as the ratio-of-ratios [25], the temporal features are extracted first and the color components are combined at the end. Our proposed neural network structures explore different arrangements of channel combination and temporal feature extraction. We want to systematically compare the performance of our explainable model structures.

**Color Channel Mixing Followed by Feature Extraction:** In Model 1, shown as the leftmost structure depicted in Fig. 3, we combine the color channels first using several channel combination layers and then extract temporal features using temporal convolution and max pooling. A channel combination layer first linearly combines the $C _ { \mathrm { i n } }$ input channels/ vectors into $C _ { \mathrm { o u t } }$ activation vectors and then applies a rectified linear unit (ReLU) activation function to obtain the output channels/vectors. Mathematically, the channel combination layer is described as follows:

$$
\mathbf { V } = \sigma \mathopen { } \mathclose \bgroup \left( \mathbf { W } \mathbf { U } + \mathbf { b } \mathbb { 1 } ^ { T } \aftergroup \egroup \right) ,\tag{1}
$$

where $\mathbf { U } \in \mathbb { R } ^ { C _ { \mathrm { i n } \times L } }$ is the input comprised of $C _ { \mathrm { i n } }$ time series/vectors of length L. The initial channel combination layer has an input of three channels with 300 points along the time axis. $\mathbf { W } \in \mathbb { R } ^ { C _ { \mathrm { o u t } } \times C _ { \mathrm { i n } } }$ is a weight matrix, where each of the $C _ { \mathrm { o u t } }$ rows of the matrix is a different linear combination for the input channels. A bias vector b $\in \mathbb { R } ^ { C _ { \mathrm { o u t } } }$ contains the bias terms for each of the $C _ { \mathrm { o u t } }$ output channels, which ensures that each data point in the created segment of length L has the same intercept. $\mathbb { 1 } ^ { T } \in \mathbb { R } ^ { 1 \times L }$ is a row vector of all ones. The nonlinear ReLU function $\sigma ( x ) = \operatorname* { m a x } ( 0 , x )$ is applied elementwise to the activation map/matrix. The output of the channel combination layer $\mathbf { V } \in \mathbb { R } ^ { C _ { \mathrm { o u t } } \times   L }$ contains $C _ { \mathrm { o u t } }$ channels of nonlinearly combined input channels.

The channel mixing section concatenates multiple channel combination layers with decreasing channel counts to provide significant nonlinearity. The output of the last channel combination layer has seven channels. After the channel mixing, for temporal feature extraction, we utilize multiple convolutional and max pooling layers with a downsampling factor of two to extract the temporal features of the channel-mixed signals. When there are multiple filters in the convolutional layer, there will also be some additional channel combining with each filter outputting a channel-mixed signal. Finally, a single node is used to represent the predicted $\mathrm { S p O } _ { 2 }$ level. This model has three channel combination layers, three feature extraction layers, and a total of 34K trainable parameters.

**Feature Extraction Followed by Color Channel Mixing:** In Model 2, which is the middle structure depicted in Fig. 3, we reverse the order of color channel mixing and temporal feature extraction from that in Model 1. The three color channels are separately fed for temporal feature extraction. The convolutional layers learn different features unique to each channel. At the output of the temporal feature extraction section, each color channel has been downsampled to retain only the important temporal information. The color channels are then mixed together in the same way as described for Model 1 before outputting the $\mathrm { S p O } _ { 2 }$ value. This model has three channel combination layers, 2 feature extraction layers, and a total of 12K parameters.

**Interleaving Feature Extraction and Channel Mixing:** In our third model, we explore the possibility of interleaving the color channel mixing and temporal feature extraction steps. As illustrated by the rightmost structure depicted in Fig. 3, the input is first put through a convolutional layer with many filters and then passed to max pooling layers, resulting in feature extraction along the time as well channel combinations through each filter. The number of filters is reduced with each successive convolutional layer, gradually decreasing the number of combined channels and downsampling the signal in the time domain. This model has 4 layers and a total of 307K parameters.

**Loss Function and Parameter Tuning:** We use the root-mean-squared error (RMSE) as the loss function for all models. During training, we save the model instance at the epoch that has the lowest validation loss. The neural network inputs are scaled to have zero mean and unit variance to improve the numerical stability of the learning. The parameters and hyperparameters of each model structure were tuned using the HyperBand algorithm [31], which allows for faster and more efficient search over a large parameter space than grid search or random search. It does this by running random parameter configurations on a specific schedule of iterations per configuration, and uses earlier results to select candidates for longer runs. The parameters that are tuned include the learning rate, the number of filters and kernel size for convolutional layers, the number of nodes, the dropout probability, and whether to do batch normalization after each convolutional layer.

## IV. Experimental Results

## A. Dataset and Capturing Conditions

Our proposed models were evaluated on a self-collected dataset. The dataset consisted of hand video recordings and $\mathrm { S p O } _ { 2 }$ data from fourteen participants, of which there were six males and eight females between the ages of 21 and 30. Participants were asked to categorize their skin tone based on the Fitzpatrick skin types [32] shown in Fig. 4. The distribution of the participants’ skin types is as follows: Two participants of type II, eight participants of type III, one participant of type IV, and three participants of type V. This research was using protocol #1376735 approved by the University of Maryland Institutional Review Board (IRB).

During data collection, each participant was asked to place his/her hands still on a table to avoid hand motion. Their palm of the right hand and the back of the left hand were facing the camera, as illustrated in Fig. 5. We refer to these two hand-video capturing positions as palm up (PU) and palm down $\langle P D \rangle ,$ respectively. Each participant was asked to follow the breathing protocol outlined in Fig. 6(a). In each breath-holding cycle, the participant breathes normally for 30–40 seconds, exhales all the way, and then holds his/her breath for another 30–40 seconds. This breath-holding protocol aims to induce a wide dynamic range of $\mathrm { { } ^ { \cdot } S p O _ { 2 } }$ levels. The normal $\mathrm { S p O } _ { 2 }$ range for a healthy person is between 95% and 100%. By holding breath, $\mathrm { S p O } _ { 2 }$ can drop below 90%, as shown in the distribution of $\mathrm { S p O } _ { 2 }$ values in Fig. 6(b). This breath-holding cycle is repeated three times in each recording and each participant has two recordings with at least 15 minutes in between for both PU and PD hand-video capturing positions, resulting in a total of 56 recordings considering PU and PD separately. All videos were recorded using an iPhone 7 Plus. The participant’s $\mathrm { S p O } _ { 2 }$ was simultaneously measured using a CONTEC CMS-50E pulse oximeter clamped to the left index finger of the hand. We use this pulse oximeter as the reference measurement as it has been validated to be within ±2% of the true $\mathrm { S p O } _ { 2 }$ level for the range of $\mathrm { S p O } _ { 2 }$ levels in our dataset. The video frame rate of the smartphone is 30 fps and the sampling rate of the pulse oximeter for the reference $\mathrm { S p O } _ { 2 }$ measurements is 1 Hz.

The reference $\mathrm { S p O } _ { 2 }$ signal is interpolated to 5 sample points per second to match the segment sampling rate using a smooth spline approximation [33]. Each RGB segment and $\mathrm { S p O } _ { 2 }$ value pair is fed into our models as a single data point, the models output a single $\mathrm { S p O } _ { 2 }$ estimate per segment. To evaluate a model on a video recording, the model is sequentially fed with all RGB segments from the recording to generate a time series of preliminarily predicted $\mathrm { S p O } _ { 2 }$ values. All predictions greater than 100% $\mathrm { S p O } _ { 2 }$ are clipped to

100% based on physiological knowledge. A 10-second long moving average filter is applied to generate a refined time series of predicted $\mathrm { S p O } _ { 2 }$ values.

## B. Participant-Specific Results

To investigate how well the proposed models could learn to estimate a specific individual’s $\mathrm { S p O } _ { 2 }$ from his/her own data, we first conducted participant-specific experiments, that is, we learn individualized models for each participant. The participant-specific experiment is important because 1) it sets a baseline understanding of how a model performs when the participant is known, where we can develop a specific model for him/her to improve personalized healthcare; 2) it enables the analysis of the health status of an individual over time and contributes to the emerging digital twins paradigm for personalized healthcare [34].

**Experimental Setting:** Since each participant has two recordings for each of the PU and PD cases, one recording is used for training and validation of the model and the other recording is for testing. An example of the training and validation predictions curves is shown in Fig. 7(a). Each recording contains three breathing cycles, for each training validation recording, the first two breathing cycles are taken for training and the third cycle is used for validation. Splitting the recordings into cycles instead of randomly sampling the 10-sec overlapping RGB segments ensures that there are no overlapping segments of data between the training and validation set. Example test prediction curves and their Pearson’s correlation and mean absolute error (MAE) are shown for reference in Fig. 7(b). The Pearson’s correlation shows how well the predicted signal follows the rising and falling trend in the reference signal. It should be noted that if the correlation is low, e.g., a constant temporal estimate, then the MAE and RMSE metrics are less meaningful as shown in Fig. $8 ( \mathrm { a } )$ . It is also possible for the correlation to be high but the absolute difference between the predicted and reference signal is large as shown in Fig. 8(b). For the participant-specific experiments, due to the small dataset size, we augment the training and validation data by sampling with replacement. This is an example of the bootstrapping data reuse strategy [35, Chapter 5]. The oversampling also helps address the imbalance in $\mathrm { S p O } _ { 2 }$ data values that is shown in Fig. 6(b).

In each experiment, the model structure and hyperparameters are first tuned using the training and validation data. Once the model has been tuned, we train multiple instances of the model using the best tuned hyperparameters. Between each instance, we vary the random seed used for model weights initialization and random oversampling. Each model instance is evaluated on the training/validation recording, the model instance that achieves the highest validation RMSE is selected for evaluation on the test recording. This model is then evaluated on the test recording to obtain the final test results.

**Results:** Table II shows the performance comparison of our proposed models with the prior-art model from Ding et al. [7] and the classic ratio-of-ratios method proposed by Scully et al. [5]. To the best of our knowledge, Ding et al.’s model is the only convolutional neural network structure that has been proposed for contact-based $\mathrm { S p O } _ { 2 }$ estimation. Its structure is similar to our Model 3 but with fewer layers. We select [5] to compare because other noncontact $\mathrm { S p O } _ { 2 }$ methods listed in Table I, such as [9], [11], [12], [14], [15], [16],

[17], are variants of it with different light source/sensor setups while their algorithmic core is still based on the ratio-of-ratios principles that requires explicit AC/DC feature extraction and machine learning algorithms to model the relation between the values of the ratio-of-ratios and $\mathrm { S p O } _ { 2 }$

The performance is measured in Pearson’s Correlation, mean absolute error (MAE), and root mean squared error (RMSE) and results of each condition are summarized in the median and interquartile range (IQR). IQR quantifies the spread of an empirical distribution of a set of data points by computing the difference between the first quartile and the third quartile of the distribution. We use IQR to describe the middle spread of the data as well as to distinguish outliers.

Table II reveals that Model 2 achieves the best correlation in both PD and PU cases, whereas Model 3 achieves the best MAE and a comparable correlation with Model 2, suggesting that Model 2 and Model 3 are comparably the best in the individualized learning. Even though the method proposed in Scully et al. [5] achieves the best (lowest) RMSE, its correlations are the worst (lowest). This suggests that the classic ratio-of-ratios method cannot track the trend of $\mathrm { S p O } _ { 2 }$ well using the contactless measurement by smartphone. All of our model configurations outperform Ding et al. [7]. For example, in the PU case for Model 3, the correlation is improved from 0.34 to 0.41 and the MAE is lowered from 3.40% to 1.81%. It is worth noting that the international standard for clinically acceptable pulse oximeters allows an error of 4% [36], and our estimation errors are all within this range.

There are two factors, including the skin type and the side of the hand, which might influence the performance of $\mathrm { S p O } _ { 2 }$ estimation. We therefore investigate the following two questions: (1) Whether the different skin types matter in PU or PD cases, and (2) whether the side of hand matters in lighter skin (types II + III) or darker skin (types $\mathrm { I V } + \mathrm { V ) }$ . The box plots in Fig. 9 summarize the distributions of the test correlations from all the three proposed models in PU and PD modes of (a) lighter-skin and darker-skin participants, and (b) all participants.

**Bayesian statistical test:** We use Bayesian statistical tests to further analyze the results in Fig. 9 by providing a probabilistic assessment of whether the results from two groups being compared have the same mean [37], [38], [39], [40], [41]. We avoid using the popular -test because it makes only a binary decision due to its lack of direct information about the probability of difference between group means of the given data [38]. In contrast, the Bayesian statistical test computes the posterior distribution of difference between the two group means to quantify its certainty of possible values [37]. The decision rule of the Bayesian statistical test for the null hypothesis that the two groups have the same mean can be stated as follows given the region of practical equivalence (ROPE) of zero difference [40]:

(Accepted): If the percentage of the posterior distribution of the group-mean difference inside the ROPE is sufficiently high (e.g., greater than 95% [40]), then the null hypothesis is accepted.

(Rejected): If the percentage of the posterior distribution of the group-mean difference inside the ROPE is sufficiently low (e.g., less than 2.5% [40]), then the null hypothesis is rejected.

(Undecided): When the null hypothesis is neither accepted nor rejected, the percentage of the posterior distribution of the group-mean difference inside the ROPE can be used to quantify the certainty that two group means are the same. One example is shown in Fig. 10.

To conduct the Bayesian statistical tests, we use an R statistical package named BEST [42]. To determine the ROPE on the difference between the means, we use Cohen’s established convention that the ROPE of small standardized mean difference is [−0.1, 0.1] [39], [41]. Given the standard deviation 0.3 of our data, the ROPE for the difference of means of our data is scaled to [−0.03, 0.03].

To answer question (1) about the impact of the skin type on the prediction performance, we focus on the left panel of Fig. 9(a). For the PD case, only 14% of the posterior distribution of the difference between the means of the lighter and darker skin groups falls in the ROPE. For the PU case, 23% of the posterior distribution falls in the ROPE. This suggests that it is highly credible to conclude that the skin type makes a difference for $\mathrm { S p O } _ { 2 }$ prediction, and the difference is more certain to be observed when using the back of the hand as the ROI compared to using the palm.

To answer question (2), we first focus on the left panel of Fig. 9(b) when participants of all skin colors are considered together. 33% of the posterior distribution of the difference of means between PU and PD cases falls in the ROPE. We then zoom into the darker skin group as shown in the left panel of Fig. 9(a), only 15% of the posterior distribution of the difference of means between PD and PU cases falls in the ROPE, whereas for the lighter skin group, 31% of the posterior distribution falls in the ROPE. This implies that it is highly credible that the side of the hand may have some impact on $\mathrm { S p O } _ { 2 }$ prediction, especially when concerning mainly the darker skin group.

## C. Leave-One-Participant-Out Results

To investigate whether the features learned by the model from other participants are generalizable to new participants whom it has not seen before, we conduct leave-oneparticipant-out experiments. For each experiment, when testing on a certain participant, we use all the other participant’s data for training and leave the test participant’s data out. The recordings from all the non-test participants are used for participant-wise cross-validation to select the best model structure and hyperparameters. The selected model is evaluated on the two recordings of the test participant, whose data was never seen by the model during training.

Table III shows the performance comparison of each model in leave-one-participant-out experiments. Model 1 achieved the best performance in terms of correlation and achieved the best MAE and RMSE for the PU case. Similar to the participant-specific case, the classic ratio-of-ratios method proposed in Scully et al. [5] achieved better MAE and RMSE results for the PD case but the correlation result was low, suggesting that the model achieved low

error by simply predicting a nearly constant $\mathrm { S p O } _ { 2 }$ near the middle of the $\mathrm { S p O } _ { 2 }$ range. The best performance of Model 1 in the leave-one-participant-out experiment may imply that the features extracted after combining the color channels at the beginning of the pipeline can be generalized better to unseen participants than the features extracted before channel combination or through interleaving as in Models 2 or 3.

In the participant-specific case, the model is specifically tailored to the test individual, whereas the leave-one-participant-out case is more difficult because the model needs to accommodate for the variation in the population. As expected, in Fig. 9, we observe that the overall results from the leave-one-participant-out experiments do not match those from the participant-specific experiments. Because of the modest size of the dataset, the model has not seen as diverse data as a larger and richer dataset would offer. The generalization capability to new participants can be improved when more data is available.

We now revisit the two research questions raised in Section IV-B under the leave-oneparticipant-out scenario. First, we analyze the impact of skin type given the same side of the hand. From the right panel of Fig. 9(a), in the PD case, only 0.04% of the posterior distribution of the difference of means between lighter and darker skin groups is within the ROPE, suggesting that the null hypothesis is rejected and the darker skin group outperforms the lighter skin group. In the PU case, 18% of the posterior distribution falls within the ROPE. This observation is consistent with the participant-specific experiments that when using the back of the hand as the ROI, the skin color is more credible to be a factor in the accuracy of $\mathrm { S p O } _ { 2 }$ estimation than using the palm.

Second, we analyze the impact of the side of the hand for two skin color groups. For the darker skin group shown in the right panel of Fig. 9(a), only 9% of the posterior distribution of the difference of means of the PU and PD cases falls in the ROPE. This shows that there is a high uncertainty in the estimate of zero difference, which is consistent with the results from the participant-specific experiments. However, unlike the participant-specific experiments, for the lighter skin group, 0.2% of the posterior distribution of the difference of means between PU and PD cases falls in the ROPE. This suggests that the null hypothesis is rejected and that the PU outperforms the PD in the lighter skin group. As for the mixed group illustrated in the right panel of Fig. 9(b), only 8% of the posterior distribution of the difference of means falls in the ROPE, suggesting that there is a high uncertainty to conclude that PU and PD cases are comparable.

This different generalization capability in the PU and PD cases may be attributed to the skin color difference between the palm and the back of the hand. The color of the back of the hand tends to be darker than the color of the palms and has larger color variation among participants due to different degrees of sunlight exposure. In contrast, the color variation of the palms is much milder among participants. Furthermore, in the participant-specific experiments, the individualized models learn the traits of the skin type and the side of the hand from each participant, whereas, in the leave-one-participant-out experiments, the learned model must capture the general characteristics of the population.

## D. Ablation Studies

To justify the use of nonlinear channel combinations and convolutional layers for temporal feature extraction in our proposed models, we conduct two ablation studies comparing the performance of these model components to other generic ones. We focus on the PU case to avoid the uncontrolled impact of such factors as skin tone and hair. In the first ablation study, we compare nonlinear to linear channel combination. We create a variant of Model 1 with only a single linear channel combination layer with no activation function and repeat the leave-one-participant-out experiments. In the second study, we compare the performance of using convolutional layers for temporal feature extraction to using fully-connected dense layers. We create this second variant of Model 1 and repeat leave-one-participant-out experiments.

Table IV presents the medians and IQRs specified for numerical comparison of the ablation study. First, we compare the first and the third rows in Table IV for ablation study 1. Our proposed Model 1 achieves a better correlation with a median of 0.46 and IQR of 0.36 and a better RMSE with a median of 2.32 and IQR of 0.87 than its linear channel combination variant. Besides, Model 1 achieves a comparable MAE with a better median of 1.97 but a wider IQR of 0.80. The overall better performance of Model 1 suggests the necessity of using the nonlinear channel combination method. Second, in ablation study 2, we compare the second and the third rows in Table IV. We observe that Model 1 outperforms its second variant with fully connected layers for feature extraction with better medians in terms of correlation (0.46 vs. 0.41), MAE (1.97 vs. 2.29), and RMSE (2.32 vs. 2.66), and narrower IQR of correlation. This suggests that convolutional layers are better than fully connected layers for temporal feature extraction.

## V. Discussion

## A. Contact-Based Dataset Testing

We also test our models on the publicly available dataset gathered by Nemcova et al. for their $\mathrm { S p O } _ { 2 }$ estimation work [19]. This dataset consists of contact-based smartphone video recordings where a participant placed a finger on the smartphone camera and was illuminated by the camera flashlight. Participants were asked to breathe normally without following any sophisticated breathing protocol. Each recording lasts about 10 to 20 seconds. The subject for each recording is not identified, so subject-specific and leave-oneparticipant-out experiments cannot be conducted. There is a single reference $\mathrm { S p O } _ { 2 }$ value associated with each recording. We used 14 recordings for training and seven recordings for testing and compared them with the modified ratio-of-ratios method proposed in their paper.

As shown in Table V, Models 1 and 2 outperform the method used by Nemcova et al. on both the training and test recordings. Model 3 is not able to generalize well from the training set to the test set, which may be due to the small size of the dataset. It should be noted that because the participants were not asked to follow any sophisticated breathing protocol, the dynamic range of $\mathrm { S p O } _ { 2 }$ values is narrow. These results show that our CNN Models 1 and 2 work well for contact-based video recordings in addition to contactless videos recordings.

## B. Ability to Track $\mathbf { s p o _ { 2 } }$ Change

By employing the standard machine learning methodology of training-validation-test split in Section IV to learn neural networks that perform well on unseen data, we have already ensured the generalizability of our models [43, Chapter 11]. As further evidence that our models are capable of outputting meaningful predictions, we compare $\mathrm { S p O } _ { 2 }$ predictions from our learned models to randomly generated $\mathrm { S p O } _ { 2 }$ values. For each reference signal, a random prediction signal was generated by choosing $\mathrm { S p O } _ { 2 }$ values between the minimum and maximum values from the reference signal and applying a moving average window in the same way as is applied to the neural network predictions. Fig. 11(a) shows a histogram of the correlations between the reference $\mathrm { S p O } _ { 2 }$ signals and the randomly generated predictions and Fig. 11(b) shows a histogram of correlations between the reference SpO<sub>2</sub> signals and the predictions generated by Model 2. It is revealed that the neural network with a median correlation of $0 . 4 1 ^ { 1 }$ outperforms random guessing with a median correlation of −0.02, confirming Model 2’s capability to track $\mathrm { S p O } _ { 2 }$

## C. Visualizations of RGB Combination Weights

To understand and explain what our physiologically inspired models have learned, we conduct a separate investigation to visualize the learned weights for the RGB channels. Our goal is to understand the best way to combine the RGB channels for $\mathrm { S p O } _ { 2 }$ prediction. Having an explainable model is important for a physiological prediction task like this. Our neural network models can be considered as nonlinear approximations of the hypothetically true function that can extract the physiological features related to $\mathrm { S p O } _ { 2 }$ buried in the RGB videos. The ratio-of-ratios method [4], [45], for example, is another such extractor that combines the information from the different color channels at the end of the pipeline. For this experiment, we use the modified version of Model 1 from the ablation studies that has only a single linear channel combination at the beginning. Seeing that using a single linear channel combination did not significantly reduce model performance in the ablation studies, and understanding that the linear component may dominate the Taylor expansion of a nonlinear function, we use only linear combinations for this model to facilitate more interpretable visualizations.

We have trained 100 different instances of the model on the first two cycles from all the recordings and tested on the third cycle from all recordings. The difference between each instance is that the weights are randomly initialized. The weights for each channel learned by the model instances were visualized as points representing the heads of the linear combination vector in RGB space. Each point is colored according to the average test correlation achieved by the model instance. Figs. 12(a) and 12(b) show the projections of these points onto the RB and RG planes. The subfigures reveal that the majority of the channel weights lay along certain lines in the RGB space. For the weights on the line, the ratio of the blue channel weight to the red channel weight is 0.87, the ratio of the green channel weight to red channel weight is 0.18. It is clear that the red and blue channels are the dominating factors for $\mathrm { S p O } _ { 2 }$ prediction.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>It has been shown in other applications that even low correlation coefficients can be meaningful. For example, in photo response non-uniformity (PRNU) work, the device used to take a photo can be predicted with correlation values below 0.1 [44].</span></small>

To further verify this result, we repeat this experiment under the following setup: instead of using the data from all participants, for each model instance, we randomly select seven participants and use their data for training and testing. In this case, the difference between each model instance is not only the initialized weights but also the random subset of participants that the model was trained on. Fig. 12(d) reveals that most of the betterperforming instances (with $\rho   \geq   0 . 4 5 )$ have little contribution from the green channel. In Fig. $1 2 ( \mathrm { c } )$ , we again see that most of the points lay on a line in the RB plane, the ratio of the blue channel weight to the red channel weight for these points is 0.80.

These results are in accordance with the biophysical understanding of how light is absorbed by hemoglobin in the blood. Recall that Fig. 2 reveals a large difference between the extinction coefficients, or the amount of light absorbed, by deoxygenated and oxygenated hemoglobin at the red wavelength. There is a significantly smaller difference at the blue wavelength and almost no difference at green. The amount of light absorbed influences the amount of light reflected which can be measured through the camera. A larger difference in extinction coefficients makes it easier to measure the ratio of light absorbed by oxygenated vs. deoxygenated hemoglobin over time. This ratio indicates the level of blood oxygen saturation. Therefore, from a physiological perspective, it makes sense for the neural networks to give larger weight to the red and then blue channels and give little to the green channel. These visualizations indicate that the models are learning physically meaningful features.

## VI. Conclusion and Future Work

In this paper, we have proposed the first CNN-based work to solve the challenging problem of video-based remote $\mathrm { S p O } _ { 2 }$ estimation. We have designed three optophysiologically inspired neural network architectures. In both participant-specific and leave-one-participantout experiments, our models are able to achieve better results than the state-of-the-art method. We have also analyzed the effect of skin color and the side of the hand on $\mathrm { S p O } _ { 2 }$ estimation and have found that in the leave-one-participant-out experiments, the side of the hand plays an important role, with better $\mathrm { S p O } _ { 2 }$ estimation results achieved in the palm-up case for the lighter-skin group. We have also shown the explainability of our designed architectures by visualizing the weights for the RGB channel combinations learned by the neural network, and have confirmed that the choice of the color band learned by the neural network is consistent with the established optophysiological methods.

In future work, we plan to investigate the impact of decreasing the measurement duration since shorter measurement duration is generally preferred in clinical applications. Another direction is to investigate the effectiveness and performance of the proposed $\mathrm { S p O } _ { 2 }$ estimation method in clinical or physiological applications while the participants are in motion.

## Acknowledgments

This work was supported in part by NSF ECCS, under Grants 2030502, 2030430, and 2030382, a UM Venture COVID Challenge Award, in part by the National Institute of Allergy and Infectious Diseases (NIAID) Centers of Excellence for Influenza Research and Surveillance, under Contract HHSN272201400008C, in part by the Centers for Disease Control and Prevention (CDC) under Contract 200-2020-09528, and in part by the Bill & Melinda Gates Foundation, and a generous gift from The Flu Lab ([https://theflulab.org](https://theflulab.org/)).

## References

[1]. Nitzan M, Romem A, and Koppel R, “Pulse oximetry: Fundamentals and technology update,” Med. Devices, vol. 7, pp. 231–239, 2014.

[2]. Couzin-Frankel J, “The mystery of the pandemic’s ‘happy hypoxia’,” Science, vol. 368, pp. 455–456, 2020. [Online]. Available: [https://science.sciencemag.org/content/368/6490/455](https://science.sciencemag.org/content/368/6490/455) [PubMed: 32355007]

[3]. Starretal N., “Pulse oximetry in low-resource settings during the COVID-19 pandemic,” Lancet Glob. Health, vol. 8, no. 9, pp. e1121–e1122, Sep. 2020. [PubMed: 32628910]

[4]. Severinghaus JW, “Takuo Aoyagi: Discovery of pulse oximetry,” Anesth. Analg, vol. 105, no. 6, pp. S1–S4, Dec. 2007. [PubMed: 18048890]

[5]. Scully CG et al. , “Physiological parameter monitoring from optical recordings with a mobile phone,” IEEE Trans. Biomed. Eng, vol. 59, no. 2, pp. 303–306, Feb. 2012. [PubMed: 21803676]

[6]. Lu Z, Chen X, Dong Z, Zhao Z, and Zhang X, “A prototype of reflection pulse oximeter designed for mobile healthcare,” IEEE J. Biomed. Health Informat, vol. 20, no. 5, pp. 1309–1320, Sep. 2016.

[7]. Ding X, Nassehi D, and Larson EC, “Measuring oxygen saturation with smartphone cameras using convolutional neural networks,” IEEE J. Biomed. Health Informat, vol. 30, no. 6, pp. 2603–2610, Nov. 2019.

[8]. Herbert LJ and Wilson IH, “Pulse oximetry in low-resource settings,” Breathe, vol. 9, no.2, pp. 90–98, 2012. [Online]. Available: [https://breathe.ersjournals.com/content/9/2/90](https://breathe.ersjournals.com/content/9/2/90)

[9]. Kong L et al. , “Non-contact detection of oxygen saturation based on visible light imaging device using ambient light,” Opt. Exp, vol.21, no.15, pp. 17464–17471, Jul. 2013.

[10]. Gastel MV, Stuijk S, and De Haan G, “New principle for measuring arterial blood oxygenation, enabling motion-robust remote monitoring,” Sci. Rep, vol. 6, no. 1, pp. 1–16, Dec. 2016. [PubMed: 28442746]

[11]. Shao D et al. , “Noncontact monitoring of blood oxygen saturation using camera and dualwavelength imaging system,” IEEE Trans. Biomed. Eng, vol. 63, no. 6, pp. 1091–1098, Jun. 2016. [PubMed: 26415199]

[12]. Tsai H-Y, Huang K-C, and Yeh JA, “No-contact oxygen saturation measuring technology for skin tissue and its application,” IEEE Instrum. Meas. Mag, vol. 19, no. 5, pp. 57–64, Oct. 2016.

[13]. van Gastel M, Verkruysse W, and de Haan G, “Data-driven calibration estimation for robust remote pulse-oximetry,” Appl. Sci., vol. 9, no. 18, Jan. 2019, Art. no. 3857.

[14]. Bal U, “Non-contact estimation of heart rate and oxygen saturation using ambient light,” Biomed. Opt. Exp, vol. 6, no. 1, pp. 86–97, Jan. 2015.

[15]. Casalino G, Castellano G, and Zaza G, “A m Health solution for contactless self-monitoring of blood oxygen saturation,” in Proc. IEEE Symp. Comput. Commun., 2020, pp. 1–7.

[16]. Tarassenko L, Villarroel M, Guazzi A, Jorge J, Clifton D, and Pugh C, “Non-contact video-based vital sign monitoring using ambient light and auto-regressive models,” Physiol. Meas, vol. 35, no. 5, Mar. 2014, Art. no. 807.

[17]. Sun Z, He Q, Li Y, Wang W, and Wang RK, “Robust non-contact peripheral oxygenation saturation measurement using smartphone-enabled imaging photoplethysmography,” Biomed. Opt. Exp, vol. 12, no. 3, pp. 1746–1760, Mar. 2021.

[18]. “Optical absorption of hemoglobin,” 1998. Accessed: Sep. 3, 2021. [Online]. Available: [https://omlc.org/spectra/hemoglobin/](https://omlc.org/spectra/hemoglobin/)

[19]. Nemcova A et al. , “Monitoring of heart rate, blood oxygen saturation, and blood pressureusing a smartphone,” Biomed. Signal Process. Control, vol. 59, May 2020, Art. no. 101928.

[20]. Lamonaca F, Carni D, Grinaldi D, Nastro A, Riccio M, and Spagnolo V, “Blood oxygen saturation measurement by smartphone camera,” in Proc. IEEE Intl. Symp. Med. Meas. Appl, 2015, pp. 359–364.

[21]. Niu X, Shan S, Han H, and Chen X, “RhythmNet: End-to-end heart rate estimation from face via spatial-temporal representation,” IEEE Trans. Image Process, vol. 29, pp. 2409–2423, 2020.

[22]. Chen W and McDuff D, “DeepPhys: Video-based physiological measurement using convolutional attention networks,” in Proc. Eur. Conf. Comput. Vis, 2018, pp. 349–365.

[23]. Špetlík R, Franc V, and Matas J, “Visual heart rate estimation with convolutional neural network,” in Proc. Brit. Mach. Vis. Conf, 2018, pp. 3–6.

[24]. Zheng Y, Wang H, and Hao Y, “Mobile application for monitoring body temperature from facial images using convolutional neural network and support vector machine,” Mobile Multimedia/ Image Process. Secur. Appl., vol. 11399, pp. 53–63 2020.

[25]. Webster JG, Design of Pulse Oximeters. Boca Raton, FL, USA: CRC Press, Oct. 1997.

[26]. Burger W and Burge MJ, Digital Image Processing - an Algorithmic Introduction Using Java. Berlin, Germany: Springer, 2008.

[27]. Otsu N, “A threshold selection method from gray-level histograms, ”IEEE Trans. Syst., Man, Cybernet, vol. 9, no. 1, pp. 62–66, Jan. 1979.

[28]. Zhu Q, Wong C-W, Fu C-H, and Wu M, “Fitness heart rate measurement using face videos,” in Proc. IEEE Int’l Conf. Image Proc, 2017, pp. 2000–2004.

[29]. Chen M, Zhu Q, Wu M, and Wang Q, “Modulation model of the photoplethysmography signal for vital sign extraction,” IEEE J. Biomed. Health Informat, vol. 25, no. 4, pp. 969–977, Apr. 2021.

[30]. Wang W, den Brinker AC, Stuijk S, and de Haan G, “Algorithmic principles of remote PPG,” IEEE Trans. Biomed. Eng, vol. 64, no. 7, pp. 1479–1491, Jul. 2017. [PubMed: 28113245]

[31]. Li L, Jamieson K, DeSalvo G, Rostamizadeh A, and Talwalkar A, “Hyperband: A novel banditbased approach to hyperparameter optimization,” J. Mach. Learn. Res, vol. 18, no. 1, pp. 6765–6816, Apr. 2017.

[32]. “Fitzpatrick Skin Phototype, Australian radiation protection and nuclear safety agency,” 2018. Accessed: Mar. 9, 2021. [Online]. Available: [https://www.arpansa.gov.au/sites/default/files/legacy/pubs/RadiationProtection/FitzpatrickSkinType.pdf](https://www.arpansa.gov.au/sites/default/files/legacy/pubs/RadiationProtection/FitzpatrickSkinType.pdf)

[33]. Green PJ and Silverman BW, Nonparametric Regression and Generalized Linear Models. Boca Raton, FL, USA: Chapman Hall, 1990.

[34]. Bruynseels K, de Sio FS, and van den Hoven J, “Digital twins in health care: Ethical implications of an emerging engineering paradigm,” Front. Genet., vol. 9, 2018, Art. no. 31. [PubMed: 29487613]

[35]. James G, Witten D, Hastie T, and Tibshirani R, An Introduction to Statistical Learning. Berlin, Germany: Springer, 2013.

[36]. Medical Electrical Equipment–Part 2–61: Particular Requirements for Basic Safety and Essential Performance of Pulse Oximeter Equipment, ISO 80601–2-61:2011, International Organization for Standardization, Geneva, Switzerland, May 2011.

[37]. Kruschke JK and Liddell TM, “The Bayesian new statistics: Hypothesis testing, estimation, meta-analysis, and power analysis from a Bayesian perspective,” Psychon. Bull. Rev, vol. 25, no. 1, pp. 178–206, 2018. [PubMed: 28176294]

[38]. Kruschke JK, “Bayesian estimation supersedes the t test,” J. Exp. Psychol.: Gen, vol. 142, no. 2, pp. 573–603, 2013. [PubMed: 22774788]

[39]. Kruschke JK and Liddell TM, “Bayesian data analysis for newcomers,” Psychon. Bull. Rev, vol. 25, no. 1, pp. 155–177, 2018. [PubMed: 28405907]

[40]. Kruschke JK, “Bayesian analysis reporting guidelines,” Nature Hum. Behav, vol. 5, no. 10, pp. 1282–1291, 2021. [PubMed: 34400814]

[41]. Kruschke JK, “Rejecting or accepting parameter values in Bayesian estimation,” Adv. Methods Practices Psychol. Sci, vol. 1, no. 2, pp. 270–280, 2018.

[42]. “R Package for BEST: Bayesian estimation supersedes the t-test,” 2018. Accessed: Sep. 30, 2021. [Online]. Available: [https://CRAN.R-project.org/package=BEST](https://CRAN.R-project.org/package=BEST)

[43]. Shalev-Shwartz S and Ben-David S, Understanding Machine Learning: From Theory to Algorithms. Cambridge, U.K.: Cambridge Univ. Press, 2014.

[44]. Baar T, van Houten W, and Geradts Z, “Camera identification by grouping images from database, based on shared noise patterns,” Jul. 2012. [Online]. Available: [https://arxiv.org/abs/1207.2641](https://arxiv.org/abs/1207.2641)

[45]. Tian X, Wong C-W, Ranadive SM, and Wu M, “A multi-channel ratio-of-ratios method for noncontact hand video based SpO2 monitoring using smartphone cameras,” IEEE J. Sel. Topics Signal Process, vol. 16, no. 2, pp. 197–207, Feb. 2022.

![](images/page_18_image_6.jpg)

Fig. 1.

The overall pipeline for our proposed method. The hand is first recorded and then the hand and skin pixels are segmented from the background. The average pixel values of the hand for each color channel is calculated frame by frame. This results in an RGB time series which is fed into the neural neural network model for $\mathrm { S p O } _ { 2 }$ estimation.

![](images/page_19_chart_6.jpg)

Fig. 2.

Extinction coefficient curves of hemoglobin showing the absorption properties at different wavelengths. The curves were plotted based on [7], [18]. The difference between oxygenated hemoglobin (HbO2) and deoxygenated hemoglobin (Hb) at the red and blue/ infrared wavelengths means that these color channels contain useful information for $\mathrm { S p O } _ { 2 }$ prediction by means of optophysiological principles.

Fig. 3.

![](images/page_20_image_7.jpg)

Proposed network structures for predicting an $\mathrm { S p O } _ { 2 }$ level from a fixed-length segment of skin color signals. We highlight the differences among the three model configurations instead of showing the exact model structures. Model 1 combines the RGB channels before temporal feature extraction. Model 2 extracts the temporal features from each channel separately and fuses them toward the end. Model 3 interleaves color channel mixing and temporal feature extraction.

![](images/page_21_image_6.jpg)

Fig. 4. Fitzpatrick skin types [32].

![](images/page_22_image_6.jpg)

Fig. 5. Setup for capturing hand videos. Over the top is an smartphone device recording a single video for both hands. The left and right hands are in the palm down (PD) and palm up (PU) positions, respectively. The CMS-50E pulse oximeter clamped to the left index finger records reference $\mathrm { S p O } _ { 2 }$ signals.

![](images/page_23_image_6.jpg)

(a)

![](images/page_23_chart_8.jpg)

(b)

Fig. 6.

(a) Breathing protocol that participants were asked to follow, including 3 cycles of normal breathing and breath holding. (b) Histogram of $\mathrm { { } ^ { \cdot } S p O _ { 2 } }$ values in the collected dataset.

![](images/page_24_chart_6.jpg)

(a)

![](images/page_24_chart_8.jpg)

![](images/page_24_chart_9.jpg)

![](images/page_24_chart_10.jpg)

![](images/page_24_chart_11.jpg)

(b)

Fig. 7.

(a) Training vs. validation predictions. (b) Test predictions of varying performance with reference $\mathrm { S p O } _ { 2 } .$ The higher the Pearson’s correlation, the better the prediction captures the reference $\mathrm { S p O } _ { 2 }$ trend. The lower the MAE, the better the prediction captures the dips in $\mathrm { S p O } _ { 2 }$

![](images/page_25_chart_6.jpg)

(a)

![](images/page_25_chart_8.jpg)

(b)

Fig. 8.

Cases where the proposed model fails to accurately predict $\mathrm { S p O } _ { 2 } .$ (a) The model predicts a near constant $\mathrm { S p O } _ { 2 }$ that results in small MAE but also low correlation. (b) The model prediction follows the general trend of the reference $\mathrm { S p O } _ { 2 }$ signal but does not capture the magnitude of the dips. This results in a high correlation but also large MAE.

![](images/page_26_chart_6.jpg)

(a)

![](images/page_26_chart_8.jpg)

(b)

Fig. 9.

Box plots comparing distributions of correlations for (a) lighter vs. darker skin types, and (b) PD vs. PU for all skin types. The PD results are better for darker skin tones in both the participant-specific and leave-one-out cases.

![](images/page_27_chart_6.jpg)

Fig. 10.

Posterior distribution of the difference of group means. This shows an example of an undecided case of the Bayesian statistical test given that the ROPE of zero difference is set to $[ - 0 . 0 3 , 0 . 0 3 ]$ and 33% of the posterior distribution falls within the ROPE. The percentage of coverage can be used to quantify the certainty that two groups have the same mean.

![](images/page_28_chart_6.jpg)

(a)

![](images/page_28_chart_8.jpg)

(b)

Fi 11 g. .

Histograms of correlation values between reference $\mathrm { S p O } _ { 2 }$ signals and (a) randomly generated $\mathrm { S p O } _ { 2 }$ signals, or (b) $\mathrm { S p O } _ { 2 }$ signals predicted by neural network Model 2. The correlation distribution for Model 2 is centered much higher than the random guess, confirming Model $2 ^ { \circ } \mathrm { s }$ capability to track $\mathrm { S p O } _ { 2 }$

![](images/page_29_image_6.jpg)

(a)

![](images/page_29_image_8.jpg)

(b)

![](images/page_29_image_10.jpg)

(c)

![](images/page_29_image_12.jpg)

(d)

Fig. 12.

Learned RGB channel weights. Plots (a) and (b) are the channel weights learned by different model instances trained on the data of all study participants together, projected onto the RB and RG planes in the RGB space. Plots (c) and (d) are the RB and RG projections of the learned channel weights for model instances trained on random subsets of the participants data. Each point is color-coded according to the correlation $\rho$ achieved by the instance.

TABLE I

Comparison of Various $\mathrm { S p O } _ { 2 }$ Measurement Methods

<table><tr><td rowspan="2">Methods</td><td colspan="5">Characteristics</td></tr><tr><td>Non-contact?</td><td>ROI</td><td>Measurement Equipment</td><td>Optophysiology?</td><td>Feature Extraction</td></tr><tr><td>[5], [6] [19], [20]</td><td>x</td><td>Fingertip</td><td>Smartphone</td><td> $\checkmark$ </td><td>Explicit</td></tr><tr><td>[7]</td><td> $\pmb { x }$ </td><td>Fingertip</td><td>Smartphone</td><td> $\pmb { x }$ </td><td>Implicit (CNN)</td></tr><tr><td>[9]-[11]</td><td> $\checkmark$ </td><td>Face</td><td>Mono. Cameras/Light Source</td><td> $\checkmark$ </td><td>Explicit</td></tr><tr><td>[14]-[17]</td><td> $\checkmark$ </td><td>Face</td><td>RGB cameras</td><td> $\checkmark$ </td><td>Explicit</td></tr><tr><td>[12]</td><td> $\checkmark$ </td><td>Hand</td><td>Mono. Cameras/Light Source</td><td> $\checkmark$ </td><td>Explicit</td></tr><tr><td>Proposed Method</td><td> $\checkmark$ </td><td>Hand</td><td>Smartphone</td><td> $\checkmark$ </td><td>Implicit (CNN)</td></tr></table>

TABLE II

Performance Comparison of Each Model Structure for Participant-Specific Experiments

| Hand Mode | Correl Median | ation IQR | MAE Median | (%)IQR | RMSE Median | (%)IQR |
| --- | --- | --- | --- | --- | --- | --- |
| PD | 0.41 | 0.40 | 2.12 | 0.91 | 2.51 | 0.78 |
| Model 1 (Proposed) |  |  |  |  |  |  |
| PU | 0.39 | 0.37 | 2.16 | 1.80 | 2.70 | 2.09 |
| PD | 0.46 | 0.44 | 2.09 | 1.32 | 2.52 | 1.63 |
| Model 2 (Proposed) |  |  |  |  |  |  |
| PU | 0.41 | 0.32 | 1.96 | 0.68 | 2.48 | 0.89 |
| PD | 0.44 | 0.40 | 1.93 | 1.11 | 2.48 | 1.31 |
| Model 3 (Proposed) |  |  |  |  |  |  |
| PU | 0.41 | 0.46 | 1.81 | 1.83 | 2.43 | 2.44 |
| PD | 0.08 | 0.37 | 1.94 | 0.92 | 2.22 | 0.77 |
| Scully et al. [5] |  |  |  |  |  |  |
| PU | 0.19 | 0.24 | 2.01 | 0.80 | 2.36 | 0.78 |
| PD | 0.38 | 0.39 | 3.25 | 2.85 | 3.83 | 3.24 |
| Ding et al. [7] |  |  |  |  |  |  |
| PU | 0.34 | 0.56 | 3.40 | 3.16 | 4.58 | 3.12 |

Results are given as the test median and IQR of all participants.

TABLE III

Performance Comparison of Each Model Structure in Leave-One-Participant-Out Experiments

| Hand Mode | Correl Median | ation IQR | MAE Median | (%)IQR | RMSE Median | (%)IQR |
| --- | --- | --- | --- | --- | --- | --- |
| PD | 0.33 | 0.42 | 2.33 | 1.07 | 3.07 | 1.52 |
| Model 1 (Proposed) |  |  |  |  |  |  |
| PU | 0.46 | 0.36 | 1.97 | 0.80 | 2.32 | 0.87 |
| PD | 0.15 | 0.50 | 2.43 | 0.94 | 3.35 | 1.11 |
| Model 2 (Proposed) |  |  |  |  |  |  |
| PU | 0.33 | 0.39 | 2.08 | 0.73 | 2.41 | 0.71 |
| PD | 0.23 | 0.38 | 2.48 | 1.18 | 2.98 | 1.33 |
| Model 3 (Proposed) |  |  |  |  |  |  |
| PU | 0.27 | 0.31 | 2.02 | 1.03 | 2.54 | 1.28 |
| PD | 0.05 | 0.43 | 2.08 | 0.65 | 2.44 | 1.14 |
| Scully et al. [5] |  |  |  |  |  |  |
| PU | 0.01 | 0.54 | 2.08 | 0.60 | 2.43 | 1.20 |
| PD | 0.11 | 0.56 | 3.19 | 1.61 | 3.76 | 1.52 |
| Ding et al. [7] |  |  |  |  |  |  |
| PU | 0.26 | 0.42 | 2.43 | 1.22 | 2.85 | 1.51 |

Results are given as the test median and IQR of all participants.

TABLE IV

Numerical Results of the Ablation Studies for Model 1 (M1) in the Leave-One-Participant-Out Mode

<table><tr><td>Method</td><td></td><td>ρ</td><td>MAE(%)</td><td>RMSE(%)</td></tr><tr><td rowspan="2">Linear Ch. Comb. + Conv. layer for Feat. Extra.</td><td>Median</td><td>0.46</td><td>2.14</td><td>2.66</td></tr><tr><td>IQR</td><td>0.38</td><td>0.73</td><td>0.93</td></tr><tr><td rowspan="2">Nonlinear Ch. Comb. + Fully Connec. layer for Feat. Extra.</td><td>Median</td><td>0.41</td><td>2.29</td><td>2.66</td></tr><tr><td>IQR</td><td>0.39</td><td>0.63</td><td>0.70</td></tr><tr><td rowspan="2">Model 1 (Proposed): Nonlinear Ch. Comb. + Conv. layer for Feat. Extra.</td><td>Median</td><td>0.46</td><td>1.97</td><td>2.32</td></tr><tr><td>IQR</td><td>0.36</td><td>0.80</td><td>0.87</td></tr></table>

Comparisons among the Proposed (nonlinear) M1, Modified M1 with only linear channel combinations, and Modified M1 with fully connected dense layers instead of convolutional layers are listed. Ablation studies confirm that the nonlinear channel combinations and convolutional layers improve model performance.

TABLE V

Experimental Results of Proposed Methods on the Contact-Based Video $\mathrm { S p O } _ { 2 }$ Dataset from Nemcova et al. [19]

|  | MAE Training | (%)Test | RMSE Training | (%)Test |
| --- | --- | --- | --- | --- |
| Model 1 | 0.86 | 1.19 | 0.94 | 1.36 |
| Model 2 | 0.50 | 1.28 | 0.59 | 1.64 |
| Model 3 | 0.75 | 3.28 | 0.99 | 3.69 |
| Nemcova et al. [19] | 2.05 | 2.18 | 2.24 | 2.36 |

One SpO2 Estimate was output per recording and MAE and RMSE were calculated across all recordings. Models 1 and 2 outperform the method proposed by Nemcova et al., Model 3 was unable to generalize well to the test set.