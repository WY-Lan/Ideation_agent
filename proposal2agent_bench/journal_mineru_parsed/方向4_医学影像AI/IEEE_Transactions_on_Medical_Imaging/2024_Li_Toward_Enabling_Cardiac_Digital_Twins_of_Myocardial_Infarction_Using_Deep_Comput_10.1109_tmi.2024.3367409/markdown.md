# Toward Enabling Cardiac Digital Twins of Myocardial Infarction Using Deep Computational Models for Inverse Inference

Lei Li , Julia Camps, Zhinuo (Jenny) Wang , Marcel Beetz , Abhirup Banerjee , Member, IEEE, Blanca Rodriguez, and Vicente Grau

**Abstract— Cardiac digital twins (CDTs) have the potential to offer individualized evaluation of cardiac function in a non-invasive manner, making them a promising approach for personalized diagnosis and treatment planning of myocardial infarction (MI). The inference of accurate myocardial tissue properties is crucial in creating a reliable CDT of MI. In this work, we investigate the feasibility of inferring myocardial tissue properties from the electrocardiogram (ECG) within a CDT platform. The platform integrates multi-modal data, such as cardiac MRI and ECG, to enhance the accuracy and reliability of the inferred tissue properties. We perform a sensitivity analysis based on computer simulations, systematically exploring the effects of infarct location, size, degree of transmurality, and electrical activity alteration on the simulated QRS complex of ECG, to establish the limits of the approach. We subsequently present a novel deep computational model, comprising a dual-branch variational autoencoder and an inference model, to infer infarct location and distribution from the simulated QRS. The proposed model achieves mean Dice** **scores of 0.457** ± **0.317 and 0.302** ± **0.273 for the inference of left ventricle scars and border zone, respectively. The sensitivity analysis enhances our understanding of the complex relationship between infarct characteristics and electrophysiological features. The in silico experimental results show that the model can effectively capture the relationship for the inverse inference, with promising potential for clinical application in the future. The code is available at https://github.com/lileitech/MI\_inverse\_inference.**

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Manuscript received 23 December 2023; accepted 14 February 2024. Date of publication 19 February 2024; date of current version 1 July 2024. This work was supported in part by the CompBioMed 2 Centre of Excellence in Computational Biomedicine (European Commission Horizon 2020 Research and Innovation Programme) under Grant 823712 and in part by the U.K. Biobank Resource under Grant 40161. The work of Lei Li was supported in part by the Shanghai Jiao Tong University (SJTU) 2021 Outstanding Doctoral Graduate Development Scholarship. The work of Julia Camps was supported in part by an Engineering and Physical Sciences Research Council Doctoral Award and in by a Wellcome Trust Fellowship in Basic Biomedical Sciences under Grant 214290/Z/18/Z. The work of Zhinuo (Jenny) Wang and Blanca Rodriguez was supported by a Wellcome Trust Fellowship in Basic Biomedical Sciences under Grant 214290/Z/18/Z. The work of Marcel Beetz was supported by the Stiftung der Deutschen Wirtschaft (Foundation of German Business). The work of Abhirup Banerjee was supported in part by the Royal Society under Grant URF\R1\221314 and in part by the British Heart Foundation Project PG/20/21/35082. The work of Vicente Grau was supported by the British Heart Foundation Project PG/20/21/35082. (Corresponding author: Lei Li.)</span></small>

**Index Terms— Cardiac digital twins, cardiac MRI, electrophysiology, inverse problem, multi-modal integration.**

## I. INTRODUCTION

M <sup>YOCARDIAL</sup> infarction (MI) is a major cause ofmortality and disability worldwide [1]. Assessment of myocardial viability is essential in the diagnosis and treatment management for patients suffering from MI. In particular, the location and distribution of myocardial scars provide important information for patient diagnosis and treatment. Late gadolinium enhancement (LGE) magnetic resonance imaging (MRI) has been widely used to characterize myocardial scars [2]. However, the incorporation of LGE into MRI examination prolongs scan time and has potential side effects [3]. Recent studies have tried to delineate scars using non-enhanced MRI, with promising preliminary results [4], [5]. Alternatively, the electrocardiogram (ECG) can be used to reveal abnormalities related in electrophysiology post-MI [6]. For example, ST-segment elevation and T-wave inversion are commonly used indicators of cardiac remodeling associated with different stages of MI [7]. In contrast, QRS patterns have received less attention in the literature, though they also provide valuable information about the extent and location of myocardial damage in the post-MI [8]. It is still partially unclear how QRS abnormalities reflect MI characteristics, such as location, size, transmural extent, and cardiac electrical activity alterations. Therefore, it is highly desirable to investigate their relationships and thus better understand the diagnostic and prognostic value of QRS abnormalities for MI.

Cardiac “digital twin” (CDT) technology can create virtual models of the heart combining cardiac images, ECG, and other subject-specific information [9]. It allows clinicians to visualize and analyze the structure, function, and electrical activity of the heart in real-time, providing valuable insights into the underlying mechanisms of MI [10]. As Fig. 1 shows, CDT workflows usually involve two stages, namely anatomical and functional twinnings, which present various challenges [11]. The anatomical twinning stage involves the segmentation of cardiac images, reconstruction of the 3D geometry of the heart, and the identification and extraction of relevant anatomical structures. It is complicated by the variability in the cardiac anatomy across individuals, as well as by imaging artifacts and noise. At the functional twinning stage, the main challenge is to solve the inverse problem of electrocardiography, i.e. estimating cardiac activity from the measured ECG, which is inherently ill-posed, meaning that multiple solutions can lead to the same observed data. This is complicated by the limitations of ECG recordings, which are sparse, noisy, and subject to substantial uncertainties.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work involved human subjects or animals in its research. Approval of all ethical and experimental procedures and protocols was granted by the UK Biobank Access Committee.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Lei Li, Marcel Beetz, Abhirup Banerjee, and Vicente Grau are with the Department of Engineering Science, Institute of Biomedical Engineering, University of Oxford, OX3 7DQ Oxford, U.K. (e-mail: lei.li@eng.ox.ac.uk; marcel.beetz@mansfield.ox.ac.uk; abhirup.banerjee@cardiov.ox.ac.uk; vicente.grau@eng.ox.ac.uk).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Julia Camps, Zhinuo (Jenny) Wang, and Blanca Rodriguez are with the Department of Computer Science, University of Oxford, OX1 3QD Oxford, U.K. (e-mail: julia.camps@cs.ox.ac.uk; jenny.wang@cs.ox.ac.uk; blanca.rodriguez@cs.ox.ac.uk).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Digital Object Identifier 10.1109/TMI.2024.3367409</span></small>

![](images/page_1_image_2.jpg)

Fig. 1. The cardiac digital twin (CDT) generation workflow combining cine cardiac magnetic resonance images (MRIs) and electrocardiogram (ECG). Here, the anatomical twinning personalizes the geometrical model, while functional twinning personalizes the electrophysiological model. The anatomical and electrophysiological parameters include electrode positions, myocardial infarction (MI) distribution, ventricular muscle fiber orientation, Purkinje system, etc. Our goal is to solve the inverse problem for inferring the infarct location map (highlighted via the glow effect) from simulated QRS.

In this work, we develop a deep computational model for the inverse inference of post-MI with different properties, varying the infarct location, size, and transmural extent. We first conduct a sensitivity analysis to investigate the relationship between QRS abnormalities and infarct characteristics in post-MI. This analysis provides insights into how variations in QRS signals are associated with specific infarct properties, informing the subsequent inference process. We then propose an end-to-end inverse inference framework that leverages a multi-modal variational autoencoder (VAE) in conjunction with an inference model. The framework can efficiently combine the anatomical properties from cine MRI and electrophysiological information from simulated QRS. This study provides an integrated and personalized perspective that incorporates the features from multi-modal data to predict tissue properties of post-MI, enabling the construction of a CDT platform. To the best of our knowledge, this is the first deep learning based computational model that addresses the inverse inference of MI with diverse characteristics while incorporating a comprehensive sensitivity analysis. The main contributions of this work include:

• We develop a novel deep computational model for the inverse inference of infarct regions from simulated QRS and point cloud reconstructed from non-enhanced MRI. • We perform a comprehensive sensitivity analysis to investigate the relationship between QRS abnormalities and infarct characteristics in post-MI.

• We utilize a unified coordinate system to consistently represent the ventricles and infarct characteristics, thus mitigating the impact of inter-subject anatomical variations.

• We prove the feasibility of inferring myocardial tissue properties from multi-modal data to create a reliable CDT platform for personalize medicine.

## II. RELATED WORK

## A. Myocardial Infarction Detection From MRI or ECG

LGE MRI has been widely used to visualize LV scarring area, while T2-weighted MRI is employed to depict border zone [12]. However, automatic segmentation of LV scarring area/ border zone from MRI could be quite challenging, due to low image quality and the inherent variability in the appearance of pathological tissue. A few studies have attempted to address these challenges by combining multi-sequence MRI for scar and border zone segmentation [13], [14]. The majority have primarily focused on LV scar segmentation using conventional methods, such as thresholding [15], region growing [16], fuzzy clustering [17], continuous max-flow [18], and graph-cuts [19]. Recent advancements in deep learning have yielded promising results, offering more efficient and accurate models for LV scar segmentation from LGE MRI [20], [21]. Most work adopted a two-stage model by extracting myocardium as a prior and then performing a pathology segmentation [2]. Nevertheless, LGE MRI could be cost-prohibitive and potentially pose risks to certain patients. Therefore, several studies have explored employing contrast agent-free cine MRI for infarct segmentation via motion traction or LGE MRI synthesis [4], [5]. Instead of relying on imaging data for precise infarct area localization, an alternative approach is to use ECG to perform the preliminary coarse location classification of the infarct area [22], [23], [24]. Ghimire et al. [25] employed variational approximation to reconstruct transmural action potential from CT and 120-lead ECG and then extracted scarring area via thresholding the activation time. To the best of our knowledge, there has been no prior research that combines non-enhanced MRI data and ECG for the localization of MI with different characteristics.

## B. Integration of Cardiac Images With Non-Imaging Information

The fusion of information from multiple modalities, such as anatomical images, ECG signals, and clinical metadata, holds the potential to provide a more comprehensive understanding of the underlying cardiac electrical activity [26]. For instance, one can align CT and electroanatomical mapping (EAM) data via landmark-based registration for combining anatomical and electrical information to guide ablation procedures [27]. The fusion can be achieved simply based on a spatial registration, as EAM data inherently encodes spatial information about the electrical activity within the heart. However, the data representation of non-imaging data is normally different from imaging data, and thus introduces additional challenges for multi-modal data integration. To solve this, several studies have leveraged contrastive learning techniques to establish correspondences between imaging and non-imaging pairs within randomly sampled batches [28], [29]. It is important to note that these approaches assume a prerequisite alignment of input modalities, which may be invalid in some scenarios. Alternatively, one can construct the anatomical mesh from imaging data, followed by the mapping of non-imaging information to individual vertices of the mesh [30]. Recent advancements in multi-modal fusion methods fundamentally aim to integrate multi-modal data into a global feature space, allowing for a uniform representation of the integrated information [31], [32]. For instance, Li et al. [33] employed multi-model representation learning to combine anatomical images and ECG signals for the inference of ventricular activation properties. The integration of anatomical images and ECG signals in a unified feature space enables the inverse inference of critical parameters related to ventricular activation.

## C. Solving the Electrocardiography Inverse Problem

Estimation of electrical activity inside the heart from body surface potentials or ECG is known as an inverse problem of electrocardiography. To solve the inverse problem, state-of-the-art approaches can be coarsely separated into two kinds: deterministic and probabilistic methods [34]. Deterministic approaches in cardiac electrophysiology involve minimizing a cost function that quantifies the discrepancy between the observed data and the model predictions. For robust inverse, spatial and/ or temporal regularizations have been widely used [35], [36]. However, deterministic optimization provides single-point estimates of model parameters without considering measurement data uncertainty. Probabilistic methods rely on Bayesian inference theory and numerical techniques to generate posterior distributions for the model parameters [37], [38]. They can incorporate prior knowledge into the parameter estimation with uncertainty, which can be used to guide decision-making and assess the robustness of the results [25]. Nevertheless, conventional probabilistic methods are usually computationally expensive, as repeated numerical simulations are required to generate samples for the posterior distribution. Recently, deep learning based probabilistic methods have emerged as an alternative to conventional methods for modeling complex dynamics of cardiac electrical activity. They can leverage deep neural networks to approximate the posterior distribution of the model parameters or latent variables, providing faster and more accurate approximations. For example, Meister et al. [30] employed graph convolutional neural networks to estimate the depolarization patterns in the myocardium with scars. Bacoyannis et al. [39] reconstructed activation patterns of the myocardium with various local wall thicknesses, as thin walls indicate infarct regions. However, with regards to different post-MI scenarios, the inverse inference of electrophysiological heterogeneity in the infarct regions has not been fully investigated yet.

Given the ill-posed nature of the inverse problem, it is imperative conduct thorough and rigorous validation to ensure its clinical acceptance. The majority of the validation studies employed computer models for in silico evaluation [25], [40], [41] and/ or performed evaluation on the basis of torso-tank experiments with isolated animal hearts, such as rabbit [42], canine [43], [44], and swine [45], [46]. There are only few studies evaluated using in-vivo human subjects, which however usually employed non-simultaneous invasive recordings, such as electrograms [47] or bipolar voltages maps [25], [48].

## III. METHODOLOGY

## A. Anatomical Twinning: Mesh Reconstruction

At the anatomical twinning stage, we reconstruct a subject-specific 3D torso-biventricular tetrahedral mesh from multi-view cardiac MRIs [50], [51]. Specifically, for the biventricular reconstruction, we first use a deep learning based ventricle segmentation from long- and short-axis cardiac cine MRIs at the end-diastolic (ED) phase and thus obtain sparse 3D contours. We then perform a misalignment correction based on the intensity and contour information coupled with a statistical shape model, followed by a surface mesh reconstruction and volumetric tetrahedral mesh generation. We utilize a two-step automated framework for the torso reconstruction, and the locations of the ECG electrodes (I, II, V1-V6, LA, RA, LL, RL) are measured from the personalized 3D torso mesh. To ensure a symmetric, consistent, and intuitive biventricular representation across various geometries, we project the biventricular mesh into a consistent biventricular coordinates (Cobiveco) system [52]. The Cobiveco system is defined by (tm, ab, rt, tv), which correspond to transmural, apicobasal, rotational, and transventricular coordinates, respectively. The reader is referred to the anatomical twinning stage of Fig. 1 for the illustration of Cobiveco (tv is excluded there). We represent infarct areas in the myocardium as an ellipse with radii $r _ { t m } ,   r _ { a b }$ , and $r _ { r t }$ as follows,

$$
\frac { ( t m _ { i } - t m _ { 0 } ) ^ { 2 } } { { r _ { t m } } ^ { 2 } } + \frac { ( a b _ { i } - a b _ { 0 } ) ^ { 2 } } { { r _ { a b } } ^ { 2 } } + \frac { ( r t _ { i } - r t _ { 0 } ) ^ { 2 } } { { r _ { r t } } ^ { 2 } } \leq 1 ,\tag{1}
$$

where $( t m _ { 0 } , a b _ { 0 } , r t _ { 0 } )$ is the center coordinate of the scar region.

![](images/page_3_image_2.jpg)

Fig. 2. The seven infarct locations defined on the 17-segment American Heart Association (AHA) model. The selection of the seven locations is referring to [49]. Ext: extensive; Lim: limited.

![](images/page_3_image_4.jpg)

Fig. 3. Illustration of several post-MI scenarios, including different infarct locations, sizes, and transmural extents. Here, scars refer to the area of damaged or dead heart muscle tissue that has been replaced by non-functional fibrous tissue, while the border zone (BZ) is the area surrounding the scar tissue where there may be some remaining damaged heart muscle tissue that is not yet fully scarred.

We consider different post-MI scenarios, including seven locations, two transmural extents, two different sizes, and two different cardiac electrical activity alterations. As Fig. 2 shows, one can define the infarct areas consistently in the 17-segment American Heart Association (AHA) map [49], enabling the study of the effects of MI properties at a population level. Note that in this study, we only consider the scars in the left ventricle (LV), as the majority of clinically significant myocardial scars present there [53]. The LV region is defined in Cobiveco as $\textstyle t v   =   0 \lor ( t v   =   1 \land r t   >   \frac { 2 } { 3 } )$ to include the whole septum. For the comparison of different infarct sizes and cardiac electrical activity alterations, we only report on lateral MI as an illustrative case. We simulate infarct at seven different locations and one smaller size on lateral MI, each with two levels of transmural extent, and one scenario with a slower CV on transmural large lateral MI, resulting in a total of 17 post-MI scenarios for each subject. Figure 3 provides several examples of our experimental scenarios.

## B. Functional Twinning: Forward Electrophysiological Simulation

At the functional twinning stage, we simulate cardiac electrophysiology via an efficient orthotropic Eikonal model [38], which incorporates a human-based Purkinje system into the formulation of the activation times of root nodes (RNs), i.e., the sites of earliest activation. The simulation is performed on the Cobiveco mesh, solving,

$$
\begin{cases}\sqrt{\nabla^{T}t\mathcal{V}^{2}\nabla t}=1, \\t\left(\Gamma_{0}\right)=pk\left(\Gamma_{0}\right)-\min\left(pk\left(\Gamma_{0}\right)\right),\end{cases}\tag{2}
$$

where V are the orthogonal conduction velocities (CVs) of fibre, sheet (transmural), and sheet-normal directions, t is the time at which the activation wavefront reaches each point in the mesh, $\Gamma _ { 0 }$ is the set of RN locations, and $p k$ is a Purkinje-tree delay function from the His-bundle to every point. Therefore, the earliest activation time at the RNs is defined as their delay from the His-bundle through the Purkinje tree normalized by the earliest activation, such that the wavefront originates at t = 0 in one of the endocardial RNs. The QRS can be calculated from the activation time map (ATM) via a pseudo-ECG equation [54] for a 1D cable source with constant conductivity at a given electrode location $( x ^ { \prime } , y ^ { \prime } , z ^ { \prime } )$ as follows

$$
\phi _ { e } \left( x ^ { \prime } , y ^ { \prime } , z ^ { \prime } \right) = \frac { a ^ { 2 } \sigma _ { i } } { 4 \sigma _ { e } } \int - \nabla V _ { m } \cdot \left[ \nabla \frac { 1 } { r } \right]   d x   d y   d z\tag{3}
$$

where $V _ { m }$ is the transmembrane potential, $\nabla V _ { m }$ is its spatial gradient, r is the Euclidean distance from a given point (x, y, z) to the electrode location, a is a constant that depends on the fiber radius, and $\sigma _ { i }$ and $\sigma _ { e }$ are the intracellular and extracellular conductivities, respectively. The pseudo-ECG method can efficiently generate normalized ECG signals without significant loss of morphological information compared to the bidomain simulation [55].

In modeling the effects of scars on the QRS, it is essential to consider the electrophysiological properties of the infarct regions, such as the slower CVs [56], which can lead to changes in the timing and amplitude of the ECG waveform and thus manifest as changes in the QRS. Therefore, we vary the CVs of infarct and healthy myocardial areas during QRS simulation (see Sec. IV-A.1). As Fig. 4 shows, the ATM of MI patients presents slower electrical signal propagation compared to that of healthy ones, resulting in corresponding alteration in the simulated QRS morphology. The QRS signal was simulated for each MI scenario of each subject, establishing an ideal 1-to-1 relationship between the QRS signal and the MI scenario. However, note that in cases where the assigned MI regions of two or more MI scenarios for a single subject have no distinguishable effects or produce identical effects on the final simulated QRS signals, this ideal 1-to-1 relationship may become invalid.

## C. Functional Twinning: Inverse Inference of Post-MI Properties

Figure 5 provides an overview of the proposed deep computation model, consisting of a dual-branch VAE and an inference model. The VAE captures both anatomical and electrophysiological features, while the inference model uses the latent space representation to predict scar and border zone location. It offers a probabilistic framework that handles noise and uncertainty in ECG data, and the continuous latent space of VAE further provides an interpretable representation of MI properties, facilitating the inverse inference of MI [48]. Fig. 6 depicts the network architecture. One can see that the Encoder<sub>PC</sub> and EncoderQRS extract latent features from PC and QRS, separately. The latent space features of PC and QRS have been concatenated, to gain a unified anatomical and electrophysiological representations. To extract semantic features for the segmentation of scars/ BZ, the Encoder<sub>PC</sub> and Decoder<sub>inf</sub> are designed based on the architecture of PointNet++ [57]. The design of Decoder<sub>PC</sub> is inspired by the work of Beetz et al. [58]. We utilize bidirectional long short-term memory (LSTM) module [59] in the EncoderQRS to capture temporal dependencies and sequential patterns within the QRS, which is inherently time-series data.

![](images/page_4_image_2.jpg)

(a) Normal ATM vs. MI ATM with corresponding MI distribution

![](images/page_4_image_4.jpg)

Fig. 4. Illustration of regional alterations in ventricular activation when scars are present in the heart. Here, we employ the subject with transmural extensive anterior MI as an example, to compare its activation time map (ATM) and QRS with that of a corresponding healthy one. The arrows highlight the areas where ATM differs in MI and healthy cases.

![](images/page_4_image_6.jpg)

Fig. 5. Deep computational model for the inverse inference of MI based on a dual variational autoencoder (VAE). Note that the reconstructed point clouds (PCs) include both dense and sparse PCs and the simulated QRS includes 8 leads. For simplicity, the schematic of sparse PC is omitted, and only single lead is presented here.

For the geometry reconstruction, we reconstruct coarse and dense point clouds (PCs) to simultaneously learn global shape and local anatomy of the ventricles [58], [60]. Therefore, the PC reconstruction loss function is defined as follows,

$$
\mathcal { L } _ { \mathrm { P C } } ^ { \mathrm { r e c } } = \sum _ { i = 1 } ^ { K } \left( \mathcal { L } _ { i , c o a r s e } ^ { \mathrm { c h a m f e r } } + \alpha \mathcal { L } _ { i , d e n s e } ^ { \mathrm { c h a m f e r } } \right) ,\tag{4}
$$

where K is the number of classes, α is the weight term between the two PCs, and $\mathcal { L } ^ { \mathrm { c h a m f e r } }$ is the chamfer distance between the input and reconstructed PCs. To improve the fidelity and resemblance of the reconstructed QRS to the ˆ original QRS, we minimize their mean-squared error (MSE) and dynamic time warping (DTW) distance [38],

$$
\mathcal { L } _ { \mathrm { Q R S } } ^ { \mathrm { r e c } } = \mathcal { L } _ { \mathrm { M S E } } ( \mathrm { Q R S } , \mathrm { Q \hat { R } S } ) + \mathcal { L } _ { \mathrm { D T W } } ( \mathrm { Q R S } , \mathrm { Q \hat { R } S } ) .\tag{5}
$$

Finally, the loss function for training the dual-branch VAE is calculated as,

$$
\mathcal { L } _ { \mathrm { V A E } } = \lambda _ { \mathrm { P C } } \mathcal { L } _ { \mathrm { P C } } ^ { \mathrm { r e c } } + \lambda _ { \mathrm { Q R S } } \mathcal { L } _ { \mathrm { Q R S } } ^ { \mathrm { r e c } } + \lambda _ { \mathrm { K L } } \mathcal { L } ^ { \mathrm { K L } } ,\tag{6}
$$

where $\lambda _ { \mathrm { P C } } , \lambda _ { \mathrm { Q R S } } ,$ , and $\lambda _ { \mathrm { K L } }$ are balancing parameters, and $\mathcal { L } ^ { \mathrm { K L } }$ is the Kullback-Leibler (KL) divergence loss to mitigate the distance between the prior and posterior distributions of the latent space. Here, the posterior distribution is presumed to follow a standard normal distribution, denoted as $\mathcal { N } ( 0 , 1 )$

For the inference, we predict the infarct location based on the low-dimensional features learned from the VAE. To alleviate the class-imbalance issue existed in the MI segmentation, we combine the cross-entropy (CE) loss and Dice loss,

$$
\mathcal { L } _ { \mathrm { s e g } } = \mathcal { L } _ { \mathrm { C E } } + \lambda _ { \mathrm { D i c e } } \mathcal { L } _ { \mathrm { D i c e } } ,\tag{7}
$$

where $\lambda _ { \mathrm { D i c e } }$ is a balancing parameter. For realistic infarct shape, we further introduce a compactness loss,

$$
\mathcal { L } _ { \mathrm { c o m p a c t } } = \frac { 1 } { N ^ { p r e } } \sum _ { i = 1 } ^ { N ^ { p r e } } \frac { d _ { i } ^ { p r e } + d _ { i } ^ { g d } } { d _ { \operatorname* { m a x } } ^ { g d } } ,\tag{8}
$$

where $N ^ { p r e }$ is the total number of predicted MI points, $d _ { i } ^ { p r e }$ and $d _ { i } ^ { g d }$ are the Euclidean distances from each predicted MI point i to the center of predicted and ground truth MI, respectively, and $d _ { \mathrm { m a x } } ^ { g d }$ is the maximum Euclidean distance from ground truth MI points to their center. We introduce two further constraints, to control infarct size and prevent scar from appearing in the right ventricle (RV) via,

$$
\mathcal { L } _ { \mathrm { s i z e } } = \frac { N ^ { p r e } - N ^ { g d } } { N ^ { g d } } ,\tag{9}
$$

$$
\mathcal { L } _ { \mathrm { s p a } } = \frac { N _ { R V } ^ { p r e } } { N ^ { p r e } } ,\tag{10}
$$

![](images/page_5_image_2.jpg)

Fig. 6. The network architecture of the proposed deep computational model. Here, n is the number of nodes of input $\mathrm{PC}(n = 4096)$ , which includes three point coordinates $( d   =   3 )$ and four Cobiveco coordinates $( c = 4 ) ;$ s is the number of categories of nodes which could be healthy, scar, and BZ $( s = { \dot { 3 } } ) ;$ ncoarse and $n _ { \mathsf { d e n s e } }$ are the numbers of nodes in the coarse and dense output PCs, respectively $( n _ { \mathsf { c o a r s e } } = 1 0 2 4 ,   n _ { \mathsf { d e n s e } } \stackrel { \cdot } { = } 4 0 9 6 ) ;   N _ { \mathsf { l e a d } }$ and lQRS refer the number of QRS leads and the unified length of QRS signals, respectively $( N _ { l e a d } = 8 , I _ { Q R S } = 5 1 2 )$ . The latent space features of PC and QRS data have been concatenated and fed to the three decoders.

where $N ^ { g d }$ is the total number of ground truth infarct points, while $N _ { R V } ^ { p r e }$ is the number of predicted infarct points located in the RV, excluding the septum boundary. Hence, the final inference loss is defined as,

$$
\begin{aligned}\mathcal{L}_{ inf } &= \lambda_{ VAE } \mathcal{L}_{ VAE } + \mathcal{L}_{seg } + \lambda_{ compact } \mathcal{L}_{ compact } \\&\quad + \lambda_{ size } \mathcal{L}_{ size } + \lambda_{ span } \mathcal{L}_{ span },\end{aligned}\tag{11}
$$

where λ<sub>compact</sub>, $\lambda _ { \mathrm { s i z e } }$ and $\lambda _ { \mathrm { s p a } }$ are balancing parameters.

## IV. EXPERIMENTS AND RESULTS

## A. Materials

1) Dataset and Simulation Setup: We collected 49 subjects with paired 12-lead ECGs and multi-view cardiac MRIs from the UK Biobank study, under application number 40161 [61]. Each subject has a set of 17 simulated post-MI scenarios for sensitivity analysis. However, for the MI inference, only 16 scenarios were considered, as the scenario involving slower CV was excluded, resulting in a total of 784 experimental data (49 subjects × 16 scenarios). The dataset was randomly divided into 34 training subjects, 5 validation subjects, and 10 test subjects. The biventricular tetrahedral mesh for each subject was converted into PCs and then resampled into coarse and dense versions with 1,024 and 4,096 nodes, respectively.

Using simulated data allows for controlled exploration of the relationship between QRS abnormalities and MI characteristics and provides a known ground truth for inference evaluation, which is challenging with real data. During the electrophysiology simulations, a fixed set of RN locations and CV values were utilized. Specifically, the RNs were placed at seven specific homologous locations based on Cobiveco – four in the LV and three in the RV. In the LV, they were situated in the mid-septum, basal-anterior paraseptal, and two mid-posterior locations, while in the RV, they were located in the mid-septum and two free wall regions [62]. The RN configuration was consistent in healthy and MI subjects across different subjects. Two sizes of lateral MI were achieved by halving $r _ { a b }$ and $r _ { r t }$ values for the small lateral MI compared to the large one. Two transmural extents were set by varying $r _ { t m } ,$ which was set as 3 and 0.5 for transmural and subendocardial scars, respectively. For baseline QRS simulation, the CV values for different directions were set as follows: 65 cm/s along the fiber direction, 48 cm/s along the sheet direction, 51 cm/s along the sheet-normal direction, and 100 cm/s and 150 cm/s for the sparse and dense endocardial directions, respectively [63]. These values were consistent with reported velocities for healthy human myocardium in previous studies [64], [65]. In the simulation of QRS for MI, the CVs in the areas of myocardial scarring and BZ were set to 10% and 50% (another slower CV configuration: 5% and 25%) of the respective values observed in healthy myocardium.

2) Evaluation: For evaluation, we compared the predicted MI distribution of our proposed automatic method with the gold standard. The ground truth of infarct regions for each scenario of each subject was obtained during simulation phase, as we explained in Sec. III-B. To evaluate the segmentation accuracy, we calculated the Dice score, precision, and recall of the MI prediction, calculated on the PCs. Furthermore, we propose a novel evaluation metric called the AHA-locscore, to assess the accuracy of MI localization using the 17-segment AHA map,

$$
\mathrm { A H A - l o c - s c o r e } = \beta _ { \mathrm { c - i d } } \delta _ { \mathrm { c - p r e , c - g d } } + \beta _ { \mathrm { i d } } \mathrm { I o U } _ { i d } + \beta _ { \mathrm { c - d } } ( 1 - \mathrm { d } _ { \mathrm { c } } ) ,\tag{12}
$$

where $\delta _ { \mathrm { c - p r e ,   c - g d } }$ indicates whether the AHA index of predicted infarct center is matched with that of ground truth, $\mathrm { I o U } _ { i d s }$ calculates the intersection over union (IoU) score of the AHA indices appeared in the predicted and ground truth MI regions, and $\mathrm { d _ { c } }$ refers to the normalized distance between predicted and ground truth infarct centers. The weights $\beta _ { \mathrm { c - i d } } , \; \beta _ { \mathrm { i d s } }$ , and $\beta _ { c - i }$ have values of 0.5, 0.2, and 0.3, respectively.

3) Implementation: The framework was implemented in PyTorch, running on a computer with 3.50 GHz Intel(R) Xeon(R) E-2146G CPU and an NVIDIA GeForce RTX 3060. We use the Adam optimizer to update the network parameters (weight decay = 1e-3). The batch size is 4, and the initial learning rate is set to 1e-4 with a stepped decay rate of 0.5 every 6800 iterations. The balancing parameters in Sec. III-C are set as follows: $\alpha = 5 , \lambda _ { \mathrm { K L } } = 0 . 0 1 , \lambda _ { \mathrm { c o m p a c t } } = 1$ $\lambda _ { \mathrm { s i z e } } = 1 , \lambda _ { \mathrm { s p a } } = 1$ , and $\lambda _ { \mathrm { V A E } } ~ = ~ 1$ . The selection of architecture parameters was based on the property of dataset or referring previous studies or determined empirically. For instance, the numbers of nodes in the coarse and dense output PCs $n _ { \mathrm { c o a r s e } }$ and $n _ { \mathrm { d e n s e } }$ were set to 1024 and 4096, respectively, referring to Beetz et al. [66]. The unified length of QRS signals $l _ { Q R S }$ was set to 512, as this was the largest length of simulated QRS signals. The simulation of one QRS of MI spent about 5 min. The training of the model took about 10 hours (300 epochs in total), while the inference of the networks required about 9 s to process one test case.

<table><tr><td rowspan=32 colspan=3>InferolateraltransmuInferolateralsubendoInferiortransmuInferiorsubendoLateral smalltransmuLateral smallsubendoLateral largetransmuLateral largesubendoLim anteriortransmuLim anteriorsubendoExt anteriortransmuExt anteriorsubendoApicaltransmuApicalsubendoSeptaltransmuSeptalsubendo</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=3>13.2 12.7 13.1 12.4 12.4 12.61</td><td></td><td></td><td></td><td></td></tr><tr><td colspan=3>3.7 14.2</td><td rowspan=30>2DTW</td></tr><tr><td rowspan=2 colspan=3>1.8 1.5 1.7 1.3 1.3 1.4 2</td><td></td><td></td><td></td></tr><tr><td colspan=3>.1 2.3</td></tr><tr><td rowspan=2 colspan=3>1.3 1.2 1.2 1.2 1.1 1.2</td><td></td><td></td><td></td></tr><tr><td colspan=3>1.2 1.4</td></tr><tr><td rowspan=2 colspan=3>0.1 0.1 0.1 0.1 0.1 0.1 0</td><td></td><td></td><td></td></tr><tr><td colspan=3>.1 0.1</td></tr><tr><td rowspan=2 colspan=3>1.4 1.3 1.3 1.3 1.3 1.3</td><td></td><td></td></tr><tr><td colspan=2>1.5 1.5</td></tr><tr><td rowspan=2 colspan=3>0.0 0.0 0.0 0.0 0.0 0.0</td><td></td><td></td></tr><tr><td colspan=2>0.0 0.0</td></tr><tr><td rowspan=2 colspan=3>1.9 1.8 1.9 1.7 1.7 1.8 2</td><td></td><td></td></tr><tr><td colspan=2>.0 2.1</td></tr><tr><td rowspan=2 colspan=3>1.0 0.9 0.9 0.9 0.9 0.9 1</td><td></td><td></td></tr><tr><td colspan=2>.0 1.1</td></tr><tr><td rowspan=2 colspan=3>0.4 0.2 0.2 0.2 0.2 0.2</td><td></td><td></td></tr><tr><td colspan=2>0.3 0.3</td></tr><tr><td rowspan=2 colspan=3>0.4 0.2 0.20.10.1 0.1 0</td><td></td><td></td></tr><tr><td colspan=2>.2 0.3</td></tr><tr><td rowspan=2 colspan=3>3.2 3.1 3.2 3.2 3.3 3.5</td><td></td><td></td></tr><tr><td></td><td>3.5 3.3</td></tr><tr><td rowspan=2 colspan=3>1.7 1.6 1.9 1.91.9 2.0 2</td><td></td><td></td></tr><tr><td></td><td>.1 1.8</td></tr><tr><td rowspan=2 colspan=3>5.8 5.9 5.8 5.5 5.7 5.9</td><td></td></tr><tr><td>6.36.3</td></tr><tr><td rowspan=2 colspan=3>1.9 2.1 2.0 1.9 2.0 2.2</td><td></td></tr><tr><td>2.4 2.2</td></tr><tr><td colspan=4>0.2 0.2 0.2 0.3 0.4 0.4 0.3 0.2</td></tr><tr><td colspan=4>0.3 0.2 0.4 0.4 0.4 0.4 0.3 0.3</td></tr><tr><td colspan=4>I  IIV1 V2 V3V4 V5V6</td></tr></table>

(a)

![](images/page_6_chart_4.jpg)

(b)

Fig. 7. Comparison of QRS dissimilarity using dynamic time warping (DTW) among different MI scenarios and baseline. Note that here we excluded the scenario with slower conduction velocity configuration. (a) QRS dissimilarity of each MI scenario to the baseline in each lead; (b) Maximum and average QRS dissimilarity (DTW<sup>max</sup> and DTW<sup>avg</sup>) between each MI scenario of all leads. transmu: tranmural; subendo: subendocardial.

## B. Sensitivity Analysis of QRS for Different Post-MI Characteristics

We performed a sensitivity analysis in which we studied the effects of different infarct configurations in the QRS complex. The aim was to find out which locations and sizes had a significant effect on QRS, and thus to establish the feasibility of the inverse inference task. To quantify discrepancy between QRS shapes, we employed a global measure, DTW, which compared signals of different lengths with an additional penalty for the difference in QRS duration between the two signals [38]. Furthermore, we introduced four QRS abnormalities reported in literature, i.e., QRS duration prolongation [67], pathological Q-waves [68], poor R wave progression (PRWP) [69], and fragmented QRS (fQRS) [70].

1) Sensitivity Analysis: Global QRS Measure: To assess the impact of QRS on the 17 different MI scenarios, we measured the dissimilarity between each of these and the baseline, as well as the dissimilarity between them. As Fig. 7 shows, the QRS complex showed morphological alterations in most post-MI scenarios when compared to the normal QRS complex $( \mathbf { D T W } ~ > ~ 0 )$ . Particularly, inferolateral, extensive anterior, and apical transmural MI presented more evident alterations compared to others. One can see a significant decrease in QRS morphology alteration in small lateral MI when compared to that of large lateral MI, especially for subendocardial one. The degree of transmurality presented a noticeable impact on the QRS morphology at all infarct locations (except for limited anterior), namely transmural scars generally caused more prominent changes in QRS morphology compared to subendocardial scars. Although the QRS dissimilarities between transmural and subendocardial septal scars were relatively small $\mathrm { ( D T W ^ { m a x }   =   0 . 2 }$ and $\mathrm { D T W ^ { a v g } \: = \: } 0 . 3 )$ , differences in QRS morphology can still be observed, as shown in Fig. 8. Despite the influence of transmurality on QRS morphology, the differences in QRS between various infarct locations seemed to be more pronounced than those caused by the extent of transmurality. This implies that the QRS has greater sensitivity in localizing MI rather than predicting its transmural extent. The primary QRS morphological difference observed with varying degrees of CV reduction was the QRS duration: 99.5 ms vs. 113.8 ms on transmural large lateral MI. However, our initial tests presented unexpected QRS simulation results when we significantly reduced the CVs in the MI regions. This suggests that the personalized CV configuration of infarct areas during simulation requires further investigation in the future. Most infarct locations were represented on the QRS by leads I, V5, and V6, whereas septal MI was represented by leads V1-V4 and V3-V4 for subendocardial and transmural ones, respectively. Generally, larger scars tend to result in QRS changes appearing in more leads. This result is in agreement with those reported in clinical practice [49].

![](images/page_6_chart_11.jpg)

Fig. 8. Comparison of QRS morphology between MI scenarios with different transmural extents and locations, along with poor R wave progression (highlighted with red dashed lines).

2) Sensitivity Analysis: Local QRS Measure: The changes in QRS morphology for the 17 MI scenarios were reflected in multiple ways. Here, we introduced several QRS criteria and compared the contribution of each of these for infarct detection. We found that apical and inferolateral MI tended to present prolongation of the QRS duration: 124.1 ms and 107.7 ms (apical and inferolateral MI) vs. 90.4 ms (normal). PRWP mainly occurred in extensive anterior, septal, and apical MI, similar as reported in the literature [69] and [71]. Specifically, the R wave amplitude in the septal MI was sometimes flattened, while the R wave of V6 tended to be larger than that of V5 in the apical MI, as Fig. 8 shows. The prevalence of fQRS was more common in the inferior lead (lead II) compared with the anterior leads (leads V3 and V4) and the lateral leads (leads V5 and V6), similar to the results reported in Liu et al. [72]. The presence of fQRS in lead II and leads V3-V4 indicated inferolateral and extensive anterior MI, respectively. In contrast, pathological Q wave failed to classify MI from healthy subjects in our simulation system.

## C. Inference Accuracy of Post-MI Properties

Table I presents the quantitative results of the proposed method, and Fig. 10 (a) provides the boxplots of Dice score. The proposed method obtained the best segmentation and localization performance on the transmural extensive anterior MI $\mathrm{(Dice=0.934 \pm 0.028, AHA-loc-score=0.987 \pm 0.007)}$ Even for the scenarios where there were not notable QRS morphology changes, such as MI in the septum and limited anterior areas, the model still can localize the corresponding infarct $\mathrm { ( D T W ^ { m a x } = 0 . 4 , }$ AHA-loc-score ≈ 0.7). Nevertheless, the model showed difficulties in detecting lateral (especially for the subendocardial and small size ones, with Dice score of $0 . 0 9 7   \pm   0 . 1 1 2 )$ and inferior MI with Dice scores of $0 . 2 2 8   \pm   0 . 2 5 2$ and $0 . 1 7 3   \pm   0 . 2 8 8$ for subendocardial and transmural one, respectively. In general, the segmentation of the transmural MI tended to be more accurate than that of the subendocardial MI $( \mathrm { D i c e } \mathrm { : ~ } 0 . 5 1 8 \pm 0 . 3 4 7 \mathrm { ~ v s . ~ } 0 . 3 9 6 \pm 0 . 2 7 1 )$ This observation aligned with expectations, since transmural MI often exhibit more pronounced and distinct QRS abnormalities compared to subendocardial MI, as proved in previous sensitivity analysis. As a result, our model can leverage these noticeable differences to identify and segment the affected region accurately. Nevertheless, their ability to precisely determine the location of the infarction within the myocardium did not vary significantly (AHA-loc score: $0 . 6 1 0 \pm 0 . 3 4 3$ vs. 0.659±0.339). This can be attributed to the fact that the localization of MI is not solely dependent on the depth or extent of the infarct. Furthermore, the accuracy of predicting scars was generally higher than that of predicting border zones (BZs). This could be because the complex nature of BZs, where the myocardial tissue undergoes a transition from healthy to scarred, introduces additional variability and ambiguity in the QRS signals, leading to a lower prediction accuracy for BZs. The performance in terms of Dice coefficient, precision, recall and AHA-loc-score was generally consistent. However, in specific cases like apical, limited anterior, and inferolateral transmural MI, precision may exhibit a slight superiority over the Dice. Apical MI obtained the highest AHA-loc-score, indicating its accurate and reliable localization. This could be attributed to the uniqueness of the apical location, allowing for a more precise and unambiguous localization of MI due to the absence of significant interference from neighboring structures.

Figure 9 provides 3D results of a representative test subject on different scenarios. One can observe that the 3D visualization agrees well with the quantitative analysis result. There were outliers appearing in the inferior area for lateral MI detection and vice versa, which suggests that the model had difficulty distinguishing between the lateral and inferior MI areas based on their QRS. Furthermore, even though extensive anterior and inferolateral MI both covered large areas, the detection of inferolateral MI tended to be more difficult compared to that of extensive anterior MI.

## D. Ablation Study

Accurate MI inference goes beyond merely identifying the location of the infarction, but also requires a comprehensive assessment of the extent of infarct tissue. Therefore, we introduced additional constrains, namely localization constrains $( \mathcal { L } _ { \mathrm { s p a } }$ and $\mathcal { L } _ { \mathrm { c o m p } } )$ and an extent constrain $( \mathcal { L } _ { \mathrm { s i z e } } )$ . To evaluate their effectiveness, we conducted an ablation study by selectively removing them from the proposed framework, as presented in Fig. 10. One can see that in most scenarios the proposed method obtained the best performance compared to others. For example, without localization constrains, the model presented worse performance in identifying septal MI. Note that septal MI normally presents complexity for detection, due to its unique position and overlapping ECG effects from neighboring regions, such as the anterior and inferior walls [25], [48]. We observed that the absence of $\mathcal { L } _ { \mathrm { c o m p } }$ led to improved Dice in cases of inferolateral and subendocardial limited anterior MI and decreased Dice in cases of extensive anterior MI. Nevertheless, reduction in outliers observed in the visualization results suggests that $\mathcal { L } _ { \mathrm { c o m p } }$ effectively minimizes the occurrence of outliers, leading to more reliable and accurate predictions. The extent constraint was also crucial, particularly in distinguishing between subendocardial and transmural MI that present different sizes in the same anatomical position.

TABLE I

SUMMARY OF THE QUANTITATIVE EVALUATION RESULTS OF OUR PROPOSED METHOD. HERE, WE ONLY PRESENT THE AHA-LOC-SCORE OF SCARS

<table><tr><td rowspan="2"></td><td rowspan="2">Scenario</td><td colspan="3">Scar</td><td colspan="3">Boder zone</td><td rowspan="2">AHA-loc-score</td></tr><tr><td>Dice</td><td>Precision</td><td>Recall</td><td>Dice</td><td>Precision</td><td>Recall</td></tr><tr><td></td><td>Septal</td><td> $\overline { { 0 . 3 4 9 \pm 0 . 1 9 8 } }$ </td><td> $\overline { { 0 . 3 8 4 \pm 0 . 3 1 1 } }$ </td><td> $\overline { { \mathrm { ~ 0 . 5 1 7 } \pm 0 . 3 2 7 } }$ </td><td> $\overline { { 0 . 2 4 6 \pm 0 . 2 0 0 } }$ </td><td> $\overline { { 0 . 2 3 6 \pm 0 . 2 3 7 } }$ </td><td> $\overline { { 0 . 3 4 0 \pm 0 . 2 8 2 } }$ </td><td> $\overline { { 0 . 6 8 7 \pm 0 . 3 4 7 } }$ </td></tr><tr><td></td><td>Apical</td><td> $0 . 5 6 4 \pm 0 . 0 7 0$ </td><td> $0 . 4 9 0 \pm 0 . 1 5 4$ </td><td> $0 . 7 9 5 \pm 0 . 2 0 1$ </td><td> $0 . 3 3 6 \pm 0 . 0 6 4$ </td><td> $0 . 3 1 1 \pm 0 . 1 3 4$ </td><td> $0 . 4 9 7 \pm 0 . 1 7 7$ </td><td> $0 . 9 1 5 \pm 0 . 1 9 0$ </td></tr><tr><td></td><td>Ext anterior</td><td> $0 . 7 0 2 \pm 0 . 0 3 9$ </td><td> $0 . 7 0 7 \pm 0 . 1 3 5$ </td><td> $0 . 7 4 5 \pm 0 . 1 2 5$ </td><td> $0 . 3 7 0 \pm 0 . 1 0 5$ </td><td> $0 . 3 9 1 \pm 0 . 1 0 2$ </td><td> $0 . 3 8 9 \pm 0 . 1 2 9$ </td><td> $0 . 7 2 1 \pm 0 . 2 6 4$ </td></tr><tr><td></td><td>Lim anterior</td><td> $0 . 4 7 6 \pm 0 . 2 4 1$ </td><td> $0 . 4 6 4 \pm 0 . 2 0 1$ </td><td> $0 . 5 8 4 \pm 0 . 3 4 9$ </td><td> $0 . 2 8 4 \pm 0 . 1 2 2$ </td><td> $0 . 2 6 6 \pm 0 . 1 5 7$ </td><td> $0 . 2 7 2 \pm 0 . 1 7 3$ </td><td> $0 . 6 9 1 \pm 0 . 3 2 8$ </td></tr><tr><td></td><td>Lateral large</td><td> $0 . 2 2 2 \pm 0 . 2 1 9$ </td><td> $0 . 2 0 0 \pm 0 . 1 4 9$ </td><td> $0 . 3 2 3 \pm 0 . 3 7 0$ </td><td> $0 . 1 3 7 \pm 0 . 1 3 8$ </td><td> $0 . 1 4 7 \pm 0 . 1 5 9$ </td><td> $0 . 2 0 6 \pm 0 . 2 6 5$ </td><td> $0 . 4 5 2 \pm 0 . 2 8 8$ </td></tr><tr><td>SlSubaadal</td><td>Lateral small</td><td> $0 . 0 9 7 \pm 0 . 1 1 2$ </td><td> $0 . 0 6 7 \pm 0 . 0 8 7$ </td><td> $0 . 3 8 8 \pm 0 . 4 5 2$ </td><td> $0 . 0 0 0 \pm 0 . 0 0 0$ </td><td> $0 . 0 0 0 \pm 0 . 0 0 0$ </td><td> $0 . 0 0 0 \pm 0 . 0 0 0$ </td><td> $0 . 3 8 4 \pm 0 . 2 8 6$ </td></tr><tr><td></td><td>Inferior</td><td> $0 . 2 2 8 \pm 0 . 2 5 2$ </td><td> $0 . 2 3 3 \pm 0 . 3 0 1$ </td><td> $0 . 2 9 5 \pm 0 . 3 2 3$ </td><td> $0 . 1 0 0 \pm 0 . 1 4 4$ </td><td> $0 . 1 3 0 \pm 0 . 2 1 2$ </td><td> $0 . 1 2 0 \pm 0 . 1 5 9$ </td><td> $0 . 4 8 0 \pm 0 . 3 6 1$ </td></tr><tr><td rowspan="4"></td><td>Inferolateral</td><td> $0 . 5 2 7 \pm 0 . 2 5 6$ </td><td> $0 . 5 3 9 \pm 0 . 2 8 3$ </td><td> $0 . 6 0 2 \pm 0 . 3 3 0$ </td><td> $0 . 3 2 1 \pm 0 . 1 5 8$ </td><td> $0 . 3 4 6 \pm 0 . 1 8 4$ </td><td> $0 . 3 7 0 \pm 0 . 1 9 6$ </td><td> $0 . 5 5 0 \pm 0 . 3 1 6$ </td></tr><tr><td>Average</td><td> $\overline { { 0 . 3 9 6 \pm 0 . 2 7 1 } }$ </td><td> $\overline { { [ 0 . 3 8 6 \pm 0 . 2 9 2 ] } }$ </td><td> $\overline { { [ 0 . 5 3 1 \pm 0 . 3 6 8 ] } }$ </td><td> $\overline { { 0 . 2 2 0 \pm 0 . 1 7 8 } }$ </td><td> $\overline { { [ 0 . 2 2 8 \pm 0 . 2 0 3 } }$ </td><td> $\overline { { [ 0 . 2 7 4 \pm 0 . 2 4 3 } ] }$ </td><td> $\overline { { 0 . 6 1 0 \pm 0 . 3 4 3 } }$ </td></tr><tr><td>Septal</td><td> $\overline { { [ 0 . 7 3 9 \pm 0 . 2 1 7 } ] }$ </td><td> $\boxed { 0 . 8 1 4 \pm 0 . 1 9 5 }$ </td><td> $\boxed { 0 . 6 9 5 \pm 0 . 1 9 5 }$ </td><td> $\overline { { \phantom { \frac { 1 } { 1 } } } } 0 . 6 9 8 \pm 0 . 2 4 1$ </td><td> $\overline { { [ 0 . 6 2 8 \pm 0 . 2 4 4 } ] }$ </td><td> $\overline { { \phantom { \frac { 1 } { 1 } } } } 0 . 6 2 8 \pm 0 . 2 4 4$ </td><td> $\boxed { 0 . 6 8 0 \pm 0 . 2 8 1 \quad }$ </td></tr><tr><td>Apical</td><td> $0 . 7 7 9 \pm 0 . 1 8 6$ </td><td> $0 . 9 5 0 \pm 0 . 0 4 6$ </td><td> $0 . 7 0 3 \pm 0 . 2 2 1$ </td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="7">Tl raial</td><td></td><td></td><td></td><td></td><td> $0 . 6 9 9 \pm 0 . 1 4 0$ </td><td> $0 . 7 9 6 \pm 0 . 0 7 7$ </td><td> $0 . 6 4 9 \pm 0 . 1 8 7$ </td><td> $0 . 9 2 1 \pm 0 . 1 7 9$ </td></tr><tr><td>Ext anterior Lim anterior</td><td> $0 . 9 3 4 \pm 0 . 0 2 8$ </td><td> $0 . 9 6 7 \pm 0 . 0 2 0$ </td><td> $0 . 9 0 8 \pm 0 . 0 5 7$ </td><td> $0 . 7 8 5 \pm 0 . 0 4 3$ </td><td> $0 . 7 6 1 \pm 0 . 0 4 1$ </td><td> $0 . 8 1 5 \pm 0 . 0 6 1$ </td><td> $0 . 9 8 7 \pm 0 . 0 0 7$ </td></tr><tr><td></td><td> $0 . 4 5 0 \pm 0 . 2 8 0$ </td><td> $0 . 6 9 6 \pm 0 . 4 1 2$ </td><td> $0 . 3 9 2 \pm 0 . 2 7 4$ </td><td> $0 . 2 4 2 \pm 0 . 1 6 2$ </td><td> $0 . 4 3 0 \pm 0 . 2 5 9$ </td><td> $0 . 1 9 3 \pm 0 . 1 3 7$ </td><td> $0 . 7 1 1 \pm 0 . 3 3 3$ </td></tr><tr><td>Lateral large</td><td> $0 . 2 1 1 \pm 0 . 2 2 0$   $0 . 3 1 1 \pm 0 . 2 4 4$ </td><td> $0 . 3 9 7 \pm 0 . 3 8 1$ </td><td> $0 . 1 6 8 \pm 0 . 1 8 5$ </td><td> $0 . 1 3 2 \pm 0 . 1 2 9$ </td><td> $0 . 4 3 7 \pm 0 . 3 4 0$ </td><td> $0 . 0 9 1 \pm 0 . 1 0 7$ </td><td> $0 . 4 0 3 \pm 0 . 2 4 7$ </td></tr><tr><td>Lateral small</td><td> $0 . 1 7 3 \pm 0 . 2 8 8$ </td><td> $0 . 3 6 3 \pm 0 . 2 8 9$ </td><td> $0 . 3 7 2 \pm 0 . 3 5 3$ </td><td> $0 . 0 1 1 \pm 0 . 0 3 2$ </td><td> $0 . 0 2 5 \pm 0 . 0 7 5$ </td><td> $0 . 0 1 0 \pm 0 . 0 2 9$ </td><td> $0 . 6 0 9 \pm 0 . 3 2 8$ </td></tr><tr><td>Inferior Inferolateral</td><td> $0 . 5 4 3 \pm 0 . 2 4 5$ </td><td> $0 . 1 6 2 \pm 0 . 2 6 3$  0.874 ± 0.247</td><td> $0 . 1 9 5 \pm 0 . 3 3 2$   $0 . 4 3 7 \pm 0 . 2 7 5$ </td><td> $0 . 1 0 6 \pm 0 . 1 9 3$ </td><td> $0 . 1 4 9 \pm 0 . 2 7 1$ </td><td> $0 . 1 1 1 \pm 0 . 2 0 7$   $0 . 3 7 4 \pm 0 . 2 3 4$ </td><td> $0 . 2 7 0 \pm 0 . 2 2 7$ </td></tr><tr><td>Average</td><td></td><td> $\overline { { 0 . 6 5 3 \pm 0 . 3 9 1 } }$ </td><td></td><td> $0 . 4 5 2 \pm 0 . 1 8 8$ </td><td> $0 . 6 8 9 \pm 0 . 1 8 2$ </td><td></td><td> $0 . 6 8 8 \pm 0 . 2 8 4$ </td></tr><tr><td></td><td>Average</td><td> $\overline { { 0 . 5 1 8 \pm 0 . 3 4 7 } }$   $\overline { { \mathrm { ~ 0 . 4 5 7 \pm 0 . 3 1 7 ~ } } }$ </td><td> $\overline { { 0 . 5 1 9 \pm 0 . 3 7 0 } }$ </td><td> $\overline { { 0 . 4 8 4 \pm 0 . 3 5 4 } }$   $\overline { { 0 . 5 0 7 \pm 0 . 3 6 2 } }$ </td><td> $\overline { { 0 . 3 8 5 \pm 0 . 3 2 2 } }$   $\overline { { \mathrm { ~ 0 . 3 0 2 \pm 0 . 2 7 3 ~ } } }$ </td><td> $\overline { { 0 . 4 9 8 \pm 0 . 3 4 0 } }$   $\overline { { 0 . 3 6 3 \pm 0 . 3 1 1 } }$ </td><td> $\overline { { 0 . 3 5 9 \pm 0 . 3 3 1 } }$   $\overline { { \mathrm { ~ 0 . 3 1 7 \pm 0 . 2 9 3 ~ } } }$ </td><td> $\overline { { 0 . 6 5 9 \pm 0 . 3 3 9 } }$   $\overline { { 0 . 6 3 4 \pm 0 . 3 4 2 } }$ </td></tr></table>

![](images/page_8_image_5.jpg)

Fig. 9. 3D visualization of infarct detection results using the proposed method. For each scenario, the left side is the ground truth, and the right side is the prediction.

## E. Extended Evaluation

which represent the depolarization of the ventricles, would be less pronounced. Nevertheless, our method still can extract subtle features from the QRS complex that may be indicative of small infarct areas, as Fig. 11 (b) shows. This ability was limited until when the Cobiveco apicobasal radius $r _ { a b }$ of scars equaled to 0.1 for apical MI.

1) Exploring the Detection Limit of QRS for Small Infarct Areas: To investigate what is the smallest infarct area that can be detected from QRS complexes, we employed apical MI as an example and varied the infarct size and retrained the model based on the pre-trained one. The idea behind this approach is to determine the sensitivity of QRS-based detection methods for small infarct areas, which may have important clinical implications for risk stratification and management of post-MI patients. Figures 11 (a) and (c) demonstrate that as the infarct size decreased, the QRS morphological changes also diminished. This is because a smaller infarct would have a lesser impact on the overall electrical conduction and activation patterns of the heart. Consequently, the deviations in the QRS,

2) Correlation Analysis: Relationship Between QRS/ PC Reconstruction and MI Inference Accuracy: To evaluate the robustness of the proposed inference scheme to the reconstruction error, we analyzed the relationship between the reconstruction and inference errors by the proposed method. The accuracy of PC and QRS reconstruction was calculated as $0 . 5 ^ { * } \mathcal { L } _ { \mathrm { P C } } ^ { \mathrm { r e c } }$ with $\alpha = 1$ and $\mathcal { L } _ { \mathrm { Q R S } } ^ { \mathrm { r e c } }$ , respectively. The $r ^ { 2 }$ values of scar/ BZ for PC and QRS-MI inference correlations were 0.002/ 0.006 and 0.008/ 0.009, respectively, indicating no relationship between inference and reconstruction accuracy. This implies that the accuracy of MI inference using the proposed method was not significantly influenced by the quality of the reconstruction. This is reasonable, as the proposed method focuses on extracting relevant features from the input data rather than relying solely on accurate reconstruction for MI inference. Nevertheless, the reconstructions are still necessary to embed both anatomical and electrophysiological features into the unified latent space for the inference. To demonstrate this, we removed one of the reconstructions, such as PC reconstruction, for comparison. By solely embedding QRS features into the latent space, we found that the QRS reconstruction accuracy was not statistically different $( 1 . 4 2 7 \pm 0 . 6 5 7$ vs. $1.420 \pm 0.540,  p-value  = 0.916$ , while the performance of MI inverse inference was negatively affected (AHA-loc scores: $0 . 6 3 4 \pm 0 . 3 4 2$ vs. $0 . 5 5 2 \pm 0 . 3 3 5 )$ ).

![](images/page_9_chart_0.jpg)

![](images/page_9_chart_3.jpg)

Fig. 10. Comparison of boxplots between the proposed method and the methods in the ablation study in terms of Dice scores.

![](images/page_9_chart_5.jpg)

(a)

(b)

![](images/page_9_chart_8.jpg)

(c)

Fig. 11. The effect of infarct size on the simulated QRS morphology and the inference accuracy of MI. (a) Illustration of the different infarct sizes and their corresponding QRS morphological dissimilarities to the baseline in each lead. (b) Boxplot of Dice scores of the proposed method for the inference of scars/ BZ with different sizes. (c) Comparison of QRS morphology of baseline and MI with different infarct sizes.

TABLE II

OVERVIEW OF PREVIOUS METHODS FOR MI PREDICTION. IHD: ISCHEMIC HEART DISEASE; T2W: T2-WEIGHTED; †: SEMI-SUPERVISED

| Study | No. subjects | Input modality | Result (Dice) |
| --- | --- | --- | --- |
| Ukwatta et al. (2015)† [18] | 61 IHD and LV dysfunction | LGE MRI | Scar: 0.880 ± 0.077; BZ: 0.653 ± 0.085 |
| Rajchl et al. (2013) [19] | 35 MI + 15 Tetralogy of Fallot LGE MRI |  | Scar: 0.776 ± 0.033 |
| Moccia et al. (2019) [20 | 30 IHD | LGE MRI | Scar: 0.712 |
| Zhang et al. (2019) [4] | 212 chronic MI + 87 normal | Cine MRI | Scar: 0.861 ± 0.057 |
| Xu et al. (2020) [5] | 230 IHD + 50 normal | Cine MRI | Scar: 0.932 ± 0.110 |
| Popescu et al. (2022) [21] | 155 IHD | Cine, LGE MRI | Scar: 0.570 ± 0.050 |
| Wang et al. (2022) [13] | 45 acute MI |  | Cine, LGE, T2W MRI Scar: 0.678 ± 0.242; Scar &amp; BZ: 0.735 ± 0.111 |
| Ding et al. (2023) [14] | 45 (+50) acute MI |  | Cine, LGE, T2W MRI Scar: 0.649 ± 0.098; Scar &amp; BZ: 0.760 ± 0.098 |
| Ghimire et al. (2019) [25] | Synthetic data | CT, 120-lead ECG | Scar: 0.42 ± 0.16 |

## V. DISCUSSION AND CONCLUSION

In this paper, we have developed a deep computational model to tackle the inverse problem in cardiac electrophysiology, $i . e . ,$ inferring MI distribution from QRS signals. Through the integration of anatomical and electrophysiological data, we achieve a comprehensive analysis that incorporates different infarct locations, sizes, transmural extents, and cardiac electrical activity alterations. By consistently representing the ventricular anatomy in a coordinate reference system, we establish a robust sensitivity analysis framework for studying the association between infarct characteristics and QRS abnormalities. The sensitivity analysis results have demonstrated significant morphological alterations in the QRS complex for various post-MI scenarios, particularly inferolateral, extensive anterior, and apical MI. These findings suggest that the involvement of large areas of damaged heart muscle leads to pronounced changes in QRS morphology. Furthermore, the analysis emphasizes the impact of transmurality on QRS morphology, namely transmural MI presents more prominent changes compared to subendocardial MI. However, the differences in QRS between various infarct locations can be more pronounced than those caused by the extent of transmurality, indicating the greater sensitivity of QRS in localizing MI rather than predicting its transmural extent. The analysis further highlights the importance of lead selection in accurately detecting the location of infarction. Overall, the sensitivity analysis provides valuable insights into the relationship between infarct characteristics and QRS abnormalities, enhancing our understanding of the complex interplay between infarct characteristics and electrophysiological features.

The proposed method can effectively segment and localize MI, even in scenarios with limited QRS morphology changes, demonstrating its feasibility of developing CDTs for MI patients. The results of the ablation study emphasize the importance of the localization and extent constraints in accurate MI inference. The proposed method exhibits the ability to detect small infarct areas, although its sensitivity is limited, as proved in our extended study. The correlation analysis demonstrates that while incorporating reconstruction in the inference process is important, the accuracy of MI inference is not significantly dependent on the quality of reconstruction. To conduct a sensitivity analysis of MI properties, we intentionally select consistent infarct location, size and transmural extent for each subject. While it ensures a controlled comparison, it may have led to a limited evaluation of MI inference. We conduct a small test by randomly selecting infarct for each subject and only obtain reasonable good results on few cases. This outcome is expected because randomly simulating a single scenario for each subject limits ability of the proposed model to learn and generalize across different infarct characteristics. In order to improve performance, in the future a more diverse and comprehensive dataset with a wider range of infarct scenarios should be used to train the model.

Table II summarizes the related works from literature. Ukwatta et al. [18] evaluated their method on a dataset consisting of 61 LGE MRIs and obtained average Dice scores of $0 . 8 8 0 { \pm } 0 . 0 7 7$ and 0.653±0.085 for scar and BZ segmentation, respectively. Their method required an accurate initialization of LV myocardium from manual segmentation, followed by a continuous max-flow based classification. In contrast, the other two fully supervised LGE MRI based LV scar segmentation model reported comparatively lower Dice scores: $0 . 7 7 6 { \pm } 0 . 0 3 3$ [19] and 0.712 [20]. Alternatively, Zhang et al. [4] and Xu et al. [5] utilized cine MRI to segment LV scars and obtained quite promising results in terms of Dice score, i.e., $0 . 8 6 1 \pm$ 0.057 and $0 . 9 3 2   \pm   0 . 1 1 0$ , respectively. Popescu et al. [21] performed style transfer to generate synthetic LGE images from cine MRI for LGE data augmentation, and they reported a Dice score $0 . 5 7 0 \pm 0 . 0 5 0$ . Furthermore, Wang et al. [13] and Ding et al. [14] combine the complementary information from multi-sequence MRI for the myocardial pathology segmentation. They reported $0 . 6 7 8   \pm   0 . 2 4 2 /   0 . 7 3 5   \pm   0 . 1 1 1$ and 0.649±0.098/ $0 . 7 6 0 { \pm } 0 . 0 9 8$ Dice scores for LV scar/ scar+BZ segmentation, respectively. It should be noted that all these eight works segment scar/ BZ from images which usually include limited slices, and only Ukwatta et al. [18] reconstructed 3D geometry of infarct from its segmentation. Ghimire et al. [25] segmented the infact area on a image-driven 3D heart-torso models from simulated 120-lead ECG, and reported a Dice score of scars $0 . 4 2   \pm 0 . 1 6$ . We also computed the average Dice scores (Scar/ BZ: $0 . 4 5 7 \pm 0 . 3 1 7 / 0 . 3 0 2 \pm 0 . 2 7 3 )$ for infarct segmentation based on 3D geometry, which can be directly integrated into personalized cardiac electrophysiology modeling. Note that it can be difficult to pursue an objective cross-study comparison due to the difference of datasets, initialization methods, and definition of evaluation metrics.

This study represents a proof-of-concept investigation, and it is essential to acknowledge several inherent limitations. Firstly, this study assumes a known set of RNs and fixed CVs for all subjects, which may not fully capture the complexity and heterogeneity present in real-world healthcare data. Therefore, further research is needed to personalize these activation properties based on individual patient characteristics and specific healthcare settings. Secondly, we only consider cardiac anatomical information and electrode nodes while disregarding the full torso geometry. The inclusion of torso geometry could provide valuable insights into its influence on QRS patterns. By incorporating full torso geometry in our future work, we can gain a more comprehensive understanding of the factors influencing QRS patterns and improve the accuracy of our predictions and interpretations. Moreover, we only reconstructed cardiac anatomy in the ED phase for the ECG simulation and inverse inference, as the mesh reconstruction from the MRI is time-expensive. In the future, we can introduce efficient patient-specific 4D $(3D +  time )$ cardiac mesh reconstruction algorithms for mechanistic modelling, which describes the contraction and relaxation of the myocardium. Thirdly, this study focuses solely on the

QRS complex, rather than considering the entire ECG signal. Applying the analysis to the whole ECG signal would provide a more comprehensive assessment but may require significant computational resources. To address this limitation, future research could explore computationally efficient surrogate to replace the expensive simulation model. Fourthly, the straightforward concatenation of the acquired features from PC and QRS lacks a comprehensive explanation regarding the alignment and holistic contribution of these features to the MI inference. Therefore, in the future we will extend current study by integrating domain-specific knowledge and principles derived from the underlying physics of the cardiac system. By explicitly encoding the physical interactions and dependencies between QRS and anatomy, we aim to establish a more transparent and interpretable way for capturing the intricate interplay between the two modalities for the inverse inference. Finally, while the developed CDTs can provide valuable insights into the mechanisms of MI, they are based on simplified assumptions about the heart and may not capture all aspects of the complex interactions between cardiac structures and functions. Given the limitations, particularly in the simulated dataset used, this can only serve as a proof of concept until validation on the clinical data can be performed.

## REFERENCES

[1] R. M. John et al., “Ventricular arrhythmias and sudden cardiac death,” Lancet, vol. 380, no. 9852, pp. 1520–1529, 2012.

[2] L. Li et al., “MyoPS: A benchmark of myocardial pathology segmentation combining three-sequence cardiac magnetic resonance images,” Med. Image Anal., vol. 87, Jul. 2023, Art. no. 102808.

[3] K. G. Ordovas and C. B. Higgins, “Delayed contrast enhancement on MR images of myocardium: Past, present, future,” Radiology, vol. 261, no. 2, pp. 358–374, Nov. 2011.

[4] N. Zhang et al., “Deep learning for diagnosis of chronic myocardial infarction on nonenhanced cardiac cine MRI,” Radiology, vol. 291, no. 3, pp. 606–617, Jun. 2019.

[5] C. Xu, L. Xu, P. Ohorodnyk, M. Roth, B. Chen, and S. Li, “Contrast agent-free synthesis and segmentation of ischemic heart disease images using progressive sequential causal GANs,” Med. Image Anal., vol. 62, May 2020, Art. no. 101668.

[6] P. J. Zimetbaum and M. E. Josephson, “Use of the electrocardiogram in acute myocardial infarction,” New England J. Med., vol. 348, no. 10, pp. 933–940, Mar. 2003.

[7] E. B. Hanna and D. L. Glancy, “ST-segment depression and T-wave inversion: Classification, differential diagnosis, and caveats,” Cleveland Clinic J. Med., vol. 78, no. 6, pp. 404–414, Jun. 2011.

[8] L. Li et al., “Influence of myocardial infarction on QRS properties: A simulation study,” in Proc. Int. Conf. Funct. Imag. Modeling Heart, 2023, pp. 223–232.

[9] J. Corral-Acero et al., “The ‘digital twin’ to enable the vision of precision cardiology,” Eur. Heart J., vol. 41, no. 48, pp. 4556–4564, 2020.

[10] H. J. Arevalo et al., “Arrhythmia risk stratification of patients after myocardial infarction using personalized heart models,” Nature Commun., vol. 7, no. 1, p. 11437, May 2016.

[11] K. Gillette et al., “A framework for the generation of digital twins of cardiac electrophysiology from clinical 12-leads ECGs,” Med. Image Anal., vol. 71, Jul. 2021, Art. no. 102080.

[12] J. Qiu et al., “MyoPS-Net: Myocardial pathology segmentation with flexible combination of multi-sequence CMR images,” Med. Image Anal., vol. 84, Feb. 2023, Art. no. 102694.

[13] K.-N. Wang et al., “AWSnet: An auto-weighted supervision attention network for myocardial scar and edema segmentation in multi-sequence cardiac magnetic resonance images,” Med. Image Anal., vol. 77, Apr. 2022, Art. no. 102362.

[14] W. Ding et al., “Aligning multi-sequence CMR towards fully automated myocardial pathology segmentation,” IEEE Trans. Med. Imag., vol. 42, no. 12, pp. 3474–3486, Dec. 2023.

[15] R. Karim et al., “Evaluation of state-of-the-art segmentation algorithms for left ventricle infarct from late Gadolinium enhancement MR images,” Med. Image Anal., vol. 30, pp. 95–107, May 2016.

[16] Q. Tao et al., “Automated segmentation of myocardial scar in late enhancement MRI using combined intensity and spatial information,” Magn. Reson. Med., vol. 64, no. 2, pp. 586–594, 2010.

[17] N. Baron et al., “Quantification of myocardial edema and necrosis during acute myocardial infarction,” in Proc. Comput. Cardiol., Sep. 2008, pp. 781–784.

[18] E. Ukwatta et al., “Myocardial infarct segmentation from magnetic resonance images for personalized modeling of cardiac electrophysiology,” IEEE Trans. Med. Imag., vol. 35, no. 6, pp. 1408–1419, Jun. 2016.

[19] M. Rajchl et al., “Interactive hierarchical-flow segmentation of scar tissue from late-enhancement cardiac MR images,” IEEE Trans. Med. Imag., vol. 33, no. 1, pp. 159–172, Jan. 2014.

[20] S. Moccia et al., “Development and testing of a deep learning-based strategy for scar segmentation on CMR-LGE images,” Magn. Reson. Mater. Phys., Biol. Med., vol. 32, no. 2, pp. 187–195, Apr. 2019.

[21] D. M. Popescu et al., “Anatomically informed deep learning on contrastenhanced cardiac magnetic resonance imaging for scar segmentation and clinical feature extraction,” Cardiovascular Digit. Health J., vol. 3, no. 1, pp. 2–13, 2022.

[22] B. Wieslander et al., “Localization of myocardial scar in patients with cardiomyopathy and left bundle branch block using electrocardiographic Selvester QRS scoring,” J. Electrocardiol., vol. 46, no. 3, pp. 249–255, 2013.

[23] U. B. Baloglu, M. Talo, O. Yildirim, R. S. Tan, and U. R. Acharya, “Classification of myocardial infarction with multi-lead ECG signals and deep CNN,” Pattern Recognit. Lett., vol. 122, pp. 23–30, May 2019.

[24] P. Xiong et al., “Localization of myocardial infarction with multi-lead ECG based on DenseNet,” Comput. Methods Programs Biomed., vol. 203, May 2021, Art. no. 106024.

[25] S. Ghimire, J. L. Sapp, B. M. Horácek, and L. Wang, “Noninvasive reconstruction of transmural transmembrane potential with simultaneous estimation of prior model error,” IEEE Trans. Med. Imag., vol. 38, no. 11, pp. 2582–2595, Nov. 2019.

[26] L. Li, W. Ding, L. Huang, X. Zhuang, and V. Grau, “Multi-modality cardiac image computing: A survey,” Med. Image Anal., vol. 88, Aug. 2023, Art. no. 102869.

[27] C. L. Brett et al., “Novel workflow for conversion of catheter-based electroanatomic mapping to DICOM imaging for noninvasive radioablation of ventricular tachycardia,” Practical Radiat. Oncol., vol. 11, no. 1, pp. 84–88, 2021.

[28] A. Radford et al., “Learning transferable visual models from natural language supervision,” in Proc. Int. Conf. Mach. Learn., 2021, pp. 8748–8763.

[29] C. Jia et al., “Scaling up visual and vision-language representation learning with noisy text supervision,” in Proc. 38th Int. Conf. Mach. Learn., 2021, pp. 4904–4916.

[30] F. Meister et al., “Graph convolutional regression of cardiac depolarization from sparse endocardial maps,” in Statistical Atlases and Computational Models of the Heart. M&Ms and EMIDEC Challenges. New York, NY, USA: Association for Computing Machinery, 2020, pp. 23–34.

[31] D. Khattar, J. S. Goud, M. Gupta, and V. Varma, “MVAE: Multimodal variational autoencoder for fake news detection,” in Proc. World Wide Web Conf., 2019, pp. 2915–2921.

[32] A. Lawry Aguila, J. Chapman, and A. Altmann, “Multi-modal variational autoencoders for normative modelling across multiple imaging modalities,” 2023, arXiv:2303.12706.

[33] L. Li et al., “Deep computational model for the inference of ventricular activation properties,” in Statistical Atlases and Computational Models of the Heart. Regular and CMRxMotion Challenge Papers. Cham, Switzerland: Springer, 2023, pp. 369–380.

[34] J. Kaipio and E. Somersalo, Statistical and Computational Inverse Problems, vol. 160. New York, NY, USA: Springer, 2006.

[35] L. Yu, Z. Zhou, and B. He, “Temporal sparse promoting three dimensional imaging of cardiac activation,” IEEE Trans. Med. Imag., vol. 34, no. 11, pp. 2309–2319, Nov. 2015.

[36] A. Karoui, L. Bear, P. Migerditichan, and N. Zemzemi, “Evaluation of fifteen algorithms for the resolution of the electrocardiography imaging inverse problem using ex-vivo and in-silico data,” Frontiers Physiol., vol. 9, p. 1708, Nov. 2018.

[37] J. Xu et al., “Robust transmural electrophysiological imaging: Integrating sparse and dynamic physiological models into ECG-based inference,” in Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Intervent., 2015, pp. 519–527.

[38] J. Camps et al., “Inference of ventricular activation properties from non-invasive electrocardiography,” Med. Image Anal., vol. 73, Oct. 2021, Art. no. 102143.

[39] T. Bacoyannis, B. Ly, N. Cedilnik, H. Cochet, and M. Sermesant, “Deep learning formulation of electrocardiographic imaging integrating image and signal information with data-driven regularization,” EP Europace, vol. 23, pp. i55–i62, Mar. 2021.

[40] S. Schuler et al., “Reducing line-of-block artifacts in cardiac activation maps estimated using ECG imaging: A comparison of source models and estimation methods,” IEEE Trans. Biomed. Eng., vol. 69, no. 6, pp. 2041–2052, Jun. 2022.

[41] A. Kalinin, D. Potyagaylo, and V. Kalinin, “Solving the inverse problem of electrocardiography on the endocardium using a single layer source,” Frontiers Physiol., vol. 10, p. 58, 2019.

[42] X. Zhang, I. Ramachandra, Z. Liu, B. Muneer, S. M. Pogwizd, and B. He, “Noninvasive three-dimensional electrocardiographic imaging of ventricular activation sequence,” Amer. J. Physiol.-Heart Circulatory Physiol., vol. 289, no. 6, pp. H2724–H2732, Dec. 2005.

[43] M. Cluitmans et al., “Wavelet-promoted sparsity for non-invasive reconstruction of electrical activity of the heart,” Med. Biol. Eng. Comput., vol. 56, pp. 2039–2050, May 2018.

[44] X. Jiang et al., “Improving generalization by learning geometrydependent and physics-based reconstruction of image sequences,” IEEE Trans. Med. Imag., vol. 42, no. 2, pp. 403–415, Feb. 2023.

[45] F. Meister et al., “Graph convolutional regression of cardiac depolarization from sparse endocardial maps,” in Proc. 11th Int. Workshop Stat. Atlases Comput. Models Heart (STACOM). Lima, Peru: Springer, 2021, pp. 23–34.

[46] K.-W. Chen, L. Bear, and C.-W. Lin, “Solving inverse electrocardiographic mapping using machine learning and deep learning frameworks,” Sensors, vol. 22, no. 6, p. 2331, Mar. 2022.

[47] S. Pezzuto et al., “Reconstruction of three-dimensional biventricular activation based on the 12-lead electrocardiogram via patient-specific modelling,” EP Europace, vol. 23, no. 4, pp. 640–647, 2021.

[48] J. Xu, J. L. Sapp, A. R. Dehaghani, F. Gao, and L. Wang, “Variational Bayesian electrophysiological imaging of myocardial infarction,” in Proc. 17th Int. Conf. Med. Image Comput. Comput.-Assist. Intervent., Boston, MA, USA, Sep. 2014, pp. 529–537.

[49] K. Nikus et al., “Updated electrocardiographic classification of acute coronary syndromes,” Current Cardiol. Rev., vol. 10, no. 3, pp. 229–236, 2014.

[50] A. Banerjee et al., “A completely automated pipeline for 3D reconstruction of human heart from 2D cine magnetic resonance slices,” Philos. Trans. Roy. Soc. A, vol. 379, no. 2212, 2021, Art. no. 20200257.

[51] H. J. Smith, A. Banerjee, R. P. Choudhury, and V. Grau, “Automated torso contour extraction from clinical cardiac MR slices for 3D torso reconstruction,” in Proc. 44th Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC), Jul. 2022, pp. 3809–3813.

[52] S. Schuler, N. Pilia, D. Potyagaylo, and A. Loewe, “Cobiveco: Consistent biventricular coordinates for precise and intuitive description of position in the heart–with MATLAB implementation,” Med. Image Anal., vol. 74, Dec. 2021, Art. no. 102247.

[53] K. Thygesen et al., “Fourth universal definition of myocardial infarction (2018),” Eur. Heart J., vol. 40, no. 3, pp. 237–269, 2019.

[54] K. Gima and Y. Rudy, “Ionic current basis of electrocardiographic waveforms: A model study,” Circulat. Res., vol. 90, no. 8, pp. 889–896, May 2002.

[55] A. Mincholé et al., “MRI-based computational torso/biventricular multiscale models to investigate the impact of anatomical variability on the ECG QRS complex,” Frontiers Physiol., vol. 10, p. 1103, Aug. 2019.

[56] J. De Bakker et al., “Slow conduction in the infarcted human heart. ‘Zigzag’ course of activation,” Circulation, vol. 88, no. 3, pp. 915–926, 1993.

[57] C. R. Qi, L. Yi, H. Su, and L. J. Guibas, “PointNet++: Deep hierarchical feature learning on point sets in a metric space,” in Proc. Adv. Neural Inf. Process. Syst., vol. 30, 2017, pp. 5105–5114.

[58] M. Beetz, A. Banerjee, J. Ossenberg-Engels, and V. Grau, “Multi-class point cloud completion networks for 3D cardiac anatomy reconstruction from cine magnetic resonance images,” Med. Image Anal., vol. 90, Dec. 2023, Art. no. 102975.

[59] F. Zhu, F. Ye, Y. Fu, Q. Liu, and B. Shen, “Electrocardiogram generation with a bidirectional LSTM-CNN generative adversarial network,” Sci. Rep., vol. 9, no. 1, p. 6734, May 2019.

[60] M. Beetz, A. Banerjee, and V. Grau, “Multi-domain variational autoencoders for combined modeling of MRI-based biventricular anatomy and ECG-based cardiac electrophysiology,” Frontiers Physiol., vol. 13, Jun. 2022, Art. no. 886723.

[61] T. J. Littlejohns, C. Sudlow, N. E. Allen, and R. Collins, “U.K. Biobank: Opportunities for cardiovascular research,” Eur. Heart J., vol. 40, no. 14, pp. 1158–1166, 2019.

[62] L. Cardone-Noott, A. Bueno-Orovio, A. Mincholé, N. Zemzemi, and B. Rodriguez, “Human ventricular activation sequence and the simulation of the electrocardiographic QRS complex and its variability in healthy and intraventricular block conditions,” EP Europace, vol. 18, pp. iv4–iv15, Dec. 2016.

[63] J. Camps et al., “Inference of number and location of Purkinje root nodes and ventricular conduction properties from clinical 12-lead ecgs for cardiac digital twinning,” in Proc. Comput. Cardiol., vol. 498, 2022, pp. 1–4.

[64] R. J. Myerburg, H. Gelband, K. Nilsson, A. Castellanos, A. R. Morales, and A. L. Bassett, “The role of canine superficial ventricular muscle fibers in endocardial impulse distribution,” Circulat. Res., vol. 42, no. 1, pp. 27–35, 1978.

[65] P. Taggart et al., “Inhomogeneous transmural conduction during early ischaemia in patients with coronary artery disease,” J. Mol. Cellular Cardiol., vol. 32, no. 4, pp. 621–630, 2000.

[66] M. Beetz, A. Banerjee, and V. Grau, “Generating subpopulation-specific biventricular anatomy models using conditional point cloud variational autoencoders,” in Proc. Int. Workshop Stat. Atlases Comput. Models Heart. Springer, 2021, pp. 75–83.

[67] J. Cupa et al., “Diagnostic and prognostic value of QRS duration and QTc interval in patients with suspected myocardial infarction,” Cardiol. J., vol. 25, no. 5, pp. 601–610, Oct. 2018.

[68] R. Delewi et al., “Pathological Q waves in myocardial infarction in patients treated by primary PCI,” JACC: Cardiovascular Imag., vol. 6, no. 3, pp. 324–331, 2013.

[69] S. Kurisu et al., “Poor R-wave progression and myocardial infarct size after anterior myocardial infarction in the coronary intervention era,” IJC Heart Vasculature, vol. 7, pp. 106–109, Jun. 2015.

[70] M. K. Das et al., “Significance of a fragmented QRS complex versus a Q wave in patients with coronary artery disease,” Circulation, vol. 113, no. 21, pp. 2495–2501, 2006.

[71] S. Mittal and P. Srivastava, “Differentiation of poor R wave progression of old anteroseptal myocardial infarction from that due to emphysema,” Int. J. Cardiol., vol. 13, no. 1, pp. 92–94, 1986.

[72] G. Luo et al., “The predictive value of fragmented QRS for cardiovascular events in acute myocardial infarction: A systematic review and meta-analysis,” Frontiers Physiol., vol. 11, p. 1027, Oct. 2020.