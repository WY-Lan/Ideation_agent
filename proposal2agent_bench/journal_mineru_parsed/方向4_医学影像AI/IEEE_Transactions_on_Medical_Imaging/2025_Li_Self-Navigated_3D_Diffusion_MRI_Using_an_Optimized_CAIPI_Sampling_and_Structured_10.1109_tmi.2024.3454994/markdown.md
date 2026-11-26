![](images/page_0_image_2.jpg)

Published in final edited form as: IEEE Trans Med Imaging. 2024 ; PP: 1. doi:10.1109/TMI.2024.3454994.

# Self-navigated 3D diffusion MRI using an optimized CAIPI sampling and structured low-rank reconstruction estimated navigator

## Ziyu Li,

Wellcome Centre for Integrative Neuroimaging, FMRIB, Nuffield Department of Clinical Neurosciences, University of Oxford, Oxford, UK.

## K l L Mill ar a . er,

Wellcome Centre for Integrative Neuroimaging, FMRIB, Nuffield Department of Clinical Neurosciences, University of Oxford, Oxford, UK.

## Xi Chen,

Wellcome Centre for Integrative Neuroimaging, FMRIB, Nuffield Department of Clinical Neurosciences, University of Oxford, Oxford, UK.

Department of Radiological Sciences, David Geffen School of Medicine at UCLA, Los Angeles, California, USA

## Mark Chiew,

Wellcome Centre for Integrative Neuroimaging, FMRIB, Nuffield Department of Clinical Neurosciences, University of Oxford, Oxford, UK.

Physical Sciences, Sunnybrook Research Institute and Department of Medical Biophysics, University of Toronto, Toronto, Canada.

## Wenchuan Wu

Wellcome Centre for Integrative Neuroimaging, FMRIB, Nuffield Department of Clinical Neurosciences, University of Oxford, Oxford, UK.

## Abstract

3D multi-slab acquisitions are an appealing approach for diffusion MRI because they are compatible with the imaging regime delivering optimal SNR efficiency. In conventional 3D multi-slab imaging, shot-to-shot phase variations caused by motion pose challenges due to the use of multi-shot k-space acquisition. Navigator acquisition after each imaging echo is typically employed to correct phase variations, which prolongs scan time and increases the specific absorption rate (SAR). The aim of this study is to develop a highly efficient, self-navigated

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work is licensed under a [BY 4.0](https://creativecommons.org/licenses/by/4.0/) International license.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Correspondence to: Wenchuan Wu.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(correspondence to: wenchuan.wu@ndcn.ox.ac.uk (W.W.)). W.W. is supported by the Royal Academy of Engineering (RF\201819\18\92). K.L.M. is supported by the Wellcome Trust (WT202788/Z/16/A). M.C. is supported by the Canada Research Chair Program. This study is supported by the NIHR Oxford Health Biomedical Research Centre (NIHR203316). The views expressed are those of the author(s) and not necessarily those of the NIHR or the Department of Health and Social Care. The Wellcome Centre for Integrative Neuroimaging is supported by core funding from the Wellcome Trust (203139/Z/16/Z and 203139/A/16/Z).</span></small>

method to correct for phase variations in 3D multi-slab diffusion MRI without explicitly acquiring navigators. The sampling of each shot is carefully designed to intersect with the central kz=0 plane of each slab, and the multi-shot sampling is optimized for self-navigation performance while retaining decent reconstruction quality. The kz=0 intersections from all shots are jointly used to reconstruct a 2D phase map for each shot using a structured low-rank constrained reconstruction that leverages the redundancy in shot and coil dimensions. The phase maps are used to eliminate the shot-to-shot phase inconsistency in the final 3D multi-shot reconstruction. We demonstrate the method’s efficacy using retrospective simulations and prospectively acquired in-vivo experiments at 1.22 mm and 1.09 mm isotropic resolutions. Compared to conventional navigated 3D multi-slab imaging, the proposed self-navigated method achieves comparable image quality while shortening the scan time by 31.7% and improving the SNR efficiency by 15.5%. The proposed method produces comparable quality of DTI and white matter tractography to conventional navigated 3D multi-slab acquisition with a much shorter scan time.

## Index Terms

3D multi-slab imaging; self-navigation; motion correction; phase error correction; sampling optimization

## Introduction

High-resolution diffusion MRI can provide detailed information about tissue microstructure and accurate representation of intricate fiber arrangements [1, 2]. However, the effectiveness of diffusion MRI is limited by its inherently low SNR, which further decreases as the resolution increases.

3D multi-slab imaging is a promising approach for high-resolution diffusion MRI due to its ability to achieve short TR=1-2s [3–6] for optimal SNR efficiency for spin-echo based diffusion MRI. This technique divides the entire imaging volume into multiple thin slabs with 10-20 slices per slab, typically employing a 3D multi-shot echo-planar imaging (EPI) trajectory for high efficiency [3–6]. However, this method is sensitive to motion-induced shot-to-shot phase variations that degrade image quality when combining data from different shots [7, 8].

Conventional methods to correct the phase inconsistency in multi-shot diffusion MRI require navigators [3–8]. The navigators are incorporated into a model-based reconstruction to correct phase errors [7]. Previous studies have shown that the motion-induced phase within each 3D slab can be approximated by a 2D navigator if the slabs are sufficiently thin (i.e., <2 cm) [3–6]. This 2D navigator necessitates an additional spin echo, leading to an extended TR and increasing the scan time by 25%-50% [5, 9]. Furthermore, the inclusion of another RF refocusing pulse increases the specific absorption rate (SAR).

Several studies have investigated the feasibility of navigator-free 2D multi-shot diffusion imaging. Multiplexed sensitivity-encoding (MUSE) reconstructs a 2D phase map from each under-sampled shot [10]. Despite the relatively high under-sampling factor per shot, clean phase maps can be reconstructed by exploiting the smoothness of motion-induced phase.

Methods avoiding an explicit phase map have also been proposed [11, 12], which leverage the magnitude consistency between shots to create a structured Hankel matrix and estimate the missing data in each shot using structured low-rank (SLR) matrix completion [13].

Extending these methods for navigator-free 3D multi-slab diffusion imaging is intrinsically challenging. Specifically, to extend MUSE to 3D requires estimating a 2D phase map from each shot to capture in-plane phase variations. However, for conventional 3D Cartesian EPI (e.g., [3–5]), shots covering peripheral kz planes encode high spatial frequency information, and estimating in-plane smooth phase variations is challenging. Additionally, in conventional 3D multi-slab diffusion imaging, each shot is effectively subjected to a high under-sampling factor with little redundancy between shots, which significantly hampers the feasibility of extending 2D SLR approach to 3D. Therefore, simplistically applying the 2D SLR approach to 3D multi-slab diffusion imaging might be impractical.

In this study, we present a novel acquisition and reconstruction framework for self-navigated 3D multi-slab diffusion MRI. We propose a new 3D EPI sampling pattern that enables self-navigation with minimized k-space gaps in the shot-combined sampling and minimized overlapping between shots. A k-space based SLR constrained reconstruction is leveraged to jointly exploit data redundancy across shots and coils to reconstruct high-quality phase maps. Our multi-shot reconstruction incorporates phase error correction to calculate the final image. The proposed method’s efficacy is evaluated through in-vivo experiments on a 7T scanner. The results demonstrate comparable image quality and significantly improved SNR efficiency compared to navigator-based methods. The resulting whole-brain diffusion tensor imaging (DTI) and tractography results highlight our proposed method’s potential to enable high-resolution 3D multi-slab diffusion imaging with improved time efficiency.

## II Theory

## A Review of 3D multi-slab diffusion imaging

3D multi-slab diffusion imaging uses multi-shot EPI to encode a 3D k-space for each slab. The acquired k-space signal for the $j ^ { t h }$ shot can be represented as:

$$
y ( \pmb { k } _ { j } ) = \int \rho ( \pmb { r } ) \phi _ { d _ { j } } ( \pmb { r } ) e ^ { \displaystyle - i 2 \pi \pmb { k } _ { j } ^ { T } \pmb { r } } d \pmb { r } + n ( \pmb { k } _ { j } ) ,\tag{1}
$$

where y is the diffusion k-space data, $k _ { j }$ is the k-space sampling positions for the $j ^ { t h }$ shot, $\rho$ is the phase error-free 3D image signal, r is position in the image space, $\phi _ { d _ { j } } = e ^ { i \psi _ { j } }$ , and $\psi _ { j }$ is the non-diffusive motion induced phase in shot $j , j   \in [ 1 , N _ { s h o t } ]$ , where $N _ { s h o t }$ denotes the total numbers of shots. In conventional 3D multi-slab diffusion imaging, each shot covers a kz plane using a single EPI readout for efficient data acquisition (Fig. 1a), and $N _ { s h o t }$ equals to the number of encoded $k _ { z }$ planes $\left( N _ { k _ { z } } \right)$ . n is the additive Gaussian noise. The signal formulation described in Eq. 1 can be extended to the multi-coil case and represented in a matrix form as:

$$
y _ { j } = \mathcal { M } _ { j } F \phi _ { d _ { j } } X + n _ { j } ,\tag{2}
$$

where X is the matrix representation of the multi-coil phase error-free 3D image volume, yj is the k-space sampling matrix of shot $j _ { \mathrm { z } }$ and F is the Fourier Transform.

Non-diffusive motions during diffusion encoding introduced shot-dependent phase errors $\phi _ { d }$ can lead to significant image corruptions if not corrected. Therefore, accurate information of phase errors $\phi _ { d _ { j } }$ is necessary for the reconstruction of X.

In conventional 3D multi-slab diffusion imaging, a 2D navigator is acquired at $k _ { z }   =   0$ for each shot using an extra refocusing RF pulse (i.e., the navigator samples the secondary spin echo) and the phase of the navigator is used as an estimation of motion induced phase errors (Fig. 1a). However, navigator acquisition suffers from several drawbacks, including prolonged scan time, increased SAR associated with a second spin echo, and reduced SNR efficiency.

## B Review of SLR reconstruction for 2D navigator-free diffusion imaging

The 2D SLR reconstruction (e.g., MUSSELS [11, 12, 14]) leverages the data redundancy across different shots to effectively restore missing data. Consequently, it enables accurate estimation of magnitude and phase information for each shot without the need for explicitly acquired phase maps.

MUSSELS assumes different shots share the same underlying magnitude image m despite their different phases:

$$
m = x _ { j _ { 1 } }   \Phi _ { j _ { 1 } } ^ { H }   = x _ { j _ { 2 } }   \Phi _ { j _ { 2 } } ^ { H }   , \qquad j _ { 1 } , j _ { 2 } \in [ 1 , N _ { s h o t } ] ,\tag{3}
$$

where $x _ { j _ { 1 } }$ and $x _ { j _ { 2 } }$ are the complex image for shot $j _ { 1 }$ and $j _ { 2 } ,$ respectively, $\Phi = \phi _ { d } \phi _ { c }$ includes the diffusion-related phase $\phi _ { d }$ and coil-related phase $\phi _ { c }$ and $\Phi ^ { H }$ denotes the conjugate of Φ. This leads to the establishment of an annihilation relation in both the image domain (Eq. 4) and the Fourier domain (Eq. 5):

$$
x _ { j _ { 1 } }   \Phi _ { j _ { 2 } }   - x _ { j _ { 2 } }   \Phi _ { j _ { 1 } }   = 0 , \qquad j _ { 1 } , j _ { 2 } \in [ 1 , N _ { s h o t } ] ,\tag{4}
$$

$$
\widehat { x } _ { j _ { 1 } } * \; \widehat { \Phi } _ { j _ { 2 } } \; - \widehat { x } _ { j _ { 2 } } * \; \widehat { \Phi } _ { j _ { 1 } } \; = 0 , \qquad j _ { 1 } , j _ { 2 } \in [ 1 , N _ { s h o t } ]\tag{5}
$$

where $\hat { x }$ and $\widehat { \Phi }$ denotes the Fourier Transform of x and Φ, respectively, and \* denotes the convolution operation. As Φ is typically smooth in image space, $\widehat { \Phi }$ should be support limited in the Fourier domain. Utilizing the block-Hankel matrix formulation $H _ { \mathrm { l } } ( \widehat { x } )$ detailed in previous work [11], Eq. 5 can be expressed in a matrix form:

$$
\left[ H _ { \mathrm { l } } \big ( \widehat { \boldsymbol { x } } _ { j _ { 1 } } \big ) H _ { \mathrm { l } } \big ( \widehat { \boldsymbol { x } } _ { j _ { 2 } } \big ) \right] \left[ \begin{matrix} { \mathit { v e c } \big ( \widehat { \Phi } _ { j _ { 2 } } \big ) } \\ { - \mathit { v e c } \big ( \widehat { \Phi } _ { j _ { 1 } } \big ) } \end{matrix} \right] = 0 , \qquad j _ { \mathrm { 1 } } , j _ { \mathrm { 2 } } \in \left[ 1 , N _ { \mathit { s h o t } } \right] .\tag{6}
$$

This relation holds for all pairs of shots as they are all assumed to share the same magnitude image, Thus, the structured matrix

$$
H ( \hat { x } ) = \left[ H _ { 1 } ( \hat { x } _ { 1 } ) H _ { 1 } ( \hat { x } _ { 2 } ) \ldots H _ { 1 } ( \hat { x } _ { N _ { s h o t } } ) \right]\tag{7}
$$

exhibits a low-rank property due to the existence of a non-trivial null space $P ( H ( { \hat { x } } ) P = \mathbf { 0 } )$

$$
\mathbf { P } = \left[ \begin{matrix} { \widehat { \boldsymbol { \Phi } } _ { 2 } } & { 0 } & { 0 } & { \widehat { \boldsymbol { \Phi } } _ { 3 } } \\ { - \widehat { \boldsymbol { \Phi } } _ { 1 } } & { \widehat { \boldsymbol { \Phi } } _ { 3 } } & { 0 } & { 0 } \\ { 0 } & { - \widehat { \boldsymbol { \Phi } } _ { 2 } } & { 0 } & { - \widehat { \boldsymbol { \Phi } } _ { 1 } } \\ { \vdots } & { \vdots } & { \vdots } & { \vdots } \\ { 0 } & { 0 } & { \widehat { \boldsymbol { \Phi } } _ { N _ { s h o t } } } & { 0 } \\ { 0 } & { 0 } & { - \widehat { \boldsymbol { \Phi } } _ { N _ { s h o t } - 1 } } & { 0 } \\ \end{matrix} \right] .\tag{8}
$$

The 2D SLR reconstruction enforces the low-rankness of $H ( \hat { x } )$ by minimizing $\left| \left| H ( { \hat { x } } ) \right| \right| _ { * }$ during iterative reconstruction to facilitate high-fidelity navigator-free 2D diffusion imaging.

However, the extension of 2D SLR reconstruction to 3D multi-slab diffusion imaging presents notable challenges. While previous approaches, such as gSlider [15, 16], have effectively applied SLR to high-resolution multi-shot diffusion imaging, they essentially reconstructed RF-encoded 2D k-space. Our work focuses on leveraging SLR for 3D k-space reconstruction. A direct extension to 3D SLR (by substituting 2D images in Eq. 3 with 3D volumes) requires reconstructing an entire 3D volume from a single shot, which undergoes exceptionally high under-sampling factor for 3D multi-slab imaging. For instance, if a single slab is encoded with 10 shots and an acceleration factor of $R _ { y } { = } 3$ is applied along the phase-encoding direction, the under-sampling factor for each shot would amount to 30. Furthermore, the construction of Hankel matrices using 3D volumes in Eq. 7 would entail substantial computational costs and feasibility concerns.

## C Self-navigated 3D multi-slab imaging framework

Our method, illustrated in Fig. 1b, aims to integrate the SLR reconstruction into 3D multi-slab diffusion imaging to eliminate the need for navigator acquisition. This is achieved with an extended CAIPI [17] sampling trajectory where each shot covers a wide range of kz planes and intersects with the central kz=0 plane (the intersections are called “self-navigation points” hereafter). The self-navigation points are used to reconstruct a

fully sampled kz=0 plane for each shot, akin to a 2D navigator but without requiring additional scan time. The sampling trajectories of all shots are jointly optimized for robust self-navigation and multi-shot reconstruction. The limited self-navigation points result in high under-sampling. We developed a SPIRiT-based [18] SLR reconstruction that exploits the redundancy between coils and shots to produce a robust estimation of motion-induced phase error for each shot. This is then incorporated into the multi-shot reconstruction to eliminate shot-to-shot phase inconsistencies as in conventional 3D multi-slab diffusion imaging reconstruction [3–7] (Fig. 1).

## D K-space sampling optimization

The sampling coverage of each shot’s trajectory is expanded along kz by inserting kz blips between readout gradients, such that each shot traverses through the central kz=0 plane to provide the self-navigation points. The kz width of each shot w was set to $w = \mathrm { f l o o r } ( N _ { k _ { z } } / 2 ) + 1$ , the minimal value to ensure each shot intersects with the central kz=0 plane. Using this value can minimize the period of the sampling and therefore maximize the number of self-navigation points to benefit the 2D phase map reconstruction. A fundamental sampling configuration was established for an individual shot with a fixed ky period and kz width (Fig. 2a), based on which the sampling pattern was designed.

Drawing from this basic sampling, each shot could be acquired with a different pattern by modifying several parameters characterizing the sampling. The kz shift $S _ { k _ { z } }$ can be altered to determine the sampling’s vertical position (Fig. 2b) $\left( s _ { k _ { z } } \in \left[ 0 , N _ { k _ { z } } - w \right] \right)$ . The periodic shift $s _ { p }$ controls the starting point of the periodic sampling (Fig. 2c). With a kz width of , the period of the sampling would be $2   w   - 2$ . Therefore, the range of $s _ { p } \mathrm { i s } \left[ 0 , 2   w   -   3 \right]$ . Parallel imaging acceleration is usually applied along the phase encoding direction (ky) to shorten TE and mitigate geometric distortion (not illustrated in Fig. 1 and Fig. 2a, b, c). Therefore, the sampling pattern can also be modified with a ky shift $s _ { k _ { y } } ( s _ { k _ { y } } \in [ 0 , 1 , . . . , R _ { y } - 1 ]$ , where $R _ { y }$ i the parallel imaging acceleration factor along ky).

The sampling pattern can impact the image reconstruction quality in various ways. First, distinct shots might overlap, reducing sampling efficiency. Second, large gaps in k-space coverage could introduce substantial artifacts in the reconstructed images [19]. Lastly, the positioning of self-navigation points also affects phase correction performance. Ideally, each shot should incorporate some self-navigation points positioned close to the ky-kz center to capture sufficient low-frequency data for precise 2D phase map reconstruction. An optimal sampling scheme should strive to minimize overlap and gaps in k-space coverage, while ensuring each shot includes some self-navigation points near the ky-kz center.

We developed a framework to optimize the sampling pattern through metrics of overlap, gaps, and self-navigation points. The metric $o _ { i }$ is the number of overlap points in the -shot-combined sampling, where  is the optimization step count and $i   \in [ 1 , N _ { s h o l } ]$

$$
\rho _ { i } = T _ { o } \Bigg ( \sum _ { j = 1 } ^ { i } M _ { j } ( s _ { k _ { y _ { j } } } , s _ { k _ { z _ { j } } } , s _ { p _ { j } } ) \Bigg ) ,
$$

(9)

where $M _ { j } ( s _ { k _ { y j } } , s _ { k _ { z j } } , s _ { p _ { j } } )$ is the sampling mask for shot $j _ { 2 }$ specified by parameters $s _ { k _ { y _ { j } } } , s _ { k _ { z j } } , s _ { p _ { j } } ,$ respectively. $T _ { o }$ denotes an operation counting the number of elements greater than one within the combined sampling mask $\textstyle \sum _ { j   =   1 } ^ { i } M _ { j } .$

The metric $g _ { i }$ reflects the number of gaps larger than 3×3 in the i-shot-combined sampling:

$$
g _ { i } = T _ { g } \left( \left( \sum _ { j = 1 } ^ { i } M _ { j } \left( s _ { k _ { y _ { j } } } , s _ { k _ { z j } } , s _ { p _ { j } } \right) \right) * \left[ \begin{matrix} { 1 } & { 1 } & { 1 } \\ { 1 } & { 1 } & { 1 } \\ { 1 } & { 1 } & { 1 } \\ \end{matrix} \right] \right) ,\tag{10}
$$

where $T _ { g }$ counts the number of zeros in the convolution result.

The metric d is the shortest distance between self-navigation points and the ky-kz center for each shot (Fig. 2a). It is essential for each shot to have a small value of d to provide low-frequency information for accurate reconstruction of 2D phase maps. We establish a maximum allowable distance $d _ { \mathrm { m a x } }$

We optimize the sampling by solving the following problem:

$$
\underset { S _ { k _ { y _ { i } } , s _ { k _ { z _ { i } } , s _ { p _ { i } } } } } { \operatorname* { m i n } }   o _ { i } + g _ { i } + d _ { i } ,   s . t .   ,   d _ { i } \leq d _ { \operatorname* { m a x } }   .\tag{11}
$$

The optimization is solved efficiently using greedy search in a shot-by-shot manner. Importantly, the first shot is designed to traverse the kz=0 plane without kz blip to accurately capture the magnitude information of kz=0, which benefits the SLR reconstruction of the phase maps (see Section E).

## E SPIRiT-based SLR reconstruction for phase map estimation

We address the extreme under-sampling of the phase maps by jointly leveraging the shared information across shots and coils using a SPIRiT [18, 20]-based SLR reconstruction.

The careful design of the sampling facilitates the adaptation of 2D SLR method for the reconstruction of the central kz=0 plane for each shot. Equations 3-8 can be readily applied to construct a low-rank block-Hankel matrix for kz=0 data, assuming x<sub>j</sub> represents the kz=0 image for shot $i j$ Notably, unlike the original 2D SLR formulation [11, 12, 14] where $X _ { j }$ is the coil-combined image, we utilize the multi-coil data to construct the block-Hankel matrix. Because coil sensitivity is smooth with limited k-space support, the multi-coil formulation promotes the low-rankness of the block-Hankel matrices, and therefore is believed to be beneficial for the parallel imaging reconstruction [21]. The multi-shot, multi-coil block-Hankel matrix of the kz=0 plane H(x) is formulated as (Fig. 3):

$$
H ( \hat { x } ) = \left[ H _ { s h o t } ( \hat { x } _ { 1 } )   H _ { s h o t } ( \hat { x } _ { 2 } ) \ldots   H _ { s h o t } ( \hat { x } _ { N _ { s h o t } } ) \right]\tag{12}
$$

$$
H _ { s h o t } ( \hat { x } _ { u } ) = \left[ H _ { 1 } ( \hat { x } _ { u , 1 } ) H _ { 1 } ( \hat { x } _ { u , 2 } ) \ldots H _ { 1 } ( \hat { x } _ { u , N _ { c o i l } } ) \right]\tag{13}
$$

where $H _ { s h o t } ( \hat { x } _ { u } )$ is the multi-coil submatrix for shot $u _ { \flat }   \hat { x } _ { u _ { \flat } }$ v is the k-space data from the $u ^ { \it t h }$ shot and $\mathrm { v } ^ { t h }$ coil, and $N _ { c o i l }$ denotes the total number of coils. The limited k-space support of the coil sensitivity resulting from its smoothness causes $H _ { s h o t } ( \widehat { x } _ { u } )$ to be rank-deficient [21], with rank $\left( H _ { s h o t } ( \hat { x } _ { u } ) \right) \leq \left( w _ { H } + s - 1 \right) ^ { 2 }$ where $W _ { H }$ is the kernel size for constructing the block-Hankel matrix, and s is the k-space support size of the coil sensitivity. This induces coil low-rankness in addition to shot low-rankness demonstrated by the annihilation relations in Eqs. 3-8. By minimizing $\left\| H ( { \hat { x } } ) \right\| _ { * }$ , we enforce low-rank and harness the redundancy in both the shot and coil dimensions. This constraint promotes similarity among the magnitude images derived from different shots. The use of one shot that traverses the kz=0 plane without kz blips provides accurate magnitude information $\mathrm { m } ^ { \flat }$ to improve the robustness and accelerate the convergence.

Our SPIRiT-based SLR reconstruction recovers the 2D phase maps for each shot from the self-navigation points by solving:

$$
\arg \min_{\hat{x}} \left\| \mathcal{M}_{k_z 0} \hat{x} - y_{k_z 0} \right\|_2^2 + \lambda_1 \left\| \left( G_{k_z 0} - I \right) \hat{x} \right\|_2^2 + \lambda_2 \left\| H(\hat{x}) \right\|_2,\tag{14}
$$

where $\mathcal { M } _ { k _ { z } 0 }$ selects self-navigation points, x is the fully-sampled multi-coil k-space data for all shots at $\mathrm{kZ=}0,y_{k_{z}0}$ is the acquired self-navigation points, $G _ { k _ { z } 0 }$ is the SPIRiT kernel trained on the kz=0 calibration data (see below), I is the identity matrix, and $\lambda _ { 1 } , \lambda _ { 2 }$ are the hyperparameters for the SPIRiT and SLR constraints.

The SPIRiT kernel $G _ { k _ { z } 0 }$ is trained on calibration data similarly to GRAPPA [22] and performs convolutions in k-space to reach self-consistency:

$$
\hat { x } = G _ { k _ { z } 0 } \hat { x } ,\tag{15}
$$

which is achieved by minimizing $\| ( G _ { k _ { z } 0 } - I ) \hat { x } \| _ { 2 } ^ { 2 }$ in Eq. 14.

We reformulate Eq. 14 to solve it iteratively using alternating direction method of multipliers (ADMM) [23]:

$$
\begin{aligned}\arg \min_{\hat{x}} \| \mathcal{M}_{k_20} & \hat{x} - y_0 \|_2^2 + \lambda_1 \| (G_{k_20} - I) \hat{x} \|_2^2 + \lambda_2 \| Z \|_*, \\s. t. & , \qquad Z - H(\hat{x}) = 0  .\end{aligned}\tag{16}
$$

In the $k ^ { t h }$ iteration, Eq. 16 is further split into the following three subproblems:

$$
\begin{align*}\hat{x}^{k} = \arg \min_{\hat{x}} \left\| \mathcal{M}_{k_{z}0} \hat{x} - y_{k_{z}0} \right\|_{2}^{2} + \lambda_{1} \left\| \left( G_{k_{z}0} - I \right) \hat{x} \right\|_{2}^{2} + \\\left( \frac{\beta}{2} \right) \left\| z^{k-1} - H(\hat{x}) + u^{k-1} \right\|_{2}^{2},\end{align*}\tag{17}
$$

$$
z ^ { k } = \arg \operatorname* { m i n } _ { z } \lambda _ { 2 } \| z \| _ { * } + \left( \frac { \beta } { 2 } \right) \Big \| z - H \Big ( \hat { x } ^ { k } \Big ) + u ^ { k } - 1 \Big \| _ { 2 } ^ { 2 } ,\tag{18}
$$

$$
u ^ { k } = u ^ { k \; - \; 1 } + z ^ { k } - H \Bigl ( \hat { x } ^ { k } \Bigr ) ,\tag{19}
$$

where $\beta$ is the dual update step length. As all shots share the same magnitude information, an explicit magnitude image m’ for kz=0 is obtained from the $\mathrm { k z { = } 0 }$ traversing shot, which is included in Eq. 17 as another constraint:

$$
\begin{array} { r l } & { \hat { x } ^ { k } = \arg \underset { \hat { x } } { \operatorname* { m i n } }   \big \| \mathcal { M } _ { k _ { z } 0 } \hat { x } - y _ { 0 } \big \| _ { 2 } ^ { 2 } + \lambda _ { 1 } \big \| ( G _ { k _ { z } 0 } - I ) \hat { x } \big \| _ { 2 } ^ { 2 } + } \\ & { \lambda _ { 3 } \Big \| \hat { x } - F \mathrm { m } ^ { \prime } \; \Phi ^ { k \; - \; 1 } \; \Big \| _ { 2 } ^ { 2 } + \Big ( \frac { \beta } { 2 } \Big ) \Big \| z ^ { k \; - \; 1 } - H ( \hat { x } ) + u ^ { k \; - \; 1 } \Big \| _ { 2 } ^ { 2 } , } \end{array}\tag{20}
$$

where $\Phi ^ { k - 1 }$ is the image phase of $\hat { x } ^ { k - 1 }$ . In practice, the constraint $\left| \left| \hat { x } - F \mathbf { m } ^ { \prime } \; \boldsymbol { \Phi } ^ { k   -   1 } \; \right| \right| _ { 2 } ^ { 2 }$ was found effective in improving the robustness and convergence speed of the reconstruction. We solve Eq. 18 by applying singular value decomposition (SVD) and hard thresholding similar to previous work [11, 21, 24]. Eq. 20 is solved using the conjugate gradient (CG) method.

A 2D phase map can then be extracted from the reconstructed $\mathrm { k z { = } 0 }$ image $\hat { x } _ { j }$ for each shot:

$$
\phi _ { d _ { j } }   =   \frac { \boldsymbol { S } ^ { H } \boldsymbol { F } ^ { - 1 } \hat { \boldsymbol { x } } _ { j } } { \left| \left| \boldsymbol { S } ^ { H } \boldsymbol { F } ^ { - 1 } \hat { \boldsymbol { x } } _ { j } \right| \right| } , j \in [ 1 , N _ { s h o t } ] ,\tag{21}
$$

where S is the coil sensitivity maps for kz=0, which can be obtained from kz=0 calibration data. According to Eq. 2, the 2D phase maps can be incorporated into the forward model to address the phase variations in the multi-shot reconstruction:

$$
\hat { X } = \arg \min _ { \hat { X } } \sum _ { j } \left\| \mathcal { M } _ { j } F \phi _ { d _ { j } } F ^ { - 1 } \hat { X } - y _ { j } \right\| _ { 2 } ^ { 2 } + \lambda _ { 4 } \left\| \left( G _ { s l a b } - I \right) \hat { X } \right\| _ { 2 } ^ { 2 } ,\tag{22}
$$

where $\widehat { X }$ is the phase error-corrected 3D k-space, $G _ { s l a b }$ is the SPIRiT kernel trained on coil calibration data for the whole slab, and $\lambda _ { 4 }$ is the SPIRiT regularization weight of the final phase-corrected reconstruction. The desired slab image can be obtained from the sum-of-squares of $F ^ { - 1 } { \widehat { X } }$

## III Methods

## A Data acquisition

A 3D multi-slab spin-echo diffusion MRI sequence [4] was modified to integrate the proposed CAIPI sampling for self-navigation (referred to as “Self-nav CAIPI” hereinafter).We used $N_{k_z}=12,   R_y=3,   d_{\max}=15$ , such that $s _ { k _ { z } }   \in   [ 0 , 5 ] ,   s _ { k _ { y } }   \in   [ 0 , 2 ] ,   s _ { p }   \in   [ 0 ,   1 1 ] .$ $N _ { s h o t }$ was also set to 12 for consistency with the conventional 3D multi-slab imaging. In the $I ^ { t h }$ step of the sampling optimization, we exhaustively explored all combinations of $s _ { k _ { y _ { i } } } , s _ { k _ { z _ { i } } } , s _ { p _ { i } }$ to identify lowest value for the cost function $o _ { i } + g _ { i } + d _ { i }$ The resulting sampling patterns for 1.22 mm acquisition (matrix size: 180×12 for ky-kz plane) and 1.09 mm acquisition (matrix size: 204×12 for ky-kz plane) are demonstrated in Fig. 2d, e and Fig. 2f. There is little overlapping and no substantial k-space gaps. The samplings are denser near k-space center with an overall random distribution.

Some experiments included an explicit navigator acquisition with 64 phase encoding lines and matching the imaging echo for phase encode direction, Ry, and echo spacing (ES).

Subjects were scanned on a Siemens 7T scanner (Siemens Magnetom, Erlangen, Germany) using a 32-channel receive coil. Written informed consent in accordance with local ethics was obtained from each subject.

Table I summarizes six experimental protocols. Images were acquired at 1.22 and 1.09 mm isotropic resolutions (180×180 and 204×204 matrix, ES=0.76 and 0.82 ms, respectively). Unless otherwise specified, acquisitions used 13 slabs, 12 slices/slab, 2 slice slab overlap, partial Fourier (PF) factor 3/4 and b=1000 s/mm .

**Experiment 1 Simulation Evaluation—**To validate the proposed sampling and reconstruction, we acquired single-slab data (12 slices) from one subject at 1.22 mm (Table I. 1A) and 1.09 mm (Table I. 1B). Fully sampled reference data with $b = 1000\  s/mm ^2$ were reconstructed from three scans (each with $R _ { y } { = } 3$ and the conventional sampling, phase error-corrected using the 2D navigator) with 0, 1, and $2 \Delta k _ { y }$ shift. Realistic phase-corrupted multi-shot data were simulated by multiplying the reference data with one set of navigator phase maps followed by applying the shot sampling masks.

Using the fully sampled dataset, we conducted the following experiments to evaluate our sampling and reconstruction:

<u>Exp 1.1</u>: we evaluated conventional and Self-nav CAIPI sampling (Fig. 2e, f).

<u>Exp 1.2</u>: we simulated three sub-optimal samplings by solving Eq. 11 (i) without the overlap constraint $o _ { i } ( \mathrm { i . e . } , g _ { i } + d _ { i }$ is minimized subject to $d _ { i }   \leq   d _ { \operatorname* { m a x } } ) ;$ (ii) without the k-space gap constraint $g _ { i } ( \mathrm { i . e . , } o _ { i } + d _ { i }$ is minimized subject to $d _ { i } { \leq }$ $d _ { \mathrm { m a x } } ) ;$ (iii) without the self-navigation performance constraint $d _ { i } ( \mathrm { i . e . , } o _ { i } + g _ { i }$ is minimized), and evaluated the reconstructed images.

<u>Exp 1.3</u>: we simulated Self-nav CAIPI sampling with and without the use of a non-blipped kz=0 shot and investigated the impact of including the magnitude constraint $\left| \left| \hat { \boldsymbol { x } } - \boldsymbol { F } \boldsymbol { \mathrm { m } } ^ { \prime } \boldsymbol { \Phi } ^ { k   -   1 } \right| \right| _ { 2 } ^ { 2 }$ in Eq. 20.

<u>Exp 1.4</u>: we compared our method with a previously proposed self-navigation method by Moeller et al. [9] (entitled “Self-nav Conventional”).

<u>Exp 1.5</u>: we investigated the contribution of shot and coil dimension in our SLR reconstruction and implemented SLR only leveraging redundancy across shots (i.e., coil-combined SLR) or coils; we also selected 16-coil data from our 32-coil data to evaluate the performance of our method when fewer coils are available.

**Experiment 2 SNR Evaluation with Matched TR—**To quantitatively evaluate SNR, we acquired data from three subjects using conventional (Table I. 2A) and Self-nav CAIPI sampling (Table I. 2B) with matched TE and TR. To evaluate the accuracy of phase map estimation, navigators were also acquired. Diffusion weighting along the readout, phase, and slice directions was evaluated, each with twelve repetitions.

**Experiment 3 SNR Efficiency Evaluation with Optimal TR—**To quantitatively compare the SNR efficiency, we acquired data in four subjects with conventional (with navigators, Table I. 3A) and Self-nav CAIPI (without navigators, Table I. 3B) sampling, with different TR optimized for each scan. Diffusion weighting was along readout with twelve repetitions.

**Experiment 4 DTI Comparison—**To compare DTI results, we acquired data in two subjects with 16 diffusion encoding directions with the conventional sampling (with navigators, Table I. 4A) and the Self-nav CAIPI sampling (without navigators, Table I. 4B). The two b=0 images were acquired along opposite phase encoding directions (1 blip-up and 1 blip-down) using conventional rectangular sampling.

**Experiment 5 High-b-value Protocol—**To demonstrate higher b-values, we acquired data from one subject with the conventional sampling (Table I. 5A, C) and the Self-nav CAIPI sampling (Table I. 5B, D) (both with navigators) at b=2000 s/mm  (Table I. 5A, B) and b=3000 s/mm2 (Table I. 5C, D).

**Experiment 6 Tractography Protocol—**To demonstrate tractography analysis, we acquired data in one subject with Self-nav CAIPI sampling and 48 diffusion directions along with 6 b=0 images (3 blip-up and 3 blip-down) (Table I. 6).

## B Reconstruction details

The image reconstruction was conducted in MATLAB 2021a (Mathworks, Natick, MA, USA). The SPIRiT kernels $G _ { k _ { z } 0 }$ and $G _ { k _ { z } 0 }$ were trained using a whole-brain gradient echo coil calibration scan (\~1 min acquisition time). To train $G _ { k _ { z } 0 } ,$ the calibration data for each slab were Fourier transformed along the slice direction, and the central kz=0 plane data were used. The kz=0 coil sensitivity in Eq. 21 was estimated from the same data employed to train $G _ { k _ { z } 0 }$ using ESPIRiT [25]. To obtain $G _ { s l a b s }$ the same calibration data was Fourier transformed along kx, and $G _ { s l a b }$ was trained for each ky-kz plane. All 32-coil k-space data were compressed to 8 coils [26].

For the 3D data reconstruction in Eq. 22, the k-space data were first Fourier transformed along kx followed by reconstruction performed for each ky-kz plane using the SPIRiT kernel $G _ { s l a b \cdot }$ The reconstructed 2D images were concatenated along the readout direction to form the whole image volume. The kernel sizes for $G _ { k _ { z } 0 }$ and $G _ { s l a b }$ were both set to 5×5. The kernel size $W _ { H }$ for constructing $H ( \hat { x } )$ was set to 10 (i.e., 10×10 kernel). The hyperparameters $\lambda _ { 1 } ,$ $\lambda _ { 2 } , \lambda _ { 4 } , \beta$ were empirically selected as 1, 1e-4, 1e-4, 10, respectively. The SVD thresholding for solving Eq. 18 was performed by retaining the largest N singular values and their corresponding vectors, where $N = w _ { H } ^ { 2 }$ (i.e., N=100 in this study). The ADMM iteration number was set to 50. The CG iteration numbers for solving Eqs. 20 and 22 were both set to 30.

The 2D navigator images were reconstructed with 2D GRAPPA. Because the phase variations are expected to be spatially smooth [10], the navigator images were filtered by a k-space Hamming window of size 32×32 to reduce noise. The phase images were extracted as an estimation of motion induced phase errors. The SLR estimated $\phi _ { d }$ were also filtered using the same Hamming window for the reconstruction in Eq. 22.

In Exp 1.4, the implementation of “Self-nav Conventional” followed the steps detailed in [9], except a stronger Gaussian filter with $\sigma   =   2 0$ was used in the final step to eliminate the high-frequency noise in the estimated phase map.

In Exp 1.5, for the coil-combined SLR, the multi-coil k-space data were combined using the kz=0 coil sensitivity map. The forward model, cost function, and construction of H(x) followed the original 2D SLR configuration [11]. For the SLR only leveraging coil redundancy, the construction of H(x) and the optimization of Eq. 14 were conducted in a shot-by-shot manner. Both methods used the ADMM optimization with the same parameters as mentioned previously. The 16-coil data were selected from the original 32-coil data using a greedy search, with the aim of finding a combination of 16 coils that closely matched the combined profile of all 32. At each step of the search, the mean absolute error between the sum-of-squares of the sensitivity maps from the selected coils and those from the full 32 coils was minimized.

The optimized sampling patterns and the codes for sampling optimizations and reconstructions are openly available at: [https://github.com/liziyu0929/Self-nav\_CAIPI](https://github.com/liziyu0929/Self-nav_CAIPI).

## C Image analysis

Image post-processing was conducted using the FMRIB Software Library (FSL) [27] unless indicated otherwise. For Exp. 1, the reconstructed images from different methods were evaluated by calculating normalized root mean squared error (NRMSE) with the fully sampled ground truth data. For Exp. 2, 3, and 5, the whole-brain diffusion-weighed data were obtained by directly combining multiple slabs and averaging the overlapped slices. The SNR and SNR efficiency were calculated using the multi-repetition DWIs acquired in Exps. 2 and 3. To mitigate the impact of subject motion on SNR evaluation, all multi-repetition data were co-registered to the first repetition using “flirt” [28] with 6 degrees of freedom and trilinear interpolation. An interim mean image was computed by averaging all co-registered data, and the two volumes with the highest NRMSE with respect to this interim mean image were discarded to reduce motion contamination. The remaining ten-repetition data, denoted as $S _ { 1 0 } ,$ were used for SNR calculation. The voxel-wise SNR map was calculated as mean( $( S _ { 1 0 } ) . / \mathrm { s t d } ( S _ { 1 0 } )   ( . )$ denotes the element-wise division). The SNR efficiency (i.e., SNR per unit time) was calculated as $S N R / { \sqrt { T R } }$ . The mean SNR and SNR efficiency were then calculated by taking the mean of the SNR and SNR efficiency maps within a brain mask, respectively.

For DTI and tractography experiments (Exp. 4 and 6), slab combination and correction for slab saturation artifacts were performed for the diffusion data using nonlinear inversion of slab profile encoding (NPEN) [29]. Whole-brain images were corrected for Gibbs ringing [30]. A whole-brain field map was estimated using blip-reversed b=0 image volumes using “topup” [31], which was then input to “eddy” [32] along with all diffusion data to correct for off-resonance distortions, eddy current effects, and subject motion. The diffusion analyses were conducted in the native diffusion space. For Exp. 4, the diffusion tensor model fitting was performed using “dtifit”. For Exp. 6, white matter tractography was performed using “autoPtx” [33] including probabilistic model fit “bedpostx” and probabilistic tractography “probtrackx”.

## IV Results

Fig. 4 demonstrates the image reconstruction results from the simulation data. For conventional sampling, the reconstructed images without phase error correction suffer from severe artifacts and exhibit high NRMSE (Fig. 4, iii). Employing navigator phase maps leads to significantly better image quality but requires additional scan time (Fig. 4, ii). In contrast, our proposed self-navigated approach avoids the necessity for navigators while achieving comparable efficacy in phase error correction with conventional navigated acquisition (Fig. 4, v). The optimized Self-nav CAIPI sampling produces similar image quality with navigator phase (Fig. 4, iv) and SLR-estimated phase (Fig. 4, v), demonstrating the robust phase variance estimation of the self-navigated approach. The residual maps exhibit random-noiselike error (Fig. 4b, d, iv, v) without anatomical structure, likely due to the pseudo-random sampling patterns.

The image reconstruction performance of the proposed method depends on the accuracy of the motion-induced phase variation maps. As show in Fig. 5, using the proposed SPIRiT SLR reconstruction, the estimated phase maps are highly similar to the ground truth phase maps with consistent spatial patterns for all shots, confirming the accuracy of our method’s motion induced phase error estimations.

Fig. 6 demonstrates the contribution of each constraint within our sampling optimization framework. The absence of the overlap constraint (o<sub>i</sub>) results in a sampling pattern with significant overlap (Fig. 6a), leading to higher NRMSE in the reconstructed images (Fig. 6d, e, iii). Omitting the k-space gap constraint (g<sub>i</sub>) produces sampling patterns with large gaps (Fig. 6b), exacerbating residual artifacts in the reconstructed images (Fig. 6d, e, iv). Removing the self-navigation performance constraint (d<sub>i</sub>) yields a uniform sampling pattern with little overlap (Fig. 6c). However, the reconstructed images exhibit slightly stronger aliasing and higher NRMSE (Fig. 6d, e, v) compared to Self-nav CAIPI, suggesting limitations in accurately estimating 2D phase maps due to insufficient low-frequency information contained in the self-navigation points of each shot.

Fig. 7 illustrates the impact of including the shot traversing the kz=0 plane. When the kz=0 traversing shot is replaced with another CAIPI shot obtained from greedy search in Eq. 11, the SLR reconstruction produces a less accurate phase map (Fig. 7b, iv) with a slower convergence (Fig. 7c). The lower phase accuracy affects the multi-shot reconstruction performance, leading to a higher reconstruction error (Fig. 7a, iv). Having the magnitude constraint $\left| \left| \hat { x } - F m ^ { \prime } \; \Phi ^ { k   -   1 } \; \right| \right| _ { 2 } ^ { 2 }$ in Eq. 20 is beneficial for further accelerating the convergence (Fig. 7c).

The proposed method achieves better self-navigation performance than the previous method proposed by Moeller et al. [9] (Fig. 8). Although their method provides improved image quality compared to the uncorrected image (Fig. 8, ii vs. Fig. 8, iv), its estimated phase map does not accurately capture the phase variation (Fig. 8c, ii), presumably due to the strong smoothing filter used to suppress the high-frequency noise from shots covering the peripheral k-space in conventional sampling. Self-nav CAIPI produces more accurate phase maps and image reconstruction with substantially lower NRMSE (Fig. 8, iii).

The inclusion of both shot and coil dimensions benefits the SLR reconstruction (Fig. 9). Without leveraging shared information across shots, the SLR fails to estimate a reliable 2D phase map due to the high under-sampling factor of the self-navigation points for each shot (see Fig. 2d), and the image reconstruction is contaminated by the phase error (Fig. 9, v). Utilizing the redundancy across shots substantially benefits the SLR (Fig. 9, iv), while exploiting both shot and coil dimensions further improves the phase estimation accuracy, leading to a better image reconstruction (Fig. 9, ii). Notably, our method demonstrates robustness when using only 16-coil data (Fig. 9, iii), highlighting its compatibility with receive RF coils consisting of fewer channels.

Our method works well on prospectively acquired in-vivo data (Fig. 10). While the conventional method exhibits significant image artifacts when navigators are not acquired (Fig. 10a, ii, iii), our proposed self-navigated method achieves similar image reconstruction results using either navigator phase maps or SLR estimated phase maps (Fig. 10b). Notably, the navigator acquired phase map and estimated phase map exhibit high consistency (Fig. 10c).

The impact of the kz=0 traversal shot on reconstruction is notably evident in the in-vivo experiment (Fig. 11). Comparing reconstructions using the same amount of data from 11 shots, excluding the last CAIPI shot leads to a more accurate reconstruction (Fig. 11, ii) compared to exclusion of the kz=0 shot (Fig. 11, iii), indicating the importance of the kz=0 shot for precise 2D phase map estimation. Remarkably, removal of the last CAIPI shot does not significantly compromise image quality (Fig. 11, ii) thanks to the sampling optimization based on the greedy search framework.

Our proposed method exhibits robust performance along different diffusion encoding directions (Fig. 12). When acquired with the same TR, the self-navigated method (Fig. 12d) produces SNR values comparable to the conventional navigated method (Fig. 12a), even along the slice selection diffusion encoding direction (Fig. 12, iii) where motion-induced phase variance is most significant [7]. Notably, the SNR values obtained from our self-navigated method are substantially higher than those from conventional sampling without phase error correction and even marginally higher than those from navigated Self-nav CAIPI sampling. This could be attributed to the higher resolution of SLR reconstructed phase maps compared to navigators (64 phase encoding lines acquired) which may fail to capture high-frequency phase changes in certain cases (i.e., larger motions). The group-level SNR values for three subjects (Exp. 2, Table II) are consistent with the findings depicted in Fig. 12.

Removing the navigator acquisition can shorten TR, leading to an improved SNR efficiency. With the TR reduction, the SNR obtained from the self-navigated method is slightly lower compared to the conventional navigated method (Fig. 13, i), as would be expected due to the reduced T1 recovery. For the four subjects scanned in Exp. 3, the group-level SNR values (mean ± std) are 11.70 ± 0.74 and $1 1 . 1 8 \pm 0 . 4 1$ for the conventional and proposed method, respectively. In terms of SNR efficiency, the group-level results for the conventional and proposed methods are 6.25 ± 0.39 and $7 . 2 2 \pm 0 . 2 6 ,$ respectively. The self-navigated method improves SNR efficiency by 15.5% compared to the conventional method.

The self-navigated method enables high-quality DTI within a shorter scan time (Fig. 13, ii). Our method obtained the DTI maps within 8.6 minutes (Fig. 13b, ii), with comparable SNR to the conventional method requiring 12.6 minutes (Fig. 13a, ii). By eliminating the navigator acquisition, we save 31.7% of the total scan time without noticeable loss in image quality.

Fig. 14 demonstrates the performance of our method at higher b-values, a scenario where the diffusion data have lower SNR and are more sensitive to motion-induced phase errors. The Self-nav CAIPI sampling with SLR estimated phase maps (Fig. 14, iii) produces similar results to conventional rectangular sampling (Fig. 14, i) and Self-nav CAIPI sampling with navigator phase maps (Fig. 14, ii). The SLR estimated phase maps (Fig. 14, v) are highly similar to the navigator phase maps (Fig. 14, iv), even at high b-values (e.g., b=3000 s/mm2).

This result demonstrates the robustness of the proposed sampling and reconstruction method at high b-values.

Fig. 15 demonstrates whole-brain tractography results using the proposed self-navigated method, with 14 tracts illustrated in coronal and sagittal views. The data acquired with the proposed method support the delineation of major fiber bundles.

## Discussion

In this work, we propose a novel acquisition and reconstruction framework that extends 2D SLR-based phase correction [11, 12, 14] to 3D multi-slab diffusion MRI to eliminate the need for acquiring navigators. Each shot of our Self-nav CAIPI sampling intersects with the central kz=0 plane, providing self-navigation points. The sampling is optimized for overlapping, k-space gaps, and self-navigation performance using a greedy search algorithm. Self-nav CAIPI sampling allows us to leverage an SLR reconstruction method that exploits the redundancy across shots and coils to obtain a 2D phase map from self-navigation points for each shot. One shot traverses the entire kz=0 plane to provide accurate magnitude information, accelerating the convergence and improving the robustness of the reconstruction. In-vivo experiments from seven subjects validate the efficacy and robustness of our proposed method, which saves 31.7% of scan time by eliminating the navigator acquisition and achieves 15.5% higher SNR efficiency compared to conventional navigated 3D multi-slab imaging.

The SNR efficiency benefits of eliminating the navigator acquisition are more pronounced for high-field and high-resolution applications. High-field applications often face SAR constraints, necessitating longer TRs. In our baseline protocol, TR=3.5s is the minimal achievable TR to comply with SAR limits. Eliminating the $1 8 0 ^ { \circ }$ RF pulse for the navigator echo effectively reduces SAR and the required TR. On the other hand, higher resolution necessitates the acquisition of more slabs, and therefore a longer TR. For instance, a previous study which achieved 0.85 mm isotropic resolution used TR=3s at 3T [34]. In this case, eliminating navigator acquisition and shortening TR are expected to bring SNR efficiency benefits.

Our sampling design hinges on two critical considerations: optimizing for the multi-shot reconstruction and self-navigation performance (i.e., the reconstruction of kz=0 plane). We developed an optimization framework to determine the optimal sampling pattern using a shot-by-shot greedy search. Given the substantial parameter space (with $s _ { k _ { z } }   \in   [ 0 , 5 ] ,   s _ { k _ { y } }   \in   [ 0 , 2 ] ,   s _ { y }   \in   [ 0 ,   1 1 ] )$ , conducting a global search across 11 shots would involve evaluating $( 6 \times 3 \times 1 2 ) ^ { 1 1 } \approx 4 . 7 8 \times 1 0 ^ { 2 5 }$ sampling patterns. Our greedy search approach significantly reduces the search space to $6 \times 3 \times 12 \times 11 = 2376$ while achieving satisfactory reconstruction performance. Additionally, the uniform and random samplings may benefit compressed sensing reconstruction methods [19], indicating that adding tailored constraints in Eq. 22 may further enhance performance. Furthermore, our sampling strategy holds potential for additional acceleration by acquiring fewer shots (i.e., $N _ { s h o t } < N _ { k _ { z } } )$ without significant image quality loss (Fig. 11), as the greedy search-based sampling optimization ensures efficient k-space coverage even with fewer shots. Recent studies have similarly demonstrated that CAIPI sampling optimization can facilitate accelerated 3D multi-slab diffusion MRI [6, 35], supporting its benefits in under-sampled diffusion MRI reconstruction.

Our alternation in the sampling pattern is not expected to introduce significant addition geometric distortions or blurring compared to the conventional sampling. In our periodic sampling, the accumulations of B0 induced phase and T2\* decay along the slice direction is effectively counteracted during the kz-blip-up and kz-blip-down steps (Fig. 2d), thereby minimizing additional geometric distortions and blurring along the slice direction. Consequently, our prospectively acquired in-vivo data using Self-nav CAIPI exhibit no significant additional distortions or blurring when compared to the conventional sampling (Figs. 10, 13, 14).

Due to the limited number of self-navigation points, the acceleration factor for kz=0 reconstruction is extremely high (R=18 or 36, Fig. 2d). The substantial under-sampling factor necessitates the utilization of shared information from other shots for accurate reconstruction (Fig. 9, v). Incorporating the coil dimension exploits the inherent lowrankness between coils due to the smooth nature of coil sensitivity, thereby benefiting parallel imaging reconstruction (Fig. 9, iv) [21]. The impact is expected to be more pronounced for low-SNR in-vivo data. The shot traversing kz=0 provides an accurate magnitude estimation, reducing the unknowns from the complex image to only the phase image. This is proved beneficial for accelerating the convergence and improving the robustness of the reconstruction (Figs. 7, 11). The optimized self-navigation performance (i.e., d<sub>i</sub> in Eq. 11) ensures that each shot contains sufficient low-frequency information to produce a reliable phase map. These attributes enable robust reconstruction of 2D phase maps from limited data, even with low-SNR (e.g., high b-values, Fig. 14).

Our method outperforms the previous self-navigation method [9] (Fig. 8), which used conventional sampling and extracted a phase map from each kz plane. We found our data necessitated a stronger filter than the original work to suppress the high-frequency noise, presumably due to the larger number of kz planes per slab used in our work (12 kz vs. 8 kz). The estimated phase maps are over-smoothed and fail to accurately capture the phase variation (Fig. 8c, ii). This also highlights the intrinsic challenge to extract smooth and accurate phase maps from peripheral kz planes that encode high-frequency information, which might limit the performance and robustness of the previous method.

The SLR estimated phase maps demonstrate slightly better reconstruction performance than navigator-acquired phase maps in prospective in-vivo experiments (Fig. 8, Table II). However, in Exp. 1, the structured low-rank reconstruction exhibits slightly higher NRMSE compared to navigated reconstruction (Fig. 4). This is presumably because in Exp. 1 the navigator phase maps are ground truth phase maps that were retrospectively added to phase error-free data. In prospective acquisitions, navigators contain some measurement error due to the extended echo time of their acquisition and the associated SNR loss. It has been demonstrated that reducing the resolution along the readout direction and decreasing the acceleration factor along the phase encoding direction can effectively mitigate such SNR loss and measurement error [36, 37]. Furthermore, compared to the conventional method

where the navigators are acquired with lower resolutions, our SLR reconstructed phase maps have the same resolution as the images, which might be helpful in capturing motion-induced phase variations more accurately.

The inclusion of both shot and coil dimensions contributes to the substantial size of the Hankel matrix H(x) (Fig. 3), making the current reconstruction time-consuming. Each iteration of the ADMM takes approximately 8 minutes on a 2.9 GHz Quad-Core Intel Core i7 CPU, resulting in a reconstruction time of \~7 hours for a 3D slab on a single CPU. The inclusion of the kz=0 traversing shot and the magnitude constraint $\left\| \widehat { \boldsymbol { x } } - \boldsymbol { F } \boldsymbol { m } ^ { \prime } \; \boldsymbol { \Phi } ^ { k   -   1 } \right.$ may help reduce the number of iterations without compromising the reconstructed phase map quality (Fig. 7c). Using the coil-combined SLR (i.e., “SLR – shots” in Fig. 9, iv) formulation can also effectively shorten the computation time of each iteration to 3 minutes with a slight performance compromise. Model-based deep learning reconstruction approaches [14] may also offer a promising avenue for accelerating the reconstruction process.

It is also worth noting that our method primarily addresses phase error induced by physiological motions such as respiration and cardiac pulsations. Additional considerations are necessary to address larger-scale motions. For example, inter-shot bulk motions violate the assumption of the SLR that the underlying kz=0 magnitude images are consistent across different shots. Recent advances [38] which integrate rigid motion compensation into SLR hold promises in addressing such motions without acquiring navigators. However, for largescale motion particularly along the slice direction, the 2D phase maps might be no longer sufficient for accurately capturing the motion. In this case, data rejection and reacquisition [39] or prospective motion correction methods [40] should be considered.

## VI Conclusion

We present a novel acquisition and reconstruction framework that eliminates the requirement for navigator acquisition in high-resolution 3D multi-slab diffusion MRI. It effectively shortens the TR and reduces SAR, enhancing scan efficiency and safety, and permitting the use of better RF pulses. The effectiveness of our method is evident in high-fidelity fast DTI and tractography and can be explored in more applications.

## References

[1]. Miller KL, et al. Diffusion imaging of whole, post-mortem human brains on a clinical MRI scanner. Neuroimage. 2011; 57 (1) 167–181. DOI: 10.1016/j.neuroimage.2011.03.070 [PubMed: 21473920]

[2]. McNab JA, et al. Surface based analysis of diffusion orientation for identifying architectonic domains in the in vivo human cortex. Neuroimage. 2013; 69: 87–100. DOI: 10.1016/ j.neuroimage.2012.11.065 [PubMed: 23247190]

[3]. Frost R, Miller KL, Tijssen RH, Porter DA, Jezzard P. 3D Multi-slab diffusion-weighted readoutsegmented EPI with real-time cardiac-reordered k-space acquisition. Magnetic resonance in medicine. 2014; 72 (6) 1565–1579. [PubMed: 24347093]

[4]. Wu W, et al. High-resolution diffusion MRI at 7T using a three-dimensional multi-slab acquisition. NeuroImage. 2016; 143: 1–14. DOI: 10.1016/j.neuroimage.2016.08.054 [PubMed: 27570110]

[5]. Engström M, Skare S. Diffusion-weighted 3D multislab echo planar imaging for high signal-to-noise ratio efficiency and isotropic image resolution. Magnetic resonance in medicine. 2013; 70 (6) 1507–1514. [PubMed: 23359357]

[6]. Li Z, et al. Sampling strategies and integrated reconstruction for reducing distortion and boundary slice aliasing in high-resolution 3D diffusion MRI. Magnetic Resonance in Medicine. 2023; 90 (4) 1484–1501. DOI: 10.1002/mrm.29741 [PubMed: 37317708]

[7]. Miller KL, Pauly JM. Nonlinear phase correction for navigated diffusion imaging. Magnetic Resonance in Medicine: An Official Journal of the International Society for Magnetic Resonance in Medicine. 2003; 50 (2) 343–353. [PubMed: 12876711]

[8]. Butts K, de Crespigny A, Pauly JM, Moseley M. Diffusion-weighted interleaved echo-planar imaging with a pair of orthogonal navigator echoes. Magnetic resonance in medicine. 1996; 35 (5) 763–770. [PubMed: 8722828]

[9]. Moeller S, et al. Self-navigation for 3D multishot EPI with data-reference. Magnetic resonance in medicine. 2020; 84 (4) 1747–1762. DOI: 10.1002/mrm.28231 [PubMed: 32115756]

[10]. Chen, N-k; Guidon, A; Chang, H-C; Song, AW. A robust multi-shot scan strategy for high-resolution diffusion weighted MRI enabled by multiplexed sensitivity-encoding (MUSE). Neuroimage. 2013; 72: 41–47. DOI: 10.1016/j.neuroimage.2013.01.038 [PubMed: 23370063]

[11]. Mani M, Jacob M, Kelley D, Magnotta V. Multi - shot sensitivity-encoded diffusion data recovery using structured low-rank matrix completion (MUSSELS). Magnetic resonance in medicine. 2017; 78 (2) 494–507. DOI: 10.1002/mrm.26382 [PubMed: 27550212]

[12]. Mani M, Aggarwal HK, Magnotta V, Jacob M. Improved MUSSELS reconstruction for highresolution multi-shot diffusion weighted imaging. Magnetic resonance in medicine. 2020; 83 (6) 2253–2263. DOI: 10.1002/mrm.28090 [PubMed: 31789440]

[13]. Markovsky I. Structured low-rank approximation and its applications. Automatica. 2008; 44 (4) 891–909.

[14]. Aggarwal HK, Mani MP, Jacob M. MoDL-MUSSELS: model-based deep learning for multishot sensitivity-encoded diffusion MRI. IEEE transactions on medical imaging. 2019; 39 (4) 1268–1277. DOI: 10.1109/TMI.2019.2946501 [PubMed: 31603819]

[15]. Liao C, et al. Distortion-free, high-isotropic-resolution diffusion MRI with gSlider BUDA-EPI and multicoil dynamic B0 shimming. Magnetic resonance in medicine. 2021; 86 (2) 791–803. DOI: 10.1002/mrm.28748 [PubMed: 33748985]

[16]. Liao C, et al. High-fidelity mesoscale in-vivo diffusion MRI through gSlider-BUDA and circular EPI with S-LORAKS reconstruction. NeuroImage. 2023; 275 120168 doi: 10.1016/ j.neuroimage.2023.120168 [PubMed: 37187364]

[17]. Breuer FA, et al. Controlled aliasing in volumetric parallel imaging (2D CAIPIRINHA). Magnetic Resonance in Medicine: An Official Journal of the International Society for Magnetic Resonance in Medicine. 2006; 55 (3) 549–556. [PubMed: 16408271]

[18]. Lustig M, Pauly JM. SPIRiT: iterative self-consistent parallel imaging reconstruction from arbitrary k-space. Magnetic resonance in medicine. 2010; 64 (2) 457–471. DOI: 10.1002/ mrm.22428 [PubMed: 20665790]

[19]. Seeger M, Nickisch H, Pohmann R, Schölkopf B. Optimization of k-space trajectories for compressed sensing by Bayesian experimental design. Magnetic Resonance in Medicine: An Official Journal of the International Society for Magnetic Resonance in Medicine. 2010; 63 (1) 116–126. [PubMed: 19859957]

[20]. Murphy M, Alley M, Demmel J, Keutzer K, Vasanawala S, Lustig M. Fast \$\ell\_1 \$-SPIRiT compressed sensing parallel imaging MRI: scalable parallel implementation and clinically feasible runtime. IEEE transactions on medical imaging. 2012; 31 (6) 1250–1262. DOI: 10.1109/ TMI.2012.2188039 [PubMed: 22345529]

[21]. Shin PJ, et al. Calibrationless parallel imaging reconstruction based on structured low - rank matrix completion. Magnetic resonance in medicine. 2014; 72 (4) 959–970. DOI: 10.1002/ mrm.24997 [PubMed: 24248734]

[22]. Griswold MA, et al. Generalized autocalibrating partially parallel acquisitions (GRAPPA). Magnetic Resonance in Medicine: An Official Journal of the International Society for Magnetic Resonance in Medicine. 2002; 47 (6) 1202–1210. [PubMed: 12111967]

[23]. Boyd S, Parikh N, Chu E, Peleato B, Eckstein J. Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends® in Machine learning. 2011; 3 (1) 1–122.

[24]. Chen X, Wu W, Chiew M. Improving robustness of 3D multi-shot EPI by structured low-rank reconstruction of segmented CAIPI sampling for fMRI at 7T. NeuroImage. 2023; 267 119827 doi: 10.1016/j.neuroimage.2022.119827 [PubMed: 36572131]

[25]. Uecker M, et al. ESPIRiT—an eigenvalue approach to autocalibrating parallel MRI: where SENSE meets GRAPPA. Magnetic resonance in medicine. 2014; 71 (3) 990–1001. DOI: 10.1002/mrm.24751 [PubMed: 23649942]

[26]. Zhang T, Pauly JM, Vasanawala SS, Lustig M. Coil compression for accelerated imaging with Cartesian sampling. Magnetic resonance in medicine. 2013; 69 (2) 571–582. DOI: 10.1002/ mrm.24267 [PubMed: 22488589]

[27]. Jenkinson M, Beckmann CF, Behrens TE, Woolrich MW, Smith SM. Fsl. Neuroimage. 2012; 62 (2) 782–790. [PubMed: 21979382]

[28]. Jenkinson M, Smith S. A global optimisation method for robust affine registration of brain images. Medical image analysis. 2001; 5 (2) 143–156. [PubMed: 11516708]

[29]. Wu W, Koopmans PJ, Frost R, Miller KL. Reducing slab boundary artifacts in three-dimensional multislab diffusion MRI using nonlinear inversion for slab profile encoding (NPEN). Magnetic resonance in medicine. 2016; 76 (4) 1183–1195. DOI: 10.1002/mrm.26027 [PubMed: 26510172]

[30]. Bautista T, O’Muircheartaigh Hajnal J, Donald TJ. Removal of Gibbs ringing artefacts for 3D acquisitions using subvoxel shifts. Proc Int Soc Magn Reson Med. 2021; 29 3535

[31]. Andersson JL, Skare S, Ashburner J. How to correct susceptibility distortions in spin-echo echo-planar images: application to diffusion tensor imaging. Neuroimage. 2003; 20 (2) 870–888. [PubMed: 14568458]

[32]. Andersson JL, Sotiropoulos SN. An integrated approach to correction for off-resonance effects and subject movement in diffusion MR imaging. Neuroimage. 2016; 125: 1063–1078. DOI: 10.1016/j.neuroimage.2015.10.019 [PubMed: 26481672]

[33]. De Groot M, et al. Improving alignment in tract-based spatial statistics: evaluation and optimization of image registration. Neuroimage. 2013; 76: 400–411. DOI: 10.1016/ j.neuroimage.2013.03.015 [PubMed: 23523807]

[34]. Chang H-C, et al. Human brain diffusion tensor imaging at submillimeter isotropic resolution on a 3 Tesla clinical MRI scanner. Neuroimage. 2015; 118: 667–675. DOI: 10.1016/ j.neuroimage.2015.06.016 [PubMed: 26072250]

[35]. Lee C-Y, Mani M. 2D CAIPI accelerated 3D multi-slab diffusion weighted EPI combined with qModeL reconstruction for fast high resolution microstructure imaging. Magnetic Resonance Imaging. 2024; 111: 57–66. DOI: 10.1016/j.mri.2024.04.003 [PubMed: 38599504]

[36]. Dai E, et al. The effects of navigator distortion and noise level on interleaved EPI DWI reconstruction: a comparison between image-and k-space-based method. Magnetic Resonance in Medicine. 2018; 80 (5) 2024–2032. [PubMed: 29569741]

[37]. Dai E, Liu S, Guo H. High-resolution whole-brain diffusion MRI at 3T using simultaneous multi-slab (SMSlab) acquisition. NeuroImage. 2021; 237 118099 [PubMed: 33940144]

[38]. Chen X, Wu W, Chiew M. Motion compensated structured low-rank reconstruction for 3D multi-shot EPI. Magnetic Resonance in Medicine. 2024; 91 (6) 2443–2458. [PubMed: 38361309]

[39]. Porter DA, Heidemann RM. High resolution diffusion-weighted imaging using readout - segmented echo - planar imaging, parallel imaging and a two - dimensional navigator - based reacquisition. Magnetic Resonance in Medicine: An Official Journal of the International Society for Magnetic Resonance in Medicine. 2009; 62 (2) 468–475. [PubMed: 19449372]

[40]. Maclaren J, Herbst M, Speck O, Zaitsev M. Prospective motion correction in brain imaging: a review. Magnetic resonance in medicine. 2013; 69 (3) 621–636. [PubMed: 22570274]

![](images/page_20_image_4.jpg)

Fig. 1. Comparison between conventional navigated 3D multi-slab imaging (a) and the proposed self-navigated imaging framework (b). In the conventional approach (a), phase information is obtained from a separately acquired 2D navigator. In contrast, the proposed method (b) extracts shot phase directly from the imaging data using a novel acquisition and reconstruction framework, eliminating the need for acquiring a separate navigator.

![](images/page_21_image_2.jpg)

![](images/page_21_image_5.jpg)

## Fig 2. K-space sampling optimization.

The basic shape of one shot of the proposed extended CAIPI sampling (a), the illustration of sampling parameters: kz shift sk (b) and periodic shift $s _ { p }$ (c). Note the parallel imaging acceleration along the phase encoding direction (ky) is not illustrated in (a-c) for simplicity, and acceleration factor=3 is used in (d-f). The intersections with central kz=0 plane (self-navigation points) are marked in dark blue (a-c). The parameter d which denotes the shortest distance between self-navigation points and the ky-kz center is also illustrated in (a). The dashed boxes indicate one period of the periodic sampling (a, c). The first 4 shots of resulting sampling patterns for 1.22 mm acquisition are plotted in yellow (kz=0 traversal shot), red, green, and blue, respectively (d). The overall sampling for 1.22 mm (matrix size: 180×12, e) and 1.09 mm acquisition (matrix size: 204×12, f) from the proposed sampling optimization are demonstrated. The non-overlapped and overlapped points are marked in gray and white, respectively.

![](images/page_22_image_4.jpg)

Fig. 3. The block-Hankel matrix for the kz=0 plane reconstruction leverages the low-rank properties in both coil and shot dimensions.

The sampled lines represent the self-navigation points in the kz=0 $\mathrm { k z { = } 0 }$ plane, reflecting the under-sampling without the parallel imaging acceleration. The actual sampling includes an additional parallel imaging acceleration factor=3, resulting in a threefold increase in the overall under-sampling factor.

![](images/page_23_image_4.jpg)

Fig. 4. Image reconstruction results from the simulation experiment. Retrospectively under-sampled images from Simulation Evaluation (Exp. 1.1, slab-center slices) are shown, reconstructed using: conventional sampling with ground truth phase maps (ii), conventional sampling without phase error correction (iii), self-navigated CAIPI sampling with ground truth phase maps (iv), and self-navigated CAIPI sampling with structured low-rank estimated phase maps (v), and at 1.22 mm (a) and 1.09 mm (c) isotropic resolutions, with residual maps (b and d) showing difference with the ground truth. The normalized root mean squared errors (NRMSE) of the entire slab are listed.

![](images/page_24_image_4.jpg)

Fi 5 Phase ma estimation from the simulation ex eriment Fig. 5. Phase map estimation from the sin tlon exp Iment.

The ground truth phase maps (a) and structured low-rank (SLR) estimated phase maps (without filtering) from the proposed method (b) are shown for different shots of the simulated data from Simulation Evaluation (Exp. 1.1) at 1.22 mm isotropic resolutions. The phase of the shot traversing the entire kz=0 is subtracted from all shots to eliminate the phase offsets, effectively demonstrating the motion induced phase variations across shots (11 shots demonstrated).

![](images/page_25_image_4.jpg)

Fig. 6. Evaluation of sampling optimization.

Samplings for 1.22 mm acquisition are obtained by optimizing the cost function in Eq.11 without overlap constraint $o _ { i } ( \mathbf { a } )$ , k-space gap constraint $g _ { i } ( \mathbf { b } ) ,$ and self-navigation performance constraint $d _ { i } ( \mathbf { c } )$ . Images (d) from Simulation Evaluation (Exp. 1.2, a slabboundary slice) are under-sampled using the Self-nav CAIPI sampling (ii) and the three samplings in a-c (iii-v) and reconstructed with structured low-rank estimated phase maps, with residual maps (e) showing the difference with the ground truth.

![](images/page_26_image_4.jpg)

Fig. 7. Impact of including the shot traversing the kz=0 plane.

Retrospectively under-sampled images (a) and 2D phase maps (without filtering) (b) of one shot at 1.22 mm isotropic resolution from Simulation Evaluation (Exp. 1.3, a slab-center slice) are shown. Reconstructions using the proposed structured low-rank (SLR) (ii), SLR without the magnitude constraint $\left| \left| \hat { x } - F m ^ { \prime } \; \Phi ^ { k   -   1 } \; \right| \right| _ { 2 } ^ { 2 }$ in Eq. 20 but with kz=0 shot data (iii) and SLR without the kz=0 shot (substituted with a greedy-searched CAIPI shot) (iv) are compared. The mean absolute error (MAE) of phase maps of all shots within the brain mask

are provided. The phase MAE plot of different SLR strategies at different ADMM iterations is also shown to demonstrate the convergence of the optimization (c).

![](images/page_28_image_4.jpg)

Fig. 8. Comparison of self-navigation methods.

Retrospectively under-sampled images (a), residual maps to ground truth (b), and estimated 2D phase maps of one shot (c) at 1.22 mm isotropic resolution from Simulation Evaluation (Exp. 1.4, a slab-center slice) from the method proposed by Moeller et al. [9] (entitled “Self-nav Conventional”, ii), our proposed method (Self-nav CAIPI, iii), and the conventional sampling without phase error correction (iv) are shown.

![](images/page_29_image_4.jpg)

## Fig. 9. Comparison of different reconstruction configurations.

Reconstruction of retrospectively under-sampled data (a), residual maps to the ground truth (b), and estimated 2D phase maps (without filtering) of one shot (c) at 1.22 mm isotropic resolution from Simulation Evaluation (Exp. 1.5, a slab-boundary slice) are shown. The 2D phase maps are reconstructed using the proposed structured low-rank (SLR) (ii), the proposed SLR with data from 16 coils (selected from 32 coils) (iii), SLR only leveraging redundancy across shots, i.e., coil-combined SLR (SLR-shots, iv), and SLR only leveraging redundancy across coils (SLR-coils, v). Note for SLR with data from 16 coils, the residual map and NRMSE are calculated based on the 16-coil fully sampled data.

![](images/page_30_image_4.jpg)

In-vivo diffusion weighted (diffusion encoding along the slice selection direction) images at 1.09 mm isotropic resolution of a representative subject from Exp. 2 are shown. Reconstruction using conventional rectangular sampling with (a, i) and without navigator (a, ii), and using Self-nav CAIPI sampling with explicitly acquired (b, i) and SLR estimated navigator (b, ii) are compared. The difference maps (iii) between i and ii are also presented. Additionally, the explicitly acquired and SLR estimated navigator phase map of a representative shot of Self-nav CAIPI sampling, along with their difference, are displayed (c).

![](images/page_32_image_4.jpg)

Fig. 11. Impact of the kz=0 shot in the in-vivo experiment. In-vivo diffusion weighted (diffusion encoding along the slice selection direction) images acquired using Self-nav CAIPI sampling at 1.09 mm isotropic resolution of a representative subject from Exp. 2 are shown (a). Images reconstructed using the proposed structured low-rank (SLR) using data from all 12 shots (i), data excluding the last CAIPI shot (ii), and data excluding the kz=0 shot (iii) are compared, with residual maps (b) showing the difference with the 12-shot reconstruction.

![](images/page_33_image_4.jpg)

Fig. 12. SNR maps of different diffusion encoding directions. The SNR maps for diffusion-weighted images (1.09 mm isotropic resolution) along readout (i), phase encoding (ii), and slice selection (iii) diffusion encoding directions from conventional and Self-nav CAIPI acquisition with the same TR of a representative subject from Exp. 2 are demonstrated. Four acquisition and reconstruction methods are compared: (a) conventional rectangular sampling and reconstruction with navigator phase maps. (b) conventional rectangular sampling and reconstruction without phase error correction. (c) Self-nav CAIPI acquisition and reconstruction with navigator phase maps. (d) Self-nav

CAIPI acquisition and reconstruction with structured low-rank estimated phase maps (d). The mean SNR calculated within a brain mask for this subject is listed.

![](images/page_35_image_4.jpg)

Fig. 13. SNR ffi i y d DTI p i . e c enc an com ar sons

The comparison of SNR maps (Exp. 3, i) and DTI results (Exp. 4, ii, 1.09 mm isotropic resolution) of a representative subject is presented. The SNR maps and DTI results are obtained using the conventional navigated method (a) and the proposed self-navigated method (b). The whole-brain SNR values (calculated within a brain mask) for this subject are listed. Notably, the proposed method has a shorter TR by eliminating navigator acquisition.

![](images/page_36_image_4.jpg)

Fig. 14. Results at high b-values.

Diffusion-weighted images (1.09 mm isotropic resolution, diffusion encoding along readout) reconstructed using conventional sampling with navigator (i), Self-nav CAIPI sampling with navigator (ii), and Self-nav CAIPI sampling with structured low-rank estimated phase maps (iii) at $b = 2000\  s/mm ^2$ (a) and $3000\; s/mm ^2$ (b) from Exp. 5 are shown. The phase maps of one representative shot for Self-nav CAIPI sampling from the navigator (iv) and the proposed structured low-rank (SLR) reconstruction (v) are also demonstrated.

![](images/page_37_image_4.jpg)

Coronal Forceps major and minor Corticospinal tract Acoustic radiation Medial lemniscus Middle cerebella peduncle Superior thalamic radiation

Sagittal Cingulum bundle (gyrus) Uncinate fasciculus Inferior fronto-occipital fasciculus Cingulum bundle (parahippocampal Superior longitudinal fasciculus Inferior longitudinal fasciculus Anterior thalamic radiation Posterior thalamic radiation

The binarized tractography (threshold: 0.01) results obtained from 48-direction diffusion data at 1.09 mm isotropic resolution using our proposed method from Exp. 6 are presented. Fourteen tracts are illustrated in coronal and sagittal views.

**Fig. 15. Tractography results.**

Table I

ACQUISITION PARAMETERS

| Exp.# | Voxel size (mm<sup>3</sup>) | TE1 (imaging) / TE2 (navigator) / TR(ms)<sup>a</sup> | b-value(s/mm<sup>2</sup>) | #b=0/DWI<sup>b</sup> | Sampling<sup>c</sup> | Navigator | T(m<sub>ac</sub>i<sub>q</sub>n:sec) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1A | 1.22 | 82/142/2000 | 1000 | 1/3 | Conventional | Yes | 1:36 |
| 1B | 1.09 | 89/157/3500 | 1000 | 1/3 | Conventional | Yes | 2:48 |
| 2A | 1.09 | 65/133/3500 | 1000 | 0/36 | Conventional | Yes | 25:12 |
| 2B | 1.09 | 65/133/3500 | 1000 | 0/36 | Self-nav CAIPI | Yes | 25:12 |
| 3A | 1.09 | 65/133/3500 | 1000 | 0/12 | Conventional | Yes | 8:24 |
| 3B | 1.09 | 64/-/2400 | 1000 | 0/12 | Self-nav CAIPI | No | 5:46 |
| 4A | 1.09 | 65/133/3500 | 1000 | 2/16 | Conventional | Yes | 12:36 |
| 4B | 1.09 | 64/-/2400 | 1000 | 2/16 | Self-nav CAIPI | No | 8:38 |
| 5A | 1.09 | 72/140/3500 | 2000 | 0/1 | Conventional | Yes | 0:42 |
| 5B | 1.09 | 72/140/3500 | 2000 | 0/1 | Self-nav CAIPI | Yes | 0:42 |
| 5C | 1.09 | 78/146/3500 | 3000 | 0/1 | Conventional | Yes | 0:42 |
| 5D | 1.09 | 78/146/3500 | 3000 | 0/1 | Self-nav CAIPI | Yes | 0:42 |
| 6 | 1.09 | 64/-/2400 | 1000 | 6/48 | Self-nav CAIPI | No | 25:55 |

3/4 partial Fourier along phase encoding direction was applied for Exp. 2-6. The TRs of Exp. 2-6 were the shortest achievable TRs due to SAR restriction.

same diffusion encoding. In Exp. 2, 12 repetitions along three orthogonal diffusion encoding directions were obtained for SNR evaluation. In Exp. 3, 12 repetitions were acquired with a single diffusion encoding direction along readout.

The Self-nav CAIPI samplings for 1.22 mm and 1.09 mm are illustrated in Fig. 2e and f respectively. All b=0 data were acquired with the conventional rectangular sampling.

Table II

GROUP-LEVEL SNR VALUES ALONG DIFFERENT DIFFUSION ENCODING DIRECTIONS

|  | Readout | Phase encoding | Slice selection |
| --- | --- | --- | --- |
| Convectional (w/ navigator) | 11.66±1.23 | 11.33±0.37 | 11.65±0.38 |
| Conventional (w/o navigator) | 7.37±0.53 | 6.91±0.13 | 6.14±0.33 |
| Self-nav CAIPI (w/ navigator) | 11.46±0.72 | 12.46±0.45 | 10.57±0.73 |
| Self-nav CAIPI (w/ SLR navigator) | 11.95±0.60 | 13.04±0.16 | 11.43±0.81 |

The group level SNR (mean ± std) for different diffusion encoding directions for different acquisition and reconstruction methods of four subjects in Exp. 2 are compared. The highest SNR for each diffusion direction is marked in bold.