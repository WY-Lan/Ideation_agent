https://doi.org/10.1038/s43856-026-01683-7

# Quantifying cortical lesions in multiple sclerosis MRI datasets using multi-contrast post-processing and deep learning

[Check for updates](http://crossmark.crossref.org/dialog/?doi=10.1038/s43856-026-01683-7&domain=pdf)

Michael G. Dwyer<sup>1</sup> , Niels Bergsland<sup>1</sup>, Alexander Bartnik<sup>1</sup>, Dejan Jakimovski<sup>1</sup>, Samantha Noteboom<sup>2</sup>, Menno M. Schoonheim 2, Martijn D. Steenwijk<sup>2</sup>, Jinglan Pei<sup>3</sup>, David Clayton<sup>3</sup> & Robert Zivadinov 1,4

## Abstract

Background Multiple sclerosis (MS) is a chronic neurological disease affecting both white and gray matter of the central nervous system. Despite the well-established involvement of cortical lesions in MS, feasibility limitations in their visualization on typical magnetic resonance imaging (MRI) protocols prevent their evaluation in nearly all clinical trials. Recently, several post-processing methods, including synthetic contrasts and artificial intelligence (AI)-based approaches, have shown potential for enhancing cortical lesion detection on conventional MRI data. These methods have the potential to reanalyze existing clinical-trial data to answer key mechanistic questions about both MS development and about treatment effects.

Methods We sought to evaluate the feasibility of combining and extending existing methods into a unified framework for analysis using the data from the large, multicenter, phase 3 ORATORIO trial (full n = 732, age=44.6 ± 8.0; development subset n = 80, age=46.6 ± 7.1). We specifically evaluated three of the most promising of them – fluid-attenuated inversion recovery squared (FLAIR<sup>2</sup>), T1/T2 ratio, and artificial intelligence-derived double inversion recovery (AI-DIR) – and introduced a new combined contrast called multi-modal cortical lesion enhanced (MMCLE). We also harnessed transformer-based semantic segmentation to improve automated detection and delineation of these lesions.

Results At baseline, we detected 14.8 + /−20.72 lesions per participant, with 86.0% true positive rate and 8.4% false positive rate across subjects for blinded MMCLE, using simultaneous review of all contrasts as the reference. High reproducibility was observed across field strengths and acquisition types (ICC 88.8-92.5%).

Conclusions We confirmed that cortical lesions can be clearly visualized and quantified with these methods. Using deep learning, we also confirmed that the simultaneous use of multiple contrasts improves quantification.

## Plain language summary

Multiple sclerosis (MS) affects both the inner, connectivity-oriented portions of the brain (white matter) and the outer layer of the brain (the cortex). Small, localized areas of damage to the outer brain layers, known as cortical lesions, are common and are strongly linked to disability and cognition. However, these lesions are difficult to detect on the standard MRI scans. Because of this, their full role in disease progression has been understudied, and the impact of current treatments on stopping or slowing them is limited. In this study, we applied advanced image processing techniques, including artificial intelligence, to standard MRI scans from a large MS clinical trial. By combining multiple enhanced image contrasts, we were able to identify and measure cortical lesions much more effectively. These results show that valuable new insights can be gained about cortical lesions from existing data, and the methods developed can be used in many other datasets.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Buffalo Neuroimaging Analysis Center, Department of Neurology, Jacobs School of Medicine and Biomedical Sciences, University at Buffalo, State University of New York, Buffalo, NY, USA. <sup>2</sup>MS Center Amsterdam, Anatomy and Neurosciences, Vrije Universiteit Amsterdam, Amsterdam Neuroscience, Amsterdam UMC location VUmc, Amsterdam, The Netherlands. <sup>3</sup>Genentech Inc., South San Francisco, CA, USA. <sup>4</sup>Center for Biomedical Imaging at the Clinical Translational Science Institute, University at Buffalo, State University of New York, Buffalo, NY, USA. e-mail: [mgdwyer@buffalo.edu](mailto:mgdwyer@buffalo.edu)</span></small>

Multiple sclerosis (MS) is a chronic, immune-mediated disorder of the central nervous system (CNS), and is the most common disabling neurological disease of young adults. Historically, research and clinical care in MS have focused on white matter, where focal demyelinating lesions are a hallmark of the disease<sup>1</sup>. We now have many therapies that are able to almost completely arrest the incidence of new white-matter lesions in individuals with MS. Disappointingly, though, they have not had the same impact on clinical progression<sup>2</sup>. Over the last few decades, it has emerged that gray matter is affected from the earliest disease stages<sup>3</sup>. It has also become clear that its pathology is not merely secondary to whitematter damage<sup>4,5</sup>, and that targeting it may require new therapeutic strategies<sup>6</sup>.

In particular, modern histopathological staining methods have revealed extensive cortical lesions in MS. These include large subpial lesions extending across multiple gyri, leukocortical lesions straddling the boundary between gray and white matter, and smaller intracortical lesions located entirely within the gray matter<sup>7–9</sup>. These lesions have been shown to occur in early disease stages across all phenotypes<sup>10,11</sup>, and ultra-high-field (7 T) imaging has indicated that they are present in up to 96% of people with MS<sup>12</sup>. They are also highly specific to MS<sup>13</sup>, and have been part of the international diagnostic criteria since the 2017 revision<sup>14</sup>. From a clinical perspective, cortical lesions are strongly associated with clinical disability and cognitive impairment<sup>15–20</sup>. They may also have more prognostic value than whitematter lesions for disability and disease course<sup>21</sup>.

This strong pathological and clinical relevance creates an urgent need for in vivo imaging methods. Such techniques are essential to understand cortical-lesion dynamics and treatment response. Observationally, they have been investigated with 7 T MRI, the current de facto standard, which provides excellent resolution and contrast to identify these subtle but often large areas of tissue damage<sup>22,23</sup>. However, 7 T availability is highly limited and infeasible in large clinical trials or most clinical practices. Advanced techniques for 1.5 T and 3 T have also been developed, including double inversion recovery (DIR)<sup>24</sup>, phase-sensitive inversion recovery (PSIR)<sup>25</sup>, and inversion recovery susceptibility-weighted imaging with enhanced T2 weighting (IR-SWIET)<sup>26</sup>. However, these methods also pose many feasibility barriers, such as lengthened scan times and a lack of commercial sequences. Lack of standards also prevents harmonization of acquisitions across different scanner platforms. When cortical lesions were included in the MS diagnostic criteria, the panel explicitly noted that their use would be greatly limited by the current capabilities of clinical MRI<sup>14</sup>. Because of these issues, one of the most promising sources of large-scale, high-quality evidence about disease mechanisms and treatment responses—MRI data from randomized, double-blinded Phase III trials – has not yet provided any clear information about cortical lesions.

In contrast, several new post-processing methods now enable retrospective detection of cortical lesions on conventional images. These approaches avoid the feasibility barriers of prospective high-field studies. All three are based on the idea that there is vital latent information in the relationships between acquired images that is invisible in the individual images themselves. First, a simple multiplicative combination of FLAIR and T2 images called FLAIR<sup>2</sup> was shown to improve cortical/leukocortical sensitivity without sacrificing reliability at 3 T<sup>27</sup>. Second, the ratio between 3 T T1- and T2-weighted images (T1/T2 ratio) was validated against 7 T and showed comparable sensitivity to 3 T IR-SWIET, albeit in a small population<sup>28</sup>. Third, a deep-learning convolutional network approach was shown to be capable of fusing T1, T2, PD, and FLAIR images into a synthetic DIR (AI-DIR) with 92% intra-class correlation (ICC) against true DIR in a multi-center study<sup>29,30</sup>.

Against this background, we hypothesized that the combined application of these contrasts, along with AI-based detection, would provide a strong approach for rapid and reliable quantification of cortical lesions in legacy clinical-trial datasets. Therefore, our primary objective was to establish and validate a feasible methodological framework combining synthetic contrasts and deep-learning segmentation for quantifying cortical lesions in large legacy clinical-trial datasets. To this end, we evaluated FLAIR<sup>2</sup>, T1/T2 ratio, and AI-DIR, and also introduced a combination of FLAIR<sup>2</sup> and AI-DIR called multi-modal cortical-lesion enhanced (MMCLE), in a legacy clinical-trial dataset – the ORATORIO trial of ocrelizumab in progressive MS (NCT01194570)<sup>31</sup>. To evaluate the relative value of each contrast, we first used all four simultaneously to produce reference segmentations. Then, we assessed contrast-to-noise ratio (CNR) and blinded rater sensitivity/specificity on each contrast individually. To evaluate more subtle distinctions, we also trained individual deep-learning AI models on each contrast to compare detectability and reliability, as well as a final combined model to evaluate the potential value of simultaneous use of multiple contrasts. Finally, we explored potential methodological improvements for longitudinal cortical-lesion activity detection and delineation. We found that the proposed approach significantly improves detection compared to conventional sequences, that the MMCLE approach has the highest CNR, and that the framework is highly reproducible across field strengths and acquisition types.

## Methods

## Study design and participants

This was a retrospective, exploratory analysis of a subset of data from the multicenter, Phase III ORATORIO study (NCT01194570) in which 732 subjects with primary progressive MS were randomized to ocrelizumab or placebo. The primary and key secondary clinical and MRI endpoints have been previously published<sup>31</sup>. Because the goal of the current study was to establish and evaluate methodology, and not to determine treatment effect (which will be part of future work), a total of 80 subjects were randomly selected from this pool, stratified by total T2 lesion volume (8 subjects randomly selected from each decile of T2 lesion volume). This subset was used for all development and analysis except for a single, final training of a full AI model for future use on all scans. Written informed consent was obtained for all participants in the original ORATORIO trial. This secondary analysis was reviewed by the University at Buffalo Institutional Review Board and determined to constitute non-human-subjects research due to the use of fully de-identified data (local IRB number STUDY00007536), and the requirement for written informed consent for this additional analysis was therefore waived.

## Image acquisition and pre-processing

Brain MRI images were acquired in the ORATORIO study at screening (baseline) and weeks 24, 48, and 120. The following sequences were obtained using 3-mm axial slices (no gap) and whole brain coverage and 1×1 mm<sup>2</sup> inplane resolution: proton density and T2-weighted two-dimensional (2D) multislice turbo/fast spin-echo; T1-weighted three-dimensional (3D) spoiled gradient recalled echo (pre-contrast and post-contrast); and 2D T2- weighted Fluid-Attenuated Inversion Recovery (FLAIR, post-contrast). Additional acquisition information is provided in the supplementary material to the original study manuscript<sup>31</sup>. All raw images were processed with N4 to correct for bias field inhomogeneities<sup>32</sup>. Subsequently, baseline T1-weighted pre-contrast images (T1s) were aligned to Montreal Neuroimaging Institute (MNI) space<sup>33</sup> using 12 degrees of freedom, and the rigid portion of the obtained matrix (i.e. six degrees of freedom) was used to provide a roughly aligned but volume-preserved image space using the FMRIBs Software Library (FSL) linear image registration tool (FLIRT)<sup>34</sup>. Other baseline contrasts and all follow-up images were rigidly registered to the baseline MNI-aligned T1s, and all images were upsampled to 1 mm isotropic voxels using spline interpolation. Brain extraction tool (BET) was employed on T1s to perform deskulling<sup>35</sup>, and conventional T2 lesions were inpainted using FSL’s lesion\_filling tool<sup>34</sup>. To provide additional context during manual lesion delineation, FastSurfer was used to generate cortical surface maps<sup>36</sup>. These maps were augmented by including a 2 mm dilation at a lower intensity to highlight areas within 2 mm of the cortex, as well as by removing any voxels within 2 mm of the lateral ventricles. Finally, although not directly used for cortical-lesion detection, we also performed tissue segmentation with FSL’s Structural Image Evaluation, using Normalisation, of Atrophy (SIENAX) tool and conventional T2 lesion detection using an in-house deep-learning system with manual review<sup>37</sup> to produce normalappearing tissue maps for contrast-to-noise (CNR) measurements<sup>38</sup>. Fig. 1 shows a schematic overview of the proposed pipeline.

![](images/page_2_image_3.jpg)

Fig. 1 | Overview of the proposed pipeline for cortical-lesion analysis on legacy images. Conventional FLAIR, T2, T1, and PD images are used to produce four cortical-lesion-sensitive contrasts. These are all aligned and upsampled to a unified

![](images/page_2_image_5.jpg)

AI-DIR

Fig. 2 | Representative example of the creation of a multi-modal cortical-lesion enhanced (MMCLE) image. MMCLE is produced from input artificial-intelligence double inversion recovery (AI-DIR, left) and fluid attenuated inversion recovery

![](images/page_2_image_8.jpg)

FLAIR²

1 mm isotropic space, pre-segmented via AI, and then presented to a user via a custom Slicer module for manual editing and review. Restricted-deformation warping is used to provide longitudinal subtractions.

![](images/page_2_image_11.jpg)

MMCLE

squared (FLAIR<sup>2</sup>, center) images. The MMCLE approach substantially improves the contrast to noise, and therefore saliency, of cortical lesions, as confirmed in Table 2.

## FLAIR<sup>2</sup> creation

FLAIR<sup>2</sup> images were created as described by Zrzavy et al.<sup>39</sup>, based on multiplication of aligned FLAIR and T2 images. Because image intensities were scaled and offset differently between centers and acquisitions, input images were first intensity standardized based on the 25<sup>th</sup> and 99.75<sup>th</sup> percentiles of intensities within the BET-derived brain mask.

## T1/T2 ratio creation

T1/T2 ratio images were created as described by Manning et al.<sup>28</sup>, by dividing T1 images by the T2 images. Because T2 images were available, we used these rather than FLAIR images to avoid division by values close to zero in areas of cerebrospinal fluid (CSF) suppression. Additionally, as for FLAIR<sup>2</sup> creation, intensities were first standardized based on 25th and 99.75<sup>th</sup> percentiles within the brain mask region.

## AI-DIR creation

AI-DIR images were created as described by Bouman et al., directly employing their code and trained models<sup>29,30</sup>. Briefly, aligned individual images were z-score-adjusted and then fed into a fully convolutional U-shaped (encoder/decoder) generator that was previously trained using a generator/discriminator-based generative adversarial network (GAN) approach. For this implementation, all four conventional contrasts—T1 pre-contrast, T2, FLAIR, and PD—were employed. To ensure generalizability of our results, no additional training or fine-tuning of the system was performed.

## MMCLE creation

In preliminary experiments, we noted visually complementary information in AI-DIR (smooth and denoised, but potentially prone to hallucination) and FLAIR<sup>2</sup> (sensitive and directly tied to acquired data, but relatively noisy) images. To exploit this, we produced a combination of the two via voxel-wise multiplication with equal weighting for each input image (extending the core idea underlying FLAIR<sup>2</sup>). We selected multiplication between AI-DIR and FLAIR<sup>2</sup> because this operation, as in FLAIR<sup>2</sup>, enhances areas of agreement between the two contrasts while suppressing noise and artifacts present in only one. T1/T2 ratio was not included because complementarity was less clear and lesion conspicuity was lower, risking dilution of the final contrast. A representative example of the MMCLE combination is shown in Fig. 2.

## Follow-up warping and subtraction imaging

While broadly fixed, the cortex may undergo small local shifts due to atrophy or biological fluctuations over time in addition to scannerdependent distortions. These local, non-linear shifts are not fully corrected by linear registration. While usually negligible for white-matter subtraction, they negatively affected cortical subtraction quality because of the cortex’s thin structure. Therefore, we employed an additional non-linear warping step between baseline and follow-up images using Advanced Normalization Tools (ANTs)<sup>40</sup>. Critically, we limited the scale and iterations to only allow for relatively coarse displacements (400x100x50 iterations at 8x4x2 shrink factors) in order to minimize impact on the cortical lesions themselves. We then performed conventional subtraction imaging on intensitymatched, warped images<sup>41</sup>. Fig. 3 illustrates the impact of this additional warping step.

Fig. 3 | Residual non-linear displacements due to atrophy, biological fluctuation, and uncorrected distortions. These additional distortions may impact cortical-lesion detection more substantially than white-matter lesion detection, but may be further corrected by non-linear longitudinal warping, as shown here. On the left is a T1/T2 ratio subtraction image based on linear warping alone, and on the right is the same image with the inclusion of additional warping between timepoints. Contrast is inverted for visualization, so that new lesions are shown as white areas, with a new white-matter lesion that is clear on both images (arrow) and a new cortical lesion that is easily missed on the non-warped left image (arrowhead).

![](images/page_3_image_4.jpg)

![](images/page_3_image_5.jpg)

Fig. 4 | Representative example of the images and layout used for simultaneous for lesion detection and/or review. An example of a well-visualized subpial lesion is highlighted (arrow). Upper left: multi-modal cortical-lesion enhanced (MMCLE) image, a combination of FLAIR<sup>2</sup> and AI-DIR. Upper middle: FLAIR<sup>2</sup>, a combination of FLAIR and T2. Upper right: cortical map from FastSurfer (actual cortex shown in

white, voxels within 2 mm of cortex, including from above and below, in gray). Lower left: T1/T2 ratio image. Lower middle: AI-DIR, synthesized based on a deep neural network from the FLAIR, T1, PD, and T2 images. Lower right: conventional FLAIR.

## Primary lesion analysis

To facilitate lesion analysis, a custom 3D Slicer<sup>42</sup> module was created to simultaneously view all relevant images, including MMCLE, FLAIR<sup>2</sup>, cortex map, T1/T2 ratio, AI-DIR, and FLAIR. At baseline, the MMCLE, FLAIR<sup>2</sup>, cortex map, T1/T2 ratio, AI-DIR, and FLAIR images were used, as shown in Fig. 4. At follow-up, paired baseline and follow-up MMCLE, T1/T2 ratio, and FLAIR<sup>2</sup> images, follow-up cortex map, subtraction images, and a non-warped baseline MMCLE (to confirm lack of warping interference on cortical-lesion size) were used, as shown in Fig. 5.

Cortical lesions were manually labeled by four trained raters (MD, NB, DJ, AB) with 23, 22, 9, and 7 years of MS imaging experience. All cases were then reviewed by an expert rater (RZ) with 25 years of MS imaging experience, and consensus was reached. Lesions were identified in line with pre-defined criteria<sup>24</sup>. In particular, they were required to be brighter than normal gray matter on FLAIR<sup>2</sup>, AIDIR, and MMCLE, or darker than normal gray matter on T1/T2 ratio. They were also required to be at least 3 voxels in size, and not to be commonly seen artifacts or traceable cortical vessels. To differentiate U-fiber lesions from true cortical involvement, we required each lesion to include at least two voxels fully within or directly touching the cortical surface. In the case of confluent lesions, only the portions of lesions within the 2 mm neighborhood of cortex were included, and only when the cortical lesion could be clearly visually separated from the rest of the confluent complex. At follow-up, new and enlarging lesions were required to be areas of clear hyperintensity on MMCLE or FLAIR<sup>2</sup> subtraction, or of clear hypointensity on T1/T2 ratio subtraction, and enlarging lesions were required to increase in volume by at least 50%. Finally, to avoid potential AI-based hallucination, lesions were required to be visualized on at least two contrasts, one of which was required to be non-AI (FLAIR<sup>2</sup> or the T1/T2 ratio). This primary, multi-contrast lesion analysis was used as the reference standard for subsequent analyses of individual contrasts.

MMCLE

T1T2R

FLAIR2

![](images/page_4_image_6.jpg)

Fig. 5 | Visualization of follow-up analysis process. Longitudinal analysis was conducted using paired baseline (upper) and follow-up (lower) MMCLE, T1/T2 ratio, and FLAIR<sup>2</sup> images, follow-up cortex map, subtraction image (upper right),

New lesion ROI

To better understand the characteristics of individual sequences, we assessed lesion-wise CNR as compared to the normal-appearing tissue, as well as to the normal-appearing gray matter and white-matter separately. To identify normal-appearing tissue, cortical-lesion masks were combined with conventional T2 lesion masks, dilated, inverted, and multiplied by the relevant tissue maps from SIENAX. CNR measures were calculated within each subject and then averaged across all subjects.

## Blinded per-contrast analysis

## Lesion contrast characteristics

Because we sought to compare the relative visibility of lesions on each contrast, we also conducted a post-hoc, randomized, blinded review of all lesions. For each previously identified lesion on each cortical-lesionsensitive contrast, a square ROI extending 2 cm from the lesion on all sides was cropped and saved as a separate image. At the same time, for each lesion, a “sham” region was selected from the same subject’s image set such that it contained no central lesion but was the same distance from the cortex as the true lesion (including within the cortex). For comparison, we also included conventional T2 and FLAIR images. This resulted in 12 images per lesion— one real for each contrast and one sham for each contrast. Then, all lesions across all subjects and all contrasts were randomized and presented one at a time via a web interface developed in Flask (version 3.1.0, 2024) to three independent reviewers (MD, NB, AB) who classified each as either real or sham. All responses were recorded for later statistical analysis. To minimize recall bias, this analysis was performed more than 3 months after the original analysis.

Subtraction

Cortex map

![](images/page_4_image_16.jpg)

and a non-warped baseline MMCLE (to confirm lack of warping interference on cortical-lesion size) with ROI overlaid (lower right).

## Lesion subtype analysis

Given the potentially important distinctions between leukocortical, intracortical, and subpial lesions we further sought to subtype them. We undertook this via two complementary approaches. First, we reviewed each lesion retroactively (after initial detection) and classified it manually into one of the three categories. Second, to corroborate this in an objective, automated fashion, we overlaid the cortex gray matter maps created as described above and calculated the percent of each lesion (by volume) fully contained within the cortex. Lesions with at least 95% of their volume within the cortex were considered intracortical/subpial, and all others were considered leukocortical. To further improve confidence, we also checked our manual categorization on a very small (n = 3), independent internal dataset of participants with 3 T (Philips MR7700) and 7 T (Siemens 7 T Plus). In this dataset, we applied the full pipeline described here to the 3 T data and then reviewed the classification of each 3T-visible lesion on 7 T MP2RAGE (0.55 mm isotropic voxels), as shown in Fig. 6.

## AI training and multi-contrast evaluation

In order to evaluate the relative contributions of the various cortical-lesionsensitive MRI contrasts, we trained a set of deep-learning artificial neural networks to recognize and delineate cortical lesions on each of the contrasts individually and on them all simultaneously, as well as on conventional T2 and FLAIR for comparison.

To take advantage of recent advances in deep-learning architecture, we used a sliding window (Swin) UNEt Transformer (Swin-UNETR)<sup>43</sup> rather than a conventional U-Net architecture. Swin-UNETR combines the strengths of convolutional neural networks’ (CNN) hierarchical feature learning with transformer-style self-attention<sup>44</sup> by using shifted window (Swin) transformers as encoders in a U-shaped network connected to a Fig. 6 | Representative examples of lesion classification agreement. Comparison was conducted between 3 T (top row) and 7 T (bottom row) data. Left column shows a subpial lesion visualized as slightly increased hyperintensity of the MMCLE, and notable hypointensity on the 7 T. Center column illustrates a small intracortical lesion. The right column depicts a leukocortical lesion.

![](images/page_5_image_4.jpg)

multiresolution CNN-based decoder via skip connections. To overcome the greater training data requirements of transformer-based architectures, we initialized the model with weights from a publicly available pre-training run<sup>45</sup>. Image were pre-processed to normalize intensities (channel-wise mean subtraction and division by the standard deviation), to reorient to RAS, and to crop and re-sample to 96x96x96 at 1 mm isotropic. Data augmentations during training including random cropping location (balanced between classes), random horizontal and vertical flips (probability of 20%), random 90-degree rotations (probability of 20%), random intensity scaling by up to 10% (probability of 10%) and random intensity shifts of up to 10% (probability of 10%) were employed. Training then proceeded for 100 epochs with 1 warm-up epoch and early stopping (patience of 5 epochs), using AdamW<sup>46</sup> as the optimizer and an equally-weighted combination of Dice and cross-entropy (CE) as the loss function<sup>47</sup>. A learning rate of 0.0004 was employed with linear warmup and cosine decay. All code was implemented via the Medical Open Network for AI (MONAI) framework (version 1.3.0 2023) and PyTorch (version 2.0.0 2023). The same architecture was used to train individual models for each contrast or combination of contrasts, with the only modification being the number of channels for the initial input. For each model, five-fold cross-validation was employed for train/test splitting. All training and evaluation were performed on a system with 48 Intel Xeon CPU cores, 192 GB RAM, and 4 Nvidia T4 GPUs with a total of 64GB GPU memory.

In addition to these models, which were each trained on the 80-subject baseline dataset, three further models were trained on the full complement of 732 subjects’ data to provide an objective, rapid, and reliable classification procedure for future analyses. This full training set was bootstrapped by using the 4-modality, 80-subject classifier to produce initial cortical-lesion masks, which were then manually reviewed and corrected as in the primary lesion analysis. These models used the same architecture as the prior models, only differing in the number of input channels. First, to provide the most comprehensively trained model possible, a network was trained on all four cortical-lesion-sensitive contrasts (AI-DIR, MMCLE, T1/T2 ratio and FLAIR<sup>2</sup>) on all baseline scans. Second, based on the consideration that the post-processed cortical-lesion-sensitive contrasts are intermediate products from the raw images, and that the pattern-recognition capacity for deep learning may obviate the need for these intermediate steps and be able to directly identify cortical lesions on raw images, we trained a model on T1 pre-contrast, T2, FLAIR, and PD images alone. Finally, to assist with longitudinal lesion classification, another model was trained on all four cortical-lesion-sensitive contrasts across two timepoints to detect new and enlarging activity.

## Additional validation for 1.5 vs 3 T and 2D vs. 3D FLAIR

Because field strength and acquisition characteristics can play an important role in lesion detectability, we performed two additional experiments with retrospective, supplementary datasets. First, we re-analyzed a dataset of 99 scans of individuals who underwent both 1.5 T and 3 T MRI within one month. Scans for this dataset were performed on a 3 T GE scanner (GE, Milwaukee, WI) and on a 1.5 T GE scanner. Acquisition geometry was identical between scanners for the relevant sequences (0.94×0.94 mm<sup>2</sup>, 3 mm slice thickness without gap). Sequences included PD/T2 (1.5 T: TR = 7475, TE = 10/90; 3 T: TR = 3000, TE = 12/95), FLAIR (1.5 T: TR = 8000, TE = 120, TI = 2000; 3 T: TR = 8500, TE = 120, TI = 2100) and T1-SE (1.5 T: TR = 450, TE = 12; 3 T: TR = 600, TE = 9, with all parameters given in terms of milliseconds). The full pipeline as described above for primary lesion analysis (including creation and simultaneous review ofMMCLE, AI-DIR, FLAIR2, and T1/T2 ratio) was performed and lesions were quantified at each field strength. Second, we analyzed a retrospective convenience sample of 38 participants with both 2D and 3D-FLAIR acquisitions in a single session. Scans for this dataset were performed on a 3 T GE scanner. For 2D FLAIR, axial acquisitions were obtained with TR = 8500, TE = 124, TI = 2100, voxel size 1x1x3mm<sup>3</sup> without gap. For 3D FLAIR, acquisition were obtained volumetrically with TR = 9000, TE = 102, and TI = 2100, voxel size 1x1x1.2mm<sup>3</sup>.

## Statistics and reproducibility

For CNR analyses (relative to NAWM, NAGM, and NABT), values were compared across scan types using repeated-measures ANOVA with scan type as a within-subject factor. When the overall effect was significant, pairwise comparisons between scan types were performed with paired ttests, adjusting p-values for multiple comparisons using false discovery rate (FDR) control. For the blinded per-contrast analysis (described above), agreement between the three raters was assessed via Fleiss’ kappa. Individual raters’ agreements with ground truth were assessed via Cohen’s kappa as well as true positive rate (TPR) and false positive rate (FPR). Data was also analyzed on a per-lesion basis to determine the proportion of cortical lesions seen by the majority (2/3) of raters on specific combinations of contrasts. Analyses were performed in R (version 4.4.0, R Core Team 2024) using the irr package (version 0.84.1, 2019). For AI training, five-fold cross-validation was used to evaluate the accuracy and variability of training on each image type or combination, with Dice score as the primary validation criterion. Additional lesion-wise statistics included true positive rate (TPR), false discovery rate (FDR), and the average surface distance (ASD)<sup>48</sup>. To check that Dice scores were not inflated due to large lesions, an additional sensitivity analysis was performed on the full combination by employing the normalized Dice score<sup>49</sup>. Calculations were performed in Python (3.10.11). All lesion statistics were calculated first at the subject level and then averaged across subjects, with the exception of the per-lesion data reported in Supplemental Data 1.

Table 1 | Demographic, clinical, and MRI characteristics of the sample participants

| Characteristic | Analysis cohort (n = 80) |
| --- | --- |
| Disease course, n (%) | PPMS, 80 (100%) |
| Age, mean (SD) years | 46.6 (7.1) |
| Sex | 38 female (47.5%) |
| Disease duration, mean (SD) years | 7.02 (4.31) |
| EDSS, median [IQR] | 4.5 [3.5-6.0] |
| T2 lesion volume, mean (SD) ml<sup>a</sup> | 13.19 (14.79) |
| Contrast-enhancing lesion volume, mean | 0.50 (1.13) |
| (SD) ml<sup>a</sup> |  |
| Baseline cortical-lesion number, mean (SD, | 14.78 (20.72, 0-121) |
| min- max) |  |
| Baseline cortical-lesion volume, mean (SD, min- | 0.80 (1.52, 0-9.93) |
| max) ml |  |

a<sub>T2</sub> and contrast-enhancing lesion volumes derived from original analyses reported in the primary trial manuscript.

IQR – interquartile range.

## Results

The 80 patients from ORATORIO used for the analysis in this study had a mean age of 46.6 years, with a median Expanded Disability Status Scale (EDSS) of 4.5, and a mean disease duration of 7.0 years. All had primary progressive MS (PPMS), per the original trial inclusion criteria. MRI scans were from 21 different scanner models (35% GE, 28.75% Siemens, 27.5% Philips, 7.5% Toshiba, 1.25% Hitachi; 81.0% 1.5 T, 19.0% 3 T). Additional demographic, clinical, and MRI variables are reported in Table 1. On simultaneous combined contrast analysis of baseline images, we identified a total of 1182 cortical lesions, with a mean of 14.8 per subject, as shown in Table 1. On the full trial complement of 732 subjects (used for training a final, deployable AI segmentation model and for longitudinal training), we identified 10,366 cortical lesions, with a mean of 14.4 per subject, and 193 new or enlarging cortical lesions, with a mean of 0.3 (SD = 1.0, minmax = 0–9) per subject. Demographic and clinical data for the full participant set has been reported previously<sup>50</sup>.

## MMCLE builds on prior methods to provide high contrast to noise for lesion detection

Representative lesion samples on each cortical-lesion sensitive contrast (MMCLE, FLAIR<sup>2</sup>, AI-DIR, T1/T2 ratio), as well as conventional FLAIR and T2 for comparison, are shown in Fig. 7. Table 2 reports the contrast characteristics and statistical comparisons for all observed cortical lesions on each relevant cortical-lesion-sensitive MRI contrast type, as well as on conventional contrasts. The highest CNR was found on MMCLE (p < 0.001 for normal-appearing brain tissue (NABT) and normal-appearing gray matter (NAGM), p≤0.004 for normal-appearing white-matter (NAWM)), followed by FLAIR<sup>2</sup>, although both had higher standard deviations than AI-DIR and T1/T2 ratio.

## All cortical-lesion-sensitive contrasts substantially outperform conventional imaging in blinded per-contrast analysis

Results of blinded per-contrast review by 3 independent raters are presented in Table 3. The highest kappa for lesion detection (averaged across raters) was for MMCLE, at 0.78, followed by T1/T2 ratio at 0.60. MMCLE also had the highest true positive rate (TPR), resulting in average positive identification of 86.0% of lesions, followed again by T1/T2 ratio at 74.6%. However, T1/T2 ratio also resulted in nearly double the false positive rate (FPR), averaging 14.9% compared to 8.4%. Inter-rater agreement was highest on MMCLE, followed by AI-DIR.

For each lesion, we also identified whether or not it was independently visible on each of the 6 contrast types. We then tabulated the relative proportion of lesions having each of the 2<sup>6</sup> = 64 potential combinations of visibility (Supplemental Data 1). The most common pattern (18.2% of lesions) was visibility on MMCLE, AI-DIR, FLAIR<sup>2</sup>, T1/T2 ratio, and T2, but not on FLAIR. The next highest pattern (13.2% of lesions) was detectability on all four synthetic contrasts (MMCLE, AI-DIR, FLAIR<sup>2</sup>, and T1/T2 ratio), but not on conventional FLAIR or T2. Another 7.2% of lesions were seen on MMCLE, AI-DIR, and T1/T2 ratio, but not FLAIR<sup>2</sup>, FLAIR, or T2, and 7.1% were seen on MMCLE and T1/T2 ratio only. The remaining lesions were seen on a variety of combinations, except for 3.8% that were originally detected when viewing all contrasts simultaneously but were not seen in a blinded manner on any independent contrast alone. Notably, 9.7% of lesions were seen on only a single contrast, with 4.7% visible on MMCLE only, 3.9% on T1/T2 ratio only, 0.7% on AI-DIR only, and 0.5% on FLAIR<sup>2</sup> only. No lesions were seen solely on conventional FLAIR or T2 contrasts. Conversely, 5.1% of lesions were missed on MMCLE but seen on at least one other contrast. This rate was 9.1% for AI-DIR, 5.9% for T1/T2 ratio, and 9.2% for FLAIR<sup>2</sup>.

Most lesions observed with these techniques are leukocortical Retrospective manual review and classification revealed that 82.0% of cortical lesions seen were leukocortical, 12.5% were intracortical, and 5.5% were subpial. Rater reliability for classification accuracy of 3T-visible lesions as assessed on a separate 7 T dataset was 90.2% (p < 0.001). Fully automated classification based on percent (by volume) of lesion contained within the cortical gray matter agreed closely, with 74.7% classified leukocortical and 25.3% as intracortical or subpial (with no automated subclassification between the two).

## AI training underscores the need for simultaneous review of multiple contrasts

Validation metrics for AI training on the 80 analyzed cases are reported in Table 4. Dice metrics were significantly different based on a Kruskal-Wallis test (p < 0.001), with the highest values for the combined training on all contrasts, and lowest for the T1/T2 ratio alone. A sensitivity assessment using normalized Dice on the model trained on all cortical-lesion-sensitive contrasts did not indicate overestimation due to large lesions, but rather the opposite (change from 49.4 for conventional Dice to 58.3 for normalized Dice).

For the final deployment AI lesion detection model trained on the full dataset on all cortical-lesion-sensitive contrasts, Dice was 59.9 (SD = 1.3). For the model trained on the full dataset with raw images (T1, T2, FLAIR), Dice was 53.1 (SD = 1.5). On the model trained on the longitudinal full dataset, Dice for new lesions was 15.6 (SD = 4.3) and Dice for enlarging lesions was 8.4 (SD = 6.1).

## Additional validation indicates relative stability across 1.5 and 3 T field strengths and between 2D and 3D FLAIR

In a separate dataset of 99 individuals who underwent both 1.5 and 3 T MRI within one month, the full pipeline for lesion detection and quantification indicated good agreement. For cortical-lesion number, ICC for absolute agreement was 92.5% (95% CI: 88.8–94.9%). For cortical-lesion volume, ICC for absolute agreement was 88.8% (95% CI: 83.7–92.3%). Bland-Altman analysis did not indicate significant bias for either number or volume. In another dataset of 38 individuals who received both 2D and 3D FLAIR at 3 T MRI within the same session, the full pipeline again showed good agreement. For cortical-lesion number, ICC for absolute agreement was 86.2% (95% CI: 75.2%–92.6%). For cortical-lesion volume, ICC for absolute agreement was 87.2% (95% CI: 75.7–93.3%). Bland-Altman analysis did not indicate significant bias for either number or volume.

![](images/page_7_image_3.jpg)

Fig. 7 | Representative examples of individual cortical lesions. Cortical lesions as seen during analysis on the various image contrasts include both leukocortical and subpial lesions. Cortical-lesion visibility varies substantially between contrasts and is

not consistent across lesions. Cortical lesions were most frequently detectable on MMCLE. They were occasionally detectable post-hoc on conventional FLAIR or T2 (rows 3, 5, 7), and in rarer instances detectable a priori (row 6).

## Discussion

In this study, we evaluated the benefit of different post-processing and synthetic contrast generation techniques for post-hoc detection of cortical lesions in MS clinical-trial datasets that were acquired with conventional sequences. We found that, indeed, these techniques can be directly and meaningfully applied to these datasets to reveal many cortical lesions that would otherwise remain invisible. We also found that the benefit of this reprocessing is maximized when the different techniques are employed together. This is likely due to their complementary strengths, and was particularly notable when combined via MMCLE. Our overall findings are consistent with prior studies on the individual contrasts<sup>28,29,39</sup>. We used three different approaches to support our findings: quantitative measurements of CNR; blinded, sham-based rater reviews; and assessment of the ability of deep learning to accurately quantify lesions. As a stand-alone contrast, the MMCLE approach (combining AI-DIR and FLAIR<sup>2</sup>) provided the best detectability compared to simultaneous review of all contrasts. In particular, MMCLE showed a more than 2.3-fold increase in CNR compared to conventional imaging (T2-weighted and FLAIR) for distinguishing lesions from normal-appearing gray matter. This increased rater detectability by 2.3-fold, and improved AI detectability by 32%. The higher CNR observed for MMCLE partly reflects its formulation, combining the noise suppression of AI-DIR with the lesion sensitivity of FLAIR<sup>2</sup>. While this result confirms expected behavior, further comparison using alternatively processed singlecontrast images (e.g., denoised FLAIR<sup>2</sup> or doubling the FLAIR<sup>2</sup> effect via FLAIR<sup>2</sup> × FLAIR<sup>2</sup>) could further isolate the specific contribution of multi-contrast fusion and should be explored in future work. Perhaps more importantly, though, the simultaneous use of multiple contrasts showed a clear advantage, with 3.8% of lesions seen only when multiple contrasts were available. Similarly, using all four synthetic contrasts improved AI detectability by 1.62-fold compared to conventional imaging. It also provided substantially improved false positive rate (FPR) and true positive rate (TPR) results compared to any individual contrast.

Table 2 | Lesion contrast characteristics on each image type for the 80 selected patients

| CNR Relative to | Modality | Mean (SD) | ANOVA p | Pairwise comparisons |
| --- | --- | --- | --- | --- |
| NABT | MMCLE | 2.82 (0.83) | &lt;0.001 | > all others (p &lt; 0.001) |
|  | FLAIR<sup>2</sup> | 2.50 (0.75) |  | > AI-DIR, T2, FLAIR, T1/T2 ratio (p &lt; 0.001) |
|  | AI-DIR | 1.62 (0.32) |  | > FLAIR, T1/T2 ratio (p &lt; 0.001, >t2 (p = 0.046) |
|  | T2 | 1.50 (0.56) |  | > T1/T2 ratio (p &lt; 0.001) |
|  | FLAIR | 1.41 (0.47) |  | > T1/T2 ratio (p &lt; 0.001) |
|  | T1/T2 ratio | 1.07 (0.27) |  | n.s. |
| NAGM | MMCLE | 2.70 (0.99) | &lt;0.001 | > all others (p &lt; 0.001) |
|  | FLAIR<sup>2</sup> | 1.94 (0.67) |  | > AI-DIR, T2, FLAIR, T1/T2 ratio (p &lt; 0.001) |
|  | AI-DIR | 1.49 (0.45) |  | > T2, FLAIR, T1/T2 ratio (p &lt; 0.001) |
|  | FLAIR | 1.17 (0.35) |  | > T2, T1/T2 ratio (p &lt; 0.001) |
|  | T2 | 0.92 (0.50) |  | > T1/T2 ratio (p &lt; 0.001) |
|  | T1/T2 ratio | 0.53 (0.27) |  | n.s. |
| NAWM | MMCLE | 4.13 (1.12) | &lt;0.001 | > AI-DIR, T2, FLAIR, T1/T2 ratio (p &lt; 0.001), > FLAIR2 (p = 0.004) |
|  | FLAIR<sup>2</sup> | 3.93 (1.21) |  | > AI-DIR, T2, FLAIR, T1/T2 ratio (p &lt; 0.001) |
|  | T2 | 3.34 (1.10) |  | > AI-DIR, FLAIR, T1/T2 ratio (p &lt; 0.001) |
|  | AI-DIR | 2.38 (0.52) |  | > FLAIR (p &lt; 0.001) |
|  | T1/T2 ratio | 2.32 (0.49) |  | > FLAIR (p = 0.003) |
|  | FLAIR | 2.07 (0.75) |  | n.s. |

Values reported are mean and standard deviation (between subjects) of contrast to noise measured between cortical lesions, relevant tissue type for each of the relevant image contrasts. Rows are listed in descending order of CNR. Repeated-measures ANOVA analyses were performed to compare CNRs across contrasts, followed by two-sided paired t-tests for post-hoc pairwise comparisons with false discovery rate (FDR) correction. Significant comparisons are shown in the rightmost column. Exact p-values for ANOVAS are: NABT p = 1.470457e-64, NAGM p = 1.192193e-55, NAWM p = 1.489785e-50. MMCLE multi-modal cortical-lesion enhanced, AI-DIR artificial intelligence double inversion recovery, CNR contrast to noise ratio, NABT normal-appearing brain tissue, NAGM normal-appearing gray matter, NAWM normal-appearing white matter.

Table 3 | Blinded rater review of lesion detectability by contrast, as assessed by random presentation of lesions and matched non-lesions with random interleaving of contrasts

<table><tbody><tr><td rowspan="2">Modality</td><td rowspan="2">Cohen's kappa</td><td rowspan="2">TPR,%</td><td rowspan="2">FPR, %</td><td rowspan="2">Inter-rater kappa</td></tr><tr></tr><tr><td>MMCLE</td><td>0.78 (0.08)</td><td>86.0 (4.3)</td><td>8.4 (10.5)</td><td>0.73</td></tr><tr><td>T1/T2 ratio</td><td>0.60 (0.15)</td><td>74.6 (13.3)</td><td>14.9 (16.3)</td><td>0.47</td></tr><tr><td>FLAIR<sup>2</sup></td><td>0.58 (0.11)</td><td>62.5 (7.0)</td><td>3.9 (4.2)</td><td>0.65</td></tr><tr><td>AI-DIR</td><td>0.56 (0.08)</td><td>61.4 (2.9)</td><td>5.5 (6.1)</td><td>0.68</td></tr><tr><td>T2</td><td>0.35 (0.15)</td><td>38.2 (14.5)</td><td>2.6 (2.3)</td><td>0.36</td></tr><tr><td>FLAIR</td><td>0.13 (0.06)</td><td>15.2 (5.3)</td><td>1.8 (1.2)</td><td>0.41</td></tr></tbody></table>

The first three columns compare raters against ground truth (consensus unblinded review of all contrasts simultaneously) and are reported as mean (SD) across raters. The fourth column compares raters between each other and is reported as Fleiss’ kappa. Rows are listed in descending order of Cohen’s kappa.

Given the prevalence of cortical lesions in MS, their clinical and cognitive relevance, and their potentially direct pathophysiological involvement with gray matter damage, our confirmation of multi-contrast cortical-lesion detectability on conventionally acquired clinical-trial data is highly encouraging. It indicates that we can reuse large, costly, carefully planned, blinded, experimentally controlled datasets to better understand the relationship of cortical lesions to MS diagnosis, prognosis, and treatment response. More directly, it also provides an opportunity to better understand the impact of MS treatments and drug classes on this unique pathology<sup>19</sup>. It also means that when practical constraints prevent the inclusion of advanced sequences (such as DIR) in scanning protocols in future studies, it is still possible to include cortical lesions as outcome measures even with the typical sequences routinely used for subcortical lesion detection. With further research, it may also improve McDonald-criteria-based diagnosis by making cortical-lesion detection more attainable in clinical practice.

All of the contrasts used here are relatively straightforward to implement. FLAIR<sup>2</sup> and T1/T2 ratio are simple multiplicative combinations that can be produced easily after basic and widely-used pre-processing steps, including co-registration and intensity adjustment. The AI-DIR contrast is conceptually complex, but is also easy to implement in practice on any modern graphics processing unit (GPU) using pre-trained weights. MMCLE, like FLAIR<sup>2</sup> and T1/T2 ratio, is also based on simple voxel-wise multiplication. This means that these approaches are not only possible but also highly feasible.

During the study, we also made some specific observations about each of the contrasts of interest. Consistent with the quantitative results, we noted that lesions were most salient on MMCLE, standing out as clear areas of hyperintensity. AI-DIR was notably smoothest, likely resulting from the regularizing influence of the generative model. As an AI-based approach, there is also a natural concern for potential hallucination – the artificial creation of data based on training expectations rather than on the actual data from the current case<sup>51</sup>. Therefore, a priori, we were concerned about the possibility of AI-DIR introducing spurious lesions. However, we did not find examples of this, and instead found occasional “negative hallucinations” where the AI-DIR “filled in” lesions that were more clearly visible on the conventional images (e.g. rows 3 and 5 in Fig. 7 show less contrast than conventional images). In contrast, FLAIR<sup>2</sup> tended to be noisier, but showed most lesions (albeit with less salience than MMCLE). Its direct relationship to truly acquired images also improved confidence in classifications. Finally, T1/T2 ratio appeared to confirm nearly all lesions when viewed a posteriori. However, because both cortical lesions and many other features are globally similar in intensity on T1/T2 ratio, they do not stand out nearly as much as on other sequences. As such, we found it to be best used as a confirmatory sequence rather than a primary sequence for detection. Because cortical lesions appear hypointense on the T1/T2 ratio but hyperintense on other synthetic contrasts, we cannot exclude the possibility that contrast polarity may have influenced human visual detection. Future studies should formally evaluate this by systematically presenting re-mapped and/or inverted versions of T1/T2 in which cortical lesions are bright rather than dark. Additionally, while we did not undertake a separate study to quantify it, we also noticed that lesions appeared visually somewhat larger on T1/T2 ratio than on other contrasts. This should likely be further investigated and should be considered when comparing studies using different corticallesion-sensitive methods. It would also be important to systematically explore why some lesions are seen on specific sequences and not others.

Table 4 | AI training results on the 80 selected patients, presented as mean (standard deviation)

| Modality | Dice (%) | Lesion-wise TPR (%) | Lesion-wise FDR (%) | ASD (mm) |
| --- | --- | --- | --- | --- |
| MMCLE + AI-DIR + T1/T2 ratio + FLAIR<sup>2</sup> | 49.4 (4.4) | 84.6 (20.0) | 16.3 (22.2) | 3.5 (9.1) |
| MMCLE | 47.0 (3.0) | 68.9 (23.7) | 38.2 (43.0) | 8.6 (13.1) |
| AI-DIR | 40.0 (4.0) | 60.5 (29.3) | 47.9 (61.1) | 11.9 (16.2) |
| FLAIR<sup>2</sup> | 38.0 (5.1) | 64.8 (23.3) | 29.4 (27.5) | 9.9 (16.8) |
| T1/T2 ratio | 32.6 (4.0) | 60.6 (28.5) | 36.9 (34.6) | 9.7 (10.7) |
| T2 | 22.0 (2.3) | 46.2 (26.3) | 37.8 (34.5) | 13.0 (14.6) |
| FLAIR | 21.8 (2.2) | 52.3 (30.7) | 37.0 (46.3) | 12.4 (15.6) |

Dice represents Sørensen–Dice index. Lesion-wise true positive rate is the proportion of true lesions correctly classified by the algorithm. Lesion-wise false discovery rate (FDR) is the proportion of algorithm-proposed lesions that are not true lesions. Rows are listed in descending order of Dice.

MMCLE multi-modal cortical-lesion enhanced, AI-DIR artificial intelligence double inversion recovery, TPR true positive rate, ASD average surface distance metric.

While the value of cortical-lesion data in better characterizing MS pathological status and progression argues strongly for its assessment using these techniques, there are some areas of caution that should be carefully considered. One concern (which applies to all current imaging methods) is detection bias for certain subtypes of cortical lesion. We know from pathological data that subpial lesions are the most prominent type by volume<sup>9</sup>, but these lesions are the most poorly resolved type by in vivo MRI, even at 7 T and with bespoke cortical-lesion-sensitive contrasts<sup>22,26</sup>. This is reflected by the quantitative subclassification results of this study, indicating that 75–82% of lesions seen are leukocortical. Because they remain largely driven by T2 effects, the post-processed contrasts used here are not expected to substantially improve the visibility of subcortical lesions beyond the current state of the art prospective imaging methods. Fortunately, prior research has shown that the fraction of 3T-visible subpial lesions is highly correlated with total 7T-visible volume<sup>23</sup>. Nonetheless, future studies should carefully consider the likely underestimation of subpial lesion presence and/ or activity, and should also continue to search for new MRI contrasts or processing techniques more sensitive to these lesions in the challenging lowmyelin subpial area. Overall, it is critical to bear in mind that while the approach suggested here represents important improvements over conventional analysis approaches, it is still fundamentally limited to macroscopic cortical lesions visible on 1.5 T and 3 T sequences, which represent only a fraction of total cortical pathology. Thus, results of this approach should be viewed as a very conservative estimate of cortical involvement rather than a complete accounting of cortical demyelination. Further, treatment effect as assessed with this approach is likely to provide important information, but is also likely biased toward impact on leukocortical lesions.

The impact of study-to-study protocol differences also merits consideration, since the AI-DIR method was initially trained primarily on images with 3D acquisitions, and FLAIR<sup>2</sup> early validation was based on 3D-FLAIR. However, we worked on a broad set of protocols from a variety of scanners in this study. We also experimented on an internal dataset for which we had both 2D T1 spin echo and 3D T1 GRE, and found ICC > 0.96 (absolute agreement) for cortical-lesion counts and volumes. Two additional datasets analyzed here showed good stability across 1.5 T and 3 T and between 2D and 3D FLAIR. Nonetheless, this should be more systematically studied in future work.

Another potential issue is that cortical-lesion scoring remains relatively difficult compared to traditional white-matter lesions, even on acquisitions prospectively tailored for it, including true DIR. In previous multi-center work, majority agreement was found for only 54.0% of lesions and full agreement across 5 raters was only found for 19.4% of lesions<sup>24</sup>. AI tools have the potential to help obviate some of these issues by providing consistency, as demonstrated on cortical-lesion-sensitive contrasts by prior studies<sup>52</sup>. Our work here indicates that this is also possible on post-processed contrasts like FLAIR<sup>2</sup>, AI-DIR, T1/T2 ratio and MMCLE, resulting in Dice scores in line or better than previously reported inter-rater measures for cross-sectional analysis<sup>52</sup>. However, as with any AI tool, our classifier may be limited by the training data quality and generalizability. Notably, Dice scores for new/enlarging cortical lesions were much lower than for cross-sectional detection. This underperformance likely reflects the relative rarity of such lesions in the dataset (mean of 0.3 per subject), their thin and irregular geometry (making them vulnerable to residual mis-registrations), and ambiguities in defining gradual lesion evolution. Future strategies such as enriched datasets, semi-supervised learning, synthetic lesion augmentation, and multi-timepoint temporal modeling may help overcome these limitations. In addition, while we do believe our current design with five-fold cross-validation on a heterogeneous, multi-center pool provides a relatively robust generalization assessment, ideally, future work will confirm our findings on a completely independent test dataset.

In addition to these broader concerns, there are some limitations that are specific to our study, and that should be considered when generalizing our results. A principal limitation is that we had no reference standard against which to compare the true sensitivity and specificity of these contrasts. Histopathology would have provided valuable additional data. Similarly, cortical-lesion-sensitive 3 T sequences could have served as a surrogate, but were not available for this retrospective dataset. We did employ a small 7 T dataset, but a broader, more systematic 7 T dataset would be of greater assistance. Although our results are in line with previous reports<sup>22,23,53,54</sup>, it would nonetheless be important in future work to evaluate sensitivity and specificity via a reference standard. Further work is underway to explore clinical validity of these measures and treatment effects in the full ORATORIO dataset. Another study-specific limitation is that the population we studied consisted entirely of PPMS. Although cortical lesions have been shown to be present in comparable numbers in progressive MS<sup>20</sup>, and although this was mainly an investigation of the characteristics of image contrasts rather than disease characteristics, it would still be helpful to further study our approach in other MS populations. In particular, use of PPMS may bias the relative findings against the more sophisticated AI-DIR technique that has been trained on specific underlying distributions, and may not reflect its true potential if retrained on a tuned dataset. Future work should therefore explicitly evaluate generalizability to relapsing-remitting MS (RRMS) and secondary progressive MS (SPMS) cohorts, where differences in lesion activity and subtype distribution may impact model performance. The AI-DIR approach may also be underestimated due to our requirement (to avoid hallucination) that all lesions be confirmed on at least one non-AI contrast (FLAIR<sup>2</sup> or T1/T2 ratio). While this conservative strategy likely reduced false positives, it may also have excluded some true lesions that were only conspicuous on AI-DIR. Alternative validation strategies, including histopathology and 7 T reference data, would be needed to more definitively assess AI-only lesion candidates, and should be incorporated into future studies.

In conclusion, there is a substantial capacity for the combined use of these approaches to quantify cortical-lesion burden and evolution in MS. This can allow us to re-use and re-evaluate extensive clinical-trial datasets to understand cortical-lesion evolution and treatment with experimental data. It can also add flexibility in the design of future studies by offering an alternative to the inclusion of advanced sequences when cortical lesions are a desirable outcome measure. Given the importance of these lesions, this should be urgently investigated in the many already-available clinical-trial datasets across different therapeutic mechanisms.

## Data availability

The raw data that support the findings of this study are available from Genentech Inc, South San Francisco, CA, USA, but restrictions apply to the availability of these data, which were used under license for the current study, and so are not publicly available. Raw data are however available from the authors upon reasonable request and with permission of Genentech, Inc. Source data underlying Tables 1–3 are provided in Supplemental Data 2 entitled cl\_data\_tables.xlsx (Table 1 in sheet ‘CL per case’, Table 2 in sheet ‘CNRs’, and Table 3 in sheet ‘Blinded Review’). Table 4 reports summary performance metrics derived from model training and validation procedures and does not have additional underlying tabular data beyond that presented. No figure-specific source data are applicable, as all figures are illustrative MRI images or schematics.

## Code availability

The trained deep-learning model and inference pipeline used for cortical lesion segmentation are available as a versioned Docker image at Docker Hub as buffaloneuroimaging/cortical-lesions:1.0.0. The container includes all dependencies required to reproduce the AI-based lesion inference described in this study.

Received: 31 March 2025; Accepted: 15 May 2026;

Published online: 07 July 2026

## References

1. Jakimovski, D. et al. Multiple sclerosis. Lancet 403, 183–202 (2024).

2. Hauser, S. L. & Cree, B. A. C. Treatment of multiple sclerosis: a review. Am. J. Med. 133, 1380–1390.e2 (2020).

3. Geurts, J. J. & Barkhof, F. Grey matter pathology in multiple sclerosis. Lancet Neurol. 7, 841–851 (2008).

4. Fuchs, T. A. et al. Impact of focal white matter damage on localized subcortical gray matter atrophy in multiple sclerosis: a 5-year study. Am. J. Neuroradiol. 39, 1480–1486 (2018).

5. Ontaneda, D. et al. Deep grey matter injury in multiple sclerosis: a NAIMS consensus statement. Brain 144, 1974–1984 (2021).

6. Eshaghi, A. et al. Progression of Regional Grey Matter Atrophy in Multiple Sclerosis. Brain 141, 1665–1677 (2018)

7. Bö, L., Geurts, J. J. G., Mörk, S. J. & van der Valk, P. Grey matter pathology in multiple sclerosis. Acta Neurol. Scand. 113, 48–50 (2006).

8. Kutzelnigg, A. & Lassmann, H. Cortical lesions and brain atrophy in MS. J. Neurol. Sci. 233, 55–59 (2005).

9. Bø, L., Vedeler, C. A., Nyland, H. I., Trapp, B. D. & Mørk, S. J. Subpial demyelination in the cerebral cortex of multiple sclerosis patients. J. Neuropathol. Exp. Neurol. 62, 723–732 (2003).

10. Calabrese, M. et al. Morphology and evolution of cortical lesions in multiple sclerosis. A longitudinal MRI study. NeuroImage 42, 1324–1328 (2008).

11. Calabrese, M. et al. Cortical lesions in primary progressive multiple sclerosis: a 2-year longitudinal MR study. Neurology 72, 1330–1336 (2009).

12. Treaba, C. A. et al. The relevance of multiple sclerosis cortical lesions on cortical thinning and their clinical impact as assessed by 7.0-T MRI. J. Neurol. 268, 2473–2481 (2021).

13. Junker, A. et al. Extensive subpial cortical demyelination is specific to multiple sclerosis. Brain Pathol. 30, 641–652 (2020).

14. Thompson, A. J. et al. Diagnosis of multiple sclerosis: 2017 revisions of the McDonald criteria. Lancet Neurol. 17, 162–173 (2018).

15. Beck, E. S. et al. Contribution of new and chronic cortical lesions to disability accrual in multiple sclerosis. Brain Commun. 6, fcae158 (2024).

16. Beck, E.S. et al. Cortical lesion hotspots and association of subpial lesions with disability in multiple sclerosis. Mult. Scler. J. 28, 1351–1363 (2022).

17. Todea, R.-A. et al. Evolution of cortical and white matter lesion load in early-stage multiple sclerosis: correlation with neuroaxonal damage and clinical changes. Front. Neurol. 11, 973 (2020).

18. Treaba, C. A. et al. Longitudinal characterization of cortical lesion development and evolution in multiple sclerosis with 7.0-T MRI. Radiology 291, 740–749 (2019).

19. Geisseler, O. et al. The relevance of cortical lesions in patients with multiple sclerosis. BMC Neurol. 16, 204 (2016).

20. Calabrese, M. et al. Cortical lesion load associates with progression of disability in multiple sclerosis. Brain 135, 2952–2961 (2012).

21. Filippi, M. et al. Diagnosis of progressive multiple sclerosis from the imaging perspective: a review. JAMA Neurol. 78, 351 (2021).

22. Beck, E. S. et al. Improved visualization of cortical lesions in multiple sclerosis using 7T MP2RAGE.Am. J. Neuroradiol. 39, 459–466 (2018).

23. Maranzano, J. et al. Comparison of multiple sclerosis cortical lesion types detected by multicontrast 3T and 7T MRI. Am. J. Neuroradiol. 40, 1162–1169 (2019).

24. Geurts, J. J. G. et al. Consensus recommendations for MS cortical lesion scoring using double inversion recovery MRI. Neurology 76, 418–424 (2011).

25. Sethi, V. et al. Improved detection of cortical MS lesions with phasesensitive inversion recovery MRI. J. Neurol. Neurosurg. Psychiatry 83, 877–882 (2012).

26. Beck, E. S. et al. Inversion recovery susceptibility weighted imaging with enhanced T2 weighting at 3 T improves visualization of subpial cortical multiple sclerosis lesions. Investig. Radiol. 55, 727–735 (2020).

27. Wiggermann, V., Hernández-Torres, E., Traboulsee, A., Li, D. K. B. & Rauscher, A. FLAIR2: a combination of FLAIR and T2 for improved MS lesion detection. Am. J. Neuroradiol. 37, 259–265 (2016).

28. Manning, A. R. et al. T1 /T2 ratio from 3T MRI improves multiple sclerosis cortical lesion contrast. J. Neuroimaging J. Am. Soc. Neuroimaging 33, 434–445 (2023).

29. Bouman, P. M. et al. Multicenter evaluation of AI-generated DIR and PSIR for cortical and juxtacortical multiple sclerosis lesion detection. Radiology 307, 221425 (2023).

30. Bouman, P. M. et al. Artificial double inversion recovery images for (juxta)cortical lesion visualization in multiple sclerosis. Mult. Scler. J. 28, 541–549 (2022).

31. Montalban, X. et al. Ocrelizumab versus placebo in primary progressive multiple sclerosis. N. Engl. J. Med. 376, 209–220 (2017).

32. Tustison, N. J. et al. N4ITK: improved N3 bias correction. Med. Imaging IEEE Trans. 29, 1310–1320 (2010).

33. Grabner, G. et al. Symmetric atlasing and model based segmentation: an application to the hippocampus in older adults. MICCAI Int. Conf. Med. Image Comput. Comput. Assist. Inter. 9, 58–66 (2006).

34. Jenkinson, M., Beckmann, C. F., Behrens, T. E. J., Woolrich, M. W. & Smith, S. M. FSL. NeuroImage 62, 782–790 (2012).

35. Smith, S. M. Fast robust automated brain extraction. Hum. Brain Mapp. 17, 143–155 (2002).

36. Henschel, L. et al. FastSurfer - a fast and accurate deep learning based neuroimaging pipeline. NeuroImage 219, 117012 (2020).

37. Bergsland, N., Jakimovski, D., Ramasamy, D., Zivadinov, R. & Dwyer, M. A deep learning-based approach for simultaneously segmenting T2 lesions and T1 hypointensities in multiple sclerosis regulatory clinical trials (4379). Neurology 96, 4379 (2021).

38. Smith, S. M. et al. Accurate, robust, and automated longitudinal and cross-sectional brain change analysis. NeuroImage 17, 479–489 (2002).

39. Zrzavy, T. et al. FLAIR2 post-processing: improving MS lesion detection in standard MS imaging protocols. J. Neurol. 269, 461–467 (2022).

40. Avants, B. B., Epstein, C. L., Grossman, M. & Gee, J. C. Symmetric diffeomorphic image registration with cross-correlation: Evaluating automated labeling of elderly and neurodegenerative brain. Med. Image Anal. 12, 26–41 (2008).

41. Moraal, B. et al. Subtraction MR images in a multiple sclerosis multicenter clinical trial setting. Radiology 250, 506–514 (2009).

42. Fedorov, A. et al. 3D Slicer as an image computing platform for the Quantitative Imaging Network. Magn. Reson. Imaging 30, 1323–1341 (2012).

43. Hatamizadeh, A. et al. Swin UNETR: swin transformers for semantic segmentation of brain tumors in MRI images. International MICCAI brainlesion workshop. (Springer International Publishing, Cham, 2021).

44. Xiao, H., Li, L., Liu, Q., Zhu, X. & Zhang, Q. Transformers in medical image segmentation: a review. Biomed. Signal. Process. Control 84, 104791 (2023).

45. Tang, Y. et al. Self-supervised pre-training of swin transformers for 3D medical image analysis. Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 20730–20740 (2022).

46. Loshchilov, I. & Hutter, F. Decoupled weight decay regularization. Preprint at. [https://doi.org/10.48550/arXiv.1711.05101](https://doi.org/10.48550/arXiv.1711.05101) (2019).

47. Yeung, M., Sala, E., Schönlieb, C.-B. & Rundo, L. Unified focal loss: generalising Dice and cross entropy-based losses to handle class imbalanced medical image segmentation. Comput. Med. Imaging Graph. 95, 102026 (2022).

48. Reinke, A. et al. Understanding metric-related pitfalls in image analysis validation. Nat. Methods 21, 182–194 (2024).

49. Raina, V. et al. Tackling bias in the Dice similarity coefficient: introducing nDSC for white matter lesion segmentation. IEEE 20th International Symposium on Biomedical Imaging (2023).

50. Zivadinov, R. et al. Evolution of atrophied T2 lesion volume in primaryprogressive multiple sclerosis: results from the phase 3 ORATORIO study. J. Neurol. Neurosurg. Psychiatry 95, 536–543 (2024).

51. Antun, V., Renna, F., Poon, C., Adcock, B. & Hansen, A. C. On instabilities of deep learning in image reconstruction and the potential costs of AI. Proc. Natl. Acad. Sci. 117, 30088–30095 (2020).

52. La Rosa, F. et al. Multiple sclerosis cortical and WM lesion segmentation at 3T MRI: a deep learning method based on FLAIR and MP2RAGE. NeuroImage Clin. 27, 102335 (2020).

53. Calabrese, M. et al. Effect of disease-modifying drugs on cortical lesions and atrophy in relapsing–remitting multiple sclerosis. Mult. Scler. J. 18, 418–424 (2012).

54. Faizy, T. D. et al. Development of cortical lesion volumes on double inversion recovery mri in patients with relapse-onset multiple sclerosis. Front. Neurol. 10, 133 (2019).

## Acknowledgements

This work was supported in part by Genentech, Inc. as part of a research collaboration. The ORATORIO clinical trial from which data was repurposed for this study was sponsored by F. Hoffmann–La Roche Ltd/Genentech, Inc. The authors thank the participants and investigators of the ORATORIO trial for their contributions, and express their gratitude to Donna Goldman and Mark Cabatingan for their support in facilitating this research collaboration.

## Author contributions

M.G.D. and R.Z. conceived and designed the study. M.G.D. supervised the project, performed image and statistical analyses, contributed to AI model development, and drafted the manuscript. N.B., A.B. and D.J. performed

image processing, cortical lesion segmentation, blinded image review, and contributed to data interpretation. S.N., M.M.S. and M.D.S. contributed to methodology, data interpretation, and critical revision of the manuscript. J.P. and contributed to study design, facilitated access to clinical trial imaging data, contributed to statistical analysis (J.P.), and critically revised the manuscript. R.Z. supervised lesion review and contributed to data interpretation and manuscript revision. All authors reviewed and approved the final manuscript.

## Competing interests

M.G.D. has received research grants from Novartis, Bristol Myers Squibb,Mapi Pharma, Merck Serono, Keystone Heart Ltd., Protembis GmbH, and V-Wave Ltd., and consulting fees from Bristol Myers Squibb, Merck Serono, and Keystone Heart Ltd. NB serves on the editorial board of Neurology and Journal of Neuroimaging. He has received compensation for serving as a deputy editor for Journal of Magnetic Resonance Imaging. He has received research support from Genentech. A.B. and D.J. have nothing to report. S.N. has received research grants from Atara Biotherapeutics, Merck, and Biogen. M.D.S. has received research grants from Atara Biotherapeutics, Merck, and Biogen. M.M.S. serves on the editorial board of Neurology and Frontiers in Neurology and Multiple Sclerosis Journal, receives research support from the Dutch MS Research Foundation, Eurostars-EUREKA, ARSEP, Amsterdam Neuroscience, MAGNIMS, and ZonMW and has served as a consultant for or received research support from EIP Pharma, Atara Biotherapeutics, Biogen, Celgene/Bristol Meyers Squibb, Genzyme, MedDay, and Merck. J.P. and D.C. are employees of Genentech, Inc. R.Z. received personal compensation from Bristol Myers Squibb, EMD Serono, Sanofi, Janssen, Biogen, Filterlex for speaking and consultant fees. He received financial support for research activities from Sanofi, Novartis, Bristol Myers Squibb, Octave, Mapi Pharma, CorEvitas, Protembis, Filterlex and V-WAVE Medical.

## Additional information

Supplementary information The online version contains supplementary material available at [https://doi.org/10.1038/s43856-026-01683-7](https://doi.org/10.1038/s43856-026-01683-7).

Correspondence and requests for materials should be addressed to Michael G. Dwyer.

Peer review information Communications Medicine thanks Salem Hannoun and the other, anonymous, reviewer(s) for their contribution to the peer review of this work. A peer review file is available.

Reprints and permissions information is available at [http://www.nature.com/reprints](http://www.nature.com/reprints)

Publisher’s note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Open Access This article is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License, which permits any non-commercial use, sharing, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if you modified the licensed material. You do not have permission under this licence to share adapted material derived from this article or parts of it. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by-nc-nd/4.0/](http://creativecommons.org/licenses/by-nc-nd/4.0/).

© The Author(s) 2026