**Article**

[https://doi.org/10.1038/s42256-024-00807-9](https://doi.org/10.1038/s42256-024-00807-9)

# Foundation model for cancer imaging biomarkers

Received: 9 June 2023

Accepted: 8 February 2024

Published online: 15 March 2024

Check for updates

**Suraj Pai  1,2,3, Dennis Bontempi  1,2,3, Ibrahim Hadzic  1,2,3, Vasco Prudente  1,2,3, Mateo Sokač**<strong><sup>4,5</sup></strong>**, Tafadzwa L. Chaunzwa**<strong><sup>1,3</sup></strong>**, Simon Bernatz  1,3, Ahmed Hosny**<strong><sup>1,3</sup></strong>**, Raymond H. Mak  1,2, Nicolai J. Birkbak  4,5 & Hugo J. W. L. Aerts  1,2,3,6**

Foundation models in deep learning are characterized by a single large-scale model trained on vast amounts of data serving as the foundation for various downstream tasks. Foundation models are generally trained using self-supervised learning and excel in reducing the demand for training samples in downstream applications. This is especially important in medicine, where large labelled datasets are often scarce. Here, we developed a foundation model for cancer imaging biomarker discovery by training a convolutional encoder through self-supervised learning using a comprehensive dataset of 11,467 radiographic lesions. The foundation model was evaluated in distinct and clinically relevant applications of cancer imaging-based biomarkers. We found that it facilitated better and more efficient learning of imaging biomarkers and yielded task-specific models that significantly outperformed conventional supervised and other state-of-the-art pretrained implementations on downstream tasks, especially when training dataset sizes were very limited. Furthermore, the foundation model was more stable to input variations and showed strong associations with underlying biology. Our results demonstrate the tremendous potential of foundation models in discovering new imaging biomarkers that may extend to other clinical use cases and can accelerate the widespread translation of imaging biomarkers into clinical settings.

Foundation models, popularized recently due to their unprecedented performance in language, vision and several other domains<sup>1</sup>, are large deep-learning models trained on extensive amounts of unannotated data serving as the base for a wide range of downstream tasks. In the field of natural language processing, for example, foundation models drive the successes of applications such as ChatGPT<sup>2</sup>, BERT<sup>3</sup> and CLIP<sup>4</sup>. Similarly, foundation models, such as SimCLR<sup>5</sup> and DINO<sup>6</sup>, have reported considerable success in computer vision applications.

Medicine represents a vast potential for foundation models as labelled data are scarce, while multimodal data, such as medical images, biologic and clinical notes, are frequently collected in routine clinical care<sup>7</sup>. Indeed, different applications of foundation models, such as augmented surgical procedures, bedside decision support, interactive radiology reports and note-taking, have been reported<sup>8</sup>.

While many studies investigating imaging-based biomarkers incorporate supervised deep-learning algorithms into their models<sup>9–11</sup>, they

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Artificial Intelligence in Medicine (AIM) Program, Mass General Brigham, Harvard Medical School, Harvard Institutes of Medicine, Boston, MA, USA. <sup>2</sup>Radiology and Nuclear Medicine, CARIM and GROW, Maastricht University, Maastricht, the Netherlands. <sup>3</sup>Department of Radiation Oncology, Brigham and Women’s Hospital, Dana-Farber Cancer Institute, Harvard Medical School, Boston, MA, USA. <sup>4</sup>Department of Molecular Medicine, Aarhus University Hospital, Aarhus, Denmark. Department of Clinical Medicine, Aarhus University, Aarhus, Denmark. Department of Radiology, Brigham and Women’s Hospital, Dana-Farber Cancer Institute, Harvard Medical School, Boston, MA, USA.  e-mail: [haerts@bwh.harvard.edu](mailto:haerts@bwh.harvard.edu)</span></small>

b

![](images/page_1_image_2.jpg)

![](images/page_1_image_3.jpg)

![](images/page_1_image_4.jpg)

![](images/page_1_image_5.jpg)

![](images/page_1_image_6.jpg)

a

![](images/page_1_image_8.jpg)

![](images/page_1_image_9.jpg)

![](images/page_1_image_11.jpg)

![](images/page_1_image_12.jpg)

n = 11,467 lesions

![](images/page_1_image_14.jpg)

![](images/page_1_image_15.jpg)

Volumes with lesions

Contrastive learning

![](images/page_1_image_18.jpg)

Random volumes without lesions

![](images/page_1_image_20.jpg)

Foundation model

![](images/page_1_image_22.jpg)

Foundation model

![](images/page_1_image_24.jpg)

Biomarker discovery

## Technical validation

![](images/page_1_image_27.jpg)

![](images/page_1_image_28.jpg)

DeepLesion n = 2,610

![](images/page_1_image_30.jpg)

DeepLesion n = 1,220

DeepLesion n = 1,221

Use case 1: lesion anatomical site classication

## Diagnostic biomarker

![](images/page_1_image_35.jpg)

![](images/page_1_image_36.jpg)

## Prognostic biomarker

![](images/page_1_image_38.jpg)

![](images/page_1_image_39.jpg)

Use case 2: nodule malignancy classication

![](images/page_1_image_41.jpg)

![](images/page_1_image_42.jpg)

![](images/page_1_image_43.jpg)

Use case 3: classication of NSCLC overall survival

Approach 1: linear classier on extracted features

Lesion volume

![](images/page_1_image_47.jpg)

![](images/page_1_image_48.jpg)

![](images/page_1_image_49.jpg)

Train linear classier on extracted features

## Approach 2: transfer learning

![](images/page_1_image_52.jpg)

Lesion volume

Initialize weights from model weightsfoundation model

![](images/page_1_image_55.jpg)

Train task-specic model

## Comparison against existing baseline approaches

Supervised approaches

![](images/page_1_image_59.jpg)

Random initialization

![](images/page_1_image_61.jpg)

Quantitative analysis

Transfer learning

## State-of-the-art pretrained models

![](images/page_1_image_65.jpg)

Med3D (MedicalNet)

![](images/page_1_image_67.jpg)

Models Genesis

![](images/page_1_image_69.jpg)

ROCs

![](images/page_1_image_71.jpg)

Limited data evaluation

![](images/page_1_image_73.jpg)

Clinical performance

Qualitative analysis

![](images/page_1_image_76.jpg)

Feature visualization

![](images/page_1_image_78.jpg)

Saliency maps

Stability analysis

Biological analysis

![](images/page_1_image_82.jpg)

![](images/page_1_image_83.jpg)

Test–retest

![](images/page_1_image_85.jpg)

Input perturbations

![](images/page_1_image_87.jpg)

Genomic associations

![](images/page_1_image_89.jpg)

Resource constraints

d, Performance evaluations: we compared the performance of the foundation model against supervised models, trained from random initialization and transfer-learned, through fine-tuning, from a different task. Publicly available state-of-the-art models, Med3D and Models Genesis, were also compared against our foundation model using identical implementation approaches. The comparison was made through several criteria for the different use cases, including quantitative performance, stability, biological and efficiency analysis.

## Fig. 1 | General overview of the study. a, Foundation model pretraining: a

foundation model, specifically a deep convolutional encoder, was pretrained by contrasting volumes with and without lesions. b, Clinical application of the foundation model: the foundation model was used to extract biomarkers and subsequently evaluated on three classification tasks using diverse datasets. c, Foundation model implementation approaches: the foundation model was implemented on specific use cases by (1) training a linear classifier on extracted features or (2) through transfer learning by fine-tuning all model parameters.

are typically applied in scenarios where large datasets are available for training and testing. The quantity and quality of annotated data are strongly linked to the robustness of deep-learning models. However, access to large amounts of annotated data for specialized applications is often challenging and demands expertise, time and labour. In such scenarios, many investigators fall back on traditional handcrafted or engineered approaches based on defined mathematical and statistical algorithms that analyse attributes such as the shape and texture of objects in images, which limit the scope of discovery. This caveat is commonplace in many scenarios where insights from imaging-based biomarkers have great potential in informing clinical care.

Foundation models are generally pretrained using self-supervised learning (SSL), a set of methods that leverage innate information available within data by learning generalized, task-agnostic representations from large amounts of unannotated samples. Existing literature<sup>12</sup> has suggested several strategies, such as image reconstruction, to pretrain networks to learn these representations. Following pretraining, foundation models can be applied to task-specific problems, improving generalization, especially in tasks with small datasets. The expanding literature on SSL in medical imaging<sup>13</sup> focuses primarily on two-dimensional (2D) images (X-ray, whole slide images, dermatology images, fundus images and so on) for diagnostic applications. There is still limited evidence investigating whether SSL can help train foundation models that learn general, robust and transferrable representations that can act as imaging biomarkers, especially prognostic, for tasks of clinical relevance.

In this study, we investigated whether foundation models can improve the development of deep-learning-based imaging biomarkers, especially in limited dataset-size scenarios. The foundation model, a convolutional encoder, was self-supervised pretrained on 11,467 diverse and annotated lesions identified on computed tomography (CT) imaging from 2,312 unique patients<sup>14</sup> (Fig. 1a). The model was first technically validated by classifying lesion anatomical site (use case 1). Subsequently, it was applied to two clinically relevant applications: developing a diagnostic biomarker that predicts the malignancy of lung nodules (use case 2) and a prognostic biomarker for non-small cell lung cancer (NSCLC) tumours (use case 3; Fig. 1b). We evaluated two distinct implementation approaches of incorporating a pretrained foundation model into training pipelines for downstream tasks: using the foundation model as a feature extractor followed by a linear classifier and another where the foundation model is fine-tuned through transfer learning. The performance of the foundation model approaches was compared to several existing baselines developed using supervised approaches and publicly available pretrained models. Our analysis examines effective pretraining techniques, performance in limited data scenarios, consistency in test–retest and inter-reader evaluations and the interpretability of findings through deep-learning attribution methods along with their biological relevance to gene expression data. Our results demonstrate the potential of foundation models in discovering new imaging biomarkers and their particular strength in applications with limited dataset sizes. This evidence may extend to other clinical use cases and imaging modalities and can accelerate the widespread development and translation of imaging biomarkers into clinical settings.

## Results

We developed a deep-learning foundation model using SSL and tested the model’s performance in three distinct use cases. The study design and the pretraining process are outlined in Fig. 1. We trained a single foundation model using a dataset with 11,467 annotated CT lesions identified from 2,312 unique patients. Lesion findings were diverse and included multiple lesions, such as lung nodules, cysts and breast lesions, among numerous others. A task-agnostic contrastive learning strategy was used to pretrain the model on these lesion findings (Fig. 1a). We showed the applicability of our pretrained foundation model to several tasks through the evaluation on three diverse clinical applications over five distinct datasets (Fig. 1b).

## Pretraining strategy selection

We compared simple auto-encoder pretraining and several stateof-the-art self-supervised pretraining approaches—namely SimCLR<sup>5</sup>, $\mathsf { S w A V } ^ { 1 5 }$ and NNCLR16—against the modified version of SimCLR developed in our study (Methods). We evaluated pretraining strategies on the technical validation use case of lesion anatomical site classification by comparing linear classifiers trained on top of features extracted from each of the chosen strategies. We observed that our modified SimCLR pretraining surpassed all others $(P < 0.001)$ in balanced accuracy (Fig. 2a) and mean average precision (mAP) (Fig. 2b), achieving a balanced accuracy of 0.779 (95% confidence interval (CI) 0.750–0.810) and mAP = 0.847 (95% CI 0.750–0.810). As expected, the second best-performing approach was SimCLR (balanced accuracy 0.696 (95% CI 0.663–0.728); mAP = 0.779 (95% CI 0.749–0.811)). The auto-encoder approach, previously popular for pretraining, performed the worst compared to state-of-the-art contrastive SSL approaches.

When limited data (50, 20 and 10%) was used for downstream task training, our method demonstrated consistently improved performance. More importantly, it remained robust as evidenced by the smallest decline in balanced accuracy and mAP of 9 and 12%, respectively, when reducing training data from 100 to 10%.

## Lesion anatomical site classification (use case 1)

As a technical validation of the foundation model, we selected an in-distribution task (that is, sourced from the same cohort as the foundation model pretraining) and developed classification models to predict anatomical sites on a training and tuning dataset totalling 3,830 lesions (use case 1, Fig. 1b). On a held-out test set of 1,221 lesions, we evaluated the performance of two different implementations of the foundation model (Fig. 1c).

We found that foundation model implementations showed superiority over compared baseline methods (Fig. 2c,d). The fine-tuned foundation model, denoted Foundation (fine-tuned), with a mAP of 0.857 (95% CI 0.828–0.886) significantly (P < 0.05) outperformed all baseline methods on mAP. With a balanced accuracy of 0.804 (95% CI 0.775–0.835), a significant (P < 0.01) improvement in balanced accuracy was also observed in comparison to all baselines except Med3D (fine-tuned), where the improvement was borderline (P = 0.059).

Features extracted from the foundation model, Foundation (features), when linearly classified, showed significantly improved performance in balanced accuracy and mAP over features extracted from Med3D (ref. 17) and Models Genesis<sup>18</sup> baseline methods. Models fine-tuned using compute-intensive supervised deep-learning methods—Supervised, Med3D (fine-tuned) and Models Genesis (fine-tuned)—did not significantly improve in balanced accuracy and mAP over the simple linear classification of foundation model features. Moreover, when considering only mAP, the simple linear classification significantly (P < 0.05) outperformed all other implementations. To provide deeper insight into feature separability that allows for such strong linear classification performance, we attempted to explore visual associations by interpreting projected features (Extended Data Fig. 1). We observed that features from the pretrained foundation model provided consistently interpretable and well-separated clusters across different settings. Modelling using features also provided a computational benefit, with both memory and time, over deep-learning training (Extended Data Fig. 2).

The performance advantage of the foundation model was even stronger in limited data scenarios (Fig. 2c,d). When we reduced training data to 50% (n = 2,526), 20% (n = 1,010) and 10% (n = 505), Foundation (features) significantly improved balanced accuracy and mAP over every baseline method. Foundation (fine-tuned) showed a larger drop in performance and failed to improve significantly over baseline implementations as training data were decreased (losing significance from 20% onward). Individual comparisons between each model can be found in Extended Data Fig. 3. To show the applicability of our approach across the various anatomical sites, we provide a site-wise breakdown of performance in Extended Data Fig. 4.

![](images/page_3_chart_2.jpg)

![](images/page_3_chart_3.jpg)

c

![](images/page_3_chart_5.jpg)

![](images/page_3_chart_6.jpg)

d

e

![](images/page_3_chart_9.jpg)

f

![](images/page_3_chart_11.jpg)

![](images/page_3_chart_12.jpg)

![](images/page_3_chart_13.jpg)

Fig. 2 | Comparison of pretraining strategies and performance evaluation for lesion anatomical site (use case 1) and nodule malignancy classification (use case 2). We determined the best pretraining approach for our foundation model on their ability to extract features that can be linearly classified to best predict lesion anatomical site. a,b, Different pretraining approaches were evaluated using balanced accuracy (BA) (a) and mAP (b). c,d, After pretraining our foundation model using the best strategy, we adapted them to use case 1, lesion anatomical site classification, and compared them against baseline methods using balanced accuracy (c) and mAP (d). We show performance on these metrics aggregated across eight anatomical sites when trained on the full training set and when the training data percentage decreased to 50, 20 and 10%. e,f, Similar to use case 1,

![](images/page_3_chart_16.jpg)

![](images/page_3_chart_17.jpg)

![](images/page_3_chart_18.jpg)

![](images/page_3_chart_19.jpg)

we implemented our foundation model on use case 2 and compared it against baseline methods using the AUC-ROC (e) and mAP (f). Both metrics were computed when trained on the full and 50, 20 and 10% of the dataset. In e,f, Models Genesis approaches are shaded and/or dotted as they were trained on the same data split of LUNA16 and therefore do not present a fair comparison due to overfitting. For use case 2, we also added a supervised model fine-tuned through transfer learning from use case 1. The error bars for a–f show 95% CIs of the estimates and the bar centre shows the mean estimate of the displayed metric. The estimates were computed by generating a bootstrap distribution with 1,000 resamples for datasets with n = 1,221 samples (a–d) and n = 170 samples (e,f).

## Nodule malignancy prediction (use case 2)

To assess the generalizability of the foundation model, we chose an out-of-distribution task (that is, belonging to a cohort different from the pretraining) and trained classification models to predict the malignancy of 507 lung nodules from the LUNA16 dataset (use case 2 in Fig. 1b). We then evaluated performance on a separate test set of 170 nodules.

LUNG1

a

![](images/page_4_chart_4.jpg)

![](images/page_4_chart_5.jpg)

![](images/page_4_chart_6.jpg)

![](images/page_4_chart_7.jpg)

![](images/page_4_chart_8.jpg)

c

![](images/page_4_chart_10.jpg)

d

![](images/page_4_chart_12.jpg)

![](images/page_4_chart_13.jpg)

![](images/page_4_chart_14.jpg)

![](images/page_4_chart_15.jpg)

**Fig. 3 | Performance of the foundation model for prognostication of NSCLC tumours (use case 3).** We compared the foundation model implementation approaches against baseline methods using the AUC. a,c, Each implementation was adapted for 2 year overall survival classification, trained on the HarvardRT dataset and evaluated on LUNG1 (a) and RADIO (c) datasets. b,d, Kaplan–Meier curves for groups stratified by model predictions from the best performing among implementation approaches are shown for LUNG1 (b) and RADIO (d). To ensure a fair comparison, we calculated the threshold to split the risk groups on the HarvardRT tuning set for each implementation. Kaplan–Meier curves for all approaches can be found in Extended Data Fig. 6. The 95% CI of the estimates is shown by error bars in a,c and error bands in b,d. The measure of centre for the error bars is the mean estimate of AUC and the measure of centre for the error bands is the Kaplan–Meier estimate of the survival function. The estimates for the bar plots in a and c have been computed through a bootstrap distribution with 1,000 resamples using dataset sizes of n = 420 and n = 133, respectively.

a

![](images/page_5_chart_3.jpg)

b

![](images/page_5_chart_5.jpg)

![](images/page_5_chart_6.jpg)

d

Fig. 4 | Input and test–retest stability of the foundation model. We analysed input stability on the LUNG1 dataset and test–retest robustness on the RIDER dataset by comparing between Foundation (features) and Supervised (fine-tuned) (best performing, overall for LUNG1 and RADIO use cases). a, We compared ICC between test–retest model predictions on the RIDER dataset $(n = 26)$ . b, We further visualize the linearity between flattened features extracted from test and retest scans on the RIDER dataset. c, We show the sampling distribution for input perturbations that are used to simulate interreader variability. We perturbed across x, y and z axes, although the distribution is shown only for x and y perturbations for simplicity. d, We compared the stability of the features across models using mean-squared error (MSE) between

The approach of fine-tuning the foundation model, Foundation (fine-tuned), with an area under the curve (AUC) = 0.944 (95% CI 0.907–0.972) and mAP = 0.953 (95% CI 0.915–0.979) resulted in significant $(P < 0.01)$ superiority over most of the baseline implementations (Fig. 2e,f). The implementation Med3D (fine-tuned), with $AUC = 0.917$ (95% CI 0.871–0.957) and mAP = 0.9307 (95% CI 0.888–0.964), performs slightly worse than our model, but this is not significant $(P = 0.134)$ . For features extracted from our foundation model, similar to use case 1, our implementation surpasses (P < 0.001) baseline feature-based implementations. Notably, none of the deep-learning fine-tuned baselines significantly improve over linear classification. The baseline Models Genesis implementation was excluded in this analysis as this model was pretrained on the same dataset and, therefore, does not indicate a fair comparison.

![](images/page_5_chart_10.jpg)

Again, the Foundation (features) approach shows improved performance in reduced data analyses, dominating all baselines $(P < 0.05)$ on 50% (n = 254), 20% (n = 101) and 10% (n = 51) training data. Foundation (fine-tuned) shows superior performance over all baselines at 50% but shows large drops in performance from a 20% reduction onward. Med3D (fine-tuned), which performed well on the full dataset, shows a large drop from 50% data reduction onward. Detailed comparisons can be found in Extended Data Fig. 5a.

![](images/page_5_chart_12.jpg)

e

![](images/page_5_chart_14.jpg)

feature values across all the trials. e, We demonstrated the prognostic stability of models when the input seed point is perturbed, estimated through calculating AUC for 2-year survival from model predictions. The error bars in a represent the 95% CI of the estimates and the bar centre is the mean estimate. For the box plots (d,e), the centre line shows the median, the box edges represent first and third quartiles and the whiskers extend to 1.5 times the inter-quartile range. The distribution of the data is shown alongside the box plot. Each AUC and MSE measure in the box plots (d,e) have been computed on a dataset with n = 422 samples and the distribution of the measures are obtained from 50 independent perturbation trials.

## NSCLC prognostication (use case 3)

Next, we evaluated the efficacy of our foundation model in another clinically relevant use case to capture prognostic radiographic phenotypes of NSCLC tumours. We trained and tuned prognostication models using data from the HarvardRT (n = 291) cohort to predict 2 year overall survival after treatment and then compared the performance of the foundation model and baseline implementations on two independent testing cohorts, LUNG1 (NSCLC-Radiomics) (n = 420) and RADIO (NSCLC-Radiogenomics) (n = 133) (use case 3 in Fig. 1b).

In the LUNG1 cohort, features extracted from the foundation model followed by a linear classifier, Foundation (features), exceeded all baseline performances with an AUC of 0.638 (95% CI 0.584–0.692) (Fig. 3a). All comparisons were significant $(P < 0.05)$ except for Med3D (fine-tuned), where borderline significance was observed $(P = 0.053)$ Deep-learning-based implementations in the baseline comparisons did not perform strongly on this use case. In addition to AUC, we plotted Kaplan–Meier estimates for the top-performing implementations (Fig. 3b). Foundation (features) provided the best stratification $(P < 0.001)$ , indicating its ability to determine appropriate risk groups on the basis of mortality. More detailed analyses can be found in Extended Data Figs. 5b and 6.

For the RADIO cohort, Foundation (features) shows the best performance with an AUC of 0.653 (95% CI 0.532–0.771). Similar to the LUNG1 cohort, deep-learning implementations did not demonstrate superior performance (Fig. 3c). Due to the small sample size, none of the models showed significant differences from the rest $(P > 0.05)$ except for the Foundation (features) improving over the Supervised model, which had near-random performance (AUC = 0.520). Kaplan– Meier analysis showed that the sole model that offered significant stratification was the Foundation (features) with P = 0.009 (Fig. 3d).

## Stability of the foundation model

We evaluated the stability of our foundation model through a test– retest scenario and an inter-reader variability analysis. We used scans from 26 patients from the RIDER dataset<sup>19</sup>, routinely used for test– retest robustness analysis in tumour imaging<sup>19–21</sup>. We found that predictions from the overall best-performing models on LUNG1 and RADIO: Foundation (features) and Supervised (fine-tuned) had high stability with intraclass correlation coefficient (ICC) values of 0.984 and 0.966, respectively. Furthermore, the test–retest features for both networks were strongly correlated (Fig. 4a,b).

To evaluate stability against inter-reader variability, we used the LUNG1 dataset and perturbed the input seed point to extract the three-dimensional (3D) volume, simulating variations among human readers (Fig. 4c). We found that the Foundation (features) had significantly (P < 0.05) higher stability against simulated inter-reader variations in feature differences and prediction performance (Fig. 4d,e).

## Saliency maps for fine-tuned foundation models

To gain insight into regions of the input volumes that contribute to a given prediction, we used gradient-based saliency maps for Foundation (fine-tuned) on three selected use cases (as depicted in Fig. 5).

Our analysis revealed that for each use case, the focus was primarily around tissues within or in proximity to the tumour, which is consistent with research demonstrating the tumour microenvironment’s influence on cancer development<sup>22</sup> and prognosis. Specifically, in use case 1 (Fig. 5a), the focus was mainly on areas surrounding the lesions, such as the parenchyma and bone regions in the lung and the trachea in mediastinal lesions. For use case 2 (Fig. 5b), tissues of the nodule were highlighted, avoiding high-density bone regions. Use case 3 (Fig. 5c) primarily attributed areas surrounding the centre of mass of the tumour, with some contribution from high-density bone regions. Overall, these findings indicated that the areas that contribute to the networks’ predictions varied in accordance with the specific use case, with the tumour and surrounding tissues playing a pivotal role.

## Underlying biological basis of the foundation model

Finally, we investigated the biological basis of our foundation model by analysing gene expression data associated with model predictions for 130 participants from the RADIO dataset. To identify relevant genes, we selected the top 500 genes and performed a correlation analysis, comparing Foundation (features) and Supervised (fine-tuned) predictions with gene expression profiles. We found that absolute correlation coefficients between gene expression profiles and model predictions were significantly higher (P = 0.008) for the foundation model, indicating a stronger association with underlying tumour biology (Fig. 6a).

Additionally, we examined the genes associated with these models through a gene-set enrichment analysis (genes with a correlation coefficient >0.1). Our analysis revealed that the foundation model showed an enrichment pattern of immune-associated pathways, including interferon signalling, interferon gamma signalling, major histocompatibility complex class II antigen presentation and PD-1 signalling. Conversely, while the supervised model did show enrichment of individual pathways, no identifiable pattern was observed (Fig. 6b).

## Discussion

In this study, we demonstrated that our foundation model, trained using self-supervised contrastive learning, provided robust performance in predicting anatomical site, malignancy and prognosis across three different use cases in four cohorts. Several studies<sup>23–25</sup> have demonstrated the efficacy of SSL in medicine where only limited data might be available for training deep-learning networks. Our findings complement and extend this for identifying reliable imaging biomarkers for cancer-associated use cases. We showed that our foundation model provided superior performance for anatomical lesion site classification on average and across individual anatomical sites, even when very few training samples were available for that site. Similarly, for malignancy prediction, our model outperformed all other baseline approaches. In both these use cases, the benefit of our model was especially evident in limited data scenarios. Modelling using features extracted from the foundation model was the most robust across these use cases when subjected to drops in training data, offering stable performance even when data sizes were considerably reduced, for example, using only 51 samples in use case 2. Using these features provided the best performance on small cohorts in predicting prognosis and also demonstrated significant stratification of patients by their associated risk for each of the LUNG1 and RADIO cohorts (P < 0.01). Feature-based implementations were also computationally efficient when considering both time and memory. Additionally, features and predictions from the foundation model features were found to be highly stable against inter-reader and test–retest variations. Regarding interpretability, we observed that models focused on varying regions of the tumour and surrounding tissue relevant to the associated use case. To gain insight into the underlying biological associations of these features, RNA sequencing analysis combined with imaging data showed that these features correlated with immune-associated pathways.

Image-biomarker studies for predicting endpoints, such as overall survival on small cohorts, largely rely on statistical feature extraction (engineered radiomics) and classical machine learning-based modelling. These require precise 3D segmentations for feature extraction, increasing the annotation burden of these studies. Moreover, these statistical features are affected by several confounders, such as inter-reader variability in segmentations<sup>26</sup> and acquisition settings of the scanners<sup>27</sup>, limiting their applicability in diverse settings. Deep-learning methods, in comparison, are robust to differences in acquisition and segmentation variability and provide improved performance<sup>10</sup>. Surveying diagnostic biomarker studies, Shen et al.<sup>28</sup> trained a simple deep convolutional network to extract features from lung nodules followed by malignancy classification using a support vector machine, possibly one of the first convolutional approaches for this use case. In a subsequent study, Shen et al.<sup>29</sup> proposed a new multi-crop convolutional neural networks (CNN) architecture and demonstrated improved performance over auto-encoder-based pre-training and radiomic feature-based training. Kumar et al.<sup>30</sup> identified radiomic sequences through deep convolutional encoders to determine lung nodule malignancy. These developed approaches were specific to nodule malignancy classification, and it is difficult to determine their transferability to other use cases. By contrast, our approach is generalizable to multiple use cases, and for nodule malignancy, we obtain high performance using significantly lesser training data, only 338 nodules (due to our more stringent exclusion criteria). Considering prognostic biomarkers, Hosny et al.<sup>10</sup> trained a deep-learning model for lung cancer prognostication using several multi-institutional cohorts and demonstrated strong performance over traditional radiomics. Haarburger et al.<sup>31</sup> presented a deep convolutional network-based approach to predict survival endpoints on the LUNG1 dataset. Mukherjee et al.<sup>32</sup> developed a shallow CNN for predicting overall survival by round-robin training on four different cohorts and additionally observed that their model transferred well to predicting nodule malignancy. A general trend observed across these studies was that the performance of deep-learning models was more robust when larger and multi-institutional cohorts were available for training, and validation was generally performed on smaller cohorts. A demonstrated strength of our approach is that training on smaller cohorts performs well in larger validation cohorts.

![](images/page_7_image_2.jpg)

Fig. 5 | Saliency maps for fine-tuned foundation models. a–c, We generated gradient-based saliency maps for each of the fine-tuned foundation models from use cases 1 (a), 2 (b) and 3 (c) using smooth guided back-propagation and visualized salient regions on two samples from corresponding test datasets. The first and fourth columns show the central axial slice (50 × 50 mm) of the volume

Advances in deep learning, such as SSL, have translated well to medical imaging use cases, with several studies incorporating pretraining for improved performance<sup>23,25,33,34</sup>. More recently, foundation models have become popular for their ability to learn general concepts adaptable to various tasks. Zhou et al.<sup>35</sup> proposed a foundation model where a visual transformer was trained on 1.6 million retinal images and validated on ocular disease use cases. Azizi et al.<sup>36</sup> presented distinct foundation models for five domains trained in a multi-step approach with different amounts of pretraining data for each (ranging from 8,000 to 2.2 million images). Azad et al.<sup>37</sup> conducted an extensive review, highlighting the development of diverse foundation models, both generalist and more specific, across several medical imaging domains.

Developing a reliable and reproducible foundation model for a specific domain involves the consideration of several design choices. Cole et al.<sup>38</sup> present empirical observations on the quantity of pretraining data, the impact of the pretraining domain, the quality of data and task difficulty when using contrastive pretraining methods. They show a saturation point associated with pretraining dataset size and diminishing returns beyond this point. This point largely depends on the nature and sizes of training data in the downstream task. In our study, we pretrained on 11,467 lesion volumes and randomly sampled volumes, from 5,513 unique CT scans, leveraging not only one of the largest lesion-specific datasets but also one of the largest pretraining 3D CT datasets. The only other study we know that uses more data is by Ghesu et al.<sup>25</sup> where 24,000 CT scans are used for pretraining. Cole et al.<sup>38</sup> also showed that pretraining using in-domain data, semantically connected to the downstream task, has a huge impact besides scale of the pretraining data. Azizi et al.<sup>36</sup> also observed improvements when incorporating in-domain data, even when the number of samples used was smaller. In the context of our study, our pretraining process is the closest to the domain of oncological image biomarkers; as a result, improvements over more out-of-domain pretraining methods are seen.

![](images/page_7_image_7.jpg)

provided as input to the model. The second and fifth columns show isolines for saliency contours overlayed on the image. Finally, the third and sixth columns show saliency maps highlighting areas of the input volume that contribute the most to a change in the output prediction.

Despite the strengths outlined in our study, we recognize several limitations that need to be addressed before the clinical applicability of our foundation model. First, the retrospective nature of this study constrains our ability to assess the real-world practicality of model-based biomarkers. Second, evaluating the model’s reliability and reproducibility across diverse demographic groups and various biomarker discovery tasks is crucial to ensure broad applicability. This includes examining how well the model handles distribution shifts between the pretraining and application phases. Another key consideration is investigating whether a larger volume of pretraining data could enhance model performance, particularly for complex tasks. Additionally, since imaging features alone may not suffice for comprehensive clinical decision making, integrating clinical data as covariates could notably improve the model’s effectiveness. Third, a significant challenge with deep-learning models, including ours, is their ‘black box’ nature, which limits interpretability and explainability. Although we used established saliency attribution methods to interpret our model’s predictions, the technical limitations<sup>39,40</sup> of these methods may restrict the applicability of the insights gained. Furthermore, our initial biological association analysis, aimed at explaining the model’s decisions, is preliminary and requires more rigorous investigation for a concrete understanding.

a

![](images/page_8_chart_3.jpg)

b

![](images/page_8_chart_5.jpg)

Fig. 6 | Underlying biological basis of the foundation model. We compared the Foundation (features) and Supervised (fine-tuned) (best-performing models on the RADIO dataset) model predictions with gene expression profiles. a, Box plot of absolute correlation coefficients (y axis) of selected genes against model predictions (x axis) across n = 130 samples. Statistical significance between the two groups is determined through a two-sided Wilcoxon signed rank test. b, Gene-set enrichment analysis of genes with correlation coefficient greater

In conclusion, our foundation model offers a powerful and reliable framework for discovering cancer imaging biomarkers, especially in small datasets. Furthermore, it surpasses current deep-learning techniques in various tasks while fitting conveniently into existing radiomic research methods. This approach can potentially uncover new biomarkers contributing to research and medical practice. We share our foundation model and reproducible workflows so that more studies can investigate our methods, determine their generalizability and incorporate them into their research studies.

![](images/page_8_chart_9.jpg)

than 0.1 revealed for the foundation (left) and supervised model predictions (right). Genetic pathways are shown on the y axis, and the gene ratio is shown on the x axis. Gene count and adjusted P values are also shown in the legend. False discovery rates are used to adjust the P values for multiple comparisons. The box plots in a are defined by the median as the centre line, first and third quartiles as the box edges and 1.5 times the inter-quartile range as the whiskers. MHC, major histocompatibility complex.

## Methods

## Study population

We use a total of five distinct datasets: four of which are publicly accessible and one is an internal dataset. These were acquired from various institutions as components of separate investigations (Extended Data Fig. 9).

DeepLesion<sup>14</sup> is a dataset comprising 32,735 lesions from 10,594 studies of 4,427 unique patients collected over two decades from the National Institute of Health Clinical Center PACS server. Various lesions, including kidney, bone and liver lesions, as well as enlarged lymph nodes and lung nodules, are annotated. The lesions are identified through radiologist bookmarked RECIST (Response Evaluation Criteria in Solid Tumors, National Cancer Institute, USA) diameters across 32,120 CT slices. In our study, we excluded CT scans with a slice thickness exceeding 3 mm, resulting in 16,518 remaining lesions. Subsequently, we divided this into 11,467 unlabelled lesions for contrastive training and 5,051 labelled lesions for anatomical site classification. The unlabelled lesions were sourced from 5,513 unique CT scans across 2,312 patients. Labelled lesions chosen for the anatomical site classification use cases were excluded from the pretraining data to avoid potential data leakage between pretraining and evaluation tasks. Despite not using class labels during pretraining, we consciously decided to prevent overlapping lesions from being seen at this stage to ensure unbiased evaluation. The labelled lesion data were further separated randomly into training, tuning and testing sets, containing 2,610, 1,220 and 1,221 lesions, respectively.

LUNA16 (ref. 41) is a curated version of the LIDC-IDRI dataset of 888 diagnostic and lung cancer screening thoracic CT scans obtained from seven academic centres and eight medical imaging companies comprising 1,186 nodules. The nodules are accompanied by annotations agreed on by at least three out of four radiologists. Alongside nodule location annotations, radiologists also noted various observed attributes such as internal composition, calcification, malignancy, suspiciousness and more. For our evaluation, we chose nodules with at least one indication of malignancy suspicion, totalling 677. We randomly picked 338 nodules for training and 169 for tuning the malignancy prediction networks. The final 170 nodules were used to assess the networks’ performance.

HarvardRT<sup>10</sup> is a cohort of 317 patients with stage I–IIIB NSCLC treated with radiation therapy at the Dana-Farber Cancer Institute and Brigham and Women’s Hospital, Boston, MA, USA, between 2001 and 2015. All CT scans for this cohort were acquired with and without intravenous contrast on the GE Lightspeed CT scanner. The primary tumour site was contoured by radiation oncologists using soft tissue and lung windows. A subset of 291 patients with a follow-up of 2 years was selected for this study. We used 203 tumour volumes for training the prognostication networks and the remaining 88 tumour volumes for tuning.

LUNG1 (ref. 42) is a cohort of 422 patients with stage I–IIIB NSCLC treated with radiation therapy at MAASTRO Clinic, Maastricht, the Netherlands. Fluorodeoxyglucose positron emission tomography (PET)-CT scans were acquired with or without contrast on the Siemens Biograph Scanner. Radiation oncologists used PET and CT images to delineate the gross tumour volume. For our study, we selected CT scans of 420 patients (right-censored for 2-year survival) with annotated primary gross tumour volumes and used these as an independent test set for prognostication networks.

The RADIO<sup>43</sup> dataset is a collection of 211 patients with NSCLC stage I–IV recruited between 2008 and 2012 who were referred for surgical treatment and underwent preoperative CT and PET-CT scans. These patients were recruited from the Stanford University School of Medicine and the Palo Alto Veterans Affairs Healthcare System. Scans were obtained using various scanners and protocols depending on the institution and physician. A subset of 144 patients in the cohort have available tumour segmentations independently reviewed by two thoracic radiologists. In addition to imaging data, the dataset includes molecular data from EGFR, KRAS, ALK mutational testing, gene expression microarrays and RNA sequencing. For the current study, we used 133 patients with annotated gross tumour volumes as an independent test set for prognostication after right-censoring for 2 year survival and subsequently investigated the biological basis of our networks using this dataset.

## Data preprocessing

CT scans were resampled using linear interpolation to achieve isotropic voxels with a 1 mm<sup>3</sup> resolution to address variations in slice thickness and in-plane resolutions across study populations. We extracted patches of $5 0 \times 5 0 \times 5 0$ voxels from the scans centred around a seed point (Extended Data Fig. 7). For the DeepLesion dataset, which provided annotations in the form of RECIST diameters, the seed point was determined by calculating the midpoint of the RECIST diameter. For the other datasets (that is, LUNA16, HarvardRT, LUNG1 and RADIO), which supplied annotations as 3D contours, the seed point was obtained by computing the centre of mass. This approach allows for significantly higher throughput than manual segmentation, which can be more tedious. We then normalized the voxel values in the patches by subtracting −1,024 (lower-bound Hounsfield unit) and dividing by 3,072 (upper-bound Hounsfield unit of 2,048), ensuring the intensity values in the input data ranged between 0 and 1.

## Task-agnostic pretraining of the foundation model

We implemented contrastive pretraining using a modified version of the SimCLR framework<sup>5</sup>. The SimCLR framework’s general principle involves transforming a single data sample (for example, a patch taken from a CT scan) into two correlated and augmented samples (for example, the same patch rotated 15° clockwise and flipped horizontally). A convolutional encoder is then used to extract latent representations from these samples. Through a contrastive loss function<sup>44</sup>, the model learns to identify similar representations from the same data sample and dissimilar representations from different data samples (Extended Data Fig. 8). The framework emphasizes effective transformation choices, convolutional encoder architectures and contrastive loss functions for optimal SSL performance. To effectively represent the nature of medical images, we made modifications to each of these components.

Transformations proposed in the original SimCLR framework for natural world images, such as cutout augmentation, Sobel filtering and colour distortion, are unsuited for 3D medical images due to dynamic range and colour depth differences. Therefore, our study applies different augmentations to replace these transformations. For instance, we substituted the random colour jitter transform with a random histogram intensity shift transform, as they both induce variation in intensity distribution.

To extract representations from the transformed 3D volumes, we selected the 3D ResNet50 (ref. 45) architecture as our deep convolutional encoder. While the SimCLR authors used a 2D ResNet50 architecture, we opted for its 3D counterpart, which has proven effective in handling 3D medical imaging data<sup>46</sup>.

Regarding loss functions, we extended normalized temperature-scaled cross-entropy loss (NT-Xent)<sup>47</sup> to support contrastive training for lesion volumes. The modifications include: (1) selecting positive pairs as 3D patches surrounding the lesion’s seed point, (2) choosing negative pairs by randomly sampling 3D patches from the rest of the scan and (3) computing the contrastive loss on these positive and negative pairs, with each iteration comprising n positive pairs and n × 2(n − 1) negative pairs. We also explored different temperature parameters for the NT-Xent loss. However, the original value of 0.1 proposed by the original paper was the most effective.

Our model was pretrained for 100 epochs using an effective batch size of 64 (32 × 2 training nodes) on two NVIDIA Quadro RTX 8,000 graphical processing units (GPUs) taking approximately 5 days. We used stochastic gradient descent as the optimizer, with layer-wise adaptive rate control, momentum and weight-decay enabled. To improve the optimization process, we used learning rate schedulers that combined linear and cosine decay strategies and a warmup phase to modify the learning rate at the beginning of training gradually. While most specifications were consistent with the original SimCLR experiments, we experimented with different batch sizes, patch sizes (50 and 64 mm<sup>3</sup>), learning rates, transforms and model architectures.

We conducted a comparison of our modified SimCLR version with its original form along with various well-known and recent pretraining methods. Before the rise of contrastive approaches, auto-encoder methods were commonly used for pretraining and, therefore, we added this to the comparison. This was implemented using MONAI’s auto-encoder framework, ensuring a parameter count similar to that of ResNet50 (230 million compared to ResNet50’s 200 million). Despite SimCLR’s ongoing popularity<sup>13</sup>, recent methodologies have shown superior results in particular scenarios and tasks. We adapted SwAV<sup>15</sup> and $\mathbf { N N C L R } ^ { 1 6 }$ approaches, combining settings from their original designs with modifications suitable for medical imaging contexts. In our comparative analysis, we maintained uniformity in batch sizes and dataset parameters across all methods, while optimizer and loss-specific settings were aligned with each method’s original configuration.

## Task-specific training of the foundation model

Our foundation model was adapted for a specific task through two approaches: (1) extracting features from the frozen encoder and fitting a linear classifier and (2) transfer learning the pretrained ResNet50 for the given classification task.

We extracted 4,096 features from the foundation model for each data point and used them to train a logistic regression model using the scikit-learn framework<sup>48</sup>. A comprehensive parameter search for the logistic regression model was performed using the optuna hyperparameter optimization framework<sup>49</sup>. No performance improvements were observed through feature selection strategies; therefore, all 4,096 features were used in accordance with linear evaluation strategies prevalent in SSL literature.

Transfer learning through fine-tuning was carried out with all layers updated during training, using cross-entropy loss. A series of randomly chosen augmentations—random flips, random 90° rotations and random translations of ±10 voxels across all axes—were applied throughout the training. Stochastic gradient descent was used for network training, with momentum enabled and step-wise learning rate decay. Following the original SimCLR experiments, configurations and similar parameters (including learning rate, transforms and model architectures) were explored during hyperparameter tuning. Each network was trained for 100 epochs using a single NVIDIA Quadro RTX 8,000 GPU, and the best-performing model checkpoints were chosen on the basis of the tuning set.

For supervised models, we selected four different baselines. First, we randomly initialized the weights of a ResNet50 and trained it using task-specific configurations consistent with fine-tuning the foundation model. Second, the randomly initialized model trained on use case 1 was fine-tuned through transfer learning for use cases 2 and 3. For the third and fourth baselines, publicly available pretrained models were investigated to add comparisons against the state of the art. Specifically, Med3D and Models Genesis were selected on the basis of their relevance to similar domains and tasks, and their established popularity within the community. These models were tailored to each task using configurations that mirrored those of our foundational model, taking into account both their inherent feature representations and transfer learning capabilities.

Task-specific training was conducted on reduced dataset sizes in addition to usic models using these samples with the same configuration as the entire dataset. As the training dataset sizes decreased, we considered training the models for a higher number of epochs; however, models frequently overfitted during extended training. The entire test dataset was used to allow benchmarking across these splits. However, we do not conduct reduced dataset training for use case 3, as it is typical to have inherently small sample sizes in such use cases when compared to task complexity due to study-specific inclusion criteria. Therefore, experiments involving further data reduction in this case do not provide any valuable insights.

## Performance analysis

Validation of the foundation model was performed using several use case-relevant metrics. Lesion anatomical site classification performance was assessed using balanced accuracy as a multi-label counting metric and mAP as a multi-threshold metric. The multi-label metric, balanced accuracy, adjusts class-wise accuracy on the basis of the class distribution at a chosen threshold (0.5). The multi-threshold metric, mAP, enables the examination of a given class’s performance across a range of prediction thresholds. All classes other than the class of interest are considered negatives, and performance is averaged across all possible classes. We avoided using the AUC-receiver operating curve (AUC-ROC) for this use case due to the high proportion of negatives relative to positives, which results in consistently low false-positive rates and might overestimate the AUC. However, due to a more balanced class distribution, nodule malignancy prediction was evaluated using AUC-ROC. NSCLC prognostication networks also used AUC-ROC for evaluation, as it estimates the ranking of participants on the basis of their survival times.

Models underwent pair-wise comparison using permutation tests. n permutations $(n = 1,000)$ were conducted for each pair, and new models were computed after permuting class labels. Metrics were recalculated after resampling, and a two-sided P value was calculated to test the null hypothesis of observations from each pair originating from the same underlying distribution. Additionally, 95% CIs were established for each model using a bootstrap sampling with $n   =   1 { , } 0 0 0$ resamples.

Kaplan–Meier curves were also used to determine the stratification of participants on the basis of their prediction scores for the prognostication models. Groups were selected on the basis of prediction scores on the tuning set, and curves were plotted on the test set for these groups. Multivariate log-rank tests were used to examine the significance of the stratification. Univariate Cox regression models were built using the model predictions as the categorical variables of interest, grouped similarly to the Kaplan–Meier curve.

## Feature visualization and saliency maps

We used the foundation model, top-performing supervised model, Med3D and Models Genesis as feature extractors to obtain 4,096 distinct features (except for Med3D’s 2,048 features) per data point. To enable visual interpretation of these high-dimensional features, we used t-stochastic neighbourhood embeddings<sup>50</sup> at different perplexity values and principal component analysis to reduce their dimensionality to 2D. Points in the 2D visualization were colour-coded according to their respective target classes despite dimensionality reduction being agnostic to these distinctions. Density contours were superimposed over the visualizations to enhance the understanding of group patterns, offering a more comprehensive representation of trends across data points.

To generate saliency maps for each task, the fine-tuned foundation model was used to generate predictions on randomly selected volumes from respective datasets. The fine-tuned foundation model with a single output prediction (corresponding to the pre-dicted target class) was chosen in contrast to the feature extractor as expressing saliency maps over 4,096-dimensional outputs remains challenging in practice. We used a combination of (1) smooth gradient back-propagation, which averages gradients of the output with respect to several noisy inputs, and (2) guided back-propagation, which combines deconvolution with back-propagation, mainly stopping the flow of negative gradients or neurons that decrease the activation signal. The method is termed smooth guided back-propagation<sup>51,52</sup> and is implemented in the MONAI framework<sup>53</sup>.

## Stability testing

To test the stability of our models, we performed a test–retest and inter-reader variation evaluation. For the test–retest evaluation, we compared model predictions (of outcome) from the best foundation and supervised models generated on chest CT scans taken in a 15-minute interval for 26 patients. ICC was computed using the interrater reliability and agreement package (irr) in R<sup>54</sup>. We also tested the stability of the flattened features computed by the models by calculating Spearman correlation and R<sup>2</sup>.

For the inter-reader variation evaluation, we used the LUNG1 dataset and generated 50 random perturbations sampled from a 3D multivariate normal distribution with zero mean and diagonal covariance matrix for each seed point. Across each dimension, a variance of 16 voxels was used for generating samples. We generated predictions on volumes extracted from perturbed seed points using the best foundation and supervised model, resulting in 50 different prediction sets for each. The mean and variance of the 50 sets were computed for each and compared.

## Biological associations

The [GSE103584](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103584) dataset contains 130 NSCLC samples that consist of paired CT scans and gene expression profiles generated by RNA sequencing. To analyse gene expression profiles, we filtered them on the basis of cohort mean expression and standard deviation. First, we took only the genes with a higher expression than the overall dataset mean and then picked the top 500 genes on the basis of standard deviation. Next, we performed a correlation analysis comparing the best-supervised and foundation models. To further evaluate foundation model features’ association with tumour biology, we computed the absolute value of the correlation coefficients and performed a gene-set enrichment analysis with all genes with a correlation coefficient above 0.1.

## Reporting summary

Further information on research design is available in the Nature Portfolio Reporting Summary linked to this article.

## Data availability

Most of the datasets used in this study are openly accessible for both training and validation purposes and can be obtained from the following sources: (1) DeepLesion<sup>14</sup>, used both for our pretraining and use case 1, (2) LUNA16 (ref. 55) used for developing our diagnostic image biomarker, (3) LUNG1 (ref. 56) and (4) RADIO<sup>57</sup> used for the validation of our prognostic image-biomarker model. Imaging and clinical data for the LUNG1 and RADIO datasets were obtained from Imaging Data Commons<sup>58</sup> collections. The training dataset for our prognostic biomarker model, HarvardRT, is internal to Mass General Brigham institutions and contains sensitive protected health information. Due to privacy concerns and legal restrictions associated with patient data, the complete dataset cannot be made publicly available. However, we have shared the model predictions obtained on this dataset so to ensure that our statistical analyses can be reproduced. Researchers interested in accessing the dataset can submit a formal request detailing the intended use of the data to R.H.M. (RMAK@partners.org). Each request will be evaluated on a case-by-case basis in compliance with the ethical guidelines and agreements under which the data were collected.

## Code availability

The complete pipeline used in this study can be accessed either from the AIM webpage at [https://aim.hms.harvard.edu/foundation-cancer-image-biomarker](https://aim.hms.harvard.edu/foundation-cancer-image-biomarker) or directly on [https://github.com/AIM-Harvard/foundation-cancer-image-biomarker](https://github.com/AIM-Harvard/foundation-cancer-image-biomarker) (ref. 59). This includes the code for (1) data download and preprocessing: starting from downloading the data to generating train-validation-test splits used in our study; (2) replicating the training and inference of foundation and baseline models across all tasks through easily readable and customizable YAML files (leveraging project-lighter<sup>60</sup>) and (3) code for reproducing our comprehensive performance validation. In addition to sharing reproducible code, we also provide trained model weights, extracted features and outcome predictions for all the models used in our study. Most importantly, we provide our foundation model accessible through a simple pip package install and two lines of code to extract features for your dataset. We also provide a detailed documentation website that can be accessed at [https://aim-harvard.github.io/foundation-cancer-image-biomarker/](https://aim-harvard.github.io/foundation-cancer-image-biomarker/). The final model weights<sup>61</sup> are made available through the Zenodo platform. The full model implementation is also available through [https://mhub.ai/](https://mhub.ai/) in a reproducible, containerized, off-the-shelf executable format, allowing fast application in several academic and clinical environments.

## References

1. Bommasani, R. et al. On the opportunities and risks of foundation models. Preprint at [https://arxiv.org/abs/2108.07258](https://arxiv.org/abs/2108.07258) (2021).

2. Ouyang, L. et al. Training language models to follow instructions with human feedback. In Advances in Neural Information Processing Systems (eds Koyejo, S. et al.) 27730–27744 (Curran Associates Inc., 2022).

3. Devlin, J., Chang, M.-W., Lee, K. & Toutanova, K. BERT: Pre-training of deep bidirectional transformers for language understanding. In Proc. 2019 Conference of the North American Chapter of the Association for Computational Linguistics (eds Burstein, J. et al.) 4171–4186 (ACL, 2019).

4. Radford, A. et al. Learning transferable visual models from natural language supervision. In Proc. 38th International Conference on Machine Learning 8748–8763 (PMLR, 2021).

5. Chen, T., Kornblith, S., Norouzi, M. & Hinton, G. A simple framework for contrastive learning of visual representations. In Proc. 37th International Conference on Machine Learning (eds III, H.D. & Singh, A.) 1597–1607 (PMLR, 2020).

6. Oquab, M. et al. DINOv2: learning robust visual features without supervision. Transact. Mach. Learn. Res. 1–32 (2024).

7. Thieme, A. et al. Foundation models in healthcare: opportunities, risks & strategies forward. In Extended Abstracts 2023 CHI Conference on Human Factors in Computing Systems 1–4 (ACM, 2023).

8. Moor, M. et al. Foundation models for generalist medical artificial intelligence. Nature 616, 259–265 (2023).

Mahajan, A. et al. Deep learning-based predictive imaging biomarker model for EGFR mutation status in non-small cell lung cancer from CT imaging. J. Clin. Orthod. 38, 3106 (2020).

10. Hosny, A. et al. Deep learning for lung cancer prognostication: a retrospective multi-cohort radiomics study. PLoS Med. 15, e1002711 (2018).

11. Braghetto, A., Marturano, F., Paiusco, M., Baiesi, M. & Bettinelli, A. Radiomics and deep learning methods for the prediction of 2-year overall survival in LUNG1 dataset. Sci. Rep. 12, 14132 (2022).

12. Balestriero, R. et al. A cookbook of self-supervised learning. Preprint at [https://arxiv.org/abs/2304.12210](https://arxiv.org/abs/2304.12210) (2023).

13. Huang, S.-C. et al. Self-supervised learning for medical image classification: a systematic review and implementation guidelines. NPJ Digit. Med. 6, 74 (2023).

14. Yan, K., Wang, X., Lu, L. & Summers, R. M. DeepLesion: automated mining of large-scale lesion annotations and universal lesion detection with deep learning. J. Med. Imaging 5, 036501 (2018).

15. Caron, M. et al. Unsupervised learning of visual features by contrasting cluster assignments. Adv. Neural Inf. Process. Syst. 33, 9912–9924 (2020).

16. Dwibedi, D., Aytar, Y., Tompson, J., Sermanet, P. & Zisserman, A. With a little help from my friends: nearest-neighbor contrastive learning of visual representations. In 2021 IEEE/CVF International Conference on Computer Vision (ICCV) 9568–9577 (IEEE, 2021).

17. Chen, S., Ma, K. & Zheng, Y. Med3D: transfer learning for 3D medical image analysis. Preprint at [https://arxiv.org/abs/1904.00625](https://arxiv.org/abs/1904.00625) (2019).

18. Zhou, Z. et al. Models Genesis: generic autodidactic models for 3D medical image analysis. Med. Image Comput. Comput. Assist. Interv. 11767, 384–393 (2019).

19. Zhao, B. et al. Evaluating variability in tumor measurements from same-day repeat CT scans of patients with non-small cell lung cancer. Radiology 252, 263–272 (2009).

20. Aerts, H. J. W. L. et al. Decoding tumour phenotype by noninvasive imaging using a quantitative radiomics approach. Nat. Commun. 5, 4006 (2014).

21. Hosny, A. et al. Clinical validation of deep learning algorithms for radiotherapy targeting of non-small-cell lung cancer: an observational study. Lancet Digit. Health 4, e657–e666 (2022).

22. Hinshaw, D. C. & Shevde, L. A. The tumor microenvironment innately modulates cancer progression. Cancer Res. 79, 4557–4566 (2019).

23. Azizi, S. et al. Big self-supervised models advance medical image classification. In 2021 IEEE/CVF International Conference on Computer Vision (ICCV) 3458–3468 (IEEE, 2021).

24. Krishnan, R., Rajpurkar, P. & Topol, E. J. Self-supervised learning in medicine and healthcare. Nat. Biomed. Eng. 6, 1346–1352 (2022).

25. Ghesu, F. C. et al. Contrastive self-supervised learning from 100 million medical images with optional supervision. J. Med. Imaging 9, 064503 (2022).

26. Haarburger, C. et al. Radiomics feature reproducibility under inter-rater variability in segmentations of CT images. Sci. Rep. [https://doi.org/10.1038/s41598-020-69534-6](https://doi.org/10.1038/s41598-020-69534-6) (2020).

27. Campello, V. M. et al. Minimising multi-centre radiomics variability through image normalisation: a pilot study. Sci. Rep. 12, 12532 (2022).

28. Shen, W., Zhou, M., Yang, F., Yang, C. & Tian, J. Multi-scale convolutional neural networks for lung nodule classification. Inf. Process. Med. Imaging 24, 588–599 (2015).

29. Shen, W. et al. Multi-crop convolutional neural networks for lung nodule malignancy suspiciousness classification. Pattern Recognit. 61, 663–673 (2017).

30. Kumar, D. et al. in Image Analysis and Recognition (eds Karray, F. et al.) 54–62 (Springer, 2017).

31. Haarburger, C., Weitz, P., Rippel, O. & Merhof, D. Image-based survival prediction for lung cancer patients using CNNS. In 2019 IEEE 16th International Symposium on Biomedical Imaging (ISBI 2019) 1197–1201 (IEEE, 2019).

32. Mukherjee, P. et al. A shallow convolutional neural network predicts prognosis of lung cancer patients in multi-institutional computed tomography image datasets. Nat.Mach. Intell. 2, 274–282 (2020).

33. Taleb, A. et al. 3D self-supervised methods for medical imaging. Adv. Neural Inf. Process. Syst. 33, 18158–18172 (2020).

34. Tiu, E. et al. Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning. Nat. Biomed. Eng. 6, 1399–1406 (2022).

35. Zhou, Y. et al. A foundation model for generalizable disease detection from retinal images. Nature [https://doi.org/10.1038/s41586-023-06555-x](https://doi.org/10.1038/s41586-023-06555-x) (2023).

36. Azizi, S. et al. Robust and data-efficient generalization of self-supervised machine learning for diagnostic imaging. Nat. Biomed. Eng. 7, 756–779 (2023).

37. Azad, B. et al. Foundational models in medical imaging: a comprehensive survey and future vision. Preprint at [https://arxiv.org/abs/2310.18689](https://arxiv.org/abs/2310.18689) (2023).

38. Cole, E., Yang, X., Wilber, K., Aodha, O. M. & Belongie, S. When does contrastive visual representation learning work? In Proc. 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) 14755–14764 (IEEE, 2022).

39. Adebayo, J. et al. Sanity checks for saliency maps. In Advances in Neural Information Processing Systems 9505–9515 (Curran Associates, 2018).

40. Arun, N. et al. Assessing the trustworthiness of saliency maps for localizing abnormalities in medical imaging. Radiol. Artif. Intell. 3, e200267 (2021).

41. Setio, A. A. A. et al. Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: the LUNA16 challenge. Med. Image Anal. 42, 1–13 (2017).

42. Aerts, H. J. W. L. et al. Data from NSCLC-Radiomics (The Cancer Imaging Archive, 2019); [https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI)

43. Napel, S. & Plevritis, S. K. NSCLC Radiogenomics: Initial Stanford Study of 26 cases (The Cancer Imaging Archive, 2014); [https://doi.org/10.7937/K9/TCIA.2014.X7ONY6B1](https://doi.org/10.7937/K9/TCIA.2014.X7ONY6B1)

44. Wang, F. & Liu, H. Understanding the behaviour of contrastive loss. In Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition 2495–2504 (IEEE, 2021).

45. He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image recognition. In Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR) 770–778 (2016).

46. Uemura, T., Näppi, J. J., Hironaka, T., Kim, H. & Yoshida, H. Comparative performance of 3D-DenseNet, 3D-ResNet, and 3D-VGG models in polyp detection for CT colonography. In Proc. Medical Imaging 2020: Computer-Aided Diagnosis Vol. 11314, 736–741 (SPIE, 2020).

47. Sohn, K. Improved deep metric learning with multi-class N-pair loss objective. In Advances in Neural Information Processing Systems (eds Lee, D. et al.) 1857–1865 (Curran Associates, 2016).

48. Pedregosa, F. et al. Scikit-learn: machine learning in Python. J. Mach. Learn. Res. 12, 2825–2830 (2011).

49. Akiba, T., Sano, S., Yanase, T., Ohta, T. & Koyama, M. Optuna: a next-generation hyperparameter optimization framework. In Proc. 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining 2623–2631 (Association for Computing Machinery, 2019).

50. van der Maaten, L. & Hinton, G. Visualizing data using t-SNE. J. Mach. Learn. Res. 9, 2579–2605 (2008).

51. Springenberg, J. T., Dosovitskiy, A., Brox, T. & Riedmiller, M. A. Striving for simplicity: the all convolutional net. In 3rd International Conference on Learning Representations Workshop (ICLR, 2015).

52. Smilkov, D., Thorat, N., Kim, B., Viégas, F. & Wattenberg, M. SmoothGrad: removing noise by adding noise. Preprint at [https://arxiv.org/abs/1706.03825](https://arxiv.org/abs/1706.03825) (2017).

53. Jorge Cardoso, M. et al. MONAI: an open-source framework for deep learning in healthcare. Preprint at [https://arxiv.org/abs/2211.02701](https://arxiv.org/abs/2211.02701) (2022).

54. Gamer, M. irr: Various Coefficients of Interrater Reliability and Agreement (R Foundation for Statistical Computing, 2010); [cran.r-project.org/web/packages/irr/irr.pdf](http://cran.r-project.org/web/packages/irr/irr.pdf)

55. The Cancer Imaging Archive. LIDC-IDRI (TCIA, 2023); [www.cancerimagingarchive.net/collection/lidc-idri/](https://www.cancerimagingarchive.net/collection/lidc-idri/)

56. The Cancer Imaging Archive. NSCLC-RADIOMICS (TCIA, 2023); [www.cancerimagingarchive.net/collection/nsclc-radiomics/](https://www.cancerimagingarchive.net/collection/nsclc-radiomics/)

57. The Cancer Imaging Archive. NSCLC-RADIOGENOMICS-STANFORD (TCIA, 2023); [www.cancerimagingarchive.net/analysis-result/nsclc-radiogenomics-stanford/](https://www.cancerimagingarchive.net/analysis-result/nsclc-radiogenomics-stanford/)

58. Fedorov, A. et al. NCI imaging data commons. Cancer Res. 81, 4188–4193 (2021).

59. Pai, S. AIM-Harvard/foundation-cancer-image-biomarker: v0.0.1. Zenodo [https://doi.org/10.5281/zenodo.10535536](https://doi.org/10.5281/zenodo.10535536) (2024).

60. Hadzic, I., Pai, S., Bressem, K. & Aerts, H. Lighter. Zenodo [https://doi.org/10.5281/zenodo.8007711](https://doi.org/10.5281/zenodo.8007711) (2023).

61. Pai, S. Foundation model for cancer imaging biomarkers. Zenodo [https://doi.org/10.5281/zenodo.10528450](https://doi.org/10.5281/zenodo.10528450) (2024).

## Acknowledgements

We acknowledge financial support from the National Institute of Health (NIH) (H.J.W.L.A. grant nos. NIH-USA U24CA194354, NIH-USA

U01CA190234, NIH-USA U01CA209414, NIH-USA R35CA22052 and NIH-USA U54CA274516-01A1), the European Union, European Research Council (H.J.W.L.A. grant no. 866504) and Deutsche Forschungsgemeinschaft, the German Research Foundation (S.B. grant no. 502050303).

## Author contributions

The concept for the study was developed by S.P. and H.J.W.L.A. Data acquisition, analysis and interpretation were done by S.P., D.B., A.H., T.L.C., R.H.M. and H.J.W.L.A. Methodological design and implementation were done by S.P. and D.B. Conceptualization of assessment strategies was developed by S.P., D.B., N.J.B. and H.J.W.L.A. Statistical analyses was carried out by S.P., M.S., N.J.B. and H.J.W.L.A. Code and reproducibility were the responsibility of S.P., I.H. and V.P. The paper was written by S.P., D.B., M.S., S.B., R.H.M. and H.J.W.L.A. Critical revision of the paper was carried out by S.P., D.B., I.H., V.P., M.S., T.L.C., S.B., A.H., R.H.M., N.J.B. and H.J.W.L.A. The study was supervised by H.J.W.L.A.

**Competing interests** The authors declare no competing interests.

## Additional information

**Extended data** is available for this paper at [https://doi.org/10.1038/s42256-024-00807-9](https://doi.org/10.1038/s42256-024-00807-9).

**Supplementary information** The online version contains supplementary material available at [https://doi.org/10.1038/s42256-024-00807-9](https://doi.org/10.1038/s42256-024-00807-9).

**Correspondence and requests for materials** should be addressed to Hugo J. W. L. Aerts.

**Peer review information** Nature Machine Intelligence thanks Paula Jacobs, Pritam Mukherjee and the other, anonymous, reviewer(s) for their contribution to the peer review of this work.

**Reprints and permissions information** is available at [www.nature.com/reprints](http://www.nature.com/reprints).

**Publisher’s note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by/4.0/](http://creativecommons.org/licenses/by/4.0/).

© The Author(s) 2024

![](images/page_14_chart_2.jpg)

Extended Data Fig. 1 | Visual exploration of the features generated from the foundation and baseline models. Features from the foundation model and each of the baseline models are extracted on the independent test-set for identifying lesion anatomical sites and visualized using several different dimensionality reduction approaches. Approaches chosen aim to avoid biases from parameter selection, therefore, tSNE with different perplexity settings and PCA are used.

The x-axis corresponds to dimension 1, and the y-axis to dimension 2 of the dimensionality reduction. The density contours of each class are underlaid to highlight separability between classes in the feature space. It is to be noted that the supervised model was trained with lesion anatomical site labels while all the other models (Foundation, Med3D, ModelsGenesis) were used merely as feature extractors without being trained for the particular label.

a Comparison of task-specific training time for the Foundation (Finetuned) vs Foundation (Features). Foundation (Features) comprises of feature extraction followed by linear modelling

![](images/page_15_chart_3.jpg)

Extended Data Fig. 2 | Time and memory efficiency of implementation approaches. We compare the two implementation approaches of our foundation model, 1) linear modelling on extracted features, which comprises a feature extraction step followed by the linear modelling step, and 2) transfer learning through a fine-tuning step. a, Training times (in minutes) for each of the three use cases and the three steps are shown. b, Memory usage (GPU VRAM and System RAM) are shown for the feature extraction, linear modelling and

b Memory resource breakdown of each of the fine-tuning, feature-extraction and linear modelling steps.

![](images/page_15_chart_6.jpg)

fine-tuning steps. Memory usage for each step across use-cases remains mostly constant due to batch processing and high feature dimensionality. All analyses were run with six cores on AMD EPYCTM 7402 P Processor 24-core @ 2.80 GHz. The GPU, which was only used for fine-tuning, was the Quadro RTX 8000. For both CPU and GPU runs, where batch processing was used, a batch size of 32 was chosen.

<table><tr><td rowspan="2">Foundation (Features)</td><td rowspan="2"></td><td colspan="7">BA</td></tr><tr><td></td><td>+0.128 +0.189 p&lt;0.001 p&lt;0.001</td><td>+0.146 p&lt;0.001</td><td>+0.222 p&lt;0.001</td><td>p&lt;0.001</td><td>+0.149</td><td>+0.107 p&lt;0.001</td></tr><tr><td>10r pcent</td><td>Foundation (Finetuned)</td><td></td><td>+0.063 p&lt;0.001</td><td>+0.019 p=0.196</td><td>+0.095 p&lt;0.001</td><td>+0.027 p=0.129</td><td>-0.02 p=0.204</td><td>0.4 0.2 0.0 1.0</td></tr><tr><td rowspan="2">20oer pet</td><td>Foundation (Features)</td><td>+0.062 p&lt;0.001</td><td>+0.194 p&lt;0.001</td><td>+0.147 p&lt;0.001</td><td>+0.122 p&lt;0.001</td><td>+0.087 p&lt;0.001</td><td>+0.076 p&lt;0.001</td><td>0.8 0.6 0.4</td></tr><tr><td>Foundation (Finetuned)</td><td></td><td>+0.131 p&lt;0.001</td><td>+0.084 p&lt;0.001</td><td>+0.057 p&lt;0.001</td><td>+0.024 p=0.154</td><td>+0.013 p=0.281</td><td>0.2 0.0 1.0</td></tr><tr><td rowspan="2">5oere pnt</td><td>Foundation (Features)</td><td>-0.027 p=0.051</td><td>+0.155 p&lt;0.001</td><td>+0.182 p&lt;0.001</td><td>+0.056 p&lt;0.001</td><td>+0.06 p&lt;0.001</td><td>+0.051 p=0.004</td><td>0.8 0.6 0.4</td></tr><tr><td>Foundation (Finetuned)</td><td></td><td>+0.179 p&lt;0.001</td><td>+0.211 p&lt;0.001</td><td>+0.083 p&lt;0.001</td><td>+0.087 p&lt;0.001</td><td>+0.076 p&lt;0.001</td><td>0.2 0.0 1.0</td></tr><tr><td rowspan="3">10 pnt</td><td>Foundation (Features)</td><td>-0.026 p=0.068</td><td>+0.058 p&lt;0.001</td><td>+0.164 p&lt;0.001</td><td>-0.004 p=0.434</td><td>+0.08 p&lt;0.001</td><td>+0.009 p=0.225</td><td>0.8 0.6 0.4</td></tr><tr><td>Foundation (Finetuned)</td><td></td><td>+0.085 p&lt;0.001</td><td>+0.19 p&lt;0.001</td><td>+0.022 p=0.059</td><td>+0.107 p&lt;0.001</td><td>+0.037 p=0.02</td><td>0.2 0.0</td></tr><tr><td>Foundation</td><td>Supervised (Finetuned)</td><td>Med3D (Features)</td><td>Med3D (Finetuned)</td><td>ModelsGenesis (Features)</td><td>(Finetuned)</td><td>ModelsGenesis</td><td></td></tr></table>

**Extended Data Fig. 3 | Detailed comparison of the foundation model implementations against baseline methods for lesion anatomical site classification.** Comparison of the balanced accuracy and mean average precision of the Foundation (Features) and Foundation (Finetuned) against all other methods when using 100%, 50%, 20%, and 10% percent of the training data. For each metric-percentage pair, a p-value heatmap (darker colours show

<table><tr><td></td><td colspan="7">mAP</td></tr><tr><td colspan="7">1.0</td><td rowspan="2">1.0 0.8 0.6</td></tr><tr><td>0.8 0.6 0.4</td><td>+0.126 p&lt;0.001</td><td>+0.146 p&lt;0.001</td><td>+0.195 p&lt;0.001</td><td>+0.186 p&lt;0.001</td><td>+0.117 p&lt;0.001</td><td>+0.092 p&lt;0.001</td></tr><tr><td>0.2 0.0 1.0</td><td></td><td>+0.022 p=0.143</td><td>+0.068 p&lt;0.001</td><td>+0.06 p&lt;0.001</td><td>-0.01 p=0.391</td><td>-0.038 p=0.045</td><td>0.4 0.2 0.0 1.0</td></tr><tr><td>0.8 0.6</td><td>+0.054 p=0.005</td><td>+0.172 p&lt;0.001</td><td>+0.184 p&lt;0.001</td><td>+0.156 p&lt;0.001</td><td>+0.107 p&lt;0.001</td><td>+0.101 p&lt;0.001</td><td>0.8 0.6</td></tr><tr><td>0.4 0.2 0.0</td><td></td><td>+0.117 p&lt;0.001</td><td>+0.127 p&lt;0.001</td><td>+0.1 p&lt;0.001</td><td>+0.05 p=0.008</td><td>+0.046 p=0.007</td><td>0.4 0.2 0.0 1.0</td></tr><tr><td>1.0 0.8 0.6</td><td>+0.008 p=0.338</td><td>+0.132 p&lt;0.001</td><td>+0.188 p&lt;0.001</td><td>+0.044 p=0.01</td><td>+0.057 p&lt;0.001</td><td>+0.061 p&lt;0.001</td><td>0.8</td></tr><tr><td>0.4 0.2 0.0 1.0</td><td></td><td>+0.126 p&lt;0.001</td><td>+0.183 p&lt;0.001</td><td>+0.035 p=0.008</td><td>+0.051 p=0.002</td><td>+0.054 p=0.003</td><td>0.6 0.4 0.2 0.0</td></tr><tr><td>0.8 0.6</td><td>-0.008 p=0.251</td><td>+0.023</td><td>+0.188</td><td>+0.033</td><td>+0.055</td><td>+0.028</td><td>1.0</td></tr><tr><td></td><td></td><td>p=0.046</td><td>p&lt;0.001</td><td>p=0.021</td><td>p&lt;0.001</td><td>p=0.043</td><td>0.8 0.6</td></tr><tr><td>0.4 0.2</td><td></td><td>+0.035 p=0.004</td><td>+0.198 p&lt;0.001</td><td>+0.042 p&lt;0.001</td><td>+0.067 p&lt;0.001</td><td>+0.038 p=0.004</td><td>0.4 0.2</td></tr><tr><td>0.0 Foundation (Finetuned)</td><td></td><td>Supervised Med3D (Features)</td><td>Med3D (Finetuned)</td><td>ModelsGenesis (Features)</td><td>(Finetuned)</td><td>ModelsGenesis</td><td>0.0</td></tr></table>

non-significant values) is shown with the foundation models on the y-axis and all other models to compare on the x-axis. In each cell, the increase or decrease in metric value is shown along with the corresponding p-value. p-values between models were compared using the permutation test with N = 1000 permutations conducted for each pair-wise comparison.

![](images/page_17_chart_0.jpg)

Extended Data Fig. 4 | Anatomical site-wise breakdown of foundation model and baseline method performance. We compare the foundation model against baseline methods across different training data percentages using average precision scores for each anatomical site in the DeepLesion held-out test dataset. This allows us to show the generalizability of approaches across anatomical sites.

![](images/page_18_chart_0.jpg)

a p-value heatmap for foundation model against baselines for use-case 2

<table><tr><td rowspan=47 colspan=7>Foundation(Features)Foundation(Finetuned)Foundation(Features)Foundation(Finetuned)Foundation(Features)Foundation(Finetuned)</td><td colspan=13></td><td></td><td></td><td></td><td></td><td>AUC</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=55>p=0.012p&lt;0.001p=0.051p=0.275</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=7></td><td></td><td></td><td colspan=12></td><td colspan=3></td><td></td><td colspan=8>+0.107</td><td></td><td colspan=6>+0.074</td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=4>p&lt;0.001</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=3></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=6></td><td colspan=6>-0.183</td><td colspan=8></td><td>-0.092</td><td colspan=3>-0.229</td><td>+0.013p=0.465</td><td>-0.089</td></tr><tr><td></td><td></td><td></td><td colspan=4>p=0.037</td><td></td><td colspan=4>p&lt;0.001</td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=8></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=4></td><td rowspan=3 colspan=6></td></tr><tr><td rowspan=3 colspan=4></td><td rowspan=3 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td rowspan=2 colspan=15></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td rowspan=3 colspan=4></td><td rowspan=3 colspan=6></td><td></td></tr><tr><td rowspan=2 colspan=4></td><td rowspan=2 colspan=4></td><td></td><td rowspan=2></td><td rowspan=2></td><td></td><td rowspan=2 colspan=15></td></tr><tr><td></td><td></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td colspan=4></td><td colspan=4></td><td></td><td></td><td></td><td></td><td></td><td>+0.33</td><td colspan=4>+0.119</td><td colspan=12>p=0.059</td><td>+0.256</td></tr><tr><td></td><td></td><td></td><td></td><td rowspan=3 colspan=4>p&lt;0.001</td><td></td><td rowspan=2 colspan=4></td><td rowspan=2 colspan=6></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=3 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=14>-0.024</td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=4>+0.038</td><td rowspan=3 colspan=6>+0.241</td><td></td></tr><tr><td rowspan=8 colspan=4>+0.199p&lt;0.001</td><td rowspan=4 colspan=4>+0.172</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=8 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=6>p&lt;0.001</td><td rowspan=4 colspan=14>p=0.285</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=8></td></tr><tr><td></td><td rowspan=3 colspan=4>p&lt;0.001</td><td rowspan=3 colspan=4>p=0.198</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td colspan=6></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=14></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=4></td><td rowspan=2 colspan=6></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=8></td></tr><tr><td rowspan=3 colspan=4></td><td rowspan=3 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=3 colspan=2></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=4 colspan=6>+0.086</td><td></td><td rowspan=4 colspan=13>+0.003</td></tr><tr><td colspan=3></td><td></td><td></td><td rowspan=3 colspan=4>+0.115</td><td></td><td colspan=8>-0.057</td></tr><tr><td></td><td rowspan=2 colspan=4>+0.135</td><td rowspan=2 colspan=4>+0.096</td><td></td><td></td></tr><tr><td></td><td colspan=4>-0.004</td><td></td><td colspan=15>p=0.007</td><td>p=0.009</td></tr><tr><td colspan=4>p=0.448</td><td colspan=4>p&lt;0.001</td><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3></td></tr><tr><td></td><td rowspan=3 colspan=4></td><td></td><td rowspan=3 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=3 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=13>+0.016</td><td rowspan=8 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td rowspan=4 colspan=4>+0.098</td><td></td><td rowspan=4 colspan=4>+0.119</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=3 colspan=4></td><td rowspan=3 colspan=4>+0.139</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>+0.083</td></tr><tr><td></td><td rowspan=2 colspan=4>p&lt;0.001</td><td rowspan=2 colspan=6>p=0.004</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3>p=0.3</td></tr><tr><td></td><td></td><td colspan=2>p&lt;0</td><td colspan=2>.001</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>p&lt;0.001</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=4></td><td rowspan=3 colspan=6></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td rowspan=3 colspan=5></td><td></td><td></td><td></td><td></td><td rowspan=3></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=12></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=6></td></tr><tr><td></td><td></td><td rowspan=2 colspan=9></td><td rowspan=2 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=8></td><td rowspan=2 colspan=6></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=4></td><td rowspan=4 colspan=4>+0.066p=0.051</td><td></td><td></td><td></td><td></td><td rowspan=8>Foundation10 ent  (Features)Foundation(Finetuned)</td><td rowspan=4>-0.063p=0.015</td><td colspan=4>+0.117</td><td colspan=12>+0.03</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=3 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=6></td><td rowspan=2 colspan=4></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=4></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=6></td><td></td><td></td><td></td><td></td><td colspan=8>-0.017</td><td></td><td colspan=6>+0.084</td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=8></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=4></td><td></td><td></td><td></td><td></td><td colspan=4>p&lt;0.001</td><td colspan=4></td><td colspan=6></td><td colspan=13></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2 colspan=4></td><td></td><td rowspan=2 colspan=4></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td colspan=4></td><td></td><td colspan=11></td><td colspan=15></td><td colspan=8></td><td></td></tr></table>

<table><tr><td></td><td>+0.32</td><td>+0.255</td><td>+0.143</td><td>+0.241</td><td>+0.096</td><td rowspan=3>+0.121p=0.002</td></tr><tr><td rowspan=2 colspan=3>p&lt;0.001 p&lt;0.001</td><td>p<0.001</td><td>p=0.007</td><td>p&lt;0.001</td><td>p=0.058</td></tr><tr><td></td><td></td><td></td></tr><tr><td rowspan=5></td><td rowspan=5>+0.002p=0.476</td><td rowspan=3>-0.064p=0.151</td><td rowspan=3>-0.172p&lt;0.001</td><td></td><td></td><td></td></tr><tr><td>-0.077</td><td>-0.226</td><td>-0.191</td></tr><tr><td>p=0.099</td><td></td><td></td></tr><tr><td rowspan=2></td><td rowspan=2></td><td rowspan=2></td><td></td><td></td></tr><tr><td>p&lt;0.001</td><td>p&lt;0.001</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>+0.076</td><td>+0.306</td><td>+0.251</td><td>+0.197</td><td>+0.332</td><td>+0.09</td><td rowspan=2>-0.021p=0.371</td></tr><tr><td>p=0.053</td><td>p&lt;0.001</td><td>p&lt;0.001</td><td>p&lt;0.001</td><td>p&lt;0.001</td><td>p=0.049</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td>+0.234</td><td>+0.18</td><td>+0.116</td><td>+0.264</td><td>+0.015</td><td rowspan=2>-0.097p=0.022</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2>-0.008</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>+0.15</td><td>+0.091</td><td>+0.177</td><td>+0.097</td><td>+0.059</td><td>+0.001</td></tr><tr><td>p=0.408</td><td>p=0.002</td><td>p=0.022</td><td>p&lt;0.001</td><td>p=0.015</td><td>p=0.173</td><td>p=0.495</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td rowspan=2></td><td rowspan=2>+0.104</td><td rowspan=2>+0.06</td><td rowspan=2>+0.005</td></tr><tr><td rowspan=5></td><td rowspan=2></td><td>+0.156</td><td>+0.097</td><td>+0.178</td></tr><tr><td>p&lt;0.001</td><td>p&lt;0.001</td><td>p&lt;0.001</td><td>p=0.004</td><td>p=0.105</td><td></td></tr><tr><td rowspan=2></td><td rowspan=2></td><td rowspan=2></td><td rowspan=2></td><td rowspan=2></td><td></td></tr><tr><td>p=0.532</td></tr><tr><td colspan=2></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=2>-0.052</td><td rowspan=2>+0.073</td><td rowspan=2>+0.033</td><td rowspan=2>+0.162</td><td rowspan=2>-0.028</td><td></td><td rowspan=2>-0.052</td></tr><tr><td>+0.048</td></tr><tr><td>p=0.067</td><td>p=0.064</td><td>p=0.193</td><td>p=0.003</td><td>p=0.253</td><td>p=0.159</td><td>p=0.052</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td rowspan=2></td></tr><tr><td></td><td>+0.122</td><td>+0.08</td><td>+0.204</td><td>+0.022</td><td>+0.099</td><td>-0.00</td></tr><tr><td></td><td>p&lt;0.001</td><td>p&lt;0.001</td><td>p&lt;0.001</td><td>p=0.217</td><td>p&lt;0.001</td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td rowspan=3></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td rowspan=2>p=0.453</td></tr><tr><td></td><td></td><td></td><td></td><td></td></tr></table>

b p-value heatmap for foundation model against baselines for use-case 3

(Finetuned) against all other models for the LUNG1 (left) and RADIO (right) dataset for use-case 3. For each metric-percentage pair, a p-value heatmap (darker colours show non-significant values) is shown with the foundation models on the y-axis and all other models to compare on the x-axis. In each cell, the increase or decrease in metric value is shown along with the corresponding p-value. p-values between models were compared using the permutation test with N = 1000 permutations conducted for each pair-wise comparison.

**Extended Data Fig. 5 | Detailed comparison of the foundation model implementations against baseline methods for nodule malignancy classification and NSCLC prognostication. a**, Comparison of the area-underreceiver operating curve (AUC) and mean average precision(mAP) of the Foundation (Features) and Foundation (Finetuned) against all other methods when using 100%, 50%, 20%, and 10% percent of the training data on use case 2. b, Comparison of the AUC of the Foundation (Features) and Foundation

a Kaplan-Meier curves for groups stratified by using model predictions on the LUNG1 dataset (trained and split on HarvardRT)

![](images/page_19_chart_3.jpg)

![](images/page_19_chart_4.jpg)

![](images/page_19_chart_5.jpg)

![](images/page_19_chart_6.jpg)

![](images/page_19_chart_7.jpg)

![](images/page_19_chart_8.jpg)

![](images/page_19_chart_9.jpg)

![](images/page_19_chart_10.jpg)

b Kaplan-Meier curves for groups stratified by using model predictions on the RADIO dataset (trained and split on HarvardRT)

![](images/page_19_chart_12.jpg)

![](images/page_19_chart_13.jpg)

![](images/page_19_chart_14.jpg)

![](images/page_19_chart_15.jpg)

![](images/page_19_chart_16.jpg)

![](images/page_19_chart_17.jpg)

![](images/page_19_chart_18.jpg)

![](images/page_19_chart_19.jpg)

d Forestplots displaying hazard ratios computed using univariate cox regression for groups stratified by using model predictions on the RADIO dataset (trained and split on HarvardRT)

c Forestplots displaying hazard ratios computed using univariate cox regression for groups stratified by using model predictions on the LUNG1 dataset (trained and split on HarvardRT)

![](images/page_19_chart_22.jpg)

![](images/page_19_chart_23.jpg)

**Extended Data Fig. 6 | Survival analysis for all models implemented on NSCLC prognostication. a**,b, Kaplan Meier curves on the LUNG1 (a) and RADIO (b) datasets for both the foundation model implementation approaches as well as the baseline comparisons are shown. c,d, In c and d, Hazard ratios (HR), computed through univariate Cox regression, for each of the implementation approaches on the LUNG1 and RADIO datasets are shown using forest plots. For both these analyses, groups are determined based on respective model predictions split on the median of the corresponding HarvardRT tuning set

predictions. The error bands in (a,b) represent the 95% confidence interval of the Kaplan-Meier estimates of the survival function. The log-rank test is used to determine significant differences between the groups in the KM analysis. For (c, d), the error bars represent the 95% confidence interval of the hazard ratio, and the p-values are calculated using the Wald test. For the LUNG1 dataset, n = 420 and RADIO, n = 133 samples are used to compute each of the analyses in the plots above.

![](images/page_20_chart_2.jpg)

Extended Data Fig. 7 | Diameter distribution of DeepLesion. Distribution of diameters in the x and y axes for the DeepLesion training dataset based on RECIST bookmarks identified on key slices. Input dimensions of 50x50x50 mm3 were chosen as they covered 93% and 97% of the distribution in the x and y axes, respectively.

![](images/page_21_image_0.jpg)

**Extended Data Fig. 8 | Stages of the implementation pipeline. a,** We first pre-train using a modified version of the SimCLR on 11.467 lesions. The pre-training process consists of a positive contrastive and a negative contrastive loss component. In the positive contrastive loss, augmentations of the same lesion are made to learn similar features. At the same time, the negative contrastive loss learns different features for volumes with and without lesions. b, In the second stage, for each task, different implementation approaches are followed by adapting the pretrained model by either extracting features from a frozen model followed by linearly predicting a target or by fine-tuning all model weights for predicting a target.

a Stage 1: Pre-train using modified SimCLR on 11,467 lesions

b Stage 2: Adapt pre-trained model to downstream tasks

![](images/page_21_image_6.jpg)

<table><tr><td></td><td>Pre-training</td><td colspan=3>Use-case 1: LesionAnatomical SiteClassification</td><td colspan=3>Use-case 2:Nodule MalignancyClassification</td><td colspan=4>Use-case 3:Classification of survival for NSCLC tumors</td><td>Stability</td></tr><tr><td>Cohorts</td><td>DeepLesion</td><td colspan=3>DeepLesion</td><td colspan=3>LUNA16</td><td colspan=2>HarvardRT</td><td>LUNG1</td><td>RADIO</td><td>RIDER</td></tr><tr><td>Institution</td><td>NIH Clinical Center</td><td colspan=3>NIH Clinical Center</td><td colspan=3>Multi-center</td><td colspan=2>Dana-FarberCancer Center</td><td>MAASTROClinic</td><td>Stanford &amp;Palo Alto VA</td><td>MSKCC</td></tr><tr><td>Usage</td><td>Pre-train</td><td>Train</td><td>Tune</td><td>Test</td><td>Train</td><td>Tune</td><td>Test</td><td>Train</td><td>Tune</td><td>Test</td><td>Test</td><td>Test</td></tr><tr><td>Samples</td><td>11,467</td><td>2610</td><td>1220</td><td>1221</td><td>338</td><td>169</td><td>170</td><td>203</td><td>88</td><td>420</td><td>133</td><td>52</td></tr><tr><td>Patients</td><td>2,312</td><td>553</td><td>379</td><td>390</td><td>266</td><td>149</td><td>150</td><td>203</td><td>88</td><td>420</td><td>133</td><td>26</td></tr></table>

<table><tr><td rowspan=2 colspan=2></td><td rowspan=2 colspan=2>Use-case 1:Lesion Anatomical SiteClassification</td><td rowspan=2 colspan=2>Use-case 2:Nodule MalignancyClassification</td><td colspan=6>Use-case 3:Classification of survival for NSCLC tumors</td></tr><tr><td colspan=2>HarvardRT</td><td colspan=2>LUNG1</td><td colspan=2>RADIO</td></tr><tr><td rowspan=8 colspan=2>OutcomeDistribution</td><td>bone</td><td>4.1%</td><td rowspan=4>benign</td><td rowspan=4>51.7%</td><td rowspan=4>alive (2-year)</td><td rowspan=4>54.2%</td><td rowspan=4>alive (2-year)</td><td rowspan=4>59.7%</td><td rowspan=4>alive (2-year)</td><td rowspan=4>78.9%</td></tr><tr><td>abdomen</td><td>16.3%</td></tr><tr><td>mediastinum</td><td>14.3%</td></tr><tr><td>liver</td><td>9.7%</td></tr><tr><td>lung</td><td>41.1%</td><td rowspan=4>malignant</td><td rowspan=4>48.3%</td><td rowspan=4>dead (2-year)</td><td rowspan=4>45.7%</td><td rowspan=4>dead (2-year)</td><td rowspan=4>40.1%</td><td rowspan=4>dead (2-year)</td><td rowspan=4>21.0%</td></tr><tr><td>kidney</td><td>3.6%</td></tr><tr><td>soft tissue</td><td>4.6%</td></tr><tr><td>pelvis</td><td>6.0%</td></tr><tr><td rowspan=2>Sex</td><td>M</td><td colspan=2>58.5%</td><td rowspan=2 colspan=2>na</td><td colspan=2>52.2%</td><td colspan=2>68.8%</td><td colspan=2>75.9%</td></tr><tr><td>F</td><td colspan=2>41.5%</td><td colspan=2>47.7%</td><td colspan=2>31.1%</td><td colspan=2>24%</td></tr><tr><td colspan=2>Age(median)</td><td colspan=2>58.0</td><td colspan=2>na</td><td colspan=2>69.6</td><td colspan=2>68.58</td><td colspan=2>70.0</td></tr></table>

Extended Data Fig. 9 | Dataset breakdown. The first table shows the 6 different cohorts used in this study along with eligible scans and patients. A secondary table shows the outcome, sex, and age distribution of each of the cohorts.

# natureportfolio

Corresponding author(s): Hugo Aerts

Last updated by author(s): 01/23/2024

# Reporting Summary

Nature Portfolio wishes to improve the reproducibility of the work that we publish. This form provides structure for consistency and transparency in reporting. For further information on Nature Portfolio policies, see our Editorial Policies and the Editorial Policy Checklist.

## Statistics

For all statistical analyses, confirm that the following items are present in the figure legend, table legend, main text, or Methods section.

n/a | Confirmed

The exact sample size (n) for each experimental group/condition, given as a discrete number and unit of measurement

A statement on whether measurements were taken from distinct samples or whether the same sample was measured repeatedly

The statistical test(s) used AND whether they are one- or two-sided X Only common tests should be described solely by name; describe more complex techniques in the Methods section.

A description of all covariates tested

A description of any assumptions or corrections, such as tests of normality and adjustment for multiple comparisons

A full description of the statistical parameters including central tendency (e.g. means) or other basic estimates (e.g. regression coefficient) X AND variation (e.g. standard deviation) or associated estimates of uncertainty (e.g. confidence intervals)

For null hypothesis testing, the test statistic (e.g. F, t, r) with confidence intervals, effect sizes, degrees of freedom and P value noted X Give P values as exact values whenever suitable.

For Bayesian analysis, information on the choice of priors and Markov chain Monte Carlo settings

For hierarchical and complex designs, identification of the appropriate level for tests and full reporting of outcomes

Estimates of effect sizes (e.g. Cohen's d, Pearson's r), indicating how they were calculated

Our web collection on statistics for biologists contains articles on many of the points above.

## Software and code

Policy information about availability of computer code

Data collection

Open-source software: Python 3.8, AcademicTorrents, The Cancer Imaging Archive, Imaging Data Commons, BigQuery Commercial software: Mass General Brigham PACS for HarvardRT

Data analysis

All open source software; Model design and implementation: Python 3.8 and Pytorch 2.0; Online pipeline implementation for model sharing: Python 3.8 and associated packages; Statistical analysis: Python 3.8 and R 3.6.3. All computer code is made available publicly on our Github repository (https://github.com/AIM-Harvard/foundation-cancer-image-biomarker). We provide package management through Python poetry and share a lock file to ensure exact versioning of packages

For manuscripts utilizing custom algorithms or software that are central to the research but not yet described in published literature, software must be made available to editors and reviewers. We strongly encourage code deposition in a community repository (e.g. GitHub). See the Nature Portfolio guidelines for submitting code & software for further information.

| Please select the one below that is the best fit for your research. If you are not sure, read the appropriate sections before making your selection. |
| --- |
| Ecological, evolutionary &amp; environmental sciences Behavioural &amp; social sciences |
| For a reference copy of the document with all sections, see nature.com/documents/nr-reporting-summary-flat.pdf |

## Data

Policy information about availability of data

All manuscripts must include a data availability statement. This statement should provide the following information, where applicable:

\- Accession codes, unique identifiers, or web links for publicly available datasets

\- A description of any restrictions on data availability

\- For clinical datasets or third party data, please ensure that the statement adheres to our policy

The majority of the datasets utilized in this study are openly accessible for both training and validation purposes and can be obtained from the following sources: i) DeepLesion [nihcc.app.box.com/v/DeepLesion], used both for our pre-training and use-case 1 ii) LUNA16 [luna16.grand-challenge.org] used for developing our diagnostic image biomarker iii) LUNG1 [wiki.cancerimagingarchive.net/display/Public/NSCLC-Radiomics] and iv) RADIO [wiki.cancerimagingarchive.net/display/ Public/NSCLC+Radiogenomics] used for the validation of our prognostic image biomarker model. Imaging and clinical data for the LUNG1 and RADIO datasets were obtained from Imaging Data Commons collections. The training dataset for our prognostic biomarker model, HarvardRT, is internal to Mass General Brigham institutions and contains sensitive protected health information. Due to privacy concerns and legal restrictions associated with patient data, the complete dataset cannot be made publicly available. However, we have shared the model predictions obtained on this dataset so to ensure that our statistical analyses can be reproduced. Researchers interested in accessing the dataset can submit a formal request detailing the intended use of the data directed to Raymond H. Mak, M.D. Artificial Intelligence in Medicine (AIM) Program, Mass General Brigham, Harvard Medical School, Harvard Institutes of Medicine – HIM 343, 77 Avenue Louis Pasteur, Boston, MA 02115, P - 617.525.7156, F - 617.582.6037, Email: RMAK@partners.org Each request will be evaluated on a case-by-case basis in compliance with the ethical guidelines and agreements under which the data was collected.

## Human research participants

Policy information about studies involving human research participants and Sex and Gender in Research

| Reporting on sex and gender | N/A |
| --- | --- |
| Population characteristics | N/A |
| Recruitment | N/A |
| Ethics oversight | N/A |

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Field-specific reporting

## Life sciences study design

All studies must disclose on these points even when the disclosure is negative.

<table><tr><td colspan="2">All studies must disclose on these points even when the disclosure is negative.</td></tr><tr><td>Sample size</td><td>Sample size was not determined by calculation as this was not a prospective study. Sample size was dependent on availability of data from pre-existing clinical datasets. These datasets were further curated for purposes relevant to the study (see data exclusions below), such sample size was kept as large as possible for purposes of statistical analysis</td></tr><tr><td>Data exclusions</td><td>Relevant data exclusion criteria was chosen based on the use-case and cohort. For the DeepLesion cohort, CT scans with a slice thickness greater than 3mm were discarded due to insufficient image quality along the z-axis. For the LUNA16 cohort we excluded CT scans where lesions had indeterminate malignancy indicated through consensus (average score) among the radiologists. For HarvardRT, LUNG1 and RADIO we excluded patient scans with missing or corrupt primary tumor annotations (processed using open-source package plastimatch). We also excluded patients with incomplete follow-up information at the two-year time point. Our data download and preprocessing code is end-to- end and explicitly shows all exclusion criteria.</td></tr><tr><td>Replication</td><td>The software code for the model pipeline and statistical analyses were compiled and cross-checked by members of the research team (not solely the author of the code) to determine if the outputs matched what was reported in the manuscript and figures.</td></tr><tr><td>Randomization</td><td>Allocation was not random as this study was retrospective.</td></tr><tr><td>Blinding</td><td>It was not possible to fully blind assessors during data analysis as this was a retrospective study based on pre-existing clinical datasets whereby data curation and data analyses were performed by the same individuals.</td></tr></table>

# Reporting for specific materials, systems and methods

We require information from authors about some types of materials, experimental systems and methods used in many studies. Here, indicate whether each material, system or method listed is relevant to your study. If you are not sure if a list item applies to your research, read the appropriate section before selecting a response.

<table><tr><td colspan="2">eriais &amp; experienitar systeniis n/a Involved in the study</td><td colspan="2"></td></tr><tr><td></td><td>Antibodies</td><td>n/a ChIP-seq</td><td>Involved in the study</td></tr><tr><td>X</td><td>Eukaryotic cell lines</td><td></td><td>Flow cytometry</td></tr><tr><td></td><td>Palaeontology and archaeology</td><td>X</td><td></td></tr><tr><td></td><td>Animals and other organisms</td><td></td><td>MRl-based neuroimaging</td></tr><tr><td></td><td></td><td></td><td></td></tr><tr><td></td><td>Clinical data X</td><td></td><td></td></tr><tr><td></td><td colspan="3">Dual use research of concern</td></tr></table>

## Clinical data

## Policy information about clinical studies

All manuscripts should comply with the ICMJE guidelines for publication of clinical research and a completed CONSORT checklist must be included with all submissions.

<table><tr><td colspan="2">All manuscripts should comply with the ICMJE guldelines for publication of cinical research and a completed CONSORT checklist must be inciuded with all submissions</td></tr><tr><td>Clinical trial registration</td><td>n/a - this study was not a clinical trial</td></tr><tr><td>Study protocol</td><td>This was not a clinical trial but a retrospective study using pre-existing clinical datasets. The study protocols are described in the manuscript and can be found online for the public datasets.</td></tr><tr><td rowspan="2">Data collection Outcomes</td><td>Clinical data was collected a priori to the study under separate protocols. DeepLesion, LUNA16, LUNG1 and RADIO datasets are publicly available and have been previously used in several studies (Refer to details and citation in the manuscript for each of these datasets). HarvardRT, our internal dataset, is a cohort of 317 patients with stage I-IIIB NSCLC treated with radiation therapy at the Dana-Farber Cancer Institute and Brigham and Women&#x27;s Hospital, Boston, MA, US, between 2001 and 2015. This dataset has also been used in a previous study from our group and is cited in the manuscript.</td></tr><tr><td>This study looked at different outcomes depending on the clinical use-case of interest. Our first, technical validation use-case focused on predicting anatomical site of the lesion from one of 8 anatomical sites. This was evaluated using balanced accuracy calculated across the sites and mean Average Precision (mAP). For the use-case of nodule malignancy prediction, we determined the likelihood of a nodule to be malignant and compared performance to radiologist labels using AUC-ROC and mAP. Finally, in the case of NSCLC prognostication, we chose to predict two-year overall survival as the endpoint, as this was the most stringent and most clinically relevant outcome measure for purposes of assessing prognostic power of the model on a clinical population of cancer patients. We evaluated our predicted survival outcome using 1) ROC-AUC when compared with the true survival outcome, 2) Kaplan-Meier curves to determine the ability of our predicted score to stratify patient groups, and 3) Univariate cox regression to demonstrate the prognostic power of our compared models.</td></tr></table>