![](images/page_0_image_2.jpg)

Published in final edited form as: IEEE J Biomed Health Inform. 2023 February 01; 27(2): 1106–1117. doi:10.1109/JBHI.2022.3224727.

# Hi-BEHRT: Hierarchical Transformer-Based Model for Accurate Prediction of Clinical Events Using Multimodal Longitudinal Electronic Health Records

**Yikuan Li**, Deep Medicine, Oxford Martin School, University of Oxford, OX1 2JD Oxford, U.K

**Mohammad Mamouei**, Deep Medicine, Oxford Martin School, University of Oxford, OX1 2JD Oxford, U.K

**Gholamreza Salimi-Khorshidi**, Deep Medicine, Oxford Martin School, University of Oxford, OX1 2JD Oxford, U.K

**Shishir Rao**, Deep Medicine, Oxford Martin School, University of Oxford, OX1 2JD Oxford, U.K

**Abdelaali Hassaine**, Deep Medicine, Oxford Martin School, University of Oxford, OX1 2JD Oxford, U.K

**Dexter Canoy**, Deep Medicine, Oxford Martin School, University of Oxford, OX1 2JD Oxford, U.K

**Kazem Rahimi** Deep Medicine, Oxford Martin School, University of Oxford, OX1 2JD Oxford, U.K

Yikuan Li: yikuan.li@wrh.ox.ac.uk; Mohammad Mamouei: mohammad.mamouei@wrh.ox.ac.uk; Gholamreza Salimi-Khorshidi: reza.khorshidi@wrh.ox.ac.uk; Shishir Rao: shishir.rao@wrh.ox.ac.uk; Abdelaali Hassaine: abdelaali.hassaine@wrh.ox.ac.uk; Dexter Canoy: dex-ter.canoy@wrh.ox.ac.uk; Thomas Lukasiewicz: thomas.lukasiewicz@cs.ox.ac.uk; Kazem Rahimi: kazem.rahimi@wrh.ox.ac.uk

## Abstract

Electronic health records (EHR) represent a holistic overview of patients’ trajectories. Their increasing availability has fueled new hopes to leverage them and develop accurate risk prediction models for a wide range of diseases. Given the complex interrelationships of medical records and patient outcomes, deep learning models have shown clear merits in achieving this goal. However, a key limitation of current study remains their capacity in processing long sequences, and long sequence modelling and its application in the context of healthcare and EHR remains unexplored. Capturing the whole history of medical encounters is expected to lead to more accurate predictions, but the inclusion of records collected for decades and from multiple

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work is licensed under a Creative Commons Attribution 4.0 License. For more information, see [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Correspondence to: Kazem Rahimi, kazem.rahimi@wrh.ox.ac.uk.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Corresponding author: Kazem Rahimi.</span></small>

resources can inevitably exceed the receptive field of the most existing deep learning architectures. This can result in missing crucial, long-term dependencies. To address this gap, we present Hi-BEHRT, a hierarchical Transformer-based model that can significantly expand the receptive field of Transformers and extract associations from much longer sequences. Using a multimodal largescale linked longitudinal EHR, the Hi-BEHRT exceeds the state-of-the-art deep learning models 1% to 5% for area under the receiver operating characteristic (AUROC) curve and 1% to 8% for area under the precision recall (AUPRC) curve on average, and 2% to 8% (AUROC) and 2% to 11% (AUPRC) for patients with long medical history for 5-year heart failure, diabetes, chronic kidney disease, and stroke risk prediction. Additionally, because pretraining for hierarchical Transformer is not well-established, we provide an effective end-to-end contrastive pre-training strategy for Hi-BEHRT using EHR, improving its transferability on predicting clinical events with relatively small training dataset.

## Index Terms

Deep learning; electronic health records; risk prediction

## Introduction

RISK models play an important role in disease prognosis, diagnosis, and intervention. Currently, most risk models are conventional statistical models based on expert-selected predictors. For instance, QRISK, Framingham risk score, and ASSIGN risk score are commonly used models for cardiovascular diseases [1]. However, with the growing access to EHR, especially linked longitudinal EHR, from millions of patients, we now have an unprecedented opportunity to achieve a better understanding of patients’ health trajectories, and to develop novel risk prediction models, which can capture important predictors and their longterm interdependencies towards more accurate risk prediction.

EHR provide up-to-date and comprehensive information about patients. It allows a clinician to assess the entire patient journey and represents what is actually available in clinical practice [2]. Due to its complexity and heterogeneity, modelling using large-scale EHR is a challenge. Some of the previous works have shown that deep learning is an effective method and deep learning models outperform standard statistical models in various complex risk prediction tasks using EHR. For instance, Nguyen et al. [3] introduced a convolutional neural network (CNN) model named Deepr for the prediction of readmission and it substantially outperformed the logistic regression (LR). Choi et al. [4] applied a shallow recurrent neural network (RNN) for the prediction of heart failure and greatly improved the prediction performance compared to the LR and multi-layer perceptron. Recently, Transformer-based models have gained wide popularity for risk prediction using EHR due to their superior performance for handling sequential data. In one of the earliest works in applying Transformer to EHR, Li et al. [5] proposed BEHRT and presented the idea of utilizing multiple embeddings (i.e., event, visit, age, and position) to represent a patient’s medical history. It substantially outperformed the CNN and RNN-based models for the subsequent visit risk prediction. In a similar attempt, another Transformer adaptation, Med-BERT [6], had a similar structure as the BEHR. It only included event and position

embedding for patient representation learning and trained on EHR data from 20 million patients. Building on these works, a recent study proposed CEHR-BERT [7], which used different strategy for the incorporation of event, visit, age, and position, together with the additional artificial time tokens, for patient representation. It achieved outstanding performance for four different risk prediction tasks.

However, existing works as applied to EHR have largely been based on US EHR [8] and relied on a fraction of information available in the datasets (typically disease and medications from hospital records). This would typically involve maximally a few hundred records from a patient [4], [6]. A realistic demand of using more comprehensive information from the records can substantially increase the number of available records and expand the EHR sequence length for modelling. Therefore, adapting risk prediction model to handle patients with thousands of records or even longer EHR sequence and avoid missing important historical information is highly desired, but still remains as a critical bottleneck. For instance, the complexity of Transformer-based models grows quadratically as the sequence length grows [9], and a Transformer model with over 100 million parameters can only handle a sequence with maximally 512 sequence length [10].

Recent research has proposed two potential solutions for the Transformer-based models: 1) the use of sparse attention or lower-rank approximation to replace the classic self-attention mechanism in Transformer (e.g., Longformer [11] and Linformer [12]); 2) and the use of hierarchical model architectures to extract local temporal features and reduce sequence length before feeding into the higher-level Transformer architecture [13]. Both approaches substantially reduce the complexity of Transformer models and adapt them to better handle data with longer sequence. Considering that medical events naturally have stronger local correlation (i.e., the closer two events are in time, the more likely that they are also semantically related), the first objective of this paper is to apply the hierarchical model architecture [13] to further enhance a state-of-the-art Transformer-based risk prediction model, BEHRT [5]. The hierarchical BEHRT (Hi-BEHRT) model will be able to handle risk prediction for patients with more comprehensive and longer EHR than BEHRT. We will investigate and compare model performance on incident risk prediction for four diseases: heart failure (HF), diabetes, chronic kidney disease (CKD), and stroke. In addition, by contrast with BEHRT which used diagnosis only as model input, we will also include information about medications, procedures, tests, blood pressure (BP) measurement, drinking status, smoking status, and body mass index (BMI), which are important predictors of outcomes and periodically measured in routine clinical practice.

In addition to the model architecture, the pre-training strategy is also a critical component in modelling. Most of the current pre-training methods for Transformer are either based on the masked language model (MLM) or the sequence pair prediction (e.g., the next sentence and the next segment prediction) or both [5], [10], [14]. Because the definition of the “next sentence” in EHR is not as clearly defined as the concept in natural language processing, MLM is deemed a more suitable approach in EHR applications [5], [14]. In terms of the training task, MLM predicts the masked records in a sequence using their contexts. However, in the hierarchical structure, the lower-level feature extractor has transformed the records into high dimensional representations, thus, defining a clear label for MLM training is difficult. Some of the previous works using hierarchical Transformer only initialized the weight of embeddings or certain components of a model using weights pre-trained on other tasks [13]. Therefore, pre-training the entire hierarchical Transformer architecture and fine-tuning on down-stream tasks using EHR is still not well-established. Recent proposed self-supervised pre-training framework on contractive learning, more specifically, bootstrap your own latent [15] (BYOL) provides an alternative approach for pre-training. It directly compares the latent representations from the model, expecting the different augmentations of the same input to have similar representations. Therefore, it is flexible in terms of the model architecture and can be adopted to the Hi-BEHRT model. However, the reported advantage of BYOL in pre-training and overcoming data scarcity has only been tested on an image dataset and whether this can have some advantages when applied to sequential EHR is unclear. To this end, the second objective of this paper is to evaluate the usability of BYOL for sequential Hi-BEHRT model using EHR.

## II Methods

## A Data Source and Cohort Selection

We undertook a cohort study in a large population of primary care patients using Clinical Practice Research Datalink (CPRD) [16]. It is one of the largest deidentified longitudinal EHR dataset that contains patient data from approximate 7% of the U.K. population [17]. Primary care records from CPRD can also link to secondary care records from Hospital Episodes Statistics Admitted Patient Care data and death registration data from the Office for National Statistics. It is broadly representative in terms of age, sex, and ethnicity. We identified an open cohort of patients aged 16 years and older and contributed to data between Jan 1, 1985 and Sep 30, 2015. Patients were eligible for inclusion if their records were labelled as “accept” by the CPRD quality control [16] and they were linked to Hospital Episodes Statistics. This led to a cohort with 4063811 patients.

Among the identified patients, we split them into 60%, 10%, and 30% for training, tuning, and validation for the risk prediction task, respectively. Additionally, the patients in the training and tuning cohorts were also used for pre-training. Within each risk prediction cohort, we identified two important dates for each patient, an incident date of the event of interest and a baseline date. All the records before the baseline date were used as learning period to predict the 5-year risk of an event of interest after it. Given the known inaccuracies in recording of timing of events, we also ignored the events that occurred within 1-year after the baseline date. We achieved this by firstly identifying the incident date for all positive cases, and randomly selected a baseline date within a 1-year to 5-year window before the incident date. For patients who did not have recorded event of interest, we considered them as negative patients, and randomly selected a baseline date for each of them with a guarantee of having at least 5 years of records after the baseline date. For all risk prediction tasks, we also excluded patients who had less than 3 years of records (learning period) before the baseline date.

## B Case Identification

In this study, we focused on 5-year risk estimation of the incidence of HF, diabetes, CKD, and stroke. HF was defined as a composite condition of rheumatic heart failure, hypertensive heart and disease with (congestive) heart failure and renal failure, Ischemic cardiomyopathy, chronic cor pulmonale, congestive heart failure, cardiomyopathy, left ventricular failure, and cardiac, heart, or myocardial failure; Diabetes was defined as a composite condition of type 1 and type 2 diabetes mellitus, malnutrition-related diabetes mellitus, other specified diabetes mellitus, and pre-existing malnutrition-related diabetes mellitus [18]; CKD included chronic kidney disease from stage 1 to stage 5, kidney transplant failure and rejection, obstructive and reflux uropathy, acute renal failure, nephrotic syndrome, hypertensive renal failure, type 1 and 2 diabetes mellitus with kidney complications, chronic tubulo-interstitial nephritis [19]; and the identification of stroke used a composite condition of cerebrovascular diseases, subarachnoid hemorrhage, intracerebral hemorrhage, sequelae of cerebrovascular disease, cerebral infarction, and occlusion and stenosis of cerebral arteries [19]. We further defined the incident HF, diabetes, CKD, and stroke as the first record of corresponding disease in primary care or hospital admission records from any diagnostic position. The list of International classification of diseases, tenth revision [20] (ICD-10) codes been used to identify these four diseases can be found in Supplementary.

## C Data Processing

We included records from diagnoses, medications, hospital procedures, general practice (GP) tests, BP measurements (both systolic and diastolic pressure), drinking status, smoking status, and BMI. For diagnosis, we used ICD-10 as the standard format, thus, we mapped all diagnostic records from the primary care (Read [21]) to the ICD-10 level 4 as the work proposed by Has-saine et al. [22]. In brief, all codes were mapped to ICD-10 using a vocabulary provided by NHS digital [23] and SNOMED-CT [24]. The NHS digital vocabulary had higher priority than the SNEMOED-CT wherever a conflict occurred. For medications, procedure, and test, we used British National Formulary (BNF) [25] coding scheme in the section level, The Office of Population Censuses and Surveys (OPCS) Classification of Interventions and Procedures codes, and Read code, respectively. Both drinking and smoking status were recorded as categorical values, including current drinker/smoker, ex, and non. For continuous values, we included systolic pressure, diastolic pressure, and BMI within range 80 to 200 mmHg, 50 to 140 mmHg, and 16 to $50\; kg / m ^2,$ respectively. Afterwards, we categorized systolic and diastolic pressure into bins with a 5-mmHg step size (e.g., 80-85 mmHg). BMI was processed the same way with a step size $1   \mathrm { k g } / \mathrm { m } ^ { 2 } .$ . In the end, all records of a patient were formatted as a sequence and ordered by the event date. For the convenience of modelling, additional feature of each record, age, was also calculated by the event date and the patient’s date of birth. All the records in the pre-training dataset were used for pre-training. However, in the risk prediction dataset, only records before the baseline date were used as learning period for risk prediction tasks.

## D Training and Validation of the Models

We used the same hyper-parameters for pre-training and all four risk prediction tasks. The hyper-parameters were tuned on the tuning set of HF risk prediction task. Afterwards, we reported area under the receiver operating characteristic (AUROC) curve and area under the precision recall (AUPRC) curve validated on the validation set of each risk prediction task with model trained on data from both training and tuning set.

## E Model Derivation and Development

Fig. 1 uses a hypothetical patient to show the model architecture of the BEHRT model [5] and the proposed Hi-BEHRT model. For the BEHRT model, four types of embeddings were taken as inputs. The token embeddings were projected from all available codes or categorical variables of records from diagnosis, medication, procedure, test, BP measurement, drinking status, smoking status, and BMI. The age embeddings were representations of the age in year. The segmentation embeddings alternatively changed between different visits with value 0 and 1 and the position embeddings monotonically increase across different visits. The embedding of each encounter (i.e., a record and its corresponding age, segmentation, and position) is represented by the summation of the record, age, segmentation, and position embeddings. The inputs were followed with a Transformer model to extract the feature interactions, and the latent representation of the first timestep in the last layer was projected by a pooling layer for risk prediction.

Instead of extracting the interaction of records in the entire medical history, we used a similar idea as the work proposed by Pappagari el al. [13] for the Hi-BEHRT. The Hi-BEHRT model used a sliding window to segment the full medical history into smaller segments and applied a Transformer as a local feature extractor to extract temporal interaction within each segment. Because medical records naturally have stronger correlation when they are closer in time, we would expect the local feature extractor learns the most representative latent representation for each segment. Afterwards, we applied another Transformer as a feature aggregator to globally summarize the local features extracted in all segments. Similarly, a risk prediction was made based on the latent representation from a pooling layer.

## F Pre-training

We applied BYOL [15] for the self-supervised pretraining. It was originally designed for image representation learning. In this work, we implemented this idea with MLM [10] and adapted it to pre-train our Hi-BEHRT model.

**1) BYOL—**The main idea of BYOL is that the different augmentations of the same data should have similar representations. Therefore, this framework has two networks for training: an online network and a target network. The online network includes an encoder, a projector, and a predictor; the target network has a similar architecture as the online network but with a different set of weights. As shown in Fig. 2, the objective of the task is to minimize the mean squared loss between the output of the online predictor and the output of the target projector. The weights of the online network are updated through backpropagation; however, the weights of the target network are the exponential moving average of the weights of the online network. This can be shown as following,

$$
\varsigma \gets \tau \varsigma + ( 1 - \tau ) \theta ,
$$

where ζ and θ are the weights of the target network and the online network, respective, and τ is a decay factor between 0 and 1.

**2) BYOL for Hierarchical BEHRT—**In our study, the encoder was the Hi-BEHRT model, and both the projector and the predictor were a one hidden layer multi-layer perceptron network. Additionally, to adapt BYOL for EHR, we applied two augmentation strategies at present study for the raw EHR and the segment representations, respectively. We referred them as EHR augmentation and segment augmentation as shown in Fig. 2. The purpose of EHR augmentation is to enrich the EHR data and increase the data diversity. Segment augmentation is the key component of applying BYOL for Hi-BEHRT. Firstly, we only applied segment augmentation to a certain proportion of time steps in the latent segment representation space, similar to the idea of MLM in BERT [10]. Additionally, unlike the BYOL, which applies augmentation to both online and target network, we only augmented the segment representations in the online network and did not augment anything in the target network (as shown in Fig. 2). The intuition is that we expect the context can provide sufficient information for the network to reproduce the representation for the augmented time steps. Therefore, our objective was to use the online and the target network to reduce the dissimilarity of the representation of the augmented time steps and their original representations, and this can be achieved by optimizing the summation of the similarity loss of all augmented time steps.

**3) EHR Augmentation—**EHR augmentation was applied before sliding window. We applied random crop for the EHR with a probability $P _ { c }$ and randomly masked each token with a probability $P _ { m }$ Random crop means randomly select a subset period of EHR. This allows to create more diverse medical records for a patient by assuming that patient enters and leaves the study at a different time.

**4) Segment Augmentation—**Segment augmentation was applied to segment representations before feeding them into feature aggregator. We either masked a segment representation by casting it to 0 or added a standard Gaussian noise to deprecate the latent representation.

## G Implementation Details

**1) Data Augmentation—**For pre-training, we firstly used 50% probability $( P _ { c } )$ to random crop a EHR sequence, followed by a random mask with 20% probability $( P _ { m } )$ to mask each record. We additionally had 50% probability to augment the segment representation, including 85% probability of masking a representation to 0 and 15% probability of adding standard Gaussian noise to deprecate it.

**2) Architecture—**For comparison, we implemented Hi-BEHRT and compared with BEHRT and two other state-of-the-art benchmark models, Med-BERT [6] and CEHR-BERT [7]. The BEHRT model used hyper-parameters searched in another work [26], and we adopted the same parameters of Transformer for Med-BERT and CEHR-BERT. For Hi-BEHRT, we applied grid search for model tuning (more details can be found in Supplementary). More specifically, for BEHRT model, we used hidden size 150, number of attention heads 6, intermediate size 108, number of layers 8, maximum sequence length 256, dropout rate 0.2, and attention dropout rate 0.3. For Hi-BEHRT model, we extended the maximum sequence length to 1220, which covered the full EHR for approximate 97% patients across all four risk prediction tasks. We used 50 and 30 as the size and the stride for the sliding window, respectively. Similarly, we used hidden size 150, number of attention heads $^ { 6 , }$ intermediate size 108, dropout rate 0.2, and attention dropout rate 0.3. The number of layers for the feature extractor and feature aggregator is 4 and 4, respectively. Additionally, we used moving average decay factor 0.996 as recommended by BYOL to update the target network, and hidden size 150 for both projector and predictor in the pre-training stage for the Hi-BEHRT model. Gaussian error linear units (GELU) were used as activation function for both models.

**3) Model Complexity—**For a Transformer model, the space and time complexity of the self-attention are $O ( L ^ { 2 } { \scriptstyle + } L d )$ and $\mathrm { O } ( L ^ { 2 } d ) ,$ , respectively, where L represents the sequence length and d represents the hidden dimension size. Comparing to Transformer (e.g., BEHRT), the sequence lengths of the local feature extractor and the feature aggregator in the Hierarchical Transformer (e.g., Hi-BEHRT) are the sliding window size (50) and the number of segments (39 for maximum sequence length 1220 with window size 50 and stride size 30), respectively. Both of them are substantially shorter than the sequence length of the Transformer model (256). Even though the space complexity of the local feature extractor increases linearly as the increase of the number of segments, the Hi-BEHRT is still much smaller than the BEHRT model, and the longer the EHR sequence, the bigger the difference.

**4) Optimization—**We used Adam optimizer with a three-stage learning rate scheduler[27]and early stopping strategy, over 100 epochs, to train all models for risk prediction. The three-stage learning scheduler included 10%, 40%, and 50% epochs for warm-up, hold, and cosine decay, respectively. We used batch size 128 and swept the hold learning rate among 5e- 5, 1e-4, and 5e-4, and reported the one with the best performance for each of the risk prediction task. In terms of the early stopping strategy, we stopped training once the validation loss doesn’t decrease for 6 epochs. We followed the same strategy to fine-tune the pre-trained Hi-BEHRT model for the downstream risk prediction tasks. For the pre-training task, we used a similar set up as the BYOL paper [15]. More specifically, we used a stochastic gradient decent optimizer with momentum 0.9, with a cosine decay learning rate schedule, over 1000 epochs, with a warm-up period of 10 epochs. However, due to resource limitation, we were only able to finish 35 epochs for a 10-day training using batch size of 256 split over 2 P100 GPUs.

## III Results

## A Descriptive Analysis of the Cohorts

After cohort selection, we included 2844733 patients in the pre-training cohort, and 2438352, 406381, and 1219078 patients in the training, tuning, and validation cohort, respectively. Moreover, 1995 diagnosis codes, 378 medication codes, 275 test codes, 960 procedure codes, 24 systolic BP categories, 17 diastolic BP categories, and 34 BMI categories were considered for modelling (we created bins from continuous measures for categorization and details can be found in Methods C). The descriptive analysis of the selected cohort for HF,diabetes,CKD, and stroke risk prediction are shown in Table I. We define the learning period as the time period of EHR up to the baseline. Due to the random selection for the baseline for the negative patients and the exclusion of patients who has less than 3 years of learning period, there are certain variability for the number of patients included across different risk prediction tasks.

## B Model Performance Evaluation

We assessed the performance of Hi-BEHRT on four risk prediction tasks and compared it with the performance of BEHRT, Med-BERT, and CEHRT-BERT; and the Hi-BEHRT finetuned on self-supervised pre-training task on the validation set. Additionally, we applied subgroup analysis to evaluate model performance on patients with different learning period in respect of the EHR length. For patients who have EHR length longer than the pre-defined maximum length in BEHRT model (256), we used the latest 256 EHR records in terms of the event date for modelling and the Hi-BEHRT model is processed the same way but with maximum length 1220. We ran each experiment over three seeds and reported the average performance.

**1) Evaluation on Risk Prediction—**Table II shows the performance comparison for the general population. With smaller model size and less model complexity, the Hi-BEHRT model shows superior performance and outperforms the benchmark models on all risk prediction tasks with 1% to 5% and 1% to 10% absolute improvement for AUROC and AUPRC, respectively. The improvement is more substantial for HF, diabetes, and CKD risk prediction and compared with BEHRT and Med-BERT, and it significantly (p-value < 0.05 using Wilcoxon Signed-Rank test [28]) outperformed the best performing benchmark model, CEHRT-BERT, for the risk prediction tasks. While the results prove the superior performance of Hi-BEHRT in risk prediction in the general population, its strength is to enhance the prediction for patients with longer EHR.

**2) Subgroup Analysis for Patients With Different Learning Period in Respect of EHR Length—**To better understand how BEHRT, Med-BERT, CEHR-BERT, and Hi-BEHRT handle patients with longer learning period, we evaluated model performance on subgroups of patients that have EHR length 0–256 and longer than 256 in learning period, respectively. Additionally, because patients with longer EHR (i.e., > 256) have higher percentage of positive cases, we included one more experiment, which preserved all negative samples and bootstrapped a subset of positive samples to create an evaluation dataset with similar proportion of positive cases as the subgroup of patients with shorter EHR (i.e., 0–256), for a fairer comparison. We repeated bootstrap for 5 times and reported the averaged results. Here, 256 is the maximum EHR length a Transformer (i.e., BEHRT, Med-BERT, and CEHR-BERT) model can handle in our experiment.

Table III shows that Hi-BEHRT outperforms the benchmark models, especially BEHRT and Med-BERT, in almost all sub-groups for all four risk prediction tasks. More specifically, for patients who have EHR length longer than 256, Hi-BEHRT model shows approximate 2%– 6% and 2%–11% improvement in terms of AUROC and AUPRC, respectively. Additionally, when comparing subgroups of patients with EHR length 0–256 and > 256 but with similar percentage of positive cases, Hi-BEHRT shows a more substantial improvements with the inclusion of more records, proving its advantage on processing long EHR. For instance, for stroke risk prediction, where Hi-BEHRT shows minor improvement in the general population (Table II), the Hi-BEHRT has similar performance as the benchmark models for patients with shorter sequence length, while the improvement for patients with longer EHR is more substantial. Such observation reassures the viability of Hi-BEHRT for handling patients with longer EHR. Moreover, we also notice for HF risk prediction, the performance of BEHRT, Med-BERT, and CEHR-BERT is considerably worse than theHi- BEHRT on short EHRsubgroup. Even within the models themselves, their performance on short EHR subgroup is far worse than their performance on long EHR group. This is quite unusual considering the differences of its performance between long and short EHR subgroups are relatively small for other diseases. One potential reason is HF is an extremely imbalanced task with only 4.7% positive cases and most of the positive cases are within the subgroup of patients whohavelongEHR.Becausethebenchmarkmodelsusedglobal attention and took the latest 256 records for risk prediction on patients with long EHR, and these patients could have different contextual information compared to patients with short EHR. Therefore, the training ofthe benchmark models can be driven to have better discrimination performance for identifying positive cases in long EHR group than in the short EHR group. However, with the inclusion of almost the entire EHR sequence and using sliding window to constrain the receptive field for the local feature extractor, Hi-BEHRT has a better focus on identifying local temporal feature distinguishing patterns between long and short EHR sequence, leading to a more comprehensive risk estimation under both circumstances.

**3) Semi-supervised Training for Risk Prediction—**Next, we evaluated the performance of the Hi-BEHRT obtained when fine-tuning pre-trained representation on the risk prediction task with a small subset of the training dataset (i.e.,both training and tuning sets).We boot strapped 1% and 5% of the training dataset for three runs and reported the averaged AUROC and AUPRC evaluated on the validation set.Table IV shows that comparing to Hi-BEHRT model trained from scratch, the pre-trained representation can provide substantial improvement when fine-tuning on small dataset. In general, for models fine-tuned on the pre-trained representation, they can achieve similar performance as the model trained on 5% of training dataset without pre-training when only been trained on 1% of the training dataset. Additionally, the improvement is clearer when there is a higher percentage of positive cases. For example, CKD with 9.3% of positive cases on 5%subset of training dataset improves 7% and 3% for AUPRC and AUROC, respectively; and stroke with 13% of positive cases on 5% subset oftraining dataset improves 12% and 7% for AUPRC and AUROC, respectively, comparing to the Hi-BEHRT model without pre-training.

## C Ablation Analysis

In this section, we use HF risk prediction task as an example to present ablations on Hi-BEHRT to give an illustration of its behavior and performance. We reported the average performance of models trained over three random seeds.

**1) Training Size and Performance—**In Table IV, we finetuned the pre-trained representations of Hi-BEHRT over 1% and 5% of the training dataset. In this section, we used HF risk prediction as an example to further explore the difference of model performance between with and without pre-training over 1%, 5%, 10%, 20%, 50%, and 100% of the training dataset. As shown in Fig. 3 , model with pre-training has better performance on small dataset (i.e., 1%, 5%, and 10%), and the model with pre-training substantially outperforms the model without pre-pretraining for 31% and 4% in terms of AUPRC and AUROC, respectively,on a subset of training set with 10% of samples and their performance shows strong diminish returns of pretraining at about 20% of training data size. In general, all metrics from both models trained with and without pre-training follow the power law learning curve [29], which includes the small data region (model struggle to learn from a small number of training samples), power-law region (a region that substantially improves model performance with inclusion of more training samples), and irreducible error region (a region that represents the lower-bound error and model will be unable to improve if within this region). The figure shows the model with pre-training can reach the power-law region with smaller sample size. Additionally, figure also shows that our model reaches the irreducible error region with around 50% samples.

**2) Ablation of Modality—**EHR from different modalities can potentially provide different information for modelling. Diagnosis and medication are commonly used modality in risk prediction task. In this experiment, we investigated additional EHR from procedure, test, BP measurement, BMI measurement, drinking and smoking status, and compared how the richness of the EHR affected the model performance. To this end, we used the Hi-BEHRT model reported in Table II and evaluated the model performance on all patients with the inclusion of one additional modality a time besides diagnosis and medication. As shown in Fig. 4, we see a trend that with the inclusion of more modalities, the model performance in terms of AUPRC and AUROC improves. However, the contribution of a modality is highly related to the frequency of that modality in the dataset and its importance. Firstly, model greatly improves with the inclusion of test, BP measurement, and smoking status. One of the most obvious reasons is that all of them have relatively high frequency of recording in the dataset (Table I). On the contrary, BMI, drinking status, and procedure have very poor contribution due to their scarcity, and with the inclusion of other modalities, their occurrence and contribution become more negligible. More specifically, for example, there were 960 procedure codes included in the dataset, however, there were only 4.4 procedure related records on average for each patient. Therefore, the scarcity of the procedure codes in the dataset can limit its contribution to the prediction. Secondly, with similar frequency of recording, the inclusion of BP measurement shows greater improvement than the inclusion of smoking status, indicating BP measurement is a more important modality than smoking status for HF risk prediction.

## IV Discussion

In this article, we proposed an enhanced BEHRT model, Hi-BEHRT, for risk prediction. It can incorporate long EHR sequences from various modalities, address the shortcomings of vanilla Transformers in processing long sequential data, and avoid missing important

historical information in risk prediction. With the capability of using the full medical records, Hi-BEHRT outperformed BEHRT, Med-BERT, and CEHR-BERT in terms of AUROC (1%-5%) and AUPRC (1%-8%) for all four investigated (HF, diabetes, CKD, and stroke) risk prediction tasks. Despite the improvement of Hi-BEHRT for the general population, its strength was to further enhance the risk prediction for patients with long EHR sequence. The experiments demonstrated a 2%-6% and 2%-11% improvement in terms of AUROC and AUPRC, respectively, among patients with long EHR across four risk prediction tasks.

Our work has several novelties. Unlike most existing deep learning risk models that focused on using diagnoses only [5], [6], in this work, we investigated EHR from other modalities, including medication, procedure, test, BP measurement, BMI, drinking status, and smoking status. Since they provided additional information for modelling, as expected, the Hi-BEHRT model achieved better performance with the inclusion of more modalities. Therefore, our work highlighted the great benefit of including rich medical history for accurate risk prediction. However, we further observed that the contribution of a modality to the model performance is in general highly related to its frequency of recording in the dataset. It is partially due to the fact that higher frequencies of recording can provide more information for prediction. Another possible explanation is that the information provided by modalities with low frequency are overpowered by the modalities with much higher frequency. This phenomenon has been described in the natural language processing literature for the embedding of words as well which tend to be biased towards higher word frequencies [30]. Therefore, one potential future work will be to investigate how to incorporate features or modalities with low frequency in a more meaningful way for risk prediction.

Furthermore, to better understand the advantage of including patients’ complete medical history for modelling, we compared Hi-BEHRT to the benchmark models in terms of handling patients with different learning periods. We conducted a subgroup analysis to evaluate model performance on patients who have EHR length within the capacity of Transformer models (i.e., less than or equal to 256 in our study) and longer than the Transformer models’ capacity (i.e., more than 256) in the learning period. We found that the Hi-BEHRT model showed similar or better performance than the benchmark models on risk prediction tasks for patients within the relatively short EHR length group, but it greatly improved model performance with the inclusion of more records (i.e., > 256). However, due to the limitation of sequence length in the benchmark Transformer models, the difference of model performance between patients with long EHR and short EHR is relatively small. Additionally, we notice for very imbalanced outcomes, for example HF, the majority of the positive cases occur in patients with longer EHR and these patients can have different contextual patterns compared to the patients with short EHR. By making risk prediction with only a fraction of the latest records in the benchmark Transformer models when patients have long EHR sequence, they treated patients with long EHR the same way as making prediction for patient with short EHR sequence. Therefore, the models, which rely on the global attention, can be driven to have better discrimination performance for the positive cases with long EHR records in the training and have relatively poor capability of identifying positive cases with short EHR sequence. On the contrary, with the inclusion of the entire EHR, together with local feature extractor and global feature aggregator to identify temporal and global patterns, the Hi-BEHRT model is more capable of distinguishing different patterns of positive cases in both long and short EHR sequences. Considering the majority (70%) of the population have relatively short EHR length (less than 256) in our risk prediction tasks and probably in most of the cases in reality, this can be an important additional feature of our proposed model.

In addition to model architecture, we also evaluated the usability of a contrastive learning pre-training strategy, BYOL, in this work. We combined the framework, which was originally designed for image pre-training, with the MLM task, and adapted it to pre-train our sequential model. With the pre-training, the Hi-BEHRT model can achieve similar performance using only 1% of training data as the model trained without pre-training using 5% of training data. With additional ablation analysis, we concluded that the pre-training can potentially expanded the power-law region [29] and allowed the model to reach powerlaw region with smaller data size. However, our results also indicated that the model performance almost saturated when using 50% of training dataset. It means the model achieves the irreducible error region. Future work should investigate more robust model architectures to shift the power-law curve and improve the model accuracy.

One of the major contributions of this work is the provision of a framework for risk prediction with the inclusion of long and comprehensive EHR. With the growing accessibility and usability of EHR systems, risk prediction using long EHR can be inevitable and have important implications for medical practice. To our best knowledge, long sequence modelling and its application in the context of healthcare and EHR remains unexplored. Our work proposed a potential solution to tackle this problem and investigated its benefit comparing to model that makes prediction using only a fraction of the EHR. Moreover, we provided a self-supervised pre-training framework for the proposed model, and pre-training can adapt risk prediction model to handle tasks with less training data available, which is highly desired in most of the scenarios. We also encourage future work to further explore other long sequence modelling strategies (e.g., Longformer [11]) for EHR modelling.

Our study also has limitations. First, we focused on the risk of HF, diabetes, CKD, and stroke. As such, the conclusion may not generalize to other diseases. Additionally, our work relied on internal validation and the model performance under data shifts or in the external cohorts requires further investigation.

## Supplementary Material

Refer to Web version on PubMed Central for supplementary material.

## Acknowledgment

The funders had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript. The views expressed are those of the authors and not necessarily those of the OMS, the BHF, the GCRF, the NIHR or the Department of Health and Social Care.

The work of Yikuan Li and Kazem Rahimi are supported by British Heart Foundation under Grant FS/PhD/21/29110. The work of Kazem Rahimi and Dexter Canoy under Grant PG/18/65/33872. The work of Kazem Rahimi was also supported in part by the UKRI’s Global Challenges Research Fund under Grant

ES/P0110551/1, and in part by the Oxford NIHR Biomedical Research Centre and the Oxford Martin School, University of Oxford.

## References

[1]. van Staa T-P, Gulliford M, Ng ES-W, Goldacre B, Smeeth L. Prediction of cardiovascular risk using Framingham, ASSIGN and QRISK2: How well do they predict individual rather than population risk? PLoS One. 2014; 9 (10) e106455 [PubMed: 25271417]

[2]. Goldstein BA, Navar AM, Pencina MJ, Ioannidis J. Opportunities and challenges in developing risk prediction models with electronic health records data: A systematic review. J Amer Med Inform Assoc. 2017; 24 (1) 198–208. [PubMed: 27189013]

[3]. Nguyen P, Tran T, Wickramasinghe N, Venkatesh S. Deepr: A convolutional net for medical records. IEEE J Biomed Heal Inform. 2017; Jan; 21 (1) 22–30. DOI: 10.1109/ JBHI.2016.2633963

[4]. Choi E, Bahadori MT, Kulas JA, Schuetz A, Stewart WF, Sun J. RETAIN: An interpretable predictive model for healthcare using reverse time attention mechanism. Proc Adv Neural Inf Process Syst. 2016. 3512–3520.

[5]. Li Y, et al. BEHRT: Transformer for electronic health records. Sci Rep. 2020; 10 (1) 7155 doi: 10.1038/s41598-020-62922-y [PubMed: 32346050]

[6]. Rasmy L, Xiang Y, Xie Z, Tao C, Zhi D. Med-BERT: Pretrained contextualized embeddings on large-scale structured electronic health records for disease prediction. npj Digit Med. 2021; 4 (1) 86. doi: 10.1038/s41746-021-00455-y [PubMed: 34017034]

[7]. Pang C, et al. CEHR-BERT: Incorporating temporal information from structured EHR data to improve prediction tasks. Proc Mach Learn Health. 2021; 158: 239–260.

[8]. Banda JM, Seneviratne M, Hernandez-Boussard T, Shah NH. Advances in electronic phenotyping: From rule-based definitions to machine learning models. Annu Rev Biomed Data Sci. 2018; 1 (1) 53–68. DOI: 10.1146/annurev-biodatasci-080917-013315 [PubMed: 31218278]

[9]. Vaswani A, et al. Attention is all you need. Proc Adv Neural Inf Process Syst. 2017. 5999–6009.

[10]. Devlin, J; Chang, M-W; Lee, K; Google, KT; Language, AI. BERT: Pre-training of deep bidirectional transformers for language understanding; Proc Conf North; 2019. 4171–4186.

[11]. Beltagy I, Peters ME, Cohan A. Longformer: The long-document transformer. 2020. arXiv:2004.05150

[12]. Wang S, Li BZ, Khabsa M, Fang H, Ma H. Linformer: Self-attention with linear complexity. 2020. arXiv:2006.04768

[13]. Pappagari, R; Zelasko, P; Villalba, J; Carmiel, Y; Dehak, N. Hierarchical transformers for long document classification; Proc IEEE Autom Speech Recognit Understanding Workshop; 2019. 838–844.

[14]. Rasmy L, Xiang Y, Xie Z, Tao C, Zhi D. Med-BERT: Pretrained contextualized embeddings on large-scale structured electronic health records for disease prediction. NPJ Digit Med. 2021; 4 (1) 86. doi: 10.1038/s41746-021-00455-y [PubMed: 34017034]

[15]. Grill J-B, et al. Bootstrap your own latent—A new approach to self-supervised learning. Adv Neural Inf Process Syst. 2020; 33: 21271–21284.

[16]. Herrett E, et al. Data resource profile: Clinical practice research datalink (CPRD). Int J Epidemiol. 2015; 44 (3) 827–836. DOI: 10.1093/ije/dyv098 [PubMed: 26050254]

[17]. Conrad N, et al. Temporal trends and patterns in heart failure incidence: A population-based study of 4 million individuals. Lancet. 2018; 391 (10120) 572–580. [PubMed: 29174292]

[18]. Kuan V, et al. A chronological map of 308 physical and mental health conditions from 4 million individuals in the English National Health Service. Lancet Digit Heal. 2019; 1 (2) e63–e77. DOI: 10.1016/S2589-7500(19)30012-3

[19]. Tran J, et al. Patterns and temporal trends of comorbidity among adult patients with incident cardiovascular disease in the U.K. between 2000 and 2014: A population-based cohort study. PLoS Med. 2018; 15 (3) e1002513 [PubMed: 29509757]

[20]. Bramer GR. International statistical classification of diseases and related health problems-Tenth revision. World Health Statist Quarterly. 1988; 41 (1) 32–36.

[21]. Chisholm J. The read clinical classification. BMJ Br Med J. 1990; 300 (6732) 1092. [PubMed: 2344534]

[22]. Hassaine A, et al. Learning multimorbidity patterns from electronic health records using non-negative matrix factorisation. 2019. Jul. Accessed: Jun. 22, 2020 [Online]. Available: [http://arxiv.org/abs/1907.08577](http://arxiv.org/abs/1907.08577)

[23]. NHS-Digital. Read-ICD10 cross map. 2013. [Online]. Available: [https://nhs-digital.citizenspace.com/uktc/crossmaps/](https://nhs-digital.citizenspace.com/uktc/crossmaps/)

[24]. NHS-Digital. SNOMED codes. 2022. [Online]. Available: [https://digital.nhs.uk/services/terminology-and-classifications/snomed-ct](https://digital.nhs.uk/services/terminology-and-classifications/snomed-ct)

[25]. Committee JF. British National Formulary. Accessed: Feb. 27, 2020 [Online]. Available: [https://bnf.nice.org.uk/drugs/paracetamol/](https://bnf.nice.org.uk/drugs/paracetamol/)

[26]. Li Y, et al. Deep Bayesian Gaussian processes for uncertainty estimation in electronic health records. Sci Rep. 2021; 11 (1) 20685 doi: 10.1038/s41598-021-00144-6 [PubMed: 34667200]

[27]. Baevski A, Zhou H, Mohamed A, Auli M. wav2vec 2.0: A framework for self-supervised learning of speech representations. Proc Adv Neural Inf Process Syst. 2020. 12449–12460.

[28]. Demšar J. Statistical comparisons of classifiers over multiple data sets. J Mach Learn Res. 2006; 7: 1–30.

[29]. Hestness J, et al. Deep learning scaling is predictable, empirically. 2017. arXiv:1712.00409

[30]. Gong, C; He, D; Tan, X; Qin, T; Wang, L; Liu, T-Y. FRAGE: Frequency-agnostic word representation; Proc 32nd Int Conf Neural Inf Process Syst; 2018. 1341–1352.

![](images/page_15_image_4.jpg)

Despite the segment representation appearing non-overlapping (right), they are built on overlapping tokens in the sliding window (left). Age, segment, and position embedding are used for providing rich temporal contextual information for modelling.

Fig. 1. Model architecture for BEHRT and hierarchical BEHRT.

![](images/page_16_image_4.jpg)

Fig. 2. Illustration of BYOL and BYOL for hierarchical BEHRT.

BYOL (top) includes four components, data augmentation, encoder, projector, and predictor. Both online and target network have a similar model architecture. BYOL for hierarchical BEHRT (bottom) has similar framework, the segment augmentation corresponds to the augmentation in BYOL (top), and the segment augmentation is conducted on temporal features extracted by local feature extractor.

![](images/page_17_chart_4.jpg)

![](images/page_17_chart_5.jpg)

Fig. 3. Performance of Hi-BEHRT trained on a fraction of training dataset.

![](images/page_18_chart_4.jpg)

Evaluate Hi-BEHRT on patients with inclusion of diagnosis (D), medication (M), procedure (P), test (T), BP measurement (B), BMI (I), smoking status (S), and drinking status (A).

Table I

Descriptive Analysis Of Patients

|  | HF | Diabetes | CKD | Stroke |
| --- | --- | --- | --- | --- |
| General characteristics |  |  |  |  |
| No. of patients | 1,975,630 | 1,885,924 | 1,889,925 | 1,730,828 |
| No. (%) of positive cases | 94,495(4.7) | 91,659(4.9) | 175,440(9.3) | 224,442(12.9) |
| Baseline characteristics |  |  |  |  |
| Mean No. of visits per patient | 64.11 | 60.65 | 65.33 | 59.22 |
| Mean No. of codes per visit | 4.44 | 4.32 | 4.44 | 4.45 |
| Mean (SD) learning period (year) | 8.38 (3.99) | 8.31(3.96) | 8.40 (4.02) | 8,18(3.85) |
| Mean (SD) age(year) | 53.04(18.18) | 52.76(18.33) | 53.89(18.16) | 52.58(18.11) |
| % of patients with at least one diagnosis code | 100 | 100 | 100 | 100 |
| % of patients with at least one medication code | 95.9 | 95.9 | 96.2 | 95.1 |
| % of patients with at least one procedure code | 60.9 | 60.5 | 59.5 | 61.6 |
| % of patients with at least one test code | 88.8 | 88.3 | 88.9 | 88.3 |
| % of patients with at least one BP measurement | 88.1 | 87.7 | 88.2 | 87.4 |
| % of patients with at least one BMI measurement | 70.2 | 68.7 | 70.2 | 69.4 |
| % of patients with at least one drinking status | 62.9 | 61.9 | 63.0 | 62.0 |
| % of patients with at least one smoking status | 83.5 | 82.8 | 83.6 | 82.9 |
| Mean No. of diagnosis codes per patient | 18.84 | 18.35 | 18.57 | 17.27 |
| Mean No. of medication codes per patient | 94.70 | 85.83 | 98.79 | 85.73 |
| Mean No. of procedure codes per patient | 4.40 | 4.28 | 4.04 | 4.39 |
| Mean No. of test codes per patient | 80.13 | 72.03 | 80.76 | 75.80 |
| Mean No. of BP measurement per patient | 15.43 | 14.28 | 15.58 | 14.51 |
| Mean No. of BMI measurement per patient | 2.69 | 2.28 | 2.71 | 2.56 |
| Mean No. of drinking status per patient | 1.38 | 1.28 | 1.40 | 1.32 |
| Mean No. of smoking status per patient | 18.84 | 18.35 | 18.57 | 17.27 |
| Median (IQR) EHR length for learning period | 156(267) | 148(252) | 158(285) | 146(255) |
| No. (%) of patients with EHR length for learning period >256 | 666,450(33.7) | 596,072(31-6) | 649,464(34.4) | 546,437(31.5) |

SD: standard deviation, IQR: interquartile range

Table II Model Performance Evaluation For Risk Prediction

<table><tbody><tr><td>Model</td><td>HF</td><td>Diabetes</td><td>CKD</td><td>Stroke</td></tr><tr><td colspan="5">AUROC</td></tr><tr><td>BEHRT</td><td>0.93</td><td>0.88</td><td>0.91</td><td>0.89</td></tr><tr><td>Med-BERT</td><td>0.92</td><td>0.91</td><td>0.90</td><td>0.89</td></tr><tr><td>CEHR-BERT</td><td>0.94</td><td>0.92</td><td>0.91</td><td>0.89</td></tr><tr><td>Hi-BEHRT</td><td>0.96</td><td>0.93</td><td>0.93</td><td>0.90</td></tr><tr><td colspan="5">AUPRC</td></tr><tr><td>BEHRT</td><td>0.71</td><td>0.66</td><td>0.76</td><td>0.76</td></tr><tr><td>Med-BERT</td><td>0.67</td><td>0.72</td><td>0.76</td><td>0.77</td></tr><tr><td>CEHR-BERT</td><td>0.74</td><td>0.73</td><td>0.77</td><td>0.78</td></tr><tr><td>Hi-BEHRT</td><td>0.77</td><td>0.74</td><td>0.79</td><td>0.79</td></tr></tbody></table>

Table III

Subgroup Analysis For Patients With Different Ehr Length In Learning Period

<table><tbody><tr><td></td><td></td><td></td><td>BEHR T</td><td>Med-BERT</td><td>CEHR-BERT</td><td>Hi-BE HRT</td></tr><tr><td rowspan="2">Sample size</td><td rowspan="2">%(+)</td><td rowspan="2">EHR length</td><td colspan="4">AUROC</td></tr><tr><td colspan="4">AUPRC</td></tr><tr><td colspan="7">HF</td></tr><tr><td rowspan="2">392,161</td><td rowspan="2">2.3</td><td rowspan="2">0-256</td><td>0.91</td><td>0.89</td><td>0.93</td><td>0.95</td></tr><tr><td>0.57</td><td>0.52</td><td>0.62</td><td>0.69</td></tr><tr><td rowspan="2">189,908</td><td rowspan="2">9.0</td><td rowspan="2">&gt;256</td><td>0.91</td><td>0.89</td><td>0.93</td><td>0.94</td></tr><tr><td>0.75</td><td>0.71</td><td>0.77</td><td>0.81</td></tr><tr><td rowspan="2">176,802</td><td rowspan="2">2.3</td><td rowspan="2">&gt;256</td><td>0.91</td><td>0.89</td><td>0.93</td><td>0.95</td></tr><tr><td>0.64</td><td>0.59</td><td>0.68</td><td>0.72</td></tr><tr><td colspan="7">Diabetes</td></tr><tr><td rowspan="2">386,373</td><td rowspan="2">3.2</td><td rowspan="2">0-256</td><td>0.88</td><td>0.90</td><td>0.91</td><td>0.92</td></tr><tr><td>0.61</td><td>0.67</td><td>0.67</td><td>0.68</td></tr><tr><td rowspan="2">171,777</td><td rowspan="2">8.2</td><td rowspan="2">&gt;256</td><td>0.87</td><td>0.90</td><td>0.91</td><td>0.93</td></tr><tr><td>0.70</td><td>0.76</td><td>0.77</td><td>0.80</td></tr><tr><td rowspan="2">169,928</td><td rowspan="2">3.2</td><td rowspan="2">&gt;256</td><td>0.86</td><td>0.90</td><td>0.91</td><td>0.93</td></tr><tr><td>0.63</td><td>0.70</td><td>0.71</td><td>0.74</td></tr><tr><td colspan="7">CKD</td></tr><tr><td rowspan="2">371,577</td><td rowspan="2">5.3</td><td rowspan="2">0-256</td><td>0.89</td><td>0.89</td><td>0.90</td><td>0.90</td></tr><tr><td>0.68</td><td>0.67</td><td>0.69</td><td>0.69</td></tr><tr><td rowspan="2">184,597</td><td rowspan="2">15.7</td><td rowspan="2">&gt;256</td><td>0.90</td><td>0.89</td><td>0.90</td><td>0.93</td></tr><tr><td>0.81</td><td>0.79</td><td>0.81</td><td>0.84</td></tr><tr><td rowspan="2">164,373</td><td rowspan="2">5.3</td><td rowspan="2">&gt;256</td><td>0.90</td><td>0.89</td><td>0.90</td><td>0.93</td></tr><tr><td>0.72</td><td>0.70</td><td>0.72</td><td>0.75</td></tr><tr><td colspan="7">Stroke</td></tr><tr><td rowspan="2">354,698</td><td rowspan="2">10.3</td><td rowspan="2">0-256</td><td>0.89</td><td>0.89</td><td>0.89</td><td>0.89</td></tr><tr><td>0.74</td><td>0.75</td><td>0.75</td><td>0.75</td></tr><tr><td rowspan="2">157,284</td><td rowspan="2">18.3</td><td rowspan="2">&gt;256</td><td>0.88</td><td>0.89</td><td>0.90</td><td>0.92</td></tr><tr><td>0.79</td><td>0.82</td><td>0.82</td><td>0.84</td></tr><tr><td rowspan="2">143,298</td><td rowspan="2">10.3</td><td rowspan="2">&gt;256</td><td>0.88</td><td>0.89</td><td>0.90</td><td>0.92</td></tr><tr><td>0.74</td><td>0.77</td><td>0.77</td><td>0.80</td></tr></tbody></table>

Table IV

Performance Comparison On Transferring Pre-Trained Representations To Risk Prediction Task

<table><tbody><tr><td rowspan="2">Task</td><td rowspan="2">Subset sample size (% of full training set)</td><td rowspan="2">No. (%) of positive</td><td colspan="2">Hi-BEHRT</td></tr><tr><td>Without pretraining</td><td>With pretraining</td></tr><tr><td colspan="5">AUR OC AUP RC AUR OC AU PRC</td></tr><tr><td rowspan="2">HF</td><td>13,827 (1%)</td><td colspan="3">633 (4.5) 0.84 0.19 0.86 0.23</td></tr><tr><td>69,136 (5%)</td><td colspan="3">3,317(4.8) 0.86 0.23 0.88 0.26</td></tr><tr><td rowspan="2">Diabetes</td><td>13,201 (1%)</td><td colspan="3">643 (4.9) 0.70 0.13 0.73 0.16</td></tr><tr><td>66,003 (5%)</td><td colspan="3">3,223 (4.9) 0.79 0.22 0.79 0.22</td></tr><tr><td rowspan="2">CKD</td><td>13,228 (1%)</td><td colspan="3">1,224 (9.3) 0.73 0.22 0.76 0.26</td></tr><tr><td>66,140 (5%)</td><td colspan="3">6,110(9.2) 0.77 0.26 0.80 0.33</td></tr><tr><td rowspan="2">Stroke</td><td>12,114(1%)</td><td colspan="3">1,579 (13.0) 0.65 0.21 0.67 0.23</td></tr><tr><td>60,568 (5%)</td><td colspan="3">7,827 (13.0) 0.68 0.24 0.76 0.41</td></tr></tbody></table>

% of positive represents the percentage of positive cases in the dataset, for example, HF has 633 positive cases in the 1% subset, and it is around 4.5 percent over 13,827 patients.