## Patterns

# Multimodal integrated knowledge transfer to large language models through preference optimization with biomedical applications

## Highlights

• MINT transfers multimodal expertise to unimodal decoder models

• MINT improves text-only rare-disease prediction accuracy

• MINT boosts tissue classification from nucleus images

• MINT preserves general language and vision-language capability

## Authors

Zhanliang Wang, Da Wu, Quan M. Nguyen, Zhuoran Xu, Kai Wang

## Correspondence

[wangk@chop.edu](mailto:wangk@chop.edu)

## In brief

Wang et al. introduce MINT, a framework that transfers knowledge from multimodal biomedical models to unimodal large decoder models through preference optimization. Applied to raredisease prediction and tissue-type classification, MINT improves task performance while preserving general reasoning ability and offers a practical strategy for extending scarce multimodal biomedical knowledge to more flexible foundation models.

**Article**

# Multimodal integrated knowledge transfer to large language models through preference optimization with biomedical applications

Zhanliang Wang,<sup>1,2,6</sup> Da Wu,<sup>1,6</sup> Quan M. Nguyen,<sup>1,3</sup> Zhuoran Xu,<sup>1,4</sup> and Kai Wang<sup>1,5,7</sup>,\*

<sup>1</sup>Raymond G. Perelman Center for Cellular and Molecular Therapeutics, Children’s Hospital of Philadelphia, Philadelphia, PA 19104, USA <sup>2</sup>Applied Mathematics and Computational Science Graduate Program, University of Pennsylvania, Philadelphia, PA 19104, USA <sup>3</sup>Bioengineering Graduate Program, University of Pennsylvania, Philadelphia, PA 19104, USA

<sup>4</sup>Genomics and Computational Biology Graduate Program, University of Pennsylvania, Philadelphia, PA 19104, USA

<sup>5</sup>Department of Pathology and Laboratory Medicine, Perelman School of Medicine, University of Pennsylvania, Philadelphia, PA 19104, USA <sup>6</sup>These authors contributed equally

<sup>7</sup>Lead contact

\*Correspondence: [wangk@chop.edu](mailto:wangk@chop.edu) [https://doi.org/10.1016/j.patter.2026.101544](https://doi.org/10.1016/j.patter.2026.101544)

**THE BIGGER PICTURE** A central challenge in biomedical AI is that the most informative supervision is often multimodal, while real-world deployment frequently restricts models to a single-input modality. This creates a fundamental gap between the richness of biomedical data and the practical constraints of clinical use. Our work introduces MINT, a framework that transfers multimodal biomedical expertise to unimodal large decoder models through preference optimization, thereby enabling downstream text-only or image-only systems to benefit from upstream multimodal supervision. More broadly, MINT suggests a scalable strategy for connecting specialized biomedical models with flexible foundation models, with potential to improve clinical decision support and support future precision medicine applications.

## SUMMARY

The scarcity of high-quality multimodal biomedical data limits the effective fine-tuning of large language models (LLMs) for specialized tasks. We introduce MINT (multimodal integrated knowledge transfer), a framework that aligns unimodal decoder-only models with domain-specific patterns from multimodal biomedical data through preference optimization and that is primarily implemented using the odds ratio preference optimization (ORPO) framework. MINT leverages upstream multimodal machine-learning models to transfer domain expertise to downstream text-only or image-only LLMs, as demonstrated in two applications: (1) rare genetic disease prediction from texts and (2) tissue-type classification using cell nucleus images. In both cases, MINT-based models outperform those enhanced with alternative approaches such as supervised fine-tuning (SFT) and retrieval-augmented generation (RAG), even surpassing much larger foundation models in some scenarios. Our study highlights how MINT effectively grafts the classification strengths of encoder-only models into large decoder-only models, thereby enhancing reasoning abilities and reducing hallucination in biomedical applications.

## INTRODUCTION

Large language models (LLMs) have achieved remarkable advances in natural language understanding and reasoning, powered by the scaling properties of the Transformer architecture<sup>1,2</sup> and pretraining on large-scale, general-purpose text corpora.<sup>3–5</sup> Compared with earlier natural language processing (NLP) models, such as those from the Bidirectional Encoder Representations from Transformers (BERT),<sup>6</sup> LLMs exhibit superior linguistic capabilities, more coherent long-range dependencies, context handling,<sup>6–9</sup> and improved generalization across diverse tasks. Recent models such as Llama 3.17/3.28/3.39 and DeepSeek V310/R111 extend these capabilities further with context windows of up to 128,000 tokens, enabling more accurate processing of lengthy, detailed, and often noisy biomedical documents. This progress has expanded their potential for a broad range of biomedical applications, including summarizing noisy clinical documents,1<sup>2–15</sup> managing patient scheduling,<sup>16–18</sup> and addressing highly specialized tasks such as rare-disease prediction and gene prioritization.<sup>19,20</sup> Despite these advances, adapting LLMs to domain-specific biomedical tasks remains challenging, especially when multimodal data are scarce, supervision is sparse, or the task requires specialized clinical reasoning.

Supervised fine-tuning (SFT)<sup>21,22</sup> is the most commonly employed approach for adapting LLMs to domain-specific tasks using task-specific datasets that are typically much smaller than those used during pretraining. SFT has proven effective for linguistically driven applications.<sup>23–25</sup> For example, Yang et al. developed PhenoGPT<sup>26</sup> to derive phenotypes from long and complex clinical notes by fine-tuning LLMs on data annotated with Human Phenotype Ontology (HPO) terms, achieving improved performance over the foundation LLMs. While such applications demonstrate benefits of SFT in biomedical NLP tasks, the approach faces notable limitations when applied to more complex tasks that require structured prediction and complex logical reasoning, such as rare-disease diagnosis or gene prioritization.<sup>27–29</sup> These tasks often require open-ended generation of precise, long-tail clinical terminology and reasoning beyond the label coverage provided by available supervision, which can be especially challenging for autoregressive LLMs that generate responses token by token.<sup>2</sup> In principle, some settings could be reduced to classification given an exhaustive and well-curated term inventory; however, obtaining sufficiently comprehensive, high-quality annotations at scale is often infeasible in biomedical research, where expert labeling is costly and many disease or tissue categories are rare. The challenge is amplified when labeled data are scarce, as is often the case in biomedical domains. Moreover, indiscriminate fine-tuning on medical datasets can have unintended consequences, potentially weakening the model’s inherent linguistic and logical reasoning abilities significantly.<sup>30–32</sup> These limitations become even more pronounced in zero-shot or few-shot scenarios, where models must handle previously unseen disease classes or tissue types, which are increasingly encountered in real-world clinical practice.<sup>33</sup>

To tackle these challenges, we propose multimodal integrated knowledge transfer (MINT), a framework that facilitates aligning LLMs with domain-specific patterns from multimodal biomedical databases (e.g., images, audios, videos, and clinical texts) while preserving their original linguistic and reasoning capabilities. MINT can be implemented with different preference optimization techniques including direct preference optimization (DPO)<sup>34</sup> and odds ratio preference optimization (ORPO).<sup>35</sup> Preference optimization aligns a language model by learning from pairwise preferences (a chosen response vs. a rejected response) rather than relying solely on token-level supervision. In the reinforcement learning from human feedback (RLHF) paradigm, this is often implemented by training a reward model and optimizing the policy with reinforcement learning (e.g., proximal policy optimization [PPO]), whereas recent methods such as DPO and ORPO optimize the model directly from preference pairs without requiring an explicit reward model. In this paper, we primarily use MINT with ORPO as our default backbone, which we refer to simply as ‘‘MINT’’ hereafter for brevity. The MINT framework comprises two key components: upstream preference-learning dataset construction and downstream LLM model training. In the upstream pipeline, a multimodal machine-learning (ML) model is trained to generate a preference-learning dataset, including a list of preferred responses and a list of unfavored responses. In the downstream pipeline, these preference-labeled inputs are used for aligning LLM using ORPO to prioritize preferred responses over unfavored ones while preserving its general linguistic and reasoning capabilities.

To showcase its power, we demonstrate that the MINT framework significantly enhances LLM performance in two important biomedical tasks: phenotype-driven rare-disease prediction and image-based tissue-type classification. For the first task, we utilize GestaltMML,<sup>36</sup> a multimodal Transformer model trained on facial images, clinical texts, and demographic information, to construct a preference-learning dataset. Our results show that the MINT-aligned model outperforms widely used methods such as SFT and retrieval-augmented generation (RAG)<sup>37–39</sup> in the task of performing text-only rare-disease pre-diction and even demonstrates strong performance on previously unseen disease classes in zero-shot settings. The second application of MINT focuses on tissue-type classification from cell nucleus images using the PanNuke database<sup>40,41</sup> and Pathology Language and Image Pretraining (PLIP)<sup>42</sup> model as the upstream multimodal preference dataset generator. By aligning Llama 3.2-Vision-11B-Instruct with preferences generated from PLIP, MINT outperforms other widely used techniques for image-based tissue-type classification, such as SFT. Our MINT approach serves as a similar but alternative technique to RAG, which combines the strength of encoder in classification tasks with large decoder models. Taken together, we believe that the MINT framework can be readily extended to other biomedical applications, enabling the efficient transfer of knowledge from domain-specific multimodal datasets to LLMs or other large decoder models.

## RESULTS

## Overview

In MINT, each task utilizes an upstream multimodal ML model to generate a preference-learning dataset, which consists of mostlikely and least-likely labels for each sample. The downstream LLM then serves as the target for multimodal knowledge transfer (Figure 1). Throughout this results section, we refer to our default implementation (MINT with ORPO) simply as ‘‘MINT’’ for brevity, while the alternative implementation with DPO is referred to as ‘‘DPO.’’

To demonstrate the effectiveness of the MINT framework, we evaluated its performance on two essential tasks: rare genetic disease prediction and tissue-type classification. A summary of datasets, upstream multimodal models, and downstream LLMs used in this study is given in Table 1. For rare-disease pre-diction, the upstream model is GestaltMML, a vision-and-language Transformer-based multimodal ML model, while the downstream model is the text-only Llama-3.2-3B-Instruct, since our input will be clinical texts only. For tissue-type classification, the upstream model is PLIP, a vision-language foundation model designed for pathology AI, whereas the downstream model is Llama 3.2-Vision-11B-Instruct, whose input will be images with a trivial question such as ‘‘what is shown in figure?’’

For both tasks, we used publicly available multimodal datasets to evaluate the performance of different approaches. Phenotype-driven disease prediction<sup>43–46</sup> makes predictions of rare diseases based on patients’ clinical phenotypes, and such predictions can assist physicians in selecting diagnostic modalities or to facilitate clinical labs in finding causal genes and mutations.<sup>47,48</sup> Such clinical phenotypes can include facial photos, clinical notes, lab tests, and other imaging modalities. Several ML models have been developed to utilize facial photos for disease prediction, such as DeepGestalt<sup>49</sup> and GestaltMatcher,<sup>50</sup> which are based on facial image analysis, as well as GestaltMML,<sup>36</sup> a multimodal model that integrates facial images, demographic information, and clinical phenotypes such as Human Phenotype Ontology (HPO) terms.<sup>47</sup> GestaltMML is a Transformer-based multimodal ML model that combines the ViLT **Figure 1. Overview of the MINT framework for transferring multimodal knowledge to large language models**

![](images/page_3_image_2.jpg)

The framework consists of several pipelines. (1) Upstream pipeline: a multimodal classifier integrates test and image modality input data to generate top-k most-likely and bottom-q leastlikely predictions, which are organized into chosen (preferred) and rejected (non-preferred) responses in natural language to form a preference dataset. (2) Downstream pipeline—SFT: standard supervised fine-tuning (SFT) of base language or visionlanguage. (3) Downstream pipeline—MINT with DPO: direct preference optimization (DPO) approach that uses a frozen reference model (initialized from SFT) and a trainable policy model, optimizing with KL-divergence and maximumlikelihood objectives. (4) Downstream pipeline— MINT with ORPO (default): our proposed unified framework combining negative log likelihood and odds ratio loss in a single step, directly optimizing the relative probabilities between chosen and rejected responses without requiring a separate reference model.

(Vision-and-Language Transformer<sup>51</sup>) with the GestaltMatcher Database (GMDB).<sup>50,52</sup> Unlike earlier multimodal models<sup>50</sup> that use distinct image and text models with simple fusion, GestaltMML employs a unified Transformer encoder<sup>2</sup> to model interactions between facial images and structured clinical texts. For the second task, PanNuke is a cell-nuclei instance segmentation and classification dataset with exhaustive nuclei labels across 19 different tissue types. The dataset consists of 481 visual fields sampled from more than 20,000 whole-slide images at different magnifications, with a total of 205,343 labeled nuclei, each with an instance segmentation mask. PLIP, built upon the widely recognized Contrastive Language-Image Pretraining (CLIP) model,<sup>53</sup> is the first vision-and-language foundation model designed for pathology

AI. Our goal here is not nuclei segmentation but predicting the tissue type (such as ‘‘bile duct’’ and ‘‘colon’’) from cell nucleus images.

We assessed MINT’s performance by comparing it against the foundation LLM and other approaches, including SFT, RAG, and DPO, on four key evaluation metrics: hallucination-free accuracy (HFA), top-N (N = 5 or 10) accuracy, top-1 accuracy, and coverage-avoidance ratio (CAR). HFA measures the rate at which a language model does not produce hallucinations, with 100% indicating no hallucinations at all. For ‘‘hallucination,’’ we mean the model either does not follow the instruction at all or produces fabricated labels. The CAR measures the model’s capability to distinguish a list of preferred responses over the least-likely responses. Note that RAG is implemented and evaluated for the text-based rare-disease prediction task only in our study.

Table 1. Summary of datasets, upstream multimodal ML model, and downstream LLM for the two biomedical tasks evaluated in this study

| Component | Rare-disease prediction | Tissue-type classification |
| --- | --- | --- |
| Task | rare-disease prediction | tissue-type classification |
| Dataset | GestaltMatcher Database | PanNuke database |
| Images | frontal facial image | nucleus image |
| Texts | age, sex, ethnicity, HPO terms | tissue type |
| Upstream multimodal ML model | GestaltMML | Pathology Language and Image Pretraining (PLIP) |
| Downstream LLM | Llama 3.2-3B-Instruct | Llama 3.2-Vision-11B-Instruct |
| No. of training samples | 6,522 | 5,436 |
| No. of testing samples | 386 | 2,330 |
| No. of labels (categories) | 528 | 19 |

## MINT enhances rare-disease prediction accuracy by LLM

We first evaluated MINT on a rare-disease prediction task using text-based clinical phenotypes. In this task, the downstream LLM is given a short clinical summary (a few hundred words) that includes demographic information such as the patient’s age, gender, and ethnicity, along with observed phenotype features. For instance, a typical input might describe a 1-year-old female patient of Caucasian descent presenting with developmental delay, overgrowth, scoliosis, and cardiovascular abnormalities. Based on this input, the model generates a ranked list of ten possible rare diseases that best match the provided features. The output is structured in a consistent format, with each entry containing the full disease name and, when applicable, a commonly used abbreviation. Examples of generated predictions include conditions such as ‘‘Phelan-McDermid syndrome (PHMDS)’’ and ‘‘Williams-Beuren syndrome (WBS).’’ This structured response helps clinicians to quickly interpret model outputs and assess diagnostic relevance.

To benchmark prediction performance, we compared MINT against the base model without any domain knowledge enhancement, as well as several existing model enhancement techniques, including RAG, SFT, and SFT followed by DPO, which we refer to as DPO hereafter for simplicity. To further validate MINT’s capabilities against domain-specific baselines, we additionally included a comparison with MedGemma-1.5-4B-it,<sup>54</sup> a specialized medical LLM. Figure 2 presents the evaluation results of our best-performing configuration, using the Llama 3.2-3B-Instruct enhanced with MINT under a balanced preference setting (accepted-over-rejection [AoR] ratio = 1.0), i.e., 10 accepted vs. 10 rejected responses. The AoR ratio is defined as the ratio of accepted to rejected responses when building the preference-learning datasets (see the methods section for details). For this evaluation, we utilized a dataset of 6,522 training samples and 386 testing samples compiled from the GMDB. The choice of how many responses to accept and reject was determined through considerations of the total number of disease labels (∼528). Figure 2 summarizes diagnostic accuracy, robustness under different preference ratios, and general language understanding capability.

We compared various enhancement strategies applied to the base Llama 3.2-3B-Instruct model, using our four key metrics: HFA, top-10 accuracy, top-1 accuracy, and CAR (Figure 2A). Our proposed method, MINT, consistently achieves the best performance across all metrics. Notably, MINT raises top-10 accuracy from 5.19% (base model) to 52.99%, outperforming other methods such as RAG (6.52%), SFT (37.53%), and DPO (38.49%). Furthermore, as shown in Table S7, MINT significantly surpasses the specialized model MedGemma-1.5-4B-it (32.45%), demonstrating that preference alignment can yield superior diagnostic performance compared with domain-specific pretraining, even with fewer parameters (3B vs. 4B). The CAR metric further highlights MINT’s strength. CAR is a harmonic mean between top-k coverage and bottom-q avoidance, assessing whether the model can prioritize likely diseases while avoiding implausible ones. On this metric, MINT achieves a CAR of 0.2877, significantly higher than both SFT (0.1665) and DPO (0.2808). This indicates that MINT not only improves recall of true conditions in the top ranks but also minimizes the inclusion of clinically irrelevant diseases, thereby improving reliability for real-world diagnostic support.

We also examined the robustness of MINT under varying AoR ratios, which reflect the balance between accepted and rejected samples in the preference optimization phase (Figure 2B). We observed that performance improved as the AoR approaches a balanced ratio (10 accepted vs. 10 rejected). This trend suggests that a well-balanced preference dataset provides clearer and more stable gradient signals for learning disease ranking, while overly imbalanced settings such as too many rejected candidates may dilute the optimization signal and reduce learning efficiency. These results offer practical guidance for designing preference-based supervision strategies in downstream medical applications.

To address the possibility that MINT-enhanced models may lose the general language-understanding capabilities, we evaluated it on the H6 benchmark, a comprehensive evaluation suite comprising six widely used datasets: MMLU,<sup>55</sup> TruthfulQA,<sup>56</sup> HellaSwag,<sup>57</sup> Winogrande, ARC,<sup>58</sup> and GSM8K.<sup>59</sup> In total, the H6 benchmark contains approximately 113,000 diverse samples that test various aspects of language understanding and reasoning through multiple-choice questions. The results demonstrated that MINT does not compromise the base model’s generalization ability. Performance is maintained or modestly (A) Comparison of model performance across four evaluation metrics: hallucination-free accuracy (HFA), top-10 accuracy, top-1 accuracy, and coverageavoidance ratio (CAR) for five approaches: base model, RAG, SFT, MINT with DPO, and MINT with ORPO (colored from light to dark, respectively).

![](images/page_5_chart_2.jpg)

![](images/page_5_chart_3.jpg)

C

![](images/page_5_chart_5.jpg)

Figure 2. Performance evaluation of rare-disease prediction techniques using the Llama 3.2-3B-Instruct model

(B) Effect of varying acceptance-over-rejection (AoR) ratios on MINT performance, showing optimal performance at balanced ratio (AoR = 1).

(C) Radar chart comparing performance on six language-understanding benchmarks, demonstrating preserved general capabilities across all finetuning techniques.

changed across all benchmarks, suggesting that MINT’s improvements in rare-disease prediction are not at the expense of broad language or reasoning skills. This balance is especially important for models expected to operate in open-domain or multitask settings.

To validate the generality of MINT across model sizes and architectures, we report full results in Table S2, which includes experiments on Llama 3.2-1B, -3B, and -8B; Gemma 2-2B and -9B; and Llama 3.1-8B, -70B, and -405B. Due to computational constraints, only inference is performed on the largest models (70B and 405B). Across all scales and families, MINT consistently improved both the top-10 and top-1 accuracy. For example, on Llama 3.2-1B-Instruct, top-10 accuracy increases from 4.24% to 34.28%, yet on Gemma-2-9B, top-10 accuracy improves from 12.37% to 33.80%. Similarly, we observed a large increase of CAR values under different MINT model sizes and architectures, outperforming all the corresponding baselines. These gains are consistently accompanied by near-perfect HFA values, often exceeding 99%, indicating that MINT substantially enhances accuracy while maintaining high factual consistency and avoiding hallucinated outputs. This is to be expected, since the upstream model GestaltMML is an encoder model that puts strong constraints on the prediction to ∼520 disease labels.

## Additional validation and case study for rare-disease prediction

Our results presented in the previous subsection are performed by splitting the original GMDB datasets into training and testing subsets. We recognize that cross-validation can be susceptible to overfitting, especially if the data used for validation is not representative of the true distribution of data the model will encounter in real-world scenarios. Indeed, the clinical phenotypes from the GMDB often comprise a few phenotype terms in the form of HPO rather than natural texts that are written by human experts. To assess the robustness and generalizability of MINT in real-world clinical contexts, we conducted external validation using Phenopacket-derived clinical notes.<sup>60</sup> This dataset consists of 5,980 high-quality synthesized clinical notes that simulate realistic clinical narratives by converting standardized phenotype profiles (‘‘phenopackets’’) into natural language. This introduces the linguistic variability and contextual noise commonly observed in clinical practice. We divided this dataset into two subsets: one containing set of diseases that overlap with the GMDB training set (1,638 samples with 72 overlapping diseases) and another that are non-overlapping (disjoint) from the training set (4,342 samples with 396 disjoint diseases). This division allows us to assess both in-distribution performance and zero-shot generalization to unseen disease classes.

As shown in Table 2, MINT demonstrated strong performance across both subsets. For the overlapping disease subset, MINT substantially outperformed all baselines, achieving 66.91% top-10 accuracy and 47.56% top-1 accuracy, compared with the base model’s 5.13% and 3.42%, respectively. The performance gap was particularly notable compared with other enhancement techniques: DPO (60.99% top-10 and 26.56% top-1), SFT (46.40% top-10 and 14.65% top-1), and RAG (30.11% top-10 and 26.45% top-1).

For the more challenging disjoint disease subset, which evaluates zero-shot generalization to completely unseen disease classes, performance decreased across all methods as expected. MINT achieved 10.48% top-10 accuracy and 7.00% top-1 accuracy. Interestingly, in this zero-shot scenario, RAG showed competitive performance with 24.17% top-10 accuracy and 13.80% top-1 accuracy, highlighting the complementary strengths of retrieval-based approaches when dealing with pre-viously unseen diseases. This suggests that combining MINT with retrieval mechanisms could yield further improvements for zero-shot prediction scenarios. All methods maintained nearperfect HFA rates above 99%, indicating strong factual consistency across approaches.

Table 2. Evaluation of Llama 3.2-3B-Instruct variants on phenopacket-derived clinical notes

<table><tr><td colspan="3">Model</td><td colspan="3">Top-10</td></tr><tr><td>Data configuration</td><td>N</td><td>(Llama 3.2-3B-Instruct)</td><td>HFA (%)</td><td>accuracy (%)</td><td>Top-1 accuracy (%)</td></tr><tr><td>Overlapping diseases</td><td>1,638</td><td>base</td><td>99.94</td><td>5.13</td><td>3.42</td></tr><tr><td>Overlapping diseases</td><td>1,638</td><td>RAG</td><td>100.00</td><td>30.11</td><td>26.45</td></tr><tr><td>Overlapping diseases</td><td>1,638</td><td>SFT</td><td>99.94</td><td>46.40</td><td>14.65</td></tr><tr><td>Overlapping diseases</td><td>1,638</td><td>DPO</td><td>99.94</td><td>60.99</td><td>26.56</td></tr><tr><td>Overlapping diseases</td><td>1,638</td><td>MINT</td><td>99.89</td><td>66.91</td><td>47.56</td></tr><tr><td>Disjoint diseases</td><td>4,342</td><td>base</td><td>99.99</td><td>20.00</td><td>11.29</td></tr><tr><td>Disjoint diseases</td><td>4,342</td><td>RAG</td><td>100.00</td><td>24.17</td><td>13.80</td></tr><tr><td>Disjoint diseases</td><td>4,342</td><td>SFT</td><td>100.00</td><td>9.16</td><td>8.46</td></tr><tr><td>Disjoint diseases</td><td>4,342</td><td>DPO</td><td>99.99</td><td>9.48</td><td>7.71</td></tr><tr><td>Disjoint diseases</td><td>4,342</td><td>MINT</td><td>99.90</td><td>10.48</td><td>7.00</td></tr><tr><td>Combined dataset</td><td>5,980</td><td>base</td><td>99.98</td><td>15.58</td><td>8.98</td></tr><tr><td>Combined dataset</td><td>5,980</td><td>RAG</td><td>100.00</td><td>25.96</td><td>17.62</td></tr><tr><td>Combined dataset</td><td>5,980</td><td>SFT</td><td>99.98</td><td>20.25</td><td>10.18</td></tr><tr><td>Combined dataset</td><td>5,980</td><td>DPO</td><td>99.98</td><td>24.24</td><td>13.47</td></tr><tr><td>Combined dataset</td><td>5,980</td><td>MINT</td><td>99.90</td><td>27.05</td><td>20.23</td></tr></table>

Results are reported for three data configurations: overlapping diseases (N = 1,638; 72 diseases shared with training data), disjoint diseases (N = 4,342; 396 diseases unseen in training data), and the combined dataset (N = 5,980). HFA, hallucination-free accuracy. Bold values indicate the best performance for each metric within each data configuration. MINT refers to our default implementation of the MINT framework using ORPO.

These extensive validation experiments demonstrated that MINT improved rare-disease prediction across diverse text sources when diseases overlap with the training distribution. For zero-shot scenarios with previously unseen diseases, retrieval augmented approaches offer complementary strengths, suggesting that combining preference optimization with retrieval mechanisms could be particularly effective for comprehensive rare-disease prediction systems.

To better understand the performance drop on the disjoint split, we analyzed the disease-label coverage in the constructed preference dataset (Table S5). Among the 396 unique disjoint ground-truth diseases, 377 (95.2%) never appear in either the preferred (chosen) or unfavored (rejected) candidate lists produced in our upstream preference construction, and only 19 (4.8%) appear in both lists. This indicated that, for fully disjoint diseases, preference-based alignment provided little direct supervision signal for the target labels and primarily reinforces the model toward the disease space covered by the preference candidates. As a result, preference optimization (and SFT) can underperform compared with the base model on fully unseen disease categories, while retrieval-based methods (RAG) remain more robust by injecting disease-specific descriptions at inference time, suggesting that preference alignment and retrieval are complementary for real-world rare-disease prediction. These results suggested that MINT is not intended as a stand-alone -solution for open-world diagnosis under fully unseen disease categories; instead, it is best viewed as complementary to retrieval-based mechanisms in such settings.

## MINT substantially enhances tissue-type classification accuracy by LLM

We further assessed the capability of MINT on a vision-centric biomedical classification task: tissue-type prediction using the PanNuke dataset. The objective is to identify the most likely tissue of origin given a histological image selected from a fixed set of 19 tissue types. This task is cast into a vision-language interface by providing each model with two inputs: (1) an image patch extracted from a nucleus-level H&E-stained slide and (2) a standardized prompt that asks ‘‘based on the morphological features observed in the provided nucleus image, which tissue types could this nucleus originate from?’’ The model is instructed to generate a ranked list of exactly five candidate tissue types. While the prompt follows the format of a typical visual question answering (VQA) task, it is semantically constant across all samples and thus does not provide additional context. As a result, the task relies entirely on visual modality from decision-making, making it a faithful benchmark of visual reasoning capacity.

We summarized the results of applying MINT to the downstream Llama 3.2-11B-Vision-Instruct model and three common enhancement baselines: SFT, DPO, and the base model (Figure 3A). For this evaluation, we utilized 5,436 training images and 2,330 testing images from the PanNuke dataset. Full numerical results with standard deviations across three random seeds (A) Bar chart showing performance metrics across four evaluation criteria: hallucination-free accuracy (%), top-5 accuracy (%), top-1 accuracy (%), and coverage-avoidance ratio (CAR). Four fine-tuning approaches are compared: base model, SFT, MINT with DPO, and MINT with ORPO (colored from light to dark, respectively).

![](images/page_7_chart_2.jpg)

B

![](images/page_7_chart_4.jpg)

Figure 3. Performance on tissue-type classification using different fine-tuning techniques on the Llama 3.2-Vision-11B-Instruct foundation model

(B) Radar chart comparing performance across multiple general vision-language capabilities for different fine-tuning techniques.

are provided in Table S3. The base vision-language model achieved moderate baseline performance, with a top-5 accuracy of 32.21% and top-1 accuracy of 16.96%, likely reflecting pre-existing visual understanding from its large-scale pretraining. Upon applying MINT, we observed a substantial performance gain whereby top-5 accuracy rises to 57.58% and top-1 accuracy improves to 28.41%, representing a near doubling of accuracy compared with the base model. In addition to accuracy gains, MINT achieved the highest CAR of 0.5203, slightly surpassing the best baseline (DPO, 0.5196) and substantially exceeding the base model (0.2965). The CAR is computed using 5 accepted responses and 5 rejected responses due to the small label set (19 classes), reflecting the model’s ability to both include surface-relevant tissue types in the top predictions and avoid implausible categories in the bottom ranks.

Other techniques, including SFT and DPO, showed moderate gains. For example, both SFT and DPO improve top-5 accuracy to 41.16%, yet fall short of MINT across all key metrics. These results reinforce MINT’s strength in enhancing multimodal models across both text-based and image-based biomedical tasks. Of note, due to the small size of the label space, we did not explore varying AoR ratios in this task and instead fixed the preference optimization setting to a balanced 5 accepted vs. 5 rejected labels.

To examine whether MINT and other fine-tuning strategies compromise the general capabilities of vision-language models, we further evaluated their performance on SEED-Bench,<sup>61</sup> a large-scale benchmark consisting of 19,000 multiple-choice questions with high-quality human annotations. SEED-Bench spans ten core evaluation dimensions, including instance interaction, instance identity, instance attributes, instance location, instance counting, scene understanding, spatial relation, text understanding, and visual reasoning. As shown in Figure 3B, the performance of all fine-tuned models—MINT, SFT, and DPO— closely aligns with that of the base model across all axes. These findings indicate that none of the fine-tuning approaches, including MINT, degrade the general-purpose visual-language reasoning ability of the foundation model, while MINT simultaneously delivers substantial performance improvements on the domain-specific task of tissue-type classification.

## Case studies: MINT resolves ambiguity in challenging scenarios

We first present a detailed case study demonstrating MINT’s effectiveness in distinguishing between colon<sup>62</sup> and bile duct<sup>63–65</sup> tissue images (Figure 4), which represent a particularly challenging discrimination task due to their histological similarities. Both tissues exhibit comparable epithelial structures and are functionally related within the digestive system.<sup>66,67</sup> Colon epithelium consists of columnar cells with microvilli that enhance nutrient absorption and water reabsorption, while bile ducts are lined by cholangiocytes with similar microvilli that aid bile modification and transport.<sup>68,69</sup> As shown in Figure 4, the SFT baseline showed considerable confusion, frequently ranking the incorrect tissue higher than the ground truth (e.g., assigning an average rank of 2.00 to the confuser class ‘‘colon’’ when the ground truth was ‘‘bile duct’’). In contrast, MINT consistently assigned rank 1 to the correct tissue type across test samples while pushing the visually similar confuser class to substantially lower ranks (average rank 5.75 for colon confusers). This discriminative capability is further detailed in Figure S1B, which illustrates a specific instance where MINT suppressed the bile duct prediction for a colon sample. By explicitly incorporating both chosen (positive) and rejected (negative) tissue types during training, MINT learns subtle morphological features that differentiate visually similar tissues, whereas SFT learns solely from positive samples without explicitly accounting for confusers.

We next extended our case study to the text domain to examine how MINT handles phenotypic ambiguity in rare-disease prediction. Specifically, we focused on the distinction between Cornelia de Lange syndrome (CdLS)<sup>70</sup> and phenotypically similar conditions such as hypertrichosis.<sup>71</sup> This comparison represents a particularly challenging diagnostic task for textonly models<sup>60</sup> due to the significant overlap in generic systemic phenotypes. Both conditions frequently present with hirsutism (excessive hair growth), hypertrichosis of the eyebrow, and varying degrees of developmental delay.<sup>72</sup> However, CdLS is distinctively characterized by a specific facial gestalt, which are the features often referred to as ‘‘classic’’ or pathognomonic, including synophrys (joined eyebrows), long philtrum, thin upper vermilion, and anteverted nares.36,52

![](images/page_8_image_2.jpg)

Figure 4. Comparative analysis of tissuetype classification performance between base model, SFT, and MINT for similar-looking bile duct and colon tissues The figure demonstrates how MINT improves discrimination between histologically similar tissues by leveraging both positive and negative training examples. The top panel shows bile duct tissue classification: a representative training sample with corresponding chosen and rejected tissue types (left), and four testing samples with their respective ranks assigned by Base, SFT, and MINT (right). The bottom panel shows the same analysis for colon tissue classification. Green values represent ranking for the ground-truth tissue class, while red values indicate rankings for the visually similar confused class. Lower values represent higher confidence (rank 1 is the highest). Average ranks across all test samples are shown in both panels. Average ranks across all test samples are shown at the bottom of each panel. ‘‘MINT’’ refers to our default implementation of the MINT framework using ORPO.

To illustrate MINT’s superior discriminative capability, we selected representative test samples describing patients with CdLS who presented with a mix of generic symptoms (e.g., ‘‘intellectual disability’’ and ‘‘hirsutism’’) and specific facial features (‘‘synophrys’’). As illustrated in Figure S1A, the SFT baseline was misled by the high frequency of generic terms. It consistently prioritized hypertrichosis (rank 1), likely because the token ‘‘hirsutism’’ in the input strongly correlates with the disease label ‘‘hypertrichosis’’ in general medical corpora, overpowering the more specific but less frequent facial descriptors.<sup>73</sup> Consequently, SFT assigned the correct diagnosis (CdLS) to a lower rank (rank 2), failing to resolve the ambiguity.

In contrast, MINT successfully resolved this phenotypic conflict. It correctly identified CdLS as rank 1 and suppressed the confuser class hypertrichosis. This improvement stems directly from the knowledge transfer via preference optimization. The upstream multimodal model (GestaltMML<sup>36</sup>), having been trained on facial images where the ‘‘CdLS gestalt’’ is visually distinct from simple hypertrichosis,<sup>52,74</sup> generated preference pairs that explicitly ‘‘rejected’’ hypertrichosis for patients with these specific facial features. MINT effectively learned to assign higher attention weights to discriminative facial terms like ‘‘synophrys’’ and ‘‘long philtrum’ over generic terms like ‘‘hirsutism.’’ By mimicking the visual reasoning of the upstream expert, MINT enables the LLM to reject plausible but incorrect ‘‘confuser’’ diseases that would otherwise mislead a standard text-based model.

## Sensitivity analysis: Impact of preference dataset size across tasks

To evaluate the data efficiency of the MINT framework and determine the volume of multimodal knowledge required for effective alignment, we performed a sensitivity analysis on both biomedical tasks. While keeping the upstream multimodal models fixed, we trained the downstream models using random subsets of the preference pairs, ranging from 20% to 100% of the total training data.

As shown in Table S6, we observed a consistent scaling trend across both text-only and vision-language tasks. For rare-disease prediction, downstream performance improved significantly with data volume. With only 20% of the data (∼1,304 samples), the model achieved 19.32% top-10 accuracy, outperforming the base model (5.19%). Notably, at 40% data usage, MINT reached 34.60% top-10 accuracy, approaching the performance of standard SFT trained on the full dataset (37.53%).

Similarly, for tissue-type classification, MINT demonstrated strong efficiency. Training with just 20% of the preference data (∼1,087 samples) improved top-5 accuracy to 38.45% (compared with the base model’s 32.21%). The performance steadily increased to 57.58% with the full dataset. These results indicate that the contrastive signals provided by the preference optimization are highly efficient at transferring domain knowledge across modalities. While MINT yields substantial gains with limited data, utilizing the full breadth of the preference dataset remains essential for maximizing predictive accuracy in complex, high-dimensional biomedical tasks.

## METHODS

## Evaluation metric

In this paper, we assess the capabilities of LLMs on rare genetic disease prediction using text description of clinical phenotypes across three main outcomes: HFA, i.e., whether the LLM can produce a meaningful response to a query, specifically a list of real disease names; top-N, i.e., if HFA is successful, whether the LLM’s response of N choices includes the correct disease prediction (true disease name); and top-1, i.e., if HFA is successful, whether the LLM can accurately select the correct disease prediction. These tasks follow a logical progression: outcomes top-N and top-1 are only applicable if HFA is achieved, meaning that if HFA fails, top-N and top-1 will also fail. For rare-disease prediction, we chose N = 10, while for tissue-type classification, we chose N = 5.

Motivated by the preference optimization framework (DPO and ORPO), we also evaluate the model’s ability to prioritize likely diseases in the top-k preferred responses while avoiding bottom-q unlikely responses. Let $R _ { i }$ denote the ith response by LLM, consisting of a list of rare-disease names. Let $T _ { k , j }$ denote the top-k disease names (k labels with highest probabilities) pre-dicted by upstream multimodal ML model. If the true label is not at the first position, then we will swap the true label with the one at the first position. Let $B _ { q , i }$ denote the bottom-q disease names predicted by the upstream multimodal ML model. Similarly, it consists of diseases with q lowest probabilities among all the diseases.

Next, we define the top-k coverage rate and bottom-q avoidance rate, denoted $C _ { k , j }$ and $A _ { q , h }$ respectively, by

$$
C _ { k , i } = \frac { \left| T _ { k , i } \cap R _ { i } \right| } { \left| R _ { i } \right| } \quad \mathrm { a n d } \quad A _ { q , i } = 1 - \frac { \left| R _ { i } \cap B _ { q , i } \right| } { \left| R _ { i } \right| } ,
$$

respectively. Finally, we define the overall CAR to be the weighted harmonic mean between top-k coverage rate and bottom-q avoidance rate. Mathematically, for $\lambda \geq 0$

$$
C A R _ { ( k , q , \lambda ) } = \frac { 1 } { N } \sum _ { j = 1 } ^ { N } \frac { ( 1 + \lambda ) C _ { k , j } \cdot A _ { q , j } } { \lambda C _ { k , j } + A _ { q , j } } .
$$

The weighting parameter λ can be adjusted further to balance the importance between top-k coverage and bottom-q avoidance rate. Note that when $\lambda = 1 ,$ both $C _ { k , j }$ and $A _ { q , i }$ are equally weighted, and CAR is just the naive harmonic mean. When $k \leq$ q, we can set $\lambda > 1$ to give $C _ { k , j }$ more weight. Likewise, when $k > q ,$ we can set λ < 1 to give $A _ { q , i }$ more weight. We also denote k/q by AoR ratio.

Finally, we benchmark all the add-on techniques using six widely recognized datasets, including ARC (abstract science reasoning),<sup>58</sup> HellaSwag (commonsense inference),<sup>57</sup> MMLU (massive multitask language understanding),<sup>55</sup> TruthfulQA (detecting false information),<sup>56</sup> Winogrande (context-based inference),75 and GSM8K (mathematical reasoning).<sup>59</sup> ARC (AI2 reasoning challenge) assesses scientific reasoning with gradeschool science questions. HellaSwag tests commonsense inference through narrative continuation tasks. MMLU evaluates multitask knowledge and reasoning across 57 diverse subjects. TruthfulQA measures the model’s ability to avoid reproducing falsehoods. Winogrande focuses on commonsense reasoning with ambiguous pronoun resolution tasks. GSM8K asks the model with multistep grade-school math problems. All evaluations use a 5-shot setting to ensure consistency and rigor, which verifies that the techniques retain the original language understanding and reasoning capabilities of the base model after fine-tuning. This evaluation aims to determine whether the add-on technique retains the original language and reasoning capabilities of the base model.

## Automated evaluation program

Given the extensive number of experiments involved, we develop an automated evaluation framework, LLM-Eval, to systematically and rigorously assess the responses generated by LLMs. The evaluation process comprises multiple steps to ensure the plausibility, relevance, and ranking quality of the model’s diagnoses. It begins with HFA, which checks whether the model generates plausible disease names by filtering out extreme hallucinations, such as nonsensical phrases or invalid outputs. Once HFA is passed, top-N evaluates whether the ground-truth disease is included in the ranked list of N possible diseases generated by the model, while top-1 checks whether the top-ranked disease matches the ground truth. Additionally, we compute the CAR to measure whether the model prioritizes the top-k diseases and avoids the bottom-q diseases recommended by the upstream multimodal ML model.

To account for variations in phrasing or formatting that retain the same semantic meaning, we employ the SequenceMatcher algorithm.<sup>76</sup> This technique calculates a similarity ratio between two strings, effectively identifying matches even when textual representations differ slightly. For instance, it can align abbreviations with full names (e.g., ‘‘CdLS’’ and ‘‘Cornelia de Lange syndrome’’) or account for other minor variations in disease name representation (e.g., ‘‘Simpson-Golabi-Behmel syndrome, type 1’’ and ‘‘type 1 Simpson-Golabi-Behmel syndrome’’.

We set the similarity threshold to 0.6 for HFA to allow greater flexibility, as this stage focuses on detecting plausible outputs rather than assessing strict correctness. This step ensures minimization of false negatives during the plausibility check. Conversely, stricter thresholds of 0.8 are applied for top-10, top-1, and CAR, as these later stages require higher precision to avoid false positives and ensure accurate ranking and matching. This balance between flexibility and stringency ensures a robust evaluation framework.

## Data sources

For rare-disease prediction, we primarily utilize the GMDB (v.1.0.9),<sup>50,52</sup> a multimodal medical resource containing frontal facial images of patients along with corresponding textual metadata, including demographic information and clinical HPO terms. This database is accessible to researchers in the medical field but requires an application process to obtain access to the data.

For external validation, we employ two independent data sources beyond the primary GMDB, the Phenopacket-derived clinical notes.<sup>60</sup> This dataset comprises 5,980 high-quality synthesized clinical notes created by converting standardized phenotype profiles (called ‘‘phenopackets’’) into natural language narratives. These notes simulate realistic clinical documentation by transforming structured phenotypic data into flowing text with the linguistic variability commonly observed in medical records. We divide this dataset into two subsets: one containing set of diseases that overlap with our GMDB training set (1,638 samples representing 72 diseases) and another with diseases that are completely disjoint from our training set (4,342 samples representing 396 diseases).

For tissue-type classification, we employ the PanNuke database, a comprehensive pan-cancer dataset designed for nuclei instance segmentation and classification. This dataset encompasses 19 distinct tissue types, annotated through a semi-automated process and rigorously quality checked by clinical pathologists. As a result, it offers a dataset whose characteristics closely mirror those encountered in clinical settings, with minimal selection bias.

## SFT of LLMs

## SFT data construction

Although this is a multimodality dataset, for the purpose of finetuning LLMs, we only use the texts component of GMDB. We work with the samples that have non-null present features or, equivalently, at least one HPO ID in the ‘‘present features’’ column of the metadata. In this case, we will carry out the following two steps. (1) We transform the HPO ID(s) into real-text data via the standard HPO dictionary and then concatenate them with a comma (‘‘,’’) in between. For instance, the ‘‘HP:0000486; HP:0001263; HP:0010864’’ will become ‘‘Strabismus, Global developmental delay, Intellectual disability, severe.’’ (2) We add patients’ demographic information in the front. The image metadata of the GMDB contains patients’ sex, age, and ethnicity information, which will be combined for LLM fine-tuning. For tissue-type classification, we format our fine-tuning data in the simple VQA format. Table S4 contains the sample SFT data used for both rare-disease prediction and tissue-type classification.

## LoRA fine-tuning of LLMs

For fine-tuning, we utilize a single node with 4 NVIDIA A100 GPUs (40 GB) and employ low-rank adaptation (LoRA)<sup>77</sup> to reduce memory overhead. Our LoRA configuration is set with 16-bit precision, and the parameters are tailored to model size: for Llama 3.1-8B-Instruct and Gemma-2-9B-Instruct, we set the rank to 128 and scaling factor (LoRA alpha) to 64; for Llama 3.2-1B-Instruct, Llama 3.2-3B-Instruct, and Gemma-2-2B-Instruct, we increase the rank to 256 and scaling factor to 128. A consistent LoRA dropout rate of 0.05 is set across all models to mitigate overfitting. For tissue-type classification tasks, we set the rank to 128 and scaling factor to 64 for the Llama3.2-Vision-11B-Instruct model.

## Inference via RAG

RAG combines retrieval systems with LLMs to enhance the relevance and contextual accuracy of generated text, making it particularly well suited for domain-specific tasks such as disease prediction. In this work, we utilize LlamaIndex<sup>78</sup> to construct our RAG database, as it offers a flexible interface for connecting both structured and unstructured medical knowledge sources to LLMs, enabling efficient and accurate retrieval. The database is built from two key biomedical resources: Online Mendelian Inheritance in Man (OMIM)<sup>79</sup> and HPO.<sup>80</sup> To improve retrieval pre-cision, we preprocess these datasets by systematically mapping HPO and OMIM terms to their corresponding disease names, ensuring that phenotypic and disease-related terminology is accurately aligned.

To further enhance the embedding representations for diseases and phenotypes, we adopt NeuML/pubmedbert-baseembeddings,<sup>81</sup> a biomedical sentence transformer specifically trained on large-scale biomedical literature. This model captures the complex relationships and semantics of medical terms, allowing our system to understand the nuances of disease and phenotype descriptions more effectively. Together, these components enable our RAG pipeline to retrieve domain-specific, high-quality information, which is then used by the LLM to generate accurate and contextually appropriate outputs tailored to the disease prediction scenario.

## Preference optimization frameworks Overview

MINT is a framework for aligning LLMs with multimodal biomedical expertise through preference optimization. In this study, we explore two implementations of the MINT framework: MINT with DPO and MINT with ORPO. While traditional RLHF approaches like PPO<sup>82–84</sup> require reward model training, extensive hyperparameter tuning, and complex sampling procedures, DPO offers a more direct approach to preference alignment. The process begins with a base model, followed by SFT to align the model’s responses with specific requirements. The final step introduces a direct optimization objective that leverages the SFT model as a reference point to optimize the preference alignment between chosen and rejected responses. This approach enhances the model’s domain-specific skills by learning from a dataset of human preferences without the complexity of reward modeling and policy optimization typically associated with RLHF methods.

ORPO, on the other hand, integrates preference alignment directly into the SFT phase in a single step. Its objective function leverages the odds ratio, offering a stable and effective approach to distinguish between preferred and non-preferred responses. This method can be applied effectively across various model sizes and demonstrates superior performance.

## Preference-learning dataset construction

Due to the substantial time and resources required for manual data labeling, we employ the previously developed GestaltMML and PLIP models to build a dataset based on preference learning.

In each instance within the GMDB or PanNuke database, GestaltMML or PLIP produces a ranked list of potential labels (either disease names or tissue types). From this list, the top k labels (for example, $k   =   5 , 1 0 )$ are identified as preferred (‘‘chosen’’) outputs, indicative of probable diagnoses, while the bottom q labels (for example, $q = 1 0 , 5 0 )$ are classified as non-preferred (‘‘rejected’’) outputs, suggesting fewer probable diagnoses. Generally, q is set larger than k to reflect that potential diagnoses are fewer than improbable ones. If the most probable prediction (top-1 prediction) from GestaltMML or PLIP does not align with the actual prediction, it is substituted with the true prediction to ensure its presence at the top of the ‘‘chosen’’ outputs. Thus, each case is structured into a pair of prompts: the input data sample is followed by the ‘‘chosen’’ and ‘‘rejected’’ labels, with the accurate prediction consistently presented first in the list. A sample preference-learning dataset is presented in Table S4.

## Prompting strategies for inference

To optimize MINT for rare-disease prediction and tissue-type classification, we implement a dual-phase prompt strategy to prevent model collapse and catastrophic forgetting. This approach allows the model to strengthen diagnostic accuracy while ensuring outputs that are clear and clinically useful.

During the inference stage, we introduce a more detailed prompt format to ensure the model’s outputs are presented in a consistent and structured way, making them easier to interpret for clinicians and data analysts. This phase’s prompt requires a numbered list of diseases, with precise formatting guidelines that are easy to follow and interpret. The concrete prompts for inference are presented in Table S4.

The added structure in the inference prompt help MINT produce outputs that are not only diagnostically accurate but also neatly formatted and suitable for clinical review. By implementing this dual-phase prompt strategy, we ensure that MINT could generate flexible and insightful responses during training while providing reliable, structured outputs in inference, which is key for supporting human interpretation in clinical workflows.

## DPO

DPO is a preference-based learning framework built upon an SFT model that is designed to align model predictions with task-specific preferences. DPO builds directly on the SFT model by leveraging preference signals to prioritize chosen diagnoses $y _ { \omega }$ over rejected diagnoses $y _ { l } ,$ ensuring the model aligns its outputs to reflect user-defined preferences. To achieve this, DPO compares the output probabilities of the trainable actor model $P _ { \theta } ( \cdot )$ with those of a frozen reference model $P _ { \mathsf { r e f } } ( \cdot )$ , which is a static copy of the SFT model. The reference model ensures that the preference-aligned actor model does not deviate too far from the base SFT model, thus preventing issues such as hallucinations or overly biased outputs. The DPO objective function is expressed as follows:

$\begin{array} { r } { \mathsf { L } _ { \mathsf { D P O } }   \left( \mathsf { P } _ { \theta } ; \mathsf { P } _ { \mathsf { r e f } } \right)   = } \end{array}$

$$
- \boldsymbol { E } _ { ( x , y _ { \omega } , y _ { l } ) \sim D } \left[ \log \sigma \left( \beta \cdot \log \frac { P _ { \theta } ( y _ { \omega } | x ) } { P _ { \mathrm { r e f } } ( y _ { \omega } | x ) } - \beta \cdot \log \frac { P _ { \theta } ( y _ { l } | x ) } { P _ { \mathrm { r e f } } ( y _ { l } | x ) } \right) \right] .
$$

Here, $P _ { \theta } ( y | x )$ represents the conditional probability of the actor model, $P _ { \mathsf { r e f } } ( y | x )$ represents the frozen reference model, x is the input phenotypic description, and $\beta$ is a scaling factor to control the distance between actor model and reference model. By maximizing the relative log likelihood of chosen response over rejected response while referencing the base SFT model, DPO ensures the effective alignment with preferences without compromising the foundational consistency of the model.

## MINT

Our default implementation, MINT with ORPO, utilizes ORPO. Compared with DPO, ORPO is a framework that combines SFT and preference learning in one stage.

Given a set of paired diagnoses $( y _ { \omega } ,   y _ { l } )$ for each patient case, ORPO minimizes the preference loss $L _ { \mathsf { O R P O } ; }$ which encourages higher scores for chosen diagnoses:

$$
\begin{array} { r } { { \cal L } _ { \sf O R P O }   =   { \cal E } _ { ( x , y _ { \omega } , y _ { l } ) } [ { \cal L } _ { \sf S F T }   +   \beta   \cdot   { \cal L } _ { \sf O R } ] , } \end{array}
$$

where $L _ { \mathsf { S F T } }$ represents the conventional causal language model negative log likelihood (NLL) loss function to maximize the likelihood of generating the reference tokens. $L _ { \mathsf { O R } }$ maximizes the odds ratio between the likelihood of generating the favored response $y _ { \omega }$ over disfavored response $y _ { I } .$ More specifically, the odds of y given x are defined by

$$
{ \mathsf { O d d s } } _ { \theta } ( { \pmb x } ) : = { \frac { P _ { \theta } ( { \pmb x } ) } { 1   -   P _ { \theta } ( { \pmb x } ) } }   .
$$

Following the above, the odds ratio of a chosen response $y _ { \omega }$ over $y _ { l } ,$ denoted by $\mathsf { O R } _ { \theta } ( y _ { \omega } ,   y _ { l } )$ , is defined by

$$
\mathrm { O R } _ { \theta } ( y _ { \omega } , y _ { l } ) : = \frac { \mathrm { O d d s } _ { \theta } ( x ) } { \mathrm { O d d s } _ { \theta } ( x ) } ,
$$

and the $L _ { \mathsf { O R } } = - \log \sigma [ \log \mathsf { O R } _ { \theta } ( y _ { \omega } , y _ { l } ) ]$ . In other words, the log odds ratio was wrapped with the log sigmoid function so that $L _ { \mathsf { O R } }$ could be minimized by increasing the log odds ratio between $y _ { \omega }$ and $y _ { I }$

Finally, in $L _ { \mathsf { O R P O } } ,$ the $L _ { \mathsf { O R } }$ is weighted with $\beta ,$ adapts the pre-trained model to the domain-specific task, and meanwhile enforces separation between chosen and rejected outputs, compelling the model to push disfavored generations further down.

## Why no clipping in DPO/ORPO vs. PPO-style RLHF?

In PPO-style RLHF, a clipping mechanism is commonly used to stabilize policy-gradient updates by constraining the change in the policy ratio between successive iterations. In contrast, DPO/ORPO optimize the model directly from preference pairs using a supervised objective rather than performing on-policy reinforcement learning with sampling-based policy updates. Concretely, DPO introduces a reference model and a temperature parameter that implicitly controls how far the optimized policy deviates from the reference, while ORPO combines token-level likelihood training with odds ratio preference term in a single-stage objective. As a result, DPO/ORPO typically do not require PPO-style ratio clipping for stability. In practice, we still follow standard stabilization practices for neural training such as learning rate warm-up, conservative learning rates, and optional gradient clipping. Moreover, we did not observe training instability attributable to preference optimization in our settings.

## Benchmark experiments

For rare-disease prediction, we perform five methodological comparisons on Llama 3.2-3B-Instruct: (1) direct inference using the base model, (2) base model with RAG support, (3) base model after SFT, (4) DPO, and (5) MINT. Additionally, we also assess another four relatively small open-source models of different sizes: Llama 3.2-1B-Instruct, Llama 3.1-8B-Instruct, Gemma-2-2B-Instruct, and Gemma-2-9B-Instruct. For larger models like Llama 3.1-70B-Instruct and Llama 3.1-405B-Instruct, we limit our evaluation to their direct inference capabilities using the base model, as implementing additional techniques is not feasible due to computational resource constraints faced by the research community. All the results besides those from Llama 3.2-3B-Instruct are presented in Table S1.

Beyond these eight experiments, we also evaluate other LLMs, including the closed-source GPT-4o (access time November 2024) on one-shot learning using chain-of-thought prompts. Sample responses are included in the supplemental information.

For tissue-type classification, we perform four methodological comparisons on Llama 3.2-Vision-11B-Instruct: (1) direct inference using the base model, (2) base model after SFT, (3) DPO, and (4) MINT.

## DISCUSSION

In this study, we introduce MINT, a novel and effective framework for aligning unimodal LLMs with multimodal biomedical data through preference optimization, with ORPO serving as the default backbone mechanism in our implementation. Our comprehensive experiments demonstrate MINT’s effectiveness in two complex biomedical tasks: rare-disease prediction from clinical texts and tissue-type classification from histological images. These results support MINT’s potential as a versatile approach for enhancing domain-specific capabilities of LLMs without compromising their general language and visual understanding.

Despite MINT’s promising results, several important limitations must be acknowledged. First, MINT’s performance diminishes substantially in zero-shot scenarios with completely unseen disease classes, as evidenced by the lower accuracy on disjoint disease subsets in our external validation. Importantly, this degradation is consistent with the limited label exposure in the constructed preference dataset: among the 396 unique disjoint ground-truth diseases, 377 (95.2%) never appear in either the chosen or rejected candidate lists used for preference optimization (Table S5), providing little direct supervision signal for those unseen labels. While this is expected for any fine-tuning approach, it highlights the need for complementary techniques such as RAG when applying MINT in real-world clinical settings where extremely rare, previously unseen diseases may be encountered. Second, the quality of the upstream multi-modal model significantly influences MINT’s effectiveness. MINT inherits both the strengths and the weaknesses of its upstream model. If the upstream model contains biases or errors, these may propagate to MINT-enhanced LLMs. This risk is particularly relevant in medical applications where demographic or geographic biases in training data could lead to disparities in diagnostic accuracy. Third, while MINT significantly improves specific task performance, it still falls short of specialized encoder-based classification models in some scenarios. This gap reflects the fundamental architectural differences between encoder models optimized for classification and decoder models designed for generative tasks. The autoregressive nature of text generation introduces additional complexity compared with direct label selection, which may limit the upper bound of MINT’s performance on classification tasks.

The core innovation of MINT lies in its unified approach to aligning unimodal models with multimodal expertise through preference optimization. Rather than using traditional knowledgetransfer methods that require parallel training of teacher and student models, MINT uses multimodal models as preference data generators to create structured datasets of likely and unlikely predictions. These preference datasets then guide the alignment of downstream LLMs through ORPO, enabling them to benefit from patterns identified in multimodal data while preserving their general capabilities. This approach offers several distinct advantages. First, MINT effectively bridges the modality gap between multimodal ML models and text-only or image-only LLMs. Our rare-disease prediction experiments demonstrate that MINT can align LLMs with patterns from GestaltMML, which utilizes facial images, demographic information, and clinical phenotypes. Although the downstream LLMs consume only text, they still benefit from facial image data indirectly through the preferencelearning dataset, which encapsulates intermodal relationships learned by GestaltMML. Second, MINT demonstrates similarly impressive performance in the tissue-type classification task with preference data from PLIP, helping models prioritize relevant tissue types and avoid implausible ones more effectively than baseline approaches. Third, MINT’s preference optimization approach enables more nuanced learning than traditional supervised fine-tuning by incorporating both positive and negative examples during training, developing a more discriminative understanding of subtle features that differentiate similar conditions, as evidenced in our tissue-type classification case study. Fourth, MINT-enhanced decoder-based LLMs show promising generalization capabilities compared with traditional encoder-only classifiers, particularly in zero-shot scenarios with previously unseen disease classes, demonstrating the decoder architecture’s inherent flexibility and reasoning advantages. Finally, key design choices contribute to MINT’s success: the balanced AoR ratio provides clear contrastive learning signals; the odds ratio loss delivers stable gradients even with limited training data; and the approach preserves general model capabilities while enhancing domain-specific performance, making it particularly valuable for biomedical applications.

Looking forward, the MINT framework opens several promising directions for future research in biomedical AI. First, hybrid approaches combining MINT with retrieval mechanisms could address the zero-shot limitations while preserving MINT’s strong in-distribution performance. Our external validation results on disjoint disease subsets, where RAG outperformed MINT, suggest that such hybrid approaches might be particularly valuable for rare-disease prediction, where unseen presentations are common. Second, extending MINT to additional biomedical tasks beyond disease prediction and tissue-type classification could demonstrate its broader utility. Potential applications include medical image analysis, genomic interpretation, drug discovery, and clinical decision support. Each domain would require domain-specific upstream models but could benefit from MINT’s flexible knowledge-transfer approach. Third, investigating the interpretability<sup>84</sup> of MINT-enhanced models represents an important clinical research direction. While MINT improves predictive performance, understanding the reasoning behind its predictions remains crucial for clinical trust and adoption. Future work could explore techniques for extracting and visualizing the diagnostic patterns learned through preference optimization. For tissue classification specifically, integrating region-of-interest highlighting could help pathologists understand which histological features most influenced the model’s predictions. Finally, prospective clinical evaluations in real-world healthcare settings will be essential to validate MINT’s practical utility. Such studies should assess not only diagnostic accuracy but also impact on clinical decision-making, time to prediction for rare conditions, and overall patient outcomes.

In conclusion, MINT represents an advancement in biomedical AI by bridging the gap between specialized multimodal models and general-purpose LLMs. By leveraging preference optimization to transfer domain-specific knowledge, MINT enhances the capabilities of open-source LLMs in critical biomedical tasks while maintaining their inherent flexibility and reasoning capabilities. The framework’s demonstrated consistent effectiveness across multiple tasks, models, and external validation datasets suggests broad applicability in the biomedical domain. As LLMs continue to evolve as interfaces for healthcare information, approaches like MINT that can effectively integrate specialized domain knowledge while preserving general capabilities will be increasingly valuable for advancing precision medicine and improving patient care.

## RESOURCE AVAILABILITY

## Lead contact

Further information and requests for resources should be directed to and will be fulfilled by the lead contact, Kai Wang ([wangk@chop.edu](mailto:wangk@chop.edu)).

## Materials availability

This study did not generate new unique reagents or other physical materials.

## Data and code availability

The GestaltMatcher Database (GMDB, v.1.0.9) analyzed in this study is publicly available via the GestaltMatcher data portal ([https://db.gestaltmatcher.org](https://db.gestaltmatcher.org/)). All source code, environment specifications, and the complete computational workflow (including SLURM batch scripts) are openly released under the MIT license at [https://github.com/WGLab/MINT-LLM](https://github.com/WGLab/MINT-LLM). These materials have been archived on figshare.<sup>85</sup>

## ACKNOWLEDGMENTS

We thank the GestaltMatcher Database (GMDB), which provides a collection of curated medical photography of genetic syndromes for training the multi-modal model used in the current study. We thank patients and their families for contributing facial photos and phenotype descriptions to enable the establishment of computational models. We thank the IDDRC Biostatistics and Data Science core (HD105354) for consultation on machine learning. This project is supported by NIH grants HG013031 and OD037960, and the CHOP Research Institute.

## AUTHOR CONTRIBUTIONS

Z.W. designed and conducted the majority of the study, performed the main analyses, and wrote the first draft of the manuscript; D.W. contributed to study design, development of the methodology, interpretation of findings, and revision of the manuscript; Q.M.N. and Z.X. contributed to data acquisition, curation, and preprocessing and assisted with manuscript revision; and K.W. conceived the project, supervised all aspects of the study, and critically revised the manuscript. All authors approved the final version of the manuscript.

## DECLARATION OF INTERESTS

The authors declare no competing interests.

**DECLARATION OF GENERATIVE AI AND AI-ASSISTED TECHNOLOGIES IN THE WRITING PROCESS**

The authors used generative LLMs only for proofreading, checking grammar, and correcting typos to improve the readability of the paper.

## SUPPLEMENTAL INFORMATION

Supplemental information can be found online at [https://doi.org/10.1016/j.patter.2026.101544](https://doi.org/10.1016/j.patter.2026.101544).

Received: September 4, 2025 Revised: February 17, 2026 Accepted: March 27, 2026 Published: May 4, 2026

## REFERENCES

1. [Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., and Brew, J. (2019). Transformers: State-of-the-art natural language processing. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing, pp. 38–45](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref1).

2. [Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł., and Polosukhin, I. (2017). Attention is all you need. Adv. Neural Inf. Process. Syst. 30, 6000–6010](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref2).

3. [McKinzie, B., Gan, Z., Fauconnier, J.-P., Dodge, S., Zhang, B., Dufter, P., Shah, D., Du, X., Peng, F., and Belyi, A. (2024). MM1: methods, analysis and insights from multimodal LLM pre-training. In Computer Vision – ECCV 2024 (Springer), pp. 304–323](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref3).

4. [Tirumala, K., Simig, D., Aghajanyan, A., and Morcos, A. (2023). D4: Improving LLM pretraining via document de-duplication and diversification. Adv. Neural Inf. Process. Syst. 36, 53983–53995](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref4).

5. Shi, W., Ajith, A., Xia, M., Huang, Y., Liu, D., Blevins, T., Chen, D., and Zettlemoyer, L. (2023). Detecting pretraining data from large language models. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2310.16789](https://doi.org/10.48550/arXiv.2310.16789).

6. Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2018). Bert: Pre-training of deep bidirectional transformers for language understanding. Preprint at arXiv. [https://doi.org/10.48550/arXiv.1810.04805](https://doi.org/10.48550/arXiv.1810.04805).

7. Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Yang, A., and Fan, A. (2024). The Llama 3 herd of models. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2407.21783](https://doi.org/10.48550/arXiv.2407.21783).

8. Meta (2024). Llama 3.2 Model Card.[https://github.com/meta-llama/llama-models/blob/main/models/llama3\_2/MODEL\_CARD.md](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md).

9. Meta (2024). Llama 3.3 Model Card.[https://github.com/meta-llama/llama-models/blob/main/models/llama3\_3/MODEL\_CARD.md](https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/MODEL_CARD.md).

10. Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., Lu, C., Zhao, C., Deng, C., Zhang, C., and Ruan, C. (2024). DeepSeek-V3 technical report. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2412.19437](https://doi.org/10.48550/arXiv.2412.19437).

11. Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., and Bi, X. (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2501.12948](https://doi.org/10.48550/arXiv.2501.12948).

12. [Afantenos, S., Karkaletsis, V., and Stamatopoulos, P. (2005). Summarization from medical documents: a survey. Artif. Intell. Med. 33, 157–177](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref12).

13. [Mamykina, L., Vawdrey, D.K., Stetson, P.D., Zheng, K., and Hripcsak, G. (2012). Clinical documentation: composition or synthesis? J. Am. Med. Inform. Assoc. 19, 1025–1031](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref13).

14. [Mishra, R., Bian, J., Fiszman, M., Weir, C.R., Jonnalagadda, S., Mostafa, J., and Del Fiol, G. (2014). Text summarization in the biomedical domain: a systematic review of recent research. J. Biomed. Inform. 52, 457–467](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref14).

15. Gulden, C., Kirchner, M., Schü ttler, C., Hinderer, M., Kampf, M., Prokosch, H.-U., and Toddenroth, D. (2019). Extractive summarization of clinical tria [descriptions. Int. J. Med. Inform. 129, 114–121](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref15).

16. [Tripathi, S., Sukumaran, R., and Cook, T.S. (2024). Efficient healthcare with large language models: optimizing clinical workflow and enhancing patient care. J. Am. Med. Inform. Assoc. 31, 1436–1440](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref16).

17. [Qiu, J., Lam, K., Li, G., Acharya, A., Wong, T.Y., Darzi, A., Yuan, W., and Topol, E.J. (2024). LLM-based agentic systems in medicine and healthcare. Nat. Mach. Intell. 6, 1418–1420](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref17).

18. Gebreab, S.A., Salah, K., Jayaraman, R., ur Rehman, M.H., and Ellaham, S. (2024). LLM-based framework for administrative task automation in healthcare. In 12th International Symposium on Digital Forensics and Security (ISDFS) (IEEE), pp. 1–7. [https://doi.org/10.1109/ISDFS60797.2024.10527275](https://doi.org/10.1109/ISDFS60797.2024.10527275).

19. Kim, J., Wang, K., Weng, C., and Liu, C. (2024). Assessing the utility of large language models for phenotype-driven gene prioritization in the diagnosis of rare genetic disease. Am. J. Hum. Genet. 111, 2190–2202. [https://doi.org/10.1016/j.ajhg.2024.08.010](https://doi.org/10.1016/j.ajhg.2024.08.010).

20. do Olmo, J., Logroñ o, J., Mascı´as, C., Martı´nez, M., and Isla, J. (2024). Assessing DxGPT: Diagnosing Rare Diseases with Various Large Language Models. Preprint at medRxiv. [https://doi.org/10.1101/2024.05.08.24307062](https://doi.org/10.1101/2024.05.08.24307062).

21. Gunel, B., Du, J., Conneau, A., and Stoyanov, V. (2020). Supervised contrastive learning for pre-trained language model fine-tuning. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2011.01403](https://doi.org/10.48550/arXiv.2011.01403).

22. [Chen, T., Liu, S., Chang, S., Cheng, Y., Amini, L., and Wang, Z. (2020). Adversarial robustness: From self-supervised pre-training to fine-tuning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 699–708](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref22).

23. Al-Moslmi, T., Ocañ a, M.G., L Opdahl, A., and Veres, C. (2020). Named en[tity extraction for knowledge graphs: A literature overview. IEEE Access 8, 32862–32881](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref23).

24. [Etzioni, O., Cafarella, M., Downey, D., Popescu, A.-M., Shaked, T., Soderland, S., Weld, D.S., and Yates, A. (2005). Unsupervised named-entity extraction from the web: An experimental study. Artif. Intell. 165, 91–134](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref24).

25. [Daiber, J., Jakob, M., Hokamp, C., and Mendes, P.N. (2013). Improving efficiency and accuracy in multilingual entity extraction. In Proceedings of the 9th International Conference on Semantic Systems, pp. 121–124](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref25).

26. [Yang, J., Liu, C., Deng, W., Wu, D., Weng, C., Zhou, Y., and Wang, K. (2024). Enhancing phenotype recognition in clinical notes using large language models: PhenoBCBERT and PhenoGPT. Patterns 5, 100887](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref26).

27. [Wu, D., Yang, J., and Wang, K. (2024). Exploring the reversal curse and other deductive logical reasoning in BERT and GPT-based large language models. Patterns 5, 101030](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref27).

28. Berglund, L., Tong, M., Kaufmann, M., Balesni, M., Stickland, A.C., Korbak, T., and Evans, O. (2023). The Reversal Curse: LLMs trained on ‘‘A is B’’ fail to learn ‘‘B is A’’. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2309.12288](https://doi.org/10.48550/arXiv.2309.12288).

29. [Zhu, H., Huang, B., Zhang, S., Jordan, M., Jiao, J., Tian, Y., and Russell, S.J. (2024). Towards a Theoretical Understanding of the ‘Reversal Curse’ via Training Dynamics. Adv. Neural Inf. Process. Syst. 37, 90473–90513](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref29).

30. Huang, T., Hu, S., Ilhan, F., Tekin, S.F., and Liu, L. (2024). Harmful fine-tuning attacks and defenses for large language models: A survey. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2409.18169](https://doi.org/10.48550/arXiv.2409.18169).

31. Qi, X., Zeng, Y., Xie, T., Chen, P.-Y., Jia, R., Mittal, P., and Henderson, P. (2023). Fine-tuning aligned language models compromises safety, even when users do not intend to. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2310.03693](https://doi.org/10.48550/arXiv.2310.03693).

32. [Vrbanci � c, � G., and Podgorelec, V. (2020). Transfer learning with adaptive fine-tuning. IEEE Access 8, 196197–196211](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref32).

33. [Wortsman, M., Ilharco, G., Li, M., Kim, J.W., Hajishirzi, H., Farhadi, A., Namkoong, H., and Schmidt, L. (2021). Robust fine-tuning of zero-shot models. In 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 7949–7961](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref33).

34. [Rafailov, R., Sharma, A., Mitchell, E., Manning, C.D., Ermon, S., and Finn, C. (2024). Direct preference optimization: Your language model is secretly a reward model. Adv. Neural Inf. Process. Syst. 36](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref34).

35. [Hong, J., Lee, N., and Thorne, J. (2024). ORPO: Monolithic preference optimization without reference model. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pp. 11170–11189](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref35).

36. Wu, D., Yang, J., Liu, C., Hsieh, T.-C., Marchi, E., Blair, J., Krawitz, P., Weng, C., Chung, W., and Lyon, G.J. (2024). GestaltMML: Enhancing Rare Genetic Disease Diagnosis through Multimodal Machine Learning Combining Facial Images and Clinical Texts. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2312.15320](https://doi.org/10.48550/arXiv.2312.15320).

37. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kü ttler, H., Lewis, M., Yih, W.-t., and Rocktä schel, T. (2020). Retrieval-augmented [generation for knowledge-intensive NLP tasks. Adv. Neural Inf. Process. Syst. 33, 9459–9474](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref37).

38. Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., and Wang, H. (2023). Retrieval-augmented generation for large language models: A survey. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2312.10997](https://doi.org/10.48550/arXiv.2312.10997).

39. Jiang, Z., Xu, F.F., Gao, L., Sun, Z., Liu, Q., Dwivedi-Yu, J., Yang, Y., Callan, J., and Neubig, G. (2023). Active retrieval augmented generation. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2305.06983](https://doi.org/10.48550/arXiv.2305.06983).

40. [Gamper, J., Alemi Koohbanani, N., Benet, K., Khuram, A., and Rajpoot, N. (2019). PanNuke: an open pan-cancer histology dataset for nuclei instance segmentation and classification. In Digital Pathology, C. Reyes-Aldasoro, A. Janowczyk, M. Veta, P. Bankhead, and K. Sirinukunwattana, eds. (Springer), pp. 11–19](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref40).

41. Gamper, J., Koohbanani, N.A., Benes, K., Graham, S., Jahanifar, M., Khurram, S.A., Azam, A., Hewitt, K., and Rajpoot, N. (2020). PanNuke dataset extension, insights and baselines. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2003.10778](https://doi.org/10.48550/arXiv.2003.10778).

42. [Huang, Z., Bianchi, F., Yuksekgonul, M., Montine, T.J., and Zou, J. (2023). A visual–language foundation model for pathology image analysis using medical Twitter. Nat. Med. 29, 2307–2316](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref42).

43. Zemojtel, T., Kö hler, S., Mackenroth, L., Jä ger, M., Hecht, J., Krawitz, P., [Graul-Neumann, L., Doelken, S., Ehmke, N., Spielmann, M., et al. (2014). Effective diagnosis of genetic disease by computational phenotype analysis of the disease-associated genome. Sci. Transl. Med. 6, 252ra123](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref43).

44. [Jacobsen, J.O.B., Kelly, C., Cipriani, V., Research Consortium, G.E., Mungall, C.J., Reese, J., Danis, D., Robinson, P.N., and Smedley, D. (2022). Phenotype-driven approaches to enhance variant prioritization and diagnosis of rare disease. Hum. Mutat. 43, 1071–1081](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref44).

45. Trakadis, Y.J., Buote, C., Therriault, J.-F., Jacques, P.É ., Larochelle, H., and Lé vesque, S. (2014). PhenoVar: a phenotype-driven approach in clin[ical genomics for the diagnosis of polymalformative syndromes. BMC Med. Genom. 7, 22](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref45).

46. [Smedley, D., and Robinson, P.N. (2015). Phenotype-driven strategies for exome prioritization of human Mendelian disease genes. Genome Med. 7, 81](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref46).

47. [Ferreira, C.R. (2019). The burden of rare diseases. Am. J. Med. Genet. 179, 885–892](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref47).

48. [Bauskis, A., Strange, C., Molster, C., and Fisher, C. (2022). The diagnostic odyssey: insights from parents of children living with an undiagnosed condition. Orphanet J. Rare Dis. 17, 233](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref48).

49. Hustinx, A., Hellmann, F., Sü mer, Ö ., Javanmardi, B., André , E., Krawitz, [P., and Hsieh, T.-C. (2023). Improving Deep Facial Phenotyping for Ultra-rare Disorder Verification Using Model Ensembles. In Proceedings](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref49) [of the IEEE/CVF Winter Conference on Applications of Computer Vision, pp. 5018–5028](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref49).

50. Lesmann, H., Lyon, G.J., Caro, P., Abdelrazek, I.M., Moosa, S., Pantel, J.T., Ten Hagen, M., Rosnev, S., Kamphans, T., and Meiswinkel, W. (2023). GestaltMatcher Database - a FAIR database for medical imaging data of rare disorders. Preprint at medRxiv. [https://doi.org/10.1101/2023.06.06.23290887](https://doi.org/10.1101/2023.06.06.23290887).

51. [Kim, W., Son, B., and Kim, I. (2021). ViLT: vision-and-language transformer without convolution or region supervision. In Proceedings of the 38th International Conference on Machine Learning (PMLR 139) (PMLR), pp. 5583–5594](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref51).

52. [Hsieh, T.-C., Bar-Haim, A., Moosa, S., Ehmke, N., Gripp, K.W., Pantel, J.T., Danyel, M., Mensah, M.A., Horn, D., Rosnev, S., et al. (2022). GestaltMatcher facilitates rare disease matching using facial phenotype descriptors. Nat. Genet. 54, 349–357](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref52).

53. [Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., and Clark, J. (2021). Learning transferable visual models from natural language supervision. In Proceedings of the 38th International Conference on Machine Learning (PMLR 139) (PMLR)), pp. 8748–8763](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref53).

54. Sellergren, A., Kazemzadeh, S., Jaroensri, T., Kiraly, A., Traverse, M., Kohlberger, T., Xu, S., Jamil, F., Hughes, C., and Lau, C. (2025). MedGemma technical report. Preprint at arXiv. [https://arxiv.org/html/2507.05201v3](https://arxiv.org/html/2507.05201v3).

55. Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. (2020). Measuring massive multitask language understanding. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2009.03300](https://doi.org/10.48550/arXiv.2009.03300).

56. Lin, S., Hilton, J., and Evans, O. (2021). TruthfulQA: Measuring how models mimic human falsehoods. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2109.07958](https://doi.org/10.48550/arXiv.2109.07958).

57. Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. (2019). HellaSwag: Can a machine really finish your sentence?. Preprint at arXiv. [https://doi.org/10.48550/arXiv.1905.07830](https://doi.org/10.48550/arXiv.1905.07830).

58. Chollet, F. (2019). On the measure of intelligence. Preprint at arXiv. [https://doi.org/10.48550/arXiv.1911.01547](https://doi.org/10.48550/arXiv.1911.01547).

59. Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., and Nakano, R. (2021). Training verifiers to solve math word problems. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2110.14168](https://doi.org/10.48550/arXiv.2110.14168).

60. Wang, Z., Wu, D., Nguyen, Q., and Wang, K. (2026). Integrating Chain-of-Thought and Retrieval Augmented Generation Enhances Rare Disease Diagnosis from Clinical Notes. Med. Bull. 2, 167–183. [https://doi.org/10.1002/mdb2.70033](https://doi.org/10.1002/mdb2.70033).

61. Li, B., Wang, R., Wang, G., Ge, Y., Ge, Y., and Shan, Y. (2023). SEED-Bench: Benchmarking multimodal LLMs with generative comprehension. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2307.16125](https://doi.org/10.48550/arXiv.2307.16125).

62. [Zonios, G.I., Cothren, R.M., Arendt, J.T., Wu, J., Van Dam, J., Crawford, J.M., Manoharan, R., and Feld, M.S. (1996). Morphological model of human colon tissue fluorescence. IEEE Trans. Biomed. Eng. 43, 113–122](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref62).

63. [Akwari, O.E., Van Heerden, J.A., Foulk, W.T., and Baggenstoss, A.H. (1975). Cancer of the bile ducts associated with ulcerative colitis. Ann. Surg. 181, 303–309](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref63).

64. [Mir-Madjlessi, S.H., Farmer, R.G., and Sivak, M.V. (1987). Bile duct carcinoma in patients with ulcerative colitis: Relationship to sclerosing cholangitis: Report of six cases and review of the literature. Dig. Dis. Sci. 32, 145–154](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref64).

65. [Nakanuma, Y., Tsuneyama, K., and Harada, K. (2001). Pathology and pathogenesis of intrahepatic bile duct loss. J. Hepatobiliary. Pancreat. Surg. 8, 303–315](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref65).

66. Hinck, L., and Nä thke, I. (2014). Changes in cell and tissue organization in [cancer of the breast and colon. Curr. Opin. Cell Biol. 26, 87–95](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref66).

67. [Schomacker, K.T., Frisoli, J.K., Compton, C.C., Flotte, T.J., Richter, J.M., Nishioka, N.S., and Deutsch, T.F. (1992). Ultraviolet laser-induced fluorescence of colonic tissue: basic biology and diagnostic potential. Lasers Surg. Med. 12, 63–78](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref67).

68. [Yasuda, T., and Shiozaki, H. (2011). Esophageal reconstruction with colon tissue. Surg. Today 41, 745–753](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref68).

69. [Das, K.M., Vecchi, M., and Sakamaki, S. (1990). A shared and unique epitope(s) on human colon, skin, and biliary epithelium detected by a monoclonal antibody. Gastroenterology 98, 464–469](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref69).

70. [Kline, A.D., Grados, M., Sponseller, P., Levy, H.P., Blagowidow, N., Schoedel, C., Rampolla, J., Clemens, D.K., Krantz, I., Kimball, A., et al. (2007). Natural history of aging in Cornelia de Lange syndrome. Am. J. Med. Genet. C Semin. Med. Genet. 145c, 248–260](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref70).

71. [Chen, W., Ring, J., and Happle, R. (2015). Congenital generalized hypertrichosis terminalis: a proposed classification and a plea to avoid the ambiguous term ‘‘Ambras syndrome’’. Eur. J. Dermatol. 25, 223–227](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref71).

72. [Jackson, L., Kline, A.D., Barr, M.A., and Koch, S. (1993). de Lange syndrome: a clinical review of 310 individuals. Am. J. Med. Genet. 47, 940–946](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref72).

73. Nguyen, Q., Ahsan, M.U., Wang, Z., and Wang, K. (2025). PhenoGPT2: a multimodal fine-tuned large language models for phenotype extraction and normalization from clinical text and facial images. In Proceedings of the 16th ACM International Conference on Bioinformatics, Computational Biology, and Health Informatics. [https://doi.org/10.1145/3765612.3767763](https://doi.org/10.1145/3765612.3767763).

74. [Gurovich, Y., Hanani, Y., Bar, O., Nadav, G., Fleischer, N., Gelbman, D., Basel-Salmon, L., Krawitz, P.M., Kamphausen, S.B., Zenker, M., et al. (2019). Identifying facial phenotypes of genetic disorders using deep learning. Nat. Med. 25, 60–64](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref74).

75. [Sakaguchi, K., Bras, R.L., Bhagavatula, C., and Choi, Y. (2021). Winogrande: An adversarial Winograd schema challenge at scale. Commun. ACM 64, 99–106](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref75).

76. [Sree Ram Kiran Nag, M., Srinivas, G., Venkata Rao, K., Vakkalanka, S., and Nagendram, S. (2022). An efficient procedure for identifying the similarity between French and English languages with sequence matcher technique. In Advances in Data Science and Management: Proceedings of ICDSM 2021 (Springer), pp. 29–40](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref76).

77. Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. (2021). Lora: Low-rank adaptation of large language models. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2106.09685](https://doi.org/10.48550/arXiv.2106.09685).

78. Liu, J. (2022). LlamaIndex. [https://github.com/jerryjliu/llama\_index](https://github.com/jerryjliu/llama_index).

79. [Zeeberg, B.R., Qin, H., Narasimhan, S., Sunshine, M., Cao, H., Kane, D.W., Reimers, M., Stephens, R.M., Bryant, D., Burt, S.K., et al. (2005). High-Throughput GoMiner, an ’industrial-strength’ integrative gene ontology tool for interpretation of multiple-microarray experiments, with application to studies of Common Variable Immune Deficiency (CVID). BMC Bioinf. 6, 168](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref79).

80. [Zhong, S., Storch, K.F., Lipan, O., Kao, M.C.J., Weitz, C.J., and Wong, W.H. (2004). GoSurfer: a graphical interactive tool for comparative analysis of large gene sets in Gene Ontology space. Appl. Bioinf. 3, 261–264](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref80).

81. [Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., and Poon, H. (2021). Domain-specific language model pretraining for biomedical natural language processing. ACM Trans. Comput. Healthc. 3, 1–23](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref81).

82. [Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., and Wu, Y. (2022). The surprising effectiveness of ppo in cooperative multi-agent games. Adv. Neural Inf. Process. Syst. 35, 24611–24624](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref82).

83. Engstrom, L., Ilyas, A., Santurkar, S., Tsipras, D., Janoos, F., Rudolph, L., and Madry, A. (2020). Implementation matters in deep policy gradients: A case study on PPO and TRPO. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2005.12729](https://doi.org/10.48550/arXiv.2005.12729).

84. [Huang, Z., Li, F., Wang, Z., and Wang, Z. (2022). Interpretability of deep learning. Int. J. Future Comput. Commun 11, 34–39](http://refhub.elsevier.com/S2666-3899%2826%2900053-X/sref84).

85. Wang, Z. (2026). MINT-LLM (figshare). [https://doi.org/10.6084/m9.figshare.31595185.v1](https://doi.org/10.6084/m9.figshare.31595185.v1).