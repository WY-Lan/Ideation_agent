Research and Applications

# Information extraction from clinical notes: are we ready to switch to large language models?

**Yan Hu , PhD**<strong><sup>1</sup></strong>**, Xu Zuo, PhD**<strong><sup>1</sup></strong>**, Yujia Zhou, MS**<strong><sup>2</sup></strong>**, Xueqing Peng, PhD**<strong><sup>2</sup></strong>**, Jimin Huang, MS**<strong><sup>2</sup></strong>, **Vipina K. Keloth , PhD**<strong><sup>2</sup></strong>**, Vincent J. Zhang, MS**<strong><sup>2</sup></strong>**, Ruey-Ling Weng, MS**<strong><sup>2</sup></strong>**, Cathy Shyr , PhD**<strong><sup>3</sup></strong>, **Qingyu Chen, PhD**<strong><sup>2</sup></strong>**, Xiaoqian Jiang , PhD**<strong><sup>1</sup></strong>**, Kirk E. Roberts, PhD**<strong><sup>1</sup></strong>**, Hua Xu , PhD**<strong><sup>2</sup></strong>**,**�

<sup>1</sup>McWilliams School of Biomedical Informatics, The University of Texas Health Science Center at Houston, Houston, TX 77030, United States, <sup>2</sup>Department of Biomedical Informatics and Data Science, Yale School of Medicine, Yale University, New Haven, CT 06510, United States, <sup>3</sup>Department of Biomedical Informatics, Vanderbilt University Medical Center, Nashville, TN 37203, United States �Corresponding author: Hua Xu, PhD, Department of Biomedical Informatics and Data Science, Yale School of Medicine, Yale University, 101 College Street, Fl 10, New Haven, CT 06510, United States (hua.xu@yale.edu)

## Abstract

**Objectives:** To assess the performance, generalizability, and computational efficiency of instruction-tuned Large Language Model Meta AI (LLaMA)-2 and LLaMA-3 models compared to bidirectional encoder representations from transformers (BERT) for clinical information extraction (IE) tasks, specifically named entity recognition (NER) and relation extraction (RE).

**Materials and Methods:** We developed a comprehensive annotated corpus of 1588 clinical notes from 4 data sources—UT Physicians (UTP) (1342 notes), Transcribed Medical Transcription Sample Reports and Examples (MTSamples) (146), Medical Information Mart for Intensive Care (MIMIC)-III (50), and Informatics for Integrating Biology and the Bedside (i2b2) (50), capturing 4 clinical entities (problems, tests, medications, other treatments) and 16 modifiers (eg, negation, certainty). Large Language Model Meta AI-2 and LLaMA-3 were instruction-tuned for clinica NER and RE, and their performance was benchmarked against BERT.

**Results:** Large Language Model Meta AI models consistently outperformed BERT across datasets. In data-rich settings (eg, UTP), LLaMA achieved marginal gains (approximately 1% improvement for NER and 1.5%-3.7% for RE). Under limited data conditions (eg, MTSamples, MIMIC-III) and on the unseen i2b2 dataset, LLaMA-3-70B improved F1 scores by over 7% for NER and 4% for RE. However, performance gains came with increased computational costs, with LLaMA models requiring more memory and Graphics Processing Unit (GPU) hours and running up to 28 times slower than BERT.

**Discussion:** While LLaMA models offer enhanced performance, their higher computational demands and slower throughput highlight the need to balance performance with practical resource constraints. Application-specific considerations are essential when choosing between LLMs and BERT for clinical IE.

**Conclusion:** Instruction-tuned LLaMA models show promise for clinical NER and RE tasks. However, the tradeoff between improved performance and increased computational cost must be carefully evaluated. We release our Kiwi package ([https://kiwi.clinicalnlp.org/](https://kiwi.clinicalnlp.org/)) to facilitate the application of both LLaMA and BERT models in clinical IE applications.

**Key words:** large language model; information extraction; instruction-tuning.

## Introduction

The digital transformation of health-care records into electronic health records (EHRs) represents one of the most significant advancements in the modern health-care system.<sup>1</sup> This transformation has paved the way for approaches to advance patient care and clinical research.<sup>2</sup> Clinical notes within EHRs are among the most information-rich sources, capturing diagnoses, treatments, outcomes, and more.<sup>3</sup> These narrative texts, written by health-care professionals, capture a detailed picture of patient information, including diagnosis, treatments, patient outcomes, and much more.<sup>4</sup> Despite their potential, the massive, complex and unstructured nature of clinical notes has largely presented significant challenges for their effective use.<sup>5</sup>

Clinical information extraction (IE) transforms unstructured clinical text into structured data using Natural Language Processing (NLP) techniques like named entity recognition (NER) and relation extraction (RE).<sup>6–8</sup> More specifically, NER identifies medical entities (eg, “aspirin” as a drug), while RE captures their relationships (eg, “’81 mg” as its dosage). Over the past 20 years, most clinical NLP research has focused on clinical IE. For instance, 8 out of 10 challenges in the i2b2/n2c2 series from 2006 to 2019 have centered on clinical IE tasks.<sup>9–16</sup> Bidirectional encoder representations from transformers-based models have previously demonstrated stateof-the-art (SOTA) performance in clinical IE tasks.<sup>17,18</sup> However, language variability across clinicians and institutions hinders generalizability, as models often fail when applied beyond their training domain.<sup>5,19</sup>

Recently, large language models (LLMs) such as generative pretrained transformers and the Large Language Model Meta AI (LLaMA) series<sup>20–22</sup> have shown phenomenal capabilities in generative NLP tasks, including text summarization, question answering, and machine translation.<sup>23,24</sup> However, their effectiveness in traditional IE remains mixed. In zero-/few-shot settings, LLMs often underperform compared to fine-tuned BERT models,<sup>25–27</sup> and even when fine-tuned, their gains are usually limited to datasets with similar text types, raising concerns about generalizability.<sup>28,29</sup> Additionally, many studies focus on narrow tasks (eg, fewer than 10 relation types) or single institutions,<sup>30–34</sup> and few compare LLMs directly to BERT or assess cross-institutional generalization.<sup>35,36</sup> Tool availability is also limited, only Hsu and Roberts’ LLM-IE supports downstream use but lacks fine-tuned models.<sup>37</sup> To the best of our knowledge, no comprehensive study has compared fine-tuned LLMs and BERT models in terms of performance and generalizability across clinical notes from multiple data sources, entity types, and relation types. Moreover, there is a lack of research examining the tradeoffs between model performance, throughput, and energy consumption, which is particularly crucial given the varying computational resources available in different hospitals and research institutions.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Received: April 29, 2025; ; Accepted: November 13, 2025</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">© The Author(s) 2026. Published by Oxford University Press on behalf of the American Medical Informatics Association. This is an Open Access article distributed under the terms of the Creative Commons Attribution-NonCommercial License (https://creativecommons.org/licenses/by-nc/4.0/), which permits non-commercial re-use, distribution, and reproduction in any medium, provided the original work is properly cited. For commercial re-use, please contact reprints@oup.com for reprints and translation rights for reprints. All other permissions can be obtained through our RightsLink service via the Permissions link on the article page on our site—for further information please contact journals.permissions@oup.com.</span></small>

To address these challenges, we conducted a comprehensive study comparing instruction-tuned LLaMA and BERT models on clinical NER and RE tasks. Our study makes several key contributions to the clinical IE field. First, we developed one of the largest and most comprehensive cross-institutional annotated corpora for clinical NER and RE, comprising 1588 clinical notes from multiple institutions. This corpus encompasses 4 primary clinical entities and 16 corresponding modifiers, providing a robust foundation for advancing clinical IE. Using the developed corpus, we systematically evaluated the performance of instruction-tuned LLaMA-3 models, demonstrating their superiority over pre-vious SOTA BERT-based models in clinical NER and RE tasks, particularly in low-resource and cross-institutional settings, with F1 score gains of up to 7% for NER and 4% for RE. Beyond performance metrics, we compared LLM-based and BERT-based clinical IE models across additional dimensions, including speed/throughput, computational resource requirements, and energy efficiency, which reveals some constraints of LLM-based IE models on real-world applications. Based on these findings, we provided detailed recommendations for model selection across diverse clinical NER and RE scenarios, bridging the gap between AI research and practical clinical use. Furthermore, we introduce Kiwi, one of the first publicly available LLM-based clinical IE systems. Kiwi provides both BERT-based and LLaMA-based models, allowing users to select the most appropriate tools based on their specific needs, computational resources, and task requirements, and it is freely accessible at [https://kiwi.clinicalnlp.org/](https://kiwi.clinicalnlp.org/).

## Methods

## Tasks

Our study includes 2 clinical IE tasks: NER and RE. Named entity recognition identifies entity types and boundaries in text,<sup>38</sup> while RE identifies relationships between entity pairs.<sup>39</sup> We instruction-tuned LLaMA-2 and LLaMA-3 models and compared them to fine-tuned BERT. We focused on extracting 4 main entities—medical problems, tests, drugs, and other treatments—along with 16 modifiers (eg, severity, temporal, dosage). In total, there are 21 possible relations between main entities and modifiers, as detailed in Table 1. Annotation methods and guidelines are available in the [Supplementary Material](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data) and GitHub repository.

## Datasets

We developed a comprehensive, cross-institutional clinical IE corpus comprising both real-world and synthetic notes. It consists of real-world and synthetic clinical notes collected cross-institutionally. The majority of clinical notes (1342, 85%) were from UT Physicians (UTP). In addition, we included 146 notes from Transcribed Medical Transcription Sample Reports and Examples (MTSamples),<sup>40</sup> 50 from the Medical Information Mart for Intensive Care (MIMIC-III),<sup>41</sup> and 50 from 2010 Informatics for Integrating Biology and the Bedside (2010 i2b2).<sup>9</sup> Table 1 presents the composition and statistics of the 4 datasets used in this study for NER and RE. Unlike the original i2b2 annotations, we reannotated those notes using our expanded schema with additional entity types and fine-grained modifiers (eg, severity, certainty, temporal), making direct comparison with previous results inappropriate. Dataset composition and annotation comparisons are detailed in Table 1 and [Table S5](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data).

## Models

## Large Language Model Meta AI

We instruction-tuned LLaMA-2-chat and LLaMA-3-instruct models (7B, 13B, and 70B for LLaMA-2-chat; 8B and 70B for LLaMA-3-instruct) using parameter-efficient fine tuning to enhance computational efficiency.<sup>42</sup> Specifically, we used 4-bit quantized models with QLoRA (LoRA settings: r ¼ 16, α ¼ 64, dropout ¼ 0.05) and focused on tuning linear layers to reduce computational load.<sup>43</sup> Fine-tuning parameters included a learning rate of 2e-4, 2 epochs, batch size of 4, and warmup ratio of 0.05. Model weights are available at huggingface.co/meta-llama,<sup>44</sup> and we used the vLLM package with a temperature of 0 for reproducible output generation.<sup>45</sup>

## Bidirectional encoder representations from transformers

We fine-tuned BioClinicalBERT for NER and BiomedBERT for RE tasks.<sup>18,46</sup> Based on our preliminary experiments, these 2 distinct BERT models demonstrated superior performance for their respective tasks, motivating our decision to use them separately. For the NER model, we employed a learning rate of 5e-5 over 20 epochs with a batch size of 4. The RE model was trained using a learning rate of 1e-6 over 20 epochs with a batch size of 64.

## Instruction format

Our approach uses a unified format for NER and RE (see Figure 1B) as listed below:

## Named entity recognition

Large Language Model Meta AI models are instructed to identify main entities in clinical note sentences, tagging them with &lt;span class¼‘entity_type’&gt;. . .&lt;/span&gt;, where “entity\_type” defines the entity.

## Relation extraction

The main entity in the input text is tagged similarly, and LLaMA models identify related modifier entities using the same span format. Full instructions are given in [Table S1](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data).

The HTML format was adopted to enable a fair comparison with traditional sequence labeling approaches, which require precise entity positions, and to mitigate LLaMA’s known sensitivity to instruction design. Our pilot tests also showed this structure improves extraction consistency and boundary recognition.<sup>25</sup> Our approach operates at the sentence level; each sentence is treated as an independent input instance for both model training and inference. This design choice ensures consistent preprocessing and enables a fair comparison across model types (note that annotations were also performed at the sentence level, so cross-sentence relations were not included in the gold-standard data).

Table 1. Numbers of documents, entities, and combinations between main and modifier entities for train and test splits across all datasets.

<table><tr><td colspan="2"></td><td colspan="3">Train (finetune)</td><td colspan="4">Test</td></tr><tr><td colspan="2"></td><td>UTP</td><td>MTSamples</td><td>MIMIC-III</td><td>UTP</td><td>MTSamples</td><td>MIMIC-III</td><td>i2b2</td></tr><tr><td colspan="2">Documents Main entity</td><td>1292</td><td>96</td><td>25</td><td>50</td><td>50</td><td>25</td><td>50</td></tr><tr><td>Problem</td><td>Modifier</td><td>85 457</td><td>4059</td><td>2238</td><td>3446</td><td>2200</td><td>2379</td><td>1454</td></tr><tr><td></td><td>Negation</td><td>46 218</td><td>1478</td><td>438</td><td>1863</td><td>780</td><td>575</td><td>271</td></tr><tr><td></td><td>Temporal</td><td>2737</td><td>101</td><td>156</td><td>114</td><td>65</td><td>181</td><td>73</td></tr><tr><td></td><td>Severity</td><td>1544</td><td>114</td><td>91</td><td>53</td><td>38</td><td>131</td><td>37</td></tr><tr><td></td><td>Condition</td><td>296</td><td>17</td><td>42</td><td>18</td><td>20</td><td>74</td><td>1</td></tr><tr><td></td><td>Certainty</td><td>551</td><td>62</td><td>87</td><td>15</td><td>20</td><td>63</td><td>12</td></tr><tr><td></td><td>Subject</td><td>2575</td><td>26</td><td>20</td><td>132</td><td>12</td><td>26</td><td>0</td></tr><tr><td></td><td>Body location</td><td>24 205</td><td>959</td><td>720</td><td>956</td><td>588</td><td>726</td><td>468</td></tr><tr><td></td><td>Course</td><td>2971</td><td>220</td><td>163</td><td>114</td><td>109</td><td>184</td><td>93</td></tr><tr><td>Test</td><td></td><td>50 003</td><td>1529</td><td>2297</td><td>2151</td><td>828</td><td>2542</td><td>1309</td></tr><tr><td></td><td>Negation</td><td>224</td><td>11</td><td>9</td><td>5</td><td>7</td><td>11</td><td>2</td></tr><tr><td></td><td>Temporal</td><td>24 027</td><td>115</td><td>2130</td><td>1055</td><td>30</td><td>3057</td><td>474</td></tr><tr><td></td><td>Lab value</td><td>33 009</td><td>893</td><td>1606</td><td>1433</td><td>398</td><td>1963</td><td>919</td></tr><tr><td></td><td>Reference range</td><td>2287</td><td>0</td><td>11</td><td>44</td><td>0</td><td>5</td><td>0</td></tr><tr><td>Drug</td><td></td><td>13 648</td><td>747</td><td>1047</td><td>568</td><td>466</td><td>1021</td><td>681</td></tr><tr><td></td><td>Negation</td><td>321</td><td>20</td><td>7</td><td>6</td><td>8</td><td>15</td><td>3</td></tr><tr><td></td><td>Temporal</td><td>16109</td><td>46</td><td>44</td><td>728</td><td>14</td><td>69</td><td>60</td></tr><tr><td></td><td>Strength</td><td>6590</td><td>154</td><td>492</td><td>275</td><td>171</td><td>436</td><td>268</td></tr><tr><td></td><td>Dosage</td><td>5352</td><td>61</td><td>258</td><td>231</td><td>46</td><td>248</td><td>99</td></tr><tr><td></td><td>Duration</td><td>514</td><td>27</td><td>77</td><td>21</td><td>11</td><td>27</td><td>32</td></tr><tr><td></td><td>Form</td><td>12 028</td><td>58</td><td>396</td><td>536</td><td>47</td><td>359</td><td>144</td></tr><tr><td></td><td>Frequency</td><td>6440</td><td>209</td><td>521</td><td>262</td><td>219</td><td>434</td><td>320</td></tr><tr><td></td><td>Route</td><td>7079</td><td>106</td><td>377</td><td>301</td><td>92</td><td>353</td><td>260</td></tr><tr><td>Other treatment</td><td></td><td>8208</td><td>584</td><td>542</td><td>329</td><td>388</td><td>510</td><td>405</td></tr><tr><td></td><td>Negation</td><td>321</td><td>12</td><td>16</td><td>6</td><td>5</td><td>19</td><td>6</td></tr><tr><td></td><td>Temporal</td><td>1534</td><td>53</td><td>56</td><td>59</td><td>38</td><td>98</td><td>59</td></tr></table>

Abbreviations: i2b2, Informatics for Integrating Biology and the Bedside; MIMIC-III, Medical Information Mart for Intensive Care; MTSamples, Transcribed Medical Transcription Sample Reports and Examples; UTP, UT Physicians.

## Evaluation

## Performance and significance test

We evaluate RE and NER performance using precision (P), recall (R), and F1 scores under exact and relaxed match criteria. Exact matches require entity types, boundaries, and relations to align perfectly, while relaxed matches require only entity type and relation matches with overlapping boundaries. To assess statistical significance of improvements over BERT, we employed bootstrap resampling with 1000 replicates at the sentence level (sample size ¼ 500 sentences per resample). For each replicate, we computed performance metrics and applied a paired 1-sided Wilcoxon signed-rank test to the resulting distributions. We conducted a power analysis assuming an α of 0.05, effect size of 0.02 (ie, a 2% improvement over BERT), with variance estimated from our preliminary bootstrap results. This analysis indicated that at least 929 replicates were required to achieve 80% power, so we chose 1000 replicates for our analysis to ensure adequate statistical power.

## Cross-institution generalizability

We assess cross-institution generalizability using the i2b2 dataset, which contains clinical notes from Partners Healthcare and Beth Israel Deaconess Medical Center. This dataset provides evidence for linguistic and institutional generalizability, making it suitable for testing model performance across institutions. Therefore, we excluded i2b2 from finetuning to use it solely for generalizability testing.

## Computing costs

We assess each model’s computational costs by measuring GPU hours, memory usage, and energy consumption during fine-tuning and inference. GPU hours are calculated by multi-plying the number of GPUs by the total processing time. Memory usage reflects the average GPU memory in GB per GPU. Energy consumption is estimated from average GPU power usage and converted to carbon emissions using a factor of 0.39 kg CO2/kWh.4<sup>7</sup>

## Throughput

We assess each model’s throughput during fine-tuning and inference. For fine-tuning, we measure the total time to train and calculate seconds per note by dividing the total time by the number of notes in the dataset. For inference, we determine the time per note using the test dataset with a batch size of 100 for both LLaMA and BERT models.

## Results

## Fine-tuning performance

Figure 2 highlights the exact match performance of LLaMA-2, LLaMA-3, and BERT models, with full metrics in [Table S2](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data). For all pairwise model comparisons, 95% CIs derived from bootstrapped Wilcoxon tests are provided in [Tables S6 and S7](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data). [Figures S1 and S2](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data) further provide point plots with 95% CIs for all model-task comparisons. Large Language Model Meta AI models consistently outperformed BERT, particularly with limited fine-tuning data. With sufficient data (eg, UTP dataset), LLaMA models show minor improvements of �1% on NER and 1.5%-3.7% on RE. However, with less data (eg, MTSamples, MIMIC-III), LLaMA models show greater performance improvement compared to BERT, with 3.7%-4.5% higher F1 scores on NER and up to 12.5% higher on RE.

![](images/page_3_image_2.jpg)

Figure 1. (A) Overview of the study workflow, including entity and relation types in the dataset. (B) Examples of instructions for NER and RE, using a unified format with span tags to highlight all entities and modifiers. (C) The GUI of Kiwi online demo. Abbreviations: i2b2, Informatics for Integrating Biology and the Bedside; MIMIC-III, Medical Information Mart for Intensive Care; MTSamples, Transcribed Medical Transcription Sample Reports and Examples; UTP, UT Physicians.

To explore the performance of LLaMA and BERT in lowresource settings, we conducted dataset-specific fine-tuning by training 2 models—LLaMA-3-70B and BERT—separately on the MTSamples and MIMIC-III datasets. Each model was fine-tuned exclusively on either MTSamples or MIMIC-III, then evaluated across all 4 test sets. Based on the results in Figure 2, where LLaMA-3-70B demonstrated superior performance across datasets, we prioritized using this model for these experiments. Our findings show that LLaMA-3-70B consistently outperformed BERT across datasets in these low-resource scenarios, as shown in [Tables S3 and S4](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data).

## Cross-institution generalizability

We evaluated LLaMA models and BERT on cross-institution data using the i2b2 dataset from Partners Healthcare and Beth Israel Deaconess. As shown in Figure 2, LLaMA-3-70B outperformed BERT by over 7% on NER and 4% on RE, demonstrating the superior generalizability of LLaMA models. Please note that the performance of the BERT model on the i2b2 dataset in our study is lower than previously reported results, primarily due to 2 factors: (1) we used an expanded annotation schema with 4 main entity types, increasing task complexity and (2) our model was evaluated in a zero-shot setting, trained without i2b2 dataset. In contrast, prior studies such as Si et al. trained and tested within the i2b2 dataset.17 When evaluated in-domain (eg, on UTP), our BERT model achieves strong performance (F1 ¼ 0.921).

![](images/page_4_chart_2.jpg)

Figure 2. Exact F1 scores of LLaMA-2, LLaMA-3, and BERT on NER and RE across 3 datasets and cross-institution generalizability test results on unseen dataset (i2b2).

Table 2. Resource consumption comparison across different models using NVIDIA A100 80GB GPU.

<table><tr><td></td><td>LLaMA2-7B</td><td>LLaMA2-13B</td><td>LLaMA2-70B</td><td>LLaMA3-8B</td><td>LLaMA3-70B</td><td>BERT</td></tr><tr><td colspan="7">Memory usage (GB)</td></tr><tr><td>Train</td><td>12.7</td><td>17.4</td><td>57.6</td><td>32.4</td><td>66.3</td><td>21.3</td></tr><tr><td>Testa</td><td>72.8</td><td>72.9</td><td>146.9</td><td>72.7</td><td>145.9</td><td>65.7</td></tr><tr><td colspan="7">Total GPU hours (h)</td></tr><tr><td>Train</td><td>41.7</td><td>71.2</td><td>320.2</td><td>38.6</td><td>273.5</td><td>96.8</td></tr><tr><td>Testª</td><td>0.5</td><td>0.9</td><td>2.2</td><td>0.4</td><td>2.2</td><td>0.08</td></tr><tr><td colspan="7">GPU hours per epoch (h)</td></tr><tr><td>Train</td><td>20.85</td><td>35.6</td><td>160.1</td><td>19.3</td><td>136.75</td><td>4.84</td></tr><tr><td colspan="7">Energy consumption (kWh)</td></tr><tr><td>Train</td><td>15.22</td><td>27.98</td><td>125.21</td><td>13.16</td><td>101.21</td><td>15.7</td></tr><tr><td>Testa</td><td>0.19</td><td>0.36</td><td>0.86</td><td>0.14</td><td>0.81</td><td>0.03</td></tr><tr><td colspan="7">Carbon emissions (kg CO₂)</td></tr><tr><td>Train</td><td>5.94</td><td>10.91</td><td>48.83</td><td>5.13</td><td>39.47</td><td>6.12</td></tr><tr><td>Testa</td><td>0.08</td><td>0.14</td><td>0.33</td><td>0.06</td><td>0.32</td><td>0.01</td></tr></table>

Training: 1413 documents; Test: 175 documents.

a 70B models need 2 A100 80GB GPUs for testing.

Abbreviations: i2b2, Informatics for Integrating Biology and the Bedside; MIMIC-III, Medical Information Mart for Intensive Care; MTSamples, Transcribed Medical Transcription Sample Reports and Examples; UTP, UT Physicians.

## Computational resources and throughput

We compared the computational resources and throughput of BERT, LLaMA-2, and LLaMA-3 using NVIDIA A100 80GB GPUs (Tables 2 and 3). Fine-tuning was conducted with 1 GPU for BERT and the LLaMA. For inference, BERT and the 7B, 8B, and 13B LLaMA models used 1 GPU, whereas the 70B models required 2 GPUs. Results show notable tradeoffs between performance and computational efficiency across model sizes.

## Memory usage

Memory requirements increase substantially with model size. The 70B versions of LLaMA-2 and LLaMA-3 required 58-66 GB for training and 146 GB for inference, while BERT used only 21.3 and 65.7 GB, respectively. The 7B and 8B LLaMA models showed comparable memory efficiency to BERT, with training memory usage between 12.7 and 32.4 GB. Notably, during training, LLaMA models utilize low-rank adaptation (LoRA), which reduces memory requirements compared to inference, where LoRA is not applied. This difference makes the memory needed for fine-tuning significantly lower than that required for inference. Additionally, these memory usages are heavily influenced by batch sizes; the current setup is optimized for best model performance.

## Energy consumption and carbon emission

Energy consumption varied widely across models, with larger models requiring substantially more resources. LLaMA-70B models were the most energy-intensive during training, using 101-125 kWh and producing 39-49 kg of $\mathrm{CO}_{2}.$ Smaller LLaMA models and BERT were more efficient, using 13-28 kWh and 5-11 kg of $\mathrm { C O } _ { 2 } .$ For inference, BERT was highly efficient at 0.03 kWh, while LLaMA models ranged from 0.14 kWh (LLaMA-3-8B) to 0.86 kWh (LLaMA-2-70B).

## Training and inference throughput

Training and inference throughputs varied substantially across models and datasets as shown in Table 3. LLaMA-3-8B had the fastest training time at 38.6 GPU hours, while BERT required 96.8 GPU hours. Bidirectional encoder representations from transformers’ longer training time can be attributed to its need for 20 training epochs, compared to only 2 epochs for LLaMA models. This difference is reflected in GPU hours per epoch: BERT stands out with a particularly low requirement of 4.84 GPU hours per epoch, whereas LLaMA2-7B and LLaMA3-8B require 20.85 and 19.3, respectively. However, LLaMA-70B models took much longer, requiring 273.5-320.2 GPU hours. Dataset characteristics such as note length impacted the training time; for example, MIMIC-III (2106 tokens) took significantly more time per note than MTSamples (603 tokens). Bidirectional encoder representations from transformers outperformed all LLaMA models in inference, processing notes 5-28 times faster. Among LLaMA models, LLaMA-3-8B was quickest, while the 70B models were slowest. These findings highlight a tradeoff: larger LLaMA models offer higher accuracy but are slower, while BERT is more efficient for time-sensitive applications.

Table 3. Training and test times, and processing throughputs across models and datasets.

<table><tr><td></td><td>LLaMA2-7B</td><td>LLaMA2-13B</td><td>LLaMA2-70Bª</td><td>LLaMA3-8B</td><td>LLaMA3-70Bª</td><td>BERT</td></tr><tr><td colspan="7">Total training time (h)</td></tr><tr><td>UTP</td><td>38.3</td><td>65.5</td><td>294.5</td><td>35.5</td><td>251.5</td><td>89.0</td></tr><tr><td>MTSamples</td><td>1.8</td><td>3.0</td><td>13.5</td><td>1.6</td><td>11.5</td><td>4.1</td></tr><tr><td>MIMIC-III</td><td>1.6</td><td>2.7</td><td>12.3</td><td>1.5</td><td>10.5</td><td>3.7</td></tr><tr><td colspan="7">Training GPU hours per epoch (h)</td></tr><tr><td>UTP</td><td>19.2</td><td>32.8</td><td>147.3</td><td>17.8</td><td>125.8</td><td>4.5</td></tr><tr><td>MTSamples</td><td>0.9</td><td>1.5</td><td>6.8</td><td>0.8</td><td>5.8</td><td>0.2</td></tr><tr><td>MIMIC-III</td><td>0.8</td><td>1.4</td><td>6.2</td><td>0.8</td><td>5.3</td><td>0.2</td></tr><tr><td colspan="7">Training time per note (s/note)</td></tr><tr><td>UTP</td><td>106.9</td><td>182.4</td><td>820.5</td><td>98.9</td><td>700.8</td><td>248.0</td></tr><tr><td>MTSamples</td><td>65.8</td><td>112.3</td><td>505.2</td><td>60.9</td><td>431.5</td><td>152.7</td></tr><tr><td>MIMIC-III</td><td>229.9</td><td>392.6</td><td>1,765.4</td><td>212.8</td><td>1507.9</td><td>533.7</td></tr><tr><td colspan="7">Total inference time (s)</td></tr><tr><td>UTP</td><td>725.7</td><td>1271.4</td><td>3009.2</td><td>582.1</td><td>2980.9</td><td>145.8</td></tr><tr><td>MTSamples</td><td>266.0</td><td>468.5</td><td>1157.9</td><td>232.4</td><td>1142.0</td><td>22.3</td></tr><tr><td>MIMIC-III</td><td>471.0</td><td>815.8</td><td>1998.6</td><td>406.9</td><td>2013.9</td><td>47.2</td></tr><tr><td>i2b2</td><td>398.8</td><td>695.4</td><td>1753.5</td><td>335.4</td><td>1786.2</td><td>81.6</td></tr><tr><td colspan="7">Inference timer per note (s/note)</td></tr><tr><td>UTP</td><td>14.5</td><td>25.4</td><td>60.2</td><td>11.6</td><td>59.6</td><td>2.9</td></tr><tr><td>MTSamples</td><td>5.3</td><td>9.4</td><td>23.2</td><td>4.6</td><td>22.8</td><td>0.4</td></tr><tr><td>MIMIC-III</td><td>18.8</td><td>32.6</td><td>79.9</td><td>16.3</td><td>80.6</td><td>1.9</td></tr><tr><td>i2b2</td><td>8.0</td><td>13.9</td><td>35.1</td><td>6.7</td><td>35.7</td><td>1.6</td></tr></table>

Average training note lengths: UTP: 978 tokens/note; MTSamples: 603 tokens/note; MIMIC-III: 2106 tokens/note. Average test note lengths: UTP: 1022 tokens/note; MTSamples: 655 tokens/note; MIMIC-III: 2086 tokens/note; i2b2: 822 tokens/note.

Abbreviations: i2b2, Informatics for Integrating Biology and the Bedside; MIMIC-III, Medical Information Mart for Intensive Care; MTSamples, Transcribed Medical Transcription Sample Reports and Examples; UTP, UT Physicians.

a 70B models need 2 A100 80GB GPUs for inference.

## Error analysis

Automatic and manual error analyses on LLaMA and BERT outputs across 4 datasets revealed a modest pattern: LLaMA-70B models tended to produce fewer false negatives (FNs), suggested by improved recall. While it slightly increased false positives (FPs), implying a marginal drop in precision. For instance, on the UTP dataset, LLaMA-70B reduced FN counts by 9.1% compared to BERT-base, but FP counts increased by 5.4%. These differences, based on raw error counts, suggest a tradeoff between recall and precision with model scaling.

Bidirectional encoder representations from transformers, while showing higher FN and FP rates, has fewer boundary errors, suggesting better accuracy in detecting text boundaries. Type errors were consistently low for all models, meaning entity types are effectively classified. Manual review of 40 randomly selected sentences per dataset revealed that approximately 7.5% of gold-standard annotations were missing entities that the models correctly identified. This finding underscores the potential of LLMs to support annotation pipelines by highlighting instances of likely human omission.

## Package implementation

To support real-world application, we created an open-source clinical IE tool, “Kiwi,” featuring our LLaMA-based and BERT-based models. Kiwi, available at [https://kiwi.clini-calnlp.org/](https://kiwi.clinicalnlp.org/), is Python-based and packaged as a Docker image for cross-platform compatibility. It includes a CPU version with BERT and a GPU version with both BERT and LLaMA models. Kiwi docker image supports batch processing, and an online demo with a GUI is also provided on the website for testing purposes (see Figure 3 for interface screenshots). Kiwi extracts medical entities and their relationships from user input, then converts the results into a JSON format readable by the frontend. For visualization, we use the BRAT annotation tool ([https://brat.nlplab.org/index.html](https://brat.nlplab.org/index.html)), which renders the extracted entities and relations as highlighted spans and labeled links for intuitive understanding. Kiwi’s source code is released under the MIT License and hosted at [https://github.com/BIDS-Xu-Lab/Kiwi-LLaMA](https://github.com/BIDS-Xu-Lab/Kiwi-LLaMA). Because the underlying LLaMA weights are governed by Meta’s noncommercial academic license, we distribute the fine-tuned checkpoints on request for research use via [https://kiwi.clinicalnlp.org/download/](https://kiwi.clinicalnlp.org/download/).

## Discussion

This study presents one of the first comprehensive evaluations of instruction-tuned LLMs for clinical IE tasks using diverse institutional datasets, comparing them with previous SOTA BERT models. We address several limitations in existing LLM-based clinical IE research: previous studies often focused on datasets with limited entity types and relation types,<sup>29,33</sup> used small corpora for evaluation,<sup>48</sup> and primarily tested on similar types of clinical texts.<sup>29,48</sup> By developing a broad, multi-institutional corpus including a wide range of medical contexts, entity types, and relation types, we offer a more comprehensive and generalized assessment of LLMs’ capabilities in real-world clinical IE scenarios.

![](images/page_6_image_2.jpg)

Figure 3. Screenshots of Kiwi’s Web Interface (A) and Command Line Interface (B).

Generative AI, especially LLMs, have gained immense popularity and have opened up vast potential across various industries. In health care, there is growing interest in utilizing LLMs to develop and implement IE systems that support both clinical research and practice. However, our study highlights that several challenges still impede the broad adoption of LLMs for clinical IE tasks. Despite their impressive performance, issues such as high computational costs and slow processing throughputs remain significant barriers. In the following sections, we discuss how to choose between LLMs and traditional deep learning approaches for clinical IE applications, factoring in performance, throughput requirements, and the availability of computational resources.

## Performance and generalizability

The consistent outperformance of LLaMA models, especially on the low-resource datasets (MTSamples and MIMIC-III) and on unseen dataset (i2b2), underscores their potential to address the critical challenge of variability in clinical documentation.49 This variability, stemming from factors such as local practices, specializations, and patient demographics, has hindered the widespread adoption of NLP solutions in health care. The ability of instruction-tuned LLaMA models to generalize effectively across these variations suggests a promising path toward more universally applicable clinical NLP tools.

However, it is important to note that while the performance gains are significant, they are not uniform across all tasks and datasets. When abundant annotated data are available at a health-care system (eg, UTP), the performance improvements of LLaMA are modest when compared with the BERT model (0.932 vs 0.921 in F1 for NER and 0.937 vs 0.898 in F1 for RE), suggesting that deep learning models like BERT remain competitive in this scenario. Considering the low cost and high throughput of BERT models, we would recommend BERT models over LLMs when substantial annotated training data is already available for the IE task. However, when annotated training data are limited to a health-care system (eg, the case of i2b2), LLMs could be considered first, as they show better generalizability, indicating less annotation is needed to build the IE system. This highlights the need for careful consideration of the specific use case and available data when selecting a model for deployment.

## Throughput

Our study highlights a significant difference in processing throughput between LLM-based and BERT-based systems, which is crucial for real-world clinical IE applications. In settings where real-time processing is required, such as during patient care, slow NLP systems are impractical as users cannot wait for delayed results. Similarly, in research environments handling millions of clinical notes, the lower processing throughput of LLMs makes them less feasible, even if they offer slightly better performance. Ultimately, the choice between LLM- and BERT-based systems must consider both performance and throughput, as the latter is often task-specific and essential in many clinical and research scenarios.

## Computing resources

The comparative analysis of computational requirements reveals important considerations for both inference and training. For inference deployment scenarios: (1) in high-resource settings with multiple NVIDIA A100 GPUs or better, LLaMA-3-70B offers the best performance; (2) in balanced settings with a single A100 GPU or equivalent, LLaMA-3-8B provides an attractive middle ground, achieving significant performance improvements; (3) for resource-constrained settings, BERT remains viable, requiring less resources while maintaining competitive performance on in-domain datasets. For training considerations, institutions have several options: (1) using parameter-efficient tuning on larger LLaMA models (70B) demands significant resources but achieves the best performance; (2) training smaller LLaMA models (7B/8B/13B) offers a balanced approach with competitive results; (3) traditional fine-tuning of BERT provides the most resourceefficient though with lower performance on cross-institutional data. For institutions with extensive computational resources, pretraining domain-specific models like Me-LLaMA represents another option, though this requires more, making it practical only for large-scale research environment.50 These tradeoffs underscore the importance of carefully matching computational capabilities with specific use case requirements.

![](images/page_7_image_2.jpg)

Figure 4. Recommendations for model choice for different tasks in different resource settings.

Based on these findings, we made some recommendations for model choice for different clinical IE tasks in different resource settings, summarized in Figure 4.

While our study focuses on fine-tuning, the pretraining cost of foundation models is also relevant. For instance, Meta reported that pretraining LLaMA-3-405B took 54 days on 16 000 H100 GPUs, representing a massive upfront resource investment. In contrast, BERT-base was pretrained in roughly 4 days using 16 Cloud TPUs. Although LLaMA-2/3-7B models are smaller, the relative cost gap remains large. This highlights the importance of amortizing pretraining costs across many downstream tasks. Unfortunately, exact figures for most models remain proprietary, limiting full transparency.

Another significant contribution of this study is to release the Kiwi package. To the best of our knowledge, Kiwi is the one of the first open-source clinical IE systems based on LLMs. Kiwi includes both our instruction-tuned LLaMAbased and BERT-based models, available in both CPU and GPU versions to accommodate the diverse computational resources of different health-care institutions. By offering different versions of models, Kiwi enables institutions to select the most appropriate model based on their specific needs, available resources, and use cases according to our suggestions. As a pioneering LLM-based clinical IE system, Kiwi represents a significant milestone in the application of generative AI to clinical IE. By making our system publicly available, we aim to accelerate research in LLM-based clinical IE by providing researchers with a ready-to-use framework. This will enable the medical NLP community to use our models directly, customize models upon our work, and develop more advanced clinical IE solutions.

While our study offers valuable insights into the potential of LLMs for clinical IE, future research should explore knowledge distillation techniques to create smaller, more efficient models better suited to resource-constrained health-care settings.<sup>51,52</sup> Continual training on institution-specific data may also enhance model performance by adapting to local documentation styles and terminology.

Several limitations merit consideration. First, our IE approach operates at the sentence level, which may not fully utilize LLMs’ ability to process longer sequences. Future work could explore section- or document-level modeling to capture more complex intersentence relationships. Second, we used LLaMA-2/3 models not pretrained on medical text; instruction-tuning domain-specific LLMs (eg, Me-LLaMA<sup>50</sup>) may yield improved performance. Third, moderate interannotator agreement (75.4%-82.5%) may have introduced noise, particularly in relation extraction, though LLaMA models remained robust. Lastly, our cross-institutional dataset, while diverse, is geographically limited to the Boston area, potentially affecting generalizability. Although i2b2 notes and MIMIC-III are both under data use agreements, we cannot rule out their potential inclusion in LLM pretraining via unofficial sources. MTSamples.com (the website hosting the MTSamples dataset) is included in the Common Crawl listing, which was heavily weighted within LLM training sets. We therefore acknowledge the possible limitation to our evaluation in that all non-UTP datasets were likely included in developing the base LLM models.

## Conclusion

In summary, our evaluation demonstrates that instructiontuned LLaMA models hold significant promise for clinical IE tasks, particularly in challenging low-resource and cross-institution scenarios. The empirical results indicate that LLaMA models can achieve notable improvements in both NER and RE compared to traditional BERT-based systems. However, these gains come with increased computational costs and slower processing speeds—a tradeoff that healthcare institutions must consider when integrating such technologies into real-world applications.

Model selection should balance performance, generalizability, throughput, and resource constraints. For environments with abundant annotated data and limited computational resources, BERT-based approaches remain a competitive option. Conversely, in settings where data are scarce or generalizability across diverse clinical narratives is crucial, LLaMA models offer a compelling alternative despite their higher resource consumption.

To bridge the gap between research and practice, we have released the Kiwi package, which provides both LLaMAbased and BERT-based clinical IE solutions. By making Kiwi publicly accessible, we aim to facilitate further innovation and adoption of advanced NLP techniques in the clinical domain, ultimately contributing to more efficient and accurate health-care data processing. Future directions include model distillation and domain-specific pretraining to improve efficiency and applicability in diverse settings.

## Author contributions

Y.H. and H.X. contributed to the conception and design of the study. Y.H. and X.Z. performed the experiments and analyzed the data. Y.Z. led the data annotation. Y.H., Q.C., X.Z., C.S., and H.X. contributed to the interpretation of the results. Y.H., V.J., and J.H. contributed to the development of the Kiwi package. Y.H., J.H., V.J., V.K., and R.L.W. contributed to the interface development. Y.H., Q.C., X.Z, X.J, K.R., V.K., C.S., and H.X. drafted the manuscript and revised it. All authors approved the final version of the manuscript and agreed to be accountable for all aspects of the work.

## Supplementary material

[Supplementary material](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf213#supplementary-data) is available at [Journal of the American Medical Informatics Association](https://academic.oup.com/jamia) online.

## Funding

This work was supported by the National Institute on Aging grant numbers RF1AG072799, R01AG080429, and R01AG078154.

## Conflicts of interest

The authors have no competing interests to declare.

## Data availability

The MTSamples dataset can be directly accessed on our GitHub repository. For the MIMIC-III and 2010 i2b2 datasets, we are providing entity offsets and texts without the original text files on our GitHub repository. Researchers can obtain the original text files from their official websites. The Kiwi codebase and annotation guidelines are publicly available under the Apache 2.0 License at our GitHub repository: [https://github.com/BIDS-Xu-Lab/Kiwi-LLaMA](https://github.com/BIDS-Xu-Lab/Kiwi-LLaMA). The Kiwi tool, including the fine-tuned models, is available upon request via the official Kiwi website: [https://kiwi.clinicalnlp.org/](https://kiwi.clinicalnlp.org/). For the base language model, we use Meta’s Llama 3 model, which is released under the Meta Llama 3 Community License: [https://www.llama.com/llama3/license/](https://www.llama.com/llama3/license/).

## References

1. Gopal G, Suter-Crazzolara C, Toldo L, Eberhardt W. Digital transformation in healthcare—architectures of present and future information technologies. Clin Chem Lab Med. 2019;57:328-335. [https://doi.org/10.1515/cclm-2018-0658](https://doi.org/10.1515/cclm-2018-0658)

2. Bhavnani SP, Parakh K, Atreja A, et al. 2017 roadmap for innovation—ACC health policy statement on healthcare transformation in the era of digital health, big data, and precision health. J Am Coll Cardiol. 2017;70:2696-2718. [https://doi.org/10.1016/j.jacc.2017.10.018](https://doi.org/10.1016/j.jacc.2017.10.018)

3. Zhu R, Tu X, Huang J. Using deep learning based natural language processing techniques for clinical decision-making with EHRs. In: Dash S, Acharya BR, Mittal M, Abraham, A, Kelemen, A, eds. Deep Learning Techniques for Biomedical and Health Informatics. Vol. 68. Springer International Publishing; 2020: 257-295.

4. Zhang Z, Wang B, Ahmed F, et al. The five Ws for information visualization with application to healthcare informatics. IEEE Trans Vis Comput Graph. 2013;1911:1895-1910. [https://doi.org/10.1109/TVCG.2013.89](https://doi.org/10.1109/TVCG.2013.89) 24029909

5. Sheikhalishahi S, Miotto R, Dudley JT, et al. Natural language processing of clinical notes on chronic diseases: systematic review. JMIR Med Inform. 2019;7:e12239. [https://doi.org/10.2196/12239](https://doi.org/10.2196/12239)

6. Bose P, Srinivasan S, Sleeman WC IV, et al. A survey on recent named entity recognition and relationship extraction techniques on clinical texts. Appl Sci. 2021;11:8319.

7. Nasar Z, Jaffry SW, Malik MK. Named entity recognition and relation extraction: state-of-the-art. ACM Comput Surv. 2022;54:1-39. [https://doi.org/10.1145/3445965](https://doi.org/10.1145/3445965)

8. Kreimeyer K, Foster M, Pandey A, et al. Natural language processing systems for capturing and standardizing unstructured clinical information: a systematic review. J Biomed Inform. 2017;73:14-29. [https://doi.org/10.1016/j.jbi.2017.07.012](https://doi.org/10.1016/j.jbi.2017.07.012)

9. Uzuner O, € South BR, Shen S, DuVall SL. 2010 i2b2/VA challenge on concepts, assertions, and relations in clinical text. J Am Med Inform Assoc. 2011;18:552-556. [https://doi.org/10.1136/amiajnl-2011-000203](https://doi.org/10.1136/amiajnl-2011-000203)

10. Uzuner O, Bodnari A, Shen S, et al. Evaluating the state of the art in coreference resolution for electronic medical records. J Am Med Inform Assoc. 2012;19:786-791. [https://doi.org/10.1136/amiajnl-2011-000784](https://doi.org/10.1136/amiajnl-2011-000784)

11. Uzuner O, € Solti I, Cadag E. Extracting medication information from clinical text. J Am Med Inform Assoc. 2010;17:514-518. [https://doi.org/10.1136/jamia.2010.003947](https://doi.org/10.1136/jamia.2010.003947)

12. Uzuner O, € Goldstein I, Luo Y, Kohane I. Identifying patient smoking status from medical discharge records. J Am Med Inform Assoc. 2008;15:14-24. [https://doi.org/10.1197/jamia.M2408](https://doi.org/10.1197/jamia.M2408)

13. Uzuner O. € Recognizing obesity and comorbidities in sparse data. J Am Med Inform Assoc. 2009;16:561-570. [https://doi.org/10.1197/jamia.M3115](https://doi.org/10.1197/jamia.M3115)

14. Sun W, Rumshisky A, Uzuner O. Evaluating temporal relations in clinical text: 2012 i2b2 challenge. J Am Med Inform Assoc. 2013;20:806-813. [https://doi.org/10.1136/amiajnl-2013-001628](https://doi.org/10.1136/amiajnl-2013-001628)

15. Henry S, Buchan K, Filannino M, Stubbs A, Uzuner O. 2018 n2c2 shared task on adverse drug events and medication extraction in electronic health records. J Am Med Inform Assoc. 2020;27:3-12. [https://doi.org/10.1093/jamia/ocz166](https://doi.org/10.1093/jamia/ocz166)

16. Wang Y, Fu S, Shen F, et al. The 2019 n2c2/ohnlp track on clinical semantic textual similarity: overview. JMIR Med Inform. 2020;8: e23375. [https://doi.org/10.2196/23375](https://doi.org/10.2196/23375)

17. Si Y, Wang J, Xu H, Roberts K. Enhancing clinical concept extraction with contextual embeddings. J Am Med Inform Assoc. 2019;26:1297-1304. [https://doi.org/10.1093/jamia/ocz096](https://doi.org/10.1093/jamia/ocz096)

18. Alsentzer E, Murphy J, Boag W, et al. Publicly available clinical BERT embeddings. arXiv, arXiv:1904.03323, 2019, preprint: not peer reviewed.

19. Wang Y, Wang L, Rastegar-Mojarad M, et al. Clinical information extraction applications: a literature review. J Biomed Inform. 2018;77:34-49. [https://doi.org/10.1016/j.jbi.2017.11.011](https://doi.org/10.1016/j.jbi.2017.11.011)

20. Yang J, Jin H, Tang R, et al. Harnessing the Power of LLMs in Practice: A Survey on ChatGPT and Beyond. ACM Trans Knowl Discov Data. 2024;186:1-32. [10.1145/3649506](https://doi.org/10.1145/3649506)

21. Hadi MU, Al-Tashi Q, Qureshi R, et al. Large language models: a comprehensive survey of its applications, challenges, limitations, and future prospects. arXiv, arXiv:23589741, 2024, preprint: not peer reviewed.

22. Myers D, Mohawesh R, Chellaboina VI, et al. Foundation and large language models: fundamentals, challenges, opportunities, and social impacts. Cluster Comput. 2024;27:1-26. [https://doi.org/10.1007/s10586-023-04203-7](https://doi.org/10.1007/s10586-023-04203-7)

23. Zhang R, Guo J, Chen L, Fan Y, Cheng X. A review on question generation from natural language text. ACM Trans Inf Syst. 2022;40:1-43. [https://doi.org/10.1145/3468889](https://doi.org/10.1145/3468889)

24. Chen Q, Hu Y, Peng X, et al. Benchmarking large language models for biomedical natural language processing applications and recommendations. Nat Commun. 2025 Apr 6;16(1):3280.

25. Hu Y, Chen Q, Du J, et al. Improving large language models for clinical named entity recognition via prompt engineering. J Am Med Inform Assoc. 2024;31:1812-1820. [https://doi.org/10.1093/jamia/ocad259](https://doi.org/10.1093/jamia/ocad259)

26. Liu Y, Han T, Ma S, et al. Summary of ChatGPT-related research and perspective towards the future of large language models. Meta Radiol. 2023;1:100017. [https://doi.org/10.1016/j.metrad.2023.100017](https://doi.org/10.1016/j.metrad.2023.100017)

27. Liu F, Zheng L, Hongjian Z, et al. Large language models are poor clinical decision-makers: a comprehensive benchmark. arXiv, arXiv:24306315, 2024, preprint: not peer reviewed.

28. Dagdelen J, Dunn A, Lee S, et al. Structured information extraction from scientific text with large language models. Nat Commun. 2024;15:1418. [https://doi.org/10.1038/s41467-024-45563-x](https://doi.org/10.1038/s41467-024-45563-x)

29. Goel A, Gueta A, Gilon O, et al. LLMs accelerate annotation for medical information extraction. In: Machine Learning for Health (ML4H). PMLR; 2023:82–100.

30. Richter-Pechanski P, Seiferling M, Kiriakou C, et al. Medication information extraction using local large language models. medRxiv, 2025, preprint: not peer reviewed.

31. Hsu E, Ugbala M, Kookal KK, et al. Synthesized annotation guidelines are knowledge-lite boosters for clinical information extraction. arXiv, arXiv: 2504.02871, 2025, preprint: not peer reviewed.

32. Keloth VK, Hu Y, Xie Q, et al. Advancing entity recognition in biomedicine via instruction tuning of large language models. Bioinformatics. 2024;40:btae163. [https://doi.org/10.1093/bioinfor-matics/btae163](https://doi.org/10.1093/bioinformatics/btae163)

33. Andrew JJ, Vincent M, Burgun A, Garcelon N. Evaluating LLMs for temporal entity extraction from pediatric clinical text in rare diseases context. In: Proceedings of the First Workshop on Patient-Oriented Language Processing (CL4Health)@ LREC-COLING. ELRA and ICCL. 2024:145-152.

34. Fornasiere R, Brunello N, Scotti V, Carman MJ. Medical information extraction with large language models. In: Proceedings of the 7th International Conference on Natural Language and Speech Processing (ICNLSP 2024). Association for Computational Linguistics; 2024:1-10.

35. Sousa S, Jantscher M, Kroll € M, Kern R. Large language models for electronic health record de-identification in English and German. Information. 2025;16:112. [https://doi.org/10.3390/info16020112](https://doi.org/10.3390/info16020112)

36. Wiest IC, Leßmann M-E, Wolf F, et al. Deidentifying medical documents with local, privacy-preserving large language models: the LLM-anonymizer. NEJM AI. 2025;2(4):477-488. [https://doi.org/10.1056/AIdbp2400537](https://doi.org/10.1056/AIdbp2400537)

37. Hsu E, Roberts K. LLM-IE: a python package for biomedical generative information extraction with large language models. JAMIA Open. 2025;8:ooaf012. [https://doi.org/10.1093/jamiaopen/ooaf012](https://doi.org/10.1093/jamiaopen/ooaf012)

38. Li J, Sun A, Han J, Li C. A survey on deep learning for named entity recognition. IEEE Trans Knowl Data Eng. 2020;34:50-70.

39. Zhou G, Su J, Zhang J, Zhang M. Exploring various knowledge in relation extraction. In: Proceedings of the 43rd Annual Meeting of the Association for Computational Linguistics (ACL’05). Association for Computational Linguistics; 2005: 427-434.

40. MTSamples—Medical transcription sample reports and examples. Accessed 25 Nov 2025. [https://www.mtsamples.com](https://www.mtsamples.com).

41. Johnson AEW, Pollard TJ, Shen L, et al. MIMIC-III, a freely accessible critical care database. Sci Data. 2016;3:160035-160039. [https://doi.org/10.1038/sdata.2016.35](https://doi.org/10.1038/sdata.2016.35)

42. Touvron H, Martin L, Stone K, et al. Llama 2: open foundation and fine-tuned chat models. arXiv, arXiv:2307.09288, 2023, pre-print: not peer reviewed.

43. Dettmers T, Pagnoni A, Holtzman A, Zettlemoyer L. Qlora: efficient finetuning of quantized LLMs. Adv Neural Inf Process Syst. 2024;36:10088–10115.

44. Wolf T, Debut L, Sanh V, et al. Huggingface’s transformers: stateof-the-art natural language processing. arXiv, arXiv:1910.03771, 2019, preprint: not peer reviewed.

45. Kwon W, et al. Efficient memory management for large language model serving with paged attention. In: Proceedings of the 29th Symposium on Operating Systems Principles. ACM; 2023: 611-626.

46. Gu Y, Tinn R, Cheng H, et al. Domain-specific language model pretraining for biomedical natural language processing. ACM Trans Comput Healthcare. 2022;3:1-23. [https://doi.org/10.1145/3458754](https://doi.org/10.1145/3458754)

47. U.S. Energy Information Administration. How much carbon dioxide is produced per kilowatt hour of U.S. electricity generation? 2020. Accessed 25 Nov 2025. [https://www.eia.gov/tools/faqs/faq.php? id=74&t=11](https://www.eia.gov/tools/faqs/faq.php?%20id=74&t=11).

48. Agrawal M, Hegselmann S, Lang H, et al. Large language models are few-shot clinical information extractors. arXiv, arXiv:2205.12689, 2022, preprint: not peer reviewed.

49. Kannampallil TG, Schauer GF, Cohen T, Patel VL. Considering complexity in healthcare systems. J Biomed Inform. 2011; 44:943-947. [https://doi.org/10.1016/j.jbi.2011.06.006](https://doi.org/10.1016/j.jbi.2011.06.006)

50. Xie Q, Chen Q, Chen A, et al. Me LLaMA: foundation large language models for medical applications. arXiv, arXiv:2402.12749, 2024, preprint: not peer reviewed.

51. Latif E, Fang L, Ma P, et al. Knowledge distillation of LLM for automatic scoring of science education assessments. arXiv, arXiv:2312.15842, 2024, preprint: not peer reviewed.

52. Xu X, Li M, Tao C, et al. A survey on knowledge distillation of large language models. arXiv, arXiv:2402.13116, 2024, preprint: not peer reviewed.