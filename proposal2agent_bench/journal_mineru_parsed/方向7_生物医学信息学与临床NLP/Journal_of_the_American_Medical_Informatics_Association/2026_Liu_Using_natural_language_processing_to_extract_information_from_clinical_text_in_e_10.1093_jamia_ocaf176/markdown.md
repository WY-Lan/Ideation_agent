Review

# Using natural language processing to extract information from clinical text in electronic medical records for populating clinical registries: a systematic review

**Leibo Liu, PhD**�**,**<strong><sup>1</sup></strong>**, Victoria Blake, MSc**<strong><sup>1</sup></strong>**, Matthew Barman, BASC**<strong><sup>1</sup></strong>**, Blanca Gallego , PhD**<strong><sup>1</sup></strong>, **Timothy Churches, MPhil**<strong><sup>2</sup></strong>**, Georgina Kennedy, PhD**<strong><sup>2,3</sup></strong>**, Sze-Yuan Ooi, MD**<strong><sup>4,5</sup></strong>, **Geoffrey P. Delaney, MD, PhD**<strong><sup>2,3</sup></strong>**, Louisa Jorm , PhD**<strong><sup>1</sup></strong>

<sup>1</sup>Centre for Big Data Research in Health, University of New South Wales, Sydney, NSW 2052, Australia, <sup>2</sup>Ingham Institute for Applied Medical Research, Liverpool, NSW 2170, Australia, <sup>3</sup>South Western Sydney Clinical School, University of New South Wales, Sydney, NSW 2052, Australia, <sup>4</sup>School of Clinical Medicine, University of New South Wales, Sydney, NSW 2052, Australia, <sup>5</sup>Prince of Wales Hospital, Randwick, NSW 2031, Australia

�Corresponding author: Leibo Liu, PhD, Centre for Big Data Research in Health, University of New South Wales, Level 2, AGSM Building (G27), Sydney, Kensington, NSW 2052, Australia (leibo.liu@unsw.edu.au)

## Abstract

**Objective:** Clinical registries advance healthcare by tracking patient outcomes and intervention safety. Manually extracting information from clinical text for registries is labor- and resource-intensive and often inaccurate. Therefore, this systematic review aims to evaluate the use and effectiveness of natural language processing (NLP) methods in extracting information from clinical text for populating clinical registries.

**Materials and Methods:** PubMed, Embase, Scopus, Web of Science, and ACM Digital Library were systematically searched. Studies were included if they used NLP techniques to populate clinical registries. The extracted data included details of the registry, the clinical text, the registry data elements extracted, the NLP methods used, and how their performance was evaluated.

**Results:** Fifteen articles were included in the review. Since 2020, the use of NLP methods for extracting information to populate clinical registries has been increasing steadily. Initially, rule-based NLP methods dominated the field, but machine learning-based approaches have gradually gained popularity. However, only one of the included studies employed generative large language models (LLMs). The diversity of clinical text and extracted data elements posed challenges to the generalizability of the NLP methods.

**Conclusion:** To date, the application of NLP methods to clinical text for populating clinical registries has been limited in both the number of published studies and the scope of implementation. The NLP methods used thus far face significant challenges in effectively managing the complexity and diversity of clinical text and data elements. Moreover, the performance of the NLP methods varied significantly. This review underscores the need for a robust and adaptable NLP framework. Generative LLMs may provide direction for future research, but their use must account for challenges such as accuracy, cost, privacy, and limited supporting evidence.

**Key words:** clinical registries; natural language processing; information extraction; electronic medical records; clinical text.

## Introduction

Clinical registries are organized systems to systematically and comprehensively collect, store, and analyze valuable, real-world, and uniform patient data on an ongoing basis to evaluate patient diagnosis, treatment, and outcomes of a particular disease, condition, or exposure.<sup>1</sup> Unlike electronic medical records (EMRs), which are primarily created for individual patient care, clinical registries play an important role in improving the quality of patient care, supporting research, guiding clinical practice, reducing healthcare costs, and providing information to support healthcare policy and regulation.<sup>2–6</sup> By providing a comprehensive repository of patient information, clinical registries enable healthcare providers to track disease characterization, monitor treatment effectiveness,<sup>8,9</sup> and identify areas for improvement in patient c<sub>are</sub>.10,11 By leveraging EMR data, clinical registries can efficiently gather real-world clinical information without duplicating data collection efforts. Figure 1 illustrates the relationship between EMRs and clinical registries.

Clinical text is ubiquitous in EMRs, as it serves as an important communication channel between healthcare providers.<sup>12,13</sup> Up to 80% of the content of EMRs consists of unstructured data, including clinical text.<sup>14</sup> This contains detailed and nuanced information about patient care that is often not captured in structured data.<sup>15</sup> Significant patient information that could be of value for populating clinical registries, such as social determinants, symptoms, conditions, interventions, brief medical history, disease history, and medication history, remains locked within clinical text.1<sup>2</sup>,1<sup>6</sup>,1<sup>7</sup> Clinical registry population typically involves a pipeline that transforms clinical text into coded, structured variables aligned with predefined registry data elements (eg, diagnosis, procedure date, or outcome status), as illustrated in Figure 2.

![](images/page_1_image_2.jpg)

Figure 2. From raw clinical text to curated registry fields: a conceptual transformation pipeline with a human-in-the-loop mechanism. Expert feedback can be used to refine extraction performance iteratively.

Manually extracting relevant information from clinical text has been widely used to create and maintain clinical registries. However, this is expensive, labor-intensive, timeand resource-consuming, and prone to human error.17–20 Some studies report that the human error rate is over 28% and the inter-rater reliability is variable.<sup>20–22</sup> By addressing the challenges of manual data extraction from large volumes of clinical text, natural language processing (NLP) has significant potential for constructing clinical registries. While NLP has been broadly applied in other clinical domains, such as case detection and event extraction,<sup>23,24</sup> populating clinical registries presents a distinct set of informatics challenges that go beyond general information extraction. Transforming narrative text to populate registry fields typically requires processing large-scale clinical text spanning extended timeframes, extracting a wide range of heterogeneous data elements at a high level of granularity, and ensuring that information remains current through continuous updates. These demands introduce complexities related to scalability, consistency, and longitudinal integration of extracted data.

Over the past decade, NLP techniques have evolved from hand-crafted rules to the realm of large language models (LLMs). Several NLP information extraction methods have been adapted for populating clinical registries.<sup>25–27</sup> However, this is challenging. Rule-based NLP methods require domain experts to manually curate comprehensive rules for capturing all possible linguistic expressions,<sup>26</sup> while the effectiveness of machine learning-based NLP methods relies on the quality and quantity of annotated datasets. Clinical registries often contain dozens of data elements,<sup>18</sup> making preparing sufficient annotated data a significant challenge. Recently, generative LLMs have emerged as a promising solution, providing the ability to populate clinical registries and potentially reducing the need for annotated data.<sup>28</sup>

Several systematic reviews have been conducted to review information extraction methods from clinical text for case detection of specific conditions,<sup>16,29–31</sup> provide an overview of specific registries,<sup>32–34</sup> review the impact of registries on healthcare quality,<sup>35–37</sup> examine the quality of registries,<sup>38,39</sup> or outline the usage of registries.<sup>40</sup> However, no reviews have specifically evaluated the use and effectiveness of NLP methods in extracting information from clinical text to populate clinical registries.

In this systematic review, we aimed to identify, evaluate, and summarize the current state of NLP for populating clinical registries, that is, fully automated extraction of new information from clinical text into specified structured registry fields. Specifically, we examine (1) the characteristics of clinical registries that have applied NLP methods, (2) the NLP methods used, (3) the accuracy and limitations of these methods, and (4) their reproducibility and real-world implementation. By aligning recent NLP advances with the complex demands of registry development, this review fills a critical gap and informs future efforts toward more scalable, efficient, and accurate population of clinical registries.

## Materials and methods

In this review, we followed the reporting guidelines of the Preferred Reporting Items for Systematic Reviews and Meta-Analyses (PRISMA) 2020 statement.<sup>41</sup> The main and abstract item checklists were reported in [Appendix S1](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data). The systematic review protocol was registered in PROSPERO (CRD42024536122).

## Eligibility criteria

We included studies that developed or applied NLP techniques to extract information from clinical text in EMRs for populating clinical registries and provided detailed information on model architecture and performance evaluation. Studies that did not use NLP as the main method for information extraction or solely validated existing NLP methods were excluded from this review. Additionally, we excluded studies that only used clinical registry data without focusing on populating registries. See [Appendix S2](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) for details of the inclusion and exclusion criteria.

## Information sources and search strategy

We searched 5 databases, including Embase, PubMed, Scopus, Web of Science, and ACM Digital Library, to identify all relevant articles. We restricted the search to English-language articles published from 1<sup>st</sup> January 2000 to 3<sup>rd</sup> June 2025 in peer-reviewed journals or conference proceedings. The search terms were grouped into 2 distinct sets, combined using the OR operator within each set and the AND operator across sets for each query. The first set of search terms related to the clinical registry and its synonyms and abbreviations, such as “clinical registry�,” “health registry�,” “patient registry�,” and “disease registry�.” The second set corresponded to the NLP techniques used for information extraction such as “natural language processing,” “deep learning,” “machine learning,” “artificial intelligence,” “neural network,” “text mining,” “computational linguistics,” “language model,” “LLM,” “RAG,” “retrieval-augmented generation,” “transformer,” “GPT,” and “ChatGPT.” The search terms were selected to be comprehensive to maximize the coverage of the articles. We searched for the title, abstract, and keywords fields only. The queries for each database are available in [Appendix S3](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data).

## Study selection

The search results were imported into the Covidence systematic review software. Any studies retrieved from citation searching were manually added to Covidence. The duplicates were automatically removed by the software using a matching algorithm that identifies records with overlapping metadata (ie, title, year, volume, and author).<sup>42</sup> Two independent reviewers evaluated the eligibility of screened studies through title and abstract review, as well as full-text review. Any conflicts were resolved through discussion between the 2 reviewers in scheduled consensus meetings, with the third senior reviewer making the final decision if necessary. During the title and abstract review, 61 out of 5673 studies required discussions. At the full text review stage, 10 out of 45 required discussions. All discrepancies were resolved through meetings between the 2 reviewers, without the need for a third reviewer’s adjudication.

## Data collection and data items

A customized data extraction form was developed based on the checklist for Critical Appraisal and Data Extraction for Systematic Reviews of Prediction Modelling Studies (CHARMS).<sup>43</sup> The data fields in the form included basic study information, data source characteristics, a description of the clinical registry, data elements extracted from clinical text, NLP method definitions, NLP algorithms used, model performance and evaluation, availability of research outcomes, and implementation. See [Appendix S4](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) for the data collection form, which was published in our Covidence project. Two reviewers independently extracted all the data fields for the included studies. Any discrepancies were resolved through inter-rater discussion in scheduled consensus meetings, with the third senior reviewer making the final decision if necessary.

To facilitate transparency and accessibility, we provided a supplementary spreadsheet (Supplementary\_consolidated\_ study\_information.xlsx) consolidating the extracted study information into a single table. This file is available as an [online supplement](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) in Excel format.

## Quality assessment

The risk of bias of the included studies was assessed using a customized tool, adapted from the Prediction Model Risk of Bias Assessment Tool (PROBAST),<sup>44</sup> modified to reflect NLP-specific considerations. See [Appendix S5](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) for details. The form utilized 12 questions to rate the risk of bias as high, low, or unsure across 4 domains: data, modeling, outcome, and reproducibility. It used the same extraction procedure as data collection.

## Research questions and data synthesis

Aligned with the aims of this review, we posed 4 main research questions and key areas for data synthesis (Box 1). Due to the substantial heterogeneity in clinical text sources, NLP methods, and extracted data elements across included studies, a meta-analysis was not conducted. Instead, we synthesized the findings from the included studies using a narrative synthesis approach, supported by tabulation and visualization, to identify evidence addressing the research questions.

## Results

Figure 3 illustrates the selection process for identifying eligible studies. We initially identified 10 036 studies for screening from the 5 selected databases and one from citation searching. After removing 4352 duplicates identified by Covidence and 11 duplicates identified manually, 5673 studies were screened. The title and abstract review led to the removal of 5628 studies and the retention of 45 studies for full-text review. After a full text review, we excluded 30 studies for the following reasons: (1) They were abstract only,<sup>45–60</sup> (2) NLP methods were not described,<sup>61–66</sup> (3) they did not populate clinical registries,<sup>67–72</sup> and (4) they were not peerreviewed.<sup>73,74</sup> The remaining 15 studies were included for data extraction in the review.

| Box1. Research questions and key areas for data synthesis. |
| --- |
| (1) What are the characteristics of clinical registries in the included studies? |
| • Summary of the patient cohort |
| • Overview of clinical text characteristics |
| • Description of clinical registry data elements extracted from clinical text |
| (2) What NLP approaches have been proposed to automate the population of clinical registries? |
| • Summary of annotated data used for model training |
| • Overview of the defined NLP methods |
| • Summary of NLP algorithms used |
| (3) What are the performance and limitations of these NLP approaches? |
| • Summary of evaluation methods |
| • Overview of evaluation metrics and scores |
| (4) What is the reproducibility and implementation status of these NLP approaches in real-world settings? |
| • Summary of the availability of data, source code, and trained models • Overview of implementation status in practice |

## Study characteristics

Table 1 summarizes the characteristics of the included studies. These studies were published between 2010 and 2025 and conducted in 7 countries: Australia, Canada, China, Germany, the Netherlands, Taiwan, and the United States. Most studies (53%, n ¼ 8) were published after 2020, and 53% (n ¼ 8) were conducted in the United States. The studies covered a wide range of medical fields. The 2 main clinical areas were oncology (40%, n ¼ 6), including intraductal papillary mucinous neoplasms (IPMNs), breast oncology, metastatic prostate cancer, lung cancer, and unspecified cancer, and orthopedics (13%, n ¼ 2), including spine surgery and anterior cruciate ligament reconstruction operations. Other clinical areas included cardiology, neurology, gynecology, ophthalmology, nephrology, and infectious diseases. The research data used by studies spanned from 1997 to 2023 and were retrieved from retrospective cohorts such as EMRs (46%, n ¼ 7), existing registries (46%, n ¼ 7), and COVID-19 patient data from the National Library of Medicine (NLM) (7%, n ¼ 1). Ten studies (67%) used data extracted from a single center, 4 studies (27%) used data from multiple centers, and one study did not provide this information.

## Study quality assessment

The study quality appraisal results are shown in Figure 4, which was created using the robvis tool.<sup>84</sup> Six studies showed a low overall risk of bias. Of the other studies, one (11%) had a high risk in 3 domains, 4 (44%) had a high risk in 2 domains, and 4 (44%) had a high risk in one domain. The key issues in the reproducibility domain were no availability of data (80%, n ¼ 12), no availability of source code (53%, n ¼ 8), and no availability of the trained model (87%, n ¼ 13), as shown in Figure 4B. In the “Data” domain, nearly half of the studies had a high risk of bias. Among these, either the sampling strategy or the ground truth dataset was not well reported. Although only one study had a high risk of bias in the “Outcome” domain, 73% (n ¼ 11) of the studies did not perform external validation on their methods. Almost all studies (93%, n ¼ 14) had a low risk of bias in the “Modelling” domain, except one study, which did not report the details of the modelling method. See [Appendix S6](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) for more details.

## Clinical text data used

Table 2 illustrates the characteristics of clinical text data used in the included studies. Two of the 15 studies did not specify which types of clinical text they used. Six studies (40%) extracted clinical registry data elements from pathology reports, 4 (27%) from surgical notes, 2 (13%) from clinical notes, one (7%) from outpatient visit notes, and one (7%) from case reports. Nearly all the clinical text data were in English except for 2 studies that used Chinese data and one study that used Dutch data. Twelve studies (80%) reported the number of clinical text documents in the research data cohort. The smallest dataset was 50 documents, and the largest one was 410 064. Only 2 studies mentioned the length of the clinical text documents.

## Clinical registry data elements extracted

As shown in Figure 5, the majority of extracted data elements across studies are categorical, with only one study extracting more numerical elements than categorical ones. Various data elements were extracted in different studies. For example, Tian et al.<sup>17</sup> extracted 56 data elements, primarily focused on patient demographics, disease history, family members, laboratory results, and image examination results. Raza et al.<sup>78</sup> extracted 44 data elements, including clinical factors and social determinants of health associated with infectious diseases. Tavabi et al.<sup>80</sup> extracted 18 data elements, which contain surgical procedures and devices and anatomical structures and injuries. Three studies only extracted one data element related to diagnosis and procedure.<sup>25,75,76</sup> In terms of data types, the number of categorical data elements varied across different studies, with the majority having a significant proportion of categorical data compared to numerical data. The lists of data elements of all the studies are shown in [Appendix S7](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data).

## NLP approaches

As shown in Table 3, the NLP methods of the included studies fell into 6 categories: rule-based (42%, n ¼ 5), text classification (27%, n ¼ 4), named entity recognition (NER) (20%, n ¼ 3), natural language inference (NLI) (7%, n ¼ 1), text mining (7%, n ¼ 1), and generative LLMs (7%, n ¼ 1).

![](images/page_4_image_3.jpg)

Figure 3. Study selection process in Covidence software.

For rule-based tasks, regular expressions (regex) were the main technique used to match and extract specific information from clinical text, based on manually defined patterns and keywords, often guided by domain knowledge bases.<sup>17,19,20,25,77</sup>

Text classification approaches assign predefined data elements to the given clinical text. The studies employed shallow classifiers for procedure extraction,<sup>75</sup> multi-task deep learning classification models for cancer characteristics,<sup>26</sup> ensemble models with a majority mechanism for anterior cruciate

Table 1. Study characteristics.

| Study | Country | Clinical registry | Study population | Number of sites data were extracted | Data timeframe | Patient cohort |
| --- | --- | --- | --- | --- | --- | --- |
| Al-Haddad et al. 201025 | United States | IPMNs database | Existing registry |  | January 2007- December 2007 | 5694 IPMNs patients |
| Davis et al. 201319 | United States | Multiple sclerosis database | Retrospective cohort |  | 1997-2013 | 5789 multiple sclerosis patients |
| Rastegar-Mojarad et al. 201775 | United States | Gynecology surgery registry | Existing registry | 1 | 1998-2014 | 7123 gynecology surgi- cal patients |
| Tian et al. 201917 | China | Chinese coronary artery | Existing registry | 15 | NI | 150 coronary artery dis- |
| Alawad et al. 202126 | United States | disease registry Cancer registry | Existing registry | 2 | 2004-2018 | ease patients NI |
| Percha et al. 202218 | United States | Breast oncology registry | Retrospective cohort |  | 2010-2020 | 7439 breast oncology patients |
| Cheung et al. 202320 | United States | Spine surgery registry | Retrospective cohort |  | 2013-2023 | NI |
| Macri et al. 202376 | Australia | Ophthalmic diseases registry | Retrospective cohort |  | 2019-2022 | NI |
| Barr et al. 202377 | Canada | Manitoba glomerular dis- eases registry | Retrospective cohort |  | 2002-2019 | 2278 kidney biopsy patients |
| Raza et al. 202378 | Canada | COVID-19 disease database | National Library of Medicine | NI | March 2022- June 2022 | 5000 COVID-19 patients |
| Bosch et al. 202379 | The Netherlands | Metastatic prostate cancer registry | Retrospective cohort | 3 | 2016-2021 | 11 494 mHSPC or CRPC patients |
| Tavabi et al. 202480 | United States | Registry of ACL recon- struction operations | Retrospective cohort |  | 2000 - 2021 | NI |
| Dai et al. 202481 | Taiwan | Taiwan Cancer Registry Center (TCRC) | Retrospective cohort |  | 2018 - 2020 | 507 lung cancer patients |
| Lee et al. 202482 | United States | The Society of Thoracic Surgeons (STS) Adult Cardiac Surgery registry (STS-ACS) | Retrospective cohort | 3 | 2011 - 2023 | 85 922 adult cardiac surgery patients |
| Mou et al. 202483 | Germany | Cancer registry | Retrospective cohort |  | NI | 50 breast cancer patients |

![](images/page_6_chart_2.jpg)

Figure 4. Study risk of bias assessment. (A) Domain-level judgments for each study. (B) Frequency of risk of bias concerns across studies. (C) Distribution of risk of bias judgments within each bias domain.

ligament (ACL) details,<sup>80</sup> and fine-tuned pretrained LLMs for adult cardiac surgery registry procedural elements.82

Named entity recognition involves identifying and classifying named entities in text into predefined categories and can be used to extract many entities. Various methods have been used by the included studies to extract clinical registry data elements, such as training a bespoke spaCy NER model to extract diagnosis information for an ophthalmic disease registry,<sup>76</sup> a transformer-based model for populating a COVID-19 disease registry,<sup>78</sup> and a hybrid neural symbolic system with weighted rules for lung cancer registry coding.<sup>81</sup>

Natural Language Inference (NLI), also known as textual entailment, determines the relationship between a premise and a hypothesis, which makes it suitable for information extraction applications. One study<sup>18</sup> applied several pre-trained NLI models to clinical, laboratory, and pathology notes to infer information about 43 different breast oncology registry fields.

Bosch et al.<sup>79</sup> embedded an existing text mining tool (CTcue)<sup>85</sup> into the NLP pipeline to replace manual data collection for populating disease-specific patient registries. The tool used a hybrid method that combined rules and machine learning algorithms to extract information from text.

Generative LLMs were explored for converting pathology reports to a structured data model using tailored prompts, enabling automatic population of the oncology registry. To improve performance, multiple prompting strategies, such as zero-shot, few-shot, and chain-of-thought methods were evaluated.

## Validation methods and evaluation metrics

Eleven of the included studies (73%) relied only on left-out test sets for internal validation, with no external validation. The evaluation metrics used in the studies were diverse. Recall (sensitivity) and F1 were the most common metrics, used by 8 studies (53%), followed by precision (positive pre-dictive value) (40%, n ¼ 6), accuracy (33%, n ¼ 5), specificity (20%, n ¼ 3), AUC (the area under the ROC curve) (7%, n ¼ 1), and NPV (negative predictive value) (7%, n ¼ 1). For generative LLMs, correctness and completeness were used to assess the quality of extracted outputs.

## NLP performance

Across studies, performance varied by NLP method, clinical domain, and text type. Rule-based methods achieved high performance in semi-structured text, particularly surgical notes in a spine surgery registry<sup>20</sup> (Accuracy: 98.9%). In contrast, studies applying machine learning classifiers to heterogeneous clinical notes showed more variable results, with micro F1-scores ranging from 45.5% to 94.9% and recall from 58.5% to 91.8%. A recent generative LLM approach<sup>83</sup> achieved high accuracy in populating a cancer registry. See Table 3 for more details on model performance.

## Reproducibility and implementation

We summarized the availability of research data, method source code, and trained models or rules to evaluate if the proposed NLP approaches could be reproduced or applied to other datasets for populating clinical registries. We also collected information about the implementation of the NLP approaches in real-world clinical practice settings. See [Appendix S8](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) for details. Only one study shared its data, which was COVID-19 data extracted from the NLM. Seven studies (47%) made their source code accessible, and 2 studies (13%) released the rules or trained models. Five studies (33%) reported implementation of their proposed NLP approaches to populate real-world clinical registries: the Chinese Coronary Artery Disease Registry,<sup>17</sup> the Manitoba Glomerular Diseases Registry,<sup>77</sup> a metastatic prostate cancer registry (CAPRI-3),<sup>79</sup> a registry of anterior cruciate ligament surgeries,<sup>80</sup> and the Taiwan Cancer Registry.<sup>81</sup>

## Discussion

This review is the first to evaluate the use and effectiveness of NLP methods for populating clinical registries from clinical text. By examining the characteristics of clinical registries using NLP methods, detailing the methods employed,

| Study | Clinical text type | Clinical text language | Number of clinical text documents | Length of clinical text | Methods used for data annotation | Domain experts for annotation | Number of Annotators | Inter-rater agreement (Kappa) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Al-Haddad et al. 201025 | Pathology reports | English | 165 000 | NI | Manual annotation | Yes | NI | NI |
| Davis et al. 201319 | Clinical notes | English | 5849 |  | Manual annotation | Yes | 3 | 0.96 |
| Rastegar-Mojarad et al. 201775 | Surgical notes | English | 7123 | NN | Existing annotated data | No | NA | NA |
| Tian et al. 201917 Alawad et al. | NI | Chinese | NI | NI | Manual annotation | Yes | 3 | NI |
| 202126 Percha et al. 202218 | Pathology reports | English | 410 064 |  | Manual annotation | Yes | NI | NI |
|  | Clinical notes Laboratory notes Pathology reports | English | NI | An average of 374 sentences | Automated annotation | No | NA | NA |
| Cheung et al. 202320 | Surgical notes | English | 31 502 | NI | Manual annotation | Yes | 3 | NI |
| Macri et al. 202376 | Outpatient visit | English | 33455 | NI | Manual annotation | Yes |  | NA |
| Barr et al. 202377 | notes Pathology reports | English | 2421 |  | Manual annotation | Yes | 1 | NA |
| Raza et al. 202378 | Case reports | English | 5000 |  | Manual annotation | Yes | 4 | 0.75 |
| Bosch et al. 202379 | NI Surgical notes | Dutch | NI |  | Manual annotation Manual annotation | Yes | NI | NI |
| Tavabi et al. 202480 |  | English | 15277 |  |  | Yes | 3 | NI |
| Dai et al. 202481 | Pathology and imaging reports | Chinese | 7378 | NI | Manual annotation | Unspecified | 4 | 0.84 |
| Lee et al. 202482 | Operative reports | English | 85 922 | An average of | Existing annotated | No | NI | NI |
| Mou et al. 202483 | Pathology reports | German | 50 | 170 words NI | data Manual annotation | Yes | NI | NI |

Table 2. Data characteristics of the included studies.

![](images/page_8_chart_2.jpg)

Categorical Numerical

Figure 5. Number of clinical registry data elements extracted from clinical text in each study, categorized by data type (orange bars represent categorical elements; gray bars represent numerical elements).

assessing their performance, and exploring their practical implementation, this review offers a comprehensive overview of NLP’s role in the development of clinical registries. It provides valuable insights to guide future research and inform practical applications in real-world settings.

Only 15 studies published since 2010 met our inclusion criteria, highlighting the limited application of NLP methods for populating clinical registries to date. However, this review identified a growing trend in the use of NLP methods for this task, particularly after 2020. This surge coincides with not only the broader adoption of EMRs,<sup>86</sup> increased availability of clinical text, and heightened interest and investment in AI-driven health research,87 but also advancements in NLP techniques, driven by the success of foundational LLMs such as BERT<sup>88</sup> and the emergence of generative LLMs such as ChatGPT.<sup>89</sup> While only one of the 15 included studies used generative LLMs, 3 (20%) employed foundational LLMs (eg, BERT, BioClinicalBERT) to extract clinical registry data elements from various clinical reports and notes.

This review highlights several methodological weaknesses that hinder the adaptation and effectiveness of NLP methods for populating clinical registries. Rule-based methods use regular expressions to match specific patterns or keywords for data element extraction from clinical text. However, this approach requires domain experts to manually curate a comprehensive set of rules according to the content and structure of clinical text. This is not only time-consuming and laborintensive but also lacks adaptability. Moreover, rule-based approaches can achieve a much lower recall compared to a relatively high precision,<sup>19,20</sup> which means that they might miss relevant information that does not match the predefined rules.

Text classification uses various feature extraction methods, such as n-grams, TF-IDF, doc2vec, BERT, and BioClinicalBERT, and different classifiers to categorize clinical text into data elements. Two studies<sup>75,80</sup> leveraged binary classifiers to extract data elements separately. However, training one model per data element was time- and resourceconsuming, making it unsuitable for extracting a large number of data elements. In contrast, Alawad et al. utilized a multi-task multi-class classifier to simultaneously extract 6 Nonetheless, text classification methods are not appropriate for extracting non-categorical data elements such as age, weight, admission date, and dosage.

Named entity recognition is a token-level classification task that aims to identify word spans for predefined entity types, but it does not inherently link these spans to standard classes or ontologies. Entity normalization is a crucial downstream step for achieving semantic interoperability in clinical registries. For example, in the case of tumor anatomic location sites, additional effort is required to code the extracted entities into 70 sites for secondary research use.26 This finding was also reported for an ophthalmic registry.<sup>76</sup>

The studies that used rules-based, text classification, or NER methods (12 studies in total, 80%) all relied heavily on manually annotated datasets. Studies using rule-based methods typically used hundreds of annotated clinical text documents, while the studies using supervised machine learning used thousands of annotated documents. The quality of labeled data determines the accuracy and quality of supervised machine learning models.<sup>90</sup> To get high-quality, welllabeled data, experienced domain experts need to follow a standard procedure for annotation. For instance, at least 2 independent raters should annotate the data using predefined guidelines, with a consensus process to resolve disagreements through discussion or involvement of a third rater if necessary. Consequently, the methods used in most of the included

(continued)

<table><tr><td colspan="7">Table 3. Natural language processing (NLP) approaches proposed by each study for populating clinical registries.</td></tr><tr><td>Study</td><td>NLP Method</td><td>Model algorithms</td><td>Annotated Corpus Size &amp; Configuration</td><td>Internal validation</td><td>External validation</td><td>Performance (% )b</td></tr><tr><td>Al-Haddad et al. 201025</td><td>Rule-based</td><td>Regular expression and additional algorithmic</td><td>NI</td><td>Non-random split</td><td>ND</td><td>Precision: 95.5 Sensitivity/recall: 97.5</td></tr><tr><td>Davis et al. 201319</td><td>Rule-based</td><td>Regular expression</td><td>Training: 899 Test: 4890</td><td>Random split</td><td>ND</td><td>Macro F1: 74.5 (49.0- 94.0)a Macro precision: 92.1 (87.0-99.0)a Macro sensitivity/recall:</td></tr><tr><td>Rastegar-Mojarad et al. 201775</td><td>Text classification</td><td>Naive Bayes, random for- est, SVM</td><td>NI</td><td>Random split Cross-validation</td><td>ND</td><td>(81.0-100.0)ª F1: 75.0-86.4 Precision: 64.1-80.2</td></tr><tr><td>Tian et al. 201917</td><td>Rule-based</td><td>Regular expression</td><td>NI</td><td>Random split</td><td>ND</td><td>Sensitivity/recall: 73.3-94.6 Accuracy: 93.29</td></tr><tr><td>Alawad et al. 202126</td><td>Text classification</td><td>MT-CNN</td><td>Training: 262 561 Validation: 65 626 Test: 81 877</td><td>Random split</td><td>ND</td><td>Macro F1: 58.5 Micro F1: 82.7</td></tr><tr><td>Percha et al. 202218</td><td>Natural language inference</td><td>Pretrained NLI language model</td><td>NA</td><td>No splitc</td><td>ND</td><td>Accuracy: 51.2</td></tr><tr><td>Cheung et al. 202320</td><td>Rule-based</td><td>Regular expression</td><td>Training: 100 Test: 100</td><td>Random split</td><td>ND</td><td>F1: 81.0 Precision: 91.9 Sensitivity/recall: 72.3 NPV: 99.1</td></tr><tr><td>Macri et al. 202376</td><td>NER</td><td>Spacy NER model</td><td>Training: 1538</td><td>Random split</td><td>ND</td><td>Accuracy: 98.9 Specificity: 99.8 F1: 81.3 Precision: 81.6</td></tr><tr><td>Barr et al. 202377</td><td>Rule-based</td><td>Regular expression</td><td>Training: 80</td><td>Random split</td><td>ND</td><td>Sensitivity/recall: 81.0 NI</td></tr><tr><td>Raza et al. 202378</td><td>NER</td><td>Transformer-BiLSTM-CRF</td><td>Test: 2511 Training: 3500 Test: 1500</td><td>Random split Cross-validation</td><td>Benchmark</td><td>F1: 94.9</td></tr><tr><td>Bosch et al. 202379</td><td>Text mining</td><td>Off-the-shelf NLP software (CTcue)</td><td>NA</td><td>Random split</td><td>datasets ND</td><td>Accuracy: 87.4</td></tr><tr><td>Tavabi et al. 202480</td><td>Text classification</td><td>SE-K, SE-E, BERT, and Ensemble model of these</td><td>Training: 800 Test: 200</td><td>Random split Cross-validation</td><td>Temporal</td><td>Sensitivity/recall: 97.9 (92.0-100.0)a Specificity: 97.1 (83.0- 100.0)a AUC: 97.6 (91.0-100.0)a</td></tr></table>

<table><tr><td>Study</td><td>NLP Method</td><td>Model algorithms</td><td>Annotated Corpus</td><td>Internal validation</td><td>External validation</td><td>Performance (%)b</td></tr><tr><td>Dai et al. 202481</td><td>NER</td><td>Rule-based and RoBERTa- BiLSTM-CRF</td><td>Size &amp; Configuration Training: 5902 Test: 1476</td><td>Random split</td><td>Temporal</td><td>Macro F1: 91.8 (85.6- 100.0)a Macro Precision: 92.5</td></tr><tr><td>Lee et al. 202482</td><td>Text classification</td><td>BioClinicalBERT</td><td>NI</td><td>Stratified by site, registry version</td><td>Temporal and geographic</td><td>(86.3-100.0)a Macro Sensitivity/recall: 91.1 (84.8-100.0)a F1:45.5 Precision: 46.2</td></tr><tr><td>Mou et al. 202483</td><td>Generative LLMs</td><td>Mixtral-8x7B and GPT-4</td><td>Training: 25 Test: 25</td><td>and procedure Random split</td><td>ND</td><td>Sensitivity/recall:47.0 Correctness: 95.0 Completeness: 97.0</td></tr><tr><td colspan="7">Abbreviations: AUC, the area under the Receiver Operating Characteristic (ROC) curve; BERT, Bidirectional Encoder Representations from Transformers; BiLSTM-CRF, bi-directional long short-term memory- conditional random field; LLMs, large language models; MT-CNN, multitask convolutional neural network; NA, not applicable; ND, not done; NER, Named entity recognition; NI, no information; NLI, natural language inference; NLP, natural language processing; NPV, negative predictive value; SE-E, sentence extractor with embeddings; SE-K, sentence extractor with keywords; SVM, support vector machine. The study only reported the results for each data element. The macro-average results were calculated in this review. b This column lists the results as provided by each study. For studies that included multiple methods, we reported the range of performance scores. For the studies that did not report an overall performance, the macro-average value across the extrâcted data elements was calculated and the range for each metric was also provided. The most commonly used metric (F1) is presented first. All metrics are micro-averaged unless</td></tr></table>

studies may not substantially reduce costs or labor requirements, particularly given the likely need for periodic updates and retraining of NLP models to maintain accuracy and relevance.

Unlike text classification and NER methods, NLI can use pretrained language models to determine the relationship between a premise (clinical text) and a hypothesis (data element). These models have been trained on some publicly available annotated NLI datasets (eg, SNLI,<sup>91</sup> MNLI,<sup>92</sup> FEVER-NLI,<sup>93</sup> and ANLI<sup>94</sup>) based on foundation language models such as ALBERT, RoBERTa, and XLNet. One included study used several pretrained NLI models to extract relevant information from clinical text without any further training. <sup>18</sup>

One further study integrated an off-the-shelf text mining tool into the information extraction pipeline.<sup>79</sup> This achieved a much lower accuracy score than other studies that used supervised machine learning methods, and the performance of the pipeline was largely dependent on the text mining tool itself.

Generative LLMs, trained on vast amounts of text data, have demonstrated exceptional performance and remarkable capabilities across various tasks.<sup>95</sup> As a result, an increasing number of studies in other domains are integrating generative LLMs for information extraction tasks based on a generative paradigm.<sup>96</sup> Although only one of the included studies used generative LLMs, this may be a promising direction for future research. Techniques such as prompt tuning and retrievalaugmented generation (RAG) offer practical pathways for adapting LLMs to populate clinical registries, noting, however, the resource-intensive nature of generative LLMs and the potential challenges related to data protection and privacy.

The studies included used diverse clinical text data to extract a wide range of data elements. This highlights the complexity of automating clinical registry construction. Most of the proposed methods in the studies, designed for specific clinical texts and registries, were difficult to adapt to different scenarios. For example, the rules designed for extracting IPMN<sup>25</sup> from pathology reports could not be applied to identify procedural details in surgical reports.<sup>75</sup> The machine learning model<sup>26</sup> trained for identifying tumor information from pathology reports cannot be used to extract patient demographic information from case reports. Similar challenges were noted in other studies.<sup>78,80</sup> This highlights the need for more flexible and generalizable methods to support broader applications in clinical registry construction.

Among the included studies, the median micro F1-score was 81.2% with a range of 45.5%-94.9%. Of the 5 studies that reported accuracy, 4 exceeded 85%, aligning with human abstraction accuracy, which typically ranges from 72% to 95% depending on the task.<sup>20–22</sup> These findings highlight both the promise and the limitations of NLP methods: while some approaches achieve near-human-level performance in specific domains, overall effectiveness remains variable, indicating that most systems remain experimental rather than ready for routine use in clinical registry settings.

This review also identified several additional limitations of the included studies that impact their broader applicability and reproducibility. A key concern is the lack of external validation in most studies, raising questions about their robustness, trustworthiness, and generalizability to different clinical registry settings. Without evaluation on independent datasets, performance estimates may be optimistic and unreliable. Current best practices recommend external validation using temporal or geographic data to assess robustness. Furthermore, the unavailability of data, source code, and models restricts other researchers from replicating the studies or adapting the methods to their specific context. Additionally, descriptions of real-world implementations of NLP methods in registries were confined to the current studies, with no proposals addressing continuing improvement and maintenance.

Future research should focus on developing adaptable NLP frameworks that are portable across clinical registries. This may include the use of transfer learning with generative LLMs to enable efficient adaptation with minimal annotation, integration of active learning to direct low-confidence extractions for human review, and periodic re-validation as new data accrue, alongside standardized definitions of registry data elements to improve reproducibility and cross-registry generalizability.

## Limitations

There are some limitations to this systematic review. First, we may have overlooked studies published in languages other than English and the NLP methods proposed in gray literature, and papers only presented in certain specialized computer science venues (eg, IEEE Xplore). This may have led to the omission of relevant NLP efforts that could offer additional insights into novel approaches and completeness of our conclusions. Second, we did not perform a meta-analysis of NLP method performance due to the significant heterogeneity of research data sources and extracted data elements. Third, we may have neglected some potentially relevant NLP methods by excluding studies using clinical text that did not focus on populating clinical registries but may have created a clinical registry after publication of their clinical NLP methods, as well as studies conducted in the general domain.

## Conclusion

This review highlights the growing trend of using NLP methods to populate clinical registries from clinical text. The existing studies and NLP methods have not adequately addressed the complexity of the extracted data elements or the nuanced structure of clinical text. A lot of manual work is still required to prepare rules, label training data, or generate NLI hypotheses. Methodological flaws were identified, including the limited adaptability of rule-based approaches and the inefficiency of training one model per data element in text classification. The alternative methods, NER and NLI, also have limitations, such as the need for additional coding of extracted entities and lower performance. Additionally, the lack of external validation and the unavailability of research artifacts in many studies raise concerns about the generalizability and reproducibility of the NLP methods.

This review underscores the need for a robust and adaptable NLP framework that can handle the complexity and diverse characteristics of clinical text and data elements. While integrating generative LLMs for information extraction may potentially provide direction for future research, such directions should be pursued with careful consideration of current challenges, including accuracy, computational cost, and data privacy, as well as the limited direct evidence available now.

## Acknowledgments

We thank Chen Siu at the UNSW library for providing valuable search suggestions for this review during the research consultation.

## Author contributions

Leibo Liu (Conceptualization, Data curation, Formal analysis, Methodology, Visualization, Writing—original draft, Writing—review & editing), Victoria Blake (Data curation, Writing—review & editing), Matthew Barman (Data curation, Writing—review & editing), Blanca Gallego (Writing— review & editing), Timothy Churches (Writing—review & editing), Georgina Kennedy (Writing—review & editing), Sze-Yuan Ooi (Writing—review & editing), Geoffrey P Delaney (Writing—review & editing), and Louisa Jorm (Conceptualization, Supervision, Writing—review & editing)

## Supplementary material

[Supplementary material](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) is available at the Journal of the American Medical Informatics Association online.

## Funding

This work was supported by Australian Medical Research Futures Fund (MRFF) Research Data Infrastructure (MRFFRD000154) grant.

## Conflicts of interest

None declared.

## Data availability

All data extracted in this review are provided in the supplementary spreadsheet ([Supplementary data](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf176#supplementary-data) exported from Covidence).

## References

1. Gliklich RE, Dreyer NA, Leavy MB. Registries for evaluating patient outcomes: a user’s guide. 4th ed. 2020. [https://doi.org/10.23970/AHRQEPCREGISTRIES4](https://doi.org/10.23970/AHRQEPCREGISTRIES4).

2. Hickey GL, Grant SW, Cosgriff R, et al. Clinical registries: governance, management, analysis and applications. Eur J Cardiothorac Surg. 2013;44:605-614. [https://doi.org/10.1093/ejcts/ezt018](https://doi.org/10.1093/ejcts/ezt018)

3. D’Agnolo HM, Kievit W, Andrade RJ, Karlsen TH, Wedemeyer H, Drenth JP. Creating an effective clinical registry for rare diseases. United European Gastroenterol J. 2016;4:333-338. [https://doi.org/10.1177/2050640615618042](https://doi.org/10.1177/2050640615618042)

4. Tan JCK, Ferdi AC, Gillies MC, Watson SL. Clinical registries in ophthalmology. Ophthalmology. 2019;126:655-662. [https://doi.org/10.1016/j.ophtha.2018.12.030](https://doi.org/10.1016/j.ophtha.2018.12.030).

5. Larsson S, Lawyer P, Garellick G, Lindahl B, Lundstrom € M. Use of 13 disease registries in 5 countries demonstrates the potential to use outcome data to improve health care’s value. Health Aff (Millwood). 2012;31:220-227.

6. Prang K-H, Karanatsios B, Verbunt E, et al. Clinical registries data quality attributes to support registry-based randomised controlled trials: a scoping review. Contemp Clin Trials. 2022;119:106843. [https://doi.org/10.1016/j.cct.2022.106843](https://doi.org/10.1016/j.cct.2022.106843).

7. Khalili H, Neovius M, Ekbom A, et al. Oral contraceptive use and risk of ulcerative colitis progression: a nationwide study. Am J Gastroenterol. 2016;111:1614-1620.

8. Luikku AJ, Hall A, Nerg O, et al. Multimodal analysis to predict shunt surgery outcome of 284 patients with suspected idiopathic normal pressure hydrocephalus. Acta Neurochir (Wien). 2016;158:2311-2319.

9. Watson AJM, Hudson J, Wood J; eTHoS study group, et al. Comparison of stapled haemorrhoidopexy with traditional excisional surgery for haemorrhoidal disease (eTHoS): a pragmatic, multicentre, randomised controlled trial. The. Lancet. 2016;388:2375-2385.

10. Kerezoudis P, Devin CJ, Goncalves S, Alvi MA, Asher AL, Bydon M. Chapter 5 - The role of clinical registries in health care. In: Guillaume DJ, Hunt MA, eds. Quality and Safety in Neurosurgery. Academic Press; 2018:53-67.

11. Holmes JA, Bensen JT, Mohler JL, Song L, Mishel MH, Chen RC. Quality of care received and patient-reported regret in prostate cancer: analysis of a population-based prospective cohort. Cancer. 2017;123:138-143.

12. Jensen K, Soguero-Ruiz C, Oyvind Mikalsen K, et al. Analysis of free text in electronic health records for identification of cancer patient trajectories. Sci Rep. 2017;7:46226. [https://doi.org/10.1038/srep46226](https://doi.org/10.1038/srep46226)

13. Rosenbloom ST, Denny JC, Xu H, Lorenzi N, Stead WW, Johnson KB. Data from clinical notes: a perspective on the tension between structure and flexible documentation. J Am Med Inform Assoc. 2011;18:181-186. [https://doi.org/10.1136/jamia.2010.007237](https://doi.org/10.1136/jamia.2010.007237)

14. Seinen TM, Kors JA, van Mulligen EM, Rijnbeek PR. Using structured codes and free-text notes to measure information complementarity in electronic health records: feasibility and validation study. J Med Internet Res. 2025;27:e66910. [https://doi.org/10.2196/66910](https://doi.org/10.2196/66910)

15. Soguero-Ruiz C, Hindberg K, Mora-Jim�enez I, et al. Predicting colorectal surgical complications using heterogeneous clinical data and kernel methods. J Biomed Inform. 2016;61:87-96.

16. Sheikhalishahi S, Miotto R, Dudley JT, Lavelli A, Rinaldi F, Osmani V. Natural language processing of clinical notes on chronic diseases: systematic review. JMIR Med Inform. 2019;7: e12239. [https://doi.org/10.2196/12239](https://doi.org/10.2196/12239)

17. Tian Q, Liu M, Min L, An J, Lu X, Duan H. An automated data verification approach for improving data quality in a clinical registry. Comput Methods Programs Biomed. 2019;181:104840. [https://doi.org/10.1016/j.cmpb.2019.01.012](https://doi.org/10.1016/j.cmpb.2019.01.012).

18. Percha B, Pisapati K, Gao C, Schmidt H. Natural language inference for curation of structured clinical registries from unstructured text. J Am Med Inform Assoc. 2021;29:97-108. [https://doi.org/10.1093/jamia/ocab243](https://doi.org/10.1093/jamia/ocab243).

19. Davis MF, Sriram S, Bush WS, Denny JC, Haines JL. Automated extraction of clinical traits of multiple sclerosis in electronic medical records. J Am Med Inform Assoc. 2013;20:E334-e340. [https://doi.org/10.1136/amiajnl-2013-001999](https://doi.org/10.1136/amiajnl-2013-001999)

20. Cheung ATM, Kurland DB, Neifert S, et al. Developing an Automated Registry (Autoregistry) of spine surgery using natural language processing and health system scale databases. Neurosurgery. 2023;93:1228-1234. [https://doi.org/10.1227/neu.0000000000002568](https://doi.org/10.1227/neu.0000000000002568)

21. Miller BT, Fafaj A, Tastaldi L, et al. Capturing surgical data: comparing a quality improvement registry to natural language processing and manual chart review. J Gastrointest Surg. 2022;26:1490-1494.

22. Lacson R, Harris K, Brawarsky P, et al. Evaluation of an Automated Information Extraction Tool for Imaging Data Elements to Populate a Breast Cancer Screening Registry. J Digit Imaging. 2015;28:567-575. [https://doi.org/10.1007/s10278-014-9762-4](https://doi.org/10.1007/s10278-014-9762-4)

23. Murphy RM, Klopotowska JE, de Keizer NF, et al. Adverse drug event detection using natural language processing: a scoping review of supervised learning methods. PLoS One. 2023;18: e0279842.

24. Kumar V, Iqbal MI, Rathore R. Natural Language Processing (NLP) in disease detection–a discussion of how NLP techniques can be used to analyze and classify medical text data for disease diagnosis. AI in Disease Detection. 2025;3:53-75. [https://doi.org/10.1002/9781394278695.ch3](https://doi.org/10.1002/9781394278695.ch3)

25. Al-Haddad MA, Friedlin J, Kesterson J, Waters JA, Aguilar-Saavedra JR, Schmidt CM. Natural language processing for the development of a clinical registry: a validation study in intraductal papillary mucinous neoplasms. HPB (Oxford). 2010;12:688-695. [https://doi.org/10.1111/j.1477-2574.2010.00235.x](https://doi.org/10.1111/j.1477-2574.2010.00235.x)

26. Alawad M, Yoon H-J, Gao S, et al. Privacy-preserving deep learning NLP models for cancer registries. IEEE Trans Emerg Top Comput. 2021;9:1219-1230.

27. Ling AY, Kurian AW, Caswell-Jin JL, Sledge GW, Jr, Shah NH, Tamang SR. Using natural language processing to construct a metastatic breast cancer cohort from linked cancer registry and electronic medical records data. JAMIA Open. 2019;2:528-537.

28. Mou Y, Lehmkuhl J, Sauerbrunn N, et al. Improving the quality of unstructured cancer data using large language models: a German oncological case study. Stud Health Technol Inform. 2024;316:685-689. [https://doi.org/10.3233/SHTI240507](https://doi.org/10.3233/SHTI240507)

29. Ford E, Carroll JA, Smith HE, Scott D, Cassell JA. Extracting information from the text of electronic medical records to improve case detection: a systematic review. J Am Med Inform Assoc. 2016;23:1007-1015. [https://doi.org/10.1093/jamia/ocv180](https://doi.org/10.1093/jamia/ocv180)

30. Ye Z, Zhang D, Zhao Y, et al. Deep learning algorithms for melanoma detection using dermoscopic images: a systematic review and meta-analysis. Artif Intell Med. 2024;155:102934. [https://doi.org/10.1016/j.artmed.2024.102934](https://doi.org/10.1016/j.artmed.2024.102934).

31. Yan MY, Gustad LT, Nytrø Ø. Sepsis prediction, early detection, and identification using clinical text for machine learning: a systematic review. J Am Med Inform Assoc. 2022;29:559-575. [https://doi.org/10.1093/jamia/ocab236](https://doi.org/10.1093/jamia/ocab236)

32. Liu FX, Rutherford P, Smoyer-Tomic K, Prichard S, Laplante S. A global overview of renal registries: a systematic review. BMC Nephrol. 2015;16:31. [https://doi.org/10.1186/s12882-015-0028-2](https://doi.org/10.1186/s12882-015-0028-2)

33. Krysinska K, Sachdev PS, Breitner J, Kivipelto M, Kukull W, Brodaty H. Dementia registries around the globe and their applications: a systematic review. Alzheimers Dement. 2017;13:1031-1047. [https://doi.org/10.1016/j.jalz.2017.04.005](https://doi.org/10.1016/j.jalz.2017.04.005).

34. Nabovati E, Farzandipour M, Sadeghi M, Sarrafzadegan N, Noohi F, Sadeqi Jabali M. A global overview of acute coronary syndrome registries: a systematic review. Curr Probl Cardiol. 2023;48:101049. [https://doi.org/10.1016/j.cpcardiol.2021.101049](https://doi.org/10.1016/j.cpcardiol.2021.101049).

35. Hoque DME, Kumari V, Hoque M, Ruseckaite R, Romero L, Evans SM. Impact of clinical registries on quality of patient care and clinical outcomes: a systematic review. PLoS One. 2017;12: e0183667. [https://doi.org/10.1371/journal.pone.0183667](https://doi.org/10.1371/journal.pone.0183667)

36. Stey AM, Russell MM, Ko CY, Sacks GD, Dawes AJ, Gibbons MM. Clinical registries and quality measurement in surgery: a systematic review. Surgery. 2015;157:381-395. [https://doi.org/10.1016/j.surg.2014.08.097](https://doi.org/10.1016/j.surg.2014.08.097).

37. MacCallum C, Skandarajah A, Gibbs P, Hayes I. The value of clinical colorectal cancer registries in colorectal cancer research: a systematic review. JAMA Surg. 2018;153:841-849. [https://doi.org/10.1001/jamasurg.2018.1635](https://doi.org/10.1001/jamasurg.2018.1635)

38. Dawson LP, Biswas S, Lefkovits J, et al. Characteristics and quality of national cardiac registries: a systematic review. Circ Cardiovasc Qual Outcomes. 2021;14:e007963. [https://doi.org/10.1161/CIR-COUTCOMES.121.007963](https://doi.org/10.1161/CIRCOUTCOMES.121.007963)

39. Mandavia R, Knight A, Phillips J, Mossialos E, Littlejohns P, Schilder A. What are the essential features of a successful surgical registry? a systematic review. BMJ Open. 2017;7:e017373. [https://doi.org/10.1136/bmjopen-2017-017373](https://doi.org/10.1136/bmjopen-2017-017373)

40. Foucher J, Azizi L, Oijerstedt € L, Kl€appe U, Ingre C. The usage of population and disease registries as pre-screening tools for clinical trials, a systematic review. Syst Rev. 2024;13:111. [https://doi.org/10.1186/s13643-024-02533-0](https://doi.org/10.1186/s13643-024-02533-0)

41. Page, Matthew J, McKenzie, Joanne E, Bossuyt, Patrick M, et al. The PRISMA 2020 statement: an updated guideline for reporting systematic reviews. BMJ. 2021;372:n71. [https://doi.org/10.1136/bmj.n71](https://doi.org/10.1136/bmj.n71)

42. Covidence. FAQ: How does Covidence detect duplicates? 2025. Accessed June 4, 2025. [https://support.covidence.org/help/how-does-covidence-detect-duplicates](https://support.covidence.org/help/how-does-covidence-detect-duplicates).

43. Moons KGM, de Groot JAH, Bouwmeester W, et al. Critical appraisal and data extraction for systematic reviews of prediction modelling studies: the CHARMS checklist. PLoS Med. 2014;11: e1001744. [https://doi.org/10.1371/journal.pmed.1001744](https://doi.org/10.1371/journal.pmed.1001744)

44. Wolff RF, Moons KGM, Riley RD; PROBAST Group, et al. PRO-BAST: a tool to assess the risk of bias and applicability of prediction model studies. Ann Intern Med. 2019;170:51-58.

45. Macri C, Teoh I, Bacchi S, et al. Automated disease registry using low-code natural language processing. Clinical and Experimental Ophthalmology. 2022;50:945. [https://doi.org/10.1111/ceo.14156](https://doi.org/10.1111/ceo.14156).

46. Currie AM, Fricke T, Gawne A, Johnston R, Liu J, Stein B. Automated extraction of free-text from pathology reports. AMIA Annual Symposium proceedings/AMIA Symposium AMIA Symposium. 2006:899.

47. Engelkes M, Afzal Z, Janssens HM, et al. Automated identification of asthma patients within an electronical medical record database using machine learning. Pharmacoepidemiol Drug Saf. 2012;21:12. [https://doi.org/10.1002/pds.3324](https://doi.org/10.1002/pds.3324).

48. Crowley PA, Brociner E, Kohane I. The Boston children’s hospital appendicitis database: development of a large, multimodal dataset optimized for deep learning. J Pediatr Gastroenterol Nutr. 2018;67: S300. [https://doi.org/10.1097/MPG.0000000000002164](https://doi.org/10.1097/MPG.0000000000002164).

49. Bose B, Butt SA, Pournazari P, et al. Design and development of Automatic Extraction Transformation and Load (ETL) process and machine learning for echocardiography data extraction and validation: Houston methodist CVD learning health system registry. Circulation. 2022;146:A11868-A11868. [https://doi.org/10.1161/circ.146.suppl\_1](https://doi.org/10.1161/circ.146.suppl_1.11868)

50. Wang M, Cyhaniuk A, Cooper DL, Iyer NN. Identification of persons with congenital hemophilia in a large electronic health record database. Value in Health. 2016;19:A80.

51. Leander DM, Gifford AH, Homa K, et al. Leveraging a novel documentation paradigm to populate the CF foundation patient registry. Pediatr Pulmonol. 2017;52:426. [https://doi.org/10.1002/ppul.23840](https://doi.org/10.1002/ppul.23840).

52. Humbert-Droz M, Izadi Z, Schmajuk G, Gianfrancesco M, Yazdany J, Tamang S. Natural language processing tool for extraction of patient-reported outcomes from a national multi-electronic health records registry. Arthritis Rheumatol. 2021;73:3955-3957. [https://doi.org/10.1002/art.41966](https://doi.org/10.1002/art.41966).

53. Cooperberg, Matthew R., Meeks, William, Qi, Ji, et al. Patientlevel validation of prostate cancer data collected via automated extraction from structured and unstructured electronic health record (EHR) records. J Urol. 2019;201:e121. [https://doi.org/10.1097/01.JU.0000555154.96959.37](https://doi.org/10.1097/01.JU.0000555154.96959.37).

54. Wu J, Biswas D, Seale T, et al. Using natural language processing to generate a large-scale database of aortic stenosis with long-term follow-up: the CASPER (cogstack aortic stenosis patient electronic registry) database. European Heart Journal. 2023;44:ehad655-2952.

55. Instituto de Investigacion Sanitaria La Fe. ONCOlogy-targeted NLP-powered Federated Hyper-archItecture and Data Sharing Framework for Health Data Reusability (ONCO-FIRE). clinicaltrialsgov. 2021. [https://clinicaltrials.gov/study/NCT05060835](https://clinicaltrials.gov/study/NCT05060835)

56. Heller N, Bartholomew A, Goebel C, et al. Automating renal cancer chart review using large language models. Urologic Oncology: Seminars and Original Investigations. 2025;43:57-58. [https://doi.org/10.1016/j.urolonc.2024.12.144](https://doi.org/10.1016/j.urolonc.2024.12.144).

57. Liu, J, Massaro, C, Cruz, E, et al. A novel inflammatory bowel disease registry powered by Artificial Intelligence and Natural Language Processing. J Crohn’s Colitis. 2025;19:i2230. [https://doi.org/10.1093/ecco-jcc/jjae190.1406](https://doi.org/10.1093/ecco-jcc/jjae190.1406).

58. Mi L, Wu M, Feng F, et al. Application and design of lymphoma dataset based on real-world research. Chin J Med Sci Res Manag. 2023;36:18-23. [https://doi.org/10.3760/cma.j.cn113565-113565-20220512-00082](https://doi.org/10.3760/cma.j.cn113565-113565-20220512-00082)

59. Xue Y, Qi J, Zhang Z, et al. Construction of Shanghai Diabetes Clinical Database and real-world study. J Shanghai Jiaotong Univ Med Sci. 2023;43:1145-1152. [https://doi.org/10.3969/j.issn.1674-8115.2023.09.008](https://doi.org/10.3969/j.issn.1674-8115.2023.09.008)

60. Rong WW, Wang G, Zhu QL. Discussion on value of medical records-structured specialized disease database based on artificial intelligence in clinical research. J Shanghai Jiaotong Univ Med Sci. 2020;40:996-1000. [https://doi.org/10.3969/j.issn.1674-8115.2020.07.022](https://doi.org/10.3969/j.issn.1674-8115.2020.07.022)

61. Jin Y, Junren W, Jingwen J, Yajing S, Xi C, Ke Q. Research on the construction and application of breast cancer-specific database system based on full data lifecycle. Front Public Health. 2021;9:712827. [https://doi.org/10.3389/fpubh.2021.712827](https://doi.org/10.3389/fpubh.2021.712827)

62. Todorovic A, Craig P, Pillinger S, et al. Akrivia Health Databasedeep patient characterisation using a secondary mental healthcare dataset in England and Wales: cohort profile. BMJ Open. 2024;14: e088166. [https://doi.org/10.1136/bmjopen-2024-088166](https://doi.org/10.1136/bmjopen-2024-088166)

63. Gautamjit RK, Gupta R, Singh A, et al. Feasibility of establishing an artificial intelligence based head and neck cancer registry: experience from a tertiary care hospital. Indian J Otolaryngol Head Neck Surg. 2022;74:588-593. [https://doi.org/10.1007/s12070-022-03173-3](https://doi.org/10.1007/s12070-022-03173-3)

64. Lee KS, Shin DG, Hwang JH, Kim R, Han CH, Yoo J. Construction of a bone marrow report registry using a clinical data warehouse. Int J Lab Hematol. 2022;44:e140-e144. [https://doi.org/10.1111/ijlh.13781](https://doi.org/10.1111/ijlh.13781)

65. Ieee SE, Daniele B, Magenes G, Signorini MG. A Novel Large Structured Cardiotocographic Database. 2022:1375-8. [https://doi.org/10.1109/EMBC48229.2022.9871340](https://doi.org/10.1109/EMBC48229.2022.9871340)

66. Pierce CD, Booth D, Ogbuji C, Deaton C, Blackstone E, Lenat D. SemanticDB: a semantic Web infrastructure for clinical research and quality reporting. CBIO. 2012;7:267-277. [https://doi.org/10.2174/157489312802460730](https://doi.org/10.2174/157489312802460730)

67. Almeida JR, Silva JF, Matos S, Oliveira JL. A two-stage workflow to extract and harmonize drug mentions from clinical notes into observational databases. J Biomed Inform. 2021;120:103849. [https://doi.org/10.1016/j.jbi.2021.103849](https://doi.org/10.1016/j.jbi.2021.103849)

68. Lopprich € M, Krauss F, Ganzinger M, Senghas K, Riezler S, Knaup P. Automated classification of selected data elements from freetext diagnostic reports for clinical research. Methods Inf Med. 2016;55:373-380. [https://doi.org/10.3414/ME15-02-0019](https://doi.org/10.3414/ME15-02-0019)

69. Karystianis G, Sheppard T, Dixon WG, Nenadic G. Modelling and extraction of variability in free-text medication prescriptions from an anonymised primary care electronic medical record research database. BMC Med Inform Decis Mak. 2016;16:18. [https://doi.org/10.1186/s12911-016-0255-x](https://doi.org/10.1186/s12911-016-0255-x)

70. Mak CM, Woo PPS, Song FE, et al. Computer-assisted patient identification tool in inborn errors of metabolism—potential for rare disease patient registry and big data analysis. Clin Chim Acta. 2024;561:119811. [https://doi.org/10.1016/j.cca.2024.119811](https://doi.org/10.1016/j.cca.2024.119811)

71. Maciejewski C, Ozieranski � K, Basza M, et al. Practical use case of natural language processing for observational clinical research data retrieval from electronic health records: AssistMED project. Poli Arch of Inter Medi. 2024;134:16704. [https://doi.org/10.20452/pamw.16704](https://doi.org/10.20452/pamw.16704)

72. Kapoor R, Sleeman W, Ghosh P, Palta J. Infrastructure tools to support an effective Radiation Oncology Learning Health System. J Appl Clin Med Phys. 2023;24:e14127. [https://doi.org/10.1002/acm2.14127](https://doi.org/10.1002/acm2.14127)

73. Taseh A, Sasanfar S, Chan JZM, et al. Natural Language Processing Algorithms Outperform ICD Codes in the Development of Fall Injuries Registry. medRxiv. 2024. ((Taseh, Sasanfar, Chan, Sirls, Ashkani-Esfahani) Foot & Ankle Research and Innovations Laboratory (FARIL), Department of Orthopaedic Surgery, Massachusetts General Hospital, Boston, MA, United States(Nazarian) Musculoskeletal Translational Innovation Init). [https://doi.org/10.1101/2024.09.26.24314444](https://doi.org/10.1101/2024.09.26.24314444).

74. Dencker EE, Millarch AS, Bonde A, Troelsen A, Jensen JW, Sillesen M. Towards an ai-driven registry for postoperative complications: a proof-of-concept study evaluating the opportunities and challenges of ai-models. medRxiv. 2025. ((Dencker, Millarch, Bonde, Sillesen) Dep. Of Organ Surgery and Transplantation, Copenhagen University Hospital, Rigshospitalet, Denmark (Dencker, Millarch, Bonde, Sillesen) Center for Surgical Translational and Artificial intelligence Research (CSTAR), Cop). [https://doi.org/10.1101/2025.04.07.25325369](https://doi.org/10.1101/2025.04.07.25325369).

75. Rastegar-Mojarad M, Sohn S, Wang L, et al. Need of informatics in designing interoperable clinical registries. Int J Med Inform. 2017;108:78-84. [https://doi.org/10.1016/j.ijmedinf.2017.10.004](https://doi.org/10.1016/j.ijmedinf.2017.10.004)

76. Macri CZ, Teoh SC, Bacchi S, et al. A case study in applying artificial intelligence-based named entity recognition to develop an automated ophthalmic disease registry. Graefes Arch Clin Exp Ophthalmol. 2023;261:3335-3344. [https://doi.org/10.1007/s00417-023-06190-2](https://doi.org/10.1007/s00417-023-06190-2)

77. Barr B, Harasemiw O, Gibson IW, Tremblay-Savard O, Tangri N. The development of a comprehensive clinicopathologic registry for glomerular diseases using natural language processing. Can J Kidney Health Dis. 2023;10:20543581231178963. [https://doi.org/10.1177/20543581231178963](https://doi.org/10.1177/20543581231178963)

78. Raza S, Schwartz B. Constructing a disease database and using natural language processing to capture and standardize free text clinical information. Sci Rep. 2023;13:8591. [https://doi.org/10.1038/s41598-023-35482-0](https://doi.org/10.1038/s41598-023-35482-0)

79. Bosch D, Kuppen MCP, Tascilar M, et al. Reliability and efficiency of the CAPRI-3 metastatic prostate cancer registry driven by Artificial Intelligence. Cancers (Basel). 2023;15:3808. [https://doi.org/10.3390/cancers15153808](https://doi.org/10.3390/cancers15153808)

80. Tavabi N, Pruneski J, Golchin S, et al. Building large-scale registries from unstructured clinical notes using a low-resource natural language processing pipeline. Artif Intell Med. 2024;151:102847. [https://doi.org/10.1016/j.artmed.2024.102847](https://doi.org/10.1016/j.artmed.2024.102847)

81. Dai H-J, Chen C-C, Mir TH, et al. Integrating predictive coding and a user-centric interface for enhanced auditing and quality in cancer registry data. Comput Struct Biotechnol J. 2024;24:322-333. [https://doi.org/10.1016/j.csbj.2024.04.007](https://doi.org/10.1016/j.csbj.2024.04.007)

82. Lee J, Sharma I, Arcaro N, et al. Automating surgical procedure extraction for society of surgeons adult cardiac surgery registry using pretrained language models. JAMIA Open. 2024;7: ooae054. [https://doi.org/10.1093/jamiaopen/ooae054](https://doi.org/10.1093/jamiaopen/ooae054)

83. Mou Y, Lehmkuhl J, Sauerbrunn N, et al. Improving the quality of unstructured cancer data using large language models: a German oncological case study. Stud Health Technol Inform. 2024;316:685–689. [https://doi.org/10.3233/SHTI240507](https://doi.org/10.3233/SHTI240507)

84. McGuinness LA, Higgins JPT. Risk-of-bias VISualization (robvis): an R package and Shiny web app for visualizing risk-of-bias assessments. Res Synth Methods. 2021;12:55-61. [https://doi.org/10.1002/jrsm.1411](https://doi.org/10.1002/jrsm.1411)

85. van Laar SA, Gombert-Handoko KB, Guchelaar HJ, Zwaveling J. An electronic health record text mining tool to collect real-world drug treatment outcomes: a validation study in patients with metastatic renal cell carcinoma. Clin Pharmacol Ther. 2020;108:644-652. [https://doi.org/10.1002/cpt.1966](https://doi.org/10.1002/cpt.1966)

86. Janssen A, Donnelly C, Elder E, Pathmanathan N, Shaw T. Electronic medical record implementation in tertiary care: factors influencing adoption of an electronic medical record in a cancer centre. BMC Health Serv Res. 2021;21:23. [https://doi.org/10.1186/s12913-020-06015-6](https://doi.org/10.1186/s12913-020-06015-6)

87. Karpathakis K, Morley J, Floridi L. A justifiable investment in AI for healthcare: aligning ambition with reality. Minds & Machines. 2024;34:38. [https://doi.org/10.1007/s11023-024-09692-y](https://doi.org/10.1007/s11023-024-09692-y)

88. Devlin J, Chang MW, Lee K, Toutanova K. Bert: Pre-training of deep bidirectional transformers for language understanding. In:

Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Vol 1 (Long and Short Papers). 2019:4171–4186.

89. Wei X, Cui X, Cheng N, et al. 2024. Chatie: Zero-shot information extraction via chatting with chatgpt, arXiv preprint, arXiv:230210205, preprint: not peer reviewed.

90. Bakaev M, Khvorostov V. Quality of labeled data in machine learning: common sense and the controversial effect for user behavior models. Eng Proc. 2023;33:3.

91. Bowman SR, Angeli G, Potts C, Manning CDA. A large annotated corpus for learning natural language inference. In: Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing, Lisbon, Portugal. Association for Computational Linguistics; 2015:632-642. [https://doi.org/10.18653/v1/D15-1075](https://doi.org/10.18653/v1/D15-1075)

92. Williams A, Nangia N, Bowman SR. A broad-coverage challenge corpus for sentence understanding through inference. In: Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Vol 1 (Long Papers), New Orleans, Louisiana. Association for Computational Linguistics; 2018:1112-1122. [https://doi.org/10.18653/v1/N18-1101](https://doi.org/10.18653/v1/N18-1101)

93. Thorne J, Vlachos A, Christodoulopoulos C, Mittal A. FEVER: a large-scale dataset for fact extraction and VERification. In: Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Vol 1 (Long Papers), New Orleans, Louisiana. Association for Computational Linguistics; 2018:809-819. [https://doi.org/10.18653/v1/N18-1074](https://doi.org/10.18653/v1/N18-1074)

94. Nie Y, Williams A, Dinan E, Bansal M, Weston J, Kiela D. Adversarial NLI: A new benchmark for natural language understanding. In: Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, Online. Association for Computational Linguistics; 2020:4885-4901. [https://doi.org/10.18653/v1/2020.acl-main.441](https://doi.org/10.18653/v1/2020.acl-main.441)

95. Dong Q, Li L, Dai D, Zheng C, Ma J, Li R, et al. A survey on incontext learning. In: Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, Miami, Florida, USA. Association for Computational Linguistics; 2024:1107-1128. [https://doi.org/10.18653/v1/2024.emnlp-main.64](https://doi.org/10.18653/v1/2024.emnlp-main.64)

96. Xu D, Chen W, Peng W, et al. Large language models for generative information extraction: a survey. Front Comput Sci. 2024;18:186357. [https://doi.org/10.1007/s11704-024-40555-y](https://doi.org/10.1007/s11704-024-40555-y)