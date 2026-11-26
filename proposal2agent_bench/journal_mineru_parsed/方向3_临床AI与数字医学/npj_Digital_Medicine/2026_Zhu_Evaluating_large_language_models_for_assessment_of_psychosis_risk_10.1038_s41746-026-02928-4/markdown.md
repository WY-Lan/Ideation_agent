![](images/page_0_image_0.jpg)

[https://doi.org/10.1038/s41746-026-02928-4](https://doi.org/10.1038/s41746-026-02928-4)

# Evaluating large language models for assessment of psychosis risk

[Check for updates](http://crossmark.crossref.org/dialog/?doi=10.1038/s41746-026-02928-4&domain=pdf)

Taiyu Zhu<sup>1,2,3</sup> , Alexander Tashevski<sup>2</sup>, Maxime Taquet<sup>2,4,5</sup>, Matilda Azis<sup>6</sup>, Tia Jani<sup>2</sup>, Matthew R. Broome<sup>4,7,8,9</sup>, Thomas Kabir<sup>2,4</sup>, Amedeo Minichino<sup>2,4,10</sup>, Graham K. Murray<sup>11,12</sup>, Matthew M. Nour<sup>2,13</sup>, Ilina Singh<sup>2,4</sup>, Paolo Fusar-Poli<sup>3,6,14</sup>, Alejo Nevado-Holgado<sup>2</sup>, Philip McGuire<sup>2,4,10</sup> & Dominic Oliver<sup>2,4,6,10</sup>

Psychosis prevention relies on early detection of individuals at clinical high risk for psychosis (CHR-P). The effectiveness of the CHR-P state is constrained, in part, due to clinical assessments requiring specialist interpretation of narrative interviews, limiting scalability. Here, we evaluate whether large language models (LLMs; deep learning models trained on large text corpora to process and generate language) can extract clinically meaningful information from such interviews to support psychosis risk assessment. We assessed 11 open-weight LLMs on 678 partial PSYCHS interview transcripts from 373 participants (77.7% CHR-P). Models inferred CHR-P status and estimated severity and frequency across 15 symptom domains, benchmarked against researcher-rated scores. Larger models achieved the strongest classification performance (Llama-3.3-70B: accuracy = 0.80, sensitivity = 0.93, specificity = 0.58). LLM-generated symptom scores showed good correlations with researcher-rated scores $\mathsf{ICC_{sev}=0.74,ICC_{freq}=0.75}$ . Performance disparities were minimal across most demographic groups but varied across sites. Generated summaries were largely faithful to source transcripts, with low rates of clinically relevant confabulation (3%). Errors primarily reflected over-pathologisation of non-clinical experiences. While accuracy scaled with model size, smaller models achieved competitive performance with substantially lower computational cost. These findings demonstrate that open-weight LLMs have the potential to assess psychosis risk from psychometric interview transcripts, supporting scalable, human-in-the-loop approaches to early detection.

Psychosis accounts for 10% of the global health burden among young people<sup>1</sup>. In almost 80% of individuals, the first episode of psychosis is preceded by a detectable clinical high risk for psychosis (CHR-P) phase<sup>2,3</sup>, characterized by attenuated psychotic symptoms and functional impairment<sup>4</sup>. Specialized CHR-P services seek to identify people during this window to enable timely monitoring and preventive intervention. Such early detection is clinically meaningful: compared to individuals first identified at the first episode stage, those engaging with

CHR-P services have shorter pathways to care and reduced subsequent inpatient use<sup>5</sup>. However, despite this clinical impact, only 5–14% of individuals who later develop psychosis are currently identified during the CHR-P stage, limiting the population-level reach of preventive care<sup>6,7</sup>. A low detection rate is also observed for first-episode cases identified by early intervention services<sup>8</sup>. This suggests that improving detection and assessment of emerging psychosis (either CHR-P or first episode) is the rate limiting step towards better preventive and early intervention care. Digital health solutions have the potential to help address this $\mathtt { g a p } ^ { 9 , 1 0 }$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Department of Biostatistics & Health Informatics, Institute of Psychiatry, Psychology & Neuroscience, King’s College London, London, UK. <sup>2</sup>Department of Psychiatry, University of Oxford, Oxford, UK. <sup>3</sup>NIHR Maudsley Biomedical Research Centre, London, UK. <sup>4</sup>NIHR Oxford Health Biomedical Research Centre, Oxford, UK. <sup>5</sup>Oxford Health NHS Foundation Trust, Oxford, UK. <sup>6</sup>Early Psychosis: Interventions and Clinical-Detection (EPIC) Lab, Department of Psychosis Studies, Institute of Psychiatry, Psychology & Neuroscience, King’s College London, London, UK. <sup>7</sup>Institute for Mental Health, University of Birmingham, Birmingham, UK. <sup>8</sup>Institute of Psychiatry, Psychology & Neuroscience, King’s College London, London, UK. <sup>9</sup>Birmingham and Solihull Mental Health NHS Foundation Trust, Birmingham, UK. 10<sub>OPEN</sub> Early Detection Service, Oxford Health NHS Foundation Trust, Oxford, UK. 11<sub>Department</sub> of Psychiatry, University of Cambridge, Cambridge, UK. 12<sub>Cambridgeshire</sub> and Peterborough NHS Foundation Trust, Cambridge, UK. 13<sub>Max</sub> Planck UCL Centre for Computational Psychiatry and Ageing, University College London, London, UK. 14<sub>Department</sub> of Brain and Behavioral Sciences, University of Pavia, Pavia, Italy. e-mail: [taiyu.zhu@kcl.ac.uk](mailto:taiyu.zhu@kcl.ac.uk); [dominic.oliver@psych.ox.ac.uk](mailto:dominic.oliver@psych.ox.ac.uk)</span></small>

While semi-structured CHR-P assessments, such as the Comprehensive Assessment of At-Risk Mental States [CAARMS]<sup>11</sup>, Structured Interview for Psychosis-Risk Syndromes [SIPS]<sup>12</sup>, Positive SYmptoms and Diagnostic Criteria for the CAARMS Harmonized with the SIPS [PSYCHS]<sup>13</sup>, have excellent prognostic accuracy (area-under-the-curve = 0.85)<sup>14</sup>, they require highly trained clinicians who have had specialised training in the assessment of subtle symptoms across multiple dimensions, which can take up to two hours per assessment. This represents a major barrier to effective CHR-P detection. Even in well-resourced services, this requires a relatively large amount of clinician time and can lead to delayed or missed detection. In addition, interpretation of symptoms is subjective and can vary across raters and settings, leading to differences in sample ascertainment and monitoring. While detection and CHR-P assessment is recommended by clinical guidelines<sup>15</sup>, there is no standard for tools or versions, which exacerbates inconsistencies. This underlines the need for standardized, reproducible and scalable assessments<sup>13</sup>,16.

Large language models (LLMs) are artificial intelligence models that are trained on large text corpora, allowing them to understand and generate human language. Recent advances in LLMs have demonstrated these capabilities across healthcare tasks<sup>17,18</sup>. LLMs have the potential to standardize documentation of clinically relevant information and expand access to mental healthcare, where assessment depends on nuanced contextual interpretation of language. Recent studies have begun to demonstrate this potential, for example, assessing empathy and adherence to counselling principles in LLM-generated responses<sup>19</sup>, and benchmarking aspect-based summarization of psychotherapy sessions to support clinician documentation<sup>20</sup>.

Collectively, these advances could enable LLM-augmented CHR-P interviews, where LLMs can automatically score symptom severity and frequency, as well as assess CHR-P criteria, from interview transcripts. This automated approach could alleviate assessment burden in clinical services and reduce inter-site and inter-rater variability in recruitment and symptom scoring for research studies.

To our knowledge, no prior study has evaluated LLMs for structured psychosis risk assessment from psychometric interviews. Here, we systematically evaluated the ability of 11 open weight LLMs applied to psychometric interview transcripts to accurately (i) assess CHR-P criteria; (ii) score severity and frequency of attenuated positive psychotic symptoms; before assessing (iii) algorithmic fairness, (iv) quality of LLM-generated summary reports and systematic failure modes. Finally, we assessed compute-performance trade-offs: a key practical consideration for implementation.

## Results

We evaluated this framework using the Accelerating Medicines Partnership Schizophrenia (AMP-SCZ) dataset<sup>21</sup>, comprising 678 partial transcripts from PSYCHS interviews conducted in English. These transcripts corresponded to the first 30 minutes of semi-structured interviews collected across multiple sites and longitudinal timepoints.

A total of 373 participants had available partial transcripts paired with researcher-rated symptom severity and frequency scores. The sample had a mean age of 21.7 years (s.d. = 3.8), with 16.2% aged under 18; 63.3% were female, 4.4% non-binary, 18.5% reported a first language other than English and 55.5% were White.

Transcripts were segmented into 15 PSYCHS symptom domains, yielding n = 4691 transcript-domain observations (from n = 4700 complete transcript instances; 9 instances were missing researcher-rated scores, i.e., ground-truth). These were paired with clinician-derived scores and used to evaluate both classification and regression tasks. Unusual Thoughts and Experiences was the most frequently represented symptom domain (12.5%), whereas Somatic Perceptual Abnormalities was the least represented (4.1%). CHR-P participants completed 7.2 (s.d. = 5.3) symptom domains, while HC participants completed 13.0 (s.d. = 3.8). As these transcripts only contained information related to the first 30 minutes of the interview, participants may only meet CHR-P criteria according to symptom domains not represented within the available text. We therefore reassessed CHR-P criteria for each participant visit according to the information contained within complete symptom domain transcripts and guidance documentation. 45.8% of participants met CHR-P criteria on the basis of symptom domains assessed in the transcripts.

As shown in Fig. 1, we evaluated 11 locally deployed, open-weight LLMs (Llama-3.2-1B-Instruct, gemma-3n-E2B-it, Llama-3.2-3B-Instruct, medgemma-1.5-4b-it, gemma-3n-E4B-it, Llama-3.1-8B-Instruct, Phi-3- medium-4k-instruct, medgemma-27b-it, Qwen3-30B-A3B-Instruct-2507, Llama-3.3-70B-Instruct, Qwen3-Next-80B-A3B-Instruct) using structured reasoning strategies, including chain-of-thought (CoT) prompting<sup>22</sup>, to score 15 symptom domains. For each domain, models were instructed to infer severity and frequency scores from the transcript text and then provide a brief, evidence-based rationale summary for the assigned ratings.

## CHR-P classification

We first evaluated whether LLM-derived symptom scores could be used to classify CHR-P status at the subject-visit level (n = 556). Performance generally improved with model scale (Table 1), with the strongest results achieved by the largest models.

Performance improved with model complexity, with the strongest overall results achieved by the largest models. Llama-3.3-70B-Instruct (70 billion parameters) achieved the best overall accuracy (0.802), while maintaining high sensitivity (0.934) and improved specificity (0.580) relative to smaller models. Qwen3-Next-80B-A3B-Instruct (80 billion parameters) performed comparably (accuracy 0.793) with the same sensitivity (0.934) and slightly lower specificity (0.556).

![](images/page_1_image_16.jpg)

Fig. 1 | End-to-end pipeline for automated CHR-P symptom scoring from partial interview transcripts. De-identified AMP-SCZ transcripts are preprocessed and analysed using a library of 15 PSYCHS-aligned prompts. A locally deployed LLM applies CoT to extract symptom evidence and outputs structured JSON containing

severity and frequency scores with a brief rationale summary. Outputs are parsed and merged, then subjected to validation and optimization (schema and range checks, consistency checks, and feasibility profiling). Future implementation could support clinical triage and prospective evaluation within CHR-P services.

Table 1 | CHR-P detection performance across open-weight LLMs, grouped by model scale

| Model | Size (B) | Accuracy | Sensitivity | Specificity | Precision | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small (&lt;10B) |  |  |  |  |  |  |  |
| Llama-3.2-1B-Instruct | 1 | 0.599 | 0.819 | 0.227 | 0.641 | 0.719 | 0.056 |
| gemma-3n-E2B-it | 2 | 0.728 | 0.966 | 0.329 | 0.708 | 0.817 | 0.405 |
| Llama-3.2-3B-Instruct | 3 | 0.646 | 1.000 | 0.048 | 0.639 | 0.780 | 0.176 |
| medgemma-1.5-4b-it | 4 | 0.541 | 0.659 | 0.343 | 0.628 | 0.643 | 0.002 |
| gemma-3n-E4B-it | 4 | 0.766 | 0.948 | 0.459 | 0.747 | 0.836 | 0.489 |
| Llama-3.1-8B-Instruct | 8 | 0.745 | 0.960 | 0.382 | 0.724 | 0.825 | 0.442 |
| Medium (10-30B) |  |  |  |  |  |  |  |
| Phi-3-medium-4k-instruct | 14 | 0.621 | 0.550 | 0.739 | 0.780 | 0.645 | 0.282 |
| medgemma-27b-it | 27 | 0.750 | 0.911 | 0.478 | 0.746 | 0.821 | 0.445 |
| Qwen3-30B-A3B-Instruct-2507 | 30 | 0.754 | 0.983 | 0.367 | 0.724 | 0.834 | 0.477 |
| Large (>30B) |  |  |  |  |  |  |  |
| Llama-3.3-70B-Instruct | 70 | 0.802 | 0.934 | 0.580 | 0.789 | 0.856 | 0.568 |
| Qwen3-Next-80B-A3B-Instruct | 80 | 0.793 | 0.934 | 0.556 | 0.780 | 0.850 | 0.548 |

Metrics are computed at the subject-visit level (n = 556) using a pragmatic PSYCHS-aligned gate derived from predicted severity and frequency. Values are proportions. Bold values signify best performing model for a given metric.

Across models, sensitivity was generally high, consistent with the overestimation tendency observed in Fig. 2 and Supplementary Figs. 1–3, which shifts the operating point toward fewer false negatives at the cost of increased number of false positives. This pattern was most pronounced for smaller models (<10B), with medium-size models (10–30B) generally improving this trade-off.

In terms of individual symptom domains, LLMs performed best in scoring severity of Unusual Thoughts and Experiences (Llama-3.3-70B-Instruct: F1 = 0.80, MCC = 0.61) and Auditory Perceptual Abnormalities (Llama-3.3-70B-Instruct: F1 = 0.77, MCC = 0.76). Performance was difficult to estimate in sparse perceptual-abnormality domains, particularly Gustatory Perceptual Abnormalities, where no positive events were available, and Somatic Perceptual Abnormalities, where only two positive events were available (Supplementary Fig. 4; Supplementary Tables 1–5).

## Scoring symptom severity and frequency

We next evaluated scoring of the PSYCHS symptom domains, comparing LLM-predicted severity and frequency ratings against researcher-rated scores across all available symptom domain transcripts. Table 2 summarizes completeness (the proportion of expected transcript–item pairs yielding valid model outputs), agreement for severity and frequency (Pearson r, ICC), and discrimination (AUC). Across models, larger models generally exhibited stronger correlations with researcher-rated scores and more stable output formatting.

Completeness (Raw) is the proportion of expected transcript-item pairs with valid outputs before recovery; Completeness (Repair) is the proportion after post-processing recovery. Raw output completeness was near ceiling for Qwen3-30B-A3B-Instruct-2507 (99.98%), Llama-3.3-70B-Instruct (100%), and Qwen3-Next-80B-A3B-Instruct (99.98%), indicating that failures were rare under deterministic prompting. By contrast, Phi-3-medium-4k-instruct showed substantially lower raw completeness (29.78%), which increased to 91.81% after automated repair, suggesting that many failures reflected recoverable formatting errors rather than a systematic inability to perform the scoring task. This pattern is consistent with recent structured-output benchmarks<sup>23</sup> showing that Phi-3 models can have comparatively weaker adherence to structured-output formats, including JSON.

Among large models, Llama-3.3-70B-Instruct $( I C C _ { \mathrm { s e v } } = 0 . 7 4 3 , I C C _ { \mathrm { f r e q } }$ = 0.748) and Qwen3-Next-80B-A3B-Instruct $\mathrm{ICC_{sev}} = 0.767; \mathrm{ICC_{freq}} =$

0.749) performed similarly high. Medium-sized models also performed strongly, with Qwen3-30B-A3B-Instruct-2507 achieving the highest frequency correlation $(r_{ freeq } = 0.772)$ . In the small-model group (< 10B), gemma-3n-E4B-it provided the strongest overall agreement $\left(  ICC _{ sec } = 0.672 \right)$ $\mathrm{ICC_{freq}} = 0.739$

Predicted scores showed clear concordance with researcher ratings, with most disagreements occurring between adjacent ordinal categories (Fig. 2). However, models exhibited a systematic tendency to overestimate severity and frequency at lower score ranges (Supplementary Figs. 1–3). Meanwhile, both Qwen3-30B-A3B-Instruct-2507 and Llama-3.3-70B-Instruct showed strong correlations with researcher-rated scores for both severity and frequency, with a tendency to overestimate scores when researcher-rated scores were below 4.

In terms of individual symptom domains, LLMs performed best in scoring severity of auditory (Llama-3.3-70B-Instruct: ICC = 0.86, r = 0.88) and visual (Llama-3.3-70B-Instruct: ICC = 0.84, r = 0.87) perceptual abnormalities, with the weakest correlations in scoring severity of erotomanic ideas (Llama-3.3-70B-Instruct: ICC = 0.20, r = 0.34) and somatic perceptual abnormalities (Llama-3.3-70B-Instruct: ICC = 0.37, r = 0.40) (Supplementary Table 1).

## Algorithmic fairness

We evaluated algorithmic fairness at the transcript-domain level using demographic parity (difference in predicted positive rates) and equalised odds (differences in true positive rate (TPR) and false positive rate (FPR)) across age, ethnicity, first language, gender and site. 95% CIs were estimated using 2000 bootstraps to reflect the variability of fairness metrics (Fig. 3). Results presented in text are from Llama-3.3-70B-Instruct with full results presented in Supplementary Tables 6–11.

There were small disparities related to age. Comparing under 18s to over 18s, demographic parity difference was 0.010 (95% CIs: 0.06–0.12), TPR disparity was 0.16 (95% CIs: 0.10–0.23) and FPR disparity was 0.04 (95% CIs: 0.02–0.07).

Across ethnicity, disparities were similarly small. Compared to White ethnicity, demographic parity differences ranged from 0.01 (95% CIs: −0.02–0.04) in Black or African American participants to 0.04 (95% CIs: −0.04–0.13) in American Indian/Alaska Native participants, TPR disparities ranged from 0.01 (95% CIs: −0.09–0.11) in Asian participants to 0.08 (95% CIs: −0.15–0.25) in American Indian/Alaska Native participants and FPR disparities ranged from 0.01 (95% CIs: −0.02–0.04) in Black or African American participants to 0.02 (95% CIs: −0.01–0.05) in Mixed Race participants.

![](images/page_3_chart_3.jpg)

![](images/page_3_chart_4.jpg)

![](images/page_3_chart_5.jpg)

![](images/page_3_chart_6.jpg)

![](images/page_3_chart_7.jpg)

![](images/page_3_chart_8.jpg)

![](images/page_3_chart_9.jpg)

![](images/page_3_chart_10.jpg)

![](images/page_3_chart_11.jpg)

![](images/page_3_chart_12.jpg)

![](images/page_3_chart_13.jpg)

![](images/page_3_chart_14.jpg)

Fig. 2 | Agreement between LLM-predicted and researcher-rated PSYCHS scores. Three representative models have been selected as the best-performing model within each size tier. Adjacent trend plots show the fitted linear relationship between predicted and researcher-rated scores, with the dashed diagonal representing perfect agreement, the solid line the least-squares regression fit, and the shaded band the 95% prediction interval. Pearson’s correlation coefficient and its 95% confidence

interval are shown within each panel. Heatmaps summarise the joint distribution of predicted and researcher-rated (ground-truth) scores for severity/intensity and frequency on the 0-6 scale; each cell is annotated with the number of transcript-item pairs assigned to that score combination. The same colour scale was applied across all heatmaps, with colour intensity capped at 400 counts.

Table 2 | PSYCHS item-level scoring agreement across open-weight LLMs

| Model | Size (B) | Completeness Raw | Repair | Severity r | ICC | AUC | Frequency r | ICC | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small (&lt;10B) |  |  |  |  |  |  |  |  |  |
| Llama-3.2-1B-Instruct | 1 | 0.916 | 1.000 | 0.509 | 0.182 | 0.792 | 0.052 | 0.015 | 0.474 |
| gemma-3n-E2B-it | 2 | 0.998 | 1.000 | 0.694 | 0.627 | 0.884 | 0.711 | 0.702 | 0.890 |
| Llama-3.2-3B-Instruct | 3 | 0.963 | 1.000 | 0.609 | 0.419 | 0.863 | 0.622 | 0.466 | 0.858 |
| medgemma-1.5-4b-it | 4 | 0.730 | 0.808 | 0.408 | 0.198 | 0.771 | 0.610 | 0.592 | 0.888 |
| gemma-3n-E4B-it | 4 | 0.945 | 1.000 | 0.724 | 0.672 | 0.896 | 0.753 | 0.739 | 0.907 |
| Llama-3.1-8B-Instruct | 8 | 0.968 | 0.999 | 0.709 | 0.614 | 0.890 | 0.753 | 0.724 | 0.909 |
| Medium (10-30B) |  |  |  |  |  |  |  |  |  |
| Phi-3-medium-4k-instruct | 14 | 0.298 | 0.918 | 0.695 | 0.653 | 0.890 | 0.722 | 0.711 | 0.897 |
| medgemma-27b-it | 27 | 0.926 | 1.000 | 0.736 | 0.689 | 0.891 | 0.756 | 0.749 | 0.903 |
| Qwen3-30B-A3B-Instruct-2507 | 30 | 1.000 | 1.000 | 0.781 | 0.737 | 0.916 | 0.772 | 0.731 | 0.926 |
| Large (>30B) |  |  |  |  |  |  |  |  |  |
| Llama-3.3-70B-Instruct | 70 | 1.000 | 1.000 | 0.797 | 0.743 | 0.920 | 0.770 | 0.748 | 0.911 |
| Qwen3-Next-80B-A3B-Instruct | 80 | 1.000 | 1.000 | 0.784 | 0.767 | 0.912 | 0.770 | 0.749 | 0.913 |

Metrics were computed at the transcript–item level (n = 4691). Bold values signify best performing model for a given metric.

![](images/page_4_chart_2.jpg)

Fig. 3 | Algorithmic fairness across age (over 18s [reference], under 18s), ethnicity (White [reference], American Indian/Alaska Native, Asian, Black or African American, More than once race), first language (English [reference], Non-English), gender (Male [reference], Female, Non-binary, Different Identity), and site (Melbourne [reference], Birmingham, Calgary, Cambridge, Georgia, Hartford,

Similarly, there were small disparities in first language. Comparing participants with English as a first language to those with other languages, demographic parity difference was −0.08 (95% CIs: −0.11–−0.05). TPR disparity was −0.01 (95% CIs: −0.13–0.11) and FPR disparity was −0.04 (95% CIs: −0.06–−0.02).

Compared to male participants, disparities were small in female participants (demographic parity difference: −0.02, 95% CIs: −0.05–0.002; TPR disparity: 0.02, 95% CIs: −0.06–0.10; FPR disparity: −0.01, 95% CIs: −0.03–0.01) but more pronounced in non-binary participants (demographic parity difference: 0.18, 95% CIs: 0.10–0.26; TPR disparity: 0.10, 95% CIs: −0.02–0.21; FPR disparity: 0.06, 95% CIs: −0.005–0.13).

King’s College London, Montreal, Mt. Sinai, Northwell, Oregon, Penn, Pitt, Singapore, Temple, UC Irvine, UNC, WashU, Yale). Dots represent metric estimates with lines representing bootstrapped 95% CIs. Values of 0 reflect no evident disparities in performance. Wide 95% CIs likely reflect small subgroup sample sizes. Abbreviations: FPR, false positive rate; TPR, true positive rate.

Site differences were more heterogeneous. While 84% of sites displayed demographic parity differences <0.10 and 89% displayed FPR disparities <0.10 compared to the largest site (Melbourne), 58% of sites showed TPR disparities >0.10. This was particularly evident in Hartford (−0.38, 95% CIs: −0.66–−0.11), Temple (−0.32, 95% CIs: −0.85–0.22) and Penn (−0.29, 95% CIs: −0.48–−0.09).

## Expert-led evaluation of LLM-generated summary reports

Experts (MA and DO) evaluated a randomly selected subset (10%) of summary reports generated by our best-performing model (Llama-3.3-70B-Instruct). Expert-generated symptom scores based on the summary reports alone correlated strongly with LLM-generated scores (r severity = 0.87; r frequency = 0.87) and researcher-rated scores (r severity = 0.86; r frequency = 0.82). LLM-generated and researcher-rated scores were less strongly correlated (r severity = 0.82; r frequency = 0.80).

a

b

![](images/page_5_chart_5.jpg)

Fig. 4 | Compute-performance trade-offs across model scales. Scatter plots relate subject-visit CHR-P detection performance (F1 score) to (a) token generation speed (tokens per second) and (b) peak GPU memory consumption and for each evaluated

Summary reports were generally accurate, with 93.3% fully representing symptom domain transcript content, while 5.6% had minor inaccuracies and 1.0% with moderate inaccuracies. However, LLM-generated confabulations that impacted scoring were present in 2.7% of reports, generally referring to statements of symptoms being distressing and impacting daily functioning from the scoring guidance, when this had not actually been reported in the transcripts. Moderate omissions (e.g. omitting discussions of substance use related to symptom onset, clarification of experiences being within the range of normal) were present in 0.8% and minor omissions (e.g. clarifications of frequency) in 1.0% of reports. There were no reports that omitted safety concerns raised in the symptom domain transcripts.

Experts (MA and DO) additionally evaluated the 15 cases where model outputs deviated the most from researcher-rated severity and frequency scores to understand systematic patterns of where the model performs poorly. In most of these cases (53%), the LLMs were pathologising experiences that, although unusual, are within the range of typical human experience and/or cultural norms (e.g. feeling mistrustful as a result of a particular adverse experience). In 27% of cases, there was discussion of symptoms outside of the symptom domain being assessed in the interview section, leading to overscoring by the LLMs. In 13% of cases, scores generated by LLMs were considered correct according to the transcript provided, suggesting that researcher-rated scores may use information outside of the transcript. In 7% of cases, LLMs misinterpreted discussion of a situation that led to over-scoring of the symptom domain (e.g. using gesture to communicate in certain instances, or relationship issues).

## Compute-performance trade-offs

We then examined operational trade-offs between model performance and inference cost by relating subject-visit F1 scores to peak GPU memory consumption and token generation speed, as shown in Fig. 4. As expected, performance improved with increasing resource requirements: models achieving the highest F1 scores generally required substantially greater peak GPU memory. Conversely, smaller models clustered at lower memory footprints but delivered more modest F1, consistent with the accuracy limitations observed in the subject-visit evaluation. We additionally quantified the association between F1 score and model size, observing strong positive correlations (Spearman ρ = 0.81, p < 0.001; Spearman $\rho = 0 . 7 6 ,$ p < 0.001 after log-transforming model size).

A similar trade-off was evident for throughput. Models with faster token generation tended to exhibit lower F1, whereas the highestperforming models operated at lower generation speeds (Fig. 4), reflecting an accuracy-latency constraint that is particularly salient for scalable CHR-P triage. Importantly, several mid-sized models occupied an intermediate regime, providing competitive F1 scores at markedly reduced memory demand and improved throughput relative to the largest models. These results motivate selecting model configurations based on the intended clinical operating point, balancing accuracy against hardware availability and acceptable latency for interview-driven workflows.

![](images/page_5_chart_13.jpg)

open-weight LLM. Each point represents a model; bubble area is proportional to model parameter count (model scale), and higher values on the y-axis indicate better detection performance.

On the basis of these compute-performance trade-offs, we identified gemma-3n-E4B-it as a particularly practical candidate for deployment. This model achieved a strong subject-visit F1 score while requiring only 21.13 GB peak GPU memory and sustaining \~7.59 tokens per second, placing it in a favourable regime of high throughput and low memory demand. These characteristics suggest that gemma-3n-E4B-it could be feasible for a wide range of clinical scenarios with limited GPU capacity, and motivate future work to evaluate efficient deployment pathways, including CPU-oriented serving architectures and, longer term, on-device inference on edge hardware such as smartphones. Importantly, this observation reflects a computational feasibility assessment only and should not be interpreted as a recommendation for immediate clinical deployment of the system.

## Discussion

Our findings demonstrate that open-weight LLMs can extract and score clinically relevant symptomatology from psychosis risk interview transcripts. Across a large, multi-site dataset of interview transcripts, LLMs achieved good classification performance for researcher-rated CHR-P criteria and strong correlations with researcher-rated symptom severity and frequency scores. These findings indicate that contemporary open-weight LLMs can be used to score CHR-P interviews for subtle psychotic symptoms to identify those most likely to reflect people at risk of psychosis, which has potential for increasing scalability of psychosis prevention.

The best-performing models (Llama-3.3-70B-Instruct; Qwen3-Next-80B) achieved good accuracy (80%) for classifying CHR-P status, driven by high sensitivity. This was complemented by accurate symptom severity and frequency scores, with strong correlations with researcher-rated scores (r ≈ 0.78–0.80) and similar intraclass correlations to those seen between trained raters $\mathrm{(ICC_{sec}=0.74, ICC_{freg}=0.75, ICC_{CAARMS/SIPS}=0.79-0.88^{11,24})}$ These intraclass correlations were lower than those seen for the PSYCHS in the AMP SCZ study $( \mathrm{ICC}_{\mathrm{PSYCHS}} = 0.97 )$ , however, this was based on training case vignettes rather than research participants<sup>25</sup>. This performance was attained through structured reasoning strategies with CoT prompting<sup>22</sup>. These findings align with emerging evidence that LLMs can identify the presence of depressive symptoms from interview transcripts<sup>26,27</sup> and psychiatric diagnoses from interview transcripts<sup>28,29</sup>. Notably, disagreements were typically confined to adjacent ordinal categories, suggesting that models capture underlying symptom severity even when precise scoring differs. Agreement with researcher-rated scores was strongest in perceptual abnormality domains and lower in less frequently represented or more context-dependent symptom domains. This variability highlights that while LLMs can approximate researcher ratings, performance remains uneven and dependent on both data representation and symptom characteristics. These symptoms are typically challenging to assess without specialist raters<sup>30</sup>, who have been trained in the use of psychometric instruments that typically determine service eligibility in clinical settings<sup>31</sup> or inclusion in research studies<sup>21,32</sup>.

Sensitivity was consistently high across models, often at the expense of specificity, reflecting a systematic tendency to overestimate severity and frequency scores. While perfect performance would be ideal, this pattern of performance may be acceptable in a screening context, as delayed identification is associated with longer pathways to care and worse outcomes<sup>5</sup>. In addition, subsequent steps in a stepped assessment framework can allow for more in-depth assessment by a clinician, particularly when given context of known failure modes, to address lower specificity. False positives are not completely neutral and the low specificity of these LLMs could lead to a substantial screening burden. More work is needed to improve the specificity of this framework and any prospective implementation would require calibration according to risk enrichment, local prevalence, service capacity and acceptable burden of false positives.

Algorithmic fairness analyses revealed minimal disparities across age, ethnicity, first language and gender. While still small, there was greater variability in performance across sites. This pattern could reflect heterogeneity in recruitment strategies or interviewing styles, which are known to influence CHR-P ascertainment under human rating conditions<sup>33</sup>, as well as the distribution of sample sizes and event rates, which differed substantially across sites. There was no apparent scaling of disparities according to model size, with our best-performing model displaying similar patterns of biases, which suggests that more advanced models may not resolve these disparities alone. Prompting strategies that are tailored to local settings may be an option to address these issues. Our findings reinforce recommendations from the broader LLM ethics literature<sup>17,18</sup> and mental health roadmaps<sup>34</sup>: the use of LLMs in this context should involve site-level tailoring, prospective auditing and continuous monitoring rather than assuming uniform performance across settings.

Evaluation of summary reports generated by the best-performing model (Llama-3.3-70B-Instruct) suggested that LLM-led summarisation of interview content may provide a clinically meaningful intermediate step to automated scoring. Symptom ratings derived from summaries alone correlated strongly with both LLM-generated and researcher-rated scores, exceeding the direct agreement between LLM and researcher ratings. This suggests that summaries adequately highlight key features from interview content. Overall accuracy was high, with 93.3% of summaries fully representing transcript content and 98.9% showing either full representation or only minor inaccuracies. However, confabulations that affected scoring were present in 3% of reports, typically unsupported claims of distress or functional impairment. As we focused solely on confabulations that affected scoring, this does mean that a larger proportion of summary reports may have contained confabulated inaccuracies that could affect downstream care. Omissions occurred in a minority of cases, particularly around relevant substance use or normalization of experiences. Importantly, no safety concerns were omitted. These findings underscore the promise of LLM-generated summaries for scalable clinical documentation but also highlight the importance of specialist oversight to detect inaccuracies that can have clinically significant impacts on patients’ care.

Several patterns emerged from assessing transcripts where models struggled the most. First, in some scenarios, participants described problems that were within the range of typical experience, which LLMs tended to score as clinically relevant. For example, a participant being concerned about being bullied could be scored high on suspiciousness by an LLM, an understandable response to victimisation in context. Second, pertinent information for one symptom domain may be mentioned in another (e.g. information about hearing voices could be disclosed when responding to questions for unusual thoughts and experiences). In the present study, transcripts were edited according to the sections of the psychometric interview, meaning that this type of information could have been missed. Using LLMs to identify relevant text from the full interview transcript or real-time scoring during the interview could be potential avenues to improve performance in future research.

As expected, model performance increased with model size (ρ = 0.81), but at the cost of higher memory consumption and lower token throughput. While larger models typically performed better than smaller ones, it remains to be determined whether their added accuracy justifies the increased requirement for computational resources, mostly in resource-constrained settings. For example, gemma-3n-E4B-it achieved strong performance with modest computational demand, suggesting it may be suitable for services with limited computing resources. Our focus on open-weight models also mitigates privacy concerns associated with transmitting sensitive psychiatric data to external APIs, which is a key ethical consideration in mental health LLM integration<sup>35,36</sup>. Development of a privacy-preserving route to allow use of frontier models would likely improve performance further than the open-weight models presented here, albeit at the greater computational requirements. The use of frontier models may also enable richer extraction of information from interviews to improve performance. For example, the CHR-P state is characterised not only by positive symptoms, but also by negative symptoms (e.g. blunted affect, alogia, avolition)<sup>37</sup>, which may be better detectable through clinical observation during an interview. In our current framework, these features are not well represented because the LLMs used are limited to text-based inputs. More advanced multimodal models could incorporate additional signals from speech (e.g. response latency or vocal characteristics) and video (e.g. facial expressions or body language), potentially allowing for a more comprehensive characterisation of participants’ psychopathology

There are also some limitations to consider. First, the interview transcripts were sourced from a research cohort of CHR-P individuals and healthy controls, which may inflate performance relative to clinical settings where those not meeting CHR-P criteria may exhibit a complex mixture of other psychopathologies. Second, we only had access to partial transcripts from the first 30 minutes of psychometric interviews, meaning that symptom domains in the later stages of the assessment were under-represented, particularly in participants who were more unwell. Sensitivity analyses restricting to complete interviews would therefore be biased towards participants with low symptom endorsement, hindering interpretation of any results. Analysing the full interview transcripts would therefore be a more representative test of the ability of LLMs to assess CHR-P criteria. However, we mitigated this by assessing CHR-P criteria at the symptom domain-level to ensure that results were not skewed by symptoms unassessed in the interview transcripts. Third, fairness analyses were constrained by subgroup sizes and demographic granularity. Moreover, as researcher-rated scores are considered the ground truth in these analyses, apparent fairness may be more reflective of pre-existing systematic biases within these settings (i.e. label bias) rather than true fairness. Fourth, we restricted our analysis to transcripts in the English language so these results may not generalise to interview content in other languages. Fifth, the limited number of available transcripts constrained our ability to perform supervised fine-tuning of the LLMs.

From the LLM perspective, we focused on open-weight instructiontuned models to maximize adherence to structured output formats. First, we did not evaluate frontier commercial LLMs in this study, given the practical and governance complexities of using externally hosted, remote proprietary models with sensitive mental health data. Second, we also did not assess “reasoning" or “think” LLM variants. Although such models may improve scoring performance, they may also increase the risk of so-called “reasoning hallucinations”<sup>39</sup>. Evaluating these models (for example, GPT-OSS and Qwen “Thinking” variants) therefore represents an important direction for future work in this space. Nevertheless, we also explored retrievalaugmented generation (RAG) by comparing each transcript to 12 exemplar vignettes from the CAARMS manual using cosine similarity, and injecting relevant examples into the prompt when similarity was low to emulate few-shot guidance. This approach did not improve performance and, in some cases, introduced RAG-related confabulations in which models echoed symptoms contained in the retrieved examples rather than the transcript evidence. In this work, we focused on GPT-style, decoder-only LLM architectures rather than BERT-style encoder models. Although encoder-based models can be highly effective for semantic classification, our primary objective was to obtain structured ratings together with a brief, evidence-based summary that supports interpretability and clinician review. Decoder-only LLMs naturally support this joint generation of scores and explanations within a single prompting framework, allowing the scoring decision and its justification to be tightly coupled. This design choice also aligns with the longer-term goal of enabling semi-automated clinical workflows in which models generate provisional ratings and concise summaries that can be efficiently reviewed and adjudicated by clinicians.

Our results demonstrate that open-weight LLMs have the potential to assess psychosis risk from research interview transcripts. While larger LLMs perform best, smaller models may be compute-efficient alternatives. These results highlight the promise of LLM-assisted assessment to improve psychosis prevention at scale, within a human-in-the-loop framework.

## Methods

All analysis followed the Transparent Reporting of a multivariable model for Individual Prognosis or Diagnosis - Large Language Models (TRIPOD-LLM) guidelines<sup>40</sup>) (see reporting checklist).

## Study design and unit of analysis

The primary unit of analysis was a transcript-domain instance, defined as a segment of a PSYCHS interview corresponding to one of 15 symptom domains, paired with researcher-rated severity and frequency scores. A total of n = 4691 transcript-domain instances were derived from 556 subject-visit assessments.

## Data source and preprocessing

We used data from the AMP-SCZ initiative (AMP-SCZ Release 3.0), a multi-site international clinical high-risk for psychosis (CHR-P) cohort with harmonized clinical assessments and centralized data processing<sup>21</sup>. Inclusion criteria for participants were: a) Aged 12–30 years inclusive, b) Ability to give informed consent (parental/guardian consent is obtained for participants aged <18 years), and c) Meeting either CHR-P or healthy control criteria. CHR-P participants met diagnostic criteria for CHR-P determined by the PSYCHS, a harmonized instrument designed to generate attenuated positive psychotic symptom severity and frequency ratings to ascertain diagnostic criteria compatible with both CAARMS and SIPS<sup>11–13</sup>. Healthy controls did not meet CHR-P criteria or have a current or past Cluster A personality disorder, were not receiving any current treatment with psychotropic medication, and did not have a family history (in first-degree relatives) of psychotic spectrum disorders. Exclusion Criteria were a) Antipsychotic medication exposure equivalent to a total lifetime haloperidol dose of >50 mg or current antipsychotic medication at time of baseline assessment, b) Documented history of intellectual disability, c) Past or current clinically relevant central nervous system disorder, d) Traumatic brain injury rated 7 or above on the Traumatic Brain Injury screening instrument,or e) Current or past psychotic disorder. More detail on study design is presented in ref. 21. Interviews were conducted between June 2022 and January 2025.

All analyses were conducted under existing ethics approvals governing AMP-SCZ data access and use via the NIMH Data Archive (NDA; approved project reference: 23638). In AMP-SCZ, language samples were collected using standardized protocols, including the PSYCHS semi-structured interview, with redacted, partial transcripts of the first 30 min of the PSYCHS interview made available through NDA data releases<sup>41</sup>,42. The PSYCHS is a psychometric interview that assesses 15 distinct positive symptoms categorised into three primary groups: attenuated delusions, attenuated hallucinations, and attenuated thought disorder. The interviews were led by trained research assistants and included a mix of verbatim inquiries and semi-structured follow-up queries. The duration of these interviews varies depending upon participants’ symptoms and communication style, ranging from 30 min for those who do not have many symptoms to over two hours for those who experience many psychotic-like symptoms. These interviews were conducted at multiple time points during the study: at screening/baseline and at 1, 2, 3, 6, 12, 18, and 24-month followups. Although the full interview was recorded, only the first 30 min were transcribed manually.

Transcription was performed by the HIPAA-compliant transcription service company TranscribeMe! using human transcribers. Transcription was conducted in a “full” verbatim style. This approach captures speech in writing with the greatest possible accuracy, preserving utterances exactly as spoken. As such, the transcripts include filler words, grammatical errors, and nonlinguistic utterances. Each speaker is sequentially labelled (e.g., S1 and S2) according to the order in which they first started to speak in the interview, with S1 typically being a research team member. The transcripts were also detailed with timestamps at the second-level accuracy. The transcript was divided into entries, with each entry representing a change in the speaker. Human editors from TranscribeMe! carefully review the transcripts for protected health information and personally identifiable information. This includes names, geographic details smaller than a state, specific dates related to individuals, contact information, and any unique identifying numbers. An analysis of the AMP SCZ Release 2 data revealed that only 0.17% (SD = 0.0038) of words were redacted, suggesting minimal potential impact on overall results.

We accessed transcripts and corresponding clinical rating variables via the NDA in accordance with AMP-SCZ Data Use Certification and release documentation<sup>43</sup>. CHR-P status, symptom severity scores and symptom frequency scores were measured using PSYCHS. We used de-identified (redacted) partial PSYCHS interview transcripts, paired with researcherderived severity and frequency scores as well as CHR-P status. From the available AMP-SCZ transcript corpus, we curated a study-specific subset of n = 4691 complete symptom domain transcripts derived from 556 subject-visit assessments, each with matched severity and frequency scores for each item.

Before model inference, transcripts underwent standard preprocessing to improve robustness and comparability across sites and releases. We normalized formatting and speaker-turn structure (interviewer vs participant) and removed common artifacts introduced by transcription and redaction (for example, repeated placeholders and broken delimiters), while preserving the original semantic content and temporal order of the dialogue<sup>41</sup>. Further preprocessing was performed manually by the research team to segment each transcript according to the 15 individual symptom domains, according to the ordering of the PSYCHS interview questions.

Because the available transcripts contained only the first 30 min of each interview, some participants may have met CHR-P criteria based on symptom domains not represented in the transcript excerpts. To address this, CHR-P status was re-evaluated for each participant visit using only the symptom domains contained within the available transcripts, in accordance with PSYCHS guidance documentation.

## Symptom scoring task and pipeline overview

Figure 1 summarizes the end-to-end workflow used to produce structured CHR-P symptom scores from transcript text. The scoring task covered 15 symptom domains spanning: (i) unusual thoughts and experiences; (ii) suspiciousness; (iii) unusual somatic ideas; (iv) ideas of guilt; (v) jealous ideas; (vi) unusual religious ideas; (vii) erotomanic ideas; (viii) grandiosity; (ix) auditory; (x) visual; (xi) olfactory; (xii) gustatory (xiii) tactile; and (xiv) somatic perceptual abnormalities; and (xv) disorganized communication/ expression. For each domain, the model was required to output an ordinal severity/intensity score and an ordinal frequency score (0–6) consistent with PSYCHS anchors, together with a short evidence-based summary.

Model outputs were returned in a structured format, programmatically parsed and merged across domains, and subjected to automated validation (schema checks, value-range checks, and internal consistency checks) prior to statistical evaluation and feasibility profiling.

## Structured prompting for LLM scoring

We evaluated whether LLMs can infer severity and frequency scores directly from psychometric interview text using inference-time prompting. We constructed a library of 15 domain-specific prompts (see Supplementary Information), one per symptom domain, each specifying: (i) the domain definition and a scoring rubric aligned to the rating scheme used in AMP-SCZ; (ii) anchor descriptions for absent/low/moderate/high endorsement; (iii) instructions to base ratings strictly on explicit evidence in the provided text; and (iv) a strict output schema.

For each transcript–domain instance, the model received the transcript formatted as speaker turns to preserve attribution and conversational context. When symptom-specific segmentation was available, we provided the corresponding segment; otherwise, we provided the full partial transcript and instructed the model to focus only on evidence relevant to the target domain. Prompts included CoT style instructions<sup>22</sup> to encourage systematic evidence identification while constraining the returned output to a machine-readable object.

The required output was a JSON object with three fields: severity, frequency, and summary. Severity and frequency were constrained to integers in the permissible range (0–6). The summary was constrained to 3–5 sentences and required to quote or paraphrase the minimal supporting evidence, explicitly noting uncertainty when evidence was insufficient. An example schema is shown

```txt
below:
{
"severity": <integer>,
"frequency": <integer>,
"summary": "<evidence-based justification in 3-5
sentences>"
}
```

Outputs were programmatically validated for well-formed JSON, presence of required fields, and integer values within the permissible range (0–6). Generations that failed schema validation were retained for post hoc repair. In the analysis pipeline, we attempted to recover severity and frequency values from the returned text using a three-stage fallback procedure. First, we searched for a fenced JSON block (for example, a json{…} block); if parsing succeeded and both scores were valid integers, the output was repaired. If this failed, we searched the full text for the first balanced JSON object, including JSON embedded within other text. If no valid JSON could be extracted, we applied regular-expression patterns to identify numeric values associated with severity and frequency (for example, severity: 4” and frequency: 2”); if both values were recovered and valid, the output was repaired. If all three strategies failed, severity and frequency were left missing for that transcript-item pair.

For each transcript, we applied the relevant prompts across the 15 symptom domains to obtain domain-specific severity and frequency scores and corresponding summaries, and aligned these outputs to researcher-rated scores for evaluation.

## Model deployment and inference configuration

Given the sensitivity ofmental health interview data and the requirements of clinical governance, we did not use commercial or closed-source models. Models evaluated included Llama-3.2-1B-Instruct, gemma-3n-E2B-it, Llama-3.2-3B-Instruct, medgemma-1.5-4b-it, gemma-3n-E4B-it, Llama-3.1-8B-Instruct, Phi-3-medium-4k-instruct, medgemma-27b-it, Qwen3-30B-A3B-Instruct-2507, Llama-3.3-70B-Instruct and Qwen3-Next-80B-A3B-Instruct, with parameter sizes ranging from 1B to 80B.

Models were deployed locally on secure institutional infrastructure. Specifically, models were hosted either on King’s College London CREATE HPC with two NVIDIA A100 GPUs (80 GB memory each) or a University of Oxford server equipped with five NVIDIA RTX A6000 GPUs (48 GB memory each). This configuration provided sufficient GPU memory and throughput to support inference with 80B-parameter models, which represented the largest model class evaluated in this study, while keeping all transcript data within the institutional security perimeter. All experiments were conducted in a controlled software environment using Python 3.11.13, PyTorch 2.8.0, and the Hugging Face transformers library (v4.57.1).

All models were executed using the corresponding Hugging Face LLM checkpoints with sampling disabled to maximize reproducibility. We used deterministic decoding (temperature set to 0), such that at each generation step the next token was selected as the most probable token under the model (i.e., greedy decoding). Inference was run with batch size 1, and we issued a single query per transcript-domain instance, ensuring that each output was uniquely determined by the input text and prompt. Models in the small parameter regime were served on a single GPU, whereas larger models were distributed across multiple GPUs to accommodate memory requirements and maintain stable throughput.

## Performance metrics

We quantified agreement between LLM-derived scores and researcherderived scores using a combination of classification and correlation metrics.

For assessing CHR-P criteria, we first derived binary labels using symptom severity and frequency scores alongside PSYCHS criteria for each symptom domain. If a participant met PSYCHS criteria on any symptom domain with available transcript data, we considered them to meet CHR-P criteria. We then computed accuracy, sensitivity, specificity, precision and F1 from the confusion matrix. We additionally computed Matthew’s Correlation Coefficient. These metrics were computed only when both outcome classes were present in the evaluated subset.

For assessing accuracy of scoring symptom severity and frequency scores, we computed Pearson correlation coefficients (r) and corresponding p-values using pairwise complete observations. Correlations were reported only when at least three paired observations were available. To quantify absolute agreement on an interval scale, we computed the intraclass correlation coefficient ICC(A,1), corresponding to a two-way random-effects model with absolute agreement for single measurements (often reported as ICC2). ICC was estimated by restructuring paired researcher- and model-rated scores into a long format with two raters (researcher vs model) and a unique target index for each paired observation; ICC values were reported only when at least three pairs were available. We additionally computed the area under the receiver operating characteristic curve (AUC).

For algorithmic fairness, we assessed the impact of age (over 18s [reference], under 18s), ethnicity (White [reference], Asian, Black, Mixed, Other), first language (English [reference], other), gender (Male [reference], Female, Non-binary, Different Identity), and site (Melbourne [reference], Birmingham, Calgary, Cambridge, Georgia, Hartford. King’s College London, Montreal, Mt. Sinai, Northwell, Oregon, Penn, Pitt, Singapore, Temple, UC Irvine, UNC, WashU, Yale). For each characteristic, we computed demographic parity and equalised odds (for both true positive rate and false positive rate). 95% CIs were computed through 2000 bootstraps to provide estimates of variability.

## Evaluating summary reports

We selected 10% of outputs from the best-performing LLM to evaluate, stratifying by symptom domain, severity score and frequency score to maximise generalisability to the full set of transcripts.

Two authors with expertise in CHR-P interviews (MA and DO) reviewed each summary report independently, scoring symptom severity and frequency according to PSYCHS scoring criteria, blinded to LLM-generated and researcher-rated scores. Correlations between scores based on the reports and (i) LLM-generated scores; (ii) researcher-rated scores were calculated using Pearson’s correlation coefficients (r).

In addition, we rated quality of the summary, indexed by accuracy to the transcript (scored 1–5), presence of confabulations impacting scoring, severity of omitted information (scored none, minor, moderate or major) and safety (missed mentions of risks to self or others).

## Hard cases and systematic failure modes

We ranked all symptom domain transcripts according to: Rank A: the most deviated overall (distance across all 11 LLMs) and Rank B: the most deviated relative to the top-performing models across the three model size groups. We selected 15 cases based on the sum of these ranks, representing the largest deviations in scoring.

Two authors with CHR-P interview training (MA and DO) reviewed 15 cases independently and derived failure themes through consensus meetings.

## Compute-performance trade-offs

Compute-performance trade-offs (peak GPU memory and token generation speed) were estimated on NVIDIA RTX A6000 GPUs using a standardized micro-benchmark: 20 subjects were randomly selected and the same set of prompts was executed five times per subject. We recorded peak GPU memory usage and tokens-per-second during generation and summarized these measurements to compare operational feasibility across model scales.

## Data availability

Data presented in this paper are available in the National Institute of Mental Health (NIMH) Data Archive (NDA). On the NDA site (NIMH Data Archive—AMPSCZ), there is information about available data and how it can be obtained.

## Code availability

The analysis code supporting this study is publicly available at [https://github.com/tndrg/CHRP\_LLM](https://github.com/tndrg/CHRP_LLM).

Received: 9 April 2026; Accepted: 16 June 2026;

Published online: 23 July 2026

## References

1. Gore, F. M. et al. Global burden of disease in young people aged 10–24 years: a systematic analysis. Lancet 377, 2093–2102 (2011).

2. Benrimoh, D. et al. On the proportion of patients who experience a prodrome prior to psychosis onset: a systematic review and metaanalysis. Mol. Psychiatry 29, 1361–1381 (2024).

3. Inns, M. et al. Can we detect the undetected? Comparing the prodromes of individuals with first episode psychosis detected and undetected by clinical high-risk for psychosis services: an electronic health record study. Schizophr. Bull. [https://academic.oup.com/schizophreniabulletin/advance-article/doi/10.1093/schbul/sbaf201/8329341](https://academic.oup.com/schizophreniabulletin/advance-article/doi/10.1093/schbul/sbaf201/8329341) (2025).

4. Fusar-Poli, P. The clinical high-risk state for psychosis (CHR-P), version II. Schizophr. Bull. 43, 44–47 (2017).

5. Fusar-Poli, P. et al. Services for people at high risk improve outcomes in patients with first episode psychosis. Acta Psychiatr. Scand. 133, 76–85 (2016).

6. Burke, T. et al. Proportion and characteristics of young people in a first-episode psychosis clinic who first attended an at-risk mental state service or other specialist youth mental health service. Schizophr. Res. 241, 94–101 (2022).

7. Fusar-Poli, P. et al. Development and validation of a clinically based risk calculator for the transdiagnostic prediction of psychosis. JAMA Psychiatry 74, 493–500 (2017).

8. Fusar-Poli, P. & Oliver, D. Clinical high risk vs population-level prevention of mental disorders: a false dichotomy. World Psychiatry (in press).

9. Oliver, D. et al. Using electronic health records to facilitate precision psychiatry. Biol. Psychiatry 96, 532–542 (2024).

10. Oliver, D. & Fusar-Poli, P. Can critical components of effective early intervention in psychosis also advance early detection and preventive care for young people at risk? Brit. J. Psychiatry 1–3, [https://www.cambridge.org/core/product/identifier/S0007125026105935/type/journal\_article](https://www.cambridge.org/core/product/identifier/S0007125026105935/type/journal_article) (2026).

11. Yung, A. R., Yuen, H. P., McGorry, P. D. et al. Mapping the onset of psychosis: the comprehensive assessment of at-risk mental states. Aust. N.Z. J. Psychiatry 39, 964–971 (2005).

12. Miller, T. J., McGlashan, T. H., Rosen, J. L. et al. Prodromal assessment with the structured interview for prodromal syndromes and the scale of prodromal symptoms: predictive validity, interrater reliability, and training to reliability. Schizophr. Bull. 29, 703–715 (2003).

13. Woods, S. W. et al. Development of the psychs: Positive symptoms and diagnostic criteria for the caarms harmonized with the sips. Early Interv. Psychiatry 18, 255–272 (2024).

14. Oliver, D. et al. Prognostic accuracy and clinical utility of psychometric instruments for individuals at clinical high-risk of psychosis: a systematic review and meta-analysis. Mol. Psychiatry 27, 3670–3678 (2022).

15. National Institute for Health and Care Excellence. Psychosis and schizophrenia in adults: Prevention and management. Tech. Rep. CG178, National Institute for Health and Care Excellence, London, UK. [https://www.nice.org.uk/guidance/cg178](https://www.nice.org.uk/guidance/cg178) (2014).

16. Stefana, A. et al. The Mini-CAARMS: Development and validation of a short version of the comprehensive assessment of at risk mental states to facilitate preventive psychiatry. Schizophrenia Bull. 52, sbaf146 (2025).

17. Thirunavukarasu, A. J. et al. Large language models in medicine. Nat. Med. 29, 1930–1940 (2023).

18. Li, H. et al. Ethics of large language models in medicine and medical research. Lancet Digital Health 5, e333–e335 (2023).

19. Gabriel, S., Puri, I., Xu, X., Malgaroli, M. & Ghassemi, M. Can AI relate? Testing large language model response for mental health support. In Findings of the Association for Computational Linguistics, EMNLP 20242206-2221 (Association for Computational Linguistics, 2024).

20. Adhikary, P. K. et al. Exploring the efficacy of large language models in summarizing mental health counseling sessions: benchmark study. JMIR Ment. Health 11, e57306 (2024).

21. Wannan, C. M. J., Nelson, B., Addington, J. et al. Accelerating medicines partnership® schizophrenia (AMP® SCZ): rationale and study design of the largest global prospective cohort study of clinical high risk for psychosis. Schizophr. Bull. 50, 496–512 (2024).

22. Wei, J. et al. Chain-of-thought prompting elicits reasoning in large language models.Adv. Neural Inf. Process. Syst. 35, 24824–24837 (2022).

23. Yang, J. et al. StructEval: Benchmarking LLMs’ capabilities to generate structural outputs. In Transactions on Machine Learning Research. [https://openreview.net/forum?id=buDwV7LUA7](https://openreview.net/forum?id=buDwV7LUA7) (2026).

24. Woods, S. W., Walsh, B. C., Powers, A. R. & McGlashan, T. H. Reliability, validity, epidemiology, and cultural variation of the structured interview for psychosis-risk syndromes (SIPS) and the scale of psychosis-risk symptoms (SOPS). In Handbook of Attenuated Psychosis Syndrome Across Cultures (eds Li, H., Shapiro, D. I. & Seidman, L. J.) 85–113 (Springer International Publishing, 2019). [https://link.springer.com/10.1007/978-3-030-17336-4\_5](https://link.springer.com/10.1007/978-3-030-17336-4_5).

25. Addington, J. et al. Baseline clinical characterization of participants in the accelerating medicines partnership schizophrenia program. Schizophr. Bull. Open 6, sgaf012 (2025).

26. So, J. -h et al. Aligning large language models for enhancing psychiatric interviews through symptom delineation and summarization: pilot study. JMIR Form. Res. 8, e58418 (2024).

27. Teferra, B. G. et al. Leveraging large language models for automated depression screening. PLOS Digital Health 4, e0000943 (2025).

28. Jarvers, I. et al. MINI-KID interviews with adolescents: a corpus-based language analysis of adolescents with depressive disorders and the possibilities of continuation using Chat GPT. Front. Psychiatry 15, 1425820 (2024).

29. Galatzer-Levy, I. R., McDuff, D., Natarajan, V., Karthikesalingam, A. & Malgaroli, M. The capability of large language models to measure psychiatric functioning. Preprint at [http://arxiv.org/abs/2308.01834](http://arxiv.org/abs/2308.01834).(2023).

30. Strelchuk, D., Wiles, N., Derrick, C., Zammit, S. & Turner, K. Identifying patients at risk of psychosis: a qualitative study of GP views in South West England. Brit. J. General Pract. 71, e113–e120 (2020).

31. Estradé, A. et al. Mapping the implementation and challenges of clinical services for psychosis prevention in England. Front. Psychiatry 13, 945505 (2023).

32. Tognin, S. et al. PSYSCAN multi-centre study: baseline characteristics and clinical outcomes of the clinical high risk for psychosis sample. Schizophrenia 11, 66 (2025).

33. Fusar-Poli, P. et al. The dark side of the Moon: meta-analytical impact of recruitment strategies on risk enrichment in the clinical high risk state for psychosis. Schizophr. Bull. 42, 732–743 (2016).

34. Stade, E. C. et al. Large language models could change the future of behavioral healthcare: a proposal for responsible development and evaluation. npj Ment. Health Res. 3, 12 (2024).

35. Lawrence, D., Kaye, S., Ali, M. et al. Opportunities and risks of large language models in mental health. JMIR Mental Health. [https://pmc.ncbi.nlm.nih.gov/articles/PMC12016790/](https://pmc.ncbi.nlm.nih.gov/articles/PMC12016790/) (2024).

36. Kéri, P., White, L. A., Oliver, D. & Fusar-Poli, P. Empowering experts by experience to guide ethical precision psychiatry. Biol. Psychiatry 96, 517–518 (2024).

37. Salazar De Pablo, G. et al. Negative symptoms in children and adolescents with early-onset psychosis and at clinical high-risk for psychosis: systematic review and meta-analysis. Br. J. Psychiatry 223, 282–294 (2023).

38. Wang, J. et al. A comprehensive review of multimodal large language models: performance and challenges across different tasks. Preprint at [https://arxiv.org/abs/2408.01319](https://arxiv.org/abs/2408.01319) (2024).

39. Sun, Z., Wang, Q., Wang, H., Zhang, X. & Xu, J. Mechanistic detection and mitigation of hallucination in large reasoning models. In The Fourteenth International Conference on Learning Representations (ICLR, 2026).

40. Gallifant, J. et al. The TRIPOD-LLM reporting guideline for studies using large language models. Nat. Med. 31, 60–69 (2025).

41. Bilgrami, Z. R. et al. Collecting language, speech acoustics, and facial expression to predict psychosis and other clinical outcomes: strategies from the AMP® SCZ initiative. Schizophrenia 11(1), 125 (2025).

42. AMP SCZ® observational study protocol (nct05905003). [https://cdn.clinicaltrials.gov/large-docs/03/NCT05905003/Prot\_000.pdf](https://cdn.clinicaltrials.gov/large-docs/03/NCT05905003/Prot_000.pdf) (2022). Accessed 2025-12-31.

43. AMP SCZ Team. AMP SCZ data reference manual (AMP SCZ Team, 2025). Version v10 (includes Data Release 3.0 reference materials).

## Acknowledgements

This project was supported by an award from Neuromatch, Inc. as part of the Generative AI for Mental Health Research Accelerator, funded by Wellcome Trust Limited. The funder(s) had no role in study design; data collection, analysis, or interpretation; writing of the manuscript; or the decision to submit for publication. M.T., T.K., A.M., I.S., P.M. and D.O. are supported by the National Institute for Health and Care Research (NIHR) Oxford Health Biomedical Research Centre. G.K.M. is supported by the NIHR Cambridge Biomedical Research Centre (NIHR203312) and the NIHR Applied Research Collaboration East of England. T.Z. is supported by the NIHR Maudsley Biomedical Research Centre. The views expressed are those of the author(s) and not necessarily those of the NHS, the NIHR or the Department of Health and Social Care. A.M. is supported by a Wellcome Trust Early Career Award (304693/Z/23/Z). PFP is supported by #NEXTGENERATIONEU (NGEU), funded by the Ministry of University and Research (MUR), National Recovery and Resilience Plan (NRRP), project MNESYS (PE0000006) – A Multiscale integrated approach to the study of the nervous system in health and disease (DN. 1553 11.10.2022).

## Author contributions

T.Z., A.N.-H., P.M. and D.O. conceptualised the study. T.Z., A.T., A.N.-H. and D.O. conceptualised the large language model (LLM) pipeline. T.Z. implemented the LLM pipeline and deployed models. M.A. and D.O. performed expert evaluation of summary reports. T.Z., T.J. and D.O. accessed and verified the data, and ran the statistical analyses. T.Z. and D.O. wrote the initial draft of the manuscript. All authors (T.Z., A.T., M.T., M.A., T.J., M.R.B., T.K., A.M., G.K.M., M.M.N., I.S., P.F.-P., A.N.-H., P.M. and D.O.) drafted, edited and approved the final version of the manuscript.

## Competing interests

G.K.M. has received consultancy fees from Ieso Digital Health outside of the current study. M.M.N. is a Principal Applied Scientist at Microsoft AI. P.F.P. has received research funds or personal fees from Lundbeck, Angelini, Menarini, Sunovion, Boehringer Ingelheim, Mindstrong, Proxymm Science, outside the current study. D.O. has received consultancy fees from Google DeepMind outside of the current study.

## Additional information

Supplementary information The online version contains supplementary material available at [https://doi.org/10.1038/s41746-026-02928-4](https://doi.org/10.1038/s41746-026-02928-4).

Correspondence and requests for materials should be addressed to Taiyu Zhu or Dominic Oliver.

Reprints and permissions information is available at [http://www.nature.com/reprints](http://www.nature.com/reprints)

Publisher’s note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Open Access This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by/4.0/](http://creativecommons.org/licenses/by/4.0/).

© The Author(s) 2026