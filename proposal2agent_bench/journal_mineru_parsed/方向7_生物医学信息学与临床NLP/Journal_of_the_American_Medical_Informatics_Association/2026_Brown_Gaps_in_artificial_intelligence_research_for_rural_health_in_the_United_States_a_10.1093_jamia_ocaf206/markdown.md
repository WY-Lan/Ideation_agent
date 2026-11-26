Review

# Gaps in artificial intelligence research for rural health in the United States: a scoping review

**Katherine E. Brown , PhD**�<strong><sup>1</sup></strong> **and Sharon E. Davis , PhD**<strong><sup>1</sup></strong>

<sup>1</sup>Department of Biomedical Informatics, Vanderbilt University Medical Center, Nashville, TN 37203, United States �Corresponding author: Katherine E. Brown, PhD, Department of Biomedical Informatics, Vanderbilt University Medical Center, 2525 West End Avenue, Suite 1475, Nashville, TN 37203, United States (katherine.brown@vumc.org)

## Abstract

**Objective:** Artificial intelligence (AI) has impacted healthcare at urban and academic medical centers in the US. There are concerns, however, that the promise of AI may not be realized in rural communities. This scoping review aims to determine the extent of AI research in the rural US. **Materials and Methods:** We conducted a scoping review following the PRISMA guidelines. We included peer-reviewed, original research studies indexed in PubMed, Embase, and WebOfScience after January 1, 2010 and through April 29, 2025. Studies were required to discuss the development, implementation, or evaluation of AI tools in rural US healthcare, including frameworks that help facilitate AI development (eg, data warehouses).

**Results:** Our search strategy found 26 studies meeting inclusion criteria after full text screening with 14 papers discussing predictive AI models and 12 papers discussing data or research infrastructure. AI models most often targeted resource allocation and distribution. Few studies explored model deployment and impact. Half noted the lack of data and analytic resources as a limitation. None of the studies discussed examples of generative AI being trained, evaluated, or deployed in a rural setting.

**Discussion:** Practical limitations may be influencing and limiting the types of AI models evaluated in the rural US. Validation of tools in the rural US was underwhelming.

**Conclusion:** With few studies moving beyond AI model design and development stages, there are clear gaps in our understanding of how to reliably validate, deploy, and sustain AI models in rural settings to advance health in all communities. **Key words:** artificial intelligence; machine learning; large language models; rural healthcare; US healthcare.

## Introduction

A commonly understudied health inequality in biomedical informatics is the divide in access to informatics advances between urban and rural areas in the United States. The dissemination of informatics tools such as healthcare artificial intelligence (AI) to rural communities has critical implications. For example, commonly used sepsis detection models<sup>1</sup> and hospital readmission models<sup>2</sup> have demonstrated variation in discrimination and calibration performance across facilities within the same healthcare system. Such differences in performance may translate to differential accrual of the benefits of AI-enabled care across communities receiving care in urban and rural areas. Rural communities, while sparsely populated compared to cities, represent �56 million people (�18% of the US population) based on Centers for Medicare and Medicaid Services (CMS) designation of rural and borderline rural areas.<sup>3</sup> While the existence of multiple classification measures defining rurality complicates studies of rural areas, the simplest definition in the US is an area (eg, ZIP code tabulation area, county) that is not considered urban.<sup>4</sup> For example, rurality can be defined at the county-level through the use of Rural-Urban Continuum Codes (RUCC),<sup>5</sup> which range between 1 indicating highly urban areas and 9 indicating highly rural areas. Using the common classification scheme of rural counties having RUCC scores of 4-9,<sup>5,6</sup> �43 million people live in rural communities and 61% of US counties are deemed rural.<sup>6</sup> All US states except New Jersey and Rhode Island contain at least one rural county and in 36 states at least half of the counties are designated as rural. Thus any delay in or barrier to the diffusion of healthcare AI innovation to rural communities leaves a considerable gap and millions of patients that may not benefit from emerging technologies.

Rural populations in the US face a growing barrage of differences in care and health outcomes compared to their urban counterparts. This includes, for example, higher mortality rates for trauma,<sup>7</sup> stroke care,<sup>8</sup> and cancer<sup>9</sup> than urban areas. There are multiple potential factors that may contribute to this disparity. First, there is a shortage of general practice<sup>10–12</sup> and specialty medicine<sup>13–15</sup> physicians working in rural areas. This limits the ability of rural populations to access necessary medical care in a timely fashion and for the limited number of providers to effectively serve patients. Hospitals and medical centers in rural America have also been closing at alarming rates.16 These hospital closures not only further impact ease and availability of healthcare access<sup>17</sup>,18 but also have a negative economic impact<sup>19</sup> on the surrounding community. This could further limit local residents’ ability to access care and potentially perpetuate negative health outcomes. Under recent legislation, Medicaid payments—which have been vital to sustained operation of rural and community medical centers—are scheduled to be massively reduced, which researchers estimate will result more medical center closures for these already vulnerable communities.<sup>20</sup>

Given the health disparities and limited healthcare resource in rural areas, advances in care delivery, diffusion of knowledge, and increased efficiencies enabled by innovative AI tools may be particularly beneficial and essential to rural healthcare providers and communities. Yet, in addition to the rural-urban healthcare divide, there is growing evidence across the country and world that there is a rural-urban digital divide<sup>21</sup> with respect to adoption of nascent technology such as broadband internet<sup>22–24</sup> and electronic health records (EHR).<sup>25</sup> Moreover, rural communities have historically been associated with late majority and laggards in adopting technological innovations by theories such as the diffusion of innovation.<sup>26</sup> Thus, we seek to better understand whether this rural-urban digital divide is impacting the development and adoption of AI tools in rural healthcare facilities.

Artificial intelligence—herein defined as discriminative models such as machine learning (ML) and generative models such as large language models (LLMs)—promises to enhance clinical care. Our focus is on clinical interactions with AI tools to support patient care and enable clinical practice. Some examples, among many, include improved diagnostics<sup>27,28</sup> increased care efficiency,<sup>29</sup> and reductions in provider workloads.<sup>30</sup> While these benefits are particularly needed in rural communities, AI development and deployment of have thus far primarily impacted healthcare at urban and academic medical centers. Current research in improving reliability and applicability of AI models in clinical settings is also evolving primarily through work in urban and academic medical centers. Recent research from Stanford University<sup>31</sup> explored the end-to-end development of an automated system to deploy AI models based on clinician request in the EHR. Stanford University<sup>31</sup> and Vanderbilt University Medical Center,<sup>32</sup> among others, are already focusing on sustainable AI solutions by developing and evaluating systems that monitor deployed AI in real-time to identify concerns such as performance and fairness drift. While these developments and research may provide insights and tools that could be leveraged in rural care, the specific needs for smaller and community medical centers may be overlooked in work aimed at deployments in urban and academic facilities and this oversight result in additional disparities in the ability of rural patients to access and receive the highest possible quality of care.

We posit that simply applying existing AI models from urban or academic medical centers alone may not be enough to provide rural areas with sustainable, equitable access to healthcare AI. First, AI models are known to not perform as well at when transferred to new sites with distinct patient populations and care practices.<sup>33</sup> Moreover, performance of AI models can change over time.<sup>34,35</sup> Given the relative sparsity of patients at any one rural site and the likelihood that these sites may not have the appropriate analytic resources, rural medical centers may not have capacity to localize models developed elsewhere, to train their own models, design locally responsive implementation strategies, or maintain models over time.<sup>36</sup> Additionally, the distinct patient populations in rural areas may have different distributions of demographic, environmental, and clinical variables.<sup>37</sup> Models developed on urban populations may also underrepresent rural-centric subgroups and fail to include critical exposures unique to rural communities. Such underrepresentation and misspecification may cause these models to have lower overall performance when transferred to rural sites, known as hidden stratification.<sup>38,39</sup> Given the fundamental differences between urban and rural communities, there is a substantial need for AI models, methods, and best practices to be specifically developed and optimized for rural areas.

The current focus on AI deployments in urban areas and the history of US urban-rural digital divides raises concerns that the promise of AI may not be realized in rural communities. We focus on the US due to the combination of advancements in biomedical AI and clinical informatics that has occurred alongside limited, national adoption of health information exchanges despite an environment of decentralized and independent healthcare institutions. Thus, a more thorough understanding of the current state and barriers to use of AI in rural care facilities is essential for the medical and public health communities to advance the health of rural populations and reduce geographic health disparities. We conducted a scoping literature review to answer the following research questions: How has research in AI for rural healthcare evolved? For what tasks and with which techniques has AI been developed or evaluated in the rural US? What gaps, if any, exist with the application of AI in rural US healthcare? What challenges, if any, limit the development, implementation, or evaluation of AI in the rural US?

## Materials and Methods

The PRISMA scoping review checklist (PRISMA-ScR)<sup>40</sup> can be found in [Table S1](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf206#supplementary-data). An Open Science Foundation repository is available at the following link: [https://osf.io/rz2xe/?view\_only=66f708fb7c6b4cfda582c7d1e2e5378d](https://osf.io/rz2xe/?%20view_only=66f708fb7c6b4cfda582c7d1e2e5378d)

## Search strategy and eligibility criteria

We searched PubMed, Embase, and WebOfScience for literature describing AI development or use at medical centers in the rural United States. We broadly define medical center as any organization providing inpatient or outpatient medical care. [Table S2](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf206#supplementary-data) provides the full queries used to retrieve literature for review using key terms such as “rural health” and “artificial intelligence,” “data science,” or “clinical decision support.” We included peer-reviewed, original research studies indexed after January 1, 2010 and through our search date of April 29, 2025. We opted to use January 1, 2010, as the start date of our search to align with passage of the HITECH Act legislating adoption of EHR systems.<sup>41</sup> Studies were required to discuss the development, implementation, or evaluation of AI tools in rural US healthcare, including frameworks that facilitate AI development (eg, data warehouses). We consider AI technologies that are developed in the rural US or developed outside the rural US and applied or validated in the rural US. We included both EHR-based implementations and non-EHR-based implementations. To ensure papers were not excluded due to using a non-standard definition of rurality, we included papers based on self-declared development or validation in a rural area in a state or territory of the United States. This strategy also accounts for organizational constraints possibly preventing detailed disclosure of site locations that are indeed rural. [Table S3](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf206#supplementary-data) provides the population-concept-context table for this review.

After a pre-screening review of selected titles, we discovered 2 papers that would likely be cited by titles relevant to this scoping review. The first was an editorial by Cecchetti,<sup>42</sup> and the second a research article detailing the development of a clinical data resource that explicitly includes the rural US.<sup>43</sup> Thus, any studies citing either were also included for screening.

## Data charting and synthesis

We used Covidence<sup>44</sup> to facilitate the organization, title and abstract screening, and full-text screening of references. Covidence tracks all references throughout the review process, enables adjudication of discrepancies among reviewers, and summaries the screening process for reporting of results. After removing duplicates, each abstract was screened for eligibility by both authors and discrepancies discussed for consensus. For studies with eligible abstracts, the full text was screened for eligibility by both authors, with any reasons for exclusion noted and discrepancies again discussed until we reached consensus.

## Data extraction and analysis

For those studies deemed eligible after full text screening, we extracted publication, geographic, clinical, and AI model information. We identified these data points to (1) quantify the maturity of AI in the rural US, (2) elucidate a clearer understanding of data resources used or available for use, and (3) understand how rurality is captured in the AI literature. We collected publication year and type (eg, conference proceedings, journal article). We documented the state (if available) and geographic region (derived from state as necessary) of the first author’s institution, last author’s institution, origin of data, and location at which the AI tool was developed, evaluated, or implemented. For external models evaluated as a baseline or comparison at a rural medical facility, we did not collect information on the original model development location. We also collected information regarding the medical specialty and clinical task for which the AI was developed or applied. Additionally, we extracted information regarding what, if any, formal definition of rurality was used in each study. If this information was not available, we determined if enough information was disclosed such that a determination of rurality based on RUCC codes, CMS ambulance fee schedule, or population density could be estimated (see Table 1). Non-rurality determinations by our team did not disqualify studies from inclusion if the study authors stated the work was conducted in a rural area.

In each study, we determined if the AI developed or evaluated was predictive (eg, a ML model predicting a diagnosis or clinical prognosis) or generative (eg, a LLM generating clinical summaries or extracting information from clinical notes) along with the underlying learning algorithm (eg, random forest, gradient boosted tree, neural network, GPT-3.5). We collected details on the evaluation strategy for the AI model and whether the work was an implementation study. We also determined which stage(s) of the AI lifecycle defined by De Silva and Alahakoon<sup>45</sup> were reported in the study. We consolidated the 19 detailed stages of the proposed AI lifecycle<sup>45</sup> into 3 broad categories: design (ie, problem formulation and data acquisition), develop (ie, model develop and initial evaluation), and deploy (ie, model deployment, evaluation, and monitoring). We noted the type of data used in the AI (eg, structured EHR data, clinical text) and determined if the data was from a single rural medical center, multiple medical centers (eg, across multiple institutions affiliated with an academic medical center), or a nationwide cohort (eg, All of Us<sup>46</sup>). Finally, we collected any information related to limitations or barriers to AI in rural healthcare as disclosed in the “Discussion” or “Limitations” sections of each paper.

We used Google Forms to facilitate consistent extraction of relevant details and exported all data for analysis in Python. All plots were generated with Matplotlib and GeoPandas.

## Results

First, we present general findings across all papers retrieved in our scoping review. We then consider results from papers considering AI model research and infrastructure research separately. Finally, we consider challenges noted across all papers retrieved from our study.

## General findings

Our search strategy returned 2792 studies. After removing duplicates, 2601 studies were included in our initial title and abstract screening. This first screening step eliminated 2373 studies, leaving 228 for full text review and 26 studies meeting inclusion criteria after full text screening (Figure 1). Many studies (n ¼ 22, 85%) were journal articles and the remaining 15% (n ¼ 4) were papers published in conference proceedings. Table 2 provides an overview of the 14 papers

Table 1. Summarization of definitions of rurality.

| Name | Possible values/interpretation | Definition |
| --- | --- | --- |
| RUCC | Categorical. 1-9. 1—most urban 9—most rural | Categorization of US counties by urbanization. |
| RUCA codes | Categorical. 1-9. 1—most urban 9—most rural | Categorization of sub-county census tracts in US by proximity of urban areas. |
| Population density | Numerical. Lower values are associated with areas more likely to be rural. | Measured as the ratio of people per unit of land area (ie, square miles). |
| HRSA eligibility | Categorical. Yes/No Rurality of geographical location is one factor | Denotes eligibility of location for a rural health grant from the Health Resources and |
| Urban influence code | for eligibility. Categorical. 1-9. 1—most urban 9—most rural | Services Administration. Categorization of US counties by urbanization. |

![](images/page_3_image_2.jpg)

Figure 1. PRISMA scoping review flowchart illustrating the screening process. Created in BioRender. Brown, K. (2025) [https://BioRender.com/jt6i6tu](https://BioRender.com/jt6i6tu).

that discussed predictive AI models and Table 3 describes the 12 papers that discussed data or research infrastructure. No studies discussed generative AI models trained, evaluated, or deployed in a rural setting. Figure 2 shows how the literature evolved over time. Between 2010 and 2013, research focused on predictive AI over data or research infrastructure. By 2015, there was an equal number of predictive modeling and infrastructure papers. Work in data and research infrastructure dominated this landscape between 2015 and 2021. During this time, total work in predictive AI for rural US health was initially stagnant (2014-2017) before seeing slight growth (2018-2021). In 2022, both predictive AI and infrastructure literature increased substantially, and from 2022, predictive AI studies again outnumbered infrastructure contributions.

We also examined the medical specialty for both predictive modeling and infrastructure papers. For studies of predictive AI, models were commonly related to the COVID-19 pandemic $(n = 3, \sim 21\%)$ of predictive AI subset, 4% total) and cardiology outcomes $(n = 2, \sim 14\%)$ of predictive AI subset, 8% total). The remaining 9 (64% of predictive AI subset, 35% total) explored a wide variety of medical specialties,

<table><tr><td colspan="10">Table 2. Summary chart describing the data collection for the predictive ML papers included in our review.</td></tr><tr><td>Year Type</td><td></td><td>Data</td><td>ML type</td><td>Validation type</td><td>Metrics</td><td>Medical specialty</td><td>Prediction task</td><td>Lifecycle stage(s)</td><td>Formal definition of rurality used</td><td>Information pro- vided to estimate rurality</td></tr><tr><td>47 2013 CP</td><td></td><td>EHR, Other</td><td>Tree Ensemble</td><td>Holdout (bootstrapped)</td><td>C-statistic</td><td>Cardiology</td><td>30-day readmission for heart failure</td><td>Design, Develop</td><td>None</td><td>State region</td></tr><tr><td>48 2022 JA</td><td></td><td>EHR</td><td>Tree Ensemble</td><td>Holdout (1×)</td><td>Root mean squared error, Pearson&#x27;s correlation</td><td>Orthopedic Sur- gery/LOS Prediction</td><td>LOS prediction after total joint replace- ment including hip,</td><td>Design, Develop</td><td>Population Density</td><td>N/A</td></tr><tr><td>49 2021 JA</td><td></td><td>Other</td><td>Deep Learning (LSTM)</td><td>External Validation (Temporal)</td><td>Discounted cumulative grain (DCG)</td><td>COVID-19</td><td>knee, and shoulder Recommend counties of increased inciden-</td><td>Design, Develop,</td><td>RUCC</td><td>N/A</td></tr><tr><td>50 2019 JA</td><td></td><td>PDB</td><td>Unsupervised Learning</td><td>None performed</td><td>N/A</td><td>Operations</td><td>ces for intervention Calculating efficiency of the provision of a single health service</td><td>Deploy Design</td><td>Population Den- sity, US Census designation,</td><td>N/A</td></tr><tr><td>51 2012 JA</td><td></td><td>EHR</td><td>Logistic regression</td><td>External Validation (Geographic)</td><td>TPR/Sensitivity/Recall, Specificity, C-statistic/ ÁUROC, FPR, FNR,</td><td>Trauma</td><td>massive blood transfu- sion protocol for trauma patients</td><td>Design, Develop</td><td>FQHC status Population Density</td><td>N/A</td></tr><tr><td>52 2021 JA</td><td></td><td>EHR</td><td>Tree Ensemble</td><td>Holdout (1x)</td><td>PPV, NPV Accuracy, F1-Score, Preci- sion, TPR/Sensitivity/ Recall, Specificity, C-</td><td>COVID-19</td><td>Predict extent of healthcare utiliza- tion by COVID pos-</td><td>Design, Deploy</td><td>RUCA</td><td>N/A</td></tr><tr><td>72 2023 JA</td><td></td><td>EHR</td><td>Logistic regression,</td><td>Clinical trial</td><td>statistic Correlation between pre- dicted/true events</td><td>Cardiology</td><td>itive patients Cardiovascular disease risk management</td><td>Deploy</td><td>None</td><td>Hospital System</td></tr><tr><td>53 2013 JA</td><td></td><td>EHR</td><td>Logistic regression</td><td>External Validation (Temporal)</td><td>TPR/Sensitivity/Recall, Specificity, PPV, NPV</td><td>Internal Medicine</td><td>Predict risk of 30 day readmission</td><td>Design, Develop</td><td>Region Population</td><td>N/A</td></tr><tr><td>54 2022 JA</td><td></td><td>PDB</td><td>Tree Ensemble, Single DT</td><td>None performed (Variable Importance)</td><td>No quantitative ML metrics</td><td>Oncology</td><td>Predicting breast can- cer tumor stage at diagnosis by county</td><td>Design, Develop</td><td>RUCC, Region Population, Urban Influence</td><td>N/A</td></tr><tr><td>55 2018 CP</td><td></td><td>EHR,</td><td>Logistic regression,</td><td>k-fold cross-</td><td>C-statistic</td><td>Obstetrics</td><td>Prediction of preterm</td><td>Design,</td><td>Code None</td><td>None</td></tr><tr><td>56 2022 JA</td><td></td><td>Other EHR</td><td>Single DT Logistic regression</td><td>validation Clinical trial</td><td>No quantitative ML metrics</td><td>Endocrinology</td><td>birth Pre-diabetes detection</td><td>Develop Develop, Deploy</td><td>RUCA</td><td>N/A</td></tr><tr><td>57 2022 JA</td><td></td><td>EHR, Clinical</td><td>Tree Ensemble, Non- tree ensemble, Logistic regression,</td><td>External Validation (Temporal), k-fold</td><td>Accuracy, F1-Score, Recall, Precision,</td><td>Primary Care</td><td>Identify medical rea- son for patient</td><td>Design, Develop</td><td>FQHC status</td><td>N/A</td></tr><tr><td>58 2022 JA</td><td>EHR,</td><td>Text Clinical</td><td>Single DT Tree Ensemble, Gaus- sian Process, KNN,</td><td>cross-validation k-fold cross-</td><td>G-score, Balanced Accuracy Accuracy, F1-Score, Recali, Precision,</td><td>COVID-19</td><td>appointment Predicting covid-19 test results based on</td><td>Design,</td><td>FQHC status</td><td>N/A</td></tr><tr><td>59 2023 JA</td><td></td><td>Text EHR</td><td>Unsupervised Learning Tree Ensemble, Linear</td><td>validation Holdout (1x)</td><td>G-score, Balanced Accuracy C-statistic</td><td>Neurology</td><td>testing reason Predicting age of</td><td>Develop Develop</td><td></td><td>State region, Hos-</td></tr><tr><td>Abbreviations: CP = Conference Proceedings; JA = Journal Article; PDB = publicly available, non-EHR database. Data denoted as other contains billing data, health department data or a combination of biological</td><td></td><td></td><td>Regression</td><td></td><td></td><td></td><td>&quot;young strokes&quot;</td><td></td><td></td><td>pital System Capabilities</td></tr></table>

Table 3. Summary chart describing the data collection for the infrastructure papers included in our review.

| Citation | Year | Article type | Data | Medical specialty | Formal definition of rurality used | Information provided to estimate rurality |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | 2022 JA |  | PDB, surveys, reporting, administrative data, | N/A | None | County |
| 61 | 2019 | JA | non-traditional health measures PDB | N/A | None | State region |
| 62 | 2020 | JA | N/A | N/A | None | County State region |
| 63 | 2014 | JA | EHR, | N/A | FQHC status | N/A |
| 64 | 2013 | JA | Clinical Text EHR, | N/A | None | State region |
| 65 | 2016 | CP | Clinical Text EHR | Endocrinology | None | State region |
| 66 | 2015 | CP | EHR, Clinical Text, Operational, Financial, | N/A | None | None |
| 67 | 2018 JA |  | Quality Measures EHR, | Cardiology | None | County |
| 68 | 2013 |  | Clinical Text EHR | N/A |  |  |
| 69 | 2022 | JA JA | EHR, Clinical Text, PDB, | COVID-19 | None None | State region State region |
| 70 | 2022 JA |  | billing data EHR, PDB | Oncology | HRSA Eligibility, |  |
| 71 | 2016 JA |  | N/A | Quality | Region Population FQHC status | N/A N/A |

CP ¼ Conference Proceedings; JA, Journal Article; PDB ¼ Public, non-EHR database.

Cumulative Trend Chart by Year Published and Contribution

![](images/page_5_chart_6.jpg)

Figure 2. Cumulative trend chart comparing predictive ML and infrastructure contributions by year.

including endocrinology, internal medicine, neurology, obstetrics, oncology, primary care, trauma, orthopedic surgery, and hospital operations. Half of the infrastructure papers $( n   =   6 ,$ 23% total) were not concerned with a single specialty but focused on assimilating EHR data from inpatient and outpatient settings. The remaining infrastructure papers included tools focused on supporting analyses for COVID-19, cardiology, endocrinology, oncology, public health, and quality improvement.

Studies of AI in rural health included researchers and communities from across the US (see Figure 3), highlighting broad interested in AI across diverse rural communities. Approximately 8% (n ¼ 2) of studies did not list the state or US region in which data were collected and one study included data from Puerto Rico—a US territory. Of the papers that addressed the development or validation of predictive AI models, 79% (n ¼ 11, 42% total) were authors by researchers from the same state from which some or all of the data originated.

![](images/page_6_image_2.jpg)

Figure 3. Geographic heatmaps of first author, senior author, and data origin per paper.

## Predictive AI models

We collected the type of predictive algorithms commonly used in AI research in the rural US. This information could help to elucidate the computational capabilities of rural healthcare centers and the diffusion of advanced modeling methods. The most common predictive algorithms were tree ensembles such as gradient-boosted trees or random forests (n ¼ 7/14, 50% of predictive AI subset). Logistic regression (n ¼ 6/14, 43%) and non-ensemble decision trees (n ¼ 3/14, 21%) were the next most frequent, followed by linear regression (n ¼ 2/14, 14%), and various forms of unsupervised learning (n ¼ 2/14, 14%). Adaboost (a non-tree-based ensemble), deep learning in the form of long short-term memory (LSTM) networks, Gaussian processes, and k-nearest neighbors were each used in a single study. Three-fourths of studies (79%, n ¼ 11) conducted model validation, one study pursued multiple forms of model validation, and 2 studies did not present validations. The most common validation procedures (n ¼ 3/14 papers each, 21%) were temporal data splitting, random data splitting with a single holdout test set, and k-fold cross-validation. Two papers (14%) evaluated a pre-dictive model as part of a clinical trial. Finally, one paper (7%) performed geographic external validation. The most common validation metric was binary area under the receiver operating characteristic curve (AUROC, equivalent C-statistic).

The types of data included in developed or validated models can also elucidate the capabilities of rural healthcare centers to apply AI advances to benefit their local populations. Of the papers discussing predictive models, almost 80% (n ¼ 11/14) used structured EHR data. The next most common data source was clinical narrative text (eg, notes and clinical summaries) and publicly available, non-EHR data sources, each being used in 2 papers (14%). One paper each (7%) used billing data, health department data or a combination of biological and environmental data. In 71% of predictive modeling papers (n ¼ 10/14), data originated from a resource combining information from multiple rural medical providers, and the remaining 29% (n ¼ 4/14) used data from a single rural medical center. Four papers (29%) used data originating from an independent, non-academic medical center, and 14% (n ¼ 2/14) used data from an academic medical center with rural satellite sites or data not associated with a medical center (ie, external data sources/publicly available datasets).

Of the papers discussing predictive models, 10 (72%) applied a definition of rurality to contextualize their study. The most common definitions used were whether the site was a federally qualified health center (FQHC) and population density. Population density is clear measure of rurality. However, facilities designated as FQHC may be in rural or urban areas, with FQHC alone only indicating community disadvantage rather than community size. For those studies self-identifying as occurring in a rural setting but only providing FQHC as a defining characteristic, we confirmed rurality of the study location using Census data to confirm whether population density of the described area was less than 500 people per square mile. Studies also documented rurality with governmental classifications systems such as the RUCC and rural-urban commuting area (RUCA) codes.

Two studies<sup>49,52</sup> specifically included both urban and rural data to compare model performance across this dimension. Differences in model performance between rural and urban subpopulations were not always noted; however, when noted and statistically significant, models performed better in urban populations than in rural populations. Two studies<sup>48,51</sup> compared the performance of novel or existing models in rural areas to previously reported model performance information—significant differences in model performance between rural and urban subpopulations were noted, with both studies advocating for region- and population-specific model development strategies.

To understand the maturity of AI implementations in rural healthcare, we investigated the phases of the AI development lifecycle associated with each research study. Of the predictive AI papers, 79% (n ¼ 11) contained an aspect of the design phase, 79% (n ¼ 11) contained an aspect of the develop phase, and 29% (n ¼ 4) contained an aspect of the deploy phase. Two papers (14%) could be considered as implementation studies. Both implementation studies<sup>56,72</sup> noted difficulties with adoption of the AI tools due to limited financial and technical resources.

## Infrastructure

Our review highlighted several initiatives, such as the Appalachian Informatics Platform,<sup>62</sup> that could support AI development and dissemination in rural healthcare settings. Most such studies were undertaken in the western US (n ¼ 7/12, �58%). The majority of infrastructure papers (11 of 12, 92%) accessed structured EHR data as the primary data source. Two papers included publicly available data or clinical narrative text (17% each), and one paper (8%) accessed data from a health information exchange, including public health departments laboratory data, billing, operational, and quality measures in their database. All papers used data combined across multiple sources.

All infrastructure papers focused on data collection. Data harmonization (n ¼ 9/12, 75%) was a common concern and half of the infrastructure papers (n ¼ 6/12) sought to provide data visualization tools. One paper (8%) aimed to enable data sharing across institutions. Most papers (n ¼ 9/12, 75%) did not explicitly mention support for AI as a current or future use case of the infrastructure. Two infrastructure papers (n ¼ 2/12) included tools to support predictive analytics and one paper demonstrated the development of an AI model. Two papers explicitly noted AI modeling as a future direction for the described or evaluated infrastructure tools. Of papers discussing infrastructure development, 3 (25%) reported a standard or non-standard definition of rurality, with FQHC used most frequently. The remaining 9 papers disclosed the availability geographic information that could be used to estimate a standard definition of rurality.

## Challenges to AI in rural healthcare

Table 4 presents challenges for AI development and deployment in rural settings that are explicitly mentioned in the “Discussion” and “Limitations” sections of each of the reviewed studies. The most common acknowledged challenges were a lack of reliable, high quality data sources and small data volumes. Small data volumes represent an important challenge to robust model development, rigorous model validation, and successful localization of AI models developed in other communities. The next most highlighted challenge was a lack of data science expertise at rural healthcare facilities. The existing urban-rural healthcare divide, lack of data harmonization and low data quality, and lack of technical infrastructure were also noted. Other challenges included differences in disease prevalence and patient demographics across geographic regions, difficulties in organizational/community engagement, lack of medical staff or medical staff training in informatics tools, and the need for AI governance. These challenges highlight technical, organizational, and workforce related barriers to AI research and adoption that may require more robust guidance and recommendations for AI-enabled healthcare; geographic diffusion of expertise through workforce development programs; and broad investments in infrastructure and data sharing capacity.

## Discussion

We now synthesize our results in the context our research questions. First, we discuss how research in AI has evolved. Then, we discuss trends in tasks and techniques, gaps in the research, and challenges noted in the current literature. Finally, we present limitations of this scoping review.

Table 4. Distribution of challenges present in each paper covered in our scoping review.

| Challenge | Number of papers (%) |
| --- | --- |
| Lack of reliable data sources/volume | 13 (50%) |
| Lack of data science expertise | 8 (30.77%) |
| Existing urban-rural healthcare divide | 7 (26.92%) |
| Lack of data harmonization | 7 (26.92%) |
| Lack of technical infrastructure | 7 (26.92%) |
| Differences in disease prevalence | 5 (19.23%) |
| Differences in demographics | 4 (15.38%) |
| Difficulties in organizational/ | 4 (15.38%) |
| community engagement |  |
| Lack of work evaluating clinical | 3 (11.54%) |
| prediction models to rural communities |  |
| Lack of staff or staff training | 2 (7.69%) |
| Need for AI governance | 2 (7.69%) |
| Lack of non-data science, non-clinical expertise | 1 (3.85%) |

## Evolution of research

Research on AI solutions for rural healthcare mirrors the adoption of EHR systems in the rural US. After an initial surge in research in 2013 and 2014, new contributions in rural AI development slowed until 2022 and then increased, in part, as a response to the coronavirus pandemic. This initial interest in AI development correlates with the HITECH Act<sup>41</sup> incentivizing the adoption and use of EHR systems in American healthcare systems—including in the rural US— and the pandemic reigniting investments in AI and EHR extensions such as telehealth tools. Rural healthcare centers, however, continue to lag behind urban sites in EHR<sup>73</sup> and telehealth adoption.<sup>74</sup> Our review highlights a continued need for investments in EHR data infrastructure, workforce expertise, and computational resources are needed to advance AI in rural healthcare. As research into rural healthcare informatics and AI advances, the field’s broader understanding of adoption and impact on care would also benefit from consistent use of standardized definitions of rurality.<sup>75</sup>

## Tasks and techniques

For predictive AI models, applications in rural healthcare most commonly targeted resource allocation and distribution. We noted several attempts to predict resource utilization surrounding COVID-19 testing needs and case distributions. This was likely pursued as an attempt to predict where public health agencies could efficiently direct resources to help mitigate strain induced by surging caseloads and limited healthcare capacity. There were few AI solutions targeting acute medical events faced by rural patients, such as trauma and stroke. Outcomes are worse for rural patients suffering from these events<sup>7,8</sup> and as such these conditions pose an opportunity for AI to improve care for rural patients. The limited availability of clinicians trained in these time-critical specialties in rural areas often necessitates patients with such conditions be transferred to larger, more resourced hospitals. We posit that it is possible to improve health outcomes for these patients by developing and evaluating targeted AI models for these scenarios to improve accessibility of care resources, speed diagnoses, and support effective care transfers.

Practical limitations may be influencing and limiting the types of AI models evaluated in rural US medical facilities. The most frequent models employed, tree-based ensembles such as random forests and gradient-boosting trees, are common and powerful algorithms that do not require the same levels of energy or computational overhead as neural networks and LLMs.<sup>76</sup> This means such models may be more feasible for implementation at rural medical centers where computational resources may be limited. We observed few explorations of deep learning and advanced neural network models, including generative AI such as LLMs, in rural health care settings. Deep learning was utilized in one paper to pre-dict counties in West Virginia likely to face an increase in COVID-19 infections using non-text epidemiological data.<sup>49</sup> No generative AI models were captured in our review. We also did not find studies translating advances in AI-based pathology and radiology diagnostic tools to rural communities. These well-researched and successful use cases of deep learning<sup>77–80</sup> could be particularly useful at rural medical centers with limited specialty providers and support more efficient remote care. Rural healthcare centers may outsource pathology and radiology services<sup>81</sup>; however, we did not see any evaluation studies of such implementations. Specialized deep learning models, however, require intensive and expensive computational power, which may be infeasible for small, rural medical centers. We note this lack of research into deep learning for rural US healthcare has introduced a rural-urban divide in AI technologies—widening the existing rural-urban healthcare divide. Unfortunately, this divide is likely to expand if research into generative AI does not include evaluating performance for rural US healthcare and improving accessibility to underserved communities.

## Research gaps

Our review highlighted few studies of AI moving beyond the design and develop stages, leaving a clear gap in our understanding of how to deploy and sustain AI models in rural settings. Several challenges noted in the reviewed studies may provide insight into this lack of translation from research to implementation. Multiple papers noted a lack of technical infrastructure and dedicated staff to train and validate AI solutions. This may be attributed to a lack of funding, which was another common barrier to adoption. Limited data resources and sample sizes for training complex models, evaluating model performance, and measuring the impact of deployed tools also pose a unique challenge for rural healthcare facilities. Further research is needed to enhance the translation of stateof-the-art modeling techniques into effective AI tools for use in the rural US, including exploring partnerships between academic medical centers and rural communities; solutions to logistic challenges of such partnerships, including data and resource sharing; and exploration of novel data augmentation techniques to enhance data volumes.

Validation of AI tools in the rural US was underwhelming. The most common form of model validation was a single random holdout test set. In this paradigm, most available data is used for model training while a sample subset of unseen data is reserved for evaluation. This approach can provide overly optimistic indications of model performance and obscure indications of model overfitting if the test set by random chance provides an advantageous or disadvantageous split between training and validation data.<sup>82</sup> This may be of particular concern for small datasets from rural facilities where test sets are small and subject to high variability. Only one paper used multiple holdouts via bootstrapping, and 3 papers use a form of k-fold cross-validation. These techniques train and evaluate models multiple times using random partitions of the data to help provide more realistic assessments of model performance; however, these approaches may not address geographic or temporal generalizability. External validation is always recommended and was considered in 4 papers that performed multi-site external evaluation or temporal splitting for validation.

## Challenges to AI research

Reviewed studies highlighted a lack of reliable data sources or limited data volume as a potential challenge in developing and adopting AI. Patient-level EHR data was often limited to specific medical centers, which can only provide small sample sizes in rural communities. While existing multisite patientlevel EHR databases such as All of Us<sup>46</sup> or electronic ICU<sup>83</sup> contain proxies for rurality such as site ZIP-3 codes or site size, these sources are not widely used for research in AI for the rural US. Moreover, these databases may not reflect demographic or medical event prevalence of a specific rural area, a widely noted concern with model development and evaluation.<sup>84</sup> Synthetic data generation<sup>85</sup> and federated learning<sup>86</sup> are 2 technical approaches that could help mitigate these sample size and data representativeness concerns, but such approaches have yet to be applied to support AI in rural health and may require additional computational and analytic staff support.

## Limitations

We did not perform a complete critical appraisal of individual sources of evidence. This is a burgeoning subfield of informatics and the literature does not yet warrant a critical appraisal of each study’s methods. The goal of this scoping review is to summarize of the current state of the literature. Future work in a systematic review when the literature has matured should consider a more complete critical appraisal of the literature. Additionally, we acknowledge that the limited sample size of retrieved articles limits the generalizability of some of our findings. This will also require more maturity in the available body of research. There is a need to further quantify the impact of cost, data scarcity, and other challenges on the performance and adoption of AI in rural healthcare and evaluate strategies to help mitigate these concerns.

## Conclusion

Rural medical centers are overburdened and understaffed, making the promise of efficiency and improved care quality through AI tools particularly critical. In this work, we performed a scoping review of healthcare AI tools and infrastructure in the rural United States. Most predictive AI research focused on models for resource allocation using structured EHR data and common ML algorithms, such as ensembles of tree-based models, decision trees, and regression. The rural US faces challenges in data volume and quality, leading to less robust evaluation of predictive models. The lack of technical infrastructure, data science staffing, and funding have led to a growing urban-rural divide in AI research. Narrowing this divide is a growing necessity, especially with the rise of generative AI and the risk of further exacerbating the urban-rural divide if effective generative AI tools are not broadly available to all communities. Given the limited research into rural use of clinical AI and the challenges to deploying AI in rural settings, research and operational institutional partnerships, as well as policy initiatives, will be necessary to realize the promise of healthcare AI for all individuals and communities across the United States. Next steps for rural AI research include tailored methods for clinical AI model localization, validation, and monitoring; recommendations for AI implementation in resource limited settings; frameworks for multi-site coordination and AI governance; and evaluations of generative AI solutions in rural settings, including needs assessments, workflow integration, and impact assessments.

## Author contributions

Katherine E. Brown (Conceptualization, Data curation, Formal analysis, Investigation, Writing—original draft, Writing— review & editing) and Sharon E. Davis (Data curation, Formal analysis, Investigation, Supervision, Writing—original draft, Writing—review & editing)

## Supplementary material

[Supplementary material](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf206#supplementary-data) is available at [Journal of the American Medical Informatics Association](https://academic.oup.com/jamia) online.

## Funding

This study was supported by the National Institutes of Health (grant number T15LM007450). The funding agency was not involved in the design, conduct, or reporting of this study.

## Conflicts of interest

All authors declare no financial or non-financial competing interests.

## Data availability

Minimum necessary data to generate results presented in this paper are contained in this manuscript and [Supplementary Materials](https://academic.oup.com/jamia/article-lookup/doi/10.1093/jamia/ocaf206#supplementary-data). An Open Science Foundation repository is available at the following link: [https://osf.io/rz2xe/?view\_only=66f708fb7c6b4cfda582c7d1e2e5378d](https://osf.io/rz2xe/?view_only=66f708fb7c6b4cfda582c7d1e2e5378d)

## References

1. Lyons PG, Hofford MR, Yu SC, et al. Factors associated with variability in the performance of a proprietary sepsis prediction model across 9 networked hospitals in the US. JAMA Intern Med. 2023;183:611-612.

2. Brown KE, Malin BA, Davis SE. Rural medical centers struggle to produce well-calibrated clinical prediction models: data augmentation can help. medRxiv. 2025.06.16.25329699. 2025.

3. Ambulance Fee Schedule & ZIP Code Files j CMS [Internet]. [https://www.cms.gov/medicare/payment/fee-schedules/ambulance](https://www.cms.gov/medicare/payment/fee-schedules/ambulance)[accessed February 8, 2024].

4. Bureau UC. Census.gov. Urban and Rural. [https://www.census.gov/programs-surveys/geography/guidance/geo-areas/urban-rural.html](https://www.census.gov/programs-surveys/geography/guidance/geo-areas/urban-rural.html) [accessed July 15, 2025].

5. Rural-Urban Continuum Codes j Economic Research Service [Internet]. [https://www.ers.usda.gov/data-products/rural-urban-continuum-codes](https://www.ers.usda.gov/data-products/rural-urban-continuum-codes) [accessed September 23, 2025].

6. How We Define Rural j HRSA [Internet]. [https://www.hrsa.gov/rural-health/about-us/what-is-rural](https://www.hrsa.gov/rural-health/about-us/what-is-rural) [accessed March 11, 2025].

7. Newgard CD, Newgard CD, Fu R, et al. Evaluation of rural vs urban trauma patients served by 9-1-1 emergency medical services. JAMA Surg. 2017;152:11-18.

8. Gonzales S, Mullen MT, Skolarus L, Thibault DP, Udoeyo U, Willis AW. Progressive rural–urban disparity in acute stroke care. Neurology. 2017;88:441-448.

9. Henley SJ, Anderson RN, Thomas CC, Massetti GM, Peaker B, Richardson LC. Invasive Cancer Incidence, 2004–2013, and Deaths, 2006–2015, in Nonmetropolitan and Metropolitan Counties– United States. MMWR Surveill Summ. 2017;66:1.

10. Goodfellow A, Ulloa JG, Dowling PT, et al. Predictors of primary care physician practice location in underserved urban or rural areas in the United States: a systematic literature review. Acad Med. 2016;91:1313-1321.

11. Gong G, Phillips SG, Hudson C, Curti D, Philips BU. Higher US rural mortality rates linked to socioeconomic status, physician shortages, and lack of health insurance. Health Aff (Millwood). 2019;38:2003-2010.

12. Rabinowitz HK, Rabinowitz HK, Paynter NP, Paynter NP. The rural vs urban practice decision. JAMA. 2002;287:113-113.

13. Frohne N, Sarap M, Alseidi A, Buckingham L, Parikh PP. Why interested surgeons are not choosing rural surgery: what can we do now? J Surg Res. 2021;263:258-264.

14. Brumbaugh B, Goldman N, Nambudiri V, LaChance AH. The resident physician shortage reduction act: an opportunity to address the rural dermatology workforce deficit. J Am Acad Dermatol. 2022;87:1461-1464.

15. Reiter M, Wen LS, Allen BW. The emergency medicine workforce: profile and projections. J Emerg Med. 2016;50:690-693.

16. Kaufman BG, Thomas SR, Randolph RK, et al. The rising rate of rural hospital closures. J Rural Health. 2016;32:35-43.

17. McCarthy S, Moore D, Smedley WA, et al. Impact of rural hospital closures on health-care access. J Surg Res. 2021;258:170-178.

18. Wishner J, Solleveld P, Rudowitz R, Paradise J, Antonisse L. A look at rural hospital closures and implications for access to care. 2016. [https://www.kff.org/medicaid/a-look-at-rural-hospital-clo-sures-and-implications-for-access-to-care/](https://www.kff.org/medicaid/a-look-at-rural-hospital-closures-and-implications-for-access-to-care/) [accessed April 26, 2024].

19. Malone TL, Planey AM, Bozovich LB, Thompson KW, Holmes GM. The economic effects of rural hospital closures. Health Serv Res. 2022;57:614-623.

20. Nelb R. Additional hospital uncompensated care costs projected under proposed senate revisions to HR. Policy. 2025. [https://essen-tialhospitals.org/estimated-effects-of-h-r-1-on-hospital-uncom-pensated-care-costs-2/](https://essentialhospitals.org/estimated-effects-of-h-r-1-on-hospital-uncompensated-care-costs-2/) [accessed August 2, 2025].

21. Hindman DB. The rural-urban digital divide. J Mass Commun Q. 2000;77:549-560.

22. Lee HY, Kanthawala S, Choi EY, Kim YS. Rural and non-rural digital divide persists in older adults: internet access, usage, and attitudes toward technology. Gerontechnology. 2021;20:1-9.

23. Choi EY, Kanthawala S, Kim YS, Lee HY. Urban/rural digital divide exists in older adults: does it vary by racial/ethnic groups? J Appl Gerontol. 2022;41:1348-1356.

24. Olson K, Phillips A, Smyth JD, Stenger R. The urban–rural digital divide in internet access and online activities during the COVID-19 pandemic. Rural Sociol. 2025;90:e70012.

25. Greenberg AJ, Haney D, Blake KD, Moser RP, Hesse BW. Differences in access to and use of electronic personal health information between rural and urban residents in the United States. J Rural Health. 2018;34:s30-S38.

26. Galagedarage TM, Salman A. Issues in internet adoption and rural development: theory of the diffusion of innovation. J Dev Commun. 2015;26:10.

27. Liu NT, Salinas J. Machine learning for predicting outcomes in trauma. Shock Inj Inflamm Sepsis Lab Clin Approaches. 2017;48:504-510.

28. Li Y, Padman R. Enhancing end-stage renal disease outcome pre-diction: a multisourced data-driven approach. J Am Med Inform Assoc. 2026;33:26-36. [https://doi.org/10.1093/jamia/ocaf118](https://doi.org/10.1093/jamia/ocaf118)

29. Singh K, Shah NH, Vickers AJ. Assessing the net benefit of machine learning models in the presence of resource constraints. J Am Med Inform Assoc. 2023;30:668-673.

30. Liu S, McCoy AB, Wright AP, et al. Leveraging large language models for generating responses to patient messages-a subjective analysis. J Am Med Inform Assoc. 2024;31:1367-1379.

31. Corbin CK, Maclay R, Acharya A, et al. DEPLOYR: a technical framework for deploying custom real-time machine learning models into the electronic medical record. J Am Med Inform Assoc. 2023;30:1532-1542.

32. Salwei ME, Davis SE, Reale C, et al. Human-centered design of an artificial intelligence monitoring system: the Vanderbilt Algorithmovigilance Monitoring and Operations System. JAMIA Open. 2025;8:ooaf136. [https://doi.org/10.1093/jamiaopen/ooaf136](https://doi.org/10.1093/jamiaopen/ooaf136)

33. Lasko TA, Strobl EV, Stead WW. Why do probabilistic clinical models fail to transport between sites. NPJ Digit Med. 2024;7:53-58.

34. Davis SE, Lasko TA, Chen G, Siew ED, Matheny ME. Calibration drift in regression and machine learning models for acute kidney injury. J Am Med Inform Assoc. 2017;24:1052-1061.

35. Davis SE, Dorn C, Park DJ, Matheny ME. Emerging algorithmic bias: fairness drift as the next dimension of model maintenance and sustainability. J Am Med Inform Assoc. 2025;32:845-854.

36. Davis SE, Greevy RA, Fonnesbeck C, Lasko TA, Walsh CG, Matheny ME. A nonparametric updating method to correct clinical prediction model drift. J Am Med Inform Assoc. 2019;26: 1448-1457.

37. Krometis LA, Gohlke J, Kolivras K, Satterwhite E, Marmagas SW, Marr LC. Environmental health disparities in the central Appalachian region of the United States. Rev Environ Health. 2017;32: 253-266.

38. Oakden-Rayner L, Dunnmon J, Carneiro G, Re C. Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. Proceedings of the ACM Conference on Health, Inference, and Learning. ACM; 2020.

39. Seah J, Tang C, Buchlak QD, et al. Do comprehensive deep learning algorithms suffer from hidden stratification? A retrospective study on pneumothorax detection in chest radiography. BMJ Open. 2021;11:e053024.

40. Tricco AC, Lillie E, Zarin W, et al. PRISMA extension for scoping reviews (PRISMA-ScR): checklist and explanation. Ann Intern Med. 2018;169:467-473.

41. Burde H. THE HITECH ACT: an overview. AMA J Ethics. 2011;13:172-175.

42. Cecchetti A, Cecchetti A, Cecchetti AA. Why introduce machine learning to rural health care. Marshall J Med. 2018;4:3-7.

43. Manemann SM, St Sauver JL, Liu H, et al. Longitudinal cohorts for harnessing the electronic health record for disease prediction in a US population. BMJ Open. 2021;11:e044353.

44. Covidence Systematic Review Software [Internet]. Veritas Health Innovation; 2013. [www.covidence.org](http://www.covidence.org) [accessed March 1, 2024].

45. Silva DD, Alahakoon D. An artificial intelligence life cycle: from conception to production. Patterns [Internet]. 2022;3:1–11. [cited April 25, 2025] [https://www.cell.com/patterns/abstract/S2666-3899(22)00074-5](https://www.cell.com/patterns/abstract/S2666-3899%2822%2900074-5)

46. The “All of Us” Research Program. N Engl J Med. 2019;381:668–676.

47. Vedomske MA, Brown DE, Harrison JH. Random forests on ubiquitous data for heart failure 30-day readmissions prediction. 2013 12th International Conference on Machine Learning and Applications. IEEE; 2013:415-421.

48. Sridhar S, Whitaker B, Mouat-Hunter A, McCrory B. Predicting length of stay using machine learning for total joint replacements performed at a rural community hospital. PLoS One. 2022;17: e0277479.

49. Price BS, Khodaverdi M, Halasz A, et al. Predicting increases in COVID-19 incidence to identify locations for targeted testing in West Virginia: a machine learning enhanced approach. PLoS One. 2021;16:e0259538.

50. McGarvey RG, Thorsen A, Thorsen ML, Reddy RM. Measuring efficiency of community health centers: a multi-model approach considering quality of care and heterogeneous operating environments. Health Care Manag Sci. 2019;22:489-511.

51. Krumrei NJ, Park MS, Cotton BA, Zielinski MD. Comparison of massive blood transfusion predictive models in the rural setting. J Trauma Acute Care Surg. 2012;72:211-215.

52. Kasturi SN, Park J, Wild D, Khan B, Haggstrom DA, Grannis S. Predicting COVID-19–related health care resource utilization across a statewide patient population: model development study. J Med Internet Res. 2021;23:e31337.

53. Gildersleeve R, Cooper P. Development of an automated, real time surveillance tool for predicting readmissions at a community hospital. Appl Clin Inform. 2013;4:153-169.

54. Dong W, Bensken WP, Kim U, Rose J, Berger NA, Koroukian SM. Phenotype discovery and geographic disparities of late-stage breast cancer diagnosis across US counties: a machine learning approach. Cancer Epidemiol Biomarkers Prev. 2022;31:66-76.

55. Dong S, Feric Z, Li X, et al. A hybrid approach to identifying key factors in environmental health studies. 2018 IEEE International Conference on Big Data (Big Data). IEEE; 2018:2855-2862.

56. Desai J, Saman D, Sperl-Hillen JM, et al. Implementing a prediabetes clinical decision support system in a large primary care system:

design, methods, and pre-implementation results. Contemp Clin Trials. 2022;114:106686.

57. Abu Lekham L, Wang Y, Hey E, Khasawneh MT. Multi-label text mining to identify reasons for appointments to drive population health analytics at a primary care setting. Neural Comput & Appl. 2022;34:14971-15005.

58. Abu Lekham L, Wang Y, Hey E, Khasawneh MT. Multi-criteria text mining model for COVID-19 testing reasons and symptoms and temporal predictive model for COVID-19 test results in rural communities. Neural Comput Appl. 2022;34:7523-7536.

59. Abedi V, Lambert C, Chaudhary D, et al. Defining the age of young ischemic stroke using data-driven approaches. J Clin Med. 2023;12:2600.

60. Backonja U, Park S, Kurre A, et al. Supporting rural public health practice to address local-level social determinants of health across Northwest states: development of an interactive visualization dashboard. J Biomed Inform. 2022;129:104051.

61. Bekemeier B, Park S, Backonja U, Ornelas I, Turner AM. Data, capacity-building, and training needs to address rural health inequities in the Northwest United States: a qualitative study. J Am Med Inform Assoc. 2019;26:825-834.

62. Cecchetti AA, Bhardwaj N, Murughiyan U, Kothakapu G, Sundaram U. Fueling clinical and translational research in appalachia: informatics platform approach. JMIR Med Inform. 2020;8:e17962.

63. DeVoe JE, Gold R, Cottrell E, et al. The ADVANCE network: accelerating data value across a national community health center network. J Am Med Inform Assoc. 2014;21:591-595.

64. DeVoe JE, Sears A. The OCHIN community information network: bringing together community health centers, information technology, and data to support a patient-centered medical village. J Am Board Fam Med. 2013;26:271-278.

65. Harris DR, Harper TJ, Henderson DW, Henry KW, Talbert JC. Informatics-based challenges of building collaborative healthcare research and analysis networks from rural community health centers. 2016 IEEE-EMBS International Conference on Biomedical and Health Informatics (BHI). IEEE; 2016:513-516.

66. Kunjan K, Toscos T, Turkcan A, Doebbeling BN. A multidimensional data warehouse for community health centers. AMIA Annual Symposium Proceedings. 2015:1976.

67. Langabeer JR, Champagne-Langabeer T, Smith D. Developing a rural, community-based registry for cardiovascular quality improvement. Qual Manag Health Care. 2018;27:209-214.

68. Likumahuwa S, Song H, Singal R, et al. Building research infrastructure in community health centers: a Community Health Applied Research Network (CHARN) report. J Am Board Fam Med. 2013;26:579-587.

69. Romero L, Carneiro PB, Riley C, et al. Building capacity of community health centers to overcome data challenges with the development of an agile COVID-19 public health registry: a multistate quality improvement effort. J Am Med Inform Assoc. 2021;29:80-88.

70. Rose J, Dong W, Kim U, et al. An informatics infrastructure to catalyze cancer control research and practice. Cancer Causes Control. 2022;33:899-911.

71. Smith EA, Lapinski J, Lichty-Hess J, Pier K. Using health information technology and data to improve chronic disease outcomes in federally qualified health centers in Maryland. Prev Chronic Dis. 2016;13:E178.

72. Hauschildt J, Lyon-Scott K, Sheppler CR, et al. Adoption of shared decision-making and clinical decision support for reducing cardiovascular disease risk in community health centers. JAMIA Open. 2023;6:ooad012.

73. Anzalone AJ, Geary CR, Dai R, Watanabe-Galloway S, McClay JC, Campbell JR. Lower electronic health record adoption and interoperability in rural versus urban physician participants: a cross-sectional analysis from the CMS quality payment program. BMC Health Serv Res. 2025;25:128.

74. Perez K, Wisniewski D, Ari A, Lee K, Lieneck C, Ramamonjiarivelo Z. Investigation into application of AI and telemedicine in rural communities: a systematic literature review. Healthcare. MDPI; 2025:324.

75. Hardy J, Wyche S, Veinot T. Rural HCI research: definitions, distinctions, methods, and opportunities. Proc ACM Hum-Comput Interact. 2019;3:1-33.

76. Blockeel H, Devos L, Fr�enay B, Nanfack G, Nijssen S. Decision trees: from efficient prediction to responsible AI. Front Artif Intell. 2023;6:1124553.

77. Van Leeuwen KG, De Rooij M, Schalekamp S, Van Ginneken B, Rutten MJCM. How does artificial intelligence in radiology improve efficiency and health outcomes? Pediatr Radiol. 2022;52: 2087-2093.

78. Casati B, Bjugn R. Structured electronic template for histopathology reporting on colorectal carcinoma resections: five-year followup shows sustainable long-term quality improvement. Arch Pathol Lab Med. 2012;136:652-656.

79. Nandish S, Pratibha RJ, Nandini NM. Natural language processing approaches for automated multilevel and multiclass classification of breast lesions on free-text cytopathology reports. JCO Clin Cancer Inform. 2022;6:e2200036.

80. Eng D, Eng D, Khandwala N, et al. Artificial intelligence algorithm improves radiologist performance in skeletal age assessment: a prospective multicenter randomized controlled trial. Radiology. 2021;301:692–699.

81. Boland GWL. The impact of teleradiology in the United States over the last decade: driving consolidation and commoditization of radiologists and radiology services. Clin Radiol. 2009;64: 457-460.

82. Moons KGM, Kengne AP, Grobbee DE, et al. Risk prediction models: II. External validation, model updating, and impact assessment. Heart. 2012;98:691-698.

83. Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. Sci Data. 2018;5:180178.

84. Mehrabi N, Morstatter F, Saxena N, Lerman K, Galstyan A. A survey on bias and fairness in machine learning. ACM Comput Surv. 2022;54:1-35.

85. Liu Y, Stouffs R, Theng Y. Development of synthetic patient data to support urban planning for public health. In: Werner L, Koering D, eds. Nanyang Technological University; 2020:315-322.

86. Xu J, Glicksberg BS, Su C, Walker P, Bian J, Wang F. Federated learning for healthcare informatics. J Healthc Inform Res. 2021;5:1-19.