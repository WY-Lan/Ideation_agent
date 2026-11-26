# Cell Reports Medicine

# Tumor-on-chip as a personalized platform for rapid drug testing in breast cancer

## Graphical abstract

![](images/page_0_image_4.jpg)

## Highlights

• Personalized tumor-on-chip models enables 4-day drug sensitivity testing in breast cancer

• Drug profiles show strong concordance with in vivo PDX responses

## Authors

• Tumor-on-chip models can be generated with minimal biopsy material

Clara Helal, Lé a Pinon, Juliette Jin, ..., Maria Carla Parrini, Luc Cabel, Sté phanie Descroix

Helal et al. reports a patient-derived ToC platform that enables rapid (4-day) functional drug profiling of breast cancer samples, including patient biopsies. This platform distinguishes between drugsensitive and drug-resistant profiles and shows strong concordance with in vivo responses in patient-derived xenograft models, highlighting its potential to guide personalized treatment decisions.

## Correspondence

[maria-carla.parrini@curie.fr](mailto:maria-carla.parrini@curie.fr) (M.C.P.), [luc.cabel@curie.fr](mailto:luc.cabel@curie.fr) (L.C.), [stephanie.descroix@curie.fr](mailto:stephanie.descroix@curie.fr) (S.D.)

## In brief

**Article**

# Tumor-on-chip as a personalized platform for rapid drug testing in breast cancer

Clara Helal,<sup>1,2,9</sup> Lé a Pinon,1,9 Juliette Jin,<sup>1,9</sup> Niccolo Schintu,<sup>1,9</sup> Ana Vazquez,1 Lé na Domalain,1 Martin Nurmik,<sup>3</sup> Gianni Antonelli,1 Sé golè ne Ladaigue,3 Maxime Simon,<sup>1</sup> Elodie Montaudon,<sup>4</sup> Laura Sourd,<sup>4</sup> Heloise Derrien,<sup>4</sup> Gérard Zalcman,<sup>5</sup> Angela Bellini,<sup>6</sup> Andreia Goncalves,<sup>7</sup> Anne Vincent-Salomon,<sup>7</sup> Toulsie Ramtohul,<sup>8</sup> Elisabetta Marangoni,<sup>4</sup> Maria Carla Parrini,<sup>3</sup>,\* Luc Cabel,2,\* and Stéphanie Descroix<sup>1,10</sup>,\*

<sup>1</sup>Institut Curie, CNRS UMR168, Laboratoire Physico Chimie Curie, Institut Pierre-Gilles de Gennes, PSL Research University, 75005 Paris, France

<sup>2</sup>Institut Curie, Medical Oncology Department, 75005 Paris, France

<sup>3</sup>Institut Curie, INSERM U1339, CNRS UMR3666, Stress and Cancer Laboratory, PSL Research University, 26 rue d’Ulm, 75005 Paris, France <sup>4</sup>Institut Curie, Laboratory of Preclinical Investigation, Translational Research Department, 75005 Paris, France

<sup>6</sup>Institut Curie, Children’s Oncology Research Unit U1330, Paris, France

<sup>7</sup>Institut Curie, Pathology Department, 75005 Paris, France

<sup>8</sup>Institut Curie, Radiology Department, 75005 Paris, France

<sup>9</sup>These authors contributed equally

10<sub>Lead</sub> contact

\*Correspondence: [maria-carla.parrini@curie.fr](mailto:maria-carla.parrini@curie.fr) (M.C.P.), [luc.cabel@curie.fr](mailto:luc.cabel@curie.fr) (L.C.), [stephanie.descroix@curie.fr](mailto:stephanie.descroix@curie.fr) (S.D.) [https://doi.org/10.1016/j.xcrm.2026.103011](https://doi.org/10.1016/j.xcrm.2026.103011)

## SUMMARY

Breast cancer (BC) continues to pose major therapeutic challenges, emphasizing the need for functional models that can rapidly inform treatment selection. Patient-derived xenografts (PDXs) and organoids (PDOs) are valuable tools for precision oncology, but their clinical utility is limited by inconsistent success rates and lengthy timelines. Here, we develop a tumor-on-chip (ToC) platform enabling functional drug sensitivity profiling within 4 days. ToC models show high reproducibility and a strong concordance with in vivo PDX responses. Drug sensitivity is correctly identified in 88% of PDX-responsive cases, while resistance was detected in 91%, with no false positives at clinically relevant concentrations. We design a chip compatible with minimal BC biopsy material. Proof-of-concept studies on patient samples show that the platform can distinguish sensitive and resistant profiles. These findings support the translational potential of ToC models for rapid personalized drug profiling in BC, laying the ground for their integration into clinical decision-making workflows.

## INTRODUCTION

Breast cancer (BC) is the most prevalent malignancy and remains the second leading cause of cancer-related mortality among women worldwide.<sup>1</sup> It encompasses a biologically heterogeneous disease, broadly categorized into three main molecular subtypes, each associated with distinct prognostic implications and therapeutic vulnerabilities: hormone receptor-positive/ HER2-negative (HR+/HER2− , ∼70%), HER2-positive (∼15%), and triple-negative BC (TNBC, ∼15%).<sup>2,3</sup> While patients with primary tumor HR+/HER2− BC are treated with endocrine-based therapies<sup>4</sup> and HER2+ BC are treated with anti-HER2 therapies,<sup>5</sup> chemotherapy remains the mainstay of treatment in the metastatic setting of any BC subtype, either after disease progression or in combination with targeted therapies.<sup>6,7</sup> Standard chemotherapeutic agents used in BC management non-exhaustively include taxanes, anthracyclines, carboplatin, and capecitabine.<sup>8</sup> However, the optimal selection of cytotoxic agents remains undefined, as response rates are highly variable, ranging from

10% to 50%—depending on the agent, clinical context, and treatment setting—and no robust predictive biomarker is currently available to guide chemotherapy selection. As a result, therapeutic decisions are largely empirical, exposing patients to potentially ineffective regimens and avoidable toxicities. In recent years, valuable advances in sequencing technologies have enabled comprehensive profiling of molecular signatures—including genomic, transcriptomic, epigenomic, and proteomic data—fueling a strong push to translate precision medicine into clinical oncology practice.<sup>9–13</sup> Genomics-driven approaches have deepened our understanding of pathways underlying tumorigenesis and cancer progression, facilitating the identification of oncogenic driver mutations.<sup>14</sup> Consequently, considerable efforts have been directed toward individualizing treatment by matching therapies to patients’ molecular alterations.<sup>15</sup> However, most of the identified genomic alterations are not therapeutically actionable and lack consistent predictive power for guiding treatment decisions at the individual level, highlighting ongoing challenges of current molecularly guided strategies.<sup>16</sup> One promising alternative relies on patient-specific tumor models, so-called ‘‘avatars,’’ which aim to recapitulate tumor biology and individual patient-specific factors.<sup>17,18</sup> By directly measuring drug responses in patient-derived tumor cells, functional precision medicine circumvents the limitations of genomics alone, enabling the discovery of treatment options and repurposing opportunities in real time.<sup>19</sup>

Patient-derived xenograft (PDX) models have long been considered among the most robust in vivo avatar models for cancer research. By preserving the histological and genomic landscape of the patient’s tumor,<sup>17,20,21</sup> PDXs have enabled major advances in both fundamental and translational oncology. Several studies have further demonstrated a strong concordance between PDX responses and clinical outcomes,22–25 establishing them as the historical gold-standard surrogate for pre-dicting patient response to cytotoxic drugs, including in BC. However, the variable engraftment efficiency, high costs, and, most critically, the extended time required to obtain drug sensitivity profiles (often several months) preclude their use in routine clinical practice.<sup>17</sup> Thus, innovative technologies that can rapidly generate patient-specific, high-throughput-compatible models are needed to provide clinically actionable insights within a relevant therapeutic time frame.

One such valuable approach is the use of patient-derived organoids (PDOs), which provide high-throughput and scalable in vitro platforms. Numerous studies have successfully generated PDOs from a wide range of human malignancies, including breast, colorectal, renal, ovarian, pancreatic, and liver cancers.26 These PDO models enable the capture of cellular heterogeneity and spatial architecture of tumors,27 providing valuable platforms for investigating tumor initiation and disease progression.<sup>28</sup> PDOs have also demonstrated strong predictive value for drug response across various cancer types,<sup>29</sup> supporting their integration as translational tools for therapy selection within a functional precision medicine framework.<sup>30</sup> However, two major limitations currently hinder their translation into routine clinical practice. First, the efficiency of PDO establishment is inconsistent and often suboptimal, with reported success rates ranging from 17% to 90% depending on tumor subtype, disease aggressivity, and sample cellularity.<sup>31–33</sup> Second, the extended time frame required to establish and expand PDO cultures (several weeks), including in BC,<sup>12</sup> strongly limits their applicability for real-time drug screening.<sup>33</sup>

To address these limitations, tumor-on-chip (ToC) technology has emerged as a compelling alternative that may ultimately complement traditional preclinical models.<sup>34</sup> These miniaturized 3D platforms are engineered to replicate ex vivo the essential features of living tissues, including the cellular diversity of the tumor microenvironment (TME) and the physico-chemical parameters of the extracellular matrix (ECM).<sup>35,36</sup> Nevertheless, drug testing using ToC technology remains in its early stages, with only a few groups exploring the feasibility of using patientderived tumor cells in microfluidic systems to predict therapeutic responses.37–39 A few techniques have been reported using ‘‘cuboids,’’ i.e., microdissection from intact tissues of biopsies, or organotypic tumor slice culture, to provide a high-throughput platform for drug screening.<sup>40,41</sup> In the context of validating the correlation between ex vivo techniques and in vivo outcomes,42 a multiplexed ToC model of colorectal cancer derived from PDX was successfully established within only 4 days, demonstrating on three models a rather good in vitro-in vivo correlation with corresponding PDX responses.43 Although very encouraging, the few existing studies investigating the concordance between ToC responses and patient outcomes—primarily in lung, colorectal, and pancreatic cancer<sup>38</sup>,44—remain proof-of-concept studies conducted in small patient cohorts and are not powered to establish statistically robust correlations. To date, no BC-specific ToC model has been clinically evaluated for its predictive accuracy.

In this study, we explore the potential of a BC ToC platform designed for ex vivo prediction of therapeutic efficacy within a clinically actionable time frame, with the long-term objective of supporting real-time treatment decisions. To this end, using PDX as the patient source, (1) we validated our BC ToC model against matched PDX models—the current, albeit imperfect, gold standard for patient outcome prediction—to assess drug response sensitivity and (2) evaluated the practical feasibility of generating patient-specific ToC directly from fresh tumor resections and core needle biopsies. We established PDX-derived ToC across six BC PDX models and characterized their drug sensitivity and resistance profiles using both chemotherapies and antibodydrug conjugates (ADCs), demonstrating the ability of the ex vivo ToC to capture the patient-specific drug response with strong concordance with the in vivo PDX. Moreover, we leveraged the microfluidic technology to develop and implement a chip specifically designed for patient samples, with a focus on low-input biopsy samples, to assess patient-specific drug sensitivity. Our findings lay the groundwork for the clinical translation of patient-derived ToC platforms as functional precision oncology tools to guide individualized treatment strategies in metastatic BC.

## RESULTS

**PDX-derived ToC technology enables the assessment of drug responses on patient-derived cells in BC** To capture the heterogeneity of BC patients, we focused on the three main clinical subtypes: triple negative (ER− , PR− , HER2− ), hormone receptor positive (ER+ and/or PR+), and HER2 positive (Figure 1A). Accordingly, we selected a panel of six PDX models of BC established from either primary tumors or metastatic lesions (Figure S1). Contrary to previous works,<sup>41</sup> we isolated individual tumor cells from PDXs to develop PDX-corresponding ToC models. Following PDX excision, tumor cells were exclusively isolated within half a day by lysing red blood cells, removing debris using a density gradient, and removing dead and murine cells using magnetic cell sorting (MACS) (Figure 1B). The purified tumor cells were then embedded in a collagen I matrix and introduced into the central channel of the chip design (Figure 1C) with a success rate >99% (n = 86 ToC models established out of 88 PDX tumors). To assess drug effects across the different BC models, cell viability was monitored longitudinally using a live/dead assay under varying drug classes and concentrations added to the lateral chambers of the chip after gel polymerization (Figure 1D).

The ToC platform was first optimized using the HBCx-14 model by testing a range of collagen properties, including ECM

(B) Schematic of the experimental pipeline. Tumor cells isolated from PDXs by magnetic cell sorting (MACS) were embedded in collagen I gel and seeded into the center channel of the chips. Cell viability was monitored over time using a live/dead assay and finally quantified.

(C) Schematic of the chip layout. For each condition, nine fields of view were imaged along the central channel. Representative bright-field images of breast cancer cells embedded in collagen gel at low (4×, left) and higher magnification (10×, right). Scale bars: 200 (left) and 50 μm (right).

![](images/page_3_image_4.jpg)

![](images/page_3_image_5.jpg)

![](images/page_3_image_6.jpg)

Figure 1. Strategy for assessment of drug responses using PDX-derived tumor-on-chip

(A) Table recapitulating the characteristics of the PDX models used in the study, including the immunohistochemistry (IHC) expression of breast cancer markers. ER, estrogen receptor; PR, progesterone receptor; HER2, human epidermal growth factor receptor 2.

(D) Confocal images of live/dead assays in HBCx-14 cancer cells before and 4 days after cisplatin exposure. Scale bars: 30 μm.

stiffness and cell crowding, given that the TME is typically stiffer<sup>45</sup> and denser in cells than healthy tissues.<sup>46</sup> Overall, tumor cell viability decreased in a dose-dependent manner upon cisplatin treatment, regardless of collagen I concentration (ranging from 2.5 to 8 mg/mL) (Figure S2A) or density of embedded cells $( 1 0 ^ { 3 } – 2 0 . 1 0 ^ { 3 }$ cells/μL) (Figure S2B). No statistically significant association was observed between collagen concentration or cell density and drug response to cisplatin. Based on these findings and supported by previous literature, we selected a collagen concentration of 2.5 mg/mL and a cell density of $4 \times 1 0 ^ { 3 }$ cells/μL as the standard condition for all subsequent experiments.<sup>47–50</sup> We also assessed how cells behave following seeding in the chips. Cancer cells showed a moderate decrease in viability within the first 24 h after seeding (12% reduction between day 0 and day 1), indicating a limited initial cell loss associated with the isolation and seeding procedures. Viability then remained quite stable between 48 and 96 h (Figure S2C). Overall, these results reflect the expected initial adjustment phase after cell isolation and seeding, followed by the establishment of stable, homeostatic conditions from day 2 to day 4. Cells divide in chips as shown by the EdU assay (Figures S2D and S2E) and SiR-DNA follow-up over 11 h (Figure S2F), suggesting the healthy state of cancer cells within our model. Finally, to select the most suitable imaging strategy, endpoint analysis (different chips imaged at successive time points) or live imaging (continuous monitoring of the same chip) were compared over 4 days using the HBCx-14 ToC model and three drugs including cisplatin, paclitaxel, and 5-fluorouracil (5FU) (Figures S2G and S2H). Despite some differences due to the different sensitivity of the two viability methods (endpoint live/dead assay or caspase live reporter), treated cells exhibited similar viability trends in endpoint analysis compared to live imaging, both in terms of dose response and time course. Therefore, the endpoint strategy was selected for subsequent experiments as it facilitates the parallel testing of multiple conditions, maximizing throughput and offering greater ease of use.

Overall, the live/dead assay applied to PDX-derived ToC models allowed the assessment of BC cell viability under drug treatments within a time frame of less than 1 week.

## ToC enables rapid ex vivo multiple drug screening in patient-derived tumor cells

To investigate the effects of treatment in BC, PDX-derived tumor cells of the HBCx-14 were exposed in ToC to agents with distinct mechanisms of action: 5FU (nucleic acid synthesis inhibition); carboplatin and cisplatin (DNA cross-linking); and paclitaxel (microtubule stabilization and mitotic arrest), each ultimately resulting in cell death. After extracting and isolating tumor cells, we monitored the response of the HBCx-14 model to these agents in the ToC assay across a harmonized concentration range from 1 to 50 μM. This approach allowed us to determine the minimal exposure duration required to detect differential drug sensitivity ex vivo, thereby facilitating direct comparison with the corresponding in vivo treatment time frames. A significant dose-dependent reduction in cell viability was observed by day 4 following treatment with cisplatin, carboplatin, and paclitaxel, while 5FU showed no effect at any concentration (Figure 2A), showing that a 4-day window is sufficient to discriminate sensitivity profiles in PDX-derived ToC. Based on the 4-day drug assay values, we generated a heatmap of relative cell viability for this model, providing a concise overview of drug sensitivity across all conditions (Figure 2B). During live experiments of the HBCx-14 model, we observed that the total area occupied by tumor cells slowly increased over time in the absence of drug, after the initial 24 h adjustment, while it decreased in the presence of paclitaxel in a dose-dependent manner (Figures S3A and S3B). Moreover, the area of the individual cell objects increased without drug and also at low dose of paclitaxel (1 μM), while it decreased at higher doses (10 and 50 μM) (Figure S3C). This indicates that non-treated and lowdose-treated cells remain in a proliferative state in ToC while high have a cytostatic effect in addition to the cytotoxic effect observed in live/dead assay (Figure S2H). Additionally, in control and low-drug conditions, cell objects showed a loss of roundness over time and an acquisition of a more elongated phenotype, potentially due to asymmetric expansion of the dividing cell clusters. In contrast, cells treated at high drug doses became more rounded compared to their initial state, consistent with a dying phenotype (Figure S3D). Finally, we performed an alamarBlue assay as a complementary metabolic endpoint cross-validation of the live-dead assay, and similar patterns of drug sensitivity were obtained, excluding any assay-specific bias in ToC related to the viability measurement (Figures S4A and S4B).

Then, we evaluated the predictive performance of ToC against PDX, the current gold-standard surrogate for patient response. To this end, tumor growth was concurrently monitored over time in mice (Figures S5A and S5B). Relative tumor growths of HBCx-14 tumor-grafted mice, non-treated and treated with different drugs, are displayed in Figure 2C. Platinum-based drugs and paclitaxel induced a significant reduction of tumor volume compared to control conditions, indicating an in vivo sensitivity to carboplatin, cisplatin, and paclitaxel, whereas capecitabine (the oral prodrug of 5FU) had no significant effect after 40 days of exposure. These responses are similar to those obtained in ToC, as shown by the quantitative comparison of the percentage change in tumor growth (in vivo) and cell viability (on-chip, ex vivo) relative to untreated conditions (Figure 2D). This suggests that ToC correctly mirrors the matched PDX model, while reducing the response measurement time to 4 days.

Next, to discriminate sensitivity and resistance profiles in ToC, we determined a quantitative threshold of cell viability based on the responses of the HBCx-14 model in PDX. To this end, PDX responses were classified following two standard metrics of pre-clinical modeling of antitumor activity in $v i v o ^ { 5 \top }$ : the tumor growth inhibition (TGI) and the percentage of tumor volume change (%VC) (see STAR Methods). PDX models were classified resistant to treatment when TGI ≤ 60% or intermediate (60%–90%) with progressive disease $(\% \mathrm{VC} > + 35\%)$ , and sensitive to treatment when $\mathsf { T G I } \geq 9 0 \%$ or intermediate (60%–90%) without progressive disease $( \% \mathrm{VC} \leq + 35\% )$ . Consistent with the response patterns observed in the matched HBCx-14 model in vivo, we considered a reduction greater than 33% in the relative tumor cell viability as a biologically relevant threshold to discriminate drug sensitivity profiles in the ToC assay.

## Ex vivo ToC assays recapitulate in vivo drug responses of BC PDX models

To further use the ToCs as a predictive platform, ToC assays were applied across a broader panel of PDX models (Figure 1A) using this predefined 33% sensitivity threshold. Only standard-of-care agents routinely employed in the clinical management of BC were tested<sup>52</sup>: 5FU (the active metabolite of capecitabine), carboplatin, and paclitaxel. As expected from differences in tumor types and drug mechanisms, the ToC assay revealed heterogeneous responses across models after 4 days of culture (Figures 3A, S6, and S7). Specifically, HBCx-164 and HBCx-157 exhibited a dose-dependent sensitivity to both carboplatin and paclitaxel, whereas the triple-negative model, HBCx-178, was resistant to these agents across all tested doses. The HR+/HER2+ model (HBCx-239) was resistant to all treatments, and the HER2 3+ model (HBCx-73) demonstrated selective sensitivity to 5FU. Altogether, these findings highlight the ToC platform’s capacity to capture subtype-specific drug sensitivities and resistances, demonstrating robust discrimination of treatment responses across diverse BC models within only 4 days.

To evaluate the predictive performance of the ex vivo ToC assay, we compared its readouts with the corresponding in vivo responses of the matched PDX models. Complete tumor growth kinetics for all conditions are provided in Figure S8. In vivo tumor growth and ex vivo cell viability were largely concordant across models, consistently identifying HBCx-14, HBCx-164, and HBCx-157 as sensitive to carboplatin; HBCx-14 and HBCx-164 to paclitaxel; HBCx-178 and HBCx-239 as resistant to these agents; and HBCx-73 as sensitive to 5FU (Figure 3B; Figures S8 and S9). Across all models and treatments, two discrepancies were observed. First, HBCx-157, which is a model resistant to paclitaxel in vivo, was classified as sensitive in the ToC assay at 50 μM. Second, HBCx-178, a model known to be sensitive to capecitabine in vivo, was categorized as resistant to 5FU in the ToC assay at 50 μM (Figure S9). Notably, HBCx-157 treated with paclitaxel at 1 and 10 μM—within the range of patient plasma levels<sup>53</sup>—remained resistant, suggesting that this model only responds at supra-clinical concentrations, unlike the other models that remain resistant even at these high doses. To investigate the 5FU discrepancy, the ToC assay was repeated at concentrations approaching the reported maximal plasma levels of 5FU in patients<sup>53</sup> (up to 400 μM). From a 5FU concentration of 100 μM, HBCx-178 restored sensitivity (Figure 3C). In contrast, models known to be resistant to 5FU in vivo, including HBCx-14 and HBCx-239, remained refractory even at the highest concentration tested, further validating the assay efficiency.

Overall, when a drug demonstrated efficacy in vivo, the ToC assay (50 μM drug, for 4 days) correctly identified sensitivity ex vivo in 88% of cases (7 out of 8 drug-PDX combinations, across 6 PDX models treated with 3 clinically relevant agents each, plus cisplatin in HBCx-14). Conversely, drug resistance was consistently detected in 91% of cases (10 cases out of 11), highlighting the reliability of the ToC assay for distinguishing responders from non-responders (Figure 3D).

A

![](images/page_5_chart_3.jpg)

![](images/page_5_chart_4.jpg)

![](images/page_5_chart_5.jpg)

B

![](images/page_5_chart_8.jpg)

![](images/page_5_chart_9.jpg)

![](images/page_5_image_10.jpg)

C

![](images/page_5_chart_12.jpg)

PDX- HBCx-14

D

![](images/page_5_chart_15.jpg)

![](images/page_5_chart_16.jpg)

![](images/page_5_chart_17.jpg)

![](images/page_5_chart_18.jpg)

![](images/page_5_chart_19.jpg)

Figure 2. ToC enables rapid ex vivo multiple drug screening in patient-derived tumor cells and recapitulates in vivo drug responses of HBCx-14 PDX models

(A) Graphs representing the kinetics of relative cell viability over time of the HBCx-14 model treated with 5FU, cisplatin, carboplatin, and paclitaxel from 1 to 50 μM. Data are normalized to control conditions (absence of drug) on each day. Shaded dots represent independent biological replicates (N), and solid points represent the mean ± SEM of the independent biological replicates. $N ( 5 \mathsf { F U } ) = 9$ tumors, N(carboplatin) = 6 tumors, N(cisplatin) = 18 tumors, N(paclitaxel) = 5 tumors. All statistics were performed using the ANOVA Dunnett test compared with the control condition. ns = p value > 0.05, \*p value $\leq 0 . 0 5 , \star \star p$ value $\leq 0 . 0 1 , \star \star p$ value ≤ 0.001, \*\*\*\*p value ≤ 0.0001.

(B) Heatmaps of relative cell viability at day 4 for the HBCx-14 tumor model. Colors indicate the drug response. Sensitivity and resistance are indicated in blue and red, respectively.

(C) Kinetics of PDX tumor growth in vivo in the HBCx-14 model. Tumor volumes $( { \sf m m } ^ { 3 } )$ were measured longitudinally. Shaded dots represent independent biological replicates $( N ) ,$ and solid points represent the mean ± SEM of the independent biological replicates. N(capecitabine) = 9 control and 7 treated mice, N(carboplatin) = 5 control and 7 treated mice, N(cisplatin) = 5 control and 10 treated mice, N(paclitaxel) = 4 control and 5 treated mice. Treated groups are shown as colored curves and untreated controls as a gray curve. TGI, tumor growth inhibition. For intermediate TGI (60%–90%), the histogram shows the relative mean tumor volume change (%VC) of the treated group, illustrating resistance to treatment.

(D) Comparison of tumor volume change (VC, %) in PDX and cell viability change (%) in the corresponding ToCs in the $H B C x - 1 4$ model. For tumor-on-chip, cell viability change values correspond to treatment with 50 $\mu \mathsf { M }$ of each drug.

![](images/page_6_chart_2.jpg)

![](images/page_6_chart_3.jpg)

![](images/page_6_chart_4.jpg)

Figure 3. Drug sensitivity profiles identified ex vivo in ToC are concordant with in vivo responses

![](images/page_6_chart_5.jpg)

Sensitivity = 91% Specificity = 89%

(A) Heatmaps of relative cell viability at day 4 for the five other PDX models of the panel, treated with 5FU, carboplatin, and paclitaxel. Colors indicate the drug response. Sensitivity and resistance are indicated in blue and red, respectively.

(B) Concordance of drug responses across each model tested. PDX models were classified resistant to treatment in vivo when TGI ≤ 60% or intermediate (60%– 90%) with progressive disease $(\% \mathrm{VC} > + 35\%),$ and sensitive to treatment when $\mathsf { T G I } \geq 9 0 \%$ or intermediate without progressive disease $( \% \mathrm{VC} \leq + 35\% ). \mathrm{PDX} -$ derived ToC models were considered sensitive to treatment ex vivo if a reduction of at least 33% in normalized tumor cell viability compared to baseline was observed at day 4.

(C) Relative cell viability of HBCx-14, HBC-178, and HBCx-239 treated with concentrations of 5FU ranging from 50 to 400 μM. Shaded dots represent independent biological replicates (N), and solid points represent the mean ± SEM of the independent biological replicates. $N(HBCx - 14) = 2$ tumors, $N(HBCx-239)=2$ tumors, $N(HBCx-178)=2$ tumors.

(D) Contingency table evaluating the diagnostic performance of the ToC assay. Sensitivity $= { \frac { \mathsf { S e n s i t i v e ^ { \mathsf { T o C } } } } { \mathsf { S e n s i t i v e ^ { \mathsf { T o t a l } } } } }$ and $\mathsf { S p e c i f i c i t y } \; = \; \frac { \mathsf { R e s i s t a n t } ^ { \mathsf { T o C } } } { \mathsf { R e s i s t a n t } ^ { \mathsf { T o t a l } } } .$

Altogether, these results demonstrate that ToC models closely match drug responses observed in the PDX models, achieving both high sensitivity and specificity, while delivering results with at least a 5- to 10-fold faster turnaround time compared to in vivo models.

## ToC models allow mechanistic study of complex emerging ADC anticancer therapies

ADCs represent a paradigm shift in BC therapeutic management, combining selectivity with potent cytotoxic payloads.<sup>54</sup> Building on the strong ex vivo-in vivo concordance observed with chemotherapy agents, we thus extended our evaluation to ADCs. We tested trastuzumab deruxtecan (T-DXd) in two HER2-positive models, HBCx-239 (HER2 1+) and HBCx-73 (HER2 3+), and one HER2-negative model known to be resistant to T-DXd in vivo, HBCx-264 (Figure 4A).

Sensitive profiles were quantified on-chip within 4 days, once again underscoring the rapid readout capability of the ToC assay compared with the 15–45 days typically required for conventional in vivo mouse efficacy studies. Tumor cells were exposed to T-DXd concentrations ranging from 0.01 to 1,000 μg/mL, spanning the minimal payload (Dxd) release to 10-fold the maximal intact drug (T-DXd) concentration observed in vivo, respectively.<sup>55,56</sup> Both HER2-positive tumor models exhibited a dose-dependent decrease in viability (Figure 4B), while HBCx-264 remained unresponsive, demonstrating the ToC platform’s ability to also faithfully reflect in vivo sensitivity and resistance profiles under ADC treatment. Notably, HBCx-73 displayed enhanced sensitivity, consistent with its higher HER2 expression.<sup>57</sup> Furthermore, the sensitivity of HBCx-239 and HBCx-73 is marked at 10 μg/mL (Figure 4C), corresponding to the T-DXd concentration at the end of a dosing cycle in patients,<sup>56</sup> suggesting that the efficacy dose observed in ToC reflects the clinically relevant drug exposure.

Leveraging the versatility of the ToC platform, we investigated one of the facets of T-DXd’s mechanism of action. We hypothesized that limited proliferation of cancer cells on-chip could reduce sensitivity to T-DXd. T-DXd combines a monoclonal antibody targeting HER2 with a topoisomerase I inhibitor, which requires active DNA replication for optimal efficacy. To test this, we pre-treated cells with aphidicolin, a DNA replication inhibitor that blocks the cell cycle in S phase, and observed a reduced T-DXd cytotoxicity in the HBCx-73 model in the ToC assay (Figure 4C). Notably, sensitivity was restored at supraclinical concentrations<sup>56</sup> $(1,000\ \mu g/mL)$ , suggesting alternative replication-independent mechanisms, such as transcriptional interference.

![](images/page_7_chart_3.jpg)

![](images/page_7_chart_4.jpg)

![](images/page_7_chart_5.jpg)

![](images/page_7_chart_6.jpg)

C

![](images/page_7_chart_8.jpg)

Figure 4. Tumor-on-chip models allow the mechanistic study of ADC strategy

(A) Graphs representing the kinetics of tumor volume growth in PDX for the HBCx-239, HBCx-73, and HBCx-264 BC models treated with T-DXd at 10 mg/kg. Shaded dots represent independent biological replicates (N), and solid points represent the mean ± SEM of the independent biological replicates. N(HBCx-239) = 8 control and 8 treated mice, $N(\mathrm{HBC}-73)=5$ control and 7 treated mice, $N(HBCx-264)=5$ controls and 5 treated mice.

(B) Heatmaps of relative cell viability at day 4 for HBCx-239, HBCx-73, and HBCx-264 BC models. Red indicates higher resistance, and blue shows a greater sensitivity to treatment.

(C) Relative cell viability o $H B C x - 7 3$ tumor models treated with T-DXd ± aphidicolin.

Altogether, these findings highlight the potential of ToC to functionally stratify patients for ADC therapies within a 4-day actionable time frame and also reveal mechanistic determinants of drug sensitivity, including receptor expression and proliferation status.

## Patient-derived ToC models can be generated using minimal cell input from biopsy samples

While PDX excisions yield abundant tumor material (on average $4 \times 1 0 ^ { 6 }$ cells per tumor of approximately 1,500 mm<sup>3</sup>), they only partially reflect the clinical situation. In clinical practice, patient biopsies—obtained through minimally invasive procedures before treatment selection—are typically used to guide therapeutic decisions. Therefore, to evaluate the feasibility of our model in a clinically realistic setting, we first generated ToC models from freshly simulated biopsies performed ex vivo immediately upon arrival of PDX tumor samples in the laboratory (Figure 5A). PDX tumors were biopsied ex vivo 3 or 4 times depending on the tumor size, using an 18G (i.e., D = 1.02 mm) core needle as routinely employed in clinical practice. This sampling strategy was designed to ensure adequate cellular yield for downstream analyses while respecting clinical routine constraints, allowing us to isolate ${ \sf 0 . 1 \times 1 0 ^ { 6 }   t o   0 . 8 \times 1 0 ^ { 6 } }$ tumor cells from PDX tumor biopsies $( \mathsf { F i g u r e S 1 0 A } )$ , compared to the 1– $5 \times 1 0 ^ { 6 }$ cancer cells obtained from the whole PDX.

Because biopsy-derived samples yield significantly fewer tumor cells than whole-tumor excisions, optimizing cell usage within the assay became a key priority to preserve analytical robustness despite limited input. To this end, we designed a custom polydimethylsiloxane (PDMS)-based device featuring a 2.5 μL circular central chamber with a single inlet for seeding tumor cells embedded in collagen I, ensuring zero dead volume and accommodating approximately $1 0 ^ { 4 }$ tumor cells per chip. This chamber is surrounded by a concentric medium channel with one inlet and one outlet for cell culture medium and drug delivery (Figure 5B). Compared to commercial chips, our device requires 4-fold less matrix volume to fill the central channel, thereby reducing the initial number of cancer cells needed by 4-fold while maintaining the same cell concentration.

This custom chip is PDMS based and is therefore susceptible to a reduction in effective drug concentration due to adsorption at the PDMS surface and potential absorption into the bulk material. To validate the suitability of our custom chips for drug (F) Confocal staining of patient-derived BC; nuclei and pancytokeratin (left) and live/dead assay (right) of sample #3 to paclitaxel (1 μM).

## Cell Reports Medicine Article

![](images/page_8_image_3.jpg)

![](images/page_8_chart_4.jpg)

![](images/page_8_image_5.jpg)

![](images/page_8_image_6.jpg)

![](images/page_8_chart_7.jpg)

Figure 5. Patient-derived ToC models are established using minimal cell input from biopsy samples

(A) Schematics of the experimental pipeline of biopsies in PDX. Biopsies were performed ex vivo on surgical specimens of PDX. Tumor cells are isolated by removing murine cells (from PDX), red blood cells, and debris.

(B) Schematics of the custom-chip for biopsies. Cells, embedded in the collagen matrix, are introduced in the centered inlet. Culture media flow around the circular cell compartment.

(C) Graph showing the relative cell viability of PDX biopsies in custom chips, treated with 5FU and paclitaxel at 50 μM. Dashed line (y = 0.67) represents the 33% efficacy threshold.

(D) Schematics of the experimental pipeline for patients: extraction of the BC tissue from the patient and cell isolation.

(E) Images of PDMS chips seeded with patient cells at different magnifications. Scale bars: 100, 50, and 20 μm from left to right.

(G) Cell viability of seven patient samples after surgery and cell isolation (day 0). The dashed line represents the 50% threshold of cell survival.

(H) Cell viability of seven patient-derived samples after 4-day treatment with 5FU, carboplatin, cisplatin, paclitaxel (50 μM), sacituzumab govitecan (SG, 1,000 μg/ mL), and trastuzumab deruxtecan (T-DXd, 1 μg/mL). Shaded dots represent technical replicates (chips), and solid points represent the mean ± SEM of the technical replicates.

response assays, we performed the same cell viability assay on the biopsy-derived ToC from PDX tumors treated with 5FU and paclitaxel at 50 μM (Figure 5C). The biopsy-derived HBCx-14 model was resistant to 5FU and sensitive to paclitaxel, consistent with the drug sensitivity profiles previously obtained from larger PDX samples and commercial chips (Figures 2B and

3A). Similarly, biopsy-derived ToC from HBCx-239 and HBCx-178 exhibited resistance to both agents, while HBCx-73 showed selective sensitivity to 5FU. These results closely match the ToC sensitivity profiles obtained under conventional conditions, confirming that our custom biopsy-adapted ToC platform faithfully mirrors PDX drug-response profiles using a maximum of $1 0 ^ { 4 }$

## Cell Reports Medicine Article

cells/chip within a clinically relevant 4-day time frame. This positions our platform as a powerful tool for evaluating prospective patient-specific treatments.

We next applied this approach to primary human tumor samples to extend the clinical applicability of our assay (Figure 5D). Surgical specimens (samples #1 to #6) of BC deemed unnecessary for diagnosis were retrieved and processed immediately to establish patient-derived ToC models. Tumor cells were seeded into the biopsy chip at $1 0 ^ { 4 }$ cells per chip (Figure 5E) and exposed to treatments at different concentrations. To confirm tumor cell identity on-chip, chips were fixed and subsequently stained with pancytokeratin, or a live/dead assay was performed (Figure 5F). First, cell viability was assessed at day 0, i.e., immediately following surgery and cell isolation (Figure 5G). Viability of the seven patient samples, evaluated using the routine live/dead assay, remained above 60%, indicating that the surgical procedure and isolation protocol did not substantially compromise sample integrity. Cell viability was then measured 4 days post-seeding, revealing inter-patient heterogeneity in treatment responses. Figure 5H shows that tumor #1 was sensitive to paclitaxel, suggesting that the corresponding chemonaive patient may benefit from this treatment. Tumor #2 was resistant to cisplatin. The chemonaive tumor #3 responded to carboplatin and paclitaxel but was resistant to 5FU, while chemonaive tumor #6 appeared only responsive to paclitaxel. Tumors #4 and #5 were more difficult to interpret, as untreated cells exhibited an approximately 75% loss of viability after 4 days, indicating that 28% of the analyzed samples (2 out of 7) were ultimately hardly exploitable for reliable drug-response assessment. In parallel, we established a dedicated pipeline in which freshly obtained biopsies were provided directly by radiologists (sample #7) and ultimately processed for integration into our biopsy chips. Notably, the first fresh biopsy obtained yielded a high cellularity of approximately $1 0 ^ { 6 }$ tumor cells (Figure S10B), enabling robust on-chip drug testing. After exposure to standard-of-care agents, including three chemotherapies at 50 μM (5FU, capecitabine, and paclitaxel) and two ADCs (SG and T-DXd), no significant reduction in cell viability at day 4 was observed (Figure 5H, sample #7). This highly chemoresistant profile mirrored the clinical course of the patient, who initially presented with a localized TNBC and demonstrated no response to neoadjuvant chemoimmunotherapy (anthracyclines, cyclophosphamide, carboplatin, paclitaxel, and pembrolizumab) with further disease progression under adjuvant capecitabine-pembrolizumab.<sup>58</sup>

Altogether, these findings support the use of this ex vivo platform for rapid assessment of individualized drug responses under physiologically relevant conditions. Its successful application to primary tumor samples and biopsies underscores its translational relevance for predictive applications in clinics.

## DISCUSSION

In this study, we report the use of a ToC platform for rapid ex vivo drug testing in patient-derived BC cells. Drug sensitivity profiles identified using this system closely mirrored the responses observed in matched PDX models in vivo, even when initiated from minimal biopsy-derived cell input. Therefore, we applied the ToC assay to surgical specimens and patient biopsies, where the observed sensitivity profiles reflected patients’ recent clinical responses, suggesting its potential as a practical and scalable tool for personalized treatment guidance.

We first demonstrated that the ToC platform is a reliable model, achieving an establishment rate—i.e., the number of samples that present more than 50% of cell viability on-chip at day 0—of 99% (n = 86 ToC models established out of 88 PDX tumors, 6 out of 6 resection primary tumors, and 1 out of 1 patient biopsy). On average, the PDX tissue from one mouse provides approximately $1 0 ^ { 6 }$ cancer cells, sufficient to produce up to 25 chips containing $4 \times 1 0 ^ { 4 }$ cells each. This allows the evaluation of up to five drugs with three technical replicates per condition, whereas conventional in vivo testing requires one mouse per condition. Technical replicates exhibited low inter-assay variability and consistent drug response patterns across independent experiments, underscoring the robustness and high reproducibility of the ToC system. With this technique, we were able to discriminate sensitivity and resistance profiles in ToC. We showed concordance with matched in vivo responses in PDXs across six models of different molecular subtypes. Therefore, by drastically increasing the number of assays while using fewer cancer cells and reducing the turnaround time from weeks for PDOs and months for $\bar { \mathsf { P D X s ^ { 5 9 } } }$ to just 4 days, ToC offers a rapid, actionable, and reproducible platform that can be integrated into clinical workflows.

Although PDX tissue provides abundant cellular material, clinical samples typically rely on biopsies with limited cell numbers. In commercially available chips, more than one-third of the input cells are lost within the dead volume of the device—a constraint incompatible with clinical applications. To address this limitation and maximize the use of scarce patient-derived material, we engineered a model specifically designed for low-input samples. This custom chip features an experimental working volume of 100% and a circular architecture designed to support further automation and high-throughput processing. Using biopsy material, we successfully established functional ToC models derived from both PDX-derived biopsies and primary human BC samples, including one biopsy, thereby providing a proof of concept for the platform’s applicability to clinically relevant tumor specimens, thus supporting rapid personalized therapeutic decision-making. To overcome intratumoral heterogeneity, such platforms can be multiplexed to several biopsies of the same patient, offering an internal and accurate comparison for each patient. Although the custom PDMS-based model faithfully reproduces the sensitivity/resistance profiles obtained with commercial chips, future developments will focus on transferring this design to a plastic-based platform to further minimize any potential bias arising from drug adsorption at the surface or absorption into the bulk PDMS material.

Beyond mirroring PDX profiles, ToC assays, from biopsy or resection samples, importantly reflect the histories and clinical outcomes of the original patients. The HBCx-14 model, derived from a chemo-naive localized TNBC, showed broad chemosensitivity in ToC, whereas HBCx-239, originating from a heavily pre-treated metastatic ER+ BC, exhibited high chemoresistance on-chip. The latter patient did not respond to neoadjuvant taxane-based chemotherapy or adjuvant capecitabine. Consistently, neither the corresponding PDX model nor the matched ToC platform showed sensitivity to paclitaxel or 5FU, further supporting the concordance between clinical outcomes, in vivo PDX responses, and ex vivo ToC sensitivity. However, both ToC and PDX display a few discrepancies with patient tumor progression: HBCx-73 showed sensitivity to 5FU in both PDX and ToC, whereas the disease progressed in patients; conversely, HBCx-178 displayed stable disease in patients but was classified as resistant in both models. To discriminate drug sensitivity in ToC, we have considered a 33% threshold based on the corresponding PDX tumor response to drug, but it may thus not fully capture the spectrum of drug responses in vivo, particularly subtle cytostatic effects. Since patient survival remains the most critical and relevant readout for these functional assays, this 33% threshold must be, in the future, carefully compared with survival data, and finer efficacy categories of drug efficacy in ToC may be defined through clinical assays in large patient cohorts.

Another major challenge for ToC assays is ensuring that drug concentrations applied ex vivo accurately reflect pharmacologically relevant exposures achieved in patients in vivo. In this study, standardized drug concentrations (1, 10, 20, and $5 0 ~ \mu \mathsf { M } )$ were selected based on pharmacokinetic data from prior clinical studies<sup>53</sup> and applied uniformly across all PDX models. While reported plasma $\mathsf { C _ { m a x } }$ values differ between compounds (e.g., 426 $\mu M$ for 5FU, 135 μM for carboplatin, 14.4 μM for cisplatin, and 4.27 μM for paclitaxel), these values represent total systemic exposure and do not necessarily reflect intratumoral drug concentrations, which remain incompletely characterized and are influenced by vascular permeability, tissue diffusion, protein binding, and tumor microenvironmental factors. Designing drug-specific concentration ranges strictly anchored to plasma $\mathsf { C _ { m a x } }$ values would introduce heterogeneity in exposure windows across agents, potentially complicating cross-drug comparisons and limiting the platform’s ability to provide standardized, clinically interpretable sensitivity rankings. Instead, we selected a shared concentration range that broadly overlaps with clinically achievable plasma exposures for most agents while remaining compatible with the material constraints and 4-day turnaround required for translational applicability. This strategy turned out to be a good solution since only 2 conditions were misclassified by ToC as compared to in vivo. The only false-negative ToC result involved 5FU at 50 μM (HBCx-178), and increasing 5FU concentration up to 400 $\mathbf { \dot { \mu } M } ^ { 5 3 }$ restored sensitivity. The only false-positive result was related to HBCx-157, known to be resistant to paclitaxel in vivo and classified as sensitive in the ToC assay. This misclassification occurred at drug concentrations exceeding 10-fold the maximum plasma levels reported in patients,<sup>53</sup> and the ToC assay correctly identified this model as resistant for physiologically relevant concentrations (between 1 and 10 μM), while consistently identifying HBCx-14 and HBCx-164 models as sensitive and HBCx-178, HBCx-239, and HBCx-73 models as resistant at these concentrations. Collectively, these findings highlight the assay’s high specificity in ToC and, importantly, support using pharmacologically achievable plasma levels for comparison with patient outcomes, ensuring predictive accuracy while avoiding clinically irrelevant supra- or infra-physiological exposures.

In addition, to mirror more recent clinical practice, the ADCs, which combine targeted therapy and chemotherapy and represent a turnaround in anti-cancer treatment, have been tested in ToC. T-DXd, composed of a humanized anti-HER2 IgG1 monoclonal antibody linked to a potent topoisomerase I inhibitor (DXd) via a cleavable linker,<sup>60</sup> was evaluated on-chip in two HER2-positive models, HBCx-239 (HER2 1+) and HBCx-73 (HER2 3+), and one HER2-negative model (HER2 0), HBCx-264. The HER2 models showed high resistance to T-DXd, while in both HER2- positive tumors, increasing concentrations led to enhanced cytotoxicity. However, the addition of aphidicolin, an inhibitor of DNA polymerase, decreases such cytotoxicity, revealing the need for active DNA replication to maximize payload-induced cytotoxicity, a key determinant of T-DXd efficacy. Other mechanisms of T-DXd, including HER2 binding and FcγRIII-driven immune engagement, could also be dissected with ToC platforms. For instance, cathepsin, recently identified as a protease mediating linker cleavage and payload release in HER2-low tumors,61 can be selectively incorporated on-chip to probe its functional role. Moreover, in our current PDX-derived models, the absence of immune effector cells may have led to an underestimation of T-DXd activity, emphasizing the need to integrate immune components in future assays. This is particularly relevant for T-DXd, where Fc-mediated mechanisms such as antibody-dependent cellular cytotoxicity (ADCC) contribute to therapeutic efficacy.<sup>62</sup> Therefore, the growing ability of ToC systems to support autologous stromal and immune co-cultures provides the opportunity to reconstruct tumor-specific immune contexts and capture the full spectrum of ADC and immunotherapy activity,<sup>37,38</sup> especially in the context of personalized therapeutic decisions, which require performing experiments in the most relevant and physiological cellular microenvironment.

ToC, PDOs, and tumor slices are currently the three main 3D cancer models, each with certain strengths and limitations. A key strength of the ToC platform is the ability to precisely control the TME, enabling the dissection of the contribution of individual TME components, particularly in response to drug treatment.<sup>38,63</sup> In addition, unlike conventional PDOs or tumor slices, ToC systems allow dynamic perfusion of nutrients and drugs, better mimicking interstitial flow and enabling the study of drug delivery kinetics and gradient formation. Tumor slices are relatively simple to establish, but their viability rapidly declines, limiting the time window for drug testing. In contrast, ToC and PDO models maintain viability long enough to perform drug assays, with longer viability for PDO. However, PDOs require expansion and passaging, which can delay drug testing, whereas ToC experiments can be performed directly on fresh samples and enable drug testing within a clinically actionable time frame (4 days in our study). Although tissue slices preserve intrinsic tumor heterogeneity, this feature can also complicate the interpretation of drug responses. By contrast, ToC systems provide a controlled microfluidic environment that reduces experimental variability, which is essential for systematically comparing multiple drugs or concentrations in a personalized medicine context. PDOs offer the advantage of expansion and are therefore well suited for high-throughput screening, although their potential may be affected by heterogeneity in organoid size and shape. Finally, ToC platforms benefit from the microfluidic toolbox and can be combined with real-time imaging, biosensors, or immune co-cultures. This enables functional readouts beyond viability, such as apoptosis dynamics, immune infiltration, or microenvironmental changes—features that remain difficult to achieve in tumor slice or PDO cultures.

To conclude, we show that ToC models offer a powerful and complementary alternative to patient-derived avatars such as PDXs and PDOs, enabling rapid and individualized preclinical testing with potential for large-scale integration into BC care. Looking forward, collective efforts will be critical to validate the ToC platform in a larger cohort of tumors and treatments and to establish its clinical validity by correlating on-chip drug responses from predefined conditions with patient outcomes. Thereby, this will position ToC platforms as next-generation functional avatars for precision oncology.

## Limitations of the study

ToC models are simplified in vitro models designed to reproduce specific features of the TME. However, they cannot fully recapitulate the in vivo complexity of the TME, especially its dynamics. Furthermore, for each patient, only a relatively low number of chips can be produced and analyzed, compared with organoid-based platforms, limiting the capacity for large-scale drug screening. This limitation is offset by the very short turnaround time, a key advantage of ToC systems for clinical applications. Finally, the implementation of patient-derived ToC models in clinical practice will require further clinical trials, standardized protocols for cell isolation and chip fabrication, and the development of automated workflows for image acquisition and analysis to accurately define patient-specific drug response profiles.<sup>64</sup>

## RESOURCE AVAILABILITY

## Lead contact

Further information and requests for resources and reagents should be directed to and will be fulfilled by the lead contact, Sté phanie Descroix ([stephanie.descroix@curie.fr](mailto:stephanie.descroix@curie.fr)).

## Materials availability

This study did not generate new unique reagent.

## Data and code availability

• This study did not use any public data from public platform. The data have been generated from experiments performed in our internal labs (Institut Curie). The data are available on the [GitHub of our team](https://github.com/mmbm-ipgg/Helal-et-al.-2026-Cell-Reports-Medicine.git) (MMBM), following [https://github.com/mmbm-ipgg/Helal-et-al.-2026-Cell-Reports-Medicine](https://github.com/mmbm-ipgg/Helal-et-al.-2026-Cell-Reports-Medicine) or [https://doi.org/10.5281/zenodo.21716265](https://doi.org/10.5281/zenodo.21716265).

• The code used to compute the cell viability is available on the [GitHub of our team](https://github.com/mmbm-ipgg/Helal-et-al.-2026-Cell-Reports-Medicine.git) (MMBM) following [https://github.com/mmbm-ipgg/Helal-et-al.-2026-Cell-Reports-Medicine](https://github.com/mmbm-ipgg/Helal-et-al.-2026-Cell-Reports-Medicine) or [https://doi.org/10.5281/zenodo.21716265](https://doi.org/10.5281/zenodo.21716265).

• Any additional information required to reanalyze the data reported in this work paper is available from the lead contact upon request ([stephanie. descroix@curie.fr](mailto:stephanie.descroix@curie.fr)).

## ACKNOWLEDGMENTS

This project has been supported by ITMO Cancer (23CP060-00) of Aviesan within the framework of the 2021–2030 Cancer Control Strategy (Inserm), the Agence Nationale de Recherche (ANR-24-EXME-0005 – PEPR MEDOOC – TME-on-Chip), the Institute of Women’s Cancer IHU (ANR23- IAHU-0006), Fondation de France (00149014/WB-2023-50799), the Horizon Europe program (101136464), Viasanté Mutuelle, and MecaCell3D booster program of Inserm. This work also benefited from the technical contribution of the joint service unit IPGG Technological Platform CNRS UAR 3750. We would like to thank the engineers of this unit, in particular Lars Kool and Elian Martin, for their advice during the development of the experiments.

## AUTHOR CONTRIBUTIONS

C.H., J.J., N.S., A.V., and L.D. performed the ToC experiments. M.N. performed the live experiments in ToC, and S.L. analyzed the associated data. E. Montaudon, L.S., H.D., A.B., and E. Marangoni performed the PDX experiments. L.P. analyzed the data. M.S. helped design the analyses. C.H. and L.P. created the figures and wrote the manuscript. G.Z., E. Marangoni, L.C., M.C.P., and S.D. designed the study and revised the manuscript. A.G., A.V.-S., T.R., and L.C. set the clinical pipeline and supplied human samples. M.C.P. and S.D. secured funding.

## DECLARATION OF INTERESTS

The authors declare that they have no known competing financial interests.

## DECLARATION OF GENERATIVE AI AND AI-ASSISTED TECHNOLOGIES IN THE WRITING PROCESS

No generative AI and AI-assisted technologies have been used in this study.

## STAR★METHODS

Detailed methods are provided in the online version of this paper and include the following:

• KEY RESOURCES TABLE

• EXPERIMENTAL MODEL AND STUDY PARTICIPANT DETAILS

○ PDX

○ Patients

• METHOD DETAILS

○ PDX establishment and in vivo efficacies

○ Tumor dissociation of breast cancer PDX

○ Breast-cancer patient samples

○ Tumor-on-chip preparation

○ Drug sensitivity assay

○ EdU assay

○ Mitosis follow-up

○ Microfluidic setup for live cell imaging

○ Image analysis

○ Establishment of biopsy-on-chip

○ Biopsy-on-Chip preparation: Microfluidic device design and fabrication

• QUANTIFICATION AND STATISTICAL ANALYSIS

○ Softwares

○ Analysis

## SUPPLEMENTAL INFORMATION

Supplemental information can be found online at [https://doi.org/10.1016/j.xcrm.2026.103011](https://doi.org/10.1016/j.xcrm.2026.103011).

Received: November 24, 2025 Revised: March 17, 2026 Accepted: July 31, 2026 Published: August 28, 2026

## REFERENCES

1. Bray, F., Laversanne, M., Sung, H., Ferlay, J., Siegel, R.L., Soerjomataram, I., and Jemal, A. (2024). Global Cancer Statistics 2022: GLOBOCAN Estimates of Incidence and Mortality Worldwide for 36 Cancers in 185 Countries. CA Cancer J. Clin. 74, 229–263. [https://doi.org/10.3322/caac.21834](https://doi.org/10.3322/caac.21834).

2. Kim, J., Harper, A., McCormack, V., Sung, H., Houssami, N., Morgan, E., Mutebi, M., Garvey, G., Soerjomataram, I., and Fidler-Benaoudia, M.M. (2025). Global Patterns and Trends in Breast Cancer Incidence and Mortality Across 185 Countries. Nat. Med. 31, 1154–1162. [https://doi.org/10.1038/s41591-025-03502-3](https://doi.org/10.1038/s41591-025-03502-3).

3. Allison, K.H., Hammond, M.E.H., Dowsett, M., McKernin, S.E., Carey, L.A., Fitzgibbons, P.L., Hayes, D.F., Lakhani, S.R., Chavez-MacGregor, M., Perlmutter, J., et al. (2020). Estrogen and Progesterone Receptor Testing in Breast Cancer: ASCO/CAP Guideline Update. J. Clin. Oncol. 38, 1346–1366. [https://doi.org/10.1200/JCO.19.02309](https://doi.org/10.1200/JCO.19.02309).

4. Burstein, H.J., DeMichele, A., Fallowfield, L., Somerfield, M.R., and Henry, N.L.Biomarker Testing and Endocrine and Targeted Therapy in Metastatic Breast Cancer Expert Panels; Biomarker Testing and Endocrine and Targeted Therapy in Metastatic Breast Cancer Expert Panels for the Endocrine and Targeted Therapy in Metastatic Breast Cancer Expert Panel (2024). Endocrine and Targeted Therapy for Hormone Receptor– Positive, Human Epidermal Growth Factor Receptor 2–Negative Metastatic Breast Cancer—Capivasertib-Fulvestrant: ASCO Rapid Recommendation Update. J. Clin. Oncol. 42, 1450–1453. [https://doi.org/10.1200/JCO.24.00248](https://doi.org/10.1200/JCO.24.00248).

5. Agostinetto, E., Curigliano, G., and Piccart, M. (2024). Emerging Treatments in HER2-Positive Advanced Breast Cancer: Keep Raising the Bar. Cell Rep. Med. 5, 101575. [https://doi.org/10.1016/j.xcrm.2024.101575](https://doi.org/10.1016/j.xcrm.2024.101575).

6. Denkert, C., Liedtke, C., Tutt, A., and von Minckwitz, G. (2017). Molecular Alterations in Triple-Negative Breast Cancer—the Road to New Treatment Strategies. Lancet 389, 2430–2442. [https://doi.org/10.1016/S0140-6736(16)32454-0](https://doi.org/10.1016/S0140-6736%2816%2932454-0).

7. Carvalho, E., Canberk, S., Schmitt, F., and Vale, N. (2025). Molecular Subtypes and Mechanisms of Breast Cancer: Precision Medicine Approaches for Targeted Therapies. Cancers 17, 1102. [https://doi.org/10.3390/cancers17071102](https://doi.org/10.3390/cancers17071102).

8. Hanna, K., and Mayden, K. (2021). Chemotherapy Treatment Considerations in Metastatic Breast Cancer. JADPRO 12, 6–12. [https://doi.org/10.6004/jadpro.2021.12.2.11](https://doi.org/10.6004/jadpro.2021.12.2.11).

9. Le Tourneau, C., Delord, J.-P., Gonç alves, A., Gavoille, C., Dubot, C., Isambert, N., Campone, M., Tré dan, O., Massiani, M.A., Mauborgne, C., et al. (2015). Molecularly Targeted Therapy Based on Tumour Molecular Profiling Versus Conventional Therapy for Advanced Cancer (SHIVA): A Multicentre, Open-Label, Proof-of-Concept, Randomised, Controlled Phase 2 Trial. Lancet Oncol. 16, 1324–1334. [https://doi.org/10.1016/S1470-2045(15)00188-6](https://doi.org/10.1016/S1470-2045%2815%2900188-6).

10. Massard, C., Michiels, S., Ferté , C., Le Deley, M.C., Lacroix, L., Hollebecque, A., Verlingue, L., Ileana, E., Rosellini, S., Ammari, S., et al. (2017). High-Throughput Genomics and Clinical Outcome in Hard-to-Treat Advanced Cancers: Results of the MOSCATO 01 Trial. Cancer Discov. 7, 586–595. [https://doi.org/10.1158/2159-8290.CD-16-1396](https://doi.org/10.1158/2159-8290.CD-16-1396).

11. Sicklick, J.K., Kato, S., Okamura, R., Schwaederle, M., Hahn, M.E., Williams, C.B., De, P., Krie, A., Piccioni, D.E., Miller, V.A., et al. (2019). Molecular Profiling of Cancer Patients Enables Personalized Combination Therapy: The i-PREDICT Study. Nat. Med. 25, 744–750. [https://doi.org/10.1038/s41591-019-0407-5](https://doi.org/10.1038/s41591-019-0407-5).

12. Chen, P., Zhang, X., Ding, R., Yang, L., Lyu, X., Zeng, J., Lei, J.H., Wang, L., Bi, J., Shao, N., et al. (2021). Patient-Derived Organoids Can Guide Personalized-Therapies for Patients with Advanced Breast Cancer. Adv. Sci. 8, 2101176. [https://doi.org/10.1002/advs.202101176](https://doi.org/10.1002/advs.202101176).

13. Meric-Bernstam, F., Ford, J.M., O’Dwyer, P.J., Shapiro, G.I., McShane, L.M., Freidlin, B., O’Cearbhaill, R.E., George, S., Glade-Bender, J., Lyman, G.H., et al. (2023). National Cancer Institute Combination Therapy Platform Trial with Molecular Analysis for Therapy Choice (ComboMATCH). Clin. Cancer Res. 29, 1412–1422. [https://doi.org/10.1158/1078-0432.CCR-22-3334](https://doi.org/10.1158/1078-0432.CCR-22-3334).

14. Kinnersley, B., Sud, A., Everall, A., Cornish, A.J., Chubb, D., Culliford, R., Gruber, A.J., Lärkeryd, A., Mitsopoulos, C., Wedge, D., and Houlston, R. (2024). Analysis of 10,478 Cancer Genomes Identifies Candidate Driver Genes and Opportunities for Precision Oncology. Nat. Genet. 56, 1868–1877. [https://doi.org/10.1038/s41588-024-01785-9](https://doi.org/10.1038/s41588-024-01785-9).

15. Bai, J., Gao, Y., and Zhang, G. (2025). The Treatment of Breast Cancer in the Era of Precision Medicine. Cancer Biol. Med. 22, 322–347. [https://doi.org/10.20892/j.issn.2095-3941.2024.0510](https://doi.org/10.20892/j.issn.2095-3941.2024.0510).

16. Masucci, M., Karlsson, C., Blomqvist, L., and Ernberg, I. (2024). Bridging the Divide: A Review on the Implementation of Personalized Cancer Medicine. J. Pers. Med. 14, 561. [https://doi.org/10.3390/jpm14060561](https://doi.org/10.3390/jpm14060561).

17. Abdolahi, S., Ghazvinian, Z., Muhammadnejad, S., Saleh, M., Asadzadeh Aghdaei, H., and Baghaei, K. (2022). Patient-Derived Xenograft (PDX) Models, Applications and Challenges in Cancer Research. J. Transl. Med. 20, 206. [https://doi.org/10.1186/s12967-022-03405-8](https://doi.org/10.1186/s12967-022-03405-8).

18. Shi, Y., Guan, Z., Cai, G., Nie, Y., Zhang, C., Luo, W., and Liu, J. (2024). Patient-Derived Organoids: A Promising Tool for Breast Cancer Research. Front. Oncol. 14, 1350935–1352024. [https://doi.org/10.3389/fonc.2024.1350935](https://doi.org/10.3389/fonc.2024.1350935).

19. Letai, A., Bhola, P., and Welm, A.L. (2022). Functional Precision Oncology: Testing Tumors with Drugs to Identify Vulnerabilities and Novel Combinations. Cancer Cell 40, 26–35. [https://doi.org/10.1016/j.ccell.2021.12.004](https://doi.org/10.1016/j.ccell.2021.12.004).

20. DeRose, Y.S., Wang, G., Lin, Y.-C., Bernard, P.S., Buys, S.S., Ebbert, M.T.W., Factor, R., Matsen, C., Milash, B.A., Nelson, E., et al. (2011). Tumor Grafts Derived from Women with Breast Cancer Authentically Reflect Tumor Pathology, Growth, Metastasis and Disease Outcomes. Nat. Med. 17, 1514–1520. [https://doi.org/10.1038/nm.2454](https://doi.org/10.1038/nm.2454).

21. Liu, Y., Wu, W., Cai, C., Zhang, H., Shen, H., and Han, Y. (2023). Patient-Derived Xenograft Models in Cancer Therapy: Technologies and Applications. Signal Transduct. Target. Ther. 8, 160. [https://doi.org/10.1038/s41392-023-01419-2](https://doi.org/10.1038/s41392-023-01419-2).

22. Cottu, P., Marangoni, E., Assayag, F., de Cremoux, P., Vincent-Salomon, A., Guyader, C., de Plater, L., Elbaz, C., Karboul, N., Fontaine, J.J., et al. (2012). Modeling of Response to Endocrine Therapy in a Panel of Human Luminal Breast Cancer Xenografts. Breast Cancer Res. Treat. 133, 595–606. [https://doi.org/10.1007/s10549-011-1815-5](https://doi.org/10.1007/s10549-011-1815-5).

23. Marangoni, E., Vincent-Salomon, A., Auger, N., Degeorges, A., Assayag, F., de Cremoux, P., de Plater, L., Guyader, C., De Pinieux, G., Judde, J.G., et al. (2007). A New Model of Patient Tumor-Derived Breast Cancer Xenografts for Preclinical Assays. Clin. Cancer Res. 13, 3989–3998. [https://doi.org/10.1158/1078-0432.CCR-07-0078](https://doi.org/10.1158/1078-0432.CCR-07-0078).

24. Zhang, X., Claerhout, S., Prat, A., Dobrolecki, L.E., Petrovic, I., Lai, Q., Landis, M.D., Wiechmann, L., Schiff, R., Giuliano, M., et al. (2013). A Renewable Tissue Resource of Phenotypically Stable, Biologically and Ethnically Diverse, Patient-Derived Human Breast Cancer Xenograft Models. Cancer Res. 73, 4885–4897. [https://doi.org/10.1158/0008-5472.CAN-12-4081](https://doi.org/10.1158/0008-5472.CAN-12-4081).

25. Kabos, P., Finlay-Schultz, J., Li, C., Kline, E., Finlayson, C., Wisell, J., Manuel, C.A., Edgerton, S.M., Harrell, J.C., Elias, A., and Sartorius, C.A. (2012). Patient-Derived Luminal Breast Cancer Xenografts Retain Hormone Receptor Heterogeneity and Help Define Unique Estrogen-Dependent Gene Signatures. Breast Cancer Res. Treat. 135, 415–432. [https://doi.org/10.1007/s10549-012-2164-8](https://doi.org/10.1007/s10549-012-2164-8).

26. Tong, L., Cui, W., Zhang, B., Fonseca, P., Zhao, Q., Zhang, P., Xu, B., Zhang, Q., Li, Z., Seashore-Ludlow, B., et al. (2024). Patient-Derived Organoids in Precision Cancer Medicine. Med 5, 1351–1377. [https://doi.org/10.1016/j.medj.2024.08.010](https://doi.org/10.1016/j.medj.2024.08.010).

27. Kim, S.-C., Park, J.W., Seo, H.-Y., Kim, M., Park, J.H., Kim, G.H., Lee, J.O., Shin, Y.K., Bae, J.M., Koo, B.K., et al. (2022). Multifocal Organoid Capturing of Colon Cancer Reveals Pervasive Intratumoral Heterogenous Drug Responses. Adv. Sci. 9, 2103360. [https://doi.org/10.1002/advs.202103360](https://doi.org/10.1002/advs.202103360).

28. Cartry, J., Bedja, S., Boilè ve, A., Mathieu, J.R.R., Gontran, E., Annereau, M., Job, B., Mouawia, A., Mathias, P., De Baère, T., et al. (2023). Implementing Patient Derived Organoids in Functional Precision Medicine for Patients with Advanced Colorectal Cancer. J. Exp. Clin. Cancer Res. 42, 281. [https://doi.org/10.1186/s13046-023-02853-4](https://doi.org/10.1186/s13046-023-02853-4).

29. Wensink, G.E., Elias, S.G., Mullenders, J., Koopman, M., Boj, S.F., Kranenburg, O.W., and Roodhart, J.M.L. (2021). Patient-Derived Organoids as a Predictive Biomarker for Treatment Response in Cancer Patients. npj Precis. Oncol. 5, 30. [https://doi.org/10.1038/s41698-021-00168-1](https://doi.org/10.1038/s41698-021-00168-1).

30. Boilè ve, A., Cartry, J., Goudarzi, N., Bedja, S., Mathieu, J.R.R., Bani, M.A., Nicolle, R., Mouawia, A., Bouyakoub, R., Nicotra, C., et al. (2024). Organoids for Functional Precision Medicine in Advanced Pancreatic Cancer. Gastroenterology 167, 961–976.e13. [https://doi.org/10.1053/j.gastro.2024.05.032](https://doi.org/10.1053/j.gastro.2024.05.032).

31. Sachs, N., de Ligt, J., Kopper, O., Gogola, E., Bounova, G., Weeber, F., Balgobind, A.V., Wind, K., Gracanin, A., Begthel, H., et al. (2018). A Living Biobank of Breast Cancer Organoids Captures Disease Heterogeneity. Cell 172, 373–386.e10. [https://doi.org/10.1016/j.cell.2017.11.010](https://doi.org/10.1016/j.cell.2017.11.010).

32. Taurin, S., Alzahrani, R., Aloraibi, S., Ashi, L., Alharmi, R., and Hassani, N. (2025). Patient-Derived Tumor Organoids: A Preclinical Platform for Personalized Cancer Therapy. Transl. Oncol. 51, 102226. [https://doi.org/10.1016/j.tranon.2024.102226](https://doi.org/10.1016/j.tranon.2024.102226).

33. Lo, Y.-H., Karlsson, K., and Kuo, C.J. (2020). Applications of Organoids for Cancer Biology and Precision Medicine. Nat. Cancer 1, 761–773. [https://doi.org/10.1038/s43018-020-0102-y](https://doi.org/10.1038/s43018-020-0102-y).

34. Bouquerel, C., Dubrova, A., Hofer, I., Phan, D.T.T., Bernheim, M., Ladaigue, S., Cavaniol, C., Maddalo, D., Cabel, L., Mechta-Grigoriou, F., et al. (2023). Bridging the Gap Between Tumor-on-Chip and Clinics: A Systematic Review of 15 Years of Studies. Lab Chip 23, 3906–3935. [https://doi.org/10.1039/D3LC00531C](https://doi.org/10.1039/D3LC00531C).

35. Tsai, H.-F., Trubelja, A., Shen, A.Q., and Bao, G. (2017). Tumour-on-a-Chip: Microfluidic Models of Tumour Morphology, Growth and Microenvironment. J. R. Soc. Interface 14, 20170137. [https://doi.org/10.1098/rsif.2017.0137](https://doi.org/10.1098/rsif.2017.0137).

36. Johnson, A., Reimer, S., Childres, R., Cupp, G., Kohs, T.C.L., McCarty, O.J.T., and Kang, Y.A. (2023). The Applications and Challenges of the Development of in Vitro Tumor Microenvironment Chips. Cell. Mol. Bioeng. 16, 3–21. [https://doi.org/10.1007/s12195-022-00755-7](https://doi.org/10.1007/s12195-022-00755-7).

37. Nguyen, M., De Ninno, A., Mencattini, A., Mermet-Meillon, F., Fornabaio, G., Evans, S.S., Cossutta, M., Khira, Y., Han, W., Sirven, P., et al. (2018). Dissecting Effects of Anti-Cancer Drugs and Cancer-Associated Fibroblasts by on-Chip Reconstitution of Immunocompetent Tumor Microenvironments. Cell Rep. 25, 3884–3893.e3. [https://doi.org/10.1016/j.celrep.2018.12.015](https://doi.org/10.1016/j.celrep.2018.12.015).

38. Veith, I., Nurmik, M., Mencattini, A., Damei, I., Lansche, C., Brosseau, S., Gropplero, G., Corgnac, S., Filippi, J., Poté , N., et al. (2024). Assessing Personalized Responses to Anti-PD-1 Treatment Using Patient-Derived Lung Tumor-on-Chip. Cell Rep. Med. 5, 101549. [https://doi.org/10.1016/j.xcrm.2024.101549](https://doi.org/10.1016/j.xcrm.2024.101549).

39. Nurmik, M., Ladaigue, S., Hofer, I., Debache, A., Veith, I., Mechta-Grigoriou, F., Descroix, S., Zalcman, G., and Parrini, M.C. (2025). Protocol for the Biofabrication of Immunocompetent Tumor-on-Chip Models from Patient Solid Tumors for Assessment of Anticancer Therapies. STAR Protoc. 6, 103895. [https://doi.org/10.1016/j.xpro.2025.103895](https://doi.org/10.1016/j.xpro.2025.103895).

40. Horowitz, L.F., Rodriguez, A.D., Au-Yeung, A., Bishop, K.W., Barner, L.A., Mishra, G., Raman, A., Delgado, P., Liu, J.T.C., Gujral, T.S., et al. (2021). Microdissected ‘Cuboids’ for Microfluidic Drug Testing of Intact Tissues. Lab Chip 21, 122–142. [https://doi.org/10.1039/D0LC00801J](https://doi.org/10.1039/D0LC00801J).

41. Chakrabarty, S., Quiros-Solano, W.F., Kuijten, M.M.P., Haspels, B., Mallya, S., Lo, C.S.Y., Othman, A., Silvestri, C., van de Stolpe, A., Gaio, N., et al. (2022). A Microfluidic Cancer-on-Chip Platform Predicts Drug Response Using Organotypic Tumor Slice Culture. Cancer Res. 82, 510–520. [https://doi.org/10.1158/0008-5472.CAN-21-0799](https://doi.org/10.1158/0008-5472.CAN-21-0799).

42. Ladan, M.M., Meijer, T.G., Verkaik, N.S., de Monye, C., Koppert, L.B., Oomen-de Hoop, E., van Deurzen, C.H.M., Kanaar, R., Nonnekens, J., van Gent, D.C., and Jager, A. (2023). Proof-of-Concept Study Linking Ex Vivo Sensitivity Testing to Neoadjuvant Anthracycline-Based Chemotherapy Response in Breast Cancer Patients. Npj Breast Cancer 9, 80. [https://doi.org/10.1038/s41523-023-00583-6](https://doi.org/10.1038/s41523-023-00583-6).

43. Ong, L.J.Y., Chia, S., Wong, S.Q.R., Zhang, X., Chua, H., Loo, J.M., Chua, W.Y., Chua, C., Tan, E., Hentze, H., et al. (2022). A Comparative Study of Tumour-on-Chip Models with Patient-Derived Xenografts for Predicting Chemotherapy Efficacy in Colorectal Cancer Patients. Front. Bioeng. Biotechnol. 10, 952726. [https://doi.org/10.3389/fbioe.2022.952726](https://doi.org/10.3389/fbioe.2022.952726).

44. Steinberg, E., Friedman, R., Goldstein, Y., Friedman, N., Beharier, O., Demma, J.A., Zamir, G., Hubert, A., and Benny, O. (2023). A Fully 3D-Printed Versatile Tumor-on-a-Chip Allows Multi-Drug Screening and Correlation with Clinical Outcomes for Personalized Medicine. Commun. Biol. 6, 1157. [https://doi.org/10.1038/s42003-023-05531-5](https://doi.org/10.1038/s42003-023-05531-5).

45. Zhang, M., and Zhang, B. (2025). Extracellular Matrix Stiffness: Mechanisms in Tumor Progression and Therapeutic Potential in Cancer. Exp. Hematol. Oncol. 14, 54. [https://doi.org/10.1186/s40164-025-00647-2](https://doi.org/10.1186/s40164-025-00647-2).

46. Northey, J.J., Liphardt, J.T., Shepherd, J.A., Hwang, E.S., Chen, Y.Y., Hansen, K.C., Littlepage, L.E., and Weaver, V.M. (2020). Stiff Stroma Increases Breast Cancer Risk by Inducing the Oncogene ZNF217. J. Clin. Investig. 130, 5721–5737. [https://doi.org/10.1172/JCI129249](https://doi.org/10.1172/JCI129249).

47. Jeong, J.-H. (2016). Co-Culture of Tumor Spheroids and Fibroblasts in a Collagen Matrix-Incorporated Microfluidic Chip Mimics Reciprocal Activation in Solid Tumor Microenvironment. PLoS One 11, 1–17. [https://doi.org/10.1371/journal.pone.0159013](https://doi.org/10.1371/journal.pone.0159013).

48. Alamá n-Dı´ez, P., Borau, C., Guerrero, P.E., Amaveda, H., Mora, M., Fraile, J.M., Garcı´a-Gareta, E., Garcı´a-Aznar, J.M., and Pérez, M.Á . (2023). Collagen-Laponite Nanoclay Hydrogels for Tumor Spheroid Growth. Biomacromolecules 24, 2879–2891. [https://doi.org/10.1021/acs.biomac.3c00257](https://doi.org/10.1021/acs.biomac.3c00257).

49. Polidoro, M.A., Ferrari, E., Soldani, C., Franceschini, B., Saladino, G., Rosina, A., Mainardi, A., D’Autilia, F., Pugliese, N., Costa, G., et al. (2024). Cholangiocarcinoma-on-a-Chip: A Human 3D Platform for Personalised Medicine. JHEP Rep. 6, 100910. [https://doi.org/10.1016/j.jhepr.2023.100910](https://doi.org/10.1016/j.jhepr.2023.100910).

50. Herná ndez-Hatibi, S., Guerrero, P.E., Garcı´a-Aznar, J.M., and Garcı´a-Gareta, E. (2024). Polydopamine Interfacial Coating for Stable Tumor-on-a-Chip Models: Application for Pancreatic Ductal Adenocarcinoma. Biomacromolecules 25, 5169–5180. [https://doi.org/10.1021/acs.biomac.4c00551](https://doi.org/10.1021/acs.biomac.4c00551).

51. Meric-Bernstam, F., Lloyd, M.W., Koc, S., Evrard, Y.A., McShane, L.M., Lewis, M.T., Evans, K.W., Li, D., Rubinstein, L., Welm, A., et al. (2024). Assessment of Patient-Derived Xenograft Growth and Antitumor Activity: The NCI PDXNet Consensus Recommendations. Mol. Cancer Ther. 23, 924–938. [https://doi.org/10.1158/1535-7163.MCT-23-0471](https://doi.org/10.1158/1535-7163.MCT-23-0471).

52. Trapani, D., Diogo, M.-B., Giuseppe, C., Alessandra, G., George, P., and Nadia, H. (2025). Updated Treatment Recommendations for Systemic Treatment: From the ESMO Metastatic Breast Cancer Living Guideline. Ann. Oncol. 36, 1414–1418. [https://doi.org/10.1016/j.annonc.2025.07.017](https://doi.org/10.1016/j.annonc.2025.07.017).

53. Liston, D.R., and Davis, M. (2017). Clinically Relevant Concentrations of Anticancer Drugs: A Guide for Nonclinical Studies. Clin. Cancer Res. 23, 3489–3498. [https://doi.org/10.1158/1078-0432.CCR-16-3083](https://doi.org/10.1158/1078-0432.CCR-16-3083).

54. Pettinato, M.C. (2021). Introduction to Antibody-Drug Conjugates. Anti-bodies 10, 42. [https://doi.org/10.3390/antib10040042](https://doi.org/10.3390/antib10040042).

55. Takahashi, S., Karayama, M., Takahashi, M., Watanabe, J., Minami, H., Yamamoto, N., Kinoshita, I., Lin, C.C., Im, Y.H., Achiwa, I., et al. (2021). Pharmacokinetics, Safety, and Efficacy of Trastuzumab Deruxtecan with Concomitant Ritonavir or Itraconazole in Patients with HER2-Expressing Advanced Solid Tumors. Clin. Cancer Res. 27, 5771–5780. [https://doi.org/10.1158/1078-0432.CCR-21-1560](https://doi.org/10.1158/1078-0432.CCR-21-1560).

56. Yin, O., Xiong, Y., Endo, S., Yoshihara, K., Garimella, T., AbuTarif, M., Wada, R., LaCreta, F., and Seiko Endo. (2021). Population Pharmacokinetics of Trastuzumab Deruxtecan in Patients with HER2-Positive Breast Cancer and Other Solid Tumors. Clin. Pharmacol. Ther. 109, 1314–1325. [https://doi.org/10.1002/cpt.2096](https://doi.org/10.1002/cpt.2096).

57. Vasalou, C., Proia, T.A., Kazlauskas, L., Przybyla, A., Sung, M., Mamidi, S., Maratea, K., Griffin, M., Sargeant, R., Urosevic, J., et al. (2024).

Quantitative Evaluation of Trastuzumab Deruxtecan Pharmacokinetics and Pharmacodynamics in Mouse Models of Varying Degrees of HER2 Expression. CPT Pharmacometrics Syst. Pharmacol. 13, 994–1005. [https://doi.org/10.1002/psp4.13133](https://doi.org/10.1002/psp4.13133).

58. Schmid, P., Cortes, J., Pusztai, L., McArthur, H., Kü mmel, S., Bergh, J., Denkert, C., Park, Y.H., Hui, R., Harbeck, N., et al. (2020). Pembrolizumab for Early Triple-Negative Breast Cancer. N. Engl. J. Med. 382, 810–821. [https://doi.org/10.1056/NEJMoa1910549](https://doi.org/10.1056/NEJMoa1910549).

59. Wang, E., Xiang, K., Zhang, Y., and Wang, X.-F. (2022). Patient-Derived Organoids (PDOs) and PDO-Derived Xenografts (PDOXs): New Opportunities in Establishing Faithful Pre-Clinical Cancer Models. J. Natl. Cancer Cent. 2, 263–276. [https://doi.org/10.1016/j.jncc.2022.10.001](https://doi.org/10.1016/j.jncc.2022.10.001).

60. Martı´n, M., Pandiella, A., Vargas-Castrilló n, E., Dı´az-Rodrı´guez, E., Iglesias-Hernangó mez, T., Martı´nez Cano, C., Ferná ndez-Cuesta, I., Winkow, E., and Perelló , M.F. (2024). Trastuzumab Deruxtecan in Breast Cancer. Crit. Rev. Oncol. Hematol. 198, 104355. [https://doi.org/10.1016/j.cri-trevonc.2024.104355](https://doi.org/10.1016/j.critrevonc.2024.104355).

61. Tsao, L.-C., Wang, J.S., Ma, X., Sodhi, S., Ragusa, J.V., Liu, B., McBane, J., Wang, T., Wei, J., Liu, C.X., et al. (2025). Effective Extracellular Payload Release and Immunomodulatory Interactions Govern the Therapeutic Effect of Trastuzumab Deruxtecan (t-DXd). Nat. Commun. 16, 3167. [https://doi.org/10.1038/s41467-025-58266-8](https://doi.org/10.1038/s41467-025-58266-8).

62. Ogitani, Y., Hagihara, K., Oitate, M., Naito, H., and Agatsuma, T. (2016). Bystander Killing Effect of DS-8201a, a Novel Anti-Human Epidermal Growth Factor Receptor 2 Antibody–Drug Conjugate, in Tumors with Human Epidermal Growth Factor Receptor 2 Heterogeneity. Cancer Sci. 107, 1039–1046. [https://doi.org/10.1111/cas.12966](https://doi.org/10.1111/cas.12966).

63. Hofer, I., Kieffer, Y., Mencattini, A., Croizer, H., Mhaidly, R., Descroix, S., Le Tourneau, C., Kamal, M., Lamy, C., Bonneau, C., et al. (2026). An Extracellular Matrix–Producing Subset of Cancer-Associated Fibroblasts Drives Chemoresistance in Breast Cancer via SRC Activation and G0S2 Upregulation. Cancer Res. 86, 1054–1072. [https://doi.org/10.1158/0008-5472.CAN-25-0966](https://doi.org/10.1158/0008-5472.CAN-25-0966).

64. Servant, R., Garioni, M., Vlajnic, T., Blind, M., Pueschel, H., Mü ller, D.C., Zellweger, T., Templeton, A.J., Garofoli, A., Maletti, S., et al. (2021). Prostate Cancer Patient-Derived Organoids: Detailed Outcome from a Prospective Cohort of 81 Clinical Specimens. J. Pathol. 254, 543–555. [https://doi.org/10.1002/path.5698](https://doi.org/10.1002/path.5698).

65. R Core Team (2021). R: A Language and Environment for Statistical Computing (R Foundation for Statistical Computing). [https://www.R-project.org/](https://www.R-project.org/).

66. Schindelin, J., Arganda-Carreras, I., Frise, E., Kaynig, V., Longair, M., Pietzsch, T., Preibisch, S., Rueden, C., Saalfeld, S., Schmid, B., et al. (2012). Fiji: An Open-Source Platform for Biological-Image Analysis. Nat. Methods 9, 676–682. [https://doi.org/10.1038/nmeth.2019](https://doi.org/10.1038/nmeth.2019).

67. Marangoni, E., Cé cile, L., Coussy, F., El-Botty, R., Châ teau-Joubert, S., Servely, J.L., de Plater, L., Assayag, F., Dahmani, A., Montaudon, E., et al. (2018). Capecitabine Efficacy Is Correlated with TYMP and RB1 Expression in PDX Established from Triple-Negative Breast Cancers. Clin. Cancer Res. 24, 2605–2615. [https://doi.org/10.1158/1078-0432.CCR-17-3490](https://doi.org/10.1158/1078-0432.CCR-17-3490).

68. Ter Brugge, P., Moser, S.C., Biè che, I., Kristel, P., Ibadioune, S., Eeckhoutte, A., de Bruijn, R., van der Burg, E., Lutz, C., Annunziato, S., et al. (2023). Homologous Recombination Deficiency Derived from Whole-Genome Sequencing Predicts Platinum Response in Triple-Negative Breast Cancers. Nat. Commun. 14, 1958. [https://doi.org/10.1038/s41467-023-37537-2](https://doi.org/10.1038/s41467-023-37537-2).

69. Coussy, F., El Botty, R., Lavigne, M., Gu, C., Fuhrmann, L., Briaux, A., de Koning, L., Dahmani, A., Montaudon, E., Morisset, L., et al. (2020). Combination of PI3K and MEK Inhibitors Yields Durable Remission in PDX Models of PIK3CA-Mutated Metaplastic Breast Cancers. J. Hematol. Oncol. 13, 13. [https://doi.org/10.1186/s13045-020-0846-y](https://doi.org/10.1186/s13045-020-0846-y).

70. Coussy, F., El-Botty, R., Châ teau-Joubert, S., Dahmani, A., Montaudon, E., Leboucher, S., Morisset, L., Painsec, P., Sourd, L., Huguet, L., et al. (2020). BRCAness, SLFN11, and RB1 Loss Predict Response to Topoisomerase i Inhibitors in Triple-Negative Breast Cancers. Sci. Transl. Med. 12, eaax2625. [https://doi.org/10.1126/scitranslmed.aax2625](https://doi.org/10.1126/scitranslmed.aax2625).

## STAR★METHODS

## KEY RESOURCES TABLE

| REAGENT or RESOURCE | SOURCE | IDENTIFIER |
| --- | --- | --- |
| Antibodies |  |  |
| Monoclonal antibodies conjugated with MACS | Miltenyi Biotec | 130-104-694 |
| Microbeads |  |  |
| SPY650-DNA | Sprirochrom | SC501 |
| EdU | Thermofisher | C10640 |
| Anti-pancytokeratin antibody (Cy3) | ThermoFisher | 42-9003-82 |
| Cell Event Caspase-3/7 Green Detection | Thermofisher | C10423 |
| Reagent |  |  |
| Biological samples |  |  |
| Patient-derived-Xenografts (PDX): | Preclinical Research Laboratory - Institut Curie | HBCx-14,HBCx-157, HBCx-164, HBCx-178, HBCx-239, HBCx-73 |
| Chemicals, peptides, and recombinant proteins |  |  |
| Cisplatin | Accord | CISplatin Accord® |
| Capecitabine | Biogaran | Cape´citabine biogaran ® |
| Carboplatin | Accord | CARBOplatin Accord® |
| Trastuzumab-deruxtecan | Daiichi-Sankyo | Enhertu® |
| Trichloro(1H,1H,2H,2H-perfluorooctyl)silane | Sigma-Aldrich | 448931 |
| Critical commercial assays |  |  |
| Tumor dissociation kit | Miltenyi Biotec | 130-095-929 |
| Magnetic cell sorting (MACS) | Miltenyi Biotec | 130-091-051 |
| LIVE/DEAD<sup>TM</sup> Viability/Cytotoxicity Kit | ThermoFisher | R37601 |
| Image-iT DEAD Green Viability Stain kit | ThermoFisher | I10291 |
| Deposited data |  |  |
| Raw and analyzed data | This paper | https://github.com/mmbm-ipgg/Helal-et-al.-2026-Cell-Reports-Medicine or https://doi.org/10.5281/zenodo.21716265 |
| Experimental models: Organisms/strains |  |  |
| Mouse: Swiss Nude (Crt:NU(Ico)-Foxn1<sup>nu</sup>) | CRL | 620 |
| Software and algorithms |  |  |
| R: version 4.4.2 | R Core Team<sup>65</sup> | https://www.R-project.org/ |
| ImageJ | Schindelin et al.<sup>66</sup> | https://imagej.nih.gov/ij/ |
| Other |  |  |
| Red Blood Cell Lysis Solution | Miltenyi Biotec | 130-094-183 |
| Debris Removal Solution | Miltenyi Biotec | 130-109-398 |
| Dead Cell Removal Microbeads | Miltenyi Biotec | 130-090-101 |
| Microfluidic devices | Aim-Biotech | DAX-1 |
| Rat tail collagen | Thermofisher | A1048301 |

## EXPERIMENTAL MODEL AND STUDY PARTICIPANT DETAILS

## PDX

PDX Models were generated at Institut Curie (LIP). Tumor fragments were removed from standard-of-care surgical resections or biopsies of metastatic sites during surgery of female breast cancer patients and grafted into the interscapular fat pad of 8- to 12-weekold female Swiss Nude immunocompromised (Crl:NU(Ico)-Foxn1<sup>nu</sup>) mice (Charles River Laboratories) under anesthesia. The housing facility was kept at 22◦C (±2◦C) with a relative humidity of 30–70%. The light/dark cycle was 12 h light/12 h dark. Mice were maintained on a standard diet (4RF25, Mucedola SRL, Italy) and were given free access to food and water. The experiments were conducted following institutional guidelines and the rules of the French Ethics Committee: CEEA-IC (Comité d’Ethique en matière d’expérimentation animale de l’Institut Curie, National registration no.: #118); project authorization no.: APA-FIS#258702020060410487032. BC subtype used are HBCx-14, HBCx-157, HBCx-164, and HBCx-178, HBCx-73, HBCx-239.

## Patients

For patient samples, the study was approved by the Ethical Review Board of Institut Curie (DATA250232), and written informed consent was obtained from all participants.

Patient female biopsies and resection have been extracted after chirurgical intervention of breast cancer at the Hô pital Curie. Human breast tumor fragments were obtained with patients’ informed consent. Other patient features (age, race, ancestry, ethnicity, and socioeconomic status) remain unknown for sake of non-divulgation of private information. At least two microfluidic chips have been quantified for each patient samples, depending on sample’s size, and the number of isolated cancer cells. All patients were informed and consent.

## METHOD DETAILS

## PDX establishment and in vivo efficacies

PDX models of BC were generated at Institut Curie (LIP, Paris, France) using specimens from standard-of-care surgical resections or biopsies of metastatic sites from patients with BC as previously detailed.<sup>67,68</sup> Non-necrotic tumor fragments of 30–60 mm<sup>3</sup> were heterotopically implanted into the interscapular fat pad of female Swiss nude immunocompromised mice (Charles River Laboratories). Once established, PDXs were histologically characterized to confirm similarity to the corresponding patient tumor. Several molecular subtypes of BC were engrafted to capture the disease’s heterogeneity: four triple-negative breast cancers (TNBC, HBCx-14, HBCx-157, HBCx-164, and HBCx-178), one HER2 3+ (HBCx-73), and one ER+ (HBCx-239).<sup>68–70</sup> For each BC subtype, PDX were then divided in two groups: one group not treated (control) and one group in which mice were treated with at least 3 clinically relevant drugs: carboplatin (alkylating agent, 90mg/kg, one intraperitoneal injection every 3 weeks),<sup>63</sup> capecitabine (anti-metabolite, oral prodrug of 5FU, 540 mg/kg, 5 times a week per os) and paclitaxel (anti-microtubule agent, 25 mg/kg, one intraperitoneal injection once a week). Cisplatin (alkylating agent, 6mg/kg, one intraperitoneal injection every 3 weeks) was also tested on the HBCx-14 model.<sup>67</sup> Additionally, trastuzumab-deruxtecan (an antibody-drug conjugate targeting HER2, 10 mg/kg or 4 mg/kg one intraperitoneal injection at D1) was tested on HBCx-73 (HER2 3+) and HBCx-239 (ER + HER2 1+), respectively. Tumor growth was evaluated twice weekly by measurement of two perpendicular diameters of tumors using calipers over 40 days or until ethical size was reached (2000 mm<sup>3</sup>), whichever occurred first. Tumor volume was approximated as

$$
\mathrm { T V } = { \frac { a \times b ^ { 2 } } { 2 } }
$$

where a and b represent the longest and shortest diameters, respectively. For each tumor, volumes were reported to the initial volume as relative tumor volume (RTV). Means (and SE) of RTV in the same treatment group were calculated, and growth curves were established as a function of time. Tumor growth inhibition (TGI) was assessed by comparing mean tumor volumes in the treated and control groups at the same time point, using the formula:

$$
\mathsf { T G I } \: = \: \left[ \mathsf { 1 } \: - \frac { \mathsf { R T V _ { t r e a t e d } } } { \mathsf { R T V _ { c o n t r o l } } } \right] \times \mathsf { 1 0 0 } \: \mathsf { a t } \: \mathsf { d a y _ { m a x } } .
$$

and changes in tumor volume were calculated in the treated groups as follows:

$$
\% \mathrm{VC} = \frac{V(t_{max}) - V(0)}{V(0)} \times 100
$$

where V(0) is the inial tumor volume at day 0 and $V ( t _ { m a x } )$ is the tumor volume at the maximal time point.<sup>23,51</sup> PDX models were classified as either sensitive or resistant to treatment in vivo based on the TGI and %VC. Tumors were considered sensitive when the TGI was above 90% and resistant below 60%. For intermediate cases (60% < TGI < 90%), classification was refined using the %VC in the treated group and tumors were categorized as resistant if they displayed progressive disease (%VC > + 35%), and as sensitive if they exhibited either stable disease $( - 50\% \leq \% \lor C  \leq + 35\% )$ or tumor response (%VC − 50%).<sup>51</sup>

## Tumor dissociation of breast cancer PDX

Tumors from the control groups of PDX models were resected and sent immediately to MMBM laboratory at room temperature in a 50 mL Falcon filled with DMEM. The PDX tumors measured approximately 20 × 15 mm (±2 mm) upon collection, corresponding to the final tumor volume observed in the in vivo experiments. Tumor tissues were dissociated into single-cell suspensions by combining mechanical dissociation with enzymatic degradation of the extracellular matrix to maintain the structural integrity of tissues. The protocol used was compatible for both primary human tumor tissues and xenografts, and optimized for a wide range of tumor types, including BC. Directly upon arrival, tumors were manually minced into small fragments (1–2 mm<sup>3</sup>) with a scalpel and enzymatically digested with a tumor dissociation kit (Miltenyi Biotec, #130-095-929), according to the manufacturer’s instructions, and placed in a thermomixer (37◦C, 500 RPM) for 45 min. After dissociation, samples were applied to a filter (70 μm strainer) to remove any remaining larger particles from cell suspensions and placed in medium A: RPMI-1640 (GE healthcare) supplemented with 10% human AB serum (Institut Jacques Boy, Reims, France), 1% of Sodium Pyruvate, and 0.1% Penicillin/Streptomycin before proceeding to tumoral cells isolation.

The magnetic cell sorting (MACS) (Miltenyi, 130-091-051) was used along with the requisite kits in order to isolate the tumor cells from the different TME components. First, red blood cells were lysed using the Red Blood Cell Lysis Solution (Miltenyi Biotec, #130-094-183), which is suitable for single-cell suspensions of both human and mouse origin. Then, cell debris which often occurs after tissue dissociation and impairs downstream applications were removed using a density gradient and the Debris Removal Solution (Miltenyi Biotec, #130-109-398). Third, dead cells were magnetically labeled using the Dead Cell Removal Microbeads (Miltenyi Biotec, #130-090-101) and passed through a magnetic separation column according to the supplier’s protocol. Since microbeads target phosphatidylserine, early apoptotic cells with an intact cellular membrane were also retained in the column and therefore eliminated from the samples. Finally, mouse cells were magnetically labeled with a cocktail of monoclonal antibodies conjugated with MACS Microbeads (Miltenyi Biotec, #130-104-694) and the pellet was placed in the magnetic field of the separation column. Mouse cells were retained within the column, whereas the unlabelled viable human tumoral cells that ran through the column were collected, counted, and processed for the tumor-on-chip preparation (see below).

## Breast-cancer patient samples

Fresh human tumor samples were provided by the Pathology Department of Institut Curie (Paris, France) from patients who received a standard-of-care surgical resection of breast cancer (patients #1–6). Tissue specimens corresponded to surgical residues available after histopathological examination and deemed unnecessary for diagnostic purposes. Tumor samples were dissociated using an adapted and simplified version of the protocol previously described in the BC PDX tumor dissociation section. For the preparation of human-derived ToC, only red blood cells and debris were removed using the same techniques and reagents as described above. We subsequently implemented a dedicated pipeline to allow direct processing of freshly obtained biopsies, which were directly transferred to our laboratory by the radiology department, for integration into the ToC platform (patient #7).

Patients were informed of the potential use of their samples and related data for research, and they provided a written non-opposition form according to the French rules on non-interventional studies using leftover biological specimens for research. The human experimental procedures follow the Declaration of Helsinki guidelines.

Among the received human samples, the ones having a cell viability lower than 50% at day 0 have been discarded from the final analysis.

## Tumor-on-chip preparation

Microfluidic devices (#DAX-1) were purchased from AIM-Biotech. A matrix composed of type I rat tail collagen (Thermofisher, #A1048301) was prepared at the final concentration of 2.5 mg/mL according to manufacturer protocol with 10X PBS (Gibco, #12579099), distilled H<sub>2</sub>O (Gibco, #15230162) and pH neutralisation of the resulting collagen mixture to 7.0 using 1N NaOH solution (Sigma-Aldrich, #S2770). Following tumor dissociation, tumor cells were counted, suspended in the freshly prepared collagen matrix, and manually injected into the central chamber of the DAX-1 chips at a final density of 4000 tumor cells/μL. All pipettes, tips, chips, and reagents were kept chilled to pre-empt premature polymerization of the gel. Each chip was loaded with 10 μL of gel equivalent to 4 × 10<sup>4</sup> tumor cells/chip. After the addition of the gel, the chip was incubated in a humidified chamber for 50 min in the incubator (37 ∘ C, 5% CO<sub>2</sub>). After gel polymerization, 200 μL of either medium A alone (control) or containing increasing concentrations of drugs was added to the lateral chambers of the chip: carboplatin, cisplatin, 5FU, paclitaxel, trastuzumab-deruxtecan. Drugs were given by the Institut Curie pharmacy. The device was operated under static conditions, and the culture medium (±drug) diffuses passively from the lateral channels of the AimBiotech chip toward the cell-embedded collagen. The total volume of medium in the chip (lateral channels+reservoir) is about 250 μL. Gas exchange was regulated by placing the chips in a humidified incubator (37◦C, 5% CO<sub>2</sub>) for 4 days. The Aimbiotech device features a gas-permeable membrane, thereby supporting adequate gas exchange throughout the culture period. No dedicated bubble traps were used, as the two lateral channels and careful loading procedures avoid bubble formation during operation.

For each BC-PDX model, at least three biological replicates were performed (i.e., the same breast cancer model was engrafted in three mice or more); and for each biological replicate, at least two technical replicates (i.e., two collagen gels containing tumor cells isolated from the same PDX tumor) were tested and analyzed for each drug concentration.

## Drug sensitivity assay

Tumor cell viability was quantified after 96h of drug exposure on the ToC platform using the LIVE/DEAD Viability/Cytotoxicity Kit (ThermoFisher, #R37601). Live cells were stained with calcein-AM (GFP), whereas dead cells were labeled with ethidium homodimer-1 (Cy5). Images were acquired with a spinning disk Leica, Objective 10X, NA 0.3.

The LIVE/DEAD assay was performed every 24h from D0 to D4, to both determine the optimal time point for drug sensitivity assessment and to characterize response kinetics. For each drug, cell viability was assessed following exposure to a harmonized panel of four concentrations (1, 10, 20, and $5 0   \mu \mathsf { M } )$ , except for trastuzumab-deruxtecan, which was tested at 0.01, 0.1, 0.5, 1, 10, 100, and 1000 μg/mL. Viability values were normalized to both the untreated control and the baseline measurement at D0. For aphidicolin experiments, following gel polymerization, cells were pre-incubated for 5 min at $3 7 ^ { \circ } \mathsf { C }$ with medium A supplemented with aphidicolin (2.95 μM), prior to the addition of either medium A alone or T-DXd into the lateral chambers of the chips.

For patient samples, a fixable Image-iT DEAD Green Viability Stain kit (ThermoFisher, #I10291) was used to selectively label dead cells with a live-cell impermeant DNA-binding dye (GFP). Chips were fixed with 4% PFA for 20 min, permeabilized with PBS containing 0.1% Triton for $2 \; \mathsf { h } ,$ and stained overnight with anti-pancytokeratin antibody (Cy3, ThermoFisher, #42-9003-82). Nuclei were counterstained with Hoechst to enable total cell counting. Human cancer cells were identified as pancytokeratin-positive, and viability was quantified based on the DEAD Green signal.

The % of cell viability represents the percentatge of live cells over the total number of cells (live + dead cells). The relative tumor cell viability represents the % of cell viability of treated cells normalized to the untreated conditions. We considered a reduction greater than 33% in relative tumor cell viability as a biologically relevant threshold to discriminate drug sensitivity profiles in the ToC assay.

## EdU assay

Culture medium was removed from the chips and replaced with EdU solution $( 1 0 \mu \mathsf { M }$ in culture medium), and chips were incubated for 2h at $37^{\circ}C/5\%CO_{2}$ Chips were then fixed for 30 min, washed with PBS 1X, permeabilized with 0.1% Triton X-100 in PBS for 30 min, and washed with 2% BSA in PBS for 2h. The Click-iT reaction buffer (Thermofisher, #C10640) was prepared by combining 440 μL of Click-iT EdU buffer additive 1X, 10 μL of copper protectant, 1.2 μL of Alexa Fluor picolyl azide $( \mathsf { C y } 5 )$ , and $5 0 \mu \mathrm { L }$ of reaction buffer additive, for a total volume of $5 0 0   \mu \mathrm { L }$ (sufficient for 5 chips). The PBS/BSA solution was removed from the chips and replaced with $1 0 0   \mu \mathsf { L }$ of the Click-iT total solution per chip, and chips were incubated for 3h at room temperature, protected from light. Chips were then rinsed with 2% BSA in PBS for 1h. Nuclei were counterstained with Hoechst (0.8 μL in 200 μL PBS/BSA) for 2h at room temperature.

## Mitosis follow-up

The stock solution of SPY650 (Sprirochrom, #SC501) was diluted 1000X in culture medium. The medium within the chips was removed and replaced by $1 0 0   \mu \mathsf { L }$ of SPY650 solution. Chips were incubated at 37◦C/5% $\mathrm { C O } _ { 2 }$ for 1h. The live imaging was then performed with a wide-field microscope, for 72h, with an z stack image every 10 min.

## Microfluidic setup for live cell imaging

To validate our endpoint measurement method, we compared it with the cell-death dynamics observed by live-cell imaging of the chips. An adapted version of our previously described microfluidic setup<sup>38</sup> was used to continuously image cells within the device. Briefly, the tumor-on-chips were mounted on the motorized stage of an inverted wide-field fluorescence video-microscope (DMi8, Leica and TI3, Nikon), enclosed in an incubation chamber to provide a humid atmosphere with 5% $\mathrm { C O } _ { 2 }$ at $3 7 ^ { \circ } \mathsf { C }$ . Images were taken by using either a Photometrics Prime BSI Express camera and a CoolLed PE4000 light source (Nikon TI2) or a Retiga R6 camera and Lumencor SOLA SE 365 light engine (Leica DMi8). All acquisitions were carried out using the MetaMorph software. A 4X objective was used. For each chip, 2–4 positions were acquired. For cancer death analysis, 6 mM of CellEvent Caspase-3/7 Green Detection Reagent (Thermofisher, #C10423, green fluorescence) was added to the culture medium, and image acquisition was carried out for each position every 30 min for 72-96h. Resulting analysis of apoptotic signaling on acquired video was carried out using ImageJ and TM-STAMP software as described in our prior publications.<sup>38</sup>

## Image analysis

For live/dead assay, nine fields of view were acquired using a 10X objective within each chip. Viability was calculated for each field as the percentage of live cells over the total of cells as Cell viability $= \; \frac { \mathsf { N u m b e r ^ { L i v e c e l l s } } } { \mathsf { N u m b e r ^ { L i v e c e l l s } } { + } \mathsf { N u m b e r ^ { D e a d c e l l s } } } ,$ then averaged across the nine images per chip. The relative cell viability was normalized to the control conditions (untreated) each day as Relative cell viabilit $\begin{array} { r } { \mathsf { V _ { a t \; d a y \; D } } \; = \; \left( \frac { \mathsf { C e l l \; v i a b i l i t y ^ { t r e a t e d } } } { \mathsf { C e l l \; v i a b i l i t y ^ { u r t r e a t e d } } } \right) _ { \mathsf { a t \; d a y \; D } } } \end{array}$

For the pancytokeratin assay in human tumor samples, dead tumor cells were identified as pancytokeratin-positive and stained green. Tumor cell viability was expressed as the percentage of live tumor cells on the total number of cells and averaged across the nine fields per chip. These values were then compared to the corresponding untreated control conditions.

For live experiments, brightfield images were processed. First, background subtraction (10 px) was applied prior to segmentation using Otsu thresholding, followed by closing and dilation steps. Quantification was performed using the Analyze Particles function with a size threshold of 50 px to infinity and no circularity constraint.

## Establishment of biopsy-on-chip

To simulate a clinical biopsy, PDX and patient tumor samples were biopsied ex vivo immediately upon arrival in the laboratory. An 18-gauge core needle, corresponding to a diameter of 1.02 mm, was passed three or four times through each tissue specimen, depending on the maximal length of the sample. Specimens were biopsied three times when the maximum length was ${ \geq } 2 0$ mm and four

## Cell Reports Medicine Article

times when the maximum length was <20 mm. This sampling strategy was established in close collaboration with radiologists, aiming to balance the need for sufficient cellular input for downstream assays with the practical constraints of routine clinical procedures. For each tumor, the resulting biopsy cores were collected in a separate Eppendorf tube, while the remaining tumor tissue was minced into fragments (1–2 mm<sup>3</sup>) using a scalpel. Both sample types, biopsy cores and whole-tumor fragments, were then dissociated in parallel with the same dissociation kits and protocols described above (Miltenyi Biotec, #130-091-051, #130-094-183, #130-109-398) to isolate tumoral cells and proceed to the biopsy-on-chip preparation (see below).

## Biopsy-on-Chip preparation: Microfluidic device design and fabrication

We engineered a custom model with no dead volume and a minimized volume of interest, specifically optimized for high-resolution imaging. In contrast, commercially available platforms such as the AIM Biotech (#DAX-1) chip allow imaging of less than one-third of the device’s total area. Indeed, a single 10x objective field covers only 0.479 mm<sup>2</sup>, approximately 1/28th of the chip’s available imaging surface (excluding depth), leaving a substantial fraction of the embedded cells unanalyzed. This inefficiency becomes particularly critical when working with the limited number of tumor cells obtained from small tissue samples such as core needle biopsies. To overcome this constraint, our device was specifically designed to maximize the proportion of analyzable cells, thereby enhancing both experimental throughput and imaging fidelity. For rapid prototyping and precise customization of channel geometry, molds were made from stiff plastic using a Mini-Mill/GX CNC micromilling machine (Minitech Machinery Corporation) from the IPGG UAR 3750 technology platform. The mold was then sent to our industrial partner for assembly into a steel mold frame. The molded chips were then returned to IPGG for drilling and were assembled with a 60 μm-thick COC-6013 film using laser welding (Turn-Key S system, Probylas). The 3D-printed molds were subsequently exposed to vapor phase silanization using trichloro(1H,1H,2H,2H-perfluorooctyl)silane (Sigma-Aldrich, #448931) to prevent liquid leakage and improve PDMS demolding quality. To eliminate potential cytotoxic effects from residual silane, the molds were thoroughly rinsed with isopropanol before use. Chips were fabricated by casting PDMS (Sylgard 184, Farnell, #101697) at a 10:1 w/w ratio of elastomer to curing agent. The mixture was degassed in a desiccator to remove air bubbles, then cured at 75◦C overnight. Once cured, the PDMS was peeled from the mold, and inlets of 1 mm diameter were created with a 1 mm puncher (World Precision Instrument, #15453532). Devices were cleaned with isopropanol, dried with compressed air, and residual particles were removed from the PDMS surface using transparent adhesive tape (Scotch Tape, 3M). The chips were then irreversibly bonded to 1.7 mm–thick glass coverslips via oxygen plasma treatment. As a result, the central incubation chamber has a diameter of 4000 μm (including pillars) with an injection hole in the center of the chamber of 850 μm, which ensures zero dead volume. The central chamber contains a volume of 3.5 μL, while the lateral channels and reservoirs accommodate a total medium volume of 150 μL per chip. As for the commercial chip, this device is operating in static conditions. The PDMS is gas-permeable, while temperature and CO<sub>2</sub> levels were controlled using a standard humidified incubator (37◦C, 5% CO<sub>2</sub>).

## QUANTIFICATION AND STATISTICAL ANALYSIS

## Softwares

Microscopy images were acquired with MetaMorph. Image analyses were performed with ImageJ (Version 2.16.0/1.54p).<sup>66</sup> Statistical tests were performed using R software (RStudio Version 2024.12.1 + 563 and R Version 4.4.2).<sup>65</sup>

## Analysis

Wilcoxon’s tests were used to compare AUC of treated and untreated mice models. One-way ANOVA and then posthoc Dunnett statistical tests were performed to compare treated and untreated conditions in ToC. For ToC experiments, at least two independent biological replicates were used for each PDX breast cancer model, with at least two technical replicates for each condition. The legend indicate the number of tumors (N) used for each condition. The graphs indicate the biological replicates and the mean ± SEM for PDX in ToC and animal models. For patient samples, the related graphs show the technical replicates (microfluific chips).