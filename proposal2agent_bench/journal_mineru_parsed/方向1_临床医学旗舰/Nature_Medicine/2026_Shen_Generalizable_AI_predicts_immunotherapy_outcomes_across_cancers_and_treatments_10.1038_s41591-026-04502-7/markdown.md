**Article**

[https://doi.org/10.1038/s41591-026-04502-7](https://doi.org/10.1038/s41591-026-04502-7)

# Generalizable AI predicts immunotherapy outcomes across cancers and treatments

Received: 3 June 2025

Accepted: 2 June 2026

Published online: 3 July 2026

Check for updates

**Wanxiang Shen  1,2, Intae Moon1, Thinh H. Nguyen  3, Michelle M. Li  1, Yepeng Huang**<strong><sup>1</sup></strong>**, Nitya Nair  4, Daniel Marbach  5 & Marinka Zitnik  1,6,7,8**

Immune checkpoint inhibitors (ICIs) are a standard treatment across cancers, yet most patients do not respond, and existing biomarkers generalize poorly across tumor types and therapies. Here we present COMPASS, a pan-cancer foundation model that predicts immunotherapy response from bulk tumor transcriptomes using a concept bottleneck transformer. COMPASS encodes gene expression through 44 biologically grounded immune concepts representing immune cell states, tumor−microenvironment interaction and signaling pathways. Trained on 10,184 tumors across 33 cancer types, COMPASS achieves better average performance than 22 methods across 16 clinical cohorts spanning seven cancers and six ICIs, improving accuracy by 8.5% and area under the precision-recall curve by 15.7% on average across cohorts. COMPASS generalizes to cancer types and treatments not represented during fine-tuning and may inform indication selection and patient stratification. In survival analyses, patients classified by COMPASS as responders had longer overall survival (hazard ratio = 4.7, P < 0.0001). Personalized response maps connect gene expression to immune concepts, identifying programs associated with response and resistance; in immune-inflamed non-responders, COMPASS highlights programs including TGFβ signaling, endothelial exclusion, CD4+ T cell dysfunction and B cell deficiency. COMPASS predicts immunotherapy response and provides hypothesis-generating mechanistic insight for trial design and translational studies.

ICIs have transformed cancer treatment, but clinical benefit remains uneven across tumor types, and only a minority of patients achieve durable responses<sup>1</sup>. Although tumor mutational burden (TMB) and programmed death ligand 1 (PD-L1) expression represent clinically validated predictive biomarkers, their limited accuracy restricts reliable patient selection<sup>2</sup>. Responses range from durable remission to primary resistance, reflecting differences in tumor–immune interactions. In solid tumors, ICI responders typically exhibit an immune-inflamed phenotype, marked by CD8+ T cell infiltration. Non-response is often associated with immune-desert or immune-excluded phenotypes<sup>3</sup>. A substantial subset of non-responders nevertheless maintains immune-inflamed characteristics, highlighting the biological complexity of resistance mechanisms. Improving prediction of ICI response and identifying mechanisms of response and resistance are essential for guiding personalized treatment and improving patient outcomes<sup>4</sup>.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Department of Biomedical Informatics, Harvard Medical School, Boston, MA, USA. <sup>2</sup>College of Pharmaceutical Sciences, Zhejiang University, Hangzhou, China. <sup>3</sup>Division of Immunology, Boston Children’s Hospital, Harvard Medical School, Boston, MA, USA. <sup>4</sup>Roche Pharma Research and Early Development, Oncology Early Clinical Development, Roche Innovation Center Basel, F. Hoffmann-La Roche Ltd., Basel, Switzerland. <sup>5</sup>Computational Sciences Center of Excellence, F. Hoffmann-La Roche Ltd., Basel, Switzerland. <sup>6</sup>Kempner Institute for the Study of Natural and Artificial Intelligence, Harvard University, Allston, MA, USA. <sup>7</sup>Broad Institute of MIT and Harvard, Cambridge, MA, USA. <sup>8</sup>Harvard Data Science Initiative, Cambridge, MA, USA. e-mail: [daniel.marbach.dm1@roche.com](mailto:daniel.marbach.dm1@roche.com); [marinka@hms.harvard.edu](mailto:marinka@hms.harvard.edu)</span></small>

Biomarkers, including TMB, PD-L1 immunohistochemistry (IHC) score, CD8+ T cell infiltration and immune gene expression signatures, provide incomplete insights into ICI response mechanisms<sup>5</sup>. High TMB correlates with clinical benefit to ICI in some cancers, likely as a surrogate for increased neoantigen presentation<sup>6</sup>, but fails to fully predict response: many high-TMB tumors remain refractory, whereas some low-TMB tumors respond robustly. Transcriptomic signatures, such as TIDE (T cell dysfunction)<sup>7</sup> and IMPRES (immune checkpoint activity)<sup>8</sup>, offer mechanistic insight but show variable predictive performance across cancer types<sup>9–11</sup>. A pan-cancer analysis of 27,810 ICI-treated patients further underscores these limitations, revealing weak or inconsistent associations among PD-L1, CD8+ T cells, immune gene scores and TMB with response across tumors<sup>12</sup>. Transcriptome-based machine learning models use gene expression and related omics signals to predict treatment response. ENLIGHT models response using transcriptome-derived gene interactions<sup>13–15</sup>. EaSIeR predicts response from interpretable immune and microenvironmental gene programs<sup>16</sup>. Graph-based approaches represent molecular dependencies as graphs and learn predictors over these structures<sup>17</sup>. Although valuable, many methods remain cancer type specific or rely on fixed interaction maps and predefined gene signature scores.

We developed COMPASS, a pan-cancer foundation model that learns interpretable tumor-immune concepts from transcriptomic data. COM-PASS uses a concept bottleneck architecture<sup>18</sup> that routes a patient’s transcriptome through human-readable concepts. In retinal imaging, for example, such models can first predict tissue and lesion maps and then use these intermediate outputs for diagnostic triage. We introduce this approach in cancer transcriptomics by defining tumor-immune concepts, pretraining with self-supervised contrastive learning on pan-cancer RNA sequencing (RNA-seq) and transferring to small clinical cohorts with parameter-efficient fine-tuning. COMPASS maps bulk RNA-seq profiles to biologically grounded concepts spanning immune cell states, tumor−microenvironment interactions and signaling pathways (Fig. 1a). It pretrains on transcriptomes from 33 cancer types and fine-tunes on clinical cohorts to predict response to ICIs, including anti-PD-1/programmed death ligand 1 (PD-L1), anti-cytotoxic T-lymphocyte-associated protein 4 (CTLA-4) and combination therapies (Fig. 1b,c).

We evaluate COMPASS on 1,133 patients from 16 clinical cohorts spanning seven cancer types, using pretreatment tumor RNA-seq

**Fig. 1 | Concept bottleneck foundation model for interpretable prediction of immunotherapy response. a**, Transfer of immuno-oncology knowledge via hierarchical concept learning. The COMPASS concept bottleneck architecture integrates TIME gene signatures capturing cell types, functional states and signaling pathways (top). Hierarchical feature learning transforms expression profiles into interpretable TIME representations through successive abstraction levels (bottom). This biologically grounded, parameter-efficient architecture enables generalizable and interpretable predictions of immunotherapy outcomes. b, Self-supervised pretraining on pan-cancer transcriptomes. Using contrastive learning, COMPASS projects bulk RNA-seq profiles into biologically grounded patient embeddings that capture essential cell type and functional pathway information. Triplet training aligns perturbed (augmented) versions of each tumor (A, A′) while distinguishing unrelated samples (B) in concept space. By leveraging large-scale, unlabeled pan-cancer cohorts, this process builds generalizable TIME representations that form the foundation for predictive tasks. c, Fine-tuning on clinical cohorts for explainable prediction of immunotherapy outcomes. The pretrained model is fine-tuned on clinical cohorts using supervised learning, where a lightweight classifier is added to predict ICI patient responses. Through parameter-efficient transfer learning, COMPASS adapts to diverse treatment regimens and patient populations without overfitting, generating interpretable predictions grounded in the learned TIME concepts. d, Architecture of the COMPASS model. The model comprises three components: (1) a transformer-based gene encoder that transforms expression profiles into context-aware representations; (2) a hierarchical concept projector that progressively aggregates these into multi-scale TIME concepts; and (3) a task-specific classifier that outputs predictions from concept-level features.

profiles to predict response to ICIs. In leave-one-cohort-out evaluation, COMPASS achieves the best average performance among 22 models, improving accuracy by 8.5% and area under the precision-recall curve (AUPRC) by 15.7%. Across settings, COMPASS generalizes to new cohorts, cancer types and treatments and supports parameter-efficient transfer to small clinical cohorts. In a held-out phase 2 trial of metastatic urothelial carcinoma, patients predicted as responders by COMPASS show significantly longer survival (hazard ratio = 4.7, P = 1.7 × 10<sup>−7</sup>), outperforming TMB and PD-L1 IHC biomarkers.

COMPASS generates personalized response maps that connect gene expression to immune concepts and provides mechanistic interpretation of treatment response for individual patients. The maps highlight key drivers (T cell exhaustion, myeloid programs and immunoregulatory signaling) and resolve cases where canonical immune phenotypes (inflamed, excluded and desert) are misleading. For example, inflamed non-responders exhibit TGFβ-driven suppression, vascular exclusion or CD4+/B cell dysfunction, whereas non-inflamed responders display residual cytotoxic activity or TMB-associated pathways without immunosuppressive signals. These results show that COMPASS identifies functional immune states that complement the coarse stratification provided by PD-L1 expression, TMB or bulk immune phenotypes. By combining transcriptomic data with tumor-immune modeling, COMPASS achieves cross-cancer and cross-therapy prediction and yields mechanistic insight into determinants of treatment response.

## Results

## COMPASS concept bottleneck transformer for immunotherapy response prediction

Predicting response to immunotherapy remains challenging because cohorts are small, patients are heterogeneous and tumor–immune interactions are complex. To address this, we developed COMPASS, a concept bottleneck model that combines pan-cancer pretraining on bulk tumor transcriptomes with a biologically structured architecture grounded in immune and stromal concepts (Fig. 1a). This design improves generalizability and enables parameter-efficient, interpretable adaptation to clinical settings.

To ground the model in biological features, we curated 132 gene signatures from the literature (Supplementary Data 1).

The projector’s concept bottleneck architecture (purple box) first maps gene embeddings to granular TIME concepts and then compresses these into higherlevel representations. The classifier leverages these biologically grounded features to distinguish responders from non-responders. During pretraining (blue box), triplet contrastive learning updates the encoder and projector to construct discriminative TIME representations. This is achieved through contrastive loss minimization, which reduces the cosine distance between perturbed (augmented) views of the same tumor (f<sub>A</sub>, f<sub>A</sub>′) while increasing their separation from other samples (f<sub>B</sub>) in the concept space. Fine-tuning (yellow box) employs supervised learning on clinical cohorts, selectively adapting components (encoder, projector or classifier) while preserving the interpretable concept hierarchy. e, Flexible fine-tuning strategies for clinical adaptation. Four transfer learning modes balance stability with adaptation to new clinical cohorts of varying sizes: (1) full fine-tuning (COMPASS-FFT): updates all components (encoder, projector, classifier), refining model weights for task-specific alignment; (2) partial fine-tuning (COMPASS-PFT): adjusts only projector and classifier, preserving encoder knowledge while recalibrating TIME concepts; (3) linear probing (COMPASS-LFT): updates classifier alone, leveraging frozen pretrained TIME concepts for small cohorts; and (4) no fine-tuning (COMPASS-NFT): uses cosine similarity to reference patients with known response labels in pretrained TIME space (Supplementary Fig. 1). Trainable components are denoted by fire icons (learnable weights) versus ice icons (frozen weights). Icons created in BioRender: TIME and high-level TIME concept icons in a, Shen, W. [https://biorender.com/3heg574](http://biorender.com/3heg574) (2026); patient and TIME concept icons in b–d, Shen, W. [https://biorender.com/3heg574](http://biorender.com/3heg574) (2026). NK, natural killer.

![](images/page_2_image_0.jpg)

The signatures capture immune cell types, functional states, pathways and non-immune tumor biology (for example, stromal programs and DNA damage response), which define COMPASSʼs interpretable representation of tumor-immune dynamics.

COMPASS uses a transformer-based gene language model to encode expression profiles of 15,672 protein-coding genes (Fig. 1d and Methods). It projects gene embeddings onto 132 gene signatures, which are then aggregated into 43 high-level tumor immune microenvironment (TIME) concepts using a hierarchical projector. A cancer type token is included as an additional concept. This process generates 44-dimensional patient embeddings that reflect patient-specific transcriptional programs.

We pretrained COMPASS on transcriptomes from 10,184 tumors in The Cancer Genome Atlas (TCGA) using self-supervised contrastive learning (Methods). Contrastive learning pulls perturbed (augmented) views of the same tumor together and pushes different tumors apart in the 44-dimensional concept space (Fig. 1d). This approach allows the model to learn patient representations of TIME. After pretraining,

![](images/page_3_chart_2.jpg)

b

Leave-one-cohort-out setting

![](images/page_3_image_5.jpg)

c

![](images/page_3_chart_7.jpg)

d

![](images/page_3_chart_9.jpg)

e

Cohort-to-cohort-transfer setting

![](images/page_3_image_12.jpg)

f

![](images/page_3_chart_14.jpg)

![](images/page_3_chart_15.jpg)

![](images/page_3_chart_16.jpg)

**Fig. 2 | Evaluation of COMPASS across clinical cohorts for immunotherapy response prediction. a**, Overview of clinical cohorts. Each column represents one patient. The dataset is diverse in cohort size, patient indication, drug treatment and response outcomes. It includes 16 cohorts across seven cancer types, categorized by size into large (four cohorts, n > 100: IMvigor210 (ref. 22), IMmotion150 (ref. 34), Ravi-1 (SU2C-MARK LUAD cohort)<sup>35</sup> and Liu<sup>36</sup>); medium (six cohorts, n = 30−100: Freeman (MGH cohort)<sup>37</sup>, Van Allen<sup>38</sup>, Kim<sup>39</sup>, Riaz<sup>6</sup>, Gide<sup>40</sup> and Rose<sup>41</sup>); and small (six cohorts, n < 30: Choueiri<sup>42</sup>, Miao<sup>43</sup>, Snyder<sup>44</sup>, Zhao<sup>45</sup>, Ravi-2 (SU2C-MARK LUSC cohort)<sup>35</sup> and Hugo<sup>46</sup>) (Extended Data Table 1 and Supplementary Table 1). All RNA-seq data originate from pretreatment samples, with variability in biopsy sites, sequencing platforms and analytical pipelines. b–d, Leave-one-cohort-out evaluation. Models are trained on 15 cohorts and tested on the held-out cohort. This process is repeated across all cohorts for 22 methods (Supplementary Table 2) and COMPASSʼs four finetuning modes. Performance is aggregated by cohort size groups (large/medium/ small) to improve statistical power. Panel c presents accuracy (%); panel d shows AUPRC. For COMPASSʼs fine-tuning modes, experiments are repeated three times with different random seeds. Bars show the mean performance; error bars represent the 95% confidence interval across three repeats. The numerical results are provided in Supplementary Table 3. e–h, Cohort-to-cohort transfer evaluation. Models initially trained on one cohort are tested on the

COMPASS is fine-tuned on clinical cohorts to predict immunotherapy response (Methods), using the concept representation of a patient as input and producing a response probability, with parameter-efficient updates depending on cohort size (Fig. 1d,e): full fine-tuning for large cohorts, partial updates for medium cohorts and adaptor-only training for small cohorts; when outcomes are unavailable, COMPASS supports zero-shot prediction via patient retrieval from the concept space (Supplementary Fig. 1).

## COMPASS achieves state-of-the-art performance across 16 immunotherapy cohorts

We consider pretreatment bulk RNA-seq and clinical outcomes for 1,133 patients from 16 clinical cohorts (Fig. 2a, Extended Data Table 1 and Supplementary Table 1). These cohorts span seven cancer types and multiple ICI regimens (anti-PD-1/PD-L1, anti-CTLA-4 and combinations), with cohort sizes ranging from 16 to 298 patients. Patients are classified as responders (n = 346, 30.5%; complete or partial remission) or non-responders (n = 787, 69.5%; progressive or stable disease) (Methods). This dataset captures heterogeneity across indications, treatments, platforms and study designs.

To benchmark predictive performance, we compared COMPASS against 22 widely used ICI response prediction methods, spanning single-gene predictors, immune signature scoring approaches and network/machine learning models (Supplementary Table 2). We used a leave-one-cohort-out evaluation strategy to assess generalizability in clinically relevant scenarios (Fig. 2b). Models were trained on all but one cohort and evaluated on the held-out cohort. We evaluated

**Fig. 3 | Evaluation of model generalization across biological contexts.** To assess the generalizability of the COMPASS-PFT model relative to best-performing methods (Teff, NetBio and PGM), we evaluate the models under biologically meaningful data splits stratified by indication, drug or ICI target. In the figure, $N _ { \mathrm { t r a i n } }$ denotes the number of training samples, and $N _ { \mathrm { t e s t } }$ represents the number of test samples, with the percentage of responders in each set annotated. The models are trained on cohorts excluding a specific category and tested on the excluded cohort. The upper bar plots show mean accuracy (%) with error bars representing 95% confidence intervals. The lower line plots show mean precisionrecall curves with shaded bands representing ±1 s.d. across three independent runs using different random seeds. a, Cross-disease generalization. Models are trained on ICI cohorts excluding one specific indication and then tested on the excluded indication. For example, the STAD cohorts are excluded during training and used for testing. The results show accuracy and precision-recall curves for urothelial carcinoma, SKCM, KIRC, LUAD and STAD (Supplementary Table 4).

remaining 15 cohorts to evaluate generalization across different populations, indications and treatment regimens. A cohort-to-cohort transfer is considered successful when accuracy is greater than the baseline accuracy for the heldout target cohort (Methods). The overall success rate across 240 pairwise transfers (16 × 15) serves as an indicator of model robustness (f). Panels g and h show average accuracy and AUPRC, respectively, aggregated across the 240 independent pairwise transfers. Bars show the mean performance; error bars represent the 95% confidence interval. PD-1/PD-L1/CTLA-4, immune checkpoint drug target markers; NetBio<sup>47</sup>, Network-Based ICI Treatment Biomarkers; PGM<sup>37</sup>, Paired Gene Markers; GeneBio<sup>47</sup>, combination of PD-1, PD-L1 and CTLA-4; CIS<sup>48</sup>, Cytotoxic Immune Signature; Teff<sup>49</sup>, T-effector-IFNγ Signature; NRS<sup>50</sup>, Neoadjuvant Response Signature; IFNG<sup>9</sup>, IFNγ Signature Score; CTL<sup>7</sup>, Cytotoxic T Lymphocyte Markers; TAM<sup>7,51</sup>, Tumor-Associated Macrophages; Texh<sup>7</sup>, T Cell Exhaustion; CKS<sup>52</sup>, Chemokine Signature Score; CAF<sup>53</sup>, Cancer-Associated Fibroblast Signature Score; IS<sup>54</sup>,Roh Immune Score; ICA<sup>55</sup>, Immune Cytolytic Activity Score; CD8 (ref. 47), CD8 Signature Score (CD8A + CD8B); MIAS<sup>10</sup>, MHC I Association Immune Score; GEP<sup>10,11</sup>, T Cell-Inflamed Gene Expression Profile Score; IMPRES<sup>8</sup>, Immuno-Predictive Score; TIDE<sup>7</sup>, Tumor Immune Dysfunction and Exclusion Score. CR, complete response; PD, progressive disease; PR, partial response; SD, stable disease; NA, not available.

performance using accuracy, AUPRC, area under the receiver operating characteristic (ROC) curve and Matthews correlation coefficient (MCC) (Methods).

COMPASS substantially improved upon ICI response pre-diction methods across all cohort sizes and metrics (Fig. 2c,d, Supplementary Fig. 2 and Supplementary Table 3). Partial fine-tuning (COMPASS-PFT) and linear probing (COMPASS-LFT) consistently delivered the highest overall predictive performance. Compared to the second-best-performing models, COMPASS-PFT and COMPASS-LFT improved accuracy by an average of 8.5%, AUPRC by 15.7% and MCC by 12.3%, demonstrating their superior capability for response prediction. Performance remained robust across large, medium and small cohorts, with COMPASS-PFT and COMPASS-LFT showing consistently strong results across settings (Fig. 2c,d).

Among the fine-tuning strategies evaluated, COMPASS-PFT and COMPASS-LFT provided the best balance between model adaptability and stability. By contrast, full fine-tuning (COMPASS-FFT), which updates all model parameters during training, performed worse when large cohorts were held out during leave-one-cohort-out evaluation, likely due to overfitting.

## COMPASS generalizes within and across immunotherapy cohorts

We next assessed how accurately COMPASS predicts immunotherapy responses when training data are limited to a single cohort. We used two benchmarking strategies: intra-cohort leave-one-patient-out validation and cohort-to-cohort transfer across studies.

b, Cross-therapy generalization. Models are trained on cohorts excluding those treated with a specific drug and then tested on the excluded therapy. For instance, the pembrolizumab treatment cohorts are excluded during training and used for testing. The results include accuracy and precision-recall curves for atezolizumab, pembrolizumab, nivolumab, ipilimumab and a combination of ipilimumab and pembrolizumab (Supplementary Table 5). c, Cross-target generalization. Models are trained on data from patients treated with all immune checkpoint inhibitors except one, and then tested on the patients who received that left-out treatment. This is repeated for each checkpoint target in turn. For example, the CTLA-4 treatment cohort is excluded during training and used for testing. The results cover accuracy and precision-recall curves for PD-L1, PD-1, CTLA-4 and a combination of PD-1 and CTLA-4 (Supplementary Table 6). Indication, therapy, treatment target, sequencer and biopsy site icons created in BioRender; Shen, W. [https://biorender.com/3heg574](http://biorender.com/3heg574) (2026). Ipi., ipilimumab; Pembro., pembrolizumab.

![](images/page_5_chart_2.jpg)

a

![](images/page_6_image_3.jpg)

b

![](images/page_6_image_5.jpg)

![](images/page_6_chart_6.jpg)

![](images/page_6_chart_7.jpg)

c

![](images/page_6_image_9.jpg)

![](images/page_6_chart_10.jpg)

![](images/page_6_chart_11.jpg)

d

![](images/page_6_image_13.jpg)

![](images/page_6_chart_14.jpg)

Fig. 4 | Development and evaluation of drug-specific models using single-stage and multi-stage fine-tuning strategies. a, Fine-tuning strategies based on the pretrained COMPASS model. Drug-specific models are developed using three strategies: SSFT1, which fine-tunes directly on the drug-specific cohort; SSFT2, which fine-tunes on general ICI-treated cohorts; and MSFT, which sequentially fine-tunes on both (that is, general and then drug-specific cohorts). PGM and reference models are trained using only the drug-specific cohorts. Patient cohorts are mutually exclusive between SSFT1 and SSFT2 stages. b–d, Model performance across three drug settings. Drug-specific models were developed and evaluated for atezolizumab (anti-PD-L1) (b), pembrolizumab (anti-PD-1) (c) and nivolumab (anti-PD-1) (d). Each subplot summarizes training and test cohort

In intra-cohort validation, COMPASS achieved the best average performance across cohorts (Supplementary Figs. 3–6), although performance varied by setting, and existing methods outperformed COMPASS in some cohorts and precision-recall comparisons. COMPASS-PFT, COMPASS-LFT and COMPASS-FFT achieved the highest accuracy on medium and large cohorts. For small cohorts (fewer than

![](images/page_6_chart_17.jpg)

composition, including sample sizes $( N _ { \mathrm { t r a i n } }$ and $N _ { \mathrm { t e s t } } )$ and responder proportions (Supplementary Table 7). Training schemes differ by fine-tuning strategy: SSFT1 uses only drug-specific cohorts (for example, BLCA for atezolizumab); SSFT2 uses broader ICI cohorts, excluding treatments that target the same checkpoint pathway; MSFT combines both. All models are evaluated on held-out cancer types. Bar plots show mean accuracy with error bars representing 95% confidence intervals across three repeats using different random seeds. Precision-recall curves show mean values with shaded bands representing ±1 s.d. across three repeats using different random seeds. MSFT outperforms SSFT1, SSFT2, PGM and reference models. Complete results are in Supplementary Table 8. Patient and drug icons created in BioRender; Shen, W. [https://biorender.com/3heg574](http://biorender.com/3heg574) (2026).

![](images/page_7_chart_2.jpg)

![](images/page_7_chart_3.jpg)

e

![](images/page_7_image_5.jpg)

Fig. 5 | Survival prediction and tumor-immune profiling in atezolizumabtreated urothelial carcinoma. COMPASS evaluation of atezolizumab-treated patients with urothelial carcinoma (IMvigor210 cohort), with partial fine-tuning on external ICI-treated cohorts to prevent data leakage. a−d, Kaplan−Meier survival analysis. Overall survival stratified by COMPASS-predicted response probability (P  ≥ 0.5 versus $P_{R}<0.5)(a)$ , TMB (TMB-high (≥10 mut/Mb) versus TMB-low) (b), PD-L1 immune cell score (IC2+ versus IC0/1) (c) and immune phenotype (inflamed versus excluded/desert) (d). Analysis is restricted to patients with available TMB data (n = 234). Shaded bands represent 95% confidence intervals of the Kaplan−Meier survival estimates. COMPASS-predicted responders showed superior survival benefit (HR = 4.37, 95% CI: $2.29-8.32,P=1.0\times10^{-}$ <sup>6</sup>) compared to conventional biomarkers. e, Immune phenotype-specific concept profiles. Radar plot displays average scores of 16 key COMPASS-derived TIME concepts across immune phenotypes: inflamed

30 patients), the no-fine-tuning variant (COMPASS-NFT) performed best (Supplementary Fig. 3b). This likely reflects limited data, where additional fine-tuning can overfit and COMPASS-NFT leverages the pre-trained concept space. Among previously published approaches, Net-Bio performed best on medium and large cohorts. For small cohorts, PGM, Texh and TIDE demonstrated better accuracy.

In the cohort-to-cohort transfer analyses, models trained on one cohort were used to predict responses in a different cohort, resulting in 240 pairwise transfer evaluations (16 cohorts × 15 possible transfers per cohort; Fig. 2e,f and Supplementary Figs. 7 and 8). We defined successful transfer as achieving a prediction accuracy greater than the reference accuracy for the target cohort (Methods). COMPASS-LFT performed best, with successful model transfer in 163 of 240 cases, followed closely by COMPASS-PFT with 155 successful model transfers. These results substantially exceeded the top-performing previously published methods, including PGM (130/240), Teff (118/240) and Net-Bio (117/240), with aggregated prediction accuracy and AUPRC shown in Fig. 2g,h. The strong performance of COMPASS-LFT, which updates only the final classification layer, suggests improved robustness under limited training data.

f

![](images/page_7_chart_10.jpg)

![](images/page_7_chart_11.jpg)

![](images/page_7_image_12.jpg)

(red, $n   =   6 2 )$ , excluded (orange, $n   =   1 1 3 )$ and desert (beige, $n = 6 9 ) .$ Concepts are grouped by functional category (Methods): proinflammatory (dark blue), TMB-associated (blue), immune exclusion (peach) and immune deficiency (yellow). Inflamed tumors show elevated proinflammatory and TMB-associated concept scores, whereas excluded/desert phenotypes exhibit immunosuppressive features. f, Concept score patterns across immune phenotype and response subgroups. Heatmap shows average scores of the top 16 COMPASS-derived TIME concepts across four patient subgroups: inflamed responders, non-inflamed responders, inflamed non-responders and non-inflamed non-responders. Patients are clustered within each subgroup by concept score similarity (Extended Data Fig. 5), revealing distinct TIME concept profiles. The top row indicates mean COMPASS-predicted P<sub>R</sub> per cluster, demonstrating the relationship between concept activation patterns and clinical outcomes. CI, confidence interval; HR, hazard ratio; NK, natural killer.

## COMPASS predicts treatment response across cancer types, treatments and drug targets

To be clinically useful, predictive models must generalize beyond individual studies across cancer types, treatment regimens and immune checkpoint targets despite biological and technical heterogeneity<sup>19,20</sup>. We evaluated model generalizability along these clinically important axes by stratifying patients by cancer type, therapy and immune checkpoint targets (Fig. 3 and Supplementary Fig. 9).

We compared COMPASS-PFT against top-performing methods (PGM, NetBio and Teff) and found consistently higher accuracy and precision-recall performance across settings. In cross-indication pre-diction (Fig. 3a), a task critical for indication selection in clinical drug development, COMPASS-PFT identified responders in cancer types excluded from training. For example, when lung adenocarcinoma (LUAD) was excluded from training, COMPASS-PFT achieved 76.5% accuracy on the held-out cohort (Supplementary Table 4). These results demonstrate that COMPASS can distinguish generalizable features of antitumor immunity from indication-specific transcriptional variation.

In cross-therapy and cross-target evaluations (Fig. 3b,c), COMPASS-PFT generalized across regimens and checkpoint targets (70.8% accuracy for anti-CTLA-4 when trained on PD-1/PD-L1 cohorts; Supplementary Table 5), indicating shared immune mechanisms. The cancer type token ablation studies on cross-indication and cross-target generalization show that the performance is not driven by type-specific prevalence of response (Supplementary Fig. 10). Another clinically relevant problem is predicting responses to combination therapies (ipilimumab plus pembrolizumab) using models trained on non-combination cohorts. Here, COMPASS-PFT achieved 85.3% accuracy when trained only on monotherapy cohorts (Fig. 3b and Supplementary Fig. 11).

We also tested generalizability across technical factors, including sequencing platforms and biopsy sites (Supplementary Fig. 12). COMPASS-PFT remained robust, whereas signature-based models were sensitive to platform and site differences.

## Multi-stage fine-tuning improves prediction for new therapies and cancer types

In clinical development, early-stage trials provide limited target-specific data, making indication selection and patient enrichment challenging. COMPASS uses a multi-stage fine-tuning (MSFT) strategy to build robust, treatment-specific models from small clinical cohorts (Fig. 4a). MSFT sequentially pretrains on large transcriptomic data, then fine-tunes on pan-cancer ICI cohorts and, finally, refines on the target drug or combination, transferring shared immune-response features to therapy-specific settings.

We evaluated MSFT by developing drug-specific models for three ICIs: atezolizumab (anti-PD-L1), pembrolizumab and nivolumab (both anti-PD-1 therapies) (Methods). Models were pretrained, fine-tuned on ICI cohorts excluding the target drug/class and refined on a single target-drug cohort and then tested on held-out cohorts treated with the same drug (Supplementary Table 7).

MSFT outperformed single-stage fine-tuning strategies and existing drug-specific models (Fig. 4b–d). In predicting atezolizumab response in kidney renal clear cell carcinoma (KIRC, n = 89), MSFT achieved 73.7% accuracy compared to 70.3% for single-stage fine-tuning on the drug-specific cohort alone (single-stage fine-tuning 1 (SSFT1)) and 60.7% when fine-tuning models using only pan-cancer data (single-stage fine-tuning 2 (SSFT2)).

We also applied MSFT to disease-specific prediction tasks (Methods). For LUAD, we predicted pembrolizumab responses (n = 33) (Supplementary Fig. 13). MSFT reached 91% accuracy. By contrast, SSFT1 trained only on the LUAD cohort achieved 67% accuracy. Thus, MSFT improves prediction in small treatment-specific or disease-specific settings.

## COMPASS predicts survival and reveals resistance mechanisms beyond immune phenotypes

We characterized the 44 interpretable TIME concepts learned by COMPASS, including cross-cohort stability, associations with response and comparisons to fixed gene set scoring approaches (Supplementary Figs. 14–19 and Extended Data Figs. 1–3). We next evaluated the clinical relevance of these concepts by applying COM-PASS to IMvigor210, a held-out phase 2 trial of atezolizumab (anti-PD-L1) in metastatic urothelial carcinoma<sup>21,22</sup>, to assess whether it predicts long-term outcomes and reveals resistance mechanisms. To prevent data leakage, we used a COMPASS-PFT model fine-tuned on all other ICI-treated cohorts, excluding IMvigor210.

Patients classified by COMPASS as responders had improved overall survival compared to non-responders (Fig. 5a). Response probabilities outperformed concept-based risk scores in stratifying outcomes (Methods and Supplementary Fig. 20).

Among n = 298 patients, those with response probability $( P _ { R } ) \geq 0 . 5$ showed a 1-year overall survival rate of 86% compared to 40% for those with $P _ { R }   <   0 . 5 ,$ yielding a hazard ratio of 4.7 (log-rank $P = 1.7 \times 10^{-7};$ Supplementary Fig. 20b). Comparisons with TMB and PD-L1 immune-cell (IC) score were restricted to patients with available TMB data (n = 234; hazard ratio = 4.37, 95% confidence interval: 2.29−8.32) (Fig. 5a). COMPASS outperformed TMB (hazard ratio = 1.67, P = 0.0038), PD-L1 IC2+ scoring (≥5% of tumor-infiltrating PD-L1+ immune cells; hazard ratio = 1.75, P = 0.0018) and IHC-based immune phenotype (hazard ratio = 1.85, P = 0.0042) (Fig. 5b– $\mathrm { { - d } ) ^ { 2 3 } }$ . Calibration analysis showed good agreement between COMPASS-predicted probabilities and observed response rates (Brier score = 0.212 versus 0.241 for TMB); decision-curve analysis further demonstrated positive net benefit across clinically relevant threshold probabilities, similar to TMB and exceeding PD-L1 IC (Supplementary Fig. 35).

To explore immunological features that inform COMPASS predictions, we analyzed TIME concept scores across immune phenotypes defined by CD8+ T cell infiltration patterns (inflamed, excluded and desert)<sup>23</sup> (Methods). Inflamed tumors showed high activation of proinflammatory concepts, including Cytotoxic T Cell, IFNγ Pathway, Immune Checkpoint and Macrophage as well as elevated Genome Integrity and Cell Proliferation (Fig. 5e and Extended Data Fig. 4). These concept scores positively correlated with the expression of genes underlying the learned concepts. Desert tumors lacked activation of proinflammatory concepts (Cytotoxic T Cell) and exhibited elevated scores for dysfunctional or deficient immune components, including NK Cell, Innate Lymphoid Cell, B Cell General and Plasma Cell (Fig. 5e). These concept scores were negatively correlated with the expression of underlying genes, reflecting reduced infiltration or impaired functionality of the corresponding immune cells (Supplementary Figs. 21–23). Immune-excluded tumors displayed intermediate features, with lower activation of inflammatory programs than inflamed tumors and weaker immunodeficiency signals than desert tumors (Fig. 5e). These tumors showed activated TGFβ Pathway and Endothelial concepts, consistent with immunosuppressive stromal remodeling and vascular exclusion.

We also examine how COMPASS resolves the heterogeneity of ICI responses within and between immune phenotypes. Patients were stratified into four groups based on their response and phenotype: inflamed responders and non-inflamed non-responders (groups showing the expected clinical outcome based on conventional immune phenotype) and non-inflamed responders and inflamed non-responders (groups showing an unexpected clinical outcome based on immune phenotype classifications). We cluster concept profiles for correctly predicted cases (Fig. 5f, Extended Data Fig. 5 and Methods).

Inflamed responders formed two major clusters, both characterized by a strong activation of proinflammatory concepts (Cytotoxic T Cell and IFNγ Pathway) and absence of immunosuppression or immunodeficiency signals. These clusters differed in TMB-associated concept activity, particularly Genome Integrity and Cell Proliferation (Extended Data Fig. 4b), with one cluster showing strong activation of these concepts and the other lacking it. Non-inflamed responders clustered into two groups, exhibiting intermediate proinflammatory activation but lacking immunosuppression signals, which distinguished them from non-responders. These patients comprised predominantly immune-excluded tumors, phenotypes generally associated with a lack of response to ICI, exemplifying how RNA-seq provides information on functional immune states beyond traditional IHC classification.

More heterogeneity in grouping was observed among non-responders. Inflamed non-responders are of particular interest, because, according to conventional immune phenotypes, they would be predicted to be responders, yet COMPASS correctly identified these patients as non-responders. These patients displayed variable proinflammatory levels but were unified by the presence of distinct resistance mechanisms. A first cluster showed strong activation of the Endothelial concept, reflecting angiogenesis and vascular remodeling processes that create a physical barrier to T cell infiltration, impairing immune cell trafficking. A second cluster exhibited high TGFβ Pathway concept activation; TGFβ signaling promotes stromal remodeling and fibrosis via cancer-associated fibroblast activation, excluding T cells from the tumor microenvironment<sup>23,24</sup>. The remaining three clusters were characterized by $\mathtt { C D 4 ^ { + } T }$ cell immunosuppression and B cell deficiency. These clusters exhibited T helper $1 7 ( \mathrm { T _ { H } } 1 7 )$ -like CD4 programs with concurrent TGFβ signaling, consistent with a suppressive $\mathbf { T } _ { \mathrm { H } } \mathbf { I } 7$ phenotype<sup>25</sup> (Supplementary Fig. 22). The deficiency of B cells, a cell type associated with the presence of tertiary lymphoid structures and survival benefit to ICI<sup>26</sup>, further suggests a loss or dampening of adaptive immune responses critical for antitumor immunity. Non-inflamed non-responders also exhibited heterogeneity, forming four distinct clusters. The largest cluster comprised patients without proinflammatory activation. Two clusters showed minimal proinflammatory signals with strong TGFβ activation, whereas another cluster exhibited strong Endothelial concept-driven immune exclusion. These results show that COMPASS stratifies patients by survival outcomes and suggests resistance mechanisms between and within immune phenotypes.

Patient SAM203dcf14f927: immune-inflamed respondera

![](images/page_9_image_3.jpg)

Patient SAM14938611a2d3: immune-desert responderb

![](images/page_9_image_5.jpg)

Patient SAMe7e4f7c076a7: immune-inflamed non-responderc

![](images/page_9_image_7.jpg)

Fig. 6 | Personalized response maps explain ICI outcome predictions for individual patients. The maps trace how COMPASS connects input gene expression profiles to immunotherapy predictions through its interpretable concept hierarchy. Four representative patients from the immune-response clusters summarized in Fig. 5f and detailed in Extended Data Fig. 5 are shown (a−d, additional examples in Supplementary Figs. 24–27). Each map displays z-score normalized gene expression levels (TPM), z-score normalized gene and concept scores, predicted probabilities (response (P<sub>R</sub>) and non-response $( P _ { N R } ) )$

Patient SAM5cc2d9036053: immune-desert non-responderd

![](images/page_9_image_10.jpg)

and model attention weights. For clarity, only the top 16 high-level concepts and the dominant contributing gene of each granular concept are shown (zoomed views in Extended Data Fig. 6). An interactive tool for exploring personalized response maps is available at the COMPASS website. Inflamed responder— patient SAM203dcf14f927 (cluster $A_{3},P_{R}=1.0$ (a); desert responder—patient SAM14938611a2d3 (cluster B<sub>2</sub>, $P _ { R } = 0 . 8$ (b); inflamed non-responder—patient SAMe7e4f7c076a7 (cluster $C_{5},P_{R}=0.22$ (c); desert non-responder—patient SAM5cc2d9036053 (cluster D<sub>2</sub> $P_{R}=0.0)(\mathbf{d}).\mathrm{NK},$ natural killer.

## COMPASS generates personalized response maps to explain individual patient predictions

We developed personalized response maps that trace how COMPASS links patient-specific gene expression to predicted outcomes through its concept bottleneck across five levels: gene expression, encoder representations, granular immune concepts, aggregated TIME concepts and the final response probability. Personalized response maps trace how individual gene activations in the personalized transcriptome propagate through biological pathways to immunological concepts, where they are integrated and transformed to produce the final pre-diction. We generated personalized response maps for representative patients from each immune-response cluster in Fig. 5f. Four illustrative examples are shown in Fig. 6, with additional cases provided in Supplementary Figs. 24–27.

The response maps reveal how diverse immune profiles influence predicted outcomes. An inflamed responder shows broad IFNγ and cytotoxic activation with minimal immunosuppression (Fig. 6a; $P _ { R }   =   1 . 0 )$ , whereas an immune-desert responder shows strong Genome Integrity and moderate IFNγ concept activations, consistent with a TMB-associated mechanism (Fig. 6b; $P _ { R } = 0 . 8 0 )$ . By contrast, an inflamed non-responder shows co-activation of TGFβ signaling and B cell deficiency (Fig. 6c; $P _ { R } = 0 . 2 2$ , and a desert non-responder shows dominant immunodeficiency features (Fig. 6d; $P _ { R }   =   0 )$ . Activation response maps link genes to concept activations, providing mechanistic context for predictions and supporting hypothesis generation.

## Discussion

ICIs have improved outcomes across multiple cancer types, but response rates remain low, and biomarkers such as TMB and PD-L1 IHC often fail to stratify patients accurately. Here we present COM-PASS, a concept bottleneck model that predicts immunotherapy response from transcriptomic data and provides mechanistic insight into response variability. COMPASS enables accurate prediction with concept-level interpretation to highlight resistance mechanisms and support trial-oriented hypothesis generation.

COMPASS complements emerging prognostic models that leverage real-world data<sup>27</sup>, clinico-genomic profiles<sup>20,28</sup>, imaging<sup>29</sup> and routine blood tests<sup>30</sup> by providing mechanistically interpretable transcriptomic features. Unlike population-level risk predictors that rely primarily on systemic host factors (for example, neutrophilto-lymphocyte ratio and albumin), COMPASS encodes tumor transcriptomes into 44 immune concepts that capture tumor-immune biology linked to response and resistance. Recent transformer-based models<sup>31</sup> integrate clinical and genomic features, including standard gene signature scores. These models can incorporate COMPASS concept scores; in a Clinical Transformer predictor, COMPASS concepts improved survival prediction (Supplementary Methods, Supplementary Figs. 29–34 and Supplementary Tables 11 and 12), supporting a modular strategy in which transcriptomic encoders augment multimodal predictors. Additional benchmarking against transcriptomic-based machine learning methods (ENLIGHT<sup>13</sup>, EaS-IeR<sup>16</sup> and IRnet<sup>17</sup>) further confirmed the state-of-the-art performance of COMPASS (Supplementary Fig. 28).

Building upon its mechanistic foundation, COMPASS enables key applications in clinical development. Through MSFT, the model can be rapidly tailored to specific indications and drug regimens without losing interpretability. COMPASS stratifies patients by mechanistically distinct features of response, including cytotoxic T cell activity, IFNγ signaling and TGFβ pathway activation. Through personalized response maps that trace the contributions of individual genes and immune concepts to predicted outcomes, COMPASS provides interpretable patient-level maps to support mechanistic interpretation of model predictions. These maps could support biomarker-driven patient enrichment and generate testable hypotheses, and concept trajectories could help track pharmacodynamic changes in clinical trials. However, explanation faithfulness has not been evaluated through concept ablation or input perturbation, and the learned concepts have not been experimentally validated. Accordingly, they should be regarded as hypothesis-generating tools rather than established mechanistic biomarkers.

COMPASS integrates pan-cancer transcriptomic pretraining with a concept bottleneck architecture that encodes immune concepts derived from curated gene signatures. This design improves generalizability across cancers and checkpoint therapies while maintaining interpretability, including in small datasets via parameter-efficient adaptation. By modeling functional immune states, COMPASS resolves heterogeneity that conventional immune phenotypes cannot. It distinguishes responders within both inflamed and non-inflamed tumors and reveals resistance mechanisms in patients who fail treatment despite high immune infiltration. These mechanisms include TGFβ signaling, endothelial exclusion, CD4+ T cell dysfunction and B cell deficiency. The findings extend previous results from the IMvigor210 study<sup>23</sup>, which linked TGFβ activity and tertiary lymphoid structures to immunotherapy outcomes.

Limitations of COMPASS include reliance on bulk RNA-seq, which lacks spatial resolution and may obscure signals from rare immune cell populations. Integrating single-cell or spatial transcriptomic data could improve resolution of cell-specific and spatially restricted immune states<sup>32,33</sup>. Another limitation is the absence of multivariable adjustment for clinical covariates such as age, sex and tumor stage, as these variables were incompletely and heterogeneously annotated across the 16 cohorts, precluding harmonized adjustment. In addition, the lack of non-ICI comparator arms prevented separation of predictive from prognostic effects. We, therefore, caution that COMPASS predictions may reflect a mixture of both signals. Addressing these limitations will require harmonized cohorts, covariate-adjusted analyses and prospective controlled studies.

Predictions by COMPASS or similar models should never be used alone to deny immunotherapy. Clinical deployment remains challenging and will require assay validation, cross-platform calibration and reproducible inference pipelines. Although promising, COMPASS remains an exploratory tool requiring prospective validation through clinical trials to define its appropriate use in therapeutic decision-making.

COMPASS links tumor transcriptomes to interpretable immune representations and supports biomarker discovery, mechanistic hypothesis generation and patient stratification in immunotherapy trials. Its performance across cancer types and checkpoint inhibitor therapies supports the use of mechanistically interpretable immune modeling in translational research and clinical development.

## Online content

Any methods, additional references, Nature Portfolio reporting summaries, source data, extended data, supplementary information, acknowledgements, peer review information; details of author contributions and competing interests; and statements of data and code availability are available at [https://doi.org/10.1038/s41591-026-04502-7](https://doi.org/10.1038/s41591-026-04502-7).

## References

Gong, J., Chehrazi-Raffle, A., Reddi, S. & Salgia, R. Development of PD-1 and PD-L1 inhibitors as a form of cancer immunotherapy: a comprehensive review of registration trials and future considerations. J. Immunother. Cancer 6, 8 (2018).

2. Havel, J. J., Chowell, D. & Chan, T. A. The evolving landscape of biomarkers for checkpoint inhibitor immunotherapy. Nat. Rev. Cancer 19, 133–150 (2019).

3. Wang, M. M., Coupland, S. E., Aittokallio, T. & Figueiredo, C. R. Resistance to immune checkpoint therapies by tumour-induced T-cell desertification and exclusion: key mechanisms, prognostication and new therapeutic opportunities. Br. J. Cancer 129, 1212–1224 (2023).

4. Binnewies, M. et al. Understanding the tumor immune microenvironment (TIME) for effective therapy. Nat. Med. 24, 541–550 (2018).

5. Topalian, S. L., Taube, J. M., Anders, R. A. & Pardoll, D. M. Mechanism-driven biomarkers to guide immune checkpoint blockade in cancer therapy. Nat. Rev. Cancer 16, 275–287 (2016).

6. Riaz, N. et al. Tumor and microenvironment evolution during immunotherapy with nivolumab. Cell 171, 934–949 (2017).

7. Jiang, P. et al. Signatures of T cell dysfunction and exclusion predict cancer immunotherapy response. Nat. Med. 24, 1550–1558 (2018).

8. Auslander, N. et al. Robust prediction of response to immune checkpoint blockade therapy in metastatic melanoma. Nat. Med. 24, 1545–1549 (2018).

9. Ayers, M. et al. IFN-γ–related mRNA profile predicts clinical response to PD-1 blockade. J. Clin. Invest. 127, 2930–2940 (2017).

10. Wu, C.-C., Wang, Y. A., Livingston, J. A., Zhang, J. & Futreal, P. A. Prediction of biomarkers and therapeutic combinations for anti-PD-1 immunotherapy using the global gene network association. Nat. Commun. 13, 42 (2022).

11. Cristescu, R. et al. Pan-tumor genomic biomarkers for PD-1 checkpoint blockade–based immunotherapy. Science 362, eaar3593 (2018).

12. Hsiehchen, D. et al. Mutation burden and anti-PD-1 outcomes are not universally associated with immune cell infiltration or lymphoid activation. Cancer Cell 42, 1985–1987 (2024).

13. Dinstag, G. et al. Clinically oriented prediction of patient response to targeted and immunotherapies from the tumor transcriptome. Med 4, 15–30 (2023).

14. Hoang, D.-T. et al. A deep-learning framework to predict cancer treatment response from histopathology images through imputed transcriptomics. Nat. Cancer 5, 1305–1317 (2024).

15. Arnon, J. et al. Predictive value of ENLIGHT-DP in patients with metastatic lung adenocarcinoma treated with immune checkpoint inhibitors and platinum chemotherapy directly from histopathology slides using inferred transcriptomics. J. Immunother. Cancer 13, e010132 (2025).

16. Lapuente-Santana, Ó, van Genderen, M., Hilbers, P. A., Finotello, F. & Eduati, F. Interpretable systems biomarkers predict response to immune-checkpoint inhibitors. Patterns 2, 100293 (2021).

17. Jiang, Y. et al. IRnet: immunotherapy response prediction using pathway knowledge-informed graph neural network. J. Adv. Res. 72, 319–331 (2025).

18. Koh, P. W. et al. Concept bottleneck models. In Proc. of the 37th International Conference on Machine Learning 5338–5348 (PMLR, 2020); [https://proceedings.mlr.press/v119/koh20a.html](https://proceedings.mlr.press/v119/koh20a.html)

19. Bergstrom, E. N. & Alexandrov, L. B. Enhanced precision in immunotherapy. Nat. Cancer 5, 1136–1138 (2024).

20. Chowell, D. et al. Improved prediction of immune checkpoint blockade efficacy across multiple cancer types. Nat. Biotechnol. 40, 499–506 (2022).

21. Rosenberg, J. E. et al. Atezolizumab in patients with locally advanced and metastatic urothelial carcinoma who have progressed following treatment with platinum-based chemotherapy: a single-arm, multicentre, phase 2 trial. Lancet 387, 1909–1920 (2016).

22. Balar, A. V. et al. Atezolizumab as first-line treatment in cisplatin-ineligible patients with locally advanced and metastatic urothelial carcinoma: a single-arm, multicentre, phase 2 trial. Lancet 389, 67–76 (2017).

23. Mariathasan, S. et al. TGFβ attenuates tumour response to PD-L1 blockade by contributing to exclusion of T cells. Nature 554, 544–548 (2018).

24. Roller, A. et al. Tumor-agnostic transcriptome-based classifier identifies spatial infiltration patterns of CD8+ T cells in the tumor microenvironment and predicts clinical outcome in early-phase and late-phase clinical trials. J. Immunother. Cancer 12, e008185 (2024).

25. Montauti, E., Oh, D. Y. & Fong, L. CD4+ T cells in antitumor immunity. Trends Cancer 10, 969−985 (2024).

26. Vanhersecke, L. et al. Mature tertiary lymphoid structures predict immune checkpoint inhibitor efficacy in solid tumors independently of PD-L1 expression. Nat. Cancer 2, 794–802 (2021).

27. Becker, T. et al. An enhanced prognostic score for overall survival of patients with cancer derived from a large real-world cohort. Ann. Oncol. 31, 1561–1568 (2020).

28. Chang, T.-G. et al. LORIS robustly predicts patient outcomes with immune checkpoint blockade therapy using common clinical, pathologic and genomic features. Nat. Cancer 5, 1158–1175 (2024).

29. Vanguri, R. S. et al. Multimodal integration of radiology, pathology and genomics for prediction of response to PD-(L) 1 blockade in patients with non-small cell lung cancer. Nat. Cancer 3, 1151–1164 (2022).

30. Yoo, S.-K. et al. Prediction of checkpoint inhibitor immunotherapy efficacy for cancer using routine blood tests and clinical data. Nat. Med. 31, 869–880 (2025).

31. Arango-Argoty, G. et al. Pretrained transformers applied to clinical studies improve predictions of treatment efficacy and associated biomarkers. Nat. Commun. 16, 2101 (2025).

32. Theodoris, C. V. et al. Transfer learning enables predictions in network biology. Nature 618, 616–624 (2023).

33. Li, M. M. et al. Contextual AI models for single-cell protein biology. Nat. Methods 21, 1546–1557 (2024).

34. McDermott, D. F. et al. Clinical activity and molecular correlates of response to atezolizumab alone or in combination with bevacizumab versus sunitinib in renal cell carcinoma. Nat. Med. 24, 749–757 (2018).

35. Ravi, A. et al. Genomic and transcriptomic analysis of checkpoint blockade response in advanced non-small cell lung cancer. Nat. Genet. 55, 807–819 (2023).

36. Liu, D. et al. Integrative molecular and clinical modeling of clinical outcomes to PD1 blockade in patients with metastatic melanoma. Nat. Med. 25, 1916–1927 (2019).

37. Freeman, S. S. et al. Combined tumor and immune signals from genomes or transcriptomes predict outcomes of checkpoint inhibition in melanoma. Cell Rep. Med. 3, 100500 (2022).

38. Van Allen, E. M. et al. Genomic correlates of response to CTLA-4 blockade in metastatic melanoma. Science 350, 207–211 (2015).

39. Kim, S. T. et al. Comprehensive molecular characterization of clinical responses to PD-1 inhibition in metastatic gastric cancer. Nat. Med. 24, 1449–1458 (2018).

40. Gide, T. N. et al. Distinct immune cell populations define response to anti-PD-1 monotherapy and anti-PD-1/anti-CTLA-4 combined therapy. Cancer Cell 35, 238–255 (2019).

41. Rose, T. L. et al. Fibroblast growth factor receptor 3 alterations and response to immune checkpoint inhibition in metastatic urothelial cancer: a real world experience. Br. J. Cancer 125, 1251–1260 (2021).

42. Choueiri, T. K. et al. Immunomodulatory activity of nivolumab in metastatic renal cell carcinoma. Clin. Cancer Res. 22, 5461–5471 (2016).

43. Miao, D. et al. Genomic correlates of response to immune checkpoint therapies in clear cell renal cell carcinoma. Science 359, 801–806 (2018).

44. Snyder, A. et al. Contribution of systemic and somatic factors to clinical response and resistance to PD-L1 blockade in urothelial cancer: an exploratory multi-omic analysis. PLoS Med. 14, e1002309 (2017).

45. Zhao, J. et al. Immune and genomic correlates of response to anti-PD-1 immunotherapy in glioblastoma. Nat. Med. 25, 462–469 (2019).

46. Hugo, W. et al. Genomic and transcriptomic features of response to anti-PD-1 therapy in metastatic melanoma. Cell 165, 35–44 (2016).

47. Kong, J. et al. Network-based machine learning approach to predict immunotherapy response in cancer patients. Nat. Commun. 13, 3703 (2022).

48. Davoli, T., Uno, H., Wooten, E. C. & Elledge, S. J. Tumor aneuploidy correlates with markers of immune evasion and with reduced response to immunotherapy. Science 355, eaaf8399 (2017).

49. Fehrenbacher, L. et al. Atezolizumab versus docetaxel for patients with previously treated non-small-cell lung cancer (POPLAR): a multicentre, open-label, phase 2 randomised controlled trial. Lancet 387, 1837–1846 (2016).

50. Huang, A. C. et al. A single dose of neoadjuvant PD-1 blockade predicts clinical outcomes in resectable melanoma. Nat. Med. 25, 454–461 (2019).

51. Joyce, J. A. & Fearon, D. T. T cell exclusion, immune privilege, and the tumor microenvironment. Science 348, 74–80 (2015).

52. Messina, J. L. et al. 12-chemokine gene signature identifies lymph node-like structures in melanoma: potential for patient selection for immunotherapy? Sci. Rep. 2, 765 (2012).

53. Nurmik, M., Ullmann, P., Rodriguez, F., Haan, S. & Letellier, E. In search of definitions: cancer-associated fibroblasts and their markers. Int. J. Cancer 146, 895–905 (2020).

54. Roh, W. et al. Integrated molecular analysis of tumor biopsies on sequential CTLA-4 and PD-1 blockade reveals markers of response and resistance. Sci. Transl. Med. 9, eaah3560 (2017).

55. Rooney, M. S., Shukla, S. A., Wu, C. J., Getz, G. & Hacohen, N. Molecular and genetic properties of tumors associated with local immune cytolytic activity. Cell 160, 48–61 (2015).

**Publisher’s note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License, which permits any non-commercial use, sharing, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if you modified the licensed material. You do not have permission under this licence to share adapted material derived from this article or parts of it. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by-nc-nd/4.0/](http://creativecommons.org/licenses/by-nc-nd/4.0/).

© The Author(s) 2026

## Methods

This study is a computational analysis using deidentified datasets. No new patient data were collected, and no ethical approval from an institutional review board or ethics committee was required. This section describes the following: (1) dataset curation and preprocessing, (2) the COMPASS model, (3) self-supervised pretraining of COMPASS, (4) supervised fine-tuning for response prediction, (5) benchmarking COMPASS models against established methods, (6) MSFT for drug-specific and disease-specific models, (7) SHapley Additive exPlanations (SHAP) analysis of important features, (8) overall survival analysis, (9) TIME concept analysis in the IMvigor210 cohort and (10) personalized response maps generation.

## Dataset curation and processing

**TCGA datasets.** Pretraining datasets were acquired from TCGA via the Genomic Data Commons (GDC) portal (version 37; GDC Portal), using TCGAbiolinks for data retrieval. To ensure cross-cohort compatibility with downstream ICI analyses, all RNA-seq data are uniformly processed through our standardized pipeline. Read alignment was performed against the GRCh38/hg38 reference genome using STAR (version 2.7.5c), with gene features annotated according to GENCODE version 36.

Raw counts are normalized by gene effective length and converted to transcripts per million (TPM):

$$
\mathrm{TPM}_{i}=\left(\frac{\mathrm{RPK}_{i}}{\sum_{j=1}^{N}\mathrm{RPK}_{j}}\right)\times10^{6},
$$

where N is the number of genes and

$$
\mathrm { R P K } _ { i } = { \frac { \mathrm { N o r m a l i z e d \; c o u n t \; o f \; g e n e \; } i } { \mathrm { L e n g t h \; o f \; g e n e \; i n \; k b } } } .
$$

This normalization facilitates cross-sample comparability. Initial data included 60,660 genes across 11,274 samples. After excluding normal tissue samples, 10,534 samples remained. Further exclusions were applied for previous treatment samples and non-formalin-fixed paraffin-embedded (FFPE) samples, resulting in 10,305 samples. Finally, aggregation to the patient level using the ‘bcr patient barcode’ key yielded 10,184 unique patient tumor samples. Protein-coding genes are selected (15,672 genes) based on overlap with the gene expression data from the clinical cohorts.

**ICI clinical cohorts.** We curate 16 cohorts (Fig. 2a) spanning seven cancer types, categorized into three groups: large cohorts (>100 patients), medium-sized cohorts (30−100 patients) and small cohorts (<30 patients). Publicly available RNA-seq data underwent uniform processing through the same standardized pipeline that was used to process the TCGA data (see previous section), converting raw sequencing data (FASTQ) to counts and TPM values. For cohorts with available raw data, FASTQ files were reprocessed; otherwise, TPM values were derived from the counts using TCGA-aligned gene lengths. To ensure cross-cohort consistency, all data were mapped to the same reference genome, correcting for potential differences in original genomic builds. To ensure reproducibility, researchers may download raw data using accession IDs in Extended Data Table 1 and reprocess them via our publicly available code ([https://github.com/mims-harvard/COMPASS-web/tree/main/mRNA\_pipeline](https://github.com/mims-harvard/COMPASS-web/tree/main/mRNA_pipeline)),which includes parameters for alignment, quantification and TPM conversion. All steps rely on the GRCh38 reference genome and GEN-CODE version 36 annotations to maintain cross-cohort consistency. Only pretreatment samples are included. Responders are defined as patients achieving partial response or complete response, and non-responders include those with stable disease or progressive disease, per Response Evaluation Criteria in Solid Tumors version 1.1 (RECIST v1.1) best overall response (BOR) criteria as reported in source studies, unless otherwise noted. See Extended Data Table 1 for cohort overview.

Large immunotherapy cohorts. The IMvigor210 cohort (n = 298) includes patients with atezolizumab-treated bladder cancer (BLCA) (68 responders, 230 non-responders)<sup>22</sup>, with data sourced from the IMvigor210CoreBiologies (version 1.0.1) R package and Cancer Research Institute (CRI) iAtlas. The IMmotion150 cohort (n = 165) comprises patients with atezolizumab-treated clear-cell renal cell carcinoma (KIRC) (48 responders, 117 non-responders)<sup>34</sup>. For the cohort from Liu et al. $^ { 3 6 } ( n = 1 0 7 )$ , posttreatment samples are excluded, retaining 41 patients with melanoma (nivolumab/pembrolizumab) classified as responders and 66 classified as non-responders. The Ravi-1 cohort (n = 102) is a subcohort of the SU2C-MARK non-small cell lung cancer (NSCLC) study<sup>35</sup>, focusing on patients with LUAD receiving PD-(L)1 ± CTLA-4 inhibitors.

Medium-sized immunotherapy cohorts. The Rose et al.<sup>41</sup> cohort (n = 89) includes patients with BLCA treated with PD-(L)1 inhibitors (16 responders, 73 non-responders). The Gide et al.<sup>40</sup> cohort (n = 73) comprises patients with melanoma receiving anti-PD-1 ± anti-CTLA-4 (40 responders, 33 non-responders). Additional cohorts include Riaz et al.<sup>6</sup> (n = 51) with nivolumab-treated patients with melanoma (10 responders, 41 non-responders)<sup>6</sup>; Kim et al.<sup>39</sup> (n = 45) with pembrolizumab-treated patients with stomach adenocarcinoma (STAD) (12 responders, 33 non-responders)<sup>39</sup>; Van Allen et al.<sup>38</sup> (n = 39) with ipilimumab-treated patients with melanoma (26 responders (complete response/partial response or stable disease with overall survival >1 year) and 13 non-responders (progressive disease or stable disease with overall survival <1 year))<sup>38</sup>; and Freeman et al.<sup>37</sup> (n = 34) with patients with melanoma from the MGH cohort treated with nivolumab, pembrolizumab, ipilimumab or combination therapies (12 responders, 22 non-responders)<sup>37</sup>.

Small immunotherapy cohorts. The Hugo et al.<sup>46</sup> cohort (n = 26) involves pembrolizumab-treated patients with melanoma (14 responders and 12 non-responders by immune-related RECIST (irRECIST)). The Ravi-2 cohort (n = 25) represents a SU2C-MARK NSCLC substudy<sup>35</sup> of patients with lung squamous cell carcinoma (LUSC) treated with PD-1 or PD-L1 inhibitors (eight responders, 17 non-responders). For the Zhao et al.<sup>45</sup> cohort (n = 25), patients with glioblastoma (GBM) receiving nivolumab or pembrolizumab are classified as responders based on either (1) posttreatment histopathology showing inflammatory response with minimal/no residual tumor cells or (2) radiographic evidence of stable/shrinking tumor volume over 6 months. The Snyder et al.<sup>44</sup> cohort (n = 21) includes atezolizumab-treated patients with BLCA (seven responders, 14 non-responders). For patients with KIRC: the Choueiri et al.<sup>42</sup> cohort (n = 16) contains nivolumab-treated cases (three responders, 13 non-responders), whereas the Miao et al.<sup>43</sup> cohort (n = 17) includes patients receiving PD-(L)1 ± CTLA-4 inhibitors (five responders, 12 non-responders)<sup>43</sup>, both sourced from CRI iAtlas. No new datasets were generated in this study.

## COMPASS model

The COMPASS model comprises three key components. The first component, a transformer-based gene language model (GLM), serves as the ‘encoder’ to generate contextualized representations of individual genes. Next, a hierarchical ‘projector’ transforms these gene-level embeddings into high-level biological concepts, including immune cell types and pathways. The final component, a ‘classifier’, performs immunotherapy response prediction from the concept representations, employing either a multilayer perceptron (MLP) or a non-parametric, similarity-based method for zero-shot prediction.

**GLM encoder.** The GLM adapts natural language modeling techniques to transcriptomic data<sup>32</sup>, where each gene is treated as a token. Unlike natural language where tokens follow a clear sequential structure, gene expression profiles are inherently unordered and represented in tabular format. This difference renders positional encodings, such as fixed sinusoidal encodings used in natural language processing, suboptimal for capturing gene−gene relationships. Drawing inspiration from FT-Transformer<sup>56</sup>, which is designed for tabular data, we introduce a learnable gene-specific positional bias that enables the model to capture contextual interactions between genes in a biologically informed, data-driven manner.

Gene abundance embedding. Let $\mathbf { X } _ { \mathrm { g e n e } } \in \mathbb { R } ^ { B \times L }$ denote the input gene expression matrix, where B is the batch size and L is the number of genes. Each gene is embedded into a d-dimensional latent space using a learnable embedding matrix $\mathbf { W } \in \mathbb { R } ^ { L \times d }$ , initialized from a uniform distribution:

$$
\pmb { W } \sim \mathcal { U } \left( - \frac { 1 } { \sqrt { d } } , \frac { 1 } { \sqrt { d } } \right) .
$$

To generate expression-aware embeddings, we scale each geneʼs embedding vector by its corresponding expression value. Specifically, the embedding for the l-th gene in the b-th sample is given by:

$$
\begin{array} { r } { \mathsf { E } _ { \mathrm { g e n e } } \left[ \boldsymbol { b } , \boldsymbol { l } , : \right] = \mathsf { X } _ { \mathrm { g e n e } } \left[ \boldsymbol { b } , \boldsymbol { l } \right] \cdot \mathbf { W } \left[ \boldsymbol { l } , : \right] , } \end{array}
$$

for $b = 1 , \ldots , B$ and $l   =   1 , \ldots , L$ , resulting in the embedding tensor $\mathbb { E } _ { \mathrm { g e n e } } \in \mathbb { R } ^ { B \times L \times d }$ . This design enables the model to capture both gene identity (via W) and sample-specific abundance (via $\mathbf { x } _ { \mathsf { g e n e } } )$ in the representation.

Learnable positional encoding. To inject gene-specific inductive biases into the model, we introduce a learnable positional encoding matrix $\mathbf { P } \in \mathbb { R } ^ { L \times d }$ , initialized in the same manner:

$$
\mathbf { P } \sim \mathcal { U } \left( - \frac { 1 } { \sqrt { d } } , \frac { 1 } { \sqrt { d } } \right) .
$$

Each gene receives a unique, trainable positional vector $\mathbf { P } [ l , : ] ,$ which acts as a contextual bias. The final input embedding for each gene in each sample is computed by element-wise addition of the positional encoding:

$$
\begin{array} { r } { \mathbb { E } _ { \mathrm { f i n a l } } \left[ \pmb { b } , l , : \right] = \mathbb { E } _ { \mathrm { g e n e } } \left[ \pmb { b } , l , : \right] + \mathbb { P } \left[ l , : \right] , } \end{array}
$$

resulting in $\mathbb { E } _ { \mathrm { f i n a l } } \in \mathbb { R } ^ { B \times L \times d }$ . Unlike fixed encodings, this learnable scheme allows the model to adaptively encode gene-level functional relevance during training, thereby serving as a gene-aware bias that enhances the transformerʼs capacity to model context-specific gene interactions.

Cancer type token embedding. To account for pan-cancer heterogeneity, COMPASS integrates a cancer type token that interacts with gene tokens through attention mechanisms and is separately projected as a concept in the modelʼs hierarchy. To generate the cancer type token embedding, the 33 cancer types are first encoded as integers (0−32). This integer encoding serves as an index for looking up a learnable embedding matrix:

$$
\begin{array} { r } { \mathbf { W } _ { \mathrm { c a n c e r } } \in \mathbb { R } ^ { 3 3 \times d } . } \end{array}
$$

Given a batch of cancer type labels $\mathbf { X } _ { c } \in \mathbb { R } ^ { B } ,$ we perform a lookup to obtain their embeddings:

$$
\mathbf { E } _ { \mathsf { c a n c e r } } = \mathbf { W } _ { \mathsf { c a n c e r } } \left[ \mathbf { X } _ { c } \right] \in \mathbb { R } ^ { B \times d } .
$$

These embeddings are reshaped as $\mathbf { E } _ { \mathrm { c a n c e r } } \in \mathbb { R } ^ { B \times 1 \times d }$ and prepended to the gene embeddings along the sequence axis. This cancer type token interacts with gene tokens via self-attention and is later projected into a dedicated concept node in the concept hierarchy. As a robustness check, we ablated the cancer type concept during fine-tuning and reevaluated leave-one-indication-out and leave-one-target-out generalization; performance decreased moderately but remained substantial (Supplementary Fig. 10).

Transformer encoder for contextual learning. The full input to the transformer encoder is constructed by concatenating the cancer type token and gene embeddings:

$$
\mathbf { H } ^ { ( 0 ) } = \mathsf { C o n c a t } \left( \left[ \mathbf { \mathsf { E } } _ { \mathsf { c a n c e r } } , \mathbf { \mathsf { E } } _ { \mathsf { f i n a l } } \right] \right) \in \mathbb { R } ^ { B \times ( L + 1 ) \times d } .
$$

This tensor passes through a multilayer transformer encoder composed of stacked self-attention and feedforward layers:

$$
\begin{array} { r } { \mathbf { H } = \mathsf { T r a n s f o r m e r E n c o d e r } \left( \mathbf { H } ^ { ( 0 ) } \right) . } \end{array}
$$

Within each layer, the self-attention mechanism enables each token to dynamically attend to all others, including gene−gene-type and gene−cancer-type interactions. The attention weights are computed via:

$$
A \left( \mathbf { H } _ { i } , \mathbf { H } _ { j } \right) = \operatorname { S o f t m a x } \left( \frac { Q \left( \mathbf { H } _ { i } \right) K \left( \mathbf { H } _ { j } \right) ^ { \top } } { \sqrt { d _ { k } } } \right) .
$$

Given the large number of genes typically used in the model, full attention becomes computationally expensive. We use the Performer architecture<sup>57</sup>, which replaces standard attention with a linear approximation while preserving expressiveness. The architecture supports flash attention as an optional alternative to further reduce memory overhead and runtime.

The output tensor H ∈ $\mathbb { R } ^ { B \times ( L + 1 ) \times d }$ encodes the contextualized representations of both the gene expression profile and cancer type context. Rather than directly using these latent features for prediction, we project them into an explicit, biology-grounded concept bottleneck via a hierarchical projector. The resulting interpretable concept representation serves as the exclusive input to the downstream response classifier.

**Concept-based hierarchical projector.** COMPASS follows the concept bottleneck paradigm, in which inputs pass through a layer of human-interpretable concepts rather than mapping directly from latent features to predictions. In concept bottleneck models, inputs map to a concept vector, and predictions are computed from these concepts, which support interpretability and concept-level intervention<sup>18</sup>. COMPASS introduces this architecture for cancer transcriptomics by leveraging immunological gene sets and a hierarchical gene → gene set → concept mapping to represent each patientʼs TIME. To transform gene embeddings into interpretable features, COMPASS uses a hierarchical projector with two outputs: (1) gene set scores, ${ \mathcal { S } } _ { \mathsf { G e n e s e t } } ,$ where each score corresponds to a curated gene set, such as a pathway or immune cell signature; and (2) concept scores, ${ \mathsf { S } } _ { \mathsf { C o n c e p t } } ,$ which aggregate gene sets into functional modules, such as immune activation or immune suppression.

Granular concept (gene set) aggregation. Given a curated gene set $G = \{ g _ { 1 } , g _ { 2 } , \ldots , g _ { k } \}$ with k genes, we extract their contextualized embeddings from the GLM output $\mathbf { H } _ { \mathsf { g e n e } ^ { \prime } } \in \mathbb { R } ^ { B \times L \times d } \colon$

$$
\mathbf { H } _ { G } = \mathbf { H } _ { \mathsf { g e n e } ^ { \prime } } \left[ : , G , : \right] \in \mathbb { R } ^ { B \times k \times d } .
$$

To aggregate the k gene vectors into a unified representation, we introduce a learnable attention vector $\pmb { \mathfrak { a } } _ { G } \in \mathbb { R } ^ { k }$ , initialized from a normal distribution and normalized via a softmax transformation:

$$
\mathbf { a } _ { G } ^ { \mathrm { s o f t m a x } } = \mathrm { S o f t m a x } \left( \mathbf { a } _ { G } \right) .
$$

The attention-weighted gene set embedding is then computed as:

$$
\mathbf { H } _ { G } ^ { \mathrm { a g g } } = \sum _ { i = 1 } ^ { k } \pmb { a } _ { G } ^ { \mathrm { s o f t m a x } } \left[ i \right] \cdot \mathbf { H } _ { G } \left[ : , i , : \right] \in \mathbb { R } ^ { B \times d } .
$$

This aggregated vector is passed through a linear layer to produce the scalar score for gene set G:

$$
\begin{array} { r } { S _ { \mathrm { g e n e s e t } } \left( G \right) = \mathrm { L i n e a r } \left( \mathbf { H } _ { G } ^ { \mathrm { a g g } } \right) \in \mathbb { R } ^ { B } . } \end{array}
$$

The full set of gene sets yields a tensor $S _ { \mathsf { g e n e s e t } } \in \mathbb { R } ^ { B \times K }$ , where K denotes the total number of gene sets in the model. This internal latent representation captures modular biological information across curated pathways and cell types.

High-level concept aggregation. Each high-level concept C consists of a subset of gene sets $\{ G _ { 1 } , G _ { 2 } , \ldots , G _ { k _ { C } } \} ,$ where $k _ { C }$ is the number of gene sets associated with concept C. The corresponding gene set scores $\{ S _ { \mathrm { g e n e s e t } } ( G _ { 1 } ) , \dots , S _ { \mathrm { g e n e s e t } } ( G _ { k _ { C } } ) \}$ are aggregated using a second-level attention mechanism. A learnable attention vector $\pmb { \mathfrak { a } } _ { C } \in \mathbb { R } ^ { k _ { C } }$ is normalized via a softmax transformation:

$$
\mathbf { a } _ { C } ^ { \mathrm { s o f t m a x } } = \mathrm { S o f t m a x } \left( \mathbf { a } _ { C } \right) .
$$

The high-level concept score is then computed as:

$$
S _ { \mathrm { c o n c e p t } } ( C ) = \sum _ { j = 1 } ^ { k _ { C } } \mathbf { a } _ { C } ^ { \mathrm { s o f t m a x } } [ j ] \cdot S _ { \mathrm { g e n e s e t } } ( G _ { j } )   .
$$

This attention-based aggregation allows each high-level concept to dynamically weight its constituent gene sets, enabling flexible and interpretable summarization of complex biological programs.

Final concept representation. COMPASS defines M = 43 high-level concepts derived from immune-related pathways, cell types and functional groups. One additional concept represents the cancer type. The final concept representation for a given patient is:

$$
\mathbf { C } _ { \mathrm { f i n a l } } = \mathsf { C o n c a t } \left( S _ { \mathsf { c o n c e p t } } \left( C _ { 1 } \right) , \ldots , S _ { \mathsf { c o n c e p t } } \left( C _ { M } \right) , S _ { \mathsf { c o n c e p t } } \left( \mathsf { c a n c e r } \right) \right) \in \mathbb { R } ^ { B \times ( M + 1 ) } .
$$

Here, the cancer type score is computed by projecting the cancer token embedding $\mathbf { H } _ { \mathtt { c a n c e r } } \in \mathbb { R } ^ { B \times d }$ through a linear layer:

$$
\begin{array} { r } { \mathsf { S _ { c o n c e p t } } \left( \mathsf { c a n c e r } \right) = \mathsf { L i n e a r } \left( \mathbf { H } _ { \mathsf { c a n c e r } } \right) . } \end{array}
$$

Together, $\mathbf { c } _ { \mathrm { f i n a l } }$ provides a biologically grounded and interpretable embedding of each patientʼs tumor microenvironment, suitable for downstream prediction and mechanistic analysis.

**Prediction module.** Prediction module in the COMPASS model performs the conversion of high-level concept representations into probabilistic predictions of immunotherapy response. To accommodate both standard supervised learning and generalization to new cohorts or cancer types, COMPASS supports two distinct classifier types: a parametric MLP and a non-parametric cosine similarity-based prototypical network. The latter is referred to as the NFT (no fine-tuning) classifier, as it operates without gradient-based optimization during inference. These classifier heads provide complementary strengths and can be selected based on the availability of training labels and the desired generalization behavior.

Parametric classifier using an MLP. The MLP classifier transforms high-level concept vectors into binary predictions via a trainable feedforward network. Given an input matrix $\mathbf { X } \in \mathbb { R } ^ { B \times 4 4 }$ , where B is the batch size and 44 is the number of concepts (43 biological concepts plus one cancer type), the inputs are first standardized:

$$
\mathbf { X } _ { \mathsf { n o r m } } = \mathsf { B a t c h N o r m } \left( \mathbf { X } \right) .
$$

The normalized vectors are then passed through fully connected layers, producing output logits $\mathbf { Z } \in \mathbb { R } ^ { B \times 2 } ;$

$$
\mathbf { Z } = \operatorname { L i n e a r } \left( \mathbf { X } _ { \operatorname { n o r m } } \right) .
$$

To calibrate output confidence, the logits are scaled by a learnable temperature parameter τ, defined as τ = exp(log \_temperature):

$$
\mathbf { Z } _ { \mathrm { s c a l e d } } = { \frac { \mathbf { Z } } { \tau } } .
$$

These scaled logits are transformed into probabilities using the softmax function:

$$
\mathbf { y } = \mathsf { S o f t m a x } \left( \mathbf { Z } _ { \mathsf { s c a l e d } } \right) .
$$

The learnable temperature τ allows the model to adjust the sharpness of its predictions and improves its ability to distinguish ambiguous cases, such as borderline responders.

Non-parametric classifier using prototypes. The NFT classifier adopts a prototypical network architecture<sup>58</sup> that performs inference through similarity comparisons with labeled support examples, eliminating the need for model fine-tuning. This non-parametric approach is advantageous when limited training data prevent effective model adaptation. As illustrated in Supplementary Fig. 1a, the classifier begins with a support set of labeled patient embeddings, each represented by a high-level concept vector f ∈ $\mathbb { R } ^ { 4 4 }$ and a binary response label. The support examples are grouped by class c ∈ {responder, non-responder}, and a class prototype is computed by averaging the normalized vectors in each group:

$$
\pmb { p } _ { c } = \frac { 1 } { N _ { c } } \sum _ { i = 1 } ^ { N _ { c } } \frac { \pmb { x } _ { i } } { | | \pmb { x } _ { i } | | } .
$$

where $\pmb { x } _ { i } \in \mathbb { R } ^ { 4 4 }$ is the concept vector of the i-th support sample in class c, and $N _ { c }$ is the number of support examples in that class. The resulting prototypes p<sub>c</sub> are unit normalized to enable cosine-based comparison.

Given a query patient with concept vector q, the classifier computes the cosine similarity between the query and each class prototype:

$$
\mathrm { s i m i l a r i t y } \left( \mathbf { q } , \mathbf { p } _ { c } \right) = \frac { \mathbf { q } \cdot \mathbf { p } _ { c } } { | | \mathbf { q } | | \cdot | | \mathbf { p } _ { c } | | } .
$$

The similarity scores are scaled by a fixed temperature τ (typically 0.1) and then passed through a softmax layer:

$$
\begin{array} { r } { \mathsf { I o g i t s } _ { c } = \frac { \mathsf { s i m i l a r i t y } ( \mathbf { q } , \mathbf { p } _ { c } ) } { \tau } ,   \mathbf { y } = \mathsf { S o f t m a x }   ( \mathsf { I o g i t s } )   . } \end{array}
$$

## Pretraining COMPASS on TCGA dataset

The COMPASS model was pretrained on bulk RNA-seq data from 10,184 patients across 33 TCGA cancer types using a self-supervised triplet contrastive learning approach. This framework learns to map tumor transcriptomes (TPM values) into a 44-dimensional concept embedding space that captures TIME features. During training, each triplet consists of an anchor sample (a patientʼs transcriptome), a positive sample (an augmented version of the same transcriptome) and a negative sample (a transcriptome from a different patient within the same cancer type). The model optimizes the embedding space to minimize cosine distance between anchor-positive pairs while maximizing separation from negative samples.

To address imbalance in TCGA cohort sizes across cancer types, we implemented balanced sampling with replacement, upweighting underrepresented cancer types during training. This ensures that all cancer types contribute proportionally to the learned representations.

**Data augmentation.** For contrastive learning, each anchor transcriptome undergoes stochastic transformation via one of two augmentation methods. Random masking independently zeros each gene’s expression value $x _ { i }$ with probability $p _ { m a s k } = 0 . 1$ according to:

$$
x ^ { \prime } { } _ { i } = \left\{ \begin{aligned} { } & { { } 0 \mathrm { w i t h p r o b a b i l i t y } 0 . 1 } \\ { } & { { } x _ { i } \ \ \ \mathrm { o t h e r w i s e } } \\ \end{aligned} \right.
$$

Alternatively, Gaussian jitter adds normally distributed noise to each value:

$$
x ^ { \prime \prime } { } _ { i } = x _ { i } + \epsilon _ { i } ,   \epsilon _ { i } { \sim } \mathcal { N } ( 0 , 0 . 1 )   .
$$

The augmentation method is selected randomly for each transformation event. We use random masking and Gaussian jitter, two widely used augmentations for contrastive learning on high-dimensional expression data. These augmentations promote robustness to technical variability, such as measurement noise. By analogy, computer vision uses domain-relevant augmentations such as rotation, cropping and brightness perturbation. Future work could develop biologically grounded augmentation strategies for RNA-seq. Sensitivity analyses showed that increasing masking probability or jitter magnitude reduced frozen-representation (NFT) performance but improved PFT performance, consistent with stronger perturbations acting as a form of representation regularization. Restricting negative sampling to local transcriptomic neighborhoods (smaller K) improved both NFT and PFT performance, supporting the importance of biologically structured hard-negative sampling (Supplementary Figs. 36 and 37 and Supplementary Methods 5).

**Self-supervised training.** The model is trained using a margin-based triplet loss function:

$$
{ \cal L } _ { \mathrm { C L } } = \mathrm { m a x } \left( { \bf 1 } - \mathrm { c o s } \left( { \bf a } , { \bf p } \right) - \left( { \bf 1 } - \mathrm { c o s } \left( { \bf a } , { \bf n } \right) \right) + \mathrm { m a r g i n } , 0 \right)
$$

where a, p and n represent anchor, positive and negative COMPASS model embeddings respectively; cos denotes cosine similarity; and a default margin of 1 is used.

Training was conducted on NVIDIA Tesla A100 80GB GPUs with batch size 128 and learning rate $\mathbf { 1 }   \times   \mathbf { 1 0 } ^ { - 3 }$ using the Adam optimizer. We reserved 1% of samples as a validation set for early stopping, with training halted if validation loss failed to improve for 10 consecutive epochs. For robustness, we performed three independent training runs with random seeds 24, 42 and 64, selecting the checkpoint with lowest validation loss.

## Fine-tuning COMPASS for response prediction

After pretraining on TCGA, the COMPASS model is fine-tuned on ICI-treated cohorts to predict clinical response. To accommodate varying dataset sizes and quality across cohorts, we implemented four complementary fine-tuning strategies with differing levels of parameter adaptation: non-parametric zero-shot inference (COMPASS-NFT mode), linear probing (COMPASS-LFT mode), partial fine-tuning (COMPASS-PFT mode) and full model fine-tuning (COMPASS-FFT mode). These approaches provide a spectrum from maximal parameter efficiency (COMPASS-NFT) to full model adaptability (COMPASS-FFT).

All parametric modes (COMPASS-LFT, COMPASS-PFT and COMPASS-FFT) process the 44-dimensional concept vector through a single-layer dense classifier with 16 hidden units, generating logit outputs for binary response prediction. The trainable parameters vary substantially across modes: COMPASS-FFT updates all model parameters (approximately 1,018,784 total), including the GLM encoder and projector; COMPASS-PFT adapts only the classifier and projection layers (2,144 parameters); COMPASS-LFT modifies only the classifier head (182 parameters); and COMPASS-NFT maintains frozen pretrained weights with no trainable parameters, instead using prototypical inference based on cosine similarity in concept space.

For parametric modes, models are optimized using cross-entropy loss with learning rates between $1 0 ^ { - 3 }$ and $1 0 ^ { - 2 }$ (slightly higher than the pretraining learning rate to promote faster adaptation to new domains), batch sizes of 8−16 (scaled to cohort size and GPU memory) and weight decay $( 1 0 ^ { - 2 }$ and 10−4) tuned per mode and dataset. Internal cross-validation determined optimal training epochs, with FFT typically converging faster but being more prone to overfitting compared to the more stable LFT and PFT approaches in small datasets. All experiments ran on NVIDIA Tesla V100 GPUs, with final model selection based on cross-validated validation performance. The COMPASS-NFT mode represents a distinct non-parametric approach where labeled samples from the training cohort serve as a support set to compute responder/non-responder prototypes in the frozen 44-dimensional concept space. New samples are classified by cosine similarity to these prototypes. This enables generalization to new domains without any additional gradient updates, making COMPASS-NFT ideal for low-data or zero-shot transfer scenarios.

**Benchmarking immunotherapy response prediction models Overview of existing methods.** We evaluated COMPASS against 22 ICI response prediction methods (Supplementary Table 2). These methods encompass three main categories: (1) target gene markers (PD-1, PD-L1, CTLA-4 and their combination (GeneBio)<sup>47</sup>); (2) immune cell and functional signatures including Cytotoxic Immune Signature $( \mathbf { C } \mathbf { I } \mathbf { S } ) ^ { 4 8 } ,$ T-effector-IFNγ Signature $( \mathrm { { \bf { T e f f } } } ) ^ { 4 9 }$ , Neoadjuvant Response Signature $( \mathrm { N R S } ) ^ { 5 0 }$ , IFNγ Signature Score (IFNG)<sup>9</sup>, Cytotoxic T Lymphocyte Markers (CTL)<sup>7</sup>, Tumor-Associated Macrophages $( \mathrm { T A M } ) ^ { 7 , 5 1 }$ , T Cell Exhaustion (Texh)<sup>7</sup>, Chemokine Signature Score (CKS)<sup>52</sup>, Cancer-Associated Fibroblast Signature Score (CAF)<sup>53</sup>, Roh Immune Score $( \mathbb { I S } ) ^ { 5 4 }$ , Immune Cytolytic Activity Score $( \mathbf { I C A } ) ^ { 5 5 }$ , CD8 Signature Score (CD8)<sup>47</sup>, MHC I Association Immune Score (MIAS)<sup>10</sup> and T Cell-Inflamed Gene Expression Profile Score (GEP)<sup>10,11</sup>; and (3) comprehensive integrative methods including Tumor Immune Dysfunction and Exclusion Score $( \mathrm { T I D E } ) ^ { 7 }$ Immuno-Predictive Score (IMPRES)<sup>8</sup>, Paired Gene Markers (PGM)<sup>37</sup> and Network-Based ICI Treatment Biomarkers (NetBio)<sup>47</sup>.

For benchmarking, we implemented logistic regression models using the marker gene or predictive score from each method (detailed in Supplementary Table 2) as input features. For each model, we performed hyperparameter optimization via scikit-learn GridSearchCV, employing L2 regularization with the LBFGS solver. All models incorporated balanced class weighting and were configured with a maximum of $1 0 ^ { 1 0 }$ iterations to guarantee convergence. Through five-fold cross-validation grid search across the regularization strength range (C ∈ [0.1, 1]), we identified the optimal parameter value using the area under the ROC curve (AUC) as scoring metric. This optimized C value was subsequently used to finalize each logistic regression model for comparative performance evaluation across all methods.

**Cross-cohort and within-cohort model evaluation.** To assess model performance across clinically relevant scenarios, we implemented three complementary validation strategies. First, leave-one-cohort-out validation evaluates cross-cohort generalization by training models on all available cohorts except one held-out cohort and then testing performance exclusively on the excluded cohort. Second, cohort-to-cohort transfer prediction provides a stringent assessment of cross-cohort generalizability by training models on a single complete cohort and directly predicting outcomes for patients from an entirely different cohort. Third, within-cohort leave-one-patient-out validation assesses performance through iterative training on all patients except one within individual cohorts, followed by testing on each excluded patient. This approach estimates performance in homogeneous settings while effectively controlling for overfitting. These strategies serve distinct purposes. Leave-one-cohort-out and cohort-to-cohort transfer prediction examine external validity across clinical study populations, whereas leave-one-patient-out validation evaluates within-study performance.

Two methods, NetBio and TIDE, are tailored to specific therapies and cancer types. NetBio selects the top 200 therapy-specific genes corresponding to the treatment regimen (‘PD-1’, ‘PD-L1’, ‘PD-1\_ CTLA-4’ or ‘PD-1\_PD-L1\_CTLA-4’)<sup>47</sup>, whereas TIDE employs distinct scoring models for melanoma and NSCLC, with all other cancer types processed through a generalized ‘Other’ category<sup>7</sup>. To ensure consistency and transparency across all methods, we summarized in Supplementary Table 2 the originally designed cancer type(s) and therapy/target contexts for NetBio, TIDE and 20 other published methods. During cross-cohort transfer evaluations, each method was applied in configurations aligned with the characteristics of the corresponding test cohort, following its original published implementation.

**Evaluation metrics and reference performance.** We evaluated model performance using three complementary metrics: accuracy, MCC and AUPRC. MCC and AUPRC were included as robust measures for class-imbalanced datasets. Accuracy was computed by binarizing predicted response probabilities using a fixed decision threshold of 0.5 across all cohorts and analyses rather than selecting cohort-specific thresholds; using a fixed threshold avoids cohort-dependent calibration and threshold-optimization effects and supports comparability across settings. To contextualize accuracy under class imbalance and facilitate interpretation of cross-cohort transfer results, we report cohort-specific baseline/reference metrics derived from the test cohortʼs response distribution. These baselines represent the expected performance if predictions were made knowing only the responder prevalence in the test cohort (information unavailable to the models during prediction):

$$
\operatorname { R e f e r e n c e } \operatorname { A c c u r a c y } = \left( { \frac { R } { R + N R } } \right) ^ { 2 } + \left( { \frac { N R } { R + N R } } \right) ^ { 2 }
$$

$$
{ \mathrm { R e f e r e n c e   P r e c i s i o n } } = { \frac { R } { R + N R } } .
$$

where R and NR denote the counts of responders and non-responders in the test cohort, respectively. These formulations naturally account for class imbalance, with perfectly balanced cohorts (R = NR) yielding reference values of 50% accuracy and 0.5 precision (see cohort-specific distributions in Supplementary Fig. 8). For our 240 cohort-to-cohort transfer evaluations, we defined successful transfer as cases where model accuracy surpassed the target cohort-specific reference accuracy.

## MSFT for drug-specific and disease-specific prediction

**Overview of MSFT.** The MSFT adapts COMPASS to new therapeutic contexts. This process begins with coarse fine-tuning on heterogeneous ICI-treated cohorts, followed by fine-tuning on drug-specific or disease-specific datasets (Fig. 4a). The first fine-tuning stage establishes general ICI response prediction capabilities, capturing pan-cancer TIME features. The second fine-tuning stage optimizes these features for specific drug mechanisms or clinical populations. This approach can improve robustness when fine-tuning on a small cohort would risk overfitting. We evaluated MSFT against two single-stage approaches (SSFT1: direct fine-tuning on drug-specific or indication-specific cohorts; SSFT2: fine-tuning on pan-cancer ICI cohorts) along with two reference models (PGM trained on SSFT1 data and baseline/reference performance for the test cohort as described in Methods).

For each assessment, clinical cohorts were split into two mutually exclusive groups: (1) pan-cancer ICI cohorts for coarse fine-tuning stage 1 and (2) drug-specific or disease-specific cohorts. The drug-specific or disease-specific cohorts were further split into disjoint training and test cohorts for cross-cohort transfer assessment. Figure 4 and Supplementary Table 7 provide an overview of dataset configurations. When developing drug-specific models, drugs with the same target were excluded from the pan-cancer ICI cohorts. For example, when developing pembrolizumab-specific models, all other anti-PD-1 drugs were excluded from the pan-cancer ICI dataset.

**Dataset splits.** We applied MSFT to three ICIs: atezolizumab (anti-PD-L1), pembrolizumab (anti-PD-1) and nivolumab (anti-PD-1). For atezolizumab, the drug-specific training cohort comprised 354 patients (IMvigor210: n = 298 BLCA; Rose: n = 35; Snyder: n = 21), with testing performed on 176 patients with KIRC (IMmotion150: n = 165; Miao: n = 2). Pembrolizumab-specific models were trained on 120 patients with melanoma (Liu: n = 62; Gide: n = 32; Hugo: n = 26) and evaluated on 78 gastric/lung cancer cases (Kim: n = 45; Ravi-1 LUAD: n = 33). Nivolumab models utilized 105 patients with melanoma for training (Riaz: n = 51; Liu: n = 45; Gide: n = 9) and 63 patients without melanoma for testing (Ravi-1 LUAD: n = 49; Ravi-2 LUSC: n = 14). Consistent with our exclusion criteria, the pan-cancer ICI cohorts used for coarse fine-tuning excluded any cohorts treated with drugs sharing the same target mechanism (for example, all anti-PD-1 therapies were excluded for pembrolizumab/nivolumab studies). For population-specific adaptation in LUAD (Supplementary Fig. 13), the training data consisted of 69 patients in the Ravi-1 cohort treated with non-pembrolizumab therapies, whereas testing used a held-out set of 33 pembrolizumab-treated patients with LUAD from the same cohort. As with drug-specific models, the pan-cancer ICI fine-tuning stage excluded all patients with LUAD to prevent data leakage.

## SHAP concept importance analysis

SHAP analysis<sup>59</sup> was used to quantify the contribution of each high-level concept to ICI response prediction. Using the Kernel SHAP implementation in the shap package (version 0.46.0), we analyzed a COMPASS-PFT model that was trained on all cohorts. The analysis was performed at pan-cancer and cancer-specific levels (BLCA, KIRC, skin cutaneous melanoma (SKCM), LUAD, STAD, GBM and LUSC; Supplementary Fig. 18).

A key step in the SHAP workflow was the selection of a background dataset. To capture the underlying data distribution, we applied k-means clustering to generate 100 centroid points from the input data. In cases where fewer than 100 samples were available, the entire dataset was used as the background. SHAP values were computed separately for responder (R) and non-responder (NR) classes, and the final ranking of the 44 high-level concepts was derived from the mean absolute SHAP values across all patients within each dataset.

## Patient survival analysis

We examined COMPASS prediction of long-term clinical outcomes using its learned concept representations and predicted response probabilities. COMPASS acts as (1) a feature extractor that generates gene $( S _ { \mathrm { g e n e } } ) _ { \mathrm { . } }$ , granular concept $( S _ { \mathsf { g e n e s e t } } )$ and high-level concept $( S _ { \mathsf { c o n c e p t } } )$ features for risk modeling and (2) a predictor of treatment response probabilities. These approaches were evaluated on the IMvigor210 cohort: COMPASS, TMB, PD-L1 (IC) and IHC immune phenotype. All survival analyses used overall survival as the endpoint, with censoring applied according to the original study criteria<sup>23</sup>. For statistical analysis, we used the lifelines package (version 0.27.8) to generate Kaplan−Meier survival curves, calculate log-rank test P values and compute hazard ratios with 95% confidence intervals.

**Survival analysis using COMPASS-derived features.** For survival analysis, we used COMPASS-PFT trained on all cohorts except the IMvigor210 cohort (using leave-one-cohort-out approach). We extracted 132 concept and 44 high-level concept features as inputs for ridge-regularized Cox (RCOX) proportional hazard models. The RCOX models were trained on a combined dataset of 562 patients with available survival data, excluding the IMvigor210 cohort. Feature values were standardized using z-score normalization. Implementation used the scikit-survival package (version 0.20.0) with regularization parameter (α) optimized through five-fold cross-validation to maximize concordance index (C-index). Final risk scores were normalized to a 0−1 range using min−max scaling based on the training data. For testing on the IMvigor210 cohort, feature standardization and risk score scaling were applied using scalers fitted on the training data. Patients in the test set were stratified into high-risk and low-risk groups based on the top 10% risk score cutoff derived from the training set. The granular concept-based RCOX model classified 261 patients into high-risk group and 37 patients into low-risk group. The high-level concept-based RCOX model classified 264 patients into high-risk group and 34 patients into low-risk group. Kaplan−Meier plots were generated based on this stratification (Supplementary Fig. 20a).

**Survival analysis using COMPASS-predicted response probabilities.** The COMPASS-PFT model (trained excluding IMvigor210 as described above) generated response probabilities $( P _ { R } )$ , stratifying patients into responders $(P_{R} \geq 0.5, n = 42)$ and non-responders $( P _ { R } < 0 . 5 ,$ $n = 2 5 6$ . Kaplan−Meier analysis assessed survival differences between these groups (Supplementary Fig. 20b).

**Comparative analysis against established biomarkers.** We evaluated COMPASSʼs performance relative to three biomarkers in the IMvigor210 cohort (limited to patients with TMB data, n = 234). Patients were stratified using standard cutoffs<sup>23</sup>:

• TMB: High (≥10 mutations per megabase (mut/Mb), n = 97) versus low $(<10\  mut/Mb,n=137)$

• PD-L1 (IC): IC2+ (n = 90) versus IC0/1 (n = 144)

• IHC immune phenotype: inflamed (n = 56) versus non-inflamed (combined desert and excluded, n = 149)

## Analysis of immune concepts in the IMvigor210 cohort

To explore biological relevance of COMPASS concepts for response prediction in IMvigor210 cohort, we analyzed concept scores generated by the COMPASS-PFT model that was trained on all ICI cohorts except IMvigor210 (leave-one-cohort-out approach). We computed the Pearsonʼs correlation coefficient between each concept score $S _ { \mathrm { c } }$ <sub>oncept</sub> and predicted probability of response $P _ { ( R | N R ) }$ in the held-out IMvigor210 cohort. Concept scores were ranked based on the strength of their correlation with predicted responders (R) and non-responders (NR). The top 16 most strongly correlated scores were selected for downstream analysis. These included eight concepts positively associated with responder prediction $( P _ { R } ) \cdot$ Macrophage, IFNγ Pathway, Genome Integrity, Cell Proliferation, Cytotoxic T Cell, T Cell General, pDC and Immune Checkpoint; and eight concepts that were positively associated with non-responder prediction $( P _ { N   R } ) ;$ NK Cell, Exhausted T Cell, B Cell General, Plasma Cell, Innate Lymphoid Cell, CD4 T Cell, TGFβ Pathway and Endothelial (Supplementary Fig. 21).

**Functional categorization and gene expression analysis of COM-PASS concepts.** We analyzed associations between COMPASS concept scores and expression levels of their constituent genes. Specifically,

Pearsonʼs correlation coefficients were computed between each concept score and the TPM expression levels of its corresponding genes. Genes were then ranked from most negatively to most positively correlated, and the proportions of positive and negative correlations were summarized in Supplementary Fig. 22. Based on their immunological roles and gene correlation patterns, 16 concepts were grouped into four functional categories: proinflammatory (Macrophage, IFNγ Pathway, Cytotoxic T Cell, T Cell General, pDC, Immune Checkpoint), TMB-associated (Genome Integrity, Cell Proliferation; Extended Data Fig. 4b), immune-exclusion (TGFβ Pathway, Endothelial) and immune-deficiency (NK Cell, Exhausted T Cell, B Cell General, Plasma Cell, Innate Lymphoid Cell, CD4 T Cell).

**Analysis of personalized patient COMPASS profiles.** To examine patient heterogeneity, we stratified patients into four subgroups based on their COMPASS-predicted response probabilities and immune phenotypes: inflamed responders $( P _ { R } \geq 0 . 5 , n = 1 0 )$ , non-inflamed responders $( P _ { R } \geq 0 . 5 , n = 1 3 )$ , inflamed non-responders $( P _ { R } < 0 . 5 , n = 3 3 )$ and non-inflamed non-responders with strong non-response predictions $( P _ { R } < 0 . 0 0 0 1 , n = 3 7 )$ . For each group, the z-score normalized COM-PASS concept scores (top 16) were visualized in a heatmap. Patients were clustered using hierarchical clustering with cosine distance and complete linkage to reveal intra-group patterns (inflamed responders: clusters $\mathbf { A } _ { 1 } , \mathbf { A } _ { 2 }$ and $\mathbf { A } _ { 3 } ;$ non-inflamed responders: clusters $\mathrm { { } _ { i } \mathbf { B _ { i } } }$ and $\mathbf { B } _ { 2 } ;$ inflamed non-responders: clusters $\mathsf { C } _ { 1 } , \mathsf { C } _ { 2 } , \mathsf { C } _ { 3 } , \mathsf { C } _ { 4 }$ and $\mathbb { C } _ { 5 } ;$ non-inflamed non-responders: clusters $\mathsf { D } _ { 1 } , \mathsf { D } _ { 2 } , \mathsf { D } _ { 3 }$ and $\mathbf { D } _ { 4 } )$ . The average concept score across patient clusters is shown in Fig. 5f. Each patient was annotated with their predicted $P _ { R } ,$ immune phenotype (inflamed, excluded, desert), TMB (TMB-high versus TMB-low, using a threshold of 10 mut/ Mb) and patient ID (Extended Data Fig. 5).

## Generation of personalized response maps

Personalized response maps show how patient information propagates within COMPASS, enabling interpretation of how molecular features contribute to response prediction. By tracing the flow of information from input gene expression $( \mathbf { X } _ { \mathrm { g e n e T P M } } )$ through successive layers of gene scores $( S _ { \mathrm { g e n e } } )$ , granular concept scores $( S _ { \mathsf { g e n e s e t } } )$ and high-level concept scores $( S _ { \mathsf { c o n c e p t } } )$ to predicted probability $P _ { ( R | N R ) } ,$ these maps reveal the biological reasoning underlying the modelʼs predictions (Fig. 6 and Supplementary Figs. 24–27).

**Gene expression input layer.** The first layer of personalized response maps represents the input gene expression matrix $\mathbf { X } _ { \mathtt { g e n e T P M } } \in \mathbb { R } ^ { B \times L }$ where B is the number of patients and L is the number of genes. All input expression values are z-score normalized within the cohort, such that the value for gene g in a given patient reflects its relative expression compared to other patients:

$$
X _ { \mathrm { g e n e T P M } } \left( g \right) = \frac { x _ { g } - \mu _ { g } } { \sigma _ { g } } ,
$$

where $x _ { g }$ is the log (TPM + 1) value of gene $g ,$ and $\mu _ { g } ,   \sigma _ { g }$ are the cohort-level mean and standard deviation.

**COMPASS gene score layer.** Gene scores $S _ { \mathrm { g e n e } }$ are computed by treating each gene as a singleton granular concept and applying the same projection process used for curated gene sets. Specifically, the transformer-based GLM produces contextualized gene embeddings $\mathbf { X } _ { \mathsf { g e n e G L M } } \in \mathbb { R } ^ { B \times L \times d }$ , where each gene embedding incorporates both the geneʼs expression and its interactions with other genes through self-attention. Each gene embedding is then mapped to a scalar gene score using a linear projection layer:

$$
\begin{array} { r } { \mathsf { S } _ { \mathsf { g e n e } } \left( \pmb { g } \right) = \mathsf { L i n e a r } \left( \mathbf { X } _ { \mathsf { g e n e G L M } } \left[ \pmb { g } \right] \right) \in \mathbb { R } ^ { B \times 1 } . } \end{array}
$$

This formulation ensures that gene scores are computed analogously to granular concept scores, as they use the same scoring approach. The resulting $S _ { \mathrm { g e n e } }$ reflects both individual gene activity and its contextual relevance.

**COMPASS granular concept, high-level concept and prediction layers.** Gene scores $S _ { \mathrm { g e n e } }$ are aggregated into granular concept scores ${ \mathsf { S } } _ { \mathsf { g e n e s e t } }$ using attention-based weighting mechanisms that learn each geneʼs contribution to its associated gene set. Each granular concept is projected into a scalar score using a shared linear layer applied to the weighted combination of gene embeddings. The granular concept scores are further aggregated into high-level concept scores $\mathbf { S } _ { \mathsf { c o n c e p t } } \in \mathbb { R } ^ { B \times 4 3 }$ , where each score represents a broader functional module (for example, immune cell types or signaling pathways). A secondlevel attention step is used to learn the relevance of each granular concept to its parent high-level concept. These scores are used to compute the overall response probability $( P _ { ( R | N R ) } ,$ representing the likelihood that the patient will benefit from immunotherapy.

**Interactive COMPASS exploration tool.** To generate personalized response maps for the IMvigor210 cohort, we used COMPASS-PFT (trained on all ICI cohorts except IMvigor210; leave-one-cohort-out approach). These maps display z-score normalized features across hierarchical layers, highlighting inter-patient variation rather than absolute magnitude. Edge weights between layers represent the importance of each connection and are estimated by computing Pearsonʼs correlations between the z-scores of source and target nodes across the cohort. COMPASS tool highlights the top 16 high-level concepts (eight associated with response and eight with non-response, as shown in Supplementary Fig. 21) and features exceeding user-specified thresholds (genes with |z| > 1 in the input layer or concepts with |z| > 0.5 in projection layers). Personalized response maps in Extended Data Fig. 6 illustrate how COMPASS can zoom in on concepts (cytotoxic T cell activation) that drive predictions in each patient.

## Reporting summary

Further information on research design is available in the Nature Portfolio Reporting Summary linked to this article.

## Data availability

The pan-cancer TCGA datasets, including gene expression and mutation data, are available from the GDC Portal ([https://portal.gdc.can-cer.gov/](https://portal.gdc.cancer.gov/), version 37). Clinical data for TCGA patients are provided in Liu et al.<sup>60</sup>. The datasets for the IMmotion150 cohort (European Genome-phenome Archive (EGA) accession: [EGAS00001002928](https://ega-archive.org/studies/EGAS00001002928))<sup>34</sup>, the IMvigor210 cohort (EGA accession: [EGAS00001002556](https://ega-archive.org/studies/EGAS00001002556))<sup>22</sup> and IMvigor210CoreBiologies (version 1.0.1, ref. 23), Choueiri et al.<sup>42</sup>, Zhao et al. (Sequence Read Archive (SRA) accession: [PRJNA482620](https://www.ncbi.nlm.nih.gov/bioproject/?term=PRJNA482620))<sup>45</sup>, Miao et al. (database of Genotypes and Phenotypes (dbGAP) accession: [phs001493.v1.p1](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001493.v1.p1))<sup>43</sup> and Kim et al. (European Nucleotide Archive (ENA) accession: [PRJEB25780](https://www.ebi.ac.uk/ena/data/view/PRJEB25780))<sup>39</sup> are available from CRI iAtlas ([https://cri-iatlas.org/](https://cri-iatlas.org/)) and Synapse ([https://www.synapse.org/](https://www.synapse.org/), accession: [syn10337516](http://www.synapse.org/Synapse:syn10337516/wiki/458420)). The Ravi et al. cohort 1 (LUAD) and cohort 2 (LUSC) are NSCLC cohorts from the SU2C-MARK study<sup>35</sup>, available through the dbGaP under accession number [phs002822.v1.p1](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs002822.v1.p1). The Snyder et al. cohort<sup>44</sup> is available on Zenodo ([https://doi.org/10.5281/zenodo.546110](https://doi.org/10.5281/zenodo.546110)). The Rose et al.<sup>41</sup> dataset is available on the Gene Expression Omnibus (GEO) under accession ID [GSE176307](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176307). The melanoma cohort datasets are available under the following accession numbers: Liu et al.<sup>36</sup> (dbGAP accession: [phs000452.v3.p1](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000452.v3.p1)), Gide et al.<sup>40</sup> (ENA accession: [PRJEB23709](https://www.ebi.ac.uk/ena/data/view/PRJEB23709)), Riaz et al.<sup>6</sup> (BioProject accession: [PRJNA356761](https://www.ncbi.nlm.nih.gov/bioproject/?term=PRJNA356761)), Van Allen et al.<sup>38</sup> (dbGAP accession: [phs000452.v2.p1](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000452.v2.p1)), Hugo et al.<sup>46</sup> (GEO accession: [GSE78220](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE78220)) and Freeman et al. (the MGH cohort, dbGAP accession: [phs002683. v1.p1](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs002683.v1.p1))<sup>37</sup>. Additional information, including patient metadata, GENCODE annotations, cancer codes and COMPASS concepts, is available on the COMPASS website ([https://www.immuno-compass.com/download](https://www.immuno-compass.com/download)).Source data are provided with this paper.

## Code availability

The Python implementation of immunotherapy response prediction models as well as COMPASS is available on GitHub at [https://github.com/mims-harvard/COMPASS](https://github.com/mims-harvard/COMPASS). An interactive COMPASS prediction server is at [https://www.immuno-compass.com/predict](https://www.immuno-compass.com/predict). The COMPASS-based gene, gene set and concept feature extraction tool is available at [https://www.immuno-compass.com/extract](https://www.immuno-compass.com/extract). The data pipeline for processing FASTQ or count mRNA TPM data is at [https://github.com/mims-harvard/COMPASS-web/tree/main/mRNA](https://github.com/mims-harvard/COMPASS-web/tree/main/mRNA). The COMPASS tool to generate personalized response maps is available at [http://www.immuno-compass.com/explore/IMvigor210](http://www.immuno-compass.com/explore/IMvigor210).

## References

56. Gorishniy, Y., Rubachev, I., Khrulkov, V. & Babenko, A. Revisiting deep learning models for tabular data. In NIPSʼ21: Proceedings of the 35th International Conference on Neural Information Processing Systems (eds Ranzato, M. et al.) 18932–18943 (Curran Associates, 2021).

57. Choromanski, K. et al. Rethinking attention with performers. In International Conference on Learning Representations [https://openreview.net/pdf?id=Ua6zuk0WRH](http://openreview.net/pdf?id=Ua6zuk0WRH) (2021).

58. Snell, J., Swersky, K. & Zemel, R. Prototypical networks for few-shot learning. In NIPSʼ17: Proceedings of the 31st International Conference on Neural Information Processing Systems (eds von Luxburg, U. et al.) 4080−4090 (Curran Associates, 2017).

59. Lundberg, S. M. & Lee, S.-I. A unified approach to interpreting model predictions. In 31st Conference on Neural Information Processing Systems (eds Guyon, I. et al.) 4765–4774 (Curran Associates, 2017).

60. Liu, J. et al. An integrated TCGA pan-cancer clinical data resource to drive high-quality survival outcome analytics. Cell 173, 400–416 (2018).

## Acknowledgements

We thank M. Cong for helpful discussions on immune checkpoint treatments. We thank S. Gao for advice and helpful suggestions on machine learning analyses.

## Author contributions

W.S., D.M. and M.Z. designed the study. W.S. and M.Z. conceptualized the COMPASS models and algorithm. D.M., W.S. and T.H.N. provided and processed gene signatures. W.S., T.H.N. and M.M.L. collected and preprocessed the datasets. W.S. implemented COMPASS and conducted benchmarking experiments. I.M. performed reproducibility and robustness evaluations of the COMPASS models. W.S. and T.H.N. performed patient survival analyses. Y.H. provided suggestions on the COMPASS model. W.S., T.H.N., N.N., D.M. and M.Z. contributed to biological interpretation of the results. All authors contributed to writing the manuscript.

## Funding

We gratefully acknowledge the support of NSF CAREER Award 2339524, Harvard Data Science Initiative, Amazon Faculty Research, Google Research Scholar Program, AstraZeneca Research, Roche Alliance with Distinguished Scientists (ROADS) Program, Sanofi iDEA-iTECH Award, GlaxoSmithKline Award, Boehringer Ingelheim Award, Merck Award, Optum AI Research Collaboration Award, Pfizer Research, Gates Foundation (INV-079038), Chan Zuckerberg Initiative, John and Virginia Kaneb Fellowship at Harvard Medical School, Biswas Computational Biology Initiative in partnership with the Milken Institute, Collaborative Center for XDP at Massachusetts

General Hospital, Harvard Medical School Dean’s Innovation Fund for the Use of Artificial Intelligence and the Kempner Institute for the Study of Natural and Artificial Intelligence at Harvard University. M.M.L. is supported by the Ivan and Francesca Berkowitz Family Living Laboratory Collaboration at Harvard Medical School and the Clalit Research Institute. T.H.N. acknowledges the support of NIH-2T32AI007512. W.S. acknowledges the support of the Information Technology Center, Zhejiang University and China Mobile Zhejiang Co., Ltd., Hangzhou Branch. Any opinions, findings, conclusions or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of the funders. The funders had no role in study design, data collection and analysis, decision to publish or preparation of the manuscript.

## Competing interests

D.M. and N.N. are currently employed by F. Hoffmann-La Roche Ltd. The other authors declare no competing interests.

## Additional information

**Extended data** is available for this paper at [https://doi.org/10.1038/s41591-026-04502-7](https://doi.org/10.1038/s41591-026-04502-7).

**Supplementary information** The online version contains supplementary material available at [https://doi.org/10.1038/s41591-026-04502-7](https://doi.org/10.1038/s41591-026-04502-7).

**Correspondence and requests for materials** should be addressed to Daniel Marbach or Marinka Zitnik.

**Peer review information** Nature Medicine thanks Federica Eduati, Peng Jiang, Hanwen Wang and the other, anonymous, reviewer(s) for their contribution to the peer review of this work. Primary Handling Editor: Liam Messin, in collaboration with the Nature Medicine team.

**Reprints and permissions information** is available at [www.nature.com/reprints](http://www.nature.com/reprints).

![](images/page_21_image_0.jpg)

a

b

c

<table><tr><td>Exhausted Tcell</td><td></td><td></td><td>X××××X</td><td>X* *X* *</td><td colspan=2>* × * *</td></tr><tr><td>Macrophage</td><td></td><td></td><td>XX×X×X</td><td>*×*×**</td><td>* × * *</td><td></td></tr><tr><td>NKcell</td><td></td><td>9</td><td>XX×XXX</td><td>X×*×**</td><td>*×**</td><td></td></tr><tr><td>Cytotoxic Tcell</td><td>X</td><td>9</td><td>X×*×××</td><td>X**X*X</td><td>*×*×</td><td></td></tr><tr><td>IFNg pathway</td><td>*</td><td>5</td><td>XX×XXX</td><td>XX*X*X</td><td colspan=2>* × * *</td></tr><tr><td>CD4 Tcell</td><td></td><td>5</td><td>XXXXXX</td><td>X****X</td><td colspan=2>X×*X</td></tr><tr><td>Monocyte</td><td>*</td><td>4</td><td>XX×XX*</td><td>XXXXXX</td><td colspan=2>*×**</td></tr><tr><td>Immune checkpoint</td><td>X</td><td>4</td><td>XXXXXX</td><td>XX*X*X</td><td colspan=2>*×*×</td></tr><tr><td>Erythrocyte</td><td>X</td><td>4</td><td>XX××*X</td><td>X**×××</td><td colspan=2>X×*X</td></tr><tr><td>TGFb pathway</td><td></td><td>4</td><td>XXXXX*</td><td>X×*×××</td><td colspan=2>*××*</td></tr><tr><td>Cell proliferation</td><td>X</td><td>4</td><td>XXXXXX</td><td>*×*×××</td><td colspan=2>X*X*</td></tr><tr><td>Genome integrity</td><td>*</td><td>4</td><td>××××××</td><td>XX×X**</td><td colspan=2>X*×*</td></tr><tr><td>Memory Tcell</td><td>*</td><td></td><td>××××××</td><td>XXXX*X</td><td colspan=2>X**X</td></tr><tr><td>CD8 Tcell</td><td>X</td><td></td><td>XXXXXX</td><td>XX***X</td><td colspan=2>XXXX</td></tr><tr><td>Endothelial</td><td>*</td><td></td><td>×*×××*</td><td>XXXXXX</td><td colspan=2>X××*</td></tr><tr><td>pDC</td><td>*</td><td>ω</td><td></td><td>X**X*X</td><td colspan=2>X××X</td></tr><tr><td>Pericyte</td><td>*</td><td>ω</td><td>X*××××</td><td>X×××××</td><td colspan=2>*××*</td></tr><tr><td>Memory Bcell</td><td>X</td><td></td><td>XXXXXX</td><td>XXXX*X</td><td colspan=2>××*×</td></tr><tr><td>Mesothelial</td><td>*</td><td></td><td>XX×XXX</td><td>XX*X×X</td><td colspan=2>X××*</td></tr><tr><td>Epithelial</td><td>*</td><td></td><td>××××××</td><td>×××*××</td><td colspan=2>×××*</td></tr><tr><td>Bcell general</td><td></td><td></td><td>XXXXXX</td><td>XXXX*X</td><td colspan=2>*×××</td></tr><tr><td>Plasma cell</td><td>*</td><td></td><td>XXXXXX</td><td>XXXX*X</td><td colspan=2>X×*X</td></tr><tr><td>Tcell general</td><td>*</td><td></td><td>××××××</td><td>XXXX*X</td><td colspan=2>X×*×</td></tr><tr><td>Mast</td><td>*</td><td></td><td>××××××</td><td>X××X××</td><td colspan=2>×××*</td></tr><tr><td>Granulocyte</td><td>X</td><td></td><td>*XXXXX</td><td>XXXXXX</td><td>XXXX</td><td>0</td></tr><tr><td>Memory Bcell</td><td>X</td><td></td><td>XXX*XX</td><td>XXXXXX</td><td>X×××</td><td></td></tr><tr><td>Cytokine</td><td>X</td><td>L</td><td>X×××××</td><td></td><td>X*×X</td><td></td></tr><tr><td>Naïve Tcell</td><td>X</td><td></td><td>XXXXXX</td><td>XXXX*X</td><td colspan=2>X××X</td></tr><tr><td>Apoptosis pathway</td><td>X</td><td></td><td>XXXXXX</td><td>*XXXXX</td><td>XXXX</td><td></td></tr><tr><td>Pneumocyte</td><td>*</td><td></td><td>XX*XXX</td><td>XXXXXX</td><td>X×××</td><td>9</td></tr><tr><td>Pancreatic</td><td>X</td><td></td><td>XX×XXX</td><td>X×××××</td><td colspan=2>X××*</td></tr><tr><td>Hepatocyte</td><td>X</td><td></td><td>XXXXXX</td><td>X×××××</td><td colspan=2>X××*</td></tr><tr><td>Innate lymphoid cell</td><td>*</td><td></td><td>XX×X×X</td><td>XX*XXX</td><td colspan=2>X×XX</td></tr><tr><td>Myeloid</td><td>X</td><td></td><td>XX×XXX</td><td>XX×XXX</td><td colspan=2>*×××</td></tr><tr><td>Platelet</td><td>X</td><td></td><td>XX××××</td><td>X×××××</td><td colspan=2>X××*</td></tr><tr><td>Adipocyte</td><td></td><td>0</td><td>XXXXXX</td><td>XXXXXX</td><td colspan=2>XXXX</td></tr><tr><td>Treg</td><td></td><td></td><td>XX×XXX</td><td>X××X×X</td><td colspan=2>X×XX</td></tr><tr><td>cDC</td><td>*</td><td>0</td><td>XX×XXX</td><td>X×××××</td><td colspan=2>X××X</td></tr><tr><td>Fibroblast</td><td></td><td>0</td><td>XXXXXX</td><td>XXXX×X</td><td colspan=2>0.05)XX×X</td></tr><tr><td>Stroma</td><td></td><td>0</td><td>X×××××</td><td>X××X×X</td><td colspan=2>X××X</td></tr><tr><td>TLS</td><td></td><td>0</td><td>XX×XXX</td><td>XXXXXX</td><td colspan=2>X××X</td></tr><tr><td>Stem</td><td>X</td><td>0</td><td>XXXXXX</td><td>XXXXXX</td><td colspan=2>XX×X</td></tr><tr><td>Reference</td><td>×</td><td>0</td><td>××××××</td><td>XXXXXX</td><td colspan=2>X××X</td></tr><tr><td>Cancer type</td><td>*</td><td>0</td><td>XXXXXX</td><td>XXXX×X</td><td colspan=2>X××X</td></tr><tr><td colspan=4>All cohorts (n = 1133) Significant counts Choueiri (n = 16)Miao (n = 17)Snyder (n = 21)Ravi-2 (n = 25)Zhao (n = 25)Hugo (n = 26)</td><td colspan=3>Freeman (n = 34)Allen (n =Kim (n = 45)Riaz (n = 51)Gide (n = 73)Rose (n = Ravi-1 (n = 102)Liu (n = 107)IMmotion150 (n = 165)IMVigor210 (n = 298)39)68</td></tr></table>

responders from non-responders across 16 cohorts using leave-one-cohort-out validation. Significant associations (p < 0.05) are marked with red asterisks; non-significant results with blue crosses. Statistical significance was assessed using a two-sided Mann-Whitney U test with no adjustment for multiple comparisons.

**Extended Data Fig. 1 | Analysis of COMPASS model concepts across cohorts and their association with treatment response.** (a) Overview of high-level TIME concepts organized into B cell, T/NK cell, myeloid, mesenchymal, and pathway/ function categories. (b) UMAP embedding of COMPASS concept representations using TCGA and ICI patients, demonstrating cross-population consistency. (c) Heatmap of statistical significance of TIME concepts for distinguishing

![](images/page_22_image_2.jpg)

b

![](images/page_22_chart_4.jpg)

Correlation of Cytotoxic Tcell score across different methods

Correlation between Cytotoxic Tcell and Exhausted Tcell scores across different methods

![](images/page_22_chart_7.jpg)

c

d

![](images/page_22_chart_10.jpg)

![](images/page_22_chart_11.jpg)

Correlation of Exhausted Tcell score across different methods

![](images/page_22_chart_13.jpg)

Extended Data Fig. 2 | Comparison of COMPASS with conventional gene set scoring methods. Comparison of COMPASS with conventional gene set scoring methods including geometric averaging and ssGSEA. (a) Conceptual comparison of scoring approaches. (b) Correlation between Cytotoxic T cell and Exhausted T

![](images/page_22_chart_15.jpg)

cell scores across methods. (c) Pairwise correlations of Cytotoxic T cell scores. (d) Pairwise correlations of Exhausted T cell scores. Correlation coefficients (r) and p-values were calculated using two-sided Pearson correlation with no adjustment for multiple comparisons.

a

![](images/page_23_image_3.jpg)

b

![](images/page_23_image_5.jpg)

C

![](images/page_23_image_7.jpg)

d

![](images/page_23_chart_9.jpg)

e

![](images/page_23_chart_11.jpg)

Extended Data Fig. 3 | Benchmarking COMPASS patient representation learning strategies. Benchmarking of COMPASS patient representation learning strategies under the LOCO evaluation setting. (a–c) Schematic of logistic regression pipelines using geometric mean, ssGSEA, and COMPASS-derived representations. (d) AUROC and (e) AUPRC across 16 ICI-treated

cohorts for granular (132 dimensions) and high-level (43 dimensions) concept representations. Data are presented as mean ± SEM across 16 cohorts with individual data points overlaid. Statistical significance assessed using two-sided paired Wilcoxon signed-rank tests with no adjustment for multiple comparisons $( ^ { * } \mathrm { p } < 0 . 0 5 , ^ { * * } \mathrm { p } < 0 . 0 1 , ^ { * * * } \mathrm { p } < 0 . 0 0 1 )$

![](images/page_24_image_2.jpg)

Extended Data Fig. 4 | Radar COMPASS profiles for PD-L1 expression and TMB level in the IMvigor210 cohort. Radar plots comparing COMPASS immune concept profiles across patient subgroups stratified by (a) PD-L1 immune cell

![](images/page_24_image_4.jpg)

score (IC2+ vs. IC0/1) and (b) tumor mutation burden (TMB-high ≥ 10 mut/Mb vs. TMB-low). The top 16 immune pathways and cell types are shown along radial axes, highlighting distinct immune characteristics between subgroups.

a

![](images/page_25_image_3.jpg)

Extended Data Fig. 5 | Heatmaps of COMPASS concept features and clinical annotations across four patient subgroups in the IMvigor210 cohort. Integrative heatmap of COMPASS concept scores across four patient subgroups: inflamed responders, non-inflamed responders, inflamed non-responders, and

strongly non-inflamed non-responders. (a) Heatmap of the top 16 COMPASS concept scores (Z-scores) with hierarchical clustering within each subgroup. (b) Patient-level annotations including COMPASS-predicted response probability, immune phenotype, and TMB level.

a

Patient SAM203dcf14f927, an immune-inflamed responder

![](images/page_26_image_4.jpg)

b

Patient SAM025b45c27e05, an immune-desert non-responder

![](images/page_26_image_7.jpg)

activation. (b) Immune-desert non-responder demonstrating minimal cytotoxic T cell activity. The interactive visualization tool is available at [www.immuno-compass.com](http://www.immuno-compass.com).

**Extended Data Fig. 6 | Zoomed-in views of personalized response maps for cytotoxic T cell activity.** Zoomed-in personalized response maps focusing on the Cytotoxic T cell concept for two IMvigor210 patients with contrasting phenotypes. (a) Immune-inflamed responder showing strong cytotoxic T cell

Extended Data Table 1 | Overview of immune checkpoint inhibitor (ICI) clinical cohorts

<table><tr><td>Group</td><td>Cohort</td><td>Cancer type</td><td>Patients (R/NR)</td><td>Reference</td><td>Data accession</td></tr><tr><td rowspan="5">Large cohorts (n = 672)</td><td>IMVigor210</td><td>BLCA</td><td>298 (68 / 230)</td><td>IMvigor210, Lancet, 201722</td><td>EGA:EGAS00001002556, IMvigor210CoreBiologies23</td></tr><tr><td>IMmotion150</td><td>KIRC</td><td>165 (48 / 117)</td><td>McDermott et al., Nat Med, 201835</td><td>EGA:EGAS00001002928</td></tr><tr><td>Liu</td><td>SKCM</td><td>107 (41 / 66)</td><td>Liu et al. Nat Med, 201943</td><td>dbGaP:phs000452.v3.p1</td></tr><tr><td>Ravi-1</td><td>LUAD</td><td>102 (38 / 64)</td><td>Ravi et al. Nat Genet, 202340</td><td>dbGaP:phs002822.v1.p1</td></tr><tr><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="6">Medium cohorts (n = 331)</td><td>Rose</td><td>BLCA</td><td>89 (16 / 73)</td><td>Rose et al. Br J Cancer, 202142</td><td>GEO:GSE176307</td></tr><tr><td>Gide</td><td>SKCM</td><td>73 (40 / 33)</td><td>Gide et al. Cancer Cell, 201944</td><td>ENA:PRJEB23709</td></tr><tr><td>Riaz</td><td>SKCM</td><td>51 (10 / 41)</td><td>Riaz et al. Cell, 2017⁶</td><td>BioProject:PRJNA356761</td></tr><tr><td>Kim</td><td>STAD</td><td>45 (12 / 33)</td><td>Kim et al. Nat Med, 201839</td><td>ENA:PRJEB25780</td></tr><tr><td>Van Allen</td><td>SKCM</td><td>39 (13 / 26)</td><td>Van Allen et al. Science, 201545</td><td>dbGaP:phs000452.v2.p1</td></tr><tr><td>Freeman</td><td>SKCM</td><td>34 (12 / 22)</td><td>Freeman et al. Cell Rep Med, 202247</td><td>dbGaP:phs002683.v1.p1</td></tr><tr><td rowspan="6">Small cohorts (n = 130)</td><td>Hugo</td><td>SKCM</td><td>26 (14 / 12)</td><td>Hugo et al. Cell, 201646</td><td>GEO:GSE78220</td></tr><tr><td>Zhao</td><td>GBM</td><td>25 (11 / 14)</td><td>Zhao et al. Nat Med, 201937</td><td>SRA:PRJNA482620</td></tr><tr><td>Ravi-2</td><td>LUSC</td><td>25 (8 / 17)</td><td>Ravi et al. Nat Genet, 202340</td><td>dbGaP:phs002822.v1.p1</td></tr><tr><td>Snyder</td><td>BLCA</td><td>21 (7 / 14)</td><td>Snyder et al. PLoS Med, 201741</td><td>Zenodo: 10.5281/zenodo.546110</td></tr><tr><td>Miao</td><td>KIRC</td><td>17 (5 / 12)</td><td>Miao et al. Science, 201838</td><td>dbGaP:phs001493.v1.p1</td></tr><tr><td>Choueiri</td><td>KIRC</td><td>16 (3 / 13)</td><td>Choueiri et al. Clin Can Res, 201636</td><td>CRI iAtlas data portal</td></tr><tr><td>Total</td><td>16 cohorts</td><td>7 types</td><td>1133 patients</td><td>15 studies</td><td></td></tr></table>

Sixteen cohorts comprising a total of 1,133 patients were used in our study, categorized based on size into large (greater than 100 patients), medium (30-100 patients), and small (less than 30 patients) groups. All RNA-seq transcript omics data listed in these cohorts are from pre-treatment samples. These cohorts span 7 cancer types: bladder cancer (BLCA), kidney cancer (KIRC), melanoma (SKCM), lung adenocarcinoma (LUAD), stomach adenocarcinoma (STAD), glioblastoma (GBM), and lung squamous cell carcinoma (LUSC). For each cohort, the number of patients, the number of responders (R) and non-responders (NR), accession IDs and references to the original studies are provided.

# natureportfolio

Corresponding author(s): Dr.Daniel Marbach; Dr. Marinka Zitnik

Last updated by author(s): May 9, 2026

## Reporting Summary

Nature Portfolio wishes to improve the reproducibility of the work that we publish. This form provides structure for consistency and transparency in reporting. For further information on Nature Portfolio policies, see our Editorial Policies and the Editorial Policy Checklist.

## Statistics

For all statistical analyses, confirm that the following items are present in the figure legend, table legend, main text, or Methods section.

n/a | Confirmed

The exact sample size (n) for each experimental group/condition, given as a discrete number and unit of measurement

A statement on whether measurements were taken from distinct samples or whether the same sample was measured repeatedly

The statistical test(s) used AND whether they are one- or two-sided X Only common tests should be described solely by name; describe more complex techniques in the Methods section

A description of all covariates tested

A description of any assumptions or corrections, such as tests of normality and adjustment for multiple comparisons

A full description of the statistical parameters including central tendency (e.g. means) or other basic estimates (e.g. regression coefficient) X AND variation (e.g. standard deviation) or associated estimates of uncertainty (e.g. confidence intervals)

Fr vhyesothesiststins, thetet stitc e.g. F,t, r) with confidence intervals, efect sizes, degrees of freedom and value noted

For Bayesian analysis, information on the choice of priors and Markov chain Monte Carlo settings

For hierarchical and complex designs, identification of the appropriate level for tests and full reporting of outcomes

Estimates of effect sizes (e.g. Cohen's d, Pearson's r), indicating how they were calculated

Our web collection on statistics for biologists contains articles on many of the points above.

## Software and code

Policy information about availability of computer code

Data collection

Data collection and preprocessing were performed using the following tools and packages. R packages: TCGAbiolinks (v2.35.4); IMvigor210CoreBiologies (v1.0.1); CRI iAtlas-App (https://github.com/CRI-iAtlas/iatlas-app). For Python-based preprocessing, we employed FastQC (v0.12.0), MultiQC (v1.28), and fastp (v0.24.0) for quality control and trimming. Additional tools included STAR (v2.7.11b) for RNA-seq alignment and rnanorm (v2.2.0) for expression normalization. An example implementation of the mRNA preprocessing pipeline is available at: https://github.com/mims-harvard/COMPASS-web/tree/main/mRNA\_pipeline.

Data analysis

The Python implementation of the model and the associated codebase for model training and evaluation are available at https://github.com/mims-harvard/COMPASS. Other Python packages used for data analysis: gseapy (v1.1.8), statannotations (v0.6.0), comut (v0.0.3), tidepy (v1.3.8), seaborn (v0.12.0), and scikit-learn (v1.6.1).

For manuscripts utilizing custom algorithms or software that are central to the research but not yet described in published literature, software must be made available to editors and reviewers. We strongly encourage code deposition in a community repository (e.g. GitHub). See the Nature Portfolio guidelines for submitting code & software for further information.

## Data

Policy information about availability of data

All manuscripts must include a data availability statement. This statement should provide the following information, where applicable

\- Accession codes, unique identifiers, or web links for publicly available datasets

\- A description of any restrictions on data availability

\- For clinical datasets or third party data, please ensure that the statement adheres to our policy

The pan-cancer TCGA datasets, including gene expression and mutation data, are available from the Genomic Data Commons data portal (https://portal.gdc.cancer.gov/, version 37). Clinical data for TCGA patients were obtained from publicly available sources. Datasets for the IMmotion150 (EGA: EGAS00001002928), IMvigor210 (EGA: EGAS00001002556), Choueiri, Zhao (SRA: PRJNA482620), Miao (dbGaP: phs001493.v1.p1), and Kim (ENA: PRJEB25780) cohorts are available via the Cancer Research Institute iAtlas (https://cri-iatlas.org/). The Ravi cohort 1 (LUAD) and cohort 2 (LUSC), part of the SU2C-MARK study, are available from dbGaP (phs002822.v1.p1). The Snyder cohort is hosted on Zenodo (https://doi.org/10.5281/zenodo.546110), and the Rose dataset is available on GEO (GSE176307).Melanoma cohorts include those from Liu (dbGaP: phs000452.v3.p1), Gide (ENA: PRJEB23709), Riaz (BioProject: PRJNA356761), Van Allen (dbGaP: phs000452.v3.p1), Hugo (GEO: GSE78220), and Freeman (MGH cohort, dbGaP: phs002683.v1.p1).Additional data, including patient metadata, gene annotations, cancer code mappings, and concept-level features, are available on the project website: https://www.immuno-compass.com/download.

## Research involving human participants, their data, or biological material

<table><tr><td colspan="2">Policy information about studies with human participants or human data. See also policy information about sex, gender (identity/presentation), and sexual orientationand race, ethnicity and racism</td></tr><tr><td>Reporting on sex and gender</td><td>As requested in Sex and Gender reporting, the study analyzes de-identified public transcriptomic datasets, including both male and female patients; sex was not a modeling variable of interest. Details are included in Supplementary Table S1</td></tr><tr><td>Reporting on race, ethnicity, or other socially relevant groupings</td><td>Not applicable (n/a). The study did not stratify or analyze patients based on race, ethnicity, or other social categories.</td></tr><tr><td>Population characteristics</td><td>Not applicable (n/a). No new participants were recruited; all data were obtained from previously published and publicly available cohorts.</td></tr><tr><td>Recruitment</td><td>Not applicable (n/a). No human subjects were recruited for this study.</td></tr><tr><td>Ethics oversight</td><td>Not applicable (n/a). The study used publicly available, de-identified datasets from prior studies. Ethical approvals and consent were handled by the original studies and their corresponding data repositories (e.g., TCGA, dbGaP, EGA, GEO).</td></tr></table>

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Field-specific reporting

Please select the one below that is the best fit for your research. If you are not sure, read the appropriate sections before making your selection.

Life sciences

Behavioural & social sciences

Ecological, evolutionary & environmental sciences

For a reference copy of the document with all sections, see nature.com/documents/nr-reporting-summary-flat.pdf

## Life sciences study design

All studies must disclose on these points even when the disclosure is negative.

| Sample size | No formal sample size calculation was performed. All available pre-treatment transcriptomic profiles with matched clinical response labels |
| --- | --- |
|  | from public datasets were included in the analysis. The aggregated sample size (n=1,133 patients) across 16 cohorts provides sufficient power for both training and evaluation of the model, as demonstrated by consistent performance across cross-validation and external testing. |
| Data exclusions Replication | Only pre-treatment tumor biopsy samples with available RNA-seq data were included. Post-treatment samples data were excluded. All key findings were validated using multiple independent cohorts. Model performance was evaluated through cross-cohort validation |
|  | strategies, including leave-one-cohort-out and cohort-to-cohort transfer settings. Replication was further supported by consistent trends observed across biologically distinct subgroups, such as cancer types and treatment regimens. All experiments were independently repeated three times using different random seeds to ensure stability and reproducibility. |
| Randomization | Not applicable (n/a). |
| Blinding | Not applicable (n/a). |

## Reporting for specific materials, systems and methods

We require information from authors about some types of materials, experimental systems and methods used in many studies. Here, indicate whether each material, system or method listed is relevant to your study. If you are not sure if a list item applies to your research, read the appropriate section before selecting a response.

| n/a | Involved in the study | n/a | Involved in the study |
| --- | --- | --- | --- |
| X | Antibodies | ChlP-seq |  |
| ć | Eukaryotic cell lines |  |  |
|  | Palaeontology and archaeology | X | Flow cytometry MRI-based neuroimaging |
|  |  |  |  |
|  | Animals and other organisms |  |  |
| X | X Clinical data |  |  |
| X | Dual use research of concern |  |  |
|  | Plants |  |  |

## Clinical data

Policy information about clinical studies

All manuscripts should comply with the ICMJE guidelines for publication of clinical research and a completed CONSORT checklist must be included with all submissions.

| Clinical trial registration | This is not a clinical trial. |
| --- | --- |
| Study protocol | n/a |
| Data collection | n/a |
| Outcomes | n/a |

## Plants

| Seed stocks | n/a |
| --- | --- |
| Novel plant genotypes | n/a |
|  |  |
|  |  |
| Authentication | n/a |
|  |  |