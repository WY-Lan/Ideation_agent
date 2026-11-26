**Article**

[https://doi.org/10.1038/s41591-026-04566-5](https://doi.org/10.1038/s41591-026-04566-5)

# Histological aging signatures for monitoring tissue-specific aging and disease

Received: 26 February 2025

Accepted: 7 July 2026

Published online: 14 August 2026

Q Check for updates

**A list of authors and their affiliations appears at the end of the paper**

Aging is the primary risk factor for chronic disease and is characterized by profound structural and architectural remodeling of human tissues. Here, we present a comprehensive assessment of these changes using 25,712 whole-slide histopathological images from 40 tissue types across 983 individuals in the Genotype-Tissue Expression cohort. By leveraging deep learning, we quantified nuanced morphological alterations to develop ‘tissue clocks’, predictors of biological age that reflect tissue structural integrity and physiological fitness. These clocks correlate with established aging markers, such as telomere attrition, subclinical pathologies and comorbidities. Through a systematic evaluation of biological aging rates across organs, we identified associations of tissue-specific age acceleration with demographic, lifestyle and medical factors, highlighting potentially modifiable risk factors that affect tissue aging. Furthermore, by integrating paired histology and transcriptomic data, we developed a strategy to predict tissue-specific age gaps directly from blood samples. We validated this approach by identifying disease-relevant organ aging across independent cohorts for eight prevalent diseases, including Alzheimer’s disease, stroke and Crohn’s disease. This work positions tissue architecture as a critical integrator of molecular and cellular changes over the course of aging, demonstrates that histopathological imaging provides a robust framework for monitoring tissue-specific aging and offers a scalable foundation for understanding organ-level physiological decline in health and disease.

Aging is a fundamental biological process with far-reaching implications for human health and disease<sup>1</sup>. Despite its inevitability, the mechanisms underlying aging and the resulting age-related changes display striking diversity across tissues<sup>2,3</sup>. This heterogeneity presents a considerable challenge in elucidating the pathways through which aging influences the decline in tissue function and disease onset. Contributions from evolutionary biology<sup>4–6</sup>, cellular biology and molecular genetics<sup>7–9</sup> have enriched our understanding of the genetic and environmental factors that influence the human body throughout the lifespan. However, translating these insights into a coherent understanding of the aging process, which is associated with changes in physiological function at the organism level, remains a considerable challenge<sup>10–12</sup>.

Research into human aging has historically faced several limitations. Animal models, despite their value, fall short of capturing the complexity of human aging due to physiological and lifespan differences, as well as divergent environmental exposures<sup>13,14</sup>. Longitudinal studies in humans tend to focus on readily accessible organs<sup>15,16</sup>, which may overlook the full spectrum of aging in the body. Moreover, the current predominant focus on the cellular and molecular aspects of aging<sup>17</sup>, although essential, may neglect the intricate interplay between cellular, microanatomical and organ- and organism-level changes throughout the human lifespan. Furthermore, researching aging in humans has the added challenge of distinguishing pathological alterations<sup>18</sup> from the normative aging process, making it difficult to pinpoint the initiation processes of age-related diseases.

To address these challenges, it is imperative to move beyond a gene or cell focus, to a holistic view of the aging organism<sup>19</sup>. Deep learning<sup>20</sup> has greatly advanced our ability to quantify and understand tissue morphological and architectural patterns<sup>21,22</sup> and detect and classify diseases<sup>23,24</sup>. Here, we use a systematic approach to probe the interplay between aging and tissue architecture in humans and its connection to pathology, illuminating the complex relationship between tissue-specific aging patterns and their implications across the human body.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">e-mail: [arendeiro@cemm.oeaw.ac.at](mailto:arendeiro@cemm.oeaw.ac.at)</span></small>

a Healthy tissue, multiple tissues per individual

![](images/page_1_image_3.jpg)

![](images/page_1_image_4.jpg)

c

![](images/page_1_image_6.jpg)

d

![](images/page_1_chart_8.jpg)

![](images/page_1_chart_9.jpg)

![](images/page_1_chart_10.jpg)

![](images/page_1_chart_11.jpg)

![](images/page_1_chart_12.jpg)

Fig. 1 | Assessment of biological age and pathological alterations in human tissues via histopathology. a, Overview of the cohort tissue collection approach in the GTEx project, which spans 29 organs and 40 tissues from 983 individuals; K, thousand; M, million. b, Image processing workflow for WSIs, illustrating the transformation of raw image data into a structured feature set for quantitative analysis. c, Uniform manifold approximation and projection (UMAP) visualization of the processed image data for each WSI, with samples color coded by organ type (left) and age (right). d, Illustration of the performance of a ‘tissue clock’ for the aorta, which produces an estimate of biological age from WSI

## Results

**Aging strongly affects healthy tissue architecture in humans** To study the impact of aging on tissue structure in humans, we used large-scale whole-slide histopathological images (WSIs) from 983 individuals in the Genotype-Tissue Expression (GTEx) project<sup>25–27</sup> (Fig. 1a). The individuals profiled in this cohort died primarily from accidents, suicide or natural death, with ages ranging from 20 to 70 years (mean of 52.77 years; Supplementary Fig. 1a and Supplementary Table 1). Tissue was collected under a rapid autopsy protocol from a total of 40 different tissues in 29 organs, making up 25,713 WSIs (Supplementary Fig. 1b–e), which have been reviewed by pathologists and include a description of subclinical levels of pathology (Supplementary Fig. 1f–h), with demographic, lifestyle and clinical information also available (Supplementary Fig. 1i).

![](images/page_1_chart_17.jpg)

![](images/page_1_chart_18.jpg)

features. e,f, Scatter plot of chronological age and age gap for the cerebellum (e) and aorta (f), illustrating morphological changes associated with chronological and biological age; extreme age gaps are visibly associated with pathological alterations. g, Comparison of performance and enrichment metrics across foundation models for pathology; lower error and higher remaining metrics indicate increased performance. h, Validation of tissue clocks in independent cohorts of brain (n = 70), lung (n = 40) and skin (n = 185) tissues. The shaded area represents the 95% confidence interval of the regression line.

Modern artificial intelligence vision models are powerful extractors of deep features from images (Fig. 1b) that can then be linked to information such as clinical outcomes<sup>21–24</sup>. For our aim, to numerically quantify the morphological features in these WSIs, we first fine-tuned vision models on a set balanced for tissue, sex and age brackets (Extended Data Fig. 1a, b) and then used them to extract a feature vector representing the morphological features of the WSI (Extended Data Fig. 1c). We observed that these features were well reflective of WSI tissue identity even in pretrained models without fine-tuning (Extended Data Fig. 1c), but fine-tuning provided better separation (Extended Data Fig. 1d). More importantly, we found that deep learning morphological features also provided information on individual-level covariates, such as age, even though they were not fine-tuned for that task (Fig. 1c and Extended Data Fig. 1d–h). Indeed, we found that age was the strongest factor driving variation across tissues (Supplementary Fig. 2), highlighting the influence of aging on tissue structure throughout the human lifespan.

## Tissue clocks predict biological, pathological and clinical factors associated with age

Building on the observation that age has a marked imprint on tissue structure, we sought to develop ‘tissue clocks’, which are tissue image-based predictors of biological age, building on the concept first introduced with DNA methylation<sup>28</sup>. To accomplish this, we trained regression models to predict the chronological age of each individual from the morphological features of the WSI in a cross-validated manner and observed the deviation of the predicted age from the known chronological age, that is, an age gap (Fig. 1d). This gap, in DNA methylation data, has been associated with several age-related diseases, such as Alzheimer’s<sup>29</sup>, Parkinson’s<sup>30</sup> and Huntington’s<sup>31</sup> diseases, amyotrophic lateral sclerosis<sup>32</sup> and all-cause mortality<sup>33</sup>. We used the model predictions to assess their performance and found an average mean absolute error (MAE) of 4.88 years across all tissues and a coefficient of determination of 0.69 (Extended Data Fig. 2 and Supplementary Table 2). We also assessed the model robustness by shuffling the ages across individuals and observed no evidence of overfitting; however, 4 of 40 clocks were underpowered, as fewer than 100 samples were available for these tissues (Extended Data Fig. 2a–c and Supplementary Table 2).

To understand the biological relevance of the tissue-based prediction of age and the value of the inferred age gaps, we leveraged telomere length measurements from the same tissues and individuals, available for 6,197 samples (25.2%)<sup>34</sup>. We observed that, as with chronological age, there was an overall decrease in telomere length with biological age (Supplementary Fig. 3a,b). However, this trend was stronger in terms of biological age, as determined through tissue analysis, than for chronological age and was still present in the estimated age gaps (Supplementary Fig. 3a–e). This correlation was particularly pronounced for tissues such as the esophagus, stomach, kidney, prostate and pancreas (Supplementary Fig. 3c,d). Furthermore, by leveraging the annotations of subclinical levels of pathology from the same samples, we observed an enrichment of greater age gaps in samples with more pathology, which was concordant across most pathologies and, importantly, was greater in tissue-driven estimation of biological age than in chronological age alone (Supplementary Fig. 4a,b); for example, both were enriched in artery calcification. However, age gaps also recovered enrichment in pathological features not particularly present in chronological age, such as muscle atrophy (Supplementary Fig. 4c,d). Confirming the observations that higher age gaps are associated with tissue-specific pathology, we visually confirmed that WSIs with higher age gaps acquired noticeable changes in tissue-specific pathology (Fig. 1e,f). For example, independent of chronological age, cerebellar samples with greater age gaps presented discoloration associated with the loss of myelin and ischemic changes (Fig. 1e), whereas in the aorta, samples with higher age gaps presented thickening of the wall and disruption of integrity associated with atherosclerosis and other vascular disorders (Fig. 1f).

To assess the generalization of our tissue-based predictors of biological age, we used 7 classical deep learning models and 18 foundation models for pathology in feature extraction, building predictors from them (Fig. 1g, Supplementary Fig. 5 and Extended Data Fig. 3). The classical models, which were never trained on tissue images, showed predictive power but were not on par with our model (Extended Data Fig. 3a; mean MAE across organs and models of 8.67), whereas the performance of foundation models was more comparable to our own model (Extended Data Fig. 3b; mean MAE across organs and models of 5.74). However, the age gaps inferred by all types of models also showed significant associations with shorter telomeres and increases in comorbidities (Extended Data Fig. 3b–d). We also showed that models with markedly different architectures, such as graph neural networks (GNNs) with attention mechanisms, can learn to predict biological age (Supplementary Fig. 6a), with the advantage that their attention maps can be used to further locate areas in tissue most associated with biological aging (Supplementary Fig. 6b). We noted that a subset of the foundation models were pretrained on datasets that include GTEx histopathological images, which could favor their internal performance. To address this, we validated the histological predictors in external cohorts of brain (n = 70), lung (n = 40) and skin (n = 185) donors (Supplementary Table 3) by applying tissue clocks trained on the GTEx cohort to their histopathological images. In these cohorts, GTEx clocks predicted biological age with specificity depending on the tissue they were trained in (Pearson correlation coefficients of 0.56, 0.76 and 0.46 for brain, lung and skin, respectively; Fig. 1h, Extended Data Fig. 4 and Supplementary Table 4). In these external cohorts, we also evaluated the ability of multiple regressors to generalize (Supplementary Fig. 7) and found that both regularized linear models, as well as ensemble methods, performed comparably, but were superior to deep learning or unregularized models. Finally, to assess whether the estimated age gaps were meaningful, we compared them to biological age and age gap estimates derived from DNA methylation in the lung cohort and observed good agreement (Pearson correlation coefficient from 0.3 to 0.47 depending on the DNA methylation clock; Extended Data Fig. 5).

## Histological and molecular interpretation of tissue aging

To characterize the histopathological features associated with the aging of tissues more systematically, we leveraged a pretrained self-contrasting multimodal model trained on many pathological images and their natural language descriptions<sup>35</sup> (Fig. 2a). With this model, we queried the similarity of each image to a set of histological and pathological terms (n = 150), generating a highly interpretable numerical vector to further describe the images. The histological text terms showed high organ- and tissue-specific enrichment, with terms such as ‘adipose tissue’ high in breast tissue and visceral and subcutaneous adipose tissue or ‘neurons’ in the brain (Fig. 2b and Extended Data Fig. 6a). We then characterized the association of each term with aging in each organ (Extended Data Fig. 6b,c) and found that terms such as atrophy, microvascular rarefaction and fibrosis increased across multiple organs, whereas the most common reduction in text terms across organs was related to the epithelium and hyperplasia (Fig. 2c). In addition to these common trends across organs, we also found some more specific trends in certain organs, such as fat infiltration in skeletal muscle (Fig. 2d), which we could confirm visually. Similarly, we also visually confirmed additional associations, such as microvascular rarefaction in the uterus (Fig. 2e) and peripheral nerve atrophy (Fig. 2f). Finally, we verified using another vision-language model<sup>36</sup> that there was no systematic bias for terms that were changing with age to be specific to one model or the other (Supplementary Fig. 8). These findings support our deep learning-driven analysis of tissue and enable a histological interpretation of age-associated changes in healthy tissue at a large scale.

To further interpret the observed morphological insights, we leveraged paired samples from the same tissues in the same donors in the GTEx project. First, we sought to understand the relationship between estimates of biological age derived from DNA methylation<sup>28,37–41</sup> and those derived from histological images (tissue clocks; Extended Data Fig. 7). In the GTEx cohort, 987 samples from 8 tissues had available DNA methylation data<sup>42</sup>, which we used to derive a range of biological age estimates via established biological age clocks (Extended Data Fig. 7a,b). In a systematic comparison of 28 DNA methylation clocks and 19 histological clocks on the same GTEx donors (Extended Data Fig. 8 and Supplementary Table 5), we found that neither modality was uniformly superior across biologically relevant outcomes. For comorbidity burden, histological age gaps showed more consistent associations (89% and 79% of models significant in the colon and lung, respectively) than DNA methylation clocks (7% and 50%), with greater directional consistency and narrower confidence intervals. For telomere length, DNA methylation clocks performed comparably or better (18% and 43% significant in the colon and lung, respectively) than histological clocks (0% and 37%). For tissue pathologies, both modalities performed comparably in the lung (47% versus 25%), whereas neither achieved robust associations in the colon. Histology- and DNA methylation-derived age gap estimates showed no direct agreement (Pearson correlation coefficient of 0.09; Extended Data Fig. 7e–g), consistent with the two modalities capturing partially overlapping but distinct dimensions of the aging process.

![](images/page_3_image_2.jpg)

d

Fig. 2 | Characterization of age-associated changes in tissue using visionlanguage models. a, Representation of the strategy for querying text-image multimodal pathological models; a pretrained model is used to embed text terms, and the similarity of each term to images is measured, followed by the investigation of text terms whose similarity changes with age in the images. b, Illustration of histological text terms characterizing various organs using the

Second, leveraging over 17,000 matched bulk RNA-sequencing (RNA-seq) samples, we investigated how gene expression changes with chronological age and histologically derived biological age (Fig. 3). We used regularized regression models to associate the expression of all genes with varying degrees of deviation from chronological age in the same samples (Fig. 3a). We observed that many more genes were associated with changes in chronological age than with age gaps (thousands versus hundreds; Supplementary Fig. 9c–e) but that the degree of association was not necessarily driven by the performance of the tissue clock or sample size (Supplementary Fig. 9c), suggesting that tissue-specific factors may also affect biological age. We found that genes associated with tissue-specific age gaps were overall also tissue-specific (Fig. 3b and Supplementary Fig. 9f) but also included genes not usually expressed in the tissue. For example, we detected the upregulation of EYA transcriptional coactivator and phosphatase 4 (EYA4) in adipose tissue during aging (Fig. 3c), which is usually restricted to the muscle, tongue and brain and was previously associated with hearing loss<sup>43</sup>. Insulin-like growth factor binding protein 2 (IGFBP2), which is usually restricted to the liver, pancreas and stomach and promotes oncogenic processes, was also found to be upregulated in the adrenal gland with increasing age (Fig. 3c). These gene expression profiles offer potential biomarkers for aging and highlight the kind of gene-specific shifts that may contribute to the aging process.

![](images/page_3_image_7.jpg)

UMAP representation from Fig. 1c. c, Heat map showing the most commonly changing text terms colored according to the magnitude and direction of change for each organ. d–f, Examples of text terms with changes associated with age (left), with example tissue sections (right); scale bars, 500 µm and 50 µm (insets). The shaded area represents the 95% confidence interval of the regression line.

To study how transcriptional pathways and signatures are altered with aging, we leveraged the Hallmark pathways from the molecular signatures database (MSigDB; Supplementary Fig. 10 and Supplementary Table 6). The most common significantly upregulated pathways were related to apoptosis and inflammation, whereas the downregulated pathways were most related to metabolism (Supplementary Fig. 10b,c). We also observed that among extracellular matrix/matrisome genes, the group of structural collagens was the most downregulated, followed by the basement membrane proteins, whereas elastic fiber components were the most upregulated (Supplementary Fig. 11). However, each organ showed specific changes, likely related to its specific physiological function (Fig. 3d and Supplementary Figs. 10b,c and 11d,e). When analyzing these data, we observed that changes with biological age were consistently stronger than those with chronological age, regardless of direction (Fig. 3e). Pathways such as p53 signaling, cellular senescence, senescence-associated secretory phenotype, hypoxia, genomic instability and TNF signaling were upregulated with both measures of age but more strongly with biological age. Conversely, the mitotic spindle, G2M checkpoint, adipogenesis, peroxisome and oxidative phosphorylation pathways showed greater downregulation. On average, the slope between biological and chronological age was 1.26 (compared to the expectation of 0), indicating that histologically derived biological age captured a greater degree of transcriptional dysregulation and provided a refined view of the molecular–morphological interplay in aging.

a

![](images/page_4_chart_3.jpg)

c

b

![](images/page_4_chart_6.jpg)

![](images/page_4_chart_7.jpg)

d

![](images/page_4_chart_9.jpg)

e

![](images/page_4_chart_11.jpg)

![](images/page_4_chart_12.jpg)

Fig. 3 | Transcriptional changes associated with tissue aging. a, Schematic representation of the approach for the integration of histological and gene expression data to determine gene associations with age gaps; genes whose expression changes in coordination with age gaps are identified via linear regression. b, Expression of genes associated with age gaps across multiple tissue samples, clustered by expression values. c, Examples showing the association of gene expression with chronological age (left) or age gap (right). The shaded area represents the 95% confidence interval of the regression line. d, Examples of signaling pathways associated with age in different tissues. The sign and

magnitude of the enrichment are given by the signed odds ratio, and pathways whose association with age is statistically significant are indicated with an asterisk $(^{*}P < 0.05)$ hypergeometric enrichment test, Benjamini–Hochberg false discovery rate-adjusted); IFN, interferon; S. intestin, small intestine. e, The mean amount of change (x axis) in each transcriptional signature (y axis) across organs is illustrated for chronological age (blue) and histologically derived biological age (orange). The distribution of absolute differences between chronological and biological ages is displayed as an inset, determined using a two-sided Wilcoxon test.

## Demographic and clinical factors modulating tissue-specific aging

The morphological and molecular analyses above captured the general landscape of aging across human tissues, yet aging unfolds differently across individuals. To understand what drives this heterogeneity, we investigated patterns of coordinated and discordant aging across tissues and their association with demographic and clinical variables. By leveraging age gaps estimated for various tissues from the same individual (Fig. 4a), we identified several patterns of cross-tissue aging within individuals: consistently below-average age gaps across tissues (‘resilient agers’), consistently average age gaps (‘average agers’), single- and multiple-tissue agers (one or a few tissues with greater age than others) and a group of individuals who consistently demonstrated greater predicted age gaps in most tissues (‘systemic agers’). To visualize the pattern of aging across many individuals, we focused on a set of 303 individuals with greater than average age gaps in at least one tissue and identified various groups of individuals on the basis of their internal organ synchronicity in aging rates (Fig. 4b). We observed that most individuals with at least one high age gap tended to have several organs with large age gaps (Fig. 4b, pan-tissue cluster). However, we detected several individuals with one particularly prominently aged organ, such as the heart, lung or stomach (Fig. 4c).

To provide an overview of the landscape of factors potentially underlying a specific deviation in the aging of one organ compared to others among the 983 individuals, we devised a strategy to associate tissue-specific age gaps with demographic, clinical and lifestyle variables<sup>25–27</sup>. This analysis sought to characterize broad association patterns across tissues, serving as an exploratory framework rather than a formal test of specific hypotheses. These included 184 variables, from which we identified 80 that were recurrent enough to assess in light of the tissue-specific age gaps (Supplementary Fig. 1i). We discovered that, by and large, most factors tended to affect several or most tissues (Fig. 4d and Extended Data Fig. 9a,b) but also revealed several associations that were tissue and sex specific. One of the most prominent observations was the association of renal failure with accelerated aging across several tissues (Fig. 4d). Interestingly, the strongest association was not found in the kidney but was detected in tissues such as adipose tissue, pituitary, spleen and tibial nerve tissue (Fig. 4e). In women, the association between tibial nerve aging and kidney failure could be related to the fact that more than 90% of individuals with chronic kidney disease who undergo dialysis suffer from peripheral neuropathy<sup>44</sup>. With respect to variations across tissues, we confirmed several known associations, such as chronic respiratory disease most prominently affecting deviations in lung tissue biological age from chronological age<sup>45</sup> (Fig. 4d), type 2 diabetes associated with pancreatic aging<sup>46</sup> (Fig. 4d,e), heart disease associated with adipose tissue aging<sup>47</sup> (Fig. 4d) and the effects of steroid use on the spleen<sup>48</sup> (Fig. 4d). However, we also found other less well-known associations that have not yet been linked to an explicit morphological manifestation of the aging process, such as higher rates of aging in the cerebellum associated with unexplained seizures<sup>49</sup> (Fig. 4d) or accelerated prostate aging and hypertension in men (Extended Data Fig. 9b), even though there are reports that link hypertension with prostate hyperplasia<sup>50,51</sup>.

b

![](images/page_5_chart_3.jpg)

![](images/page_5_image_4.jpg)

c

![](images/page_5_image_6.jpg)

Individual with largest age gap in tissue All other individuals

![](images/page_5_image_8.jpg)

![](images/page_5_chart_9.jpg)

Fig. 4 | Diversity of aging within and between individuals. a, Age gaps for tissues from GTEx donors showing five different patterns of aging. Each row indicates a different donor. b,c, UMAP plots demonstrating the variation in age gaps across tissues for each individual. Individuals are colored according to the pattern of intertissue variation during aging (b) or according to the tissue with the largest age gap (c). d, Associations of various demographic, clinical and lifestyle factors with tissue-specific age differences. Boxes highlight known associations, are

![](images/page_5_chart_11.jpg)

![](images/page_5_chart_12.jpg)

![](images/page_5_chart_13.jpg)

![](images/page_5_chart_15.jpg)

![](images/page_5_chart_16.jpg)

highlighted in e or are described in the text. No statistical testing was performed; GEJ, gastroesophageal junction; HBcAB, hepatitis B core antibody; HCV Ab, antibodies to hepatitis C virus; TB, tuberculosis. e, Histograms comparing inferred tissue-specific age gaps depending on clinical factors. Individuals with a trait showed higher age gaps than those without it. The mean age gap and sample size are indicated.

![](images/page_6_image_0.jpg)

![](images/page_6_image_3.jpg)

![](images/page_6_image_4.jpg)

![](images/page_6_chart_5.jpg)

![](images/page_6_chart_6.jpg)

d

![](images/page_6_chart_8.jpg)

e

Fig. 5 | Prediction and validation of tissue age gaps from gene expression in blood. a, Overview of the strategy to predict tissue-specific age gaps from blood (top) and composition of the nine independent cohorts used to validate the blood-based tissue-specific clocks (bottom). Gene expression from peripheral blood mononuclear cells was used to predict the image-based tissue-specific age gap independently for each tissue type in GTEx. The trained models were then applied to independent cohorts for which only blood samples were available. b, Diffusion map showing the age gaps estimated from blood for 1,205 samples in the nine independent cohorts. c, Volcano plot showing the association of age gaps with pairs of diseases and organs. Analyses were performed using a one-

sided t-test, with a Benjamini–Hochberg false discovery rate-adjusted P value; CF, cystic fibrosis. d, Heat map of mean age gaps for different organs from healthy individuals and individuals with different diseases. Significant associations are highlighted with asterisks (\*P < 1 × 10<sup>−5</sup> and \*\*P < 1 × 10<sup>−8</sup>, determined using a onesided t-test with a Benjamini–Hochberg false discovery rate-adjusted P value). e, Examples of significant differences in organ age gaps between groups. The center black line represents the median, box limits represent the 25th and 75th percentiles, and whiskers extend to 1.5× the interquartile range. The individual points represent outliers. Analyses were performed using a one-sided t-test with Benjamini–Hochberg false discovery rate-adjusted P values.

## Blood-based prediction of tissue-specific age gaps

Given that gene expression could be associated with tissue-specific biological age derived from images (Fig. 2) and that aging is reflected in a systemic manner in many individuals (Fig. 4), we aimed to develop a predictor of tissue-specific biological age (driven by morphological features in tissue) from gene expression samples of blood in the GTEx cohort (Fig. 5a). We also derived a ‘systemic’ age gap for each donor, which is the mean of all age gaps across tissues. By linking blood-based gene expression profiles with the histology-derived tissue-specific age gaps of the same individuals, we were able to derive blood-based predictors of tissue age gaps across tissues. We observed good performance in the prediction of age gaps from blood (Extended Data Fig. 10a,b), particularly for the systemic age gap, gastrointestinal tract and spleen. Finally, we observed that the predicted age gaps from blood were negatively associated with telomere length in tissue and highly enriched at the level of pathologies across all tissues of an individual (Extended Data Fig. 10c–e). When we analyzed the genes underlying the predictive process, we found several genes not known to be expressed in blood to be among the top predictors of tissue-specific age gaps (Supplementary Fig. 12). For example, junction plakoglobin (JUP) is expressed in glandular and epithelial cells and has the strongest association with the small intestine, skin and adipose tissue, as well as with systemic predictors. Similarly, the expression of keratin 5 (KRT5) in the blood, which is traditionally a marker of basal epithelial cells, had the strongest association with all genes predicting pancreas age gaps.

To validate the blood-based tissue-specific predictors, we leveraged the large-scale repository of harmonized gene expression and sample metadata ARCHS4 (ref. 52) to find blood samples of healthy individuals (n = 577) or those with one of seven chronic diseases (n = 628): systemic lupus erythematosus, Crohn’s disease, diabetes, cystic fibrosis, ulcerative colitis, vasculitis or Alzheimer’s disease (Fig. 5a). As a control, we also included individuals with stroke, representing an acute medical event specifically affecting the brain. We then predicted tissue-specific age gaps based on the coefficients derived from the GTEx cohort and observed that although there was no relationship with sample size, they were distinct for each disease group (Supplementary Fig. 13a–c). Joint analysis of age-gap predictions across all organs revealed that samples were distributed along two axes, with disease entities forming distinct zones (Fig. 5b and Supplementary Fig. 13d,e). One axis showed a transition from healthy samples with near-zero age gaps to samples from various diseases with higher gaps, whereas the second axis reflected increasing age gaps in multiple organs, particularly in the heart, adipose tissue and gastrointestinal tract. Samples from individuals with stroke and individuals with cystic fibrosis had especially high age gaps in the brain and kidney, respectively (Fig. 5b). Statistical testing confirmed significant associations between diseases and elevated tissue-specific age gaps (Fig. 5c,d and Supplementary Fig. 13f).

Notably, individuals with stroke showed the most pronounced age-gap deviation specifically in the brain (Fig. 5c–e), in alignment with the affected tissue in this acute event. Moreover, all seven chronic diseases were significantly associated with tissue-specific accelerated aging in at least one organ (Fig. 5d). For example, Crohn’s disease was associated with increased predicted age gaps in the gastrointestinal tract (esophagus, stomach, small intestine and colon), whereas vasculitis exhibited higher age gaps in the kidney, liver and heart (Fig. 5e), which are highly vascularized organs and primary targets of inflammatory processes in this disease. In some diseases, fewer and milder but specific associations were detected; for example, the brain was the only organ with significantly higher age gaps in Alzheimer’s disease (Fig. 5d). Interestingly, we also found associations of age gaps with organs that are not the primary site of disease action. These associations could be revealing of how treatment of a primary condition may affect other organs<sup>53</sup>, as detected by significantly higher age gaps for individuals with stroke in the kidney and liver, or of secondary effects of disease, such as changes in the brain due to chronic hypoxia in cystic fibrosis<sup>54</sup>, for which we also detected significantly higher age gaps than healthy individuals (Fig. 5e). Leveraging a subset of blood samples for which the chronological age of the donors was available, we could also verify that the inferred age gaps from blood were not associated with chronological age (Supplementary Fig. 14). Finally, to assess the potential clinical utility of blood-based tissue-specific age gaps in detecting disease, we evaluated the performance of thresholded age gaps (Supplementary Fig. 15). The models demonstrated moderate to strong classification performance, as assessed by the area under the receiver operating characteristic curve, and positive predictive values above 0.3 in several cases suggested potential applicability for population-level screening.

Overall, this approach demonstrates the feasibility of inferring tissue-specific biological age and disease-related aging signatures from minimally invasive blood samples, underscoring its potential utility in early disease detection and monitoring aging in clinical settings.

## Discussion

This study presents a comprehensive analysis of human aging from the perspective of tissue histology, highlighting the complexities of tissue-specific age variation across tissues and within individuals. The use of GTEx project data has provided an unprecedented view of the histopathological hallmarks of aging in healthy tissue or tissue with subclinical pathology and, at the same time, has enabled us to correlate tissue-specific aging phenotypes with molecular data and demographic and clinical factors.

The morphological assessment of tissue underscored the profound impact of aging on tissue architecture. Despite the commonality of aging as a universal process, we revealed a multitude of factors modulating it and a remarkable variation in the rates of aging across tissues during the human lifespan. The development of ‘tissue clocks stands, therefore, as a pivotal advance, following the paradigm first established with DNA methylation studies<sup>28,37–41</sup> and continuing to be developed through new generations of clocks<sup>55,56</sup>, while bringing a highly tissue- and organ-specific context that is deeply connected to physiological fitness. Through validation in independent cohorts of histopathological images and multiple types of models, we also demonstrated that the tissue-based imprints of biological aging are a general feature of human tissue and are transferable across cohorts.

The generalizability of image-based predictors across institutions remains an important consideration. Unlike molecular assays, where standardized protocols yield comparable readouts across laboratories, histopathological images are subject to variation in staining, scanner optics and tissue preparation, a challenge broadly recognized in computational pathology<sup>57,58</sup>. In our external validation, tissue-matched clocks consistently outperformed mismatched clocks across all calibration metrics (Bland–Altman bias, limits of agreement and calibration slope), confirming tissue specificity of the aging signal. Performance varied across cohorts (Pearson correlation coefficients of 0.46, 0.56 and 0.76 for the skin, brain and lung, respectively), with calibration slopes below 1.0 reflecting the regression-to-the-mean compression expected under domain shift. We also found that regularized linear models, ensemble methods and kernel-based approaches all generalized comparably well to independent data, whereas neural network-based regressors showed substantially worse external performance, consistent with recent observations in biomedical age prediction in other modalities<sup>59</sup>. These findings indicate that, although the tissue-specific aging signal is robust and reproducible across some model architectures, broader deployment will benefit from careful selection of the most generalizable models for the task, harmonization of imaging protocols and domain adaptation strategies<sup>60</sup>.

Leveraging the largest dataset of paired histological images, RNA-seq and DNA methylation data from noncancerous tissue and multimodal deep learning models, we systematically characterized the histological features of tissue aging and identified loss of epithelial proliferation and an increase in tissue atrophy, microvascular rarefaction and fibrosis as some of the most common aging features across organs. The observation that changes in pathways and transcriptional signatures were more strongly recovered with histologically derived biological age than with chronological age suggests that histological analysis captures a more pronounced molecular aging signal, potentially reflecting the cumulative burden of microanatomical alterations to tissue that are not fully accounted for by intrinsic cellular changes alone. We observed agreement between the age estimates derived from DNA methylation and histology only in biological age, although both methods resulted in low errors and associations of age gaps with pathological features. Moreover, it is noteworthy that histological measures of biological age and its gap with chronological age align with telomere attrition rates, particularly in tissues of the gastrointestinal tract, lung, pancreas and kidney. Although agreement between epigenetic aging clocks can be fairly low<sup>61</sup>, the lack of agreement we observed between tissue clocks and DNA methylation estimates in GTEx data likely reflects both biological and technical factors. Biologically, DNA methylation clocks leverage the accumulation of stochastic changes in DNA<sup>62</sup>, whereas tissue morphology is conditioned by physiological and external factors that diverge from those driving epigenetic drift. Technically, the GTEx DNA methylation and histopathological data were not necessarily derived from the same tissue blocks, and the pre-dominantly healthy GTEx donors provided limited dynamic range in age-gap estimates, reducing the power to detect cross-modal agreement. Consistent with this interpretation, in our lung validation cohort, where both modalities were profiled from the same tissue blocks and donors spanned a wider range of physiological states, we observed good agreement between histological and epigenetic age estimates (Pearson correlation coefficient from 0.3 to 0.47 depending on the clock).

With the increasing efforts of large-scale histopathological<sup>63</sup> repositories providing an avenue for the large-scale validation of tissue clocks, it is conceivable that they may be applicable in tissues with routine sampling, such as during colonoscopy. However, physiologically relevant, tissue image-based clocks have the disadvantage of requiring the invasive procurement of tissue. In the search for accurate biomarkers of aging, noninvasive or minimally invasive methods, such as thermal facial imaging<sup>64</sup> or plasma proteomics, are desirable. The latter has recently shown the ability to make organ-specific inferences by making assumptions about the origin of circulating proteins in plasma<sup>65</sup>. In our work, we used the observed changes in tissue morphology to train a blood-based predictor of tissue-specific aging rates, which was enriched in tissue-specific pathologies and was validated in independent cohorts of individuals with eight different diseases. This analysis uncovered specific signal for affected organs in acute events (stroke) and even in remarkably heterogeneous chronic diseases, such as significantly higher age gaps for the brain in individuals with Alzheimer’s disease. Furthermore, we also found significant associations of tissue-specific age gaps with organs that are not the primary focus of the disease, such as the pervasive accelerated aging of the kidney and liver across multiple chronic diseases compared to in healthy individuals. This ability to detect both organ-specific and systemic aging patterns from a minimally invasive blood test underscores the potential of this approach as a valuable tool for early disease detection and as a future prognostic marker. However, we note that the absolute calibration of predicted tissue-specific age gaps from blood cannot be verified in external cohorts without paired tissue histology, and that our validation was performed on individuals with prevalent disease, demonstrating association with existing conditions. Whether elevated tissue-specific age gaps in blood precede disease onset and can therefore serve as predictive biomarkers of incident disease remains to be established in prospective longitudinal cohorts with prediagnostic blood samples and subsequent clinical follow-up.

Beyond these considerations, several additional limitations should be noted. (1) An important aspect is the sex imbalance within the GTEx cohort (a female:male ratio of 1:2). This disproportion is reflected in the performance of aging clocks, with 3 of 4 (from a total of 40) underperforming clocks being from female reproductive system tissues. (2) The use of postmortem samples poses a challenge owing to the variable onset of tissue autolysis between death and the start of autopsy. Due to the excellent annotation of this factor, we have adjusted for this to reduce its potential impact, but we cannot exclude that this has reduced the power for discovery in some tissues. (3) Due to the use of cross-sectional data collected postmortem, our analysis is not well powered to address questions about the timing of disease onset and manifestation or causal relationships, but it currently recovers only correlations and must be limited to an exploratory mapping of associations. In future endeavors, combining genetic data with approaches such as genome-wide association studies and Mendelian randomization, similar to studies conducted in larger cohorts without tissue-level data<sup>66</sup>, may provide avenues to infer causal relationships.

Despite these limitations, our study stands as a testament to the potential of tissue analysis in aging research and supports the view of aging as a dynamic interplay of molecular, cellular and histological changes that are intricately influenced by an individual’s life trajectory<sup>3,19</sup>. Furthermore, by connecting quantitative tissue-derived aging phenotypes to molecular data from blood, we provide a window to fingerprint the physiological state of multiple organs from a clinically amenable blood sample in health and in age-associated diseases.

## Online content

Any methods, additional references, Nature Portfolio reporting summaries, source data, extended data, supplementary information, acknowledgements, peer review information, details of author contributions and competing interests and statements of data and code availability are available at [https://doi.org/10.1038/s41591-026-04566-5](https://doi.org/10.1038/s41591-026-04566-5).

## References

1. Flatt, T. & Partridge, L. Horizons in the evolution of aging. BMC Biol. 16, 93 (2018).

2. Shock, N. W. Some physiological aspects of aging in man. Bull. N. Y. Acad. Med. 32, 268–283 (1956).

3. Khan, S. S., Singer, B. D. & Vaughan, D. E. Molecular and physiological manifestations and measurement of aging in humans. Aging Cell 16, 624–633 (2017).

4. Haldane, J. B. S. New Paths in Genetics. (George Allen & Unwin, 1941).

5. Medawar, P. B. Old age and natural death. Mod. Quart. 1, 30–56 (1946).

6. Charlesworth, B. Fisher, Medawar, Hamilton and the evolution of aging. Genetics 156, 927–931 (2000).

7. Flatt, T. & Schmidt, P. S. Integrating evolutionary and molecular genetics of aging. Biochim. Biophys. Acta 1790, 951–962 (2009).

8. Lemoine, M. The evolution of the hallmarks of aging. Front. Genet. 12, 693071 (2021).

9. López-Otín, C., Blasco, M. A., Partridge, L., Serrano, M. & Kroemer, G. Hallmarks of aging: an expanding universe. Cell 186, 243–278 (2023).

10. Kirkland, J. L. Translating the science of aging into therapeutic interventions. Cold Spring Harb. Perspect. Med. 6, a025908 (2016).

11. Albert, S. M. Convergence gerontology: rethinking translation in research on aging. Innov. Aging 4, igaa003 (2020).

12. Guo, J. et al. Aging and aging-related diseases: from molecular mechanisms to interventions and treatments. Signal Transduct. Target. Ther. 7, 391 (2022).

13. Rice, J. Animal models: not close enough. Nature 484, S9 (2012).

14. Calado, R. T. & Dumitriu, B. Telomere dynamics in mice and humans. Semin. Hematol. 50, 165–174 (2013).

15. Lassen, J. K. et al. Large-scale metabolomics: predicting biological age using 10,133 routine untargeted LC–MS measurements. Aging Cell 22, e13813 (2023).

16. Tian, Y. E. et al. Heterogeneous aging across multiple organ systems and prediction of chronic disease and mortality. Nat. Med. 29, 1221–1231 (2023).

17. Tabula Muris Consortium. A single-cell transcriptomic atlas characterizes ageing tissues in the mouse. Nature 583, 590–595 (2020).

18. Gladyshev, T. V. & Gladyshev, V. N. A disease or not a disease? Aging as a pathology. Trends Mol. Med. 22, 995–996 (2016).

19. Cohen, A. A. et al. A complex systems approach to aging biology. Nat. Aging 2, 580–591 (2022).

20. LeCun, Y., Bengio, Y. & Hinton, G. Deep learning. Nature 521, 436–444 (2015).

21. Chen, R. J. et al. Towards a general-purpose foundation model for computational pathology. Nat. Med. 30, 850–862 (2024).

22. Xu, H. et al. A whole-slide foundation model for digital pathology from real-world data. Nature 630, 181–188 (2024).

23. Esteva, A. et al. Dermatologist-level classification of skin cancer with deep neural networks. Nature 542, 115–118 (2017).

24. Coudray, N. et al. Classification and mutation prediction from non-small-cell lung cancer histopathology images using deep learning. Nat. Med. 24, 1559–1567 (2018).

25. GTEx Consortium. The Genotype-Tissue Expression (GTEx) project. Nat. Genet. 45, 580–585 (2013).

26. GTEx Consortium. Human genomics. The Genotype-Tissue Expression (GTEx) pilot analysis: multitissue gene regulation in humans. Science 348, 648–660 (2015).

27. GTEx Consortium. The GTEx Consortium atlas of genetic regulatory effects across human tissues. Science 369, 1318–1330 (2020).

28. Horvath, S. DNA methylation age of human tissues and cell types. Genome Biol. 14, R115 (2013).

29. Levine, M. E., Lu, A. T., Bennett, D. A. & Horvath, S. Epigenetic age of the prefrontal cortex is associated with neuritic plaques, amyloid load, and Alzheimer’s disease-related cognitive functioning. Aging 7, 1198–1211 (2015).

30. Horvath, S. & Ritz, B. R. Increased epigenetic age and granulocyte counts in the blood of Parkinson’s disease patients. Aging 7, 1130–1142 (2015).

31. Horvath, S. et al. Huntington’s disease accelerates epigenetic aging of human brain and disrupts DNA methylation levels. Aging 8, 1485–1512 (2016).

32. Zhang, M. et al. DNA methylation age acceleration is associated with ALS age of onset and survival. Acta Neuropathol. 139, 943–946 (2020).

33. Zhang, Y. et al. DNA methylation signatures in peripheral blood strongly predict all-cause mortality. Nat. Commun. 8, 14617 (2017).

34. Demanelis, K. et al. Determinants of telomere length across human tissues. Science 369, eaaz6876 (2020).

35. Huang, Z., Bianchi, F., Yuksekgonul, M., Montine, T. J. & Zou, J. A visual-language foundation model for pathology image analysis using medical Twitter. Nat. Med. 29, 2307–2316 (2023).

36. Lu, M. Y. et al. A visual-language foundation model for computational pathology. Nat. Med. 30, 863–874 (2024).

37. Lin, Q. et al. DNA methylation levels at individual age-associated CpG sites can be indicative for life expectancy. Aging 8, 394–401 (2016).

38. Zhang, Q. et al. Improved precision of epigenetic clock estimates across tissues and its implication for biological aging. Genome Med. 11, 54 (2019).

39. de Lima Camillo, L. P., Lapierre, L. R. & Singh, R. A pan-tissue DNA-methylation epigenetic clock based on deep learning. npj Aging 8, 4 (2022).

40. Belsky, D. W. et al. DunedinPACE, a DNA methylation biomarker of the pace of aging. eLife 11, e73420 (2022).

41. Higgins-Chen, A. T. et al. A computational solution for bolstering reliability of epigenetic clocks: implications for clinical trials and longitudinal tracking. Nat. Aging 2, 644–661 (2022).

42. Oliva, M. et al. DNA methylation QTL mapping across diverse human tissues provides molecular links between genetic variation and complex traits. Nat. Genet. 55, 112–122 (2023).

43. Pfister, M. et al. A 4-bp insertion in the EYA-homologous region (eyaHR) of EYA4 causes hearing impairment in a Hungarian family linked to DFNA10. Mol. Med. 8, 607–611 (2002).

44. Arnold, R., Issar, T., Krishnan, A. V. & Pussell, B. A. Neurological complications in chronic kidney disease. JRSM Cardiovasc. Dis. 5, 2048004016677687 (2016).

45. Schneider, J. L. et al. The aging lung: physiology, disease, and immunity. Cell 184, 1990–2019 (2021).

46. Gong, Z. & Muzumdar, R. H. Pancreatic function, type 2 diabetes, and metabolism in aging. Int. J. Endocrinol. 2012, 320482 (2012).

47. Sawaki, D. et al. Visceral adipose tissue drives cardiac aging through modulation of fibroblast senescence by osteopontin production. Circulation 138, 809–822 (2018).

48. Atkinson, J. P., Schreiber, A. D. & Frank, M. M. Effects of corticosteroids and splenectomy on the immune clearance and destruction of erythrocytes. J. Clin. Invest. 52, 1509–1517 (1973).

49. Beckinghausen, J. et al. The cerebellum contributes to generalized seizures by altering activity in the ventral posteromedial nucleus. Commun. Biol. 6, 731 (2023).

50. Matityahou, A., Rosenzweig, N. & Golomb, E. Rapid proliferation of prostatic epithelial cells in spontaneously hypertensive rats: a model of spontaneous hypertension and prostate hyperplasia. J. Androl. 24, 263–269 (2003).

51. Michel, M. C., Heemann, U., Schumacher, H., Mehlburger, L. & Goepel, M. Association of hypertension with symptoms of benign prostatic hyperplasia. J. Urol. 172, 1390–1393 (2004).

52. Lachmann, A. et al. Massive mining of publicly available RNA-seq data from human and mouse. Nat. Commun. 9, 1366 (2018).

53. Hao, Z., Yang, C., Liu, M. & Wu, B. Renal dysfunction and thrombolytic therapy in patients with acute ischemic stroke: a systematic review and meta-analysis. Medicine 93, e286 (2014).

54. Roy, B. et al. Regional brain tissue changes in patients with cystic fibrosis. J. Transl. Med. 19, 419 (2021).

55. Sehgal, R. et al. Systems age: a single blood methylation test to quantify aging heterogeneity across 11 physiological systems. Nat. Aging 5, 1880–1896 (2025).

56. Fuentealba, M., Arpawong, T. E., Schneider, K., Crimmins, E. M. & Furman, D. Blood omics models for system-specific mortality risk estimation. Preprint at bioRxiv [https://doi.org/10.1101/2024.11.27.625723](https://doi.org/10.1101/2024.11.27.625723) (2024).

57. Campanella, G. et al. A clinical benchmark of public self-supervised pathology foundation models. Nat. Commun. 16, 3640 (2025).

58. Neidlinger, P. et al. Benchmarking foundation models as feature extractors for weakly supervised computational pathology. Nat. Biomed. Eng. 10, 1113–1123 (2026).

59. Argentieri, M. A. et al. Proteomic aging clock predicts mortality and risk of common age-related diseases in diverse populations. Nat. Med. 30, 2450–2460 (2024).

60. Bilal, M. et al. Foundation models in computational pathology: a review of challenges, opportunities, and impact. Preprint at [https://doi.org/10.48550/arXiv.2502.08333](https://doi.org/10.48550/arXiv.2502.08333) (2025).

61. Rutledge, J., Oh, H. & Wyss-Coray, T. Measuring biological age using omics data. Nat. Rev. Genet. 23, 715–727 (2022).

62. Meyer, D. H. & Schumacher, B. Aging clocks based on accumulating stochastic variation. Nat. Aging 4, 871–885 (2024).

63. Jennings, C. N. et al. Bridging the gap with the UK genomics pathology imaging collection. Nat. Med. 28, 1107–1108 (2022).

64. Yu, Z. et al. Thermal facial image analyses reveal quantitative hallmarks of aging and metabolic diseases. Cell Metab. 36, 1482–1493 (2024).

65. Oh, H. S.-H. et al. Organ aging signatures in the plasma proteome track health and disease. Nature 624, 164–172 (2023).

66. Wen, J. et al. The genetic architecture of biological age in nine human organ systems. Nat. Aging 4, 1290–1307 (2024).

**Publisher’s note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License, which permits any non-commercial use, sharing, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if you modified the licensed material. You do not have permission under this licence to share adapted material derived from this article or parts of it. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by-nc-nd/4.0/](http://creativecommons.org/licenses/by-nc-nd/4.0/).

© The Author(s) 2026

**Ernesto Abila  1,2,22, Iva Buljan  1,2,22, Yimin Zheng (**郑易民)  **1,22, Lisa Kleissl  1,3, Sigrid Klotz**<strong><sup>4</sup></strong>**, Tamas Veres**<strong><sup>1</sup></strong>, **Zhilong Weng  5, Maja Nackenhorst**<strong><sup>6</sup></strong>**, Rizqah Kamies**<strong><sup>7,8</sup></strong>**, Anja Michl**<strong><sup>7,8</sup></strong>**, Safwen Kadri  7,8, Samir Moustafa**<strong><sup>1,9</sup></strong>**, Wolfgang Hulla**<strong><sup>10</sup></strong>**, Matthias Perkonigg**<strong><sup>11</sup></strong>**, Mathias Drach**<strong><sup>3</sup></strong>**, Philipp Tschandl  3, Barbara Sterniczky**<strong><sup>3</sup></strong>**, Matthias Heinig  12,13,14, Laurens J. De Sadeleer**<strong><sup>15</sup></strong>**, Wim Wuyts**<strong><sup>15</sup></strong>**, Bart Vanaudenaerde  15, Laurens J. Ceulemans  15,16, Daniel D. Buchanan  17,18,19, Lochlan J. Fennell  20, Georg Stary  1,3, Yuri Tolkach  5, Adelheid Wöhrer  4,11, Herbert B. Schiller**<strong><sup>7,8,21</sup></strong> **& André F. Rendeiro  1,2**

<sup>1</sup>CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences, Vienna, Austria. <sup>2</sup>Ludwig Boltzmann Institute for Network Medicine, University of Vienna, Vienna, Austria. <sup>3</sup>Department of Dermatology, Medical University of Vienna, Vienna, Austria. <sup>4</sup>Department of Neurology, Division of Neuropathology and Neurochemistry, Medical University of Vienna, Vienna, Austria. <sup>5</sup>Institute of Pathology, University Hospital of Cologne, Medical Faculty, University of Cologne, Cologne, Germany. <sup>6</sup>Department of Pathology, Medical University of Vienna, Vienna, Austria. <sup>7</sup>Research Unit Precision Regenerative Medicine, Helmholz Munich, Munich, Germany. <sup>8</sup>Comprehensive Pneumology Center Munich (CPC-M), German Center for Lung Research (DZL), Munich, Germany. <sup>9</sup>Faculty of Computer Science, University of Vienna, Vienna, Austria. 10<sub>Institute</sub> of Pathology, Landesklinikum Wiener Neustadt, Wiener Neustadt, Austria. 11<sub>Institute</sub> of Neuropathology and Neuromolecular Pathology, Medical University of Innsbruck, Innsbruck, Austria. 12<sub>Institute</sub> of Computational Biology, Helmholtz Munich, Neuherberg, Germany. 13<sub>Department</sub> of Computer Science, TUM School of Computation, Information and Technology, Technical University of Munich, Garching, Germany. 14<sub>German</sub> Centre for Cardiovascular Research (DZHK), Munich Heart Association, Partner Site Munich, Berlin, Germany. 15<sub>Laboratory</sub> of Respiratory Diseases and Thoracic Surgery (BREATHE), Department of Chronic Diseases and Metabolism and Ageing (CHROMETA), KU Leuven, Leuven, Belgium. 16<sub>Department</sub> of Thoracic Surgery, UZ Leuven, Leuven, Belgium. 17<sub>Colorectal</sub> Oncogenomics Group, Department of Clinical Pathology, Melbourne Medical School, The University of Melbourne, Parkville, Victoria, Australia. 18<sub>Collaborative</sub> Centre for Genomic Cancer Medicine, Victorian Comprehensive Cancer Centre, Parkville, Victoria, Australia. 19<sub>Genomic</sub> Medicine and Family Cancer Clinic, Royal Melbourne Hospital, Parkville, Victoria, Australia. 20<sub>Centre</sub> for Bionnovation and the School of Health, University of Sunshine Coast, Sippy Downs, Queensland, Australia. 21<sub>Institute</sub> of Experimental Pneumology, LMU University Hospital, Ludwig-Maximilians University, Munich, Germany. 22<sub>These</sub> authors contributed equally: Ernesto Abila, Iva Buljan, Yimin Zheng.  e-mail: [arendeiro@cemm.oeaw.ac.at](mailto:arendeiro@cemm.oeaw.ac.at)

## Methods

## Data reporting

No statistical methods were used to predetermine sample size due to the predetermined sample availability of the GTEx project<sup>27</sup>. Three samples were excluded from the study as they were annotated with the wrong tissue label.

## Data acquisition

GTEx WSIs were downloaded from the public portal<sup>27</sup>. All slides were acquired with a Leica Biosystems Aperio ScanScope with a ×20 objective (effective resolution of \~0.4942 µm per pixel). Demographic data (including the exact chronological age of the individuals), lifestyle information, clinical information for the participants and gene expression data were downloaded from dbGaP because they are under protected access.

Independent histopathological image datasets were used to validate the tissue clocks. Postmortem brains of individuals aged 35 to 99 years were identified from the archives of the Institute of Neuropathology and Neuromolecular Pathology at the Medical University of Innsbruck. Ethical approval for the use of formalin-fixed and paraffin-embedded (FFPE) tissues for research studies, along with a waiver of the requirement for informed consent, was granted by the ethical committee of the Medical University of Innsbruck (EK 1387/2025). FFPE tissues of frontal and cerebellar cortex were retrieved, and hematoxylin and eosin-stained sections were assessed for central nervous system pathology. The sections were then digitized in ×20 magnification using an Aperio GT 450 DX automated digital pathology slide scanner, and whole-slide scans were saved in .svs format. Skin samples were obtained at the Department of Plastic and Reconstructive Surgery or the Department of Dermatology of the Medical University of Vienna. The study complied with national law and was approved by the Medical University of Vienna Ethics Committee (ECS 1969/2021 and ECS 1877/2024), with informed consent obtained from participants. Skin biopsies were fixed in formalin, embedded in paraffin and stored at −20 °C to preserve tissue structure and RNA for morphological and molecular analyses. For histology, FFPE blocks were sectioned into 6-µm slices using a microtome (Leica RM2235) onto SuperFrost Plus slides (VWR, 6310108) and stained with hematoxylin and eosin using a Dako Cover Stainer with standard reagents (Agilent). Slides were digitized in ×40 magnification using a Hamamatsu C9600-12 automated digital pathology slide scanner, and whole-slide scans were saved in.ndpi format. Lung samples were obtained under approval by the ethics committee of UZ Leuven/KU Leuven (S52174), with signed informed consent from participants. The study was conducted in accordance with the Declaration of Helsinki. Whole lungs were excised, air inflated and snap frozen, with all samples derived from the same anatomical region. Slides were scanned on an Axioscan 7 with an EC Plan-Neofluar ×20/0.50-NA M27 objective (effective resolution of \~0.1725 µm per pixel) and saved in .czi format.

## WSI processing

WSIs were segmented into foreground tissue and background regions using computer vision algorithms adapted from the pre-processing utilities of the CLAM repository<sup>67</sup>. Only the image pre-processing components were reused; the CLAM multiple-instance learning and attention-based models were not used. We repurposed and modularized the preprocessing code into a general-purpose WSI library that is model agnostic and now open sourced at [https://github.com/rendeirolab/wsi](https://github.com/rendeirolab/wsi). Briefly, signal from a WSI thumbnail was converted to HED color space, Otsu-thresholded and dilated, and small objects (<500 pixels) were removed. To produce a tissue mask, the holes were filled, and a separate mask for the holes (>0.5 and <50 pixels) was used. Contours were stored in .h5 format, and slides were tiled in the tissue area with square patches of 224 pixels (effective size of \~112 µm).

## Vision model fine-tuning

To capture histological features better, we fine-tuned a variety of vision model architectures in a tissue classification task. Importantly, we created a balanced dataset comprising equal numbers of slides and tile patches from different tissues, age brackets and sexes. We built upon well-established and pretrained models (AlexNet, VGG16, ResNet50, ResNet152, ResNet50, ConvNeXt tiny and ConvNeXt base), with a classifier head corresponding to the tissue classes. To train the new classifier head layer, we first froze all layers of the pretrained model and trained one epoch, followed by up to 100 epochs of fine-tuning the whole model via the AdamW optimizer with cosine annealing. We started with an empirically discovered learning rate by measuring the loss at incremental steps and choosing one-tenth of the minimum (learner. lr\_find). Model fine-tuning was performed with PyTorch and Fast.ai, either on TPUs through Google Colab or on a workstation with two NVIDIA RTX A6000 GPUs.

## Feature extraction and unsupervised analysis

Inference was run on a high-performance computing cluster using CPUs for all tiles in all slides at three levels of magnification (\~480 million tiles). We worked with three different tile widths (224, 448 and 896 pixels at \~0.5 µm per pixel) but centered at the same location, such that the tile centroids across different widths were matched and represented different, progressively wider views of the same tissue location. Features were extracted with a variety of models as described earlier, and for downstream analysis, feature values were aggregated across tiles by means and concatenated across different tile widths to generate a single feature vector for each WSI. We used AnnData and Scanpy<sup>68</sup> to perform dimensionality reduction with principal component analysis (PCA), compute neighbors and compute a UMAP for visualization, each step with default parameters (PCA: 50 principal components, neighbor graph: 15 neighbors on the basis of PCA representation, UMAP: 0.5 min\_dist, 1.0 spread).

## Analysis of total variance explained

To provide a global measure of the importance of various factors in explaining the observed range of morphological heterogeneity across tissue samples, we implemented linear models that use those factors to predict the variability of samples in the principal components. We collected 86 variables related to demography, lifestyle, serology, morbidity and circumstances of death for each participant. Regression was based on an ordinary least squares regression model (statsmodels<sup>69</sup>) and was fit for each tissue and principal component at a time. The full model was fit first, and models missing each of the 86 variables (leave one out) were subsequently fit and compared to the full model on the basis of the adjusted coefficient of determination. These values were weighted by the variance ratio of each principal component in the data and summed across components to generate a value of total variance explained for the factor.

## Tissue clocks and estimation of age gaps

We used linear models implemented in scikit-learn<sup>70</sup>, including Linear Regression, Ridge, RidgeCV and RandomForestRegressor, using GroupKFold (k = 5) cross-validation, where the group was an individual, to ensure that the training and validation splits did not contain the same individual. Models were trained for each tissue separately using the features from the vision models as inputs, age as the target and sex, cohort type and minutes of ischemic time as covariates. To assess potential overfitting, we also fitted the models on shuffled age labels as target. We computed the coefficient of determination and MAE as metrics. Adjustment for regression to the mean was performed by regressing out the coefficient of age from the observed residuals as previously described<sup>16</sup>. All the results reported downstream were obtained for tissue clocks trained with a Ridge model, as it exhibited good performance and was fast.

The ‘Bladder’, ‘Cervix - Ectocervix’, ‘Cervix - Endocervix’, ‘Fallopian Tube’ and ‘Kidney - Medulla’ tissues had fewer than 100 samples available and overall showed poor performance (for example, MAE > 9 years) and were excluded from further analysis. We also noticed that three samples had extreme age-gap values (‘GTEX-1GMR2-0426’, ‘GTEX-1S82U-0426’ and ‘GTEX-11ZTS-0426’), which, upon inspection, were found to be annotated with the wrong tissue type.

## Classic vision and foundation models

To validate and assess the generalization of findings with our fine-tuned model, we used 6 classic vision models trained on ImageNet (Supplementary Fig. 5) and 18 pathology foundation models (Extended Data Fig. 3)21,22,35,36,71–94. We performed feature extraction using LazySlide<sup>95</sup> on NVIDIA H100 GPUs, using square patches of 224 pixels and aggregating features within each slide by the mean (as done previously for our fine-tuned model). Age predictors were fitted as described in the section above using the Ridge model with GroupK-Fold (k = 5) cross-validation, and metrics were calculated based on the chronological age of the individuals.

## GNNs

To further validate the choice of feature aggregation across patches of the same slide, and to enable the visualization of weights associated with biological age on tissue images, we also used GNNs for biological age prediction from histopathological images (Supplementary Fig. 7). Here, tissue patches were used as nodes with features from the convNeXt fine-tuned model. A k-d tree was used for quick nearest-neighbor lookup with a radius of patch size × the square root of 2 to connect adjacent tissue tiles.

The model architecture was composed of a dropout layer (with a probability of 0.1, 0.25 or 0.5), a variable number (2, 4 or 8) of graph convolutional layers (torch\_geometric.nn.conv.GCNConv) with batch normalization and ReLU activation. The convolutional layers had a variable number of hidden dimensions (32, 64, 128 or 256) and were aggregated via jumping knowledge (torch\_geometric.nn.models. JumpingKnowledge) across all layers, upon which an attention aggregation layer (torch\_geometric.nn.aggr.AttentionalAggregation) with sigmoid activation was added. Finally, a fully connected linear layer was added to output a scalar value.

The target value was chronological age, and GNNs were trained per organ for 80 epochs on an NVIDIA A6000 using an 80–20 dataset split, MAE loss, the AdamW optimizer with cosine annealing, with a starting learning rate of 1 × 10<sup>−3</sup>, and weight decay of 1 × 10<sup>−4</sup>. We assessed performance in the validation set using MAE, Pearson correlation and coefficient of determination in relation to the known chronological age of the donors.

To visualize attention weights on tissue (Supplementary Fig. 9d), we extracted node-level attention scores from the best-trained GNNs for each tissue. For each patch (node), we obtained the raw gate outputs and normalized them into per-node attention weights using scatter-based softmax over the batch dimension. The outputs were aligned back to the spatial positions of the original patches, and the normalized attention weights were overlaid on the corresponding histological tissue images as heat maps. This enabled spatial visualization of regions that contributed most strongly to the graph-level age prediction.

## Telomere lengths and annotated levels of tissue pathology

We leveraged the telomere quantity index values measured for tissue blocks from the same tissues and individuals in the GTEx cohort<sup>34</sup>. We z scored these values per tissue to account for intertissue variability in the mean values. Only tissues with at least 100 paired WSIs and telomere length samples were used for analysis.

We also leveraged the pathological notes available in the GTEx cohort, in particular the discretized set of 57 text categories describing the WSIs, which comprised 11,016 instances of a term annotating an image. For the purpose of associating particular pathological annotations with histological age gaps, we excluded ‘clean\_specimens’, ‘no\_abnormalities’ and ‘tma’. For pathologies common across more than one tissue, we also derived an overall ‘body pathology burden’, which is a composite measure of the number of pathologies annotated in all tissues of an individual.

## Text term characterization of age gaps

We used the pathology language and image pretraining (PLIP) model<sup>35</sup> to embed 512-pixel-wide (at \~0.5 µm per pixel) tiles from every slide in the GTEx project and used them to query the similarity to a set of histological and pathological terms. The terms were selected to represent equal parts of the histological components and features of the various tissues under study (for example, epithelium, muscle, neurons, adipose tissue and myofiber degeneration). The values were aggregated by means per slide, and associations with histological age gaps were derived via regularized linear regression (Ridge).

To assess the agreement between vision-language models in their interpretation of histopathological images of aging, we compared the outputs of PLIP and CONCH using slides from the colon, lung and skin tissues in the GTEx dataset (n = 4,368). For each slide, we computed the cosine similarity of image features to a curated set of 150 histological and pathological text terms using both models. The resulting slide-level similarity matrices were used to compute, for each text term, the Pearson correlation coefficient between the PLIP- and CONCH-derived similarity values, yielding a distribution of model agreement across terms. To identify factors underlying this agreement, we extracted a set of text-level features describing the linguistic structure of each term, including character and word composition (for example, number of characters, word length, punctuation, uppercase and lowercase usage, lexical diversity and character entropy). In addition, we included the mean and standard deviation of the PLIP and CONCH similarity values for each term. These features were standardized and used as predictors in a linear regression model explaining the correlation between models. Finally, we quantified, for each tissue, the association of change in text-term similarity with donor age and the agreement of terms between the vision-language models.

## DNA methylation clocks

We used the PyAging package<sup>96</sup> to predict the biological age of the DNA methylation samples matched to the histological images of the tissue. DNA methylation data<sup>42</sup> were measured via the Infinium HumanMethylationEPIC bead chip, which measures approximately 850,000 CpG sites. We then derived age gaps by comparing them to the real chronological age of the samples and compared both the predicted values and the DNA methylation-derived age-gap values to the histological predictions using Pearson correlation coefficient.

## Gene expression analysis

We used bulk gene expression data from the GTEx project that were matched to the same tissues as the histopathology images. We converted gene-level counts to log counts per million (log (CPM)), and any technical replicates were aggregated by means. To explain both aging and tissue-specific rates of age acceleration (age gaps) with gene expression of the corresponding tissues, we implemented Ridge regression using, as previously described, sex, cohort and minutes of ischemic time as covariates. Genes with an absolute coefficient value above 0.005 (> 5% change per decade) were selected. Finally, we used Enrichr<sup>97</sup> through the GSEApy package<sup>98</sup> for gene set enrichment with the MSigDB database separately for the up- and downregulated gene sets.

Similarly, we also used the 50 MSigDB pathways together with a set of 50 age-related signatures previously compiled (available at [https://github.com/WJPina/HUSI/](https://github.com/WJPina/HUSI/)), as well as a set of genes related to extracellular matrix biology, and quantified them in the transcriptomes using the Scanpy function sc.tl.score\_genes. This allowed us to obtain a reduced set of broadly and specifically relevant transcriptional features for each sample. We then calculated their association with chronological age or histologically derived biological age per organ and compared the coefficients between the two per organ, as well as the mean across organs, and assessed whether their signed deviation differed using a Wilcoxon test.

## Association of tissue-specific age gaps with individual factors

To visualize individuals in groups with differential patterns of biological aging across the various tissues profiled per individual (Fig. 4b), we selected the tissues with abnormally large age gaps (standard deviation of ≥3), set the remaining tissues to 0 and performed PCA, computed neighbors and performed a UMAP as described previously.

To statistically associate individual age gaps with individual-specific factors, we fitted regularized linear models (Ridge) per tissue and sex with factors explaining tissue-specific age gaps. To avoid collinearity, we excluded the following variables: ‘Abnormal WBC’, ‘Drugs For Non Medical Use In 5 y’, ‘HBcAb IgM’, ‘HIV 1 NAT’, ‘HIV I II Ab’, ‘HIV I II Plus O Antibody’, ‘Nephritis, Nephrotic Syndrome and/ or Nephrosis’, ‘Night Sweats’, ‘Open Wounds’, ‘Received Human Growth Hormone’ and ‘Tattoos Done In 12 m’. Furthermore, we retained only factors with more than three individuals per tissue and sex.

## Tissue clock application to external cohorts

To validate and assess the generalization of the tissue clocks, we investigated additional cohorts for which histopathological images were collected (from brain, lung or skin tissue). In these cohorts, WSI processing was performed in the same manner as in the GTEx cohort, but we ran both our own fine-tuned model as well as foundational models for feature extraction and aggregated the features across patches of each image by the mean. To identify whether the effect of aging could be detected in each cohort, we performed PCA, as well as fitted regression models using the PCA space as a predictor of age to assess the variance explained by donor age.

We then applied the trained tissue clocks from GTEx to the new cohorts, without adding covariates or adjustment for regression to the mean. We performed this not only for models matched by tissue/ organ (that is, applying the model trained on GTEx skin samples to the skin cohort) but also across tissue/organ (that is, applying the model trained on GTEx skin samples to the brain cohort).

For the cohort of lung tissue donors, we also used DNA methylation data, which were collected from the same tissue blocks as the histopathological images. Three well-established DNA methylation clocks were used (Horvath, Hannum and PhenoAge) to generate biological age and age-gap predictions. These DNA methylation predictions were contrasted with the predictions from histological images to quantify the agreement between assays and biological age predictors.

To investigate how different regression approaches generalize in the task of cross-cohort prediction, we systematically evaluated a diverse set of regression models spanning linear, nonlinear and ensemble approaches. Linear models included Ridge (L2 regularization), Lasso (L1 regularization) and Elastic Net (combined L1/L2 penalties via ElasticNetCV), as well as Bayesian Ridge regression for automatic regularization tuning. To account for potential outliers among donors, we tested robust regression approaches (Huber and Quantile regressors). Generalized linear models (Gamma and Tweedie regressors) were included to explicitly model the positive, potentially skewed distribution of age. We further evaluated support vector regression (SVR and LinearSVR), random forest and gradient-boosted trees (LightGBM). Finally, we tested multilayer perceptron neural networks in three configurations: standard, with L2 regularization and early stopping and with a custom L1 regularization to promote sparse weight matrices, also with early stopping. All models were compared on their ability to generalize age predictions to independent held-out cohorts via MAE to chronological age.

## Agreement and calibration assessment

To quantify the performance of the GTEx-trained tissue clocks on external cohorts, we used Bland–Altman analysis to assess agreement between predicted biological age and chronological age. For each tissue-specific clock applied to each external cohort, we computed (1) the bias, defined as the mean difference between predicted and chronological age, with 95% confidence interval; (2) the limits of agreement, computed as bias ± 1.96 × the standard deviation of differences; and (3) the standard deviation of differences. Additionally, we assessed calibration by fitting a linear regression of predicted age on chronological age for each cohort and tissue, extracting the slope (ideally = 1.0) and intercept (ideally = 0), both with 95% confidence intervals, along with the coefficient of determination (R<sup>2</sup>). Results were visualized using Bland–Altman plots showing the mean of predicted and chronological ages (x axis) versus their difference (y axis), with reference lines for bias and limits of agreement.

## Prediction of age gaps from blood gene expression

We used bulk gene expression data from the GTEx project that were matched to the same tissues as the histopathology images. Blood gene expression profiles were log transformed and converted to CPM (log (CPM)). We filtered genes with low expression by removing those with a mean log(CPM) of <1 (leaving 11,859 genes) and aggregated the technical replicates by means. Because we observed an effect of the aging process on gene expression in general, we opted to first regress out the effect of age from the blood gene expression profiles using regression. We then fitted regularized regression models to predict tissue-specific age gaps from blood gene expression using Ridge models with two cross-validation loops (RidgeCV): one external Kfold (k = 5) that separates different groups of individuals and where standard scaling is applied and one internal Kfold (k = 5) for α-hyperparameter optimization (chosen from 10<sup>−1</sup> to 10<sup>7</sup> in 20 uniform steps). This process was performed independently for each tissue, and for the mean age gap across the tissues of an individual (systemic clock).

For validation, we obtained a comprehensive set of bulk gene expression profiles from samples of peripheral blood mononuclear cells, leveraging the ARCHS4 database<sup>52</sup>, version 2.2. Gene expression counts were log transformed, normalized in relation to the total, standardized and scaled for each gene, and the coefficients derived for each predictor in the GTEx cohort were applied in a linear model to make age gap predictions for the bulk RNA-seq samples. The primary metric selected to evaluate performance between each disease and healthy samples was a two-tailed t-test with Benjamini–Hochberg false discovery rate correction. This was used due to the fact that our regression models output continuous values (age gap), which are Gaussian and centered at 0, as those were learned from the residuals of our tissue-clock models. We also evaluated the utility of the blood-based predictors in a binary setting by thresholding the age gaps at 1 and calculating the area under the receiver operator curve and the positive predictive value/precision for separating healthy individuals from those with a disease.

## Reporting summary

Further information on research design is available in the Nature Portfolio Reporting Summary linked to this article.

## Data availability

GTEx WSIs, RNA expression and DNA methylation data are available from the portal ([https://gtexportal.org](https://gtexportal.org/)). Phenotypic data for the individuals are available from the dbGaP platform under accession number [phs000424.v9.p2](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000424.v9.p2). We have provided the balanced datasets used to fine-tune vision models at Zenodo at [https://doi.org/10.5281/zenodo.13330659](https://doi.org/10.5281/zenodo.13330659) (ref. 99). Processed data for the GTEx cohort are available at Zenodo at [https://doi.org/10.5281/zenodo.20709093](https://doi.org/10.5281/zenodo.20709093)(ref. 100) Restrictions apply to the availability of the datasets derived from the postmortem brain, skin and lung samples that were used retrospectively for this project with institutional permission and are, thus, not publicly available. Data from the validation cohorts are available from Gene Expression Omnibus under accessions [GSE66573](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66573), [GSE72420](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72420), [GSE72509](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72509), [GSE84891](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84891), [GSE89403](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE89403), [GSE102114](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE102114), [GSE109313](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109313), [GSE110685](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE110685), [GSE111459](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE111459), [GSE112087](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE112087), [GSE113386](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE113386), [GSE120691](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120691), [GSE123658](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE123658), [GSE123786](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE123786), [GSE123787](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE123787), [GSE124548](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124548), [GSE125512](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE125512), [GSE129752](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE129752), [GSE131475](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131475), [GSE134080](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE134080), [GSE136053](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE136053), [GSE136371](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE136371), [GSE143507](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE143507), [GSE147931](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE147931), [GSE147933](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE147933), [GSE151282](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE151282), [GSE159121](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159121), [GSE160268](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE160268), [GSE161196](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE161196), [GSE161731](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE161731), [GSE162828](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162828), [GSE169687](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE169687), [GSE171770](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE171770), [GSE174056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174056), [GSE184050](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184050), [GSE184876](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184876), [GSE184877](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184877), [GSE185263](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE185263), [GSE186593](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186593), [GSE187429](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE187429), [GSE199819](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199819), [GSE206250](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206250), [GSE206648](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206648), [GSE208405](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208405), [GSE212610](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212610) and [GSE222408](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE222408).

## Code availability

Source code is publicly available at the GitHub repository [https://github.com/rendeirolab/tissue-clocks](https://github.com/rendeirolab/tissue-clocks) ([https://doi.org/10.5281/zenodo.20671352](https://doi.org/10.5281/zenodo.20671352))<sup>101</sup>. The package for the analysis of WSIs is available open source at [https://github.com/rendeirolab/wsi](https://github.com/rendeirolab/wsi), which is based on the ‘CLAM’ repository from the Mahmood lab<sup>67</sup>. LazySlide<sup>95</sup>, a new framework for accessible and interoperable work with WSIs, is available at [https://github.com/rendeirolab/lazyslide](https://github.com/rendeirolab/lazyslide).

## References

67. Lu, M. Y. et al. Data-efficient and weakly supervised computational pathology on whole-slide images. Nat. Biomed. Eng. 5, 555–570 (2021).

68. Wolf, F. A., Angerer, P. & Theis, F. J. SCANPY: large-scale single-cell gene expression data analysis. Genome Biol. 19, 15 (2018).

69. Seabold, S. & Perktold, J. Statsmodels: econometric and statistical modeling with Python. In Proc. 9th Python in Science Conference [https://doi.org/10.25080/majora-92bf1922-011](https://doi.org/10.25080/majora-92bf1922-011) (SciPy, 2010).

70. Pedregosa, F. et al. Scikit-learn: machine learning in Python. J. Mach. Learn. Res. 12, 2825–2830 (2011).

71. Wang, X. et al. A pathology foundation model for cancer diagnosis and prognosis prediction. Nature 634, 970–978 (2024).

72. Wang, X. et al. Transformer-based unsupervised contrastive learning for histopathological image classification. Med. Image Anal. 81, 102559 (2022).

73. Filiot, A. et al. Distilling foundation models for robust and efficient models in digital pathology. In Medical Image Computing and Computer Assisted Intervention-MICCAI 2025 (eds Gee, J. C. et al.) 162–172 (Springer, 2026).

74. Saillard, C. et al. H-optimus-0. GitHub [https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0](https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0) (2024).

75. Scalbert, M. et al. H-optimus-1: a foundation model for computational histopathology. Hugging Face [https://huggingface.co/bioptimus/H-optimus-1](https://huggingface.co/bioptimus/H-optimus-1) (2026)

76. Nechaev, D., Pchelnikov, A. & Ivanova, E. Hibou: a family of foundational vision transformers for pathology. Preprint at [https://doi.org/10.48550/arXiv.2406.05074](https://doi.org/10.48550/arXiv.2406.05074) (2024).

77. Karasikov, M. et al. Training state-of-the-art pathology foundation models with orders of magnitude less data. In Medical Image Computing and Computer Assisted Intervention—MICCAI 2025 (eds Gee, J. C. et al.) 573–583 (Springer, 2026).

78. Filiot, A. et al. Scaling self-supervised learning for histopathology with masked image modeling. Preprint at medRxiv [https://doi.org/10.1101/2023.07.21.23292757](https://doi.org/10.1101/2023.07.21.23292757) (2023).

79. Filiot, A., Jacob, P., Mac Kain, A. & Saillard, C. Phikon-v2, a large and public feature extractor for biomarker prediction. Preprint at [https://doi.org/10.48550/arXiv.2409.09173](https://doi.org/10.48550/arXiv.2409.09173)(2024).

80. Vorontsov, E. et al. A foundation model for clinical-grade computational pathology and rare cancers detection. Nat. Med. 30, 2924–2935 (2024).

81. Zimmermann, E. et al. Virchow2: scaling self-supervised mixed magnification models in pathology. Preprint at [https://doi.org/10.48550/arXiv.2408.00738](https://doi.org/10.48550/arXiv.2408.00738) (2024).

82. Xiang, J. et al. A vision-language foundation model for precision oncology. Nature 638, 769–778 (2025).

83. Chen, W. et al. A visual-omics foundation model to bridge histopathology with spatial transcriptomics. Nat. Methods 22, 1568–1582 (2025).

84. Shaikovski, G. et al. PRISM: a multimodal generative foundation model for slide-level histopathology. Preprint at [https://doi.org/10.48550/arXiv.2405.10254](https://doi.org/10.48550/arXiv.2405.10254) (2024).

85. Ding, T. et al. A multimodal whole-slide foundation model for pathology. Nat. Med. 31, 3749–3761 (2025).

86. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. Nat. Methods 18, 100–106 (2021).

87. Weng, Z. et al. GrandQC: a comprehensive solution to quality control problem in digital pathology. Nat. Commun. 15, 10685 (2024).

88. Adjadj, B. et al. Towards comprehensive cellular characterisation of H&E slides. Preprint at [https://doi.org/10.48550/arXiv.2508.09926](https://doi.org/10.48550/arXiv.2508.09926) (2025).

89. Goldsborough, T. et al. InstanSeg: an embedding-based instance segmentation algorithm optimized for accurate, efficient and portable cell segmentation. Preprint at [https://doi.org/10.48550/arXiv.2408.15954](https://doi.org/10.48550/arXiv.2408.15954) (2024).

90. Tommasino, C., Russo, C. & Rinaldi, A.M. NuLite-Lightweight and fast model for nuclei instance segmentation and classification. Biomed. Signal Process. Control 114, 109333 (2026).

91. Haghighat, M. et al. Automated quality assessment of large digitised histology cohorts by artificial intelligence. Sci. Rep. 12, 5002 (2022).

92. Wang, Z., Hosseini, M. S., Miles, A., Plataniotis, K. N. & Wang, Z. FocusLiteNN: high efficiency focus quality assessment for digital pathology. In Medical Image Computing and Computer Assisted Intervention—MICCAI 2020 (eds Martel, A. L. et al.) 403–413 (Springer, 2020).

93. Jaume, G. et al. Multistain pretraining for slide representation learning in pathology. In Computer Vision—ECCV 2024 (eds Leonardis, A. et al.) 19–37 (Springer, 2024).

94. Wu, E. et al. ROSIE: AI generation of multiplex immunofluorescence staining from histopathology images. Nat. Commun. 16, 7633 (2025).

95. Zheng, Y. et al. LazySlide: accessible and interoperable whole-slide image analysis. Nat. Methods 23, 728–731 (2026).

96. de Lima Camillo, L. P. pyaging: a Python-based compendium of GPU-optimized aging clocks. Bioinformatics 40, btae200 (2024).

97. Kuleshov, M. V. et al. Enrichr: a comprehensive gene set enrichment analysis web server 2016 update. Nucleic Acids Res. 44, W90–W97 (2016).

98. Fang, Z., Liu, X. & Peltz, G. GSEApy: a comprehensive package for performing gene set enrichment analysis in Python. Bioinformatics 39, btac757 (2023).

99. Rendeiro, A. Dataset of histopathological image crops from GTEx project. Zenodo [https://doi.org/10.5281/zenodo.13330659](https://doi.org/10.5281/zenodo.13330659) (2024).

100. Abila, E., Buljan, I., Zheng, Y. & Rendeiro, A. Histopathological features for GTEx dataset. Zenodo [https://doi.org/10.5281/zenodo.20709093](https://doi.org/10.5281/zenodo.20709093) (2026).

101. Abila, E. et al. Histological aging signatures for monitoring tissue-specific aging and disease. Zenodo [https://doi.org/10.5281/zenodo.20671352](https://doi.org/10.5281/zenodo.20671352) (2026).

## Acknowledgements

The datasets used for the analyses described in this manuscript were obtained from dbGaP at [http://www.ncbi.nlm.nih.gov/gap](http://www.ncbi.nlm.nih.gov/gap) through

dbGaP accession number phs000424.v9.p2.c1. We thank Google TPU Research Cloud (TRC) initiative for access to TPUs. We thank the IT team at CeMM for access and maintenance of the high-performance computing cluster. We thank M. Häggström for creating the original image used in Fig. 1a and providing it in the public domain (CC0 license). We thank L. de Rooij and G. Superti-Furga for helpful comments on the manuscript text.

## Author contributions

E.A., I.B., Y.Z. and A.F.R. conceptualized the study. L.K., S. Klotz, R.K., A.M., S. Kadri, M.P., M.D., P.T., B.S., L.J.D.S., W.W., B.V., L.J.C., D.D.B., L.J.F., G.S., A.W. and H.B.S. provided samples and generated histopathological images for validation cohorts. R.K., A.M., S. Kadri and M.H. performed DNA methylation analysis. M.N., W.H., Y.T. and A.W. provided pathology expertise and valuable input for data quality and interpretation. E.A., I.B., Y.Z. and A.F.R. performed computational analysis, with support from T.V., Z.W., A.M., S.M., M.H. and P.T. E.A., I.B., Y.Z. and A.F.R. prepared the paper with input from all coauthors. P.T., M.H., L.J.C., D.D.B., L.J.F., G.S., Y.T., A.W., H.B.S. and A.F.R. supervised the research.

## Funding

The A.F.R. group was supported by Angelini Ventures S.p.A. and funded by the European Research Council under the European Union’s Horizon Europe research and innovation program (101220825). The GTEx project was supported by the Common Fund of the Office of the Director of the National Institutes of Health and by the National Cancer Institute; National Human Genome Research Institute; National Heart, Lung and Blood Institute; National Institute on Drug Abuse; National Institute of Mental Health and National Institute of Neurological Disorders and Stroke. Z.W. received financial support through the German Cancer Aid (70116893). H.B.S. received funding from the Helmholtz Association and the German Center for Lung Research (DZL). L.J.C. is a senior clinical investigator for the Research Foundation, Flanders (FWO; 18E2B24N). D.D.B. was supported by a National Health and Medical Research Council of Australia Investigator grant (GNT1194896) and a University of Melbourne

Dame Kate Campbell fellowship. L.J.F. was supported by Cure Cancer Australia (CCAF-2024 Fennell). G.S. received funding from the FWF Austrian Science Fund (PAT 8019123) and LEO Foundation (LF-OC-24-001518). Y.T. received financial support through the German Cancer Aid (70116893) and the Germany Research Society (DFG; 1316/1-1). A.W. received financial support through the Vienna Science and Technology Fund (WWTF; LS20-034) and the Ludwig Boltzmann Clinical Research Group ATTRACT. The funders had no role in study design, data collection and analysis, decision to publish or preparation of the manuscript.

## Competing interests

E.A., I.B., Y.Z. and A.F.R. declare competing financial interests in the form of a patent (PCT/EP2025/078696 and WO/2026/074209). L.J.D.S. reports travel grants from Boehringer Ingelheim, speaker’s fees from Boehringer Ingelheim and research collaborations with Endeavor Medicines and Alentis Therapeutics. A.W. received honoraria for lectures by Servier. The remaining authors declare no competing interests.

## Additional information

**Extended data** is available for this paper at [https://doi.org/10.1038/s41591-026-04566-5](https://doi.org/10.1038/s41591-026-04566-5).

**Supplementary information** The online version contains supplementary material available at [https://doi.org/10.1038/s41591-026-04566-5](https://doi.org/10.1038/s41591-026-04566-5).

**Correspondence and requests for materials** should be addressed to André F. Rendeiro.

**Peer review information** Nature Medicine thanks Austin Argentieri, Lee Cooper, Raghav Sehgal and Ke Yuan for their contribution to the peer review of this work. Primary Handling Editor: Michael Basson, in collaboration with the Nature Medicine team.

**Reprints and permissions information** is available at [www.nature.com/reprints](http://www.nature.com/reprints).

a

![](images/page_16_image_3.jpg)

b

![](images/page_16_chart_5.jpg)

C

![](images/page_16_image_7.jpg)

d

![](images/page_16_image_9.jpg)

![](images/page_16_image_10.jpg)

![](images/page_16_image_11.jpg)

f

e

![](images/page_16_image_13.jpg)

Tissue Adipose - Subcut. Adipose - Visceral Adrenal Gland Artery - Aorta Artery - Coronary Artery - Tibial Bladder Brain - Cerebellum Brain - Cortex Breast - Mammary Cervix - Ectocervíx Cervix - Endocervix Colon - Sigmoid Colon - Transverse

Esophagus - G. junction Esophağus - Mucosa Esophağus - Muscularis Fallopian Tube Heart - Atrial Appendage Heart - Left Ventricle Kidney - Cortex Kidney - Medulla Liver Lung Minor Salivary Gland Muscle - Skeletal Nerve - Tibial

Ovary Pancreas Pituitary Prostate Skin -Covered Skin - Sun Exposed Small Intestine - Ileum Spleen Stomach Testis Thyroid Uterus Vagina

![](images/page_16_image_18.jpg)

![](images/page_16_image_19.jpg)

![](images/page_16_image_20.jpg)

![](images/page_16_image_21.jpg)

Extended Data Fig. 1 | See next page for caption.

**Extended Data Fig. 1 | Vision models for the analysis of histopathological images across tissues. a**) Strategy for the supervised fine-tuning of vision models by classifying tissue types. Datasets were balanced per tissue, age bracket and sex. **b)** Performance of various model architectures during fine-tuning. **c)** Strategy to use vision models for feature extraction. **d)** UMAP plot of all WSIs comparing 3 models: a pre-trained Resnet50 and Convnext base, and a fine-tuned

ConvNeXt base. WSIs were colored by organ. **e)** UMAP for a fine-tuned ConvNeXt base model as in d) but with WSIs colored by tissue, age bracket and sex. **f)** PCA plots for the fine-tuned ConvNeXt base model with WSI features aggregated by tissue, age and sex. **g-h)** Pairwise correlation plots for the WSI features aggregated by tissue (g), or age bracket (h).

a

![](images/page_18_chart_3.jpg)

![](images/page_18_chart_4.jpg)

![](images/page_18_chart_5.jpg)

Extended Data Fig. 2 | Performance of tissue clocks. a-b) Assessed with the mean absolute error (a) and coefficient of determination (b) metrics for each tissue using different predictors and cross validation strategies. c) Visualization of the predicted biological age (y-axis) contrasted with chronological age (x-axis) of each individual in each tissue.

| a Name | Model Type | Architecture | Feature Dimension | Params (M) | Date |
| --- | --- | --- | --- | --- | --- |
|  | CTransPath Vision | Swin Transformer | 768 | 27.5 | 2022/10 |
| Phikon | Vision | iBOT | 768 | 85.8 | 2023/07 |
| PLIP | Multimodal | CLIP | 512 | 87.8 | 2023/08 |
| CONCH | Multimodal | CLIP | 512 | 395.2 | 2024/03 |
| UNI | Vision | DINOv2 | 1024 | 303.4 | 2024/03 |
| GigaPath | Vision | DINOv2 | 1536 | 1130.0 | 2024/05 |
| Prism | Slide encoder | Perceiver + BioGPT | 1280 | 557.7 | 2024/05 |
| HOptimus0 | Vision | Vision transformer | 1536 | 1130.0 | 2024/07 |
| Virchow | Vision | DINOv2 | 2560 | 631.2 | 2024/07 |
| Virchow2 | Vision | DINOv2 | 2560 | 631.2 | 2024/08 |
| PhikonV2 | Vision | DINOv2 | 1024 | 303.4 | 2024/09 |
| Titan | Slide encoder | CLIP | 768 | 158.9 | 2024/11 |
| H0Mini | Vision | Vision transformer | 1536 | 85.7 | 2025/01 |
| UNI2 | Vision | DINOv2 | 1536 | 681.4 | 2025/01 |
| HOptimus1 | Vision | Vision transformer | 1536 | 1130.0 | 2025/02 |
| Midnight | Vision | DINOv2 | 3072 | 1140.0 | 2025/04 |
| HibouB | Vision | DINOv2 | 768 | 85.7 | 2025/06 |
| HibouL | Vision | DINOv2 | 1024 | 303.7 | 2025/06 |

b

<table><tr><td>prism</td><td>6.33</td><td>9.04</td><td>6.94</td><td>7.64</td><td>prism</td><td>0.28</td><td>0.23</td><td>0.46</td><td>0.44</td></tr><tr><td>chief</td><td>6.95</td><td>7.09</td><td>6.24</td><td>6.24</td><td>chief</td><td>0.17</td><td>0.50</td><td>0.56</td><td>0.60</td></tr><tr><td>ctranspath</td><td>6.57</td><td>7.00</td><td>6.13</td><td>6.36</td><td>ctranspath</td><td>0.25</td><td>0.51</td><td>0.58</td><td>0.59</td></tr><tr><td>ccnbg63</td><td>6.40</td><td>6.59</td><td>6.15</td><td>6.30</td><td>ccnbg63</td><td>0.29</td><td>0.57</td><td>0.57</td><td>0.61</td></tr><tr><td>conch</td><td>5.42</td><td>6.55</td><td>5.74</td><td>5.81</td><td>conch</td><td>0.49</td><td>0.57</td><td>0.62</td><td>0.65</td></tr><tr><td>titan</td><td>5.24</td><td>6.85</td><td>5.53</td><td>5.63</td><td>titan</td><td>0.53</td><td>0.54</td><td>0.66</td><td>0.69</td></tr><tr><td>phikon</td><td>5.04</td><td>6.16</td><td>5.67</td><td>5.94</td><td>phikon</td><td>0.56</td><td>0.63</td><td>0.64</td><td>0.64</td></tr><tr><td>hibou-b</td><td>4.44</td><td>5.87</td><td>5.76</td><td>5.83</td><td>hibou-b</td><td>0.66</td><td>0.66</td><td>0.63</td><td>0.65</td></tr><tr><td>phikonv2</td><td>4.56</td><td>5.72</td><td>5.23</td><td>5.95</td><td>hibou-l</td><td>0.65</td><td>0.68</td><td>0.66</td><td>0.66</td></tr><tr><td>hibou-l</td><td>4.46</td><td>5.68</td><td>5.51</td><td>5.79</td><td>gigapath</td><td>0.57</td><td>0.67</td><td>0.72</td><td>0.69</td></tr><tr><td>gigapath</td><td>5.00</td><td>5.71</td><td>5.08</td><td>5.58</td><td>phikonv2</td><td>0.64</td><td>0.68</td><td>0.70</td><td>0.66</td></tr><tr><td>midnight</td><td>4.72</td><td>5.50</td><td>5.13</td><td>5.48</td><td>midnight</td><td>0.62</td><td>0.70</td><td>0.70</td><td>0.67</td></tr><tr><td>uni2</td><td>4.56</td><td>5.44</td><td>4.96</td><td>5.66</td><td>uni2</td><td>0.66</td><td>0.70</td><td>0.72</td><td>0.69</td></tr><tr><td>uni</td><td>4.36</td><td>5.35</td><td>5.03</td><td>5.47</td><td>virchow</td><td>0.67</td><td>0.71</td><td>0.72</td><td>0.68</td></tr><tr><td>virchow</td><td>4.34</td><td>5.35</td><td>5.01</td><td>5.42</td><td>h0-mini</td><td>0.68</td><td>0.71</td><td>0.72</td><td>0.71</td></tr><tr><td>h0-mini</td><td>4.30</td><td>5.44</td><td>4.97</td><td>5.36</td><td>uni</td><td>0.67</td><td>0.72</td><td>0.72</td><td>0.70</td></tr><tr><td rowspan=4 colspan=10>h-optimus-0virchow2h-optimus-1 4.09 5.01 5.05BrainColonLung Skin              BrainColonLung0  5  1  15  20  2  30      00   20   40   99   0.8   1.0MAE                               R2</td></tr><tr><td>4.30</td><td>5.10</td><td>4.84</td><td>5.13</td><td>virchow2</td><td>0.69</td><td>0.73</td><td></td><td></td></tr><tr><td>4.89</td><td>h-optimus-1</td><td>0.71</td><td></td><td>0.70</td><td></td></tr><tr><td>Skin</td></tr></table>

C

![](images/page_19_chart_6.jpg)

d

![](images/page_19_chart_8.jpg)

Extended Data Fig. 3 | See next page for caption.

**Extended Data Fig. 3 | Demonstration of the generalization of tissue clocks across various pathology foundation models. a)** Description of the main characteristics of the models used. **b)** Performance of the pathology foundation models (mean absolute error, top; coefficient of determination, bottom) in prediction of age from WSIs. **c)** Association between age gaps and the length of telomeres in the same samples. A negative coefficient denotes that with higher age telomeres tend to be shorter. Two-sided t-test for the regression coefficient, unadjusted p-value. **d)** Association between age gaps and the incidence of comorbidity. Two-sided t-test for the regression coefficient, unadjusted p-value. \* p-value < 0.05.

a

![](images/page_21_chart_3.jpg)

Extended Data Fig. 4 | See next page for caption.

**Extended Data Fig. 4 | Application of histological tissue-clocks in independent cohorts. a)** Cross-application of clocks derived from the GTEx cohort on the independent cohorts. Note that clocks trained on the corresponding tissue (diagonal) show the highest degree of agreement between estimated and true chronological age of the donors. The shaded area represents 95% CI of the regression line. **b)** Bland-Altman plots to assess agreement between predicted

biological age and chronological age. The x-axis indicates the mean agreement between chronological and biological age, whereas the y-axis indicates the bias (b), defined as the mean difference between predicted and chronological age, with 95% confidence interval. Limits of agreement (LOA) computed as bias ± 1.96 × standard deviation of differences are indicated.

![](images/page_23_chart_2.jpg)

Chronological age

![](images/page_23_chart_4.jpg)

Chronological age

![](images/page_23_chart_6.jpg)

Chronological age

![](images/page_23_chart_8.jpg)

![](images/page_23_chart_9.jpg)

![](images/page_23_chart_10.jpg)

Biological age histology (Virchow2) Biological age histology (Virchow2) Biological age histology (Virchow2)

![](images/page_23_chart_12.jpg)

Age gap histology (Virchow2)

![](images/page_23_chart_14.jpg)

Age gap histology (Virchow2)

![](images/page_23_chart_16.jpg)

Age gap histology (Virchow2)

Extended Data Fig. 5 | Relationship between histologically derived biological age and age gaps and DNA methylation for an independent cohort of lung samples. Scatter plot with estimated biological age or age gaps for either of the two methods. We note considerable agreement between histological and DNAme-derived estimates.

a

![](images/page_24_chart_3.jpg)

b

C

![](images/page_24_image_6.jpg)

![](images/page_24_image_7.jpg)

Extended Data Fig. 6 | Characterization of histological features associated with age gaps using multi-modal text-image models. a) Heatmap with the terms with highest value for each organ. b) Heatmap of changes in text terms with biological age estimates. c) Same as b) but as a volcano plot where the y-axis is the FDR-adjusted −log10(p-value).

![](images/page_25_chart_2.jpg)

dependent on estimated DNA methylation age gap (n = 922 human donors). Data are represented as mean ± 95% CI. e) Pearson correlation values of DNA methylation and histological clocks. f) Illustration of the predictions of 3 most well correlated DNA methylation clocks and the predicted biological age from histological clocks. g) Relationship between predicted age gaps in the AltumAge DNA methylation clock and the age gap from histology.

**Extended Data Fig. 7 | Comparison of performance of tissue clocks to DNA methylation clocks. a)** Mean absolute error for a variety of established DNA methylation clocks applied to the GTEx cohort (987 samples). **b)** Illustration of the 3 best performing DNA methylation clocks. **c)** Relationship between predicted age gaps using the Horvath2013 DNA methylation clock and telomere lengths of the same tissue samples. **d)** Enrichment of pathological terms

a

![](images/page_26_chart_3.jpg)

Age gaps vs telomere lengths

![](images/page_26_chart_5.jpg)

b

![](images/page_26_chart_7.jpg)

Age gaps vs pathologies

![](images/page_26_chart_9.jpg)

C

![](images/page_26_chart_11.jpg)

Extended Data Fig. 8 | Comparison of biological enrichment of tissue clocks to DNA methylation clocks. The effect size and significance of the association between age gaps derived by each modality and three classes of outcome are

Age gaps vs morbidities

![](images/page_26_chart_14.jpg)

shown for various predictors: a) telomere length, b) pathology and c) morbidity. The P-value was calculated using two-sided t-test for the regression coefficient without adjustment.

a

![](images/page_27_image_3.jpg)

b

![](images/page_27_image_5.jpg)

C

d

![](images/page_27_chart_8.jpg)

Extended Data Fig. 9 | Association of tissue-specific age gaps with individuallevel factors. a-b) Coefficients of association between tissue-specific age gaps and known factors from female a) or male b) individuals. c) Log fold enrichment

e

of effects between female and male individuals. d-e) Log fold enrichment between female and male individuals in the overall association with known factors d) and tissues e).

a

![](images/page_28_chart_3.jpg)

![](images/page_28_chart_4.jpg)

![](images/page_28_chart_5.jpg)

C

![](images/page_28_chart_7.jpg)

d

![](images/page_28_chart_9.jpg)

![](images/page_28_chart_10.jpg)

Extended Data Fig. 10 | See next page for caption.

![](images/page_28_chart_12.jpg)

Tissue-specific age gap predicted from blood

**Extended Data Fig. 10 | Performance of tissue-specific age gaps predicted from blood. a)** Distribution of estimated coefficients (top) or model residuals (bottom) for each organ. **b)** Performance metrics for each of the blood-based predictors. **c)** Correlation between blood-based predicted tissue-specific histological age gaps and telomere lengths for each tissue. **d)** As in c) but illustrating the relationship for each sample in each tissue. The Pearson

correlation value is indicated in the upper left corner of each plot. The shaded area represents 95% CI of the regression line. **e)** Correlation between chronological age (top) or blood-based tissue-specific histological age gaps (bottom) with incidence of tissue specific pathology. Each point is a tissuepathology pair.

# natureportfolio

Corresponding author(s): Andre Rendeiro

Last updated by author(s): Jun 15, 2026

## Reporting Summary

Nature Portfolio wishes to improve the reproducibility of the work that we publish. This form provides structure for consistency and transparency in reporting. For further information on Nature Portfolio policies, see our Editorial Policies and the Editorial Policy Checklist.

## Statistics

For all statistical analyses, confirm that the following items are present in the figure legend, table legend, main text, or Methods section.

n/a | Confirmed

The exact sample size (n) for each experimental group/condition, given as a discrete number and unit of measurement

A statement on whether measurements were taken from distinct samples or whether the same sample was measured repeatedly

Thestatisticawxtechiuesin e Mthodssection

A description of all covariates tested

A description of any assumptions or corrections, such as tests of normality and adjustment for multiple comparisons

A full description of the statistical parameters including central tendency (e.g. means) or other basic estimates (e.g. regression coefficient) X AND variation (e.g. standard deviation) or associated estimates of uncertainty (e.g. confidence intervals)

For null hypothesis testing, the test statistic (e.g. F, t, r) with confidence intervals, effect sizes, degrees of freedom and P value noted Give P values as exact values whenever suitable.

For Bayesian analysis, information on the choice of priors and Markov chain Monte Carlo settings

For hierarchical and complex designs, identification of the appropriate level for tests and full reporting of outcomes

Estimates of effect sizes (e.g. Cohen's d, Pearson's r), indicating how they were calculated

Our web collection on statistics for biologists contains articles on many of the points above.

## Software and code

Policy information about availability of computer code

Data collection No software was used for data collection.

Data analysis No proprietary software was used. Open source software: anndata>=0.11.3, click>=8.1.8, csbdeep>=0.8.1, fastai>=2.7.18, fastcluster>=1.2.6, gseapy>=1.1.7, h5py>=3.12.1, imageio>=2.37.0, ipython>=9.0.2, matplotlib>=3.10.0, networkx>=3.4.2, numpy>=1.26.4, opencvpython>=4.11.0.86, openslide-bin>=4.0.0.6, openslide-python>=1.4.1, pandas>=2.2.3, parmap>=1.7.0, pingouin>=0.5.5, pymde>=0.1.18, pytorch-lightning>=2.5.0.post0, requests>=2.32.3, scanpy>=1.10.4, scikit-image>=0.25.0, scikit-learn>=1.6.1, scipy>=1.15.1, seaborn>=0.13, shapely>=2.0.6, squidpy>=1.6.1, stardist>=0.9.1, statsmodels>=0.14.4, tifffile>=2025.1.10, torch>=2.0, torchmetrics>=1.6.1, torchsummary>=1.5.1, torchvision>=0.20.1, tqdm>=4.67.1, tqdm-loggable>=0.2, urlpath>=1.2.0, xgboost>=2.1.3, zarr<3.0.0, scikitnetwork>=0.33.3, fancyimpute>=0.7.0, einops>=0.8.1, mvlearn>=0.4.1, bs4>=0.0.2, Ixml>=6.0.1, openpyxl>=3.1.5, pandarallel>=1.6.5, tenacity>=9.1.2, marsilea>=0.5.6, textstat>=0.7.10, lazyslide>=0.9.1, open-clip-torch<3, marsilea>=0.5.6

For manuscripts utilizing custom algorithms or software that are central to the research but not yet described in published literature, software must be made available to editors and reviewers. We strongly encourage code deposition in a community repository (e.g. GitHub). See the Nature Portfolio guidelines for submitting code & software for further information.

<table><tr><td>Please select the one below that is the best fit for your research. If you are not sure, read the appropriate sections before making your selection.</td></tr><tr><td></td></tr><tr><td>Ecological, evolutionary &amp; environmental sciences Life sciences Behavioural &amp; social sciences <img src="images/page_31_table_image_0_1.jpg"/></td></tr><tr><td>For a reference copy of the document with all sections, see nature.com/documents/nr-reporting-summary-flat.pdf</td></tr></table>

## Data

Policy information about availability of data

All manuscripts must include a data availability statement. This statement should provide the following information, where applicable

\- Accession codes, unique identifiers, or web links for publicly available datasets

\- A description of any restrictions on data availability

\- For clinical datasets or third party data, please ensure that the statement adheres to our policy

GTEx whole slide images. RNA expression and DNA methylation data are available from its portal (https://gtexportal.org). The phenotypic data for the individuals are available from the dbGaP platform under accession phs000424.v9.p2. We make available the balanced datasets used to fine tune vision models at the following publicly available repository: https://doi.org/10.5281/zenodo.13330659. Processed data for the GTEx cohort is available at https://10.5281/zenodo.20709093.Restrictions apply to the availability of the datasets derived from post-mortem brain, skin, and lung samples that were used retrospectively for this project with institutional permission and are, thus, not publicly available. Data from the validation cohorts are available from GEO with accessions GSE66573, GSE72420, GSE72509, GSE84891, GSE89403, GSE102114, GSE109313, GSE110685, GSE111459, GSE112087, GSE113386, GSE120691, GSE123658, GSE123786/7, GSE124548 GSE125512, GSE129752, GSE131475, GSE134080, GSE136053, GSE136371, GSE143507, GSE147931/33, GSE151282, GSE159121, GSE160268, GSE161196, GSE161731, GSE162828, GSE169687, GSE171770, GSE174056, GSE184050, GSE184876/7, GSE185263, GSE186593, GSE187429, GSE199819, GSE206250, GSE206648, GSE208405, GSE212610, GSE222408.

## Research involving human participants, their data, or biological material

Policy information about studies with human participants or human data. See also policy information about sex, gender (identity/presentation), and sexual orientation and race, ethnicity and racism

Reporting on sex and gender

We used the "Sex" variable available from the GTEx project. To maximize the sample size, models were trained across all donors using sex as a covariate, but we performed an associative analysis of demographic, lifestyle, and clinical factors in relation to age for each sex separately and report those metrics. Individual-level data will not be shared to comply with the policies from the GTEx project and dbGAP.

## Reporting on race, ethnicity, or

other socially relevant

Race or ethnicity were not used in this study focusing on biological age estimation, as the GTEx dataset has known imbalances in racial and ethnic representaiton, limiting statistical power for subgroup analysis.

groupings

Population characteristics

983 individuals who experienced incidental death (no terminal disease) and whose tissues were collected under a rapid autopsy protocol. Ages ranged from 20 to 70 years old, with 33% female, 85% White, 13 % Black or African American, 1% Asian, 0.3% American Indian or Alaskan native.

Recruitment

The individuals were recruited by the GTEx project.

Ethics oversight

This study used publicly available data from the GTEx consortium, which was collected under protocols approved by the institutional review boards at participating institutions. Analysis of data from deceased donors is not classified as human subject research. The research adhered to all relevant guidelines for human data usage, as outlined by the GTEx consortium and relevant authorities.

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Field-specific reporting

## Life sciences study design

<table><tr><td colspan="2">All studies must disclose on these points even when the disclosure is negative.</td></tr><tr><td>Sample size</td><td>No statistical methods were used to predetermine sample size due to the predetermined sample availability of the GTEx Project.</td></tr><tr><td>Data exclusions</td><td>3 samples were excluded from the study as they were annotated with the wrong tissue label: GTEX-1GMR2-0426&#x27;, &#x27;GTEX-1S82U-0426&#x27;, &#x27;GTEX-11ZTS-0426&#x27;.</td></tr><tr><td>Replication</td><td>We employed 5 fold cross validation to train tissue-based predictors and validated the blood based predictors in independent cohorts.</td></tr><tr><td>Randomization</td><td>The main target variable was chronological age which is provided by the GTEx dataset as an integer in years for each donor. We added covariates for ischemic time in minutes, sex, and mode of death. For the blood-based cohort the group allocation was predetermined by sample availability.</td></tr></table>

Blinding was not feasible due to the inherent nature of model development and our goal of achieving biological interpretation for the observations. The main target variable - biological age estimation - was derived computationally, minimiying subjective bias in result interpretation. Additionally potential sources of bias were mitigated through objective quantitative metrics (cross validation, shuffled age controls, independent validation cohorts).

## Behavioural & social sciences study design

All studies must disclose on these points even when the disclosure is negative.

|  | Briefly describe the study type including whether data are quantitative, qualitative, or mixed-methods (e.g. qualitative cross-sectional, |
| --- | --- |
|  | quantitative experimental, mixed-methods case study). State the research sample (e.g. Harvard university undergraduates, villagers in rural India) and provide relevant demographic |
| Research sample | information (e.g. age, sex) and indicate whether the sample is representative. Provide a rationale for the study sample chosen. For studies involving existing datasets, please describe the dataset and source. |
|  | predetermine sample size OR if no sample-size calculation was performed, describe how sample sizes were chosen and provide a rationale for why these sample sizes are sufficient. For qualitative data, please indicate whether data saturation was considered, and what criteria were used to decide that no further sampling was needed. |
| Data collection | Provide details about the data collection procedure, including the instruments or devices used to record the data (e.g. pen and paper, computer, eye tracker, video or audio equipment) whether anyone was present besides the participant(s) and the researcher, and whether the researcher was blind to experimental condition and/or the study hypothesis during data collection. |
| Timing | Indicate the start and stop dates of data collection. If there is a gap between collection periods, state the dates for each sample cohort. |
| Data exclusions | If no data were excluded from the analyses, state so OR if data were excluded, provide the exact number of exclusions and the rationale behind them, indicating whether exclusion criteria were pre-established. |
| Non-participation | State how many participants dropped out/declined participation and the reason(s) given OR provide response rate OR state that no participants dropped out/declined participation. |
| Randomization | If participants were not allocated into experimental groups, state so OR describe how participants were allocated to groups, and if allocation was not random, describe how covariates were controlled. |

## Ecological, evolutionary & environmental sciences study design

All studies must disclose on these points even when the disclosure is negative.

|  | Briefly describe the study. For quantitative data include treatment factors and interactions, design structure (e.g. factorial, nested, |
| --- | --- |
| Study description | hierarchical), nature and number of experimental units and replicates. |
| Research sample | Describe the research sample (e.g. a group of tagged Passer domesticus, all Stenocereus thurberi within Organ Pipe Cactus National Monument), and provide a rationale for the sample choice. When relevant, describe the organism taxa, source, sex, age range and any manipulations. State what population the sample is meant to represent when applicable. For studies involving existing datasets, describe the data and its source. |
| Sampling strategy | Note the sampling procedure. Describe the statistical methods that were used to predetermine sample size OR if no sample-size calculation was performed, describe how sample sizes were chosen and provide a rationale for why these sample sizes are sufficient. |
| Data collection | Describe the data collection procedure, including who recorded the data and how. |
| Timing and spatial scale | Indicate the start and stop dates of data collection, noting the frequency and periodicity of sampling and providing a rationale for these choices. If there is a gap between collection periods, state the dates for each sample cohort. Specify the spatial scale from which the data are taken |
| Data exclusions | If no data were excluded from the analyses, state so OR if data were excluded, describe the exclusions and the rationale behind them, indicating whether exclusion criteria were pre-established. |
| Reproducibility | Describe the measures taken to verify the reproducibility of experimental findings. For each experiment, note whether any attempts to repeat the experiment failed OR state that all attempts to repeat the experiment were successful. |
| Randomization | Describe how samples/organisms/participants were allocated into groups. If allocation was not random, describe how covariates were controlled. If this is not relevant to your study, explain why. |
| Blinding | Describe the extent of blinding used during data acquisition and analysis. If blinding was not possible, describe why OR explain why blinding was not relevant to your study. |

Yes

No

## Field work, collection and transport

| Field conditions | Describe the study conditions for field work, providing relevant parameters (e.g. temperature, rainfall). |
| --- | --- |
| Location | State the location of the sampling or experiment, providing relevant parameters (e.g. latitude and longitude, elevation, water depth). |
| Access &amp; import/export | Describe the efforts you have made to access habitats and to collect and import/export your samples in a responsible manner and in compliance with local, national and international laws, noting any permits that were obtained (give the name of the issuing authority, the date of issue, and any identifying information). |
| Disturbance | Describe any disturbance caused by the study and how it was minimized. |

## Reporting for specific materials, systems and methods

We require information from authors about some types of materials, experimental systems and methods used in many studies. Here, indicate whether each material, system or method listed is relevant to your study. If you are not sure if a list item applies to your research, read the appropriate section before selecting a response.

| n/a | Involved in the study |  |  |
| --- | --- | --- | --- |
|  | Antibodies | n/a ć | Involved in the study ChIP-seq |
|  | Eukaryotic cell lines | X | Flow cytometry |
|  | Palaeontology and archaeology | X | MRI-based neuroimaging |
| X | Animals and other organisms |  |  |
|  | Clinical data |  |  |
|  |  | Dual use research of concern |  |
|  | Plants |  |  |
|  |  |  |  |

## Antibodies

| Antibodies used | Describe all antibodies used in the study; as applicable, provide supplier name, catalog number, clone name, and lot number. |
| --- | --- |
| Validation | Describe the validation of each primary antibody for the species and application, noting any validation statements on the manufacturer's website, relevant citations, antibody profiles in online databases, or data provided in the manuscript. |

## Eukaryotic cell lines

<table><tr><td colspan="2">Policy information about cell lines and Sex and Gender in Research</td></tr><tr><td>Cell line source(s)</td><td>State the source of each cell line used and the sex of all primary cell lines and cells derived from human participants or vertebrate models.</td></tr><tr><td>Authentication</td><td>Describe the authentication procedures for each cell line used OR declare that none of the cell lines used were authenticated.</td></tr><tr><td>Mycoplasma contamination</td><td>Confirm that all cell lines tested negative for mycoplasma contamination OR describe the results of the testing for mycoplasma contamination OR declare that the cell lines were not tested for mycoplasma contamination.</td></tr><tr><td>Commonly misidentified lines (See ICLAC register)</td><td>Name any commonly misidentified cell lines used in the study and provide a rationale for their use.</td></tr></table>

## Palaeontology and Archaeology

| Specimen provenance | Provide provenance information for specimens and describe permits that were obtained for the work (including the name of the issuing authority, the date of issue, and any identifying information). Permits should encompass collection and, where applicable, export. |
| --- | --- |
| Specimen deposition | Indicate where the specimens have been deposited to permit free access by other researchers. |
| Datingmethods | (If new dates are provided, describe how they were obtained (e.g. collection, storage, sample pretreatment and measurement), where |
| Dating methods | they were obtained (i.e. lab name), the calibration program and the protocol for quality assurance OR state that no new dates are provided. |

Tick this box to confirm that the raw and calibrated dates are available in the paper or in Supplementary Information

| Ethics oversight | Identify the organization(s) that approved or provided guidance on the study protocol, OR state that no ethical approval or guidance was required and explain why not. |
| --- | --- |

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Animals and other research organisms

Policy information about studies involving animals; ARRIVE guidelines recommended for reporting animal research, and Sex and Gender in Research

<table><tr><td colspan="2">Research</td></tr><tr><td>Laboratory animals</td><td>For laboratory animals, report species, strain and age OR state that the study did not involve laboratory animals.</td></tr><tr><td>Wild animals</td><td>Provide details on animals observed in or captured in the field; report species and age where possible. Describe how animals were caught and transported and what happened to captive animals after the study (if killed, explain why and describe method; if released, say where and when) OR state that the study did not involve wild animals.</td></tr><tr><td>Reporting on sex</td><td>Indicate if findings apply to only one sex; describe whether sex was considered in study design, methods used for assigning sex. Provide data disaggregated for sex where this information has been collected in the source data as appropriate; provide overall numbers in this Reporting Summary. Please state if this information has not been collected. Report sex-based analyses where performed, justify reasons for lack of sex-based analysis.</td></tr><tr><td>Field-collected samples</td><td>For laboratory work with field-collected samples, describe all relevant parameters such as housing, maintenance, temperature, photoperiod and end-of-experiment protocol OR state that the study did not involve samples collected from the field.</td></tr><tr><td>Ethics oversight</td><td>Identify the organization(s) that approved or provided guidance on the study protocol, OR state that no ethical approval or guidance was required and explain why not.</td></tr></table>

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Clinical data

<table><tr><td colspan="2">Policy information about clinical studies</td></tr><tr><td></td><td>All manuscripts should comply with the ICMJE guidelines for publication of clinical research and a completed CONSORT checklist must be included with all submissions</td></tr><tr><td>Clinical trial registration</td><td>Provide the trial registration number from ClinicalTrials.gov or an equivalent agency.</td></tr><tr><td>Study protocol</td><td>Note where the full trial protocol can be accessed OR if not available, explain why.</td></tr><tr><td>Data collection</td><td>Describe the settings and locales of data collection, noting the time periods of recruitment and data collection.</td></tr><tr><td>Outcomes</td><td>Describe how you pre-defined primary and secondary outcome measures and how you assessed these measures.</td></tr></table>

## Dual use research of concern

Policy information about dual use research of concern

## Hazards

Could the accidental, deliberate or reckless misuse of agents or technologies generated in the work, or the application of information presented in the manuscript, pose a threat to:

No Yes Public health National security Crops and/or livestock Ecosystems Any other significant area

## Experiments of concern

Does the work involve any of these experiments of concern:

No Yes Demonstrate how to render a vaccine ineffective Confer resistance to therapeutically useful antibiotics or antiviral agents Enhance the virulence of a pathogen or render a nonpathogen virulent Increase transmissibility of a pathogen Alter the host range of a pathogen Enable evasion of diagnostic/detection modalities Enable the weaponization of a biological agent or toxin Any other potentially harmful combination of experiments and agents

## Plants

| N/A Seed stocks |  |
| --- | --- |
| Novel plant genotypes | N/A |
|  |  |
| Authentication | N/A |

## ChlP-seq

## Data deposition

Confirm that both raw and final processed data have been deposited in a public database such as GEO

Confirm that you have deposited or provided access to graph files (e.g. BED files) for the called peaks.

| Data access links May remain private before publication. | For "Initial submission" or "Revised version" documents, provide reviewer access links. For your "Final submission" document, provide a link to the deposited data. |
| --- | --- |
| Files in database submission | Provide a list of all files available in the database submission. |
| Genome browser session (e.g. UCSC) | Provide a link to an anonymized genome browser session for "Initial submission" and "Revised version" documents only, to enable peer review. Write "no longer applicable" for "Final submission" documents. |

## Methodology

|  |  |
| --- | --- |
| Replicates | Describe the experimental replicates, specifying number, type and replicate agreement. |
| Sequencing depth | Describe the sequencing depth for each experiment, providing the total number of reads, uniquely mapped reads, length of reads and whether they were paired- or single-end. |
| Antibodies | Describe the antibodies used for the ChiP-seq experiments; as applicable, provide supplier name, catalog number, clone name, and lot number. |
| Peak calling parameters | Specify the command line program and parameters used for read mapping and peak calling, including the ChlP, control and index files used. |
| Data quality | Describe the methods used to ensure data quality in full detail, including how many peaks are at FDR 5% and above 5-fold enrichment. |
| Software | Describe the software used to collect and analyze the ChlP-seq data. For custom code that has been deposited into a community repository, provide accession details. |

## Flow Cytometry

## Plots

Confirm that:

The axis labels state the marker and fluorochrome used (e.g. CD4-FITC).

] The axis scales are clearly visible. Include numbers along axes only for bottom left plot of group (a 'group' is an analysis of identical markers).

All plots are contour plots with outliers or pseudocolor plots.

A numerical value for number of cells or percentage (with statistics) is provided.

## Methodology

Sample preparation

Instrument

Software

Cell population abundance

Gating strategy

Tick this box to confirm that a figure exemplifying the gating strategy is provided in the Supplementary Information.

## Magnetic resonance imaging

## Experimental design

Design type

Design specifications

Behavioral performance measures

Acquisition Imaging type(s)

Field strength

Sequence & imaging parameters

Area of acquisition

Diffusion MRI

□Used

Not used

## Preprocessing

Preprocessing software

Normalization

Normalization template

Noise and artifact removal

Volume censoring

## Statistical modeling & inference

Model type and settings

Effect(s) tested

Specify type of analysis:

Whole brain

ROI-based

Both

Statistic type for inference

(See Eklund et al. 2016)

Correction

## Models & analysis

n/a | Involved in the study

Functional and/or effective connectivity

Graph analysis

Multivariate modeling or predictive analysis

Functional and/or effective connectivity

Graph analysis

Multivariate modeling and predictive analysis