# Spatial proteogenomic profiling uncovers sensitization strategies for antibody-drug conjugate in HER2-positive breast cancer

Graphical abstract

![](images/page_0_image_4.jpg)

## Highlights

• H3K27ac level in HER2+ breast cancer cell promotes ADC efficacy

• Collagen+ fibroblast mediates ADC resistance in HER2+ breast cancer

• An ADC barrier prediction model based on spatial cellular neighborhoods was built

## Authors

Yu-Wen Cai (蔡毓文), Shu-Han Jia (贾书涵), Hao Wang (王浩), ..., Zhi-Ming Shao (邵志敏), Han-Dong Sun (孙汉东), Ke-Da Yu (余科达)

## Correspondence

[sunhandong@njmu.edu.cn](mailto:sunhandong@njmu.edu.cn) (H.-D.S.), [yukeda@fudan.edu.cn](mailto:yukeda@fudan.edu.cn) (K.-D.Y.)

## In brief

Cai et al. report that high cancer-cell H3K27ac boosts antibody-drug conjugate (ADC) efficacy by promoting ERBB2 transcription in HER2-positive breast cancer, whereas collagen-positive fibroblasts cause ADC resistance. These findings suggest that combining ADC with histone deacetylase inhibitor chidamide or collagen-depleting agent losartan may augment ADC efficacy in treating HER2-positive breast cancer.

**Article**

# Spatial proteogenomic profiling uncovers sensitization strategies for antibody-drug conjugate in HER2-positive breast cancer

Yu-Wen Cai (蔡毓文),<sup>1,6</sup> Shu-Han Jia (贾书涵),<sup>1,6</sup> Hao Wang (王浩),<sup>2,6</sup> Hong Hu (胡泓),<sup>3,6</sup> Yan-Wu Zhang (张彦武),<sup>4</sup> Zhi-Ming Shao (邵志敏),<sup>1</sup> Han-Dong Sun (孙汉东),<sup>5</sup>,\* and Ke-Da Yu (余科达)<sup>1,7</sup>,\*

<sup>1</sup>Department of Breast Surgery, Fudan University Shanghai Cancer Center and Cancer Institute, Department of Oncology, Shanghai Medical College, Fudan University, Shanghai 200032, P.R. China

<sup>2</sup>Department of Breast, Sichuan Clinical Research Center for Cancer, Sichuan Cancer Hospital & Institute, Sichuan Cancer Center, Affiliated Cancer Hospital of University of Electronic Science and Technology of China, Chengdu 610044, China

<sup>3</sup>Division of Breast Surgery, Department of General Surgery, Shenzhen People’s Hospital, The Second Clinical Medical College, Jinan University, The First Affiliated Hospital, Southern University of Science and Technology, Shenzhen, Guangdong 518020, China

<sup>4</sup>Department of Breast Surgery, the Third Affiliated Hospital of Zhengzhou University, No. 7 Kangfuqian Street, Erqi District, Zhengzhou 450052, China

<sup>5</sup>Department of Breast, Women’s Hospital of Nanjing Medical University, Nanjing Women and Children’s Healthcare Hospital, Nanjing 210004, China

<sup>6</sup>These authors contributed equally

<sup>7</sup>Lead contact

\*Correspondence: [sunhandong@njmu.edu.cn](mailto:sunhandong@njmu.edu.cn) (H.-D.S.), [yukeda@fudan.edu.cn](mailto:yukeda@fudan.edu.cn) (K.-D.Y.) [https://doi.org/10.1016/j.xcrm.2026.102987](https://doi.org/10.1016/j.xcrm.2026.102987)

## SUMMARY

Antibody-drug conjugates (ADCs) have transformed the treatment of HER2-positive breast cancer, yet resistance remains poorly understood. Using imaging mass cytometry, we profiled 157 regions of interest comprising 912,360 single cells from 47 HER2-positive/hormone receptor-negative breast cancers treated with SHR-A1811 in the FASCINATE-N trial. Spatial proteomic analyses identified two determinants of ADC response: elevated tumor-cell H3K27ac expression was associated with improved ADC efficacy, whereas collagen-positive fibroblasts mediated resistance. Combining ADC with the histone deacetylase inhibitor chidamide or the collagen-modulating agent losartan produced synergistic antitumor effects in preclinical models. These biomarkers and therapeutic vulnerabilities were independently validated in patients with advanced HER2-positive disease receiving trastuzumab deruxtecan. Moreover, based on these spatial features, we developed a clinically applicable ADC barrier prediction model that can be implemented using multiplex immunofluorescence. Taken together, our findings reveal actionable spatial determinants of ADC efficacy and suggest potential combination therapeutic strategies.

## INTRODUCTION

Human epidermal growth factor receptor 2-positive (HER2+) breast cancer accounts for approximately 15%–20% of all breast cancer cases and is characterized by aggressive behavior and poor prognosis.<sup>1</sup> Since the approval of trastuzumab in the late 1990s, HER2-targeted therapy has evolved from monoclonal antibodies and tyrosine kinase inhibitors to the present generation of antibody-drug conjugates (ADCs).<sup>2,3</sup> By combining the precise targeting of antibodies with potent cytotoxic payloads, ADCs have demonstrated strong therapeutic efficacy in HER2+ breast cancer.<sup>4–6</sup> Furthermore, continuous advances in linker optimization and payload selection have further enhanced the development of ADCs.<sup>7,8</sup> These attributes underscore the pivotal role that ADCs are poised to play in the future management of HER2+ breast cancer.

Nevertheless, there is still a considerable proportion of patients who did not respond to ADCs. The pathological complete response (pCR) rate for ADC monotherapy varies from 43.0% (for T-DXd)<sup>9</sup> to 63.2% (for SHR-A1811).<sup>10</sup> For the remaining patients who did not achieve pCR, there is an urgent need to explore the underlying resistance mechanisms and potential sensitization strategies.

FASCINATE-N is a phase 2 randomized trial that compared the efficacy and safety of the standard PCbHP regimen with SHR-A1811, a third-generation ADC with a drug-to-antibody ratio of 5.7.<sup>10</sup> SHR-A1811 consists of an anti-HER2 antibody conjugated to a topoisomerase I inhibitor payload (SHR9265), a derivative of exatecan. The promising efficacy achieved by SHR-A1811 in treating advanced HER2+ breast cancer and HER2 low-expression breast cancer<sup>11</sup> has made it an ideal candidate for studying ADC mechanisms. Our previous work,

![](images/page_2_image_2.jpg)

## Cell Reports Medicine Article

which integrated multi-omics data, preliminarily depicted the spatial determinants of neoadjuvant SHR-A1811 efficacy for HER2+ breast cancer in the FASCINATE-N trial.<sup>12</sup> A key effort in this direction utilized the Xenium spatial transcriptomics platform, which provides valuable gene expression data within its native tissue context.<sup>13</sup> However, this approach is inherently confined to the RNA level, which may not fully capture the post-translational regulatory landscape and functional protein activity that ultimately govern drug response and resistance mechanisms. Here, in this study, we designed to bridge this critical gap. We have pivoted from the primary goal of predicting sensitivity to directly tackling the challenge of ADC resistance. By implementing spatial proteomics sequencing, specifically via imaging mass cytometry (IMC),<sup>14</sup> we complemented and extended the existing transcriptomic view with a high-plex, functional readout of protein signaling and cellular communication within the tumor microenvironment. Moreover, we focused on the SHR-A1811 monotherapy cohort to ensure an unambiguous analysis, free from the confounding effects of combination therapies. By leveraging such structured and comprehensive research frameworks, our work provides a more direct and targeted investigation into the mechanisms of ADC resistance, positioning us to uncover sensitization strategies to enhance ADC efficacy for a broader patient population.

## RESULTS

## IMC sequencing overview

Among the 48 patients with HR− /HER2+ breast cancer who received SHR-A1811 monotherapy in the FASCINATE-N trial, one patient sample was unavailable. Consequently, 47 patients were included in the present study, of whom 34 achieved pCR and 13 were non-pCR. Pre-treatment biopsy samples from all 47 patients and surgical specimens from the 13 non-pCR patients were profiled using a 35-marker single-cell IMC panel (Figures 1A and 1B). In the pCR group, 87 regions of interest (ROIs) were selected from these 34 patients. For non-pCR patients, 35 ROIs were selected from baseline samples (non-pCR<sup>Pre</sup>) and another 35 ROIs from post-treatment samples (non-pCR<sup>Post</sup>). The main comparison of this study is between the pCR group and the non-pCR<sup>Pre</sup> group, in line with our aim to identify factors that may influence ADC therapeutic efficacy. The comparison between non-pCR<sup>Pre</sup> and non-pCR<sup>Post</sup> was mainly performed as a supplementary analysis to confirm certain findings, and the logic of this comparison is as follows: if a cell type or a functional marker is found to be significantly higher in the non-pCR<sup>Pre</sup> than in the pCR group, this factor may inhibit the efficacy of ADC. Furthermore, if this factor is also higher in the non-pCR<sup>Post</sup> than in the non-pCR<sup>Pre</sup> group, it suggests that ADC fails to eliminate this factor, resulting in a higher proportion after treatment, thereby further supporting that this factor can inhibit ADC efficacy. The full list of staining markers is summarized in Table S1, which includes not only conventional cell-type markers but also markers of post-translational modifications (e.g., the histone acetylation marker H3K27ac and the glycosylation marker O-GlcNAc), allowing assessment of protein modification states in relation to treatment response.

After quality control, we obtained 912,360 single cells from a total of 157 ROIs (Figures 1C and S1A). Unsupervised clustering identified 15 distinct cell phenotypes, encompassing epithelial, stromal, and immune cell populations (Figure 1C). The expression patterns of canonical lineage markers across these clusters are shown in Figure 1D, and the stepwise clustering process is detailed in Figure S1B. Representative pseudo-color images of selected markers are presented in Figures 1E and S1C, illustrating the spatial distribution and morphological context of different cell types within the tumor microenvironment.

To assess whether global cellular profiles differed by treatment response, we performed principal-component analysis on all 157 ROIs (Figure 1F). Notably, ROIs from pCR, non-pCR<sup>Pre</sup> (baseline), and non-pCR<sup>Post</sup> (post-treatment) samples formed partially overlapping but distinguishable clusters, suggesting that baseline cellular composition and post-treatment remodeling are both associated with response status.

We next examined the expression of lineage markers across the identified cell clusters (Figure 1G). As expected, canonical markers such as pan-cytokeratin (epithelial), CD45 (immune), and α-SMA (fibroblasts) showed specific enrichment in their corresponding cell types, confirming the validity of our clustering. Finally, we compared the cellular composition of each ROI stratified by response group (Figure 1H). At baseline, the non-pCR<sup>Pre</sup> group exhibited a distinct cellular composition compared with the pCR group, which laid the foundation for our subsequent analyses.

## Single-cell landscape and response to SHR-A1811

Figure 2A illustrates the cellular composition across the entire cohort. Epithelial cell constituted the largest proportion, followed by stromal cell. To identify cell types potentially associated with treatment response to SHR-A1811, we compared the proportions of different cell types among the pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups. In comparison with the non-pCR<sup>Pre</sup> group, the pCR group exhibited significantly lower proportions of fibroblast, neutrophil, and dendritic cell (DC) (Figures 2B and S2A),

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Figure 1. Profiling of HER2+ breast cancer biopsies using IMC</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(A and B) Schematic illustrating sample acquisition (A) and data generation (B). In the SHR-A1811 monotherapy cohort of the FASCINATE-N clinical trial, pre-neoadjuvant biopsies for each patient and post-surgery biopsies for non-pCR patients were collected and profiled using IMC. (C) t-SNE maps of IMC single-cell-level data, colored by cell type.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(D and E) t-SNE maps colored by expression of cell type identify genes (D), with the representative pseudo-color images presented (E).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(F) Principal-component analysis (PCA) of the 157 ROIs in pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups, with cell numbers in each ROI annotated.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(G) Overview of the marker expression on different cell types, with cell group, cluster, and size information annotated.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(H) Overview of the cell distributions in each ROI. Each column represents an ROI, with cell types annotated.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">All data are from one biological replicate. HER2, human epidermal growth factor 2; IMC, imaging mass cytometry; t-SNE, t-distributed stochastic neighbor embedding; pCR, pathological complete response; ROI, region of interest. DC, dendritic cell. Scale bars, 200 μm.</span></small>

![](images/page_4_chart_2.jpg)

![](images/page_4_chart_3.jpg)

![](images/page_4_chart_4.jpg)

B

![](images/page_4_image_6.jpg)

D

![](images/page_4_image_8.jpg)

C

![](images/page_4_image_10.jpg)

E

![](images/page_4_image_12.jpg)

![](images/page_4_image_13.jpg)

G

![](images/page_4_chart_15.jpg)

![](images/page_4_image_16.jpg)

H

![](images/page_4_chart_18.jpg)

together with significantly higher proportions of epithelial cell, endothelial cell, CD8+ T cell (Figures 2C–2E), CD4+ T cell, and regulatory T cell (Treg) (Figure S2A). These associations suggest that these cell types may be relevant to response to SHR-A1811.

Correlations among different cell types in the pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups are presented in Figures 2F, 2G, and S2B, respectively. Notably, a significantly negative correlation between DC and fibroblast was observed in the non-pCR<sup>Pre</sup> group, whereas a trend toward a positive correlation between these two cell types was noted in the pCR group (Figure 2F). In addition, a significantly negative correlation was found between CD8+ T cell and epithelial cell (Figure 2G). Given the established role of CD8+ T cells in anti-tumor immunity, this observed negative correlation is consistent with expectations and provides confidence in our analytical approach.

Marker expression profiles in the tumor microenvironment are displayed in Figures 2H, S2C, and S2D. Among the differentially expressed markers identified, we noticed H3K27ac, a histone acetylation marker. Its expression was significantly higher in epithelial cell in the pCR group compared with the non-pCR<sup>Pre</sup> group (Figure 2H), suggesting that elevated acetylation levels in epithelial cell may contribute to the response to SHR-A1811.

## Spatial landscape and response to SHR-A1811

To identify the spatial determinants of SHR-A1811 efficacy, we performed cellular neighborhood (CN) analysis based on the single-cell spatial landscape (Figure 3A). A total of 10 CNs were identified, and the cellular composition of each CN is shown in Figure 3B. The distributions of CNs across the pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups are displayed in Figure 3C. Notably, the proportion of CN3 was significantly lower in the pCR group compared with the non-pCR<sup>Pre</sup> group (Figures 3D and 3E). Pseudo-color representations of the remaining CNs are provided in Figure S3A. Correlations among different CNs in the pCR and non-pCR<sup>Pre</sup> groups are shown in Figure 3F, and those for the non-pCR<sup>Post</sup> group are shown in Figure S3B. It is noteworthy that CN3 and CN6 showed a significantly positive correlation in the non-pCR<sup>Pre</sup> group, whereas a negative, though not statistically significant, correlation was observed in the pCR group (Figure 3F). Marker expression profiles across CNs are pre-sented in Figures 3G and S3C.

To translate the sequenced spatial features into a clinically applicable tool, we developed an ADC barrier prediction (ABP) model by integrating spatial correlations among three key cell types: fibroblasts, endothelial cell, and epithelial cell (Figures 3H and 3I), considering the potential role of these cell types in regulating SHR-A1811 response as indicated in Figures 2B–2E. Of note, a lower ABP score indicates a spatial configuration more favorable for ADC response, whereas a higher ABP score reflects features associated with resistance. Applying the ABP model to our cohort revealed significantly higher scores in the non-pCR<sup>Pre</sup> group than in the pCR group, and further elevated scores in the non-pCR<sup>Post</sup> group compared with the non-pCR<sup>Pre</sup> group (Figure 3J). These results show that the residual disease in non-pCR patients exhibits spatial characteristics associated with higher ABP scores compared with their pre-treatment samples, suggesting potential enrichment of resistance-associated features following ADC treatment.

## H3K27ac+ epithelial cell predicts response to SHR-A1811

As mentioned above, the proportion of H3K27ac+ epithelial cell was significantly higher in the pCR group compared with the non-pCR<sup>Pre</sup> group (Figures 4A and 4B). We also noted that the proportion of H3K27ac+ epithelial cells was significantly higher in the residual cancer burden (RCB)-low group than in the RCB-high group, further suggesting that H3K27ac+ epithelial cells may promote the response to SHR-A1811 (Figure S4A). Marker expression profiles in H3K27ac+ and H3K27ac− epithelial cell are shown in Figure 4C. In H3K27ac+ epithelial cell, γH2AX expression was significantly elevated in the pCR group compared with the non-pCR<sup>Pre</sup> group, whereas STING and M6A expression levels were significantly lower (Figure 4D). Correlations between the proportions of H3K27ac+/− epithelial cell and other microenvironmental cell types are displayed in Figure 4E. Notably, a significant negative correlation was observed between the proportions of H3K27ac+/− epithelial cell and those of immune and myeloid cell types, including T cell, B cell, M1/M2 macrophage, and neutrophil (Figure 4E). Cellular interactions involving H3K27ac+ and H3K27ac− epithelial cells are illustrated in Figure 4F. The composition of cell types within a 25-μm distance around H3K27ac+ and H3K27ac epithelial cells is shown in Figures 4G and S4B, with collagen+ fibroblasts being the most abundant, followed by CD8+ T cell. Figure 4H depicts how cellular composition changes with increasing distance from H3K27ac+/− epithelial cell.

The distance from DC and CD4+ T cell to H3K27ac+ epithelial cell was significantly shorter than to H3K27ac− epithelial cell (Figure 4I), whereas the proportion of collagen+ fibroblast within 25 μm of H3K27ac+ epithelial cell was significantly lower compared with H3K27ac− epithelial cell (Figure S4C). These results suggest that DC and CD4+ T cells may be associated with the response seen in patients with higher H3K27ac+ epithelial cell proportions, while collagen+ fibroblasts may be associated with resistance. Comparisons of the distances from various microenvironmental cell types to H3K27ac+ epithelial cell across

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Figure 2. Single-cell landscape generated by IMC</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(A) Overview of cell type proportions.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(B–E) Comparisons of fibroblast (B), epithelial (C), endothelial (D), and CD8+ T cell (E) proportions among pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups, with the representative pseudo-color images presented (n = 157).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(F) Heatmap showing the correlations between different cell type proportions in pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups, with significance annotated.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(G) Scatter plot showing correlation between CD8+ T cell and epithelial proportions, with the representative pseudo-color images presented (n = 157).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(H) Dot plot comparing marker expression between pCR and non-pCR<sup>Pre</sup> groups on different cell types.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">All data are from one biological replicate. Results are median ± IQR. pCR, pathological complete response; DC, dendritic cell; IQR, interquartile range. Significance: \*p < 0.05, \*\*p < 0.01, \*\*\*p < 0.001, \*\*\*\*p < 0.0001. Scale bars, 200 μm.</span></small>

A

![](images/page_6_image_3.jpg)

B

![](images/page_6_chart_5.jpg)

C

![](images/page_6_image_7.jpg)

D

E

F

![](images/page_6_chart_11.jpg)

![](images/page_6_chart_12.jpg)

G

![](images/page_6_image_14.jpg)

![](images/page_6_chart_15.jpg)

![](images/page_6_chart_16.jpg)

![](images/page_6_chart_17.jpg)

H

![](images/page_6_image_19.jpg)

![](images/page_6_image_20.jpg)

**Figure 3. Spatial landscape and ADC efficacy prediction models**

(A) Schematic illustrating cellular neighborhood (CN) analyses.

(B) Heatmap showing cell type proportions in each CN.

(C) CN compositions in pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups.

(D) Comparisons of CN proportions among pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups (n = 157). the pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups are presented in Figure S4D. In the pCR group, collagen+ fibroblast and mast cell were located significantly farther from H3K27ac+ epithelial cell, whereas endothelial cell, Treg, and monocyte were positioned significantly closer compared with the non-pCR<sup>Pre</sup> group.

Another notable finding was the contrasting correlation of S100A4 expression between H3K27ac+ and H3K27ac− epithelial cell (Figures 4J and 4K). S100A4 has been linked to extracellular matrix collagen levels,<sup>15</sup> further underscoring the potential importance of collagen in modulating the response to SHR-A1811.

## Collagen+ fibroblast predicts resistance to SHR-A1811

The proportion of collagen+ fibroblast was significantly lower in the pCR group compared with the non-pCR<sup>Pre</sup> group (Figures 5A and 5B). Similarly, we noted that the proportion of collagen+ fibroblasts was significantly lower in the RCB-low group than in the RCB-high group, further suggesting that collagen+ fibroblasts may promote SHR-A1811 resistance (Figure S5A). Marker expression profiles in collagen+ and collagen− fibroblasts are shown in Figure 5C. In collagen+ fibroblast, γH2AX expression was significantly lower in the pCR group compared with the non-pCR<sup>Pre</sup> group, while STING and M6A expression levels were significantly higher (Figure 5D), a pattern opposite to that observed in H3K27ac+ epithelial cell. A significantly negative correlation was found between the proportion of collagen+ fibroblast and CD8+ T cell (Figure 5E). While this finding is consistent with the possibility that collagen+ fibroblasts may limit CD8+ T cell infiltration, we note that alternative explanations, such as the potential masking of fibroblasts by dense immune cell clusters, cannot be entirely excluded. Nonetheless, this observation, together with our spatial functional data described below, supports a potential role for collagen+ fibroblasts in modulating immune exclusion and ADC resistance. Cellular interactions involving collagen+ and collagen− fibroblast are illustrated in Figure 5F.

The composition of cell types within a 25-μm distance around collagen+ and collagen− fibroblasts is shown in Figures 5G and S5B. Aside from H3K27ac+ and H3K27ac− epithelial cell, M2 macrophage constituted the most abundant population. Figure 5H illustrates how cellular composition changes with increasing distance from collagen± fibroblast. Immune cells were located significantly closer to collagen+ fibroblast than to collagen− fibroblast (Figure 5I), whereas the proportion of myeloid cell within 25 μm of collagen+ fibroblast was significantly higher compared with collagen− fibroblast (Figure S5C). These observations provide spatial evidence consistent with a potential role for collagen+ fibroblasts in resistance to SHR-A1811.

Comparisons of the distances from various microenvironmental cell types to collagen+ fibroblast across the pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups are summarized in Figure S5D. In the pCR group, NK cell and mast cell were positioned significantly farther from collagen+ fibroblast, whereas endothelial cell, CD8+ T cell, M1 macrophage, and Treg were located significantly closer compared with the non-pCR<sup>Pre</sup> group.

Notably, cGAS expression showed an opposing correlation between collagen+ and collagen− fibroblast (Figures 5J and 5K), pointing to a potential involvement of immune-related pathways in collagen-associated resistance to SHR-A1811.

To further confirm the role of collagen in physically blocking immune cell infiltration, we next constructed a receiver operating characteristic curve using tumor-infiltrating lymphocytes ([TILs], defined by positivity for one of the following markers: CD3, CD4, CD8, Foxp3, CD56, or CD20) levels to predict pCR. The optimal cutoff proportion value for TILs was determined to be 14% (data not shown). Based on this cutoff value, we stratified the patients into 2 groups, and the results showed that the TIL-low group had a significantly higher proportion of collagen+ fibroblasts (Figure S5E), which further confirmed that collagen could pre-vent TIL infiltration. Of note, this cutoff is derived from IMC data and requires validation in independent cohorts using standardized H&E-based TIL assessment before clinical application. Beyond physically blocking the infiltration of immune cells, studies have also reported that collagen can induce an immunosuppressive microenvironment, thereby inhibiting immune cell function.<sup>16,17</sup> Given our previous finding that immune cells are critical for ADC response,12 we hypothesized that suppression of immune cell function represents another mechanism by which collagen mediates ADC resistance. To test this, we compared PD-1 expression levels on CD8+ T cells and TILs in the vicinity of collagen− versus collagen+ fibroblasts. The results demonstrated that immune cells surrounding collagen+ fibroblasts exhibited significantly higher PD-1 expression compared with those surrounding collagen− fibroblasts (Figures S5F and S5G). These spatial data are consistent with the hypothesis that collagen-rich niches may contribute to an immunosuppressive milieu that favors T cell exhaustion, a mechanism that could operate in parallel with the physical barrier effect.

## Chidamide and losartan could augment the efficacy of antibody-drug conjugate for HER2+ breast cancer

Given the findings that H3K27ac+ epithelial cell and collagen+ fibroblast were associated with response to SHR-A1811, we then tried to explore whether histone deacetylase inhibitor (HDACi) chidamide or collagen-depleting agent losartan<sup>18,19</sup> could exert synergistic effect with ADC for HER2+ breast cancer. The sensitivities of SKBR3 and BT474 breast cancer cells to SHR-A1811 and chidamide monotherapy are shown in Figures 6A, 6B, S6A, and S6B, respectively. The combination of the two agents showed a significant synergistic effect for both SKBR3 (Figure 6C) and BT474 cells (Figure S6C) in vitro.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(E) The representative pseudo-color images of CN3 in pCR and non-pCR<sup>Pre</sup> groups were presented.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(F) Heatmap showing the correlations between different CN proportions in pCR and non-pCR<sup>Pre</sup> groups, with significance annotated.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(G) Dot plot comparing marker expression between pCR and non-pCR<sup>Pre</sup> groups on different CNs.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(H and I) Schematic of ADC efficacy prediction (ABP) models (H), with the corresponding pseudo-color images presented (I).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(J) Comparisons of ABP scores, as calculated using models in (H), among pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups (n = 157).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">All data are from one biological replicate. Results are median ± IQR. pCR, pathological complete response; ADC, antibody-drug conjugate; DC, dendritic cell; IQR, interquartile range. Significance: \*p < 0.05, \*\*p < 0.01, \*\*\*p < 0.001, \*\*\*\*p < 0.0001. Scale bars, 200 μm.</span></small>

A

![](images/page_8_image_3.jpg)

B

C

![](images/page_8_image_6.jpg)

![](images/page_8_image_7.jpg)

D

![](images/page_8_chart_9.jpg)

![](images/page_8_image_10.jpg)

![](images/page_8_chart_11.jpg)

E

![](images/page_8_chart_13.jpg)

I

![](images/page_8_image_15.jpg)

![](images/page_8_image_16.jpg)

Figure 4. H3K27ac+ epithelial proportion is associated with response to SHR-A1811

(A and B) Comparisons of $\mathsf { H 3 K 2 7 a c ^ { + } }$ (left) and $\mathsf { H 3 K 2 7 a c ^ { - } }$ (right) epithelial proportions among $\mathsf { p C R } , \mathsf { n o n } \mathsf { - p C R } ^ { \mathsf { P r e } } ,$ and $\mathsf { n o n - } \mathsf { p C R } ^ { \mathsf { P o s t } }$ groups $( A ) ,$ with the representative pseudo-color images presented $( \mathsf { B } ) ~ ( n = 1 5 7 ) .$

(C and D) Dot plot comparing marker expression between pCR and $\mathsf { n o n - p C R ^ { P r e } }$ groups on $\mathsf { H 3 K 2 7 a c ^ { + / - } }$ − epithelial $( \mathbb { C } ) ,$ with the representative pseudo-color images presented (D).

## Cell Reports Medicine Article

Colony formation assays also indicated that SHR-A1811 combined with chidamide could exert significantly stronger inhibitory effect on the proliferation of SKBR3 (Figure S6D) and BT474 cells than SHR-A1811 alone (Figure S6E). Moreover, we also observed significantly synergistic effects of chidamide and SHR-A1811 in 2 HR− /HER2+ patient-derived organoid (PDO) models (Figure S6F). Similarly, we also observed significantly synergistic effects of SHR-A1811 and chidamide in 2 HR− / HER2+ patient-derived xenograft (PDX) models (Figure S6G), as well as in SKBR3 and BT474 cell line-derived xenograft models (Figure 6D). Considering the potential role of microenvironment in collagen+ fibroblast-mediated SHR-A1811 resistance, we assessed the efficacy of SHR-A1811 combined with losartan in BLAB/c mice (Figure 6E). As a result, SHR-A1811 combined with either chidamide or losartan could exert stronger inhibitory effects on tumor growth than SHR-A1811 alone (Figures 6F–6I). Existing studies have shown that in HR− / HER2+ breast cancer, the immune cell infiltration levels were significantly positively correlated with responsiveness to SHR-A1811. Given the reported role of collagen in hindering immune cell infiltration, we examined whether collagen reduction by losartan would affect CD8+ T cell infiltration. Indeed, immunofluorescent staining showed that compared with SHR-A1811 monotherapy, the combination with losartan resulted in lower collagen IV levels and higher CD8+ T cell infiltration (Figure 6J), consistent with the possibility that collagen may modulate ADC response in part through hindering immune cell infiltration.

To further validate the reliability of our findings, we then performed immunofluorescent staining on biopsies from the metastatic lesions of advanced HER2+ breast cancer patients (n = 45) treated with T-DXd, an earlier generation of ADC (Figure 6K). We observed that the ratio of H3K27ac/PanCK intensity was significantly higher, while the ratio of collagen IV/DAPI intensity was significantly lower in group R (complete response and partial response, n = 23) than that in group NR (progressive disease and stable disease, n = 22) (Figure 6L). We also observed that a high ratio of H3K27ac/PanCK intensity was associated with a better survival, while a high ratio of collagen IV/DAPI intensity was associated with a worse survival in these advanced HER2+ breast cancer patients (Figure 6M). These in vitro and in vivo data are consistent with our findings that higher H3K27ac+ epithelial cell proportions are associated with response to ADCs, while higher collagen+ fibroblast proportions are associated with resistance to ADCs.

## Tumor-intrinsic H3K27ac upregulates HER2 expression by promoting ERBB2 transcription

As mentioned above, SHR-A1811 carries a topoisomerase I inhibitor payload (SHR9265). To further explore the specific mechanism by which H3K27ac sensitizes SHR-A1811, we first explored whether this synergistic effect is dependent on payload. We investigated whether chidamide has a synergistic effect with another type of anti-HER2 ADC, disitamab vedotin, which carries a potent microtubule-disrupting agent monomethyl auristatin E as payload. The results, as shown in Figures S7A and S7B, demonstrated positive results, suggesting that the effect of chidamide is not dependent on the payload. To further explore the underlying sensitization mechanism, we analyzed anti-H3K27ac chromatin immunoprecipitation sequencing (ChIP-seq) data and found that, compared with the input group, the anti-H3K27ac group showed significant enrichment of the ERBB2 promoter (Table S2), which may directly explain why H3K27ac sensitizes ADC. To verify the observation, we treated SKBR3 and BT474 cell lines with chidamide and observed that both ERBB2 mRNA levels and the total HER2 protein levels were increased (Figures S7C–S7F). Furthermore, flow cytometry confirmed that chidamide treatment upregulated surface HER2 expression in different breast cancer cell lines including both HER2+ and HER2− cell lines (Figure S7G), providing strong evidence that upregulation of H3K27ac provides more targets for ADC drugs, thereby significantly sensitizing their therapeutic efficacy.

## DISCUSSION

The FASCINATE-N trial revealed that SHR-A1811 monotherapy achieved a pCR rate comparable to the standard TCbHP regimen with a favorable safety profile, underscoring its potential as a potent therapeutic agent for HER2+ breast cancer.10 Building upon these encouraging data, our study further explored ADC resistance mechanisms and potential combination strategies to broaden the population that could benefit from SHR-A1811. The spatial sequencing data, derived from over 150 ROIs and encompassing nearly 1 million cells, comprehensively characterized the protein expression and spatial architecture of HER2+ breast cancer biopsies from the FASCINATE-N trial, providing valuable insights for understanding ADC resistance mechanisms. Moreover, we constructed an efficacy prediction model for ADC efficacy based on these spatial data. Furthermore, validated by clinical samples that received T-DXd treatment, our findings may also be extrapolated to other ADC drugs, collectively underscoring the significant clinical translational value of our study.

Delving into the mechanistic underpinnings of ADC response, we identified a correlation between H3K27ac expression in epithelial cell and pCR. H3K27ac is an acetylation modification at the 27th lysine residue of histone H3 and is closely associated with transcriptional activation.<sup>20</sup> H3K27ac has been reported to

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(E) Heatmap showing the correlations between different cell types and H3K27ac+/− epithelial, with significance annotated.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(F) Heatmap showing the interactions between different cell types and H3K27ac+/− epithelial in pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(G) Proportions of different cell types within a 25-μm range around H3K27ac+/− epithelial.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(H) Trends of the proportion of different cell types changing with distance from H3K27ac+/− epithelial.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(I) Comparisons of the distance of DC (top) and CD4+ T cell (bottom) to H3K27ac+/− epithelial.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(J and K) Correlation between S100A4 expression and distance to H3K27ac+/− epithelial (J), with the representative pseudo-color images presented (K) (n = 98). All data are from one biological replicate. Results are median ± IQR. pCR, pathological complete response; DC, dendritic cell; IQR, interquartile range. Significance: \*p < 0.05, \*\*p < 0.01, \*\*\*p < 0.001, \*\*\*\*p < 0.0001. Scale bars, 200 μm.</span></small>

A

![](images/page_10_image_3.jpg)

B

![](images/page_10_image_5.jpg)

C

D

![](images/page_10_chart_8.jpg)

![](images/page_10_image_9.jpg)

E

![](images/page_10_chart_11.jpg)

![](images/page_10_chart_12.jpg)

![](images/page_10_chart_13.jpg)

![](images/page_10_chart_14.jpg)

![](images/page_10_chart_15.jpg)

![](images/page_10_chart_16.jpg)

![](images/page_10_image_17.jpg)

![](images/page_10_chart_18.jpg)

K

![](images/page_10_image_20.jpg)

Figure 5. Collagen+ fibroblast proportion is associated with resistance to SHR-A1811

(A and B) Comparisons of collagen+ (left) and Collagen− (right) fibroblast proportions among pCR, non- $\mathsf { r p C R ^ { P r e } }$ , and non- $\mathsf { r p C R ^ { P o s t } }$ groups (A), with the representative pseudo-color images presented (B). (n = 157).

(C and D) Dot plot comparing marker expression between pCR and $\mathsf { n o n - p C R ^ { P r e } }$ groups on Collagen ± fibroblast (C), with the representative pseudo-color images presented (D).

(E) Heatmap showing the correlations between different cell types and Collagen ± fibroblast, with significance annotated.

(F) Heatmap showing the interactions between different cell types and Collagen ± fibroblast in pCR, non-pCR<sup>Pre</sup>, and non-pCR<sup>Post</sup> groups.

play important roles in tumors.21,22 Aberrant expression of this protein may regulate the response to ADC drugs by modulating the activity of related genes, such as those involved in endocytosis.<sup>23</sup> Given that HDACi, such as chidamide, has been approved for the treatment of advanced breast cancer,24,25 we explored whether chidamide could augment the efficacy of SHR-A1811 in vivo. The encouraging results confirmed the feasibility of this combination strategy. This finding reveals that a repurposed ‘‘old’’ drug can sensitize HER2+ breast tumors to ADC drugs, laying a solid foundation for subsequent clinical trials testing this combination strategy. Moreover, despite the neoadjuvant design of the FASCINATE-N trial, this combination strategy also holds promise for use in adjuvant settings or as first-line treatment for advanced disease, though this requires validation through further clinical trials.

Our mechanistic investigations revealed that chidamideinduced H3K27ac enrichment directly promotes ERBB2 transcription, thereby increasing HER2 expression on the tumor cell surface and providing more target availability for anti-HER2 ADCs. ChIP-seq analysis demonstrated significant enrichment of H3K27ac at the ERBB2 promoter region, and subsequent validation confirmed that chidamide treatment upregulated both ERBB2 mRNA and HER2 protein levels across multiple breast cancer cell lines. These findings are consistent with the established role of H3K27ac as a key histone mark associated with active transcriptional initiation and elongation, primarily deposited by the histone acetyltransferase p300 at promoter-proximal regions and enhancers.26 The acetylation of H3K27 neutralizes the positive charge on histone tails, reducing their affinity for the negatively charged DNA backbone, which in turn relaxes chromatin compaction and increases DNA accessibility for transcription factors and RNA polymerase II. This chromatin remodeling mechanism enables the opening of previously condensed genomic regions, facilitating the recruitment of transcriptional machinery to otherwise silent or poised gene loci. In the context of ERBB2, our data suggest that H3K27ac enrichment at its promoter may lead to the establishment of a more permissive chromatin state, thereby enhancing transcriptional output. This is consistent with the paradigm that promoter-proximal H3K27ac marks predict active gene expression and that its removal via HDAC activity represses transcription. Consequently, HDACi with chidamide reverses this repression, leading to sustained ERRB2 transcriptional activation. Collectively, these data elucidate an epigenetic mechanism whereby modulation of histone acetylation directly influences HER2 target density, thereby sensitizing tumor cells to ADC-mediated killing.

Furthermore, considering that the established indication of HDACi in breast cancer has primarily been limited to the HR+/ HER2− subtype,<sup>27,28</sup> our discovery that chidamide upregulates HER2 expression via H3K27ac-mediated chromatin remodeling may have important clinical implications. If validated in clinical studies, this finding could potentially expand the indication of HDACi to the HER2-low population for sensitizing anti-HER2 therapies, which endows our study with great clinical translational value. Given the expanding landscape of HER2-targeted ADCs and the growing recognition of HER2-low breast cancer as a distinct therapeutic entity, this epigenetic priming strategy could offer approaches to convert patients with low HER2 expression into candidates more likely to benefit from ADC-based treatment regimens.

On the other hand, our spatial analysis revealed that collagen fibroblasts are associated with resistance to SHR-A1811. Collagen+ fibroblasts have been reported to create a physical barrier that excludes cytotoxic immune cell from the tumor islets, thus impairing anti-tumor immunity.<sup>29–31</sup> Moreover, collagen not only hinders immune cell infiltration through a physical barrier effect but also fosters an immunosuppressive microenvironment through mechanisms such as TGF-β, rendering even successfully infiltrating immune cells unable to exert their anti-tumor functions. This dual mechanism underlies why collagendepleting agents are so important in antitumor therapy. Collagen-depleting agent, losartan, has shown promise in augmenting immunotherapy efficacy in preclinical models.<sup>32–34</sup> We, therefore, speculated that collagen might modulate the response to SHR-A1811 indirectly by preventing immune cell infiltration. This notion was supported by our in vivo data and immunofluorescence assays. Importantly, our data suggested that the collagen-depleting agent losartan can effectively resensitize tumors to ADC treatment, proposing another readily available drug for combination strategies. Considering that the characteristics of certain organs result in a higher collagen content in their microenvironment, such as bone and liver, patients with HER2- positive breast cancer metastatic to these organs might be more suitable for losartan combined with ADC therapy, although this hypothesis requires further validation in prospective cohorts.

Moreover, the regulatory roles of both H3K27ac and collagen in modulating ADC response were further validated in tumor specimens from patients with advanced disease who had been previously treated with T-DXd. Although this independent validation cohort was retrospective, combined with our PDO/PDX models, we indeed provide relatively robust preclinical evidence. This also lays a solid foundation for further prospective validation of our sensitization strategy.

We acknowledge that TILs can be assessed by pathologists on H&E-stained sections using the established criteria from the International Immuno-Oncology Biomarker Working Group (TILs-WG). However, it is important to note that the TILs-WG method does not enable spatial assessment of cell-cell interactions or multiplex phenotyping. Therefore, combining standardized H&E-based TIL evaluation with high-plex spatial proteomic approaches, such as the IMC platform used in this study,

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(G) Proportions of different cell types within a 25-μm range around Collagen ± fibroblast.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(H) Trends of the proportion of different cell types changing with distance from Collagen ± fibroblast.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(I) Comparisons of the distance of immune cell to Collagen ± fibroblast.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">(J and K) Correlation between S100A4 expression and distance to Collagen ± fibroblast (J), with the representative pseudo-color images presented (K) (n = 98). All data are from one biological replicate. Results are median ± IQR. pCR, pathological complete response; DC, dendritic cell; IQR, interquartile range. Significance: \*p < 0.05, \*\*p < 0.01, \*\*\*p < 0.001, \*\*\*\*p < 0.0001. Scale bars, 200 μm.</span></small>

![](images/page_12_chart_0.jpg)

![](images/page_12_image_1.jpg)

A

![](images/page_12_chart_4.jpg)

![](images/page_12_image_5.jpg)

![](images/page_12_chart_6.jpg)

F

![](images/page_12_chart_8.jpg)

![](images/page_12_image_9.jpg)

G

![](images/page_12_chart_11.jpg)

C

![](images/page_12_image_13.jpg)

![](images/page_12_image_14.jpg)

![](images/page_12_image_15.jpg)

![](images/page_12_chart_16.jpg)

![](images/page_12_chart_17.jpg)

![](images/page_12_chart_18.jpg)

L

![](images/page_12_chart_20.jpg)

M

![](images/page_12_chart_22.jpg)

provides complementary information and likely represents the future direction for precision immuno-oncology.

In conclusion, our study leverages cutting-edge spatial proteomics to delineate the tumor microenvironmental determinants

# Cell Reports Medicine Article

**Figure 6. Chidamide and losartan could augment the efficacy of antibody-drug conjugate for HER2+ breast cancer**

(A and B) Sensitivities of SKBR3 cells to SHR-A1811 (A) and chidamide (B).

(C) Drug synergy prediction of chidamide and SHR-A1811 for SKBR3 cells $( n = 3$ for each concentration).

(D and E) Schematic illustrating mice experiment design for SHR-A1811 + chidamide efficacy in nude mice (D) and SHR-A1811 + losartan in BALB/ c mice (E) (n = 6 per group).

(F–I) Tumor growth curves were monitored and tumor weights with the images are shown.

(J) Immunofluorescent staining of indicated molecules of tumor samples in (E).

(K) The pre-treatment biopsy samples of the metastatic lesions of advanced HER2+ breast cancer patients $( n   =   4 5 )$ who received DS-8201 were stained with the indicated molecules. Patients were grouped according to their response to treatment, and the immunofluorescent staining images are shown. Group R, complete response and partial response $(n \; = \; 23);$ group NR, progressive disease and stable disease $( n = 2 2 )$

(L and M) Patients in (K) were grouped according to the median relative H3K27ac/PanCK (L) and Collagen IV/DAPI (M) immunofluorescent intensity as indicated. Kaplan-Meier plots for overall survival are shown.

(A)–(J) are representative of three independent experiments. Results are mean ± SD (F–K) (n = 6 per group). Significance determined by two-way ANOVA with Tukey’s test (F and G), one-way ANOVA with Bonferroni’s test (H and I), Student’s t test (J and K), or log rank test (L and M). Scale bars, 100 μm. HER2, human epidermal growth factor 2; PFS, progression-free survival.

of response to the ADC. We developed a translatable predictive model for ADC efficacy and identified two druggable pathways, i.e., histone acetylation and collagen deposition, that efficiently augment ADC efficacy. The successful in vivo validation of combining SHR-A1811 with either the HDACi chidamide or the collagen-depleting agent losartan provides a compelling dual-pronged strategy to overcome ADC resistance. These findings offer a robust scientific rationale for launching clinical trials aimed at expanding the therapeutic potential of ADCs in HER2+ breast cancer.

## Limitations of the study

Our study has some limitations. First, the

mechanism of collagen has been previously reported. Nevertheless, we further validate this finding using prospective samples based on third-generation ADCs, and the spatial proteomics data provide insights into the spatial relationship between

## Cell Reports Medicine Article

collagen and other immune cell types. Second, when analyzing the mechanism by which collagen creates an immunosuppressive microenvironment, due to the limitations of our IMC panel, we were unable to analyze the spatial relationship between other immunosuppressive markers, such as TGF-β, and collagen. Third, although our predictive model shows promise, its clinical utility needs to be prospectively validated in larger, independent cohorts. We also note that the observed negative correlation between fibroblast proportion and pCR warrants careful interpretation. It is possible that in regions with abundant CD8+ T cell infiltration, fibroblasts, even if present, may be obscured by the dense immune cell infiltrate, leading to an underestimation of their true abundance. This technical consideration does not diminish the biological finding that collagen+ fibroblasts are associated with resistance, but it suggests that the relationship between total fibroblast number and response may be more complex than a simple quantitative comparison. Similarly, quantitative comparisons between other cell types should also be interpreted with caution. Finally, while elevated H3K27ac was associated with enhanced SHR-A1811 sensitivity, genome-wide H3K27ac profiling was not performed, precluding assessment of whether H3K27ac directly drives responserelated transcriptional programs or reflects a broader permissive chromatin state. Accordingly, the ERBB2-focused ChIP-seq findings should be viewed as supportive evidence rather than a comprehensive epigenetic mechanism underlying SHR-A1811 responsiveness.

This study did not generate novel reagents.

## Data and code availability

Further information and requests for resources or reagents should be directed to and will be fulfilled by the lead contact, Prof. Ke-Da Yu ([yukeda@fudan.edu.cn](mailto:yukeda@fudan.edu.cn)).

• All IMC data in this paper are deposited at Zenodo ([https://zenodo.org/](https://zenodo.org/))with the accession number of 18041847. All experimental data are available upon reasonable request to the lead contact, Ke-Da Yu ([yukeda@ fudan.edu.cn](mailto:yukeda@fudan.edu.cn)).

## RESOURCE AVAILABILITY

## Lead contact

• This paper does not report original code.

• Any additional information required to reanalyze the data reported in this paper is available from the lead contact upon request.

## ACKNOWLEDGMENTS

The authors acknowledge funding from the National Key Research and Development Program of China (grant numbers 2023YFC3404100/2023YFC3404101 to K.-D.Y. and Cui-Cui Liu and 2023YFC2506400 to K.-D.Y.), the National Natural Science Foundation of China of China (grant numbers 82325042, 82203860, and 82573797), Shanghai Municipal Education Commission Scientific Research Innovation Project (grant number 2023-05-50), and Wu Jieping Medical Foundation Research Project (grant number 32067502023-18-29). The funders had no role in the study design, data collection and analysis, decision to publish, or preparation of the manuscript.

**Materials availability**

## AUTHOR CONTRIBUTIONS

Y.-W.C. and S.-H.J. contributed equally to this work. H.-D.S. and K.-D.Y. designed the study. Y.-W.C., S.-H.J., H.W., H.H., and Y.-W.Z. collected the data.

Y.-W.C. and S.-H.J. performed the experiments and analyzed the data. Y.-W.C., S.-H.J., H.W., and H.H. drafted the manuscript. Z.-M.S., H.-D.S., and K.-D.Y. revised the manuscript critically for important intellectual content. All authors approved the final version of the manuscript. H.-D.S. and K.-D.Y. supervised the study.

## DECLARATION OF INTERESTS

The authors declare no competing interests.

**STAR**★**METHODS**

Detailed methods are provided in the online version of this paper and include the following:

• EXPERIMENTAL MODEL AND STUDY PARTICIPANT DETAILS

• KEY RESOURCES TABLE

○ Study cohort

○ Cell lines

○ Patient-derived organoid (PDO) and patient-derived xenograft (PDX) models

○ Ethic approval

• METHOD DETAILS

○ IMC data analysis

○ Cell viability assay

○ Colony formation assay

○ Animal studies

○ HSA synergy score calculation

○ Immunofluorescence

• QUANTIFICATION AND STATISTICAL ANALYSIS

## SUPPLEMENTAL INFORMATION

Supplemental information can be found online at [https://doi.org/10.1016/j.xcrm.2026.102987](https://doi.org/10.1016/j.xcrm.2026.102987).

Received: February 25, 2026 Revised: May 27, 2026 Accepted: July 17, 2026 Published: August 13, 2026

## REFERENCES

1. Loibl, S., and Gianni, L. (2017). HER2-positive breast cancer. Lancet 389, 2415–2429. [https://doi.org/10.1016/s0140-6736(16)32417-5](https://doi.org/10.1016/s0140-6736%2816%2932417-5).

2. Oh, D.Y., and Bang, Y.J. (2020). HER2-targeted therapies - a role beyond breast cancer. Nat. Rev. Clin. Oncol. 17, 33–48. [https://doi.org/10.1038/s41571-019-0268-3](https://doi.org/10.1038/s41571-019-0268-3).

3. Swain, S.M., Shastry, M., and Hamilton, E. (2023). Targeting HER2-positive breast cancer: advances and future directions. Nat. Rev. Drug Discov. 22, 101–126. [https://doi.org/10.1038/s41573-022-00579-0](https://doi.org/10.1038/s41573-022-00579-0).

4. von Minckwitz, G., Huang, C.S., Mano, M.S., Loibl, S., Mamounas, E.P., Untch, M., Wolmark, N., Rastogi, P., Schneeweiss, A., Redondo, A., et al. (2019). Trastuzumab Emtansine for Residual Invasive HER2- Positive Breast Cancer. N. Engl. J. Med. 380, 617–628. [https://doi.org/10.1056/NEJMoa1814017](https://doi.org/10.1056/NEJMoa1814017).

5. Modi, S., Saura, C., Yamashita, T., Park, Y.H., Kim, S.B., Tamura, K., Andre, F., Iwata, H., Ito, Y., Tsurutani, J., et al. (2020). Trastuzumab Deruxtecan in Previously Treated HER2-Positive Breast Cancer. N. Engl. J. Med. 382, 610–621. [https://doi.org/10.1056/NEJMoa1914510](https://doi.org/10.1056/NEJMoa1914510).

6. Bartsch, R., Berghoff, A.S., Furtner, J., Marhold, M., Bergen, E.S., Roider-Schur, S., Starzer, A.M., Forstner, H., Rottenmanner, B., Dieckmann, K., et al. (2022). Trastuzumab deruxtecan in HER2-positive breast cancer with brain metastases: a single-arm, phase 2 trial. Nat. Med. 28, 1840–1847. [https://doi.org/10.1038/s41591-022-01935-8](https://doi.org/10.1038/s41591-022-01935-8).

7. Curigliano, G., Dunton, K., Rosenlund, M., Janek, M., Cathcart, J., Liu, Y., Fasching, P.A., and Iwata, H. (2023). Patient-reported outcomes and hospitalization data in patients with HER2-positive metastatic breast cancer receiving trastuzumab deruxtecan or trastuzumab emtansine in the phase III DESTINY-Breast03 study. Ann. Oncol. 34, 569–577. [https://doi.org/10.1016/j.annonc.2023.04.516](https://doi.org/10.1016/j.annonc.2023.04.516).

8. Hurvitz, S.A., Hegg, R., Chung, W.P., Im, S.A., Jacot, W., Ganju, V., Chiu, J.W.Y., Xu, B., Hamilton, E., Madhusudan, S., et al. (2023). Trastuzumab deruxtecan versus trastuzumab emtansine in patients with HER2-positive metastatic breast cancer: updated results from DESTINY-Breast03, a randomised, open-label, phase 3 trial. Lancet 401, 105–117. [https://doi.org/10.1016/s0140-6736(22)02420-5](https://doi.org/10.1016/s0140-6736%2822%2902420-5).

9. Harbeck, N., Modi, S., Pusztai, L., Ohno, S., Wu, J., Kim, S.B., Yoshida, A., Fabi, A., Cao, X., Joseph, R., et al. (2026). Neoadjuvant trastuzumab deruxtecan alone or followed by paclitaxel, trastuzumab, and pertuzumab for high-risk HER2-positive early breast cancer (DESTINY-Breast11): a randomised, open-label, multicentre, phase III trial. Ann. Oncol. 37, 166–179. [https://doi.org/10.1016/j.annonc.2025.10.019](https://doi.org/10.1016/j.annonc.2025.10.019).

10. Li, J.J., Wang, Z.H., Chen, L., Zhang, W.J., Ma, L.X.X., Wu, J., Liu, G.Y., Hou, Y.F., Yu, K.D., Di, G.H., et al. (2025). Efficacy and safety of neoadjuvant SHR-A1811 with or without pyrotinib in women with locally advanced or early HER2-positive breast cancer: a randomized, open-label, phase II trial. Ann. Oncol. 36, 651–659. [https://doi.org/10.1016/j.annonc.2025.02.011](https://doi.org/10.1016/j.annonc.2025.02.011).

11. Yao, H., Yan, M., Tong, Z., Wu, X., Ryu, M.H., Park, J.J., Kim, J.H., Zhong, Y., Zhao, Y., Voskoboynik, M., et al. (2024). Safety, Efficacy, and Pharmacokinetics of SHR-A1811, a Human Epidermal Growth Factor Receptor 2-Directed Antibody-Drug Conjugate, in Human Epidermal Growth Factor Receptor 2-Expressing or Mutated Advanced Solid Tumors: A Global Phase I Trial. J. Clin. Oncol. 42, 3453–3465. [https://doi.org/10.1200/jco.23.02044](https://doi.org/10.1200/jco.23.02044).

12. Ma, D., Dai, L.J., Wu, X.R., Liu, C.L., Zhao, S., Zhang, H., Chen, L., Xiao, Y., Li, M., Zhao, Y.Z., et al. (2025). Spatial determinants of antibody-drug conjugate SHR-A1811 efficacy in neoadjuvant treatment for HER2-positive breast cancer. Cancer Cell 43, 1061–1075.e7. [https://doi.org/10.1016/j.ccell.2025.03.017](https://doi.org/10.1016/j.ccell.2025.03.017).

13. Marco Salas, S., Kuemmerle, L.B., Mattsson-Langseth, C., Tismeyer, S., Avenel, C., Hu, T., Rehman, H., Grillo, M., Czarnewski, P., Helgadottir, S., et al. (2025). Optimizing Xenium In Situ data utility by quality assessment and best-practice analysis workflows. Nat. Methods 22, 813–823. [https://doi.org/10.1038/s41592-025-02617-2](https://doi.org/10.1038/s41592-025-02617-2).

14. Giesen, C., Wang, H.A.O., Schapiro, D., Zivanovic, N., Jacobs, A., Hattendorf, B., Schü ffler, P.J., Grolimund, D., Buhmann, J.M., Brandt, S., et al. (2014). Highly multiplexed imaging of tumor tissues with subcellular resolution by mass cytometry. Nat. Methods 11, 417–422. [https://doi.org/10.1038/nmeth.2869](https://doi.org/10.1038/nmeth.2869).

15. Wang, M., Chu, X., Fan, Z., Chen, L., Wang, H., Wang, P., Wang, Z., Zhang, Y., Du, Y., Bhushan, S., and Zhang, Z. (2025). Macrophage transition to a myofibroblast state drives fibrotic disease in uropathogenic E. coliinduced epididymo-orchitis. J. Clin. Investig. 135, e193793. [https://doi.org/10.1172/jci193793](https://doi.org/10.1172/jci193793).

16. Zhang, J., Li, J., Hou, Y., Lin, Y., Zhao, H., Shi, Y., Chen, K., Nian, C., Tang, J., Pan, L., et al. (2024). Osr2 functions as a biomechanical checkpoint to aggravate CD8(+) T cell exhaustion in tumor. Cell 187, 3409–3426.e24. [https://doi.org/10.1016/j.cell.2024.04.023](https://doi.org/10.1016/j.cell.2024.04.023).

17. Horn, L.A., Chariou, P.L., Gameiro, S.R., Qin, H., Iida, M., Fousek, K., Meyer, T.J., Cam, M., Flies, D., Langermann, S., et al. (2022). Remodeling the tumor microenvironment via blockade of LAIR-1 and TGF-β signaling enables PD-L1-mediated tumor eradication. J. Clin. Investig. 132, e155148. [https://doi.org/10.1172/jci155148](https://doi.org/10.1172/jci155148).

18. Diop-Frimpong, B., Chauhan, V.P., Krane, S., Boucher, Y., and Jain, R.K. (2011). Losartan inhibits collagen I synthesis and improves the distribution and efficacy of nanotherapeutics in tumors. Proc. Natl. Acad. Sci. USA 108, 2909–2914. [https://doi.org/10.1073/pnas.1018892108](https://doi.org/10.1073/pnas.1018892108).

19. Tang, Y., Liu, Y., Wang, S., Tian, Y., Li, Y., Teng, Z., and Lu, G. (2019). Depletion of collagen by losartan to improve tumor accumulation and therapeutic efficacy of photodynamic nanoplatforms. Drug Deliv. Transl. Res. 9, 615–624. [https://doi.org/10.1007/s13346-018-00610-1](https://doi.org/10.1007/s13346-018-00610-1).

20. Sankar, A., Mohammad, F., Sundaramurthy, A.K., Wang, H., Lerdrup, M., Tatar, T., and Helin, K. (2022). Histone editing elucidates the functional roles of H3K27 methylation and acetylation in mammals. Nat. Genet. 54, 754–760. [https://doi.org/10.1038/s41588-022-01091-2](https://doi.org/10.1038/s41588-022-01091-2).

21. Huang, X., Zhang, J., Cun, Y., Ye, M., Ren, Z., Guo, W., Ma, X., Liu, J., Luo, W., Sun, X., et al. (2025). Spatial control of m(6)A deposition on enhancer and promoter RNAs through co-acetylation of METTL3 and H3K27 on chromatin. Mol. Cell 85, 1349–1365.e10. [https://doi.org/10.1016/j.mol-cel.2025.02.016](https://doi.org/10.1016/j.molcel.2025.02.016).

22. Emmons, M.F., Bennett, R.L., Riva, A., Gupta, K., Carvalho, L.A.D.C., Zhang, C., Macaulay, R., Dupéré-Richér, D., Fang, B., Seto, E., et al. (2023). HDAC8-mediated inhibition of EP300 drives a transcriptional state that increases melanoma brain metastasis. Nat. Commun. 14, 7759. [https://doi.org/10.1038/s41467-023-43519-1](https://doi.org/10.1038/s41467-023-43519-1).

23. Wang, Z., Zhao, Y., Xu, N., Zhang, S., Wang, S., Mao, Y., Zhu, Y., Li, B., Jiang, Y., Tan, Y., et al. (2019). NEAT1 regulates neuroglial cell mediating Aβ clearance via the epigenetic regulation of endocytosis-related genes expression. Cell. Mol. Life Sci. 76, 3005–3018. [https://doi.org/10.1007/s00018-019-03074-9](https://doi.org/10.1007/s00018-019-03074-9).

24. Jiang, Z., Li, W., Hu, X., Zhang, Q., Sun, T., Cui, S., Wang, S., Ouyang, Q., Yin, Y., Geng, C., et al. (2019). Tucidinostat plus exemestane for postmenopausal patients with advanced, hormone receptor-positive breast cancer (ACE): a randomised, double-blind, placebo-controlled, phase 3 trial. Lancet Oncol. 20, 806–815. [https://doi.org/10.1016/s1470-2045(19)30164-0](https://doi.org/10.1016/s1470-2045%2819%2930164-0).

25. Xue, J., Shan, H., Qiu, F., Niu, N., Chen, G., Xu, Q., Gu, X., Xing, F., Xu, Y., Zheng, X., et al. (2025). Neoadjuvant chidamide combined with chemotherapy in patients with hormone receptor-positive, human epidermal growth factor receptor 2-negative breast cancer (MUKDEN 05): a multi-centre, single-arm, phase 2 trial. Lancet Reg. Health West. Pac. 63, 101700. [https://doi.org/10.1016/j.lanwpc.2025.101700](https://doi.org/10.1016/j.lanwpc.2025.101700).

26. Creyghton, M.P., Cheng, A.W., Welstead, G.G., Kooistra, T., Carey, B.W., Steine, E.J., Hanna, J., Lodato, M.A., Frampton, G.M., Sharp, P.A., et al. (2010). Histone H3K27ac separates active from poised enhancers and predicts developmental state. Proc. Natl. Acad. Sci. USA 107, 21931–21936. [https://doi.org/10.1073/pnas.1016071107](https://doi.org/10.1073/pnas.1016071107).

27. Wu, H.L., Xia, W., Xu, Z., Zhou, H., Chen, L., Lu, Y., Liu, X., Pang, D., Liu, Y., Lu, Q., et al. (2026). HDAC inhibitor tucidinostat and metronomic capecitabine plus endocrine therapy for patients with HR-positive HER2-negative advanced breast cancer after CDK4/6 inhibitors treatment: clinical findings and exploratory circulating tumor cell and ctDNA biomarker analyses of a multicenter, phase 2 study (SYSUCC-020 trial). Signal Transduct. Targeted Ther. 11, 135. [https://doi.org/10.1038/s41392-026-02632-5](https://doi.org/10.1038/s41392-026-02632-5).

28. Zhou, J., Wu, X., Zhang, H., Wang, X., Yuan, Y., Zhang, S., Jiang, Z., and Wang, T. (2022). Clinical outcomes of tucidinostat-based therapy after prior CDK4/6 inhibitor progression in hormone receptor-positive heavily pretreated metastatic breast cancer. Breast 66, 255–261. [https://doi.org/10.1016/j.breast.2022.10.018](https://doi.org/10.1016/j.breast.2022.10.018).

29. Tripathi, S., Najem, H., Dussold, C., Pacheco, S., Miska, J., McCortney, K., Steffens, A., Walshon, J., Winkowski, D., Cloney, M., et al. (2024). Cancerassociated fibroblast-secreted collagen is associated with immune inhibitor receptor LAIR1 in gliomas. J. Clin. Investig. 134, e176613. [https://doi.org/10.1172/jci176613](https://doi.org/10.1172/jci176613).

30. Sapudom, J., Alatoom, A., Tipay, P.S., and Teo, J.C. (2025). Matrix stiffening from collagen fibril density and alignment modulates YAP-mediated T-cell immune suppression. Biomaterials 315, 122900. [https://doi.org/10.1016/j.biomaterials.2024.122900](https://doi.org/10.1016/j.biomaterials.2024.122900).

31. Grout, J.A., Sirven, P., Leader, A.M., Maskey, S., Hector, E., Puisieux, I., Steffan, F., Cheng, E., Tung, N., Maurin, M., et al. (2022). Spatial Positioning and Matrix Programs of Cancer-Associated Fibroblasts Promote T-cell Exclusion in Human Lung Tumors. Cancer Discov. 12, 2606–2625. [https://doi.org/10.1158/2159-8290.Cd-21-1714](https://doi.org/10.1158/2159-8290.Cd-21-1714).

32. Gu, L., Zhu, Y., Lee, M., Nguyen, A., Ryujin, N.T., Huang, J.Y., Pandit, S.K., Chamseddine, S., Xiao, L., Mohamed, Y.I., et al. (2023). Angiotensin II receptor inhibition ameliorates liver fibrosis and enhances hepatocellular carcinoma infiltration by effector T cells. Proc. Natl. Acad. Sci. USA 120, e2300706120. [https://doi.org/10.1073/pnas.2300706120](https://doi.org/10.1073/pnas.2300706120).

33. Hou, X., Shen, Y., Huang, B., Li, Q., Li, S., Jiang, T., Shan, X., Xu, W., Liu, S., Wu, S., et al. (2024). Losartan-based nanocomposite hydrogel overcomes chemo-immunotherapy resistance by remodeling tumor mechanical microenvironment. J. Nanobiotechnol. 22, 667. [https://doi.org/10.1186/s12951-024-02871-0](https://doi.org/10.1186/s12951-024-02871-0).

34. Hu, C., Liu, X., Ran, W., Meng, J., Zhai, Y., Zhang, P., Yin, Q., Yu, H., Zhang, Z., and Li, Y. (2017). Regulating cancer associated fibroblasts with losartan-loaded injectable peptide hydrogel to potentiate chemotherapy in inhibiting growth and lung metastasis of triple negative breast cancer. Biomaterials 144, 60–72. [https://doi.org/10.1016/j.biomaterials.2017.08.009](https://doi.org/10.1016/j.biomaterials.2017.08.009).

35. Zuo, W.J., Chen, L., Shen, Y., Wang, Z.H., Liu, G.Y., Yu, K.D., Di, G.H., Wu, J., Li, J.J., and Shao, Z.M. (2024). Rational and trial design of FASCINATE-N: a prospective, randomized, precision-based umbrella trial. Ther. Adv. Med. Oncol. 16, 17588359231225032. [https://doi.org/10.1177/175883592312-25032](https://doi.org/10.1177/17588359231225032).

36. Windhager, J., Zanotelli, V.R.T., Schulz, D., Meyer, L., Daniel, M., Bodenmiller, B., and Eling, N. (2023). An end-to-end workflow for multiplexed image processing and analysis. Nat. Protoc. 18, 3565–3613. [https://doi.org/10.1038/s41596-023-00881-0](https://doi.org/10.1038/s41596-023-00881-0).

37. Berg, S., Kutra, D., Kroeger, T., Straehle, C.N., Kausler, B.X., Haubold, C., Schiegg, M., Ales, J., Beier, T., Rudy, M., et al. (2019). ilastik: interactive machine learning for (bio)image analysis. Nat. Methods 16, 1226–1232. [https://doi.org/10.1038/s41592-019-0582-9](https://doi.org/10.1038/s41592-019-0582-9).

38. Stirling, D.R., Swain-Bowden, M.J., Lucas, A.M., Carpenter, A.E., Cimini, B.A., and Goodman, A. (2021). CellProfiler 4: improvements in speed, utility and usability. BMC Bioinf. 22, 433. [https://doi.org/10.1186/s12859-021-04344-9](https://doi.org/10.1186/s12859-021-04344-9).

39. Eling, N., Damond, N., Hoch, T., and Bodenmiller, B. (2021). cytomapper: an R/Bioconductor package for visualization of highly multiplexed imaging data. Bioinformatics 36, 5706–5708. [https://doi.org/10.1093/bioinformat-ics/btaa1061](https://doi.org/10.1093/bioinformatics/btaa1061).

40. Korsunsky, I., Millard, N., Fan, J., Slowikowski, K., Zhang, F., Wei, K., Baglaenko, Y., Brenner, M., Loh, P.R., and Raychaudhuri, S. (2019). Fast, sensitive and accurate integration of single-cell data with Harmony. Nat. Methods 16, 1289–1296. [https://doi.org/10.1038/s41592-019-0619-0](https://doi.org/10.1038/s41592-019-0619-0).

41. Gu, Z., Eils, R., and Schlesner, M. (2016). Complex heatmaps reveal patterns and correlations in multidimensional genomic data. Bioinformatics 32, 2847–2849. [https://doi.org/10.1093/bioinformatics/btw313](https://doi.org/10.1093/bioinformatics/btw313).

42. Goltsev, Y., Samusik, N., Kennedy-Darling, J., Bhate, S., Hale, M., Vazquez, G., Black, S., and Nolan, G.P. (2018). Deep Profiling of Mouse Splenic Architecture with CODEX Multiplexed Imaging. Cell 174, 968–981.e15. [https://doi.org/10.1016/j.cell.2018.07.010](https://doi.org/10.1016/j.cell.2018.07.010).

43. Schü rch, C.M., Bhate, S.S., Barlow, G.L., Phillips, D.J., Noti, L., Zlobec, I., Chu, P., Black, S., Demeter, J., McIlwain, D.R., et al. (2020). Coordinated Cellular Neighborhoods Orchestrate Antitumoral Immunity at the Colorectal Cancer Invasive Front. Cell 182, 1341–1359.e19. [https://doi.org/10.1016/j.cell.2020.07.005](https://doi.org/10.1016/j.cell.2020.07.005).

44. Schapiro, D., Jackson, H.W., Raghuraman, S., Fischer, J.R., Zanotelli, V.R.T., Schulz, D., Giesen, C., Catena, R., Varga, Z., and Bodenmiller, B. (2017). histoCAT: analysis of cell phenotypes and interactions in multiplex image cytometry data. Nat. Methods 14, 873–876. [https://doi.org/10.1038/nmeth.4391](https://doi.org/10.1038/nmeth.4391).

## STAR★METHODS

## KEY RESOURCES TABLE

| REAGENT or RESOURCE | SOURCE | IDENTIFIER |
| --- | --- | --- |
| Antibodies |  |  |
| Alpha-SMA (IMC) | Standard BioTools | 3141017D |
| Pan-CytoKeratin (IMC) | Standard BioTools | 91H006142 |
| CD74 (IMC) | Cell Signaling Technology | 95154SF |
| CD14 (IMC) | Standard BioTools | 3144025D |
| p16INK4a (IMC) | abcam | ab282285 |
| HER3 (IMC) | abcam | ab236220 |
| EGFR (IMC) | Cell Signaling Technology | 26038SF |
| tryptase (IMC) | abcam | ab271916 |
| CD11c (IMC) | abcam | ab216655 |
| CD206 (IMC) | abcam | ab254471 |
| m6A (IMC) | synaptic system | 202 003 |
| H3K27ac (IMC) | Invitrogen | PA5-96618 |
| HER2 (IMC) | abcam | ab212339 |
| O-GlcNAC (IMC) | PTM-BIO | PTM-951RM |
| FOXP3 (IMC) | Standard BioTools | 3155016D |
| CD4 (IMC) | Standard BioTools | 3156033D |
| MHCI (IMC) | Cell Signaling Technology | 28149SF |
| CD68 (IMC) | Standard BioTools | 3159035D |
| S100A4 (IMC) | Cell Signaling Technology | 48842SF |
| CD20 (IMC) | Standard BioTools | 3161029D |
| CD8 (IMC) | Standard BioTools | 3162034D |
| PDGFRA (IMC) | Cell Signaling Technology | 26899SF |
| CD56 (IMC) | abcam | ab214435 |
| PD-1 (IMC) | Standard BioTools | 3165039D |
| MPO (IMC) | abcam | ab221847 |
| γH2AX (IMC) | abcam | ab215967 |
| Ki67 (IMC) | Standard BioTools | 3168022D |
| Collagen type I (IMC) | Standard BioTools | 3169023D |
| CD3 (IMC) | Standard BioTools | 3170019D |
| STING (IMC) | Cell Signaling Technology | 67733SF |
| CD31 (IMC) | abcam | ab207090 |
| FAP (IMC) | abcam | ab222924 |
| cGAS (IMC) | Cell Signaling Technology | 86793SF |
| pS6 (IMC) | Cell Signaling Technology | 81736SF |
| PDPN (IMC) | abcam | ab237033 |
| HER2 (WB) | Cell Signaling Technology | 2242 |
| H3K27ac (mIF) | Abclonal | A7253 |
| PAN-CK (mIF) | abcam | ab215838 |
| Collagen IV (mIF) | abcam | ab6586 |
| Experimental models: Cell lines |  |  |
| SKBR3 | American Type Culture Collection | HTB-30 |
| BT-474 | American Type Culture Collection | HTB-20 |
| MDA-MB-231 | American Type Culture Collection | CRM-HTB-26 |

(Continued on next page)

| Continued |  |  |
| --- | --- | --- |
| REAGENT or RESOURCE | SOURCE | IDENTIFIER |
| 4T1-HER2 | Shanghai Model Organisms Center | NM-S07-TM04 |
| CAL-51 | Shanghai Model Organisms Center | NMC-250202 |
| Experimental models: Organisms/strains |  |  |
| Mouse strain: BALB/c | Charles River | 211 |
| Mouse strain: BALB/c nude | Charles River | 401 |
| Deposited data |  |  |
| This paper | Zenodo (https://zenodo.org/) | 18041847 |
| Software and algorithms |  |  |
| ImageJ | National Institutes of Health | https://imagej.nih.gov/ij |
| GraphPad Prism | GraphPad | N/A |
| Flowjo | BD Biosciences | https://www.flowjo.com/ |
| SlideViewer | 3DHISTECH | https://partners.3dhistech.com/software-downloads/ |
| R | N/A | https://www.r-project.org/ |

## EXPERIMENTAL MODEL AND STUDY PARTICIPANT DETAILS

## Study cohort

This study utilized biopsy samples from the SHR-A1811 monotherapy group of the FASCINATE-N trial (NCT05582499; n = 87; 100% female; average age: 50 years), which has been previously described.<sup>10</sup> All tissue samples were obtained after approval of the research by the Fudan University Shanghai Cancer Ethics Committee, and each patient provided written informed consent for data and tissue use. All samples were previously untreated primary breast cancer. Since all participants are female, sex has no influence on the study results. Within the SHR-A1811 monotherapy group, 39 patients had hormone receptor-positive (HR+) breast cancer, while 48 were hormone receptor-negative (HR− ). To minimize potential confounding effects from estrogen-related pathways, we excluded HR+ patients and restricted our analysis to those with HR− /HER2+ breast cancer.

## Cell lines

The human breast cancer cell lines SKBR3 (Cat# HTB-30), BT474 (Cat# HTB-20), MDA-MB-231 (Cat# CRM-HTB-26) and murine 4T1 breast cancer cells (ATCC, Cat# CRL-2539) were purchased from the American Type Culture Collection (ATCC). CAL-51 (Cat# NMC-250202) was purchased from Shanghai Model Organisms Center, lnc. SKBR3 and BT474 were cultured in RPMI-1640 (Gibco) containing 10% fetal bovine serum (FBS), 2 mM glutamine and 100 U penicillin/0.1 mg/mL streptomycin. CAL-51 and MDA-MB-231 were culture in DMEM containing the same supplements. All cell lines used in this study were authenticated by short tandem repeat (STR) profiling. The STR profiles were compared against the ATCC STR database to confirm cell line identity. Authentication was performed at the time of receipt. All cell lines were confirmed mycoplasma-negative by the standard PCR method. Recombinant lentivirus encoding human ERBB2 (HER2) was purchased from Miaolingbio (Cat# P94046). Murine 4T1 breast cancer cells were seeded in 6-well plates at 30–50% confluence. The next day, cells were transduced with the lentivirus at a multiplicity of infection (MOI) of 5–10 in the presence of 8 μg/mL polybrene. After 24 h, the virus-containing medium was replaced with fresh complete RPMI-1640 medium supplemented with 10% FBS. At 48 h post-transduction, stable transfectants were selected by adding puromycin at a concentration of 4 μg/mL. After 7 days of selection, surviving cells were expanded in maintenance medium containing half the selection concentration of puromycin. Successful HER2 expression was confirmed by mCherry fluorescence and flow cytometry using an anti-human HER2 antibody.

## Patient-derived organoid (PDO) and patient-derived xenograft (PDX) models

Fresh tumor tissues were obtained from two patients with HR− /HER2+ breast cancer who underwent surgical resection at Fudan University Shanghai Cancer Center. For PDO establishment, tumor specimens were minced into small fragments and digested with collagenase/hyaluronidase solution. Dissociated cells were embedded in Matrigel and cultured in complete organoid culture medium supplemented with growth factors. Organoids were passaged every 7–10 days and maintained at 37◦C in 5% CO<sub>2</sub>.

For PDX generation, freshly resected tumor fragments (approximately 3 × 3 × 3 mm<sup>3</sup>) were subcutaneously implanted into the flanks of 6-week-old female nude mice. Once tumors reached approximately 300 mm<sup>3</sup>, they were serially passaged for two to three generations to establish stable PDX models. All animal procedures were approved by the Institutional Animal Care and Use Committee of Fudan University Shanghai Cancer Center.

## Ethic approval

The ethical approval for the FASCINATE-N clinical trial (NCT05582499) has been described previously,<sup>10,35</sup> and each patient provided written informed consent for data and tissue use. All animal studies were approved by the Institutional Animal Care and

Use Committee of Shanghai SLAC Laboratory Animal Co., and the ethical approval number is FUSCC-IACUC-2025481 and FUSCC-IACUC-2025482.

## METHOD DETAILS

## IMC data analysis

## Data pre-processing and cell segmentation

The imaging mass spectrometry data acquired via the Hyperion imaging system (stored in MCD file format) were processed as follows. First, the raw MCD files were converted into multi-stack TIFF images using the IMC Segmentation Pipeline.<sup>36</sup> Next, segmentation-related information was extracted from the multiplexed images in a semi-supervised automated manner with Ilastik.<sup>37</sup> Finally, CellProfiler was employed to perform standard image segmentation and cellular characterization.<sup>38</sup>

## Cell clustering and phenotype analysis

The acquired single-cell data, extracted via the IMC Segmentation Pipeline, were imported into R using the imcRtools package.<sup>36</sup> Multi-channel images and corresponding segmentation masks were loaded with the cytomapper package.<sup>39</sup> To ensure data integration, batch effects were removed using the Harmony package.<sup>40</sup> Cell clustering was subsequently performed with the Rphenograph package (available at: [https://github.com/JinmiaoChenLab/Rphenograph](https://github.com/JinmiaoChenLab/Rphenograph)). Phenotypic characterization of the resulting clusters was based on median z-scored expression profiles (ranging from 0 to 1), visualized via heatmaps generated with the ComplexHeatmap package.<sup>41</sup> All multi-channel images and segmentation masks were processed and visualized using the cytomapper package.<sup>39</sup> Furthermore, spatial and neighborhood analyses were conducted with the imcRtools package.<sup>36</sup>

## Cellular neighborhood analysis

The KNN graph was constructed using imcRtools with the number of neighbors set to 20 (k = 20). This approach enables cell grouping based on information derived from their direct neighboring cells.<sup>42,43</sup>

## Distance calculation

The spatial locations (x, y) of all cells are stored, and Euclidean distances from the target cell to all other cells are calculated. **Interaction analysis**

The imcRtools package provides the testInteractions function, which performs statistical tests for pairwise interactions between all cell types in the dataset. For each grouping level (e.g., image), this function computes the average cell-type/cell-type interaction count and compares it against an empirical null distribution.<sup>44</sup>

## Cell viability assay

Cells were seeded into 96-well plates at a density of 3000 cells per well. After 24 h, the medium was replaced with fresh complete medium containing varying concentrations of chidamide or SHR-A1811. Following 7 days of treatment, cell viability was assessed using the Cell Counting Kit-8 (CCK-8; Vazyme, Cat# A311-02) according to the manufacturer’s protocol.

## HSA synergy score calculation

The potential synergistic effect between chidamide and SHR-A1811 was evaluated in vitro using the Highest Single Agent (HSA) model. Briefly, cellular responses to individual drugs at various concentrations and their combinations were measured (as detailed in the ‘‘cell viability assay’’ section). The HSA model assumes that the maximum effect observed for any single drug in the combination serves as the baseline. A combined effect exceeding this baseline is considered synergistic. The HSA synergy score was calculated by comparing the observed combination effect with the expected effect based on the highest single-agent response. A positive score indicates synergy, whereas a negative score suggests antagonism. A positive score indicates synergy, while a negative score suggests antagonism. The calculation was performed on SynergyFinder website ([https://synergyfinder.aittokallio.group/synfin\_docs/](https://synergyfinder.aittokallio.group/synfin_docs/)).

## Colony formation assay

Cells were seeded in 6-well plates at a density of 1,500 cells per well. After 24 h, the medium was replaced with fresh complete medium containing the respective treatments, and the cells were cultured for approximately two weeks. Subsequently, the cells were fixed with 4% paraformaldehyde for 10 min and stained with 0.01% crystal violet.

## Animal studies

## General

Female BALB/c and nude mice (6 weeks old) were obtained from Charles River Laboratories and housed at the Shanghai Laboratory Animal Center (SLAC). Animals were maintained under specific pathogen-free (SPF) conditions at an ambient temperature of 20◦C– 22◦C, 60% ± 10% humidity, with a 12-h light/dark cycle. Food and water were provided ad libitum. All experimental procedures were approved by the Institutional Animal Care and Use Committee (IACUC) of SLAC.

## Tumor models and mice treatments

On day 0, nude mice received orthotopic injections of $5 \times 1 0 ^ { 6 }$ SKBR3 or BT474 cells, while BALB/c mice were injected with 5 × 10<sup>5</sup> 4T1-HER2 murine cells. Following tumor palpation, mice were randomized to different treatment groups. Chidamide or losartan was

# Cell Reports Medicine Article

administered daily by oral gavage at 10 mg/kg, while SHR-A1811 was given intravenously at the same dose. Tumor volumes were measured with calipers every three days and calculated using the formula: Volume = 0.5 × Length × Width<sup>2</sup>.

## Immunofluorescence

Samples were fixed in 4% PFA for 24 h and then embedded in paraffin for sectioning. The 5μm think sections were treated by 3% H2O2 for 15 min and then boiled with citrate buffer (pH 6.0) for antigen retrieval and finally blocked with 5% normal goat serum at room temperature for 30 min. Sections were then incubated with primary antibodies including Collagen IV (Abcam, Cat# ab6586), H3K27ac (ABclonal, Cat# A7253), and PanCK (Abcam, Cat# ab215838) for human samples and Collagen IV (Abcam, Cat# ab6586) and CD8a (Abcam, Cat# ab217344) for mouse samples at 4◦C overnight. Images were read using SlideViewer3D software (version 2.5.0).

## QUANTIFICATION AND STATISTICAL ANALYSIS

For comparisons among multiple groups, one-way ANOVA with Bonferroni’s post-hoc test was used for tumor weight, immunofluorescence intensity, colony number, and similar endpoints, while two-way ANOVA with Tukey’s test was applied to compare time course curves of tumor volume. Comparisons between two groups were conducted using two-tailed unpaired Student’s t-tests. All in vitro and in vivo statistical analyses and plotting were carried out in GraphPad Prism (version 9.5.1). Analyses and visualization for imaging mass cytometry (IMC) data were performed using R software (version 4.4.1). Specific tests were identified in the respective figures. p values are annotated and sample size (n) can be found in main and supplementary figure legends. N represents number of ROIs, cells, or tumors. Boxplots and violin plots data are all median ± IQR. A p value <0.05 was considered statistically significant.