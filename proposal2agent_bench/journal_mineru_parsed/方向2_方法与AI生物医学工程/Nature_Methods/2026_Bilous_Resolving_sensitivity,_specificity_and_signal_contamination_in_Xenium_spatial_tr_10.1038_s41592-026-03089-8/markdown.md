# Resolving sensitivity, specificity and signal contamination in Xenium spatial transcriptomics

Received: 24 June 2025

Accepted: 27 March 2026

Published online: 30 April 2026

0 Check for updates

**Mariia Bilous**<strong><sup>1,8</sup></strong>**, Daria Buszta  1,2,8, Jonathan Bac**<strong><sup>1,8</sup></strong>**, Senbai Kang  1,8, Yixing Dong**<strong><sup>1</sup></strong>**, Stephanie Tissot**<strong><sup>2,3</sup></strong>**, Sylvie Andre**<strong><sup>2,3,4</sup></strong>**, Marina Alexandre Gaveta**<strong><sup>2,3,4</sup></strong>**, Christel Voize  2,3, Solange Peters**<strong><sup>2</sup></strong>**, Krisztian Homicsko  2,3,4,9** & **Raphael Gottardo  1,5,6,7,9**

Spatial transcriptomics enables high-resolution gene expression mapping in intact tissues. Xenium is widely adopted for its reliability, accessibility and data quality, yet the properties and limitations of Xenium-derived data remain poorly characterized. Here we present one of the most comprehensive Xenium datasets so far, encompassing over 40 breast and lung tumor sections profiled using diverse gene panels. Leveraging this resource, we systematically dissect technical noise—including transcript spillover—along with assay specificity, panel performance and segmentation strategies. We demonstrate that single-nucleus RNA sequencing enables precise quantification of transcript contamination. Building on these insights, we introduce SPLIT (Spatial Purification of Layered Intracellular Transcripts), a method that improves signal purity by resolving mixed transcriptomic signals. SPLIT enhances background correction and cell-type resolution and enables the revelation of T-cell exhaustion signatures associated with malignant cell colocalization—signals that would otherwise remain obscured. Together, our findings provide a critical benchmark for Xenium performance and introduce a scalable strategy for signal refinement.

Recent technological advances have led to the development of spatially resolved transcriptomics<sup>1</sup>, which enables the spatial quantification of gene expression within tissues. These technologies provide researchers and clinicians with an unprecedented ability to characterize patient samples, including archived formalin-fixed, paraffin-embedded (FFPE) specimens<sup>2</sup>, with high spatial resolution.

Imaging-based spatial transcriptomics technologies such as Xenium<sup>3</sup>, MERSCOPE<sup>4</sup> and CosMx<sup>5</sup> offer high-resolution transcript quantification at the cellular—and even subcellular—level. These platforms, as well as their earlier iterations, have already generated valuable biological insights and continue to hold considerable promise for advancing our understanding of complex tissues<sup>6–8</sup>. However, our understanding of the data characteristics and sources of variability is still maturing as more datasets become available. Key experimental design questions remain, particularly around panel selection (for example, targeted versus 5K Xenium panels). Larger panels increase multiplexing but often reduce sensitivity, increase cost and lengthen processing time, and comparative data remain limited.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Biomedical Data Science Center, Lausanne University Hospital, University of Lausanne, Lausanne, Switzerland. <sup>2</sup>Department of Oncology, Lausanne University Hospital, Swiss Cancer Center Leman, Lausanne, Switzerland. Ludwig Institute for Cancer Research, Lausanne, Switzerland. Agora Translational Research Center, Lausanne, Switzerland. <sup>5</sup>Swiss Institute of Bioinformatics, Lausanne, Switzerland. <sup>6</sup>Faculty of Biology and Medicine, University of Lausanne, Lausanne, Switzerland. School of Life Sciences, Ecole Polytechnique Fédérale de Lausanne, Lausanne, Switzerland. These authors contributed equally: Mariia Bilous, Daria Buszta, Jonathan Bac, Senbai Kang. These authors jointly supervised this work: Raphael Gottardo, Krisztian Homicsko.  e-mail: [Krisztian.Homicsko@chuv.ch](mailto:Krisztian.Homicsko@chuv.ch); [Raphael.Gottardo@chuv.ch](mailto:Raphael.Gottardo@chuv.ch)</span></small>

Janesick et al.<sup>3</sup> were the first to present data generated on the Xenium platform and to perform an in-depth comparison with Visium and Chromium, single-nucleus RNA sequencing (snRNA-seq), using adjacent tissue sections from two samples. Their study demonstrated that the Xenium platform provides higher resolution and sensitivity, while also highlighting the potential for integrating multiple platforms. Cook et al.<sup>9</sup> performed a direct comparison of Xenium and CosMx from a single FFPE block of one patient. Their findings indicated better segmentation in CosMx but higher sensitivity in Xenium. Ren et al.<sup>10</sup> conducted an in-depth comparison of Xenium 5K, CosMx 6K and Visium HD but again analyzed only three samples. More recently, Wang et al.<sup>11</sup> compared Xenium (multiple targeted panels, but no 5K) with MERSCOPE and CosMx using 13 samples but limited to tissue microarrays. While they reported similar findings, their analysis was limited, without touching on critical factors such as segmentation and transcript contamination as we discuss below. One of the most comprehensive analyses so far is that of Marco Salas et al.<sup>12</sup>, who performed a systematic quality assessment of the Xenium platform by analyzing 25 primarily public samples across multiple tissues and benchmarking its performance against other spatial transcriptomics technologies. Their results consistently confirmed the high sensitivity of Xenium and provided valuable recommendations for analytical strategies. Overall, existing studies remain limited in scale—typically including only a few patients (or relying on tissue microarrays)—and none has directly compared targeted Xenium panels with the newer 5K panel in terms of transcript sensitivity and specificity, factors that are essential for robust downstream analyses.

Multiple studies have demonstrated that individual transcripts may be incorrectly assigned to cells, either due to inaccurate segmentation or transcript spillover into adjacent cells<sup>13,14</sup>—leading to background contamination<sup>12</sup> that can affect downstream analyses. Transcript misassignments can result in the formation of artificial transcriptomic doublets (or multiplets), where gene expression signatures from different cell types become mixed and ambiguous. As we demonstrate later in this study, these mixed profiles do not correspond to actual physical doublets as defined in the single-cell sequencing field, but instead arise from signal-level mixing within spatial data. While some of this signal mixing can be attributed to cells overlapping along the z axis<sup>12,15</sup>, causing spillover during x–y plane segmentation—this alone does not fully account for the extent of the contamination, as we explore in this study. Indeed, Marco Salas et al.<sup>12</sup> reported contamination associated with cellular expansion in the standard Xenium segmentation, suggesting that transcript spillover within the x–y plane contributes substantially to background signal. However, aside from providing an automated method to adjust the expansion parameter, they did not propose a mechanism to correct this contamination. Mitchel et al.<sup>16</sup> demonstrated that transcript misassignment can generate artificial cell–cell correlations (or communication signals), resulting in incorrect biological interpretations. To address this challenge, they proposed a correction method that leverages weighted non-negative matrix factorization and conditional random fields to reduce signal contamination. Ergen and Yosef<sup>14</sup> framed this problem as transcript diffusion (or spillover) and introduced a probabilistic approach to correct for it. Wu, Beechem and Danaher<sup>17</sup> proposed a comparable method for CosMx data, reassigning transcripts to their most likely cell of origin. These findings suggest that transcript spillover is a widespread challenge across spatial transcriptomic platforms.

Probabilistic segmentation methods that leverage transcript-level data have emerged as powerful tools for improving cell-level gene expression quantification, either by reducing signal spillover or enhancing morphological segmentation. One of the first such methods, Baysor, introduced by Petukhov et al.<sup>18</sup>, modeled spatial transcript distributions for cell segmentation. Building on this, Jones et al.<sup>19</sup> developed ProSeg, a three-dimensional segmentation method that leverages the spatial coordinates of each transcript. In addition, several other algorithms have been developed that incorporate transcript-level information, including Segger<sup>20</sup>, BIDCell<sup>21</sup> and FastReseg<sup>17</sup>, reflecting a broader shift toward data-driven segmentation strategies for resolving transcript misassignment. As we discuss later, our data suggest that transcript misassignment is probably driven, at least in part, by transcript spillover. Because transcript spillover and segmentation-related artifacts are often addressed using similar computational strategies— and spillover appears to be the dominant source of signal distortion in our data—we focus on ‘transcript spillover’ throughout this study.

Despite recent progress, existing datasets remain small and limited in scope, lacking the generalizability needed for broader application. Computational methods that leverage transcript-level data have shown clear improvements in signal purity; however, many still depend on heuristic corrections or complex, non-interpretable models, and have been validated on only a limited number of samples. These limitations highlight the need for larger, more representative studies and the development of simpler, more interpretable approaches for correcting spatial transcriptomic data.

Here, we present one of the most comprehensive Xenium datasets generated so far, spanning 41 tissue sections from breast and lung tumors across 27 donors. This resource was designed to investigate key challenges in spatial transcriptomics, including transcript spillover, assay specificity, panel performance (targeted versus 5K), segmentation and cell-type annotation. We also demonstrate how a snRNA-seq reference can be used to streamline cell-type annotation, evaluate data quality and mitigate transcript spillover. Finally, we introduce SPLIT (Spatial Purification of Layered Intracellular Transcripts), a simple yet effective computational method that integrates snRNA-seq with robust cell type decomposition (RCTD)<sup>22</sup> deconvolution to enhance signal purity. SPLIT resolves mixed signals caused by transcript spillover, improves cell-type separation and is compatible with any segmentation strategy.

## Results

## Data and experimental overview

We generated spatial transcriptomics data from 19 sections derived from FFPE blocks of breast cancer tissue and 22 sections from FFPE blocks of non-small-cell lung cancer (NSCLC), corresponding to 17 and 10 donors, respectively. Xenium profiling was performed on all samples using the targeted Breast panel for breast cancer samples, and the targeted Lung panel, a custom immuno-oncology panel (Custom IO) and the 5K PRIME panel for NSCLC samples. In addition, matched snRNA-seq and immunohistochemistry (IHC) data were generated for a selected subset of samples (see Methods and Supplementary Tables 1 and 2 for details).

Segmentation was performed on all Xenium data, resulting in single-cell resolution for subsequent analysis. For samples profiled with targeted panels, we used the default segmentation approach, which applies a 5-µm radius expansion around each nucleus to approximate cell boundaries. By contrast, for samples profiled with the 5K panel, we leveraged the availability of multimodal staining with a 5-µm radius expansion, which combines nuclear, cytoplasmic and membrane stains to enhance segmentation accuracy.

As described in the next section, snRNA-seq data are used to annotate the Xenium datasets and serve as a reference for evaluating data quality, including cell-type gene expression specificity and resolution. IHC is used to further validate the annotation—particularly to assess the potential misannotation of specific cell types due to transcript spillover (see Methods for details).

Figure 1a,b summarizes the experimental design, including the number of cells per sample, the number of transcripts per cell and the number of genes per panel. Despite substantial variability in cell capture across samples—probably due to differences in tissue size and

a

![](images/page_2_image_3.jpg)

![](images/page_2_image_4.jpg)

![](images/page_2_chart_5.jpg)

![](images/page_2_chart_6.jpg)

**Fig. 1 | Experimental design and key metrics. a**, Experiment names correspond to the profiling technology and panel used, with the number in parentheses indicating the panel size. Each sample is represented as a tile, and replicate experiments are marked with ‘x2’ or ‘x3’ within the tile to refer to the number of replicates. Columns group samples originating from the same donor. b, Density distributions of the number of transcripts per cell and the number of detected genes per cell for each sample, along with the number of cells per sample, color-coded by panel and assay type. c, Cell-type composition of all Xenium and Chromium samples, grouped by donor and colored by cell type. The colored strip alongside each row indicates the corresponding panel or assay. d, Integrated UMAPs grouped by panel and assay. Cells are colored by cell type as assigned by RCTD using matched Chromium reference at Level 2.1 annotation.

preservation quality—all samples produced high-quality data, with robust transcript and gene detection at the single-cell level.

**snRNA-seq data enable robust annotation of Xenium datasets** While Xenium data inherently provide single-cell resolution, we leveraged partially matched and annotated snRNA-seq datasets (Methods) to transfer cell-type annotations to each Xenium sample. For this, we applied RCTD<sup>22</sup>, a framework originally developed for spatial transcriptomics deconvolution, which we and others<sup>23</sup> have found to be highly effective for annotating Xenium data (Methods). Importantly, RCTD includes a doublet mode that helps account for mixed signals arising from segmentation errors, overlapping cells or transcript spillover that we discuss later.

Figure 1c shows the distribution of annotated cell populations across individual samples. The data demonstrate strong reproducibility among technical replicates while revealing substantial variability between patients and between technologies—namely, Chromium and Xenium. This variability is expected: Chromium relies on dissociated single nuclei and typically requires larger input numbers, a process known to introduce biases in cell-type representation<sup>24</sup>. While snRNA-seq has been shown to mitigate some of these biases, it does not eliminate them entirely<sup>25</sup>. By contrast, Xenium profiles intact tissue sections, preserving spatial context and reducing dissociation-related artifacts.

We explored the robustness of RCTD using nonmatched scRNA-seq references (Extended Data Fig. 1). Overall, we found generally consistent performance, with malignant cell annotation being more challenging in some samples (Extended Data Fig. 1). Given the substantial interpatient heterogeneity in malignant cell transcriptional profiles, our findings highlight the value of a matched reference for cancer research.

Similarly, the annotation remains robust across different Xenium panels, demonstrating that targeted gene panels effectively capture key information for defining major cell types—an aspect we explore further below.

## Xenium data show great consistency across patients and technical replicates

To evaluate the quality and consistency of Xenium single-cell data, we performed Uniform Manifold Approximation and Projection (UMAP)-based joint analyses across all samples, leveraging the transferred cell-type annotations. The data were stratified by panel and assay (Fig. 1d). Supplementary Figs. 1 and 2 present the same dataset faceted by sample and heatmaps of cell–cell distances, revealing that nonmalignant cell populations align consistently across individuals, whereas malignant cells cluster in a patient-specific manner, as anticipated. Batch integration metrics<sup>26</sup> (iLISI and Silhouette Batch; Extended Data Fig. 2) further confirm strong concordance of cell types across samples, without requiring batch correction or data integration, aside from Seurat log normalization. This indicates that both Xenium and Chromium platforms introduce little technical variation. The discrepancy between the two metrics reflects their differing sensitivities—iLISI captures local neighborhood mixing and is more sensitive, whereas Silhouette Batch evaluates global separation—an expected and previously reported phenomenon<sup>27</sup>. Overall, data from technical replicates derived from adjacent tissue sections show near-perfect concordance (Extended Data Fig. 3a), confirming the high reproducibility of the platform.

## Targeted gene panels outperform the 5K panel in sensitivity

As expected, Fig. 1b shows that the 5K panel detects a higher total number of transcripts and genes. However, this increase does not translate into improved cell-type separation (Fig. 1d) as quantified by multiple cell-type separation metrics, including Calinski–Harabasz, Davies– Bouldin, Leiden adjusted Rand index (ARI), Silhouette score and so on (Extended Data Fig. 2a). To investigate this further, we focused on genes shared across panels (n = 194) to assess whether the 5K panel exhibits reduced sensitivity when controlling for gene content.

Figure 2a and Extended Data Fig. 2b show that the 5K and Lung panels yield a comparable cell-type separation when analysis is restricted to shared genes and matched samples. However, approximately 60% of cells in the 5K dataset fail quality control (QC) owing to low transcript counts, indicating reduced sensitivity compared with the Lung panel. Consistently, for the same gene set, the 5K panel detects considerably fewer transcripts (Fig. 2b). This observed reduction in sensitivity is consistent with known limitations of the 5K panel and probably reflects protocol modifications, such as the reduced probe count to limit optical overcrowding.

We also assessed gene expression consistency between adjacent tissue sections using shared genes across panels. As shown in Fig. 2c and Extended Data Fig. 3b,c, the 5K and targeted panels exhibit a reasonable correlation, although the 5K panel consistently shows lower sensitivity. Notably, the 5K sensitivity is comparable to Chromium (Fig. 2b), underscoring a key trade-off between gene breadth and detection depth. While the 5K panel covers a broader set of genes, these results highlight important limitations in sensitivity.

## Targeted and 5K panels show high concordance in cell-type composition

Despite the reduced sensitivity of the 5K panel, we observe good consistency in cell-type composition between adjacent sections profiled with different panels (Fig. 2d), suggesting that the broader gene coverage of the 5K panel might help compensate for its reduced sensitivity. Similar concordance is observed between the 5K and Custom IO panels (Extended Data Fig. 3d). Notably, the two targeted panels—Custom IO and Lung— exhibit the highest consistency despite their limited gene overlap (n = 87) (Extended Data Fig. 3e). This suggests that Xenium is robust to variations in gene panel design—at least within the context of targeted panels that share the same underlying chemistry. To test whether better agreement between targeted panels is explained by segmentation differences, we reanalyzed 5K data using the same 5-μm expansion method but found no notable improvement in correlation (Extended Data Fig. 3f,g).

To further evaluate the similarity of cell-type profiles between the Xenium platform (5K and targeted panels) and the Chromium reference, we computed correlations across matched donor samples. Both Xenium panels exhibit good agreement with Chromium-derived profiles, with the 5K panel resembling the Chromium data more in terms of sensitivity (Fig. 2e and Extended Data Fig. 4).

## Targeted gene panels provide extensive information for defining major cell types

To assess how gene set size influences cell-type resolution, we reanalyzed the Chromium data using only the genes included in the targeted panels. As shown in Extended Data Fig. 3h and analytically supported in Extended Data Fig. 2c, Chromium data achieve a clear separation of cell types despite the reduced gene sets. Moreover, this separation persisted even when the analysis was further constrained to a subset of 194 genes shared between the targeted Lung and 5K panels (Fig. 2a). These findings suggest that the diminished resolution observed in the Xenium data is not solely due to a limited number of genes analyzed.

Notably, after restricting to shared genes, the Lung and 5K panels still failed to achieve the same level of cell-type separation as observed with Chromium data (Extended Data Fig. 2b,c). This supports the idea that transcript spillover between neighboring cells may blur cell-type boundaries, limiting resolution in spatial transcriptomics.

## Xenium data exhibit substantial transcript spillover

We applied RCTD in doublet mode to annotate Xenium data, modeling each cell as a mixture of a primary and secondary cell type with weights $w _ { 1 }$ and $w _ { 2 } ,$ and classifying cells as singlets or doublets (Supplementary Fig. 3a and Methods). Importantly, RCTD ‘doublets’ in Xenium rarely represent true biological doublets but instead reflect signal mixing (Supplementary Note 1); therefore, we refer to cells with evidence secondary as ‘contaminated’ and those without as ‘pure’.

a

![](images/page_4_image_3.jpg)

![](images/page_4_image_4.jpg)

![](images/page_4_chart_5.jpg)

![](images/page_4_chart_6.jpg)

c

![](images/page_4_chart_8.jpg)

![](images/page_4_chart_9.jpg)

Consistency of cell-type composition between Lung and 5K panels

![](images/page_4_chart_11.jpg)

![](images/page_4_chart_12.jpg)

![](images/page_4_chart_13.jpg)

![](images/page_4_chart_14.jpg)

d

![](images/page_4_chart_16.jpg)

![](images/page_4_chart_17.jpg)

e

![](images/page_4_chart_19.jpg)

L1

![](images/page_4_chart_21.jpg)

![](images/page_4_chart_22.jpg)

Fig. 2 | Comparison of Xenium prime (5K) and targeted (Lung) panels. a, UMAP visualization of lung cancer samples based on 194 genes common to the Xenium 5K panel, Xenium Lung panel and Chromium data. Xenium UMAPs are restricted to samples profiled with both Lung and 5K panels. Cells are colored according to their annotated cell types at Level 2.1. b, Distribution of transcript counts per cell in the Xenium 5K, Xenium Lung and Chromium datasets, restricted to the common genes. c, Scatterplot showing average expression of common genes in matched samples from the Xenium 5K and Xenium Lung panels. d, Scatterplot showing cell-type composition in matched samples from the Xenium 5K and Xenium Lung panels. e, Scatterplots comparing average

![](images/page_4_chart_24.jpg)

![](images/page_4_chart_26.jpg)

Some studies attribute such admixtures to domain-specific background noise<sup>12</sup>, others ascribe them primarily to vertical (z axis) cell overlap<sup>15</sup>, and additional reports show frequent signal mixing within the same z plane<sup>16</sup>. As both our data (Supplementary Note 2) and prior works<sup>12</sup> reported reduced signal admixture when restricting profile to nuclear transcripts, we further investigated the contribution of horizontal transcript spillover to signal contamination.

L3

![](images/page_4_chart_29.jpg)

![](images/page_4_chart_30.jpg)

![](images/page_4_chart_31.jpg)

expression of the 194 common genes between Chromium and Xenium Lung, and between Chromium and Xenium 5K, in CD8+ T cells and malignant cells. Analyses are based on matched samples from two donors (L1 and L3) profiled with all three assays. Extended comparisons across all cell types, and a direct comparison between Xenium Lung and Xenium 5K panels, are shown in Extended Data Figs. 3 and 4. R, Spearman’s rank correlation coefficient; P values were computed using a two-sided t-test and were not adjusted for multiple comparisons, given the small number (n = 6) of independent donor-level tests. The dashed line indicates the identity (y = x). A solid line indicating generalized linear model (GLM) fit is shown for visualization only.

For this, we compared contamination levels—estimated by the RCTD-assigned weight of the secondary cell type in each cell (w<sub>2</sub>)—with the local relative abundance of that same cell type in the surrounding two-dimensional neighborhood—estimated as normalized sum of the RCTD weights corresponding to this cell type (Fig. 3a,b). These metrics show strong cosine similarity (Fig. 3c), indicating that elevated local concentrations of a given cell type align with increased contamination from that type, consistent with transcript spillover. This relationship is reproducible across publicly available Xenium datasets from multiple tissues and across alternative segmentation strategies (Supplementary Note 3), supporting the generality of transcript spillover.

To assess cell-type-specific contamination propensity, we defined a spillover index. For each pair of cell types, we calculated the cosine similarity between the contamination level of the primary (that is, affected) cell type (w<sub>2</sub>) and the local abundance of the secondary (that is, contaminating) cell type in its neighborhood. Averaging these pairwise scores across all primary cell types yields a spillover index that summarizes the tendency of each cell type to contribute contaminating signal (Fig. 3d, Extended Data Fig. 5 and 6, and Methods). More abundant cell types show higher spillover indices, with malignant cells ranking highest. Accordingly, we used malignant cells to illustrate tumor-driven contamination of neighboring cells. Figure 3e shows a clear association between malignant cell abundance and local contamination.

To further illustrate this effect and provide orthogonal validation, we performed multiplexed IHC on a subset of samples following Xenium analysis (Methods). As protein staining is less prone to spillover artifacts, IHC offers an independent modality to validate spatial transcriptomic signals and cell-type annotations. In particular, the IHC data allowed us to confidently identify CD8+ T cells (stained in pink) and malignant cells (stained in red). Consistent with our hypothesis of physical transcript spillover, Fig. 3a,f,g shows tumor-specific transcripts (small brown dots) extending into adjacent CD8+ T cells, supporting the presence of spillover contamination. In some instances, this contamination is sufficiently strong that RCTD confuses the primary and secondary cell types (Fig. 3f).

## Signal decomposition reduces spillover and enhances cell-type purity

To address spatial spillover and the more general issue of cell-level contamination, we introduce a computational strategy that alleviates these effects by decomposing mixed expression profiles (Methods). Our approach leverages RCTD and cellular decomposition to separate mixed signals into cell-type-specific components, thereby minimizing contributions from secondary cell types. Specifically, RCTD is used to model each cell’s expression profile as a weighted combination of

## Fi 3 | Transcript spillover in X ni m d t and the SPLIT rifi ti n g. e u a a pu ca o

**approach. a**, Section of a Xenium sample showing cell segmentation overlaid with RCTD-derived cell-type annotations. Border colors indicate the primary cell type assigned to each cell. Pie charts represent RCTD-computed cell-type compositions, where sector size corresponds to the proportion of each cell type and color denotes identity. Small dots represent transcripts specific to tumor cells (brown: MUC1, F3, FASN, KRT7 and EPCAM) and CD8+ T cells (blue: CD8A). b, Schematic illustrating the definition of a cell’s neighborhood (top) and its neighborhood composition (bottom). The local abundance of contaminating cell type is defined as the proportion of the cell’s secondary cell type (brown) within its spatial neighborhood. Colors represent distinct cell types. c, Cosine similarity between a cell’s secondary cell-type weight (w<sub>2</sub>) and the average proportion of the same cell type in its neighborhood, across all cells and samples. Each dot represents one Xenium sample; lines connect samples from the same donor. Box plots show the median and interquartile range (IQR), with whiskers extending to the nearest value outside 1.5× IQR. Breast: n = 19 samples (17 biological and 3 technical replicates); Lung: n = 11 samples (10 biological and 2 technical replicates); Custom IO: n = 6 samples (5 biological and 2 technical replicates); 5K: n = 6 biological replicates. d, Cell-type spillover index. Each dot represents the average cosine similarity between a cell’s secondary cell-type weight (w<sub>2</sub>) and the proportion of that same cell type in its spatial neighborhood, computed for a given cell-type pair across all Xenium samples profiled with the Lung panel (see Extended Data Fig. 5a for other panels). Dot size indicates the number of samples reference cell-type profiles (Fig. 3h). These weights are then used to proportionally assign transcripts to their most likely sources—primary or secondary—based on cell-type decomposition (Methods).

Using this strategy, we introduce SPLIT, a framework that separates mixed signals by splitting each cell according to its inferred cellular composition. UMAP embeddings of SPLIT-corrected cells (Extended Data Fig. 7a,b) show improved clustering and separation compared to the original mixed signals, consistent across all panels and for both matched and external references. Quantitative validation of these improvements is provided in the following section.

By default, SPLIT decomposes all contaminated cells by preserving the expression profile of the primary cell type (Fig. 3h). In addition, SPLIT can leverage spatial information to assess the abundance of secondary signals in the local neighborhood (that is, local spillover potential), enabling selective decomposition only when contamination is likely and preventing overcorrection of phenotypes that may be underrepresented or absent in the reference. For instance, cycling tumor cells—missing from our reference but present in some matching Xenium samples—were often classified as malignant cells contaminated by cycling lymphocytes. SPLIT avoids decomposing such cells, preserving distinct and biologically relevant populations (Extended Data Fig. 8).

Beyond profile purification, SPLIT also enables phenotype refinement by shifting the primary phenotype assignment to one of the secondary phenotypes, based on transcriptional neighborhood homogeneity. We refer to this process as SPLIT-shift (Extended Data Fig. 7c).

## SPLIT compares favorably to other correction methods

Next, we evaluated SPLIT’s performance relative to other correction methods, namely ResolVI<sup>14</sup> and ovrlpy<sup>15</sup> as well as to various segmentation approaches. Some of these segmentation methods (that is, ProSeg) also directly model transcript spillover. Because SPLIT and other signal enhancement techniques can be combined with any segmentation method, we assessed all combinations in our comparison.

Visual inspection of UMAPs shows that SPLIT improves cell-type separation (Fig. 4a). To quantitatively evaluate performance, we compared each correction method across different segmentation outputs based on cell type separation, batch integration and the retention of cells and transcripts. An optimal correction method should enhance separation between cell types, avoid introducing or amplifying batch effects, and preserve as many cells and transcripts as possible (Fig. 4b–d). Although not the primary focus of our study, these same metrics can also inform comparisons between segmentation algorithms.

in which the cosine similarity was statistically significant (P value <0.01, onesided permutation test, n = 1,000), and color denotes the average correlation value. The adjacent bar plot summarizes these values per secondary (that is, contaminating) cell type, representing the overall cell-type spillover index. e, Spearman correlation between w<sub>2</sub> and the proportion of malignant signal in spatial neighborhood of tumor-exposed cells (cells where the secondary cell type is ‘malignant cell’), faceted by primary cell type. P values were computed using a two-sided t-test. f, IHC and morphology image showing a cell identified as a CD8 T cell by IHC but annotated as a tumor cell by RCTD due to high levels of tumorspecific transcripts. The border color indicates the RCTD-assigned primary cell type. Dots represent cell-type-specific transcripts (tumor in brown, CD8+ T cell in blue). g, IHC and morphology image of a cell confidently annotated as a CD8+ T cell by both IHC and RCTD (singlet), displaying residual tumor-specific transcripts. Arrows indicate cells where the primary and secondary labels appear to be swapped. The border color represents the RCTD-assigned primary cell type; dots show tumor (brown) and CD8 T cell (blue) transcripts. h, Schematic of the RCTD cell-type annotation in doublet mode. Each cell is modeled as a mixture of two cell types (primary and secondary) with proportions w<sub>1</sub> and w<sub>2</sub>. SPLIT decomposes this mixture into purified primary and secondary components based on reference profiles and assigned weights. By default, the primary profile is retained and used in downstream analysis. Panels a, f and g correspond to samples from the same donor (Lung L1).

In addition, to assess transcript spillover, we adopted a previously described<sup>16</sup> neighborhood-based logistic-regression approach that tests whether gene expression in a given cell type predicts proximity to a potential contaminating cell type. Our analysis focused on malignant cells and T cells: malignant cells have larger spillover index and tend to release large amounts of RNA, while T cells are smaller and contain fewer transcripts, and are thus more vulnerable to contamination (Fig. 3d–g). We had access to IHC data for both cell types, which enabled visual inspection of the results.

Overall, all correction methods improve cell-type separation (Fig. 4b, top row) and decrease contamination (Fig. 4e) across all segmentation methods. We further observe that nucleus segmentation

a

![](images/page_6_image_6.jpg)

![](images/page_6_image_7.jpg)

![](images/page_6_image_8.jpg)

![](images/page_6_chart_9.jpg)

d

![](images/page_6_chart_11.jpg)

e

Correlation between w and proportion of the secondary signal in cell's neighborhood in tumor-exposed cells

![](images/page_6_chart_14.jpg)

![](images/page_6_chart_15.jpg)

f

h

![](images/page_6_image_18.jpg)

![](images/page_7_image_2.jpg)

b

![](images/page_7_chart_4.jpg)

![](images/page_7_chart_5.jpg)

![](images/page_7_chart_6.jpg)

![](images/page_7_chart_7.jpg)

![](images/page_7_chart_8.jpg)

![](images/page_7_chart_9.jpg)

![](images/page_7_chart_10.jpg)

![](images/page_7_chart_11.jpg)

e

![](images/page_7_chart_13.jpg)

f

![](images/page_7_chart_15.jpg)

![](images/page_7_chart_16.jpg)

![](images/page_7_chart_17.jpg)

g

![](images/page_7_image_19.jpg)

**Fig. 4 | SPLIT improvements and comparison of segmentation approaches.** a, UMAPs of Xenium cell-level data obtained before (raw) and after count correction for the Lung and 5K panels, and default (that is, 5 μm for the Lung panel and multimodal (MM) 5 μm for the 5K panel) or ProSeg segmentation. Colored by cell-type annotation. b–f, Metrics obtained before (raw) and after count correction for different segmentations and count correction methods, for Lung and 5K panel: biological conservation and batch correction metrics from SCIB (higher is better) (b); number of cells (c); median number of genes (d); strength of T cell contamination by malignant cells (e). Assessed by the number of malignant marker genes (with N = 20 markers) found in the top 20 ranks of sorted logistic regression coefficients. f, Cosine similarity of Xenium with Chromium snRNA-seq T cell pseudo-bulk profiles. All box plots show the median and interquartile range (IQR), with whiskers extending to the nearest value outside 1.5× IQR. Lung (left): n = 11 samples (10 biological and 2 technical replicates); 5K (right): n = 6 biological replicates. g, Dot plots showing normalized enrichment scores (NES) and −log<sub>10</sub> FDR for Prerank GSEA ran using differential expression log fold changes for T cells close versus distant from malignant cells. Rows are individual samples. Top: Lung panel with 5 μm segmentation. Bottom: Lung panel with ProSeg segmentation.

(0 µm), sometimes assumed to be contamination-free<sup>19</sup>, still shows signs of contamination which are improved by count correction (Fig. 4e). Samples profiled with the 5K panel displayed much lower contamination compared with other gene panels, especially when using multimodal segmentation (Fig. 4e). However, this reduction may be attributed to decreased statistical power resulting from a lower number of transcripts detected per gene. Batch effects are overall unchanged by correction methods, except for ResolVI, which sometimes results in slightly worse iLISI (Fig. 4b, bottom row).

SPLIT achieves the best cell-type separation (Fig. 4a,b, top row) and the highest cosine similarity with Chromium snRNA-seq profiles (Fig. 4f). While this is expected given that SPLIT relies on Chromium reference to resolve mixed cell-type signals, these results confirm its effectiveness in practice. While all correction methods reduce contamination (Fig. 4e), ovrlpy and ResolVI substantially decrease the number of expressed genes, resulting in many empty or near-empty cells (Fig. 4c). Once these low-expression cells are removed, the remaining cells express a higher median number of genes compared to raw segmentation data (Fig. 4d).

Our data further demonstrate that segmentation algorithms strongly impact cell-level transcript quantification. ProSeg yields a higher median gene count, including many low-expression values, probably reflecting its probabilistic assignment of nonzero expression genes that may otherwise be undetected. Overall, ProSeg outperforms Baysor, Multimodal and Segger (Fig. 4b), and combining ProSeg with SPLIT yields the greatest overall improvement, demonstrating that SPLIT can be combined with any segmentation tool.

While our comparative analysis primarily focuses on lung samples—owing to the availability of multiple gene panels—similar analyses in breast cancer samples yielded consistent conclusions (Extended Data Fig. 9).

## T cells near malignant cells exhibit increased exhaustion signatures

To further demonstrate SPLIT’s utility for biological insight, we examined phenotypic differences between T cells located near malignant cells and those positioned farther away in lung tissues, both before and after correction. In the default 5 μm segmentation—and to a lesser extent with ProSeg—T cells adjacent to tumor regions exhibited spurious enrichment of malignant and epithelial gene signatures in the raw data (Fig. 4g). While methods like ResolVI and Ovrlpy reduced this contamination and partially recovered T cell signatures, their effects were inconsistent; notably, ResolVI occasionally suppressed both contaminating and T cell programs. By contrast, SPLIT consistently removed nonspecific signals while preserving or enhancing T cell signatures across segmentations.

Following SPLIT correction, T cells near tumor cells showed stronger exhaustion signatures, including increased expression of canonical markers such as HAVCR2 (TIM-3), CTLA4, PDCD1, LAG3 and CXCL13 (Extended Data Fig. 10), in line with prior studies<sup>19,28</sup>. For instance, Jones et al.<sup>19</sup> reported CXCL13 enrichment in T cells adjacent to malignant cells after ProSeg-based segmentation in renal cell carcinoma. Our results not only corroborate this finding but also highlight SPLIT’s added value, with greater enrichment of exhaustion markers and clearer removal of non-T-cell contamination. Combining ProSeg with SPLIT yielded further improvements, emphasizing their complementarity.

## Discussion

In this study, we leveraged an extensive Xenium spatial transcriptomics dataset to assess data quality, evaluate segmentation and correction strategies, and introduce SPLIT, a novel method for signal purification. Our analyses confirm that Xenium produces high-quality, highly reproducible data with low technical variation, enabling reliable integration across tissue sections and patients and offering strong potential for both single-sample and multisample spatial studies. Several of our findings were validated using additional publicly available Xenium dataset, supporting their generalizability. However, as our primary analyses were limited to two cancer types, further validation across additional datasets and tumor contexts will be required.

Our comparison of panel designs highlights that targeted panels, despite covering fewer genes, offer greater sensitivity and are sufficient to resolve major cell types. By contrast, the 5K panel offers broader coverage but reduced per-gene sensitivity and weaker downstream performance. This trade-off suggests opportunities to optimize probe composition by fine-tuning panel content or supplementing the 5K panel with additional targets, as recommended by 10x Genomics and supported by recent computational advances in probe<sup>29</sup>. As spatial transcriptomics scales to larger discovery studies, systematically quantifying this sensitivity–coverage trade-off and defining criteria for optimal panel design will be essential, particularly as reduced sensitivity may be acceptable in exploratory settings.

We also confirm previous reports that single-cell expression data derived from Xenium are prone to transcript contamination, stemming from segmentation inaccuracies and transcript spillover—two interrelated sources of error. Using complementary RCTD deconvolution and IHC data, we showed that this artifact is widespread and disproportionately affects low RNA-content cells, such as T cells. As noted by Mitchel et al.<sup>16</sup>, such contamination can substantially distort the inference of cellular niches—one of the key goals of spatial transcriptomics. These findings underscore the importance of developing robust computational strategies to correct for contamination and highlight the need for researchers to critically evaluate the outputs of cell–cell interaction inference tools. This concern is particularly relevant for emerging foundation models trained on large-scale spatial transcriptomics datasets, where self-supervised tasks often involve predicting masked cell phenotypes based on spatial context<sup>30,31</sup>. Uncorrected contamination may introduce systematic biases that propagate through downstream predictions, underscoring the need for caution when interpreting model outputs.

We demonstrated that incorporating snRNA-seq as a reference markedly enhances cell-type annotation. In addition, RCTD’s doublet model reveals the composition of mixed signals by estimating the contributing cell types and their relative proportions. We further leverage this model within SPLIT to decompose mixed signals and correct for transcript spillover, thereby improving cell-type resolution. While matched references from the same sample are preferable— particularly for distinguishing malignant populations—we show that external references also perform well, underscoring the robustness and generalizability of reference-based approaches. With the growing availability of reference datasets from initiatives such as the Human Cell Atlas<sup>32</sup>, we anticipate that reference-based analyses will become increasingly accessible. Nonetheless, future work will focus on developing reference-free versions of SPLIT to further expand its applicability.

We also evaluated the performance and implications of background correction and segmentation strategies, including our method, SPLIT. While many correction techniques can be applied independently of the segmentation algorithm, they often raise concerns about interpretability and the risk of overcorrection—particularly when used in combination with transcript-space segmentation methods like ProSeg, which already account for spillover. This is especially evident with approaches such as Ovrlpy and ResolVI, which can substantially reduce gene counts and, as a result, may compromise statistical power. By contrast, SPLIT is less prone to these artifacts, as it operates as a reference-based signal decomposition method rather than a direct spatial correction layer. Its outputs are inherently more interpretable, and importantly, SPLIT pre-serves gene detection levels more effectively than alternative methods.

Segmentation in transcript space—particularly using probabilistic methods such as ProSeg—improves cell-type resolution, especially when paired with targeted panels. However, these gains are more modest with the 5K panel, probably due to its lower sensitivity and the increased complexity of performing segmentation in a higher-dimensional space. Nevertheless, transcript-based segmentation remains fully compatible with correction methods like SPLIT, allowing them to be effectively combined for enhanced resolution. Notably, applying SPLIT to the 5K panel improved cell-type separation when using the default 5-μm expansion, highlighting its utility even under standard segmentation conditions. This advantage was further evident in our analysis of T cells proximal to malignant regions, where SPLIT markedly enhanced detection of exhaustion signatures following correction.

An important consideration when using SPLIT is the interpretation of mixed cellular phenotypes inferred from deconvolution, as substantial contamination—particularly in low–RNA content cells such as T cells—can lead to misclassification of the true phenotype as secondary. This general limitation of deconvolution-based approaches motivates strategies to better resolve mixed signals. In the current implementation, we retain the primary phenotype but optionally allow phenotype shifts through a simple procedure we refer to as SPLIT-shift, while future extensions could incorporate more advanced criteria, including morphological features, to infer true cellular identity.

Although originally developed for RCTD, SPLIT is now deconvolution-agnostic, supports generic deconvolution outputs and enables alternative strategies for handling contaminating transcripts, including reassignment to neighboring cells of the appropriate type, to be tested in future work.

It is also important to recognize that both reference-based celltype annotation and SPLIT assume that all relevant cell types are pre-sent in the reference. The absence of phenotypes can compromise annotation, potentially resulting in artificial contaminated assignments as the model attempts to account for unrepresented variation. For instance, cycling tumor cells may be incorrectly decomposed into a combination of cycling T cells and noncycling tumor cells. This represents a critical caveat that users should consider when interpreting annotation and decomposition results.

## Online content

Any methods, additional references, Nature Portfolio reporting summaries, source data, extended data, supplementary information, acknowledgements, peer review information; details of author contributions and competing interests; and statements of data and code availability are available at [https://doi.org/10.1038/s41592-026-03089-8](https://doi.org/10.1038/s41592-026-03089-8).

## References

1. Marx, V. Method of the Year: spatially resolved transcriptomics. Nat. Methods 18, 9–14 (2021).

2. Dong, Y. et al. Transcriptome analysis of archived tumors by Visium, GeoMx DSP, and Chromium reveals patient heterogeneity. Nat. Commun. 16, 4400 (2025).

3. Janesick, A. et al. High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis. Nat. Commun. 14, 8353 (2023).

4. Chen, K. H., Boettiger, A. N., Moffitt, J. R., Wang, S. & Zhuang, X. Spatially resolved, highly multiplexed RNA profiling in single cells. Science 348, aaa6090 (2015).

5. He, S. et al. High-plex imaging of RNA and proteins at subcellular resolution in fixed tissue by spatial molecular imaging. Nat. Biotechnol. 40, 1794–1806 (2022).

6. Choi, H. et al. Spatial transcriptomics reveals spatially diverse cancer-associated fibroblast in lung squamous cell carcinoma linked to tumor progression. Preprint at bioRxiv [https://doi.org/10.1101/2024.05.16.594592](https://doi.org/10.1101/2024.05.16.594592) (2024).

7. Grande, E. et al. Spatial biomarkers of response to neoadjuvant therapy in muscle-invasive bladder cancer: the DUTRENEO trial. Preprint at medRxiv [https://doi.org/10.1101/2025.02.07.25321742](https://doi.org/10.1101/2025.02.07.25321742)(2025).

8. Jia, G. et al. Spatial immune scoring system predicts hepatocellular carcinoma recurrence. Nature [https://doi.org/10.1038/s41586-025-08668-x](https://doi.org/10.1038/s41586-025-08668-x) (2025).

9. Cook, D. P. et al. A comparative analysis of imaging-based spatial transcriptomics platforms. Preprint at bioRxiv [https://doi.org/10.1101/2023.12.13.571385](https://doi.org/10.1101/2023.12.13.571385) (2023).

10. Ren, P. et al. Systematic benchmarking of high-throughput subcellular spatial transcriptomics platforms across human tumors. Nat. Commun. 16, 9232 (2025).

11. Wang, H. et al. Systematic benchmarking of imaging spatial transcriptomics platforms in FFPE tissues. Nat. Commun. 16, 10215 (2025).

12. Marco Salas, S. et al. Optimizing Xenium In Situ data utility by quality assessment and best-practice analysis workflows. Nat. Methods 22, 813–823 (2025).

13. Du, L., Kang, J., Hou, Y., Sun, H.-X. & Zhang, B. SpotGF: denoising spatially resolved transcriptomics data using an optimal transport-based gene filtering algorithm. Cell Syst. 15, 969–981 (2024).

14. Ergen, C. & Yosef, N. ResolVI—addressing noise and bias in spatial transcriptomics. Preprint at bioRxiv [https://doi.org/10.1101/2025.01.20.634005](https://doi.org/10.1101/2025.01.20.634005) (2025).

15. Tiesmeyer, S. et al. 2D, or not 2D? Investigating vertical signal integrity of tissue slices. Preprint at bioRxiv [https://doi.org/10.1101/2025.01.13.632601](https://doi.org/10.1101/2025.01.13.632601) (2025).

16. Mitchel, J., Gao, T., Petukhov, V., Cole, E. & Kharchenko, P. V. Impact and correction of segmentation errors in spatial transcriptomics. Nat. Genet. [https://doi.org/10.1038/s41588-025-02497-4](https://doi.org/10.1038/s41588-025-02497-4) (2026).

17. Wu, L., Beechem, J. M. & Danaher, P. Using transcripts to refine image-based cell segmentation with FastReseg. Sci. Rep. 15, 30508 (2025).

18. Petukhov, V. et al. Cell segmentation in imaging-based spatial transcriptomics. Nat. Biotechnol. 40, 345–354 (2022).

19. Jones, D. C. et al. Cell simulation as cell segmentation. Nat. Methods [https://doi.org/10.1038/s41592-025-02697-0](https://doi.org/10.1038/s41592-025-02697-0) (2025).

20. Heidari, E. et al. Segger: fast and accurate cell segmentation of imaging-based spatial transcriptomics data. Preprint at bioRxiv [https://doi.org/10.1101/2025.03.14.643160](https://doi.org/10.1101/2025.03.14.643160) (2025).

21. Fu, X. et al. BIDCell: biologically-informed self-supervised learning for segmentation of subcellular spatial transcriptomics data. Nat. Commun. 15, 509 (2024).

22. Cable, D. M. et al. Robust decomposition of cell type mixtures in spatial transcriptomics. Nat. Biotechnol. 40, 517–526 (2022).

23. Cheng, J., Jin, X., Smyth, G. K. & Chen, Y. Benchmarking cell type annotation methods for 10x Xenium spatial transcriptomics data. BMC Bioinformatics 26, 22 (2025).

24. van den Brink, S. C. et al. Single-cell sequencing reveals dissociation-induced gene expression in tissue subpopulations. Nat. Methods 14, 935–936 (2017).

25. Ding, J. et al. Systematic comparison of single-cell and single-nucleus RNA-sequencing methods. Nat. Biotechnol. 38, 737–746 (2020).

26. Luecken, M. D. et al. Benchmarking atlas-level data integration in single-cell genomics. Nat. Methods 19, 41–50 (2022).

27. Tran, H. T. N. et al. A benchmark of batch-effect correction methods for single-cell RNA sequencing data. Genome Biol. 21, 12 (2020).

28. Tietscher, S. et al. A comprehensive single-cell map of T cell exhaustion-associated immune environments in human breast cancer. Nat. Commun. 14, 98 (2023).

29. Zhang, Y. et al. Gene panel selection for targeted spatial transcriptomics. Genome Biol. 25, 35 (2024).

30. Wen, H. et al. CellPLM: pre-training of cell language model beyond single cells. Preprint at bioRxiv [https://doi.org/10.1101/2023.10.03.560734](https://doi.org/10.1101/2023.10.03.560734) (2023).

31. Schaar, A. C. et al. Nicheformer: a foundation model for single-cell and spatial omics. Preprint at bioRxiv [https://doi.org/10.1101/2024.04.15.589472](https://doi.org/10.1101/2024.04.15.589472) (2024).

32. Regev, A. et al. The Human Cell Atlas. eLife 6, e27041 (2017).

**Publisher’s note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by/4.0/](http://creativecommons.org/licenses/by/4.0/).

© The Author(s) 2026

## Methods

## Human samples

All patients provided informed consent for the use of the tumor samples in this study. The protocol used for sample collection was approved by the local ethics committee (CER-VD, BASEC ID 2016-02094).

## Datasets

**Study design.** Data were generated from 10 FFPE NSCLC samples and 17 FFPE breast cancer samples. Xenium spatial transcriptomics was performed on all samples using different gene panels, with the 5K panel specifically applied to lung samples. In addition, matched snRNA-seq and multiplexed IHC data were generated for selected samples, as detailed below and in Fig. 1.

**Xenium.** Xenium lung tissues were processed using three gene panels in parallel, the 10x Human Lung panel, a custom immuno-oncology panel (Custom IO; see Supplementary Table 2 for the gene list) and the 10x Prime 5K Human Pan Tissue & Pathways panel, allowing an investigation into how the choice of a gene panel may affect downstream analyses. For breast samples, we used the 10x Human Breast panel.

**snRNA-seq.** snRNA-seq data were obtained from FFPE blocks from eight patients, four per disease group, on the Chromium platform with NEXT-GEM FLEX chemistry. Details about this dataset and its methodology are available in the publication by Dong et al.<sup>2</sup>.

**IHC.** Two post-Xenium slides—one per disease—containing a total of five tissue sections were immunohistochemically stained for 4′,6-diamidino-2-phenylindole (DAPI; Spectral DAPI, AKOYA), CD8 (Cellmarque, Clone SP16, 108R) and pan-cytokeratin (panCK, Dako, Clone AE1/AE3, IS053) in an autostainer (ventana Discovery Ultra, Roche) using the Tyramide Signal Amplification system (OPAL, Akoya), allowing us to identify CD8+ T cells and malignant cells. Antigenicity was reduced in some samples, particularly those processed with the multimodal staining protocol used for Xenium segmentation, leading to failed IHC staining in certain cases. As a result, IHC yielded usable staining quality in only five samples.

## Data preprocessing and QC

**snRNA-seq.** Filtered barcode counts from CellRanger were analyzed using the Seurat package<sup>33</sup> (v. 5.0.1) in R (v. 4.3.2, [https://www.R-pro-ject.org/](https://www.r-project.org/)). Cells with at least 200 detected genes and fewer than 20% of reads mapping to mitochondrial genes were retained. To recover neutrophils, the gene threshold was lowered to 100 genes per cell, and cells forming a distinct cluster with high expression of canonical neutrophil markers (that is, FCGR3B, S100A9, IL1R2, CSF3R, FPR1 and NAMPT) were retained.

Raw counts were normalized using SCTransform, and the top 3,000 variable genes across samples were selected using SelectIntegrationFeatures. Dimensionality reduction was done using principal component analysis (PCA). Clustering was done via Seurat’s shared nearest neighbor modularity optimization algorithm (FindNeighbors and FindClusters) using 30 principal components and resolutions between 0.4 and 0.8.

Clusters were annotated based on the top differentially expressed genes and canonical markers. Significant markers were identified with Seurat::FindAllMarkers() (two-sided Wilcoxon’s rank sum test, Bonferroni correction, adjusted P < 0.05, log fold change >1). Subclustering enabled finer annotation, resulting in four hierarchical annotation levels. Cell-type labels were standardized to match ontology naming conventions. This dataset was used as a matched reference for RCTD cell-type annotation of Xenium data.

Annotation Level 2.1 was added for visualizing cell types on Xenium. As an extension of the broader Level 2, it distinguishes CD8+ T cells and supports validation with IHC staining.

**Xenium.** 10x segmentation. To facilitate segmentation, Xenium’s standard output includes a DAPI-stained image for nuclear localization along with the x, y and z coordinates of individual transcripts. Segmentation algorithms can leverage this information to assign transcripts to individual cells. Unless the multimodal segmentation kit is used, the default 10x segmentation algorithm expands from the nucleus outward—up to 5 µm or until it reaches the boundary of an adjacent cell.

In our study, the multimodal segmentation kit was applied only to the 5K panel. Therefore, we used the default 5-µm nuclear expansion-based segmentation for all other panels. In practice, segmentation results are identical for a substantial proportion of cells, as the multimodal method defaults to the 5-µm nuclear expansion when membrane staining is weak or absent. In either case, we consider these approaches to provide reasonable and consistent baselines for our analyses.

Alternative segmentations. Several alternative segmentation methods have been developed to improve upon the default 10x approach described above. In this study, we evaluated Baysor (v0.7.0, [https://github.com/kharchenkolab/Baysor](https://github.com/kharchenkolab/Baysor)), ProSeg (v2, [https://github.com/dcjones/proseg](https://github.com/dcjones/proseg), commit ef2d1ca8c535fd911b7cd37da47c-84de98e784a4) and Segger (a version adapted by us at [https://github.com/bdsc-tds/segger\_dev](https://github.com/bdsc-tds/segger_dev), commit 4bf56dec2a364de8eee4fcab663e798eb106e21a)—all of which utilize transcript-level information to guide segmentation. We applied these methods with default arguments to all Xenium samples. Specifically, when running Segger, we used 6,000 tokens for samples from the 5K panel and 500 tokens for others. These methods represent robust alternatives and serve as valuable baselines for benchmarking segmentation performance.

Quality control. Cells with fewer than ten counts or five genes were filtered out, as well as genes expressed in fewer than ten cells.

**IHC.**Analysis. Xenium and IHC images were coregistered using Xenium Explorer (v3.2.0). Xenium’s cell segmentation, as a GeoJSON file, was loaded into a project in Qupath (v0.5.1) with the corresponding IHC image (details included as part of our pipeline; see ‘Code availability’ section), and an object classifier was trained within QuPath to classify cells based on protein expression.

## Downstream analyses

**UMAP visualization.** UMAPs were computed for log-normalized snRNA-seq and for Xenium data at the sample and panel level using default scanpy<sup>34</sup> parameters for PCA, k-nearest neighbor (kNN) search and UMAP, except kNN n\_neighbors, which was set to 50.

**RCTD cell-type decomposition.** RCTD<sup>22</sup> is a computational method for deconvolving spatial transcriptomics data using single-cell RNA-seq references. It uses a Poisson regression model to represent each spatial unit (spot or segmented cell) as a mixture of cell-type-specific profiles, assigning weights that capture the contribution of each type. In doublet mode, RCTD restricts the decomposition to two cell types, assigning w<sub>1</sub> to the primary type and w<sub>2</sub> to the secondary type. In our analysis, we interpret the primary cell type as the cell’s true underlying identity, whereas the secondary type and its weight w<sub>2</sub> are treated as indicative of contaminating signal and its magnitude.

In addition to cell-type composition, RCTD in doublet mode assigns a ‘spot class’ to each unit, with four possible values: (1) singlet, for cells confidently assigned to a single type; (2) doublet\_certain, for cells confidently annotated as a mixture of two types; (3) doublet\_uncertain, for cells with a confident primary type but unclear contamination sources; and (4) rejects, for cells with uncertain annotation. This classification is based on the difference between two scores: the singlet score, the residual error between the observed profile and the primary reference profile, and the doublet score, the residual error to the weighted sum $( w _ { 1 }$ and $w _ { 2 } )$ of primary and secondary profiles. This doublet–singlet calling is based on the difference between two scores: singlet score and doublet score. The doublet calling is performed on a fixed threshold. Because residuals accumulate over all expressed genes, the score difference tends to be higher in larger panels (for example, 5K Prime), leading to higher apparent doublet rates. Therefore, doublet scores and rates are only meaningful for comparisons within the same panel.

**Xenium annotation with RCTD.** We performed cell-type annotation of Xenium data using the RCTD algorithm in doublet mode, leveraging both matched snRNA-seq and external scRNA-seq references (see ‘Data availability’ section). Each sample was annotated independently. To enhance the specificity of tumor cell detection, matched references were restricted to include only tumor cells derived from the corresponding donor, when donor-specific cells were available. Reference datasets were filtered to remove cells with fewer than 10 or more than 2,000 unique molecular identifiers (UMIs), and cell types represented by fewer than 25 cells were excluded. RCTD was run on raw UMI count data from both the reference and Xenium data. Due to the inherently lower UMI counts in single-cell resolution Xenium data, we applied a more permissive filtering strategy: cells with fewer than 10 total UMIs were excluded and do not appear in further plots, and the $\mathbf { U M } _ { - }$ min\_sigma parameter was reduced to 100 to account for the reduced transcript coverage compared with spot-based spatial transcriptomics in the original RCTD application. To improve the robustness of RCTD annotation, we provided the class\_df parameter, which groups cell types into broader classes. Finally, we applied mild postprocessing to the RCTD results, removing an arbitrary second cell type in highly confident singlets—specifically, singlets that showed no evidence of a secondary signal.

**Spatial spillover and contamination metrics.** A cell’s neighborhood composition is defined as the relative proportion of cell types within a cell’s spatial neighborhood. The spatial neighborhood consists of up to 20 nearest cells within a 15-µm radius. Each neighbor is represented by two cell types (primary and secondary) with associated weights defined above (namely $w _ { 1 }$ and w<sub>2</sub>), obtained from the RCTD decomposition. Within a neighborhood, weights are aggregated by cell type and normalized to sum to 1, yielding a vector of relative cell-type proportions, referred to as the neighborhood composition.

The proportion of the secondary cell type in the neighborhood is defined as the neighborhood composition weight corresponding to the secondary cell type. Equivalently, it can be described as the average weight of the signal corresponding to a given cell’s secondary cell type across all other cells in its spatial neighborhood.

The pairwise spillover index is defined as the cosine similarity between a cell’s secondary cell-type weight (w<sub>2</sub>) and the proportion of that same cell type within the cell’s spatial neighborhood, computed across all cells sharing a specific primary and secondary cell-type pair. A higher index suggests greater evidence of spillover from type 2 into type 1. For each sample, a pairwise spillover index was computed for cell-type pairs having at least 20 observations. Nonsignificant scores (<20 observations or permutation test false discovery rate (FDR) >0.01) were replaced with zeros.

The cell-type spillover index is derived by averaging the pairwise spillover indices across all primary cell types for each given secondary (contaminating) cell type. A higher index indicates stronger spillover originating from that secondary cell type. When averaging across all primary cell types, statistically nonsignificant observations (<20 observations or permutation test FDR >0.01) were treated as zeros.

**SPLIT correction.** To reduce contamination from secondary cell-type signals in an observed expression profile, we leveraged RCTD output. RCTD provides, for each cell, the primary and secondary cell-type labels, along with their weights $w _ { 1 }$ and $w _ { 2 } = 1 - w _ { 1 } ,$ which reflect the relative contributions of the primary and secondary reference profiles to the observed expression. Using these weights and the reference profiles, we computed a purified expression profile designed to separate the contribution of the primary cell type from the secondary cell type. Specifically, for each cell:

$$
\pmb { x } _ { \mathrm { d o u b l e t - S P L I T } } = \frac { w _ { 1 } \mathbf { r e f } _ { 1 } } { w _ { 1 } \mathbf { r e f } _ { 1 } + w _ { 2 } \mathbf { r e f } _ { 2 } } \odot \pmb { x } _ { \mathrm { o b s e r v e d } } ,
$$

where **ref**<sub>1</sub> and **ref**<sub>2</sub> are the average reference profiles of the primary and secondary cell types, respectively. Fraction bar and ${ { } ^ { \prime } } \odot { { } ^ { \prime } }$ correspond to element-wise division and product, respectively. Intuitively, this ratio (used as a scaling factor) is an estimate of the expected fraction of transcripts coming from the primary cell type. The complement, namely $\frac{w_{2}\mathbf{ref}_{2}}{w_{1}\mathbf{ref}_{1}+w_{2}\mathbf{ref}_{2}}$ , being the expected fraction of transcripts coming from the secondary cell type.

We call this approach doublet-SPLIT and by default apply it to cells classified as ‘doublets\_certain’ and ‘singlets’ that showed signs of contamination—that is, cells for which both a primary and secondary cell type were confidently assigned by RCTD.

For cells labeled as ‘doublets\_uncertain’, only the primary cell type is confidently assigned, and the secondary identity is considered ambiguous. To purify these cells, we performed a full-SPLIT as

$$
\mathbf{x}_{ full - SPIIT } = \frac{w_1 \mathbf{ref}_1}{\sum_{i=1}^{k} w_i \mathbf{ref}_i} \odot \mathbf{x}_{ observed }
$$

In addition, we observed that RCTD occasionally swaps the primary and secondary cell types. To account for this, we implemented a label-correction step termed SPLIT-shift. If a cell has primary label $c t _ { 1 }$ and secondary label $c t _ { 2 } ,$ but its transcriptomic neighborhood is primarily composed of $\cdot _ { c t _ { 2 } }$ cells, we assume a potential label swap and perform purification using $c t _ { 2 }$ as the primary identity, namely

$$
\mathbf{x}_{\mathrm{SPLIT - shift}} = \frac{w_{2}\mathbf{ref}_{2}}{w_{1}\mathbf{ref}_{1} + w_{2}\mathbf{ref}_{2}} \odot \mathbf{x}_{\mathrm{observed}}
$$

To support SPLIT-shift decisions, we also constructed a transcriptomic neighborhood for each cell, defined by a kNN graph (k = 10) based on Euclidean distance in PCA space.

**Which cells to SPLIT.** We offer several modes to decide which cells should be purified:

• Default: purifies all cells having secondary cell type by applying doublet-SPLIT to singlets and doublets\_certain, and full-SPLIT to doublets\_uncertain.

balance\_score\_based: singlets and doublets\_certain undergo doublet-SPLIT only if they show evidence of contamination, specifically, if they are surrounded by cells of their assigned secondary type. Doublets\_uncertain still receive full-SPLIT; all others remain unchanged. To support this decision-making, we introduce a spatial neighborhood-based metric, neighborhood\_weight\_second\_type (referred to as proportion of secondary cell type in cell’s neighborhood in Fig. 3), which represents the average proportion of a cell’s secondary type found within its local spatial neighborhood. In this study, we defined each cell’s spatial neighborhood using a kNN approach with (k = 20) based on Euclidean distance in physical space. To ensure locality, we removed all edges longer than 15 µm.

**Alternative count correction.** Reso $\mathbb { W } ^ { 1 4 }$ is a probabilistic model that refines spatial transcriptomic data by resolving cell-type mixtures using variational inference. In this study, we applied ResolVI using default parameters, with models trained either in an unsupervised manner or supervised using Level 2.1 cell-type labels, with T cell subtypes and malignant cell subtypes each grouped into one category. We treated sample information as a batch covariate, as recommended through personal communication with the authors ([https://github.com/bdsc-tds/xenium\_analysis\_pipeline/issues/83](https://github.com/bdsc-tds/xenium_analysis_pipeline/issues/83)). Because ResolVI requires input expression values to be integers, ProSeg expression matrices were rounded to the nearest integer.

Ovrlpy<sup>15</sup> combines a vertical subslicing strategy with an unsupervised, segmentation-free analysis of spatial transcriptomics data to identify and correct for potential spatial doublets. In this study, we applied ovrlpy with default parameters, with a threshold of either 0.5 or 0.7 applied to the pixel signal integrity map, as recommended in the original preprint and through personal communication with the authors ([https://github.com/HiDiHlabs/ovrl.py/issues/40](https://github.com/HiDiHlabs/ovrl.py/issues/40)),respectively.

## Comparing segmentations and count correction methods

Computational procedures and metrics for assessing cell type separation, batch effect, data quality and potential spatial signal contamination. Analyses focused on quantifying specificity (that is, potential contamination between neighboring cell types) and sensitivity (that is, data preservation, similarity to chromium profiles) were adapted from Mitchel et al.<sup>16</sup>. These were applied to each sample, before and after count correction.

## Assessment of cell-type separation and batch effect strength

Biological conservation of cell types and batch effect strength were assessed using metrics proposed by Luecken et al.<sup>26</sup>, as implemented in the scib-metrics package ([https://github.com/YosefLab/scib-metrics](https://github.com/YosefLab/scib-metrics))and Calinski–Harabasz, Davies–Bouldin scores from scikit-learn<sup>35</sup>. Higher scores indicate improved biological conservation or batch integration; Extended Data Fig. 2 uses color coding to facilitate interpretation and comparison across methods. Malignant cells were excluded before computing these metrics because they are often sample specific. Datasets were downsampled to a maximum of 100,000 cells to speed up calculations.

## Assessment of specificity and potential contamination

To evaluate potential transcript spillover or misassignment between spatially adjacent cells of different types, we reimplemented a recently proposed approach<sup>16</sup>. For each pair of distinct cell types, denoted as the target cell type i and the potential contaminating cell type j, cells annotated as type i were assigned a binary label: 1 for those spatially adjacent (based on centroid distance ≤15 µm) to at least one cell of type j, and 0 for those not adjacent to any cell of type j. We then trained a logistic regression model to predict, based on the gene expression profile of a cell of type i, whether it is adjacent to a cell of type j.

For each sample after QC filtering, input features were z-scored log-normalized expression levels of all genes for cells of type i. We used the implementation from scikit-learn<sup>35</sup> with default parameters, except for max\_iter, which was increased to 500 and class\_weight set to ‘balanced’ to account for possible imbalance of target labels.

Genes were ranked by the magnitude of their coefficients to assess their potential association with signal contamination from cell type j within cell type i. To evaluate whether these ranked gene lists were enriched for markers of cell type j, we counted the number of markers present in the top 20 ranks. Cell type markers were defined independently for each sample, as the top 20 genes identified via Wilcoxon rank-sum test statistics, comparing with all other cells.

This analysis was run across all segmentations of each Xenium sample, both before and after applying count correction. We used RCTD cell-type annotation Level 2.1, grouping T cell subtypes into one class and tumor subtypes into one class. Cell types with more than

50,000 cells were downsampled to a maximum of 25,000 cells from each class. For a given sample, cell types were excluded from analysis if fewer than 100 cells were available in both target classes (proximal versus distal to cell type j).

In addition, we ran Wilcoxon differential expression tests between classes, on all samples except those with fewer than 30 cells available in both target classes. For T cell contamination by malignant cells, we ran Prerank gene set enrichment analysis (GSEA) using genes ranked by log-fold changes and custom gene sets (Supplementary Tables 3 and 4).

## Assessment of sensitivity and data quality

After applying QC filters (see ‘Xenium’ in ‘Data preprocessing and QC’ section in Methods) to raw or corrected count matrices, standard QC metrics were computed per cell, including the total number of UMIs or reads detected, and the number of genes expressed (defined as genes with >0 counts). Mean and median values for the number of genes expressed per cell, as well as the mean UMI count per cell, were calculated across all cells.

To assess the biological fidelity of the expression profiles, we compared them with reference chromium data. Pseudo-bulk expression profiles were generated for each identified cell type in our dataset by summing gene expression across all cells assigned to that type. We then calculated the cosine similarity between log-normalized pseudo-bulk profiles and corresponding cell type profiles derived from Chromium scRNA-seq. The similarity calculation was performed using all shared genes.

**Analysis coordination.** Given the raw Xenium data and the curated snRNA-seq reference, we implemented a reproducible Snakemake<sup>36</sup> pipeline to coordinate the above sophisticated analysis on a high-performance cluster. The number of threads and the amount of memory for each task were allocated dynamically, with a limit of 48 threads and 1 TB memory, and the run time was limited to 3 days (72 h). Tasks that failed due to out-of-memory errors were excluded from the results.

## Statistics and reproducibility

All correlations were quantified using Spearman’s rank correlation coefficient (R). Statistical significance was assessed using a two-sided t-test of the null hypothesis R = 0.

Statistical significance of cosine similarity metric was assessed using a one-sided permutation test (n = 1,000).

The micrographs shown in Fig. 3f,g are illustrative. Confounding of primary and contaminating cell-type assignments by RCTD, occurring when contaminating signal dominates the true signal, was observed consistently within each slide and across all five slides with successful IHC staining.

## Reporting summary

Further information on research design is available in the Nature Portfolio Reporting Summary linked to this article.

## Data availability

Xenium data produced as part of this study have been deposited in NCBI’s Gene Expression Omnibus (GEO) and are accessible through GEO series accession number [GSE311609](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311609). Raw data of our matched lung and breast cancer snRNA-seq references are publicly available via cellxgene at [https://cellxgene.cziscience.com/collections/bd552f76-1f1b-43a3-b9ee-0aace57e90d6](https://cellxgene.cziscience.com/collections/bd552f76-1f1b-43a3-b9ee-0aace57e90d6). The external lung scRNA-seq reference is available via cellxgene at [https://cellxgene.cziscience.com/collections/edb893ee-4066-4128-9aec-5eb2b03f8287](https://cellxgene.cziscience.com/collections/edb893ee-4066-4128-9aec-5eb2b03f8287). We used the extended atlas, containing data from 318 patients, which has over 1 million cells<sup>37</sup>. The external breast scRNA-seq reference described by Wu et al.<sup>38</sup> is available at [https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078).

## Code availability

Details on reproducing our analysis and analyzing other datasets are available via GitHub at [https://github.com/bdsc-tds/xenium\_analy-sis\_pipeline](https://github.com/bdsc-tds/xenium_analysis_pipeline). SPLIT is available as an R package, via GitHub at [https://github.com/bdsc-tds/SPLIT](https://github.com/bdsc-tds/SPLIT). Code to reproduce the analysis and figures is available via GitHub at [https://github.com/bdsc-tds/Bilous2026](https://github.com/bdsc-tds/Bilous2026).

## References

33. Hao, Y. et al. Dictionary learning for integrative, multimodal and scalable single-cell analysis. Nat. Biotechnol. 42, 293–304 (2024).

34. Wolf, F. A., Angerer, P. & Theis, F. J. SCANPY: large-scale single-cell gene expression data analysis. Genome Biol. 19, 15 (2018).

35. Pedregosa, F. et al. Scikit-learn: machine learning in Python. J. Mach. Learn. Res. 12, 2825–2830 (2011).

36. Mölder, F. et al. Sustainable data analysis with Snakemake. Preprint at F1000Research [https://doi.org/10.12688/f1000research.29032.2](https://doi.org/10.12688/f1000research.29032.2) (2021).

37. Salcher, S. et al. High-resolution single-cell atlas reveals diversity and plasticity of tissue-resident neutrophils in non-small cell lung cancer. Cancer Cell 40, 1503–1520 (2022).

38. Wu, S. Z. et al. A single-cell and spatially resolved atlas of human breast cancers. Nat. Genet. 53, 1334–1347 (2021).

## Acknowledgements

While independently developing SPLIT, we discovered that the RCTD source code included a deprecated internal function that closely resembled the core concept of doublet-based decomposition. This insight served as inspiration for building a more comprehensive and scalable framework, specifically designed for large-scale, sparse single-cell spatial transcriptomics data. We thank the authors of the RCTD package—particularly D. Cable and R. Irizarry—for their valuable contributions to the field and for providing a robust statistical foundation that informed the development of SPLIT. This work was partially supported by an SNF project (grant number #10004717) to R.G., a research award from the imCORE Network working group for early career investigators (imFLAME) to K.H., with funding provided by F. Hoffmann-La Roche, and a sponsored research agreement with 10x Genomics to Y.D. and R.G.

## Author contributions

M.B., D.B., J.B. and S.K. contributed equally. M.B., R.G. and K.H. conceptualized the study. M.B., D.B. and J.B. developed the Xenium analysis pipeline, analyzed Xenium data and generated the figures. S.K. designed and implemented the Xenium analysis pipeline, troubleshot alternative segmentation methods and handled data operations. D.B. analyzed Chromium data. D.B. and S.K. analyzed IHC data. M.B. identified transcript contamination and developed and implemented SPLIT. J.B. and S.K. conducted alternative segmentations. J.B. performed evaluation of segmentation and count-correction methods. Y.D. contributed to Xenium data analysis. S.A. and M.A.G. performed Xenium spatial transcriptomics and hematoxylin and eosin staining. S.T. and C.V. optimized the multiplexed IHC panel, performed IHC experiments and contributed to data

interpretation. R.G., K.H. and S.P. provided resources. R.G. wrote the original draft with contributions from M.B., D.B. and J.B. and input from all authors. M.B. handled submission and revisions with contributions from D.B. and J.B. The study was jointly supervised by R.G. and K.H.

## Competing interests

R.G. has received consulting income (payments made to the Lausanne University Hospital) from Takeda, Arcellx, Sanofi and Owkin and declares ownership in Ozette Technologies. K.H. and R.G. have received research funding from Owkin and 10x Genomics. K.H received research funding from Bristol Myers Squibb, ROCHE/ Genentech, Merck Sharp & Dohme, Tolremo AG and Boehringer Ingelheim. S.P. has received educational grants, provided consultation, served on advisory boards and/or delivered lectures for which honoraria were paid to her institution from AbbVie, Amgen, Arcus, AstraZeneca, Bayer, BeiGene, BioNTech, BerGenBio, Bicycle Therapeutics, Bicara, BioInvent, Blueprint Medicines, Boehringer Ingelheim, Bristol Myers Squibb, Clovis, Daiichi Sankyo, Debiopharm, Eli Lilly, F-Star, Foundation Medicine, Genmab, Genzyme, Gilead, GSK, Hutchmed, Illumina, Incyte, Ipsen, iTeos, Janssen, Merck Sharp & Dohme, Merck Serono, Novartis, Nuvalent, Nykode Therapeutics, Novocure, PharmaMar, Promontory Therapeutics, Pfizer, Regeneron, Roche/Genentech, Sanofi, Takeda and Zymeworks. She has also participated in company-organized public events for AstraZeneca, Boehringer Ingelheim, Bristol Myers Squibb, Eli Lilly, Foundation Medicine, GSK, Illumina, Ipsen, Merck Sharp & Dohme, Novartis, Pfizer, Roche/Genentech, Sanofi and Takeda. She has received research support as principal investigator for institutionally sponsored clinical trials from Amgen, Arcus, AstraZeneca, BeiGene, Boehringer Ingelheim, Bristol Myers Squibb, Eli Lilly, GSK, iTeos, Merck Sharp & Dohme, Mirati, PharmaMar, Pfizer, Promontory Therapeutics and Roche/Genentech. The other authors declare no competing interests.

## Additional information

**Extended data** is available for this paper at [https://doi.org/10.1038/s41592-026-03089-8](https://doi.org/10.1038/s41592-026-03089-8).

**Supplementary information** The online version contains supplementary material available at [https://doi.org/10.1038/s41592-026-03089-8](https://doi.org/10.1038/s41592-026-03089-8).

**Correspondence and requests for materials** should be addressed to Krisztian Homicsko or Raphael Gottardo.

**Peer review information** Nature Methods thanks the anonymous reviewers for their contribution to the peer review of this work. Peer reviewer reports are available. Primary Handling Editors: Lei Tang and Madhura Mukhopadhyay, in collaboration with the Nature Methods team.

**Reprints and permissions information** is available at [www.nature.com/reprints](http://www.nature.com/reprints).

![](images/page_15_chart_0.jpg)

d

![](images/page_15_image_4.jpg)

where tumor cells were not detected. c, Confusion matrix comparing cell-type annotations from external (rows) and matched (columns) reference data. d, UMAPs of all cells grouped by panel, colored by RCTD-assigned cell types using external Chromium data.

**Extended Data Fig. 1 | Annotation of Xenium data using external references.** a, Cell-type composition for all Xenium samples using external references, grouped by donor and colored by cell type. The side color bar indicates the panel. b, Adjusted Rand Index (ARI) comparing RCTD annotations from matched vs. external references. Color indicates the panel; \* denotes samples

a

<table><tr><td colspan=4>TechnologyPanelSegmentationGenes</td></tr><tr><td>Xenium</td><td>Lung</td><td>5μm</td><td>All</td></tr><tr><td>Xenium</td><td>Custom IO</td><td>5μm</td><td>All</td></tr><tr><td>Xenium</td><td>Breast</td><td>5μm</td><td>All</td></tr><tr><td>Xenium</td><td>5K</td><td>MM</td><td>All</td></tr><tr><td>Xenium</td><td>5K</td><td>5μm</td><td>All</td></tr><tr><td>Chromium</td><td>Full (Lung)</td><td>UMI</td><td>HVG</td></tr><tr><td>Chromium</td><td>Full (Breast)</td><td>UMI</td><td>HVG</td></tr></table>

Biological Conservation and Batch Integration Scores

<table><tr><td colspan=7>Biological Conservation</td></tr><tr><td>2473.61</td><td>5.22</td><td>0.28</td><td>0.46</td><td>0.34</td><td>0.49</td><td>0.51</td></tr><tr><td>1895.17</td><td>5.72</td><td>0.17</td><td>0.38</td><td>0.2</td><td>0.37</td><td>0.51</td></tr><tr><td>1468.36</td><td>7.12</td><td>0.13</td><td>0.36</td><td>0.22</td><td>0.4</td><td>0.5</td></tr><tr><td>1605.99</td><td>7.07</td><td>0.13</td><td>0.35</td><td>0.27</td><td>0.37</td><td>0.48</td></tr><tr><td>1506.55</td><td>7.25</td><td>0.13</td><td>0.34</td><td>0.4</td><td>0.39</td><td>0.48</td></tr><tr><td>1656.91</td><td>2.79</td><td>0.36</td><td>0.57</td><td>0.47</td><td>0.65</td><td>0.54</td></tr><tr><td>1817.22</td><td>2.42</td><td>0.42</td><td>0.61</td><td>0.56</td><td>0.67</td><td>0.55</td></tr></table>

<table><tr><td colspan=2>Batch Integration</td><td></td></tr><tr><td>0.14</td><td>0.94</td><td rowspan=7>Raw</td></tr><tr><td>0.06</td><td>0.96</td></tr><tr><td>0.15</td><td>0.94</td></tr><tr><td>0.29</td><td>0.92</td></tr><tr><td>0.25</td><td>0.92</td></tr><tr><td>0.05</td><td>0.93</td></tr><tr><td>0.05</td><td>0.91</td></tr></table>

b

<table><tr><td>Xenium</td><td>Lung</td><td>5μm</td><td>194</td><td>2082.56</td><td>4.88</td><td>0.25</td><td>0.44</td><td>0.31</td><td>0.45</td><td>0.51</td><td></td><td>0.23</td><td rowspan=2 colspan=4>0.960.96</td><td rowspan=6>Shared</td></tr><tr><td>Xenium</td><td>Lung</td><td>0μm</td><td>194</td><td>2694.07</td><td>4.64</td><td>0.34</td><td>0.54</td><td>0.42</td><td>0.6</td><td>0.52</td><td></td><td>0.27</td><td></td></tr><tr><td>Xenium</td><td>5K</td><td>MM</td><td>194</td><td>1960.84</td><td>5.49</td><td>0.21</td><td>0.44</td><td>0.49</td><td>0.52</td><td>0.5</td><td></td><td>0.22</td><td colspan=2></td><td colspan=3>0.96</td></tr><tr><td>Xenium</td><td>5K</td><td>5μm</td><td>194</td><td>1671.48</td><td>5.71</td><td>0.2</td><td>0.41</td><td>0.46</td><td>0.48</td><td>0.5</td><td></td><td>0.22</td><td colspan=3>0.96</td><td rowspan=2 colspan=2>0.96</td></tr><tr><td>Xenium</td><td>5K</td><td>0μm</td><td>194</td><td rowspan=2>1333.711357.59</td><td>5.92</td><td>0.32</td><td>0.53</td><td>0.52</td><td>0.61</td><td>0.51</td><td></td><td>0.21</td><td></td><td></td><td></td></tr><tr><td>Chromium</td><td>Full (Lung)</td><td>UMI</td><td>194</td><td>3.09</td><td>0.57</td><td>0.64</td><td colspan=2>0.62       0.71</td><td>0.56</td><td colspan=2>0.08</td><td colspan=4>0.89</td></tr></table>

C

<table><tr><td>Chromium</td><td>Lung</td><td>UMI</td><td>289</td><td>1486.84</td><td>2.93</td><td>0.55</td><td>0.63</td><td>0.62       0.71</td><td>0.56</td><td>0.08</td><td>0.91</td><td rowspan=4>Chromium</td></tr><tr><td>Chromium</td><td>Custom IO</td><td>UMI</td><td>340</td><td>1793.33</td><td>3.12</td><td>0.51</td><td>0.61</td><td>0.58       0.66</td><td>0.55</td><td>0.06</td><td>0.92</td></tr><tr><td>Chromium</td><td>5K</td><td>UMI</td><td>5K</td><td>2433.18</td><td>2.36</td><td>0.55</td><td>0.67</td><td>0.65       0.72</td><td>0.56</td><td>0.06</td><td>0.93</td></tr><tr><td>Chromium</td><td>Breast</td><td>UMI</td><td>280</td><td>1444.98</td><td>3.68</td><td>0.4</td><td>0.58</td><td>0.57       0.67</td><td>0.54</td><td>0.09</td><td>0.92</td></tr></table>

d

| Xenium | Lung | 0μm | 289 |
| --- | --- | --- | --- |
| Xenium | Custom IO | 0μm | 340 |
| Xenium | Breast | 0μm | 280 |
| Xenium | 5K | 0μm | 5K |

| 2936.36 | 4.45 | 0.41 | 0.55 | 0.41 | 0.6 | 0.52 |
| --- | --- | --- | --- | --- | --- | --- |
| 1854.95 | 6.68 | 0.24 | 0.42 | 0.3 | 0.45 | 0.51 |
| 1787.16 | 7.11 | 0.15 | 0.43 | 0.39 | 0.49 | 0.5 |
| 1276.32 | 8.17 | 0.14 | 0.31 | 0.31 | 0.33 | 0.48 |

<table><tr><td>0.16</td><td>0.94</td><td rowspan=4>Nucleus</td></tr><tr><td>0.13</td><td>0.97</td></tr><tr><td>0.21</td><td>0.94</td></tr><tr><td>0.35</td><td>0.94</td></tr></table>

used. Corresponding UMAPs are shown in Fig. 2a. c, Chromium data restricted to the genes present in the Xenium panel. Corresponding UMAPs are shown in Extended Data Fig. 3h. d, Xenium data processed using nuclear segmentation. Color represents the goodness score, with darker shades indicating higher (that is, better) values; color gradient is scaled per column.

**Extended Data Fig. 2 | Biological conservation and batch integration scores. a**, Default data, including all Xenium datasets processed with default segmentations and Chromium datasets processed with the standard pipeline. Corresponding UMAPs are shown in Fig. 1d. b, NSCLC datasets restricted to the 194 genes shared between 5 K and Lung panels. For Xenium data, samples from six shared donors are included; for Chromium, all NSCLC samples are

| Chromium Breast panel | Chromium Lung panel | Chromium Custom IO panel |
| --- | --- | --- |

Consistency of Cell Type Composition Between Lung and 5k Panels

a

![](images/page_17_chart_5.jpg)

![](images/page_17_chart_6.jpg)

![](images/page_17_chart_7.jpg)

C

b

Correlation of Common Genes Between 5K and Custom IO Panels

![](images/page_17_chart_11.jpg)

![](images/page_17_chart_12.jpg)

![](images/page_17_chart_13.jpg)

Correlation of Common Genes Between Lung and Custom IO Panels

![](images/page_17_chart_15.jpg)

![](images/page_17_chart_16.jpg)

![](images/page_17_chart_17.jpg)

![](images/page_17_chart_18.jpg)

![](images/page_17_chart_19.jpg)

![](images/page_17_chart_20.jpg)

Consistency of Cell Type Composition Between Custom IO and Lung Panels

d

e

![](images/page_17_chart_24.jpg)

![](images/page_17_chart_25.jpg)

f

![](images/page_17_chart_27.jpg)

g

![](images/page_17_chart_29.jpg)

h

![](images/page_17_chart_31.jpg)

Extended Data Fig. 3 | See next page for caption.

**Extended Data Fig. 3 | Cross-panel consistency across xenium and chromium.** a, Spearman correlation of mean gene counts across technical replicates in targeted panels. Each dot represents a gene. **b–c**, Correlation of gene expression between Custom IO and (b) Prime 5k and (c) Lung panels in matched samples. **d–** g, Scatterplots of RCTD-inferred cell-type compositions across matched samples profiled with different panels: (d) Custom IO vs. Prime 5k (with multimodal segmentation); (e) Custom IO vs. Lung panel; (f) Lung vs. Prime 5k (without

multimodal segmentation); (g) Custom IO vs. Prime 5k (without multimodal segmentation). h, UMAPs of matched Chromium data using only genes in the corresponding targeted panels. R, Spearman correlation coefficient; p-values were computed using a two-sided t test and were not adjusted for multiple comparisons, given the small number (up to n = 6) of independent donorlevel tests. The dashed line indicates the identity (y = x). A solid line indicating generalized linear model (GLM) fit is shown for visualization only.

a

b

![](images/page_19_chart_4.jpg)

**Extended Data Fig. 4 | Cell-type profile similarity across panels and assays.** Scatterplots compare the average expression of 194 shared genes between Chromium, Xenium Lung, and Xenium 5k per cell type for two donors—L1 (a) and

Gene Mean (5k)

L3 (b)—profiled with all three technologies. Solid lines indicate trendlines (GLM); dashed lines denote identity (y = x). R denotes Spearman correlation. p-values were computed using a two-sided t test.

a

![](images/page_20_chart_3.jpg)

b

![](images/page_20_chart_5.jpg)

![](images/page_20_chart_6.jpg)

![](images/page_20_chart_7.jpg)

**Extended Data Fig. 5 | Cell-type spillover index across panels and distribution of contamination level in doublets and singlets. a**, Each dot represents the average Cosine similarity between a cell’s secondary cell-type weight (w<sub>2</sub>) and the proportion of that same cell type in its spatial neighborhood, computed for a given cell-type pair across all Xenium samples profiled with the Breast, Custom IO and 5 K panels. Dot size indicates the number of samples in which the cosine similarity was statistically significant, and color denotes the average value. The

adjacent bar plot summarizes these values per secondary (that is, contaminating) cell type, representing the overall cell-type spillover index. b, Cosine similarity between cell’s secondary cell-type weight (w<sub>2</sub>) and the proportion of the secondary cell type in each cell’s neighborhood, computed for all pairs of primary and secondary cell types across replicates. Only statistically significant values are shown (p-value < 0.01, one-sided permutation test, n = 1000).

Spillover index (mean cosine similarity) per sample

![](images/page_21_chart_3.jpg)

![](images/page_21_chart_4.jpg)

![](images/page_21_chart_5.jpg)

![](images/page_21_chart_6.jpg)

Extended Data Fig. 6 | Cell-type spillover index per sample. The spillover index is defined as the mean cosine similarity between each cell’s secondary cell-type weight (w<sub>2</sub>) and the proportion of that same cell type in its spatial neighborhood, averaged across all primary cell types. When averaging, non-significant observations (p-value >= 0.01, one-sided permutation test, n = 1000) are set to zero.

Sample

a

![](images/page_22_image_3.jpg)

b

![](images/page_22_image_5.jpg)

![](images/page_22_image_6.jpg)

C

Extended Data Fig. 7 | SPLIT. a-b, Integrated UMAPs of SPLIT-corrected cells using matched (a) and external (b) scRNA-seq data as reference, grouped by panel. c, Schematic of the SPLIT-shift procedure. SPLIT decomposes mixed transcriptomic profiles into purified primary and secondary components using reference profiles and assigned weights. By default, the primary profile is

retained for downstream analysis. In SPLIT-shift, if there is evidence of a primary– secondary label swap—assessed based on the transcriptomic neighborhood being composed predominantly of the secondary cell type—the secondary profile is retained instead.

![](images/page_23_image_2.jpg)

Extended Data Fig. 8 | See next page for caption.

**Extended Data Fig. 8 | Doublets and specific phenotypes. a**, IHC and morphology image highlighting cells identified as malignant (primary) with cycling lymphocytes (secondary). Cells are indicated by white arrows; contour color reflects primary RCTD annotation. Dots represent cell type–specific transcripts (tumor: brown; cycling lymphocytes: cyan). **b–e**, UMAPs of the same Xenium sample: (b) computed on raw data; (c) subset to doublets; (d) computed on data purified using the default SPLIT; (e) computed on data purified with the neighborhood-aware SPLIT. All maps are colored by the primary cell type (first row), secondary cell type (second row), cell class (third row), local abundance of the secondary cell type (fourth row), proliferation signature (fifth row), and purification status (sixth row).

![](images/page_25_image_0.jpg)

a

![](images/page_25_image_4.jpg)

b

C

![](images/page_25_chart_7.jpg)

![](images/page_25_chart_8.jpg)

![](images/page_25_chart_9.jpg)

f

![](images/page_25_chart_11.jpg)

g

![](images/page_25_chart_13.jpg)

h

**Extended Data Fig. 9 | SPLIT improvements and comparison of segmentation approaches for Breast panel. a**, UMAPs of Xenium cell-level data obtained before (raw) and after count correction for Breast panel and default (5 μm) or ProSeg segmentation. Colored by cell-type annotation. **b-g**, Show metrics obtained before (raw) and after count correction for different segmentations and count correction methods for Breast panel. b, Biological conservation and c, batch correction metrics from SCIB (higher is better). d, Number of cells. e, Median number of genes. f, Strength of T cell contamination by malignant cells. Assessed by the number of malignant marker genes (with N = 20 markers) found in the top 20 ranks of sorted logistic regression coefficients. g, Cosine similarity of Xenium with Chromium snRNA-seq T cell pseudo-bulk profiles. h, Dot plots showing Normalized Enrichment Scores (NES) and -log10 FDR for Prerank GSEA ran using differential expression log-fold changes for T cells close vs distant from malignant cells. Rows are individual samples. Top: Breast panel with 5 μm segmentation; Bottom: Breast panel with ProSeg segmentation. All box plots show the median and interquartile range (IQR), with whiskers extending to the nearest value outside 1.5× IQR; n = 19 samples (17 biological and 3 technical replicates).

![](images/page_26_chart_0.jpg)

![](images/page_26_chart_1.jpg)

![](images/page_26_chart_2.jpg)

![](images/page_26_chart_5.jpg)

![](images/page_26_chart_6.jpg)

![](images/page_26_image_7.jpg)

Extended Data Fig. 10 | Top predictive genes for T cell proximity to malignancy across segmentations. Top 20 gene importances for logistic regression models trained to predict T cells located near versus distant from malignant cells using the lung gene panel. Gene importances are ranked by their mean across samples

![](images/page_26_chart_9.jpg)

![](images/page_26_chart_10.jpg)

![](images/page_26_chart_11.jpg)

![](images/page_26_chart_12.jpg)

for each count correction method. a, Results using 5 µm segmentation. b, Results using ProSeg segmentation. Box plots show the median and interquartile range (IQR), with whiskers extending to the nearest value outside 1.5× IQR; n = 11 samples (10 biological and 2 technical replicates).

![](images/page_26_chart_14.jpg)

# natureportfolio

Corresponding author(s): Raphael Gottardo, Krisztian Homicsko

Last updated by author(s): Jan 29, 2026

## Reporting Summary

Nature Portfolio wishes to improve the reproducibility of the work that we publish. This form provides structure for consistency and transparency in reporting. For further information on Nature Portfolio policies, see our Editorial Policies and the Editorial Policy Checklist.

## Statistics

For all statistical analyses, confirm that the following items are present in the figure legend, table legend, main text, or Methods section.

n/a | Confirmed

The exact sample size (n) for each experimental group/condition, given as a discrete number and unit of measurement

A statement on whether measurements were taken from distinct samples or whether the same sample was measured repeatedly

The statistical test(s) used AND whether they are one- or two-sided Only common tests should be described solely by name; describe more complex techniques in the Methods section.

A description of all covariates tested

A description of any assumptions or corrections, such as tests of normality and adjustment for multiple comparisons

A full description of the statistical parameters including central tendency (e.g. means) or other basic estimates (e.g. regression coefficient) AND variation (e.g. standard deviation) or associated estimates of uncertainty (e.g. confidence intervals)

Frevahythesistestinstheteststistic (e.g. F,t, r) with confidence intervals,effect sizes, degrees of freedom and Pvalue noted

For Bayesian analysis, information on the choice of priors and Markov chain Monte Carlo settings

For hierarchical and complex designs, identification of the appropriate level for tests and full reporting of outcomes

Estimates of effect sizes (e.g. Cohen's d, Pearson's r), indicating how they were calculated

Our web collection on statistics for biologists contains articles on many of the points above.

## Software and code

Policy information about availability of computer code

Data collection

Xenium Ranger v 3.0.1

Data analysis

Details on reproducing our analysis and analyzing other datasets can be found on GitHub (https://github.com/bdsc-tds/xenium\_analysis\_pipeline). SPLIT is available as an R package and can be found on GitHub (https://github.com/bdsc-tds/SPLIT).Snakemake workflow and scripts to produce figures: https://github.com/bdsc-tds/Bilous2026

For manuscripts utilizing custom algorithms or software that are central to the research but not yet described in published literature, software must be made available to editors and reviewers. We strongly encourage code deposition in a community repository (e.g. GitHub). See the Nature Portfolio guidelines for submitting code & software for further information

## Data

Policy information about availability of data

All manuscripts must include a data availability statement. This statement should provide the following information, where applicable:

\- Accession codes, unique identifiers, or web links for publicly available datasets

\- A description of any restrictions on data availability

\- For clinical datasets or third party data, please ensure that the statement adheres to our policy

Xenium data produced as part of this study have been deposited in NCBI's Gene Expression Omnibus (GEO) and are accessible through GEO Series accession number GSE311609.

| Raw data of our matched lung and breast cancer snRNA-seq references are publicly available from cellxgene at https://cellxgene.cziscience.com/collections/ bd552f76-1f1b-43a3-b9ee-0aace57e90d6 |
| --- |
| The external lung scRNA-seq reference can be found here: https://cellxgene.cziscience.com/collections/edb893ee-4066-4128-9aec-5eb2b03f8287. We used the extended atlas, containing data from 318 patients, which accounts for over 1 million cells. |
| The external breast scRNA-seq reference, described by Wu et al, 2021, can be found here: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078. |

<table><tr><td colspan="2">Policy information about studies with human participants or human data. See also policy information about sex, gender (identity/presentation), and sexual orientation and race, ethnicity and racism</td></tr><tr><td>Reporting on sex and gender</td><td>NA (all data are fully identified)</td></tr><tr><td>Reporting on race, ethnicity, or other socially relevant groupings</td><td>NA (all data are fully identified)</td></tr><tr><td>Population characteristics</td><td>NA (all data are fully identified)</td></tr><tr><td>Recruitment</td><td>No recruitment. Samples come from an existing biobank</td></tr><tr><td>Ethics oversight</td><td>All patients provided informed consent for the use of the tumor samples in this study. The protocol used for sample collection was approved by the local ethics committee (CER-VD, BASEC ID 2016-02094).</td></tr></table>

## Research involving human participants, their data, or biological material

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Field-specific reporting

Please select the one below that is the best fit for your research. If you are not sure, read the appropriate sections before making your selection.

Life sciences

Behavioural & social sciences

Ecological, evolutionary & environmental sciences

For a reference copy of the document with all sections, see nature.com/documents/nr-reporting-summary-flat.pdf

## Life sciences study design

<table><tr><td colspan="2">All studies must disclose on these points even when the disclosure is negative.</td></tr><tr><td>Sample size</td><td>41 tissue sections from breast and lung tumors across 27 donors</td></tr><tr><td>Data exclusions</td><td>No data exclusion</td></tr><tr><td>Replication</td><td>For Xenium, technical replicates were derived from adjacent tissue sections. The data demonstrate strong reproducibility among technical replicates while revealing substantial variability between patients and between technologies—namely, Chromium and Xenium. See Figure 1D and Extended Data Figures 3-4</td></tr><tr><td>Randomization</td><td>Not applicable, the study does not test multiple experimental groups</td></tr><tr><td>Blinding</td><td>Not applicable, the study does not test multiple experimental groups</td></tr></table>

## Reporting for specific materials, systems and methods

We require information from authors about some types of materials, experimental systems and methods used in many studies. Here, indicate whether each material, system or method listed is relevant to your study. If you are not sure if a list item applies to your research, read the appropriate section before selecting a response.

| n/a | Involved in the study | n/a | Involved in the study |
| --- | --- | --- | --- |
|  | Antibodies X |  | ChlP-seq |
|  | Eukaryotic cell lines |  | Flow cytometry |
|  | Palaeontology and archaeology | X | MRI-based neuroimaging |
|  | Animals and other organisms |  |  |
| X | Clinical data |  |  |
|  | Dual use research of concern |  |  |
|  | Plants |  |  |
|  |  |  |  |

## Antibodies

| Antibodies used | Two post-Xenium slides—one per disease—containing a total of five tissue sections were immunohistochemically stained for DAPI (Spectral DAPI, AKOYA), CD8 (CelImarque, Clone SP16, 108R), and pan-cytokeratin (panCK, Dako, Clone AE1/AE3, ISO53) in autostainer (ventana Discovery Ultra, Roche) using Tyramide Signal Amplification system (OPAL, Akoya), allowing us to identify CD8* T cells and malignant cells. |
| --- | --- |
| Validation | All primary antibodies were commercially sourced and validated by the manufacturers for immunohistochemistry on FFPE human tissue; expected staining patterns were confirmed by concordance with known tissue morphology and cell-type localization. |

## Animals and other research organisms

<table><tr><td colspan="2">Policy information about studies involving animals; ARRIVE guidelines recommended for reporting animal research, and Sex and Gender in Research</td></tr><tr><td>Laboratory animals</td><td>Study did not involve laboratory animals.</td></tr><tr><td>Wild animals</td><td>Study did not involve wild animals.</td></tr><tr><td>Reporting on sex</td><td>Indicate if findings apply to only one sex; describe whether sex was considered in study design, methods used for assigning sex. Provide data disaggregated for sex where this information has been collected in the source data as appropriate; provide overall numbers in this Reporting Summary. Please state if this information has not been collected. Report sex-based analyses where performed, justify reasons for lack of sex-based analysis.</td></tr><tr><td>Field-collected samples</td><td>Study did not involve samples collected from the field.</td></tr><tr><td>Ethics oversight</td><td>Identify the organization(s) that approved or provided guidance on the study protocol, OR state that no ethical approval or guidance was required and explain why not.</td></tr></table>

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Plants

| Seed stocks | Study did not involve plants. |
| --- | --- |
| Novel plant genotypes | Describe the methods by which all novel plant genotypes were produced. This includes those generated by transgenic approaches, gene editing, chemical/radiation-based mutagenesis and hybridization. For transgenic lines, describe the transformation method, the number of independent lines analyzed and the generation upon which experiments were performed. For gene-edited lines, describe the editor used, the endogenous sequence targeted for editing, the targeting guide RNA sequence (if applicable) and how the editor |
| Authentication | was applied. Describe any authentication procedures for each seed stock used or novel genotype generated. Describe any experiments used to assess the effect of a mutation and, where applicable, how potential secondary effects (e.g. second site T-DNA insertions, mosiacism, off-target gene editing) were examined. |