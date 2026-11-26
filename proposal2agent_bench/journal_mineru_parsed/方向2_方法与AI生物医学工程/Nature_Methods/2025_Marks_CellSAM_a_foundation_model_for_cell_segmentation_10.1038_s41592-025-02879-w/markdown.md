# CellSAM: a foundation model for cell segmentation

Received: 7 March 2024

Accepted: 21 September 2025

Published online: 8 December 2025

Check for updates

**Markus Marks  1,2,6, Uriah Israel**<strong><sup>1,3,6</sup></strong>**, Rohit Dilip**<strong><sup>1</sup></strong>**, Qilin Li**<strong><sup>2</sup></strong>**, Changhua Yu**<strong><sup>3</sup></strong>, **Emily Laubscher  4, Ahamed Iqbal**<strong><sup>3</sup></strong>**, Elora Pradhan**<strong><sup>3</sup></strong>**, Ada Ates**<strong><sup>3</sup></strong>**, Martin Abt  3, Caitlin Brown**<strong><sup>3</sup></strong>**, Edward Pao**<strong><sup>3</sup></strong>**, Shenyi Li  3, Alexander Pearson-Goulart**<strong><sup>3</sup></strong>, **Pietro Perona**<strong><sup>1,2</sup></strong>**, Georgia Gkioxari**<strong><sup>1</sup></strong>**, Ross Barnowski  3, Yisong Yue  1** & **David Van Valen  3,5**

Cells are a fundamental unit of biological organization, and identifying them in imaging data—cell segmentation—is a critical task for various cellular imaging experiments. Although deep learning methods have led to substantial progress on this problem, most models are specialist models that work well for specific domains but cannot be applied across domains or scale well with large amounts of data. Here we present CellSAM, a universal model for cell segmentation that generalizes across diverse cellular imaging data. CellSAM builds on top of the Segment Anything Model (SAM) by developing a prompt engineering approach for mask generation. We train an object detector, CellFinder, to automatically detect cells and prompt SAM to generate segmentations. We show that this approach allows a single model to achieve human-level performance for segmenting images of mammalian cells, yeast and bacteria collected across various imaging modalities. We show that CellSAM has strong zero-shot performance and can be improved with a few examples via few-shot learning. Additionally, we demonstrate how CellSAM can be applied across diverse bioimage analysis workflows. A deployed version of CellSAM is available at [https://cellsam.deepcell.org/](https://cellsam.deepcell.org/).

Accurate cell segmentation is crucial for quantitative analysis and interpretation of various cellular imaging experiments. Modern spatial genomics assays can produce data on the location and abundance of 10<sup>2</sup> protein species and 10<sup>3</sup> RNA species simultaneously in living and fixed tissues<sup>1–5</sup>. Accurate cell segmentation allows this type of data to be converted into interpretable tissue maps of protein localization and transcript abundances; these maps provide important insights into the biology of healthy and diseased tissues. Similarly, live-cell imaging provides insight into dynamic phenomena in bacterial and mammalian cell biology. Studying live-cell imaging data has provided mechanistic insights into critical phenomena such as the mechanical behavior of the bacterial cell wall<sup>6,7</sup>, information transmission in cell signaling pathways<sup>8–13</sup>, heterogeneity in immune cell behavior during immunotherapy<sup>14</sup> and the morphodynamics of development<sup>15</sup>. Cell segmentation is also a key challenge for these experiments, as cells must be segmented and tracked to create temporally consistent records of cell behavior that can be queried at scale. These methods have seen use in several systems, including mammalian cells in cell culture<sup>13,16</sup> and tissues<sup>5</sup>, bacterial cells<sup>17–20</sup> and yeast<sup>21–23</sup>.

Considerable progress has been made in recent years on the problem of cell segmentation, driven primarily by advances in deep learning<sup>24</sup>. Progress in this space has occurred mainly in two distinct directions. The first direction seeks to find deep learning architectures that achieve state-of-the-art performance on cellular imaging tasks. These methods have historically focused on a particular imaging modality (for example, brightfield imaging) or target (for example, mammalian tissue) and have difficulty generalizing beyond their intended domain<sup>25–31</sup>. For example, Mesmer’s<sup>28</sup> representation for a cell (cell centroid and boundary) enables good performance in tissue images but would be a poor choice for elongated bacterial cells. Similar tradeoffs in representations exist for the current collection of Cellpose models, necessitating the creation of a model zoo<sup>26,32</sup>. The second direction is to work on improving labeling methodology. Cell segmentation is an application of the instance segmentation problem, which requires pixel-level labels for every object in an image. Creating these labels can be expensive (US\$0.01 per label, with hundreds to thousands of labels per image)<sup>28,33</sup>, which provides an incentive to reduce the marginal cost of labeling. A recent improvement to labeling methodology has been human-in-the-loop labeling, where labelers correct model errors rather than produce labels from scratch<sup>26,28,34</sup>. Further reductions in labeling costs can increase the amount of labeled imaging data by orders of magnitude.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Division of Computing and Mathematical Sciences, Caltech, Pasadena, CA, USA. <sup>2</sup>Division of Engineering and Applied Science, Caltech, Pasadena, CA, USA. <sup>3</sup>Division of Biology and Biological Engineering, Caltech, Pasadena, CA, USA. <sup>4</sup>Division of Chemistry and Chemical Engineering, Caltech, Pasadena, CA, USA. <sup>5</sup>Howard Hughes Medical Institute, Chevy Chase, MD, USA. <sup>6</sup>These authors contributed equally: Markus Marks, Uriah Israel. e-mail: [vanvalen@caltech.edu](mailto:vanvalen@caltech.edu)</span></small>

Recent work in machine learning on foundation models holds promise for providing a complete solution. Foundation models are large deep neural network models (typically transformers<sup>35</sup>) trained on large amounts of data in a self-supervised fashion with supervised fine-tuning on one or several tasks<sup>36</sup>. Foundation models include the GPT<sup>37,38</sup> family of models, which have proven transformative for natural language processing<sup>36</sup>. These types of attention-based models have recently been used for processing biological sequences<sup>39–43</sup>. These successes have inspired similar efforts in computer vision. The Vision Transformer (ViT)<sup>44</sup> was introduced in 2020 and has since been used as the basis architecture for a collection of vision foundation models<sup>45–49</sup>. A key feature of foundation models is the scaling of model performance with model size, dataset size and compute<sup>50</sup>; these scaling laws have been observed for both language and vision models<sup>51</sup>. These scaling laws offer a path toward generalist models for cellular image analysis by increasing dataset and model size in exchange for dealing with the increased compute cost of training foundation models. This is in contrast to previous efforts that have focused on model architecture design and representation engineering.

One recent foundation model well suited to cellular image analysis is the Segment Anything Model (SAM)<sup>52</sup>. This model uses a ViT to extract information-rich features from raw images. These features are then directed to a module that generates instance masks based on user-provided prompts, which can be either spatial (for example, an object centroid or bounding box) or semantic (for example, an object’s visual description). Notably, the promptable nature of SAM enabled scalable dataset construction, as preliminary versions of SAM allowed labelers to generate accurate instance masks with 1–2 clicks. The final version of SAM was trained on a dataset of 11 million images containing over 1 billion masks and demonstrated strong performance on various zero-shot evaluation tasks. Recent work has attempted to apply SAM to problems in biological and medical imaging, including medical image segmentation<sup>53–56</sup>, lesion detection in dermatological images<sup>57,58</sup>, nuclear segmentation in hematoxylin and eosin (H&E) images<sup>59,60</sup> and cellular image data for use in the Napari software package<sup>61</sup>.

Works such as MicroSAM<sup>61</sup> or MedSAM<sup>56</sup> use SAM’s original workflow to speed up annotation of cells and medical data, label a large dataset and then fine-tune the original SAM model. However, reliable automated segmentation is still missing in these works. Although promising, these studies reported challenges adapting SAM to these new use cases<sup>53,61</sup>. These challenges include reduced performance and uncertain boundaries when transitioning from natural to medical images. Cellular images contain additional complications: they can involve different imaging modalities (for example, phase microscopy versus fluorescence microscopy), thousands of objects in a field of view (FOV) (as opposed to dozens in a natural image) and uncertain and noisy boundaries (artifacts of projecting three-dimensional objects into a two-dimensional plane)<sup>61</sup>.

In addition to these challenges, SAM’s default strategy for automatic prompting does not allow for accurate inference on cellular images. SAM’s automated prompting uses a uniform grid of points to generate masks, an approach that is poorly suited to cellular images given the wide variation of cell densities. More precise prompting (for example, a bounding box or mask) requires prior knowledge of cell locations. Because cellular images often contain a large number of cells, it is impractical for users to provide prompts to SAM manually. This limitation makes it challenging for SAM to serve as a foundation model for cell segmentation because it still requires substantial human input for inference. A solution that enables the automatic generation of prompts would enable SAM-like models to serve as foundation models and knowledge engines, as they could accelerate the generation of labeled data, learn from them and make that knowledge accessible to life scientists via inference.

In this work, we developed CellSAM, a foundation model for cell segmentation (Fig. 1). CellSAM extends the SAM methodology to perform automated cellular instance segmentation. To achieve this, we first assembled a comprehensive dataset for cell segmentation spanning five broad data archetypes: tissue, cell culture, yeast, H&E and bacteria. Critically, we removed data leaks between training and testing data splits to ensure an accurate assessment of model performance. To automate inference with CellSAM, we developed CellFinder, a transformer-based object detector that uses the Anchor DETR framework<sup>62</sup>. CellSAM and CellFinder share SAM’s ViT backbone for feature extraction; these features are first used by CellFinder to generate bounding boxes around the cells to be used as prompts for SAM. The bounding boxes (prompts) and ViT features are fed into a decoder to generate instance segmentations of the cells in an image. We trained CellSAM on a large, diverse corpus of cellular imaging data, enabling it to achieve state-of-the-art performance across 10 datasets. We also evaluated CellSAM’s zero-shot performance using a held-out dataset, LIVECell<sup>63</sup>, demonstrating that it substantially outperforms existing methods for zero-shot segmentation. A deployed version of CellSAM is available at [https://cellsam.deepcell.org](https://cellsam.deepcell.org).

## Results

## Construction of a dataset for a generalist cell segmentation model

A major challenge with existing cellular segmentation methods is their inability to generalize across cellular targets, imaging modalities and cell morphologies. To address this, we curated a dataset from the literature containing two-dimensional images from a diverse range of targets (mammalian cells in tissues and adherent cell culture, yeast cells, bacterial cells and mammalian cell nuclei) and imaging modalities (fluorescence, brightfield, phase contrast and mass cytometry imaging).

Our final dataset consisted of TissueNet<sup>28</sup>, DeepBacs<sup>64</sup>, BriFiSeg<sup>65</sup>, Cellpose<sup>25,26</sup>, Omnipose<sup>66,67</sup>, YeastNet<sup>68</sup>, YeaZ<sup>69</sup>, the 2018 Kaggle Data Science Bowl (DSB) dataset<sup>70</sup>, a collection of H&E datasets<sup>71–77</sup> and an internally collected dataset of phase microscopy images across eight mammalian cell lines (Phase400). We group these datasets into six types for evaluation: Tissue, Cell Culture, H&E, Bacteria and Yeast. As the DSB<sup>70</sup> comprises cell nuclei that span several of these types, we evaluate it separately and refer to it as Nuclear, making a total of six categories for evaluation. Although our method focuses on whole-cell segmentation, we included DSB<sup>70</sup> because cell nuclei are often used as a surrogate when the information necessary for whole-cell segmentation (for example, cell membrane markers) is absent from an image. Figure 2a shows the number of annotations per evaluation type. Finally, we used a held-out dataset, LIVECell<sup>63</sup>, to evaluate CellSAM’s zero-shot performance. This dataset was curated to remove low-quality images and images that did not contain sufficient information about the boundaries of closely packed cells. A detailed description of data sources and preprocessing steps can be found in Appendix A. Our full, preprocessed dataset is publicly available at [https://cellsam.deepcell.org](https://cellsam.deepcell.org).

![](images/page_2_image_2.jpg)

Fig. 1 | CellSAM: a foundational model for cell segmentation. CellSAM combines SAM’s mask generation and labeling capabilities with an object detection model to achieve automated inference. Input images are divided into regularly sampled patches and passed through a transformer encoder (that is, a ViT) to generate information-rich image features. These image features are then sent to two downstream modules. The first module, CellFinder, decodes these features into bounding boxes using a transformer-based encoder–decoder pair. The second module combines these image features with prompts to generate masks using SAM’s mask decoder. CellSAM integrates these two modules using

the bounding boxes generated by CellFinder as prompts for SAM. CellSAM is trained in two stages, using the pretrained SAM model weights as a starting point. In the first stage, we train the ViT and the CellFinder model together on the object detection task. This yields an accurate CellFinder but results in a distribution shift between the ViT and SAM’s mask decoder. The second stage closes this gap by fixing the ViT and SAM mask decoder weights and fine-tuning the remainder of the SAM model (that is, the model neck) using ground truth bounding boxes and segmentation labels.

## CellSAM creates masks using box prompts generated from CellFinder

In early experiments, we found that providing ground truth bounding boxes as prompts to SAM (ground truth prompts represent an upper bound on performance) achieved substantially higher zero-shot performance than point prompting (Extended Data Fig. 1). This is in agreement with previous analyses of SAM applied to biological<sup>61</sup> and medical<sup>53</sup> images. Because the ground truth bounding box prompts yield accurate segmentation masks from SAM across various datasets, we sought to develop an object detector that could generate prompts for SAM in an automated fashion. Given that our zero-shot experiments demonstrated that ViT features can form robust internal representations of cellular images, we reasoned that we could build an object detector using the image features generated by SAM’s ViT. Previous work explored this space and demonstrated that ViT backbones can achieve state-of-the-art performance on natural images<sup>78,79</sup>. For our object detection module, we use the Anchor DETR<sup>62</sup> framework with the same ViT backbone as the SAM module; we call this object detection module CellFinder. Anchor DETR is well suited for object detection in cellular images because it formulates object detection as a set prediction task. This allows it to perform cell segmentation in images with densely packed objects, a common occurrence in cellular imaging data. Alternative bounding box detection methods (for example, the R-CNN family) rely on non-maximum suppression (NMS)<sup>80,81</sup>, leading to poor performance in this regime. Methods that frame cell segmentation as a dense, pixel-wise prediction task (for example, Mesmer<sup>28</sup>, Cellpose<sup>25</sup> and Hover-net<sup>30</sup>) assume that each pixel can be uniquely assigned to a single cell and cannot handle overlapping objects.

The ground truth prompting scheme by itself does not achieve real-world performance standards. Our analysis showed that SAM cannot accurately segment many cell types, likely due to the distribution of images seen during training. To adapt CellSAM from natural images to cellular images, we fine-tune the SAM model neck (the layers connecting SAM’s ViT to its decoder) while leaving other layers frozen to retain generalization ability. Training CellSAM in this manner achieved state-of-the-art accuracy when provided with ground truth bounding box prompts (Supplementary Fig. 1).

We train CellSAM in two stages; the full details can be found in the supplementary materials. In the first stage, we train CellFinder on the object detection task. We convert the ground truth cell masks into bounding boxes and train the ViT backbone and the CellFinder module. Once CellFinder is trained, we freeze the model weights of the ViT and fine-tune the SAM module as described above. This accounts for the distribution shifts in the ViT features that occur during the CellFinder training. Once training is complete, we use CellFinder to prompt SAM’s mask decoder. We refer to the collective method as CellSAM; Fig. 1 outlines an image’s full path through CellSAM during inference.

## Benchmarking CellSAM’s performance on numerous biological datasets

We benchmarked CellSAM’s performance using F1 error (1 − F1) as metric (Fig. 2b) against Cellpose, a widely used cell segmentation algorithm. Because our work includes both dataset and model development, we chose benchmarks that allow us to measure the contributions of data and model architecture to overall performance. Our benchmarks include comparisons to a pretrained generalist Cellpose model (cyto3), an internally trained generalist Cellpose model and a suite of internally trained specialist (that is, trained on a single dataset) Cellpose models. Internally trained models were trained on the CellSAM dataset or a suitable subset using previously published training recipes, whereas evaluations were performed on a held-out split of the same dataset. We further evaluated CellSAM’s performance on the evaluation split of the NeurIPS Cell Segmentation Challenge<sup>82</sup> (Fig. 2b). For this evaluation, we fine-tuned CellSAM with an additional hematology dataset, which was a substantial fraction of the NeurIPS challenge dataset. In almost every comparison, we found that CellSAM outperformed generalist Cellpose models (whether pretrained or internally trained) and was equivalent to specialist Cellpose models trained exclusively on individual datasets. We highlight features of our benchmarking analyses below.

a

![](images/page_3_chart_3.jpg)

![](images/page_3_chart_4.jpg)

![](images/page_3_chart_5.jpg)

d

![](images/page_3_image_7.jpg)

Fig. 2 | CellSAM is a strong generalist model for cell segmentation. a, For training and evaluating CellSAM, we curated a diverse cell segmentation dataset from the literature. The number of annotated cells is given for each data type. Nuclear refers to a heterogeneous dataset (DSB)<sup>70</sup> containing nuclear segmentation labels. b, Segmentation performance for CellSAM and Cellpose across different data types. We compared the segmentation error (1 − F1) for models that were trained as generalists (that is, the full dataset). Models were trained for a similar number of steps across all datasets. We observed that CellSAM-generalist had a lower error than Cellpose-generalist on all tested data categories. Furthermore, we validated this finding on a held-out competition dataset from the Weakly Supervised Cell Segmentation in Multi-modality

High-Resolution Microscopy Images (that is, the NeurIPS challenge)<sup>91</sup>. Error bars were computed by computing the segmentation error per image and then calculating the mean and s.e. The categories contained the following number of samples: Tissue = 330, Cell Culture = 144, H&E = 51, Bacteria = 260, Yeast = 32 and Nuclear = 56. c, Human versus human and CellSAM-generalist versus human (CellSAM/human) inter-rater performance comparison. A two-sided t-test confirms that no statistical difference exists between CellSAM and human performance. d, Qualitative results of CellSAM segmentations for different data and imaging modalities. Predicted segmentations are outlined in red. NS, not significant.

• **CellSAM is a strong generalist model**. Generalization across cell morphologies and imaging datasets has been a major challenge for deep-learning-based cell segmentation algorithms. To evaluate CellSAM’s generalization capabilities, we compared the performance of CellSAM and Cellpose models trained as specialists (that is, on a single dataset) to generalists (that is, on all datasets). Consistent with the literature, we observe that Cellpose’s performance degraded when trained as a generalist (Extended Data Fig. 3). By contrast, we found that the performance of CellSAM-generalist was equivalent to or better than CellSAM-specialist across all data categories and datasets (Extended Data Fig. 3). Moreover, CellSAM-generalist outperformed Cellpose-generalist in all data categories (Fig. 2b and Extended Data Figs. 2 and 3). This analysis highlights an essential feature of a foundational model: maintaining performance with increasing data diversity and scale.

**CellSAM achieves human-level accuracy for generalized cell segmentation**. We use the error (1 − F1) to assess the consistency of segmentation predictions and annotator masks across a series of images. We compared the annotations of three experts with each other (human versus human) and with CellSAM (human versus CellSAM). This comparison explores whether CellSAM’s performance is within the error margin created by annotator preferences (for example, the thickness of a cell boundary). We compared annotations across four data categories: mammalian cells in tissue, mammalian cells in cell culture, bacterial cells and yeast cells. A two-sided t-test revealed no significant differences between these two comparisons, indicating that CellSAM’s outputs are similar to expert human annotators (Fig. 2c). This is demonstrated by non-significant P values between CellSAM-annotator and inter-annotator agreements, specifically for Tissue: P = 0.18, Cell Culture: P = 0.49, Yeast: P = 0.11 and Bacteria: P = 0.90.

d

![](images/page_4_image_3.jpg)

![](images/page_4_image_4.jpg)

![](images/page_4_image_5.jpg)

Fig. 3 | CellSAM enables diverse bioimage analysis workflows. Because CellSAM-generalist functions across image modalities and cellular targets, it can be immediately applied across bioimaging analysis workflows without requiring task-specific adaptations. a, We schematically depict how CellSAM-generalist fits into the analysis pipeline for live-cell imaging and spatial transcriptomics, eliminating the need for different segmentation tools and expanding the scope of possible assays to which these tools can be applied. b, Segmentations from CellSAM are used to track cells<sup>87</sup> and quantify fluorescent live-cell reporter activity in cell culture. c, CellSAM segments cells in multiple frames from a video of budding yeast cells. These cells are tracked across frames using a tracking algorithm<sup>87</sup> that ensures consistent identities, enabling accurate lineage construction and cell division quantification. d, CellSAM is used to segment

**CellSAM enables fast and accurate labeling**. When provided with ground truth bounding boxes, CellSAM achieves high-quality cell masks without any fine-tuning on unseen datasets (Extended Data Fig. 1). Because drawing bounding boxes consumes considerably less time than drawing individual masks, this means that CellSAM can be used to generate highly accurate labels quickly, even for out-of-distribution data.

**CellSAM is a strong zero-shot and few-shot learner**. We used the LIVECell dataset to explore CellSAM’s performance in zero-shot and few-shot settings. We stratified CellSAM’s zero-shot by cell lines present in LIVECell (Extended Data Figs. 4b and 5). We found that although performance varied by cell line, we could recover adequate performance in the few-shot regime for a number of the cell lines (for example, A172). Extended Data Fig. 4 shows that CellSAM improves its performance with only 10 additional FOVs (10<sup>2</sup>−10<sup>3</sup> cells) for each cell line. We found that fine-tuning could not recover performance for cell lines with morphologies far from the training data distribution (for example, SH-SY5Y). This may reflect a limitation of bounding boxes as a prompting strategy for SAM models.

![](images/page_4_image_10.jpg)

![](images/page_4_image_11.jpg)

slices of a three-dimensional image, and these segmented slices are fed into u-Segment3D<sup>89</sup> to create a three-dimensional segmentation. e, Segmentations generated using CellSAM are integrated with Polaris<sup>85</sup>, a spatial transcriptomics analysis pipeline. Because of CellSAM’s generalist nature, we can apply this workflow across sample types (for example, tissue and cell culture) and imaging modalities (for example, seqFISH and MERFISH). Datasets of cultured macrophage cells (seqFISH) and mouse ileum tissue (MERFISH)<sup>86</sup> were used to generate the data in this example. MERFISH segmentations were generated with CellSAM with an image of a nuclear and membrane stain; seqFISH segmentations were generated with CellSAM with a maximum intensity projection image of all spots. 3D, three-dimensional.

## CellSAM enables diverse bioimage analysis workflows

Cell segmentation is a critical component of many spatial biology analysis pipelines; a single foundation model that generalizes across cell morphologies and imaging methods would fill a crucial gap in modern biological workflows by expanding the scope of the data that can be processed. In this section, we demonstrate how the same CellSAM-generalist model (not fine-tuned to any particular dataset) can be used across biological imaging pipelines by highlighting two use cases: spatial transcriptomics and live-cell imaging (Fig. 3).

Spatial transcriptomics methods measure single-cell gene expression while retaining the spatial organization of the sample. These experiments (for example, MERFISH<sup>83</sup> and seqFISH<sup>84</sup>) fluorescently label individual mRNA transcripts; the number of spots for a gene inside a cell corresponds to that gene’s expression level in that cell. These methods enable the investigation of spatial gene expression patterns from the subcellular to tissue scales but require accurate cell segmentation to yield meaningful insights. Here, we use CellSAM-generalist in combination with Polaris<sup>85</sup>, a deep-learning-enabled analysis pipeline for image-based spatial transcriptomics, to analyze gene expression at the single-cell level in MERFISH<sup>86</sup> and seqFISH<sup>84</sup> data (Fig. 3). With accurate segmentation, we can assign genes to specific cells (Fig. 3e). We note that CellSAM can perform segmentation on either images of nuclear and membrane stains or images derived from the spots themselves (for example, a maximum intensity projection of all spots). The ability of CellSAM to perform nuclear and whole-cell segmentation for challenging tissue images of dense cells with complex morphologies expands the scope of datasets to which Polaris can be applied.

The dynamics of cellular systems captured by live-cell imaging experiments elucidate various cellular processes such as cell division, morphological transitions and signal transduction<sup>34</sup>. The analysis of live-cell imaging data requires segmenting and tracking individual cells throughout whole movies. Here, we use CellSAM in combination with a cell tracking algorithm<sup>87</sup> (Fig. 3) in two settings. The first was a live-cell imaging experiment with HeLa cells transiently expressing an AMP kinase reporter<sup>88</sup> dosed with 20 mM 2-deoxy-d-glucose, a setup reflective of many experiments exploring cell signaling dynamics<sup>13</sup>. We imaged, segmented and tracked the cells over 60 frames or 120 minutes to quantify AMP kinase activity over time (Fig. 3b). The second setting was lineage tracking in budding yeast cells. We again used CellSAM and cell tracking to segment and track cells; we further used a division detection algorithm to count the cumulative number of divisions over time and trace individual cell lineages (Fig. 3c).

CellSAM can be used to segment three-dimensional images. We developed a workflow that generates three-dimensional segmentations by segmenting individual slices and aggregating them to three dimensions using the u-Segment3D<sup>89</sup> algorithm (Fig. 3d). We demonstrate on a thin slice of epidermal organoid<sup>89</sup> as well as EASI-FISH from the lateral hypothalamus<sup>90</sup>.

The generality of CellSAM ensures consistent performance; in our experiments, we did not encounter catastrophic failure modes. This is in contrast to specialist models, where failures from inference on out-of-distribution data are common. CellSAM thus enables the analysis of data modalities for which specialist models do not exist (including any modality without widespread data). Furthermore, we simplify the analysis pipeline by eliminating the need for a large collection of potentially fragile specialist models. We note that use cases are representative of the modularity of bio-image analysis pipelines; most pipelines can be broken up into a few key steps. As CellSAM demonstrates, as the algorithms that perform these steps generalize, so does the entire pipeline.

## Discussion

Cell segmentation is a critical task for cellular imaging experiments. Although deep learning methods have made substantial progress in recent years, there remains a need for methods that can generalize across diverse images and further reduce the marginal cost of image labeling. In this work, we sought to meet these needs by developing CellSAM, a foundation model for cell segmentation. Transformer-based methods for cell segmentation have shown promising performance<sup>91</sup>. CellSAM builds upon these works by integrating the mask generation capabilities of SAM with transformer-based object detection to empower both scalable image labeling and automated inference. We trained CellSAM on a diverse dataset, and our benchmarking demonstrated that CellSAM achieves human-level performance on generalized cell segmentation. Compared to previous methods, CellSAM preserves its performance when trained on increasingly diverse data, which is essential for a foundational model. We found that CellSAM could be used on novel cell types in a zero-shot setting and that retraining with few labels could yield a strong boost in performance if needed. Moreover, we demonstrated that the ability of CellSAM to generalize can be extended to entire image analysis pipelines, as illustrated by use cases in spatial transcriptomics and live-cell imaging. Given its utility in image labeling and high accuracy during inference, we think that CellSAM is a valuable contribution to the field, both as a tool for spatial biology and as a means to creating the data infrastructure required for cellular imaging’s AI-powered future. To facilitate the former, we deployed a user interface for CellSAM at [https://cellsam.deepcell.org/](https://cellsam.deepcell.org/) that allows for both automated and manual prompting. We also created a Napari plugin so that CellSAM can be easily integrated into existing workflows.

We note that for generalist models to achieve wide adoption, equivalent or superior performance compared to specialist models is necessary. CellSAM is, to our knowledge, the first generalist model where this has been demonstrated across a diverse array of imaging data. This marks a critical threshold, as it enables users to adopt a unified model without sacrificing task-specific performance.

The work described here is relevant beyond aiding life scientists with cell segmentation. First, foundation models are immensely useful for natural language and vision tasks and hold similar promise for the life sciences, provided they are suitably adapted to this new domain. We can see several uses for CellSAM that might be within reach of future work. Much like what has occurred with natural images, we foresee that the integration of natural language labels in addition to cell-level labels might lead to vision–language models capable of generating human-like descriptors of cellular images with entity-level resolution<sup>48</sup>. More powerful generalization capabilities may enable the standardization of cellular image analysis pipelines across all the life sciences. If the accuracy is sufficient, microbiologists and tissue biologists could use the same collection of foundation models for interpreting their imaging data even for challenging experiments<sup>92,93</sup>.

Although the work presented here highlights the potential that foundation models hold for cellular image analysis, much work remains to be done for this future to manifest. Extension of this methodology to three-dimensional imaging data is essential; recent work on memory-efficient attention kernels<sup>94</sup> will aid these efforts. Exploring how to enable foundation models to leverage the full information content of images (for example, multiple stains and temporal information for movies) is an essential avenue of future work. Although CellSAM generalizes well across many different cell types, performance guarantees can be made only for images similar to the training data. This was evidenced by our zero-shot evaluation on LIVECell. Although foundation models hold much promise, care must be taken with claims surrounding generalization. The most reliable way of obtaining generalization is in building the support of the training data distribution; the human-in-the-loop capabilities supported by SAM-like models can aid this effort. Generally, expanding the space of labeled data remains a priority; this includes images of perturbed cells and cells with more challenging morphologies (for example, neurons) where images contain many overlapping cells. Data generated by pooled optical screens<sup>95</sup> may synergize well with the data needs of foundation models. Compute-efficient fine-tuning strategies must be developed to enable flexible adaptation to new image domains. Lastly, prompt engineering is a critical area of future work, as it is essential to maximizing model performance. The work we present here can be thought of as prompt engineering, as we leverage CellFinder to produce bounding box prompts for SAM. As more challenging labeled datasets are incorporated, the nature of the ‘best’ prompts will likely evolve. Finding the best prompts for these new data is a task that will likely fall on both the computer vision and life science communities.

## Online content

Any methods, additional references, Nature Portfolio reporting summaries, source data, extended data, supplementary information, acknowledgements, peer review information; details of author contributions and competing interests; and statements of data and code availability are available at [https://doi.org/10.1038/s41592-025-02879-w](https://doi.org/10.1038/s41592-025-02879-w).

## References

1. Palla, G. et al. Spatial components of molecular tissue biology. Nat. Biotechnol. 40, 308–318 (2022).

2. Moffitt, J. R. et al. The emerging landscape of spatial profiling technologies. Nat. Rev. Genet. 23, 741–758 (2022).

3. Moses, L. & Pachter, L. Museum of spatial transcriptomics. Nat. Methods 19, 534–546 (2022).

4. Hickey, J. W. et al. Spatial mapping of protein composition and tissue organization: a primer for multiplexed antibody-based imaging. Nat. Methods 19, 284–295 (2022).

Mantri, M. et al. Spatiotemporal single-cell RNA sequencing of developing chicken hearts identifies interplay between cellulardifferentiation and morphogenesis. Nat. Commun. 12, 1771 (2021).

Wang, S., Furchtgott, L., Huang, K. C. & Shaevitz, J. W. Helical insertion of peptidoglycan produces chiral ordering of the bacterial cell wall. Proc. Natl Acad. Sci. USA 109, E595–E604 (2012).

7. Rojas, E. R. et al. Response of Escherichia coli growth rate to osmotic shock. Proc. Natl Acad. Sci. USA 115, 7866–7871 (2018).

8. Hansen, A. S. & O’Shea, E. K. Limits on information transduction through amplitude and frequency regulation of transcription factor activity. eLife 4, e06559 (2015).

9. Hansen, A. S. & O’Shea, E. K. Promoter decoding of transcription factor dynamics involves a trade-off between noise and control of gene expression. Mol. Syst. Biol. 9, 704 (2013).

10. Tay, S. et al. Single-cell NF-κB dynamics reveal digital activation and analogue information processing. Nature 466, 267–271 (2010).

11. Regot, S. et al. High-sensitivity measurements of multiple kinase activities in live single cells. Cell 157, 1724–1734 (2014).

12. Selimkhanov, J. et al. Accurate information transmission through dynamic biochemical signaling networks. Science 346, 1370–1373 (2014).

13. Purvis, J. E. et al. p53 dynamics control cell fate. Science 336, 1440–1444 (2013).

14. Alieva, M., Wezenaar, A. K. L., Wehrens, E. J. & Rios, A. C. Bridging live-cell imaging and next-generation cancer treatment. Nat. Rev. Cancer 23, 747–760 (2023).

15. Cao, J. et al. Establishment of morphological atlas of Caenorhabditis elegans embryogenesis with cellular resolution. Proc. Natl Acad. Sci. USA 117, 26138–26147 (2020).

16. Schmitt, E. R. et al. Study of mammary gland development through single-cell RNA sequencing. Development 149, dev200167 (2022).

17. Earle, K. A. et al. Quantitative imaging of bacterial infection at the single-cell level. Infect. Immun. 83, 2984–2993 (2015).

18. Peters, J. M. et al. A comprehensive, CRISPR-based functional analysis of essential genes in bacteria. Cell 165, 1493–1506 (2016).

19. Jun, S., Si, F., Pugatch, R. & Scott, M. Fundamental principles in bacterial physiology—history, recent progress, and the future with focus on cell size control: a review. Rep. Prog. Phys. 81, 056601 (2018).

20. Wang, P. et al. Robust growth of Escherichia coli. Curr. Biol. 20, 1099–1103 (2010).

21. Huh, W.-K. et al. Global analysis of protein localization in budding yeast. Nature 425, 686–691 (2003).

22. Hao, N., Budnik, B. A., Gunawardena, J. & O’Shea, E. K. Tunable signal processing in synthetic MAP kinase cascades. Nature 503, 393–396 (2013).

23. Hao, N. & O’Shea, E. K. Signal-dependent dynamics of transcription factor translocation controls gene expression. Nat. Struct. Mol. Biol. 19, 31–39 (2012).

24. Schwartz, I. et al. Scaling deep learning for cell image segmentation through omics and generative foundation models. Nat. Methods 20.7, 956–957 (2023).

25. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. Nat. Methods 18, 100–106 (2021).

26. Pachitariu, M. & Stringer, C. Cellpose 2.0: how to train your own model. Nat. Methods 19, 1634–1641 (2022).

27. Schmidt, U., Weigert, M., Broaddus, C. & Myers, G. Cell detection with star-convex polygons. In Medical Image Computing and Computer Assisted Intervention—MICCAI 2018. Lecture Notes in Computer Science (eds Frangi, A. et al.) 265–273 (Springer, 2018); [https://doi.org/10.1007/978-3-030-00934-2\_30](https://doi.org/10.1007/978-3-030-00934-2_30)

28. Greenwald, N. F. et al. Whole-cell segmentation of tissue images with human-level performance using large-scale data annotation and deep learning. Nat. Biotechnol. 40, 555–565 (2022).

29. Hollandi, R. et al. nucleAIzer: a parameter-free deep learning framework for nucleus segmentation using image style transfer. Cell Syst. 10, 453–458 (2020).

30. Graham, S. et al. Hover-net: simultaneous segmentation and classification of nuclei in multi-tissue histology images. Med. Image Anal. 58, 101563 (2019).

31. Wang, W. et al. Learn to segment single cells with deep distance estimator and deep cell detector. Comput. Biol. Med. 108, 133–141 (2019).

32. Stringer, C. & Pachitariu, M. Cellpose3: one-click image restoration for improved cellular segmentation. Nat. Methods 22.3, 592–599 (2025).

33. Van Valen, D. A. et al. Deep learning for cellular image analysis. Nat. Methods 13, 747–756 (2016).

34. Schwartz, M. S. et al. Caliban: accurate cell tracking and lineage construction in live-cell imaging experiments with deep learning. Preprint at bioRxiv [https://www.biorxiv.org/content/10.1101/803205v5](https://www.biorxiv.org/content/10.1101/803205v5) (2019).

35. Vaswani, A. et al. Attention is all you need. In Advances in Neural Information Processing Systems 30 (eds Guyon, I. et al.) 1–11 (Curran Associates, Inc., 2017).

36. Bommasani, R. et al. On the opportunities and risks of foundation models. Preprint at [https://arxiv.org/abs/2108.07258](https://arxiv.org/abs/2108.07258) (2021).

37. Brown, T. et al. Language models are few-shot learners. In NIPS'20: Proc. 34th International Conference on Neural Information Processing Systems 1877–1901 (Curran Associates, 2020); [https://dl.acm.org/doi/abs/10.5555/3495724.3495883](https://dl.acm.org/doi/abs/10.5555/3495724.3495883)

38. OpenAI et al. GPT-4 technical report. Preprint at [https://arxiv.org/abs/2303.08774](https://arxiv.org/abs/2303.08774) (2023).

39. Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. Science 379, 1123–1130 (2023).

40. Brandes, N., Ofer, D., Peleg, Y., Rappoport, N. & Linial, M. ProteinBERT: a universal deep-learning model of protein sequence and function. Bioinformatics 38, 2102–2110 (2022).

41. Elnaggar, A. et al. ProtTrans: toward understanding the language of life through self-supervised learning. IEEE Trans. Pattern Anal. Mach. Intell. 44, 7112–7127 (2022).

42. Madani, A. et al. ProGen: language modeling for protein generation. Preprint at [https://arxiv.org/abs/2004.03497](https://arxiv.org/abs/2004.03497) (2020).

43. Beal, J. et al. An end-to-end workflow for engineering of biological networks from high-level specifications. ACS Synth. Biol. 1, 317–331 (2012).

44. Dosovitskiy, A. et al. An image is worth 16×16 words: transformers for image recognition at scale. In Proc. InternationalConference on Learning Representations (ICLR, 2021); [https://openreview.net/forum?id=YicbFdNTTy](https://openreview.net/forum?id=YicbFdNTTy)

45. Caron, M. et al. Emerging properties in self-supervised vision transformers. In Proc. IEEE/CVF International Conference on Computer Vision (ICCV) 9650–9660 (IEEE, 2021).

46. Oquab, M. et al. DINOv2: learning robust visual features without supervision. Transact. Mach. Learn. Res. [https://openreview.net/forum?id=a68SUt6zFt](https://openreview.net/forum?id=a68SUt6zFt) (2024).

47. Fang, Y. et al. EVA: exploring the limits of masked visual representation learning at scale. In Proc. 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (IEEE, 2023); [https://doi.org/10.1109/CVPR52729.2023.01855](https://doi.org/10.1109/CVPR52729.2023.01855)

48. Radford, A. et al. Learning transferable visual models from natural language supervision. In Proc. 38th International Conference on Machine Learning (eds Meila, M. & Zhang, T.) 8748–8763 (PMLR, 2021).

49. Alayrac, J.-B. et al. Flamingo: a visual language model for few-shot learning. In NIPS'22: Proceedings of the 36th International Conference on Neural Information Processing Systems 23716–23736 (Curran Associates, 2022); [https://dl.acm.org/doi/10.5555/3600270.3601993](https://dl.acm.org/doi/10.5555/3600270.3601993)

50. Henighan, T. et al. Scaling laws for autoregressive generative modeling. Preprint at [https://arxiv.org/abs/2010.14701](https://arxiv.org/abs/2010.14701) (2021).

51. Zhai, X., Kolesnikov, A., Houlsby, N. & Beyer, L. Scaling vision transformers. In Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) 12104–12113 (IEEE, 2022); [https://openaccess.thecvf.com/content/CVPR2022/html/Zhai\_Scaling\_Vision\_Transformers\_CVPR\_2022\_paper](https://openaccess.thecvf.com/content/CVPR2022/html/Zhai_Scaling_Vision_Transformers_CVPR_2022_paper)

52. Kirillov, A. et al. Segment anything. In Proc. 2023 IEEE/CVF International Conference on Computer Vision (ICCV) (IEEE,2023); [https://doi.org/10.1109/ICCV51070.2023.00371](https://doi.org/10.1109/ICCV51070.2023.00371)

53. Huang, M. A. et al. Segment anything model for medical image analysis: an experimental study. Med. Image Anal. 89, 102918 (2024).

54. Zhang, Y. et al. Input augmentation with SAM: boosting medical image segmentation with segmentation foundation model. In Proc. International Conference on Medical Image Computing and Computer-Assisted Intervention (eds Celebi, M. E. et al.) 129–139 (Springer, 2023).

55. Lei, W., Xu, W., Li, K., Zhang, X. & Zhang, S. MedLSAM: localize and segment anything model for 3D CT images. Med. Image Anal. 99, 103370 (2025).

56. Ma, J. et al. Segment anything in medical images. Nat. Commun. 15, 654 (2024).

57. Chen, T., Li, L., Saxena, S., Hinton, G. & Fleet, D. J. A generalist framework for panoptic segmentation of images and videos. In Proc. IEEE/CVF International Conference on Computer Vision 909–919 (IEEE, 2023).

58. Hu, M., Li, Y. & Yang, X. SkinSAM: empowering skin cancer segmentation with Segment Anything Model. Preprint at [https://arxiv.org/abs/2304.13973](https://arxiv.org/abs/2304.13973) (2023).

59. Deng, R. et al. Segment Anything Model (SAM) for digital pathology: assess zero-shot segmentation on whole slide imaging. Electron. Imaging 37, 132-1–132-4 (2025).

60. Hörst, F. et al. CellViT: vision transformers for precise cell segmentation and classification. Med. Image Anal. 94, 103143 (2023).

61. Archit, A. et al. Segment anything for microscopy. Nat. Methods 22, 579–591 (2025).

62. Wang, Y., Zhang, X., Yang, T. & Sun, J. Anchor DETR: query design for transformer-based detector. In Proc. AAAI Conferenceon Artificial Intelligence 36, 2567–2575 (AAAI Press, 2022); [https://doi.org/10.1609/aaai.v36i3.20158](https://doi.org/10.1609/aaai.v36i3.20158).

63. Edlund, C. et al. LIVECell—a large-scale dataset for label-free live cell segmentation. Nat. Methods 18, 1038–1045 (2021).

64. Spahn, C. et al. DeepBacs for multi-task bacterial image analysis using open-source deep learning approaches. Commun. Biol. 5, 688 (2022).

65. Gendarme, M., Lambert, A. M. & El Debs, B. BriFiSeg: a deep learning-based method for semantic and instance segmentation of nuclei in brightfield images. Preprint at [https://arxiv.org/abs/2211.03072](https://arxiv.org/abs/2211.03072) (2022).

66. Cutler, K. Omnipose: a high-precision morphology-independent solution for bacterial cell segmentation. Nat. Methods 18, 1386–1394 (2021).

67. Cutler, K. J., Stringer, C., Wiggins, P. A. & Mougous, J. D. Omnipose: a high-precision morphology-independent solution for bacterial cell segmentation. Nat. Methods 19, 1438–1448 (2022).

68. Salem, D. et al. YeastNet: deep-learning-enabled accurate segmentation of budding yeast cells in bright-field microscopy. Appl. Sci. 11, 2692 (2021).

69. Dietler, N. et al. A convolutional neural network segments yeast microscopy images with high accuracy. Nat. Commun. 11, 5723 (2020).

70. Caicedo, J. C. et al. Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl. Nat. Methods 16, 1247–1253 (2019).

71. Kumar, N. et al. A dataset and a technique for generalized nuclear segmentation for computational pathology. IEEE Trans. Med. Imaging 36, 1550–1560 (2017).

72. Mahbod, A. et al. CryoNuSeg: a dataset for nuclei instance segmentation of cryosectioned H&E-stained histological images. Comput. Biol. Med. 132, 104349 (2021).

73. Mahbod, A. et al. NuInsSeg: a fully annotated dataset for nuclei instance segmentation in H&E-stained histological images. Sci. Data 11, 295 (2024).

74. Naylor, P., Laé, M., Reyal, F. & Walter, T. Segmentation of nuclei in histopathology images by deep regression of the distance map. IEEE Trans. Med. Imaging 38, 448–459 (2018).

75. Kumar, N. et al. A multi-organ nucleus segmentation challenge. IEEE Trans. Med. Imaging 39, 1380–1391 (2019).

76. Vu, Q. D. et al. Methods for segmentation and classification of digital microscopy tissue images. Front. Bioeng. Biotechnol. 7, 53 (2019).

77. Verma, R. et al. MoNuSAC2020: a multi-organ nuclei segmentation and classification challenge. IEEE Trans. Med. Imaging 40, 3413–3423 (2021).

78. Li, Y., Mao, H., Girshick, R. & He, K. Exploring plain vision transformer backbones for object detection. In Proc. European Conference on Computer Vision (eds Avidan, S. et al.) 280–296 (Springer, 2022).

79. Lin, T.-Y. et al. Microsoft COCO: common objects in context. In Computer Vision—ECCV 2014. ECCV 2014. Lecture Notes in Computer Science (eds Fleet, D. et al.) 740–755 (Springer, 2014); [https://doi.org/10.1007/978-3-319-10602-1\_48](https://doi.org/10.1007/978-3-319-10602-1_48)

80. Girshick, R., Donahue, J., Darrell, T. & Malik, J. Rich feature hierarchies for accurate object detection and semantic segmentation. In 2014 IEEE Conference on Computer Vision and Pattern Recognition 580–587 (IEEE, 2014); [https://doi.org/10.1109/CVPR.2014.81](https://doi.org/10.1109/CVPR.2014.81)

81. Ren, S., He, K., Girshick, R. & Sun, J. Faster R-CNN: towards real-time object detection with region proposal networks. In Advances in Neural Information Processing Systems (eds Cortes, C. et al.) 1–9 (Curran Associates, Inc., 2015); [https://proceedings.neurips.cc/paper\_files/paper/2015/file/14bfa6bb14875e45bba028a21ed38046-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2015/file/14bfa6bb14875e45bba028a21ed38046-Paper.pdf)

82. Ma, J. et al. The multimodality cell segmentation challenge: toward universal solutions. Nat. Methods 21, 1103–1113 (2024).

83. Chen, K. H., Boettiger, A. N., Moffitt, J. R., Wang, S. & Zhuang, X. Spatially resolved, highly multiplexed RNA profiling in single cells. Science 348, aaa6090 (2015).

84. Eng, C.-H. L. et al. Transcriptome-scale super-resolved imaging in tissues by RNA seqFISH+. Nature 568, 235–239 (2019).

85. Laubscher, E. et al. Accurate single-molecule spot detection for image-based spatial transcriptomics with weakly supervised deep learning. Cell Syst. 15, 475–482.e6 (2024).

86. Petukhov, V. et al. Cell segmentation in imaging-based spatial transcriptomics. Nat. Biotechnol. 40, 345–354 (2022).

87. Bochinski, E., Eiselein, V. & Sikora, T. High-speed tracking-by-detection without using image information. In 2017 14th IEEE International Conference on Advanced Video and Signal Based Surveillance (AVSS) (IEEE, 2017); [https://doi.org/10.1109/AVSS.2017.8078516](https://doi.org/10.1109/AVSS.2017.8078516)

88. Schmitt, D. L. et al. Spatial regulation of AMPK signaling revealed by a sensitive kinase activity reporter. Nat. Commun. 13, 3856 (2022).

89. Zhou, F. Y. et al. Universal consensus 3D segmentation of cells from 2D segmented stacks. Preprint at bioRxiv [https://doi.org/10.1101/2024.05.03.592249](https://doi.org/10.1101/2024.05.03.592249) (2025).

90. Wang, Y. et al. EASI-FISH for thick tissue defines lateral hypothalamus spatio-molecular organization. Cell 184, 6361–6377.e24 (2021).

91. NeurIPS Challenge Organizers. NeurIPS 2022 Cell Segmentation Challenge [https://neurips22-cellseg.grand-challenge.org/](https://neurips22-cellseg.grand-challenge.org/) (2022).

92. Shah, S., Lubeck, E., Zhou, W. & Cai, L. In situ transcription profiling of single cells reveals spatial organization of cells in the mouse hippocampus. Neuron 92, 342–357 (2016).

93. Dar, D., Dar, N., Cai, L. & Newman, D. K. Spatial transcriptomics of planktonic and sessile bacterial populations at single-cell resolution. Science 373, eabi4882 (2021).

94. Nguyen, E. et al. HyenaDNA: long-range genomic sequence modeling at single nucleotide resolution. In NIPS '23: Proc. 37th International Conference on Neural Information Processing Systems 43177–43201 (Curran Associates, 2023); [https://dl.acm.org/doi/10.5555/3666122.3667994](https://dl.acm.org/doi/10.5555/3666122.3667994)

95. Feldman, D. et al. Optical pooled screens in human cells. Cell 179, 787–799.e17 (2019).

**Publisher’s note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by/4.0/](http://creativecommons.org/licenses/by/4.0/).

© The Author(s) 2025

## Methods

## Dataset construction

To train CellSAM, we combined 10 separate datasets spanning a variety of modalities: TissueNet<sup>28</sup>, DeepBacs<sup>64</sup>, BriFiSeg<sup>65</sup>, Cellpose<sup>25,26</sup>, Omnipose<sup>66,67</sup>, YeastNet<sup>68</sup>, YeaZ<sup>69</sup>, the 2018 Kaggle DSB<sup>70</sup>, a collection of H&E datasets<sup>71–77</sup> and an internally collected dataset of phase microscopy images across eight mammalian cell lines (Phase400). The LIVECell<sup>63</sup> dataset was held out for zero-shot/few-shot tests. Our collective dataset included images across multiple imaging modalities (brightfield, phase contrast, fluorescence and mass cytometry), imaging targets (histology sections, yeast, cell culture, bacteria and nuclei), length scales and morphologies. We did not do any preprocessing and left pixel intensities untouched. We treated nuclear and whole-cell channels as green and blue channels in an RGB image, respectively, and the red channel was always blank. We moved the green channel to blue for nuclear-only datasets (that is, BriFiSeg and DSB) to keep the blue channel always occupied.

If available, we used predetermined train/validation/test splits for each dataset; otherwise, we introduced 80%–10%–10% data splits. For datasets with multiple FOVs of the same object set, we required all FOVs to belong to the same split. We deferred all duplicated samples to the train split for published datasets with a preexisting data leak (detected by pixel-wise hashing). Our assembled dataset kept all images in their original size. We followed a widely used annotation scheme for labeling our masks, with zero representing the background and unique positive integers representing different objects. Although this format precludes accurate segmentation of overlapping objects, labels of this kind were not present in the dataset we compiled. We filtered out invalid cell labels if the label contained disjoint regions or if the label had only a 1-pixel height or width. The processed images with filtered annotations were used for training, validation and testing. We conducted some additional processing for LIVECell<sup>63</sup>. We converted annotations from the COCO format to the same labeling format that we used on the other datasets for consistency. We used Cellpose’s<sup>26</sup> preprocessing function livecell\_ann\_to\_masks() to remove overlapping regions. In addition, we noticed inconsistencies in ground truth labels as previously observed by the Cellpose team (see Fig. 1c in ref. 26). We thus manually inspected the LIVECell test split to divide the annotation quality into three classes: good, medium and poor. We randomly selected images in the good split of the test set for the CellSAM few-shot learning task.

We modified our preparation pipeline for the NeurIPS challenge dataset. In addition to our standard preprocessing, we reduced bright spots by linearly rescaling the raw pixel intensities such that the 99.9 percentiles corresponded to 1.0. We then normalized each image with contrast-limited adaptive histogram equalization (CLAHE)<sup>96</sup> with a kernel size of 128 pixels. Our assembled NeurIPS dataset used a fixed image size of 512 × 512 pixels. Images shorter than 512 pixels on either axis were zero-padded up to 512. For images with more than 512 pixels on either axis, we tiled them to 512 × 512 pixels with a 25% overlap and filled the empty regions with zeros. Any cropped images without valid annotations were removed. All images were upsampled to 1,024 × 1,024 as input for CellSAM. The NeurIPS training dataset includes all train/ validation/test splits from our standard datasets, plus the NeurIPS training and tuning datasets. We used NeurIPS open test set for validation and the hidden test set for the performance report.

Statistics on our full dataset are in Supplementary Table 1. To aid reproducibility, the dataset labels in Supplementary Table 1 correspond to the labels present in our compiled dataset available at [https://cell-sam.deepcell.org](https://cellsam.deepcell.org).

## CellSAM architecture

We adapted Anchor DETR<sup>62</sup> for the object detector for CellSAM (Cell-Finder). This choice was motivated by Anchor DETR being NMS<sup>97</sup> free. NMS suppresses bounding boxes with a high amount of overlap to remove duplicate detections. Although this works well for natural images, cellular images often have tightly clustered objects, and NMS-based methods such as the R-CNN family<sup>80,81</sup> can suffer from a low recall in this setting. We replaced the Anchor DETR’s ResNet<sup>98</sup> backbone with the ViT<sup>44</sup> from the SAM model<sup>52</sup>; specifically, we used the base-sized ViT (ViT-B).

As the maximum number of cells per image is generally no more than 1,000, we increased the number of queries q to 3,500, 3.5 times the maximum number of cells, based on Fig. 12 in DETR<sup>99</sup>, which provided an estimate of the number of queries needed for a DETR method to detect all objects. We used one pattern p for the Anchor generation as most objects in cellular detection are usually of similar scale.

**Training CellFinder**: We used a base learning rate of 10<sup>−4</sup> for the Anchor DETR head and 10<sup>−5</sup> for the SAM-ViT backbone. We used weight decay of 10<sup>−4</sup> and clip norm of 0.1. We used AdamW<sup>100</sup> with a step-wise learning rate scheduler that drops the learning rate by a factor of 10 after the 1,960th epoch. We trained CellFinder for 2,800 epochs with a batch size of four across eight H100 GPUs.

**Fine-tuning CellSAM**: After we trained CellFinder with the SAM-ViT backbone, the SAM-ViT output features were no longer aligned with the rest of the model (that is, the prompt encoder and mask decoder). To close this distribution gap, we froze the SAM-ViT (such that it continues to function well with CellFinder) and trained the neck of the SAM model. We trained this neck using ground truth bounding boxes as inputs and segmentation masks of individual cells as targets. We used a learning rate of 10<sup>−4</sup> and a weight decay of 10<sup>−4</sup> for this training. We also used AdamW<sup>100</sup> for this training and did not clip the gradient.

We found this training recipe to be best with respect to computational cost and overfitting, based on small-scale ablation experiments.

## Inference

At inference, we followed the following workflow. First, the input was passed through the Anchor DETR fine-tuned ViT-B. This resulted in an embedding dimension of 768. This embedding was then passed as an input to two parts of CellSAM: (1) the trained Anchor DETR module (CellFinder) and (2) the fine-tuned neck, which is a two-dimensional convolutional network reducing the embedding dimensionality further to 256. The bounding box outputs of CellFinder were then sent into the prompt encoder, resulting in the prompt embedding. The prompt embeddings and neck embedding were then passed to the mask decoder, which outputs pixel-wise probabilities for the cell and another IoU-based confidence value for the prediction as a whole. This results in a tensor of shape N × W × H, where N corresponds to the number of cells predicted. This tensor was processed with a sigmoid and a threshold operation, resulting in binarized images. Depending on the metric used, either we used this tensor directly with the N scores (specifically for computation of the COCO AP @ 0.5 IoU) or we computed the argmax over the cell dimension N to generate a tensor W × H, where each pixel corresponded to a unique integer label for each cell.

**Thresholding**: Given CellSAM’s model architecture, we had three different thresholds at inference time. First, we had a threshold on the bounding boxes generated by CellFinder, which we set to 0.4 across all datasets. We dynamically adjust this threshold by clustering the confidence values. We perform k-means clustering (k = 2) for the box confidences of all cells for a given image. We then compute the mean of both clusters (T<sub>μ</sub>)—that is, the separation between likely non-cells and cells. We then adjust the final bounding box threshold as $\begin{array} { r } { T _ { \mathrm { b o x } } = \frac { 2 } { 3 } \times 0 . 4 + \frac { 1 } { 3 } \times T _ { \mu } } \end{array}$ . The resulting boxes were passed through the Mask Decoder. We had an overall mask score outputted by the IoU prediction head of the Mask Decoder, which we set to 0.5. Lastly, we thresholded the mask decoder output after applying the sigmoid function to each pixel, which we set at 0.5.

**CellSAM postprocessing**: We used the same postprocessing steps that are used by Cellpose<sup>32</sup>. This consisted of hole filling and island removal for each predicted cell.

**Inference time**: We compute the inference time as a function of the number of cells (Supplementary Fig. 1).To generate this plot, we randomly sampled two images from each dataset in our test set and filtered them to ensure a diverse range of cell counts. All benchmarks were performed on a single A6000 GPU. Unlike Cellpose, which requires only a single model pass, CellSAM performs one pass for each query (that is, each cell). As a result, the wall clock timescales (approximately) linearly with the number of cells. We also compare CPU and GPU inference times for both CellSAM and Cellpose on n = 20 randomly sampled images. Whereas, for GPU-based inference, both CellSAM and Cellpose take less than 1 second per image, Cellpose takes on average almost 8 seconds per image on CPU and CellSAM close to 12 seconds on CPU.

**Model implementation and training.** CellSAM was implemented in PyTorch<sup>101</sup>. For CellFinder, we modified the official Anchor DETR repo ([https://github.com/megvii-research/AnchorDETR](https://github.com/megvii-research/AnchorDETR)). For CellSAM, we modified the official Segment Anything repo ([https://github.com/facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything)). We used PyTorch Lightning<sup>102</sup> to scale the training. Prototyping was done using NVIDIA’s RTX 4090. We used machines with NVIDIA A6000s, A100s (40-GB and 80-GB versions) or H100s for the experiments in the paper. The overall training time for CellSAM-generalist was 6 days, 12 hours on 8× A100 GPUs for training CellFinder and an additional 1 day for fine-tuning the complete CellSAM model (note: fine-tuning was done on a 1× 4090 GPU). For the specialist models, these numbers can be linearly scaled by the fraction of the total data used (for example, for 1/9 of the time for 1/9 of the data). Below, we added a plot of the training curves for training CellFinder and CellSAM-generalist (Supplementary Fig. 2).

## Three-dimensional integration

We use u-segment3D<sup>89</sup> to generate three-dimensional cellular segmentations. We first segment each two-dimensional slice using the CellSAM-generalist model. We then remove small masks and fill holes using Cellpose’s postprocessing. We then use the u-segment3D<sup>89</sup> indirect method to fuse the two-dimensional segmentations to three dimensions.

## Benchmarking

We benchmarked the performance of CellSAM models against Cellpose<sup>25,26</sup> trained on our compiled datasets.

**Cellpose model training.** We utilized the command provided by the Cellpose developers to train our custom Cellpose models. Using Cellpose library version 3.0.11, we trained both specialist and generalist models from scratch<sup>26</sup>. python -m cellpose –train –train\_size – use\_gpu –dir { }–test\_dir { } –img\_filter\_img–mask\_filter\_ masks –pretrained\_model None –chan 3 -chan2 2

We kept all the hyperparameters untouched. We used the SGD optimizer with a weight decay of 10<sup>−5</sup> and a batch size of 8. We trained each model for 500 epochs with a base learning rate of 0.2. We used the default learning rate scheduler. The learning rate increased linearly from 0 to 0.2 over the first 10 epochs and then decreased by a factor of 2 every 10 epochs after the 400th epoch. We trained each model on a single NVIDIA A6000 GPU. In total, we trained 10 specialist models and one generalist model. When evaluating the performance of the Cellpose model, we followed the implementation of the cyto3 model evaluating pipeline. We first estimated the cell diameters per image using a trained size model. Then, we predicted the segmentation masks.

**Metrics.** We used the Metrics package in the Cellpose library<sup>25,26</sup>. Pre-dictions that match the ground truth labels (determined by a mask IoU ≥ 0.5) are true positives (TPs), predictions with no matching ground truth labels are false positives (FPs) and ground truth labels without a valid match are false negatives (FNs). For the human/human and CellSAM/human comparisons, we used a lower IoU threshold of 0.3 to increase the size of our statistic (reflecting higher inter-rater variability). The CellSAM/human comparisons were made against all three annotators. CellSAM’s predictions were compared to each annotator, and each annotator was compared to every other annotator for the human/human comparison. We computed the recall, precision and F1 scores using the following formulas:

• Recall: recall $\begin{array} { r } { = \frac { \mathsf { T P } } { \mathsf { T P } + \mathsf { F N } } } \end{array}$ • Precision: precision = TP TP+FP $\mathrm{F1:F1= \frac{2 \times precision \times recall}{precision + recall}}$

We also used the COCO evaluation metrics<sup>79</sup> during CellFinder’s development. The COCO metrics are a widely used benchmark for assessing the object-level quality of object detection and instance segmentation methods. These metrics report average precision—the area under the precision-recall curve for a given object class. In our case, we had only a single object class: cells. The average precision is computed for different IoU thresholds, ranging from 0.5 to 0.95, with a step size of 0.05. We report the mean average precision across all IoU thresholds, denoted as mAP, as well as the average precision at IoU = 0.5, denoted as AP50, to quantify CellFinder’s performance. Because the object density is much higher in cellular images than in natural images, we modified the limit for the maximum number of detections from 100 to 10,000. We also fed the actual confidence score per binary prediction of the CellSAM model to the COCO evaluator. For the Cellpose models, we used a fixed confidence score of 1.0.

## Hyperparameters

For training, there are two sets of parameters. The first is for training CellFinder, which we trained for 2,800 epochs with a batch size of four (primarily constrained by GPU memory) across eight GPUs. We used the AdamW optimizer with a learning rate of 10<sup>−5</sup> for the backbone and 10<sup>−4</sup> for the remainder of the model. We set weight decay 10<sup>−4</sup> and dropout to 0.1. After 1,960 epochs, we reduced the learning rate by a factor of 10. The full configuration file can be found in the GitHub repository.

The second set of parameters is fine-tuning CellSAM, which we trained for 50 epochs with a cosine learning rate schedule. This final fine-tuning primarily adjusts smaller components of CellSAM specifically, the ‘neck’ (a feedforward neural network between the ViT and the rest of the model), which is prone to overfitting and, thus, requires careful tuning.

## Reporting summary

Further information on research design is available in the Nature Portfolio Reporting Summary linked to this article.

## Data availability

All datasets with test/training/validation splits are publicly available at [https://cellsam.deepcell.org](https://cellsam.deepcell.org).

## Code availability

The code for CellSAM is publicly available at [https://github.com/vanvalenlab/cellsam](https://github.com/vanvalenlab/cellsam).

## References

96. Pizer, S. M. et al. Adaptive histogram equalization and its variations. Computer Vision, Graphics, and Image Processing 39, 355–368 (1987).

97. Hosang, J., Benenson, R. & Schiele, B. Learning non-maximum suppression. In Proc. 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (IEEE, 2017); [https://doi.org/10.1109/CVPR.2017.685](https://doi.org/10.1109/CVPR.2017.685)

98. He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image recognition. In Proc. 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (IEEE, 2016); [https://doi.org/10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)

99. Carion, N. et al. End-to-end object detection with transformers. In Proc. Computer Vision—ECCV 2020: 16th European Conference, Proceedings, Part I (Springer, 2020); [https://doi.org/10.1007/978-3-030-58452-8\_13](https://doi.org/10.1007/978-3-030-58452-8_13)

100. Loshchilov, I. & Hutter, F. Decoupled weight decay regularization. In Proc. International Conference on Learning Representations (ICLR, 2019).

101. Paszke, A. et al. PyTorch: an imperative style, high-performance deep learning library. In Proc. 33rd International Conference on Neural Information Processing Systems (Curran Associates, 2019); [https://dl.acm.org/doi/10.5555/3454287.3455008](https://dl.acm.org/doi/10.5555/3454287.3455008)

102. Falcon, W. A. et al. pytorch-lightning. GitHub [https://github.com/Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning) (2019).

## Acknowledgements

We thank L. Keren, N. Greenwald, S. Cooper, J. Funke, U. Manor, J. Horsman, M. Baym, P. Blainey, I. Cheeseman, M. Leonetti, N. Kondapaneni and E. Cole for valuable conversations and insightful feedback. We thank F. Zhou for helping with the three-dimensional segmentation. We also thank W. Graf, G. Miller, T. Dougherty, M. Schwartz and K. Yu, whose time in the Van Valen laboratory established the infrastructure and software tools that made this work possible. We thank N. Khalil, H. Carroll, A. Fong and the entire Brev.dev team for their support in establishing the computational infrastructure required for this work. We thank B. Strauch for help with figures and illustration. We also thank R. J. Xu and J. Moffitt for providing unpublished MERFISH data for the spatial transcriptomics workflow. We utilized images of the HeLa cell line in this research. Henrietta Lacks and the HeLa cell line established from her tumor cells without her knowledge or consent in 1951 have substantially contributed to scientific progress and advances in human health. We are grateful to Lacks, now deceased, and the Lacks family for their contributions to biomedical research. This work was supported by awards from the Shurl and Kay Curci Foundation (to D.V.V.), the Rita Allen Foundation (to D.V.V.), the Susan E. Riley Foundation (to D.V.V.), the Pew-Stewart Cancer Scholars program (to D.V.V.), the Gordon and Betty Moore Foundation (to D.V.V.), the Schmidt Academy for Software Engineering (to S.L.), the Michael J. Fox Foundation through the Aligning Science Across Parkinson’s consortium (to D.V.V.), the Heritage Medical Research Institute (to D.V.V.), the National Institutes of Health (NIH) New Innovator program (DP2-GM149556) (to D.V.V.), the NIH HuBMAP consortium (OT2-OD033756) (to D.V.V.), the Howard Hughes Medical Institute Freeman Hrabowski Scholars program (to D.V.V.), the NIH (R01-MH123612A) (to P.P.), the NIH/Ohio State University (R01-DC014498) (to P.P.), the Chen Institute (to P.P.),

the Emerald Foundation and Black in Cancer (to U.I.) and the Caltech Presidential Postdoctoral Fellowship Program (to U.I.).

## Author contributions

M.M. and U.I. contributed equally to this project and have the right to list themselves first in bibliographic documents. R.D. and Q.L. contributed equally to this project and have the right to list themselves second in bibliographic documents. M.M., U.I., Y.Y. and D.V.V. conceived the project. M.M., U.I., Q.L., Y.Y. and D.V.V. performed algorithm design for CellFinder and CellSAM. M.M. implemented the CellSAM architecture. M.M., U.I. and Q.L. implemented CellFinder. M.M., U.I., and Q.L. carried out the experiments and evaluations of the method. G.G. and P.P. provided input for developing CellFinder. Q.L. and U.I. performed model benchmarking. Q.L. and R.D. developed data pipelines. R.D. developed the computational infrastructure for model training. R.D., E. Pradhan, E. Pao, Q.L., C.Y. and E.L. performed data engineering. E.L., C.Y. and U.I. performed CellSAM integration with bioimaging workflows. R.D., A.P.-G., M.M. and R.B. developed the web portal and Napari plugin. M.M. performed three-dimensional CellSAM integration. A.A., M.A. and C.B. performed annotations on images for human/human comparison. R.B. and D.V.V. supervised the software engineering. D.V.V. supervised the project.

## Competing interests

D.V.V. is the scientific founder of Aizen Therapeutics and holds equity in the company. The other authors declare no competing interests.

## Additional information

**Extended data** is available for this paper at [https://doi.org/10.1038/s41592-025-02879-w](https://doi.org/10.1038/s41592-025-02879-w).

**Supplementary information** The online version contains supplementary material available at [https://doi.org/10.1038/s41592-025-02879-w](https://doi.org/10.1038/s41592-025-02879-w).

**Correspondence and requests for materials** should be addressed to David Van Valen.

**Peer review information**Nature Methods thanks Ignacio Arganda-Carreras, Dennis Eschweiler and Bo Yan for their contribution to the peer review of this work. Peer reviewer reports are available. Primary Handling Editor: Rita Strack, in collaboration with the Nature Methods team.

**Reprints and permissions information** is available at [www.nature.com/reprints](http://www.nature.com/reprints).

![](images/page_12_chart_2.jpg)

Extended Data Fig. 1 | Preliminary prompting analysis. Comparing point prompts (zero-shot point), bounding box prompts (zeroshot box), and SAM’s auto prompting, a uniform grid of points, (zero-shot auto). We used the ground truth cellular masks to generate both the point and bounding box prompts (serving as a theoretical upper bound on performance). We used the F1 error (1-F1 score) for the metric of comparison. Additionally, we used SAM with no

additional training to assess zero-shot performance and compared that to a fine-tuned SAM. Here, we see the best performance was achieved using bounding box prompts with a fine-tuned model. The bounding boxes we can generate using CellFinder in the full model. The categories contained the following number of samples (n): Tissue = 330, Cell Culture = 144, H&E = 51, Bacteria = 260, Yeast = 32, and Nuclear = 56.

![](images/page_13_chart_2.jpg)

Extended Data Fig. 2 | CellSAM-generalist Comapred to Cellpose generalist model (cyto3). Here, we compare CellSAM generalist performance to Cellpose’s cyto3 model. a) examines the per dataset performance of these two models. The datasets contained the following number of samples: BriFiSeg = 22, H&E = 51, YeaZ = 17, YeastNet = 15, Cellpose = 68, DeepBacs = 92,

DSB = 56, Phase400 = 54, OmniPose = 168, and TissueNet = 330. b) examples the performance across the various data types. The categories contained the following number of samples: Tissue = 330, Cell Culture = 144, H&E = 51, Bacteria = 260, Yeast = 32, and Nuclear = 56.

![](images/page_14_chart_2.jpg)

Extended Data Fig. 3 | Generalist vs Specialist. We compare the performance of CellSAM when trained on individual datasets (specialist) to when CellSAM is trained on all of the data (generalist). These results are compared to the performance of Cellpose when trained on individual datasets (specialist) and

when Cellpose is trained on all the data (generalist). We see that CellSAMgeneralist performs better across data types and datasets. Cellpose consistently performs better when trained on a specific dataset, but does not perform well when trained across multiple datasets.

![](images/page_15_chart_2.jpg)

![](images/page_15_chart_3.jpg)

Extended Data Fig. 4 | a, Zero-shot performance of CellSAM-generalist and Cellpose-generalist on the LIVECell dataset. Here, we show significant improvement of CellSAM over Cellpose on an unseen dataset (from 0.13 to 0.40

in F1). b, CellSAM generalist performance stratified by cell line. We analyzed both zero-shot and few-shot (10 samples per cell line) performance. We saw that fewshot improves CellSAM-generalist on LIVECell for most cell lines.

![](images/page_16_image_2.jpg)

Extended Data Fig. 5 | Representative qualitative results of CellSAM-generalist 10-shot performance on the LIVECell dataset, one panel for each cell line.

# nature portfolio

Corresponding author(s):David Van Valen

Last updated by author(s): David Van Valen

## Reporting Summary

Nature Portfolio wishes to improve the reproducibility of the work that we publish. This form provides structure for consistency and transparency in reporting. For further information on Nature Portfolio policies, see our <u>Editorial Policies</u> and the <u>Editorial Policy Checklist</u>.

Please do not complete any field with "not applicable" or n/a. Refer to the help text for what text to use if an item is not relevant to your study. <u>For final submission</u>: please carefully check your responses for accuracy; you will not be able to make changes later.

## Statistics

For all statistical analyses, confirm that the following items are present in the figure legend, table legend, main text, or Methods section.

n/a Confirmed

The exact sample size (n) for each experimental group/condition, given as a discrete number and unit of measurement

A statement on whether measurements were taken from distinct samples or whether the same sample was measured repeatedly

The statistical test(s) used AND whether they are one- or two-sided

Only common tests should be described solely by name; describe more complex techniques in the Methods section.

A description of all covariates tested

A description of any assumptions or corrections, such as tests of normality and adjustment for multiple comparisons

X A full description of the statistical parameters including central tendency (e.g. means) or other basic estimates (e.g. regression coefficient)AND variation (e.g. standard deviation) or associated estimates of uncertainty (e.g. confidence intervals)

For null hypothesis testing, the test statistic (e.g. F, t, r) with confidence intervals, effect sizes, degrees of freedom and P value noted Give P values as exact values whenever suitable.

For Bayesian analysis, information on the choice of priors and Markov chain Monte Carlo settings

For hierarchical and complex designs, identification of the appropriate level for tests and full reporting of outcomes

Estimates of effect sizes (e.g. Cohen's d, Pearson's r), indicating how they were calculated

Our web collection on <u>statistics for biologists</u> contains articles on many of the points above.

## Software and code

Policy information about <u>availability of computer code</u>

Data collection

Data analysis

All data and code is available at github.com/vanvalenlab and cellsam.deepcell.org

For manuscripts utilizing custom algorithms or software that are central to the research but not yet described in published literature, software must be made available to editors and reviewers. We strongly encourage code deposition in a community repository (e.g. GitHub). See the Nature Portfolio <u>guidelines for submitting code & software</u> for further information.

## Data

Policy information about <u>availability of data</u>

All manuscripts must include a <u>data availability statement</u>. This statement should provide the following information, where applicable:

\- Accession codes, unique identifiers, or web links for publicly available datasets

\- A description of any restrictions on data availability

\- For clinical datasets or third party data, please ensure that the statement adheres to our <u>policy</u>

All data and code is available at github.com/vanvalenlab and cellsam.deepcell.org

## Research involving human participants, their data, or biological material

Policy information about studies with <u>human participants or human data</u>. See also policy information about <u>sex, gender (identity/presentation), and sexual orientation</u> and <u>race, ethnicity and racism</u>.

Reporting on sex and gender

Reporting on race, ethnicity, or

other socially relevant

groupings

Population characteristics

Recruitment

Ethics oversight

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Field-specific reporting

Please select the one below that is the best fit for your research. If you are not sure, read the appropriate sections before making your selection.

Life sciences

Behavioural & social sciences

Ecological, evolutionary & environmental sciences

For a reference copy of the document with all sections, see <u>nature.com/documents/nr-reporting-summary-flat.pdf</u>

## Life sciences study design

All studies must disclose on these points even when the disclosure is negative.

Sample size

Data exclusions

Replication

Randomization

Blinding

## Behavioural & social sciences study design

All studies must disclose on these points even when the disclosure is negative.

Study description

Research sample

Sampling strategy

Data collection

Timing

Data exclusions

Non-participation

Randomization

## Ecological, evolutionary & environmental sciences study design

All studies must disclose on these points even when the disclosure is negative.

Study description

Research sample

Sampling strategy

Data collection

Timing and spatial scale

Data exclusions

Reproducibility

Randomization

Blinding

Did the study involve field work? Yes No

## Field work, collection and transport

Field conditions

Location

Access & import/export

Disturbance

## Reporting for specific materials, systems and methods

We require information from authors about some types of materials, experimental systems and methods used in many studies. Here, indicate whether each material, system or method listed is relevant to your study. If you are not sure if a list item applies to your research, read the appropriate section before selecting a response.

<table><tr><td colspan="3">Materials &amp; experimental systems</td><td colspan="3">Methods</td></tr><tr><td>n/a</td><td></td><td>Involved in the study</td><td></td><td>n/a</td><td>Involved in the study</td></tr><tr><td></td><td></td><td>Antibodies</td><td></td><td></td><td>ChIP-seq</td></tr><tr><td></td><td></td><td></td><td>Eukaryotic cell lines</td><td></td><td>Flow cytometry</td></tr><tr><td></td><td></td><td></td><td>Palaeontology and archaeology</td><td></td><td>MRI-based neuroimaging</td></tr><tr><td></td><td></td><td>Clinical data</td><td colspan="3">Animals and other organisms</td></tr><tr><td></td><td></td><td></td><td colspan="3"></td></tr><tr><td></td><td></td><td>Dual use research of concern</td><td colspan="3"></td></tr><tr><td colspan="3">Plants</td><td colspan="4"></td></tr></table>

## Antibodies

<table><tr><td rowspan="3">Antibodies used</td><td></td></tr><tr><td></td></tr><tr><td></td></tr><tr><td rowspan="2">Validation</td></tr><tr><td></td></tr></table>

## Eukaryotic cell lines

Policy information about <u>cell lines and Sex and Gender in Research</u>

Cell line source(s)

Authentication

Mycoplasma contamination

Commonly misidentified lines

(See <u>ICLAC</u> register)

## Palaeontology and Archaeology

Specimen provenance

Specimen deposition

Dating methods

Tick this box to confirm that the raw and calibrated dates are available in the paper or in Supplementary Information.

Ethics oversight

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Animals and other research organisms

Policy information about <u>studies involving animals</u>; <u>ARRIVE guidelines</u> recommended for reporting animal research, and <u>Sex and Gender in Research</u>

Laboratory animals

Wild animals

Reporting on sex

Field-collected samples

Ethics oversight

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Clinical data

Policy information about <u>clinical studies</u>

All manuscripts should comply with the ICMJE <u>guidelines for publication of clinical research</u> and a completed <u>CONSORT checklist</u> must be included with all submissions.

Clinical trial registration

Study protocol

Data collection

Outcomes

## Dual use research of concern

Policy information about <u>dual use research of concern</u>

## Hazards

Could the accidental, deliberate or reckless misuse of agents or technologies generated in the work, or the application of information presented in the manuscript, pose a threat to:

No Yes Public health National security Crops and/or livestock Ecosystems Any other significant area

## Experiments of concern

Does the work involve any of these experiments of concern:

No Yes

Demonstrate how to render a vaccine ineffective

Confer resistance to therapeutically useful antibiotics or antiviral agents

Enhance the virulence of a pathogen or render a nonpathogen virulent

Increase transmissibility of a pathogen

Alter the host range of a pathogen

Enable evasion of diagnostic/detection modalities

Enable the weaponization of a biological agent or toxin

Any other potentially harmful combination of experiments and agents

## Plants

Seed stocks

Novel plant genotypes

Authentication

## ChIP-seq

Data deposition

Confirm that both raw and final processed data have been deposited in a public database such as <u>GEO</u>.

Confirm that you have deposited or provided access to graph files (e.g. BED files) for the called peaks.

Data access links May remain private before publication.

Files in database submission

Genome browser session (e.g. <u>UCSC</u>)

Methodology

Replicates

Sequencing depth

Antibodies

Peak calling parameters

Data quality

Software

## Flow Cytometry

Plots

Confirm that:

The axis labels state the marker and fluorochrome used (e.g. CD4-FITC).

The axis scales are clearly visible. Include numbers along axes only for bottom left plot of group (a 'group' is an analysis of identical markers).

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

Imaging type(s)

Field strength

Sequence & imaging parameters

Area of acquisition

Diffusion MRI

Used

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

(See <u>Eklund et al. 2016</u>)

Correction

## Models & analysis

n/a Involved in the study

Functional and/or effective connectivity

Graph analysis

Multivariate modeling or predictive analysis

Functional and/or effective connectivity

Graph analysis

Multivariate modeling and predictive analysis