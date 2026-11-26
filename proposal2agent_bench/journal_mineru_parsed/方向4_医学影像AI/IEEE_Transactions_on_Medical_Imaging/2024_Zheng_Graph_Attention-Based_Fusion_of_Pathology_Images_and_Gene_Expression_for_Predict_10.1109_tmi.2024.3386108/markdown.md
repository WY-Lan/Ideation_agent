Published in final edited form as: IEEE Trans Med Imaging. 2024 September ; 43(9): 3085–3097. doi:10.1109/TMI.2024.3386108.

# Graph attention-based fusion of pathology images and gene expression for prediction of cancer survival

Department of Computer Science, Boston University, Boston, MA, USA - 02215; Department of Medicine, Boston University Chobanian & Avedisian School of Medicine, Boston, MA, USA - 02218.

**Regan D. Conrad**, Department of Medicine, Boston University Chobanian & Avedisian School of Medicine, Boston, MA, USA - 02218.

**Emily J. Green**, Department of Medicine, Boston University Chobanian & Avedisian School of Medicine, Boston, MA, USA - 02218.

**Eric J. Burks**, Department of Pathology & Laboratory Medicine, Boston University Chobanian & Avedisian School of Medicine, Boston, MA, USA - 02218.

**Margrit Betke [Senior Member, IEEE]**, Department of Computer Science and Faculty of Computing & Data Sciences, Boston University, Boston, MA, USA - 02215.

**Jennifer E. Beane**, Department of Medicine, Boston University Chobanian & Avedisian School of Medicine, Boston, MA, USA - 02218.

**Vijaya B. Kolachalama [Senior Member, IEEE]** Department of Medicine, Chobanian & Avedisian Boston University School of Medicine, Boston, MA, USA - 02218; Department of Computer Science and Faculty of Computing & Data Sciences, Boston University, Boston, MA, USA - 02215.

## Abstract

Multimodal machine learning models are being developed to analyze pathology images and other modalities, such as gene expression, to gain clinical and biological insights. However, most frameworks for multimodal data fusion do not fully account for the interactions between different modalities. Here, we present an attention-based fusion architecture that integrates a graph representation of pathology images with gene expression data and concomitantly learns from the fused information to predict patient-specific survival. In our approach, pathology images are represented as undirected graphs, and their embeddings are combined with embeddings

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">This work is licensed under a Creative Commons Attribution 4.0 License. For more information, see [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Corresponding and joint senior authors: J.E.B (jbeane@bu.edu) and V.B.K (vkola@bu.edu).</span></small>

of gene expression signatures using an attention mechanism to stratify tumors by patient survival. We show that our framework improves the survival prediction of human non-small cell lung cancers, outperforming existing state-of-the-art approaches that leverage multimodal data. Our framework can facilitate spatial molecular profiling to identify tumor heterogeneity using pathology images and gene expression data, complementing results obtained from more expensive spatial transcriptomic and proteomic technologies.

## Keywords

Digital pathology; Deep learning; Multimodal data fusion; Cancer survival

## I. Introduction

THE field of spatial biology is rapidly expanding as technologies such as spatial proteomics and transcriptomics seek to unravel the complex spatial organization of cells and how it influences cellular phenotypes in health and disease. The three-dimensional organization of cells into tissue microenvironments has a significant impact on disease development, progression, and outcomes. Spatial omic technologies are also enabling connections between single cell omic profiles and pathology. Many spatial technologies produce spatial omic data on the same tissue specimen stained using hematoxylin and eosin (H&E) and digitized to produce a standard pathology whole slide image (WSI). Several methods combining spatial omic data and extracted pathology features have been published [1]-[3] to improve cell type identification, cell type deconvolution, spatial pattern recognition, and predict omic features on pathology images alone. While these technologies and methods are promising, the data are expensive and technically challenging to generate, resulting in a small number of cases profiled that may only capture a portion of the entire WSI. We sought to develop a method to utilize digitized H&E WSIs and bulk-derived omic data, which are less expensive to collect and often present across large number of samples, to spatially localize predictive features and characterize disease-associated alterations in tissue microenvironments. The method allows utilization of large public resources of WSIs and bulk omic data, such as The Cancer Genome Atlas (TCGA) [4], to identify interesting spatially resolved disease-associated alterations. The method can be used to generate hypotheses and identify regions of interest within tissues based on large sample sets that can be further characterized using modern spatial technologies.

Digitized H&E WSIs have been used in advanced machine learning frameworks, computer vision, and multimodal learning to quantify the molecular underpinnings of disease, estimate markers of disease progression, and predict patient survival. Computer methods to analyze WSIs for automated diagnosis and quantification of morphologic biomarkers have seen remarkable progress. Methods have been developed to analyze multimodal datasets that predict outcome metrics such as survival by combining clinical, imaging, and genomic data using fusion frameworks. Chen and colleagues recently developed a weakly-supervised, late-fusion framework to combine WSIs and corresponding bulk genomic data and predict survival on various cancers [5]. However, learning the spatial relevance of non-imaging data such as bulk gene expression is not straightforward using late fusion. To understand the

spatial relationships governing disease-associated alterations in the tissue microenvironment, we sought an approach that integrates digitized WSIs and bulk omic data and learns early in the data fusion training cycle. While other researchers have previously explored the development of mid-level-fusion and mixer architectures [6], [7] as well as the use of graph-based representations of WSIs [8], our work is unique in mixing node and edge embeddings along with fusion of bulk gene expression embeddings to learn a multimodal topographic mapping to predict survival.

Our framework (Fig. 1), allows for representation of WSIs in the form of undirected graphs (Fig. 2), whose embeddings are fused with embeddings of bulk omic data to predict patient survival. In the graph, nodes represent local image patches and edges represent patch adjacency. Using the WSI-graph as input, we define a graph-mixer module that comprises of node-mixing and channel-mixing layers for learning relationships between neighboring nodes and representative features of each node on the WSI-graph, respectively. We pass the resulting embeddings into an attention module, which also receives embeddings of genomic signatures as input, and thus captures local interactions between image and genomic data. Our framework then passes the image-genomic embeddings to a global attention pooling layer and a subsequent fully-connected layer to predict survival risk. The spatially-resolved multimodal features that our framework computes in this fashion can be used to understand changes in the tissue microenvironment that are predictive of patient survival. Our experiments show that our framework is highly adaptable and can be used on a variety of bulk omic datasets and corresponding WSIs in various disease contexts.

## A. Contributions

We summarize the key contributions of this work as follows:

We developed a multimodal data fusion architecture that combines embeddings of WSIs, represented as undirected graphs, with embeddings of gene expression signatures using an attention-based mechanism to predict patient survival. Our architecture is unique in its graph-based modeling of local and global features as well as interpretation of image-genomic interactions.

Our experiments show that our framework achieves state-of-the-art performance in predicting survival on human non-small cell lung cancers (NSCLC): lung adenocarcinoma (LUAD) and lung squamous cell carcinoma (LUSC), which are the two most common histological types of NSCLCs.

We introduce survival activation maps (SAM), which are saliency-based spatial signatures on WSIs that highlight tumor regions associated with the output of interest. SAM can incorporate gene expression-specific information on WSIs and generate multimodal spatial signatures that may provide insights into tissue features associated with patient survival.

## II. Materials and methods

## A. Study population

We obtained WSIs, bulk gene expression data, demographic, and clinical (including overall survival) data on subjects with LUAD or LUSC from The Cancer Genome Atlas (TCGA) [4], the Clinical Proteomic Tumor Analysis Consortium (CPTAC) [9], and the National Lung Screening Trial (NLST) [10] (Table I). TCGA is a landmark cancer genomics program that characterized molecular alterations in thousands of primary cancer and matched normal samples spanning several cancer types. CPTAC is a national effort to accelerate the understanding of the molecular basis of cancer through the application of large-scale proteome and genome analysis. NLST was a randomized controlled trial to determine whether screening for lung cancer with low-dose helical computed tomography reduces mortality from lung cancer in high-risk individuals relative to screening with chest radiography.

Several studies have reported gene expression signatures associated with lung cancer survival. To demonstrate a proof-of-concept, we focused on gene signatures associated with B cell populations. B cell associated signatures have been shown to be elevated in both LUAD and LUSC; however, increased tumor-infiltrating B cells are associated with good prognosis only in LUAD. We included 5 gene expression signatures specific for B cell populations derived from single-cell RNA sequencing data profiling of normal adjacent lung tissue and lung cancer tissue: Sinjab (Plasma), denoted as sig#1, Sinjab (B Cell), denoted as sig#2, Sinjab $( B \cdot I ) _ { * }$ denoted as sig#3, Sinjab $( B \cdot { \mathcal { O } } ) ,$ denoted as sig#4 [11], and Travaglini (B), denoted as sig#5 [12].

## B. Modeling framework

Our framework jointly learns to interpret WSIs and corresponding genomic data to predict tumor survival, and generates spatial image-genomic signatures that point to tumor regions that are highly associated with patient survival. We developed two survival models: (a) WSI-only model denoted as imaging survival model (ISM), and (b) model that integrates WSIs and genomic data, denoted as fusion survival model (FSM).

**1) Whole slide image processing and graph construction:** Let $G = ( V , E )$ be an undirected graph where V is the set of nodes representing the image patches of the WSI and E is the set of edges between the nodes in V that represent whether two image patches are adjacent to each other (Fig. 2). We denote the adjacency matrix of G as $\mathcal { A } = [ \mathcal { A } _ { i j } ]$ where $\mathcal { A } _ { i j } = 1$ if there exists an edge $( v _ { i } , v _ { j } ) \in E$ and $\mathcal { A } _ { i j } = 0$ otherwise. An image patch must be connected to other patches and can be surrounded by at most 8 adjacent patches, so the sum of each row or column of A is at least one and at most 8. A graph can be associated with a node feature matrix $H ,   H \in \mathbb { R } ^ { N \times C } ,$ , where each row contains the C-dimensional feature vector computed for an image patch, i.e., node, and $N = \mid V \mid$ . The C-dimensional feature vector is obtained by passing an image patch through a convolutional neural network (CNN) that has been trained using contrastive learning [13] (Fig. 3). We refer to the graph representation of the WSI as the imaging-graph, $I G = ( H , A )$

**2) Node and channel mixing:** Our framework is built using the imaging graph IG mixed with corresponding bulk gene expression data. It consists of a per-node embedding layer, a stack of L identical Graph-Mixer layers, M per-signature encoding layers, a genomic and image fusion module, a global attention-pooling layer, and a fully-connected layer as the final prediction layer. Our framework without per-signature encoding layers and the genomic and image fusion module can work on WSIs as the only input, and we refer to this model as imaging survival model (ISM)). The core Graph-Mixer layer has two parts: a node mixing layer (NML) and a channel mixing layer (CML).

The input graph node embeddings were mapped to latent space via the per-node embedding module, where $H \in \mathbb { R } ^ { N \times   C }   \rightarrow H \in \mathbb { R } ^ { N \times   D }$ and D is the hidden size. The well-known MLP-Mixer [7] works only on a fixed number of tokens and becomes less effective in handling graph-structured data. Given that the number of nodes in G across all WSIs is variable, we addressed this via our architecture, which resembles the GraphMLP framework [14], recently proposed for human pose estimation. This framework learns local and global information of the imaging-graph. In contrast to GraphMLP, we applied the graph attention layer just on the node mixing layer for token mixing [7]. The graph attention layer makes every node in G attend to its neighbors given its own representation as the query, so that the local relationships are better learned than the MLP-Mixer or the GraphMLP.

Specifically, our GraphMixer layer is composed of a node mixing layer (NML) and a channel mixing layer (CML) (Fig. 1). The NML contains a graph attention layer, which is built upon Graph Attention Network (GAT) [15]. Unlike the Graph Convolution Network (GCN) used in GraphMLP, which weighs all neighbors $N _ { i }$ for a given node i in G with equal importance, GAT computes a learned weighted average of the representations of N<sub>i</sub>. It computes a score for every edge (j, i), which indicates the importance of the features of the neighbor j to the node i:

$$
e ( h _ { i } , h _ { j } ) = \mathrm { L e a k y R e l U } ( a ^ { T } \cdot [ W h _ { i } \parallel W h _ { j } ] ) ,\tag{1}
$$

where $a \in \mathbb { R } ^ { 2 D } , W \in \mathbb { R } ^ { D \times D }$ are learned, and ∥ denotes vector concatenation. These attention scores are normalized across all neighbors $j \in N _ { i }$ using softmax, and the attention function is defined as:

$$
a_{ij} =  softmax _j(e(h_i, h_j)) = \frac{\exp(e(h_i, h_j))}{\sum_{j' \in N_i} \exp(e(h_i, h_j))}\tag{2}
$$

We then computed a weighted average of the transformed features of the neighbor nodes (followed by a nonlinearity σ) as the new representation of node i, using the normalized attention coefficients:

$$
h _ { i } ^ { ' } = \sigma ( \sum _ { j \; \in \; N _ { i } } a _ { i j } \cdot W h _ { j } )   .\tag{3}
$$

We refer to the previous three equations as the GA( ⋅ ). The CML has a similar architecture to MLP-Mixer with the channel MLP and has no matrix transposition. Based on the above description, the GraphMixer layer processes image-graph $I G = ( H , A )$ as:

$$
\begin{array} { r l } & { H _ { l } ^ { ' } = H _ { l - 1 } + \mathrm { N M L } ( \mathrm { L N } ( \mathrm { G A } ( H _ { l - 1 } , A ) ) ) } \\ & { H _ { l } = H _ { l } ^ { ' } + \mathrm { C M L } ( \mathrm { L N } ( H _ { l } ^ { ' } ) ) , } \end{array}\tag{4}
$$

where $l \in [ 1 , . . . , L ]$ is the index of GraphMixer layers. Here $H _ { l } ^ { ' }$ and $H _ { l }$ are the output features of the NML and the CML for GraphMixer layer l, respectively.

**3) Genomic signature embeddings:** Gene counts derived from bulk RNA sequencing data from LUAD (229 CPTAC; 517 TCGA) and LUSC (109 CPTAC; 501 TCGA) tumor samples were obtained from the Genomic Data Commons [16]. For each dataset (CPTAC-LUAD, TCGA-LUAD, CPTAC-LUSC, TCGA-LUSC), duplicate samples and low-signal or invariant genes were filtered out. Specifically, gene filtering was conducted on normalized gene count data (the EdgeR Bioconductor package was used to compute log2 counts per million using library sizes estimated using the trimmed mean of M-values method) [17], by removing genes with a zero interquartile range or a cumulative sum across samples equal to or below one. Duplicate gene names were collapsed using WGCNA’s ‘collapseRows function with the default ‘maxMean’ method [18]. The final set of genes (n=12,306 genes) was the union set of LUAD genes (n=11,975 intersecting genes between TCGA-LUAD and CPTAC-LUAD) and LUSC genes (n=11,933 intersecting genes between TCGA-LUSC and CPTAC-LUSC). Each dataset was re-normalized as described above using the final set of genes. Batch correction was performed separately for LUAD and LUSC samples using ComBat [19], with TCGA serving as the reference batch for both. Using the batch corrected and normalized gene matrices for LUAD and LUSC, we encoded each gene signature into embeddings using a fully-connected layer to get feature representations. Let $\{ S _ { i } \} _ { i = } ^ { M }$ be M unique gene signatures associated with distinct biological functions or clinical phenotypes (e.g., overall survival), where $S _ { i } \in \mathbb { R } ^ { P \times 1 }$ with $P$ genes and P is variant for different signatures. We used the trainable per-signature encoding layer to encode S<sub>i</sub> to a D-dimensional genomic signature embedding $B _ { i } = \Phi _ { i } ( S _ { i } )$ , where $B _ { i } \in \mathbb { R } ^ { D \times 1 }$ . Finally, we concatenated all M signature embeddings Bi together as B, where $B \in \mathbb { R } ^ { M \times D }$

## 4) Genomic and image fusion: We leveraged a Query-Key-Value (QKV)

mechanism to capture interpretable image-genomic interactions that exist in the tumor microenvironment (Fig. 1). This framework was inspired by prior work [6], [20], which directly models pairwise interactions between each node in IG and each genomic signature. We denote this approach to genomic and image fusion as the Genomic Attention Module

(GAM). The GAM attention uses genomic signature embeddings to encode the imaginggraph features into imaging-genomic features, using the following mapping:

$$
\boldsymbol { G A M } ( \boldsymbol { B } , \boldsymbol { H } ) = \operatorname { s o f t m a x } ( \frac { \boldsymbol { W } _ { q } \boldsymbol { B } \boldsymbol { H } ^ { T } \boldsymbol { W } _ { k } ^ { T } } { \sqrt { D } } ) \boldsymbol { W } _ { v } \boldsymbol { H } ,\tag{5}
$$

where $W _ { q } , W _ { k } , W _ { v } \in \mathbb { R } ^ { D \times D }$ are trainable weights, $B \in \mathbb { R } ^ { M \times D }$ are the genomic signature embeddings, and $H \in \mathbb { R } ^ { N \times D }$ are the nodes embeddings after L GraphMixer layers.

**5) Global attention pooling:** Inspired by [21], we proposed a gating-based weighted average of nodes where weights are determined by a neural network. Additionally, the weights must sum to 1 to be invariant to the size of $I G ,$ . Let $H = \{ h _ { 1 } , . . . , h _ { N } \}$ be node features after the L GraphMixer layers $\left( L = 3 \right.$ in our case), and we propose the following global attention pooling:

$$
\begin{align*}h_f = \sum_{k=1}^{N} a_k h_k, \quad  where  \\a_k = \frac{exp\{w^T(\tanh(Vh_k^T) \odot \mathrm{sign}(Uh_k^T))\}}{\sum_{j=1}^{N} exp\{w^T(\tanh(Vh_j^T) \odot \mathrm{sign}(Uh_j^T))\}},\end{align*}\tag{6}
$$

$w \in \mathbb { R } ^ { L \times 1 }$ and $V , U \in \mathbb { R } ^ { L \times M }$ are learnable parameters, $\odot$ is an element-wise multiplication and sigm( ⋅ ) is the sigmoid non-linearity.

**6) Survival loss function:** The pooled WSI-level embedding after global attention pooling was subsequently supervised using the cross entropy-based Cox proportional loss function for survival analysis [5]. We first partitioned the continuous timescale of overall patient survival time in months, T into 4 non-overlapping bins: $[ t _ { 0 } , t _ { 1 } ) , [ t _ { 1 } , t _ { 2 } ) , [ t _ { 2 } , t _ { 3 } ) , [ t _ { 3 } , t _ { 4 } ) ,$ where $t _ { 0 } = 0 , t _ { 4 } = \infty$ and $t _ { 1 } , t _ { 2 } ,$ t<sub>3</sub> define the quartiles of event times for uncensored patients in the TCGA cohort. The discretized event time $Y _ { i }$ of patient i with continuous event time $T _ { i }$ is then defined as:

$$
Y _ { i } = d \; \mathrm { i f } \; T _ { i } \in [ t _ { d } , t _ { d + 1 } ) \; \mathrm { f o r } \; d \in \{ 0 , 1 , 2 , 3 \}   .\tag{7}
$$

For a given patient i with the discrete event time $Y _ { i }$ and $h _ { f }$ after global attention pooling, we modeled the hazard function using the sigmoid activation defined as:

$$
f _ { \mathrm { h a z a r d } } ( d ) = P ( Y _ { i } = d \mid Y _ { i } \geq d ) = \operatorname { s i g m o i d } ( h _ { f } ) [ Y _ { i } ] ,\tag{8}
$$

where [Y<sub>i</sub>] means getting value of index $Y _ { i _ { 2 } }$ and the survival function is then defined as:

$$
f _ { \mathrm { s u r v i v a l } } ( d ) = P ( Y _ { i } > d ) = \prod _ { k = 1 } ^ { d } \left( 1 - f _ { \mathrm { h a z a r d } } ( k ) \right) .\tag{9}
$$

The loss L during the training is defined using the log-likelihood function for a discrete survival model [22] as $N \rightarrow M \rightarrow 1$

$$
L _ { \mathrm { t o t a l } } = \alpha \cdot L _ { \mathrm { u n c e n s o r e d } } + \beta \cdot L _ { \mathrm { c e n s o r e d } } ,\tag{10}
$$

where $\alpha + \beta = 1$ and

$$
L_{unconsored } = -(1 - c_j) \cdot \log(f_{ survival }(Y_i - 1)) \cdot \log(f_{ natural }(Y_i))\tag{11}
$$

$$
L _ { \mathrm { c e n s o r e d } } = - c _ { j } \cdot \log ( f _ { \mathrm { s u r v i v a l } } ( Y _ { i } ) )\tag{12}
$$

## C. Model interpretability

Interpretability methods, such as GradCAM [23], provide valuable visual perspectives on the inner workings of neural networks, especially in the context of image classification. Specifically tailored for convolutional neural networks (CNNs), GradCAM typically concentrates on the final convolutional layer, emphasizing the significant regions of an image that influence class predictions. Nevertheless, the dimensions of this layer mean the derived heatmap is inherently of a coarse resolution. Consequently, GradCAM does not directly align with our model’s structure, which does not utilize convolutional layers.

We adapted the GradCAM framework to address the aforementioned challenges and identify spatial features that are highly associated with tumor survival. We denoted the interpretations as survival activation maps (SAM). First, we computed the gradients of logits of the $h _ { f }$ for the first survival time bin, with respect to feature maps $A _ { j }$ of the last GraphMixer layer. This approach would produce fine-grained localization maps compared to GradCAM. It is because GradCAM depends on the feature maps from layers that have been subjected to pooling, potentially losing detailed spatial information. Then these gradients flowing back are average-pooled over N nodes in the imaging-graph to obtain the importance weights $\alpha _ { j }$ for each feature map A<sub>j</sub>:

$$
\alpha _ { j } = \frac { 1 } { N } \sum _ { i } ^ { N } \frac { \partial \mathbf { l o g i t s } ( h _ { f } ) } { \partial A _ { i , j } }\tag{13}
$$

We computed the weighted sum of the feature maps using the importance weights $\alpha _ { j }$ to obtain the visualization of the areas that contributed most to tumor survival:

$$
L _ { \mathrm { S A M } } = \sum _ { j } ^ { D } \alpha _ { j } A _ { j } ,\tag{14}
$$

GradCAM typically highlights areas in the image that positively contribute to a class. It might not clearly show regions that provide evidence against a class (absence of negative evidence), Thus, our interest lies in the magnitude of $L _ { \mathrm { S A M } _ { 2 } }$ whose intensity should be increased to remain relevant to survival risk.

We conducted a comparison of SAM with various visualization methods from other published approaches. Traditional attention-based heatmaps (TAH) illustrate the weights used for the average pooling of all WSI patches [21]. Co-attention heatmaps (CoAttn) display the co-attention weights assigned to each WSI patch and genomic signature [6]. TAH is applicable to models employing attention-weighted pooling of instances, while CoAttn suits multimodal models that fuse WSI and genomic features using co-attention. Consequently, we generated TAH results for ISM and MIL, and CoAttn results using GAM co-attention weights for FSM. These were then quantitatively assessed against our SAMs.

## III. Experiments

Using WSIs, bulk transcriptomics and survival data from three datasets (NLST, TCGA & CPTAC), we developed and validated an attention-based fusion framework by which to perform multimodal survival analysis. Our approach integrates bulk transcriptomics data with WSIs to predict patient survival, provides a means for topographic mapping of bulk gene expression on WSIs, generates WSI-level as well as an integrated multimodal spatial signature that points to tissue features associated with tumor survival on low- and high-risk cancer patients. We trained two models, one that used WSIs only (i.e., imaging survival model (ISM)), and the fusion survival model (FSM) that integrated WSIs and gene expression signatures. We used NLST for generating node-level features for graph construction [8], TCGA for training the models using 5-fold cross-validation, and CPTAC as an independent dataset for testing. We implemented the model using PyTorch (v1.12.1) and one NVIDIA 2080Ti graphics card with 11 GB memory on a GPU workstation. We set our model configurations as $L = 3 ,   D = 6 4$ and M = 5, proportional to the number of gene signatures used in our paper. Considering that the imaging-graph has varying sizes, we used a batch size of 1. The training speed was about 5.1 iterations/s, and it took about 30 mins for each fold to reach convergence. The inference speed was 2.71 seconds per WSI with a batch size of 1.

## A. Expert annotations

A subset of WSIs from the CPTAC cohort (10 cases) were uploaded to a secure, webbased software (PixelView; deepPath, Boston, MA). Using an Apple Pencil and an iPad, tumor regions were annotated by their histologic patterns (solid, micropapillary, cribiform, papillary, acinar, and lepidic). Tumor features including necrosis and vascular invasion were also annotated on the WSIs. Non-tumor regions were annotated as normal or premalignant airway epithelium, normal or inflammed lung, stroma, cartilage, and submucosal glands. We then evaluated the extent of overlap between the model-derived saliency maps and the expert-driven annotations.

## B. Performance metrics

We reported cross-validated concordance index (c-index), which was averaged over the 5-folds. We also computed time-dependent area under the curve (tAUC) across 5-folds, which is a measure that evaluates how the model stratifies patient risk across various time points.

## C. Comparison with prior work and ablation studies

## 1) Model comparison with state-of-the-art approaches: We rigorously

benchmarked our models, ISM and FSM, using the same 5-fold cross-validation framework as various state-of-the-art (SOTA) methods for survival prediction in computational pathology. Our evaluation is based on the most recent TCGA samples and excludes any samples without corresponding genomic data. For consistent comparison, we employed an identical SSL-based feature extraction process for WSIs and maintained uniform training hyperparameters and loss functions for all models. In cases where genomic data integration was required, we utilized the same genomic signatures identified in our models.

Unimodal baseline models versus ISM model: We adapted the survival neural network (SNN) architecture to utilize genomic features [24], specifically training it with our celltype gene signatures. To handle the diversity of gene signatures, we performed mean pooling across the groups before feeding them into a feed-forward network (FFN). The Attention MIL [21] method, a setbased neural network, employs global attention pooling to aggregate instancelevel features, weighting each instance adaptively through a softmax function. DeepAttnMISL [27] starts by segmenting instance-level features into clusters via k-means, followed by a Siamese network processing for each cluster,

and then aggregates the cluster features through global attention pooling. The Patch-GCN [25] approach treats WSIs as graphs, with patch features as nodes interconnected through k-NN, and derives the WSI representation by applying graph convolutional networks (GCNs) to this structure. TransMIL [26] and GTP [8] are transformer-based approaches. They aim to address the quadratic complexity issue, which arises due to the very large number of tokens (patches). TransMIL mitigates this complexity by replacing self-attention with the Nystrom method [30] in the transformer, while GTP [8] employs patch clustering using min-cut pooling [31] before applying the transformer. We standardized the node features for set-based methods like Attention MIL and DeepAttnMISL and used the same graph inputs for Patch-GCN as in our ISM model.

Multimodal baseline models versus FSM model: We compared the performance of various multimodal data fusion approaches with our FSM model. Specifically, we adapted PathomicFusion [28], which employs a region-of-interest (ROI)

based approach, utilizing convolutional neural networks (CNNs) to extract features from H&E stained images, graph convolutional networks (GCNs) to analyze morphometric cell and graph features, and survival neural networks (SNNs) for genomic feature learning. These modalities are integrated for effective survival prediction. PORPOISE [5] utilizes Attention MIL for WSI feature interpretation and SSN for genomic insights, fusing these features for a comprehensive survival prognosis. MCAT [6] implements a co-attention mechanism to merge WSI and genomic features, which are then processed by a transformer for final survival outcome representation. MOTCAT [29] advances this integration by applying optimal transport to enhance global awareness and capture structural interactions within the tumor microenvironment for more accurate survival prediction. For each unimodal baseline, we enriched WSI features with genomic data; Attention MIL and DeepAttnMISL concatenate WSI features with genomic data for prediction, while Patch-GCN utilizes co-attention for feature fusion, aiming for improved predictive performance in survival analysis.

**2) Ablation studies:** We conducted a series of ablation experiments to assess the impact of different feature extractors, node connectivity types, and the various components of the graph mixer layer (GML), specifically the node mixing layer (NML) and the channel mixing layer (CML). These ablation studies were carried out on both the ISM and FSM models to discern the contribution of each element. Furthermore, we evaluated the performance impact of the GML in the absence of the genomic module to understand its standalone efficacy.

## D. Data and code availability

Data can be downloaded from the TCGA, CPTAC and NLST websites, respectively. The genomic data, python scripts and manuals are made available on GitHub (https://github.com[vkola-lab/tmi2024](https://github.com/vkola-lab/tmi2024)).

## IV. Results

Our graph attention-based framework demonstrated a robust ability to predict NSCLC survival. The ISM model’s performance exceeded that of other recent methodologies [8], [21], [25]-[27], as illustrated in Table II. The ISM model demonstrated notable predictive performance on the TCGA dataset for both LUAD and LUSC cases. For LUAD cases, the ISM model achieved the highest c-index of 0.687 and for LUSC, it recorded 0.652. In terms of tAUC, the model showed its highest performance with values of 0.645 for LUAD and 0.647 for LUSC, highlighting its efficacy in predicting survival outcomes in these cancer types. For the CPTAC cohort, the ISM model’s performance was highest in LUSC with a c-index of 0.567 and a tAUC of 0.587 for LUAD. The TransMIL model slightly outperformed the ISM model in the CPTAC cohort for LUAD (c-index: 0.562 versus 0.540) and LUSC (tAUC: 0.661 versus 0.649). The ISM model’s performance highlights its efficacy in utilizing only WSIs, showcasing a competitive edge over other published methods that relied on genomic data or WSIs in isolation.

The FSM model that leveraged WSI and genomic data shows a marked improvement in performance across both metrics (c-index & tAUC) and datasets (TCGA & CPTAC), outperforming other methods such as Attention MIL [21], Patch-GCN [25], DeepAttnMISL [27], PathomicFusion [28], PORPOISE [5] and MOTCAT [29]. In the comparison between the FSM and MCAT [6] models across the TCGA and CPTAC cohorts, the FSM model consistently demonstrated superior performance in predicting survival outcomes for both LUAD and LUSC cases. Specifically, the FSM model achieved higher c-index values for LUAD and LUSC in the TCGA cohort (0.703 versus 0.682 and 0.664 versus 0.640, respectively), indicating a more accurate concordance in survival prediction. Although the FSM model’s c-index for LUAD was slightly lower in the CPTAC cohort (0.579 versus 0.581), it significantly outperformed the MCAT model for LUSC (0.678 versus 0.546), marking a notable advantage in predictive capability. Additionally, the tAUC values reinforced FSM’s robustness, particularly for LUAD cases on the TCGA cohort and LUSC cases on the CPTAC cohort, where FSM’s performance was distinctly better (0.679 versus 0.605 and 0.792 versus 0.769, respectively). These results highlight the FSM model’s potential to perform prognostic assessments in non-small cell lung cancer.

We observed a drop in the c-index values on the CPTAC cohort but the tAUC values were relatively similar to the TCGA cohort (Table II). The reason for this disparity could be due to different sensitivities to time: tAUC is explicitly time-dependent and evaluates the model performance at various time points, whereas the c-index provides a general measure of concordance. If the model is highly sensitive to certain time intervals (performing well in those intervals and poorly elsewhere), this discrepancy could occur. The model was trained on TCGA whose range of survival time is [4, 7143] in days for LUAD, [0, 4765] in days for LUSC. The range of survival time in CPTAC is [0, 1836] days for LUAD, and [0, 1785] days for LUSC. So almost all CPTAC samples are high-risk cases with TCGA as the reference. The low c-index indicates that the ranking of all the high-risk cases is not favorable compared to TCGA. However, tAUC indicated that the model assesses the true positive and false positive rates well over various thresholds and time points.

From the ablation studies (Table III), we observed: 1) The GML resulted in the best performance when NML and CML were included. NML is responsible for mixing information between different patches to learn local spatial relationships and fine-grained patterns within the WSI. CML is responsible for mixing information between channels to capture high-level interactions between features. Experiments shed light on the relative importance of NML versus CML, but both layers are essential to our approach. 2) Features based on semi-supervised learning (SSL) enhance model performance compared with ImageNet pretrained features. Experiments show that our model outperforms SOTA methods using ImageNet pretrained features to construct graphs. ResNet50 does not achieve better performance than ResNet18 because of the limited dataset (NLST) used for SSL. We observed that ResNet18 is sufficient and more efficient to achieve good performance. 3) NML using GAT performs better than NML using GCN. Experiments show that our model outperforms other SOTA methods using GCN as NML, highlighting the robustness of our approach. 4) We noticed that an 8-neighbor connectivity performs better than the 4-neighbor connectivity. An 8-neighbor connectivity considers diagonal as well as horizontal and vertical spatial connectivity between nodes. Important relationships between patches in the diagonal may be ignored when 4-neighbor connectivity is used. In the presence of noise or imperfections in an image, an 8-neighbor connectivity can provide better robustness as it incorporates more information from its neighbors.

Our framework is also capable of generating interpretable maps which compare favorably with expert-driven annotations. The generated SAMs pointed to WSI regions that were associated with prognostic histologic features and patterns (Fig. 4). Qualitatively, we observed a high degree of overlap between the pathologist tumor region annotations with the salient tissue regions identified by the SAMs. For example, the LUAD high- and low-risk cases and the LUSC high-risk case all have non-tumor tissue that is not highlighted by the models. The FSM model, compared to ISM, more strongly highlighted tumor histologic patterns and features that have known associations with prognosis. For example, in the LUAD low-risk case, the FSM model more strongly highlighted the lepidic tumor histologic pattern compared to the more aggressive solid pattern [32]-[34]. In the LUAD high-risk case, the FSM model highlighted the aggressive solid tumor histologic pattern and the focus of vascular invasion [35], [36] associated with an unfavorable prognosis. In LUSC, there are a few known histologic patterns or features associated with prognosis, however, we observe that in the low-risk LUSC case, the model highlighted tumor regions with high immune infiltrate that may be important to the survival prediction. Interestingly, the SAMs for both the ISM and FSM models localized similar neighborhoods as highly associated with patient survival, with FSM model often highlighting additional tumor-specific regions.

We introduced additional visualizations to benchmark our SAM framework against traditional attention-based heatmap (TAH) applied to the ISM model and on AttentionMIL [21], which is a multiple instance learning framework (MIL) (Fig. 5). The TAH visualizes the weights assigned to nodes, and they are considered as the ‘importance’ of nodes after MIL is trained. The softmax function in TAH is sensitive to large values in the node’s weights. Large values can lead to extremely small attention for the other nodes, which may not reflect the actual uncertainty or variability in the data. In comparison, our approach uses both the gradients and activations within the graph network, and this provides a balance between node details (from activations) and semantic information (from gradients). As we used co-attention to integrate WSI patches and gene signatures, we also generated visualizations based on the attention scores assigned to each patch for each gene signature (denoted as CoAttn). We then computed Dice coefficients [37] to quantitatively assess the similarity between pathologist annotations and the salient tissue regions identified by SAM, TAH, and CoAttn for different models (Fig. 6). The FSM model’s SAM, which integrates celltype signatures, aligns closely with pathologist annotations, indicating its clinical utility. Co-Attention (CoAttn) visualizations demonstrate the interaction of WSI patches with genomic signatures, but SAM directly associates these regions with survival outcomes. Higher Dice coefficients across various thresholds confirm SAM’s enhanced performance, as it captures all gene expression signatures and identifies prognostic areas within the WSI. CoAttn visualizations, while occasionally coinciding with pathologic annotations, do not consistently match the SAM’s comprehensive coverage, which includes all gene expression signatures for identifying survival-associated regions.

## V. Discussion

Our interpretable deep learning approach can perform attention-based fusion of WSIs and bulk transcriptomics data to predict NSCLC survival. By the standards of various metrics, our approach displayed superior performance compared with the SOTA approaches, yielding consistent predictions on two different sample sets – TCGA and CPTAC. Beyond model performance, we can generate attention-based SAMs that highlight regions on the WSIs that correspond to prognostic tumor histologic patterns and features identified via expert annotations on low- and high-risk NSCLC cases. Additionally, the SAMs identified WSI regions that extended beyond the tumor regions to reveal image-genomic relationships that could be implicated in patient survival.

The attention mechanism serves to enhance model performance by focusing on the most relevant aspects of each data modality in a context-aware manner. Additionally, our framework aids in capturing complex interdependencies between images and gene expression at varying levels of granularity. Another significant technical advantage is the interpretability of the model’s decision-making process - the attention-based mechanism can highlight the important features in each modality, providing valuable insights into the model’s rationale. The graph attention layer enabled every node in the imaging graph attend to its neighbors given its own representation as the query so that the local relationships are better learned than the previously published methods. Furthermore, by zeroing in on the salient data sections in each modality, our framework boosts computational efficiency, reducing the processing load without compromising on the model performance.

In our study, we compared model-based saliency maps with expert-driven annotations on a small set of cases and thus our conclusions are limited. The small set of cases was selected because manual annotation is a tedious task, and the pathologist’s availability was limited. Moreover, the pathologist annotated histologic patterns and features, some of which are associated with survival, but a larger study that includes pathologic annotation of tumor tissues and spatial omics is needed to evaluate the regions highlighted by both the ISM and FSM models. In addition, the negative log-likelihood (NLL) loss function used in our model has some limitations that include the assumption that the proportional hazards is integral to the likelihood formulation. If this assumption is violated (i.e., the hazard ratios are not constant over time), the NLL optimization may produce biased estimates. Censored observations can also complicate the estimation process as they provide partial information about the survival time. Too much censoring can lead to imprecise estimates, affecting the robustness of the optimization. The censoring bias in survival prediction presents a significant challenge to model training, especially as new datasets may exhibit widely varying censoring rates. To handle the censoring effect in survival analysis, future work could use the inverse probability of censoring weighting to create a pseudo-population that is representative of the population without censoring. By reweighting individuals based on their probability of being uncensored, one can potentially reduce bias due to censoring.

In conclusion, our graph attention-based approach can efficiently process WSI and bulk genomic data and estimate NSCLC survival. Future work will include testing our model using various cell type and prognostic gene expression signatures that are implicated in survival of various cancers. Additional studies to generate data on NSCLC specimens using modern spatial technologies will help validate the biological insights obtained via SAMs. Extension of this framework to other cancers and various types of omic data is needed to fully appreciate its broad potential in performing multimodal survival analysis.

## Acknowledgments

This work was supported by grants from the National Institutes of Heath (R21-CA253498, R01-HL159620, R43- DK134273 and RF1-AG062109), Johnson & Johnson Enterprise Innovation, Inc., the American Heart Association (20SFRN35460031), the Karen Toffler Charitable Trust, and the National Science Foundation (1551572, 1838193). The statements contained herein are solely those of the authors and do not represent or imply concurrence or endorsement by the NCI.

## References

[1]. He B, Bergenstråhle L, Stenbeck L, Abid A, Andersson A, Borg A, Maaskola J, Lundeberg J, and Zou J, “Integrating spatial gene expression and breast tumour morphology via deep learning, Nat Biomed Eng, vol. 4, no. 8, pp. 827–834, 2020. [PubMed: 32572199]

[2]. Tan X, Su A, Tran M, and Nguyen Q, “SpaCell: integrating tissue morphology and spatial gene expression to predict disease cells,” Bioinformatics, vol. 36, no. 7, pp. 2293–2294, 2020. [PubMed: 31808789]

[3]. Velten B, Braunger JM, Argelaguet R, Arnol D, Wirbel J, Bredikhin D, Zeller G, and Stegle O, “Identifying temporal and spatial patterns of variation from multimodal data using MEFISTO,” Nat Methods, vol. 19, no. 2, pp. 179–186, 2022. [PubMed: 35027765]

[4]. TCGA Research Network, “The Cancer Genome Atlas Program,” Available: [https://portal.gdc.cancer.gov/](https://portal.gdc.cancer.gov/).

[5]. Chen RJ and et al. , “Pan-cancer Integrative Histology-Genomic Analysis via Multimodal Deep Learning,” Cancer Cell, vol. 40, no. 8, pp. 865–878.e6, 2022. [PubMed: 35944502]

[6]. Chen RJ, Lu MY, Weng W-H, Chen TY, Williamson DF, Manz T, Shady M, and Mahmood F, “Multimodal Co-Attention Transformer for Survival Prediction in Gigapixel Whole Slide Images,” in 2021 IEEE/CVF International Conference on Computer Vision (ICCV), 2021, pp. 3995–4005.

[7]. Tolstikhin IO, Houlsby N, Kolesnikov A, Beyer L, Zhai X, Unterthiner T, Yung J, Steiner A, Keysers D, Uszkoreit J, Lucic M, and Dosovitskiy A, “MLP-Mixer: An all-MLP Architecture for Vision,” CoRR, vol. abs/2105.01601, 2021.

[8]. Zheng Y, Gindra RH, Green EJ, Burks EJ, Betke M, Beane JE, and Kolachalama VB, “A Graph-Transformer for Whole Slide Image Classification,” IEEE Transactions on Medical Imaging, vol. 41, no. 11, pp. 3003–3015, 2022. [PubMed: 35594209]

[9]. Edwards NJ, Oberti M, Thangudu RR, Cai S, McGarvey PB, Jacob S, Madhavan S, and Ketchum KA, “The CPTAC Data Portal: A Resource for Cancer Proteomics Research,” Journal of Proteome Research, vol. 14, no. 6, pp. 2707–2713, 2015. [PubMed: 25873244]

[10]. The National Lung Screening Trial Research Team, “Reduced Lung-Cancer Mortality with Low-Dose Computed Tomographic Screening,” New England Journal of Medicine, vol. 365, no. 5, pp. 395–409, 2011. [PubMed: 21714641]

[11]. Sinjab A, Han G, Treekitkarnmongkol W, Hara K, Brennan PM, Dang M, Hao D, Wang R, Dai E, Dejima H, Zhang J, Bogatenkova E, Sanchez-Espiridion B, Chang K, Little DR, Bazzi S, Tran LM, Krysan K, Behrens C, Duose DY, Parra ER, Raso MG, Solis LM, Fukuoka J, Zhang J, Sepesi B, Cascone T, Byers LA, Gibbons DL, Chen J, Moghaddam SJ, Ostrin EJ, Rosen D, Heymach JV, Scheet P, Dubinett SM, Fujimoto J, Wistuba II, Stevenson CS, Spira A, Wang L, and Kadara H, “Resolving the Spatial and Cellular Architecture of Lung Adenocarcinoma by Multiregion Single-Cell Sequencing,” Cancer Discov, vol. 11, no. 10, pp. 2506–2523, May 2021. [PubMed: 33972311]

[12]. Travaglini KJ, Nabhan AN, Penland L, Sinha R, Gillich A, Sit RV, Chang S, Conley SD, Mori Y, Seita J, Berry GJ, Shrager JB, Metzger RJ, Kuo CS, Neff N, Weissman IL, Quake SR, and Krasnow MA, “A molecular cell atlas of the human lung from single-cell RNA sequencing,” Nature, vol. 587, no. 7835, pp. 619–625, Nov. 2020. [PubMed: 33208946]

[13]. Chen T, Kornblith S, Norouzi M, and Hinton G, “A Simple Framework for Contrastive Learning of Visual Representations,” in Proceedings of the 37th International Conference on Machine Learning, D. H III and Singh A, Eds. 13–18 Jul 2020, vol. 119 of Proceedings of Machine Learning Research, pp. 1597–1607, PMLR.

[14]. Li W, Liu H, Guo T, Tang H, and Ding R, “GraphMLP: A Graph MLP-Like Architecture for 3D Human Pose Estimation,” arXiv preprint arXiv:2206.06420, 06 2022.

[15]. Brody S, Alon U, and Yahav E, “How Attentive are Graph Attention Networks? ,” in International Conference on Learning Representations (ICLR), 2022.

[16]. Grossman R, Heath A, Ferretti V, Varmus H, Lowy D, Kibbe W, and Staudt L, “Toward a Shared Vision for Cancer Genomic Data,” New England Journal of Medicine, vol. 375, pp. 1109–1112, 09 2016. [PubMed: 27653561]

[17]. Robinson MD and Others, “edgeR: A bioconductor package for differential expression analysis of digital gene expression data,” Bioinformatics (Oxford, England), vol. 26, no. 1, pp. 139–140, 2010. [PubMed: 19910308]

[18]. Langfelder P and Horvath S, “WGCNA: an R package for weighted correlation network analysis,” BMC Bioinformatics, vol. 9, no. 1, pp. 559, 2008. [PubMed: 19114008]

[19]. Johnson W, Li C, and Rabinovic A, “Adjusting batch effects in microarray expression data using empirical Bayes methods,” Biostatistics (Oxford, England), vol. 8, pp. 118–27, 01 2007. [PubMed: 16632515]

[20]. Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, Kaiser L, and Polosukhin I, “Attention Is All You Need,” CoRR, vol. abs/1706.03762, 2017.

[21]. Ilse M, Tomczak J, and Welling M, “Attention-based Deep Multiple Instance Learning,” in Proceedings of the 35th International Conference on Machine Learning, Dy J and Krause A, Eds. 10–15 Jul 2018, vol. 80 of Proceedings of Machine Learning Research, pp. 2127–2136, PMLR.

[22]. Zadeh SG and Schmid M, “Bias in Cross-Entropy-Based Training of Deep Survival Networks,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 43, no. 9, pp. 3126–3137, 2021. [PubMed: 32149626]

[23]. Selvaraju RR, Das A, Vedantam R, Cogswell M, Parikh D, and Batra D, “Grad-CAM: Why did you say that? Visual Explanations from Deep Networks via Gradient-based Localization,” CoRR, vol. abs/1610.02391, 2016.

[24]. Klambauer G, Unterthiner T, Mayr A, and Hochreiter S, “Self-Normalizing Neural Networks,” in Advances in Neural Information Processing Systems, Guyon I, Luxburg UV, Bengio S, Wallach H, Fergus R, Vishwanathan S, and Garnett R, Eds. 2017, vol. 30, Curran Associates, Inc.

[25]. Chen RJ, Lu MY, Shaban M, Chen C, Chen TY, Williamson DF, and Mahmood F, “Whole Slide Images are 2D Point Clouds: Context-Aware Survival Prediction using Patch-based Graph Convolutional Networks,” in Medical Image Computing and Computer Assisted Intervention – MICCAI 2021, pp. 339–349. Springer International Publishing, 2021.

[26]. Shao Z, Bian H, Chen Y, Wang Y, Zhang J, Ji X, and Zhang Y, “TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification,” in Advances in Neural Information Processing Systems, Ranzato M, Beygelzimer A, Dauphin Y, Liang P, and Vaughan JW, Eds. 2021, vol. 34, pp. 2136–2147, Curran Associates, Inc.

[27]. Yao J, Zhu X, Jonnagaddala J, Hawkins N, and Huang J, “Whole slide images based cancer survival prediction using attention guided deep multiple instance learning networks,” Medical Image Analysis, vol. 65, pp. 101789, 2020. [PubMed: 32739769]

[28]. Chen RJ, Lu MY, Wang J, Williamson DF, Rodig SJ, Lindeman NI, and Mahmood F, “Pathomic Fusion: An Integrated Framework for Fusing Histopathology and Genomic Features for Cancer Diagnosis and Prognosis,” IEEE Transactions on Medical Imaging, vol. 41, no. 4, pp. 757–770, 2022. [PubMed: 32881682]

[29]. Xu Y and Chen H, “Multimodal Optimal Transport-based Co-Attention Transformer with Global Structure Consistency for Survival Prediction,” in Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), October 2023, pp. 21241–21251.

[30]. Xiong Y, Zeng Z, Chakraborty R, Tan M, Fung G, Li Y, and Singh V, “Nyströmformer: A Nyström-based Algorithm for Approximating Self-Attention,” Proceedings of the AAAI Conference on Artificial Intelligence, vol. 35, no. 16, pp. 14138–14148, May 2021.

[31]. Bianchi FM, Grattarola D, and Alippi C, “Spectral Clustering with Graph Neural Networks for Graph Pooling,” in Proc. ICML, Virtual Event, 2020, pp. 874–883.

[32]. Hicklin H and Others, “Dysgonic fermenter 2 septicemia,” Reviews of Infectious Diseases, vol. 9, no. 5, pp. 884–890, 1987. [PubMed: 3317733]

[33]. Karasaki T and Others, “Evolutionary characterization of lung adenocarcinoma morphology in TRACERx,” Nature Medicine, vol. 29, no. 4, pp. 833–845, 2023.

[34]. Nicholson AG and Others, “The 2021 WHO Classification of Lung Tumors: Impact of Advances Since 2015,” Journal of Thoracic Oncology, vol. 17, no. 3, pp. 362–387, 2022. [PubMed: 34808341]

[35]. Yambayev I and Others, “Vascular invasion identifies the most aggressive histologic subset of stage I lung adenocarcinoma: Implications for adjuvant therapy,” Lung Cancer, vol. 171, pp. 82–89, 2022. [PubMed: 35932520]

[36]. Suaiti L and Others, “Vascular Invasion Predicts Recurrence in Stage IA2-IB Lung Adenocarcinoma but not Squamous Cell Carcinoma,” Clinical Lung Cancer, vol. 24, no. 3, pp. e126–e133, 2023. [PubMed: 36631388]

[37]. Sørensen T and Others, “A method of establishing groups of equal amplitude in plant sociology based on similarity of species and its application to analyses of the vegetation on Danish commons,” Kongelige Danske Videnskabernes Selskab, vol. 5, no. 4, pp. 1–34, 1948.

![](images/page_17_image_6.jpg)

Fig. 1: Graph attention-based fusion framework.

The mixer framework (left) uses the graph node embeddings and gene expression signature embeddings and jointly learns a spatial fingerprint of the WSI-transcriptomic relationship via an attention-based framework to predict survival. The graph mixer (right) comprises of consecutive node-mixing and channel-mixing layers for learning relationships between adjacent (blue and purple) nodes and more representative node features (blue to green) on the graph. The per-node encoding, per-signature encoding, and prediction modules consist of fully-connected layers. The details of graph mixer, genomic and image fusion, and global attention pooling modules are described in Section II-B.

![](images/page_18_image_6.jpg)

Fig. 2: Whole slide image (WSI) processing and graph construction.

WSIs were processed using a pipeline involving foreground-background separation, tessellation into image patches followed by construction of an undirected graph. Patch embeddings were generated using a contrastive learning framework (Fig. 3) and used as node features in the graph.

![](images/page_19_image_6.jpg)

Fig. 3: Feature generation and contrastive learning.

We applied three distinct augmentation functions, including random color distortions, random Gaussian blur, and random cropping followed by resizing back to the original size. The encoder, θ, received an augmented image and generates an embedding vector as the output. These vectors were used for computing contrastive learning loss to train the encoder. After training, we used the embedding vectors for graph construction.

Expert Annotation

ISM (WSI only)

FSM (WSI+Genomics)

<table><tr><td><img src="images/page_20_table_image_9_1.jpg"/></td><td><img src="images/page_20_table_image_9_2.jpg"/></td><td><img src="images/page_20_table_image_9_3.jpg"/></td><td><img src="images/page_20_table_image_9_4.jpg"/></td></tr><tr><td><img src="images/page_20_table_image_9_5.jpg"/></td><td><img src="images/page_20_table_image_9_6.jpg"/></td><td><img src="images/page_20_table_image_9_7.jpg"/></td><td><img src="images/page_20_table_image_9_8.jpg"/></td></tr><tr><td><img src="images/page_20_table_image_9_9.jpg"/>2mm</td><td><img src="images/page_20_table_image_9_10.jpg"/></td><td><img src="images/page_20_table_image_9_11.jpg"/></td><td><img src="images/page_20_table_image_9_12.jpg"/></td></tr><tr><td><img src="images/page_20_table_image_9_13.jpg"/></td><td><img src="images/page_20_table_image_9_14.jpg"/></td><td><img src="images/page_20_table_image_9_15.jpg"/></td><td><img src="images/page_20_table_image_9_16.jpg"/></td></tr><tr><td colspan=4>0.0    0.2   0.4    0.6    0.8    1.0</td></tr></table>

Fig. 4: Survival activation map (SAM) on human NSCLC samples.

The first column shows the H&E WSIs, the second column shows the pathologist annotations of the tissue, the third, and fourth columns indicate the SAMs based on the ISM and the FSM models, respectively. Top row, low-risk LUAD case where annotations are: low-risk related lepidic (dark green) and high-risk related tumor (light gray) histologic patterns. Second row, high-risk LUAD case where annotations are: high-risk related solid histologic pattern (lavender), high-risk related vascular invasion (light green), and low-risk related tumor (light gray) histologic patterns. Third and fourth rows, low-risk and high-risk LUSC cases, respectively where annotations are: tumor tissue (peach). The colorbar is relevant to the heatmaps shown in the last two columns.

![](images/page_21_image_6.jpg)

Fig. 5: Visualization of salient regions using various interpretable methods.

WSI-level heatmaps highlighting WSI regions associated with survival on four (low- and high-risk LUAD as well as low- and high-risk LUSC) cases are shown (see Fig. 4 for more info). The first column shows the traditional attention-based heatmaps (TAH) generated on the ISM model and the second column shows the ones generated on a multiple instance learning model (Attention MIL [21]). The remaining columns show the co-attention (CoAttn) heatmaps generated on the FSM model for the gene signatures, sig#1-sig#5 (see Section II-A), respectively.

![](images/page_22_chart_6.jpg)

![](images/page_22_chart_7.jpg)

![](images/page_22_chart_8.jpg)

![](images/page_22_chart_9.jpg)

Fig. 6: Quantitative comparison of different model interpretability methods with expert annotations.

The plots display the performance of the FSM SAM (blue), ISM SAM (red), ISM TAH (green), MIL TAH (purple), CoAttn sig#1 (orange), CoAttn sig#2 (brown), CoAttn sig#3 (pink), CoAttn sig#4 (gray), and CoAttn sig#5 (cyan) interpretability methods, in terms of the Dice coefficient across different threshold levels. For each case, the Dice coefficient was computed by generating binarized heatmaps at different thresholds, and comparing them with the pathologist annotations. ISM TAH, MIL TAH, and CoAttn heatmaps are shown in Fig. 5. The four cases correspond to the low- and high-risk LUAD as well as the low- and high-risk LUSC cases presented in Fig. 4, which also include the pathologist annotations and the SAMs. In the LUAD cases, the light gray annotations indicating tumor regions were excluded from the Dice coefficient calculation. This exclusion is because we focused solely on pathologic tumor features or patterns known to be associated with either favorable prognosis in low-risk LUAD or unfavorable prognosis in high-risk LUAD.

ck; Asian; American Indian or Alaska Native;

Source: Online portals of the TCGA, CPTAC, and NLST cohorts.

| Dataset [subjects] | Age mean (std) | Gender male (percent) | Uncensored (percent) | Survival time in days [min, max] (median) | 1Race information | 2Stage information |
| --- | --- | --- | --- | --- | --- | --- |
| TCGA LUAD [n=444] | 65 (10.0) | 203 (45.72%) | 156 (35.14%) | [4, 7143] (658) | (342, 51, 7, 1, 43) | (245, 109, 52, 23, 15) |
| TCGA LUSC [n=471] | 67 (8.5) | 352 (74.73%) | 202 (42.89%) | [0, 4765] (641) | (324, 30, 9, 0, 108) | (230, 151, 62, 6, 22) |
| CPTAC LUAD [n=199] | 63 (9.3) | 129 (64.82%) | 35 (17.59%) | [0, 1836] (456) | (53, 4, 1, 1, 140) | (104, 49, 42, 2, 2) |
| CPTAC LUSC [n=102] | 66 (8.4) | 83 (81.37%) | 19 (18.62%) | [0, 1785] (742) | (30, 0, 0, 0, 72) | (37, 44, 19, 1, 1) |
| 3NLST LUAD [n=229] | 64 (5.2) | 122 (53.28%) | 68 (29.69%) | [189, 2786] (2425) | (213, 8, 5, 1, 2) | (159, 24, 33, 13, 0) |
| 3NLST LUSC [n=115] | 64 (4.9) | 84 (73.04%) | 38 (33.04%) | [328, 2751] (2379) | (102, 5, 6, 0, 2) | (84, 13, 14, 4, 0) |

dy populati

nly used for fine-tuning feature generation Stage II; Stage III; Stage IV; Un

ABLE I

values of the model that used WSI and genomic data. Text in bold indicates our models. and CPTAC cohorts. The symbol \* indicates the best c-index/tAUC values of the model that used WSIs, and the symbol † indicates the best c-index/tAUC (tAUC) are shown. Five-fold cross validation was performed and mean as well as standard deviation (in parentheses) values are reported on the TCGA Comparison of our models (ISM & FSM) with other published methods. The concordance index (c-index), and time-dependent area under the curve

del performan

<table><tr><td rowspan="2">Method</td><td colspan="2">TCGA</td><td colspan="2">CPTAC</td></tr><tr><td>LUAD</td><td>LUSC</td><td>LUAD</td><td>LUSC</td></tr><tr><td>SNN (Genomic only) [24]</td><td>0.588 (0.050)</td><td>0.565 (0.025)</td><td>0.470 (0.019)</td><td>0.514 (0.011)</td></tr><tr><td>Attention MIL (WSI only) [21]</td><td>0.611 (0.079)</td><td>0.596 (0.061)</td><td>0.528 (0.014)</td><td>0.531 (0.021)</td></tr><tr><td>Patch-GCN (WSI only) [25]</td><td>0.649 (0.030)</td><td>0.641 (0.035)</td><td>0.530 (0.036)</td><td>0.528 (0.047)</td></tr><tr><td>TransMIL (WSI only) [26]</td><td>0.651 (0.042)</td><td>0.634 (0.061)</td><td>0.562 (0.021)*</td><td>0.558 (0.066)</td></tr><tr><td>GTP (WSI only) [8]</td><td>0.656 (0.024)</td><td>0.623 (0.056)</td><td>0.510 (0.014)</td><td>0.546 (0.037)</td></tr><tr><td>DeepAttnMISL (WSI only) [27]</td><td>0.667 (0.047)</td><td>0.630 (0.043)</td><td>0.524 (0.039)</td><td>0.526 (0.024)</td></tr><tr><td>ISM (WSI only)</td><td>0.687 (0.029)*</td><td>0.652 (0.049)*</td><td>0.540 (0.025)</td><td>0.567 (0.029)*</td></tr><tr><td>Attention MIL (WSI+Genomic) [21]</td><td>0.629 (0.051)</td><td>0.618 (0.043)</td><td>0.508 (0.025)</td><td>0.550 (0.018)</td></tr><tr><td>Patch-GCN (WSI+Genomic) [25]</td><td>0.645 (0.026)</td><td>0.650 (0.029)</td><td>0.558 (0.037)</td><td>0.536 (0.019)</td></tr><tr><td>DeepAttnMISL (WSI+Genomic) [27]</td><td>0.671 (0.048)</td><td>0.624 (0.039)</td><td>0.515 (0.017)</td><td>0.557 (0.017)</td></tr><tr><td>PathomicFusion (WSI+Genomic) [28]</td><td>0.662 (0.046)</td><td>0.620 (0.047)</td><td>0.515 (0.014)</td><td>0.568 (0.019)</td></tr><tr><td>MCAT (WSI+Genomic) [6]</td><td>0.682 (0.031)</td><td>0.640 (0.033)</td><td>0.581 (0.033)†</td><td>0.546 (0.036)</td></tr><tr><td>PORPOISE (WSI+Genomic) [5]</td><td>0.688 (0.050)</td><td>0.619 (0.047)</td><td>0.506 (0.005)</td><td>0.562 (0.014)</td></tr><tr><td>MOTCAT (WSI+Genomic) [29]</td><td>0.692 (0.035)</td><td>0.651 (0.028)</td><td>0.558 (0.031)</td><td>0.593 (0.025)</td></tr><tr><td>FSM (WSI+Genomic)</td><td>0.703 (0.017)†</td><td>0.664 (0.043)+</td><td>0.579 (0.006)</td><td>0.678 (0.011)†</td></tr><tr><td colspan="5">(a) c-index</td></tr><tr><td>Method</td><td colspan="2">TCGA</td><td colspan="2">CPTAC</td></tr><tr><td>SNN (Genomic only) [24]</td><td>LUAD 0.562 (0.084)</td><td>LUSC 0.507 (0.048)</td><td>LUAD 0.497 (0.011)</td><td>LUSC 0.554 (0.076)</td></tr><tr><td>Attention MIL (WSI only) [21]</td><td>0.568 (0.112)</td><td>0.506 (0.052)</td><td>0.527 (0.015)</td><td>0.592 (0.045)</td></tr><tr><td>Patch-GCN (WSI only) [25]</td><td>0.607 (0.079)</td><td>0.563 (0.073)</td><td>0.587 (0.029)</td><td>0.637 (0.089)</td></tr><tr><td>TransMIL (WSI only) [26]</td><td>0.620 (0.077)</td><td>0.562 (0.032)</td><td>0.577 (0.024)</td><td>0.661 (0.068)*</td></tr><tr><td></td><td></td><td></td><td></td><td></td></tr><tr><td>GTP (WSI only) [8]</td><td>0.581 (0.087)</td><td>0.533 (0.041)</td><td>0.537 (0.026)</td><td>0.605 (0.500)</td></tr></table>

) tAU

| DeepAttnMISL (WSI only) [27] | 0.572 (0. 1 2 1 ) | 0.550 (0.023) | 0.530 (0.0 1 6) | 0.606 (0.039) |
| --- | --- | --- | --- | --- |
| ISM (WSI only) | 0.645 (0.083)* | 0.647 (0.060)* | 0.587 (0.026)* | 0.649 (0.782) |
| Attention MIL (WSI+Genomic) [2 1 ] | 0.59 1 (0.09 1 ) | 0.548 (0.090) | 0.545 (0.0 1 7) | 0.6 1 4 (0.02 1 ) |
| Patch-GCN (WSI+Genomic) [25] | 0.598 (0.066) | 0.580 (0.07 1 ) | 0.603 (0.025) | 0.654 (0.029) |
| DeepAttnMISL (WSI+Genomic) [27] | 0.585 (0.090) | 0.562 (0.098) | 0.528 (0.0 1 8) | 0.646 (0.0 1 1 ) |
| PathomicFusion (WSI+Genomic) [28] | 0.593 (0.09 1 ) | 0.53 8 (0.084) | 0.552 (0.0 1 5) | 0.6 1 9 (0.022) |
| MCAT (WSI+Genomic) [6] | 0.605 (0.099) | 0.7 1 1 (0. 1 1 0)† | 0.623 (0.032)† | 0.769 (0.076) |
| PORPOISE (WSI+Genomic) [5] | 0.592 (0.090) | 0.648 (0. 1 07) | 0.54 1 (0.0 1 7) | 0.648 (0.0 1 2) |
| MOTCAT (WSI+Genomic) [29] | 0.635 (0.083) | 0.677 (0.095) | 0.6 1 0 (0.033) | 0.683 (0.083) |
| FSM (WSI+Genomic) | 0.679 (0.060)† | 0.68 1 (0.085) | 0.6 1 3 (0.0 1 0) | 0.792 (0.025)† |

ABLE II

refers to the cases without was performed on the TCGA cohort; mean and standard deviation values are reported. Of note, the FSM model refers to the cases with GAM and the ISM under the curve, \*: best performance on ISM model in each column, and †: best performance on FSM model in each column. Five-fold cross validation tuning Resnet using contrastive learning on NLST, ImageNet: Resnet pretrained on ImageNet, c-index: concordance index, tAUC: time-dependent area node or 8-node connectivity in graph. Here GML: graph mixer layer, GCN: graph convolutional network, GAM: genomic attention module, CL: fine components of the architecture with other modules. We then compared the performance between these and the original ISM and FSM models. Conn: 4- On our proposed ISM and FSM model architectures (rows 1 and 2, respectively), we performed ablation studies by removing or replacing several Ablation studies on model structures, graph featurization and graph construction.

| Graph Construc | tion | Model |  | C-in | dex | tA | UC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Featurization | Conn | GML | GAM | LUAD | LUSC | LUAD | LUSC |
| CL Resnet1 8 | 8-node | NML+CML | x | 0.687 (0.029)* | 0.652 (0.049)* | 0.645 (0.083) | 0.647 (0.060)* |
| CL Resnet1 8 | 8-node | NML+CML | ✓ | 0.703 (0.0 1 7)† | 0.664 (0.043)† | 0.679 (0.060)† | 0.68 1 (0.085)† |
| ImageNet Resnet1 8 | 8-node | NML+CML | ✓ | 0.66 1 (0.055) | 0.63 8 (0.022) | 0.58 1 (0.089) | 0.6 1 9 (0.033) |
| CL Resnet1 8 | 8-node | x | x | 0.589 (0.022) | 0.5 1 8 (0.0 1 4) | 0.552 (0.072) | 0.554 (0.043) |
| CL Resnet1 8 | 8-node | NML | x | 0.654 (0.02 1 ) | 0.607 (0.030) | 0.604 (0.072) | 0.646 (0.07 1 ) |
| CL Resnet1 8 | 8-node | CML | x | 0.589 (0.022) | 0.532 (0.025) | 0.567 (0.083) | 0.565 (0.033) |
| CL Resnet1 8 | 8-node | x | ✓ | 0.588 (0.042) | 0.540 (0.025) | 0.602 (0.044) | 0.555 (0.036) |
| CL Resnet1 8 | 8-node | NML | ✓ | 0.667 (0.028) | 0.622 (0.0 1 6) | 0.628 (0.050) | 0.658 (0.034) |
| CL Resnet1 8 | 8-node | CML | ✓ | 0.593 (0.032) | 0.54 1 (0.024) | 0.623 (0.069) | 0.642 (0.029) |
| ImageNet Resnet1 8 | 8-node | x | x | 0.549 (0.048) | 0.529 (0.0 1 8) | 0.60 1 (0.050) | 0.56 1 (0.027) |
| ImageNet Resnet1 8 | 8-node | NML+CML | x | 0.658 (0.043) | 0.6 1 9 (0.033) | 0.624 (0.06 1 ) | 0.632 (0.02 1 ) |
| CL Resnet50 | 8-node | NML+CML | x | 0.679 (0.040) | 0.642 (0.027) | 0.675 (0.053)* | 0.644 (0.04 1 ) |
| CL Resnet1 8 | 8-node | GCN+CML | x | 0.677 (0.044) | 0.598 (0.040) | 0.630 (0.064) | 0.623 (0.043) |
| CL Resnet1 8 | 8-node | GCN+CML | ✓ | 0.685 (0.043) | 0.647 (0.030) | 0.663 (0.057) | 0.667 (0.033) |
| Imagenet Resnet1 8 | 8-node | GCN+CML | x | 0.622 (0.0 1 2) | 0.602 (0.037) | 0.605 (0.037) | 0.634 (0.039) |
| Imagenet Resnet1 8 | 8-node | GCN+CML | ✓ | 0.637 (0.023) | 0.623 (0.045) | 0.644 (0.029) | 0.667 (0.025) |
| CL Resnet1 8 | 4-node | NML+CML | x | 0.667 (0.023) | 0.63 8 (0.03 8) | 0.644 (0.066) | 0.622 (0.06 1 ) |
| CL Resnet1 8 | 4-node | NML+CML | ✓ | 0.69 1 (0.037) | 0.648 (0.034) | 0.649 (0.065) | 0.670 (0.032) |